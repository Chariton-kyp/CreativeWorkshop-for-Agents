"""xhtml2pdf provider: speaks provider-protocol@1 for HTML and CSS to PDF conversion."""
import base64
import copy
import functools
import importlib.metadata
import io
import itertools
import json
import logging
import os
import re
import sys
import tempfile
import threading
import unicodedata
from urllib.parse import urlsplit

from PIL import Image
from reportlab.graphics.shapes import String
from reportlab.lib.fonts import addMapping, ps2tt, tt2ps
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import textobject
from svglib.fonts import FontMap
from xhtml2pdf import context, files, parser, pisa, tags, util, xhtml2pdf_reportlab
from xhtml2pdf.config.resources import ResourceAccessPolicy
from xhtml2pdf.util import getSize

logging.getLogger("xhtml2pdf").setLevel(logging.ERROR)

PROVIDER = "xhtml2pdf"
FILES = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")

# The built-in PDF fonts only hold Western European letters. Each has a twin with the same letter widths
# that also draws Greek, Cyrillic, Hebrew, Vietnamese and the rest of Latin.
TWINS = {"Helvetica": "Arimo", "Times": "Tinos", "Courier": "Cousine"}
# Draws what the twins lack: Arabic, Armenian, Georgian, check boxes and other signs.
LAST = "DejaVuSans"
# Regular, bold, italic, bold italic.
STYLES = {"Arimo": ("-Regular", "-Bold", "-Italic", "-BoldItalic"), LAST: ("", "-Bold", "", "-Bold")}


# xhtml2pdf selects its printed-page canvas internally. Limit the override to one build.
_RENDER_LOCK = threading.RLock()
_MARKED_CANVAS = xhtml2pdf_reportlab.MarkedCanvas


@functools.lru_cache(maxsize=None)
def _load(name):
    """Register a fallback font the first time a page needs it, and return its family name."""
    family = f"cw-{name.lower()}"    # a page can bring its own font under the plain name
    for i, style in enumerate(STYLES.get(name) or STYLES["Arimo"]):
        font = TTFont(f"{family}-{i}", os.path.join(FILES, f"{name}{style}.ttf"))
        for code in list(font.face.charToGlyph):
            # Loose accents, and right-to-left scripts other than Hebrew and Arabic, need shaping that the
            # renderer does not do. They would come out wrong, so they stay refused.
            kind = unicodedata.bidirectional(chr(code))
            if kind == "NSM" or kind in ("R", "AL") and not (
                    0x590 <= code <= 0x6ff or 0x750 <= code <= 0x77f or 0xfb1d <= code <= 0xfefc):
                del font.face.charToGlyph[code]
        pdfmetrics.registerFont(font)
        addMapping(family, i & 1, i >> 1, font.fontName)
    return family


def _fallbacks(families):
    """The fonts to try after these ones."""
    twin = next((TWINS[base] for base in (f.split("-")[0] for f in families) if base in TWINS), None)
    return [_load(twin), _load(LAST)] if twin else []


def _draws(font, text):
    return all(c.isspace() or util.font_has_glyph(font, c) for c in text)


def _is_sign(char):
    """Whether the renderer draws this itself with the built-in symbol fonts, such as an arrow."""
    return not char.isalpha() and any(util.font_has_glyph(font, char) for font in ("Symbol", "ZapfDingbats"))


def _with_fallbacks(split, missing):
    """Let the characters a built-in font lacks fall back to another. A page's own fonts keep their place."""
    def by_coverage(self, frag):
        text = getattr(frag, "text", None)
        if not isinstance(text, str) or text.isascii():
            return split(self, frag)
        built_in = frag.fontName in pdfmetrics.standardFonts
        keeps = [built_in and _is_sign(c) for c in text]
        if _draws(frag.fontName, (c for c, keep in zip(text, keeps) if not keep)):
            return split(self, frag)
        families = getattr(frag, "fontFamilies", None) or [frag.fontName]
        fallbacks = _fallbacks(families)
        if fallbacks:
            # The renderer would leave these vowel marks out without a word.
            missing.update(c for c in text if unicodedata.bidirectional(c) == "NSM" and "\u0600" <= c <= "\u06ff")
        parts = []
        for keep, run in itertools.groupby(zip(text, keeps), key=lambda pair: pair[1]):
            part = frag.clone(text="".join(c for c, _ in run))
            parts += split(self, part if keep else part.clone(fontFamilies=[*families, *fallbacks]))
        return parts

    return by_coverage


def _font_for(font, text):
    """The font to use for a whole text that is drawn in one font."""
    if text.isascii() or font in pdfmetrics.standardFonts and all(_is_sign(c) or _draws(font, c) for c in text) or _draws(font, text):
        return font
    _, bold, italic = ps2tt(font)
    known = [font] if font.split("-")[0] in TWINS else ["Helvetica"]
    return next((name for name in (tt2ps(family, bold, italic) for family in _fallbacks(known)) if _draws(name, text)), font)


def _contents_with_fallbacks(wrap):
    """A table of contents writes each level in one font."""
    def wrap_contents(self, width, height):
        styles = self.levelStyles
        self.levelStyles = list(styles)
        for level in {entry[0] for entry in self._lastEntries}:
            text = "".join(entry[1] for entry in self._lastEntries if entry[0] == level)
            font = _font_for(styles[level].fontName, text)
            if font != styles[level].fontName:
                self.levelStyles[level] = copy.copy(styles[level])
                self.levelStyles[level].fontName = font
        return wrap(self, width, height)

    return wrap_contents


def _svg_with_fallbacks(convert):
    """Labels are measured while a drawing is read, so one with other alphabets is read again in a font that has them."""
    def labels(shape):
        if isinstance(shape, String):
            yield shape
        for child in getattr(shape, "contents", ()):
            yield from labels(child)

    def read(source, **options):
        drawing = convert(source, **options)
        strings = list(labels(drawing)) if drawing else []
        text = "".join(s.text for s in strings)
        # Labels are drawn in the order they are written, which is wrong for these.
        if any(unicodedata.bidirectional(c) in ("R", "AL") for c in text):
            return drawing
        if all(_font_for(s.fontName, s.text) == s.fontName for s in strings):
            return drawing
        find = FontMap.find_font
        try:
            FontMap.find_font = lambda *args, **kwargs: (_font_for(find(*args, **kwargs)[0], text), True)
            source.seek(0)
            return convert(source, **options)
        finally:
            FontMap.find_font = find

    return read


def _join_accents(prepare):
    """Some apps store an accented letter as two characters. The fonts hold it as one."""
    def join(document, *args, **kwargs):
        nodes = [document]
        while nodes:
            node = nodes.pop()
            nodes += node.childNodes
            if node.nodeType != node.TEXT_NODE or node.parentNode.nodeName == "style":
                continue
            # An accent written as &#769; is a text of its own.
            after = node.nextSibling
            while after is not None and after.nodeType == node.TEXT_NODE and unicodedata.combining(after.data[:1] or " "):
                node.data += after.data
                after.data = ""
                after = after.nextSibling
            if any(map(unicodedata.combining, node.data)):
                node.data = unicodedata.normalize("NFC", node.data)
        return prepare(document, *args, **kwargs)

    return join


def _checked_canvas(missing):
    """Collect unsupported characters only from text drawn on this document's canvas."""
    class CheckedText(textobject.PDFTextObject):
        def _formatText(self, text):
            if isinstance(text, bytes):
                text = text.decode("utf-8")
            font = pdfmetrics.getFont(self._fontname)
            if not getattr(font, "shapable", False):  # shaped text carries a position for every character
                # Do not require a visible glyph for zero-width formatting or emoji presentation.
                text = "".join(" " if unicodedata.category(c) == "Zs" else c for c in text
                               if unicodedata.category(c) != "Cf" and not "\ufe00" <= c <= "\ufe0f")
            if font.fontName.startswith("cw-dejavusans"):    # Arabic letters that the renderer could not join
                missing.update(c for c in text if "\u0620" <= c <= "\u077f" and c.isalpha())
            if font._dynamicFont:
                missing.update(c for c in text if not font.face.charToGlyph.get(ord(c))
                               and unicodedata.category(c) not in ("Cc", "Cf"))
            elif not font._multiByte:
                for c in set(text) - {"\u25a0"}:
                    (used, code), = pdfmetrics.unicode2T1(c, [font] + font.substitutionFonts)
                    if used is font._notdefFont and code == font._notdefChar:
                        missing.add(c)
            return super()._formatText(text)

    class CheckedCanvas(_MARKED_CANVAS):
        def beginText(self, x=0, y=0, direction=None):
            return CheckedText(self, x, y, direction=direction)

    return CheckedCanvas


def _require_drawn(missing):
    if missing:
        raise ValueError(f"the PDF fonts cannot draw these characters: {''.join(sorted(missing))!r}. Remove them, or embed a font that has them with @font-face and a data:font/ttf URL")


class MissingResource(ValueError):
    """The PDF would lose an image or styling that the page uses."""


def _is_required(uri):
    if not uri or uri.startswith("#"):
        return False
    link = urlsplit(uri)
    # A font has a fallback, and characters the fallback cannot draw are refused separately.
    return link.hostname != "fonts.googleapis.com" and not link.path.lower().endswith(
        (".ttf", ".otf", ".ttc", ".woff", ".woff2", ".eot", ".pfb"))


def _checked_files(unloaded):
    """Collect the files a page uses that could not be loaded. The renderer only logs them."""
    def get_file(uri, *args, **kwargs):
        uri = str(uri).strip()
        if uri[:5].lower() == "data:":
            uri = "data:" + uri[5:]     # the renderer knows only the lowercase spelling
        file = files.getFile(uri, *args, **kwargs)
        load = file.instance.get_data

        def get_data():
            data = load()
            if data is None and _is_required(uri):
                unloaded[uri] = None
            return data

        file.instance.get_data = get_data
        return file

    return get_file


def _href(node):
    return node.getAttribute("href") or node.getAttribute("xlink:href")


def _svg_tag(undrawn):
    """Draws <svg> elements as the images they would be in files of their own. The renderer only prints their labels."""
    shared = {}

    def complete(svg, c):
        """Bring in what the drawing uses from the rest of the page."""
        page = svg.ownerDocument
        svg.setAttribute("xmlns", "http://www.w3.org/2000/svg")
        svg.setAttribute("xmlns:xlink", "http://www.w3.org/1999/xlink")
        styles = "".join(child.data for style in page.getElementsByTagName("style")
                         for child in style.childNodes if child.nodeType == child.TEXT_NODE)
        if styles:
            style = page.createElement("style")
            style.appendChild(page.createTextNode(styles))
            svg.insertBefore(style, svg.firstChild)
        own = {node.getAttribute("id") for node in svg.getElementsByTagName("*")}
        uses = svg.getElementsByTagName("use")
        while uses:
            link = _href(uses.pop())
            target = shared.get(link[1:]) if link.startswith("#") else None
            if link[1:] in own:
                continue
            if target is None:
                undrawn.add(f"<use> {link}")
                return False
                continue
            defs = page.createElement("defs")
            defs.appendChild(target.cloneNode(True))
            svg.insertBefore(defs, svg.firstChild)
            own.update(node.getAttribute("id") for node in defs.getElementsByTagName("*"))
            uses += defs.getElementsByTagName("use")
        for image in svg.getElementsByTagName("image"):
            data = c.getFile(_href(image)).getData()
            if not data:
                image.parentNode.removeChild(image)
            else:
                png = io.BytesIO()
                with Image.open(io.BytesIO(data)) as im:
                    im.convert("RGBA").save(png, "PNG")
                image.setAttribute("xlink:href", "data:image/png;base64," + base64.b64encode(png.getvalue()).decode())
                if image.hasAttribute("href"):
                    image.removeAttribute("href")

        return True

    class InlineSvg(tags.pisaTag):
        def start(self, c):
            svg = self.node
            if not shared:
                shared.update((node.getAttribute("id"), node.cloneNode(True)) for drawing in svg.ownerDocument.getElementsByTagName("svg")
                              for node in drawing.getElementsByTagName("*") if node.hasAttribute("id"))
            # A zero-size drawing only holds definitions for others.
            if "0" not in (svg.getAttribute("width").strip(), svg.getAttribute("height").strip()):
                self.draw(svg, c)
            while svg.firstChild:       # its labels are not page text
                svg.removeChild(svg.firstChild)

        def draw(self, svg, c):
            if svg.getElementsByTagName("foreignObject"):       # HTML inside a drawing
                undrawn.add("<foreignObject>")
                return
            try:
                if not complete(svg, c):
                    return
                color = c.frag.textColor.hexval().replace("0x", "#") if c.frag.textColor else "#000000"
                # Replace paint values only. Labels and IDs may literally contain "currentColor".
                paint = re.compile(r"((?:^|[;{])\s*(?:fill|stroke|stop-color|color)\s*:)\s*currentcolor\b", re.I)
                for node in [svg, *svg.getElementsByTagName("*")]:
                    for attr in ("fill", "stroke", "color", "stop-color"):
                        if node.getAttribute(attr).strip().lower() == "currentcolor":
                            node.setAttribute(attr, color)
                    if node.hasAttribute("style"):
                        node.setAttribute("style", paint.sub(r"\g<1>" + color, node.getAttribute("style")))
                    if node.tagName == "style":
                        for child in node.childNodes:
                            if child.nodeType == child.TEXT_NODE:
                                child.data = paint.sub(r"\g<1>" + color, child.data)
                data = svg.toxml().encode("utf-8")
                drawing = xhtml2pdf_reportlab.svg2rlg(io.BytesIO(data), resolve_entities=False)
                if drawing is None:
                    raise ValueError("unreadable drawing")
            except Exception:
                undrawn.add("<svg>")
                return
            if not drawing.width or not drawing.height:
                return
            # The renderer would size the drawing by its contents and distort it.
            width, height = (getSize(size or 0) for size in (c.frag.width, c.frag.height))
            if not width and not height:    # percentages count as unset
                width = drawing.width
            c.frag.width = width or height * drawing.width / drawing.height
            c.frag.height = height or width * drawing.height / drawing.width
            source = c.getFile("data:image/svg+xml;base64," + base64.b64encode(data).decode())
            tags.pisaTagIMG(svg, parser.AttrContainer(src=source, align=None, width=None, height=None)).start(c)

    return InlineSvg


def _undrawn_tag(undrawn):
    """Stands in for elements the renderer skips. It is only created for those the page displays."""
    class Undrawn(tags.pisaTag):
        def start(self, _context):
            undrawn.add(f"<{self.node.tagName}>")

    return Undrawn


def _require_resources(missing, undrawn, log):
    if undrawn:
        raise MissingResource(f"conversion stopped because these elements would be missing from the PDF: {', '.join(sorted(undrawn))}")
    if missing:
        names = ", ".join(uri if len(uri) <= 100 else uri[:97] + "..." for uri in list(missing)[:5])
        more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise MissingResource(f"conversion stopped because these files could not be loaded and would be missing from the PDF: {names}{more}")
    if any(message.startswith(("Cannot identify image", "Error in handling image"))
           for _, _, message, _ in log):
        raise MissingResource("conversion stopped because an image on the page cannot be read")


def html_to_pdf(inp, s, out_dir):
    enc = str(s.get("encoding", "utf-8")).strip() or "utf-8"
    try:
        with open(inp, encoding=enc, errors="replace") as f:
            html_text = f.read()
    except LookupError:  # would otherwise be reported as an unimplemented capability
        raise ValueError(f"unknown encoding {enc!r}, use a name such as utf-8, utf-16 or latin-1") from None
    out = os.path.join(out_dir, "document.pdf")
    missing, unloaded, undrawn = set(), {}, set()
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        staged = os.path.join(tmp, "document.pdf")
        with open(staged, "wb") as dst, _RENDER_LOCK:
            original = xhtml2pdf_reportlab.MarkedCanvas
            split = context.pisaContext._byCoverage
            wrap, prepare, convert = xhtml2pdf_reportlab.PmlTableOfContents.wrap, parser.pisaPreLoop, xhtml2pdf_reportlab.svg2rlg
            try:
                xhtml2pdf_reportlab.MarkedCanvas = _checked_canvas(missing)
                context.pisaContext._byCoverage = _with_fallbacks(split, missing)
                xhtml2pdf_reportlab.PmlTableOfContents.wrap = _contents_with_fallbacks(wrap)
                xhtml2pdf_reportlab.svg2rlg = _svg_with_fallbacks(convert)
                parser.pisaPreLoop = _join_accents(prepare)
                context.getFile = _checked_files(unloaded)
                parser.pisaTagSVG = _svg_tag(undrawn)
                parser.pisaTagOBJECT = parser.pisaTagEMBED = _undrawn_tag(undrawn)
                policy = ResourceAccessPolicy(allow_remote=False, base_dir=None)
                status = pisa.CreatePDF(html_text, dest=dst, encoding=enc, resource_policy=policy)
            finally:
                xhtml2pdf_reportlab.MarkedCanvas = original
                context.pisaContext._byCoverage = split
                xhtml2pdf_reportlab.PmlTableOfContents.wrap = wrap
                xhtml2pdf_reportlab.svg2rlg = convert
                parser.pisaPreLoop = prepare
                context.getFile = files.getFile
                for name in ("pisaTagSVG", "pisaTagOBJECT", "pisaTagEMBED"):
                    vars(parser).pop(name, None)
        if status.err:
            raise RuntimeError(f"HTML to PDF rendering reported {status.err} error(s)")
        _require_resources(unloaded, undrawn, status.log)
        _require_drawn(missing)
        os.replace(staged, out)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "document.convert.html-to-pdf":
        raise LookupError(cap)
    return {"outputs": html_to_pdf(params["inputs"]["document"]["path"],
                                   params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("xhtml2pdf")
    except Exception:
        ver = "0.2.29"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["document.convert.html-to-pdf@1"]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except MissingResource as exc:
            resp = _error(rid, "provider.failed", str(exc),
                          "embed images as <img> tags with data: URLs and paste stylesheets into a <style> tag, or remove the links, then try again")
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"xhtml2pdf does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is valid HTML")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
