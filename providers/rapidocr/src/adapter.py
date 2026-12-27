"""rapidocr provider: offline image OCR and searchable PDF generation using PP-OCR ONNX models."""
import json
import os
import sys
import re
import tempfile
from collections import Counter
from difflib import SequenceMatcher

import fitz
import numpy as np
from PIL import ExifTags, Image, ImageOps
from rapidocr_onnxruntime import RapidOCR
from rapidocr_onnxruntime.ch_ppocr_rec import TextRecognizer
from rapidocr_onnxruntime.main import DEFAULT_CFG_PATH
from rapidocr_onnxruntime.utils import read_yaml

FILES = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
# Greek letters that look the same as a Latin one.
TO_LATIN = str.maketrans("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧο", "ABEZHIKMNOPTYXo")
TO_GREEK = str.maketrans("ABEZHIKMNOPTYXo", "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧο")
# A line that was turned over and scores below this is also read the other way up.
SURE = 0.9
# The Greek model scores above this on clean Greek, and below it on Cyrillic and Polish.
GREEK = 0.85
# On worn print both models are unsure, and the one without Greek is the more confident in its mistakes.
MARGIN = 0.1
# A date, an amount or a code of digits, with the letter O allowed among them.
NUMBER = re.compile(r"\W*[\dOoΟο]+(?:[./,:-][\dOoΟο]+)*\W*")

_OCR = None


def _engine():
    global _OCR
    if _OCR is None:
        _OCR = RapidOCR()
        reader = _Reader(_OCR.text_cls, _OCR.text_rec, _greek_recognizer())
        _OCR.text_cls, _OCR.text_rec = reader.turn, reader
    return _OCR


def _greek_recognizer():
    letters = read_yaml(os.path.join(FILES, "greek.yml"))["PostProcess"]["character_dict"]
    with tempfile.TemporaryDirectory() as tmp:
        keys = os.path.join(tmp, "keys.txt")
        with open(keys, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(map(str, letters)))
        return TextRecognizer({**read_yaml(DEFAULT_CFG_PATH)["Rec"], "rec_keys_path": keys,
                               "model_path": os.path.join(FILES, "greek.onnx")})


def _is_greek(c):
    return "\u0370" <= c <= "\u03ff" and c.isalpha()


def _one_alphabet(word):
    """Undo a Latin letter read inside a Greek word, or the other way round, when the two look the same."""
    greek = [c for c in word if _is_greek(c)]
    latin = [c for c in word if c.isascii() and c.isalpha()]
    if greek and latin:
        if len(greek) > len(latin) and all(ord(c) in TO_GREEK for c in latin):
            return word.translate(TO_GREEK)
        if all(ord(c) in TO_LATIN for c in greek):
            return word.translate(TO_LATIN)
    return word


def _zeros(word):
    """A number with its zeros, which the Greek model can read as the letter O. 1ο, which means 1st, stays."""
    if not NUMBER.fullmatch(word) or sum(c.isdigit() for c in word) < 2:
        return word
    return re.sub(r"[OoΟο](?=[OoΟο]*\d)|(?<=,\d)[OΟ](?!\w)", "0", word)


def _reads_greek(text, score, other, other_score):
    """Whether the Greek model read Greek, and did not just force another alphabet into its own letters."""
    letters = [c for c in text if c.isalpha()]
    greek = [c for c in letters if _is_greek(c)]
    # HOTEL can be spelled in either alphabet, so such letters alone do not make a line Greek.
    if all(ord(c) in TO_LATIN for c in greek):
        return False
    # The Greek model leaves out Chinese and accented Latin. The other one can take a λ for 入.
    lost = [c for c in other if c.isalpha() and not c.isascii() and not _is_greek(c) and c != "入"]
    if len(lost) >= len(greek):
        return False
    return score >= GREEK or score > other_score - MARGIN and len(greek) > len(letters) / 2


class _Reader:
    """Reads every line with the engine's own model, which has no Greek, and with a Greek one, and keeps the better."""

    def __init__(self, orientation, default, greek):
        self.orientation, self.default, self.greek = orientation, default, greek
        self.turned = []

    def turn(self, lines):
        """The engine's orientation check, remembering which lines it turned over."""
        lines, found, seconds = self.orientation(lines)
        self.turned = ["180" in label and score > self.orientation.cls_thresh for label, score in found]
        return lines, found, seconds

    def __call__(self, lines, return_word_box=False):
        lines = [lines] if isinstance(lines, np.ndarray) else lines
        results = self._read(lines)
        # The orientation check turns some upright lines, most of them Greek, upside down.
        # Lines that it left alone are never turned here: WOW would become MOM.
        unsure = [i for i, turned in enumerate(self.turned) if turned and results[i][1] < SURE]
        if unsure:
            for i, turned in zip(unsure, self._read([lines[i][::-1, ::-1] for i in unsure])):
                if turned[1] > results[i][1]:
                    results[i] = turned
        return results, 0.0

    def _read(self, lines):
        results = []
        for (text, score), (greek, greek_score) in zip(self.default(lines)[0], self.greek(lines)[0]):
            if _reads_greek(greek, greek_score, text, score):
                text, score = " ".join(_zeros(_one_alphabet(word)) for word in greek.split(" ")), greek_score
            results.append((text, score))
        return results


def _load(path):
    """Hand the engine what it misreads as an upright 8-bit image.

    It ignores the EXIF orientation tag, so boxes would not fit what viewers show, reads CMYK as RGBA,
    and clips 16-bit grey to white.
    """
    with Image.open(path) as im:
        tagged = im.getexif().get(ExifTags.Base.Orientation, 1) != 1
        if tagged:
            im = ImageOps.exif_transpose(im)
        if im.mode == "CMYK":
            return im.convert("RGB")
        if im.mode.startswith("I;16"):
            return Image.fromarray((np.asarray(im) >> 8).astype(np.uint8))
        return im if tagged else path


def _run_ocr(image_input, min_confidence):
    result, _ = _engine()(image_input)
    items = []
    if not result:
        return items
    for box, text, score in result:
        conf = float(score)
        if conf < min_confidence:
            continue
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in box]
        items.append({"text": str(text), "confidence": round(conf, 4), "box": pts})
    return items


def _plain(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def _page_words(page):
    """The words the page already holds, where they are displayed. Text that cannot be read back does not count."""
    words = [(fitz.Rect(w[:4]) * page.rotation_matrix, _plain(w[4])) for w in page.get_text("words")]
    return [(rect.normalize(), text) for rect, text in words if text]


def _new_text(text, box, words):
    """The parts of a recognised line that the page does not hold yet, each with its place in the line, from 0 to 1."""
    on_line = [(rect, word) for rect, word in words
               if box.y0 < (rect.y0 + rect.y1) / 2 < box.y1 and box.x0 < (rect.x0 + rect.x1) / 2 < box.x1]
    on_line.sort(key=lambda w: w[0].y0 if _is_upright(text, box) else w[0].x0)
    line = _plain(text)
    # Upside-down lines hold their words from right to left.
    held = max(({i for block in SequenceMatcher(None, line, "".join(order), autojunk=False).get_matching_blocks()
                 for i in range(block.a, block.a + block.size)}
                for order in ([w for _, w in on_line], [w for _, w in reversed(on_line)])), key=len)
    available = Counter(word for _, word in on_line)
    parts, joined, at, seen = [], False, 0, 0
    for token in text.split(" "):
        word = _plain(token)
        size = len(word)
        # A single wrong digit changes an amount or identifier. Match each occurrence exactly.
        if any(c.isdigit() for c in word):
            present = available[word] > 0
            if present:
                available[word] -= 1
        else:
            # Recognition misreads some letters, so most of a word is enough.
            present = on_line and len(held & set(range(seen, seen + size))) >= 0.6 * size
        if present:
            joined = False
        elif joined:
            parts[-1] = (f"{parts[-1][0]} {token}", parts[-1][1])
        else:
            parts.append((token, at / len(text)))
            joined = True
        at += len(token) + 1
        seen += size
    return parts


def _font(page, text):
    """A font for the invisible text that gives back the same letters when it is searched or copied."""
    if all(ord(c) < 256 for c in text):
        return "helv"
    helvetica = fitz.Font("helv")   # as a file it also holds Greek, which the built-in font turns into dots
    if all(helvetica.has_glyph(ord(c)) for c in text):
        page.insert_font(fontname="greek", fontbuffer=helvetica.buffer)
        return "greek"
    return "china-s"


def _is_upright(text, box):
    return len(text) > 2 and box.height > 1.5 * box.width


def invoke(params):
    cap = params["capability"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

    if cap == "image.analyze.text@1":
        src = params["inputs"]["image"]["path"]
        fmt = str(s.get("format", "json")).lower()
        min_conf = float(s.get("min_confidence", 0.2))
        items = _run_ocr(_load(src), min_conf)
        full_text = "\n".join(item["text"] for item in items)
        if fmt == "txt":
            out = os.path.join(out_dir, "ocr.txt")
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(full_text + ("\n" if full_text else ""))
            return {"outputs": {"result": {"path": out, "format": "txt",
                                           "props": {"lines": len(items), "characters": len(full_text)}}}}
        out = os.path.join(out_dir, "ocr.json")
        payload = {"text": full_text, "lines": items, "line_count": len(items)}
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return {"outputs": {"result": {"path": out, "format": "json",
                                       "props": {"lines": len(items), "characters": len(full_text)}}}}

    if cap == "document.ocr.searchable-pdf@1":
        src = params["inputs"]["document"]["path"]
        dpi = int(s.get("dpi", 200))
        min_conf = float(s.get("min_confidence", 0.2))
        doc = fitz.open(src)
        total_lines = 0
        try:
            scale = 72.0 / float(dpi)
            for page in doc:
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                items = _run_ocr(arr, min_conf)
                words = _page_words(page)
                for item in items:
                    pts = item["box"]
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    x0 = min(xs) * scale
                    y1 = max(ys) * scale
                    box_h = max(4.0, (max(ys) - min(ys)) * scale)
                    box = fitz.Rect(x0, min(ys) * scale, max(xs) * scale, y1)
                    parts = _new_text(item["text"], box, words)
                    upright = _is_upright(item["text"], box)
                    for text, place in parts:
                        start = fitz.Point(x0, box.y0 + box.height * place) if upright else \
                            fitz.Point(x0 + box.width * place, y1)
                        # OCR boxes are in the displayed page; insert_text wants unrotated coordinates.
                        page.insert_text(
                            start * page.derotation_matrix,
                            text,
                            rotate=(page.rotation + (270 if upright else 0)) % 360,
                            fontname=_font(page, text),
                            fontsize=max(4.0, min(72.0, (box.width if upright else box_h) * 0.85)),
                            render_mode=3,
                        )
                    total_lines += bool(parts)
            out = os.path.join(out_dir, "searchable.pdf")
            pages = len(doc)
            doc.save(out, deflate=True, garbage=3)
        finally:
            doc.close()
        return {"outputs": {"document": {"path": out, "format": "pdf",
                                         "props": {"pages": pages, "ocr_lines": total_lines}}}}

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'rapidocr', "upstream_version": '1.4.4', "bindings": ['image.analyze.text@1', 'document.ocr.searchable-pdf@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "rapidocr.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
