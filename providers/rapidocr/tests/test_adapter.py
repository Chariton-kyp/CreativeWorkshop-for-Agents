import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import fitz
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestRapidOcrAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img = os.path.join(self.tmp.name, "text.png")
        im = Image.new("RGB", (560, 120), (255, 255, 255))
        d = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=42)
        d.text((28, 34), "HELLO WORKSHOP 2026", fill=(0, 0, 0), font=font)
        im.save(self.img)

        self.pdf = os.path.join(self.tmp.name, "scan.pdf")
        doc = fitz.open()
        page = doc.new_page(width=420, height=120)
        page.insert_image(fitz.Rect(10, 10, 410, 100), filename=self.img)
        doc.save(self.pdf)
        doc.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_image_ocr_and_searchable_pdf(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r1 = adapter.invoke({
            "capability": "image.analyze.text@1",
            "inputs": {"image": {"path": self.img, "format": "png"}},
            "settings": {"format": "json"},
            "output_dir": out_dir,
        })
        with open(r1["outputs"]["result"]["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("HELLO", data["text"].upper())
        self.assertGreaterEqual(data["line_count"], 1)

        r2 = adapter.invoke({
            "capability": "document.ocr.searchable-pdf@1",
            "inputs": {"document": {"path": self.pdf, "format": "pdf"}},
            "settings": {"dpi": 200},
            "output_dir": out_dir,
        })
        out_pdf = r2["outputs"]["document"]["path"]
        self.assertTrue(os.path.isfile(out_pdf))
        doc = fitz.open(out_pdf)
        try:
            extracted = doc[0].get_text()
        finally:
            doc.close()
        self.assertIn("HELLO", extracted.upper())

    def _searchable(self, doc):
        path = os.path.join(self.tmp.name, "in.pdf")
        doc.save(path)
        result = adapter.invoke({
            "capability": "document.ocr.searchable-pdf@1", "inputs": {"document": {"path": path}},
            "settings": {}, "output_dir": self.tmp.name})["outputs"]["document"]
        with open(result["path"], "rb") as f:
            return fitz.open("pdf", f.read()), result["props"]["ocr_lines"]

    @staticmethod
    def _page(real, scanned, rotation=0):
        scan = fitz.open()
        page = scan.new_page(width=400, height=200)
        for x, y, text in scanned:
            page.insert_text((x, y), text, fontsize=20)
        doc = fitz.open()
        page = doc.new_page(width=400, height=200)
        page.insert_image(page.rect, pixmap=scan[0].get_pixmap(dpi=200))
        for x, y, text in real:
            page.insert_text((x, y), text, fontsize=20)
        page.set_rotation(rotation)
        return doc

    def test_only_missing_text_is_added(self):
        invoice, total = (40, 60, "INVOICE 4821"), (40, 130, "Total due 250")
        cases = {
            "text only": ([invoice, total], [], 0, 0),
            "text and scan": ([invoice], [total], 0, 1),
            "one line": ([(40, 60, "Name:")], [(110, 60, "Jonathan Smith")], 0, 1),
            "same word twice": ([(30, 60, "Rent 250")], [(125, 60, "250 paid")], 0, 1),
            "same line elsewhere": ([invoice], [(40, 130, "INVOICE 4821")], 0, 1),
            "sideways": ([(40, 60, "Name:")], [(110, 60, "Jonathan Smith")], 90, 1),
            "upside down": ([invoice], [total], 180, 1),
        }
        for name, (real, scanned, rotation, added) in cases.items():
            with self.subTest(name):
                first, lines = self._searchable(self._page(real, scanned, rotation))
                self.assertEqual(lines, added)
                expected = "".join(text for _, _, text in real + scanned)
                squeeze = lambda text: sorted("".join(text.split()))  # noqa: E731
                self.assertEqual(squeeze(first[0].get_text()), squeeze(expected))
                again, lines = self._searchable(first)
                self.assertEqual(lines, 0)
                self.assertEqual(again[0].get_text(), first[0].get_text())

    def test_text_that_does_not_match_the_page_is_not_trusted(self):
        doc = self._page([], [(40, 60, "INVOICE 4821")])
        doc[0].insert_text((40, 60), "zzqx kkwv", fontsize=20, render_mode=3)
        result, lines = self._searchable(doc)
        self.assertEqual(lines, 1)
        self.assertIn("INVOICE", result[0].get_text())

    def test_wrong_digit_in_hidden_text_does_not_hide_the_visible_number(self):
        doc = self._page([], [(40, 60, "INVOICE 4821")])
        doc[0].insert_text((40, 60), "INVOICE 4820", fontsize=20, render_mode=3)
        result, lines = self._searchable(doc)
        self.assertEqual(lines, 1)
        self.assertIn("4821", result[0].get_text())
        self.assertEqual(result[0].get_text().count("INVOICE"), 1)
        again, lines = self._searchable(result)
        self.assertEqual(lines, 0)
        self.assertEqual(again[0].get_text(), result[0].get_text())

    def test_boxes_of_a_tagged_photo_fit_the_upright_picture(self):
        results = []
        for orientation, stored in ((1, None), (6, Image.Transpose.ROTATE_90), (3, Image.Transpose.ROTATE_180)):
            path = os.path.join(self.tmp.name, f"photo{orientation}.png")
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = orientation
            with Image.open(self.img) as im:
                (im if stored is None else im.transpose(stored)).save(path, exif=exif)
            result = adapter.invoke({
                "capability": "image.analyze.text@1", "inputs": {"image": {"path": path}},
                "settings": {"format": "json"}, "output_dir": self.tmp.name,
            })
            with open(result["outputs"]["result"]["path"], encoding="utf-8") as f:
                results.append(json.load(f)["lines"])
        self.assertTrue(results[0])
        self.assertEqual(results[1], results[0])
        self.assertEqual(results[2], results[0])

    def test_searchable_pdf_text_on_rotated_page(self):
        rotated = os.path.join(self.tmp.name, "rotated.png")
        with Image.open(self.img) as im:
            im.rotate(90, expand=True).save(rotated)
        doc = fitz.open()
        page = doc.new_page(width=120, height=560)
        page.insert_image(page.rect, filename=rotated)
        page.set_rotation(90)
        doc.save(self.pdf)
        doc.close()

        result = adapter.invoke({
            "capability": "document.ocr.searchable-pdf@1",
            "inputs": {"document": {"path": self.pdf, "format": "pdf"}},
            "output_dir": self.tmp.name,
        })
        with fitz.open(result["outputs"]["document"]["path"]) as out:
            self.assertIn("2026", out[0].get_text())

    def test_searchable_pdf_keeps_chinese_text(self):
        items = [{"text": "你好世界", "box": [[30, 30], [300, 30], [300, 90], [30, 90]]}]
        with mock.patch.object(adapter, "_run_ocr", return_value=items):
            result = adapter.invoke({
                "capability": "document.ocr.searchable-pdf@1",
                "inputs": {"document": {"path": self.pdf, "format": "pdf"}},
                "output_dir": self.tmp.name,
            })
        with fitz.open(result["outputs"]["document"]["path"]) as out:
            self.assertIn("你好世界", out[0].get_text())

    def test_cmyk_and_16_bit_images_are_read(self):
        with Image.open(self.img) as im:
            cmyk = os.path.join(self.tmp.name, "cmyk.jpg")
            im.convert("CMYK").save(cmyk)
            grey = os.path.join(self.tmp.name, "grey16.png")
            Image.fromarray(np.asarray(im.convert("L")).astype(np.uint16) * 257).save(grey)
        for path in (cmyk, grey):
            result = adapter.invoke({
                "capability": "image.analyze.text@1",
                "inputs": {"image": {"path": path}},
                "settings": {"format": "txt"},
                "output_dir": self.tmp.name,
            })
            with open(result["outputs"]["result"]["path"], encoding="utf-8") as f:
                self.assertIn("HELLO", f.read().upper(), path)

    @staticmethod
    def _lines(lines, size=36):
        # Helvetica as a file holds Greek, which the font Pillow brings along does not.
        font = ImageFont.truetype(io.BytesIO(fitz.Font("helv").buffer), size)
        im = Image.new("RGB", (900, 40 + 80 * len(lines)), "white")
        for i, line in enumerate(lines):
            ImageDraw.Draw(im).text((30, 25 + 80 * i), line, fill="black", font=font)
        return im

    def _read(self, im):
        path = os.path.join(self.tmp.name, "lines.png")
        im.save(path)
        return [item["text"].strip() for item in adapter._run_ocr(path, 0.2)]

    def test_greek_is_read_next_to_english(self):
        lines = ["Καλημέρα Ελλάδα", "Good morning", "τεχνητή νοημοσύνη", "Σύνολο 1.250,40", "HOTEL MENU"]
        self.assertEqual(self._read(self._lines(lines)), lines)

    def test_upright_line_that_the_orientation_check_turns_over_is_read(self):
        line = "Καλημέρα Ελλάδα"
        reader = adapter._engine().text_rec
        upside_down = lambda lines: ([im[::-1, ::-1] for im in lines], [["180", 1.0]] * len(lines), 0.0)  # noqa: E731
        with mock.patch.object(reader, "orientation", mock.Mock(side_effect=upside_down, cls_thresh=0.9)):
            self.assertEqual(self._read(self._lines([line])), [line])

    def test_line_that_was_not_turned_over_stays_as_it_is(self):
        # Upside down these score higher, as XO and as Greek.
        for word, size in (("OX", 24), ("vov", 36)):
            self.assertEqual(self._read(self._lines([word], size)), [word])

    def test_chinese_next_to_a_greek_letter_is_kept(self):
        im = Image.new("RGB", (700, 200), "white")
        font = ImageFont.truetype(io.BytesIO(fitz.Font("china-s").buffer), 30)
        for i, line in enumerate(("电阻值为 10 kΩ", "波长 λ = 532 nm")):
            ImageDraw.Draw(im).text((25, 30 + 80 * i), line, fill="black", font=font)
        read = "".join(self._read(im))
        for word in ("电阻值为", "波长"):
            self.assertIn(word, read)

    def test_other_alphabets_are_not_taken_for_greek(self):
        for text, score, other, other_score, expected in (
                ("νοημοσύνη", 0.94, "vonμoouvn", 0.95, True), ("Δx = 5 μm", 0.9, "x = 5 um", 0.95, True),
                ("Ζημίαι χρήσεις", 0.71, "Inuicl xpfoens", 0.79, True), ("λ = 5", 0.95, "入 = 5", 0.9, True),
                ("HOTEL", 0.99, "HOTEL", 0.9, False), ("ΝΑΙ", 0.99, "NAI", 0.9, False),
                ("1) 10 kΩ", 0.87, "电阻值为10kQ", 0.98, False), ("O est le caf Ω", 0.9, "Ou est le café Ω", 0.95, False),
                ("Bεvζlνη", 0.59, "BevEivn", 0.71, False), ("ΠριΒετ Μυρ", 0.7, "pUBeT MUp", 0.85, False),
                ("Lόδz zόt", 0.6, "todz", 0.58, False), ("", 0.0, "", 0.0, False)):
            with self.subTest(text):
                self.assertEqual(adapter._reads_greek(text, score, other, other_score), expected)

    def test_words_keep_to_one_alphabet(self):
        # The first word of each pair holds a letter of the other alphabet that looks the same.
        for mixed, clean in (("D\u03bfcker", "Docker"), ("\u0391\u0398H\u039d\u0391", "ΑΘΗΝΑ"), ("10kΩ", "10kΩ"), ("ΔT", "ΔT")):
            self.assertEqual(adapter._one_alphabet(mixed), clean)

    def test_zeros_read_as_letters_are_put_back(self):
        for read, meant in (("Ο1/Ο7/2Ο21", "01/07/2021"), ("(9995Ο6681)", "(999506681)"), ("1.ΟΟ5,5Ο", "1.005,50"),
                            ("1ο", "1ο"), ("21ο", "21ο"), ("Ο2", "Ο2"), ("ΟΤΕ", "ΟΤΕ"), ("Ο", "Ο")):
            self.assertEqual(adapter._zeros(read), meant)

    def test_searchable_pdf_keeps_greek_accents(self):
        lines = ["Καλημέρα Ελλάδα", "ΰ ΐ Ώ ς 25 €"]
        path = os.path.join(self.tmp.name, "greek.png")
        self._lines(lines).save(path)
        doc = fitz.open()
        page = doc.new_page(width=450, height=100)
        page.insert_image(page.rect, filename=path)
        items = [{"text": t, "box": [[30, y], [600, y], [600, y + 40], [30, y + 40]]} for t, y in zip(lines, (20, 120))]
        with mock.patch.object(adapter, "_run_ocr", return_value=items):
            result, _ = self._searchable(doc)
        self.assertEqual(result[0].get_text().split("\n")[:2], lines)


if __name__ == "__main__":
    unittest.main()
