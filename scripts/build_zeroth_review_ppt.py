"""Build the 23I820 Project Work II Zeroth Review PPTX matching Project 1's PSG IT template."""

from __future__ import annotations

import argparse
import copy
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
OUT_PPTX = DOCS_DIR / "Zeroth_Review_RetinaGate_23I820.pptx"
TEMPLATE_CANDIDATES = [
    Path(r"D:\8th sem\medgate\reviews\build\template.pptx"),
    Path(r"D:\Projects\diabetic_retinoplasty\docs\Project 0th review.pptx"),
]
FONT_NAME = "Times New Roman"
BLUE = "3C78D8"
NAVY = "1F3864"
BOTTOM = 5.33
TITLE_X, TITLE_Y, TITLE_W, TITLE_H = 0.34, 0.24, 9.32, 0.63
BODY_X, BODY_W = 0.34, 9.32
WARNINGS: list[str] = []
_FONTS: dict[tuple[int, bool, bool], ImageFont.FreeTypeFont] = {}


def _font(sz: float, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    key = (round(sz * 4), bold, italic)
    if key not in _FONTS:
        suffix = {(0, 0): "", (1, 0): "bd", (0, 1): "i", (1, 1): "bi"}[(int(bold), int(italic))]
        _FONTS[key] = ImageFont.truetype(f"C:/Windows/Fonts/times{suffix}.ttf", max(8, int(sz * 10)))
    return _FONTS[key]


def _segments(text: str) -> list[tuple[str, bool]]:
    out = []
    for i, part in enumerate(re.split(r"\*\*", text)):
        if part:
            out.append((part, i % 2 == 1))
    return out or [("", False)]


def _lines(text: str, sz: float, width_pt: float, bold: bool = False, italic: bool = False) -> int:
    words = []
    for seg, b in _segments(text):
        for w in re.findall(r"\S+\s*|\s+", seg):
            words.append((w, bold or b))
    n, cur = 1, 0.0
    for w, b in words:
        wl = _font(sz, b, italic).getlength(w.rstrip()) / 10.0
        full = _font(sz, b, italic).getlength(w) / 10.0
        if cur + wl > width_pt and cur > 0:
            n += 1
            cur = 0.0
        cur += full
    return n


def P(text: str, size: float = 14, **kw) -> dict:
    d = {"text": text, "size": size}
    d.update(kw)
    return d


def para_height(p: dict, width_in: float, insets: float = 0.2) -> float:
    ind = (0.25 + 0.3 * p.get("level", 0)) if p.get("bullet") else 0.0
    width_pt = max(36.0, (width_in - insets - ind) * 72.0)
    n = _lines(p["text"], p["size"], width_pt, p.get("bold", False), p.get("italic", False))
    return (n * p["size"] * 1.2 + p.get("after", 3) + p.get("before", 0)) / 72.0


def paras_height(paras: list[dict], width_in: float, insets: float = 0.2, vins: float = 0.1) -> float:
    return sum(para_height(p, width_in, insets) for p in paras) + vins


def fit(paras: list[dict], width_in: float, height_in: float, floor: float = 11.0, label: str = "", insets: float = 0.2) -> list[dict]:
    for k in range(0, 41):
        s = 1.0 - k * 0.01
        scaled = [dict(p, size=max(round(p["size"] * s * 2) / 2, 8.0)) for p in paras]
        if paras_height(scaled, width_in, insets) <= height_in:
            lo = min(p["size"] for p in scaled)
            if lo < floor:
                WARNINGS.append(f"{label}: font shrunk to {lo}")
            return scaled
    WARNINGS.append(f"{label}: DOES NOT FIT ({paras_height(paras, width_in, insets):.2f} in > {height_in:.2f} in)")
    return paras


def _bullet(pPr, level: int) -> None:
    pPr.set("marL", str(int(Inches(0.25 + 0.3 * level))))
    pPr.set("indent", str(-int(Inches(0.2))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    bf = etree.SubElement(pPr, qn("a:buFont"))
    bf.set("typeface", "Arial")
    bc = etree.SubElement(pPr, qn("a:buChar"))
    bc.set("char", "•" if level == 0 else "–")


def fill_tf(tf, paras: list[dict], anchor=None) -> None:
    tf.word_wrap = True
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    first = True
    for spec in paras:
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        if first:
            for r in list(para.runs):
                r._r.getparent().remove(r._r)
        first = False
        para.alignment = {
            "l": PP_ALIGN.LEFT,
            "c": PP_ALIGN.CENTER,
            "j": PP_ALIGN.JUSTIFY,
            "r": PP_ALIGN.RIGHT,
        }[spec.get("align", "l")]
        para.space_after = Pt(spec.get("after", 3))
        para.space_before = Pt(spec.get("before", 0))
        pPr = para._p.get_or_add_pPr()
        if spec.get("bullet"):
            _bullet(pPr, spec.get("level", 0))
        elif spec.get("bullet") is False:
            pPr.set("marL", "0")
            pPr.set("indent", "0")
            for e in pPr.findall(qn("a:buChar")):
                pPr.remove(e)
            if pPr.find(qn("a:buNone")) is None:
                etree.SubElement(pPr, qn("a:buNone"))
        for seg, b in _segments(spec["text"]):
            r = para.add_run()
            r.text = seg
            f = r.font
            f.name = FONT_NAME
            f.size = Pt(spec["size"])
            f.bold = bool(spec.get("bold", False) or b)
            f.italic = bool(spec.get("italic", False))
            f.color.rgb = RGBColor.from_string(spec.get("color", "000000"))
        for e in para._p.findall(qn("a:endParaRPr")):
            para._p.remove(e)
        etree.SubElement(para._p, qn("a:endParaRPr")).set("sz", str(int(spec["size"] * 100)))
    if anchor is not None:
        tf.vertical_anchor = anchor


def textbox(slide, x: float, y: float, w: float, h: float, paras: list[dict], label: str = "", floor: float = 11.0, anchor=None, shrink: bool = True):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    if shrink:
        paras = fit(paras, w, h, floor, label)
    fill_tf(tf, paras, anchor)
    return tb


def _cell_h(text, width_in: float, sz: float, bold: bool = False) -> float:
    if isinstance(text, tuple):
        text = text[0]
    n = sum(_lines(line, sz, max(24.0, (width_in - 0.1) * 72.0), bold) for line in str(text).split("\n"))
    return n * sz * 1.2 / 72.0 + 0.08


def _cell(cell, text, size: float, align: str, bold: bool, fill: str) -> None:
    cell.margin_left = cell.margin_right = Emu(45720)
    cell.margin_top = cell.margin_bottom = Emu(18288)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.word_wrap = True
    lines = str(text).split("\n") if text != "" else [""]
    fill_tf(tf, [P(ln, size, bold=bold, align={"l": "l", "c": "c", "r": "r"}[align], after=0) for ln in lines])
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("lnL", "lnR", "lnT", "lnB"):
        ln = etree.SubElement(tcPr, qn(f"a:{tag}"))
        ln.set("w", "9525")
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr")).set("val", "000000")
    sf = etree.SubElement(tcPr, qn("a:solidFill"))
    etree.SubElement(sf, qn("a:srgbClr")).set("val", fill)


class Deck:
    def __init__(self, out_path: Path):
        self.out = Path(out_path)
        tpl = next((p for p in TEMPLATE_CANDIDATES if p.exists()), None)
        if tpl is None:
            raise FileNotFoundError(f"Template PPTX not found in {TEMPLATE_CANDIDATES}")
        self.prs = Presentation(str(tpl))
        self._footer = copy.deepcopy([s for s in self.prs.slides[1].shapes if s.name.startswith("Google Shape")][0]._element)
        self._layouts = {l.name: l for l in self.prs.slide_layouts}
        self.n = 0
        self._build_title_slide()
        for sldId in list(self.prs.slides._sldIdLst)[1:]:
            self.prs.part.drop_rel(sldId.rId)
            self.prs.slides._sldIdLst.remove(sldId)

    def _build_title_slide(self) -> None:
        s = self.prs.slides[0]
        by = {sh.name: sh for sh in s.shapes}
        c = dict(size=18, align="c", after=0)
        fill_tf(
            by["TextBox 65"].text_frame,
            [
                P("PSG COLLEGE OF TECHNOLOGY, COIMBATORE 641 004", bold=True, **c),
                P("DEPARTMENT OF INFORMATION TECHNOLOGY", bold=True, **c),
                P("23I820-PROJECT WORK II", bold=True, **c),
            ],
        )
        fill_tf(
            by["TextBox 66"].text_frame,
            [
                P("GRAPH-AWARE RELIABLE FRAMEWORK FOR", **c),
                P("DIABETIC RETINOPATHY SCREENING", **c),
                P("", size=10, align="c", after=0),
                P("ZEROTH REVIEW", bold=True, color=BLUE, **c),
            ],
        )
        d = dict(size=15, after=0)
        fill_tf(
            by["TextBox 68"].text_frame,
            [
                P("GUIDE:", bold=True, color=BLUE, **d),
                P("Mrs. K. P. THAMILSELVI", **d),
                P("Assistant Professor (Sr.Gr)", **d),
                P("Department of Information Technology", **d),
                P("PSG College of Technology", **d),
            ],
        )
        fill_tf(
            by["TextBox 69"].text_frame,
            [
                P("TEAM MEMBERS:", bold=True, color=BLUE, **d),
                P("ADITHYA BABU\t-  23I203", **d),
                P("RAMASAMI N\t-  23I249", **d),
                P("ROHIT L K\t-  23I251", **d),
                P("YASODHARAN N S\t-  23I276", **d),
            ],
        )
        for p in by["TextBox 69"].text_frame.paragraphs[1:]:
            pPr = p._p.get_or_add_pPr()
            tab_lst = etree.SubElement(pPr, qn("a:tabLst"))
            tab = etree.SubElement(tab_lst, qn("a:tab"))
            tab.set("pos", str(int(Inches(2.15))))

    def new(self, title: str, size: float | None = None, title_y: float | None = None):
        s = self.prs.slides.add_slide(self._layouts["TITLE_ONLY"])
        self.n += 1
        t = s.shapes.title
        t.left, t.top, t.width, t.height = (
            Inches(TITLE_X),
            Inches(title_y or TITLE_Y),
            Inches(TITLE_W),
            Inches(TITLE_H),
        )
        sz = size or 20.5
        while _font(sz, True).getlength(title) / 10.0 > (TITLE_W - 0.2) * 72.0 and sz > 15:
            sz -= 0.5
        tf = t.text_frame
        tf.word_wrap = True
        fill_tf(tf, [P(title, sz, bold=True, color=BLUE, after=0)])
        s.shapes._spTree.append(copy.deepcopy(self._footer))
        s._label = f"slide {self.n + 1} '{title}'"
        return s

    def agenda(self, items: list[str]) -> None:
        s = self.new("AGENDA", 22.2, 0.3)
        textbox(s, BODY_X, 0.95, BODY_W, 4.3, [P(it, 15, bullet=True, after=4) for it in items], s._label)

    def text(self, title: str, paras: list[str], size: float = 15.5, y: float = 0.95) -> None:
        s = self.new(title, 22.2 if title in ("PROBLEM STATEMENT", "ABSTRACT") else None)
        ps = [P(t, size, align="j", bullet=False, after=8) for t in paras]
        textbox(s, BODY_X, y, BODY_W, BOTTOM - y, ps, s._label)

    def bullets(self, title: str, items: list[str], size: float = 14.5, after: float = 7) -> None:
        s = self.new(title, 22.2)
        ps = [P(it, size, bullet=True, after=after, align="j") for it in items]
        textbox(s, BODY_X, 0.95, BODY_W, BOTTOM - 0.95, ps, s._label)

    def module(self, heading: str, techs: list[str], desc: str, desc2: str | None = None) -> None:
        s = self.new("PROPOSED METHODOLOGY", 22.2)
        ps = [
            P(heading, 17, bold=True, color=BLUE, bullet=False, after=6),
            P("Models / Techniques", 16, bold=True, bullet=False, after=3),
            *[P(t, 15.5, bullet=True, after=3) for t in techs],
            P("Description", 16, bold=True, bullet=False, before=8, after=3),
            P(desc, 15.5, align="j", bullet=False, after=4),
        ]
        if desc2:
            ps.append(P(desc2, 15.5, align="j", bullet=False, after=3))
        textbox(s, BODY_X, 0.85, BODY_W, BOTTOM - 0.85, ps, s._label)

    def table(self, title: str, header: list[str], rows: list[list[str]], colw: list[float], size: float = 11.5, hdr_size: float = 12.5, aligns=None, y: float = 0.80, note: str | None = None, floor: float = 9.0, fill_height: bool = False):
        s = self.new(title, 22.2 if title == "LITERATURE SURVEY" else None)
        maxh = BOTTOM - y - (0.42 if note else 0.0)
        aligns = aligns or ["l"] * len(colw)
        sz = size
        while True:
            hdr_h = max(_cell_h(h, colw[i], hdr_size, True) for i, h in enumerate(header))
            rh = [max(_cell_h(c, colw[i], sz, False) for i, c in enumerate(r)) for r in rows]
            total = hdr_h + sum(rh)
            if total <= maxh or sz <= floor:
                break
            sz -= 0.5
            hdr_size = min(hdr_size, sz + 1.0)
        if fill_height and total < maxh and rh:
            extra = maxh - total
            rh = [h + extra / len(rh) for h in rh]
            total = maxh
        if total > maxh:
            WARNINGS.append(f"{s._label}: table {total:.2f} in > {maxh:.2f} in")
        gs = s.shapes.add_table(len(rows) + 1, len(colw), Inches(BODY_X), Inches(y), Inches(sum(colw)), Inches(total))
        t = gs.table
        t._tbl.tblPr.set("bandRow", "0")
        for i, w in enumerate(colw):
            t.columns[i].width = Inches(w)
        t.rows[0].height = Inches(hdr_h)
        for i, h in enumerate(rh):
            t.rows[i + 1].height = Inches(h)
        for j, h in enumerate(header):
            _cell(t.cell(0, j), h, hdr_size, "c", True, "BDBDBD")
        for i, r in enumerate(rows):
            for j, c in enumerate(r):
                _cell(t.cell(i + 1, j), c, sz, aligns[j], False, "FFFFFF")
        if note:
            textbox(s, BODY_X, y + total + 0.05, sum(colw), 0.36, [P(note, 11.5, italic=True, align="c")], s._label)
        return s

    def datasets_slide(self, items: list[tuple[str, list[tuple[str, str]]]], footer_note: str | None = None) -> None:
        s = self.new("DATASETS", 22.2)
        ps: list[dict] = []
        for heading, kv_list in items:
            ps.append(P(heading, 16, bold=True, color=BLUE, bullet=False, after=3, before=4))
            for k, v in kv_list:
                ps.append(P(f"**{k}:** {v}", 14.5, bullet=True, after=3))
        if footer_note:
            ps.append(P(footer_note, 13, italic=True, color=NAVY, bullet=False, before=8, after=0))
        textbox(s, BODY_X, 0.88, BODY_W, BOTTOM - 0.88, ps, s._label)

    def workflow_slide(self, img_path: Path) -> None:
        s = self.new("WORKFLOW", 22.2)
        im = Image.open(img_path)
        w_box, h_box = 9.45, 4.15
        r = min(w_box / im.width, h_box / im.height)
        pw, ph = im.width * r, im.height * r
        px = (10.0 - pw) / 2.0
        py = 0.88 + (h_box - ph) / 2.0
        s.shapes.add_picture(str(img_path), Inches(px), Inches(py), Inches(pw), Inches(ph))
        textbox(
            s,
            BODY_X,
            5.06,
            BODY_W,
            0.28,
            [P("Figure 1: Proposed Dual-Stream Graph-Aware and Statistically Certified DR Screening Pipeline", 11.5, italic=True, align="c", after=0)],
            s._label,
            shrink=False,
        )

    def hardware_slide(self) -> None:
        s = self.new("HARDWARE REQUIREMENTS", 22.2)
        ps = [
            P("Minimum Configuration", 16, bold=True, color=BLUE, bullet=False, after=3),
            P("Processor: Intel Core i5 (10th Gen or above) / AMD Ryzen 5", 14, bullet=True, after=2),
            P("RAM: 16 GB", 14, bullet=True, after=2),
            P("Storage: 100 GB free SSD space", 14, bullet=True, after=2),
            P("GPU: NVIDIA GTX 1650 (4 GB) or CPU-only mode for offline certification analysis", 14, bullet=True, after=6),
            P("Recommended Configuration", 16, bold=True, color=BLUE, bullet=False, before=4, after=3),
            P("Processor: Intel Core i7 (12th Gen or above) / AMD Ryzen 7", 14, bullet=True, after=2),
            P("RAM: 32 GB", 14, bullet=True, after=2),
            P("Storage: 250 GB free SSD space", 14, bullet=True, after=2),
            P("GPU: NVIDIA RTX 3060 (8 GB) or higher with CUDA support", 14, bullet=True, after=2),
            P("Cloud Alternative: Google Colab T4 GPU (16 GB VRAM) using FP16 AMP, LoRA PEFT, and resumable Drive checkpoints", 14, bullet=True, after=2),
        ]
        textbox(s, BODY_X, 0.88, BODY_W, BOTTOM - 0.88, ps, s._label)

    def software_slide(self) -> None:
        s = self.new("SOFTWARE REQUIREMENTS", 22.2)
        left = [
            P("Operating System", 15.5, bold=True, color=BLUE, bullet=False, after=2),
            P("Windows 10/11 (Local Analysis); Ubuntu Linux (Google Colab)", 13.5, bullet=True, after=3),
            P("Programming Language", 15.5, bold=True, color=BLUE, bullet=False, before=5, after=2),
            P("Python 3.10+", 13.5, bullet=True, after=3),
            P("Development Environment", 15.5, bold=True, color=BLUE, bullet=False, before=5, after=2),
            P("Visual Studio Code", 13.5, bullet=True, after=2),
            P("Google Colab / Jupyter Notebook", 13.5, bullet=True, after=3),
            P("Version Control & Experiment Ops", 15.5, bold=True, color=BLUE, bullet=False, before=5, after=2),
            P("Git & GitHub; Google Drive; PyYAML; tqdm", 13.5, bullet=True, after=2),
        ]
        right = [
            P("Deep Learning & Graph Frameworks", 15.5, bold=True, color=BLUE, bullet=False, after=2),
            P("PyTorch (CUDA AMP FP16)", 13.5, bullet=True, after=2),
            P("timm & huggingface_hub (RETFound ViT-L/16)", 13.5, bullet=True, after=2),
            P("PEFT (LoRA Parameter-Efficient Fine-Tuning)", 13.5, bullet=True, after=2),
            P("PyTorch Geometric (torch-geometric GATv2)", 13.5, bullet=True, after=4),
            P("Vision, Data & Statistical Libraries", 15.5, bold=True, color=BLUE, bullet=False, before=4, after=2),
            P("OpenCV, scikit-image & Pillow (Preprocessing & Skeletons)", 13.5, bullet=True, after=2),
            P("NumPy, SciPy, Pandas & PyArrow (Parquet Manifests)", 13.5, bullet=True, after=2),
            P("Scikit-learn & Matplotlib (Certification Metrics & Plots)", 13.5, bullet=True, after=2),
        ]
        textbox(s, 0.34, 0.88, 4.55, BOTTOM - 0.88, left, s._label + " left")
        textbox(s, 5.05, 0.88, 4.61, BOTTOM - 0.88, right, s._label + " right")

    def timeline_slide(self, rows: list[tuple[str, int, int]], done_week: int) -> None:
        months = [("December 2026", 3), ("January 2027", 4), ("February 2027", 4), ("March 2027", 4)]
        weeks = [2, 3, 4] + list(range(1, 5)) * 3
        s = self.new("TIMELINE CHART", 22.2, 0.08)
        nrow = 2 + 2 * len(rows)
        gs = s.shapes.add_table(nrow, 16, Inches(0.22), Inches(0.58), Inches(9.55), Inches(4.35))
        t = gs.table
        t._tbl.tblPr.set("bandRow", "0")
        t.columns[0].width = Inches(2.85)
        for i in range(1, 16):
            t.columns[i].width = Inches(0.446)
        t.rows[0].height = Inches(0.30)
        t.rows[1].height = Inches(0.24)
        for i in range(2, nrow):
            t.rows[i].height = Inches(0.25)
        _cell(t.cell(0, 0), "MONTHS", 8.5, "c", True, "BDBDBD")
        _cell(t.cell(1, 0), "WEEKS", 8.5, "c", True, "FFFFFF")
        c0 = 1
        for name, span in months:
            _cell(t.cell(0, c0), name, 8.5, "c", True, "BDBDBD")
            if span > 1:
                t.cell(0, c0).merge(t.cell(0, c0 + span - 1))
            c0 += span
        for j, wk in enumerate(weeks):
            _cell(t.cell(1, j + 1), str(wk), 8.5, "c", False, "FFFFFF")
        for i, (task, a, b) in enumerate(rows):
            r = 2 + 2 * i
            _cell(t.cell(r, 0), task, 9.0, "l", False, "F3F3F3")
            _cell(t.cell(r + 1, 0), "", 9.0, "l", False, "F3F3F3")
            t.cell(r, 0).merge(t.cell(r + 1, 0))
            for j in range(15):
                planned = a <= j <= b
                _cell(t.cell(r, j + 1), "", 8.5, "c", False, "FF0000" if planned else "F3F3F3")
                if planned and j <= done_week:
                    col = "00FF00"
                elif planned and j == done_week + 1:
                    col = "6D9EEB"
                else:
                    col = "FFFFFF"
                _cell(t.cell(r + 1, j + 1), "", 8.5, "c", False, col)
        lg = s.shapes.add_table(1, 6, Inches(2.1), Inches(5.04), Inches(5.8), Inches(0.28))
        for j, w in enumerate([0.45, 1.35, 0.45, 1.55, 0.45, 1.55]):
            lg.table.columns[j].width = Inches(w)
        lg.table.rows[0].height = Inches(0.28)
        lg.table._tbl.tblPr.set("bandRow", "0")
        for j, (txt, col) in enumerate([
            ("", "FF0000"),
            ("Work Planned", "FFFFFF"),
            ("", "6D9EEB"),
            ("Work In-Progress", "FFFFFF"),
            ("", "00FF00"),
            ("Work Completed", "FFFFFF"),
        ]):
            _cell(lg.table.cell(0, j), txt, 11, "l", False, col)

    def references(self, refs: list[str], per_slide: int = 5) -> None:
        for k in range(0, len(refs), per_slide):
            s = self.new("REFERENCES", 22.2, 0.3)
            ps = [P(f"{k + i + 1}. {r}", 13, bullet=False, after=8, align="j") for i, r in enumerate(refs[k:k + per_slide])]
            textbox(s, BODY_X, 0.90, BODY_W, BOTTOM - 0.90, ps, s._label, floor=10.5)

    def thanks(self) -> None:
        s = self.new("THANK YOU", 28.2, 2.4)
        s.shapes.title.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    def save(self) -> None:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(self.out))
        print(f"Saved {self.out} ({len(self.prs.slides)} slides)")
        if WARNINGS:
            for w in WARNINGS:
                print("  WARN:", w)
        else:
            print("  Layout check: 0 text/table fit warnings")


def render_workflow_diagram(out_png: Path) -> Path:
    """Render a clean 300-DPI dual-stream architecture diagram matching Project 1's visual palette."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.2, 4.9), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def box(x, y, w, h, text, fc="#ECF3FC", ec="#1F3864", tc="#0B1F3A", fs=9.2, fw="bold"):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=1.3",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight=fw,
            color=tc,
            fontfamily="DejaVu Serif",
            linespacing=1.22,
        )

    def arrow(x1, y1, x2, y2, ec="#1F3864", ls="-"):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>,head_width=0.35,head_length=0.55",
                mutation_scale=11,
                lw=1.7,
                color=ec,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
        )

    def ortho_arrow(pts, ec="#1F3864", ls="-"):
        if len(pts) > 2:
            xs = [p[0] for p in pts[:-1]]
            ys = [p[1] for p in pts[:-1]]
            ax.plot(xs, ys, color=ec, lw=1.7, linestyle=ls, solid_joinstyle="round", zorder=4)
        arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], ec=ec, ls=ls)

    # Row 1 (y=41..49): Input -> IQA -> Deterministic Preprocess
    box(4, 41.0, 18, 8.0, "Retinal Fundus\nImage (Raw)")
    box(26, 41.0, 30, 8.0, "Quality Gating (EyeQ)\nEfficientNet-B0: Good / Usable / Reject")
    box(60, 41.0, 38, 8.0, "Deterministic Preprocessing\nCrop + Gamma (1.2) + LAB CLAHE (512×512)")
    arrow(22.4, 45.0, 25.6, 45.0)
    arrow(56.4, 45.0, 59.6, 45.0)

    # Distribution bus down left margin (x=1.4) with zero overlap
    ax.plot([79.0, 79.0, 1.4, 1.4], [40.6, 37.8, 37.8, 18.5], color="#1F3864", lw=1.7, solid_joinstyle="round")
    arrow(1.4, 31.0, 3.6, 31.0, ec="#C55A11")
    arrow(1.4, 18.5, 3.6, 18.5, ec="#1F3864")

    # Row 2A (y=27..35): Semantic Stream
    box(4, 27.0, 28, 8.0, "PhaseAT Augmentation\nY-Channel Fourier Phase Ascent", fc="#FFF4E8", ec="#C55A11", tc="#6B2B00")
    box(37, 27.0, 32, 8.0, "Semantic Stream\nRETFound ViT-L/16 + LoRA PEFT", fc="#ECF3FC", ec="#1F3864")
    arrow(32.4, 31.0, 36.6, 31.0, ec="#C55A11")

    # Row 2B (y=14.5..22.5): Vascular-Topology Stream
    box(4, 14.5, 17, 8.0, "LW-Net Seg.\nVessel Prob. Map", fc="#ECF3FC", ec="#1F3864")
    box(25, 14.5, 21, 8.0, "Vessel Graph Builder\nSkeleton & Tortuosity", fc="#ECF3FC", ec="#1F3864")
    box(50, 14.5, 19, 8.0, "3-Layer GATv2\nEncoder (256-d)", fc="#ECF3FC", ec="#1F3864")
    arrow(21.4, 18.5, 24.6, 18.5)
    arrow(46.4, 18.5, 49.6, 18.5)

    # Merge box on right (x=74..98, y=20..29.5): Fusion + CORN
    box(74, 20.0, 24, 9.5, "Cross-Modal Fusion\n& CORN Ordinal Head", fc="#EDF7F1", ec="#1D5E3A", tc="#0F3A22")
    ortho_arrow([(69.4, 31.0), (71.7, 31.0), (71.7, 26.5), (73.6, 26.5)], ec="#1D5E3A")
    ortho_arrow([(69.4, 18.5), (71.7, 18.5), (71.7, 23.0), (73.6, 23.0)], ec="#1D5E3A")

    # Row 3 (y=1.8..9.8): Calibration Pool -> Statistical Certification -> Triage Output
    box(4, 1.8, 22, 8.0, "Calibration Pool\nQuality × Camera", fc="#FFF4E8", ec="#C55A11", tc="#6B2B00", fs=8.8)
    box(31, 1.8, 34, 8.0, "Statistical Certification Layer\nLTT Gate + Mondrian + OCP", fc="#EDF7F1", ec="#1D5E3A", tc="#0F3A22")
    box(70, 1.8, 28, 8.0, "Clinical Screening Output\nGrade Set [l, u] & Refer / Abstain", fc="#EDF7F1", ec="#1D5E3A", tc="#0F3A22")

    ortho_arrow([(86.0, 19.6), (86.0, 12.1), (48.0, 12.1), (48.0, 10.2)], ec="#1D5E3A")
    arrow(26.4, 5.8, 30.6, 5.8, ec="#C55A11")
    arrow(65.4, 5.8, 69.6, 5.8, ec="#1D5E3A")

    plt.tight_layout(pad=0.15)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build 23I820 Zeroth Review PPTX")
    parser.add_argument("--out", type=Path, default=OUT_PPTX, help="Output .pptx path")
    args = parser.parse_args(argv)
    out_pptx = Path(args.out)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    wf_png = DOCS_DIR / "_tmp_workflow_diagram.png"
    render_workflow_diagram(wf_png)

    d = Deck(out_pptx)

    # Slide 2: Agenda
    d.agenda([
        "Problem Statement",
        "Abstract",
        "Literature Survey",
        "Drawbacks of Existing Systems",
        "Proposed Methodology",
        "Workflow",
        "Datasets",
        "Hardware Requirements",
        "Software Requirements",
        "Timeline Chart",
        "References",
    ])

    # Slide 3: Problem Statement
    d.text("PROBLEM STATEMENT", [
        "Automated deep learning models for Diabetic Retinopathy (DR) grading achieve strong in-domain accuracy, "
        "yet safe clinical deployment remains limited by cross-camera domain shift when models encounter unseen clinics, "
        "imaging hardware, illumination conditions, and patient demographics.",
        "Appearance-only convolutional and transformer models struggle to separate subtle severe non-proliferative DR "
        "(Grade 3) from early proliferative neovascularization (Grade 4) using pixel textures alone, and often overfit "
        "to device-specific amplitude statistics rather than true microvascular pathology.",
        "Conventional screening pipelines output deterministic labels or heuristic confidence thresholds with no "
        "finite-sample risk control, allowing global average metrics to conceal high error rates across degraded "
        "image quality tiers and minority camera subgroups. This project proposes a graph-aware, domain-robust, and "
        "statistically certified DR screening framework to address these gaps.",
    ], size=15.0)

    # Slide 4: Abstract (faithful to Project_Abstract_II-v3.docx)
    d.text("ABSTRACT", [
        "Diabetic Retinopathy (DR) is a progressive microvascular complication of diabetes and a leading cause of "
        "preventable blindness worldwide. This project proposes a Graph-Aware Reliable Framework for Diabetic "
        "Retinopathy Screening that is domain-robust, anatomy-aware, and subgroup-certified across heterogeneous "
        "clinical cohorts.",
        "Building upon image quality assessment (EfficientNet-B0 on EyeQ), deterministic preprocessing (fundus crop, "
        "Gamma correction, and CLAHE), and vessel segmentation (LW-Net), the proposed framework introduces a "
        "dual-stream design: a Vascular-Topology Graph Attention Network (GAT) encoding bifurcations, endpoints, "
        "caliber, and tortuosity alongside a parameter-efficient RETFound (ViT-L/16 + LoRA) semantic stream trained "
        "with Fourier phase adversarial augmentation (PhaseAT), fused via cross-modal attention and Conditional "
        "Ordinal Regression (CORN).",
        "To deliver clinically dependable triage, a statistical certification layer will integrate Learn-then-Test (LTT) "
        "exact binomial risk control, Mondrian calibration across quality tiers and camera families, and Ordinal "
        "Conformal Prediction (OCP) for contiguous grade sets, evaluated via controlled ablations and a single blind "
        "external test on Messidor-2.",
    ], size=14.8)

    # Slides 5-7: Literature Survey (3 slides, 2 papers/slide)
    lit_hdr = ["S.No", "Title & Authors", "Journal / Year", "Methodology", "Inference", "Drawback"]
    lit_cols = [0.50, 2.15, 1.40, 1.85, 1.65, 1.77]
    lit_aligns = ["c", "l", "l", "l", "l", "l"]
    lit_rows = [
        [
            "1.",
            "A foundation model for generalizable disease detection from retinal images\n\nY. Zhou, M. A. Chia, S. K. Wagner et al.",
            "Nature, vol. 622, pp. 156–163, 2023",
            "Self-supervised Masked Autoencoder (ViT-Large) pretrained on 1.6M unlabeled retinal fundus and OCT images (RETFound).",
            "Learns label-efficient generalizable retinal representations that adapt to ocular grading tasks via fine-tuning.",
            "Lacks explicit vascular topology encoding, Fourier domain regularization, and formal risk guarantees.",
        ],
        [
            "2.",
            "PhaseAT: Fourier Phase Adversarial Training for Medical Image Domain Generalization\n\nA. Sharshar, A. Hanif, N. K. Kummari, M. Yaqub, M. Guizani",
            "MICCAI\narXiv:2610.01807\n2026",
            "Applies bounded, saliency-masked adversarial perturbations to the luminance Fourier phase spectrum while keeping amplitude fixed.",
            "Suppresses reliance on fragile scanner style cues and enforces invariance to structural frequency shifts across sites.",
            "Focused purely on image-level augmentation without explicit anatomical graph modeling or certified abstention.",
        ],
        [
            "3.",
            "Graph Attention Networks\n\nP. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio",
            "Proc. ICLR, 2018",
            "Computes masked self-attention over node neighborhoods to assign dynamic importance weights across irregular graph edges.",
            "Inductively captures relational geometry and edge-attributed topology regardless of graph size or node ordering.",
            "Requires a well-defined vascular graph extraction pipeline and provides no built-in statistical calibration.",
        ],
        [
            "4.",
            "Deep Neural Networks for Rank-Consistent Ordinal Regression Based on Conditional Probabilities\n\nX. Shi, W. Cao, S. Raschka",
            "Pattern Analysis and Applications, vol. 26, 2023",
            "Decomposes ordinal grading into sequential conditional binary tasks calibrated via the probability chain rule (CORN).",
            "Guarantees rank-consistent severity predictions without restricting final-layer weight expressiveness.",
            "Produces point or marginal probabilities only, without finite-sample safety guarantees or subgroup control.",
        ],
        [
            "5.",
            "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control\n\nA. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei",
            "arXiv:2110.01052 (Ann. Appl. Stat.), 2021",
            "Reframes threshold calibration as multiple hypothesis testing with exact finite-sample p-values via fixed-sequence testing.",
            "Controls any selective or false-discovery risk on any black-box model with probability at least 1 − δ.",
            "Provides one global risk guarantee and does not construct ordinal prediction intervals or subgroup thresholds alone.",
        ],
        [
            "6.",
            "Reliable Conformal Prediction for Ordinal Classification Using the Ranked Probability Score\n\nS. Haas, L. Killmaier, A. Javanmardi, E. Hüllermeier",
            "Proc. UAI\narXiv:2606.24959\n2026",
            "Uses the Ranked Probability Score over cumulative distributions to construct conformal prediction sets for ordered labels.",
            "Generates contiguous severity intervals [l, u] aligned with ordinal error severity and distribution-free coverage.",
            "Relies on marginal exchangeability unless paired with Mondrian subgroup conditioning and quality gating.",
        ],
    ]
    for idx in range(0, len(lit_rows), 2):
        d.table("LITERATURE SURVEY", lit_hdr, lit_rows[idx:idx + 2], lit_cols, size=12.5, hdr_size=13.0, aligns=lit_aligns, y=0.80, fill_height=True)

    # Slide 8: Drawbacks of Existing Systems (5 concise points)
    d.bullets("DRAWBACKS OF EXISTING SYSTEMS", [
        "**Domain Shift Vulnerability:** Standard appearance-based DR models overfit to camera illumination, field-of-view, and scanner amplitude traits, causing performance drops on unseen clinical cohorts.",
        "**Neglect of Explicit Vascular Topology:** Pure CNN and patch-based ViT classifiers miss explicit microvascular morphology—such as vessel caliber variations, branching density, and tortuosity—needed to distinguish Grade 3 vs. Grade 4 DR.",
        "**Rank-Inconsistent Severity Errors:** Conventional multi-class cross-entropy treats DR grades 0–4 as unordered categories, failing to penalize clinically severe misgradings across non-adjacent stages.",
        "**Unreliable Heuristic Abstention:** Softmax confidence and ad-hoc uncertainty thresholds offer no finite-sample guarantees against referable-DR misses or severe grading errors.",
        "**Subgroup Safety Blind Spots:** Global evaluation averages and marginal calibration conceal elevated error rates on lower-quality (Usable) scans and specific camera families.",
    ], size=14.2, after=7)

    # Slides 9-12: Proposed Methodology (4 module slides)
    d.module(
        "MODULE 1: Quality Gating, Preprocessing & Vessel Extraction",
        [
            "EfficientNet-B0 Retinal Image Quality Assessment (EyeQ: Good / Usable / Reject)",
            "Deterministic Preprocessing: Fundus Crop, Gamma Correction (γ = 1.2) & LAB L-Channel CLAHE",
            "Pretrained Little W-Net (LW-Net) Vessel Probability Extraction",
        ],
        "Incoming retinal fundus images will first be gated by an EfficientNet-B0 EyeQ model into Good, Usable, "
        "and Reject tiers so ungradable scans are flagged early. Accepted images undergo deterministic preprocessing—"
        "automated fundus cropping, Gamma correction (γ = 1.2), and LAB L-channel CLAHE—to standardize illumination "
        "into canonical 512×512 RGB frames without double-preprocessing.",
        "A frozen pretrained LW-Net segmentation network will then extract pixel-wise retinal vessel probability maps "
        "and cache them efficiently as upstream structural priors for vascular graph construction.",
    )
    d.module(
        "MODULE 2: Vascular-Topology Graph Stream",
        [
            "Vessel Thresholding, Morphological Cleanup & Medial-Axis Skeletonization",
            "Euclidean Distance Transform & Graph Extraction (Bifurcations, Endpoints, Tortuosity)",
            "3-Layer Edge-Attributed GATv2 Topology Encoder (256-d Structural Embedding)",
        ],
        "Retinal vessel probability maps will be thresholded, morphologically cleaned, and reduced to 1-pixel medial-axis "
        "skeletons paired with Euclidean distance transforms for local lumen caliber estimation. Mathematical graphs are "
        "built with nodes at vessel bifurcations (degree ≥ 3) and endpoints (degree = 1), carrying normalized spatial "
        "coordinates, node degree, caliber, mean vessel probability, and local branching density.",
        "Graph edges trace skeleton segments between nodes with Euclidean length, arc length, vascular tortuosity, "
        "mean caliber, and edge probability, processed by a 3-layer residual GATv2 encoder into a 256-d anatomical representation.",
    )
    d.module(
        "MODULE 3: Domain-Robust Semantic Stream & Cross-Modal Fusion",
        [
            "RETFound ViT-Large/16 Backbone with Frozen Base Weights & PEFT LoRA (qkv, proj)",
            "PhaseAT: YCbCr Luminance Fourier Phase Adversarial Training (Amplitude Fixed)",
            "Bidirectional Cross-Modal Attention Fusion & CORN Ordinal Classification Head",
        ],
        "To preserve broad retinal foundation knowledge under 16 GB T4 VRAM constraints, RETFound ViT-L/16 will be "
        "adapted using low-rank LoRA adapters (with gradient checkpointing and FP16 AMP). During training, PhaseAT "
        "applies saliency-masked adversarial perturbations exclusively to the Y-channel Fourier phase spectrum while "
        "holding scanner amplitude fixed, regularizing the network against camera style shifts.",
        "Semantic patch/CLS tokens and vascular GAT node embeddings are combined via cross-modal attention fusion and "
        "mapped through a 4-logit Conditional Ordinal Regression (CORN) head enforcing rank-consistent 5-grade DR probabilities.",
    )
    d.module(
        "MODULE 4: Certified Screening & Triage Layer",
        [
            "MedGate-Inspired Risk Score Scaling & Calibration Interface",
            "Learn-then-Test (LTT) Exact One-Sided Binomial Risk Control",
            "Mondrian Per-Subgroup Calibration (Quality Tier × Camera Family) & Ordinal Conformal Prediction (OCP)",
        ],
        "Instead of relying on uncalibrated probabilities, the certification layer will apply Learn-then-Test (LTT) with "
        "fixed-sequence exact binomial testing on a held-out calibration split to select operating thresholds that "
        "bound selective referable-DR and severe-grade risk below target level α with confidence 1 − δ.",
        "Mondrian stratification will enforce independent thresholds across EyeQ quality tiers (Good vs. Usable) and "
        "camera/dataset families, while Ordinal Conformal Prediction (OCP) converts CORN probabilities into contiguous "
        "severity sets [l(x), u(x)] ⊆ {0..4} for coverage-guaranteed triage and clinician referral.",
    )

    # Slide 13: Workflow Diagram
    d.workflow_slide(wf_png)

    # Slides 14-16: Datasets (2 + 2 + 1)
    d.datasets_slide([
        ("1. APTOS 2019 Blindness Detection", [
            ("Scale & Labels", "3,662 retinal fundus photographs graded across five ICDR DR severity levels (0: No DR to 4: Proliferative DR); 2,921 train / 730 validation frames planned."),
            ("Planned Role", "High-contrast source-domain training and validation cohort with joint 1:2 epoch-level sampling alongside EyePACS."),
        ]),
        ("2. EyePACS (with EyeQ Quality Annotations)", [
            ("Scale & Labels", "~35,122 curated preprocessed frames (31,610 train / 3,512 validation) from the large-scale EyePACS screening repository, joined with EyeQ 3-tier quality labels (28,792 annotated scans: Good / Usable / Reject)."),
            ("Planned Role", "Primary multi-site training/validation backbone capturing broad clinical camera noise and driving quality-tier Mondrian stratification."),
        ]),
    ])
    d.datasets_slide([
        ("3. DDR (Diabetic Retinopathy Dataset)", [
            ("Scale & Labels", "3,725 grading test images (3,540 primary curated population / 3,725 broader cohort) spanning 5 DR severity levels with camera-family metadata."),
            ("Planned Role", "Out-of-distribution external benchmark to assess cross-population domain generalization and camera-family subgroup safety."),
        ]),
        ("4. IDRiD (Indian Diabetic Retinopathy Image Dataset)", [
            ("Scale & Labels", "103 official grading test images (from the 516-image clinical cohort) acquired with a Kowa VX-10 alpha fundus camera."),
            ("Planned Role", "Strict external clinical evaluation cohort with strict raw-path enforcement to prevent double preprocessing."),
        ]),
    ])
    d.datasets_slide([
        ("5. Messidor-2 (Blind Held-Out Final Evaluation Cohort)", [
            ("Scale & Labels", "1,748 macula-centered retinal fundus images collected across French ophthalmology centers with adjudicated 5-grade DR severity and gradability annotations."),
            ("Planned Role", "Strictly quarantined held-out blind test set—isolated from all preprocessing inspection, hyperparameter tuning, ablation selection, and threshold calibration—evaluated once only after locking final models and certification rules."),
        ]),
    ], footer_note="Protocol Safeguard: Stages 00–04 strictly isolate and block any read access to Messidor-2 until final locked inference.")

    # Slide 17: Hardware Requirements
    d.hardware_slide()

    # Slide 18: Software Requirements
    d.software_slide()

    # Slide 19: Timeline Chart (non-overlapping sequential weeks 0..14; Dec wk 2-3 done, Dec wk 4 in progress)
    timeline_rows = [
        ("Literature Review & Architecture Design", 0, 2),
        ("Data Curation, IQA Gating & Preprocessing", 3, 4),
        ("Vessel Segmentation & Topology Graph Extraction", 5, 6),
        ("Dual-Stream Training (RETFound + PhaseAT + GAT)", 7, 9),
        ("Controlled Ablations & LTT / Mondrian / OCP", 10, 11),
        ("External Evaluation & Blind Messidor-2 Test", 12, 13),
        ("Documentation, Report & Final Review", 14, 14),
    ]
    d.timeline_slide(timeline_rows, done_week=1)

    # Slides 20-21: References (IEEE format, 5 per slide)
    refs = [
        'Y. Zhou, M. A. Chia, S. K. Wagner et al., "A foundation model for generalizable disease detection from retinal images," Nature, vol. 622, pp. 156–163, 2023.',
        'A. Sharshar, A. Hanif, N. K. Kummari, M. Yaqub, and M. Guizani, "PhaseAT: Fourier Phase Adversarial Training for Medical Image Domain Generalization," Proc. MICCAI / arXiv:2610.01807, 2026.',
        'P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph Attention Networks," Proc. Int. Conf. on Learning Representations (ICLR), 2018.',
        'X. Shi, W. Cao, and S. Raschka, "Deep Neural Networks for Rank-Consistent Ordinal Regression Based on Conditional Probabilities," Pattern Analysis and Applications, vol. 26, 2023.',
        'A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, and L. Lei, "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control," arXiv:2110.01052, 2021 (Annals of Applied Statistics, 2025).',
        'S. Haas, L. Killmaier, A. Javanmardi, and E. Hüllermeier, "Reliable Conformal Prediction for Ordinal Classification Using the Ranked Probability Score," Proc. UAI / arXiv:2606.24959, 2026.',
        'V. Vovk, "Conditional Validity of Inductive Conformal Predictors," Proc. Asian Conf. on Machine Learning (ACML), PMLR vol. 25, pp. 475–490, 2012 (Mondrian conformal prediction).',
        'A. Galdran, A. Anjos, J. Dolz, H. Chakor, H. Lombaert, and I. Ben Ayed, "State-of-the-art retinal vessel segmentation with minimalistic models," Scientific Reports, vol. 12, 2022.',
        'H. Fu, B. Wang, J. Shen, S. Cui, Y. Xu, J. Liu, and L. Shao, "Evaluation of Retinal Image Quality Assessment Networks in Different Color-Spaces," Proc. MICCAI, pp. 48–56, 2019.',
        'S. Brody, U. Alon, and E. Yahav, "How Attentive are Graph Attention Networks?" Proc. Int. Conf. on Learning Representations (ICLR), 2022.',
    ]
    d.references(refs, per_slide=5)

    # Slide 22: Thank You
    d.thanks()
    d.save()

    try:
        wf_png.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    main()
