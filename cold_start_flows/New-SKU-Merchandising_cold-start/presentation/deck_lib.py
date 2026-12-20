"""Small python-pptx helper library: consistent 16:9 layout, text, tables, images, boxes and arrows."""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

NAVY, BLUE, RED, GREEN = "14213D", "1F77B4", "D62728", "2E7D32"
GREY, LIGHT, PURPLE, ORANGE, WHITE, INK = "6B7280", "F3F4F6", "A23BB5", "E08A00", "FFFFFF", "1F2937"
MID = "E5E7EB"
FONT = "Calibri"
W, H = 13.333, 7.5


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


class Deck:
    def __init__(self, footer: str) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.footer = footer
        self.n = 0
        self.index: List[Tuple[int, str, str]] = []   # (slide no, section, title)

    # ------------------------------------------------------------------ slides
    def slide(self, title: str, section: str = "", notes: str = "", subtitle: str = "", register: bool = True):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.n += 1
        if register:
            self.index.append((self.n, section, title))
        # header
        rect(s, 0, 0, W, 0.08, NAVY)
        text(s, 0.5, 0.22, 10.6, 0.7, title, size=26, bold=True, color=NAVY)
        if subtitle:
            text(s, 0.5, 0.88, 12.2, 0.4, subtitle, size=13, color=GREY)
        if section:
            text(s, 9.3, 0.14, 3.6, 0.3, section.upper(), size=9, color=GREY, align="right", bold=True)
        line(s, 0.5, 1.32, W - 0.5, 1.32, MID, 1.0)
        # footer
        text(s, 0.5, 7.1, 8, 0.3, self.footer, size=9, color=GREY)
        text(s, W - 1.5, 7.1, 1.0, 0.3, str(self.n), size=9, color=GREY, align="right")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def divider(self, title: str, subtitle: str = "", color: str = NAVY, section: str = ""):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.n += 1
        self.index.append((self.n, section or title, title))
        rect(s, 0, 0, W, H, color)
        rect(s, 0.8, 3.0, 0.12, 1.5, ORANGE)
        text(s, 1.2, 2.9, 11, 1.1, title, size=44, bold=True, color=WHITE)
        if subtitle:
            text(s, 1.2, 4.0, 11, 1.0, subtitle, size=20, color="D1D5DB")
        text(s, W - 1.5, 7.1, 1.0, 0.3, str(self.n), size=9, color="D1D5DB", align="right")
        return s

    def move(self, old: int, new: int) -> None:
        """Move slide at 0-based index `old` to position `new`."""
        lst = self.prs.slides._sldIdLst
        el = list(lst)[old]
        lst.remove(el)
        lst.insert(new, el)

    def save(self, path: Union[str, Path]) -> None:
        self.prs.save(str(path))


# ---------------------------------------------------------------------- primitives
def _set_font(run, size: float, bold: bool = False, color: str = INK, italic: bool = False, name: str = FONT) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = name
    run.font.color.rgb = rgb(color)


def text(slide, x, y, w, h, content: Union[str, Sequence[Any]], size: float = 14, bold: bool = False, color: str = INK,
         align: str = "left", anchor: str = "top", italic: bool = False, wrap: bool = True, line_spacing: float = 1.0):
    """content: str, or list of paragraphs; a paragraph is str or list of (text, {opts}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    paras = [content] if isinstance(content, str) else list(content)
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        para.line_spacing = line_spacing
        runs = [(p, {})] if isinstance(p, str) else p
        for t, o in runs:
            r = para.add_run()
            r.text = t
            _set_font(r, o.get("size", size), o.get("bold", bold), o.get("color", color), o.get("italic", italic))
    return tb


def bullets(slide, x, y, w, h, items: Sequence[Union[str, Tuple[str, int]]], size: float = 15, color: str = INK,
            gap: float = 4, bold_prefix: bool = True):
    """items: 'text' or ('text', level). 'Label: rest' renders the label bold when bold_prefix."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    for i, it in enumerate(items):
        t, lvl = (it, 0) if isinstance(it, str) else it
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(gap)
        pPr = para._p.get_or_add_pPr()
        indent = 0.22
        pPr.set("marL", str(int(Inches(indent * (lvl + 1)))))
        pPr.set("indent", str(int(-Inches(indent))))
        for tag in ("a:buNone", "a:buChar"):
            for e in pPr.findall(qn(tag)):
                pPr.remove(e)
        bu = etree.SubElement(pPr, qn("a:buChar"))
        bu.set("char", "•" if lvl == 0 else "–")
        sz = size - 2 * lvl
        if bold_prefix and ": " in t and len(t.split(": ")[0]) < 40:
            a, b = t.split(": ", 1)
            r = para.add_run(); r.text = a + ": "; _set_font(r, sz, True, color)
            r = para.add_run(); r.text = b; _set_font(r, sz, False, color)
        else:
            r = para.add_run(); r.text = t; _set_font(r, sz, False, color)
    return tb


def rect(slide, x, y, w, h, fill: str, line_color: Optional[str] = None, shape=MSO_SHAPE.RECTANGLE, line_w: float = 0.75):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line_color:
        s.line.color.rgb = rgb(line_color)
        s.line.width = Pt(line_w)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def box(slide, x, y, w, h, content: Union[str, Sequence[Any]], fill: str = LIGHT, color: str = INK, size: float = 12,
        bold: bool = False, line_color: Optional[str] = None, align: str = "center", anchor: str = "middle", round_: bool = True):
    s = rect(slide, x, y, w, h, fill, line_color, MSO_SHAPE.ROUNDED_RECTANGLE if round_ else MSO_SHAPE.RECTANGLE)
    if round_:
        s.adjustments[0] = 0.08
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE}[anchor]
    paras = [content] if isinstance(content, str) else list(content)
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER}[align]
        runs = [(p, {})] if isinstance(p, str) else p
        for t, o in runs:
            r = para.add_run()
            r.text = t
            _set_font(r, o.get("size", size), o.get("bold", bold), o.get("color", color))
    return s


def line(slide, x1, y1, x2, y2, color: str = GREY, width: float = 1.5, arrow: bool = False, dash: bool = False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        d = etree.SubElement(ln, qn("a:prstDash")); d.set("val", "dash")
    if arrow:
        t = etree.SubElement(ln, qn("a:tailEnd")); t.set("type", "triangle"); t.set("w", "med"); t.set("len", "med")
    return c


def arrow(slide, x1, y1, x2, y2, color: str = GREY, width: float = 1.75, dash: bool = False):
    return line(slide, x1, y1, x2, y2, color, width, arrow=True, dash=dash)


def kpi(slide, x, y, w, h, value: str, label: str, color: str = BLUE, sub: str = ""):
    rect(slide, x, y, w, h, WHITE, MID, MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.06
    rect(slide, x, y + 0.12, 0.08, h - 0.24, color)
    text(slide, x + 0.18, y + 0.08, w - 0.25, h * 0.5, value, size=26, bold=True, color=color)
    text(slide, x + 0.18, y + h * 0.52, w - 0.25, h * 0.45, [label] + ([[(sub, {"size": 10, "color": GREY})]] if sub else []),
         size=11, color=INK)


def image(slide, path: Union[str, Path], x, y, w, h, align: str = "center", border: bool = True):
    """Fit image inside the (x,y,w,h) box preserving aspect ratio."""
    with Image.open(path) as im:
        iw, ih = im.size
    r = min(w / iw, h / ih)
    pw, ph = iw * r, ih * r
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if border:
        pic.line.color.rgb = rgb(MID)
        pic.line.width = Pt(0.75)
    return pic


def table(slide, x, y, w, data: Sequence[Sequence[Any]], col_w: Optional[Sequence[float]] = None, size: float = 11,
          row_h: float = 0.3, header_fill: str = NAVY, zebra: bool = True, align: Optional[Sequence[str]] = None,
          bold_first_col: bool = False, highlight_rows: Sequence[int] = (), highlight_fill: str = "FDECEA",
          color_cells: Optional[dict] = None):
    rows, cols = len(data), len(data[0])
    shp = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "1"); tblPr.set("bandRow", "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # "No Style, Table Grid"-like neutral; we paint cells ourselves
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(w * cw / tot)
    for r in range(rows):
        tbl.rows[r].height = Inches(row_h)
        for c in range(cols):
            cell = tbl.cell(r, c)
            val = data[r][c]
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            para = tf.paragraphs[0]
            al = (align[c] if align else ("left" if c == 0 else "center"))
            para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[al]
            run = para.add_run()
            run.text = "" if val is None else str(val)
            if r == 0:
                _set_font(run, size, True, WHITE)
                cell.fill.solid(); cell.fill.fore_color.rgb = rgb(header_fill)
            else:
                col = INK
                if color_cells and (r, c) in color_cells:
                    col = color_cells[(r, c)]
                _set_font(run, size, bold_first_col and c == 0, col)
                cell.fill.solid()
                if r in highlight_rows:
                    cell.fill.fore_color.rgb = rgb(highlight_fill)
                else:
                    cell.fill.fore_color.rgb = rgb(LIGHT if (zebra and r % 2 == 0) else WHITE)
    return shp


def chevrons(slide, x, y, w, h, labels: Sequence[str], fills: Sequence[str], size: float = 12, gap: float = 0.05):
    n = len(labels)
    cw = (w - gap * (n - 1)) / n
    for i, (lab, f) in enumerate(zip(labels, fills)):
        s = rect(slide, x + i * (cw + gap), y, cw, h, f, None, MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON)
        s.adjustments[0] = 0.25
        tf = s.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.25 if i else 0.1); tf.margin_right = Inches(0.2)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = lab; _set_font(r, size, True, WHITE)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
