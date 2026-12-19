"""Rough text-fit QA: wraps each text frame with real fonts and flags boxes whose text height exceeds the shape."""
import sys
from pptx import Presentation
from pptx.util import Emu
from PIL import ImageFont
F = "C:/Windows/Fonts/"
fonts = {}
def font(face, size, bold):
    key = (face, round(size * 4), bold)
    if key not in fonts:
        f = {"Cambria": "cambria", "Calibri": "calibri"}.get(face, "calibri") + ("b" if bold else "") + ".ttf"
        fonts[key] = ImageFont.truetype(F + f, int(size * 4))
    return fonts[key]
def wrap_h(tf, w_pt, default=14):
    total = 0
    for p in tf.paragraphs:
        runs = [(r.text, r.font.size.pt if r.font.size else default, bool(r.font.bold), "Cambria" if (r.font.name or "").startswith("Cam") else "Calibri") for r in p.runs]
        if not runs:
            total += default * 1.2; continue
        size = max(r[1] for r in runs)
        words = []
        for t, s, b, fc in runs:
            for wd in t.replace("\n", " ").split(" "):
                words.append((wd, s, b, fc))
        lines, cur = 1, 0.0
        for wd, s, b, fc in words:
            wl = font(fc, s, b).getlength(wd + " ") / 4
            if cur + wl > w_pt + 2 and cur > 0:
                lines += 1; cur = wl
            else:
                cur += wl
        total += lines * size * 1.2 + 8  # + paragraph spacing allowance
    return total
prs = Presentation(sys.argv[1])
bad = 0
for i, sl in enumerate(prs.slides, 1):
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip() and sh.width:
            w = Emu(sh.width).pt - 0; h = Emu(sh.height).pt
            tf = sh.text_frame
            m = (tf.margin_left or 0) + (tf.margin_right or 0)
            need = wrap_h(tf, w - Emu(m).pt)
            if need > h * 1.03 + 4:
                bad += 1
                print(f"slide {i}: '{sh.name}' needs {need:.0f}pt has {h:.0f}pt :: {tf.text[:60]!r}")
        if sh.has_table:
            tbl = sh.table; tot = 0
            for r in tbl.rows:
                rh = Emu(r.height).pt; mx = rh
                for ci, c in enumerate(r.cells):
                    cw = Emu(tbl.columns[ci].width).pt - 11
                    mx = max(mx, wrap_h(c.text_frame, cw) - 8 * len(c.text_frame.paragraphs) + 6 + 0)
                tot += mx
            bottom = Emu(sh.top).pt + tot
            if bottom > 7.0 * 72:
                bad += 1; print(f"slide {i}: table '{sh.name}' est bottom {bottom/72:.2f}in")
print("flagged:", bad)
