"""Export every slide to PNG through PowerPoint (COM) for visual QA -> presentation/_render/slide_NNN.png"""
import sys
from pathlib import Path
import win32com.client

here = Path(__file__).resolve().parent
src = here / "OOS_Substitution_Engine_Presentation.pptx"
out = here / "_render"
out.mkdir(exist_ok=True)
for f in out.glob("slide_*.png"):
    f.unlink()
app = win32com.client.Dispatch("PowerPoint.Application")
pres = app.Presentations.Open(str(src), True, False, False)
try:
    n = pres.Slides.Count
    for i in range(1, n + 1):
        pres.Slides(i).Export(str(out / ("slide_%03d.png" % i)), "PNG", 1600, 900)
    print("exported", n)
finally:
    pres.Close()
    app.Quit()
