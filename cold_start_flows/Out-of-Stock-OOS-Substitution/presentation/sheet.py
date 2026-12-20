import sys
from PIL import Image
from pathlib import Path
R=Path(__file__).parent/"_render"; S=Path(r"C:/Users/RamaKrishna/AppData/Local/Temp/claude/s/841704193742/scratchpad")
a,b,name=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
cols=int(sys.argv[4]) if len(sys.argv)>4 else 3; w=int(sys.argv[5]) if len(sys.argv)>5 else 640
files=sorted(R.glob("slide_*.png"))[a-1:b]
h=int(w*9/16); rows=(len(files)+cols-1)//cols
sh=Image.new("RGB",(cols*(w+8),rows*(h+8)),"white")
for k,f in enumerate(files): sh.paste(Image.open(f).convert("RGB").resize((w,h)),((k%cols)*(w+8),(k//cols)*(h+8)))
sh.save(S/name)
