import sys
from PIL import Image
W = sys.argv[1]
cols = [(55, 307), (330, 583), (606, 858), (881, 1133), (1156, 1409)]
rows = [(85, 338), (375, 627), (664, 917)]
pick = {"ctl_plain": (0, 0), "lora_plain": (1, 0), "lora_out": (1, 3), "lora_cup": (1, 4), "real": (2, 0)}
for o in ["obj012", "obj037", "obj041", "obj046"]:
    im = Image.open(f"{W}/src/{o}.png").convert("RGB")
    for k, (r, c) in pick.items():
        (c0, c1), (r0, r1) = cols[c], rows[r]
        im.crop((c0, r0, c1, r1)).resize((252, 252), Image.LANCZOS).save(f"{W}/figs/tiles/{o}_{k}.jpg", quality=90)
d = Image.open(f"{W}/src/dev_curves.png").convert("RGB")
d.crop((0, 48, d.size[0], d.size[1])).save(f"{W}/figs/dev_curves.png")
for f in ["fig1_committor.png", "fig2_repair.png", "fig4_cost.png"]:
    Image.open(f"{W}/src/{f}").convert("RGB").save(f"{W}/figs/{f}")
Image.open(f"{W}/src/p5-000.jpg").save(f"{W}/figs/surfer.jpg", quality=92)
print("ok")
