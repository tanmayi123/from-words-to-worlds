import sys
from PIL import Image
W = sys.argv[1]
models = ["clip", "cc", "bert", "t5"]
g = Image.open(W + "/src/praniti_v2_failure_gallery.png").convert("RGB")
gc = [(566, 931), (962, 1327), (1358, 1723), (1755, 2120), (2151, 2516)]
gr = [(252, 616), (639, 1003), (1026, 1390), (1412, 1777), (1799, 2163), (2186, 2550)]
for i, (r0, r1) in enumerate(gr):
    for j, (c0, c1) in enumerate(gc):
        name = ["real"] + models
        g.crop((c0, r0, c1, r1)).resize((320, 320), Image.LANCZOS).save(f"{W}/figs/tiles/gal_r{i+1}_{name[j]}.jpg", quality=90)
p = Image.open(W + "/src/guidance_panel.png").convert("RGB")
pc = [(57, 349), (471, 763), (884, 1176)]
pr = [(162, 454), (559, 851), (956, 1247), (1352, 1644), (1749, 2041), (2146, 2438), (2543, 2834), (2939, 3231)]
gs = ["g3", "g7.5", "g12"]
for i, (r0, r1) in enumerate(pr):
    cap = "woman" if i < 4 else "horse"; m = models[i % 4]
    for j, (c0, c1) in enumerate(pc):
        p.crop((c0, r0, c1, r1)).resize((292, 292), Image.LANCZOS).save(f"{W}/figs/tiles/guid_{cap}_{m}_{gs[j].replace('.', 'p')}.jpg", quality=90)
# preview of the horse block: rows guidance, cols models
prev = Image.new("RGB", (4 * 150, 3 * 150), "white")
for j, m in enumerate(models):
    for i, gg in enumerate(["g3", "g7p5", "g12"]):
        prev.paste(Image.open(f"{W}/figs/tiles/guid_horse_{m}_{gg}.jpg").resize((148, 148)), (j * 150, i * 150))
prev.save(W + "/peek5.png")
prev = Image.new("RGB", (4 * 150, 3 * 150), "white")
for j, m in enumerate(models):
    for i, gg in enumerate(["g3", "g7p5", "g12"]):
        prev.paste(Image.open(f"{W}/figs/tiles/guid_woman_{m}_{gg}.jpg").resize((148, 148)), (j * 150, i * 150))
prev.save(W + "/peek6.png")
