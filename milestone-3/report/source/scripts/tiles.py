import sys, numpy as np
from PIL import Image
def runs(mask, minlen):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None: start = i
        if not v and start is not None:
            if i - start >= minlen: out.append((start, i))
            start = None
    if start is not None and len(mask) - start >= minlen: out.append((start, len(mask)))
    return out
def grid(path, frac=0.5, minlen=150):
    im = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    nonwhite = im < 245
    cols = runs(nonwhite.mean(0) > frac * 0.0 + 0.25, minlen)
    rows = runs(nonwhite.mean(1) > 0.25, minlen)
    return im.shape, cols, rows
for p in sys.argv[1:]:
    shp, c, r = grid(p)
    print(p.split("/")[-1], shp, "cols", c, "rows", r)
