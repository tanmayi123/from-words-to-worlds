"""Ink-Clock mark: an hourglass whose upper bell holds words and whose lower bell holds a picture.

usage: python3 -I ink_clock.py <out folder>

The words take the shape of the sand, the last of them is a bead at the neck, one drop falls, and the
picture below piles up under the neck the way sand does. Every shape is built once from primitives
and written three ways: SVG (ink-clock.svg, and ink-clock-tile.svg for an app tile), a plain PDF
with no metadata for the report (ink-clock.pdf), and sheet.html for a visual check.
"""
import os
import sys

INK = (0x1B, 0x18, 0x14)
PAPER = (0xF3, 0xF0, 0xEA)
W, H = 120, 176
N = 88                    # neck height
TOP, BOT = 12, 164        # where the glass meets the caps
STROKE = 4.4              # glass
LINE = 4.2                # words
POST = 3.2                # frame posts
K = 0.5523                # circle as four cubics

# left wall of the upper bell, cap to neck; the other three walls mirror it
WALL = [((25, TOP), (15, 30), (17, 54), (38, 69)), ((38, 69), (48, 76), (54.5, 79), (55, N))]
ROWS = [(23.5, [0.30, 0.16, 0.54]), (34, [0.46, 0.54]), (44.5, [0.62, 0.38]), (55, [1.0])]
GAP = 5.4
BEAD = (60, 66, 2.9)
DROP = (60, 106, 3.5)
SUN = (37, 123, 4.8)
RANGE = [(8, 152), (30, 139), (38, 143), (60, 126), (77, 139), (84, 134), (112, 152), (112, 176), (8, 176)]


def bez(p0, p1, p2, p3, t):
    u = 1 - t
    return tuple(u**3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t**3 * d for a, b, c, d in zip(p0, p1, p2, p3))


def walls():
    my = lambda p: (p[0], 2 * N - p[1])
    left = WALL + [(my(s[3]), my(s[2]), my(s[1]), my(s[0])) for s in reversed(WALL)]
    mx = lambda p: (W - p[0], p[1])
    right = [tuple(mx(p) for p in s) for s in left]
    return left, right


LEFT, RIGHT = walls()
SAMPLES = [bez(*s, i / 300) for s in WALL for i in range(301)]


def wall_x(y):
    if y > N:
        y = 2 * N - y
    return min(SAMPLES, key=lambda p: abs(p[1] - y))[0]


# ---- primitives: a path is a list of ('M', x, y) / ('L', x, y) / ('C', x1, y1, x2, y2, x, y) / ('Z',)

def curve_path(segs, move=True):
    out = [("M",) + segs[0][0]] if move else []
    for s in segs:
        out.append(("C",) + s[1] + s[2] + s[3])
    return out


def glass_walls():
    return curve_path(LEFT) + curve_path(RIGHT)


def glass_inside(extra=3):
    rev = [(s[3], s[2], s[1], s[0]) for s in reversed(RIGHT)]
    p = [("M", LEFT[0][0][0], TOP - extra), ("L",) + LEFT[0][0]] + curve_path(LEFT, False)
    p += [("L", LEFT[-1][3][0], BOT + extra), ("L", rev[0][0][0], BOT + extra), ("L",) + rev[0][0]]
    p += curve_path(rev, False) + [("L", rev[-1][3][0], TOP - extra), ("Z",)]
    return p


def circle(cx, cy, r):
    k = K * r
    return [("M", cx + r, cy), ("C", cx + r, cy + k, cx + k, cy + r, cx, cy + r),
            ("C", cx - k, cy + r, cx - r, cy + k, cx - r, cy), ("C", cx - r, cy - k, cx - k, cy - r, cx, cy - r),
            ("C", cx + k, cy - r, cx + r, cy - k, cx + r, cy), ("Z",)]


def drop(cx, cy, r):
    k = K * r
    return [("M", cx, cy - 2.1 * r), ("C", cx + 0.35 * r, cy - 1.2 * r, cx + r, cy - 0.75 * r, cx + r, cy),
            ("C", cx + r, cy + k, cx + k, cy + r, cx, cy + r), ("C", cx - k, cy + r, cx - r, cy + k, cx - r, cy),
            ("C", cx - r, cy - 0.75 * r, cx - 0.35 * r, cy - 1.2 * r, cx, cy - 2.1 * r), ("Z",)]


def rrect(x, y, w, h, r):
    k = K * r
    return [("M", x + r, y), ("L", x + w - r, y), ("C", x + w - r + k, y, x + w, y + r - k, x + w, y + r),
            ("L", x + w, y + h - r), ("C", x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h),
            ("L", x + r, y + h), ("C", x + r - k, y + h, x, y + h - r + k, x, y + h - r),
            ("L", x, y + r), ("C", x, y + r - k, x + r - k, y, x + r, y), ("Z",)]


def word_lines():
    p = []
    for y, parts in ROWS:
        a = wall_x(y) + STROKE / 2 + 4.2 + LINE / 2
        b = W - a
        span = b - a - GAP * (len(parts) - 1)
        x = a
        for frac in parts:
            w = span * frac
            p += [("M", x, y), ("L", x + w, y)]
            x += w + GAP
    return p


def mark():
    """The drawing as (kind, path, width) layers; kind is fill, stroke (round caps) or clipfill."""
    return [
        ("stroke", [("M", 9.5, TOP), ("L", 9.5, BOT), ("M", 110.5, TOP), ("L", 110.5, BOT)], POST),
        ("stroke", glass_walls(), STROKE),
        ("fill", rrect(5, 2, 110, 10, 3.5), 0),
        ("fill", rrect(5, BOT, 110, 10, 3.5), 0),
        ("stroke", word_lines(), LINE),
        ("fill", circle(*BEAD), 0),
        ("fill", drop(*DROP), 0),
        ("clipfill", ([("M",) + RANGE[0]] + [("L",) + q for q in RANGE[1:]] + [("Z",)], glass_inside()), 0),
        ("fill", circle(*SUN), 0),
    ]


# ---- SVG

def num(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def d(path):
    out = []
    for c in path:
        out.append(c[0] + " ".join(num(v) for v in c[1:]))
    return "".join(out)


def hexc(c):
    return "#%02x%02x%02x" % c


def svg(fg=INK, tile=False, height=None):
    col = hexc(fg)
    vb = (5, 2, 110, 172) if not tile else (-38, -30, 196, 236)
    body = []
    if tile:
        body.append(f'<rect x="-38" y="-30" width="196" height="236" rx="44" fill="{hexc(INK)}"/>')
        col = hexc(PAPER)
    for i, (kind, path, width) in enumerate(mark()):
        if kind == "fill":
            body.append(f'<path d="{d(path)}" fill="{col}"/>')
        elif kind == "stroke":
            body.append(f'<path d="{d(path)}" fill="none" stroke="{col}" stroke-width="{num(width)}" '
                        f'stroke-linecap="round" stroke-linejoin="round"/>')
        else:
            shape, clip = path
            body.append(f'<clipPath id="g{i}"><path d="{d(clip)}"/></clipPath>'
                        f'<path d="{d(shape)}" fill="{col}" clip-path="url(#g{i})"/>')
    size = f' height="{height}" width="{num(height * vb[2] / vb[3])}"' if height else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{" ".join(num(v) for v in vb)}"{size}>'
            + "".join(body) + "</svg>")


# ---- PDF (one page, vector, no Info dictionary)

def pdf_ops(path):
    out = []
    for c in path:
        if c[0] == "M":
            out.append(f"{num(c[1])} {num(c[2])} m")
        elif c[0] == "L":
            out.append(f"{num(c[1])} {num(c[2])} l")
        elif c[0] == "C":
            out.append(" ".join(num(v) for v in c[1:]) + " c")
        else:
            out.append("h")
    return " ".join(out)


def pdf(fg=INK):
    r, g, b = (v / 255 for v in fg)
    col = f"{r:.4f} {g:.4f} {b:.4f}"
    ops = [f"1 0 0 -1 0 {H} cm", f"{col} rg {col} RG", "1 J 1 j"]
    for kind, path, width in mark():
        if kind == "fill":
            ops.append(pdf_ops(path) + " f")
        elif kind == "stroke":
            ops.append(f"{num(width)} w " + pdf_ops(path) + " S")
        else:
            shape, clip = path
            ops.append("q " + pdf_ops(clip) + " W n " + pdf_ops(shape) + " f Q")
    stream = "\n".join(ops).encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [5 2 115 174] /Contents 4 0 R /Resources << >> >>".encode(),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "ink-clock.svg"), "w").write(svg())
    open(os.path.join(out, "ink-clock-paper.svg"), "w").write(svg(fg=PAPER))
    open(os.path.join(out, "ink-clock-tile.svg"), "w").write(svg(tile=True))
    open(os.path.join(out, "ink-clock.pdf"), "wb").write(pdf())
    cells = "".join(f'<div class="c">{svg(height=h)}<span>{h}px</span></div>' for h in (360, 120, 64, 40))
    cells += "".join(f'<div class="c">{svg(tile=True, height=h)}<span>tile {h}px</span></div>' for h in (180, 64, 32))
    cells += f'<div class="c dk">{svg(fg=PAPER, height=120)}<span>on ink</span></div>'
    html = ("<!doctype html><meta charset=utf-8><style>body{margin:0;background:#fff;font:13px system-ui;color:#444}"
            ".r{display:flex;align-items:flex-end;gap:30px;padding:20px 24px}.c{display:flex;flex-direction:column;"
            "align-items:center;gap:6px}.dk{background:#1b1814;color:#ccc;padding:12px}</style><div class=r>"
            + cells + "</div>")
    open(os.path.join(out, "sheet.html"), "w").write(html)
    print("wrote", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
