"""Ornament and machinery for an anthracite breaker of about 1900 (hoarch.buildings.corrigan): original drawing. Corrugated iron hung in odd
sheets, some laid crosswise and some newer than the rest; barn boards of every width, their battens lost or broken; long strips of small
panes, a few boarded up or glazed blank; rat-trap brick; rafter tails, purlin ends in iron shoes, a corrugated fascia, a boxed eave;
chutes and their counterweights, a cyclone, a sheave wheel, stacks, mine cars, cribbing, culm; and a sign-writer's fat round letters.

Everything flat lies in the plane (u to the right, v up), w toward the viewer. No stroke under 0.8 mm where it stands free.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, rect, revolve, slab, union
from .desertdeco import CLR, GL, PL, line, main_, open_
from .ornament import ext
from .textile import _insert

MIT, RND = JoinType.Miter, JoinType.Round
UW = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])           # (u, w) drawn flat, run along v


def _pos(m):
    return m if m.volume() > 0 else m.mirror((0, 0, 1))


def along(cs, v0, v1):
    """What was drawn in (u, w), run from v0 up to v1."""
    return M.extrude(cs, v1 - v0).translate([0, 0, v0]).transform(UW)


def off(cs, d):
    return cs.offset(d, MIT, 4.0)


def rr(u0, v0, u1, v1, r, n=20):
    r = min(r, (u1 - u0) / 2 - 1e-3, (v1 - v0) / 2 - 1e-3)
    return rect(u0 + r, v0 + r, u1 - r, v1 - r).offset(r, RND, 2.0, 4 * n)


# ------------------------------------------------------------------ the sign-writer's letters
def _letter(ch, h, t, s):
    """(the letter on the line v = 0, its width): upright strokes ``t`` wide, level ones ``s``; the round ones are round only at the shoulder."""
    w = {"I": t, "W": 0.98 * h, "M": 0.86 * h, "L": 0.50 * h, "E": 0.52 * h, "F": 0.52 * h, "T": 0.60 * h, ".": t, "1": 0.36 * h, "N": 0.68 * h, "A": 0.70 * h, "K": 0.66 * h}.get(ch, 0.64 * h)
    r = 0.30 * h
    o = rr(0, 0, w, h, r)
    ring = o - rr(t, s, w - t, h - s, max(r - s, 0.25))
    R = lambda a, b, c, d: rect(a * w, b * h, c * w, d * h)
    st = rect(0, 0, t, h)
    d = lambda p, q: poly([(p[0] - t * 0.56, p[1]), (p[0] + t * 0.56, p[1]), (q[0] + t * 0.56, q[1]), (q[0] - t * 0.56, q[1])]) if p[1] < q[1] else d(q, p)
    if ch in "OD0":
        return (ring if ch != "D" else ring + rect(0, 0, w * 0.5, h) - rr(t, s, w - t, h - s, max(r - s, 0.25)) - rect(t, s, w * 0.5, h - s)), w
    if ch == "C":
        return ring - rect(w * 0.5, 0.335 * h, w + 1, 0.665 * h), w
    if ch == "G":
        return ring - rect(w * 0.5, 0.52 * h, w + 1, 0.70 * h) + rect(w * 0.50, 0.52 * h - s, w, 0.52 * h) - rect(w * 0.5, 0.52 * h, w + 1, 0.70 * h), w
    if ch in "RPB":
        v = 0.44 * h
        bowl = rr(0, v, w, h, 0.26 * h) + rect(0, v, w * 0.5, h)
        bowl = bowl - rr(t, v + s, w - t, h - s, 0.12 * h) - rect(t, v + s, w * 0.5, h - s)
        leg = d((w - t * 0.6, 0), (w * 0.52, v + 0.1)) if ch == "R" else CS()
        return st + bowl + leg, w
    if ch == "A":
        return (o + rect(0, 0, w, h * 0.5)) - rr(t, 0.36 * h + s, w - t, h - s, max(r - s, 0.25)) - rect(t, -1, w - t, 0.36 * h), w
    if ch == "N":
        return st + rect(w - t, 0, w, h) + poly([(0, h), (t * 1.15, h), (w, 0), (w - t * 1.15, 0)]), w
    if ch == "L":
        return st + rect(0, 0, w, s), w
    if ch == "E":
        return st + rect(0, 0, w, s) + rect(0, h - s, w, h) + rect(0, h * 0.5 - s / 2, w * 0.84, h * 0.5 + s / 2), w
    if ch == "I":
        return st, w
    if ch == "T":
        return rect(0, h - s, w, h) + rect(w / 2 - t / 2, 0, w / 2 + t / 2, h), w
    if ch == "H":
        return st + rect(w - t, 0, w, h) + rect(0, h * 0.5 - s / 2, w, h * 0.5 + s / 2), w
    if ch == "K":
        return st + poly([(t, 0.34 * h), (w, h), (w - t * 1.25, h), (t, 0.52 * h)]) + poly([(w * 0.42, 0.60 * h), (w, 0), (w - t * 1.25, 0), (w * 0.30, 0.44 * h)]), w
    if ch == "S":
        up = ring ^ (R(0, .5, 1, 1) - rect(w * 0.5, 0, w + 1, 0.70 * h))
        lo = ring ^ (R(0, 0, 1, .5) - rect(-1, 0.30 * h, w * 0.5, h))
        return up + lo + rect(t * 0.7, h * 0.5 - s / 2, w - t * 0.7, h * 0.5 + s / 2) + rect(0, h * 0.5, t, h * 0.62) + rect(w - t, h * 0.38, w, h * 0.5), w
    if ch == ".":
        return rect(0, 0, t, t), w
    if ch == "3":
        return ring + rect(w * 0.36, h * 0.5 - s / 2, w - 0.3, h * 0.5 + s / 2) - rect(-1, 0.30 * h, t + 0.1, 0.70 * h), w
    if ch == "8":
        return ring + rect(0.2, h * 0.5 - s / 2, w - 0.2, h * 0.5 + s / 2), w
    if ch == "9":
        return ring + rect(0.2, h * 0.42 - s / 2, w - 0.2, h * 0.42 + s / 2) - rect(-1, 0.28 * h, t + 0.1, 0.42 * h - s / 2), w
    if ch == "1":
        return rect(w - t, 0, w, h) + poly([(w - t, h), (0, h * 0.80), (0, h * 0.80 - s), (w - t, h - s * 1.3)]), w
    raise KeyError(ch)


def words(txt, h, c=(0.0, 0.0), t=None, s=None, gap=0.95, space=0.42):
    """(the words centred on ``c``, ``h`` high, their width)."""
    t, s = t or 0.17 * h, s or 0.145 * h
    x, out = 0.0, []
    for ch in txt:
        if ch == " ":
            x += space * h
            continue
        g, w = _letter(ch, h, t, s)
        out.append(g.translate((x, 0)))
        x += w + gap
    return cs_union(out).translate((c[0] - (x - gap) / 2, c[1])), x - gap


# ------------------------------------------------------------------ wall skins
RP = 1.6                                                        # a corrugation


def _ribs(u0, u1, lo=0.1, hi=0.55, p=RP):
    """The section of a corrugated sheet in (u, w)."""
    pts = [(u0, -0.3)]
    n = max(1, round((u1 - u0) / p))
    q = (u1 - u0) / n
    for k in range(n):
        a = u0 + q * k
        pts += [(a, lo), (a + 0.31 * q, lo), (a + 0.42 * q, hi), (a + 0.80 * q, hi), (a + 0.91 * q, lo)]
    pts += [(u1, lo), (u1, -0.3)]
    return poly(pts[::-1])


def iron_skin(region, seed=0, keep=None, row=13.6):
    """Corrugated iron, hung in lapped sheets from the top down: every sheet its own width and set, the foot of each course standing proud of
    the one under it. A few are newer and flatter to the eye, a few laid crosswise, one here and there kicked out at its corner."""
    rng = np.random.default_rng(1200 + seed)
    a, b, c, d = region.bounds()
    out = []
    v, i = b, 0
    while v < d - 0.05:
        h = min(row, d - v)
        if d - v - h < 3.0:
            h = d - v
        u = a
        first = True
        while u < c - 0.05:
            w = RP * rng.integers(5, 9) * (0.6 if first and i % 2 else 1.0)
            w = round(w / RP) * RP
            first = False
            if c - u - w < RP * 2.5:
                w = c - u
            k = rng.random()
            lift = 0.18 * (i % 2) * 0 + rng.choice([0.0, 0.0, 0.12])
            v1 = min(d, v + h + 0.4)
            if k < 0.055 and w > 6 and h > 9:                    # laid crosswise
                m = union([_cross(u, u + w, v, v1, lift)])
            else:
                if k > 0.90:
                    lift += 0.2                                  # a new sheet over the old
                m = along(_ribs(u, u + w, 0.1 + lift, 0.55 + lift), v, v1)
                if 0.055 < k < 0.12 and w > 6:                   # a corner kicked out
                    m = m + M.hull_points([(u + 0.2, v + 0.02, 0.0), (u + 3.4, v + 0.02, 0.0), (u + 0.2, v + 4.6, 0.0), (u + 0.2, v + 0.9, 1.0 + lift), (u + 1.0, v + 0.9, 1.0 + lift), (u + 0.2, v + 2.0, 0.9 + lift)])
            if i:                                                # the lap's shadow
                m = m + box([u, v, -0.3], [u + w, v + 0.62, 0.42 + lift])
            out.append(m)
            u += w
        v += h
        i += 1
    m = union(out) ^ ext(region if keep is None else region - keep, -0.4, 3.0)
    return m


def _cross(u0, u1, v0, v1, lift):
    """A sheet with its corrugations level."""
    pts = [(-0.3, v0)]
    v = v0
    while v + 1.6 <= v1 + 1e-6:
        pts += [(0.1 + lift, v), (0.55 + lift, v + 0.5), (0.55 + lift, v + 1.0), (0.1 + lift, v + 1.4)]
        v += 1.6
    pts += [(0.1 + lift, v1), (-0.3, v1)]
    m = M.extrude(poly([(p, q) for p, q in pts]), u1 - u0)       # (w, v) run along u
    return _pos(m.transform(np.array([[0, 0, 1.0, u0], [0, 1.0, 0, 0], [1.0, 0, 0, 0]])))


def board_skin(region, seed=0, keep=None, wide=(2.6, 4.6), bw=0.95):
    """Barn boards of odd widths, a batten to every joint: some battens lost and the joint open, some broken off short, a board or two newer and
    prouder than the rest, tin nailed over the knot-holes."""
    rng = np.random.default_rng(3400 + seed)
    a, b, c, d = region.bounds()
    u, out, js = a, [], []
    while u < c - 0.05:
        w = rng.uniform(*wide)
        if c - u - w < wide[0] * 0.8:
            w = c - u
        k = 0.4 if rng.random() < 0.10 else (0.2 if rng.random() < 0.7 else 0.3)
        lo = b if rng.random() < 0.85 else b
        out.append(box([u + 0.02, lo, -0.3], [u + w - 0.02, d, k]))
        u += w
        js.append(u)
    lost = []
    for j in js[:-1]:
        q = rng.random()
        if q < 0.07:
            lost.append(rect(j - 0.27, b, j + 0.27, d))
        elif q < 0.17:                                           # broken short: what is left hangs from the top or stands on the sill
            z = b + (d - b) * rng.uniform(0.35, 0.65)
            e = (b, z) if rng.random() < 0.5 else (z, d)
            lost.append(rect(j - 0.27, b, j + 0.27, e[0]) + rect(j - 0.27, e[1], j + 0.27, d))
            out.append(_batten(j, bw, *e))
        else:
            out.append(_batten(j, bw, b, d))
    m = union(out)
    if lost:
        m = m - ext(cs_union(lost), -0.02, 3)
    n = int((c - a) * (d - b) / 900) + (rng.random() < 0.6)
    for _ in range(n):                                           # tin patches
        w, h = rng.uniform(3.4, 5.4), rng.uniform(3.0, 5.0)
        x, y = rng.uniform(a + 1.5, max(a + 1.6, c - w - 1.5)), rng.uniform(b + 1.5, max(b + 1.6, d - h - 1.5))
        t = rng.uniform(-9, 9)
        p = rect(-w / 2, -h / 2, w / 2, h / 2).rotate(t).translate((x + w / 2, y + h / 2))
        m = m + ext(p, -0.3, 1.0) - ext(off(p, -0.55), 0.8, 2)
    return m ^ ext(region if keep is None else region - keep, -0.4, 3.0)


def _batten(j, bw, v0, v1):
    m = box([j - bw / 2, v0, -0.3], [j + bw / 2, v1, 0.8])
    return M.hull_points([(j + s * bw / 2, v0 + (0.55 if w > 0.5 else 0.0), w) for s in (-1, 1) for w in (-0.3, 0.2, 0.8)] + [(j + s * bw / 2, v1, w) for s in (-1, 1) for w in (-0.3, 0.8)]) if v1 - v0 > 1 else m


def sheet(w, h, seed=0):
    """A loose sheet of iron nailed over a bad place in a wall: flat behind, ribbed in front, one corner bent."""
    rng = np.random.default_rng(900 + seed)
    k = 1.2 if rng.random() < 0.5 else -1.2
    cs = poly([(-w / 2, 0), (w / 2 - max(k, 0), 0), (w / 2, max(k, 0) * 1.2), (w / 2, h), (-w / 2, h)])
    n = max(3, round(w / 1.8))
    q = w / n
    rib = cs_union([rect(-w / 2 + q * (i + 0.22), 1.3, -w / 2 + q * (i + 0.78), h - 1.3) for i in range(n)])
    nl = cs_union([circle((-w / 2 + q * (i + 0.5), v), 0.45, 6) for i in range(0, n, 2) for v in (0.65, h - 0.65)])
    return main_(ext(cs, 0, 1.2) + ext((rib + nl) ^ cs, 1.15, 1.8))


def rat_trap(region, keep=None, seed=0):
    """Rat-trap brickwork: the bricks laid on edge, two shiners and a rowlock by turns, so the wall is hollow and cheap."""
    a, b, c, d = region.bounds()
    out = []
    v, i = b, 0
    L1, L2, j, h = 3.3, 1.2, 0.5, 1.6
    while v < d - 0.3:
        u = a - (0 if i % 2 else (L1 + L2) / 2 + j)
        while u < c:
            for L in (L1, L2):
                p, q = max(u, a + 0.02), min(u + L, c - 0.02)
                if q - p > 0.5:
                    out.append(rect(p, v + 0.2, q, min(v + h, d)))
                u += L + j
        v += h
        i += 1
    cs = cs_union(out) ^ region
    return ext(cs if keep is None else cs - keep, -0.05, 0.3)


def rubble(L, z0, z1, seed=0, d=0.7):
    """A dry wall of flat mine rock in rough courses, each stone a slab with a broken face."""
    rng = np.random.default_rng(seed + 77)
    out, v = [], z0
    while v < z1 - 0.3:
        h = min(z1 - v, round(rng.uniform(1.5, 2.7) / 0.2) * 0.2)
        if z1 - v - h < 1.2:
            h = z1 - v
        u = 0.0
        while u < L - 0.02:
            w = rng.uniform(3.0, 7.4)
            if L - u - w < 2.4:
                w = L - u
            p = rng.uniform(0.35, d)
            q = rng.uniform(0.25, 0.75)
            a, b, lo, hi = u + 0.24, u + w - 0.24, v + 0.1, v + h - 0.1
            out.append(M.hull_points([(x, y, -0.2) for x in (a, b) for y in (lo, hi)] + [(x, y, p * 0.5) for x in (a, b) for y in (lo + 0.15, hi)] + [(a + (b - a) * q, (lo + hi) / 2, p), (a + 0.4, hi - 0.3, p * 0.9), (b - 0.4, hi - 0.4, p * 0.8)]))
            u += w
        v += h
    return union(out)


# ------------------------------------------------------------------ strips of small panes
PW, BAR, MU = 1.95, 0.65, 1.15                                  # a pane's width, a bar, the post between two sashes


def strip_size(n, cols=3):
    return n * (cols * PW + (cols - 1) * BAR) + (n + 1) * MU + 2 * CLR


def strip(n, rows, h, style, seed=0, cols=3):
    """``n`` sashes in one long frame, each ``cols`` by ``rows`` small panes. Some panes are glazed blank, some boarded, one sash stands open
    on its pivot. ``style`` sets what is round them: "plank", "tin", "flap", "channel", "gutter", "stud"."""
    rng = np.random.default_rng(seed * 7 + n + 13 * rows + len(style))
    w = strip_size(n, cols)
    op = rect(-w / 2, 0, w / 2, h)
    lo, hi = CLR + 0.8, h - CLR - 0.8
    ph = (hi - lo - (rows - 1) * BAR) / rows
    assert ph > 1.59, (n, rows, h, ph)
    sw = cols * PW + (cols - 1) * BAR
    bars, fill, planks, tilt = [], [], [], []
    opened = int(rng.integers(0, n)) if n > 2 or style == "channel" else -1
    for i in range(n + 1):
        x = -w / 2 + CLR + i * (sw + MU)
        bars.append(rect(x, 0, x + MU, h))
    for i in range(n):
        x0 = -w / 2 + CLR + MU + i * (sw + MU)
        for c in range(1, cols):
            x = x0 + c * PW + (c - 1) * BAR
            bars.append(rect(x, 0, x + BAR, h))
        if i == opened and rows > 1:
            r0 = rows // 2 if rows > 2 else 0
            v0, v1 = lo + r0 * (ph + BAR) - (BAR if r0 else 0.3), hi + 0.2
            tilt.append((x0, v0, sw, v1 - v0))
            continue
        for r in range(rows):
            for c in range(cols):
                p = rect(x0 + c * (PW + BAR) - 0.1, lo + r * (ph + BAR) - 0.1, x0 + c * (PW + BAR) + PW + 0.1, lo + r * (ph + BAR) + ph + 0.1)
                q = rng.random()
                if q < 0.085:
                    fill.append(p)
                elif q < 0.12 and c < cols - 1:
                    planks.append(rect(x0 + c * (PW + BAR) - 0.4, lo + r * (ph + BAR) - 0.4, x0 + (c + 1) * (PW + BAR) + PW + 0.4, lo + r * (ph + BAR) + ph + 0.4))
    for r in range(1, rows):
        v = lo + r * ph + (r - 1) * BAR
        bars.append(rect(-w, v, w, v + BAR))
    B = cs_union(bars + fill + planks)
    ins = off(op, -0.5)
    fr = []
    for p in planks:                                             # two short boards nailed across
        a, b, c, d = p.bounds()
        m = (b + d) / 2
        fr.append((rect(a, b, c, m - 0.25) + rect(a + 0.3, m + 0.25, c - 0.4, d), -0.65, -0.05))
    for x, v, sw_, hh in tilt:                                   # the open sash: a frame leaning out, solid behind its foot
        f = rect(x + 0.1, v, x + sw_ - 0.1, v + hh)
        q = [rect(x + 0.1 + (sw_ - 0.2) * k / 3 + 0.4, v + 0.8, x + 0.1 + (sw_ - 0.2) * (k + 1) / 3 - 0.4, v + hh - 0.8) for k in range(3)]
        fr.append((f - cs_union(q), -0.65, 0.5))
        fr.append((rect(x + 0.1, v, x + sw_ - 0.1, v + 0.9), 0.4, 1.3))
    W = w / 2
    if style == "plank":                                         # rough timbers: a head that runs past the jambs, a sill on chocks
        jam = rect(-W - 1.5, 0, W + 1.5, h) - ins
        head = rect(-W - 2.6, h - 0.1, W + 2.6, h + 2.1)
        drip = rect(-W - 3.0, h + 1.5, W + 3.0, h + 2.5)
        sill = rect(-W - 2.4, -1.3, W + 2.4, 0.1)
        nch = max(2, n)
        ch = cs_union([poly([(x - 1.0, -1.2), (x + 1.0, -1.2), (x + 0.6, -2.8), (x - 0.6, -2.8)]) for x in np.linspace(-W + 0.6, W - 0.6, nch)])
        fr += [(jam, 0.0, 0.8), (head - ins, 0.0, 1.2), (drip, 0.0, 1.8), (sill - ins, 0.0, 1.6), (ch, 0.0, 1.0)]
        seat = cs_union([jam, head, drip, sill, ch, op])
    elif style == "tin":                                         # a thin angle frame under a hood of ribbed tin
        jam = off(op, 0.9) - ins
        hood = poly([(-W - 1.4, h + 0.3), (W + 1.4, h + 0.3), (W + 2.2, h + 3.1), (-W - 2.2, h + 3.1)])
        rib = cs_union([rect(x - 0.33, h + 0.5, x + 0.33, h + 3.0) for x in np.arange(-W - 0.8, W + 0.9, 1.65)])
        lipc = rect(-W - 1.6, h + 0.1, W + 1.6, h + 0.9)
        sill = rect(-W - 1.6, -1.5, W + 1.6, -0.1)
        fr += [(jam, 0.0, 0.6), (hood, 0.0, 1.0), (rib ^ hood, 0.9, 1.6), (lipc, 0.0, 2.0), (sill, 0.0, 1.0), (rect(-W - 1.6, -0.7, W + 1.6, 0.0), 0.0, 1.4)]
        seat = cs_union([jam, hood, sill, op, lipc])
    elif style == "flap":                                        # a boarded flap hinged over the strip, propped up on irons
        jam = rect(-W - 1.2, -1.4, W + 1.2, h + 0.4) - ins
        fl = rect(-W - 1.6, h + 0.3, W + 1.6, h + 4.3)
        gr = cs_union([rect(-W - 9, v, W + 9, v + 0.5) for v in (h + 1.45, h + 2.75)])
        hg = cs_union([rect(x - 0.75, h + 0.3, x + 0.75, h + 4.9) for x in np.linspace(-W + 1.8, W - 1.8, n + 1)])
        pr = cs_union([poly([(x - 0.5, h * 0.52), (x + 0.5, h * 0.52), (x + 0.5, h + 0.5), (x - 0.5, h + 0.5)]) for x in (-W - 0.62, W + 0.62)])
        fr += [(jam, 0.0, 0.8), (fl, 0.0, 1.4), (fl - gr, 1.39, 1.8), (rect(-W - 1.6, h + 0.3, W + 1.6, h + 1.45), 1.39, 2.4), (hg, 1.39, 2.2), (pr, 0.79, 2.0), (rect(-W - 1.8, -1.7, W + 1.8, -0.4), 0.0, 1.4)]
        seat = cs_union([jam, fl, hg, op, rect(-W - 1.8, -1.7, W + 1.8, 0)])
    elif style == "channel":                                     # a rolled channel for a lintel, its flanges and rivets, brackets under the sill
        jam = rect(-W - 1.7, 0, W + 1.7, h) - ins
        ln = rect(-W - 2.8, h - 0.1, W + 2.8, h + 3.5)
        fl = rect(-W - 2.8, h - 0.1, W + 2.8, h + 0.6) + rect(-W - 2.8, h + 2.8, W + 2.8, h + 3.5)
        rv = cs_union([circle((x, h + 1.7), 0.55, 12) for x in np.linspace(-W - 1.6, W + 1.6, 2 * n + 3)])
        sill = rect(-W - 2.2, -1.2, W + 2.2, 0.1)
        bk = cs_union([poly([(x - 0.8, -1.1), (x + 0.8, -1.1), (x + 0.8, -2.2), (x, -3.4), (x - 0.8, -2.2)]) for x in np.linspace(-W + 0.3, W - 0.3, n + 1)])
        fr += [(jam, 0.0, 0.8), (ln - ins, 0.0, 1.0), (fl - ins, 0.99, 1.8), (rv, 0.99, 1.4), (sill - ins, 0.0, 1.6), (bk, 0.0, 1.2)]
        seat = cs_union([jam, ln, sill, bk, op])
    elif style == "gutter":                                      # tight under an eave: a flat head, and a trough of a sill that throws the wet off the roof below
        jam = rect(-W - 1.0, 0, W + 1.0, h + 1.0) - ins
        sill = rect(-W - 1.8, -2.2, W + 1.8, 0.1)
        fr += [(jam, 0.0, 0.8), (sill - ins, 0.0, 0.8), (rect(-W - 1.8, -2.2, W + 1.8, -1.4), 0.79, 2.0), (rect(-W - 1.8, -0.6, W + 1.8, 0.1) - ins, 0.79, 1.4)]
        hd = cs_union([rect(x - 0.9, h + 0.1, x + 0.9, h + 1.7) for x in np.linspace(-W, W, n + 1)])
        fr.append((hd, 0.0, 1.4))
        seat = cs_union([jam, sill, hd, op])
    else:                                                        # "stud": the bin's own posts run by it, a strap at every one
        jam = off(op, 1.0) - ins
        sd = cs_union([rect(x - 0.8, -2.0, x + 0.8, h + 2.0) for x in (-W - 0.9, W + 0.9)])
        stp = cs_union([rect(x - 1.4, v, x + 1.4, v + 1.0) for x in (-W - 0.9, W + 0.9) for v in (0.6, h - 1.6)])
        fr += [(jam, 0.0, 0.8), (sd - ins, 0.0, 1.4), (stp - ins, 0.0, 2.0)]
        seat = cs_union([jam, sd, stp, op])
    fr = [(c if a < 0 else open_(c, 0.2), a, b) for c, a, b in fr]
    return _insert(op, B, fr, seat)


def window_boiler(w=9.6, sp=13.0, rise=2.6, cols=3, rows=4):
    """The boiler house's light: an iron window under a bent plate, a hopper in its head, the bricks round it turned on edge."""
    n = 25
    x = np.linspace(-w / 2, w / 2, n)
    top = [(p, sp + rise * (1 - (2 * p / w) ** 2)) for p in x]
    op = poly([(-w / 2, 0), (w / 2, 0), (w / 2, sp)] + top[::-1][1:-1] + [(-w / 2, sp)])
    ins = off(op, -0.5)
    a = w - 2 * CLR - 1.6
    pw = (a - (cols - 1) * 0.7) / cols
    bars = [rect(-a / 2 + k * pw + (k - 1) * 0.7, 0, -a / 2 + k * (pw + 0.7), 99) for k in range(1, cols)]
    bars += [rect(-w, sp * k / rows - 0.35, w, sp * k / rows + 0.35) for k in range(1, rows)] + [rect(-w, sp - 1.0, w, sp)]
    band = (op.offset(2.0, RND, 2.0, 32) - op.offset(0.0, MIT, 4.0)) ^ rect(-50, sp - 0.4, 50, 99)
    cut = cs_union([poly([(math.cos(t) * 3 - math.sin(t) * 0.25, sp - 5.2 + math.sin(t) * 3 + math.cos(t) * 0.25), (math.cos(t) * 40 - math.sin(t) * 0.25, sp - 5.2 + math.sin(t) * 40 + math.cos(t) * 0.25),
                          (math.cos(t) * 40 + math.sin(t) * 0.25, sp - 5.2 + math.sin(t) * 40 - math.cos(t) * 0.25), (math.cos(t) * 3 + math.sin(t) * 0.25, sp - 5.2 + math.sin(t) * 3 - math.cos(t) * 0.25)]) for t in np.radians(np.linspace(47, 133, 9))])
    sill = rect(-w / 2 - 1.6, -1.6, w / 2 + 1.6, 0.1)
    jam = off(op, 0.55) - ins
    seat = cs_union([band, jam, sill, op])
    return _insert(op, cs_union(bars), [(jam, 0.0, 0.6), (band, 0.0, 0.8), (band - cut, 0.79, 1.4), (sill - ins, 0.0, 1.6)], seat)


def window_port(w=6.6, h=6.4):
    """The galleries' little lights, set cornerwise in a square of tin."""
    op = rect(-w / 2, 0, w / 2, h)
    b = rect(-0.35, -1, 0.35, 99) + rect(-9, h / 2 - 0.35, 9, h / 2 + 0.35)
    fr = off(op, 1.0) - off(op, -0.5)
    cap = poly([(-w / 2 - 1.8, h + 0.6), (w / 2 + 1.8, h + 0.6), (w / 2 + 1.0, h + 2.0), (-w / 2 - 1.0, h + 2.0)])
    return _insert(op, b, [(fr, 0.0, 0.8), (cap, 0.0, 1.4)], cs_union([fr, cap, op]))


# ------------------------------------------------------------------ doors, flat plates that glue to a bare place on the wall
def door_plank(w=10.4, h=20.0, seed=0, lite=True):
    """(leaf, over it): a door of odd boards hung on two long strap hinges, a light of four panes, a pull."""
    rng = np.random.default_rng(seed + 5)
    base = rect(-w / 2 - 1.6, 0, w / 2 + 1.6, h + 2.0)
    lf = rect(-w / 2 + 0.2, 0.0, w / 2 - 0.2, h - 0.2)
    j, x = [], -w / 2 + 0.2
    while x < w / 2 - 3.0:
        x += rng.uniform(1.8, 2.8)
        j.append(rect(x - 0.25, 0, x + 0.25, h))
    lt = rect(-2.35, h - 7.4, 2.35, h - 2.6) if lite else CS()
    a = ext(base, 0.0, 0.8) + ext(lf - cs_union(j) - lt, 0.79, 1.2)
    d = -1.0 if seed % 2 else 1.0                                # which side it hangs on
    def strap(v):
        p = [(-w / 2 - 0.1, v - 1.0), (w * 0.24, v - 0.55), (w * 0.24 + 0.8, v), (w * 0.24, v + 0.55), (-w / 2 - 0.1, v + 1.0)]
        return poly(p) if d > 0 else poly([(-u, q) for u, q in p][::-1])
    z = [strap(3.4), strap(h - 10.2 if lite else h - 4.0)]
    fr = (base - rect(-w / 2, -1, w / 2, h)) + rect(-w / 2 - 2.2, h + 0.4, w / 2 + 2.2, h + 2.0)
    lr = (off(lt, 0.7) - lt) + rect(-0.35, h - 7.5, 0.35, h - 2.5) + rect(-2.4, h - 5.35, 2.4, h - 4.65) if lite else CS()
    b = ext(cs_union(z) + lr, 0.79, 1.8) + ext(fr, 0.0, 2.0) + ext(circle((d * (w / 2 - 1.6), h * 0.42), 0.7, 14), 0.79, 2.2)
    return a, b, cs_union([base, fr])


def door_slide(w=21.0, h=24.0, seed=0):
    """A sliding door on its rail, half open on the dark: strap wheels over the head, a big X across the leaf."""
    k = w * 0.30
    dark = rect(-w / 2, 0, w / 2, h)
    leaf = rect(-w / 2 + k, 0.4, w / 2 + k * 0.42, h + 0.4)
    rng = np.random.default_rng(seed)
    a, b, c, d = leaf.bounds()
    j, x = [], a
    while x < c - 3:
        x += rng.uniform(1.9, 3.0)
        j.append(rect(x - 0.25, 0, x + 0.25, 99))
    back = dark + leaf + rect(-w / 2 - 1.4, 0, w / 2 + k * 0.42 + 0.6, h + 4.4)
    lo = ext(back, 0.0, 0.8) - ext(rect(-w / 2 + 0.6, -1, -w / 2 + k + 0.1, h - 0.4), 0.4, 3) + ext(leaf - cs_union(j), 0.79, 1.6)
    rim = leaf - off(leaf, -1.5)
    xx = (line([(a, b), (c, d)], 1.5) + line([(a, d), (c, b)], 1.5)) ^ leaf
    rail = rect(-w / 2 - 1.4, h + 2.0, w / 2 + k * 0.42 + 0.6, h + 3.4)
    hang = cs_union([rect(x - 0.7, h - 3.0, x + 0.7, h + 3.4) + circle((x, h + 3.0), 1.5, 24) for x in (a + 2.6, c - 2.6)])
    hi = ext(rim + xx, 0.79, 2.4) + ext(rail, 0.0, 2.0) + ext(hang, 0.79, 2.8) + ext(rect(-w / 2 - 1.4, 0, -w / 2, h + 2.2), 0.0, 1.8)
    return lo, hi, back


def door_mule(w=11.0, h=20.0):
    """The stable's half door, and the mule looking out over it."""
    base = rect(-w / 2 - 1.5, 0, w / 2 + 1.5, h + 1.5)
    dark = ext(base, 0.0, 1.2)
    fr = base - rect(-w / 2, -1, w / 2, h)
    low = rect(-w / 2, 0, w / 2, 8.4)
    g = cs_union([rect(x - 0.25, 0, x + 0.25, 8.4) for x in (-3.2, -0.8, 2.0, 4.0)])
    m = ext(fr, 1.19, 2.4) + ext(low, 1.19, 1.8) + ext(low - g, 1.79, 2.2) + ext(rect(-w / 2, 6.8, w / 2, 8.4) + rect(-w / 2, 0.6, w / 2, 2.0), 1.79, 2.8)
    neck = poly([(-4.6, 7.6), (1.6, 7.6), (1.7, 11.0), (0.6, 14.8), (-1.6, 16.0), (-3.6, 14.6), (-4.8, 11.0)])
    head = poly([(-1.9, 15.6), (0.2, 16.0), (1.5, 14.6), (3.0, 11.6), (4.7, 9.2), (4.9, 7.7), (3.9, 6.8), (2.3, 7.2), (1.0, 9.0), (-0.9, 10.6), (-2.0, 12.6)])
    ear = lambda x, a: poly([(-0.75, 0), (-1.0, 2.2), (0, 4.4), (1.0, 2.2), (0.75, 0)]).rotate(a).translate((x, 15.0))
    m = m + ext(neck, 1.19, 2.6) + ext(head, 1.19, 3.8) + ext(off(head, -0.55), 3.79, 4.2) + ext(ear(-1.6, 14) + ear(0.3, -12), 1.19, 3.2)
    m = m + ext(poly([(2.1, 7.4), (3.8, 6.9), (4.7, 7.7), (4.5, 9.0), (3.2, 9.4)]), 4.1, 4.6)                # the muzzle
    m = m - ext(circle((0.9, 13.3), 0.55, 14), 3.4, 9) - ext(circle((3.9, 8.0), 0.4, 10), 4.2, 9)
    m = m + ext((line([(-1.4, 13.6), (1.6, 10.6)], 0.8) + line([(1.6, 10.6), (3.2, 11.2)], 0.8)) ^ head, 3.79, 4.6)      # the halter
    return dark, m, base


# ------------------------------------------------------------------ bands between the tiers: what shows on the front of a ring
def reps(L, p, margin=0.0):
    n = max(1, round((L - 2 * margin) / p))
    q = (L - 2 * margin) / n
    return [margin + q * (k + 0.5) for k in range(n)], q


def joist_ends(L, h, w0, w1):
    """The floor joists run through the wall and stop, each end sawn off its own length."""
    us, q = reps(L, 4.4)
    rng = np.random.default_rng(int(L * 10))
    return union([box([u - 0.95, 0.0, w0], [u + 0.95, h, w1 - rng.choice([0.0, 0.0, 0.4])]) for u in us])


def tie_plates(L, h, w0, w1):
    """Bridge-rod plates: a square washer set cornerwise, a nut on it, a turnbuckle between every two."""
    us, q = reps(L, 13.5)
    c = []
    for u in us:
        s = h * 0.72
        c.append(ext(poly([(u - s, h / 2), (u, h / 2 - s), (u + s, h / 2), (u, h / 2 + s)]) ^ rect(-99, 0, 999, h), w0, w0 + (w1 - w0) * 0.5) + ext(circle((u, h / 2), 1.0, 6), w0, w1))
    for a, b in zip(us[:-1], us[1:]):
        c.append(ext(rect(a, h / 2 - 0.4, b, h / 2 + 0.4) + rect((a + b) / 2 - 1.5, h / 2 - 0.85, (a + b) / 2 + 1.5, h / 2 + 0.85), w0, w0 + (w1 - w0) * 0.45))
    return union(c)


def fish_plates(L, h, w0, w1):
    """A stringer scarfed end to end: a hooked joint and an iron fish plate with four bolts over it."""
    us, q = reps(L, 21.0)
    c = []
    for u in us:
        p = rect(u - 4.2, 0.45, u + 4.2, h - 0.45) - rect(u - 0.4, -1, u + 0.4, 0.95) - rect(u - 0.4, h - 0.95, u + 0.4, 99)
        c.append(ext(p, w0, w0 + (w1 - w0) * 0.5) + ext(cs_union([circle((u + x, h / 2), 0.75, 6) for x in (-3.0, -1.1, 1.1, 3.0)]), w0, w1))
    return union(c)


# ------------------------------------------------------------------ roofs: rusted iron with newer sheets let in
def roof_iron(cs, seed=0, t=1.4, row=17.0, seats=None, patches=0.11, holes=None):
    """(the rust, the new sheets), ribs running down the slope (v up it). Rust stops at t + 0.6; the new sheets lie over that."""
    rng = np.random.default_rng(500 + seed)
    a, b, c, d = cs.bounds()
    seats = CS() if seats is None else seats
    top = t + 0.6
    lo, hi, gaps, new = [], [], [], []
    v, i = b, 0
    while v < d - 0.05:
        h = min(row if i else row * 0.8, d - v)
        if d - v - h < 4:
            h = d - v
        u = a - (0.0 if i % 2 else 4.0)
        while u < c:
            w = RP * rng.integers(5, 8)
            p, q = max(u, a), min(u + w, c)
            if q - p > 1.0:
                pan = rect(p, v, q, v + h)
                if rng.random() < patches and q - p > 6 and h > 8:
                    ov = rect(p - 0.4, v + 0.2, q + 0.4, v + h + 1.0)
                    new.append((p - 0.4, q + 0.4, v + 0.2, v + h + 0.6))
                gaps.append(rect(p, v - 0.25, q, v + 0.25))
                if rng.random() < 0.5:
                    gaps.append(rect(p - 0.25, v, p + 0.25, v + h))
            u += w
        v += h
        i += 1
    n = round((c - a) / RP)
    q = (c - a) / n
    rib = cs_union([rect(a + q * k + 0.26 * q, b, a + q * k + 0.80 * q, d) for k in range(n)]) - cs_union(gaps)
    keep = cs - off(seats, 0.15)
    m = ext(cs, 0.0, t) + ext(open_(rib ^ keep, 0.2), t - 0.05, top)
    s = []
    for p, q_, e, f in new:
        pan = rect(p, e, q_, f) ^ keep
        if pan.area() < 1e-6:                          # wholly under something that stands on the roof
            continue
        k = max(3, round((q_ - p) / 1.75))
        w = (q_ - p) / k
        rb = cs_union([rect(p + w * j + 0.25 * w, e, p + w * j + 0.80 * w, f) for j in range(k)])
        s.append(ext(pan, t - 0.05, top + 0.2) + ext(open_(rb ^ pan, 0.2), top + 0.1, top + 0.6))
    m = m + union(s) if s else m
    if holes is not None:
        m = m - ext(holes, -1, 20)
    a_, b_ = m.split_by_plane([0.0, 0.0, 1.0], top + 0.004)[::-1]
    return m, a_, b_, top


# ------------------------------------------------------------------ machinery
def lump(rng, r):
    q = rng.normal(size=(11, 3))                                 # a broken block, never a spike
    q = q / np.linalg.norm(q, axis=1)[:, None] * rng.uniform(0.82, 1.0, (11, 1)) * np.array([1.0, 0.92, 0.8])
    return M.hull_points([tuple(r * p) for p in q])


def heap(f, x0, y0, x1, y1, seed=0, big=2.2, n=None, step=1.6, base=0.0, dens=1.0):
    """A pile: ``f(x, y)`` its height over the box, its skin broken into lumps of every size."""
    rng = np.random.default_rng(seed + 900)
    xs, ys = np.arange(x0, x1 + step / 2, step), np.arange(y0, y1 + step / 2, step)
    nz = rng.uniform(-0.6, 0.6, (len(xs), len(ys)))
    H = np.array([[f(x, y) for y in ys] for x in xs])
    H = np.where(H > 0.4, np.maximum(H + nz, 0.4), H)
    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            q = [(xs[a], ys[b], H[a, b]) for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            if min(z for *_, z in q) <= 0.05:
                continue
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                cells.append(M.hull_points([(x, y, base) for x, y, _ in tri] + [(x, y, base + z) for x, y, z in tri]))
    out = [union(cells)]
    n = int((x1 - x0) * (y1 - y0) / (big * big) * 1.5 * dens) if n is None else n
    for _ in range(n):
        x, y = rng.uniform(x0 + big, x1 - big), rng.uniform(y0 + big, y1 - big)
        z = f(x, y)
        if z > 1.0:
            r = big * rng.choice([0.34, 0.42, 0.52, 0.66, 0.9], p=[0.28, 0.3, 0.22, 0.14, 0.06])
            out.append(M.hull_points([tuple(p) for p in np.asarray(lump(rng, r).to_mesh().vert_properties)[:, :3]] + [(0.0, 0.0, -1.7 * r)]).translate([x, y, base + z - 0.15 * r]))
    return union(out).trim_by_plane([0, 0, 1.0], base)


def chute():
    """(all of it, the change's height): the apron of a loading chute, drawn on its own floor: u across, v from the mouth (0) back to the gate, the
    coal run down to its lip. Sheet iron below, coal and the coal-black rims over the change."""
    w, L, h = 5.6, 25.0, 5.2
    fl = poly([(-w, 0), (w, 0), (w - 0.6, L), (-w + 0.6, L)])
    ins = poly([(-w + 1.3, -1), (w - 1.3, -1), (w - 1.9, L - 9.6), (-w + 1.9, L - 9.6)])
    m = ext(fl, 0, 1.2) + ext(fl - ins, 0, h)
    m = m + ext(rect(-w - 0.7, 6.0, w + 0.7, 7.6) - ins, 0, h) + ext(rect(-w - 0.7, 13.0, w + 0.7, 14.6) - ins, 0, h)
    m = m - _pos(M.extrude(poly([(-0.1, 1.9), (-0.1, 9), (8, 9)]), 40).transform(np.array([[0, 0, 1.0, -20], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])))        # the cheeks slope off at the lip
    rng = np.random.default_rng(4)
    prof = lambda v: 1.4 + 3.0 * min(1.0, (v + 0.4) / 7.0) ** 0.7
    coal = [M.hull_points([(s * (w - 1.5), v, 1.0) for s in (-1, 1) for v in (a, a + 1.2)] + [(s * (w - 1.7), v, prof(v)) for s in (-1, 1) for v in (a, a + 1.2)] + [(0, v, prof(v) + 0.5) for v in (a, a + 1.2)]) for a in np.arange(0.2, L - 8, 1.18)]
    for _ in range(70):
        u, v = rng.uniform(-w + 2.3, w - 2.3), rng.uniform(0.9, L - 9.4)
        coal.append(lump(rng, rng.uniform(0.75, 1.35)).translate([u, v, prof(v) + 0.1]))
    m = m + (union(coal) ^ box([-w + 1.0, 0.1, 0.5], [w - 1.0, L - 8.8, 12]))
    return main_(m)


def lever():
    """The gate-tender's lever on its quadrant, a weight on the short arm; flat, its foot below v = 0."""
    q = (circle((0, 1.0), 4.8, 48) - circle((0, 1.0), 3.3, 40)) ^ poly([(0, 1.0), (10, 5), (9, 14), (-6, 14), (-10, 5)])
    arm = line([(-2.8, 1.6), (0, 1.0), (3.2, 16.0)], 1.7)
    foot = rect(-3.4, -2.0, 3.4, 1.6)
    legs = poly([(-3.4, 0), (3.4, 0), (1.2, 2.6), (-1.2, 2.6)])
    m = ext(q + foot + legs + line([(0, 1), (-3.4, 4.0)], 1.3) + line([(0, 1), (3.4, 4.0)], 1.3), 0, 1.6) + ext(arm + circle((0, 1.2), 1.5, 24), 0, 2.4) + ext(circle((-2.9, 2.3), 1.7, 28), 0, 2.4) + ext(circle((3.25, 16.4), 1.3, 20), 0, 2.4)
    return main_(m)


def weight(L=13.0):
    """A chute's counterweight: a sheave in its block on the beam, the chain, a cast weight with a number of rings; flat on its back, v = 0 the beam's middle."""
    blk = poly([(-2.6, -2.4), (2.6, -2.4), (2.6, 1.6), (1.2, 3.0), (-1.2, 3.0), (-2.6, 1.6)])
    m = ext(blk, 0, 1.6) + ext(circle((0, 0), 2.0, 32), 0, 2.4) + ext(circle((0, 0), 0.8, 16), 0, 3.0)
    ch = cs_union([rr(-0.75, -v - 2.0, 0.75, -v + 0.2, 0.7) for v in np.arange(2.0, L - 4.5, 1.7)])
    m = m + ext(rect(-0.5, -L + 3.0, 0.5, -1.0), 0, 1.8) + ext(ch, 0, 2.2)
    w = rr(-2.3, -L - 3.6, 2.3, -L + 3.0, 0.8)
    m = m + ext(w, 0, 2.2) + ext(w - cs_union([rect(-9, v, 9, v + 0.5) for v in (-L - 1.6, -L + 0.9)]), 2.19, 2.8)
    return main_(m)


def cyclone(r=7.2, hc=11.0, hk=17.0, ht=38.0, leg=2.5):
    """The dust cyclone, z = 0 at its feet: a drum, a cone, a spiral inlet and four legs that run up its sides to the top. It prints on its head."""
    zc = ht - 4.6 - hc
    m = M.cylinder(hc, r, r, 72).translate([0, 0, zc]) + M.cylinder(hk, 1.9, r, 72).translate([0, 0, zc - hk])
    for z in (zc + 1.0, zc + hc - 1.8):
        m = m + _band(r, r + 0.55, z, 1.2)
    m = m + _band(4.6, 5.1, zc - 6.0, 1.0, 0.0)
    zt = zc + hc                                                 # the drum's shoulder, its neck and the hat
    m = m + revolve([(0, zt - 0.1), (r, zt - 0.1), (r, zt), (4.6, zt + 2.6), (4.6, zt + 2.8), (5.7, zt + 3.6), (5.7, ht - 0.4), (5.3, ht), (0, ht)], 72)
    duct = _pos(ext(poly([(-0.2, zc + 1.2), (r + 2.4, zc + 1.2), (r + 2.4, zt), (-0.2, zt)]), 0.6, r - 0.2).transform(np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])))
    m = m + duct + box([r + 2.3, 0.4, zc + 1.0], [r + 3.6, r + 0.0, zc + 6.9])      # the inlet, on the east, and its flange
    g = r + 0.15
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        x, y = g * math.cos(a), g * math.sin(a)
        m = m + (box([-leg / 2, -leg / 2, 0], [leg / 2, leg / 2, zc + hc]).rotate([0, 0, 45]).translate([x, y, 0]))
    ang = [(g * math.cos(math.pi / 4 + k * math.pi / 2), g * math.sin(math.pi / 4 + k * math.pi / 2)) for k in range(4)]
    for (x0, y0), (x1, y1) in zip(ang, ang[1:] + ang[:1]):       # braces that climb from leg to leg, so the legs hold one another
        d = math.hypot(x1 - x0, y1 - y0)
        for (a, b), (c, e) in (((x0, y0), (x1, y1)), ((x1, y1), (x0, y0))):
            m = m + _strut((a, b, zc - 2.0), (c, e, zc - 2.0 - d * 1.05), 1.5)
    lim = revolve([(0, -1), (r + 9, -1), (r + 9, zt - 9), (r, zt), (r, zt + 0.01), (r, ht + 1), (0, ht + 1)], 72)
    return main_(m ^ lim)


def _band(r0, r1, z, h, w=None):
    d = r1 - r0
    return revolve([(0, z - d), (r0, z - d), (r1, z), (r1, z + h), (r0, z + h + d), (0, z + h + d)], 72)


def _strut(p, q, w):
    p, q = np.array(p, float), np.array(q, float)
    c = lambda o: [tuple(o + np.array([x, y, z]) * w / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    return M.hull_points(c(p) + c(q))


def pipe(L, r=2.3):
    """A length of dust pipe standing on its end, a flange at the foot and lapped joints up it."""
    pts = [(0, 0), (r + 1.2, 0), (r + 1.2, 1.2), (r, 2.4)]
    z = 2.4
    while z < L - 6:
        z2 = z + 5.4
        pts += [(r, z2), (r + 0.35, z2 + 0.4), (r + 0.35, z2 + 1.2), (r, z2 + 1.6)]
        z = z2 + 1.6
    return revolve(pts + [(r, L), (0, L)], 40)


def stack(H=124.0, r0=5.4, r1=4.5):
    """A boiler stack in rolled courses, lap over lap, the guys' collar with its four eyes, a flared crown with a rolled rim. The foot is plain."""
    pts = [(0, 0), (r0, 0), (r0, 1.0), (r0 + (r1 - r0) * 16.6 / H, 16.6)]      # plain as far as its collar
    z = 16.6
    n = 0
    R = lambda z: r0 + (r1 - r0) * z / H
    while z < H - 16:
        a, b = z, min(z + 9.2, H - 9)
        pts += [(R(a) + 0.45, a + 0.01), (R(a) + 0.45, a + 1.0), (R(b), b - 0.4)]
        z = b
        n += 1
    pts += [(R(H - 9), H - 8.0), (r1 + 1.5, H - 5.2), (r1 + 1.5, H - 3.6), (r1 + 0.9, H - 3.0), (r1 + 0.9, H - 1.8), (r1 + 1.6, H - 1.0), (r1 + 1.6, H), (0, H)]
    m = revolve(pts, 72)
    zg = 16.6 + 9.2 * 7 + 3.0
    m = m + revolve([(0, zg - 1.4), (R(zg), zg - 1.4), (R(zg) + 1.2, zg), (R(zg) + 1.2, zg + 1.8), (0, zg + 1.8)], 72)
    for k in range(4):
        m = m + M.hull_points([(R(zg) - 0.6, -0.9, zg - 2.8), (R(zg) - 0.6, 0.9, zg - 2.8), (R(zg) + 0.6, -0.9, zg + 1.8), (R(zg) + 0.6, 0.9, zg + 1.8), (R(zg) + 2.8, -0.9, zg + 0.9), (R(zg) + 2.8, 0.9, zg + 0.9), (R(zg) + 2.8, -0.9, zg + 1.8), (R(zg) + 2.8, 0.9, zg + 1.8)]).rotate([0, 0, 45 + 90 * k])
    return m - M.cylinder(12.0, r1 - 1.7, r1 - 0.6, 48).translate([0, 0, H - 11.9])


def mine_car(L=23.0, W=13.6, H=10.6, seed=0):
    """(everything, the height the load starts): a wooden mine car, ironed at its corners, on four spoked wheels, heaped with coal. A pocket in its
    floor drops over a block on the track."""
    b = M.hull_points([(x * (L / 2 - q), y * (W / 2 - q), z) for x in (-1, 1) for y in (-1, 1) for z, q in ((2.2, 1.0), (H, 0.0))]) + box([-L / 2 + 2.4, -4.3, 0], [L / 2 - 2.4, 4.3, 3.0])
    g = []
    for v in (4.6, 6.8, 9.0):
        g += [box([-L, -W, v], [L, W, v + 0.4])]
    core = M.hull_points([(x * (L / 2 - q - 0.45), y * (W / 2 - q - 0.45), z) for x in (-1, 1) for y in (-1, 1) for z, q in ((2.0, 1.0), (H + 0.1, 0.0))])
    b = (b - union(g)) + core
    st = []
    for x in (-L / 2 + 1.2, -3.2, 3.2, L / 2 - 1.2):             # irons
        for s in (-1, 1):
            st.append(M.hull_points([(x + d, s * (W / 2 - 1.0 + e), 2.4) for d in (-0.6, 0.6) for e in (-0.4, 0.4)] + [(x + d, s * (W / 2 + e), H) for d in (-0.6, 0.6) for e in (-0.4, 0.45)]))
    for s in (-1, 1):
        for y in (-W / 2 + 1.4, 0, W / 2 - 1.4):
            st.append(M.hull_points([(s * (L / 2 - 1.0 + e), y + d, 2.4) for d in (-0.6, 0.6) for e in (-0.4, 0.4)] + [(s * (L / 2 + e), y + d, H) for d in (-0.6, 0.6) for e in (-0.4, 0.45)]))
        st.append(M.hull_points([(s * (L / 2 - 1.2), y, z) for y in (-1.6, 1.6) for z in (0.0, 3.6)] + [(s * (L / 2 + 0.9), y, z) for y in (-1.6, 1.6) for z in (1.2, 3.6)]))
    wh = []
    for x in (-5.6, 5.6):
        for s in (-1, 1):
            c = circle((0, 3.0), 3.0, 40)
            sp = cs_union([rect(-0.4, 0, 0.4, 3.0).rotate(60 * k).translate((0, 3.0)) for k in range(6)])
            q = ext(c, 0, 1.8) + ext((c - circle((0, 3.0), 2.2, 32)) + sp + circle((0, 3.0), 0.95, 16), 1.79, 2.4)
            wh.append(_pos(q.transform(np.array([[1.0, 0, 0, x], [0, 0, s * 1.0, s * 4.2], [0, 1.0, 0, 0]]))))
    m = union([b] + st + wh)
    rng = np.random.default_rng(seed + 60)
    pr = lambda x, y: H - 0.4 + 2.6 * (1 - (2 * x / L) ** 2) * (1 - (2 * y / W) ** 2) ** 0.6 if abs(2 * x / L) < 1 and abs(2 * y / W) < 1 else H - 0.4
    ld = [M.hull_points([(x * (L / 2 - 1.1) * k, y * (W / 2 - 1.1) * k, z) for x in (-1, 1) for y in (-1, 1) for k, z in ((1.0, H - 1.0), (1.0, H + 0.3), (0.45, H + 1.9))])]
    for _ in range(120):
        x, y = rng.uniform(-L / 2 + 1.7, L / 2 - 1.7), rng.uniform(-W / 2 + 1.7, W / 2 - 1.7)
        ld.append(lump(rng, rng.uniform(0.8, 1.5)).translate([x, y, pr(x, y)]))
    ld = union(ld) ^ box([-L / 2 + 0.7, -W / 2 + 0.7, H - 1.2], [L / 2 - 0.7, W / 2 - 0.7, H + 9])
    m = main_(m.trim_by_plane([0, 0, 1.0], 0.0) + ld)
    return m - box([-5.15, -2.65, -1], [5.15, 2.65, 1.6]), H


def sheave(r=10.0, n=8):
    """The great wheel the plane's rope runs over: a grooved rim, spokes that swell at both ends, a hub with a hole for its pin. Flat."""
    rim = circle((0, 0), r, 96) - circle((0, 0), r - 1.7, 96)
    sp = []
    for k in range(n):
        sp.append(poly([(-0.95, 1.6), (0.95, 1.6), (0.5, r * 0.5), (0.9, r - 1.2), (-0.9, r - 1.2), (-0.5, r * 0.5)]).rotate(360.0 * k / n))
    hub = circle((0, 0), 2.9, 40)
    m = ext(circle((0, 0), r - 0.7, 96) - circle((0, 0), r - 1.7, 96), 0, 3.0) + ext(rim, 0, 1.0) + ext(cs_union(sp).offset(0.35, RND, 2.0, 12) ^ circle((0, 0), r - 0.9, 96), 0.0, 2.2) + ext(hub, 0, 3.0)
    f = [revolve([(0, 1.9 + 0.2 * k), (r - 0.7 + 0.18 * k, 1.9 + 0.2 * k), (r - 0.7 + 0.18 * k, 2.11 + 0.2 * k), (0, 2.11 + 0.2 * k)], 96) for k in range(5)]
    m = m + (union(f) - M.cylinder(9, r - 1.7, r - 1.7, 96)) + ext(rim, 2.8, 3.4)
    return m - M.cylinder(9, 1.75, 1.75, 32).translate([0, 0, -1])


def bull_gear(r=8.4, n=22, h=3.0, k=5):
    pts = []
    for i in range(n):
        for d, q in ((-0.27, r - 1.5), (-0.17, r), (0.17, r), (0.27, r - 1.5)):
            a = math.tau * (i + d) / n
            pts.append((q * math.cos(a), q * math.sin(a)))
    g = poly(pts)
    web = circle((0, 0), r - 2.9, 64) - circle((0, 0), 2.6, 32) - cs_union([rect(-0.75, 0, 0.75, 20).rotate(360.0 * i / k) for i in range(k)])
    return ext(g - web, 0, h) + ext(circle((0, 0), 2.6, 32), 0, h + 0.8) - M.cylinder(9, 1.2, 1.2, 24).translate([0, 0, -1])


def crusher_roll(L=21.0, r=5.2):
    """A spare crusher roll lying in its chocks: rows of cast teeth round a drum, set staggered."""
    ax = np.array([[0, 0, 1.0, -L / 2], [1.0, 0, 0, 0], [0, 1.0, 0, r + 1.8]])
    m = _pos(M.cylinder(L, r, r, 48).transform(ax)) + _pos(M.cylinder(L + 7, 1.8, 1.8, 32).translate([0, 0, -3.5]).transform(ax))
    t = []
    for i, x in enumerate(np.arange(-L / 2 + 1.8, L / 2 - 1.2, 2.9)):
        for k in range(10):
            a = math.tau * (k + 0.5 * (i % 2)) / 10
            c, s = math.cos(a), math.sin(a)
            if s < -0.55:
                continue
            q = lambda e, d, h: (x + e, (r + h) * c - d * s, (r + h) * s + d * c + r + 1.8)
            t.append(M.hull_points([q(e, d, -0.5) for e in (-1.05, 1.05) for d in (-1.0, 1.0)] + [q(e, d, 1.5) for e in (-0.45, 0.45) for d in (-0.4, 0.4)]))
    sk = union([box([s * L * 0.30 - 1.6, -7.4, 0], [s * L * 0.30 + 1.6, 7.4, 2.0]) + M.hull_points([(s * L * 0.30 + e, y, z) for e in (-1.6, 1.6) for y, z in ((-7.0, 1.9), (7.0, 1.9), (-5.2, 5.0), (5.2, 5.0))]) for s in (-1, 1)])
    sk = sk + union([box([-L / 2 - 2.4, y - 1.3, 0], [L / 2 + 2.4, y + 1.3, 1.6]) for y in (-4.6, 4.6)]) + box([-L / 2 + 1.2, -2.2, 0], [L / 2 - 1.2, 2.2, 4.4])
    return main_(m + union(t) + sk)


def log_crib(xs, ztop, y0, y1, seed=0, d=3.0):
    """Cribbing of round timbers: stretchers along x and headers through them by turns, solid inside. ``ztop(x)`` the slope it carries, z from 0."""
    rng = np.random.default_rng(seed)
    x0, x1 = xs
    zm = max(ztop(x0), ztop(x1))
    m = M.hull_points([(x, y, z) for y in (y0 + 0.9, y1 - 0.9) for x, z in ((x0 + 0.9, 0), (x1 - 0.9, 0), (x0 + 0.9, max(ztop(x0 + 0.9), 0.1)), (x1 - 0.9, ztop(x1 - 0.9)))])
    logs = []
    k = 0
    z = d / 2 - 0.35
    while z < zm + d:
        if k % 2 == 0:
            for y in (y0 + 0.9, y1 - 0.9):
                logs.append(_log((x0 - 0.4 - rng.uniform(0, 0.8), y, z), (x1 + 0.2, y, z), d / 2))
        else:
            for x in np.arange(x0 + 3.2, x1 - 1.0, 8.2):
                logs.append(_log((x + rng.uniform(-0.5, 0.5), y0 - 0.75, z), (x, y1 + 0.75, z), d / 2 - 0.1))
            for x in (x0 + 0.9, x1 - 0.9):
                logs.append(_log((x, y0 + 0.4, z), (x, y1 - 0.4, z), d / 2 - 0.2))
        z += d * 0.88
        k += 1
    m = m + union(logs)
    s = (ztop(x1) - ztop(x0)) / (x1 - x0)
    m = m.trim_by_plane([s, 0.0, -1.0] / np.hypot(s, 1.0), (s * x0 - ztop(x0)) / math.hypot(s, 1.0))
    return main_(m.trim_by_plane([0, 0, 1.0], 0.0))


def _log(p, q, r, n=10):
    """A round timber lying level: ten flats, one of them down, so it prints."""
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    s = np.array([-d[1], d[0], 0])
    a = [math.pi / n + math.tau * k / n for k in range(n)]
    c = [s * (r * math.cos(t)) + np.array([0, 0, 1.0]) * (r * math.sin(t)) for t in a]
    e = d * 0.35
    return M.hull_points([tuple(p + v + e) for v in c] + [tuple(p + v * 0.8) for v in c] + [tuple(q + v - e) for v in c] + [tuple(q + v * 0.8) for v in c])


def props(L=44.0, n=5, r=1.55, seed=3):
    """A stack of pit props chained between stakes, on two bearers: one solid."""
    rng = np.random.default_rng(seed)
    out = [box([x - 1.3, -n * r - 1.6, 0], [x + 1.3, n * r + 1.6, 1.5]) for x in (-L * 0.32, L * 0.32)]
    for row in range(3):
        k = n - row
        for i in range(k):
            y = (i - (k - 1) / 2) * r * 1.94
            a, b = rng.uniform(-1.4, 0.6), rng.uniform(-0.6, 1.4)
            z = 1.4 + r + row * r * 1.70
            out.append(_log((-L / 2 + a, y, z), (L / 2 + b, y, z), r))
    out.append(box([-L / 2 + 2.6, -n * r + 0.6, 0], [L / 2 - 2.6, n * r - 0.6, 1.4 + r]))
    for x in (-L * 0.32, L * 0.32):
        out += [box([x - 0.9, s * (n * r + 0.5) - 0.8, 0], [x + 0.9, s * (n * r + 0.5) + 0.8, 6.6]) for s in (-1, 1)]
    return main_(union(out))


def barrels(n=3, seed=0):
    """Oil barrels on a skid, one lying down."""
    rng = np.random.default_rng(seed)
    def one(h=8.6, r=2.9):
        z = np.linspace(0, h, 15)
        q = [(r * (0.82 + 0.18 * math.sin(math.pi * t / h)) + (0.3 if min(abs(t - p) for p in (0.6, 2.6, h - 2.6, h - 0.6)) < 0.5 else 0.0), t) for t in z]
        return revolve([(0, 0)] + q + [(0, h)], 28) - M.cylinder(2, r * 0.66, r * 0.72, 28).translate([0, 0, h - 0.6])
    m = [box([-4.6, -4.2, 0], [6.4 * n - 1.8, 4.2, 1.4]) - union([box([-9, y, 1.0], [99, y + 0.5, 2]) for y in (-2.4, -0.3, 1.8)])]
    for k in range(n):
        m.append(one().rotate([0, 0, 40 * k]).translate([6.3 * k - 0.4, rng.uniform(-0.6, 0.6), 1.3]))
    return main_(union(m))


def sand_box():
    """The yard's sand box: a sloping lid, a hasp, SAND not written on it because everyone knows."""
    prof = poly([(-4.4, 0), (4.4, 0), (4.4, 6.8), (-4.4, 9.4)])
    m = _pos(ext(prof, -7.5, 7.5).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])))
    g = [box([-9, -9, z], [9, 9, z + 0.4]) for z in (2.2, 4.4)]
    m = (m - union(g)) + (m ^ box([-7.0, -3.9, 0], [7.0, 3.9, 6.2]))
    lid = _pos(ext(poly([(-5.2, 9.55), (5.2, 6.5), (5.2, 7.9), (-5.2, 10.95)]) + poly([(-4.4, 9), (4.9, 6.2), (4.9, 7), (-4.4, 9.6)]), -8.2, 8.2).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])))
    lid = lid ^ (m + box([-8.2, -5.2, 5.0], [8.2, 5.2, 12]))
    b = [box([s * 7.4 - 0.7, -4.8, 0], [s * 7.4 + 0.7, 4.8, 9.0]) for s in (-1, 1)]
    under = M.hull_points([(x, y, z) for q, y, z in ((7.4, 4.3, 5.4), (8.2, 5.2, 6.5)) for x in (-q, q) for y in (-y, y)])
    return main_(m + lid + (union(b) ^ box([-9, -5, 0], [9, 5, 6.4])) + under)
