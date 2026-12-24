"""Ornament for a New England three-decker of 1894 (hoarch.buildings.halloran): original drawing, three flats and three families, each
with its own hand. The first floor is Irish (a harp, shamrocks, a three-strand plait), the second Swedish (a painted wooden horse,
gourd flowers on a rolling stem, knitted stitches), the third French Canadian (snowshoes, a maple leaf, a sash of arrows).

Everything lies in the plane (u to the right, v up), w away from the house. No stroke under 0.8 mm where it stands free.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M, Mesh

from .core import box, circle, cs_union, poly, rect, revolve, slab, union
from .desertdeco import _spline, line, main_, open_
from .emporium import both, fit, mir, oval, png, rep, soft, wrap      # plain tools, no ornament
from .ornament import ext
from .storefront import text_cs
from .textile import _insert, band

MIT, RND = JoinType.Miter, JoinType.Round


def smooth(cs, r=0.3):
    """Round the corners both ways; what is thinner than ``2 r`` is lost, slots narrower than ``2 r`` close."""
    return cs.offset(r, RND, 2.0, 16).offset(-2 * r, RND, 2.0, 16).offset(r, RND, 2.0, 16)


def curve(pts, n=8):
    return poly(_spline(np.array(pts + [pts[0]], float), n))


# ------------------------------------------------------------------ the first floor's hand
def heartleaf(p, ang, s):
    """One leaf of a shamrock, its point at ``p``."""
    r = 0.29 * s
    h = CS.hull_points([(0.0, 0.0), (0.05 * s, 0.0)] + [(0.62 * s + r * math.cos(t), r * 0.98 + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)])
    h = h + h.mirror((0, 1))
    return h.rotate(ang).translate(p)


def shamrock(c, s=3.0, stem=1.0, turn=0.0):
    """Three heart leaves on a bent stem; ``s`` the length of a leaf."""
    x, y = c
    out = [heartleaf(c, 90 + turn + a, s) for a in (0, 118, -118)] + [circle(c, 0.16 * s, 14)]
    if stem:
        out.append(band([(x, y), (x + 0.10 * s, y - 0.5 * s * stem), (x + 0.42 * s, y - 0.98 * s * stem)], (0.42, 0.42, 0.6), 5))
    return cs_union(out)


def plait(L, h, p=None, w=1.05, gap=0.42):
    """Three strands plaited: over and under, with a sunk line where one goes behind."""
    p = p or 3.05 * h
    n = max(1, round(L / p))
    p = L / n
    A = h / 2 - w / 2 - 0.05
    x = np.linspace(-p, L + p, int(24 * (n + 2)) + 1)
    ys = [h / 2 + A * np.sin(2 * math.pi * (x / p + k / 3)) for k in range(3)]
    st = [band(np.c_[x, y][::2], w / 2, 1) for y in ys]
    out = [st[0], st[1], st[2]]
    # where two strands cross, the one that goes under is cut back either side
    for i in range(3):
        for j in range(i + 1, 3):
            d = ys[i] - ys[j]
            for k in np.nonzero(d[:-1] * d[1:] < 0)[0]:
                t = d[k] / (d[k] - d[k + 1])
                q = (x[k] + t * (x[k + 1] - x[k]), ys[i][k] + t * (ys[i][k + 1] - ys[i][k]))
                up = i if (q[1] > h / 2) else j                     # the upper crossings and the lower turn about
                dn = j if up == i else i
                near = rect(q[0] - 1.15 * w, q[1] - 1.15 * w, q[0] + 1.15 * w, q[1] + 1.15 * w)
                out[dn] = out[dn] - (st[up].offset(gap, RND, 2.0, 12) ^ near)
    m = open_(cs_union(out) ^ rect(0, 0, L, h), 0.3)
    return cs_union([c for c in m.decompose() if c.area() > 1.3 * w * w])


def harp(h=7.0):
    """A small harp standing on its foot, its middle at (0, h / 2); the strings are the ground left between."""
    k = h / 7.0
    P = lambda pts: [(x * k, y * k) for x, y in pts]
    body = band(P([(-2.35, 0.55), (-1.2, 2.2), (0.2, 4.0), (1.55, 5.85)]), (0.95 * k, 0.8 * k, 0.55 * k), 7)      # the sound box
    pil = band(P([(-2.15, 0.5), (-2.75, 2.6), (-2.35, 4.9), (-2.55, 6.5)]), (0.6 * k, 0.55 * k, 0.55 * k), 7)      # the bowed pillar
    neck = band(P([(-2.55, 6.45), (-1.3, 6.55), (0.1, 5.75), (1.6, 6.05)]), (0.62 * k, 0.55 * k, 0.6 * k), 7)
    st = cs_union([rect(x * k - 0.24, 0, x * k + 0.24, 6.1 * k) for x in (-1.55, -0.6, 0.35)])
    frame = cs_union([body, pil, neck, circle((-2.6 * k, 6.5 * k), 0.75 * k, 16), circle((1.7 * k, 6.05 * k), 0.8 * k, 16), rect(-3.0 * k, 0, -1.1 * k, 0.75 * k)])
    inner = poly(P([(-2.2, 1.0), (1.4, 5.6), (0.0, 5.9), (-1.4, 6.4), (-2.4, 6.2)]))
    return frame + (st ^ inner)


# ------------------------------------------------------------------ the second floor's hand
def horse(w=8.4):
    """A painted wooden horse, stub-legged, its crest cut round, facing left; the harness is sunk in it. Foot on v = 0."""
    k = w / 8.4
    o = [(-3.55, 5.55), (-4.05, 5.05), (-3.85, 4.45), (-3.0, 4.75), (-2.55, 4.4), (-2.55, 3.1), (-2.75, 1.4), (-2.75, 0.0), (-1.15, 0.0), (-1.05, 1.35), (0.0, 1.75),
         (1.25, 1.35), (1.3, 0.0), (2.95, 0.0), (3.0, 1.9), (3.15, 3.3), (2.75, 4.2), (1.5, 4.35), (0.1, 4.25), (-0.75, 5.0), (-1.35, 6.35), (-2.25, 7.15), (-2.75, 6.6)]
    m = poly([(x * k, y * k) for x, y in o]).offset(0.28, RND, 2.0, 16).offset(-0.56, RND, 2.0, 16).offset(0.28, RND, 2.0, 16)
    c = lambda pts: band([(x * k, y * k) for x, y in pts], 0.23, 6)
    cut = c([(-1.95, 5.9), (-1.7, 4.6), (-2.0, 2.6)]) + c([(-0.6, 4.7), (-0.15, 3.3), (-0.5, 1.9)]) + c([(0.7, 4.8), (1.15, 3.6), (2.3, 3.0), (3.4, 3.1)])
    return m - cut


def bellflower(p, ang, L, w):
    """A painted gourd flower: a berry, a fat tongue out of it, and a brush stroke rolled back on either side."""
    c = [circle((0.13 * L, 0), 0.2 * w, 18), CS.hull_points([(0.1 * L, 0.0)] + [(0.78 * L + 0.17 * w * math.cos(t), 0.17 * w * math.sin(t)) for t in np.linspace(0, 6.2, 14)])]
    for e in (1, -1):
        P = _spline(np.array([(0.12 * L, e * 0.12 * w), (0.42 * L, e * 0.40 * w), (0.74 * L, e * 0.42 * w), (0.80 * L, e * 0.62 * w)]), 5)
        c.append(band(P, (0.10 * w, 0.17 * w, 0.13 * w), 2))
        c.append(circle((0.78 * L, e * 0.60 * w), 0.15 * w, 14))
    return cs_union(c).rotate(ang).translate(p)


def comma(p, ang, L, w, bend=60.0):
    """A brush stroke: a fat round head at ``p`` drawn out to a tail that bends to its left."""
    a = np.radians(ang + bend * np.linspace(0, 1, 9))
    P = np.array(p, float) + np.vstack([[0, 0], np.cumsum(np.c_[np.cos(a), np.sin(a)][:-1], 0)]) * (L / 8)
    return band(P, (w * 0.42, w * 0.5, w * 0.36, 0.42), 4)


def gourds(L, h, p=11.0):
    """A rolling stem, a gourd flower in every bend, a brush stroke behind it."""
    n = max(2, round(L / p / 2) * 2)
    q = L / n
    A = h * 0.33
    x = np.linspace(0, L, 10 * n + 1)
    out = [band(np.c_[x, h / 2 + A * np.cos(math.pi * x / q)][::2], 0.45, 2)]
    for k in range(n):
        s = 1 if k % 2 == 0 else -1                             # the stem goes down (s = 1) or up through this bay
        c = q * (k + 0.5)
        out += [bellflower((c + 0.02 * q, h / 2 + s * 0.02 * h), s * 40, h * 0.82, h * 0.52), comma((c - 0.06 * q, h / 2 - s * 0.04 * h), 180 + s * 30, h * 0.72, h * 0.30, 70 * s)]
    return open_(cs_union(out), 0.3) ^ rect(0, 0, L, h)


def knit(L, h, p=2.5):
    """Knitted stitches: two rows of fat V's."""
    n, q = fit(L, p)
    w = 0.44 * q
    r = h / 2
    v = lambda x, y: both(CS.hull_points([(0.18, y), (w * 0.62, y), (w + 0.12, y + r * 0.86), (w - 0.62, y + r * 0.86)])).translate((x, 0))
    return cs_union([v(q * (k + 0.5), r * j + 0.05) for k in range(n) for j in range(2)])


# ------------------------------------------------------------------ the third floor's hand
def maple(c, s=6.0, stem=True):
    """A maple leaf ``s`` tall."""
    half = [(0.0, 1.0), (0.10, 0.80), (0.23, 0.87), (0.19, 0.62), (0.28, 0.58), (0.36, 0.70), (0.42, 0.62), (0.58, 0.64), (0.52, 0.50), (0.60, 0.42), (0.32, 0.22), (0.33, 0.12), (0.06, 0.16), (0.045, 0.16)]
    q = [(x, y) for x, y in half] + [(-x, y) for x, y in half[::-1][:-1]]
    m = poly([(c[0] + x * s, c[1] + (y - 0.5) * s) for x, y in q])
    if stem:
        m = m + rect(c[0] - 0.42, c[1] - 0.56 * s, c[0] + 0.42, c[1] - 0.2 * s)
    return m.offset(0.12, RND, 2.0, 12)


def snowshoe(L=8.4, w=4.0):
    """A snowshoe standing on its tail, laced."""
    t = np.linspace(0, 1, 17)
    hw = np.interp(t, (0, 0.2, 0.42, 0.7, 0.9, 1.0), (0.5, 0.6, 0.36 * w, 0.5 * w, 0.42 * w, 0.0))
    o = poly(np.vstack([np.c_[hw, L * t], np.c_[-hw, L * t][::-1][1:]])).offset(0.35, RND, 2.0, 16).offset(-0.35, RND, 2.0, 16)
    i = o.offset(-0.75, RND, 2.0, 16)
    return (o - i) + ((rect(-w, L * 0.47, w, L * 0.47 + 0.8) + rect(-w, L * 0.70, w, L * 0.70 + 0.8)) ^ o)


def snowshoes(s=8.4):
    """A pair, crossed."""
    a, b = (snowshoe(s, 0.5 * s).translate((0, -s * 0.36)).rotate(e * 30) for e in (1, -1))
    o = b + (b.offset(3, RND).offset(-3, RND))
    return smooth((a - o.offset(0.45, RND, 2.0, 12)) + b, 0.2)


def ship(w=9.0):
    """A schooner under full sail on two waves; foot on v = 0."""
    k = w / 9.0
    P = lambda *p: poly([(x * k, y * k) for x, y in p])
    hull = P((-4.3, 2.05), (-3.6, 1.0), (2.7, 1.0), (4.2, 2.35), (2.6, 1.95), (-2.6, 1.95))
    s1 = curve([(-3.5 * k, 2.5 * k), (-1.4 * k, 2.5 * k), (-1.35 * k, 6.5 * k), (-1.75 * k, 6.6 * k), (-2.7 * k, 5.2 * k)], 5)
    s2 = curve([(-0.75 * k, 2.5 * k), (1.35 * k, 2.5 * k), (1.35 * k, 7.0 * k), (0.95 * k, 7.0 * k), (-0.2 * k, 5.3 * k)], 5)
    s3 = P((1.95, 2.6), (3.9, 2.75), (1.95, 6.1))
    sea = band([(x * k, (0.45 + 0.22 * math.sin(2.1 * x)) * k) for x in np.linspace(-4.4, 4.4, 15)], 0.42, 2)
    masts = [rect(a * k, 1.5 * k, (a + 0.8) * k, b * k) for a, b in ((-2.2, 2.7), (0.2, 2.7), (2.1, 2.9))]
    return cs_union([hull, s1, s2, s3, sea] + masts)


def arrows(L, h, p=4.2, w=0.95):
    """A woven sash: arrowheads by turns to the right and to the left, nested, a lozenge where they part."""
    n = max(1, round(L / (6 * p)))
    q = L / n
    out = []
    for k in range(n):
        c = q * (k + 0.5)
        out.append(poly([(c - 1.25, h / 2), (c, h / 2 + 1.25), (c + 1.25, h / 2), (c, h / 2 - 1.25)]))
        for e in (1, -1):
            for x in np.arange(1.9, q / 2 + 0.1, 2.05):
                out.append(poly([(c + e * a, b) for a, b in ((x + h / 2, h), (x + h / 2 + w * 1.2, h), (x + w * 1.2, h / 2), (x + h / 2 + w * 1.2, 0), (x + h / 2, 0), (x, h / 2))]) ^ rect(min(c, c + e * q / 2), 0, max(c, c + e * q / 2), h))
    return open_(cs_union(out), 0.3)


def herring(L, h, p=2.0, w=1.4):
    """Slanted boards in two rows that meet on a point: arrow after arrow along a wall."""
    q = h / 2
    out = [poly([(u + a, b) for a, b in ((0, 0), (w, 0), (w + q, q), (w, h), (0, h), (q, q))]) for u in np.arange(-q - w, L + 0.1, p)]
    return cs_union(out) ^ rect(0, 0, L, h)


# ------------------------------------------------------------------ windows: a dark light, cream sashes, a cream frame of each floor's own
CAS = 0.8


def _tri(op):
    """One flat-topped hole for a group of lights."""
    b = op.bounds()
    return rect(*b)


def _ring(op, d):
    return op.offset(d, MIT, 4.0) - op.offset(-0.35, MIT, 4.0)


def _lights(w, side=0.0, gap=2.0):
    """[(u0, u1)]: one light ``w`` wide, and one ``side`` wide either side of it."""
    out = [(-w / 2, w / 2)]
    if side:
        out = [(-w / 2 - gap - side, -w / 2 - gap)] + out + [(w / 2 + gap, w / 2 + gap + side)]
    return out


def win_one(w=10.8, h=17.6, side=0.0):
    """The first floor: square lights, a plaited board over them, an ogee crest with a shamrock standing on it, a scalloped apron."""
    Ls = _lights(w, side)
    op = cs_union([rect(a, 0, b, h) for a, b in Ls])
    W = Ls[-1][1]
    bars = rect(-99, h * 0.5 - 0.5, 99, h * 0.5 + 0.5) + rect(-0.36, h * 0.5, 0.36, h)
    out = rect(-W - 1.7, 0, W + 1.7, h + 3.8)
    jamb = both(rect(W + 0.5, 0, W + 1.25, h)) + (both(rect(w / 2 + 0.62, 0, w / 2 + 1.38, h)) if side else CS())
    sill = rect(-W - 2.5, -1.6, W + 2.5, 0.0)
    n = max(3, 2 * round(W / 3.6) + 1)
    q = 2 * (W + 1.2) / n
    ap = cs_union([circle((-W - 1.2 + q * (k + 0.5), -1.7), q / 2, 24) for k in range(n)]).offset(0.5, RND, 2.0, 16).offset(-0.5, RND, 2.0, 16) ^ rect(-99, -9, 99, -1.0)
    dots = cs_union([circle((-W - 1.2 + q * (k + 0.5), -2.5), 0.62, 14) for k in range(n)])
    shelf = rect(-W - 2.4, h + 3.6, W + 2.4, h + 4.6)
    x = np.linspace(-1, 1, 25)
    og = poly(np.vstack([[(-W - 1.6, h + 4.5)], np.c_[x * (W + 1.6), h + 4.8 + 1.9 * np.cos(math.pi * x / 2) ** 2.2], [(W + 1.6, h + 4.5)]]))
    sh = shamrock((0, h + 6.6), 2.75, 0.0)
    crest = og + (sh.offset(0.35, RND, 2.0, 14))
    pl = plait(2 * W + 2.2, 2.6, 7.6, 0.8, 0.4).translate((-W - 1.1, h + 0.75))
    frame = [(out - op.offset(-0.35, MIT, 4.0), 0.0, CAS), (jamb, 0.79, 1.4), (sill, 0.0, 1.8), (ap, 0.0, 1.0), (dots, 0.99, 1.6), (pl, 0.79, 1.4), (shelf, 0.0, 2.0), (crest, 0.0, 1.0), (sh, 0.99, 1.8)]
    s = _insert(op, bars, frame, cs_union([out, sill, ap, shelf, crest]))
    s["cut"] = _tri(op)
    return s


def _seg(a, b, h, rise, n=19):
    x = np.linspace(a, b, n)
    return poly(np.vstack([[(a, 0), (b, 0)], np.c_[x, h - rise * (2 * (x - (a + b) / 2) / (b - a)) ** 2][::-1]]))


def win_two(w=10.8, h=18.2, side=0.0):
    """The second floor: bowed heads under a rolled hood, a gourd flower and two brush strokes on the crown, bells under the sill."""
    Ls = _lights(w, side)
    W = Ls[-1][1]
    op = cs_union([_seg(a, b, h if a < 0 < b else h - 2.2, 2.2 if a < 0 < b else 1.2) for a, b in Ls])
    bars = rect(-99, h * 0.52 - 0.5, 99, h * 0.52 + 0.5) + rect(-0.36, 0, 0.36, h * 0.52)
    x = np.linspace(-1, 1, 33)
    drop_ = 2.6
    y = lambda d: h - drop_ * np.abs(x) ** 2.0 + d
    hood = band(np.c_[x * (W + 1.6), y(1.55)][::2], 0.85, 2)
    roll = both(circle((W + 1.75, h - drop_ + 0.75), 1.5, 24))
    eye = both(circle((W + 1.75, h - drop_ + 0.75), 0.7, 16))
    back = poly(np.vstack([[(-W - 1.6, 0), (W + 1.6, 0)], np.c_[x * (W + 1.6), y(1.6)][::-1]]))
    side_ = both(band([(W + 0.95, 0.0), (W + 1.15, h * 0.3), (W + 0.8, h * 0.6), (W + 0.95, h - drop_ - 0.4)], (0.62, 0.42, 0.62), 6))
    fl = bellflower((0, h + 1.9), 90, 5.6, 4.6)
    st = both(comma((2.0, h + 2.5), 24, 5.2, 1.9, -46))
    crest = cs_union([fl, st])
    sill = rect(-W - 2.3, -1.5, W + 2.3, 0.0)
    bells = [CS.hull_points([(u - 0.42, -1.4), (u + 0.42, -1.4), (u + 1.15, -3.3), (u - 1.15, -3.3)]) + circle((u, -3.5), 0.7, 14) for u in np.linspace(-W - 0.4, W + 0.4, 3 if not side else 7)]
    bl = cs_union(bells + [rect(-W - 1.0, -2.1, W + 1.0, -1.4)])
    frame = [(back - op.offset(-0.35, MIT, 4.0), 0.0, CAS), (side_, 0.79, 1.4), (hood, 0.0, 1.8), (roll, 0.0, 2.2), (eye, 2.19, 2.6), (crest.offset(0.3, RND, 2.0, 14), 0.0, 0.8), (crest, 0.79, 1.6), (sill, 0.0, 1.8), (bl, 0.0, 1.2)]
    s = _insert(op, bars, frame, cs_union([back, hood, roll, crest.offset(0.3, RND, 2.0, 14), sill, bl]))
    s["cut"] = _seg(-Ls[-1][1], Ls[-1][1], h, 2.2) if side else op
    return s


def win_three(w=10.8, h=18.0, side=0.0):
    """The third floor: small square lights round a clear one above, jambs that spread to the foot, a woven sash over them and a
    maple leaf on a low gable, arrowheads under the sill."""
    Ls = _lights(w, side)
    W = Ls[-1][1]
    op = cs_union([poly([(a, 0), (b, 0), (b, h - 1.4), (b - 1.4, h), (a + 1.4, h), (a, h - 1.4)]) for a, b in Ls])
    m = h * 0.46
    q = 1.78                                                    # a border light
    b0 = w / 2 - 0.95 - q - 0.35
    bars = rect(-99, m - 0.5, 99, m + 0.5) + ((both(rect(b0 - 0.35, m, b0 + 0.35, h)) + rect(-99, h - 0.95 - q - 0.7, 99, h - 0.95 - q) + rect(-99, m + 0.5 + q, 99, m + 1.2 + q)) ^ rect(-w / 2, m, w / 2, h))
    bars = bars + (cs_union([rect(a, m + (h - m) * 0.5 - 0.35, b, m + (h - m) * 0.5 + 0.35) for a, b in Ls if not a < 0 < b]))
    back = poly([(-W - 2.3, 0), (W + 2.3, 0), (W + 1.4, h * 0.6), (W + 1.4, h + 3.4), (-W - 1.4, h + 3.4), (-W - 1.4, h * 0.6)])
    jam = both(poly([(W + 0.5, 0.2), (W + 1.9, 0.2), (W + 1.05, h * 0.62), (W + 0.5, h * 0.62)])) + both(rect(W + 0.45, h * 0.62 + 0.6, W + 1.2, h))
    ar = arrows(2 * W + 2.0, 2.5, 3.6, 0.85).translate((-W - 1.0, h + 0.5))
    shelf = rect(-W - 2.3, h + 3.2, W + 2.3, h + 4.1)
    tip = 3.0 if not side else 3.6
    gab = poly([(-W - 1.7, h + 4.0), (W + 1.7, h + 4.0), (W + 1.7, h + 4.5), (0, h + 4.6 + tip), (-W - 1.7, h + 4.5)])
    rake = gab - gab.offset(-0.95, MIT, 4.0)
    leaf = maple((0, h + 6.4), 4.9, False)
    sill = rect(-W - 2.9, -1.5, W + 2.9, 0.0)
    n = 3 if not side else 7
    pts = cs_union([poly([(u - 1.7, -1.4), (u + 1.7, -1.4), (u, -3.7)]) for u in np.linspace(-W + 0.4, W - 0.4, n)])
    frame = [(back - op.offset(-0.35, MIT, 4.0), 0.0, CAS), (jam, 0.79, 1.4), (ar, 0.79, 1.4), (shelf, 0.0, 2.0), (gab + leaf.offset(0.3, RND, 2.0, 12), 0.0, 1.0), (rake, 0.99, 1.4), (leaf, 0.99, 2.0), (sill, 0.0, 1.8), (pts, 0.0, 1.2)]
    s = _insert(op, bars, frame, cs_union([back, shelf, gab, leaf.offset(0.3, RND, 2.0, 12), sill, pts]))
    s["cut"] = _tri(op)
    return s


WIN = {1: win_one, 2: win_two, 3: win_three}


def win_stair(k, w=12.4, h=22.0):
    """On the stair: one tall round-headed light, its lead a clover, a bell or a snowshoe; a ring of beads round the arch."""
    r = w / 2
    op = rect(-r, 0, r, h - r) + circle((0, h - r), r, 48)
    c = (0, h - r)
    if k == 1:
        lead = cs_union([circle((c[0] + 2.35 * math.cos(math.radians(a)), c[1] + 2.35 * math.sin(math.radians(a))), 2.4, 28) - circle((c[0] + 2.35 * math.cos(math.radians(a)), c[1] + 2.35 * math.sin(math.radians(a))), 1.65, 28) for a in (90, 210, 330)])
        bars = lead + rect(-0.36, 0, 0.36, c[1] - 2.8) + cs_union([rect(-r, y - 0.36, r, y + 0.36) for y in (c[1] - 4.8, (c[1] - 4.8) / 2)])
    elif k == 2:
        bars = cs_union([line([(-r - 9 + d, 0), (-r - 9 + d + h, h)], 0.72) + line([(r + 9 - d, 0), (r + 9 - d - h, h)], 0.72) for d in np.arange(-22, 40, 4.4)])
    else:
        o = oval(3.9, 7.0, (0, h * 0.54))
        bars = (o - o.offset(-0.75, RND, 2.0, 24)) + cs_union([rect(-r, y - 0.36, r, y + 0.36) for y in (h * 0.34, h * 0.54, h * 0.74)]) + rect(-0.36, 0, 0.36, h * 0.34) + rect(-0.36, h * 0.74, 0.36, h)
    fl = op.offset(1.9, RND, 2.0, 32) ^ rect(-99, 0, 99, 99)
    a = np.radians(np.linspace(0, 180, 11))
    bead = cs_union([circle((c[0] + (r + 1.05) * math.cos(t), c[1] + (r + 1.05) * math.sin(t)), 0.66, 14) for t in a]) + both(cs_union([circle((r + 1.05, y), 0.66, 14) for y in np.arange(1.2, h - r - 0.8, 1.95)]))
    sill = rect(-r - 2.5, -1.6, r + 2.5, 0)
    con = both(poly([(r - 1.6, -1.5), (r + 1.4, -1.5), (r + 0.4, -3.4), (r - 0.6, -3.4)]))
    return _insert(op, bars, [(fl - op.offset(-0.35, MIT, 4.0), 0.0, CAS), (bead, 0.79, 1.5), (sill, 0.0, 1.8), (con, 0.0, 1.2)], cs_union([fl, sill, con]))


# ------------------------------------------------------------------ doors: a coloured leaf, a cream frame
def _door(op, holes, relief, frame, seat):
    """``holes``: the glass; ``relief``: what stands on the leaf, panels and mouldings."""
    plug = op.offset(-0.15, MIT, 4.0)
    return _insert(op, plug - holes, [(c, -0.7, a) for c, a in relief] + frame, seat)


def door_one(w=13.0, h=24.0):
    """The Hallorans' front door: two leaves with a tall oval light in each, a shamrock over a plait in the transom, columns wound
    with ribbon, the plait again over a harp-shouldered hood."""
    op = rect(-w / 2, 0, w / 2, h)
    lw = w / 2
    H = 18.6
    ov = both(oval(1.75, 4.1, (lw / 2 + 0.05, 12.2)))
    tr = rect(-w / 2 + 0.9, H + 1.1, w / 2 - 0.9, h - 0.8)
    clo = shamrock((0, H + 2.85), 2.0, 0.0) + rect(-0.4, H, 0.4, H + 2.8)
    holes = ov + (tr - clo)
    rim = both(oval(2.45, 4.8, (lw / 2 + 0.05, 12.2)) - oval(1.75, 4.1, (lw / 2 + 0.05, 12.2)))
    pan = both(rect(1.0, 1.4, lw - 1.0, 5.6) - rect(1.75, 2.15, lw - 1.75, 4.85)) + both(shamrock((lw / 2 + 0.05, 3.3), 1.3, 0.0))
    meet = rect(-0.45, 0, 0.45, H)
    rail = rect(-w / 2, H, w / 2, H + 1.0)
    col = both(rect(w / 2 + 0.25, 0, w / 2 + 2.55, h + 0.2))
    wind = both(cs_union([line([(w / 2 + 0.1, y), (w / 2 + 2.7, y + 2.2)], 0.9) for y in np.arange(2.0, h - 2.5, 2.6)]) ^ rect(w / 2 + 0.5, 2.6, w / 2 + 2.3, h - 1.2))
    base = both(rect(w / 2 + 0.05, 0, w / 2 + 2.9, 2.4)) + both(rect(w / 2 + 0.05, h - 1.0, w / 2 + 2.9, h + 0.2))
    back = rect(-w / 2 - 2.55, 0, w / 2 + 2.55, h + 4.0)
    pl = plait(w + 4.0, 2.7, 7.8, 0.82, 0.4).translate((-w / 2 - 2.0, h + 0.75))
    shelf = rect(-w / 2 - 3.5, h + 3.8, w / 2 + 3.5, h + 4.9)
    x = np.linspace(0, 1, 15)
    sw = both(band(np.c_[1.6 + x * (w / 2 + 0.6), h + 5.6 + 3.4 * np.sin(math.pi * (0.5 + 0.5 * x)) ** 1.5][::2], (0.95, 0.75, 0.6), 3)) + both(circle((2.1, h + 8.6), 1.25, 20))
    mid = poly([(-w / 2 - 2.4, h + 4.8), (w / 2 + 2.4, h + 4.8), (w / 2 - 1.0, h + 6.2), (2.4, h + 8.4), (-2.4, h + 8.4), (1.0 - w / 2, h + 6.2)])
    frame = [((back - op.offset(-0.35, MIT, 4.0)) - rect(-w / 2, -1, w / 2, 1), 0.0, CAS), (col, 0.0, 1.2), (wind, 1.19, 1.8), (base, 0.0, 2.0), (pl, 0.79, 1.5), (shelf, 0.0, 2.4), (mid, 0.0, 1.0), (sw, 0.0, 2.0)]
    return _door(op, holes, [(rim, -0.1), (pan, -0.1), (meet, 0.0), (rail, 0.0)], frame, cs_union([back, base, shelf, mid, sw]))


def door_two(w=10.4, h=23.0):
    """The second floor's: a round-headed leaf, two tall lights that lean together over a gourd flower, brush strokes on the brow."""
    r = w / 2
    op = rect(-r, 0, r, h - r) + circle((0, h - r), r, 48)
    c = h - r
    li = (oval(3.7, 3.7, (0, c + 0.1)) + rect(-3.7, 9.6, 3.7, c)) - rect(-0.5, 0, 0.5, 99) - circle((0, c - 3.4), 1.5, 24)
    holes = li
    pan = rect(-3.7, 1.4, 3.7, 8.2) - rect(-2.95, 2.15, 2.95, 7.45)
    fl = bellflower((0, 2.4), 90, 4.9, 3.9)
    fr = op.offset(2.3, RND, 2.0, 40) ^ rect(-99, 0, 99, 99)
    n = 9
    a = np.radians(np.linspace(8, 172, n))
    ray = cs_union([comma((((r + 0.75) * math.cos(t)), c + (r + 0.75) * math.sin(t)), math.degrees(t) - 0, 3.2, 1.7, 40 if t < math.pi / 2 - 0.01 else -40 if t > math.pi / 2 + 0.01 else 0) for t in a])
    disc = op.offset(3.6, RND, 2.0, 40) ^ rect(-99, c - 0.4, 99, 99)
    imp = both(rect(r + 0.1, c - 1.4, r + 3.1, c - 0.2))
    col = both(cs_union([circle((r + 1.25, y), 1.02, 18) for y in np.arange(3.0, c - 2.0, 1.75)]))
    foot = both(rect(r + 0.1, 0, r + 2.7, 2.0))
    frame = [(((fr + disc) - op.offset(-0.35, MIT, 4.0)) - rect(-r, -1, r, 1), 0.0, CAS), (ray ^ (disc - op.offset(0.3, RND, 2.0, 24)), 0.79, 1.6), (imp, 0.0, 1.8), (col, 0.79, 1.6), (foot, 0.0, 1.6)]
    return _door(op, holes, [(pan, -0.1), (fl, -0.1)], frame, cs_union([fr, disc, imp, foot]))


def door_three(w=10.4, h=23.0):
    """The third floor's: a leaf like a snowshoe's web in a splayed frame, a woven sash for a lintel, a leaf on the point."""
    op = rect(-w / 2, 0, w / 2, h)
    H = h - 4.6
    o = oval(3.5, 5.6, (0, 11.2))
    holes = (o - cs_union([rect(-9, y - 0.4, 9, y + 0.4) for y in (8.3, 11.2, 14.1)]) - rect(-0.4, 0, 0.4, 99)) + (rect(-w / 2 + 0.9, H + 1.1, w / 2 - 0.9, h - 0.9) - both(rect(1.0, 0, 1.8, 99)))
    rim = o.offset(0.75, RND, 2.0, 32) - o
    pan = poly([(-3.9, 1.2), (3.9, 1.2), (3.9, 3.0), (0, 4.6), (-3.9, 3.0)])
    rail = rect(-w / 2, H, w / 2, H + 0.9)
    back = poly([(-w / 2 - 3.2, 0), (w / 2 + 3.2, 0), (w / 2 + 2.0, h * 0.55), (w / 2 + 2.0, h + 3.8), (-w / 2 - 2.0, h + 3.8), (-w / 2 - 2.0, h * 0.55)])
    ar = arrows(w + 3.0, 2.7, 3.6, 0.85).translate((-w / 2 - 1.5, h + 0.55))
    js = both(cs_union([poly([(w / 2 + 0.5, y), (w / 2 + 1.75, y + 1.0), (w / 2 + 0.5, y + 2.0)]) for y in np.arange(0.8, h - 2, 2.5)]))
    shelf = rect(-w / 2 - 2.9, h + 3.6, w / 2 + 2.9, h + 4.6)
    gab = poly([(-w / 2 - 2.2, h + 4.5), (w / 2 + 2.2, h + 4.5), (0, h + 8.6)])
    leaf = maple((0, h + 7.0), 4.6, False)
    frame = [((back - op.offset(-0.35, MIT, 4.0)) - rect(-w / 2, -1, w / 2, 1), 0.0, CAS), (js, 0.79, 1.5), (ar, 0.79, 1.5), (shelf, 0.0, 2.2), (gab, 0.0, 1.0), (leaf, 0.0, 2.0)]
    return _door(op, holes, [(rim, -0.1), (pan, -0.1), (rail, 0.0)], frame, cs_union([back, shelf, gab, leaf]))


def door_back(k, w=9.6, h=22.6):
    """At the back: a plain good door, six small lights over two panels; the lintel tells whose it is."""
    op = rect(-w / 2, 0, w / 2, h)
    q = 2.2
    holes = cs_union([rect(x - q / 2, y, x + q / 2, y + 3.2) for x in (-2.95, 0, 2.95) for y in (11.6, 15.6)])
    pan = both(rect(0.6, 1.3, 4.0, 9.6) - rect(1.3, 2.0, 3.3, 8.9))
    back = rect(-w / 2 - 1.7, 0, w / 2 + 1.7, h + 3.4)
    lin = {1: cs_union([shamrock((u, h + 1.8), 1.5, 0.0) for u in (-4.4, 0, 4.4)]), 2: knit(w + 2.0, 2.4, 2.4).translate((-w / 2 - 1.0, h + 0.55)), 3: arrows(w + 2.0, 2.4, 3.4, 0.85).translate((-w / 2 - 1.0, h + 0.55))}[k]
    jam = both(rect(w / 2 + 0.55, 0.0, w / 2 + 1.3, h))
    shelf = rect(-w / 2 - 2.5, h + 3.2, w / 2 + 2.5, h + 4.2)
    return _door(op, holes, [(pan, -0.1)], [((back - op.offset(-0.35, MIT, 4.0)) - rect(-w / 2, -1, w / 2, 1), 0.0, CAS), (jam, 0.79, 1.3), (lin, 0.79, 1.4), (shelf, 0.0, 2.0)], back + shelf)


def layers(s):
    """What a window or door looks like, for a picture: [(shape, gray)]."""
    m = s["insert"]
    out = [(m.project(), (150, 145, 135))] if hasattr(m, "project") else []
    for w, g in ((-2.0, (35, 38, 44)), (-0.9, (150, 90, 60)), (-0.2, (175, 110, 75)), (0.4, (205, 200, 188)), (1.1, (228, 224, 212)), (1.5, (242, 239, 228)), (1.9, (255, 253, 245))):
        out.append((m.slice(w), g))
    return out[1:]


# ------------------------------------------------------------------ the bow: a curved front to every floor, drawn flat and bent
def bow_front(k, A, H=34.0, at=(), w=10.6):
    """``A``: half its length; ``at``: where the lights stand. The outside is w = 0; siding on the apron, cream over it.
    (solid, the niches' outline)"""
    zs, h = 12.0, 17.4
    if k == 1:
        op = lambda x: rect(x - w / 2, zs, x + w / 2, zs + h)
    elif k == 2:
        op = lambda x: _seg(x - w / 2, x + w / 2, h, 2.2).translate((0, zs))
    else:
        op = lambda x: poly([(x - w / 2, zs), (x + w / 2, zs), (x + w / 2, zs + h - 2.0), (x + w / 2 - 2.0, zs + h), (x - w / 2 + 2.0, zs + h), (x - w / 2, zs + h - 2.0)])
    ops = cs_union([op(x) for x in at])
    full = rect(-A, 0, A, H)
    m = ext(full, -2.5, 0.0) - ext(ops, -9, 9) - ext(rect(-A + 2.4, 9.4, A - 2.4, H + 1), -9, -1.3)
    bars = cs_union([rect(x - w / 2 - 0.2, zs + h * 0.5 - 0.5, x + w / 2 + 0.2, zs + h * 0.5 + 0.5) for x in at])
    m = m + ext(bars, -1.3, -0.2) + ext(cs_union([(rect(x - 0.4, zs + h * 0.5 if k != 2 else zs, x + 0.4, zs + h if k != 2 else zs + h * 0.5)) for x in at]) ^ ops.offset(0.3), -1.3, -0.3)
    top = zs + h
    ring = (ops.offset(1.3, MIT, 4.0) - ops) ^ rect(-A, zs, A, H)
    mids = [(a + b) / 2 for a, b in zip(at[:-1], at[1:])]
    rel, lo = [(ring, 0.6)], []
    for x in mids + [-A + 1.8, A - 1.8]:
        e = 1.0
        rel.append((rect(x - 1.75, 10.4, x + 1.75, top + 0.2), 0.6))
        if k == 1:
            rel.append((cs_union([line([(x - 1.6, y), (x + 1.6, y + 2.0)], 0.9) for y in np.arange(zs + 0.4, top - 2.4, 2.4)]), 1.2))
        elif k == 2:
            rel.append((cs_union([circle((x, y), 1.0, 18) for y in np.arange(zs + 1.4, top - 0.8, 2.15)]), 1.3))
        else:
            rel.append((cs_union([poly([(x - 1.35, y), (x + 1.35, y), (x, y + 1.7)]) for y in np.arange(zs + 0.5, top - 1.8, 2.3)]), 1.2))
        rel.append((rect(x - 1.75, top - 0.6, x + 1.75, top + 0.6), 1.3))
    if k == 1:
        rel.append((plait(2 * A - 1.0, 2.8, 8.2, 0.9, 0.42).translate((-A + 0.5, H - 3.4)), 0.9))
    elif k == 2:
        rel.append((gourds(2 * A - 1.0, 4.0, 9.0).translate((-A + 0.5, H - 4.2)), 0.9))
    else:
        rel.append((arrows(2 * A - 1.0, 2.8, 4.4, 0.95).translate((-A + 0.5, H - 3.4)), 0.9))
    m = m + union([soft((c ^ full) - ops, 0.0, d) for c, d in rel])
    sill = rect(-A, 10.4, A, 11.9)
    m = m + ext(sill, -0.1, 1.4) + ext(rect(-A, 10.0, A, 10.41), -0.1, 1.0) + ext(rect(-A, 9.6, A, 10.01), -0.1, 0.5)
    m = m + ext(rect(-A, 0, A, 0.8), -0.1, 0.8)
    m = m + union([ext(rect(-A, a, A, b), -0.1, d) for a, b, d in SKIN[k](0.8, 9.7)])
    return m


def _lap(a, b, courses):
    """Lined boards as strips (from, to, how far out), in turn from the bottom."""
    out, z, i = [], a, 0
    while z < b - 0.05:
        for f, t, d in courses[i % len(courses)]:
            if z + f < b - 1e-6:
                out.append((round(z + f, 3), round(min(z + t, b), 3), d))
        z += courses[i % len(courses)][-1][1]
        i += 1
    return out


# the three sidings: two narrow clapboards and a wide one; beaded boards; narrow shiplap
_CLAP = lambda p: [(p * i / n, p * (i + 1) / n, d) for n, ds in ((round(p / 0.4), np.linspace(0.55, 0.12, round(p / 0.4))),) for i, d in enumerate(ds)]
SKIN = {1: lambda a, b: _lap(a, b, [_CLAP(1.2), _CLAP(1.2), _CLAP(2.4)]),
        2: lambda a, b: _lap(a, b, [[(0.0, 0.2, 0.35), (0.2, 0.6, 0.6), (0.6, 0.8, 0.35), (0.8, 1.0, 0.0), (1.0, 2.4, 0.4)]]),
        3: lambda a, b: _lap(a, b, [[(0.0, 1.2, 0.45), (1.2, 1.4, 0.0)]])}


CW, CH = 11.4, 8.2                                             # a carved panel on the bow


def panel_cs():
    """Its outline: a tablet with hollowed corners."""
    r = 1.3
    return rect(-CW / 2, 0, CW / 2, CH) - cs_union([circle((s * CW / 2, y), r, 24) for s in (-1, 1) for y in (0, CH)])


def carving(name):
    """One flat piece: the ground to 1.2 mm, the rim and the picture 0.8 mm over it."""
    f = {"harp": lambda: harp(5.6).translate((0.5, 1.3)), "shamrock": lambda: shamrock((-0.3, 4.6), 2.75, 1.0), "horse": lambda: horse(6.6).translate((0.2, 1.25)),
         "horse2": lambda: mir(horse(6.6)).translate((-0.2, 1.25)), "gourd": lambda: bellflower((0, 1.1), 90, 6.2, 5.6), "ship": lambda: ship(7.6).translate((0, 1.1)),
         "maple": lambda: maple((0, 4.2), 5.8), "shoes": lambda: cs_union([snowshoe(5.9, 3.0).translate((s * 1.9, 1.15)) for s in (-1, 1)])}[name]()
    p = panel_cs().offset(-0.15, MIT, 4.0)
    rim = p - p.offset(-0.8, RND, 2.0, 24)
    return ext(p, 0, 1.2) + ext((f ^ p) + rim, 1.19, 2.0)


# ------------------------------------------------------------------ porches
_POST = {1: [(1.4, 2.4), (2.0, 1.75), (2.6, 2.1), (3.2, 1.75), (9.0, 1.75), (9.7, 2.35), (10.7, 2.35), (11.5, 1.6), (12.4, 1.9), (15.0, 2.4), (18.0, 1.85), (22.0, 1.55), (-6.2, 1.5), (-5.6, 2.1), (-5.0, 2.1), (-4.4, 1.55), (-2.6, 1.8), (-1.0, 2.6), (0.0, 2.6)],
         2: [(1.4, 2.4), (2.0, 1.8), (9.2, 1.8), (9.9, 2.3), (10.6, 2.3), (11.3, 1.6), (12.4, 1.5), (18.6, 2.35), (19.4, 2.35), (20.2, 1.55), (21.4, 1.5), (-5.4, 2.3), (-4.6, 2.3), (-3.8, 1.55), (-2.4, 1.7), (-1.2, 2.6), (0.0, 2.6)],
         3: [(1.4, 2.4), (2.0, 1.75), (9.4, 1.75), (10.0, 2.2), (10.6, 1.75), (11.2, 1.75), (11.8, 2.2), (12.4, 1.75), (13.0, 1.75), (13.6, 2.2), (14.2, 1.7), (-9.0, 1.45), (-8.2, 1.5), (-7.2, 2.2), (-6.4, 2.2), (-5.4, 1.5), (-2.4, 1.65), (-1.2, 2.6), (0.0, 2.6)]}


def post(k, H, block=None):
    """A turned post standing at 0, its foot on 0 and its cap at ``H``; a peg under it. It prints cap down, every swelling within 45 degrees."""
    pr = [(H + v if v <= 0 else v, r) for v, r in _POST[k]]
    m = revolve([(0, 1.0)] + [(r, v) for v, r in pr] + [(0, H)], 28) + box((-2.4, -2.4, 0.0), (2.4, 2.4, 1.41)) + box((-0.95, -0.95, -1.4), (0.95, 0.95, 0.5))
    if block:                                                    # a flat place on it, for a wash line
        m = m + box((-1.7, -1.9, block - 1.5), (1.7, 1.9, block + 1.5))
    return m


def rail_cs(k, L):
    """A railing ``L`` long between two posts, floor at 0: (rails, sawn boards)."""
    a, b, t = 0.8, 1.8, 9.2
    rails = rect(0, a, L, b) + rect(0, t, L, t + 1.2)
    sh = rect(0, a, L, t + 1.0)
    if k == 1:
        cut = rep(lambda q: shamrock((0, 6.75), 2.25, 0.0) + CS.hull_points([(-0.55, 4.9), (0.55, 4.9), (0.95, 2.6), (-0.95, 2.6)]) + both(rect(q / 2 - 0.45, 2.6, q / 2 + 0.01, 8.4)), L, 20, 6.2)
    elif k == 2:
        # gourds and drops: every opening comes to its foot in one curve, so nothing starts in the air when it prints upside down
        cut = rep(lambda q: circle((0, 4.15), 1.55, 24) + circle((0, 6.75), 1.05, 20) + rect(-0.6, 4.2, 0.6, 6.8) + poly([(-0.45, 7.4), (0.45, 7.4), (1.0, 8.5), (0.2, 8.6)]) + both(CS.batch_hull([circle((q / 2, 6.6), 0.72, 16), circle((q / 2, 3.4), 0.42, 12)])), L, 20, 5.8)
    else:
        def web(q):
            o = oval(q / 2 + 0.42, 3.75, (0, 5.5), 40)
            i = o.offset(-0.85, RND, 2.0, 24)
            return rect(-q / 2, b, q / 2, t) - ((o - i) + ((rect(-q, 5.1, q, 5.9) + rect(-0.4, 0, 0.4, 20)) ^ i))
        cut = rep(web, L, 20, 6.4)
    return rails, open_(sh - cut, 0.36) + rails


def frieze_cs(k, L, h=5.4):
    """Sawn boards hung under the beam between two posts: the top is at 0, everything below; a bracket at each end."""
    if k == 1:
        q = 4.4
        c = rect(0, -2.4, L, 0) + rep(lambda q_: CS.hull_points([(-q_ / 2, 3), (q_ / 2, 3), (q_ / 2 - 0.5, 2.0), (0, 0.4), (0.5 - q_ / 2, 2.0)]), L, 3, q).translate((0, -4.6)) - rep(lambda q_: circle((0, 3.0), 0.75, 16), L, 6, q).translate((0, -5.0))
        br = CS.hull_points([(0, 0), (7.4, 0), (7.4, -1.8), (5.0, -2.2)]) + curve([(0, 0), (6.8, -0.4), (5.4, -3.6), (3.0, -4.8), (2.0, -8.2), (0, -9.2)], 6) - shamrock((2.9, -3.0), 1.9, 0.0)
    elif k == 2:
        x = np.linspace(0, L, 41)
        sag = -1.6 - 3.0 * np.abs(2 * x / L - 1) ** 2.2
        c = poly(np.vstack([[(0, 0)], np.c_[x, sag], [(L, 0)]])) + circle((L / 2, -2.5), 1.35, 20) + CS.hull_points([(L / 2 - 0.5, -3.0), (L / 2 + 0.5, -3.0), (L / 2 + 0.9, -5.0), (L / 2 - 0.9, -5.0)])
        br = poly([(0, 0), (7.2, 0), (7.0, -1.8), (4.8, -2.8), (3.2, -5.0), (1.9, -7.8), (0, -8.6)]) + circle((5.7, -1.9), 1.25, 20) + circle((3.8, -3.9), 1.35, 20) + circle((2.1, -6.8), 1.25, 20) - oval(0.85, 1.35, (2.0, -3.0), 20, 28)
    else:
        c = rect(0, -2.2, L, 0) + rep(lambda q_: poly([(-q_ / 2, 3), (q_ / 2, 3), (0, 0.2)]), L, 3, 3.9).translate((0, -5.1)) - rep(lambda q_: poly([(-1.0, 1.0), (0, 2.0), (1.0, 1.0), (0, 0)]), L, 6, 3.9).translate((0, -2.9))
        br = poly([(0, 0), (7.0, 0), (7.0, -2.0), (5.4, -3.2), (4.4, -3.0), (4.6, -4.4), (3.2, -5.8), (2.2, -5.6), (2.4, -7.0), (0, -9.4)]) - poly([(1.2, -3.2), (2.6, -1.7), (4.0, -3.2 + 0.4), (2.6, -4.4)])
    c = (c + br + mir(br).translate((L, 0))).offset(0.3, RND, 2.0, 12).offset(-0.8, RND, 2.0, 12).offset(0.5, RND, 2.0, 16)      # no tip under 1 mm
    return c + rect(0, -2.0, L, 0)


# ------------------------------------------------------------------ on the roof
def lobed_cap(prof, n=14, amp=0.05, seg=None, step=0.4):
    """A cap like a quince: ``prof`` [(r, z)] turned, swelling between ``n`` creases by ``amp`` of the radius; closed below and above."""
    seg = seg or n * 10
    P = np.array(prof, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    th = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    f = np.abs(np.sin(n * th / 2)) ** 0.7
    V, F = [], []
    for r, z in P:
        a = amp * np.clip((r - 2.6) / 6.0, 0, 1)
        q = r * (1 - a + a * f)
        V.append(np.c_[q * np.cos(th), q * np.sin(th), np.full(seg, z)])
    V = np.vstack(V + [np.array([[0, 0, P[0, 1]], [0, 0, P[-1, 1]]])])
    K, c0, c1 = len(P), len(P) * seg, len(P) * seg + 1
    for i in range(seg):
        j = (i + 1) % seg
        F.append((c0, j, i))
        F.append((c1, (K - 1) * seg + i, (K - 1) * seg + j))
        for k in range(K - 1):
            a, b, c, e = k * seg + i, k * seg + j, (k + 1) * seg + j, (k + 1) * seg + i
            F += [(a, b, c), (a, c, e)]
    m = M(Mesh(V.astype(np.float32), np.array(F, np.uint32)))
    return m if m.volume() > 0 else M(Mesh(V.astype(np.float32), np.array(F, np.uint32)[:, ::-1].copy()))


def cap_profile(R, H):
    """A bell: a wide flared skirt, a waist, a shoulder like a quince, drawn in to the finial's stalk. Laps every 2 mm."""
    q = _spline(np.array([(R, 0.0), (R * 0.78, H * 0.09), (R * 0.655, H * 0.22), (R * 0.66, H * 0.36), (R * 0.64, H * 0.52), (R * 0.50, H * 0.72), (R * 0.27, H * 0.89), (3.4, H)]), 14)
    z = np.arange(0.4, H - 1.0, 0.4)
    r = np.interp(z, q[:, 1], q[:, 0])
    saw = 0.42 * (1 - (z % 2.4) / 2.4)
    out = [(R, 0.0)] + [(float(a + s), float(b)) for a, b, s in zip(r, z, saw)] + [(3.8, H - 0.4)]
    return out


def finial(z, s=1.0):
    """What stands on the cap: [(r, z)], stout enough to hold."""
    return [(r * s, z + h * s) for r, h in ((3.3, 0.0), (3.7, 0.8), (3.7, 1.7), (2.8, 2.8), (2.2, 4.2), (2.9, 5.6), (3.3, 7.0), (2.9, 8.4), (1.7, 9.8), (1.5, 11.0), (1.9, 11.8), (1.4, 12.8), (0.9, 16.0))]


def chimney(kind, h):
    """Brick, its foot at 0: 1, a corbelled neck and two tall pots; 2, a slab on arches over the flue."""
    w, d = (11.0, 8.4) if kind == 1 else (8.8, 8.8)
    out = [box((-w / 2, -d / 2, 0), (w / 2, d / 2, h - 5.0))]
    n = 5 if kind == 1 else 4
    for k in range(n):
        e = 0.3 * (k + 1)
        out.append(box((-w / 2 - e, -d / 2 - e, h - 5.4 + 0.4 * k), (w / 2 + e, d / 2 + e, h - 5.0 + 0.4 * (k + 1))))
    z = h - 5.0 + 0.4 * n
    e = 0.3 * n
    if kind == 1:
        out.append(box((-w / 2 - e, -d / 2 - e, z - 0.1), (w / 2 + e, d / 2 + e, z + 1.4)))
        out.append(box((-w / 2 - 0.3, -d / 2 - 0.3, z + 1.3), (w / 2 + 0.3, d / 2 + 0.3, z + 2.6)))
        z += 2.6
        pot = revolve([(0, 0), (2.3, 0), (2.3, 0.8), (1.8, 1.4), (1.75, 5.0), (2.15, 5.5), (2.15, 6.4), (1.1, 6.4), (1.1, 4.4), (0, 4.4)], 24)
        out += [pot.translate([s * 2.75, 0, z - 0.02]) for s in (-1, 1)]
    else:
        out.append(box((-w / 2 - e, -d / 2 - e, z - 0.1), (w / 2 + e, d / 2 + e, z + 1.2)))
        z += 1.2
        c = box((-w / 2, -d / 2, z - 0.1), (w / 2, d / 2, z + 5.4))
        ar = both(rect(0.9, 0, 3.2, 2.2) + circle((2.05, 2.2), 1.15, 20))
        for r in (0, 90):
            c = c - ext(ar, -20, 20).rotate([90, 0, 0]).translate([0, 0, z]).rotate([0, 0, r])
        out += [c, box((-w / 2 - 0.9, -d / 2 - 0.9, z + 5.0), (w / 2 + 0.9, d / 2 + 0.9, z + 6.6)), M.cylinder(1.8, w * 0.62, 1.2, 4).rotate([0, 0, 45]).translate([0, 0, z + 6.55])]
    m = union(out)
    cut = []
    for j, y in enumerate(np.arange(0.9, h - 5.4, 1.2)):          # brick joints
        ring = rect(-w, -d, w, d) - rect(-w / 2 + 0.25, -d / 2 + 0.25, w / 2 - 0.25, d / 2 - 0.25)
        cut.append(slab(ring, y - 0.2, y))
        g = cs_union([rect(x - 0.25, -d, x + 0.25, d) for x in np.arange(-w / 2 + (1.6 if j % 2 else 2.9), w / 2 - 0.8, 2.6)] + [rect(-w, x - 0.25, w, x + 0.25) for x in np.arange(-d / 2 + (2.9 if j % 2 else 1.6), d / 2 - 0.8, 2.6)])
        cut.append(slab(g ^ ring, y, y + 1.0))
    return m - union(cut)


def bird(s=1.0, turn=0.0):
    """A pigeon sitting: a fat body, a round head, a wedge of tail; its foot sunk 0.6."""
    b = M.sphere(1.0, 20).scale([2.0 * s, 1.15 * s, 1.15 * s]).translate([0, 0, 0.75 * s]) + M.sphere(0.82 * s, 16).translate([1.35 * s, 0, 2.0 * s]) + M.hull_points(np.array([(-1.0, -0.8, 0.7), (-1.0, 0.8, 0.7), (-3.1, -0.7, 0.9), (-3.1, 0.7, 0.9), (-1.0, -0.6, 1.6), (-1.0, 0.6, 1.6), (-3.0, -0.5, 1.5), (-3.0, 0.5, 1.5)]) * s)
    return b.rotate([0, 0, turn])


def loft(L=26.0, D=14.0, H=13.0):
    """The pigeon loft: matched boards, two rows of arched holes over landing boards; (body, roof with two birds on it)."""
    m = box((0, 0, 0), (L, D, H))
    A = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])
    holes = cs_union([rect(x - 1.25, y, x + 1.25, y + 1.6) + circle((x, y + 1.6), 1.25, 20) for y in (3.4, 8.2) for x in np.arange(3.4, L - 1, 3.85)])
    m = m - ext(holes, -2.2, 9).transform(A)
    for y in (3.4, 8.2):
        m = m + union([ext(rect(0.6, y - 0.2 - 0.4 * k, L - 0.6, y - 0.4 * k), -0.1, 2.0 - 0.4 * k).transform(A) for k in range(5)])
    g = cs_union([rect(x - 0.25, -9, x + 0.25, 40) for x in np.arange(2.0, L, 2.0)])
    m = m - slab(g - rect(-9, 0.35, 99, D - 0.35), 0, H + 9) - slab(cs_union([rect(-9, y - 0.25, 99, y + 0.25) for y in np.arange(2.0, D, 2.0)]) - rect(0.35, -9, L - 0.35, 99), 0, H + 9)
    m = m + ext(holes.offset(0.55, RND, 2.0, 16) - holes, -0.1, 0.5).transform(A)
    x0, x1, e = -1.4, L + 1.4, 1.5
    wedge = lambda a, b, up: M.hull_points([(x, y, z) for x in (a, b) for y, z in ((-e, H), (-e, H + 1.0 + up), (D / 2, H + 6.0 + up), (D + e, H), (D + e, H + 1.0 + up))])
    r = wedge(x0, x1, 0.0) + union([wedge(x - 0.35, x + 0.35, 0.85) for x in np.arange(x0 + 0.35, x1, 3.6)])
    birds = bird(1.05, 90).translate([L * 0.3, D / 2, H + 5.9]) + bird(1.05, -60).translate([L * 0.42, D / 2, H + 5.9]) + bird(1.05, 20).translate([L * 0.78, D / 2, H + 5.9])
    return m, r + birds


# ------------------------------------------------------------------ what people keep on a porch and in a yard
def rocker(w=6.6):
    """A rocking chair, solid from seat to floor between its rockers; printed on its side. Facing -y, standing on 0."""
    P = lambda *p: poly(p)
    side = P((-3.9, 0.9), (-2.6, 0.15), (0, 0.0), (2.8, 0.2), (4.4, 1.2), (3.6, 1.35), (2.6, 1.2), (2.5, 3.6), (3.8, 9.6), (2.9, 9.9), (1.7, 4.8), (-2.3, 4.6), (-2.2, 3.7), (-2.1, 1.1), (-3.6, 1.6))
    arm = P((-2.6, 6.0), (2.6, 6.2), (2.6, 7.0), (-2.6, 6.9)) + P((-2.2, 4.0), (-1.3, 4.0), (-1.3, 6.6), (-2.2, 6.6))
    leg = CS.hull_points([(-1.2, 1.0), (1.6, 1.0), (1.5, 2.7), (-1.1, 2.7)])
    m = ext(side - leg, 0, w) + ext(arm, 0, 1.0) + ext(arm, w - 1.0, w)
    return m.transform(np.array([[0, 0, 1.0, -w / 2], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))


def flowerbox(L=15.0, seed=1):
    """A box with its back to a railing (y = 0 the back, facing -y): brown to 3.2, flowers over it."""
    m = box((-L / 2, -4.0, 0), (L / 2, 0, 3.2)) + box((-L / 2 - 0.4, -4.4, 2.2), (L / 2 + 0.4, 0, 3.2))
    rng = np.random.default_rng(seed)
    out = []
    for x in np.linspace(-L / 2 + 1.6, L / 2 - 1.6, 7):
        r = 1.5 + 0.35 * rng.random()
        out.append((M.sphere(r, 14) + M.sphere(0.75 * r, 12).translate([0.9 * (rng.random() - 0.5), -0.9, 0.9]) + M.sphere(0.7 * r, 12).translate([0.6, 0.6, 1.1])).translate([x, -2.0 + 0.5 * (rng.random() - 0.5), 3.6 + 0.5 * rng.random()]))
    return m + (union(out) ^ box((-L, -4.6, 3.1), (L, -0.0, 20)))


def rug(w=9.0, a=5.4, b=7.0):
    """A rug thrown over a rail 2.2 thick, its fringe cut; printed on its edge. The rail lies along x at its top z = 0."""
    out = poly([(-2.6, -a), (-1.2, -a), (-1.2, 0.05), (1.2, 0.05), (1.2, -b), (2.6, -b), (2.6, 0.6), (1.8, 1.5), (-1.8, 1.5), (-2.6, 0.6)])
    m = ext(out, 0, w)
    m = m.transform(np.array([[0, 0, 1.0, -w / 2], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    dia = lambda v, q: poly([(-q, v), (0, v - q), (q, v), (0, v + q)])
    for e, l in ((-1, a), (1, b)):                               # hooked diamonds between borders, a fringe
        lo = -l + 1.7
        mid = (lo + 0.2) / 2 - 0.2
        fig = cs_union([rect(-w, lo - 0.25, w, lo + 0.25), rect(-w, -0.1, w, 0.4), dia(mid, 1.9) - dia(mid, 1.2)] + [rect(x - 0.25, -l - 1, x + 0.25, lo - 0.7) for x in np.arange(-w / 2 + 1.05, w / 2 - 0.4, 1.15)]
                       + [dia(mid, 1.9).translate((q * 3.1, 0)) - dia(mid, 1.2).translate((q * 3.1, 0)) for q in (-1, 1)])
        m = m - ext(fig, 2.15, 9).transform(np.array([[1.0, 0, 0, 0], [0, 0, e, 0], [0, 1.0, 0, 0]]))
    return m


def cat(s=1.0):
    """A cat asleep in a ring, on a mat."""
    t = np.linspace(math.radians(-40), math.radians(250), 12)
    b = union([M.sphere((1.45 if 2 < i < 9 else 1.15) * s, 14).scale([1, 1, 0.95]).translate([2.0 * s * math.cos(a), 1.7 * s * math.sin(a), 1.1 * s]) for i, a in enumerate(t)])
    hd = M.sphere(1.25 * s, 16).translate([1.9 * s, -1.2 * s, 1.6 * s])
    ears = union([M.cylinder(1.1 * s, 0.6 * s, 0.2, 6).translate([1.9 * s + e * 0.65 * s, -1.2 * s + e * 0.2, 2.35 * s]) for e in (-1, 1)])
    return (b + hd + ears + slab(oval(4.0 * s, 3.6 * s), 0, 0.9)) ^ box((-9, -9, 0), (9, 9, 9))


def wash(kind, L, drop=13.0):
    """A line of washing as long as the posts are apart, flat: (ground: the line and the linen, what the second colour picks out).
    v = 0 is the line; it is let into the posts at both ends, and everything hangs from it by its whole width."""
    c = 7.7                                                      # clear of the posts
    ln = rect(-L / 2, -0.8, L / 2, 0.8)
    shirt = lambda x: poly([(x + a, b) for a, b in ((-2.2, 0.5), (2.2, 0.5), (2.1, -5.2), (3.3, -6.2), (3.9, -10.8), (2.3, -11.2), (2.0, -8.7), (1.0, -9.2), (0.0, -8.5), (-1.0, -9.2), (-2.0, -8.7), (-2.3, -11.2), (-3.9, -10.8), (-3.3, -6.2), (-2.1, -5.2))])
    suit = lambda x: poly([(x + a, b) for a, b in ((-3.8, 0.5), (3.8, 0.5), (3.8, -1.7), (2.0, -2.4), (1.9, -6.4), (2.6, -12.4), (0.7, -12.4), (0.0, -8.0), (-0.7, -12.4), (-2.6, -12.4), (-1.9, -6.4), (-2.0, -2.4), (-3.8, -1.7))])
    sheet = lambda a, b, d: poly(np.vstack([[(a, 0.4), (b, 0.4)], np.c_[np.linspace(b, a, 17), -d + 0.45 * np.sin(np.linspace(0, 4 * math.pi, 17))]]))
    if kind == 1:
        base = sheet(-c, -0.6, drop - 1.5) + suit(3.9)
        hi = suit(3.9).offset(-0.05, MIT) - cs_union([circle((3.9, y), 0.42, 10) for y in (-1.8, -3.6, -5.4)])
    elif kind == 2:
        base = shirt(-3.8) + shirt(3.8)
        st = shirt(-3.8).offset(-0.02, MIT) ^ cs_union([rect(-3.8 + e - 0.42, -20, -3.8 + e + 0.42, 1) for e in (-3.0, -1.5, 0.0, 1.5, 3.0)])
        hi = st + (shirt(3.8).offset(-0.05, MIT) - rect(3.5, -20, 4.1, -1.2))
    else:
        sk = lambda x, l: poly([(x - 1.1, 0.4), (x + 1.1, 0.4), (x + 1.1, -l), (x + 2.4, -l - 1.2), (x + 1.8, -l - 2.4), (x - 1.1, -l - 1.3)])
        xs = [(-c + 1.2 + 3.1 * i, 4.4 + 0.9 * (i % 2)) for i in range(3)]
        base = sheet(1.9, c, drop - 2.6) + cs_union([sk(x, l) for x, l in xs])
        hi = cs_union([sk(x, l).offset(-0.05, MIT) ^ rect(-99, -99, 99, -2.6) for x, l in xs]) + (rect(1.9, -7.8, c, -6.4) + rect(1.9, -9.6, c, -8.7))
    return ln + base, hi


def tepee(h=17.0, r=4.6, seed=0):
    """Bean poles tied at the top, the beans grown up them: solid."""
    rng = np.random.default_rng(seed)
    core = M.cylinder(h - 2.6, r, 1.1, 20)
    poles = union([M.batch_hull([M.sphere(0.65, 10).translate([(r + 0.2) * math.cos(a), (r + 0.2) * math.sin(a), 0.2]), M.sphere(0.6, 10).translate([-0.9 * math.cos(a), -0.9 * math.sin(a), h])]) for a in np.radians([20, 110, 200, 290])])
    lv = []
    for i in range(46):
        z = 0.8 + (h - 5.0) * (i / 46)
        rr = r + (1.1 - r) * z / (h - 2.6)
        a = 2.4 * i
        q = 1.15 + 0.4 * rng.random()
        lv.append(M.sphere(q, 9).scale([1, 1, 0.8]).translate([rr * math.cos(a), rr * math.sin(a), z]))
    return (core + poles + union(lv)) ^ box((-20, -20, 0), (20, 20, 40))


def cabbage(r=1.9):
    m = M.sphere(r, 14).scale([1, 1, 0.8]).translate([0, 0, 0.7])
    for a in np.radians(np.arange(0, 360, 72)):
        m = m + M.sphere(0.72 * r, 10).scale([1, 1, 0.6]).translate([0.8 * r * math.cos(a), 0.8 * r * math.sin(a), 0.55])
    return m


def bush(pts, seed=1, r=2.6):
    """A snowball bush: heaped leaves; [(x, y, height)]. Returns the solid, foot at 0."""
    rng = np.random.default_rng(seed)
    out = []
    for x, y, h in pts:
        out.append(M.batch_hull([M.cylinder(0.5, r * 0.95, r * 0.95, 14).translate([x, y, 0]), M.sphere(r * 0.8, 12).translate([x, y, h - r * 0.7])]))
        for i in range(22):
            z = 0.9 + (h - 1.4) * (i / 21) ** 0.9
            a = 2.4 * i + x
            q = r * (0.78 if z < h * 0.62 else 0.78 * math.sqrt(max(0.0, 1 - ((z - h * 0.62) / (h * 0.42)) ** 2)))
            out.append(M.sphere(1.15 + 0.4 * rng.random(), 9).translate([x + q * math.cos(a), y + q * math.sin(a), z]))
    return union(out) ^ box((-99, -99, 0), (999, 999, 99))


def ashcan(r=2.6, h=6.4):
    """A ribbed ash can with its lid on."""
    b = M.cylinder(h, r * 0.92, r, 28) - union([M.cylinder(h * 0.5, 0.32, 0.32, 8).translate([(r + 0.02) * math.cos(a), (r + 0.02) * math.sin(a), h * 0.22]) for a in np.linspace(0, 2 * math.pi, 13)[:-1]])
    return b + revolve([(0, h - 0.6), (r + 0.1, h - 0.6), (r + 0.45, h - 0.2), (r + 0.45, h + 0.4), (r * 0.6, h + 1.2), (0, h + 1.3)], 28) + box((-1.0, -0.45, h + 1.0), (1.0, 0.45, h + 2.0))


def icebox(w=7.6, d=5.0, h=10.6):
    """An oak ice box: two doors, strap hinges, a tray in the top; back on y = 0, facing -y."""
    m = box((-w / 2, -d, 0), (w / 2, 0, h)) + box((-w / 2 - 0.4, -d - 0.4, h - 0.9), (w / 2 + 0.4, 0, h)) + box((-w / 2 - 0.3, -d - 0.3, 0), (w / 2 + 0.3, 0, 0.9))
    A = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -d], [0, 1.0, 0, 0]])
    f = both(rect(0.35, 1.5, w / 2 - 0.4, 5.4)) + rect(-w / 2 + 0.4, 6.0, w / 2 - 0.4, 9.2)
    h_ = both(rect(w / 2 - 1.9, 4.2, w / 2 - 0.2, 4.8) + rect(w / 2 - 1.9, 2.1, w / 2 - 0.2, 2.7)) + rect(w / 2 - 2.2, 8.0, w / 2 - 0.2, 8.6) + rect(w / 2 - 2.2, 6.6, w / 2 - 0.2, 7.2) + rect(-w / 2 + 0.7, 7.1, -w / 2 + 1.7, 8.1)
    return m + soft(f, 0, 0.4).transform(A) + soft(h_, 0.35, 0.8).transform(A)


def paving(cs, a=2.6, b=5.4, g=0.5):
    """Brick joints in a walk: basket weave, pairs of bricks turning about."""
    x0, y0, x1, y1 = cs.bounds()
    out = []
    p = b
    for i in range(int((x1 - x0) / p) + 2):
        for j in range(int((y1 - y0) / p) + 2):
            x, y = x0 + i * p, y0 + j * p
            out += [rect(x - g / 2, y, x + g / 2, y + p), rect(x, y - g / 2, x + p, y + g / 2)]
            out.append(rect(x + p / 2 - g / 2, y, x + p / 2 + g / 2, y + p) if (i + j) % 2 else rect(x, y + p / 2 - g / 2, x + p, y + p / 2 + g / 2))
    return cs_union(out) ^ cs.offset(-0.7, MIT, 4.0)


def woodpile(L=16.0, H=8.4, r=1.45):
    """Split logs stacked between two stakes, end on: (u, v)."""
    logs, cuts = [], []
    rows = int((H - r) / (1.72 * r)) + 1
    rng = np.random.default_rng(3)
    for j in range(rows):
        for u in np.arange(1.9 + r + (r if j % 2 else 0), L - 1.6 - r * 0.8, 2 * r - 0.12):
            q = r * (0.97 + 0.08 * rng.random())
            logs.append(circle((u, r * 0.9 + j * 1.72 * r), q, 14))
            cuts.append(circle(logs[-1].bounds()[:2] + np.array([q, q]), 0.62 * q, 14) - circle(logs[-1].bounds()[:2] + np.array([q, q]), 0.62 * q - 0.45, 14))
    body = cs_union(logs + [rect(0.6, 0, 2.2, H + 0.8), rect(L - 2.2, 0, L - 0.6, H + 0.8), rect(1.0, 0, L - 1.0, 1.2)]) ^ rect(0, 0, L, H + 2)
    return open_(body.offset(0.12).offset(-0.12), 0.3), cs_union(cuts)


def washtub():
    """A bench with a basket of wet things on it, and the tub of suds with its washboard that stands in a ring on the bench."""
    m = box((-8.0, -3.8, 0), (8.0, 3.8, 3.0)) - box((-5.6, -9, 0.6), (5.6, -2.8, 2.0)) - box((-5.6, 2.8, 0.6), (5.6, 9, 2.0)) - M.cylinder(3, 3.2, 3.2, 28).translate([-3.6, 0, 2.4])
    ring = lambda x, r0, r1, h: M.cylinder(h, r0, r1, 28).translate([x, 0, 2.95])
    t = M.cylinder(4.15, 3.05, 3.4, 28).translate([-3.6, 0, 2.4]) + M.cylinder(0.7, 3.7, 3.7, 28).translate([-3.6, 0, 5.85]) - M.cylinder(3, 2.5, 2.5, 24).translate([-3.6, 0, 5.4])
    suds = union([M.sphere(0.95, 10).translate([-3.6 + 1.4 * math.cos(a), 1.4 * math.sin(a), 5.5]) for a in np.arange(0, 6.2, 0.9)])
    board = M.hull_points([(x, y, z) for x, z in ((-4.6, 4.4), (-3.2, 4.4), (-2.9, 9.4), (-4.1, 9.4)) for y in (-1.7, 1.7)])
    b = ring(4.0, 2.3, 2.9, 2.4) + M.cylinder(0.6, 3.2, 3.2, 24).translate([4.0, 0, 5.1])
    cl = M.sphere(2.4, 16).scale([1, 1, 0.55]).translate([4.0, 0, 5.5]) + M.sphere(1.2, 12).translate([4.9, 0.8, 6.2]) + M.sphere(1.1, 12).translate([3.1, -0.7, 6.3])
    return m + b + cl, t + suds + board


def hopscotch(c=3.0, w=0.45):
    """The chalked squares: one, one, one, two, one, two, and the round home. (u along, v across the middle)"""
    q, out = 0.0, []
    for n in (1, 1, 1, 2, 1, 2):
        for v in ((-c / 2,) if n == 1 else (-c, 0.0)):
            out.append(rect(q, v, q + c, v + c))
        q += c
    out.append((oval(c, c, (q, 0), 32) ^ rect(q, -9, q + 9, 9)))
    return cs_union([(o.offset(w / 2) - o.offset(-w / 2)) for o in out])


def vine(x0, y0, x1, y1, seed=12, zs=(1.0, 2.0, 3.0)):
    """The leaves on an arbor, foot at 0: a mat with a ragged edge and a few holes, then leaves heaped on it in two more heights,
    each with its ribs cut; every upper leaf lies on the ones below."""
    rng = np.random.default_rng(seed)
    pick = lambda n, m, a, b: [maple((0, 0), a + b * rng.random(), False).rotate(360 * rng.random()).translate((rng.uniform(x0 + m, x1 - m), rng.uniform(y0 + m, y1 - m))) for _ in range(n)]
    rim = [maple((0, 0), 4.2 + 1.2 * rng.random(), False).rotate(360 * rng.random()).translate(p) for p in [(x, y + rng.uniform(-1, 1)) for x in (x0, x1) for y in np.arange(y0 + 1, y1, 3.4)] + [(x + rng.uniform(-1, 1), y) for y in (y0, y1) for x in np.arange(x0 + 2, x1, 3.6)]]
    mat = cs_union(rim + [rect(x0, y0, x1, y1)]).offset(0.4, RND, 2.0, 12).offset(-1.0, RND, 2.0, 12).offset(0.6, RND, 2.0, 12)
    holes = cs_union([oval(1.5 + rng.random(), 1.1, (rng.uniform(x0 + 3, x1 - 3), y), 14, 180 * rng.random()) for y in np.arange(y0 + 4, y1 - 2, 6.3)])
    mat = mat - holes
    m = slab(mat, 0, zs[0])
    low = mat
    for z, n, a in ((zs[1], 46, 4.6), (zs[2], 24, 4.2)):
        one = pick(n, 1.5, a, 1.4)
        lay = open_(cs_union(one), 0.3) ^ low.offset(0.5)
        m = m + slab(lay, z - (zs[1] - zs[0]) - 0.02, z)
        gaps = cs_union([l.offset(0.22) - l.offset(-0.22) for l in one[::2]])
        m = m - slab(gaps, z - 0.4, z + 5)
        low = lay
    return m


def birdbath():
    """A stone basin on a turned stem, two sparrows on its rim."""
    m = revolve([(0, 0), (4.0, 0), (4.0, 1.5), (3.0, 2.3), (2.4, 3.2), (2.1, 4.6), (2.4, 5.8), (3.2, 6.8), (4.2, 8.0), (4.2, 9.0), (3.4, 9.0), (3.0, 8.5), (0, 8.3)], 40)
    return m + union([bird(0.62, a + 180).translate([3.4 * math.cos(math.radians(a)), 3.4 * math.sin(math.radians(a)), 8.9]) for a in (40, 170)])
