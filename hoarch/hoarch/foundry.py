"""The Harkness Foundry's own pieces (building 117): hammer-dressed sandstone, cast iron and
molten metal. Nothing here is used on another building. Plain plan and insert helpers come from
``streamline``; every ornament below is drawn for this one.

Upright faces get their relief through ``rise``: each 0.2 mm of depth starts one layer higher than
the one behind it, so nothing on a wall hangs in the air.
"""
import math

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold as M, OpType

from hoarch import openings as O
from hoarch.core import box, circle, cs_union, facades_of, frame, poly, rect, slab, union
from hoarch.ornament import ext
from hoarch.streamline import _insert, off

RND, MIT = JoinType.Round, JoinType.Miter


def many(ms):
    ms = [m for m in ms if m is not None and not m.is_empty()]
    return M.batch_boolean(ms, OpType.Add) if ms else M()


def band(cs, a, b):
    """The band between two mitred offsets of an outline."""
    return off(cs, b) - off(cs, a)


def bar(p, q, w, n=8):
    """A straight bar with blunt round ends."""
    a, b = (circle(x, w / 2, n).to_polygons()[0] for x in (p, q))
    return CrossSection.hull_points(np.vstack([a, b]))


def line(pts, w, n=8):
    return cs_union([bar(p, q, w, n) for p, q in zip(pts, pts[1:])])


def curve(f, a, b, w, n=16):
    return line([f(t) for t in np.linspace(a, b, n)], w)


def ell(a, b, n=96, c=(0.0, 0.0)):
    return poly([(c[0] + a * math.cos(t), c[1] + b * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)])


def star(c, r, k=0.45, n=5, a0=math.pi / 2):
    return poly([(c[0] + (r if i % 2 == 0 else r * k) * math.cos(a0 + math.pi * i / n), c[1] + (r if i % 2 == 0 else r * k) * math.sin(a0 + math.pi * i / n))
                 for i in range(2 * n)])


def rise(cs, d, w0=0.0):
    """Relief ``d`` deep on an upright face, its undersides at 45 degrees."""
    out = []
    for k in range(int(round(d / 0.2))):
        c = cs ^ cs.translate((0.0, 0.2 * k)) if k else cs
        if c.is_empty():
            break
        out.append(ext(c, w0 - 0.05, w0 + 0.2 * (k + 1)))
    return many(out)


# ================================================================== the lettering: plate letters with nipped corners
_c = 0.24
_OCT = [(_c, 0), (1 - _c, 0), (1, _c * 0.62), (1, 1 - _c * 0.62), (1 - _c, 1), (_c, 1), (0, 1 - _c * 0.62), (0, _c * 0.62), (_c, 0)]
_k = _c * 0.62
GLYPHS = {
    "A": [[(0, 0), (0, 1 - _k), (_c, 1), (1 - _c, 1), (1, 1 - _k), (1, 0)], [(0, 0.4), (1, 0.4)]],
    "C": [[(1, 0.72), (1, 1 - _k), (1 - _c, 1), (_c, 1), (0, 1 - _k), (0, _k), (_c, 0), (1 - _c, 0), (1, _k), (1, 0.28)]],
    "D": [[(0, 0), (0, 1), (1 - _c, 1), (1, 1 - _k), (1, _k), (1 - _c, 0), (0, 0)]],
    "E": [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, 0.5), (0.78, 0.5)]],
    "F": [[(0, 0), (0, 1), (1, 1)], [(0, 0.5), (0.78, 0.5)]],
    "G": [[(1, 0.74), (1, 1 - _k), (1 - _c, 1), (_c, 1), (0, 1 - _k), (0, _k), (_c, 0), (1 - _c, 0), (1, _k), (1, 0.45), (0.58, 0.45)]],
    "H": [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, 0.5), (1, 0.5)]],
    "I": [[(0.5, 0), (0.5, 1)]],
    "K": [[(0, 0), (0, 1)], [(1, 1), (0.1, 0.46)], [(0.38, 0.62), (1, 0)]],
    "N": [[(0, 0), (0, 1), (1, 0), (1, 1)]],
    "O": [_OCT],
    "P": [[(0, 0), (0, 1), (1 - _c, 1), (1, 1 - _k), (1, 0.44 + _k), (1 - _c, 0.44), (0, 0.44)]],
    "R": [[(0, 0), (0, 1), (1 - _c, 1), (1, 1 - _k), (1, 0.46 + _k), (1 - _c, 0.46), (0, 0.46)], [(0.5, 0.46), (1, 0)]],
    "S": [[(1, 0.78), (1, 1 - _k), (1 - _c, 1), (_c, 1), (0, 1 - _k), (0, 0.5 + _k), (_c, 0.5), (1 - _c, 0.5), (1, 0.5 - _k), (1, _k), (1 - _c, 0), (_c, 0), (0, _k), (0, 0.22)]],
    "T": [[(0, 1), (1, 1)], [(0.5, 1), (0.5, 0)]],
    "U": [[(0, 1), (0, _k), (_c, 0), (1 - _c, 0), (1, _k), (1, 1)]],
    "Y": [[(0, 1), (0.5, 0.48), (1, 1)], [(0.5, 0.48), (0.5, 0)]],
    "1": [[(0.15, 0.78), (0.55, 1), (0.55, 0)]],
    "7": [[(0, 1), (1, 1), (0.42, 0)]],
    "8": [[(0.26, 0), (0.74, 0), (1, 0.16), (1, 0.36), (0.74, 0.52), (0.26, 0.52), (0, 0.36), (0, 0.16), (0.26, 0)],
          [(0.26, 0.52), (0.05, 0.66), (0.05, 0.86), (0.28, 1), (0.72, 1), (0.95, 0.86), (0.95, 0.66), (0.74, 0.52)]],
    "9": [[(1, 0.44), (_c, 0.44), (0, 0.44 + _k), (0, 1 - _k), (_c, 1), (1 - _c, 1), (1, 1 - _k), (1, _k), (1 - _c, 0), (_c, 0), (0, _k)]],
}


def glyph(ch, w, h, s):
    """One letter, foot at v = 0, centred on u = 0."""
    if ch in "I1":
        w = w * (0.35 if ch == "I" else 0.8)
    f = lambda p: (-w / 2 + s / 2 + p[0] * (w - s), s / 2 + p[1] * (h - s))
    return cs_union([line([f(p) for p in ln], s) for ln in GLYPHS[ch]]), w


def text(t, h, k=0.72, s=None, gap=0.8):
    """A line of letters centred on u = 0, standing on v = 0. ``k``: width over height."""
    s = s or max(0.8, h * 0.19)
    out, x = [], 0.0
    for ch in t:
        if ch == " ":
            x += h * 0.45
            continue
        g, w = glyph(ch, h * k, h, s)
        out.append(g.translate((x + w / 2, 0.0)))
        x += w + gap
    return cs_union(out).translate((-(x - gap) / 2, 0.0))


def text_on(t, h, path, k=0.72, s=None, gap=0.9):
    """Letters set round a curve, each upright to it: ``path`` = [(x, y)] from left to right; the
    letters' feet stand on it, their heads to its left."""
    s = s or max(0.8, h * 0.19)
    P = np.asarray(path, float)
    q = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    gl = [(None, h * 0.5) if ch == " " else glyph(ch, h * k, h, s) for ch in t]
    L = sum(w for _, w in gl) + gap * (len(t) - 1)
    x = (q[-1] - L) / 2
    out = []
    for g, w in gl:
        if g is not None:
            m = x + w / 2
            p = np.array([np.interp(m, q, P[:, 0]), np.interp(m, q, P[:, 1])])
            a, b = (np.array([np.interp(m + e, q, P[:, 0]), np.interp(m + e, q, P[:, 1])]) for e in (-0.4, 0.4))
            d = (b - a) / np.hypot(*(b - a))
            out.append(g.transform(np.array([[d[0], -d[1], p[0]], [d[1], d[0], p[1]]])))
        x += w + gap
    return cs_union(out)


# ================================================================== the walls
COURSES = (5.0, 2.4)                                 # a tall course of pitched stones, a low one of tooled binders


def stone(region, datum=0.0, seed=0, d=0.6, L=(7.0, 13.0)):
    """Hammer-dressed sandstone in the facade's frame: tall courses of stones pitched to a crooked
    ridge, each different, between low courses of long flat binders with tooled ends."""
    if region.is_empty():
        return M()
    rng = np.random.default_rng(117 + seed)
    u0, v0, u1, v1 = region.bounds()
    per = sum(COURSES)
    v, i = datum + math.floor((v0 - datum) / per) * per, 0
    out = []
    while v < v1 - 0.3:
        h = COURSES[i % 2]
        u = u0 - rng.uniform(0.0, L[0])
        while u < u1:
            w = rng.uniform(*L) * (1.0 if i % 2 == 0 else 1.5)
            a, b, c, e = u + 0.25, u + w - 0.25, v + 0.2, v + h - 0.2
            if b > u0 and a < u1 and e > v0:
                if i % 2 == 0:
                    pts = [(x, y, z) for x in (a, b) for y in (c, e) for z in (-0.05, 0.2)]
                    f = [rng.uniform(0.15, 0.42) for _ in range(4)]
                    g = [rng.uniform(0.25, 0.6) for _ in range(4)]
                    pts += [(a + (b - a) * f[0], c + (e - c) * g[0], d), (b - (b - a) * f[1], c + (e - c) * g[1], d),
                            (a + (b - a) * f[2] * 0.8, e - (e - c) * 0.22, d - 0.2), (b - (b - a) * f[3] * 0.8, e - (e - c) * 0.22, d - 0.2)]
                    out.append(M.hull_points(pts))
                else:
                    out.append(box([a, c, -0.05], [b, e, 0.2]))
                    out.append(box([a + 0.9, c + 0.2, 0.0], [b - 0.9, e, 0.4]))
            u += w
        v += h
        i += 1
    r = region.bounds()
    m = many(out)
    return m ^ ext(region, -1.0, 3.0) if len(r) else m


def buttress(w=5.2, H=33.0, d=4.4):
    """A buttress in two set-offs with weathered heads, a drafted margin down its face. Local u along
    the wall, v up, w out; its foot on v = 0."""
    prof = [(-0.05, 0), (d, 0), (d, H * 0.45), (d - 1.5, H * 0.45 + 2.6), (d - 1.5, H * 0.78), (-0.05, H)]
    m = M.hull_points([(x, z, y) for x in (-w / 2, w / 2) for y, z in prof[:3] + [(-0.05, H * 0.45 + 2.6), prof[3]]])
    m = m + M.hull_points([(x, z, y) for x in (-w / 2 + 0.4, w / 2 - 0.4) for y, z in [(-0.05, 0), (d - 1.5, 0), (d - 1.5, H * 0.78), (-0.05, H)]])
    for z in np.arange(5.0, H * 0.75, 5.0):
        m = m - box([-w, z - 0.2, d - 0.35 if z < H * 0.45 else d - 1.85], [w, z + 0.2, d + 1])
    return m


def anchor(r=4.6):
    """A star-shaped anchor plate with its nut: flat back. (silhouette, raised star, nut)"""
    a = star((0, 0), r)
    return a.offset(0.35, RND), star((0, 0), r * 0.82, 0.42), circle((0, 0), r * 0.26, 6)


# ================================================================== the bands: reliefs for one edge L long, h high: [(cs, d)]
def _row(L, pitch, margin=0.6):
    n = max(1, int(round((L - 2 * margin) / pitch)))
    return [margin + (L - 2 * margin) * (i + 0.5) / n for i in range(n)]


def rl_ladles(L, h):
    """Pouring ladles hung in a row, their lips all one way, a drop falling from every one."""
    out = [(rect(0.0, h - 0.6, L, h), 0.8)]
    b = poly([(-1.5, 0.9), (-1.1, 0.4), (1.1, 0.4), (1.5, 0.9), (1.9, 2.3), (2.9, 2.75), (2.9, 3.1), (-1.9, 3.1)])
    bail = curve(lambda t: (1.9 * math.cos(t), 2.9 + (h - 3.3) * math.sin(t)), 0.0, math.pi, 0.8, 10)
    drop = circle((2.75, 1.35), 0.55, 10) + poly([(2.3, 1.5), (3.2, 1.5), (2.75, 2.6)])
    for u in _row(L, 7.2):
        out += [(b.translate((u - 0.4, 0.0)), 1.2), (bail.translate((u - 0.4, 0.0)), 0.8), (drop.translate((u - 0.4, 0.0)), 0.8)]
    return out


def rl_stars(L, h):
    """An iron channel, its two flanges standing out, a star plate bolted on at every few feet and a
    bolt between."""
    out = [(rect(0.0, h - 0.6, L, h), 1.2), (rect(0.0, 0.0, L, 0.8), 1.0)]
    us = _row(L, 9.0)
    for u in us:
        out.append((star((u, h / 2 + 0.1), h * 0.46, 0.5), 1.0))
    for a, b in zip(us, us[1:]):
        out.append((circle(((a + b) / 2, h / 2), 0.6, 10), 0.8))
    return out


def rl_pigs(L, h):
    """The aisles' corbel course: the ends of pig-iron bars laid up like a stack, two rows out of step."""
    r = h / 4 - 0.05
    out = [(rect(0.0, h - 0.4, L, h), 1.0)]
    p = 2 * r + 0.55
    for k, v in enumerate((r, 3 * r + 0.1)):
        us = np.arange(r + 0.1 + (p / 2 if k else 0.0), L - r, p)
        out.append((cs_union([(circle((u, v), r, 14) ^ rect(-9, v - r, 9999, 99)) for u in us]), 1.0))
    return out


def rl_rivets(L, h):
    """A strap iron with two rows of rivet heads out of step."""
    out = []
    for v, ph in ((h * 0.27, 0.0), (h * 0.73, 0.9)):
        out.append((cs_union([circle((u, v), 0.5, 10) for u in np.arange(0.9 + ph, L - 0.6, 1.8)]), 0.6))
    return out


def rl_tongs(L, h):
    """Smith's tools: a hammer crossed with a pair of tongs in every panel, a wedge between panels."""
    out = [(rect(0.0, h - 0.4, L, h), 1.0), (rect(0.0, 0.0, L, 0.4), 0.6)]
    us = _row(L, 8.6)
    m = h / 2
    ham = bar((-2.4, m - 1.5), (1.7, m + 1.0), 0.8) + bar((1.2, m + 1.75), (2.3, m + 0.1), 1.25, 4)
    tong = bar((2.4, m - 1.5), (-1.1, m + 0.65), 0.8) + curve(lambda t: (-1.8 + 0.75 * math.cos(t), m + 1.0 + 0.75 * math.sin(t)), -0.4, 4.4, 0.6, 10)
    for u in us:
        out += [(ham.translate((u, 0)), 1.0), (tong.translate((u, 0)), 0.8)]
    for a, b in zip([us[0] - (us[1] - us[0] if len(us) > 1 else L)] + us, us + [us[-1] + (us[1] - us[0] if len(us) > 1 else L)]):
        c = (a + b) / 2
        if 0.7 < c < L - 0.7:
            out.append((poly([(c - 0.7, h), (c - 0.7, 1.4), (c, 0.6), (c + 0.7, 1.4), (c + 0.7, h)]), 1.0))
    return out


def rl_crucibles(L, h):
    """Crucibles standing mouth up in a row, a tongue of heat over each."""
    out = [(rect(0.0, 0.0, L, 0.6), 0.8)]
    cup = poly([(-0.9, 0.5), (0.9, 0.5), (1.55, 1.6), (1.6, h - 1.3), (1.9, h - 1.3), (1.9, h - 0.7), (-1.9, h - 0.7), (-1.9, h - 1.3), (-1.6, h - 1.3), (-1.55, 1.6)])
    for u in _row(L, 5.0):
        out += [(cup.translate((u, 0)), 1.2), (star((u, h * 0.42), 0.8, 0.5), 1.4)]
    return out


def flame(h, w):
    """One tongue of fire: broad at its foot, licking over to a point. Foot at the origin."""
    t = np.linspace(0, 1, 14)
    cx = 0.22 * w * np.sin(t * 5.2)
    hw = 0.5 * w * (1 - t) ** 0.75 * (0.75 + 0.45 * np.sin(math.pi * np.minimum(t * 1.5, 1.0)))
    return poly([(float(c - q), float(h * s)) for c, q, s in zip(cx, hw, t)] + [(float(c + q), float(h * s)) for c, q, s in zip(cx[::-1], hw[::-1], t[::-1])])


def rl_flames(L, h):
    """Tongues of fire, tall and short by turns, licking up under the cope."""
    out = []
    for i, u in enumerate(_row(L, 3.1, 0.3)):
        out.append((flame(h - 0.3 if i % 2 == 0 else h * 0.66, 3.0).translate((u, 0.0)), 1.2 if i % 2 == 0 else 0.8))
    return out


def rl_billets(L, h):
    """Square billets set cornerwise, stopped between plain blocks."""
    us = _row(L, 2.6, 0.4)
    return [(cs_union([poly([(u - h / 2 + 0.1, h / 2), (u, 0.1), (u + h / 2 - 0.1, h / 2), (u, h - 0.1)]) for u in us]), 0.8)]


def ring(plan, void, z, h, relief=None, base=0.2, cap=None, edges=None):
    """One ring (or bar) of a cornice, printed upright: the plan let out by ``base``, ``relief`` on every
    outer edge longer than 5 mm (or those ``edges`` says), or a moulding ``cap`` = [offset per layer]."""
    n = int(round(h / 0.2))
    if cap:
        cap = [float(np.interp(i, np.linspace(0, n - 1, len(cap)), cap)) for i in range(n)]
        return many([slab(off(plan, e) - void, z + 0.2 * k - (0.001 if k else 0), z + 0.2 * (k + 1)) for k, e in enumerate(cap)])
    out = [slab(off(plan, base) - void, z, z + h)]
    for q in plan.to_polygons():
        for f in facades_of(q, z):
            if f.L < 5.0 or (edges is not None and not edges(f)):
                continue
            for cs, d in relief(f.L, h):
                cs = cs ^ rect(0.0, 0.0, f.L, h)
                if not cs.is_empty():
                    out.append(f.place(rise(cs, d, base)))
    return many(out) - slab(void, z - 1, z + h + 1)


# ================================================================== windows and small doors
def _round(w, h, n=33):
    r = w / 2
    return poly([(-r, 0.0), (r, 0.0)] + [(r * math.cos(a), h - r + r * math.sin(a)) for a in np.linspace(0, math.pi, n)[1:-1]])


def _seg(w, h, rise, n=21):
    r = w / 2
    q = (r * r + rise * rise) / (2 * rise)
    a0 = math.asin(r / q)
    return poly([(-r, 0.0), (r, 0.0)] + [(q * math.sin(a), h - q + q * math.cos(a)) for a in np.linspace(a0, -a0, n)])


def _above(v):
    return rect(-99, v, 99, 99)


def _curl(c, r, a0, sg, w=0.9, turns=1.2):
    """A little volute that ends a hood: round ``c`` from radius r inwards."""
    return line([(c[0] + r * (1 - 0.55 * t) * math.cos(a0 + sg * 2 * math.pi * turns * t), c[1] + r * (1 - 0.55 * t) * math.sin(a0 + sg * 2 * math.pi * turns * t)) for t in np.linspace(0, 1, 22)], w) + circle(c, r * 0.5, 14)


def _grid(op, us=(), vs=(), w=0.7):
    b = op.bounds()
    return cs_union([rect(u - w / 2, b[1], u + w / 2, b[3]) for u in us] + [rect(b[0], v - w / 2, b[2], v + w / 2) for v in vs])


def window_aisle(w=12.0, h=21.0):
    """The aisles' great shop windows: many panes under a half wheel; the hood ends in curls, a tongue
    of fire for its keystone, bolts down the jambs; under the sill a bail with a star hung in it."""
    r = w / 2
    vs = h - r
    op = _round(w, h)
    us = [-w / 4 + 0.15, 0.0, w / 4 - 0.15]
    wheel = (circle((0, vs), 2.5, 24) - circle((0, vs), 1.3, 20)) + cs_union([bar((1.9 * math.cos(a), vs + 1.9 * math.sin(a)), (r * math.cos(a), vs + r * math.sin(a)), 0.7) for a in np.linspace(0, math.pi, 6)[1:-1]])
    grid = (_grid(op, us, [vs * k / 4 for k in (1, 2, 3)]) ^ rect(-r, 0, r, vs)) + rect(-r, vs - 0.45, r, vs + 0.45) + (wheel ^ _above(vs))
    jamb = op.offset(1.5, RND) ^ _above(0.0)
    hood = ((op.offset(2.7, RND) - op.offset(1.4, RND)) ^ _above(vs + 0.4)) + _curl((-r - 1.6, vs - 0.3), 1.35, 0.0, -1) + _curl((r + 1.6, vs - 0.3), 1.35, math.pi, 1)
    key = flame(5.4, 3.6).translate((0.0, h + 0.2))
    bolts = cs_union([circle((sg * (r + 0.75), v), 0.55, 10) for sg in (-1, 1) for v in np.arange(1.8, vs - 2.4, 3.0)])
    sill = rect(-r - 2.4, -1.4, r + 2.4, 0.05)
    bail = curve(lambda t: ((r - 0.3) * math.cos(t), -1.3 - 3.2 * math.sin(t)), 0.0, math.pi, 1.0, 20)
    return _insert(op, op, [(grid, -0.6)], [(jamb - op, 0.6), (bolts - op, 1.0), (hood - op, 1.2), (key - op, 1.8), (sill, 1.6), (bail, 0.8), (star((0, -3.6), 1.9, 0.5), 1.2)], top=h + 6.0, bottom=-5.4)


def window_clere(w=13.6, h=9.0):
    """The clerestory: a long low light of ten panes with a pivoted sash in its middle; its head a
    shallow bow between two star bolts, wedges under the sill."""
    r = w / 2
    op = rect(-r, 0, r, h)
    sash = rect(-r / 5 * 2.95, 0.0, r / 5 * 2.95, h)
    grid = _grid(op, [w * (k / 5 - 0.5) for k in (1, 2, 3, 4)], [h / 2]) + band(sash, -0.5, 0.35)
    frame_ = rect(-r - 1.2, 0, r + 1.2, h + 1.2)
    bow = _seg(w + 2.4, h + 3.2, 2.2) ^ _above(h + 0.6)
    bow2 = bow - bow.offset(-0.75, MIT, 4.0)
    ends = cs_union([star((sg * (r + 1.0), h + 0.9), 1.7, 0.5) for sg in (-1, 1)])
    sill = rect(-r - 2.0, -1.2, r + 2.0, 0.05)
    wed = cs_union([poly([(u - 1.1, -1.1), (u - 0.5, -2.6), (u + 0.5, -2.6), (u + 1.1, -1.1)]) for u in (-r + 0.6, 0.0, r - 0.6)])
    return _insert(op, op, [(grid, -0.6)], [(frame_ - op, 0.6), (bow - op, 0.6), (bow2 - op, 1.2), (ends - op, 1.4), (sill, 1.4), (wed, 1.0)], top=h + 3.2, bottom=-2.6)


def _shoe(c, r, w=0.95):
    """A horseshoe, open end down, with its nail holes left out (too small to print)."""
    return curve(lambda t: (c[0] + r * math.cos(t) * (0.92 if math.sin(t) < 0 else 1.0), c[1] + r * 1.12 * math.sin(t)), -1.0, math.pi + 1.0, w, 22)


def window_counting(w=9.2, h=19.2):
    """The counting house, downstairs: margin lights in a sash under a cambered head; over it a hood
    that sweeps up in an ogee to a tongue of fire, a horseshoe hung under it for luck; the sill on two scrolls."""
    r = w / 2
    op = _seg(w, h, 1.6)
    grid = _grid(op, (-r + 2.6, r - 2.6), (3.0, h * 0.52, h - 3.8))
    hv = lambda x: h + 0.9 + 5.0 * (1 - abs(x)) ** 1.9 - 0.9 * abs(x) ** 3
    R = r + 1.4
    under = poly([(-R, h - 1.2), (R, h - 1.2)] + [(R * x, hv(x)) for x in np.linspace(1, -1, 31)])
    hood = line([(R * x, hv(x)) for x in np.linspace(-1, 1, 31)], 1.15) + _curl((-R - 0.2, h - 0.9), 1.05, 1.2, 1) + _curl((R + 0.2, h - 0.9), 1.05, math.pi - 1.2, -1)
    jamb = rect(-r - 1.3, 0, r + 1.3, h - 0.6)
    sill = rect(-r - 2.2, -1.3, r + 2.2, 0.05)
    scr = cs_union([_curl((sg * (r - 0.4), -2.3), 1.2, math.pi / 2, -sg) for sg in (-1, 1)]) + rect(-r + 0.4, -2.0, r - 0.4, -1.2)
    return _insert(op, op, [(grid, -0.6)], [(jamb - op, 0.6), (under - op, 0.6), (_shoe((0, h + 2.5), 1.3), 1.2), (hood - op, 1.4), (flame(3.6, 2.4).translate((0, h + 5.2)), 1.4), (sill, 1.6), (scr, 1.0)],
                   top=h + 8.8, bottom=-3.6)


def window_drafting(w=8.2, h=16.4):
    """The drawing office, upstairs: a shouldered light, big panes for the drafting tables; for a crest two
    scrolls turned back to back with a star between, for an apron three drops of iron, the middle one longest."""
    r = w / 2
    s = 1.7
    op = rect(-r, 0, r, h - s) + rect(-r + s, 0, r - s, h) + cs_union([(circle((sg * (r - s), h - s), 0.02, 8) + poly([(sg * (r - s), h - s - 0.1), (sg * r, h - s - 0.1), (sg * (r - s), h)])) for sg in (-1, 1)])
    grid = _grid(op, (0.0,), (h * 0.33, h * 0.66))
    ear = rect(-r - 1.2, 0, r + 1.2, h + 1.2) + rect(-r - 1.8, h - 2.6, r + 1.8, h + 1.2)
    scr = cs_union([line([(sg * (0.9 + 3.0 * t), h + 1.7 + 1.5 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 9)], 1.0) + _curl((sg * 3.9, h + 1.9), 1.15, math.pi / 2, sg) for sg in (-1, 1)]) ^ _above(h + 0.8)
    sill = rect(-r - 1.9, -1.2, r + 1.9, 0.05)
    drops = cs_union([poly([(u - 0.75, -1.1), (u + 0.75, -1.1), (u + 0.35, -1.1 - q), (u - 0.35, -1.1 - q)]) + circle((u, -1.3 - q), 0.75, 12) for u, q in ((-r + 0.6, 1.2), (0.0, 2.2), (r - 0.6, 1.2))])
    return _insert(op, op, [(grid, -0.6)], [(ear - op, 0.6), (band(ear, -0.65, 0.0) - op, 1.0), (scr, 1.2), (star((0, h + 2.7), 1.9, 0.5), 1.6), (sill, 1.4), (drops, 1.0)], top=h + 4.6, bottom=-4.0)


def _crucible(w, h, n=31):
    """An opening whose head runs up like a flame's cone: a steep parabola on straight jambs."""
    r = w / 2
    return poly([(-r, 0.0), (r, 0.0)] + [(r * x, h - (w * 0.95) * abs(x) ** 2.0) for x in np.linspace(1, -1, n)])


def window_cupola(w=7.0, h=22.0, lick=0.6):
    """The cupola house: tall lights whose heads run up like a flame, tongues of fire licking off the frame
    all round the head; a sill in three weathered steps."""
    r = w / 2
    op = _crucible(w, h)
    vs = h - w * 0.95
    grid = _grid(op, (0.0,), np.arange(3.6, vs + 1.0, 3.6)) + cs_union([curve(lambda t, sg=sg: (sg * (r - 0.2) * (1 - t) ** 0.8, vs - 1.0 + t * 5.4), 0.0, 1.0, 0.7, 10) for sg in (-1, 1)])
    fr = op.offset(1.4, RND) ^ _above(0.0)
    tongues = []
    for x in np.linspace(-1, 1, 9):
        p = np.array([r * x, h - (w * 0.95) * x * x])
        n = np.array([2 * w * 0.95 * x / r, 1.0])
        n = n / np.hypot(*n)
        a = math.degrees(math.atan2(n[1], n[0])) - 90
        q = (4.6 if abs(x) < 0.01 else 3.0) * lick
        tongues.append(flame(q, 2.3 * lick).rotate(a * 0.75).translate(tuple(p + n * 1.0)))
    steps = [(rect(-r - 2.2, -1.2, r + 2.2, 0.05), 1.6), (rect(-r - 1.4, -2.2, r + 1.4, -1.1), 1.2), (rect(-r - 0.4, -3.2, r + 0.4, -2.1), 0.8)]
    return _insert(op, op, [(grid, -0.6)], [(fr - op, 0.6), (cs_union(tongues) - op, 1.2)] + steps, top=h + 5.4, bottom=-3.2)


def window_wheel(r=5.4, n=8, lobes=12, rw=1.7, br=1.05, sweep=0.62):
    """A light cast like a flywheel: eight spokes, each one smooth curve from the hub, bolts round the rim."""
    op = circle((0, 0), r, 64)
    rh = 0.31 * r - 0.1
    out = [circle((0, 0), rh, 32)]
    for k in range(n):
        a = 2 * math.pi * k / n + math.pi / 2
        out.append(curve(lambda t: ((rh * 0.7 + (r + 0.3 - rh * 0.7) * t) * math.cos(a + sweep * t), (rh * 0.7 + (r + 0.3 - rh * 0.7) * t) * math.sin(a + sweep * t)), 0.0, 1.0, 0.36 + 0.045 * r, 16))
    rim = op.offset(rw, RND)
    b = [circle(((r + rw) * math.cos(a), (r + rw) * math.sin(a)), br, 14) for a in np.arange(lobes) * 2 * math.pi / lobes]
    g = off(op, -0.75)
    panes = (g - cs_union(out)).offset(-0.84, RND, 2.0, 32).offset(0.82, RND, 2.0, 32)       # filleted, none under 1.6 mm
    spec = _insert(op, panes, [(op - panes, -0.4)], [(rim - op, 0.6), (cs_union(b) - op, 1.2), ((op.offset(0.7, RND) - op), 1.2)], top=r + rw + br, bottom=-r - rw - br)
    return spec


def door_office(w=10.4, h=24.6):
    """The office door: one leaf, a big light in the shape of a crucible over an anvil in relief; a star
    in the fanlight; jambs of twisted iron under a hood that rolls up at both ends."""
    r = w / 2
    op = rect(-r, 0, r, h)
    tl = h - 4.6
    light = _crucible(5.4, 10.4).translate((0, 8.2))
    fan = rect(-r + 0.7, tl + 0.7, r - 0.7, h - 0.7)
    leaf = rect(-r + 0.5, 0.3, r - 0.5, tl)
    anvil = poly([(-2.9, 5.5), (2.4, 5.5), (2.4, 4.4), (1.0, 4.0), (0.8, 3.0), (1.9, 2.4), (1.9, 1.7), (-1.9, 1.7), (-1.9, 2.4), (-0.8, 3.0), (-1.0, 4.2)])
    pan = rect(-r + 1.3, 1.0, r - 1.3, 6.6)
    sb = bar((0, 8.4), (0, 18.4), 0.7) + bar((-2.5, 12.0), (2.5, 12.0), 0.7)
    stb = star((0, tl + 2.3), 2.1, 0.5) + rect(-r, tl + 1.95, r, tl + 2.65)
    jam = cs_union([rect(sg * (r + 1.0) - 1.0, 0, sg * (r + 1.0) + 1.0, h + 0.6) for sg in (-1, 1)])
    tw = cs_union([bar((sg * (r + 1.0) - 0.75, v), (sg * (r + 1.0) + 0.75, v + 1.5), 0.8) for sg in (-1, 1) for v in np.arange(2.4, h - 1.6, 2.2)])
    foot = cs_union([rect(sg * (r + 1.0) - 1.4, 0, sg * (r + 1.0) + 1.4, 2.0) for sg in (-1, 1)])
    hood = rect(-r - 2.0, h + 0.4, r + 2.0, h + 1.8) + _curl((-r - 2.4, h + 2.0), 1.3, -1.2, 1) + _curl((r + 2.4, h + 2.0), 1.3, math.pi + 1.2, -1)
    return _insert(op, light + fan, [(leaf - light, -0.6), (band(pan, -0.6, 0.0), -0.2), (anvil, -0.2), (band(light, 0.0, 0.8) ^ leaf, -0.2), (sb, -0.8), (stb ^ fan.offset(0.2), -0.6), (rect(-r, tl - 0.35, r, tl + 0.7), 0.0), (circle((r - 1.5, 9.6), 0.6, 10), 0.2)],
                   [(jam - op, 0.8), (tw - op, 1.2), (foot - op, 1.4), (hood - op, 1.4)], top=h + 3.4)


def door_freight(w=19.0, h=27.0):
    """The aisle's freight doors: two leaves boarded aslant, long hinges forged like tongs, four small
    lights over, wheel guards at the feet of the jambs."""
    r = w / 2
    op = _seg(w, h, 2.6)
    tl = h - 6.4
    lights = cs_union([rect(sg * (0.9 + k * 4.1) if sg > 0 else -(0.9 + k * 4.1) - 3.2, tl + 0.6, (0.9 + k * 4.1) + 3.2 if sg > 0 else -(0.9 + k * 4.1), tl + 3.2) for sg in (-1, 1) for k in (0, 1)])
    leaves = cs_union([rect(min(sg * 0.25, sg * (r - 0.5)), 0.3, max(sg * 0.25, sg * (r - 0.5)), tl + 4.0) for sg in (-1, 1)])
    gro = cs_union([bar((sg * u, 0.0), (sg * (u + 9), 9.0 * 1.4), 0.5) for sg in (-1, 1) for u in np.arange(-19.0, 10.0, 2.2)]) ^ cs_union([rect(min(sg * 0.9, sg * (r - 1.2)), 1.2, max(sg * 0.9, sg * (r - 1.2)), tl - 0.6) for sg in (-1, 1)])
    hinge = []
    for sg in (-1, 1):
        for v in (3.4, tl - 3.0):
            x1 = sg * (r - 0.6)
            hinge += [bar((x1, v), (sg * 3.0, v), 1.0), curve(lambda t, sg=sg, v=v: (sg * (2.4 + 0.2) + 1.2 * math.cos(t), v + 1.2 * math.sin(t)), 0.9 if sg < 0 else math.pi - 0.9 - 4.4, (0.9 + 4.4) if sg < 0 else math.pi - 0.9, 0.8, 14)]
    fr = op.offset(1.5, RND) ^ _above(0.0)
    cope = (op.offset(3.0, RND) - op.offset(1.4, RND)) ^ _above(h - 2.4)
    guards = cs_union([(circle((sg * (r + 1.6), 0.0), 2.3, 24) ^ _above(0.0)) for sg in (-1, 1)])
    studs = cs_union([poly([(u - 0.8, h + 1.0 - 0.0), (u + 0.8, h + 1.0), (u + 1.0, h + 3.6), (u - 1.0, h + 3.6)]) for u in (0.0,)])
    return _insert(op, lights, [(leaves - lights - gro, -0.6), ((leaves ^ gro), -1.0), (cs_union(hinge) ^ leaves, 0.0), (circle((0, tl * 0.5), 1.0, 14), 0.0)],
                   [(fr - op, 0.6), (cope - op, 1.2), (guards - op, 1.6), (studs, 1.6)], top=h + 3.6, body=-1.0)


def door_charging(w=9.0, h=18.0):
    """The charging door, high in the cupola house: boiler-plate leaves studded with rivets, a slot of
    light either side of the meeting bar."""
    r = w / 2
    op = _seg(w, h, 1.5)
    slots = cs_union([rect(sg * 2.25 - 0.95, h * 0.5, sg * 2.25 + 0.95, h * 0.5 + 5.4) for sg in (-1, 1)])
    lv = cs_union([rect(min(sg * 0.25, sg * (r - 0.5)), 0.3, max(sg * 0.25, sg * (r - 0.5)), h - 1.6) for sg in (-1, 1)])
    riv = cs_union([circle((sg * u, v), 0.42, 8) for sg in (-1, 1) for u in (0.95, r - 1.1) for v in np.arange(1.2, h - 2.0, 1.7)])
    strap = rect(-r + 0.5, 3.2, r - 0.5, 4.3) + rect(-r + 0.5, h * 0.5 + 6.2, r - 0.5, h * 0.5 + 7.2)
    lat = bar((-1.8, 6.4), (1.8, 6.4), 1.1)
    fr = op.offset(1.5, RND) ^ _above(-0.0)
    tee = cs_union([rect(sg * (r + 0.7) - 0.7, v, sg * (r + 0.7) + 1.4, v + 1.7) if sg > 0 else rect(-(r + 0.7) - 1.4, v, -(r + 0.7) + 0.7, v + 1.7) for sg in (-1, 1) for v in np.arange(1.0, h - 2.0, 3.4)])
    hood = (op.offset(2.6, RND) - op.offset(1.3, RND)) ^ _above(h - 1.2)
    return _insert(op, slots, [(lv - slots, -0.6), (riv - slots, -0.2), (strap - slots, -0.2), (lat, 0.2)], [(fr - op, 0.6), (tee - op, 1.0), (hood - op, 1.4)], top=h + 2.6)


def door_back(w=9.4, h=22.6):
    """The aisles' back door: a boarded leaf hung on two rings, a round light like a pot's mouth, a plain
    iron lintel with a tongue of fire at each end."""
    r = w / 2
    op = rect(-r, 0, r, h)
    eye = circle((0, h * 0.7), 2.3, 28)
    leaf = rect(-r + 0.6, 0.3, r - 0.6, h - 0.6)
    gro = cs_union([rect(u - 0.25, 1.0, u + 0.25, h - 1.4) for u in (-2.6, -0.9, 0.9, 2.6)]) - circle((0, h * 0.7), 3.3, 28)
    rings = cs_union([(circle((r - 2.6, v), 1.5, 20) - circle((r - 2.6, v), 0.7, 14)) + rect(r - 1.9, v - 0.5, r - 0.6, v + 0.5) for v in (4.0, h * 0.46)])
    jam = rect(-r - 1.4, 0, r + 1.4, h + 0.4)
    lint = rect(-r - 2.4, h + 0.2, r + 2.4, h + 2.2)
    fl = cs_union([flame(3.4, 2.2).translate((sg * (r + 1.1), h + 2.0)) for sg in (-1, 1)])
    bosses = cs_union([circle((u, h + 1.2), 0.6, 10) for u in (-r, -r / 3, r / 3, r)])
    return _insert(op, eye, [(leaf - eye - gro, -0.6), (leaf ^ gro, -1.0), (rings, 0.0), ((circle((0, h * 0.7), 3.3, 28) - eye), -0.2), (circle((-r + 1.6, h * 0.42), 0.6, 10), 0.0)],
                   [(jam - op, 0.6), (lint, 1.2), (fl, 0.8), (bosses, 1.6)], top=h + 5.4, body=-1.0)


# ================================================================== the great gable
HWN, OPW, LZ = 42.0, 27.0, 77.0                      # half the nave's width, half the clear way, the fan's springing (heights here from the ground plate's top)
OA, OB = 34.4, 30.4                                  # the iron ring's outside (an ellipse on the springing line)
FW = 43.6                                            # half the facing's width
LINTEL = 73.6                                        # the lintel's underside: 75.6 mm over the layout


def _over(cs, v):
    return cs ^ rect(-999, v, 999, 999)


def facing_cs(ve, p, rise_=4.9):
    """A gable front's outline: the wall, kneelers curling out under the eaves, the raking cope over the
    roof, a flame on the apex. ``ve``: the roof's underside over the wall face; ``p`` its pitch."""
    top = lambda u: ve + rise_ + p * (HWN - abs(u))
    e = 49.0
    body = rect(-FW, 0, FW, ve - 8.0) + poly([(-e, ve - 3.4), (e, ve - 3.4), (e, top(e)), (0, top(0)), (-e, top(e))]) + rect(-FW, 0, FW, ve)
    kn = cs_union([poly([(sg * (FW - 0.1), ve - 12.0), (sg * (FW + 1.0), ve - 9.0), (sg * (FW + 3.0), ve - 5.8), (sg * e, ve - 3.6), (sg * e, ve - 3.0), (sg * (FW - 0.1), ve - 3.0)]) for sg in (-1, 1)])
    blk = rect(-3.6, top(0) - 5.0, 3.6, top(0) + 1.6)
    fl = flame(11.0, 6.4).translate((0, top(0) + 1.0))
    return body + kn, blk, fl, top


def _quoins(v1, a=FW, long=7.2, short=5.2):
    """The dressed corner: long and short stones keeping step with the wall's courses."""
    out, v, i = [], 0.0, 0
    while v < v1 - 1.0:
        h = COURSES[i % 2]
        w = long if i % 2 == 0 else short
        for sg in (-1, 1):
            out.append(rect(min(sg * a, sg * (a - w)), v + 0.2, max(sg * a, sg * (a - w)), min(v + h - 0.2, v1)))
        v += h
        i += 1
    return cs_union(out)


def _gable(cs, blk, fl, top, ve, opens, keep_off, extra, seed, vq, ql=(7.2, 5.2)):
    """(solid, stone zone, trim zone): body 2.4 thick, wall relief 0.6 on it, then the dressed stones
    (above the change of filament at 3.0) in the trim colour. Local w = 0 on the wall face."""
    whole = cs + blk + fl
    wall = whole - opens
    cope = (cs - cs.translate((0, -4.6))) ^ rect(-60, ve - 12, 60, 400)
    joints = cs_union([rect(sg * u - 0.25, ve - 20, sg * u + 0.25, 400) for sg in (-1, 1) for u in np.arange(6.4, 48, 7.2)])
    q = _quoins(vq, FW, *ql) - keep_off
    extra = [(t - keep_off, w) for t, w in extra]
    trim = [(cope - joints, 1.2), (q, 1.2), (blk, 1.6), (fl, 1.4)] + extra
    foot = cs_union([t for t, _ in trim])
    field = (cs ^ rect(-FW, 0, FW, 400)) - off(opens, 0.6) - off(foot, 0.35) - keep_off
    m = [ext(wall, -2.4, 0.0), stone(field, 0.0, seed)]
    m += [ext(t - opens, -0.05, w) for t, w in trim]
    m = many(m)
    lo = rect(-99, -9, 99, 400)
    return m, m ^ ext(lo, -9.0, 0.6), m ^ ext(lo, 0.6, 9.0)


def gable_front(ve, p):
    """The street gable: sandstone round the great arch, which the iron portal covers the edge of."""
    cs, blk, fl, top = facing_cs(ve, p)
    op = rect(-OPW - 0.3, -1, OPW + 0.3, LZ) + _over(ell(OPW + 0.3, 23.3, c=(0, LZ)), LZ - 0.01)
    pf = off(portal_outline(), 0.3)
    return _gable(cs, blk, fl, top, ve, op, pf, [], 1, ve - 13.0)


def portal_outline():
    col = cs_union([rect(min(sg * OPW, sg * 36.0), 0.0, max(sg * OPW, sg * 36.0), LZ) for sg in (-1, 1)])
    lint = rect(-37.0, LINTEL, 37.0, LZ + 0.4)
    ring_ = _over(ell(OA, OB, c=(0, LZ)), LZ) - _over(ell(OPW, 23.0, c=(0, LZ)), LZ + 0.4)
    st = star((0, LZ + OB + 4.2), 6.0, 0.5).offset(0.4, RND)
    sh = cs_union([star((sg * 37.6, LZ + 10.0), 4.6, 0.5).offset(0.4, RND) + bar((sg * 37.6, LZ + 10.0), (sg * 30.0, LZ + 10.0), 2.0) for sg in (-1, 1)])
    blk = cs_union([rect(min(sg * 31.4, sg * 37.0), a, max(sg * 31.4, sg * 37.0), b) for sg in (-1, 1) for a, b in ((0.0, 3.2), (LINTEL - 4.2, LINTEL - 1.4))])
    return col + lint + ring_ + st + sh + blk


def _P(ro, th):
    return (OPW * ro * math.cos(th), LZ + 0.2 + 22.8 * ro * math.sin(th))


def fan_iron(n=7):
    """The fan in the arch's head: petals of iron spread from a hub like a tail, in every one a tongue of
    fire on a stem. (iron, flames)"""
    iron, fire = [], []
    d = math.pi / n
    for k in range(n):
        t0 = d * (k + 0.5)
        pts = []
        for s in np.linspace(0, 1, 17):              # up one side, over the head, down the other
            pts.append((0.2 + 0.58 * s, -0.47 * d * min(1.0, 0.45 + 0.7 * s)))
        for a in np.linspace(-math.pi / 2, math.pi / 2, 13)[1:-1]:
            pts.append((0.78 + 0.2 * math.cos(a), 0.47 * d * math.sin(a)))
        for s in np.linspace(1, 0, 17):
            pts.append((0.2 + 0.58 * s, 0.47 * d * min(1.0, 0.45 + 0.7 * s)))
        iron.append(line([_P(ro, t0 + e) for ro, e in pts], 1.0))
        iron.append(bar(_P(0.25, t0), _P(0.6, t0), 1.0))
        a, b = np.array(_P(0.55, t0)), np.array(_P(0.7, t0))
        ang = math.degrees(math.atan2(*(b - a)[::-1])) - 90
        f = flame(6.6, 4.0).rotate(ang).translate(tuple(np.array(_P(0.52, t0))))
        iron.append(f.offset(0.3, RND))
        fire.append(f)
    hub = _over(ell(OPW * 0.27, 22.8 * 0.27, c=(0, LZ + 0.2)), LZ)
    return cs_union(iron) ^ _over(ell(OPW + 0.2, 23.2, c=(0, LZ)), LZ), cs_union(fire), hub


def portal():
    """The cast-iron front of the great arch, one piece printed flat: latticed columns, a plate lintel,
    the fan over it and round the fan a ring that carries the works' name in gold letters. A groove down
    each column's inner edge takes a door leaf. (solid, iron zone, gold zone), back on w = 0."""
    out = portal_outline()
    iron, fire, hub = fan_iron()
    ringo = _over(ell(OA, OB, c=(0, LZ)), LZ)
    ringi = _over(ell(OPW, 23.0, c=(0, LZ)), LZ)
    panel = cs_union([rect(min(sg * 31.6, sg * 34.8), 4.4, max(sg * 31.6, sg * 34.8), LINTEL - 5.0) for sg in (-1, 1)])
    lace = []
    for sg in (-1, 1):
        vs = np.arange(4.4, LINTEL - 5.0 + 0.1, 5.36)
        for i, (a, b) in enumerate(zip(vs, vs[1:])):
            lace.append(bar((sg * (31.6 if i % 2 else 34.8), a), (sg * (34.8 if i % 2 else 31.6), b), 1.0))
    m = ext(out + iron + hub, 0.0, 2.0)
    m = m - ext(panel - cs_union(lace), 1.0, 9.0)
    lift = (out - panel - (ringo - ringi) - rect(-37.0, LINTEL + 0.7, 37.0, LZ - 0.7)) + (ringo - ringo.offset(-0.7, MIT, 4.0)) + ((ringi.offset(0.7, MIT, 4.0) - ringi) ^ _over(rect(-99, 0, 99, 200), LZ)) + rect(-OA, LZ, OA, LZ + 0.9)
    m = m + ext(lift ^ (out + hub), 1.99, 2.8) + ext(hub - hub.offset(-0.9, MIT, 4.0), 1.99, 2.8) + ext(fire, 1.99, 2.8)
    nm = text_on("HARKNESS FOUNDRY", 4.6, [(-28.4 * math.cos(t), LZ + 24.4 * math.sin(t)) for t in np.linspace(0.02, math.pi - 0.02, 90)], k=0.76, s=0.95, gap=1.0)
    riv = cs_union([circle((u, (LINTEL + LZ) / 2), 0.7, 10) for u in np.linspace(-34.5, 34.5, 24)])
    st = star((0, LZ + OB + 4.2), 5.2, 0.45)
    sh = cs_union([star((sg * 37.6, LZ + 10.0), 3.9, 0.45) for sg in (-1, 1)])
    gold = nm + riv + st + sh + fire + star((0, LZ + 2.6), 2.1, 0.5)
    m = m + ext(nm + riv + star((0, LZ + 2.6), 2.1, 0.5), 1.9, 3.4) + ext(st + sh + fire, 2.7, 3.4)
    # capitals and feet: blocks across the columns, on the outer side of the groove
    blocks = cs_union([rect(min(sg * 31.4, sg * 37.0), a, max(sg * 31.4, sg * 37.0), b) for sg in (-1, 1) for a, b in ((0.0, 3.2), (LINTEL - 4.2, LINTEL - 1.4))])
    m = m + ext(blocks, 0.0, 2.8)
    m = m - many([leaf_box(sg, 0.12) for sg in (-1, 1)])
    big = rect(-99, -9, 99, 400)
    return m, m ^ ext(big, -1, 2.8), m ^ ext(big, 2.8, 9)


SPLAY = math.radians(20.0)                           # the leaves stand open past the square by this much
LW, LH, LT = 26.0, 72.6, 2.4


def leaf_frame(sg):
    """Where a leaf stands, in the portal's frame: its hinge edge in the column's groove, its iron-strapped
    face to the track. The right leaf (sg = 1) is drawn from its hinge, the left one from its free edge."""
    d = np.array([sg * math.sin(SPLAY), 0.0, math.cos(SPLAY)])          # along the leaf, out from the wall
    n = np.array([-sg * math.cos(SPLAY), 0.0, math.sin(SPLAY)])         # its face, in towards the track
    o = np.array([sg * 30.3, 0.0, 1.0])
    return np.c_[d, [0.0, 1.0, 0.0], n, o] if sg > 0 else np.c_[-d, [0.0, 1.0, 0.0], n, o + d * LW]


def leaf_box(sg, g):
    return box([-g, -9.0, -g], [LW + g, LH + 1.3, LT + g]).transform(leaf_frame(sg))


def fan_glass():
    return _over(ell(OPW - 0.05, 22.95, c=(0, LZ)), LZ + 0.05)


# ================================================================== the great doors
def big_leaf(w=LW, h=LH, wicket=True, tenon=1.0, left=False):
    """One leaf of the great doors, printed face up: boards laid aslant in a frame, three iron straps with
    split ends; in one leaf a wicket for the men, in the other a row of lights. The hinge side is u = 0.
    (solid, wood zone, iron zone); grooves on its back draw the same frame for the inside."""
    cs = rect(0, 0, w, h) + rect(3.0, -tenon, w - 1.0, 1.0)
    fr = [rect(0, 0, 3.2, h), rect(w - 3.2, 0, w, h), rect(0, 0, w, 3.6), rect(0, h - 3.6, w, h), rect(0, h * 0.62 - 1.6, w, h * 0.62 + 1.6)]
    lights = cs_union([rect(4.6 + 6.0 * k, h * 0.62 + 4.6, 4.6 + 6.0 * k + 4.6, h * 0.62 + 12.0) for k in range(3)])
    lb = cs_union([rect(4.6 + 6.0 * k - 0.9, h * 0.62 + 3.7, 4.6 + 6.0 * k + 5.5, h * 0.62 + 12.9) for k in range(3)])
    cross = cs_union([rect(4.6 + 6.0 * k + 1.9, h * 0.62 + 4, 4.6 + 6.0 * k + 2.7, h * 0.62 + 12.6) for k in range(3)]) + rect(4, h * 0.62 + 7.9, w - 3.6, h * 0.62 + 8.7)
    wk = rect(7.6, 1.4, 19.6, 30.0)
    fr = cs_union(fr) + lb + (band(wk, -0.1, 1.2) if wicket else line([(3.0, 3.4), (w - 3.0, h * 0.62 - 1.4)], 2.6))
    sl = cs_union([bar((u, -2), (u + 60, 58), 0.5) for u in np.arange(-80, w + 4, 3.0)]) + cs_union([bar((u, 40), (u - 60, 100), 0.5) for u in np.arange(0, w + 80, 3.0)]) ^ _above(h * 0.62)
    sl = (cs_union([bar((u, -2), (u + 60, 58), 0.5) for u in np.arange(-80, w + 4, 3.0)]) ^ rect(0, 0, w, h * 0.62)) + (cs_union([bar((u, h * 0.62), (u - 60, h * 0.62 + 60), 0.5) for u in np.arange(0, w + 80, 3.0)]) ^ _above(h * 0.62))
    fld = rect(0.3, 0.3, w - 0.3, h - 0.3) - fr
    if wicket:
        fld = fld + (off(wk, -0.8) - cs_union([rect(7.0, v - 0.6, 20.0, v + 0.6) for v in (9.0, 20.0)]))
    m = ext(cs, 0.0, 1.6) + ext((cs ^ rect(0, 0, w, h)) - (fld ^ sl), 1.59, 2.0)
    m = m + ext(fr ^ rect(0, 0, w, h), 1.99, 2.4)
    m = m - ext(lights - cross, -1, 9)
    back = cs_union([rect(3.2 * k - 0.2, 3.6, 3.2 * k + 0.2, h - 3.6) for k in range(2, 8)]) - off(lights, 1.0)
    m = m - ext((back ^ rect(3.6, 0, w - 3.2, h)) - rect(0, h * 0.62 - 1.8, w, h * 0.62 + 1.8), -1, 0.4)
    straps = []
    for v in (6.4, h * 0.62, h - 7.4):
        straps.append(poly([(2.2, v - 1.3), (2.2, v + 1.3), (w * 0.72, v + 0.7), (w * 0.72, v - 0.7)]))
        for sg in (-1, 1):
            straps.append(curve(lambda t, sg=sg, v=v: (w * 0.72 + 3.6 * t, v + sg * 2.0 * math.sin(t * math.pi * 0.72)), 0.0, 1.0, 1.0, 10))
        straps.append(star((4.4, v), 2.1, 0.5))
    straps = cs_union(straps) - lights
    ring_ = circle((w - 5.0, h * 0.40), 1.7, 20) - circle((w - 5.0, h * 0.40), 0.8, 14)
    if wicket:
        ring_ = circle((17.6, 14.6), 1.0, 14) + cs_union([rect(7.0, v - 0.6, 12.0, v + 0.6) for v in (9.0, 20.0)])
    m = m + ext(straps ^ rect(0, 0, w, h), 1.5, 3.2) + ext(ring_, 1.5, 3.2)
    if left:
        m = m.mirror([1, 0, 0]).translate([w, 0, 0])
    big = rect(-9, -9, 99, 199)
    return m, m ^ ext(big, -1, 2.4), m ^ ext(big, 2.4, 9)


def doors_rear(w=39.7, h=51.7, r=11.9):
    """The rear doors, shut: one flat piece for the arch, boarded in chevrons, with straps and a long bar."""
    cs = _seg(w, h, r)
    fr = cs - off(cs, -2.4) + rect(-w / 2, 0, w / 2, 3.4) + rect(-2.6, 0, 2.6, h) + (rect(-w / 2, 30.2, w / 2, 33.0) ^ cs)
    sl = cs_union([bar((0, v), (sg * 40, v - 30), 0.5) for sg in (-1, 1) for v in np.arange(0, 90, 3.4)])
    m = ext(cs, 0.0, 1.6) + ext(cs - ((cs - fr) ^ sl), 1.59, 2.0) + ext((fr ^ cs) - rect(-0.25, 0, 0.25, h), 1.99, 2.4)
    st = []
    for sg in (-1, 1):
        for v in (7.0, 31.6):
            st.append(poly([(sg * (w / 2 - 0.4), v - 1.2), (sg * (w / 2 - 0.4), v + 1.2), (sg * 7.0, v + 0.65), (sg * 7.0, v - 0.65)]))
            for q in (-1, 1):
                st.append(curve(lambda t, q=q, v=v, sg=sg: (sg * (7.0 - 3.0 * t), v + q * 1.9 * math.sin(t * math.pi * 0.72)), 0.0, 1.0, 1.0, 10))
            st.append(star((sg * (w / 2 - 3.0), v), 1.9, 0.5))
    st.append(bar((-9.5, 19.4), (9.5, 19.4), 1.6))
    st += [rect(sg * 6.4 - 0.9, 17.6, sg * 6.4 + 0.9, 21.2) for sg in (-1, 1)]
    m = m + ext(cs_union(st) ^ cs, 1.5, 3.2)
    big = rect(-99, -9, 99, 199)
    return m, m ^ ext(big, -1, 2.4), m ^ ext(big, 2.4, 9)


def ladle(s=1.0):
    """A pouring ladle seen from the side, its lip to the right: (iron, the metal in it). Foot at the origin."""
    b = poly([(-3.6, 0.0), (3.6, 0.0), (4.7, 7.4), (7.4, 8.8), (7.4, 9.9), (-5.0, 9.9)])
    bail = curve(lambda t: (5.0 * math.cos(t), 9.2 + 7.0 * math.sin(t)), 0.0, math.pi, 1.7, 22)
    lug = cs_union([circle((sg * 4.8, 9.0), 1.3, 14) for sg in (-1, 1)])
    hot = rect(-4.1, 7.9, 4.2, 9.0) + poly([(4.0, 7.9), (6.6, 9.0), (4.0, 9.0)]) + rect(-3.5, 1.2, 3.5, 2.0) + star((0.0, 4.9), 2.0, 0.5)
    return tuple(c.scale((s, s)) for c in (b + bail + lug, hot))


def scales_iron():
    """The yard gable's ironwork, one flat piece: a toothed wheel round the flywheel light, two bent arms out
    of it like a pair of scales with a ladle hung from each, and the works' date on a plate at the top.
    Origin at the light's middle. (outline, gold relief)"""
    r0 = 12.6
    cs = gear_cs(17.2, 28, 1.7) - circle((0, 0), r0, 72)
    gold = cs_union([circle((14.1 * math.cos(a), 14.1 * math.sin(a)), 0.75, 12) for a in np.arange(16) * math.pi / 8 + math.pi / 16])
    for sg in (-1, 1):
        arm = curve(lambda t: (sg * (12.8 + 14.4 * t), 8.0 - 7.0 * t + 5.4 * math.sin(math.pi * t)), 0.0, 1.0, 2.6, 20)
        brace = curve(lambda t: (sg * (15.2 + 8.0 * t), -3.5 + 9.0 * t ** 1.6), 0.0, 1.0, 1.8, 14)
        curl = _curl((sg * 27.6, 2.8), 2.3, -math.pi / 2, sg, 1.4)
        l, h = ladle(0.88)
        if sg > 0:
            l, h = l.mirror((1.0, 0.0)), h.mirror((1.0, 0.0))
        at = (sg * 26.6, -14.6)
        cs = cs + arm + brace + curl + l.translate(at)
        gold = gold + h.translate(at) + circle((sg * 27.6, 2.8), 1.0, 14)
    plate_ = rect(-16.4, 18.4, 16.4, 29.4) - cs_union([circle((sg * 16.4, v), 1.7, 20) for sg in (-1, 1) for v in (18.4, 29.4)])
    plate_ = plate_ + rect(-5.0, 15.0, 5.0, 19.0) + star((0.0, 32.0), 4.4, 0.5).offset(0.4, RND)
    cs = cs + plate_ - circle((0, 0), r0, 72)
    gold = gold + text("1879", 7.4, 0.8, 0.9, 1.4).translate((0.0, 20.2)) + star((0.0, 32.0), 3.6, 0.5)
    return cs, gold


def gable_rear(ve, p, wheel_v, wheel_cut, side, side_u, side_v):
    """The yard gable: shut doors in a stone arch of long and short voussoirs, the flywheel light over it."""
    cs, blk, fl, top = facing_cs(ve, p)
    arch = _seg(40.0, 52.0, 12.0)
    q = (20.0 ** 2 + 12.0 ** 2) / 24.0
    vc = 52.0 - q
    vs = []
    n = 13
    a0 = math.asin(20.0 / q)
    for i in range(n):
        a, b = -a0 + 2 * a0 * i / n + 0.012, -a0 + 2 * a0 * (i + 1) / n - 0.012
        R = q + (6.6 if i % 2 == 0 else 5.0) + (1.6 if i == n // 2 else 0.0)
        vs.append(poly([(r_ * math.sin(t), vc + r_ * math.cos(t)) for r_, t in ((q + 0.3, a), (q + 0.3, (a + b) / 2), (q + 0.3, b), (R, b), (R, a))]))
    jb = []
    v, i = 0.0, 0
    while v < 39.0:
        h = COURSES[i % 2]
        for sg in (-1, 1):
            w = 4.4 if i % 2 == 0 else 3.0
            jb.append(rect(min(sg * 20.3, sg * (20.3 + w)), v + 0.2, max(sg * 20.3, sg * (20.3 + w)), min(v + h - 0.2, 40.0)))
        v += h
        i += 1
    wc = wheel_cut.translate((0, wheel_v))
    wl = circle((0, wheel_v), wheel_cut.bounds()[2] + 3.6, 64)
    wl = wl + scales_iron()[0].translate((0, wheel_v)).offset(0.3, MIT, 4.0)
    s_cut = cs_union([side["cut"].translate((sg * side_u, side_v)) for sg in (-1, 1)])
    s_land = cs_union([side["landing"].translate((sg * side_u, side_v)) for sg in (-1, 1)]).offset(0.3, MIT, 4.0)
    return _gable(cs, blk, fl, top, ve, arch + wc + s_cut, wl + s_land, [(cs_union(vs), 1.4), (cs_union(jb), 1.2)], 2, ve - 13.0, (6.0, 4.6))


# ================================================================== roofs, printed flat
def slates(cs, v0=0.0, v1=60.0, seed=0, big=7.6, small=4.2, t=1.6, warp=None):
    """A roof slope of graduated slates: tall wide courses at the eave, short narrow ones at the ridge, every
    slate its own width. Local u along the eave, v up the slope; flat back on w = 0."""
    rng = np.random.default_rng(1170 + seed)
    b = cs.bounds()
    lo, hi = [], []
    v = v0
    while v < v1 - 0.6:
        f = (v - v0) / (v1 - v0)
        h = big + (small - big) * f
        e = min(v + h, v1 + 0.5)
        u = b[0] - rng.uniform(0, 4)
        while u < b[2]:
            w = rng.uniform(0.75, 1.3) * (6.8 + (4.4 - 6.8) * f)
            lo.append(rect(u + 0.22, v + 0.0, u + w - 0.22, e))
            hi.append(rect(u + 0.22, v + 0.0, u + w - 0.22, v + h * 0.55))
            u += w
        v += h
    lo, hi = CrossSection.batch_boolean(lo, OpType.Add) ^ cs, CrossSection.batch_boolean(hi, OpType.Add) ^ cs
    return ext(cs, 0.0, t) + ext(lo, t - 0.01, t + 0.4) + ext(hi, t + 0.39, t + 0.8)


def plates(cs, du=24.0, dv=13.0, u0=0.0, t=1.6):
    """A lean-to roof of old boiler plate: big sheets lapped out of step, a row of rivets along every lap."""
    b = cs.bounds()
    laps, riv = [], []
    j = 0
    for v in np.arange(b[1] + dv, b[3] - 3.0, dv):
        laps.append(rect(b[0], v, b[2], v + 2.4))
        riv += [circle((u, v + 1.2), 0.5, 8) for u in np.arange(b[0] + 1.3, b[2] - 0.8, 2.1)]
    vs = [b[1]] + list(np.arange(b[1] + dv, b[3] - 3.0, dv)) + [b[3]]
    for a, c in zip(vs, vs[1:]):
        for u in np.arange(u0 + (du / 2 if j % 2 else 0.0) - 10 * du, b[2], du):
            if u < b[0] + 2:
                continue
            laps.append(rect(u - 1.2, a, u + 1.2, c))
            riv += [circle((u, v), 0.5, 8) for v in np.arange(a + 3.6 if a > b[1] else a + 1.6, c - 1.0, 2.1)]
        j += 1
    e = off(cs, -0.6)
    lap = CrossSection.batch_boolean(laps, OpType.Add) ^ cs
    rv = CrossSection.batch_boolean(riv, OpType.Add) ^ e
    return ext(cs, 0.0, t) + ext(lap, t - 0.01, t + 0.4) + ext(rv, t + 0.39, t + 0.8)


def truss(ze, p, flat, half, t=3.0, tail=0.0):
    """A roof truss cut from plate, printed flat: a queen-post frame with wide members; ``flat`` is half the
    width of its level top. Local u from the ridge, v up from the wall top."""
    top = lambda u: ze + p * (half - abs(u))
    o = poly([(-half, 0), (half, 0), (half, top(half)), (flat, top(flat)), (-flat, top(flat)), (-half, top(half))])
    inner = off(o, -4.0)
    posts = cs_union([rect(sg * 13.0 - 2.0, 0, sg * 13.0 + 2.0, 99) for sg in (-1, 1)] + [bar((sg * 13.0, 3.0), (0, top(flat) - 2.0), 3.2) for sg in (-1, 1)])
    return ext(o - (inner - posts), 0.0, t)


def monitor(L, w=24.0, h=12.4, t=2.0):
    """The ridge ventilator's box: iron posts with louvres between, a star vent in each end; level foot,
    open inside. Along v, centred on u = 0."""
    plan = rect(-w / 2, 0, w / 2, L)
    m = slab(plan - off(plan, -t), 0.0, h)
    m = m + slab(off(plan, 0.6) - off(plan, -t), 0.0, 3.4)
    out = [m]
    for f in facades_of(plan.to_polygons()[0], 0.0):
        if f.L > 50:
            n = int(round(f.L / 12.0))
            for i in range(n + 1):
                u = min(max(f.L * i / n, 0.9), f.L - 0.9)
                out.append(f.place(rise(rect(u - 0.9, 3.0, u + 0.9, h), 0.8)))
            lou = cs_union([rect(f.L * i / n + 1.5, v, f.L * (i + 1) / n - 1.5, v + 1.0) for i in range(n) for v in np.arange(4.4, h - 0.8, 1.8)])
            out.append(f.place(rise(lou, 0.6)))
        else:
            out.append(f.place(rise(star((f.L / 2, h / 2 + 1.6), 4.4, 0.5), 0.8)))
    return many(out)


def tent(L, w=24.0, over=2.4, t=2.0, z0=0.0, end=2.0):
    """The ventilator's roof: a ridged iron cap at 45 degrees with rolled seams, open underneath, a spike at
    each end of the ridge; stands on the box's walls."""
    r = w / 2 + over
    out = poly([(-r, 0.0), (r, 0.0), (r, 0.8), (0.9, r - 0.1), (-0.9, r - 0.1), (-r, 0.8)])
    ins = poly([(-r + t + 0.6, -1), (r - t - 0.6, -1), (r - t - 0.6, 0.0), (0, r - t - 0.6), (-r + t + 0.6, 0.0)])
    P = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    m = M.extrude(out, L + 2 * end).transform(P) - M.extrude(ins, L - 1.0).transform(P).translate([0, end + 0.5, 0])
    rib = poly([(-r - 0.0, 0.0), (r + 0.0, 0.0), (r + 0.3, 0.8), (1.3, r + 0.4), (-1.3, r + 0.4), (-r - 0.3, 0.8)])
    n = int(round((L + 2 * end - 1.2) / 8.0))
    ribs = many([M.extrude(rib, 1.2).transform(P).translate([0, (L + 2 * end - 1.2) * i / n, 0]) for i in range(n + 1)]) - M.extrude(ins, L + 99).transform(P).translate([0, -9, 0])
    roll = box([-1.1, 0, r - 0.8], [1.1, L + 2 * end, r + 0.9])
    m = m + ribs + roll
    for y, sg in ((0.0, -1), (L + 2 * end, 1)):                   # a star on each end
        A = np.array([[-sg * 1.0, 0, 0, 0], [0, 0, sg * 1.0, y], [0, 1.0, 0, 0]])
        m = m + rise(star((0.0, r * 0.42), 4.2, 0.5), 0.8).transform(A)
    return m.translate([0, -end, z0])


# ================================================================== the cupolas' stacks and the small chimney
def cupola_stack(H=54.0, r=6.4):
    """An iron cupola's stack: riveted rings, a charging collar, a spark cap like a basket under a cone."""
    prof = [(0, 0), (r + 1.8, 0), (r + 1.8, 1.4), (r, 3.2)]
    for z in (14.0, 25.0):
        prof += [(r, z), (r + 0.7, z + 0.7), (r + 0.7, z + 2.3), (r, z + 3.0)]
    zc = H - 17.0
    prof += [(r, zc - 1.2), (r + 0.8, zc - 0.4), (r + 0.8, zc + 0.8), (r + 3.6, zc + 3.6), (r + 3.6, zc + 9.4), (r + 4.4, zc + 10.2), (r + 4.4, zc + 11.2), (2.0, H - 0.6), (1.2, H), (0, H)]
    m = M.revolve(poly(prof), 64)
    cuts = [box([r + 2.4, -0.45, zc + 4.2], [r + 9, 0.45, zc + 8.8]).rotate([0, 0, 360 * k / 20]) for k in range(20)]
    riv = []
    for z in (6.0, 12.4, 20.0, 31.0):
        if z < zc - 2.4:
            riv += [M.sphere(0.6, 8).translate([r, 0, z]).rotate([0, 0, 360 * (k + (0.5 if z in (12.4, 31.0) else 0.0)) / 18]) for k in range(18)]
    return m + many(riv) - many(cuts)


def office_stack(w=9.0, d=9.0, H=32.0):
    """The office chimney: sandstone, a corbelled head with two flues sunk in it, long panels down its
    faces. Printed upside down on its flat head; its foot is cut to sit over the roof's ridge."""
    pl = rect(-w / 2, -d / 2, w / 2, d / 2)
    m = slab(pl, 0, H) + many([slab(off(pl, 0.2 * k), H - 7.8 + 0.2 * k, H - 2.6) for k in range(1, 8)]) + slab(off(pl, 1.0), H - 2.61, H)
    m = m + many([slab(off(pl, 0.2 * k), H - 13.6 + 0.2 * k, H - 11.0 - 0.2 * k) for k in range(1, 5)])
    for f in facades_of(pl.to_polygons()[0], 0.0):
        m = m - f.place(ext(rect(2.2, 9.0, f.L - 2.2, H - 15.0) + poly([(2.2, 9.01), (f.L / 2, 9.0 - f.L / 2 + 2.2), (f.L - 2.2, 9.01)]), -0.6, 1.0))
    return m - many([slab(rect(x - 1.5, -2.4, x + 1.5, 2.4), H - 1.6, H + 1) for x in (-2.3, 2.3)])


# ================================================================== the office's iron verge
def verge(half, p, over=3.4, drop=5.2):
    """The office gable's iron verge, one piece printed flat: a rail under the roof's edge with a chain of
    rings tied under it, a star at each foot and a greater one on a plate in the peak, clear of the window. Origin at the ridge's underside. (outline, gold relief)"""
    c = math.hypot(1.0, p)
    f = lambda u, d: (u, -p * abs(u) - d * c)
    e = half + over
    rail = poly([f(-e, -2.4), (0, 2.4 * c), f(e, -2.4), f(e, 2.0), (0, -2.0 * c), f(-e, 2.0)])
    rings, dots = [], []
    n = int(round((e - 12.0) / 5.4))
    for sg in (-1, 1):
        for k in range(n):
            u = sg * (10.6 + (e - 13.0) * (k + 0.5) / n)
            q = f(u, 3.5)
            rings.append(circle(q, 2.3, 20) - circle(q, 0.95, 14))
            dots.append(circle(f(u, 1.0), 0.65, 10))
        rings.append(circle(f(sg * (e - 1.6), 2.6), 1.9, 20))
        dots.append(star(f(sg * (e - 1.6), 2.3), 1.6, 0.5))
    lower = poly([f(-e + 2.6, 5.0), (0, -5.0 * c), f(e - 2.6, 5.0), f(e - 2.6, 5.9), (0, -5.9 * c), f(-e + 2.6, 5.9)])
    gc = (0.0, -4.4)
    cs = rail + cs_union(rings) + lower + poly([(-7.0, -5.0), (0.0, 1.0), (7.0, -5.0), (3.4, -7.4), (-3.4, -7.4)])
    gold = cs_union(dots) + star(gc, 2.9, 0.5)
    return cs, gold


def gear_cs(r, n, tooth=1.5):
    """A gear seen flat: n square-ended teeth, r to the tips."""
    ri = r - tooth
    out = [circle((0, 0), ri, 8 * n)]
    w = math.pi * r / n * 0.9
    for k in range(n):
        out.append(poly([(ri - 0.5, -w * 0.6), (r, -w * 0.4), (r, w * 0.4), (ri - 0.5, w * 0.6)]).rotate(360.0 * k / n))
    return cs_union(out)


# ================================================================== the yard
def crane():
    """The yard's jib crane, a flat frame of timber printed on its side: a mast on a foot, the jib and its
    strut, a hook block hung on a solid fall. Local u along the jib from the mast, v up, foot at v = -5.
    (outline, iron relief)"""
    mast = rect(-3.0, -5.0, 3.0, 60.0)
    jib = bar((-7.0, 54.0), (34.0, 54.0), 4.0, 4) + rect(-7.0, 52.0, 34.0, 56.0)
    strut = bar((1.0, 24.0), (25.0, 53.0), 4.0)
    back = bar((-5.6, 53.0), (-1.4, 39.0), 4.0)
    tie = poly([(-3.0, 61.0), (0.0, 62.0), (27.0, 56.0), (27.0, 54.0), (0.0, 54.0)])
    fall = rect(28.8, 30.0, 32.4, 54.0)
    block = circle((30.6, 31.4), 4.0, 28)
    hook = curve(lambda t: (30.6 + 2.6 * math.cos(t), 24.6 + 2.9 * math.sin(t)), -math.pi * 1.05, math.pi * 0.55, 2.6, 18) + rect(29.0, 26.0, 32.2, 31.0)
    foot = cs_union([bar((sg * 1.0, 13.0), (sg * 7.4, 2.4), 3.4) for sg in (-1, 1)]) + rect(-9.6, 0.0, 9.6, 3.6)
    cs = mast + jib + strut + back + tie + fall + block + hook + foot
    iron = [rect(-3.0, v, 3.0, v + 1.8) for v in (17.0, 34.0, 48.0, 57.6)] + [rect(u, 52.0, u + 1.8, 56.0) for u in (-6.0, 6.0, 20.0, 31.6)]
    iron += [circle((30.6, 31.4), 3.0, 20), circle((30.6, 53.8), 2.6, 20), circle((0.0, 26.0), 1.6, 16), fall ^ rect(0, 36, 99, 51), hook ^ rect(0, 0, 99, 27.0), bar((1.6, 59.6), (25.0, 55.2), 1.2), gear_cs(4.2, 12, 1.0).translate((0.0, 41.0))]
    return cs, cs_union(iron)


def flask_stack(n, w=11.0, d=9.0, h=4.6, seed=0):
    """Moulding flasks (iron boxes) piled one on another, each with its ribs, lugs and pins, on two skids:
    one piece, printed standing."""
    rng = np.random.default_rng(seed + 5)
    out = [box([-w / 2, -d / 2 - 0.6, 0], [-w / 2 + 2.6, d / 2 + 0.6, 1.8]), box([w / 2 - 2.6, -d / 2 - 0.6, 0], [w / 2, d / 2 + 0.6, 1.8]), box([-w / 2, -d / 2, 0], [w / 2, d / 2, 1.8])]
    z = 1.79
    for k in range(n):
        dx, dy = (rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)) if k else (0.0, 0.0)
        b = rect(-w / 2 + dx, -d / 2 + dy, w / 2 + dx, d / 2 + dy)
        m = slab(b, z, z + h)
        for f in facades_of(b.to_polygons()[0], z):
            nn = 3 if f.L > 10 else 2
            m = m + f.place(rise(rect(0, h - 1.0, f.L, h - 0.2) + rect(0, 0, f.L, 0.8) + cs_union([rect(f.L * (i + 0.5) / nn - 0.45, 0.4, f.L * (i + 0.5) / nn + 0.45, h - 0.4) for i in range(nn)]), 0.6))
        for sg in (-1, 1):                                        # the lugs with their pins, sloped underneath
            x = sg * w / 2 + dx
            m = m + M.hull_points([(x - sg * 0.2, y, zz) for y in (dy - 1.3, dy + 1.3) for zz in (z + 0.6, z + 3.4)] + [(x + sg * 1.8, y, zz) for y in (dy - 1.0, dy + 1.0) for zz in (z + 2.4, z + 3.4)])
        out.append(m)
        z += h - 0.01
    top = rect(-w / 2 + 1.0 + dx, -d / 2 + 1.0 + dy, w / 2 - 1.0 + dx, d / 2 - 1.0 + dy)
    m = many(out) - slab(top, z - 1.6, z + 1)                     # the top one open, sand rammed round a mould
    m = m + slab(circle((dx, dy), 2.2, 20) + rect(dx - 3.4, dy - 0.6, dx + 3.4, dy + 0.6), z - 1.61, z - 0.8)
    return m


def bins(L=66.0, W=28.0, h=11.0, t=2.0, n=3):
    """Timber bins, n bays in a row open to the front: plank walls between posts, on a plank floor."""
    m = box([0, 0, 0], [W, L, 1.2])
    b = L / n
    m = m + box([0, 0, 0], [t, L, h])
    for k in range(n + 1):
        y = min(max(k * b - t / 2, 0.0), L - t)
        m = m + M.hull_points([(x, yy, z) for yy in (y, y + t) for x, z in ((0, 0), (W, 0), (W, 5.0), (W * 0.62, h), (0, h))])
    gro = []
    for z in (3.2, 5.4, 7.6, 9.8):
        gro.append(box([-1, -1, z], [0.4, L + 1, z + 0.4]))
        gro += [box([-1, -1, z], [W + 1, 0.4, z + 0.4]), box([-1, L - 0.4, z], [W + 1, L + 1, z + 0.4])]
    m = m - many(gro)
    for k in range(2 * n + 1):
        y = min(max(k * b / 2 - 1.1, 0.0), L - 2.2)
        m = m + box([-1.0, y, 0], [0.5, y + 2.2, h])
    return m


def heap(w, d, h, seed=0, lump=0.0, base=1.0):
    """A heap for a bin: steeper at the back, its foot a flat sheet that drops between the walls."""
    rng = np.random.default_rng(seed + 31)
    n = 22 if lump else 30
    xs, ys = np.linspace(-w / 2, w / 2, n), np.linspace(-d / 2, d / 2, n)
    f = lambda x, y: h * max(0.0, 1.0 - max(0.0, (x + w * 0.22) / (w * 0.72)) ** 1.5) * (0.72 + 0.28 * math.cos(2.4 * y / d + 0.7 * math.sin(x))) + 0.3 * math.sin(1.1 * x) * math.cos(0.9 * y)
    out = [box([-w / 2, -d / 2, 0], [w / 2, d / 2, base])]
    cols = []
    for i in range(n - 1):
        for j in range(n - 1):
            z = [max(base, base + f(x, y)) for x in xs[i:i + 2] for y in ys[j:j + 2]]
            cols.append(M.hull_points([(x, y, 0.2) for x in xs[i:i + 2] for y in ys[j:j + 2]] + [(x, y, zz) for (x, y), zz in zip([(x, y) for x in xs[i:i + 2] for y in ys[j:j + 2]], z)]))
    out += cols
    if lump:
        for _ in range(int(w * d / (lump * lump) * 1.5)):
            x, y = rng.uniform(-w / 2 + lump * 0.6, w / 2 - lump * 0.6), rng.uniform(-d / 2 + lump * 0.6, d / 2 - lump * 0.6)
            r = lump * rng.uniform(0.45, 0.7)
            c = M.hull_points([(r * a, r * b, r * c_) for a, b, c_ in rng.normal(size=(9, 3)) / 1.5])
            out.append(c.translate([x, y, base + f(x, y) + 0.05]))
    m = many(out)
    return m.trim_by_plane([0, 0, 1.0], 0.0) ^ box([-w / 2, -d / 2, 0], [w / 2, d / 2, 99])


def pig_pile(w, d, rows=4, base=1.0):
    """Pig iron stacked crosswise: half-round bars with a notch in the middle of each, on a sheet."""
    out = [box([-w / 2, -d / 2, 0], [w / 2, d / 2, base])]
    z = base - 0.02
    p, h = 2.9, 1.8
    for k in range(rows):
        s = 1.2 * k
        a, b = w - 2 * s, d - 2 * s
        if k % 2 == 0:
            n = int(b / p)
            for i in range(n):
                y = -b / 2 + b * (i + 0.5) / n
                bar_ = M.hull_points([(x, y + e * q, zz) for x in (-a / 2, a / 2) for e, zz in ((1.25, z), (1.25, z + h * 0.5), (0.7, z + h)) for q in (-1, 1)])
                out.append(bar_ - box([-0.4, y - 2, z + h * 0.55], [0.4, y + 2, z + 9]))
        else:
            n = int(a / p)
            for i in range(n):
                x = -a / 2 + a * (i + 0.5) / n
                bar_ = M.hull_points([(x + e * q, y, zz) for y in (-b / 2, b / 2) for e, zz in ((1.25, z), (1.25, z + h * 0.5), (0.7, z + h)) for q in (-1, 1)])
                out.append(bar_ - box([x - 2, -0.4, z + h * 0.55], [x + 2, 0.4, z + 9]))
        out.append(box([-a / 2 + 0.4, -b / 2 + 0.4, z - 0.1], [a / 2 - 0.4, b / 2 - 0.4, z + h * 0.5]))
        z += h - 0.02
    return many(out)


def pallet(cs, h=2.0):
    """A timber skid under castings: planks on three bearers."""
    b = cs.bounds()
    m = slab(cs, 0, h)
    gro = [box([x - 0.2, b[1] - 1, h - 0.4], [x + 0.2, b[3] + 1, h + 1]) for x in np.arange(b[0] + 2.6, b[2] - 1, 2.6)]
    side = []
    for a, c in ((0.18, 0.42), (0.58, 0.82)):
        y0, y1 = b[1] + (b[3] - b[1]) * a, b[1] + (b[3] - b[1]) * c
        side += [box([b[0] - 1, y0, -1], [b[0] + 0.8, y1, 0.8]), box([b[2] - 0.8, y0, -1], [b[2] + 1, y1, 0.8])]
    return m - many(gro + side)


def flywheel(r=8.6, h=2.6, n=6):
    """A flywheel lying down: a round rim, curved spokes, a bossed hub."""
    rim = M.revolve(poly([(r - 2.2, 0), (r, 0), (r, h), (r - 0.4, h + 0.4), (r - 1.8, h + 0.4), (r - 2.2, h)]), 64)
    sp = cs_union([curve(lambda t, a=a: ((1.4 + (r - 2.8) * t) * math.cos(a + 0.35 * math.sin(math.pi * t)), (1.4 + (r - 2.8) * t) * math.sin(a + 0.35 * math.sin(math.pi * t))), 0, 1, 1.4, 12) for a in np.arange(n) * 2 * math.pi / n])
    hub = M.revolve(poly([(0.9, 0), (2.8, 0), (2.8, h + 0.6), (2.2, h + 1.4), (0.9, h + 1.4)]), 32)
    return rim + slab(sp, 0, h * 0.7) + hub


def spur(r=6.0, h=4.4, n=18):
    """A gear lying down, its web sunk, a hub with a keyed bore."""
    g = gear_cs(r, n, 1.2)
    m = slab(g, 0, h) - slab(circle((0, 0), r - 2.4, 40) - circle((0, 0), 2.2, 24), h - 1.2, h + 1) - slab(circle((0, 0), 0.9, 16), 0.8, h + 1)
    return m


def bell(r=5.4, h=10.0):
    """A bell standing on its mouth, with its yoke."""
    pr = [(0, 0), (r, 0), (r, 0.8), (r * 0.86, 2.0), (r * 0.7, 4.2), (r * 0.62, 6.4), (r * 0.5, 7.8), (r * 0.28, 8.8), (0, 9.2)]
    m = M.revolve(poly(pr), 48)
    m = m + M.revolve(poly([(r * 0.6, 2.4), (r * 0.86 + 0.25, 2.4), (r * 0.8 + 0.3, 3.0), (r * 0.6, 3.0)]), 48)
    yoke = M.hull_points([(x, y, z) for x, z in ((-1.6, 8.0), (1.6, 8.0), (1.6, 10.4), (-1.6, 10.4)) for y in (-1.0, 1.0)])
    return m + yoke


def column_casting(L=20.0, r=1.9):
    """A cast column lying in a cradle: fluted shaft, collars and plates; flat underneath."""
    m = M.cylinder(L, r, r, 24).rotate([0, 90, 0])
    for x in (0, 1.6, L * 0.5 - 0.6, L - 2.8, L - 1.2):
        m = m + M.cylinder(1.2, r + 0.6, r + 0.6, 24).rotate([0, 90, 0]).translate([x, 0, 0])
    m = m.translate([0, 0, r])
    foot = M.hull_points([(x, y, z) for x in (0, L) for y, z in ((-r - 0.6, -0.6), (r + 0.6, -0.6), (r * 0.72, r * 0.3), (-r * 0.72, r * 0.3))])
    return (m + foot).trim_by_plane([0, 0, 1.0], 0.0)


def step_pulley(rs=(5.4, 4.2, 3.0), h=2.2):
    pr = [(0, 0)]
    z = 0.0
    for r in rs:
        pr += [(r, z), (r, z + 0.5), (r - 0.35, z + 0.9), (r - 0.35, z + h - 0.7), (r, z + h - 0.3), (r, z + h)]
        z += h
    return M.revolve(poly(pr + [(0, z)]), 40)


# ================================================================== the skip incline
def incline_deck(L, w=10.0, skip=0.62):
    """The hoist's deck, printed flat: a plank way, two rails and the skip on its wheels, half way up.
    (wood below the change, iron above it)"""
    wood = box([0, -w / 2, 0], [L, w / 2, 2.0]) - many([box([x - 0.2, -w, 1.6], [x + 0.2, w, 3]) for x in np.arange(2.4, L, 2.4)])
    rails = many([box([0, sg * 3.1 - 0.5, 1.5], [L - 1.0, sg * 3.1 + 0.5, 3.0]) for sg in (-1, 1)])
    x = L * skip
    tub = M.hull_points([(x + dx, y, z) for y in (-3.9, 3.9) for dx, z in ((-4.4, 3.8), (4.6, 3.8), (5.6, 9.4), (-6.4, 9.4))]) - M.hull_points([(x + dx, y, z) for y in (-2.9, 2.9) for dx, z in ((-3.4, 5.4), (3.6, 5.4), (4.7, 9.9), (-5.5, 9.9))])
    tub = tub + box([x - 4.2, -3.6, 1.5], [x + 4.4, 3.6, 3.81])
    tub = tub + many([M.cylinder(0.8, 1.6, 1.6, 20).rotate([90, 0, 0]).translate([x + dx, sg * 3.6 + 0.4 * (1 + sg) , 3.1]) for sg in (-1, 1) for dx in (-2.6, 2.8)])
    coke = M.hull_points([(x + dx, y, z) for dx, y, z in ((-4.6, -2.6, 7.4), (-4.6, 2.6, 7.4), (4.0, -2.6, 7.4), (4.0, 2.6, 7.4), (-2.6, 0.8, 10.2), (1.8, -0.8, 10.6), (3.0, 1.4, 9.4), (-3.4, -1.4, 9.4))])
    cable = box([x + 4.0, -0.5, 1.5], [L - 1.0, 0.5, 2.8])
    return wood, rails + tub + coke + cable


def incline_side(run, rise_, w=3.2, t=2.6):
    """One side of the hoist's trestle, printed flat: a long triangle of timber with posts and braces, its
    foot rail with tenons for the ground plate. Local u from the low end, v up from the plate."""
    a = math.atan2(rise_, run)
    top = lambda u: rise_ * u / run
    o = poly([(0, 0), (run, 0), (run, rise_)])
    q = w / math.cos(a)
    inner = poly([(w / math.tan(a) + q / math.tan(a) + 1.0, w), (run - w, w), (run - w, top(run - w) - q)])
    posts = []
    us = [run * k for k in (0.3, 0.52, 0.76)]
    for u in us:
        posts.append(rect(u - w / 2, 0, u + w / 2, top(u) - 1.0))
    for u0, u1 in zip(us, us[1:] + [run - w / 2]):
        posts.append(bar((u0, 2.0), (u1, top(u1) * 0.62), w * 0.85))
        posts.append(bar((u0, top(u0) - 2.0), (u1, top(u1) * 0.62 - 0.0), w * 0.85) if top(u0) > 14 else rect(0, 0, 0.1, 0.1))
    cs = (o - inner) + (cs_union(posts) ^ o)
    ten = cs_union([rect(u - 4.0, -1.2, u + 4.0, 0.5) for u in (run * 0.3, run - 8.0)])
    return cs + ten
