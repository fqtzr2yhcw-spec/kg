"""Ornament for a lumber baron's mansion of 1886 (hoarch.buildings.ingersoll): original drawing, a timber man showing off his wood.
Redwood cones and sprays, sword fern and its croziers, trillium, owls, bears' heads, felling axes, the crosscut saw, log ends and rope.

Everything lies in the plane (u to the right, v up), w away from the house. No stroke under 0.8 mm where it stands free, no slot
under 0.42.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, rect, revolve, slab, union
from .desertdeco import _spline, line, main_, open_
from .emporium import both, fit, mir, oval, png, rep, soft, wrap      # plain tools, no ornament
from .ornament import ext
from .storefront import text_cs
from .textile import _insert, band

MIT, RND = JoinType.Miter, JoinType.Round
rad = math.radians


def smooth(cs, r=0.3):
    return cs.offset(r, RND, 2.0, 16).offset(-2 * r, RND, 2.0, 16).offset(r, RND, 2.0, 16)


def grow(cs, d, seg=16):
    return cs.offset(d, RND, 2.0, seg)


def arc(c, r, a0, a1, n=24, ry=None):
    t = np.radians(np.linspace(a0, a1, n))
    return np.c_[c[0] + r * np.cos(t), c[1] + (ry or r) * np.sin(t)]


# ------------------------------------------------------------------ what grows
def cone(c, h=5.0, w=None, ang=90.0, stem=True):
    """A redwood cone, its tip at ``ang``: a fat egg cut by two turning sets of furrows into scales. ``c`` its middle."""
    w = w or 0.80 * h
    t = np.linspace(0, 2 * math.pi, 41)[:-1]
    egg = poly(np.c_[(h / 2) * np.cos(t), (w / 2) * np.sin(t) * (1 - 0.14 * np.cos(t))])
    p = max(1.55, h * 0.27)
    g = cs_union([line([(k * p - 9 * s, -9), (k * p + 9 * s, 9)], 0.42, False) for s in (0.80, -0.80) for k in np.arange(-8, 9) + 0.5])
    e = open_(egg - (g ^ egg.offset(-0.5, RND, 2.0, 24)), 0.2)
    if stem:
        e = e + rect(-h / 2 - 1.1, -0.45, -h / 2 + 0.35, 0.45)
    return e.rotate(ang).translate(c)


def frond(pts, w, p=1.62, hw=0.44, tip=True, side=(1, -1), lean=52.0, taper=0.8):
    """A sword-fern frond along a curve: a rib, narrow leaflets by pairs, longest a third of the way up."""
    P = _spline(np.array(pts, float), 14)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    L = s[-1]
    out = [band(P[::4] if len(P) > 12 else P, (0.5, 0.46, 0.40), 3)]
    for a in np.arange(0.9, L - 0.6, p):
        x, y = np.interp(a, s, P[:, 0]), np.interp(a, s, P[:, 1])
        x1, y1 = np.interp(min(a + 0.3, L), s, P[:, 0]), np.interp(min(a + 0.3, L), s, P[:, 1])
        x0, y0 = np.interp(max(a - 0.3, 0), s, P[:, 0]), np.interp(max(a - 0.3, 0), s, P[:, 1])
        th = math.atan2(y1 - y0, x1 - x0)
        f = a / L
        l = w / 2 * (min(1.0, 0.62 + 1.3 * f) if f < 0.3 else 1 - taper * ((f - 0.3) / 0.7) ** 1.3)
        for e in side:
            q = th + e * rad(lean)
            tipp = (x + l * math.cos(q), y + l * math.sin(q))
            if l > 0.75:
                out.append(CS.batch_hull([circle((x, y), hw * 0.9, 10), circle(tipp, hw * 0.72, 10)]))
    if tip:
        out.append(circle(tuple(P[-1]), 0.5, 12))
    return cs_union(out)


def crozier(c, r, a0=0.0, turn=1, hw=0.52, turns=1.12, tail=()):
    """A fern's rolled head round ``c``: it comes in at the bearing ``a0``; ``tail``: points the stalk runs back through."""
    t = np.linspace(0, 1, 26)
    a = rad(a0) + turn * t * turns * 2 * math.pi
    q = r * (1 - 0.74 * t ** 0.9)
    S = np.c_[c[0] + q * np.cos(a), c[1] + q * np.sin(a)]
    P = np.vstack([np.array(tail, float), S[::3]]) if len(tail) else S[::2]
    return band(P, (hw * 1.06, hw, hw * 0.82), 4) + circle(tuple(S[-1]), hw * 1.2, 14)


def petal(p, ang, L, w):
    """A petal with a drawn-out point."""
    t = np.linspace(0, 1, 13)
    y = w / 2 * np.sin(math.pi * np.clip(t * 1.04, 0, 1) ** 0.82) ** 0.86 * (1 - 0.18 * t)
    y[0], y[-1] = 0.12 * w, 0.28
    return poly(np.vstack([np.c_[L * t, y], np.c_[L * t, -y][::-1]])).rotate(ang).translate(p)


def trillium(c, s=3.4, turn=0.0, veins=True):
    """Three broad pointed petals over three narrow sepals, a ring of stamens at the heart."""
    pe = cs_union([petal(c, 90 + turn + a, s, 0.80 * s) for a in (0, 120, 240)])
    if veins and s >= 3.0:
        pe = pe - cs_union([line([(c[0] + r0 * math.cos(b), c[1] + r0 * math.sin(b)), (c[0] + r1 * math.cos(b), c[1] + r1 * math.sin(b))], 0.42)
                            for b in (rad(90 + turn + a) for a in (0, 120, 240)) for r0, r1 in ((0.42 * s, 0.68 * s),)])
    se = cs_union([petal(c, 30 + turn + a, 0.98 * s, 0.34 * s) for a in (0, 120, 240)])
    return (se - grow(pe, 0.42)) + pe + circle(c, 0.17 * s, 16)


def spray(p, ang, L, w=3.2, bend=0.0, drop=None):
    """A redwood spray: flat needles on both sides of a twig; ``drop``: a cone hung from its end."""
    a = np.radians(ang + bend * np.linspace(0, 1, 6))
    P = np.array(p, float) + np.vstack([[0, 0], np.cumsum(np.c_[np.cos(a), np.sin(a)][:-1], 0)]) * (L / 5)
    m = frond(P, w, 1.62, 0.44, lean=38.0, taper=0.55)
    if drop:
        x, y = P[-1]
        m = (m - grow(cone((x, y - drop * 0.62), drop, ang=-90, stem=False), 0.42)) + cone((x, y - drop * 0.62), drop, ang=-90)
    return m


# ------------------------------------------------------------------ who lives there: relief in layers [(shape, height above the ground)]
def owl(c, h=8.0, perch=True):
    """An owl on a branch, looking at you."""
    k = h / 8.0
    P = lambda pts: poly([(c[0] + x * k, c[1] + y * k) for x, y in pts])
    R = lambda x, y, r, n=20: circle((c[0] + x * k, c[1] + y * k), r * k, n)
    half = [(0, 6.7), (0.9, 6.85), (2.0, 8.1), (2.45, 7.2), (2.55, 5.6), (2.35, 4.7), (2.75, 3.6), (2.65, 2.0), (1.9, 0.9), (1.2, 0.3), (0.6, -0.9), (0, -1.0)]
    body = smooth(P(half + [(-x, y) for x, y in half[::-1]]), 0.2)
    wing = both(P([(1.55, 4.0), (2.75, 3.9), (2.75, 1.6), (1.75, 0.6), (1.35, 2.2)]).translate((-c[0], 0))).translate((c[0], 0))
    ticks = cs_union([line([(c[0] + (x - 0.55) * k, c[1] + (y + 0.4) * k), (c[0] + x * k, c[1] + y * k), (c[0] + (x + 0.55) * k, c[1] + (y + 0.4) * k)], 0.42, False) for x, y in ((0, 3.2), (-0.62, 2.1), (0.62, 2.1), (0, 1.0))])
    eyes = R(-1.13, 5.75, 1.18) + R(1.13, 5.75, 1.18)
    pup = R(-1.05, 5.7, 0.52, 14) + R(1.05, 5.7, 0.52, 14)
    beak = P([(-0.55, 5.2), (0.55, 5.2), (0, 3.9)])
    out = [(body - ticks, 0.6), ((wing - ticks) ^ body, 1.0), ((eyes - pup) + beak, 1.0)]
    if perch:
        out.append((smooth(P([(-4.6, 0.75), (4.6, 1.15), (4.5, 0.15), (-4.7, -0.3)]) - body, 0.2) + cs_union([rect(c[0] + x * k - 0.45, c[1] - 0.1 * k, c[0] + x * k + 0.45, c[1] + 1.0 * k) for x in (-1.0, 1.0)]), 0.8))
    return out


def owl_flight(c, w=20.0):
    """The same owl with its wings spread, head at ``c``."""
    k = w / 20.0
    P = lambda pts: poly([(x * k, y * k) for x, y in pts])
    f = [P([(1.4, 1.8), (4.2, 3.3), (7.4, 3.4), (9.9, 1.8), (9.2, 0.4), (7.0, 1.4), (4.2, 1.2), (1.6, -0.4)])]
    for x0, y0, x1, y1 in ((9.2, 1.3, 8.9, -1.6), (7.7, 1.8, 7.0, -2.6), (6.2, 1.8, 5.2, -3.3), (4.7, 1.6, 3.6, -3.7), (3.2, 1.0, 2.2, -3.8)):
        f.append(CS.batch_hull([circle((x0 * k, y0 * k), 0.62, 12), circle((x1 * k, y1 * k), 0.55, 12)]))
    wing = both(cs_union(f))
    body = P([(0, 1.6), (1.9, 1.0), (1.7, -2.6), (0.9, -4.6), (1.4, -6.4), (-1.4, -6.4), (-0.9, -4.6), (-1.7, -2.6), (-1.9, 1.0)])
    hd = P([(-2.1, 3.9), (-2.3, 1.2), (-1.2, 0.1), (1.2, 0.1), (2.3, 1.2), (2.1, 3.9), (0.8, 3.0), (-0.8, 3.0)])
    eyes = both(circle((1.05 * k, 1.9 * k), 1.0 * k, 18))
    pup = both(circle((1.0 * k, 1.85 * k), 0.46 * k, 14))
    tick = cs_union([line([(-0.7 * k, y * k + 0.4), (0, y * k), (0.7 * k, y * k + 0.4)], 0.42, False) for y in (-1.2, -2.4, -5.2)])
    g = lambda s: s.translate(c)
    return [(g(wing), 0.6), (g(body - tick), 1.0), (g(hd), 1.0), (g(eyes - pup), 1.4), (g(P([(-0.5, 1.4), (0.5, 1.4), (0, 0.1)])), 1.6)]


def bear(c, w=8.0):
    """A bear's head, full face."""
    k = w / 8.0
    t = np.linspace(0, 2 * math.pi, 49)[:-1]
    r = 3.45 * k * (1 + 0.035 * np.sign(np.sin(9 * t + 1.2)) * (np.sin(t) < 0.25))
    head = smooth(poly(np.c_[r * 1.05 * np.cos(t), r * 0.98 * np.sin(t)]), 0.25).translate(c)
    G = lambda s: s.translate(c)
    ears = G(both(circle((2.6 * k, 2.55 * k), 1.35 * k, 20)))
    earh = G(both(circle((2.65 * k, 2.65 * k), 0.58 * k, 14)))
    muz = G(oval(1.95 * k, 1.6 * k, (0, -1.15 * k), 28))
    brow = G(both(line([(0.55 * k, 1.0 * k), (2.3 * k, 1.75 * k)], 0.8)))
    eye = G(both(circle((1.4 * k, 0.55 * k), max(0.42, 0.4 * k), 12)))
    nose = G(smooth(poly([(-0.95 * k, -0.25 * k), (0.95 * k, -0.25 * k), (0.35 * k, -1.15 * k), (-0.35 * k, -1.15 * k)]), 0.15))
    mouth = G(line([(-0.95 * k, -2.15 * k), (0, -1.75 * k), (0.95 * k, -2.15 * k)], 0.42, False) + rect(-0.21, -1.8 * k, 0.21, -1.0 * k))
    return [(head + ears - earh - eye, 0.8), (brow + (muz - mouth), 1.2), (nose, 1.6)]


# ------------------------------------------------------------------ what he works with
def axe(L=11.0, head=3.6):
    """A felling axe standing on its helve, the bit to the left; its foot at (0, 0)."""
    h = band([(0.5, 0.0), (0.1, 0.22 * L), (0.25, 0.6 * L), (0.0, L)], (0.68, 0.46, 0.46, 0.5), 6)
    y = L - 1.6
    b = poly([(0.9, y + 1.0), (0.9, y - 0.9), (-0.7, y - 0.8), (-head * 0.86, y - 1.9), (-head, y - 0.7), (-head, y + 0.9), (-head * 0.8, y + 1.7), (-0.7, y + 0.95)])
    return h + smooth(b, 0.15)


def axes(c, L=11.0, ang=38.0, head=3.6):
    """Two of them crossed, one over the other."""
    a = axe(L, head).translate((0, -0.42 * L)).rotate(-ang)
    b = mir(axe(L, head)).translate((0, -0.42 * L)).rotate(ang)
    return ((b - grow(a, 0.42)) + a).translate(c)


def crosscut(L=20.0, h=2.6, sag=1.6, p=2.3):
    """A two-man crosscut saw, its teeth down, a grip at each end; the middle of the back at (0, 0)."""
    n = max(4, 2 * round(L / p / 2))
    q = L / n
    x = np.linspace(-L / 2, L / 2, 31)
    y = lambda x: -sag * (1 - (2 * np.asarray(x) / L) ** 2)
    m = poly(np.vstack([np.c_[x, y(x) - h + 1.2], np.c_[x, np.zeros(31)][::-1]]))
    for k in range(n):
        a = -L / 2 + q * (k + 0.5)
        m = m + poly([(a - q * 0.44, float(y(a)) - h + 1.3), (a + q * 0.44, float(y(a)) - h + 1.3), (a + 0.18, float(y(a)) - h - 0.25), (a - 0.18, float(y(a)) - h - 0.25)])
    g = both(CS.batch_hull([circle((L / 2 + 0.4, -0.4), 0.62, 14), circle((L / 2 + 0.9, 2.6), 0.56, 14)]) + rect(L / 2 - 0.6, -h * 0.5 - 0.3, L / 2 + 0.7, 0.0))
    return m + g


def logend(c, r=1.7, rings=True):
    """The sawn end of a log: bark, a ring, the heart."""
    m = circle(c, r, 28)
    if rings and r > 1.55:
        m = m - (circle(c, r - 0.62, 24) - circle(c, r - 1.06, 24))
    return m


def rope(L, h, p=2.1):
    """A laid rope: fat strands that lean and swell."""
    def f(q):
        s = _spline(np.array([(-0.62 * h, 0.0), (-0.18 * h, 0.22 * h), (0.18 * h, 0.78 * h), (0.62 * h, h)]), 5)
        return band(s, (0.30, (q - 0.44) * 0.44, (q - 0.44) * 0.44, 0.30), 2)
    n, q = fit(L, p)
    return open_(cs_union([f(q).translate((q * (k + 0.5), 0)) for k in range(-1, n + 1)]) ^ rect(0, 0, L, h), 0.24)


# ------------------------------------------------------------------ running ornament (L long, h high, foot at 0)
def fiddleheads(L, h, p=10.6):
    """Over the first floor: croziers back to back out of one root, a leaf standing between."""
    def f(q):
        r = h * 0.40
        x = q / 2 - r - 0.55
        s = crozier((x, h - r - 0.06), r, 180, -1, 0.50, 1.02, tail=[(0.25, 0.35), (x - r - 0.05, h * 0.34)])
        lf = petal((0, h * 0.30), 90, h * 0.70, h * 0.40)
        return both(s) + lf + rect(-q / 2, 0, q / 2, 0.62) + both(petal((q / 2, 0.3), 104, h * 0.34, 1.3))
    return open_(rep(f, L, h, p), 0.26)


def conesprays(L, h, p=15.0):
    """Under the eave: a cone hanging from two sprays that spread either way."""
    def f(q):
        x = q / 2 - 0.5
        a = frond([(1.1, h - 1.0), (x * 0.5, h * 0.62), (x, h * 0.30)], h * 0.74, 1.62, 0.44, lean=40.0, taper=0.6)
        k = cone((0, h * 0.44), h * 0.80, h * 0.62, -90, False)
        return (both(a) - grow(k, 0.42)) + k
    return open_(rep(f, L, h, p), 0.24)


def sawteeth(L, h, p=6.6):
    """A crosscut blade hung under a shelf: four cutters by twos, a round gullet between."""
    def f(q):
        t = lambda x, w, d: poly([(x - 0.22, d), (x + 0.22, d), (x + w / 2, h * 0.45), (x - w / 2, h * 0.45)])
        c = rect(-q / 2, h * 0.40, q / 2, h) + both(t(q * 0.36, q * 0.21, 0.0) + t(q * 0.155, q * 0.19, 0.0))
        return c - both(circle((q / 2, h * 0.40), 0.52, 14)) - circle((0, h * 0.42), 0.46, 14)
    return open_(rep(f, L, h, p), 0.2)


def wedges(L, h, p=4.6):
    """Falling wedges, driven up and down by turns."""
    def f(q):
        w = q * 0.42
        a = poly([(-w * 0.5, 0), (w * 0.5, 0), (w * 0.24, h), (-w * 0.24, h)])
        b = poly([(q / 2 - w * 0.24, 0), (q / 2 + w * 0.24, 0), (q / 2 + w * 0.5, h), (q / 2 - w * 0.5, h)])
        return a + b + b.translate((-q, 0))
    return open_(rep(f, L, h, p), 0.26)


def lumber(L, h, p=3.4):
    """The ends of boards in a sticked pile, broken joint."""
    q = h / 2
    n, u = fit(L, p)
    out = [rect(u * k + 0.22, 0, u * (k + 1) - 0.22, q - 0.22) for k in range(n)] + [rect(u * (k - 0.5) + 0.22, q + 0.1, u * (k + 0.5) - 0.22, h) for k in range(n + 1)]
    return cs_union(out) ^ rect(0, 0, L, h)


# ------------------------------------------------------------------ sidings: strips (from, to, how far out), up a wall
def lap(a, b, courses):
    out, z, i = [], a, 0
    while z < b - 0.05:
        for f, t, d in courses[i % len(courses)]:
            if z + f < b - 1e-6:
                out.append((round(z + f, 3), round(min(z + t, b), 3), d))
        z += courses[i % len(courses)][-1][1]
        i += 1
    return out


# first floor: a broad board, then three reeds; second floor: lapped boards with a rolled lower edge; the tower: boards with a sawn
# edge (see ``sawedge``); kitchen: boards let in flush
SKIN = {1: lambda a, b: lap(a, b, [[(0.0, 2.2, 0.45), (2.2, 2.4, 0.0), (2.4, 2.8, 0.45), (2.8, 3.0, 0.0), (3.0, 3.4, 0.45), (3.4, 3.6, 0.0)]]),
        2: lambda a, b: lap(a, b, [[(0.0, 0.2, 0.40), (0.2, 0.6, 0.60), (0.6, 0.8, 0.40), (0.8, 1.2, 0.0), (1.2, 1.6, 0.12), (1.6, 2.4, 0.26)]]),
        3: lambda a, b: lap(a, b, [[(0.0, 1.0, 0.50), (1.0, 1.6, 0.36), (1.6, 2.2, 0.22), (2.2, 3.0, 0.08)]]),
        4: lambda a, b: lap(a, b, [[(0.0, 1.6, 0.42), (1.6, 1.8, 0.0)]])}


# ------------------------------------------------------------------ windows: a dark light, cream sashes, a cream frame; every storey its own
CAS = 0.8


def _ring(op, out):
    return out - op.offset(-0.35, MIT, 4.0)


def rope_arc(c, r, h, a0, a1, p=2.2):
    """A laid rope bent round an arch: ``r`` its inner edge, ``h`` its thickness."""
    n = max(3, round(rad(abs(a1 - a0)) * (r + h / 2) / p))
    da = (a1 - a0) / n
    out = []
    for k in range(n):
        a = a0 + da * (k + 0.5)
        P = [(c[0] + q * math.cos(rad(a + e * da)), c[1] + q * math.sin(rad(a + e * da))) for q, e in ((r, -0.62), (r + 0.25 * h, -0.2), (r + 0.75 * h, 0.2), (r + h, 0.62))]
        out.append(band(P, (0.30, (p - 0.44) * 0.42, (p - 0.44) * 0.42, 0.30), 4))
    rg = circle(c, r + h, 72) - circle(c, r, 72)
    return open_(cs_union(out) ^ rg, 0.22)


def flat_head(w, h, rx=3.0, ry=2.2, n=9):
    """An opening with the porch's flat arch: level in the middle, turned down at the corners."""
    t = np.linspace(0, math.pi / 2, n)
    r = np.c_[w / 2 - rx + rx * np.cos(t), h - ry + ry * np.sin(t)]
    return poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], r, (r * (-1, 1))[::-1]]))


def shouldered(w, h, r=1.7):
    """A square head with a hollow bitten out of either corner."""
    return rect(-w / 2, 0, w / 2, h) - both(circle((w / 2, h), r, 28))


def round_head(w, h, x=0.0):
    r = w / 2
    return (rect(-r, 0, r, h - r) + circle((0, h - r), r, 44)).translate((x, 0))


def _wish(w, h, m):
    """The upper sash: a stalk that parts into two boughs."""
    return rect(-99, m - 0.5, 99, m + 0.5) + rect(-0.38, m, 0.38, m + (h - m) * 0.42) + both(band([(0.0, m + (h - m) * 0.38), (w * 0.14, m + (h - m) * 0.62), (w * 0.33, m + (h - m) * 0.84), (w * 0.52, h + 0.2)], 0.38, 6))


def win_a(w=9.6, h=21.4, bay=False):
    """The first floor: a flat-arched light whose upper sash is a forked bough; two fern fronds droop from a cone over the frame."""
    W = w / 2
    op = flat_head(w, h)
    m = h * 0.54
    bars = _wish(w, h, m)
    out = rect(-W - 1.5, 0, W + 1.5, h + 1.9)
    reed = both(rect(W + 0.55, 1.2, W + 1.2, h - 1.0))
    sill = rect(-W - (1.5 if bay else 2.4), -1.6, W + (1.5 if bay else 2.4), 0.0)
    if bay:
        cap = rect(-W - 1.5, h + 1.4, W + 1.5, h + 2.4)
        return _insert(op, bars, [(_ring(op, out), 0.0, CAS), (reed, 0.79, 1.4), (cap, 0.0, 1.6), (sill, 0.0, 1.6)], cs_union([out, sill, cap]))
    fr = both(frond([(0.9, h + 4.2), (W * 0.62, h + 4.3), (W + 1.5, h + 1.4), (W + 2.4, h - 3.4), (W + 1.9, h - 8.4)], 4.8, 1.7, 0.46, lean=48.0, taper=0.62))
    k = cone((0, h + 5.0), 6.4, 5.0)
    egg = grow(k, 1.0).offset(-0.75, RND, 2.0, 24)
    back = smooth(grow(fr, 0.75) + grow(egg, 0.5) + rect(-W - 1.0, h, W + 1.0, h + 3.6), 0.5).offset(-0.1)
    back = cs_union([poly(q) for q in back.to_polygons() if poly(q).area() > 0])                    # (no pin holes)
    fr = fr - grow(egg, 0.42)
    ap = sawteeth(2 * W + 2.4, 2.9, 5.2).translate((-W - 1.2, -4.4))
    seat = cs_union([out, back - op, sill, ap])
    return _insert(op, bars, [(_ring(op, out + back), 0.0, CAS), (reed - grow(fr, 0.4), 0.79, 1.4), (fr - op.offset(-0.3), 0.79, 1.6), (egg, 0.79, 1.4), (k, 1.39, 2.2), (sill, 0.0, 1.8), (ap, 0.0, 1.2)], seat)


def win_b(w=8.8, h=18.2, bay=False):
    """The second floor: hollow corners, small lights over one big one, an ogee hood over a trillium, croziers under the sill."""
    W = w / 2
    op = shouldered(w, h)
    m = h * 0.60
    q = (w - 1.9) / 3
    bars = rect(-99, m - 0.5, 99, m + 0.5) + (rect(-0.36, m, 0.36, h) if bay else both(rect(q / 2 - 0.06, m, q / 2 + 0.6, h)))
    if bay:
        out = rect(-W - 1.5, 0, W + 1.5, h + 2.2)
        cap = poly([(-W - 1.5, h + 1.6), (W + 1.5, h + 1.6), (W + 1.5, h + 2.4), (0, h + 3.8), (-W - 1.5, h + 2.4)])
        sill = rect(-W - 1.5, -1.6, W + 1.5, 0.0)
        return _insert(op, bars, [(_ring(op, out), 0.0, CAS), (both(rect(W + 0.55, 0.8, W + 1.2, h)), 0.79, 1.4), (cap, 0.0, 1.6), (sill, 0.0, 1.6)], cs_union([out, sill, cap]))
    x = np.linspace(-1, 1, 41)
    y = h + 1.5 + 5.2 * (0.52 * np.cos(math.pi * x / 2) ** 2 + 0.48 * np.maximum(1 - np.abs(x) * 1.25, 0) ** 1.6)
    X = x * (W + 2.3)
    tym = poly(np.vstack([[(-W - 2.3, h - 0.6), (W + 2.3, h - 0.6)], np.c_[X, y][::-1]])) + rect(-W - 1, h - 2.4, W + 1, h)
    og = band(np.c_[X, y][::3], 0.72, 2)
    tail = both(circle((W + 2.0, h + 1.0), 1.15, 22))
    jamb = both(poly([(W, 0.0), (W + 2.9, 0.0), (W + 2.1, 2.4), (W + 1.45, 5.4), (W + 1.45, h), (W, h)]))
    leafs = both(petal((W + 1.0, 0.7), 84, 6.8, 1.9)) + both(petal((W + 0.85, 8.2), 90, h - 9.2, 1.15))
    tr = trillium((0, h + 2.9), 3.0, 0.0, False)
    fin = petal((0, h + 6.2), 90, 2.6, 1.9)
    sill = rect(-W - 3.2, -1.5, W + 3.2, 0.0)
    cr = both(crozier((W - 0.4, -3.1), 1.55, 90, 1, 0.5, 1.0, tail=[(-0.4, -2.0), (W - 2.2, -1.9)])) + circle((0, -2.6), 1.0, 18)
    seat = cs_union([tym, og, tail, jamb, fin, sill, grow(cr, 0.3)])
    return _insert(op, bars, [((tym + jamb) - op.offset(-0.35, MIT, 4.0), 0.0, CAS), (og, 0.0, 1.8), (tail, 0.0, 2.2), (leafs, 0.79, 1.5), (tr ^ tym, 0.79, 1.5), (fin, 0.0, 1.6), (sill, 0.0, 1.8), (grow(cr, 0.3), 0.0, 0.6), (cr, 0.59, 1.4)], seat)


def win_tower(w=14.8, h=25.6, crest=True, apron=True):
    """The tower: one great arched light with two lancets and a wheel in its lead, sawn log ends round the arch, an owl on the crown,
    the crosscut saw hung under the sill."""
    r = w / 2
    c = (0.0, h - r)
    op = round_head(w, h)
    r2 = r / 2 + 0.1
    y2 = c[1] - 0.9
    lan = both(circle((r / 2, y2), r2 + 0.40, 32) - circle((r / 2, y2), r2 - 0.40, 32)) ^ rect(-r, y2, r, h)
    whl = circle((0, c[1] + r * 0.50), 2.75, 32) - circle((0, c[1] + r * 0.50), 1.9, 32) - rect(0, 0, 0, 0)
    bars = lan + whl + rect(-0.5, 0, 0.5, y2 + 1.0) + rect(-r, h * 0.33 - 0.5, r, h * 0.33 + 0.5) + both(rect(r / 2 - 0.34, h * 0.33, r / 2 + 0.34, y2 + r2))
    out = grow(op, 3.1, 48) ^ rect(-99, 0, 99, 99)
    n = 9
    logs = cs_union([logend((c[0] + (r + 1.72) * math.cos(t), c[1] + (r + 1.72) * math.sin(t)), 1.32, False) for t in np.radians(np.linspace(0, 180, n)) if not (crest and abs(t - math.pi / 2) < 0.1)]
                    + [logend((s * (r + 1.72), y), 1.32, False) for s in (1, -1) for y in np.arange(c[1] - 3.05, 1.4, -3.05)])
    hearts = cs_union([circle((c[0] + (r + 1.72) * math.cos(t), c[1] + (r + 1.72) * math.sin(t)), 0.5, 12) for t in np.radians(np.linspace(0, 180, n))]
                      + [circle((s * (r + 1.72), y), 0.5, 12) for s in (1, -1) for y in np.arange(c[1] - 3.05, 1.4, -3.05)])
    sill = rect(-r - 3.9, -1.6, r + 3.9, 0)
    sw = crosscut(w + 2.6, 2.4, 1.0, 2.5).translate((0, -1.5)) ^ rect(-99, -9, 99, -1.4)
    f = [(_ring(op, out), 0.0, CAS), (logs - hearts, 0.79, 1.6), (sill, 0.0, 2.0)] + ([(sw, 0.0, 1.2)] if apron else [])
    seat = [out, sill] + ([sw] if apron else [])
    if crest:
        o = owl((0, h + 2.7), 7.2)
        sil = smooth(grow(cs_union([a for a, _ in o]), 0.35), 0.4)
        f += [(sil, 0.0, 0.8)] + [(a, 0.79, 0.8 + q) for a, q in o]
        seat.append(sil)
    return _insert(op, bars, f, cs_union(seat))


def win_triple(k, w=7.0, side=4.2, h=17.4, gap=2.0):
    """Three lights together. ``k`` 1: under the porch, fiddleheads over it; 2: upstairs, a bear's head between two boughs."""
    Ls = [(-w / 2 - gap - side, -w / 2 - gap), (-w / 2, w / 2), (w / 2 + gap, w / 2 + gap + side)]
    W = Ls[-1][1]
    mk = (lambda a: flat_head(a, h, min(2.6, a / 2 - 0.4), 1.9)) if k == 1 else (lambda a: shouldered(a, h, 1.45))
    op = cs_union([mk(b - a).translate(((a + b) / 2, 0)) for a, b in Ls])
    m = h * (0.54 if k == 1 else 0.60)
    bars = rect(-99, m - 0.5, 99, m + 0.5)
    if k == 1:
        bars = bars + (_wish(w, h, m) ^ rect(-w / 2, 0, w / 2, h))
    else:
        bars = bars + (rect(-0.36, m, 0.36, h))
    out = rect(-W - 1.6, 0, W + 1.6, h + (4.6 if k == 1 else 1.8))
    jam = cs_union([rect(x - 0.36, 0.8, x + 0.36, h - 0.6) for x in (-W - 0.85, -w / 2 - gap / 2, w / 2 + gap / 2, W + 0.85)])
    sill = rect(-W - 1.7, -1.6, W + 1.7, 0.0)
    f = [(_ring(op, out), 0.0, CAS), (jam, 0.79, 1.5), (sill, 0.0, 1.8)]
    seat = [out, sill]
    if k == 1:
        sh = rect(-W - 1.7, h + 4.4, W + 1.7, h + 5.4)
        f += [(fiddleheads(2 * W + 2.2, 3.6, 8.2).translate((-W - 1.1, h + 0.7)), 0.79, 1.4), (sh, 0.0, 2.0)]
        seat.append(sh)
    else:
        b = bear((0, h + 4.9), 7.4)
        sp = both(spray((3.6, h + 3.2), 14, W - 1.9, 3.6, -34))
        bk = smooth(grow(sp + cs_union([a for a, _ in b]), 0.55), 0.5) ^ rect(-W - 1.6, 0, W + 1.6, 99) + rect(-W - 1.7, h + 0.6, W + 1.7, h + 1.8)
        bk = cs_union([poly(q) for q in bk.to_polygons() if poly(q).area() > 0])
        f += [(bk, 0.0, 0.8), (rect(-W - 1.7, h + 0.8, W + 1.7, h + 1.8) - grow(b[0][0], 0.42), 0.0, 1.6), (sp - grow(b[0][0], 0.42), 0.79, 1.5)] + [(a, 0.79, 0.8 + q) for a, q in b]
        seat.append(bk)
        ap = cs_union([petal((x, -1.4), -90, 2.9, 2.0) for x in np.linspace(-W + 0.4, W - 0.4, 7)])
        f.append((ap, 0.0, 1.2))
        seat.append(ap)
    s = _insert(op, bars, f, cs_union(seat))
    b = op.bounds()
    s["cut"] = rect(*b)
    return s


def win_arcade(w=6.4, h=17.4, gap=2.3):
    """The tower over the porch: three round-headed lights between roped colonnettes, a cone in either spandrel."""
    xs = (-w - gap, 0.0, w + gap)
    W = 1.5 * w + gap
    op = cs_union([round_head(w, h, x) for x in xs])
    c = h - w / 2
    bars = rect(-99, h * 0.46 - 0.5, 99, h * 0.46 + 0.5) + cs_union([rect(x - 0.36, h * 0.46, x + 0.36, h) for x in xs])
    out = rect(-W - 2.2, 0, W + 2.2, c) + cs_union([circle((x, c), w / 2 + 2.3, 48) for x in xs]) ^ rect(-W - 2.2, 0, W + 2.2, h + 2.4)
    cols = cs_union([rope(c - 3.0, 1.5, 2.0).rotate(90).translate((x + 0.75, 1.6)) for x in (-w / 2 - gap / 2, w / 2 + gap / 2, -W - 1.15, W + 1.15)])
    caps = cs_union([rect(x - 1.15, y, x + 1.15, y + 1.2) for x in (-w / 2 - gap / 2, w / 2 + gap / 2, -W - 1.05, W + 1.05) for y in (0.0, c - 1.4)])
    arch = cs_union([(circle((x, c), w / 2 + 1.55, 44) - circle((x, c), w / 2 + 0.55, 44)) for x in xs]) ^ rect(-W - 2, c - 0.2, W + 2, 99)
    kn = cs_union([cone((x, h + 0.9), 4.4, 3.4, -90, False) for x in (-(w + gap) / 2, (w + gap) / 2)])
    kb = smooth(grow(kn, 0.7), 0.3)
    sill = rect(-W - 3.0, -1.6, W + 3.0, 0)
    s = _insert(op, bars, [(_ring(op, out + kb), 0.0, CAS), (arch - grow(kn, 0.4), 0.79, 1.6), (cols, 0.79, 1.5), (caps, 0.79, 1.8), (kn, 0.79, 2.0), (sill, 0.0, 1.8)], cs_union([out, kb, sill]))
    return s


def win_kitchen(w=8.4, h=15.4):
    """The kitchen's: four lights, a lintel with a sawn edge and a wedge driven into it."""
    W = w / 2
    op = rect(-W, 0, W, h)
    bars = rect(-99, h / 2 - 0.5, 99, h / 2 + 0.5) + rect(-0.36, 0, 0.36, h)
    out = rect(-W - 1.4, 0, W + 1.4, h + 3.4)
    lin = rect(-W - 2.0, h + 1.5, W + 2.0, h + 3.4) + rep(lambda q: poly([(-q / 2, 2), (0, 0.1), (q / 2, 2)]), 2 * W + 4.0, 2, 1.95).translate((-W - 2.0, h + 0.45))
    wd = poly([(-0.75, h + 0.4), (0.75, h + 0.4), (1.5, h + 4.4), (-1.5, h + 4.4)])
    sill = rect(-W - 2.0, -1.5, W + 2.0, 0)
    return _insert(op, bars, [(_ring(op, out), 0.0, CAS), (both(rect(W + 0.5, 0.0, W + 1.1, h)), 0.79, 1.2), (lin - grow(wd, 0.4), 0.79, 1.5), (wd, 0.0, 1.8), (sill, 0.0, 1.6)], cs_union([out, lin, wd, sill]))


def win_gable(k):
    """In the gables. 1, 3: two round-headed lights; 2: one wide one with a fan in its head, over the balcony."""
    if k == 2:
        w, h = 9.8, 14.2
        op = round_head(w, h)
        c = h - w / 2
        bars = rect(-99, c - 0.9, 99, c + 0.1) + cs_union([line([(0, c), (9 * math.cos(rad(a)), c + 9 * math.sin(rad(a)))], 0.7) for a in (45, 90, 135)]) + (circle((0, c), 1.5, 20) ^ rect(-9, c, 9, 99)) + rect(-0.38, 0, 0.38, c)
        out = grow(op, 1.9, 40) ^ rect(-99, 0, 99, 99)
        ar = (grow(op, 1.55, 40) - grow(op, 0.6, 40)) ^ rect(-99, 0, 99, 99)
        sill = rect(-w / 2 - 2.4, -1.4, w / 2 + 2.4, 0)
        return _insert(op, bars, [(_ring(op, out), 0.0, CAS), (ar, 0.79, 1.5), (sill, 0.0, 1.6)], cs_union([out, sill]))
    w, h, x = 5.8, 13.2, 3.9
    op = both(round_head(w, h, x))
    c = h - w / 2
    bars = rect(-99, h * 0.45 - 0.5, 99, h * 0.45 + 0.5)
    out = (both(circle((x, c), w / 2 + 1.7, 40)) + rect(-x - w / 2 - 1.7, 0, x + w / 2 + 1.7, c)) ^ rect(-99, 0, 99, 99)
    ar = (both(circle((x, c), w / 2 + 1.45, 40) - circle((x, c), w / 2 + 0.6, 40)) ^ rect(-99, c, 99, 99)) + both(rect(x + w / 2 + 0.6, 0, x + w / 2 + 1.35, c))
    boss = circle((0, c + 2.4), 1.3, 20)
    sill = rect(-x - w / 2 - 2.2, -1.4, x + w / 2 + 2.2, 0)
    s = _insert(op, bars, [(_ring(op, out + boss), 0.0, CAS), (ar, 0.79, 1.4), (boss, 0.0, 1.8), (sill, 0.0, 1.6)], cs_union([out, sill, boss]))
    s["cut"] = rect(-x - w / 2, 0, x + w / 2, c) + both(circle((x, c), w / 2, 40))
    return s


# ------------------------------------------------------------------ doors: gold glass, a redwood leaf over it, a redwood frame
def _door(op, holes, relief, frame, seat):
    plug = op.offset(-0.15, MIT, 4.0)
    return _insert(op, plug - holes, [(c, -0.7, a) for c, a in relief] + frame, seat)


def tree(x, h, w):
    """A redwood far off."""
    n = 5
    out = [rect(x - 0.42, 0, x + 0.42, h - 1.0)]
    for k in range(n):
        y = h * (0.22 + 0.155 * k)
        r = w / 2 * (1 - 0.17 * k)
        out.append(poly([(x - r, y), (x + r, y), (x + 0.2, y + h * 0.26), (x - 0.2, y + h * 0.26)]))
    return smooth(cs_union(out), 0.12)


def door_front(w=17.0, h=29.6):
    """The showpiece: two leaves with a fern in each light, the sun going down behind redwoods in the fan over them, roped columns,
    a roped arch, a bear's head for a keystone."""
    r = w / 2
    c = h - r
    op = round_head(w, h)
    lx = r / 2 + 0.12
    light = both(round_head(4.6, 11.0, 0).translate((lx, 7.6)))
    fern = both(frond([(lx + 0.1, 7.2), (lx - 0.25, 11.0), (lx + 0.15, 17.6)], 4.4, 2.1, 0.42, lean=46.0, taper=0.7))
    fan = (circle((0, c + 0.9), r - 1.0, 48) ^ rect(-99, c + 0.9, 99, 99)) - cs_union([tree(x, q, v).translate((0, c + 0.6)) for x, q, v in ((-4.5, 4.7, 2.5), (0.5, 6.7, 3.0), (4.7, 4.0, 2.2))]) - rect(-99, 0, 99, c + 1.5)
    holes = (light - fern) + fan
    rim = both(grow(round_head(4.6, 11.0, 0), 0.62, 24).translate((lx, 7.6)) - round_head(4.6, 11.0, 0).translate((lx, 7.6)))
    pan = both(rect(0.95, 1.3, r - 0.85, 5.9) - rect(1.65, 2.0, r - 1.55, 5.2)) + both(logend((lx, 3.6), 1.1, False))
    meet = rect(-0.5, 0, 0.5, c - 0.2)
    rail = rect(-r, c - 0.3, r, c + 0.9)
    knob = both(circle((1.35, 6.75), 0.55, 12))
    out = (grow(op, 4.6, 56) ^ rect(-99, 0, 99, 99)) + both(rect(r, 0, r + 4.6, c))
    col = both(rope(c - 5.6, 2.7, 2.7).rotate(90).translate((r + 3.75, 3.2)))
    cap = both(rect(r + 0.45, c - 2.4, r + 4.4, c - 1.5) + rect(r + 0.05, c - 1.5, r + 4.9, c))
    foot = both(rect(r + 0.05, 0, r + 4.9, 2.2) + rect(r + 0.5, 2.2, r + 4.4, 3.1))
    ar = rope_arc((0, c), r + 1.0, 2.7, 0, 180, 2.7)
    b = bear((0, h + 2.7), 8.4)
    bk = smooth(grow(cs_union([a for a, _ in b]), 0.4), 0.4)
    ar = ar - grow(bk, 0.3)
    lv = both(spray((4.4, h + 1.9), -18, 8.4, 3.4, -26))
    lb = smooth(grow(lv, 0.5), 0.4) - op
    f = [((out + bk + lb) - op.offset(-0.35, MIT, 4.0) - rect(-r, -1, r, 1), 0.0, CAS), (col, 0.79, 1.8), (cap, 0.0, 2.2), (foot, 0.0, 2.2), (ar, 0.79, 1.8), (bk, 0.0, 1.6)]
    f += [(a, 1.59, 1.6 + q) for a, q in b] + [((lv - grow(bk, 0.4)) - out, 0.79, 1.5)]
    return _door(op, holes, [(rim, -0.1), (pan, -0.1), (meet, 0.1), (rail, 0.1), (knob, 0.1)], f, cs_union([out, bk, lb, cap, foot]))


def door_side(w=11.0, h=24.4):
    """To the carriage porch: hollow corners, an oval light with a trillium in it, two axes crossed over the lintel."""
    W = w / 2
    op = shouldered(w, h, 1.7)
    H = 19.4
    ov = oval(3.0, 5.2, (0, 12.6))
    tr = trillium((0, 12.9), 2.7, 0.0, False) + rect(-0.4, 7.4, 0.4, 12.0)
    tl = rect(-W + 1.0, H + 1.1, W - 1.0, h - 1.9) - both(rect(1.3, 0, 2.1, 99))
    holes = (ov - tr) + tl
    rim = grow(ov, 0.7, 28) - ov
    pan = rect(-W + 1.1, 1.4, W - 1.1, 6.0) - rect(-W + 1.8, 2.1, W - 1.8, 5.3)
    out = rect(-W - 2.1, 0, W + 2.1, h + 2.0)
    jm = both(rope(h - 3.4, 1.3, 2.0).rotate(90).translate((W + 1.75, 2.4)))
    ft = both(rect(W + 0.1, 0, W + 2.5, 2.0) + rect(W + 0.1, h - 0.8, W + 2.5, h + 0.4))
    sh = rect(-W - 2.8, h + 1.8, W + 2.8, h + 2.9)
    ax = axes((0, h + 7.0), 9.4, 40.0, 3.3) ^ rect(-99, h + 2.8, 99, 99)
    bk = grow(ax, 0.45) + smooth(CS.batch_hull([circle((-W - 0.4, h + 3.0), 0.6, 12), circle((W + 0.4, h + 3.0), 0.6, 12), circle((-3.9, h + 9.4), 1.0, 16), circle((3.9, h + 9.4), 1.0, 16)]), 0.3)
    f = [(_ring(op, out) - rect(-W, -1, W, 1), 0.0, CAS), (jm, 0.79, 1.5), (ft, 0.0, 1.8), (sh, 0.0, 2.2), (bk, 0.0, 0.8), (ax, 0.79, 1.8)]
    return _door(op, holes, [(rim, -0.1), (pan, -0.1), (rect(-W, H, W, H + 1.1), 0.0)], f, cs_union([out, ft, sh, bk]))


def door_kitchen(w=9.2, h=21.6):
    """At the back: boards on strap hinges, four lights, the kitchen's lintel."""
    W = w / 2
    op = rect(-W, 0, W, h)
    holes = both(rect(0.45, 12.2, 3.2, 15.2) + rect(0.45, 16.0, 3.2, 19.0))
    gr = cs_union([rect(x - 0.4, 1.0, x + 0.4, 11.2) for x in (-3.2, -1.6, 0, 1.6, 3.2)])
    st = rect(-W + 0.6, 2.6, W - 1.4, 3.5) + rect(-W + 0.6, 8.6, W - 1.4, 9.5) + circle((W - 1.4, 3.05), 0.8, 14) + circle((W - 1.4, 9.05), 0.8, 14)
    out = rect(-W - 1.5, 0, W + 1.5, h + 3.2)
    lin = rect(-W - 2.1, h + 1.4, W + 2.1, h + 3.3) + rep(lambda q: poly([(-q / 2, 2), (0, 0.1), (q / 2, 2)]), 2 * W + 4.2, 2, 1.95).translate((-W - 2.1, h + 0.35))
    return _door(op, holes, [(gr, -0.35), (st, 0.0)], [(_ring(op, out) - rect(-W, -1, W, 1), 0.0, CAS), (lin, 0.79, 1.5), (both(rect(W + 0.5, 0, W + 1.1, h)), 0.79, 1.2)], out + lin)


def show(s):
    """An insert as a picture: [(shape, gray)]."""
    m = s["insert"]
    out = [(s["seat"] + s["cut"], (120, 118, 112))]
    for w, g in ((-2.0, (225, 170, 70)), (-1.2, (120, 70, 50)), (-0.4, (150, 90, 65)), (0.4, (196, 190, 178)), (1.05, (218, 213, 200)), (1.45, (236, 232, 220)), (1.75, (247, 244, 236)), (2.1, (255, 255, 252))):
        out.append((m.slice(w), g))
    return out


# ------------------------------------------------------------------ roofs: courses of square slates, now and then a band of pointed ones
def teeth(cs, p=2.9, w=0.5, d=0.6, phase=0.0, point=False):
    """What the slates of one course leave out of the outline ``cs``: narrow joints, or the wedges between points."""
    out = []
    for q in cs.to_polygons():
        q = np.vstack([q, q[:1]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        n = max(4, round(s[-1] / p))
        for t in (np.arange(n) + phase) * s[-1] / n:
            i = min(np.searchsorted(s, t, side="right") - 1, len(q) - 2)
            L = s[i + 1] - s[i]
            u = (q[i + 1] - q[i]) / max(L, 1e-9)
            c = q[i] + u * (t - s[i])
            if min(t - s[i], s[i + 1] - t) < (1.3 if point else 0.7) and L > 4:
                continue
            nn = np.array([-u[1], u[0]])
            if point:
                out.append(np.array([c - u * p * 0.44 - nn * 0.3, c + u * p * 0.44 - nn * 0.3, c + u * 0.24 + nn * d, c - u * 0.24 + nn * d]))
            else:
                out.append(np.array([c - u * w / 2 - nn * d, c + u * w / 2 - nn * d, c + u * w / 2 + nn * d, c - u * w / 2 + nn * d]))
    return cs_union([poly(o) for o in out])


def roof_course(o, k, pointed=(4, 5)):
    """The outline of course ``k``: of every seven, two are cut to points."""
    if k % 7 in pointed:
        return o - teeth(o, 3.0, d=0.85, phase=0.5 * (k % 2), point=True)
    return o - teeth(o, 4.0, phase=0.5 * (k % 2))


# ------------------------------------------------------------------ the gables: carved boards, cream on redwood
def gable_carving(k):
    """[(shape, height over the ground)]: what stands round the window of gable ``k`` and over it; the foot of the board on v = 0."""
    if k == 1:                                                   # an owl over the lights, trillium in the corners, ferns up the rakes
        out = [(both(trillium((15.2, 6.2), 4.6, 8)), 1.0), (both(frond([(12.6, 11.0), (12.2, 14.4), (9.6, 18.4), (5.6, 22.0)], 4.4, 1.7, 0.46, lean=44)), 1.0),
               (both(frond([(20.0, 3.4), (22.4, 2.7), (25.0, 1.4)], 2.8, 1.65, 0.44, lean=40)), 1.0)]
        return out + [(c, h) for c, h in owl((0, 20.6), 7.6)]
    if k == 2:                                                   # axes over the light, cones on their sprays, two decks of logs
        logs = cs_union([logend((11.4 + 3.5 * i + 1.75 * j, 2.1 + 3.02 * j), 1.68) for j, n in enumerate((4, 3, 1)) for i in range(n)])
        sp = spray((6.2, 22.6), -36, 8.6, 3.8, -34, drop=5.2)
        return [(axes((0, 26.9), 8.0, 37.0, 2.8), 1.0), (both(logs), 1.0), (both(sp) - both(grow(logs, 0.42)), 1.0)]
    cr = crozier((15.4, 6.6), 4.0, 205, -1, 0.66, 1.25, tail=[(10.6, 0.7), (10.9, 3.0)])
    c2 = crozier((11.0, 13.4), 2.3, 250, 1, 0.56, 1.1, tail=[(19.0, 7.4), (15.2, 10.2)])
    lf = petal((17.6, 1.0), 12, 5.6, 2.2)                        # a bear between croziers
    return [(both(cr + (c2 - grow(cr, 0.42)) + lf), 1.0)] + [(c, h) for c, h in bear((0, 21.9), 6.8)]


def barge(k, half, s, bw=3.0):
    """The bargeboard of gable ``k``: (board, what stands on it); its feet on v = 0, ``half`` how far they are from the middle at the
    roof's outer edge. Everything hangs on by its whole width."""
    q = math.hypot(1.0, s)
    tri = lambda d: poly([(-half - d * q / s, 0), (half + d * q / s, 0), (0, half * s + d * q)])
    out, inn = tri(0.7), tri(-bw)
    b = out - inn
    ax = half * s
    L = half * q
    at = lambda t, d: (half - t / q + 0.0 - d * s / q, t * s / q - d / q)      # ``t`` up the right rake, ``d`` in from the roof's edge
    ang = math.degrees(math.atan2(s, -1.0))
    if k == 1:                                                   # a rope laid along it, cones hanging under
        hang = [cone(at(t, bw + 1.0), 4.8, 3.9, -90, False) for t in np.arange(5.0, L - 9.0, 6.3)]
        egg = cs_union([grow(c, 0.7).offset(-0.45, RND, 2.0, 20) for c in hang])
        base = b + both(egg)
        rp = rope(L - 5.5, 1.7, 2.2).translate((1.0, -0.85))
        top = both(rp.rotate(ang).translate(at(0.0, bw * 0.42))) + both(cs_union(hang))
        tab = circle((0, ax - 5.4), 5.2, 40) + poly([(-1.5, ax + 0.6), (1.5, ax + 0.6), (1.2, ax + 5.0), (-1.2, ax + 5.0)]) + grow(cone((0, ax + 7.4), 6.0, 4.8), 0.5).offset(-0.3)
        rel = trillium((0, ax - 5.6), 4.2) + cone((0, ax + 7.4), 6.0, 4.8)
    elif k == 2:                                                 # the crosscut saw itself, tooth down, along either rake
        th = []
        for i, t in enumerate(np.arange(4.4, L - 7.0, 2.7)):
            a, c, d = at(t - 1.15, bw - 0.4), at(t + 1.15, bw - 0.4), at(t, bw + (2.5 if i % 3 else 1.5))
            th.append(CS.batch_hull([circle(d, 0.32, 10), poly([a, c, at(t, bw - 1.2)]) if poly([a, c, at(t, bw - 1.2)]).area() > 0 else poly([c, a, at(t, bw - 1.2)])]))
        base = b + both(cs_union(th))
        ln = rect(2.6, -0.42, L - 6.0, 0.42)
        dots = cs_union([circle((t, 0), 0.95, 16) for t in np.arange(6.0, L - 7.0, 8.1)])
        top = both((ln - grow(dots, 0.42) + dots).rotate(ang).translate(at(0.0, bw * 0.4)))
        tab = poly([(-5.6, ax - 7.7), (5.6, ax - 7.7), (0, ax + 0.4)]).offset(0.8, RND, 2.0, 20) + rect(-1.2, ax - 1, 1.2, ax + 4.6) + smooth(poly([(-3.0, ax + 4.2), (3.0, ax + 4.2), (2.2, ax + 6.4), (0, ax + 11.0), (-2.2, ax + 6.4)]), 0.3)
        rel = bear((0, ax - 4.6), 6.2)[0][0] + smooth(poly([(-1.7, ax + 5.1), (1.7, ax + 5.1), (0, ax + 9.2)]), 0.2)
    else:                                                        # croziers rolling up it, one out of the next
        cs = []
        for t in np.arange(6.4, L - 7.5, 6.6):
            c = at(t, bw + 0.35)
            cs.append(crozier(c, 2.15, ang - 100, -1, 0.52, 1.1, tail=[at(t - 5.6, bw * 0.45), at(t - 2.9, bw * 0.55)]))
        c = cs_union(cs)
        sol = cs_union([circle(at(t, bw + 0.35), 2.45, 26) for t in np.arange(6.4, L - 7.5, 6.6)])
        base = b + both(sol)
        top = both(c)
        tab = circle((0, ax - 4.7), 4.6, 36) + rect(-1.2, ax - 1, 1.2, ax + 4.4) + petal((0, ax + 3.4), 90, 7.6, 4.6)
        rel = both(crozier((1.95, ax - 4.4), 1.7, 270, 1, 0.5, 1.05, tail=[(0.35, ax - 8.4)])) + petal((0, ax + 4.6), 90, 4.6, 2.2)
    base = base + tab
    base = base.offset(0.4, RND, 2.0, 12).offset(-0.4, RND, 2.0, 12) ^ rect(-99, 0, 99, 99)
    top = open_((top - grow(tab, 0.42)) ^ base.offset(-0.15), 0.22) + (rel ^ base)
    return base, top


# ------------------------------------------------------------------ porches
def post(H, foot=10.8):
    """A turned post, its foot on 0 and its cap at ``H``: a boxed foot, a swelling shaft like a young redwood between two ringed
    collars, a block with an owl's face on every side. It prints cap down. A peg under it."""
    c = H - 5.6
    pr = [(0, 0), (2.0, 0), (2.0, foot), (2.45, foot + 0.4), (2.45, foot + 1.0), (1.75, foot + 1.8), (1.75, foot + 2.2), (2.15, foot + 2.7), (1.95, foot + 3.6),
          (1.62, foot + 7.0), (1.5, c - 5.0), (1.5, c - 4.0), (2.1, c - 3.4), (2.1, c - 2.8), (1.55, c - 2.2), (1.55, c - 1.7), (2.5, c - 0.5), (2.5, c + 0.4), (0, c + 0.4)]
    m = revolve(pr, 28)
    bx = box((-2.3, -2.3, 0), (2.3, 2.3, foot - 0.4)) + box((-2.6, -2.6, 0), (2.6, 2.6, 1.4))
    pan = rect(-1.35, 2.6, 1.35, foot - 1.8)
    cap = box((-2.5, -2.5, c), (2.5, 2.5, H))
    ey = both(circle((1.12, c + 3.1), 1.0, 18) - circle((1.12, c + 3.1), 0.45, 12))
    bk = poly([(-0.5, c + 2.4), (0, c + 1.0), (0.5, c + 2.4)])
    br = both(poly([(0.0, c + 4.2), (2.45, c + 5.5), (2.45, c + 4.7), (0.0, c + 3.7)]))
    for a in range(4):
        F = lambda s: s.rotate([90, 0, 0]).rotate([0, 0, 90 * a])
        bx = bx - F(ext(pan, 2.0, 3))
        cap = cap + F(ext(ey, 2.4, 2.9) + ext(bk, 2.4, 3.1) + ext(br, 2.4, 2.9))
    return m + bx + cap + box((-1.0, -1.0, -1.4), (1.0, 1.0, 0.5))


def rail(L, h=10.2):
    """A sawn railing ``L`` long, floor at 0: a fern laid along it, every leaflet a slot. (rails, boards)"""
    rl = rect(0, 0.8, L, 1.9) + rect(0, h - 1.2, L, h)
    b = rect(0, 0.9, L, h - 1.0)
    n = max(2, round((L - 1.2) / 2.5))
    q = (L - 1.2) / n
    cut = []
    for k in range(n):
        u = 0.6 + q * (k + 0.5)
        for e in (1, -1):
            cut.append(petal((u - 0.75, h / 2 + 0.35 + e * 0.62), e * 58, 2.9, 1.25).offset(0.06))
    return rl, open_((b - cs_union(cut)).offset(0.0), 0.3) + rl


def spandrel(L, drop=8.8, crown=1.9, rx=5.2, foot=2.0):
    """The flat arch between two posts, hung from the beam (top at 0): (board, carving)."""
    t = np.linspace(0, math.pi / 2, 13)
    ry = drop - crown
    rx = min(rx, L / 2 - foot - 0.6)
    r = np.c_[L / 2 - foot - rx + rx * np.cos(t), -drop + ry * np.sin(t)]
    op = poly(np.vstack([[(-L / 2 + foot, -30), (L / 2 - foot, -30)], r, (r * (-1, 1))[::-1]])).translate((L / 2, 0))
    b = rect(0, -drop, L, 0.05) - op
    x = foot + 1.55
    c = crozier((x + 0.2, -2.35), 1.35, 185, -1, 0.44, 0.95, tail=[(foot * 0.55, -drop + 0.8), (foot * 0.75, -4.4)])
    c = c + petal((L / 2, -0.35), -90, 1.45, 1.6) if L > 12 else c
    return b, (c + mir(c).translate((L, 0))) ^ b.offset(-0.12)


def garland(L, stops, h=4.6):
    """Along the porch's beam: from every post two sprays run to a cone in the middle of the bay. ``stops``: the posts."""
    out = []
    for a, b in zip(stops[:-1], stops[1:]):
        m, w = (a + b) / 2, b - a
        n = 1 if w < 24 else 2
        for i in range(n):
            u0, u1 = a + w * i / n, a + w * (i + 1) / n
            c = (u0 + u1) / 2
            k = cone((c, h / 2), 4.6, 3.6, 0, False)
            f = frond([(u0 + 1.4, h / 2 - 0.5), ((u0 + c) / 2, h / 2 + 0.4), (c - 2.7, h / 2)], h * 0.86, 1.68, 0.45, lean=42, taper=0.35)
            out += [f, mir(f).translate((2 * c, 0)), k]
    return cs_union(out + [circle((s, h / 2), 1.05, 18) for s in stops]) ^ rect(0.3, 0.3, L - 0.3, h - 0.3)


def rope_column(h, r=2.7, turn=16.0):
    """Three strands laid round each other."""
    a = r / 2.05
    cs = cs_union([circle((1.02 * a * math.cos(t), 1.02 * a * math.sin(t)), 1.03 * a, 24) for t in (0, 2 * math.pi / 3, 4 * math.pi / 3)]) + circle((0, 0), a * 0.8, 16)
    return M.extrude(cs, h, max(8, int(h / 0.8)), -360.0 * h / turn)


# ------------------------------------------------------------------ chimneys, finials
def chimney(w, d, h, seed=0):
    """Brick, laid in a zigzag of proud headers, two bands of brick on edge, a cap corbelled out in five steps over a sunk arch. It
    stands on 0 and prints on its head."""
    r = rect(-w / 2, -d / 2, w / 2, d / 2)
    top = h - 6.0
    m = slab(r.offset(-0.25, MIT, 4.0), 0, top + 0.1)
    n = int(top / 1.2)
    for i in range(n):
        z = 1.2 * i
        o = r - teeth(r, 2.7, 0.44, 0.5, 0.5 * (i % 2))
        if i % 9 in (6, 7):
            o = r.offset(0.3, MIT, 4.0) - teeth(r.offset(0.3, MIT, 4.0), 1.4, 0.44, 0.6, 0.0)
        m = m + slab(o, z, min(z + 1.0, top))
    for k in range(5):
        m = m + slab(r.offset(0.35 + 0.4 * k, MIT, 4.0), top + 0.5 * k, top + 0.5 * (k + 1) + 0.01)
    m = m + slab(r.offset(1.95, MIT, 4.0), top + 2.4, h - 1.2) + slab(r.offset(1.3, MIT, 4.0), h - 1.21, h)
    fl = cs_union([rect(-w / 2 + 1.6, y - 1.6, w / 2 - 1.6, y + 1.6) for y in ((-d / 4, d / 4) if d > 11 else (0,))])
    return main_(m - slab(fl, h - 3.0, h + 1))


def capstan_finial(s=1.0, spike=9.0):
    """On the tower: a capstan with its whelps, a ball over it, a spear."""
    pr = [(0, 0), (4.4, 0), (4.4, 1.0), (3.4, 1.8), (2.7, 2.6), (2.5, 3.6), (2.7, 5.4), (3.7, 6.6), (3.7, 7.8), (2.2, 8.8), (1.5, 9.6), (2.3, 10.5), (2.6, 11.6), (2.2, 12.7), (1.4, 13.4), (1.3, 14.2), (0.8, 14.2 + spike), (0, 14.2 + spike)]
    m = revolve([(r * s, z * s) for r, z in pr], 36)
    for a in range(8):
        t = 45.0 * a
        m = m + box((1.6 * s, -0.5 * s, 1.2 * s), (3.55 * s, 0.5 * s, 7.0 * s)).rotate([0, 0, t])
    return m


def cone_finial(h=9.0, r=2.6):
    """A cone standing on a turned stem."""
    t = np.linspace(-math.pi / 2 + 0.35, math.pi / 2 - 0.18, 16)
    e = [(r * math.cos(a) * (1 - 0.1 * math.sin(a)), h * 0.62 + h * 0.36 * math.sin(a)) for a in t]
    m = revolve([(0, 0), (r * 0.95, 0), (r * 0.95, 0.8), (r * 0.62, h * 0.14), (r * 0.62, h * 0.24)] + e + [(0, e[-1][1])], 30)
    cut = []
    for i in range(6):
        for sg in (1, -1):
            for a, b in zip(np.linspace(0, 1, 9)[:-1], np.linspace(0, 1, 9)[1:]):
                P = []
                for f in (a, b):
                    th = 2 * math.pi * (i / 6 + sg * f * 0.36)
                    z = h * (0.32 + 0.60 * f)
                    k = min(range(len(e)), key=lambda j: abs(e[j][1] - z))
                    P.append((e[k][0] * math.cos(th), e[k][0] * math.sin(th), z))
                cut.append(M.batch_hull([M.sphere(0.32, 6).translate(p) for p in P]))
    return m - union(cut)


def hooded_light(w=8.6, h=12.4):
    """In every face of the bell: a tall dark light under a deep gabled hood on curled brackets, printed flat: the ground dark, all the
    rest cream. (solid, outline)"""
    W = w / 2
    op = round_head(w * 0.52, h * 0.77).translate((0, 1.5))
    out = rect(-W, 0, W, h - 1.6) + poly([(-W, h - 1.7), (W, h - 1.7), (W, h - 1.0), (0, h + 4.6), (-W, h - 1.0)])
    hood = poly([(-W - 1.5, h - 3.0), (-W - 0.4, h - 3.4), (0, h + 2.3), (W + 0.4, h - 3.4), (W + 1.5, h - 3.0), (W + 1.2, h - 1.6), (0, h + 5.6), (-W - 1.2, h - 1.6)])
    br = both(rect(W - 1.4, h - 6.2, W, h - 2.4) + circle((W - 0.75, h - 6.2), 0.95, 16))
    sill = rect(-W - 0.7, 0, W + 0.7, 1.3)
    bars = rect(-3.4, h * 0.46, 3.4, h * 0.46 + 0.9)
    fr = out - op
    m = ext(out, 0, 0.8) + ext(fr + bars, 0.79, 1.8) + ext(sill, 0.79, 2.6) + ext(br, 0.79, 2.8) + ext(hood, 0.79, 4.0) + ext(circle((0, h + 0.1), 0.95, 18), 0.79, 4.4)
    return m, out + hood + sill


def hedge(r, h, seed=7):
    """A clipped hedge on the outline ``r``: its top edges rounded over, small leaves all over it."""
    rng = np.random.default_rng(seed + int(10 * r.area()))
    e = 1.5
    b = r.offset(-0.35, RND, 2.0, 24)
    body = [slab(b, 0, h - e)]
    prof = lambda z: 0.0 if z <= h - e else e - math.sqrt(max(e * e - (z - h + e) ** 2, 0.0))
    for z in np.arange(h - e, h - 0.05, 0.2):
        body.append(slab(b.offset(-prof(z + 0.1), RND, 2.0, 24), z - 0.01, z + 0.2))
    leaf = []
    dz = 1.25
    for i, z in enumerate(np.arange(0.75, h - 0.2, dz)):
        for q in b.offset(-prof(z) - 0.1, RND, 2.0, 24).to_polygons():
            q = np.vstack([q, q[:1]])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            n = max(6, round(s[-1] / 1.55))
            for t in (np.arange(n) + 0.5 * (i % 2)) * s[-1] / n + rng.uniform(-0.18, 0.18, n):
                t = t % s[-1]
                leaf.append((float(np.interp(t, s, q[:, 0])), float(np.interp(t, s, q[:, 1])), z + rng.uniform(-0.15, 0.15), rng.uniform(0.7, 0.9)))
    t = b.offset(-e - 0.1, RND, 2.0, 24)
    if t.area() > 1:
        x0, y0, x1, y1 = t.bounds()
        for i, y in enumerate(np.arange(y0 + 0.5, y1, 1.35)):
            for x in np.arange(x0 + 0.5 + 0.75 * (i % 2), x1, 1.5):
                if (circle((x, y), 0.2, 8) - t).area() < 0.02:
                    leaf.append((x, y, h - 0.35, rng.uniform(0.7, 0.9)))
    m = union(body) + union([M.sphere(s, 8).rotate([0, 0, 45.0 * (k % 3)]).translate([x, y, z]) for k, (x, y, z, s) in enumerate(leaf)])
    return m ^ slab(r.offset(1, MIT, 4.0), 0, h + 2)
