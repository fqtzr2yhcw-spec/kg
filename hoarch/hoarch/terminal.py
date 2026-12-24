"""The Dockett Terminal Stores' own pieces (building 123): a warehouse of hard red brick, iron shutters and
painted signs. Everything is drawn from the freight that passes through it: rope, crates with their straps,
barrels, sacks, box hooks and chain. Nothing here is used on another building; plain plan and insert helpers come
from ``foundry`` and ``streamline``.
"""
import math

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold as M

from hoarch.core import frame, box, circle, cs_union, poly, rect, slab
from hoarch.foundry import band, bar, curve, line, many
from hoarch.openings import _one_piece
from hoarch.ornament import ext
from hoarch.streamline import CLR, PL, _insert, off

RND, MIT = JoinType.Round, JoinType.Miter


def above(v):
    return rect(-999, v, 999, 999)


def row(L, pitch, margin=0.6):
    n = max(1, int(round((L - 2 * margin) / pitch)))
    return [margin + (L - 2 * margin) * (i + 0.5) / n for i in range(n)]


def se(c, rx, ry, p=2.6, n=48):
    """A superellipse."""
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    f = lambda q: np.sign(q) * np.abs(q) ** (2 / p)
    return poly(np.c_[c[0] + rx * f(np.cos(t)), c[1] + ry * f(np.sin(t))])


# ================================================================== the lettering: a sign painter's slab letters
def slab_glyph(ch, w, h, T, S):
    """One letter in the box w x h: stems ``T`` wide, arms ``S`` thick, block serifs."""
    e = 0.32 * T
    H = rect(-99, 0, 199, h)

    def stem(u, t=T, foot=True, head=True, el=e, er=e):
        out = [rect(u, 0, u + t, h)]
        out += [rect(u - el, 0, u + t + er, S)] if foot else []
        out += [rect(u - el, h - S, u + t + er, h)] if head else []
        return cs_union(out)

    def bowl(v0, v1, x0):
        """The right half of a round between v0 and v1, from x0 to the right edge."""
        c, ry, rx = (x0, (v0 + v1) / 2), (v1 - v0) / 2, w - x0
        return (se(c, rx, ry) - se(c, rx - T, ry - S)) ^ rect(x0 - 0.01, v0, w, v1)
    if ch in "OCG":
        o = se((w / 2, h / 2), w / 2, h / 2) - se((w / 2, h / 2), w / 2 - T, h / 2 - S)
        if ch == "O":
            return o
        cut = rect(w / 2 + 0.1 * w, h * (0.42 if ch == "G" else 0.36), w + 1, h * 0.66)
        o = o - cut + (rect(w - 0.62 * T, h * 0.63, w, h * 0.97) ^ se((w / 2, h / 2), w / 2 + 0.3, h / 2 + 2))
        return o + rect(w - T, h * 0.1, w, h * 0.44) + rect(w * 0.54, h * 0.44 - S, w + 0.4 * e, h * 0.44) if ch == "G" else o
    if ch == "D":
        x = e + T * 0.6
        return stem(e, er=0) + bowl(0, h, x) + rect(e, 0, x + 0.02, S) + rect(e, h - S, x + 0.02, h)
    if ch in "PR":
        x, v = max(e + T, w * 0.42), h * 0.43
        m = stem(e, head=False) + rect(0, h - S, x + 0.02, h) + bowl(v, h, x) + rect(e, v, x + 0.02, v + S)
        if ch == "R":
            m = m + (poly([(w * 0.42, v + S * 0.6), (w * 0.42 + T, v + S * 0.6), (w + 0.1 * T, 0), (w - T, 0)])) + rect(w - T * 0.9, 0, w + 0.5 * e, S)
        return m
    if ch in "EF":
        arm = rect(0, h - S, w, h) + rect(w - S, h * 0.70, w, h) + rect(e, h * 0.5 - S * 0.5, w * 0.72, h * 0.5 + S * 0.5) + rect(w * 0.72 - 0.8 * S, h * 0.38, w * 0.72, h * 0.62)
        m = stem(e, head=False, foot=ch == "F") + arm
        return m if ch == "F" else m + rect(0, 0, w, S) + rect(w - S, 0, w, h * 0.30)
    if ch == "L":
        return stem(e) + rect(0, 0, w, S) + rect(w - S, 0, w, h * 0.34)
    if ch == "T":
        return stem((w - T) / 2, head=False) + rect(0, h - S, w, h) + rect(0, h * 0.70, S, h) + rect(w - S, h * 0.70, w, h)
    if ch == "I":
        return stem((w - T) / 2)
    if ch == "H":
        return stem(e * 0.6, el=0.6 * e, er=0.6 * e) + stem(w - T - e * 0.6, el=0.6 * e, er=0.6 * e) + rect(e, h * 0.5 - S * 0.55, w - e, h * 0.5 + S * 0.55)
    if ch == "K":
        x = e + T
        up = poly([(x - 0.1, h * 0.36), (x - 0.1, h * 0.36 + 1.5 * S), (w - S * 1.3, h - 0.1), (w - S * 0.1, h - 0.1)])
        leg = poly([(x + 0.12 * w, h * 0.50), (x + 0.30 * w, h * 0.66), (w + 0.1 * T, 0), (w - T, 0)])
        return (stem(e, er=0.4 * e) + up + leg + rect(w - 2.2 * S, h - S, w + 0.2 * e, h) + rect(w - T * 1.1, 0, w + 0.5 * e, S)) ^ H
    if ch == "N":
        t = max(S, 0.8)
        return (rect(e * 0.6, 0, e * 0.6 + t, h) + rect(w - e * 0.6 - t, 0, w - e * 0.6, h) + poly([(0, h), (e * 0.6 + T, h), (w - e * 0.6, 0), (w - e * 0.6 - T, 0)]) + rect(0, h - S, T, h)
                + rect(0, 0, 2 * e * 0.6 + t, S) + rect(w - 2 * e * 0.6 - t, h - S, w, h))
    if ch == "M":
        t = max(S, 0.8)
        return (rect(e * 0.6, 0, e * 0.6 + t, h) + rect(w - e * 0.6 - T, 0, w - e * 0.6, h) + poly([(0, h), (T * 1.05, h), (w / 2 + 0.2 * T, h * 0.18), (w / 2 - 0.55 * T, h * 0.18)])
                + poly([(w - T * 0.9, h), (w - T * 0.9 - S, h), (w / 2 - 0.45 * T, h * 0.18), (w / 2 + 0.3 * T, h * 0.18)]) + rect(0, 0, 2 * e * 0.6 + t, S) + rect(w - 1.2 * e - T, 0, w, S) + rect(w - e * 0.6 - T, h - S, w, h))
    if ch == "A":
        ap = w / 2
        a = poly([(e, 0), (e + S * 1.15, 0), (ap + 0.25 * S, h), (ap - 0.55 * T, h)]) + poly([(w - e - T, 0), (w - e, 0), (ap + 0.55 * T, h), (ap - 0.5 * T, h)])
        a = a + (rect(0, h * 0.24, w, h * 0.24 + S) ^ poly([(e, 0), (w - e, 0), (ap + 0.5 * T, h), (ap - 0.5 * T, h)]))
        return a + rect(0, 0, 2 * e + S * 1.1, S) + rect(w - 2 * e - T, 0, w, S)
    if ch == "U":
        t = max(S, 0.8)
        o = se((w / 2, h * 0.34), w / 2 - e * 0.6, h * 0.34) - se((w / 2 + (T - t) / 2, h * 0.34), w / 2 - e * 0.6 - (T + t) / 2, h * 0.34 - S)
        return (o ^ rect(0, 0, w, h * 0.34)) + rect(e * 0.6, h * 0.33, e * 0.6 + T, h) + rect(w - e * 0.6 - t, h * 0.33, w - e * 0.6, h) + rect(0, h - S, T + 1.2 * e, h) + rect(w - t - 1.2 * e, h - S, w, h)
    if ch == "Y":
        c, v = w / 2, h * 0.42
        return (poly([(c - T / 2, v), (c + T / 2, v), (e + T, h), (e, h)]) + poly([(c - T / 2, v), (c + T / 2, v), (w - e, h), (w - e - S * 1.2, h)]) + rect(c - T / 2, 0, c + T / 2, v + 0.1)
                + rect(c - T / 2 - e, 0, c + T / 2 + e, S) + rect(0, h - S, 2 * e + T, h) + rect(w - 2 * e - S * 1.2, h - S, w, h))
    if ch in "S8":
        t = (T + S) / 2
        r, a, b = w / 2 - t / 2, (h * 0.5 - t * 0.5) / 2 + 0.02 * h, (h * 0.5 - t * 0.5) / 2 - 0.02 * h
        arc = lambda cv, q, a0, a1: [(w / 2 + r * math.cos(math.radians(x)), cv + q * math.sin(math.radians(x))) for x in np.linspace(a0, a1, 15)]
        if ch == "8":
            return line(arc(t / 2 + a, a, 0, 360), t) + line(arc(h - t / 2 - b, b, 0, 360), t)
        m = line(arc(h - t / 2 - b, b, 38, 270) + arc(t / 2 + a, a, 90, -142), t)
        return m + rect(w - 0.75 * T, h * 0.68, w, h * 0.96) + rect(0, h * 0.04, 0.75 * T, h * 0.33)
    if ch == "1":
        return stem((w - T) / 2, head=False) + poly([((w - T) / 2 + 0.1, h), ((w - T) / 2 + 0.1, h - 1.4 * S), (0, h - 2.6 * S), (0, h - 1.4 * S)])
    if ch == "9":
        t = (T + S) / 2
        r, a = w / 2 - t / 2, h * 0.29 - t / 2
        ar = lambda cv, q, a0, a1: [(w / 2 + r * math.cos(math.radians(x)), cv + q * math.sin(math.radians(x))) for x in np.linspace(a0, a1, 15)]
        return line(ar(h - t / 2 - a, a, 0, 360), t) + line([(w - t / 2, h - t / 2 - a), (w - t / 2, h * 0.3)] + ar(h * 0.3, h * 0.3 - t / 2, 0, -140), t)
    raise KeyError(ch)


WIDE = {"M": 1.28, "N": 1.08, "K": 1.06, "A": 1.08, "R": 1.04, "1": 0.62}


def text(t, h, k=0.62, T=None, S=None, gap=None):
    """A line of slab letters centred on u = 0, standing on v = 0."""
    T = max(0.9, 0.19 * h) if T is None else T
    S = max(0.8, 0.115 * h) if S is None else S
    gap = max(0.8, 0.10 * h) if gap is None else gap
    out, x = [], 0.0
    for ch in t:
        if ch == " ":
            x += h * 0.36
            continue
        w = T * 1.75 if ch == "I" else h * k * WIDE.get(ch, 1.0)
        out.append(slab_glyph(ch, w, h, T, S).translate((x, 0.0)))
        x += w + gap
    return cs_union(out).translate((-(x - gap) / 2, 0.0))


def fit(t, h, W, **kw):
    """The same, its letters made wide enough to fill ``W``."""
    lo, hi = 0.3, 1.6
    for _ in range(18):
        k = (lo + hi) / 2
        b = text(t, h, k, **kw).bounds()
        lo, hi = (k, hi) if b[2] - b[0] < W else (lo, k)
    m = text(t, h, lo, **kw)
    b = m.bounds()
    return m.translate((-(b[0] + b[2]) / 2, 0))


# ================================================================== the walls
def brick(region, datum=0.0, d=0.3, w=4.8, h=1.2, u0=0.0):
    """Hard red brick: two courses of long stretchers, then a course of headers on edge, every other header a
    layer proud."""
    b = region.bounds()
    cyc = 3 * h
    lay, prd = [], []
    r = math.floor((b[1] - datum) / cyc)
    while datum + r * cyc < b[3]:
        v = datum + r * cyc
        for k in range(2):
            s = u0 + (0.5 * w if (k + r) % 2 else 0.0)
            us = np.arange(math.floor((b[0] - s) / w) * w + s, b[2] + w, w)
            lay += [rect(u + 0.2, v + k * h, u + w - 0.2, v + (k + 1) * h - 0.2) for u in us]
        q = w / 2
        i0 = math.floor((b[0] - u0) / q)
        for i in range(i0, int((b[2] - u0) / q) + 2):
            c = rect(u0 + i * q + 0.2, v + 2 * h, u0 + (i + 1) * q - 0.2, v + 3 * h - 0.2)
            (prd if (i + r) % 2 else lay).append(c)
        r += 1
    lay, prd = cs_union(lay) ^ region, cs_union(prd) ^ region
    return ext(lay + prd, -0.05, d) + ext(prd, d - 0.01, d + 0.2)


def diaper(region, P=10.8, Q=10.8, u0=0.0, v0=0.0, w=1.3, d=0.5):
    """Lozenges of proud brick over a blank wall, a crossed square where the lines meet."""
    b = region.bounds()
    out = []
    n = int((b[2] - b[0]) / P + (b[3] - b[1]) / Q) + 4
    for i in range(-n, n + 1):
        for sg in (-1, 1):
            a, c = (u0 + i * P - sg * 99 * P, v0 - 99 * Q), (u0 + i * P + sg * 99 * P, v0 + 99 * Q)
            out.append(bar(a, c, w))
    return ext(cs_union(out) ^ region, -0.05, d)


# ------------------------------------------------------------------ reliefs for bands: [(outline, depth)]
def ell(c, a, b, ang=0.0, n=20):
    return poly([(a * math.cos(t), b * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]).rotate(ang).translate(c)


def rl_rope(L, h):
    """A laid rope, its strands lying over each other."""
    return [(cs_union([ell((u, h / 2), h * 0.72, 0.62, 48.0) for u in np.arange(0.4, L, 1.75)]), 1.0)]


def rl_straps(L, h):
    """The side of a packing case: boards, corner battens and crossed straps."""
    us = row(L, 8.0, 0.2)
    p = us[1] - us[0] if len(us) > 1 else L
    out = [rect(0, 0, L, 0.6), rect(0, h - 0.6, L, h)]
    for u in us:
        a = p / 2
        out += [rect(u - a - 0.5, 0, u - a + 0.5, h), rect(u + a - 0.5, 0, u + a + 0.5, h), bar((u - a, 0.2), (u + a, h - 0.2), 0.8), bar((u - a, h - 0.2), (u + a, 0.2), 0.8)]
    return [(cs_union(out), 0.6), (cs_union([poly([(u - 1.0, h / 2), (u, h / 2 - 1.0), (u + 1.0, h / 2), (u, h / 2 + 1.0)]) for u in us]), 1.2)]


def hook_cs(h, t=1.0, q=0.27):
    """A stevedore's box hook standing on its handle: a cross grip, a shank and a great curved point."""
    r = h * q
    c = (0.0, h - r - t / 2)
    pts = [(0.0, t)] + [(0.0, h - 2 * r)] + [(c[0] + r * math.cos(a), c[1] + r * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi * 0.92, 18)]
    p = pts[-1]
    return line(pts, t) + rect(-h * 0.24, 0, h * 0.24, t * 1.15) + poly([(p[0] - t * 0.5, p[1] + 0.05), (p[0] + t * 0.5, p[1] + 0.05), (p[0] + 0.3, p[1] - t * 1.1)])


def smooth(P, n=9, closed=False):
    """A Catmull-Rom curve through the points of ``P`` (any number of columns)."""
    P = np.asarray(P, float)
    m = len(P)
    at = (lambda i: P[i % m]) if closed else (lambda i: P[min(max(i, 0), m - 1)])
    out = []
    for i in range(m if closed else m - 1):
        p0, p1, p2, p3 = at(i - 1), at(i), at(i + 1), at(i + 2)
        out += [0.5 * (2 * p1 + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (3 * p1 - p0 - 3 * p2 + p3) * f ** 3) for f in np.linspace(0, 1, n, endpoint=False)]
    return np.array(out if closed else out + [P[-1]])


def cargo_hook(h, eye=True, ring=(2.4, 1.1)):
    """A crane's hook as it hangs: the eye, a straight shank, a heavy bowl and a point turned up. Its foot at v = 0."""
    k = h / 16.8
    Q = smooth([(0, 12.8, 2.0), (0, 10.4, 2.1), (0.6, 9.0, 2.3), (2.7, 7.4, 2.7), (3.5, 5.0, 3.1), (2.4, 2.6, 3.4), (0, 1.75, 3.5), (-2.5, 2.6, 3.0), (-3.75, 4.8, 2.2), (-3.9, 6.9, 1.2), (-4.2, 7.9, 0.8)], 6)
    m = cs_union([CrossSection.hull_points(np.vstack([circle((a[0], a[1]), a[2] / 2, 16).to_polygons()[0], circle((b[0], b[1]), b[2] / 2, 16).to_polygons()[0]])) for a, b in zip(Q, Q[1:])])
    m = m + (circle((0, 14.4), ring[0], 28) - circle((0, 14.4), ring[1], 20) if eye else CrossSection())
    return m.scale((k, k))


def cock_cs():
    """A cock facing right, about 15 wide and 16 high, his feet at v = 0."""
    b = smooth([(11.0, 11.6), (11.7, 8.8), (10.6, 6.0), (8.0, 4.6), (5.4, 5.2), (3.8, 7.0), (4.6, 9.4), (6.6, 9.6), (8.2, 10.6), (8.7, 13.0), (10.2, 13.6)], 6, True)
    t = [smooth([(5.2, 6.4), (2.6, 8.0), (1.4, 11.0), (2.4, 14.2), (0.0, 12.6), (-0.4, 9.0), (1.6, 6.0)], 6, True),
         smooth([(5.4, 5.6), (2.2, 5.6), (-0.6, 7.2), (-2.4, 10.4), (-2.6, 7.0), (-0.6, 4.4), (2.6, 3.6)], 6, True)]
    out = [poly(b)] + [poly(q) for q in t]
    out += [circle((10.2, 13.6), 1.75, 20), poly([(11.4, 14.7), (14.2, 13.4), (11.5, 12.5)]), circle((11.6, 11.7), 0.95, 14)]
    out += [circle((8.9 + 1.25 * i, 15.2 + (0.5 if i == 1 else 0.0)), 0.95, 14) for i in range(3)]
    out += [bar((6.4, 6.0), (4.9, 0.0), 1.9), bar((9.3, 6.0), (10.6, 0.0), 1.9)]
    return cs_union(out)


def rl_hooks(L, h):
    """Box hooks laid point to point."""
    out = []
    for i, u in enumerate(row(L, 6.6, 0.4)):
        g = hook_cs(5.6, 0.9).translate((0, -2.8)).rotate(-90)
        g = g if i % 2 else g.mirror((0.0, 1.0))
        out.append(g.translate((u, h / 2)))
    return [(cs_union(out) ^ rect(0, 0.2, L, h - 0.2), 0.8)]


def rl_chain(L, h):
    """A chain: links face on and edge on by turns."""
    out, p = [], 2.5
    n = max(2, int(round(L / p)))
    p = L / n
    for i in range(n):
        c = (p * (i + 0.5), h / 2)
        out.append(ell(c, p * 0.68, h * 0.42) - ell(c, p * 0.68 - 0.75, h * 0.42 - 0.7) if i % 2 == 0 else rect(c[0] - p * 0.62, h / 2 - 0.4, c[0] + p * 0.62, h / 2 + 0.4))
    return [(cs_union(out), 0.8)]


def sack_cs(w, h):
    """A full sack, its neck tied off with two ears."""
    b = se((0, h * 0.42), w / 2, h * 0.42, 2.8, 28)
    return b + poly([(-0.5, h * 0.74), (0.5, h * 0.74), (w * 0.30, h), (0.0, h * 0.90), (-w * 0.30, h)])


def rl_sacks(L, h):
    """The corbel table: full sacks hung close under the eave."""
    us = row(L, 5.4, 0.3)
    s = cs_union([sack_cs(4.2, h - 0.2).translate((u, 0.0)) for u in us])
    tie = cs_union([rect(u - 0.9, h * 0.72, u + 0.9, h * 0.72 + 0.6) for u in us])
    return [(s, 1.0), (off(s, -0.5), 1.6), (tie, 1.6)]


def rl_heads(L, h):
    """Barrel heads in a row: hoop, staves and bung."""
    r = h / 2 - 0.1
    us = row(L, 2 * r + 1.2, 0.3)
    out, st = [], []
    for u in us:
        c = circle((u, h / 2), r, 26)
        out.append(c)
        st += [c - off(c, -0.6), rect(u - 0.35, 0.2, u + 0.35, h - 0.2) ^ c]
    return [(cs_union(out), 1.2), (cs_union(st), 1.8)]


def rl_plain(L, h):
    return []


# ================================================================== windows, shutters, doors
def seg(w, h, rs, n=21):
    r = w / 2
    q = (r * r + rs * rs) / (2 * rs)
    a0 = math.asin(r / q)
    return poly([(-r, 0.0), (r, 0.0)] + [(q * math.sin(a), h - q + q * math.cos(a)) for a in np.linspace(a0, -a0, n)])


def rnd(w, h, n=33):
    r = w / 2
    return poly([(-r, 0.0), (r, 0.0)] + [(r * math.cos(a), h - r + r * math.sin(a)) for a in np.linspace(0, math.pi, n)[1:-1]])


def grid(op, us=(), vs=(), w=0.7):
    b = op.bounds()
    return cs_union([rect(u - w / 2, b[1], u + w / 2, b[3]) for u in us] + [rect(b[0], v - w / 2, b[2], v + w / 2) for v in vs])


def rope_path(pts, t=1.35, pitch=1.6):
    """A rope along a path: (its bed, its strands)."""
    P = np.asarray(pts, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    n = max(3, int(round(s[-1] / pitch)))
    out = []
    for q in (np.arange(n) + 0.5) * s[-1] / n:
        x, y = np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])
        dx, dy = np.interp(q + 0.2, s, P[:, 0]) - np.interp(q - 0.2, s, P[:, 0]), np.interp(q + 0.2, s, P[:, 1]) - np.interp(q - 0.2, s, P[:, 1])
        out.append(ell((x, y), t * 0.78, 0.46, math.degrees(math.atan2(dy, dx)) + 42, 14))
    return line(pts, t, 12), cs_union(out)


def window_store(w=8.2, h=18.0):
    """The top floor: a round-headed light with a rope thrown over it, a turn at the springing and an eye splice
    hanging either side; two full sacks carry the sill."""
    r = w / 2
    op = rnd(w, h)
    vs = h - r
    g = grid(op, (0.0,), (vs * 0.36, vs * 0.72)) ^ rect(-r, 0, r, vs)
    g = g + rect(-r, vs - 0.45, r, vs + 0.45) + bar((0, vs), (0, h), 0.7)
    R = r + 1.75
    path = [(-R - 0.4, vs - 5.6)] + [(-R, vs - 3.0)] + [(R * math.cos(a), vs + R * math.sin(a)) for a in np.linspace(math.pi, 0, 29)] + [(R, vs - 3.0), (R + 0.4, vs - 5.6)]
    bed, st = rope_path(path, 1.5)
    eyes = cs_union([circle((sg * (R + 0.3), vs - 7.0), 1.75, 22) - circle((sg * (R + 0.3), vs - 7.0), 0.75, 14) for sg in (-1, 1)])
    jam = op.offset(1.1, RND) ^ above(0.0)
    knot = circle((0, h + 1.75), 1.75, 20)
    sill = rect(-r - 1.9, -1.2, r + 1.9, 0.05)
    sk = cs_union([sack_cs(3.2, 3.6).translate((sg * (r - 0.6), -4.6)) for sg in (-1, 1)])
    return _insert(op, op, [(g, -0.6)], [(jam - op, 0.6), (bed - op, 1.0), (st - op, 1.4), (eyes - op, 1.0), (knot - op, 1.8), (sill, 1.6), (sk, 1.0)], top=h + 3.5, bottom=-4.6)


def window_hook(w=7.4, h=19.0):
    """The towers: a tall light under a pointed head made by two box hooks, their shanks the jambs and their
    points meeting over the crown."""
    r = w / 2
    vs = h - 5.4
    side = [(r * (1 - t ** 2.0), vs + 5.4 * t ** 0.9) for t in np.linspace(0, 1, 13)]
    op = poly([(-r, 0), (r, 0)] + side + [(-x, y) for x, y in side[::-1][1:]])
    g = grid(op, (0.0,), (vs * 0.33, vs * 0.66)) ^ rect(-r, 0, r, vs)
    g = g + rect(-r, vs - 0.45, r, vs + 0.45) + bar((0, vs), (0, h), 0.7)
    a = r + 1.25
    def hk(sg):
        P = [(sg * a, 0.6), (sg * a, vs - 0.2)] + [(sg * (x + 1.25 + 0.55 * math.sin(k / 12 * math.pi)), y + 0.7) for k, (x, y) in enumerate(side)][1:-1] + [(sg * 0.9, h + 1.5), (sg * 1.5, h + 3.0), (sg * 2.9, h + 3.7)]
        return line(P, 1.35, 12)
    grip = cs_union([rect(sg * a - 1.9, 0.0, sg * a + 1.9, 1.7) for sg in (-1, 1)])
    jam = op.offset(1.0, RND) ^ above(0.0)
    fill = poly([(-1.6, h + 0.2), (1.6, h + 0.2), (1.4, h + 3.0), (0, h + 3.6), (-1.4, h + 3.0)])
    hub = circle((0, h + 2.0), 1.15, 16)
    sill = rect(-r - 2.8, -1.3, r + 2.8, 0.05)
    return _insert(op, op, [(g, -0.6)], [(jam - op, 0.6), (hk(-1) + hk(1) - op, 1.4), (fill - op, 0.8), (hub, 1.8), (grip - op, 1.8), (sill, 1.2)], top=h + 4.4, bottom=-1.3)


def window_cask(r=4.9):
    """The eye over each gate: the head of a cask, staves for bars, two hoops and their rivets for a frame."""
    op = circle((0, 0), r, 48)
    bars = cs_union([rect(u - 0.35, -r, u + 0.35, r) for u in (-r / 2.4, r / 2.4)] + [rect(-r, -0.55, r, 0.55)])
    h1, h2 = circle((0, 0), r + 1.3, 56), circle((0, 0), r + 2.9, 56)
    riv = cs_union([circle(((r + 2.1) * math.cos(a), (r + 2.1) * math.sin(a)), 0.5, 10) for a in np.arange(12) * math.pi / 6 + math.pi / 12])
    return _insert(op, op, [(bars, -0.6)], [(h2 - op, 0.6), (h1 - op, 1.4), (h2 - off(h2, -0.8), 1.0), (riv, 1.4)], top=r + 2.9, bottom=-r - 2.9)


PLT = 0.8                                            # the stone surround: four layers, then the black iron


def _iron(op, plate, joints, leaves, straps, rivets, extra=(), letters=None, top=None, bottom=0.0, over=0.4):
    """A shuttered opening: a plug and a flat stone surround in one colour, iron leaves over them in black.
    ``leaves`` = [(u hinge, u free, lift)]; a leaf with a lift stands ajar, its free edge that far out. ``straps``
    and ``rivets`` lie on the leaves, ``extra`` = [(cs, w1)] more ironwork, ``letters`` cut through to the stone."""
    lid = off(op, over) ^ above(op.bounds()[1])
    plug = off(op, -CLR)
    rb = off(lid, 0.45) - lid
    stone = ext(plug, -PL, 0.0) + ext(plate + op, 0.0, PLT) - ext((joints - lid) + rb, PLT - 0.4, 9.0)
    b = op.bounds()
    iron = [ext(lid, PLT - 0.01, PLT + 0.4)]
    M3 = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])
    for uh, uf, lift in leaves:
        sg = 1 if uf > uh else -1
        prof = lambda e: poly([(uh, PLT + 0.2), (uf, PLT + 0.2), (uf, PLT + 0.8 + lift + e), (uh, PLT + 0.8 + e)])
        cell = rect(min(uh, uf), b[1] - 1, max(uh, uf), b[3] + 1) ^ lid
        for cs, e in ((cell, 0.0), (straps ^ cell, 0.6), (cell - off(cell, -0.8), 0.4), (rivets ^ cell, 0.8)):
            if not cs.is_empty():
                iron.append(ext(cs, 0.0, 9.0) ^ M.extrude(prof(e), 200).transform(M3).translate([0, 100, 0]))
    iron = many(iron)
    if letters is not None:
        iron = iron - ext(letters, PLT, 9.0)
    iron = iron + many([ext(c, PLT - 0.01, w1) for c, w1 in extra])
    s = _one_piece([ext(plug, -PL, -PL + 0.4)], [stone + iron], op, plug, PL, b[3] if top is None else top, bottom)
    s["stone"], s["iron"] = stone, iron
    return s


def _vous(op, h0, d, n, R0, c):
    """Radial joints for a flat surround over ``op``: n joints about ``c`` above h0."""
    return cs_union([bar((c[0] + R0 * math.cos(a), c[1] + R0 * math.sin(a)), (c[0] + 60 * math.cos(a), c[1] + 60 * math.sin(a)), 0.45) for a in np.linspace(math.pi * 0.5 - d, math.pi * 0.5 + d, n)]) ^ above(h0)


def strap(u0, u1, v, t=1.2, curl=1.0):
    """A strap hinge from the pintle at u0, forked at u1 into two hooks."""
    sg = 1 if u1 > u0 else -1
    e = u1 - sg * 1.2
    out = [bar((u0, v), (e, v), t), circle((u0 + sg * 0.5, v), t * 0.85, 14)]
    for s2 in (-1, 1):
        out.append(curve(lambda x: (e + sg * (1.7 * math.sin(x * 2.4)) * curl, v + s2 * (1.35 * (1 - math.cos(x * 2.4))) * curl), 0.0, 1.0, 0.8, 9))
    return cs_union(out)


def quoined(op, w, h, base, ears=((0.0, 3.4), (6.8, 10.2)), e=1.6, a=1.9):
    """A flat stone surround: long and short blocks up the jambs."""
    r = w / 2
    s = (op.offset(a, RND) ^ above(base))
    for v0, v1 in ears:
        s = s + rect(-r - a - e, v0, r + a + e, v1)
    j = cs_union([rect(-99, v - 0.22, 99, v + 0.22) for q in ears for v in q if v > 0.5])
    return s, j


def shutter_pair(w=13.6, h=20.0, ajar=None, no=None):
    """The second floor: a pair of iron leaves in a surround of long and short stones, the head a flat arch with a
    stone like a tied sack for its key. ``ajar``: which leaf stands open. ``no``: letters cut in the leaves."""
    r = w / 2
    op = seg(w, h, 2.6)
    s, j = quoined(op, w, h, 0.0, ((0.0, 3.2), (6.6, 9.8), (13.2, 16.4)))
    s = s + (seg(w + 7.6, h + 3.6, 2.9) ^ above(h - 2.6)) + sack_cs(5.2, 6.6).translate((0, h - 0.6)) + rect(-r - 2.6, -1.8, r + 2.6, 0.1)
    j = j + (_vous(op, h - 2.6, 0.62, 8, 6.0, (0, h - 14.0)) - sack_cs(6.0, 7.4).translate((0, h - 1.0)))
    st = cs_union([strap(sg * (r - 0.1), sg * 1.7, v) for sg in (-1, 1) for v in (3.6, h - 5.6)] + [rect(-r, h * 0.5 - 0.5, r, h * 0.5 + 0.5)] * (no is None))
    rv = cs_union([circle((sg * u, v), 0.42, 8) for sg in (-1, 1) for u in (1.0, r - 0.5) for v in ((h * 0.5,) if no is None else ())] or [circle((0, -50), 0.1, 8)])
    L = [(-r - 0.4, -0.25, 2.6 if ajar == -1 else 0.0), (r + 0.4, 0.25, 2.6 if ajar == 1 else 0.0)]
    lt = text(no, 5.0, 0.56, 1.0, 0.8).translate((0, h * 0.5 - 2.6)) if no else None
    x = [(cs_union([circle((sg * 1.5, h * 0.5 + 2.2), 0.9, 14) for sg in (-1, 1)]), PLT + 1.4)] if no is None and ajar is None else []
    return _iron(op, s, j, L, st, rv, x, lt, top=h + 6.0, bottom=-1.8)


def shutter_one(w=8.6, h=16.4, side=1, ajar=False):
    """A single leaf on a long strap, a cross batten on it like the lid of a case."""
    r = w / 2
    op = rnd(w, h, 25) if False else seg(w, h, 2.2)
    s, j = quoined(op, w, h, 0.0, ((0.0, 2.8), (5.6, 8.4), (11.2, 14.0)), 1.3, 1.5)
    s = s + (seg(w + 4.6, h + 2.6, 2.6) ^ above(h - 2.0)) + rect(-r - 2.0, -1.6, r + 2.0, 0.1)
    j = j + _vous(op, h - 2.0, 0.55, 6, 5.0, (0, h - 9.0))
    st = cs_union([strap(side * (r - 0.1), -side * (r - 2.2), v) for v in (2.9, h - 4.2)] + [bar((-r, 2.9), (r, h - 4.2), 0.9), bar((r, 2.9), (-r, h - 4.2), 0.9)])
    rv = circle((0, (h - 1.3) / 2), 0.9, 12)
    return _iron(op, s, j, [(side * (r + 0.4), -side * (r + 0.4), 3.0 if ajar else 0.0)], st, rv, (), None, top=h + 2.6, bottom=-1.6)


def shutter_low(w=15.0, h=13.0):
    """The street windows: four narrow leaves folded across, a drop bar in its keepers, the head flat stones cut to
    a stepped key."""
    r = w / 2
    op = rect(-r, 0, r, h)
    s = rect(-r - 2.0, -1.8, r + 2.0, h + 3.2) + rect(-r - 3.6, -1.8, r + 3.6, 0.6) + rect(-2.4, h, 2.4, h + 4.8) + rect(-r - 3.4, h, r + 3.4, h + 3.2)
    j = _vous(op, h, 0.75, 8, 4.0, (0, h - 9.0)) - rect(-2.9, h, 2.9, h + 9)
    q = w / 4
    st = cs_union([rect(-r, v - 0.45, r, v + 0.45) for v in (2.0, h - 2.0)])
    rv = cs_union([circle((u, v), 0.45, 8) for u in (-r + q / 2, -q / 2, q / 2, r - q / 2) for v in (2.0, h - 2.0)])
    keep = cs_union([rect(sg * (r - 1.6) - 0.8, h * 0.5 - 1.5, sg * (r - 1.6) + 0.8, h * 0.5 + 1.5) for sg in (-1, 1)])
    x = [(rect(-r - 0.1, h * 0.5 - 0.75, r + 0.1, h * 0.5 + 0.75), PLT + 1.4), (keep, PLT + 2.0)]
    L = [(-r - 0.4, -q - 0.1, 0.0), (-q + 0.1, -0.2, 0.0), (0.2, q - 0.1, 0.0), (q + 0.1, r + 0.4, 0.0)]
    return _iron(op, s, j, L, st, rv, x, None, top=h + 4.8, bottom=-1.8)


def door_dock(w=18.6, h=20.6, name="1"):
    """The dock doors: a pair of iron-bound leaves under a flat arch, a great crossed strap on each and the store's
    number cut through a plate at the middle."""
    r = w / 2
    op = seg(w, h, 2.8)
    s = (op.offset(1.9, RND) ^ above(0.0)) + (seg(w + 6.4, h + 2.6, 3.0) ^ above(h - 3.2)) + rect(-r - 3.2, 0, r + 3.2, 3.2) + poly([(-2.2, h - 0.6), (2.2, h - 0.6), (2.9, h + 3.6), (-2.9, h + 3.6)])
    j = _vous(op, h - 3.2, 0.62, 10, 6.0, (0, h - 17.0)) + rect(-99, 3.0, 99, 3.45)
    c = (0, h * 0.46)
    st = cs_union([bar((sg * 0.6, 1.6), (sg * (r - 0.4), h - 4.4), 1.2) for sg in (-1, 1)] + [bar((sg * (r - 0.4), 1.6), (sg * 0.6, h - 4.4), 1.2) for sg in (-1, 1)] + [rect(-r, 0.4, r, 1.6), rect(-r, h - 4.4, r, h - 3.2)])
    rv = cs_union([circle((sg * u, v), 0.5, 8) for sg in (-1, 1) for u in np.linspace(1.4, r - 1.2, 4) for v in (1.0, h - 3.8)])
    pl = circle((0, h * 0.46), 3.9, 32)
    lt = text(name, 4.4, 0.7, 1.2, 0.9).translate((0, h * 0.46 - 2.2))
    d = _iron(op, s, j, [(-r - 0.4, -0.25, 0.0), (r + 0.4, 0.25, 0.0)], st - off(pl, 0.5), rv, [(pl - lt, PLT + 1.8), (band(pl, -0.8, 0.0), PLT + 2.2)], lt, top=h + 3.6)
    b = d["cut"].bounds()
    d["cut"] = d["cut"] + rect(b[0], b[3] - 3.4, b[2], b[3])                  # (the hole in the wall has a straight head, which bridges cleanly)
    return d


def door_load(w=12.4, h=21.4, ajar=None):
    """The loading doors, one over another under the hoist: tall leaves of upright boards in an iron frame, a sill
    plate worn hollow, the head a hook stone from which the beam seems to grow."""
    r = w / 2
    op = rect(-r, 0, r, h)
    s = rect(-r - 1.9, -1.6, r + 1.9, h + 1.9) + poly([(-r - 1.9, h - 1.0), (-r - 3.4, h + 1.9), (r + 3.4, h + 1.9), (r + 1.9, h - 1.0)]) + rect(-r - 3.4, h + 1.8, r + 3.4, h + 3.8) + rect(-r - 3.4, -1.6, r + 3.4, 0.6)
    j = cs_union([rect(-99, v - 0.22, 99, v + 0.22) for v in (5.6, 10.6, 15.6)] + [rect(-0.22, h + 0.4, 0.22, 99), rect(-99, h + 1.6, 99, h + 2.05)])
    bd = cs_union([rect(sg * u - 0.3, 1.2, sg * u + 0.3, h - 1.2) for sg in (-1, 1) for u in np.linspace(1.5, r - 1.3, 3)])
    st = bd + cs_union([strap(sg * (r - 0.1), sg * 1.5, v) for sg in (-1, 1) for v in (3.2, h * 0.5, h - 3.6)])
    rv = cs_union([circle((sg * (r - 0.6), v), 0.5, 8) for sg in (-1, 1) for v in (3.2, h * 0.5, h - 3.6)])
    L = [(-r - 0.4, -0.25, 3.2 if ajar in (-1, 0) else 0.0), (r + 0.4, 0.25, 3.2 if ajar in (1, 0) else 0.0)]
    return _iron(op, s, j, L, st, rv, (), None, top=h + 3.8, bottom=-1.6)


def door_yard(w=11.6, h=23.0):
    """The iron door beside each gate: one leaf of plate with a barred spy light, studs all over and a hook for its
    pull; its arch of cut stones springs from two little casks."""
    r = w / 2
    op = rnd(w, h, 41)
    vs = h - r
    s = (op.offset(3.6, RND) ^ above(vs)) + rect(-r - 2.6, 0, r + 2.6, vs + 0.1) + rect(-r - 3.8, 0, r + 3.8, 3.4)
    cask = cs_union([se((sg * (r + 2.0), vs - 2.4), 2.2, 2.9, 3.0, 24) for sg in (-1, 1)])
    s = s + cask + poly([(-1.7, h), (1.7, h), (2.5, h + 5.0), (-2.5, h + 5.0)])
    j = (_vous(op, vs + 0.4, 1.35, 10, r, (0, vs)) - poly([(-2.0, h), (2.0, h), (2.9, h + 5.2), (-2.9, h + 5.2)])) + cs_union([rect(-99, v, 99, v + 0.45) for v in (3.2, 7.4)]) + (cs_union([rect(-99, vs - 2.4 + q - 0.22, 99, vs - 2.4 + q + 0.22) for q in (-1.4, 1.4)]) ^ cask)
    spy = rect(-2.6, vs - 1.2, 2.6, vs + 2.2)
    stud = cs_union([circle((u, v), 0.5, 8) for u in np.linspace(-r + 1.6, r - 1.6, 4) for v in np.arange(2.0, vs - 6.0, 3.0)])
    pull = hook_cs(6.0, 1.1).translate((r - 2.9, vs - 13.6))
    stud = stud - off(pull, 1.0) - rect(r - 4.6, vs - 14.2, r, vs - 6.8)
    st = cs_union([strap(-(r - 0.1), r - 2.4, v) for v in (vs - 3.6, )]) + band(spy, 0.0, 0.8)
    x = [(cs_union([rect(u - 0.4, vs - 1.3, u + 0.4, vs + 2.3) for u in (-1.5, 0.0, 1.5)]), PLT + 1.4), (pull, PLT + 1.8)]
    return _iron(op, s, j, [(-r - 0.4, r + 0.4, 0.0)], st, stud, x, None, top=h + 5.0)


def door_office(w=10.6, h=23.4):
    """The office door: two glazed leaves and a fanlight like a cart wheel, between columns of stacked casks, under a
    board lettered OFFICE on two hanging sacks."""
    r = w / 2
    vs = h - r
    op = rnd(w, h, 41)
    tl = vs - 0.5
    leaves = cs_union([rect(min(sg * 0.25, sg * (r - 0.5)), 0.3, max(sg * 0.25, sg * (r - 0.5)), tl) for sg in (-1, 1)])
    u = (r + 0.1) / 2
    lt = cs_union([sack_cs(3.3, tl - 8.4).translate((sg * u, 7.4)) for sg in (-1, 1)])
    fan = circle((0, vs), r - 0.7, 48) ^ above(vs + 0.7)
    wheel = circle((0, vs), 1.6, 24) + cs_union([bar((0, vs), (r * math.cos(a), vs + r * math.sin(a)), 0.75) for a in np.linspace(0, math.pi, 6)[1:-1]])
    pan = cs_union([rect(sg * u - 1.7, 1.2, sg * u + 1.7, 6.2) for sg in (-1, 1)])
    cr = cs_union([bar((sg * u - 1.4, 1.5), (sg * u + 1.4, 5.9), 0.8) + bar((sg * u + 1.4, 1.5), (sg * u - 1.4, 5.9), 0.8) for sg in (-1, 1)])
    col, hoop = [], []
    a = r + 2.7
    for sg in (-1, 1):
        for k in range(3):
            c = (sg * a, 2.0 + 6.4 * k + 3.2)
            b = se(c, 2.1, 3.15, 3.2, 28)
            col.append(b)
            hoop += [b ^ rect(-99, c[1] + q - 0.45, 99, c[1] + q + 0.45) for q in (-1.9, 1.9)]
    vb = 21.2
    base = cs_union([rect(sg * a - 2.5, 0.0, sg * a + 2.5, 2.0) for sg in (-1, 1)])
    jam = (op.offset(1.0, RND) ^ above(0.0)) + cs_union([rect(min(sg * r, sg * (a + 2.1)), 0, max(sg * r, sg * (a + 2.1)), vb + 1) for sg in (-1, 1)])
    brd = rect(-a - 3.0, vb + 3.4, a + 3.0, vb + 10.4)
    sk = cs_union([sack_cs(4.2, 4.6).translate((sg * a, vb - 0.9)) for sg in (-1, 1)])
    crest = cs_union([hook_cs(6.4, 1.1).translate((0, -1.0)).rotate(sg * 52).translate((sg * 0.6, vb + 11.0)) for sg in (-1, 1)]) ^ rect(-99, vb + 10.0, 99, vb + 14.6)
    back = poly([(-6.4, vb + 10.3), (6.4, vb + 10.3), (3.4, vb + 14.6), (-3.4, vb + 14.6)])
    return _insert(op, lt + fan, [(leaves - lt, -0.6), (band(pan, -0.5, 0.0) + (cr ^ pan), -0.2), (band(lt, 0.0, 0.6) ^ leaves, -0.2), (wheel ^ fan.offset(0.2), -0.6), (rect(-r, tl - 0.3, r, tl + 1.3), 0.0)],
                   [(jam - op, 0.6), (cs_union(col) - op, 1.4), (cs_union(hoop) - op, 1.8), (base - op, 1.8), (sk - op, 1.2), (brd, 1.0), (band(brd, -0.7, 0.0), 1.8), (back, 0.6), ((crest ^ back.offset(0.6)), 1.4)], top=vb + 14.6)


# ================================================================== the track arch
ARCH = dict(a=31.5, vs=59.8, rise=18.4, W=39.2, H=87.4, p=3.4)     # half width, springing and rise of the opening; the panel; how square its shoulders


def arch_op(d=0.0):
    """The track's opening, let out by ``d``: straight sides under a full, flat-shouldered arch."""
    a, vs, q = ARCH["a"], ARCH["vs"], ARCH["rise"]
    t = np.linspace(0, math.pi, 81)
    f = lambda x: np.sign(x) * np.abs(x) ** (2 / ARCH["p"])
    c = poly([(-a, -20.0), (a, -20.0)] + [(a * f(math.cos(x)), vs + q * abs(math.sin(x)) ** (2 / ARCH["p"])) for x in t])
    return c.offset(d, RND, 2.0, 96) if d else c


def _radials(n, w, lo=0.0):
    """Joints square to the arch, n of them round the head."""
    a, vs, q = ARCH["a"], ARCH["vs"], ARCH["rise"]
    P = np.array([(x, y) for x, y in arch_op(3.0).to_polygons()[0] if y > vs - 0.5])
    P = P[np.argsort(-np.arctan2(P[:, 1] - vs + 6, P[:, 0]))]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    out = []
    for k in range(n + 1):
        x = s[-1] * k / n
        p, e = np.array([np.interp(x, s, P[:, i]) for i in (0, 1)]), np.array([np.interp(min(x + 1.0, s[-1]), s, P[:, i]) - np.interp(max(x - 1.0, 0), s, P[:, i]) for i in (0, 1)])
        e = e / np.hypot(*e)
        m = np.array([-e[1], e[0]])
        out.append(bar(p - m * 9, p + m * 9, w))
    return cs_union(out)


def wing(sg):
    """One wing of the winged wheel: five feathers swept out from the hub."""
    out = []
    for k, (L, a) in enumerate(((18.0, 6.0), (16.0, -2.0), (13.0, -11.0), (9.6, -22.0))):
        t = np.linspace(0, 1, 9)
        th = math.radians(a)
        P = [(2.2 + L * x * math.cos(th) , L * x * math.sin(th) + 1.5 * math.sin(x * math.pi * 0.8)) for x in t]
        up = [(x, y + 0.95 * (1 - (q ** 3))) for (x, y), q in zip(P, t)]
        dn = [(x, y - 0.95 * (1 - (q ** 4))) for (x, y), q in zip(P, t)]
        out.append(poly(up + dn[::-1]))
    m = cs_union(out)
    return m if sg > 0 else m.mirror((1.0, 0.0))


CH = 5.6                                             # where the arch panel's red brick gives way to stone


def arch_panel(seed=0):
    """The track arch, one panel printed on its back: four receding orders of moulded brick, a stone hood over
    them, stone imposts and feet, and a keystone carved with a winged wheel. (solid, its part above ``CH``)."""
    W, H, vs, crown = ARCH["W"], ARCH["H"], ARCH["vs"], ARCH["vs"] + ARCH["rise"]
    pan, fld = rect(-W, 0, W, H), rect(-37.85, 0, 37.85, H)
    A = lambda d: arch_op(d) ^ rect(-60, -1, 60, 200)
    m = ext(pan - A(0), 0.0, 2.6) + ext(pan - A(1.6), 2.59, 4.0)
    rj = _radials(46, 0.45) ^ above(vs)
    cj = cs_union([rect(-99, v, 99, v + 0.4) for v in np.arange(1.8, vs - 1, 1.8)])
    hood = (A(6.35) - A(4.7)) ^ fld
    m = m + brick((fld - A(6.5)) ^ above(vs - 1.4), 0.0).translate([0, 0, 4.0])
    m = m + ext(fld ^ (A(6.5) - A(3.1)), 3.9, 4.8) - ext((rj + cj) ^ (A(3.1) - A(1.6)), 3.6, 9.0)
    m = m + ext((A(4.6) - A(3.4)) ^ fld, 4.7, 5.4)
    m = m - ext((rj + cj) ^ (A(1.6) - A(0.0)), 2.2, 2.7)
    hv = ext(hood, 4.0, 6.8)
    rb = _radials(23, 0.5)
    blk = cs_union([c for i, c in enumerate(sorted(((A(6.35) - A(4.7)) ^ above(vs + 1.6) - rb).decompose(), key=lambda c: c.bounds()[0])) if i % 2 == 0])
    hv = hv + ext(blk, 6.7, 7.4) - ext(rb ^ hood ^ above(vs + 1), 6.4, 9)
    imp, ft = [], []
    for sg in (-1, 1):
        for a, b, v0, v1, w1 in ((31.5, 37.85, vs - 3.4, vs - 2.2, 6.4), (31.5, 37.85, vs - 2.3, vs + 0.2, 7.4), (31.5, 37.85, vs + 0.1, vs + 1.4, 8.2)):
            imp.append(ext(rect(min(sg * a, sg * b), v0, max(sg * a, sg * b), v1), 2.0, w1))
        ft.append(ext(rect(min(sg * 31.5, sg * 37.85), 0, max(sg * 31.5, sg * 37.85), 7.0), 2.0, 7.4) + ext(rect(min(sg * 31.5, sg * 37.85), 0, max(sg * 31.5, sg * 37.85), 8.4), 2.0, 6.6))
        ft.append(ext(cs_union([bar((sg * (34.7 + p), 1.6), (sg * (34.7 - p), 5.6), 0.9) for p in (-1.8, 1.8)]), 7.3, 8.0))
    key = poly([(-4.4, crown), (4.4, crown), (5.8, H - 0.2), (-5.8, H - 0.2)])
    hub = (0.0, crown + 4.7)
    wheel = circle(hub, 3.8, 40)
    sp = cs_union([bar(hub, (hub[0] + 3.4 * math.cos(a), hub[1] + 3.4 * math.sin(a)), 0.75) for a in np.arange(6) * math.pi / 3 + math.pi / 6])
    kv = ext(key, 0.0, 7.4) + ext(cs_union([wing(sg) for sg in (-1, 1)]).translate((0, crown + 5.0)) ^ rect(-60, 0, 60, H - 0.1), 4.0, 8.0) + ext(wheel, 5.0, 8.2) + ext(wheel - circle(hub, 2.95, 36), 8.1, 9.2) + ext(sp + circle(hub, 1.1, 16), 8.1, 9.0)
    m = many([m, hv, kv] + imp + ft)
    top = many([hv, kv] + imp + ft).trim_by_plane([0, 0, 1.0], CH)
    return m, top


def gate(W=24.8):
    """One iron gate, folded back: a plated foot under crossed straps, uprights with spear heads, a roundel with a
    box hook at the lock. u = 0 is the hinge. (black solid, yellow solid)."""
    topv = lambda u: 51.6 + 5.2 * (u / W) ** 1.7
    us = np.linspace(0, W, 15)
    out = poly([(0, 0), (W, 0)] + [(u, topv(u)) for u in us[::-1]])
    fr = out - off(out, -1.9)
    rail = rect(0, 17.0, W, 19.0) + rect(0, 33.4, W, 35.0)
    bars_ = cs_union([rect(u - 0.65, 17.5, u + 0.65, topv(u) + 2.0) for u in np.linspace(0.95, W - 0.95, 8)])
    sp = cs_union([poly([(u - 1.15, topv(u) + 1.0), (u, topv(u) + 0.2), (u + 1.15, topv(u) + 1.0), (u, topv(u) + 4.4)]) for u in np.linspace(0.95, W - 0.95, 8)[:]])
    sheet = rect(0, 0, W, 18.0)
    x = bar((1.6, 1.6), (W - 1.6, 16.6), 1.3) + bar((1.6, 16.6), (W - 1.6, 1.6), 1.3)
    c = (W / 2, 26.2)
    curls = cs_union([circle((c[0] + sg * 8.4, c[1]), 2.2, 24) - circle((c[0] + sg * 8.4, c[1]), 1.1, 20) for sg in (-1, 1)])
    disc = circle(c, 6.4, 44)
    hinge = cs_union([rect(0.0, v - 1.1, 8.0, v + 1.1) + circle((8.0, v), 1.5, 16) for v in (4.6, 45.0)])
    lo = ext(sheet, 0.0, 0.8) + ext(fr + rail + bars_ + sp + curls + disc, 0.0, 1.6) + ext((x + circle((W / 2, 9.1), 2.2, 24)), 0.0, 1.6) + ext(hinge, 0.0, 1.6)
    hi = ext((disc - circle(c, 5.5, 40)) + cargo_hook(9.4).translate((c[0], c[1] - 4.6)), 1.59, 2.4)
    return lo, hi


# ================================================================== the painted signs: (board, relief)
def border(b, a=0.9, w=0.8):
    return off(b, -a) - off(b, -a - w)


def sign_front():
    """DOCKETT TERMINAL STORES on the gable between the towers, the date in its stepped head."""
    b = rect(-36, 0, 36, 42.6) + rect(-26, 42.5, 26, 46.4) + rect(-13.6, 46.3, 13.6, 52.4)
    for sg in (-1, 1):
        for x, y, r in ((36, 42.6, 2.6), (13.6, 52.4, 1.8)):
            b = b - circle((sg * x, y), r, 24)
    t = fit("DOCKETT", 12.8, 62.0).translate((0, 27.6)) + fit("TERMINAL", 9.6, 64.0).translate((0, 15.4)) + fit("STORES", 9.6, 51.0).translate((0, 3.2))
    t = t + cs_union([poly([(sg * 28.6, 8.0), (sg * 30.6, 6.0), (sg * 32.6, 8.0), (sg * 30.6, 10.0)]) for sg in (-1, 1)])
    return b, border(b) + t + text("1891", 5.6, 0.66, 1.2, 0.9, 1.1).translate((0, 44.6))


OFFICE_V = 21.2 + 3.4 + 0.85                         # the foot of the office's own little sign, above its sill


def sign_office():
    """OFFICE, let into the board over the door."""
    b = rect(-10.05, 0, 10.05, 5.3)
    return b, text("OFFICE", 4.3, 0.70, 1.0, 0.8, 0.9).translate((0, 0.5))


def sign_long(L=177.0, h=15.0):
    b = rect(-L / 2, 0, L / 2, h)
    for x in (-L / 2, L / 2):
        for y in (0, h):
            b = b - circle((x, y), 2.0, 20)
    return b, border(b) + fit("DOCKETT TERMINAL STORES", 9.2, L - 14.0).translate((0, 2.9))


def _board(w=36.6, h=34.0, c=2.4):
    b = rect(-w / 2, 0, w / 2, h)
    return b - cs_union([poly([(sx * w / 2, y0), (sx * (w / 2 - c), y0), (sx * w / 2, y0 + (c if y0 == 0 else -c))]) for sx in (-1, 1) for y0 in (0, h)])


def sign_coffee():
    b = _board()
    x = -4.6
    v = 10.6
    body = poly([(x - 5.4, v), (x + 5.4, v), (x + 3.5, v + 10.6), (x - 3.5, v + 10.6)])
    lid = (circle((x, v + 11.0), 3.6, 32) ^ above(v + 11.4)) + circle((x, v + 15.4), 0.95, 14)
    spout = poly([(x - 4.6, v + 3.6), (x - 9.6, v + 10.4), (x - 7.4, v + 10.4), (x - 4.0, v + 7.4)])
    ear = se((x + 5.6, v + 6.0), 3.8, 3.9, 2.4, 32) - se((x + 5.4, v + 6.0), 2.4, 2.5, 2.4, 28) - poly([(x - 5.4, v), (x + 5.4, v), (x + 3.5, v + 10.6), (x - 3.5, v + 10.6)])
    pot = body - rect(-20, v + 1.6, 20, v + 2.4) - rect(-20, v + 8.4, 20, v + 9.2) + lid + spout + ear
    cx = 10.4
    cup = (se((cx, v + 5.6), 3.6, 4.4, 2.6, 32) ^ rect(-99, v + 1.4, 99, v + 5.6)) + rect(cx - 5.0, v - 0.5, cx + 5.0, v + 0.5) + (circle((cx + 3.9, v + 4.0), 1.7, 18) - circle((cx + 3.9, v + 4.0), 0.85, 14) - rect(cx - 3, v, cx + 3.4, v + 9))
    st = cs_union([curve(lambda t, u=u: (u + 0.8 * math.sin(t * 6.2), v + 7.2 + 6.0 * t), 0, 1, 0.85, 14) for u in (cx - 1.7, cx + 1.7)])
    return b, border(b) + (pot + cup + st).translate((0, -v)).scale((1.06, 1.06)).translate((0, 12.0)) + fit("COFFEE", 7.4, 31.2).translate((0, 2.7))


def sign_tea():
    b = _board()
    v = 19.6
    bowl = poly([(-5.0, v + 7.0), (5.0, v + 7.0), (4.2, v + 3.4), (1.9, v + 1.5), (-1.9, v + 1.5), (-4.2, v + 3.4)]) + rect(-5.8, v + 6.2, 5.8, v + 7.4) + rect(-3.2, v - 0.2, 3.2, v + 1.0) + rect(-1.5, v + 0.8, 1.5, v + 1.8)
    pes = bar((1.4, v + 7.0), (5.6, v + 11.2), 1.5) + circle((5.9, v + 11.4), 1.25, 16)
    lf = []
    for sg in (-1, 1):
        stem = lambda t, sg=sg: (sg * (6.9 + 5.4 * t), v + 0.6 + 7.4 * t ** 0.7)
        lf.append(curve(stem, 0, 1, 0.8, 12))
        for t, a, s2 in ((0.18, 100, 1), (0.42, 105, 1), (0.36, -20, -1), (0.66, -10, -1), (0.72, 110, 1), (1.0, 42, 0)):
            p = stem(t)
            q = math.radians(a)
            d = (sg * math.cos(q), math.sin(q))
            lf.append(ell((p[0] + d[0] * 1.9, p[1] + d[1] * 1.9), 2.1, 0.95, math.degrees(math.atan2(d[1], d[0])), 16))
    return b, border(b) + bowl + pes + _fillet(cs_union(lf), 0.45) + fit("TEA AND", 6.6, 31.4, T=0.98).translate((0, 10.8)) + fit("SPICE", 6.6, 27.0).translate((0, 2.7))


def sign_cloth():
    """Big open shears over CLOTH."""
    b = _board()
    c = np.array((-1.6, 21.8))
    out = []
    for sg in (-1, 1):
        a = math.radians(13.0 * sg)
        d, m = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]) * sg
        P = lambda x, y: tuple(c + d * x + m * y)
        out.append(poly([P(-3.0, -1.3), P(3.0, -1.5), P(16.4, 0.7), P(16.6, 1.3), P(3.0, 1.6), P(-3.0, 1.4)]))
        e = c - d * 9.4 + np.array([0.0, -sg * 2.6])
        out.append(line([P(-2.6, 0.0), tuple(c - d * 5.4 + np.array([0.0, -sg * 0.6])), tuple(e + np.array([2.6, sg * 1.0]))], 2.4))
        out.append(se(e, 4.2, 3.5, 2.2, 32) - se(e, 2.5, 1.9, 2.2, 28))
    gap = bar(tuple(c + (1.5, 0.0)), tuple(c + (17.0, 0.0)), 0.8)
    return b, border(b) + (cs_union(out) - gap - circle(c, 0.8, 14)) + fit("CLOTH", 8.6, 30.8).translate((0, 2.8))


def sign_chairs():
    """A rocking chair over CHAIRS."""
    b = _board()
    rk = curve(lambda t: (-8.4 + 17.4 * t, 0.7 + 3.4 * (2 * t - 1) ** 2), 0, 1, 1.5, 22)
    ch = rk + bar((-4.6, 1.8), (-4.0, 8.4), 1.5) + bar((4.8, 1.4), (4.2, 8.4), 1.5) + rect(-5.6, 7.4, 5.6, 9.2)
    for q in (-4.9, -1.6):
        ch = ch + curve(lambda t, q=q: (q - 2.6 * t - 0.9 * math.sin(3.1 * t), 8.2 + 10.4 * t), 0, 1, 1.3, 14)
    ch = ch + bar((-7.9, 18.4), (-3.9, 18.4), 1.9) + bar((-3.0, 13.4), (4.6, 13.4), 1.3) + bar((4.3, 8.6), (4.7, 13.0), 1.4) + bar((-6.6, 14.0), (-3.4, 14.0), 1.1)
    return b, border(b) + ch.translate((0.6, 11.8)) + fit("CHAIRS", 7.4, 31.2, T=1.2).translate((0, 2.7))


def sign_mark():
    """The company's mark on the gable behind: a packing case going up on the hook of a pulley block, STORAGE on
    the board below."""
    c = (0.0, 32.4)
    b = rect(-36, 0, 36, 13.8) + circle(c, 20.6, 80) + poly([(-31, 13.7), (31, 13.7), (19, 25), (-19, 25)])
    rg = circle(c, 19.6, 80) - circle(c, 17.8, 80)
    blk = circle((0, 45.0), 3.3, 32) - circle((0, 45.0), 1.9, 24) + circle((0, 45.0), 0.9, 14) + rect(-0.9, 47.8, 0.9, 50.4)
    hk = cargo_hook(9.6, eye=False).translate((0, 32.9))
    sl = cs_union([bar((sg * 0.6, 33.0), (sg * 7.4, 28.2), 1.3) for sg in (-1, 1)])
    v0, v1, a = 17.6, 28.6, 8.8
    cs = rect(-a, v0, a, v1)
    case = (cs - off(cs, -1.6)) + bar((-a + 1, v0 + 1), (a - 1, v1 - 1), 1.7) + bar((-a + 1, v1 - 1), (a - 1, v0 + 1), 1.7)
    case = case + rect(-a - 0.7, v1 - 1.3, a + 0.7, v1 + 0.2) + rect(-a - 0.7, v0 - 0.2, a + 0.7, v0 + 1.3)
    st = cs_union([poly([(0, -1.6), (1.6, 0), (0, 1.6), (-1.6, 0)]).translate((sg * 11.4, 36.0)) for sg in (-1, 1)])
    return b, rg + ((blk + hk + sl + case + st) ^ circle(c, 17.0, 80)) + fit("STORAGE", 8.7, 60.0).translate((0, 2.9)) + (border(b) ^ (rect(-40, 0, 40, 13.2) + poly([(-31, 13.1), (31, 13.1), (22.5, 20.6), (-22.5, 20.6)])) - circle(c, 20.6, 80))


# ================================================================== iron and timber outside
def hoist(load=True, tail=7.4, t=3.2):
    """A hoist beam run out through the wall, printed on its side in one with its tackle: u is out from the wall's
    face, v = 0 the beam's underside at the wall. The tail goes through the wall. With ``load`` the sling opens
    into a tongue that the load is glued on."""
    b = poly([(-tail, 0.1), (0.0, 0.1), (0.0, -1.2), (13.6, -1.2), (15.4, 0.4), (15.4, 2.2), (14.4, 3.4), (0.0, 3.4), (0.0, 3.0), (-tail, 3.0)])
    x = 10.4
    sh = circle((x, -2.6), 2.5, 28)
    m = b + sh + rect(x - 1.3, -4.0, x + 1.3, 1.0)
    pin = circle((x, -2.6), 0.9, 14) + band(sh, -0.7, 0.0) + rect(0.6, 2.4, 14.2, 3.2) + rect(0.6, -1.0, 13.0, -0.2)
    if not load:
        hk = hook_cs(8.0, 1.7).rotate(180).translate((x, -4.4))
        return ext(m + hk + rect(x - 0.95, -8.0, x + 0.95, -4), 0.0, t - 0.6), ext(pin, t - 0.61, t)
    m = m + rect(x - 0.95, -9.4, x + 0.95, -4.0) + circle((x, -9.4), 1.9, 24)
    sl = poly([(x - 1.2, -9.0), (x + 1.2, -9.0), (x + 4.3, -14.6), (x + 4.3, -18.0), (x - 4.3, -18.0), (x - 4.3, -14.6)])
    m = m + sl - circle((x, -9.4), 0.8, 14)
    return ext(m, 0.0, t - 0.6), ext(pin + (band(sl, -0.8, 0.0) ^ rect(-99, -14.4, 99, -10.4)), t - 0.61, t)


def slung_load(w=9.6, L=11.0, h=9.0, t=3.2):
    """What hangs in the sling: a case and two bales roped together, a slot in the top for the sling's tongue."""
    m = box([-w / 2, -L / 2, 0], [w / 2, L / 2, h - 3.4]) + box([-w / 2 + 0.6, -L / 2 + 0.7, h - 3.5], [w / 2 - 0.6, L / 2 - 0.7, h])
    g = [box([-9, -L / 2 - 1, z], [9, L / 2 + 1, z + 0.4]) - box([-w / 2 + 0.4, -L / 2 + 0.4, 0], [w / 2 - 0.4, L / 2 - 0.4, 9]) for z in (1.8, 3.6)]
    st = [box([-w / 2 - 0.4, y - 0.6, 0], [w / 2 + 0.4, y + 0.6, h - 3.0]) for y in (-3.6, 3.6)] + [box([x - 0.6, -L / 2 - 0.4, 0], [x + 0.6, L / 2 + 0.4, h - 3.0]) for x in (-2.6, 2.6)]
    st += [box([-w / 2 + 0.2, y - 0.6, h - 3.4], [w / 2 - 0.2, y + 0.6, h + 0.4]) for y in (-3.6, 3.6)]
    return many([m - many(g)] + st) - box([-4.5, -t / 2 - 0.15, h - 3.4], [4.5, t / 2 + 0.15, h + 9])


def canopy(L=52.0, D=15.4, pier=47.0, pw=11.6, d0=1.8, notch=3.45, drop=14.4):
    """An iron canopy over a dock door, printed on its back in one with its two brackets. x along the wall, y out
    from it, z = 0 the top of the plate, everything else below."""
    plan = rect(-L / 2, 0.15, L / 2, D) - cs_union([rect(sg * pier / 2 - pw / 2 - 0.2, 0, sg * pier / 2 + pw / 2 + 0.2, d0) + rect(min(sg * (pier / 2 - 1), sg * 99), 0, max(sg * (pier / 2 - 1), sg * 99), d0) for sg in (-1, 1)])
    m = slab(plan, -1.4, 0.0)
    m = m - many([box([x - 0.25, 1.5, -0.4], [x + 0.25, D - 1.4, 1]) for x in np.arange(-L / 2 + 2.6, L / 2 - 1, 2.6)])
    # the valance: a row of casks' heads cut from the sheet
    def val(l):
        us = row(l, 4.0, 0.4)
        return rect(0, -2.2, l, 0.0) + cs_union([circle((u, -2.4), 1.55, 18) for u in us]) - cs_union([circle((u, -2.4), 0.0 + 0.55, 10) for u in us])
    F_ = lambda cs, A: M.extrude(cs, 1.2).transform(np.array(A, float))
    m = m + F_(val(L), [[1, 0, 0, -L / 2], [0, 0, 1, D - 1.2], [0, 1, 0, -1.3]])
    for sg in (-1, 1):
        m = m + F_(val(D - 3.4), [[0, 0, sg, sg * (L / 2 - 1.2)], [1, 0, 0, 3.4], [0, 1, 0, -1.3]])
        prof = poly([(d0, -1.3), (D - 1.0, -1.3), (D - 1.0, -2.6), (d0 + 3.2, -drop), (d0 - 0.1, -drop), (d0 - 0.1, -8.4), (notch, -8.2), (notch, -1.3)])
        hole = off(poly([(notch + 0.4, -1.8), (D - 2.6, -1.8), (notch + 0.4, -9.4)]), -1.3)
        x = sg * pier / 2
        m = m + M.extrude(prof - hole, 2.0).transform(np.array([[0, 0, 1.0, x - 1.0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    return m


# ================================================================== freight
def cask(r=2.35, h=6.8, tilt=False):
    zs = np.linspace(0, h, int(round(h / 0.4)) + 1)
    m = many([slab(circle((0, 0), r * (0.84 + 0.16 * math.sin(math.pi * (z + 0.2) / h)), 22), z, z + 0.41) for z in zs[:-1]])
    m = m + many([slab(circle((0, 0), r * (0.84 + 0.16 * math.sin(math.pi * (z + 0.3) / h)) + 0.25, 22), z, z + 0.6) for z in (0.8, 2.2, h - 2.8, h - 1.4)])
    return m - slab(circle((0, 0), r * 0.84 - 0.55, 20), h - 0.4, h + 1)


def cases(w, d, h, seed=0):
    """A packing case: battened edges, sunk boards."""
    m = box([-w / 2, -d / 2, 0], [w / 2, d / 2, h])
    cut = [box([-w / 2 + 0.9, s * d / 2 - 0.4, 0.9], [w / 2 - 0.9, s * d / 2 + 0.4, h - 0.9]) for s in (-1, 1)] + [box([s * w / 2 - 0.4, -d / 2 + 0.9, 0.9], [s * w / 2 + 0.4, d / 2 - 0.9, h - 0.9]) for s in (-1, 1)]
    m = m - many(cut)
    dia = [M.extrude(bar((-w / 2 + 0.5, 0.5), (w / 2 - 0.5, h - 0.5), 0.9) ^ rect(-w / 2, 0, w / 2, h), d - 0.2).transform(np.array([[1.0 if seed % 2 else -1.0, 0, 0, 0], [0, 0, -1.0 if seed % 2 else 1.0, (d / 2 - 0.1) * (1 if seed % 2 else -1)], [0, 1.0, 0, 0]]))]
    return m + many(dia) - many([box([-w / 2 + 0.5, y - 0.2, h - 0.4], [w / 2 - 0.5, y + 0.2, h + 1]) for y in np.arange(-d / 2 + 1.6, d / 2 - 1, 1.6)])


def sack(L=6.0, w=3.9, h=2.4, low=0.30):
    n = int(round(h / 0.2))
    return many([slab(se((0, 0), L / 2 * f, w / 2 * f, 3.0, 24), 0.2 * k, 0.2 * k + 0.201) for k in range(n) for f in (1 - (low if k < n / 2 else 0.30) * abs((k + 0.5) / n * 2 - 1) ** 2.4,)]) + many([slab(ell((s * L / 2, y), 0.75, 0.5, s * y * 30), 0.6, h - 0.8) for s in (-1, 1) for y in (-w * 0.28, w * 0.28)])


def bale(L=7.4, w=5.0, h=4.6):
    m = M.hull_points([(sx * (L / 2 - a), sy * (w / 2 - a), z) for sx in (-1, 1) for sy in (-1, 1) for a, z in ((0.4, 0), (0, 0.4), (0, h - 0.6), (0.6, h))])
    return m + many([box([x - 0.45, -w / 2 - 0.3, 0], [x + 0.45, w / 2 + 0.3, h + 0.3]) for x in (-L * 0.28, L * 0.28)]) + box([-L / 2 - 0.3, -0.45, 0], [L / 2 + 0.3, 0.45, h + 0.3])


def skid(x0, y0, x1, y1):
    """The boards a heap stands on: a low skid, planked."""
    return box([x0, y0, 0], [x1, y1, 0.8]) - many([box([x - 0.2, -99, 0.4], [x + 0.2, 99, 9]) for x in np.arange(x0 + 2.2, x1 - 1.0, 2.2)])


def cargo(kind):
    """Freight for the platforms, one piece to a heap, about 10 mm deep and flat underneath."""
    if kind == "casks":
        P = [(-7.0, -2.3), (-2.3, -2.3), (2.4, -2.3), (-4.7, 2.0), (0.0, 2.0), (7.0, 1.6)]
        return many([cask().translate([x, y, 0]) for x, y in P] + [cask(2.2, 6.2).translate([x, y, 6.79]) for x, y in ((-4.6, -0.9), (0.2, -0.9))]).translate([0, 0, 0.6]) + skid(-9.8, -5.0, 9.8, 4.6)
    if kind == "cases":
        return many([cases(9.0, 8.4, 8.0, 0).translate([-5.4, 0, 0]), cases(8.4, 7.0, 6.0, 1).translate([3.2, -0.6, 0]), cases(6.0, 5.6, 3.6, 1).translate([-5.0, 0.3, 7.99]), cases(5.0, 5.0, 3.6, 0).translate([9.0, 0.8, 0]), cases(6.4, 4.4, 3.4, 0).translate([2.6, -0.4, 5.99])]).translate([0, 0, 0.6]) + skid(-10.6, -5.0, 11.8, 5.0)
    if kind == "sacks":
        out = []
        for lv, xs in enumerate(((-6.2, 0.0, 6.2), (-3.1, 3.1), (0.0,))):
            for x in xs:
                for y in (-2.0, 2.0) if lv < 2 else (0.0,):
                    out.append(sack(low=0.30 if lv else 0.08).rotate([0, 0, 90 if lv == 2 else 0]).translate([x, y, 2.2 * lv]))
        return many(out).translate([0, 0, 0.6]) + skid(-9.6, -4.4, 9.6, 4.4)
    return many([bale().translate([-4.0, -2.3, 0]), bale().translate([-4.0, 2.5, 0]), bale().translate([3.6, 0.1, 0]), bale(6.6, 4.6, 4.2).rotate([0, 0, 90]).translate([-3.6, 0.0, 4.59])])


def hand_truck(H=17.0):
    """A hand truck, flat on its back: two bowed rails, four cross bars, wheels and a toe plate."""
    rl = cs_union([curve(lambda t, sg=sg: (sg * (2.4 + 0.9 * math.sin(t * 2.6)), H * t), 0, 1, 1.1, 14) for sg in (-1, 1)])
    b = cs_union([rect(-2.8, v - 0.5, 2.8, v + 0.5) for v in (3.0, 6.6, 10.2, 13.6)])
    wh = cs_union([rect(sg * 3.9 - 0.9, 0.2, sg * 3.9 + 0.9, 4.4) for sg in (-1, 1)]) + rect(-3.4, 1.8, 3.4, 2.9)
    return ext(rl + b, 0.0, 1.2) + ext(wh, 0.0, 2.0) + ext(rect(-3.2, -0.6, 3.2, 0.9), 0.0, 3.4)


# ================================================================== the roof
def firewall(L=208.4, xs=(38.0, 78.0), hs=(11.0, 15.4, 19.8), foot=99.0, end=8.6, t=2.8):
    """A fire wall stepping over the roof, printed flat, brick on both faces: (solid, its outline). v = 0 is the
    roof; past ``foot`` either side it rests on the parapet at ``end``."""
    a = L / 2
    cs = rect(-foot, -0.6, foot, hs[0]) + rect(-a, end, a, hs[0]) + rect(-xs[1], 0, xs[1], hs[1]) + rect(-xs[0], 0, xs[0], hs[2])
    m = ext(cs, 0.0, t - 0.4)
    inner = off(cs, -0.6) ^ above(0.6)
    m = m + brick(inner, 0.6, 0.4, w=6.3, h=1.8).translate([0, 0, t - 0.4])
    j = cs_union([rect(-a, v, a, v + 0.5) for v in np.arange(2.4, 20, 1.8)]) ^ off(cs, -1.2)
    return m - ext(j, -1.0, 0.4), cs


def coping(L=208.4, xs=(38.0, 78.0), hs=(11.0, 15.4, 19.8), th=1.4, W=4.8, t=2.8):
    """The stone that caps a fire wall, one stepped strip printed on its edge; a lip along one side hangs over the
    wall's face and sets it square."""
    a = L / 2 + 0.6
    prof = lambda lo: cs_union([rect(-a, hs[0] - lo, a, hs[0] + th), rect(-xs[1] - th, hs[0] - lo, xs[1] + th, hs[1] + th), rect(-xs[0] - th, hs[1] - lo, xs[0] + th, hs[2] + th)])
    under = rect(-a - 9, -99, a + 9, hs[0]) + rect(-xs[1], -99, xs[1], hs[1]) + rect(-xs[0], -99, xs[0], hs[2])
    g = 0.12
    un = rect(-a - 9, -99, a + 9, hs[0] + 0.02) + rect(-xs[1] - g, -99, xs[1] + g, hs[1] + 0.02) + rect(-xs[0] - g, -99, xs[0] + g, hs[2] + 0.02)
    strip = prof(0.0) - un
    lip = prof(0.0) - (rect(-a - 9, -99, a + 9, hs[0] - 1.0) + rect(-xs[1] + 1.0, -99, xs[1] - 1.0, hs[1] - 1.0) + rect(-xs[0] + 1.0, -99, xs[0] - 1.0, hs[2] - 1.0))
    lip = lip + (rect(-a, hs[0] - 1.0, a, hs[0] + th) - rect(-xs[1] + 1.0, -99, xs[1] - 1.0, hs[1] - 1.0))
    e = (W - t) / 2
    return ext(lip, 0.0, e - 0.1) + ext(strip, 0.0, W)


def skylight(L=50.0, W=24.0, h=11.4):
    """A ridge skylight: an iron frame on its curb (two gable ends and a wall down the ridge with scuttles on it), and
    two flat panes, glass below and glazing bars over it, that drop into the frame.
    Returns (frame, [(pane, its frame in the skylight), ...])."""
    a, b, t = L / 2, W / 2, 1.8                                              # half length and width; the panes' thickness
    e0, e1 = np.array((b - 0.2, 3.4)), np.array((2.2, h - 1.4))              # the slope of the glass's top, from the eave to the ridge wall
    d = (e1 - e0) / np.linalg.norm(e1 - e0)                                  # up the slope
    n = np.array((-d[1], d[0])) * (1 if d[0] > 0 else -1)
    n = n if n[1] > 0 else -n
    o = e0 - n * t                                                           # the pane's lower corner, underneath
    S = float(np.linalg.norm(e1 - e0))
    q = lambda P: [tuple(p) for p in P]
    run = lambda cs, x0, x1: M.extrude(cs, x1 - x0).transform(np.array([[0, 0, 1.0, x0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    sym = lambda cs: cs + cs.mirror((1.0, 0.0))
    up = o + d * S                                                           # the pane's upper corner, underneath
    apex = float((e0 + n * 0.6 + d * ((e0 + n * 0.6)[0] / -d[0]))[1])
    gable = sym(poly([(0, 0), (b, 0), (b, 3.4), tuple(e0 + n * 0.6 + (0.2, 0)), (0.0, apex)]))
    curb = slab(rect(-a, -b, a, b) - rect(-a + 1.8, -b + 1.8, a - 1.8, b - 1.8), 0, 3.4) + slab(rect(-a - 0.6, -b - 0.6, a + 0.6, b + 0.6) - rect(-a + 1.8, -b + 1.8, a - 1.8, b - 1.8), 1.8, 2.6)
    curb = curb + slab(off(rect(-a, -b, a, b), 0.3) - rect(-a + 1.8, -b + 1.8, a - 1.8, b - 1.8), 1.6, 1.81)
    ends = run(gable, -a, -a + 2.0) + run(gable, a - 2.0, a)
    # the wall under the ridge, a shoulder either side for the panes growing out at 45 degrees
    over = poly(q([o - d * 9, up + d * 9, up + d * 9 + n * 30, o - d * 9 + n * 30]))               # everything over a pane's underside
    sh = sym(poly([(0, 0), (1.0, 0), (1.0, float(up[1]) - 3.6), (3.4, float(up[1]) - 1.2), (3.4, 20), (0, 20)]) - over)
    under = run(sh, -a + 1.0, a - 1.0) + run(rect(-1.0, 0, 1.0, h - 0.8), -a + 1.0, a - 1.0)
    st = sym(poly([(b - 3.4, 0.0), (b, 0.0), (b, 9.0), (b - 3.4, 9.0)]) - over)
    curb = many([curb, run(st ^ rect(-b, 0.3, b, 9), -a + 1.0, a - 1.0) - run(sym(poly([(b - 9, -1), (b - 1.8, -1), (b - 1.8, 0.4), (b - 3.4, 2.0), (b - 9, 2.0)])), -a, a)])
    top = many([box([x - 1.8, -2.0, h - 0.81], [x + 1.8, 2.0, h + 1.0]) + M.hull_points([(x + sx * u, sy * v, z) for sx in (-1, 1) for sy in (-1, 1) for u, v, z in ((2.1, 2.3, h + 0.99), (2.1, 2.3, h + 1.4), (0.8, 0.6, h + 2.4))]) for x in (-14.0, 0.0, 14.0)])
    top = top + many([M.hull_points([(x + sx * 1.8, sy * v, z) for sx in (-1, 1) for sy in (-1, 1) for v, z in ((1.0, h - 1.9), (2.0, h - 0.8))]) for x in (-14.0, 0.0, 14.0)])
    lid = box([-a, -1.4, h - 0.81], [a, 1.4, h])
    fr = many([curb, ends, under, top, lid])
    w = L - 4.0 - 0.3
    s0, s1 = 0.0, S - 0.3
    P = rect(-w / 2, s0, w / 2, s1)
    nb = 9
    bars_ = cs_union([rect(x - 0.5, 0, x + 0.5, S) for x in np.linspace(-w / 2 + 0.5, w / 2 - 0.5, nb + 1)]) + rect(-w, 0, w, 1.2) + rect(-w, s1 - 1.6, w, s1) + rect(-w, S * 0.52 - 0.45, w, S * 0.52 + 0.45)
    pane = ext(P, 0.0, 1.0) + ext(P ^ bars_, 0.99, t)
    out = []
    for sg in (-1, 1):
        u = np.array((-sg * 1.0, 0.0, 0.0)) * -1.0
        v = np.array((0.0, sg * d[0], d[1]))
        k = np.array((0.0, sg * n[0], n[1]))
        u = np.cross(v, k)
        out.append((pane, frame([0.0, sg * o[0], o[1]], u, v, k)))
    clr = many([M.extrude(P.offset(0.12, MIT, 4.0), 9.0).translate([0, 0, 0.0]).transform(A) for _, A in out])
    fr = fr - (clr - run(rect(-1.0, 0, 1.0, 99), -a, a) - top - lid)
    return fr, out


def tower_head(w=26.0, z=(0.0, 17.0, 24.0, 28.0, 33.0), T=2.2, dy=26.0):
    """A tower's head: a brick shaft with a lozenge on each face and a slit, a table of stone corbels, a parapet
    corbelled out over it and the battlements. Plan from (0, 0); prints standing. (solid, its stone)."""
    P = rect(0, 0, w, dy)
    s0, s1, s2, s3, s4 = z
    m = slab(P - off(P, -T), s0, s1 + 0.01)
    from hoarch.core import facades_of
    st = []
    for f in facades_of(P.to_polygons()[0], 0.0):
        c = f.L / 2
        loz = cs_union([poly([(c - 5.4, 8.4), (c, 2.2), (c + 5.4, 8.4), (c, 14.6)])])
        slit = rect(c - 0.9, 5.0, c + 0.9, 11.8)
        fld = rect(2.6, 1.2, f.L - 2.6, s1 - 0.9)
        rel = brick(fld - loz, 0.0, 0.3, u0=c) + ext(loz - off(loz, -1.5) , -0.05, 0.6) + ext(off(loz, -2.2) - slit, -0.05, 0.3)
        q = cs_union([rect(a, v, b, v + 2.8) for k, v in enumerate(np.arange(0.2, s1 - 2, 3.2)) for a, b in ((-0.6, 3.6 if k % 2 else 2.4), (f.L - (3.6 if k % 2 else 2.4), f.L + 0.6))])
        st.append(f.place(rel + ext(q, -0.05, 0.6) - ext(slit, -1.0, 9.0)))
        # corbels: three courses, each a step further out, little arches between
        n = 6
        for k in range(n):
            u = 1.3 + (f.L - 2.6) * k / (n - 1)
            prof = poly([(-0.1, s1 - 0.0), (0.3, s1), (1.1, s1 + 0.9), (1.1, s1 + 1.8), (2.2, s1 + 3.0), (2.2, s1 + 3.9), (3.2, s1 + 5.0), (3.2, s2 + 0.01), (-0.1, s2 + 0.01)])
            st.append(f.place(M.extrude(prof, 2.6).transform(np.array([[0, 0, 1.0, u - 1.3], [0, 1.0, 0, 0], [1.0, 0, 0, 0.0]]))))
    m = many([m] + st)
    top = [slab(P - off(P, -T), s1, s2 + 0.01)]
    top += [slab(off(P, 0.8) - off(P, -T), s1 + 0.0 + 4.6 + 0.0, s2 + 0.01)] * 0
    # the gaps between corbels are closed by a stepped soffit
    top += [slab(off(P, 0.4 * (k + 1)) - off(P, -T), s2 - 1.6 + 0.2 * k, s2 - 1.4 + 0.2 * k + 0.001) for k in range(8)]
    ring_ = off(P, 3.2) - off(P, 0.6)
    top += [slab(ring_ + (off(P, 0.7) - off(P, -T)), s2 - 0.01, s2 + 1.6), slab(off(P, 3.6) - off(P, 0.6), s2 + 1.59, s2 + 2.4), slab(off(P, 3.2) - off(P, 0.6), s2 + 2.39, s3)]
    mer = []
    for f in facades_of(off(P, 3.2).to_polygons()[0], 0.0):
        n = 4
        for k in range(n):
            u0 = (f.L - 5.0) * k / (n - 1)
            a, b = u0, u0 + 5.0
            mer.append(f.place(ext(rect(a, s3 - 0.01, b, s4 - 1.0), -2.6, 0.0) + many([ext(rect(a - q + (q if k == 0 else 0) * 0, s4 - 1.0 + h0, b + q, s4 - 1.0 + h1), -2.6 - q, q) for q, h0, h1 in ((0.2, -0.4, -0.2), (0.4, -0.21, 0.4), (0.1, 0.39, 1.0))])))
    m = many([m] + top + mer) - slab(off(P, 0.6), s2 + 1.6, 99)
    # a foot inside, on the roof, and a seat for the deck
    m = m + slab(off(P, -T + 0.05) - off(P, -T - 4.2), 0.0, 0.8)
    m = m + many([slab(off(P, -T + 0.05) - off(P, -T - 0.2 * (k + 1)), s2 - 2.4 + 0.2 * k, s2 - 2.2 + 0.2 * k + 0.001 * (k < 7)) for k in range(8)])
    return m, m.trim_by_plane([0, 0, 1.0], s1)


def time_ball(H=26.0):
    """The time ball half way down its mast: (black below, yellow from the ball up)."""
    m = slab(circle((0, 0), 6.6, 8), 0, 1.6) + slab(circle((0, 0), 5.2, 8), 1.59, 3.0) + M.cylinder(5.0, 2.6, 1.6, 20).translate([0, 0, 2.99]) + M.cylinder(4.4, 1.6, 1.6, 20).translate([0, 0, 7.9])
    m = m + many([M.hull_points([(math.cos(a) * r - math.sin(a) * s, math.sin(a) * r + math.cos(a) * s, z) for r, z in ((1.0, 2.9), (4.6, 2.9), (1.0, 9.0)) for s in (-0.7, 0.7)]) for a in np.arange(4) * math.pi / 2 + math.pi / 4])
    zb, r = 12.2, 4.9
    zs = np.arange(zb, zb + 2 * r - 0.9, 0.2)
    ball = many([slab(circle((0, 0), min(1.7 + 1.0 * (z - zb), math.sqrt(max(0.3, r * r - (z - zb - r + 0.8) ** 2))), 44), z, z + 0.201) for z in zs])
    ball = ball - many([slab(circle((0, 0), r + 1, 44) - circle((0, 0), r - 0.35, 44), zb + r - 1.0, zb + r - 0.6)])
    zt = zb + 2 * r - 1.1
    prof = smooth([(0.0, 2.9), (0.8, 2.0), (2.0, 1.5), (3.8, 1.3), (4.8, 1.45), (6.2, 2.2), (7.4, 1.6), (8.2, 1.7), (9.2, 1.9), (10.2, 1.2), (10.8, 0.6)], 4)
    up = many([M.cylinder(b[0] - a[0] + 0.001, a[1], b[1], 20).translate([0, 0, zt - 0.4 + a[0]]) for a, b in zip(prof, prof[1:])])
    return m, ball + up, zb


def lamp(r=6.2, hg=14.8):
    """The signal lamp: (its black base and yellow glass, the height the glass starts, its black cap)."""
    oc = lambda q: circle((0, 0), q, 8).rotate(22.5)
    b = slab(oc(r + 2.4), 0, 1.4) + many([slab(oc(r + 1.6 - 0.2 * k), 1.39 + 0.4 * k, 1.8 + 0.4 * k) for k in range(5)]) + slab(oc(r + 0.6), 3.2, 4.0)
    g = slab(oc(r - 0.8), 4.0 - 0.01, hg) + many([box([r - 1.6, -0.7, 4.0], [r - 0.35, 0.7, hg]).rotate([0, 0, 22.5 + 45 * k]) for k in range(8)]) + slab(oc(r - 0.35), 9.0, 9.8)
    cap = slab(oc(r + 1.0), 0, 1.0) + many([slab(oc(r + 0.6 - 0.40 * k * (1 + 0.02 * k)), 0.99 + 0.4 * k, 1.4 + 0.4 * k) for k in range(9)])
    cap = cap + M.cylinder(2.4, 1.9, 1.9, 16).translate([0, 0, 4.4]) + many([slab(circle((0, 0), q, 20), 6.6 + 0.4 * k, 7.01 + 0.4 * k) for k, q in enumerate((2.6, 2.8, 2.6, 2.0, 1.2))])
    return b, g, 4.0, cap, hg


def _arrow(L, v=0.0):
    a = L / 2
    return rect(-a + 3.0, v - 0.8, a - 3.0, v + 0.8) + poly([(a, v), (a - 4.2, v + 2.3), (a - 3.4, v), (a - 4.2, v - 2.3)]) + poly([(-a, v + 2.2), (-a + 4.6, v + 2.2), (-a + 6.0, v), (-a + 4.6, v - 2.2), (-a, v - 2.2), (-a + 1.6, v)])


def _fillet(cs, r=0.6):
    """Every inside corner rounded out to ``r``."""
    return cs.offset(r, RND, 2.0, 32).offset(-r, RND, 2.0, 32) + cs


def vane(kind):
    """A wind vane, flat, a wide tab below: a crane hook or a cock on a cask over an arrow. (solid, its relief cuts done)."""
    sp = poly([(-3.0, 0), (3.0, 0), (3.0, 2.6), (1.9, 4.2), (1.7, 6.4), (-1.7, 6.4), (-1.9, 4.2), (-3.0, 2.6)]) + _arrow(24.0, 6.4)
    if kind == "hook":
        return ext(_fillet(sp + cargo_hook(16.0, ring=(2.95, 1.2)).translate((0, 6.2))), 0.0, 2.4)
    ck = se((0, 9.4), 5.4, 3.0, 3.0, 32)
    hoops = cs_union([rect(sg * u - 0.35, 5, sg * u + 0.35, 14) for sg in (-1, 1) for u in (1.8, 3.6)]) ^ off(ck, -0.6)
    return ext(_fillet(sp + ck + cock_cs().translate((-7.8, 11.8))), 0.0, 2.4) - ext(hoops, 1.8, 9.0)


def vane_base():
    m = slab(circle((0, 0), 6.4, 8).rotate(22.5), 0, 1.6) + slab(circle((0, 0), 5.0, 8).rotate(22.5), 1.59, 3.0) + slab(circle((0, 0), 4.2, 24), 2.99, 5.0)
    return m - box([-3.12, -1.32, 2.6], [3.12, 1.32, 9])


def hoist_house(w=26.0, d=18.0, h=13.0):
    """The hoist house: brick on a roof curb, its corners stepped, a batten door, a sheave wheel over it; roof of
    its own. (brick, roof)."""
    P = rect(-w / 2, -d / 2, w / 2, d / 2)
    from hoarch.core import facades_of
    m = slab(P - off(P, -2.2), 0, h)
    out = []
    for i, f in enumerate(facades_of(P.to_polygons()[0], 0.0)):
        front = f.n[1] < -0.5
        c = f.L / 2
        dr = rect(c - 3.4, 0.6, c + 3.4, 9.6)
        fld = rect(1.8, 0.4, f.L - 1.8, h - 1.2) - (dr.offset(0.9, MIT) if front else CrossSection())
        g = brick(fld, 0.0, 0.3, u0=c)
        if front:
            g = g + ext((dr.offset(0.8, MIT) - dr) ^ above(0.0), -0.05, 0.6) + ext(dr - cs_union([rect(c + q - 0.2, 0, c + q + 0.2, 20) for q in (-1.7, 0.0, 1.7)]), -0.05, 0.3)
        g = g + ext(rect(-0.3, 0, 1.4, h) + rect(f.L - 1.4, 0, f.L + 0.3, h), -0.05, 0.4)
        out.append(f.place(g))
    rf = many([slab(off(P, 1.6), 0, 1.0), slab(off(P, 1.2), 0.99, 1.4)] + [M.hull_points([(sx * (w / 2 + 0.8 - q), sy * (d / 2 + 0.8 - q), z) for sx in (-1, 1) for sy in (-1, 1) for q, z in ((0, 1.39), (7.6, 5.0))])])
    rf = rf + M.cylinder(1.6, 2.6, 1.9, 20).translate([0, 0, 4.7]) + M.cylinder(0.8, 1.9, 2.6, 20).translate([0, 0, 6.29]) + slab(circle((0, 0), 2.6, 20), 7.08, 7.9)
    return many([m] + out), rf


def vent(r=3.0, h=8.0):
    """An iron ventilator with a cowl like a cask on end."""
    m = slab(rect(-r - 1.0, -r - 1.0, r + 1.0, r + 1.0), 0, 1.2) + M.cylinder(h - 3.0, r * 0.72, r * 0.72, 20).translate([0, 0, 1.19])
    return m + many([slab(circle((0, 0), r * q, 24), h - 3.2 + 0.4 * k, h - 2.79 + 0.4 * k) for k, q in enumerate((0.8, 0.92, 1.0, 1.0, 1.0, 1.0, 1.0, 0.92, 0.8, 0.5))]) + M.cylinder(1.2, r * 0.9, r * 0.8, 20).translate([0, 0, 1.19])
