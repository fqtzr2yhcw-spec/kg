"""Ornament for a corner department store of about 1905 (hoarch.buildings.lockridge): original drawing in the manner of its day, leaf
and berry growing out of a plain ground. Lobed leaves on bent ribs, tendrils that roll up on a berry, swelling stems that burst
under a cornice; one-piece iron fronts, their glass, bars, ground and relief in a single flat plate; dressed show windows; glazed-tile
windows; an alphabet with round shoulders and high waists.

Everything lies in the plane (u to the right, v up), w toward the street. No stroke under 0.8 mm where it stands free.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, rect, revolve, slab, union
from .desertdeco import CLR, GL, PL, _spline, line, main_, open_
from .ornament import ext
from .textile import _insert, band

MIT, RND = JoinType.Miter, JoinType.Round


def oval(rx, ry, c=(0.0, 0.0), n=36, turn=0.0):
    t = np.linspace(0, 2 * math.pi, n + 1)[:-1]
    x, y = rx * np.cos(t), ry * np.sin(t)
    a = math.radians(turn)
    return poly(np.c_[c[0] + x * math.cos(a) - y * math.sin(a), c[1] + x * math.sin(a) + y * math.cos(a)])


def mir(cs, x=0.0):
    return cs.mirror((1, 0)).translate((2 * x, 0)) if x else cs.mirror((1, 0))


def both(cs, x=0.0):
    return cs + mir(cs, x)


# ------------------------------------------------------------------ leaf and berry
def drop(p, ang, L, w):
    """A round-ended lobe from the point ``p``."""
    a = math.radians(ang)
    t = np.linspace(0, math.pi, 13)
    r = w / 2
    pts = [(0.0, 0.18 * w), (0.0, -0.18 * w)] + [(L - r + r * math.sin(q), -r * math.cos(q)) for q in t]
    c, s = math.cos(a), math.sin(a)
    q = [(p[0] + x * c - y * s, p[1] + x * s + y * c) for x, y in pts]
    return CS.hull_points(q)


def lobed(p, ang, L, w, bend=0.0, n=3, vein=0.42):
    """A leaf ``L`` long and ``w`` wide on a rib that bends ``bend`` degrees to its left: ``n`` pairs of round lobes and one at the tip."""
    N = 24
    a = np.radians(ang + bend * np.linspace(0, 1, N) ** 1.2)
    P = np.array(p, float) + np.vstack([[0, 0], np.cumsum(np.c_[np.cos(a), np.sin(a)][:-1], 0)]) * (L / (N - 1))
    at = lambda t: (P[min(N - 1, int(round(t * (N - 1))))], math.degrees(a[min(N - 1, int(round(t * (N - 1))))]))
    out = [band(P[::4], (0.22 * w * 0.6, 0.2 * w, 0.1 * w), 3)]
    for k in range(n):
        t = 0.10 + 0.62 * k / max(n - 1, 1)
        q, d = at(t)
        s = (0.80, 1.0, 0.78, 0.6)[k] if n > 1 else 1.0
        for e in (1, -1):
            out.append(drop(q, d + e * (62 - 12 * k), 0.56 * w * s, 0.36 * w * (0.75 + 0.25 * s)))
    q, d = at(0.70)
    out.append(drop(q, d + 0.12 * bend, 0.32 * L, 0.40 * w))
    m = open_(cs_union(out).offset(0.12, RND, 2.0, 12).offset(-0.12, RND, 2.0, 12), 0.36)
    if vein:
        i, j = int(N * 0.12), int(N * 0.74)
        m = m - band(P[i:j + 1:3], (vein / 2, vein / 2), 3)
    return m


def coil(c, r, a0, turns=1.35, sense=1, w0=0.62, w1=0.45, berry=1.15, r1=None):
    """A tendril that comes in at the angle ``a0`` on the radius ``r`` and rolls up on its berry. (shape, where it starts)"""
    n = int(16 * turns) + 4
    t = np.linspace(0, 1, n)
    r1 = berry * 0.8 if r1 is None else r1
    rr = r + (r1 - r) * t ** 0.85
    an = math.radians(a0) + sense * 2 * math.pi * turns * t
    P = np.c_[c[0] + rr * np.cos(an), c[1] + rr * np.sin(an)]
    return band(P, np.interp(t, (0, 1), (w0, w1)), 3) + circle(tuple(c), berry, 20), tuple(P[0])


def berries(p, ang=90.0, r=0.85):
    """Three berries and the cup they sit in."""
    a = math.radians(ang)
    d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    p = np.array(p, float)
    return cs_union([circle(tuple(p + d * r * 2.35), r, 16), circle(tuple(p + d * r * 0.8 + s * r * 1.0), r, 16), circle(tuple(p + d * r * 0.8 - s * r * 1.0), r, 16),
                     poly([tuple(p - s * 0.4 - d * r), tuple(p + s * 0.4 - d * r), tuple(p + s * 1.1 * r + d * r), tuple(p - s * 1.1 * r + d * r)])])


def blade(p, ang, L, w, bend=0.0):
    """A plain leaf, broad below its middle, its tip round; it bends ``bend`` degrees to its left."""
    N = 9
    a = np.radians(ang + bend * np.linspace(0, 1, N) ** 1.1)
    P = np.array(p, float) + np.vstack([[0, 0], np.cumsum(np.c_[np.cos(a), np.sin(a)][:-1], 0)]) * (L / (N - 1))
    t = np.linspace(0, 1, 9)
    return band(P, 0.36 + (w / 2 - 0.36) * np.sin(math.pi * t ** 0.75) ** 0.85, 5)


def burst(c, R, n=7, a0=4.0, a1=176.0, w=1.5, r0=None, berry=1.35):
    """A palmette: ``n`` separate lobes that swell outward from a berry, the middle one tallest."""
    r0 = R * 0.30 if r0 is None else r0
    out = [circle(tuple(c), berry, 20)]
    for k in range(n):
        a = a0 + (a1 - a0) * k / (n - 1)
        e = math.sin(math.radians(a))
        L = R * (0.66 + 0.34 * e ** 2) - r0
        r = math.radians(a)
        q = (c[0] + r0 * math.cos(r), c[1] + r0 * math.sin(r))
        out.append(blade(q, a, L, w * (0.8 + 0.35 * e), (28 if a < 88 else -28 if a > 92 else 0) * -(1 - e)))
    out.append(circle(tuple(c), r0 + 0.45, 24) - circle(tuple(c), r0 + 0.45, 24) + cs_union([line([tuple(c), (c[0] + (r0 + 0.5) * math.cos(math.radians(a0 + (a1 - a0) * k / (n - 1))), c[1] + (r0 + 0.5) * math.sin(math.radians(a0 + (a1 - a0) * k / (n - 1))))], 0.8) for k in range(n)]))
    return cs_union(out)


def pod(c, h=7.0, w=4.6):
    """An oval pod split down the middle, a row of berries in it."""
    o = oval(w / 2, h / 2, c)
    i = o.offset(-0.85, RND, 2.0, 16)
    b = cs_union([circle((c[0], c[1] + k * 1.55), 0.78, 14) for k in range(-int(h / 4.4), int(h / 4.4) + 1)])
    return (o - i) + (b ^ i.offset(-0.0))


def scrollwork(L, h, p=15.0, flip=1, end=1.2):
    """A running vine ``L`` by ``h``: a wave, a coil on a berry in every bend, two leaves outside it."""
    n = max(2, round(L / p))
    q = L / n
    A = h * 0.27
    y = lambda x: h / 2 + flip * A * np.sin(math.pi * np.asarray(x) / q)
    x = np.linspace(end, L - end, 8 * n + 1)
    out = [band(np.c_[x, y(x)], 0.55, 2)]
    for k in range(n):
        s = flip * (1 if k % 2 == 0 else -1)
        xc = q * (k + 0.55)
        c = (xc, h / 2 - s * h * 0.13)
        out.append(coil(c, h * 0.29, 178, 1.1, -s, 0.52, 0.42, max(0.8, h * 0.105))[0])
        j = q * (k + 0.08)
        if k:
            out.append(blade((j, float(y(j))), 62 * s, h * 0.52, h * 0.24, -40 * s))
            out.append(blade((j, float(y(j))), 118 * s, h * 0.40, h * 0.20, 40 * s))
    for x0, a in ((end, 180), (L - end, 0)):
        out.append(circle((x0, h / 2), 0.9, 16))
    return cs_union(out) ^ rect(0, 0, L, h)


# ------------------------------------------------------------------ letters: round shoulders, high waists
_W = dict(L=.62, O=.80, C=.70, K=.76, R=.74, I=.26, D=.78, G=.78, E=.62, V=.80, A=.78, N=.78, W=1.10, S=.62, H=.76, T=.72, U=.76)
_W["&"] = .90


def _glyph(ch, S, t):
    """(shape one high, width): heavy uprights ``S``, thin strokes ``t``."""
    w = _W[ch]
    a, b, x0, x1, y1 = S / 2, t / 2, S / 2, w - S / 2, 1 - t / 2
    up = lambda x, p=0.0, q=1.0: rect(x - a, p, x + a, q)
    bar = lambda x, xx, y: rect(x, y - b, xx, y + b)
    ring = lambda cx, cy, rx, ry: oval(rx, ry, (cx, cy), 44) - oval(rx - S * 0.94, ry - t, (cx, cy), 44)
    if ch == "I":
        q = up(w / 2)
    elif ch == "L":
        q = up(x0) + band([(x0, b), (w * .6, b), (w - b, b + 0.05), (w - b, .20)], b, 4)
    elif ch == "E":
        q = up(x0) + bar(x0, w, b) + bar(x0, w, y1) + bar(x0, w * .86, .60) + rect(w - t, .0, w, .18) + rect(w - t, .82, w, 1)
    elif ch in "OQ":
        q = ring(w / 2, .5, w / 2, .5)
    elif ch in "CG":
        q = ring(w / 2 + .02, .5, w / 2 + .02, .5) - rect(w * .56, .30 if ch == "C" else .42, 3, .70)
        q = q + rect(w - S * .9, .64, w, .80)
        if ch == "G":
            q = q + rect(w - S, .10, w, .46) + bar(w * .50, w, .46)
    elif ch == "D":
        q = up(x0) + ((oval(w - .02, .5, (0.02, .5), 60) - oval(w - .02 - S * .94, .5 - t, (0.02, .5), 60)) ^ rect(x0, 0, 9, 1))
    elif ch == "R":
        q = up(x0) + ((oval(w - .06, .30, (0, .70), 60) - oval(w - .06 - S * .94, .30 - t, (0, .70), 60)) ^ rect(x0, 0, 9, 1)) + band([(w * .42, .42), (w * .66, .30), (w - a * 1.0, .0)], a * .92, 6)
    elif ch == "K":
        q = up(x0) + band([(x0, .40), (w * .55, .60), (w - b * 1.6, 1.0 - b)], b * 1.1, 6) + band([(w * .40, .52), (w * .66, .36), (w - a, .0)], a * .92, 6)
    elif ch == "A":                                             # an arch with a high bar
        q = up(x0, 0, .62) + up(x1, 0, .62) + ((ring(w / 2, .60, w / 2, .40)) ^ rect(0, .60, w, 2)) + bar(x0, x1, .42)
    elif ch == "N":
        q = rect(0, 0, 1.2 * t, 1) + rect(w - 1.2 * t, 0, w, 1) + band([(t * .45, 1 - a * .55), (w * .42, .60), (w * .60, .38), (w - t * .45, a * .55)], (a * .85, a, a, a * .85), 6)
    elif ch == "U":
        q = up(x0, .38, 1) + up(x1, .38, 1) + (ring(w / 2, .40, w / 2, .40) ^ rect(0, -1, w, .40))
    elif ch == "H":
        q = up(x0) + up(x1) + bar(x0, x1, .60)
    elif ch == "T":
        q = up(w / 2) + bar(0, w, y1) + rect(0, .80, t, 1) + rect(w - t, .80, w, 1)
    elif ch in "VW":
        k = w if ch == "V" else (w + S * .5) / 2
        v = band([(a, 1.0), (k * .28, .50), (k / 2 - .01, a * .5)], (a, a * .95), 6) + band([(k - b, 1.0), (k * .72, .50), (k / 2 + .01, a * .5)], (b, b * 1.1), 6)
        q = v if ch == "V" else v + v.translate((w - k, 0))
    elif ch == "S":
        q = band([(w - b, .78), (w * .62, 1 - b), (w * .30, .94), (S * .55, .74), (w * .48, .53), (w - S * .55, .28), (w * .66, .06), (w * .34, b), (b, .22)], (b, b, b * 1.1, a * .9, a, a * .9, b * 1.1, b, b), 8)
    elif ch == "&":
        q = band([(w - b, .46), (.70, .20), (.40, b), (.12, .24), (.32, .52), (.52, .74), (.40, 1 - b), (.24, .78), (.38, .50), (.62, .20), (w - b, .03)], (b, b, a * .9, a * .95, b, a * .8, b, a * .8, a, a * .9, b), 8)
    return q ^ rect(-0.02, 0, w + 0.02, 1), w


def text(s, h, thin=0.85, heavy=0.215, gap=0.9, space=0.42, wide=1.0):
    """(a word ``h`` high on a base line at 0, its width)."""
    t = max(thin / h, 0.125)
    S = max(heavy, 1.2 * t)
    x, out = 0.0, []
    for ch in s:
        if ch == " ":
            x += space * h
            continue
        q, w = _glyph(ch, S, t)
        out.append(q.scale((h * wide, h)).translate((x, 0)))
        x += w * h * wide + gap
    return cs_union(out), x - gap


# ------------------------------------------------------------------ the iron fronts
BAY = 34.0                                         # the pitch of the bays
OW, OZ, OH = 25.0, 4.6, 23.6                       # a show window: width, sill, height
HW, HZ, HH = 25.4, 4.2, 16.6                       # the second floor's


def _show(c):
    """A show window's opening: round shoulders and a head that dips to its middle."""
    r = 4.0
    x = np.linspace(-OW / 2, OW / 2, 41)
    a = np.abs(x) - (OW / 2 - r)
    y = np.where(a > 0, OZ + OH - r + np.sqrt(np.maximum(r * r - np.maximum(a, 0) ** 2, 0)), OZ + OH - 1.1 * (1 - (x / (OW / 2 - r)) ** 2) ** 2)
    return poly(np.vstack([[(-OW / 2, OZ), (OW / 2, OZ)], np.c_[x, y][::-1]])).translate((c, 0))


def _pier(h0, h1, n, w=3.0):
    """What climbs a pier: a stalk, leaves in pairs, a berry on a stem in every fork."""
    q = (h1 - h0) / n
    out = [band([(0, h0 - 0.4), (0, h1)], (0.8, 0.5), 2), circle((0, h0 - 0.2), 1.2, 18)]
    for k in range(n):
        z = h0 + q * k
        out.append(both(blade((0.1, z), 38, min(q * 1.02, 5.2), 1.75, 38)))
        out.append(circle((0, z + q * 0.86), 0.95, 16))
    return cs_union(out)


def iron_one(n):
    """The ground floor's front, ``n`` bays of it, 41 high: (ground, relief, openings)."""
    H, L = 41.0, BAY * n
    g = rect(0, 0, L, H)
    ops, rel = [], []
    for k in range(n):
        c = BAY * (k + 0.5)
        o = _show(c)
        ops.append(o)
        rel.append(o.offset(0.95, RND, 2.0, 24) - o)            # a bead all round the glass
        co, p = coil((6.3, 34.2), 3.9, 236, 1.3, 1, 0.62, 0.46, 1.2)
        half = [co, band([(0.6, 30.5), (2.2, 30.3), p], (0.5, 0.62), 5)]
        q0 = (6.3 + 3.9 * math.cos(math.radians(60)), 34.2 + 3.9 * math.sin(math.radians(60)))
        co, p2 = coil((12.1, 36.0), 2.45, 130, 1.1, -1, 0.55, 0.45, 0.95)
        half += [co, band([(8.9, 31.9), (9.9, 34.6), p2], (0.6, 0.5), 5)]
        half += [blade((9.0, 32.2), -8, 4.6, 1.9, 34), blade((9.4, 33.6), 128, 3.4, 1.5, -30)]
        rel.append(both(cs_union(half)).translate((c, 0)))
        rel.append(pod((c, 35.4), 8.2, 4.4))
    for k in range(n + 1):
        rel.append((_pier(4.4, 25.4, 4) + burst((0, 28.0), 9.6, 7, 2, 178, 1.9)).translate((BAY * k, 0)))
    rel += [rect(0, H - 0.9, L, H), rect(0, 0, L, 1.2)]
    keep = g - cs_union(ops)
    return g, open_(cs_union(rel) ^ keep, 0.34), ops


def _lights(c):
    """The second floor's opening and the two mullions in it, which part at the top like young stems."""
    r = 3.2
    o = (rect(c - HW / 2, HZ, c + HW / 2, HZ + HH) - rect(c - HW / 2, HZ + HH - r, c - HW / 2 + r, 99) - rect(c + HW / 2 - r, HZ + HH - r, c + HW / 2, 99)
         + circle((c - HW / 2 + r, HZ + HH - r), r, 32) + circle((c + HW / 2 - r, HZ + HH - r), r, 32))
    m = []
    for x in (-4.9, 4.9):
        m.append(rect(x - 0.6, HZ, x + 0.6, HZ + 11.2))
        for e in (1, -1):
            m.append(band([(x, HZ + 9.4), (x + e * 0.5, HZ + 12.6), (x + e * 2.6, HZ + 14.8), (x + e * 5.0, HZ + HH)], 0.46, 5))
    m.append(rect(-HW / 2, HZ + 5.4, -4.9, HZ + 6.2) + rect(4.9, HZ + 5.4, HW / 2, HZ + 6.2))
    return o, cs_union(m).translate((c, 0))


def iron_two(n):
    """The second floor's front, 28 high: (ground, relief, openings, bars). The scrollwork over the windows runs from pier to pier."""
    H, L = 28.0, BAY * n
    g = rect(0, 0, L, H)
    ops, rel, bars = [], [], []
    for k in range(n):
        c = BAY * (k + 0.5)
        o, m = _lights(c)
        ops.append(o)
        bars.append(m)
        rel.append(o.offset(0.9, RND, 2.0, 24) - o)
        y = lambda x: 24.4 + 0.75 * math.sin(math.pi * x / 4.4)
        hf = [band([(x, y(x)) for x in np.linspace(0, 11.6, 13)], 0.45, 3)]
        for i, x in enumerate((2.2, 4.9, 7.6, 10.3)):
            hf.append(blade((x, y(x)), 48, 2.9, 1.35, -20))
            hf.append(blade((x, y(x)), -48, 2.9 if i else 2.2, 1.35, 20))
        rel.append(both(cs_union(hf)).translate((c, 0)))
        rel.append(circle((c, 24.4), 1.5, 24))
    for k in range(n + 1):
        rel.append((_pier(3.0, 15.0, 2) + burst((0, 17.6), 8.6, 5, 24, 156, 2.0)).translate((BAY * k, 0)))
    rel += [rect(0, H - 0.9, L, H), rect(0, 0, L, 1.0)]
    keep = g - cs_union(ops)
    return g, open_(cs_union(rel) ^ keep, 0.34), ops, bars


def iron_plate(g, rel, ops, bars=None, t=1.6, r=0.8):
    """An iron front in one flat piece: the ground ``t`` thick, relief ``r`` proud. With ``bars`` it carries its own glass (two layers) and
    bars (six over it); without, its openings are open. (whole, glass)"""
    cut = cs_union(ops)
    m = ext(g - cut, 0, t) + ext(rel, t - 0.01, t + r)
    gl = M()
    if bars:
        rim = cut - cut.offset(-0.8, MIT, 4.0)
        gl = ext(cut, 0, GL)
        m = m + gl + ext((cs_union(bars) + rim) ^ cut.offset(0.05, MIT, 4.0), 0, 1.6)
    return m, gl


# ------------------------------------------------------------------ what is in the windows
DW, DH = 29.4, 27.6                                # a display's backing, from the floor of its window


def _fold(x0, x1, y, n, d):
    """A hem in ``n`` folds."""
    x = np.linspace(x0, x1, 8 * n + 1)
    return list(zip(x, y - d * np.abs(np.sin(math.pi * n * (x - x0) / (x1 - x0)))))


def _gown(c, kind=0):
    """A gown on its form, 21 high: [(shape, relief)]."""
    if kind == 0:                                               # a trumpet skirt, leg-of-mutton sleeves
        body = [(-1.5, 16.6), (-2.6, 14.6), (-1.3, 11.4), (-2.2, 9.0), (-3.2, 5.0), (-5.6, 1.4)]
    else:                                                       # a bell
        body = [(-1.7, 16.4), (-2.4, 14.4), (-1.25, 11.6), (-3.6, 8.4), (-5.0, 5.0), (-5.5, 1.4)]
    lf = _spline(np.array(body), 5)
    g = poly(np.vstack([lf, _fold(-5.5 if kind else -5.6, 5.5 if kind else 5.6, 1.4, 5, 0.7), np.c_[-lf[::-1, 0], lf[::-1, 1]]]))
    neck = rect(-0.6, 16.0, 0.6, 18.0) + circle((0, 18.2), 0.95, 18)
    sl = both(oval(1.75, 1.5, (2.9, 14.6), turn=-30) + band([(3.2, 13.6), (3.9, 11.4), (2.4, 9.8)], (0.8, 0.55), 5)) if kind == 0 else both(oval(1.3, 1.1, (2.4, 15.0), turn=-35))
    cut = [line([(0.0, 9.6), (0.0, 1.2)], 0.45)] + [line([(0.7 * e, 9.6), (3.0 * e, 1.0)], 0.45) for e in (1, -1)] if kind else [band([(e * 0.7, 9.0), (e * 1.4, 5.0), (e * 3.4, 1.0)], 0.22, 5) for e in (1, -1)]
    sash = rect(-1.7, 10.9, 1.7, 11.9) if kind == 0 else band([(-3.6, 6.4), (0, 5.2), (3.6, 6.4)], 0.5, 6)
    stand = rect(-0.6, 0.0, 0.6, 1.6) + rect(-2.4, -0.2, 2.4, 0.7)
    q = [(neck + stand, 0.6), (sl, 0.8), ((g - cs_union(cut)), 1.0), (sash, 1.6)]
    if kind:
        q.append((cs_union([circle((x, 5.0 + 0.09 * x * x), 0.6, 12) for x in (-2.6, 0, 2.6)]), 1.8))
    return [(a.translate((c, 0)), h) for a, h in q]


def _hat(c, y, w, crown, kind):
    """A hat on its stand."""
    x = c
    brim = oval(w / 2, 1.0, (x, y))
    if kind == 0:                                               # a tall crown and a plume
        cr = poly([(x - crown / 2, y), (x + crown / 2, y), (x + crown * .42, y + 3.4), (x - crown * .42, y + 3.4)]) + oval(crown * .42, .6, (x, y + 3.4))
        tr = [band([(x - crown * .3, y + 1.0), (x - 3.4, y + 4.0), (x - 1.4, y + 6.2), (x + 1.4, y + 5.4)], (0.5, 1.15, 1.0, 0.5), 6), rect(x - crown / 2, y + .3, x + crown / 2, y + 1.3)]
    elif kind == 1:                                             # a round crown, roses
        cr = oval(crown / 2, 4.2, (x, y + 0.4)) ^ rect(x - 9, y, x + 9, y + 9)
        tr = [circle((x + d, y + 1.1), 0.95, 16) for d in (-1.7, 0.1, 1.9)]
    else:                                                       # a bow
        cr = oval(crown / 2, 4.0, (x, y + 0.4)) ^ rect(x - 9, y, x + 9, y + 9)
        tr = [oval(1.5, .9, (x - 1.4, y + 1.5), turn=-25), oval(1.5, .9, (x + 1.4, y + 1.5), turn=25), circle((x, y + 1.3), .7, 14)]
    return [(brim + cr, 1.0), (cs_union(tr), 1.7)]


def _spline_sheet():
    """A length of cloth hung over a rail, spotted, its folds showing at the foot."""
    m = poly(np.vstack([[(3.6, 17.0)], _spline(np.array([(3.6, 14.0), (3.9, 8.0), (2.9, 1.0)]), 6), _fold(2.9, 12.2, 1.0, 3, 0.8), _spline(np.array([(12.2, 1.0), (10.9, 8.0), (10.9, 14.0)]), 6), [(10.9, 17.0)]]))
    m = m - cs_union([band([(5.7, -0.5), (6.0, 3.0), (6.1, 5.6)], (0.45, 0.42, 0.4), 5), band([(9.2, -0.5), (8.9, 3.0), (8.8, 5.6)], (0.45, 0.42, 0.4), 5)])
    return m - cs_union([circle(c, 0.75, 16) for c in ((5.4, 14.0), (9.1, 14.0), (7.25, 11.4), (5.5, 8.8), (9.1, 8.8))])


def display(k):
    """A dressed window, its floor on v = 0, centred on u = 0: [(shape, how far it stands from the backing)]."""
    out = []
    st = lambda x, y: rect(x - 0.5, 0, x + 0.5, y) + rect(x - 2.2, -0.2, x + 2.2, 0.8)
    if k == "hats":
        for x, y, w, cr, kd in ((-7.6, 8.6, 9.0, 5.8, 1), (0.6, 12.6, 9.8, 5.0, 0), (8.1, 7.2, 8.4, 5.6, 2)):
            out.append((st(x, y), 0.6))
            out += _hat(x, y, w, cr, kd)
    elif k == "gowns":
        out += _gown(-6.1, 0) + _gown(6.1, 1)
    elif k == "trunks":                                          # a domed trunk, a case on it, a hat box with a bow
        cut = lambda *q: cs_union([rect(*c) for c in q])
        tr = rect(-11.6, 0, 3.4, 5.8) + (poly(np.vstack([[(-11.6, 6.6), (3.4, 6.6)], _spline(np.array([(3.4, 8.6), (-0.4, 10.0), (-4.1, 10.3), (-7.8, 10.0), (-11.6, 8.6)]), 6)])))
        out.append((tr - cut((-9.0, -1, -8.1, 12), (-0.1, -1, 0.8, 12)), 1.2))
        out.append((rect(-5.4, 4.6, -2.8, 7.4), 1.8))
        cs = rect(-9.4, 11.2, 0.4, 16.6).offset(-0.8, RND, 2.0, 16).offset(0.8, RND, 2.0, 16)
        out.append((cs - cut((-7.6, 11, -6.8, 17), (-2.2, 11, -1.4, 17)), 1.2))
        out.append((band([(-6.0, 16.4), (-5.6, 18.2), (-3.4, 18.2), (-3.0, 16.4)], 0.5, 6), 1.2))
        out.append((rect(5.4, 0, 11.6, 5.6) + rect(4.8, 6.4, 12.2, 8.6), 1.2))
        out.append((rect(8.0, 0, 9.0, 8.6) + drop((8.5, 8.8), 28, 4.0, 2.4) + drop((8.5, 8.8), 152, 4.0, 2.4) + circle((8.5, 9.0), 1.0, 18), 1.8))
    elif k == "tea":
        cl = poly(np.vstack([_fold(-10.4, 10.4, 1.0, 9, 0.8), [(9.0, 7.6), (-9.0, 7.6)]]))
        out.append((cl - cs_union([line([(x * .88, 6.8), (x, 1.6)], .45) for x in (-6.9, -2.3, 2.3, 6.9)]), 0.8))
        out.append((oval(9.6, 0.9, (0, 7.8)), 1.4))
        pt = oval(3.1, 2.7, (-1.2, 11.2)) + rect(-3.0, 8.4, 0.6, 9.2) + oval(1.9, .8, (-1.2, 13.7)) + circle((-1.2, 14.8), .75, 14)
        out.append((pt + band([(1.4, 10.2), (3.4, 11.0), (4.2, 13.4)], (1.0, .6, .5), 6) + (oval(1.9, 1.9, (-4.4, 11.4)) - oval(1.05, 1.05, (-4.4, 11.4))), 1.6))
        for x in (-8.0, 7.2):
            out.append((poly([(x - 1.0, 8.6), (x + 1.0, 8.6), (x + 1.7, 11.2), (x - 1.7, 11.2)]) + rect(x - 2.0, 8.4, x + 2.0, 9.0) + CS(), 1.6))
    elif k == "toys":
        b = band([(-9.0, 5.0), (-7.0, 6.6), (-3.4, 6.2), (-1.4, 7.6)], (1.5, 1.7, 1.6, 1.4), 6)      # a rocking horse
        nk = band([(-1.8, 7.0), (-0.4, 10.0), (1.6, 11.6), (3.4, 10.0)], (1.6, 1.3, 1.35, .75), 6) + poly([(1.0, 12.2), (2.2, 12.2), (1.9, 13.9)])
        lg = cs_union([band([(x, 5.6), (x + d, 1.6)], (1.0, .6), 3) for x, d in ((-9.0, -1.0), (-7.8, 1.0), (-2.4, -.6), (-1.6, 1.4))])
        rk = band([(-13.0, 2.4), (-9.0, .5), (-4.5, 0.0), (0.0, .5), (3.6, 2.6)], .55, 6)
        tl = band([(-10.0, 5.6), (-12.0, 6.6), (-12.4, 3.6)], (.6, .9, .5), 6)
        hs = [(lg + rk, .8), (b + nk + tl, 1.2), (oval(1.9, 1.2, (-5.4, 7.7)) + band([(-5.4, 7.4), (-5.6, 4.2)], .5, 2), 1.8), (band([(-1.6, 9.4), (-.8, 11.6), (.6, 12.9)], (.9, .8, .5), 6), 1.8)]
        out += [(c.scale((0.96, 1.06)).translate((1.1, 0.4)), h) for c, h in hs]
        for x, y in ((7.1, 0.0), (10.9, 0.0), (9.0, 3.9)):
            out.append((rect(x - 1.8, y, x + 1.8, y + 3.6), 1.0))
            out.append(((rect(x - 1.8, y, x + 1.8, y + 3.6) - rect(x - 1.0, y + .8, x + 1.0, y + 2.8)) if y == 0 else rect(x - .5, y + .6, x + .5, y + 3.0) + rect(x - 1.1, y + 1.3, x + 1.1, y + 2.2), 1.6))
        out.append((circle((9.0, 10.0), 2.3, 28), 1.0))
        out.append((circle((9.0, 10.0), 2.3, 28) ^ rect(5, 9.5, 13, 10.6), 1.6))
    elif k == "cloth":                                           # three rolls seen from their ends, one length over a stand
        for c in ((-8.5, 3.8), (-0.8, 3.8), (-4.65, 10.5)):
            t = np.linspace(0, 1, 40)
            a, rr = 2 * math.pi * 1.25 * t - 0.6, 2.55 - 1.75 * t
            sp = band(np.c_[c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)], 0.4, 1)
            out.append((circle(c, 3.8, 44) - sp, 1.4))
        out.append((_spline_sheet(), 1.2))
        out.append((rect(2.2, 16.6, 12.2, 18.2) + circle((2.3, 17.4), 1.2, 18) + circle((12.1, 17.4), 1.2, 18), 1.8))
    elif k == "lamps":
        out.append((rect(-11.4, 0, -1.4, 5.0) + rect(-12.0, 4.6, -0.8, 5.6) + rect(-12.0, 0, -.8, .8), 1.0))   # a gramophone and its horn
        out.append((rect(-9.6, 1.6, -3.2, 3.8) - rect(-8.8, 2.4, -4.0, 3.0), 1.6))
        out.append((oval(3.6, .6, (-6.4, 6.2)) + band([(-2.0, 5.2), (-1.5, 7.6), (-3.6, 11.4)], (0.8, 0.9, 1.5), 6), 1.4))
        hn = poly(np.vstack([_spline(np.array([(-3.0, 6.0), (-4.6, 9.0), (-8.6, 11.8), (-10.6, 16.2)]), 6), _spline(np.array([(-10.6, 16.2), (-7.4, 17.8), (-4.0, 17.6), (-1.4, 15.0)]), 6), _spline(np.array([(-1.4, 15.0), (-3.0, 12.0), (-2.4, 8.4), (-1.8, 6.0)]), 6)]))
        out.append((hn - cs_union([band([(-3.9 - 0.45 * i, 12.4 - 0.3 * i), p], (.24, .34), 6) for i, p in enumerate(((-3.6, 17.4), (-6.8, 17.6), (-9.4, 16.8)))]), 1.2))
        sh = poly(np.vstack([[(4.4, 10.4)], _spline(np.array([(4.6, 11.4), (6.0, 14.0), (7.6, 15.4)]), 6), _spline(np.array([(8.4, 15.4), (10.0, 14.0), (11.4, 11.4)]), 6), [(11.6, 10.4)]]))      # a shaded lamp
        out.append((oval(2.3, 2.9, (8.0, 4.4)) + rect(5.8, 0, 10.2, 1.2) + rect(7.4, 6, 8.6, 10.6), 1.0))
        out.append((sh - cs_union([line([(8.0, 15.6), (x, 10.2)], .45) for x in (6.5, 9.5)]), 1.4))
        out.append((cs_union([circle((x, 10.2), .7, 12) for x in (4.9, 6.45, 8.0, 9.55, 11.1)]), 1.0))
    for x in (-8.4, 0.0, 8.4):                                  # a curtain looped up over all of it
        out.append((((oval(4.5, 3.6, (x, 24.4)) - oval(4.5, 1.7, (x, 24.4)).translate((0, 0.9))) + rect(x - 4.4, 23.4, x + 4.4, 26)) ^ rect(-13, 19, 13, 25.6), 0.8))
    out.append((cs_union([band([(x, 24.6), (x, 21.6), (x + 0.01, 19.4)], (0.5, 0.8, 1.05), 4) for x in (-12.0, -4.2, 4.2, 12.0)]) ^ rect(-13, 18, 13, 25.6), 1.2))
    return [(open_(c, 0.33), h) for c, h in out if not c.is_empty()]


SHOWS = ("hats", "gowns", "trunks", "tea", "toys", "cloth", "lamps")


def show_plate(k, t=1.4):
    """A display on its backing, one flat piece, the change at ``t``."""
    m = ext(rect(-DW / 2, -1.6, DW / 2, DH - 1.6), 0, t)
    m = m + ext(rect(-OW / 2 - 0.4, -1.6, OW / 2 + 0.4, 0.0), t - .01, t + 1.0)
    return m + union([ext(c ^ rect(-13, -1.6, 13, 24), t - .01, t + h) for c, h in display(k)])


# ------------------------------------------------------------------ the tiled floors' windows: a dark sash, a glazed frame
def _beads(cs, r=0.62, p=1.75):
    """Beads along the outline of ``cs``."""
    out = []
    for q in cs.to_polygons():
        q = np.vstack([q, q[:1]])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        n = max(3, round(d[-1] / p))
        for t in np.linspace(0, d[-1], n + 1)[:-1]:
            out.append(circle((float(np.interp(t, d, q[:, 0])), float(np.interp(t, d, q[:, 1]))), r, 12))
    return cs_union(out)


def _bow(w, h, rise, n=25):
    x = np.linspace(-w / 2, w / 2, n)
    return poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], np.c_[x, h - rise * (2 * x / w) ** 2][::-1]]))


def win_three(w=16.8, h=13.6):
    """The third floor: one broad light under a basket arch, its hood rolled up at the ends, a great palmette on the crown of it,
    buds down the sides and a festoon under the sill."""
    op = _bow(w, h, 2.6)
    m = 4.0
    bars = both(rect(m - 0.5, 0, m + 0.5, 99)) + rect(-99, h * 0.62, 99, h * 0.62 + 0.8)
    fl = op.offset(1.3, MIT, 4.0) ^ rect(-99, -0.2, 99, 99)
    sill = rect(-w / 2 - 2.0, -1.7, w / 2 + 2.0, 0.0)
    x = np.linspace(-w / 2 - 1.3, w / 2 + 1.3, 31)
    arc = lambda d: np.c_[x, h - 2.6 * (2 * x / w) ** 2 * 0.86 + d]
    hood = poly(np.vstack([arc(0.9), arc(2.5)[::-1]]))
    e = arc(1.7)[-1]
    roll = both(circle((e[0] + 0.15, e[1] - 0.5), 1.45, 24))
    eye = both(circle((e[0] + 0.15, e[1] - 0.5), 0.75, 18))
    palm = burst((0, h + 2.2), 5.6, 7, 6, 174, 1.75, 1.7, 1.35)
    spray = both(blade((5.2, h + 1.5), 2, 4.6, 1.7, -22))
    pg = (palm + spray).offset(0.45, RND, 2.0, 12).offset(0.4, RND, 2.0, 12).offset(-0.4, RND, 2.0, 12)
    buds = both(cs_union([drop((w / 2 + 1.25, y + 1.5), -90, 3.0, 1.9) for y in (7.0, 4.0, 1.2)]))
    slip = both(rect(w / 2, 0, w / 2 + 2.0, 9.2))
    fest = both(band([(0.4, -2.0), (w / 4, -3.5), (w / 2 + 0.6, -2.0)], (0.55, 1.15, 0.55), 8)) + circle((0, -2.4), 1.15, 20) + both(circle((w / 2 + 0.9, -2.3), 1.0, 20))
    fest = fest + rect(-w / 2 - 1.2, -2.2, w / 2 + 1.2, -1.6)
    ring = fl - op.offset(-0.35, MIT, 4.0)
    back = cs_union([fl, slip, sill, hood, roll, pg, fest]).offset(0.9, RND, 2.0, 16).offset(-0.9, RND, 2.0, 16) - op.offset(-0.35, MIT, 4.0)
    frame = [(back, 0.0, 0.8), (ring, 0.0, 0.8), (slip, 0.0, 0.8), (buds, 0.79, 1.6), (hood, 0.0, 1.8), (roll, 0.0, 2.4), (eye, 2.39, 2.8), (pg, 0.0, 1.0), (palm + spray, 0.99, 2.2), (fest, 0.0, 1.4), (sill, 0.0, 2.0)]
    return _insert(op, bars, frame, back + op)


def win_four(w=19.6, h=17.0):
    """The top floor's loggia: three arches on swelling colonettes, a berry in every spandrel, one glass behind them."""
    q = w / 3
    r = q / 2 - 0.45
    op = cs_union([rect(x - r, 0, x + r, h - r) + circle((x, h - r), r, 40) for x in (-q, 0, q)]) + rect(-w / 2 + 0.45, 0, w / 2 - 0.45, h - r - 2.0)
    col = lambda x: cs_union([poly(np.vstack([_spline(np.array([(x + a, z) for a, z in ((0.95, 0.0), (0.7, 1.2), (1.25, 4.4), (0.75, 9.0), (0.65, h - r - 2.6))]), 6), _spline(np.array([(x - a, z) for a, z in ((0.95, 0.0), (0.7, 1.2), (1.25, 4.4), (0.75, 9.0), (0.65, h - r - 2.6))]), 6)[::-1]])),
                              poly([(x - 0.65, h - r - 2.7), (x + 0.65, h - r - 2.7), (x + 1.7, h - r - 0.6), (x + 1.7, h - r), (x - 1.7, h - r), (x - 1.7, h - r - 0.6)])])
    bars = both(rect(q / 2 - 0.45, 0, q / 2 + 0.45, 99)) + cs_union([rect(x - r, h * 0.42, x + r, h * 0.42 + 0.8) for x in (-q, 0, q)])
    fl = (cs_union([circle((x, h - r), r + 1.5, 40) for x in (-q, 0, q)]) + rect(-w / 2 - 0.95, 0, w / 2 + 0.95, h - r))
    top = both(circle((q / 2, h - r + 3.0), 1.05, 18)) + both(circle((w / 2 + 0.3, h - r + 1.0), 0.95, 18))
    hood = cs_union([(circle((x, h - r), r + 1.5, 40) - circle((x, h - r), r + 0.7, 40)) ^ rect(-99, h - r, 99, 99) for x in (-q, 0, q)])
    sill = rect(-w / 2 - 1.6, -1.8, w / 2 + 1.6, 0.0)
    feet = both(poly([(w / 2 - 4.0, -1.7), (w / 2 + 0.6, -1.7), (w / 2 - 0.6, -2.9), (w / 2 - 2.8, -2.9)]))
    clip = rect(-w / 2 - 1.6, -3, w / 2 + 1.6, 99)
    frame = [((fl - op.offset(-0.35, MIT, 4.0)) ^ clip, 0.0, 0.8), (both(col(q / 2)), -0.9, 1.4), (both(col(w / 2 + 0.05)) ^ clip, 0.0, 1.4), (hood ^ clip, 0.0, 1.3), (top ^ clip, 0.0, 1.8), (sill, 0.0, 1.8), (feet, 0.0, 1.2)]
    seat = (cs_union([fl, sill, top, feet, both(col(w / 2 + 0.05))]) ^ clip).offset(0.9, RND, 2.0, 16).offset(-0.9, RND, 2.0, 16)
    m = _insert(op, bars, [((seat - op.offset(-0.35, MIT, 4.0)), 0.0, 0.8)] + frame, seat)
    c = w / 2 - 0.45                                            # the hole in the wall: one flat-topped opening, no fingers hanging between the arches
    m["cut"] = poly([(-c, 0), (c, 0), (c, h - 2.0), (c - 2.0, h), (2.0 - c, h), (-c, h - 2.0)]) + op
    return m


def win_two(w=12.4, h=15.6, kind=0):
    """Behind: a pair of sashes under one lintel, three buds on it (or a leaf at each end)."""
    op = _bow(w, h, 0.8)
    bars = rect(-0.7, 0, 0.7, 99) + rect(-9, h * 0.5 - 0.4, 9, h * 0.5 + 0.4)
    lt = _bow(w + 2.4, h + 2.6, 0.9) - rect(-99, -9, 99, h - 1.2)
    orn = cs_union([oval(0.8, 0.95, (x, h + 1.2)) for x in (-3.4, 0, 3.4)]) if kind == 0 else both(blade((1.2, h + 0.7), 12, 4.6, 1.6, 6)) + circle((0, h + 1.2), 0.8, 16)
    side = (op.offset(1.1, MIT, 4.0) - op.offset(-0.35, MIT, 4.0)) ^ rect(-99, 0, 99, h)
    sill = rect(-w / 2 - 1.2, -1.6, w / 2 + 1.2, 0.0)
    return _insert(op, bars, [(side, 0.0, 0.8), (lt, 0.0, 0.8), (orn, 0.79, 1.4), (sill, 0.0, 1.6)], cs_union([side, lt, sill, op]))


def win_stair(w=6.4, h=13.6):
    """On the stair: one tall light with a leaf-shaped head."""
    x = np.linspace(0, 1, 13)
    top = np.c_[w / 2 * (1 - x) ** 0.62, h - 5.0 + 5.0 * x ** 0.9]
    op = poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], top, (top * (-1, 1))[::-1][1:]]))
    bars = rect(-9, 3.9, 9, 4.7) + rect(-9, 8.2, 9, 9.0)
    fl = op.offset(1.2, RND, 2.0, 16) ^ rect(-9, 0, 9, 99)
    sill = rect(-w / 2 - 1.2, -1.6, w / 2 + 1.2, 0.0)
    return _insert(op, bars, [(fl - op.offset(-0.35, MIT, 4.0), 0.0, 0.8), (_beads(op.offset(0.6, RND, 2.0, 16) ^ rect(-9, 0.6, 9, 99), 0.6, 2.4) ^ fl, 0.79, 1.4), (sill, 0.0, 1.6)], cs_union([fl, sill]))


# ------------------------------------------------------------------ round the corner
def wrap(m, c, R, a0=-135.0, fine=1.1):
    """What was drawn flat, bent round a drum: u = 0 on the bearing ``a0``, u to the right, w outward from the radius ``R``."""
    m = m.refine_to_length(fine)
    k = math.radians(a0)

    def f(v):
        v = np.asarray(v)
        th, r = k + v[:, 0] / R, R + v[:, 2]
        return np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th), v[:, 1]]
    return m.warp_batch(f)


def soft(cs, w0, w1, step=0.4):
    """Relief that prints standing up: it comes out ``step`` at a time."""
    n = max(1, round((w1 - w0) / step))
    q = (w1 - w0) / n
    return union([ext(cs.offset(-0.14 * k, RND, 2.0, 12) if k else cs, w0 - 0.05, w0 + q * (k + 1)) for k in range(n)])


def bend(m, c, R, a0=-135.0, fine=1.1):
    """What was drawn on the flat of a ceiling, bent round a drum: u along it, v outward from the radius ``R``, w up."""
    k = math.radians(a0)

    def f(v):
        v = np.asarray(v)
        th, r = k - v[:, 0] / R, R + v[:, 1]
        return np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th), v[:, 2]]
    return m.mirror((1, 0, 0)).refine_to_length(fine).warp_batch(f)


def fit(L, p):
    n = max(1, round(L / p))
    return n, L / n


def rep(f, L, h, p):
    """``f(q)``, drawn about u = 0 for a bay ``q`` wide, in every bay of a band ``L`` by ``h``."""
    n, q = fit(L, p)
    c = f(q)
    return cs_union([c.translate((q * (k + 0.5), 0)) for k in range(n)]) ^ rect(0, 0, L, h)


def leaf_light(x, v0, w, h, n=17):
    """A tall light with a round head drawn up to a soft point."""
    t = np.linspace(0, 1, n)
    top = np.c_[w / 2 * np.cos(t * math.pi / 2) ** 0.85, h - w * 0.62 + w * 0.62 * np.sin(t * math.pi / 2) ** 0.9]
    return poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], top, (top * (-1, 1))[::-1][1:]])).translate((x, v0))


def drum_light(x, v0, w, h, kind=0):
    if kind:
        return leaf_light(x, v0, w, h)
    return rect(x - w / 2, v0, x + w / 2, v0 + h - w / 2) + circle((x, v0 + h - w / 2), w / 2, 48)


def soffit(L, d, n, bar=2.2):
    """The carved underside of the roof slab, ``n`` panels between the consoles: a palmette in each, a rope of berries along the edge."""
    q = L / n
    c = burst((0, 0.9), d - 1.6, 5, 16, 164, 1.7, 1.5, 1.1)
    out = [c.translate((q * (k + 0.5), 0)) for k in range(n)] + [rect(q * k - bar / 2, 0, q * k + bar / 2, d) for k in range(n + 1)]
    out.append(rect(0, d - 0.9, L, d))
    return open_(cs_union(out) ^ rect(0, 0, L, d), 0.34)


# ------------------------------------------------------------------ doors and signs, flat on their backs
def _leafed(op, glass, t=1.6, r=0.8, extra=None):
    """A door: a rim, panes sunk between bronze stiles."""
    rel = op - cs_union(glass)
    m = ext(op, 0, t) + ext(rel ^ op, t - 0.01, t + r * 0.5)
    if extra is not None:
        m = m + ext(open_(extra ^ op, 0.34), t, t + r)
    return m


def entry_door():
    """A pair of doors under a fan light, 12.6 wide and 28.3 high."""
    op = rect(-6.3, 0, 6.3, 22.0) + circle((0, 22.0), 6.3, 48)
    g = [both(rect(1.0, 6.4, 4.9, 11.4)), both(rect(1.0, 12.4, 4.9, 18.6))]
    fan = (circle((0, 21.0), 5.6, 40) - circle((0, 21.0), 2.2, 24)) ^ rect(-9, 21.0, 9, 99) ^ circle((0, 22.0), 5.1, 48)
    fan = fan - cs_union([line([(0, 21.0), (9 * math.cos(math.radians(a)), 21.0 + 9 * math.sin(math.radians(a)))], 0.85) for a in (45, 90, 135)])
    ex = both(burst((3.0, 1.3), 4.4, 5, 24, 156, 1.2, 1.1, 0.8)) + circle((0, 21.0), 1.4, 24) + both(oval(0.6, 2.4, (0.95, 11.9)))
    return _leafed(op, g + [fan], extra=ex)


def bay_door(w=24.0, h=24.0):
    """A delivery door of narrow slats, a leaf boss on the bar it is lifted by."""
    op = rect(-w / 2, 0, w / 2, h)
    m = ext(op, 0, 1.6)
    rel = cs_union([rect(-w / 2 + 1.6, z, w / 2 - 1.6, z + 1.2) for z in np.arange(2.6, h - 2.6, 2.0)])
    rim = op - rect(-w / 2 + 1.1, -1, w / 2 - 1.1, h - 1.1)
    return m + ext(rel, 1.59, 2.0) + ext(rim + rect(-w / 2, 0, w / 2, 1.8), 1.59, 2.4) + ext(both(burst((5.4, 2.0), 4.4, 5, 14, 166, 1.2, 1.2, 0.9)), 1.6, 2.4)


def hatch(w=12.2, h=14.2):
    """The loading door under the hoist: two ledged leaves and a sill."""
    op = rect(-w / 2, 0, w / 2, h)
    rel = (op - op.offset(-1.2, MIT, 4.0)) + rect(-0.9, 0, 0.9, h) + both(line([(1.4, 1.8), (w / 2 - 1.6, h / 2 - 0.6)], 1.0)) + both(line([(1.4, h - 1.8), (w / 2 - 1.6, h / 2 + 0.6)], 1.0)) + rect(-w / 2, h / 2 - 0.6, w / 2, h / 2 + 0.6)
    return ext(op, 0, 1.6) + ext(open_(rel ^ op, 0.34), 1.59, 2.2) + ext(rect(-w / 2, 0, w / 2, 1.4), 1.6, 2.4)


def back_door(w=10.4, h=21.0):
    op = rect(-w / 2, 0, w / 2, h)
    return _leafed(op, [both(rect(0.55, 9.6, 3.9, 19.2)), both(rect(0.55, 1.6, 3.9, 7.8))], extra=both(blade((0.5, 8.7), 4, 4.2, 1.5)) + circle((0, 8.7), 1.0, 18))


def sign(s, L, H, h, wide=1.0, room=3.0, dress=True):
    """A name board from u = 0: a rim and letters of one height proud of it, a palmette at either end, and a vine too if there is room
    (none of it unless ``dress``)."""
    c, w = text(s, h, thin=0.95, wide=wide)
    e = (L - w) / 2 - room
    assert e > 1.5, (s, w, L)
    g = rect(0, 0, L, H)
    rim = g - g.offset(-0.75, MIT, 4.0)
    a = min(e - 1.6, 5.0)
    ends = burst((0, 0), a, 5, 24, 156, 1.35, 1.3, 1.05).rotate(-90).translate((1.7, H / 2)) if a > 2.6 and dress else CS()
    if e > 14:
        ends = ends + scrollwork(e - 7.6, H - 3.0, 9.0).translate((7.6, 1.5))
    rel = rim + c.translate(((L - w) / 2, (H - h) / 2)) + ends + mir(ends, L / 2)
    return ext(g, 0, 1.4) + ext(open_(rel ^ g, 0.3), 1.39, 2.0)


def wall_sign(L=112.0, H=58.0):
    """The painted wall: the name over what the house sells, a gown at one side and a hat at the other."""
    g = rect(0, 0, L, H).offset(-3.0, MIT, 4.0).offset(3.0, RND, 2.0, 32)
    rel = [(g.offset(-1.0, MIT, 4.0) - g.offset(-1.9, MIT, 4.0), 0.6)]

    def put(s, h, y, k=1.0):
        c, w = text(s, h, thin=1.0, wide=k)
        assert w < L - 6, (s, w)
        rel.append((c.translate(((L - w) / 2, y)), 0.6))
        return w
    put("LOCKRIDGE & VANE", 8.4, 44.6, 0.97)
    rel.append((scrollwork(92.0, 5.4, 11.5).translate((10.0, 37.6)), 0.6))
    put("GOWNS", 7.4, 28.0, 1.1)
    put("HATS", 7.4, 17.0, 1.1)
    put("HOUSEWARES", 7.4, 6.0, 0.94)
    for c, z in _gown(0, 0):
        rel.append((c.scale((1.12, 1.12)).translate((17.6, 14.6)), 0.6 + 0.25 * z))
    st = rect(-0.6, 0, 0.6, 12) + rect(-3, 0, 3, 1)
    rel.append((st.scale((1.1, 1.0)).translate((94.4, 14.6)), 0.6))
    for c, z in _hat(0, 0, 10.4, 5.6, 0):
        rel.append((c.scale((1.3, 1.3)).translate((94.4, 26.0)), 0.6 + 0.25 * z))
    m = ext(g, 0, 1.4)
    for c, z in rel:
        m = m + ext(open_(c ^ g, 0.3), 1.39, 1.4 + round(z / 0.2) * 0.2)
    return m


# ------------------------------------------------------------------ over the roof
def _lathe(prof, seg=96):
    return revolve([(float(r), float(z)) for r, z in prof], seg)


def crown():
    """The drum's crown, each piece from z = 0: (tiled drum, bronze leaves, plum bud, mast)."""
    Rb = 31.4
    d = _lathe([(Rb - 2.0, 0), (Rb + 1.4, 0), (Rb + 1.4, 1.0), (Rb, 1.8), (Rb, 5.6), (Rb + 1.6, 6.8), (Rb + 1.6, 8.0), (12.0, 8.0), (12.0, 6.6), (Rb - 2.0, 6.6)], 180)
    n = 18
    L = 2 * math.pi * Rb
    ov = cs_union([oval(3.6, 1.6, (L * (k + 0.5) / n, 3.7)) - oval(2.4, 0.75, (L * (k + 0.5) / n, 3.7)) + oval(1.3, 0.45, (L * (k + 0.5) / n, 3.7)).offset(0.1) for k in range(n)] + [circle((L * (k + 0.03) / n + 0.0, 3.7), 0.95, 16) for k in range(n)])
    d = d + union([wrap(soft(ov ^ rect(L * i / 3, 0, L * (i + 1) / 3, 8), 0.0, 0.8), (0, 0), Rb) for i in range(3)])
    # the leaves: great lobed ones, a blade with a berry between, all of one ring; they lean out as they rise
    R0, m = 26.0, 12
    L = 2 * math.pi * R0
    q = L / m
    lobes = [blade((0, 3.0), 90, 15.6, 4.6), blade((1.2, 3.0), 68, 13.0, 3.4, -10), blade((1.9, 2.4), 49, 8.6, 2.7, -8)]
    one = lobes[0] + both(lobes[1]) + both(lobes[2]) + rect(-2.4, 0, 2.4, 6.0) + circle((0, 3.4), 2.2, 24)
    two = blade((0, 0.5), 90, 10.6, 2.6) + circle((0, 11.6), 1.7, 24)
    foot = rect(0, 0, L, 2.8)
    g = cs_union([one.offset(0.3, RND, 2.0, 12).translate((q * k, 0)) for k in range(m + 1)] + [two.translate((q * (k + 0.5), 0)) for k in range(m)] + [rect(0, 0, L, 3.6)]) ^ rect(0, 0, L, 30)
    vein = cs_union([lobes[0].offset(-0.45, RND, 2.0, 12), both(lobes[1].offset(-0.45, RND, 2.0, 12) - lobes[0].offset(0.45, RND, 2.0, 12)), both(lobes[2].offset(-0.4, RND, 2.0, 12) - lobes[1].offset(0.45, RND, 2.0, 12)), circle((0, 3.4), 1.7, 24)])
    r = cs_union([vein.translate((q * k, 0)) for k in range(m + 1)] + [circle((q * (k + 0.5), 11.6), 1.5, 20) for k in range(m)] + [(rect(0, 2.8, L, 3.6) - cs_union([circle((q * k, 3.4), 2.4, 24) for k in range(m + 1)])), rect(0, 0, L, 0.8)]) ^ rect(0, 0, L, 30)
    r = open_(r, 0.34)
    lv = union([wrap(ext(foot ^ rect(L * i / 3, 0, L * (i + 1) / 3 + 0.02, 30), -1.0, 2.2) + ext(g ^ rect(L * i / 3, 0, L * (i + 1) / 3 + 0.02, 30), 0, 1.8) + soft(r ^ g ^ rect(L * i / 3, 0, L * (i + 1) / 3 + 0.02, 30), 1.8, 2.6), (0, 0), R0, 0.0) for i in range(3)])

    def lean(v):
        v = np.asarray(v)
        r, z = np.hypot(v[:, 0], v[:, 1]), v[:, 2]
        k = (r + 0.010 * np.maximum(z - 2.0, 0) ** 2 + 0.0010 * np.maximum(z - 9.0, 0) ** 3) / r
        return np.c_[v[:, 0] * k, v[:, 1] * k, z]
    lv = lv.refine_to_length(1.6).warp_batch(lean)
    # the bud: three rings of pointed petals, each closing over the next
    P = np.array([(17.6, 0.0), (19.4, 4.0), (19.8, 8.0), (18.4, 13.0), (15.2, 19.0), (10.8, 25.0), (6.2, 30.4), (3.2, 34.0)])
    S = _spline(P, 8)
    out = _lathe([(0, 0)] + [tuple(p) for p in S] + [(0, 34.0)], 288)
    inn = _lathe([(0, -0.1), (15.2, -0.1)] + [(max(r - 2.0, 0.0), z) for r, z in S if z < 30.4] + [(2.2, 32.0), (0, 33.2)], 90)
    H, N = 34.0, 7

    def petals(v):
        v = np.asarray(v)
        r, th, z = np.hypot(v[:, 0], v[:, 1]), np.arctan2(v[:, 1], v[:, 0]), v[:, 2]
        add = np.zeros(len(v))
        foot = np.clip(z / 2.0, 0.0, 1.0)
        for ph, zt, dz, s_, b in ((0.0, 99.0, 0.0, 0.0, 1.0), (0.5, 28.0, 8.5, 0.9, 0.9), (0.0, 19.5, 8.5, 1.0, 1.0)):
            t = np.abs(np.mod(N * th / (2 * math.pi) + ph, 1.0) - 0.5) * 2
            h = zt - dz * t ** 0.85
            on = np.clip((h - z) / 0.5, 0.0, 1.0)
            env = np.clip((H - z) / 12.0, 0.0, 1.0)
            add += on * (s_ + b * (1 - t ** 2) * env) * foot + (on * 0.5 * np.clip((z - h + 4.0) / 4.0, 0, 1) if dz else 0.0)
        k = np.where((r > 2.0) & (z > 0.01) & (z < H - 0.01), (r + add) / np.maximum(r, 1e-6), 1.0)
        return np.c_[v[:, 0] * k, v[:, 1] * k, z]
    bud = out.refine_to_length(0.8).warp_batch(petals) - inn + M.cylinder(3.0, 1.6, 1.4, 24).translate([0, 0, 33.9])
    ms = _lathe([(0, 0), (3.6, 0), (4.0, 0.8), (2.9, 1.8), (2.6, 2.6), (3.1, 3.6), (3.1, 4.2), (2.4, 5.4), (1.9, 6.0), (1.0, 8.2), (0.5, 8.6), (0, 8.6)], 40)
    ms = ms + union([M.sphere(1.15, 16).translate([2.5 * math.cos(a), 2.5 * math.sin(a), 3.9]) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]) - M.cylinder(3.2, 1.8, 1.6, 24).translate([0, 0, -0.01])
    return d, main_(lv), main_(bud), main_(ms).translate([0, 0, 34.0])


def skylight(a, b, h, n=12):
    """An oval dome of coloured glass, from z = 0, in two pieces that print standing up without support: the panes, one solid with
    slots down to its foot, and the leading, a star of walls round a hub that drops into them. (panes, leading)"""
    k, t = 20.0, np.linspace(0, 1, 15)
    pr = [(0, 0), (1.0, 0), (1.0, 1.4)] + [(math.cos(q * math.pi / 2) ** 0.9, 1.4 + (h - 1.4) * math.sin(q * math.pi / 2)) for q in t[1:-1]] + [(0, h)]
    dome = revolve([(float(r * k), float(z)) for r, z in pr], 112).scale((a / k, b / k, 1.0))
    out = dome.scale((1 + 0.7 / a, 1 + 0.7 / b, 1 + 0.6 / h))
    x = b / a
    m = 0.60 * a

    def star(g):
        c = cs_union([line([(0.01 if i % 2 == 0 else m * math.cos(w) / math.hypot(math.cos(w), math.sin(w)), 0.0 if i % 2 == 0 else m * x * math.sin(w)),
                            (40 * math.cos(w), 40 * x * math.sin(w))], 1.3 + 2 * g) for i, w in enumerate(np.arange(n) * 2 * math.pi / n)])
        ring = oval(m + 0.65 + g, m * x + 0.65 + g, n=96) - oval(m - 0.65 - g, m * x - 0.65 - g, n=96)
        return c + ring + oval(4.4 + g, 3.8 + g)
    lead = (out ^ slab(star(0.0), 2.5, 99)) + _lathe([(0, h - 1.0), (3.4, h - 1.0), (3.4, h + 0.6), (2.6, h + 1.2), (1.9, h + 2.4), (0.9, h + 3.4), (0, h + 3.6)], 32)
    glass = main_(dome - slab(star(0.15), 2.3, 99))
    return glass, main_(lead)


def _palm(x, h, s=1.0):
    """A potted palm."""
    f = [blade((x, h * 0.55), a, h * 0.52 * s, 1.5 * s, b) for a, b in ((90, 0), (60, -36), (120, 36), (28, -50), (152, 50))]
    return cs_union(f) + rect(x - 0.5, 2.0, x + 0.5, h * 0.6) + poly([(x - 1.3, 0), (x + 1.3, 0), (x + 1.9, 2.8), (x - 1.9, 2.8)])


def glasshouse(L=56.0, B=26.0, H=14.6, rise=10.4):
    """The tea room, its corner at the origin: (core, [(name, frame, plate)]). Pale panes on the plates, bars and palms in bronze."""
    t = 1.6
    k = t + 0.4
    sec = poly([(0, 0), (B, 0), (B, H), (B / 2, H + rise), (0, H)])
    c = ext(sec, 0, L)
    c = c.transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    hollow = ext(sec.offset(-k, MIT, 4.0) + rect(k, -1, B - k, 5), k, L - k).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    core = c - hollow - ext(rect(k + 3, k + 3, L - k - 3, B - k - 3), 0, 90)

    def plate(g, rel):
        return ext(g, 0, 1.0) + ext(open_(((g - g.offset(-1.0, MIT, 4.0)) + rel) ^ g, 0.36), 0.99, 2.0)

    def bars(x0, x1, n, z0, z1):
        return cs_union([rect(x0 + (x1 - x0) * i / n - 0.45, z0, x0 + (x1 - x0) * i / n + 0.45, z1) for i in range(1, n)])
    pl = []
    w = rect(0, 0, L, H - 1.75)
    rel = rect(0, 0, L, 2.6) + bars(0, L, 8, 0, H) + rect(0, 9.6, L, 10.5) + cs_union([_palm(L * (i + 0.5) / 8 , 10.0).translate((0, 2.0)) for i in (1, 6)])
    tab = rect(-2.6, 6.0, 2.6, 7.0) + rect(-0.5, 2.4, 0.5, 6.4) + oval(1.0, 0.9, (0, 7.8))
    pl.append(("SOUTH", np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]]), plate(w, rel + cs_union([tab.translate((L * (i + 0.5) / 8, 0)) for i in (3, 4)]))))
    pl.append(("NORTH", np.array([[-1.0, 0, 0, L], [0, 0, 1.0, B], [0, 1.0, 0, 0]]), plate(w, rel + cs_union([_palm(L * (i + 0.5) / 8, 10.0).translate((0, 2.0)) for i in (3, 4)]))))
    e = poly([(-2.0, 0), (B + 2.0, 0), (B + 2.0, H - 1.8), (B / 2, H + rise - 0.2), (-2.0, H - 1.8)])
    er = rect(-3, 0, B + 3, 2.6) + rect(-3, H - 2.6, B + 3, H - 1.6) + cs_union([rect(x - 0.45, 0, x + 0.45, H) for x in (5.0, B - 5.0)]) + burst((B / 2, H - 0.2), rise - 1.4, 5, 24, 156, 2.0, 2.0, 1.4)
    dr = (rect(B / 2 - 4.0, 0, B / 2 + 4.0, 11.4) - rect(B / 2 - 3.0, 3.4, B / 2 - 0.5, 10.4) - rect(B / 2 + 0.5, 3.4, B / 2 + 3.0, 10.4))
    er2 = er + _palm(B / 2, 10.0, 1.15).translate((0, 2.0))
    pl.append(("WEST", np.array([[0, 0, -1.0, 0], [-1.0, 0, 0, B], [0, 1.0, 0, 0]]), plate(e, er + dr)))
    pl.append(("EAST", np.array([[0, 0, 1.0, L], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]), plate(e, er2)))
    sl = math.hypot(B / 2, rise)
    cs, sn = B / 2 / sl, rise / sl
    ov = 3.0
    for nm, up in (("ROOF-1", 2.2), ("ROOF-2", -0.6)):
        g = rect(-3.4, -ov, L + 3.4, sl + up)
        rf = bars(-3.4, L + 3.4, 9, -9, 99) + rect(-9, sl * 0.52, 99, sl * 0.52 + 0.9) + rect(-9, sl - 1.8, 99, sl + 9)
        if up > 0:                                              # leaves along the ridge
            n, q = fit(L + 6.8, 5.2)
            lf = cs_union([burst((-3.4 + q * (k + 0.5), sl + up - 0.3), 4.2, 5, 26, 154, 1.35, 1.2, 1.2) for k in range(n)])
            g, rf = g + lf.offset(0.12, RND, 2.0, 12), rf + lf
        m = plate(g, rf)
        A = np.array([[1.0, 0, 0, 0], [0, cs, -sn, 0], [0, sn, cs, H]]) if nm == "ROOF-1" else np.array([[-1.0, 0, 0, L], [0, -cs, sn, B], [0, sn, cs, H]])
        pl.append((nm, A, m))
    return core, pl


def stairhead(w, d, h):
    """The head of the stair, centred: (walls, a round-backed roof)."""
    g = rect(-w / 2, -d / 2, w / 2, d / 2)
    b = slab(g - g.offset(-1.8, MIT, 4.0), 0, h) + slab(g.offset(0.8, MIT, 4.0) - g.offset(-1.8, MIT, 4.0), h - 1.2, h) + slab(g.offset(0.4, MIT, 4.0) - g.offset(-1.8, MIT, 4.0), h - 1.6, h - 1.19)
    A = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -d / 2], [0, 1.0, 0, 0]])
    dr = rect(-3.6, 1.0, 3.6, 11.0) + circle((0, 11.0), 3.6, 32) - rect(-2.4, 6.0, -0.45, 11.2) - rect(0.45, 6.0, 2.4, 11.2)
    b = b + soft(dr, 0.0, 0.8).transform(A) + soft(both(rect(6.0, 3.0, 9.4, 11.0) - rect(6.8, 3.8, 8.6, 10.2)), 0.0, 0.8).transform(A)
    x = np.linspace(-w / 2 - 1.6, w / 2 + 1.6, 31)
    arc = poly(np.vstack([[(-w / 2 - 1.6, 0), (w / 2 + 1.6, 0)], np.c_[x, 1.2 + 3.4 * (1 - (x / (w / 2 + 1.6)) ** 2)][::-1]]))
    r = ext(arc, -d / 2 - 1.4, d / 2 + 1.4).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]]))
    seams = union([ext(arc.offset(0.5, MIT, 4.0) ^ rect(-99, 0, 99, 99), y - 0.5, y + 0.5).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])) for y in (-5.6, 0, 5.6)])
    return b, r + seams


# ------------------------------------------------------------------ behind and in front
def dock(L, d, h):
    """The loading dock against the wall (y = 0), steps at its left end: (solid, None)."""
    m = box([0, 0, 0], [L, d, h])
    m = m + union([box([x - 1.3, d - 0.05, h - 6.0], [x + 1.3, d + 1.2, h - 0.6]) for x in (10, 22, 34, 46, 58)])
    m = m + union([box([-3.0 * (k + 1), 1.0, 0], [0.05, 10.0, h * (3 - k) / 4]) for k in range(3)])
    pl = cs_union([rect(x - 0.2, -1, x + 0.2, d + 2) for x in np.arange(5.0, L, 5.0)])
    return m - slab(pl, h - 0.4, h + 1), None


def dock_canopy(L=40.0, d=13.0):
    """A canopy on two solid scrolled brackets, x along the wall about 0, y out of it, its top at z = 0; it glues on its back."""
    m = box([-L / 2, 0, -2.0], [L / 2, d, 0]) + box([-L / 2, 0, -3.8], [L / 2, 2.0, 0]) + box([-L / 2, d - 1.2, -3.2], [L / 2, d, 0])
    pr = poly([(0, 0), (d - 2.0, 0), (d - 2.6, -2.8), (7.0, -4.2), (3.8, -7.0), (2.8, -11.5), (0, -12.5)])
    for x in (-L / 2 + 2.0, L / 2 - 2.0):
        m = m + ext(pr, x - 1.0, x + 1.0).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])) + box([x - 2.0, 0, -12.5], [x + 2.0, 1.2, 0])
    sc = cs_union([oval(1.7, 2.0, (x, -3.0)) for x in np.linspace(-L / 2 + 1.8, L / 2 - 1.8, 11)]) ^ rect(-L / 2, -5.4, L / 2, -2.0)
    return m + ext(sc, 0, 1.4).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, d], [0, 1.0, 0, 0]]))


def freight():
    """What stands about on the dock and in the yard: [(name, solid, x, y, turn, colour, change)]."""
    def crate(a, b, h):
        m = box([-a / 2, -b / 2, 0], [a / 2, b / 2, h])
        for z in np.arange(2.0, h - 0.6, 2.0):
            m = m - (box([-a, -b, z - 0.2], [a, b, z + 0.2]) - box([-a / 2 + 0.4, -b / 2 + 0.4, 0], [a / 2 - 0.4, b / 2 - 0.4, h]))
        for sx in (-1, 1):
            m = m + box([min(sx * a / 2, sx * (a / 2 - 1.4)), -b / 2 - 0.4, 0], [max(sx * a / 2, sx * (a / 2 - 1.4)), b / 2 + 0.4, h])
        return m
    cr = crate(11, 9, 8) + crate(8, 7, 6.4).rotate([0, 0, 14]).translate([0.6, 0, 7.99]) + crate(8, 8, 6.4).rotate([0, 0, -8]).translate([9.3, -0.4, 0])
    hb = M()
    for x, y, z, r, h in ((0, 0, 0, 4.7, 5.0), (0.3, 0.2, 4.99, 3.8, 4.2), (0.1, 0.0, 9.18, 3.0, 3.6), (8.2, 1.2, 0, 3.8, 4.4)):
        b = M.cylinder(h, r - 0.4, r - 0.4, 40) + M.cylinder(1.4, r, r, 40).translate([0, 0, h - 1.4]) + M.cylinder(0.41, r - 0.4, r, 40).translate([0, 0, h - 1.8])
        hb = hb + (b + (box([-0.6, -r - 0.2, 0], [0.6, r + 0.2, h]) ^ M.cylinder(h, r + 0.2, r + 0.2, 40))).translate([x, y, z])
    hb = hb + box([3.0, -1.0, 0], [6.0, 2.0, 3.0])
    pf = [(0, 3.0), (2.9, 3.0), (2.9, 7.0), (1.9, 9.8), (2.9, 12.6), (2.7, 14.4), (1.3, 15.6), (1.1, 16.6), (1.6, 17.6), (0, 18.4)]
    fm = crate(12, 10, 6.0) + _lathe(pf, 40).scale((1.1, 0.9, 1))
    ca = union([M.cylinder(24, 2.5, 2.5, 32).rotate([0, 90, 0]).translate([0, y, z]) for y, z in ((-2.4, 2.1), (2.4, 2.1), (0, 6.2))]) + box([0, -2.4, 0], [24, 2.4, 3.0])
    ca = ca + union([box([x - 0.6, -5.2, 0], [x + 0.6, 5.2, 9.2]) ^ (union([M.cylinder(30, 2.9, 2.9, 32).rotate([0, 90, 0]).translate([-1, y, z]) for y, z in ((-2.4, 2.1), (2.4, 2.1), (0, 6.2))])) for x in (5.0, 19.0)])
    ca = (ca ^ box([-1, -9, 0], [30, 9, 20])).translate([-12, 0, 0])
    return [("CRATES", cr, 51.4, 7.0, 4, "Bronze", None), ("HAT-BOXES", hb, 14.0, 8.0, 10, "Plum", None), ("DRESS-FORM", fm, 88.0, 12.5, -10, "Bronze", (6.0, "Plum")), ("CARPETS", ca, 30.0, 30.0, 6, "Plum", None)]


def parasol():
    """A tea table under its parasol, all one piece."""
    f = _lathe([(0, 0), (4.2, 0), (4.2, 0.8), (2.4, 1.6), (1.9, 2.4), (3.2, 3.8), (3.2, 4.6), (1.9, 4.6), (1.9, 6.0), (0, 6.0)], 48)
    c = _lathe([(0, 6.0), (1.9, 6.0), (5.0, 8.8), (5.0, 9.3), (1.0, 11.4), (1.2, 12.0), (0.6, 12.6), (0, 12.6)], 96)

    def gores(v):
        v = np.asarray(v)
        r, th = np.hypot(v[:, 0], v[:, 1]), np.arctan2(v[:, 1], v[:, 0])
        k = 1 - 0.10 * (1 - np.abs(np.cos(4 * th))) * np.clip((r - 2.0) / 2.0, 0, 1)
        return np.c_[v[:, 0] * k, v[:, 1] * k, v[:, 2]]
    c = c.refine_to_length(0.8).warp_batch(gores)
    return f + union([M.cylinder(1.0, 0.8, 0.7, 16).translate([2.5 * math.cos(a), 2.5 * math.sin(a), 4.5]) for a in (0.4, 2.5, 4.6)]) + c


def hoist(w=17.0, d=13.0):
    """The hood of a goods hoist, its back on y = 0, its floor on z = 0: a gable on two solid scrolls, a wheel under the beam."""
    roof = poly([(-w / 2 - 1.2, 2.0), (-w / 2 - 1.2, 3.6), (0, 11.4), (w / 2 + 1.2, 3.6), (w / 2 + 1.2, 2.0), (0, 9.4)])
    T = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    m = ext(roof, 0, d).transform(T) + ext(poly([(-w / 2, 2.2), (0, 9.8), (w / 2, 2.2)]) , 0, d - 2.0).transform(T)
    m = m + ext((burst((0, 3.4), 5.6, 5, 24, 156, 1.6, 1.7, 1.4) + rect(-w / 2, 2.2, w / 2, 3.2)) ^ poly([(-w / 2, 2.2), (0, 9.8), (w / 2, 2.2)]), d - 2.01, d - 1.0).transform(T)
    pr = poly([(0, 2.4), (d - 2.6, 2.4), (d - 3.0, 0.6), (7.0, -1.0), (3.6, -4.0), (2.6, -9.0), (0, -10.0)])
    for x in (-w / 2 + 1.1, w / 2 - 1.1):
        m = m + ext(pr, x - 1.0, x + 1.0).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    wh = poly([(2.6, 2.4), (d - 2.4, 2.4), (d - 2.4, 0.4), (2.6, 0.4)]) + circle((d - 5.0, -0.4), 2.9, 36) - circle((d - 5.0, -0.4), 0.9, 20)
    return m + ext(wh, -1.1, 1.1).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))


def planter():
    """A lobed bronze bowl of purple blossom."""
    b = _lathe([(0, 0), (3.7, 0), (3.7, 0.9), (2.5, 1.7), (2.5, 2.3), (3.7, 4.0), (4.1, 5.0), (4.1, 6.0), (0, 6.0)], 96)

    def lobes(v):
        v = np.asarray(v)
        r, th, z = np.hypot(v[:, 0], v[:, 1]), np.arctan2(v[:, 1], v[:, 0]), v[:, 2]
        k = 1 - 0.13 * (1 - np.abs(np.cos(5 * th))) * np.clip((z - 1.8) / 1.2, 0, 1) * np.clip((5.2 - z) / 0.8, 0, 1)
        return np.c_[v[:, 0] * k, v[:, 1] * k, z]
    b = b.refine_to_length(0.7).warp_batch(lobes)
    f = M.sphere(3.4, 28).scale((1, 1, 0.8)).translate([0, 0, 6.2]) ^ box([-9, -9, 5.9], [9, 9, 20])
    k = [(0, 0, 8.6)] + [(2.2 * math.cos(a), 2.2 * math.sin(a), 7.9) for a in np.linspace(0, 2 * math.pi, 6)[:-1]] + [(3.0 * math.cos(a + .6), 3.0 * math.sin(a + .6), 6.6) for a in np.linspace(0, 2 * math.pi, 8)[:-1]]
    return main_((b ^ box([-9, -9, 0], [9, 9, 6.0])) + f + (union([M.sphere(1.25, 14).translate(list(q)) for q in k]) ^ box([-9, -9, 5.95], [9, 9, 20])))


def paving(g, house, c, R, D):
    """Joints: flags along the streets, a fan of them round the corner, setts in the yard."""
    x0, y0, x1, y1 = g.bounds()
    yard = g ^ rect(-60, D + 0.01, 400, 400)
    walk = g - yard
    cor = walk ^ rect(-60, -60, c[0], c[1])
    st = walk - cor
    out = []
    for x in np.arange(c[0] + 11, x1, 11.0):
        out.append(rect(x - 0.2, -60, x + 0.2, 2) ^ st)
    for y in np.arange(c[1] + 11, D, 11.0):
        out.append(rect(-60, y - 0.2, 2, y + 0.2) ^ st)
    out += [rect(c[0], -6.7, 400, -6.3) ^ st, rect(-6.7, c[1], -6.3, D) ^ st]
    out.append((circle(c, R + 6.7, 120) - circle(c, R + 6.3, 120)) ^ cor)
    for a in np.arange(184, 268, 7.5):
        a = math.radians(a)
        out.append(line([(c[0] + (R - 2) * math.cos(a), c[1] + (R - 2) * math.sin(a)), (c[0] + 80 * math.cos(a), c[1] + 80 * math.sin(a))], 0.4) ^ cor)
    for j, y in enumerate(np.arange(D + 3.6, y1, 3.6)):
        out.append(rect(x0, y - 0.2, x1, y + 0.2) ^ yard)
        out += [rect(x - 0.2, y - 3.6, x + 0.2, y) ^ yard for x in np.arange(x0 + (3.4 if j % 2 else 6.8), x1, 6.8)]
    return cs_union(out) ^ g.offset(-0.8, MIT, 4.0)


def png(cs_list, path, s=8, pad=2):
    from PIL import Image, ImageDraw
    b = np.array([c.bounds() for c, _ in cs_list if not c.is_empty()])
    x0, y0, x1, y1 = b[:, 0].min() - pad, b[:, 1].min() - pad, b[:, 2].max() + pad, b[:, 3].max() + pad
    im = Image.new("RGB", (int((x1 - x0) * s), int((y1 - y0) * s)), "white")
    d = ImageDraw.Draw(im)
    for c, col in cs_list:
        lay = Image.new("L", im.size, 0)
        dl = ImageDraw.Draw(lay)
        ps = sorted(c.to_polygons(), key=lambda p: -abs(sum(p[i][0] * p[i - 1][1] - p[i - 1][0] * p[i][1] for i in range(len(p)))))
        for p in ps:
            ar = sum(p[i - 1][0] * p[i][1] - p[i][0] * p[i - 1][1] for i in range(len(p)))
            dl.polygon([((x - x0) * s, (y1 - y) * s) for x, y in p], fill=255 if ar > 0 else 0)
        im.paste(col, mask=lay)
    im.save(path)
