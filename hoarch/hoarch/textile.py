"""The Ellery Mills' own ornament (building 115): everything on it comes out of a cotton and wool mill. Nothing here is shared
with another building.

- walls: ``rubble`` (random granite rubble between dressed corner stones), ``lap_twill`` (clapboards whose butt joints step a
  little further along on every course, so slanting lines run over the wall as they do in twill cloth, or turn back in a point).
- motifs: ``shuttle``, ``bobbin``, ``boll`` (an open cotton boll), ``hank`` (a twisted skein), ``horns`` (a ram's), ``yarn`` (a ball).
- ``draft``: coverlet patterns in little squares, as a weaver draws them: pine trees, roses and tables, cats' tracks, steps.
- windows ``win_shuttle``, ``win_boll``, ``win_hank``, ``win_horns``, ``win_warp``, ``win_stair``, ``win_yarn``, ``win_reed``; doors
  ``door_load``, ``door_office``, ``door_back``.
- ``text``: the fat slab letters of 1836.
- the water: ``stream``, ``fall``; the works: ``wheel``, ``gate``; the tower: ``dial``, ``bell``, ``cop``, ``ram_vane``.

Millimetres at 1:87.1, for a 0.4 mm nozzle at 0.2 mm layers. Local frames are (u, v, w): w = 0 is the wall's face.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, rect, slab, union
from . import desertdeco as _DD
from .desertdeco import CLR, PL, _spline, line, main_, open_
from .ornament import ext

MIT, RND = JoinType.Miter, JoinType.Round
TOP = rect(-90, 0, 90, 160)


def mirror(cs):
    return cs + cs.mirror((1.0, 0.0))


def _fit(L, p):
    n = max(1, int(round(L / p)))
    return n, L / n


def _rot(cs, a, c=(0.0, 0.0)):
    return cs.translate((-c[0], -c[1])).rotate(a).translate(c)


def _oval(a, b, c=(0.0, 0.0), n=36):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return poly(np.c_[c[0] + a * np.cos(t), c[1] + b * np.sin(t)])


def band(P, hw, n=8):
    """A band along a smooth line; ``hw`` its half width, one number or several spread along it."""
    Q = _spline(P, n)
    g = np.gradient(Q, axis=0)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    m = np.c_[-g[:, 1], g[:, 0]]
    w = np.interp(np.linspace(0, 1, len(Q)), np.linspace(0, 1, len(hw)), hw) if np.ndim(hw) else np.full(len(Q), hw)
    out = [circle(tuple(Q[0]), w[0], 14), circle(tuple(Q[-1]), w[-1], 14)]
    for i in range(len(Q) - 1):
        a, b = Q[i], Q[i + 1]
        out.append(CS.hull_points([tuple(a + m[i] * w[i]), tuple(a - m[i] * w[i]), tuple(b + m[i + 1] * w[i + 1]), tuple(b - m[i + 1] * w[i + 1])]))
        out.append(circle(tuple(a), w[i], 12))
    return cs_union(out)


# ------------------------------------------------------------------ stones: random, each cut to its neighbours
def _clip(P, n, d):
    """The convex polygon ``P`` where x . n <= d."""
    s = P @ n - d
    out = []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if s[i] <= 0:
            out.append(P[i])
        if (s[i] < 0) != (s[j] < 0) and s[i] != s[j]:
            out.append(P[i] + (P[j] - P[i]) * s[i] / (s[i] - s[j]))
    return np.array(out) if len(out) > 2 else None


def cells(b, px, py, seed=0, jit=0.42):
    """Stones fitted to one another over the box ``b``: about ``px`` long and ``py`` high."""
    rng = np.random.default_rng(seed)
    nx, ny = int((b[2] - b[0]) / px) + 5, int((b[3] - b[1]) / py) + 5
    G = np.array([[(i - 2 + 0.5 * (j % 2) + rng.uniform(-jit, jit), j - 2 + rng.uniform(-jit, jit)) for i in range(nx)] for j in range(ny)])
    out = []
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            c = G[j, i]
            P = np.array([c + d for d in ((-2, -2), (2, -2), (2, 2), (-2, 2))], float)
            for jj in range(max(0, j - 2), min(ny, j + 3)):
                for ii in range(max(0, i - 2), min(nx, i + 3)):
                    if (ii, jj) != (i, j) and P is not None:
                        q = G[jj, ii]
                        n = q - c
                        P = _clip(P, n, (q @ q - c @ c) / 2)
            if P is not None and len(P) > 2:
                out.append(P * [px, py] + [b[0], b[1]])
    return out, rng


def stones(region, px=5.6, py=3.6, seed=0, g=0.2, r=0.5, low=0.35, jit=0.42):
    """(the joints, the stones that lie a little back) over ``region``."""
    P, rng = cells(region.bounds(), px, py, seed, jit)
    S = [poly(q).offset(-g - r, MIT, 4.0).offset(r, RND, 2.0, 12) for q in P]
    k = rng.random(len(S)) < low
    keep = [s for s in S if s.area() > 1.0]
    return region - cs_union(keep), cs_union([s for s, z in zip(S, k) if z and s.area() > 1.0]) ^ region


def quoins(L, z0, z1, flip, h=5.6, a=8.0, b=5.0):
    """Dressed corner stones at both ends of a face: (their blocks, their joints)."""
    n, q = _fit(z1 - z0, h)
    R, J = [], []
    for k in range(n):
        w0, w1 = (a, b) if (k + flip) % 2 else (b, a)
        v0, v1 = z0 + q * k, z0 + q * (k + 1)
        for u0, u1 in ((-0.1, w0), (L - w1, L + 0.1)):
            R.append(rect(u0, v0, u1, v1))
            J.append(rect(u0, v0, u1, v1) - rect(u0 + (0.24 if u0 > 1 else -1), v0 + 0.24, u1 - (0.24 if u1 < L - 1 else -1), v1 - 0.24))
    return cs_union(R), cs_union(J)


def rubble(m, faces, z0, z1, seed=0, px=5.6, py=3.6, bare=(), corner=True, d=0.35):
    """Random rubble cut into the outside of ``m``. ``faces``: [Facade]; ``bare``: {index: cross-section left smooth}."""
    cut = []
    for i, f in enumerate(faces):
        g = rect(-0.1, z0, f.L + 0.1, z1)
        Q, J = quoins(f.L, z0, z1, i % 2) if corner else (CS(), CS())
        reg = g - Q
        j, lo = stones(reg, px, py, seed + 17 * i)
        if i in dict(bare):
            j, lo, J = j - dict(bare)[i], lo - dict(bare)[i], J - dict(bare)[i]
        cut += [ext(j + J, -d, 1.0).transform(f.A), ext(lo, -0.17, 1.0).transform(f.A)]
    return m - union(cut)


def lap_twill(plan, inner, z0, z1, pitch=1.6, lane=12.0, step=2.0, point=0, d=0.32):
    """Clapboards laid in twill. ``point``: courses to a turn of the slant (0: it never turns)."""
    out, n = [], int(math.ceil((z1 - z0) / pitch - 1e-6))
    P = plan.to_polygons()
    off = [plan.offset(-d * t, MIT, 4.0) if t else plan for t in (0.0, 0.4, 0.7, 1.0)]
    for k in range(n):
        kk = k % (2 * point) if point else k
        s = (min(kk, 2 * point - kk) if point else kk) * step
        nt = []
        for q in P:
            for i in range(len(q)):
                a, b = np.array(q[i], float), np.array(q[(i + 1) % len(q)], float)
                L = np.linalg.norm(b - a)
                if L < 8.0:
                    continue
                u = (b - a) / L
                nr = np.array([u[1], -u[0]])
                w = lane if not point else lane * 1.0
                x = s % w
                while x < L - 1.5:
                    if x > 1.5:
                        c = a + u * x
                        nt.append(poly([c - u * 0.21 - nr * 0.45, c + u * 0.21 - nr * 0.45, c + u * 0.21 + nr, c - u * 0.21 + nr]))
                    x += w
        J = cs_union(nt) if nt else CS()
        for t in range(4):
            a, b = z0 + k * pitch + pitch / 4 * t, min(z0 + k * pitch + pitch / 4 * (t + 1), z1)
            if b > a + 1e-6:
                out.append(slab(off[t] - J - inner, a - (0.01 if k or t else 0.0), b))
    return union(out)


# ------------------------------------------------------------------ what a mill is full of
def shuttle(L, h, c=(0.0, 0.0)):
    """(body, eye, bobbin in the eye): a weaver's shuttle, both its ends drawn to a point."""
    t = np.linspace(-1, 1, 25)
    y = h / 2 * (1 - np.abs(t) ** 2.6) ** 0.9
    y = np.maximum(y, 0.28 * (1 - np.abs(t) ** 14))
    body = poly(np.vstack([np.c_[t * L / 2, y][::-1], np.c_[t * L / 2, -y][1:-1]]) + c)
    eye = _oval(L * 0.24, h * 0.27, c)
    pin = _oval(L * 0.15, h * 0.13, c)
    return body, eye, pin


def bobbin(h, w, c=(0.0, 0.0), n=3):
    """(outline, the winds' grooves): a full bobbin standing up, ``h`` high."""
    f = h * 0.16
    b = cs_union([rect(-w / 2, 0, w / 2, f), rect(-w / 2, h - f, w / 2, h), CS.hull_points([(-w * 0.33, f), (w * 0.33, f), (w * 0.42, h / 2), (w * 0.33, h - f), (-w * 0.33, h - f), (-w * 0.42, h / 2)])])
    q = (h - 2 * f) / (n + 1)
    g = cs_union([line([(-w / 2, f + q * (k + 1) - 0.2), (w / 2, f + q * (k + 1) + 0.2)], 0.3) for k in range(n)]) if n else CS()
    return b.translate(c), g.translate(c)


def boll(r, c=(0.0, 0.0)):
    """(lobes, leaves): an open cotton boll on its husk."""
    lobes = cs_union([circle((r * 0.52 * math.cos(a), r * 0.52 * math.sin(a)), r * 0.52, 20) for a in np.radians([18, 90, 162, 245, 295])] + [circle((0, 0), r * 0.5, 16)])
    lv = []
    for a, k in ((-150, 1.5), (-90, 1.25), (-30, 1.5), (188, 1.35), (-8, 1.35)):
        q = CS.hull_points([(0, r * 0.45), (0, -r * 0.45), (r * k, 0)])
        lv.append(_rot(q, a))
    return lobes.translate(c), cs_union(lv).offset(0.12, RND, 2.0, 12).translate(c)


def leaf(L, w, bend=0.0, ang=0.0, c=(0.0, 0.0)):
    t = np.linspace(0, 1, 14)
    y = w / 2 * np.sin(math.pi * t ** 0.75) ** 0.9 + 0.12 * (1 - t)
    m = np.c_[t * L, bend * L * t ** 2]
    return _rot(poly(np.vstack([m + np.c_[0 * t, -y], (m + np.c_[0 * t, y])[::-1]])), ang).translate(c)


def hank(P, hw=1.3, p=1.55, lay=38.0):
    """(band, strands): a twisted skein along a line."""
    Q = _spline(P, 12)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    n, q = _fit(s[-1], p)
    st = []
    for k in range(n):
        x = q * (k + 0.5)
        c = np.array([np.interp(x, s, Q[:, 0]), np.interp(x, s, Q[:, 1])])
        e = np.array([np.interp(min(x + 0.2, s[-1]), s, Q[:, 0]), np.interp(min(x + 0.2, s[-1]), s, Q[:, 1])]) - np.array([np.interp(max(x - 0.2, 0), s, Q[:, 0]), np.interp(max(x - 0.2, 0), s, Q[:, 1])])
        a = math.degrees(math.atan2(e[1], e[0]))
        st.append(_rot(_oval(hw * 1.28, 0.52), a + lay).translate(tuple(c)))
    return band(P, hw), cs_union(st)


def horn(c, r, turns=1.35, a0=100.0, w=(0.95, 0.5), s=1):
    """A ram's horn: from ``a0`` round and in to its tip."""
    t = np.linspace(0, 1, 16)
    a = np.radians(a0 - 360 * turns * t)
    q = r * (1 - 0.74 * t)
    return band(np.c_[c[0] + s * q * np.cos(a), c[1] + q * np.sin(a)], w, 4)


def yarn(r, c=(0.0, 0.0), t=0.72):
    """The winds of a ball of yarn: three bundles of curves, each wound over the last."""
    big = lambda k, a, R: _rot(circle((0, k - R), R, 96), a)      # the ball below one wind
    arc = lambda k, a, R=1.35: _rot(circle((0, k - R * r), R * r + t / 2, 96) - circle((0, k - R * r), R * r - t / 2, 96), a)
    one = big(0.30 * r, 28, 1.35 * r)
    two = big(0.02 * r, 128, 1.6 * r)
    A = cs_union([arc(0.30 * r, 28), arc(0.30 * r - 2.6, 28), arc(0.30 * r - 5.2, 28)]) ^ one
    B = cs_union([arc(0.02 * r, 128, 1.6), arc(0.02 * r + 2.6, 128, 1.6)]) - one
    C = cs_union([arc(0.02 * r, 128, 1.6)] + [arc(k, 252, 1.8) for k in (0.52 * r, 0.52 * r - 2.6)]) - one - two
    return ((A + B + C) ^ circle((0, 0), r, 48)).translate(c)


# ------------------------------------------------------------------ coverlet patterns in little squares
def _bits(rows, c):
    """A drawing in squares: ``rows`` from the top down, # a square."""
    out = []
    for j, r in enumerate(rows[::-1]):
        i = 0
        while i < len(r):
            if r[i] == "#":
                k = i
                while k < len(r) and r[k] == "#":
                    k += 1
                out.append(rect(i * c - 0.02, j * c - 0.02, k * c + 0.02, (j + 1) * c + 0.02))
                i = k
            else:
                i += 1
    return cs_union(out)


PINES = ["......#......",
         ".....###.....",
         "....#####....",
         "#..##.#.##..#",
         "##...###...##",
         "###.#####.###",
         "#..###.###..#",
         "......#......"]
ROSES = ["#....###....#",
         "##..##.##..##",
         ".####.#.####.",
         "..##.###.##..",
         "..##.###.##..",
         ".####.#.####.",
         "##..##.##..##",
         "#....###....#"]
TRACKS = ["##.##...",
          "##.##..#",
          "...#..##",
          ".##...##",
          ".##..#.."]
STEPS = ["##........",
         ".##......#",
         "..##....##",
         "...##..##.",
         "....####.."]


def draft(rows, L, c, m=0.0):
    """A pattern run along ``L``, whole repeats, centred."""
    n = max(1, int((L - 2 * m + 0.01) // (len(rows[0]) * c)))
    w = n * len(rows[0]) * c
    return _bits([r * n for r in rows], c).translate(((L - w) / 2, 0)), (L - w) / 2


# ------------------------------------------------------------------ letters: fat slabs
def glyph(ch, S=0.27, t=0.155):
    """(shape one high, width)."""
    W = {"E": .78, "L": .74, "R": .86, "Y": .86, "M": 1.06, "I": .50, "S": .70, "O": .80, "F": .74, "C": .76, "1": .52, "8": .72, "3": .70, "6": .72, "T": .80, "N": .94, "W": 1.16, "&": .96}[ch]
    s0 = 0.10
    stem = lambda x, y0=0.0, y1=1.0: rect(x, y0, x + S, y1)
    slabs = lambda x, y: rect(x - s0, y, x + S + s0, y + t)
    ring = lambda a, b, y0, y1: _oval((b - a) / 2, (y1 - y0) / 2, ((a + b) / 2, (y0 + y1) / 2), 40).offset(0.0) - _oval((b - a) / 2 - S * 0.92, (y1 - y0) / 2 - t, ((a + b) / 2, (y0 + y1) / 2), 32)
    x = s0
    if ch in "EFL":
        q = stem(x) + slabs(x, 0) + slabs(x, 1 - t)
        if ch in "EF":
            q = q + rect(x, 1 - t, W, 1) + rect(W - t, 1 - 0.30, W, 1) + rect(x, 0.5 - t / 2, W * 0.76, 0.5 + t / 2)
        if ch in "EL":
            q = q + rect(x, 0, W, t) + rect(W - t, 0, W, 0.32 if ch == "E" else 0.38)
    elif ch == "I":
        x = (W - S) / 2
        q = stem(x) + slabs(x, 0) + slabs(x, 1 - t)
    elif ch == "1":
        x = (W - S) / 2 + 0.03
        q = stem(x) + slabs(x, 0) + poly([(x, 1), (x - 0.18, 0.80), (x - 0.18, 0.66), (x, 0.74)])
    elif ch == "R":
        bw = _oval(0.27, 0.285, (W - 0.40, 0.715), 36) + rect(x, 0.43, W - 0.40, 1)
        q = stem(x) + slabs(x, 0) + slabs(x, 1 - t) + bw - (_oval(0.115, 0.135, (W - 0.38, 0.715), 28) + rect(x + S, 0.58, W - 0.38, 0.85))
        q = q + poly([(W - 0.50, 0.46), (W - 0.24, 0.46), (W - 0.02, t), (W + 0.02, t), (W + 0.02, 0), (W - 0.26, 0)])
    elif ch == "Y":
        q = stem((W - S) / 2, 0, 0.46) + slabs((W - S) / 2, 0) + poly([(0.05, 1), (0.05 + S * 1.05, 1), (W / 2 + 0.12, 0.42), (W / 2 - S / 2, 0.42)]) + poly([(W - 0.05, 1), (W - 0.05 - S * 0.72, 1), (W / 2 - 0.06, 0.42), (W / 2 + S / 2, 0.42)])
        q = q + rect(-0.04, 1 - t, 0.44, 1) + rect(W - 0.36, 1 - t, W + 0.04, 1)
    elif ch == "M":
        x1 = W - s0 - S
        q = rect(x, 0, x + S * 0.62, 1) + stem(x1) + rect(0, 0, x + S * 0.62 + s0, t) + slabs(x1, 0) + rect(0, 1 - t, x + S * 0.6, 1) + rect(x1, 1 - t, W, 1)
        q = q + poly([(x, 1), (x + S * 1.05, 1), (W / 2 + 0.06, 0.18), (W / 2 - 0.08, 0.18)]) + poly([(x1 + S, 1), (x1, 1), (W / 2 - 0.06, 0.18), (W / 2 + 0.06, 0.18)])
    elif ch == "O":
        q = ring(0, W, 0, 1)
    elif ch == "C":
        q = ring(0, W + 0.02, 0, 1) - rect(W * 0.62, 0.36, W + 1, 0.66) + rect(W - 0.10 - t * 0.6, 0.64, W, 0.94) + rect(W - 0.10 - t * 0.6, 0.06, W, 0.36)
        q = q - rect(W * 0.62, 0.37, W + 1, 0.63)
    elif ch == "T":
        x = (W - S) / 2
        q = stem(x) + slabs(x, 0) + rect(0, 1 - t, W, 1) + mirror(rect(W / 2 - t, 0.66, W / 2, 1)).translate((W / 2, 0))
    elif ch == "N":
        q = rect(0.12, 0, 0.12 + S * 0.6, 1) + rect(W - 0.12 - S * 0.6, 0, W - 0.12, 1) + rect(0, 0, 0.40, t) + rect(0, 1 - t, 0.3, 1) + rect(W - 0.40, 1 - t, W, 1) + poly([(0.12, 1), (0.12 + S * 1.15, 1), (W - 0.12, 0), (W - 0.12 - S * 1.15, 0)])
    elif ch == "W":
        q = cs_union([poly([(a, 1), (a + S * k, 1), (b + 0.05, 0), (b - 0.09, 0)]) for a, k, b in ((0.06, 1.0, 0.36), (0.50, 1.0, 0.80))] + [poly([(a - S * 0.55, 1), (a, 1), (b + 0.09, 0), (b - 0.05, 0)]) for a, b in ((0.68, 0.36), (1.10, 0.80))]) + rect(-0.02, 1 - t, 0.42, 1) + rect(W - 0.32, 1 - t, W + 0.02, 1)
    elif ch in "S":
        a = np.array([(W - 0.12, 0.74), (W * 0.62, 0.92), (W * 0.30, 0.89), (0.15, 0.74), (W * 0.32, 0.57), (W * 0.66, 0.43), (W - 0.15, 0.27), (W * 0.68, 0.10), (W * 0.36, 0.08), (0.12, 0.27)])
        q = band(a, (0.07, 0.08, 0.10, 0.125, 0.14, 0.14, 0.125, 0.10, 0.08, 0.07), 6) + rect(W - 0.17, 0.64, W - 0.02, 0.98) + rect(0.02, 0.02, 0.17, 0.36)
    elif ch == "8":
        q = ring(0.05, W - 0.05, 0.46, 1.0) + ring(0, W, 0, 0.58)
    elif ch == "3":
        q = (ring(0.03, W - 0.05, 0.46, 1.0) + ring(0, W, 0, 0.58)) - rect(-1, 0.22, W * 0.44, 0.80) + rect(W * 0.32, 0.44, W * 0.62, 0.60)
    elif ch == "6":
        q = ring(0, W, 0, 0.62) + band([(W - 0.12, 0.88), (W * 0.52, 0.92), (W * 0.22, 0.72), (0.13, 0.40)], (0.08, 0.09, 0.13, 0.14), 6)
    return q, W


def text(s, h, gap=0.85, space=0.5, wide=1.0):
    """(cross-section on a base line at 0, its width)."""
    x, out = 0.0, []
    for ch in s:
        if ch == " ":
            x += space * h
            continue
        q, w = glyph(ch)
        out.append(q.scale((h * wide, h)).translate((x, 0)))
        x += w * h * wide + gap
    return cs_union(out), x - gap


def plain(s, h=4.0, t=0.8, gap=0.8):
    """Small signs: plain block letters with no stroke or hole under ``t``. (cross-section, width)"""
    x, out = 0.0, []
    for ch in s:
        w = {"O": 2.6, "F": 2.0, "I": t, "C": 2.3, "E": 2.0}[ch]
        r = rect(0, 0, w, h)
        rr = r.offset(-0.7, MIT, 4.0).offset(0.7, RND, 2.0, 20) if w > 1.5 else r
        q = {"O": lambda: rr - rect(t, t, w - t, h - t), "I": lambda: r, "C": lambda: rr - rect(t, t, w - t, h - t) - rect(w - t - 0.1, 1.3, w + 1, h - 1.3),
             "E": lambda: rect(0, 0, t, h) + rect(0, 0, w, t) + rect(0, h - t, w, h) + rect(0, h / 2 - t / 2, w, h / 2 + t / 2),
             "F": lambda: rect(0, 0, t, h) + rect(0, h - t, w, h) + rect(0, h / 2 - t / 2, w, h / 2 + t / 2)}[ch]()
        out.append(q.translate((x, 0)))
        x += w + gap
    return cs_union(out), x - gap


# ------------------------------------------------------------------ windows
def _inside(op):
    return op.offset(-0.5, MIT, 4.0)


def _insert(op, bars, frame, seat, **kw):
    """One part (``desertdeco._insert``); what reaches back into the opening keeps inside the plug."""
    plug, fr = op.offset(-CLR, MIT, 4.0), []
    for c, a, b in frame:
        if a < 0:
            fr.append((c ^ plug, a, min(b, 0.01)))
            a = 0.0
        if b > a:
            fr.append((c, a, b))
    return _DD._insert(op, bars, fr, seat, **kw)


def head(w, h, rise=0.0, kind="seg", n=19):
    """An opening ``w`` by ``h``: a segment, a full arch, an ogee."""
    x = np.linspace(-w / 2, w / 2, n)
    s = 1 - (2 * x / w) ** 2
    if kind == "seg":
        y = h - rise + rise * s
    elif kind == "arch":
        y = h - w / 2 + w / 2 * np.sqrt(np.maximum(s, 0))
    else:                                                       # an ogee: round shoulders, a point in the middle
        t = 1 - np.abs(2 * x / w)
        y = h - rise + rise * (0.62 * np.sqrt(np.maximum(1 - (1 - np.minimum(t / 0.72, 1)) ** 2, 0)) + 0.38 * np.maximum((t - 0.55) / 0.45, 0) ** 1.7)
    return poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], np.c_[x, y][::-1]]))


def sash(w, h, cols, rows, bar=0.68, rail=1.0, top=None):
    """Two sashes full of small lights: ``rows`` counts both."""
    top = top or h
    b = [rect(-w / 2 + w * k / cols - bar / 2, 0, -w / 2 + w * k / cols + bar / 2, h + 9) for k in range(1, cols)]
    b += [rect(-w, top * k / rows - (rail if 2 * k == rows else bar) / 2, w, top * k / rows + (rail if 2 * k == rows else bar) / 2) for k in range(1, rows + (top < h))]
    return cs_union(b)


def win_shuttle(w=9.6, h=17.4):
    """West mill, the granite storey: a shuttle for a lintel, its bobbin in the eye; the sill rests on two bobbins."""
    op = head(w, h, 1.4)
    ins = _inside(op)
    base = op.offset(1.15, MIT, 4.0) ^ TOP
    y = h + 1.75
    b, e, p = shuttle(w + 5.2, 3.7, (0, y))
    fill = rect(-w / 2 - 1.15, h - 1.4, w / 2 + 1.15, y)
    s = rect(-w / 2 - 1.8, -1.4, w / 2 + 1.8, 0.3)
    bb, gg = zip(*[bobbin(2.8, 2.6, (k * (w / 2 - 0.4), -4.0), 1) for k in (-1, 1)])
    bb, gg = cs_union(bb), cs_union(gg)
    seat = cs_union([base, fill, b, s, bb, op])
    return _insert(op, sash(w, h, 3, 4), [(base - ins, 0, 0.9), (fill - ins, 0, 0.9), (b - ins, 0, 1.4), (b - e, 1.39, 2.0), (p, 1.39, 2.0), (s - ins, 0, 2.0), (bb, 0, 1.0), (bb - gg, 0.99, 1.4)], seat)


def win_boll(w=9.4, h=16.6):
    """West mill, the painted storey: a cotton boll over the head, its leaves swept down to both ends; a thread looped under the sill."""
    op = rect(-w / 2, 0, w / 2, h)
    ins = _inside(op)
    base = op.offset(1.25, MIT, 4.0) ^ TOP
    y = h + 1.1
    cap = poly([(-w / 2 - 1.9, y), (w / 2 + 1.9, y), (w / 2 + 1.9, y + 0.8), (w * 0.2, y + 1.5), (0, y + 3.4), (-w * 0.2, y + 1.5), (-w / 2 - 1.9, y + 0.8)])
    lob, hus = boll(1.75, (0, y + 2.5))
    lv = mirror(band([(1.2, y + 1.7), (w * 0.26, y + 2.2), (w * 0.42, y + 1.9), (w / 2 + 1.3, y + 1.0)], (0.5, 0.95, 0.8, 0.35)))
    vein = mirror(band([(1.5, y + 1.8), (w * 0.28, y + 2.2), (w * 0.44, y + 1.8)], 0.17))
    s = rect(-w / 2 - 1.7, -1.3, w / 2 + 1.7, 0.3)
    sw = cs_union([band([(-w / 2 - 0.6 + q, -1.2), (-w / 4 - 0.3 + q, -2.7), (q, -1.2)], 0.42) for q in (0.0, w / 2 + 0.6)]) + cs_union([circle((q, -1.6), 0.7, 16) for q in (-w / 2 - 0.6, 0, w / 2 + 0.6)])
    back = rect(-w / 2 - 1.25, -2.0, w / 2 + 1.25, 0)
    seat = cs_union([base, cap, lob, hus, lv, s, sw, back, op])
    return _insert(op, sash(w, h, 3, 4), [(base - ins, 0, 0.8), (cap - ins, 0, 1.0), (lv, 0.99, 1.8), (hus, 0.99, 1.6), (lob, 0.99, 2.4), (s - ins, 0, 1.9), (back, 0, 0.6), (sw, 0, 1.2)], seat - CS() if vein.is_empty() else seat)


def win_hank(w=8.8, h=17.6):
    """East mill, the granite storey: a round head under a twisted skein whose ends hang down both sides and are tied."""
    op = head(w, h, kind="arch")
    ins = _inside(op)
    base = op.offset(1.0, MIT, 4.0) ^ TOP
    R, zc = w / 2 + 1.5, h - w / 2
    P = [(-R, zc - 4.6), (-R, zc - 1.6)] + [(R * math.cos(a), zc + R * math.sin(a)) for a in np.linspace(math.pi - 0.15, 0.15, 9)] + [(R, zc - 1.6), (R, zc - 4.6)]
    bd, st = hank(P, 1.25)
    tie = mirror(rect(R - 1.5, zc - 5.2, R + 1.5, zc - 4.2))
    tas = mirror(poly([(R - 0.9, zc - 4.4), (R + 0.9, zc - 4.4), (R + 1.45, zc - 8.4), (R - 1.2, zc - 8.4)]))
    cut = mirror(cs_union([rect(R - 0.52 + k * 0.95 - 0.17, zc - 8.5, R - 0.52 + k * 0.95 + 0.17, zc - 5.5) for k in (0, 1)]))
    s = rect(-w / 2 - 2.1, -1.5, w / 2 + 2.1, 0.3)
    s2 = rect(-w / 2 - 1.2, -2.7, w / 2 + 1.2, -1.4)
    seat = cs_union([base, bd, tie, tas, s, s2, op, rect(-w / 2 - 1, 0, w / 2 + 1, zc)])
    bars = sash(w, zc, 3, 4, top=zc) + rect(-w, zc - 0.4, w, zc + 0.4) + cs_union([line([(1.2 * math.cos(a), zc + 1.2 * math.sin(a)), (9 * math.cos(a), zc + 9 * math.sin(a))], 0.7) for a in np.radians([45, 90, 135])]) + (circle((0, zc), 1.4, 24) ^ rect(-9, zc, 9, 99))
    bars = (bars - rect(-9, zc + 0.4, 9, 99)) + ((bars ^ rect(-9, zc - 0.4, 9, 99)) - cs_union([rect(-w / 2 + w * k / 3 - 0.34, zc + 0.4, -w / 2 + w * k / 3 + 0.34, 99) for k in (1, 2)])) + cs_union([line([(1.2 * math.cos(a), zc + 1.2 * math.sin(a)), (9 * math.cos(a), zc + 9 * math.sin(a))], 0.7) for a in np.radians([45, 90, 135])])
    return _insert(op, bars, [(base - ins, 0, 0.8), (bd - ins, 0, 1.2), (st - ins, 1.19, 1.8), (tie, 0, 1.8), (tas, 0, 1.0), (tas - cut, 0.99, 1.4), (s - ins, 0, 1.9), (s2, 0, 1.1)], seat)


def win_horns(w=9.4, h=16.8):
    """East mill, the painted storey: a ram's horns curled over the head, his poll between them."""
    op = head(w, h, 1.0)
    ins = _inside(op)
    base = op.offset(1.25, MIT, 4.0) ^ TOP
    y = h + 0.9
    sh = rect(-w / 2 - 1.7, y - 0.3, w / 2 + 1.7, y + 0.9)
    c, r = (w * 0.30, y + 2.3), 2.0
    hs = [horn(c, r, 1.25, 150, (0.85, 0.42)), horn(c, r, 1.25, 150, (0.85, 0.42), 1).mirror((1.0, 0.0))]
    H = cs_union(hs)
    poll = poly([(-1.15, y + 0.6), (1.15, y + 0.6), (1.75, y + 3.2), (0.9, y + 4.6), (-0.9, y + 4.6), (-1.75, y + 3.2)]).offset(-0.3, MIT, 4.0).offset(0.3, RND, 2.0, 16)
    curl = cs_union([circle((q, y + 4.0 - 0.5 * abs(q)), 0.62, 14) for q in (-0.95, 0, 0.95)])
    back = cs_union([circle((s_ * c[0], c[1]), r + 0.3, 30) for s_ in (-1, 1)]) + rect(-c[0], y, c[0], y + 2.6)
    s = rect(-w / 2 - 1.7, -1.3, w / 2 + 1.7, 0.3)
    key = cs_union([poly([(q - 0.95, -1.2), (q + 0.95, -1.2), (q + 0.35, -3.2), (q - 0.35, -3.2)]) for q in np.linspace(-w / 2 + 0.2, w / 2 - 0.2, 4)])
    seat = cs_union([base, sh, back, H, poll, s, key, op])
    return _insert(op, sash(w, h, 3, 4), [(base - ins, 0, 0.8), (sh - ins, 0, 1.4), (back - ins, 0, 0.8), (H - ins, 0.79, 1.8), (poll - ins, 0.79, 1.8), (curl, 1.79, 2.2), (s - ins, 0, 1.9), (key, 0, 1.2)], seat)


def win_warp(w=8.6, h=14.8):
    """The river mill: an arched light, its warp threads spread from a spool in the middle rail; heddle ears on the casing."""
    op = head(w, h, kind="arch")
    ins = _inside(op)
    zc = h - w / 2
    base = op.offset(1.2, RND, 2.0, 40) ^ TOP
    ear = mirror(cs_union([circle((w / 2 + 0.95, zc * q), 0.95, 18) for q in (0.36, 0.64, 0.92)]))
    eye = mirror(cs_union([circle((w / 2 + 0.95, zc * q), 0.4, 12) for q in (0.36, 0.64, 0.92)]))
    kb, kg = bobbin(3.6, 3.0, (0, h - 0.2), 2)
    s = rect(-w / 2 - 1.6, -1.4, w / 2 + 1.6, 0.3)
    bars = rect(-w, zc - 0.45, w, zc + 0.45) + (_oval(1.1, 1.0, (0, zc)) ^ rect(-9, zc, 9, 99))
    bars = bars + cs_union([line([(0.6 * math.cos(a), zc + 0.6 * math.sin(a)), (9 * math.cos(a), zc + 9 * math.sin(a))], 0.7) for a in np.radians([45, 90, 135])])
    bars = bars + cs_union([rect(-0.36, 0, 0.36, zc)] + [rect(-w, zc * k / 3 - q, w, zc * k / 3 + q) for k, q in ((1, 0.34), (2, 0.34))])
    seat = cs_union([base, ear, kb, s, op])
    return _insert(op, bars, [(base - ins, 0, 1.0), (ear - ins, 0, 1.0), (ear - eye - ins, 0.99, 1.5), (kb - ins, 0, 1.4), (kb - kg - ins, 1.39, 2.0), (s - ins, 0, 2.0)], seat)


def win_stair(w=8.8, h=20.0):
    """The tower: an ogee light between two tall bobbins, a coverlet star in its head."""
    op = head(w, h, 4.4, "ogee", 41)
    ins = _inside(op)
    base = op.offset(1.0, RND, 2.0, 32) ^ TOP
    x = w / 2 + 1.75
    prof = [(0, 0.95), (0.05, 0.95), (0.07, 0.6), (0.14, 0.85), (0.30, 0.55), (0.45, 0.9), (0.55, 0.9), (0.70, 0.55), (0.86, 0.85), (0.93, 0.6), (0.95, 0.95), (1, 0.95)]
    H = h - 3.2
    post = mirror(poly([(x + b, a * H) for a, b in prof] + [(x - b, a * H) for a, b in prof[::-1]]))
    ring = mirror(cs_union([rect(x - 1, H * q - 0.15, x + 1, H * q + 0.15) for q in (0.46, 0.5, 0.54)]))
    y = H
    hood = (op.offset(2.7, RND, 2.0, 40) - op.offset(0.6, RND, 2.0, 40)) ^ rect(-60, y - 0.6, 60, 99)
    fin = boll(1.5, (0, h + 3.6))
    s = rect(-w / 2 - 2.9, -1.4, w / 2 + 2.9, 0.2)
    zc = h - 5.4
    st = cs_union([_rot(rect(-1.05, -1.05, 1.05, 1.05), a, (0, 0)) for a in (0, 45)]).translate((0, zc + 2.2))
    bars = cs_union([rect(-w / 2 + w * k / 3 - 0.34, 0, -w / 2 + w * k / 3 + 0.34, zc) for k in (1, 2)] + [rect(-w, zc * k / 4 - (0.5 if k == 2 else 0.34), w, zc * k / 4 + (0.5 if k == 2 else 0.34)) for k in (1, 2, 3, 4)])
    bars = bars + st + cs_union([line([(0, zc + 2.2), (9 * math.cos(a), zc + 2.2 + 9 * math.sin(a))], 0.7) for a in np.radians([25, 90, 155])])
    seat = cs_union([base, post, hood, fin[0], fin[1], s, op, rect(-x, 0, x, H)])
    return _insert(op, bars, [(base - ins, 0, 0.8), (post - ins, 0, 1.2), (post - ring - ins, 1.19, 1.8), (hood - ins, 0, 1.5), (fin[1], 0, 1.7), (fin[0], 0, 2.4), (s - ins, 0, 2.0)], seat)


def win_reed(w=8.8, h=16.4, kind=0):
    """The yard ends: a loom's reed for a lintel, its wires close together; a plain sill."""
    op = rect(-w / 2, 0, w / 2, h)
    ins = _inside(op)
    base = op.offset(1.1, MIT, 4.0) ^ TOP
    lin = rect(-w / 2 - 1.6, h + 0.2, w / 2 + 1.6, h + 3.8)
    n, q = _fit(w + 1.6, 1.3)
    wires = cs_union([line([(-w / 2 - 0.8 + q * (k + 0.5) - (0.35 if kind else 0), h + 0.95), (-w / 2 - 0.8 + q * (k + 0.5) + (0.35 if kind else 0), h + 3.05)], 0.36) for k in range(n)])
    s = rect(-w / 2 - 1.6, -1.5, w / 2 + 1.6, 0.3)
    seat = cs_union([base, lin, s, op])
    return _insert(op, sash(w, h, 2, 4, 0.76), [(base - ins, 0, 0.8), (lin - ins, 0, 1.1), (lin - wires - ins, 1.09, 1.5), (s - ins, 0, 1.8)], seat)


def win_yarn(r=5.6):
    """In a gable: a round light wound like a ball of yarn, one end of it trailing off along the sill."""
    op = circle((0, 0), r, 64)
    ins = _inside(op)
    rim = circle((0, 0), r + 1.7, 64)
    bd, st = hank([((r + 0.95) * math.cos(a), (r + 0.95) * math.sin(a)) for a in np.linspace(-math.pi / 2, 1.5 * math.pi, 25)], 0.85, 1.45)
    tail = band([(0.4, -r - 1.0), (3.0, -r - 1.5), (5.6, -r - 0.7), (7.6, -r - 1.6)], 0.55)
    return _insert(op, yarn(r, t=0.74), [(rim - ins, 0, 1.0), (st - ins, 0.99, 1.7), (tail, 0, 1.4)], cs_union([rim, tail, op]))


# ------------------------------------------------------------------ doors
def _weave(w, h, p=3.0, b=1.7):
    """(over, under): laths woven on the slant."""
    a, c = [], []
    n = int((w + h) / p) + 3
    for i in range(-n, n):
        for s, out in ((1, a), (-1, c)):
            out.append(_rot(rect(-60, i * p - b / 2, 60, i * p + b / 2), 45 * s))
    return cs_union(a), cs_union(c)


def door_load(w=12.6, h=21.0, hood=True):
    """A loading door: two leaves of woven laths in a stout frame, shuttles for hinges."""
    op = rect(-w / 2, 0, w / 2, h)
    ins = _inside(op)

    def leaf_(plug):
        b = plug.bounds()
        A, B = _weave(w, h)
        out = [ext(plug, -PL, -PL + 1.0)]
        for s in (-1, 1):
            f = rect(0.2 if s > 0 else b[0], b[1], b[2] if s > 0 else -0.2, b[3])
            pan = f.offset(-1.1, MIT, 4.0)
            out += [ext(f - pan, -PL + 0.99, -PL + 2.0), ext(pan ^ A.translate((s * w / 4, h / 2)), -PL + 0.99, -PL + 1.4), ext(pan ^ B.translate((s * w / 4, h / 2)), -PL + 0.99, -PL + 1.7)]
            for v in (h * 0.2, h * 0.8):
                q = shuttle(w * 0.42, 2.2, (s * w * 0.27, v))
                out.append(ext((q[0] - q[1] + q[2]) ^ f, -PL + 0.99, -PL + 2.6))
                out.append(ext(q[0] ^ f, -PL + 0.99, -PL + 2.1))
        return union(out)
    base = op.offset(1.4, MIT, 4.0) ^ TOP
    lin = rect(-w / 2 - 2.0, h + 0.4, w / 2 + 2.0, h + 2.6)
    end = mirror(cs_union([circle((w / 2 + 0.7, h + 1.5), 0.62, 16)]))
    sill = rect(-w / 2 - 2.0, -1.2, w / 2 + 2.0, 0.0)
    seat = cs_union([base, lin, sill, op])
    fr = [(base - ins, 0, 1.0), (lin - ins, 0, 1.6), (lin - end - rect(-w / 2 - 0.6, h + 1.25, w / 2 - 0.4 + 0.0, h + 1.75) - ins, 1.59, 2.0), (sill, 0, 2.4)]
    return _insert(op, None, fr, seat, leaf_=leaf_, floor=0.7)


def door_office(w=9.6, h=22.0):
    """The counting-room door: a leaf panelled with a bobbin and a shuttle under a fan of threads, two bobbin columns, an ogee
    hood with a ram's head on it, OFFICE on the lintel."""
    op = head(w, h, kind="arch")
    ins = _inside(op)
    zc = h - w / 2 + 0.2

    def leaf_(plug):
        out = [ext(plug, -PL, -PL + 0.4)]
        fan = (plug - plug.offset(-0.7, MIT, 4.0)) + rect(-w, zc - 0.7, w, zc + 0.7) + cs_union([line([(0, zc), (9 * math.cos(a), zc + 9 * math.sin(a))], 0.72) for a in np.radians([30, 60, 90, 120, 150])]) + (circle((0, zc), 1.6, 24) ^ rect(-9, zc, 9, 99))
        out.append(ext((fan ^ plug) ^ rect(-9, zc - 0.7, 9, 99), -PL + 0.39, -PL + 1.6))
        lf = plug ^ rect(-9, 0, 9, zc - 0.6)
        out.append(ext(lf, -PL + 0.39, -PL + 1.2))
        x = w / 2 - 1.3
        pan = [rect(-x, 1.6, x, 5.6), rect(-x, 7.0, x, zc - 2.0)]
        out.append(ext(lf - cs_union(pan), -PL + 1.19, -PL + 1.8))
        q = shuttle(2 * x - 0.9, 2.3, (0, 3.6))
        bb, gg = bobbin(zc - 10.6, 3.4, (0, 7.8), 4)
        out += [ext(q[0] - q[1] + q[2], -PL + 1.19, -PL + 1.9), ext(bb - gg, -PL + 1.19, -PL + 1.9), ext(circle((x + 0.35, 6.3), 0.55, 14), -PL + 1.79, -PL + 2.6)]
        return union(out)
    base = op.offset(0.95, RND, 2.0, 40) ^ TOP
    x, H = w / 2 + 1.9, h - 1.4
    prof = [(0, 1.2), (0.07, 1.2), (0.09, 0.75), (0.17, 1.05), (0.32, 0.7), (0.5, 1.15), (0.68, 0.7), (0.83, 1.05), (0.91, 0.75), (0.93, 1.2), (1, 1.2)]
    post = mirror(poly([(x + b, a * H) for a, b in prof] + [(x - b, a * H) for a, b in prof[::-1]]))
    ring = mirror(cs_union([rect(x - 1.3, H * q - 0.16, x + 1.3, H * q + 0.16) for q in (0.44, 0.5, 0.56)]))
    y = h + 0.4
    B = x + 1.75
    fr = rect(-x - 1.5, H - 0.1, x + 1.5, y + 0.5) + rect(-B - 0.75, y - 0.1, B + 0.75, y + 6.3)
    bd = rect(-B, y + 0.45, B, y + 5.85)                         # OFFICE, a board of its own let into the lintel
    t, tw = plain("OFFICE")
    assert tw < 2 * B - 1.0, tw
    hood = rect(-B - 1.1, y + 6.2, B + 1.1, y + 7.4)
    y += 0.7
    ped = poly([(-x - 1.9, y + 6.6), (x + 1.9, y + 6.6), (x * 0.55, y + 7.8), (2.4, y + 9.8), (-2.4, y + 9.8), (-x * 0.55, y + 7.8)])
    rh = mirror(horn((2.5, y + 9.4), 1.75, 1.15, 160, (0.8, 0.42)))
    face = poly([(-1.3, y + 11.0), (1.3, y + 11.0), (1.0, y + 8.6), (0.6, y + 6.9), (-0.6, y + 6.9), (-1.0, y + 8.6)]).offset(0.15, RND, 2.0, 12)
    nose = cs_union([circle((q, y + 9.6), 0.3, 10) for q in (-0.62, 0.62)])
    seat = cs_union([base, post, fr, hood, ped, rh, face, op, rect(-x, 0, x, H)])
    frl = [(base - ins, 0, 0.8), (post, 0, 1.4), (post - ring, 1.39, 2.2), (fr - ins, 0, 0.6), (fr - bd.offset(0.14, MIT, 4.0) - ins, 0.59, 1.8), (hood, 0, 2.6), (ped, 0, 1.2), (rh, 0, 2.2), (face, 0, 2.6)]
    frl[-1:] = [(face, 0, 2.2), (face - nose, 2.19, 2.8)]
    m = _insert(op, None, frl, seat, leaf_=leaf_, floor=0.6)
    m["glass"] = m["glass"] + ext(op.offset(-CLR, MIT, 4.0) ^ rect(-9, zc, 9, 99), -PL, -PL + 0.4)
    m["insert"] = main_(m["insert"] + m["glass"])
    m["board"] = ext(bd, 0.6, 2.0) + ext(t.translate((-tw / 2, y + 0.45)), 1.99, 2.6)
    return m


def door_back(w=9.0, h=19.0, kind=0):
    """The yard doors: battens on wide boards, a cat's hole at the foot; four small lights over it."""
    op = rect(-w / 2, 0, w / 2, h)
    ins = _inside(op)
    zt = h - 3.8

    def leaf_(plug):
        out = [ext(plug, -PL, -PL + 0.4)]
        fan = ((plug - plug.offset(-0.7, MIT, 4.0)) + rect(-w, zt - 0.9, w, zt) + cs_union([rect(-w / 2 + w * k / 4 - 0.36, zt, -w / 2 + w * k / 4 + 0.36, h) for k in (1, 2, 3)])) ^ plug ^ rect(-9, zt - 0.9, 9, 99)
        out.append(ext(fan, -PL + 0.39, -PL + 1.6))
        lf = plug ^ rect(-9, 0, 9, zt - 0.5)
        jt = cs_union([rect(-w / 2 + w * k / 4 - 0.18, 0, -w / 2 + w * k / 4 + 0.18, zt) for k in (1, 2, 3)])
        out += [ext(lf, -PL + 0.39, -PL + 1.2), ext(lf - jt, -PL + 1.19, -PL + 1.6)]
        bt = rect(-w / 2 + 0.7, 2.4, w / 2 - 0.7, 3.9) + rect(-w / 2 + 0.7, zt - 4.4, w / 2 - 0.7, zt - 2.9) + line([(-w / 2 + 1.4, 3.6), (w / 2 - 1.4, zt - 4.0)], 1.3, False)
        out.append(ext(bt, -PL + 1.59, -PL + 2.2))
        return union(out) - ext(head(2.6, 2.6, kind="arch").translate((w / 2 - 2.4, 0)), -PL + 0.6, 3) if kind else union(out)
    base = op.offset(1.2, MIT, 4.0) ^ TOP
    cap = poly([(-w / 2 - 1.8, h + 1.0), (w / 2 + 1.8, h + 1.0), (w / 2 + 1.8, h + 1.9), (0, h + 3.6), (-w / 2 - 1.8, h + 1.9)])
    seat = cs_union([base, cap, op])
    m = _insert(op, None, [(base - ins, 0, 1.0), (cap, 0, 1.8)], seat, leaf_=leaf_, floor=0.6)
    m["glass"] = m["glass"] + ext(op.offset(-CLR, MIT, 4.0) ^ rect(-9, zt, 9, 99), -PL, -PL + 0.4)
    m["insert"] = main_(m["insert"] + m["glass"])
    return m


# ------------------------------------------------------------------ the water
def stream(region, xs, y0, y1, seed=0, wake=(), hw=(1.15, 0.42), hold=0.45, cross=0.8, boil=None, lace=(0.0, 0.0)):
    """(foam, hollows) on water that runs from ``y0`` down to ``y1``: long streaks drawn out with the current, thick at the top and
    trailing off, joined by crescents; hollow ripples between them. ``xs``: where the streaks start; ``wake``: piers they part
    round (x, y, half width); ``hold``: how far down the shortest one gets; ``boil``: (x0, x1, y, depth) a lace of foam."""
    rng = np.random.default_rng(seed)
    b = region.bounds()
    run = y0 - y1

    def at(x, y):
        dx = 0.0
        for cx, cy, r in wake:
            k = (y - cy) / (9.0 if y > cy else 13.0)
            dx += (1 if x >= cx else -1) * (r + 1.6) * math.exp(-((x - cx) / (r * 2.2)) ** 2) * math.exp(-k * k)
        return x + dx + 0.9 * math.sin(y / 7.5 + x / 11.0) + 0.35 * math.sin(y / 3.1 + x)
    F, H, ln = [], [], []
    for x in xs:
        L = run * min(1.06, rng.uniform(hold, 1.25))
        T = np.linspace(0, 1, max(8, int(L / 4)))
        w = hw[0] * rng.uniform(0.8, 1.15)
        P = np.array([(at(x, y0 - L * t), y0 - L * t) for t in T])
        F.append(band(P, [w * (1 - 0.35 * t) * (1 + 0.22 * math.sin(9 * t + x)) + (hw[1] - w * 0.65) * t ** 2 for t in T], 3))
        ln.append((x, L))
    for (xa, La), (xb, Lb) in zip(ln[:-1], ln[1:]):             # crescents between neighbours, bowed down the stream
        y = y0 - rng.uniform(2.0, 5.0)
        while y > y0 - min(La, Lb) + 2:
            t = (y0 - y) / run
            if rng.random() < cross * (1.05 - 0.75 * t):
                p, q = at(xa, y), at(xb, y)
                if abs(q - p) < 11:
                    h = 0.30 * abs(q - p) + 0.7
                    F.append(band([(p, y), ((p + q) / 2, y - h), (q, y)], (0.5, 0.42 + 0.5 * (1 - t), 0.5), 6))
            y -= rng.uniform(4.6, 8.4)
        xm = (xa + xb) / 2
        y = y0 - rng.uniform(5.0, 9.0)
        while y > y1 - 2:                                       # and ripples in the water between
            L = rng.uniform(5.0, 11.0)
            H.append(band([(at(xm, y - L * t) + 0.5 * math.sin(6 * t + xm), y - L * t) for t in np.linspace(0, 1, 5)], (0.35, 0.6, 0.6, 0.35), 3))
            y -= L + rng.uniform(1.0, 3.5)
    f = cs_union(F)
    for x0, x1, y, d in (boil or ()):                           # where it falls in: a broad lace of foam, holed, scalloped at its edge
        n, q = _fit(x1 - x0, 3.6)
        bl = [rect(x0, y - d * 0.45, x1, y)] + [circle((x0 + q * (k + 0.5) + rng.uniform(-0.5, 0.5), y - d * rng.uniform(0.38, 0.62)), q * rng.uniform(0.55, 0.8), 24) for k in range(n)]
        ho = [_oval(rng.uniform(0.75, 1.1), rng.uniform(0.6, 0.85), (x0 + q * (k + 0.5 * (j % 2) + 0.35) + rng.uniform(-0.4, 0.4), y - 1.5 - 2.3 * j), 18) for k in range(n) for j in range(int(d / 2.3)) if rng.random() < 0.85]
        f = f + (cs_union(bl) - cs_union(ho))
    for cx, cy, r in wake:                                      # a collar at each pier's nose
        f = f + (circle((cx, cy), r + 1.3, 30) ^ rect(cx - 9, cy - 2.0, cx + 9, cy + 9))
    inn = region.offset(-0.6, MIT, 4.0)
    f = open_(f ^ inn, 0.38)
    f = f + cs_union([c for c in (inn - f).decompose() if c.offset(-0.45, RND, 2.0, 12).is_empty()] or [CS()])
    f = cs_union([c for c in f.decompose() if c.area() > 5.0])
    h = open_((cs_union(H) ^ inn) - f.offset(0.7, MIT, 4.0), 0.38)
    return f, h


def fall(L, H, D, seed=0, steps=3):
    """The river coming down a weir of ``steps``: drawn on its back, x along the weir, y up, z out from the dam. Solid."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, L, int(L / 0.9) + 1)
    ph = rng.uniform(0, 6.28, 6)
    wob = lambda k: sum(a * np.sin(x * f + ph[(i + k) % 6]) for i, (a, f) in enumerate(((0.30, 0.55), (0.22, 1.25), (0.16, 2.3))))
    out = []
    n = int(round(D / 0.4))
    for j in range(n):
        d = (j + 0.5) * 0.4
        s = d / D * steps
        k = min(int(s), steps - 1)
        t = s - k                                               # along a step: a flat, a round lip, the drop
        hi, lo = H * (1 - k / steps), H * (1 - (k + 1) / steps)
        y = hi - (0.25 * t if t < 0.45 else 0.11 + (hi - lo - 0.11) * (1 - math.sqrt(max(0.0, 1 - ((t - 0.45) / 0.55) ** 2))))
        y = np.clip(y + wob(k) * (0.35 + 0.65 * min(1.0, t / 0.45)), 0.4, H)
        out.append(slab(poly(np.vstack([[(0, 0), (L, 0)], np.c_[x, y][::-1]])), j * 0.4 - (0.01 if j else 0), (j + 1) * 0.4))
    return union(out)


# ------------------------------------------------------------------ the works
HEX = lambda af: circle((0, 0), af / 2 / math.cos(math.pi / 6), 6)


def wheel(R=15.0, W=11.6, n=18, af=3.4):
    """The breast wheel lying down: (one shroud with its arms, floats and hub; the other shroud, a lid slotted for the floats)."""
    ring = circle((0, 0), R, 96) - circle((0, 0), R - 4.0, 96)
    arms = cs_union([_rot(rect(-1.3, 0, 1.3, R - 2.0), 45 * k) for k in range(8)])
    hub = circle((0, 0), 3.6, 40)
    fl = []
    for k in range(n):                                          # each float leans into the stream, its back board behind it
        fl.append(_rot(poly([(-0.65, R - 3.8), (0.65, R - 3.8), (1.35, R - 0.35), (0.05, R - 0.35)]), 360 * (k + 0.5) / n))
    fl = cs_union(fl)
    sole = circle((0, 0), R - 3.0, 96) - circle((0, 0), R - 4.0, 96)
    hole = HEX(af + 0.24)
    bolt = cs_union([circle(((R - 1.9) * math.cos(a), (R - 1.9) * math.sin(a)), 0.6, 12) for a in np.radians(np.arange(0, 360, 45) + 90)])
    t = 1.8
    A = slab(ring + arms + hub - hole, 0, t) + slab(fl + sole + hub - hole, t - 0.01, W - 1.0)
    A = A - slab(bolt, -1, 0.4)
    slot = (fl.offset(0.14, MIT, 4.0) + sole.offset(0.14, MIT, 4.0) + hub.offset(0.14, MIT, 4.0)).mirror((1.0, 0.0))
    B = slab((ring + arms + circle((0, 0), 5.0, 40)) - hole, 0, t) - slab(slot, t - 0.8, t + 1) - slab(bolt, -1, 0.4)
    return A, B


def gate(w=17.6, h=17.0, open_by=3.4):
    """The race gate, flat on its back: two posts and a cross head, the paddle half raised, its rack, the pinion and a hand wheel."""
    x = w / 2
    fr = mirror(rect(x - 2.6, -2.6, x, h)) + rect(-x, h - 3.0, x, h)
    pad = rect(-x + 2.2, open_by, x - 2.2, open_by + 6.4)
    jt = cs_union([rect(-x, open_by + 6.4 * k / 3 - 0.18, x, open_by + 6.4 * k / 3 + 0.18) for k in (1, 2)])
    rack = rect(-1.5, open_by + 0.8, 1.5, h + 5.6)
    teeth = cs_union([rect(0.6, v, 1.6, v + 0.9) for v in np.arange(open_by + 7.6, h + 5.0, 1.8)])
    c = (4.4, h - 1.2)
    rim = circle(c, 4.3, 40) - circle(c, 3.0, 40)
    sp = cs_union([_rot(rect(-0.6, 0, 0.6, 3.4), a).translate(c) for a in range(0, 360, 60)]) + circle(c, 1.4, 20)
    m = ext(fr, 0, 2.6) + ext(pad, 0, 1.6) + ext(pad - jt, 1.59, 2.0) + ext(rack, 0, 2.6) + ext(rack - teeth, 2.59, 3.2) + ext(rim + sp, 2.59, 4.2) + ext(mirror(circle((x - 1.3, h - 1.5), 0.7, 14)), 2.59, 3.2)
    return m + ext(circle(c, 4.3, 40), 0, 2.6)


# ------------------------------------------------------------------ the tower
def dial(r=8.4):
    """(plate, relief): a clock face whose hours are bobbins and shuttles, solid bars all of them; ten past ten."""
    n = 12
    plate = cs_union([circle((0, 0), r, 72)] + [circle(((r - 0.4) * math.cos(a), (r - 0.4) * math.sin(a)), 1.6, 18) for a in np.radians(np.arange(0, 360, 30) + 15)])
    rel = [circle((0, 0), r + 0.1, 72) - circle((0, 0), r - 0.9, 72)]
    for k in range(n):
        a = -360 * k / n
        if k % 3 == 0:
            q = shuttle(3.4, 1.7, (0, 0))[0]
            rel.append(_rot(_rot(q, 90).translate((0, r - 2.9)), a))
        else:
            rel.append(_rot(rect(-0.45, r - 3.4, 0.45, r - 1.6), a))
    rel += [_rot(poly([(-0.5, -0.8), (0.5, -0.8), (0.75, 2.0), (0, r - 4.6), (-0.75, 2.0)]), 55), _rot(poly([(-0.45, -1.0), (0.45, -1.0), (0.55, 3.0), (0, r - 3.3), (-0.55, 3.0)]), -62), circle((0, 0), 1.1, 20)]
    return plate, cs_union(rel)


def bell(H=15.0, r=5.0, span=15.4):
    """The bell in its frame, drawn standing: a cross beam on two cheeks, the bell cast on under it. Prints head down."""
    prof = [(0, 0), (r * 0.42, 0), (r * 0.50, -1.4), (r * 0.56, -3.6), (r * 0.66, -5.8), (r * 0.86, -7.6), (r, -8.6), (r, -9.4), (r - 1.2, -9.4), (r - 1.9, -8.0), (0, -7.0)]
    b = CS([np.array([(x, y + 20) for x, y in prof])[::-1]])
    b = (b if b.area() > 1 else CS([np.array([(x, y + 20) for x, y in prof])])).revolve(48).translate([0, 0, -20])
    top = H - 3.0
    m = b.translate([0, 0, top + 0.01]) + M.cylinder(1.2, 1.5, 1.5, 20).translate([0, 0, top - 9.8]) + M.cylinder(4.0, 0.9, 0.9, 14).translate([0, 0, top - 9.0])
    m = m + box([-span / 2 - 1.6, -1.8, top], [span / 2 + 1.6, 1.8, H]) + M.hull(box([-2.6, -1.8, top - 0.01], [2.6, 1.8, top]) + box([-2.0, -1.5, top - 1.0], [2.0, 1.5, top]))
    for s in (-1, 1):                                           # the cheeks: a letter A, solid
        ck = CS.hull_points([(-3.4, 0), (3.4, 0), (1.8, top + 0.1), (-1.8, top + 0.1)]) - CS.hull_points([(-1.5, 1.6), (1.5, 1.6), (0.6, 6.2), (-0.6, 6.2)])
        m = m + ext(ck, -1.1, 1.1).transform(np.array([[0, 0, 1.0, s * span / 2], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    return m


def cop(H, r0, r1, n=9):
    """A cop of yarn standing up, tapering, wound in ``n`` turns."""
    z, out = 0.0, []
    q = H / n
    for k in range(n):
        a = r0 + (r1 - r0) * k / n
        b = r0 + (r1 - r0) * (k + 1) / n
        out += [M.cylinder(q * 0.55 + 0.01, a - 0.25, a + 0.05, 28).translate([0, 0, q * k]), M.cylinder(q * 0.45 + 0.01, a + 0.05, b - 0.25, 28).translate([0, 0, q * (k + 0.55)])]
    return union(out)


def ram_vane():
    """(outline, relief): a ram walking on a shuttle that turns with the wind, on a stout stem."""
    sh = shuttle(31.0, 4.4, (0, 0))
    y = 1.7
    body = _oval(6.6, 3.5, (-0.4, y + 6.4))
    fleece = cs_union([circle((-0.4 + 6.3 * math.cos(a), y + 6.4 + 3.25 * math.sin(a)), 1.0, 14) for a in np.linspace(0, 2 * math.pi, 18, endpoint=False)])
    legs = cs_union([poly([(x - 0.95, y - 0.6), (x + 0.95, y - 0.6), (x + 1.25, y + 4.6), (x - 1.25, y + 4.6)]) for x in (-5.0, -2.4, 2.4, 5.0)])
    neck = CS.hull_points([(2.6, y + 8.2), (5.4, y + 5.2), (8.4, y + 9.6), (6.2, y + 11.6)])
    hd = CS.hull_points([(6.0, y + 11.6), (8.2, y + 12.0), (11.4, y + 8.8), (10.6, y + 7.7), (7.4, y + 8.8)]).offset(0.3, RND, 2.0, 16)
    tail = _oval(1.0, 1.7, (-7.0, y + 6.0))
    hn = horn((6.7, y + 9.2), 2.5, 1.2, 80, (1.0, 0.55), 1)
    stem = rect(-1.5, -10.0, 1.5, 0)
    slot = rect(-4.2, -0.6, 4.2, 0.6).offset(-0.3, MIT, 4.0).offset(0.3, RND, 2.0, 12)      # the bobbin's place, nothing else on it
    out = cs_union([sh[0], body, fleece, legs, neck, hd, tail, hn, stem]).offset(0.3, RND, 2.0, 16).offset(-0.3, RND, 2.0, 16)
    rel = cs_union([hn, circle((9.0, y + 10.4), 0.45, 10), sh[0] - slot] + [_oval(0.95, 0.75, (x, v)) for x, v in ((-4.6, y + 7.6), (-2.2, y + 8.4), (0.4, y + 8.2), (-4.0, y + 5.0), (-1.4, y + 5.8), (1.4, y + 6.0), (-0.2, y + 4.0), (2.8, y + 3.9))])
    return out, rel ^ out


# ------------------------------------------------------------------ life round it
def bale(L=11.0, W=7.8, H=7.2, seed=0, nb=4):
    """A bale of cotton: its bagging swells between the bands, and the cotton bursts out where it is torn."""
    rng = np.random.default_rng(seed)
    q = L / nb
    out = [box([-L / 2 + 0.5, -W / 2 + 0.75, 0], [L / 2 - 0.5, W / 2 - 0.75, H - 0.75])]
    for k in range(nb):
        a, b = -L / 2 + q * k + 0.24, -L / 2 + q * (k + 1) - 0.24
        j = rng.uniform(-0.15, 0.15)
        out.append(M.hull(box([a, -W / 2 + 0.75, 0], [b, W / 2 - 0.75, H - 0.75]) + box([a + 0.45, -W / 2 + j, 0.9], [b - 0.45, W / 2 + j, H - 1.7]) + box([a + 0.45, -W / 2 + 1.5, 0], [b - 0.45, W / 2 - 1.5, H]) + box([a + 0.45, -W / 2 + 0.45, 0], [b - 0.45, W / 2 - 0.45, H - 0.5])))
    m = union(out)
    for k in range(3):                                          # tufts
        x, y, r = rng.uniform(-L / 3, L / 3), rng.uniform(-W / 5, W / 5), rng.uniform(1.0, 1.6)
        m = m + M.sphere(r, 14).scale([1.15, 1.0, 0.6]).translate([x, y, H - 0.35])
    return m


def barrel(r=3.5, h=9.4):
    P = [(0, r * 0.80), (0.16, r * 0.93), (0.34, r), (0.66, r), (0.84, r * 0.93), (1, r * 0.80)]
    m = union([M.cylinder(h * (b[0] - a[0]) + 0.01, a[1], b[1], 32).translate([0, 0, h * a[0]]) for a, b in zip(P[:-1], P[1:])])
    for q in (0.14, 0.36, 0.64, 0.86):
        rr = np.interp(q, [p[0] for p in P], [p[1] for p in P]) + 0.35
        m = m + M.cylinder(0.8, rr, rr, 32).translate([0, 0, h * q - 0.4])
    return m - M.cylinder(1.0, r * 0.62, r * 0.62, 28).translate([0, 0, h - 0.6])


def duck(s=1.0):
    m = M.sphere(1.0, 24).scale([3.0, 1.7, 1.5]).translate([0, 0, 1.0]) + M.hull(M.sphere(0.9, 16).translate([1.8, 0, 1.9]) + M.sphere(1.05, 16).translate([2.3, 0, 3.3]))
    m = m + M.hull(box([2.9, -0.5, 2.9], [3.2, 0.5, 3.6]) + box([4.2, -0.45, 2.8], [4.4, 0.45, 3.2])) + M.hull(M.sphere(0.8, 14).translate([-2.2, 0, 1.4]) + M.sphere(0.45, 12).translate([-3.6, 0, 2.3]))
    return (m ^ box([-9, -9, 0], [9, 9, 9])).scale([s, s, s])


def cat():
    """A cat sitting with its tail round its feet."""
    b = M.hull(M.sphere(1.0, 20).scale([1.9, 1.5, 1.2]).translate([-0.4, 0, 1.0]) + M.sphere(1.0, 18).scale([1.2, 1.2, 1.2]).translate([0.5, 0, 3.0]))
    h = M.sphere(1.25, 20).translate([1.0, 0, 4.7]) + union([M.hull(box([0.5, s * 0.85 - 0.45, 5.3], [1.3, s * 0.85 + 0.45, 5.5]) + box([0.8, s * 1.0 - 0.15, 6.5], [1.0, s * 1.0 + 0.15, 6.6])) for s in (-1, 1)])
    f = box([0.8, -1.2, 0], [2.1, 1.2, 1.2]) + (M.cylinder(0.9, 2.5, 2.4, 28) - M.cylinder(3, 1.5, 1.5, 24).translate([0, 0, -1])) ^ box([-9, -9, 0], [9, 1.0, 9])
    return (b + h + f) ^ box([-9, -9, 0], [9, 9, 9])
