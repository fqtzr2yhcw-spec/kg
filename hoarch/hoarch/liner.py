"""The Windward's own pieces (building 126): a Streamline Moderne house like an ocean liner. Hull plates and rivets,
breaking waves, gulls, signal flags, propellers and life rings; ship's decking with black seams; a raked funnel.
Nothing here is used on another building; plain plan and insert helpers come from ``foundry`` and ``streamline``.

Relief for curved walls is drawn flat, (s along the wall, v up, w out), and wrapped round the outline by ``Run``.
"""
import math

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold as M

from hoarch.core import box, circle, cs_union, frame, poly, rect, slab
from hoarch.foundry import bar, line, many, rise
from hoarch.ornament import ext
from hoarch.streamline import _insert, rrect

RND, MIT = JoinType.Round, JoinType.Miter
pi, cos, sin = math.pi, math.cos, math.sin


def off(cs, d):
    return cs.offset(d, MIT, 3.0)


def soft(cs, d, n=64):
    return cs.offset(d, RND, 2.0, n)


def spline(P, n=8, closed=True):
    """A smooth curve through points."""
    P = np.asarray(P, float)
    m, out = len(P), []
    for i in range(m if closed else m - 1):
        a, b, c, d = (P[(i + k) % m] if closed else P[min(max(i + k, 0), m - 1)] for k in (-1, 0, 1, 2))
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def blob(P, n=8):
    return poly(spline(P, n))


def tri(c, a, L, w):
    """A pointed ray from ``c`` at ``a`` degrees."""
    a = math.radians(a)
    d, q = np.array([cos(a), sin(a)]), np.array([-sin(a), cos(a)])
    c = np.array(c, float)
    return poly([c - q * w / 2, c + d * L, c + q * w / 2])


# ================================================================== round the curves
class Run:
    """The outline ``cs`` (one smooth closed curve) as a road for flat relief: s along it from ``start``, w out of it."""

    def __init__(self, cs, start=None):
        P = np.asarray(max(cs.to_polygons(), key=lambda q: abs(poly(q).area())), float)
        if start is not None:
            P = np.roll(P, -int(np.argmin(np.hypot(*(P - np.array(start, float)).T))), 0)
        Q = np.vstack([P, P[:1]])
        d = np.diff(Q, axis=0)
        L = np.hypot(*d.T)
        n = np.c_[d[:, 1], -d[:, 0]] / L[:, None]
        # a normal at each corner, and one just inside each end of every long edge, so that flats stay flat
        S, X, N, s = [], [], [], 0.0
        for i in range(len(d)):
            m = n[i] + n[i - 1]
            m = m / np.hypot(*m)
            m = m / max(0.7, float(m @ n[i]))
            e = min(0.3, L[i] / 3)
            for t, v in ((0.0, m), (e, n[i]), (L[i] - e, n[i])):
                S.append(s + t), X.append(Q[i] + d[i] / L[i] * t), N.append(v)
            s += L[i]
        S.append(s), X.append(Q[-1]), N.append(N[0])
        self.L, self.S, self.X, self.N = s, np.array(S), np.array(X), np.array(N)

    def at(self, s):
        s = np.mod(s, self.L)
        return (np.c_[np.interp(s, self.S, self.X[:, 0]), np.interp(s, self.S, self.X[:, 1])],
                np.c_[np.interp(s, self.S, self.N[:, 0]), np.interp(s, self.S, self.N[:, 1])])

    def s_of(self, p):
        """Where the outline comes nearest to a point."""
        t = np.arange(0, self.L, 0.2)
        return float(t[np.argmin(np.hypot(*(self.at(t)[0] - np.array(p, float)).T))])

    def wrap(self, m, z=0.0, fine=1.3):
        if m.is_empty():
            return m

        def f(v):
            x, n = self.at(np.clip(v[:, 0], 0, self.L - 1e-6))
            q = x + n * v[:, 2:3]
            return np.c_[q, v[:, 1] + z]
        return m.refine_to_length(fine).warp_batch(f)

    def fit(self, pitch):
        n = max(1, int(round(self.L / pitch)))
        return n, self.L / n


def corners(cs, r):
    """Round an outline's outer corners."""
    return cs.offset(-r, RND, 2.0, 96).offset(r, RND, 2.0, 96)


def layers(cs, void, z, offs, h=0.2):
    """A moulding: the outline let out by one amount a layer, open in the middle."""
    n = len(offs)
    return many([slab(off(cs, e) - void, z + h * k - (0.001 if k else 0), z + h * (k + 1)) for k, e in enumerate(offs)])


def half_round(n, p, base=0.0):
    """The offsets of a half-round ``n`` layers high, no underside flatter than 45 degrees."""
    out, last = [], base - 0.2
    for k in range(n):
        e = base + p * math.sin(pi * (k + 0.5) / n) ** 0.7
        last = min(e, last + 0.25)
        out.append(round(last, 2))
    return out


# ================================================================== the hull's plating
def rivets(L, vs, pitch=2.4, r=0.45, u0=0.0, u1=None):
    u1 = L if u1 is None else u1
    n = max(1, int(round((u1 - u0) / pitch)))
    c = circle((0, 0), r, 8)
    return cs_union([c.translate((u0 + (u1 - u0) * (k + 0.5) / n, v)) for v in vs for k in range(n)])


def plating(cs, run, z0, z1, void, seed=0, out=3.8, inn=3.0, d=0.4, butt=27.0, rows=False, end=0.0):
    """In-and-out strakes, as on a ship's side: courses of plate standing proud between courses set back, their ends
    butted over a double row of rivets. Returns the skin to add to a wall of outline ``cs``."""
    m, k, z = [], 0, z0 + end
    joints, rv = [], []
    while z < z1 - 1.0:
        h = min(out, z1 - z)
        m.append(slab(off(cs, 0.2) - void, z, z + 0.2) + slab(off(cs, d) - void, z + 0.199, z + h - 0.2) + slab(off(cs, d - 0.2) - void, z + h - 0.201, z + h))
        n, p = run.fit(butt)
        for i in range(n):
            s = p * (i + (0.5 if (k + seed) % 2 else 0.13))
            joints.append(ext(rect(s - 0.2, z + 0.2, s + 0.2, z + h), 0.0, 2.0))
            rv.append(cs_union([circle((s + e, v), 0.42, 8) for e in (-1.2, 1.2) for v in np.arange(z + 0.9, z + h - 0.5, 1.15)]))
        if rows:
            rv.append(rivets(run.L, (z + 0.75, z + h - 0.75) if h > 2.4 else (z + h / 2,), 2.2, 0.42))
        k += 1
        z += out + inn
    r = ext(cs_union(rv), d - 0.1, d + 0.3)
    return many(m) - run.wrap(many(joints)) + run.wrap(r)


# ================================================================== the friezes (drawn flat, over s = 0 .. L)
def breaker(p, h):
    """One breaking wave, ``p`` long and ``h`` high: a back that climbs, a crest that curls over, foam thrown ahead."""
    f = lambda q: [(x * p, y * h) for x, y in q]
    w = blob(f([(-0.05, 0.10), (0.20, 0.17), (0.40, 0.40), (0.55, 0.76), (0.72, 0.96), (0.90, 0.88), (1.00, 0.62), (0.985, 0.44), (0.93, 0.60), (0.83, 0.68), (0.74, 0.58), (0.72, 0.40),
                (0.80, 0.22), (1.00, 0.12), (1.05, 0.0), (0.5, -0.02), (-0.05, 0.0)]), 6)
    return w + circle((1.05 * p, 0.86 * h), 0.42, 10)


def _repeat(L, pitch, fn):
    n = max(1, int(round(L / pitch)))
    p = L / n
    return cs_union([fn(k, p).translate((p * (k + 0.5), 0.0)) for k in range(n)])


def ct_waves(L, h, pitch=8.4):
    """The sky over a running sea: what to cut from the skin so that breakers are left, each leaning no more than it can
    be printed, an eye in every curl."""
    def one(k, p):
        f = lambda q: [((x - 0.5) * p, y * h) for x, y in q]
        w = poly(np.vstack([spline(f([(-0.06, 0.13), (0.12, 0.16), (0.34, 0.34), (0.54, 0.72), (0.72, 1.0), (0.99, 1.12)]), 8, False),
                            spline(f([(0.99, 1.12), (0.87, 0.82), (0.79, 0.58), (0.80, 0.36), (0.90, 0.20), (1.06, 0.12)]), 8, False), f([(1.06, -1), (-0.06, -1)])]))
        c = ((0.63 - 0.5) * p, 0.43 * h)
        eye = (circle(c, 0.55, 16) + circle((c[0] - 1.5, c[1] - 0.75), 0.22, 10)).hull()
        return (rect(-p / 2 - 0.01, -0.5, p / 2 + 0.01, h + 1) - w) + eye
    n = max(1, int(round(L / pitch)))
    p = L / n
    sky = rect(-0.01, 0, L + 0.01, h + 1)
    sea = cs_union([(rect(-p / 2 - 0.01, -0.5, p / 2 + 0.01, h + 1) - one(0, p)).translate((p * (k + 0.5), 0)) for k in range(n)])
    return sky - sea


def gull(w, h):
    """A gull seen from ahead, wings raised and bent, a tie left down its middle to hold what hangs between the wings."""
    q = [(0.0, 0.18), (0.10, 0.52), (0.22, 0.84), (0.34, 0.86), (0.50, 0.60)]
    a = spline([(x * w, y * h) for x, y in q], 6, False)
    t = np.linspace(0, 1, len(a))
    wd = 0.55 + 0.80 * np.sin(np.clip(t, 0, 1) * pi) ** 0.8 * (1 - 0.35 * t)
    d = np.gradient(a, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]
    wing = poly(np.vstack([a - n * wd[:, None] / 2, (a + n * wd[:, None] / 2)[::-1]]))
    body = blob([(-0.9, 0.18 * h), (0, 0.02 * h), (0.9, 0.18 * h), (0.55, 0.42 * h), (0, 0.56 * h), (-0.55, 0.42 * h)], 6)
    return wing + wing.mirror((1.0, 0.0)) + body - rect(-0.36, -9, 0.36, 99)


def ct_gulls(L, h, pitch=11.4):
    g = _repeat(L, pitch, lambda k, p: gull(p - 1.6, h * 0.92).translate((0, 0.1 * h)))
    return g


def ct_flags(L, h, pitch=4.4):
    """Signal flags on a halyard (our own designs, they spell nothing)."""
    s = min(3.1, h)
    q, e = s / 2, 0.55
    F = [poly([(-q, 0), (q, s), (-q, s)]), rect(-q, 0, -e / 2, s) + rect(e / 2, 0, q, q - e / 2), rect(-q, 0, q, s) - rect(-q + 0.8, 0.8, q - 0.8, s - 0.8), rect(-q, q + e, q, s) + rect(-q, 0, q, q - e),
         circle((0, q), 1.15, 20), poly([(-q, 0), (-0.25, q), (-q, s)]) + poly([(q, 0), (q, s), (0.25, q)]), rect(-q, q, 0, s) + rect(0, 0, q, q), poly([(-q, 0), (q, q), (-q, s)])]
    F[2] = rect(-0.95, q - 0.95, 0.95, q + 0.95)
    order = (0, 5, 1, 3, 6, 2, 4, 7)
    return _repeat(L, pitch, lambda k, p: F[order[(k * 3 + k // 8) % 8]].translate((0, (h - s) / 2)))


def fish(L=5.0, h=2.2):
    b = blob([(L * 0.5, 0), (L * 0.26, h * 0.42), (-L * 0.06, h * 0.46), (-L * 0.30, h * 0.14), (-L * 0.30, -h * 0.14), (-L * 0.06, -h * 0.46), (L * 0.26, -h * 0.42)], 6)
    t = poly([(-L * 0.20, 0), (-L * 0.5, h * 0.5), (-L * 0.42, 0), (-L * 0.5, -h * 0.5)])
    return (b ^ rect(-L * 0.20, -9, 9, 9)) + (t ^ rect(-9, -9, -L * 0.20 - 0.75, 9))              # (a tie left between body and tail)


def ct_fish(L, h, pitch=6.8):
    return _repeat(L, pitch, lambda k, p: fish(5.2, min(h, 2.3)).translate((0, h / 2 + (0.12 if k % 2 else -0.12))))


def ring_buoy(c, r, w=1.2):
    """A life ring and its four bands: (ring, bands)."""
    o = circle(c, r, 28) - circle(c, r - w, 20)
    b = cs_union([rect(-0.5, r - w - 0.2, 0.5, r + 0.2).rotate(45 + 90 * k).translate(c) for k in range(4)])
    return o, b


def propeller(r, n=3, a0=90.0):
    """A ship's propeller seen from astern."""
    b = blob([(0.0, 0.10 * r), (0.16 * r, 0.42 * r), (0.44 * r, 0.72 * r), (0.40 * r, 0.96 * r), (0.06 * r, 1.0 * r), (-0.22 * r, 0.74 * r), (-0.20 * r, 0.36 * r)], 6)
    return cs_union([b.rotate(360.0 * k / n + a0 - 90) for k in range(n)]), circle((0, 0), 0.26 * r, 16)


def ct_props(L, h, pitch=5.8):
    def one(k, p):
        w, hub = propeller(h / 2 + 0.30, 3, 90.0)
        w = cs_union([q if q.bounds()[3] > 0.36 * h else ((q ^ rect(-99, -99, 0, 99)) + hub).hull() + ((q ^ rect(0, -99, 99, 99)) + hub).hull() for q in (w - hub).decompose()])
        return (w + hub).translate((0, h / 2 - 0.25))
    return _repeat(L, pitch, one)


def frieze(run, cs, void, z, h, cut, foot=0.8, head=0.5, skin=1.2, p=0.4):
    """A band in two rings: a coloured one, a foot under a skin that its pattern is cut through, and a plain one that
    drops in behind and shows through. ``cut`` = pattern(L, height). (skin ring, ring behind)"""
    a = slab(off(cs, p) - void, z, z + foot) + slab(off(cs, p) - off(cs, p - skin), z + foot - 0.01, z + h)
    hh = h - foot - head
    a = a - run.wrap(ext(cut(run.L, hh), -2.6, 2.0), z + foot)
    return a, slab(off(cs, p - skin - 0.15) - void, z + foot, z + h)


# ================================================================== the decks
def planks(region, yk, pitch=2.8, seam=0.5, margin=2.2, king=3.6, butt=26.0):
    """A laid deck: a margin board round every edge, a king plank down the middle, the planks fore and aft with their
    butts shifted. Returns the wood; the seams between are left open to the black under it."""
    edge = region - off(region, -margin)
    inn = off(region, -margin - seam)
    b = region.bounds()
    cut = [rect(b[0], yk + sg * (king / 2 + seam / 2) - seam / 2, b[2], yk + sg * (king / 2 + seam / 2) + seam / 2) for sg in (-1, 1)]
    for sg in (-1, 1):
        y, k = yk + sg * (king / 2 + seam), 0
        while b[1] - 5 < y < b[3] + 5:
            y1 = y + sg * (pitch - seam)
            for x in np.arange(b[0] + (k * 10.4 + (4 if sg > 0 else 15)) % butt, b[2], butt):
                cut.append(rect(x - seam / 2, min(y, y1) - 0.1, x + seam / 2, max(y, y1) + 0.1))
            cut.append(rect(b[0], min(y1, y1 + sg * seam), b[2], max(y1, y1 + sg * seam)))
            y, k = y1 + sg * seam, k + 1
    w = edge + (inn - cs_union(cut))
    return cs_union([c for c in w.decompose() if c.area() > 1.2])


# ================================================================== windows: a different pattern on each deck
def _fr(op, W, h, up=1.6, dn=1.6, r=0.6):
    f = rrect(-W / 2, -dn, W / 2, h + up, r)
    return [(f - op, 0.6), ((op.offset(0.55, RND, 2.0, 24) - op) ^ f, 1.0), (rect(-W / 2, h + up - 0.9, W / 2, h + up), 1.2), (rect(-W / 2, -dn, W / 2, -dn + 1.0), 1.4)]


def window_sea(W, w=11.9, h=20.0, k=0):
    """The main deck's lights: two breakers in metal along the sill, running on from light to light, three thin
    horizons near the head."""
    op = rrect(-w / 2, 0, w / 2, h, 1.8)
    g = off(op, -0.75)
    p = W / 2
    wv = cs_union([breaker(p, 5.0).translate((-W / 2 + p * i, 0.75)) for i in (-1, 0, 1, 2)] + [rect(-w, -1, w, 1.5)]) ^ g
    ho = cs_union([rect(-w, v, w, v + 0.8) for v in (h - 7.6, h - 5.4, h - 3.2)]) ^ g
    return _insert(op, g, [(wv, -0.6), (ho, -0.8)], _fr(op, W, h), top=h + 1.6, bottom=-1.6)


def window_sun(W, w=12.4, h=18.0, k=0):
    """The promenade deck's lights: half a rising sun in each, so that every pair makes a whole one."""
    op = rrect(-w / 2, 0, w / 2, h, 1.2)
    g = off(op, -0.75)
    b = g.bounds()
    sg = 1 if k % 2 == 0 else -1
    c = (sg * (W / 2), b[1])
    r0, r1 = 5.2, 11.6
    ry = cs_union([line([(c[0] - sg * r * cos(a), c[1] + r * sin(a)) for r in (r0, 40.0)], 0.85) for a in np.radians((20, 40, 60, 80))])
    arcs = cs_union([circle(c, r + 0.42, 64) - circle(c, r - 0.42, 64) for r in (r1,)])
    sun = circle(c, r0, 48)
    return _insert(op, g, [((ry + arcs) ^ g, -0.8), (sun ^ g, -0.6)], _fr(op, W, h), top=h + 1.6, bottom=-1.6)


def window_card(W, w=10.8, h=18.0, k=0):
    """The sun deck's lights: a compass card hung on cross bars in every one."""
    op = rrect(-w / 2, 0, w / 2, h, 2.6)
    g = off(op, -0.75)
    c = (0.0, h * 0.56)
    r = 3.5
    ring = circle(c, r + 0.42, 40) - circle(c, r - 0.42, 40)
    st = cs_union([tri(c, a, r - 0.1, 1.5) for a in (0, 90, 180, 270)] + [circle(c, 0.95, 12)])
    x = (rect(-w, c[1] - 0.42, w, c[1] + 0.42) + rect(-0.42, -1, 0.42, h + 1)) - circle(c, r, 40)
    return _insert(op, g, [((ring + st + x) ^ g, -0.8)], _fr(op, W, h), top=h + 1.6, bottom=-1.6)


def window_cabin(w=13.0, h=10.0):
    """The cabins' lights behind: a long light round at both ends, its bars bunched like a venetian blind half drawn."""
    op = rrect(-w / 2, 0, w / 2, h, h / 2 - 0.05)
    g = off(op, -0.8)
    b = cs_union([rect(-w, v, w, v + 0.8) for v in (h - 2.6, h - 4.4, h - 6.2)] + [rect(u - 0.42, -1, u + 0.42, h) for u in (-2.2, 2.2)]) ^ g
    f = soft(op, 1.7, 48)
    return _insert(op, g, [(b, -0.8)], [(f - op, 0.6), (f - soft(op, 0.8, 48), 1.2), (rrect(-w / 2 + 1.2, -2.7, w / 2 - 1.2, -0.9, 0.8) - op, 1.6)], top=h + 1.7, bottom=-2.7)


def window_galley(w=10.6, h=12.6):
    """The galley's lights: a round-shouldered light with a fan of louvres in one corner."""
    op = rect(-w / 2, 0, w / 2, h / 2) + rrect(-w / 2, 0, w / 2, h, 3.4)
    g = off(op, -0.8)
    c = (-w / 2 + 0.8, 0.8)
    a = cs_union([circle(c, r + 0.42, 56) - circle(c, r - 0.42, 56) for r in (3.4, 6.0, 8.6, 11.2)]) ^ g
    f = op.offset(1.6, RND, 2.0, 24) ^ rect(-99, 0, 99, 99)
    return _insert(op, g, [(a, -0.8)], [(f - op, 0.6), ((op.offset(0.6, RND, 2.0, 24) - op) ^ rect(-99, 0, 99, 99), 1.0), (rrect(-w / 2 - 2.0, -1.6, w / 2 + 2.0, 0.02, 0.7) - op, 1.4)], top=h + 1.6, bottom=-1.6)


def window_port(r=4.4, dogs=6):
    """A porthole: a heavy rim with six dogs screwed down on it, and a rain brow over the top."""
    op = circle((0, 0), r, 56)
    g = circle((0, 0), r - 0.75, 56)
    A = [2 * pi * (k + 0.5) / dogs for k in range(dogs)]
    dg = cs_union([bar(((r + 0.1) * cos(a), (r + 0.1) * sin(a)), ((r + 1.9) * cos(a), (r + 1.9) * sin(a)), 1.1) for a in A])
    nt = cs_union([circle(((r + 1.25) * cos(a), (r + 1.25) * sin(a)), 0.55, 6) for a in A])
    brow = (circle((0, 0), r + 3.3, 64) - circle((0, 0), r + 2.4, 64)) ^ poly([(0, 0), (40 * cos(0.42), 40 * sin(0.42)), (0, 60), (-40 * cos(0.42), 40 * sin(0.42))])
    return _insert(op, g, [], [(circle((0, 0), r + 2.5, 64) - op, 0.6), (circle((0, 0), r + 0.8, 56) - op, 1.2), (dg - op, 1.2), (nt, 1.6), (brow, 1.4)], top=r + 3.3, bottom=-r - 2.5)


def glass_block(h=88.0, W=13.8, n=3, b=3.0, j=0.75):
    """The stair's tall light: chunky blocks of pale glass in silver joints. Every fourth joint is wide, and each
    column's wide joints stand a block higher than its neighbour's, so that they climb with the stair behind.
    (panel, blocks, their crowns, [frame outlines with their heights], half the height it takes)"""
    w = n * b + (n - 1) * j
    cs, hi = [], []
    for c in range(n):
        x = -w / 2 + c * (b + j)
        v = (c - 3) * (b + j)
        k = 0
        while v < h:
            a, e = max(v, 0.6), min(v + b, h - 0.6)
            if e - a > 1.4:
                cs.append(rrect(x, a, x + b, e, 0.5)), hi.append(rrect(x + 0.55, a + 0.55, x + b - 0.55, e - 0.55, 0.3))
            k += 1
            v += b + j + (1.1 if k % 4 == 0 else 0.0)
    op = rrect(-w / 2 - 0.45, 0, w / 2 + 0.45, h, 0.8)
    f = rrect(-W / 2, -1.8, W / 2, h + 1.8, 1.6)
    fr = [(f - op, 1.4), (f - off(f, -0.8), 2.0), (off(op, 0.8) - op, 1.8)]
    for k in range(3):
        fr += [(rect(-W / 2 + 0.9 * k, h + 1.7 + 1.4 * k, W / 2 - 0.9 * k, h + 3.2 + 1.4 * k), 2.0 - 0.4 * k), (rect(-W / 2 + 0.9 * k, -3.2 - 1.4 * k, W / 2 - 0.9 * k, -1.7 - 1.4 * k), 2.0 - 0.4 * k)]
    return rrect(-w / 2 - 1.0, -0.8, w / 2 + 1.0, h + 0.8, 0.6), cs_union(cs), cs_union(hi), fr


def window_bridge(w=11.0, h=10.6, screen=False):
    """The bridge's raked lights; the middle one has its clear-view screen, the spinning disc that throws off spray."""
    op = rrect(-w / 2, 0, w / 2, h, 1.6)
    g = off(op, -0.75)
    c = (0.0, h * 0.5)
    a = [(rect(-0.42, -1, 0.42, h + 1) ^ g, -0.8)] if not screen else [(((circle(c, 3.6, 40) - circle(c, 2.7, 40)) + rect(-w, c[1] - 0.42, w, c[1] + 0.42)) - circle(c, 2.7, 40) + circle(c, 0.8, 12) + (rect(-0.4, c[1], 0.4, c[1] + 3)) ^ g, -0.8)]
    f = rrect(-w / 2 - 1.3, -1.4, w / 2 + 1.3, h + 1.4, 1.8)
    return _insert(op, g, a, [(f - op, 0.6), (rrect(-w / 2 - 1.3, h + 0.4, w / 2 + 1.3, h + 1.4, 0.4), 1.6), ((op.offset(0.55, RND, 2.0, 16) - op) ^ f, 1.0)], top=h + 1.4, bottom=-1.4)


# ================================================================== the doors
def _leaves(op, u=0.0):
    return op - rect(u - 0.25, -1, u + 0.25, 99)


def door_front(w=15.6, h=25.0):
    """The front door: a pair of varnished leaves, three portholes down each, half a ship's wheel for the fan in the
    round head, a ring handle split between the leaves, the sea running along the foot."""
    r = w / 2
    vs = h - r
    op = rect(-r, 0, r, vs) + (circle((0, vs), r, 72) ^ rect(-r, vs - 0.01, r, h))
    P = [(s * 4.4, v) for s in (-1, 1) for v in (6.6, 10.6, 14.6)]
    head = circle((0, vs + 0.6), r - 1.2, 72) ^ rect(-r, vs + 0.6, r, h)
    g = cs_union([circle(p, 1.25, 24) for p in P] + [head - circle((0, vs + 0.6), 2.0, 32)])
    A = np.radians((30.0, 60.0, 90.0, 120.0, 150.0))
    c = (0.0, vs + 0.6)
    wh = cs_union([bar((c[0] + 1.6 * cos(a), c[1] + 1.6 * sin(a)), (c[0] + 7.0 * cos(a), c[1] + 7.0 * sin(a)), 0.8) for a in A]) + ((circle(c, 5.0, 48) - circle(c, 4.2, 48)) ^ rect(-9, c[1], 9, 99))
    seam = rect(-0.25, -1, 0.25, vs - 0.2)
    rims = cs_union([circle(p, 1.95, 28) - circle(p, 1.25, 24) for p in P])
    hd = circle((0, 10.6), 2.7, 36) - circle((0, 10.6), 1.75, 32)
    wv = cs_union([line([(u, 2.0 + 1.35 * k + 0.5 * sin(2 * pi * u / 5.2 + (pi if k % 2 else 0))) for u in np.linspace(-r, r, 40)], 0.7) for k in range(2)]) ^ off(op, -0.8)
    mid = rect(-r, vs - 0.6, r, vs + 0.6) ^ op
    over = [(wh ^ off(op, -0.7), -0.2), (circle(c, 1.9, 28) ^ rect(-9, c[1] - 0.6, 9, 99), 0.0), (mid, 0.0), (wv - seam, -0.2), (rims, 0.0), (hd - seam, 0.4)]
    frs = [(soft(op, 2.6) - op, 0.6), (soft(op, 2.6) - soft(op, 1.8), 1.4), (soft(op, 1.1) - op, 1.2)]
    frs = [(a ^ rect(-99, 0, 99, 99), t) for a, t in frs]
    sp = _insert(op, g, over, frs, top=h + 2.6, bottom=0.0)
    return sp


def door_plain(w=9.0, h=22.6, k=0):
    """The working doors: k = 0 the galley's, a porthole over louvres; 1 the sun room's, glass behind long bars."""
    op = rrect(-w / 2, 0, w / 2, h, 1.8) + rect(-w / 2, 0, w / 2, h / 2)
    if k == 0:
        g = circle((0, h - 5.6), 2.2, 28)
        art = [(cs_union([rect(-w / 2 + 1.5, v, w / 2 - 1.5, v + 0.8) for v in np.arange(2.4, 10.8, 1.6)]), -0.2), (circle((0, h - 5.6), 3.0, 32) - g, 0.0), (rect(w / 2 - 1.7, 12.0, w / 2 - 0.9, 14.2), 0.2)]
    else:
        g = off(op, -1.3) - rect(-w, -1, w, 4.2)
        art = [(cs_union([rect(u - 0.42, 3, u + 0.42, h) for u in (-1.4, 1.4)] + [rect(-w, v, w, v + 0.8) for v in (h - 6.0, h - 4.2)]) ^ g, -0.6), (rect(-w / 2 + 1.4, 1.2, w / 2 - 1.4, 3.0), -0.2)]
    f = op.offset(1.6, RND, 2.0, 24) ^ rect(-99, 0, 99, 99)
    return _insert(op, g, art, [(f - op, 0.6), ((op.offset(0.6, RND, 2.0, 24) - op) ^ rect(-99, 0, 99, 99), 1.2)], top=h + 1.6, bottom=0.0)


def door_garage(w=20.0, h=23.4):
    """The boat house doors: a pair of leaves with a row of portholes and one long wave across them, strapped like hatches."""
    op = rect(-w / 2, 0, w / 2, h - 4) + rrect(-w / 2, 0, w / 2, h, 3.4)
    c = [(s * u, h - 6.0) for s in (-1, 1) for u in (2.8, 7.0)]
    g = cs_union([circle(p, 1.45, 24) for p in c])
    rim = cs_union([circle(p, 2.05, 28) for p in c]) - g
    seam = rect(-0.25, -1, 0.25, h)
    wv = cs_union([line([(u, v + 1.3 * sin(2 * pi * u / 10.0)) for u in np.linspace(-w / 2, w / 2, 50)], 0.9) for v in (10.2, 12.2)])
    bd = cs_union([rect(-w / 2 + 1.2 + 2.05 * k, 1.4, -w / 2 + 2.4 + 2.05 * k, 7.8) for k in range(9)])
    fl = off(op, -0.9)
    f = op.offset(1.8, RND, 2.0, 32) ^ rect(-99, 0, 99, 99)
    return _insert(op, g, [((bd ^ fl) - seam, -0.2), ((wv ^ fl) - seam, 0.0), (rim, 0.0), (rect(-1.4, 8.6, -0.7, 14.2) + rect(0.7, 8.6, 1.4, 14.2), 0.4)],
                   [(f - op, 0.6), ((op.offset(0.7, RND, 2.0, 24) - op) ^ rect(-99, 0, 99, 99), 1.2), (rrect(-w / 2 - 1.8, h + 1.0, w / 2 + 1.8, h + 2.6, 0.7), 1.6)], top=h + 2.6, bottom=0.0)


# ================================================================== the front: dolphins over a breaking sea
def dolphin(L=15.0, a0=-62.0, a1=58.0, side=1):
    """A leaping dolphin, its back an arc from ``a0`` to ``a1`` degrees (tail to snout), facing +u. (whole, the back's
    darker cape, eye)"""
    th = math.radians(a1 - a0)
    R = L / th
    P = lambda t, w=0.0: np.array([(R + w) * sin(math.radians(a0) + th * t), (R + w) * cos(math.radians(a0) + th * t)])
    hw = lambda t: L * np.interp(t, (0, .10, .25, .42, .58, .72, .82, .885, .93, 1.0), (.026, .033, .062, .098, .118, .110, .088, .050, .030, .020))
    up = lambda t: hw(t) * (1.12 if t > 0.84 and t < 0.9 else 1.0)
    ts = np.linspace(0, 1, 44)
    body = poly([P(t, up(t)) for t in ts] + [P(t, -hw(t)) for t in ts[::-1]])
    q = L / 15.0
    fin = blob([P(.60, hw(.6) * .6), P(.545, hw(.55) + 1.0 * q), P(.47, hw(.47) + 2.35 * q), P(.445, hw(.45) + 1.7 * q), P(.44, hw(.44) * .7)], 5)
    flip = blob([P(.745, -hw(.745) * .5), P(.70, -hw(.70) - 1.2 * q), P(.615, -hw(.62) - 2.5 * q), P(.60, -hw(.6) - 1.7 * q), P(.645, -hw(.645) * .5)], 5)
    fl = blob([P(.05, .5 * q), P(-.05, 1.6 * q), P(-.16, 2.6 * q), P(-.17, 1.3 * q), P(-.10, 0), P(-.17, -1.3 * q), P(-.16, -2.6 * q), P(-.05, -1.6 * q), P(.05, -.5 * q)], 5)
    cape = poly([P(t, up(t)) for t in ts[4:41]] + [P(t, hw(t) * (0.18 + 0.5 * abs(t - 0.62) ** 1.0)) for t in ts[4:41][::-1]])
    eye = circle(P(.855, 0.10 * hw(.855)), 0.42 * max(q, 0.8), 10)
    return body + fin + flip + fl, cape + fin, eye


PORT = dict(W=31.4, top=54.0, r=15.7)


def portal(H=54.0, W=31.4):
    """The front's great panel, from the deck to over the first floor's roof: (outline, blue relief low, relief high).
    The door stands at u = 0, v = 0; the sun comes up behind the round head."""
    r = W / 2
    out = rect(-r, 0, r, H - r) + (circle((0, H - r), r, 96) ^ rect(-r, H - r - 0.01, r, H + 1))
    c = (0.0, H - r - 0.6)
    fld = off(out, -1.3)
    low, high = [], []
    # the sun and its rays
    sun = circle(c, 4.2, 48)
    rays = cs_union([poly([(c[0] + a * cos(t - e), c[1] + a * sin(t - e)) for a, e in ((5.6, .055), (40, .062))] + [(c[0] + a * cos(t + e), c[1] + a * sin(t + e)) for a, e in ((40, .062), (5.6, .055))]) for t in np.radians(np.arange(0, 181, 15.0))])
    sea_v = 33.2
    # two rows of breakers rolling in from both sides
    def surf(v, p, h, u1):
        half = cs_union([breaker(p, h).translate((-u1 + p * k, v)) for k in range(-1, int(u1 / p))]) + rect(-40, v - 9, 0.01, v + 0.6)
        half = half ^ rect(-40, -99, 0.01, 999)
        return half + half.mirror((1.0, 0.0))
    front = surf(sea_v - 0.8, 6.4, 5.0, 12.8 + 6.4 * 0.5)
    d, cape, eye = dolphin(15.0, -72.0, 66.0)
    T = lambda q: q.rotate(13.0).translate((-7.7, 34.4))
    dl, cp, ey = T(d), T(cape), T(eye)
    dd = dl + dl.mirror((1.0, 0.0))
    cc = cp + cp.mirror((1.0, 0.0))
    ee = ey + ey.mirror((1.0, 0.0))
    gap = soft(dd, 0.7, 16)
    sea = (front - rect(-99, -99, 99, sea_v - 2.2)) ^ fld
    low.append((rays ^ fld ^ rect(-99, sea_v + 5.2, 99, 999)) - gap - soft(sun, 0.7))
    low.append(sun - gap)
    low.append(sea)
    high.append((dd - ee) ^ fld)
    high.append(sun - gap)
    hi2 = (cc - ee) ^ fld
    # kelp and bubbles up both sides of the door
    k = []
    for u0, ph in ((-13.6, 0.0), (-11.6, 2.2)):
        pts = [(u0 + 0.55 * sin(v / 2.6 + ph), v) for v in np.linspace(1.2, 25.0 if ph == 0 else 19.0, 40)]
        k.append(line(pts, 0.8))
        for i, v in enumerate(np.arange(3.4, 23.6 if ph == 0 else 17.6, 2.9)):
            s = -1 if (i % 2) else 1
            x = u0 + 0.55 * sin(v / 2.6 + ph)
            if (ph == 0 and s > 0) or (ph != 0 and s < 0):
                s = -s if v > 18 else s
            k.append(blob([(x, v - 0.3), (x + s * 0.9, v + 0.5), (x + s * 1.35, v + 2.2), (x + s * 0.4, v + 1.5)], 4))
    kelp = cs_union(k) + cs_union([circle((-12.4 + a, b), e, 14) for a, b, e in ((0.6, 27.6, 0.8), (-1.0, 26.6, 0.55), (-0.2, 21.6, 0.6))])
    kelp = kelp + kelp.mirror((1.0, 0.0))
    low.append(kelp ^ fld)
    rim = out - off(out, -0.8)
    return out, cs_union(low) + rim, cs_union(high), hi2


def canopy(r=13.4, slot=(22.0, 2.0)):
    """The canopy over the door, a half round in three tiers with a rolled edge, a tongue behind for the panel's slot.
    Local: u along, w out, z up from its underside."""
    half = lambda q, y=0.0: circle((0, 0), q, 96).scale((1.0, 0.86)) ^ rect(-99, y, 99, 99)
    m = many([slab(half(r - 0.4), 0.0, 0.2), slab(half(r), 0.199, 1.4), slab(half(r - 0.4), 1.399, 1.8)])
    m = m + slab(half(r - 1.9), 1.7, 2.8) + slab(half(r - 2.3), 2.79, 3.2) + slab(half(r - 3.8), 3.1, 4.2) + slab(half(r - 4.2), 4.19, 4.6)
    m = m - many([slab(half(q) - half(q - 0.5), 4.2, 9) for q in (r - 5.6, r - 7.0)])
    return m + box([-slot[0] / 2 + 0.15, -1.4, 0.0], [slot[0] / 2 - 0.15, 0.5, slot[1]])


def steps(r=13.0, n=3, h=2.6, run=3.2):
    """Three curved steps up the hull's side; their back is flat."""
    return many([slab(circle((0, 0), r - run * k, 96).scale((1.0, 0.82)) ^ rect(-99, 0, 99, 99), 0 if k == 0 else h * k - 0.01, h * (k + 1) - 0.4) + slab(circle((0, 0), r - run * k + 0.35, 96).scale((1.0, 0.82)) ^ rect(-99, 0, 99, 99), h * (k + 1) - 0.41, h * (k + 1)) for k in range(n)])


# ================================================================== rails, printed flat
def rail(L, h=8.4, kind="pipe", foot=3.0, ends=(True, True)):
    """A length of ship's rail, flat on the bed: a full-length foot for the slot, stanchions, pipes, and something
    between them that ties it all together. Returns (outline low, raised lines)."""
    n = max(2, int(round(L / 9.0)))
    us = np.linspace(0.6, L - 0.6, n + 1)
    a = [rect(0, 0, L, foot), rect(0, h - 1.2, L, h)] + [rect(u - 0.6, 0, u + 0.6, h) for u in us]
    hi = [rect(0, h - 1.2, L, h)] + [rect(u - 0.6, foot, u + 0.6, h) for u in us]
    v0, v1 = foot, h - 1.2
    if kind == "pipe":
        a += [rect(0, v0 + (v1 - v0) * t - 0.6, L, v0 + (v1 - v0) * t + 0.6) for t in (0.5,)]
    elif kind == "swell":
        a += [line([(u, (v0 + v1) / 2 + (v1 - v0) / 2 * 0.86 * sin(pi * n * (u - 0.6) / (L - 1.2))) for u in np.linspace(0.3, L - 0.3, 24 * n)], 1.2)]
    else:
        for p, q in zip(us, us[1:]):
            m = ((p + q) / 2, (v0 + v1) / 2)
            a += [line([(p, v0), (q, v1)], 1.1), line([(p, v1), (q, v0)], 1.1), circle(m, 1.5, 16)]
    return cs_union(a) ^ rect(0, 0, L, h), cs_union(hi)


def rail_solid(L, t=1.2, over=0.4, rings=(), **kw):
    """The rail as a solid; ``rings`` = the middles of the discs that life rings are glued to."""
    a, b = rail(L, **kw)
    d = cs_union([circle(c, 3.0, 28) for c in rings]) if rings else M().project()
    return ext(a + d, 0, t) + ext(b + d, 0, t + over)


# ================================================================== the bridge on the stair tower
def ngon_cs(n, a, a0=0.0):
    """A regular outline by its apothem, one side facing ``a0`` degrees."""
    r = a / cos(pi / n)
    return poly([(r * cos(math.radians(a0) + pi * (2 * k + 1) / n), r * sin(math.radians(a0) + pi * (2 * k + 1) / n)) for k in range(n)])


def mast(H=33.0, W=24.0):
    """The mast, dressed overall: pole, yard and two stays in one flat frame, a string of flags along each stay, a
    solid pennant at the truck. (low, flags)"""
    pole = poly([(-1.3, 0), (1.3, 0), (0.8, H - 1.0), (-0.8, H - 1.0)]) + circle((0, H - 1.0), 1.3, 16)
    foot = rect(-W / 2, 0, W / 2, 2.4)
    st, fl = [], []
    top, s = np.array([0.0, H - 2.6]), 3.5
    for sg in (-1, 1):
        bot = np.array([sg * (W / 2 - 0.7), 1.9])
        st.append(bar(tuple(top), tuple(bot), 1.5))
        d = (bot - top) / np.hypot(*(bot - top))
        for i in range(5):
            p = top + d * (6.2 + 4.55 * i)
            q = poly([p, p + d * s, p + d * s + np.array([-sg * 3.0, -0.5]), p + np.array([-sg * 3.0, -0.5])] if i % 2 == 0 else [p, p + d * s, p + d * s / 2 + np.array([-sg * 3.6, -0.4])])
            fl.append(q.offset(0.15, RND, 2.0, 12))
    yard = rrect(-8.6, H * 0.60, 8.6, H * 0.60 + 1.3, 0.6) + poly([(-2.6, H * 0.6), (2.6, H * 0.6), (0.8, H * 0.6 - 2.6), (-0.8, H * 0.6 - 2.6)])
    return cs_union([pole, foot, yard] + st + fl), cs_union(fl)


def binnacle():
    return M.revolve(poly([(0, 0), (3.2, 0), (3.2, 0.8), (2.0, 1.2), (1.5, 1.9), (1.4, 3.6), (2.1, 4.4), (2.1, 5.2), (1.5, 6.2), (0.7, 6.9), (0, 7.1)]), 24)


# ================================================================== funnel, cowls, boat
def raked(a, b, z0, z1, rake, grow=0.0, n=72):
    """A slice of an oval funnel, raked aft by ``rake`` mm a mm."""
    o = lambda z: [((a + grow) * cos(t) + rake * z, (b + grow) * sin(t), z) for t in np.linspace(0, 2 * pi, n, endpoint=False)]
    return M.hull_points(o(z0) + o(z1))


FUN = dict(a=11.5, b=7.6, rake=0.20, z=(0.0, 17.0, 24.0, 35.0))


def funnel():
    """The chimney, a liner's funnel in three pieces that stack on their lips: (lower, band, top)."""
    a, b, r, z = FUN["a"], FUN["b"], FUN["rake"], FUN["z"]
    def hoop(v, h=1.2, p=0.6):
        return raked(a, b, v, v + p, r, 0) + many([raked(a, b, v + 0.2 * k, v + 0.2 * (k + 1), r, 0.2 * (k + 1)) for k in range(3)]) + raked(a, b, v + 0.6, v + h, r, p)
    lo = raked(a, b, 0, z[1], r) + many([raked(a, b, 0.2 * k, 0.2 * (k + 1), r, 1.0 - 0.2 * k) for k in range(5)]) + hoop(5.6, 0.9, 0.4) + hoop(11.6, 0.9, 0.4)
    # the steam pipe and its whistle up the fore side
    pipe = M.hull_points([(-a - 0.5 + r * v + 1.1 * cos(t), 1.1 * sin(t), v) for v in (0.0, z[1]) for t in np.linspace(0, 2 * pi, 16, endpoint=False)])
    rung = many([raked(a, b, v, v + 0.8, r, 0.7) ^ box([-99, -b - 9, 0], [99, -b + 1.2, 99]) ^ box([r * v - 1.6, -99, 0], [r * v + 1.6, 99, 99]) for v in np.arange(2.0, z[1] - 1, 1.8)])
    lip = lambda v: raked(a, b, v - 0.01, v + 1.6, r, -2.2) - raked(a, b, v - 1, v + 3, r, -3.8)
    hole = lambda v0, v1: raked(a, b, v0 - 0.01, v1, r, -2.0)
    lo = lo + pipe + rung + lip(z[1]) - raked(a, b, -0.01, z[1] - 3.0, r, -2.6)
    band = raked(a, b, z[1], z[2], r) + hoop(z[1] + 0.0, 1.2, 0.4) + hoop(z[2] - 1.2, 1.2, 0.4)
    band = (band ^ box([-99, -99, z[1]], [99, 99, z[2]])) + lip(z[2]) - hole(z[1], z[1] + 1.8)
    top = raked(a, b, z[2], z[3], r) + hoop(z[3] - 2.6, 1.6, 0.8) - hole(z[2], z[2] + 1.8) - raked(a, b, z[3] - 5.0, z[3] + 1, r, -1.6)
    top = top + raked(3.2, 3.2, z[3] - 5.2, z[3] - 0.6, 0).translate([r * z[3] - 4.0, 0, 0]) + raked(2.4, 2.4, z[3] - 5.2, z[3] - 0.6, 0).translate([r * z[3] + 3.6, 0, 0])
    return lo, band, top


def tube(path, rs, n=28):
    """A round pipe along a path, one radius a point."""
    P = np.asarray(path, float)
    T = np.gradient(P, axis=0)
    T = T / np.linalg.norm(T, axis=1)[:, None]
    disc = []
    for p, t, r in zip(P, T, rs):
        e1 = np.array([0, 1.0, 0])
        e2 = np.cross(t, e1)
        disc.append(np.array([p + r * (cos(a) * e1 + sin(a) * e2) for a in np.linspace(0, 2 * pi, n, endpoint=False)]))
    e = 0.03
    return many([M.hull_points(np.vstack([a - e * t0, b + e * t1])) for a, b, t0, t1 in zip(disc, disc[1:], T, T[1:])]), P[-1], T[-1]


def cowl(r=2.1, h=6.6, R=4.0):
    """A cowl ventilator: a stem on a collar, bent over into a bell mouth that faces the wind (-x). (body, mouth, its frame)"""
    A = np.radians(np.linspace(0, 58, 9))
    path = [(0, 0, 0), (0, 0, h * 0.5)] + [(-R * (1 - cos(a)), 0, h + R * sin(a)) for a in A]
    rs = [r, r] + [r + 2.1 * (a / A[-1]) ** 1.3 for a in A]
    end = np.array(path[-1])
    t = np.array([-sin(A[-1]), 0, cos(A[-1])])
    path.append(tuple(end + t * 1.0)), rs.append(rs[-1] + 0.15)
    body, e, _ = tube(path, rs)
    body = body + M.cylinder(0.8, r + 2.9, r + 2.9, 32) + M.cylinder(1.8, r + 1.9, r, 32).translate([0, 0, 0.79]) + M.cylinder(0.8, r + 0.35, r + 0.35, 32).translate([0, 0, h * 0.55])
    F = frame(e, [0, 1.0, 0], np.cross(t, [0, 1.0, 0]), t)
    if np.linalg.det(F[:, :3]) < 0:
        F = frame(e, [0, -1.0, 0], np.cross(t, [0, 1.0, 0]), t)
    q = rs[-1]
    lip = ext(circle((0, 0), q, 40), -0.8, 0.0).transform(F)                       # (filled in under the bell, so that it stands on the stem)
    b = lip.bounding_box()
    body = body + (lip + M.cylinder(0.4, r, r, 32).translate([0, 0, max(1.6, b[2] - (-b[0] - r) - 0.4)])).hull()
    body = body - ext(circle((0, 0), q - 0.8, 32), -1.4, 1.0).transform(F)
    mouth = ext(circle((0, 0), q - 0.95, 32), 0.0, 0.8) + ext(circle((0, 0), q - 0.95, 32) - circle((0, 0), q - 1.9, 28), 0.0, 1.2) + ext(circle((0, 0), 0.9, 16), 0, 1.2)
    G = F.copy()
    G[:, 3] = G[:, 3] - F[:, 2] * 1.4
    return body, mouth, G


def dinghy(L=33.0, B=12.0, H=6.4):
    """The ship's boat, keel up as it prints: (hull keel down, canvas cover, chocks)."""
    st = np.linspace(-1, 1, 21)
    sec = []
    for t in st:
        w = B / 2 * max(0.05, (1 - abs(t) ** 2.4)) ** 0.62 if t < 0 else B / 2 * max(0.10, 1 - abs(t) ** 3.2) ** 0.6 * (1 - 0.18 * t)
        k = H * (0.02 + 0.55 * max(0.0, abs(t) - 0.55) ** 1.6 / 0.28)
        x = t * L / 2
        kz = min(k, H - 0.8)
        sec.append([(x, y * w, max(kz, H - (H - kz) * (1 - abs(y) ** 2.0) ** 0.62) if abs(y) < 1 else H) for y in (-1, -.92, -.75, -.5, -.25, 0, .25, .5, .75, .92, 1)])
    hull = many([M.hull_points(np.vstack([a, b])) for a, b in zip(sec, sec[1:])])
    rubs = many([slab(hull.slice(z).offset(0.45, RND, 2.0, 24), z, z + 0.7) for z in (H - 0.8, H - 3.0)])
    keel = box([-L * 0.36, -0.5, -0.5], [L * 0.36, 0.5, 2.0])
    hull = hull + rubs + keel
    pl = hull.slice(H - 0.3).offset(-0.35, RND, 2.0, 24)
    cov = many([slab(pl.offset(-0.42 * k, RND, 2.0, 24), 0.2 * k, 0.2 * (k + 1) + 0.001) for k in range(11)])
    cov = cov + (many([box([x - 0.45, -B, 0], [x + 0.45, B, 5]) for x in np.linspace(-L * 0.36, L * 0.36, 6)]) ^ many([slab(pl.offset(0.25 - 0.42 * k, RND, 2.0, 24), 0.2 * k, 0.2 * (k + 1) + 0.001) for k in range(12)]))
    q = 2.4
    ch = many([box([x - 1.1, -5.2, 0], [x + 1.1, 5.2, 3.8 + q]) for x in (-L * 0.24, L * 0.24)]) + box([-L * 0.24, -1.6, 0], [L * 0.24, 1.6, 1.0])
    ch = ch - hull.translate([0, 0, q])
    return hull, cov, ch, q


# ================================================================== the garden and the decks' furniture
def anchor(h=22.0, w=1.7):
    """A stockless anchor's outline, its foot at v = 0."""
    k = h / 22.0
    sh = bar((0, 2.0 * k), (0, 17.4 * k), w)
    ring = circle((0, 19.4 * k), 2.6 * k, 28) - circle((0, 19.4 * k), 1.35 * k, 20)
    st = bar((-5.0 * k, 15.0 * k), (5.0 * k, 15.0 * k), w * 0.86) + cs_union([circle((s * 5.4 * k, 15.0 * k), 1.15 * k, 16) for s in (-1, 1)])
    arc = line([(9.0 * k * sin(a), 9.6 * k - 8.8 * k * cos(a)) for a in np.linspace(-1.15, 1.15, 25)], w)
    fl = cs_union([poly([(s * 6.0 * k, 5.6 * k), (s * 10.6 * k, 4.6 * k), (s * 8.9 * k, 10.4 * k)]) for s in (-1, 1)])
    return cs_union([sh, ring, st, arc, fl, circle((0, 0.9 * k), 1.3 * k, 12)])


def deck_chair(w=5.4):
    """A steamer chair, on its side: slatted seat, long back, foot rest."""
    seat = line(spline([(0.2, 3.0), (4.6, 3.2), (8.0, 3.4), (10.0, 5.6), (12.4, 9.4)], 6, False), 1.6)
    legs = bar((1.2, 3.0), (0.75, 0.75), 1.5) + bar((8.4, 3.6), (10.4, 0.75), 1.5) + bar((8.6, 3.2), (6.4, 0.75), 1.5) + bar((0.4, 0.75), (10.6, 0.75), 1.5) + bar((5.6, 3.4), (7.0, 6.2), 1.1) + bar((6.8, 6.2), (10.6, 6.4), 1.2)
    m = ext(seat + legs, 0, w)
    c = spline([(0.2, 3.0), (4.6, 3.2), (8.0, 3.4), (10.0, 5.6), (12.4, 9.4)], 6, False)
    g = []
    for i in range(2, len(c) - 1, 2):
        d = c[i + 1] - c[i - 1]
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        g.append(bar(tuple(c[i] + n * 0.45), tuple(c[i] + n * 1.4), 0.45))
    return m - ext(cs_union(g), -1, w + 1)


def parasol(r=10.5, h=4.6, n=8):
    """A striped parasol: two crossed sets of four gores that lock over each other, and the pole with its table.
    (gores below, gores above, pole)"""
    P = [(r * cos(2 * pi * (k + 0.5) / n), r * sin(2 * pi * (k + 0.5) / n)) for k in range(n)]
    dome = many([M.hull_points([(x * q, y * q, z) for q, z in ((1.0, 0.0), (1.0, 0.8), (0.62, 0.8 + (h - 0.8) * 0.56), (0.20, h)) for x, y in P])])
    A = cs_union([poly([(0, 0), tuple(1.3 * np.array(P[k])), tuple(1.3 * np.array(P[(k + 1) % n]))]) for k in range(0, n, 2)])
    hub = 3.4
    core = M.cylinder(1.6, hub, hub, 32) + M.cylinder(2.2, hub, 1.2, 32).translate([0, 0, 1.6])          # (the red hub, a cone on a drum)
    over = M.cylinder(1.6, hub + 0.1, hub + 0.1, 32).translate([0, 0, -0.01]) + M.cylinder(2.3, hub + 0.1, 1.2, 32).translate([0, 0, 1.59])
    drum = slab(circle((0, 0), hub, 32), -1, 99)
    lo = ((dome ^ slab(off(A, -0.05), -1, 99)) - drum) + (dome ^ core)
    hi = (dome ^ (slab(off(rect(-99, -99, 99, 99) - A, -0.05), -1, 99) + drum)) - over
    knob = M.revolve(poly([(0, h - 0.5), (1.3, h - 0.5), (1.3, h + 0.5), (0.5, h + 1.4), (0, h + 1.5)]), 16)
    lo = lo - M.cylinder(1.3, 1.95, 1.95, 24).translate([0, 0, -0.01])
    H = 21.0
    pole = M.revolve(poly([(0, 0), (5.4, 0), (5.4, 0.8), (3.4, 1.4), (2.1, 2.8), (1.9, 5.8), (4.6, 8.6), (4.6, 9.8), (1.8, 9.8), (1.8, H + 1.2), (0, H + 1.2)]), 32)
    return lo, hi + knob - over, pole, H


def agave(r=8.0, seed=0, n=(9, 7, 4)):
    """An agave: three whorls of thick leaves, none of them flatter than 45 degrees."""
    out = [M.cylinder(1.6, 2.4, 1.9, 16)]
    for w, (m, el, L) in enumerate(zip(n, (47, 62, 80), (1.0, 1.05, 1.0))):
        for k in range(m):
            a = 2 * pi * (k + 0.5 * (w % 2)) / m + 0.25 * sin(7.1 * k + seed + w)
            e = math.radians(el + 4 * sin(3.3 * k + seed))
            d = np.array([cos(a) * cos(e), sin(a) * cos(e), sin(e)])
            s = np.array([-sin(a), cos(a), 0.0])
            up = np.cross(d, s)
            up = up if up[2] > 0 else -up
            Q = r * L * (1 + 0.08 * sin(5 * k + w))
            pts = []
            for t, hw, th in ((0.0, 0.8, 0.7), (0.45, 1.25, 0.7), (0.8, 0.75, 0.55), (1.0, 0.4, 0.4)):
                c = d * Q * t + np.array([0, 0, 0.6])
                pts += [c + s * hw, c - s * hw, c + up * th, c - up * th * 0.9]
            out.append(M.hull_points(np.array(pts)))
    return many(out).trim_by_plane([0, 0, 1.0], 0.0)


def tub(r=4.6, h=6.6):
    """A tub like a ship's bucket, hooped, on a saucer. The plant grows out of it."""
    return M.revolve(poly([(0, 0), (r + 0.8, 0), (r + 0.8, 0.8), (r - 0.4, 1.0), (r - 0.7, 1.4), (r - 0.4, 1.4), (r - 0.2, 2.2), (r - 0.5, 2.6), (r - 0.2, h - 1.4), (r + 0.3, h - 1.0), (r + 0.3, h - 0.2), (r, h), (0, h)]), 36)


def bollard(h=7.6, slots=(0.0, 180.0)):
    b = M.revolve(poly([(0, 0), (2.7, 0), (2.7, 0.8), (1.9, 1.6), (1.9, h - 3.0), (2.8, h - 2.1), (2.8, h - 1.1), (1.6, h - 0.2), (0, h)]), 28)
    for a in slots:
        b = b - box([0.7, -0.8, -1], [9, 0.8, h - 3.0]).rotate([0, 0, a])
    return b


def chain(L, h=4.4, foot=1.6):
    """A length of mooring chain hung between two posts, over a kerb, filled in solid beneath so that it prints
    upright with them: (the web, the links to stand proud of it on both sides)."""
    f = lambda u: foot - 0.3 + (h - foot - 0.6) * abs(2 * u / L - 1) ** 1.8 + 0.9
    n = int(round(L / 2.9))
    top = [(u, f(u) + 0.35) for u in np.linspace(0, L, 33)]
    web = poly([(0, 0), (L, 0)] + top[::-1])
    us = np.linspace(1.4, L - 1.4, n + 1)
    lk, eye = [], []
    for k, (u, v) in enumerate(zip(us, us[1:])):
        p, q = np.array([u - 0.35, f(u)]), np.array([v + 0.35, f(v)])
        d = (q - p) / np.hypot(*(q - p))
        if k % 2 == 0:
            lk.append(bar(tuple(p + d * 0.5), tuple(q - d * 0.5), 2.1, 12)), eye.append(bar(tuple(p + d * 0.9), tuple(q - d * 0.9), 0.7, 8))
        else:
            lk.append(bar(tuple(p), tuple(q), 1.0))
    return web, cs_union(lk), cs_union(eye)


def mooring(P, h=7.6, z=0.0):
    """Mooring posts at the points ``P`` and the chain between them, all one piece, as it stands."""
    P = [np.array(p, float) for p in P]
    m = [bollard(h, ()).translate([p[0], p[1], z]) for p in P]
    for p, q in zip(P, P[1:]):
        L = float(np.hypot(*(q - p)))
        d = (q - p) / L
        F = np.array([[d[0], 0, d[1], p[0]], [d[1], 0, -d[0], p[1]], [0, 1.0, 0, z]])
        web, lk, eye = chain(L)
        c = ext(web, -0.7, 0.7) + ext(lk.offset(-0.2), -1.4, 1.4) + ext(lk, -1.2, 1.2) + ext(rect(0, 0, L, 1.4), -1.2, 1.2)
        m.append((c - ext(eye, 0.7, 9) - ext(eye, -9, -0.7)).transform(F))
    return many(m)


def capstan():
    b = M.revolve(poly([(0, 0), (3.8, 0), (3.8, 0.8), (2.6, 1.2), (1.9, 1.8), (1.5, 2.8), (2.3, 4.0), (2.5, 4.6), (2.0, 5.2), (0, 5.4)]), 28)
    return b + many([box([0, -0.4, 0], [2.3, 0.4, 3.6]).rotate([0, 0, 45 * k]) for k in range(8)]) ^ M.cylinder(9, 2.8, 2.8, 28)


def bitts():
    p = M.revolve(poly([(0, 0), (1.4, 0), (1.2, 0.6), (1.2, 2.6), (1.7, 3.2), (1.7, 3.8), (1.1, 4.3), (0, 4.4)]), 20)
    return slab(corners(rect(-4.6, -2.5, 4.6, 2.5), 1.2), 0, 0.8) + p.translate([-2.0, 0, 0.6]) + p.translate([2.0, 0, 0.6])


def diving_tower(w=6.4):
    """The springboards: one swept concrete side, two boards at two heights, steps up the back; printed on its side."""
    s = poly(np.vstack([spline([(0, 0), (12.6, 0)], 2, False), spline([(12.6, 0), (9.6, 1.6), (8.2, 5.0), (8.6, 8.2), (12.0, 9.2)], 6, False), [(21.0, 9.2), (21.0, 10.6), (9.0, 11.0)],
                        spline([(9.0, 11.0), (7.2, 13.0), (7.4, 16.0), (9.4, 17.2)], 6, False), [(18.0, 17.2), (18.0, 18.6), (5.4, 18.6), (4.4, 17.8)]]))
    st = cs_union([rect(-1.0 + 1.1 * k, 0, 6.0, 2.6 * (k + 1)) for k in range(5)]) ^ rect(-2, 0, 7.4, 18.6)
    cs = s + st + poly([(3.2, 0), (7.6, 0), (7.6, 18.6), (4.4, 18.0)])
    port = circle((5.6, 14.0), 1.3, 24)
    return ext(cs, 0, w) - ext(port, -1, w + 1) - ext(port.offset(0.8, RND, 2.0, 24), w - 0.6, w + 1)


def rose(r, n=8):
    """A compass rose: long points and short, each half shaded by a gap down its middle; a ring round it. (raised)"""
    c = (0.0, 0.0)
    lo = cs_union([tri(c, 45 + 90 * k, r * 0.62, r * 0.36) for k in range(4)])
    hi = cs_union([tri(c, 90 * k, r, r * 0.40) for k in range(4)])
    m = (lo - soft(hi, 0.45, 12)) + hi
    m = m - cs_union([bar((0, 0), (r * 0.8 * cos(a), r * 0.8 * sin(a)), 0.42) for a in np.radians(np.arange(0, 360, 45))]) + circle(c, r * 0.13, 16)
    return m + ((circle(c, r * 0.80, 56) - circle(c, r * 0.80 - 0.8, 56)) - soft(hi + lo, 0.5, 12))


def mosaic(cs, p=2.0, gap=0.42, seed=0):
    """Break a shape into little tiles."""
    b = cs.bounds()
    g = [rect(b[0], v, b[2], v + gap) for v in np.arange(b[1] + 0.7, b[3], p)] + [rect(u, b[1], u + gap, b[3]) for u in np.arange(b[0] + 0.7, b[2], p)]
    return cs_union([c for c in (cs - cs_union(g)).decompose() if c.area() > 0.5])


LETTERS = {"W": (1.25, [[(0, 1), (0.24, 0), (0.5, 0.8), (0.76, 0), (1, 1)]]), "I": (0.0, [[(0, 0), (0, 1)]]), "N": (0.85, [[(0, 0), (0, 1), (1, 0), (1, 1)]]),
           "D": (0.82, [[(0, 0), (0, 1), (0.5, 1), (0.88, 0.8), (1, 0.5), (0.88, 0.2), (0.5, 0), (0, 0)]]), "A": (0.95, [[(0, 0), (0.5, 1), (1, 0)], [(0.2, 0.3), (0.8, 0.3)]]),
           "R": (0.78, [[(0, 0), (0, 1), (0.7, 1), (1, 0.86), (1, 0.62), (0.7, 0.48), (0, 0.48)], [(0.5, 0.48), (1, 0)]])}


def ship_text(t, cap, s=0.8, gap=1.3, lean=0.18):
    """A line of raked letters, centred on u = 0, standing on v = 0."""
    out, x, h = [], 0.0, cap - s
    for ch in t:
        k, st = LETTERS[ch]
        w = k * h
        out += [line([(x + s / 2 + a * w + lean * b * h, s / 2 + b * h) for a, b in q], s) for q in st]
        x += w + s + gap
    return cs_union(out).translate((-(x - gap) / 2 - lean * h / 2, 0.0))


def board_text(t, L, h, cap):
    """A ship's name board: (outline, raised letters and border)."""
    b = rrect(0, 0, L, h, h * 0.42)
    return b, ship_text(t, cap).translate((L / 2, h / 2 - cap / 2)) + (b - off(b, -0.7))


def bower(s=7.6):
    """A bow anchor housed on its plate, for the hull: (plate, anchor)."""
    b = rrect(-s / 2 - 0.9, 0, s / 2 + 0.9, s + 0.6, 1.6)
    a = bar((0, 1.6), (0, s - 0.9), 1.1) + (circle((0, s - 1.2), 1.25, 20) - circle((0, s - 1.2), 0.5, 12)) + line([(3.3 * sin(t), 4.2 - 3.1 * cos(t)) for t in np.linspace(-1.35, 1.35, 21)], 1.05)
    return b, a + cs_union([poly([(q * 2.3, 3.0), (q * 4.0, 3.2), (q * 3.1, 5.2)]) for q in (-1, 1)])


def seahorse(h=15.0):
    """A sea horse, tail curled: (body, fin and rings to cut, eye), standing on v = 0."""
    k = h / 15.0
    C = spline([(1.0, 11.6), (0.1, 12.6), (-0.8, 11.6), (-0.9, 10.2), (0.1, 8.6), (0.9, 7.2), (0.7, 5.4), (-0.3, 4.0), (-1.1, 2.8), (-0.9, 1.5), (0.3, 1.0), (1.2, 1.7), (1.0, 2.7), (0.35, 2.75)], 10, False)
    t = np.linspace(0, 1, len(C))
    wd = np.interp(t, [0, .08, .16, .26, .38, .48, .60, .72, .86, 1.0], [2.0, 2.5, 2.0, 1.9, 3.1, 3.5, 2.3, 1.5, 1.15, 0.9])
    b = cs_union([(circle(tuple(p), w / 2, 20) + circle(tuple(q), v / 2, 20)).hull() for p, q, w, v in zip(C, C[1:], wd, wd[1:])])
    b = b + poly([(1.4, 12.3), (3.9, 11.2), (4.3, 11.5), (4.3, 10.4), (3.7, 10.3), (1.2, 10.7)]).offset(0.15, JoinType.Round)
    b = b + poly([(-0.9, 13.0), (-1.6, 14.8), (-0.5, 14.1), (0.1, 15.0), (0.6, 14.0), (1.5, 14.2), (1.0, 13.0)])
    fin = poly([(-0.9, 9.0), (-3.0, 9.4), (-2.6, 8.4), (-3.4, 7.8), (-2.5, 7.1), (-2.8, 6.2), (-0.6, 6.2)])
    n = [bar((-0.4, 8.9 - 1.15 * i), (2.9, 8.4 - 1.15 * i), 0.45) for i in range(4)]
    return tuple(q.scale((k, k)) for q in (b + fin, cs_union(n), circle((1.0, 12.2), 0.42, 12)))
