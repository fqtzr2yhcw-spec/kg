"""The storybook cottage's own ornament (The Thistledown, building 124): nothing here is straight and nothing is
shared with another building.

- ``Roof``: a gable whose ridge sags and wanders and whose slopes swoop out to wavy, rolled eaves, laid in wandering
  courses of split shingles with ragged butts, a rodded ridge on top (hazel rods crossed over a cut skirt, as on thatch).
  It is made to be cut where the slope flattens: a steep hollow top that prints upright, and eaves with a flat soffit
  that print on it. The course line runs level at the cut, so the joint is a course butt.
- ``plaster_wall``: a ring of wall with rounded corners in rough trowelled plaster; ``plaster_face`` the same on a gable.
- ``stones``: field stones on a back plate that push out through holes in the plaster from inside the wall.
- ``Timber`` work: crooked boughs with knots and shakes, one frame to a gable, let into the plaster.
- eaves: a carved beam with ivy over it (two colours) under a row of toadstool corbels (caps one colour, gills and stems
  another, printed cap-down); the joint: snail-shell joist ends under a crooked log.
- windows: ``casement_bough`` (two boughs meeting over crazy diamond leads), ``casement_toadstool`` (stems for jambs, a
  drooping cap for a hood), ``light_leaf`` (the attic lights); ``door_storybook``.
- the garden: moat stones, crooked paving, shrubs, thistles, twig rails, lantern piers.

Everything is worked out in millimetres at 1:87.1 for a 0.4 mm nozzle at 0.2 mm layers.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M, Mesh
from scipy import ndimage

from .core import circle, cs_union, poly, rect, slab, union
from .ornament import bezier, ext

MIT, RND = JoinType.Miter, JoinType.Round


# ------------------------------------------------------------------ helpers
class Noise:
    """Smooth random surface: n(u, v) in about -1..1, one bump to a unit."""

    def __init__(self, seed, n=61):
        g = np.random.default_rng(seed).uniform(-1.0, 1.0, (n, n))
        self.c, self.n = ndimage.spline_filter(g, mode="grid-wrap"), n

    def __call__(self, u, v=0.0):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        if u.ndim == 0:
            return float(self(u[None], v[None])[0])
        return ndimage.map_coordinates(self.c, [np.mod(u, self.n), np.mod(v, self.n)], order=3, mode="grid-wrap", prefilter=False)


def rnd(i, j, seed):
    """Repeatable random numbers 0..1 for integer cells."""
    h = (np.asarray(i).astype(np.int64) * 374761393 + np.asarray(j).astype(np.int64) * 668265263 + seed * 2147483647) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def sheet(top, bot, wrap=False):
    """A closed solid between two (nu, nv, 3) grids of points; ``wrap``: the u direction closes on itself."""
    nu, nv = top.shape[:2]
    V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)]).astype(np.float32)
    N = nu * nv
    I, J = np.meshgrid(np.arange(nu if wrap else nu - 1), np.arange(nv - 1), indexing="ij")
    I, J = I.ravel(), J.ravel()
    I2 = (I + 1) % nu
    a, b, c, d = I * nv + J, I2 * nv + J, I2 * nv + J + 1, I * nv + J + 1
    F = [np.c_[a, b, c], np.c_[a, c, d], np.c_[a, c, b] + N, np.c_[a, d, c] + N]

    def side(p, q):                                            # the edge p -> q of the top, walled down to the bottom
        F.append(np.c_[q, p, p + N])
        F.append(np.c_[q, p + N, q + N])
    i = np.arange(nu if wrap else nu - 1)
    i2 = (i + 1) % nu
    side(i * nv, i2 * nv)
    side(i2 * nv + nv - 1, i * nv + nv - 1)
    if not wrap:
        j = np.arange(nv - 1)
        side((nu - 1) * nv + j, (nu - 1) * nv + j + 1)
        side(j + 1, j)
    T = np.concatenate(F).astype(np.uint32)
    m = M(Mesh(V, T))
    if m.is_empty() or m.volume() < 0:
        m = M(Mesh(V, T[:, ::-1].copy()))
    if m.is_empty():
        raise ValueError(f"sheet: {m.status()}")
    return m


def normals(P):
    """Unit normals of a (nu, nv, 3) grid."""
    du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1)
    n = np.cross(du, dv)
    return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)


def spline(pts, n=10, closed=False):
    """A smooth curve through the points (Catmull-Rom)."""
    P = np.asarray(pts, float)
    out = []
    m = len(P)
    for i in range(m if closed else m - 1):
        if closed:
            a, b, c, d = P[i - 1], P[i], P[(i + 1) % m], P[(i + 2) % m]
        else:
            b, c = P[i], P[i + 1]
            a = P[i - 1] if i else 2 * b - c
            d = P[i + 2] if i + 2 < m else 2 * c - b
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed:
        out.append(P[-1:])
    return np.concatenate(out)


def blob(pts, n=12):
    return poly(spline(pts, n, closed=True))


def bough(pts, w0, w1=None, seed=0, wob=0.12, n=10, knots=0, ends="round"):
    """The outline of a crooked bough through ``pts``, tapering from ``w0`` to ``w1`` wide, its edges uneven."""
    w1 = w0 if w1 is None else w1
    P = spline(pts, n)
    d = np.gradient(P, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    N = np.c_[-d[:, 1], d[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    nz = Noise(900 + seed)
    w = np.linspace(w0, w1, len(P)) / 2 if s[-1] == 0 else np.interp(s, [0, s[-1]], [w0 / 2, w1 / 2])
    wl = w * (1 + wob * nz(s / 3.2, 1.3) * 1.6)
    wr = w * (1 + wob * nz(s / 3.2, 9.7) * 1.6)
    # (a fan of quads, unioned: a tight bend never turns the outline inside out)
    L, R = P + N * wl[:, None], P - N * wr[:, None]
    cs = [poly([L[i], R[i], R[i + 1], L[i + 1]]) for i in range(len(P) - 1) if np.linalg.norm(P[i + 1] - P[i]) > 1e-6]
    cs = [c for c in cs if not c.is_empty()]
    dots = [circle(P[i], min(wl[i], wr[i]) * 0.98, 14) for i in range(0 if ends == "round" else 1, len(P) - (0 if ends == "round" else 1))]
    rng = np.random.default_rng(seed)
    for _ in range(knots):
        i = rng.integers(len(P) // 6, max(len(P) // 6 + 1, 5 * len(P) // 6))
        sg = rng.choice([-1, 1])
        dots.append(circle(P[i] + sg * N[i] * w[i] * 0.55, w[i] * 0.85, 16))
    return cs_union(cs + dots)


def pillow(cs, w0, h, inset=0.9, n=4):
    """A cushion: ``cs`` drawn in over ``n`` terraces to ``h`` above w0, rounded like a worn stone."""
    out = []
    for k in range(n):
        z0, z1 = h * k / n, h * (k + 1) / n
        t = 1 - math.sqrt(max(0.0, 1 - ((k + 0.5) / n) ** 2))
        c = cs.offset(-inset * t, RND, 2.0, 16)
        if c.is_empty() or c.area() < 0.25:
            break
        out.append(ext(c, w0 + z0 - (0.0 if k == 0 else 0.02), w0 + z1))
    return union(out)


def lump(rng, r, squash=0.72, n=9):
    """A field stone's outline about the origin."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + rng.uniform(-0.2, 0.2, n)
    rr = r * (1 + rng.uniform(-0.16, 0.16, n))
    turn = rng.uniform(-0.35, 0.35)
    p = np.c_[rr * np.cos(a) * 1.12, rr * np.sin(a) * squash]
    c, s = math.cos(turn), math.sin(turn)
    return poly(spline(p @ np.array([[c, s], [-s, c]]), 4, closed=True))


# ------------------------------------------------------------------ the roof
class Roof:
    """One sagging gable. axis: the ridge's direction. (b0, b1): the walls' outer faces across it; eaves: the soffits' heights at
    b0 and b1; zr: the ridge at its ends before the sag. ``over``: the eaves' reach; ``rake``: the gable ends' reach."""

    TH = 2.4                                                   # the shell, square to the slope

    def __init__(self, axis, a0, a1, b0, b1, soffits, zr, ridge=0.5, sag=8.0, twist=2.0, over=(8.0, 8.0), rake=(6.0, 6.0), power=(2.0, 2.0),
                 wave=1.6, cut=None, pitch=2.3, seed=1, edge=2.6, slope_in=0.85, lift=0.0):
        self.axis, self.a0, self.a1, self.b0, self.b1 = axis, a0, a1, b0, b1
        self.zs, self.zr0, self.ridge, self.sag, self.twist = soffits, zr, ridge, sag, twist
        self.over, self.rake, self.p, self.wave, self.cut, self.pitch, self.seed, self.edge = over, rake, power, wave, cut, pitch, seed, edge
        self.slope_in, self.lift = slope_in, lift
        self.nz = [Noise(seed * 10 + k) for k in range(5)]

    # -- the surface: side 0 falls to b0, side 1 to b1; q = 0 at the ridge, 1 at the eave's nominal edge
    def br(self, a):
        u = (np.asarray(a, float) - self.a0) / (self.a1 - self.a0)
        return self.b0 + (self.b1 - self.b0) * self.ridge + self.twist * np.sin(u * math.pi * 1.3) + 0.6 * self.nz[0](np.asarray(a) / 17.0, 3.1)

    def zr(self, a):
        u = np.clip((np.asarray(a, float) - self.a0) / (self.a1 - self.a0), -0.15, 1.15)
        return self.zr0 - self.sag * (1 - (2 * u - 1) ** 2) + self.lift * (u - 0.5) + 0.7 * self.nz[0](np.asarray(a) / 13.0, 7.7)

    def wav(self, side, a):
        """How far the eave's lower lip rises above the flat soffit (0..wave)."""
        n = 0.5 + 0.62 * self.nz[1](np.asarray(a, float) / 19.0, 5.0 + 9 * side)
        return self.wave * np.clip(n, 0.0, 1.0)

    def reach(self, side, a):
        """Plan distance ridge -> eave edge (its edge wanders)."""
        b = self.b0 - self.over[0] if side == 0 else self.b1 + self.over[1]
        return np.abs(b - self.br(a)) + 0.9 * self.nz[2](np.asarray(a, float) / 15.0, 2.0 + 9 * side)

    def ze(self, side, a):
        return self.zs[side] + self.edge + self.wav(side, a)

    def zq(self, side, a, q):
        q = np.clip(q, 0.0, 1.0)
        return self.ze(side, a) + (self.zr(a) - self.ze(side, a)) * (1 - q) ** self.p[side]

    def slope(self, side, a, q):
        return self.p[side] * (self.zr(a) - self.ze(side, a)) / self.reach(side, a) * (1 - np.clip(q, 0, 1)) ** (self.p[side] - 1)

    def q_at_slope(self, side, a, s):
        k = s * self.reach(side, a) / (self.p[side] * (self.zr(a) - self.ze(side, a)))
        return 1 - np.clip(k, 0, 1) ** (1 / (self.p[side] - 1))

    def z(self, x, y):
        a, b = (x, y) if self.axis == "x" else (y, x)
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        br = self.br(a)
        lo = b < br
        q0, q1 = (br - b) / self.reach(0, a), (b - br) / self.reach(1, a)
        return np.where(lo, self.zq(0, a, q0), self.zq(1, a, q1))

    def xyz(self, a, b, z):
        return np.stack([a, b, z], -1) if self.axis == "x" else np.stack([b, a, z], -1)

    def _q_samples(self, side, ds):
        a = 0.5 * (self.a0 + self.a1)
        q = np.linspace(0, 1, 600)
        P = np.c_[q * self.reach(side, a), self.zq(side, a, q)]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        return np.interp(np.linspace(0, s[-1], int(s[-1] / ds)), s, q)

    def _texture(self, side, da, ds):
        """The slope as a skin of shingles: the grid of points, its normals, the depth of the texture."""
        a = np.linspace(self.a0 - self.rake[0], self.a1 + self.rake[1], int((self.a1 - self.a0 + sum(self.rake)) / da))
        q = self._q_samples(side, ds)
        A, Q = np.meshgrid(a, q, indexing="ij")
        sg = -1 if side == 0 else 1
        Z = self.zq(side, A, Q)
        P = self.xyz(A, self.br(A) + sg * Q * self.reach(side, A), Z)
        n = normals(P)
        n = np.where(n[..., 2:] < 0, -n, n)
        seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
        s = np.concatenate([np.cumsum(seg[:, ::-1], axis=1)[:, ::-1], np.zeros((len(a), 1))], axis=1)       # up the slope from the eave
        if self.cut is not None:                                # the course line that runs level at the cut
            ss = np.array([np.interp(self.cut, Z[i, ::-1], s[i, ::-1]) for i in range(len(a))])[:, None]
        else:
            ss = np.zeros((len(a), 1))
        far = np.clip(np.abs(s - ss) / 9.0, 0, 1) if self.cut is not None else np.clip(s / 7.0, 0, 1)
        far = far * far * (3 - 2 * far)
        wander = 1.75 * self.nz[3](A / 21.0 + 4 * side, s / 26.0) + 0.45 * self.nz[4](A / 8.0 + 7 * side, s / 15.0)
        c = (s - ss) / self.pitch + wander * far
        d = shingles(A, c, self.seed * 7 + side)
        # the ridge: a cut skirt with two rods and a lattice of hazel laced over it
        r = s[:, :1] - s                                        # down the slope from the ridge
        skirt = 6.4 + 0.9 * np.sin(A * 2 * math.pi / 7.0 + 0.8 * self.nz[4](A / 9.0, 3.0)) + 0.5 * self.nz[4](A / 11.0, 8.0)
        on = r < skirt
        rod = np.zeros_like(d)
        for r0 in (1.7, 4.9):
            rod = np.maximum(rod, 0.45 * np.clip(1.6 - np.abs(r - r0 - 0.25 * self.nz[4](A / 6.0, r0)) / 0.32, 0, 1))
        for sgn in (-1, 1):
            f = (A + sgn * (r - 3.3) * 1.05) / 4.6
            x = np.abs(f - np.round(f)) * 4.6 * 0.69
            rod = np.maximum(rod, 0.45 * np.clip(1.6 - x / 0.32, 0, 1) * ((r > 1.7) & (r < 4.9)))
        d = np.where(on, 0.75 + rod, d)
        return P, n, d

    def solid(self, da=0.36, ds=0.3):
        """Everything under the shingled surface, down to z = 0."""
        out = [self._core(0.45)]
        for side in (0, 1):
            P, n, d = self._texture(side, da, ds)
            out.append(sheet(P + n * d[..., None], P - n * 1.2))
        # the roll along the ridge
        a = np.linspace(self.a0 - self.rake[0], self.a1 + self.rake[1], 60)
        th = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        r = 1.35 * (1 + 0.10 * np.sin(a * 2.1))
        Z = self.zr(a)
        top = np.stack([self.xyz(a, self.br(a) + r * math.cos(t), Z - 0.1 + r * math.sin(t)) for t in th], 0)
        mid = np.repeat(self.xyz(a, self.br(a), Z - 0.1)[None], len(th), 0)
        ring = [M.hull_points(np.concatenate([top[:, i], top[:, i + 1]])) for i in range(len(a) - 1)]
        out += ring
        m = union(out)
        lo, hi = self.a0 - self.rake[0], self.a1 + self.rake[1]
        m = m ^ self._range(lo + 0.02, hi - 0.02)
        return m

    def _range(self, lo, hi, big=400.0):
        c = M.cube([hi - lo, 2 * big, 2 * big]) if self.axis == "x" else M.cube([2 * big, hi - lo, 2 * big])
        return c.translate([lo, -big, -big] if self.axis == "x" else [-big, lo, -big])

    def _grid(self, f0, f1, zf, na=70, nb=90, lo=None, hi=None):
        """The solid from z = 0 up to zf(a, b) between b = f0(a) and f1(a) (a graph)."""
        lo = self.a0 - self.rake[0] if lo is None else lo
        hi = self.a1 + self.rake[1] if hi is None else hi
        a = np.linspace(lo, hi, na)
        B0, B1, Br = f0(a), f1(a), self.br(a)
        t = np.linspace(0, 1, nb // 2) ** 1.0
        b = np.concatenate([B0[:, None] + (Br - B0)[:, None] * t[None], Br[:, None] + (B1 - Br)[:, None] * t[None, 1:]], 1)
        A = np.repeat(a[:, None], b.shape[1], 1)
        Z = np.maximum(zf(A, b), 0.05)
        return sheet(self.xyz(A, b, Z), self.xyz(A, b, np.zeros_like(Z)))

    def _core(self, d):
        def zf(A, b):
            z = self.z(*((A, b) if self.axis == "x" else (b, A)))
            br = self.br(A)
            side = (b > br)
            q = np.abs(b - br) / np.where(side, self.reach(1, A), self.reach(0, A))
            s = np.where(side, self.slope(1, A, q), self.slope(0, A, q))
            return z - d * np.sqrt(1 + s * s)
        return self._grid(lambda a: self.br(a) - self.reach(0, a) + d, lambda a: self.br(a) + self.reach(1, a) - d, zf)

    def inside(self, gap=0.0, lo=None, hi=None):
        """The hollow under the shell (less ``gap`` all round), from z = 0 up: what a wall under the roof may fill."""
        th = self.TH + gap

        def zf(A, b):
            z = self.z(*((A, b) if self.axis == "x" else (b, A)))
            br = self.br(A)
            side = (b > br)
            q = np.abs(b - br) / np.where(side, self.reach(1, A), self.reach(0, A))
            s = np.where(side, self.slope(1, A, q), self.slope(0, A, q))
            return z - th * np.sqrt(1 + s * s)

        def edge(side):
            sg = -1 if side == 0 else 1
            return lambda a: self.br(a) + sg * (self.q_at_slope(side, a, self.slope_in) * self.reach(side, a) - gap)
        return self._grid(edge(0), edge(1), zf, lo=lo, hi=hi)

    def soffit(self, side):
        """The eave's underside: flat at the soffit, its lip rising in waves at 45 degrees to the edge (cut this away)."""
        a = np.linspace(self.a0 - self.rake[0] - 1, self.a1 + self.rake[1] + 1, 160)
        sg = -1 if side == 0 else 1
        E = self.br(a) + sg * self.reach(side, a)
        w = self.wav(side, a)
        zs = self.zs[side]
        b = np.stack([E + sg * 3.0, E, E - sg * np.maximum(w, 0.01), E - sg * 60.0], 1)
        z = np.stack([zs + w + 3.0, zs + w, np.full_like(w, zs), np.full_like(w, zs)], 1)
        A = np.repeat(a[:, None], 4, 1)
        return sheet(self.xyz(A, b, z), self.xyz(A, b, np.zeros_like(z) - 1.0))


def shingles(A, c, seed, w=3.1, dmax=0.62, joint=0.42):
    """Depth of a skin of split shingles: A along the slope (mm), c the course coordinate (whole numbers are the course lines),
    each shingle its own width and its butt out of line with its neighbours'."""
    def course(k):
        f = A / w + 0.5 * (k % 2) + 0.37 * rnd(k, 3, seed) + 5000
        i = np.floor(f)
        j0 = 0.5 * rnd(i, k, seed + 1)
        i = np.where(f - i < j0, i - 1, i)
        lo = i + 0.5 * rnd(i, k, seed + 1)
        hi = i + 1 + 0.5 * rnd(i + 1, k, seed + 1)
        edge = np.minimum(f - lo, hi - f) * w
        drop = 0.42 * rnd(i, k, seed + 2) * (k != 0)           # (the course on the cut is laid level)
        lift = 0.16 * (rnd(i, k, seed + 5) - 0.5)
        return edge, drop, lift
    k = np.floor(c)
    f = c - k
    edge, drop, lift = course(k)
    under = f < drop                                           # below this shingle's butt: the course under it shows
    e2, _, l2 = course(k - 1)
    edge, lift, f = np.where(under, e2, edge), np.where(under, l2, lift), np.where(under, f + 1, f)
    d = dmax * (1 - 0.72 * f) + lift
    return np.maximum(d - joint * np.clip(1.5 - edge / 0.22, 0, 1), 0.02)


def hat(c, r, zs, h, lean=(9.0, -3.0), wave=1.4, pitch=2.2, seed=5, edge=2.4, tip=0.9, seat=14.45):
    """The witch's hat: a leaning, flaring cone of shingles, its brim's lip wavy; the solid down to z = zs (flat), and the
    hollow inside. Returns (solid, hollow, tip point)."""
    per = 2 * math.pi
    ph = np.linspace(0, per, 460, endpoint=False)

    def loop(k):                                                # noise that closes on itself round the brim
        nz = Noise(seed + k)
        return lambda p, v: nz(10 + 1.3 * np.cos(p), 20 + v + 1.3 * np.sin(p))
    n0, n1, n2 = loop(0), loop(1), loop(2)

    def surf2(PH, k):
        rr = (r + 0.8 * n1(PH, 2.0)) * (1 - k) ** 1.62 + tip * (k ** 0.5)
        lip = wave * np.clip(0.5 + 0.8 * n0(PH, 4.0), 0, 1)
        return np.stack([c[0] + rr * np.cos(PH) + lean[0] * k ** 2.2, c[1] + rr * np.sin(PH) + lean[1] * k ** 2,
                         zs + edge + lip * (1 - k) + (h - edge) * k], -1), lip
    kk = np.linspace(0, 1, 500)
    Pm, _ = surf2(np.zeros(500), kk)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pm, axis=0), axis=1))]
    k = np.interp(np.arange(0, s[-1], 0.3), s, kk)
    PH, K = np.meshgrid(ph, k, indexing="ij")
    P, lip = surf2(PH, K)
    n = normals(np.concatenate([P[-1:], P, P[:1]], 0))[1:-1]
    out_ = P - np.stack([c[0] + lean[0] * K ** 2.2, c[1] + lean[1] * K ** 2, P[..., 2]], -1)
    n = np.where((n * out_).sum(-1, keepdims=True) < 0, -n, n)
    S = np.interp(K, kk, s)
    cc = S / pitch + (1.1 * n2(PH, 3.0) + 0.5 * n1(PH * 1.0, 9.0)) * np.clip(S / 6, 0, 1)
    # shingles of even width: fewer to a course as the cone narrows
    rad = np.maximum(np.linalg.norm(out_[..., :2], axis=-1), 0.3)
    course = np.floor(cc)
    cnt = np.maximum(4, np.round(2 * math.pi * np.maximum(np.interp(course * pitch, s, (r * (1 - kk) ** 1.62 + tip)), 0.6) / 3.0))
    f = PH / per * cnt + 0.5 * (course % 2)
    i = np.floor(f)
    edge_ = np.minimum(f - i, i + 1 - f) * per * rad / cnt
    drop = 0.4 * rnd(np.mod(i, cnt), course, seed)
    ff = cc - course
    d = 0.6 * (1 - 0.72 * np.where(ff < drop, 1.0, ff)) + 0.14 * (rnd(np.mod(i, cnt), course, seed + 3) - 0.5)
    d = np.maximum(d - 0.4 * np.clip(1.5 - edge_ / 0.22, 0, 1), 0.02) * np.clip((1 - K) / 0.06, 0.15, 1)
    top = P + n * d[..., None]
    # one closed skin over rings of the core: hulls of successive (smooth) rings, so the leaning cone is solid
    th = ph[::10]
    zz = np.linspace(0, 1, 60)
    rings = []
    for z_ in zz:
        q, _ = surf2(th, np.full_like(th, z_))
        cx, cy = c[0] + lean[0] * z_ ** 2.2, c[1] + lean[1] * z_ ** 2
        q[:, 0], q[:, 1] = cx + (q[:, 0] - cx) * 0.97, cy + (q[:, 1] - cy) * 0.97
        rings.append(q)
    solid = [M.hull_points(np.concatenate([rings[j], rings[j + 1]])) for j in range(len(rings) - 1)]
    brim = rings[0].copy()
    brim[:, 2] = zs
    solid.append(M.hull_points(np.concatenate([brim, rings[0]])))
    solid.append(sheet(top, P - n * np.minimum(0.9, 0.45 * rad)[..., None], wrap=True))
    m = union(solid)
    # the lip: 45 degrees up from the flat soffit in waves
    R0 = r + 0.8 * n1(ph, 2.0)
    lp = wave * np.clip(0.5 + 0.8 * n0(ph, 4.0), 0, 1)
    ring = []
    for dr, dz in ((3.0, lp + 3.0), (0.4, lp + 0.4), (-np.maximum(lp, 0.02), 0 * lp)):
        ring.append(np.stack([c[0] + (R0 + dr) * np.cos(ph), c[1] + (R0 + dr) * np.sin(ph), zs + dz], -1))
    T = np.stack(ring, 1)
    B = T.copy()
    B[..., 2] = zs - 3.0
    m = m.trim_by_plane([0, 0, 1.0], zs) - sheet(T, B, wrap=True)
    hol = []
    for z_ in np.linspace(0, 0.72, 30):
        rr = max(0.4, min(seat, r * (1 - z_) ** 1.62 * 0.985 - 2.6))
        hol.append(np.stack([c[0] + lean[0] * z_ ** 2.2 + rr * np.cos(th), c[1] + lean[1] * z_ ** 2 + rr * np.sin(th),
                             np.full_like(th, zs - 0.5 if z_ == 0 else zs + (h - edge) * z_ - 0.4)], -1))
    hollow = union([M.hull_points(np.concatenate([hol[j], hol[j + 1]])) for j in range(len(hol) - 1)])
    return m, hollow, np.array([c[0] + lean[0], c[1] + lean[1], zs + h])


# ------------------------------------------------------------------ plaster and field stones
def plaster_depth(u, v, seed, foot=None):
    """Rough trowelled plaster: hollows and bellies a hand wide, crossed by the curved ridges a trowel leaves; ``foot``: the
    height where the wall swells out to the ground."""
    n = [Noise(seed * 31 + k) for k in range(3)]
    d = 0.34 + 0.24 * n[0](u / 6.5, v / 5.0)
    t = 2.6 * n[1](u / 13.0 + 0.35 * n[0](u / 9.0, v / 9.0), v / 10.0)
    d = d + 0.17 * np.exp(-((t - np.round(t)) / 0.13) ** 2)
    if foot is not None:
        d = d + 0.55 * np.exp(-np.maximum(v - foot, 0) / 4.5)
    return np.clip(d, 0.08, 1.05)


def ring_points(cs, step=0.6, r=1.7):
    """The outline resampled every ``step`` with its corners rounded to ``r``: points and outward normals."""
    c = cs.offset(-r, MIT, 4.0).offset(r, RND, 2.0, 48).offset(r, MIT, 4.0).offset(-r, RND, 2.0, 48)
    p = max(c.to_polygons(), key=lambda q: abs(poly(q).area()))
    p = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], int(s[-1] / step), endpoint=False)
    q = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
    e = np.roll(q, -1, 0) - np.roll(q, 1, 0)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    return t, q, np.c_[e[:, 1], -e[:, 0]]


def skin_ring(cs, z0, z1, depth, back=1.0, step=0.6, dz=0.4, r=1.7):
    """A skin round a plan outline: ``depth(s, z)`` proud of it, ``back`` into it."""
    t, q, n = ring_points(cs, step, r)
    z = np.linspace(z0, z1, max(2, int((z1 - z0) / dz) + 1))
    S, Z = np.meshgrid(t, z, indexing="ij")
    d = depth(S, Z)
    P = np.dstack([np.repeat(q[:, None, :], len(z), 1), Z])
    N = np.dstack([np.repeat(n[:, None, :], len(z), 1), np.zeros_like(Z)])
    return sheet(P + N * d[..., None], P - N * back, wrap=True)


def plaster_wall(cs, z0, z1, t=3.0, seed=1, foot=None):
    """A storey's wall ring: ``cs`` its outer outline."""
    core = slab(cs.offset(-0.35, MIT, 4.0) - cs.offset(-t, MIT, 4.0), z0, z1)
    return core + skin_ring(cs, z0, z1, lambda s, z: plaster_depth(s, z, seed, foot))


def plaster_face(f, u0, u1, v0, v1, region, t=3.0, seed=1):
    """A flat plastered wall on a facade: ``region`` (a solid in the world) trims it to its gable."""
    u = np.linspace(u0, u1, int((u1 - u0) / 0.6) + 1)
    v = np.linspace(v0, v1, int((v1 - v0) / 0.4) + 1)
    U, V = np.meshgrid(u, v, indexing="ij")
    d = plaster_depth(U, V, seed)
    m = sheet(np.dstack([U, V, d]), np.dstack([U, V, np.full_like(U, -t)]))
    return f.place(m) ^ region


def stones(where, seed=0, t=3.0, proud=1.2):
    """Field stones set in the plaster, on one plate behind the wall: ``where`` = [(u, v, r), ...]. Returns (part, holes) in
    the facade's frame: the stones push out through the holes from inside, and the plate glues to the wall's back."""
    rng = np.random.default_rng(seed)
    body, holes, back = [], [], []
    for (u, v, r) in where:
        c = lump(rng, r).translate((u, v))
        body.append(ext(c, -t - 0.2, 0.31))
        body.append(pillow(c, 0.3, proud - 0.3 + rng.uniform(-0.1, 0.25), inset=0.42 * r))
        holes.append(ext(c.offset(0.16, RND, 2.0, 24), -t - 0.5, 4.0))
        back.append(c.offset(1.5, RND, 2.0, 24))
    b = cs_union(back).offset(2.0, RND, 2.0, 24).offset(-2.0, RND, 2.0, 24)
    return union(body + [ext(b, -t - 1.65, -t - 0.05)]), union(holes)


def worley(u, v, seed, w, h):
    """Rubble: distance to the nearest joint (mm) and the stone's own random number, for stones about w x h."""
    cu, cv = np.floor(u / w), np.floor(v / h)
    F1, F2, ID = np.full(u.shape, 1e9), np.full(u.shape, 1e9), np.zeros(u.shape)
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1):
            i, j = cu + di, cv + dj
            pu = (i + 0.5 + 0.62 * (rnd(i, j, seed) - 0.5) + 0.5 * np.mod(j, 2) - 0.5) * w
            pv = (j + 0.5 + 0.5 * (rnd(i, j, seed + 1) - 0.5)) * h
            d = np.hypot((u - pu) / w, (v - pv) / h) * math.sqrt(w * h)
            k = d < F1
            F2 = np.where(k, F1, np.minimum(F2, d))
            ID = np.where(k, rnd(i, j, seed + 2), ID)
            F1 = np.where(k, d, F1)
    return (F2 - F1) * 0.5, ID


def rubble(u, v, seed, w=4.6, h=3.0, dmax=0.75):
    """Depth of rubble masonry: rounded field stones in raked joints."""
    e, k = worley(u, v, seed, w, h)
    f = np.clip((e - 0.18) / 0.75, 0, 1)
    return 0.03 + (dmax * (0.72 + 0.28 * k)) * np.sqrt(1 - (1 - f) ** 2)


def rubble_ring(cs, z0, z1, seed=2, t=3.0, batter=0.0, **kw):
    """A plinth of field stones: a ring ``t`` thick inside the outline, its top edge uneven to the eye only by its joints."""
    def dep(s, z):
        return rubble(s, z - z0, seed, **kw) + batter * (z1 - z) / (z1 - z0)
    return slab(cs.offset(-0.35, MIT, 4.0) - cs.offset(-t, MIT, 4.0), z0, z1) + skin_ring(cs, z0, z1, dep, r=1.2, step=0.45, dz=0.3)


def climb(seed, L=11.0, h=9.0, sense=1, t=1.5):
    """Plinth stones climbing a wall's corner (u from 0 along the wall, v up from the plinth's top): a pile that narrows as it
    rises, each stone standing on those below it. The outline of the pile and the solid (back on w = 0)."""
    rng = np.random.default_rng(seed)
    cs, sol, v = [], [], 0.0
    LL = L
    while v < h - 1.2 and LL > 2.4:
        u, hh = 0.0, rng.uniform(2.3, 3.1)
        while u < LL - 1.4:
            w = min(rng.uniform(2.6, 4.8), max(2.2, LL - u))
            c = rect(u + 0.25, v + (0.25 if v else -0.4), u + w - 0.25, v + hh - 0.05).offset(-0.75, RND, 2.0, 16).offset(0.75, RND, 2.0, 16)
            if not c.is_empty():
                cs.append(rect(u, -0.4, u + w, v + hh * 0.75))
                sol.append(pillow(c, 0.5, t - 0.5 + rng.uniform(-0.2, 0.2), inset=0.8))
                cs.append(c)
            u += w
        v += hh
        LL = min(LL - rng.uniform(1.6, 3.2), u - 1.0)
    o = cs_union(cs)
    m = union(sol) + ext(o, 0.0, 0.62)
    return (o, m) if sense > 0 else (o.mirror((1, 0)), m.mirror([1, 0, 0]))


# ------------------------------------------------------------------ crooked timbers
def frame_timbers(boughs, seed=0, d=1.6, let=0.8, pegs=()):
    """A gable's timbers as one piece, let ``let`` into the plaster and ``d`` proud of its face: ``boughs`` = [(points, w0, w1,
    knots), ...]. Returns (part, recess) in the facade's frame. Shakes run along the grain; trenails stand at the joints."""
    rng = np.random.default_rng(seed)
    cs = cs_union([bough(p, a, b, seed + 7 * i, knots=k) for i, (p, a, b, k) in enumerate(boughs)])
    cs = cs.offset(0.35, RND, 2.0, 24).offset(-0.35, RND, 2.0, 24)
    m = ext(cs, -let, d - 0.4) + ext(cs.offset(-0.3, RND, 2.0, 24), d - 0.41, d)
    cut = []
    for i, (p, a, b, _) in enumerate(boughs):
        P = spline(p, 12)
        k = 0
        while k < len(P) - 6:
            n = int(rng.integers(7, 14))
            off = rng.uniform(-0.18, 0.18) * a
            q = P[k + 1:k + n] + np.array([off * 0.4, off])
            if len(q) > 3 and a > 1.7:
                cut.append(bough(q, 0.5, 0.5, seed + k, wob=0.05, n=2))
            k += n + int(rng.integers(2, 6))
    if cut:
        m = m - ext(cs_union(cut), d - 0.35, d + 1)
    for (x, y) in pegs:
        m = m + ext(circle((x, y), 0.55, 14), d - 0.6, d + 0.3)
    return m, ext(cs.offset(0.15, RND, 2.0, 24), -let - 0.05, 6.0)


# ------------------------------------------------------------------ the eaves: ivy beam and toadstools; the joint: snails and a log
def _clean(cs, r=0.26):
    """Nothing thinner than two nozzle lines' worth: drop hairs, close pinholes."""
    return cs.offset(-r, RND, 2.0, 16).offset(2 * r, RND, 2.0, 16).offset(-r, RND, 2.0, 16)


def ivy_leaf(c, a, s=1.0):
    """An ivy leaf, its stalk at ``c``, pointing along angle a."""
    p = np.array([(0, 0), (-0.35, 0.95), (0.25, 0.85), (0.75, 1.15), (1.1, 0.55), (1.95, 0.0), (1.1, -0.55), (0.75, -1.15), (0.25, -0.85), (-0.35, -0.95)]) * s
    k, t = math.cos(a), math.sin(a)
    return poly(np.c_[c[0] + p[:, 0] * k - p[:, 1] * t, c[1] + p[:, 0] * t + p[:, 1] * k])


def ivy(L, h, seed=0, pitch=5.0, s=1.0):
    """A run of ivy along a beam 0..L, 0..h: the outline of stem and leaves; the leaves may hang past the beam's lower edge."""
    rng = np.random.default_rng(seed)
    n = max(2, int(round(L / pitch)))
    x = np.linspace(1.4, L - 1.4, 2 * n + 1)
    y = h * 0.56 + 0.15 * h * np.where(np.arange(2 * n + 1) % 2, 1, -1) * rng.uniform(0.6, 1.1, 2 * n + 1)
    pts = np.c_[x, y]
    out = [bough(pts, 0.75, 0.65, seed, wob=0.05, n=8)]
    for i in range(2 * n + 1):
        up = 1 if y[i] < h * 0.56 else -1
        out.append(ivy_leaf(pts[i] + (0.0, 0.1 * up), -up * rng.uniform(0.35, 1.1), s * rng.uniform(0.85, 1.12)))
    return _clean(cs_union(out) ^ rect(0, -0.75, L, h - 0.1), 0.2)


def eave_beam(L, h=3.0, seed=0, w=1.2, rel=1.0, s=1.0):
    """The carved beam under an eave (back on w = 0, v 0..h): hewn, uneven along its lower edge, ivy growing along its face.
    Prints on its back, lower than it is wide: timber to 1.6 mm, then the ivy's green (``change``)."""
    n = Noise(400 + seed)
    u = np.linspace(0, L, max(8, int(L / 1.5)))
    lo = 0.28 + 0.26 * n(u / 7.0, 1.0)
    cs = poly(np.r_[np.c_[u, np.maximum(lo, 0.0)], np.c_[u[::-1], np.full(len(u), h)]])
    lv = ivy(L, h, seed, s=s)
    return ext(cs + lv, 0.0, w - 0.4) + ext(cs.offset(-0.3, MIT, 4.0) + lv, w - 0.41, w) + ext(lv, w - 0.2, w + rel)


def toadstool(u, w, hc, s=1.0, lean=0.0):
    """One corbel in print pose (cap down on z = 0): (cap, stem) from the soffit; ``w`` the cap's centre off the wall."""
    def ring(c, r, z, n=22):
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)]
    r = 2.9 * s
    prof = [(0.55 * r, 0.0), (0.86 * r, 0.75), (r, 1.35), (0.97 * r, 1.8)]
    out = [M.hull_points(np.concatenate([ring((u, w), a, z), ring((u, w), b, zz)])) for (a, z), (b, zz) in zip(prof[:-1], prof[1:])]
    g = 1.8 + 0.75 * s
    out.append(M.hull_points(np.concatenate([ring((u, w), 0.93 * r, 1.79), ring((u, w), 1.25 * s, g)])))
    P = spline([(u, w, g - 0.5), (u + lean * 0.5, w * 0.72 + 0.35, (g + hc) / 2), (u + lean, 1.35, hc)], 6)
    R = np.interp(np.linspace(0, 1, len(P)), [0, 0.45, 1], [1.0 * max(s, 0.9), 0.95 * max(s, 0.9), 1.45 * max(s, 0.9)])
    for i in range(len(P) - 1):
        out.append(M.hull_points(np.concatenate([ring(P[i][:2], R[i], P[i][2], 14), ring(P[i + 1][:2], R[i + 1], P[i + 1][2], 14)])))
    return union(out)


def toadstools(L, hc=5.0, seed=0, pitch=9.5, s=1.0, dmax=6.6, ends=(True, True)):
    """A row of toadstools carrying an eave, 0..L along it, joined by a wavy board under the soffit (back on the wall, y = 0).
    In print pose: caps on the bed, one change of colour at 1.8 mm (caps, then gills and stems)."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(L / pitch)))
    m0 = pitch * 0.42
    c = np.linspace(m0, L - m0, n) + rng.uniform(-0.8, 0.8, n) * (n > 1)
    u = np.linspace(0, L, max(6, int(L / 1.2)))
    f = 2.3 + 0.45 * Noise(seed + 77)(u / 5.0, 2.0)
    out = [ext(poly(np.r_[np.c_[u, np.zeros(len(u))], np.c_[u[::-1], f[::-1]]]), 0.0, 1.4)]
    for i, x in enumerate(c):
        k = s * rng.uniform(0.9, 1.08)
        out.append(toadstool(x, min(3.05 * k + 0.35, dmax - 2.9 * k), hc, k, rng.uniform(-0.5, 0.5)))
        if i + 1 < n and (i + seed) % 2 == 0 and pitch > 8.4:             # a small one crowding between
            x2 = x + (c[i + 1] - x) * rng.uniform(0.47, 0.55)
            out.append(toadstool(x2, 2.05 * s, hc * 0.9, 0.56 * s, rng.uniform(-0.3, 0.3)))
    m = union(out)
    return m ^ M.cube([L, 40.0, hc]).translate([0, 0, 0])


HANG = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])      # print pose (u, w, down) -> facade frame (u, v, w)


def snails(L, h=3.4, seed=0, pitch=6.4):
    """The joint's course: joists' ends carved as snails, each on a board (back on w = 0, v 0..h). Change of colour at 1.6."""
    rng = np.random.default_rng(seed)
    n = Noise(500 + seed)
    u = np.linspace(0, L, max(8, int(L / 1.5)))
    lo = np.maximum(0.2 + 0.2 * n(u / 6.0, 1.0), 0)
    cs = poly(np.r_[np.c_[u, lo], np.c_[u[::-1], np.full(len(u), h)]])
    out = [ext(cs, 0.0, 1.2)]
    k = max(1, int(round(L / pitch)))
    for i in range(k):
        x = L * (i + 0.5) / k + rng.uniform(-0.4, 0.4)
        sg = 1 if (i + seed) % 3 else -1
        r = 1.45
        cy = h * 0.55
        sh = circle((x, cy), r, 28)
        a = np.linspace(0, 2 * math.pi * 1.35, 34)
        rr = np.interp(a, [0, a[-1]], [r - 0.28, 0.3])
        sp = bough(np.c_[x + sg * rr * np.cos(a), cy + rr * np.sin(a)][::3], 0.52, 0.5, i, wob=0.0, n=3)
        body = bough([(x - sg * 2.2, 0.55), (x, 0.62), (x + sg * 2.0, 0.75), (x + sg * 2.35, 1.55)], 0.75, 0.8, seed + i, wob=0.05, n=6)
        out += [ext((sh + body) ^ cs, 1.0, 1.9), ext(sp ^ cs, 1.8, 2.5), ext(circle((x, cy), 0.35, 10), 1.8, 2.5)]
    return union(out)


def log(L, h=3.2, seed=0, d=2.6):
    """The joint's beam: a crooked trunk with its bark off, knots and sawn stubs (back on w = 0, v 0..h)."""
    rng = np.random.default_rng(seed)
    n = max(3, int(L / 11.0))
    x = np.linspace(0.6, L - 0.6, n)
    y = h / 2 + rng.uniform(-0.28, 0.28, n)
    cs = bough(np.c_[x, y], h * 0.84, h * 0.92, seed, wob=0.10, n=9, knots=max(1, int(L / 14))) + \
        bough(np.c_[x, y], h * 0.8, h * 0.8, seed + 1, wob=0.05, n=9)
    cs = cs ^ rect(0, 0.0, L, h)
    m = pillow(cs, 0.0, d, inset=1.05, n=5)
    for k in range(max(1, int(L / 24))):
        px, py = L * (k + 0.5) / max(1, int(L / 24)) + rng.uniform(-3, 3), h / 2 + rng.uniform(-0.3, 0.3)
        m = m + ext(circle((px, py), 0.95, 16), 0.5, d + 0.4) - ext(circle((px, py), 0.45, 10), d + 0.05, d + 2)
    return m


def ring_band(c, r, z0, z1, prof, n=180, relief=None):
    """A band round the turret: its profile ``prof`` [(z fraction, reach), ...] with ``relief(phi, z)`` added."""
    ph = np.linspace(0, 2 * math.pi, n, endpoint=False)
    z = np.linspace(z0, z1, max(3, int((z1 - z0) / 0.2) + 1))
    PH, Z = np.meshgrid(ph, z, indexing="ij")
    d = np.interp((Z - z0) / (z1 - z0), [p[0] for p in prof], [p[1] for p in prof])
    if relief is not None:
        d = d + relief(PH, Z)
    def at(rr):
        return np.dstack([c[0] + rr * np.cos(PH), c[1] + rr * np.sin(PH), Z])
    return sheet(at(r + d), at(np.full_like(Z, r)), wrap=True)


def turret_wreath(c, r, z0, h1=2.0, h2=1.8, seed=0, b=1.85):
    """The turret's eave, lower ring: a hewn hoop with a wreath of ivy lying on it, one print, timber then green at h1. The rings
    are let ``b`` into the wall (r = their inside), so each is about as wide as it is tall."""
    nz = Noise(600 + seed)
    hoop = ring_band(c, r, z0, z0 + h1, [(0, b + 0.5), (0.45, b + 1.5), (1, b + 1.6)], relief=lambda p, z: 0.16 * nz(10 + 2 * np.cos(p), 10 + 2 * np.sin(p) + z / 4))

    def leaf(p, z):
        f = p * 34 / (2 * math.pi)
        k = np.floor(f)
        x = (f - k - 0.5) * 2 * math.pi * (r + b) / 34
        y = z - z0 - h1 - 0.85 - 0.3 * np.where(np.mod(k, 2) > 0, 1, -1)
        q = np.clip(1 - np.hypot(x / 1.45, y / 1.05) ** 2, 0, 1)
        return 1.15 * np.sqrt(q) - 0.25 * (np.abs(x) < 0.28) * (q > 0)
    return hoop + ring_band(c, r, z0 + h1 - 0.02, z0 + h1 + h2, [(0, b + 1.25), (1, b + 1.0)], n=420, relief=leaf)


def turret_toadstools(c, r, zs, hc, n=11, s=0.95, seed=3, a0=0.0, b=1.85):
    """The turret's eave, upper ring: toadstools round the wall under the hat's brim (world pose). Prints cap-down."""
    out = [slab(circle(c, r + b + 2.2, 120) - circle(c, r, 120), zs - 1.4, zs), slab(circle(c, r + b + 0.7, 120) - circle(c, r, 120), zs - hc, zs)]
    rng = np.random.default_rng(seed)
    for i in range(n):
        k = s * rng.uniform(0.9, 1.06)
        t = toadstool(0.0, 3.05 * k + 0.3, hc, k, rng.uniform(-0.3, 0.3)) ^ M.cube([20, 40, hc]).translate([-10, -0.5, 0])
        a = a0 + 2 * math.pi * (i + 0.5 + rng.uniform(-0.08, 0.08)) / n
        # print pose (u, w, down) -> outward at angle a
        A = np.array([[-math.sin(a), math.cos(a), 0, c[0] + (r + b) * math.cos(a)], [math.cos(a), math.sin(a), 0, c[1] + (r + b) * math.sin(a)], [0, 0, -1.0, zs]])
        out.append(t.transform(A))
    return union(out) - slab(circle(c, r, 120), zs - hc - 1, zs + 1)


def turret_snails(c, r, z0, h, n=17, b=1.85):
    """The turret's joint, lower ring: snail shells shoulder to shoulder, their undersides coved to print upright."""
    def shell(p, z):
        f = p * n / (2 * math.pi)
        k = np.floor(f)
        x = (f - k - 0.5) * 2 * math.pi * (r + b) / n
        y = z - z0 - h * 0.52
        q = np.hypot(x, y)
        a = np.arctan2(y, x)
        sp = np.mod(q / 0.62 - a / (2 * math.pi), 1.0)
        dome = np.clip(1.62 - q, 0, 0.85)
        return np.minimum(dome, 0.95) - 0.3 * (sp < 0.42) * (q < 1.35) * (q > 0.3)
    return ring_band(c, r, z0, z0 + h, [(0, b + 0.35), (0.12, b + 0.8), (1, b + 0.9)], n=520, relief=shell)


def turret_log(c, r, z0, h, seed=0, b=1.85):
    nz = Noise(650 + seed)
    return ring_band(c, r, z0, z0 + h, [(0, b + 0.9), (0.45, b + 2.2), (0.8, b + 2.2), (1.0, b + 1.7)], n=240,
                     relief=lambda p, z: 0.3 * nz(20 + 4 * np.cos(p), 20 + 4 * np.sin(p) + z / 5))


def peel_foot(m, reach=5.0, t=0.4, join=0.2, score=0.7):
    """A foot to peel off (nothing here counts on the slicer's brim): a thin sheet round the part's own footprint, one solid with it,
    scored along the part's edge so that only the first layer holds it. ``m`` in print pose, its bottom at z = 0."""
    cs = m.slice(0.1)
    cs = cs_union([c for c in cs.decompose() if c.area() > 0.5])
    f = slab(cs.offset(reach, RND, 2.0, 32) - cs.offset(-0.3, MIT, 4.0), 0.0, t)
    return m + (f - slab(cs.offset(score, RND, 2.0, 24) - cs, join, t + 1.0))


# ------------------------------------------------------------------ windows, the door, shutters
PL, GL, CLR = 2.2, 0.4, 0.15                                   # the plug's depth, the glass (two layers), the plug's clearance


def _head(quad, rise, n=9):
    """A crooked opening: the four corners anticlockwise from the lower left, its head bowed up ``rise``."""
    a, b, c, d = (np.array(p, float) for p in quad)
    t = np.linspace(0, 1, n)[:, None]
    top = c + (d - c) * t
    nrm = np.array([-(d - c)[1], (d - c)[0]]) / np.linalg.norm(d - c)
    nrm = nrm if nrm[1] > 0 else -nrm
    top = top + nrm * (rise * 4 * t * (1 - t))
    return poly(np.vstack([a, b, top]))


def _lights(plug, mullions, sash=0.75):
    """The leaves of a casement: the plug less its frame and its crooked mullions."""
    inner = plug.offset(-sash, MIT, 4.0)
    if mullions:
        inner = inner - cs_union(mullions)
    return [c for c in inner.decompose() if c.area() > 1.5]


def _open(cs, r=0.8):
    """Panes at least 1.6 mm across, or none: what is narrower is filled."""
    return cs.offset(-r, MIT, 4.0).offset(r, MIT, 4.0) ^ cs


def lead_diamonds(light, seed=0, pitch=3.0, bar=0.62):
    """Crazy diamond leads: two families of bent lines."""
    rng = np.random.default_rng(seed)
    b = light.bounds()
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    R = max(b[2] - b[0], b[3] - b[1]) + 4
    out = []
    for a in (56.0 + rng.uniform(-4, 4), -56.0 + rng.uniform(-4, 4)):
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        n = np.array([-d[1], d[0]])
        m = int(R / pitch) + 1
        for k in range(-m, m + 1):
            o = (k + 0.5 + rng.uniform(-0.07, 0.07)) * pitch
            p = [np.array([cx, cy]) + n * (o + rng.uniform(-0.12, 0.12)) + d * t for t in (-R, 0, R)]
            out.append(bough(p, bar, bar, 0, wob=0.0, n=3))
    return light - _open(light - cs_union(out))


def lead_crazy(light, seed=0, ch=3.1, cw=2.9, bar=0.62):
    """Odd oblongs: wandering bars across, uprights that jump from row to row."""
    rng = np.random.default_rng(seed)
    b = light.bounds()
    n = max(1, int(round((b[3] - b[1]) / ch)))
    ys = [b[1] + (b[3] - b[1]) * k / n for k in range(n + 1)]
    m = max(1, int(round((b[2] - b[0]) / cw)))
    out = []
    for k in range(1, n):
        out.append(bough([(b[0] - 1, ys[k] + rng.uniform(-0.2, 0.2)), ((b[0] + b[2]) / 2, ys[k] + rng.uniform(-0.25, 0.25)), (b[2] + 1, ys[k] + rng.uniform(-0.2, 0.2))], bar, bar, 0, wob=0.0, n=4))
    for k in range(n):
        mm = m if (k % 2 == 0 or m < 2) else m - 1
        for i in range(1, mm) if mm > 1 else []:
            x = b[0] + (b[2] - b[0]) * i / mm + rng.uniform(-0.12, 0.12)
            out.append(bough([(x, ys[k] - 0.2), (x + rng.uniform(-0.2, 0.2), ys[k + 1] + 0.2)], bar, bar, 0, wob=0.0, n=2))
    return light - _open(light - cs_union(out)) if out else CS()


def _window(op, leads, mull, parts, seat):
    """One part: glass (two layers), the leads and sash over it (four layers and more), and the frame on the wall."""
    plug = op.offset(-CLR, MIT, 4.0)
    lights = _lights(plug, mull)
    glass = ext(plug, -PL, -PL + GL)
    lead = cs_union([leads(c, i) for i, c in enumerate(lights)])
    chips = [c.offset(0.06, MIT, 4.0) for c in (cs_union(lights) - lead).decompose() if c.offset(-0.75, RND, 2.0, 16).area() < 1e-6]
    lead = lead + (cs_union(chips) ^ plug) if chips else lead      # (a corner too small to print open is lead)
    solid = plug - cs_union(lights)
    sash = ext(solid + lead, -PL + GL - 0.01, -PL + GL + 1.2) + ext(solid, -PL + GL, 0.02)
    # the frame's own lining stands in the opening's edge and carries the surround
    lining = plug - plug.offset(-0.6, MIT, 4.0)
    frame = union([ext(lining, -0.9, 0.3)] + parts)
    m = glass + sash + frame
    return dict(insert=max(m.decompose(), key=lambda q: q.volume()), n=len(m.decompose()), glass=glass, sash=sash, frame=frame - sash - glass, cut=op, seat=seat)


def casement_bough(quad, rise=1.2, seed=0, panes=3.0, two=True):
    """Lower windows: a pair of casements in crazy diamond leads. Two boughs grow from the sill, one up either side, cross over
    the head and curl away in tendrils; ivy leaves lie on them; the sill is a split log on two stubs."""
    op = _head(quad, rise)
    a, b, c, d = (np.array(p, float) for p in quad)
    mid0, mid1 = (a + b) / 2, (c + d) / 2 + (0, rise)
    mull = [bough([mid0 - (0.1, 1), (mid0 + mid1) / 2 + (0.25, 0), mid1 + (0, 1)], 1.15, 1.0, seed, wob=0.05, n=5)] if two else []
    w = np.linalg.norm(b - a)
    o = 0.85
    top = max(c[1], d[1]) + rise
    L = bough([a + (-o - 0.3, -0.6), a + (-o - 0.15, 2.5), (a + d) / 2 + (-o - 0.25, 0), d + (-o + 0.1, -0.6), d + (1.6, rise * 0.7 + 1.1), (mid1[0] + 0.5, top + 1.25), c + (-w * 0.16, rise + 1.9)], 2.5, 1.0, seed + 1, wob=0.10, knots=2)
    R = bough([b + (o + 0.4, -0.6), b + (o + 0.1, 2.3), (b + c) / 2 + (o + 0.3, 0), c + (o - 0.1, -0.4), c + (-1.7, rise * 0.7 + 1.0), (mid1[0] - 0.6, top + 1.15), d + (w * 0.18, rise + 2.1)], 2.3, 1.0, seed + 2, wob=0.10, knots=2)
    curl = []
    for p, sg in ((c + (-w * 0.16, rise + 1.9), 1), (d + (w * 0.18, rise + 2.1), -1)):
        t = np.linspace(0, 1.55 * math.pi, 12)
        rr = np.interp(t, [0, t[-1]], [1.3, 0.55])
        q = np.c_[p[0] + sg * rr * np.sin(t), p[1] - 1.3 + rr * np.cos(t)]
        curl.append(bough(q[:8], 0.8, 0.7, seed, wob=0.0, n=3))
    ring = op.offset(1.15, RND, 2.0, 24) - op.offset(-0.35, MIT, 4.0)
    base = _clean(ring + L + R)
    leaves = []
    rng = np.random.default_rng(seed)
    for (p, an) in ((a + (-o - 1.0, 5.2), 2.6), (d + (-o - 0.6, -3.0), 2.2), (d + (0.2, rise + 1.0), 2.1), (c + (o + 0.6, -2.0), 0.9), (b + (o + 0.9, 4.0), 0.5), (c + (-0.6, rise + 1.2), 1.0),
                    (np.array([mid1[0], top + 1.4]), 1.5)):
        leaves.append(ivy_leaf(p, an + rng.uniform(-0.2, 0.2), 0.95))
    lv = _clean(cs_union(leaves))
    sill = bough([a + (-2.4, -1.25), (a + b) / 2 + (0, -1.45), b + (2.4, -1.2)], 2.0, 1.9, seed + 3, wob=0.08)
    stubs = circle(a + (1.4, -2.3), 0.95, 18) + circle(b + (-1.5, -2.3), 0.95, 18)
    inside = op.offset(-0.35, MIT, 4.0)
    parts = [ext(base - inside, 0.0, 0.8), ext(_clean((L + R) - inside), 0.79, 1.4), ext(_clean((L + R).offset(-0.3, RND, 2.0, 16) - inside), 1.39, 1.8),
             ext(cs_union(curl) - inside, 0.0, 1.2), ext(lv - inside, 0.0, 2.0),
             ext(stubs, 0.0, 1.2), ext(sill, 0.0, 2.0), ext(sill.offset(-0.35, RND, 2.0, 16), 1.99, 2.4)]
    seat = cs_union([base, cs_union(curl), lv, sill, stubs, op])
    return _window(op, lambda cs, i: lead_diamonds(cs, seed + i, panes), mull, parts, seat)


def casement_toadstool(quad, rise=1.0, seed=0, two=True):
    """Upper windows: a toadstool for a frame. The jambs are its two swelling stems, the hood its drooping cap (gills showing
    under the rim, a few warts), the sill a row of little caps; odd oblong leads."""
    op = _head(quad, rise)
    a, b, c, d = (np.array(p, float) for p in quad)
    mid0, mid1 = (a + b) / 2, (c + d) / 2 + (0, rise)
    mull = [bough([mid0 - (0, 1), (mid0 + mid1) / 2 + (-0.2, 0), mid1 + (0, 1)], 1.05, 1.0, seed, wob=0.04, n=5)] if two else []
    o = 1.0
    stems = [bough([a + (-o - 0.5, -0.8), a + (-o, 2.6), d + (-o + 0.1, 0.8)], 2.9, 1.7, seed + 1, wob=0.05), bough([b + (o + 0.5, -0.8), b + (o, 2.6), c + (o - 0.1, 0.8)], 2.9, 1.7, seed + 2, wob=0.05)]
    w = np.linalg.norm(c - d)
    y0 = (c[1] + d[1]) / 2 + rise * 0.4
    tilt = (c[1] - d[1]) * 0.6
    xl, xr = d[0] - 3.4, c[0] + 3.3
    xm = (xl + xr) / 2 + 0.6
    H = 2.6 + 0.26 * w
    cap = poly(spline([(xl, y0 - 1.0 - tilt), (xl + 0.5, y0 + 0.6 - tilt), (xl + 0.24 * (xr - xl), y0 + H * 0.72), (xm - 0.4, y0 + H), (xm + 0.24 * (xr - xl), y0 + H * 0.70),
                       (xr - 0.5, y0 + 0.8 + tilt), (xr, y0 - 0.9 + tilt), (xr - 1.6, y0 - 0.2 + tilt), (xm, y0 + rise + 0.7), (xl + 1.6, y0 - 0.3 - tilt)], 8, closed=True))
    rim = cap - cap.translate((0, 1.05))
    inside = op.offset(-0.35, MIT, 4.0)
    ring = op.offset(1.0, RND, 2.0, 24) - inside
    gills = []
    for x in np.arange(xl + 1.2, xr - 0.8, 1.05):
        gills.append(poly([(x - 0.27, y0 - 3), (x + 0.27, y0 - 3), (x + 0.27 + (x - xm) * -0.08, y0 + 3), (x - 0.27 + (x - xm) * -0.08, y0 + 3)]))
    rng = np.random.default_rng(seed)
    warts = [circle((xm + rng.uniform(-0.32, 0.32) * (xr - xl), y0 + H * rng.uniform(0.38, 0.72)), rng.uniform(0.42, 0.62), 14) for _ in range(5)]
    base = _clean(ring + cs_union(stems))
    body = cap - rim
    sill = bough([a + (-2.0, -1.1), (a + b) / 2 + (0, -1.3), b + (2.0, -1.1)], 1.7, 1.6, seed + 3, wob=0.08)
    parts = [ext(base - inside, 0.0, 0.8), ext(_clean(cs_union(stems) - inside), 0.79, 1.2), ext(_clean(cs_union(stems).offset(-0.35, RND, 2.0, 16) - inside), 1.19, 1.6),
             ext(cap - inside, 0.0, 1.2), ext(body - inside, 1.19, 2.0), ext(body.offset(-0.55, RND, 2.0, 24) - inside, 1.99, 2.4),
             ext((rim ^ cs_union(gills)) - inside, 1.19, 1.6),
             ext((cs_union(warts) ^ body.offset(-0.7, RND, 2.0, 16)), 2.3, 2.7), ext(sill, 0.0, 1.8), ext(sill.offset(-0.35, RND, 2.0, 16), 1.79, 2.2)]
    seat = cs_union([base, cap, sill, op])
    return _window(op, lambda cs, i: lead_crazy(cs, seed + i), mull, parts, seat)


def light_leaf(quad, rise=1.4, seed=0, two=False):
    """The attic lights: a small light under a folded burdock leaf, its stalk trailing down one side."""
    op = _head(quad, rise)
    a, b, c, d = (np.array(p, float) for p in quad)
    inside = op.offset(-0.35, MIT, 4.0)
    ring = op.offset(1.35, RND, 2.0, 24) - inside
    y = max(c[1], d[1]) + rise
    xm = (c[0] + d[0]) / 2
    w = c[0] - d[0]
    leaf = poly(spline([(d[0] - 2.8, y - 3.0), (d[0] - 2.2, y - 0.4), (xm - w * 0.3, y + 1.7), (xm + 0.5, y + 3.2), (xm + w * 0.4, y + 1.6), (c[0] + 2.2, y - 0.6), (c[0] + 2.6, y - 2.4), (c[0] + 1.0, y - 1.5),
                        (xm + 0.4, y + 0.35), (d[0] - 1.1, y - 1.7)], 8, closed=True))
    vein = cs_union([bough([(xm + 0.4, y + 0.5), (xm + 0.5, y + 2.8)], 0.55, 0.5, 0, wob=0.0)] +
                    [bough([(xm + 0.4, y + 0.6), (xm + sg * w * 0.3, y + 1.0), (xm + sg * (w * 0.5 + 1.3), y - 1.0)], 0.55, 0.5, 0, wob=0.0) for sg in (-1, 1)])
    stalk = bough([(d[0] - 2.0, y - 1.6), d + (-1.5, -3.0), a + (-1.2, 1.5), a + (-1.9, -1.1)], 1.1, 0.9, seed, wob=0.08)
    sill = bough([a + (-1.7, -1.0), b + (1.6, -1.0)], 1.5, 1.5, seed + 3, wob=0.08)
    mull = [bough([(a + b) / 2 - (0, 1), (c + d) / 2 + (0, rise + 1)], 0.8, 0.8, 0, wob=0.0)] if two else []
    parts = [ext(_clean(ring + stalk) - inside, 0.0, 0.8), ext(_clean(stalk - inside), 0.79, 1.4), ext(leaf - inside, 0.0, 1.4), ext(leaf.offset(-0.4, RND, 2.0, 24) - vein, 1.39, 1.9),
             ext(sill, 0.0, 1.8)]
    return _window(op, lambda cs, i: lead_crazy(cs, seed + i, ch=3.4, cw=2.6), mull, parts, cs_union([_clean(ring + stalk), leaf, sill, op]))


def shutter(L, h, seed=0, sense=1):
    """A crooked shutter of three split boards on two battens, a toadstool sunk in the middle board (back on w = 0, u 0..L,
    v 0..h, hung on the u = 0 side for sense 1)."""
    rng = np.random.default_rng(seed)
    e = rng.uniform(-0.45, 0.45, 4)
    cs = poly([(0, e[0] * 0.6), (L + 0.2 * e[1], -0.5 + e[1]), (L - 0.35, h + 0.5 + e[2]), (0.2, h + e[3] * 0.6)])
    cs = cs.offset(-0.3, MIT, 4.0).offset(0.3, RND, 2.0, 16)
    jt = [bough([(L * k / 3 + rng.uniform(-0.1, 0.1), -2), (L * k / 3 + rng.uniform(-0.15, 0.15), h / 2), (L * k / 3 + rng.uniform(-0.1, 0.1), h + 2)], 0.5, 0.5, 0, wob=0.0, n=4) for k in (1, 2)]
    m = ext(cs, 0.0, 0.8) + ext(cs - cs_union(jt), 0.79, 1.2)
    bat = []
    for v, t in ((h * 0.16, 0.12), (h * 0.80, -0.1)):
        bat.append(bough([(0.1, v), (L * 0.55, v + t), (L - 0.35, v + 2 * t)], 1.35, 0.9, seed + int(v), wob=0.06))
    m = m + ext(cs_union(bat) ^ cs, 1.0, 1.8)
    x, y = L * 0.5, h * 0.47
    k = min(1.0, L / 5.4)
    st = poly(spline([(x - 1.5 * k, y), (x - 1.2 * k, y + 1.1 * k), (x, y + 1.7 * k), (x + 1.2 * k, y + 1.1 * k), (x + 1.5 * k, y), (x + 0.45 * k, y - 0.05), (x + 0.6 * k, y - 1.7 * k), (x - 0.6 * k, y - 1.7 * k),
                      (x - 0.45 * k, y - 0.05)], 4, closed=True))
    m = m - ext(st, 0.6, 3.0)
    return (m, cs) if sense > 0 else (m.mirror([1, 0, 0]).translate([L, 0, 0]), cs.mirror((1, 0)).translate((L, 0)))


def door_storybook(w=12.4, h=24.0, seed=0):
    """The front door: round-topped, five split planks, three long strap hinges that fork and curl like fern tips, a ring on a
    leaf-shaped plate, a leaded eye at head height. Its frame is two old trunks rooted either side of the sill, leaning together
    and grafted over the door in a burr with a hollow in it, toadstools at one root, ivy up the other.
    Planks print to 1.4 mm in their own colour, the ironwork and the trunks above (``change``)."""
    r = w / 2
    vs = h - r
    a = np.linspace(0, math.pi, 26)
    op = poly(np.r_[[(-w / 2, 0.0), (w / 2, 0.0)], np.c_[r * np.cos(a), vs + r * 0.98 * np.sin(a)]])
    plug = op.offset(-CLR, MIT, 4.0)
    rng = np.random.default_rng(seed)
    xs = [-w / 2 + w * k / 5 + (0 if k in (0, 5) else rng.uniform(-0.25, 0.25)) for k in range(6)]
    jt = [bough([(x + rng.uniform(-0.15, 0.15), -1), (x, h / 2), (x + rng.uniform(-0.2, 0.2), h + 1)], 0.5, 0.5, 0, wob=0.0, n=4) for x in xs[1:-1]]
    B, F = -PL, -PL + 1.4                                       # the leaf's back and face
    leaf = ext(plug, B, F - 0.4) + ext(plug - cs_union(jt), F - 0.41, F)
    # the eye: a leaded oval
    eye = CS.circle(1.0, 24).scale((2.0, 2.5)).translate((0.2, h * 0.73))
    ring = eye.offset(0.75, RND, 2.0, 24) - eye
    ebar = bough([(0.2, h * 0.73 - 4), (0.25, h * 0.73 + 4)], 0.6, 0.6, 0, wob=0.0) + bough([(-4, h * 0.735), (4, h * 0.725)], 0.6, 0.6, 0, wob=0.0)
    iron = [ring, ebar ^ eye.offset(0.2, RND, 2.0, 24)]
    for v, L_ in ((3.2, 9.6), (h * 0.47, 8.6), (h * 0.80, 4.4)):
        x0 = -w / 2 + 0.2
        iron.append(bough([(x0, v), (x0 + L_ * 0.5, v + 0.12), (x0 + L_ * 0.8, v)], 1.3, 0.75, seed, wob=0.04))
        for sg in (-1, 1):
            t = np.linspace(0, 1.45 * math.pi, 10)
            rr = np.interp(t, [0, t[-1]], [1.0, 0.5])
            q = np.c_[x0 + L_ * 0.8 + rr * np.sin(t), v + sg * (1.0 - rr * np.cos(t))]
            iron.append(bough(q[:7], 0.62, 0.55, 0, wob=0.0, n=3))
        iron.append(poly([(x0 + L_ * 0.7, v - 0.35), (x0 + L_ * 1.05, v), (x0 + L_ * 0.7, v + 0.35)]))
    plate = poly(spline([(3.6, h * 0.40), (4.5, h * 0.45), (3.7, h * 0.53), (2.8, h * 0.45)], 6, closed=True))
    ringh = circle((3.65, h * 0.425), 1.15, 24) - circle((3.65, h * 0.425), 0.6, 18)
    iron = cs_union(iron) ^ plug.offset(-0.35, MIT, 4.0)
    studs = [circle((x, v), 0.32, 10) for v in (3.2, h * 0.47, h * 0.80) for x in (-w / 2 + 1.6, -w / 2 + 3.6)]
    parts = [ext(iron, F - 0.5, F + 0.6), ext(cs_union(studs), F + 0.5, F + 0.8), ext(plate, F - 0.5, F + 0.6), ext(ringh, F + 0.5, F + 1.0)]
    eye_hole = ext(eye - ebar, F - 0.6, F + 1)
    # the trunks
    y = vs
    L1 = bough([(-r - 2.9, -0.4), (-r - 1.7, 3.0), (-r - 1.45, y * 0.55), (-r - 1.7, y), (-r * 0.80 - 1.3, y + r * 0.72), (-r * 0.25, h + 1.7), (r * 0.42, h + 2.5)], 4.2, 2.0, seed + 1, wob=0.10, knots=3)
    R1 = bough([(r + 2.6, -0.4), (r + 1.5, 3.4), (r + 1.8, y * 0.5), (r + 1.5, y), (r * 0.80 + 1.4, y + r * 0.72), (r * 0.2, h + 1.6), (-r * 0.45, h + 3.0)], 3.8, 1.9, seed + 2, wob=0.10, knots=3)
    roots = [bough([(sg * (r + 1.6), 2.6), (sg * (r + 3.3), 1.0), (sg * (r + 4.9), 0.45)], 2.0, 0.9, seed + 5 + sg, wob=0.08) for sg in (-1, 1)]
    burr = lump(np.random.default_rng(seed + 9), 2.7, 0.8).translate((-0.7, h + 2.3))
    twigs = [bough([(r * 0.42, h + 2.5), (r * 0.95, h + 3.0), (r * 1.5, h + 2.4), (r * 1.95, h + 2.9)], 1.7, 0.8, seed + 11)]
    inside = op.offset(-0.45, MIT, 4.0)
    ground_ = rect(-40, -0.0, 40, 60)
    trunks = _clean(cs_union([L1, R1] + roots + twigs)) ^ ground_
    casing = (op.offset(0.9, RND, 2.0, 24) - inside) ^ ground_
    whole = _clean(trunks + burr + casing) ^ ground_
    lv = [ivy_leaf((r + 1.9, 5.0), 0.7, 0.95), ivy_leaf((r + 1.2, 7.6), 2.3, 0.9), ivy_leaf((r + 2.2, 10.0), 0.5, 1.0), ivy_leaf((r + 1.2, 12.6), 2.2, 0.9), ivy_leaf((r + 1.9, 15.0), 0.8, 1.0),
          ivy_leaf((r + 1.0, 18.2), 1.0, 0.9), ivy_leaf((r * 0.7, h + 0.8), 1.2, 0.95), ivy_leaf((r * 1.0, h + 2.8), 1.3, 0.9), ivy_leaf((r * 1.55, h + 2.5), -0.9, 0.9), ivy_leaf((r * 1.8, h + 2.8), 0.6, 0.95)]
    caps = []
    for (x, v, k) in ((-r - 4.0, 2.7, 1.25), (-r - 2.9, 5.0, 0.95), (-r - 4.6, 1.2, 0.7)):
        caps.append((bough([(x + 0.3 * k, 0.0), (x, v)], 1.0 * k + 0.2, 0.9 * k, seed, wob=0.0),
                     poly(spline([(x - 1.7 * k, v), (x - 1.2 * k, v + 1.2 * k), (x, v + 1.75 * k), (x + 1.2 * k, v + 1.2 * k), (x + 1.7 * k, v), (x, v + 0.25 * k)], 5, closed=True))))
    groove = [bough([(-r - 2.0, 2.0), (-r - 1.4, y * 0.55), (-r - 1.7, y)], 0.5, 0.5, 0, wob=0.0), bough([(r + 1.9, 2.6), (r + 1.9, y * 0.5), (r + 1.5, y)], 0.5, 0.5, 0, wob=0.0),
              bough([(-r * 0.7 - 1.3, y + r * 0.7), (-r * 0.2, h + 1.9)], 0.5, 0.5, 0, wob=0.0)]
    parts += [ext(plug - plug.offset(-0.9, MIT, 4.0), F - 0.5, 0.3), ext(whole - inside, 0.0, 1.2), ext(_clean((trunks + burr).offset(-0.25, RND, 2.0, 16)) - inside, 1.19, 1.8),
              ext(_clean((trunks + burr).offset(-0.6, RND, 2.0, 16)) - inside - cs_union(groove), 1.79, 2.3),
              ext(burr.offset(-0.5, RND, 2.0, 16) - CS.circle(1.0, 20).scale((0.55, 1.0)).translate((-1.0, h + 2.3)), 2.2, 2.9),
              ext(_clean(cs_union(lv)) - inside, 0.6, 2.8)]
    for st, cp in caps:
        parts += [ext(st ^ ground_, 0.0, 1.9), ext(cp ^ ground_, 0.0, 2.6)]
    frame = union(parts)
    planks = leaf - eye_hole
    glass = ext(eye, B, F - 0.6)
    m = planks + frame + glass
    seat = cs_union([whole, op] + [c for t in caps for c in t] + [_clean(cs_union(lv))]) ^ ground_
    return dict(insert=max(m.decompose(), key=lambda q: q.volume()), n=len(m.decompose()), glass=M(), sash=planks, frame=frame - planks, cut=op, seat=seat, change=1.4)


def door_kitchen(w=9.0, h=18.6, seed=0):
    """The back door: a stable door in two leaves, crooked ledges, a flat-arched frame of crooked posts, a horseshoe over it."""
    op = _head([(-w / 2, 0.0), (w / 2 + 0.2, 0.0), (w / 2 - 0.3, h - 1.2), (-w / 2 + 0.2, h - 0.7)], 1.0)
    plug = op.offset(-CLR, MIT, 4.0)
    B, F = -PL, -PL + 1.4
    jt = [bough([(x, -1), (x + 0.15, h / 2), (x - 0.1, h + 1)], 0.5, 0.5, 0, wob=0.0, n=4) for x in (-w / 4 - 0.1, 0.05, w / 4)]
    split = bough([(-w, h * 0.5), (w, h * 0.515)], 0.55, 0.55, 0, wob=0.0)
    planks = ext(plug, B, F - 0.4) + ext(plug - cs_union(jt) - split, F - 0.41, F)
    iron = []
    for v in (2.4, h * 0.40, h * 0.62, h * 0.86):
        iron.append(bough([(-w / 2 + 0.2, v), (0, v + 0.15), (w / 2 - 1.2, v)], 1.25, 0.85, seed + int(v), wob=0.06))
    iron.append(circle((w / 2 - 1.7, h * 0.33), 0.7, 14))
    iron = cs_union(iron) ^ plug.offset(-0.35, MIT, 4.0)
    inside = op.offset(-0.45, MIT, 4.0)
    ground_ = rect(-40, 0, 40, 60)
    posts = [bough([(-w / 2 - 1.3, -1), (-w / 2 - 0.9, h * 0.5), (-w / 2 - 1.0, h + 1.0)], 2.2, 1.8, seed + 1, knots=1), bough([(w / 2 + 1.4, -1), (w / 2 + 1.0, h * 0.5), (w / 2 + 0.8, h + 0.6)], 2.2, 1.8, seed + 2, knots=1)]
    lintel = bough([(-w / 2 - 2.4, h + 0.4), (0, h + 1.35), (w / 2 + 2.3, h + 0.3)], 2.1, 2.0, seed + 3, knots=1)
    t = np.linspace(-0.75 * math.pi, 0.75 * math.pi, 14)
    shoe = bough(np.c_[1.15 * np.sin(t), h + 1.35 - 1.2 * np.cos(t) * -1.0], 0.6, 0.6, 0, wob=0.0, n=3) ^ lintel.offset(1.0, RND, 2.0, 16)
    fr = _clean(cs_union(posts + [lintel])) ^ ground_
    casing = (op.offset(0.7, MIT, 4.0) - inside) ^ ground_
    frame = union([ext(iron, F - 0.5, F + 0.6), ext(plug - plug.offset(-0.8, MIT, 4.0), F - 0.5, 0.3), ext((fr + casing) - inside, 0.0, 1.2), ext(fr.offset(-0.35, RND, 2.0, 16) - inside, 1.19, 1.8), ext(shoe - inside, 1.0, 2.2)])
    m = planks + frame
    return dict(insert=max(m.decompose(), key=lambda q: q.volume()), n=len(m.decompose()), glass=M(), sash=planks, frame=frame - planks, cut=op, seat=cs_union([fr, casing, op, shoe]), change=1.4)


# ------------------------------------------------------------------ the chimney
def chimney(path, seed=0, west=None):
    """The crooked field-stone stack: ``path`` = [(z, cx, cy, w, d), ...]. One leaning, tapering solid with rounded corners, the
    stones growing smaller as it climbs, a crooked slab cap and two odd pots. Returns (stack, pots); the pots stand from the
    cap's top."""
    P = np.array(path, float)
    z = np.arange(P[0, 0], P[-1, 0] + 0.01, 0.35)
    q = [np.interp(z, P[:, 0], P[:, k]) for k in range(1, 5)]
    q = [ndimage.gaussian_filter1d(v, 5.0, mode="nearest") for v in q]
    ph = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    c, s = np.cos(ph), np.sin(ph)
    e = 0.24
    ex, ey = np.sign(c) * np.abs(c) ** e, np.sign(s) * np.abs(s) ** e
    k = np.r_[0, np.cumsum(np.hypot(np.diff(ex), np.diff(ey)))]
    # resample the rounded square evenly
    t = np.linspace(0, k[-1] + math.hypot(ex[0] - ex[-1], ey[0] - ey[-1]), 360, endpoint=False)
    ex, ey, k = np.r_[ex, ex[0]], np.r_[ey, ey[0]], np.r_[k, k[-1] + math.hypot(ex[0] - ex[-1], ey[0] - ey[-1])]
    ux, uy = np.interp(t, k, ex), np.interp(t, k, ey)
    X = q[0][None] + ux[:, None] * q[2][None] / 2
    Y = q[1][None] + uy[:, None] * q[3][None] / 2
    Z = np.repeat(z[None], len(t), 0)
    G = np.dstack([X, Y, Z])
    nn = normals(np.concatenate([G[-1:], G, G[:1]], 0))[1:-1]
    nn[..., 2] = 0
    nn /= np.maximum(np.linalg.norm(nn, axis=2, keepdims=True), 1e-9)
    out_ = np.dstack([X - q[0][None], Y - q[1][None], 0 * Z])
    nn = np.where((nn * out_).sum(-1, keepdims=True) < 0, -nn, nn)
    per = t[-1] + t[1]
    U = t[:, None] / per * 13 * 4.4                             # thirteen stones round at every height
    d = rubble(np.repeat(U, len(z), 1), Z, seed, w=4.4, h=2.9, dmax=0.8) * np.clip(q[2] / 16.0, 0.6, 1)[None]
    seam = np.minimum(t, per - t)[:, None] / per * 13 * 4.4
    d = np.where(seam < 0.35, 0.05, d)
    stack = sheet(G + nn * d[..., None], G - nn * 1.0, wrap=True)
    core = []
    for i in range(0, len(z) - 6, 6):
        j = min(i + 6, len(z) - 1)
        core.append(M.hull_points(np.concatenate([(G - nn * 0.4)[::6, i], (G - nn * 0.4)[::6, j]])))
    m = union([stack] + core)
    x, y, w, dd = (v[-1] for v in q)
    zt = z[-1]
    rng = np.random.default_rng(seed)

    def slabs(g, z0, z1, g2=None):
        g2 = g if g2 is None else g2
        j = rng.uniform(-0.35, 0.35, 8)
        return M.hull_points([(x + sx * (w / 2 + gg) + j[i], y + sy * (dd / 2 + gg) + j[i + 4], zz) for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))) for gg, zz in ((g, z0), (g2, z1))])
    m = m + slabs(-0.2, zt - 0.3, zt + 1.6, 1.7) + slabs(1.7, zt + 1.59, zt + 3.2)
    if west is not None:
        m = m.trim_by_plane([1.0, 0, 0], west)
    pots = []
    for (px, py, r, hh, lx) in ((-w * 0.24, 0.5, 2.7, 9.5, -0.9), (w * 0.25, -0.4, 2.4, 6.8, 0.8)):
        prof = [(0, r * 1.02), (0.12, r * 1.02), (0.2, r * 0.82), (0.5, r * 0.94), (0.78, r * 0.74), (0.86, r * 1.0), (1.0, r * 0.96)]
        for (k0, r0), (k1, r1) in zip(prof[:-1], prof[1:]):
            a = np.linspace(0, 2 * math.pi, 26, endpoint=False)
            A = [np.c_[x + px + lx * kk + rr * np.cos(a), y + py + rr * np.sin(a), np.full(26, zt + 3.18 + hh * kk)] for kk, rr in ((k0, r0), (k1, r1))]
            pots.append(M.hull_points(np.concatenate(A)))
        hole = M.cylinder(3.0, r * 0.52, r * 0.52, 20).translate([x + px + lx, y + py, zt + 3.18 + hh - 2.4])
        pots = [union(pots) - hole]
    return m, pots[0], round((zt + 3.2) / 0.2) * 0.2


# ------------------------------------------------------------------ boards on the gables and dormers
def bargeboard(rf, f, seed=0, w=3.6, t=1.6):
    """A gable's bargeboard in one flat piece (back on w = 0 in the facade ``f`` of the rake's end): a briar bough climbing each
    slope, meeting in a knot at the peak, with leaves along its lower edge and the feet curled under the eaves."""
    a = float(f.world(0, 0, 0)[0 if rf.axis == "x" else 1])
    e = -1 if a < (rf.a0 + rf.a1) / 2 else 1
    a = a - e * 0.05
    to_u = f.to_local()

    def pt(side, q, d):
        """A point d below the roof's surface (square to it) at q."""
        qq = np.array([q - 1e-3, q + 1e-3])
        sg = -1 if side == 0 else 1
        b = float(rf.br(a)) + sg * qq * float(rf.reach(side, a))
        z = np.array([float(rf.zq(side, a, x)) for x in qq])
        db, dz = b[1] - b[0], z[1] - z[0]
        L = math.hypot(db, dz)
        n = np.array([-dz, db]) / L * (1 if db > 0 else -1)
        p = np.array([b.mean(), z.mean()]) - n * d
        x, y = (a, p[0]) if rf.axis == "x" else (p[0], a)
        q3 = to_u[:, :3] @ np.array([x, y, p[1]]) + to_u[:, 3]
        return q3[0], q3[1]
    rng = np.random.default_rng(seed)
    out, leaves, bead = [], [], []
    for side in (0, 1):
        q = np.linspace(0.0, 0.985, 26)
        mid = [pt(side, x, w / 2 + 0.25) for x in q]
        out.append(bough(mid, w, w, seed + side, wob=0.05, n=4, knots=3))
        bead.append(bough([pt(side, x, 1.15) for x in np.linspace(0.02, 0.96, 24)], 0.7, 0.7, 0, wob=0.0, n=3))
        # the foot: a curl under the eave's end
        c = np.array(pt(side, 0.955, w * 0.62))
        out.append(circle(c, w * 0.62, 24))
        bead.append(circle(c, w * 0.36, 20) - circle(c, w * 0.36 - 0.6, 16))
        arc = np.r_[0, np.cumsum([math.dist(mid[i], mid[i + 1]) for i in range(len(mid) - 1)])]
        n = int(arc[-1] / 8.5)
        for k in range(1, n):
            s = arc[-1] * (k + 0.35) / n
            x = np.interp(s, arc, q)
            if x < 0.30 or x > 0.90:
                continue
            p0, p1 = np.array(pt(side, x, w - 0.6)), np.array(pt(side, x, w + 2.0))
            d = p1 - p0
            leaves.append(ivy_leaf(p0, math.atan2(d[1], d[0]) + rng.uniform(-0.5, 0.2) * (1 if side else -1), 1.45))
    ap = np.array(pt(0, 0.0, 0.0))
    peak = lump(rng, 2.9, 1.0).translate((ap[0], ap[1] - 5.4))
    body = cs_union(out)
    top = ap[1] - 0.15
    solid = _clean(cs_union([body, peak]))
    # nothing above the roof's own line
    line = [pt(0, x, 0.1) for x in np.linspace(0.985, 0.0, 40)] + [pt(1, x, 0.1) for x in np.linspace(0.0, 0.985, 40)]
    cover = poly(line + [(line[-1][0] + 3.5, line[-1][1] - 0.4), (line[-1][0] + 3.5, 0.0), (line[0][0] - 3.5, 0.0), (line[0][0] - 3.5, line[0][1] - 0.4)])
    if cover.area() < 0:
        cover = poly(line[::-1])
    solid = solid ^ cover
    lv = _clean(cs_union(leaves), 0.2) ^ cover
    m = ext(solid + lv, 0.0, t) + ext(_clean(solid.offset(-0.4, RND, 2.0, 16)), t - 0.01, t + 0.4) + ext(_clean(cs_union(bead) ^ solid.offset(-0.4, RND, 2.0, 16), 0.2), t + 0.39, t + 0.8)
    m = m + ext(lv, t - 0.01, t + 0.6) + ext(peak.offset(-0.7, RND, 2.0, 16) ^ cover, t + 0.3, t + 1.2)
    return max(m.decompose(), key=lambda c: c.volume())


def dormer_board(sec, zb, seed=0):
    """A dormer's front: a carved board filling its little gable (``sec``, its outline in the facade's plane, foot at ``zb``), a
    pair of lights in it, a fern-ribbed peak over them, a log for a sill. One part, like the windows."""
    b = sec.bounds()
    xc = (b[0] + b[2]) / 2
    w = b[2] - b[0]
    hw = w * 0.27
    v0 = zb + 2.3
    # the light's head follows the gable: as high as leaves a board over it
    h = 4.4 if w < 13 else 7.6
    hw = hw if w > 13 else w * 0.23
    op = _head([(xc - hw, v0), (xc + hw, v0 + 0.3), (xc + hw * 0.92, v0 + h - 0.3), (xc - hw * 0.94, v0 + h)], 1.0)
    inside = op.offset(-0.35, MIT, 4.0)
    board = sec.offset(-0.12, MIT, 4.0)
    edge = board - board.offset(-0.9, MIT, 4.0)
    ribs = []
    top = v0 + h + 1.8
    for sg in (-1, 1):
        for k in range(3):
            ribs.append(bough([(xc, top + 1.0 + 1.9 * k), (xc + sg * 1.6, top + 1.7 + 1.9 * k), (xc + sg * 3.4, top + 1.2 + 1.9 * k)], 0.75, 0.6, 0, wob=0.0, n=4))
    ribs.append(bough([(xc, top + 0.2), (xc, top + 9.0)], 0.8, 0.6, 0, wob=0.0))
    ring = op.offset(0.9, RND, 2.0, 24) - inside
    sill = bough([(xc - w * 0.36, zb + 1.15), (xc + w * 0.36, zb + 1.2)], 1.7, 1.6, seed, wob=0.08)
    fill = board.offset(-0.9, MIT, 4.0) - op.offset(0.6, RND, 2.0, 24)
    parts = [ext(board - inside, 0.0, 0.8), ext(edge - op, 0.79, 1.4), ext(ring, 0.79, 1.4), ext(sill ^ board, 0.79, 1.8)]
    fern = _clean(cs_union(ribs) ^ fill, 0.2)
    if not fern.is_empty():                                      # (the small dormers' boards have no room for it)
        parts.append(ext(fern, 0.79, 1.3))
    mull = [bough([(xc, v0 - 1), (xc + 0.1, v0 + h + 3)], 0.95, 0.9, 0, wob=0.0)] if hw * 2 > 6.6 else []
    return _window(op, lambda cs, i: lead_crazy(cs, seed + i, ch=2.9, cw=2.6), mull, parts, board)


# ------------------------------------------------------------------ the garden
def dome(c, rx, ry, h, z0=0.0, seed=0, rough=0.10, bumps=0.0, bump=1.5, turn=0.0, power=0.5, nu=44, nv=16):
    """A flat-bottomed boulder or bush: a rounded heap at plan point ``c`` standing on z0, its outline uneven by ``rough``;
    ``bumps``: how far leafy knobs of about ``bump`` mm stand off it. Nothing in it leans outward as it rises."""
    n = [Noise(700 + seed + 13 * k) for k in range(2)]
    ph = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    t = np.linspace(0, 1, nv)
    PH, T = np.meshgrid(ph, t, indexing="ij")
    k = 1 + rough * 1.5 * n[0](6 + 1.1 * np.cos(PH), 6 + 1.1 * np.sin(PH) + 0.8 * T)
    r = np.cos(T * math.pi / 2) ** (2 * power * 0.8)
    x, y = rx * k * r * np.cos(PH), ry * k * r * np.sin(PH)
    z = h * np.sin(T * math.pi / 2)
    if bumps:
        b = np.clip(0.35 + n[1](PH * rx / bump / 1.6 + 0.5 * np.floor(T * 5), z / bump + 3.0 * T), 0, 1)
        g = bumps * b * np.clip(T * 5, 0, 1)
        m = np.maximum(np.sqrt(x * x + y * y + (z * rx / h) ** 2), 1e-6)
        x, y, z = x + g * x / m, y + g * y / m, z + g * z / m
    a = math.radians(turn)
    X, Y = c[0] + x * math.cos(a) - y * math.sin(a), c[1] + x * math.sin(a) + y * math.cos(a)
    top = np.dstack([X, Y, z0 + z])
    rings = [np.c_[top[:, j, 0], top[:, j, 1], top[:, j, 2]] for j in range(nv)]
    core = M.hull_points(np.concatenate([(q - [c[0], c[1], z0]) * [0.93, 0.93, 0.93] + [c[0], c[1], z0] for q in rings[::3]]))
    low = np.dstack([np.repeat((c[0] + (X[:, :1] - c[0]) * 0.6), nv, 1), np.repeat((c[1] + (Y[:, :1] - c[1]) * 0.6), nv, 1), np.full_like(X, z0)])
    s = 0.55
    low = np.dstack([c[0] + (X - c[0]) * s, c[1] + (Y - c[1]) * s, z0 + (top[..., 2] - z0) * s])
    m = core + sheet(top, low, wrap=True)
    return m.trim_by_plane([0, 0, 1.0], z0)


def shore(cs, side, z0, z1, seed=0, w=4.4):
    """The moat's edge: boulders shoulder to shoulder along the shore, on one strip. ``cs``: the water's outline; ``side``: the
    plan region this strip belongs to."""
    rng = np.random.default_rng(seed)
    band = (cs.offset(-0.12, RND, 2.0, 24) - cs.offset(-w, RND, 2.0, 24)) ^ side
    line = cs.offset(-w * 0.5, RND, 2.0, 24)
    out = [slab(band.offset(-0.6, RND, 2.0, 16).offset(0.6, RND, 2.0, 16), z0, z0 + 0.8)]
    for p in line.to_polygons():
        p = np.vstack([p, p[:1]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = 0.0
        while t < s[-1]:
            r = rng.choice([1.9, 2.6, 3.3, 4.2, 5.0]) * rng.uniform(0.9, 1.1)
            q = np.array((np.interp(t + r, s, p[:, 0]), np.interp(t + r, s, p[:, 1])))
            e = np.array((np.interp(t + r + 1, s, p[:, 0]), np.interp(t + r + 1, s, p[:, 1]))) - q
            e = e / max(np.linalg.norm(e), 1e-6)
            if (circle(q, 0.8, 8) ^ side).area() > 1.0:
                h = z1 - z0 + (rng.uniform(-0.6, 0.9) if r > 2.4 else rng.uniform(-2.4, -0.8))
                a = math.degrees(math.atan2(e[1], e[0])) + rng.uniform(-12, 12)
                k = q + np.array((-e[1], e[0])) * rng.uniform(-0.7, 0.7)
                out.append(dome(k, r * 1.10, w * rng.uniform(0.54, 0.68), h, z0, int(rng.integers(900)), rough=0.24, turn=a, power=0.34, nu=36, nv=12))
                if r < 2.4:                                  # a small one on the water's side of it, or behind
                    k = q + np.array((-e[1], e[0])) * rng.choice([-1, 1]) * 1.2
                    out.append(dome(k, 1.7, 1.4, h * rng.uniform(0.5, 0.8), z0, int(rng.integers(900)), rough=0.2, turn=a, power=0.3, nu=20, nv=7))
            t += 2 * r * 0.95
    m = union(out) ^ slab(cs.offset(-0.12, RND, 2.0, 24) ^ side, z0, z0 + 30)
    return max(m.decompose(), key=lambda q: q.volume())


def flags(cs, z0, z1, seed=0, size=6.2, joint=0.7):
    """Crooked paving: odd flags (a jittered Voronoi pattern) standing out of a bed that joins them; each flag its own height."""
    from scipy.spatial import Voronoi
    rng = np.random.default_rng(seed)
    b = cs.bounds()
    nx, ny = int((b[2] - b[0]) / size) + 3, int((b[3] - b[1]) / size) + 3
    pts = np.array([(b[0] + (i - 0.8 + 0.5 * (j % 2) + rng.uniform(-0.3, 0.3)) * size, b[1] + (j - 0.8 + rng.uniform(-0.3, 0.3)) * size) for i in range(nx) for j in range(ny)])
    far = np.array([(b[0] - 500, b[1] - 500), (b[2] + 500, b[1] - 500), (b[0] - 500, b[3] + 500), (b[2] + 500, b[3] + 500)])
    v = Voronoi(np.vstack([pts, far]))
    out = [slab(cs, z0, z1 - 0.4)]
    for i in range(len(pts)):
        reg = v.regions[v.point_region[i]]
        if -1 in reg or not reg:
            continue
        c = poly(v.vertices[reg])
        if c.area() < 1:
            c = poly(v.vertices[reg][::-1])
        c = (c ^ cs.offset(-0.25, RND, 2.0, 16)).offset(-joint / 2 - 0.6, RND, 2.0, 12).offset(0.6, RND, 2.0, 12)
        for q in c.decompose():
            if q.area() > 2.5:
                out.append(slab(q, z0, z1 + 0.2 * rng.integers(0, 2)))
                if q.area() > 9:
                    out.append(slab(q.offset(-0.7, RND, 2.0, 12), z1, z1 + 0.2 + 0.2 * rng.integers(0, 2)))
    return union(out)


def flower_bed(cs, z0, seed=0, hc=4.4, kind="thistle", density=0.055):
    """A planted bed: a leafy bank in green to ``hc``, thistles (or foxgloves) standing up through it, their heads in the second
    colour above ``hc``. Flat-bottomed, one piece."""
    rng = np.random.default_rng(seed)
    b = cs.bounds()
    out = [slab(cs, z0, z0 + 1.2)]
    spots = []
    want = int(cs.area() * density)
    tries = 0
    while len(spots) < want and tries < 4000:
        tries += 1
        p = (rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]))
        if (circle(p, 1.5, 10) - cs).area() < 0.05 and all(math.dist(p, q) > 3.3 for q in spots):
            spots.append(p)
    t2 = 0
    leaves = 0
    while leaves < cs.area() * 0.10 and t2 < 4000:
        t2 += 1
        p = (rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]))
        r = rng.uniform(1.6, 2.6)
        if (circle(p, r * 0.8, 10) - cs).area() < 0.4:
            out.append(dome(p, r, r, rng.uniform(1.8, hc - 0.9), z0, int(rng.integers(900)), rough=0.2, bumps=0.5, bump=1.0, nu=18, nv=7))
            leaves += 1
    for i, (x, y) in enumerate(spots):
        k = rng.uniform(0.0, 1.8)
        if kind == "thistle" and i % 4 != 3:                      # a globe thistle: stalk, cup, a tuft that spreads
            prof = [(1.25, 0.5), (0.9, hc - 1.4 + k * 0.4), (1.0, hc - 1.0 + k * 0.5), (1.55, hc - 0.2 + k * 0.5), (1.6, hc + 0.4 + k * 0.5), (1.05, hc + 1.0 + k * 0.5), (1.35, hc + 1.7 + k * 0.5), (0.8, hc + 2.0 + k * 0.5)]
        else:                                                    # a foxglove: a spire of bells
            prof = [(1.5, 0.5), (1.2, hc - 0.6), (1.45, hc), (1.0, hc + 0.8), (1.3, hc + 1.3), (0.85, hc + 2.1 + k * 0.4), (1.1, hc + 2.6 + k * 0.5), (0.68, hc + 3.6 + k)]
        for (r0, a0), (r1, a1) in zip(prof[:-1], prof[1:]):
            out.append(M.cylinder(a1 - a0 + 0.01, r0, r1, 12).rotate([0, 0, float(rng.uniform(0, 30))]).translate([x, y, z0 + a0]))
    m = union(out) ^ slab(cs, z0, z0 + 30)
    return max(m.decompose(), key=lambda q: q.volume())


def bush(c, r, h, z0, seed=0, n=4):
    """A shrub: heaps grown together, covered in clumps of leaves (each clump's lower lip hangs a hair, like a shingle)."""
    rng = np.random.default_rng(seed)

    def heap(q, rx, ry, hh, sd):
        nu, nv = int(26 * rx ** 0.5 * 2.2), int(13 * hh ** 0.5 * 1.1)
        ph = np.linspace(0, 2 * math.pi, nu, endpoint=False)
        el = np.linspace(-0.12, 0.985, nv) * math.pi / 2
        PH, E = np.meshgrid(ph, el, indexing="ij")
        nz = Noise(900 + sd)
        k = 1 + 0.10 * nz(7 + 1.3 * np.cos(PH), 7 + 1.3 * np.sin(PH) + E)
        d = np.dstack([np.cos(E) * np.cos(PH), np.cos(E) * np.sin(PH), np.sin(E)])
        P = d * np.array([rx, ry, hh]) * k[..., None]
        # clumps: points spread over the heap, the nearest one to every vertex
        m = int(2.2 * (rx * ry + (rx + ry) * hh) / 2.3)
        i = np.arange(m) + 0.5
        ee = np.arcsin(np.clip(-0.12 + 1.12 * i / m, -1, 1))
        pp = math.pi * (1 + 5 ** 0.5) * i + rng.uniform(-0.25, 0.25, m)
        C = np.c_[np.cos(ee) * np.cos(pp), np.cos(ee) * np.sin(pp), np.sin(ee)] * [rx, ry, hh]
        D = np.linalg.norm(P[:, :, None, :] - C[None, None], axis=3)
        j = np.argmin(D, axis=2)
        d1 = np.take_along_axis(D, j[..., None], 2)[..., 0]
        cell = 1.25
        dz = P[..., 2] - C[j][..., 2]
        b = 0.95 * np.sqrt(np.clip(1 - (d1 / (cell * 1.35)) ** 2, 0, 1)) - 0.16 * dz + 0.22 * nz(PH * rx * 1.1, P[..., 2] * 1.3)
        P = P + d * (b * np.clip((E + 0.2) * 4, 0.3, 1))[..., None]
        top = P + np.array([q[0], q[1], z0])
        low = P * 0.6 + np.array([q[0], q[1], z0])
        return sheet(top, low, wrap=True) + M.hull_points((P[::2, ::2].reshape(-1, 3) * 0.86) + np.array([q[0], q[1], z0]))
    out = [heap(c, r * 0.94, r * 0.88, h, seed)]
    for k in range(n - 1):
        a = 2 * math.pi * k / (n - 1) + rng.uniform(-0.3, 0.3)
        out.append(heap((c[0] + r * 0.56 * math.cos(a), c[1] + r * 0.56 * math.sin(a)), r * 0.62, r * 0.6, h * rng.uniform(0.5, 0.82), seed + k + 1))
    m = union(out).trim_by_plane([0, 0, 1.0], z0)
    return max(m.decompose(), key=lambda q: q.volume())


def twig_rail(curve, y0, y1, h=9.0, seed=0, deep=3.6):
    """The bridge's parapet in one flat piece (in the plane (y, z)): a bent stringer along the deck's edge, forked twig posts, a
    peeled-bough handrail and twigs woven between them. ``curve(y)``: the deck's top."""
    rng = np.random.default_rng(seed)
    y = np.linspace(y0, y1, 14)
    z = np.array([curve(q) for q in y])
    nz = Noise(800 + seed)
    out = [bough(np.c_[y, z - deep / 2 + 0.5], deep, deep, seed, wob=0.02, n=4),
           bough(np.c_[np.r_[y0 - 1.6, y, y1 + 1.6], np.r_[z[0] + h * 0.80, z + h + 0.5 * nz(y / 6.0, 2.0), z[-1] + h * 0.82]], 1.9, 1.7, seed + 1, wob=0.10, n=4, knots=3)]
    p = np.linspace(y0 + 1.5, y1 - 1.5, 5)
    for i, q in enumerate(p):
        c = curve(q)
        lean = rng.uniform(-0.8, 0.8)
        out.append(bough([(q, c - 1.0), (q + lean * 0.6, c + h * 0.5), (q + lean, c + h + 0.4)], 2.1, 1.6, seed + 5 + i, wob=0.10, n=5, knots=1))
        if i < 4:
            q2 = p[i + 1]
            c2 = curve(q2)
            a, b = (0.12, 0.86) if (i + seed) % 2 else (0.86, 0.12)
            out.append(bough([(q, c + h * a + 0.6), ((q + q2) / 2 + rng.uniform(-0.6, 0.6), (c + c2) / 2 + h * 0.5 + rng.uniform(-0.5, 0.8)), (q2, c2 + h * b + 0.6)], 1.45, 1.3, seed + 11 + i, wob=0.10, n=6))
            m0 = ((q + q2) / 2, (c + c2) / 2 + h * 0.52)
            out.append(bough([m0, (m0[0] + rng.uniform(-1.5, 1.5), (c + c2) / 2 + (h if i % 2 else 0.0))], 1.3, 1.25, seed + 21 + i, wob=0.08, n=4))
    cs = cs_union(out)
    return cs.offset(0.3, RND, 2.0, 16).offset(-0.3, RND, 2.0, 16)


def lantern_pier(seed=0, w=6.4, hs=7.8):
    """A squat field-stone pier with a lantern on it (stands on z = 0): stone to ``hs``, then the lantern in iron and timber
    brown (``change``): four corner bars round sunk panes, a crooked pointed hood with 45 degree eaves."""
    sq = rect(-w / 2, -w / 2, w / 2, w / 2).offset(-0.8, MIT, 4.0).offset(0.8, RND, 2.0, 24)
    foot = sq.offset(1.7, RND, 2.0, 24)
    m = slab(foot, 0.0, 1.6) + M.hull_points(np.r_[[(x, y, 1.59) for x, y in foot.offset(-0.2, RND).to_polygons()[0]], [(x, y, 2.4) for x, y in sq.offset(0.3, RND).to_polygons()[0]]])
    m = m + rubble_ring(sq, 0.0, hs - 1.2, seed=seed, t=1.0, w=3.6, h=2.6, dmax=0.6, batter=0.6) + slab(sq.offset(-0.4, MIT, 4.0), 0.0, hs - 1.2)
    cap = sq.offset(0.9, RND, 2.0, 24)
    m = m + M.hull_points(np.r_[[(x, y, hs - 2.2) for x, y in sq.to_polygons()[0]], [(x, y, hs - 1.0) for x, y in cap.to_polygons()[0]]]) + slab(cap, hs - 1.01, hs)
    a = 2.1
    lamp = M.hull_points([(sx * k, sy * k, z) for sx in (-1, 1) for sy in (-1, 1) for k, z in ((a + 0.4, hs - 0.1), (a + 0.4, hs + 0.8))])
    lamp = lamp + M.hull_points([(sx * k, sy * k, z) for sx in (-1, 1) for sy in (-1, 1) for k, z in ((a - 0.2, hs + 0.7), (a + 0.35, hs + 5.0))])
    for f in range(4):
        lamp = lamp - M.hull_points([(u, -a - 1.0 + d, z) for u, z in ((-1.15, hs + 1.4), (1.15, hs + 1.4), (1.45, hs + 3.9), (-1.45, hs + 3.9), (0, hs + 4.8)) for d in (0.0, 1.45)]).rotate([0, 0, 90 * f])
    lamp = lamp + M.hull_points([(sx * k, sy * k, z) for sx in (-1, 1) for sy in (-1, 1) for k, z in ((a + 0.3, hs + 4.7), (a + 1.2, hs + 5.6))])
    lamp = lamp + M.hull_points([(sx * (a + 1.2), sy * (a + 1.2), hs + 5.59) for sx in (-1, 1) for sy in (-1, 1)] + [(sx * 1.3 + 0.2, sy * 1.3, hs + 7.6) for sx in (-1, 1) for sy in (-1, 1)])
    lamp = lamp + M.hull_points([(sx * 1.35 + 0.2, sy * 1.35, hs + 7.5) for sx in (-1, 1) for sy in (-1, 1)] + [(sx * 0.5 + 0.7, sy * 0.5, hs + 9.6) for sx in (-1, 1) for sy in (-1, 1)])
    return m + lamp


def toadstool_seat(c, r, h, z0, seed=0, flat=False):
    """A toadstool to sit at, printed as it stands: a stout stem, gills at 45 degrees from 2.4 up, a domed cap (``flat``: a table)."""
    s = r * 0.5
    g = 2.4 + (r - s)                                    # the gills' rim
    prof = [(s * 1.4, 0.0), (s * 1.02, 1.2), (s, 2.4), (r, g), (r * 1.01, g + 0.5)]
    H = h - g - 0.5
    prof += [(r * 0.94, h - 0.5), (r * 0.7, h)] if flat else [(r * math.cos(t), g + 0.5 + H * math.sin(t)) for t in (0.45, 0.85, 1.2, 1.45)]
    a = np.linspace(0, 2 * math.pi, 36, endpoint=False)
    n = Noise(850 + seed)
    k = 1 + 0.07 * n(5 + np.cos(a), 5 + np.sin(a))
    out = []
    for (r0, z_0), (r1, z_1) in zip(prof[:-1], prof[1:]):
        out.append(M.hull_points(np.r_[np.c_[c[0] + r0 * k * np.cos(a), c[1] + r0 * k * np.sin(a), np.full(36, z0 + z_0)], np.c_[c[0] + r1 * k * np.cos(a), c[1] + r1 * k * np.sin(a), np.full(36, z0 + z_1)]]))
    rng = np.random.default_rng(seed)
    for i in range(7):                                    # the cap's spots
        t, p = rng.uniform(0.15, 0.85), i * 2.4
        rr = r * (0.75 * t if flat else math.cos(0.45 + 0.9 * (1 - t)))
        zz = h - 0.25 if flat else g + 0.5 + H * math.sin(0.45 + 0.9 * (1 - t))
        out.append(M.sphere(0.5, 12).scale([1, 1, 0.6]).translate([c[0] + rr * math.cos(p), c[1] + rr * math.sin(p), z0 + zz]))
    return union(out)


def skeps(z0=0.0, n=3, L=22.0):
    """Straw bee skeps on a plank bench (one piece, stands on z0): the bench on two solid trestles in timber, the coiled straw domes
    above (``change`` at 4.0)."""
    out = [M.cube([L, 7.4, 1.4]).translate([0, 0, z0 + 2.6]), M.cube([L, 6.4, 2.7]).translate([0, 0.5, z0])]
    for sg in (0, 1):
        out.append(M.hull_points([(x, y, z) for x in (0.0, L) for (y, z) in ((0.5, z0 + 2.0), (0.5, z0 + 2.7), (0.0, z0 + 2.65))]) if sg == 0 else
                   M.hull_points([(x, y, z) for x in (0.0, L) for (y, z) in ((6.9, z0 + 2.0), (6.9, z0 + 2.7), (7.4, z0 + 2.65))]))
    for i in range(n):
        x = L * (i + 0.5) / n
        h, r = (6.6, 3.1) if i % 2 == 0 else (5.6, 2.9)
        z = 0.0
        lay = []
        while z < h:
            t = z / h
            rr = r * math.sqrt(max(0.05, 1 - max(0.0, t - 0.22) ** 2 / 0.61))
            lay.append(M.cylinder(0.42, rr - 0.22, rr, 28).translate([x, 3.7, z0 + 3.98 + z]))
            lay.append(M.cylinder(0.42, rr, max(rr - 0.3, 0.3), 28).translate([x, 3.7, z0 + 3.98 + z + 0.4]))
            z += 0.8
        s = union(lay)
        s = s - M.cube([1.5, 2.0, 1.2]).translate([x - 0.75, 3.7 - r - 0.6, z0 + 4.4])
        out.append(s)
    return union(out)


def cabbages(L, W, seed=0, rows=2, pitch=4.3):
    """A kitchen-garden bed (stands on z = 0): turned earth in a crooked frame of split logs, rows of cabbages above it
    (``change`` at 1.6)."""
    rng = np.random.default_rng(seed)
    o = poly([(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)), (L + rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)), (L + rng.uniform(-0.6, 0.6), W + rng.uniform(-0.5, 0.5)), (rng.uniform(-0.6, 0.6), W + rng.uniform(-0.5, 0.5))])
    m = slab(o, 0.0, 1.0) + slab(o - o.offset(-1.3, MIT, 4.0), 0.0, 1.6)
    n = int((L - 4.0) / pitch) + 1
    for j in range(rows):
        y = W * (j + 0.5) / rows
        m = m + M.cube([L - 3.2, 2.2, 0.41]).translate([1.6, y - 1.1, 0.99])
        for i in range(n):
            x = 2.6 + (L - 5.2) * i / max(1, n - 1) + rng.uniform(-0.3, 0.3)
            m = m + dome((x, y + rng.uniform(-0.2, 0.2)), 1.75, 1.7, rng.uniform(1.9, 2.6), 1.38, int(rng.integers(900)), rough=0.2, bumps=0.45, bump=0.9, nu=22, nv=8)
    return m
