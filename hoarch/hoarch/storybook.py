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


def hat(c, r, zs, h, lean=(9.0, -3.0), wave=1.4, pitch=2.2, seed=5, edge=2.4, tip=0.9):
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
        rr = max(0.4, r * (1 - z_) ** 1.62 * 0.985 - 2.6 - 2.6 * max(0, 0.18 - z_) / 0.18)
        hol.append(np.stack([c[0] + lean[0] * z_ ** 2.2 + rr * np.cos(th), c[1] + lean[1] * z_ ** 2 + rr * np.sin(th),
                             np.full_like(th, zs - 0.5 if z_ == 0 else zs + (h - edge) * z_ - 0.4)], -1))
    hollow = union([M.hull_points(np.concatenate([hol[j], hol[j + 1]])) for j in range(len(hol) - 1)])
    return m, hollow, np.array([c[0] + lean[0], c[1] + lean[1], zs + h])
