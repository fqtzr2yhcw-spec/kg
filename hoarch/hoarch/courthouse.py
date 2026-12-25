"""Ornament for a county courthouse of about 1895 (hoarch.buildings.bowdry): original drawing. What grows, walks and is argued over in the
county is carved into the stone: cotton, pecans, corn and sunflowers, a longhorn, a mockingbird, an owl, a rabbit, the judge himself, his
scales, the sheriff's badge, a horseshoe. Quarry-faced blocks inside a chiselled margin, two courses to every smooth band; counterchanged
blocks under the gutter; a gable of chequered stone; a clock, a bell and an eagle; block letters with cut corners.

Everything flat lies in the plane (u to the right, v up), w toward the viewer. No stroke under 0.8 mm where it stands free.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, rect, revolve, slab, union
from .desertdeco import CLR, GL, PL, _spline, line, main_, open_
from .emporium import blade, both, mir, oval, soft, wrap
from .ornament import ext
from .textile import _insert, band

MIT, RND = JoinType.Miter, JoinType.Round


def ray(c, a, r0, r1, w0, w1=None):
    """A tapering bar on the bearing ``a`` (degrees) from ``r0`` to ``r1``."""
    w1 = w0 if w1 is None else w1
    a = math.radians(a)
    d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array(c, float)
    return poly([tuple(c + d * r0 - s * w0 / 2), tuple(c + d * r1 - s * w1 / 2), tuple(c + d * r1 + s * w1 / 2), tuple(c + d * r0 + s * w0 / 2)])


def star(c, r, k=0.42, n=5):
    a = [math.pi / 2 + math.pi * i / n for i in range(2 * n)]
    return poly([(c[0] + (r if i % 2 == 0 else r * k) * math.cos(t), c[1] + (r if i % 2 == 0 else r * k) * math.sin(t)) for i, t in enumerate(a)])


def arch(w, spring, n=48):
    """An opening ``w`` wide with a round head that springs ``spring`` up."""
    return rect(-w / 2, 0, w / 2, spring) + circle((0, spring), w / 2, n)


# ------------------------------------------------------------------ what is carved: each about u = 0, 6.4 high, in three levels
def _boll():
    lobes = [(-1.45, 3.1), (1.45, 3.1), (-1.15, 5.0), (1.15, 5.0), (0.0, 3.9)]
    a = cs_union([circle(p, 1.4, 20) for p in lobes]) + both(blade((0.2, 1.5), 22, 3.2, 1.7, 40)) + rect(-0.5, 0, 0.5, 2.2) + both(blade((0.1, 1.3), 62, 2.6, 1.3, 10))
    return a, cs_union([circle(p, 0.98, 18) for p in lobes[:4]]) + circle(lobes[4], 0.5, 12), None


def _pecan():
    nuts = [oval(1.05, 1.85, (0, 1.9)), oval(1.05, 1.75, (-2.15, 2.9), turn=-24), oval(1.05, 1.75, (2.15, 2.9), turn=24)]
    a = cs_union(nuts) + both(blade((0.2, 4.9), 14, 3.2, 1.7, -20)) + both(blade((0.2, 5.0), 52, 1.9, 1.3, -10)) + rect(-0.45, 3.4, 0.45, 5.6)
    b = cs_union([n.offset(-0.36, RND, 2.0, 16) for n in nuts])
    return a, b, cs_union([oval(0.34, 1.0, (0, 1.9))])


def _longhorn():
    sk = poly([(-1.35, 4.9), (1.35, 4.9), (1.15, 3.4), (0.75, 1.6), (0.95, 0.5), (0.5, 0.0), (-0.5, 0.0), (-0.95, 0.5), (-0.75, 1.6), (-1.15, 3.4)])
    horn = both(band([(0.6, 4.6), (2.0, 4.35), (3.1, 4.8), (3.55, 6.2)], (0.62, 0.6, 0.52, 0.36), 6)) + both(blade((1.0, 3.9), -20, 1.9, 1.0, 0))
    b = sk.offset(-0.3, MIT, 4.0) - both(circle((0.62, 3.3), 0.34, 12)) + both(band([(0.5, 4.65), (2.0, 4.4), (3.05, 4.85), (3.4, 5.8)], (0.36, 0.34, 0.3, 0.25), 6))
    return sk + horn, b, None


def _owl():
    b0 = oval(2.0, 2.75, (0, 2.75)) + both(poly([(0.4, 5.0), (1.75, 6.4), (1.9, 4.2)])) + rect(-1.5, 3.4, 1.5, 5.4)
    eye = both(circle((0.92, 4.25), 1.0, 20) - circle((0.92, 4.25), 0.42, 12))
    br = cs_union([both(oval(0.42, 0.32, (0.5, 1.6 + 0.9 * k))) for k in range(2)]) + both(blade((1.7, 3.0), -100, 2.6, 1.0, -10))
    return b0, eye + br + poly([(-0.42, 3.9), (0.42, 3.9), (0, 2.9)]), poly([(-0.42, 4.0), (0.42, 4.0), (0, 3.0)])


def _mocker():
    body = oval(2.05, 1.3, (0.1, 3.3), turn=38) + circle((1.55, 5.0), 1.1, 20) + poly([(2.3, 5.5), (3.5, 5.1), (2.3, 4.6)])
    tail = poly([(-0.9, 2.2), (-0.2, 3.4), (-2.6, 6.0), (-3.4, 5.3)])
    perch = band([(-3.0, 0.7), (-0.6, 1.1), (3.0, 0.6)], 0.5, 6) + rect(-0.2, 0.8, 0.6, 2.6) + blade((1.6, 0.9), 76, 3.0, 1.2, 0) + blade((-1.9, 0.8), 92, 3.1, 1.2, 0)
    wing = oval(1.5, 0.72, (-0.25, 3.35), turn=38) + (circle((1.55, 5.0), 0.72, 16) - circle((1.75, 5.15), 0.32, 10))
    return body + tail + perch, wing, None


def _scales():
    a = rect(-0.5, 0.6, 0.5, 6.2) + rect(-1.6, 0, 1.6, 0.8) + band([(-3.1, 5.0), (0, 5.5), (3.1, 5.0)], 0.45, 6) + circle((0, 5.9), 0.75, 16)
    pan = both((circle((2.35, 2.4), 1.35, 24) ^ rect(-9, 0, 9, 2.4)) + poly([(1.15, 2.3), (3.55, 2.3), (2.35, 5.0)]))
    return a + pan, both((circle((2.35, 2.3), 0.95, 20) ^ rect(-9, 0, 9, 2.2))) + rect(-0.3, 0.6, 0.3, 5.4) + circle((0, 5.9), 0.45, 12), None


def _sunflower():
    c = (0, 3.2)
    pet = cs_union([ray(c, 360 * k / 12, 1.2, 3.1, 1.0, 0.75) + circle((c[0] + 2.75 * math.cos(math.tau * k / 12), c[1] + 2.75 * math.sin(math.tau * k / 12)), 0.42, 10) for k in range(12)])
    d = circle(c, 1.7, 24)
    seeds = cs_union([circle((c[0] + 1.05 * math.cos(math.tau * k / 6), c[1] + 1.05 * math.sin(math.tau * k / 6)), 0.34, 8) for k in range(6)]) + circle(c, 0.36, 8)
    return pet + d, d, seeds


def _judge():
    hair = cs_union([circle(p, 0.95, 14) for p in [(-1.7, 5.0), (1.7, 5.0), (-0.75, 5.6), (0.75, 5.6), (-1.95, 3.8), (1.95, 3.8), (-1.9, 2.6), (1.9, 2.6)]]) + oval(1.75, 2.4, (0, 3.6)) + poly([(-1.5, 2.4), (1.5, 2.4), (0.6, 0.0), (-0.6, 0.0)])
    face = oval(1.2, 1.7, (0, 3.9)) - both(oval(0.36, 0.26, (0.55, 4.25)))
    return hair, face + poly([(-1.1, 2.6), (1.1, 2.6), (0.4, 0.5), (-0.4, 0.5)]), rect(-0.28, 3.3, 0.28, 4.6) + both(blade((0.0, 3.05), -12, 1.3, 0.7, -20)) + both(band([(0.2, 4.75), (0.95, 4.8)], 0.22, 3))


def _corn():
    ear = oval(1.35, 2.9, (0, 3.4))
    husk = both(blade((0.3, 0.3), 58, 4.6, 1.7, 24)) + rect(-0.6, 0, 0.6, 1.2)
    k = cs_union([rect(u - 0.36, v - 0.36, u + 0.36, v + 0.36) for v in np.arange(1.6, 6.2, 0.92) for u in (-0.9, 0.0, 0.9)]) ^ ear.offset(-0.2, RND, 2.0, 16)
    return ear + husk, k, None


def _badge():
    c = (0, 3.1)
    s = star(c, 3.0, 0.45) + cs_union([circle((c[0] + 2.75 * math.cos(math.pi / 2 + math.tau * k / 5), c[1] + 2.75 * math.sin(math.pi / 2 + math.tau * k / 5)), 0.6, 14) for k in range(5)])
    return s, (circle(c, 1.35, 20) - circle(c, 0.75, 16)), circle(c, 0.45, 12)


def _rabbit():
    h = oval(1.5, 1.7, (0, 1.75)) + both(oval(0.68, 1.9, (0.95, 4.5), turn=-12))
    return h, both(oval(0.34, 1.35, (0.98, 4.6), turn=-12)) + (oval(1.05, 1.15, (0, 1.65)) - both(circle((0.55, 2.15), 0.33, 10))), circle((0, 1.35), 0.38, 10) + both(band([(0.25, 1.05), (1.3, 0.9)], 0.2, 3))


def _shoe():
    t = np.radians(np.linspace(-62, 242, 25))
    P = np.c_[2.05 * np.cos(t), 3.3 + 2.3 * np.sin(t)]
    u = band(P, (0.62, 0.8, 0.86, 0.8, 0.62), 2)
    holes = cs_union([circle((2.05 * math.cos(a), 3.3 + 2.3 * math.sin(a)), 0.34, 8) for a in np.radians([-28, 12, 52, 128, 168, 208])])
    return u + star((0, 3.2), 0.95), u.offset(-0.28, RND, 2.0, 12) - holes, None


MOTIFS = dict(boll=_boll, pecan=_pecan, longhorn=_longhorn, owl=_owl, mocker=_mocker, scales=_scales, sunflower=_sunflower, judge=_judge, corn=_corn, badge=_badge, rabbit=_rabbit, shoe=_shoe)


def motif(k, s=1.0, d=0.5, w0=0.0, at=(0.0, 0.0)):
    """The carving ``k`` as a solid on the plane ``w0``, each of its levels ``d`` proud of the last."""
    a, b, c = MOTIFS[k]()
    f = lambda q: open_(q.scale((s, s)), 0.2).translate(at)
    m = ext(f(a), w0 - 0.1, w0 + d)
    if b is not None:
        m = m + ext(f(b), w0 + d - 0.1, w0 + 2 * d)
    if c is not None:
        m = m + ext(f(c ^ (a if b is None else a)), w0 + d - 0.1, w0 + 3 * d)
    return m


# ------------------------------------------------------------------ letters: one stroke, corners cut
_G = {"A": (.80, [[(0, 0), (0, .72), (.28, 1), (.72, 1), (1, .72), (1, 0)], [(0, .42), (1, .42)]]), "B": (.74, [[(0, 0), (0, 1), (.74, 1), (1, .80), (1, .68), (.78, .53), (1, .36), (1, .20), (.74, 0), (0, 0)], [(0, .53), (.78, .53)]]),
      "C": (.76, [[(1, .66), (1, .76), (.72, 1), (.28, 1), (0, .74), (0, .26), (.28, 0), (.72, 0), (1, .24), (1, .34)]]), "D": (.76, [[(0, 0), (0, 1), (.66, 1), (1, .72), (1, .28), (.66, 0), (0, 0)]]),
      "E": (.64, [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, .52), (.80, .52)]]), "F": (.62, [[(1, 1), (0, 1), (0, 0)], [(0, .50), (.80, .50)]]),
      "G": (.78, [[(1, .76), (.72, 1), (.28, 1), (0, .74), (0, .26), (.28, 0), (.72, 0), (1, .24), (1, .48), (.58, .48)]]), "H": (.76, [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, .52), (1, .52)]]),
      "I": (.10, [[(.5, 0), (.5, 1)]]), "J": (.62, [[(1, 1), (1, .26), (.70, 0), (.28, 0), (0, .26)]]), "K": (.74, [[(0, 0), (0, 1)], [(1, 1), (.08, .46)], [(.30, .60), (1, 0)]]),
      "L": (.60, [[(0, 1), (0, 0), (1, 0)]]), "N": (.80, [[(0, 0), (0, 1), (1, 0), (1, 1)]]), "O": (.78, [[(.28, 1), (.72, 1), (1, .72), (1, .28), (.72, 0), (.28, 0), (0, .28), (0, .72), (.28, 1)]]),
      "R": (.74, [[(0, 0), (0, 1), (.72, 1), (1, .78), (1, .62), (.72, .44), (0, .44)], [(.52, .44), (1, 0)]]), "S": (.70, [[(1, .78), (.72, 1), (.26, 1), (0, .80), (0, .66), (.24, .52), (.76, .48), (1, .34), (1, .20), (.74, 0), (.26, 0), (0, .22)]]),
      "T": (.74, [[(0, 1), (1, 1)], [(.5, 1), (.5, 0)]]), "U": (.76, [[(0, 1), (0, .28), (.28, 0), (.72, 0), (1, .28), (1, 1)]]), "W": (1.12, [[(0, 1), (.22, 0), (.5, .74), (.78, 0), (1, 1)]]),
      "X": (.76, [[(0, 0), (1, 1)], [(0, 1), (1, 0)]]), "Y": (.76, [[(0, 1), (.5, .46), (1, 1)], [(.5, .46), (.5, 0)]]), "1": (.30, [[(0, .76), (.9, 1), (.9, 0)]]),
      "5": (.66, [[(.95, 1), (.05, 1), (.05, .56), (.70, .60), (1, .42), (1, .20), (.70, 0), (.26, 0), (0, .20)]]), "8": (.70, [[(.26, 1), (.74, 1), (.96, .84), (.96, .68), (.74, .53), (.26, .53), (.04, .68), (.04, .84), (.26, 1)], [(.26, .53), (.74, .53), (1, .36), (1, .18), (.74, 0), (.26, 0), (0, .18), (0, .36), (.26, .53)]]),
      "9": (.70, [[(1, .60), (.74, .44), (.26, .44), (0, .62), (0, .82), (.26, 1), (.74, 1), (1, .82), (1, .24), (.74, 0), (.26, 0), (0, .16)]])}


def text(s, h, t=0.9, gap=0.85, space=0.46, wide=1.0):
    """(words ``h`` high on the line v = 0, their width), strokes ``t`` wide."""
    x, out = 0.0, []
    for ch in s:
        if ch == " ":
            x += space * h
            continue
        w, L = _G[ch]
        W = max(w * h * wide, t)
        f = lambda p: (x + t / 2 + p[0] * (W - t), t / 2 + p[1] * (h - t))
        out += [line([f(p) for p in q], t) + cs_union([circle(f(p), t / 2, 12) for p in q[1:-1]]) for q in L]
        x += W + gap
    return cs_union(out) ^ rect(-1, 0, x + 1, h), x - gap


def centred(s, h, c=(0.0, 0.0), **kw):
    q, w = text(s, h, **kw)
    return q.translate((c[0] - w / 2, c[1])), w


# ------------------------------------------------------------------ stone
class Run:
    """A stretch of a plan's outline between two sharp corners, straight or bent: ``at(u, w)`` is the point u along it and w out from it."""

    def __init__(self, P):
        P = np.asarray(P, float)
        d = np.diff(P, axis=0)
        L = np.linalg.norm(d, axis=1)
        n = np.c_[d[:, 1], -d[:, 0]] / L[:, None]
        N = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]])
        N = N / np.maximum((N[:, 0] ** 2 + N[:, 1] ** 2) ** 0.5, 1e-9)[:, None]
        self.P, self.N, self.s = P, N, np.r_[0, np.cumsum(L)]
        self.L, self.bent = float(self.s[-1]), len(P) > 2

    def xy(self, u, w):
        f = lambda q: np.interp(u, self.s, q)
        return np.c_[f(self.P[:, 0]) + f(self.N[:, 0]) * w, f(self.P[:, 1]) + f(self.N[:, 1]) * w]

    def at(self, u, w):
        q = self.xy(np.array([u]), np.array([w]))[0]
        return float(q[0]), float(q[1])

    def lay(self, m, z=0.0):
        """What was drawn flat (u, v, w), laid along the run with v up from ``z``."""
        if m.is_empty():
            return m
        m = m.refine_to_length(1.2) if self.bent else m

        def f(v):
            v = np.asarray(v)
            return np.c_[self.xy(v[:, 0], v[:, 2]), v[:, 1] + z]
        return _pos(m.warp_batch(f))


def runs(cs, turn=20.0, least=2.0):
    """The outline of ``cs`` (its outer ring) broken at its sharp corners."""
    P = max((np.asarray(p) for p in cs.to_polygons()), key=lambda p: abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])))
    keep = np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > 0.02
    P = P[keep]
    d = np.roll(P, -1, 0) - P
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    t = np.abs((a - np.roll(a, 1) + 180) % 360 - 180)
    # a corner is a sharp turn, or where a long straight meets a short facet
    L = np.linalg.norm(d, axis=1)
    lone = (L > 4.0) | (np.roll(L, 1) > 4.0)
    c = [i for i in range(len(P)) if t[i] > turn or (lone[i] and t[i] > 0.5)]
    out = []
    if not c:                                                   # a whole circle
        return [Run(np.vstack([P, P[:1]]))]
    for i, j in zip(c, c[1:] + [c[0] + len(P)]):
        r = Run([P[k % len(P)] for k in range(i, j + 1)])
        if r.L >= least:
            out.append(r)
    return out


def rockface(at, L, z0, courses, seed=1, size=(5.4, 9.6), proud=0.62):
    """Quarry-faced stone on a wall ``L`` long: every "r" course a row of blocks, each a boss of its own few facets inside a chiselled margin;
    every "b" course a smooth band. ``at(u, w)`` gives the plan point."""
    rng = np.random.default_rng(seed)
    out = []
    z = z0
    hull = lambda P: M.hull_points([(*at(u, w), v) for u, v, w in P])
    for h, kind in courses:
        u = 0.0
        first = True
        while u < L - 0.01:
            q = rng.uniform(*size) * (1.45 if kind == "b" else 1.0) * (rng.uniform(0.5, 0.9) if first else 1.0)
            first = False
            if L - u - q < size[0] * 0.6:
                q = L - u
            a, b, c, d = u + 0.22, u + q - 0.22, z + 0.2, z + h - 0.2
            if kind == "b":
                out.append(hull([(p, r, w) for p in np.linspace(a, b, 3) for r, w in ((c, -0.1), (d, -0.1), (c + 0.4, 0.42), (d, 0.42))]))
            else:
                out.append(hull([(p, r, w) for p in np.linspace(a, b, 3) for r in (c, d) for w in (-0.1, 0.2)]))
                e, f, g, i = a + 0.45, b - 0.45, c + 0.4, d - 0.4
                k = 2 if q < 7 else 3
                P = [(p, r, 0.15) for p in (e, (e + f) / 2, f) for r in (g, i)]
                for j in range(k):
                    P.append((e + (f - e) * (j + rng.uniform(0.25, 0.75)) / k, g + (i - g) * rng.uniform(0.35, 0.72), 0.2 + proud * rng.uniform(0.62, 1.0)))
                    P.append((e + (f - e) * (j + rng.uniform(0.2, 0.8)) / k, g + (i - g) * rng.uniform(0.28, 0.8), 0.2 + proud * rng.uniform(0.35, 0.8)))
                out.append(hull(P))
            u += q
        z += h
    return union([m for m in out if m.volume() > 1e-4])


# ------------------------------------------------------------------ windows: a different head to each floor
def _panes(w, h, cols, rows, bar=0.7, rail=1.0, split=None):
    b = [rect(-w / 2 + w * k / cols - bar / 2, -1, -w / 2 + w * k / cols + bar / 2, h) for k in range(1, cols)]
    b += [rect(-w, h * k / rows - bar / 2, w, h * k / rows + bar / 2) for k in range(1, rows)]
    return cs_union(b) if b else CS()


def win_county(k, w=8.0, h=19.6):
    """The ground floor: a square light under one great gabled lintel stone, a wreath on it round one thing out of the county; long and short jambs."""
    op = rect(-w / 2, 0, w / 2, h)
    ins = op.offset(-0.4, MIT, 4.0)
    x = w / 2 + 1.5
    bars = rect(-0.4, 0, 0.4, h) + rect(-w, h * 0.66 - 0.55, w, h * 0.66 + 0.55) + rect(-w, h * 0.33 - 0.35, w, h * 0.33 + 0.35)
    lt = poly([(-x, h - 0.6), (x, h - 0.6), (x, h + 2.4), (2.6, h + 5.6), (-2.6, h + 5.6), (-x, h + 2.4)])
    jm = cs_union([both(rect(w / 2 - 0.4, 0.3 + 3.2 * i, w / 2 + (1.5 if i % 2 == 0 else 0.9), 3.1 + 3.2 * i)) for i in range(6)])
    back = both(rect(w / 2 - 0.4, 0, w / 2 + 1.5, h))
    sill = rect(-x, -1.6, x, 0.2)
    ft = both(poly([(w / 2 - 1.4, -1.5), (w / 2 + 1.0, -1.5), (w / 2 + 0.4, -3.0), (w / 2 - 0.8, -3.0)]))
    rim = lt - lt.offset(-0.6, MIT, 4.0)
    sp = both(blade((2.4, h + 1.7), 8, 2.6, 1.15, 22)) + both(blade((2.3, h + 0.9), -4, 2.9, 0.95, 8))
    a, b, c = MOTIFS[k]()
    f = lambda q: open_(q.scale((0.66, 0.66)), 0.18).translate((0, h + 0.55))
    fr = [(back - ins, 0.0, 0.6), (jm - ins, 0.59, 1.2), (lt - ins, 0.0, 1.0), (rim - ins, 0.99, 1.4), (sp, 0.99, 1.4), (f(a), 0.99, 1.6), (f(b), 1.59, 2.0), (sill, 0.0, 2.0), (ft, 0.0, 1.4)]
    return _insert(op, bars, fr, cs_union([back, lt, sill, ft, op]))


def win_court(w=7.2, p=9.6, sp=17.8):
    """The court room's three lights: round arches on granite-plain colonettes under one label, cotton in the spandrels, its ends a pair of owls."""
    r = w / 2
    X = (-p, 0.0, p)
    op = cs_union([arch(w, sp).translate((x, 0)) for x in X])
    e = p + r
    ins = op.offset(-0.4, MIT, 4.0)
    cut = rect(-e, 0, e, sp) + op + rect(-p, sp - 1.0, p, sp + r)          # one opening: a point of wall between two arches would start in the air
    up = rect(-60, sp, 60, 99)
    bars = cs_union([rect(x - r, sp * 0.5 - 0.5, x + r, sp * 0.5 + 0.5) + rect(x - r, sp - 0.4, x + r, sp + 0.4) + rect(x - 0.4, 0, x + 0.4, sp) for x in X])
    field = (cs_union([circle((x, sp), r + 2.3, 48) for x in X]) ^ up) + rect(-e - 2.4, -0.1, e + 2.4, sp + 0.1)
    field = field.offset(0.8, RND, 2.0, 16).offset(-0.8, RND, 2.0, 16) + rect(-p, sp, p, sp + r + 0.7)
    vs = cs_union([(circle((x, sp), r + 1.35, 48) - circle((x, sp), r - 0.1, 48)) ^ up for x in X]) - cs_union([ray((x, sp), a, 1, 9, 0.5) for x in X for a in range(18, 180, 24)])
    lab = (cs_union([circle((x, sp), r + 2.3, 48) for x in X]) ^ up)
    lab = lab - cs_union([circle((x, sp), r + 1.75, 48) for x in X]) - rect(-e - 1.4, 0, e + 1.4, sp + 1.6)
    cx = (-p / 2, p / 2, -e - 1.15, e + 1.15)
    col = lambda x: rect(x - 0.62, 1.5, x + 0.62, sp - 3.0)
    cap = lambda x: poly([(x - 0.75, sp - 3.1), (x + 0.75, sp - 3.1), (x + 1.2, sp - 0.6), (x + 1.2, sp), (x - 1.2, sp), (x - 1.2, sp - 0.6)])
    bas = lambda x: rect(x - 1.2, 0, x + 1.2, 1.6)
    drops = cs_union([circle((s * (p / 2), sp + 4.35), 1.05, 16) + both(circle((0.95, 0), 0.75, 14)).translate((s * p / 2, sp + 5.1)) for s in (-1, 1)])
    crest = blade((0.3, sp + r + 1.7), 40, 3.0, 1.3, 40) + blade((-0.3, sp + r + 1.7), 140, 3.0, 1.3, -40) + circle((0, sp + r + 2.6), 1.1, 18)
    sill = rect(-e - 2.8, -1.8, e + 2.8, 0.1)
    bil = cs_union([rect(x - 0.7, -2.9, x + 0.7, -1.7) for x in np.linspace(-e - 1.6, e + 1.6, 12)])
    seat = cs_union([field, sill, bil, crest, op])
    fr = [(field - ins, 0.0, 0.8), (vs - ins, 0.79, 1.4), (lab, 0.79, 1.6), (cs_union([col(x) for x in cx]) - op.offset(0.2, MIT, 4.0), 0.79, 1.4), (cs_union([cap(x) + bas(x) for x in cx]) ^ field, 0.79, 1.8),
          (drops, 0.79, 1.8), (crest, 0.0, 1.2), (circle((0, sp + r + 2.6), 0.6, 14), 1.19, 1.8), (sill, 0.0, 2.0), (bil, 0.0, 1.2)]
    # the mullions between the lights stand on the glass
    mul = cs_union([rect(s * p / 2 - (p - w) / 2 - 0.2, 0, s * p / 2 + (p - w) / 2 + 0.2, sp) for s in (-1, 1)])
    m = _insert(cut, bars + mul + (cut - op.offset(-0.7, MIT, 4.0)), [((field - ins) ^ cut.offset(-0.2, MIT, 4.0), -0.7, 0.01)] + fr, seat)
    return m


def win_bloom(w=8.2, sp=14.6):
    """Over the balconies: the head is half a sunflower, its petals the arch and its seeds the label."""
    r = w / 2
    op = arch(w, sp)
    ins = op.offset(-0.4, MIT, 4.0)
    up = rect(-60, sp - 0.6, 60, 99)
    bars = rect(-0.4, 0, 0.4, sp) + rect(-r, sp * 0.5 - 0.5, r, sp * 0.5 + 0.5) + rect(-r, sp - 0.4, r, sp + 0.4) + rect(-0.4, sp, 0.4, sp + 9)
    ring = (circle((0, sp), r + 1.2, 48) ^ up) + both(rect(r - 0.4, 0, r + 1.2, sp))
    pet = cs_union([ray((0, sp), a, r + 0.4, r + 2.9, 1.55, 1.75) + circle(((r + 2.75) * math.cos(math.radians(a)), sp + (r + 2.75) * math.sin(math.radians(a))), 0.86, 14) for a in np.linspace(4, 176, 9)])
    pet = pet ^ rect(-r - 3.4, sp - 0.6, r + 3.4, 99)
    vein = cs_union([ray((0, sp), a, r + 1.7, r + 2.9, 0.5) for a in np.linspace(4, 176, 9)])
    seed = cs_union([circle(((r + 0.62) * math.cos(a), sp + (r + 0.62) * math.sin(a)), 0.46, 10) for a in np.radians(np.linspace(0, 180, 13))])
    imp = both(rect(r - 0.4, sp - 2.2, r + 2.6, sp - 0.5)) + both(poly([(r - 0.4, sp - 3.4), (r + 1.2, sp - 3.4), (r + 2.6, sp - 2.1), (r - 0.4, sp - 2.1)]))
    sill = rect(-r - 2.0, -1.6, r + 2.0, 0.1)
    leaf = both(blade((0.4, -2.2), 8, 4.2, 1.5, 10)) + circle((0, -2.3), 1.0, 16)
    seat = cs_union([ring, pet, imp, sill, leaf, op])
    return _insert(op, bars, [(ring - ins, 0.0, 0.8), (pet - ins, 0.0, 1.0), (vein, 0.99, 1.4), (seed, 0.79, 1.4), (imp - ins, 0.0, 1.4), (sill, 0.0, 2.0), (leaf, 0.0, 1.2)], seat)


def win_horns(w=8.0, h=18.4):
    """On the porches: a low arch with a longhorn's skull for its key and the horns for its label."""
    rise = 1.8
    x = np.linspace(-w / 2, w / 2, 17)
    op = poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], np.c_[x, h - rise + rise * (1 - (2 * x / w) ** 2)][::-1]]))
    ins = op.offset(-0.4, MIT, 4.0)
    bars = rect(-0.4, 0, 0.4, h * 0.62) + rect(-w, h * 0.62 - 0.55, w, h * 0.62 + 0.55) + rect(-w, h * 0.31 - 0.35, w, h * 0.31 + 0.35) + rect(-0.4, h * 0.62, 0.4, h)
    bk = op.offset(1.3, MIT, 4.0) ^ rect(-60, 0, 60, 99)
    horn = both(band([(0.4, h + 1.6), (2.6, h + 1.0), (4.8, h + 1.0), (5.5, h + 3.2)], (0.85, 0.8, 0.68, 0.4), 8))
    sk = poly([(-1.4, h + 2.7), (1.4, h + 2.7), (1.1, h + 0.6), (0.7, h - 1.2), (-0.7, h - 1.2), (-1.1, h + 0.6)])
    eye = both(circle((0.62, h + 1.2), 0.36, 10))
    sill = rect(-w / 2 - 1.7, -1.5, w / 2 + 1.7, 0.1)
    rp = cs_union([both(circle((w / 2 + 0.75, v), 0.55, 12)) for v in np.arange(1.0, h - rise, 1.5)])
    seat = cs_union([bk, horn, sk, sill, op])
    return _insert(op, bars, [(bk - ins, 0.0, 0.8), (rp, 0.79, 1.3), (horn - ins, 0.0, 1.6), (sk - ins, 0.0, 1.6), (sk.offset(-0.35, MIT, 4.0) - eye - ins, 1.59, 2.2), (sill, 0.0, 1.8)], seat)


def win_key(w=2.6, h=11.0, r=2.0):
    """The stair's lights: keyholes."""
    op = rect(-w / 2, 0, w / 2, h) + circle((0, h), r, 32)
    ins = op.offset(-0.35, MIT, 4.0)
    bars = cs_union([rect(-w, v - 0.4, w, v + 0.4) for v in (3.4, 7.0)])
    f = op.offset(1.05, RND, 2.0, 24) ^ rect(-9, 0, 9, 99)
    sill = rect(-w / 2 - 1.7, -1.4, w / 2 + 1.7, 0.1)
    return _insert(op, bars, [(f - ins, 0.0, 1.0), (circle((0, h + r + 1.1), 0.8, 14), 0.0, 1.4), (sill, 0.0, 1.4)], cs_union([f, sill, circle((0, h + r + 1.1), 0.8, 14), op]))


def door_court(w=11.4, sp=18.4):
    """The way in: a pair of doors, a star of cotton and corn on their panels, half a sun over them, corded jambs, and the judge on the keystone."""
    r = w / 2
    op = arch(w, sp)
    ins = op.offset(-0.4, MIT, 4.0)
    up = rect(-60, sp, 60, 99)
    lights = both(rect(1.0, 9.4, 4.5, 15.8) - cs_union([rect(0, 12.2, 9, 13.0)]))
    fan = ((circle((0, sp + 0.8), r - 1.0, 48) - circle((0, sp + 0.8), 1.7, 24)) ^ rect(-60, sp + 0.8, 60, 99) ^ op.offset(-0.95, MIT, 4.0)) - cs_union([ray((0, sp + 0.8), a, 0.5, 9, 0.85) for a in (45, 90, 135)])
    leaf = op - lights - fan
    split = rect(-0.25, 0.6, 0.25, sp - 1.0)
    pan = both(rect(1.0, 1.6, 4.6, 8.2))
    ap = lambda q: q
    rel = both(oval(0.8, 1.35, (2.8, 6.0)) + blade((2.8, 2.4), 60, 2.7, 1.1, 20) + blade((2.8, 2.4), 120, 2.7, 1.1, -20) + rect(2.4, 2.0, 3.2, 5.4))
    rail = rect(-r, sp - 0.9, r, sp + 0.7) + both(rect(0.28, 0.0, 0.95, sp))
    jam = both(rect(r - 0.4, 0, r + 2.2, sp)) + ((circle((0, sp), r + 2.2, 56)) ^ up)
    cord = both(cs_union([poly([(r + 0.35, v), (r + 1.95, v + 1.1), (r + 1.95, v + 2.1), (r + 0.35, v + 1.0)]) for v in np.arange(1.9, sp - 3.2, 1.75)]))
    rib = cs_union([ray((0, sp), a, r + 0.35, r + 1.95, 1.0, 1.3) for a in np.linspace(8, 172, 15) if abs(a - 90) > 14])
    cap = both(poly([(r - 0.3, sp - 1.6), (r + 2.3, sp - 1.6), (r + 2.9, sp - 0.6), (r + 2.9, sp + 0.4), (r - 0.3, sp + 0.4)])) + both(rect(r - 0.3, 0, r + 2.7, 1.8))
    key = poly([(-1.7, sp + r - 0.5), (1.7, sp + r - 0.5), (2.5, sp + r + 4.4), (-2.5, sp + r + 4.4)])
    a, b, c = _judge()
    f = lambda q: open_(q.scale((0.72, 0.72)), 0.18).translate((0, sp + r - 0.3))
    seat = cs_union([jam, cap, key, op])
    fr = [(leaf ^ rail, -0.65, -0.2), ((pan - pan.offset(-0.5, MIT, 4.0)), -0.65, -0.2), (rel, -0.65, -0.1), (jam - ins, 0.0, 0.8), (cord, 0.79, 1.4), (rib, 0.79, 1.4), (cap - ins, 0.0, 1.8), (key - ins, 0.0, 1.4), (f(a), 1.39, 1.8), (f(b), 1.79, 2.2), (f(c), 1.79, 2.6)]
    m = _insert(op, leaf - split, fr, seat, floor=0.5)
    return m


# ------------------------------------------------------------------ the porches
def capital(k, h=6.4, a=3.3, b=2.35):
    """A square block carved on its four faces with ``k``, widening from the shaft to a chamfered abacus; the neck at z = 0, its top at h + 1.2."""
    m = M.hull_points([(x * a, y * a, h + 0.05) for x in (-1, 1) for y in (-1, 1)] + [(b * math.cos(t), b * math.sin(t), -0.05) for t in np.linspace(0, math.tau, 17)[:-1]])
    f = motif(k, 0.93, 0.36, 0.0, (0, 0.25))
    s = (a - b) / h
    T = np.array([[1.0, 0, 0, 0], [0, -s, -1.0, -b + 0.12], [0, 1.0, 0, 0]])                       # drawn upright on a face that leans out
    f = f.transform(T)
    if f.volume() < 0:
        f = f.mirror((1, 0, 0))
    ab = M.hull_points([(x * q, y * q, z) for x in (-1, 1) for y in (-1, 1) for q, z in ((a + 0.1, h), (a + 0.65, h + 0.5), (a + 0.65, h + 1.2))])
    lim = M.hull_points([(x * q, y * q, z) for x in (-1, 1) for y in (-1, 1) for q, z in ((b + 1.0, -0.6), (a + 0.95, h), (a + 0.65, h + 1.2))])
    return ((m + union([f.rotate([0, 0, 90.0 * i]) for i in range(4)])) ^ lim) + ab


def column(k, z0, zt, r=2.3):
    """(capital and neck, shaft with its base and peg) of a column from the floor ``z0`` to the top of its abacus ``zt``; the colours part in the neck's ring."""
    zc = zt - 7.6
    c = capital(k).translate([0, 0, zc])
    neck = revolve([(0, zc - 1.2), (2.5, zc - 1.2), (3.0, zc - 0.8), (3.0, zc - 0.2), (2.5, zc + 0.2), (0, zc + 0.2)], 40)
    sh = revolve([(0, z0 - 1.3), (1.3, z0 - 1.3), (1.5, z0 - 1.1), (1.5, z0), (3.3, z0), (3.3, z0 + 1.0), (2.75, z0 + 1.2), (2.75, z0 + 1.6), (3.0, z0 + 1.9), (3.0, z0 + 2.3), (2.4, z0 + 2.9), (r, z0 + 3.4), (r - 0.12, zc - 2.0), (2.5, zc - 1.2), (0, zc - 1.2)], 40)
    pl = box([-3.3, -3.3, z0], [3.3, 3.3, z0 + 1.0])
    return c + neck + sh + pl


def vine(L, h, seed=0, p=11.0):
    """The porches' frieze: a cotton stalk that waves along the stone, a boll in one bend and a leaf in the next."""
    n = max(1, round(L / p))
    q = L / n
    x = np.linspace(0, L, 10 * n + 1)
    y = lambda t: h * 0.5 + h * 0.24 * np.sin(math.pi * np.asarray(t) / q + math.pi * (seed % 2))
    out = [band(np.c_[x, y(x)], 0.45, 2)]
    for k in range(n):
        s = -1 if (k + seed) % 2 == 0 else 1
        c = np.array((q * (k + 0.5), h * 0.5 - s * -h * 0.10))
        if k % 2 == 0:
            out += [circle(tuple(c + np.array(d) * h * 0.17), h * 0.155, 14) for d in ((0, 0.95), (0.95, 0.1), (-0.95, 0.1), (0, -0.85))]
            out.append(both(blade((0, 0), 60 * s, h * 0.42, h * 0.16, 30 * s)).translate((c[0], h * 0.5 + s * h * 0.05)))
        else:
            out += [blade((c[0] - h * 0.35, float(y(c[0] - h * 0.35))), s * 40, h * 0.62, h * 0.26, -30 * s), blade((c[0] + h * 0.1, float(y(c[0] + h * 0.1))), s * 100, h * 0.5, h * 0.24, -20 * s), blade((c[0] + h * 0.45, float(y(c[0]))), s * 150, h * 0.45, h * 0.2, 0)]
    return open_(cs_union(out) ^ rect(0.4, 0.25, L - 0.4, h - 0.25), 0.3)


# ------------------------------------------------------------------ the clock, the bell, the eagle
def dial(r=14.6, t=("minute", 60)):
    """A dial in one flat piece: a pale ground, a bezel of twelve blocks at its rim, solid marks and hands at eight minutes to three."""
    g = circle((0, 0), r, 96)
    m = ext(g, 0, 0.8) + ext(g - circle((0, 0), r - 2.2, 96), 0.79, 1.4)
    m = m - ext(cs_union([ray((0, 0), a + 15, r - 1.5, r + 1, 0.6) for a in range(0, 360, 30)]), 0.8, 9)
    q = r - 2.9
    marks = cs_union([ray((0, 0), 90 - 30 * h, q - (3.4 if h % 3 == 0 else 2.4), q, 1.5 if h % 3 == 0 else 1.0) for h in range(12)])
    ring = circle((0, 0), q + 0.7, 96) - circle((0, 0), q - 0.15, 96)
    ang = lambda mm: 90 - 6 * mm
    hand = lambda a, L, w: ray((0, 0), a, -2.0, L * 0.62, w * 0.8, w) + ray((0, 0), a, L * 0.6, L, w * 1.7, 0.8)
    hm, hh = ang(52), 90 - 30 * (2 + 52 / 60)
    hands = hand(hm, q - 0.8, 1.2) + hand(hh, q - 4.4, 1.6) + circle((0, 0), 1.5, 24)
    dark = ring + marks
    m = m + ext(dark, 0.79, 2.0) + ext(hands, 0.79, 2.4)
    return m


def bell():
    """The bell, hung mouth down from a headstock that is one with it."""
    p = [(0, 0.0), (8.6, 0.0), (9.0, 0.6), (8.7, 1.6), (7.2, 4.2), (6.2, 7.6), (5.7, 11.0), (4.9, 13.2), (3.2, 14.4), (3.0, 15.4), (0, 15.4)]
    m = revolve(p, 72)
    for z in (2.6, 11.6):
        m = m + revolve([(0, z), (8.0 if z < 5 else 5.7, z), (8.55 if z < 5 else 5.95, z + 0.4), (8.0 if z < 5 else 5.3, z + 1.2), (0, z + 1.2)], 72)
    return m + box([-14.0, -2.4, 15.0], [14.0, 2.4, 19.0]) - box([-14.1, -3, 14.9], [-11.6, 3, 16.6]) - box([11.6, -3, 14.9], [14.1, 3, 16.6])


def bell_frame(half=22.0, zs=16.6):
    """What the bell hangs in: a floor and two boarded trestles with a saddle in the top of each."""
    m = slab(rect(-half, -half, half, half), 0, 1.6)
    q = [(-9.0, 0), (9.0, 0), (3.8, zs + 2.4), (-3.8, zs + 2.4)]
    for s in (-1, 1):
        t = ext(poly(q) - rect(-2.6, zs, 2.6, 99) , 0, 2.4)
        t = t + ext(poly(q) - poly(q).offset(-1.4, MIT, 4.0) - rect(-2.6, zs, 2.6, 99), 2.3, 3.0)
        A = np.array([[0, 0, float(s), s * 11.6], [1.0, 0, 0, 0], [0, 1.0, 0, 1.5]])
        t = t.transform(A)
        m = m + (t if t.volume() > 0 else t.mirror((0, 0, 1)))
    return main_(m)


def eagle():
    """An eagle on a ball, a drum and a plug that goes down into the roof, wings lifted and spread; solid throughout."""
    post = revolve([(0, -4.0), (2.6, -4.0), (2.6, -1.2), (3.8, 0.0), (4.6, 0.0), (4.6, 1.0), (3.4, 2.2), (2.9, 4.2), (4.0, 5.4), (4.0, 6.0), (2.6, 6.8), (0, 6.8)], 48) + M.sphere(3.4, 40).translate([0, 0, 8.6])
    bl = lambda p, r, s=(1, 1, 1): M.sphere(r, 24).scale(s).translate(list(p))
    H = lambda *q: M.hull_points(np.vstack([np.asarray(m.to_mesh().vert_properties)[:, :3] for m in q]).tolist())
    body = H(bl((0, 0.6, 12.4), 2.1), bl((0, -0.7, 16.6), 2.6), bl((0, -1.0, 18.6), 1.7))
    head = H(bl((0, -1.0, 18.8), 1.6), bl((0, -1.7, 20.8), 1.6)) + H(bl((0, -2.6, 20.9), 1.05), bl((0, -3.9, 20.7), 0.55))
    tail = H(bl((0, 1.0, 13.0), 1.7), bl((1.9, 2.4, 10.8), 0.85), bl((-1.9, 2.4, 10.8), 0.85))
    legs = H(bl((1.3, -0.3, 13.0), 1.35), bl((1.4, -0.4, 10.9), 1.1)) + H(bl((-1.3, -0.3, 13.0), 1.35), bl((-1.4, -0.4, 10.9), 1.1))
    # each wing one plate drawn in outline, its quills scalloped along the trailing edge, thickest at the shoulder
    out = [(0.0, 13.0), (1.6, 14.2), (4.4, 16.4), (6.6, 19.0), (7.6, 19.6), (7.7, 20.4), (9.0, 20.6), (8.9, 22.2), (10.2, 22.8), (9.9, 24.4), (11.0, 25.6), (10.4, 26.6), (8.4, 26.2), (6.0, 24.4), (3.6, 21.4), (1.6, 19.4), (0.0, 18.8)]
    wing = ext(poly(out), -1.1, 1.1) + ext(poly([(0.0, 14.6), (4.2, 18.4), (7.4, 22.6), (9.4, 25.6), (8.2, 25.6), (5.8, 23.8), (3.6, 21.0), (0.0, 18.4)]), -1.6, 1.6)
    wing = wing - ext(cs_union([line([(4.0 + 1.5 * k, 16.4 + 1.9 * k), (3.4 + 1.5 * k, 19.4 + 1.5 * k)], 0.45) for k in range(4)]), 1.0, 3.0) - ext(cs_union([line([(4.0 + 1.5 * k, 16.4 + 1.9 * k), (3.4 + 1.5 * k, 19.4 + 1.5 * k)], 0.45) for k in range(4)]), -3.0, -1.0)
    T = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0.6], [0, 1.0, 0, 0]])
    w = _pos(wing.transform(T))
    return main_(post + union([body, head, tail, legs, w, w.mirror((1, 0, 0))]))


def spire(r0, r1, pitch, seed=0, step=0.6, joint=0.5):
    """A round spire in courses that each stand out over the next, every slate cut from its neighbours: (solid, height). ``r0`` at its eave."""
    out, cut, z, r, i = [], [], 0.0, r0, 0
    dr = 0.62
    while r > r1:
        out.append(M.cylinder(pitch + 0.02, r, r - step, 72).translate([0, 0, z]))
        n = max(8, int(round(math.tau * r / 3.3)))
        for j in range(n):
            a = 360.0 * (j + 0.5 * (i % 2) + 0.15 * (i % 3)) / n
            if r > 3.0:
                cut.append((box([r - step - 0.25, -joint / 2, 0.0], [r + 1.0, joint / 2, pitch])).rotate([0, 0, a]).translate([0, 0, z]))
        z, r, i = z + pitch, r - dr, i + 1
    core = union([M.cylinder(pitch + 0.02, max(0.6, r0 - dr * k - step - 0.25), max(0.5, r0 - dr * k - step - 0.45), 72).translate([0, 0, pitch * k]) for k in range(i)])
    return (union(out) - union(cut)) + core, z


# ------------------------------------------------------------------ out on the square
def lamp():
    """A lamp for the head of the steps: a turned standard on a wide base, four globes in one ring round a fifth."""
    m = revolve([(0, -2.4), (1.4, -2.4), (1.4, -0.9), (2.3, 0), (2.7, 0), (2.7, 0.8), (1.9, 1.8), (1.5, 3.2), (1.3, 11.0), (1.9, 11.8), (1.9, 12.4), (2.7, 13.4), (2.7, 14.0), (0, 14.0)], 32)
    return m


def globes():
    return union([M.sphere(1.75, 20).translate([2.0 * math.cos(a), 2.0 * math.sin(a), 15.0]) for a in np.radians([45, 135, 225, 315])] + [M.sphere(1.9, 20).translate([0, 0, 17.0])]) ^ box([-9, -9, 13.9], [9, 9, 30])


def bench():
    """A settee on two solid scrolled ends, 15 long; it prints on the tread under its feet, the seat and the back bridging from end to end."""
    e = poly([(0, 0), (5.2, 0), (5.2, 0.9), (4.6, 2.4), (5.4, 4.0), (5.4, 5.0), (2.2, 5.0), (0.9, 9.2), (-0.6, 9.2), (-0.3, 5.0), (0.6, 2.4)])
    T = np.array([[0, 0, 1.0, 0], [-1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    f = lambda cs, x0, x1: _pos(ext(cs, x0, x1).transform(T))
    m = f(e, 0, 1.4) + f(e, 13.6, 15.0) + f(rect(0.2, 3.6, 5.0, 4.4), 1.0, 14.0)
    bk = poly([(-0.2, 4.0), (1.4, 4.0), (0.6, 8.8), (-0.6, 8.8)])
    m = m + f(bk, 1.0, 14.0) + f(rect(-0.4, 0, 5.6, 0.8), 0, 15.0)              # an iron tread ties the two ends, so that it starts on one wide foot
    return m


def _pos(m):
    return m if m.volume() > 0 else m.mirror((0, 0, 1))


def cannon():
    """A field gun kept from some old war, on a block of granite: (block, gun)."""
    g = slab(rect(-5.0, -9.0, 5.0, 9.0), 0, 2.4) + slab(rect(-4.2, -8.2, 4.2, 8.2), 2.3, 3.4)
    b = revolve([(0, 0), (1.9, 0), (2.1, 0.8), (1.75, 2.2), (1.6, 6.0), (1.35, 12.0), (1.75, 12.8), (1.75, 13.8), (0, 13.8)], 32) + M.sphere(1.0, 16).translate([0, 0, -0.6])
    b = b.rotate([90, 0, 0]).translate([0, 6.4, 8.0])                       # its muzzle toward -y
    ch = M.hull_points([(x, y, z) for x in (-2.0, 2.0) for y, z in ((-2.0, 3.4), (8.0, 3.4), (4.0, 7.2), (-1.6, 8.0))])
    web = poly([(-4.4, 3.4), (8.0, 3.4), (8.0, 7.6), (-7.3, 7.6), (-7.3, 6.3)])          # a rib under the barrel from end to end
    ch = ch + _pos(ext(web, -1.0, 1.0).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])))
    wh = []
    for s in (-1, 1):
        w = circle((0, 0), 4.0, 40)
        d = ext(w, 0, 1.0) + ext(w - circle((0, 0), 3.2, 40), 0.9, 1.6) + ext(cs_union([ray((0, 0), a, 0, 3.4, 0.8) for a in range(0, 360, 45)]) + circle((0, 0), 1.0, 20), 0.9, 1.6)
        A = np.array([[0, 0, float(s), s * 1.9], [1.0, 0, 0, 0], [0, 1.0, 0, 7.2]])
        wh.append(_pos(d.transform(A)))
    gun = (b + ch + union(wh)) ^ box([-9, -20, 3.4], [9, 20, 30])
    return g, main_(gun)


def obelisk(h=26.0):
    """The county's first settlers, on four sides of a granite shaft; a sheaf of corn on each face."""
    m = slab(rect(-6.0, -6.0, 6.0, 6.0), 0, 1.6) + slab(rect(-4.8, -4.8, 4.8, 4.8), 1.5, 3.0)
    m = m + slab(rect(-3.9, -3.9, 3.9, 3.9), 2.9, 10.0) + M.hull_points([(x * q, y * q, z) for x in (-1, 1) for y in (-1, 1) for q, z in ((3.9, 9.4), (4.6, 10.2), (4.6, 11.0), (3.4, 12.0))])
    m = m + M.hull_points([(x * q, y * q, z) for x in (-1, 1) for y in (-1, 1) for q, z in ((3.0, 11.9), (1.9, h - 2.6))] + [(0, 0, h)])
    c = _pos(motif("corn", 0.86, 0.35, 0.0, (0, 3.6)).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -3.9], [0, 1.0, 0, 0]])))
    return m + union([c.rotate([0, 0, 90.0 * i]) for i in range(4)])


def fountain():
    """A drinking fountain: a trough for the horses, a basin for people, one stone."""
    m = slab(circle((0, 0), 6.0, 48), 0, 1.4) + revolve([(0, 1.3), (3.4, 1.3), (2.6, 3.0), (2.6, 5.0), (5.6, 8.0), (6.0, 8.6), (6.0, 9.6), (0, 9.6)], 48)
    m = m - revolve([(0, 8.4), (4.6, 8.4), (5.2, 9.7), (0, 9.7)], 48)
    m = m + revolve([(0, 8.3), (2.1, 8.3), (1.8, 12.0), (2.8, 13.0), (2.8, 13.8), (0, 13.8)], 40) + M.sphere(2.1, 28).translate([0, 0, 14.4])
    lob = union([M.sphere(0.9, 14).translate([5.7 * math.cos(a), 5.7 * math.sin(a), 8.8]) for a in np.linspace(0, math.tau, 13)[:-1]])
    return m + (lob ^ box([-9, -9, 8.0], [9, 9, 9.6]))
