"""The Bowdry County Courthouse: an original HO-scale (1:87.1) courthouse with four fronts, about 1895; building 131 of the city, railroad
and landmark batch. Its ornament is hoarch.courthouse.

A Greek cross under steep slate gables, no back to it: in every corner between the arms a round porch, five arches on granite columns, no two
of its capitals carved alike, a balcony over it; at every gable a round stair turret and a square pier. Red quarry-faced stone banded with
buff, two courses to a band, the arches springing out of the buff. Out of the crossing a clock tower with a bell you can see through the
arches, four dials, corner turrets, a steep tile roof with louvred dormers and an eagle on top. It stands on a square with lawns, two old guns,
a fountain and a settlers' stone.

usage: python3 -m hoarch.buildings.bowdry [check] [export]
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from hoarch import courthouse as K
from hoarch import emporium as X
from hoarch.core import Facade, box, circle, cs_union, inv34, poly, rect, revolve, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block
from hoarch.storybook import peel_foot

MIT, RND = JoinType.Miter, JoinType.Round
NAME = "The Bowdry County Courthouse"
COLORS = {"Red": "#9D432C", "Buff": "#E8DBB7", "Granite": "#898989", "Slate": "#5F6367", "Iron": "#43403D", "Gold": "#E4BD68", "Lawn": "#3F8E43", "Walk": "#D1D3D5", "Windows_Green": "#057748"}
RENDER_MAT = {"Red": "bored", "Buff": "bobuff", "Granite": "bogranite", "Slate": "boslate", "Iron": "boiron", "Gold": "bogold", "Lawn": "bolawn", "Walk": "bowalk", "Windows_Green": "bosash", "Glass": "glass"}
_R = {"Red": (0.9, 0.0), "Buff": (0.85, 0.0), "Granite": (0.6, 0.0), "Slate": (0.7, 0.0), "Iron": (0.5, 0.35), "Gold": (0.35, 0.5), "Lawn": (1.0, 0.0), "Walk": (0.95, 0.0), "Windows_Green": (0.5, 0.0)}
PALETTE = {RENDER_MAT[k]: [COLORS[k], r, m] for k, (r, m) in _R.items()}
SASH = "Windows_Green"
VIEWS = {"hero": [-36, 13, 70, 0.66, [0, 0, -21]], "steps": [-36, 13, 70, 0.97, [0, 0, -21]], "front": [0, 6, 85, 0.70, [0, 0, 0]], "rear": [146, 15, 70, 0.66, [0, 0, -21]], "porch": [45, 9, 85, None, [62, -62, 34], 330], "tower": [-34, 6, 85, None, [0, 0, 232], 420],
         "gable": [8, 6, 85, None, [0, -96, 112], 330], "capitals": [38, 2, 85, None, [80, -80, 32], 170], "aerial": [-30, 40, 70, 0.66, [0, 0, 0]], "grounds": [-12, 22, 85, None, [0, -104, 14], 330], "windows": [0, 4, 85, None, [0, -96, 56], 300]}

# ------------------------------------------------------------------ the plan and the heights
A, W, C = 96.0, 34.0, 64.0                         # an arm's length and half width, half the square between the arms
Q, R = (59.0, -59.0), 32.6                         # the front right porch
DC, DR = (-34.5, -95.0), 9.4                       # the front arm's stair turret
PIER = rect(27.4, -99.4, 36.6, -90.2)
ZG, ZF = 2.4, 14.4                                 # the square, the first floor
Z1, Z2 = 54.4, 59.2                                # the first storey's top (and the balconies' floor), the second's foot
Z3, Z4 = 97.2, 106.2                               # the walls' top, the cornice's
S1, RJ, ZE = Z1, Z2 - Z1, Z3
T1, T2 = 2.2, 2.0
ZR, HR = 107.0, 148.1                              # where the roofs start to rise, the ridges
TH, ZS, ZT1 = 26.0, 132.0, 158.0                   # the tower: half its width, where its shaft stands in the roof, the shaft's top
ZB, ZB1 = 162.4, 196.0                             # the belfry
ZC, ZC1 = 200.4, 234.0                             # the clocks
ZT, ZTOP = 241.0, 286.4                            # the tower's roof
ZD = 216.6                                         # the dials' middle


def four(cs):
    return cs_union([cs.rotate(90.0 * k) for k in range(4)])


PL = four(rect(-W, -A, W, 0) + circle(DC, DR, 96) + PIER) + rect(-C, -C, C, C)
PORCH = circle(Q, R, 128)
PZ = four(circle(Q, R + 0.3, 128))                 # what stands within the porches
FP = PL.offset(1.4, MIT, 4.0) + four(circle(Q, R + 1.6, 128))
COLS = (-89.0, -57.0, -25.0, 25.0, 57.0, 89.0)     # the porch's columns, from its middle
ARC = lambda deg: math.radians(deg) * R
B4 = 25.0                                          # half the belfry's width
CK = rect(-24.0, -24.0, 24.0, 24.0) + four(circle((23.6, -23.6), 5.8, 64))      # the clock stage and its turrets

JOINT = dict(pitch=2.9, margin=0.0, layers=[dict(kind="course", h=2.4, orn="hangingpecans"), dict(kind="crown", h=2.4, orn="buffweathering")])
EAVE = dict(pitch=7.2, margin=0.0, layers=[dict(kind="course", h=2.8, orn="cornkernels"), dict(kind="frieze", h=3.4, orn="counterchangedblocks"), dict(kind="crown", h=2.8, orn="slategutter")])
JOINTBELL = dict(pitch=3.0, margin=0.0, layers=[dict(kind="course", h=1.6, orn="husktips"), dict(kind="crown", h=2.8, orn="belfryshelf")])
JOINTCLOCK = dict(pitch=3.8, margin=0.0, layers=[dict(kind="course", h=1.6, orn="hollowbeads"), dict(kind="crown", h=2.8, orn="turretcorbels")])
EAVETOWER = dict(pitch=4.4, margin=0.0, layers=[dict(kind="frieze", h=4.2, orn="buffdropsonred"), dict(kind="crown", h=2.8, orn="towershelf")])

RZ = lambda k: np.array([[round(math.cos(k * math.pi / 2)), -round(math.sin(k * math.pi / 2)), 0, 0], [round(math.sin(k * math.pi / 2)), round(math.cos(k * math.pi / 2)), 0, 0], [0, 0, 1.0, 0]], float)
FRONT, CA, CB = Facade((-W, -A), (W, -A)), Facade((W, -C), (C, -C)), Facade((C, -C), (C, -W))
MOT = ["boll", "longhorn", "mocker", "pecan", "judge", "corn", "scales", "sunflower", "rabbit", "badge", "owl", "shoe"]
WORDS = ("CLERK", "SHERIFF", "JUDGE", "TAXES")


def _mul(B, A_):
    B, A_ = np.vstack([B, [0, 0, 0, 1.0]]), np.vstack([A_, [0, 0, 0, 1.0]])
    return (B @ A_)[:3]


def _at(A_, u, v, w=0.0):
    A_ = np.array(A_, float)
    return np.c_[A_[:, :3], A_[:, 3] + A_[:, 0] * u + A_[:, 1] * v + A_[:, 2] * w]


def _tangent(c, r, deg):
    a = math.radians(deg)
    n, u = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    return np.array([[u[0], 0, n[0], c[0] + r * n[0]], [u[1], 0, n[1], c[1] + r * n[1]], [0, 1.0, 0, 0]])


def _windows():
    """[(name, key, frame, spec, storey, facade, u, kind)]; every arm and porch alike but for what is carved on the ground floor's lintels."""
    out = []
    ct, bl, hn, ky, dr = K.win_court(), K.win_bloom(), K.win_horns(), K.win_key(), K.door_court()
    for k in range(4):
        g = lambda F, u, z, w=0.0: _at(_mul(RZ(k), F.A), u, z, w)
        for i, x in enumerate((-17.0, 0.0, 17.0)):
            m = MOT[(3 * k + i) % 12]
            out.append((f"WIN-county-{k + 1}{'abc'[i]}", f"WIN-county-{m}", g(FRONT, W + x, 22.0), K.win_county(m), 1, FRONT, W + x, 22.0, k, "window"))
        out.append((f"WIN-court-{k + 1}", "WIN-court", g(FRONT, W, 65.4), ct, 2, FRONT, W, 65.4, k, "window"))
        out.append((f"DOOR-{k + 1}", "DOOR", g(CA, 15.0, ZF), dr, 1, CA, 15.0, ZF, k, "door"))
        out.append((f"WIN-porch-{k + 1}", "WIN-porch", g(CB, 15.0, 22.0), hn, 1, CB, 15.0, 22.0, k, "window"))
        for n, F in (("a", CA), ("b", CB)):
            out.append((f"WIN-bloom-{k + 1}{n}", "WIN-bloom", g(F, 15.0, 66.4), bl, 2, F, 15.0, 66.4, k, "window"))
        for s, b, z in ((1, -128.0, 27.0), (2, -92.0, 69.0)):
            out.append((f"WIN-stair-{k + 1}{'ab'[s - 1]}", "WIN-stair", _at(_mul(RZ(k), _tangent(DC, DR - 0.55, b)), 0, z), ky, s, None, 0, z, k, "window"))
    return out


WINS = _windows()
_P = max((np.asarray(p) for p in (four(rect(-W, -A, W, 0)) + rect(-C, -C, C, C)).to_polygons()), key=len)
BLOCKS = [Block("court", [tuple(p) for p in _P], ZF, ZE)]


def _ops():
    out = []
    for n, key, B, s, st, F, u, z, k, kind in WINS:
        if F is None:
            continue
        p = RZ(k)[:2, :2] @ (F.p0 + F.u * u)
        e, uu = BLOCKS[0].locate(*p)
        out.append(SimpleNamespace(name=n, kind=kind, block=BLOCKS[0], edge=e, u=uu, v0=z - ZF, spec=dict(cut=s["cut"], landing=s["seat"])))
    return out


OPENINGS = _ops()


# ------------------------------------------------------------------ helpers
_main = K.main_
_PIN = [(C - 4.2, -C + 4.2), (29.6, -91.6)]
POSTS = [tuple(RZ(k)[:2, :2] @ np.array(p)) for k in range(4) for p in _PIN]


def _sq(P, r):
    return cs_union([rect(x - r, y - r, x + r, y + r) for x, y in P])


def _dots(P, r):
    return cs_union([circle(p, r, 24) for p in P])


def soft_run(cs, w0, w1, step=0.4):
    return X.soft(X.open_(cs, 0.28), w0, w1, step)


class Court:
    def __init__(self):
        self.kit = Kit(NAME, COLORS, RENDER_MAT)
        self.t0 = time.time()

    def say(self, *a):
        print(*a, round(time.time() - self.t0, 1), flush=True)

    def add(self, name, colour, m, P=None, group="", change=None, render=None, foot=False, key=None):
        if change:
            change = (round(change[0], 1), change[1])
        p = self.kit.add(name, colour, m, P=P, group=group, change=change, render=render, key=key)
        if foot:
            p.foot = peel_foot
        return p

    def rise(self, name, m, z, c0, c1, group="", flip=False, foot=False, k=0, key=None):
        """Printed standing (or, ``flip``, upside down), the colour changing at the height ``z``. ``m`` as it stands at the front, turned ``k`` quarters."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z - 0.004 if flip else z + 0.004)
        b = m.bounding_box()
        a, q = (hi, lo) if flip else (lo, hi)
        T = RZ(k)
        P = _mul(print_flip(), inv34(T)) if flip else inv34(T)
        return self.add(name, c0, m.transform(T), P=P, group=group, change=((b[5] - z) if flip else (z - b[2]), c1), render=[(c0, a.transform(T)), (c1, q.transform(T))], foot=foot, key=key)

    def one(self, name, colour, m, k=0, flip=False, **kw):
        T = RZ(k)
        return self.add(name, colour, m.transform(T), P=_mul(print_flip(), inv34(T)) if flip else inv34(T), **kw)

    def flat(self, name, B, m, h, c0, c1, group="", key=None, foot=False):
        """A plate drawn flat, standing in the frame ``B``, printed on its back, the change ``h`` up."""
        z0 = m.bounding_box()[2]
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z0 + h + 0.004)
        return self.add(name, c0, m.transform(B), P=inv34(B), group=group, change=(h, c1), render=[(c0, lo.transform(B)), (c1, hi.transform(B))], key=key, foot=foot)

    # -------------------------------------------------------------- windows
    def cuts(self, storey):
        c, s = [], []
        for n, key, B, q, st, F, u, z, k, kind in WINS:
            if st != storey:
                continue
            hi, lo = (q["insert"] - q["glass"]).split_by_plane([0, 0, 1.0], 0.004)
            self.add(n, SASH, q["insert"].transform(B), P=inv34(B), group="inserts", change=(2.2, "Buff"), key=key,
                     render=[(cc, m.transform(B)) for cc, m in (("Glass", q["glass"]), (SASH, lo), ("Buff", hi))])
            c.append(ext(q["cut"], -4.2, 3.0).transform(B))
            s.append(ext(q["seat"].offset(0.25, MIT, 4.0), 0.0, 3.0).transform(B))
        return union(c), union(s)

    # -------------------------------------------------------------- walls
    def walls(self):
        for name, st, z0, z1, zb, T, zc, courses in (("WALLS-1", 1, ZF, Z1, ZF - 1.2, T1, 42.4, [(4.4, "r"), (4.4, "r"), (2.4, "b"), (4.4, "r"), (4.4, "r"), (2.4, "b"), (5.6, "r"), (2.4, "b"), (3.6, "r"), (3.6, "r"), (2.4, "b")]),
                                                     ("WALLS-2", 2, Z2, Z3, Z2, T2, 83.6, [(4.4, "r"), (4.4, "r"), (2.4, "b"), (4.4, "r"), (4.4, "r"), (4.4, "r"), (2.4, "b"), (4.4, "r"), (4.4, "r"), (2.4, "b")])):
            cut, seat = self.cuts(st)
            m = slab(PL - PL.offset(-T, MIT, 4.0), zb, z1) + slab(_sq(POSTS, 2.3) ^ PL.offset(-0.6, MIT, 4.0), zb, z1)
            assert abs(sum(h for h, _ in courses) - (z1 - z0)) < 1e-6
            st_ = union([K.rockface(r.at, r.L, z0, courses, seed=100 * st + i) for i, r in enumerate(K.runs(PL))])
            keep = slab(four(circle(Q, R + 2.5, 96) - circle(Q, R - 8.4, 96)), z0, Z1 + 0.1) + slab(PZ, Z1 - 2.6, Z1 + 0.1) if st == 1 else slab(four(circle(Q, R + 0.3, 96) - circle(Q, R - 3.0, 96)), z0, Z1 + 12.0)
            m = m + (st_ - seat - keep - slab(PL.offset(-0.6, MIT, 4.0), 0, 200))
            m = m - cut - seat
            if st == 2:
                m = m - slab(_dots(POSTS, 1.4), z0 - 1, z0 + 1.8)
            m = m + slab(_dots(POSTS, 1.2), z1 - 0.05, z1 + (RJ + 1.6 if st == 1 else 4.0))
            self.rise(name, _main(m), zc, "Red", "Buff", group="walls")
        self.say("walls")

    # -------------------------------------------------------------- the porches and their balconies
    def arcade(self):
        """The arches in the flat: (the wall pierced, its relief), u along the porch from its middle."""
        zs, z1 = 37.6, Z1
        L = ARC(118.0)
        r0, r1 = ARC(25.0) - 3.9, ARC(16.0) - 3.8
        ops = circle((0, zs), r0, 72) + rect(-r0, 0, r0, zs)
        small = [ARC(x) for x in (-73.0, -41.0, 41.0, 73.0)]
        for x in small + [ARC(-105.0), ARC(105.0)]:
            ops = ops + circle((x, zs), r1, 48) + rect(x - r1, 0, x + r1, zs)
        g = rect(-L, zs, L, z1) - ops
        up = rect(-L, zs, L, z1)
        a0 = (circle((0, zs), r0 + 3.0, 72) - circle((0, zs), r0, 72)) ^ up
        vs = a0 - cs_union([K.ray((0, zs), a, 1, 99, 0.5) for a in np.linspace(0, 180, 16)[1:-1]])
        rel = [(vs, 0.0, 0.8)]
        rel.append(((circle((0, zs), r0 + 3.7, 72) - circle((0, zs), r0 + 2.7, 72)) ^ up, 0.0, 1.2))
        for x in small:
            q = (circle((x, zs), r1 + 1.7, 48) - circle((x, zs), r1, 48)) ^ up
            rel.append((q - cs_union([K.ray((x, zs), a, 1, 99, 0.5) for a in np.linspace(0, 180, 10)[1:-1]]), 0.0, 0.8))
        key = poly([(-1.9, zs + r0 - 0.4), (1.9, zs + r0 - 0.4), (2.9, z1 - 1.4), (-2.9, z1 - 1.4)])
        rel += [(key, 0.0, 1.4), (K.star((0, zs + r0 + 2.7), 1.7, 0.5), 1.35, 1.9)]
        clear = circle((0, zs), r0 + 4.3, 72) + key.offset(0.6, MIT, 4.0)
        f0, f1 = zs + r1 + 2.3, z1 - 2.4                        # the frieze: a cotton stalk over the small arches
        for s in (-1, 1):
            a, b = sorted((s * ARC(21.0), s * ARC(104.0)))
            v = K.vine(b - a, f1 - f0, 0 if s < 0 else 1, 10.4)
            rel.append((v.translate((a, f0)) - clear, 0.0, 0.8))
            rel.append((rect(a, f0 - 0.9, b, f0 - 0.1) - clear, 0.0, 0.6))
        for c in COLS:                                          # a boss over every column but the great arch's
            if abs(c) > 30:
                rel.append((circle((ARC(c), zs + 3.4), 1.25, 20), 0.0, 1.0))
        rel += [(rect(-L, z1 - 2.4, L, z1), 0.0, 0.6), (rect(-L, z1 - 1.8, L, z1), 0.55, 1.2), (rect(-L, z1 - 1.2, L, z1), 1.15, 1.8)]
        return g, [(X.open_(c, 0.28), a, b) for c, a, b in rel]

    def porches(self):
        a0 = -45.0
        g, rel = self.arcade()
        ring = X.wrap(ext(g, -4.6, 0.0) + union([(X.soft(c, a, b) if a == 0 else ext(c, a, b)) for c, a, b in rel]), Q, R, a0)
        wall = PL.offset(0.2, MIT, 4.0)
        fl = slab(circle(Q, R - 0.5, 128), Z1 - 2.0, Z1)
        gr = []                                                 # the balcony's flags
        for i, r in enumerate(np.arange(4.0, R - 3, 6.0)):
            gr.append(circle(Q, r + 0.25, 72) - circle(Q, r - 0.25, 72))
            n = max(4, round(math.tau * r / 9))
            gr += [K.ray(Q, 360 * (j + 0.5 * (i % 2)) / n, r, r + 6.0, 0.5) for j in range(n)]
        fl = fl - slab(cs_union(gr) ^ circle(Q, R - 3.4, 96), Z1 - 0.4, Z1 + 1)
        for k in range(4):
            cs = []
            for i, c in enumerate(COLS):
                a = math.radians(a0 + c)
                rr = R - 2.3
                x, y = Q[0] + rr * math.cos(a), Q[1] + rr * math.sin(a)
                col = K.column(MOT[(5 * k + i) % 12], ZF, 37.6)
                hh = 2.3                                        # the impost, from the abacus to the wall's thickness
                imp = M.hull_points([(u * (3.9 if q else 3.5), v * (3.95 if q else 2.25), 37.55 + (0 if q else hh)) for u in (-1, 1) for v in (-1, 1) for q in (0, 1)])
                cs.append((col + imp).rotate([0, 0, math.degrees(a) + 90]).translate([x, y, 0]))
            m = (ring + fl + union(cs)) - slab(wall, 0, 100)
            m = _main(m)
            self.rise(f"PORCH-{k + 1}", m, 37.6 - 7.6 - 0.6, "Buff", "Granite", group="porch", flip=True, k=k)
            # the balcony's parapet, a word on it for the office that has this door
            L = ARC(112.0)
            h = 9.0
            t = 20.5
            body = rect(-L, 0, L, h - 1.4)
            w, _ = K.centred(WORDS[k], 4.8, (0, 2.0), t=0.95, gap=0.95)
            hole = [rect(u - 1.05, 2.0, u + 1.05, 5.0) + circle((u, 5.0), 1.05, 20) for s in (-1, 1) for u in np.arange(t + 5.4, L - 2, 4.3) * s]
            cop = [(rect(-L, h - 1.4, L, h), -2.6, 0.2), (rect(-L, h - 1.0, L, h), 0.15, 0.6)]
            tab = rect(-t + 0.6, 1.6, t - 0.6, 7.3)
            mm = ext(body - cs_union(hole), -2.4, 0.0) - ext(tab, -0.6, 1.0) + X.soft(rect(-L, 0, L, 1.2), 0.0, 0.4) + ext(w, -0.7, -0.2) + ext(w, -0.21, 0.3) + X.soft(tab.offset(0.7, MIT, 4.0) - tab, 0.0, 0.4) + union([ext(*q) for q in cop])
            mm = mm + ext(rect(-L, h - 1.0, L, h), -3.0, -2.5)
            for s in (-1, 1):
                mm = mm + ext(rect(s * (t + 1.6) - 1.7, 0, s * (t + 1.6) + 1.7, h), -2.9, 0.7)
            mm = X.wrap(mm, Q, R - 0.2, a0)
            for s in (-1, 1):
                a = math.radians(a0) + s * (t + 1.6) / (R - 0.2)
                mm = mm + revolve([(0, h - 0.1), (1.5, h - 0.1), (1.1, h + 0.7), (0, h + 0.7)], 24).translate([Q[0] + (R - 1.3) * math.cos(a), Q[1] + (R - 1.3) * math.sin(a), 0]) + (M.sphere(1.7, 24).translate([0, 0, h + 1.7]) ^ box([-3, -3, h], [3, 3, h + 9])).translate([Q[0] + (R - 1.3) * math.cos(a), Q[1] + (R - 1.3) * math.sin(a), 0])
            mm = _main(mm - slab(PL.offset(1.0, MIT, 4.0), -1, 30)).translate([0, 0, Z1])
            self.rise(f"BALCONY-{k + 1}", mm, Z1 + h - 1.4, "Red", "Buff", group="porch", k=k)
        self.say("porches")

    # -------------------------------------------------------------- the cornices
    def pads(self, m, z0, z1, p, hole=True):
        m = m + slab(_sq(POSTS, 2.6) ^ p.offset(-0.6, MIT, 4.0), z0, z1)
        return m - slab(_dots(POSTS, 1.4), z0 - 1, z1 + 1) if hole else m

    def courses(self):
        p, inn = PL, PL.offset(-T1 - 1.0, MIT, 4.0)
        z = Z1
        pz = PZ
        out = lambda o: ((p.offset(o, MIT, 4.0) - pz) + p.offset(min(o, 0.8), MIT, 4.0)) - inn
        m = slab(out(1.0), z, z + 2.41) + union([slab(out(o), z + a, z + b) for o, a, b in ((2.2, 2.4, 2.8), (2.8, 2.79, 3.2), (3.4, 3.19, 4.4), (2.8, 4.39, 4.8))])
        f = lambda q: X.oval(0.86, 1.15, (0, 1.15)) + rect(-0.55, 1.6, 0.55, 2.4)
        rl = [r.lay(ext(X.rep(f, r.L, 2.41, 2.9), 0.9, 1.8), z) for r in K.runs(p.offset(0.0001, MIT, 4.0)) if r.L > 3]
        m = m + (union(rl) - slab(pz.offset(0.4, RND, 2.0, 64), z - 1, z + 9) - slab(inn, z - 1, z + 9))
        self.rise("COURSE", _main(self.pads(m, z, Z2, p)), z + 2.4, "Buff", "Red", group="cornice", flip=True)
        # the main cornice: a buff bed of corn kernels, a red band; then the blocks that hang against the band from the gutter over them
        inn = PL.offset(-T2 - 1.0, MIT, 4.0)
        o_ = lambda o: PL.offset(o, MIT, 4.0) - inn
        z = Z3
        m = slab(o_(0.6), z, z + 6.2) + union([slab(o_(o), z + a, z + b) for o, a, b in ((0.9, 0.0, 2.8), (1.3, 0.2, 0.8), (1.3, 2.0, 2.8), (1.7, 2.4, 2.8))])
        kn = lambda q: rect(-0.62, 0.0, 0.62, 1.2)
        rs = [r for r in K.runs(PL) if r.L > 3]
        m = m + union([r.lay(X.soft(X.rep(kn, r.L, 1.25, 1.85), 0.8, 1.6), z + 0.8) for r in rs])
        m = m - slab(_dots(POSTS, 1.4), z - 1, z + 4.4)
        m = m + (slab(_sq(POSTS, 2.6) ^ PL.offset(-0.6, MIT, 4.0), z, z + 6.2) - slab(_dots(POSTS, 1.4), z - 1, z + 4.4))
        self.rise("CORNICE-1", _main(m), z + 2.8, "Buff", "Red", group="cornice")
        z0, z1 = z + 3.0, z + 6.2
        m = union([slab(o_(o), z1 + a, z1 + b) for o, a, b in ((3.2, 0.0, 0.6), (3.8, 0.4, 1.0), (4.4, 0.8, 1.4), (5.0, 1.2, 2.4), (4.6, 2.39, 2.8))])
        bl = []
        for r in rs:
            n, q = X.fit(r.L, 7.2)
            for j in range(n):
                u = q * (j + 0.5)
                bw = min(1.8, q / 2 - 0.8)
                h = z1 - z0
                b = ext(rect(u - bw, 0, u + bw, h + 0.1), 0.75, 2.8)
                if bw > 1.5:
                    b = b + ext((circle((u, h * 0.5), 1.35, 20) - circle((u, h * 0.5), 0.5, 10)), 2.7, 3.2)
                bl.append(r.lay(b, z0))
        m = m + union(bl)
        # in its top: beds for the turrets and piers, closed under them, a slot for the foot of every gable
        m = m + slab(four(circle(DC, DR - 0.5, 96) + PIER.offset(-0.3, MIT, 4.0)), z1, Z4)
        m = m - slab(four(circle(DC, DR + 0.15, 96) + PIER.offset(0.15, MIT, 4.0)), Z4 - 0.8, Z4 + 1) - slab(four(rect(-26.0, -A - 0.15, 27.6, -A + 2.35)), Z4 - 1.2, Z4 + 1)
        self.rise("CORNICE-2", _main(m), Z4 - 1.4, "Slate", "Buff", group="cornice", flip=True)
        self.say("cornices")

    # -------------------------------------------------------------- gables, turret tops, piers
    def gables(self):
        rake = lambda u: 0.8 + 1.1 * (37.4 - abs(u)) + 3.0      # over the roof's own line
        def outline(d=0.0):
            u = [34.0, 24.0, 24.0, 13.0, 13.0, 5.2]
            pts = []
            for i in range(0, 6, 2):
                pts += [(u[i], rake(u[i]) + 0.4), (u[i + 1], rake(u[i + 1]) + 0.4)]
            top = rake(5.2) + 6.0
            pts += [(5.2, top)]
            half = [(34.0, 0.0)] + pts
            q = poly(half + [(-x, y) for x, y in half[::-1]]) + circle((0, top), 5.2, 48) ^ rect(-60, 0, 60, 60)
            q = q.offset(d, MIT, 4.0) if d else q
            return q
        g = outline() ^ rect(-23.6, 0, 26.0, 80)
        wh = [K.arch(4.8, 7.2 + e, 32).translate((x, 10.4)) for x, e in ((-7.0, 0.0), (0.0, 3.0), (7.0, 0.0))]
        ops = cs_union(wh)
        cop = (outline() - outline(-1.7)) ^ g ^ rect(-60, 7, 60, 80)
        ring = ops.offset(1.2, RND, 2.0, 24) - ops
        hood = (ops.offset(2.0, RND, 2.0, 24) - ops.offset(1.3, RND, 2.0, 24)) ^ rect(-60, 17.0, 60, 80)
        sill = rect(-11.2, 9.0, 11.2, 10.5)
        name, _ = K.centred("BOWDRY COUNTY", 4.5, (1.2, 2.3), t=0.82, gap=0.72, space=0.26, wide=0.82)
        lines = rect(-23.6, 0.0, 26.3, 1.2) + rect(-23.6, 7.9, 26.3, 8.7)
        yr = K.centred("18", 5.0, (-16.6, 11.2))[0] + K.centred("95", 5.0, (16.6, 11.2))[0]
        mc = (0.0, 31.6)
        med = circle(mc, 6.4, 64)
        busy = cs_union([ops.offset(2.5, RND, 2.0, 24), sill.offset(0.5, MIT, 4.0), yr.offset(0.1).offset(0.9, MIT, 4.0) + rect(-20.2, 10.2, -13.0, 17.2) + rect(13.0, 10.2, 20.2, 17.2), med.offset(0.7, RND, 2.0, 48), rect(-60, -9, 60, 8.7), rect(-60, 39.6, 60, 90)])
        ck = []
        s = 2.4
        for i in range(-15, 16):
            for j in range(0, 22):
                if (i + j) % 2 == 0:
                    ck.append(rect(i * s - s / 2 + 0.04, 9.4 + j * s + 0.04, i * s + s / 2 - 0.04, 9.4 + j * s + s - 0.04))
        ck = X.open_((cs_union(ck) ^ (outline(-2.3) ^ rect(-23.0, 0, 25.7, 80))) - busy, 0.45)
        box_ = (rect(-20.2, 10.2, -13.0, 17.2) - rect(-19.6, 10.8, -13.6, 16.6)) + (rect(13.0, 10.2, 20.2, 17.2) - rect(13.6, 10.8, 19.6, 16.6))
        t = 2.2
        m0 = ext(g - ops, 0, t) + ext(rect(-23.6, -1.0, 26.3, 0.1), 0, t)
        rel = cs_union([ring, hood, sill, name, lines, ck, box_])
        m0 = m0 + ext((rel + yr) ^ g - ops, t - 0.05, t + 0.8) + ext(cop, t - 0.05, t + 1.2) + ext((med - circle(mc, 5.6, 64)), t - 0.05, t + 1.2) + ext(circle(mc, 5.2, 48), t - 0.05, t + 0.4)
        top = (0.0, rake(5.2) + 6.0)
        m0 = m0 + ext(K.star((top[0], top[1] - 0.2), 3.3, 0.5), t - 0.05, t + 1.2)
        glass = rect(-10.4, 8.8, 10.4, 23.4)
        bars = glass - ops.offset(-0.2, MIT, 4.0) + cs_union([rect(x - 0.4, 10, x + 0.4, 25) for x in (-7.0, 0, 7.0)]) + rect(-10, 15.0, 10, 15.9)
        gl = ext(glass, 0, 0.4)
        lt = gl + ext(bars ^ glass, 0.39, 1.6)
        for k in range(4):
            F = _mul(RZ(k), Facade((0, -A), (W, -A)).A)
            mt = K.motif(("scales", "longhorn", "boll", "owl")[k], 1.25, 0.4, t + 0.4, (mc[0], mc[1] - 4.0)) ^ ext(circle(mc, 5.5, 48), 0, 9)
            m = _main((m0 + mt) ^ box([-60, -1.0, 0], [60, 60, 9]))
            self.flat(f"GABLE-{k + 1}", _at(F, 0, Z4, -t), m, t, "Red", "Buff", group="gable")
            B = _at(F, 0, Z4, -t - 1.6)
            self.add(f"GABLE-LIGHT-{k + 1}", SASH, lt.transform(B), P=inv34(B), group="gable", key="GABLE-LIGHT", render=[("Glass", gl.transform(B)), (SASH, (lt - gl).transform(B))])
        # the turrets' tops: a blind arcade round a drum, a slate cone
        h = 20.0
        d = slab(circle((0, 0), DR, 96), -0.8, h)
        Lc = math.tau * DR
        n = 9
        q = Lc / n
        ar = cs_union([(K.arch(q - 1.5, 8.6, 32) - K.arch(q - 3.4, 8.6, 32)).translate((q * (i + 0.5), 5.0)) for i in range(n)])
        col = cs_union([rect(q * i - 1.05, 4.2, q * i + 1.05, 13.8) for i in range(n + 1)]) ^ rect(0, 0, Lc, 40)
        rl = [(ar + col, 0.0, 1.0), (rect(0, 0, Lc, 1.6), 0.0, 0.7), (rect(0, 3.0, Lc, 4.4), 0.0, 1.0), (rect(0, 16.6, Lc, h), 0.0, 0.6), (rect(0, 17.8, Lc, h), 0.5, 1.2)]
        d = d + union([X.wrap(X.soft(c, a, b), (0, 0), DR, 0.0) for c, a, b in rl])
        sp, zz = K.spire(DR + 1.6, 1.9, 2.0, step=0.75)
        cone = revolve([(0, h - 0.1), (DR + 1.2, h - 0.1), (DR + 1.8, h + 0.6), (DR + 1.8, h + 1.2), (0, h + 1.2)], 72) + sp.translate([0, 0, h + 1.19])
        zz += h + 1.2
        cone = cone + M.cylinder(1.6, 1.7, 1.4, 24).translate([0, 0, zz - 0.1]) + M.sphere(2.1, 28).translate([0, 0, zz + 2.8])
        tur = _main(d + cone)
        for k in range(4):
            self.rise(f"TURRET-{k + 1}", tur.translate([DC[0], DC[1], Z4]), Z4 + h, "Red", "Slate", group="gable", k=k, key="TURRET")
        # the piers' tops: a gablet with a sunflower on each face, a slate pyramid
        a = 4.6
        hp = 11.0
        m = slab(rect(-a, -a, a, a), -0.8, hp) + slab(rect(-a - 0.6, -a - 0.6, a + 0.6, a + 0.6), 0, 1.6)
        fc = poly([(-a - 0.5, hp - 2.6), (a + 0.5, hp - 2.6), (a + 0.5, hp - 1.0), (0, hp + 4.4), (-a - 0.5, hp - 1.0)])
        fs = _pos(ext(fc, -2.0, 0.8).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -a], [0, 1.0, 0, 0]]))) + _pos(K.motif("sunflower", 0.8, 0.45, 0.0, (0, 2.8)).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -a], [0, 1.0, 0, 0]])))
        m = m + union([fs.rotate([0, 0, 90.0 * i]) for i in range(4)])
        pyr, zz, rr = [], hp, a + 0.2
        while rr > 1.4:
            pyr.append(M.hull_points([(x * e, y * e, zz + dz) for x in (-1, 1) for y in (-1, 1) for e, dz in ((rr, 0), (rr - 0.45, 1.6))]))
            zz, rr = zz + 1.59, rr - 0.42
        m = _main(m + union(pyr) + slab(circle((0, 0), 1.3, 20), zz - 0.1, zz + 1.0) + M.sphere(1.8, 24).translate([0, 0, zz + 2.0]))
        cx, cy = (27.4 + 36.6) / 2, (-99.4 - 90.2) / 2
        for k in range(4):
            self.rise(f"PIER-{k + 1}", m.translate([cx, cy, Z4]), Z4 + hp - 1.0, "Red", "Slate", group="gable", k=k, key="PIER")
        self.say("gables")

    # -------------------------------------------------------------- the great roof
    def roof(self):
        yb = -A + 2.2 + 0.15                                    # it ends against the gables' backs
        hx = lambda z: 37.4 - max(z - ZR, 0.0) / 1.1
        hc = lambda z: 67.4 - max(z - ZR, 0.0)
        quad4 = lambda a, b, z: [(x * a, y * b, z) for x in (-1, 1) for y in (-1, 1)]

        def body(d=0.0, dz=0.0):                                # the smooth form, ``d`` in from its faces
            z0 = Z4 - 0.01
            arm = M.hull_points(quad4(37.4 - d, -yb, z0) + quad4(37.4 - d, -yb, ZR - dz) + quad4(max(0.05, 0.05), -yb, HR - dz - d * 1.1))
            core = M.hull_points(quad4(67.4 - d, 67.4 - d, z0) + quad4(67.4 - d, 67.4 - d, ZR - dz) + quad4(26.0 - d, 26.0 - d, ZR + 41.4 - dz))
            return arm + arm.rotate([0, 0, 90]) + core
        zs = [ZR]
        i = 0
        while zs[-1] < HR - 0.6:
            zs.append(round(min(zs[-1] + (2.6, 1.6)[i % 2], HR), 3))
            i += 1
        row = []
        for a, b in zip(zs[:-1], zs[1:]):
            t = 0.42
            n = M.hull_points(quad4(hx(a) + t, -yb, a) + quad4(max(hx(b), 0.05), -yb, b))
            row += [n, n.rotate([0, 0, 90])]
            if hc(b) > 25.5:
                row.append(M.hull_points(quad4(hc(a) + t, hc(a) + t, a) + quad4(hc(b), hc(b), b)))
        m = body() + union(row)
        # the slates' joints, each comb kept to its own faces
        smooth = body(0.30)
        cuts = []
        val = 26.3 + 1.1 * 38.0
        arm_ = poly([(-38.0, -100), (38.0, -100), (38.0, -val), (0, -26.3), (-38.0, -val)])
        core_ = poly([(0, -26.3), (38.0, -val), (69, -69), (0, 0)])
        jx, jy = [], []
        for i, (a, b) in enumerate(zip(zs[:-1], zs[1:])):
            p = 3.8 if i % 2 == 0 else 2.6
            for y in np.arange(20.0 + p * 0.5 * ((i // 2) % 2) + 0.6 * (i % 3), 97, p):
                jx.append(rect(y - 0.25, a, y + 0.25, b + 0.01))
        jc = cs_union(jx)
        comb_x = _pos(ext(jc, -45, 45).transform(np.array([[0, 0, 1.0, 0], [-1.0, 0, 0, 0], [0, 1.0, 0, 0]])))        # for the arm's two sides
        comb_y = _pos(ext(jc.translate((-20.0, 0)), 0, 75).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])))   # for the square's faces to the front
        one = (comb_x ^ slab(arm_, 100, 200)) + ((comb_y + comb_y.mirror((1, 0, 0))) ^ slab(core_ + core_.mirror((1, 0)), 100, 200))
        m = m - (union([one.rotate([0, 0, 90.0 * k]) for k in range(4)]) - smooth)
        # a lucarne on either slope of every arm
        lp = poly([(-3.9, 0), (3.9, 0), (3.9, 8.0), (0, 12.6), (-3.9, 8.0)])
        lr = poly([(-4.9, 7.6), (-3.8, 7.6), (0, 12.0), (3.8, 7.6), (4.9, 7.6), (4.9, 8.6), (0, 14.4), (-4.9, 8.6)])
        for k in range(4):
            for sx in (-1, 1):
                q = _mul(RZ(k), self.luc(sx))
                m = m + _pos(ext(lp, -16.0, 0.0).transform(q)) + _pos(ext(lr, -17.0, 1.0).transform(q)) - _pos(ext(lp, 0.0, 4.0).transform(q))
                self.flat(f"LUCARNE-{k + 1}{'ab'[sx > 0]}", q, self.louvre(3.5, 7.8, 11.8, 4.2, 4.4), 1.0, "Iron", "Buff", group="roof", key="LUCARNE")
        # hollow, its ends closed, a square well down its middle for the tower
        inner = body(0.0, 1.8) ^ (M.hull_points(quad4(37.4 - 1.9, -yb - 1.4, Z4 - 1) + quad4(37.4 - 1.9, -yb - 1.4, 200)) + M.hull_points(quad4(-yb - 1.4, 37.4 - 1.9, Z4 - 1) + quad4(-yb - 1.4, 37.4 - 1.9, 200)) + slab(rect(-65.5, -65.5, 65.5, 65.5), 0, 200))
        well = rect(-TH - 1.6, -TH - 1.6, TH + 1.6, TH + 1.6)
        hole = rect(-TH - 0.2, -TH - 0.2, TH + 0.2, TH + 0.2)
        m = m - (inner - slab(well, 0, 300))
        led = 3.4
        seat = M.hull_points(quad4(TH + 0.2, TH + 0.2, ZS - 1.6 - led) + quad4(TH + 0.2 - led, TH + 0.2 - led, ZS - 1.6) + quad4(TH + 0.2 - led, TH + 0.2 - led, ZS))
        m = m - (slab(hole, 0, ZS) - (slab(hole, ZS - 1.6 - led, ZS) - self.funnel(TH + 0.2, led, ZS - 1.6 - led))) - slab(hole, ZS, 300)
        # red tiles along the ridges, clear of the gables
        for k in range(2):
            q = M.cylinder(-2 * yb, 1.7, 1.7, 24).rotate([90, 0, 0]).translate([0, -yb, HR - 0.2])
            q = q + union([M.cylinder(1.0, 2.1, 2.1, 24).rotate([90, 0, 0]).translate([0, y, HR - 0.2]) for y in np.arange(yb + 1.2, -yb, 7.4)])
            m = m + ((q ^ box([-9, yb, HR - 3], [9, -yb, 200])) - slab(hole, 0, 300)).rotate([0, 0, 90.0 * k])
        for k in range(4):                                      # the turrets and piers pass its corners; the gables' lights need room
            m = m + (slab(circle(DC, DR + 3.2, 72) + PIER.offset(3.4, MIT, 4.0), 0, 300) ^ body(0.0, 0.0) ^ box([-60, yb, 0], [60, -40, 300])).rotate([0, 0, 90.0 * k])
            z = slab(circle(DC, DR + 1.45, 72) + PIER.offset(1.7, MIT, 4.0), 0, 300) + box([-11.0, yb - 0.1, Z4 + 8.4], [11.0, yb + 1.5, Z4 + 24.0])
            m = m - z.rotate([0, 0, 90.0 * k])
        m = m.trim_by_plane([0, 0, 1.0], Z4)
        self.rise("ROOF", _main(m), Z4 + 41.0, "Slate", "Red", group="roof")
        self.say("roof")

    @staticmethod
    def luc(sx):
        """The plane of a lucarne's face on the front arm's slope to the side ``sx``."""
        return _at(Facade((sx * 30.6, -77.0), (sx * 30.6, -77.0 + sx)).A, 0, ZR + 7.6)

    @staticmethod
    def louvre(a, h, top, w, sp):
        """A gabled face plate, dark slats in a pale frame: half width, shoulder, peak; the light ``w`` wide springing ``sp`` up."""
        fr = poly([(-a, 0.3), (a, 0.3), (a, h), (0, top), (-a, h)])
        lv = K.arch(w, sp, 40).translate((0, 1.8))
        sl = cs_union([rect(-9, v, 9, v + 0.8) for v in np.arange(2.4, 14, 1.6)]) ^ lv
        return ext(fr, 0, 1.0) - ext(lv, 0.6, 2) + ext(sl, 0.55, 1.0) + ext(fr - lv, 0.95, 1.6) + ext(((lv.offset(0.8, RND, 2.0, 24) - lv) + rect(-a, 0.3, a, 1.4)) ^ fr, 1.55, 2.2)

    @staticmethod
    def funnel(h, led, z):
        """What is open within a ledge that grows in from a square well's walls at 45 degrees."""
        q = lambda e, zz: [(x * e, y * e, zz) for x in (-1, 1) for y in (-1, 1)]
        return M.hull_points(q(h, z - 0.01) + q(h - led, z + led)) + slab(rect(-h + led, -h + led, h - led, h - led), z + led - 0.1, z + led + 9)

    # -------------------------------------------------------------- the tower
    def ring(self, p, z0, z1, layers, T, floor=0.0, bed=None, rim=1.4, orn=None, grow=0.0, below=None):
        """A tower cornice printed upside down: ``layers`` [(out, from, to)] about the plan ``p``, a rim that drops into the walls below
        (``below``, their plan), a bed ``bed`` deep in its top for the walls above."""
        inn = p.offset(-T - 1.0, MIT, 4.0)
        m = union([slab(p.offset(o, MIT if o < 9 else RND, 4.0) - inn, z0 + a, z0 + b) for o, a, b in layers])
        if floor:
            m = m + slab(p.offset(-0.5, MIT, 4.0) - p.offset(-11.0, MIT, 4.0), z1 - floor, z1)      # flush with the top, so that it prints on the plate
        q = (below or p).offset(-T - 0.15, MIT, 4.0)
        m = m + slab(q - q.offset(-1.6, MIT, 4.0), z0 - rim, z0 + 0.6)
        if orn is not None:
            m = m + orn
        if bed is not None:
            m = m - slab(bed.offset(0.15, MIT, 4.0) - (bed.offset(-2.75, MIT, 4.0) if floor else CS()), z1 - 0.8, z1 + 1)
        return _main(m)

    def tower(self):
        sq = lambda h: rect(-h, -h, h, h)
        T = 2.0
        # the shaft, most of it down inside the roof
        m = slab(sq(TH) - sq(TH - T), ZS, ZT1)
        crs = [(4.2, "r"), (4.2, "r")]
        m = m + union([K.rockface(r.at, r.L, ZT1 - 8.4, crs, seed=300 + i) for i, r in enumerate(K.runs(sq(TH)))])
        self.one("TOWER-SHAFT", "Red", _main(m), group="tower")
        belf, bz = sq(B4), 2.6
        f = lambda q: poly([(-q / 2 + 0.3, 1.61), (q / 2 - 0.3, 1.61), (q / 2 - 0.3, 1.1), (0.45, 0.0), (-0.45, 0.0), (-q / 2 + 0.3, 1.1)])
        rs = K.runs(sq(TH))
        orn = union([r.lay(ext(X.rep(f, r.L, 1.61, 3.0), 0.6, 1.5), ZT1) for r in rs])
        m = self.ring(sq(TH), ZT1, ZB, [(0.7, 0, 1.6), (1.9, 1.59, 2.2), (2.6, 2.19, 2.8), (3.2, 2.79, 4.0), (2.6, 3.99, 4.4)], T, floor=2.0, bed=belf, orn=orn)
        self.rise("TOWER-BELT-1", m, ZT1 + 1.6, "Buff", "Red", group="tower", flip=True)
        # the belfry: three open arches a side
        h, z0 = ZB1 - ZB, ZB
        sill, spr = 5.4, 19.6
        r = 3.9
        X3 = (-11.6, 0.0, 11.6)
        op = cs_union([rect(x - r, sill, x + r, spr) + circle((x, spr), r, 40) for x in X3])
        up = rect(-60, spr, 60, 60)
        rel = [((cs_union([circle((x, spr), r + 1.7, 40) - circle((x, spr), r, 40) for x in X3]) ^ up) - cs_union([K.ray((x, spr), a, 1, 30, 0.5) for x in X3 for a in np.linspace(0, 180, 9)[1:-1]]), 0.0, 0.8),
               ((cs_union([circle((x, spr), r + 2.4, 40) for x in X3]) - cs_union([circle((x, spr), r + 1.7, 40) for x in X3])) ^ up, 0.0, 1.2),
               (rect(-17.8, sill - 1.4, 17.8, sill), 0.0, 1.2), (rect(-B4, 0, B4, 1.4), 0.0, 0.6)]
        for x in (-17.0, -5.8, 5.8, 17.0):
            rel += [(rect(x - 0.95, sill, x + 0.95, spr - 2.6), 0.0, 1.0), (poly([(x - 1.0, spr - 2.8), (x + 1.0, spr - 2.8), (x + 1.75, spr - 0.8), (x + 1.75, spr), (x - 1.75, spr), (x - 1.75, spr - 0.8)]), 0.0, 1.6)]
        for i in range(7):                                      # stars along the top
            rel.append((K.star((-18.0 + 6.0 * i, h - 3.4), 2.1, 0.5), 0.0, 0.8))
        rel += [(rect(-B4, h - 7.0, B4, h - 6.2), 0.0, 0.8), (rect(-B4, h - 0.8, B4, h), 0.0, 0.6)]
        m = slab(belf - sq(B4 - bz), z0 - 0.8, ZB1)
        cs = [(2.6, "r"), (4.0, "r"), (2.4, "b"), (4.4, "r"), (4.0, "r"), (2.2, "b"), (4.4, "r")]
        stn = union([K.rockface(e.at, e.L, z0 + 1.4, cs, seed=400 + i, size=(3.0, 4.4)) for i, e in enumerate(K.runs(belf))])
        for k in range(4):
            F = Facade((0, -B4), (B4, -B4))
            T_ = _mul(RZ(k), _at(F.A, 0, z0))
            stn = stn - ext(rect(-19.6, -1, 19.6, 60), -0.5, 3).transform(T_)
            m = m - ext(op, -5, 5).transform(T_) + union([X.soft(X.open_(c - (op if b < 1.5 else CS()), 0.28), a, b) for c, a, b in rel]).transform(T_)
        self.rise("BELFRY", _main(m + stn), z0 + spr - 1.0 + 0.4, "Red", "Buff", group="tower")
        self.one("BELL-FRAME", "Iron", K.bell_frame(B4 - bz - 0.3, 22.0).translate([0, 0, ZB]), group="tower")
        self.one("BELL", "Gold", K.bell().translate([0, 0, ZB + 1.5 + 22.0 - 16.6]), flip=True, group="tower", foot=True)
        # the clock stage on its belt, a turret at each corner
        f = lambda q: circle((0, 0.55), 1.35, 20) - circle((0, 0.55), 0.5, 10)
        orn = union([e.lay(ext(X.rep(f, e.L, 1.61, 3.8), 0.4, 1.4), ZB1) for e in K.runs(belf)])
        ck2 = belf + CK.offset(0.6, RND, 2.0, 48)
        m = union([slab(q - sq(B4 - bz - 1.0), ZB1 + a, ZB1 + b) for q, a, b in ((sq(B4 + 0.5), 0, 1.6), (sq(B4 + 1.2) + four(circle((23.6, -23.6), 4.8, 48)), 1.59, 2.0), (sq(B4 + 1.7) + four(circle((23.6, -23.6), 5.8, 48)), 1.99, 2.4),
                                                                      (sq(B4 + 2.2) + four(circle((23.6, -23.6), 6.8, 48)), 2.39, 2.8), (sq(B4 + 2.6) + four(circle((23.6, -23.6), 7.6, 48)), 2.79, 4.0), (sq(B4 + 2.0) + four(circle((23.6, -23.6), 7.0, 48)), 3.99, 4.4))])
        q = sq(B4 - bz - 0.15)
        m = m + slab(q - sq(B4 - bz - 1.75), ZB1 - 1.4, ZB1 + 0.6) + orn 
        m = m + slab(sq(B4 - 2.0) - sq(12.0), ZC - 2.2, ZC) - slab(CK.offset(0.15, MIT, 4.0) - sq(24.0 - 2.6 - 0.15), ZC - 0.8, ZC + 1)      # a groove for the walls above
        self.rise("TOWER-BELT-2", _main(m), ZB1 + 1.6, "Buff", "Red", group="tower", flip=True)
        T = 2.6
        m = slab(CK - sq(24.0 - T), ZC - 0.8, ZC1)
        cs = [(4.4, "r"), (4.4, "r"), (2.4, "b"), (6.0, "r"), (2.4, "b"), (4.4, "r"), (4.4, "r"), (2.4, "b"), (2.8, "r")]
        stn = union([K.rockface(e.at, e.L, ZC, cs, seed=500 + i, size=(4.4, 7.6), proud=0.5) for i, e in enumerate(K.runs(CK))])
        rd = 14.6
        lab = [(((circle((0, 0), rd + 2.6, 72) - circle((0, 0), rd + 0.5, 72)) ^ rect(-60, 0, 60, 60)) - cs_union([K.ray((0, 0), a, 1, 30, 0.5) for a in np.linspace(0, 180, 18)[1:-1]]), 0.0, 1.2),
               (K.both(poly([(rd + 0.5, 0.05), (rd + 3.1, 0.05), (rd + 3.1, -1.4), (rd + 1.6, -3.0), (rd + 0.5, -3.0)])), 0.0, 1.4)]
        clear = circle((0, 0), rd + 3.0, 72) + rect(-rd - 3.4, -3.4, rd + 3.4, 0.4)
        for k in range(4):
            T_ = _mul(RZ(k), _at(Facade((0, -24.0), (24.0, -24.0)).A, 0, ZD))
            stn = stn - ext(clear, -0.5, 3).transform(T_)
            m = m - ext(circle((0, 0), rd + 0.2, 96), -0.8, 5).transform(T_) + union([X.soft(c, a, b) for c, a, b in lab]).transform(T_)
        e = 24.0 - T                                            # a lip for the cornice, on a ledge that grows out of the wall
        m = m + ((slab(sq(e + 0.1), ZC1 - 4.6, ZC1) - self.funnel(e, 2.8, ZC1 - 4.6)) + slab(sq(e - 1.15) - sq(e - 2.8), ZC1 - 0.1, ZC1 + 1.6))
        self.rise("CLOCK-STAGE", _main(m + (stn - slab(sq(23.0), 0, 300))), ZD + 0.4, "Red", "Buff", group="tower")
        d = K.dial(rd)
        for k in range(4):
            self.flat(f"DIAL-{k + 1}", _mul(RZ(k), _at(Facade((0, -24.0), (24.0, -24.0)).A, 0, ZD, -0.8)), d, 1.4, "Buff", "Iron", group="tower", key="DIAL")
        self.say("tower")
        self.head()

    def head(self):
        sq = lambda h: rect(-h, -h, h, h)
        cn = lambda r: four(circle((23.6, -23.6), r, 64))
        z = ZC1
        T = 2.6
        in_ = sq(24.0 - T - 1.0)
        m = slab((sq(24.6) + cn(6.4)) - in_, z, z + 4.2) + slab((sq(25.0) + cn(6.8)) - in_, z, z + 1.2) + slab((sq(25.4) + cn(7.2)) - in_, z + 0.4, z + 0.81)
        self.rise("TOWER-CORNICE-1", _main(m), z + 1.2, "Buff", "Red", group="tower")
        p = sq(24.0) + cn(5.8)
        z1 = z + 4.2
        m = union([slab((sq(24.0 + o) + cn(5.8 + o)) - in_, z1 + a, z1 + b) for o, a, b in ((2.8, 0, 0.6), (3.4, 0.4, 1.0), (4.0, 0.8, 2.4), (3.6, 2.39, 2.8))])
        dr = []
        for r in K.runs(p):
            n, w = X.fit(r.L, 4.4)
            for j in range(n):
                u = w * (j + 0.5)
                b = ext(poly([(u - 1.1, 2.9), (u - 1.1, 1.2), (u, 0.1), (u + 1.1, 1.2), (u + 1.1, 2.9)]), 0.8, 2.4)
                dr.append(r.lay(b, z1 - 2.8))
        m = m + union(dr)
        base = 25.2
        cor = m + slab(cn(7.9), z1 + 1.2, z1 + 2.8)
        # the roof: ribbed tiles, a louvred dormer on each slope
        zb, zt, top = ZT - 0.8, ZTOP, 4.6
        hw = lambda zz: base - (base - top) * max(0.0, zz - ZT) / (zt - ZT)
        quad4 = lambda e, zz: [(x * e, y * e, zz) for x in (-1, 1) for y in (-1, 1)]
        rows, combs = [slab(sq(base), zb, ZT + 0.01)], []
        zs = [ZT]
        while zs[-1] < zt - 0.1:
            zs.append(min(zs[-1] + 2.4, zt))
        jn, rb = [], []
        for i, (a, b) in enumerate(zip(zs[:-1], zs[1:])):
            rows.append(M.hull_points(quad4(hw(a) + (0.45 if i else 0.0), a) + quad4(hw(b), b)))
            for u in np.arange(-30 + (1.5 if i % 2 else 0), 30, 3.0):
                jn.append(rect(u - 0.25, a, u + 0.25, b + 0.01))
                rb.append(rect(u + 1.2, a, u + 1.8, b))
        m = union(rows)
        sm = lambda d: M.hull_points(quad4(base - d, ZT) + quad4(top - d, zt)) + slab(sq(base - d), zb, ZT + 0.01)
        cmb = _pos(ext(cs_union(jn), 0, 40).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])))
        wedge = poly([(0, 0), (40, -40), (-40, -40)])
        cmb = (cmb ^ slab(wedge, 0, 400)) - sm(0.25)
        ribs = _pos(ext(cs_union(rb), 0, 40).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]]))) ^ slab(wedge, 0, 400) ^ (sm(-0.75) - sm(0.1))
        dm = []
        for k in range(4):
            m = (m - cmb.rotate([0, 0, 90.0 * k])) + ribs.rotate([0, 0, 90.0 * k])
        yf = 23.7
        prof = poly([(-5.8, 0), (5.8, 0), (5.8, 12.0), (0, 18.8), (-5.8, 12.0)])
        rf = poly([(-6.9, 11.5), (-5.6, 11.5), (0, 18.0), (5.6, 11.5), (6.9, 11.5), (6.9, 12.7), (0, 20.8), (-6.9, 12.7)])
        z0 = ZT + 2.4
        to = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, z0]])
        dorm = _pos(ext(prof, 6.0, yf).transform(to)) + _pos(ext(rf, 6.0, yf + 1.2).transform(to))
        for k in range(4):
            m = m + dorm.rotate([0, 0, 90.0 * k]) - _pos(ext(prof, yf, yf + 3).transform(to)).rotate([0, 0, 90.0 * k])
        hollow = M.hull_points(quad4(base - 1.9, zb - 1) + quad4(base - 1.9, ZT) + quad4(1.0, zt - 9.0)) + slab(sq(base - 1.9), zb - 1, ZT)
        m = m - hollow - M.cylinder(4.4, 2.75, 2.75, 32).translate([0, 0, zt - 4.3]) - M.cylinder(1.4, 2.75, 4.15, 32).translate([0, 0, zt - 1.35])
        cap = lambda e: revolve([(0, 0), (7.5 + e, 0), (7.5 + e, 2.4), (1.6 + e, 18.6), (1.9 + e, 30), (0, 30)], 48)
        for k in range(4):
            at = lambda q: q.translate([23.6, -23.6, zb]).rotate([0, 0, 90.0 * k])
            m = (m + (at(cap(2.05)) ^ sm(0.0))) - at(cap(0.45))
        m = _main(m)
        self.one("TOWER-ROOF", "Red", m, group="tower")
        cor = cor - slab(m.slice(zb + 0.2).offset(0.15, MIT, 4.0) + cn(7.2), ZT - 0.8, ZT + 1)
        self.one("TOWER-CORNICE-2", "Buff", _main(cor), flip=True, group="tower")
        fr = poly([(-5.0, 0.3), (5.0, 0.3), (5.0, 11.7), (0, 17.6), (-5.0, 11.7)])
        lv = K.arch(6.2, 8.4, 40).translate((0, 2.2))
        pl = ext(fr, 0, 1.0) - ext(lv, 0.6, 2)
        sl = cs_union([rect(-4, v, 4, v + 0.8) for v in np.arange(2.8, 14, 1.6)]) ^ lv
        face = pl + ext(sl, 0.55, 1.0) + ext(fr - lv, 0.95, 1.6) + ext(lv.offset(1.0, RND, 2.0, 24) - lv, 1.55, 2.2) + ext(rect(-4.6, 0.3, 4.6, 1.5) + circle((0, 14.4), 1.0, 18), 1.55, 2.2)
        for k in range(4):
            self.flat(f"DORMER-{k + 1}", _mul(RZ(k), _at(Facade((0, -yf), (9, -yf)).A, 0, z0)), face, 1.0, "Iron", "Buff", group="tower", key="DORMER")
        sp, zz = K.spire(7.3, 1.8, 1.8, step=0.7)
        zz += 1.4
        c = revolve([(0, 0), (7.0, 0), (7.0, 0.8), (7.5, 1.4), (0, 1.4)], 56) + sp.translate([0, 0, 1.39]) + M.cylinder(1.8, 1.5, 1.3, 24).translate([0, 0, zz - 0.1]) + M.sphere(1.9, 24).translate([0, 0, zz + 2.8])
        zg = zb + round((zz + 0.8) / 0.2) * 0.2
        for k in range(4):
            self.rise(f"TOWER-CAP-{k + 1}", c.translate([23.6, -23.6, zb]), zg, "Red", "Gold", group="tower", k=k, key="TOWER-CAP")
        self.one("EAGLE", "Gold", K.eagle().translate([0, 0, zt]), group="tower", foot=True)
        self.say("head")

    # -------------------------------------------------------------- the ground
    def ground(self):
        inn = FP.offset(-2.2, MIT, 4.0)
        z0, z1 = ZG - 0.6, ZF
        m = slab(FP - inn, z0, z1) + slab(PL.offset(1.4, MIT, 4.0) - PL.offset(-T1 - 2.0, MIT, 4.0), z1 - 2.2, z1) + slab(four(circle(Q, R + 1.6, 128)) - PL.offset(-4.2, MIT, 4.0), z1 - 2.2, z1)
        stn = union([K.rockface(r.at, r.L, ZG, [(4.8, "r"), (4.8, "r"), (2.4, "b")], seed=700 + i, size=(7.0, 12.0), proud=0.75) for i, r in enumerate(K.runs(FP)) if r.L > 2])
        sec = lambda deg, r0, r1: poly([(Q[0] + r * math.cos(t), Q[1] + r * math.sin(t)) for r, tt in ((r1, np.radians(np.linspace(-45 - deg, -45 + deg, 25))), (r0, np.radians(np.linspace(-45 + deg, -45 - deg, 25)))) for t in tt])
        rs = R + 1.6
        stn = stn - slab(four(sec(35.6, 20, 80)), 0, 50)
        for k in range(4):                                      # barred cellar lights under each gable
            for x in (-17.0, 0.0, 17.0):
                T_ = _mul(RZ(k), _at(Facade((0, -A - 1.4), (9, -A - 1.4)).A, x, 0))
                o = rect(-4.2, 4.6, 4.2, 10.2)
                stn = stn - ext(o.offset(1.0, MIT, 4.0), -0.5, 3).transform(T_)
                bars = cs_union([rect(u - 0.5, 4, u + 0.5, 11) for u in (-2.1, 0, 2.1)])
                m = m - (ext(o - bars, -1.0, 2)).transform(T_) + X.soft(o.offset(1.0, MIT, 4.0) - o, 0.0, 0.5).transform(T_)
        m = m + stn
        a0 = -45.0
        pg = [(Q[0] + (R - 2.3) * math.cos(math.radians(a0 + c)), Q[1] + (R - 2.3) * math.sin(math.radians(a0 + c))) for c in COLS]
        m = m - slab(four(_dots(pg, 1.65)), z1 - 1.6, z1 + 1) - slab(PL.offset(0.15, MIT, 4.0) - PL.offset(-T1 - 0.15, MIT, 4.0) + (_sq(POSTS, 2.45) ^ PL), z1 - 1.2, z1 + 1)
        gr = []
        for i, r in enumerate(np.arange(5.0, R - 5, 7.0)):
            gr.append(circle(Q, r + 0.25, 72) - circle(Q, r - 0.25, 72))
            n = max(4, round(math.tau * r / 11))
            gr += [K.ray(Q, 360 * (j + 0.5 * (i % 2)) / n, r, r + 7.0, 0.5) for j in range(n)]
        m = m - slab(four((cs_union(gr) ^ circle(Q, R - 6.0, 96)) - PL.offset(1.0, MIT, 4.0).rotate(0)), z1 - 0.4, z1 + 1)
        self.one("FOUNDATION", "Granite", _main(m), flip=True, group="foundation")
        # a flight of steps to every porch, its cheeks carrying lamps
        g = 0.2
        st = []
        for j in range(5):
            st.append(slab(sec(27.5, rs + g, rs + g + 3.0 * (j + 1)), ZG, ZF - 2.0 * (j + 1)))
        ck = []
        for s in (-1, 1):
            f = lambda r0, r1, a, b: poly([(Q[0] + r * math.cos(t), Q[1] + r * math.sin(t)) for r, tt in ((r1, np.radians(-45 + s * np.linspace(a, b, 9))), (r0, np.radians(-45 + s * np.linspace(b, a, 9)))) for t in tt])
            for a, b, r1, z in ((27.2, 34.6, 7.6, ZF - 0.6), (27.0, 34.9, 7.9, None), (27.2, 34.6, 16.0, ZF - 7.6), (27.0, 34.9, 16.3, None)):
                if z is not None:
                    zl = z
                    ck.append(slab(f(rs + g, rs + r1, a, b), ZG, z))
                else:
                    ck.append(slab(f(rs + g, rs + r1, a, b), zl - 0.01, zl + 1.4))
        lp = []
        for s in (-1, 1):
            a = math.radians(-45 + s * 31.0)
            lp.append((Q[0] + (rs + 4.0) * math.cos(a), Q[1] + (rs + 4.0) * math.sin(a)))
        m = union(st) + union(ck)
        zl = ZF - 0.6 + 1.4
        m = m - slab(_dots(lp, 1.55), zl - 2.6, zl + 1) - union([M.cylinder(1.1, 1.55, 2.65, 32).translate([x, y, zl - 1.05]) for x, y in lp])
        for k in range(4):
            self.one(f"STEPS-{k + 1}", "Granite", _main(m), k=k, group="foundation", key="STEPS")
            for i, (x, y) in enumerate(lp):
                l = (K.lamp() + K.globes()).translate([x, y, zl])
                self.rise(f"LAMP-{2 * k + i + 1}", l, round((zl + 13.6 + 2.4) / 0.2) * 0.2 - 2.4, "Iron", "Buff", k=k, group="square", key="LAMP", foot=True)
        # the square: flags, kerbed lawns
        H = 118.0
        sqr = lambda h, c: poly([(-h + c, -h), (h - c, -h), (h, -h + c), (h, h - c), (h - c, h), (-h + c, h), (-h, h - c), (-h, -h + c)])
        G = sqr(H, 34.0)
        d = np.array([1.0, -1.0]) / math.sqrt(2)
        walk = cs_union([sec(37.0, 10, 52.5), poly([(Q[0] + d[0] * t - d[1] * w * -1, Q[1] + d[1] * t + d[0] * w * -1) for t, w in ((20, -25), (120, -25), (120, 25), (20, 25))])])
        pan = sqr(H - 7.0, 30.0) - four(walk) - FP.offset(1.0, MIT, 4.0)
        pan = cs_union([c for c in pan.offset(-1.5, RND, 2.0, 24).offset(1.5, RND, 2.0, 24).decompose() if c.area() > 200])
        m = slab(G - FP.offset(-5.0, MIT, 4.0), 0, ZG)
        kerb = (pan.offset(1.3, MIT, 4.0) - pan) - FP.offset(1.0, MIT, 4.0)
        j = []
        for i, v in enumerate(np.arange(-H, H, 6.0)):
            j.append(rect(-H, v - 0.25, H, v + 0.25))
            j += [rect(u - 0.25, v, u + 0.25, v + 6.0) for u in np.arange(-H + (4.5 if i % 2 else 0), H, 9.0)]
        flag = cs_union(j) ^ G.offset(-1.2, MIT, 4.0)
        m = m - slab(flag - pan.offset(1.3, MIT, 4.0) - FP.offset(1.4, MIT, 4.0), ZG - 0.4, ZG + 1)
        m = m + slab(kerb, ZG - 0.1, ZG + 1.0) - slab(pan, 1.0, 9)
        m = m - slab(FP.offset(0.15, MIT, 4.0) - FP.offset(-2.35, MIT, 4.0), ZG - 0.6, ZG + 1)
        self.one("SQUARE", "Walk", _main(m), group="foundation")
        self.pan = pan
        self.lawns(pan)
        self.say("ground")

    def lawns(self, pan):
        rng = np.random.default_rng(5)
        zp, zt = 1.0, ZG + 0.6
        cs = [c for c in pan.offset(-0.2, MIT, 4.0).decompose()]
        for k in range(4):
            c = max((c.rotate(-90.0 * k) for c in cs), key=lambda c: -(c.bounds()[1] + c.bounds()[3]))
            m = slab(c, zp, zt)
            blade = lambda: rect(-0.8, -0.25, 0.8, 0.25).rotate(rng.uniform(0, 180)).translate((rng.uniform(-80, 80), rng.uniform(-112, -80)))
            tuft = [slab(cs_union([blade() for _ in range(520)]), zt - 0.1, zt + 0.2)]
            m = m + (union(tuft) ^ slab(c.offset(-0.6, MIT, 4.0), 0, 20))
            by = -A - 8.4
            it = ("stone", "gun", "font", "gun")[k]
            for x, y, r, h in ((49.0, -95.5, 4.6, 24.0), (-51.5, -103.0, 4.4, 21.0)):
                if (circle((x, y), r + 0.4, 24) - c).area() < 0.5:
                    m = m + self.cedar(r, h, 11 + k).translate([x, y, zt - 0.2])
            if it == "stone":
                p, col, ob = rect(-6.15, by - 6.15, 6.15, by + 6.15), "Granite", [("SETTLERS-STONE", "Granite", K.obelisk().translate([0, by, zt - 0.8]))]
            elif it == "gun":
                p = rect(-9.15, by - 5.15, 9.15, by + 5.15)
                a, b = K.cannon()
                ob = [("GUN-BLOCK", "Granite", a.rotate([0, 0, 90]).translate([0, by, zt - 0.8])), ("GUN", "Iron", b.rotate([0, 0, 90]).translate([0, by, zt - 0.8]))]
            else:
                p, ob = circle((0, by), 6.15, 48), [("FOUNTAIN", "Granite", K.fountain().translate([0, by, zt - 0.8]))]
            m = m - slab(p, zt - 0.8, zt + 9)
            for x in (-19.0, 19.0):
                bb = K.bench()
                m = m - slab(rect(x - 7.8, -109.0, x + 7.8, -102.6), zt - 0.4, zt + 9)
                self.one(f"BENCH-{k + 1}{'a' if x < 0 else 'b'}", "Iron", bb.translate([x - 7.5, -103.4, zt - 0.4]), k=k, group="square", key="BENCH")
            self.one(f"LAWN-{k + 1}", "Lawn", _main(m), k=k, group="square")
            for n, col, q in ob:
                self.one(f"{n}-{k + 1}" if n.startswith("GUN") else n, col, q, k=k, group="square", key=n)

    @staticmethod
    def cedar(r, h, seed):
        """A red cedar in overlapping sprays, solid, as wide at the foot as anywhere; no spray leans out over 45 degrees."""
        rng = np.random.default_rng(seed)
        n, st = 72, 0.4
        th = np.arange(n) * math.tau / n
        ph = [rng.uniform(0, 1, 9) for _ in range(2)]
        lobe = lambda t, q: np.interp((t * 9 / math.tau) % 9, np.arange(10), np.append(q, q[0]))
        out, was = [], None
        for k in range(int(h / st)):
            z = k * st
            f = z / h
            body = r * min(1.0, 1.18 * math.sqrt(max(0.0, 1 - f ** 1.5)) * (1 - 0.42 * f))
            s1 = (z / 3.4 + lobe(th, ph[0]) * 1.7 + 0.12 * np.sin(5 * th)) % 1.0
            s2 = (z / 2.1 + lobe(th + 0.4, ph[1]) * 1.3) % 1.0
            q = np.maximum(body * (1.0 - 0.24 * s1 - 0.10 * s2) + 0.25, 0.7)
            q = (np.roll(q, 1) + 2 * q + np.roll(q, -1)) / 4
            q = np.maximum(q, 0.92 * r) if k == 0 else np.minimum(q, was + 0.34)
            was = q
            out.append(slab(poly([(a * math.cos(b), a * math.sin(b)) for a, b in zip(q, th)]), z, z + st + 0.01))
        return union(out)


def _pos(m):
    return m if m.volume() > 0 else m.mirror((0, 0, 1))


def build():
    m = Court()
    m.walls()
    m.porches()
    m.courses()
    m.gables()
    m.roof()
    m.tower()
    m.ground()
    m.kit.drop_specks()
    return m.kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUTD = os.path.join(HERE, "..", "..", "out", "bowdry")
    os.makedirs(OUTD, exist_ok=True)
    kit = build()
    print(len(kit.parts), "parts")
    json.dump({"materials": PALETTE, "views": VIEWS}, open(os.path.join(OUTD, "palette.json"), "w"), indent=1)
    if "check" in sys.argv:
        bad = kit.interference()
        print("interfering pairs:", len(bad))
        for b in bad[:80]:
            print("  ", b)
        print("bed:", kit.bed_check())
    kit.render_npz(os.path.join(OUTD, "bowdry.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUTD, "kit"), layer=0.2)
        slice_check(os.path.join(OUTD, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
