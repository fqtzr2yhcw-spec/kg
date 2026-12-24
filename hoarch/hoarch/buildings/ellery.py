"""The Ellery Mills: an original HO-scale (1:87.1) New England textile mill of 1836 on both banks of its river; building 115 of the
city and factory batch. Its ornament is hoarch.textile.

Two gabled mills stand on the banks with a clerestory monitor along each ridge. A third is built across the water between them on
three granite arches. The river comes through the arches, drops over a stepped weir into the foreground and runs out under a low
stone footbridge; one arch feeds a race with a rack-and-pinion gate and an open pit where a breast wheel turns against the east mill's
wall. The east mill has the stair tower: the counting-room door, a clock with three faces, an open belfry with its bell, and a ram
walking on a shuttle for a weathervane.

Random granite rubble below, painted clapboards above, laid so that their joints run on the slant like the lines in twill cloth.
Everything carved on it comes out of the mill: shuttles, bobbins, cotton bolls, skeins of yarn, a ram's horns, coverlet patterns.

usage: python3 -m hoarch.buildings.ellery [check] [export]
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from hoarch import textile as X
from hoarch.core import Facade, box, circle, cs_union, inv34, poly, rect, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block
from hoarch.storybook import peel_foot

MIT, RND = JoinType.Miter, JoinType.Round
NAME = "The Ellery Mills"
COLORS = {"Granite": "#A6A9AA", "Clapboard": "#F7D959", "Trim": "#FFFFFF", "Green": "#057748", "Roof": "#5F6367", "Copper": "#AA6443", "Water": "#0078BF",
          "Yard": "#D3B7A7", "Wood": "#6F5034", "Windows_White": "#FFFFFF", "Windows_Green": "#057748"}
RENDER_MAT = {"Granite": "millgranite", "Clapboard": "millyellow", "Trim": "milltrim", "Green": "millgreen", "Roof": "millslate", "Copper": "millcopper", "Water": "millwater",
              "Yard": "millyard", "Wood": "millwood", "Windows_White": "milltrim", "Windows_Green": "millgreen", "Glass": "glass"}
_R = {"Granite": 0.9, "Clapboard": 0.8, "Trim": 0.75, "Green": 0.6, "Roof": 0.7, "Copper": 0.45, "Water": 0.3, "Yard": 0.95, "Wood": 0.85}
PALETTE = {RENDER_MAT[k]: [COLORS[k], r, 0.35 if k == "Copper" else 0.0] for k, r in _R.items()}
VIEWS = {"hero": [-27, 17, 70, 0.75, [0, 0, -20]], "front": [0, 8, 85, 0.74, [0, 0, -11]], "rear": [152, 20, 70, 0.75, [0, 0, -17]], "left": [-80, 10, 85, 0.7, [0, 0, 0]],
         "steps": [-27, 26, 70, 0.83, [0, 0, -20]], "water": [-13, 25, 85, None, [122, 56, 20], 310], "tower": [-27, 9, 85, None, [186, 30, 152], 430],
         "office": [-24, 9, 85, None, [190, 16, 50], 330], "yard": [-30, 14, 85, None, [46, 30, 50], 380]}

# ------------------------------------------------------------------ the plan and the heights
SX, SY = 240.0, 184.0                              # the whole site
X0, X1 = 82.0, 158.0                               # the river between its banks
YW = 84.0                                          # the weir's crest; below it the tail water, above it the pond
WL, WU = 2.4, 14.0                                 # the tail water and the pond
ZF = 18.0                                          # the yards and the mills' ground floors
Z0 = 17.4                                          # the walls stand in a groove
S1 = 52.0                                          # the granite storey ends
RJ = 4.0                                           # the string course
Z2 = S1 + RJ                                       # the painted storey
ZA = 84.0                                          # its walls end; the cornice begins
ZC = 90.0                                          # the ceiling
ZE = 90.0
ZR = 95.0                                          # the roof stands here
T1, T2 = 2.0, 1.8                                  # granite and board walls
PR_, EO = 0.62, 4.6                                # the roofs' slope, the eaves
MH, MZ = 11.0, 123.0                               # the monitors: half their width, their eaves
MP = 0.5                                           # and their slope
PW = rect(8, 36, 82, 156)
PE = rect(158, 36, 232, 156)
PT = rect(181, 12, 209, 36)                        # the stair tower
PM = rect(82.1, 92, 157.9, 150)                    # the mill over the water
ZM = [13.4, 39.0, 42.0, 65.0, 71.0]                # the arcade, the belt, the storey, the cornice, the roof
TZ = [Z0, 56.0, 60.0, 90.0, 95.0, 124.0, 129.0, 155.0, 159.0]    # the tower: storey, belt, storey, belt, clock, cornice, belfry, cornice, roof


def _F(b):
    x0, y0, x1, y1 = b
    return dict(front=Facade((x0, y0), (x1, y0)), right=Facade((x1, y0), (x1, y1)), rear=Facade((x1, y1), (x0, y1)), left=Facade((x0, y1), (x0, y0)))


FW, FE, FT, FM = (_F(p.bounds()) for p in (PW, PE, PT, PM))
SIDES = ("front", "right", "rear", "left")
ARCH = [(97.0, 11.0, 18.0), (125.0, 11.0, 18.0), (147.5, 6.5, 20.0)]     # centre, radius, spring: two for the weir, one for the race
PIT = (137.0, 140.0)                               # the wheel pit's wall
WY, WZ = 57.0, 18.8                                # the wheel's axle
ABUT = rect(80, 88.6, 160, 153.4)                  # nothing stands proud here: the river mill meets the others
TV = rect(178.2, 0, 211.8, 36.05)                  # and here the tower does

JOINT_W = dict(pitch=5.0, margin=0.0, layers=[dict(kind="course", h=2.4, orn="bobbinslaidinarow"), dict(kind="crown", h=1.6, orn="roundshelfa")])
JOINT_E = dict(pitch=9.0, margin=0.0, layers=[dict(kind="course", h=2.4, orn="shuttleswiththread"), dict(kind="crown", h=1.6, orn="roundshelfb")])
JOINT_M = dict(pitch=2.6, margin=0.0, layers=[dict(kind="course", h=1.4, orn="heddleeyes"), dict(kind="crown", h=1.6, orn="bevelshelf")])
JOINT_T1 = dict(pitch=3.0, margin=0.0, layers=[dict(kind="course", h=2.4, orn="wovenbasketband"), dict(kind="crown", h=1.6, orn="towershelf")])
JOINT_T2 = dict(pitch=4.0, margin=0.0, layers=[dict(kind="course", h=3.4, orn="fleececurls"), dict(kind="crown", h=1.6, orn="towershelf2")])
JOINT_T3 = dict(pitch=4.6, margin=0.0, layers=[dict(kind="course", h=3.4, orn="hangingspindles"), dict(kind="crown", h=1.6, orn="belfryfloor")])
EAVE_W = dict(pitch=11.05, margin=0.0, layers=[dict(kind="frieze", h=7.6, orn="coverletpines"), dict(kind="crown", h=3.4, orn="curlbracketsa")])
EAVE_E = dict(pitch=11.05, margin=0.0, layers=[dict(kind="frieze", h=7.6, orn="coverletroses"), dict(kind="crown", h=3.4, orn="steppedbracketsa")])
EAVE_M = dict(pitch=8.0, margin=0.0, layers=[dict(kind="frieze", h=4.4, orn="weaversdraftsteps"), dict(kind="crown", h=1.6, orn="riverledge")])
EAVE_T = dict(pitch=3.4, margin=0.0, layers=[dict(kind="course", h=2.4, orn="warpfringe"), dict(kind="crown", h=1.6, orn="belfrycap")])


def _windows():
    """[(block, facade, name, u, z, spec, kind, colour)]"""
    g, w = "Windows_Green", "Windows_White"
    sh, bo, ha, ho, wa, st, r0, r1 = X.win_shuttle(), X.win_boll(), X.win_hank(), X.win_horns(), X.win_warp(), X.win_stair(), X.win_reed(), X.win_reed(kind=1)
    ld, bk0, bk1 = X.door_load(), X.door_back(), X.door_back(kind=1)
    S, B, H, R, V = 25.6, 60.1, 25.0, 25.0, 60.3
    four = (16.0, 45.4, 74.6, 104.0)
    out = [("W", "front", f"w1-front-{i}", u, S, sh, "window", g) for i, u in ((1, 13.5), (2, 60.5))]
    out += [("W", "front", f"w2-front-{i}", u, B, bo, "window", w) for i, u in ((1, 13.5), (2, 60.5))]
    out += [("W", "left", f"w1-side-{i + 1}", 120 - u, S, sh, "window", g) for i, u in enumerate(four)] + [("W", "left", f"w2-side-{i + 1}", 120 - u, B, bo, "window", w) for i, u in enumerate(four)]
    out += [("W", "right", f"w1-river-{i}", u, S, sh, "window", g) for i, u in ((1, 14.0), (2, 40.0))] + [("W", "right", f"w2-river-{i}", u, B, bo, "window", w) for i, u in ((1, 14.0), (2, 40.0))]
    out += [("W", "rear", f"w1-rear-{i}", u, R, r0, "window", g) for i, u in ((1, 14.0), (2, 60.0))] + [("W", "rear", f"w2-rear-{i + 1}", u, V, r1, "window", w) for i, u in enumerate((14.0, 37.0, 60.0))]
    out += [("W", "front", "load-1", 37.0, 19.4, ld, "door", g), ("W", "front", "load-2", 37.0, 57.4, ld, "door", g), ("W", "rear", "yard-w", 37.0, 19.0, bk1, "door", g)]
    out += [("E", "front", f"e1-front-{i}", u, H, ha, "window", g) for i, u in ((1, 10.2), (2, 63.8))] + [("E", "front", f"e2-front-{i}", u, B, ho, "window", w) for i, u in ((1, 10.2), (2, 63.8))]
    out += [("E", "right", f"e1-side-{i + 1}", u, H, ha, "window", g) for i, u in enumerate(four)] + [("E", "right", f"e2-side-{i + 1}", u, B, ho, "window", w) for i, u in enumerate(four)]
    out += [("E", "left", "e1-river-1", 112.0, H, ha, "window", g)] + [("E", "left", f"e2-river-{i}", 120 - u, B, ho, "window", w) for i, u in ((1, 14.0), (2, 40.0))]
    out += [("E", "rear", f"e1-rear-{i}", u, R, r1, "window", g) for i, u in ((1, 14.0), (2, 60.0))] + [("E", "rear", f"e2-rear-{i + 1}", u, V, r0, "window", w) for i, u in enumerate((14.0, 37.0, 60.0))]
    out += [("E", "rear", "yard-e", 37.0, 19.0, bk0, "door", g)]
    out += [("M", f, f"m-{f}-{i + 1}", u, 44.4, wa, "window", w) for f in ("front", "rear") for i, u in enumerate((13.9, 37.9, 61.9))]
    out += [("T", "front", "office", 14.0, 19.6, X.door_office(), "door", w), ("T", "left", "t1-left", 12.0, 27.0, ha, "window", g), ("T", "right", "t1-right", 12.0, 27.0, ha, "window", g)]
    out += [("T", f, f"t2-{f}", 14.0 if f == "front" else 12.0, 62.3, st, "window", w) for f in ("front", "left", "right")]
    return out


WINS = _windows()
FAC = dict(W=FW, E=FE, T=FT, M=FM)
BLOCKS = [Block(n, [tuple(q) for q in p.to_polygons()[0]], ZF, ZE) for n, p in (("west", PW), ("east", PE), ("stairtower", PT), ("river", PM))]
_B = dict(zip("WETM", BLOCKS))


def _edge(b, f):
    m = (f.p0 + f.p1) / 2
    return b.locate(m[0], m[1])[0]


OPENINGS = [SimpleNamespace(name=n, kind=k, block=_B[b], edge=_edge(_B[b], FAC[b][f]), u=u, v0=z - ZF, spec=dict(cut=s["cut"], landing=s["seat"])) for b, f, n, u, z, s, k, _ in WINS]


# ------------------------------------------------------------------ helpers
def _main(m):
    return max(m.decompose(), key=lambda c: c.volume())


def _at(A, u, v, w=0.0):
    A = np.array(A, float)
    return np.c_[A[:, :3], A[:, 3] + A[:, 0] * u + A[:, 1] * v + A[:, 2] * w]


def _rep(cs, L, p, m=0.0):
    n, q = X._fit(L - 2 * m, p)
    return cs_union([cs.translate((m + q * (k + 0.5), 0)) for k in range(n)])


def _slope(f, d0, z0, p):
    """A roof's frame: u along the wall, v up the slope, w out of it; its origin ``d0`` outside the wall at height ``z0``."""
    c, s = 1 / math.hypot(1, p), p / math.hypot(1, p)
    o = f.p0 + f.n * d0
    return np.array([[f.u[0], -f.n[0] * c, f.n[0] * s, o[0]], [f.u[1], -f.n[1] * c, f.n[1] * s, o[1]], [0, s, c, z0]])


def _ring(p, inn, out, a, b, void=None):
    c = (p.offset(out, MIT, 4.0) if out else p) - p.offset(-inn, MIT, 4.0)
    if void is not None:
        c = c - (void - p)
    return slab(c, a, b)


def _rebate(p, c, t=1.1):
    """What the corner boards take out of a plan: an L at every corner."""
    x0, y0, x1, y1 = p.bounds()
    r = lambda x, s, y, k, a, b: rect(min(x + s * a, x + s * b), min(y + k * a, y + k * b), max(x + s * a, x + s * b), max(y + k * a, y + k * b))
    return cs_union([r(x, s, y, k, -1, c) - r(x, s, y, k, t, 9) for x, s in ((x0, 1), (x1, -1)) for y, k in ((y0, 1), (y1, -1))])


class Mills:
    def __init__(self):
        self.kit = Kit(NAME, COLORS, RENDER_MAT)
        self.t0 = time.time()
        self.pock, self.rock = [], []

    def say(self, *a):
        print(*a, round(time.time() - self.t0, 1), flush=True)

    def add(self, name, colour, m, P=None, A=None, group="", change=None, render=None, foot=False):
        if A is not None:
            P = inv34(A)
        if change:
            change = (round(change[0], 1), change[1])
        p = self.kit.add(name, colour, m, P=P, group=group, change=change, render=render)
        if foot:
            p.foot = peel_foot
        return p

    def flat(self, name, A, m, h=1.4, c0="Green", c1="Trim", group="cornice", foot=False):
        """A plate printed on its back in two colours, the change ``h`` up."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], h + 0.004)
        return self.add(name, c0, m.transform(A), A=A, group=group, change=(h, c1), render=[(c0, lo.transform(A)), (c1, hi.transform(A))], foot=foot)

    def upside(self, name, m, z, c0, c1, group="cornice"):
        """A ring printed upside down: ``c0`` from its top down to ``z``, ``c1`` below."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z - 0.004)
        return self.add(name, c0, m, P=print_flip(), group=group, change=(m.bounding_box()[5] - z, c1), render=[(c0, hi), (c1, lo)])

    # -------------------------------------------------------------- windows, and the holes they go in
    def cuts(self, b, z0, z1):
        """(what to take out of a storey of block ``b``, the flat beds the frames sit on)."""
        c, p = [], []
        for bb, f, n, u, z, s, k, col in WINS:
            if bb != b or not z0 - 1 <= z < z1:
                continue
            q = s["seat"].bounds()
            F = FAC[b][f]
            assert q[0] + u > 0.2 and q[2] + u < F.L - 0.2, (n, "off its wall", q[0] + u, F.L - q[2] - u)
            assert q[1] + z > z0 - 0.7 and q[3] + z < z1 - 0.05, (n, "too high or low", q[1] + z - z0, z1 - q[3] - z)
            A = _at(F.A, u, z)
            if n == "office":                                   # a green leaf, the frame white from the wall's face out
                hi, lo = (s["insert"] - s["glass"]).split_by_plane([0, 0, 1.0], 0.004)
                self.add("DOOR-" + n, "Windows_Green", s["insert"].transform(A), A=A, group="inserts", change=(2.2, "Windows_White"), render=[(cc, m.transform(A)) for cc, m in (("Glass", s["glass"]), ("Windows_Green", lo), (col, hi))])
                self.flat("OFFICE-SIGN", _at(A, 0, 0, 0.6), s["board"].translate([0, 0, -0.6]), group="inserts")
            else:
                self.add(("DOOR-" if k == "door" else "WIN-") + n, col, s["insert"].transform(A), A=A, group="inserts", render=[(cc, m.transform(A)) for cc, m in (("Glass", s["glass"]), (col, s["insert"] - s["glass"]))])
            c.append(ext(s["cut"], -9.0, 3.0).transform(A))
            p.append(ext(s["seat"].offset(0.2, MIT, 4.0), -1.0, 0.0).transform(A))
        return union(c) if c else M(), union(p) if p else M()

    def posts(self, p, w=2.3, d=4.2):
        x0, y0, x1, y1 = p.bounds()
        return [(x, y) for x in (x0 + d, x1 - d) for y in (y0 + d, y1 - d)], w

    def storey(self, name, b, p, z0, z1, kind, up, bare=None, down=1.8, pins=True, corner=2.6, seed=0):
        """A storey's walls, one ring: rubble or boards; corner posts whose pins run on through the course above."""
        T = T1 if kind == "rubble" else T2
        inner = p.offset(-T, MIT, 4.0)
        F = list(FAC[b].values())
        cut, bed = self.cuts(b, z0 + 0.6 if z0 == Z0 else z0, z1)
        bare = bare or {}
        if kind == "rubble":
            m = X.rubble(slab(p - inner, z0, z1), F, z0, z1, seed=seed, bare=bare)
        else:
            m = X.lap_twill(p, inner, z0, z1, point=kind, step=2.0 if kind == 0 else 1.7)
            pads = union([ext(c, -1.0, 0.0).transform(F[i].A) for i, c in bare.items()]) if bare else M()
            m = m + (pads ^ slab(p, z0, z1))
        P, w = self.posts(p)
        sq = lambda r: cs_union([rect(x - r, y - r, x + r, y + r) for x, y in P])
        m = m + (bed ^ slab(p, z0, z1)) + slab(sq(w) - (p - inner), z0, z1)
        if kind != "rubble" and corner:                         # rebates for the corner boards
            c = corner + 0.1
            x0, y0, x1, y1 = p.bounds()
            m = m + slab((p - p.offset(-T - 1.0, MIT, 4.0)) ^ cs_union([rect(x - 5, y - 5, x + 5, y + 5) for x in (x0, x1) for y in (y0, y1)]), z0, z1)
            reb = _rebate(p, c)
            m = m - slab(reb, z0 - 1, z1 + 1)
        m = m - cut
        if z0 > ZF:
            m = m - slab(sq(1.38), z0 - 1, z0 + down)
        if name == "EAST-1":
            m = m - self.axle(0.2)
        if pins and up:
            m = m + slab(sq(1.2), z1 - 0.05, z1 + up)
        self.add(name, "Granite" if kind == "rubble" else "Clapboard", _main(m), group="walls")
        if kind != "rubble" and corner:
            self.corners(name, p, z0, z1, corner, 35.96 if b == "T" else 999.0)

    def corners(self, name, p, z0, z1, c, behind=999.0):
        """White corner boards, an L each, printed lying on one leg."""
        x0, y0, x1, y1 = p.bounds()
        H = z1 - z0 - 0.1
        for i, (x, s, y, t) in enumerate(((x0, 1, y0, 1), (x1, -1, y0, 1), (x1, -1, y1, -1), (x0, 1, y1, -1))):
            o = 0.5
            q = rect(-o, -o, c, c) - rect(1.0, 1.0, 9, 9)
            m = ext(q, z0 + 0.05, z1 - 0.05)
            gr = rect(-o - 1, c * 0.42 - 0.35, -o + 0.4, c * 0.42 + 0.35) + rect(c * 0.42 - 0.35, -o - 1, c * 0.42 + 0.35, -o + 0.4)      # a sunk line up each face
            m = m - ext(gr, z0 + 2.6, z1 - 2.6)
            B = np.array([[s, 0, 0, x], [0, t, 0, y], [0, 0, 1.0, 0]], float)
            m = m.transform(B) ^ box([-9, -9, 0], [300, behind, 400])
            # on the bed: the leg that lies along y (its outer face down)
            n = np.array([-s, 0, 0.0])
            R = np.array([[0, 0, 1.0, 0], [0, 0, 0, 0], [-n[0], -n[1], 0, 0]])
            R[1, :3] = np.cross(R[2, :3], R[0, :3])
            self.add(f"{name}-BOARD-{i + 1}", "Trim", m, P=R, group="walls")

    # -------------------------------------------------------------- string courses and cornices
    def course(self, name, p, z, h, top, F, orn, out=1.5, void=None, T=T1, hole=True, c1="Green", full=False, less=None):
        """A string course printed upside down: a rounded shelf over a band of ornament, two colours, one change."""
        inn = T + 1.0
        a = lambda o, q0, q1: _ring(p, 90 if full and q0 >= z + h - top - 1e-6 else inn, o, q0, q1, void)
        zt = z + h - top
        m = a(0.5, z, zt + 0.01) + a(out - 0.5, zt, zt + 0.4) + a(out, zt + 0.39, z + h - 0.39) + a(out - 0.4, z + h - 0.4, z + h)
        for f, us in F:
            u0, u1 = us if us else (0.0, f.L)
            cs = orn(u1 - u0, zt - z).translate((u0, 0)) ^ rect(u0 + 0.05, 0, u1 - 0.05, zt - z)
            for c, w in (cs if isinstance(cs, list) else [(cs, 1.2)]):
                m = m + ext(c, 0.4, w).transform(_at(f.A, 0, z))
        P, _ = self.posts(p)
        pads = cs_union([rect(x - 2.6, y - 2.6, x + 2.6, y + 2.6) for x, y in P]) ^ p.offset(-0.6, MIT, 4.0)
        m = m + slab(pads, z, z + h)
        if hole:
            m = m - slab(cs_union([rect(x - 1.38, y - 1.38, x + 1.38, y + 1.38) for x, y in P]), z - 1, z + h + 1)
        if less is not None:
            m = m - less
        self.upside(name, _main(m), zt, "Trim", c1, "roof" if name == "TOWER-CORNICE-3" else "cornice")   # it goes on over the belfry

    def eave(self, name, p, F, rows, prof, void, sign=None):
        """Under the main roofs: a core with bracket after bracket under a broad shelf (white), and the coverlet strip between."""
        z, zt, zb = ZA, ZR, ZA + 7.6
        m = _ring(p, T2 + 0.2, 0.0, z, zt, void) + _ring(p, T2 + 2.4, 0.0, zt - 2.0, zt, void)
        m = m + _ring(p, T2 + 0.2, 2.6, zb, zb + 0.8, void) + _ring(p, T2 + 0.2, 3.4, zb + 0.79, zt - 1.6, void) + _ring(p, T2 + 0.2, 4.2, zt - 1.61, zt - 1.2, void) + _ring(p, T2 + 2.4, EO, zt - 1.21, zt, void)
        P, _ = self.posts(p)
        m = m + slab(cs_union([rect(x - 2.6, y - 2.6, x + 2.6, y + 2.6) for x, y in P]) ^ p.offset(-0.6, MIT, 4.0), z, z + 4.0)
        m = m - slab(cs_union([rect(x - 1.38, y - 1.38, x + 1.38, y + 1.38) for x, y in P]), z - 1, z + 3.0)
        for i, (f, us) in enumerate(F):
            u0, u1 = us if us else (0.0, f.L)
            L = u1 - u0
            n, q = X._fit(L, 11.05)
            at = [u0 + q * (k + 0.5) for k in range(n)]
            if sign and i == 0:
                at = [u0 + 2.0, u1 - 2.0]
            for u in at:
                A = np.array([[f.n[0], 0, -f.u[0], f.p0[0] + f.u[0] * u], [f.n[1], 0, -f.u[1], f.p0[1] + f.u[1] * u], [0, 1.0, 0, 0]])
                m = m + ext(prof, -0.95, 0.95).transform(A)
            g = rect(u0 + 0.1, z + 0.1, u1 - 0.1, zb - 0.1)
            keep = g - cs_union([rect(u - 1.1, z + 3.8, u + 1.1, 200) for u in at])
            c = 0.8
            pat, off = X.draft(rows, L, c, 0.6)
            pat = pat.translate((u0, z + 0.6)) - cs_union([rect(u - 1.75, z + 3.2, u + 1.75, 200) for u in at])
            bd = rect(u0, z, u1, z + 0.75)
            if sign and i == 0:                                 # the name in place of the pattern
                tx, tw = X.text(sign, 5.0, 0.86, 0.6, 0.96)
                assert tw < L - 7.4, tw
                pat, bd = tx.translate((u0 + L / 2 - tw / 2, z + 1.25)), CS()
            rel = X.open_((pat + bd) ^ keep, 0.3)
            s = ext(keep, 0.02, 1.4) + ext(rel, 1.39, 2.0)
            self.flat(f"{name}-STRIP-{i + 1}", _at(f.A, 0, 0), s)
        self.add(name, "Trim", _main(m), P=print_flip(), group="cornice")

    # -------------------------------------------------------------- the two mills on the banks
    def mills(self):
        ab = lambda f, z0, z1: ext(rect(-1, 0, 1, 1), 0, 1)
        # where the mill over the water meets them, and the tower: smooth
        w1, e1 = {1: rect(55.9, Z0, 114.1, S1)}, {3: rect(5.9, Z0, 64.1, S1), 0: rect(22.9, Z0, 51.1, S1)}
        w2, e2 = {1: rect(55.9, Z2, 114.1, ZA)}, {3: rect(5.9, Z2, 64.1, ZA), 0: rect(22.9, Z2, 51.1, ZA)}
        self.storey("WEST-1", "W", PW, Z0, S1, "rubble", RJ + 1.6, w1, seed=3)
        self.storey("EAST-1", "E", PE, Z0, S1, "rubble", RJ + 1.6, e1, seed=5)
        self.storey("WEST-2", "W", PW, Z2, ZA, 0, 2.8, w2)
        self.storey("EAST-2", "E", PE, Z2, ZA, 6, 2.8, e2)
        self.say("walls")
        r = (0.0, 52.6)
        FFW = [(FW["front"], None), (FW["right"], r), (FW["rear"], None), (FW["left"], None)]
        FFE = [(FE["front"], (0.0, 20.2)), (FE["front"], (53.8, 74.0)), (FE["right"], None), (FE["rear"], None), (FE["left"], (67.4, 120.0))]

        def bob(L, h):                                          # bobbins lying in a row
            b, g = X.bobbin(3.9, 1.95, (0, -1.95), 2)
            return _rep((b - g).rotate(90).translate((0, h / 2)), L, 4.7)

        def shu(L, h):                                          # shuttles nose to tail
            b, e, q = X.shuttle(8.2, 2.1, (0, h / 2))
            return _rep(b - e + q, L, 8.7)
        self.course("WEST-COURSE", PW, S1, RJ, 1.6, FFW, bob, void=ABUT)
        self.course("EAST-COURSE", PE, S1, RJ, 1.6, FFE, shu, void=ABUT + TV)
        self.say("courses")
        z = ZA
        x = lambda a: a
        # brackets, seen from the side: (out from the wall, height)
        curl = poly([(-0.5, z + 9.5), (3.6, z + 9.5), (3.9, z + 8.4), (3.5, z + 7.4), (2.4, z + 6.8), (1.9, z + 5.4), (1.7, z + 4.2), (-0.5, z + 4.0)]) + circle((2.7, z + 7.6), 1.25, 24) + circle((1.0, z + 4.9), 0.95, 20)
        step = poly([(-0.5, z + 9.5), (3.9, z + 9.5), (3.9, z + 8.0), (3.0, z + 7.0), (3.0, z + 6.4), (2.0, z + 5.4), (2.0, z + 4.8), (1.0, z + 4.0), (-0.5, z + 4.0)])
        self.eave("WEST-CORNICE", PW, FFW, X.PINES, curl, ABUT, sign="ELLERY MILLS")
        self.eave("EAST-CORNICE", PE, FFE, X.ROSES, step, ABUT + TV)
        self.say("cornices")
        for k, p, F in (("W", PW, FW), ("E", PE, FE)):
            self.roof(k, p, F)
        self.say("roofs")

    def roof(self, k, p, F):
        nm = "WEST" if k == "W" else "EAST"
        L, W = 120.0, 74.0
        z1 = ZR + PR_ * (EO + W / 2 - MH)
        zp = MZ + MP * MH
        prof = lambda b, h: poly([(0, ZR), (W, ZR), (W, ZR + PR_ * EO), (W / 2 + MH, z1), (W / 2 + b, z1), (W / 2 + b, h), (W / 2, zp), (W / 2 - b, h), (W / 2 - b, z1), (W / 2 - MH, z1), (0, ZR + PR_ * EO)])
        P = prof(MH, MZ)
        tower = box([180.35, 0, 0], [209.65, 36.05, 300]) if k == "E" else M()
        for fn in ("front", "rear"):                            # the gables: boards, rake boards, a light or a loading door
            f = F[fn]
            body = P - P.offset(-0.02, MIT, 4.0) + P
            sp, (u, v), nmw = (X.door_load(11.0, 17.0), (37.0, 97.6), "load-3") if (k, fn) == ("W", "front") else (X.win_yarn(), (37.0, 106.5), f"yarn-{nm.lower()}-{fn}")
            blind = (k, fn) == ("E", "front")                    # behind the tower
            cut, seat = (sp["cut"].translate((u, v)), sp["seat"].translate((u, v))) if not blind else (CS(), CS())
            if blind:
                body = body - rect(u - 9, ZR + 5, u + 9, MZ - 3)
            m = ext(body - cut, -2.0, -0.4)
            n = int((zp - ZR) / 1.6) + 2
            for j in range(n):                                  # boards, bevelled, their joints on the slant
                a = ZR + 1.6 * j
                jj = min(j % 12, 12 - j % 12) * 1.7 if k == "E" else 2.0 * j
                q = cs_union([rect(x_ - 0.2, a, x_ + 0.2, a + 1.6) for x_ in np.arange((jj + 6) % 12, W, 12.0)])
                m = m + ext((rect(-1, a, W + 1, a + 1.25) ^ (body - cut)) - q, -0.41, -0.2) + ext((rect(-1, a, W + 1, a + 0.65) ^ (body - cut)) - q, -0.21, 0.0)
            m = m + ext((seat - cut) ^ body, -1.0, 0.0)
            bw = 3.4
            top = (P - P.translate((0, -bw))) + ((P - P.offset(-2.4, MIT, 4.0)) ^ rect(0, z1 - 3, W, 300))
            top = top ^ P
            rel = [(top, 0.6)]
            s_ = math.atan(PR_)
            rak = []
            for sg in (-1, 1):                                  # up the rakes: shuttles, or a twisted skein
                a, b = np.array([W / 2 + sg * (W / 2 - 1.0), ZR + PR_ * (EO + 1.0) - bw / 2 - 0.1]), np.array([W / 2 + sg * (MH + 0.4), z1 - PR_ * 0.4 - bw / 2 - 0.1])
                d = b - a
                D = np.linalg.norm(d)
                an = math.degrees(math.atan2(d[1], d[0]))
                if k == "W":
                    q0 = X.shuttle(6.6, 2.0, (0, 0))
                    n, q = X._fit(D, 7.2)
                    rak += [X._rot(q0[0] - q0[1] + q0[2], an).translate(tuple(a + d * (j + 0.5) / n)) for j in range(n)]
                else:
                    rak.append(X.hank([tuple(a), tuple(a + d * 0.33), tuple(a + d * 0.67), tuple(b)], 0.85, 1.5)[1])
            rel.append((cs_union(rak) ^ P, 1.0))
            if not blind:
                if fn == "front":
                    lo, hu = X.boll(2.0, (37.0, MZ + 1.1))
                    rel += [(hu ^ P, 1.0), (lo ^ P, 1.4)]
                else:
                    h_ = X.mirror(X.horn((2.6, 0), 1.9, 1.2, 150, (0.8, 0.45))).translate((37.0, MZ - 1.6)) if k == "E" else cs_union([q.translate((37.0, MZ - 3.0)) for q in X.bobbin(4.6, 3.4)[:1]])
                    rel.append((h_ ^ P, 1.4))
            if k == "E" and fn == "front":
                rel = [(c - rect(22.3, 0, 51.7, 300), w) for c, w in rel]
            m = m + union([ext(X.open_(c - seat.offset(0.15, MIT, 4.0), 0.25), -0.5, w) for c, w in rel])
            if (k, fn) == ("W", "front"):
                m = m - ext(rect(37 - 1.65, 119.35, 37 + 1.65, 122.65), -5, 5)       # the hoist beam's hole
            self.flat(f"{nm}-GABLE-{fn}", _at(f.A, 0, 0, 0), _main(m), h=2.0, c0="Clapboard", group="roof")
            if not blind:
                A = _at(f.A, u, v)
                self.add(("DOOR-" if "load" in nmw else "WIN-") + nmw, "Windows_Green", sp["insert"].transform(A), A=A, group="roof", render=[(cc, q.transform(A)) for cc, q in (("Glass", sp["glass"]), ("Windows_Green", sp["insert"] - sp["glass"]))])
        # a frame half way along
        A = _at(F["front"].A, 0, 0, -61.0)
        P_ = prof(MH - 1.9, MZ + MP * 1.9)
        fr = P_ - P_.offset(-4.0, MIT, 4.0) + (rect(0, ZR, W, ZR + 4) ^ P_) + (rect(W / 2 - 2, ZR, W / 2 + 2, 300) ^ P_) + ((X.line([(6, ZR), (W / 2, z1)], 3.6) + X.line([(W - 6, ZR), (W / 2, z1)], 3.6)) ^ P_)
        self.add(f"{nm}-FRAME", "Clapboard", ext(fr, 0, 2.0).transform(A), A=A, group="roof")
        # the roof sheets, the monitor's lights, its roof and the ridge
        t = 1.4
        c_ = math.hypot(1, PR_)
        y0, y1 = 2.2, 2.2
        for sd in ("left", "right"):
            f = F[sd]
            SL = (EO + 0.7 + W / 2 - MH) * c_ - 0.05
            A = _slope(f, EO + 0.7, ZR - 0.7 * PR_, PR_)
            m = self.slate(-y0, L + y1, SL, t, k)
            m = m.transform(A) - tower
            m = m - box([0, 0, 0], [240, 200, ZR + 0.02])
            back = _main(m).transform(inv34(A))
            self.flat(f"{nm}-ROOF-{sd}", A, back, h=t + 0.4, c0="Roof", c1="Granite", group="roof")
            f2 = Facade(f.p0 - f.n * (W / 2 - MH), f.p1 - f.n * (W / 2 - MH))
            g = rect(2.05, z1 + 0.05, L - 2.05, MZ)
            n, q = X._fit(L - 4.0, 9.7)
            lt = [rect(2 + q * j + 1.1, z1 + 2.7, 2 + q * (j + 1) - 1.1, MZ - 1.1) for j in range(n)]
            br = cs_union([rect(2 + q * (j + 0.5) - 0.36, 0, 2 + q * (j + 0.5) + 0.36, 300) for j in range(n)] + [X.line([(2 + q * j + 1.1, z1 + 2.7), (2 + q * (j + 1) - 1.1, MZ - 1.1)][:: 1 if j % 2 else 1], 0.72) for j in range(n)] +
                             [X.line([(2 + q * j + 1.1, MZ - 1.1), (2 + q * (j + 1) - 1.1, z1 + 2.7)], 0.72) for j in range(n)])
            lt = cs_union(lt)
            bb = cs_union([X.bobbin(MZ - z1 - 3.9, 1.5, (2 + q * j, z1 + 2.7), 0)[0] for j in range(1, n)])
            gl = ext(g, -1.8, -1.4)
            bd = ext((g - lt) + (br ^ g), -1.41, 0.0) + ext(bb, -0.01, 0.4)
            self.add(f"{nm}-MONITOR-{sd}", "Windows_White", (gl + bd).transform(f2.A), A=f2.A, group="roof", render=[("Glass", gl.transform(f2.A)), ("Windows_White", bd.transform(f2.A))])
            ov = 2.0
            SL = (ov + MH) * math.hypot(1, MP)
            A = _slope(f2, ov, MZ - ov * MP, MP)
            fa, fb = (y0, y1)
            if k == "W":
                fa, fb = (y0, 9.0) if sd == "left" else (9.0, y1)
            m = self.slate(-fa, L + fb, SL - 0.06, t, k, small=True).transform(A) - tower
            self.flat(f"{nm}-MONITOR-ROOF-{sd}", A, _main(m).transform(inv34(A)), h=t + 0.4, c0="Roof", c1="Granite", group="roof")
        # the ridge: a rolled cap printed on its head
        xc = (p.bounds()[0] + p.bounds()[2]) / 2
        tv = (t + 0.4) * math.hypot(1, MP)
        zt = zp + tv
        ya, yb = (36 - 9.0 if k == "W" else 37.0), 156 + 2.2
        n = int(round((yb - ya) / 6.0))
        q = (yb - ya) / n
        cap = CS.hull_points([(-3.0, zt - 1.5 + 0.06), (3.0, zt - 1.5 + 0.06), (3.0, zt - 0.7), (1.8, zt + 1.1), (-1.8, zt + 1.1), (-3.0, zt - 0.7)]) - poly([(-9, zt - 9 * MP + 0.05), (0, zt + 0.05), (9, zt - 9 * MP + 0.05), (9, zt - 20), (-9, zt - 20)])
        A = np.array([[1.0, 0, 0, xc], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])
        m = ext(cap, -yb, -ya).transform(A)
        m = m + union([box([xc - 1.7, ya + q * (j + 0.5) - 0.9, zt - 0.2], [xc + 1.7, ya + q * (j + 0.5) + 0.9, zt + 1.1]) for j in range(n)])
        self.add(f"{nm}-RIDGE", "Copper", _main(m), P=print_flip(), group="roof")

    def slate(self, u0, u1, S, t, k, small=False):
        """A roof sheet: slates in courses, and a pattern of paler ones proud of them."""
        c, e = 2.55, 5.1
        n = int(math.ceil(S / c))
        joints, pale = [], []
        for j in range(n):
            v = c * j
            joints.append(rect(u0 - 1, v - 0.17, u1 + 1, v + 0.17))
            sh = e / 2 * (j % 2)
            i0, i1 = int(u0 / e) - 2, int(u1 / e) + 2
            for i in range(i0, i1):
                a = i * e + sh
                joints.append(rect(a - 0.17, v, a + 0.17, v + c))
                x = 2 * i + j % 2 + 1                           # half slates; a row's parity follows its number
                if k == "W":                                    # open diamonds joined in a chain, a small one in each
                    if small:
                        on = abs(x % 8 - 3) + abs(j - 2) in (0, 2)
                    else:
                        q = abs(x % 12 - 6) + abs(j - 7)
                        on = q in (0, 2, 6)
                else:                                           # twill turned back in points
                    jj = j if j < 7 else 14 - j
                    on = (x + jj) % 10 == 1
                if on:
                    pale.append(rect(a + 0.17, v + 0.17, a + e - 0.17, v + c - 0.17))
        g = rect(u0, 0, u1, S)
        return ext(g, 0, t) + ext(g - (cs_union(joints) ^ g), t - 0.01, t + 0.4) + ext(cs_union(pale) ^ rect(u0, 0, u1, S - 3.6), t + 0.39, t + 0.8)

    # -------------------------------------------------------------- the mill over the water
    def river_mill(self):
        p, F = PM, FM
        z0, z1, z2, z3, z4 = ZM
        inner = p.offset(-T1, MIT, 4.0)
        arch = lambda dr=0.0, dz=0.0: cs_union([circle((x, zs), r + dr, 64) + rect(x - r - dr, 0, x + r + dr, zs) for x, r, zs in ARCH])
        m = slab(p - inner, z0, z1)
        keys = []
        for x, r, zs in ARCH:                                   # rings of arch stones
            n = 11 if r > 9 else 9
            rg = (circle((x, zs), r + 3.4, 64) - circle((x, zs), r, 64)) ^ rect(0, zs, 300, 99)
            j = cs_union([X._rot(rect(x - 0.2, zs, x + 0.2, zs + 40), 180 * k / n - 90, (x, zs)) for k in range(1, n)]) + ((circle((x, zs), r + 3.55, 64) - circle((x, zs), r + 3.2, 64)) ^ rect(0, zs, 300, 99))
            keys.append((rg, j))
        RG, JG = cs_union([a for a, _ in keys]), cs_union([b for _, b in keys])
        sign = rect(82.7, 31.0, 157.3, 38.6)
        fx = lambda cs, f: cs.translate((-F["front"].p0[0], 0)) if f == "front" else cs.mirror((1.0, 0.0)).translate((F["rear"].p0[0], 0))
        bare = {0: fx(RG + sign.offset(0.3, MIT, 4.0), "front"), 2: fx(RG, "rear"), 1: rect(-1, 0, 99, 99), 3: rect(-1, 0, 99, 99)}
        m = X.rubble(m, [F[s] for s in SIDES], z0, z1, seed=9, bare=bare, corner=False)
        for f in ("front", "rear"):
            m = m - ext(fx(JG, f), -0.35, 1).transform(F[f].A) - ext(fx(arch(), f), -9, 9).transform(F[f].A)
            key = cs_union([poly([(x - 1.2, zs + r + 0.1), (x + 1.2, zs + r + 0.1), (x + 1.7, zs + r + 3.2), (x - 1.7, zs + r + 3.2)]) for x, r, zs in ARCH])
            m = m + ext(fx(key, f) - fx(sign, f), -0.5, 0.0 if f == "front" else 0.7).transform(F[f].A)
        m = m - ext(fx(sign.offset(0.12, MIT, 4.0), "front"), -1.0, 3).transform(F["front"].A) + ext(fx(sign, "front"), -2.6, -1.01).transform(F["front"].A)
        for x0, x1 in ((108.0, 114.0), (136.0, 141.0)):          # cutwaters on the piers
            for f, s in ((92.0, -1), (150.0, 1)):
                c = poly([(x0 + 0.3, f - s), (x1 - 0.3, f - s), (x1 - 0.3, f + s * 0.6), ((x0 + x1) / 2, f + s * 3.4), (x0 + 0.3, f + s * 0.6)][:: 1 if s > 0 else -1])
                m = m + slab(c, z0, 20.4) + M.hull(slab(c, 20.39, 20.6) + box([(x0 + x1) / 2 - 1.2, min(f - s * 0.5, f), 23.4], [(x0 + x1) / 2 + 1.2, max(f - s * 0.5, f), 23.6]))
        for x in (84.1, 155.9):
            m = m + slab(cs_union([rect(x - 2.0, y - 2.3, x + 2.0, y + 2.3) for y in (96.2, 145.8)]) ^ p, z0, z1)
        P = [(88.0, 97.0), (152.0, 97.0), (88.0, 145.0), (152.0, 145.0)]
        self.pin = P
        self.add("RIVER-1", "Granite", _main(m), group="foundation")
        t0, w0 = X.text("COTTON", 5.2, 0.86, wide=0.96)
        t1, w1 = X.text("WOOL", 5.2, 0.86, wide=0.96)
        q0 = X.shuttle(9.6, 2.9, (w0 + 6.6, 2.6))
        tx, tw = t0 + (q0[0] - q0[1] + q0[2]) + t1.translate((w0 + 13.2, 0)), w0 + 13.2 + w1
        g = rect(82.7 + 0.1, 31.1, 157.2, 38.5)
        assert tw < 70, tw
        bd = g.offset(-0.25, MIT, 4.0) - g.offset(-0.95, MIT, 4.0)
        dots = CS()
        s = ext(g, 0.0, 1.4) + ext(tx.translate((120 - tw / 2, 32.1)) + bd + dots, 1.39, 2.0)
        self.flat("SIGN", np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 93.0], [0, 1.0, 0, 0]]), s, group="walls")
        FF = [(F["front"], None), (F["rear"], None)]
        void = CS.square((400, 400), True).translate((120, 100)) - rect(82.1, 0, 157.9, 200)

        def hed(L, h):
            o = X._oval(1.0, h / 2 + 0.2, (0, h / 2)) - X._oval(0.42, 0.3, (0, h / 2))
            return _rep(o, L, 2.35)
        self.course("RIVER-COURSE", p, z1, z2 - z1, 1.6, FF, hed, out=2.6, void=void, hole=False)
        bare2 = {1: rect(-1, 0, 99, 99), 3: rect(-1, 0, 99, 99)}
        F_ = FAC["M"]
        self.storey("RIVER-2", "M", p, z2, z3, 0, 0, bare2, corner=0, pins=False)

        def stp(L, h):
            return X.draft(X.STEPS, L, 0.8, 0.2)[0].translate((0, 0.1))
        self.course("RIVER-CORNICE", p, z3, z4 - z3, 1.6, FF, stp, out=3.0, void=void, hole=False, T=T2)
        # the roof
        W, L = 58.0, 75.8
        pr = 0.58
        zp = z4 + pr * (3.0 + W / 2)
        P_ = poly([(0, z4), (W, z4), (W, z4 + pr * 3), (W / 2, zp), (0, z4 + pr * 3)])
        fr = P_ - P_.offset(-3.6, MIT, 4.0) + (rect(W / 2 - 1.8, z4, W / 2 + 1.8, 200) ^ P_)
        for i, xx in enumerate((104.0, 137.0)):
            A = np.array([[0, 0, 1.0, xx], [1.0, 0, 0, 92.0], [0, 1.0, 0, 0]])
            self.add(f"RIVER-FRAME-{i + 1}", "Clapboard", ext(fr, 0, 2.0).transform(A), A=A, group="roof")
        t = 1.4
        for sd in ("front", "rear"):
            f = F[sd]
            A = _slope(f, 3.2, z4 - 0.2 * pr, pr)
            m = self.slate(0.05, L - 0.05, (3.2 + W / 2) * math.hypot(1, pr) - 0.06, t, "E").transform(A) - box([0, 0, 0], [240, 200, z4 + 0.02]) - box([81, 153.3, 0], [82.7, 160, 99]) - box([157.3, 153.3, 0], [159, 160, 99])
            self.flat(f"RIVER-ROOF-{sd}", A, _main(m).transform(inv34(A)), h=t + 0.4, c0="Roof", c1="Granite", group="roof")
        zt = zp + (t + 0.4) * math.hypot(1, pr)
        cap = CS.hull_points([(-2.6, zt - 1.45), (2.6, zt - 1.45), (2.6, zt - 0.7), (1.6, zt + 0.9), (-1.6, zt + 0.9), (-2.6, zt - 0.7)]) - poly([(-9, zt - 9 * pr + 0.05), (0, zt + 0.05), (9, zt - 9 * pr + 0.05), (9, zt - 20), (-9, zt - 20)])
        A = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 121.0], [0, 1.0, 0, 0]])
        m = ext(cap, 82.2, 157.8).transform(A) + union([box([xx - 0.9, 121 - 1.5, zt - 0.2], [xx + 0.9, 121 + 1.5, zt + 0.9]) for xx in np.linspace(86, 154, 12)])
        self.add("RIVER-RIDGE", "Copper", _main(m), P=print_flip(), group="roof")
        self.say("river mill")

    # -------------------------------------------------------------- the stair tower
    def tower(self):
        p, F = PT, FT
        z = TZ
        FF = [(F["front"], None), (F["right"], (0.0, 23.9)), (F["left"], (0.1, 24.0))]
        all4 = [(F[s], None) for s in SIDES]
        back = CS.square((400, 400), True).translate((195, 235.98))      # nothing proud of the back below the roofs
        self.storey("TOWER-1", "T", p, z[0], z[1], "rubble", 5.6, {2: rect(-1, 0, 99, 99)}, seed=21)

        def bas(L, h):
            return _rep(rect(-1.25, 0.15, -0.15, h) + rect(0.35, 0.0, 1.35, 0.95) + rect(0.35, 1.35, 1.35, h), L, 3.1)

        def curls(L, h):
            return _rep(X.horn((0, h / 2), 1.55, 1.2, 200, (0.6, 0.42)), L, 4.0)

        def spin(L, h):
            return _rep(CS.hull_points([(-0.55, h), (0.55, h), (1.15, h * 0.62), (0.35, 0.1), (-0.35, 0.1), (-1.15, h * 0.62)]), L, 3.0)

        def fringe(L, h):
            return _rep(rect(-0.62, 0.9, 0.62, h) + circle((0, 0.8), 0.78, 16), L, 2.2)
        self.course("TOWER-COURSE", p, z[1], 4.0, 1.6, FF, bas, void=back)
        self.storey("TOWER-2", "T", p, z[2], z[3], 6, 6.6, {2: rect(-1, 0, 99, 99)})
        self.course("TOWER-CORNICE-1", p, z[3], 5.0, 1.6, FF, curls, void=back, T=T2)
        # the clock's storey
        dl, dr = X.dial(7.9)
        m0 = [(F[s], F[s].L / 2) for s in ("front", "left", "right")]
        zc = (z[4] + z[5]) / 2
        self.dials = m0
        self._clock(p, z[4], z[5], m0, zc, dl)
        A3 = [_at(f.A, u, zc, -0.8) for f, u in m0]
        for i, A in enumerate(A3):
            self.flat(f"CLOCK-{i + 1}", A, ext(dl, 0.0, 1.6) + ext(dr, 1.59, 2.2), h=1.6, c0="Trim", c1="Green", group="walls")
        feet = union([box([195 + q * 7.3 - 1.25, 24 - 3.55, z[6] - 0.8], [195 + q * 7.3 + 1.25, 24 + 3.55, z[6] + 1]) for q in (-1, 1)])
        self.course("TOWER-CORNICE-2", p, z[5], 5.0, 1.6, FF, spin, out=2.4, T=T2, full=True, void=back, less=feet)
        # the belfry: arches on all sides over a woven parapet
        T = 2.4
        m = slab(p - p.offset(-T, MIT, 4.0), z[6], z[7]) + slab((p - p.offset(-5.2, MIT, 4.0)) ^ cs_union([rect(x - 5.2, y - 5.2, x + 5.2, y + 5.2) for x in (181, 209) for y in (12, 36)]) - p.offset(-T, MIT, 4.0) + CS(), z[6], z[7])
        cuts, rel = [], []
        for s in SIDES:
            f = F[s]
            w = 17.0 if f.L > 26 else 13.0
            crown = z[7] - 3.6
            op = X.head(w, crown - 135.6, kind="arch", n=41).translate((f.L / 2, 135.6))
            cuts.append(ext(op, -5.0, 3.0).transform(f.A))
            bnd = (op.offset(1.3, RND, 2.0, 48) - op) ^ rect(0, 137, 99, 200)
            pan = rect(f.L / 2 - w / 2, z[6] + 1.2, f.L / 2 + w / 2, 134.4)
            A_, B_ = X._weave(w, 6, 2.6, 1.3)
            la = (A_ + B_).translate((f.L / 2, z[6] + 3.8)) ^ pan
            sl = rect(f.L / 2 - w / 2 - 0.8, 134.4, f.L / 2 + w / 2 + 0.8, 135.6)
            sp = _rep(X.boll(1.35)[0], 6.0, 6.0)
            rel += [ext((la + (pan - pan.offset(-0.7, MIT, 4.0)) + bnd), -0.3, 0.5).transform(f.A), ext(sl, -0.3, 0.9).transform(f.A)]
            rel += [ext(X.boll(1.3, (u, crown - 0.6))[0], -0.3, 0.6).transform(f.A) for u in (2.6, f.L - 2.6)]
        m = m - union(cuts) + union(rel)
        self.add("BELFRY", "Trim", _main(m), group="roof")
        b = X.bell(19.2, 5.2, 14.6).translate([195, 24, z[6] - 0.8])
        self.add("BELL", "Copper", b, P=print_flip(), group="roof", foot=True)
        self.course("TOWER-CORNICE-3", p, z[7], 4.0, 1.6, all4, fringe, out=2.8, T=2.2, hole=False, full=True)
        # the roof: a hollow-sided pyramid of copper sheets, a cop of yarn on it, the ram on a shuttle
        prof = [(0, 1.0), (1.0, 1.0), (2.0, 0.86), (4.0, 0.68), (7.0, 0.50), (11.0, 0.35), (16.0, 0.25), (21.0, 0.20), (23.0, 0.20)]
        hx, hy = 16.6, 14.6
        zb = z[8]
        sq = lambda k: (max(hx * k, 3.6), max(hy * k, 3.6))
        m = []
        for (a, ka), (b_, kb) in zip(prof[:-1], prof[1:]):
            (ax, ay), (bx, by) = sq(ka), sq(kb)
            m.append(M.hull(box([195 - ax, 24 - ay, zb + a], [195 + ax, 24 + ay, zb + a + 0.01]) + box([195 - bx, 24 - by, zb + b_ - 0.01], [195 + bx, 24 + by, zb + b_])))
            for s in range(4):                                  # standing seams, running in as the roof does
                for q in (-0.5, 0.0, 0.5):
                    o = 0.55
                    c = lambda hx_, hy_, zz: [((195 + q * 2 * hx_ * 0.98 * 0.5 * 2 / 2 + e, 24 + sg * (hy_ + o)) if s < 2 else (195 + sg * (hx_ + o), 24 + q * hy_ + e)) + (zz,) for e in (-0.45, 0.45) for sg in ((-1 if s % 2 else 1),)] + \
                        [((195 + q * hx_ + e, 24 + (-1 if s % 2 else 1) * (hy_ - 1.0)) if s < 2 else (195 + (-1 if s % 2 else 1) * (hx_ - 1.0), 24 + q * hy_ + e)) + (zz,) for e in (-0.45, 0.45)]
                    if a >= 1.0 and b_ <= 16.0:
                        m.append(M.hull_points(c(ax, ay, zb + a) + c(bx, by, zb + b_)))
        m = union(m) + M.cylinder(2.01, 4.2, 6.2, 40).translate([195, 24, zb + 20.6]) + slab(circle((195, 24), 6.2, 40), zb + 22.6, zb + 24.0) + X.cop(9.6, 5.6, 3.3, 7).translate([195, 24, zb + 23.99])
        zt = zb + 33.6
        m = m - box([195 - 1.65, 24 - 1.15, zt - 7.6], [195 + 1.65, 24 + 1.15, zt + 1])
        self.add("TOWER-ROOF", "Copper", _main(m), group="roof")
        o, r = X.ram_vane()
        A = np.array([[1.0, 0, 0, 195.0], [0, 0, -1.0, 25.0], [0, 1.0, 0, zt + 2.6]])
        self.add("VANE", "Copper", (ext(o, 0, 2.0) + ext(r, 1.99, 2.6)).transform(A), A=A, group="roof")
        self.say("tower")

    def _clock(self, p, z0, z1, faces, zc, dl):
        """The clock's storey: matched boards on the slant, a bed for each dial."""
        inner = p.offset(-T2, MIT, 4.0)
        m = slab(p - inner, z0, z1)
        gr = []
        for s in SIDES:
            f = FT[s]
            c = cs_union([X._rot(rect(-60, k * 2.6 - 0.2, 60, k * 2.6 + 0.2), 45 if q > 0 else -45).translate((f.L / 2, zc)) ^ (rect(f.L / 2, 0, 99, 300) if q > 0 else rect(-1, 0, f.L / 2, 300)) for k in range(-14, 15) for q in (-1, 1)])
            gr.append(ext(c ^ rect(2.7, z0, f.L - 2.7, z1), -0.35, 1).transform(f.A))
        m = m - union(gr)
        P, w = self.posts(p)
        sq = lambda r: cs_union([rect(x - r, y - r, x + r, y + r) for x, y in P])
        m = m + slab(sq(w) - (p - inner), z0, z1)
        c = 2.7
        x0, y0, x1, y1 = p.bounds()
        m = m + slab((p - p.offset(-T2 - 1.0, MIT, 4.0)) ^ cs_union([rect(x - 5, y - 5, x + 5, y + 5) for x in (x0, x1) for y in (y0, y1)]), z0, z1)
        reb = _rebate(p, c)
        for f, u in faces:
            A = _at(f.A, u, zc)
            m = m + (ext(dl.offset(1.0, RND, 2.0, 40), -2.4, -0.81).transform(A) ^ slab(p, z0, z1)) - ext(dl.offset(0.14, MIT, 4.0), -0.8, 3).transform(A)
        m = m - slab(reb, z0 - 1, z1 + 1) - slab(sq(1.38), z0 - 1, z0 + 1.8) + slab(sq(1.2), z1 - 0.05, z1 + 2.6)
        self.add("TOWER-3", "Clapboard", _main(m), group="walls")
        self.corners("TOWER-3", p, z0, z1, 2.6, 35.96)

    # -------------------------------------------------------------- the ground, the river and its works
    def item(self, name, colour, m, x, y, turn=0.0, foot=False, sink=0.6, z=ZF, where=None, **kw):
        """Something that stands on the ground, in a socket of its own shape."""
        cs = (m ^ box([-200, -200, -1], [200, 200, sink + (0.02 if where is None else 0.72)])).project()
        T = lambda q: q.rotate([0, 0, turn]).translate([x, y, z - sink])
        (self.pock if where is None else where).append(T(slab(cs.offset(0.15, MIT, 4.0), 0, 6.0)))
        q = m.translate([0, 0, 0])
        return self.add(name, colour, T(q), foot=foot, group=kw.pop("group", "street"), **kw)

    def site(self):
        th = 2.2
        for k, (x0, x1), nm in (("W", (0.0, X0), "WEST"), ("E", (X1, SX), "EAST")):
            w = k == "W"
            lot = rect(x0, 0, x1, SY)
            nx = (X0 - 20.0, X0) if w else (X1, X1 + 20.0)
            notch = rect(nx[0] - 0.1, 2.9, nx[1] + 0.1, 18.1)
            p = PW if w else PE
            b = p.bounds()
            # the bank: rubble walls on all four sides, ribs under the mill's own
            m = slab(lot - lot.offset(-th, MIT, 4.0), 0, 16.0)
            rib = cs_union([(p - p.offset(-1.6, MIT, 4.0)), rect(x0 + 1, 95.2, x1 - 1, 96.8)]) - rect(X0 - 1.0, 0, X1 + 1.0, SY) - notch.offset(1.0, MIT, 4.0)
            if not w:
                rib = rib + (PT - PT.offset(-1.6, MIT, 4.0))
            F = [Facade((x0, 0), (x1, 0)), Facade((x1, 0), (x1, SY)), Facade((x1, SY), (x0, SY)), Facade((x0, SY), (x0, 0))]
            m = X.rubble(m, F, 0.0, 16.0, seed=31 if w else 37, px=6.6, py=4.0)
            m = m + slab(rib ^ lot.offset(-1.0, MIT, 4.0), 0, 16.0) + slab(lot.offset(-1.0, MIT, 4.0) - lot.offset(-7.0, MIT, 4.0), 0, 0.8) - slab(notch, -1, 20)
            tabs = cs_union([rect(X0 - 5.2, y - 5.2, X0 + 1, y + 5.2) if w else rect(X1 - 1, y - 5.2, X1 + 5.2, y + 5.2) for y in (30.0, 66.0)])
            m = m - slab(tabs, -1, 1.4)
            self.add(f"{nm}-BANK", "Granite", _main(m), group="foundation")
            # the yard on it
            g = lot - notch
            seat = p.offset(0.12, MIT, 4.0) - p.offset(-T1 - 0.3, MIT, 4.0)
            P, r = self.posts(p)
            seat = seat + cs_union([rect(x - r - 0.2, y - r - 0.2, x + r + 0.2, y + r + 0.2) for x, y in P])
            room = p.offset(-T1 - 4.4, MIT, 4.0) - rect(0, 93, SX, 99)
            over = p
            if not w:
                seat = seat + (PT.offset(0.12, MIT, 4.0) - PT.offset(-T1 - 0.3, MIT, 4.0))
                P, r = self.posts(PT)
                seat = seat + cs_union([rect(x - r - 0.2, y - r - 0.2, x + r + 0.2, y + r + 0.2) for x, y in P])
                room = room + PT.offset(-T1 - 5.0, MIT, 4.0)
                over = over + PT
            m = slab(g, 16.0, ZF)
            kerb = g - g.offset(-2.2, MIT, 4.0)
            walk = g - kerb - over.offset(0.4, MIT, 4.0)
            j, lo = X.stones(walk, 4.3, 3.3, seed=41 if w else 43, g=0.18, r=0.45, low=0.0)
            kj = cs_union([rect(x0, v - 0.18, x0 + 2.2, v + 0.18) + rect(x1 - 2.2, v - 0.18, x1, v + 0.18) for v in np.arange(9.0, SY, 11.0)] + [rect(v - 0.18, 0, v + 0.18, 2.2) + rect(v - 0.18, SY - 2.2, v + 0.18, SY) for v in np.arange(x0 + 9.5, x1 - 2, 11.0)])
            kj = kj + ((kerb ^ g.offset(-1.95, MIT, 4.0)))
            m = m - slab((j ^ walk) + (kj ^ kerb) - over, ZF - 0.4, ZF + 1) - slab(seat, Z0, 60) - slab(room, 0, 60)
            here = [q for q in self.pock if (q.bounding_box()[0] < X0) == w]
            if here:
                m = m - union(here)
            self.add(f"{nm}-YARD", "Yard", _main(m - self.axle(0.25)), group="foundation")
            # steps down to the footbridge
            n = 4
            s = 1 if w else -1
            xa = nx[0] if w else nx[1]
            q = box([min(xa, xa + s * 20), 3.0, 0], [max(xa, xa + s * 20), 18.0, ZF])
            for i in range(1, n + 1):
                a = xa + s * (0.6 + 3.2 * i)
                q = q - box([min(a, a + s * 30), 5.0, ZF - 1.9 * i], [max(a, a + s * 30), 16.0, 40])
            cp = box([min(xa, xa + s * 20), 2.95, ZF], [max(xa, xa + s * 20), 5.0, ZF + 0.8]) + box([min(xa, xa + s * 20), 16.0, ZF], [max(xa, xa + s * 20), 18.05, ZF + 0.8])
            q = q + cp - union([box([xa + s * v - 0.18, 0, ZF + 0.4], [xa + s * v + 0.18, 20, ZF + 2]) for v in (6.7, 13.4)])
            f = Facade((X0, 3.0), (X0, 18.0)) if w else Facade((X1, 18.0), (X1, 3.0))
            jj, _ = X.stones(rect(-1, 0, 16, ZF), 6.0, 3.8, seed=51 if w else 52, low=0.0)
            q = q - ext(jj, -0.35, 1).transform(f.A)
            self.add(f"{nm}-STEPS", "Granite", _main(q), group="foundation")
        self.say("banks")

    def river(self):
        x0, x1 = X0 + 0.05, X1 - 0.05
        # -- the dam under the mill, a frame of stone; the pond on it
        lot = rect(x0, YW, x1, SY)
        m = slab(lot - lot.offset(-2.0, MIT, 4.0) + ((rect(x0, 91.5, x1, 94.0) + rect(x0, 147.5, x1, 150.0) + rect(119, YW, 121, SY)) ^ lot), 0, 11.6)
        m = X.rubble(m, [Facade((x1, SY), (x0, SY))], 0, 11.6, seed=61, px=6.6, py=4.0, corner=False)
        self.add("DAM", "Granite", _main(m), group="foundation")
        seat = (PM - PM.offset(-T1 - 0.3, MIT, 4.0)).offset(0.12, MIT, 4.0) + cs_union([rect(x - 2.2, y - 2.6, x + 2.2, y + 2.6) for x in (84.1, 155.9) for y in (96.2, 145.8)])
        cw = cs_union([poly([(a + 0.1, f - s), (b - 0.1, f - s), (b - 0.1, f + s * 0.8), ((a + b) / 2, f + s * 3.7), (a + 0.1, f + s * 0.8)][:: 1 if s > 0 else -1]) for a, b in ((108.0, 114.0), (136.0, 141.0)) for f, s in ((92.0, -1), (150.0, 1))])
        under = cs_union([rect(x - r, 80, x + r, 200) for x, r, _ in ARCH])
        seat = (seat - under.offset(-0.2, MIT, 4.0)) + cw
        open_w = lot - seat.offset(0.5, MIT, 4.0)
        lines, hol = [], []                                     # still water: a few long tapered lines drawn in toward the arches
        for i, (x, r, _) in enumerate(ARCH):
            for k, (q, y0, y1, up) in enumerate(((-0.62, 181.0, 158.0, 1), (0.05, 175.0, 153.5, 0), (0.66, 182.5, 162.0, 1)) if r > 9 else ((-0.3, 180.0, 160.0, 0), (0.45, 176.0, 156.0, 1))):
                t = np.linspace(0, 1, 9)
                P = np.c_[x + q * r * (1.0 + 0.30 * (1 - t) ** 1.5) + 0.5 * np.sin(2.6 * t + x + k), y0 + (y1 - y0) * t]
                (lines if up and (i, k) != (1, 0) else hol).append(X.band(P, (0.42, 0.62, 0.95, 0.7, 0.42), 3))
        fo = X.open_(cs_union(lines) ^ open_w.offset(-0.6, MIT, 4.0), 0.38)
        ho = X.open_((cs_union(hol) ^ open_w.offset(-0.6, MIT, 4.0)) - fo.offset(0.7, MIT, 4.0), 0.38)
        m = slab(lot, 0, 2.4) + slab(fo, 2.39, 3.0) - slab(ho, 2.0, 5)
        m = m.translate([0, 0, 11.6]) - slab(seat, 13.4, 30)
        for q in self.pond:
            m = m - q
        hi, lo = m.split_by_plane([0, 0, 1.0], WU + 0.004)
        self.add("POND", "Water", _main(m), change=(2.4, "Trim"), group="foundation", render=[("Water", lo), ("Trim", hi)])
        # -- the tail water
        lot = rect(x0, 0, x1, YW)
        weir = rect(82.1, YW - 9.6, PIT[0] - 0.1, YW)
        pit = rect(PIT[0], 40.0, PIT[1], YW) + circle((138.5, 40.0), 1.5, 24)
        race = rect(140.1, WY, 157.9, YW)
        legs = rect(82.1, 4.5, 83.6, 16.5) + rect(156.4, 4.5, 157.9, 16.5) + rect(117.0, 4.5, 123.0, 16.5) + poly([(117.2, 5), (117.2, 4.4), (120, 1.4), (122.8, 4.4), (122.8, 5)])
        fixed = weir + pit + race + legs
        op = lot - fixed.offset(0.5, MIT, 4.0)
        xs = np.linspace(85.0, 134.4, 10)
        fo, ho = X.stream(op ^ rect(0, 0, 136.4, 99), xs, YW - 14.5, -1.0, 11, wake=[(120.0, 18.0, 3.4)], hw=(1.25, 0.42), hold=0.25, boil=[(82.6, 136.2, YW - 9.8, 9.0)])
        f2, h2 = X.stream(op ^ rect(136.0, 0, 200, 99), (143.0, 148.4, 154.0), WY - 13.5, -1.0, 12, wake=[(138.5, 38.6, 1.6)], hw=(1.2, 0.42), hold=0.5, boil=[(140.6, 157.6, WY - 0.4, 14.0)])
        fo, ho = fo + f2, ho + h2
        ho = ho - fo.offset(0.7, MIT, 4.0)
        tabs = cs_union([rect(X0 - 5, y - 5, X0 + 1, y + 5) + rect(X1 - 1, y - 5, X1 + 5, y + 5) for y in (30.0, 66.0)])
        m = slab(lot, 0, WL) + slab(fo, WL - 0.01, WL + 0.6) - slab(ho, WL - 0.4, 5) + slab(tabs, 0, 1.2) - slab(fixed.offset(0.12, MIT, 4.0), 1.8, 30) - slab((weir + race).offset(-2.4, MIT, 4.0), -1, 9)
        for q in self.tail:
            m = m - q
        hi, lo = m.split_by_plane([0, 0, 1.0], WL + 0.004)
        self.add("TAIL-WATER", "Water", _main(m), change=(2.4, "Trim"), group="foundation", render=[("Water", lo), ("Trim", hi)])
        # -- the weir, drawn and printed on its back
        L, H, D = PIT[0] - 0.1 - 82.1, 12.2, 9.6
        w = X.fall(L, H, D, seed=4)
        rng = np.random.default_rng(5)
        st = []
        for x in np.arange(1.6, L - 1.2, 1.9):                  # white threads down every drop
            for a, b, z in ((H * 2 / 3 + 0.3, H - 0.6, 3.0), (H / 3 + 0.3, H * 2 / 3 - 0.3, 6.2)):
                if rng.random() < 0.72:
                    xx = x + rng.uniform(-0.4, 0.4)
                    st.append((z, X.band([(xx, b - rng.uniform(0, 0.8)), (xx + rng.uniform(-0.5, 0.5), (a + b) / 2), (xx + rng.uniform(-0.6, 0.6), a)], (0.4, 0.55, 0.62), 3)))
        w = w + union([slab(c ^ rect(0.1, 0.1, L - 0.1, H - 0.1), z - 0.9, z + 0.55) for z, c in st])
        A = np.array([[1.0, 0, 0, 82.1], [0, 0, -1.0, YW], [0, 1.0, 0, 1.8]])
        self.flat("WEIR", A, w, h=5.0, c0="Water", c1="Trim", group="river")
        # -- the race: a curved granite breast close to the wheel, water on it, the gate in it
        rr = 16.2
        t = np.linspace(math.asin(7.2 / rr), math.pi / 2, 24)
        c = poly(np.vstack([[(WY, 1.8), (YW, 1.8), (YW, WU - 2.4)], np.c_[WY + rr * np.cos(t), WZ - rr * np.sin(t)]]))
        m = ext(c, 140.1, 157.9).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
        gx, gy = 149.0, 79.6
        pk = union([box([gx + q * 7.5 - 1.45, gy - 2.75, WU - 2.7], [gx + q * 7.5 + 1.45, gy + 0.15, 40]) for q in (-1, 1)])
        self.add("RACE", "Granite", _main(m - pk), group="river")
        y0 = WY + math.sqrt(rr * rr - (WZ - WU) ** 2)
        g = rect(140.1, y0, 157.9, YW)
        fo = X.open_(cs_union([X.band([(x, y0 + 0.7), (x + 0.3, y0 + 2.6), (x, y0 + 4.4)], (0.9, 0.7, 0.42), 4) for x in (142.0, 145.4, 149.0, 152.6, 156.0)] + [rect(140.7, y0 + 0.5, 157.3, y0 + 1.5)]) ^ g.offset(-0.5, MIT, 4.0), 0.3)
        ho = cs_union([X.band([(x + 0.2, YW - 0.6), (x - 0.2, 81.0), (x, 80.0)], 0.45) for x in (143.6, 147.0, 150.8, 154.4)])
        m = slab(g, 0, 2.4) + slab(fo, 2.39, 3.0) - slab(ho, 2.0, 5)
        m = m.translate([0, 0, WU - 2.4]) - pk
        hi, lo = m.split_by_plane([0, 0, 1.0], WU + 0.004)
        self.add("RACE-WATER", "Water", _main(m), change=(2.4, "Trim"), group="river", render=[("Water", lo), ("Trim", hi)])
        A = np.array([[1.0, 0, 0, gx], [0, 0, -1.0, gy], [0, 1.0, 0, WU]])
        self.add("RACE-GATE", "Wood", X.gate().transform(A), A=A, group="river")
        # -- the pit's wall and the wheel
        m = slab(pit, 1.8, 15.6)
        F = [Facade((PIT[0], YW), (PIT[0], 40.0)), Facade((PIT[1], 40.0), (PIT[1], YW))]
        m = X.rubble(m, F, 1.8, 15.6, seed=71, px=6.0, py=3.6, corner=False, d=0.3)
        m = m + slab(pit.offset(0.0), 15.59, 16.8) - union([box([130, v - 0.18, 16.4], [150, v + 0.18, 20]) for v in np.arange(46.0, YW, 7.6)])
        m = m + M.hull(box([PIT[0], WY - 5.0, 16.0], [PIT[1], WY + 5.0, 16.8]) + box([PIT[0], WY - 3.6, 20.0], [PIT[1], WY + 3.6, 21.6]))
        af = 3.4
        m = m - box([130, WY - 2.12, WZ - af / 2 - 0.14], [150, WY + 2.12, 40])
        self.add("PIT-WALL", "Granite", _main(m), group="river", foot=True)
        a, b = X.wheel()
        self.add("WHEEL", "Wood", a.transform(np.array([[0, 0, 1.0, 143.2], [1.0, 0, 0, WY], [0, 1.0, 0, WZ]])), A=np.array([[0, 0, 1.0, 143.2], [1.0, 0, 0, WY], [0, 1.0, 0, WZ]]), group="river")
        B = np.array([[0, 0, -1.0, 154.8], [-1.0, 0, 0, WY], [0, 1.0, 0, WZ]])
        self.add("WHEEL-RIM", "Wood", b.transform(B), A=B, group="river")
        self.add("AXLE", "Wood", self.axle(), group="river", foot=True)
        # -- the footbridge: two low arches of granite printed on their side, woven iron panels let into it
        zd = 10.4
        ar = []
        for a, b in ((83.6, 117.0), (123.0, 156.4)):
            s, r_ = (b - a) / 2, 5.0
            R = (s * s + r_ * r_) / (2 * r_)
            c = (a + b) / 2
            ar.append((c, R, 3.2 + r_ - R, s))
        body = rect(82.1, 1.8, 157.9, zd)
        for c, R, v, s in ar:
            body = body - ((circle((c, v), R, 160) + CS()) ^ rect(c - s, 3.2, c + s, 99)) - rect(c - s, 0, c + s, 3.21)
        body = body - cs_union([rect(v - 0.2, zd - 0.35, v + 0.2, zd + 1) for v in np.arange(88.1, 156, 6.4)])
        gr = []
        for c, R, v, s in ar:
            gr.append(((circle((c, v), R + 2.4, 160) - circle((c, v), R + 2.0, 160)) ^ rect(c - s, 0, c + s, zd - 0.9)))
            half = math.degrees(math.asin(s / R))
            gr += [X._rot(rect(c - 0.2, v + R - 1, c + 0.2, v + R + 2.1), half * q) for q in ()]
            for q in np.linspace(-0.86, 0.86, 9):
                th = math.radians(half * q)
                d = np.array([math.sin(th), math.cos(th)])
                gr.append(X.line([tuple(np.array([c, v]) + d * (R - 0.5)), tuple(np.array([c, v]) + d * (R + 2.2))], 0.4, False))
        gr = cs_union(gr) + rect(82, zd - 1.5, 158, zd - 1.15)
        A = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 16.5], [0, 1.0, 0, 0]])
        nose = M.hull_points([(x, z_, w_) for x, z_, w_ in ((117.2, 1.8, 11.9), (122.8, 1.8, 11.9), (120, 1.8, 14.9), (117.2, 5.4, 11.9), (122.8, 5.4, 11.9), (120, 5.4, 14.9), (120, 8.0, 11.9))])
        m = ext(body, 0, 12.0) - ext(gr, 11.65, 13) - ext(gr, -1, 0.4) + nose
        sl = rect(84.45, zd - 1.2, 155.55, zd + 9)
        for w0 in (0.6, 9.2):                                  # the panels' slots, the upper side stepped back so that it prints clean
            m = m - ext(sl, w0, w0 + 1.6) - ext(sl.translate((0, 0.4)), w0 + 1.59, w0 + 1.8) - ext(sl.translate((0, 0.8)), w0 + 1.79, w0 + 2.0)
        self.add("FOOTBRIDGE", "Granite", _main(m).transform(A), A=A, group="river")
        pl, rl = self.panel(84.6, 155.4, zd - 1.2, zd + 7.8)
        for i, w0 in enumerate((0.7, 9.3)):
            self.flat(f"BRIDGE-PANEL-{i + 1}", _at(A, 0, 0, w0), ext(pl, 0, 1.4) + ext(rl, 1.39, 2.0), group="river")
        self.say("river")

    @staticmethod
    def axle(g=0.0, af=3.4):
        """The wheel's axle, ``g`` bigger all round."""
        return ext(X.HEX(af + 2 * g), 136.6 - g, 159.1 + g).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, WY], [0, 1.0, 0, WZ]]))

    @staticmethod
    def panel(a, b, z0, z1):
        """A side for the footbridge, (plate, relief): a solid iron panel, a great shuttle to a bay, woven lozenges between them."""
        n = 4
        q = (b - a) / n
        top = [(a, z0), (b, z0), (b, z1)]
        for k in range(n - 1, -1, -1):                          # its top edge dips a little in every bay
            x = np.linspace(a + q * (k + 1), a + q * k, 13)[1:]
            top += [(u, z1 - 0.9 * math.sin(math.pi * (u - a) / q) ** 2) for u in x]
        g = poly(top)
        lo = z0 + 1.7                                           # above the slot it stands in
        c = (lo + z1 - 0.6) / 2
        rel = [(g - g.offset(-0.85, MIT, 4.0)) ^ rect(a, lo, b, z1 + 1), rect(a, lo, b, lo + 0.85)]
        for k in range(n):
            sh = X.shuttle(q - 4.6, 4.9, (a + q * (k + 0.5), c))
            rel += [sh[0] - sh[0].offset(-0.95, MIT, 4.0), X._oval(3.0, 0.72, (a + q * (k + 0.5), c))]
        for k in range(n + 1):
            lz = lambda r: poly([(a + q * k - r * 0.8, c), (a + q * k, c - r), (a + q * k + r * 0.8, c), (a + q * k, c + r)])
            rel.append(lz(2.7) - lz(1.35))
        return g, X.open_(cs_union(rel) ^ g, 0.3)

    # -------------------------------------------------------------- what the hands left about
    def life(self):
        bl = lambda s, **k: X.bale(seed=s, **k)
        self.item("BALES", "Trim", _main(bl(1) + bl(2).rotate([0, 0, 90]).translate([9.6, 1.0, 0]) + bl(3).rotate([0, 0, 8]).translate([1.6, 0.4, 6.9])), 18.0, 26.0, 0)
        self.item("BALE-1", "Trim", _main(bl(4)), 17.0, 11.0, 14)
        self.item("CAT", "Copper", X.cat().scale([1.15] * 3), 30.0, 12.0, -120, foot=True)
        self.item("BARREL-1", "Wood", X.barrel(), 56.2, 8.0, foot=True)
        self.item("BARREL-2", "Wood", X.barrel(3.2, 8.6), 48.6, 6.4, foot=True)
        cr = box([-6, -4, 0], [6, 4, 5.4]) - box([-5, -3, 3.4], [5, 3, 9])
        for x in (-3.7, -1.2, 1.3, 3.8):
            for y in (-1.6, 1.4):
                cr = cr + M.cylinder(3.0, 0.85, 0.85, 16).translate([x, y, 3.3]) + M.cylinder(0.8, 1.15, 1.15, 16).translate([x, y, 6.0])
        self.item("BOBBIN-BOX", "Wood", cr, 222.0, 12.0, 18)
        self.item("BARREL-3", "Wood", X.barrel(), 232.0, 22.0, foot=True)
        self.item("BALE-2", "Trim", _main(bl(6)), 220.0, 25.5, -6)
        # the hoist: a beam through the gable, a strap and a hanging bale
        A = np.array([[0, 0, 1.0, 43.6], [-1.0, 0, 0, 36.0], [0, 1.0, 0, 0]])
        A = np.array([[0, 0, -1.0, 46.45], [-1.0, 0, 0, 36.0], [0, 1.0, 0, 0]])
        hb = rect(-7.0, 119.5, 12.0, 122.5) + circle((9.6, 118.6), 2.0, 24) + rect(8.4, 104.0, 10.8, 119.0) + rect(6.6, 101.0, 12.6, 104.6)
        self.add("HOIST", "Wood", ext(hb, 0, 2.9).transform(A), A=A, group="roof")
        b = bl(9, L=10.0, W=8.4, H=7.6).translate([0, 0, 96.6]) - box([-3.2, -1.65, 100.9], [3.2, 1.65, 120])
        self.add("HOIST-BALE", "Trim", _main(b.rotate([0, 0, 90]).translate([45.0, 26.4, 0])), group="roof")
        # blankets drying in the yards behind, hung on a tenter frame each and sagging between its posts
        for i, (x, y, rows) in enumerate(((40.0, 171.0, X.ROSES), (199.0, 171.0, X.TRACKS))):
            ps = (-21.0, -7.0, 7.0, 21.0)
            fr = cs_union([rect(a - 1.3, -1.4, a + 1.3, 16.6) + poly([(a - 1.3, 16.5), (a + 1.3, 16.5), (a, 17.8)]) for a in ps] + [rect(-22.3, 13.4, 22.3, 15.6), rect(-22.3, 1.6, 22.3, 3.0)])
            A = np.array([[-1.0, 0, 0, x], [0, 0, 1.0, y - 1.0], [0, 1.0, 0, ZF]])
            self.add(f"TENTER-{i + 1}", "Wood", ext(fr, 0, 2.0).transform(A), A=A, group="street")
            t = np.linspace(-19.6, 19.6, 57)
            sag = np.abs(np.sin(np.pi * (t + 7.0) / 14.0)) ** 0.8
            cl = poly(np.vstack([np.c_[t, 4.6 - 1.5 * sag], np.c_[t, 15.0 - 1.4 * sag][::-1]]))
            pat = X._bits([r * (8 if i else 6) for r in rows], 0.85)
            q = pat.bounds()
            pat = pat.translate((-(q[0] + q[2]) / 2, 9.0 - (q[1] + q[3]) / 2)) if i == 0 else cs_union([pat.translate((-(q[0] + q[2]) / 2, v)) for v in (4.4, 9.4)])
            hook = cs_union([rect(a - 0.7, 13.6, a + 0.7, 16.0) for a in (-18.4, -7.0, 7.0, 18.4)])
            cl = cl + hook
            rim = cl - cl.offset(-0.8, MIT, 4.0)
            m = ext(cl, 0, 1.4) + ext(X.open_((pat ^ cl.offset(-1.3, MIT, 4.0)) + rim, 0.3), 1.39, 2.0)
            B = _at(A, 0, 0, 2.0)
            self.flat(f"BLANKET-{i + 1}", B, m, group="street")
            for a in ps:
                self.pock.append(box([x - a - 1.45, y - 1.2, ZF - 1.4], [x - a + 1.45, y + 1.2, ZF + 5]))
        # ducks
        for i, (x, y, r, w, z) in enumerate(((104.0, 40.0, -70, self.tail, WL), (111.0, 33.0, -110, self.tail, WL), (100.0, 170.0, 200, self.pond, WU), (107.0, 164.0, 160, self.pond, WU), (99.0, 161.0, 120, self.pond, WU))):
            self.item(f"DUCK-{i + 1}", "Trim", X.duck(1.0 if i != 1 else 0.85), x, y, r, foot=True, z=z, where=w, sink=0.4)


def build():
    m = Mills()
    m.pond, m.tail = [], []
    m.mills()
    m.river_mill()
    m.tower()
    m.life()
    m.site()
    m.river()
    m.kit.drop_specks()
    return m.kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUTD = os.path.join(HERE, "..", "..", "out", "ellery")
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
    kit.render_npz(os.path.join(OUTD, "ellery.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUTD, "kit"), layer=0.2)
        slice_check(os.path.join(OUTD, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
