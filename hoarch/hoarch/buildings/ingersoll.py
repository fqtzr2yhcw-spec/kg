"""The Ingersoll: an original HO-scale (1:87.1) lumber baron's mansion of 1886; building 136 of the city, railroad and landmark batch.
Its ornament is hoarch.lumberbaron.

A house with no two sides alike, by a man who sold redwood and wanted everybody to see it: a square tower standing well over the
roofs to an open belvedere under a bell; a round bay on one corner under a cap of its own; three carved gables of three widths; a
deep porch of flat arches across the front and round the corner; a carriage porch on roped columns with the drive running through; a
glass conservatory; an iron-railed deck on the roof; a kitchen wing behind with a porch and a yard of its own. Every storey has its
own lined siding, its own windows and its own cornice.

usage: python3 -m hoarch.buildings.ingersoll [check] [export]
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from hoarch import lumberbaron as X
from hoarch.core import Facade, box, circle, cs_union, inv34, poly, rect, revolve, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block
from hoarch.storybook import peel_foot

MIT, RND = JoinType.Miter, JoinType.Round
NAME = "The Ingersoll"
COLORS = {"Deep": "#0056B8", "Light": "#00B1B7", "Cream": "#FCECD6", "Redwood": "#9D432C", "Gold": "#E4BD68", "Slate": "#43403D", "Stone": "#D3B7A7", "Planks": "#7D6556",
          "Leaves": "#3F8E43", "Glass_Sky": "#76D9F4", "Windows_Cream": "#FCECD6", "Windows_Leaves": "#FEC600"}
RENDER_MAT = {"Deep": "infirst", "Light": "insecond", "Cream": "intrim", "Redwood": "incarve", "Gold": "ingold", "Slate": "inroof", "Stone": "instone", "Planks": "inwood", "Leaves": "ingreen",
              "Glass_Sky": "inglass", "Windows_Cream": "intrim", "Windows_Leaves": "inamber", "Glass": "glass"}
_R = {"Deep": 0.7, "Light": 0.7, "Cream": 0.6, "Redwood": 0.7, "Gold": 0.5, "Slate": 0.65, "Stone": 0.95, "Planks": 0.8, "Leaves": 0.9, "Glass_Sky": 0.25, "Windows_Leaves": 0.3}
PALETTE = {RENDER_MAT[k]: [COLORS[k], r, 0.0] for k, r in _R.items()}
VIEWS = {"hero": [-34, 12, 70, 0.63, [11, -7, -8]], "front": [0, 7, 85, 0.64, [0, 0, -4]], "rear": [148, 17, 70, 0.64, [0, 0, -8]], "left": [-78, 12, 80, 0.85, [0, 0, -6]], "right": [58, 14, 70, 0.8, [0, 0, -10]],
         "porch": [-20, 9, 85, None, [-22, 22, 58], 330], "bay": [-52, 10, 85, None, [-56, 40, 84], 380], "tower": [-32, 12, 85, None, [0, 46, 196], 400], "drive": [58, 12, 85, None, [84, 84, 52], 420],
         "gables": [22, 10, 85, None, [44, 44, 118], 360], "glass": [-64, 15, 85, None, [-92, 112, 44], 330], "yard": [160, 24, 85, None, [0, 200, 36], 520]}

# ------------------------------------------------------------------ the plan and the heights
LOT = rect(-120, 2, 120, 232)
W, D = 240.0, 230.0
CORE, LWING, RWING, SBAY, TOWER, LIBR = rect(-62, 54, 66, 160), rect(-70, 34, -21, 80), rect(28, 45, 74, 90), rect(36, 38, 66, 46), rect(-21, 26, 21, 68), rect(-74, 102, -50, 144)
BC, RB = (-70.0, 42.0), 16.5                       # the round bay
BA, BH = 210.5, 120.5                              # where its middle looks, how far it goes either way
LIGHTS = (149.0, 190.0, 231.0, 272.0)
R0 = 15.7                                          # the plane its windows lie in
P = cs_union([CORE, LWING, RWING, SBAY, TOWER, LIBR, circle(BC, RB, 144)])
KIT = rect(-34, 160.2, 36, 210)                    # the kitchen wing
T = 1.8
ZL, ZF = 2.4, 14.0
F2, ZR, Z3, ZT, ZB, ZBT, ZC = 62.0, 110.0, 110.0, 154.0, 162.0, 192.0, 200.0
H1, H2 = 40.0, 36.0
S1, RJ, ZE = ZF + H1, 8.0, ZR
KZ, KE, KR = 50.0, 80.0, 86.0                      # the kitchen's upper floor, its walls' top, its roof
OV = 5.4
PZ = 62.0                                          # the porch roof's top
PORCH = rect(-34, 12, 84, 46) + rect(66, 12, 84, 87) - P
LINK = rect(66, 90.4, 120, 134)                    # the carriage porch, tied to the house
CP = [(-74.0, 107.4), (-74.0, 138.6), (-98.0, 138.6), (-111.0, 131.0), (-111.0, 115.0), (-98.0, 107.4)]
CONS = poly(CP[::-1])

Fc = Facade
LWW, LWF, LWN = Fc((-70, 80), (-70, 34)), Fc((-70, 34), (-21, 34)), Fc((-62, 80), (-70, 80))
WA, WB, LBS, LBW, LBN = Fc((-62, 102), (-62, 80)), Fc((-62, 160), (-62, 144)), Fc((-74, 102), (-62, 102)), Fc((-74, 144), (-74, 102)), Fc((-62, 144), (-74, 144))
REAR, EAST = Fc((66, 160), (-62, 160)), Fc((66, 90), (66, 160))
RWN, RWE, RWA, RWB, RWW = Fc((74, 90), (66, 90)), Fc((74, 45), (74, 90)), Fc((66, 45), (74, 45)), Fc((28, 45), (36, 45)), Fc((28, 54), (28, 45))
SBL, SBF, SBR = Fc((36, 45), (36, 38)), Fc((36, 38), (66, 38)), Fc((66, 38), (66, 45))
NOOK, TWR, TWF, TWL = Fc((21, 54), (28, 54)), Fc((21, 26), (21, 54)), Fc((-21, 26), (21, 26)), Fc((-21, 34), (-21, 26))
FAC = dict(LWW=LWW, LWF=LWF, WA=WA, WB=WB, LBW=LBW, REAR=REAR, EAST=EAST, RWE=RWE, SBF=SBF, TWF=TWF)
RUNS = [(LWW, 0, 21.3), (LWF, 14.6, 49), (LWN, 0, 8), (WA, 0, 22), (WB, 0, 16), (LBS, 0, 12), (LBW, 0, 42), (LBN, 0, 12), (REAR, 0, 128), (EAST, 0, 70), (RWN, 0, 8), (RWE, 0, 45), (RWA, 0, 8), (RWB, 0, 8),
        (RWW, 0, 9), (SBL, 0, 7), (SBF, 0, 30), (SBR, 0, 7), (NOOK, 0, 7), (TWR, 0, 28), (TWF, 0, 42), (TWL, 0, 8)]
CORNERS = [(-70, 80, -1, 1), (-74, 102, -1, -1), (-74, 144, -1, 1), (-62, 160, -1, 1), (66, 160, 1, 1), (74, 90, 1, 1), (74, 45, 1, -1), (28, 45, -1, -1), (36, 38, -1, -1), (66, 38, 1, -1), (-21, 26, -1, -1), (21, 26, 1, -1)]
TCORN = [(-21, 26, -1, -1), (21, 26, 1, -1), (21, 68, 1, 1), (-21, 68, -1, 1)]

JOINT = dict(pitch=10.6, margin=0.0, layers=[dict(kind="frieze", h=5.0, orn="fiddleheadpairs"), dict(kind="crown", h=1.8, orn="threesteppedledge")])
EAVE = dict(pitch=15.0, margin=0.0, layers=[dict(kind="frieze", h=5.6, orn="conesonsprays"), dict(kind="bed", h=5.2, orn="hangingshipknees"), dict(kind="crown", h=1.0, orn="fallingwedgecove")])
TOWERTOP = dict(pitch=6.6, margin=0.0, layers=[dict(kind="frieze", h=4.0, orn="crosscutsawteeth"), dict(kind="crown", h=2.6, orn="belvederefloor")])
BELVEDERE = dict(pitch=4.6, margin=0.0, layers=[dict(kind="frieze", h=2.6, orn="fallingwedges"), dict(kind="crown", h=3.4, orn="logendcove")])
KITCHEN = dict(pitch=3.4, margin=0.0, layers=[dict(kind="course", h=2.8, orn="stickeredlumber"), dict(kind="crown", h=2.0, orn="kitchenshelf")])

GABLES = {1: dict(ax="y", c=-45.5, half=24.5, s=1.2, wall=34.0, back=80.0, sill=5.2), 2: dict(ax="y", c=51.0, half=23.0, s=1.35, wall=45.0, back=90.0, sill=6.8), 3: dict(ax="x", c=123.0, half=21.0, s=1.25, wall=-74.0, back=0.0, sill=3.6)}


def _windows():
    a, ab, b, bb = X.win_a(), X.win_a(7.4, 21.4, True), X.win_b(), X.win_b(7.4, 18.2, True)
    out = [("LWW", "fern-1", 12.4, 7.2, X.win_a(8.0), 1), ("LWF", "fern-2", 24.5, 7.2, a, 1), ("WA", "fern-3", 11.0, 7.2, a, 1), ("WB", "plain-1", 9.2, 7.2, ab, 1), ("REAR", "fern-4", 15.0, 7.2, a, 1), ("REAR", "fern-5", 114.0, 7.2, a, 1),
           ("EAST", "fern-6", 47.0, 7.2, a, 1), ("RWE", "fern-7", 22.5, 7.2, a, 1), ("SBF", "triple-1", 15.0, 8.0, X.win_triple(1), 1)]
    out += [("LWW", "trillium-1", 12.4, 8.0, b, 2), ("LWF", "trillium-2", 24.5, 8.0, b, 2), ("WA", "trillium-3", 11.0, 8.0, b, 2), ("LBW", "bear-1", 21.0, 6.8, X.win_triple(2), 2), ("WB", "plain-2", 9.2, 8.0, bb, 2),
            ("REAR", "trillium-4", 15.0, 8.0, b, 2), ("REAR", "trillium-5", 114.0, 8.0, b, 2)]
    out += [("EAST", f"trillium-{6 + i}", y, 8.0, b, 2) for i, y in enumerate((12.0, 35.0, 57.0))] + [("RWE", "bear-3", 22.5, 6.8, X.win_triple(2), 2)]
    return out + [("SBF", "bear-2", 15.0, 6.8, X.win_triple(2), 2), ("TWF", "arcade", 21.0, 12.4, X.win_arcade(), 2)]


WINS = _windows()
BAYW = {1: X.win_a(7.4, 21.4, True), 2: X.win_b(7.4, 18.2, True)}
DOORS = [("TWF", "front", 21.0, 0.0, X.door_front(), 1), ("EAST", "side", 21.0, 0.0, X.door_side(), 1)]
TWIN = X.win_tower()
TSIDE = X.win_tower(13.6, 23.0, True, False)
TREAR = X.win_tower(12.0, 15.6, False, False)
TOPS = ((TWIN, 21.0, 6.6), (TSIDE, 19.0, 9.6), (TREAR, 21.0, 24.8), (TSIDE, 23.0, 9.6))         # front, right, rear, left
BLOCKS = [Block("house", [(-62, 54), (66, 54), (66, 160), (-62, 160)], ZF, ZR), Block("left wing", [(-70, 34), (-21, 34), (-21, 80), (-70, 80)], ZF, ZR), Block("library", [(-74, 102), (-62, 102), (-62, 144), (-74, 144)], ZF, ZR),
          Block("right wing", [(28, 45), (74, 45), (74, 90), (28, 90)], ZF, ZR), Block("bay square", [(36, 38), (66, 38), (66, 45), (36, 45)], ZF, ZR), Block("tower", [(-21, 26), (21, 26), (21, 68), (-21, 68)], ZF, ZT),
          Block("kitchen", [(-34, 160.2), (36, 160.2), (36, 210), (-34, 210)], ZF, KR)]
_BL = dict(LWW=1, LWF=1, WA=0, WB=0, LBW=2, REAR=0, EAST=0, RWE=3, SBF=4, TWF=5)


def _ops():
    out = []
    for f, n, u, v, s, k in WINS + DOORS:
        B = BLOCKS[_BL[f]]
        m = (FAC[f].p0 + FAC[f].p1) / 2
        out.append(SimpleNamespace(name=n, kind="door" if n in ("front", "side") else "window", block=B, edge=B.locate(m[0], m[1])[0], u=u, v0=v + (0 if k == 1 else F2 - ZF), spec=dict(cut=s["cut"], landing=s["seat"])))
    for i, (f, (s, u, v)) in enumerate(zip((TWF, Fc((21, 26), (21, 68)), Fc((21, 68), (-21, 68)), Fc((-21, 68), (-21, 26))), TOPS)):
        out.append(SimpleNamespace(name=f"tower-{i + 1}", kind="window", block=BLOCKS[5], edge=BLOCKS[5].locate(*((f.p0 + f.p1) / 2))[0], u=u, v0=Z3 + v - ZF, spec=dict(cut=s["cut"], landing=s["seat"])))
    return out


OPENINGS = _ops()

# ------------------------------------------------------------------ helpers
_main = lambda m: max(m.decompose(), key=lambda c: c.volume())
_PIN = 4.4
PINS = [(-70 + _PIN, 80 - _PIN), (-74 + _PIN, 144 - _PIN), (-62 + _PIN, 160 - _PIN), (66 - _PIN, 160 - _PIN), (74 - _PIN, 90 - _PIN), (74 - _PIN, 45 + _PIN), (-21 + _PIN, 26 + _PIN), (21 - _PIN, 26 + _PIN)]
TPINS = [(sx * (21 - _PIN), y) for sx in (-1, 1) for y in (26 + _PIN, 68 - _PIN)]


def _sq(r, pts=PINS):
    return cs_union([rect(x - r, y - r, x + r, y + r) for x, y in pts])


def _at(A, u, v, w=0.0):
    A = np.array(A, float)
    return np.c_[A[:, :3], A[:, 3] + A[:, 0] * u + A[:, 1] * v + A[:, 2] * w]


def _legs(p, corners, d, L=3.4):
    """An L round every corner that shows, ``d`` proud of the wall."""
    r = p.offset(d, MIT, 4.0) - p
    q = lambda a, b: (min(a, b), max(a, b))
    out = []
    for x, y, sx, sy in corners:
        (x0, x1), (y0, y1) = q(x - sx * L, x + sx * (d + 1)), q(y - sy * L, y + sy * (d + 1))
        out.append(r ^ rect(x0, y0, x1, y1))
    return cs_union(out)


def tangent(az, r, c=BC):
    a = math.radians(az)
    n = np.array([math.cos(a), math.sin(a)])
    u = np.array([-n[1], n[0]])
    return np.array([[u[0], 0, n[0], c[0] + r * n[0]], [u[1], 0, n[1], c[1] + r * n[1]], [0, 1.0, 0, 0]])


def sector(half, r0, r1, mid=BA, c=BC):
    a = np.radians(mid + np.linspace(-half, half, 61))
    return poly(np.vstack([np.c_[r1 * np.cos(a), r1 * np.sin(a)], np.c_[r0 * np.cos(a), r0 * np.sin(a)][::-1]]) + c)


def wallA(p, n, z):
    """A frame on a wall: ``p`` where u = 0, ``n`` the way it looks."""
    n = np.array(n, float)
    return np.array([[-n[1], 0, n[0], p[0]], [n[0], 0, n[1], p[1]], [0, 1.0, 0, z]])


UPA = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
INN = P.offset(-T, MIT, 4.0) - (TOWER - TOWER.offset(-T, MIT, 4.0)) - (circle(BC, RB, 144) - circle(BC, RB - 3.0, 144)) ^ P
INNW = P.offset(-T, MIT, 4.0) - (sector(BH - 4, RB - 3.0, RB + 1))      # the storeys: no tower wall inside the house


def hip(h):
    return rect(-62 - OV + h / 1.05, 54 - OV + h / 1.05, 66 + OV - h / 1.05, 160 + OV - h / 1.05)


def gable_cs(k, h, front):
    """The roof of gable ``k`` at the height ``h`` over the eaves, from ``front`` (how far out from its wall) back."""
    g = GABLES[k]
    a = g["half"] + OV - h / g["s"]
    if a < 0.05:
        return CS()
    if g["ax"] == "y":
        yb = g["back"] + OV - h / 1.3
        y1 = g["wall"] - front
        return rect(g["c"] - a, y1, g["c"] + a, yb) if yb > y1 + 1 else CS()
    return rect(g["wall"] - front, g["c"] - a, -62 - OV + h / 1.05 + 6.0, g["c"] + a)


def bay_r(h):
    """The round bay's cap: a swept foot, a waist, a tall witch's hat."""
    return float(np.interp(h, (0, 1.6, 2.8, 4.4, 7.0, 11.0, 18.0, 27.0, 36.0, 42.0), (20.4, 20.4, 18.2, 16.0, 13.9, 11.9, 9.3, 6.2, 3.4, 1.9)))


def bell_r(h):
    return float(np.interp(h, (0, 1.6, 2.8, 4.6, 8.0, 14.0, 22.0, 30.0, 38.0, 45.0, 50.0, 55.0), (26.4, 26.4, 24.4, 22.9, 21.5, 20.5, 19.6, 17.8, 14.4, 9.8, 6.9, 5.0)))


class House:
    def __init__(self):
        self.kit = Kit(NAME, COLORS, RENDER_MAT)
        self.t0 = time.time()

    def say(self, *a):
        print(*a, round(time.time() - self.t0, 1), flush=True)

    def add(self, name, colour, m, P=None, A=None, group="", change=None, render=None, foot=False, key=None):
        if A is not None:
            P = inv34(A)
        if change:
            change = (round(change[0], 1), change[1])
        p = self.kit.add(name, colour, m, P=P, key=key, group=group, change=change, render=render)
        if foot:
            p.foot = peel_foot
        return p

    def flat(self, name, A, m, h, c0, c1, group="", key=None):
        """Printed on its back in two colours, the change ``h`` up."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], h + 0.004)
        return self.add(name, c0, m.transform(A), A=A, group=group, change=(h, c1), render=[(c0, lo.transform(A)), (c1, hi.transform(A))], key=key)

    def rise(self, name, m, z, c0, c1, group="", flip=False, foot=False, key=None):
        """Printed standing (or, ``flip``, upside down), the colour changing at the height ``z``."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z - 0.004 if flip else z + 0.004)
        b = m.bounding_box()
        a, q = (hi, lo) if flip else (lo, hi)
        return self.add(name, c0, m, P=print_flip() if flip else None, group=group, change=((b[5] - z) if flip else (z - b[2]), c1), render=[(c0, a), (c1, q)], foot=foot, key=key)

    def window(self, n, s, A, group="inserts", key=None):
        g = s["glass"].transform(A)
        return self.add("WIN-" + n, "Windows_Cream", s["insert"].transform(A), A=A, group=group, key=key or ("WIN-" + n.rsplit("-", 1)[0] if n != "fern-1" else "WIN-fern-side"), render=[("Glass", g), ("Windows_Cream", (s["insert"] - s["glass"]).transform(A))])

    def door(self, n, s, A):
        """Gold glass and two layers more, then redwood: leaf, lead and frame."""
        self.flat("DOOR-" + n, _at(A, 0, 0, -2.2), s["insert"].translate([0, 0, 2.2]), 0.8, "Windows_Leaves", "Redwood", group="inserts")

    # -------------------------------------------------------------- walls
    def walls(self):
        for k, z0, h, col in ((1, ZF, H1, "Deep"), (2, F2, H2, "Light")):
            z1 = z0 + h
            m = slab(P - INNW, z0, z1) + slab(_sq(2.3) ^ P.offset(-0.6, MIT, 4.0), z0, z1)
            m = m + union([slab(P.offset(d, MIT, 4.0) - P.offset(-0.3, MIT, 4.0), z0 + a, z0 + b) for a, b, d in X.SKIN[k](0.0, h) if d > 0])
            bare = _legs(P, CORNERS, 1.6, 3.55)
            m = m - slab(bare, z0 - 1, z1 + 1)
            if k == 1:
                m = m - slab(rect(-36, 160, 38, 170) + rect(-80, 103.6, -74, 142.4), z0 - 1, z1 + 1)
            else:
                m = m - slab(rect(-39, 160, 41, 170), z0 - 1, KR + 5.5)
            cut, bed = [], []
            for f, n, u, v, s, kk in WINS + DOORS:
                if kk != k:
                    continue
                A = _at(FAC[f].A, u, z0 + v)
                q = s["seat"].bounds()
                assert q[1] + v > -0.05 and q[3] + v < h + 0.05, (n, "too high or low", q[1] + v, h - q[3] - v)
                cut.append(ext(s["cut"], -9.0, 3.0).transform(A))
                bed.append(ext(s["seat"].offset(0.25, MIT, 4.0), 0.0, 3.0).transform(A))
                self.door(n, s, A) if n in ("front", "side") else self.window(n, s, A)
            s = BAYW[k]
            for i, az in enumerate(LIGHTS):
                A = _at(tangent(az, R0), 0, z0 + (7.2 if k == 1 else 8.0))
                cut.append(ext(s["cut"], -9.0, 3.0).transform(A))
                bed.append(ext(s["seat"].offset(0.25, MIT, 4.0), 0.0, 3.0).transform(A))
                self.window(f"round-{k}-{i + 1}", s, A, key=f"WIN-round-{k}")
            m = m - union(cut) - union(bed)
            m = m - slab(_sq(1.38), z0 - 1, z0 + 1.8) + slab(_sq(1.2), z1 - 0.05, z1 + (RJ if k == 1 else ZR - F2 - H2) + 1.6)
            self.add(f"WALLS-{k}", col, _main(m), group="walls")
        self.say("walls")

    # -------------------------------------------------------------- cornices, the corner posts hanging from them
    def around(self, orn, z, w0, w1, runs=RUNS):
        out = [ext(orn(b - a - 0.6), w0, w1).transform(_at(f.A, a + 0.3, z)) for f, a, b in runs if b - a > 6.5]
        L = 2 * math.radians(BH - 1.5) * RB
        out.append(X.wrap(ext(orn(L).translate((-L / 2, 0)), w0, w1), BC, RB, BA).translate([0, 0, z]))
        return union(out)

    def ring(self, z0, z1, steps, off):
        m = union([slab((P.offset(o, MIT, 4.0) - INN) - off, z0 + a, z0 + b) for a, b, o in steps])
        return m + slab(_sq(2.6) ^ P.offset(-0.6, MIT, 4.0), z0, z1) - slab(_sq(1.38), z0 - 1, z1 + 1)

    def legs(self, p, corners, z0, h, kind):
        """Corner posts: a flat board either way and a round pole on the arris, ringed or notched; every storey its own."""
        d = _legs(p, corners, 1.0, 3.4)
        pole = lambda r: cs_union([circle((x + sx * 0.25, y + sy * 0.25), r, 24) for x, y, sx, sy in corners]) - p
        m = slab(d, z0, z0 + h + 0.05) + slab(pole(1.45), z0, z0 + h + 0.05)
        m = m + slab(_legs(p, corners, 1.5, 3.4), z0, z0 + 2.6) + union([slab(_legs(p, corners, 1.0 + 0.2 * j, 3.4), z0 + h - 1.8 + 0.4 * j, z0 + h + 0.05) for j in (1, 2, 3)])
        if kind == 1:                                            # a pole ringed by threes
            m = m + union([slab(pole(1.75), z0 + z, z0 + z + 0.6) for q in (9.0, 20.0, 31.0) for z in (q, q + 1.2, q + 2.4) if z < h - 3])
        elif kind == 2:                                          # notched all the way up like a climbing pole
            m = m - union([slab(pole(3.0) - pole(1.05) - _legs(p, corners, 1.0, 3.4), z0 + z, z0 + z + 0.6) for z in np.arange(4.2, h - 3.0, 2.4)])
        else:                                                    # swelling and shrinking
            m = m + union([slab(pole(1.45 + 0.16 * (j if j < 3 else 5 - j)), z0 + z + 0.4 * j, z0 + z + 0.4 * (j + 1)) for z in np.arange(4.4, h - 4.0, 4.4) for j in range(6)])
        return m

    def knees(self, prof, runs, z, t=1.8, bay=(), pitch=11.0, eye=None):
        """Solid brackets like the hanging knees under a ship's deck, by twos."""
        br = ext(prof, 0, t)
        if eye:
            br = br - ext(circle(eye, 0.8, 16), -1, 0.4) - ext(circle(eye, 0.8, 16), t - 0.4, 9)
        out = []
        for f, a, b in runs:
            L = b - a
            if L < 6.9:
                continue
            n = max(1, round((L - 5.0) / pitch))
            for c in (np.linspace(a + 4.1, b - 4.1, n + 1) if L > 13 else [(a + b) / 2]):
                for e in ((-1.75, 1.75) if L > 13 else (0.0,)):
                    out.append(br.transform(np.array([[f.n[0], 0, f.u[0], f.p0[0] + f.u[0] * (c + e - t / 2)], [f.n[1], 0, f.u[1], f.p0[1] + f.u[1] * (c + e - t / 2)], [0, 1.0, 0, z]])))
        for az in bay:
            B = tangent(az, RB)
            out.append(br.transform(np.c_[B[:, 2], B[:, 1], -B[:, 0], B[:, 3] + B[:, 0] * t / 2 + np.array([0, 0, z])]))
        return union(out)

    def cornices(self):
        # over the first floor: fiddleheads back to back, redwood between cream; a stepped ledge in gold
        off = (PORCH + LINK).offset(0.3, MIT, 4.0) + KIT.offset(1.9, MIT, 4.0) + CONS.offset(2.2, MIT, 4.0) - P
        gone = slab(off, 0, 400)
        z = S1
        m = self.ring(z, z + 6.2, [(0, 1.2, 1.2), (1.2, 6.2, 0.4)], off)
        m = m + (self.around(lambda L: X.fiddleheads(L, 4.6), z + 1.4, 0.35, 1.2) - gone) + (self.legs(P, CORNERS, ZF, H1, 1) - slab(off, S1 - 0.01, 400))
        self.rise("JOINT-FRIEZE", _main(m), z + 1.2, "Redwood", "Cream", flip=True, group="cornice")
        m = self.ring(z + 6.2, F2, [(0, 0.4, 1.6), (0.4, 1.0, 2.4), (1.0, 1.8, 3.2)], off)
        self.add("JOINT-LEDGE", "Gold", _main(m), P=print_flip(), group="cornice")
        # under the roofs: cones on their sprays; then the knees, the soffit, a cove of wedges
        z = F2 + H2
        no = CS()
        m = self.ring(z, z + 6.8, [(0, 1.2, 1.2), (1.2, 6.8, 0.4)], no)
        m = m + self.around(lambda L: X.conesprays(L, 5.2, 14.2), z + 1.4, 0.35, 1.2) + self.legs(P, CORNERS, F2, H2, 2)
        self.rise("EAVE-FRIEZE", _main(m), z + 1.2, "Redwood", "Cream", flip=True, group="cornice")
        z += 6.8
        m = self.ring(z, ZR, [(0, 1.0, 0.9), (1.0, 1.6, 1.4), (1.6, 3.4, 1.0), (3.4, 4.0, 3.8), (4.0, 4.6, 4.4), (4.6, 5.2, 4.8)], no)
        m = m + self.around(lambda L: X.wedges(L, 1.8, 3.4), z + 1.6, 0.9, 1.9)
        prof = poly([(1.35, -5.0), (2.0, -5.6), (2.9, -5.2), (2.8, -4.0), (2.3, -2.8), (2.9, -1.2), (4.1, 0.6), (4.35, 2.2), (4.35, 3.5), (0.5, 3.5), (0.5, 0.0), (1.35, 0.0)])
        m = m + self.knees(prof.offset(0.25, RND, 2.0, 12).offset(-0.25, RND, 2.0, 12), [r for r in RUNS if r[0] is not NOOK], z, bay=[BA + a + e for a in np.linspace(-104, 104, 6) for e in (-6.0, 6.0)], eye=(2.9, 1.7))
        self.add("EAVE-KNEES", "Cream", _main(m), P=print_flip(), group="cornice")
        self.say("cornices")

    # -------------------------------------------------------------- the roofs
    def roof(self):
        S, N, tt, wl = 1.2, 37, 2.8, 2.0
        front = 5.0
        TC = TOWER.offset(1.35, MIT, 4.0) + _legs(TOWER, TCORN, 2.1, 3.7)
        BAL = rect(35.0, 30.0, 67.0, 46.0)
        def full(h, f):
            return cs_union([hip(h)] + [gable_cs(k, h, f) for k in (1, 2, 3)]) - TC - circle(BC, bay_r(h) + 0.25, 96)
        layers = []
        for k in range(N):
            h, z = S * k, ZR + S * k
            o = full(h, -1.4)
            strips = []
            for g in (1, 2, 3):
                a = gable_cs(g, h, front) - gable_cs(g, h, -1.5) - TC - circle(BC, bay_r(h) + 0.25, 96)
                strips.append((g, a))
            whole = cs_union([o] + [a for _, a in strips])
            if k:
                whole = whole - (X.teeth(whole, 4.4, phase=0.5 * (k % 2)) if k % 7 not in (4, 5) else X.teeth(whole, 3.6, d=0.85, phase=0.5 * (k % 2), point=True))
            for i in range(3):
                h1, z1 = h + 0.4 * i, z + 0.4 * i
                hol = full(h1 + 0.5, -1.4).offset(-wl, MIT, 4.0)
                hol = hol.offset(-0.45, MIT, 4.0).offset(0.45, MIT, 4.0)
                for g, a in strips:
                    G = GABLES[g]
                    w = G["half"] + OV - h1 / G["s"] - tt
                    if w > 0:
                        r = rect(G["c"] - w, 0, G["c"] + w, G["wall"] + 1.4) if G["ax"] == "y" else rect(-99, G["c"] - w, G["wall"] + 1.4, G["c"] + w)
                        hol = hol + r
                c = X.open_(whole - hol, 0.25)
                if k:                                            # nothing starts in the air beside the tower and the round bay's cap
                    c = X.open_(c ^ below.offset(0.6, MIT, 4.0), 0.2)
                below = c
                layers.append(slab(c, z1 - (0.01 if k + i else 0.0), z1 + 0.4))
        m = union(layers) + slab(hip(S * N).offset(-0.9, MIT, 4.0) - hip(S * N).offset(-2.0, MIT, 4.0), ZR + S * N - 0.05, ZR + S * N + 1.0)
        m = m - slab(BAL, 0, ZR + 1.6) - union([slab(circle(BC, bay_r(S * k) + 0.2, 96), ZR + S * k - 0.02, ZR + S * k + S) for k in range(35)])
        # the chimneys stand over square bosses
        self.stacks = [("CHIMNEY-1", -34.0, 106.0, 9.0, 13.0, 184.0), ("CHIMNEY-2", 38.0, 107.0, 9.0, 13.0, 184.0), ("CHIMNEY-3", 26.0, 141.0, 13.0, 9.0, 178.0)]
        for k in (1, 2, 3):                                      # room behind the gables' windows
            s = X.win_gable(k)
            m = m - ext(s["cut"].offset(0.35, MIT, 4.0), -0.9, 9).transform(_at(self.gA(k), 0, GABLES[k]["sill"]))
        for f, (s, u, v) in zip((TWF, Fc((21, 26), (21, 68)), Fc((21, 68), (-21, 68)), Fc((-21, 68), (-21, 26))), TOPS):
            m = m - ext(s["seat"].offset(0.4, MIT, 4.0), -0.1, 3.2).transform(_at(f.A, u, Z3 + v))
        m = m - slab(_sq(1.38), ZR - 1, ZR + 1.8)
        self.rise("ROOF", _main(m), ZR + 1.6, "Cream", "Slate", group="roof")
        self.roofm = m
        self.zd = ZR + S * N
        self.gables(tt)
        self.say("roof")
        self.baycap()
        self.deck()
        self.chimneys()
        self.balcony()

    def gA(self, k):
        """The board of gable ``k``: its back against the roof."""
        g = GABLES[k]
        return wallA((g["c"], g["wall"] + 1.4), (0, -1), ZR + 0.1) if g["ax"] == "y" else wallA((g["wall"] + 1.4, g["c"]), (-1, 0), ZR + 0.1)

    def gables(self, tt):
        for k in (1, 2, 3):
            g = GABLES[k]
            hh = g["half"] + OV - tt - 0.25
            tri = poly([(-hh, 0), (hh, 0), (0, hh * g["s"])])
            if k == 1:                                           # where the round bay's cap leans against it
                out = []
                for h in np.arange(0, 24, 0.4):
                    q = (bay_r(max(0.0, h - 1.2)) + 0.9) ** 2 - (BC[1] - g["wall"] - 1.4) ** 2
                    if q > 0:
                        out.append(rect(-60, h - 0.01, BC[0] - g["c"] + math.sqrt(q), h + 0.41))
                tri = tri - cs_union(out) - rect(23.3, -9, 60, 60)
            s = X.win_gable(k)
            se = s["seat"].offset(0.25, MIT, 4.0).translate((0, g["sill"]))
            m = ext(tri - s["cut"].translate((0, g["sill"])), 0, 1.6)
            inn = tri.offset(-0.3, MIT, 4.0)
            m = m + union([ext((c ^ inn) - se, 1.58, 1.6 + h) for c, h in X.gable_carving(k)])
            self.flat(f"GABLE-{k}", self.gA(k), _main(m), 1.6, "Redwood", "Cream", group="roof")
            self.window(f"gable-{k}", s, _at(self.gA(k), 0, g["sill"], 1.6), group="roof", key="WIN-gable-2" if k == 2 else "WIN-gable")
            b, t = X.barge(k, g["half"] + OV, g["s"])
            if k == 1:
                b = b - rect(22.4, -9, 60, 60)
            A = _at(self.gA(k), 0, -0.1, 6.45)
            if k == 1:
                out = []
                for h in np.arange(0, 24, 0.4):
                    q = (bay_r(max(0.0, h - 1.2)) + 0.9) ** 2 - (BC[1] - g["wall"] + 5.05) ** 2
                    if q > 0:
                        out.append(rect(-60, h - 0.01, BC[0] - g["c"] + math.sqrt(q), h + 0.41))
                b = b - cs_union(out)
                t = t ^ b.offset(-0.1)
            m = ext(b, 0, 1.4) + ext(X.open_(t, 0.2), 1.39, 2.2)
            self.flat(f"BARGEBOARD-{k}", A, _main(m), 1.4, "Cream", "Gold", group="roof")

    def baycap(self):
        out = []
        for k in range(35):
            h = 1.2 * k
            o = circle((0, 0), bay_r(h), 96)
            o = X.roof_course(o, k) if k else o
            for i in range(3):
                r = bay_r(h + 0.4 * i + 0.5) - 2.0
                out.append(slab(o - circle((0, 0), r, 72) if r > 1.2 else o, h + 0.4 * i - (0.01 if k + i else 0.0), h + 0.4 * i + 0.4))
        m = union(out) + slab(circle((0, 0), 1.2, 24), 41.0, 43.8)
        self.rise("BAY-CAP", _main(m).translate([*BC, ZR]), ZR + 1.6, "Cream", "Slate", group="roof")
        f = X.cone_finial(10.0, 2.9) - slab(circle((0, 0), 1.42, 24), -1, 2.0)
        self.add("BAY-FINIAL", "Gold", _main(f).translate([*BC, ZR + 42.0]), group="roof")

    def deck(self):
        """The iron-railed deck on top: planks, a hatch, a railing of spearheads in one with it."""
        h = self.zd - ZR
        o = hip(h - 0.6)
        z = self.zd
        m = slab(o.offset(1.0, MIT, 4.0), z, z + 0.8) + slab(o.offset(1.6, MIT, 4.0), z + 0.8, z + 2.0)
        m = m - slab(hip(h).offset(-0.75, MIT, 4.0) - hip(h).offset(-2.15, MIT, 4.0), z - 1, z + 1.2)
        m = m - slab(cs_union([rect(x - 0.22, 0, x + 0.22, 200) for x in np.arange(-22, 28, 2.6)]) ^ o.offset(-1.6, MIT, 4.0), z + 1.6, z + 9)
        r = o.offset(0.4, MIT, 4.0)
        self.rail(m, r, z + 1.9, 9.6, "DECK", "Slate", hatch=(8.0, 107.0))

    def rail(self, m, r, z, h, name, colour, hatch=None):
        b = r.bounds()
        w = slab(r - r.offset(-1.2, MIT, 4.0), z, z + h) + slab(r.offset(0.25, MIT, 4.0) - r.offset(-1.45, MIT, 4.0), z, z + 1.0) + slab(r.offset(0.25, MIT, 4.0) - r.offset(-1.45, MIT, 4.0), z + h - 1.0, z + h)
        cut = []
        for f in (Fc((b[0], b[1]), (b[2], b[1])), Fc((b[2], b[1]), (b[2], b[3])), Fc((b[2], b[3]), (b[0], b[3])), Fc((b[0], b[3]), (b[0], b[1]))):
            nb = max(2, round(f.L / 13.0))
            for j in range(nb):
                c = X.rep(lambda q: X.petal((0, 1.5), 90, h - 2.9, 2.2).offset(0.1), f.L / nb - 3.2, h, 3.1).translate((j * f.L / nb + 1.6, 0))
                cut.append(ext(c, -3, 3).transform(_at(f.A, 0, z)))
        w = w - union(cut)
        for f in (Fc((b[0], b[1]), (b[2], b[1])), Fc((b[2], b[1]), (b[2], b[3])), Fc((b[2], b[3]), (b[0], b[3])), Fc((b[0], b[3]), (b[0], b[1]))):
            nb = max(2, round(f.L / 13.0))
            for j in range(nb):
                p = f.p0 + f.u * f.L * j / nb - f.n * 0.6
                w = w + box((p[0] - 1.1, p[1] - 1.1, z), (p[0] + 1.1, p[1] + 1.1, z + h + 0.6)) + M.sphere(1.25, 14).translate([p[0], p[1], z + h + 1.4])
        m = m + w
        if hatch:
            x, y = hatch
            m = m + box((x - 5, y - 4, z - 0.4), (x + 5, y + 4, z + 2.6)) + M.hull_points([(x + a * 5.6, y + b_ * 4.6, z + 2.6 + v) for a in (-1, 1) for b_ in (-1, 1) for v in (0, 0.8)] + [(x - 3.4, y, z + 5.0), (x + 3.4, y, z + 5.0)])
        self.add(name, colour, _main(m), group="roof")

    def chimneys(self):
        cav = lambda x, y, w, d, z0, z1: box((x - w / 2, y - d / 2, z0), (x + w / 2, y + d / 2, z1))
        solid = self.roofm + union([M.hull_points([(x, y, z) for z, q in ((ZR, 0.0), (self.zd, 44.4)) for x in (-62 - OV + q / 1.05, 66 + OV - q / 1.05) for y in (54 - OV + q / 1.05, 160 + OV - q / 1.05)])])
        for n, x, y, w, d, zt in self.stacks:
            z0 = 132.0
            c = X.chimney(w, d, zt - z0).translate([x, y, z0]) - solid.translate([0, 0, 0.12]) - solid
            zl = c.bounding_box()[2] + 2.4                       # its foot, cut to the slope, is plain
            c = c - box((x - 20, y - 20, 0), (x + 20, y + 20, zl)) + (box((x - w / 2 + 0.25, y - d / 2 + 0.25, z0), (x + w / 2 - 0.25, y + d / 2 - 0.25, zl + 0.05)) - solid.translate([0, 0, 0.12]) - solid)
            self.add(n, "Redwood", _main(c), P=print_flip(), group="roof", key=n)

    def balcony(self):
        """Over the square bay: a floor and a railing in one."""
        o = SBAY.offset(4.0, MIT, 4.0) ^ rect(0, 0, 100, 43.5)
        m = slab(o, ZR, ZR + 1.4)
        r = SBAY.offset(2.6, MIT, 4.0)
        z = ZR + 1.3
        q = (r - r.offset(-1.2, MIT, 4.0)) ^ rect(0, 0, 100, 43.4)
        w = slab(q, z, z + 5.2) + slab((r.offset(0.4, MIT, 4.0) - r.offset(-1.6, MIT, 4.0)) ^ rect(0, 0, 100, 43.4), z + 4.4, z + 5.4)
        b = r.bounds()
        c = X.rep(lambda q_: circle((0, 2.5), 1.2, 24) + X.both(X.petal((q_ / 2, 1.0), 90, 3.0, 1.2)), b[2] - b[0] - 4.4, 9, 5.1).translate((b[0] + 2.2, 0))
        w = w - ext(c, -90, 90).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 30], [0, 1.0, 0, z]]))
        for x in (b[0] + 0.6, b[2] - 0.6):
            for y in (b[1] + 0.6, 42.2):
                w = w + box((x - 1.3, y - 1.2, z), (x + 1.3, y + 1.2, z + 6.0)) + M.cylinder(0.9, 1.7, 0.9, 20).translate([x, y, z + 5.9])
        self.add("BALCONY", "Cream", _main(m + w), group="roof")

    # -------------------------------------------------------------- the tower
    def tower(self):
        h = ZT - Z3
        o = TOWER
        m = slab(o - o.offset(-T, MIT, 4.0), Z3, ZT) + slab(_sq(2.3, TPINS) ^ o.offset(-0.6, MIT, 4.0), Z3, ZT)
        m = m + union([slab(o.offset(d, MIT, 4.0) - o.offset(-0.3, MIT, 4.0), Z3 + a, Z3 + b) for a, b, d in X.SKIN[3](0.0, h)])
        fc = [Fc((-21, 26), (21, 26)), Fc((21, 26), (21, 68)), Fc((21, 68), (-21, 68)), Fc((-21, 68), (-21, 26))]
        tooth = cs_union([poly([(u - 0.85, 3.0 * k - 0.01), (u + 0.85, 3.0 * k - 0.01), (u, 3.0 * k + 0.85)]) for k in range(1, 15) for u in np.arange(0.9 + 0.95 * (k % 2), 42, 1.9)])
        m = m - union([ext(tooth, 0.14, 2).transform(_at(f.A, 0, Z3)) for f in fc]) - slab(_legs(o, TCORN, 1.6, 3.55), Z3 - 1, ZT + 1)
        cut = []
        for i, (f, (s, u, v)) in enumerate(zip(fc, TOPS)):
            A = _at(f.A, u, Z3 + v)
            assert s["seat"].bounds()[3] + v < h, (i, s["seat"].bounds()[3] + v)
            cut += [ext(s["cut"], -9.0, 3.0).transform(A), ext(s["seat"].offset(0.25, MIT, 4.0), 0.0, 3.0).transform(A)]
            self.window(("tower-front", "tower-right", "tower-rear", "tower-left")[i], s, A, group="tower", key=("WIN-tower-front", "WIN-tower-side", "WIN-tower-rear", "WIN-tower-side")[i])
        m = m - union(cut) - slab(_sq(1.38, TPINS), Z3 - 1, Z3 + 1.8) + slab(_sq(1.2, TPINS), ZT - 0.05, ZB + 1.6)
        self.add("TOWER-ROOM", "Deep", _main(m), group="tower")
        runs = [(f, 0, 42) for f in fc]
        rg = lambda z0, z1, st, c=o: union([slab(c.offset(q, MIT, 4.0) - o.offset(-T, MIT, 4.0), z0 + a, z0 + b) for a, b, q in st]) + slab(_sq(2.6, TPINS), z0, z1) - slab(_sq(1.38, TPINS), z0 - 1, z1 + 1)
        z = ZT
        m = rg(z, z + 5.0, [(0, 1.0, 1.2), (1.0, 5.0, 0.4)])
        m = m + union([ext(X.sawteeth(41.4, 3.8), 0.35, 1.2).transform(_at(f.A, 0.3, z + 1.1)) for f in fc]) + self.legs(o, TCORN, Z3, h, 3)
        self.rise("TOWER-FRIEZE", _main(m), z + 1.0, "Redwood", "Cream", flip=True, group="tower")
        m = rg(z + 5.0, ZB, [(0, 0.8, 1.6), (0.8, 1.4, 4.2), (1.4, 2.2, 4.8), (2.2, 3.0, 5.2)]) + slab(o.offset(-T + 0.1, MIT, 4.0) - _sq(1.38, TPINS), ZB - 1.4, ZB)
        prof = poly([(1.4, -3.4), (2.2, -3.8), (2.9, -3.0), (2.7, -2.0), (3.6, -0.4), (4.6, 0.9), (4.6, 1.5), (0.5, 1.5), (0.5, 0.0), (1.4, 0.0)])
        m = m + self.knees(prof, runs, z + 5.0, 1.8, pitch=9.0)
        self.add("TOWER-FLOOR", "Gold", _main(m), P=print_flip(), group="tower")
        self.belvedere(fc)
        self.bell()
        self.say("tower")

    def belvedere(self, fc):
        """Open to the weather: a carved parapet, three arches to a side between turned posts."""
        o = TOWER.offset(-0.8, MIT, 4.0)
        h = ZBT - ZB
        z = ZB
        pz = 7.0
        g = [Fc(f.p0 + f.u * 0.8 - f.n * 0.8, f.p1 - f.u * 0.8 - f.n * 0.8) for f in fc]
        L = g[0].L
        w, n = 8.8, 3
        xs = [L / 2 + (w + 2.3) * i for i in (-1, 0, 1)]
        t = 2.4
        ring = o - o.offset(-t, MIT, 4.0)
        m = slab(ring, z, z + h)
        arch = cs_union([rect(x - w / 2, pz + 0.8, x + w / 2, 18.4) + X.oval(w / 2, 5.4, (x, 18.4), 40) for x in xs])
        m = m - union([ext(arch, -t - 1, 3).transform(_at(f.A, 0, z)) for f in g])
        ps = revolve([(0, 0), (1.35, 0), (1.35, 0.9), (0.95, 1.5), (1.3, 4.6), (1.0, 8.2), (1.35, 8.8), (1.35, 9.7), (0, 9.7)], 20)
        rel, bars = [], []
        for f in g:
            # posts: square cores turned round
            for i in range(4):
                x = L / 2 + (w + 2.3) * (i - 1.5)
                if i in (1, 2):
                    p = f.p0 + f.u * x - f.n * 1.2
                    m = m - box((p[0] - 1.7, p[1] - 1.7, z + pz + 0.8), (p[0] + 1.7, p[1] + 1.7, z + 17.6)) + M.cylinder(10.2, 1.3, 1.3, 20).translate([p[0], p[1], z + pz + 0.7]) + ps.translate([p[0], p[1], z + pz + 0.6]) + slab(circle(tuple(p), 1.75, 20), z + pz + 0.7, z + pz + 1.5)
            A = _at(f.A, 0, z)
            rel.append(ext(rect(-0.3, pz - 0.4, L + 0.3, pz + 0.1), -0.3, 0.45).transform(A) + ext(rect(-0.5, pz, L + 0.5, pz + 1.0), -0.3, 0.9).transform(A) + ext(rect(-0.3, 0, L + 0.3, 1.2), -0.3, 0.6).transform(A))
            for i, x in enumerate(xs):
                c = X.trillium((x, 4.0), 2.9, 0, False) if i != 1 else X.bear((x, 4.1), 5.4)[0][0]
                fr = rect(x - w / 2 - 0.2, 1.7, x + w / 2 + 0.2, 6.5)
                rel.append(ext((fr - fr.offset(-0.7, MIT, 4.0)) + c ^ rect(0, 1.6, L, 6.6), -0.3, 0.6).transform(A))
                rel.append(ext((X.grow(rect(x - w / 2, pz + 1, x + w / 2, 18.4) + X.oval(w / 2, 5.4, (x, 18.4), 40), 1.0, 24) - arch) ^ rect(-9, 17.6, 99, 99), -0.3, 0.6).transform(A))
            for x in ((xs[0] + xs[1]) / 2, (xs[1] + xs[2]) / 2):
                rel.append(ext(circle((x, 24.6), 1.5, 20), -0.3, 1.0).transform(A))
        m = m + union(rel) + slab(_sq(2.3, TPINS) ^ o, z, z + pz) - slab(_sq(1.38, TPINS), z - 1, z + 1.8)
        self.rise("BELVEDERE", _main(m), z + pz, "Light", "Cream", group="top")
        # its cornice: wedges and a cove of log ends
        zz = ZBT
        k = o.offset(-t, MIT, 4.0)
        m = union([slab(o.offset(q, MIT, 4.0) - k, zz + a, zz + b) for a, b, q in [(0, 0.8, 1.4), (0.8, 3.4, 0.4), (3.4, 4.2, 1.4), (4.2, 5.0, 2.4), (5.0, 5.8, 3.6), (5.8, 6.6, 4.8), (6.6, 8.0, 5.6)]])
        for f in g:
            m = m + ext(X.wedges(L, 2.4, 3.8), 0.35, 1.2).transform(_at(f.A, 0, zz + 0.9))
            c = X.rep(lambda q: circle((0, 1.35), 1.3, 22), L + 4.0, 2.7, 3.4).translate((-2.0, 0))
            m = m + ext(c, 0.3, 3.9).transform(_at(f.A, 0, zz + 3.5))
        self.add("BELVEDERE-CORNICE", "Cream", _main(m), P=print_flip(), group="top")

    def bell(self):
        """The bell: slates with bands of pointed ones, rolled ribs on its corners, a tall hooded light in every face."""
        cx, cy = 0.0, 47.0
        sq = lambda r: rect(-r, -r, r, r)
        out = []
        fr = 23.5                                                # the plane the lights stand in
        dw = 6.0
        N = 46
        for k in range(N):
            h = 1.2 * k
            o = sq(bell_r(h))
            if k:
                o = o - (X.teeth(o, 3.6, phase=0.5 * (k % 2)) if k % 7 not in (4, 5) else X.teeth(o, 3.0, d=0.85, phase=0.5 * (k % 2), point=True))
                r = bell_r(h)
                o = o + cs_union([circle((sx * (r - 0.5), sy * (r - 0.5)), 1.45, 20) for sx in (-1, 1) for sy in (-1, 1)])
            half = dw if h < 18.6 else dw - (h - 18.6) / 1.35
            if h > 3.4 and half > 0.4:
                o = o + rect(-half, -fr, half, fr) + rect(-fr, -half, fr, half)
            for i in range(3):
                r = bell_r(h + 0.4 * i + 0.5) - 2.0
                out.append(slab(o - sq(r) if r > 2.6 else o, h + 0.4 * i - (0.01 if k + i else 0.0), h + 0.4 * i + 0.4))
        zt = 1.2 * N
        m = union(out) + slab(circle((0, 0), 1.7, 24), zt - 0.1, zt + 2.0)
        put = lambda q: q.translate([cx, cy, ZC])
        # in two at the belt of pointed slates, so that belt is redwood
        zs = 30.0
        lap = sq(bell_r(zs) - 2.2) - sq(bell_r(zs) - 3.8)
        up, lo = _main(m).split_by_plane([0.0, 0.0, 1.0], zs)
        step = union([slab(sq(bell_r(zs - 3.6 + 0.4 * i) - 1.8) - sq(max(bell_r(zs - 3.6 + 0.4 * i) - 2.0 - 0.4 * (i + 1), bell_r(zs) - 3.8)), zs - 3.6 + 0.4 * i, zs - 3.2 + 0.4 * i) for i in range(9)])
        lo = lo + (step - slab(sq(bell_r(zs) - 3.8), 0, 99)) + slab(lap, zs - 1.0, zs + 1.4)
        up = up - slab(sq(bell_r(zs) - 2.05), zs - 1, zs + 1.6)
        self.rise("BELL-SKIRT", put(_main(lo)), ZC + 1.6, "Cream", "Slate", group="top")
        self.rise("BELL", put(_main(up)), ZC + zs + 2.4, "Redwood", "Slate", group="top")
        f = X.capstan_finial(1.0, 9.0) - slab(circle((0, 0), 1.92, 24), -1, 2.2)
        self.add("BELL-FINIAL", "Gold", put(_main(f).translate([0, 0, zt])), group="top")
        s, sh = X.hooded_light(10.4, 15.4)
        for i, n in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
            A = wallA((cx + n[0] * fr, cy + n[1] * fr), n, ZC + 4.9)
            self.flat(f"BELL-LIGHT-{i + 1}", A, s, 0.8, "Slate", "Cream", group="top", key="BELL-LIGHT")

    # -------------------------------------------------------------- the porch
    def porch(self):
        """Flat arches across the front and round the corner: roof, beam, arches and posts in one, on a planked floor."""
        G, ztop, zb, zc = ZF, PZ, 54.4, 59.2
        FR = [(-32, 14), (-17, 14), (17, 14), (33.5, 14), (50, 14), (66.5, 14), (82, 14)]
        SD = [(82, 30), (82, 48), (82, 66), (82, 85)]
        self.posts = FR + SD + [(-32, 29.4)]
        runs = [(FR[0], FR[-1], [p[0] + 32 for p in FR], 34.0), (FR[-1], SD[-1], [0] + [p[1] - 14 for p in SD], 0), ((-32, 34), FR[0], [4.6, 20], 0)]
        # the roof: tin laid in pans, a stepped eave
        ro = lambda d: PORCH.offset(0.02, MIT, 4.0) - P.offset(0.3, MIT, 4.0) + (PORCH.offset(d, MIT, 4.0) - P.offset(3.6, MIT, 4.0) ^ rect(-99, 0, 99, 90.0))
        m = slab(ro(3.4), 60.8, ztop) + slab(ro(3.0), 60.2, 60.81) + slab(ro(2.4), zc, 60.21)
        seams = cs_union([rect(x - 0.25, 0, x + 0.25, 99) for x in np.arange(-34.6, 90, 6.2)]) ^ ro(3.4).offset(-1.0, MIT, 4.0)
        m = m - slab(seams, ztop - 0.4, ztop + 1)
        line = lambda a, b, w: rect(min(a[0], b[0]) - w, min(a[1], b[1]) - w, max(a[0], b[0]) + w, max(a[1], b[1]) + w)
        ends = [((-32, 14), (-32, 33.8)), ((74.3, 85), (82, 85))]
        path = cs_union([line(a, b, 1.7) for a, b, *_ in runs] + [line(a, b, 1.7) for a, b in ends]) - P.offset(0.3, MIT, 4.0)
        m = m + slab(path, zb, zc + 0.1) + slab(path.offset(0.5, MIT, 4.0) - P.offset(0.3, MIT, 4.0), zb, zb + 0.7)
        for a, b, st, wide in runs:
            f = Fc(a, b)
            A = _at(f.A, 0, zb)
            m = m + (ext(X.garland(f.L, st, 3.9), 1.6, 2.3).transform(_at(f.A, 0, zb + 0.7)) - slab(P.offset(0.3, MIT, 4.0), 0, 99))
            for s, e in zip(st[:-1], st[1:]):
                L = e - s
                b_, c = X.spandrel(L, *((8.8, 1.9, 5.2) if L < 24 else (10.4, 2.2, 11.0)))
                m = m + (ext(b_, -0.8, 0.8) + ext(c, 0.7, 1.4)).transform(_at(f.A, s, zb + 0.02))
        b_, c = X.spandrel(7.3, 5.0, 1.9, 2.3)
        m = m + (ext(b_, -0.8, 0.8)).transform(_at(Fc((82, 85), (74.7, 85)).A, 0, zb + 0.02))
        ps = X.post(zb + 0.1 - G)
        m = m + union([ps.translate([x, y, G]) for x, y in self.posts])
        self.rise("PORCH-ROOF", _main(m), 60.8, "Slate", "Cream", flip=True, group="porch")
        # the floor: boards on a stone skirt
        W0 = P.offset(1.65, MIT, 4.0)
        stair = rect(-14.3, 0, 14.3, 21.0)
        fl = PORCH - W0 - stair
        sk = fl.offset(-0.9, MIT, 4.0)
        d = slab(fl, 12.4, G) + slab(sk, 11.6, 12.41) + self.stones(sk, sk.offset(-2.6, MIT, 4.0), 1.6, 11.61)
        d = d + slab(cs_union([rect(x - 0.8, 0, x + 0.8, 60) for x in (24.6, 42, 58)] + [rect(60, y - 0.8, 99, y + 0.8) for y in (30, 50, 68)]) ^ sk, 6.0, 11.7)
        gaps = cs_union([rect(x - 0.25, 0, x + 0.25, 45.4) for x in np.arange(-32.4, 74, 2.6)] + [rect(74.4, y - 0.25, 99, y + 0.25) for y in np.arange(46.8, 87, 2.6)]) ^ fl.offset(-1.3, MIT, 4.0)
        feet = []
        g0, g1 = 2.65, 3.0
        self.rails = []
        for a, b, st, wide in runs:
            f = Fc(a, b)
            for s, e in zip(st[:-1], st[1:]):
                if e - s > 24:
                    continue
                u0, L = s + g0 + 0.1, e - s - 2 * g0 - 0.2
                A = _at(f.A, u0, G)
                rl, bd = X.rail(L)
                ft = rect(0, -0.8, 3.0, 1.4) + rect(L - 3.0, -0.8, L, 1.4)
                feet.append(ext(ft.offset(0.15, MIT, 4.0), -1.25, 1.25).transform(A))
                n = f"RAIL-{len(self.rails) + 1}"
                self.flat(n, _at(A, 0, 0, -1.1), _main(ext(bd + ft, 0, 1.2) + ext(rl + rect(0, 0.8, 1.2, 10) + rect(L - 1.2, 0.8, L, 10) + ft, 1.19, 2.2)), 1.2, "Redwood", "Cream", group="porch", key=f"RAIL-{L:.1f}")
                self.rails.append(n)
        pk = cs_union([rect(x - 1.2, y - 1.2, x + 1.2, y + 1.2) for x, y in self.posts])
        d = d - slab(gaps, G - 0.6, G + 1) - union(feet) - slab(pk, G - 1.6, G + 1)
        self.rise("PORCH-FLOOR", _main(d), 12.4, "Planks", "Stone", flip=True, group="porch")
        # the way in: six steps between cheeks with a cone on either
        st = union([slab(rect(-13.0, 7.2 + 2.25 * i, 13.0, 20.8) + rect(-14.0, max(12.2, 7.2 + 2.25 * i), 14.0, 20.8), 1.6 + 2.07 * i, 1.6 + 2.07 * (i + 1) + (0.01 if i < 5 else -0.02)) for i in range(6)])
        for sx in (-1, 1):
            c = rect(min(sx * 12.4, sx * 17.8), 5.8, max(sx * 12.4, sx * 17.8), 11.1)
            st = st + slab(c, 1.6, 10.4) + slab(c.offset(0.4, MIT, 4.0), 10.4, 11.0) + slab(c.offset(0.7, MIT, 4.0), 11.0, 12.0)
            f = X.cone_finial(9.0, 2.3).translate([0, 0, 0.9]) + slab(rect(-2.7, -2.7, 2.7, 2.7), 0, 1.0)
            self.add(f"NEWEL-{1 if sx < 0 else 2}", "Gold", _main(f).translate([sx * 15.1, 8.45, 12.0]), group="porch", key="NEWEL")
        self.add("STEPS-FRONT", "Stone", _main(st), group="porch")
        # a pediment over it, against the tower
        hw, ph = 14.6, 10.6
        cour = []
        for k in range(9):
            h = 1.2 * k
            a = hw - h * hw / ph
            if a > 0.7:
                o = rect(-a, 10.6, a, 24.9)
                cour.append(slab(o - X.teeth(o, 3.4, phase=0.5 * (k % 2)) if k else o, h - (0.01 if k else 0.0), min(h + 1.2, ph)))
        self.add("PEDIMENT-ROOF", "Slate", _main(union(cour).translate([0, 0, PZ])), group="porch")
        tri = poly([(-hw - 1.3, 0), (hw + 1.3, 0), (hw + 1.3, 0.8), (0, ph + 1.6), (-hw - 1.3, 0.8)])
        rim = tri - tri.offset(-1.5, MIT, 4.0)
        fr = X.both(X.frond([(3.8, 3.1), (7.6, 2.75), (11.4, 2.3)], 2.5, 1.7, 0.45, lean=42, taper=0.5))
        self.flat("PEDIMENT", _at(wallA((0, 10.45), (0, -1), PZ), 0, 0), _main(ext(tri, 0, 1.2) + ext(rim, 1.19, 2.2) + union([ext(q ^ tri, 1.19, 1.2 + h) for q, h in X.bear((0, 4.7), 6.2)]) + ext(fr, 1.19, 2.0)), 1.2, "Redwood", "Cream", group="porch")
        self.say("porch")

    def stones(self, o, hole, z0, z1, h=2.9, cap=None):
        """Laid stone: courses with sunk beds and staggered joints."""
        n = max(1, round((z1 - z0) / h))
        q = (z1 - z0) / n
        out = []
        for i in range(n):
            a = z0 + q * i
            c = o - X.teeth(o, 6.4 + 1.1 * (i % 2), 0.5, 0.45, 0.5 * (i % 2))
            if i:
                out.append(slab(o.offset(-0.4, MIT, 4.0) - hole, a - 0.01, a + 0.41))
            out.append(slab(c - hole, a + (0.4 if i else 0), a + q + 0.01))
        return union(out)

    # -------------------------------------------------------------- the carriage porch
    def carriage(self):
        zb, zc = 54.4, 59.2
        K = [(80.5, 95.0), (115.0, 95.0), (80.5, 129.0), (115.0, 129.0)]
        W0 = P.offset(0.3, MIT, 4.0)
        ro = lambda d: (LINK - W0) ^ rect(0, 90.4 + d, 120 - d, 134 - d)
        m = slab(ro(0.0), 60.8, PZ) + slab(ro(0.4), 60.2, 60.81) + slab(ro(1.0), zc, 60.21)
        m = m - slab(cs_union([rect(0, y - 0.25, 199, y + 0.25) for y in np.arange(95.6, 132, 6.2)]) ^ ro(1.4) ^ rect(68, 0, 199, 199), PZ - 0.4, PZ + 1)
        ln = lambda a, b, w: rect(min(a[0], b[0]) - w, min(a[1], b[1]) - w, max(a[0], b[0]) + w, max(a[1], b[1]) + w)
        path = cs_union([ln((60, 95), K[1], 1.9), ln((60, 129), K[3], 1.9), ln(K[1], K[3], 1.9), ln(K[0], K[2], 1.9)]) - W0
        m = m + slab(path, zb, zc + 0.1) + slab(path.offset(0.5, MIT, 4.0) - W0, zb, zb + 0.7)
        for a, b in ((K[0], K[1]), (K[3], K[2]), (K[1], K[3])):
            f = Fc(a, b)
            L = f.L
            t = np.linspace(0, math.pi, 41)
            op = poly(np.vstack([[(3.0, -30)], np.c_[L / 2 - (L / 2 - 3.0) * np.cos(t), -14.0 + 11.6 * np.sin(t)], [(L - 3.0, -30)]]))
            bd = rect(0, -13.6, L, 0.05) - op
            edge = (X.grow(op, 1.25, 24) - op) ^ bd
            nt = cs_union([poly([(L / 2, -14.0), (L / 2 + 40 * math.cos(q) - 0.0, -14.0 + 40 * math.sin(q)), (L / 2 + 40 * math.cos(q + 0.022), -14.0 + 40 * math.sin(q + 0.022))]) for q in np.linspace(0.16, math.pi - 0.18, 25)])
            cf = X.both(X.trillium((-L / 2 + 5.4, -3.1), 2.7, 0, False)).translate((L / 2, 0))
            med = circle((L / 2, 1.3), 3.9, 40)
            A = _at(f.A, 0, zb + 0.02)
            m = m + (ext(bd, -0.9, 0.9) + ext(edge - nt, 0.8, 1.6) + ext(cf ^ bd, 0.8, 1.6) + ext(med, 0.0, 2.6) + ext(X.bear((L / 2, 1.3), 5.8)[0][0], 2.5, 3.2)).transform(A)
            fr = X.frond([(5.0, 2.3), (9.0, 2.5), (L / 2 - 4.6, 2.4)], 3.2, 1.7, 0.45, lean=42, taper=0.4)
            m = m + ext(fr + X.mir(fr).translate((L, 0)), 1.8, 2.5).transform(A)
        H0 = 18.0
        rc = X.rope_column(25.6, 2.75)
        for x, y in K:
            c = box((-3.0, -3.0, 0), (3.0, 3.0, 2.0)) + revolve([(0, 1.9), (3.0, 1.9), (3.3, 2.7), (3.0, 3.5), (2.6, 4.2), (2.6, 4.8), (0, 4.8)], 32) + rc.translate([0, 0, 4.6])
            c = c + revolve([(0, 30.0), (2.6, 30.0), (2.9, 30.6), (2.9, 31.2), (2.4, 31.9), (2.4, 32.5), (3.0, 33.2), (3.0, 33.9), (0, 33.9)], 32) + box((-3.1, -3.1, 33.8), (3.1, 3.1, zb - H0 + 0.1)) + box((-1.2, -1.2, -1.6), (1.2, 1.2, 0.5))
            m = m + c.translate([x, y, H0])
        self.rise("CARRIAGE-ROOF", _main(m), 60.8, "Slate", "Cream", flip=True, group="porch")
        for i, (x, y) in enumerate(K):
            q = rect(x - 3.7, y - 3.7, x + 3.7, y + 3.7)
            p = slab(q.offset(0.4, MIT, 4.0), 1.6, 4.0) + slab(q, 3.9, 15.6) + slab(q.offset(0.3, MIT, 4.0), 15.4, 15.9) + slab(q.offset(0.6, MIT, 4.0), 15.9, 17.0) + slab(q.offset(0.1, MIT, 4.0), 16.9, H0)
            for f in range(4):
                a = math.radians(90 * f)
                pn = rect(-2.4, 5.4, 2.4, 14.2)
                p = p - ext(pn, -0.5, 2).transform(wallA((x + 3.7 * math.cos(a), y + 3.7 * math.sin(a)), (math.cos(a), math.sin(a)), 0)) + ext(X.cone((0, 9.8), 6.6, 4.2, 0, False), -0.55, 0.0).transform(wallA((x + 3.7 * math.cos(a), y + 3.7 * math.sin(a)), (math.cos(a), math.sin(a)), 0))
            p = p - slab(rect(x - 1.38, y - 1.38, x + 1.38, y + 1.38), H0 - 1.8, H0 + 1)
            self.add(f"PEDESTAL-{i + 1}", "Stone", _main(p), group="porch", key="PEDESTAL")
        # the landing by the side door
        st = union([slab(rect(67.75, 103.0, 84.6 - 2.05 * i, 119.0), 1.6 + 2.07 * i, 1.6 + 2.07 * (i + 1) + (0.01 if i < 5 else -0.02)) for i in range(6)])
        for y in (101.2, 119.0):
            st = st + slab(rect(67.75, y, 79.0, y + 1.8 + 0.0), 1.6, 12.6) + slab(rect(67.75, y - 0.3, 79.3, y + 2.1), 12.59, 13.98)
        self.add("STEPS-SIDE", "Stone", _main(st), group="porch")
        r = rect(68.4, 92.2, 118.2, 132.2)
        base = slab(r.offset(0.5, MIT, 4.0) - r.offset(-2.0, MIT, 4.0), PZ, PZ + 0.9)
        self.rail(base, r, PZ + 0.8, 7.0, "CARRIAGE-RAIL", "Cream")
        self.say("carriage porch")

    # -------------------------------------------------------------- the kitchen wing
    def kitchen(self):
        KP = [(-34 + 4.4, 164.6), (36 - 4.4, 164.6), (-34 + 4.4, 210 - 4.4), (36 - 4.4, 210 - 4.4)]
        self.kp = KP
        o = KIT
        inn = o.offset(-T, MIT, 4.0)
        cor = [(-34, 210, -1, 1), (36, 210, 1, 1)]
        house = P.offset(0.2, MIT, 4.0)
        m = slab(o - inn, ZF, KE) + slab(_sq(2.3, KP) ^ o.offset(-0.6, MIT, 4.0), ZF, KE)
        skin = union([slab(o.offset(d, MIT, 4.0) - o.offset(-0.3, MIT, 4.0), ZF + a, ZF + b) for a, b, d in X.SKIN[4](0.0, KE - ZF) if d > 0])
        st = union([slab(o.offset(0.25 + 0.3 * j, MIT, 4.0) - inn, KZ - 2.4 + 0.4 * j, KZ) for j in range(4)])
        cut_ = slab(rect(-60, 150, 60, 161.4) + (o.offset(3, MIT, 4.0) ^ rect(-60, 150, 60, 161.4)), 0, 200)
        m = m + (skin + st - slab(_legs(o, cor, 1.6, 3.55), KZ, 200) - cut_ + (slab(o - inn, ZF, KE) ^ cut_))
        W_, R_, E_ = Fc((-34, 210), (-34, 160)), Fc((36, 210), (-34, 210)), Fc((36, 160), (36, 210))
        w = X.win_kitchen()
        sb = w["seat"].bounds()
        ops = [(W_, 11.0, 0, "w1"), (W_, 34.0, 0, "w2"), (W_, 11.0, 1, "w3"), (W_, 34.0, 1, "w4"), (R_, 13.0, 0, "r1"), (R_, 57.0, 0, "r2"), (R_, 13.0, 1, "r3"), (R_, 35.0, 1, "r4"), (R_, 57.0, 1, "r5"), (E_, 38.0, 0, "e1"), (E_, 16.0, 0, "e2"), (E_, 38.0, 1, "e3"), (E_, 16.0, 1, "e4")]
        cut = []
        d = X.door_kitchen()
        self.kops = []
        for f, u, k, n in ops:
            z = (ZF + 8.4) if k == 0 else (KZ + 5.6)
            assert z + sb[3] < (KZ - 2.4 if k == 0 else KE) + 0.05 and z + sb[1] > (ZF if k == 0 else KZ), (n, z + sb[1], z + sb[3])
            A = _at(f.A, u, z)
            cut += [ext(w["cut"], -9, 3).transform(A), ext(w["seat"].offset(0.25, MIT, 4.0), 0, 3).transform(A)]
            self.window("kitchen-" + n, w, A, key="WIN-kitchen")
        A = _at(R_.A, 35.0, ZF)
        cut += [ext(d["cut"], -9, 3).transform(A), ext(d["seat"].offset(0.25, MIT, 4.0), 0, 3).transform(A)]
        self.door("kitchen", d, A)
        m = m - union(cut) - slab(_sq(1.38, KP), ZF - 1, ZF + 1.8) + slab(_sq(1.2, KP), KE - 0.05, KR + 1.6)
        self.rise("KITCHEN-WALLS", _main(m), KZ, "Deep", "Light", group="kitchen")
        inn2 = o.offset(-T, MIT, 4.0)
        rg = lambda z0, z1, st: union([slab(o.offset(q, MIT, 4.0) - inn2 - house, z0 + a, z0 + b) for a, b, q in st]) + slab(_sq(2.6, KP) ^ o.offset(-0.6, MIT, 4.0), z0, z1) - slab(_sq(1.38, KP), z0 - 1, z1 + 1)
        m = rg(KE, KE + 3.4, [(0, 0.6, 1.0), (0.6, 3.4, 0.4)])
        m = m + union([ext(X.lumber(f.L - 0.6 - e, 2.4), 0.35, 1.2).transform(_at(f.A, 0.3 + s, KE + 0.8)) for f, s, e in ((W_, 0, 2), (R_, 0, 0), (E_, 2, 2))]) + self.legs(o, cor, KZ, KE - KZ, 3)
        self.rise("KITCHEN-FRIEZE", _main(m), KE + 0.6, "Redwood", "Cream", flip=True, group="kitchen")
        m = rg(KE + 3.4, KR, [(0, 0.6, 1.2), (0.6, 1.2, 2.0), (1.2, 1.8, 2.8), (1.8, 2.6, 3.6)])
        self.add("KITCHEN-LEDGE", "Gold", _main(m), P=print_flip(), group="kitchen")
        # its roof
        S, s = 1.2, 0.9
        ho = lambda h: rect(-38 + h / s, max(160.45, 156.2 + h / s), 40 - h / s, 214 - h / s)
        out = []
        self.kn = 21
        for k in range(self.kn):
            c = X.roof_course(ho(S * k), k) if k else ho(0)
            for i in range(3):
                hol = ho(S * k + 0.4 * i + 0.5).offset(-2.0, MIT, 4.0)
                out.append(slab(c - hol if hol.area() > 20 else c, S * k + 0.4 * i - (0.01 if k + i else 0.0), S * k + 0.4 * i + 0.4))
        top = S * self.kn
        t = ho(top)
        b = t.bounds()
        yc = (b[1] + b[3]) / 2
        rg_ = slab(rect(b[0] - 0.6, yc - 1.8, b[2] + 0.6, yc + 1.8), top - 0.3, top + 0.8) + slab(rect(b[0], yc - 1.0, b[2], yc + 1.0), top + 0.7, top + 1.6)
        m = (union(out) + rg_).translate([0, 0, KR]) - slab(_sq(1.38, KP), KR - 1, KR + 1.8)
        roof = _main(m)
        self.rise("KITCHEN-ROOF", roof, KR + 1.6, "Cream", "Slate", group="kitchen")
        sol = roof + union([slab(ho(h).offset(-0.5), KR + h, KR + h + 0.61) for h in np.arange(0.0, top - 1.0, 0.6)])
        c = X.chimney(10.0, 9.0, 34.0).translate([-14.0, yc, 100.0]) - sol
        self.add("CHIMNEY-4", "Redwood", _main(c), P=print_flip(), group="kitchen")
        # the kitchen porch: peeled logs and knees
        x0, x1, y1 = -28.0, 16.0, 223.0
        zt, zb = 45.6, 40.6
        KPO = [(-25.6, 220.6), (-11.2, 220.6), (3.2, 220.6), (13.6, 220.6)]
        eo = lambda d: rect(x0 - d, 211.95, x1 + d, y1 + d)
        m = slab(eo(1.6), zt - 1.2, zt) + slab(eo(1.2), zt - 1.8, zt - 1.19) + slab(eo(0.6), zb + 1.4, zt - 1.79)
        m = m - slab(cs_union([rect(x - 0.25, 212.6, x + 0.25, y1) for x in np.arange(x0 + 3, x1, 5.0)]), zt - 0.4, zt + 1)
        bm = rect(x0 + 0.8, 219.2, x1 - 0.8, 222.0) + rect(x0 + 0.8, 211.95, x0 + 3.6, 222.0) + rect(x1 - 3.6, 211.95, x1 - 0.8, 222.0)
        m = m + slab(bm, zb - 1.6, zb + 1.5)
        lg = [(0, 0), (2.2, 0), (2.2, 1.4), (1.75, 2.0), (1.75, 7.6), (2.05, 8.2), (2.05, 8.8), (1.75, 9.4), (1.7, 15.4), (2.0, 16.0), (2.0, 16.6), (1.7, 17.2), (1.7, zb - ZF - 1.5), (0, zb - ZF - 1.5)]
        ps = revolve(lg, 20) + box((-1.0, -1.0, -1.4), (1.0, 1.0, 0.4))
        kn = poly([(0, -1.0), (1.5, -1.0), (2.4, 2.4), (4.4, 4.4), (7.0, 5.6), (7.0, 7.0), (0, 7.0)])
        for i, (x, y) in enumerate(KPO):
            m = m + ps.translate([x, y, ZF])
            for e in (-1, 1):
                if (i == 0 and e < 0) or (i == 3 and e > 0) or (i == 2 and e > 0) or (i == 3 and e < 0):
                    continue
                m = m + ext(kn if e > 0 else X.mir(kn), -0.8, 0.8).transform(wallA((x, y), (0, -1), zb - 8.5))
        self.rise("KITCHEN-PORCH", _main(m), zt - 1.2, "Slate", "Cream", flip=True, group="porch")
        fl = rect(x0, 211.8, x1, y1)
        sk = fl.offset(-0.8, MIT, 4.0)
        d = slab(fl, 12.4, ZF) + slab(sk, 11.6, 12.41) + self.stones(sk, sk.offset(-2.6, MIT, 4.0), 1.6, 11.61)
        d = d - slab(cs_union([rect(x - 0.25, 213.0, x + 0.25, y1 - 1.3) for x in np.arange(x0 + 2.6, x1 - 1, 2.6)]), ZF - 0.6, ZF + 1) - slab(cs_union([rect(x - 1.2, y - 1.2, x + 1.2, y + 1.2) for x, y in KPO]), ZF - 1.6, ZF + 1)
        d = d - slab(cs_union([rect(x + 2.3, 219.45, x + 12.1, 221.75) for x in (-25.6, -11.2)]), ZF - 0.95, ZF + 1)      # the rails' tongues
        self.rise("KITCHEN-PORCH-FLOOR", _main(d), 12.4, "Planks", "Stone", flip=True, group="porch")
        st = union([slab(rect(16.2, 212.4, 30.0 - 2.2 * i, 221.6), 1.6 + 2.07 * i, 1.6 + 2.07 * (i + 1) - (0.02 if i == 5 else -0.01)) for i in range(6)])
        self.add("STEPS-KITCHEN", "Stone", st, group="porch")
        # a rail along its back, between the logs
        L = 14.4 - 2 * 2.12
        for i, x in enumerate((-25.6, -11.2)):
            n = max(2, round(L / 2.4))
            q = rect(0, 1.6, L, 9.4) + rect(0.4, -0.8, L - 0.4, 1.7) - cs_union([rect(L * (j + 0.5) / n - 0.55, 2.2, L * (j + 0.5) / n + 0.55, 7.8) for j in range(n)])
            self.add(f"KITCHEN-RAIL-{i + 1}", "Cream", ext(q, 0, 2.0).transform(wallA((x + 14.4 - 2.12, 219.6), (0, 1), ZF)), A=wallA((x + 14.4 - 2.12, 219.6), (0, 1), ZF), group="porch", key="KITCHEN-RAIL")
        self.say("kitchen")

    # -------------------------------------------------------------- the conservatory
    def conservatory(self):
        """Stout white ribs, ferns behind the glass, a hipped glass roof under a cage of the same ribs."""
        o = CONS
        z0, z1 = ZF, 46.0
        t = 2.0
        o = o - rect(-74.2, 90, -60, 160)
        inn = o.offset(-t, MIT, 4.0)
        m = slab(o - inn, z0, z1) + slab(o.offset(0.7, MIT, 4.0) - inn - rect(-74.2, 90, -60, 160), z0, z0 + 1.4) + slab(o.offset(0.25, MIT, 4.0) - inn - rect(-74.2, 90, -60, 160), z0 + 1.4, z0 + 4.6)
        for j in range(3):
            m = m + slab(o.offset(0.4 * (j + 1), MIT, 4.0) - inn - rect(-74.2, 90, -60, 160), z1 - 2.6 + 0.4 * j, z1)
        sides = [((-98.0, 107.4), (-74.2, 107.4)), ((-111.0, 115.0), (-98.0, 107.4)), ((-111.0, 131.0), (-111.0, 115.0)), ((-98.0, 138.6), (-111.0, 131.0)), ((-74.2, 138.6), (-98.0, 138.6))]
        ln = [4, 2, 3, 2, 4]
        cut, rel = [], []
        for i, ((a, b), n) in enumerate(zip(sides, ln)):
            f = Fc(a, b)
            L = f.L
            e0, l0, e1, l1 = ((2.0, 1.15, 2.7, 2.25), (2.7, 2.25, 2.0, 1.15), (2.7, 2.25, 2.7, 2.25), (2.0, 1.15, 2.7, 2.25), (2.7, 2.25, 2.0, 1.15))[i]      # ribs and glass clear of the corners
            q = (L - e0 - e1 + 1.6) / n
            w = q - 1.6
            H = z1 - z0
            lights = cs_union([rect(e0 + q * k, 5.6, e0 + q * k + w, H - 6.4 - w * 0.55 + 1.0) + X.oval(w / 2, w * 0.62, (e0 + q * k + w / 2, H - 6.4 - w * 0.55 + 1.0), 32) for k in range(n)])
            tr = rect(-1, 19.6, L + 1, 21.0)
            cut.append(ext(lights - tr, -t - 1, 3).transform(_at(f.A, 0, z0)))
            rel += [ext(rect(e0 + q * k - 1.25, 5.0, e0 + q * k - 0.35, H - 3.2), -0.3, 0.5).transform(_at(f.A, 0, z0)) for k in range(1, n)]
            # glass, and what grows behind it
            g = rect(l0, 0.2, L - l1, H - 0.2)
            pl = []
            m0, m1 = l0 + 0.6, L - l1 - 0.6
            for c, hh in ([(L * 0.30, 19.0), (L * 0.72, 23.0)] if n > 2 else [(L * 0.5, 23.0 if i == 1 else 19.0)]):
                for ang, ll in ((90, hh), (54, hh * 0.80), (126, hh * 0.80)):
                    r = math.radians(ang)
                    pts = [(c + 0.3 * math.cos(r), 5.0), (c + ll * 0.36 * math.cos(r), 5.0 + ll * 0.52 * math.sin(r) + ll * 0.06), (c + ll * 0.64 * math.cos(r), 5.0 + ll * (0.98 if ang == 90 else 0.80) * math.sin(r))]
                    pl.append(X.frond(pts, 4.6, 2.3, 0.6, lean=50))
            gr = (cs_union(pl) + rect(m0, 1.0, m1, 6.6)) ^ rect(m0, 0.8, m1, H - 1.0)
            gr = X.open_(gr, 0.24)
            A = _at(f.A, 0, z0, -t - 1.45)
            self.flat(f"FERNS-{i + 1}", A, ext(g, 0, 0.6) + ext(gr, 0.59, 1.4), 0.6, "Glass_Sky", "Leaves", group="pavilion")
        m = m - union(cut) + union(rel)
        self.add("GLASSHOUSE", "Cream", _main(m), group="pavilion")
        # the roof: glass, and over it the ribs
        z = z1
        lim = rect(-200, 90, -74.2, 160)
        top = 11.0
        gl = [slab(lim ^ CONS.offset(2.0, MIT, 4.0), z, z + 1.0)]
        for k in range(int(top / 0.4)):
            h = 0.4 * k
            s = self._hood(h)
            hol = self._hood(h + 0.6).offset(-1.8, MIT, 4.0)
            gl.append(slab(s - hol if h < top - 1.6 and hol.area() > 5 else s, z + 0.99 + h, z + 1.0 + h + 0.4))
        lip = CONS.offset(-t - 1.9, MIT, 4.0) ^ rect(-200, 90, -78, 160)
        glass = _main(union(gl) + slab(lip - lip.offset(-1.4, MIT, 4.0), z, z + 1.0))
        self.add("GLASSHOUSE-ROOF", "Glass_Sky", glass, group="pavilion")
        zt = z + 1.0 + top - (top % 0.4)
        # the cage
        shell = union([slab(self._hood(0.4 * k - 1.7) - self._hood(0.4 * k - 0.02), z + 1.0 + 0.4 * k, z + 1.0 + 0.4 * k + 0.41) for k in range(int(top / 0.4))])
        shell = shell ^ slab(lim ^ CONS.offset(1.9, MIT, 4.0), z + 1.0, 99)
        rb = []
        for (a, b), n in zip(sides, ln):
            f = Fc(a, b)
            for k in range(n + 1):
                u = f.L * k / n
                rb.append((f.p0 + f.u * u, f.n))
        ribs = []
        crown = self._hood(top)
        cb = crown.bounds()
        for p, nn in rb:
            d = -nn * 40
            ribs.append(poly(np.array([p + nn * 5 + np.array([-nn[1], nn[0]]) * 0.85, p + d + np.array([-nn[1], nn[0]]) * 0.85, p + d - np.array([-nn[1], nn[0]]) * 0.85, p + nn * 5 - np.array([-nn[1], nn[0]]) * 0.85])) ^ self._wedge(p, nn, sides))
        hips = [X.main_(poly(np.array([a + n_ * 0.95, b_ + n_ * 0.95, b_ - n_ * 0.95, a - n_ * 0.95]))) if poly(np.array([a + n_ * 0.95, b_ + n_ * 0.95, b_ - n_ * 0.95, a - n_ * 0.95])).area() > 0 else poly(np.array([a + n_ * 0.95, b_ + n_ * 0.95, b_ - n_ * 0.95, a - n_ * 0.95])[::-1]) for a, b_, n_ in self._hips()]
        cage = shell ^ slab(cs_union(ribs + hips), 0, 199)
        cage = cage + (shell ^ slab(lim, z + 1.0, z + 2.4)) + (shell ^ slab(lim ^ rect(-76.0, 90, -74.2, 160), 0, 199))
        cage = cage + slab((crown.offset(1.7, MIT, 4.0) ^ lim) - self._hood(10.3), zt - 0.4, zt + 0.1) + slab((crown.offset(1.7, MIT, 4.0) - crown.offset(-0.1, MIT, 4.0)) ^ lim, zt, zt + 0.41) + slab((crown.offset(1.7, MIT, 4.0) - crown.offset(-0.9, MIT, 4.0)) ^ lim, zt + 0.4, zt + 1.4) + (shell ^ slab(lim, zt - 1.2, zt + 0.1))
        xm, ym = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
        cr = crown.offset(0.9, MIT, 4.0) ^ lim
        for x in np.linspace(cb[0] + 0.4, cb[2] - 1.6, max(3, round((cb[2] - cb[0]) / 3.4))):
            for y in (cb[1] - 0.1, cb[3] + 0.1):
                cage = cage + M.cylinder(1.6, 0.95, 0.95, 16).translate([x, y, zt + 1.3]) + M.cylinder(1.5, 1.3, 0.3, 16).translate([x, y, zt + 2.8])
        self.rise("GLASSHOUSE-RIBS", _main(cage), zt + 0.2, "Cream", "Gold", group="pavilion")
        b = CONS.offset(1.0, MIT, 4.0) - P.offset(1.65, MIT, 4.0)
        self.add("GLASSHOUSE-BASE", "Stone", _main(self.stones(b, b.offset(-3.4, MIT, 4.0), 1.6, 13.0) + slab(b.offset(0.4, MIT, 4.0) - P.offset(1.65, MIT, 4.0) - b.offset(-5.4, MIT, 4.0), 12.99, 14.0)), P=print_flip(), group="pavilion")
        self.say("conservatory")

    def _hood(self, h):
        """The glass roof ``h`` up: five sides lean in at 45 degrees, the sixth stands against the library."""
        lim = rect(-200, 90, -74.2, 160)
        big = poly([(-40.0, 107.4), (-40.0, 138.6), (-98.0, 138.6), (-111.0, 131.0), (-111.0, 115.0), (-98.0, 107.4)][::-1])
        return big.offset(0.4 - h, MIT, 4.0) ^ lim

    def _hips(self):
        out = []
        a, b = self._hood(0.0), self._hood(11.0)
        for p in ((-98.0, 107.4), (-111.0, 115.0), (-111.0, 131.0), (-98.0, 138.6)):
            c0 = min(np.vstack(self._hood(-1.7).to_polygons()), key=lambda q: np.hypot(*(q - p)))
            c1 = min(np.vstack(b.to_polygons()), key=lambda q: np.hypot(*(q - p)))
            d = (c1 - c0) / np.linalg.norm(c1 - c0)
            out.append((c0 - d * 2, c1 + d * 1.5, np.array([-d[1], d[0]])))
        return out

    def _wedge(self, p, nn, sides):
        """The part of the roof that leans in from the side with the normal ``nn``."""
        best = min(sides, key=lambda s: -float(Fc(*s).n @ nn))
        f = Fc(*best)
        hp = {tuple(q): c for q, c in zip(((-98.0, 107.4), (-111.0, 115.0), (-111.0, 131.0), (-98.0, 138.6)), [h[1] for h in self._hips()])}
        P0, P1 = np.array(f.p0), np.array(f.p1)
        q0 = hp.get(tuple(f.p0), P0 - f.n * 30)
        q1 = hp.get(tuple(f.p1), P1 - f.n * 30)
        e0 = P0 + (P0 - q0) / np.linalg.norm(P0 - q0) * 6
        e1 = P1 + (P1 - q1) / np.linalg.norm(P1 - q1) * 6
        g = poly([tuple(e0), tuple(e1), tuple(q1), tuple(q0)])
        return g if g.area() > 0 else poly([tuple(q0), tuple(q1), tuple(e1), tuple(e0)])

    # -------------------------------------------------------------- the ground
    def lot(self):
        G = 1.6
        fo = P.offset(0.9, MIT, 4.0) + KIT.offset(0.9, MIT, 4.0)
        hole = P.offset(-3.0, MIT, 4.0) + (KIT.offset(-3.0, MIT, 4.0) - rect(-60, 150, 60, 161.5))
        hole = hole - rect(-60, 156.8, 60, 163.4)
        f = self.stones(fo, hole, G, 12.8, 2.8) + slab(P.offset(1.4, MIT, 4.0) + KIT.offset(1.4, MIT, 4.0) - hole, 12.79, ZF)
        pk = PINS + self.kp
        f = f + slab(_sq(2.6, pk) ^ fo.offset(-1.0, MIT, 4.0), G, ZF) + slab(_sq(1.2, pk), ZF - 0.05, ZF + 1.6)
        # cellar lights, sunk
        for fc, us in ((LWF, (24.5,)), (LWW, (12.4,)), (REAR, (15.0, 114.0)), (EAST, (57.0,)), (Fc((36, 160), (36, 210)), (27.0,)), (Fc((-34, 210), (-34, 160)), (11.0,))):
            for u in us:
                q = rect(-4.0, 3.6, 4.0, 9.0)
                bars = cs_union([rect(x - 0.45, 3, x + 0.45, 9.5) for x in (-2.2, 0, 2.2)])
                f = f - ext(q - bars, -0.1, 3).transform(_at(fc.A, u, G))
        self.add("FOUNDATION", "Stone", _main(f), group="foundation")
        # paving, lawn, beds
        drive = rect(85.2, 2, 118.2, 182) + circle((90.0, 194.0), 27.0, 96)
        walk = rect(-17.6, 2, 17.6, 14) + rect(16, 211.4, 74, 222.4) + rect(-60, 205.0, -28, 212.5) + rect(-106, 172, -53, 204)
        ring = circle((-99.0, 27.0), 10.9, 72) + rect(-85.0, 15.0, -36, 19.5) + rect(-103, 3, -95, 18)
        pave = drive + walk + ring
        ho = {}
        parts = self.garden(ho)
        foot = fo + (PORCH - rect(-14.3, 0, 14.3, 21)).offset(-0.9, MIT, 4.0) + rect(-18.0, 5.6, 18.0, 21) + rect(-27.2, 210, 15.2, 222.2) + CONS.offset(1.0, MIT, 4.0) + rect(67, 101, 84.8, 121) + rect(16, 212.2, 30.3, 221.8)
        foot = foot + cs_union([rect(x - 4.1, y - 4.1, x + 4.1, y + 4.1) for x, y in ((80.5, 95.0), (115.0, 95.0), (80.5, 129.0), (115.0, 129.0))])
        lawn = LOT - pave.offset(0.0) - foot.offset(0.25, MIT, 4.0) - cs_union(list(ho.values()))
        void = P.offset(-6.0, MIT, 4.0) + KIT.offset(-6.0, MIT, 4.0) + (PORCH - rect(-20, 0, 20, 22)).offset(-6.0, MIT, 4.0) + CONS.offset(-6.5, MIT, 4.0)
        base = LOT - void
        # setts in the drive, flags elsewhere
        jo = []
        dy = 3.4
        for i, y in enumerate(np.arange(2.0, 224.0, dy)):
            jo.append(rect(60, y - 0.25, 120, y + 0.25))
            jo += [rect(x - 0.25, y, x + 0.25, y + dy) for x in np.arange(61.0 + 2.7 * (i % 2), 119, 5.4)]
        setts = cs_union(jo) ^ (drive - rect(85.2, 0, 87.6, 178) - rect(115.8, 0, 118.2, 178)).offset(-0.9, MIT, 4.0)
        kerb = cs_union([rect(a, y - 0.25, a + 2.4, y + 0.25) for a in (85.2, 115.8) for y in np.arange(9.0, 164, 7.4)] + [rect(87.35, 2, 87.85, 165), rect(115.55, 2, 116.05, 165)]) ^ drive
        fj = []
        for i, y in enumerate(np.arange(0.0, 232.0, 5.2)):
            fj.append(rect(-120, y - 0.25, 84, y + 0.25))
            fj += [rect(x - 0.25, y, x + 0.25, y + 5.2) for x in np.arange(-119.0 + 3.7 * (i % 3), 84, 8.6)]
        flags = cs_union(fj) ^ (walk + ring - drive.offset(1.0)).offset(-0.9, MIT, 4.0)
        gr = (setts + kerb + flags - foot.offset(0.6, MIT, 4.0)) - cs_union(list(ho.values())).offset(0.6, MIT, 4.0)
        m = slab(base, 0, G) + slab(lawn - void, G - 0.01, ZL) - slab(gr, G - 0.4, G + 0.1)
        socks = [s for s in self.socks]
        if socks:
            m = m - slab(cs_union(socks), 0.8, 9)
        self.rise("LOT", _main(m), G, "Stone", "Leaves", group="street")
        self.say("lot")

    def garden(self, ho):
        """Garden wall, fountain and roses, hedges, young redwoods, carriage block, pump, woodpile, coal hatch, washing."""
        G = 1.6
        self.socks = []
        # the wall along the street
        def gwall(n, a, b):
            f = Fc(a, b)
            L = f.L
            q = rect(0, 0, L, 3.6)
            m = self.stones(q, CS(), 0, 5.4, 2.7) + slab(rect(0, -0.4, L, 4.0), 5.4, 6.0) + slab(rect(0, 0.3, L, 3.3), 5.99, 6.6)
            k = max(2, round(L / 34.0) + 1)
            for u in np.linspace(2.4, L - 2.4, k):
                m = m + box((u - 2.4, -0.6, 0), (u + 2.4, 4.2, 7.6)) + M.hull_points([(u + sx * 2.8, 1.8 + sy * 2.8, z) for sx in (-1, 1) for sy in (-1, 1) for z in (8.0, 8.4)] + [(u + sx * 2.4, 1.8 + sy * 2.4, 7.5) for sx in (-1, 1) for sy in (-1, 1)] + [(u, 1.8, 10.4)])
            A = np.array([[f.u[0], -f.n[0], 0, a[0]], [f.u[1], -f.n[1], 0, a[1]], [0, 0, 1.0, G]])
            ho[n] = q.offset(0.75, MIT, 4.0).transform(np.array([[f.u[0], -f.n[0], a[0]], [f.u[1], -f.n[1], a[1]]]))
            self.add(n, "Stone", _main(m).transform(A), group="garden")
        gwall("GARDEN-WALL-1", (-119.0, 3.2), (-104.4, 3.2))
        gwall("GARDEN-WALL-2", (-93.6, 3.2), (-19.0, 3.2))
        gwall("GARDEN-WALL-3", (19.0, 3.2), (83.6, 3.2))
        gwall("GARDEN-WALL-4", (-119.2, 96.0), (-119.2, 8.6))
        # the fountain
        c = (-99.0, 27.0)
        lob = lambda r: cs_union([circle((c[0] + r * 0.42 * math.cos(a), c[1] + r * 0.42 * math.sin(a)), r * 0.58, 48) for a in np.radians([0, 60, 120, 180, 240, 300])])
        m = slab(lob(8.2), G, G + 0.8) + slab(lob(8.2) - lob(6.5), G, G + 4.6) + slab(lob(8.6) - lob(6.3), G + 4.59, G + 5.6) + slab(circle(c, 3.9, 40), G, G + 3.0)
        self.add("FOUNTAIN", "Stone", _main(m), group="garden")
        wt = lob(6.15) - circle(c, 4.05, 40)
        w = slab(wt, G + 0.8, G + 3.2) + slab(cs_union([(circle(c, r + 0.5, 48) - circle(c, r - 0.3, 48)) for r in (5.3,)]) ^ wt, G + 3.19, G + 3.6)
        self.add("FOUNTAIN-WATER", "Glass_Sky", _main(w), group="garden")
        jet = revolve([(0, 0), (3.7, 0), (3.7, 1.0), (2.9, 1.8), (2.3, 3.0), (2.2, 5.6), (2.7, 6.8), (4.6, 9.2), (5.0, 9.8), (5.0, 10.8), (4.2, 10.8), (4.2, 10.2), (1.4, 10.2), (0, 10.2)], 36) - union([box((3.9, -0.5, 10.3), (6, 0.5, 11.2)).rotate([0, 0, 60 * i]) for i in range(6)])
        jet = jet + X.cone_finial(8.6, 2.3).translate([0, 0, 10.0])
        self.add("FOUNTAIN-CONE", "Gold", _main(jet).translate([*c, G + 3.0]), group="garden")
        # roses round it, beds by the porch: leaf below, blooms on top
        rng = np.random.default_rng(1886)
        def bed(n, cs, h=4.0, r=1.45, foot=1.2):
            b = cs.bounds()
            m = slab(cs, G, G + foot)
            pts = []
            for _ in range(1500):
                p = (rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]))
                if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 2.5 for q in pts) and not (circle(p, r, 12) - cs).area() > 0.05:
                    pts.append(p)
            out = [m]
            for i, p in enumerate(pts):
                hh = h - 0.5 * (i % 3 == 0)
                out.append(M.cylinder(hh - 1.1 - 0.6, r, r + 0.15, 12).translate([p[0], p[1], G + 0.6]) + M.cylinder(1.1, r + 0.15, 0.9, 12).translate([p[0], p[1], G + hh - 1.11]) + M.cylinder(0.8, 0.95, 0.75, 10).translate([p[0], p[1], G + hh - 0.02]))
            m = _main(union(out))
            ho[n] = cs.offset(0.2, MIT, 4.0)
            self.rise(n, m, G + round(h - 0.6, 1), "Leaves", "Gold", group="garden")
        rr = circle(c, 14.5, 72) - circle(c, 11.1, 72)
        x_ = rect(c[0] - 30, c[1] - 2.2, c[0] + 30, c[1] + 2.2) + rect(c[0] - 2.8, c[1] - 30, c[0] + 2.8, c[1] + 30)
        for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            q = X.main_((rr - x_) ^ rect(min(c[0], c[0] + sx * 30), min(c[1], c[1] + sy * 30), max(c[0], c[0] + sx * 30), max(c[1], c[1] + sy * 30)))
            bed(f"ROSES-{i + 1}", q.offset(-0.6, RND, 2.0, 12).offset(0.6, RND, 2.0, 12))
        # clipped hedges
        def hedge(n, r, h=6.0):
            ho[n] = r.offset(0.45, MIT, 4.0)
            self.add(n, "Leaves", X.hedge(r, h).translate([0, 0, G]), group="garden")
        rr_ = lambda *a: rect(*a).offset(-1.5, RND, 2.0, 24).offset(1.5, RND, 2.0, 24)
        hedge("HEDGE-1", rr_(20.2, 7.8, 49.0, 11.8))
        hedge("HEDGE-2", rr_(51.0, 7.8, 82.0, 11.8))
        hedge("HEDGE-3", rr_(-52.0, 21.6, -37.0, 26.4))
        hedge("HEDGE-4", rr_(-118.4, 146.0, -113.6, 170.0), 8.0)
        # young redwoods, clipped into tiers
        def tree(n, p, h, r):
            q0, q1 = 0.61 * r, max(2.6, 0.34 * r)
            pr = [(0, 0), (q0, 0), (q0, 0.8), (q1, 1.8), (q1, 3.6)]
            k = max(4, round(h / 7.5))
            z = 3.6
            q = (h - 3.6) / k
            for i in range(k):
                a = r * (1 - i / (k + 0.35))
                b_ = r * (1 - (i + 1) / (k + 0.35)) * 0.62
                und = min(a - pr[-1][0], q * 0.5)
                pr += [(pr[-1][0] + und, z + und * 0.9), (max(b_, 1.0), z + q)]
                z += q
            pr += [(0, z)]
            m = revolve(pr, 40)
            sl = [M.extrude(poly([(1.3, -0.45), (r + 3, -0.75), (r + 3, 0.75), (1.3, 0.45)]), h - 0.02).rotate([0, 0, 360 / 14 * i]) for i in range(14)]
            lim = revolve([(0, 0), (r * 0.80, 4.0), (1.0, h - 1.5), (0, h)], 40)
            m = m - (union(sl) - lim - M.cylinder(3.7, 99, 99, 12))
            ho[n] = circle(p, q0 + 0.2, 40)
            self.add(n, "Leaves", _main(m).translate([*p, G]), group="garden")
        tree("REDWOOD-1", (-109.0, 208.0), 54.0, 10.0)
        tree("REDWOOD-2", (-95.0, 220.5), 44.0, 9.0)
        # the court's round bed
        cc = (90.0, 194.0)
        bed("COURT-BED", circle(cc, 9.6, 64) - circle(cc, 5.0, 48))
        tree("REDWOOD-3", cc, 36.0, 7.4)
        # the carriage block, a hitching post on it
        x, y = 78.6, 141.0
        m = slab(rect(x - 5.6, y - 4.4, x + 5.6, y + 4.4), G, G + 2.4) + slab(rect(x - 5.6, y - 4.4, x + 1.6, y + 4.4), G, G + 4.8) + slab(rect(x - 5.9, y - 4.7, x + 1.9, y + 4.7), G + 4.4, G + 4.8)
        m = m + revolve([(0, 0), (1.9, 0), (1.9, 0.8), (1.6, 1.4), (1.6, 8.6), (2.1, 9.2), (2.1, 9.8), (1.6, 10.4), (2.3, 11.4), (2.5, 12.6), (2.1, 13.8), (1.0, 14.6), (0, 14.6)], 24).translate([x - 3.2, y + 1.8, G + 4.75])
        ho["CARRIAGE-BLOCK"] = rect(x - 6.0, y - 4.8, x + 5.8, y + 4.8)
        self.add("CARRIAGE-BLOCK", "Slate", _main(m), group="garden")
        # the pump on its trough
        x, y = -50.0, 199.0
        tr = rect(x - 4.0, y - 6.5, x + 4.0, y + 6.5)
        m = slab(tr, G, G + 5.0) - slab(rect(x - 2.6, y - 5.1, x + 2.6, y + 0.6), G + 2.4, 99) + slab(rect(x - 2.6, y - 5.1, x + 2.6, y + 0.6) - rect(x - 2.0, y - 4.4, x + 2.0, y), G + 2.39, G + 2.6)
        ho["PUMP"] = tr.offset(0.2, MIT, 4.0)
        pm = revolve([(0, 0), (1.75, 0), (1.75, 9.6), (2.3, 10.4), (2.3, 12.4), (1.6, 13.2), (1.6, 14.0), (0.9, 15.4), (0, 15.4)], 24)
        pm = pm + M.hull_points([(sx * 0.9, yy, zz) for sx in (-1, 1) for yy, zz in ((-0.5, 5.6), (-0.5, 9.2), (-4.2, 9.2), (-4.2, 8.2))])
        pm = pm + M.hull_points([(sx * 0.8, yy, zz) for sx in (-1, 1) for yy, zz in ((1.0, 8.2), (1.0, 12.8), (4.6, 12.8), (4.6, 11.6))])
        self.rise("PUMP", _main(m + pm.translate([x, y + 3.4, G + 4.9])), G + 5.0, "Stone", "Slate", group="garden")
        # cordwood by the back wall
        x, y = 51.0, 171.5
        cs = cs_union([X.grow(X.logend((-7.6 + 3.8 * i + 1.9 * j, 1.7 + 3.25 * j), 1.95), 0.0) for j, n_ in enumerate((5, 4, 3)) for i in range(n_)])
        sol = cs_union([circle((-7.6 + 3.8 * i + 1.9 * j, 1.7 + 3.25 * j), 1.95, 28) for j, n_ in enumerate((5, 4, 3)) for i in range(n_)]) + poly([(-8.4, 0), (8.4, 0), (3.8, 8.2), (-3.8, 8.2)])
        sol, cs = sol ^ rect(-99, 0, 99, 99), cs ^ rect(-99, 0, 99, 99)
        m = ext(sol, -5.0, 5.0) + ext(cs, -5.5, 5.5)
        self.add("CORDWOOD", "Planks", _main(m).transform(wallA((x, y), (0, 1), G)), group="garden")
        ho["CORDWOOD"] = rect(x - 9.8, y - 5.7, x + 9.8, y + 5.7)
        # the coal hatch against the kitchen
        A = wallA((-35.75, 177.0), (0, -1), G)
        pf = poly([(0, 0), (-10.0, 0), (-10.0, 2.4), (0, 8.4)])
        m = ext(pf, -6.4, 6.4) + (ext(pf.offset(0.7, MIT, 4.0) ^ rect(-11, 0, 0, 20), -7.0, -5.0) + ext(pf.offset(0.7, MIT, 4.0) ^ rect(-11, 0, 0, 20), 5.0, 7.0)) + ext(pf.offset(0.5, MIT, 4.0) ^ rect(-11, 0, 0, 20), -0.45, 0.45)
        for s in (-1, 1):
            for v in (0.28, 0.72):
                m = m + ext(poly([(-10.0 * v - 0.8, 0), (-10.0 * v + 0.8, 0), (-10.0 * v + 0.8, 8.4 - 6.0 * v + 0.9), (-10.0 * v - 0.8, 8.4 - 6.0 * v - 0.08)]), min(s * 0.4, s * 5.2), max(s * 0.4, s * 5.2))
        self.add("COAL-HATCH", "Redwood", _main(m).transform(A), group="garden")
        ho["COAL-HATCH"] = rect(-46.9, 169.8, -35.0, 184.2)
        # the washing
        w = 44.0
        v = 17.0
        pst = X.both(rect(w / 2 - 3.2, -0.8, w / 2, v)) + X.both(poly([(w / 2 - 6.0, -0.0), (w / 2 + 2.8, 0), (w / 2, 4.0), (w / 2 - 3.2, 4.0)]))
        bar = rect(-w / 2 - 1.6, v - 2.0, w / 2 + 1.6, v)
        sheets = []
        for a, b_, d in ((-18.0, -6.4, 11.4), (-5.6, 3.6, 8.6), (4.4, 18.0, 12.4)):
            u = np.linspace(a, b_, 30)
            sheets.append(poly(np.vstack([[(b_, v - 1.0), (a, v - 1.0)], np.c_[u, v - d - 0.7 * np.sin((u - a) * 1.3)]])))
        sh = cs_union(sheets)
        fold = cs_union([X.line([(x0_, v - 3.0), (x0_ + 0.8, v - 7.0), (x0_ + 0.2, v - 13)], 0.3) for x0_ in np.arange(-16.4, 18, 2.9)])
        m = ext(pst + bar, 0, 2.2) + (ext(sh, 0, 1.2) - ext(fold ^ sh.offset(-0.7) - bar.offset(0.5), 0.8, 3))
        m = _main(m)
        A = wallA((-78.0, 184.0), (0, 1), G)
        self.socks.append(X.both(rect(w / 2 - 3.4, -0.2, w / 2 + 0.2, 2.2)).transform(np.array([[A[0, 0], A[0, 2], A[0, 3]], [A[1, 0], A[1, 2], A[1, 3]]])))
        self.flat("WASHING", A, m, 1.2, "Cream", "Planks", group="garden")


def build(what=None):
    m = House()
    m.walls()
    m.cornices()
    m.roof()
    m.tower()
    for f in (m.porch, m.carriage, m.kitchen, m.conservatory, m.lot):
        f()
    m.kit.drop_specks()
    return m.kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUTD = os.path.join(HERE, "..", "..", "out", "ingersoll")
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
    kit.render_npz(os.path.join(OUTD, "ingersoll.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUTD, "kit"), layer=0.2)
        slice_check(os.path.join(OUTD, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2, supported=("Windows_",))
