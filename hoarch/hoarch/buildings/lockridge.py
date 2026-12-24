"""Lockridge & Vane: an original HO-scale (1:87.1) corner department store of about 1905; building 119 of the city and factory batch.
Its ornament is hoarch.emporium.

Two street fronts are turned by a round drum that holds the entrance, under a curved canopy. The two lower floors are show windows in
leaf-and-berry ironwork, each street's front one flat piece in dark iron and bronze, a different window dressed behind every opening.
Two floors of cream glazed tile over them, a different window to each, then a slab roof with a carved soffit. On the drum a great
plum bud opens out of a crown of bronze leaves. Above the second floor the plan is an L round a light court with an oval skylight;
behind are a delivery dock, an enclosed stair and a painted wall, and on the roof a glasshouse for the tea room.

usage: python3 -m hoarch.buildings.lockridge [check] [export]
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from hoarch import emporium as X
from hoarch.core import Facade, box, circle, cs_union, inv34, poly, rect, revolve, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block
from hoarch.storybook import peel_foot

MIT, RND = JoinType.Miter, JoinType.Round
NAME = "Lockridge & Vane"
COLORS = {"Tile": "#FCECD6", "Iron": "#43403D", "Bronze": "#B39B84", "Plum": "#482960", "Walk": "#A6A9AA", "Windows_Iron": "#43403D", "Windows_Tile": "#FCECD6"}
RENDER_MAT = {"Tile": "lvtile", "Iron": "lviron", "Bronze": "lvbronze", "Plum": "lvplum", "Walk": "lvwalk", "Windows_Iron": "lviron", "Windows_Tile": "lvtile", "Glass": "glass"}
_R = {"Tile": (0.42, 0.0), "Iron": (0.5, 0.35), "Bronze": (0.42, 0.45), "Plum": (0.6, 0.0), "Walk": (0.95, 0.0)}
PALETTE = {RENDER_MAT[k]: [COLORS[k], r, m] for k, (r, m) in _R.items()}
VIEWS = {"hero": [-42, 15, 70, 0.84, [0, 0, -10]], "front": [0, 8, 85, 0.8, [0, 0, -4]], "rear": [146, 26, 70, 0.90, [0, 0, -15]], "left": [-90, 8, 85, 0.8, [0, 0, -4]],
         "steps": [-42, 26, 70, 0.88, [0, 0, -16]], "corner": [-45, 9, 85, None, [22, 22, 58], 400], "shows": [-14, 6, 85, None, [112, 0, 36], 330], "crown": [-38, 17, 85, None, [50, 31, 166], 330],
         "soffit": [-45, -14, 85, None, [31, 31, 128], 330], "roof": [-30, 42, 70, 0.62, [0, 0, 40]], "upper": [-20, 6, 85, None, [120, 0, 116], 330], "yard": [160, 18, 85, None, [120, 160, 30], 400]}

# ------------------------------------------------------------------ the plan and the heights
C, R = (31.0, 31.0), 35.0                          # the drum
U0 = 48.8                                          # the iron fronts start here on either street
W, D = U0 + 4 * X.BAY + 0.4, U0 + 3 * X.BAY + 0.4
COURT = (92.0, 76.0)                               # the light court is what lies beyond this corner
STAIR = rect(24, D - 1, 50, D + 11)                # the stair stands out behind
ZF, Z0 = 3.0, 2.4
Z1, Z2 = 44.0, 48.0                                # the first storey's top, the second's foot
Z3, Z4 = 76.0, 86.0
Z5, Z6 = 114.0, 117.6
Z7, Z8 = 145.6, 152.0                              # the bracket course
Z9 = 154.8                                         # the slab's top, the roof
ZP = 159.6
S1, RJ, ZE = Z1, Z2 - Z1, Z3
T1, T2 = 2.4, 2.2
FULL = rect(C[0], 0, W, D) + rect(0, C[1], W, D) + circle(C, R, 180) + STAIR
UP = FULL - rect(COURT[0], COURT[1], W + 9, D + 9)
DR = circle(C, R, 180)

FRONT, SIDE = Facade((0, 0), (W, 0)), Facade((0, D), (0, 0))
REAR, PARTY = Facade((W, D), (0, D)), Facade((W, 0), (W, D))
CN, CW = Facade((W, COURT[1]), (COURT[0], COURT[1])), Facade((COURT[0], COURT[1]), (COURT[0], D))      # the court's two faces
BACK = Facade((50, D + 11), (24, D + 11))
FAC = dict(front=FRONT, side=SIDE, rear=REAR, party=PARTY, cn=CN, cw=CW, stair=BACK)

JOINT1 = dict(pitch=4.2, margin=0.0, layers=[dict(kind="course", h=2.0, orn="berryandleafdrops"), dict(kind="crown", h=2.0, orn="ironledge")])
JOINT2 = dict(pitch=9.0, margin=0.0, layers=[dict(kind="course", h=1.6, orn="signbeltfoot"), dict(kind="frieze", h=6.4, orn="signbeltvine"), dict(kind="crown", h=2.0, orn="signbeltshelf")])
JOINT3 = dict(pitch=3.4, margin=0.0, layers=[dict(kind="course", h=2.0, orn="plumtongues"), dict(kind="crown", h=1.6, orn="tilefillet")])
EAVE = dict(pitch=8.5, margin=0.0, layers=[dict(kind="frieze", h=6.4, orn="leafconsoles"), dict(kind="course", h=0.8, orn="carvedsoffit"), dict(kind="crown", h=2.0, orn="roofslab")])


def _windows():
    """[(facade, name, u, z, spec, kind)]"""
    t, f, a, b, s = X.win_three(), X.win_four(), X.win_two(), X.win_two(kind=1), X.win_stair()
    out = []
    for w, n in (("front", 4), ("side", 3)):
        for k in range(n):
            u = U0 + X.BAY * (k + 0.5)
            u = u if w == "front" else D - u
            out += [(w, f"{w}-3-{k + 1}", u, Z4 + 5.7, t, "window"), (w, f"{w}-4-{k + 1}", u, Z6 + 5.6, f, "window")]
    out += [("rear", f"rear-2-{i + 1}", u, Z2 + 6.0, a, "window") for i, u in enumerate((112.0,))] + [("rear", "rear-1", 112.0, 14.0, a, "window")]
    for z, q, g in ((Z4 + 6.0, a, 3), (Z6 + 6.0, b, 4)):
        out += [("cn", f"court-n-{g}-{i + 1}", u, z, q, "window") for i, u in enumerate((16.0, 46.6, 77.2))]
        out += [("cw", f"court-w-{g}-{i + 1}", u, z, q, "window") for i, u in enumerate((22.0, 54.0))]
        out += [("rear", f"rear-{g}", W - 71.0, z, q, "window"), ("party", f"party-{g}-1", 24.0, z, q, "window"), ("party", f"party-{g}-2", 52.0, z, q, "window")]
    out += [("stair", f"stair-{i + 1}", 13.0, z, s, "window") for i, z in enumerate((24.0, 55.0, 93.0, 125.0))]
    return out


WINS = _windows()
BLOCKS = [Block("store", [(0.0, 0.0), (W, 0.0), (W, D), (0.0, D)], ZF, ZE)]


def _ops():
    out = []
    for f, n, u, z, s, k in WINS:
        F = FAC[f] if f != "stair" else REAR
        if f in ("cn", "cw"):
            continue
        m = (F.p0 + F.p1) / 2
        out.append(SimpleNamespace(name=n, kind=k, block=BLOCKS[0], edge=BLOCKS[0].locate(m[0], m[1])[0], u=u if f != "stair" else W - 37.0, v0=z - ZF, spec=dict(cut=s["cut"], landing=s["seat"])))
    for F, n in ((FRONT, 4), (SIDE, 3)):
        m = (F.p0 + F.p1) / 2
        for k in range(n):
            for z, c in ((ZF, X._show(0)), (Z2, X._lights(0)[0])):
                u = U0 + X.BAY * (k + 0.5)
                out.append(SimpleNamespace(name=f"show-{n}-{k}-{int(z)}", kind="shopfront", block=BLOCKS[0], edge=BLOCKS[0].locate(m[0], m[1])[0], u=u if n == 4 else D - u, v0=z - ZF, spec=dict(cut=c, landing=c)))
    return out


OPENINGS = _ops()


# ------------------------------------------------------------------ helpers
def _main(m):
    return max(m.decompose(), key=lambda c: c.volume())


def _at(A, u, v, w=0.0):
    A = np.array(A, float)
    return np.c_[A[:, :3], A[:, 3] + A[:, 0] * u + A[:, 1] * v + A[:, 2] * w]


def _ring(p, inn, out, a, b):
    return slab((p.offset(out, MIT, 4.0) if out else p) - p.offset(-inn, MIT, 4.0), a, b)


ARC = lambda deg: math.radians(deg) * R           # along the drum's face from its middle
WR = lambda m, r=R: X.wrap(m, C, r)
STREET = rect(-60, -60, W + 0.01, 40) + rect(-60, -60, 40, D + 0.01)      # the two streets' side of everything
_PIN = 4.2
POST1 = [(16.0, D - _PIN), (W - 14.0, D - _PIN), (W - _PIN, 16.0), (W - _PIN, D - 16.0), (56.4, D - _PIN)]
POST2 = [(16.0, D - _PIN), (56.4, D - _PIN), (W - _PIN, 14.0), (W - _PIN, 66.0), (COURT[0] - _PIN, D - 7.0), (COURT[0] - 1.6, COURT[1] - _PIN)]


def _sq(P, r):
    return cs_union([rect(x - r, y - r, x + r, y + r) for x, y in P])


def tongue(cs, dep, z0, w=1.0):
    return slab(cs, z0 - dep, z0 + w)


class Store:
    def __init__(self):
        self.kit = Kit(NAME, COLORS, RENDER_MAT)
        self.t0 = time.time()
        self.pock = []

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

    def flat(self, name, A, m, h=1.4, c0="Plum", c1="Tile", group="walls", foot=False, glass=None):
        """A plate printed on its back in two colours, the change ``h`` up."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], h + 0.004)
        r = [(c0, lo.transform(A)), (c1, hi.transform(A))]
        if glass is not None:
            r = [("Glass", glass.transform(A)), (c0, (lo - glass).transform(A)), (c1, hi.transform(A))]
        return self.add(name, c0, m.transform(A), A=A, group=group, change=(h, c1), render=r, foot=foot)

    def rise(self, name, m, z, c0, c1, group="cornice", flip=False, foot=False):
        """Printed standing (or, ``flip``, upside down), the colour changing at the height ``z``."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z - 0.004 if flip else z + 0.004)
        b = m.bounding_box()
        a, q = (hi, lo) if flip else (lo, hi)
        return self.add(name, c0, m, P=print_flip() if flip else None, group=group, change=((b[5] - z) if flip else (z - b[2]), c1), render=[(c0, a), (c1, q)], foot=foot)

    # -------------------------------------------------------------- windows
    def cuts(self, z0, z1):
        c, p = [], []
        for f, n, u, z, s, k in WINS:
            if not z0 - 1 <= z < z1:
                continue
            q = s["seat"].bounds()
            F = FAC[f]
            assert q[0] + u > 0.2 and q[2] + u < F.L - 0.2, (n, "off its wall")
            assert q[1] + z > z0 - 0.05 and q[3] + z < z1 + 0.05, (n, "too high or low", q[1] + z - z0, z1 - q[3] - z)
            A = _at(F.A, u, z)
            hi, lo = (s["insert"] - s["glass"]).split_by_plane([0, 0, 1.0], 0.004)
            self.add("WIN-" + n, "Windows_Iron", s["insert"].transform(A), A=A, group="inserts", change=(2.2, "Windows_Tile"),
                     render=[(cc, m.transform(A)) for cc, m in (("Glass", s["glass"]), ("Windows_Iron", lo), ("Windows_Tile", hi))])
            c.append(ext(s["cut"], -9.0, 3.0).transform(A))
            p.append(ext(s["seat"].offset(0.2, MIT, 4.0), -1.0, 0.0).transform(A))
        return (union(c), union(p)) if c else (M(), M())

    # -------------------------------------------------------------- walls
    def lower(self):
        """The first and second storeys: cream walls behind the iron, the drum with its three doors, the painted party wall."""
        p, T = FULL, T1
        inn = p.offset(-T, MIT, 4.0)
        pit = circle(C, 30.0, 120)
        for name, z0, z1, oz, oh in (("WALLS-1", Z0, Z1, ZF + X.OZ - 1.7, X.OH + 2.0), ("WALLS-2", Z2, Z3, Z2 + X.HZ + 1.0, X.HH - 2.0)):
            cut, bed = self.cuts(z0 + 0.6, z1)
            shell = p - inn
            if name == "WALLS-1":
                shell = shell + ((DR - pit) ^ rect(-9, -9, 47, 47))
            m = slab(shell, z0, z1)
            for z in np.arange(z0 + 5.6, z1 - 1, 5.6):          # tile courses behind and on the party wall
                m = m - slab((p.offset(1, MIT, 4.0) - p.offset(-0.3, MIT, 4.0)) - STREET, z - 0.2, z + 0.2)
            m = m + (bed ^ slab(p, z0, z1)) + slab(_sq(POST1, 2.3) ^ p.offset(-0.6, MIT, 4.0), z0, z1)
            op = []
            for F, n in ((FRONT, 4), (SIDE, 3)):
                for k in range(n):
                    u = U0 + X.BAY * (k + 0.5)
                    u = u if n == 4 else D - u
                    w = X.OW / 2 + 0.6 if name == "WALLS-1" else 11.0
                    top = oz + oh
                    rise = w - 4.0 if name == "WALLS-1" else 5.0
                    op.append(ext(poly([(u - w, oz), (u + w, oz), (u + w, top), (u + w - rise, top + rise), (u - w + rise, top + rise), (u - w, top)]), -9, 3).transform(F.A))
            m = m - union(op) - cut
            if name == "WALLS-1":
                for q in (-28, 0, 28):                          # the doors' beds: flat, and the canopy's groove over them
                    F = self.tangent(q, 32.2)
                    m = m - ext(rect(-6.45, ZF, 6.45, ZF + 22.0) + circle((0, ZF + 22.0), 6.45, 48), 0.0, 9.0).transform(F)
                m = m - slab(circle(C, 40, 120) - circle(C, 33.3, 160), ZF + 37.0, ZF + 39.5) - self.cone(33.3, 35.2, ZF + 39.49)
            else:
                m = m - slab(_sq(POST1, 1.38), z0 - 1, z0 + 1.8)
            m = m + slab(_sq(POST1, 1.2), z1 - 0.05, z1 + ((Z2 - Z1) + 1.6 if name == "WALLS-1" else 6.0))
            self.add(name, "Tile", _main(m), group="walls")
        self.say("lower")

    @staticmethod
    def cone(r0, r1, z):
        """A chamfer over a groove round the drum."""
        return (M.cylinder(r1 - r0, 60, 60, 160) - M.cylinder(r1 - r0, r0, r1, 160)).translate([C[0], C[1], z])

    @staticmethod
    def tangent(deg, r):
        a = math.radians(-135 + deg)
        n = np.array([math.cos(a), math.sin(a)])
        u = np.array([-n[1], n[0]])
        return np.array([[u[0], 0, n[0], C[0] + r * n[0]], [u[1], 0, n[1], C[1] + r * n[1]], [0, 1.0, 0, 0]])

    @staticmethod
    def sector(deg, z0, z1, r0, r1):
        a = np.radians(-135 + np.linspace(-deg, deg, 41))
        P = np.vstack([np.c_[r1 * np.cos(a), r1 * np.sin(a)], np.c_[r0 * np.cos(a), r0 * np.sin(a)][::-1]]) + C
        return slab(poly(P), z0, z1)

    def fronts(self):
        """The iron: a flat plate to each street and floor, curved shells on the drum; the shows; the doors."""
        for F, n, w in ((FRONT, 4, "FRONT"), (SIDE, 3, "SIDE")):
            u0 = U0 if n == 4 else D - U0 - 3 * X.BAY
            g, rel, ops = X.iron_one(n)
            m, _ = X.iron_plate(g, rel, ops)
            self.flat(f"IRON-{w}-1", _at(F.A, u0, ZF), m, h=1.6, c0="Iron", c1="Bronze")
            g, rel, ops, bars = X.iron_two(n)
            m, gl = X.iron_plate(g, rel, ops, bars)
            self.flat(f"IRON-{w}-2", _at(F.A, u0, Z2), m, h=1.6, c0="Iron", c1="Bronze", glass=gl)
        for i, k in enumerate(("trunks", "gowns", "tea", "toys", "cloth", "hats", "lamps")):
            F, j = (FRONT, i) if i < 4 else (SIDE, i - 4)
            u = U0 + X.BAY * (j + 0.5)
            u = u if i < 4 else D - u
            m = X.show_plate(k)
            self.flat(f"SHOW-{k}", _at(F.A, u, ZF + X.OZ, -T1 - 1.4), m)
        self.say("fronts")

    def drum(self):
        """The drum's iron: three arched doorways below, five tall bowed lights above."""
        a = ARC(71.0)
        H = 37.0
        g = rect(-a, 0, a, H)
        b = ARC(28.0)
        ops = cs_union([(rect(x - 6.7, -1, x + 6.7, 22.0) + circle((x, 22.0), 6.7, 48)) for x in (-b, 0, b)])
        rel = [ops.offset(1.0, RND, 2.0, 24) - ops, rect(-a, H - 1.0, a, H)]
        for x in (-b / 2, b / 2):
            rel.append((X._pier(3.0, 19.0, 3, 3.0)).translate((x, 0)))
            rel.append(X.burst((x, 21.4), 14.0, 7, 36, 144, 2.3, 3.6, 1.6))
        for e in (1, -1):
            rel.append(X._pier(3.0, 19.0, 3).translate((e * (b + 11.0), 0)))
            rel.append((X.burst((0, 21.4), 13.0, 6, 40, 172, 2.2, 3.6, 1.6) if e > 0 else X.mir(X.burst((0, 21.4), 13.0, 6, 40, 172, 2.2, 3.6, 1.6))).translate((e * (b + 11.0), 0)))
        for x in (-b, 0, b):
            rel.append(X.oval(1.4, 2.0, (x, 32.0)) + X.both(X.blade((1.3, 31.8), 14, 5.0, 1.8, -30)).translate((x, 0)))
        rel = X.open_(cs_union(rel) ^ (g - ops), 0.34)
        m = ext(g - ops, 0.06, 1.6) + X.soft(rel, 1.6, 2.4)
        # printed upside down: it starts on its whole top edge, and the slim piers between the doors rise from the lintel
        self.add("DRUM-1", "Bronze", _main(WR(m)).translate([0, 0, ZF]), P=print_flip(), group="walls", foot=True)
        for i, q in enumerate((-28, 0, 28)):
            self.flat(f"DOOR-{i + 1}", _at(self.tangent(q, 32.2), 0, ZF), X.entry_door(), h=1.6, c0="Iron", c1="Bronze", group="inserts")
        # the second floor: panes, bars and ground in one bent plate
        H = Z3 - Z2
        g = rect(-a, 0, a, H)
        p = ARC(24.5)
        ops = [X.leaf_light(x, 4.0, 9.6, 16.6) for x in (p * k for k in range(-2, 3))]
        o = cs_union(ops)
        rel = [o.offset(0.9, RND, 2.0, 24) - o, rect(-a, H - 0.9, a, H), rect(-a, 0, a, 1.0)]
        for k in range(-3, 3):
            x = p * (k + 0.5)
            if abs(x) < a - 1:
                rel.append((X._pier(2.6, 14.0, 2) + X.burst((0, 17.0), 9.4, 5, 40, 140, 2.0, 2.6, 1.3)).translate((x, 0)))
        rel = X.open_(cs_union(rel) ^ (g - o), 0.34)
        m = ext(g - o, 0.9, 2.1) + X.soft(rel, 2.1, 2.9)
        self.add("DRUM-2", "Bronze", _main(WR(m)).translate([0, 0, Z2]), group="walls", foot=True)
        pane = ext(g, 0.06, 0.86)
        tr = cs_union([X.line([(x, 14.4), (x + e * 5.6, 19.4)], 0.8) for x in (p * k for k in range(-2, 3)) for e in (1, -1)])
        bars = cs_union([rect(x - 0.45, 0, x + 0.45, 14.8) + rect(x - 6, 9.6, x + 6, 10.4) for x in (p * k for k in range(-2, 3))]) + tr
        rim = o - o.offset(-0.9, MIT, 4.0)
        m = pane + X.soft((bars + rim) ^ o.offset(-0.16, MIT, 4.0), 0.86, 1.66)
        m, gl = (WR(q).translate([0, 0, Z2]) for q in (m, pane))
        self.add("BOW-2", "Iron", _main(m), group="walls", render=[("Glass", gl), ("Iron", m - gl)], foot=True)
        self.canopy()
        self.say("drum")

    def canopy(self):
        z, r0, r1 = ZF + 37.0, 33.5, 49.0
        k = 61.0
        sec = lambda a, b, d=k: self.sector(d, 0, 1, a, b).slice(0.5)
        m = slab(sec(r0, r1), 0, 2.4) + slab(sec(r1 - 2.6, r1), 0, 4.4)
        L = math.radians(k) * r1
        n = 13
        q = 2 * L / n
        sc = cs_union([X.oval(q * 0.46, 3.0, (-L + q * (i + 0.5), 4.4)) for i in range(n)]) ^ rect(-L, 0.0, L, 4.4)      # scallops and beads round its edge
        m = m + WRR(X.soft(sc, 0.0, 0.8), r1)
        up = cs_union([X.burst((-L + q * (i + 0.5), 4.6), 6.4, 5, 14, 166, 1.7, 1.7, 1.5) for i in range(n)]) + rect(-L, 4.3, L, 5.6)
        up = up + cs_union([X.line([(x, 4.4), (x, 7.4)], 1.7) + circle((x, 7.9), 1.35, 20) for x in [-L + 1.35] + [-L + q * i for i in range(1, n)] + [L - 1.35]])
        up = X.open_(up ^ rect(-L, 0, L, 20), 0.4)
        m = m + WRR(ext(up, -1.8, 0.0), r1)
        bk = rect(-ARC(k), 2.3, ARC(k), 6.9)
        vine = X.scrollwork(2 * ARC(k), 4.4, 8.5).translate((-ARC(k), 2.5))
        m = m + WR(ext(bk, 0.1, 1.6) + X.soft(vine, 1.6, 2.2))
        rb = []                                                 # ribs across the top
        for d in np.linspace(-50, 50, 9):
            F = self.tangent(d, 0.0)
            rb.append(ext(rect(-0.6, 2.3, 0.6, 3.4), 36.0, 47.0).transform(F))
        m = m + union(rb)
        self.rise("CANOPY", _main(m).translate([0, 0, z]), z + 4.4, "Plum", "Bronze", group="cornice")

    def upper(self):
        """The two tiled storeys."""
        p, T = UP, T2
        inn = p.offset(-T, MIT, 4.0)
        for name, z0, z1, hd in (("WALLS-3", Z4, Z5, 0), ("WALLS-4", Z6, Z7, 1)):
            cut, bed = self.cuts(z0, z1)
            m = slab(p - inn, z0, z1)
            zs = []
            z, i = z0, 0
            while z < z1 - 1.2:
                z += (4.6, 3.0)[i % 2]
                i += 1
                if z < z1 - 1.0:
                    zs.append(z)
            gr = [slab(p.offset(1, MIT, 4.0) - p.offset(-0.3, MIT, 4.0), z - 0.2, z + 0.2) for z in zs]
            vj = []
            for F, L0, L1 in ((FRONT, U0, W), (SIDE, 0, D - U0)):
                for j, (a, b) in enumerate(zip([z0] + zs, zs + [z1])):
                    st = 11.33 if j % 2 == 0 else 8.5
                    for u in np.arange(L0 + (st / 2 if j % 4 > 1 else 0) + 2, L1 - 1, st):
                        vj.append(ext(rect(u - 0.2, a, u + 0.2, b), -0.3, 1).transform(F.A))
            m = m - union(gr) - union(vj)
            m = m + (bed ^ slab(p, z0, z1)) + slab(_sq(POST2, 2.3) ^ p.offset(-0.6, MIT, 4.0), z0, z1)
            # the drum: five tall lights between stalks that run up and burst under the roof
            h = z1 - z0
            q = 25.0
            H = 18.6
            lo = 4.4
            op = []
            rel = []
            for k in range(-2, 3):
                x = ARC(q * k)
                o = X.drum_light(x, lo, 8.4, H, hd)
                op.append(o)
                rel.append((o.offset(1.0, RND, 2.0, 24) - o))
                rel.append(X.oval(0.9, 1.3, (x, lo + H + 1.7)) + X.both(X.blade((0.8, lo + H + 1.5), 20, 4.0, 1.5, -24)).translate((x, 0)) if hd else X.burst((x, lo + H + 1.2), 4.0, 5, 6, 174, 1.3, 1.1, 1.0))
                rel.append(rect(x - 5.4, lo - 1.3, x + 5.4, lo))
            for k in range(-3, 3):
                x = ARC(q * (k + 0.5))
                if abs(x) > ARC(66):
                    continue
                rel.append(rect(x - 0.9, 0, x + 0.9, h if not hd else h - 7))
                if hd:
                    rel.append(X.burst((x, h - 9.6), 9.4, 5, 34, 146, 2.0, 2.4, 1.5))
                    rel.append(X.both(X.blade((0.4, 6.0), 66, 6.0, 1.7, 14)).translate((x, 0)))
                else:
                    rel.append(X.oval(1.6, 2.4, (x, h * 0.52)))
                    rel.append(X.both(X.blade((0.4, h * 0.52 + 2.2), 66, 5.0, 1.6, 14)).translate((x, 0)))
            o = cs_union(op)
            band = rect(-ARC(66), 0, ARC(66), h)
            m = m - WR(ext(o, -6, 4)).translate([0, 0, z0])
            m = m + WR(X.soft(X.open_(cs_union(rel) ^ (band - o), 0.36), 0.0, 1.2)).translate([0, 0, z0])
            m = m - cut - slab(_sq(POST2, 1.38), z0 - 1, z0 + 1.8)
            m = m + slab(_sq(POST2, 1.2), z1 - 0.05, z1 + (Z6 - Z5 + 1.6 if not hd else 4.0))
            self.add(name, "Tile", _main(m), group="walls")
            self.bow(name[-1], z0, z1, lo, H)
        self.say("upper")

    def bow(self, n, z0, z1, lo, H):
        """The bowed glass behind the drum's lights, one bent sheet with its bars."""
        a = ARC(62.0)
        r = R - T2 - 0.2
        k = r / R
        b = cs_union([rect(ARC(25 * q) * k - 0.45, 0.4, ARC(25 * q) * k + 0.45, 27.6) for q in range(-2, 3)]) + rect(-a * k, lo + H * 0.36, a * k, lo + H * 0.36 + 0.9) + rect(-a * k, lo + H * 0.70, a * k, lo + H * 0.70 + 0.9)
        m = X.wrap(ext(rect(-a * k, 0, a * k, z1 - z0 - 0.2), -1.4, -0.6) + X.soft(b, -0.6, 0.0), C, r)
        gl = X.wrap(ext(rect(-a * k, 0, a * k, z1 - z0 - 0.2), -1.4, -0.6), C, r)
        m, gl = (q.translate([0, 0, z0 + 0.1]) for q in (m, gl))
        self.add("BOW-" + n, "Iron", _main(m), group="inserts", render=[("Glass", gl), ("Iron", m - gl)], foot=True)

    # -------------------------------------------------------------- courses and the roof slab
    def pads(self, m, P, p, z0, z1):
        return m + slab(_sq(P, 2.6) ^ p.offset(-0.6, MIT, 4.0), z0, z1) - slab(_sq(P, 1.38), z0 - 1, z1 + 1)

    def drops(self, p, z0, z1, orn, w0, w1, streets=True, others=True):
        """``orn(L, h)`` stood against every straight face of ``p``, and bent round the drum."""
        out = []
        h = z1 - z0
        F = [(FRONT, U0 - 2.4, W), (SIDE, 0.0, D - U0 + 2.4)] if streets else []
        for f, a, b in F:
            out.append(ext(orn(b - a, h), w0, w1).transform(_at(f.A, a, z0)))
        if streets:
            L = 2 * ARC(66.0)
            out.append(WR(ext(orn(L, h).translate((-L / 2, 0)), w0, w1)).translate([0, 0, z0]))
        return union(out)

    def courses(self):
        # over the ground floor: an iron ledge, berries and leaves hanging under it in bronze
        p, i = FULL, T1 + 1.0
        z = Z1
        S = STREET
        out = lambda o: ((p.offset(o, MIT, 4.0) ^ S) + p.offset(min(o, 1.0), MIT, 4.0)) - p.offset(-i, MIT, 4.0)
        no = rect(W, -9, W + 9, D + 9)                          # flat to the neighbour
        m = slab(out(2.6) - no, z, z + 2.0) + slab(out(3.2) - no, z + 2.0, z + 2.6) + slab(out(3.8) - no, z + 2.6, z + 3.6) + slab(out(3.2) - no, z + 3.6, z + 4.0)
        m = self.pads(m, POST1, p, Z1, Z2)
        o1 = lambda L, h: X.rep(lambda q: X.oval(0.95, 1.6, (0, h)) + rect(q / 2 - 0.4, 0.9, q / 2 + 0.4, h), L, h, 4.2)
        m = m + self.drops(p, z, z + 2.01, o1, 2.0, 3.4)
        m = m - self.sector(61.6, z - 1, z + 3.05, R - 0.02, 70)      # the canopy's back stands here
        self.rise("COURSE-1", _main(m), z + 2.0, "Iron", "Bronze", flip=True)
        # the sign belt, in tile
        z = Z3
        out = lambda o, o2=1.0: ((p.offset(o, MIT, 4.0) ^ S) + p.offset(o2, MIT, 4.0)) - p.offset(-i, MIT, 4.0)
        m = slab(out(1.0, 0.6), z, z + 9.0) + union([slab(out(1.0 + 0.45 * k) - no, z + 8.4 + 0.2 * k, z + 10) for k in (1, 2, 3, 4)])
        ct = rect(COURT[0] - 9, COURT[1] - 9, W, D)
        m = m + slab((p.offset(-1.0, MIT, 4.0) - p.offset(-7.0, MIT, 4.0)) ^ ct, z, z + 8.0)      # what the court's roof lies on
        vine = X.scrollwork(2 * ARC(66), 7.0, 10.4)
        m = m + WR(X.soft(vine.translate((-ARC(66), 1.1)), 1.0, 1.8)).translate([0, 0, z])
        m = m - slab(rect(COURT[0] - 6.0, COURT[1] - 6.0, W - 2.4, D - 2.4), z + 8.0, z + 11)
        q = [(x, y) for x, y in POST2 if not (x > COURT[0] - 9 and y > COURT[1] - 9)]
        m = m + slab(_sq(q, 2.6) ^ p.offset(-0.6, MIT, 4.0), z, Z4) + slab(_sq(q, 1.2), Z4 - 0.1, Z4 + 1.6)
        m = m + slab(_sq(POST1, 2.6) ^ p.offset(-0.6, MIT, 4.0), z, z + 7.0) - slab(_sq(POST1, 1.38), z - 1, z + 6.4)
        self.add("SIGN-BELT", "Tile", _main(m), P=None, group="cornice")
        # over the third floor: a tile fillet, plum tongues under it
        p, i = UP, T2 + 1.0
        z = Z5
        out = lambda o, o2=0.8: ((p.offset(o, MIT, 4.0) ^ S) + p.offset(o2, MIT, 4.0)) - p.offset(-i, MIT, 4.0)
        m = slab(out(0.6, 0.5), z, z + 2.0) + slab(out(1.8), z + 2.0, z + 2.6) + slab(out(2.4), z + 2.6, z + 3.6)
        o3 = lambda L, h: X.rep(lambda q: X.oval(1.15, 1.7, (0, h)) - X.line([(0, h), (0, 1.0)], 0.42), L, h, 3.4)
        m = m + self.drops(p, z, z + 2.01, o3, 0.4, 1.4)
        m = self.pads(m, POST2, p, Z5, Z6)
        self.rise("COURSE-3", _main(m), z + 2.0, "Tile", "Plum", flip=True)
        # under the roof: solid leaf consoles
        z, h = Z7, Z8 - Z7
        m = slab(out(0.8, 0.6), z, z + h) + slab(out(1.6, 1.0), z + h - 1.4, z + h)
        prof = poly([(0, 0.4), (0.9, 0.4), (1.5, 1.6), (3.4, 3.2), (4.2, 4.4), (6.6, 5.0), (6.9, h), (0, h)])      # (out, up)
        br = []
        for F, a, b in ((FRONT, U0 - 1.0, W - 1.0), (SIDE, 1.0, D - U0 + 1.0)):
            n, q = X.fit(b - a, 8.5)
            for k in range(n + 1):
                u = a + q * k
                B = np.array([[F.n[0], 0, F.u[0], F.p0[0] + F.u[0] * (u - 0.9)], [F.n[1], 0, F.u[1], F.p0[1] + F.u[1] * (u - 0.9)], [0, 1.0, 0, z]])
                br.append(ext(prof, 0, 1.8).transform(B))
            leaf = X.rep(lambda q_: X.burst((q_ / 2, 0.6), 5.0, 3, 40, 140, 1.7, 1.4, 1.0), b - a, h, q)
            m = m + ext(leaf, 0.7, 1.4).transform(_at(F.A, a, z))
        for d in np.linspace(-62.5, 62.5, 11):
            B = self.tangent(d, R)
            B = np.c_[B[:, 2], B[:, 1], -B[:, 0], B[:, 3] + B[:, 0] * 0.9 + np.array([0, 0, z])]
            br.append(ext(prof, 0, 1.8).transform(B))
        m = m + union(br)
        m = self.pads(m, POST2, p, Z7, Z8 - 1.6)
        self.add("CONSOLES", "Tile", _main(m), P=print_flip(), group="cornice")
        # the slab, its soffit carved
        z = Z8
        so = 9.0
        edge = lambda o: ((p.offset(o, RND, 2.0, 90) ^ S) + p.offset(1.4, MIT, 4.0)) - p.offset(-6.0, MIT, 4.0)
        m = slab(edge(so), z + 0.8, z + 2.2) + slab(edge(so - 0.5), z + 2.19, Z9)
        sf = [slab(p.offset(1.8, MIT, 4.0) - p.offset(-3.2, MIT, 4.0), z, z + 0.81)]
        for F, a, b in ((FRONT, U0 - 1.0, W - 1.0), (SIDE, 1.0, D - U0 + 1.0)):
            sf.append(ext(X.soffit(b - a, 7.0, X.fit(b - a, 8.5)[0]), 0, 0.81).transform(np.array([[F.u[0], F.n[0], 0, F.p0[0] + F.u[0] * a + F.n[0] * 1.7], [F.u[1], F.n[1], 0, F.p0[1] + F.u[1] * a + F.n[1] * 1.7], [0, 0, 1.0, z]])))
        sf.append(X.bend(ext(X.soffit(2 * ARC(62.5), 7.0, 10).translate((-ARC(62.5), 1.7)), 0, 0.81), C, R).translate([0, 0, z]))
        m = m + union(sf)
        self.rise("ROOF-SLAB", _main(m), z + 0.8, "Tile", "Bronze", flip=True, group="roof")
        self.say("courses")

    # -------------------------------------------------------------- roofs
    def roofs(self):
        z = Z9
        p = UP
        dr = circle(C, 33.3, 160) + rect(-20, -20, U0 - 2.6, U0 - 2.6)      # none on the drum: its crown stands there
        par = (p.offset(0.2, MIT, 4.0) - p.offset(-2.4, MIT, 4.0)) - dr
        m = slab(par, z, ZP)
        for o, a in ((0.5, 1.8), (0.8, 1.4), (1.0, 1.0)):
            m = m + slab((p.offset(o, MIT, 4.0) - p.offset(-2.0 - o, MIT, 4.0)) - dr, ZP - a, ZP)
        pr = []
        for F, U in ((FRONT, [U0 + X.BAY * k for k in range(4)] + [W - 2.6]), (SIDE, [2.6] + [D - U0 - X.BAY * k for k in range(3)])):
            for u in U:
                b = ext(rect(u - 2.6, 0, u + 2.6, ZP + 1.2 - z), -2.6, 1.0) + ext(rect(u - 2.2, 0.8, u + 2.2, ZP - 2.4 - z), 0.9, 1.4)
                pr += [b.transform(_at(F.A, 0, z)), M.sphere(1.9, 24).scale((1, 1, 0.9)).transform(np.c_[F.A[:, 0], F.A[:, 2], [0, 0, 1.0], F.p0.tolist() + [ZP + 1.6] + F.A[:, 0] * u - F.A[:, 2] * 0.8])]
        m = m + ((union(pr) ^ box([-20, -20, z], [W + 20, D + 20, 300])) - slab(circle(C, 33.3, 160), z - 1, z + 30))
        cs = [c for c in m.decompose() if c.volume() > 50]
        assert len(cs) == 1, ("parapet", len(cs))
        self.add("PARAPET", "Tile", cs[0], group="roof")
        roof = p.offset(-2.8, MIT, 4.0) - circle(C, 33.1, 160)
        m = slab(roof, z, z + 1.4)
        m = m - slab(cs_union([rect(x - 0.25, -9, x + 0.25, D + 20) for x in np.arange(56, W, 16.0)]), z + 1.1, z + 2)
        self.roof = m
        # the light court's roof: gravel, its kerb and the parapet to the yard in tile
        x0, y0 = COURT
        q = rect(x0 - 5.6, y0 - 5.6, W - 2.6, D - 2.6)
        kc = (138.0, 113.0)
        kerb = X.oval(27.0, 21.0, kc, 72) - X.oval(24.6, 18.6, kc, 72)
        m = slab(rect(x0, y0, W - 2.6, D - 2.6), Z4 - 2.0, Z4) + slab(q ^ UP, Z4 - 2.0, Z4 - 0.02) + slab(kerb, Z4 - 0.1, Z4 + 2.4)
        self.rise("COURT-ROOF", _main(m), Z4 + 0.0, "Walk", "Tile", group="roof")
        pw = (rect(x0 + 0.1, y0 + 0.1, W + 0.2, D + 0.2) - rect(x0 - 1, y0 - 1, W - 2.2, D - 2.2))
        cp = (rect(x0 + 0.1, y0 + 0.1, W + 0.8, D + 0.8) - rect(x0 - 1, y0 - 1, W - 2.8, D - 2.8))
        self.add("COURT-PARAPET", "Tile", _main(slab(pw, Z4, Z4 + 4.6) + slab(cp, Z4 + 3.2, Z4 + 4.6)), P=print_flip(), group="roof")
        for n, c, m in zip(("SKYLIGHT-GLASS", "SKYLIGHT-RIBS"), ("Plum", "Bronze"), X.skylight(24.2, 18.2, 13.0)):
            self.add(n, c, m.translate([kc[0], kc[1], Z4 + 0.1]), group="roof")
        self.crown()
        self.tearoom()
        self.stairhead()
        m = self.roof
        for q in self.pock:
            m = m - q
        self.add("ROOF", "Walk", _main(m), group="roof")
        self.say("roofs")

    def crown(self):
        z = Z9
        b, l, u, f = X.crown()
        T = lambda m, h: m.translate([C[0], C[1], z + h])
        self.add("CROWN-DRUM", "Tile", T(b, 0.0), P=print_flip(), group="roof")
        self.add("CROWN-LEAVES", "Bronze", T(l, 8.0), group="roof")
        self.add("CROWN-BUD", "Plum", T(u, 8.0), group="roof")
        self.add("CROWN-MAST", "Bronze", T(f, 8.0), group="roof", foot=True)

    def tearoom(self):
        z = Z9 + 1.4
        x0, y0 = 104.0, 26.0
        core, pl = X.glasshouse()
        self.add("TEA-ROOM", "Tile", core.translate([x0, y0, z - 0.6]), group="roof")
        self.pock.append(slab(core.slice(1.0).offset(0.15, MIT, 4.0), -0.6, 5).translate([x0, y0, z]))
        for n, A, m in pl:
            B = np.array(A, float)
            B[:, 3] += (x0, y0, z)
            self.flat("TEA-ROOM-" + n, B, m, h=1.0, c0="Iron", c1="Bronze", group="roof")

        for i, (x, y) in enumerate(((94.0, 26.0), (94.0, 52.0), (108.0, 64.0), (132.0, 64.0), (156.0, 64.0))):
            self.rise(f"PLANTER-{i + 5}", X.planter().translate([x, y, z - 0.6]), z - 0.6 + 6.0, "Bronze", "Plum", group="roof")
            self.pock.append(slab(circle((x, y), 3.85, 48), z - 0.6, z + 5))

    def stairhead(self):
        z = Z9 + 1.4
        b, l = X.stairhead(23.0, 15.0, 15.0)
        x, y = 37.0, D - 11.6
        self.add("STAIR-HEAD", "Tile", b.translate([x, y, z - 0.6]), group="roof")
        self.add("STAIR-ROOF", "Iron", l.translate([x, y, z - 0.6 + 15.0]), group="roof")
        self.pock.append(slab(b.slice(0.3).offset(0.15, MIT, 4.0), -0.6, 5).translate([x, y, z]))

    # -------------------------------------------------------------- signs, dock, street
    def signs(self):
        for F, u, L, n in ((FRONT, (U0 + W) / 2, 132.0, "FRONT"), (SIDE, (D - U0) / 2, 100.0, "SIDE")):
            self.flat("SIGN-" + n, _at(F.A, u - L / 2, Z3 + 0.05, 1.0), X.sign("LOCKRIDGE & VANE", L, 8.5, 6.3, wide=0.98), group="cornice")
        self.flat("SIGN-WALL", _at(PARTY.A, 20.0, 9.0), X.wall_sign(112.0, 58.0), group="walls")

    def yard(self):
        x0, x1, xc = 76.0, 142.0, 106.0                         # the dock, its door
        y0 = D + 0.15
        m, _ = X.dock(x1 - x0, 17.0, 9.0)
        self.add("DOCK", "Walk", m.translate([x0, y0, ZF]), group="dock")
        self.flat("BAY-DOOR", _at(REAR.A, W - xc, ZF + 9.05), X.bay_door(24.0, 24.0), h=1.6, c0="Iron", c1="Bronze", group="dock")
        self.flat("SIGN-GOODS", _at(REAR.A, W - xc - 22.0, Z2 + 3.0), X.sign("GOODS IN", 44.0, 8.0, 5.6, dress=False), group="dock")
        cn = X.dock_canopy(40.0, 13.0).transform(np.array([[1.0, 0, 0, xc], [0, 1.0, 0, D], [0, 0, 1.0, 41.0]]))
        self.add("DOCK-CANOPY", "Iron", cn, P=print_flip(), group="dock")
        self.flat("BACK-DOOR", _at(REAR.A, W - 60.4, ZF), X.back_door(), h=1.6, c0="Iron", c1="Bronze", group="dock")
        # the goods hoist, over its loading door on the second floor
        self.flat("HATCH", _at(REAR.A, 24.0, Z2 + 4.0), X.hatch(), h=1.6, c0="Iron", c1="Bronze", group="dock")
        h = X.hoist().transform(np.array([[-1.0, 0, 0, W - 24.0], [0, 1.0, 0, D], [0, 0, 1.0, Z2 + 16.4]]))
        self.add("HOIST", "Iron", h if h.volume() > 0 else h.mirror((0, 0, 1)), A=REAR.A, group="dock")
        for n, m, x, y, r, col, ch in X.freight():
            m = m.rotate([0, 0, r]).translate([x0 + x, y0 + y, ZF + (9.0 if y < 13 else 0.0)])
            self.kitadd(n, m, col, ch)

    def kitadd(self, n, m, col, ch):
        z = m.bounding_box()[2]
        if ch:
            self.rise(n, m, z + ch[0], col, ch[1], group="street")
        else:
            self.add(n, col, m, group="street")

    def site(self):
        g = (rect(C[0], -13, W + 1.0, D + 44) + rect(-13, C[1], W + 1.0, D + 44) + circle(C, R + 14.0, 160))
        inn = FULL.offset(-7.0, MIT, 4.0)
        m = slab(g - inn, 0, ZF)
        m = m - slab(FULL.offset(0.15, MIT, 4.0) - FULL.offset(-T1 - 0.15, MIT, 4.0) + ((DR - circle(C, 29.8, 120)) ^ rect(-9, -9, 47, 47)) + (_sq(POST1, 2.45) ^ FULL), Z0, ZF + 1)
        j = X.paving(g, FULL, C, R, D)
        m = m - slab(j, ZF - 0.4, ZF + 1)
        self.add("PAVEMENT", "Walk", _main(m), group="foundation")
        for i, (x, y) in enumerate(((U0 + 0.4, -8.0), (U0 + 2 * X.BAY, -8.0), (-8.0, U0 + 0.4), (-8.0, U0 + 2 * X.BAY))):
            self.rise(f"PLANTER-{i + 1}", X.planter().translate([x, y, ZF]), ZF + 6.0, "Bronze", "Plum", group="street")


def WRR(m, r):
    """Bent round the drum at the radius ``r``, u measured along that radius."""
    return X.wrap(m, C, r)


def build():
    m = Store()
    m.lower()
    m.fronts()
    m.drum()
    m.upper()
    m.courses()
    m.roofs()
    m.signs()
    m.yard()
    m.site()
    m.kit.drop_specks()
    return m.kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUTD = os.path.join(HERE, "..", "..", "out", "lockridge")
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
    kit.render_npz(os.path.join(OUTD, "lockridge.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUTD, "kit"), layer=0.2)
        slice_check(os.path.join(OUTD, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
