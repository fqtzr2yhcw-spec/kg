"""The Corrigan Breaker: an original HO-scale (1:87.1) anthracite breaker of about 1900 that stands over its loading track; building 127 of the
city, railroad and landmark batch. Its ornament and machinery are hoarch.breaker.

A building shaped by gravity. Mine cars climb the plane behind on a timber trestle to the dump at the top; the coal falls through the head
house and down three roofs like a flight of stairs, rolls, screens and picking floors one under the other, to pockets that stand on ten legs
over a track. That track is your own: the way through is straight, 57 mm wide and more than 80 mm high over the railhead. Barn boards
and corrugated iron by turns, a different timber or iron band at every floor and a different eave to every roof; chutes, counterweights and
levers at the pockets; a cyclone, a covered conveyor from roof to roof, a boiler house with two stacks, cribbing, culm, and a mule.

usage: python3 -m hoarch.buildings.corrigan [check] [export]
"""
# Front (the loading track) faces -y; the plane climbs behind from the west corner; every tier's low, sunny end looks west.
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from hoarch import breaker as B
from hoarch.core import box, circle, cs_union, facades_of, frame, inv34, poly, rect, revolve, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block
from hoarch.storybook import peel_foot

MIT, RND = JoinType.Miter, JoinType.Round
NAME = "The Corrigan Breaker"
COLORS = {"Red": "#9D2235", "Gray": "#A6A9AA", "Rust": "#AA6443", "Tan": "#E8DBB7", "Walnut": "#4F3F24", "Iron": "#43403D", "Coal": "#1A1A1A", "Cinder": "#7D6556", "Windows_Tan": "#E8DBB7"}
RENDER_MAT = {"Red": "cored", "Gray": "cogray", "Rust": "corust", "Tan": "cotan", "Walnut": "cowalnut", "Iron": "coiron", "Coal": "cocoal", "Cinder": "cocinder", "Windows_Tan": "cotan", "Glass": "glass"}
_R = {"Red": (0.85, 0.0), "Gray": (0.55, 0.15), "Rust": (0.8, 0.0), "Tan": (0.8, 0.0), "Walnut": (0.9, 0.0), "Iron": (0.5, 0.3), "Coal": (0.45, 0.0), "Cinder": (1.0, 0.0)}
PALETTE = {RENDER_MAT[k]: [COLORS[k], r, m] for k, (r, m) in _R.items()}
SASH = "Windows_Tan"
VIEWS = {"hero": [-36, 15, 70, 0.66, [2, 0, -15]], "steps": [-36, 15, 70, 1.0, [0, 0, -8]], "front": [0, 7, 85, 0.62, [0, 0, -2]], "rear": [152, 14, 70, 0.69, [0, 0, -10], None, {"key": [172, 38]}],
         "pockets": [-48, 1, 85, None, [168, 28, 98], 430], "roofs": [-52, 26, 85, None, [96, 110, 120], 520], "mule": [-66, 7, 85, None, [12, 122, 32], 330], "east": [62, 12, 85, None, [205, 110, 110], 800], "aerial": [-30, 42, 70, 0.72, [0, 0, 0]]}

# ------------------------------------------------------------------ the plan and the heights
ZG, ZF = 2.4, 10.0
X = (10.0, 64.0, 118.0, 172.0, 226.0)              # each step takes 54 mm
YF, YR = 77.0, 156.0                               # the front and the rear
YF1, YR1 = 81.0, 152.0                             # the lowest step stands in from both
YRH = 146.0                                        # behind the head house, where the dump leans on it
TIERS = {"A": (10.0, 52.0), "B": (56.0, 104.0), "C": (108.0, 158.0), "D": (162.0, 208.0)}
SL, SH = 0.42, 0.62                                # the steps' slope, the head house's
T = 1.6
SK = 1.05                                          # what a skin may stand proud, and a little air
PLAN = {"A": rect(X[0], YF1, X[1], YR1) + rect(X[1], YF, X[3], YR) + rect(X[3], YF, X[4], YRH), "B": rect(X[1], YF, X[3], YR) + rect(X[3], YF, X[4], YRH),
        "C": rect(X[2], YF, X[3], YR) + rect(X[3], YF, X[4], YRH), "D": rect(X[3], YF, X[4], YRH)}
ZF_, S1, RJ, ZE = ZF, 52.0, 4.0, 208.0
# the pockets: a floor on ten legs, the track between them
PX = (X[2], X[4])
PST = np.linspace(PX[0] + 3.4, PX[1] - 3.4, 5)
YP = (6.0, 70.0)                                   # the rows of legs
LEG = 5.0
ZP, ZP1 = 113.0, 115.4                             # the pocket floor
PH0 = 12.4                                         # the pocket house's front
SP, ZPB = 0.176, 149.8                             # its roof: the slope, the top of its back wall
TRACK = (YP[0] + LEG / 2, YP[1] - LEG / 2)         # between the rows' faces; the legs' collars leave 57.6
YT = 38.0                                          # the track's centre: nothing stands within 28.5 of it, all along the base
# the plane
P0, PS = (10.0, 6.4), 0.908
YI = 178.5
ZFL = lambda x: P0[1] + PS * (x - P0[0])
XC0, XG0, XG1 = 10.0, 66.0, 182.2                  # the crib, the covered part
YTR = (YI - 8.5, YI + 8.5)                         # the trestle's two frames, 3 mm thick
AN = (182.4, YRH + 1.2, 226.4, 193.0)              # the dump house at the top
ZAF, ZAW = 162.4, 194.0
SA = 0.5
BH = (158.0, 201.0, 232.0, 232.0)                  # the boiler house
ZBW, SB = 32.0, 0.5
STK = (178.0, 212.0)
YB = (BH[1] + BH[3]) / 2
SC = (14.0, 69.2, 44.0, 79.95)                      # the scale house
SHN = (84.0, 205.0, 106.0, 223.0)                  # the footman's shanty

JOINTA = dict(pitch=4.4, margin=0.0, layers=[dict(kind="course", h=2.0, orn="joistends"), dict(kind="crown", h=2.0, orn="angleiron")])
JOINTB = dict(pitch=13.5, margin=0.0, layers=[dict(kind="course", h=3.0, orn="tierodplates"), dict(kind="crown", h=1.0, orn="channelflange")])
JOINTC = dict(pitch=21.0, margin=0.0, layers=[dict(kind="course", h=3.2, orn="fishplates"), dict(kind="crown", h=0.8, orn="splicedstringer")])
EAVE1 = dict(pitch=4.8, margin=0.0, layers=[dict(kind="frieze", h=2.6, orn="raftertails"), dict(kind="crown", h=1.6, orn="notchedbarge")])
EAVE2 = dict(pitch=10.0, margin=0.0, layers=[dict(kind="frieze", h=3.4, orn="ironshodpurlins"), dict(kind="crown", h=1.6, orn="corrugatedfascia")])
EAVE3 = dict(pitch=9.0, margin=0.0, layers=[dict(kind="frieze", h=2.8, orn="ventedboxing"), dict(kind="crown", h=1.6, orn="cleatedboards")])
EAVEHEAD = dict(pitch=8.6, margin=0.0, layers=[dict(kind="frieze", h=5.6, orn="boltedknees"), dict(kind="crown", h=1.6, orn="plankedge")])
EAVEPOCKET = dict(pitch=6.4, margin=0.0, layers=[dict(kind="frieze", h=2.6, orn="strapstairs"), dict(kind="crown", h=1.6, orn="lappedfascia")])


def wall_frame(side, plane, c, z):
    if side in "FR":
        s = 1.0 if side == "F" else -1.0
        return frame([c, plane, z], [s, 0, 0], [0, 0, 1], [0, -s, 0])
    s = 1.0 if side == "E" else -1.0
    return frame([plane, c, z], [0, s, 0], [0, 0, 1], [s, 0, 0])


def _mul(A, B_):
    A, B_ = np.vstack([A, [0, 0, 0, 1.0]]), np.vstack([B_, [0, 0, 0, 1.0]])
    return (A @ B_)[:3]


def outline(cs):
    """A plan's corners, without the points that lie along a straight side."""
    P = max((np.asarray(p) for p in cs.to_polygons()), key=len)
    a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    return [tuple(p) for p, k in zip(P, np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])) if k > 1e-6]


def _block(name, cs, z0, z1):
    return Block(name, outline(cs), z0, z1)


BLOCKS = [_block("tier-" + k, PLAN[k], *TIERS[k]) for k in "ABCD"]
BLOCKS += [Block("pockets", [(PX[0], PH0), (PX[1], PH0), (PX[1], YF - 1.2), (PX[0], YF - 1.2)], ZP1, 138.0), Block("dump", [(AN[0], AN[1]), (AN[2], AN[1]), (AN[2], AN[3]), (AN[0], AN[3])], ZAF, ZAW),
           Block("boilers", [(BH[0], BH[1]), (BH[2], BH[1]), (BH[2], BH[3]), (BH[0], BH[3])], ZG, ZBW), Block("scale", [(SC[0], SC[1]), (SC[2], SC[1]), (SC[2], SC[3]), (SC[0], SC[3])], ZG, 30.0),
           Block("shanty", [(SHN[0], SHN[1]), (SHN[2], SHN[1]), (SHN[2], SHN[3]), (SHN[0], SHN[3])], ZG, 21.0)]


def _windows():
    """[(name, spec, block, side, plane, centre, sill)]"""
    s, W = B.strip, []
    add = lambda n, q, b, side, pl, c, z: W.append((n, q, b, side, pl, c, z))
    add("WIN-A-scale", s(2, 2, 9.4, "plank", 1), "tier-A", "F", YF1, 32.0, 37.6)
    add("WIN-A-front", s(3, 3, 13.6, "plank", 2), "tier-A", "F", YF, 101.0, 25.0)
    add("WIN-A-track", s(3, 3, 13.6, "plank", 3), "tier-A", "F", YF, 160.0, 25.0)
    add("WIN-A-west", s(3, 3, 13.6, "plank", 4), "tier-A", "W", X[0], 104.0, 25.0)
    add("WIN-A-east", s(2, 3, 13.6, "plank", 5), "tier-A", "E", X[4], 132.0, 25.0)
    add("WIN-A-rear", s(3, 3, 13.6, "plank", 6), "tier-A", "R", YR, 94.0, 25.0)
    add("WIN-A-yard", s(2, 3, 13.6, "plank", 7), "tier-A", "R", YRH, 212.0, 25.0)
    add("WIN-B-front", s(3, 3, 13.6, "tin", 11), "tier-B", "F", YF, 91.0, 73.0)
    add("WIN-B-track", s(3, 3, 13.6, "tin", 12), "tier-B", "F", YF, 172.0, 73.0)
    add("WIN-B-rear", s(3, 3, 13.6, "tin", 13), "tier-B", "R", YR, 92.0, 73.0)
    add("WIN-B-plane", s(2, 3, 13.6, "tin", 14), "tier-B", "R", YR, 146.0, 73.0)
    add("WIN-B-yard", s(2, 3, 13.6, "tin", 15), "tier-B", "R", YRH, 199.0, 73.0)
    add("WIN-B-east", s(2, 3, 13.6, "tin", 16), "tier-B", "E", X[4], 92.0, 73.0)
    add("WIN-B-west", s(4, 2, 9.0, "gutter", 17), "tier-B", "W", X[1], 101.0, 87.0)
    add("WIN-C-rear", s(2, 3, 13.6, "flap", 21), "tier-C", "R", YR, 145.0, 128.0)
    add("WIN-C-yard", s(2, 3, 13.6, "flap", 22), "tier-C", "R", YRH, 199.0, 128.0)
    add("WIN-C-east", s(3, 3, 13.6, "flap", 23), "tier-C", "E", X[4], 122.0, 128.0)
    add("WIN-C-west", s(4, 2, 9.0, "gutter", 24), "tier-C", "W", X[2], 129.0, 141.0)
    add("WIN-D-front", s(2, 5, 19.0, "channel", 31), "tier-D", "F", YF, 199.0, 171.4)
    add("WIN-D-east", s(3, 5, 20.0, "channel", 32), "tier-D", "E", X[4], 111.5, 177.0)
    add("WIN-D-west", s(3, 2, 9.0, "gutter", 33), "tier-D", "W", X[3], 116.4, 190.6)
    add("WIN-pocket", s(5, 2, 7.0, "stud", 41), "pockets", "F", PH0, (PX[0] + PX[1]) / 2 + 6, 126.0)
    add("WIN-pocket-west", s(2, 2, 7.0, "stud", 42), "pockets", "W", PX[0], 43.6, 125.0)
    add("WIN-pocket-east", s(2, 2, 7.0, "stud", 43), "pockets", "E", PX[1], 43.6, 125.0)
    add("WIN-dump", s(2, 3, 13.6, "flap", 51), "dump", "R", AN[3], 204.4, 172.0)
    for i, x in enumerate((171.5, 188.0, 204.5)):
        add(f"WIN-boiler-{i + 1}", B.window_boiler(7.4, 11.6, 2.2, 2, 3), "boilers", "R", BH[3], x, 11.0)
    add("WIN-boiler-4", B.window_boiler(7.4, 11.6, 2.2, 2, 3), "boilers", "E", BH[2], 209.0, 11.0)
    add("WIN-scale", s(2, 2, 7.0, "gutter", 61), "scale", "F", SC[1], 29.0, 10.2)
    add("WIN-shanty", s(1, 2, 7.0, "tin", 71), "shanty", "E", SHN[2], 214.0, 9.4)
    return W


WINS = _windows()


def _ops():
    out = []
    for n, q, b, side, pl, c, z in WINS:
        blk = next(k for k in BLOCKS if k.name == b)
        p = (c, pl) if side in "FR" else (pl, c)
        e, u = blk.locate(*p)
        out.append(SimpleNamespace(name=n, kind="window", block=blk, edge=e, u=u, v0=z - blk.z0, spec=dict(cut=q["cut"], landing=q["seat"])))
    return out


OPENINGS = _ops()


# ------------------------------------------------------------------ helpers
def _dots(P, r):
    return cs_union([circle(p, r, 24) for p in P])


def _sq(P, r):
    return cs_union([rect(x - r, y - r, x + r, y + r) for x, y in P])


def _corners(plan, d=4.4):
    """Points inside the plan's outer corners, where the pins stand."""
    P = np.asarray(outline(plan))
    out = []
    n = len(P)
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        u, v = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
        if u[0] * v[1] - u[1] * v[0] > 0.5 and np.linalg.norm(b - a) > 8 and np.linalg.norm(c - b) > 8:
            out.append(tuple(b - u * d + v * d))
    return out


# the pins between the tiers, by joint
PINS = {"A": [(68.4, 81.4), (221.6, 81.4), (221.6, 141.6), (68.4, 151.6), (167.6, 151.6)], "B": [(122.4, 81.4), (221.6, 81.4), (221.6, 141.6), (122.4, 151.6), (167.6, 151.6)],
        "C": [(176.4, 81.4), (221.6, 81.4), (221.6, 141.6), (176.4, 141.6)]}
R90 = np.array([[0, -1.0, 0, 0], [1.0, 0, 0, 0], [0, 0, 1.0, 0]])          # a slope that climbs +x, turned to climb +y
R180 = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, 1.0, 0]])
I3 = np.eye(4)[:3]


class Breaker:
    def __init__(self):
        self.kit = Kit(NAME, COLORS, RENDER_MAT)
        self.t0 = time.time()
        self.cuts, self.seats = {}, {}
        for n, q, b, side, pl, c, z in WINS:
            A = wall_frame(side, pl, c, z)
            self.insert(n, q, A, group={"pockets": "pockets", "dump": "plane", "boilers": "boilerhouse", "scale": "extras", "shanty": "extras"}.get(b, "inserts"))
            self.cuts.setdefault(b, []).append(ext(q["cut"], -4.2, 3.0).transform(A))
            self.seats.setdefault((b, side, pl), []).append((q["seat"], c, z))

    def say(self, *a):
        print(*a, round(time.time() - self.t0, 1), flush=True)

    def insert(self, n, q, A, key=None, group="inserts"):
        body = q["insert"] - q["glass"]
        self.kit.add(n, SASH, q["insert"].transform(A), P=inv34(A), group=group, key=key, render=[("Glass", q["glass"].transform(A)), (SASH, body.transform(A))])

    def add(self, name, colour, m, A=None, flip=False, group="", h=None, c1=None, key=None, foot=False, world=None):
        """``m`` drawn in the frame ``A`` (or as it stands), printed on its w = lowest face (``flip``: highest); above ``h`` in the print it is ``c1``."""
        A = I3 if A is None else A
        P = _mul(print_flip(), inv34(A)) if flip else inv34(A)
        W = m.transform(A) if world is None else world
        ch = rd = None
        if h is not None:
            h = round(round(h / 0.2) * 0.2, 1)
            b = m.bounding_box()
            z = b[5] - h if flip else b[2] + h
            hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z + (-0.004 if flip else 0.004))
            a, q = (hi, lo) if flip else (lo, hi)
            ch, rd = (h, c1), [(colour, a.transform(A)), (c1, q.transform(A))]
        p = self.kit.add(name, colour, W, P=P, group=group, change=ch, render=rd, key=key)
        if foot:
            p.foot = peel_foot if foot is True else (lambda q: peel_foot(q, reach=float(foot)))
        return p

    # -------------------------------------------------------------- the walls
    def face_seats(self, blk, side, pl, z0, grow=0.25):
        """The bare places on a wall for the frames of its windows, in (along, up) with along in the wall's own sense."""
        s = 1.0 if side in "FE" else -1.0
        sh = [rect(s * c - w / 2 - 0.1, z - z0 - 0.1, s * c + w / 2 + 0.1, z - z0 + h + 0.1) for k, sd, p, c, z, w, h in self.SHEETS if (("tier-" + k, sd) == (blk, side) and abs(p - pl) < 0.1)]
        return sh + [q.offset(grow, MIT, 4.0).translate((s * c, z - z0)) for q, c, z in self.seats.get((blk, side, pl), [])]

    SHEETS = [("A", "F", YF1, 53.4, 21.0, 9.0, 11.0), ("A", "F", YF, 128.0, 27.0, 12.6, 14.0), ("A", "W", X[0], 124.6, 27.0, 9.0, 12.0), ("A", "R", YR, 122.0, 30.0, 12.6, 13.0), ("B", "F", YF, 111.4, 59.0, 9.0, 13.0),
              ("B", "R", YR, 120.0, 82.0, 12.6, 14.0), ("C", "R", YR, 125.0, 114.0, 10.8, 13.0), ("D", "F", YF, 180.6, 187.0, 10.8, 12.0), ("D", "E", X[4], 137.6, 167.0, 10.8, 14.0), ("D", "W", X[3], 138.4, 190.0, 9.0, 12.0)]

    def sheets(self):
        """Loose sheets nailed over bad places: new gray iron on the boards, rusty iron on the gray."""
        for i, (k, side, pl, c, z, w, h) in enumerate(self.SHEETS):
            self.add(f"SHEET-{i + 1}", "Gray" if k in "AC" else "Rust", B.sheet(w, h, i), wall_frame(side, pl, c, z), group="walls")

    def tier(self, k, colour, slope=None, skin="board", part=None, sill=None, extra=()):
        """A storey's walls in one ring: ``slope`` = (x0, x1) where its front and rear climb with a roof. ``extra`` = (side, plane, bare shape in (along, up from 0))."""
        plan, (z0, z1), blk = PLAN[k], TIERS[k], "tier-" + k
        zb = z0 - 0.8 if k == "A" else z0
        ring = plan - B.off(plan, -T)
        m = slab(ring, zb, z1)
        if slope:
            a, b = slope
            q = slab(ring ^ rect(a, 0, b - SK, 300), z0, z1 + 40).trim_by_plane([SL, 0, -1.0] / np.hypot(SL, 1.0), (SL * a - z1) / math.hypot(SL, 1.0))
            m = m + q
        inn = B.off(plan, -T + 0.3)
        below = {"B": "A", "C": "B", "D": "C"}.get(k)
        for c, src in ((k, "up"), (below, "down")):
            if c in PINS:
                P = PINS[c]
                if src == "up":
                    m = m + slab(_sq(P, 2.4) ^ inn, zb, z1) + slab(_dots(P, 1.4), z1 - 0.05, z1 + 4.0 + 1.6)
                else:
                    m = (m + slab(_sq(P, 2.6) ^ inn, zb, z0 + 7)) - slab(_dots(P, 1.6), z0 - 1, z0 + 1.8)
        for x in (part or ()):                                   # a partition under the wall of the next step, an arch-shaped hole in it
            y0, y1 = (YF, YR) if x < X[3] else (YF, YRH)
            p = box([x, y0 + 0.5, zb], [x + 1.6, y1 - 0.5, z1])
            hole = poly([(y0 + 14, -1), (y1 - 14, -1), (y1 - 14, zb + 8), ((y0 + y1) / 2, zb + 8 + (y1 - y0) / 2 - 14), (y0 + 14, zb + 8)]) if z1 - zb > 34 else CS()
            p = p - M.extrude(hole, 9).transform(np.array([[0, 0, 1.0, x - 3], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
            m = m + p
        # its skins
        fn = {"board": B.board_skin, "iron": B.iron_skin}[skin]
        sk, crn = [], []
        for i, f in enumerate(facades_of(outline(plan), z0)):
            if f.L < 1:
                continue
            n = f.n
            side = "F" if n[1] < -0.5 else ("R" if n[1] > 0.5 else ("E" if n[0] > 0.5 else "W"))
            pl = f.p0[1] if side in "FR" else f.p0[0]
            o = f.p0[0] if side in "FR" else f.p0[1]
            s = 1.0 if side in "FE" else -1.0
            reg = rect(0, 0, f.L, z1 - z0)
            if slope and side in "FR":
                a, b = slope
                w = [(a, z1 - z0 - 0.1), (b - SK, z1 - z0 - 0.1), (b - SK, z1 - z0 + SL * (b - SK - a)), (a, z1 - z0)]
                w = poly([(s * (x - o), v) for x, v in (w if s > 0 else w[::-1])]) ^ rect(0, 0, f.L, 99)
                reg = reg + w
            bare = [q.translate((-s * o, 0)) for q in self.face_seats(blk, side, pl, z0)]
            bare += [q.translate((-s * o, 0)) for sd, p, q in extra if sd == side and abs(p - pl) < 0.1]
            keep = cs_union(bare) if bare else None
            if sill:
                keep = (keep or CS()) + rect(-1, -9, 999, sill)
                sil = rect(0, 0, f.L, sill) - (cs_union(bare) if bare else CS())
                jt = cs_union([rect(u - 0.25, 0, u + 0.25, sill) for u in np.arange(17.0, f.L - 8, 23.0)])
                bl = cs_union([circle((u + d, sill / 2), 0.8, 6) for u in np.arange(17.0, f.L - 8, 23.0) for d in (-2.2, 2.2)])
                sk.append((ext(sil - jt, -0.3, 0.7) + ext(bl ^ sil, 0.6, 1.1)).transform(f.A))
            if f.L > 6:
                sk.append(fn(reg, seed=(ord(k) * 31 + ord(side) * 7 + int(pl)) % 997, keep=keep).transform(f.A))
            # a corner board, or a bent sheet, at both ends
            cw = 1.9 if skin == "board" else 1.5
            c = rect(-0.95, 0, cw, 300) + rect(f.L - cw, 0, f.L + 0.95, 300)
            c = c ^ (reg + reg.translate((0.94, 0)) + reg.translate((-0.94, 0)))
            if keep is not None and bare:
                c = c - cs_union(bare)
            crn.append(ext(c, -0.3, 0.95).transform(f.A))
        keepin = slab(B.off(plan, 1.0), 0, 400) - slab(B.off(plan, -0.4), 0, 400)
        lim = slab(B.off(plan, 1.0), zb, z1 + 40)
        m = m + (union(sk + crn) ^ keepin ^ lim)
        if slope:
            a, b = slope                                         # nothing of the lower tier may stand where the next step's skin is, or over the eave
            m = m - box([b - SK, 0, z1 + 0.01], [b + 0.3, 400, z1 + 40]) - _prism(poly([(a - 3, z1 - 3 * SL - 0.02), (b - SK, z1 + SL * (b - SK - a) - 0.02), (b - SK, z1 + 60), (a - 3, z1 + 60)]), "y")
        m = m - union(self.cuts.get(blk, []))
        nm = "WALLS-" + k
        if sill:
            self.add(nm, "Walnut", B.main_(m), group="walls", h=z0 + sill - zb, c1=colour)
        else:
            self.add(nm, colour, B.main_(m), group="walls")

    def walls(self):
        door = lambda c, w, h: rect(c - w / 2, -9, c + w / 2, h)
        R = lambda c, w, h: rect(-c - w / 2, -9, -c + w / 2, h)
        self.tier("A", "Red", (X[0], X[1]), "board", part=(X[1], X[2]), sill=5.0,
                  extra=[("F", YF, door(74.0, 15.6, 23.0)), ("F", YF, door(204.6, 27.0, 29.6)), ("W", X[0], R(138.0, 15.0, 22.4)), ("R", YR, R(142.0, 27.0, 29.6)), ("R", YRH, R(188.0, 15.6, 23.0)), ("E", X[4], door(90.9, 15.6, 23.0))])
        rf = lambda y0, y1, z: rect(-y1, -9, -y0, z)
        self.tier("B", "Gray", (X[1], X[2]), "iron", part=(X[2],), extra=[("E", X[4], door(134.0, 15.6, 23.0)), ("F", YF, rect(PX[0] - 1, 47.0, 400, 99)), ("W", X[1], self.conv_seat(0))])
        self.tier("C", "Red", (X[2], X[3]), "board", part=(X[3],), extra=[("E", X[4], door(86.2, 15.6, 23.0)), ("F", YF, rect(PX[0] - 1, -9, 400, ZPB + 4.2 - TIERS["C"][0])), ("W", X[2], self.conv_seat(1))])
        self.headwalls()
        self.sheets()
        self.say("walls")

    def conv_seat(self, i):
        return CS()

    def headwalls(self):
        """The head house: iron, a gable at each end."""
        k, plan, (z0, z1) = "D", PLAN["D"], TIERS["D"]
        xm, hw = (X[3] + X[4]) / 2, (X[4] - X[3]) / 2
        top = z1 + SH * hw
        ring = plan - B.off(plan, -T)
        m = slab(ring, z0, z1)
        gb = poly([(X[3], z1 - 0.1), (X[4], z1 - 0.1), (X[4], z1), (xm, top), (X[3], z1)])
        TO = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
        for y in (YF, YRH - T):
            m = m + B._pos(M.extrude(gb, T).translate([0, 0, y]).transform(TO))
        inn = B.off(plan, -T + 0.3)
        P = PINS["C"]
        m = (m + slab(_sq(P, 2.6) ^ inn, z0, z0 + 7)) - slab(_dots(P, 1.6), z0 - 1, z0 + 1.8)
        sk = []
        for side, pl, L, o, s in (("F", YF, 54.0, X[3], 1.0), ("E", X[4], YRH - YF, YF, 1.0), ("W", X[3], YRH - YF, YRH, -1.0), ("R", YRH, 54.0, X[4], -1.0)):
            f = wall_frame(side, pl, o, z0)
            reg = rect(0, 0, L, z1 - z0)
            if side in "FR":
                reg = reg + poly([(0, z1 - z0 - 0.1), (L, z1 - z0 - 0.1), (L, z1 - z0), (L / 2, top - z0), (0, z1 - z0)])
            bare = [q.translate((-s * o, 0)) for q in self.face_seats("tier-D", side, pl, z0)]
            if side == "R":
                bare.append(rect(-9, -9, 99, ZAW + SA * 24 + 6 - z0))
            c = (rect(-0.95, 0, 1.5, 300) + rect(L - 1.5, 0, L + 0.95, 300)) ^ (reg + reg.translate((0.94, 0)) + reg.translate((-0.94, 0)))
            kp = cs_union(bare) if bare else CS()
            sk.append((B.iron_skin(reg, seed=90 + ord(side), keep=kp) + ext(c - kp, -0.3, 0.95)).transform(f))
        m = m + (union(sk) ^ (slab(B.off(plan, 1.0), z0, 400) - slab(B.off(plan, -0.4), 0, 400)))
        m = m - union(self.cuts["tier-D"]) - _over(xm, top, SH, "y")
        self.add("WALLS-D", "Gray", B.main_(m), group="walls")

    # -------------------------------------------------------------- the bands between the tiers
    def band(self, k, c0, c1, h, profile, orn, flip):
        """A ring over tier ``k``: ``profile`` = [(out, z0, z1)] in c0 or c1, ``orn(L, h)`` what stands on it."""
        z = TIERS[k][1]
        up = {"A": "B", "B": "C", "C": "D"}[k]
        plan = PLAN[up]
        inn = B.off(plan, -T - 1.0)
        m = union([slab(B.off(plan, o) - inn, z + a, z + b) for o, a, b in profile])
        P = PINS[k]
        m = (m + slab(_sq(P, 2.6) ^ B.off(plan, -0.6), z, z + 4.0))
        od = []
        for f in facades_of(outline(plan), z):
            if f.L > 8:
                od.append(orn(f.L).transform(f.A))
        m = m + (union(od) - slab(inn, 0, 400))
        x0 = X["ABC".index(k)]
        step = "ABC".index(k)
        x1 = X[step + 1]
        ya, yb = (YF1, YR1) if step == 0 else (YF, YR)
        gone = box([0, ya - SK, z - 1], [x1 - 0.001, yb + SK, z + 9])          # the band is flush where the lower step's roof leans on this wall
        m = m - gone - slab(_dots(P, 1.6), z - 1, z + 9)
        x = X[4]                                                 # and where the stair's landings and the dump come up to it
        for b in {"A": [(x, 121.5, x + 9, 142.9)], "B": [(x, 60.0, x + 9, 98.6)], "C": [(182.0, YRH, 400, 160.0)]}[k]:
            m = m - box([b[0], b[1], z - 1], [b[2], b[3], z + 9])
        self.add("BAND-" + k, c0, B.main_(m), flip=flip, group="cornice", h=h, c1=c1)

    def bands(self):
        j = lambda L: B.joist_ends(L, 2.41, -0.5, 2.4)
        self.band("A", "Tan", "Walnut", 1.6, [(0.0, 0.0, 4.0), (2.9, 2.4, 3.0), (3.4, 2.99, 4.0)], j, True)
        tp = lambda L: B.tie_plates(L, 3.01, -0.5, 1.9).translate([0, 0.0, 0])
        self.band("B", "Rust", "Iron", 1.0, [(0.0, 0.0, 4.0), (0.6, 0.0, 3.01), (1.6, 3.0, 4.0)], tp, True)
        fp = lambda L: B.fish_plates(L, 3.2, 0.9, 2.1)
        self.band("C", "Tan", "Walnut", 0.8, [(0.0, 0.0, 4.0), (1.2, 0.0, 3.21), (2.4, 3.2, 4.0)], fp, True)
        self.say("bands")

    # -------------------------------------------------------------- sheds: an eave under every roof, and the roof
    def shed(self, name, x0, x1, ya, yb, ze, s, hang, c0, c1, TW=I3, ov=3.4, vo=4.6, seed=0, seats=None, holes=None, patches=0.12, rot=0, cut=None, roofcolour="Rust", eave=True, rakes=(True, True), te=1.6, group="roof"):
        """A roof that climbs +x from the wall top (x0, ze) to the wall at ``x1``; ``TW`` turns the whole thing. ``hang(self-made frame)`` draws what hangs
        from the eave board: solids in (u, v, w): u = -y, v up the slope, w = 0 the wall's top."""
        c = 1 / math.hypot(1.0, s)
        S = frame([x0, 0, ze], [0, -1, 0], [c, 0, s * c], [-s * c, 0, c])
        V1 = (x1 - x0) / c + 6
        oa, ob = (ov if rakes[0] else -0.2), (ov if rakes[1] else -0.2)
        lim = box([-900, -900, -900], [x1, 900, 900])
        A = _mul(TW, S)
        if eave:
            u0, u1 = -yb - ob, -ya + oa
            fr = rect(u0, -vo, u1, V1) - rect(-yb + T + 1.8, T + 4.0, -ya - T - 1.8, (x1 - x0) / c - 5.0)
            m = ext(fr, 0, te)
            wall = box([x0 - SK, ya - SK, -900], [900, yb + SK, 900])
            hg = hang(dict(u0=u0, u1=u1, ya=ya, yb=yb, vo=vo, V1=V1, ov=ov)).transform(S) - wall
            li = rect(-yb + T + 0.2, T / c + 1.6 * s * 1.0 + 0.4, -ya - T - 0.2, V1)
            li = (li - B.off(li, -1.5)) ^ rect(-999, 0, 999, (x1 - x0) / c - 6.0)
            w = (m + ext(li, -1.6, 0.01)).transform(S) + hg
            w = B.main_(w ^ lim)
            self.add("EAVE-" + name, c0, w.transform(inv34(S)), A, flip=True, group="cornice" if group == "roof" else group, h=te, c1=c1)
        r0, r1 = -yb - ob - 0.6, -ya + oa + 0.6
        cs = rect(r0, -vo - 1.2, r1, V1)
        m, a, b, top = B.roof_iron(cs, seed=seed, seats=seats, holes=holes, patches=patches)
        m = (m.translate([0, 0, te]).transform(S) ^ lim)
        if cut is not None:
            m = m - cut
        m = B.main_(m).transform(inv34(S))
        self.add("ROOF-" + name, roofcolour, m, A, group=group, h=top, c1="Gray" if roofcolour == "Rust" else "Rust")
        return A, c

    # what hangs from each eave
    @staticmethod
    def h_tails(q):
        p = lambda d: poly([(1.0, 0.05), (-q["vo"] + 0.5, 0.05), (-q["vo"] + 0.5, -0.7), (-q["vo"] + 1.3, -1.0), (-q["vo"] + 1.7, -1.9), (-q["vo"] + 2.8, -2.6), (1.0, -2.6)][::-1])
        out = []
        us = np.arange(q["u0"] + 1.0, q["u1"] - 0.6, 4.8)
        us = us + (q["u1"] - 1.0 - us[-1] + q["u0"] + 1.0 - us[0]) / 2
        PR = lambda cs, a, b: B._pos(M.extrude(cs, b - a).transform(np.array([[0, 0, 1.0, a], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])))      # (v, w) run along u
        for u in us:
            out.append(PR(p(0), u - 0.85, u + 0.85))
        n = int(q["V1"] / 3.4)                                   # the barge board, notched like a saw along its foot
        pts = [(-q["vo"], 0.05)]
        for i in range(n + 1):
            v = -q["vo"] + 3.4 * i
            pts += [(v + 0.01, -1.7), (v + 2.2, -3.0), (v + 3.0, -3.0)]
        pts += [(-q["vo"] + 3.4 * (n + 1), -1.7), (-q["vo"] + 3.4 * (n + 1), 0.05)]
        for a, b in ((q["u0"], q["u0"] + 1.6), (q["u1"] - 1.6, q["u1"])):
            out.append(PR(poly(pts), a, b))
        for v in np.arange(6.0, q["V1"], 9.6):
            out.append(box([q["u0"] + 0.4, v - 0.85, -1.8], [q["u1"] - 0.4, v + 0.85, 0.05]))
        return union(out)

    @staticmethod
    def h_purlins(q):
        out = []
        for v in np.arange(3.4, q["V1"], 9.8):
            for s, e in ((-1, q["u0"]), (1, q["u1"])):
                w = -q["yb"] if s < 0 else -q["ya"]
                a, b = sorted((e - s * 0.5, w - s * 2))
                out.append(box([a, v - 1.2, -2.6], [b, v + 1.2, 0.05]))
                a, b = sorted((e + s * 0.1, e - s * 1.3))                       # the shoe: a cap, and its toe back to the wall
                out.append(box([a, v - 1.8, -3.4], [b, v + 1.8, 0.05]))
                out.append(M.hull_points([(x, y, z) for y in (v - 0.8, v + 0.8) for x, z in ((e - s * 1.0, -3.3), (e - s * 1.0, -2.0), (w, -2.0), (w, -5.6), (w + s * 0.8, -5.6))]))
        r = B._ribs(q["u0"], q["u1"], 0.7, 1.2)
        out.append(M.extrude(r, 3.45).translate([0, -q["vo"], -3.4]).mirror((0, 1, 0)).translate([0, -2 * q["vo"] + 1.2, 0]))
        out.append(box([q["u0"], -q["vo"] + 0.9, -1.0], [q["u1"], -q["vo"] + 2.0, 0.05]))
        return union(out)

    @staticmethod
    def h_boxed(q):
        d = 2.8
        o = rect(q["u0"], -q["vo"], q["u1"], q["V1"])
        m = ext(o, -d, 0.05)
        vent, cl = [], []
        for v in np.arange(3.0, q["V1"] - 2, 9.4):
            for s, e in ((-1, q["u0"]), (1, q["u1"])):
                for k in range(3):
                    vent.append(box([e - 0.8, v + 2.6 + 1.7 * k, -2.0], [e + 0.8, v + 3.5 + 1.7 * k, -0.8]))
                a, b = sorted((e - s * 0.4, e + s * 0.6))
                cl.append(M.hull_points([(a if s > 0 else b, y, z) for y in (v - 1.2, v + 1.2) for z in (-3.4, 0.05)] + [(b if s > 0 else a, y, z) for y in (v - 0.7, v + 0.7) for z in (-2.9, 0.05)]))
        n = max(3, round((q["u1"] - q["u0"]) / 9.4))
        p = (q["u1"] - q["u0"]) / n
        for i in range(n):
            u = q["u0"] + p * i
            for k in range(3):
                vent.append(box([u + p / 2 - 2.15 + 1.7 * k, -q["vo"] - 0.8, -2.0], [u + p / 2 - 1.25 + 1.7 * k, -q["vo"] + 0.8, -0.8]))
            if i:
                cl.append(M.hull_points([(x, -q["vo"] + 0.4, z) for x in (u - 1.2, u + 1.2) for z in (-3.4, 0.05)] + [(x, -q["vo"] - 0.6, z) for x in (u - 0.7, u + 0.7) for z in (-2.9, 0.05)]))
        return (m - union(vent)) + union(cl)

    @staticmethod
    def h_knees(q):
        out = []
        us, p = B.reps(q["u1"] - q["u0"] - 2 * q["ov"], 8.6)
        for u in us:
            u = u + q["u0"] + q["ov"]
            pr = poly([(3.4, 0.05), (-q["vo"] + 0.4, 0.05), (-q["vo"] + 0.4, -1.6), (-q["vo"] + 1.6, -2.4), (-1.5, -4.0), (0.0, -6.8), (3.4, -6.8)][::-1])
            out.append(B._pos(M.extrude(pr, 1.8).transform(np.array([[0, 0, 1.0, u - 0.9], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))))
            out.append(box([u - 1.5, -q["vo"] + 0.2, -1.2], [u + 1.5, -q["vo"] + 1.8, 0.05]))
        out.append(box([q["u0"] + q["ov"] - 1, -q["vo"], -0.8], [q["u1"] - q["ov"] + 1, -q["vo"] + 1.2, 0.05]))
        return union(out)

    @staticmethod
    def h_straps(q):
        o = rect(q["u0"], -q["vo"], q["u1"], q["V1"])
        m = ext(o - B.off(o, -1.8), -1.6, 0.05) + ext(B.off(o, -0.6) - B.off(o, -2.6), -3.0, 0.05)
        out = [m]
        us, p = B.reps(q["u1"] - q["u0"] - 6, 12.0)
        for u in us:
            u += q["u0"] + 3
            out.append(box([u - 0.9, -q["vo"] - 0.5, -2.2], [u + 0.9, -q["vo"] + 2, 0.05]))
        for v in np.arange(2.0, q["V1"], 12.0):
            for e, s in ((q["u0"], -1), (q["u1"], 1)):
                a, b = sorted((e + s * 0.5, e - s * 2))
                out.append(box([a, v - 0.9, -2.2], [b, v + 0.9, 0.05]))
        return union(out)

    def roofs(self):
        cv = self.conveyor
        self.shed("1", X[0], X[1] - SK, YF1, YR1, TIERS["A"][1], SL, self.h_tails, "Tan", "Walnut", seed=1, seats=self.seat1)
        self.shed("2", X[1], X[2] - SK, YF, YR, TIERS["B"][1], SL, self.h_purlins, "Tan", "Iron", seed=2, seats=self.seat2)
        self.shed("3", X[2], X[3] - SK, YF, YR, TIERS["C"][1], SL, self.h_boxed, "Tan", "Red", seed=3, seats=self.seat3)
        xm = (X[3] + X[4]) / 2
        ry = rect(-900, 27.0 * math.hypot(1.0, SH) - 4.0, 900, 99)        # bare iron along the ridge for its cap, and under the elevator head's curb
        rs, re = ry + rect(-128.0, 19.0, -94.0, 99), ry + rect(94.0, 19.0, 128.0, 99)
        self.shed("head-west", X[3], xm, YF, YRH, TIERS["D"][1], SH, self.h_knees, "Tan", "Walnut", seed=4, ov=3.6, seats=rs)
        self.shed("head-east", -X[4], -xm, -YRH, -YF, TIERS["D"][1], SH, self.h_knees, "Tan", "Walnut", TW=R180, seed=5, ov=3.6, seats=re)
        # the pocket house's, sloping to the track
        z0 = ZPB - SP * (YF - 1.2 - PH0)
        self.zpf = z0
        self.shed("pocket", PH0, YF - 1.1, -PX[1], -PX[0], z0, SP, self.h_straps, "Tan", "Iron", TW=R90, seed=6, ov=2.8, vo=3.6, group="pockets")
        self.say("roofs")

    # -------------------------------------------------------------- what stands on the roofs
    def conveyor(self, name, x0, x1, y, ze, xs, w=12.6, seed=0):
        """A covered conveyor lying up a roof step into the wall over it, parallel to the slope: skirt and walls iron, its own roof rust."""
        c = 1 / math.hypot(1.0, SL)
        S = frame([x0, y, ze], [0, -1, 0], [c, 0, SL * c], [-SL * c, 0, c])
        v0, v1 = (xs - x0) / c, (x1 - x0) / c + 6
        wb = 1.6 + 1.4                                           # on the roof's bare iron
        a, b = v0, v1
        h0, h1, h2 = 3.6, 12.4, 14.4
        core = box([-w / 2, a, 0], [w / 2, b, h1])
        sk = []
        for s in (-1, 1):
            F = frame([s * w / 2, 0, 0], [0, s, 0], [0, 0, 1], [s, 0, 0])
            u = (a, b) if s > 0 else (-b, -a)
            sk.append(B.iron_skin(rect(u[0], h0, u[1], h1 - 0.8), seed=700 + seed + s).transform(F))
            X_ = []                                              # the skirt: a low trestle, boarded behind
            L = u[1] - u[0]
            n = max(2, round(L / 7.0))
            for k in range(n):
                p, r = u[0] + L * k / n, u[0] + L * (k + 1) / n
                X_ += [rect(p - 0.7, 0, p + 0.7, h0), B.line([(p, 0), (r, h0)], 0.9), B.line([(p, h0), (r, 0)], 0.9)]
            X_ = cs_union(X_ + [rect(u[0], h0 - 0.8, u[1], h0 + 0.4)]) ^ rect(u[0], 0, u[1], h0 + 0.4)
            sk.append(ext(X_, -0.3, 0.6).transform(F))
            for k in range(int(L // 13)):                        # shutters
                q = u[0] + 8 + 13 * k
                sk.append((ext(rect(q, h0 + 3.0, q + 5.4, h0 + 7.4), -0.3, 1.2) - ext(rect(q + 0.8, h0 + 3.8, q + 4.6, h0 + 4.6) + rect(q + 0.8, h0 + 5.6, q + 4.6, h0 + 6.4), 0.7, 2)).transform(F))
        lowend = frame([0, a, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0])
        sk.append((ext(rect(-w / 2, 0, w / 2, h1 - 0.8), -0.3, 0.5) + ext(rect(-3.4, h0 - 0.4, 3.4, h1 - 2.4), 0.4, 1.2) - ext(cs_union([rect(-2.6, z, 2.6, z + 0.6) for z in np.arange(h0 + 0.6, h1 - 3.2, 1.6)]), 0.7, 3)).transform(lowend))
        tp = _ridged(w + 3.2, a - 1.8, b, h1, h2, w + 0.9)
        m = core + union(sk) + tp
        lim = box([-900, -900, -900], [x1, 900, 900])
        A = S.copy()
        A[:, 3] = A[:, 3] + A[:, 2] * wb
        m = (m.transform(A) ^ lim).transform(inv34(A))
        self.add(name, "Gray", B.main_(m), A, group="extras", h=h1, c1="Rust")
        return rect(-y - w / 2 - 0.8, a - 0.8, -y + w / 2 + 0.8, 999)          # its bare bed on the roof, in the roof's own (u, v)

    def tops(self):
        c = 1 / math.hypot(1.0, SL)
        self.seat1 = self.conveyor("CONVEYOR-low", X[0], X[1] - SK, 137.0, TIERS["A"][1], 24.0, seed=1)
        self.seat3 = self.conveyor("CONVEYOR-high", X[2], X[3] - SK, 92.0, TIERS["C"][1], 134.0, seed=2)
        # the cyclone on its curb over the second step, its pipe into the wall
        cx, cy, a = 87.0, 97.0, 9.6
        ze = TIERS["B"][1]
        zr = lambda x: ze + SL * (x - X[1]) + (1.6 + 1.4) / c     # the roof's bare iron
        zt = round((zr(cx + a) + 1.6) / 0.2) * 0.2
        m = box([cx - a, cy - a, ze - 5], [cx + a, cy + a, zt])
        g = [box([cx - a - 1, cy - a - 1, z], [cx + a + 1, cy + a + 1, z + 0.4]) for z in np.arange(zt - 2.4, ze, -2.4)]
        m = (m - union(g)) + box([cx - a + 0.5, cy - a + 0.5, ze - 5], [cx + a - 0.5, cy + a - 0.5, zt - 0.4])
        cap = box([cx - a - 0.6, cy - a - 0.6, zt - 1.0], [cx + a + 0.6, cy + a + 0.6, zt + 0.0])
        m = m + cap
        r = 7.35 / math.sqrt(2)
        legs = [(cx + i * r, cy + j * r) for i in (-1, 1) for j in (-1, 1)]
        m = m - slab(cs_union([rect(-1.45, -1.45, 1.45, 1.45).rotate(45).translate(p) for p in legs]), zt - 1.6, zt + 1)
        S = frame([X[1], 0, ze], [0, -1, 0], [c, 0, SL * c], [-SL * c, 0, c])
        S[:, 3] = S[:, 3] + S[:, 2] * 3.0
        m = m.trim_by_plane(tuple(S[:, 2]), float(S[:, 2] @ S[:, 3]) + 0.02)
        self.add("CYCLONE-curb", "Walnut", B.main_(m), flip=True, group="extras")
        self.seat2 = rect(-cy - a - 0.75, (cx - a - 0.75 - X[1]) / c, -cy + a + 0.75, (cx + a + 3.0 - X[1]) / c)
        cyc = B.cyclone()
        self.add("CYCLONE", "Iron", cyc.translate([cx, cy, zt - 1.6]), flip=True, group="extras", foot=True)
        # the pipe from the inlet to the wall: it stands on its flange to print, the flange on the wall
        zi = zt - 1.6 + (38.0 - 4.6 - 11.0) + 4.0
        L = X[2] - 0.95 - (cx + 10.85)
        A = frame([X[2] - 0.95, cy + 3.8, zi], [0, 1, 0], [0, 0, 1], [-1, 0, 0])
        A[:, 0] = np.cross(A[:, 1], A[:, 2])
        self.pipewall = (cy + 3.8, zi)
        self.add("PIPE", "Iron", B.pipe(L - 0.1), A, group="extras", foot=True)
        self.say("roof machinery")

    def headtop(self):
        """The elevator head astride the ridge, its louvres, its own little roof; the head house's two trusses."""
        xm = (X[3] + X[4]) / 2
        za = TIERS["D"][1]
        c = math.hypot(1.0, SH)
        x0, x1, y0, y1 = 188.6, 209.4, 95.6, 126.4
        zcb, ztop = 230.2, 241.0
        o = rect(x0, y0, x1, y1)
        # its curb: flashed iron astride the ridge, flat on top with a groove for the walls
        m = slab(B.off(o, 0.9), 200, zcb) - slab(B.off(o, -1.8), 0, zcb - 1.8) - slab(B.off(o, 0.15) - B.off(o, -1.95), zcb - 0.8, 400)
        m = m - _prism(poly([(xm - 60, 0), (xm + 60, 0), (xm + 60, za - SH * 33.0 + 3.02 * c), (xm, za + SH * 27.0 + 3.02 * c), (xm - 60, za - SH * 33.0 + 3.02 * c)]), "y")
        jt = [box([x, 0, 0], [x + 0.4, 400, 400]) for x in np.arange(x0 + 3.0, x1 - 1, 5.0)] + [box([0, y, 0], [400, y + 0.4, 400]) for y in np.arange(y0 + 3.0, y1 - 1, 6.2)]
        m = m - (union(jt) ^ (slab(B.off(o, 2) - B.off(o, 0.5), 0, zcb - 1.2)))
        self.add("HEAD-CURB", "Iron", B.main_(m), flip=True, group="roof")
        zb = zcb - 0.8
        m = slab(o - B.off(o, -1.8), zb, ztop)
        g = poly([(x0, ztop - 0.1), (x1, ztop - 0.1), (x1, ztop), (xm, ztop + 0.6 * (x1 - xm)), (x0, ztop)])
        TO = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
        for y in (y0, y1 - 1.8):
            m = m + B._pos(M.extrude(g, 1.8).translate([0, 0, y]).transform(TO))
        sk = []
        for side, pl, L, o in (("F", y0, x1 - x0, x0), ("R", y1, x1 - x0, x1), ("E", x1, y1 - y0, y0), ("W", x0, y1 - y0, y1)):
            f = wall_frame(side, pl, o, 0)
            reg = rect(0, zcb, L, ztop) + (poly([(0, ztop - 0.1), (L, ztop - 0.1), (L, ztop), (L / 2, ztop + 0.3 * L), (0, ztop)]) if side in "FR" else CS())
            w = 9.0 if side in "FR" else 15.0
            v0 = 233.4
            o_ = rect(L / 2 - w / 2, v0, L / 2 + w / 2, 239.4 if side in "EW" else 242.4)
            sk.append(B.board_skin(reg, seed=60 + ord(side), keep=B.off(o_, 1.0)).transform(f))
            lv = ext(B.off(o_, 1.0) - o_, -0.3, 1.0)
            for z in np.arange(v0, o_.bounds()[3] - 0.6, 1.6):
                lv = lv + B._pos(M.extrude(poly([(-0.3, z), (0.0, z), (0.7, z + 0.7), (0.7, z + 1.0), (-0.3, z + 1.0)]), w).transform(np.array([[0, 0, 1.0, L / 2 - w / 2], [0, 1.0, 0, 0], [1.0, 0, 0, 0]])))
            sk.append(lv.transform(f))
            sk.append(ext((rect(-0.8, zcb, 1.4, 300) + rect(L - 1.4, zcb, L + 0.8, 300)) ^ (reg + reg.translate((0.7, 0)) + reg.translate((-0.7, 0))), -0.3, 0.8).transform(f))
        m = m + (union(sk) - slab(rect(x0 + 0.4, y0 + 0.4, x1 - 0.4, y1 - 0.4), 0, 400))
        self.add("HEAD-BOX", "Red", B.main_(m - _over(xm, ztop + 0.6 * (x1 - xm), 0.6, "y")), group="roof")
        self.tent("HEAD-BOX-roof", x0, x1, y0, y1, ztop, 0.6, "Rust", ov=2.0, group="roof")
        # ridge caps before and behind it
        for nm, a, b in (("front", YF - 4.4, 94.4), ("rear", 127.6, YRH + 4.4)):
            self.cap("RIDGE-" + nm, xm, a, b, za + SH * 27.0 + 3.02 * c, SH, 3.2)
        # the trusses under the two ends of the roof
        for tag, y, s in (("front", YF - 0.95, 1.0), ("rear", YRH + 0.95, -1.0)):
            if tag == "rear":
                continue
            m = self.truss(27.0, SH)
            A = frame([xm, y - 0.05, za], [s, 0, 0], [0, 0, 1], [0, -s, 0])
            self.add("TRUSS-" + tag, "Walnut", m, A, group="roof", h=1.8, c1="Iron")
        self.say("head")

    def truss(self, hw, s):
        """The roof's end truss, bolted at every joint; a trolley beam runs out through it with a hook block."""
        top = lambda u: s * (hw - abs(u)) - 0.15
        W = hw - 1.0
        o = poly([(-W, top(W)), (0, top(0)), (W, top(W)), (W, top(W) - 3.0), (0, top(0) - 3.2), (-W, top(W) - 3.0)][::-1])
        ln = B.line
        g = [o, ln([(-W + 4.0, 0.9), (W - 4.0, 0.9)], 2.4), ln([(0, -3.6), (0, top(0) - 1)], 2.6), ln([(0, 1.4), (-12.4, top(12.4) - 1.6)], 1.9), ln([(0, 1.4), (12.4, top(12.4) - 1.6)], 1.9)]
        cs = (cs_union(g) ^ poly([(-W, -9), (W, -9), (W, top(W)), (0, top(0)), (-W, top(W))]))
        gus = cs_union([rect(u - 2.0, v - 1.6, u + 2.0, v + 1.6) for u, v in ((0, 0.9), (-12.4, 0.9 + 0), (12.4, 0.9))]) ^ B.off(cs, 1.4)
        pl = cs_union([poly([(-2.6, top(0) - 5.6), (2.6, top(0) - 5.6), (3.6, top(3.6) - 1.0), (0, top(0) - 0.8), (-3.6, top(3.6) - 1.0)]), rect(-W + 1.2, top(W - 1.2) - 2.4, -W + 6.4, 1.6) ^ cs, rect(W - 6.4, top(W - 1.2) - 2.4, W - 1.2, 1.6) ^ cs, gus])
        m = ext(cs + pl, 0, 1.8) + ext(pl, 1.79, 2.4)
        bt = cs_union([circle(p, 0.6, 6) for p in ((-1.1, 0.9), (1.1, 0.9), (-13.4, 0.9), (13.4, 0.9), (0, top(0) - 3.2), (-W + 3.4, 0.7), (W - 3.4, 0.7))])
        hook = B.rr(-2.0, -8.2, 2.0, -3.2, 1.6) + ((circle((0, -10.2), 2.4, 28) - circle((0, -10.2), 1.0, 20)) - rect(-3, -10.6, -0.9, -9.0))
        return B.main_(m + ext(bt, 2.3, 3.0) + ext(hook, 0, 2.4) + ext(circle((0, -5.7), 1.2, 20), 2.39, 3.0))

    def tent(self, name, x0, x1, y0, y1, ze, s, colour, ov=2.2, group="roof", TW=I3, key=None, t=1.7, eave=2.2, clip=None):
        """A small gabled roof folded out of one sheet, ridge along y: it prints standing on one gable end, its corrugations lying level."""
        xm, hw = (x0 + x1) / 2, (x1 - x0) / 2
        c = math.hypot(1.0, s)
        def chev(d0, d1, e):
            top = lambda x, d: ze + s * (hw - abs(x)) + d * c
            H = hw + e
            return poly([(-H, top(H, d0)), (0, top(0, d0)), (H, top(H, d0)), (H, top(H, d1)), (0, top(0, d1)), (-H, top(H, d1))])
        L = y1 - y0 + 2 * ov
        m = M.extrude(chev(0.02, t, eave), L)
        k = 0.0
        rb = []
        while k + 1.6 < L:
            a, b = chev(0.5, t, eave), chev(0.5, t + 0.45, eave)
            rb.append(M.extrude(b, 0.6).translate([0, 0, k + 0.6]))
            rb.append(M.extrude(chev(0.5, t + 0.2, eave), 1.0).translate([0, 0, k + 0.4]))
            k += 1.6
        m = m + union(rb)
        A = frame([xm, y1 + ov, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0])
        A = _mul(TW, A)
        if clip is not None:
            m = B.main_(m - clip.transform(inv34(A)))
        return self.add(name, colour, m, A, group=group, foot=True, key=key)

    def cap(self, name, xm, y0, y1, z, s, w, colour="Iron"):
        """A folded ridge cap with a roll along the top, lying astride: it prints on one end."""
        c = math.hypot(1.0, s)
        v = lambda d: poly([(-w, -s * w), (0, 0), (w, -s * w), (w, -s * w + d), (0, d), (-w, -s * w + d)])
        cs = v(1.3) + (circle((0, 1.1), 1.2, 28) ^ v(9))
        m = M.extrude(cs, y1 - y0)
        for k in np.arange(3.0, y1 - y0 - 1, 9.0):
            m = m + M.extrude(v(1.7) + (circle((0, 1.2), 1.6, 28) ^ v(9)), 1.4).translate([0, 0, k])
        A = frame([xm, y1, z], [1, 0, 0], [0, 0, 1], [0, -1, 0])
        self.add(name, colour, m, A, group="roof", foot=True)

    # -------------------------------------------------------------- the pockets
    def pockets(self):
        x0, x1 = PX[0] - 1.6, PX[1] + 1.6
        y0, y1 = YP[0] - 4.85, YF - 1.2
        fl = slab(rect(x0, y0, x1, y1), ZP, ZP1)
        w = LEG / 2
        m = [fl]
        for y in YP:
            m.append(box([x0 + 0.6, y - w + 0.2, ZP - 4.0], [x1 - 0.6, y + w - 0.2, ZP + 0.1]))
        for x in PST:
            m.append(box([x - 2.0, YP[0], ZP - 3.4], [x + 2.0, YP[1], ZP + 0.1]))
            for y in YP:
                m.append(box([x - w, y - w, 1.2], [x + w, y + w, ZP + 0.1]))
                m.append(_collar(x, y, w, 24.0, 0.7, 1.6))
            for y, s in ((YP[0], 1), (YP[1], -1)):                # short braces across, over the clear way
                m.append(M.hull_points([(x + e, y + s * a, z) for e in (-1.0, 1.0) for a, z in ((w - 0.2, ZP), (w - 0.2, ZP - 19.0), (w + 0.6, ZP - 19.0), (w + 12.0, ZP - 3.0), (w + 12.0, ZP))]))
        for a, b in zip(PST[:-1], PST[1:]):
            for y, t in ((YP[0], 1.1), (YP[1], 1.1)):
                for p, q, s in ((a, b, 1), (b, a, -1)):           # knees along the rows
                    m.append(B._strut((p, y, ZP - 17.5), (p + s * 14.0, y, ZP - 2.4), 2.6))
            g = b - a                                             # the back row crossed from leg to leg, twice
            for z in (ZP - 21.0, ZP - 21.0 - 38.0):
                for p, q in ((a, b), (b, a)):
                    m.append(B._strut((p, YP[1], z), (q, YP[1], z - 34.0), 2.0))
        # the front row: a girt at half height, crossed in the two end bays, kneed from above in the middle ones (upside down, each knee
        # and cross carries the girt's middle, so nothing bridges more than half a bay)
        y, zg = YP[0], 46.0
        m.append(box([PST[0], y - 1.3, zg - 1.6], [PST[-1], y + 1.3, zg + 1.6]))
        for i, (a, b) in enumerate(zip(PST[:-1], PST[1:])):
            c = (a + b) / 2
            if i in (0, 3):
                m += [B._strut((p, y, zg + 17.0), (q, y, zg - 17.0), 2.4) for p, q in ((a, b), (b, a))]
            else:
                m += [B._strut((p, y, zg + 13.0), (c, y, zg - 0.2), 2.4) for p in (a, b)]
        # the hoppers: planked pyramids that come down to a square throat
        self.gates = [(a + b) / 2 for a, b in zip(PST[:-1], PST[1:])]
        for x in self.gates:
            q = [(9.6, 34.0, 62.0, ZP + 0.05), (4.6, 46.4, 55.6, 105.6), (4.6, 46.4, 55.6, 102.6)]
            h = M.hull_points([(x + s * a, y, z) for s in (-1, 1) for a, ya, yb, z in q[:2] for y in (ya, yb)]) + box([x - 4.6, 46.4, 102.6], [x + 4.6, 55.6, 105.7])
            gr = union([box([x - 20, 20, z], [x + 20, 70, z + 0.4]) for z in np.arange(107.0, ZP - 0.6, 1.8)])
            core = M.hull_points([(x + s * (a - 0.4), y, z) for s in (-1, 1) for a, ya, yb, z in q[:2] for y in (ya + 0.4, yb - 0.4)])
            m.append((h - gr) + core)
        m = union(m)
        m = m.trim_by_plane([0, 0, 1.0], 1.2)
        # board joints in the gallery floor, slots for the levers and the house's walls
        jt = cs_union([rect(x, y0, x + 0.5, PH0 - 0.6) for x in np.arange(x0 + 3.2, x1 - 2, 3.4)])
        m = m - slab(jt, ZP1 - 0.4, ZP1 + 1) - slab(self.house_ring().offset(0.15, MIT, 4.0), ZP1 - 0.8, ZP1 + 1)
        for x in self.levers():
            m = m - box([x - 1.35, YP[0] + 0.4 - 3.55, ZP1 - 1.6], [x + 1.35, YP[0] + 0.4 + 3.55, ZP1 + 1])
        self.add("POCKETS", "Walnut", B.main_(m), flip=True, group="pockets")
        # chutes: the coal run down to the lip
        ch = B.chute()
        for i, x in enumerate(self.gates):
            a = math.radians(21.0)
            A = frame([x, 28.6, 94.2], [1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)])
            throat = box([x - 4.75, 46.25, 102.4], [x + 4.75, 55.75, 140]).transform(inv34(A))
            gb = _pos_box([x - 6.0, 45.0, 97.0], [x + 6.0, 57.0, 104.4]).transform(inv34(A)).trim_by_plane([0, 0, 1.0], 0.0)
            rk = union([box([x - 6.6, 44.4, z], [x + 6.6, 57.6, z + 1.0]).transform(inv34(A)) for z in (102.0,)]).trim_by_plane([0, 0, 1.0], 0.0)
            hp = M.hull_points([(x + s * (a + 0.15), y, z) for s in (-1, 1) for a, ya, yb, z in ((9.6, 33.85, 62.15, ZP + 0.05), (4.6, 46.25, 55.75, 105.4)) for y in (ya, yb)]).transform(inv34(A))
            q = B.main_((ch + gb + rk) - hp - throat - box([-9, 10, 6.4], [9, 16.2, 30]))
            self.add(f"CHUTE-{i + 1}", "Gray", q, A, group="pockets", h=3.0, c1="Coal", key="CHUTE")
        # the gate-tender's gallery: the levers, the weights that hang below, and the company's name along the rail
        for i, x in enumerate(self.levers()):
            A = frame([x - 1.2, YP[0] + 0.4, ZP1 + 0.4], [0, -1, 0], [0, 0, 1], [1, 0, 0])
            A[:, 0] = np.cross(A[:, 1], A[:, 2])
            self.add(f"LEVER-{i + 1}", "Iron", B.lever(), A, group="pockets", key="LEVER")
        for i, x in enumerate(self.gates):
            A = frame([x, YP[0] - LEG / 2 + 0.15, ZP - 3.2], [1, 0, 0], [0, 0, 1], [0, -1, 0])
            self.add(f"WEIGHT-{i + 1}", "Iron", B.weight(11.0 if i % 2 else 15.0), A, group="pockets", key="WEIGHT-" + ("short" if i % 2 else "long"))
        self.rail()
        self.house()
        self.say("pockets")

    def levers(self):
        return [x + 6.2 for x in self.gates]

    def rail(self):
        W, h = (PX[1] - PX[0]) / 2 + 0.8, 12.2
        body = rect(-W, 0, W, h)
        jt = cs_union([rect(-W, v, W, v + 0.5) for v in (3.0, 6.0, 9.0)])
        tx, w = B.words("CORRIGAN COAL CO.", 8.6, (0, 1.6), gap=1.1)
        assert w < 2 * W - 6, w
        m = ext(body, 0, 1.4) - ext(jt, 1.0, 3) + ext(tx, 0.9, 2.2)
        ed = rect(-W, h - 1.0, W, h) + rect(-W, 0.2, -W + 1.4, h) + rect(W - 1.4, 0.2, W, h) + rect(-W, 0.2, W, 1.0)
        ed = ed + rect(-W, 0, W, 0.3)
        m = m + ext(ed, 0, 2.0) - ext(rect(-99, 0.8, 99, 0.8 + ZP1 - ZP + 0.3), -1, 0.6)     # a groove behind, over the edge of the floor
        A = frame([(PX[0] + PX[1]) / 2, YP[0] - 4.4, ZP - 0.95], [1, 0, 0], [0, 0, 1], [0, -1, 0])
        self.add("SIGN-RAIL", "Coal", m, A, group="pockets", h=1.4, c1="Tan")

    def house_ring(self):
        o = rect(PX[0], PH0, PX[1], YF - 1.2)
        return o - B.off(o, -T)

    def house(self):
        z0 = ZPB - SP * (YF - 1.2 - PH0)
        o = rect(PX[0], PH0, PX[1], YF - 1.2)
        ring = self.house_ring()
        m = slab(ring, ZP1 - 0.8, 200)
        n = np.array([0, SP, -1.0]) / math.hypot(SP, 1.0)
        dn = lambda q, d=0.0: q.trim_by_plane(tuple(n), float(n @ np.array([0, PH0, z0])) + d)
        sk = []
        for side, pl, L, a in (("F", PH0, PX[1] - PX[0], PX[0]), ("E", PX[1], YF - 1.2 - PH0, PH0), ("W", PX[0], YF - 1.2 - PH0, YF - 1.2)):
            f = wall_frame(side, pl, a, ZP1)
            s = 1.0 if side in "FE" else -1.0
            reg = rect(0, 0, L, 60)
            bare = [q.translate((-s * a, 0)) for q in self.face_seats("pockets", side, pl, ZP1)]
            if side == "F":
                bare.append(rect(4.2, -1, 17.8, 20.4))
            kp = cs_union(bare)
            c = (rect(-0.95, 0, 1.9, 60) + rect(L - 1.9, 0, L + 0.95, 60)) - (rect(L - 0.4, 0, L + 9, 60) if side == "E" else CS()) - (rect(-9, 0, 0.4, 60) if side == "W" else CS())
            sk.append((B.board_skin(reg, seed=40 + ord(side), keep=kp, wide=(3.2, 5.2)) + ext(c, -0.3, 0.95)).transform(f))
        m = m + (union(sk) - slab(B.off(o, -0.4), 0, 400) - box([0, YF - 1.2, 0], [400, 400, 400]))
        m = dn(m) - union(self.cuts["pockets"])
        self.add("WALLS-pocket", "Red", B.main_(m), group="pockets")
        self.door("DOOR-gallery", "plank", wall_frame("F", PH0, PX[0] + 11.0, ZP1), group="pockets", w=8.6, h=17.0)

    def door(self, name, kind, A, key=None, group="inserts", **kw):
        q = {"plank": B.door_plank, "slide": B.door_slide, "mule": B.door_mule}[kind](**kw)
        lo, hi, _ = q
        c0, c1, h = {"plank": ("Red", "Tan", 1.2), "slide": ("Coal", "Tan", 1.6), "mule": ("Coal", "Gray", 1.2)}[kind]
        A = A.copy()
        A[:, 3] = A[:, 3] - A[:, 2] * 0.0
        self.add(name, c0, B.main_(lo + hi), A, group=group, h=h, c1=c1, key=key)

    def doors(self):
        self.door("DOOR-front", "plank", wall_frame("F", YF, 74.0, ZF), seed=1, w=9.4, h=20.0)
        self.door("DOOR-track", "slide", wall_frame("F", YF, 204.6, ZF), seed=2, w=19.0, h=23.0)
        self.door("DOOR-mule", "mule", wall_frame("W", X[0], 138.0, ZF))
        self.door("DOOR-yard", "slide", wall_frame("R", YR, 142.0, ZF), seed=3, w=19.0, h=23.0)
        self.door("DOOR-boilers", "plank", wall_frame("R", YRH, 188.0, ZF), seed=4, w=9.4, h=20.0)
        for t, y in (("A", 90.9), ("B", 134.0), ("C", 86.2)):
            self.door("DOOR-stair-" + t, "plank", wall_frame("E", X[4], y, TIERS[t][0]), seed=5 + ord(t), w=9.4, h=20.0)

    # -------------------------------------------------------------- the stair up the east end
    def stair(self):
        """Two flights and two landings with boarded rails, one piece, printed on the outside of its rail."""
        d0, d1 = 0.0, 7.0                                        # from the rail's inner face to the wall
        ya, yb = 80.6, 142.4
        fl = [((97.6, 10.0), (127.0, 56.0)), ((127.0, 56.0), (93.0, 108.0))]
        prof, rail = [], []
        ld = [(83.0, 97.6, 10.0), (126.0, yb, 56.0), (ya - 2.6, 94.0, 108.0)]
        for a, b, z in ld:
            prof.append(rect(a, z - 2.0, b, z))
        for (y0, z0), (y1, z1) in fl:
            n = round((z1 - z0) / 2.6)
            dy, dz = (y1 - y0) / n, (z1 - z0) / n
            sg = 1 if y1 > y0 else -1
            for k in range(n):
                y, z = y0 + dy * k, z0 + dz * (k + 1)
                p, q = sorted((y, y + dy + sg * 1.4))
                prof.append(rect(p, z - 1.4, q, z))
            prof.append(poly(_ccw([(y0, z0 - 0.4), (y1, z1 - 0.4), (y1, z1 - 3.4), (y0, z0 - 3.4)])))
            rail.append(poly(_ccw([(y0, z0 - 3.6), (y1, z1 - 3.6), (y1, z1 + 8.6), (y0, z0 + 8.6)])))
        for a, b, z in ld:
            rail.append(rect(a, z - 2.0, b, z + 8.6))
        posts = [rect(a, 1.2, a + 3.0, z) for a, z in ((83.0, 10), (139.4, 57.0), (127.0, 57.0), (94.6, 10.0))] + [rect(ya - 2.6, 1.2, ya + 0.4, 108.0)]
        posts += [B.line([(128.5, 20.0), (140.9, 46.0)], 2.2), B.line([(140.9, 20.0), (128.5, 46.0)], 2.2), B.line([(79.6, 86.0), (92.0, 106.6)], 2.2)]
        posts += [rect(79.0, 36.0, 113.0, 38.6), rect(79.0, 53.6, 127.0, 56.0), B.line([(79.6, 38.0), (104.0, 54.6)], 2.0), B.line([(79.6, 84.0), (101.0, 55.0)], 2.0)]
        R_ = cs_union(rail + posts) - rect(0, -50, 400, 1.2)
        P_ = cs_union(prof)
        base = 1.4
        m = ext(R_, 0, base) + ext(P_, base - 0.05, base + 6.4)
        for a, b, z in ld:                                       # an end board to every landing
            for y in ((a, a + 1.4) if z != 56.0 else (b - 1.4, b),):
                m = m + ext(rect(y[0], z - 2.0, y[1], z + 8.6), 0, base + 6.4)
        m = m + ext(cs_union([rect(a, 1.2, a + 3.0, z) for a, z in ((139.4, 57.0), (ya - 2.6, 107.0), (83.0, 9))]), 0, 3.0)
        ln = []                                                  # the rail's boards, cut into its face
        for a, b, z in ld:
            ln += [rect(a + 1, v, b - 1, v + 0.5) for v in (z + 2.2, z + 5.4)]
        for (y0, z0), (y1, z1) in fl:
            for o in (2.2, 5.4):
                ln.append(B.line([(y0 + (y1 - y0) * 0.04, z0 + o + (z1 - z0) * 0.04), (y0 + (y1 - y0) * 0.96, z0 + o + (z1 - z0) * 0.96)], 0.5))
        m = m - ext(cs_union(ln), -1, 0.4)
        self.steps = [(ld[0][0], ld[0][1])]
        A = frame([X[4] + 1.0 + 6.4 + base, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0])
        A = np.array([[0, 0, -1.0, X[4] + 1.0 + 6.4 + base], [-1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        m = B._pos(m.mirror((1, 0, 0)))
        m = m - (box([0, 0, 0], [X[4] + 2.2, 400, ZF + 0.02])).transform(inv34(A))              # clear of the footing
        self.add("STAIR-east", "Walnut", B.main_(m), A, group="extras")
        self.stairpost = [(X[4] + 1.0 + 6.4 + base - q, a, a + 3.0) for q in (0,) for a in (83.0, 139.4, 127.0, 94.6, ya - 2.6)]

    # -------------------------------------------------------------- the plane, its trestle, the dump
    def plane(self):
        c = 1 / math.hypot(1.0, PS)
        S = frame([P0[0], YI, P0[1]], [c, 0, PS * c], [0, 1, 0], [-PS * c, 0, c])      # (along, across, up)
        self.S = S
        # cribbing under the open foot
        zc = lambda x: ZFL(x) - 2.0 / c
        m = B.log_crib((XC0, XG0), lambda x: zc(x) - ZG + 0.4, YI - 12.4, YI + 12.4, seed=8)
        self.add("CRIB", "Walnut", m.translate([0, 0, ZG - 0.4]), group="plane")
        # the track up it, in the open: planks, ties, rails
        L0, L1 = 0.0, (XG0 - P0[0]) / c
        cs = rect(L0, -11.0, L1, 11.0)
        tie = cs_union([rect(a, -9.6, a + 1.9, 9.6) for a in np.arange(L0 + 1.0, L1 - 2, 4.4)])
        rl = cs_union([rect(L0, s * 5.4 - 0.5, L1, s * 5.4 + 0.5) for s in (-1, 1)])
        a0 = 33.0
        m = ext(cs, -2.0, -0.8) + ext(tie, -0.9, 0.0) + ext(rl, -0.9, 0.8) + ext(rect(a0 - 5.0, -2.5, a0 + 5.0, 2.5), -0.9, 2.2) + ext(rect(L0, -0.6, L1, 0.6) - rect(a0 - 5, -9, a0 + 5, 9), -0.9, 0.8)
        self.add("TRACK-foot", "Walnut", m, S, group="plane", h=2.0, c1="Iron")
        car, h = B.mine_car()
        self.add("MINE-CAR-1", "Rust", car, _shift(S, a0, 0, 0.8), group="plane", h=h, c1="Coal", key="MINE-CAR")
        # the covered part: a trough on its floor, and a bowed iron roof
        a, b = (XG0 + 0.4 - P0[0]) / c, (XG1 - P0[0]) / c + 25
        W = 11.6
        fl = ext(rect(a, -W, b, W), -2.4, 0.01)
        gv = union([box([a - 1, y - YI - 1.65, -3], [b, y - YI + 1.65, -1.2]) for y in YTR])
        m = (fl - gv) + ext(rect(a, -W, b, -W + 1.8) + rect(a, W - 1.8, b, W), 0, 14.0)
        Lg = (XG1 - P0[0]) / c - a
        ports = [a + 17.0 + 30.0 * k for k in range(5)]
        self.ports = []
        w0 = B.window_port()
        for s in (-1, 1):
            F = frame([0, s * W, 0], [-s * 1.0, 0, 0], [0, 0, 1], [0, s * 1.0, 0])
            u = (a, b) if s < 0 else (-b, -a)
            bare, cut = [], []
            for k, p in enumerate(ports):
                q = p * (1 if s < 0 else -1)
                bare.append(w0["seat"].offset(0.25, MIT, 4.0).translate((q, 4.2)))
                cut.append(ext(w0["cut"], -4, 3).translate([q, 4.2, 0]))
                self.insert(f"WIN-plane-{'front' if s < 0 else 'rear'}-{k + 1}", w0, _mul(_mul(S, F), _shift(I3, q, 4.2, 0)), key="WIN-plane", group="plane")
            sk = B.board_skin(rect(u[0], 0.0, u[1], 14.0), seed=80 + s, keep=cs_union(bare), wide=(3.0, 4.6))
            sk = sk + ext(rect(u[0], -2.4, u[1], 0.0), -0.3, 0.8) + ext(cs_union([circle((x, -1.2), 0.7, 6) for x in np.arange(u[0] + 3, u[1], 7.5)]), 0.7, 1.2)
            m = (m + sk.transform(F)) - union(cut).transform(F)
        pt = ext(rect(a, -W - 0.8, a + 2.2, -W + 2.6) + rect(a, W - 2.6, a + 2.2, W + 0.8), 0, 14.0)        # the portal's posts
        m = m + pt
        lim = box([0, 0, -50], [XG1, 400, 400])
        q = (m.transform(S) ^ lim).transform(inv34(S))
        self.add("GALLERY", "Walnut", B.main_(q), S, group="plane", h=2.4, c1="Red")
        cs = _bow(W + 2.6, 6.4)
        L = b - a
        m = M.extrude(cs, L + 3.0)
        hp = []
        k = 1.0
        i = 0
        while k < L + 2.0:
            hp.append(M.extrude(_bow(W + 2.6 + 0.0, 6.4 + 0.5), 1.0).translate([0, 0, k]))
            if i % 9 == 8:
                hp.append(M.extrude(_bow(W + 2.6, 6.4 + 1.1), 1.8).translate([0, 0, k - 0.4]))
            k += 2.0
            i += 1
        m = m + union(hp)
        m = m.transform(np.array([[0, 0, 1.0, a - 3.0], [1.0, 0, 0, 0], [0, 1.0, 0, 14.0]]))
        q = (m.transform(S) ^ box([0, 0, -50], [XG1 - 0.4, 400, 400])).transform(inv34(S))
        self.add("GALLERY-roof", "Rust", B.main_(q), S, group="plane")
        self.trestle(c)
        self.dump()
        self.say("plane")

    def trestle(self, c):
        x0, x1 = 67.4, AN[2] + 0.2
        ztop = lambda x: min(ZFL(x) - 1.2 / c - 0.06, ZAF - 3.2 + 1.2 - 0.06)
        ln = B.line
        cap = poly([(x0, 1.2), (x1, 1.2), (x1, ztop(x1)), ((ZAF - 2.0 - P0[1] + 1.2 / c) / PS + P0[0], ztop(x1)), (x0, ztop(x0))])
        XS = [69.2, 92.0, 114.8, 137.6, 160.4, 183.2, 204.0, 224.6]
        lev = [38.0, 74.0, 110.0, 146.0]
        deep, mid, thin = [], [], []
        deep += [rect(x - 1.7, 0, x + 1.7, 200) for x in XS] + [rect(x0, 1.2, x1, 4.8)]
        s = 3.4 / c
        deep.append(poly([(x0, ztop(x0) - s), (184.0, ZFL(184.0) - 1.2 / c - s), (184.0, 200), (x0, 200)]) ^ cap)
        deep.append(rect(180.0, ztop(x1) - 3.4, x1, 200))
        for z in lev:
            xa = max(x0, P0[0] + (z + 3 - P0[1]) / PS)
            mid.append(rect(xa, z - 1.3, x1, z + 1.3))
        zz = [3.0] + lev + [ztop(x1) - 1.6]
        for a, b in zip(XS[:-1], XS[1:]):
            for z0, z1 in zip(zz[:-1], zz[1:]):
                if z0 > ztop(b) - 10:
                    continue
                if z1 - z0 < 16:
                    continue
                thin += [ln([(a, z0), (b, z1)], 2.0), ln([(a, z1), (b, z0)], 2.0)]
        sl = self.bents = [(x, [z for z in (17.0, 55.0, 91.0, 127.0) if z + 14 < ztop(x)]) for x in (92.0, 137.6, 183.2)]
        slot, pad = [], []
        for x, vs in sl:
            for z in vs:
                pad.append(rect(x - 3.6, z - 4.6, x + 3.6, z + 4.6))
                slot.append(rect(x - 1.05, z - 2.75, x + 1.05, z + 2.75))
        deep.append(cs_union(pad))
        D, Mi, Th = (cs_union(q) ^ cap for q in (deep, mid, thin))
        joints = [(x, z) for x in XS for z in lev if z < ztop(x) - 3] + [(x, 3.0) for x in XS]
        sp = cs_union([rect(x - 2.7, z - 2.2, x + 2.7, z + 2.2) for x, z in joints if z > 5]) ^ cap
        m = ext(D, 0, 2.6) + ext(Mi, 0, 3.0) + ext(Th, 0, 2.0) + ext(sp, 0, 3.0) - ext(cs_union(slot), -1, 9)
        m = m + ext(cs_union([circle((x + d, z), 0.62, 6) for x, z in joints if z > 5 for d in (-1.6, 1.6)]) ^ cap, 2.9, 3.4) - ext(cs_union(slot), -1, 9)
        for tag, y, s_ in (("rear", YTR[1], 1), ("front", YTR[0], -1)):
            if s_ > 0:
                A = frame([0, y - 1.5, 0], [-1, 0, 0], [0, 0, 1], [0, 1, 0])
                q = B._pos(m.mirror((1, 0, 0)))
            else:
                A = frame([0, y + 1.5, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0])
                q = m
            self.add("TRESTLE-" + tag, "Walnut", B.main_(q), A, group="plane")
        for i, (x, vs) in enumerate(sl):                          # cross frames, tenoned through both sides
            g0, g1 = YTR[0] + 1.5 + 0.1, YTR[1] - 1.5 - 0.1
            lo, hi = vs[0] - 6.0, vs[-1] + 6.0
            cs = [rect(g0, lo, g0 + 2.2, hi), rect(g1 - 2.2, lo, g1, hi)]
            cs += [rect(g0, z - 1.2, g1, z + 1.2) for z in vs] + [rect(YTR[0] - 1.0, z - 2.6, YTR[1] + 1.0, z + 2.6) - rect(g0 + 2, 0, g1 - 2, 300) for z in vs]
            e = [lo + 1.1] + vs + [hi - 1.1]
            cs += [rect(g0, lo, g1, lo + 2.2), rect(g0, hi - 2.2, g1, hi)]
            for z0, z1 in zip(vs[:-1], vs[1:]):
                zm = (z0 + z1) / 2
                cs += [rect(g0, zm - 1.0, g1, zm + 1.0)]
                for p, q in ((z0, zm), (zm, z1)):
                    cs += [ln([(g0 + 1, p), (g1 - 1, q)], 1.8), ln([(g0 + 1, q), (g1 - 1, p)], 1.8)]
            m = ext(cs_union(cs) ^ (rect(g0, 0, g1, 300) + cs_union([rect(0, z - 2.6, 400, z + 2.6) for z in vs])), 0, 1.8)
            A = frame([x - 0.9, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0])
            self.add(f"BENT-{i + 1}", "Walnut", B.main_(m), A, group="plane")

    def dump(self):
        """The dump house at the top: a floor on the trestle, boarded walls, one end open where a car is tipped."""
        x0, y0, x1, y1 = AN
        zf = ZAF
        fl = slab(rect(x0 + 0.4, YRH + 0.0 + 1.0, x1 + 6.4, y1 + 1.6), zf - 3.2, zf)
        g = [rect(0, y - 1.65, 400, y + 1.65) for y in YTR]
        fl = fl - slab(cs_union(g) ^ rect(0, 0, x1 + 0.4, 400), zf - 9, zf - 2.0)
        ring = rect(x0 + 0.4, y0, x1, y1) - rect(x0 + 0.4 + 1.8, y0 + 1.8, x1 - 1.8, y1 - 1.8)
        fl = fl - slab(B.off(ring, 0.15), zf - 0.8, zf + 1)
        jt = cs_union([rect(x, 0, x + 0.5, 400) for x in np.arange(x1 + 1.6, x1 + 6, 1.7)]) ^ rect(x1 + 1.2, y0 + 1, x1 + 5.4, y1 + 0.6)
        fl = fl - slab(jt, zf - 0.4, zf + 1)
        xc = 217.6
        yo = YI
        fl = fl + box([xc - 5.0, yo - 2.5, zf - 0.1], [xc + 5.0, yo + 2.5, zf + 1.4])
        self.add("DUMP-floor", "Walnut", B.main_(fl), group="plane")
        car, h = B.mine_car()
        self.add("MINE-CAR-2", "Rust", car, frame([xc, yo, zf], [1, 0, 0], [0, 1, 0], [0, 0, 1]), group="plane", h=h, c1="Coal", key="MINE-CAR")
        ym, hw = (y0 + y1) / 2, (y1 - y0) / 2
        top = ZAW + SA * hw
        m = slab(ring, zf - 0.8, ZAW)
        gb = poly([(y0, ZAW - 0.1), (y1, ZAW - 0.1), (y1, ZAW), (ym, top), (y0, ZAW)])
        TO = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        for x in (x0 + 0.4, x1 - 1.8):
            m = m + M.extrude(gb, 1.8).translate([0, 0, x]).transform(TO)
        sk = []
        gate = lambda w, h, t, k: rect(yo - w, zf, yo + w, zf + h) + poly([(yo - w, zf + h - 0.1), (yo + w, zf + h - 0.1), (yo + k, zf + t), (yo - k, zf + t)])
        op_e, op_w = gate(7.7, 14.6, 19.0, 4.2), gate(7.7, 12.6, 17.0, 4.2)       # no wider than a car needs, so the corners stand broad; a sill in the groove ties them
        for side, pl, L, o in (("R", y1, x1 - x0 - 0.4, x1), ("E", x1, y1 - y0, y0), ("W", x0 + 0.4, y1 - y0, y1)):
            f = wall_frame(side, pl, o, zf)
            s = 1.0 if side == "E" else -1.0
            reg = rect(0, 0, L, ZAW - zf)
            if side in "EW":
                reg = reg + poly([(0, ZAW - zf - 0.1), (L, ZAW - zf - 0.1), (L, ZAW - zf), (L / 2, top - zf), (0, ZAW - zf)])
            bare = [q.translate((-s * o, 0)) for q in self.face_seats("dump", side, pl, zf)]
            if side == "E":
                e = op_e.translate((-y0, -zf))
                bare.append(B.off(e, 1.9))
                sk.append(ext(((B.off(e, 1.8) - e) ^ rect(-99, 0, 99, 99)), -0.3, 1.0).transform(f))
            if side == "W":
                bare.append(rect(L - (yo + 13.0 - 0) + 0 - 999, 0, 999, 0.01))
            kp = cs_union(bare) if bare else CS()
            if side == "W":
                sk.append(B.board_skin(reg, seed=33, keep=rect(y1 - yo - 14.6, -9, y1 - yo + 14.6, 29.0)).transform(f))
            else:
                sk.append(B.board_skin(reg, seed=30 + ord(side), keep=kp).transform(f))
            c = (rect(-0.9, 0, 1.7, 99) + rect(L - 1.7, 0, L + 0.9, 99)) ^ (reg + reg.translate((0.9, 0)) + reg.translate((-0.9, 0)))
            sk.append(ext(c - (rect(-9, 0, 0.3, 99) if side == "E" else (rect(L - 0.3, 0, 999, 99) if side == "W" else CS())), -0.3, 0.9).transform(f))
        m = m + (union(sk) - slab(rect(x0 + 0.8, y0 - 9, x1 - 0.4, y1 - 0.4), 0, 400))
        for o, x in ((op_e, x1 - 4), (op_w, x0 - 1)):
            m = m - M.extrude(o, 6).translate([0, 0, x]).transform(TO)
        m = m - union(self.cuts["dump"]) - _over(ym, top, SA, "x")
        m = m.trim_by_plane([0, 0, 1.0], zf - 0.8)
        self.add("WALLS-dump", "Red", B.main_(m), group="plane")
        Tt = np.array([[0, 1.0, 0, 0], [-1.0, 0, 0, 0], [0, 0, 1.0, 0]])     # ridge along y -> along x
        # its roof: two slopes of iron, the front one tucked under nothing: it stops at the head house
        self.tent("ROOF-dump", -y1, -y0, x0 + 0.4, x1, ZAW, SA, "Rust", ov=2.8, group="plane", TW=Tt, eave=1.6, clip=box([0, 0, 0], [400, y0 - 0.02, 400]))
        self.sheave(ym, ZAW + SA * hw + 1.7 * math.hypot(1, SA))
        self.say("dump")

    def sheave(self, ym, zr):
        """The rope wheel over the plane, in its A-frames astride the dump house's ridge."""
        xw = 194.0
        zc = zr + 13.4
        W = 13.0
        saddle = box([xw - W - 1.6, ym - 6.0, zr - 5], [xw + W + 1.6, ym + 6.0, zr + 2.4])
        s = SA
        c = math.hypot(1, SA)
        over = lambda y, d: zr + 0.5 * c - s * abs(y - ym) + d
        under = poly([(ym - 20, 0), (ym + 20, 0), (ym + 20, over(ym + 20, 0)), (ym, over(ym, 0)), (ym - 20, over(ym - 20, 0))])
        TO = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        saddle = saddle - M.extrude(under, 400).transform(TO)
        gy = (2.0, 4.4)
        t = 2.4
        for s_ in (-1, 1):
            a, b = sorted((ym + s_ * 2.0, ym + s_ * (2.0 + t)))
            saddle = saddle - box([xw - W - 0.15, a - 0.15, zr + 1.0], [xw + W + 0.15, b + 0.15, zr + 9])
        self.add("SHEAVE-saddle", "Walnut", B.main_(saddle), flip=True, group="plane")
        z0 = zr + 1.0 - zc
        ln = B.line
        fr = cs_union([rect(-W, z0, W, z0 + 2.6), ln([(-W + 2.0, z0 + 1.2), (0, 0)], 2.6), ln([(W - 2.0, z0 + 1.2), (0, 0)], 2.6), circle((0, 0), 3.4, 40), ln([(-6.4, -7.2), (6.4, -7.2)], 1.9), ln([(0, 0), (0, z0 + 1)], 2.0)]) ^ rect(-W, z0, W, 9)
        for tag, s_ in (("front", -1), ("rear", 1)):
            m = ext(fr, 0, t)
            if tag == "front":
                m = m + ext(circle((0, 0), 1.6, 32), 0, t + 4.0 + t - 0.4)      # its pin
                A = frame([xw, ym - 2.0 - t, zc], [-1, 0, 0], [0, 0, 1], [0, 1, 0])
            else:
                m = m - ext(circle((0, 0), 1.75, 32), -1, 9)
                A = frame([xw, ym + 2.0, zc], [-1, 0, 0], [0, 0, 1], [0, 1, 0])
            self.add("SHEAVE-frame-" + tag, "Walnut", m, A, group="plane")
        self.add("SHEAVE", "Iron", B.sheave(10.0), frame([xw, ym - 1.7, zc], [-1, 0, 0], [0, 0, 1], [0, 1, 0]), group="plane")

    # -------------------------------------------------------------- the boiler house
    def boilers(self):
        x0, y0, x1, y1 = BH
        o = rect(x0, y0, x1, y1)
        t = 1.6
        ring = o - B.off(o, -t)
        m = slab(ring, ZG - 0.8, ZBW)
        hw = (y1 - y0) / 2
        top = ZBW + SB * hw
        TO = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        gb = poly([(y0, ZBW - 0.1), (y1, ZBW - 0.1), (y1, ZBW), (YB, top), (y0, ZBW)])
        for x in (x0, x1 - t):
            m = m + M.extrude(gb, t).translate([0, 0, x]).transform(TO)
        sk = []
        for side, pl, L, a in (("F", y0, x1 - x0, x0), ("R", y1, x1 - x0, x1), ("E", x1, y1 - y0, y0), ("W", x0, y1 - y0, y1)):
            f = wall_frame(side, pl, a, ZG)
            s = 1.0 if side in "FE" else -1.0
            H = ZBW - ZG
            reg = rect(0, 0, L, H)
            if side in "EW":
                reg = reg + poly([(0, H - 0.1), (L, H - 0.1), (L, H), (L / 2, top - ZG), (0, H)])
            bare = [q.translate((-s * a, 0)) for q in self.face_seats("boilers", side, pl, ZG)]
            if side == "W":
                bare.append(rect(L / 2 - 12.4, -9, L / 2 + 12.4, 28.4))
            pil = [rect(u, 0, u + 3.4, 99) for u in ((0.0, L - 3.4) if side in "EW" else (0.0, L * 0.25 + 1.0 if side == "R" else L / 3, L * 0.5 + 0.2 if side == "R" else L * 0.64, L - 3.4))]
            pil = pil[:1] + pil[-1:] if side == "R" else pil
            pil = cs_union(pil) ^ reg
            kp = (cs_union(bare) if bare else CS())
            sk.append(B.rat_trap(reg, keep=kp + pil).transform(f))
            sk.append((ext(pil - kp, -0.1, 0.8) + B.rat_trap(pil - kp).translate([0, 0, 0.8])).transform(f))
            if side in "FR":                                     # three courses stepping out under the eave
                sk.append(union([ext(rect(0, H - 3.0 + 1.0 * k, L, H), -0.1, 0.4 + 0.4 * k) for k in range(3)] + [ext(cs_union([rect(u, H - 4.6, u + 1.4, H - 2.9) for u in np.arange(0.4, L - 1.2, 2.8)]) - kp, -0.1, 0.4)]).transform(f))
        m = m + (union(sk) - slab(B.off(o, -0.4), 0, 400))
        m = m - union(self.cuts["boilers"]) - _over(YB, top, SB, "x")
        q = B.off(o, -t - 1.5)                                   # a ledge inside for the floor that carries the stacks
        fr = M.hull_points([(x, y, z) for r, z in ((B.off(o, -t).bounds(), ZBW - 5.7), (q.bounds(), ZBW - 4.2), (q.bounds(), ZBW)) for x in (r[0], r[2]) for y in (r[1], r[3])])
        m = m + (slab(B.off(o, -t + 0.3), ZBW - 5.7, ZBW - 4.02) - fr)
        self.add("BOILERS", "Rust", B.main_(m), group="boilerhouse")
        A = wall_frame("W", x0, YB, ZG)
        self.door("DOOR-coal", "slide", A, group="boilerhouse", seed=9, w=17.0, h=22.0)
        # inside, a floor at the eave with a tube for each stack
        q = B.off(o, -t - 0.2)
        rt = lambda y: ZBW + SB * (hw - abs(y - YB))
        tub = slab(_dots([(x, YB) for x in STK], 8.0), ZBW - 2.4, ZBW + 3.4)
        at = slab(q, ZBW - 4.0, ZBW - 2.4) + tub - slab(_dots([(x, YB) for x in STK], 5.6), ZBW - 3.2, 90)
        at = at - slab(cs_union([rect(x - 6, y0 + 7, x + 6, y1 - 7) for x in (163.5 + 0.0, 195.0, 225.6)]), 0, 90) + slab(q - B.off(q, -2.0), ZBW - 4.0, ZBW - 1.0)
        self.add("BOILERS-floor", "Walnut", B.main_(at), group="boilerhouse")
        for i, x in enumerate(STK):
            self.add(f"STACK-{i + 1}", "Iron", B.stack(128.0).translate([x, YB, ZBW - 3.2]), group="boilerhouse", key="STACK", foot=8.0)
        c = 1 / math.hypot(1, SB)
        hole = union([M.cylinder(200, 6.0, 6.0, 64).translate([x, YB, 0]) for x in STK])
        zc = ZBW + SB * hw + 2.0 / c                           # no patch under a stack's collar
        collar = slab(_dots([(x, YB) for x in STK], 9.4), 0, 400) ^ _over(YB, zc, SB, "x")
        for tag in ("rear", "front"):
            # canonical slope climbs +x; turned so that it climbs -y (rear) or +y (front)
            if tag == "front":
                R = R90
                ca, cb, xe, xr = -x1, -x0, y0, YB
            else:
                R = np.array([[0, 1.0, 0, 0], [-1.0, 0, 0, 0], [0, 0, 1.0, 0]])
                ca, cb, xe, xr = x0, x1, -y1, -YB
            self.shed("boilers-" + tag, xe, xr, ca, cb, ZBW, SB, None, None, None, TW=R, seed=20 + (tag == "rear"), ov=2.4, vo=2.4, eave=False, te=0.05, cut=(hole + collar).transform(inv34(R)), patches=0.16, group="boilerhouse", roofcolour="Gray")
        # collars on the ridge where the stacks go through, and the cap between them
        z = ZBW + SB * hw + 2.0 / c
        for i, x in enumerate(STK):
            m = revolve([(5.75, -6), (9.0, -6), (9.0, 0.8), (7.2, 2.6), (5.75, 2.6)], 56).translate([x, YB, z])
            und = poly([(YB - 20, 0), (YB + 20, 0), (YB + 20, z + 0.05 - SB * 20), (YB, z + 0.05), (YB - 20, z + 0.05 - SB * 20)])
            m = m - M.extrude(und, 400).transform(TO)
            self.add(f"COLLAR-{i + 1}", "Iron", B.main_(m), flip=True, group="boilerhouse", key="COLLAR")
        self.say("boilers")

    # -------------------------------------------------------------- the small houses
    def scale(self):
        x0, y0, x1, y1 = SC
        o = rect(x0, y0, x1, y1)
        zf, zb = 28.2, 32.0
        s = (zb - zf) / (y1 - y0)
        ring = o - B.off(o, -1.8)
        m = slab(ring, ZG - 0.8, 40)
        sk = []
        for side, pl, L, a in (("F", y0, x1 - x0, x0), ("E", x1, y1 - y0, y0), ("W", x0, y1 - y0, y1)):
            f = wall_frame(side, pl, a, ZG)
            sg = 1.0 if side in "FE" else -1.0
            bare = [q.translate((-sg * a, 0)) for q in self.face_seats("scale", side, pl, ZG)]
            if side == "F":
                bare.append(rect(1.6, 16.6, 28.4, 24.8))
            if side == "W":
                bare.append(rect(0.0, -9, 10.8, 18.6))
            kp = cs_union(bare) if bare else CS()
            v = np.arange(0.0, 30.0, 2.4)                        # wide novelty boards, a cove run along the top of each
            q = [poly([(-0.3, z), (0.55, z), (0.55, z + 1.4), (0.15, z + 2.0), (0.15, z + 2.41), (-0.3, z + 2.41)]) for z in v]
            n = B._pos(M.extrude(cs_union(q), L).transform(np.array([[0, 0, 1.0, 0], [0, 1.0, 0, 0], [1.0, 0, 0, 0]])))
            n = n - ext(kp, -1, 3) + ext((rect(-0.7, 0, 1.5, 40) + rect(L - 1.5, 0, L + 0.7, 40)) - kp - (rect(L - 0.4, 0, L + 9, 40) if side == "E" else CS()) - (rect(-9, 0, 0.4, 40) if side == "W" else CS()), -0.3, 0.7)
            sk.append(n.transform(f))
        m = m + (union(sk) - slab(B.off(o, -0.4), 0, 400) - box([0, y1, 0], [400, 400, 400]))
        n = np.array([0, s, -1.0]) / math.hypot(s, 1)
        m = m.trim_by_plane(tuple(n), float(n @ np.array([0, y0, zf]))) - union(self.cuts["scale"]) - _prism(poly([(y1 - 1.15, -1), (y1 + 3, -1), (y1 + 3, ZF + 4.3), (y1 - 1.15, ZF + 0.15)]), "x")      # it straddles the footing
        self.add("SCALE-HOUSE", "Gray", B.main_(m), group="extras", foot=True)
        self.door("DOOR-scale", "plank", wall_frame("W", x0, (y0 + y1) / 2 + 0.1, ZG), group="extras", seed=21, w=5.9, h=15.6, lite=False)
        self.shed("scale", y0, y1 - 0.2 + 0.1, -x1, -x0, zf, s, None, None, None, TW=R90, seed=31, ov=1.8, vo=1.0, eave=False, te=0.05, patches=0.2, group="extras")
        w, L = B.words("SCALE", 5.0, (0, 1.4), t=1.0, s=0.9)
        bd = rect(-13.2, 0, 13.2, 7.4)
        m = ext(bd, 0, 1.2) + ext(w, 1.0, 1.8) + ext(bd - B.off(bd, -0.8), 1.0, 1.8)
        self.add("SIGN-scale", "Coal", m, wall_frame("F", y0, 29.0, 19.3), group="extras", h=1.2, c1="Tan")

    def shanty(self):
        x0, y0, x1, y1 = SHN
        o = rect(x0, y0, x1, y1)
        zt = 20.6
        s = 0.7
        hw = (y1 - y0) / 2
        ym = (y0 + y1) / 2
        m = slab(o - B.off(o, -1.8), ZG - 0.8, zt)
        TO = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        gb = poly([(y0, zt - 0.1), (y1, zt - 0.1), (y1, zt), (ym, zt + s * hw), (y0, zt)])
        for x in (x0, x1 - 1.8):
            m = m + M.extrude(gb, 1.8).translate([0, 0, x]).transform(TO)
        sk = []
        for side, pl, L, a in (("F", y0, x1 - x0, x0), ("R", y1, x1 - x0, x1), ("E", x1, y1 - y0, y0), ("W", x0, y1 - y0, y1)):
            f = wall_frame(side, pl, a, ZG)
            sg = 1.0 if side in "FE" else -1.0
            H = zt - ZG
            reg = rect(0, 0, L, H) + (poly([(0, H - 0.1), (L, H - 0.1), (L, H), (L / 2, H + s * L / 2), (0, H)]) if side in "EW" else CS())
            bare = [q.translate((-sg * a, 0)) for q in self.face_seats("shanty", side, pl, ZG)]
            if side == "R":
                bare.append(rect(5.0, -9, 17.0, 17.4))
            kp = cs_union(bare) if bare else CS()
            sk.append((B.board_skin(reg, seed=50 + ord(side), keep=kp, wide=(2.4, 3.6)) + ext(((rect(-0.85, 0, 1.5, 99) + rect(L - 1.5, 0, L + 0.85, 99)) ^ (reg + reg.translate((0.85, 0)) + reg.translate((-0.85, 0)))) - kp, -0.3, 0.85)).transform(f))
        m = m + (union(sk) - slab(B.off(o, -0.4), 0, 400)) - union(self.cuts["shanty"]) - _over(ym, zt + s * hw, s, "x")
        self.add("SHANTY", "Red", B.main_(m), group="extras")
        self.door("DOOR-shanty", "plank", wall_frame("R", y1, x1 - 11.0, ZG), group="extras", seed=23, w=6.4, h=14.4, lite=False)
        Tt = np.array([[0, 1.0, 0, 0], [-1.0, 0, 0, 0], [0, 0, 1.0, 0]])
        self.tent("SHANTY-roof", -y1, -y0, x0, x1, zt, s, "Rust", ov=1.8, group="extras", TW=Tt, eave=1.8)

    # -------------------------------------------------------------- the ground
    def ground(self):
        rng = np.random.default_rng(77)
        x0, y0, x1, y1 = 4.0, -3.6, 236.4, 236.0
        G = poly([(x0 + 3, y0), (x1 - 3, y0), (x1, y0 + 3), (x1, y1 - 3), (x1 - 3, y1), (x0 + 3, y1), (x0, y1 - 3), (x0, y0 + 3)])
        A = PLAN["A"]
        fo = B.off(A, 1.2)
        fi = B.off(A, -T - 1.2)
        ring = fo - fi
        # the wall it stands on
        zf0 = ZG - 1.2
        m = slab(ring, zf0, ZF)
        st = []
        for i, f in enumerate(facades_of(outline(fo), 0)):
            if f.L > 3:
                st.append(B.rubble(f.L, ZG, ZF - 1.4, seed=i, d=0.8).transform(f.A))
        m = m + union(st) + slab(B.off(A, 1.7) - fi, ZF - 1.4, ZF)
        sl = [slab(B.off(A, 0.15) - B.off(A, -T - 0.15) + (_sq(PINS["A"], 2.55) ^ A), ZF - 0.8, ZF + 1)]
        for x in (X[1], X[2]):
            m = m + slab(rect(x - 1.2, YF - 0.5, x + 2.8, YR + 0.5) ^ A, zf0, ZF)
            sl.append(slab(rect(x - 0.15, YF, x + 1.75, YR), ZF - 0.8, ZF + 1))
        m = m - union(sl)
        self.add("FOUNDATION", "Gray", B.main_(m), group="foundation")
        # the yard
        g = slab(G, 0, ZG)
        busy = B.off(fo, 1.6)
        beds = []
        cutd = [slab(B.off(ring, 0.2) + rect(X[1] - 1.4, YF, X[1] + 3.0, YR) + rect(X[2] - 1.4, YF, X[2] + 3.0, YR), ZG - 1.2, ZG + 1)]
        pads = []
        for x in PST:
            for y, s in ((YP[0], -1), (YP[1], 1)):
                w = LEG / 2
                a, b = sorted((y - s * (w + 0.5), y + s * (w + 1.9)))
                p = rect(x - w - 1.9, a, x + w + 1.9, b)
                pads.append(M.hull_points([(u, v, z) for q, z in ((p, 0.6), (p, ZG + 2.0), (B.off(p, -0.4), ZG + 2.6)) for u in q.bounds()[0::2] for v in q.bounds()[1::2]]))
                cutd.append(box([x - w - 0.15, y - w - 0.15, 1.1], [x + w + 0.15, y + w + 0.15, 20]))
                beds.append(p)
        crib = rect(XC0 - 1.6, YI - 13.4, XG0 + 0.3, YI + 13.4)
        cutd.append(slab(crib, ZG - 0.4, ZG + 1))
        cutd += [box([67.2, y - 1.65, 1.1], [AN[2] + 0.4, y + 1.65, 20]) for y in YTR]
        beds += [crib, rect(67, YTR[0] - 3, AN[2] + 2, YTR[1] + 3)]
        for o, t in ((BH, 1.6), (SC, 1.8), (SHN, 1.8)):
            q = rect(o[0], o[1], o[2], o[3])
            cutd.append(slab(B.off(q, 0.15) - B.off(q, -t - 0.15), ZG - 0.8, ZG + 1))
            beds.append(B.off(q, 1.2))
        # what lies about: each in a shallow bed of its own shape
        self.yard()
        for r in self.beds:
            cutd.append(slab(r, ZG - 0.4, ZG + 1))
            beds.append(r)
        bx = X[4] + 1.0 + 6.4 + 1.4
        for a in (83.0, 139.4, 127.0, 94.6, 78.0):
            cutd.append(box([bx - (3.2 if a not in (127.0, 94.6) else 1.6), a - 0.2, 1.1], [bx + 0.2, a + 3.2, 20]))
        beds += [rect(X[4], 76, bx + 1.4, 144), rect(66, 67.4, 87, 76), rect(153, 203, 159, 230), rect(88, 222, 102, 226.5)]
        way = rect(-9, TRACK[0], 400, TRACK[1])
        # cinders underfoot, ruts, planks at the doors
        bz = cs_union(beds) + busy
        peb = []
        near = [(x, y, 9.0) for x in PST for y in YP] + [(30.0, 192.0, 14.0), (66.0, 214.0, 12.0), (131.0, 199.0, 12.0), (112.0, 224.0, 9.0), (150.0, 214.0, 7.0), (160.0, 194.0, 9.0)]
        for i in range(3300):
            if i % 3:
                x, y = rng.uniform(x0 + 2, x1 - 2), rng.uniform(y0 + 2, y1 - 2)
            else:                                                # thicker round the pockets' legs and the piles
                q = near[rng.integers(0, len(near))]
                x, y = rng.normal(q[0], q[2]), rng.normal(q[1], q[2])
            r = rng.uniform(0.5, 1.25)
            k = rng.integers(4, 7)
            a0 = rng.uniform(0, 6)
            peb.append(poly([(x + r * rng.uniform(0.75, 1.1) * math.cos(a0 + math.tau * i_ / k), y + r * rng.uniform(0.75, 1.1) * math.sin(a0 + math.tau * i_ / k)) for i_ in range(k)]))
        ok = B.off(G, -1.0) - bz - way
        lo, hi = cs_union(peb) ^ ok, cs_union(peb[::3]) ^ ok
        g = g + slab(B.open_(lo, 0.24), ZG - 0.1, ZG + 0.4) + slab(B.open_(hi, 0.24), ZG + 0.3, ZG + 0.6)
        # the track's centre, scored where it goes, and its name at the west end
        tw, L = B.words("TRACK", 5.0, (60.0, YT + 3.0), t=0.95, s=0.9)
        ctr = cs_union([rect(x, YT - 0.4, x + 5.0, YT + 0.4) for x in np.arange(x0 + 3.0, x1 - 6, 9.0)]) + tw
        g = g - slab(ctr, ZG - 0.6, ZG + 1)
        g = (g + union(pads)) - union(cutd)
        # nothing is seen inside the walls: the base is open there, but for a wide tie down the joint
        op = [rect(a, b, c, d) for a, c in ((17.0, 60.0), (70.0, 114.0), (124.0, 169.0), (177.0, 220.0)) for b, d in ((86.0, 105.0), (128.0, 139.0 if a > 170 else 147.0))]
        op += [rect(165.0, 208.0, 193.0, 225.0), rect(199.0, 208.0, 225.0, 225.0)]
        g = g - slab(cs_union([q.offset(3.0, RND, 2.0, 24) for q in op]), -1, 9)
        # two halves, joined under the building with three dovetails
        yj = 117.0
        S_, N_ = g ^ box([-9, -9, -9], [400, yj - 0.05, 60]), g ^ box([-9, yj + 0.05, -9], [400, 400, 60])
        dv = cs_union([poly([(x - 5, yj + 0.2), (x - 5, yj - 0.2), (x - 8, yj - 7), (x + 8, yj - 7), (x + 5, yj - 0.2), (x + 5, yj + 0.2)]) for x in (34.0, 92.0, 146.0, 200.0)])
        N_ = N_ + slab(dv, 0, ZG - 1.4)
        S_ = S_ - slab(B.off(dv, 0.15), -1, ZG - 1.2)
        self.add("BASE-track", "Cinder", B.main_(S_), group="foundation", h=ZG, c1="Coal")
        self.add("BASE-yard", "Cinder", B.main_(N_), group="foundation", h=ZG, c1="Coal")
        # the front step
        q = [slab(rect(67.0, YF - 1.95 - 7.0, 81.0, YF - 1.95), ZG, ZF), slab(rect(81.0 - 0.1, YF - 8.95, 83.6, YF - 1.95), ZG, ZF - 2.6), slab(rect(83.5, YF - 8.95, 86.2, YF - 1.95), ZG, ZF - 5.2)]
        m = union(q) - union([box([60, 0, z], [90, YF - 8.55, z + 0.4]) for z in (4.6, 7.0)]) + slab(rect(66.6, YF - 9.25, 81.4, YF - 1.95), ZF - 1.2, ZF)
        self.add("STOOP", "Walnut", m - slab(cs_union([rect(x, 0, x + 0.5, 90) for x in (70, 73.4, 77)]) ^ rect(0, 0, 80.4, 90), ZF - 0.4, ZF + 1), group="extras")
        self.say("ground")

    def yard(self):
        """What a breaker leaves lying about."""
        self.beds = []
        def put(name, colour, m, x, y, r=0.0, sink=0.4, h=None, c1=None, bed=True, foot=False):
            q = m.rotate([0, 0, r]).translate([x, y, ZG - sink])
            if bed:
                self.beds.append(B.off(cs_union([q.slice(ZG - sink + e) for e in (0.02, 0.1, 0.2, 0.3, 0.39)]), 0.32))
            self.add(name, colour, q, group="extras", h=h, c1=c1, foot=foot)
        # the culm bank behind the foot of the plane
        def f(x, y):
            a, b = (x - 29.0) / 25.0, (y - 214.5) / 20.0
            t = math.atan2(b, a)
            r = math.hypot(a, b) * (1 + 0.07 * math.sin(3 * t + 1.0) + 0.05 * math.sin(5 * t))
            v = 21.0 * min(1.0, 1.35 * max(0.0, 1 - r)) ** 0.9 + 1.2 * math.sin(x * 0.45) * math.cos(y * 0.38) * max(0.0, 1 - r) ** 0.5
            a, b = (x - 54.0) / 17.0, (y - 219.5) / 13.5
            return max(0.0, v, 12.0 * max(0.0, 1 - math.hypot(a, b) * (1 + 0.06 * math.sin(4 * math.atan2(b, a)))) ** 0.85)
        put("CULM", "Coal", B.main_(B.heap(f, 5.4, 194.0, 72.0, 234.4, seed=1, big=2.6)), 0, 0)
        g = lambda x, y: 10.5 * max(0.0, 1 - math.hypot((x - 131.5) / 14.0, (y - 216) / 13.5) * (1 + 0.06 * math.sin(3 * math.atan2(y - 216, x - 131.5)))) ** 0.75
        put("COAL-PILE", "Coal", B.main_(B.heap(g, 116.0, 201.0, 147.0, 231.0, seed=2, big=2.4)), 0, 0)
        put("PROPS", "Walnut", B.props(38.0, 3), 62.0, 2.7)
        put("ROLL", "Iron", B.crusher_roll(), 215.6, 158.0)
        put("BARRELS", "Iron", B.barrels(3), 18.0, 1.2)
        put("SAND-BOX", "Gray", B.sand_box(), 96.0, 2.2, 0)
        put("GEARS", "Rust", B.main_(B.bull_gear(6.5, 18) + B.bull_gear(4.6, 13, 5.4, 4).translate([10.4, 0.6, 0]) + box([3, -3, 0], [9, 3, 1.2])), 86.0, 196.9)
        put("STEPS-boilers", "Walnut", union([box([-6.4, -8.6, 0], [6.4, 0, ZF - ZG + 0.4]), box([-9.0, -8.6, 0], [-6.3, 0, ZF - ZG - 2.2]), box([-11.6, -8.6, 0], [-8.9, 0, ZF - ZG - 4.8])]).rotate([0, 0, 180]), 188.0, YRH + 2.05)


def _ridged(w, a, b, z0, z1, w0):
    """A conveyor's low gabled roof of iron, ribs down both slopes, lying along v from a to b, solid."""
    m = M.hull_points([(s * w / 2, y, z) for s in (-1, 1) for y in (a, b) for z in (z0, z0 + 0.6)] + [(s * 0.6, y, z1) for s in (-1, 1) for y in (a, b)])
    m = m + M.hull_points([(s * w0 / 2, y, z0 - 1.4) for s in (-1, 1) for y in (a + 1.3, b)] + [(s * w / 2, y, z0) for s in (-1, 1) for y in (a, b)])      # a cove under its eaves
    r = []
    for y in np.arange(a + 0.5, b - 0.8, 1.7):
        r.append(M.hull_points([(s * w / 2, y + e, z0 + 0.3 + q) for s in (-1, 1) for e in (0, 0.75) for q in (0.0, 0.75)] + [(s * 0.6, y + e, z1 + 0.45) for s in (-1, 1) for e in (0, 0.75)]))
    return m + union(r) + box([-1.0, a, z1 - 0.4], [1.0, b, z1 + 0.8])


def _bow(w, h, n=41):
    x = np.linspace(-w, w, n)
    return poly([(p, 0.8 + h * (1 - (p / w) ** 2)) for p in x][::-1] + [(-w, 0), (w, 0)])


def _prism(cs, along):
    """A drawing in (y, z) run the whole length along x, or one in (x, z) along y."""
    return B._pos(M.extrude(cs, 500).transform(np.array([[0, 0, 1.0, -50], [1.0, 0, 0, 0], [0, 1.0, 0, 0]] if along == "x" else [[1.0, 0, 0, 0], [0, 0, 1.0, -50], [0, 1.0, 0, 0]])))


def _over(c, z, s, ridge):
    """All that lies over a pair of slopes ``s`` that meet at height ``z`` over ``c``."""
    return _prism(poly([(c - 60, z - 60 * s), (c, z), (c + 60, z - 60 * s), (c + 60, z + 90), (c - 60, z + 90)]), ridge)


def _collar(x, y, w, z, d, h):
    return M.hull_points([(x + s * (w + e), y + r * (w + e), q) for s in (-1, 1) for r in (-1, 1) for e, q in ((0, z), (d, z + d), (d, z + d + h), (0, z + 2 * d + h))])


def _pos_box(a, b):
    return box(a, b)


def _ccw(p):
    a = sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))
    return p if a > 0 else p[::-1]


def _shift(A, u, v, w):
    A = np.array(A, float)
    return np.c_[A[:, :3], A[:, 3] + A[:, 0] * u + A[:, 1] * v + A[:, 2] * w]


def build():
    m = Breaker()
    m.tops()
    m.walls()
    m.bands()
    m.pockets()
    m.roofs()
    m.headtop()
    m.doors()
    m.stair()
    m.plane()
    m.boilers()
    m.scale()
    m.shanty()
    m.ground()
    print("specks dropped:", m.kit.drop_specks())
    return m.kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUTD = os.path.join(HERE, "..", "..", "out", "corrigan")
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
        for p in kit.parts:
            n = [c.volume() for c in p.solid.decompose() if c.volume() > 0.01]
            if len(n) > 1:
                print("pieces:", p.name, len(n), [round(v, 1) for v in sorted(n)[:4]])
    kit.render_npz(os.path.join(OUTD, "corrigan.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUTD, "kit"), layer=0.2)
        slice_check(os.path.join(OUTD, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
