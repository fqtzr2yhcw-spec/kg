"""The Halloran: an original HO-scale (1:87.1) New England three-decker of 1894; building 125 of the city and factory batch.
Its ornament is hoarch.threedecker.

Three flats stacked under one roof, one family to each: every floor has its own lined siding and colour, its own window heads, porch
posts, railing and carving. A round bow climbs one front corner to a turret under a lobed bell cap; three tiers of porches fill the
rest of the front and turn the other corner under a gable with the name and the year; a square bay and a stair hall stand on the
sides; behind are three more porches with the washing out and an open stair going up between them. On its own city lot: a brick walk
under a grape arbor, a vegetable patch, a workshop, a hen-house.

usage: python3 -m hoarch.buildings.halloran [check] [export]
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from hoarch import threedecker as X
from hoarch.core import Facade, box, circle, cs_union, inv34, poly, rect, revolve, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block
from hoarch.storybook import peel_foot

MIT, RND = JoinType.Miter, JoinType.Round
NAME = "The Halloran"
COLORS = {"Olive": "#847D48", "Brick": "#9D432C", "Mustard": "#E4BD68", "Cream": "#FCECD6", "Slate": "#43403D", "Brown": "#6F5034", "Granite": "#A6A9AA", "Green": "#3F8E43",
          "Windows_Cream": "#FCECD6", "Windows_Blue": "#042F56"}
RENDER_MAT = {"Olive": "hafirst", "Brick": "hasecond", "Mustard": "hathird", "Cream": "hatrim", "Slate": "haroof", "Brown": "hawood", "Granite": "hastone", "Green": "hagreen",
              "Windows_Cream": "hatrim", "Windows_Blue": "hadoor", "Glass": "glass"}
_R = {"Olive": 0.7, "Brick": 0.7, "Mustard": 0.7, "Cream": 0.6, "Slate": 0.65, "Brown": 0.8, "Granite": 0.95, "Green": 0.9, "Windows_Blue": 0.5}
PALETTE = {RENDER_MAT[k]: [COLORS[k], r, 0.0] for k, r in _R.items()}
VIEWS = {"hero": [-36, 14, 70, 0.71, [0, 0, -20]], "front": [0, 7, 85, 0.8, [0, 0, -2]], "rear": [150, 20, 70, 0.75, [0, 0, -22]], "left": [-90, 8, 85, 0.9, [0, 0, -4]], "right": [62, 14, 70, 0.95, [0, 0, -6]],
         "porch": [16, 9, 85, None, [126, 28, 62], 330], "bow": [-48, 8, 85, None, [44, 30, 74], 330], "crown": [-34, 14, 85, None, [60, 40, 166], 330], "back": [168, 12, 85, None, [92, 194, 62], 400],
         "roof": [-30, 44, 70, 0.7, [0, 0, 30]], "yard": [140, 27, 85, None, [150, 196, 22], 400], "gable": [6, 8, 85, None, [140, 24, 140], 230], "steps": [-36, 14, 70, 0.82, [0, 0, -20]]}

# ------------------------------------------------------------------ the plan and the heights
W, D = 226.0, 236.0                                # the lot
X0, X1, Y0, Y1 = 22.0, 160.0, 50.0, 172.0          # the house
C, RB, RS = (47.0, 46.0), 26.0, 28.6               # the bow: its wall, and the carved front that stands on it
A0, AH = -122.0, 80.0                              # where the front of the bow looks, and how far it goes either way
LIGHTS = (-54.0, -18.0, 18.0, 54.0)
ZL, ZF, PITCH = 2.4, 13.0, 40.0
F = [ZF, ZF + PITCH, ZF + 2 * PITCH]               # the three floors
HW = 34.0                                          # a storey's walls; the cornice over them makes up the rest
ZR = 137.0                                         # the roof's underside
ZE = ZR
S1, RJ = F[0] + HW, 6.0
T = 1.8                                            # the walls: four lines of a 0.4 mm nozzle, the siding outside them
BAY, HALL = rect(X0 - 11, 96, X0 + 1, 134), rect(X1 - 1, 108, X1 + 12, 146)
BODY = rect(X0, Y0, X1, Y1) + BAY + HALL
BOW = circle(C, RB, 144)
P = BODY + BOW
Q = BODY + circle(C, RS, 144)                      # what the cornices go round
PY, PX, PE = 30.0, 182.0, 100.0                    # the porches: their front, their side, where the side one ends
PORCH = (rect(C[0] + 8, PY, PX, Y0) + rect(X1, PY, PX, PE)) - circle(C, RS + 0.25, 144)
BX0, BX1, BY = 40.0, 146.0, 194.0                  # the back porches
BACKP = rect(BX0, Y1, BX1, BY)
TABS = [rect(106.0, BY - 1, 124.0, BY + 9.6), rect(BX0, BY - 1, 64.0, BY + 9.6), rect(84.5, BY - 1, 102.5, BY + 9.6)]      # the stair's landings
OV = 8.0

LEFT, REAR, RIGHT, FRONT = Facade((X0, Y1), (X0, Y0)), Facade((X1, Y1), (X0, Y1)), Facade((X1, Y0), (X1, Y1)), Facade((X0, Y0), (X1, Y0))
BAYF, HALLF = Facade((X0 - 11, 134), (X0 - 11, 96)), Facade((X1 + 12, 108), (X1 + 12, 146))
FAC = dict(left=LEFT, rear=REAR, right=RIGHT, front=FRONT, bay=BAYF, hall=HALLF)
CORNERS = [(X0 - 11, 96, -1, -1), (X0 - 11, 134, -1, 1), (X1 + 12, 108, 1, -1), (X1 + 12, 146, 1, 1), (X0, Y1, -1, 1), (X1, Y1, 1, 1)]
# the straight walls that show, as (facade, from, to)
RUNS = [(LEFT, Y1 - 96 + 0.0, Y1 - 61.0), (BAYF, 0, 38), (Facade((X0 - 11, 96), (X0, 96)), 0, 11), (Facade((X0, 134), (X0 - 11, 134)), 0, 11), (LEFT, 0, Y1 - 134), (REAR, 0, X1 - BX1 - 3.8), (REAR, X1 - BX0 + 3.8, X1 - X0),
        (RIGHT, 146 - Y0, Y1 - Y0), (HALLF, 0, 38), (Facade((X1, 108), (X1 + 12, 108)), 0, 12), (Facade((X1 + 12, 146), (X1, 146)), 0, 12)]

JOINT1 = dict(pitch=8.2, margin=0.0, layers=[dict(kind="frieze", h=3.6, orn="threestrandplait"), dict(kind="course", h=0.8, orn="pearls"), dict(kind="crown", h=1.6, orn="rolledshelf")])
JOINT2 = dict(pitch=11.0, margin=0.0, layers=[dict(kind="course", h=2.4, orn="knittedstitches"), dict(kind="frieze", h=1.6, orn="painteddrops"), dict(kind="crown", h=2.0, orn="ogeeshelf")])
EAVE = dict(pitch=13.0, margin=0.0, layers=[dict(kind="frieze", h=4.6, orn="arrowsash"), dict(kind="course", h=5.4, orn="pairedharpbrackets"), dict(kind="crown", h=2.4, orn="slottedsoffit")])


def _windows():
    """[(facade, name, u, z, spec, floor)]"""
    out = []
    for k in (1, 2, 3):
        z = F[k - 1]
        a, b = X.WIN[k](), X.WIN[k](10.8, {1: 17.6, 2: 18.2, 3: 18.0}[k], 5.2 if k != 2 else 4.8)
        v = {1: 6.8, 2: 7.0, 3: 6.6}[k]
        out += [("left", f"single-{k}-left-1", Y1 - 78.5, z + v, a, k), ("left", f"single-{k}-left-2", Y1 - 153.0, z + v, a, k), ("bay", f"triple-{k}-bay", 19.0, z + v, b, k)]
        out += [("rear", f"single-{k}-rear-{i + 1}", X1 - x, z + v, a, k) for i, x in enumerate((60.0, 106.0, 130.0))]
        out += [("right", f"single-{k}-side-{i + 1}", y - Y0, z + v, a, k) for i, y in enumerate((63.5, 86.0, 159.0))]
        out += [("front", f"triple-{k}-porch", 141.0 - X0, z + v, b, k), ("hall", f"stair-{k}", 19.0, z + (7.0 if k < 3 else 6.0), X.win_stair(k), k)]
    return out


WINS = _windows()
DOORS = [("front", f"front-{k}", 105.75 - X0, F[k - 1], (X.door_one, X.door_two, X.door_three)[k - 1](), k) for k in (1, 2, 3)] + [("rear", f"back-{k}", X1 - 83.0, F[k - 1], X.door_back(k), k) for k in (1, 2, 3)]
BLOCKS = [Block("house", [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], ZF, ZR), Block("bay", [(X0 - 11, 96), (X0, 96), (X0, 134), (X0 - 11, 134)], ZF, ZR), Block("hall", [(X1, 108), (X1 + 12, 108), (X1 + 12, 146), (X1, 146)], ZF, ZR)]


def _ops():
    out = []
    for f, n, u, z, s, k in WINS + DOORS:
        B = BLOCKS[{"bay": 1, "hall": 2}.get(f, 0)]
        m = (FAC[f].p0 + FAC[f].p1) / 2
        out.append(SimpleNamespace(name=n, kind="door" if (f, n) in {(d[0], d[1]) for d in DOORS} else "window", block=B, edge=B.locate(m[0], m[1])[0], u=u, v0=z - ZF, spec=dict(cut=s["cut"], landing=s["seat"])))
    return out


OPENINGS = _ops()

# ------------------------------------------------------------------ helpers
_main = lambda m: max(m.decompose(), key=lambda c: c.volume())
_PIN = 4.4
PINS = [(X0 + _PIN, 140.0), (X0 + _PIN, Y1 - _PIN), (X1 - _PIN, Y1 - _PIN), (X1 - _PIN, 102.0), (X1 - _PIN, Y0 + _PIN), (90.0, Y0 + _PIN), (X0 + _PIN, 90.0)]


def _sq(r, pts=PINS):
    return cs_union([rect(x - r, y - r, x + r, y + r) for x, y in pts])


def _at(A, u, v, w=0.0):
    A = np.array(A, float)
    return np.c_[A[:, :3], A[:, 3] + A[:, 0] * u + A[:, 1] * v + A[:, 2] * w]


def _legs(p, d, L=3.4):
    """An L round every corner that shows, ``d`` proud of the wall."""
    r = p.offset(d, MIT, 4.0) - p
    return cs_union([r ^ rect(*sorted((x - sx * L, x + sx * (d + 1)))[:1], *sorted((y - sy * L, y + sy * (d + 1)))[:1], *sorted((x - sx * L, x + sx * (d + 1)))[1:], *sorted((y - sy * L, y + sy * (d + 1)))[1:]) for x, y, sx, sy in CORNERS])


def tangent(deg, r):
    a = math.radians(A0 + deg)
    n = np.array([math.cos(a), math.sin(a)])
    u = np.array([-n[1], n[0]])
    return np.array([[u[0], 0, n[0], C[0] + r * n[0]], [u[1], 0, n[1], C[1] + r * n[1]], [0, 1.0, 0, 0]])


def sector(half, r0, r1, mid=A0):
    a = np.radians(mid + np.linspace(-half, half, 61))
    return poly(np.vstack([np.c_[r1 * np.cos(a), r1 * np.sin(a)], np.c_[r0 * np.cos(a), r0 * np.sin(a)][::-1]]) + C)


def slates(cs, p=2.9, w=0.5, d=0.6, phase=0.0):
    """Notches ``p`` apart all along the outline of ``cs``."""
    out = []
    for q in cs.to_polygons():
        q = np.vstack([q, q[:1]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        n = max(4, round(s[-1] / p))
        for t in (np.arange(n) + phase) * s[-1] / n:
            i = min(np.searchsorted(s, t, side="right") - 1, len(q) - 2)
            u = (q[i + 1] - q[i]) / max(s[i + 1] - s[i], 1e-9)
            c = q[i] + u * (t - s[i])
            if min(t - s[i], s[i + 1] - t) < 0.7 and s[i + 1] - s[i] > 4:
                continue
            nn = np.array([-u[1], u[0]])
            out.append(np.array([c - u * w / 2 - nn * d, c + u * w / 2 - nn * d, c + u * w / 2 + nn * d, c - u * w / 2 + nn * d]))
    return cs_union([poly(o) for o in out])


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

    def flat(self, name, A, m, h, c0, c1, group="", key=None, glass=None):
        """Printed on its back in two colours, the change ``h`` up."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], h + 0.004)
        r = [(c0, lo.transform(A)), (c1, hi.transform(A))]
        return self.add(name, c0, m.transform(A), A=A, group=group, change=(h, c1), render=r, key=key)

    def rise(self, name, m, z, c0, c1, group="", flip=False, foot=False, key=None):
        """Printed standing (or, ``flip``, upside down), the colour changing at the height ``z``."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z - 0.004 if flip else z + 0.004)
        b = m.bounding_box()
        a, q = (hi, lo) if flip else (lo, hi)
        return self.add(name, c0, m, P=print_flip() if flip else None, group=group, change=((b[5] - z) if flip else (z - b[2]), c1), render=[(c0, a), (c1, q)], foot=foot, key=key)

    # -------------------------------------------------------------- walls
    def walls(self):
        for k in (1, 2, 3):
            col = ("Olive", "Brick", "Mustard")[k - 1]
            z0 = F[k - 1]
            z1 = z0 + HW
            inn = P.offset(-T, MIT, 4.0)
            m = slab(P - inn, z0, z1) + slab(_sq(2.3) ^ P.offset(-0.6, MIT, 4.0), z0, z1)
            sk = [slab(P.offset(d, MIT, 4.0) - P.offset(-0.3, MIT, 4.0), z0 + a, z0 + b) for a, b, d in X.SKIN[k](0.0, HW) if d > 0 and not (k == 3 and 26.5 < a < 32.0)]
            m = m + union(sk)
            if k == 3:                                          # a band of slanted boards right round the house, at the heads of the windows
                m = m + union([ext(X.herring(b - a - 0.2, 5.0), -0.05, 0.5).transform(_at(f.A, a + 0.1, z0 + 26.9)) for f, a, b in RUNS + [(FRONT, 51.0, X1 - X0), (RIGHT, 0.0, 58.0), (REAR, 0.0, X1 - X0)]])
            # bare wall where the bow's front, the corner boards, the porch beams' ends and the frames go
            m = m - slab(sector(AH + 0.6, RB, RB + 3), z0 - 1, z1 + 1) - slab(_legs(P, 1.2, 3.55), z0 - 1, z1 + 1)
            cut, bed = [], []
            for f, n, u, z, s, kk in WINS + DOORS:
                if kk != k:
                    continue
                A = _at(FAC[f].A, u, z)
                q = s["seat"].bounds()
                assert q[1] + z > z0 - 0.05 and q[3] + z < z1 + 0.05, (n, "too high or low", q[1] + z - z0, z1 - q[3] - z)
                door = "leaf" in s or s["cut"].bounds()[1] + z < z0 + 0.1
                cut.append(ext(s["cut"], -9.0, 3.0).transform(A))
                bed.append(ext(s["seat"].offset(0.25, MIT, 4.0), 0.0, 3.0).transform(A))
                hi, lo = (s["insert"] - s["glass"]).split_by_plane([0, 0, 1.0], 0.004)
                if door:
                    self.add("DOOR-" + n, "Windows_Blue", s["insert"].transform(A), A=A, group="inserts", change=(2.2, "Windows_Cream"), render=[("Glass", s["glass"].transform(A)), ("Windows_Blue", lo.transform(A)), ("Windows_Cream", hi.transform(A))])
                else:
                    self.add("WIN-" + n, "Windows_Cream", s["insert"].transform(A), A=A, group="inserts", key="WIN-" + "-".join(n.split("-")[:2]), render=[("Glass", s["glass"].transform(A)), ("Windows_Cream", (lo + hi).transform(A))])
            m = m - union(cut) - union(bed)
            m = m - slab(_sq(1.38), z0 - 1, z0 + 1.8) + slab(_sq(1.2), z1 - 0.05, z1 + (RJ if k < 3 else ZR - F[2] - HW) + 1.6)
            self.add(f"WALLS-{k}", col, _main(m), group="walls")
            # the bow's carved front, its glass, its four carvings
            A = math.radians(AH) * RS
            at = [math.radians(d) * RS for d in LIGHTS]
            fr = X.bow_front(k, A, HW, at)
            fr = X.wrap(fr, C, RS, A0).translate([0, 0, z0])
            names = {1: ("shamrock", "harp", "shamrock", "harp"), 2: ("gourd", "horse", "gourd", "horse2"), 3: ("maple", "ship", "shoes", "maple")}[k]
            for i, d in enumerate(LIGHTS):
                B = tangent(d, 27.2)
                fr = fr - ext(X.panel_cs().translate((0, z0 + 0.9)), 0, 9).transform(B)
                self.flat(f"CARVING-{names[i]}-{k}-{i + 1}", _at(B, 0, z0 + 0.9, 0.02), X.carving(names[i]), 1.2, ("Brick", "Olive", "Brick")[k - 1], "Cream", group="walls", key=f"CARVING-{names[i]}-{k}")
            self.rise(f"BOW-{k}", _main(fr), z0 + 10.0, col, "Cream", group="walls")
            g = A - 2.9
            self.add(f"BOW-GLASS-{k}", "Slate", X.wrap(ext(rect(-g, 0.15, g, HW - 9.4 - 0.3), -2.4, -1.45), C, RS, A0).translate([0, 0, z0 + 9.4]), group="walls",
                     render=[("Glass", X.wrap(ext(rect(-g, 0.15, g, HW - 9.4 - 0.3), -2.4, -1.45), C, RS, A0).translate([0, 0, z0 + 9.4]))])
        self.say("walls")

    # -------------------------------------------------------------- cornices, the corner boards hanging from them
    def around(self, orn, z, w0, w1):
        """``orn(L)`` stood along every straight wall that shows, and bent round the bow."""
        out = [ext(orn(b - a), w0, w1).transform(_at(f.A, a, z)) for f, a, b in RUNS if b - a > 8]
        L = 2 * math.radians(86) * RS
        out.append(X.wrap(ext(orn(L).translate((-L / 2, 0)), w0, w1), C, RS, A0).translate([0, 0, z]))
        return union(out)

    def ring(self, z0, z1, steps):
        """Courses round the house [(from, to, how far out)], cut off flat where the porches stand."""
        i = P.offset(-T, MIT, 4.0)
        off = (PORCH + BACKP).offset(0.7, MIT, 4.0) + (rect(BX0 - 3.6, Y1, BX1 + 3.6, BY) if z0 > F[2] else CS()) - Q
        m = union([slab((Q.offset(o, MIT, 4.0) - i) - off, z0 + a, z0 + b) for a, b, o in steps])
        return m + slab(_sq(2.6) ^ Q.offset(-0.6, MIT, 4.0), z0, z1) - slab(_sq(1.38), z0 - 1, z1 + 1), off

    def cornices(self):
        def legs(k, z0):
            d = _legs(P, 1.0, 3.4)
            m = slab(d, z0, z0 + HW + 0.05)
            m = m + slab(_legs(P, 1.4, 3.4), z0, z0 + 2.4) + union([slab(_legs(P, 1.0 + 0.2 * j, 3.4), z0 + HW - 2.0 + 0.4 * j, z0 + HW + 0.05) for j in (1, 2)])
            cuts = []
            for x, y, sx, sy in CORNERS:                        # each floor cuts its own mark in them
                fx = Facade((x, y - 0), (x + 1, y)) if sy < 0 else Facade((x + 1, y), (x, y))
                for A in (np.array([[1.0, 0, 0, x - sx * 1.7], [0, 0, sy, y], [0, 1.0, 0, z0]]), np.array([[0, 0, sx, x], [1.0, 0, 0, y - sy * 1.7], [0, 1.0, 0, z0]])):
                    if k == 1:
                        g = rect(-0.95, 4, -0.4, 30) + rect(0.4, 4, 0.95, 30)
                    elif k == 2:
                        g = cs_union([circle((0, v), 0.75, 14) for v in np.arange(4.6, 30, 2.6)])
                    else:
                        g = cs_union([poly([(-1.0, v), (0, v + 1.0), (1.0, v), (1.0, v + 0.7), (0, v + 1.7), (-1.0, v + 0.7)]) for v in np.arange(4.4, 29, 2.0)])
                    cuts.append(ext(g, 0.55, 3).transform(A))
            return m - union(cuts)
        # over the first floor: a plait, a row of pearls, a rolled shelf
        z = F[0] + HW
        m, off = self.ring(z, z + 4.4, [(0, 0.8, 1.0), (0.8, 3.6, 0.4), (3.6, 4.4, 1.0)])
        o = self.around(lambda L: X.plait(L, 2.8, 8.2, 0.9, 0.42), z + 0.8, 0.35, 1.2)
        m = m + (o - slab(off, z - 9, z + 9)) + legs(1, F[0])
        self.add("FRIEZE-1", "Cream", _main(m), P=print_flip(), group="cornice")
        z += 4.4
        m, off = self.ring(z, z + 1.6, [(0, 0.4, 2.2), (0.4, 1.2, 2.8), (1.2, 1.6, 2.4)])
        self.add("SHELF-1", "Brick", _main(m), P=print_flip(), group="cornice")
        # over the second: knitted stitches on a swelling band, an ogee shelf
        z = F[1] + HW
        m, off = self.ring(z, z + 4.0, [(0, 0.6, 0.8), (0.6, 3.4, 0.4), (3.4, 4.0, 1.2)])
        o = self.around(lambda L: X.knit(L, 2.8, 2.7), z + 0.6, 0.35, 1.2)
        m = m + (o - slab(off, z - 9, z + 9)) + legs(2, F[1])
        self.add("FRIEZE-2", "Cream", _main(m), P=print_flip(), group="cornice")
        z += 4.0
        m, off = self.ring(z, z + 2.0, [(0, 0.4, 1.6), (0.4, 0.8, 2.0), (0.8, 1.2, 2.6), (1.2, 2.0, 3.2)])
        self.add("SHELF-2", "Mustard", _main(m), P=print_flip(), group="cornice")
        # under the roof: a woven sash, paired solid brackets
        z = F[2] + HW
        h = ZR - z
        m, off = self.ring(z, z + h, [(0, 0.8, 1.0), (0.8, 5.0, 0.4), (5.0, 5.8, 1.0), (5.8, 8.8, 0.6), (8.8, h, 1.6)])
        o = self.around(lambda L: X.arrows(L, 4.2, 4.6, 1.0), z + 0.8, 0.35, 1.3)
        m = m + (o - slab(off, z - 9, z + 19)) + legs(3, F[2])
        prof = poly([(0.2, 0.4), (1.5, 0.4), (2.2, 1.4), (1.9, 2.6), (2.4, 4.0), (4.0, 5.0), (5.6, 5.6), (6.6, 6.8), (6.9, 8.6), (6.9, h), (0.2, h)])      # (out, up)
        prof = prof.offset(0.3, RND, 2.0, 12).offset(-0.6, RND, 2.0, 12).offset(0.3, RND, 2.0, 12)
        eye = circle((4.5, 7.6), 1.15, 18)
        br = ext(prof, 0, 1.8) - ext(eye, -1, 0.4) - ext(eye, 1.4, 3)
        out = []
        for f, a, b in RUNS:
            if b - a < 7:
                continue
            n = max(1, round((b - a - 5.0) / 13.0))
            for c in (np.linspace(a + 4.4, b - 4.4, n + 1) if b - a > 13 else [(a + b) / 2]):
                for e in ((-1.9, 1.9) if b - a > 13 else (0.0,)):
                    B = np.array([[f.n[0], 0, f.u[0], f.p0[0] + f.u[0] * (c + e - 0.9)], [f.n[1], 0, f.u[1], f.p0[1] + f.u[1] * (c + e - 0.9)], [0, 1.0, 0, z]])
                    out.append(br.transform(B))
        for d in np.linspace(-76, 76, 7):
            for e in (-3.9, 3.9):
                B = tangent(d + e, RS)
                out.append(br.transform(np.c_[B[:, 2], B[:, 1], -B[:, 0], B[:, 3] + B[:, 0] * 0.9 + np.array([0, 0, z])]))
        m = m + (union(out) - slab(off, z - 9, z + 19))
        self.add("EAVE", "Cream", _main(m), P=print_flip(), group="cornice")
        self.say("cornices")

    # -------------------------------------------------------------- the roof
    def roof(self):
        rf = Q + PORCH
        zc = ZR + 2.4
        fl = rf.offset(-2.4, MIT, 4.0) - _sq(2.8) - (circle(C, RS, 144) - circle(C, RB - T, 144))      # open inside the wall tops
        S, N = 1.2, 17
        m = slab(rf.offset(OV - 1.2, MIT, 4.0) - fl, ZR, ZR + 0.6) + slab(rf.offset(OV - 0.6, MIT, 4.0) - fl, ZR + 0.59, ZR + 1.2) + slab(rf.offset(OV, MIT, 4.0) - fl, ZR + 1.19, zc)
        for o in (2.4, 4.2, 6.0):                                # boards in the soffit
            m = m - slab(rf.offset(o + 0.25, MIT, 4.0) - rf.offset(o - 0.25, MIT, 4.0), ZR - 1, ZR + 0.4)
        co = []
        gx, gw, gs = 148.5, 33.0, 0.74                           # the front gable: its middle, half its width, its pitch
        dy, dw = 115.0, 9.8                                     # the dormer over the bay
        for k in range(N):
            z = zc + S * k
            c = rf.offset(OV - S * k, MIT, 4.0)
            g = rect(gx - (gw - S * k / gs), 22.0, gx + (gw - S * k / gs), 22.0 + max(0.0, S * k - 2.0) + 3.0) if gw - S * k / gs > 1 else CS()
            h = S * k
            half = dw if h < 10.7 else dw + 1.4 - (h - 10.7) / 0.85
            q = rect(6.4, dy - half, 6.4 + max(0.0, h - 2.0) + 3.4, dy + half) if half > 0.6 else CS()
            o = cs_union([c, g, q])
            o = o - slates(o, 3.5, phase=0.5 * (k % 2))
            for i in range(3):                                   # hollow, open for the turret, no fin left thinner than 0.9
                y0 = z + 0.4 * i
                q = o - (rf.offset(OV - 2.8 - S * k - 0.4 * i, MIT, 4.0) - rect(gx - gw, 20, gx + gw, 25.5) - rect(5, dy - dw - 2, 11.0, dy + dw + 2)) - circle(C, RS + (1.6 if y0 > zc + 6.5 else 0.2), 144)
                co.append(slab(q.offset(-0.45, MIT, 4.0).offset(0.45, MIT, 4.0) ^ q, y0 - 0.01, y0 + 0.4))
        body = union(co)
        m = m + body
        m = m - slab(circle(C, RS + 0.2, 144), zc, zc + 60) - slab(_sq(1.38), ZR - 1, ZR + 1.8)
        z1 = zc + N * S
        self.rise("ROOF", _main(m), zc, "Cream", "Slate", group="roof")
        # the deck, its rolled kerb
        dk = rf.offset(OV - S * (N - 1) + 0.9, MIT, 4.0) - circle(C, RS + 1.6, 144)
        self.zd = z1 + 1.6
        d = slab(dk, z1, self.zd) + slab(dk - dk.offset(-3.9, MIT, 4.0), self.zd - 0.01, z1 + 3.0) + slab(dk.offset(0.6, RND, 2.0, 32) - dk.offset(-2.0, MIT, 4.0) - circle(C, RS + 1.6, 144), z1 + 0.6, z1 + 2.4)
        d = d - slab(cs_union([rect(x - 0.25, 0, x + 0.25, 300) for x in np.arange(44, 190, 12.0)]) ^ dk.offset(-4.1, MIT, 4.0), self.zd - 0.4, 400)
        self.deck, self.dk = d, dk
        # the name on the front gable, and the dormer's front
        A = np.array([[1.0, 0, 0, gx], [0, 0, -1.0, 21.95], [0, 1.0, 0, zc]])
        tr = lambda o: poly([(-gw - o / gs * 1.2, 0.05), (gw + o / gs * 1.2, 0.05), (0, gw * gs + o * 1.24)])
        a, b = tr(0.9), tr(0.9).offset(-2.5, MIT, 4.0)
        txt = X.text_cs("HALLORAN", 3.7, "serif", 0.12, 0.3).translate((0, 3.7)) + X.text_cs("1894", 3.4, "serif", 0.12, 0.35).translate((0, 9.7))
        sp = X.both(X.comma((9.1, 10.0), 12, 5.4, 1.9, -46)) + X.maple((0, 16.0), 3.0, False)
        m = ext(a, 0, 1.2) + ext((a - b) + ((txt + sp) ^ b), 1.19, 2.2) + ext(a - tr(-0.4), 2.19, 2.8)
        self.flat("GABLE", A, m, 1.2, "Brick", "Cream", group="roof")
        B = np.array([[0, 0, -1.0, 6.35], [-1.0, 0, 0, dy], [0, 1.0, 0, zc]])
        op = rect(-3.9, 6.4, 3.9, 10.6) + X.oval(3.9, 2.9, (0, 10.6), 40)
        vb = 4.75                                                # clear of the slope it stands on
        ht = lambda u: 11.0 + (dw + 1.9 - abs(u)) * 0.85
        face = poly([(-dw, vb), (dw, vb), (dw, 10.6), (dw + 1.9, 10.6), (dw + 1.9, 11.6), (0, ht(0) + 1.2), (-dw - 1.9, 11.6), (-dw - 1.9, 10.6), (-dw, 10.6)])
        bars = rect(-0.4, 0, 0.4, 20) + rect(-9, 9.4, 9, 10.2)
        gl = ext(op.offset(0.8), 0, 0.4)
        orn = X.shamrock((0, 16.0), 2.1, 0.0)
        fr = ext(face - op, 0, 1.2) + ext(op.offset(0.8), 0, 0.4) + ext(bars ^ op.offset(0.2), 0.39, 1.4) + ext((op.offset(1.3, RND, 2.0, 24) - op) + X.both(rect(dw - 1.8, vb, dw, 10.6)) + rect(-5.8, vb, 5.8, 6.4) + orn, 1.19, 2.0)
        fr = fr + ext((face - face.offset(-1.7, MIT, 4.0)) ^ rect(-99, 10.6, 99, 99), 1.19, 2.6)
        self.add("WIN-dormer", "Windows_Cream", fr.transform(B), A=B, group="roof", render=[("Glass", gl.transform(B)), ("Windows_Cream", (fr - gl).transform(B))])
        self.turret(zc)
        self.rooftop()
        self.say("roof")

    def turret(self, zc):
        """The bow goes on up through the roof: a round room of lights under a bell like a quince."""
        H = 24.6
        R = RS
        at = [math.radians(a) * R for a in (-88, -52, -16, 20, 56)]
        full = rect(-math.pi * R, 0, math.pi * R, H)
        w, zs, h = 8.4, 9.6, 10.6
        op = cs_union([rect(x - w / 2, zs, x + w / 2, zs + h - 3.0) + (X.oval(w / 2, 3.0, (x, zs + h - 3.0), 32)) for x in at])
        rel = [((op.offset(1.2, RND, 2.0, 24) - op) ^ rect(-999, zs, 999, 99), 0.6)]
        mids = [(a + b) / 2 for a, b in zip(at[:-1], at[1:])] + [at[0] - 9.0, at[-1] + 9.0]
        for x in mids:
            rel += [(rect(x - 1.8, 8.6, x + 1.8, H - 3.2), 0.6), (X.bellflower((x, zs + 0.6), 90, 7.4, 4.4), 1.3)]
        rel.append((X.rep(lambda q: circle((0, H - 1.7), 1.05, 18), 2 * math.pi * R, 99, 2 * math.pi * R / 60).translate((-math.pi * R, 0)), 1.2))
        m = ext(full, -2.4, 0.0) - ext(op, -9, 9) + union([X.soft(c - op, 0.0, d) for c, d in rel])
        m = m + ext(rect(-math.pi * R, zs - 1.5, math.pi * R, zs - 0.0), -0.1, 1.2) + ext(rect(-math.pi * R, zs - 1.9, math.pi * R, zs - 1.49), -0.1, 0.7) + ext(rect(-math.pi * R, H - 3.5, math.pi * R, H - 2.9), -0.1, 0.8)
        bars = cs_union([rect(x - 0.4, zs, x + 0.4, zs + h) + rect(x - w / 2 - .2, zs + 4.4, x + w / 2 + .2, zs + 5.3) for x in at])
        m = m + ext(bars ^ op.offset(0.3), -1.8, -0.6)
        t = X.wrap(m, C, R, A0) + slab(circle(C, R - 0.2, 144) - circle(C, R - 2.3, 144), 0, H)
        t = t - X.wrap(ext(op - bars, -9, 9), C, R, A0)
        t = t.translate([0, 0, zc + 0.05])
        self.add("TURRET", "Cream", _main(t), group="roof")
        g = X.wrap(ext(rect(-56, 0, 38, zs + h + 1.2), -3.6, -2.55), C, R, A0).translate([0, 0, zc + 0.05])
        self.add("TURRET-GLASS", "Slate", g, group="roof", render=[("Glass", g)])
        z = zc + 0.05 + H
        Rc, Hc = 34.0, 32.0
        E = 2.4                                                  # its cream eave: three steps out
        cap = X.lobed_cap([(Rc, E)] + [(r, E + v) for r, v in X.cap_profile(Rc, Hc)[1:]], 12, 0.13)
        cap = cap + slab(circle((0, 0), Rc - 1.4, 96), 0.0, 0.81) + slab(circle((0, 0), Rc - 0.6, 96), 0.8, 1.61) + slab(circle((0, 0), Rc + 0.2, 96), 1.6, E + 0.02) - slab(circle((0, 0), Rc - 3.4, 96) - circle((0, 0), Rc - 3.9, 96), -1, 0.4)
        cap = cap - revolve([(0, -1), (24.0, -1), (24.0, 0.02), (2.5, 21.5), (0, 21.5)], 72)
        top = E + Hc - 0.4
        cap = cap + slab(circle((0, 0), 1.2, 24), top - 1.0, top + 1.8)
        self.rise("CAP", _main(cap).translate([C[0], C[1], z]), z + E, "Cream", "Slate", group="roof")
        f = revolve([(0, 0)] + X.finial(0.0) + [(0, 16.0)], 32) - slab(circle((0, 0), 1.45, 24), -1, 2.2)
        self.add("FINIAL", "Mustard", f.translate([C[0], C[1], z + top]), group="roof")

    def rooftop(self):
        z = self.zd
        d = self.deck
        put = []
        for i, (k, x, y, h) in enumerate(((1, 66.0, 128.0, 27.0), (2, 136.0, 124.0, 23.0))):
            m = X.chimney(k, h).translate([x, y, z - 0.6])
            self.add(f"CHIMNEY-{i + 1}", "Brick", m, group="roof")
            put.append(m.slice(z - 0.3))
        b, r = X.loft()
        T_ = lambda m: m.translate([112.0, 76.0, z - 0.6])
        self.add("LOFT", "Mustard", T_(b), group="roof")
        self.add("LOFT-ROOF", "Slate", T_(r), group="roof", A=np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]))
        put.append(rect(112.0, 76.0, 138.0, 90.0))
        # a skylight over the stair, ribbed glass on a kerb
        sk = box((0, 0, 0), (18, 13, 2.4)) + box((-0.6, -0.6, 1.2), (18.6, 13.6, 2.4)) + M.hull_points([(0.4, 0.4, 2.39), (17.6, 0.4, 2.39), (0.4, 12.6, 2.39), (17.6, 12.6, 2.39), (4.0, 6.5, 7.0), (14.0, 6.5, 7.0)])
        ribs = union([M.batch_hull([M.sphere(0.5, 8).translate(p) for p in ((x, 0.6, 2.6), (4 + (x - 0.8) * 10 / 16.4, 6.5, 7.1))]) + M.batch_hull([M.sphere(0.5, 8).translate(p) for p in ((x, 12.4, 2.6), (4 + (x - 0.8) * 10 / 16.4, 6.5, 7.1))]) for x in np.linspace(0.8, 17.2, 6)])
        sk = (sk + ribs + M.batch_hull([M.sphere(0.65, 8).translate(p) for p in ((4, 6.5, 7.1), (14, 6.5, 7.1))])).translate([88.0, 126.0, z - 0.6])
        self.add("SKYLIGHT", "Cream", sk, group="roof")
        put.append(rect(88, 126, 106, 139))
        # tomatoes in tubs along the kerb
        t = union([M.cylinder(2.6, 2.8, 3.1, 20).translate([x, 0, 0]) for x in (0, 7.0, 14.0)]) + box((-1, -1.6, 0), (15, 1.6, 1.2)) + X.bush([(0, 0, 10.0), (7.0, 0, 11.5), (14.0, 0, 9.4)], 5, 2.6).translate([0, 0, 2.2])
        t = t.translate([112.0, 52.0, z - 0.6])
        self.rise("TOMATOES", _main(t), z - 0.6 + 2.6, "Brown", "Green", group="roof")
        put.append(t.slice(z - 0.3))
        for c in put:
            d = d - slab(c.offset(0.15, MIT, 4.0), z - 0.6, z + 9)
        # a sawn balustrade round the deck, standing in a groove in the kerb
        zk = z + 1.4                                             # the kerb's top
        ln = lambda o, i: (self.dk.offset(-1.95 + o, MIT, 4.0) - self.dk.offset(-1.95 - i, MIT, 4.0)) - circle(C, 36.4, 144)
        d = d - slab(ln(1.05, 1.05), zk - 0.6, zk + 1)
        rl = slab(ln(0.9, 0.9), zk - 0.6, zk + 0.8) + slab(ln(0.9, 0.9), zk + 0.7, zk + 6.6) + slab(ln(1.05, 1.05), zk + 6.0, zk + 6.4) + slab(ln(1.25, 1.25), zk + 6.4, zk + 7.6)
        cuts, posts = [], []
        for q in self.dk.offset(-1.95, MIT, 4.0).to_polygons():
            q = CS([q]).simplify(0.05).to_polygons()[0]
            for a, b in zip(q, np.roll(q, -1, 0)):
                L = float(np.linalg.norm(b - a))
                if L < 5 or min(np.linalg.norm(a - C), np.linalg.norm(b - C)) < RS + 2.0 and L < 8:
                    continue
                u = (b - a) / L
                nn = max(1, round(L / 26.0))
                for j in range(nn + 1):
                    posts.append(a + u * L * j / nn)
                for j in range(nn):
                    l = L / nn - 4.6
                    if l > 4.5:
                        f = X.rep(lambda q_: X.oval(1.0, 2.05, (0, 3.0)) + X.both(circle((q_ / 2, 4.3), 0.55, 14)), l, 9, 5.4)
                        o = a + u * (L * j / nn + 2.3)
                        cuts.append(ext(f, -3, 3).transform(np.array([[u[0], 0, u[1], o[0]], [u[1], 0, -u[0], o[1]], [0, 1.0, 0, zk + 0.6]])))
        rl = rl - union(cuts)
        keep = []
        for c in posts:
            if np.linalg.norm(c - C) > 38.4 and all(np.linalg.norm(c - k_) > 4 for k_ in keep):
                keep.append(c)
        for c in keep:
            rl = rl + box((c[0] - 1.6, c[1] - 1.6, zk), (c[0] + 1.6, c[1] + 1.6, zk + 7.8)) + M.sphere(1.55, 16).translate([c[0], c[1], zk + 8.9])
        self.add("ROOF-RAIL", "Cream", _main(rl), group="roof")
        self.add("ROOF-DECK", "Slate", _main(d), group="roof")

    # -------------------------------------------------------------- porches
    def tier(self, k, reg, zt, posts, lines, wall, tab=None, gap=(), wood=True, front=True):
        """One porch as it prints: the floor over it (its boards down on the bed), beams, sawn friezes, posts and railings hung from
        it. ``lines``: [(p, q)] pairs of posts with a beam between; ``gap``: which of them have no railing."""
        z0 = F[k - 1]
        H = zt - z0
        full = reg + (tab if tab is not None else CS())
        th = 2.4 if wood else 1.6                                # (the top ones are ceilings: nothing stands on them)
        m = slab(full.offset(0.5, MIT, 4.0) - Q.offset(0.05, MIT, 4.0), zt - 1.4, zt) + slab(full - Q.offset(0.05, MIT, 4.0), zt - th, zt - 1.39)
        if wood:                                                 # the boards run out from the wall
            gr = [rect(x - 0.22, 0, x + 0.22, Y0 if front else 400) for x in np.arange(60, PX - 1, 2.9)] if front else [rect(x - 0.22, Y1, x + 0.22, BY - 0.0) for x in np.arange(BX0 + 2.2, BX1 - 1, 2.9)]
            if front:
                gr += [rect(X1 + 0.0, y - 0.22, PX + 1, y + 0.22) for y in np.arange(Y0 + 1.6, PE - 1, 2.9)]
            m = m - slab(cs_union(gr) ^ full.offset(-0.5, MIT, 4.0), zt - 0.4, zt + 1)
        hb = 3.2
        for i, (p, q) in enumerate(lines):
            p, q = np.array(p, float), np.array(q, float)
            L = float(np.linalg.norm(q - p))
            u = (q - p) / L
            n = np.array([u[1], -u[0]])
            A = np.array([[u[0], 0, n[0], p[0]], [u[1], 0, n[1], p[1]], [0, 1.0, 0, z0]])
            m = m + ext(rect(-1.5, H - th - hb, L + 1.5, H - th + 0.1), -1.5, 1.5).transform(A) + ext(rect(-1.5, H - th - 0.9, L + 1.5, H - th + 0.1), -1.9, 1.9).transform(A)
            m = m + ext(X.frieze_cs(k, L - 3.0).translate((1.5, H - th - hb + 0.05)), -0.75, 0.75).transform(A)
            if i not in gap:
                r, b = X.rail_cs(k, L - 2.0)
                m = m + ext(b.translate((1.0, 0)), -0.7, 0.7).transform(A) + ext(r.translate((1.0, 0)), -1.1, 1.1).transform(A)
        for x, y in posts:
            m = m + X.post(k, H - th - hb + 0.05, block=None if front else 25.6).translate([x, y, z0])
            m = m + slab(rect(x - 2.6, y - 2.6, x + 2.6, y + 2.6), zt - th - hb - 0.8, zt - th + 0.05)
        if not front:                                            # the washing lines lie in notches across the posts
            m = m - box((BX0 - 9, BY - 0.7, z0 + 25.6 - 0.95), (BX1 + 9, BY + 9, z0 + 25.6 + 0.95))
        return m - slab(Q.offset(0.05, MIT, 4.0), 0, 400) - slab(Q.offset(0.7, MIT, 4.0), 0, z0 + HW + 0.1)

    def sockets(self, m, posts, z):
        return m - slab(cs_union([rect(x - 1.15, y - 1.15, x + 1.15, y + 1.15) for x, y in posts]), z - 1.6, z + 1)

    def porches(self):
        fx = [73.6, 95.0, 116.5, 138.0, 159.5, 180.0]
        yy = [54.0, 76.0, 98.0]
        posts = [(x, PY + 2.0) for x in fx] + [(180.0, y) for y in yy] + [(162.6, 98.0)]
        lines = [((a, 32.0), (b, 32.0)) for a, b in zip(fx[:-1], fx[1:])] + [((180.0, a), (180.0, b)) for a, b in zip([32.0] + yy[:-1], yy)] + [((180.0, 98.0), (162.6, 98.0))]
        self.fposts = posts
        # the first floor's deck, sawn boards hung from its edge down to the ground
        z = F[0]
        deck = lambda reg, fr: slab(reg.offset(0.5, MIT, 4.0) - P.offset(1.0, MIT, 4.0), z - 1.4, z) + slab(reg - P.offset(1.0, MIT, 4.0), z - 2.4, z - 1.39)
        for front, reg, pts, nm in ((True, PORCH, posts, "PORCH-FLOOR"), (False, BACKP + TABS[0], None, "BACK-FLOOR")):
            m = deck(reg, front)
            gr = ([rect(x - 0.22, 0, x + 0.22, Y0) for x in np.arange(60, PX - 1, 2.9)] + [rect(X1, y - 0.22, PX + 1, y + 0.22) for y in np.arange(Y0 + 1.6, PE - 1, 2.9)]) if front else [rect(x - 0.22, Y1, x + 0.22, BY) for x in np.arange(BX0 + 2.2, BX1 - 1, 2.9)]
            m = m - slab(cs_union(gr) ^ reg.offset(-0.5, MIT, 4.0), z - 0.4, z + 1)
            rim = reg.offset(-0.8, MIT, 4.0) - reg.offset(-2.6, MIT, 4.0)
            sk = slab(rim - Q.offset(2.9, MIT, 4.0), ZL, z - 2.3)
            b = reg.bounds()
            cut = []
            for x in np.arange(b[0] + 4.2, b[2] - 2, 4.8):     # a board, a slot; a bell sawn between every two
                cut.append(ext(X.oval(0.85, 2.0, (x, 6.6)) + circle((x, 4.0), 0.55, 12), -99, 99).transform(np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 100], [0, 1.0, 0, ZL - 1.4]])))
            for y in np.arange(b[1] + 4.2, b[3] - 2, 4.8):
                cut.append(ext(X.oval(0.85, 2.0, (y, 6.6)) + circle((y, 4.0), 0.55, 12), 60 if front else 24, 199).transform(np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, ZL - 1.4]])))
            sk = sk - union(cut)
            pts = posts if front else self.bposts()
            sk = sk + slab((cs_union([rect(x - 1.9, y - 1.9, x + 1.9, y + 1.9) for x, y in pts]) ^ reg.offset(-0.5, MIT, 4.0)) - Q.offset(1.6, MIT, 4.0), ZL, z - 2.3)
            m = self.sockets(m + sk, pts, z)
            self.rise(nm, _main(m), z - 1.4, "Brown", "Cream", flip=True, group="porches")
        for k in (1, 2, 3):
            zt = F[k] if k < 3 else ZR
            m = self.tier(k, PORCH, zt, posts, lines, Q, gap=(1,) if k == 1 else (), wood=k < 3)
            if k < 3:
                m = self.sockets(m, posts, zt)
                self.rise(f"PORCH-{k}", _main(m), zt - 1.4, "Brown", "Cream", flip=True, group="porches")
            else:                                                # brackets out to the eave over the posts
                br = poly([(1.4, ZR - 9.0), (2.6, ZR - 8.4), (3.0, ZR - 6.0), (4.8, ZR - 4.0), (7.6, ZR - 2.4), (7.6, ZR), (1.4, ZR)])
                for x, y in posts[1:-1]:
                    for f, ok in (((0, -1), y < 33), ((1, 0), x > 179)):
                        if ok:
                            for e in (-1.7, 1.7):
                                B = np.array([[f[0], 0, -f[1] if f[0] == 0 else 0, x + (e - 0.8) * (1 if f[0] == 0 else 0)], [f[1], 0, 1 if f[0] else 0, y + (e - 0.8) * (1 if f[0] else 0)], [0, 1.0, 0, 0]])
                                if np.linalg.det(B[:, :3]) < 0:
                                    B[:, 2] *= -1
                                    B[:, 3] -= B[:, 2] * 1.6
                                m = m + ext(br, 0, 1.6).transform(B)
                self.add("PORCH-3", "Cream", _main(m), P=print_flip(), group="porches")
        self.say("porches")

    def bposts(self):
        return [(x, BY - 2.0) for x in np.linspace(BX0 + 2, BX1 - 2, 6)] + [(BX0 + 2.0, Y1 + 2.9), (BX1 - 2.0, Y1 + 2.9)]

    def backporches(self):
        posts = self.bposts()
        fx = [p[0] for p in posts[:6]]
        y = BY - 2.0
        lines = [((fx[i + 1], y), (fx[i], y)) for i in range(5)] + [((fx[0], y), (fx[0], Y1 + 2.9)), ((fx[5], Y1 + 2.9), (fx[5], y))]
        gaps = {1: (0, 3), 2: (0,), 3: (2,)}                      # where the stair comes and goes, and the steps to the yard
        for k in (1, 2, 3):
            zt = F[k] if k < 3 else ZR - 2.6
            tab = TABS[k] if k < 3 else None
            m = self.tier(k, BACKP, zt, posts, lines, Q, tab=tab, gap=gaps[k], wood=k < 3, front=False)
            if k < 3:
                m = self.sockets(m, posts, zt)
                self.rise(f"BACK-{k}", _main(m), zt - 1.4, "Brown", "Cream", flip=True, group="porches")
            else:
                self.add("BACK-3", "Cream", _main(m), P=print_flip(), group="porches")
        # its tin roof, tucked under the eave
        z = ZR - 2.6
        a, b, c = Y1 + 0.2, BY + 3.4, 2.5
        prof = [(a, 0), (b, 0), (b, 0.8), (a + 8.4, c), (a, c)]
        A = np.array([[0, 0, 1.0, BX0 - 3.0], [1.0, 0, 0, 0], [0, 1.0, 0, z]])
        m = ext(poly(prof), 0, BX1 - BX0 + 6.0)
        # (seams stand on the slope that shows, beyond the eave)
        rb = poly([(Y1 + 8.8, 0), (b, 0), (b, 1.5), (Y1 + 9.6, 2.45), (Y1 + 8.8, 2.45)])
        m = m + union([ext(rb, x - 0.35, x + 0.35) for x in np.arange(0.35, BX1 - BX0 + 6.0, 5.55)])
        self.add("BACK-ROOF", "Slate", m.transform(A) - slab(Q.offset(0.1, MIT, 4.0), 0, 400), group="porches")
        # the stair: flat flights, the railing's face down on the bed
        for k in (1, 2):
            self.flight(k)
        # steps to the yard under the upper landing
        x0, x1 = BX0 + 3.2, BX0 + 17.4
        st = union([box((x0, BY + 0.65, ZL), (x1, BY + 0.65 + 3.2 * (j + 1), ZF - 2.65 * (j + 1) + 0.0)) for j in range(3)])
        self.add("BACK-STEPS", "Granite", st, group="porches")
        self.say("back")

    def flight(self, k):
        """From floor ``k`` up to the next: an outer string with its sawn railing, treads and risers, an inner string; the first
        carries the lower landing's railing, the second a guard under itself and the upper landing's."""
        xa, xb = (106.0, 64.0) if k == 1 else (42.5, 84.5)
        z0, rise = F[k - 1], PITCH
        run, n = abs(xb - xa), 13
        up = lambda u: rise * u / run
        w = 9.0
        lo, hi = (18.0, 0.0) if k == 1 else (2.5, 18.0)          # what it reaches past its foot and its head
        lift = lambda q, u, v: q.translate((u, v))
        string = poly([(0, 0.8), (0, -2.4), (2.4, -2.4), (run, rise - 5.4), (run, rise + 0.6), (run - 1.6, rise + 0.6)])
        bal = lambda b, h: rect(-0.65, b, 0.65, h) + poly([(-1.5, h - 4.8), (0, h - 2.8), (1.5, h - 4.8), (0, h - 6.8)])
        out = [string, poly([(0, 9.2), (0, 10.5), (run, rise + 10.5), (run, rise + 9.2)])] + [lift(bal(-1.0, 9.8), u, up(u)) for u in np.arange(3.4, run - 1.5, 3.9)]
        for a, b, v in ((-lo, 0.0, 0.0), (run, run + hi, rise)):
            if b - a > 5:
                out += [rect(a, v + 9.4, b, v + 10.6), rect(a, v + 0.05, b, v + 1.3)] + [lift(bal(0.2, 9.8), u, v) for u in np.linspace(a + 2.8, b - 2.8, 4)]
        nu = 64.0 - xa if k == 2 else None                       # the landing's newel, from under its floor to the string over it
        if k == 2:                                               # the corner under the string boarded in, a leaf sawn in the boards
            out += [poly([(-lo, 0.05), (nu, 0.05), (nu, up(nu)), (2.0, 0.6), (-lo, 0.6)]), rect(nu - 1.3, -3.4, nu + 1.3, up(nu)), circle((nu, -4.2), 1.5, 20)]
        ends = [(0.0, -1.0)] + ([(-lo + 1.2, 0.05)] if k == 1 else [(run, rise - 1.0), (run + hi - 1.2, rise + 0.05)])
        out += [rect(u - 1.2, b, u + 1.2, b + 11.8 if b > 0 or k == 2 else b + 12.8) + circle((u, b + (12.4 if b > 0 or k == 2 else 13.4)), 1.45, 20) for u, b in ends]
        if k == 1:                                               # its rail and string butt against that newel
            out = [q ^ rect(-99, -9, run - 1.65, 99) for q in out]
        m = ext(X.open_(cs_union(out), 0.3), 0, 1.6)
        if k == 2:
            m = m - ext(X.shamrock((15.4, 5.6), 2.7, 0.0), -1, 9) - ext(cs_union([rect(u - 0.25, 1.4, u + 0.25, up(u) - 3.6) for u in np.arange(5.6, nu - 1.6, 2.6)]) - circle((15.4, 5.6), 3.9, 24), -1, 0.5)
        tr = []
        for i in range(n):
            u0, u1, v = run * i / n, run * (i + 1) / n, rise * (i + 1) / n
            tr.append(rect(u0 - 0.2, v - rise / n - 0.7, u0 + 0.7, v - 0.2))
            if i < n - 1:
                tr.append(rect(u0 - 0.4, v - 1.0, u1 + 0.6, v))
        m = m + ext(cs_union(tr) ^ rect(0, -2.4, run, 99), 1.35, w) + ext(string, w - 1.2, w)
        for u, v, on in ((-lo, 0.0, True), (run + hi - 1.2, rise, k == 2)):      # the landing's end: a sawn board out from the outer railing
            if on:
                m = m + ext(rect(u, v + 0.05, u + 1.2, v + 10.6), 1.35, w) - union([box((u - 1, v + 2.6, q - 0.6), (u + 3, v + 8.0, q + 0.6)) for q in (3.4, 5.6)])
        yb = BY + 9.6 + 0.55 + 1.6                               # the outer face, down on the bed, looks at the yard
        s = 1.0 if xb > xa else -1.0
        A = np.array([[-1.0, 0, 0, xa], [0, 0, -1.0, yb], [0, 1.0, 0, z0]])      # (u, v, w) -> the world, a right hand
        A[:, 2] = np.cross(A[:, 0], A[:, 1])
        if A[1, 2] > 0:
            A[:, 0] *= -1
            A[:, 2] *= -1
        if (A[0, 0] > 0) != (s > 0):
            m = m.mirror((1, 0, 0))
        m = m.transform(A)
        for q, zz in zip(TABS, F):
            m = m - slab(q.offset(0.52, MIT, 4.0), zz - 3, zz + 0.02)
        m = m - slab(rect(0, 0, W, BY + 0.6), 0, 300)
        self.add(f"STAIR-{k}", "Cream", _main(m), A=A, group="porches")

    # -------------------------------------------------------------- lived in
    def things(self):
        i = 0
        for k, (x, y, r) in ((1, (170.0, 78.0, 90)), (2, (127.5, 41.0, 8)), (3, (170.0, 62.0, 78)), (1, (150.5, 41.0, -12))):
            i += 1
            m = X.rocker()
            A = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
            t = m.rotate([0, 0, r]).translate([x, y, F[k - 1]])
            c, s = math.cos(math.radians(r)), math.sin(math.radians(r))
            B = np.array([[0, 0, c, x], [0, 0, s, y], [0, 0, 0, F[k - 1]]], float)
            B[:, 0] = (-s, c, 0)
            B[:, 1] = (0, 0, 1)
            self.add(f"ROCKER-{i}", ("Brick", "Mustard", "Olive")[k - 1], t, A=B, group="street", key=f"ROCKER-{k}")
        for i, (k, x) in enumerate(((1, 148.75), (2, 84.3), (2, 170.0), (3, 127.25))):
            m = X.flowerbox(14.4, i).translate([x, 32.0 - 0.71, F[k - 1] + 2.6])
            self.rise(f"FLOWERS-{i + 1}", _main(m), F[k - 1] + 6.4, "Green", "Brick", group="street")
        m = X.rug().translate([148.0, 32.0, F[2] + 10.4])
        self.add("RUG", "Brick", m, A=np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]), group="street")
        for i, (x, y, z) in enumerate(((88.0, 40.5, F[0]), (52.0, 180.0, F[2]))):
            self.add(f"CAT-{i + 1}", ("Slate", "Brick")[i], X.cat().translate([x, y, z]), group="street", foot=False)
        fx = np.linspace(BX0 + 2, BX1 - 2, 6)
        for n, k, j, kd in ((1, 2, 3, 1), (2, 2, 4, 2), (3, 3, 1, 3), (4, 3, 3, 1), (5, 1, 4, 2), (6, 3, 0, 2)):
            x = (fx[j] + fx[j + 1]) / 2
            base, hi = X.wash(kd, fx[1] - fx[0] - 0.3)
            A = np.array([[-1.0, 0, 0, x], [0, 0, 1.0, BY - 0.68], [0, 1.0, 0, F[k - 1] + 25.6]])
            m = ext(X.open_(base, 0.3), 0, 1.2) + ext(hi ^ base, 1.19, 2.0)
            self.flat(f"WASHING-{n}", A, m, 1.2, "Cream", ("Brick", "Mustard", "Mustard", "Brick", "Mustard", "Brick")[n - 1], group="street")
        self.add("ICE-BOX", "Brown", X.icebox().rotate([0, 0, 180]).translate([72.0, Y1 + 0.75, F[0]]), group="street")

    # -------------------------------------------------------------- the lot
    def lot(self):
        z = ZL
        g = rect(0, 0, W, D)
        hole = P.offset(-7.0, MIT, 4.0) + PORCH.offset(-5.0, MIT, 4.0) + BACKP.offset(-5.0, MIT, 4.0)
        walk = rect(97.0, 14.0, 114.5, 30.0) + rect(196.5, 14.0, 206.0, 211.0) + rect(40.0, 204.6, 206.0, 211.0)
        house = P.offset(1.1, MIT, 4.0)
        lawn = (rect(2.0, 15.0, W - 2.0, D - 2.0) - walk.offset(0.9, MIT, 4.0) - house.offset(1.5, MIT, 4.0) - (PORCH + BACKP + TABS[0]).offset(1.2, MIT, 4.0)
                - rect(BX0 + 2, BY, BX0 + 18.6, 215))
        self.beds = []
        lawn = lawn.offset(-1.0, MIT, 4.0).offset(1.0, RND, 2.0, 16)
        m = slab(g - hole, 0, z)
        rng = np.random.default_rng(4)
        tuft = cs_union([X.oval(0.9 + 0.9 * rng.random(), 0.6 + 0.4 * rng.random(), (x, y), 10, 180 * rng.random()) for x, y in zip(rng.uniform(3, W - 3, 420), rng.uniform(16, D - 3, 420))])
        lw = slab(lawn, z - 0.01, z + 0.8) + slab(tuft ^ lawn.offset(-1.2), z + 0.79, z + 1.2)
        m = m - slab(P.offset(1.15, MIT, 4.0) - P.offset(-T - 0.55, MIT, 4.0) + (_sq(2.8) ^ P), z - 0.6, z + 5)
        # the sidewalk's slabs, the kerb's stones
        j = [rect(-1, 4.0 - 0.25, W + 1, 4.0 + 0.25)] + [rect(x - 0.25, 4.0, x + 0.25, 13.8) for x in np.arange(11.0, W, 25.0)] + [rect(x - 0.25, -1, x + 0.25, 4.0) for x in np.arange(17.0, W, 24.0)] + [rect(-1, 13.6, W + 1, 14.1)]
        m = m - slab(cs_union(j) - walk, z - 0.4, z + 1) - slab(X.hopscotch().translate((139.0, 8.8)), z - 0.4, z + 1)
        m = m - slab(walk.offset(0.0), z - 0.4, z + 9)
        self.site = (m, lw)
        for i, w in enumerate((rect(97.0, 14.0, 114.5, 16.2), rect(196.5, 14.0, 206.0, 204.4), rect(40.0, 204.6, 206.0, 211.0))):
            q = w.offset(-0.15, MIT, 4.0)
            self.add(f"WALK-{i + 1}", "Brick", slab(q, z - 0.4, z + 0.9) - slab(X.paving(q), z + 0.4, z + 2), group="foundation")
        # the foundation: split granite in long courses
        fz = z - 0.6
        ring = P.offset(1.0, MIT, 4.0) - P.offset(-T - 0.4, MIT, 4.0)
        m = slab(ring, fz, ZF)
        full = P.offset(1.0, MIT, 4.0)
        for i, (a, b) in enumerate(((z, z + 3.6), (z + 3.6, z + 6.6), (z + 6.6, ZF - 1.4))):
            o = full.offset(0.5, MIT, 4.0)
            m = m + slab((o - slates(o, 10.6, 0.55, 0.7, 0.5 * (i % 2)) - ring.offset(-0.3, MIT, 4.0)) - P, a, b - 0.4)
        m = m + slab(_sq(2.6) ^ P.offset(-0.6, MIT, 4.0), fz, ZF) + slab(_sq(1.2), ZF - 0.05, ZF + 1.6)
        off = (PORCH + BACKP).offset(0.2, MIT, 4.0)
        m = m - slab(off - P.offset(1.0, MIT, 4.0), z, 40)
        gr = []
        for f, u in ((LEFT, Y1 - 78.5), (BAYF, 9.0), (BAYF, 29.0), (RIGHT, 159.0 - Y0), (HALLF, 10.0), (HALLF, 28.0)):      # cellar lights, barred
            A = _at(f.A, u, 0, 1.0)
            m = m - ext(rect(-4.4, z + 2.4, 4.4, z + 6.8), -1.2, 9).transform(A) + ext(rect(-5.2, z + 6.6, 5.2, z + 8.0), -0.5, 1.0).transform(A) + ext(cs_union([rect(x - 0.4, z + 2.3, x + 0.4, z + 6.9) for x in (-2.9, -0.95, 0.95, 2.9)]), -1.3, 0.2).transform(A)
        self.add("FOUNDATION", "Granite", _main(m), group="foundation")
        # the front steps: granite, between low cheeks
        x0, x1 = 97.6, 113.9
        zz = [z - 0.4 + 0.0, 5.1, 7.7, 10.3]
        st = union([box((x0 + 1.9, 29.35 - 3.3 * (4 - j), z - 0.4), (x1 - 1.9, 29.35, zz[j] if j else 5.1)) for j in range(1, 4)])
        ch = [M.hull_points([(x, y, h) for x in (a, a + 2.4) for y, h in ((29.35, z - 0.4), (29.35, 11.0), (27.0, 11.0), (18.2, 6.6), (17.0, 6.6), (17.0, z - 0.4))]) for a in (x0, x1 - 2.4)]
        cp = [M.hull_points([(x, y, h) for x in (a - 0.5, a + 2.9) for y, h in ((29.35, 10.9), (29.35, 12.0), (26.8, 12.0), (18.4, 7.8), (16.4, 7.8), (16.4, 6.7), (18.2, 6.5), (27.0, 10.9))]) for a in (x0, x1 - 2.4)]
        self.add("FRONT-STEPS", "Granite", union([st] + ch + cp), group="foundation")
        self.yard()
        m, lw = self.site
        for q, zq in self.beds:
            lw = lw - slab(q, z - 0.01, z + 9)
        m = _main(m + lw)
        self.rise("LOT", m, z, "Granite", "Green", group="foundation")
        self.say("lot")

    def yard(self):
        z = ZL
        bed = lambda c, d=0.15: self.beds.append((c.offset(d, MIT, 4.0), 0))
        # the cellar hatch on the left side, the coal chute on the right
        x1 = X0 - 1.55
        h = M.hull_points([(x, y, v) for y in (142.0, 158.0) for x, v in ((x1, z), (x1, z + 8.0), (x1 - 14.0, z + 2.6), (x1 - 14.0, z))])
        n = np.array([-5.4, 0, 14.0]) / math.hypot(5.4, 14.0)
        u = np.array([14.0, 0, 5.4]) / math.hypot(5.4, 14.0)
        A = np.array([[0, u[0], n[0], x1 - 14.0], [-1.0, 0, 0, 150.0], [0, u[2], n[2], z + 2.6]])
        lv = X.both(rect(0.25, 1.0, 6.4, 13.4)) - cs_union([rect(x - 0.25, 0, x + 0.25, 20) for x in (-4.4, -2.4, 2.4, 4.4)])
        st = X.both(rect(1.0, 3.0, 6.0, 3.9) + rect(1.0, 10.6, 6.0, 11.5) + circle((1.3, 7.2), 0.8, 14))
        m = h + ext(lv, -0.1, 0.8).transform(A) + ext(st, 0.7, 1.4).transform(A)
        self.add("CELLAR-HATCH", "Brick", m, group="garden")
        bed(rect(x1 - 14, 142, x1 + 1, 158))
        # ash cans and a coal bin on the right
        m = slab(rect(174.6, 150.4, 182.4, 165.0), z, z + 1.4) - slab(rect(178.35, 0, 178.65, 200), z + 1.0, z + 9)
        self.add("ASH-CANS", "Slate", m + union([X.ashcan().translate([178.5, y, z + 1.3]) for y in (154.2, 161.2)]), group="garden")
        bed(rect(174.6, 150.4, 182.4, 165.0))
        cb = box((174.0, 166.4, z), (188.0, 176.4, z + 5.0)) + union([box((173.6, 166.0, z + v), (188.4, 176.8, z + v + 0.8)) for v in (0.0, 4.2)])
        cb = cb - box((175.0, 167.4, z + 1.2), (187.0, 175.4, z + 9))
        rng = np.random.default_rng(8)
        coal = union([M.sphere(1.5 + 0.8 * rng.random(), 6).translate([rng.uniform(176.4, 185.6), rng.uniform(168.8, 174.0), z + 1.6 + 2.6 * rng.random()]) for _ in range(34)]) ^ box((175, 167.4, z), (187, 175.4, z + 9))
        self.add("COAL-BIN", "Slate", _main(cb + coal), group="garden")
        bed(rect(173.6, 166.0, 188.4, 176.8))
        # the grape arbor over the walk
        ax, ay, L, H = (194.0, 208.5), 112.0, 52.0, 27.0
        px, py = (ax[0] + 0.0, ax[1] - 0.0), np.linspace(ay, ay + L, 4)
        t = z + H
        ys = np.linspace(ay - 1.4, ay + L + 1.4, 12)
        m = slab(cs_union([rect(x - 1.3, ay - 3, x + 1.3, ay + L + 3) for x in px] + [rect(ax[0] - 3.6, y - 0.8, ax[1] + 3.6, y + 0.8) for y in ys]), t - 2.4, t)
        q_ = np.linspace(0, 2 * math.pi, 12, endpoint=False)
        ring = lambda r_, z_: np.c_[r_ * np.cos(q_), r_ * np.sin(q_), np.full(12, z_)]
        bunch = M.hull_points(np.vstack([ring(1.5, 0.0), ring(1.7, -1.6), ring(0.6, -5.0)]))
        bunch = bunch + union([M.sphere(0.62, 8).translate([rr * math.cos(a_), rr * math.sin(a_), z_]) for z_, rr in ((-0.9, 1.5), (-1.9, 1.5), (-2.9, 1.2), (-3.9, 0.85)) for a_ in np.arange(5) * 1.2566 + z_])
        ps = [bunch.translate([x, y, t - 2.3]) for i, y in enumerate(ys[1:-1]) for x in ((ax[0] - 2.0, (ax[0] + ax[1]) / 2 - 2.6) if i % 2 else (ax[1] + 2.0, (ax[0] + ax[1]) / 2 + 2.6))]
        for x in px:
            for i, y in enumerate(py):
                ps.append(box((x - 1.4, y - 1.4, z), (x + 1.4, y + 1.4, t)))
                for e in ((1,) if i == 0 else (-1,) if i == len(py) - 1 else (-1, 1)):
                    b = poly([(1.2 * e, t - 7.6), (6.6 * e, t - 2.3), (4.4 * e, t - 2.3), (1.2 * e, t - 5.4)])
                    ps.append(ext(b, -0.8, 0.8).transform(np.array([[0, 0, 1.0, x], [1.0, 0, 0, y], [0, 1.0, 0, 0]])))
                ps.append(box((x - 1.9, y - 1.9, z), (x + 1.9, y + 1.9, z + 1.4)))
                w_ = [(x + 1.55 * math.cos(a_), y + 1.55 * math.sin(a_), z + 1.4 + 2.2 * a_) for a_ in np.linspace(0, 3.4 * math.pi, 26)]      # its stem, wound up the post
                ps.append(union([M.batch_hull([M.sphere(0.6, 8).translate(p_) for p_ in w_[n_:n_ + 2]]) for n_ in range(25)]) ^ box((x - 5, y - 5, z), (x + 5, y + 5, t - 1)))
        self.add("ARBOR", "Brown", _main(union([m] + ps)), P=print_flip(), group="garden")
        self.add("GRAPEVINE", "Green", _main(X.vine(ax[0] - 3.2, ay - 2.4, ax[1] + 3.2, ay + L + 2.4)).translate([0, 0, t]), group="garden")
        for x in px:
            for y in py:
                bed(rect(x - 1.9, y - 1.9, x + 1.9, y + 1.9))
        # behind: the workshop, the vegetable patch, the hen-house
        self.shop(6.0, 217.0)
        bx0, bx1, by0, by1 = 52.0, 128.0, 217.4, 233.4
        soil = rect(bx0, by0, bx1, by1)
        rows = cs_union([rect(bx0 + 1, y - 1.1, bx1 - 1, y + 1.1) for y in (220.6, 225.4, 230.2)])
        m = slab(soil, z, z + 1.8) + slab(rows, z + 1.79, z + 2.6) + slab(soil - soil.offset(-0.9, MIT, 4.0), z + 1.79, z + 2.6)
        gv = []
        for i, x in enumerate(np.arange(bx0 + 4, bx0 + 36, 5.0)):
            gv += [X.cabbage(1.9).translate([x, 220.6, z + 2.2]), X.cabbage(1.5).translate([x + 1.6, 230.2, z + 2.2])]
            gv.append(X.bush([(x + 0.6, 225.4, 5.2)], i, 1.7).translate([0, 0, z + 2.2]))
        for i, x in enumerate((bx0 + 45.0, bx0 + 57.0, bx0 + 69.0)):
            gv.append(X.tepee(17.0, 4.8, i).translate([x, 225.4, z + 2.2]))
        m = m + union(gv)
        self.rise("GARDEN", _main(m), z + 2.6, "Brown", "Green", group="garden")
        bed(soil)
        self.hens(150.0, 212.0)
        self.add("BIRDBATH", "Granite", X.birdbath().translate([196.0, 224.0, z]), group="garden")
        bed(circle((196.0, 224.0), 4.0, 40))
        # firewood under the back stair, wash day on a bench beside it
        b, c = X.woodpile()
        A = np.array([[-1.0, 0, 0, 84.0], [0, 0, 1.0, 196.2], [0, 1.0, 0, z]])
        self.add("WOODPILE", "Brown", (ext(b, 0, 6.4) - ext(c, 6.0, 9)).transform(A), A=A, group="garden")
        bed(rect(68.0, 196.2, 84.0, 202.6))
        b, t = X.washtub()
        self.add("WASH-BENCH", "Brown", _main(b).translate([139.4, 199.4, z]), group="garden")
        self.add("WASH-TUB", "Granite", _main(t).translate([129.2, 199.4, z]), group="garden")
        bed(rect(134.0, 196.2, 144.8, 202.6))
        bed(circle((129.2, 199.4), 3.8, 32))
        # snowball bushes round the foot of the bow and along the walk side
        for i, (pts, sd) in enumerate((([(17.0, 24.6, 10.0), (23.4, 19.6, 8.4)], 2), ([(65.0, 18.6, 7.4), (71.4, 22.4, 9.4)], 3), ([(10.4, 82.0, 11.0), (12.0, 88.6, 8.6), (6.6, 86.6, 7.8)], 6), ([(124.0, 24.4, 8.0), (131.0, 24.8, 10.0), (138.0, 24.2, 7.6)], 4), ([(188.4, 30.0, 10.0), (188.8, 37.4, 8.0)], 5))):
            m = X.bush(pts, sd, 3.0).translate([0, 0, z + 0.8]) + slab(X.CS.batch_hull([circle((x, y), 3.0, 20) for x, y, _ in pts]), z, z + 1.8)
            self.add(f"BUSH-{i + 1}", "Green", _main(m), group="garden")
            bed(X.CS.batch_hull([circle((x, y), 3.0, 20) for x, y, _ in pts]), 0.3)

    def shop(self, x, y):
        """A workshop with a lean-to roof and a stovepipe: board and batten."""
        z = ZL
        w, d, h0, h1 = 34.0, 15.4, 17.0, 22.0                      # low behind, high in front (it looks at the house)
        r = rect(0, 0, w, d)
        prof = [(0, 0), (d, 0), (d, h0), (0, h1)]
        A = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        m = ext(poly(prof), 0, w).transform(A) - ext(poly([(2.2, -1), (d - 2.2, -1), (d - 2.2, h0 - 3.2), (2.2, h1 - 3.2 - 0.6)]), 2.2, w - 2.2).transform(A)
        bat = cs_union([rect(a - 0.45, -0.5, a + 0.45, d + 0.5) for a in np.arange(1.0, w, 3.2)] + [rect(-0.5, a - 0.45, w + 0.5, a + 0.45) for a in np.arange(1.0, d, 3.35)])
        m = m + (slab(bat - r.offset(-0.2, MIT, 4.0), 0, 40) ^ M.hull_points([(a, b, c) for a in (-1, w + 1) for b, c in ((-1, -1), (d + 1, -1), (d + 1, h0 - (h1 - h0) / d - 0.02), (-1, h1 + (h1 - h0) / d - 0.02))]))
        F_ = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])
        front = rect(4.0, 0, 30.6, 19.6)
        m = m - ext(front.offset(0.15, MIT, 4.0), 0.0, 3).transform(F_)
        m = m.translate([x, y, z])
        self.add("WORKSHOP", "Olive", _main(m), group="garden")
        self.beds.append(((r.offset(0.75, MIT, 4.0) + rect(0, -2.4, w, 0)).translate((x, y)), 0))
        # its front in one flat piece: double doors with strap hinges, a window, a shelf of tools between
        op = rect(18.6, 7.6, 28.2, 16.2)
        gr = cs_union([rect(a - 0.25, 1, a + 0.25, 16.6) for a in (5.9, 7.7, 11.5, 13.3)])
        base = front
        hi = (rect(4.0, 0, 5.0, 17.6) + rect(14.6, 0, 15.6, 17.6) + rect(4.0, 17.0, 30.6, 18.4) + rect(9.5, 0, 10.1, 17) + rect(5.0, 3.0, 9.0, 3.9) + rect(10.6, 3.0, 14.6, 3.9) + rect(5.0, 13.0, 9.0, 13.9) + rect(10.6, 13.0, 14.6, 13.9)
              + (op.offset(1.2, MIT, 4.0) - op) + rect(17.0, 5.4, 29.8, 6.6) + rect(23.0, 7.6, 23.8, 16.2) + rect(18.6, 11.5, 28.2, 12.3) + line_saw((23.4, 3.0)))
        m = ext(base, 0, 1.2) - ext(op.offset(-0.0), 0.8, 9) - ext(gr, 0.7, 9) + ext(hi, 0.79, 2.0)
        self.flat("WORKSHOP-FRONT", np.c_[F_[:, :3], np.array([x, y, z])], m, 1.2, "Olive", "Cream", group="garden")
        s = (h1 - h0) / d
        top = lambda e, a, b: M.hull_points([(q, yy, zz + v) for q in (-a, w + a) for yy, zz in ((-b, h1 + s * b), (d + b, h0 - s * b)) for v in (0.0, e)])
        rf = top(1.3, 1.6, 2.0) + union([M.hull_points([(q + e, yy, zz + v) for e in (-0.4, 0.4) for yy, zz in ((-2.0, h1 + s * 2), (d + 2.0, h0 - s * 2)) for v in (0.6, 2.1)]) for q in np.arange(-1.2, w + 1.5, 3.62)])
        pipe = M.cylinder(9.0, 1.5, 1.5, 20) + revolve([(0, 7.4), (1.5, 7.4), (2.7, 8.6), (2.7, 9.4), (0, 10.8)], 20)
        rf = rf + (pipe.translate([27.6, 10.0, h0 + 1.0]) - M.hull_points([(q, yy, zz + v) for q in (-9, w + 9) for yy, zz in ((-9, h1 + s * 9), (d + 9, h0 - s * 9)) for v in (-30.0, 0.4)]))
        n = np.array([0, s, 1.0]) / math.hypot(s, 1.0)
        B = np.array([[1.0, 0, 0, 0], [0, n[2], n[1], 0], [0, -n[1], n[2], 0]])
        self.add("WORKSHOP-ROOF", "Slate", _main(rf).translate([x, y, z + 0.0]), A=B, group="garden")

    def hens(self, x, y):
        """A hen-house on a low base, its ladder down, hens about."""
        z = ZL
        w, d = 22.0, 13.0
        b = slab(rect(0, -9.0, w, 1.0).offset(-1.0).offset(1.0, RND, 2.0, 16), 0, 1.4) + box((0, 0, 0), (w, d, 2.0)) + box((1.0, 0.6, 1.9), (w - 1, d - 0.6, 11.0))
        A = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0.6], [0, 1.0, 0, 0]])
        holes = rect(3.4, 3.4, 6.2, 6.4) + circle((4.8, 6.4), 1.4, 20) + rect(9.4, 5.4, 17.8, 9.2)
        b = b - ext(holes, -1.6, 9).transform(A) + ext(cs_union([rect(q, 5.2, q + 0.8, 9.4) for q in (11.0, 13.2, 15.4)]), -1.7, 0.3).transform(A) + ext(rect(8.6, 4.4, 18.6, 5.4) + rect(8.6, 9.2, 18.6, 10.0) + (holes.offset(0.8, MIT, 4.0) - holes - rect(8, 0, 20, 20)), -0.1, 0.8).transform(A)
        b = b - slab(cs_union([rect(q - 0.25, -9, q + 0.25, 0.95) + rect(q - 0.25, d - 0.95, q + 0.25, 99) for q in np.arange(2.4, w - 1, 1.9)]), 11.2, 99)
        lad = M.hull_points([(q, yy, zz) for q in (3.4, 6.2) for yy, zz in ((0.7, 0.0), (0.7, 3.4), (-6.6, 0.0))])
        lad = lad + union([box((3.4, yy, 0), (6.2, yy + 0.8, 3.4 * (yy + 0.4 + 6.6) / 7.3 + 0.5)) for yy in (-5.2, -3.4, -1.6)])
        put = lambda m: m.translate([-w / 2, -d / 2, 0]).rotate([0, 0, 180]).translate([x + w / 2, y + d / 2, z])      # it looks at the lane behind
        hens = []
        for a, b_, t_ in ((10.6, -5.6, 205), (17.4, -3.4, 60), (17.0, -7.0, 170)):
            h_ = X.bird(1.15, 0) + M.hull_points([(1.0, -0.35, 2.6), (1.0, 0.35, 2.6), (2.3, -0.35, 2.8), (2.3, 0.35, 2.8), (1.3, -0.35, 4.0), (1.3, 0.35, 4.0)])
            hens.append(h_.rotate([0, 0, t_]).translate([a, b_, 1.3]))
        self.add("HEN-HOUSE", "Mustard", put(_main(union([b, lad] + hens))), group="garden")
        self.beds.append((rect(0, 0, w, d + 9.0).offset(0.2, MIT, 4.0).translate((x, y)), 0))
        e = 1.6
        wedge = lambda a, b_, up: M.hull_points([(q, yy, zz) for q in (a, b_) for yy, zz in ((-e, 11.0), (-e, 11.8 + up), (d / 2, 16.6 + up), (d + e, 11.0), (d + e, 11.8 + up))])
        r = wedge(-0.6, w + 0.6, 0.0) + union([wedge(q - 0.4, q + 0.4, 0.7) for q in np.linspace(-0.2, w + 0.2, 8)])
        self.add("HEN-ROOF", "Slate", put(r), group="garden")


def line_saw(c):
    """A hand saw hung on the wall."""
    x, y = c
    return poly([(x - 4.6, y - 0.4), (x + 2.0, y - 1.0), (x + 2.0, y + 0.9), (x - 4.6, y + 0.5)]) + (circle((x + 3.0, y), 1.5, 18) - circle((x + 3.1, y), 0.6, 12))


def build():
    m = House()
    m.walls()
    m.cornices()
    m.porches()
    m.backporches()
    m.roof()
    m.things()
    m.lot()
    m.kit.drop_specks()
    return m.kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUTD = os.path.join(HERE, "..", "..", "out", "halloran")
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
    kit.render_npz(os.path.join(OUTD, "halloran.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUTD, "kit"), layer=0.2)
        slice_check(os.path.join(OUTD, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
