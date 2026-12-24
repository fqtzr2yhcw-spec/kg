"""The Windward: an original HO-scale (1:87.1) Streamline Moderne house of 1936, after the Earl Butler House in
Des Moines, Iowa, of 1935-37; building 126.

A house like an ocean liner. The garden terrace is a ship's black hull with a red waterline and a pointed bow, its
deck laid in planks. Three ivory decks stand on it, each set back from the one below, each with its own curved wall
of metal windows and its own band: breaking waves, gulls, signal flags. A round stair tower carries the ship's
bridge and a mast dressed with flags, and the chimney is a raked funnel.

The front door is a pair of varnished leaves with portholes, under a round panel where dolphins leap across the
rising sun. In front lies a half-round pool with a compass in its floor; behind are the boat house, the galley porch
and a gangway up to the main deck.

usage: python3 -m hoarch.buildings.windward [check] [export]
"""
# The bow points to -x; the front (door, pool) faces -y; the boat house is at +x with its doors behind.
import json
import math
import os
import sys
import time

import numpy as np
from manifold3d import JoinType, Manifold as M

from hoarch import liner as W, openings as O
from hoarch.core import Facade, box, circle, cs_union, frame, inv34, poly, rect, slab, union
from hoarch.foundry import many
from hoarch.kit import Kit, print_flip
from hoarch.liner import Run, corners, half_round, layers, off, soft
from hoarch.ornament import ext
from hoarch.shell import Block, Opening
from hoarch.storybook import peel_foot
from hoarch.streamline import ledge

NAME = "The Windward"
COLORS = {"Ivory": "#FFFFFF", "Black": "#000000", "Red": "#BB3D43", "Wood": "#AE835B", "Silver": "#C8C8C8", "Blue": "#0078BF", "Sand": "#E8DBB7", "Gray": "#D1D3D5", "Sky": "#76D9F4", "Green": "#3F8E43",
          "Windows_Silver": "#C8C8C8", "Windows_Wood": "#AE835B"}
RENDER_MAT = {"Ivory": "ivory", "Black": "hull", "Red": "red", "Wood": "wood", "Silver": "silver", "Blue": "blue", "Sand": "sand", "Gray": "paving", "Sky": "block", "Green": "green",
              "Windows_Silver": "silver", "Windows_Wood": "wood", "Glass": "glass"}
PALETTE = {"ivory": ["#F6F3EA", 0.7, 0.0], "hull": ["#15171A", 0.5, 0.0], "red": ["#BB3D43", 0.6, 0.0], "wood": ["#AE835B", 0.7, 0.0], "silver": ["#C8C8C8", 0.32, 0.55], "blue": ["#0078BF", 0.55, 0.0],
           "sand": ["#E8DBB7", 0.9, 0.0], "paving": ["#C9CBCD", 0.9, 0.0], "block": ["#8FDDF2", 0.18, 0.0], "green": ["#3F8E43", 0.8, 0.0], "glass": ["#0C1218", 0.12, 0.0]}
VIEWS = {"hero": [-36, 20, 70, 0.575, [0, 0, -23]], "steps": [-36, 28, 70, 0.84, [0, 0, -30]], "front": [0, 8, 85, 0.58, [0, 0, -12]], "rear": [146, 22, 70, 0.575, [0, 0, -23]],
         "door": [-24, 17, 85, None, [118, 62, 32], 330], "pool": [-38, 36, 85, None, [84, 80, 16], 300], "bridge": [-30, 14, 85, None, [152, 82, 146], 330], "stern": [164, 20, 85, None, [150, 158, 56], 380],
         "top": [-30, 50, 80, 0.62, [0, 0, -10]]}

# ================================================================== the plan and the heights
T = 2.4
YC = 118.0
C1, R1, X1 = (72.0, YC), 42.0, 168.0                 # the main deck's house: its half circle, its end
C2, R2, X2 = (99.0, YC), 34.0, 161.0
C3, R3, X3 = (118.0, YC), 25.0, 150.0
ST, RS = (168.0, 79.0), 20.0                         # the stair tower
L1 = corners(circle(C1, R1, 200) + rect(C1[0], YC - R1, X1, YC + R1), 6.0)
L2 = corners(circle(C2, R2, 176) + rect(C2[0], YC - R2, X2, YC + R2), 6.0)
L3 = corners(circle(C3, R3, 144) + rect(C3[0], YC - R3, X3, YC + R3), 5.0)
GAR = corners(rect(158, 94, 236, 164), 9.0)
STAIR = circle(ST, RS, 144)
TWR = circle(ST, RS + 0.2, 144)                     # what the other pieces keep clear of
ZP, ZS, ZF = 2.4, 3.0, 4.6                           # paving, gravel, the foot of the walls on the red waterline
FOOT = 6.4                                           # the black foot of the walls
ZD0 = 13.6                                           # the terrace deck
ZT1, ZG1, ZD1 = 48.0, 52.4, 55.4                     # first floor wall top, over its frieze, main deck
ZT2, ZG2, ZD2 = 90.0, 94.4, 97.4
ZT3, ZG3, ZR3 = 128.0, 132.0, 135.4
ZTG, ZGG, ZDG = 40.0, 43.6, 46.6                     # the boat house
ZTS, ZB0, ZB1, ZB2, ZB3 = 132.0, 136.0, 139.4, 154.6, 156.2      # the stair tower: shaft, band, flare, bridge, its roof
S1, ZE = ZT1, ZT2                                    # (storeys, for the audit)
XP, WP = 131.5, 31.4                                 # the door panel
XB, BB = 62.0, 52.0                                  # the hull: where its sides run straight, half its beam
HX0, HXR = 6.0, 86.0                                 # its stem at the deck, the end of its rear side


def hull(s):
    """The terrace's outline at the waterline (0) to the deck (1): the bow rakes and flares."""
    x0, b = HX0 + 5.0 * (1 - s), BB - 1.5 * (1 - s)
    t = np.linspace(0, 1, 60)
    x = x0 + (XB - x0) * t
    h = b * (1 - (1 - t) ** 1.7)
    side = [(a, YC - c) for a, c in zip(x, h)]
    up = [(a, YC + c) for a, c in zip(x, h)]
    e = HXR - 1.0 * (1 - s)
    r = 7.0
    end = [(e - r + r * math.sin(a), YC + b - r + r * math.cos(a)) for a in np.linspace(0, math.pi / 2, 12)]
    return poly(side + [(160.0, YC - b), (160.0, YC), (e, YC)] + end[::-1] + up[::-1][:-1])


H0, H1 = hull(0.0), hull(1.0)

# ================================================================== openings
N, S, E, Wt = (0, 1), (0, -1), (1, 0), (-1, 0)


def _facets(c, r, n, x1, y=None):
    """A deck's outline with ``n`` flats round its half circle: [points], and the flats' width."""
    a = [math.pi / 2 + math.pi * k / n for k in range(n + 1)]
    P = [(c[0] + r * math.cos(t), c[1] + r * math.sin(t)) for t in a]
    return P + [(x1, c[1] - r), (x1, c[1] + r)], 2 * r * math.sin(math.pi / 2 / n)


NA, NB, NC = 9, 7, 6
PA, WA = _facets(C1, R1, NA, X1)
PB, WB = _facets(C2, R2, NB, X2)
PC, WC = _facets(C3, R3, NC, X3)
AZ = -108.0                                          # the way the stair's tall light looks
_h = math.asin(7.4 / RS)
PT = [(ST[0] + RS * math.cos(a), ST[1] + RS * math.sin(a)) for a in np.linspace(math.radians(AZ) + _h, math.radians(AZ) - _h + 2 * math.pi, 100)]
BA, BB_, BC = Block("main", PA, ZF, ZT1), Block("promenade", PB, ZD1 - 0.6, ZT2), Block("sun", PC, ZD2 - 0.6, ZT3)
BG = Block("boathouse", [(158, 94), (236, 94), (236, 164), (158, 164)], ZF, ZTG)
BT = Block("stair", PT, ZF, ZTS)
NBR, RAKE = 10, 10.0                                 # the bridge: ten sides, raked out 10 degrees
AB0 = 21.2
BR = Block("bridge", [tuple(p) for p in W.ngon_cs(NBR, AB0, -90.0).translate(ST).to_polygons()[0]], ZB1, ZB2)
BLOCKS = [BA, BB_, BC, BG, BT, BR]


class Raked(Opening):
    """An opening in a wall that leans out."""
    @property
    def facade(self):
        f = self.block.facades()[self.edge]
        t = math.radians(RAKE)
        n = np.array([f.n[0], f.n[1], 0.0])
        f.A = f.A.copy()
        f.A[:, 1] = math.cos(t) * np.array([0, 0, 1.0]) + math.sin(t) * n
        f.A[:, 2] = math.cos(t) * n - math.sin(t) * np.array([0, 0, 1.0])
        return f

    def local_frame(self):
        A = self.facade.A.copy()
        A[:, 3] = A @ np.array([self.u, self.v0, 0.0, 1.0])
        return A


def _edge(blk, n, pt):
    best = None
    for i, f in enumerate(blk.facades()):
        if f.n @ np.array(n, float) < 0.995:
            continue
        d = np.array(pt, float) - f.p0
        q = abs(float(d @ f.n)) + max(0.0, -float(d @ f.u), float(d @ f.u) - f.L)
        if best is None or q < best[0]:
            best = (q, i)
    return best[1]


SILL = {"A": 21.4, "B": 64.0, "C": 105.4}


def _ops():
    out = []

    def add(blk, i, u, z, sp, name, fam, wall, kind="window", cls=Opening, col="Windows_Silver"):
        o = cls(blk, i, u, round(z - blk.z0, 3), sp, name, kind)
        o.fam, o.wall, o.col = fam, wall, col
        out.append(o)

    def at(blk, n, pt, z, *a, **k):
        i = _edge(blk, n, pt)
        f = blk.facades()[i]
        add(blk, i, float((np.array(pt, float) - f.p0) @ f.u), z, *a, **k)
    # the three curved walls: the half circles, then on along the front
    sea = W.window_sea(WA)
    for k in range(NA):
        f = BA.facades()[k]
        add(BA, k, f.L / 2, SILL["A"], sea, f"WINDOW-sea-{k + 1}", "WINDOW-sea", "1")
    for k in range(3):
        at(BA, S, (C1[0] + WA * (k + 0.5), YC - R1), SILL["A"], sea, f"WINDOW-sea-{NA + k + 1}", "WINDOW-sea", "1")
    sun = [W.window_sun(WB, k=k) for k in (0, 1)]
    for k in range(NB):
        f = BB_.facades()[k]
        add(BB_, k, f.L / 2, SILL["B"], sun[k % 2], f"WINDOW-sun-{k + 1}", f"WINDOW-sun-{'AB'[k % 2]}", "2")
    for k in range(3):
        j = NB + k
        at(BB_, S, (C2[0] + WB * (k + 0.5), YC - R2), SILL["B"], sun[j % 2], f"WINDOW-sun-{j + 1}", f"WINDOW-sun-{'AB'[j % 2]}", "2")
    card = W.window_card(WC)
    for k in range(NC):
        f = BC.facades()[k]
        add(BC, k, f.L / 2, SILL["C"], card, f"WINDOW-card-{k + 1}", "WINDOW-card", "3")
    for k, (n, x) in enumerate(((S, 0.5), (S, 1.5), (N, 0.5), (N, 1.5))):
        at(BC, n, (C3[0] + WC * x, YC - R3 if n == S else YC + R3), SILL["C"], card, f"WINDOW-card-{NC + k + 1}", "WINDOW-card", "3")
    at(BC, E, (X3, YC), ZD2 + 0.2, W.door_plain(k=1), "DOOR-sun", "DOOR-sun", "3", "door")
    # behind and at the end
    gal, cab, port = W.window_galley(), W.window_cabin(), W.window_port()
    for k, x in enumerate((81.0, 99.0)):
        at(BA, N, (x, YC + R1), 22.0, gal, f"WINDOW-galley-{k + 1}", "WINDOW-galley", "1")
    at(BA, N, (150.6, YC + R1), ZD0 + 0.2, W.door_plain(k=0), "DOOR-galley", "DOOR-galley", "1", "door", col="Windows_Wood")
    for k, x in enumerate((108.0, 127.0, 146.0)):
        at(BB_, N, (x, YC + R2), 69.0, cab, f"WINDOW-cabin-{k + 1}", "WINDOW-cabin", "2")
    for k, y in enumerate((113.0, 135.0)):
        at(BB_, E, (X2, y), 69.0, cab, f"WINDOW-cabin-{k + 4}", "WINDOW-cabin", "2")
    for k, (n, p) in enumerate(((S, (196.0, 94)), (S, (210.0, 94)), (S, (224.0, 94)), (E, (236, 111.0)), (E, (236, 129.0)), (E, (236, 147.0)))):
        at(BG, n, p, 21.0, port, f"PORTHOLE-{k + 1}", "PORTHOLE", "1")
    for k, x in enumerate((183.0, 212.0)):
        at(BG, N, (x, 164), ZF + 0.2, W.door_garage(), f"DOOR-boat-{k + 1}", "DOOR-boat", "1", "door", col="Windows_Wood")
    # the bridge
    br = [W.window_bridge(), W.window_bridge(screen=True)]
    for k, d in enumerate((-144, -108, -72, -36, 0)):
        v = np.array([math.cos(math.radians(d - 18 + 0)), math.sin(math.radians(d - 18 + 0))])
        F = BR.facades()
        i = int(np.argmax([f.n @ v for f in F]))
        add(BR, i, F[i].L / 2, ZB1 + 2.3, br[1 if k == 1 else 0], f"WINDOW-bridge-{k + 1}", "WINDOW-bridge" + ("-screen" if k == 1 else ""), "B", cls=Raked)
    return out


OPENINGS = _ops()


def _cuts(wall, deep=T + 1.4):
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["cut"]), -deep, 4.0)) for o in OPENINGS if o.wall == wall])


def _lands(wall, g=0.3, only=None):
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["landing"]).offset(g, JoinType.Miter, 4.0), 0.0, 5.0)) for o in OPENINGS if o.wall == wall and (only is None or only(o))])


def _strip(cs, blk, z, h, x0, x1, both=False):
    """What has to go for a ribbon of flat lights to sit on a round wall: the wall outside the flats, its head sloped.
    Round the bow to ``x0``, and along the front (or ``both`` sides) to ``x1``."""
    out = off(cs, 6.0)
    m = [slab(out - blk.cs, z - 1.6, z + h + 1.6)] + [slab(out - off(blk.cs, 0.2 * (k + 1)), z + h + 1.59 + 0.2 * k, z + h + 1.8 + 0.2 * k) for k in range(6)]
    return many(m) ^ (box([0, 0, 0], [x0, 300, 300]) + box([x0 - 0.1, 0, 0], [x1, 300 if both else YC, 300]))


def _face(n, x, y, z):
    n = np.array([*n, 0.0])
    return frame([x, y, z], [-n[1], n[0], 0.0], [0, 0, 1], n)


def _split(m, z, up=True):
    """One colour of a piece for the pictures (the upper one a hair over the cut, so no face lies in the plane of it)."""
    return m.trim_by_plane([0, 0, 1.0 if up else -1.0], z + 0.012 if up else -z)


def _up(kit, name, c1, c2, m, h, z, group, key=None):
    """An upright piece with one change of colour ``h`` over its bed at ``z``."""
    kit.add(name, c1, m, group=group, key=key, change=(round(h, 1), c2), render=[(c1, _split(m, z + h, False)), (c2, _split(m, z + h))])


def _flat(kit, name, c1, c2, m, h, A, group, key=None):
    """A piece printed flat, one change of colour at ``h``, set up with the frame ``A``."""
    kit.add(name, c1, m.transform(A), P=inv34(A), key=key, group=group, change=(round(h, 1), c2), render=[(c1, _split(m, h, False).transform(A)), (c2, _split(m, h).transform(A))])


def _place(kit, walls_, group="inserts"):
    for o in OPENINGS:
        if o.wall in walls_:
            world, P_, zones = O.place(o.spec, o.local_frame(), o.col, o.col, "Glass")
            kit.add(o.name, o.col, world, P=P_, key=o.fam, group=group, render=zones)


# ================================================================== the walls
def _teeth(cell, a=13.0, gap=17.0):
    """Lengths of lip round the inside of a wall."""
    run = Run(cell)
    n = max(4, int(round(run.L / (a + gap))))
    out = []
    for k in range(n):
        p, nn = run.at(run.L * (k + 0.5) / n)
        u = np.array([-nn[0][1], nn[0][0]])
        q = np.array([p[0] + u * s * a / 2 + nn[0] * w for s, w in ((-1, -5.0), (1, -5.0), (1, 2.0), (-1, 2.0))])
        out.append(slab(poly(q), -5, 300))
    return many(out)


def _lip(cell, z, h, reach=2.4, wide=1.9):
    """The lip that finds the pieces over a wall: it stands on a 45 degree ledge inside the wall's top."""
    return (ledge(cell, z, reach) + slab(off(cell, -0.15) - off(cell, -wide), z - 0.01, z + h)) ^ _teeth(cell)


RUN1, RUN2, RUN3, RUNG, RUNT = Run(L1, (160, 76)), Run(L2, (160, 84)), Run(L3, (150, YC)), Run(GAR, (158, 110)), Run(STAIR, (188, 100))
CL1, CL2, CL3, CLG, CLT = off(L1, -T), off(L2, -T), off(L3, -T), off(GAR, -T), circle(ST, RS - T, 120)


def walls(kit, keep):
    tw = slab(TWR, 0, 300)
    pan = box([XP - WP / 2 - 0.25, 0, ZD0 - 0.1], [XP + WP / 2 + 0.25, YC - R1 + 0.001, 200])
    # ---- the first floor, boat house and all
    gp = GAR - L1
    m = slab(L1 - CL1, ZF, ZT1) + slab(GAR - CLG - CL1, ZF, ZTG)
    door = many([ext(poly([(-14, 0), (14, 0), (14, 18), (4, 28), (-4, 28), (-14, 18)]), -9, 9).transform(_face(E, X1 - T / 2, y, ZF + 1.0)) for y in (126.0,)])      # (nobody sees the wall between house and boat house)
    both = L1 + GAR
    rb = Run(both, (160, 76))
    inn = CL1 + (CLG - L1)
    sk = W.plating(both, rb, ZF, ZF + FOOT, inn, rows=True, out=FOOT - 0.2)
    s1 = W.plating(L1, RUN1, ZF + FOOT, ZT1, CL1) - slab(off(GAR, 0.0) - off(L1, 0.0), 0, ZTG)
    s2 = W.plating(GAR, RUNG, ZF + FOOT, ZTG, CLG, seed=1) - slab(L1, 0, 99)
    strip = _strip(L1, BA, SILL["A"], 20.0, C1[0], C1[0] + 3 * WA + 0.1)
    ext_ = box([C1[0], 0, SILL["A"] - 1.6], [C1[0] + 3 * WA + 0.1, YC, SILL["A"] + 21.6]) ^ slab(off(L1, 3.0) - BA.cs, 0, 99)
    foot0 = slab(off(L1, 3.0) - L1, 0, 99) ^ slab(off(H1, 0.75), 0, ZD0 + 0.1)              # (the terrace deck comes up to the bare wall)
    nb = ext(rect(-20.4, -0.4, 20.4, 7.0), 0.0, 3.0).transform(_face(S, 206.5, 94, 32.0))
    m = m + (sk + s1 + s2 - foot0 - ext_ - pan - nb - ext(_plaque().offset(0.25), -1.2, 9).transform(_plaque_frame()) - _lands("1"))
    m = m - strip - _cuts("1") - door - ext(_plaque().offset(0.25), 0.0, 9).transform(_plaque_frame())
    m = m + _lip(CL1, ZT1, ZG1 + 1.0 - ZT1) + (_lip(CLG, ZTG, ZGG + 1.0 - ZTG) - slab(off(L1, 0.4), 0, 99))
    m = m + box([195.0, 157.0, ZF], [200.0, 162.0, ZTG - 3.0])                         # (a rib behind the slim pier between the boat doors)
    m = (m - tw).trim_by_plane([0, 0, 1.0], ZF)
    _up(kit, "WALLS-1", "Black", "Ivory", m, FOOT, ZF, "walls")
    # ---- the second and the third
    for k, (cs, cel, blk, run, z0, zt, sl, h, top, ww, x0, r) in enumerate(((L2, CL2, BB_, RUN2, ZD1 - 0.6, ZT2, SILL["B"], 18.0, ZG2 + 1.0, WB * 3, C2[0], R2), (L3, CL3, BC, RUN3, ZD2 - 0.6, ZT3, SILL["C"], 18.0, ZG3 + 1.0, WC * 2, C3[0], R3))):
        q = slab(cs - cel, z0, zt)
        fl = box([x0, 0, sl - 1.6], [x0 + ww + 0.1, YC if k == 0 else 300, sl + h + 1.6]) ^ slab(off(cs, 3.0) - blk.cs, 0, 300)
        q = q + (W.plating(cs, run, z0 + 0.8, zt, cel, seed=k) - fl - _lands(str(k + 2)))
        q = q - _strip(cs, blk, sl, h, x0, x0 + ww + 0.1, k == 1) - _cuts(str(k + 2)) + _lip(cel, zt, top - zt) - tw
        kit.add(f"WALLS-{k + 2}", "Ivory", q, group="walls")
    # ---- the stair tower
    a = math.radians(AZ)
    n = np.array([math.cos(a), math.sin(a)])
    A = frame([ST[0], ST[1], 0], [-n[1], n[0], 0], [n[0], n[1], 0], [0, 0, 1])
    flat = RS * math.cos(_h)
    far = slab(rect(-40, flat - 3.2, 40, 40), 0, 300).transform(A).slice(1.0)
    m = slab(STAIR - (CLT - far), ZF, ZTS)
    z0, z1 = 19.2, 120.8
    beyond = lambda e: slab(rect(-40, flat + e, 40, 40), 0, 300).transform(A).slice(1.0)
    # beside the storeys its skin is left smooth, so that their walls run straight into it
    bare = many([slab(off(H1, 3.4), 0, ZD0 + 11.5), slab(off(L1, 3.4), 0, ZG1), slab(off(L1, 4.6), ZG1, ZD1 + 11.5), slab(off(L2, 3.4), ZD1, ZG2), slab(off(L2, 4.6), ZG2, ZD2 + 11.5), slab(off(L3, 3.4), ZD2, ZT3), slab(off(L3, 9.0), ZT3, ZTS + 1),
                 slab(off(GAR, 3.4), 0, ZGG), slab(off(GAR, 4.6), ZGG, ZDG + 11.5)] + [slab(rect(RS - 3, -2.0, 40, 2.0).rotate(AZ + q * FAZ).translate(ST), 0, 300) for q in (-1, 1)])
    m = m + (W.plating(STAIR, RUNT, ZF + FOOT, ZTS, CLT) + W.plating(STAIR, RUNT, ZF, ZF + FOOT, CLT, rows=True, out=FOOT - 0.2) - bare)
    pl, blk_, crown, fr = W.glass_block()
    G = _light_frame()
    m = m - slab(beyond(0.0), z0, z1) - many([slab(beyond(0.2 * (k + 1)), z1 - 0.01 + 0.2 * k, z1 + 0.2 * (k + 1)) for k in range(9)]) - ext(pl.offset(0.2), 0, 9).transform(G)
    fg = [_fin_box(s) for s in (-1, 1)]
    m = m - many(fg) - ext(rect(-2.95, 0, 2.95, 99), 0, 9).transform(_ladder_frame()) + _lip(CLT, ZTS, ZB1 - ZTS - 0.4, wide=1.9)
    _up(kit, "TOWER", "Black", "Ivory", m, FOOT, ZF, "shaft")
    kit.parts[-1].foot = peel_foot
    _place(kit, "123")
    _flat(kit, "STAIRLIGHT", "Silver", "Sky", ext(pl, 0, 1.2) + ext(blk_, 1.19, 2.0) + ext(crown, 1.99, 2.4), 1.2, G, "inserts")
    G2 = G.copy()
    G2[:, 3] = G2[:, 3] + G[:, 2] * 1.2
    kit.add("STAIRLIGHT-frame", "Silver", many([ext(c, 0, t) for c, t in fr]).transform(G2), P=inv34(G2), group="inserts")
    fin = _fin()
    for s in (-1, 1):
        A = _fin_frame(s)
        kit.add(f"FIN-{'left' if s < 0 else 'right'}", "Blue", ext(fin, 0, 1.6).transform(A), P=inv34(A), key="FIN", group="inserts")


FAZ = 31.0


def _flatwall(g=0.0):
    """The thicker wall behind the stair tower's flat, in plan."""
    a = math.radians(AZ)
    f = RS * math.cos(_h) - 3.2 - g
    return rect(-40, f, 40, 40).rotate(AZ - 90.0).translate(ST)


def _light_frame():
    """The tall light's place, sunk in the tower's flat."""
    a = math.radians(AZ)
    n, f = np.array([math.cos(a), math.sin(a), 0.0]), RS * math.cos(_h) - 1.2
    return frame([ST[0] + f * n[0], ST[1] + f * n[1], 26.0], [-n[1], n[0], 0], [0, 0, 1], n)


def _ladder_frame():
    """The ladder up the back of the stair tower, from the boat deck to the bridge."""
    a = math.radians(58.0)
    n, t = (math.cos(a), math.sin(a), 0), (-math.sin(a), math.cos(a), 0)
    return frame([ST[0] + (RS - 0.6) * n[0], ST[1] + (RS - 0.6) * n[1], ZDG + 1.6], t, [0, 0, 1], n)


def _plaque():
    return W.rrect(-5.6, 0.0, 5.6, 18.4, 5.4)


def _plaque_frame():
    return _face(N, 124.0, YC + R1 - 1.2, 27.6)


def _fin_frame(s):
    """A fin's frame: u out of the tower, v up."""
    a = math.radians(AZ + s * FAZ)
    n, t = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
    A = frame([ST[0], ST[1], ZD0 + 2.0], n, [0, 0, 1], -t)
    A[:, 3] = A[:, 3] + n * (RS - 0.9) - A[:, 2] * 0.8
    return A


def _fin_box(s):
    return ext(rect(-0.05, -0.1, 9, ZTS - ZD0 - 4.6 + 0.1), -0.12, 1.72).transform(_fin_frame(s))


def _fin():
    """A straight blade, its head stepped back three times and its foot twice."""
    H = ZTS - ZD0 - 4.6
    return cs_union([rect(0, 0, 1.6, H), rect(0, 2.4, 2.9, H - 3.0), rect(0, 4.8, 4.2, H - 6.0), rect(0, 4.8, 5.4, H - 9.0)])


# ================================================================== the bands, gunwales and decks
def _xz(P, y0, y1):
    """An outline in x and z run through from y0 to y1."""
    return M.extrude(poly(P), y1 - y0).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, y1], [0, 1.0, 0, 0]]))


def _sweep(x, d, z0, z1, sg):
    """The end of a bulwark: from full height at ``x`` it sweeps down over ``d`` like a ship's sheer. ``sg``: which way."""
    t = np.linspace(0, 1, 13)
    c = [(x + sg * d * a, z0 + (z1 - z0) * (0.5 + 0.5 * math.cos(math.pi * a)) ** 1.0) for a in t]
    return [(x - sg * 300, z0 - 1), (x - sg * 300, z1)] + c + [(x + sg * d, z0 - 1)]


def _gunwale(cs, z, zd, zt, mould, keep_, slots, cut, ports=None, run=None):
    """A deck's edge: a moulded strake, a toe for the rail to stand in, and a bulwark round the curves."""
    void = off(cs, -2.5)
    m = layers(cs, void, z, mould)
    zz = z + 0.2 * len(mould)
    toe = zd + 1.2
    m = m + slab(off(cs, 0.9) - void, zz - 0.01, toe - 0.2) + slab(off(cs, 0.8) - void, toe - 0.21, toe)
    bw = slab(cs - off(cs, -1.6), toe - 0.01, zt) ^ many(keep_)
    if ports is not None:
        pr, rim = ports
        bw = bw + (run.wrap(ext(rim, -0.3, 0.4), toe) ^ many(keep_)) - run.wrap(ext(pr, -3.0, 2.0), toe)
    m = m + bw
    for a, b, y0, y1 in slots:
        m = m - (slab(off(cs, 0.0) - off(cs, -1.5), toe - 1.8, toe + 9) ^ box([a - 0.15, y0, 0], [b + 0.15, y1, 300]))
    return m - cut


def _ovals(run, h, pitch=11.0, w=4.6, t=2.2):
    n, p = run.fit(pitch)
    o = cs_union([W.rrect(p * (k + 0.5) - w / 2, h * 0.5 - t / 2, p * (k + 0.5) + w / 2, h * 0.5 + t / 2, t / 2 - 0.02) for k in range(n)])
    return o, o.offset(0.7, JoinType.Round, 2.0, 16)


def _deck(kit, name, cs, z, under, extra=None, yk=YC, hollow=None, cut=None):
    """A laid deck: black below, planks above, the house wall's place left open in the wood."""
    m = slab(cs, z - 2.0, z - 0.6)
    w = cs - under
    m = m + slab(W.planks(w, yk), z - 0.61, z)
    if hollow is not None:
        m = m - slab(hollow, 0, 300)
    if extra is not None:
        m = m + extra
    if cut is not None:
        m = m - cut
    _up(kit, name, "Black", "Wood", m, 1.4, z - 2.0, "decks")


def _holes(cs, pitch=32.0, bar_=5.0):
    """Lightening holes in a deck where the storey over it hides them."""
    b = cs.bounds()
    nx, ny = max(1, int(round((b[2] - b[0]) / pitch))), max(1, int(round((b[3] - b[1]) / pitch)))
    px, py = (b[2] - b[0] + bar_) / nx, (b[3] - b[1] + bar_) / ny
    return soft(cs_union([rect(b[0] + px * i, b[1] + py * j, b[0] + px * (i + 1) - bar_, b[1] + py * (j + 1) - bar_) for i in range(nx) for j in range(ny)]) ^ cs, -1.5).offset(1.5, JoinType.Round)


def _rail(kit, name, kind, p0, p1, z, h, group="rails", key=None, buoy=()):
    """A rail set up between two plan points, standing in its slot; ``p0`` to ``p1`` runs with the outside on the right."""
    f = Facade(p0, p1, z)
    A = f.A.copy()
    A[:, 3] = A[:, 3] - A[:, 2] * 0.6
    kit.add(name, "Silver", W.rail_solid(f.L, h=h, kind=kind, rings=[(u, h - 2.7) for u in buoy]).transform(A), P=inv34(A), key=key, group=group)
    for k, u in enumerate(buoy):
        o, b = W.ring_buoy((0, 0), 3.1, 1.3)
        B = f.A.copy()
        B[:, 3] = f.world(u, h - 2.7, 1.0)
        kit.add(f"LIFERING-{name[5:]}-{k + 1}", "Red", (ext(o, 0, 1.0) + ext(b, 0, 1.4)).transform(B), P=inv34(B), key="LIFERING", group=group)


def bands(kit, keep):
    tw = slab(TWR, 0, 300)
    pan = box([XP - WP / 2 - 0.25, 0, ZD0 - 0.1], [XP + WP / 2 + 0.25, YC - R1 + 0.001, 200])
    # ---- the boat house: life rings on a rope, an ogee strake
    lo = slab(off(L1, 0.8), 0, ZT1 - 0.01) + slab(off(L1, 2.3), ZT1 - 0.02, 300)
    gsk = off(L1, 0.6)
    def band(nm, run, cs, cel, z, h, cut, less, group="bands"):
        a, b = W.frieze(run, cs, cel, z, h, cut)
        kit.add("BAND-" + nm, "Blue", a - less, group=group)
        kit.add(f"BAND-{nm}-back", "Ivory", b - less, group=group)
    band("fish", RUNG, GAR, CLG, ZTG, ZGG - ZTG, W.ct_fish, tw + slab(gsk, 0, 99))
    mg = [0.4, 0.8, 1.2, 1.5, 1.7, 1.8, 1.8, 1.7, 1.5, 1.0, 0.8, 1.0, 1.2, 1.2, 1.0]
    kb = [_xz(_sweep(223.0, 11.0, ZDG + 1.2, ZDG + 7.6, -1), 0, 300)]
    m = _gunwale(GAR, ZGG, ZDG, ZDG + 7.6, mg, kb, [(182.5, 211.5, 0, YC), (167.5, 211.5, YC, 300)], tw + lo, _ovals(RUNG, 6.4), RUNG)
    kit.add("GUNWALE-boat", "Ivory", m, group="bands")
    # ---- the main deck: breaking waves
    band("waves", RUN1, L1, CL1, ZT1, ZG1 - ZT1, W.ct_waves, tw + pan)
    m1 = half_round(8, 1.5, 0.2) + [0.4, 0.4] + half_round(5, 0.7, 0.4)
    top = ZD1 + 7.6
    kb = [_xz(_sweep(64.0, 12.0, ZD1 + 1.2, top, 1), 0, 300), box([XP - WP / 2 - 0.2, 0, 0], [170, YC, top]), _xz(_sweep(158.0, 11.0, ZD1 + 1.2, top, -1), YC, 300), box([158, 90, 0], [180, 300, top])]
    land = box([77.0, 150, ZD1 - 0.6], [87.4, 170, 200])
    m = _gunwale(L1, ZG1, ZD1, top, m1, kb, [(76.5, 115.2, 0, YC), (88.0, 146.5, YC, 300)], tw + pan + land, _ovals(RUN1, 6.4), RUN1)
    kit.add("GUNWALE-1", "Ivory", m, group="bands")
    # ---- the promenade deck: gulls
    band("gulls", RUN2, L2, CL2, ZT2, ZG2 - ZT2, W.ct_gulls, tw)
    m2 = half_round(5, 0.9, 0.2) + [0.3] + half_round(5, 0.9, 0.3) + [0.3] + half_round(4, 0.8, 0.3)
    top = ZD2 + 7.6
    kb = [_xz(_sweep(93.0, 12.0, ZD2 + 1.2, top, 1), 0, 300), _xz(_sweep(151.0, 11.0, ZD2 + 1.2, top, -1), YC, 300), box([151, 90, 0], [180, 300, top])]
    st = _stars(RUN2, 6.4)
    m = _gunwale(L2, ZG2, ZD2, top, m2, kb, [(105.5, 146.5, 0, YC), (105.5, 139.5, YC, 300)], tw)
    m = m + ((RUN2.wrap(ext(st, -0.3, 0.6), ZD2 + 1.2) ^ many(kb)) - tw)
    kit.add("GUNWALE-2", "Ivory", m, group="bands")
    # ---- the sun deck's roof: signal flags under a wide cap
    band("flags", RUN3, L3, CL3, ZT3, ZG3 - ZT3, W.ct_flags, tw)
    # ---- the stair tower
    band("propellers", RUNT, STAIR, CLT, ZTS, ZB0 - ZTS, W.ct_props, M(), "top")


def _stars(run, h, pitch=9.0):
    """Two pipes along the promenade's bulwark, tied every so often by an upright."""
    n, p = run.fit(pitch)
    return cs_union([rect(0, v, run.L, v + 0.9) for v in (1.5, 3.6)] + [rect(p * k - 0.45, 0.2, p * k + 0.45, h - 0.6) for k in range(n + 1)]) ^ rect(0, 0, run.L, h)


def decks(kit, keep):
    tw = TWR
    out = lambda cs: off(cs, -2.7)
    _deck(kit, "DECK-1", out(L1) - tw, ZD1, off(L2, 0.15), hollow=_holes(off(L2, -6.0) - off(tw, 4.0)))
    _deck(kit, "DECK-2", out(L2) - tw, ZD2, off(L3, 0.15), hollow=_holes(off(L3, -6.0)))
    _deck(kit, "DECK-boat", (out(GAR) - off(L1, 0.8)) - tw, ZDG, rect(0, 0, 1, 1), yk=129.0)
    y1, y2 = YC - R1 + 0.75, YC - R2 + 0.75
    n1, n2 = YC + R1 - 0.75, YC + R2 - 0.75
    _rail(kit, "RAIL-main-front", "pipe", (76.5, y1), (115.2, y1), ZD1 - 0.6, 8.2, buoy=(19.35,))
    _rail(kit, "RAIL-main-rear", "pipe", (146.5, n1), (88.0, n1), ZD1 - 0.6, 8.2, buoy=(29.25,))
    _rail(kit, "RAIL-promenade-front", "swell", (105.5, y2), (146.5, y2), ZD2 - 0.6, 8.2)
    _rail(kit, "RAIL-promenade-rear", "swell", (139.5, n2), (105.5, n2), ZD2 - 0.6, 8.2)
    _rail(kit, "RAIL-boat-front", "cross", (182.5, 94.75), (211.5, 94.75), ZDG - 0.6, 8.2)
    _rail(kit, "RAIL-boat-rear", "cross", (211.5, 163.25), (167.5, 163.25), ZDG - 0.6, 8.2, buoy=(22.0,))
    # ---- wooden caps on the bulwarks
    for nm, cs, x, z in (("1", L1, 64.0, ZD1 + 7.6), ("2", L2, 93.0, ZD2 + 7.6)):
        r = (off(cs, 0.5) - off(cs, -2.1)) ^ rect(0, 0, x, 300)
        kit.add("CAPRAIL-" + nm, "Wood", slab(r, z, z + 1.0), group="rails")
    r = (off(GAR, 0.5) - off(GAR, -2.1)) ^ rect(223.0, 0, 300, 300)
    kit.add("CAPRAIL-boat", "Wood", slab(r, ZDG + 7.6, ZDG + 8.6), group="rails")


# ================================================================== the hull and its deck
STEPX = (XP - 13.0, XP + 13.0)
NL = 41.0                                            # the length of the name on the bow


def _name_frame(sg):
    """A flat place for the name on one bow, leaning out with the flare: origin at its left foot, u along, v up."""
    def pt(s, x):
        x0, b = HX0 + 5.0 * (1 - s), BB - 1.5 * (1 - s)
        t = (x - x0) / (XB - x0)
        return np.array([x, YC + sg * b * (1 - (1 - t) ** 1.7)])
    ha, hb = (5.0 - ZP + 0.6) / (ZD0 - 1.4 - ZP), (11.0 - ZP + 0.6) / (ZD0 - 1.4 - ZP)
    A, B = pt(0.55, 16.0), pt(0.55, 45.0)
    u = (B - A) / np.hypot(*(B - A)) * (-sg)
    n = np.array([u[1], -u[0]])
    top = lambda s: max(float(pt(s, x) @ n) for x in np.linspace(14, 48, 60))
    lo, hi = top(ha), top(hb)
    mid = (A + B) / 2
    q = mid - n * (mid @ n)
    v = np.array([*(n * (hi - lo)), 6.0])
    v = v / np.linalg.norm(v)
    U = np.array([u[0], u[1], 0.0])
    N = np.cross(U, v)
    o = np.array([*(q + n * (lo - 0.9)), 5.0]) - U * NL / 2
    return frame(o, U, v, N)


def terrace(kit, keep):
    house = off(L1, 0.25)
    tw = off(TWR, 0.1)
    z0, z1 = ZP - 0.6, ZD0 - 2.0
    n = int(round((z1 - z0) / 0.2))
    void = off(H0, -2.4)
    m = many([slab(hull(k / (n - 1)), z0 + 0.2 * k, z0 + 0.2 * (k + 1) + (0.001 if k < n - 1 else 0)) for k in range(n)])
    rib = []
    for x in np.arange(34, 150, 19.0):
        rib.append(rect(x - 0.8, 0, x + 0.8, YC))
        if x < HXR:
            rib.append(rect(x - 0.8, YC, x + 0.8, 300))
    rib += [rect(0, YC - 0.8, 60, YC + 0.8), rect(14, YC - 25.8, 60, YC - 24.2), rect(14, YC + 24.2, 60, YC + 25.8)]
    m = m - slab(void, 0, ZP + 0.05) - slab(void - cs_union(rib), 0, 99)
    # two rows of rivets; the bow flares, so each row is wrapped round the outline at its own height
    for v in (4.6, 8.6):
        r = Run(hull(v / (z1 - z0)), (150, YC))
        m = m + r.wrap(ext(W.rivets(r.L, (v,), 2.3, 0.45), -0.3, 0.35), z0)
    # the bow anchors, each on its plate let into the flare
    b, an = (c.scale((0.74, 0.74)) for c in W.bower())
    r = Run(hull(0.6), (150, YC))
    for k, pt in enumerate(((11.5, YC - 8.4), (11.5, YC + 8.4))):
        p, nn = r.at(r.s_of(pt))
        nv = nn[0] / np.hypot(*nn[0])
        F = frame([*(p[0] - nv * 0.7), z0 + 2.6], [-nv[1], nv[0], 0], [0, 0, 1.0], [nv[0], nv[1], 0])
        m = m + ext(b.offset(0.9, JoinType.Round, 2.0, 16), -3.0, 0.2).transform(F) - ext(b.offset(0.15), 0, 9).transform(F)
        q = (ext(b, 0, 1.2) + ext(an, 1.1, 2.0)).transform(F)
        kit.add(f"BOWER-{k + 1}", "Black", q, P=inv34(F), key="BOWER", group="foundation", change=(1.2, "Ivory"), render=[("Black", ext(b, 0, 1.2).transform(F)), ("Ivory", ext(an, 1.212, 2.0).transform(F))])
    # her name on both bows, each board let into the flare on its own seat
    b, tx = W.board_text("WINDWARD", NL, 6.2, 4.0)
    for sg, nm in ((-1, "left"), (1, "right")):
        F = _name_frame(sg)
        m = m + many([ext(b.offset(-0.2 * k, JoinType.Round, 2.0, 24) + rect(3.0, 3.1, NL - 3.0, 20), -4.0, -0.2 * k) for k in range(12)]).transform(F) - ext(b.offset(0.15, JoinType.Round, 2.0, 24) + rect(2.4, 3.1, NL - 2.4, 20), 0, 9).transform(F)
        _flat(kit, "NAME-" + nm, "Black", "Ivory", ext(b, 0, 1.2) + ext(tx, 1.1, 2.0), 1.2, F, "foundation")
    m = m - slab(house, 0, 99) - slab(tw, 0, 99)
    m = m.trim_by_plane([0, 0, -1.0], -(ZD0 - 2.0))
    _up(kit, "HULL", "Red", "Black", m, ZF - z0, z0, "foundation")
    # ---- the deck
    o = off(H1, 0.5)
    under = cs_union([H1 - off(H1, -2.7) - rect(STEPX[0], 0, 160, 80), rect(XP - WP / 2 - 0.2, YC - R1 - 3.4, XP + WP / 2 + 0.2, YC)])
    d = (o - house - tw)
    e = slab(off(H1, 0.3), ZD0 - 2.0, ZD0 - 1.8) + slab(o, ZD0 - 1.81, ZD0 - 0.6)
    e = e - slab(house, 0, 99) - slab(tw, 0, 99)
    wood = (off(H1, 0.0) - under - house - tw)
    seat = slab(cs_union([circle((19.5, YC), 4.0, 32)]), ZD0 - 0.6, 99)
    m = e + (slab(W.planks(wood, YC), ZD0 - 0.61, ZD0) - seat)
    _up(kit, "DECK-0", "Black", "Wood", m, 1.4, ZD0 - 2.0, "foundation")
    # ---- its gunwale: a toe with scuppers, the bulwark round the bow and down the rear side
    top = ZD0 + 7.4
    toe = ZD0 + 1.2
    void = off(H1, -2.5)
    m = slab(off(H1, 0.5) - void, ZD0 - 0.6, toe - 0.6) + slab(off(H1, 0.8) - void, toe - 0.61, toe - 0.2) + slab(off(H1, 0.7) - void, toe - 0.21, toe)
    kb = [_xz(_sweep(48.0, 15.0, toe, top, 1), 0, YC), box([0, YC, 0], [300, 300, top])]
    bw = slab(H1 - off(H1, -1.6), toe - 0.01, top) ^ many(kb)
    rr = Run(H1, (150, YC))
    k, p = rr.fit(13.0)
    port = cs_union([circle((p * (i + 0.5), 3.0), 1.5, 24) for i in range(k)])
    bw = bw + (rr.wrap(ext(port.offset(0.8, JoinType.Round, 2.0, 24), -0.3, 0.5), toe) ^ many(kb)) - rr.wrap(ext(port, -3, 2), toe)
    m = m + bw - (slab(H1 - off(H1, -1.5), toe - 1.8 + 0.6, 99) ^ box([64.0, 0, 0], [117.6, YC, 99]))
    ends = box([STEPX[0] - 0.4, 0, 0], [160, 90, 99]) + box([HXR - 9.0, YC, 0], [300, YC + BB - 0.8, 99])
    sc = many([box([x - 1.6, 0, ZD0 + 0.0], [x + 1.6, YC, ZD0 + 0.6]) for x in np.arange(72, 116, 9.0)])
    m = m - ends - slab(house, 0, 99) - slab(tw, 0, 99) - sc
    m = many([c for c in m.decompose() if c.volume() > 20])
    kit.add("GUNWALE-0", "Ivory", m, group="foundation")
    r = (off(H1, 0.5) - off(H1, -2.1)) ^ (rect(0, 0, 48.0, YC) + rect(0, YC, HXR - 9.0, 300))
    kit.add("CAPRAIL-0", "Wood", slab(r, top, top + 1.0), group="rails")
    y = YC - BB + 0.75
    _rail(kit, "RAIL-terrace", "pipe", (64.2, y), (117.4, y), toe - 1.2, 7.4, buoy=(26.6,))
    # ---- the steps, the bow's gear
    A = [XP, YC - BB + 1.35, ZP]
    stp = W.steps(13.0, 3, (ZD0 - ZP) / 3).mirror([0, 1, 0]).translate(A) - slab(off(H1, 0.5), 0, 99) - slab(off(H0, 0.1), 0, 99)
    stp = stp - many([slab(hull(k / (n - 1)).offset(0.12), z0 + 0.2 * k, z0 + 0.2 * (k + 1) + 0.001) for k in range(n)])
    kit.add("STEPS", "Ivory", stp, group="foundation")
    kit.add("CAPSTAN", "Black", W.capstan().translate([19.5, YC, ZD0 - 0.6]), group="garden")
    for k, y in enumerate((YC - 11.5, YC + 11.5)):
        kit.add(f"BITTS-{k + 1}", "Black", W.bitts().translate([24.0, y, ZD0]), key="BITTS", group="garden")


# ================================================================== the front panel and door
def front(kit, keep):
    out, low, high, hi2 = W.portal(H=ZD1 + 12.6 - ZD0, W=WP)
    y = YC - R1
    A = _face(S, XP, y, ZD0)
    t = 2.8
    dr = W.door_front()
    u = dr["cut"]
    m = ext(out, 0, t) + ext(low - u.offset(3.0, JoinType.Round), t - 0.1, t + 0.8) + ext(high, t - 0.1, t + 1.2) + ext(hi2, t - 0.1, t + 1.6)
    m = m - ext(u, -1, 9) - ext(dr["landing"].offset(0.25, JoinType.Miter, 4.0), t, 9)
    sv = 28.6
    m = m - ext(rect(-11.0, sv, 11.0, sv + 2.2), t - 1.4, 9) - ext(circle((0, sv), 14.0, 64) ^ rect(-14, sv - 0.2, 14, sv + 5.0), t + 0.001, 9)
    _flat(kit, "PANEL", "Ivory", "Blue", m, t, A, "portal")
    B = A.copy()
    B[:, 3] = B[:, 3] + A[:, 2] * t
    world, P_, zones = O.place(dr, B, "Windows_Wood", "Windows_Wood", "Glass")
    kit.add("DOOR-front", "Windows_Wood", world, P=P_, group="portal", render=zones)
    C = frame([XP, y - t, ZD0 + sv + 0.1], [1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0])
    C = np.array([[1.0, 0, 0, XP], [0, -1.0, 0, y - t], [0, 0, 1.0, ZD0 + sv + 0.1]])
    cn = W.canopy()
    kit.add("CANOPY", "Silver", cn.mirror([0, 1, 0]).translate([XP, y - t, ZD0 + sv + 0.1]), group="portal")
    # behind: a ladder up the stair tower, a sea horse on the wall over the gangway
    H = ZTS - ZDG - 2.6
    ld = cs_union([rect(s * 2.0 - 0.55, 0, s * 2.0 + 0.55, H) for s in (-1, 1)] + [rect(-2, v, 2, v + 0.9) for v in np.arange(1.6, H - 1, 3.1)])
    _flat(kit, "LADDER", "Black", "Ivory", ext(rect(-2.7, 0, 2.7, H), 0, 1.2) + ext(ld, 1.19, 2.2), 1.2, _ladder_frame(), "portal")
    sh, cut, eye = W.seahorse(14.6)
    pq = _plaque()
    q = _plaque_frame()
    rim = pq - pq.offset(-0.9, JoinType.Round, 2.0, 24)
    _flat(kit, "SEAHORSE", "Ivory", "Blue", ext(pq, 0, 2.8) + ext(sh.translate((-0.35, 1.9)) + rim, 2.79, 3.6) - ext((cut + eye).translate((-0.35, 1.9)), 3.2, 9), 2.8, q, "portal")
    b, tx = W.board_text("WINDWARD", 40.0, 6.6, 3.8)
    D = _face(S, 186.5, 94.0, 32.0)
    _flat(kit, "NAMEBOARD", "Black", "Ivory", ext(b, 0, 1.2) + ext(tx, 1.1, 1.8), 1.2, D, "portal")


# ================================================================== the bridge, the roof, the funnel
def tops(kit, keep):
    # ---- the flare under the bridge
    n = int(round((ZB1 - ZB0) / 0.2))
    ng = lambda a: W.ngon_cs(NBR, a, -90.0).translate(ST)
    m = []
    for k in range(n):
        q = 0.2 * (k + 1)
        c = off(STAIR, 0.4 + q) + (ng(AB0 + 1.0) ^ off(STAIR, 0.4 + q + 0.4))
        if k >= n - 4:
            c = ng(AB0 + 1.0) + off(STAIR, 0.4 + 0.2 * (n - 4))
        m.append(slab(c - off(CLT, 0.0), ZB0 + 0.2 * k, ZB0 + 0.2 * (k + 1) + (0.001 if k < n - 1 else 0)))
    lp = slab(ng(AB0 - T - 0.25) - ng(AB0 - T - 2.2), ZB1 - 0.01, ZB1 + 1.6)
    kit.add("BRIDGE-floor", "Ivory", many(m) + lp + slab(ng(AB0 - T - 0.25) - CLT, ZB1 - 1.0, ZB1), group="top")
    # ---- the bridge: ten raked sides
    H = ZB2 - ZB1
    g = math.tan(math.radians(RAKE))
    solid = lambda a, z0, z1: M.hull_points([(x, y, z) for z in (z0, z1) for x, y in ng(a + (z - ZB1) * g).to_polygons()[0]])
    m = solid(AB0, ZB1, ZB2) - solid(AB0 - T, ZB1 - 1, ZB2 + 1)
    sk = []
    glz = {o.edge for o in OPENINGS if o.wall == "B"}
    for i, f in enumerate(BR.facades()):
        o = Raked(BR, i, f.L / 2, 0.0, {}, "", "")
        A = o.facade.A
        if i in glz:
            continue
        L = f.L
        pn = W.rrect(1.6, 2.0, L - 1.6 + 1.2, H - 1.4, 1.2)
        rv = cs_union([circle((u, v), 0.42, 8) for u in np.linspace(2.4, L - 1.2, 5) for v in (2.8, H - 2.2)])
        lv = cs_union([rect(3.4, v, L - 2.2, v + 0.9) for v in np.arange(4.6, H - 3.4, 1.8)])
        sk += [ext(pn, -0.1, 0.4).transform(A), ext(rv, 0.3, 0.7).transform(A), ext(lv, 0.3, 0.8).transform(A)]
    m = (m + many(sk)) - _cuts("B") - _lands("B", 0.25)
    m = m ^ box([0, 0, ZB1], [300, 300, ZB2])
    kit.add("BRIDGE", "Ivory", m, group="top")
    _place(kit, "B", "top")
    at = AB0 + H * g
    r = at / math.cos(math.pi / NBR)
    cap = many([slab(circle(ST, r + e, 144), ZB2 + 0.2 * k, ZB2 + 0.2 * (k + 1) + (0.001 if k < 7 else 0)) for k, e in enumerate([1.2, 1.6, 1.9, 2.0, 2.0, 1.9, 1.6, 1.0])])
    RD = 17.4                                        # the compass deck over it: a dodger round a planked floor
    cap = cap - slab(circle(ST, RD + 0.95, 120) - circle(ST, RD - 2.0, 120), ZB3 - 0.4, ZB3 + 1) - slab(cs_union([rect(-0.25, RD + 2.2, 0.25, r - 0.4).rotate(t).translate(ST) for t in np.arange(9, 360, 18.0)]), ZB3 - 0.4, ZB3 + 1)
    kit.add("BRIDGE-roof", "Ivory", cap, group="top")
    dg = circle(ST, RD, 144)
    rn = Run(dg, (ST[0], ST[1] + RD))
    dgr = layers(dg, circle(ST, RD - 1.8, 120), ZB3 - 0.4, [0.8, 0.8, 0.8, 0.6, 0.4, 0.2]) + slab(dg - circle(ST, RD - 1.6, 120), ZB3 + 0.79, ZB3 + 5.4) + layers(dg, circle(ST, RD - 1.8, 120), ZB3 + 5.2, [0.2, 0.4, 0.6, 0.6, 0.4])
    n_, p_ = rn.fit(9.0)
    ov = cs_union([W.rrect(p_ * (k + 0.5) - 2.2, 1.9, p_ * (k + 0.5) + 2.2, 4.0, 1.0) for k in range(n_)])
    dgr = dgr + rn.wrap(ext(ov.offset(0.7, JoinType.Round, 2.0, 16), -0.3, 0.4), ZB3) - rn.wrap(ext(ov, -3, 2), ZB3)
    kit.add("COMPASS-dodger", "Ivory", dgr, group="top")
    zd = ZB3 + 2.0
    fl = circle(ST, RD - 1.95, 120)
    sl = slab(rect(-12.2, -0.95, 12.2, 0.95).translate((ST[0], ST[1] + 3.0)), zd - 1.8, zd + 1) + slab(circle((ST[0], ST[1] - 9.0), 3.35, 28), zd - 0.6, zd + 1)
    m = slab(fl, ZB3, zd - 0.6) + slab(W.planks(fl, ST[1] - 4.5), zd - 0.61, zd) - sl
    _up(kit, "COMPASS-deck", "Black", "Wood", m, 1.4, ZB3, "top")
    lo, fg = W.mast(31.0, 24.0)
    A = _face(S, ST[0], 0, 0)
    A[:, 3] = [ST[0], ST[1] + 3.0 + 0.8, zd - 1.8]
    _flat(kit, "MAST", "Silver", "Red", ext(lo, 0, 1.6) + ext(fg, 1.5, 2.2), 1.6, A, "top")
    kit.add("BINNACLE", "Black", W.binnacle().translate([ST[0], ST[1] - 9.0, zd - 0.6]), group="top")
    # ---- the sun deck's roof
    offs = [5.0, 5.6, 6.0, 6.3, 6.5, 6.5, 6.5, 6.4, 6.2, 5.6, 4.0, 4.0, 4.0, 4.0, 3.8, 3.6, 3.2]
    z = ZG3
    m = many([slab(soft(L3, e, 144), z + 0.2 * k, z + 0.2 * (k + 1) + (0.001 if k < len(offs) - 1 else 0)) for k, e in enumerate(offs)])
    m = m - slab(off(CL3, 0.05) - off(CL3, -2.6), z - 1, z + 1.2) - slab(circle(ST, RS + 0.65, 144), 0, 300)
    FX, FY = 124.0, YC
    a, b = W.FUN["a"], W.FUN["b"]
    fo = lambda e: W.raked(a, b, 0, 0.01, 0, e).slice(0.005).translate((FX, FY))
    rays = cs_union([rect(0, -0.4, 90, 0.4).rotate(t).translate((FX, FY)) for t in np.arange(0, 360, 15.0)]) ^ off(L3, 2.0)
    COW = [(103.0, YC - 13.0), (103.0, YC + 13.0)]
    m = m + slab(rays - fo(2.4) - cs_union([circle(c, 5.4, 24) for c in COW]), ZR3 - 0.01, ZR3 + 0.6) + slab(soft(L3, 2.8, 144) - soft(L3, 2.0, 144), ZR3 - 0.01, ZR3 + 0.6) - slab(circle(ST, RS + 0.65, 144), 0, 300)
    m = m + slab(fo(-3.0), ZR3 - 0.01, ZR3 + 1.4)
    m = m - slab(_holes(off(CL3, -4.0) - fo(4.0), 12.0, 2.6), z - 1, z + 1.8)
    kit.add("ROOF-sun", "Ivory", m, group="roof")
    lo, bd, tp = W.funnel()
    hole = slab(fo(-2.6), -1, 99)
    at_ = [FX, FY, ZR3]
    kit.add("FUNNEL-1", "Red", lo.translate(at_), group="roof")
    kit.add("FUNNEL-2", "Ivory", bd.translate(at_), group="roof")
    kit.add("FUNNEL-3", "Black", tp.translate(at_), group="roof")
    body, mouth, G = W.cowl()
    for k, (x, y, zz) in enumerate(((103.0, YC - 13.0, ZR3), (103.0, YC + 13.0, ZR3), (226.0, 106.0, ZDG), (226.0, 152.0, ZDG))):
        kit.add(f"COWL-{k + 1}", "Ivory", body.trim_by_plane([0, 0, 1.0], 0.0).translate([x, y, zz]), key="COWL", group="roof")
        g_ = G.copy()
        g_[:, 3] = g_[:, 3] + np.array([x, y, zz])
        kit.add(f"COWL-mouth-{k + 1}", "Red", mouth.transform(g_), P=inv34(g_), key="COWL-mouth", group="roof")
    # ---- the ship's boat on the boat house
    hu, cv, ch, q = W.dinghy()
    c = [201.0, 129.0, ZDG]
    kit.add("BOAT-chocks", "Black", ch.translate(c), group="roof")
    kit.add("BOAT", "Ivory", hu.translate([c[0], c[1], c[2] + q]), P=print_flip(), group="roof")
    kit.add("BOAT-cover", "Blue", cv.translate([c[0], c[1], c[2] + q + 6.4]), group="roof")


# ================================================================== behind: the galley porch and the gangway
def rear(kit, keep):
    y0 = YC + R1 + 0.75
    # ---- the porch: a planked floor on a riveted foot, its steps, a round-ended roof on one post and a wind screen
    X0, X1_ = 141.0, 157.0
    pl = corners(rect(X0, y0 - 9, X1_, y0 + 11.0), 4.0) ^ rect(0, y0, 300, 300)
    st = many([box([X0 + 3.0, y0 + 10.0, ZP], [X1_ - 3.0, y0 + 11.0 + 3.0 * (3 - k), ZP + (ZD0 - ZP) * (k + 1) / 4]) for k in range(3)])
    m = slab(pl, ZP, ZD0 - 0.6) + st
    pegs = [(X1_ - 2.8, y0 + 8.0)]
    scr = lambda: (corners(rect(X0 + 0.8, y0 - 9, X1_ - 0.8, y0 + 10.2), 3.4) - corners(rect(X0 + 2.4, y0 - 9, X1_ - 2.4, y0 + 8.6), 2.0)) ^ rect(X0, y0, X0 + 7.0, 300)
    wood = off(pl, -0.0) - off(scr(), 0.15) - circle(pegs[0], 1.75, 24)
    m = m + slab(W.planks(wood, y0 + 5.0, king=2.4, margin=1.4), ZD0 - 0.61, ZD0)
    m = m - slab(circle(pegs[0], 1.75, 24), ZD0 - 2.6, 99)
    m = m - slab(off(GAR, 0.95), 0, 99) - slab(off(L1 + GAR, 0.95), 0, ZF + FOOT + 0.2)
    _up(kit, "PORCH-floor", "Black", "Wood", m, ZD0 - 0.6 - ZP, ZP, "galley")
    zt = ZD0 + 25.6
    rf = many([slab(off(pl, e), zt + 0.2 * k, zt + 0.2 * (k + 1) + 0.001) for k, e in enumerate([0.6, 1.0, 1.2, 1.2, 1.2, 1.0, 0.6, 0.6, 0.6, 0.6, 0.6])])
    rf = rf ^ box([0, y0, 0], [300, 300, 300])
    sc = slab(scr(), ZD0 - 0.6, zt + 0.01)
    f = _face(Wt, X0 + 0.8, y0 + 4.6, ZD0 + 12.0)
    pt = circle((0, 0), 2.6, 32)
    sc = sc - ext(pt, -3, 3).transform(f) + (ext(pt.offset(0.9, JoinType.Round, 2.0, 32) - pt, -0.3, 0.6).transform(f))
    ps = M.cylinder(zt - ZD0 + 2.4, 1.6, 1.6, 28).translate([*pegs[0], ZD0 - 2.4]) + M.cylinder(1.6, 1.6, 3.0, 28).translate([*pegs[0], zt - 1.59]) + M.cylinder(1.2, 2.4, 1.61, 28).translate([*pegs[0], ZD0]) + M.cylinder(0.8, 2.4, 2.4, 28).translate([*pegs[0], ZD0])
    m = rf + sc + ps - slab(off(GAR, 0.95), 0, 99)
    kit.add("PORCH-top", "Ivory", m, P=print_flip(), group="galley").foot = peel_foot
    # ---- the gangway up to the main deck
    n, rise_, run_ = 17, (ZD1 - ZP) / 17, 2.95
    xb, xt = 88.0 + run_ * 16, 88.0
    top = [(xb, 0.0)]
    for k in range(n):
        x = xb - run_ * k
        top += [(x, rise_ * (k + 1)), (x - run_ if k < n - 1 else 77.4, rise_ * (k + 1))]
    zl = ZD1 - ZP
    sl = rise_ / run_
    und = [(77.4, zl - 1.8), (86.6, zl - 1.8), (xb - 4.6, 0.0)]
    cs = poly(top + und)
    W_ = 9.0
    yg = YC + R1 + 2.5
    G = frame([0, yg + W_, ZP], [1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0])
    G = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, yg + W_], [0, 1.0, 0, ZP]])
    m = ext(cs, 0, W_)
    # pads that touch the wall, a tongue of the landing that lies on the deck's edge
    pad = many([ext(rect(x - 2.5, (xb - x) * sl - 2.0 - 6.4, x + 2.5, (xb - x) * sl - 2.0), W_ - 0.1, W_ + 2.05) for x in (104.0,)])
    ton = ext(rect(77.4, zl - 0.6, 87.0, zl), W_ - 0.1, W_ + 2.5 + 0.9)
    m = m + ton
    kit.add("GANGWAY", "Silver", m.transform(G), P=inv34(G), group="galley")
    # its rail: a solid string with portholes, stanchions and two pipes
    dx, dz = -(run_ * 16), rise_ * 16
    s0 = np.array([xb - 0.4, rise_ * 0.55])
    e_ = np.array([88.4, rise_ * 0.55 + dz - 0.4 * sl])
    d = (e_ - s0) / np.hypot(*(e_ - s0))
    L = float(np.hypot(*(e_ - s0)))
    k = 7
    a, hi = [], []
    a.append(poly([s0 + (0.6, -3.0), e_ + (0, -3.4), (77.4, zl - 2.6), (77.4, zl + 0.8), e_ + (0, 0.9), s0 + (0.6, 1.2)]))
    pts = [s0 + (e_ - s0) * i / k for i in range(k + 1)] + [np.array([78.0, e_[1]])]
    h = 9.0
    for p in pts:
        a.append(rect(p[0] - 0.6, p[1] - 1, p[0] + 0.6, p[1] + h)), hi.append(rect(p[0] - 0.6, p[1] + 1.0, p[0] + 0.6, p[1] + h))
    for t in (h * 0.5, h - 0.6):
        q = [tuple(pts[0] + (0, t)), tuple(pts[-2] + (0, t)), tuple(pts[-1] + (0, t))]
        a.append(W.line(q, 1.1))
        if t > h * 0.6:
            hi.append(W.line(q, 1.1))
    a = cs_union(a) ^ rect(0, 0.0, 300, 300)
    Gr = np.array([[-1.0, 0, 0, 0], [0, 0, 1.0, yg + W_], [0, 1.0, 0, ZP]])
    fl = lambda c: c.mirror((1.0, 0.0))
    kit.add("GANGWAY-rail", "Silver", (ext(fl(a), 0, 1.2) + ext(fl(cs_union(hi)), 0, 1.6)).transform(Gr), P=inv34(Gr), group="galley")


# ================================================================== the ground
PO, PR = (86.0, 60.0), 28.0                          # the pool: its middle, its radius
PATH = (XP - 14.0, XP + 14.0)


def _ground():
    p = cs_union([soft(H0, 5.0), circle(PO, PR + 11.0, 128), circle((45, 51), 29.0, 96), rect(60, 60, 200, 184), corners(rect(100, 26, 240, 184), 13.0), circle((206, 60), 34.0, 128), rect(206, 60, 240, 120)])
    p = p - (rect(200, 20, 250, 60) - circle((206, 60), 34.0, 128))
    return soft(soft(p, 9.0, 96), -9.0, 96)


LAND = _ground()


def _pool():
    return circle(PO, PR, 128) ^ rect(0, 0, 300, PO[1])


def base(kit, keep):
    m = slab(off(LAND, -0.4), 0, 0.4) + slab(LAND, 0.39, ZP)
    both = L1 + GAR + STAIR
    # the waterline ring's place, the hull's place
    LIPC = (CL1 + (CLG - L1)) - off(STAIR, 0.7) + CLT
    ringc = off(both, 0.9) - off(LIPC, -2.0)
    seat = off(ringc, 0.15)
    hs = off(H0, 0.2) - off(H0, -2.6)
    house = off(L1, 0.25) + off(TWR, 0.1)
    paths = cs_union([rect(PATH[0], 0, PATH[1], 80), rect(141 - 2, 160, 300, 300), rect(84, 162, 160, 300), soft(_pool(), 6.4)])
    keepc = cs_union([off(both, 1.4), off(H0, 1.0), soft(_pool(), 3.2), rect(141 - 3, 160, 158, 176), rect(90, 161, 142, 173)] + [circle(c, 5.8, 32) for c in ((119.2, 45.0), (143.8, 45.0))])
    g = off(LAND, -1.6) - paths - keepc
    # the gravel, raked in long ripples off the hull like a bow wave
    src = H0 + both
    rp = cs_union([soft(src, 2.6 * k + 0.7, 160) - soft(src, 2.6 * k + 0.05, 160) for k in range(1, 26)])
    gs = soft(soft(g, -1.2), 1.2)
    grav = slab(gs, ZP - 0.01, ZS) - slab(rp, ZS - 0.4, 99)
    # paving: long slabs across the way, closing up towards the steps
    j = [rect(PATH[0], y - 0.2, PATH[1], y + 0.2) for y in np.arange(18, 58, 4.4)] + [rect(x - 0.2, 0, x + 0.2, 58) for x in (PATH[0] + 7, PATH[1] - 7)]
    rj = [rect(0, y - 0.2, 300, y + 0.2) for y in np.arange(166.0, 184.5, 6.0)] + [rect(x - 0.2, 162, x + 0.2, 300) for x in np.arange(90.0, 240, 9.6)]
    pj = [soft(_pool(), 5.0) - soft(_pool(), 4.6)]
    jj = (cs_union(j) ^ (LAND - soft(_pool(), 6.6))) + (cs_union(rj) ^ off(LAND, -1.0)) + cs_union(pj)
    m = m - slab(jj - keepc, ZP - 0.4, ZP + 0.1) - slab(seat, ZP - 0.6, 9) - slab(hs, ZP - 0.6, 9)
    m = m - slab(off(_pool(), 0.4), 0.8, 9)
    hid = _holes(off(CL1, -6.0) - off(TWR, 4), 30, 8) + _holes(off(CLG, -5.0) - off(L1, 6) - off(TWR, 4), 30, 8)
    m = m - slab(hid, -1, 9) + grav
    holes = slab(cs_union([circle(p, 2.95, 24) for p in BOLL] + [W.bar(tuple(p), tuple(q), 2.8) for p, q in zip(BOLL, BOLL[1:])]), ZP - 0.6, 9)
    m = m - holes
    _up(kit, "GROUND", "Gray", "Sand", m, ZP, 0.0, "foundation")
    # ---- the red waterline the house stands on
    lipc = LIPC
    z = ZP - 0.6
    b = slab(off(both, 0.7) - off(lipc, -1.8), z, ZF) - slab(off(L1, 3) ^ off(H0, 0.4), 0, 0.01)
    lp = slab(off(lipc, -0.2) - off(lipc, -1.8), ZF - 0.01, ZF + 1.4)
    b = b + (lp - slab(_flatwall(0.2), 0, 99))
    door = box([183.0 - 11, 150, ZF], [212.0 + 11, 170, 9])
    part = off(L1, 0.2) - off(CL1, -0.0)
    b = b - door - slab(off(H1, 0.0) - off(L1, 0.1) - off(STAIR, 0.1), 0, 99) - (slab(off(L1 - CL1, 0.2) ^ GAR, ZF - 0.001, 99)) - (slab(off(STAIR - CLT, 0.2), ZF - 0.001, 99))
    kit.add("WATERLINE", "Red", many([c for c in b.decompose() if c.volume() > 5]), group="foundation")
    # ---- the pool
    pw = _pool()
    c = (PO[0], PO[1] - 12.0)
    art = W.rose(10.0).translate(c)
    d, cp, ey = W.dolphin(15.0, -60, 60)
    dl = (d - ey).rotate(-22).translate((PO[0] - 17.5, PO[1] - 14.0))
    dl = dl + dl.mirror((1.0, 0.0)).translate((2 * PO[0], 0))
    bd = W.mosaic((pw - off(pw, -1.8)), 2.0)
    wv = cs_union([W.line([(x, PO[1] - 4.6 - 1.7 * k + 0.6 * math.sin(2 * math.pi * x / 6.0 + k)) for x in np.linspace(PO[0] - 24, PO[0] + 24, 80)], 0.75) for k in range(1)]) - soft(art, 0.8) - soft(dl, 0.8)
    rel = (art + dl + (wv ^ off(pw, -2.6)) + bd) ^ off(pw, -0.05)
    m = slab(off(pw, 0.25), 0.8, 2.0) + slab(rel, 1.99, 2.6)
    _up(kit, "POOL", "Blue", "Ivory", m, 1.2, 0.8, "garden")
    q = many([slab(soft(pw, e) - off(pw, -i), ZP + 0.2 * k, ZP + 0.2 * (k + 1) + 0.001) for k, (e, i) in enumerate(((2.6, 0.0), (2.8, 0.0), (3.0, 0.2), (3.0, 0.4), (3.0, 0.6), (3.0, 0.8), (2.8, 0.8), (2.6, 0.8), (2.2, 0.6), (1.8, 0.2)))])
    kit.add("POOL-coping", "Silver", q - slab(off(H0, 0.4), 0, 99), group="garden")
    # ---- beside it: the springboards, parasols and steamer chairs
    A = np.array([[1.0, 0, 0, 43.0], [0, 0, -1.0, 54.8], [0, 1.0, 0, ZS]])
    kit.add("DIVINGBOARD", "Ivory", W.diving_tower().transform(A), P=inv34(A), group="garden")
    lo, hi, pole, hp = W.parasol()
    for k, (x, y, zz) in enumerate(((35.0, 34.5, ZS), (222.0, 60.0, ZS))):
        kit.add(f"PARASOL-pole-{k + 1}", "Silver", pole.translate([x, y, zz]), key="PARASOL-pole", group="garden")
        kit.add(f"PARASOL-red-{k + 1}", "Red", lo.rotate([0, 0, 12]).translate([x, y, zz + hp]), key="PARASOL-red", group="garden")
        kit.add(f"PARASOL-ivory-{k + 1}", "Ivory", hi.rotate([0, 0, 12]).translate([x, y, zz + hp]), key="PARASOL-ivory", group="garden")
    ch = W.deck_chair()
    for k, (x, y, zz, a) in enumerate(((54.0, 38.5, ZS, 200), (59.0, 29.5, ZS, 215), (209.0, 46.0, ZS, 235), (54.0, 106.0, ZD1, 165), (54.0, 133.0, ZD1, 190), (84.0, 114.0, ZD2, 170))):
        c_, s_ = math.cos(math.radians(a)), math.sin(math.radians(a))
        F = np.array([[c_, 0, s_, x], [s_, 0, -c_, y], [0, 1.0, 0, zz]])
        F[2, 3] += 0.03
        kit.add(f"DECKCHAIR-{k + 1}", "Wood", ch.transform(F), P=inv34(F), key="DECKCHAIR", group="garden")
    # ---- tubs of agave, the anchor on its stone, the mooring posts and chains
    tb, ag = W.tub(), W.agave()
    for k, (x, y, zz) in enumerate(((119.2, 45.0, ZP), (143.8, 45.0, ZP), (196.0, 82.0, ZS), (210.0, 82.0, ZS), (224.0, 82.0, ZS))):
        m = tb + ag.translate([0, 0, 6.3])
        _up(kit, f"AGAVE-{k + 1}", "Red", "Green", m.rotate([0, 0, 37.0 * k]).translate([x, y, zz]), 6.6, zz, "garden", key="AGAVE")
    x, y = 186.0, 52.0
    a = math.radians(-20)
    F = frame([x, y, ZS + 2.6], [math.cos(a), math.sin(a), 0], [0, 0, 1.0], [math.sin(a), -math.cos(a), 0])
    an = ext(W.anchor(22.0), 0, 1.8) + ext(rect(-3.2, -2.0, 3.2, 1.2), 0, 1.8)
    F[:, 3] = F[:, 3] - F[:, 2] * 0.9
    kit.add("ANCHOR", "Black", an.transform(F), P=inv34(F), group="garden")
    pn = slab(corners(rect(-8.5, -4.4, 8.5, 4.4), 3.0), 0, 1.0) + slab(corners(rect(-7.3, -3.4, 7.3, 3.4), 2.4), 0.99, 3.0) - box([-3.4, -1.05, 0.5], [3.4, 1.05, 9])
    kit.add("ANCHOR-stone", "Ivory", pn.rotate([0, 0, -20]).translate([x, y, ZS]), group="garden")
    kit.add("MOORING", "Black", W.mooring(BOLL, z=ZP - 0.6), group="garden")


def _posts(L=21.0, n=7):
    """Where the mooring posts stand along the ground's front edge, a chain apart."""
    r = Run(soft(LAND, -5.0), (150, 30))
    s = r.s_of((152.0, 31.0))
    P = [r.at(s)[0][0]]
    while len(P) < n:
        while np.hypot(*(r.at(s)[0][0] - P[-1])) < L:
            s += 0.1
        P.append(r.at(s)[0][0])
    return [np.array(p) for p in P]


BOLL = _posts()


SECTIONS = (walls, bands, decks, terrace, front, tops, rear, base)


def build(kit=None, only=None):
    kit = kit or Kit(NAME, COLORS, RENDER_MAT)
    kit.parts.clear()
    t0 = time.time()
    keep = []
    for fn in SECTIONS:
        if only and fn.__name__ not in only:
            continue
        fn(kit, keep)
        print(fn.__name__, round(time.time() - t0, 1), flush=True)
    print("specks dropped:", kit.drop_specks())
    return kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = os.path.join(HERE, "..", "..", "out", "windward")
    os.makedirs(OUT, exist_ok=True)
    only = [a[5:] for a in sys.argv if a.startswith("only=")] or None
    kit = build(only=only)
    print(len(kit.parts), "parts")
    json.dump({"materials": PALETTE, "views": VIEWS}, open(os.path.join(OUT, "palette.json"), "w"), indent=1)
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
    kit.render_npz(os.path.join(OUT, "windward.npz"))
    if "parts" in sys.argv:                          # the parts, the plates and their list, unsliced
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
        slice_check(os.path.join(OUT, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
