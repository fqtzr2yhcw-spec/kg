"""The Harkness Foundry: an original HO-scale (1:87.1) iron foundry of about 1880, after the big
sandstone foundries of eastern Pennsylvania, such as the one the Phoenix Iron Company built at
Phoenixville in 1882 (Historic American Engineering Record PA-493-A); building 117.

A foundry your own track runs into. The great doors stand open under a cast-iron arch with
HARKNESS FOUNDRY round it in gold and a fan of iron petals and flames in its head, and there is no
floor or sill in the way. The way through is 54 mm wide and 75 mm high above the layout's surface and
stays open 190 mm inside: a 40-foot car stands wholly in the building, a 50-foot car just fits.

Behind the arch is a building shaped like a church for iron: a high nave lit from both sides, a
ventilator all along its ridge, and low aisles under roofs of riveted boiler plate. The cupola
house stands up through one aisle with two iron stacks and their spark caps, and a skip hoist
climbs from the yard to its charging door. On the street corner the office turns its own gable, with
an iron verge of rings and stars; the back has a great wheel window with an iron ladle hung either
side of it, like a pair of scales.

The walls are hammer-dressed sandstone with weathered buttresses. Every level has its own iron or
stone band: gold pouring ladles over a strap of stars, the ends of pig-iron bars, crossed hammers and
tongs, a row of crucibles, tongues of fire. In the yard are a timber jib crane, piles of moulding
flasks, bins of pig iron, coke and sand, and skids of new castings: a flywheel, columns, gears, a
brass bell.

usage: python3 -m hoarch.buildings.harkness [check] [export]
"""
# The great arch faces -y; the office stands at the west front corner, the cupola house on the east side.
import json
import math
import os
import sys
import time

import numpy as np
from manifold3d import JoinType, Manifold as M

from hoarch import foundry as F, openings as O
from hoarch.core import box, circle, cs_union, facades_of, frame, inv34, poly, rect, slab, union
from hoarch.foundry import many, off, rise
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block, Opening
from hoarch.storybook import peel_foot
from hoarch.streamline import ledge

NAME = "The Harkness Foundry"
COLORS = {"Stone": "#AE835B", "Brown": "#7D6556", "Iron": "#43403D", "Gray": "#8C8D8F", "Blue": "#042F56", "Gold": "#E4BD68", "Walnut": "#4F3F24",
          "Black": "#1A1A1A", "Orange": "#F99963", "Windows_White": "#FFFFFF", "Windows_Blue": "#042F56"}
RENDER_MAT = {"Stone": "stone", "Brown": "brown", "Iron": "iron", "Gray": "gray", "Blue": "blue", "Gold": "gold", "Walnut": "walnut", "Black": "black", "Orange": "orange",
              "Windows_White": "white", "Windows_Blue": "blue", "Glass": "glass"}
PALETTE = {"stone": ["#AE835B", 0.85, 0.0], "brown": ["#7D6556", 0.85, 0.0], "iron": ["#43403D", 0.45, 0.5], "gray": ["#8C8D8F", 0.8, 0.0], "blue": ["#042F56", 0.6, 0.0],
           "gold": ["#E4BD68", 0.4, 0.3], "walnut": ["#4F3F24", 0.8, 0.0], "black": ["#1A1A1A", 0.7, 0.0], "orange": ["#F99963", 0.5, 0.0], "white": ["#FFFFFF", 0.6, 0.0]}
VIEWS = {"hero": [-36, 14, 70, 0.6, [0, 0, -16]], "steps": [-36, 24, 70, 0.76, [0, 0, -20]], "front": [0, 6, 85, 0.6, [0, 0, -18]], "rear": [146, 18, 70, 0.6, [0, 0, -14]],
         "arch": [-14, 4, 85, None, [128, 36, 66], 470], "yard": [-128, 20, 85, None, [34, 160, 30], 560], "fan": [-10, 4, 85, None, [128, 36, 92], 330], "cupola": [48, 12, 85, None, [204, 130, 84], 600]}


def _q(z):
    return round(round(z / 0.2) * 0.2, 3)


# the bands: every level its own
NAVE_EAVE = dict(layers=[dict(kind="frieze", h=8.0, orn="hkladles", role="Iron"), dict(kind="crown", h=1.6, orn="hkcope", role="Brown")])
AISLE_EAVE = dict(layers=[dict(kind="course", h=3.0, orn="hkpigs", role="Brown"), dict(kind="crown", h=1.4, orn="hkgutter", role="Iron")])
OFFICE_JOINT = dict(layers=[dict(kind="course", h=2.4, orn="hkrivets", role="Iron"), dict(kind="course", h=1.8, orn="hkbillets", role="Brown")])
OFFICE_EAVE = dict(layers=[dict(kind="frieze", h=5.0, orn="hktongs", role="Iron"), dict(kind="crown", h=2.0, orn="hkogee", role="Brown")])
CUPOLA_JOINT = dict(layers=[dict(kind="course", h=3.2, orn="hkcrucibles", role="Iron"), dict(kind="course", h=1.4, orn="hkweather", role="Brown")])
CUPOLA_EAVE = dict(layers=[dict(kind="frieze", h=5.0, orn="hkflames", role="Iron"), dict(kind="course", h=2.0, orn="hkcorbels", role="Brown"), dict(kind="crown", h=1.4, orn="hkcope", role="Iron")])
JOINT, EAVE = OFFICE_JOINT, NAVE_EAVE
HJ = lambda sp: _q(sum(x["h"] for x in sp["layers"]))

T = 3.0
XC = 128.0
ZF, HT = 2.0, 6.0                                    # the ground plate; the brown plinth (the change of filament)
NX0, NX1, NY0, NY1 = 86.0, 170.0, 38.4, 231.6        # the nave's walls
FY0, FY1 = 36.0, 234.0                               # the faces of the two gable fronts, which stand 2.4 mm proud of its ends
AX0, AX1, AY0, AY1 = 42.0, 214.0, 40.0, 230.0        # the aisles
OX0, OX1, OY0, OY1 = 4.0, 56.0, 10.0, 86.0           # the office
CX0, CX1, CY0, CY1 = 180.0, 232.0, 118.0, 168.0      # the cupola house
ZA, ZAE, PA = 40.0, 44.4, 0.36                       # the aisles: wall top, the roof's underside over the wall face, its pitch
ZN, ZNF, ZNW, ZNE, PN = 60.0, 82.0, 90.0, 91.6, 0.8  # the nave: the joint (under the aisle roofs), the frieze's foot, the wall top, the roof's underside, its pitch
ZO1, ZO2, ZOF, ZOW, ZOE, PO = 40.0, 44.2, 70.0, 75.0, 77.0, 0.9
ZC1, ZC2, ZCF, ZCW, ZCE = 62.0, 66.6, 98.0, 103.0, 106.4
S1, RJ, ZE, ZW = ZO1, HJ(OFFICE_JOINT), ZNW, ZNE
BAY, CLER = 27.6, 38.64                              # the arcades' bays, the clerestory's
TR = 38.8                                            # half a truss
MY0, MY1 = 52.0, 218.0                               # the ventilator


def _r(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


NAVE = Block("nave", _r(NX0, FY0, NX1, FY1), ZF, ZNW)
AISLW = Block("aisle-west", _r(AX0, AY0, NX0, AY1), ZF, ZA)
AISLE = Block("aisle-east", _r(NX1, AY0, AX1, AY1), ZF, ZA)
OFFICE = Block("office", _r(OX0, OY0, OX1, OY1), ZF, ZOW)
CUPOLA = Block("cupola", _r(CX0, CY0, CX1, CY1), ZF, ZCW)
OFFGAB = Block("office-gables", _r(OX0, OY0, OX1, OY1), ZOE, ZOE + PO * 26.0)
BLOCKS = [OFFICE, NAVE, AISLW, AISLE, CUPOLA, OFFGAB]
NAVEP = rect(NX0, NY0, NX1, NY1)
GP = cs_union([NAVEP, AISLW.cs, AISLE.cs, OFFICE.cs, CUPOLA.cs])
OFFI, CUPI = off(OFFICE.cs, -T), off(CUPOLA.cs, -T)
WAY = 27.6                                           # half the opening through the nave's front wall


def aisle_top(d):
    """The underside of an aisle's roof, ``d`` in from its wall's face."""
    return ZAE + PA * d


def _prism(west, up=0.0, g=0.0, eave=0.0, gy=0.0):
    """An aisle's whole volume, ``up`` over its roof's underside, let out ``eave`` at its low side."""
    x0, x1 = (AX0 - eave, NX0) if west else (NX1, AX1 + eave)
    a, b = (aisle_top(-eave), aisle_top(44.0)) if west else (aisle_top(44.0), aisle_top(-eave))
    A = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    return M.extrude(poly([(x0 - g, 0), (x1 + g, 0), (x1 + g, b + up), (x0 - g, a + up)]), AY1 - AY0 + 2 * (g + gy)).transform(A).translate([0, AY0 - g - gy, 0])


# ================================================================== openings
def _edge(blk, nx, ny):
    return max(range(len(blk.pts)), key=lambda i: float(blk.facades()[i].n @ np.array([nx, ny])))


WAISLE = (100.4, 129.2, 158.0, 186.8, 214.2)
EAISLE = (52.0, 79.2, 106.4, 184.0, 212.4)
BUTTW = (114.8, 143.6, 172.4, 201.2, 227.2)
BUTTE = (65.6, 92.8, 198.2, 227.2)
OFFY = (21.0, 48.0, 75.0)
CUPY = (CY0 + 12.6, CY1 - 12.6)
XHOIST = 224.4
WHEELV, SIDEU, SIDEV = 82.0, 31.4, 14.0              # the yard gable's lights, over the ground plate
STARS = [("w", (OX0, 34.5), 22.0), ("w", (OX0, 61.5), 22.0), ("w", (OX0, 34.5), 57.0), ("w", (OX0, 61.5), 57.0), ("s", (30.0, OY0), 57.0),
         ("e", (CX1, 143.0), 30.0), ("e", (CX1, 143.0), 82.0), ("s", (206.0, CY0), 82.0), ("W", (CX0, 143.0), 82.0), ("n", (207.6, CY1), 82.0)]
STARS += [(k, (x, NY0 + CLER * i), 71.6) for k, x in (("w", NX0), ("e", NX1)) for i in (1, 2, 3, 4)]
GV = 8.2                                             # the office gable's light, over the crown


def _ops():
    out = []

    def add(blk, n, pt, z, sp, name, fam, col, wall, kind="window"):
        i = _edge(blk, *n)
        f = blk.facades()[i]
        o = Opening(blk, i, float((np.array(pt, float) - f.p0) @ f.u), _q(z - blk.z0), sp, name, kind)
        o.fam, o.col, o.wall = fam, col, wall
        out.append(o)
    W, B = "Windows_White", "Windows_Blue"
    wa = F.window_aisle()
    for k, y in enumerate(WAISLE):
        add(AISLW, (-1, 0), (AX0, y), 13.0, wa, f"WINDOW-aisle-{k + 1}", "WINDOW-aisle", W, "W1")
    for k, y in enumerate(EAISLE):
        add(AISLE, (1, 0), (AX1, y), 13.0, wa, f"WINDOW-aisle-{k + 6}", "WINDOW-aisle", W, "W1")
    add(AISLW, (0, -1), (70.2, AY0), 13.0, wa, "WINDOW-aisle-11", "WINDOW-aisle", W, "W1")
    add(AISLW, (0, 1), (72.0, AY1), 13.0, wa, "WINDOW-aisle-12", "WINDOW-aisle", W, "W1")
    add(AISLE, (0, 1), (184.0, AY1), 13.0, wa, "WINDOW-aisle-13", "WINDOW-aisle", W, "W1")
    db = F.door_back()
    add(AISLW, (0, 1), (51.8, AY1), ZF + 0.6, db, "DOOR-back-1", "DOOR-back", B, "W1", "door")
    add(AISLE, (0, 1), (204.0, AY1), ZF + 0.6, db, "DOOR-back-2", "DOOR-back", B, "W1", "door")
    add(AISLE, (0, -1), (192.8, AY0), ZF + 0.6, F.door_freight(), "DOOR-castings", "DOOR-castings", B, "W1", "door")
    wc = F.window_clere()
    for j, (n, x) in enumerate(((-1, NX0), (1, NX1))):
        for k in range(5):
            add(NAVE, (n, 0), (x, NY0 + CLER * (k + 0.5)), 67.2, wc, f"WINDOW-clerestory-{5 * j + k + 1}", "WINDOW-clerestory", W, "W2")
    wn = F.window_counting(w=6.3, h=17.0)
    add(OFFICE, (0, -1), (30.0, OY0), ZF + 0.6, F.door_office(), "DOOR-office", "DOOR-office", B, "W1", "door")
    for k, (n, p) in enumerate([((0, -1), (13.0, OY0)), ((0, -1), (47.0, OY0))] + [((-1, 0), (OX0, y)) for y in OFFY] + [((1, 0), (OX1, 25.0)), ((0, 1), (14.0, OY1))]):
        add(OFFICE, n, p, 11.0, wn, f"WINDOW-counting-{k + 1}", "WINDOW-counting", W, "W1")
    add(OFFICE, (0, 1), (31.4, OY1), ZF + 0.6, db, "DOOR-back-3", "DOOR-back", B, "W1", "door")
    wd = F.window_drafting(h=13.6)
    for k, (n, p) in enumerate([((0, -1), (x, OY0)) for x in (13.0, 47.0)] + [((-1, 0), (OX0, y)) for y in OFFY] + [((1, 0), (OX1, 25.0)), ((0, 1), (14.0, OY1)), ((0, 1), (31.4, OY1))]):
        add(OFFICE, n, p, 48.8, wd, f"WINDOW-drawing-{k + 1}", "WINDOW-drawing", W, "O2")
    wl, wu = F.window_cupola(h=22.0), F.window_cupola(h=18.6)
    for k, y in enumerate(CUPY):
        add(CUPOLA, (1, 0), (CX1, y), 14.0, wl, f"WINDOW-cupola-low-{k + 1}", "WINDOW-cupola-low", W, "W1")
    add(CUPOLA, (0, -1), (223.6, CY0), 14.0, wl, "WINDOW-cupola-low-3", "WINDOW-cupola-low", W, "W1")
    for k, (n, p) in enumerate([((0, -1), (x, CY0)) for x in (192.6, 219.4)] + [((1, 0), (CX1, y)) for y in CUPY] + [((-1, 0), (CX0, y)) for y in CUPY] + [((0, 1), (192.6, CY1))]):
        add(CUPOLA, n, p, 71.2, wu, f"WINDOW-cupola-up-{k + 1}", "WINDOW-cupola-up", W, "C2")
    add(CUPOLA, (0, 1), (XHOIST, CY1), 70.0, F.door_charging(), "DOOR-charging", "DOOR-charging", B, "C2", "door")
    add(NAVE, (0, 1), (XC, FY1), ZF + WHEELV, F.window_wheel(9.5, 8, 16), "WINDOW-flywheel", "WINDOW-flywheel", W, "F")
    for k, s in enumerate((-1, 1)):
        add(NAVE, (0, 1), (XC + s * SIDEU, FY1), ZF + SIDEV, wl, f"WINDOW-cupola-low-{k + 4}", "WINDOW-cupola-low", W, "F")
    wh = F.window_wheel(5.0, 8, 12, 1.2, 0.8, 0.42)
    for k, (n, y) in enumerate(((-1, OY0), (1, OY1))):
        add(OFFGAB, (0, n), (30.0, y), ZOE + GV, wh, f"WINDOW-gable-{k + 1}", "WINDOW-gable", W, "G")
    return out


OPENINGS = _ops()


def _cuts(wall):
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["cut"]), -T - 1.6, 3.0)) for o in OPENINGS if o.wall == wall])


def _lands(wall, g=0.3):
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["landing"]).offset(g, JoinType.Miter, 4.0), 0.0, 4.0)) for o in OPENINGS if o.wall == wall])


_N = {"w": (-1, 0), "W": (-1, 0), "e": (1, 0), "s": (0, -1), "n": (0, 1)}


def _face(k, x, y, z):
    n = np.array([*_N[k], 0.0])
    return frame([x, y, z], [-n[1], n[0], 0.0], [0, 0, 1], n)


_P = lambda w, h: rect(-w / 2, 0, w / 2, h)
SIGN_O = _face("s", 30.0, OY0, 32.0)
SIGN_C = _face("s", 192.8, AY0, 34.0)
BD_O, BD_C = (22.0, 6.0), (35.0, 6.6)


def _sign(kit, name, c1, c2, board, relief, A, t=1.2, r=0.6, group="signs", key=None):
    """A flat two-colour piece printed face up: its whole back is the glue face."""
    a = ext(board, 0.0, t)
    m = a + ext(relief ^ board, t - 0.01, _q(t + r))
    top = m ^ ext(board.offset(2.0), t, 20.0)
    kit.add(name, c1, m.transform(A), P=inv34(A), key=key, group=group, change=(t, c2), render=[(c1, a.transform(A)), (c2, top.transform(A))])


def _place(kit, wall, group="inserts"):
    for o in OPENINGS:
        if o.wall == wall:
            world, P, zones = O.place(o.spec, o.local_frame(), o.col, o.col, "Glass")
            kit.add(o.name, o.col, world, P=P, key=o.fam, group=group, render=zones)


# ================================================================== the stone
def _corner(f, z0, z1, at0, at1, flip):
    """Long and short stones up a facade's ends, wrapping the corner."""
    out, z, i = [], z0, 0
    while z < z1 - 0.8:
        h = F.COURSES[i % 2]
        for end, on in ((0, at0), (1, at1)):
            if not on:
                continue
            q = (5.4, 3.4)[(i + end + flip) % 2]
            a, b = (-0.8, q) if end == 0 else (f.L - q, f.L + 0.8)
            out.append(rect(a, z + 0.2 - f.zb, b, min(z + h, z1) - 0.2 - f.zb))
        z += h
        i += 1
    return cs_union(out)


def _stonework(blk, z0, z1, wall, edges, hide, seed, tops=None, ends=(1, 1)):
    """The stone skin of a block between two heights: ``edges`` = facades (by normal) that show; ``hide`` =
    solids it stops at. ``tops``: {normal: outline in the facade's frame} for a wall with a sloping head."""
    out = []
    lands = _lands(wall)
    for j, n in enumerate(edges):
        f = blk.facades()[_edge(blk, *n)]
        reg = rect(-0.6, z0 - f.zb, f.L + 0.6, z1 - f.zb)
        if tops and n in tops:
            reg = reg ^ tops[n]
        q = _corner(f, z0, z1, *ends, j % 2) ^ (tops[n].offset(0.3) if tops and n in tops else rect(-9, -99, 999, 999))
        m = f.place(F.stone(reg - off(q, 0.2), z0 - f.zb, seed + 7 * j) + rise(q, 0.8))
        out.append(m)
    return many(out) - lands - hide


def _star_beds():
    s = F.anchor()[0].offset(0.2, JoinType.Round)
    return union([ext(s, 0.0, 3.0).transform(_face(k, *p, z)) for k, p, z in STARS])


def _shelf(blk, z, d=1.0, h=1.2):
    """A dressed string that a frieze strip stands on: its top at z, sloped underneath."""
    return many([slab(off(blk.cs if isinstance(blk, Block) else blk, 0.2 * (k + 1)), z - h + 0.2 * k, z + 0.001 * (k < 4)) for k in range(int(round(d / 0.2)))])


def _lip(cell, z, h, reach=2.0, wide=1.8):
    return ledge(cell, z, reach) + slab(off(cell, -0.15) - off(cell, -wide), z - 0.01, z + h)


def _pointed(w, z0, zs):
    return poly([(-w / 2, z0), (w / 2, z0), (w / 2, zs), (0.4, zs + w / 2 - 0.4), (-0.4, zs + w / 2 - 0.4), (-w / 2, zs)])


def walls(kit, keep):
    XZ = lambda y: np.array([[1.0, 0, 0, 0], [0, 0, 1.0, y], [0, 1.0, 0, 0]])
    # ---- the ground storey: aisles, the nave's arcades, the office's and the cupola house's lower walls
    long_ = cs_union([AISLW.cs - rect(AX0 + T, 0, 99, 300), AISLE.cs - rect(100, 0, AX1 - T, 300)])
    parts = [slab(long_, ZF, ZA)]
    for west in (True, False):
        x0, x1 = (AX0 + T, NX0) if west else (NX1, AX1 - T)
        d = lambda x: aisle_top(x - AX0 if west else AX1 - x) - 0.05
        cs = poly([(x0, ZF), (x1, ZF), (x1, d(x1)), (x0, d(x0))])
        for y in (AY0, AY1 - T):
            parts.append(M.extrude(cs, T).transform(XZ(y)))
            parts.append(box([x0 - 0.1, y, ZF], [x1 + 0.1, y + T, ZA]))
    nv = slab(NAVEP - off(NAVEP, -T), ZF, ZN)
    Y = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    # the arcades' arches, over a kerb along the floor and with a tie girder half-way up: without them each pier, 3 x 8.6 mm,
    # would print alone for 42 mm
    ties = rect(-20, 0, 400, ZF + 2.4) + rect(-20, 21.0, 400, 23.4)
    nv = nv - many([M.extrude(_pointed(19.0, 0.0, 36.0).translate((NY0 + BAY * (k + 0.5), 0.0)) - ties, 200).transform(Y) for k in range(7)])
    nv = nv - box([XC - WAY, 0, 0], [XC + WAY, NY0 + 9, 99])
    nv = nv - M.extrude(_pointed(34.0, 0.0, 34.0), 9.0).transform(XZ(NY1 - T - 1)).translate([XC, 0, 0])
    m = many(parts + [nv]) - slab(off(OFFICE.cs, -0.05) + off(CUPOLA.cs, -0.05), 0, 99) - slab(OFFICE.cs, ZO1, 99)
    m = m + slab(OFFICE.cs - OFFI, ZF, ZO1) + slab(CUPOLA.cs - CUPI, ZF, ZC1)
    # the plinth, in big blocks
    pl = many([slab(off(GP, 1.0), ZF, ZF + HT - 0.8)] + [slab(off(GP, 1.0 - 0.2 * k), ZF + HT - 1.0 + 0.2 * k, ZF + HT - 0.8 + 0.2 * k) for k in range(1, 4)]) - slab(GP, 0, 99)
    jt = []
    for q in GP.to_polygons():
        for f in facades_of(q, 0.0):
            n = max(1, int(round(f.L / 11.0)))
            jt += [f.place(box([f.L * k / n - 0.25, 0, 0.6], [f.L * k / n + 0.25, ZF + HT + 1, 3.0])) for k in range(1, n)]
    pl = pl - many(jt) - box([NX0 - 2.0, FY0 - 9, 0], [NX1 + 2.0, NY0, 99]) - box([NX0 - 2.0, NY1, 0], [NX1 + 2.0, FY1 + 9, 99])
    # buttresses
    bt = [F.buttress(5.0, 27.0, 4.4).transform(_face("w", AX0, y, ZF)) for y in BUTTW] + [F.buttress(5.0, 27.0, 4.4).transform(_face("e", AX1, y, ZF)) for y in BUTTE]
    zs = ZF + HT
    nave = box([NX0, 0, 0], [NX1, 300, 200])
    fw, fe = {}, {}
    for (blk, d), sgn in (((AISLW, fw), 1), ((AISLE, fe), -1)):
        for n in ((0, -1), (0, 1)):
            f = blk.facades()[_edge(blk, *n)]
            up = float(f.u[0]) * sgn > 0                       # the wall's head rises along u
            a, b = (aisle_top(0) - 2.4, aisle_top(44.0) - 2.4) if up else (aisle_top(44.0) - 2.4, aisle_top(0) - 2.4)
            d[n] = poly([(-1, -ZF), (f.L, -ZF), (f.L, b - ZF), (-1, a - ZF)])
    keepoff = many([slab(rect(AX0 - 9, y - 2.8, AX0 + 1, y + 2.8), 0, ZF + 27.4) for y in BUTTW] + [slab(rect(AX1 - 1, y - 2.8, AX1 + 9, y + 2.8), 0, ZF + 27.4) for y in BUTTE])
    sb = ext(_P(BD_C[0] + 0.4, BD_C[1] + 0.4).translate((0, -0.2)), 0.0, 3.0).transform(SIGN_C) + ext(_P(BD_O[0] + 0.4, BD_O[1] + 0.4).translate((0, -0.2)), 0.0, 3.0).transform(SIGN_O)
    skins = [_stonework(AISLW, zs, ZA, "W1", [(-1, 0)], OFFICE.solid(0.1) + keepoff + nave, 11, ends=(1, 1)),
             _stonework(AISLE, zs, ZA, "W1", [(1, 0)], CUPOLA.solid(0.1) + keepoff + nave, 23),
             _stonework(AISLW, zs, 60.0, "W1", [(0, -1), (0, 1)], OFFICE.solid(0.1) + nave + slab(rect(0, 0, AX0 + T, 300), ZA, 99), 31, fw),
             _stonework(AISLE, zs, 60.0, "W1", [(0, -1), (0, 1)], CUPOLA.solid(0.1) + nave + slab(rect(AX1 - T, 0, 300, 300), ZA, 99) + sb, 43, fe),
             _stonework(OFFICE, zs, ZO1, "W1", [(0, -1), (-1, 0), (1, 0), (0, 1)], _prism(True, 9.0) + sb + _star_beds(), 57),
             _stonework(CUPOLA, zs, ZC1, "W1", [(0, -1), (1, 0), (0, 1), (-1, 0)], _prism(False, 3.4) + nave + _star_beds(), 71)]
    # a dressed raking band under the aisles' roof ends
    rk = []
    for blk, d, sgn in ((AISLW, fw, 1), (AISLE, fe, -1)):
        for n in ((0, -1), (0, 1)):
            f = blk.facades()[_edge(blk, *n)]
            up = float(f.u[0]) * sgn > 0
            v = lambda u, e: aisle_top(u if up else f.L - u) - e - ZF
            a, b = (T, f.L) if up else (0.0, f.L - T)
            rk.append(f.place(rise(poly([(a, v(a, 2.2)), (b, v(b, 2.2)), (b, v(b, 0.05)), (a, v(a, 0.05))]), 0.8)))
    rk = many(rk) - slab(off(OFFICE.cs, 0.05), 0, 99) - CUPOLA.solid(0.0) - nave - slab(rect(0, 0, 300, 30), 0, 99)
    m = m + (pl - _lands("W1")) + many(bt) + many(skins) + rk
    m = m - _cuts("W1") - slab(NAVEP, ZN, 99)
    m = m + _lip(OFFI, ZO1, HJ(OFFICE_JOINT) + 1.2) + _lip(CUPI, ZC1, HJ(CUPOLA_JOINT) + 1.2)
    ni = off(NAVEP, -T)
    m = m + (_lip(ni, ZN, 3.0) - box([XC - WAY, 0, 0], [XC + WAY, NY0 + 9, 99]))
    for sg, x in ((1, NX0), (-1, NX1)):                                                  # what the aisles' roofs lie on
        z = aisle_top(44.0)
        pr = poly([(0.05, z - 5.0), (-2.2, z - 2.75), (-2.2, z - 2.2 * PA - 0.05), (0.0, z - 0.05), (0.0, z - 0.5), (0.05, z - 0.5)])
        m = m + (M.extrude(pr, AY1 - AY0 - 2 * T - 0.6).transform(np.array([[sg * 1.0, 0, 0, x], [0, 0, 1.0, AY0 + T + 0.3], [0, 1.0, 0, 0]])) if sg > 0 else
                 M.extrude(pr.mirror((1.0, 0.0)), AY1 - AY0 - 2 * T - 0.6).transform(np.array([[1.0, 0, 0, x], [0, 0, 1.0, AY0 + T + 0.3], [0, 1.0, 0, 0]])))
    m = m.trim_by_plane([0, 0, 1.0], ZF)
    kit.add("WALLS-1", "Brown", m, group="walls", change=(HT, "Stone"),
            render=[("Brown", m.trim_by_plane([0, 0, -1.0], -(ZF + HT))), ("Stone", m.trim_by_plane([0, 0, 1.0], ZF + HT))])
    # ---- the nave's upper walls: the clerestory
    m = slab(NAVEP - ni, ZN, ZNW) - box([XC - WAY, 0, 0], [XC + WAY, NY0 + 9, 99])
    m = m - M.extrude(poly([(-14, 64), (14, 64), (14, 68), (0.4, 81.6), (-0.4, 81.6), (-14, 68)]), 9.0).transform(XZ(NY1 - T - 1)).translate([XC, 0, 0])
    NB = Block("n", _r(NX0, NY0, NX1, NY1), ZN, ZNW)
    m = m + (_stonework(NB, 64.0, ZNF - 1.2, "W2", [(-1, 0), (1, 0)], _star_beds(), 83, ends=(0, 0)) ^ box([0, NY0, 0], [300, NY1, 99]))
    m = m + ((_shelf(NAVEP, ZNF) - slab(NAVEP, 0, 99)) ^ box([0, NY0, 0], [300, NY1, 99]))
    m = m - _cuts("W2")
    sides = box([0, NY0 + T, 0], [300, NY1 - T, 200])
    m = m + (ledge(ni, ZNF, 2.4) ^ sides)
    for y in TRUSSES:                                                                    # guides for the trusses
        for sg in (-1, 1):
            for e in (-1, 1):
                a, b = sorted((XC + sg * (TR + 0.3), XC + sg * (TR - 1.6)))
                c, d = sorted((y + 1.5 + e * 1.65, y + 1.5 + e * 3.45))
                m = m + box([a, c, ZNF - 0.05], [b, d, ZNF + 6.0])
    kit.add("WALLS-2", "Stone", m, group="walls")
    # ---- the office's drawing room and the cupola house's upper walls
    m = slab(OFFICE.cs - OFFI, ZO2, ZOW)
    m = m + (_stonework(OFFICE, ZO2, ZOF - 1.2, "O2", [(0, -1), (-1, 0), (1, 0), (0, 1)], _prism(True, 3.6, 0.2, gy=1.0) + slab(rect(36, OY1 - 0.1, AX0 + 1, 300), 40, 50) + _star_beds(), 97) - slab(OFFICE.cs, 0, 200)) + (_shelf(OFFICE, ZOF) - slab(OFFICE.cs, 0, 200))
    m = m - _cuts("O2") + _lip(OFFI, ZOW, 1.4)
    kit.add("WALLS-office", "Stone", m, group="walls")
    m = slab(CUPOLA.cs - CUPI, ZC2, ZCW)
    m = m + (_stonework(CUPOLA, ZC2, ZCF - 1.2, "C2", [(0, -1), (1, 0), (0, 1), (-1, 0)], _star_beds(), 109) - slab(CUPOLA.cs, 0, 200)) + (_shelf(CUPOLA, ZCF) - slab(CUPOLA.cs, 0, 200))
    m = m - _cuts("C2") + ledge(CUPI, ZCW - 3.0, 2.4) + slab((off(CUPI, 0.05) - off(CUPI, -0.4)), ZCW - 3.0, ZCW - 0.8)
    kit.add("WALLS-cupola", "Stone", m, group="walls")
    for w in ("W1", "W2", "O2", "C2"):
        _place(kit, w)
    a, st, nut = F.anchor()
    for k, (n, p, z) in enumerate(STARS):
        _sign(kit, f"STAR-{k + 1}", "Iron", "Gold", a, st, _face(n, *p, z), group="inserts", key="STAR")


TRUSSES = (NY0 + T + 0.1, MY0, (MY0 + MY1) / 2 - 1.5, MY1 - 3.0, NY1 - T - 3.1)


# ================================================================== the bands
def _strip(kit, name, rl, blk, nx, ny, z, h, key, over=0.0, group="bands", pl=None):
    f = blk.facades()[_edge(blk, nx, ny)] if pl is None else pl
    L = f.L + 2 * over
    b = rect(0.0, 0.05, L, h - 0.05)
    g = cs_union([c for c, _ in rl(L, h)])
    A = f.A.copy()
    A[:, 3] = f.world(-over, z - f.zb, 0.0)
    _sign(kit, name, "Iron", "Gold", b, g ^ rect(0.4, 0.4, L - 0.4, h - 0.35), A, group=group, key=key)


def _rl_nave(L, h):
    return [(c, d) for c, d in F.rl_ladles(L, 4.6)] + [(c.translate((0.0, 4.6)), d) for c, d in F.rl_stars(L, 3.4)]


def bands(kit, keep):
    roofw = lambda m, west: m - _over_aisle(west)
    # ---- the aisles: pig ends, then an iron gutter with the roof's slope on its back
    for tag, west, y0, y1 in (("west", True, OY1 + 1.5, 999.0), ("east-front", False, 0.0, CY0 - 0.9), ("east-rear", False, CY1 + 0.9, 999.0)):
        blk = AISLW if west else AISLE
        void = rect(AX0 + T, 0, 300, 300) if west else rect(0, 0, AX1 - T, 300)
        clip = box([0, y0, 0], [300, y1, 200])
        a = F.ring(blk.cs, void, ZA, 3.0, F.rl_pigs) ^ clip
        b = F.ring(blk.cs, void, ZA + 3.0, 2.6, cap=[0.4, 0.8, 1.2, 1.6, 1.8, 1.8, 1.8, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4]) ^ clip
        kit.add("COURSE-aisle-" + tag, "Brown", a, group="bands")
        kit.add("GUTTER-aisle-" + tag, "Iron", roofw(b, west), group="bands")
    # ---- the office
    hide = _prism(True, 9.0, 0.1, gy=0.9)
    z = ZO1
    for L, rl in zip(OFFICE_JOINT["layers"], (F.rl_rivets, F.rl_billets)):
        kit.add("BAND-office-" + ("strap" if L["role"] == "Iron" else "billets"), L["role"], F.ring(OFFICE.cs, OFFI, z, L["h"], rl, base=0.2 if L["role"] == "Iron" else 0.4) - hide, group="bands")
        z += L["h"]
    for n, tag in (((0, -1), "end"), ((0, 1), "end"), ((-1, 0), "side"), ((1, 0), "side")):
        _strip(kit, "FRIEZE-office-" + {(0, -1): "front", (0, 1): "rear", (-1, 0): "west", (1, 0): "east"}[n], F.rl_tongs, OFFICE, *n, ZOF, 5.0, "FRIEZE-office-" + tag, over=1.2 if tag == "end" else 0.0)
    cr = F.ring(OFFICE.cs, OFFI, ZOW, 4.6, cap=[0.8, 1.2, 1.8, 2.2, 2.4, 2.4, 2.4, 2.2, 2.0, 2.0] + [2.0] * 13)
    kit.add("CROWN-office", "Brown", (cr - _over_office() - box([0, 0, ZOE], [99, OY0 + 2.6, 200]) - box([0, OY1 - 2.6, ZOE], [99, 99, 200])), group="bands")
    # ---- the cupola house
    kit.add("BAND-cupola-crucibles", "Iron", F.ring(CUPOLA.cs, CUPI, ZC1, 3.2, F.rl_crucibles), group="bands")
    kit.add("BAND-cupola-weathering", "Brown", F.ring(CUPOLA.cs, CUPI, ZC1 + 3.2, 1.4, cap=[1.0, 1.4, 1.6, 1.6, 1.4, 1.0, 0.6]), group="bands")
    for n, tag in (((0, -1), "end"), ((0, 1), "end"), ((-1, 0), "side"), ((1, 0), "side")):
        _strip(kit, "FRIEZE-cupola-" + {(0, -1): "front", (0, 1): "rear", (-1, 0): "west", (1, 0): "east"}[n], F.rl_flames, CUPOLA, *n, ZCF, 5.0, "FRIEZE-cupola-" + tag, over=1.2 if tag == "end" else 0.0)
    kit.add("BAND-cupola-corbels", "Brown", F.ring(CUPOLA.cs, off(CUPI, 0.2), ZCW, 2.0, _rl_corbels, base=1.0), group="bands")
    # printed top down: its rim stands 5 mm out past the lip that finds the wall
    kit.add("CROWN-cupola", "Iron", F.ring(CUPOLA.cs, off(CUPI, 0.2), ZCW + 2.0, 1.4, cap=[2.0, 2.4, 2.8, 2.8, 2.8, 2.4, 2.0]) + slab(off(CUPI, 0.05) - off(CUPI, -1.4), ZCW + 0.6, ZCE) + slab(off(CUPI, 0.3) - off(CUPI, -0.2), ZCW + 2.0, ZCE), P=print_flip(), group="bands")
    # ---- the nave: the ladles and the strap of stars, then the cope the roof lies on
    for sg, tag in ((-1, "west"), (1, "east")):
        f = Block("n", _r(NX0, NY0, NX1, NY1), ZF, ZNW)
        _strip(kit, "FRIEZE-nave-" + tag, _rl_nave, f, sg, 0, ZNF, 8.0, "FRIEZE-nave")
        c = F.ring(NAVEP, rect(NX0 + T, 0, NX1 - T, 300), ZNW, 4.0, cap=[0.6, 1.0, 1.4, 1.6, 1.8, 2.0, 2.0] + [2.0] * 13) ^ box([0 if sg < 0 else XC, NY0 + 0.1, 0], [XC if sg < 0 else 300, NY1 - 0.1, 200])
        kit.add("CROWN-nave-" + tag, "Brown", c - _over_nave(), group="bands")


def _rl_corbels(L, h):
    us = F._row(L, 3.0, 0.2)
    return [(cs_union([poly([(u - 0.8, h), (u - 0.8, 0.8), (u, 0.0), (u + 0.8, 0.8), (u + 0.8, h)]) for u in us]), 1.0)]


def _above(pts, y0, y1):
    A = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, y0], [0, 1.0, 0, 0]])
    return M.extrude(poly(pts), y1 - y0).transform(A)


def _over_aisle(west):
    """Everything over an aisle roof's underside."""
    s, x = (1, AX0) if west else (-1, AX1)
    pts = [(x - s * 20, aisle_top(-20)), (x + s * 44, aisle_top(44.0)), (x + s * 44, 300), (x - s * 20, 300)]
    return _above(pts if s > 0 else pts[::-1], 0, 300)


def _over_office():
    xm = (OX0 + OX1) / 2
    z = lambda u: ZOE + PO * (26.0 - u)
    return _above([(xm - 40, z(40)), (xm, z(0)), (xm + 40, z(40)), (xm + 40, 300), (xm - 40, 300)], -20, 200)


def _over_nave():
    z = lambda u: ZNE + PN * (42.0 - u)
    return _above([(XC - 60, z(60)), (XC, z(0)), (XC + 60, z(60)), (XC + 60, 300), (XC - 60, 300)], -20, 300)


# ================================================================== the two great gables
def _yz(y, s):
    """The frame of a gable front: s = -1 the street, 1 the yard; w = 0 on the wall face."""
    return frame([XC, y, ZF], [-s * 1.0, 0, 0], [0, 0, 1], [0, s * 1.0, 0])


def gables(kit, keep):
    ve = ZNE - ZF
    t = F.window_wheel(9.5, 8, 16)
    low = F.window_cupola(h=22.0)
    for tag, y, s, (m, a, b) in (("front", FY0, -1, F.gable_front(ve, PN)), ("rear", FY1, 1, F.gable_rear(ve, PN, WHEELV, t["cut"], low, SIDEU, SIDEV))):
        A = _yz(y, s)
        kit.add("GABLE-" + tag, "Stone", m.transform(A), P=inv34(A), group="gables", change=(3.0, "Brown"), render=[("Stone", a.transform(A)), ("Brown", b.transform(A))])
    A = _yz(FY0, -1)
    m, a, b = F.portal()
    kit.add("PORTAL", "Iron", m.transform(A), P=inv34(A), group="doors", change=(2.8, "Gold"), render=[("Iron", a.transform(A)), ("Gold", b.transform(A))])
    kit.add("PORTAL-glass", "Orange", ext(F.fan_glass(), -0.8, 0.0).transform(A), P=inv34(A), group="doors")
    for sg, tag in ((-1, "west"), (1, "east")):
        m, a, b = F.big_leaf(wicket=sg > 0, left=sg < 0)
        B = _mul(A, F.leaf_frame(sg))
        kit.add("LEAF-" + tag, "Blue", m.transform(B), P=inv34(B), group="doors", change=(2.4, "Iron"), render=[("Blue", a.transform(B)), ("Iron", b.transform(B))])
    m, a, b = F.doors_rear()
    B = _yz(NY1, 1)
    kit.add("DOORS-yard", "Blue", m.transform(B), P=inv34(B), group="doors", change=(2.4, "Iron"), render=[("Blue", a.transform(B)), ("Iron", b.transform(B))])
    cs, gold = F.scales_iron()
    B = _yz(FY1, 1)
    B[:, 3] = B[:, 3] + B[:, 1] * WHEELV
    _sign(kit, "IRONWORK-yard", "Iron", "Gold", cs, gold, B, group="doors")
    _place(kit, "F", group="doors")


def _mul(A, B):
    R, S = np.vstack([A, [0, 0, 0, 1]]), np.vstack([B, [0, 0, 0, 1]])
    return (R @ S)[:3]


# ================================================================== the roofs
def _slope(x, z, p, s, y=0.0):
    """A roof slope's frame: v up the slope from the eave line (x, z), rising towards +x (s = 1) or -x."""
    c = 1 / math.hypot(1.0, p)
    return frame([x, y, z], [0, -s * 1.0, 0], [s * c, 0, p * c], [-s * p * c, 0, c])


def roofs(kit, keep):
    # ---- the aisles
    ca = math.hypot(1.0, PA)
    for tag, s, x in (("west", 1, AX0), ("east", -1, AX1)):
        d0, d1 = -2.6, 43.85
        A = _slope(x, ZAE, PA, s)
        cs = rect(min(-s * (AY0 - 1.3), -s * (AY1 + 1.3)), d0 * ca, max(-s * (AY0 - 1.3), -s * (AY1 + 1.3)), d1 * ca)
        gone = rect(0, 0, OX1 + 0.15, OY1 + 0.15) + rect(0, 0, AX0 + 0.2, OY1 + 1.5) if s > 0 else rect(CX0 - 0.95, CY0 - 0.95, 300, CY1 + 0.95) + rect(AX1 - 0.2, CY0 - 1.5, 300, CY1 + 1.5)
        m = F.plates(cs, u0=9.0).transform(A) - slab(gone, 0, 99)            # it drops in past the cupola house's stones
        kit.add("ROOF-aisle-" + tag, "Gray", m, P=inv34(A), group="roof")
    # ---- the nave: trusses, two slopes of slate, the ventilator
    ze = ZNE + PN * (42.0 - TR) - ZNF - 0.1
    for k, y in enumerate(TRUSSES):
        end = k in (0, len(TRUSSES) - 1)
        A = frame([XC, y + 3.0, ZNF], [1, 0, 0], [0, 0, 1], [0, -1, 0])
        kit.add(f"TRUSS-{k + 1}", "Walnut", F.truss(ze, PN, 1.6 if end else 12.6, TR).transform(A), P=inv34(A), key="TRUSS-end" if end else "TRUSS-middle", group="roof")
    zflat = ZNF + ze + PN * (TR - 12.6)
    c = math.hypot(1.0, PN)
    hole = box([XC - 12.75, MY0 - 0.8, 90], [XC + 12.75, MY1 + 0.8, 200])
    for tag, s, x in (("west", 1, NX0), ("east", -1, NX1)):
        A = _slope(x, ZNE, PN, s)
        cs = rect(min(-s * (NY0 + 0.25), -s * (NY1 - 0.25)), -6.6 * c, max(-s * (NY0 + 0.25), -s * (NY1 - 0.25)), 46.0 * c)
        m = F.slates(cs, -6.6 * c, 42.0 * c, seed=3 if s > 0 else 4).transform(A)
        m = m.trim_by_plane([-s * 1.0, 0, 0], -s * XC + 0.05) - hole
        kit.add("ROOF-nave-" + tag, "Gray", m, P=inv34(A), group="roof")
    L = MY1 - MY0
    mo = F.monitor(L).translate([XC, MY0, zflat])
    kit.add("VENTILATOR", "Iron", mo, group="roof")
    kit.add("VENTILATOR-roof", "Gray", F.tent(L).translate([XC, MY0, zflat + 12.4]), group="roof")
    # ---- the office: two stone gables on the crown, slates, an iron verge at each end, the chimney
    xm = (OX0 + OX1) / 2
    co = math.hypot(1.0, PO)
    for k, (tag, y, s) in enumerate((("front", OY0, -1), ("rear", OY1, 1))):
        A = frame([xm, y, ZOE], [-s * 1.0, 0, 0], [0, 0, 1], [0, s * 1.0, 0])
        o = next(q for q in OPENINGS if q.wall == "G" and q.name.endswith(str(k + 1)))
        cut, land = (o.spec[n].translate((0.0, GV)) for n in ("cut", "landing"))
        cs = poly([(-25.9, 0), (25.9, 0), (25.9, 0.05), (0, 0.05 + PO * 25.9), (-25.9, 0.05)])
        rb = cs - cs.translate((0.0, -2.6))
        m = ext(cs - cut, -2.4, 0.0) + F.stone(cs - off(land, 0.3) - off(rb, 0.3), 0.0, 121 + k) + ext(rb - off(land, 0.3), -0.05, 0.8)
        kit.add("GABLE-office-" + tag, "Stone", m.transform(A), P=inv34(A), group="roof")
        V = frame([xm, y + s * 3.4, ZOE + PO * 26.0], [-s * 1.0, 0, 0], [0, 0, 1], [0, s * 1.0, 0])
        vc, vg = F.verge(26.0, PO, 3.4)
        _sign(kit, "VERGE-office-" + tag, "Iron", "Gold", vc, vg, V, group="roof", key="VERGE-office")
    _place(kit, "G", group="roof")
    ch = F.office_stack().translate([xm, 66.0, ZOE + PO * 26.0 - 4.4])
    skin = [(xm - 40, ZOE + PO * (26.0 - 40) + 2.4 * co), (xm, ZOE + PO * 26.0 + 2.4 * co), (xm + 40, ZOE + PO * (26.0 - 40) + 2.4 * co), (xm + 40, 0), (xm - 40, 0)]
    ch = ch - _above(skin[::-1], 0, 200)
    kit.add("CHIMNEY-office", "Stone", ch, P=print_flip(), group="roof")
    for tag, s, x in (("west", 1, OX0), ("east", -1, OX1)):
        A = _slope(x, ZOE, PO, s)
        cs = rect(min(-s * (OY0 - 3.4), -s * (OY1 + 3.4)), -3.4 * co, max(-s * (OY0 - 3.4), -s * (OY1 + 3.4)), 30.0 * co)
        m = F.slates(cs, -3.4 * co, 26.0 * co, seed=8 if s > 0 else 9, big=6.4, small=3.8).transform(A).trim_by_plane([-s * 1.0, 0, 0], -s * xm + 0.05)
        kit.add("ROOF-office-" + tag, "Gray", m, P=inv34(A), group="roof")
    # ---- the cupola house: a plated deck inside the parapet, the two stacks in their collars
    d = off(CUPI, -0.55)
    z = ZCW - 3.0
    t = slab(d, z, z + 2.0) + slab(cs_union([rect(x - 0.6, 0, x + 0.6, 300) for x in np.arange(CX0 + 8.6, CX1 - 4, 8.7)]) ^ d, z + 1.99, z + 2.4)
    for k, y in enumerate(STACKS):
        col = circle(((CX0 + CX1) / 2, y), 9.9, 48)
        t = t + slab(col, z + 1.99, z + 3.2) - slab(circle(((CX0 + CX1) / 2, y), 8.4, 64), z + 1.0, z + 9)
        kit.add(f"STACK-{k + 1}", "Iron", F.cupola_stack(56.0).translate([(CX0 + CX1) / 2, y, z + 1.0]), key="STACK", group="roof").foot = peel_foot
    kit.add("ROOF-cupola", "Gray", t, group="roof")


STACKS = (CY0 + 13.4, CY1 - 13.4)


# ================================================================== signs
def signs(kit, keep):
    for name, word, (w, h), A in (("SIGN-office", "OFFICE", BD_O, SIGN_O), ("SIGN-castings", "CASTINGS", BD_C, SIGN_C)):
        b = _P(w, h)
        for sg in (-1, 1):
            b = b - circle((sg * w / 2, h), 1.3, 20) - circle((sg * w / 2, 0), 1.3, 20)
        cap = h - 2.2
        tx = F.text(word, cap, k=0.74, s=0.8, gap=0.9)
        _sign(kit, name, "Iron", "Gold", b, (tx.translate((0.0, 1.1))) + (b - off(b, -0.5)), A)


# ================================================================== the yard
def yard(kit, keep):
    def two(name, lo, hi, c1, c2, h, T_, P=None, key=None):
        m = lo + hi
        a, b = m.trim_by_plane([0, 0, -1.0], -h), m.trim_by_plane([0, 0, 1.0], h)
        kit.add(name, c1, m.transform(T_), P=inv34(T_) if P is None else P, key=key, group="extras", change=(h, c2), render=[(c1, a.transform(T_)), (c2, b.transform(T_))])
    at = lambda x, y, r=0.0, z=ZF: frame([x, y, z], [math.cos(math.radians(r)), math.sin(math.radians(r)), 0], [-math.sin(math.radians(r)), math.cos(math.radians(r)), 0], [0, 0, 1])
    # the jib crane, standing in its stone block
    cs, iron = (c.mirror((1.0, 0.0)) for c in F.crane())                                    # its irons to the street side
    a = math.radians(CRANE[2] + 180.0)
    B = frame([CRANE[0], CRANE[1], ZF + 5.4], [math.cos(a), math.sin(a), 0], [0, 0, 1], [math.sin(a), -math.cos(a), 0])
    B[:, 3] = B[:, 3] - B[:, 2] * 2.4
    m = ext(cs, 0.0, 4.0)
    up = ext(iron ^ cs, 3.99, 4.8)
    kit.add("CRANE", "Walnut", (m + up).transform(B), P=inv34(B), group="extras", change=(4.0, "Iron"), render=[("Walnut", m.transform(B)), ("Iron", ((m + up) ^ ext(rect(-99, -99, 99, 99), 4.0, 9)).transform(B))])
    ped = M.hull_points([(x * q, y * q2, z) for x in (-1, 1) for y in (-1, 1) for q, q2, z in ((12.4, 7.2, 0.0), (12.4, 7.2, 5.0), (11.4, 6.2, 6.8))])
    ped = ped - box([-20, -9, 2.4], [20, -6.8, 2.8]) - box([-20, 6.8, 2.4], [20, 9, 2.8])
    ped = ped.rotate([0, 0, CRANE[2]]).translate([CRANE[0], CRANE[1], ZF])
    sock = ext(rect(-3.15, -5.0, 3.15, 2.0) + rect(-9.75, -0.1, 9.75, 2.0), -0.15, 4.95).transform(B)
    kit.add("CRANE-block", "Stone", ped - sock, group="extras")
    for k, (n, x, y, r) in enumerate(FLASKS):
        kit.add(f"FLASKS-{k + 1}", "Iron", F.flask_stack(n, seed=k).rotate([0, 0, r]).translate([x, y, ZF]), group="extras")
    bx, by = BINS
    b = F.bins()
    kit.add("BINS", "Walnut", b.rotate([0, 0, 180]).translate([bx + 28.0, by + 66.0, ZF]) if False else b.translate([bx, by, ZF]), group="extras")
    for k, (nm, col, h) in enumerate((("pigs", "Iron", F.pig_pile(24.2, 18.6)), ("coke", "Black", F.heap(24.2, 18.6, 7.0, 3, 2.4)), ("sand", "Stone", F.heap(24.2, 18.6, 8.0, 5)))):
        kit.add("HEAP-" + nm, col, h.translate([bx + 2.2 + 12.1, by + (11.5, 33.0, 54.5)[k], ZF + 1.2]), group="extras")
    # skids of castings
    for nm, x, y, r, (w, d), items in SKIDS:
        c = rect(-w / 2, -d / 2, w / 2, d / 2)
        lo = F.pallet(c)
        hi = many([_CAST[k]().rotate([0, 0, q]).translate([u, v, 1.8]) for k, u, v, q in items])
        two("SKID-" + nm, lo, hi, "Walnut", "Iron" if nm != "brass" else "Gold", 2.0, at(x, y, r))
    # the skip hoist: two trestle sides and the deck across them
    run, up_ = HOIST["run"], HOIST["rise"]
    y1 = CY1 + 2.4
    side = ext(F.incline_side(run, up_), 0.0, 2.6)
    for k, s in enumerate((-1, 1)):
        B = frame([XHOIST + s * 3.6 + 1.3, y1 + run, ZF], [0, -1, 0], [0, 0, 1], [-1, 0, 0])
        kit.add("HOIST-side-" + ("west", "east")[k], "Walnut", side.transform(B), P=inv34(B), key="HOIST-side", group="extras")
    L = math.hypot(run, up_)
    a = math.atan2(up_, run)
    B = frame([XHOIST, y1 + run, ZF], [0, -math.cos(a), math.sin(a)], [1, 0, 0], [0, math.sin(a), math.cos(a)])
    two("HOIST-deck", *F.incline_deck(L), "Walnut", "Iron", 2.0, B)


_CAST = {"bell": F.bell, "wheel": F.flywheel, "gear": F.spur, "gear2": lambda: F.spur(4.6, 3.2, 14), "column": F.column_casting, "pulley": F.step_pulley,
         "ring": lambda: M.revolve(poly([(4.2, 0), (6.2, 0), (6.2, 1.6), (5.6, 2.4), (4.8, 2.4), (4.2, 1.6)]), 40)}
CRANE = (22.0, 148.0, 120.0)                          # its foot, and which way the jib swings
FLASKS = [(4, 11.0, 98.5, 0.0), (3, 26.5, 99.0, 90.0), (2, 10.0, 113.5, 90.0), (3, 27.5, 114.5, 0.0)]
BINS = (5.0, 172.0)
SKIDS = [("castings", 194.0, 21.0, 0.0, (36.0, 17.0), [("pulley", -11.6, 2.0, 0), ("wheel", 3.6, 0.6, 0), ("column", -17.0, -5.6, 0), ("gear2", 14.0, 3.0, 0)]),
         ("columns", 226.0, 96.0, 90.0, (26.0, 12.0), [("column", -10.0, -3.2, 0), ("column", -10.0, 3.0, 0)]),
         ("brass", 71.4, 22.6, 0.0, (25.0, 14.0), [("bell", -5.8, 0.4, 0), ("gear", 5.8, 0.0, 0)])]
HOIST = dict(run=71.0, rise=64.0)


# ================================================================== the ground
GX0, GX1, GY0, GY1 = 1.0, 236.0, 2.0, 246.0
TRACK = rect(XC - 27.0, -9.0, XC + 27.0, 227.6)      # open for the owner's own track


def base(kit, keep):
    land = rect(GX0, GY0, GX1, GY1) - TRACK
    cells = [off(OFFICE.cs, -T), off(CUPOLA.cs, -T), (rect(AX0 + T, AY0 + T, NX0, AY1 - T) - OFFICE.cs), (rect(NX1, AY0 + T, AX1 - T, AY1 - T) - CUPOLA.cs)]
    cells = [c for q in cells for c in q.decompose()]
    holes = cs_union([off(c, -7.0) for c in cells])
    pl = land - holes
    m = slab(off(pl, -0.4), 0.0, 0.4) + slab(pl, 0.39, ZF)
    # setts in the forecourt, cinders and flags behind
    out = land - off(GP, 1.2) - rect(XC - 40, NY0 - 20, XC + 40, NY0 + 3)
    rng = np.random.default_rng(1717)
    j = []
    court = rect(GX0, GY0, GX1, 60.0)
    v = GY0 + 1.0
    i = 0
    while v < 60.0:
        j.append(rect(0, v - 0.2, 300, v + 0.2))
        j += [rect(x - 0.2, v, x + 0.2, v + 4.4) for x in np.arange(GX0 + (3.0 if i % 2 else 0.0) + 3.0, GX1, 6.0)]
        v += 4.4
        i += 1
    j = cs_union(j) ^ court
    flags = []
    for y in np.arange(60.0, GY1, 13.0):
        flags.append(rect(0, y - 0.25, 300, y + 0.25))
        flags += [rect(x - 0.25, y, x + 0.25, y + 13.0) for x in np.arange(GX0 + rng.uniform(4, 9), GX1, 15.0)]
    m = m - slab((j + (cs_union(flags) - court)) ^ off(out, -1.0), ZF - 0.4, ZF + 1)
    # lips inside the walls
    lips = many([slab(off(c, -0.2) - off(c, -1.6), ZF - 0.01, ZF + 1.2) for c in cells])
    clr = [ext(rect(o.spec["cut"].bounds()[0] - 1.0, -9, o.spec["cut"].bounds()[2] + 1.0, 9), -12.0, 3.0).transform(o.local_frame()) for o in OPENINGS if o.block.z0 + o.v0 < 10 and o.wall == "W1"]
    ny = slab(cs_union([rect(NX0, NY0 + BAY * k - 1.0 if k else 0, NX0 + 9, 300) for k in ()] + [rect(0, 0, 0.01, 0.01)]), 0, 1)
    m = m + ((lips - many(clr)) ^ slab(pl, 0, 9))
    # slots for the great doors' feet and the hoist's
    A = _yz(FY0, -1)
    for sg in (-1, 1):
        a, b = (2.7, F.LW - 0.7) if sg > 0 else (0.7, F.LW - 2.7)
        m = m - box([a, -1.2, -0.15], [b, 1.0, F.LT + 0.15]).transform(_mul(A, F.leaf_frame(sg)))
    run = HOIST["run"]
    for s in (-1, 1):
        for u in (run * 0.3, run - 8.0):
            y = CY1 + 2.4 + run - u
            m = m - box([XHOIST + s * 3.6 - 1.45, y - 4.2, ZF - 1.4], [XHOIST + s * 3.6 + 1.45, y + 4.2, ZF + 1])
    # beds for what stands in the yard, so its place is plain
    for x, y, w, d, r in YARDBEDS:
        m = m - slab(rect(-w / 2, -d / 2, w / 2, d / 2).rotate(r).translate((x, y)), ZF - 0.41, ZF + 1) + slab(rect(-w / 2, -d / 2, w / 2, d / 2).rotate(r).translate((x, y)) ^ pl, ZF - 1.0, ZF - 0.4)
    # two halves, dovetailed behind the building
    XJ = XC
    w, e = m ^ box([-9, -9, -1], [XJ - 0.05, 300, 20]), m ^ box([XJ + 0.05, -9, -1], [400, 300, 20])
    dv = poly([(XJ - 0.2, 236.0), (XJ + 6.0, 233.6), (XJ + 6.0, 243.0), (XJ - 0.2, 240.6)])
    kit.add("BASE-west", "Gray", w + slab(dv, 0.0, ZF), group="foundation")
    kit.add("BASE-east", "Gray", e - slab(off(dv, 0.12), -1, 20), group="foundation")


YARDBEDS = []

SECTIONS = (walls, bands, gables, roofs, signs, yard, base)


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
    OUT = os.path.join(HERE, "..", "..", "out", "harkness")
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
    kit.render_npz(os.path.join(OUT, "harkness.npz"))
    if "parts" in sys.argv:                          # the parts, the plates and their list, unsliced
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
        slice_check(os.path.join(OUT, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
