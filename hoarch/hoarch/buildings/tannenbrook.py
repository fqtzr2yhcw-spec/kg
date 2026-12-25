"""The Tannenbrook Brewery: an original HO-scale (1:87.1) tower brewery, after the American tower
breweries of the 1880s (HAER MD-25); building 116, the first of the city and factory batch.

An industry that climbs. The brewhouse is a tall brick block with three wooden towers on its
roof, the malt tower in the middle breaking forward and rising highest under a louvred
lantern; beside it stands the stock house for the lagering beer, lower and nearly windowless
behind blind arches, a stepped gable to the street, a louvred cooling house on its roof and a
dock with a canopy along the track; the boiler house and its stack close a paved yard behind.

The model builds as two modules, the brewhouse and the stock house, that glue together on a
flat face. Every storey is one part: pressed brick with a dog-tooth course every sixth row on
a rock-cut stone foot, the towers in matched boards. The great arched window ties the second
and third storeys together. No two levels share a cornice: the brewer's plants and tools and
the fir trees and the brook of the name run round them in stacked rings of their own colours.

usage: python3 -m hoarch.buildings.tannenbrook [check] [export]
"""
# The front faces -y, the track is east (+x), and the two modules meet at x = 158.
import json
import math
import os
import sys
import time

import numpy as np
from manifold3d import JoinType, Manifold as M

from hoarch.core import box, circle, cs_union, frame, inv34, offset, poly, rect, slab, union
from hoarch import citybatch as T, cornice as CO, openings as O
from hoarch.kit import Kit, print_flip
from hoarch.ornament import chamfer_box, ext
from hoarch.shell import Block, Opening, _corbel, foundation, lip_keep, lip_ring, stacked_shells, wall_shell
from hoarch.storefront import text_cs

NAME = "The Tannenbrook Brewery"
COLORS = {"Brick": "#BB3D43", "Stone": "#E8DBB7", "Green": "#3F8E43", "Iron": "#43403D", "Gold": "#E4BD68", "Granite": "#8C8D8F",
          "Walnut": "#4F3F24", "Windows_Doors": "#E8DBB7", "Windows_Leaves": "#3F8E43"}
RENDER_MAT = {"Brick": "brick", "Stone": "stone", "Green": "green", "Iron": "iron", "Gold": "gold", "Granite": "granite", "Walnut": "wood",
              "Windows_Doors": "stone", "Windows_Leaves": "green", "Sash": "stone", "Glass": "glass"}
PALETTE = {"brick": ["#BB3D43", 0.85, 0.0], "stone": ["#E8DBB7", 0.8, 0.0], "green": ["#3F8E43", 0.6, 0.0], "iron": ["#43403D", 0.45, 0.35],
           "gold": ["#E4BD68", 0.4, 0.35], "granite": ["#8C8D8F", 0.85, 0.0], "wood": ["#4F3F24", 0.75, 0.0]}
VIEWS = {"hero": [-32, 11, 70, 0.66, [6, 0, -4]], "front": [0, 5, 85, 0.62, [0, 0, 0]], "rear": [150, 16, 70, 0.72, [0, 0, -4]],
         "track": [50, 11, 70, 0.70, [0, 0, -6]], "closeup": [-14, 3, 85, None, [80, 13, 74], 430],
         "towers": [-26, 12, 85, None, [83, 30, 250], 440], "dock": [40, 9, 85, None, [238, 96, 40], 380], "yard": [160, 26, 85, None, [120, 160, 50], 420]}

J3_ = JoinType.Miter
LEDGE = 1.4
Tw = 3.0
J1 = dict(pitch=9.0, margin=1.0, layers=[
    dict(kind="frieze", h=4.4, b=1.2, orn="tbfirs", role="Green"),
    dict(kind="crown", h=2.4, b=1.2, P=3.6, orn="ogee_fillet", role="Stone")])
J2 = dict(pitch=9.0, margin=1.0, layers=[
    dict(kind="frieze", h=4.4, b=1.2, orn="tbbine", role="Brick"),
    dict(kind="crown", h=2.4, b=1.2, P=3.2, orn="cavetto", role="Stone")])
J3 = dict(pitch=9.0, margin=1.0, layers=[
    dict(kind="course", h=2.4, b=1.2, orn="tbstep", role="Brick"),
    dict(kind="course", h=2.0, b=1.4, orn="tbmalt", role="Stone"),
    dict(kind="crown", h=2.4, b=1.4, P=3.6, orn="torus", role="Stone")])
EAVE = dict(pitch=7.2, margin=2.4, layers=[
    dict(kind="frieze", h=5.6, b=1.2, orn="tbbarley", role="Gold"),
    dict(kind="course", h=2.6, b=1.6, orn="tbhops", role="Green"),
    dict(kind="bed", h=2.4, b=1.6, P=5.4, role="Stone", brackets=dict(style="tbstave", t=1.6, h=6.6)),
    dict(kind="crown", h=2.4, b=1.6, P=6.6, orn="cyma", role="Green")])
STOCKJOINT = dict(pitch=9.0, margin=1.0, layers=[
    dict(kind="frieze", h=4.4, b=1.2, orn="tbshovels", role="Stone"),
    dict(kind="crown", h=2.4, b=1.2, P=3.2, orn="reverse", role="Green")])
STOCKEAVE = dict(pitch=6.0, margin=2.0, layers=[
    dict(kind="frieze", h=4.6, b=1.2, orn="tbicicle", role="Brick"),
    dict(kind="bed", h=2.4, b=1.4, P=4.2, role="Stone", brackets=dict(style="tbscoop", t=1.6, h=2.6)),
    dict(kind="crown", h=3.0, b=1.4, P=5.4, orn="ovolo", role="Stone")])
TOWEREAVE = dict(pitch=6.0, margin=2.0, layers=[
    dict(kind="course", h=2.8, b=1.2, orn="tbbrook", role="Stone"),
    dict(kind="bed", h=2.0, b=1.4, P=3.4, role="Stone", brackets=dict(style="tbscoop", t=1.6, h=2.4)),
    dict(kind="crown", h=2.4, b=1.4, P=4.2, orn="cyma", role="Green")])
MALTJOINT = dict(pitch=9.0, margin=1.0, layers=[
    dict(kind="course", h=2.8, b=1.2, orn="tbbraid", role="Gold"),
    dict(kind="crown", h=2.4, b=1.2, P=3.0, orn="bevel", role="Stone")])
MALTEAVE = dict(pitch=6.6, margin=2.2, layers=[
    dict(kind="frieze", h=5.0, b=1.2, orn="tbdrops", role="Gold"),
    dict(kind="bed", h=2.4, b=1.4, P=5.0, role="Stone", brackets=dict(style="tbstave", t=1.6, h=5.4)),
    dict(kind="crown", h=2.6, b=1.4, P=6.0, orn="cyma", role="Green")])


def _q(z):
    return round(z / 0.2) * 0.2


RJ = _q(LEDGE + 0.4 + CO.band_height(J1))
assert all(abs(CO.band_height(j) - CO.band_height(J1)) < 1e-6 for j in (J2, J3, STOCKJOINT))
RJM = _q(LEDGE + 0.4 + CO.band_height(MALTJOINT))
ZF, ZS = 4.0, 8.0                                   # the footing's top; the stone foot's height above it
Z1 = 46.0
ZU1 = _q(Z1 + RJ)
S2 = _q(ZU1 + 30.0)
ZU2 = _q(S2 + RJ)
S3 = _q(ZU2 + 30.0)
ZU3 = _q(S3 + RJ)
ZE = _q(ZU3 + 28.4)
ZW = _q(ZE + CO.band_height(EAVE))
DECK = 2.4                                          # the roof trays (the change of filament on their top)
ZD = _q(ZW + DECK)
# the brewhouse, the malt tower's bay, the boiler house, the stock house
X0, X1, Y0, Y1 = 8.0, 158.0, 22.0, 116.0
T0, T1, TY, TB = 59.0, 107.0, 13.0, 63.0
BX1, BY1 = 100.0, 190.0
SX0, SX1, SY0, SY1 = 158.0, 238.0, 30.0, 206.0
SE = 110.4
SW = _q(SE + CO.band_height(STOCKEAVE))
SD = _q(SW + DECK)
YC = Y1 + 4.4                                       # the stock house's west wall is bare (glued) up to here
# the towers
ZT = _q(ZD + 24.6)
ZTW = _q(ZT + CO.band_height(TOWEREAVE))
ZM1 = _q(ZD + 24.6)
ZMU = _q(ZM1 + RJM)
ZM = _q(ZMU + 25.2)
ZMW = _q(ZM + CO.band_height(MALTEAVE))


def _r(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


BREW = Block("brewhouse", _r(X0, Y0, X1, Y1), ZF, ZW)
BAY = Block("bay", _r(T0, TY, T1, Y0 + 18.0), ZF, ZW)
BOIL = Block("boilerhouse", _r(X0, Y1 - Tw, BX1, BY1), ZF, Z1)
STOCK = Block("stockhouse", _r(SX0, SY0, SX1, SY1), ZF, SW)
TWL = Block("tower-left", _r(X0 + 1, Y0 + 1, X0 + 43, Y0 + 43), ZD, ZTW)
TWR = Block("tower-right", _r(X1 - 43, Y0 + 1, X1 - 1, Y0 + 43), ZD, ZTW)
MALT = Block("tower-malt", _r(T0, TY, T1, TB), ZD, ZMW)
BLOCKS = [BREW, BAY, BOIL, STOCK, TWL, TWR, MALT]
XM = (T0 + T1) / 2                                  # the malt tower's axis
LC, RC = XM - 49.0, XM + 49.0                       # the window pairs' axes on the front and the back
YS = (40.0, 69.0, 98.0)                             # the single windows' axes on the sides
XS = (29.0, 65.0, 101.0, 137.0)                     # and across the back
BAYS = [SY0 + 15.4 + 24.2 * k for k in range(7)]    # the stock house's bays along the track
FB = (15.5, 40.0, 64.5)                             # and across its front and back
BL_V0, BL_V1, BL_HW = 60.6 - ZF, 104.6 - ZF, 8.6    # the blind arches
DOCK_Z = 13.4
LDOCK = 158.2                                       # the dock and its canopy


def _ops():
    out = {}

    def add(key, blk, pt, z, sp, name, kind="window"):
        e, u = blk.locate(*pt)
        o = Opening(blk, e, u, z - blk.z0, sp, name, kind)
        o.fam = name.split(":")[0]
        o.name = name.replace(":", "-")
        out.setdefault(key, []).append(o)
    # pairs on the front, single lights on the sides and back: no wall more than half window
    mash, kettle, malt, hop = (fn(pitch=16.2) for fn in (T.window_tbmash, T.window_tbkettle, T.window_tbmalt, T.window_tbhop))
    one, kettle1, malt1, hop1 = T.window_tbmash(n=1), T.window_tbkettle(n=1), T.window_tbmalt(w=9.2, n=1, pitch=12.8), T.window_tbhop(w=9.2, n=1)
    hop3 = T.window_tbhop(w=8.0, h=18.6, n=3, pitch=12.8)
    z2, z3, z4 = ZU1 + 5.2, ZU2 + 4.4, ZU3 + 4.4
    for tag, x in (("L", LC), ("R", RC)):
        add("brew", BREW, (x, Y0), 16.0, mash, f"MASH:F{tag}")
        add("brew", BREW, (x, Y0), z2, kettle, f"KETTLE:F{tag}")
        add("brew", BREW, (x, Y0), z3, malt, f"MALT:F{tag}")
        add("brew", BREW, (x, Y0), z4, hop, f"HOP:F{tag}")
    for i, y in enumerate(YS):
        add("brew", BREW, (X0, y), 16.0, one, f"MASH1:W{i}")
        add("brew", BREW, (X0, y), z2, kettle1, f"KETTLE1:W{i}")
        add("brew", BREW, (X0, y), z3, malt1, f"MALT1:W{i}")
        add("brew", BREW, (X0, y), z4, hop1, f"HOP1:W{i}")
        add("brew", BREW, (X1, y), z4, hop1, f"HOP1:E{i}")
    for i, x in enumerate(XS):
        if x > BX1:
            add("brew", BREW, (x, Y1), z2, kettle1, f"KETTLE1:B{i}")
        add("brew", BREW, (x, Y1), z3, malt1, f"MALT1:B{i}")
        add("brew", BREW, (x, Y1), z4, hop1, f"HOP1:B{i}")
    add("brew", BREW, (XS[3], Y1), ZF, T.door_tbice(12.0, 24.0, 1), "DOOR-yard:B", "door")
    add("brew", BAY, (XM, TY), ZF, T.door_tbwagon(), "DOOR-wagon:F", "door")
    add("brew", BAY, (XM, TY), ZU1 + 4.4, T.window_tbgreat(), "GREAT:F")
    add("brew", BAY, (XM, TY), z4, hop3, "HOP3:F")
    # the boiler house
    slim = T.window_tbmash(w=7.0, n=1)
    for i, y in enumerate((132.0, 153.0, 174.0)):
        add("boil", BOIL, (X0, y), 16.0, slim, f"MASHB:W{i}")
    for i, y in enumerate((162.5, 177.5)):
        add("boil", BOIL, (BX1, y), 16.0, slim, f"MASHB:E{i}")
    xb = (X0 + BX1) / 2
    add("boil", BOIL, (xb, BY1), ZF, T.door_tbice(18.0, 28.0), "DOOR-boiler:B", "door")
    for i, x in enumerate((xb - 29.0, xb + 29.0)):
        add("boil", BOIL, (x, BY1), 16.0, one, f"MASH1:B{i}")
    add("boil", BOIL, (xb, BY1), 48.4, T.window_tbeye(), "EYE:B")
    # the stock house
    loop, cell, cell14 = T.window_tbloop(w=6.8), T.window_tbcellar(w=8.2), T.window_tbcellar(w=7.4, h=14.0)
    zl = 82.6
    for i, u in enumerate(FB):
        add("stock", STOCK, (SX0 + u, SY0), zl, loop, f"LOOP:F{i}")
        add("stock", STOCK, (SX0 + u, SY1), zl, loop, f"LOOP:B{i}")
    for i, y in enumerate(BAYS):
        add("stock", STOCK, (SX1, y), zl, loop, f"LOOP:E{i}")
        if i >= 4:
            add("stock", STOCK, (SX0, y), zl, loop, f"LOOP:W{i}")
    add("stock", STOCK, (SX0 + FB[1], SY0), ZF, T.door_tbice(18.0, 28.0), "DOOR-boiler:F", "door")
    for i in (0, 2):
        add("stock", STOCK, (SX0 + FB[i], SY0), 18.0, cell, f"CELLAR:F{i}")
        add("stock", STOCK, (SX0 + FB[i], SY1), 20.0, cell14, f"CELLAR14:B{i}")
    dd = T.door_tbice(15.0, 25.0)
    for i, y in enumerate(BAYS):
        if i % 2:
            add("stock", STOCK, (SX1, y), DOCK_Z, dd, f"DOOR-dock:E{i}", "door")
        else:
            add("stock", STOCK, (SX1, y), 21.0, cell14, f"CELLAR14:E{i}")
    add("stock", STOCK, (SX0, BAYS[6] - 4.0), ZF, dd, "DOOR-dock:W", "door")
    add("stock", STOCK, (SX0, BAYS[4]), 20.0, cell14, "CELLAR14:W")
    # the towers
    tw, tw3, loft = T.window_tbtower(), T.window_tbtower(n=3, pitch=13.4), T.window_tbloft()
    zt = ZD + 4.0
    for tag, b, side in (("L", TWL, -1), ("R", TWR, 1)):
        xc, yc = (b.pts[0][0] + b.pts[1][0]) / 2, (b.pts[1][1] + b.pts[2][1]) / 2
        xs = b.pts[0][0] if side < 0 else b.pts[1][0]
        add("tw" + tag, b, (xc, b.pts[0][1]), zt, tw, f"TOWER:{tag}F")
        add("tw" + tag, b, (xs, yc), zt, tw, f"TOWER:{tag}S")
        add("tw" + tag, b, (xc, b.pts[2][1]), zt, tw, f"TOWER:{tag}B")
    add("malt", MALT, (XM, TY), zt, tw3, "TOWER3:F")
    add("malt", MALT, (XM, TB), zt, tw3, "TOWER3:B")
    ym = (TY + TB) / 2
    for tag, pt in (("F", (XM, TY)), ("B", (XM, TB)), ("W", (T0, ym)), ("E", (T1, ym))):
        add("malt", MALT, pt, ZMU + 4.0, loft, f"LOFT:{tag}")
    return out


OPS = _ops()
OPENINGS = [o for v in OPS.values() for o in v]
PIER = 6.4


def _edge(f, b):
    P = b.pts
    return next(i for i in range(len(P)) if np.allclose(P[i], f.p0))


def _brick_storeys(reg, L, zones, foot, piers, seed=0):
    """Brick over a facade storey by storey (the courses start afresh on every ring), the stone
    foot under it, a pier at each end named in ``piers`` = (width at the start, at the end)."""
    out = []
    full = reg
    for i, (v0, v1) in enumerate(zones):
        r = reg ^ rect(-9, v0, L + 9, v1)
        if r.is_empty():
            continue
        base = v0
        if i == 0 and foot:
            out.append(T.watertable_tb(r, ZS, seed=seed))
            r = r - rect(-9, -9, L + 9, ZS)
            base = ZS
        ends = []
        if piers[0]:
            ends.append((0.0, piers[0], 0.8, 0.0))
        if piers[1]:
            ends.append((L - piers[1], L, 0.0, 0.8))
        for a, b, e0, e1 in ends:
            out.append(T.pier_tb(a, b, base, v1, datum=base, e0=e0, e1=e1))
            if base > v0:                             # the pier's own stone foot
                ua, ub = a - (1.4 if e0 else 0.0), b + (1.4 if e1 else 0.6) + (0.6 if e0 else 0.0)
                vm = (v0 + ZS) / 2
                out.append(box([ua, v0, -0.05], [ub, ZS, 0.95]))
                out.append(chamfer_box(ua, v0, ub, vm - 0.25, -0.05, 1.45, c=0.5, square=("v0", "u0", "u1")))
                out.append(chamfer_box(ua, vm + 0.25, ub, ZS, -0.05, 1.45, c=0.5, square=("u0", "u1")))
            r = r - rect(a - 9 if e0 else a, -9, b + 9 if e1 else b, 999)
        out.append(T.brick_tb(r, datum=base))
    return union(out)


def _skin(f, b, reg):
    i = _edge(f, b)
    L = f.L
    if b in (BREW, BAY):
        zones = [(0.0, Z1 - ZF), (ZU1 - ZF, S2 - ZF), (ZU2 - ZF, S3 - ZF), (ZU3 - ZF, ZE - LEDGE - 0.6 - ZF)]
        if b is BREW:
            return _brick_storeys(reg, L, zones, True, (PIER, PIER), i)
        pr = {0: (4.6, 4.6), 1: (4.0, 0), 3: (0, 4.0)}.get(i, (0, 0))
        return _brick_storeys(reg, L, zones, True, pr, 7 + i)
    if b is BOIL:
        g = [(0.0, Z1 - ZF)]
        out = _brick_storeys(reg ^ rect(-9, -9, L + 9, Z1 - ZF), L, g, True, {1: (0, 5.0), 2: (5.0, 5.0), 3: (5.0, 0)}.get(i, (0, 0)), 11 + i)
        up = reg ^ rect(-9, Z1 - ZF, L + 9, 999)
        if not up.is_empty():
            out = out + T.brick_tb(up, datum=Z1 - ZF)
            top = GABLE - GABLE.translate((0.0, -1.4))                     # a coping of brick on every step
            out = out + T._st(top, 0.0, 0.8)
        return out
    if b is STOCK:
        lo = reg ^ rect(-9, -9, L + 9, Z1 - ZF)
        if i == 1:                                    # a flat band of brick for the canopy's wall board to lie on
            bed = rect(41.0 - SY0, Z1 - 4.4 - ZF, 41.0 - SY0 + LDOCK, Z1 - ZF - 0.2)
            lo = _brick_storeys(lo - bed, L, [(0.0, Z1 - ZF)], True, (PIER, PIER), 17 + i) + T._st(bed ^ reg, 0.0, 0.6) + ext(bed ^ reg ^ bed.translate((0.0, 0.6)), 0.0, 0.62)
        else:
            lo = _brick_storeys(lo, L, [(0.0, Z1 - ZF)], True, (PIER, PIER), 17 + i)
        va, vb = ZU1 - ZF, SE - LEDGE - 0.6 - ZF
        cs = {0: FB, 1: [y - SY0 for y in BAYS], 2: [SX1 - SX0 - u for u in FB], 3: [SY1 - y for y in BAYS[4:]]}[i]
        rec = cs_union([rect(c - BL_HW - 0.3, BL_V0 - 0.3, c + BL_HW + 0.3, BL_V1) for c in cs])
        up = T.blind_tb(L, BL_V0 - va, BL_V1 - va, cs, BL_HW, e0=1.2, e1=1.2, vtop=vb - va).translate([0, va, 0])
        return lo + up + T.brick_tb((reg ^ rec) ^ rect(-9, va, L + 9, vb), datum=va)
    raise ValueError(b.name)


GABLE = T.crow_gable(BX1 - X0, Z1 - ZF, 0.5, step=7.6, up=2.4)


def _tower_skin(zones, band=(3.0, 3.0)):
    def fn(f, b, reg):
        out = []
        for v0, v1, bd in zones:
            r = reg ^ rect(-9, v0, f.L + 9, v1)
            if r.is_empty():
                continue
            out.append(T.boards_tb(r, f.L, band=(v0 + bd[0], v0 + bd[1]) if bd else None))
            out.append(chamfer_box(-0.9, v0, f.L + 0.9, v0 + 1.6, -0.05, 0.95, c=0.4, square=("u0", "u1", "v0")))
        return union(out)
    return fn


def _place_inserts(kit, ops, keep, group):
    for o in ops:
        A = o.local_frame()
        sp = o.spec
        door = o.kind == "door"
        world, P, zones = O.place(sp, A, "Windows_Doors", "Windows_Leaves" if door else "Sash", "Windows_Leaves" if door else "Glass")
        # a door: its leaves in green up to the wall's face, the stone frame over them
        part = kit.add(o.name, "Windows_Leaves" if door else "Windows_Doors", world, P=P, key=o.fam, group=group, render=zones,
                       change=(O.PLUG, "Windows_Doors") if door else None)
        keep.append(part.solid)


def _lip_top(cs, z, t=Tw):
    return _corbel(cs, t, z) + lip_ring(cs, t, z)


def _tray(cs, z, edge, cut=None, seats=(), parapet=None, seam=6.0):
    """A roof deck, printed flat: an iron plate with rolled seams whose edge covers the cornice's
    crown (a 45 degree throat under it), DECK thick, then (after the change of filament) the
    parapet and the locating curbs in brick. ``seats`` = outlines standing on it."""
    a, b = cs.offset(edge - 1.4, J3_, 4.0), cs.offset(edge, J3_, 4.0)
    th = union([slab(cs.offset(edge - 1.4 + 0.2 * (k + 1), J3_, 4.0), z + 0.2 * k, z + 0.2 * (k + 1)) for k in range(7)])
    plate = th + slab(b, z + 1.39, z + DECK - 0.4)
    bb = b.bounds()
    clear = cs_union([s.offset(1.4, J3_, 4.0) for s in seats]) if seats else rect(0, 0, 0, 0)
    inner = cs.offset(-Tw - 0.6, J3_, 4.0) - clear
    ribs = cs_union([rect(x - 0.4, bb[1], x + 0.4, bb[3]) for x in np.arange(bb[0] + 4.0, bb[2], seam)]) ^ inner
    rim = b - inner
    plate = plate + slab(ribs + rim, z + DECK - 0.41, z + DECK)
    up = [parapet] if parapet is not None else []
    for s in seats:
        up.append(slab(s.offset(-Tw - 0.12, J3_, 4.0) - s.offset(-Tw - 1.6, J3_, 4.0), z + DECK - 0.01, z + DECK + 1.4))
    out = plate + union(up) if up else plate
    return out - cut if cut is not None else out


def _parapet(runs, z, h, th=Tw):
    """Parapet walls, on lines ``runs`` = [(p0, p1)] of the wall face (outside on the right of
    p0 -> p1): brick between low piers, sunk panels."""
    from hoarch.core import Facade
    out = []
    for p0, p1 in runs:
        f = Facade(p0, p1, z)
        L = f.L
        n = max(1, int(round(L / 26.0)))
        p = L / n
        body = box([0, 0, -th], [L, h, 0.0])
        piers = cs_union([rect(max(-0.6, p * k - 1.8), 0.0, min(L + 0.6, p * k + 1.8), h) for k in range(n + 1)] + [rect(0, 0, L, 1.4), rect(0, h - 1.2, L, h)])
        out.append(f.place(body + T._st(piers, 0.0, 0.6) + T.brick_tb(rect(0, 0, L, h) - piers)))
    return union(out)


def _coping(cs, z, h=1.2):
    """A coping stone's outline swept flat: weathered top, printed on its bed face."""
    return slab(cs, z, z + h - 0.4) + slab(cs.offset(-0.5, J3_, 4.0), z + h - 0.41, z + h)


def _mansard(kit, tag, blk, z, prof, luc, scale, faces):
    """One tower's roof: the slated mansard, its lucarnes; returns the profile's top."""
    pr = [(d, z + v) for d, v in prof]
    s, t, inner = T.mansard_tb(blk.pts, pr, t=2.6)
    cs = blk.cs
    s = s + slab(cs.offset(-0.5, J3_, 4.0) - cs.offset(-Tw, J3_, 4.0), z, z + 1.4)      # its foot fits round the wall's lip
    ztop, dt = pr[-1][1], pr[-1][0]
    s = s + slab(cs.offset(dt - 1.7, J3_, 4.0) - cs.offset(dt - 3.3, J3_, 4.0), ztop - 0.3, ztop + 1.2)
    # the lucarnes' flat seats: the chord of the slope between two heights
    (za, zb) = luc
    pf = lambda v: np.interp(v, [p[1] for p in prof], [p[0] for p in prof])
    da, db = float(pf(za)), float(pf(zb))
    H = math.hypot(zb - za, da - db)
    lean = (da - db) / (zb - za)
    body, fp, eye = T.lucarne_tb(lean=lean, back=0.6)
    slats = cs_union([rect(-9.0, v, 9.0, v + 0.8) for v in np.arange(2.0, 9.0, 1.5)]) ^ eye.offset(-0.3)
    fcs = blk.facades()
    lum = []
    for i in faces:
        f = fcs[i]
        c = f.p0 + f.u * f.L / 2 + f.n * (da - 0.5)
        U = np.array([f.u[0], f.u[1], 0.0])
        V = np.array([-f.n[0] * (da - db), -f.n[1] * (da - db), zb - za]) / H
        W = np.cross(U, V)
        A = frame([c[0], c[1], z + za], U, V, W)
        S = np.diag([scale, scale, scale, 1.0])
        A = (np.vstack([A, [0, 0, 0, 1]]) @ S)[:3]
        g = fp
        s = s + (ext(g.offset(0.4, J3_, 4.0), -2.0 / scale, -0.6).transform(A) ^ slab(cs.offset(6.0), z, ztop))
        cutr = ext(g, -0.6, 30.0).transform(A)
        s, t = s - cutr + ext(slats, -0.8, 0.2).transform(A), t - cutr
        lum.append((i, body.transform(A), A))
    kit.add(f"ROOF-{tag}", "Iron", s + t - lip_keep(cs, Tw, z), group="top")
    for i, m, A in lum:
        R = A.copy()
        R[:, :3] = R[:, :3] / scale
        kit.add(f"LUCARNE-{tag}{i}", "Stone", m, P=inv34(R), key=f"LUCARNE-{'M' if tag == 'M' else 'S'}", group="top")
    return ztop, dt


def _outline(blocks):
    cs = cs_union([b.cs for b in blocks])
    return max(cs.to_polygons(), key=lambda q: abs(poly(q).area())), cs


def _ease(kit, name, e=0.15):
    """Where a corner's brackets reach over the ring under them, the ring gives way."""
    lo, up = (next(p for p in kit.parts if p.name == name + t) for t in ("-lower", "-upper"))
    fat = union([up.solid.translate([x, y, 0.0]) for x in (-e, e) for y in (-e, e)])
    if (lo.solid ^ up.solid).volume() > 0.05:
        lo.solid = lo.solid - fat


def brewhouse(kit, keep):
    opts, ocs = _outline([BREW, BAY])
    foot = slab(ocs, -1.0, 400.0)
    glue = box([X1, 28.8, -1.0], [X1 + 30.0, 400.0, SD + 0.3])                  # the stock house stands here
    ringcut = glue + box([X1 + 0.0, SY0 - 4.6, -1.0], [X1 + 30, 400, SD + 0.3]) + box([X0 - 20, Y1 - 0.1, Z1 - 1.0], [BX1 + 3.6, Y1 + 30, ZU1 + 0.01])
    great = next(o for o in OPS["brew"] if o.fam == "GREAT")
    gcs = great.cs_on_facade(great.spec["cut"])
    ghole = great.facade.place(ext(gcs, -9.0, 9.0))
    gland = great.facade.place(ext(great.cs_on_facade(great.spec["landing"]).offset(0.1, J3_, 4.0), 0.0, 12.0))
    roofenv = box([X0 - 4, Y1 - 0.1, 0.0], [BX1 + 4, Y1 + 9, Z1 + 0.01]) + M.extrude(poly([(X0 - 3.2, Z1), (BX1 + 3.2, Z1), (BX1 + 3.2, Z1 + 1.6), ((X0 + BX1) / 2, Z1 + 27.2), (X0 - 3.2, Z1 + 1.6)]), 9.0).transform(
        np.array([[1.0, 0, 0, 0], [0, 0, 1.0, Y1 - 0.1], [0, 1.0, 0, 0]]))
    st = stacked_shells([BREW, BAY], OPS["brew"], [Z1, S2, S3], t=Tw, corners="none", siding=_skin, clear=[lip_keep(ocs, Tw, ZF, 1.2)],
                        prof=CO.joint_profile(RJ, LEDGE), belt_blocks=None, water_table=False,
                        undress=[slab(offset(ocs, 10.0), ZE - LEDGE - 0.6, ZW + 0.01), glue, roofenv])
    # the boiler house, one part with the ground floor
    bs = wall_shell([BOIL], OPS["boil"], t=Tw, corners="none", siding=_skin, water_table=False, gables=[(BOIL, 2, GABLE)],
                    undress=[slab(ocs.offset(0.01), 0.0, 100.0)])
    bs = bs + (_lip_top(BOIL.cs, Z1) - slab(ocs.offset(2.5), 0, 99) - box([X0, BY1 - 5.0, Z1 - 5], [BX1, BY1, Z1 + 9]))
    w1 = st["shells"][0] + (bs - slab(ocs.offset(-0.4), 0.0, 100.0)) - lip_keep(BOIL.cs, Tw, ZF, 1.2)
    kit.add("WALLS-1", "Stone", w1, group="walls", change=(ZS, "Brick"),
            render=[("Stone", w1.trim_by_plane([0, 0, -1.0], -(ZF + ZS))), ("Brick", w1.trim_by_plane([0, 0, 1.0], ZF + ZS))])
    kit.add("WALLS-2", "Brick", st["shells"][1] - ghole, group="walls")
    kit.add("WALLS-3", "Brick", st["shells"][2] - ghole, group="walls")
    kit.add("WALLS-4", "Brick", st["shells"][3] + _lip_top(ocs, ZW) + CO.ledge(opts, ZE, LEDGE, t=Tw), group="walls")
    for i, (z, spec) in enumerate(((Z1, J1), (S2, J2), (S3, J3))):
        ring = st["rings"][i] - (glue if i < 2 else M())
        kit.add(f"BELT-{i + 1}", "Brick", ring - ghole - gland if i == 1 else ring - roofenv if i == 0 else ring, group="walls")
        rr, _ = CO.level(st["outlines"][i], z + LEDGE + 0.4, spec, cut=foot + ringcut + (gland if i == 1 else M()))
        CO.add_level(kit, rr, f"CORNICE-J{i + 1}", "cornice")
        for p in kit.parts:                       # the short length over the yard is too slender to print on its foot: on its back
            if p.name == "CORNICE-J1-frieze-1":
                p.P = np.array([[-1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    er, _ = CO.level(opts, ZE, EAVE, t=Tw, cut=foot)
    CO.add_level(kit, er, "CORNICE-E", "cornice")
    _ease(kit, "CORNICE-E")
    _place_inserts(kit, OPS["brew"] + OPS["boil"], keep, "inserts")
    # the roof tray: the parapet runs round behind the towers
    ph, yp = 6.4, Y0 + 47.0
    par = _parapet([((X1, yp), (X1, Y1)), ((X1, Y1), (X0, Y1)), ((X0, Y1), (X0, yp))], ZD - 0.01, ph)
    seats = [TWL.cs, TWR.cs, MALT.cs]
    kit.add("ROOF-deck", "Iron", _tray(ocs, ZW, 6.8, cut=lip_keep(ocs, Tw, ZW, h=1.3), seats=seats, parapet=par), group="roof", change=(DECK, "Brick"),
            render=None)
    p = kit.parts[-1]
    p.render = [("Iron", p.solid.trim_by_plane([0, 0, -1.0], -ZD)), ("Brick", p.solid.trim_by_plane([0, 0, 1.0], ZD))]
    u = rect(X0 - 1.0, yp - 0.6, X1 + 1.0, Y1 + 1.0) - rect(X0 + Tw + 0.8, 0, X1 - Tw - 0.8, Y1 - Tw - 0.8)
    kit.add("COPING-brewhouse", "Stone", _coping(u, ZD + ph), group="roof")
    # the boiler house's roof
    zb = Z1
    r, zr, zs = T.gable_roof_tb(X0, BX1, Y1 + 0.15 + 2.4, BY1 - Tw - 0.15 - 2.4, zb, 0.5, over=3.0, flat=(136.0, 172.0, 5.0))
    kit.add("ROOF-boilerhouse", "Iron", r - lip_keep(BOIL.cs, Tw, zb) - box([0, BY1 - Tw - 0.12, 0], [200, 300, 200]), group="roof")
    b, rf, h = T.ventilator_tb(9.0, 34.0, h=6.0)
    vent = (b + rf).translate([(X0 + BX1) / 2, 154.0, zs])
    kit.add("VENTILATOR", "Green", vent, group="roof", change=(h, "Iron"),
            render=[("Green", vent.trim_by_plane([0, 0, -1.0], -(zs + h))), ("Iron", vent.trim_by_plane([0, 0, 1.0], zs + h))])


def towers(kit, keep):
    side_prof = [(4.4, 0.0), (4.4, 0.8), (0.9, 2.8), (-4.4, 10.4), (-8.2, 18.2), (-10.6, 26.0)]
    malt_prof = [(6.2, 0.0), (6.2, 0.8), (1.6, 3.4), (-4.4, 12.4), (-8.4, 21.8), (-10.8, 31.6)]
    for tag, b, faces in (("L", TWL, (0, 3)), ("R", TWR, (0, 1))):
        w = wall_shell([b], OPS["tw" + tag], t=Tw, corners="none", siding=_tower_skin([(0.0, ZT - LEDGE - 0.6 - ZD, None)]), water_table=False,
                       undress=[slab(offset(b.cs, 10.0), ZT - LEDGE - 0.6, ZTW + 0.01)])
        w = w + _lip_top(b.cs, ZTW) + CO.ledge(b.pts, ZT, LEDGE, t=Tw) - lip_keep(b.cs, Tw, ZD, h=1.5, reach=1.7)
        kit.add(f"WALLS-tower-{tag}", "Green", w, group="top")
        rr, _ = CO.level(b.pts, ZT, TOWEREAVE, t=Tw)
        CO.add_level(kit, rr, f"CORNICE-tower-{tag}", "top")
        ztop, dt = _mansard(kit, tag, b, ZTW, side_prof, (5.0, 16.0), 1.0, faces)
        _top(kit, tag, b, ztop, dt)
    b = MALT
    st = stacked_shells([b], OPS["malt"], [ZM1], t=Tw, corners="none", water_table=False, prof=CO.joint_profile(RJM, LEDGE), belt_blocks=None,
                        clear=[lip_keep(b.cs, Tw, ZD, h=1.5, reach=1.7)],
                        siding=_tower_skin([(0.0, ZM1 - ZD, None), (ZMU - ZD, ZM - LEDGE - 0.6 - ZD, None)]),
                        undress=[slab(offset(b.cs, 10.0), ZM - LEDGE - 0.6, ZMW + 0.01)])
    kit.add("WALLS-malt-1", "Green", st["shells"][0], group="top")
    kit.add("WALLS-malt-2", "Green", st["shells"][1] + _lip_top(b.cs, ZMW) + CO.ledge(b.pts, ZM, LEDGE, t=Tw), group="top")
    kit.add("BELT-malt", "Green", st["rings"][0], group="top")
    rr, _ = CO.level(b.pts, ZM1 + LEDGE + 0.4, MALTJOINT)
    CO.add_level(kit, rr, "CORNICE-malt-J", "top")
    rr, _ = CO.level(b.pts, ZM, MALTEAVE, t=Tw)
    CO.add_level(kit, rr, "CORNICE-malt-E", "top")
    ztop, dt = _mansard(kit, "M", b, ZMW, malt_prof, (6.0, 20.4), 1.3, (0, 1, 3))
    _top(kit, "M", b, ztop, dt)
    for k in ("twL", "twR", "malt"):
        _place_inserts(kit, OPS[k], keep, "top")


def _top(kit, tag, b, z, dt):
    """The deck that closes a mansard: a stone curb (a 45 degree throat under its edge), then in
    iron the cresting and the vane's pedestal, or on the malt tower the lantern's seat."""
    cs = b.cs
    P = [tuple(p) for p in max(cs.offset(dt, J3_, 4.0).to_polygons(), key=len)]
    curb = union([slab(cs.offset(dt + 0.2 * min(k, 7), J3_, 4.0), z + 0.2 * k, z + 0.2 * (k + 1) + 0.001) for k in range(10)]) + slab(cs.offset(dt + 1.0, J3_, 4.0), z + 1.99, z + 2.4)
    curb = curb - slab(cs.offset(dt - 1.55, J3_, 4.0) - cs.offset(dt - 3.45, J3_, 4.0), z - 1.0, z + 1.35)
    c = cs.bounds()
    xc, yc = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
    zc = z + 2.4
    pts = [(p[0] + (0.6 if p[0] > xc else -0.6), p[1] + (0.6 if p[1] > yc else -0.6)) for p in P]
    from hoarch.core import ccw
    iron = T.cresting_tb(ccw(pts), zc - 0.01)
    if tag == "M":
        m = curb + iron
        LW, LD = 15.0, 17.0
        m = m - box([xc - LW / 2 - 1.05, yc - LD / 2 - 1.05, zc - 0.8], [xc + LW / 2 + 1.05, yc + LD / 2 + 1.05, zc + 9])
        zl = zc - 0.8
        kit.add("LANTERN", "Green", T.lantern_tb(LW, LD, 13.4).translate([xc, yc, zl]), group="top")
        zr = zl + 13.4
        cap = union([slab(rect(xc - LW / 2 - e, yc - LD / 2 - e, xc + LW / 2 + e, yc + LD / 2 + e), zr + a, zr + b_ + 0.001)
                     for e, a, b_ in [(0.5 + 0.2 * k, 0.2 * k, 0.2 * (k + 1)) for k in range(10)] + [(2.6, 2.0, 2.4)]])
        zi = zr + 2.4
        sec = [(2.3, 0.0), (2.3, 0.6), (-1.4, 3.4), (-3.9, 7.0), (-5.4, 11.0)]
        roof = union([M.hull_points([(xc + sx * (LW / 2 + e), yc + sy * (LD / 2 + e), zi + v) for sx in (-1, 1) for sy in (-1, 1) for e, v in (s0, s1)])
                      for s0, s1 in zip(sec[:-1], sec[1:])])
        rib = union([M.hull_points([(xc + sx * (LW / 2 + e) + dx, yc + sy * (LD / 2 + e) + dy, zi + v) for dx in (-0.4, 0.4) for dy in (-0.4, 0.4) for e, v in (s0, s1)])
                     for sx in (-1, 1) for sy in (-1, 1) for s0, s1 in zip(sec[1:-1], sec[2:])])
        boss = (M.cylinder(2.0, 3.4, 2.4, 24).translate([0, 0, 1.6]) + M.cylinder(1.601, 1.8, 3.4, 24)).translate([xc, yc, zi + 9.3])
        lr = cap + roof + rib + boss - T.slot_tb(2.0, 2.0, 5.7).translate([xc, yc, zi + 12.9 - 5.7])
        kit.add("LANTERN-roof", "Stone", lr, group="top", change=(2.4, "Iron"),
                render=[("Stone", lr.trim_by_plane([0, 0, -1.0], -zi)), ("Iron", lr.trim_by_plane([0, 0, 1.0], zi))])
        v = T.vane_tbmalt()
        zv = zi + 12.9
    else:
        m = curb + iron + M.cylinder(4.4, 3.4, 2.3, 24).translate([xc, yc, zc - 0.01]) - T.slot_tb(1.8, 1.8, 5.7).translate([xc, yc, zc + 4.39 - 5.7])
        v = T.vane_tbfir()
        zv = zc + 4.39
    A = np.array([[1.0, 0, 0, xc], [0, 0, -1.0, yc], [0, 1.0, 0, zv]])
    kit.add(f"TOP-{tag}", "Stone", m, group="top", change=(2.4, "Iron"),
            render=[("Stone", m.trim_by_plane([0, 0, -1.0], -zc)), ("Iron", m.trim_by_plane([0, 0, 1.0], zc))])
    kit.add(f"VANE-{tag}", "Gold", v.transform(A), P=inv34(A), key="VANE-malt" if tag == "M" else "VANE-fir", group="top")


def stockhouse(kit, keep):
    cs = STOCK.cs
    foot = slab(cs, -1.0, 400.0)
    glue = box([SX0 - 30.0, SY0 - 0.01, -1.0], [SX0, YC, 400.0])
    corner = box([SX0 - 30.0, -10.0, -1.0], [SX0 + 0.95, SY0 + 0.1, 400.0])         # the front rings stop on the brewhouse's flank
    corner1 = box([SX0 - 30.0, -10.0, -1.0], [SX0 + 1.5, SY0 + 0.1, ZF + ZS + 0.4])
    st = stacked_shells([STOCK], OPS["stock"], [Z1], t=Tw, corners="none", siding=_skin, clear=[lip_keep(cs, Tw, ZF, 1.2)],
                        prof=CO.joint_profile(RJ, LEDGE), belt_blocks=None, water_table=False,
                        undress=[slab(offset(cs, 10.0), SE - LEDGE - 0.6, SW + 0.01), glue, corner, corner1])
    w1 = st["shells"][0]
    kit.add("STOCK-walls-1", "Stone", w1, group="walls", change=(ZS, "Brick"),
            render=[("Stone", w1.trim_by_plane([0, 0, -1.0], -(ZF + ZS))), ("Brick", w1.trim_by_plane([0, 0, 1.0], ZF + ZS))])
    kit.add("STOCK-walls-2", "Brick", st["shells"][1] + _lip_top(cs, SW) + CO.ledge(STOCK.pts, SE, LEDGE, t=Tw) - glue - corner, group="walls")
    kit.parts[-1].solid -= box([SX0 - 1, SY0 - 1, SW], [SX1 + 1, SY0 + 6.0, SW + 9])      # no lip under the gable's slot
    kit.add("STOCK-belt", "Brick", st["rings"][0] - glue - corner, group="walls")
    rr, _ = CO.level(STOCK.pts, Z1 + LEDGE + 0.4, STOCKJOINT, cut=foot + glue + corner)
    CO.add_level(kit, rr, "STOCK-cornice-J", "cornice")
    rr, _ = CO.level(STOCK.pts, SE, STOCKEAVE, t=Tw, cut=foot + glue + corner)
    CO.add_level(kit, rr, "STOCK-cornice-E", "cornice")
    _place_inserts(kit, OPS["stock"], keep, "inserts")
    # the roof tray, its parapet, the stepped gable to the street
    ph = 8.0
    gx0 = SX0 + 4.4
    par = _parapet([((SX1, SY0 + Tw + 0.8), (SX1, SY1)), ((SX1, SY1), (SX0, SY1)), ((SX0, SY1), (SX0, YC + 1.0))], SD - 0.01, ph)
    cx0, cx1, cy0, cy1 = SX0 + 18.0, SX1 - 18.0, SY0 + 54.0, SY1 - 22.0
    cool = rect(cx0, cy0, cx1, cy1)
    slot = box([gx0 - 0.15, SY0 - 0.12, SD - 1.4], [SX1 + 0.12, SY0 + Tw + 0.12, SD + 1.0])
    tray = _tray(cs, SW, 5.6, cut=lip_keep(cs, Tw, SW, h=1.3) - box([0, 0, 0], [400, SY0 + 5.8, 400]), seats=[cool], parapet=par)
    tray = tray - box([SX0 - 30, 0.0, 0.0], [SX0 + 0.1, YC, 400.0]) - corner - slot
    kit.add("STOCK-roof-deck", "Iron", tray, group="roof", change=(DECK, "Brick"),
            render=[("Iron", tray.trim_by_plane([0, 0, -1.0], -SD)), ("Brick", tray.trim_by_plane([0, 0, 1.0], SD))])
    k = rect(SX0 - 1.0, YC + 0.4, SX1 + 1.0, SY1 + 1.0) + rect(SX1 - Tw - 0.8, SY0 + Tw + 0.95, SX1 + 1.0, SY1 + 1.0)
    k = k - rect(SX0 + Tw + 0.8, YC - 50, SX1 - Tw - 0.8, SY1 - Tw - 0.8) - rect(0, 0, SX1 - Tw - 0.8, YC + 0.4)
    kit.add("STOCK-coping", "Stone", _coping(k, SD + ph), group="roof")
    L = SX1 - gx0
    xm = (SX0 + SX1) / 2 - gx0
    steps = [(0.0, L, ph), (xm - 28.0, xm + 28.0, 17.0), (xm - 16.0, xm + 16.0, 25.0)]
    gab = cs_union([rect(a, 0.0, b_, h) for a, b_, h in steps])
    fA = np.array([[1.0, 0, 0, gx0], [0, 0, -1.0, SY0], [0, 1.0, 0, SD]])
    g = ext(gab, -Tw, 0.0) + ext(rect(0.0, -1.3, L, 0.01), -Tw, 0.0)
    line = gab - gab.offset(-1.2, J3_, 4.0) - rect(-9, -9, 999, 0.6)
    g = g + ext(line, -0.05, 0.6) + T.brick_tb(gab - line)
    sb = cs_union([rect(xm - 25.0, 3.0, xm + 25.0, 14.6), circle((xm - 25.0, 8.8), 3.6, 24), circle((xm + 25.0, 8.8), 3.6, 24), circle((xm, 15.6), 7.4, 40)]) ^ gab.offset(-1.5, J3_, 4.0)
    g = g + ext(sb.offset(-0.4, J3_, 4.0), -0.05, 0.6)                            # a flat bed for the name board
    kit.add("STOCK-gable", "Brick", g.transform(fA), P=inv34(fA), group="roof")
    cop = (gab.offset(1.7, J3_, 4.0) - gab.offset(0.05, J3_, 4.0)) ^ rect(-9.0, ph - 0.01, L + 1.0, 99.0)
    cop = cop - rect(-9, 0, -0.0, 99)
    kit.add("STOCK-gable-coping", "Stone", ext(cop, -Tw - 0.8, 1.1).transform(fA), P=inv34(fA), group="roof")
    # the name: on the gable, and along the parapet over the track
    bd = sb
    rim = bd - bd.offset(-0.7, J3_, 4.0)
    words = text_cs("TANNENBROOK", 4.0, "sans", grow=0.06, track=0.25).translate((xm, 9.3)) + text_cs("BREWERY", 3.8, "sans", grow=0.09, track=0.6).translate((xm, 4.3))
    logo = T.fir((xm, 15.0), 6.2, 5.0)
    _sign(kit, "STOCK-gable-sign", bd, rim + words + logo, fA, 0.6)
    fE = np.array([[0, 0, 1.0, SX1 + 0.0], [1.0, 0, 0, SY0], [0, 1.0, 0, SD]])
    Ls = SY1 - SY0
    bd = rect(Ls / 2 - 67.0, 0.5, Ls / 2 + 67.0, ph - 0.3)
    words = text_cs("TANNENBROOK BREWERY", 4.7, "sans", grow=0.08, track=0.6).translate((Ls / 2, 1.65))
    ears = []
    for sg in (-1, 1):
        s_, gr = T.barley((Ls / 2 + sg * 55.5, ph / 2 + 0.1), 9.4, ang=0.0 if sg > 0 else math.pi, wd=3.4)
        ears.append(gr + (s_ - gr.offset(0.25)))
    _sign(kit, "STOCK-track-sign", bd, (bd - bd.offset(-0.6, J3_, 4.0)) + words + cs_union(ears), fE, 0.75)
    # the cooling house
    hc = 20.0
    c = T.coolhouse_tb(cx0, cx1, cy0, cy1, hc).translate([0, 0, SD]) - lip_keep(cool, Tw, SD, h=1.5, reach=1.7) + _lip_top(cool, SD + hc)
    kit.add("COOLHOUSE-walls", "Green", c, group="roof")
    r, zr, zs = T.gable_roof_tb(cx0, cx1, cy0, cy1, SD + hc, 0.5, over=3.4, rake=2.6, flat=(cy0 + 24.0, cy1 - 24.0, 5.0))
    kit.add("COOLHOUSE-roof", "Iron", r - lip_keep(cool, Tw, SD + hc), group="roof")
    b, rf, h = T.ventilator_tb(9.0, cy1 - cy0 - 50.0, h=5.6)
    vent = (b + rf).translate([(cx0 + cx1) / 2, (cy0 + cy1) / 2, zs])
    kit.add("COOLHOUSE-ventilator", "Green", vent, group="roof", change=(h, "Iron"),
            render=[("Green", vent.trim_by_plane([0, 0, -1.0], -(zs + h))), ("Iron", vent.trim_by_plane([0, 0, 1.0], zs + h))])


def _sign(kit, name, board, relief, A, w0):
    """A name board, printed face up: the board in green, then its rim and letters in stone; its
    whole back is the glue face (``w0`` = the wall's texture under it)."""
    m = ext(board, w0, w0 + 1.6) + ext(relief ^ board, w0 + 1.59, w0 + 2.4)
    g = m ^ ext(board.offset(1.0), w0 - 1, w0 + 1.6)
    kit.add(name, "Green", m.transform(A), P=inv34(A), group="roof", change=(1.6, "Stone"),
            render=[("Green", g.transform(A)), ("Stone", (m - ext(board.offset(1.0), w0 - 1, w0 + 1.6)).transform(A))])


def grounds(kit, keep):
    house = union(keep)
    _, all_ = _outline([BREW, BAY, BOIL])
    base = foundation([BREW, BAY, BOIL], 0.0, ZF, style="tbsetts")
    yard = T.setts_tb(rect(BX1 + 0.5, Y1 + 0.5, SX0 - 2.3, BY1), 2.0) - slab(all_.offset(0.6), -1, 9)
    yard = yard + slab(rect(BX1 + 0.5, Y1 + 0.5, SX0 - 2.3, BY1) - all_.offset(0.3), 0.0, 1.2)

    def ramp(x0, x1, y0, dy, z1=ZF, zlo=0.0, z0=0.4):
        ys = (y0, y0 + dy)
        m = M.hull_points([(x, ys[0], z) for x in (x0, x1) for z in (zlo, z1)] + [(x, ys[1], z) for x in (x0, x1) for z in (zlo, z0 + zlo)])
        gr = [box([x0 - 1, min(ys) + d, 0], [x1 + 1, min(ys) + d + 0.5, 20]) ^ M.hull_points([(x, ys[0], z) for x in (x0 - 1, x1 + 1) for z in (z1 - 0.4, z1 + 9)] + [(x, ys[1], z) for x in (x0 - 1, x1 + 1) for z in (z0 + zlo - 0.4, z1 + 9)]) for d in np.arange(1.2, abs(dy) - 0.6, 1.9)]
        return m - union(gr)
    xb = (X0 + BX1) / 2
    base = base + yard + ramp(XM - 11.0, XM + 11.0, TY - 0.6, -7.6) + ramp(xb - 10.0, xb + 10.0, BY1 + 0.6, 7.6) + box([XS[3] - 7.0, Y1 + 0.6, 0.0], [XS[3] + 7.0, Y1 + 5.0, 3.2])
    glue = box([X1, SY0 - 1.8, -1], [X1 + 20, 400, 9])
    kit.add("BASE-brewhouse", "Granite", base - glue - house, group="foundation")
    sb = foundation([STOCK], 0.0, ZF, style="tbsetts") + ramp(SX0 + FB[1] - 10.0, SX0 + FB[1] + 10.0, SY0 - 0.6, -7.6)
    yw = BAYS[6] - 4.0
    sb = sb - box([SX0 - 20, SY0 - 0.2, -1], [SX0, YC + 0.3, 9]) - box([SX0 - 20, 0, -1], [SX0 + 0.05, SY0 + 0.2, 9]) - box([SX0 - 20, 0, -1], [SX0 + 1.75, SY0, 9])
    kit.add("BASE-stockhouse", "Granite", sb - house, group="foundation")
    # the stack: its pedestal on the yard, the shaft in two lengths, its head; the flue
    xs, ys, zy = 127.0, 147.0, 2.0
    kit.add("STACK-pedestal", "Brick", T.pedestal_tb(23.0, 15.0).translate([xs, ys, zy]) - M.cylinder(3.0, 9.65, 9.65, 64).translate([xs, ys, zy + 13.0]), group="stack")
    za, H, n = zy + 13.0, 184.0, 5                            # the shaft in five lengths, each under 2.5 times its foot's width: no brim needed
    rad = lambda z: 9.5 - 2.5 * z / H
    for k in range(n):
        z0, z1 = H * k / n, H * (k + 1) / n
        r0, r1 = rad(z0), rad(z1)
        m = T.stack_tb(H / n, r0, r1, za + z0)
        if k:                                                 # a socket for the tenon of the length below
            m = m - M.cylinder(3.2, r0 - 2.6, r0 - 2.6, 48).translate([0, 0, za + z0 - 0.1])
        if k < n - 1:                                         # a corbelled band round the joint, a tenon in it
            band = M.cylinder(0.8, r1 - 0.1, r1 + 0.7, 64) + M.cylinder(1.4, r1 + 0.7, r1 + 0.7, 64).translate([0, 0, 0.8])
            m = m + (band - M.cylinder(9.0, r1 - 2.0, r1 - 2.0, 48, True)).translate([0, 0, za + z1 - 2.2])
            ten = M.cylinder(4.8, r1 - 2.0, r1 - 2.0, 48) - M.cylinder(2.81, r1 - 2.0, r1 - 4.4, 48)
            ten = (ten + M.cylinder(3.0, r1 - 2.8, r1 - 2.8, 48).translate([0, 0, 4.79])) - M.cylinder(20.0, r1 - 4.4, r1 - 4.4, 48, True)
            m = m + ten.translate([0, 0, za + z1 - 4.8])
        kit.add(f"STACK-{k + 1}", "Brick", m.translate([xs, ys, 0]), group="stack")
    kit.add("STACK-head", "Stone", T.stack_cap_tb(7.0).translate([xs, ys, za + H]), P=print_flip(), group="stack")
    fl = ext(cs_union([rect(-4.0, 0.0, 4.0, 6.2), circle((0, 6.2), 4.0, 32)]), 0.0, 13.0)
    rings = ext(cs_union([rect(-4.5, 0.0, 4.5, 6.2), circle((0, 6.2), 4.5, 32)]), 0.0, 1.6)
    fl = fl + rings.translate([0, 0, 5.4])
    x0 = BX1 + 1.55
    fl = fl.transform(np.array([[0, 0, 1.0, x0], [1.0, 0, 0, ys], [0, 1.0, 0, zy]]))
    fl = (fl ^ box([0, 0, 0], [xs - 11.5 - 1.05, 400, 50])) - box([0, 0, 0], [BX1 + 2.3, 400, ZF + 0.3]) - box([0, 0, 0], [900, 400, zy + 0.02])
    kit.add("STACK-flue", "Brick", fl, P=np.array([[0, 1.0, 0, 0], [0, 0, -1.0, 0], [-1.0, 0, 0, 0]]), group="stack")
    # the dock along the track, its steps, the canopy, the casks
    Ld, y0 = LDOCK, 41.0
    xd = SX1 + 1.0
    d = (T.dock_tb(Ld, 12.4, DOCK_Z).translate([xd, y0, 0.0]) + box([SX1 + 0.23, y0, ZF + ZS + 0.2], [xd + 0.5, y0 + Ld, DOCK_Z])) - slab(STOCK.cs.offset(1.8, J3_, 4.0), -1, ZF + 0.2) - house
    kit.add("DOCK", "Walnut", d, P=print_flip(), group="dock")
    s = T.dock_steps_tb(9.0, DOCK_Z, 6, 2.5).rotate([0, 0, 180]).translate([xd + 11.2, y0 - 0.01, 0.0])
    kit.add("DOCK-steps", "Walnut", s, group="dock")
    ys_ = [1.6] + [y + 12.1 - y0 for y in BAYS[:6] if y + 12.1 - y0 > 3] + [Ld - 1.6]
    can = T.canopy_tb(Ld, 13.6, ys=ys_, h=12.6, hb=4.0)
    Pc = np.array([[0, 1.0, 0, 0], [0, 0, 1.0, 0], [1.0, 0, 0, 0]])
    kit.add("CANOPY", "Iron", can.translate([SX1 + 0.6, y0, Z1 - 0.2]) - house, P=Pc, group="dock")
    A = np.array([[0, 1.0, 0, SX1 + 2.6], [-1.0, 0, 0, BAYS[2]], [0, 0, 1.0, DOCK_Z]])
    Pk = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0]])
    ks = T.keg_stack_tb((4, 3, 2))
    B = lambda A_: (np.vstack([Pk, [0, 0, 0, 1]]) @ np.linalg.inv(np.vstack([A_, [0, 0, 0, 1]])))[:3]
    kit.add("CASKS-dock", "Walnut", ks.transform(A), P=B(A), key="CASKS", group="dock")
    A2 = np.array([[1.0, 0, 0, 141.0], [0, 1.0, 0, 180.0], [0, 0, 1.0, zy]])
    kit.add("CASKS-yard", "Walnut", ks.transform(A2), P=B(A2), key="CASKS", group="dock")


def build(kit=None, only=None):
    kit = kit or Kit(NAME, COLORS, RENDER_MAT)
    kit.parts.clear()
    t0 = time.time()
    keep = []
    for fn in (brewhouse, towers, stockhouse, grounds):
        if only and fn.__name__ not in only:
            continue
        fn(kit, keep)
        print(fn.__name__, round(time.time() - t0, 1), flush=True)
    print("specks dropped:", kit.drop_specks())
    return kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = os.path.join(HERE, "..", "..", "out", "tannenbrook")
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
    kit.render_npz(os.path.join(OUT, "tannenbrook.npz"))
    if "parts" in sys.argv:                          # the parts, the plates and their list, unsliced
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
        slice_check(os.path.join(OUT, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
