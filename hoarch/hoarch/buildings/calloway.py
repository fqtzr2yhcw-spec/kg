"""The Calloway Machine Works: an original HO-scale (1:87.1) sawtooth-roofed factory of about 1912, after the
American daylight factories of its day, such as the Kawneer company's works at Berkeley, California, of 1913
(now called the Sawtooth Building); building 118.

The roof is the building. Six great saw teeth stand across the works, each a wall of north light in an iron frame
with a rust-red corrugated back. A line shaft runs the length of every light, its pulleys belted down to the
sill, and each tooth carries a cap of ventilators. Gutters lie between the teeth, and each empties into a green
rain head on the wall.

On the street corner stands the office, its corner cut off for the front door. The door sits under half a great
gear, between lead screws for columns, and CALLOWAY MACHINE WORKS stands over it on the roof. Beside it a tower with
three clocks carries the sprinkler tank.

The walls are pale glazed brick on a red tile base, with bands of green terracotta drawn from a machinist's tool
chest: belts and pulleys, a twist drill, calipers and gears, spanners and nuts. In the yard a gantry lifts a new
lathe on its skid, with a fly press, lead screws and packing cases ready to go. Behind are the rail dock, the
boiler stack and a coal pocket.

usage: python3 -m hoarch.buildings.calloway [check] [export]
"""
# The street front faces -y; the office stands at the east front corner, the glass faces west, the rail dock is behind.
import json
import math
import os
import sys
import time

import numpy as np
from manifold3d import JoinType, Manifold as M

from hoarch import openings as O, sawtooth as F
from hoarch.core import box, circle, cs_union, facades_of, frame, inv34, poly, rect, slab, union
from hoarch.foundry import many, off, ring, rise
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block, Opening
from hoarch.storybook import peel_foot
from hoarch.streamline import ledge

NAME = "The Calloway Machine Works"
COLORS = {"Buff": "#E8DBB7", "Green": "#057748", "Rust": "#9D432C", "Gray": "#D1D3D5", "Walnut": "#4F3F24", "Yellow": "#FEC600", "Black": "#1A1A1A",
          "Windows_Green": "#057748", "Windows_Rust": "#9D432C"}
RENDER_MAT = {"Buff": "buff", "Green": "green", "Rust": "rust", "Gray": "concrete", "Walnut": "walnut", "Yellow": "yellow", "Black": "black",
              "Windows_Green": "green", "Windows_Rust": "rust", "Glass": "glass"}
PALETTE = {"buff": ["#E8DBB7", 0.45, 0.0], "green": ["#057748", 0.4, 0.0], "rust": ["#9D432C", 0.6, 0.0], "concrete": ["#D1D3D5", 0.85, 0.0], "walnut": ["#4F3F24", 0.8, 0.0],
           "yellow": ["#FEC600", 0.5, 0.0], "black": ["#1A1A1A", 0.35, 0.0]}
VIEWS = {"hero": [-38, 20, 70, 0.68, [8, 0, -32]], "steps": [-38, 28, 70, 0.72, [0, 0, -16]], "front": [0, 10, 85, 0.62, [0, 0, -14]], "rear": [150, 24, 70, 0.67, [-2, 0, -33]],
         "corner": [-40, 8, 85, None, [174, 26, 66], 470], "roof": [-58, 24, 85, None, [72, 160, 56], 620], "yard": [-22, 22, 85, None, [66, 60, 26], 400]}


def _q(z):
    return round(round(z / 0.2) * 0.2, 3)


# the bands: every level its own
SHED_EAVE = dict(layers=[dict(kind="course", h=2.0, orn="cwstuds", role="Rust"), dict(kind="frieze", h=6.0, orn="cwbelts", role="Green")])
OFFICE_JOINT = dict(layers=[dict(kind="course", h=2.0, orn="cwstuds", role="Rust"), dict(kind="course", h=2.4, orn="cwdrill", role="Green"), dict(kind="course", h=1.6, orn="cwweather", role="Buff")])
OFFICE_EAVE = dict(layers=[dict(kind="frieze", h=6.0, orn="cwcalipers", role="Green"), dict(kind="course", h=2.4, orn="cwbolts", role="Rust"), dict(kind="crown", h=7.6, orn="cwparapet", role="Green")])
TOWER_JOINT = dict(layers=[dict(kind="course", h=2.4, orn="cwrack", role="Green"), dict(kind="course", h=1.6, orn="cwsill", role="Rust")])
TOWER_EAVE = dict(layers=[dict(kind="frieze", h=5.4, orn="cwspanners", role="Green"), dict(kind="crown", h=6.0, orn="cwcams", role="Rust")])
JOINT, EAVE = OFFICE_JOINT, OFFICE_EAVE
HJ = lambda sp: _q(sum(x["h"] for x in sp["layers"]))

T = 3.0
ZF, HT = 2.0, 8.0                                    # the ground plate; the red tile base (the change of filament)
SX0, SX1, SY0, SY1 = 5.0, 245.0, 98.0, 228.0         # the works
OX0, OX1, OY0, CH = 159.0, 245.0, 12.0, 20.0         # the office, its corner cut off
TX0, TX1, TY0 = 121.0, 159.0, 63.0                   # the tower; both run back to the works' front wall
YB = SY0 + T
ZT, RC, ZV, ZP = 46.0, 2.0, 54.0, 84.0               # wall top, the red course, the valleys, the peaks
ZO2, ZOF, ZOW, ZPAR = 52.0, 85.0, 91.0, 101.0        # the office: upper wall's foot, frieze, wall top, parapet
ZB1, ZB2, ZTF, ZTW = 80.0, 84.0, 104.6, 114.0        # the tower: its second joint, frieze, wall top
S1, RJ, ZE, ZW = ZT, HJ(OFFICE_JOINT), ZOW, ZTW
P, N = 40.0, 6                                       # the teeth
DOCK = 14.8


def _r(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


SHED = Block("shed", _r(SX0, SY0, SX1, SY1), ZF, ZT)
OFFICE = Block("office", [(OX0 + CH, OY0), (OX1, OY0), (OX1, YB), (OX0, YB), (OX0, OY0 + CH)], ZF, ZOW)
TOWER = Block("tower", _r(TX0, TY0, TX1, YB), ZF, ZTW)
SAW = Block("saw", _r(SX0, SY0, SX1, SY1), ZT + RC, ZP)
BLOCKS = [OFFICE, SHED, TOWER, SAW]
OT = cs_union([OFFICE.cs, TOWER.cs])
GP = cs_union([SHED.cs, OT])
CSH, COF, CTW = off(SHED.cs, -T), off(OFFICE.cs, -T), off(TOWER.cs, -T)
CELLS = CSH + COF + CTW


# ================================================================== openings
def _edge(blk, nx, ny):
    return max(range(len(blk.pts)), key=lambda i: float(blk.facades()[i].n @ np.array([nx, ny])))


YS = [SY0 + 32.5 * (k + 0.5) for k in range(4)]
YP = [SY0 + 32.5 * k for k in (1, 2, 3)]
XK = [SX0 + P * k for k in range(N + 1)]
RAIN = [("s", XK[1]), ("s", XK[2])] + [("n", XK[k]) for k in (1, 2, 3, 4)]
OEAST = (27.0, 56.5, 86.0)
D45 = (-math.sqrt(0.5), -math.sqrt(0.5))
CM = (OX0 + CH / 2, OY0 + CH / 2)
NUTX, NUTZ = 16.6, 11.6
ZS1 = 19.4                                           # the shop windows' sill


def _ops():
    out = []

    def add(blk, n, pt, z, sp, name, fam, col, wall, kind="window"):
        i = _edge(blk, *n)
        f = blk.facades()[i]
        o = Opening(blk, i, float((np.array(pt, float) - f.p0) @ f.u), _q(z - blk.z0), sp, name, kind)
        o.fam, o.col, o.wall = fam, col, wall
        out.append(o)
    W, B = "Windows_Green", "Windows_Rust"
    ws = F.window_shop()
    k = 0
    for n, pts in (((0, -1), [(65.0, SY0)]), ((-1, 0), [(SX0, y) for y in YS]), ((1, 0), [(SX1, y) for y in YS]), ((0, 1), [(x, SY1) for x in (25.0, 105.0, 185.0)])):
        for p in pts:
            k += 1
            add(SHED, n, p, ZS1, ws, f"WINDOW-shop-{k}", "WINDOW-shop", W, "W1")
    ds = F.door_shop()
    for k, (n, p) in enumerate([((0, -1), (25.0, SY0)), ((0, -1), (105.0, SY0)), ((0, 1), (65.0, SY1)), ((0, 1), (145.0, SY1))]):
        add(SHED, n, p, DOCK + 0.4, ds, f"DOOR-dock-{k + 1}", "DOOR-dock", B, "W1", "door")
    wb = F.window_belt()
    face = [((0, -1), (196.0, OY0)), ((0, -1), (228.0, OY0)), ((-1, 0), (OX0, 47.6))] + [((1, 0), (OX1, y)) for y in OEAST]
    for k, (n, p) in enumerate(face):
        add(OFFICE, n, p, 14.6, wb, f"WINDOW-office-{k + 1}", "WINDOW-office", W, "W1")
    add(OFFICE, D45, CM, ZF + 0.6, F.door_office(), "DOOR-office", "DOOR-office", B, "W1", "door")
    wc = F.window_caliper()
    for k, (n, p) in enumerate(face + [(D45, CM)]):
        add(OFFICE, n, p, 60.8, wc, f"WINDOW-drafting-{k + 1}", "WINDOW-drafting", W, "W2")
    add(TOWER, (0, -1), (140.0, TY0), ZF + 0.6, F.door_time(), "DOOR-time", "DOOR-time", B, "W1", "door")
    wd = F.window_drill(h=19.0)
    for k, (n, p) in enumerate((((0, -1), (140.0, TY0)), ((-1, 0), (TX0, 80.6)))):
        add(TOWER, n, p, 55.4, wd, f"WINDOW-tower-{k + 1}", "WINDOW-tower", W, "W2")
    wn = F.window_nut()
    add(TOWER, (-1, 0), (TX0, 73.4), 29.0, wn, "WINDOW-nut-10", "WINDOW-nut", W, "W1")
    for k, (n, y, i) in enumerate([(-1, SY0, i) for i in range(3)] + [(1, SY1, i) for i in range(6)]):
        add(SAW, (0, n), (XK[i] + NUTX, y), ZV + NUTZ, wn, f"WINDOW-nut-{k + 1}", "WINDOW-nut", W, "S" if n < 0 else "N")
    return out


OPENINGS = _ops()


def _cuts(wall):
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["cut"]), -T - 1.6, 4.0)) for o in OPENINGS if o.wall == wall])


def _lands(wall, g=0.3):
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["landing"]).offset(g, JoinType.Miter, 4.0), 0.0, 5.0)) for o in OPENINGS if o.wall == wall])


_N = {"w": (-1, 0), "e": (1, 0), "s": (0, -1), "n": (0, 1), "c": D45}


def _face(k, x, y, z):
    n = np.array([*_N[k], 0.0])
    return frame([x, y, z], [-n[1], n[0], 0.0], [0, 0, 1], n)


_P = lambda w, h: rect(-w / 2, 0, w / 2, h)


def _two(kit, name, c1, c2, lo, hi, t, A, group, key=None, P=None):
    """A piece in two colours, one over the other at ``t``, drawn flat and set up with ``A``."""
    kit.add(name, c1, (lo + hi).transform(A), P=inv34(A) if P is None else P, key=key, group=group, change=(t, c2),
            render=[(c1, (lo + hi).trim_by_plane([0, 0, -1.0], -t).transform(A)), (c2, hi.trim_by_plane([0, 0, 1.0], t).transform(A))])


def _sign(kit, name, board, relief, A, t=1.2, r=0.8, group="signs", key=None, c1="Green", c2="Buff"):
    _two(kit, name, c1, c2, ext(board, 0.0, t), ext(relief ^ board, t - 0.01, _q(t + r)), t, A, group, key)


def _place(kit, wall, group="inserts"):
    for o in OPENINGS:
        if o.wall == wall:
            world, P_, zones = O.place(o.spec, o.local_frame(), o.col, o.col, "Glass")
            kit.add(o.name, o.col, world, P=P_, key=o.fam, group=group, render=zones)


# ================================================================== the walls
TILES = [(o.facade, o.u) for o in OPENINGS if o.fam == "WINDOW-shop" and abs(o.facade.n[0]) > 0.5]      # (docks stand before the others)
TILEZ = ZF + HT + 0.4
PLAQ = [("w", SX0, y) for y in YP] + [("e", SX1, y) for y in YP]
CLOCKS = [("s", (TX0 + TX1) / 2, TY0), ("w", TX0, (TY0 + YB) / 2), ("n", (TX0 + TX1) / 2, YB)]
ZCL = 94.2
TIME = _face("s", 140.0, TY0, 32.2)
BD_T = (27.0, 13.0)
PW, CHASE = 7.4, 3.9


def _brick(blk, z0, z1, wall, edges, hide, d=0.3):
    out = []
    for n in edges:
        f = blk.facades()[_edge(blk, *n)]
        out.append(f.place(F.tilebrick(rect(0.2, z0 - f.zb, f.L - 0.2, z1 - f.zb), z0 - f.zb, d, u0=f.L / 2)))
    return many(out) - _lands(wall) - hide


def _shelf(cs, z, d=1.0, h=1.2):
    """A dressed string that a frieze strip stands on: its top at z, sloped underneath."""
    return many([slab(off(cs, 0.2 * (k + 1)), z - h + 0.2 * k, z + 0.001 * (k < 4)) for k in range(int(round(d / 0.2)))])


def _lip(cell, z, h, reach=2.0, wide=1.8):
    return ledge(cell, z, reach) + slab(off(cell, -0.15) - off(cell, -wide), z - 0.01, z + h)


def _piers():
    """The works' piers: (solid, the plan they cover, grown a little)."""
    h = ZT - ZF
    out, keep = [], []

    def put(k, x, y, w, chase=0.0, d=(1.0, 1.6)):
        A = _face(k, x, y, ZF)
        out.append(F.pier(w, h, d, chase=chase).transform(A))
        bl = ext(rect(-w / 2 - 0.6, 0, w / 2 + 0.6, HT - 0.8), -0.05, d[1] + 0.6) + ext(rect(-w / 2 - 0.2, 0, w / 2 + 0.2, HT), -0.05, d[1] + 0.2)
        out.append((bl - (ext(rect(-chase / 2, 0, chase / 2, 99), 0.0, 9.0) if chase else M())).transform(A))
        keep.append(ext(rect(-w / 2 - 0.3, -1, w / 2 + 0.3, h + 1), 0.0, 9.0).transform(A))
    for y in YP:
        put("w", SX0, y, 6.4)
        put("e", SX1, y, 6.4)
    c = 3.2
    for k, x, y in (("w", SX0, SY0 + c), ("w", SX0, SY1 - c), ("e", SX1, SY1 - c), ("s", SX0 + c, SY0), ("n", SX0 + c, SY1), ("n", SX1 - c, SY1)):
        put(k, x, y, 6.4)
    for k, x in RAIN:
        put(k, x, SY0 if k == "s" else SY1, PW, CHASE, (1.0, 1.8))
    put("n", XK[5], SY1, 6.4)
    # the corners filled, so the piers of two faces meet
    for x, y, sx, sy in ((SX0, SY0, -1, -1), (SX0, SY1, -1, 1), (SX1, SY1, 1, 1)):
        a, b = sorted((x, x + sx * 1.0)), sorted((y, y + sy * 1.0))
        out.append(box([a[0], b[0], ZF], [a[1], b[1], ZT]))
        a, b = sorted((x, x + sx * 2.2)), sorted((y, y + sy * 2.2))
        out.append(box([a[0], b[0], ZF], [a[1], b[1], ZF + HT - 0.8]))
    return many(out), many(keep)


def _strips(blk, corners, z0, z1, w=3.4, d=0.8):
    """Plain pilasters at a block's corners, wrapped round: ``corners`` = [(normal, 0 or 1 end)]."""
    out, keep = [], []
    for n, e in corners:
        f = blk.facades()[_edge(blk, *n)]
        a, b = (-d, w) if e == 0 else (f.L - w, f.L + d)
        j = cs_union([rect(-9, v, 999, v + 0.2) for v in np.arange(4.6, z1 - z0 - 1, 4.8)])
        s = rect(a, 0, b, z1 - z0)
        g = ext(s, -0.05, d) - ext(j, d - 0.4, 9.0)
        A = f.A.copy()
        A[:, 3] = f.world(0.0, z0 - f.zb, 0.0)
        out.append(g.transform(A))
        keep.append(ext(rect(a - 9 if e == 0 else a - 0.2, -1, b + 0.2 if e == 0 else b + 9, z1 - z0 + 1), -0.01, 9.0).transform(A) if False else ext(rect(max(a, 0.0) - (0.2 if e else 1.0), -1, min(b, f.L) + (1.0 if e else 0.2), z1 - z0 + 1), 0.0, 0.79).transform(A))
    return many(out), many(keep)


OCORN = [((0, -1), 0), ((0, -1), 1), (D45, 0), (D45, 1), ((-1, 0), 1), ((1, 0), 0)]
SHEDB = box([SX0 - 9, SY0 - 0.001, 0], [SX1 + 9, SY1 + 9, 200])
ONSHED = box([TX0 - 9, SY0 - 1.35, 0], [TX0 + 0.001, 300, 200])


def walls(kit, keep):
    # ---- the ground floor of all three, one part
    m = slab(GP - CELLS, ZF, ZT)
    ps, pk = _piers()
    st, sk = _strips(OFFICE, OCORN, ZF, ZT)
    ts, tk = _strips(TOWER, [((0, -1), 0), ((0, -1), 1), ((-1, 0), 1)], ZF, ZT)
    tb = TOWER.solid(0.02)
    of = OFFICE.solid(0.02)
    st, ts = st - tb - SHED.solid(0.0), ts - of - SHED.solid(0.0)
    pl = many([slab(off(GP, 1.0), ZF, ZF + HT - 0.6)] + [slab(off(GP, 1.0 - 0.2 * k), ZF + HT - 0.8 + 0.2 * k, ZF + HT - 0.6 + 0.2 * k) for k in range(1, 4)]) - slab(GP, 0, 99)
    jt = []
    for q in GP.to_polygons():                                                           # big glazed tiles, two courses
        for f in facades_of(q, 0.0):
            n = max(1, int(round(f.L / 6.0)))
            for r, (a, b) in enumerate(((0.0, ZF + 3.8), (ZF + 3.8, ZF + 6.8))):
                jt += [f.place(box([f.L * (k + 0.5 * r) / n - 0.2, 0.6, a], [f.L * (k + 0.5 * r) / n + 0.2, 3.0, b]).transform(np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]]))) for k in range(0 if r else 1, n)]
            jt.append(f.place(ext(rect(-2, ZF + 3.7, f.L + 2, ZF + 3.9), 0.6, 3.0)))
    pl = pl - many(jt)
    tiles = many([f.place(ext(rect(u - 7.0, TILEZ - ZF, u + 7.0, TILEZ - ZF + 6.4), 0.0, 5.0)) for f, u in TILES])
    pbox = ext(_P(26.9, 45.0).translate((0, -0.5)), 0.0, 5.0).transform(_face("c", *CM, ZF))
    tsign = ext(_P(BD_T[0] + 0.4, BD_T[1] + 0.4).translate((0, -0.2)), 0.0, 5.0).transform(TIME)
    zs = ZF + HT
    hide = pk + tiles
    m = m + pl + ps + st + ts
    m = m + _brick(SHED, zs, ZT, "W1", [(0, -1), (-1, 0), (1, 0), (0, 1)], hide + OT_(0.02))
    m = m + _brick(OFFICE, zs, ZT, "W1", [(0, -1), D45, (-1, 0), (1, 0)], sk + tb + pbox + SHED.solid(0.02))
    m = m + _brick(TOWER, zs, ZT, "W1", [(0, -1), (-1, 0)], tk + of + tsign + SHED.solid(0.02))
    m = m - _cuts("W1") - (_lands("W1") - slab(GP, 0, 99)) - pbox
    m = m + _lip(COF, ZT, RJ + 1.2) + _lip(CTW, ZT, RJ + 1.2)
    inner = box([TX0 + 0.1, YB - 1, 0], [SX1, YB + 9, 99])
    lp = _lip(CSH, ZT, RC + 1.6)
    m = m + (lp - inner) + (ledge(CSH, ZT, 3.2) ^ box([TX0 - 2, YB - 1, 0], [SX1, YB + 3.2, 99]))
    m = m.trim_by_plane([0, 0, 1.0], ZF)
    kit.add("WALLS-1", "Rust", m, group="walls", change=(HT, "Buff"),
            render=[("Rust", m.trim_by_plane([0, 0, -1.0], -(ZF + HT))), ("Buff", m.trim_by_plane([0, 0, 1.0], ZF + HT))])
    keep.append(m)
    # ---- the upper floor, office and tower, one part
    m = slab(OFFICE.cs - COF, ZO2, ZOW) + slab(TOWER.cs - CTW, ZO2, ZB1)
    st, sk = _strips(OFFICE, OCORN, ZO2, ZOF - 1.2)
    ts, tk = _strips(TOWER, [((0, -1), 0), ((0, -1), 1), ((-1, 0), 1)], ZO2, ZB1)
    zz = 200.0
    tb, of = slab(off(TOWER.cs, 0.02), 0, ZB1), slab(off(OFFICE.cs, 0.02), 0, zz)
    m = m + ((st + _brick(OFFICE, ZO2, ZOF - 1.2, "W2", [(0, -1), D45, (-1, 0), (1, 0), (0, 1)], sk + tb)) - tb - box([TX0, 0, ZB1 - 0.01], [TX1 + 0.01, YB + 1, 99]))
    m = m + ((ts + _brick(TOWER, ZO2, ZB1, "W2", [(0, -1), (-1, 0), (0, 1)], tk + of)) - of)
    m = m + (_shelf(OFFICE.cs, ZOF) - slab(OFFICE.cs, 0, zz) - slab(rect(0, TY0 - 1.0, TX1, 300), 0, zz))
    m = m - (many([ONSHED, box([TX0 - 9, YB + 0.31, 0], [SX1 + 9, 300, zz])]) ^ box([0, 0, 0], [300, 300, ZP]))
    m = m - _cuts("W2") + _lip(CTW, ZB1, HJ(TOWER_JOINT) + 1.2) + ledge(COF, ZOW - 3.0, 2.4)
    m = m + slab(off(COF, 0.05) - off(COF, -0.4), ZOW - 3.0, ZOW - 0.8)
    kit.add("WALLS-2", "Buff", m, group="walls")
    # ---- the clock stage
    m = slab(TOWER.cs - CTW, ZB2, ZTW)
    ts, tk = _strips(TOWER, [((0, -1), 0), ((0, -1), 1), ((-1, 0), 0), ((-1, 0), 1), ((0, 1), 0), ((0, 1), 1)], ZB2, ZTF - 1.2)
    cb = F.clock()[0].offset(0.25, JoinType.Miter, 3.0)
    beds = many([ext(cb, 0.0, 5.0).transform(_face(k, x, y, ZCL)) for k, x, y in CLOCKS])
    low = box([TX1 - 0.001, 0, 0], [300, 300, ZPAR + 0.6])
    m = m + ((ts + _brick(TOWER, ZB2, ZTF - 1.2, "T3", [(0, -1), (-1, 0), (0, 1), (1, 0)], tk + beds)) - low - beds)
    m = m + (_shelf(TOWER.cs, ZTF) - slab(TOWER.cs, 0, zz)) + ledge(CTW, ZTW - 4.0, 2.4)
    kit.add("WALLS-tower", "Buff", m, group="walls")
    _place(kit, "W1")
    _place(kit, "W2")
    # ---- the terracotta let into them
    b, g = F.tile_panel()
    for k, (f, u) in enumerate(TILES):
        A = f.A.copy()
        A[:, 3] = f.world(u, TILEZ - ZF + 0.1, 0.0)
        _sign(kit, f"TILE-{k + 1}", b, g, A, group="inserts", key="TILE")
    b, g = F.plaque_drill()
    for k, (n, x, y) in enumerate(PLAQ):
        A = _face(n, x + _N[n][0] * 1.6, y, 31.0)
        _sign(kit, f"PLAQUE-{k + 1}", b, g, A, group="inserts", key="PLAQUE")
    b, g = F.clock()
    for k, (n, x, y) in enumerate(CLOCKS):
        _sign(kit, f"CLOCK-{k + 1}", b, g, _face(n, x, y, ZCL), group="signs", key="CLOCK", c1="Buff", c2="Green")
    lo, hi, _ = F.portal(next(o.spec for o in OPENINGS if o.name == "DOOR-office"))
    _two(kit, "PORTAL", "Green", "Buff", lo, hi, 2.4, _face("c", *CM, ZF), "doors")
    lo, hi = F.rain_head(40.4)
    for k, (n, x) in enumerate(RAIN):
        _two(kit, f"RAINHEAD-{k + 1}", "Green", "Buff", lo, hi, 2.4, _face(n, x, SY0 if n == "s" else SY1, ZV + 1.4 - 40.4), "roof", key="RAINHEAD")


def OT_(g):
    return OFFICE.solid(g) + TOWER.solid(g)


# ================================================================== the bands
def _strip(kit, name, rl, blk, n, z, h, key, over=0.0, cut=None, group="bands", a=0.0, b=None):
    f = blk.facades()[_edge(blk, *n)]
    b = f.L if b is None else b
    L = b - a + 2 * over
    bd = rect(0.0, 0.05, L, h - 0.05)
    A = f.A.copy()
    A[:, 3] = f.world(a - over, z - f.zb, 0.0)
    _sign(kit, name, bd, rl(L, h) ^ rect(0.4, 0.4, L - 0.4, h - 0.35), A, group=group, key=key)


def bands(kit, keep):
    pipes = many([box([x - CHASE / 2, SY0 - 9 if n == "s" else SY1, 0], [x + CHASE / 2, SY0 if n == "s" else SY1 + 9, 99]) for n, x in RAIN])
    heads = many([box([x - 2.8, SY0 - 9 if n == "s" else SY1, 0], [x + 2.8, SY0 if n == "s" else SY1 + 9, 99]) for n, x in RAIN])
    kit.add("COURSE-red", "Rust", ring(GP, CELLS, ZT, RC, F.rl_studs, base=0.4) - pipes - heads, group="bands")
    behind = box([0, YB, 0], [300, 300, 200]) + ONSHED
    kit.add("BAND-drill", "Green", ring(OT, COF + CTW, ZT + RC, 2.4, F.rl_drill, base=0.2) - behind, group="bands")
    kit.add("BAND-weathering", "Buff", ring(OT, COF + CTW, ZT + RC + 2.4, 1.6, cap=[1.2, 1.4, 1.6, 1.8, 1.6, 1.4, 1.0, 0.6]) - behind, group="bands")
    # ---- the tower's second joint
    tow = slab(off(OFFICE.cs, 0.1), 0, 200) + behind + box([TX1 + 0.001, 0, 0], [300, 300, 200])
    kit.add("BAND-rack", "Green", ring(TOWER.cs, CTW, ZB1, 2.4, F.rl_rack, base=0.2) - tow, group="bands")
    kit.add("BAND-sill", "Rust", ring(TOWER.cs, CTW, ZB1 + 2.4, 1.6, cap=[0.4, 0.8, 1.2, 1.4, 1.4, 1.2, 0.8, 0.4]) - tow, group="bands")
    # ---- the office's eave
    LF = {n: OFFICE.facades()[_edge(OFFICE, *n)].L for n in ((0, -1), (0, 1))}
    for n, tag, a, b in (((0, -1), "front", 0.0, LF[(0, -1)] + 1.2), (D45, "corner", 0.0, None), ((-1, 0), "west", YB - TY0 + 1.0, None), ((1, 0), "east", 0.0, None), ((0, 1), "rear", -1.2, LF[(0, 1)] - 0.15)):
        _strip(kit, "FRIEZE-office-" + tag, F.frieze_office, OFFICE, n, ZOF, 6.0, "FRIEZE-office-" + tag, a=a, b=b)
    tb = slab(off(TOWER.cs, 0.15) + rect(TX0, TY0 - 1.0, TX1 + 0.1, TY0) + rect(TX0 - 9, YB - 0.1, TX1 + 0.15, YB + 9), 0, 200)
    kit.add("BAND-bolts", "Rust", ring(OFFICE.cs, off(COF, 0.2), ZOW, 2.4, F.rl_bolts, base=1.0) - tb, group="bands")
    cr = ring(OFFICE.cs, off(COF, 0.2), ZOW + 2.4, 2.6, cap=[2.0, 2.2, 2.4, 2.6, 2.6, 2.6, 2.6, 2.4, 2.0, 1.6, 1.2, 0.8, 0.2])
    cr = cr + slab(OFFICE.cs - off(COF, 0.2), ZOW + 4.9, ZPAR - 1.2) + many([slab(off(OFFICE.cs, e) - off(COF, 0.2), z, z + 0.201) for e, z in ((0.2, ZPAR - 1.6), (0.4, ZPAR - 1.4), (0.6, ZPAR - 1.2), (0.6, ZPAR - 1.0), (0.6, ZPAR - 0.8), (0.6, ZPAR - 0.6), (0.4, ZPAR - 0.4), (0.2, ZPAR - 0.2))])
    # flutes in the parapet: it stands like a keyed shaft
    fl = []
    for f in OFFICE.facades():
        n = max(2, int(round(f.L / 7.0)))
        fl += [f.place(ext(rect(f.L * (k + 0.5) / n - 2.2, ZOW + 5.6 - ZF, f.L * (k + 0.5) / n + 2.2, ZPAR - 2.2 - ZF), -0.6, 1.0)) for k in range(n)]
    cr = cr - (many(fl) - ext(_P(24.0, 20.0), -5, 5).transform(_face("c", *CM, ZOW)))
    b, g = F.emblem()
    ec = ext(b.offset(0.25, JoinType.Miter, 3.0), 0.0, 5.0).transform(_face("c", *CM, ZOW + 5.0))
    kit.add("CROWN-office", "Green", cr - tb - ec, group="bands")
    _sign(kit, "EMBLEM", b, g, _face("c", *CM, ZOW + 5.0), group="signs", t=1.2)
    # ---- the tower's eave
    for n, tag in (((0, -1), "end"), ((0, 1), "end"), ((-1, 0), "side"), ((1, 0), "side")):
        nm = {(0, -1): "front", (0, 1): "rear", (-1, 0): "west", (1, 0): "east"}[n]
        _strip(kit, "FRIEZE-tower-" + nm, F.frieze_tower, TOWER, n, ZTF, 5.4, "FRIEZE-tower-" + tag, over=1.2 if tag == "end" else 0.0)
    out = [slab(off(TOWER.cs, 4.0) - off(CTW, 0.2), ZTW, ZTW + 1.2), slab(off(TOWER.cs, 3.8) - off(CTW, 0.2), ZTW + 1.19, ZTW + 1.4), slab(off(TOWER.cs, 3.6) - off(CTW, 0.2), ZTW + 1.39, ZTW + 1.6), slab(off(TOWER.cs, 3.4) - off(CTW, 0.2), ZTW + 1.59, ZTW + 2.0)]
    out += [slab(off(TOWER.cs, 0.75 + 0.2 * k) - off(TOWER.cs, 0.15), ZTW - 1.0 + 0.2 * k, ZTW - 0.8 + 0.2 * k + 0.001) for k in range(5)]
    cam = F.bracket(3.8, 3.4)
    for f in TOWER.facades():
        n = 7
        for k in range(n):
            u = 1.0 + (f.L - 2.0) * k / (n - 1)
            A = np.array([[0, 0, 1.0, u - 0.9], [0, 1.0, 0, ZTW - 3.8 + 0.01 - ZF], [1.0, 0, 0, 0.0]])
            out.append(f.place(M.extrude(cam ^ rect(0.15, -1, 9, 9), 1.8).transform(A)))
    kit.add("CROWN-tower", "Rust", many(out), P=print_flip(), group="bands")


# ================================================================== the teeth
def _tooth(k):
    x = XK[k]
    return (x + 5.4, ZV), (x + 9.4, ZP), (x + 12.0, ZP), (x + 36.0, ZV + 3.6), (x + 36.0, ZV)


def saw_cs(xa, xb, zb):
    """The end wall of the works above its red course: a band, then the teeth it shows between xa and xb."""
    pts = [(xa, zb), (xb, zb), (xb, ZV)]
    for k in range(N - 1, -1, -1):
        a, b, c, d, e = _tooth(k)
        pts += [e, d, c, b, a]
    pts += [(XK[0], ZV)]
    full = cs_union([rect(XK[0], zb, XK[N], ZV)] + [poly([_tooth(k)[i] for i in (0, 4, 3, 2, 1)]) + rect(_tooth(k)[0][0], ZV - 0.1, _tooth(k)[4][0], ZV + 0.01) for k in range(N)])
    return full ^ rect(xa, zb, xb, 200)


def _light_frame(k, y1):
    e = np.array([4.0, 30.0]) / math.hypot(4.0, 30.0)
    x = XK[k] + 5.4 + 4.0 * 1.2 / 30.0
    return frame([x, y1, ZV + 1.2], [0, -1.0, 0], [e[0], 0, e[1]], [-e[1], 0, e[0]])


def _slope_frame(k, y0):
    e = np.array([-24.0, 26.4]) / math.hypot(24.0, 26.4)
    x, z = XK[k] + 36.0, ZV + 3.6
    return frame([x - e[0] * 2.68, y0, z - e[1] * 2.68], [0, 1.0, 0], [e[0], 0, e[1]], [e[1], 0, -e[0]])


def _along(cs, y0, y1):
    return M.extrude(cs, y1 - y0).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, y1], [0, 1.0, 0, 0]]))


YI = YB + 0.5                                        # where the teeth behind the office begin


def teeth(kit, keep):
    # ---- the two end walls, printed flat: brick, belts and copings; the plain one inside behind the office
    walls_ = []
    for tag, n, y, xa, xb in (("front", "s", SY0, SX0, TX0 - 0.1), ("rear", "n", SY1, SX0, SX1)):
        cs = saw_cs(xa, xb, ZT + RC)
        ops = [o for o in OPENINGS if o.wall == n.upper()]
        s = 1 if n == "s" else -1
        cut = cs_union([o.spec["cut"].translate((s * (XK[0] + 0) * 0 + s * (o.facade.p0[0] + o.facade.u[0] * o.u), ZV + NUTZ)) for o in ops])
        land = cs_union([o.spec["landing"].offset(0.3, JoinType.Miter, 4.0).translate((s * (o.facade.p0[0] + o.facade.u[0] * o.u), ZV + NUTZ)) for o in ops])
        if s < 0:
            cs = cs.mirror((1.0, 0.0))
        bed = cs_union([rect(s * x - 4.75, ZT, s * x + 4.75, ZV + 9) for q, x in RAIN if q == n])
        A = frame([0, y, 0], [s * 1.0, 0, 0], [0, 0, 1], [0, -s * 1.0, 0])
        bnd = rect(-300, ZT + RC, 300, ZV)
        rake = cs - (cs + bnd).offset(-1.7, JoinType.Miter, 4.0) - bnd - rect(-300, ZV, 300, ZV + 0.8)
        b = cs.bounds()
        body = ext(cs, -T, 0.0) + (F.tilebrick(cs - bnd - rake.offset(0.25, JoinType.Miter, 4.0) - land - bed, ZV + 0.4, 0.4, h=1.4, u0=s * XK[1], jh=0.4))
        body = body + ext((bnd ^ cs) - bed, -0.05, 0.4) + ext(rake - land - bed, -0.05, 0.4)
        L = b[2] - b[0]
        rl = F.belts(L - 0.8, 5.4, 11.4).translate((b[0] + 0.4, ZT + RC + 0.3)) - bed
        gr = (rl + (rake.offset(-0.1, JoinType.Miter, 4.0) - land - bed)) ^ cs
        c_ = ext(cut, -9, 9)
        _two(kit, "SAW-" + tag, "Buff", "Green", (body - c_).translate([0, 0, T]), (ext(gr, 0.39, 1.2) - c_).translate([0, 0, T]), 3.4, _shift(A, -T), "teeth", P=inv34(A))
        walls_.append(_along(cs if s > 0 else cs.mirror((1.0, 0.0)), min(y, y - (-s) * T), max(y, y - (-s) * T)))
        _place(kit, n.upper(), group="teeth")
    ci = saw_cs(TX0 + 0.4, SX1 - T - 0.2, ZT)
    h = cs_union([circle((XK[k] + 16.4, ZV + 9.6), 7.0, 32) for k in (3, 4, 5)] + [rect(XK[k] + 13, ZT + 2.4, XK[k] + 30, ZT + 5.6) for k in (3, 4, 5)])
    inn = _along(ci - h, YI, YI + 2.4)
    A = frame([0, YI + 2.4, 0], [-1, 0, 0], [0, 0, 1], [0, 1, 0])
    kit.add("SAW-inner", "Buff", inn, P=inv34(A), group="teeth")
    walls_.append(_along(ci, YI, YI + 2.4))
    ends = many(walls_)
    # ---- the rails along the two sides, belts on them
    for tag, n, x, y0 in (("west", "w", SX0, YB + 0.15), ("east", "e", SX1, YB + 0.5)):
        y1 = SY1 - T - 0.15
        A = _face(n, x, y1 if n == "w" else y0, ZT + RC)
        L, H = y1 - y0, ZV - ZT - RC
        cs = rect(0, 0, L, H)
        gr = F.belts(L - 0.8, 5.4, 11.4).translate((0.4, 0.3))
        _two(kit, "RAIL-" + tag, "Buff", "Green", ext(cs, 0.0, T + 0.4), ext(gr, T + 0.39, T + 1.2), 3.4, _shift(A, -T), "teeth")
    # ---- gutters
    for k in range(N + 1):
        X = XK[k]
        ln = lambda d: 4.0 * d / 30.0
        y0, y1 = (SY0, SY1) if k < 3 else (YI, SY1)
        fl = 1.2
        parts = []
        if k > 0:
            parts.append(poly([(X - 3.9, 0), (X - 2.7, 0), (X - 2.7, 2.1), (X - 3.9, 3.4)]))
        if k < N:
            f0 = X + 5.4 - 2.55                                                           # the light's face, leaning back
            parts.append(poly([(f0 - 1.3, 0), (f0 + 0.05, 0), (f0 + ln(3.4), 3.4), (f0 - 0.9 + ln(3.4), 3.4), (f0 - 1.3, 2.6)]))
            parts.append(poly([(X + 5.4 + 0.12, 0), (X + 5.4 + 1.3, 0), (X + 5.4 + 1.3 + ln(2.6), 2.6), (X + 5.4 + 0.12 + ln(2.6), 2.6)]))
        if k == 0:
            parts.append(poly([(X - 1.6, 0.6), (X - 1.0, 0.0), (X + 3.0, 0), (X + 3.0, 2.0), (X - 1.0, 2.0), (X - 1.6, 1.4)]))
            parts.append(rect(X + 0.6, 0, X + 6.6, fl))
        elif k == N:
            parts.append(rect(X - 3.9, 0, X + 1.4, fl))
            parts.append(poly([(X - 0.2, 0), (X + 1.4, 0), (X + 2.2, 0.8), (X + 2.2, 3.4), (X + 1.0, 3.4), (X + 1.0, 1.2), (X - 0.2, 1.2)]))
        else:
            parts.append(rect(X - 3.9, 0, X + 6.6, fl))
        g = _along(cs_union(parts).translate((0.0, ZV)), y0, y1)
        if k == 0:                                                                       # a sill like a rack over the west wall
            g = g + many([box([X - 0.8, y - 1.0, ZV + 1.99], [X + 0.4, y + 1.0, ZV + 2.8]) for y in F._row(SY1 - SY0, 4.0, 1.0) for y in (y + SY0,)])
        g = g - ends.translate([0, 0, 0]) - (many([w.translate([d, 0, 0]) for w in walls_ for d in (-0.12, 0.12)]))
        kit.add("SILL-west" if k == 0 else f"GUTTER-{k}", "Green", g, key=("SILL-west" if k == 0 else "GUTTER-east" if k == N else "GUTTER-long" if k < 3 else "GUTTER-short"), group="teeth")
    # ---- the north lights, the backs, the caps
    for k in range(N):
        fr = k < 3
        y0 = SY0 if fr else YI
        tag = "long" if fr else "short"
        L = SY1 - y0
        A = _light_frame(k, SY1)
        gl, ir = F.light(L, 30.6)
        top = lambda s: s.transform(A).trim_by_plane([0, 0, -1.0], -ZP)
        kit.add(f"LIGHT-{k + 1}", "Gray", top(gl + ir), P=inv34(A), key="LIGHT-" + tag, group="teeth", change=(0.6, "Green"), render=[("Gray", top(gl)), ("Green", top(ir))])
        ys = SY0 - 2.0 if fr else YI
        A = _slope_frame(k, ys)
        s = F.slope(SY1 + 2.0 - ys, 40.4).transform(A).trim_by_plane([0, 0, -1.0], -ZP)
        if k == 2:
            s = s - box([TX0 - 1.6, 0, 0], [300, YI, 200])
        kit.add(f"SLOPE-{k + 1}", "Rust", s, P=inv34(A), key=f"SLOPE-{'long' if k < 2 else 'notched' if k == 2 else 'short'}", group="teeth")
        yr = SY0 - 1.4 if fr else YB + 3.6
        r = F.ridge(SY1 + 1.4 - yr).translate([XK[k] + 11.3, yr, ZP])
        kit.add(f"RIDGE-{k + 1}", "Green", r, key="RIDGE-" + tag, group="teeth")


def _shift(A, w):
    B = A.copy()
    B[:, 3] = B[:, 3] + B[:, 2] * w
    return B


# ================================================================== the office roof, the sign, the tank
SGD = 29.0                                           # how far the sign stands behind the cut corner
ZDK = ZOW - 3.0
ZSG = 107.0                                          # the foot of the sign, clear over the crest on the parapet


def roofs(kit, keep):
    d = off(COF, -0.5)
    m = slab(d, ZDK, ZDK + 2.0)
    j = cs_union([rect(x - 0.2, 0, x + 0.2, 300) for x in np.arange(OX0 + 9.0, OX1, 11.0)])
    m = m - slab(j ^ d, ZDK + 1.6, ZDK + 3)
    # a hatch and two cowls on the deck, a bed for the sign's seat
    m = m + slab(rect(221, 74, 235, 88), ZDK + 1.9, ZDK + 5.0) + slab(rect(220.4, 73.4, 235.6, 88.6), ZDK + 4.99, ZDK + 6.0) - slab(rect(222.4, 80.8, 233.6, 81.2), ZDK + 5.6, 200)
    m = m + many([F.drum(3.0, 7.0).translate([x, y, ZDK + 1.9]) for x, y in ((177, 84), (196, 88))])
    S = frame([CM[0] - D45[0] * SGD, CM[1] - D45[1] * SGD, 0], [-D45[1], D45[0], 0], [-D45[0], -D45[1], 0], [0, 0, 1])      # u along the board, v back into the roof
    seat = rect(-30.2, -1.5, 30.2, 15.2)
    sl = M.extrude(seat, 0.6).translate([0, 0, ZDK + 1.41]).transform(S)
    m = m - sl
    kit.add("ROOF-office", "Gray", m, group="roof")
    st = F.sign_stand(60.0, ZSG + 15.0 - ZDK - 1.42, 15.0, ZSG - 0.2 - ZDK - 1.42).translate([0, 0, ZDK + 1.42]).transform(S)
    kit.add("SIGN-stand", "Green", st, P=inv34(S), group="signs")
    b, g = F.roof_sign()
    A = _face("c", CM[0] - D45[0] * SGD, CM[1] - D45[1] * SGD, ZSG)
    _sign(kit, "SIGN-roof", b, g, A, t=2.4)
    # ---- the tower: a deck with a seat, the stand, the tank and its roof
    c = ((TX0 + TX1) / 2, (TY0 + YB) / 2)
    z = ZTW - 4.0
    dk = slab(off(CTW, -0.5), z, z + 2.6) - slab(circle(c, 14.5, 72), z + 1.6, z + 9)
    kit.add("ROOF-tower", "Gray", dk, group="roof")
    kit.add("TANK-stand", "Green", F.tank_stand(13.4, 10.0).translate([c[0], c[1], z + 1.62]), group="roof")
    kit.add("TANK", "Walnut", F.tank().translate([c[0], c[1], z + 11.62]), group="roof")
    kit.add("TANK-roof", "Rust", F.tank_roof().translate([c[0], c[1], z + 33.62]), group="roof")


# ================================================================== the docks and the yard
def _signs(kit):
    b = _P(*BD_T)
    for sg in (-1, 1):
        b = b - circle((sg * BD_T[0] / 2, BD_T[1]), 1.6, 20) - circle((sg * BD_T[0] / 2, 0), 1.6, 20)
    g = (b - off(b, -0.6)) + F.text("TIME", 4.6, 0.82, 0.85, 1.3).translate((0, 7.0)) + F.text("CLOCK", 4.6, 0.78, 0.85, 1.0).translate((0, 1.45))
    _sign(kit, "SIGN-time", b, g, TIME)


def dock(x0, y0, x1, y1, side, steps=None):
    """A loading dock: a concrete wall, a deck of planks over it (the second colour), steps at the front or at the
    far end. Returns (concrete, deck)."""
    z1, zd = DOCK, ZF + DKC
    m = box([x0, y0, ZF], [x1, y1, zd])
    y = y0 if side < 0 else y1
    fd = []
    n = 4
    for k in range(n) if steps else ():
        h = (zd - ZF) * (n - k) / (n + 1)
        if steps[0] == "front":
            fd.append(box([steps[1], y0 - 2.6 * (k + 1), ZF], [steps[2], y0 + 0.1 - 2.6 * k, ZF + h]))
        else:
            fd.append(box([x1 - 0.1 + 2.6 * k, steps[1], ZF], [x1 + 2.6 * (k + 1), steps[2], ZF + h]))
    # the concrete swells out at its head to carry the planks' edge
    fd.append(M.hull_points([(x, yy, zz) for x in (x0, x1) for yy, zz in ((y - side * 0.1, zd - 1.6), (y, zd - 1.6), (y + side * 1.4, zd - 0.2), (y + side * 1.4, zd), (y - side * 0.1, zd))]))
    a, b = sorted((y + side * 1.4, y0 if side > 0 else y1))
    dk = box([x0, a, zd], [x1, b, z1])
    g = [box([x - 0.2, y0 - 9, z1 - 0.4], [x + 0.2, y1 + 9, z1 + 1]) for x in np.arange(x0 + 3.0, x1 - 1, 3.0)]
    a, b = sorted((y - side * 1.4, y - side * 1.0))                                       # the stringer along the edge
    g = [q - box([-9, min(b, y + side * 9), 0], [300, max(b, y + side * 9), 99]) for q in g] + [box([x0 - 1, a, z1 - 0.4], [x1 + 1, b, z1 + 1])]
    return m + many(fd), dk - many(g)


def fender(L, bumps, h=9.4):
    """The rub timbers on a dock's face, one flat piece: two long rails, posts between, a pair of thick bumpers at
    every door (``bumps``: their places along it)."""
    n = int(round(L / 14.0))
    ps = [1.3 + (L - 2.6) * k / n for k in range(n + 1)]
    m = ext(rect(0, 0, L, 2.0) + rect(0, h - 2.4, L, h), 0.0, 1.2) + ext(cs_union([rect(u - 1.3, 0, u + 1.3, h) for u in ps]), 0.0, 1.6)
    bl = cs_union([rect(u - 1.9, 0, u + 1.9, h) for u in bumps])
    bolts = cs_union([F.hexa((u, v), 0.8) for u in bumps for v in (1.8, h - 1.8)])
    return m + ext(bl, 0.0, 2.4) + ext(bolts, 2.39, 3.0)


DKC = 11.4                                           # the concrete's height, where the planks begin
GAN = dict(x=62.0, y=50.0, span=24.0, h=34.0)
STACKP = (231.6, 239.0)
POCKET = (209.0, 246.2)
LOADS = [("lathe", 60.0, 50.0, 0.0, (36.0, 13.0)), ("press", 16.0, 62.0, 90.0, (17.0, 12.0)), ("screws", 18.0, 36.0, 90.0, (30.0, 13.0)), ("gears", 100.0, 26.0, 0.0, (33.0, 17.0))]
CRATES = [(0, 47.0, 90.4, 0.0), (1, 80.0, 90.2, 0.0), (1, 96.0, 235.6, 0.0), (0, 24.0, 235.6, 0.0)]
DRUMS = (101.0, 70.0)
WALLX = [(36.0, 78.0), (78.0, 118.0)]


def yard(kit, keep):
    _signs(kit)
    foot = (keep[0] ^ box([0, 0, ZF - 1], [300, 300, DOCK + 0.6])).project().offset(0.2, JoinType.Miter, 3.0)
    for tag, args, st in (("front", (6.0, 84.0, 118.0, 99.0, -1), ("front", 8.0, 19.0)), ("rail", (10.0, 227.0, 184.0, 242.6, 1), ("end", 232.6, 242.6))):
        lo, hi = (q - slab(foot, 0, 99) for q in dock(*args, st))
        kit.add("DOCK-" + tag, "Gray", lo + hi, group="yard", change=(DKC, "Walnut"), render=[("Gray", lo), ("Walnut", hi)])
        if tag == "front":
            A, L, bs = _face("s", 20.0, 84.0, ZF + 0.2), 98.0, [q + d - 20.0 for q in (105.0,) for d in (-6.4, 6.4)] + [4.6]
        else:
            A, L, bs = _face("n", 184.0, 242.6, ZF + 0.2), 174.0, [184.0 - q + d for q in (145.0, 65.0) for d in (-6.4, 6.4)]
        kit.add("FENDER-" + tag, "Walnut", fender(L, bs).transform(A), P=inv34(A), group="yard")
    at = lambda x, y, r=0.0, z=ZF: frame([x, y, z], [math.cos(math.radians(r)), math.sin(math.radians(r)), 0], [-math.sin(math.radians(r)), math.cos(math.radians(r)), 0], [0, 0, 1])
    for nm, x, y, r, (w, d) in LOADS:
        lo = F.skid(rect(-w / 2, -d / 2, w / 2, d / 2))
        hi = {"lathe": F.lathe, "press": F.press, "screws": F.screws,
              "gears": lambda: F.hobgear().translate([-7.6, 0, 0]) + F.hobgear(4.6, 5.0, 12).translate([6.6, 1.6, 0]) + F.hobgear(2.9, 3.4, 9).translate([13.0, -4.0, 0])}[nm]().translate([0, 0, 1.9])
        _two(kit, "SKID-" + nm, "Walnut", "Rust" if nm in ("gears", "screws") else "Green", lo, hi, 2.0, at(x, y, r), "extras")
    for k, (i, x, y, r) in enumerate(CRATES):
        kit.add(f"CRATES-{k + 1}", "Walnut", F.crates(i).rotate([0, 0, r]).translate([x, y, DOCK]), key=f"CRATES-{i}", group="extras")
    kit.add("DRUMS", "Rust", F.drums().translate([*DRUMS, ZF]), group="extras")
    # ---- the gantry
    side = ext(F.gantry_side(GAN["h"]), 0.0, 3.0)
    for k, s in enumerate((-1, 1)):
        A = frame([GAN["x"] + s * GAN["span"] - 1.5, GAN["y"], ZF - 0.6], [0, 1, 0], [0, 0, 1], [1, 0, 0])
        kit.add(f"GANTRY-end-{k + 1}", "Yellow", side.transform(A), P=inv34(A), key="GANTRY-end", group="extras")
    b, u = F.gantry_beam(L=2 * GAN["span"] + 10.0, x=9.0)
    A = frame([GAN["x"], GAN["y"] + 1.5, ZF - 0.6 + GAN["h"] - 2.55], [1, 0, 0], [0, 0, 1], [0, -1, 0])
    kit.add("GANTRY-beam", "Yellow", (ext(b, 0.0, 3.0) + ext(u - _slots(b), 2.99, 3.8)).transform(A), P=inv34(A), group="extras")
    # ---- the yard wall
    for k, (a, b_) in enumerate(WALLX):
        w = box([a + 0.1, 4.6, ZF], [b_ - 0.1, 7.0, ZF + 10.0])
        ps = [box([x - 2.4, 3.8, ZF], [x + 2.4, 7.8, ZF + 11.0]) for x in ([a + 2.5, (a + b_) / 2] if k == 0 else [a + 20.0, b_ - 2.5])]
        gro = [box([a, y0, z], [b_, y0 + 1.2, z + 0.2]) for z in np.arange(ZF + 2.0, ZF + 9, 1.6) for y0 in (3.8, 6.6)]
        pan = [box([a + (b_ - a) * i / 6 + 0.1, y0, ZF + 2.4], [a + (b_ - a) * i / 6 + 0.5, y0 + 0.4 , ZF + 9]) for i in range(1, 6) for y0 in (4.6, 6.6)]
        body = many([w] + ps) - many(gro + pan)
        cap = box([a + 0.1, 4.2, ZF + 10.0], [b_ - 0.1, 7.4, ZF + 11.2]) + many([M.hull_points([(x + sx * q, 5.8 + sy * (q - 0.4), z) for sx in (-1, 1) for sy in (-1, 1) for q, z in ((2.8, ZF + 11.0), (2.8, ZF + 12.2), (1.2, ZF + 13.8))]) for x in ([a + 2.8, (a + b_) / 2] if k == 0 else [a + 20.0, b_ - 2.8])])
        lo, hi = body.trim_by_plane([0, 0, -1.0], -(ZF + 10.0)), cap + body.trim_by_plane([0, 0, 1.0], ZF + 10.0)
        kit.add(f"YARDWALL-{k + 1}", "Buff", lo + hi, group="extras", change=(10.0, "Green"), render=[("Buff", lo), ("Green", hi)])
    # ---- behind: the stack, the coal pocket
    p = kit.add("STACK", "Buff", F.stack(112.0).translate([*STACKP, ZF]), group="extras")
    p.foot = peel_foot
    kit.add("COAL-pocket", "Walnut", F.coal_pocket(24.0, 14.6, 30.0).rotate([0, 0, 180]).translate([*POCKET, ZF]), group="extras")
    kit.add("COAL", "Black", F.coal(19.7, 10.3).translate([POCKET[0], POCKET[1] - 7.3, ZF + 25.0]), group="extras")


def _slots(b):
    """Where the beam sits in the two ends its raised irons stop."""
    s = GAN["span"]
    return cs_union([rect(sg * s - 2.0, -9, sg * s + 2.0, 9) for sg in (-1, 1)])


# ================================================================== the ground
GX0, GX1, GY0, GY1 = 3.0, 247.0, 3.0, 248.0


def base(kit, keep):
    land = rect(GX0, GY0, GX1, GY1)
    cells = [c for q in (COF, CTW, CSH) for c in q.decompose()]
    inn = [off(COF, -5.0), off(CTW, -5.0), off(CSH, -5.0)]
    under = [rect(12.0, 88.0, 112.0, 94.0)]                                                # beneath the front dock
    pl = land - cs_union(inn + under)
    m = slab(off(pl, -0.4), 0.0, 0.4) + slab(pl, 0.39, ZF)
    out = land - off(GP, 1.4) - rect(5.0, 81.0, 119.0, 100.0) - rect(9.0, 226.0, 197.0, 250.0)
    j = []
    yd = rect(GX0, 9.0, TX0 - 1.0, 84.0)
    for x in np.arange(GX0 + 13.0, 122.0, 13.0):
        j.append(rect(x - 0.2, 9.0, x + 0.2, 84.0))
    for y in np.arange(9.0, 84.0, 12.5):
        j.append(rect(GX0, y - 0.2, 122.0, y + 0.2))
    yard_ = cs_union(j) ^ yd
    # a sidewalk of small squares round the office, kerbed
    w = []
    for x in np.arange(GX0, GX1, 6.0):
        w.append(rect(x - 0.2, 0, x + 0.2, 62.0))
    for y in np.arange(GY0, 62.0, 6.0):
        w.append(rect(0, y - 0.2, 300, y + 0.2))
    walk = (cs_union(w) - yd) ^ rect(0, 0, 300, 62.0)
    m = m - slab((yard_ + walk) ^ off(out, -1.0), ZF - 0.4, ZF + 1)
    # lips inside the walls, clear of the doors
    lips = many([slab(off(c, -0.2) - off(c, -1.6), ZF - 0.01, ZF + 1.2) for c in cells])
    clr = [ext(rect(o.spec["cut"].bounds()[0] - 1.0, -9, o.spec["cut"].bounds()[2] + 1.0, 9), -12.0, 3.0).transform(o.local_frame()) for o in OPENINGS if o.block.z0 + o.v0 < 10 and o.wall == "W1"]
    # (the works, the office and the tower are open to each other where they meet)
    m = m + ((lips - many(clr)) ^ slab(pl, 0, 9))
    # the step at the office door, the gantry's slots
    A = _face("c", *CM, ZF)
    m = m + many([ext(rect(-6.6, -0.01, 6.6, 0.6), 1.1, 5.0).transform(A)])
    for s in (-1, 1):
        x = GAN["x"] + s * GAN["span"]
        m = m - box([x - 1.65, GAN["y"] - 10.2, ZF - 0.6], [x + 1.65, GAN["y"] + 10.2, ZF + 1])
        m = m - (box([x - 3.0, 14.0, ZF - 0.4], [x - 2.4, 80.0, ZF + 1]) + box([x + 2.4, 14.0, ZF - 0.4], [x + 3.0, 80.0, ZF + 1]))
    kit.add("BASE", "Gray", m, group="foundation")


SECTIONS = (walls, bands, teeth, roofs, yard, base)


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
    OUT = os.path.join(HERE, "..", "..", "out", "calloway")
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
    kit.render_npz(os.path.join(OUT, "calloway.npz"))
    if "parts" in sys.argv:                          # the parts, the plates and their list, unsliced
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
        slice_check(os.path.join(OUT, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
