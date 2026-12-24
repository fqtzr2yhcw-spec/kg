"""The Dockett Terminal Stores: an original HO-scale (1:87.1) railroad terminal warehouse of 1891, after the
Central Stores of the Terminal Warehouse Company on Eleventh Avenue in New York, of 1890-91; building 123.

Your own track goes through it. The line enters under a great moulded arch between two battlemented towers, runs
the whole length of the ground floor between platforms stacked with freight, and leaves by a matching arch
behind. Iron gates stand folded back against the towers.

Round the tunnel is a warehouse of hard red brick, three storeys high and nearly without glass. Its openings are
closed by iron shutters in stone surrounds, and its walls carry the painted signs of the trade: DOCKETT TERMINAL
STORES in letters a storey tall, COFFEE, TEA AND SPICE, CLOTH and CHAIRS. Fire walls step over the roof
between skylights. On one side a dock runs the length of the building, under iron canopies and hoist beams.

usage: python3 -m hoarch.buildings.dockett [check] [export]
"""
# The arch faces -y; the loading dock is on the west side, the long sign on the east.
import json
import math
import os
import sys
import time

import numpy as np
from manifold3d import JoinType, Manifold as M

from hoarch import openings as O, terminal as D
from hoarch.core import Facade, box, circle, cs_union, facades_of, frame, inv34, poly, rect, slab, union
from hoarch.foundry import many, off, ring, rise
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block, Opening
from hoarch.storybook import peel_foot
from hoarch.streamline import ledge

NAME = "The Dockett Terminal Stores"
COLORS = {"Brick": "#9D432C", "Stone": "#D3B7A7", "Iron": "#000000", "Yellow": "#FEC600", "Walnut": "#4F3F24", "Gray": "#8C8D8F",
          "Windows_Stone": "#D3B7A7", "Windows_Leaves": "#D3B7A7"}
RENDER_MAT = {"Brick": "brick", "Stone": "stone", "Iron": "iron", "Yellow": "yellow", "Walnut": "walnut", "Gray": "gray", "Windows_Stone": "stone", "Windows_Leaves": "stone",
              "Glass": "glass"}
PALETTE = {"brick": ["#9D432C", 0.85, 0.0], "stone": ["#D3B7A7", 0.8, 0.0], "iron": ["#141414", 0.5, 0.0], "yellow": ["#FEC600", 0.5, 0.0], "walnut": ["#4F3F24", 0.8, 0.0], "gray": ["#8C8D8F", 0.9, 0.0]}
VIEWS = {"hero": [-36, 20, 70, 0.72, [0, 0, -10], None, {"key": [-26, 36]}], "steps": [-38, 28, 70, 0.72, [0, 0, -10]], "front": [0, 8, 85, 0.72, [0, 0, -6]], "rear": [146, 20, 70, 0.72, [0, 0, -10]],
         "arch": [-9, 6, 85, None, [125, 22, 60], 500, {"key": [-7, 13]}], "roof": [-28, 34, 85, None, [122, 90, 138], 640], "dock": [-62, 12, 85, None, [20, 90, 62], 480]}

# ================================================================== the plan and the heights
T = 2.4
XC, X0, X1, Y0, Y1 = 125.0, 23.0, 227.0, 26.0, 214.0
TW0, TW1, TF = 38.0, 64.0, 7.0                       # the towers: from the middle, inner and outer edge; how far they stand out
TN = 39.5                                            # the tunnel: half width between its walls
CLR_ = 27.0                                          # half the clear way for the track
ZF = 1.6                                             # the paving
ZT1, HJ1, ZO2, ZT2 = 38.0, 6.4, 44.4, 89.0           # first floor wall top, the joint, second floor's foot and top
ZTIE, ZO3, ZT3 = 93.0, 97.0, 125.0                   # the tie deck's top, third floor's foot and top
ZE1, ZE2, ZPAR = 131.0, 133.4, 139.8                 # corbel table, chain, parapet
ZR = 134.2                                           # the roof deck
FOOT = 6.0                                           # the stone foot of the walls
DOCK = 13.2
BAY = (Y1 - Y0) / 4
YP = [Y0 + BAY * k for k in range(5)]                # the piers
YC = [Y0 + BAY * (k + 0.5) for k in range(4)]        # the bays' middles
XO = 44.7                                          # the middle of an outer bay on the front
FX = lambda x: 2 * XC - x


def _mir(cs):
    return cs.mirror((1.0, 0.0)).translate((2 * XC, 0.0))


def _half():
    """The west half's outline below the tie: a block with a tower at each end of the tunnel's wall."""
    a, b, c = XC - TN, XC - TW1, XC - TW0
    return [(X0, Y0), (b, Y0), (b, Y0 - TF), (c, Y0 - TF), (c, Y0 + 9.0), (a, Y0 + 9.0), (a, Y1 - 9.0), (c, Y1 - 9.0), (c, Y1 + TF), (b, Y1 + TF), (b, Y1), (X0, Y1)]


def _whole():
    a, b = XC - TW1, XC - TW0
    s = [(X0, Y0), (a, Y0), (a, Y0 - TF), (b, Y0 - TF), (b, Y0)]
    s = s + [(FX(x), y) for x, y in s[::-1]]
    return s + [(x, Y0 + Y1 - y) for x, y in s[::-1]]


WEST = Block("west", _half(), ZF, ZT2)
EAST = Block("east", [(FX(x), y) for x, y in _half()[::-1]], ZF, ZT2)
TOP = Block("top", _whole(), ZO3, ZT3)
BLOCKS = [WEST, EAST, TOP]
HALF = {"west": WEST.cs, "east": EAST.cs}
GP, TP = WEST.cs + EAST.cs, TOP.cs
PADS = cs_union([rect(min(XC + s * TW0, XC + s * (TW0 + T + 1.2)), a, max(XC + s * TW0, XC + s * (TW0 + T + 1.2)), b) for s in (-1, 1) for a, b in ((20.6, 30.6), (Y0 + Y1 - 30.6, Y0 + Y1 - 20.6))])     # (thicker where the arches' grooves run)
CEL = {k: off(v, -T) - PADS for k, v in HALF.items()}
CT = off(TP, -T)
PIER = 1.6
FWX, ZFW = 104.2, ZE2 + 2.0                           # the fire walls: half their length, where they cross the parapet


def _pier_plan(d=PIER, w=7.0, corners=True):
    """The tall piers with their corners cut off, on both sides and round the four corners of the block."""
    c = 1.2 * d / PIER
    out = []
    for sg, x in ((-1, X0), (1, X1)):
        for y in YP[1:-1]:
            out.append(poly([(x - sg * 0.5, y - w / 2), (x + sg * (d - c), y - w / 2), (x + sg * d, y - w / 2 + c), (x + sg * d, y + w / 2 - c), (x + sg * (d - c), y + w / 2), (x - sg * 0.5, y + w / 2)]))
        for sy, y in ((-1, Y0), (1, Y1)):
            q = rect(min(x + sg * d, x - sg * 5.4), min(y + sy * d, y - sy * 5.4), max(x + sg * d, x - sg * 5.4), max(y + sy * d, y - sy * 5.4))
            e = 1.6 + d
            out.append(q - poly([(x + sg * d, y + sy * (d - e)), (x + sg * (d + 9), y + sy * (d - e)), (x + sg * (d + 9), y + sy * (d + 9)), (x + sg * (d - e), y + sy * (d + 9)), (x + sg * (d - e), y + sy * d)]))
    return cs_union(out)


PP = _pier_plan()


def _fac(blk, n, pt):
    """The edge of ``blk`` that faces ``n`` and runs through ``pt``."""
    best = None
    for i, f in enumerate(blk.facades()):
        if f.n @ np.array(n, float) < 0.99:
            continue
        d = np.array(pt, float) - f.p0
        q = (abs(float(d @ f.n)), max(0.0, -float(d @ f.u), float(d @ f.u) - f.L))
        if best is None or q[0] + q[1] < best[0]:
            best = (q[0] + q[1], i)
    return best[1]


# ================================================================== openings
N, S, E, W = (0, 1), (0, -1), (1, 0), (-1, 0)
XTW = {"w": XC - (TW0 + TW1) / 2, "e": XC + (TW0 + TW1) / 2}
XOB = {"w": XO, "e": FX(XO)}


def _ops():
    out = []

    def add(blk, n, pt, z, sp, name, fam, wall, kind="window"):
        i = _fac(blk, n, pt)
        f = blk.facades()[i]
        o = Opening(blk, i, float((np.array(pt, float) - f.p0) @ f.u), round(z - blk.z0, 3), sp, name, kind)
        o.fam, o.wall, o.leaf = fam, wall, "stone" in sp
        out.append(o)
    B = {"w": WEST, "e": EAST}
    # the two ends
    add(WEST, S, (XOB["w"], Y0), ZF + 0.4, D.door_office(), "DOOR-office", "DOOR-office", "W1", "door")
    dy = D.door_yard()
    for k, (n, s, y) in enumerate(((S, "e", Y0), (N, "w", Y1), (N, "e", Y1))):
        add(B[s], n, (XOB[s], y), ZF + 0.4, dy, f"DOOR-yard-{k + 1}", "DOOR-yard", "W1", "door")
    sp = {"": D.shutter_pair(), "TEA": D.shutter_pair(no="TEA"), "ajar": D.shutter_pair(ajar=1)}
    for k, (n, s, y, v) in enumerate(((S, "w", Y0, "ajar"), (S, "e", Y0, "TEA"), (N, "w", Y1, ""), (N, "e", Y1, "ajar"))):
        add(B[s], n, (XOB[s], y), 54.0, sp[v], f"SHUTTER-pair-{k + 1}", "SHUTTER-pair" + ("-" + v.lower() if v else ""), "W2")
    ws, wh, wc = D.window_store(), D.window_hook(), D.window_cask()
    k = 0
    for n, y in ((S, Y0), (N, Y1)):
        for s in "we":
            for d in (-7.95, 7.95):
                k += 1
                add(TOP, n, (XOB[s] + d, y), 102.6, ws, f"WINDOW-store-{k}", "WINDOW-store", "W3")
    k = 0
    for n, y in ((S, Y0 - TF), (N, Y1 + TF)):
        for s in "we":
            k += 1
            add(TOP, n, (XTW[s], y), 100.4, wh, f"WINDOW-tower-{k}", "WINDOW-tower", "W3")
            add(B[s], n, (XTW[s], y), 76.4, wc, f"WINDOW-cask-{k}", "WINDOW-cask", "W2")
    # the dock side
    for k, y in enumerate(YC):
        add(WEST, W, (X0, y), DOCK + 0.2, D.door_dock(name=str((1, 8, 9, 1)[k]) if k != 3 else "81"), f"DOOR-dock-{k + 1}", f"DOOR-dock-{k + 1}", "W1", "door")
    for k, i in enumerate((1, 3)):
        add(WEST, W, (X0, YC[i]), 51.4, D.door_load(h=22.0), f"DOOR-load-{k + 1}", "DOOR-load", "W2", "door")
        add(TOP, W, (X0, YC[i]), 99.0, D.door_load(h=15.4, ajar=0 if i == 1 else 1), f"DOOR-loft-{k + 1}", f"DOOR-loft-{k + 1}", "W3", "door")
    s1, s2 = D.shutter_one(h=15.0), D.shutter_one(h=15.0, side=-1, ajar=True)
    k = 0
    for i in (0, 2):
        for d, q, t in ((-9.0, s1, ""), (9.0, s2, "-ajar")):
            k += 1
            add(TOP, W, (X0, YC[i] + d), 102.6, q, f"SHUTTER-one-{k}", "SHUTTER-one" + t, "W3")
    # the street side
    sl = D.shutter_low()
    for k, y in enumerate(YC):
        add(EAST, E, (X1, y), 15.6, sl, f"SHUTTER-low-{k + 1}", "SHUTTER-low", "W1")
    k = 4
    for i in (1, 3):
        for d, q, t in ((-9.0, s1, ""), (9.0, s1 if i == 3 else s2, "" if i == 3 else "-ajar")):
            k += 1
            add(EAST, E, (X1, YC[i] + d), 57.0, q, f"SHUTTER-one-{k}", "SHUTTER-one" + t, "W2")
    return out


OPENINGS = _ops()


def _cuts(wall):
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["cut"]), -T - 1.6, 4.0)) for o in OPENINGS if o.wall == wall])


def _lands(wall, g=0.3):
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["landing"]).offset(g, JoinType.Miter, 4.0), 0.0, 5.0)) for o in OPENINGS if o.wall == wall])


def _face(n, x, y, z):
    n = np.array([*n, 0.0])
    return frame([x, y, z], [-n[1], n[0], 0.0], [0, 0, 1], n)


def _two(kit, name, c1, c2, lo, hi, t, A, group, key=None, P=None):
    """A piece in two colours, one over the other at ``t``, drawn flat and set up with ``A``."""
    kit.add(name, c1, (lo + hi).transform(A), P=inv34(A) if P is None else P, key=key, group=group, change=(t, c2),
            render=[(c1, (lo + hi).trim_by_plane([0, 0, -1.0], -t).transform(A)), (c2, hi.trim_by_plane([0, 0, 1.0], t + 0.012).transform(A))])


def _sign(kit, name, bg, A, c1="Iron", c2="Yellow", t=2.0, r=0.8, key=None):
    b, g = bg
    g = (g ^ b).offset(0.003).offset(-0.003)
    _two(kit, name, c1, c2, ext(b, 0.0, t), ext(g, t - 0.2, t + r), t, A, "signs", key)


def _split(m, z, up=True):
    """One colour of a piece for the pictures (the upper one a hair over the cut, so no face lies in the plane of it)."""
    return m.trim_by_plane([0, 0, 1.0 if up else -1.0], z + 0.012 if up else -z)


def _place(kit, wall, group="inserts"):
    for o in OPENINGS:
        if o.wall != wall:
            continue
        A = o.local_frame()
        if not o.leaf:
            world, P_, zones = O.place(o.spec, A, "Windows_Stone", "Windows_Stone", "Glass")
            kit.add(o.name, "Windows_Stone", world, P=P_, key=o.fam, group=group, render=zones)
            continue
        m = o.spec["insert"]
        z = D.PLT
        kit.add(o.name, "Windows_Leaves", m.transform(A), P=inv34(A), key=o.fam, group=group, change=(3.0, "Iron"),
                render=[("Windows_Leaves", _split(m, z, False).transform(A)), ("Iron", _split(m, z).transform(A))])


# ================================================================== the walls
SIGNS = [("COFFEE", D.sign_coffee, W, YC[0] + 0.95, "Iron", "Yellow"), ("TEA", D.sign_tea, W, YC[2], "Stone", "Iron"), ("CHAIRS", D.sign_chairs, E, YC[0] + 0.95, "Iron", "Yellow"), ("CLOTH", D.sign_cloth, E, YC[2], "Stone", "Iron")]
ZSG = 51.4                                           # the foot of the goods signs
LONG = (177.0, 15.0, 103.6)                          # the long sign: length, height, foot
ZLB = 119.6                                          # the hoist beams' underside
HOISTS = (YC[1], YC[3])
SLOT = (20.6 + 0.2, 28.8)                            # the grooves for the arch panel, from and to (y at the front)
GATEZ = ZF + 1.0


def _brick(blk, z0, z1, hide, skip=None, d=0.3):
    out = []
    for f in blk.facades():
        if f.L < 4.0 or (skip and skip(f)):
            continue
        A = f.A.copy()
        A[:, 3] = f.world(0.0, z0 - f.zb, 0.0)
        out.append(D.brick(rect(0.2, 0.0, f.L - 0.2, z1 - z0), 0.0, d, u0=f.L / 2).transform(A))
    return many(out) - hide


def _piers(z0, z1, foot=False):
    """The piers up one storey, bed joints every few courses; with ``foot`` they grow out of the wall at 45 degrees."""
    k = 8 if foot else 0
    m = [slab(_pier_plan(0.2 * (i + 1)), z0 + 0.2 * i, z0 + 0.2 * (i + 1) + 0.001) for i in range(k)]
    m.append(slab(PP, z0 + 0.2 * k, z1))
    j = [slab(off(PP, 1.0) - _pier_plan(PIER - 0.4), v, v + 0.2) for v in np.arange(z0 + 4.0, z1 - 1, 4.0)]
    return many(m) - many(j)


def _teeth(cell, a=14.0, gap=16.0):
    """Where a lip stands: at every corner of the cell and in lengths of ``a`` between."""
    out = []
    for poly_ in cell.to_polygons():
        for f in facades_of(poly_, 0.0):
            n = max(1, int(round((f.L - a) / (a + gap))))
            for k in range(n + 1):
                u = f.L * k / n
                r = a * 0.75 if k in (0, n) else a / 2
                out.append(f.place(ext(rect(max(-1.0, u - r), 0, min(f.L + 1.0, u + r), 300), -3.2, 1.0)))
    return many(out)


def _lip(cell, z, h, reach=2.4, wide=2.1):
    return (ledge(cell, z, reach) + slab(off(cell, -0.15) - off(cell, -wide), z - 0.01, z + h)) ^ _teeth(cell)


def _inner(f):
    """The walls inside the tunnel (left plain)."""
    m = (f.p0 + f.p1) / 2
    return abs(m[0] - XC) < TN + 1 and Y0 - 1 < m[1] < Y1 + 1


def _grooves(z0, z1):
    out = []
    for a, b in ((SLOT[0] + 3.9, SLOT[1]), (Y0 + Y1 - SLOT[1], Y0 + Y1 - SLOT[0] - 3.9)):
        out += [box([XC - TW0 - 1.5, a, z0], [XC - TW0 + 1, b, z1]), box([XC + TW0 - 1, a, z0], [XC + TW0 + 1.5, b, z1])]
    return many(out)


def _doorways(half, z0, w, h, ys):
    """Openings from the stores to the platforms, under pointed heads that print without support."""
    x = XC - TN if half == "west" else XC + TN
    cs = poly([(-w / 2, 0), (w / 2, 0), (w / 2, h - w * 0.5), (w * 0.18, h - w * 0.13), (-w * 0.18, h - w * 0.13), (-w / 2, h - w * 0.5)])
    return many([M.extrude(cs, 9.0).transform(np.array([[0, 0, 1.0, x - 4.5], [1.0, 0, 0, y], [0, 1.0, 0, z0]])) for y in ys])


PLAT = (Y0 + 9.6, Y1 - 9.6)
TOWF = lambda f: abs(f.n[1]) > 0.9 and (f.p0[1] < Y0 - 1 or f.p0[1] > Y1 + 1)      # a tower's front


def walls(kit, keep):
    pk = slab(off(PP, 0.25), 0, 200)
    flat = []
    for nm, fn, n, y, c1, c2 in SIGNS:
        flat.append(ext(rect(-18.7, -0.4, 18.7, 34.4), 0.0, 9.0).transform(_face(n, X0 if n == W else X1, y, ZSG)))
    flat = many(flat)
    # ---- the first floor, a half either side of the track
    for h, blk in (("west", WEST), ("east", EAST)):
        cs, cel = HALF[h], CEL[h]
        side = box([0, 0, 0], [XC, 300, 300]) if h == "west" else box([XC, 0, 0], [300, 300, 300])
        m = slab(cs - cel, ZF, ZT1)
        ft = [slab(off(cs, 1.0), ZF, ZF + FOOT - 0.8)] + [slab(off(cs, 1.0 - 0.2 * k), ZF + FOOT - 1.0 + 0.2 * k, ZF + FOOT - 0.8 + 0.2 * k) for k in range(1, 5)]
        ft = ft + [slab(off(PP, 0.6), ZF, ZF + FOOT - 0.4)]
        js = []
        for f in facades_of(off(cs, 1.0).to_polygons()[0], 0.0):
            n = max(1, int(round(f.L / 7.4)))
            js += [f.place(ext(rect(f.L * (k + (0.5 if r else 0.0)) / n - 0.2, a, f.L * (k + (0.5 if r else 0.0)) / n + 0.2, b), -0.4, 2.0)) for r, (a, b) in enumerate(((0, ZF + 2.6), (ZF + 2.6, ZF + FOOT))) for k in range(0 if r else 1, n)]
            js.append(f.place(ext(rect(-2, ZF + 2.6, f.L + 2, ZF + 2.8), -0.4, 2.0)))
        tun = box([XC - TN + 0.01, Y0 + 9.01, 0], [XC + TN - 0.01, Y1 - 9.01, 200])
        ft = (many(ft) ^ side) - many(js) - tun - box([XC - TW0 + 0.001, 0, 0], [XC + TW0 - 0.001, 300, 200])
        ft = ft - many([box([a, 0, 0], [b, Y0 - TF, 99]) + box([a, Y1 + TF, 0], [b, 300, 99]) for a, b in ((XC - TW1 - 0.2, XC - TW0), (XC + TW0, XC + TW1 + 0.2))])      # (the gates lie there)
        m = m + (ft - slab(cel, 0, 99)) + ((_piers(ZF, ZT1) ^ side) - slab(cel, 0, 99))
        m = m + _brick(blk, ZF + FOOT, ZT1, pk + _lands("W1"), _inner)
        m = m - _cuts("W1") - (_lands("W1") - slab(GP, 0, 99)) - _grooves(ZF - 1, ZT1 + 1)
        m = m - _doorways(h, DOCK + 0.4, 20.0, 21.4, [PLAT[0] + 16 + 34.2 * k for k in range(5)])
        m = m + _lip(cel, ZT1, HJ1 + 1.2)
        m = m.trim_by_plane([0, 0, 1.0], ZF)
        kit.add("WALLS-1-" + h, "Stone", m, group="walls", change=(FOOT, "Brick"), render=[("Stone", _split(m, ZF + FOOT, False)), ("Brick", _split(m, ZF + FOOT))])
        keep.append(m)
    # ---- the second floor
    for h, blk in (("west", WEST), ("east", EAST)):
        cs, cel = HALF[h], CEL[h]
        side = box([0, 0, 0], [XC, 300, 300]) if h == "west" else box([XC, 0, 0], [300, 300, 300])
        m = slab(cs - cel, ZO2, ZT2) + ((_piers(ZO2, ZT2) ^ side) - slab(cel, 0, 99))
        cb = many([box([X0 - 5, YC[i] - 26.2, 0], [X0 + 0.0, YC[i] + 26.2, ZO2 + 2.0]) for i in (0, 2)])                    # (the canopies' backs)
        m = m + _brick(blk, ZO2, ZT2, pk + _lands("W2") + flat + cb, _inner)
        m = m - _cuts("W2") - _grooves(ZO2 - 1, ZT2 + 1)
        m = m - _doorways(h, ZO2 + 5.0, 26.0, 34.0, [PLAT[0] + 16 + 34.2 * k for k in range(5)])
        m = m + _lip(cel, ZT2, ZO3 - ZT2 + 1.4)
        kit.add("WALLS-2-" + h, "Brick", m, group="walls")
    # ---- the third floor, one part over the track and all
    lg = ext(rect(-LONG[0] / 2 - 0.4, -0.4, LONG[0] / 2 + 0.4, LONG[1] + 0.4), 0.0, 9.0).transform(_face(E, X1, (Y0 + Y1) / 2, LONG[2]))
    mid = many([box([XC - 37.0, a, ZO3 - 1], [XC + 37.0, b, 200]) for a, b in ((0, Y0), (Y1, 300))])
    pr = _piers(ZO3 + 0.0, ZT3, True)
    pe = pr ^ box([X1 - 1, YP[0] + 7, 0], [300, YP[4] - 7, 300])
    m = slab(TP - CT, ZO3, ZT3) + (pr - pe - slab(CT, 0, 200)) + _brick(TOP, ZO3, ZT3, pk + _lands("W3") + lg + mid)
    # an upstand inside the wall's top: the eave stones close round it and the roof deck lies on it; the towers' walls go up to the deck
    tz = many([box([a, b0, ZT3 - 0.01], [b, b1, ZR]) for a, b in ((XC - TW1, XC - TW0), (XC + TW0, XC + TW1)) for b0, b1 in ((0, Y0 + 0.001), (Y1 - 0.001, 300))])
    up = slab(off(CT, -0.15) - off(CT, -2.2), ZT3 - 0.01, ZR - 1.4) ^ _teeth(CT)
    m = m - _cuts("W3") + ledge(CT, ZT3, 2.4) + up + (slab(TP - CT, ZT3 - 0.01, ZR) ^ tz) + (_brick(TOP, ZT3, ZR, many([]), lambda f: not TOWF(f)))
    for y in HOISTS:
        m = m - box([X0 - 0.01, y - 1.8, ZLB - 0.1], [X0 - T - 9, y + 1.8, ZLB + 3.2]) - box([X0 - 1, y - 1.8, ZLB - 0.1], [X0 + 8, y + 1.8, ZLB + 3.2])
        m = m - box([X0 - 3, y - 1.8, ZLB - 1.4], [X0 + 0.001, y + 1.8, ZLB + 3.6])
    kit.add("WALLS-3", "Brick", m, group="walls")
    for w in ("W1", "W2", "W3"):
        _place(kit, w)
    # ---- the two arches
    m, top = D.arch_panel()
    for nm, n, y in (("front", S, SLOT[1] - 0.1), ("rear", N, Y0 + Y1 - SLOT[1] + 0.1)):
        A = _face(n, XC, y, ZF)
        kit.add("ARCH-" + nm, "Brick", m.transform(A), P=inv34(A), key="ARCH", group="arch", change=(D.CH, "Stone"), render=[("Brick", _split(m, D.CH, False).transform(A)), ("Stone", top.transform(A))])
    lo, hi = D.gate()
    fl = np.array([[-1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    for nm, n, y in (("front", S, Y0 - TF), ("rear", N, Y1 + TF)):
        for s in (-1, 1):
            A = _face(n, XC, y, GATEZ)
            A[:, 3] += A[:, 0] * s * (TW0 + 0.6) + A[:, 2] * 0.5
            a, b = (lo, hi) if s > 0 else (lo.mirror([1, 0, 0]), hi.mirror([1, 0, 0]))
            _two(kit, f"GATE-{nm}-{'right' if s > 0 else 'left'}", "Iron", "Yellow", a, b, 1.6, A, "arch", key=f"GATE-{'right' if s > 0 else 'left'}")


# ================================================================== the bands
def _reliefs(fn, lo=5.0):
    """Relief for the bays and the towers' fronts, not for the tunnel's walls."""
    return lambda f: f.L > 9.0 and not _inner(f)




def _hug(cs, d):
    """The bands' plan: they break forward round the piers."""
    return cs + (PP ^ off(cs, 2.0)) if d else cs


def bands(kit, keep):
    clear = many([box([XC - TW0 + 0.001, 0, 0], [XC + TW0 - 0.001, Y0 + 9.0, 200]), box([XC - TW0 + 0.001, Y1 - 9.0, 0], [XC + TW0 - 0.001, 300, 200])])
    tun = box([XC - TN + 0.001, Y0 + 8.9, 0], [XC + TN - 0.001, Y1 - 8.9, 200])
    gr = _grooves(ZT1 - 1, ZO3)
    for h in ("west", "east"):
        side = rect(0, 0, XC, 300) if h == "west" else rect(XC, 0, 300, 300)
        pl = (HALF[h] + (PP ^ side))
        ed = lambda f: f.L > 5.0 and not _inner(f) and not TOWF(f)
        tw = many([box([0, 0, 0], [300, Y0 - TF - 0.001, 200]), box([0, Y1 + TF + 0.001, 0], [300, 300, 200])])     # (the gates lie flat on the towers' fronts)
        fin = lambda q: q - clear - tun - gr - tw
        kit.add("BAND-rope-" + h, "Stone", fin(ring(pl, CEL[h], ZT1, 2.0, D.rl_rope, base=0.4, edges=ed)), group="bands")
        kit.add("BAND-straps-" + h, "Iron", fin(ring(pl, CEL[h], ZT1 + 2.0, 3.2, D.rl_straps, base=0.2, edges=ed)), group="bands")
        kit.add("BAND-weathering-" + h, "Stone", fin(ring(pl, CEL[h], ZT1 + 5.2, 1.2, cap=[1.2, 1.4, 1.6, 1.4, 1.0, 0.6])), group="bands")
    # ---- the tie: a deck over the track, its edge a row of cask heads, printed upside down
    pl = TP + PP
    n = int(round((ZTIE - ZT2) / 0.2))
    edge = [slab(off(pl, min(2.4, 0.2 + 0.2 * k)), ZT2 + 0.2 * k, ZT2 + 0.2 * (k + 1) + 0.001 * (k < n - 1)) for k in range(n)]
    hd = []
    for f in facades_of(pl.to_polygons()[0], ZT2):
        if f.L > 9.0:
            for cs, d in D.rl_heads(f.L, ZTIE - ZT2 - 0.4):
                # the heads' upper sides are the undersides on the bed: let them grow at 45 degrees from the top
                q = int(round((d + 0.6) / 0.2))
                hd += [f.place(ext((cs ^ cs.translate((0, -0.2 * k)) if k else cs) ^ rect(0, 0, f.L, 9), -0.05, 0.2 * (k + 1))) for k in range(q)]
    m = many(edge + hd)
    holes = CEL["west"] + CEL["east"]
    m = m - slab(holes, 0, 200) - slab(rect(XC - TN + 0.6, Y0 + 9.6, XC + TN - 0.6, Y1 - 9.6), 0, ZTIE - 1.2)
    m = m + (many([box([XC - TN + 0.6, y - 0.9, ZTIE - 4.0], [XC + TN - 0.6, y + 0.9, ZTIE - 1.1]) for y in np.linspace(Y0 + 20, Y1 - 20, 10)]) + many([box([XC + x - 0.9, Y0 + 9.6, ZTIE - 3.2], [XC + x + 0.9, Y1 - 9.6, ZTIE - 1.1]) for x in (-13.0, 13.0)]))
    ys = np.linspace(Y0 + 20, Y1 - 20, 10)
    m = m - many([box([XC + a, ys[k] + 2.6, 0], [XC + b, ys[k + 1] - 2.6, 200]) for k in range(1, 8) for a, b in ((-34.0, -15.6), (-10.4, 10.4), (15.6, 34.0))])     # (open between the joists, away from the mouths)
    kit.add("TIE", "Stone", m, P=print_flip(), group="tie")
    # ---- box hooks along its top
    kit.add("BAND-hooks", "Iron", ring(pl, CT, ZTIE, ZO3 - ZTIE, D.rl_hooks, base=0.2, edges=lambda f: f.L > 9.0), group="tie")
    # ---- the eave: sacks for corbels, a chain, the parapet; two long pieces and two short ones behind the signs
    hx = XC - TW1
    zone = {"west": box([0, 0, 0], [hx - 0.75, 300, 300]), "east": box([FX(hx) + 0.75, 0, 0], [300, 300, 300])}
    cut_fw = many([box([0, y - 1.65, ZFW], [300, y + 1.65, 300]) for y in YP[1:-1]])
    r1 = ring(pl, CT, ZT3, ZE1 - ZT3 - 0.8, D.rl_sacks, base=0.2, edges=lambda f: f.L > 9.0)
    r1 = r1 + many([slab(off(pl, 0.4 + 0.2 * k) - CT, ZE1 - 2.4 + 0.2 * k, ZE1 - 2.2 + 0.2 * k + 0.001 * (k < 11)) for k in range(12)])
    r2 = ring(pl, CT, ZE1, 2.4, D.rl_chain, base=1.6, edges=lambda f: f.L > 9.0)
    h3 = ZPAR - ZE2
    r3 = ring(pl, CT, ZE2, 0.8, cap=[2.4, 2.2, 1.8, 1.2]) + slab(off(pl, 0.4) - CT, ZE2 + 0.79, ZPAR - 1.6)
    pn = []
    for f in facades_of(off(pl, 0.4).to_polygons()[0], ZE2):
        if f.L > 20.0:
            k = max(1, int(round(f.L / 10.0)))
            pn += [f.place(ext(rect(f.L * i / k + 1.2, 1.8, f.L * (i + 1) / k - 1.2, h3 - 3.0), -0.6, 1.0)) for i in range(k)]
    r3 = r3 - many(pn) + many([slab(off(pl, e) - off(CT, 0.0), ZPAR - 1.6 + 0.2 * i, ZPAR - 1.4 + 0.2 * i + 0.001 * (i < 7)) for i, e in enumerate((0.8, 1.2, 1.6, 1.6, 1.6, 1.4, 1.0, 0.6))])
    zc = ZPAR - ZE2 - 1.6
    for h in ("west", "east"):
        z = zone[h]
        kit.add("EAVE-sacks-" + h, "Stone", (r1 ^ z), group="bands")
        kit.add("EAVE-chain-" + h, "Iron", (r2 ^ z), group="bands")
        q = (r3 ^ z) - cut_fw
        kit.add("PARAPET-" + h, "Brick", q, group="bands", change=(round(zc, 1), "Stone"), render=[("Brick", _split(q, ZE2 + zc, False)), ("Stone", _split(q, ZE2 + zc))])
    for nm, y0, y1 in (("front", Y0, Y0 + T), ("rear", Y1 - T, Y1)):
        q = box([XC - TW0 + 0.75, y0, ZT3], [XC + TW0 - 0.75, y1, ZPAR + 1.0])
        A = _face(N if nm == "front" else S, XC, y1 if nm == "front" else y0, ZT3)
        for f in (Facade((XC + TW0 - 0.75, y1), (XC - TW0 + 0.75, y1), ZT3) if nm == "front" else Facade((XC - TW0 + 0.75, y0), (XC + TW0 - 0.75, y0), ZT3),):
            q = q + f.place(D.brick(rect(0.4, ZR - ZT3 + 0.4, f.L - 0.4, ZPAR + 0.6 - ZT3), 0.0, 0.3))
        kit.add("GABLE-" + nm, "Brick", q, P=inv34(A), key="GABLE", group="bands")


# ================================================================== the roof


def roofs(kit, keep):
    d = off(CT, -0.35)
    z = ZR
    m = slab(d, z - 1.4, z)
    m = m - slab(cs_union([poly([(a, 0), (a + 0.4, 0), (a + 300.4, 300), (a + 300, 300)]) + poly([(a + 300, 0), (a + 300.4, 0), (a + 0.4, 300), (a, 300)]) for a in np.arange(-300, 300, 11.0)]) ^ off(d, -1.0), z - 0.4, z + 1)
    m = m - many([box([X0, y - 1.65, z - 0.6], [X1, y + 1.65, z + 1]) for y in YP[1:-1]])
    sk = [(XC + sx * 50.0, y) for sx in (-1, 1) for y in (YC[1], YC[2])]
    m = m - many([box([x - 22.4, y - 9.4, 0], [x + 22.4, y + 9.4, 300]) for x, y in sk]) - many([box([XC - 10, y - 6, 0], [XC + 10, y + 6, 300]) for y in (YC[0] + 1.0, YC[3] - 1.0)])
    for x, y in ((40.0, 58.0), (210.0, 58.0), (40.0, 182.0), (210.0, 182.0)):                 # hatches
        m = m + slab(rect(x - 7, y - 5, x + 7, y + 5), z - 0.01, z + 2.0) + slab(rect(x - 7.8, y - 5.8, x + 7.8, y + 5.8), z + 1.99, z + 3.0) - many([box([x - 6, y + q - 0.2, z + 2.6], [x + 6, y + q + 0.2, z + 9]) for q in (-3, 0, 3)])
    kit.add("ROOF", "Gray", m, group="roof")
    for k, (x, y) in enumerate(sk):
        fr, panes = D.skylight()
        kit.add(f"SKYLIGHT-{k + 1}", "Iron", fr.translate([x, y, z]), key="SKYLIGHT", group="roof")
        for q, (m_, A) in enumerate(panes):
            A = A.copy()
            A[:, 3] += (x, y, z)
            kit.add(f"PANE-{2 * k + q + 1}", "Gray", m_.transform(A), P=inv34(A), key="PANE", group="roof", change=(1.0, "Iron"), render=[("Gray", _split(m_, 1.0, False).transform(A)), ("Iron", _split(m_, 1.0).transform(A))])
    HS = (ZPAR + 1.2 - ZR, ZPAR + 4.2 - ZR, ZPAR + 7.2 - ZR)
    fw, cs = D.firewall(L=FWX * 2, end=ZFW - ZR, foot=X1 - XC - T - 0.4, hs=HS)
    cp = D.coping(L=FWX * 2, hs=HS)
    for k, y in enumerate(YP[1:-1]):
        A = _face(S, XC, y + 1.5, z)
        kit.add(f"FIREWALL-{k + 1}", "Brick", fw.transform(A), P=inv34(A), key="FIREWALL", group="roof")
        B = A.copy()
        B[:, 3] += A[:, 2] * -1.0
        kit.add(f"COPING-{k + 1}", "Stone", cp.transform(B), P=inv34(B), key="COPING", group="roof")
    # ---- the four tower heads and what stands on them
    hd, st = D.tower_head()
    zd = 24.0 - 0.8
    for k, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        x0 = XC - TW1 if sx < 0 else XC + TW0
        y0 = Y0 - TF if sy < 0 else Y1 + TF - 26.0
        A = [x0, y0, ZR]
        kit.add(f"TOWER-{k + 1}", "Brick", hd.translate(A), key="TOWER", group="towers", change=(17.0, "Stone"), render=[("Brick", _split(hd, 17.0, False).translate(A)), ("Stone", st.translate(A))])
        c = (x0 + 13.0, y0 + 13.0)
        q = rect(-10.15, -10.15, 10.15, 10.15)
        seat = {0: circle((0, 0), 6.8, 8), 1: circle((0, 0), 8.8, 8).rotate(22.5)}.get(k, circle((0, 0), 6.7, 40))
        dk = slab(q, 0, 1.6) - slab(seat, 1.0, 9)
        dk = dk - many([box([x - 0.2, -20, 1.2], [x + 0.2, 20, 9]) for x in np.arange(-8.4, 9, 2.8)]) + slab(seat, 0, 1.0)
        zt = ZR + zd
        kit.add(f"DECK-{k + 1}", "Gray", dk.translate([*c, zt]), key=("DECK-ball", "DECK-lamp", "DECK-vane", "DECK-vane")[k], group="towers")
        zt += 1.0
        if k == 0:
            lo, hi, zb = D.time_ball()
            zb = 12.2
            m = (lo + hi)
            p = kit.add("TIMEBALL", "Iron", m.translate([*c, zt]), group="towers", change=(zb, "Yellow"), render=[("Iron", _split(m, zb, False).translate([*c, zt])), ("Yellow", _split(m, zb).translate([*c, zt]))])
            p.foot = peel_foot
        elif k == 1:
            b, g, zg, cap, zc = D.lamp()
            m = b + g
            kit.add("LAMP", "Iron", m.translate([*c, zt]), group="towers", change=(zg, "Yellow"), render=[("Iron", _split(m, zg, False).translate([*c, zt])), ("Yellow", _split(m, zg).translate([*c, zt]))])
            kit.add("LAMP-cap", "Iron", cap.translate([*c, zt + zc]), group="towers")
        else:
            a = math.radians(-32)
            kit.add(f"VANE-base-{k - 1}", "Iron", D.vane_base().rotate([0, 0, math.degrees(a)]).translate([*c, zt]), P=np.hstack([frame([0, 0, 0], [math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1])]), key="VANE-base", group="towers")
            A = frame([c[0], c[1], zt + 2.6], [math.cos(a), math.sin(a), 0], [0, 0, 1], [math.sin(a), -math.cos(a), 0])
            A[:, 3] -= A[:, 2] * 1.2
            kit.add(f"VANE-{k - 1}", "Yellow", D.vane("hook" if k == 2 else "cock").transform(A), P=inv34(A), key="VANE-hook" if k == 2 else "VANE-cock", group="towers")
    # ---- the hoist house, the ventilators
    b, r, lip = D.hoist_house()
    for k, y in enumerate((YC[0] + 1.0, YC[3] - 1.0)):
        kit.add(f"HOISTHOUSE-{k + 1}", "Brick", b.translate([XC, y, z]), key="HOISTHOUSE", group="roof")
        kit.add(f"HOISTHOUSE-roof-{k + 1}", "Gray", (r + lip).translate([XC, y, z + 13.0]), P=print_flip(), key="HOISTHOUSE-roof", group="roof")
    for k, (x, y) in enumerate(((99.0, 59.0), (151.0, 59.0), (99.0, 181.0), (151.0, 181.0))):
        kit.add(f"VENT-{k + 1}", "Iron", D.vent().translate([x, y, z]), key="VENT", group="roof")
    # ---- the signs
    _sign(kit, "SIGN-front", D.sign_front(), _face(S, XC, Y0, ZO3 + 0.4), t=2.4)
    _sign(kit, "SIGN-rear", D.sign_mark(), _face(N, XC, Y1, ZO3 + 0.4), t=2.4, c2="Stone")
    _sign(kit, "SIGN-long", D.sign_long(LONG[0], LONG[1]), _face(E, X1, (Y0 + Y1) / 2, LONG[2]), t=2.0)
    A = _face(S, XOB["w"], Y0, ZF + 0.4 + D.OFFICE_V)
    A[:, 3] += A[:, 2] * 1.0
    _sign(kit, "SIGN-office", D.sign_office(), A, t=1.0)
    for nm, fn, n, y, c1, c2 in SIGNS:
        _sign(kit, "SIGN-" + nm, fn(), _face(n, X0 if n == W else X1, y, ZSG), c1, c2, t=1.6)


# ================================================================== the docks
WD = (7.4, 31.0, 209.0)                              # the outside dock: its edge, its two ends


def _hollow(xa, xb, ya, yb, z0, z1, rib=1.8, cell=25.0):
    """The hollow under a dock, open below: cells between cross ribs, their ceilings coming in at 45 degrees."""
    n = max(1, int(round((yb - ya + rib) / (cell + rib))))
    L = (yb - ya + rib) / n
    c = min(3.0, (xb - xa) / 2 - 1.0)
    return many([M.hull_points([(x, y, z) for z, q in ((z0 - 1, 0.0), (z1 - c, 0.0), (z1, c)) for x in (xa + q, xb - q) for y in (ya + k * L + min(q, 2.0), ya + (k + 1) * L - rib - min(q, 2.0))]) for k in range(n)])


def docks(kit, keep):
    ft = (many(keep) ^ box([0, 0, ZF - 1], [300, 300, DOCK + 0.6])).project().offset(0.2, JoinType.Miter, 3.0)
    # ---- the loading dock on the west side: brick arches under a stone deck
    x0, y0, y1 = WD
    h = 10.0
    m = box([x0 + 1.0, y0, ZF], [X0, y1, ZF + h])
    f = Facade((x0 + 1.0, y1), (x0 + 1.0, y0), ZF)
    n = 12
    ar = cs_union([D.seg(10.6, 6.8, 2.6).translate((f.L * (k + 0.5) / n, 1.2)) for k in range(n)])
    m = m + f.place(D.brick(rect(0.2, 0, f.L - 0.2, h) - ar.offset(1.0, JoinType.Round), 0.0, 0.3) + ext(ar.offset(1.0, JoinType.Round) - ar, -0.05, 0.5) - ext(ar, -0.8, 9))
    m = m + many([slab(rect(x0 + 1.0 - 0.2 * k, y0, X0, y1), ZF + h - 1.2 + 0.2 * k, ZF + h - 1.0 + 0.2 * k + 0.001) for k in range(6)])
    top = slab(rect(x0, y0, X0, y1), ZF + h - 0.01, DOCK)
    top = top - many([box([x0 - 1, y - 0.2, DOCK - 0.4], [X0 + 1, y + 0.2, DOCK + 1]) for y in np.arange(y0 + 7.4, y1 - 2, 7.4)]) - box([x0 + 2.0, y0 - 1, DOCK - 0.4], [x0 + 2.4, y1 + 1, DOCK + 1])
    st = many([box([x0 + 2.0, y0 - 3.0 * (k + 1), ZF], [X0 - 2.6, y0 + 0.1 - 3.0 * k, ZF + (DOCK - ZF) * (4 - k) / 5]) for k in range(4)])
    m = m + top + st - slab(ft, 0, 99) - _hollow(x0 + 3.4, X0 - 3.4, y0 + 2.0, y1 - 2.0, ZF, DOCK - 1.8)
    kit.add("DOCK", "Brick", m, group="yard", change=(h, "Stone"), render=[("Brick", _split(m, ZF + h, False)), ("Stone", _split(m, ZF + h))])
    cn = D.canopy()
    zc = ZO2 + 1.6
    for k, i in enumerate((0, 2)):
        A = frame([X0, YC[i], zc], [0, -1.0, 0], [-1.0, 0, 0], [0, 0, 1.0])
        kit.add(f"CANOPY-{k + 1}", "Iron", cn.mirror([1, 0, 0]).transform(np.array([[0, -1.0, 0, X0], [1.0, 0, 0, YC[i]], [0, 0, 1.0, zc]])) if False else cn.transform(A) if np.linalg.det(A[:, :3]) > 0 else cn.transform(np.array([[0, -1.0, 0, X0], [1.0, 0, 0, YC[i]], [0, 0, 1.0, zc]])), P=print_flip(), key="CANOPY", group="yard")
    # ---- the hoists and the load
    for k, y in enumerate(HOISTS):
        lo, hi = D.hoist(k == 0)
        A = frame([X0, y + 1.6, ZLB], [-1.0, 0, 0], [0, 0, 1.0], [0, -1.0 if False else 1.0, 0])
        if np.linalg.det(A[:, :3]) < 0:
            A = frame([X0, y + 1.6, ZLB], [-1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0])
        A[:, 3] = [X0, y - A[1, 2] * 1.6, ZLB]
        kit.add("HOIST-loaded" if k == 0 else "HOIST-hook", "Iron", (lo + hi).transform(A), P=inv34(A), group="yard")
    kit.add("SLINGLOAD", "Walnut", D.slung_load().translate([X0 - 10.4, HOISTS[0], ZLB - 18.0 - 5.6]), group="yard")
    # ---- the platforms inside the tunnel
    for h, a, b in (("west", XC - TN + 0.15, XC - CLR_), ("east", XC + CLR_, XC + TN - 0.15)):
        ed = b if h == "west" else a
        s = 1 if h == "west" else -1
        m = box([a, PLAT[0], ZF], [b, PLAT[1], DOCK])
        g = [box([a - 1, y - 0.2, DOCK - 0.4], [b + 1, y + 0.2, DOCK + 1]) for y in np.arange(PLAT[0] + 2.8, PLAT[1] - 1, 2.8)]
        fc = [box([min(ed + s, ed - s * 0.8), y, ZF + 1.4], [max(ed + s, ed - s * 0.8), y + 11.6, DOCK - 3.0]) for y in np.arange(PLAT[0] + 1.4, PLAT[1] - 11, 13.2)]
        m = m - many(g + fc) - _hollow(a + (1.6 if s > 0 else 2.6), b - (2.6 if s > 0 else 1.6), PLAT[0] + 2.0, PLAT[1] - 2.0, ZF, DOCK - 1.8)
        kit.add("PLATFORM-" + h, "Brick", m, group="yard", change=(10.0, "Stone"), render=[("Brick", _split(m, ZF + 10.0, False)), ("Stone", _split(m, ZF + 10.0))])
    P = [("sacks", "west", 13.0), ("bales", "east", 12.0), ("casks", "west", 40.0), ("cases", "east", 52.0), ("bales", "west", PLAT[1] - PLAT[0] - 14.0), ("casks", "east", PLAT[1] - PLAT[0] - 14.0)]
    col = {"casks": "Walnut", "cases": "Walnut", "sacks": "Stone", "bales": "Stone"}
    cg = {k: D.cargo(k) for k in col}
    for k, (kd, h, v) in enumerate(P):
        x = XC - TN + 6.0 if h == "west" else XC + TN - 6.0
        kit.add(f"FREIGHT-{k + 1}-{kd}", col[kd], cg[kd].rotate([0, 0, 90 if h == "west" else -90]).translate([x, PLAT[0] + v, DOCK]), key="FREIGHT-" + kd, group="freight")
    A = _face(W, XC + TN - 0.1, PLAT[0] + 16 + 34.2 / 2, DOCK + 0.7)
    kit.add("HANDTRUCK", "Walnut", D.hand_truck().transform(A), P=inv34(A), group="freight")
    for k, (kd, y) in enumerate((("sacks", YC[0] + 21.0), ("cases", YC[1] + 22.0), ("casks", YC[2] + 23.0))):
        kit.add(f"FREIGHT-{k + 7}-{kd}", col[kd], cg[kd].rotate([0, 0, 90]).translate([X0 - 8.0, y, DOCK]), key="FREIGHT-" + kd, group="freight")


# ================================================================== the ground
PX0, PX1, PY0, PY1 = 4.0, 241.0, 8.0, 232.0


def base(kit, keep):
    for h in ("west", "east"):
        land = rect(PX0, PY0, XC - CLR_, PY1) if h == "west" else rect(XC + CLR_, PY0, PX1, PY1)
        cel = CEL[h]
        pl = land - off(cel, -5.0)
        m = slab(off(pl, -0.4), 0.0, 0.4) + slab(pl, 0.39, ZF)
        out = off(land - off(GP + PP, 1.2) - (rect(WD[0] - 0.5, WD[1] - 12.5, X0, WD[2] + 0.5) if h == "west" else rect(0, 0, 1, 1)), -0.8) - rect(XC - TW0 + 0.2, Y0, XC + TW0 - 0.2, Y1)
        j = []
        for i, y in enumerate(np.arange(PY0 + 3.6, PY1, 3.6)):
            j.append(rect(0, y - 0.2, 300, y + 0.2))
            j += [rect(x - 0.2, y, x + 0.2, y + 3.6) for x in np.arange(PX0 + (3.0 if i % 2 else 0.2), PX1, 5.6)]
        m = m - slab(cs_union(j) ^ out, ZF - 0.4, ZF + 1)
        u0, u1 = (XC - 36.6, XC - 29.6) if h == "west" else (XC + 29.6, XC + 36.6)                      # (nothing to see under the platforms and the dock)
        hid = _hollow(u0, u1, PLAT[0] + 3.0, PLAT[1] - 3.0, 0, 99, rib=5.0) + (_hollow(WD[0] + 3.6, X0 - 4.4, WD[1] + 4.0, WD[2] - 4.0, 0, 99, rib=5.0) if h == "west" else M())
        m = m - (hid ^ box([0, 0, -1], [300, 300, 20]))
        lips = slab(off(cel, -0.2) - off(cel, -1.8), ZF - 0.01, ZF + 1.4)
        clr = many([ext(rect(o.spec["cut"].bounds()[0] - 1.0, -9, o.spec["cut"].bounds()[2] + 1.0, 9), -12.0, 3.0).transform(o.local_frame()) for o in OPENINGS if o.wall == "W1" and o.block.z0 + o.v0 < 10])
        m = m + (lips - clr)
        for o in OPENINGS:
            if o.kind == "door" and o.wall == "W1" and o.block.z0 + o.v0 < 10 and (o.block is WEST) == (h == "west"):
                m = m + (ext(rect(-6.4, -0.41, 6.4, 0.0), 1.2, 5.2).transform(o.local_frame()))
        kit.add("PAVING-" + h, "Gray", m, group="foundation")


SECTIONS = (walls, bands, roofs, docks, base)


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
    OUT = os.path.join(HERE, "..", "..", "out", "dockett")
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
    kit.render_npz(os.path.join(OUT, "dockett.npz"))
    if "parts" in sys.argv:                          # the parts, the plates and their list, unsliced
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
        slice_check(os.path.join(OUT, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
