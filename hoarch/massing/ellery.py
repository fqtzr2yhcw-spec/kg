"""Massing 115: a textile mill astride its river (after the Crown and Eagle Mills, North
Uxbridge, Massachusetts, 1825 and 1830, joined in 1851 by a mill built across the Mumford
River on a masonry arch: HABS MA-991).

New: a factory with a river through the middle of it. Two long mills stand on either bank,
gable ends to the front, and a third is built over the water between them on two arches, so
the plan is a U round a mill pool. The attics are lit by a clerestory that runs the length of
each roof. The stair tower with its bell stands in front of one gable; the other gable has the
hoist beam and a loading door on every floor. Boiler house and stack behind. Front faces -y.
Selective compression: the real mills are far longer.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, block, gable_x, gable_y, hip, win, grid, even, band, bar, man, finish, skin_roof, shed, stack,
                rect_fp, boulder, face_panel, round_head)
from manifold3d import Manifold as M, CrossSection as CS
from hoarch.core import rect, slab, poly
import numpy as np

m = Model()
XE, YE = 248.0, 242.0
ZB, ZLO, ZHI = 16.0, 5.0, 11.0                       # the banks, the tail water, the pond behind
W0, W1, E0, E1 = 8.0, 92.0, 156.0, 240.0             # the west and east mills (84 wide)
YF, YC, YB = 34.0, 112.0, 196.0                      # gable fronts, the river mill's front, the back wall
Z1, Z2, ZE = ZB + 48.0, ZB + 92.0, ZB + 136.0        # floors and eave
SL = 0.55

# ground: two banks, the river bed and its water, a step of falling water under the arches
m.add("base", bx(0, 0, 0, W1, YE, ZB) + bx(E0, 0, 0, XE, YE, ZB) + bx(W1 - 1, 0, 0, E0 + 1, YE, 2.4))
m.add("water", bx(W1 - 0.5, 0, 2.0, E0 + 0.5, YB - 30, ZLO) + bx(W1 - 0.5, YB - 32, 2.0, E0 + 0.5, YE, ZHI))
for i, (x, y, r) in enumerate(((104, 26, 4.5), (143, 60, 5.5), (112, 78, 4.0), (147, 14, 3.5), (100, 92, 4.0))):
    m.add("base", boulder((x, y), r, squash=0.8, seed=40 + i).translate([0, 0, 5.0]))

# the mills on the banks, clerestory roofs
for x0, x1 in ((W0, W1), (E0, E1)):
    block(m, x0, YF, x1, YB, ZB, gable_y(x0, x1, ZE, SL), over=3.6, rake=3.0)
    i = 15.0
    zc = ZE + i * SL + 9.5
    block(m, x0 + i, YF + 5, x1 - i, YB - 5, ZE - 4, gable_y(x0 + i, x1 - i, zc, SL), over=2.6, rake=1.8, wall="upper")
    for s, x in ((-1, x0 + i), (1, x1 - i)):
        grid(m, "y", s, x, even(YF + 8, YB - 8, 12), 9.0, [(zc - 6.8, zc - 1.6)], bars=(3, 1), mat="upper", d=1.2, sill=False)
# the mill over the river: its ground storey is two open arches
# (its roof runs back into the bank mills' roofs as far as their ridges, meeting them in valleys)
t = Model()
block(t, W1 - 43, YC, E0 + 43, YB, Z1 - 1, gable_x(YC, YB, ZE, SL), over=3.6, rake=0.0)
yr = (YC + YB) / 2
plan = poly([(W1 + 4, YC - 4), (E0 - 4, YC - 4), (E0 + 42, yr), (E0 - 4, YB + 4), (W1 + 4, YB + 4), (W1 - 42, yr)])
for mat in ("wall", "roof"):
    m.add(mat, t.solid(mat) ^ (slab(plan, ZE - 6, ZE + 60) if mat == "roof" else slab(rect(W1 - 1, 0, E0 + 1, 300), 0, 300) + slab(plan, ZE + 0.5, ZE + 60)))
arches = rect(W1 - 1, 0.0, E0 + 1, Z1)
xm = (W1 + E0) / 2
for a, b in ((W1 + 3, xm - 3.5), (xm + 3.5, E0 - 3)):
    arches = arches - CS([round_head(a, b, -1.0, Z1 - 10.0 - (b - a) / 2)])
m.add("base", face_panel("x", -1, YC, arches, 0.6, YC - YB - 0.6))
for y in (YC - 7.0, YB):                                                      # cutwaters on the middle pier
    m.add("base", M.hull_points([(xm + s * 3.5, y + 7.0 * (y < YB), z) for s in (-1, 1) for z in (0.0, 15.0)] +
                                [(xm, y if y < YB else y + 7.0, z) for z in (0.0, 12.0)]))
# string courses and the frieze under the eave
U = rect(W0, YF, W1, YB) + rect(E0, YF, E1, YB) + rect(W1 - 1, YC, E0 + 1, YB)
band(m, U, Z1 - 1.2, Z1 + 0.8, 0.9)
band(m, U, Z2 - 1.2, Z2 + 0.8, 0.9)
band(m, U, ZE - 5.0, ZE - 1.0, 1.2)
band(m, rect(W0, YF, W1, YB) + rect(E0, YF, E1, YB), 0.0, ZB + 6.0, 0.8, mat="base")

rows = [(ZB + 13, ZB + 38), (Z1 + 9, Z1 + 34), (Z2 + 9, Z2 + 34)]
kw = dict(head="seg", bars=(3, 4))
for s, x in ((-1, W0), (1, E1)):
    grid(m, "y", s, x, even(YF + 4, YB - 4, 9), 9.6, rows, **kw)
for s, x in ((1, W1), (-1, E0)):
    grid(m, "y", s, x, even(YF + 4, YC - 2, 4), 9.6, rows, **kw)
for s, y in ((-1, YC), (1, YB)):
    grid(m, "x", s, y, even(W1 + 1, E0 - 1, 3), 9.6, rows[1:], **kw)
for x0, x1 in ((W0, W1), (E0, E1)):
    grid(m, "x", 1, YB, even(x0 + 3, x1 - 3, 4), 9.6, rows, **kw)
    win(m, "x", 1, YB, (x0 + x1) / 2 - 5, (x0 + x1) / 2 + 5, ZE + 2, ZE + 14, head="round")
# west gable: a loading door on each floor under the hoist beam
xc = (W0 + W1) / 2
for z in (ZB + 0.5, Z1 + 1.0, Z2 + 1.0):
    win(m, "x", -1, YF, xc - 7.5, xc + 7.5, z, z + 28, head="seg", bars=(2, 1), sill=False, pane="leaf")
grid(m, "x", -1, YF, (W0 + 13, W1 - 13), 9.6, rows, **kw)
m.add("deck", bx(xc - 1.6, YF - 14, ZE + 1.0, xc + 1.6, YF + 2, ZE + 4.4))
m.add("chimney", bx(xc - 1.0, YF - 12, ZE - 3.0, xc + 1.0, YF - 9.5, ZE + 1.2))
bar(m, "deck", (xc, YF, ZE - 7), (xc, YF - 10, ZE + 1.5), 1.6)
m.add("deck", bx(xc - 11, YF - 12, ZB - 1, xc + 11, YF - 0.5, ZB + 0.6))
# east gable: the stair tower and its belfry
TX0, TX1, TY0, TY1 = 181.0, 215.0, 4.0, YF + 2
ZT = ZE + 38.0
T = rect(TX0, TY0, TX1, TY1)
m.add("wall", bx(TX0, TY0, 0, TX1, TY1, ZT))
band(m, T, 0.0, ZB + 6, 0.8, mat="base")
for z in (Z1, Z2, ZE - 2.0):
    band(m, T, z - 1.2, z + 0.8, 0.9)
band(m, T, ZT - 4, ZT, 1.4)
band(m, T, ZT - 0.5, ZT + 1.6, 2.6)
xt = (TX0 + TX1) / 2
win(m, "x", -1, TY0, xt - 6, xt + 6, ZB + 0.6, ZB + 30, head="round", bars=(2, 1), sill=False, pane="leaf")
grid(m, "x", -1, TY0, (xt,), 9.0, [(Z1 + 4, Z1 + 28), (Z2 + 4, Z2 + 28)], **kw)
for s, x in ((-1, TX0), (1, TX1)):
    grid(m, "y", s, x, ((TY0 + YF) / 2,), 9.0, [(ZB + 28, ZB + 50), (Z1 + 28, Z1 + 50), (Z2 + 28, Z2 + 48)], head="seg", bars=(3, 3))
m.add("trim", M.cylinder(1.6, 8.0, 8.0, 48).rotate([90, 0, 0]).translate([xt, TY0 + 0.4, ZT - 17]))              # the clock
m.add("glass", M.cylinder(2.2, 6.4, 6.4, 48).rotate([90, 0, 0]).translate([xt, TY0 + 0.8, ZT - 17]))
grid(m, "y", -1, TX0, ((TY0 + TY1) / 2,), 9.0, [(ZT - 28, ZT - 8)], head="round", bars=(1, 1))
grid(m, "y", 1, TX1, ((TY0 + TY1) / 2,), 9.0, [(ZT - 28, ZT - 8)], head="round", bars=(1, 1))
bf = bx(TX0 + 5, TY0 + 5, ZT + 1, TX1 - 5, TY1 - 3, ZT + 28)
yt = (TY0 + 5 + TY1 - 3) / 2
bf = bf - face_panel("x", -1, TY0, CS([round_head(xt - 7, xt + 7, ZT + 6, ZT + 17)]), 10, -60)
bf = bf - face_panel("y", -1, TX0, CS([round_head(yt - 7.5, yt + 7.5, ZT + 6, ZT + 16)]), 10, -60)
m.add("upper", bf)
m.add("chimney", M.cylinder(9.0, 5.5, 2.0, 32).translate([xt, yt, ZT + 9]) + M.cylinder(10.0, 0.9, 0.9, 12).translate([xt, yt, ZT + 17]) +
      M.cylinder(1.4, 6.0, 5.5, 32).translate([xt, yt, ZT + 8]))
m.add("trim", bx(TX0 + 3.6, TY0 + 3.6, ZT + 27, TX1 - 3.6, TY1 - 1.6, ZT + 30))
m.add("roof", M.hull_points([(x, y, ZT + 30) for x in (TX0 + 2.6, TX1 - 2.6) for y in (TY0 + 2.6, TY1 - 0.6)] +
                            [(xt + a, yt + b, ZT + 50) for a in (-2, 2) for b in (-2, 2)]))
m.add("trim", M.cylinder(12.0, 1.0, 0.4, 12).translate([xt, yt, ZT + 49.5]))

# boiler house and stack behind the west mill; coal door
block(m, W0, YB - 1, 74.0, 236.0, ZB, shed(((0.0, 236.0), (0, -1)), ZB + 26, 0.28), over=2.4, th=2.0)
grid(m, "x", 1, 236.0, (20.0, 60.0), 9.6, [(ZB + 8, ZB + 21)], head="seg", bars=(3, 2))
win(m, "x", 1, 236.0, 32.5, 47.5, ZB + 0.5, ZB + 21, bars=(2, 1), sill=False, pane="leaf")
m.add("base", bx(73, 208, ZB - 1, 91.5, 230, ZB + 14))
m.add("chimney", M.cylinder(196.0, 8.6, 6.0, 8).rotate([0, 0, 22.5]).translate([82, 219, ZB + 13]) +
      M.cylinder(4.0, 6.0, 8.2, 8).rotate([0, 0, 22.5]).translate([82, 219, ZB + 203]) +
      M.cylinder(3.0, 8.2, 8.2, 8).rotate([0, 0, 22.5]).translate([82, 219, ZB + 207]))
# the headgate frame at the pond, a plank footbridge over the tail water
for x in np.linspace(W1 + 6, E0 - 6, 5):
    m.add("deck", bx(x - 1, 214, 2, x + 1, 217, ZB + 12))
m.add("deck", bx(W1 - 4, 213, ZB + 10, E0 + 4, 218, ZB + 12) + bx(W1 - 4, 207, ZB - 1, E0 + 4, 214, ZB + 0.6))
m.add("deck", bx(W1 - 6, 8, ZB - 0.4, E0 + 6, 20, ZB + 1.2))
for y in (8.4, 19.6):
    m.add("trim", bx(W1 - 6, y - 0.4, ZB + 9, E0 + 6, y + 0.4, ZB + 10))
    for x in np.linspace(W1 - 5.5, E0 + 5.5, 9):
        m.add("trim", bx(x - 0.5, y - 0.5, ZB, x + 0.5, y + 0.5, ZB + 9.4))
man(m, 34, 14, ZB + 0.0)
man(m, 172, 20, ZB, 40)
finish(m, sys.argv[2])
