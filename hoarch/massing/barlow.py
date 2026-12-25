"""Massing 128: a country grain elevator (after the wood-crib elevators of Illinois and the
prairies: bins of 2x4 and 2x6 lumber laid flat, HABS IL-1133 Penfield and Caldwell).

New: a trackside row. The tall crib house with its cupola stands in the middle, a lower bin annex
at one end, two steel tanks at the other, a drive shed across the front where wagons and trucks
go through, the office with its scale, and a brick engine house. A track behind takes the grain.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
X0, X1, Y0, Y1 = 88.0, 178.0, 84.0, 178.0
m.add("base", bx(X0 - 2, Y0 - 2, 0, X1 + 2, Y1 + 2, 9))
block(m, X0, Y0, X1, Y1, 0, gable_y(X0, X1, 150, 0.72), over=4.0, rake=4.0)
CX0, CX1, CY0, CY1 = 111.0, 155.0, 88.0, 174.0                                 # the cupola: the head of the leg
block(m, CX0, CY0, CX1, CY1, 160, gable_y(CX0, CX1, 218, 0.72), over=3.4, rake=3.4, wall="upper")
grid(m, "x", -1, CY0, (123, 143), 9.5, [(196, 212)], bars=(2, 2), mat="upper", lintel=True)
grid(m, "x", 1, CY1, (123, 143), 9.5, [(196, 212)], bars=(2, 2), mat="upper", lintel=True)
for s, x in ((-1, CX0), (1, CX1)):
    grid(m, "y", s, x, even(CY0 + 4, CY1 - 4, 3), 9.5, [(196, 212)], bars=(2, 2), mat="upper", lintel=True)
grid(m, "x", 1, Y1, (106, 160), 9.5, [(120, 136)], bars=(2, 2), lintel=True)
win(m, "x", 1, Y1, 124, 142, 10, 40, pane="leaf", bars=(2, 1), sill=False, lintel=True)
for x in (X0 + 1.5, X1 - 1.5):                                                 # corner boards
    for y in (Y0 + 1.5, Y1 - 1.5):
        m.add("trim", bx(x - 2.4, y - 2.4, 9, x + 2.4, y + 2.4, 150))
# the drive shed across the front, open both ends, with earth-and-plank ramps
DX0, DX1, DY0 = 76.0, 190.0, 42.0
block(m, DX0, DY0, DX1, Y0 + 1, 0, gable_x(DY0, Y0, 58, 0.62), over=3.0, rake=3.0)
for s, x in ((-1, DX0), (1, DX1)):
    m.cut("wall", bx(min(x, x - s * 6), DY0 + 7, 12, max(x, x - s * 6) + 0.01, Y0 - 7, 52))
    m.add("leaf", bx(min(x - s * 6, x - s * 7), DY0 + 7, 11, max(x - s * 6, x - s * 7), Y0 - 7, 53))
    m.add("base", yz_panel([(DY0 + 4, 0), (Y0 - 4, 0), (Y0 - 4, 12), (DY0 + 4, 12)], *sorted((x, x + s * 1))) +
          M.hull_points([(u, v, w) for v in (DY0 + 4, Y0 - 4) for u, w in ((x, 0), (x, 12), (x + s * 46, 0), (x + s * 46, 0.8))]))
grid(m, "x", -1, DY0, even(DX0 + 4, DX1 - 4, 5), 10, [(28, 44)], bars=(2, 2), lintel=True)
m.add("upper", bx(118, 48, 60, 148, Y0, 98))                                   # the dump-leg dormer over the pit
block(m, 118, 48, 148, Y0 + 1, 62, gable_y(118, 148, 98, 0.6), over=2.4, wall="upper", th=2.0)
grid(m, "x", -1, 48, (133,), 10, [(80, 95)], bars=(2, 2), mat="upper", lintel=True)
# the bin annex and the conveyor house along its ridge
AX1 = 242.0
m.add("base", bx(X1, Y0 + 4, 0, AX1 + 2, Y1 - 4, 9))
block(m, X1 - 1, Y0 + 6, AX1, Y1 - 6, 0, gable_x(Y0 + 6, Y1 - 6, 98, 0.62), over=3.4, rake=3.4)
block(m, X1 - 2, 118, AX1 - 4, 144, 116, gable_x(118, 144, 134, 0.6), over=2.4, wall="upper", th=2.0)
grid(m, "x", -1, 118, (194, 218), 9, [(126, 133)], bars=(3, 1), mat="upper", sill=False)
grid(m, "x", 1, 144, (194, 218), 9, [(126, 133)], bars=(3, 1), mat="upper", sill=False)
grid(m, "y", 1, AX1 - 4, (131,), 9, [(124, 135)], bars=(2, 2), mat="upper")
win(m, "y", 1, AX1, 122, 140, 10, 36, pane="leaf", bars=(2, 1), sill=False, lintel=True)
grid(m, "y", 1, AX1, (108, 154), 9, [(82, 96)], bars=(2, 2), lintel=True)
for z in np.arange(26, 96, 14):                                                # tie-rod bands round the bins
    m.add("trim", bx(X1, Y0 + 5, z, AX1 + 1, Y1 - 5, z + 1.6) - bx(X1 - 1, Y0 + 6.2, z - 1, AX1 - 0.2, Y1 - 6.2, z + 3))
# two steel tanks at the other end, a spout to each
for c in ((44.0, 106.0), (44.0, 162.0)):
    m.add("base", slab(circle(c, 29, 72), 0, 5))
    m.add("trim", slab(circle(c, 26, 72), 5, 92))
    for z in np.arange(12, 92, 12):
        m.add("trim", slab(circle(c, 26.8, 72), z, z + 1.4))
    m.add("roof", cone(c, 28, 91.5, 15, 72, r_top=4) + cone(c, 4.6, 106, 5, 32))
    tube(m, "trim", (c[0], c[1], 108), (CX0 + 1, 132, 186), 2.2)
# office with its scale; the engine house
block(m, 200, 12, 242, 48, 0, gable_y(200, 242, 36, 0.6), over=3.0)
win(m, "x", -1, 12, 205, 215, 2, 28, pane="leaf", bars=(1, 3), sill=False, lintel=True)
grid(m, "x", -1, 12, (229,), 13, [(13, 28)], bars=(2, 2), lintel=True)
grid(m, "y", -1, 200, (30,), 13, [(13, 28)], bars=(3, 2), lintel=True)
grid(m, "y", 1, 242, (30,), 11, [(13, 28)], bars=(2, 2), lintel=True)
stack(m, 235, 40, 6, 6, 30, 64)
m.add("deck", bx(150, 14, 0, 192, 34, 3))                                      # the scale
block(m, 22, 14, 62, 56, 0, gable_y(22, 62, 34, 0.55), over=2.6)
grid(m, "x", -1, 14, (42,), 14, [(10, 28)], head="seg", bars=(3, 3))
win(m, "y", 1, 62, 26, 42, 0.5, 28, head="seg", pane="leaf", bars=(2, 1), sill=False)
grid(m, "y", -1, 22, (35,), 11, [(12, 28)], head="seg", bars=(2, 3))
m.add("chimney", M.cylinder(56, 3.0, 2.4, 24).translate([32, 46, 30]))
# the car spout behind, the ground
for x in (126.0, 140.0):
    tube(m, "trim", (x, Y1 - 1, 128), (x, Y1 + 22, 80), 2.2)
    tube(m, "trim", (x, Y1 + 22, 80.4), (x, Y1 + 24, 66), 2.2)
    bar(m, "deck", (x, Y1, 92), (x, Y1 + 21, 84), 1.6)
m.add("base", bx(12, 6, 0, 246, 200, 1.6))
track(m, "x", 222.0, -4.0, 252.0)
boxcar(m, "x", 222.0, 134.0)
man(m, 110, 24)
man(m, 184, 60, 0, 30)
finish(m, sys.argv[2])
