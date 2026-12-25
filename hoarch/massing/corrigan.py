"""Massing 127: a coal breaker (after the anthracite breakers of eastern Pennsylvania: the Huber
Breaker, Ashley, 1939, over 130 ft high, HAER PA-204; and the timber breakers before it).

New: a building shaped by gravity. Coal goes up the covered plane behind to the head house and
falls through screens and pickers in four roofs stepping down like stairs, to pockets on legs
over the loading track. Boiler house with two stacks behind. Front faces -y, the track runs
under the front of the building.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab

m = Model()
Y0, Y1 = 74.0, 156.0
m.add("base", bx(8, Y0 - 2, 0, 232, Y1 + 2, 10))
# the four steps, each a shed roof rising to the right, the head house a gable over them all
STEPS = [(10, 72, Y0 + 4, Y1 - 4, 44, 0.42), (64, 126, Y0, Y1, 86, 0.42), (118, 182, Y0 - 1, Y1 + 1, 132, 0.42)]
for x0, x1, a, b, ze, s in STEPS:
    block(m, x0, a, x1, b, 0, shed(((x0, 0), (1, 0)), ze, s), over=3.0, rake=4.0)
    top = ze + s * (x1 - x0)
    n = 4
    for k, z in enumerate(np.arange(24.0, ze - 14, 22.0)):
        grid(m, "x", -1, a, even(x0 + 4, x1 - 4, n), 10.5, [(z, z + 13)], bars=(3, 3), lintel=True)
        grid(m, "x", 1, b, even(x0 + 4, x1 - 4, n), 10.5, [(z, z + 13)] if z > 60 or x0 < 60 else [], bars=(3, 3), lintel=True)
    # the light under each roof step: a long strip of sash facing the stair of roofs
    grid(m, "y", -1, x0, even(a + 5, b - 5, 5), 11.0, [(ze - 17, ze - 5)], bars=(3, 2), sill=False)
HX0, HX1, HY0, HY1 = 172.0, 226.0, Y0 - 3, Y1 - 12
block(m, HX0, HY0, HX1, HY1, 0, gable_y(HX0, HX1, 196.0, 0.62), over=3.4, rake=3.0)
for z in (40, 66, 92, 118, 144, 170):
    grid(m, "x", -1, HY0, even(HX0 + 4, HX1 - 4, 3), 11.0, [(z, z + 15)], bars=(3, 3), lintel=True)
    grid(m, "x", 1, HY1, even(HX0 + 4, HX1 - 4, 3), 11.0, [(z, z + 15)] if z in (118, 144, 170) else [], bars=(3, 3), lintel=True)
    grid(m, "y", 1, HX1, even(HY0 + 4, HY1 - 4, 4), 11.0, [(z, z + 15)], bars=(3, 3), lintel=True)
grid(m, "y", -1, HX0, even(HY0 + 4, HY1 - 4, 4), 11.0, [(172, 188)], bars=(3, 3), lintel=True)
m.add("upper", bx(188, HY0 + 20, 200, 210, HY1 - 16, 226))                    # the sheave house on its ridge
block(m, 188, HY0 + 20, 210, HY1 - 16, 205, gable_y(188, 210, 226, 0.6), over=2.4, wall="upper", th=1.8)
grid(m, "x", -1, HY0 + 20, (199,), 9, [(214, 223)], bars=(2, 2), mat="upper")
# loading pockets on legs over the track
PX0, PX1, PY0 = 84.0, 206.0, 20.0
block(m, PX0, PY0, PX1, Y0 + 2, 66, shed(((0, PY0), (0, 1)), 98, 0.40), over=3.0, rake=3.0, wall="upper")
grid(m, "x", -1, PY0, even(PX0 + 3, PX1 - 3, 7), 9.5, [(82, 94)], bars=(2, 2), mat="upper", lintel=True)
for x in np.linspace(PX0 + 3, PX1 - 3, 5):
    for y in (PY0 + 2.5,):
        m.add("deck", bx(x - 2.4, y - 2.4, 0, x + 2.4, y + 2.4, 67))
        bar(m, "deck", (x, y, 50), (x, y + 13, 66), 2.4)
for a, b in zip(np.linspace(PX0 + 3, PX1 - 3, 5)[:-1], np.linspace(PX0 + 3, PX1 - 3, 5)[1:]):
    m.add("base", M.hull_points([(u, v, 67) for u in (a + 4, b - 4) for v in (36, 62)] + [(u, v, 58) for u in (a + 9, b - 9) for v in (43, 55)]))
    bar(m, "deck", (a, PY0 + 2.5, 52), (a + 12, PY0 + 2.5, 66), 2.0)
# the coal plane: a covered incline climbing behind the steps from the mine-car dump
A, B = (30.0, 178.0, 20.0), (196.0, 178.0, 172.0)
gallery(m, "upper", A, B, 22.0, 20.0)
m.add("upper", bx(188, 142, 150, 222, 189, 196))
block(m, 188, 142, 222, 189, 160, gable_x(142, 189, 196, 0.5), over=2.4, wall="upper", th=1.8)
grid(m, "x", 1, 189, (198, 212), 9, [(172, 188)], bars=(2, 3), mat="upper", lintel=True)
for t in (0.22, 0.42, 0.62, 0.82, 0.965):
    x, z = A[0] + t * (B[0] - A[0]), A[2] + t * (B[2] - A[2])
    for s in (-1, 1):
        bar(m, "deck", (x, 178 + s * 13, 0), (x, 178 + s * 9, z + 1), 2.6)
    for k in np.arange(22, z - 6, 34):
        m.add("deck", bx(x - 1, 166, k, x + 1, 190, k + 2.4))
    for k in np.arange(22, z - 38, 34):
        bar(m, "deck", (x, 167, k + 1), (x, 189, k + 34), 1.6)
block(m, 8, 160, 52, 198, 0, gable_y(8, 52, 44, 0.5), over=2.6)               # the mine-car dump
win(m, "y", -1, 8, 169, 189, 0.5, 30, pane="leaf", bars=(2, 1), sill=False)
grid(m, "x", 1, 198, (20, 38), 9, [(16, 30)], bars=(2, 2), lintel=True)
# boiler house and its two stacks
block(m, 158, 196, 236, 236, 0, gable_x(196, 236, 38, 0.5), over=2.6)
grid(m, "x", 1, 236, even(161, 233, 4), 10, [(12, 30)], head="seg", bars=(2, 3))
win(m, "y", 1, 236, 208, 224, 0.5, 28, head="seg", pane="leaf", bars=(2, 1), sill=False)
for x in (178.0, 214.0):
    m.add("chimney", M.cylinder(150, 5.4, 4.2, 40).translate([x, 216, 10]) + M.cylinder(3, 5.6, 5.6, 40).translate([x, 216, 158]))
m.add("base", bx(8, 157, 0, 240, 238, 1.6))
track(m, "x", 48.0, -4.0, 246.0)
boxcar(m, "x", 48.0, 20.0, L=0.1) if False else None
man(m, 60, 14)
man(m, 224, 12, 0, 40)
finish(m, sys.argv[2])
