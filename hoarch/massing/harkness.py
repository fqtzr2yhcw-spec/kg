"""Massing 117: an iron foundry with a two-tier roof (after the foundry of the Phoenix Iron
Company, Phoenixville, Pennsylvania, 1882, by Amory Coffin: red sandstone walls, a clerestory
between the two tiers of the roof, jib cranes on the casting floor: HAER PA-493-A).

New: the section. A basilica for casting iron: a high nave the track runs straight into through
a great arch, clerestory windows down both sides, low lean-to aisles outside the columns and a
ventilator along the ridge. On the east side the cupola house stands up through the aisle with
two iron cupolas and a skip incline from the yard; on the street the pattern shop and office
turn a gable beside the nave's. Yard with a timber jib crane. Front faces -y.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, block, gable_y, gable_x, win, grid, even, band, cornice, flat_roof, bar, man, finish, skin_roof, roof, sunk,
                rect_fp, track, boxcar, face_panel, round_head, stack)
from manifold3d import Manifold as M, CrossSection as CS
from hoarch.core import rect, slab
import numpy as np

m = Model()
N0, N1, A0, A1 = 88.0, 166.0, 40.0, 214.0            # nave, outer walls of the aisles
Y0, Y1 = 14.0, 232.0
ZA, ZN = 40.0, 86.0                                  # eaves of the aisles and the nave
SA, SN = 0.42, 0.62
FL = 2.0
base = rect(0, 6, 236, 238) - rect(109, 0, 145, 18)
m.add("base", slab(base, 0.0, FL))

# the nave, its ventilator, the aisles
block(m, N0, Y0, N1, Y1, 0.0, gable_y(N0, N1, ZN, SN), over=4.0, rake=4.0)
xc = (N0 + N1) / 2
zr = ZN + (N1 - N0) / 2 * SN
m.add("upper", bx(xc - 11, Y0 + 18, zr - 12, xc + 11, Y1 - 18, zr + 9))
block(m, xc - 11, Y0 + 18, xc + 11, Y1 - 18, zr - 10, gable_y(xc - 11, xc + 11, zr + 9, SN), over=3.0, rake=2.5, wall="upper", th=2.0)
for s in (-1, 1):
    grid(m, "y", s, xc + s * 11, even(Y0 + 22, Y1 - 22, 12), 10.0, [(zr - 2.0, zr + 6.0)], mat="upper", bars=(1, 3), d=1.0, sill=False, pane="shadow")
for lo, hi, t, e in ((A0, N0 + 1, (1, 0), A0), (N1 - 1, A1, (-1, 0), A1)):
    g = [[((e, 0.0), t, ZA, SA)]]
    m.add("wall", roof(rect_fp(lo, Y0 + 4, hi, Y1 - 4), 0.0, sunk(g, 1.3)))
    fp = [(lo - 4 * (lo == A0), Y0 + 1), (hi + 4 * (hi == A1), Y0 + 1), (hi + 4 * (hi == A1), Y1 - 1), (lo - 4 * (lo == A0), Y1 - 1)]
    m.add("roof", skin_roof(fp, g, th=2.6))
P = rect(A0, Y0 + 4, A1, Y1 - 4) + rect(N0, Y0, N1, Y1)
band(m, P - rect(108, 0, 146, 30), 0.0, 9.0, 1.2, mat="base")
bays = even(Y0 + 8, Y1 - 8, 8)
for s, x in ((-1, A0), (1, A1)):                                              # buttresses and arched windows
    for y in [Y0 + 8 + (Y1 - Y0 - 16) * k / 8 for k in range(9)]:
        m.add("base", M.hull_points([(x + s * d, y + e * 2.6, z) for e in (-1, 1) for d, z in ((-1, 0), (4.5, 0), (4.5, 20), (-1, 32))]))
    for y in bays:
        if s > 0 and 118 < y < 170:
            continue
        win(m, "y", s, x, y - 7, y + 7, 12, 33, head="round", bars=(3, 3))
for s, x in ((-1, N0), (1, N1)):
    grid(m, "y", s, x, bays, 17.0, [(68, 80)], bars=(4, 2))
band(m, rect(N0, Y0, N1, Y1), ZN - 4.0, ZN - 0.6, 1.0)

# the street gable: the great arch for the track, tall windows beside it, a wheel window over it
for out, y in ((-1, Y0), (1, Y1)):
    win(m, "x", out, y, xc - 19, xc + 19, -1.0, 62, head="round", bars=(2, 1), sill=False, pane="leaf", d=2.4)
    grid(m, "x", out, y, (xc - 29, xc + 29), 9.0, [(16, 52)], head="round", bars=(2, 5))
    ring = CS.circle(9.0, 48).translate((xc, 82))
    m.cut("wall", face_panel("x", out, y, ring, -1.6, 3))
    m.add("glass", face_panel("x", out, y, ring, -2.4, -1.4))
    m.add("trim", face_panel("x", out, y, (ring - CS.circle(7.8, 48).translate((xc, 82))) + (ring ^ (rect(xc - 0.5, 60, xc + 0.5, 99) + rect(xc - 20, 81.5, xc + 20, 82.5))), -1.6, -0.6))
    grid(m, "x", out, y - out * 4, ((A1 + N1) / 2,) if out < 0 else ((A0 + N0) / 2, (A1 + N1) / 2), 15.0, [(12, 36)], head="round", bars=(3, 3))

# the pattern shop and office on the street
OX0, OX1, OY0, OY1, OZ = 4.0, 56.0, 14.0, 92.0, 74.0
block(m, OX0, OY0, OX1, OY1, 0.0, gable_y(OX0, OX1, OZ, 0.75), over=3.6, rake=3.0)
band(m, rect(OX0, OY0, OX1, OY1), 0.0, 9.0, 1.2, mat="base")
band(m, rect(OX0, OY0, OX1, OY1), 39.0, 41.4, 1.0)
band(m, rect(OX0, OY0, OX1, OY1), OZ - 4.0, OZ - 0.6, 1.0)
win(m, "x", -1, OY0, 24, 36, FL, 32, head="round", bars=(2, 1), sill=False, pane="leaf")
grid(m, "x", -1, OY0, (14.0, 46.0), 9.6, [(14, 34)], head="round", bars=(2, 3))
grid(m, "x", -1, OY0, (14.0, 30.0, 46.0), 9.6, [(48, 68)], head="round", bars=(2, 3))
win(m, "x", -1, OY0, 26, 34, 79, 89, head="round", bars=(2, 2))
grid(m, "y", -1, OX0, even(OY0 + 3, OY1 - 3, 5), 9.6, [(14, 34), (48, 68)], head="round", bars=(2, 3))
grid(m, "x", 1, OY1, (17.0,), 9.6, [(14, 34)], head="round", bars=(2, 3))
grid(m, "x", 1, OY1, (17.0, 43.0), 9.6, [(48, 68)], head="round", bars=(2, 3))
stack(m, 48.0, 78.0, 9, 9, 78, 118)

# the cupola house: a stone tower through the east aisle, two iron cupolas, the skip incline
CX0, CX1, CY0, CY1, CZ = 178.0, 226.0, 120.0, 170.0, 104.0
m.add("wall", bx(CX0, CY0, 0, CX1, CY1, CZ))
C = rect(CX0, CY0, CX1, CY1)
band(m, C, 0.0, 9.0, 1.2, mat="base")
band(m, C, 58.0, 60.4, 1.0)
cornice(m, C, CZ + 0.6, ((1.0, 3.0), (2.4, 2.0)))
flat_roof(m, C, CZ, ph=4.0)
for y in (CY0 + 13, CY1 - 13):
    m.add("chimney", M.cylinder(44.0, 7.5, 7.5, 40).translate([204, y, CZ - 1]) + M.cylinder(2.0, 8.6, 8.6, 40).translate([204, y, CZ + 26]) +
          M.cylinder(7.0, 7.5, 10.5, 40).translate([204, y, CZ + 42]) + M.cylinder(6.0, 10.5, 10.5, 40).translate([204, y, CZ + 49]) +
          M.cylinder(5.0, 10.5, 3.0, 40).translate([204, y, CZ + 55]))
grid(m, "y", 1, CX1, (CY0 + 13, CY1 - 13), 11.0, [(16, 42), (68, 92)], head="round", bars=(2, 3))
grid(m, "x", -1, CY0, (215.0,), 9.0, [(68, 92)], head="round", bars=(2, 3))
win(m, "x", 1, CY1, 206, 222, 66, 92, head="round", bars=(2, 1), sill=False, pane="leaf")
for x in (208.5, 219.5):                                                       # the incline from the yard
    bar(m, "deck", (x, CY1 + 58, FL), (x, CY1 - 1, 65), 2.2)
    for k in (0.28, 0.55, 0.82):
        m.add("deck", bx(x - 1, CY1 + 58 - 59 * k - 1, FL - 0.5, x + 1, CY1 + 58 - 59 * k + 1, FL + 63 * k))
for k in np.linspace(0.02, 0.98, 22):
    y, z = CY1 + 58 - 59 * k, FL + 63 * k
    m.add("deck", bx(208, y - 0.8, z - 0.2, 220, y + 0.8, z + 1.0))
m.add("chimney", bx(209.5, CY1 + 30, FL + 29, 218.5, CY1 + 40, FL + 39))

# the yard west of the aisle: jib crane, flasks, a sand bin
m.add("deck", bx(14, 122, 0, 19, 127, 70) + bx(12, 105, 62, 20.5, 127, 66) + bx(8, 116, 0, 25, 133, FL + 3))
bar(m, "deck", (16.5, 90 + 14, 64), (16.5, 124, 40), 3.0)
bar(m, "deck", (16.5, 96, 64), (16.5, 126, 64), 3.6)
m.add("chimney", bx(15.9, 100, 40, 17.1, 101.2, 63) + bx(14.5, 98.6, 36, 18.5, 102.6, 41))
for i, (x, y, n) in enumerate(((10, 150, 4), (24, 152, 3), (12, 168, 2), (26, 170, 5))):
    for k in range(n):
        m.add("chimney", bx(x - 5, y - 6, FL - 0.3 + 4 * k, x + 5, y + 6, FL + 3.4 + 4 * k) + bx(x - 5.8, y - 1, FL + 4 * k, x + 5.8, y + 1, FL + 3.8 + 4 * k))
for i in range(2):
    m.add("deck", bx(4, 186 + i * 22, 0, 32, 188 + i * 22, 16) + bx(4, 186 + i * 22, 0, 6, 208 + i * 22, 16) + bx(30, 186 + i * 22, 0, 32, 208 + i * 22, 16))
m.add("deck", bx(4, 230, 0, 32, 232, 16))
m.add("base", M.hull_points([(x, y, z) for x, y, z in ((6, 188, 1), (30, 188, 1), (6, 208, 1), (30, 208, 1), (18, 204, 13), (18, 196, 12))]) +
      M.hull_points([(x, y, z) for x, y, z in ((6, 210, 1), (30, 210, 1), (6, 230, 1), (30, 230, 1), (16, 224, 10), (20, 218, 9))]))
track(m, "y", xc, -34.0, Y0 + 1)
man(m, 78, 0)
man(m, 34, 106, FL, 60)
finish(m, sys.argv[2])
