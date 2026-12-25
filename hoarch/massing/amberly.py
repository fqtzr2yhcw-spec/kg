"""Massing 138: a round barn (after the true-circular barns of Fulton County, Indiana, 1910s:
Utter-Gerig, Leedy, Haimbaugh, listed in the National Register's Round and Polygonal Barns study).

New: a building with no corners. A drum of boards on a stone basement under a great two-pitched
round roof with a cupola; an earth bank carries wagons up to a hooded door on the hay floor in
front, and the ground drops to the cow yard behind, where a milk house, a tile silo and a stone
wall make the yard.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
C = (0.0, 0.0)
R = 88.0
ZB, ZE = 34.0, 78.0                                                             # basement wall, eave
m.add("base", slab(circle(C, R + 1.6, 128), 0, ZB))
m.add("wall", slab(circle(C, R, 128), ZB - 1, ZE + 2))
m.add("trim", slab(circle(C, R + 2.2, 128), ZB - 0.6, ZB + 2.0) + slab(circle(C, R + 1.2, 128), ZE - 3.6, ZE - 1.4))
round_roof(m, C, [(R + 8, ZE - 4), (R + 1, ZE + 1.4), (62, ZE + 50), (15, ZE + 78), (0, ZE + 80)])
m.add("trim", slab(circle(C, 63.4, 128), ZE + 48.6, ZE + 50.6) - slab(circle(C, 58, 128), 0, 300))
# the cupola
ZC = ZE + 74
m.add("wall", slab(circle(C, 14, 12), ZC, ZC + 28))
for k in range(12):
    if k % 2 == 0:
        win_drum(m, C, 13.6, 15 + 30 * k, 5.0, ZC + 9, ZC + 24, bars=(1, 3), d=1.2)
m.add("trim", slab(circle(C, 15.4, 12), ZC + 5, ZC + 7) + slab(circle(C, 15.6, 12), ZC + 26, ZC + 28.4))
m.add("roof", M.cylinder(20, 18.4, 1.4, 12).translate([0, 0, ZC + 28]))
m.add("trim", M.cylinder(18, 1.0, 0.6, 12).translate([0, 0, ZC + 46]) + M.sphere(2.4, 20).translate([0, 0, ZC + 51]) + bx(-9, -0.6, ZC + 58, 9, 0.6, ZC + 59.6) + bx(5, -0.6, ZC + 56, 9, 0.6, ZC + 61.6))
# windows round the drum: a band above, square stall windows in the stone below
for k in range(24):
    az = -90 + 15 * k
    if abs(((az + 90 + 180) % 360) - 180) > 20:
        win_drum(m, C, R, az, 9.0, ZB + 15, ZB + 32, bars=(2, 2))
        m.add("trim", face_panel("x", -1, 0.0, rect(-6, ZB + 32, 6, ZB + 34.4), -0.8, 1.2).translate([0, -R, 0]).rotate([0, 0, az + 90]))
for k in range(24):
    az = -90 + 15 * k + 7.5
    if 20 < az < 160 and abs(az - 90) > 12:
        win_drum(m, C, R + 1.6, az, 9.0, 14, 26, bars=(2, 2), mat="base")
        m.add("trim", face_panel("x", -1, 0.0, rect(-6, 26, 6, 29), -0.8, 1.0).translate([0, -R - 1.6, 0]).rotate([0, 0, az + 90]))
# the hay floor door under a gabled hood, big enough for a wagon
D = Model()
D.add("wall", roof(rect_fp(-23, -R - 8, 23, -52), ZB - 1, sunk(gable_y(-23, 23, ZE + 14, 0.95), 1.3)))
D.add("roof", skin_roof([(-27.5, -R - 13), (27.5, -R - 13), (27.5, -40), (-27.5, -40)], gable_y(-23, 23, ZE + 14, 0.95), th=2.6, zlo=ZB))
win(D, "x", -1, -R - 8, -17, 17, ZB + 2, ZE + 8, pane="leaf", bars=(2, 1), sill=False, d=2.0, frame=1.2)
for s in (-1, 1):
    bar(D, "trim", (s * 16, -R - 6.6, ZB + 5), (s * 1, -R - 6.6, ZE + 5), 1.6)
    bar(D, "trim", (s * 1, -R - 6.6, ZB + 5), (s * 16, -R - 6.6, ZE + 5), 1.6)
win(D, "x", -1, -R - 8, -6, 6, ZE + 15, ZE + 30, pane="leaf", bars=(2, 1), sill=False)
bar(D, "deck", (0, -R + 6, ZE + 31.5), (0, -R - 17, ZE + 31.5), 2.4)
for mat in D.cuts:
    for c in D.cuts[mat]:
        m.cut(mat, c)
merge(m, D)
m.cut("roof", roof(rect_fp(-22, -R - 12, 22, -48), ZB, sunk(gable_y(-23, 23, ZE + 14, 0.95), 1.4)))
# the bank up to it, and the ground: high in front, the yard behind at the basement floor
m.add("base", M.hull_points([(x, y, z) for x, y, z in ((-30, -R - 2, 0), (30, -R - 2, 0), (-23, -R - 2, ZB + 1), (23, -R - 2, ZB + 1), (-23, -R - 14, ZB + 1), (23, -R - 14, ZB + 1), (-34, -R - 14, 0), (34, -R - 14, 0))]))
m.add("base", M.hull_points([(x, y, z) for x, y, z in ((23, -R - 13.9, ZB + 1), (23, -R - 2, ZB + 1), (24, -R - 14, 0), (24, -R + 4, 0), (96, -R - 14, 0), (110, -R + 10, 0), (60, -R - 14, 14), (62, -R + 6, 14))]))
m.add("base", bx(-116, -116, 0, 122, 124, 1.8))
# milk house, silo with its chute, the yard wall
block(m, 72, 60, 116, 100, 0, gable_x(60, 100, 40, 0.75), over=3.6, rake=3.6)
band(m, rect(72, 60, 116, 100), 0, 9, 1.2, mat="base")
grid(m, "y", 1, 116, (70, 90), 9, [(16, 32)], bars=(2, 2), lintel=True)
win(m, "x", 1, 100, 84, 95, 1.8, 30, pane="leaf", bars=(1, 2), sill=False, lintel=True)
grid(m, "x", 1, 100, (106,), 9, [(16, 32)], bars=(2, 2), lintel=True)
grid(m, "x", -1, 60, (106,), 9, [(16, 32)], bars=(2, 2), lintel=True)
m.add("upper", bx(90, 76, 52, 98, 84, 66))
block(m, 90, 76, 98, 84, 52, gable_x(76, 84, 66, 0.7), over=1.8, wall="upper", th=1.4)
sc = (-82.0, 78.0)
m.add("base", slab(circle(sc, 25, 72), 0, 6))
m.add("upper", slab(circle(sc, 23, 72), 5, 128))
for z in np.arange(12, 128, 9.6):
    m.add("chimney", slab(circle(sc, 23.8, 72), z, z + 1.2))
round_roof(m, sc, [(25.4, 125.4), (23.4, 127), (21, 137), (14, 146.5), (5, 150.5), (0, 151)], th=2.0, seg=72)
m.add("trim", M.cylinder(7, 3.4, 3.0, 20).translate([sc[0], sc[1], 149]))
d = np.array([0 - sc[0], 0 - sc[1]]) / np.hypot(*sc)
q = np.array(sc) + d * 25.0
m.add("wall", M.cube([9, 11, 118], False).translate([-4.5, -5.5, 0]).rotate([0, 0, float(np.degrees(np.arctan2(d[1], d[0])))]).translate([q[0], q[1], 5]))
for (x0, y0), (x1, y1) in (((-60, 96), (-60, 120)), ((-60, 120), (56, 120)), ((56, 120), (76, 100))):
    a, b = np.array((x0, y0), float), np.array((x1, y1), float)
    n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * 2.2
    m.add("base", M.hull_points([(*(p + s * n), z) for p in (a, b) for s in (-1, 1) for z in (0, 19)]))
    m.add("trim", M.hull_points([(*(p + s * n * 1.4), z) for p in (a, b) for s in (-1, 1) for z in (18.5, 21)]))
win_drum(m, C, R + 1.6, 90, 26, 1.8, 28, pane="leaf", bars=(2, 1), mat="base")
man(m, 40, -112, 0) if False else None
man(m, 0, -110, ZB - 3)
man(m, 20, 108, 1.8)
finish(m, sys.argv[2])
