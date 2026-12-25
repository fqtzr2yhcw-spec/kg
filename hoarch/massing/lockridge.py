"""Massing 119: a corner department store of the Chicago School (after the Schlesinger & Mayer,
later Carson Pirie Scott, store, State and Madison Streets, Chicago, 1899-1904, by Louis
Sullivan: ornamented iron show windows round the two lower floors, a plain grid of broad
Chicago windows over them, and a round corner with the entrance in it).

New: the round corner. Two street fronts of equal weight are turned by a drum of tall narrow
windows that carries the entrance and runs up past the cornice; the lower two floors are all
show windows, the office floors a grid of three-part Chicago windows, the top floor an open
loggia under a flat, far-out slab cornice. Above the second floor the plan becomes an L round a
light court with a big skylight. Fronts face -y and -x; plain party walls behind.
Compressed from twelve storeys to six.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, win, grid, even, band, cornice, flat_roof, bar, man, finish, face_panel, win_drum, fire_escape,
                roof_tank, stack, frustum)
from manifold3d import Manifold as M, CrossSection as CS, JoinType
from hoarch.core import rect, slab, circle
import numpy as np

m = Model()
W, D, R, C = 212.0, 194.0, 35.0, (32.0, 32.0)
ZF, Z2, Z3 = 3.0, 58.0, 100.0
FL = [Z3, Z3 + 38, Z3 + 76]
ZT, ZC = Z3 + 114.0, Z3 + 150.0                       # the loggia's floor, the cornice
drum = circle(C, R, 96)
full = rect(C[0], 0, W, D) + rect(0, C[1], W, D) + drum
court = rect(132.0, 118.0, W + 5, D + 5)
upper = full - court
sw = (rect(C[0], -9, W, D) + rect(-9, C[1], W, D) + circle(C, 44.0, 96))
m.add("base", slab(sw, 0.0, ZF))
m.add("wall", slab(full, ZF - 0.5, Z3) + slab(upper, Z3 - 0.5, ZC))
m.add("wall", slab(drum, ZF, ZC + 12.0))
band(m, full, Z2 - 2.0, Z2 + 1.0, 1.2)
band(m, full, Z3 - 5.0, Z3 - 1.0, 1.4)
band(m, full, Z3 - 1.2, Z3 + 1.6, 2.8)
for z in FL[1:] + [ZT]:
    band(m, upper, z - 1.4, z + 0.6, 0.7)
# the slab cornice on the street sides only, stopping at the party walls
street = rect(-20, -20, W + 0.6, 60) + rect(-20, -20, 60, D + 0.6)
for d, z0, z1 in ((1.6, ZC - 3, ZC - 1), (4.5, ZC - 1.2, ZC + 0.6), (8.5, ZC + 0.4, ZC + 3.4)):
    m.add("trim", slab((upper.offset(d, JoinType.Round, 2.0, 96) - upper.offset(-2.0, JoinType.Miter)) ^ street, z0, z1))
flat_roof(m, upper, ZC, ph=7.0)
for d, z0, z1 in ((1.6, ZC + 9, ZC + 11), (3.4, ZC + 11, ZC + 13.6)):
    m.add("trim", slab(circle(C, R + d, 96), z0, z1))
m.add("roof", M.cylinder(5.0, R + 0.5, R - 9, 96).translate([C[0], C[1], ZC + 13.4]))
m.add("trim", M.cylinder(34.0, 0.9, 0.5, 12).translate([C[0], C[1], ZC + 18]) + M.cylinder(3.0, 3.0, 1.2, 24).translate([C[0], C[1], ZC + 18]))


def chicago(axis, at, u0, u1, z0, z1, d=1.6):
    """One broad fixed light between two narrow sashes."""
    win(m, axis, -1, at, u0, u1, z0, z1, bars=(1, 1), d=d)
    k = 0.21 * (u1 - u0)
    for u in (u0 + k, u1 - k):
        m.add("trim", face_panel(axis, -1, at, rect(u - 0.6, z0, u + 0.6, z1), -d, -d + 0.8))
    for a, b in ((u0, u0 + k), (u1 - k, u1)):
        zc = (z0 + z1) / 2
        m.add("trim", face_panel(axis, -1, at, rect(a, zc - 0.35, b, zc + 0.35), -d, -d + 0.8))


fx, fy = even(C[0] + 13, W - 3, 5), even(C[1] + 13, D - 3, 5)
for axis, cs, w in (("x", fx, 25.0), ("y", fy, 21.6)):
    for c in cs:
        win(m, axis, -1, 0.0, c - w / 2 - 1, c + w / 2 + 1, ZF + 6, Z2 - 14, bars=(1, 1), sill=False)      # show windows
        win(m, axis, -1, 0.0, c - w / 2 - 1, c + w / 2 + 1, Z2 - 11.5, Z2 - 4.5, bars=(6, 1), sill=False)   # and their transoms
        win(m, axis, -1, 0.0, c - w / 2 - 1, c + w / 2 + 1, Z2 + 7, Z3 - 9, bars=(3, 1), sill=False)
        for z in FL:
            chicago(axis, 0.0, c - w / 2, c + w / 2, z + 9, z + 31)
        win(m, axis, -1, 0.0, c - w / 2 - 1.5, c + w / 2 + 1.5, ZT + 8, ZC - 6, bars=(1, 1), sill=False, d=5.0)    # the loggia
        for u in (c - w / 6, c + w / 6):
            m.add("trim", face_panel(axis, -1, 0.0, rect(u - 1.1, ZT + 7.8, u + 1.1, ZC - 5.8), -2.4, -0.2))
# the drum: tall narrow lights, three arched doors at the foot under an iron canopy
for az in (-171, -153, -135, -117, -99):
    for z in FL:
        win_drum(m, C, R, az, 7.6, z + 7, z + 32, bars=(1, 3))
    win_drum(m, C, R, az, 7.6, ZT + 7, ZC - 5, bars=(1, 2))
    win_drum(m, C, R, az, 7.6, Z2 + 7, Z3 - 9, bars=(1, 2))
for az in (-162, -144, -126, -108):
    m.add("trim", M.cylinder(ZC + 9 - Z3, 1.1, 1.1, 12).translate([C[0] + R * np.cos(np.radians(az)), C[1] + R * np.sin(np.radians(az)), Z3]))
for az in (-167, -135, -103):
    win_drum(m, C, R, az, 14.0, ZF + 0.5, Z2 - 8, head="round", bars=(2, 1), pane="leaf" if az == -135 else "glass", d=2.4)
can = (M.cylinder(2.4, R + 11, R + 11, 96) - M.cylinder(6.0, R - 1, R - 1, 96).translate([0, 0, -2])).translate([C[0], C[1], Z2 - 5.0])
m.add("trim", can ^ bx(-30, -30, 0, C[0] + 6, C[1] + 6, 300))

# party walls, the light court and its skylight
kw = dict(head="seg", bars=(2, 2))
grid(m, "y", 1, W, even(8, 116, 5), 9.6, [(z + 9, z + 30) for z in FL + [ZT]], **kw)
grid(m, "x", 1, D, even(6, 130, 6), 9.6, [(z + 9, z + 30) for z in [Z2] + FL + [ZT]], **kw)
grid(m, "y", 1, 132.0, even(122, D - 4, 3), 9.6, [(z + 9, z + 30) for z in FL + [ZT]], **kw)
grid(m, "x", 1, 118.0, even(136, W - 4, 3), 9.6, [(z + 9, z + 30) for z in FL + [ZT]], **kw)
flat_roof(m, court ^ rect(0, 0, W, D), Z3 - 2.0, ph=4.0, coping=1.2)
m.add("trim", bx(150, 134, Z3 - 3, 198, 180, Z3 + 5))
m.add("glass", frustum((151, 135, 197, 179), Z3 + 4.8, (170, 154, 178, 160), Z3 + 17))
for k in range(9):
    x = 152 + 44 * k / 8
    for y0, y1 in ((135.2, 154), (178.8, 160)):
        bar(m, "trim", (x, y0, Z3 + 5), (170.5 + 7 * k / 8, y1, Z3 + 17), 0.8)
for k in range(1, 7):
    y = 135 + 44 * k / 7
    for x0, x1 in ((151.2, 170), (196.8, 178)):
        bar(m, "trim", (x0, y, Z3 + 5), (x1, 154.5 + 5 * k / 7, Z3 + 17), 0.8)
win(m, "x", 1, D, 40, 62, ZF, 34, bars=(2, 1), sill=False, pane="leaf")
win(m, "x", 1, D, 150, 176, ZF, 34, bars=(2, 1), sill=False, pane="leaf")
win(m, "x", 1, D, 92, 102, ZF, 28, bars=(1, 1), sill=False, pane="leaf")
m.add("roof", bx(34, D - 1, 38, 108, D + 14, 40))
for x in (36, 71, 106):
    bar(m, "chimney", (x, D + 13, 39.5), (x, D - 0.5, 50), 0.9)
fire_escape(m, "x", 1, D, 44.0, 92.0, [Z3 + 2, FL[1] + 2, FL[2] + 2, ZT + 2], depth=9.0)
# on the roof: lift house, tank, stacks
m.add("upper", bx(96, 60, ZC, 128, 92, ZC + 26))
flat_roof(m, rect(96, 60, 128, 92), ZC + 26, ph=2.0, wall="upper", t=2.0)
grid(m, "x", -1, 60.0, (112.0,), 9.0, [(ZC + 10, ZC + 21)], mat="upper", bars=(2, 2))
grid(m, "y", -1, 96.0, (76.0,), 9.0, [(ZC + 10, ZC + 21)], mat="upper", bars=(2, 2))
roof_tank(m, 176.0, 80.0, ZC, r=13.0, h=25.0, leg=13.0)
stack(m, 108.0, D - 10, 14, 9, ZC, ZC + 24)
man(m, 2, -4, ZF, -40)
man(m, 104, -5, ZF, 0)
finish(m, sys.argv[2])
