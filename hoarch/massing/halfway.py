"""Massing 121: a highway filling station and cafe (after the Tower Station and U-Drop Inn,
Route 66, Shamrock, Texas, 1936, by Joseph Champ Berry: a station on the west, a cafe on the
east and a shop between them, light brick and green glazed tile, a tall tulip-topped tower over
the station).

New: a roadside building with streets on two sides and cars driving under it. One long
low range of three parts, each with its own parapet; from the station two canopies reach out at
right angles, one to each road, to piers beyond the pumps; a tapering tower stands on the
corner where the canopies meet, and a smaller pylon marks the cafe. The apron with its pump
islands is part of the model. Fronts face -y and -x.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, win, grid, even, band, cornice, flat_roof, bar, man, finish, face_panel, frustum, win_drum, stack)
from manifold3d import Manifold as M, CrossSection as CS, JoinType
from hoarch.core import rect, slab, circle
import numpy as np

m = Model()
G = 2.0
m.add("base", bx(0, 0, 0, 250, 206, G))
S0, S1, SY0, SY1, SZ = 84.0, 146.0, 104.0, 190.0, 50.0      # the station
R1, RY0, RY1, RZ = 186.0, 114.0, 184.0, 44.0                # the shop between
K0, K1, KY0, KY1, KZ = 186.0, 244.0, 70.0, 184.0, 48.0      # the cafe, forward
st, sh = rect(S0, SY0, S1, SY1), rect(S1 - 0.5, RY0, R1 + 0.5, RY1)
cf = rect(K0, KY0 + 14, K1, KY1) + rect(K0 + 14, KY0, K1, KY0 + 20) + circle((K0 + 14, KY0 + 14), 14.0, 64)      # a rounded corner
for cs, z in ((st, SZ), (sh, RZ), (cf, KZ)):
    m.add("wall", slab(cs, G - 0.5, z))
    band(m, cs, G - 0.2, G + 9.0, 0.9, mat="base")
    flat_roof(m, cs, z, ph=5.0)
    band(m, cs, z - 5.0, z - 3.4, 0.9)
    band(m, cs, z - 1.6, z, 0.9)

# the two canopies, one to each road, on battered piers
A = rect(S0 + 2, 16, S0 + 48, SY0 + 1)
Bc = rect(8, SY0 + 22, S0 + 1, SY0 + 68)
for cs in (A, Bc):
    m.add("trim", slab(cs, 40.0, 41.6) + slab(cs.offset(-0.8, JoinType.Miter), 41.0, 48.0) + slab(cs, 47.2, 49.0))
    m.add("roof", slab(cs.offset(-3.0, JoinType.Miter), 48.6, 49.6))
    m.add("trim", slab(cs.offset(0.8, JoinType.Miter), 44.0, 45.0))
def pier(x, y, w, d):
    m.add("base", bx(x - w / 2 - 1.5, y - d / 2 - 1.5, G - 0.5, x + w / 2 + 1.5, y + d / 2 + 1.5, G + 5))
    m.add("wall", frustum((x - w / 2, y - d / 2, x + w / 2, y + d / 2), G + 4, (x - w / 2 + 1.6, y - d / 2 + 1.6, x + w / 2 - 1.6, y + d / 2 - 1.6), 40.5))
for x in (S0 + 8, S0 + 42):
    pier(x, 23, 9, 11)
for y in (SY0 + 28, SY0 + 62):
    pier(15, y, 11, 9)
for cs, z in ((rect(S0 + 14, 15, S0 + 36, 21), 57.0), (rect(7, SY0 + 34, 13, SY0 + 56), 57.0)):    # a stepped crest on each canopy's end
    m.add("trim", slab(cs, 48.0, z))
# pump islands under the canopies
def pumps(x, y, along):
    w, d = (22, 6) if along == "x" else (6, 22)
    m.add("base", bx(x - w / 2, y - d / 2, G - 0.5, x + w / 2, y + d / 2, G + 2.0))
    for s in (-1, 1):
        px, py = (x + 6 * s, y) if along == "x" else (x, y + 6 * s)
        m.add("trim", bx(px - 2.2, py - 2.2, G + 1.5, px + 2.2, py + 2.2, G + 15) + M.cylinder(4.4, 2.3, 2.3, 24).translate([px, py, G + 14.6]))
        m.add("shadow", bx(px - 1.6, py - 2.5, G + 9, px + 1.6, py + 2.5, G + 13.4))
pumps(S0 + 25, 54, "y")
pumps(47, SY0 + 45, "x")

# the tower on the corner of the station: square, tapering, ribbed, a tulip on top
TX, TY = S0 + 13.0, SY0 + 11.0
m.add("wall", bx(TX - 14, TY - 14, G - 0.5, TX + 14, TY + 14, 70.0))
band(m, rect(TX - 14, TY - 14, TX + 14, TY + 14), 66.0, 70.6, 1.0)
m.add("wall", frustum((TX - 12, TY - 12, TX + 12, TY + 12), 69.0, (TX - 6.5, TY - 6.5, TX + 6.5, TY + 6.5), 176.0))
for s in (-1, 1):
    for u in (-0.5, 0.5):
        def rib(ax):
            q = []
            for z, h in ((70.0, 12.0), (182.0, 6.2)):
                for a in (-1.0, 1.0):
                    for e in (-0.6, 1.4):
                        v = (h * u + a, s * (h + e))
                        q.append((TX + (v[0] if ax else v[1]), TY + (v[1] if ax else v[0]), z))
            return M.hull_points(q)
        m.add("trim", rib(True) + rib(False))
for z, h in ((96.0, 10.7), (122.0, 9.4), (148.0, 8.1), (174.0, 6.8)):
    m.add("trim", bx(TX - h - 0.9, TY - h - 0.9, z, TX + h + 0.9, TY + h + 0.9, z + 2.4))
m.add("trim", M.cylinder(6.0, 3.0, 2.2, 32).translate([TX, TY, 175]))
for a in range(0, 360, 60):                                                   # the tulip: six petals round a bulb
    ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
    m.add("trim", M.hull_points([(TX + r * ca - t * sa, TY + r * sa + t * ca, z) for r, t, z in
                                 ((1.0, 1.8, 180), (1.0, -1.8, 180), (6.4, 2.4, 189), (6.4, -2.4, 189), (4.2, 0.5, 199), (4.2, -0.5, 199), (3.0, 1.6, 189), (3.0, -1.6, 189))]))
m.add("trim", M.cylinder(14.0, 2.6, 1.0, 24).translate([TX, TY, 180]))
win(m, "x", -1, TY - 14, TX - 5, TX + 5, G, 30, bars=(1, 1), sill=False, pane="leaf")

# station: office windows and two service bays; shop; cafe with a rounded glass corner
win(m, "x", -1, SY0, S0 + 31, S1 - 4, 11, 32, bars=(4, 2))
win(m, "y", -1, S0, SY0 + 30, SY0 + 42, G, 31, bars=(2, 1), sill=False, pane="leaf")
win(m, "y", -1, S0, SY0 + 48, SY0 + 66, 11, 32, bars=(3, 2))
grid(m, "y", -1, S0, (SY0 + 77,), 9.0, [(16, 32)], bars=(2, 2))
for x in (S0 + 17, S0 + 45):
    win(m, "x", 1, SY1, x - 11, x + 11, G, 36, bars=(4, 4), sill=False, pane="leaf")
win(m, "x", -1, RY0, S1 + 4, S1 + 16, 9, 30, bars=(1, 1), sill=False)
win(m, "x", -1, RY0, S1 + 17.5, S1 + 25.5, G, 30, bars=(1, 1), sill=False, pane="leaf")
win(m, "x", -1, RY0, S1 + 27, R1 - 3, 9, 30, bars=(1, 1), sill=False)
m.add("trim", bx(S1 + 1, RY0 - 9, 33.5, R1 - 1, RY0 + 0.5, 35.6))
m.add("wall", bx(S1 + 9, RY0 - 0.6, RZ, S1 + 31, RY0 + 2.6, RZ + 11))
m.add("trim", bx(S1 + 8, RY0 - 1.2, RZ + 10.6, S1 + 32, RY0 + 3.2, RZ + 12.4))
grid(m, "x", 1, RY1, (S1 + 12, S1 + 28), 9.0, [(16, 32)], bars=(2, 2))
win(m, "x", -1, KY0, K0 + 17, K0 + 37, 13, 32, bars=(3, 1))
win(m, "x", -1, KY0, K0 + 42, K0 + 52, G, 31, bars=(1, 2), sill=False, pane="leaf")
for az in (-168, -146, -124, -102):
    win_drum(m, (K0 + 14, KY0 + 14), 14.0, az, 4.6, 13, 32, bars=(1, 1), d=1.0)
win(m, "y", -1, K0, KY0 + 16, KY0 + 38, 13, 32, bars=(3, 1))
grid(m, "y", 1, K1, even(KY0 + 6, KY1 - 6, 5), 14.0, [(13, 32)], bars=(2, 2))
grid(m, "x", 1, KY1, (K0 + 14,), 9.0, [(16, 32)], bars=(2, 2))
win(m, "x", 1, KY1, K0 + 34, K0 + 44, G, 30, bars=(1, 2), sill=False, pane="leaf")
m.add("trim", slab((cf.offset(8.0, JoinType.Round, 2.0, 64) - cf.offset(-1.0)) ^ rect(K0 - 20, KY0 - 20, K1 + 0.8, KY0 + 41), 35.0, 37.2))
# the cafe's own pylon
PX = K0 + 47.0
for w, z in ((9.0, 62.0), (6.6, 76.0), (4.2, 90.0)):
    m.add("wall", bx(PX - w, KY0 - 1.4, KZ - 6, PX + w, KY0 + 9, z))
    m.add("trim", bx(PX - w - 0.7, KY0 - 2.1, z - 0.5, PX + w + 0.7, KY0 + 9.7, z + 1.4))
for x in (-2.4, 0.0, 2.4):
    m.add("trim", bx(PX + x - 0.6, KY0 - 2.4, KZ - 5, PX + x + 0.6, KY0, 88))
stack(m, 222.0, 168.0, 8, 8, KZ, KZ + 18)
m.add("chimney", bx(200, 130, KZ, 216, 146, KZ + 9) + M.cylinder(10.0, 3.0, 3.0, 24).translate([230, 120, KZ]) + M.cylinder(3.0, 4.6, 1.6, 24).translate([230, 120, KZ + 9]))
man(m, 122, 62, G, 0)
man(m, 206, 56, G, 0)
man(m, 60, 118, G, -70)
finish(m, sys.argv[2])
