"""Massing 126: a Streamline Moderne house (after the Earl Butler House, Fleur Drive, Des Moines,
Iowa, 1935-37, by Kraetsch and Kraetsch: poured concrete walls with curved corners, flat roofs
and terraces, metal windows, a sun room on the third floor).

New: a house like a ship. No pitched roof at all: three flat decks, each set back from the one
below, with railings round them; the living room ends in a full half circle of glass; strip
windows bend round the corners; a round stair tower with a tall slit of glass block stands at the
hinge between house and garage wing, and the sun room sits on top like a wheelhouse. Terrace and
half-round pool in front. Front faces -y.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, win, grid, even, man, finish, face_panel, win_drum, ribbon, pipe_rail, stack)
from manifold3d import Manifold as M, CrossSection as CS, JoinType
from hoarch.core import rect, slab, circle, poly
import numpy as np

m = Model()
G, Z1, Z2, Z3 = 5.0, 47.0, 87.0, 121.0
R1 = 46.0
C1 = (58.0, 124.0)                                   # the living room's half circle
L1 = circle(C1, R1, 160) + rect(C1[0], C1[1] - R1, 176, C1[1] + R1)
GAR = rect(174, 96, 246, 166)
ST, RS, ZS = (174.0, 80.0), 21.0, 134.0              # the stair tower at the hinge
stair = circle(ST, RS, 96)
C2, R2 = (92.0, 128.0), 38.0
L2 = circle(C2, R2, 144) + rect(C2[0], C2[1] - R2, 186, C2[1] + R2)
C3, R3 = (122.0, 126.0), 25.0
L3 = circle(C3, R3, 128) + rect(C3[0], C3[1] - R3, 172, C3[1] + R3)
RND = JoinType.Round


def off(cs, d):
    return cs.offset(d, RND, 2.0, 128)


def corners(cs, r):
    """Round off a plan's convex corners."""
    return off(off(cs, -r), r)


L1, GAR = L1, corners(GAR, 9.0)
terr = circle(C1, R1 + 12, 160) + rect(C1[0], C1[1] - R1 - 12, 158, C1[1] + 10)
base = corners(rect(2, 26, 248, 182), 16.0) + circle((118, 40), 38.0, 128) + off(terr, 3.0)
m.add("base", slab(base, 0.0, 3.0))
m.add("deck", slab(terr, 2.5, G))
m.add("trim", slab(off(terr, 0.6) - off(terr, -1.4), 2.5, G + 0.8))
# pool with a rim, half round
pool = circle((118, 46), 26.0, 128) ^ rect(80, 0, 160, 46)
m.add("trim", slab(off(pool, 3.0), 2.5, G) - slab(pool, 3.4, G + 1))
m.add("water", slab(off(pool, 0.3), 2.8, 4.2))

for cs, z0, z1 in ((L1, G - 1, Z1), (L2, Z1 - 1, Z2), (L3, Z2 - 1, Z3), (GAR, 2.0, 40.0)):
    m.add("wall", slab(cs, z0, z1))
    m.add("trim", slab(off(cs, 1.6), z1 - 0.4, z1 + 2.6))                       # the thin roof slab
    m.add("roof", slab(off(cs, -1.2), z1 + 2.0, z1 + 3.0))
m.add("wall", slab(stair, 2.0, ZS))
for z in (ZS - 9.0, ZS - 5.6, ZS - 2.2):
    m.add("trim", slab(circle(ST, RS + 1.0, 96), z, z + 1.5))
m.add("roof", M.cylinder(0.8, RS - 2, RS - 2, 96).translate([ST[0], ST[1], ZS - 0.4]))
for cs, z in ((L1, Z1 - 9.5), (L1, Z1 - 6.0), (L2, Z2 - 8.5), (L2, Z2 - 5.0)):    # speed lines
    m.add("trim", slab(off(cs, 0.8) - off(cs, -0.6), z, z + 1.3))
# the sun room's roof reaches out like a cap
m.add("trim", slab(off(L3, 7.0), Z3 + 0.4, Z3 + 3.4))
m.add("roof", slab(off(L3, 5.4), Z3 + 3.0, Z3 + 4.0))

everywhere = rect(-50, -50, 300, 300)
def spokes(c, r, azs):
    return [(c[0] + r * np.cos(np.radians(a)), c[1] + r * np.sin(np.radians(a)), a) for a in azs]
# strip windows round the ends and on along the fronts
ribbon(m, L1, rect(-9, 0, 98, 300) - rect(60, 150, 300, 300), G + 11, G + 31,
       spokes(C1, R1, np.arange(-262, -89, 12.2)) + [(x, C1[1] - R1, 90) for x in (68, 78, 88, 97)], rails=(0.33, 0.67))
ribbon(m, L2, rect(-9, 0, 126, 300) - rect(94, 140, 300, 300), Z1 + 12, Z1 + 30,
       spokes(C2, R2, np.arange(-255, -89, 14.0)) + [(x, C2[1] - R2, 90) for x in (102, 112, 122)], rails=(0.5,))
ribbon(m, L3, rect(-9, 0, 146, 300) - rect(147, 0, 400, 400), Z2 + 8, Z2 + 27,
       spokes(C3, R3, np.arange(-262, -89, 17.0)) + [(x, y, 90) for x in (131, 140) for y in (C3[1] - R3, C3[1] + R3)], rails=(0.5,))
# the front door in a rounded recess between living room and stair, under a round canopy
win(m, "x", -1, C1[1] - R1, 136, 150, G, G + 29, bars=(2, 1), sill=False, pane="leaf", d=2.6)
for x in (128.5, 157.0):
    ring = CS.circle(4.6, 40).translate((x if x < 130 else 128.5, G + 21))
m.cut("wall", face_panel("x", -1, C1[1] - R1, ring, -1.6, 3))
m.add("glass", face_panel("x", -1, C1[1] - R1, ring, -2.4, -1.4))
m.add("trim", face_panel("x", -1, C1[1] - R1, off(ring, 1.0) - off(ring, -0.6), -1.6, 0.6))
can = (circle((143, C1[1] - R1 + 2), 19.0, 96) ^ rect(100, 0, 200, C1[1] - R1 + 1))
m.add("trim", slab(can, G + 33, G + 35.6))
m.add("trim", M.cylinder(34.5, 1.2, 1.2, 20).translate([130, 69, G - 0.5]))
# the stair tower: a tall slit of glass block, portholes behind
for az in (-104, -86):
    win_drum(m, ST, RS, az, 5.2, 16, ZS - 14, bars=(2, 26), d=1.2)
win_drum(m, ST, RS, -20, 6.0, 92, 98, d=1.2, bars=(1, 1))
# garage wing: a pair of roller doors, strip window at the side, roof deck above
for c in (204.0, 230.0):
    win(m, "x", -1, 96.0, c - 11, c + 11, 3.0, 29, bars=(1, 5), sill=False, pane="leaf")
grid(m, "y", 1, 246.0, (120.0, 142.0), 15.0, [(17, 29)], bars=(3, 1))
grid(m, "x", 1, 166.0, (196.0, 226.0), 15.0, [(17, 29)], bars=(3, 1))
# back: kitchen door, strip windows
grid(m, "x", 1, C1[1] + R1, (92.0, 122.0), 20.0, [(G + 15, G + 31)], bars=(4, 2))
win(m, "x", 1, C1[1] + R1, 146, 156, G, G + 28, bars=(1, 2), sill=False, pane="leaf")
m.add("trim", bx(141, C1[1] + R1 - 1, G + 31, 161, C1[1] + R1 + 10, G + 33))
m.add("deck", bx(141, C1[1] + R1 - 1, 2.5, 161, C1[1] + R1 + 10, G))
grid(m, "x", 1, C2[1] + R2, (112.0, 140.0, 168.0), 18.0, [(Z1 + 13, Z1 + 30)], bars=(4, 2))
grid(m, "y", 1, 186.0, (112.0, 146.0), 16.0, [(Z1 + 13, Z1 + 30)], bars=(3, 2))
grid(m, "x", -1, C2[1] - R2, (140.0,), 14.0, [(Z1 + 13, Z1 + 30)], bars=(3, 2))
win(m, "y", 1, 172.0, 118, 130, Z2 + 3.6, Z2 + 27, bars=(1, 2), sill=False, pane="leaf")
# decks and their ship's railings
clear = off(stair, 0.6)
pipe_rail(m, off(L1, 0.4), everywhere - off(L2, -1.0) - rect(150, 0, 300, 300), Z1 + 2.4)
pipe_rail(m, off(L2, 0.4), everywhere - off(L3, -1.0) - clear, Z2 + 2.4)
pipe_rail(m, off(GAR, 0.4), everywhere - off(L2, 0.0) - clear, 42.4)
m.add("deck", slab(off(L1, -3.0) - off(L2, -2.0), Z1 + 2.8, Z1 + 3.4) + slab(off(L2, -3.0) - off(L3, -2.0) - stair, Z2 + 2.8, Z2 + 3.4))
# a mast and a low chimney on the wheelhouse deck
m.add("chimney", bx(150, 150, Z2, 168, 162, Z3 + 14))
m.add("trim", bx(149, 149, Z3 + 10, 169, 163, Z3 + 12))
m.add("trim", M.cylinder(34.0, 1.0, 0.6, 12).translate([ST[0], ST[1], ZS]))
m.add("deck", bx(192, 28, 2.6, 242, 97, 3.6))                                    # the drive
man(m, 132, 72, G, 0)
man(m, 74, 92, Z1 + 3.4, -30)
finish(m, sys.argv[2])
