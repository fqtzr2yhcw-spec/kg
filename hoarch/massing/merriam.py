"""Massing 129: a streetcar company's powerhouse (after the brick traction power stations of about
1900: the Union Station powerhouse, St. Louis, 1903, HAER MO-23; West Allis, HAER WI-9).

New: two great halls side by side with their gables to the street, a cathedral window in the
taller one, two round brick stacks rising out of the valley between them, a coal tower with an
inclined hoist over the siding and a low bow-fronted switch house at the corner. Front faces -y.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
# engine hall: gable to the street, one giant arch in it, six tall arches down the side
EX0, EX1, EY0, EY1, EZ = 14.0, 104.0, 22.0, 204.0, 92.0
block(m, EX0, EY0, EX1, EY1, 0, gable_y(EX0, EX1, EZ, 0.62), over=2.0, rake=-1.2, th=2.4)
E = rect(EX0, EY0, EX1, EY1)
band(m, E, 0, 11, 1.4, mat="base")
band(m, E, 13, 15, 1.0)
for x in (EX0, EX1):                                                           # the gable's corner piers and coping
    m.add("wall", bx(x - 6, EY0 - 2.4, 0, x + 6, EY0 + 5, EZ + 14))
    m.add("trim", bx(x - 7.2, EY0 - 3.6, EZ + 14, x + 7.2, EY0 + 6.2, EZ + 17))
    m.add("roof", M.hull_points([(x + a * 5.5, EY0 + 1.3 + b * 4, EZ + 17) for a in (-1, 1) for b in (-1, 1)] + [(x, EY0 + 1.3, EZ + 25)]))
xm = (EX0 + EX1) / 2
cop = CS([[(EX0 + 4, EZ - 2), (EX1 - 4, EZ - 2), (EX1 - 4, EZ + 7), (xm + 11, EZ + 36), (xm - 11, EZ + 36), (EX0 + 4, EZ + 7)]])
m.add("wall", face_panel("x", -1, EY0, cop, -4.0, 0.0))
m.add("trim", face_panel("x", -1, EY0, (cop.offset(1.8, JoinType.Miter) - cop) ^ rect(EX0, EZ + 5, EX1, EZ + 60), -4.6, 0.9))
m.add("trim", bx(xm - 9, EY0 - 1.4, EZ + 36, xm + 9, EY0 + 5, EZ + 41))
win(m, "x", -1, EY0, xm - 25, xm + 25, 40, 105, head="round", bars=(7, 6), d=2.6, frame=1.4)
win(m, "x", -1, EY0, xm - 9, xm + 9, 0.5, 32, head="round", bars=(2, 1), sill=False, pane="leaf", d=2.4)
grid(m, "x", -1, EY0, (xm - 24, xm + 24), 10, [(16, 32)], head="round", bars=(2, 3))
for s, x in ((-1, EX0), (1, EX1)):
    cs = even(EY0 + 8, EY1 - 5, 6)
    grid(m, "y", s, x, cs, 17, [(20, 78)] if s < 0 else [(64, 84)], head="round", bars=(3, 7) if s < 0 else (3, 2), d=2.2)
    for c in [a - (cs[1] - cs[0]) / 2 for a in cs] + [cs[-1] + (cs[1] - cs[0]) / 2]:
        m.add("wall", bx(x - 1.8, c - 3.2, 0, x + 1.8, c + 3.2, EZ - 6))
    for z, d in ((EZ - 7, 1.4), (EZ - 4.6, 2.6), (EZ - 2.4, 3.6)):
        m.add("trim", bx(*sorted((x, x + s * d)), z, x, EY1, z + 2.4) if False else bx(min(x, x + s * d), EY0 + 4, z, max(x, x + s * d), EY1, z + 2.4))
win(m, "x", 1, EY1, xm - 22, xm + 22, 40, 100, head="round", bars=(6, 6), d=2.4)
win(m, "x", 1, EY1, xm - 14, xm + 14, 0.5, 34, head="seg", bars=(2, 1), sill=False, pane="leaf")
RZ = EZ + 0.62 * (EX1 - EX0) / 2
block(m, xm - 11, EY0 + 26, xm + 11, EY1 - 18, RZ - 9, gable_y(xm - 11, xm + 11, RZ + 9, 0.6), over=2.6, wall="upper", th=2.0)
for s, x in ((-1, xm - 11), (1, xm + 11)):
    grid(m, "y", s, x, even(EY0 + 29, EY1 - 21, 9), 11, [(RZ, RZ + 8)], bars=(3, 1), mat="upper", sill=False)
# boiler house: lower and longer in the yard, with a sawn-off gable and a monitor
BX0, BX1, BY0, BY1, BZ = EX1 - 1.0, 196.0, 60.0, 214.0, 74.0
block(m, BX0, BY0, BX1, BY1, 0, gable_y(BX0, BX1, BZ, 0.5), over=2.0, rake=1.4)
B = rect(BX0 + 2, BY0, BX1, BY1)
band(m, B, 0, 11, 1.4, mat="base")
cs = even(BY0 + 4, BY1 - 4, 6)
for c in cs:
    win(m, "y", 1, BX1, c - 7, c + 7, 18, 58, head="round", bars=(3, 5), d=2.0)
for c in [a - (cs[1] - cs[0]) / 2 for a in cs] + [cs[-1] + (cs[1] - cs[0]) / 2]:
    m.add("wall", bx(BX1 - 0.5, c - 2.6, 0, BX1 + 1.6, c + 2.6, BZ - 5))
for z, d in ((BZ - 6, 1.6), (BZ - 3.6, 3.0)):
    m.add("trim", bx(BX1 - 1, BY0, z, BX1 + d, BY1, z + 2.4))
bm = (BX0 + BX1) / 2
win(m, "x", -1, BY0, bm - 14, bm + 14, 56, 84, head="round", bars=(5, 3), d=2.0)
win(m, "x", 1, BY1, bm - 12, bm + 12, 0.5, 34, head="seg", bars=(2, 1), sill=False, pane="leaf")
grid(m, "x", 1, BY1, (bm - 30, bm + 30), 12, [(18, 44)], head="round", bars=(3, 3))
win(m, "x", 1, BY1, bm - 12, bm + 12, 52, 78, head="round", bars=(4, 3))
RB = BZ + 0.25 * (BX1 - BX0)
block(m, bm - 13, BY0 + 14, bm + 13, BY1 - 12, RB - 8, gable_y(bm - 13, bm + 13, RB + 9, 0.5), over=2.4, wall="upper", th=2.0)
for s, x in ((-1, bm - 13), (1, bm + 13)):
    grid(m, "y", s, x, even(BY0 + 17, BY1 - 15, 8), 10, [(RB, RB + 8)], bars=(3, 1), mat="upper", sill=False)
# the stacks, out of the valley
for y in (112.0, 172.0):
    m.add("base", bx(EX1 - 9, y - 11, 60, EX1 + 13, y + 11, 104))
    m.add("trim", bx(EX1 - 10.2, y - 12.2, 104, EX1 + 14.2, y + 12.2, 107))
    m.add("chimney", M.cylinder(150, 9.2, 6.4, 48).translate([EX1 + 2, y, 106]) + M.cylinder(5, 6.6, 9.0, 48).translate([EX1 + 2, y, 246]) +
          M.cylinder(5, 9.0, 8.2, 48).translate([EX1 + 2, y, 251]) + M.cylinder(3, 8.6, 8.6, 48).translate([EX1 + 2, y, 224]))
# switch house with a bowed front at the corner
S = (rect(118, 34, 196, BY0 + 1) + circle((157, 34), 26, 96)) ^ rect(100, 10, 200, 70)
m.add("wall", slab(S, 0, 46))
band(m, S, 0, 8, 1.2, mat="base")
cornice(m, S, 47, ((1.0, 2.4), (2.2, 1.6), (3.4, 1.6)))
flat_roof(m, S, 46, ph=6.0, t=2.6)
for az in (-126, -90, -54):
    win_drum(m, (157, 34), 26, az, 10 if az != -90 else 12, 0.8 if az == -90 else 14, 34, head="round", pane="leaf" if az == -90 else "glass", bars=(2, 1 if az == -90 else 3))
grid(m, "x", -1, 34, (124.5, 189.5), 9, [(14, 34)], head="round", bars=(2, 3))
grid(m, "y", 1, 196, (46,), 12, [(14, 34)], head="round", bars=(2, 3))
# coal tower on the siding: a steel-and-board house on legs, its hoist and the chute to the bunkers
CX0, CX1, CY0, CY1 = 202.0, 238.0, 130.0, 172.0
for x in (CX0 + 2, CX1 - 2):
    for y in (CY0 + 2, CY1 - 2):
        m.add("deck", bx(x - 2, y - 2, 0, x + 2, y + 2, 92))
for y in (CY0 + 2, CY1 - 2):
    bar(m, "deck", (CX0 + 2, y, 66), (CX1 - 2, y, 90), 1.8)
    bar(m, "deck", (CX1 - 2, y, 66), (CX0 + 2, y, 90), 1.8)
block(m, CX0, CY0, CX1, CY1, 90, gable_y(CX0, CX1, 134, 0.6), over=2.6, wall="upper")
grid(m, "x", -1, CY0, (212, 228), 9, [(112, 126)], bars=(2, 2), mat="upper", lintel=True)
grid(m, "x", 1, CY1, (212, 228), 9, [(112, 126)], bars=(2, 2), mat="upper", lintel=True)
grid(m, "y", 1, CX1, (142, 160), 9, [(112, 126)], bars=(2, 2), mat="upper", lintel=True)
gallery(m, "upper", (CX0 + 3, 151, 100), (bm + 8, 151, RB + 4), 14, 12)
m.add("base", bx(8, 14, 0, 246, 220, 1.6))
m.add("base", M.cylinder(1.6, 30, 30, 64).translate([157, 34, 0]) ^ bx(100, 6, 0, 250, 60, 3))
track(m, "y", 220.0, -4.0, 236.0, z=1.4)
man(m, 84, 8)
man(m, 136, 6, 0, 30)
finish(m, sys.argv[2])
