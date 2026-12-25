"""Massing 136: a lumber baron's mansion (after the William Carson house, Eureka, California,
1884-86, by Samuel and Joseph Newsom: three storeys and a tall tower, HABS CA-1911).

New: the big one. A house with no two sides alike round a square tower that stands well over the
roofs: a round-cornered bay and gable at the left, a deep porch of flat arches across the front
and round the corner, a carriage porch on the right the drive runs through, a glass conservatory
on the left, a kitchen wing and stable-yard porch behind. Front faces -y.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from mk import _outline
from hoarch.core import rect, slab, circle

m = Model()
G, Z1, Z2, ZA = 14.0, 62.0, 106.0, 110.0
m.add("base", bx(-122, 4, 0, 122, 236, 1.8))
CORE = (-62.0, 54.0, 66.0, 162.0)
C = rect(*[CORE[i] for i in (0, 1, 2, 3)])
m.add("base", slab(C.offset(1.4, JoinType.Miter), 0, G))
m.add("wall", slab(C, G - 1, ZA))
m.add("roof", skin_roof(rect_fp(*CORE, 4.0), hip(CORE[0] - 4, CORE[1] - 4, CORE[2] + 4, CORE[3] + 4, ZA - 2, 1.05), th=2.8, zlo=60))
for z in (G + 1, Z1, Z2 + 2):
    band(m, C, z - 1.2, z + 1.4, 1.1)
# cut the hip's top off flat with an iron-railed deck
m.cut("roof", bx(-60, 78, ZA + 44, 60, 150, 200))
m.add("roof", bx(-19, 96, ZA + 40, 23, 120, ZA + 44))
for a, b in (((-20, 95), (24, 95)), ((24, 95), (24, 121)), ((24, 121), (-20, 121)), ((-20, 121), (-20, 95))):
    for z in (3.5, 8.0):
        bar(m, "chimney", (*a, ZA + 43 + z), (*b, ZA + 43 + z), 1.0)
    for k in np.linspace(0, 1, 9):
        x, y = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
        m.add("chimney", bx(x - 0.5, y - 0.5, ZA + 42, x + 0.5, y + 0.5, ZA + 53))


def wing(axis, x0, y0, x1, y1, ze, s, ridge, rows, w=11.0, out=-1, attic=True):
    """A gabled wing breaking out of the block, with windows on its gable end."""
    grp = gable_y(x0, x1, ze, s) if ridge == "y" else gable_x(y0, y1, ze, s)
    m.add("base", bx(x0 - 1.4, y0 - 1.4, 0, x1 + 1.4, y1 + 1.4, G))
    block(m, x0, y0, x1, y1, G - 1, grp, over=4.6, rake=4.6)
    cs = rect(x0, y0, x1, y1)
    for z in (G + 1, Z1, Z2 + 2):
        band(m, cs, z - 1.2, z + 1.4, 1.1)


# left front: a gabled wing whose corner is a round bay
wing("x", -76, 34, -28, 80, ZA, 1.25, "y", None)
grid(m, "x", -1, 34, (-44, -36), 7.4, [(G + 12, Z1 - 7), (Z1 + 9, Z2 - 5)], bars=(1, 2), lintel=True)
bc = (-66.0, 44.0)
bay = circle(bc, 17, 96)
m.add("base", slab(circle(bc, 18.4, 96), 0, G))
m.add("wall", slab(bay, G - 1, Z2 + 4))
for z in (G + 1, Z1, Z2 + 2):
    m.add("trim", slab(circle(bc, 18.2, 96), z - 1.2, z + 1.4))
for az in (-180, -141, -102, -63):
    for z0, z1 in ((G + 11, Z1 - 7), (Z1 + 9, Z2 - 5)):
        win_drum(m, bc, 17, az, 8.4, z0, z1, bars=(1, 2))
m.add("trim", slab(circle(bc, 20.4, 96), Z2 + 2, Z2 + 5))
m.add("roof", bellcone(bc, 21, Z2 + 5.5, 40, 0.16, 96))
m.add("trim", M.cylinder(12, 1.2, 0.5, 16).translate([bc[0], bc[1], Z2 + 44]) + M.sphere(2.2, 20).translate([bc[0], bc[1], Z2 + 47]))
grid(m, "x", -1, 34, (-44, -36), 6.4, [(ZA + 7, ZA + 23)], head="round", bars=(1, 2))
# right front: a taller, narrower gable set back, with a square bay
wing("x", 28, 44, 74, 90, ZA, 1.35, "y", None)
m.add("base", bx(36, 36, 0, 66, 46, G))
m.add("wall", bx(37, 37, G - 1, 65, 46, Z2 - 4))
b2 = rect(37, 37, 65, 46)
for z in (G + 1, Z1):
    band(m, b2, z - 1.2, z + 1.4, 1.1)
cornice(m, b2, Z2 - 3, ((1.0, 2), (2.2, 1.6), (3.4, 1.6)))
grid(m, "x", -1, 37, (43, 51, 59), 6.6, [(Z1 + 9, Z2 - 11), (G + 11, Z1 - 7)], bars=(1, 2))
grid(m, "x", -1, 44, (46, 56), 7.0, [(ZA + 5, ZA + 21)], head="round", bars=(1, 2))
# the tower: square, three storeys over the porch, an open belvedere, a bell roof
TX0, TX1, TY0, TY1 = -21.0, 21.0, 26.0, 68.0
T = rect(TX0, TY0, TX1, TY1)
ZB, ZC = 158.0, 190.0
m.add("base", slab(T.offset(1.4, JoinType.Miter), 0, G))
m.add("wall", slab(T, G - 1, ZB))
for z in (G + 1, Z1, Z2 + 2, ZB - 1):
    band(m, T, z - 1.2, z + 1.4, 1.2)
for x in (TX0, TX1):
    for y in (TY0, TY1):
        m.add("trim", bx(x - 2.4, y - 2.4, Z1, x + 2.4, y + 2.4, ZB))
win(m, "x", -1, TY0, -9, 9, G + 0.6, G + 38, head="round", pane="leaf", bars=(2, 2), sill=False, d=2.4)
grid(m, "x", -1, TY0, (-9, 0, 9), 7.0, [(Z1 + 9, Z2 - 4)], head="round", bars=(1, 2))
for ax, out, at, c in (("x", -1, TY0, 0), ("y", -1, TX0, 47), ("y", 1, TX1, 47), ("x", 1, TY1, 0)):
    win(m, ax, out, at, c - 9, c + 9, Z2 + 12, ZB - 8, head="round", bars=(3, 3), d=2.0)
# belvedere: corner piers, three arches a side, a balcony rail
m.add("trim", slab(T.offset(4.0, JoinType.Miter), ZB, ZB + 2.6))
inner = T.offset(-4.4, JoinType.Miter)
m.add("wall", slab(T.offset(-0.6, JoinType.Miter), ZB + 2, ZC))
m.add("shadow", slab(inner, ZB + 3, ZC - 1))
for ax, out, at, c in (("x", -1, TY0 + 0.6, 0), ("y", -1, TX0 + 0.6, 47), ("y", 1, TX1 - 0.6, 47), ("x", 1, TY1 - 0.6, 0)):
    for a in (-11.6, 0, 11.6):
        m.cut("wall", face_panel(ax, out, at, CS([round_head(c + a - 4.4, c + a + 4.4, ZB + 9, ZC - 9)]), -4.6, 3))
    m.add("trim", face_panel(ax, out, at, rect(c - 22, ZB + 8.4, c + 22, ZB + 10), -0.2, 1.4))
cornice(m, T, ZC + 1, ((1.6, 2.6), (3.6, 2.0), (5.8, 2.0)))
prof = [(27.4, ZC + 0.6), (24.0, ZC + 3.0), (21.4, ZC + 8), (20.2, ZC + 15), (19.4, ZC + 23), (17.6, ZC + 31), (14.2, ZC + 39), (9.6, ZC + 46), (6.6, ZC + 51), (5.0, ZC + 57), (4.6, ZC + 63)]
for (r0, z0), (r1, z1) in zip(prof[:-1], prof[1:]):
    m.add("roof", M.hull_points([(a * r, 47 + b * r, z) for r, z in ((r0, z0), (r1, z1)) for a in (-1, 1) for b in (-1, 1)]))
for ax, out, at, c in (("x", -1, 47 - 20.4, 0), ("y", -1, -20.4, 47), ("y", 1, 20.4, 47), ("x", 1, 47 + 20.4, 0)):   # an oval light in each face of the bell
    m.add("trim", face_panel(ax, out, at, CS.circle(7.4, 48).scale((0.86, 1.15)).translate((c, ZC + 16)), -6, 1.6))
    m.add("glass", face_panel(ax, out, at, CS.circle(5.2, 48).scale((0.86, 1.15)).translate((c, ZC + 16)), 0.8, 2.1))
m.add("trim", bx(-4.6, 42.4, ZC + 62.4, 4.6, 51.6, ZC + 65) + M.cylinder(26, 1.7, 0.6, 16).translate([0, 47, ZC + 64]) + M.sphere(3.0, 24).translate([0, 47, ZC + 70]))
# the porch: across the front, round the right corner to the carriage porch
PZ = Z1 - 8.0
porch = rect(-34, 10, 84, 45) + rect(64, 10, 84, 88)
floor = porch - rect(-90, 60, 26, 200)
m.add("base", slab(floor, 0, G - 2))
m.add("deck", slab(floor.offset(0.8, JoinType.Miter), G - 2, G))
m.add("roof", slab(floor.offset(2.6, JoinType.Miter), PZ + 5, PZ + 8))
m.add("trim", slab(floor.offset(1.4, JoinType.Miter) - floor.offset(-2.4, JoinType.Miter), PZ, PZ + 5.2))
pts = [(x, 12.0) for x in (-32, -18.5, 18.5, 36, 52, 68, 82)] + [(82, y) for y in (30, 48, 66, 86)] + [(-32, 28)]
for x, y in pts:
    m.add("trim", bx(x - 2.2, y - 2.2, G, x + 2.2, y + 2.2, G + 11) + M.cylinder(PZ - G - 9, 1.9, 1.6, 20).translate([x, y, G + 10]) + bx(x - 2.4, y - 2.4, PZ - 3, x + 2.4, y + 2.4, PZ + 0.4))
fr = [(-32, -18.5), (-18.5, 18.5), (18.5, 36), (36, 52), (52, 68), (68, 82)]
for a, b in fr:                                                                # flat basket arches between the posts
    ol = rect(a, PZ - 11, b, PZ + 0.5) - CS([_outline(a + 1.6, b - 1.6, PZ - 20, PZ - 3, "seg", 6.0)])
    m.add("trim", face_panel("x", -1, 12.8, ol, -0.2, 1.6))
    if (a, b) != (-18.5, 18.5):
        for z in (G + 3, G + 10):
            m.add("trim", bx(a, 11.4, z, b, 12.6, z + 1.2))
        for u in np.arange(a + 3, b - 1, 3.4):
            m.add("trim", bx(u - 0.5, 11.5, G, u + 0.5, 12.5, G + 11))
for a, b in ((12, 30), (30, 48), (48, 66), (66, 86)):
    ol = rect(a, PZ - 11, b, PZ + 0.5) - CS([_outline(a + 1.6, b - 1.6, PZ - 20, PZ - 3, "seg", 6.0)])
    m.add("trim", face_panel("y", 1, 81.2, ol, -0.2, 1.6))
    if a < 40:
        for z in (G + 3, G + 10):
            m.add("trim", bx(81.4, a, z, 82.6, b, z + 1.2))
        for v in np.arange(a + 3, b - 1, 3.4):
            m.add("trim", bx(81.5, v - 0.5, G, 82.5, v + 0.5, G + 11))
m.add("wall", face_panel("x", -1, 10, CS([[(-19, PZ + 7), (19, PZ + 7), (0, PZ + 24)]]), -14, 0.4))   # the entrance gable on the porch roof
m.add("roof", skin_roof([(-22, 8), (22, 8), (22, 28), (-22, 28)], gable_y(-22, 22, PZ + 7.6, 0.86), th=2.0, zlo=PZ + 4))
steps_y(m, -16, 16, 10.5, G - 0.5, 6, run=0.9)
# the carriage porch on the right: four fat piers, arches, a balcony on top
KX0, KX1, KY0, KY1 = 84.0, 119.0, 88.0, 132.0
for x in (KX0 + 3, KX1 - 3):
    for y in (KY0 + 3, KY1 - 3):
        m.add("base", bx(x - 4, y - 4, 0, x + 4, y + 4, 24))
        m.add("trim", M.cylinder(PZ - 23, 2.6, 2.2, 24).translate([x, y, 23]) + bx(x - 3.4, y - 3.4, PZ - 4, x + 3.4, y + 3.4, PZ + 1))
K = rect(KX0, KY0, KX1, KY1)
m.add("trim", slab(K - K.offset(-3.0, JoinType.Miter), PZ, PZ + 5.2))
m.add("roof", slab(K.offset(2.4, JoinType.Miter), PZ + 5, PZ + 8))
for ax, out, at, a, b in (("x", -1, KY0 + 1, KX0 + 3, KX1 - 3), ("x", 1, KY1 - 1, KX0 + 3, KX1 - 3), ("y", 1, KX1 - 1, KY0 + 3, KY1 - 3), ("y", -1, KX0 + 1, KY0 + 3, KY1 - 3)):
    ol = rect(a, PZ - 15, b, PZ + 0.5) - CS([_outline(a + 2.4, b - 2.4, PZ - 30, PZ - 3, "seg", 9.0)])
    m.add("trim", face_panel(ax, out, at, ol, -2.0, 0.4))
kr = K.offset(-0.6, JoinType.Miter)
m.add("trim", slab(kr - kr.offset(-1.2, JoinType.Miter), PZ + 15.4, PZ + 17) + slab(kr - kr.offset(-1.2, JoinType.Miter), PZ + 7.8, PZ + 9))
for x in np.arange(KX0 + 2, KX1, 3.6):
    for y in (KY0 + 1.2, KY1 - 1.2):
        m.add("trim", bx(x - 0.5, y - 0.6, PZ + 7.6, x + 0.5, y + 0.6, PZ + 16))
for y in np.arange(KY0 + 2, KY1, 3.6):
    m.add("trim", bx(KX1 - 1.8, y - 0.5, PZ + 7.6, KX1 - 0.6, y + 0.5, PZ + 16))
m.add("roof", bx(64, 88, PZ + 5, KX0 + 2, KY1 + 2.4, PZ + 8))
m.add("base", bx(65, 96, 0, KX0 + 1, KY1 - 4, G))
m.add("deck", bx(65, 95, G - 2, KX0 + 1.6, KY1 - 3, G))
for k in range(3):
    m.add("base", bx(KX0 + 1, 98, 0, KX0 + 3.4 + 2.6 * k, KY1 - 6, G - 2 - 3.6 * k - 1))
m.add("deck", bx(KX0 + 1, 4, 1, KX1 + 1, 236, 2.8))                             # the drive
# side and back
grid(m, "y", 1, 66, (102, 119, 146), 9, [(Z1 + 9, Z2 - 5)], bars=(1, 2), lintel=True)
win(m, "y", 1, 66, 108, 122, G + 0.6, G + 34, pane="leaf", bars=(2, 2), sill=False, lintel=True)
grid(m, "y", 1, 66, (146,), 9, [(G + 11, Z1 - 7)], bars=(1, 2), lintel=True)
grid(m, "y", 1, 74, (56, 74), 8, [(Z1 + 9, Z2 - 5)], bars=(1, 2), lintel=True)
wing("y", -74, 102, -50, 144, ZA, 1.25, "x", None)                              # the library gable on the left
grid(m, "y", -1, -74, (113, 123, 133), 7.4, [(Z1 + 9, Z2 - 5)], bars=(1, 2), lintel=True)
grid(m, "y", -1, -74, (118, 128), 7.0, [(ZA + 5, ZA + 20)], head="round", bars=(1, 2))
grid(m, "y", -1, -76, (68,), 8, [(Z1 + 9, Z2 - 5), (G + 11, Z1 - 7)], bars=(1, 2), lintel=True)
# the conservatory: glass and thin ribs, an eight-sided end
cons = rect(-100, 104, -73, 142) + poly([(-100, 104), (-100, 142), (-112, 134), (-112, 112)])
m.add("base", slab(cons.offset(0.8, JoinType.Miter), 0, G + 4))
m.add("glass", slab(cons.offset(-0.6, JoinType.Miter), G + 3, G + 32))
cp = [(-73, 104), (-73, 142), (-100, 142), (-112, 134), (-112, 112), (-100, 104)]
for i in range(1, 6):
    a, b = np.array(cp[i], float), np.array(cp[(i + 1) % 6], float)
    n = max(2, int(round(np.linalg.norm(b - a) / 6.4)))
    for k in range(n):
        p = a + (b - a) * k / n
        m.add("trim", bx(p[0] - 0.7, p[1] - 0.7, G + 3, p[0] + 0.7, p[1] + 0.7, G + 32))
for z in (G + 4, G + 22, G + 31):
    m.add("trim", slab(cons - cons.offset(-1.0, JoinType.Miter), z, z + 1.4))
top = [(-73, 113), (-73, 133), (-97, 133), (-103, 127), (-103, 119), (-97, 113)]
m.add("glass", M.hull_points([(x, y, G + 32) for x, y in cp] + [(x, y, G + 44) for x, y in top]))
for (x0, y0), (x1, y1) in zip(cp[2:], top[2:]):
    bar(m, "trim", (x0, y0, G + 32), (x1, y1, G + 44.3), 1.2)
m.add("trim", M.hull_points([(x, y, G + 43.6) for x, y in top] + [(x, y, G + 46) for x, y in top]))
# the kitchen wing behind, lower, and its porch
KE = (-34.0, 160.0, 36.0, 214.0)
m.add("base", bx(KE[0] - 1.4, KE[1], 0, KE[2] + 1.4, KE[3] + 1.4, G))
block(m, *KE, G - 1, [[((KE[0], 0), (1, 0), 92, 0.9), ((KE[2], 0), (-1, 0), 92, 0.9), ((0, KE[3]), (0, -1), 92, 0.9)]], over=4.0, rake=4.0)
band(m, rect(*KE), Z1 - 6, Z1 - 3.4, 1.0)
for s, x in ((-1, KE[0]), (1, KE[2])):
    grid(m, "y", s, x, (176, 200), 8.4, [(G + 11, G + 32), (Z1 + 4, Z1 + 25)], bars=(2, 2), lintel=True)
grid(m, "x", 1, KE[3], (-18, 20), 8.4, [(Z1 + 4, Z1 + 25)], bars=(2, 2), lintel=True)
win(m, "x", 1, KE[3], -4, 8, G + 0.6, G + 32, pane="leaf", bars=(1, 2), sill=False, lintel=True)
grid(m, "x", 1, KE[3], (-20, 24), 8.4, [(G + 11, G + 32)], bars=(2, 2), lintel=True)
m.add("deck", bx(-30, KE[3], 0, 32, KE[3] + 16, G - 1))
m.add("roof", skin_roof([(-32, KE[3] - 1), (34, KE[3] - 1), (34, KE[3] + 18), (-32, KE[3] + 18)], shed(((0, KE[3] + 18), (0, -1)), G + 32, 0.35), th=2.0, zlo=G))
posts(m, [(x, KE[3] + 14) for x in (-28, -9, 11, 30)], G - 1.5, G + 34, r=1.5)
grid(m, "x", 1, 162, (-50, 52), 9, [(G + 11, Z1 - 7), (Z1 + 9, Z2 - 5)], bars=(1, 2), lintel=True)
for x, y, zt in ((-40, 104, 190), (44, 112, 190), (40, 150, 176), (0, 196, 146)):
    stack(m, x, y, 9, 14, ZA - 24, zt - 14)
man(m, 0, 2, 0) if False else None
man(m, -90, 24, 1.8)
man(m, 103, 60, 2.8, 30)
finish(m, sys.argv[2])
