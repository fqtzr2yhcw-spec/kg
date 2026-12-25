"""Massing 134: a French Quarter corner house and shop (after the LaBranche buildings, Royal and
St. Peter streets, New Orleans, 1835-40, their cast-iron galleries added from 1850).

New: a building that lives outdoors. Two floors of iron galleries wrap the corner over the
pavement; behind the brick main house a narrow service wing runs back along the side street with
its own wooden gallery, and the L round the courtyard is closed by a wall with a carriage gate
and a one-storey Creole cottage. Fronts face -y and -x (the corner is front left).
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
m.add("base", bx(4, 4, 0, 248, 238, 2.4))
X0, X1, Y0, Y1 = 28.0, 142.0, 28.0, 118.0
Z1, Z2, Z3 = 54.0, 100.0, 142.0
B = rect(X0, Y0, X1, Y1)
m.add("wall", slab(B, 0, Z3))
band(m, B, 0, 6, 1.0, mat="base")
cornice(m, B, Z3 + 1, ((1.2, 4), (2.4, 2), (3.8, 2)))
m.add("roof", skin_roof(rect_fp(X0, Y0, X1, Y1, 3.4), hip(X0 - 3.4, Y0 - 3.4, X1 + 3.4, Y1 + 3.4, Z3 + 0.6, 0.72), th=2.6, zlo=Z3 - 4))
dx = even(X0 + 6, X1 - 4, 5)
dy = even(Y0 + 6, Y1 - 3, 4)
for i, x in enumerate(dx):                                                     # French doors on every floor
    win(m, "x", -1, Y0, x - 6, x + 6, 2.6, 42, pane="leaf" if i % 2 else "glass", bars=(2, 4), sill=False, d=2.0, lintel=True)
    for z in (Z1, Z2):
        win(m, "x", -1, Y0, x - 5, x + 5, z + 1.6, z + 32, bars=(2, 5), sill=False, lintel=True)
        for s in (-1, 1):
            m.add("leaf", bx(x + s * 7.6 - 2.4, Y0 - 1.2, z + 1.6, x + s * 7.6 + 2.4, Y0 + 0.2, z + 32))
for i, y in enumerate(dy):
    win(m, "y", -1, X0, y - 6, y + 6, 2.6, 42, pane="glass" if i % 2 else "leaf", bars=(2, 4), sill=False, d=2.0, lintel=True)
    for z in (Z1, Z2):
        win(m, "y", -1, X0, y - 5, y + 5, z + 1.6, z + 32, bars=(2, 5), sill=False, lintel=True)
        for s in (-1, 1):
            m.add("leaf", bx(X0 - 1.2, y + s * 7.6 - 2.4, z + 1.6, X0 + 0.2, y + s * 7.6 + 2.4, z + 32))
grid(m, "x", 1, Y1, dx[2:], 11, [(12, 40), (Z1 + 8, Z1 + 32), (Z2 + 8, Z2 + 32)], bars=(2, 4), lintel=True)
# the galleries: two decks, posts on the kerb, lace panels under each eave, a roof over the top one
GD = 17.0
R = 13.0
gal = (rect(X0 - GD, Y0 - GD, X1 + 2, Y1 + 2) - rect(X0 - GD, Y0 - GD, X0 - GD + R, Y0 - GD + R) + circle((X0 - GD + R, Y0 - GD + R), R, 96)) - rect(X0, Y0, X1 + 9, Y1 + 9)
edge = gal - gal.offset(-1.1, JoinType.Round, 2.0, 96) - rect(X0 - 1.2, Y0 - 1.2, X1 + 9, Y1 + 9)
for z in (Z1, Z2):
    m.add("deck", slab(gal, z - 1.6, z + 0.6))
    m.add("trim", slab(edge, z - 3.4, z + 0.8))
    for a in (3.4, 11.0):
        m.add("chimney", slab(edge, z + a, z + a + 1.0))
    for a, b in ((X0 - GD + R, X1 + 1),):
        for u in np.arange(a, b, 3.0):
            m.add("chimney", bx(u - 0.4, Y0 - GD, z, u + 0.4, Y0 - GD + 1.1, z + 11.6))
    for v in np.arange(Y0 - GD + R, Y1 + 1, 3.0):
        m.add("chimney", bx(X0 - GD, v - 0.4, z, X0 - GD + 1.1, v + 0.4, z + 11.6))
top = Z3 - 4.0
m.add("roof", slab(gal.offset(1.6, JoinType.Round, 2.0, 96) - rect(X0, Y0, X1 + 9, Y1 + 9), top, top + 2.0))
pts = [(x, Y0 - GD + 1.0) for x in np.linspace(X0 - GD + R + 4, X1 + 0.6, 6)] + [(X0 - GD + 1.0, y) for y in np.linspace(Y0 - GD + R + 4, Y1 + 0.6, 5)] + \
      [(X0 - GD + R - R * 0.707 + 0.7, Y0 - GD + R - R * 0.707 + 0.7)]
posts(m, pts, 2.0, top + 0.5, r=1.25, mat="chimney")
for z in (Z1 - 1.6, Z2 - 1.6, top):                                            # the lace: a frieze and brackets
    m.add("chimney", slab(edge, z - 6.5, z - 5.6))
    for x, y in pts[:-1]:
        front = y < Y0 - GD + 2
        for s in (-1, 1):
            q = (x + s * 6.5, y) if front else (x, y + s * 6.5)
            if (X0 - GD + R - 2 if front else Y0 - GD + R - 2) < (q[0] if front else q[1]) < (X1 + 2 if front else Y1 + 2):
                bar(m, "chimney", (x, y, z - 9), (*q, z - 1), 1.0)
# dormers and chimneys
for x in (59, 85, 111):
    zb = Z3 + 0.6 + 0.72 * 18
    m.add("wall", bx(x - 7, Y0 + 14, zb - 6, x + 7, Y0 + 40, zb + 15))
    m.add("roof", skin_roof([(x - 9, Y0 + 11.5), (x + 9, Y0 + 11.5), (x + 9, Y0 + 44), (x - 9, Y0 + 44)], gable_y(x - 9, x + 9, zb + 13.4, 0.7), th=1.8, zlo=zb))
    m.cut("roof", bx(x - 6, Y0 + 16, zb - 12, x + 6, Y0 + 30, zb + 12))
    win(m, "x", -1, Y0 + 14, x - 4.2, x + 4.2, zb + 1.5, zb + 14, bars=(2, 3), sill=False)
for x, y in ((X0 + 4, 60), (X0 + 4, 92), (X1 - 4, 60), (X1 - 4, 92)):
    stack(m, x, y, 8, 15, Z3 - 2, Z3 + 40)
    for s in (-1, 1):
        m.add("leaf", M.cylinder(5, 1.8, 1.5, 16).translate([x, y + s * 3.6, Z3 + 39.6]))
# the service wing: a one-way roof falling to the court, wooden galleries on that side
W0, W1, WY1 = X0, 74.0, 230.0
Wg = shed(((W1, 0), (-1, 0)), 96, 0.45)
block(m, W0, Y1 - 1, W1, WY1, 0, Wg, over=2.0, rake=1.4)
grid(m, "y", -1, W0, even(Y1 + 6, WY1 - 4, 5), 9, [(14, 38), (62, 86)], bars=(2, 3), lintel=True)
wy = even(Y1 + 4, WY1 - 4, 5)
for y in wy:
    for z in (2.6, 50):
        win(m, "y", 1, W1, y - 5, y + 5, z, z + 30, pane="leaf", bars=(2, 2), sill=False, lintel=True)
m.add("deck", bx(W1 - 0.5, Y1, 46, W1 + 13, WY1, 48.6))
m.add("roof", skin_roof([(W1 - 1, Y1 + 0.5), (W1 + 15, Y1 + 0.5), (W1 + 15, WY1 + 1), (W1 - 1, WY1 + 1)], shed(((W1 + 15, 0), (-1, 0)), 86, 0.42), th=1.8))
posts(m, [(W1 + 11.6, y) for y in np.linspace(Y1 + 3, WY1 - 1.4, 6)], 2, 87.4, r=1.3)
for z in (52, 58.5):
    m.add("trim", bx(W1 + 11, Y1, z, W1 + 12.2, WY1, z + 1.2))
for y in np.arange(Y1 + 2, WY1, 3.6):
    m.add("trim", bx(W1 + 11.2, y - 0.4, 48, W1 + 12, y + 0.4, 59))
for k in range(9):                                                              # the stair up to it
    m.add("deck", bx(W1 + 13 + 4.4 * (8 - k), Y1 + 2, 2, W1 + 13 + 4.4 * (9 - k) + 0.3, Y1 + 13, 2 + (k + 1) * 4.95))
stack(m, W0 + 6, 176, 8, 12, 96, 140)
# the garden wall with the carriage gate, and the cottage
wall = rect(X1 - 0.5, 0, 182, 38) - CS([round_head(151, 173, -1, 20)])
m.add("wall", face_panel("x", -1, Y0, wall, -5, 0))
m.add("trim", bx(X1, Y0 - 1.4, 38, 182, Y0 + 6.4, 40.4) + face_panel("x", -1, Y0, CS([round_head(149, 175, 2, 20)]) - CS([round_head(151, 173, -1, 20)]), -0.5, 1.2))
for s in (-1, 1):
    m.add("leaf", bx(162 + s * 11 - 0.8, Y0 + 4, 2, 162 + s * 11 + 0.8, Y0 + 15, 30))
CX0, CX1, CY0, CY1 = 181.0, 242.0, Y0, 118.0
block(m, CX0, CY0, CX1, CY1, 0, [[((0, CY0 - 0), (0, 1), 46, 0.95), ((0, CY1), (0, -1), 46, 0.95)]], over=9.0, rake=1.4)
band(m, rect(CX0 + 2, CY0, CX1, CY1), 0, 6, 1.0, mat="base")
for i, x in enumerate(even(CX0 + 2, CX1 - 2, 4)):
    win(m, "x", -1, CY0, x - 4.4, x + 4.4, 6.2 if i in (0, 3) else 8, 38, pane="leaf" if i in (1, 2) else "glass", bars=(2, 4), sill=False, lintel=True)
grid(m, "y", 1, CX1, even(CY0 + 6, CY1 - 6, 4), 9, [(14, 36)], bars=(2, 3), lintel=True)
grid(m, "y", 1, CX1, (62, 84), 8, [(54, 70)], bars=(2, 2), lintel=True)
grid(m, "x", 1, CY1, even(CX0 + 4, CX1 - 4, 3), 9, [(10, 36)], bars=(2, 3), lintel=True)
stack(m, (CX0 + CX1) / 2, 73, 13, 8, 80, 108)
# the court: flags, a fountain, palms; the back wall
m.add("deck", bx(W1, Y1, 2, CX1, WY1, 3.4))
m.add("base", M.cylinder(5, 15, 14, 8).translate([158, 172, 3]) + M.cylinder(16, 2.6, 2.0, 16).translate([158, 172, 3]) + M.cylinder(2.4, 7.5, 8.5, 24).translate([158, 172, 18]))
m.add("water", M.cylinder(0.8, 12.6, 12.6, 8).translate([158, 172, 7.6]))
bw = rect(W1 + 1, WY1 - 4, CX1, WY1) + rect(CX1 - 4, CY1, CX1, WY1)
m.add("wall", slab(bw, 0, 30))
m.add("trim", slab(bw.offset(1.0, JoinType.Miter), 29.5, 31.8))
for x, y, h in ((214, 206, 46), (222, 150, 40), (116, 214, 36)):
    m.add("upper", M.cylinder(h, 1.8, 1.3, 12).translate([x, y, 3]))
    for a in range(0, 360, 45):
        c, s_ = np.cos(np.radians(a)), np.sin(np.radians(a))
        m.add("upper", M.hull_points([(x, y, h + 4), (x, y, h + 1.6), (x + c * 9 - s_ * 2.4, y + s_ * 9 + c * 2.4, h + 5), (x + c * 9 + s_ * 2.4, y + s_ * 9 - c * 2.4, h + 5), (x + c * 17, y + s_ * 17, h - 2), (x + c * 9, y + s_ * 9, h + 2.6)]))
man(m, 168, 14, 2.4)
man(m, 14, 150, 2.4, 60)
finish(m, sys.argv[2])
