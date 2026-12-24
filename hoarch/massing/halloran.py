"""Massing 125: a New England three-decker (after the three-deckers of Worcester, Massachusetts,
about 1885-1930: three flats of one plan stacked in a tall, narrow-fronted wooden house, a porch,
or "piazza", for each at the front and the back; National Register, Worcester Three-Deckers
thematic listing, 1990).

New: the stack. Three equal storeys, each a whole flat, with a three-tier round bow at one front
corner and three-tier piazzas that fill the rest of the front and turn the other corner; a square
bay three storeys high and a projecting stair hall on the side; at the back three more porches
with an open stair zigzagging between them and the washing lines. A low hipped roof on deep
brackets. Front faces -y.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, win, grid, even, band, cornice, bar, man, finish, face_panel, win_drum, posts, stack, steps_y,
                rail_x, rail_y, skin_roof, hip, hip_poly)
from manifold3d import Manifold as M, CrossSection as CS, JoinType
from hoarch.core import rect, slab, circle
import numpy as np

m = Model()
X0, X1, Y0, Y1 = 28.0, 146.0, 40.0, 206.0
ZF, H = 14.0, 40.0
Z = [ZF, ZF + H, ZF + 2 * H, ZF + 3 * H]
ZE = Z[3] + 3.0
C, R = (X0 + 24.0, Y0 + 4.0), 26.0                   # the bow
bow = circle(C, R, 96)
BAY = rect(X0 - 11, 92, X0 + 1, 138)                 # side bay
HALL = rect(X1 - 1, 104, X1 + 12, 146)               # stair hall
P = rect(X0, Y0, X1, Y1) + bow + BAY + HALL
m.add("wall", slab(P, ZF - 0.5, ZE))
m.add("base", slab(P.offset(0.8), 0.0, ZF))
for z in Z[1:3]:
    band(m, P, z - 3.0, z + 0.6, 0.9)
band(m, P, ZE - 6.0, ZE - 1.0, 1.0)

# the roof: one low hip over the block on deep eaves, the bow under its own low cone
OV = 9.0
main = [(X0 - OV, Y0 - OV), (X1 + OV, Y0 - OV), (X1 + OV, Y1 + OV), (X0 - OV, Y1 + OV)]
m.add("trim", slab(rect(X0 - OV, Y0 - OV, X1 + OV, Y1 + OV) + circle(C, R + OV, 96) + rect(X0 - 11 - 5, 87, X0, 143) + rect(X1, 99, X1 + 17, 151), ZE, ZE + 2.6))
s = 0.36
from mk import roof
m.add("roof", roof(main, ZE + 2.4, hip_poly(main, ZE + 2.6, s)))
m.add("roof", M.cylinder(11.0, R + OV - 0.6, 1.0, 96).translate([C[0], C[1], ZE + 2.4]))
for a, b, c, d in ((X0 - 16, 87, X0 + 30, 143), (X1 - 30, 99, X1 + 17, 151)):
    q = [(a, b), (c, b), (c, d), (a, d)]
    m.add("roof", roof(q, ZE + 2.4, hip_poly(q, ZE + 2.6, s)))
for x in np.arange(X0 + 56, X1 + 2, 12.0):                                      # brackets
    m.add("trim", bx(x - 0.9, Y0 - 6.5, ZE - 5.5, x + 0.9, Y0 + 0.5, ZE + 0.3))
for y in np.arange(Y0 + 6, Y1, 12.0):
    for sgn, x in ((-1, X0), (1, X1)):
        if (sgn < 0 and 84 < y < 146) or (sgn > 0 and 96 < y < 154) or (sgn < 0 and y < 74):
            continue
        a, b = sorted((x - sgn * 0.5, x + sgn * 6.5))
        m.add("trim", bx(a, y - 0.9, ZE - 5.5, b, y + 0.9, ZE + 0.3))
# a hipped dormer in the front slope
DX = 97.0
m.add("wall", bx(DX - 13, Y0 + 2, ZE + 2, DX + 13, Y0 + 48, ZE + 20.5))
q = [(DX - 16.5, Y0 - 2), (DX + 16.5, Y0 - 2), (DX + 16.5, Y0 + 60), (DX - 16.5, Y0 + 60)]
m.add("roof", roof(q, ZE + 19.6, hip_poly(q, ZE + 21.2, 0.3)))
grid(m, "x", -1, Y0 + 2, (DX - 6.2, DX + 6.2), 8.6, [(ZE + 9.0, ZE + 18.0)], bars=(2, 2))
stack(m, 66.0, 126.0, 9, 13, ZE + 8, ZE + 44)
stack(m, 108.0, 168.0, 9, 13, ZE + 4, ZE + 40)

# the piazzas: three floors from the bow round the front-east corner
PX1, PY0, PYB = X1 + 24.0, Y0 - 25.0, 96.0
deck = (rect(C[0] + 14, PY0, PX1, Y0 + 1) + rect(X1 - 1, PY0, PX1, PYB)) - bow
m.add("deck", slab(deck, ZF - 2.2, ZF))
m.add("base", slab(deck.offset(-1.6, JoinType.Miter) - deck.offset(-4.0, JoinType.Miter), 0.0, ZF - 2.0))
for z in Z[1:3]:
    m.add("trim", slab(deck, z - 5.0, z - 1.0))
    m.add("deck", slab(deck, z - 1.2, z + 0.2))
top = deck.offset(3.0, JoinType.Miter) - rect(X0, Y0 + 0.5, X1, Y1)
m.add("trim", slab(deck, ZE - 7.0, ZE + 0.2))
m.add("trim", slab(deck.offset(4.0, JoinType.Miter) - bow, ZE, ZE + 2.6))
q = [(C[0] + 14, PY0 - 4), (PX1 + 4, PY0 - 4), (PX1 + 4, PYB + 4), (C[0] + 14, PYB + 4)]
m.add("roof", roof(q, ZE + 2.4, hip_poly(q, ZE + 2.6, s)))
xs = [C[0] + 31, C[0] + 58, X1 - 4.0, PX1 - 2.4]
pts = [(x, PY0 + 2.4) for x in xs] + [(PX1 - 2.4, y) for y in (Y0 + 8, 66.0, PYB - 2.4)]
for i, z in enumerate(Z[:3]):
    posts(m, pts, z - 0.2, (Z[i + 1] - 4.8) if i < 2 else ZE - 6.8, r=1.7)
    for zz in (z + 10.4, z + 2.4):
        rail_x(m, C[0] + 20 if i else xs[1], PX1 - 2.0, PY0 + 2.4, zz, h=1.0, t=1.2)
        rail_y(m, PY0 + 2.4, PYB - 2.0, PX1 - 2.4, zz, h=1.0, t=1.2)
        rail_x(m, X1, PX1 - 2.0, PYB - 2.4, zz, h=1.0, t=1.2)
    for x in np.arange((C[0] + 22) if i else xs[1] + 3, PX1 - 4, 3.0):
        m.add("trim", bx(x - 0.4, PY0 + 2.0, z + 2.6, x + 0.4, PY0 + 2.8, z + 11))
    for y in np.arange(PY0 + 6, PYB - 4, 3.0):
        m.add("trim", bx(PX1 - 2.8, y - 0.4, z + 2.6, PX1 - 2.0, y + 0.4, z + 11))
    for x in np.arange(X1 + 3, PX1 - 4, 3.0):
        m.add("trim", bx(x - 0.4, PYB - 2.8, z + 2.6, x + 0.4, PYB - 2.0, z + 11))
steps_y(m, xs[0] - 1.0, xs[1] - 1.5, PY0, ZF, 6, run=3.0)

# windows
kw = dict(bars=(1, 2), lintel=True)
rows = [(z + 11, z + 33) for z in Z[:3]]
for z in Z[:3]:
    for az in (-172, -134, -96, -58):
        win_drum(m, C, R, az, 9.6, z + 10, z + 33, bars=(1, 2))
win(m, "x", -1, Y0, xs[0] + 5, xs[0] + 17, ZF, ZF + 30, bars=(2, 1), sill=False, pane="leaf", lintel=True)
grid(m, "x", -1, Y0, (X1 - 13,), 10.0, rows[:1], **kw)
for z in Z[1:3]:
    win(m, "x", -1, Y0, xs[0] + 6, xs[0] + 16, z, z + 29, bars=(1, 2), sill=False, pane="leaf", lintel=True)
    grid(m, "x", -1, Y0, (X1 - 13,), 10.0, [(z + 11, z + 33)], **kw)
grid(m, "y", -1, X0 - 11, (104.0, 126.0), 10.0, rows, **kw)
for sgn, y in ((-1, 92.0), (1, 138.0)):
    grid(m, "x", sgn, y, (X0 - 5.4,), 6.0, rows, **kw)
grid(m, "y", -1, X0, (160.0, 186.0), 10.0, rows, **kw)
grid(m, "y", -1, X0, (81.0,), 8.0, rows, **kw)
grid(m, "y", 1, X1, (58.0, 82.0), 10.0, rows, **kw)
grid(m, "y", 1, X1, (164.0, 188.0), 10.0, rows, **kw)
grid(m, "y", 1, X1 + 12, (125.0,), 10.0, [(ZF + 30, ZF + 52), (Z[1] + 30, Z[1] + 52), (Z[2] + 16, Z[2] + 34)], **kw)
win(m, "x", -1, 104.0, X1 + 2, X1 + 10.4, ZF, ZF + 28, bars=(1, 1), sill=False, pane="leaf", lintel=True)
m.add("deck", bx(X1 + 0.5, PYB - 1, ZF - 2.0, PX1, 105, ZF))
m.add("base", bx(X1 + 2, PYB - 1, 0, PX1 - 1.6, 104.5, ZF - 1.8))

# the back porches and their stair
BY1 = Y1 + 26.0
bd = rect(X0 + 12, Y1 - 1, X1 - 12, BY1)
for i, z in enumerate(Z[:3]):
    m.add("deck", slab(bd, z - 2.0, z) - (bx(X0 + 24, Y1 + 13, z - 6, X1 - 40, BY1 - 3, z + 1) if i else M()))
    m.add("trim", bx(X0 + 11.4, BY1 - 1.6, z - (4.4 if i else 3.0), X1 - 11.4, BY1 + 0.6, z - 0.8))
    zz = Z[i + 1] - 1.6 if i < 2 else ZE + 0.2
    posts(m, [(x, BY1 - 1.6) for x in np.linspace(X0 + 13.6, X1 - 13.6, 4)], z - 0.3, zz, r=1.5)
    for h in (10.6, 5.6):
        rail_x(m, X0 + 13, X1 - 13, BY1 - 1.6, z + h, h=1.0, t=1.0)
        for x in (X0 + 13.0, X1 - 13.0):
            rail_y(m, Y1, BY1 - 1, x, z + h, h=1.0, t=1.0)
    win(m, "x", 1, Y1, 66, 76, z, z + 28, bars=(1, 2), sill=False, pane="leaf", lintel=True)
    grid(m, "x", 1, Y1, (50.0, 96.0, 122.0), 9.6, [(z + 12, z + 32)], **kw)
posts(m, [(x, BY1 - 1.6) for x in np.linspace(X0 + 13.6, X1 - 13.6, 4)], 0.0, ZF, r=2.2, mat="base")
m.add("base", bx(X0 + 14, Y1, 0, X1 - 14, Y1 + 4, ZF - 1.0))
m.add("trim", slab(rect(X0 + 8, Y1, X1 - 8, BY1 + 4), ZE, ZE + 2.6))
q = [(X0 + 8, Y1 - 40), (X1 - 8, Y1 - 40), (X1 - 8, BY1 + 4), (X0 + 8, BY1 + 4)]
m.add("roof", roof(q, ZE + 2.4, hip_poly(q, ZE + 2.6, s)))
def flight(a, b, y0, y1, za, zb):
    for y in (y0, y1):
        bar(m, "deck", (a, y, za), (b, y, zb), 1.8)
    n = 14
    for k in range(1, n):
        x, z = a + (b - a) * k / n, za + (zb - za) * k / n
        m.add("deck", bx(x - 1.3, y0, z - 0.2, x + 1.3, y1, z + 0.7))
flight(X0 + 22.5, X1 - 38.5, Y1 + 14, Y1 + 21.5, Z[0] - 0.6, Z[1] - 1.0)
flight(X0 + 22.5, X1 - 38.5, Y1 + 14, Y1 + 21.5, Z[1] - 0.6, Z[2] - 1.0)
for k in range(5):                                                              # steps down at the side
    m.add("base", bx(X1 - 13 + 3 * k, Y1 + 6, 0, X1 - 10 + 3 * k, Y1 + 20, ZF - 2.6 * (k + 1)))
man(m, 88, 4, 0, 0)
man(m, X1 + 14, PY0 + 9, Z[1] + 0.2, 0)
finish(m, sys.argv[2])
