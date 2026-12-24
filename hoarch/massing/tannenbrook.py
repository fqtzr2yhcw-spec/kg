"""Massing 116: a tower brewery (after the American Brewery, J. F. Wiessner & Sons, Gay Street,
Baltimore, 1887: a five-storey brick brewhouse under three wooden towers, the middle one, which
held the grain elevator, a storey over the others: HAER MD-25).

New: an industry that climbs. The brewhouse is a tall block with three towers standing on its
roof, the malt tower in the middle breaking forward and rising highest (the malt went up and the
beer came down by gravity). Beside it stands a lower, nearly windowless stock house for the
lagering beer, with blind arches, a louvred cooling house on its roof and a dock along the
track; the boiler house and stack close the yard behind. Front faces -y, the track is east.
Two modules that glue on a flat face: the brewhouse with its boiler house, and the stock house.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, block, gable_y, gable_x, win, grid, even, band, cornice, flat_roof, bar, man, finish, frustum, blind,
                dock, track, boxcar, skin_roof, shed, face_panel, round_head, posts)
from manifold3d import Manifold as M, CrossSection as CS
from hoarch.core import rect, slab
import numpy as np

m = Model()
Z1, Z2, Z3, ZC = 50.0, 92.0, 132.0, 172.0            # floors and the main cornice
X0, X1, Y0, Y1 = 8.0, 158.0, 22.0, 116.0             # the brewhouse
T0, T1, TY = 59.0, 107.0, 13.0                       # the malt tower's bay
B = rect(X0, Y0, X1, Y1) + rect(T0, TY, T1, Y0 + 1)
m.add("wall", slab(B, 0.0, ZC))
band(m, B, 0.0, 9.0, 1.2, mat="base")
for z in (Z1, Z2, Z3):
    band(m, B, z - 1.5, z + 1.0, 1.0)
cornice(m, B, ZC + 1.0, ((1.2, 4.0), (2.6, 2.0), (4.0, 2.0)))
flat_roof(m, rect(X0, Y0, X1, Y1), ZC, ph=7.0)

# the three wooden towers on the roof: the malt tower two stages, the others one
def tower(x0, y0, x1, y1, z0, z1, zr, inset, rows, n):
    m.add("upper", bx(x0, y0, z0, x1, y1, z1))
    R = rect(x0, y0, x1, y1)
    for zz in [r[1] + 5.0 for r in rows]:
        cornice(m, R, min(zz + 3.0, z1), ((0.8, 2.0), (1.8, 1.4)))
    cornice(m, R, z1 + 0.6, ((1.0, 2.0), (2.4, 1.6), (3.6, 1.6)))
    m.add("roof", frustum((x0 - 2, y0 - 2, x1 + 2, y1 + 2), z1 + 0.5, (x0 + inset, y0 + inset, x1 - inset, y1 - inset), zr))
    top = (x0 + inset, y0 + inset, x1 - inset, y1 - inset)
    m.add("trim", bx(top[0] - 1.4, top[1] - 1.4, zr - 0.3, top[2] + 1.4, top[3] + 1.4, zr + 1.8))
    for ax, out, at, a, b in (("x", -1, y0, x0, x1), ("x", 1, y1, x0, x1), ("y", -1, x0, y0, y1), ("y", 1, x1, y0, y1)):
        grid(m, ax, out, at, even(a + 3, b - 3, n), 9.0, rows, head="round", bars=(2, 3), mat="upper")
    return top


for x0, x1 in ((X0 + 1, X0 + 43), (X1 - 43, X1 - 1)):
    t = tower(x0, Y0 + 1, x1, Y0 + 43, ZC - 1, ZC + 33, ZC + 62, 11.0, [(ZC + 10, ZC + 27)], 2)
    m.add("trim", M.cylinder(16.0, 0.9, 0.4, 12).translate([(t[0] + t[2]) / 2, (t[1] + t[3]) / 2, ZC + 63]))
t = tower(T0, TY, T1, TY + 50, ZC - 1, ZC + 70, ZC + 104, 11.0, [(ZC + 9, ZC + 29), (ZC + 42, ZC + 62)], 3)
xc, yc = (t[0] + t[2]) / 2, (t[1] + t[3]) / 2
m.add("trim", bx(t[0] + 4, t[1] + 4, ZC + 105, t[2] - 4, t[3] - 4, ZC + 107))
m.add("glass", bx(t[0] + 6, t[1] + 6, ZC + 106, t[2] - 6, t[3] - 6, ZC + 118))
for sx in (-1, 1):
    for sy in (-1, 1):
        m.add("trim", bx(xc + sx * 7 - 1, yc + sy * 8 - 1, ZC + 106, xc + sx * 7 + 1, yc + sy * 8 + 1, ZC + 118))
m.add("roof", frustum((t[0] + 3, t[1] + 3, t[2] - 3, t[3] - 3), ZC + 117.5, (xc - 1, yc - 1, xc + 1, yc + 1), ZC + 130))

# front: a wagon arch and a tall arched window in the tower bay, pairs of arched windows beside
kw = dict(head="round", bars=(2, 4))
win(m, "x", -1, TY, 83 - 10, 83 + 10, 0.5, 38, head="round", bars=(2, 1), sill=False, pane="leaf")
win(m, "x", -1, TY, 83 - 12, 83 + 12, Z1 + 8, Z3 - 8, head="round", bars=(3, 6))
grid(m, "x", -1, TY, (70.0, 83.0, 96.0), 8.6, [(Z3 + 9, Z3 + 31)], **kw)
for a, b in ((X0 + 3, T0 - 1), (T1 + 1, X1 - 3)):
    grid(m, "x", -1, Y0, even(a, b, 2), 13.0, [(16, 40)], head="round", bars=(2, 3))
    grid(m, "x", -1, Y0, even(a, b, 2), 11.0, [(Z1 + 9, Z1 + 34), (Z2 + 8, Z2 + 32), (Z3 + 8, Z3 + 30)], **kw)
for s, x in ((-1, X0), (1, X1)):
    grid(m, "y", s, x, even(Y0 + 3, Y1 - 3, 4), 11.0, ([(16, 40)] if s < 0 else []) + [(Z1 + 9, Z1 + 34)] * (s < 0) + [(Z2 + 8, Z2 + 32), (Z3 + 8, Z3 + 30)], **kw)
grid(m, "x", 1, Y1, even(X0 + 3, X1 - 3, 6), 11.0, [(Z2 + 8, Z2 + 32), (Z3 + 8, Z3 + 30)], **kw)
grid(m, "x", 1, Y1, (X1 - 14.0,), 11.0, [(Z1 + 9, Z1 + 34)], **kw)

# the stock house: three tall storeys behind blind arches
SX0, SX1, SY0, SY1, SZ = X1, 238.0, 30.0, 206.0, 124.0
S = rect(SX0 - 0.5, SY0, SX1, SY1)
m.add("wall", slab(S, 0.0, SZ))
band(m, rect(SX0 + 1.5, SY0, SX1, SY1), 0.0, 9.0, 1.2, mat="base")
cornice(m, rect(SX0 + 4, SY0, SX1, SY1), SZ + 1.0, ((1.2, 4.0), (2.4, 2.0), (3.4, 2.0)))
band(m, rect(SX0 + 1.5, SY0, SX1, SY1), 54.0, 56.4, 1.0)
flat_roof(m, S, SZ, ph=6.0)
par = CS([[(SX0 + 12, SZ - 3), (SX1 - 12, SZ - 3), (SX1 - 12, SZ + 14), (SX1 - 24, SZ + 14), (SX1 - 24, SZ + 22), (SX0 + 24, SZ + 22), (SX0 + 24, SZ + 14), (SX0 + 12, SZ + 14)]])
m.add("wall", face_panel("x", -1, SY0, par, -3.8, 0.4))                       # the stepped gable to the street
cp = par.offset(1.2) - par
m.add("trim", face_panel("x", -1, SY0, cp ^ rect(SX0, SZ + 8, SX1, SZ + 40), -4.0, 0.8))
m.add("trim", M.cylinder(1.4, 8.0, 8.0, 48).rotate([90, 0, 0]).translate([(SX0 + SX1) / 2, SY0 + 0.4, SZ + 6]))
for c in even(SX0 + 5, SX1 - 4, 3):
    blind(m, "x", -1, SY0, c - 9, c + 9, 62, 112)
    win(m, "x", -1, SY0 + 1.2, c - 4, c + 4, 88, 104, head="round", bars=(2, 2), d=1.2)
win(m, "x", -1, SY0, (SX0 + SX1) / 2 - 10, (SX0 + SX1) / 2 + 10, 0.5, 34, head="round", bars=(2, 1), sill=False, pane="leaf")
grid(m, "x", -1, SY0, (SX0 + 16, SX1 - 14), 9.0, [(18, 38)], head="round", bars=(2, 2))
for c in even(SY0 + 4, SY1 - 4, 7):
    blind(m, "y", 1, SX1, c - 9, c + 9, 62, 112)
    win(m, "y", 1, SX1 - 1.2, c - 4, c + 4, 88, 104, head="round", bars=(2, 2), d=1.2)
for i, c in enumerate(even(SY0 + 4, SY1 - 4, 7)):
    if i % 2:
        win(m, "y", 1, SX1, c - 8, c + 8, 13.5, 42, head="seg", bars=(2, 1), sill=False, pane="leaf")
    else:
        win(m, "y", 1, SX1, c - 4.5, c + 4.5, 24, 40, head="seg", bars=(2, 2))
for c in even(SX0 + 5, SX1 - 4, 3):
    blind(m, "x", 1, SY1, c - 9, c + 9, 62, 112)
for c in even(140.0, SY1 - 4, 3):
    blind(m, "y", -1, SX0 - 0.5, c - 8, c + 8, 62, 112)
win(m, "y", -1, SX0 - 0.5, 176, 192, 0.5, 30, head="seg", bars=(2, 1), sill=False, pane="leaf")
# the track dock and its canopy
dock(m, SX1 - 0.5, SY0 + 4, SX1 + 13.0, SY1 - 2)
m.add("roof", skin_roof([(SX1 - 1, SY0 + 10), (SX1 + 14, SY0 + 10), (SX1 + 14, SY1 - 8), (SX1 - 1, SY1 - 8)],
                        [[((SX1 + 14, 0.0), (-1, 0), 48.0, 0.3)]], th=1.8))
for c in np.linspace(SY0 + 14, SY1 - 12, 8):
    bar(m, "trim", (SX1 - 0.4, c, 40.0), (SX1 + 12, c, 47.0), 1.4)
# the louvred cooling house on its roof
m.add("deck", bx(SX0 + 16, SY0 + 52, SZ, SX1 - 16, SY1 - 22, SZ + 22))
for z in np.arange(SZ + 3.0, SZ + 20.0, 3.0):
    m.add("trim", bx(SX0 + 15, SY0 + 51, z, SX1 - 15, SY1 - 21, z + 1.2))
block(m, SX0 + 16, SY0 + 52, SX1 - 16, SY1 - 22, SZ + 20, gable_y(SX0 + 16, SX1 - 16, SZ + 24.0, 0.5), over=3.0, wall="deck")

# boiler house behind the brewhouse, the stack in the yard
block(m, X0, Y1 - 1, 100.0, 190.0, 0.0, gable_y(X0, 100.0, 46.0, 0.5), over=3.0, rake=2.0)
band(m, rect(X0, Y1 + 2, 100.0, 190.0), 0.0, 9.0, 1.0, mat="base")
grid(m, "y", -1, X0, even(Y1 + 3, 187, 4), 11.0, [(14, 38)], head="round", bars=(2, 3))
grid(m, "y", 1, 100.0, even(Y1 + 3, 187, 4), 11.0, [(14, 38)], head="round", bars=(2, 3))
win(m, "x", 1, 190.0, 45, 63, 0.5, 32, head="round", bars=(2, 1), sill=False, pane="leaf")
grid(m, "x", 1, 190.0, (26.0, 82.0), 11.0, [(14, 38)], head="round", bars=(2, 3))
m.add("upper", bx(47, Y1 + 14, 60.0, 61, 176, 76.0))                          # the ridge ventilator
block(m, 47, Y1 + 14, 61, 176, 70.0, gable_y(47, 61, 76.0, 0.6), over=2.0, wall="upper", th=1.6)
m.add("base", bx(114, 142, 0, 140, 168, 16))
m.add("chimney", M.cylinder(214.0, 10.0, 7.0, 48).translate([127, 155, 15]) + M.cylinder(4.0, 7.0, 10.0, 48).translate([127, 155, 226]) +
      M.cylinder(4.0, 10.0, 10.0, 48).translate([127, 155, 230]) + bx(99, 151, 18, 127, 159, 30))
track(m, "y", SX1 + 33.0, 4.0, 226.0)
boxcar(m, "y", SX1 + 33.0, 118.0)
man(m, 36, 6)
man(m, 200, 14, 0, 30)
finish(m, sys.argv[2])
