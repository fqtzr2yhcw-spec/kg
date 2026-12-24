"""Massing 118: a sawtooth-roofed machine works (after the Kawneer Manufacturing Company's
factory, now the Sawtooth Building, Eighth Street, Berkeley, California, 1913: brick and steel
under twenty saw-tooth bays with clerestory glass).

New: the roof is the building. One great workroom, a whole bed wide, under six saw teeth, each a
steep wall of glass facing the same way and a long slope behind it; the zigzag shows on the
front and back walls. A two-storey office stands forward at one corner with its door on the cut
corner, a tank tower rises where office and shop meet, and the truck dock fills the angle
between them; a rail dock runs along the back. Front faces -y, the glass faces west.
Six teeth of the real building's twenty.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, win, grid, even, band, cornice, flat_roof, bar, man, finish, dock, track, boxcar, face_panel,
                roof_tank, skin_roof, fire_escape)
from manifold3d import Manifold as M, CrossSection as CS
from hoarch.core import rect, slab, poly
import numpy as np

m = Model()
X0, X1, Y0, Y1 = 6.0, 246.0, 92.0, 232.0
N, ZV, ZP, G = 6, 47.0, 80.0, 6.0                    # teeth, valley, peak, the glass's lean
P = (X1 - X0) / N
prof = [(X0, 0.0), (X1, 0.0), (X1, ZV)]
for k in range(N - 1, -1, -1):
    xk = X0 + k * P
    prof += [(xk + G, ZP)] + [(xk, ZV)]
shed = CS([prof])
m.add("wall", face_panel("x", -1, Y0, shed, -(Y1 - Y0), 0.0))
band(m, rect(X0, Y0, X1, Y1), 0.0, 9.0, 1.0, mat="base")
for k in range(N):
    xk = X0 + k * P
    # the slope behind the glass, a skin 2.4 thick running past the end walls; coping up the front
    s = [(xk + G - 1.6, ZP + 2.2), (xk + G - 1.6, ZP - 0.6), (xk + P, ZV - 0.6), (xk + P + 0.2, ZV + 1.8)]
    m.add("roof", face_panel("x", -1, Y0, poly(s), -(Y1 - Y0) - 2.4, 2.4))
    # the glass: a sunk pane between end walls, bars every 6 mm, two rails
    ln = ((G ** 2 + (ZP - ZV) ** 2) ** 0.5)
    n = np.array([-(ZP - ZV), G]) / ln                                         # outward
    a, b = np.array([xk, ZV]), np.array([xk + G, ZP])
    def quad(u0, u1, d0, d1):
        t = (b - a) / ln
        return poly([tuple(a + t * u0 + n * d0), tuple(a + t * u1 + n * d0), tuple(a + t * u1 + n * d1), tuple(a + t * u0 + n * d1)])
    def strip(q, y0, y1):
        return face_panel("x", -1, y0, q, -(y1 - y0), 0.0)
    m.add("glass", strip(quad(4.0, ln - 2.5, -1.0, 0.35), Y0 + 5, Y1 - 5))
    m.add("trim", strip(quad(2.6, 4.4, -1.0, 1.3), Y0 + 2, Y1 - 2) + strip(quad(ln - 3.4, ln - 1.6, -1.0, 1.0), Y0 + 2, Y1 - 2) +
          strip(quad(ln / 2 - 0.4, ln / 2 + 0.4, -1.0, 0.9), Y0 + 5, Y1 - 5))
    for y in np.linspace(Y0 + 5, Y1 - 5, 23):
        w = 1.8 if abs((y - Y0 - 5) / (Y1 - Y0 - 10) * 22 % 5.5) < 0.01 else 0.7
        m.add("trim", strip(quad(3.0, ln - 2.0, -1.0, 0.9), y - w / 2, y + w / 2))
# brick piers at every valley, big steel sash between them
for out, y in ((-1, Y0), (1, Y1)):
    for k in range(N + 1):
        x = min(max(X0 + k * P, X0 + 2.5), X1 - 2.5)
        m.add("wall", bx(x - 2.5, min(y, y + out * 1.4), 0, x + 2.5, max(y, y + out * 1.4), ZV - 1))
    for k in range(N):
        c = X0 + (k + 0.5) * P
        if out < 0 and c > 150:
            continue
        rail = out > 0 and k in (1, 4)
        if rail or (out < 0 and k in (0, 2)):
            win(m, "x", out, y, c - 11, c + 11, 13.4, 41, bars=(2, 1), sill=False, pane="leaf")
        else:
            win(m, "x", out, y, c - 13, c + 13, 17, 41, head="seg", rise=2.4, bars=(6, 4))
        ring = CS.circle(5.0, 40).translate((X0 + k * P + G + 5.5, 58))
        m.cut("wall", face_panel("x", out, y, ring, -1.6, 3))
        m.add("glass", face_panel("x", out, y, ring, -2.4, -1.4))
        m.add("trim", face_panel("x", out, y, ring - ring.offset(-0.8), -1.6, -0.6))
for s, x in ((-1, X0), (1, X1)):
    grid(m, "y", s, x, even(Y0 + 4, Y1 - 4, 5), 20.0, [(14, 38)], head="seg", rise=2.2, bars=(5, 4))

# the office: two storeys on the street, its door on the cut corner
OX0, OX1, OY0, OZ1, OZ = 160.0, 246.0, 14.0, 46.0, 86.0
CH = 17.0
O = poly([(OX0 + CH, OY0), (OX1, OY0), (OX1, Y0 + 2), (OX0, Y0 + 2), (OX0, OY0 + CH)])
m.add("wall", slab(O, 0.0, OZ))
band(m, O, 0.0, 9.0, 1.0, mat="base")
band(m, O, OZ1 - 2.0, OZ1 + 1.4, 1.2)
cornice(m, O, OZ + 1.0, ((1.0, 3.0), (2.4, 2.0), (3.4, 1.6)))
flat_roof(m, O, OZ, ph=6.0)
fr = even(OX0 + CH + 1, OX1 - 1, 3)
grid(m, "x", -1, OY0, fr, 17.0, [(14, 38), (OZ1 + 8, OZ1 + 30)], bars=(4, 3))
grid(m, "y", 1, OX1, even(OY0 + 2, Y0 - 2, 3), 17.0, [(14, 38), (OZ1 + 8, OZ1 + 30)], bars=(4, 3))
grid(m, "y", -1, OX0, (OY0 + CH + 12, OY0 + CH + 36), 17.0, [(14, 38), (OZ1 + 8, OZ1 + 30)], bars=(4, 3))
dc = M.cube([12, 4.0, 27]).translate([-6, -2.0, 1.0])
cx, cy = OX0 + CH / 2, OY0 + CH / 2
rot = lambda s: s.rotate([0, 0, -45]).translate([cx, cy, 0])
m.cut("wall", rot(M.cube([13, 4.0, 30]).translate([-6.5, -2.4, 0.5])))
m.add("leaf", rot(M.cube([13, 1.0, 30]).translate([-6.5, 1.3, 0.5])))
m.add("trim", rot(M.cube([18, 6.0, 2.4]).translate([-9, -4.6, 31.5]) + M.cube([0.8, 0.8, 30]).translate([-0.4, 0.9, 0.5]) +
                  M.cube([2.2, 2.2, 32]).translate([-9, -1.4, 0]) + M.cube([2.2, 2.2, 32]).translate([6.8, -1.4, 0])))
m.cut("wall", rot(M.cube([13, 4.0, 22]).translate([-6.5, -2.4, OZ1 + 8])))
m.add("glass", rot(M.cube([13, 1.0, 22]).translate([-6.5, 1.0, OZ1 + 8])))
m.add("trim", rot(M.cube([0.7, 0.8, 22]).translate([-0.35, 0.6, OZ1 + 8]) + M.cube([13, 0.8, 0.7]).translate([-6.5, 0.6, OZ1 + 19])))

# the tank tower in the angle
TX0, TX1, TY0, TY1, TZ = 132.0, 162.0, 70.0, 100.0, 112.0
T = rect(TX0, TY0, TX1, TY1)
m.add("wall", slab(T, 0.0, TZ))
band(m, T, 0.0, 9.0, 1.0, mat="base")
band(m, T, OZ1 - 2.0, OZ1 + 1.4, 1.2)
cornice(m, T, TZ + 1.0, ((1.0, 3.0), (2.4, 2.0)))
flat_roof(m, T, TZ, ph=5.0)
grid(m, "x", -1, TY0, ((TX0 + TX1) / 2,), 12.0, [(18, 40), (54, 76), (84, 104)], bars=(3, 4))
grid(m, "y", -1, TX0, ((TY0 + Y0) / 2,), 12.0, [(54, 76), (84, 104)], bars=(3, 4))
grid(m, "y", 1, TX1, ((TY0 + TY1) / 2,), 12.0, [(92, 106)], bars=(3, 2))
roof_tank(m, (TX0 + TX1) / 2, (TY0 + TY1) / 2, TZ, r=11.5, h=24.0, leg=15.0)

# docks: trucks in front, rail behind, each under a canopy
dock(m, X0, Y0 - 15, TX0 + 1, Y0 + 0.5)
dock(m, X0 + 10, Y1 - 0.5, X1 - 10, Y1 + 12)
for y, out, a, b in ((Y0, -1, X0 + 2, TX0 + 0.5), (Y1, 1, X0 + 14, X1 - 14)):
    ya, yb = sorted((y - out * 0.5, y + out * 15.0))
    m.add("roof", bx(a, ya, 43.5, b, yb, 45.6))
    for x in np.linspace(a + 6, b - 6, 6):
        bar(m, "chimney", (x, y + out * 14, 45), (x, y + out * 0.6, 56), 0.9)
for x in (X0 + 4,):
    for k in range(5):
        m.add("base", bx(X0 - 0.2, Y0 - 15 - 3 * (k + 1), 0, X0 + 12, Y0 - 14 - 3 * k, 13 - 2.4 * (k + 1)))
# powerhouse stack through the last tooth
m.add("chimney", M.cylinder(100.0, 5.0, 4.4, 32).translate([222, 196, 50]) + M.cylinder(3.0, 5.6, 5.6, 32).translate([222, 196, 147]))
track(m, "x", Y1 + 31.0, -6.0, 258.0)
boxcar(m, "x", Y1 + 31.0, 126.0)
man(m, 154, 8, 0, 0)
man(m, 60, Y0 - 8, 13.0, 30)
finish(m, sys.argv[2])
