"""Massing 123: a terminal warehouse the railroad runs through (after the Central Stores of the
Terminal Warehouse Company, Eleventh Avenue, West 27th and 28th Streets, New York, 1890-91:
seven storeys, some twenty-five separate stores inside one outer wall, a railroad tunnel down
the middle of the block entered by a great arch).

New: a building with a track through it. The line enters by an arch two storeys high between
two towers, runs the whole length of the ground floor between inside platforms and leaves by a
matching arch at the back, so it can stand on the layout's own track. The stores inside show as
fire walls stepping over the roof and as tall blind bays down both sides, each with its own
dock door and hoist. The arch faces -y; the opening clears 64 mm wide and 90 mm high.
Compressed to five storeys and six stores a side.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, win, grid, even, band, cornice, flat_roof, bar, man, finish, face_panel, round_head, dock, track, boxcar,
                roof_tank, skin_roof, blind)
from manifold3d import Manifold as M, CrossSection as CS, JoinType
from hoarch.core import rect, slab
import numpy as np

m = Model()
X0, X1, Y0, Y1 = 18.0, 230.0, 12.0, 244.0
XC = (X0 + X1) / 2
HW, ZR = 32.0, 92.0                                  # the track bay: half width, height of its ceiling
Z1, Z2, Z3, Z4 = 50.0, ZR, 132.0, 172.0
ZT = 212.0
B = rect(X0, Y0, X1, Y1)
body = slab(B, 0.0, ZT) - bx(XC - HW - 9, Y0 + 5, -1, XC + HW + 9, Y1 - 5, ZR - 1.0)
arch = CS([round_head(XC - HW, XC + HW, -2.0, ZR - 2.0 - HW)])
body = body - face_panel("x", -1, Y0, arch, -(Y1 - Y0) - 5, 5)
m.add("wall", body)
band(m, B - rect(XC - HW - 9, Y0 - 5, XC + HW + 9, Y1 + 5), 0.0, 13.0, 1.0, mat="base")
for x in (XC - HW - 9.5, XC + HW - 0.0):                                       # inside platforms
    m.add("base", bx(x, Y0 + 4, 0, x + 9.5, Y1 - 4, 13.0) if x < XC else bx(x, Y0 + 4, 0, x + 9.5, Y1 - 4, 13.0))
outer = [s for s in (rect(X0 - 9, Y0 - 9, XC - HW, Y1 + 9), rect(XC + HW, Y0 - 9, X1 + 9, Y1 + 9))]
for z, d in ((Z1, 0.9), (Z2 + 6, 1.4)):
    m.add("trim", slab((B.offset(d, JoinType.Miter)) ^ ((outer[0] + outer[1]) if z < ZR else rect(0, 0, 300, 300)), z - 1.4, z + 1.0))
cornice(m, B, ZT + 1.0, ((1.4, 6.0), (2.8, 2.4), (4.4, 2.4)))
flat_roof(m, B, ZT, ph=6.0)

# the arch rings and the two towers beside each arch, corner turrets
ring = CS([round_head(XC - HW - 5, XC + HW + 5, 0.0, ZR - 2.0 - HW)]) - CS([round_head(XC - HW, XC + HW, -5.0, ZR - 2.0 - HW)])
for out, y in ((-1, Y0), (1, Y1)):
    m.add("trim", face_panel("x", out, y, ring - rect(XC - HW - 6, -1, XC + HW + 6, 13), -0.8, 1.8))
    ya, yb = sorted((y - out * 20, y + out * 5.0))
    for s in (-1, 1):
        a, b = sorted((XC + s * (HW + 6.0), XC + s * (HW + 28.0)))
        T = rect(a, ya, b, yb)
        m.add("wall", slab(T, 0.0, ZT + 26) - bx(XC - HW - 5, Y0 + 5, -1, XC + HW + 5, Y1 - 5, ZR - 1))
        band(m, T, 0.0, 13.0, 1.0, mat="base")
        for z in (Z1, Z2 + 6, ZT - 2):
            band(m, T, z - 1.4, z + 1.0, 0.9)
        cornice(m, T, ZT + 27, ((1.2, 5.0), (2.4, 2.0), (3.4, 2.0)))
        for u in np.linspace(a - 2.0, b - 2.0, 4):                             # battlements
            for v in (ya - 2.0, yb - 2.0):
                m.add("trim", bx(u, v, ZT + 26.6, u + 4.0, v + 4.0, ZT + 33))
        for v in np.linspace(ya - 2.0, yb - 2.0, 4)[1:-1]:
            for u in (a - 2.0, b - 2.0):
                m.add("trim", bx(u, v, ZT + 26.6, u + 4.0, v + 4.0, ZT + 33))
        m.add("roof", slab(T.offset(2.0, JoinType.Miter), ZT + 26.5, ZT + 27.6))
        c = (a + b) / 2
        win(m, "x", out, y + out * 5.0, c - 6, c + 6, 13.4, 42, head="seg", bars=(2, 1), sill=False, pane="leaf")
        for z in (Z1 + 9, Z2 + 13, Z3 + 8, Z4 + 7):
            grid(m, "x", out, y + out * 5.0, (c - 5.0, c + 5.0), 6.4, [(z, z + 23)], head="round", bars=(1, 2))
        win(m, "x", out, y + out * 5.0, c - 3.4, c + 3.4, ZT + 4, ZT + 18, head="round", bars=(1, 1))
        # the end bay outside each tower: a tall recess with windows
        e0, e1 = (X0 + 3, a - 3) if s < 0 else (b + 3, X1 - 3)
        grid(m, "x", out, y, even(e0, e1, 2), 10.0, [(Z1 + 9, Z1 + 32), (Z2 + 13, Z2 + 34), (Z3 + 8, Z3 + 30), (Z4 + 7, Z4 + 29)], head="seg", bars=(2, 2))
        win(m, "x", out, y, (e0 + e1) / 2 - 8, (e0 + e1) / 2 + 8, 13.4, 42, head="seg", bars=(2, 1), sill=False, pane="leaf")
    # over the arch: a row of round-headed windows on each floor
    for z in (Z2 + 13, Z3 + 8, Z4 + 7):
        grid(m, "x", out, y, even(XC - HW, XC + HW, 4), 9.4, [(z, z + 23)], head="round", bars=(2, 2))

# the stores: six a side, fire walls over the roof, blind bays with iron-shuttered windows, dock doors
ys = np.linspace(Y0 + 20, Y1 - 20, 7)
for y in ys[1:-1]:
    m.add("wall", bx(X0, y - 2, ZT - 1, X1, y + 2, ZT + 15))
    m.add("trim", bx(X0 - 0.8, y - 2.8, ZT + 14.4, X1 + 0.8, y + 2.8, ZT + 16))
    for x in (X0, X1):
        m.add("trim", bx(x - 2.6, y - 3.4, ZT + 5, x + 2.6, y + 3.4, ZT + 18.4))
for out, x in ((-1, X0), (1, X1)):
    for y in ys:
        a, b = sorted((x - out * 0.5, x + out * 2.2))
        m.add("wall", bx(a, y - 3, 0, b, y + 3, ZT - 5))
    for k in range(6):
        c = (ys[k] + ys[k + 1]) / 2
        win(m, "y", out, x, c - 8.5, c + 8.5, 13.4, 43, head="seg", bars=(2, 1), sill=False, pane="leaf", d=2.0)
        blind(m, "y", out, x, c - 11.5, c + 11.5, Z1 + 6, ZT - 10, head="round")
        for j, z in enumerate((Z1 + 10, Z2 + 11, Z3 + 8, Z4 + 5)):
            if j < 3 and k % 2 == 0:
                win(m, "y", out, x - out * 1.2, c - 6, c + 6, z - 2, z + 25, head="seg", bars=(2, 1), sill=False, pane="leaf", d=1.2)
            else:
                win(m, "y", out, x - out * 1.2, c - 4.6, c + 4.6, z, z + 22, head="seg", bars=(2, 2), d=1.2)
                for s in (-1, 1):
                    p, q = sorted((c + s * 5.0, c + s * 9.0))
                    m.add("leaf", face_panel("y", out, x - out * 1.2, rect(p, z, q, z + 21), -0.4, 0.9))
        if k % 2 == 0:                                                         # a hoist beam over the loading doors
            p, q = sorted((x - out * 2, x + out * 12))
            m.add("deck", bx(p, c - 1.4, ZT - 9.5, q, c + 1.4, ZT - 6.5))
    a, b = sorted((x - out * 0.5, x + out * 12.0))
    dock(m, a, Y0 + 14, b, Y1 - 14)
    lo = x + out * 13.5
    m.add("roof", skin_roof([(min(x - out, lo), Y0 + 18), (max(x - out, lo), Y0 + 18), (max(x - out, lo), Y1 - 18), (min(x - out, lo), Y1 - 18)],
                            [[((lo, 0.0), (-out, 0), 45.0, 0.22)]], th=1.6))
    for y in ys:
        bar(m, "chimney", (x + out * 12.4, y, 46), (x + out * 1.0, y, 58), 0.9)
# roof houses: a hoist house on every other store, skylights on the rest, a tank
for k in range(6):
    c = (ys[k] + ys[k + 1]) / 2
    if k % 2 == 0:
        m.add("upper", bx(XC - 60, c - 10, ZT, XC - 32, c + 10, ZT + 22))
        m.add("roof", bx(XC - 61.4, c - 11.4, ZT + 21.6, XC - 30.6, c + 11.4, ZT + 23.6))
        grid(m, "y", -1, XC - 60, (c,), 8.0, [(ZT + 7, ZT + 18)], mat="upper", bars=(2, 2))
    else:
        m.add("trim", bx(XC - 64, c - 9, ZT, XC - 28, c + 9, ZT + 5))
        m.add("glass", M.hull_points([(x, y, ZT + 4.8) for x in (XC - 63, XC - 29) for y in (c - 8, c + 8)] + [(x, c, ZT + 12) for x in (XC - 60, XC - 32)]))
    m.add("trim", bx(XC + 28, c - 8, ZT, XC + 62, c + 8, ZT + 5))
    m.add("glass", M.hull_points([(x, y, ZT + 4.8) for x in (XC + 29, XC + 61) for y in (c - 7, c + 7)] + [(x, c, ZT + 11.5) for x in (XC + 32, XC + 58)]))
roof_tank(m, XC, (ys[2] + ys[3]) / 2, ZT, r=12.0, h=24.0, leg=20.0)
track(m, "y", XC, -64.0, Y1 + 24)
boxcar(m, "y", XC, 14.0)
man(m, 52, -2, 0, 0)
man(m, X0 - 6, 90, 13.0, 90)
finish(m, sys.argv[2])
