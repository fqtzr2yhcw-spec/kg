"""Massing 133: a Chinatown corner bazaar (after the Sing Fat and Sing Chong buildings, San
Francisco, 1907-08, Grant and California: brick stores with a pagoda tower on the corner, built
by Chinatown merchants after the 1906 earthquake).

New: a brick city block that turns into a pagoda at the corner. Shops below, balconied floors
above sunk into the front, a tiled eave along the top, three tiers of swept roofs on the corner
tower; beside it a lower association hall with open balconies and a moon gate to its courtyard.
Fronts face -y and +x (the corner is front right).
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
m.add("base", bx(4, 4, 0, 246, 236, 2.0))
X0, X1, Y0, Y1 = 96.0, 232.0, 18.0, 206.0
T0 = 178.0                                                                     # the corner tower: x T0.., y ..T1
T1 = Y0 + 54
F = (2.0, 52.0, 88.0, 124.0, 158.0)
B = rect(X0, Y0, X1, Y1)
m.add("wall", slab(B, 0, F[4]))
band(m, B, 0, 9, 1.2, mat="base")
for z in F[1:4]:
    band(m, B, z - 2, z + 0.8, 1.2)
flat_roof(m, B, F[4], ph=6)
# shop fronts under a tiled pent roof
for x in (107, 138, 163):
    win(m, "x", -1, Y0, x - 10, x + 10, 10, 36, bars=(3, 1), d=2.4)
win(m, "x", -1, Y0, 119, 127, 2.2, 36, pane="leaf", bars=(1, 2), sill=False, d=2.4)
for y in even(T1 + 6, Y1 - 6, 4):
    win(m, "y", 1, X1, y - 11, y + 11, 10, 36, bars=(3, 1), d=2.4)
win(m, "y", 1, X1, T1 - 1, T1 + 7, 2.2, 36, pane="leaf", bars=(1, 2), sill=False, d=2.4)


def pent(x0, y0, x1, y1, z, w=9.0):
    """A strip of tiled eave along a wall, its lip curled up."""
    ax = "x" if x1 - x0 > y1 - y0 else "y"
    prof = [(0, z + 9), (0, z + 6), (w * 0.5, z + 2.2), (w, z + 1.4), (w + 2, z + 3.4), (w + 1.6, z + 4.6), (w * 0.6, z + 4.6)]
    if ax == "x":
        m.add("roof", yz_panel([(y0 - u, v) for u, v in prof], x0, x1))
    else:
        m.add("roof", xz_panel([(x1 + u, v) for u, v in prof], y0, y1))


pent(X0 - 2, Y0, T0, Y0, 38)
pent(X1, T1, X1, Y1 + 2, 38)
# second floor: windows; third and fourth: deep balconies behind posts
for x in even(X0 + 4, T0 - 3, 4):
    win(m, "x", -1, Y0, x - 5, x + 5, F[1] + 8, F[1] + 29, bars=(2, 3), lintel=True)
for y in even(T1 + 4, Y1 - 4, 7):
    win(m, "y", 1, X1, y - 5, y + 5, F[1] + 8, F[1] + 29, bars=(2, 3), lintel=True)


def loggia(axis, out, at, a, b, n, z0, z1, d=9.0):
    ol = rect(a, z0 + 1.5, b, z1 - 5)
    m.cut("wall", face_panel(axis, out, at, ol, -d, 3.0))
    m.add("upper", face_panel(axis, out, at, ol, -d - 0.6, -d + 0.2))
    p = (b - a) / n
    for i in range(n):
        c = a + p * (i + 0.5)
        m.add("glass", face_panel(axis, out, at, rect(c - p * 0.33, z0 + 2, c + p * 0.33, z1 - 9), -d, -d + 0.6))
        m.add("trim", face_panel(axis, out, at, rect(c - 0.5, z0 + 2, c + 0.5, z1 - 9), -d, -d + 1.2))
    for i in range(n + 1):
        u = a + p * i
        m.add("leaf", face_panel(axis, out, at, rect(max(a - 0.5, u - 1.2), z0 + 1, min(b + 0.5, u + 1.2), z1 - 4.6), -2.6, 0.2))
        if 0 < i < n:
            m.add("leaf", face_panel(axis, out, at, rect(u - 5, z1 - 9, u + 5, z1 - 4.6), -2.0, -0.6))
    for z in (z0 + 3.5, z0 + 11):
        m.add("leaf", face_panel(axis, out, at, rect(a - 0.5, z, b + 0.5, z + 1.2), -2.0, -0.6))
    for u in np.arange(a + 3, b, 4.2):
        m.add("leaf", face_panel(axis, out, at, rect(u - 0.5, z0 + 3, u + 0.5, z0 + 12), -1.8, -0.8))


for z0, z1 in ((F[2], F[3]), (F[3], F[4])):
    loggia("x", -1, Y0, X0 + 6, T0 - 5, 4, z0, z1)
    loggia("y", 1, X1, T1 + 6, Y1 - 8, 6, z0, z1)
pent(X0 - 2, Y0, T0, Y0, F[4] - 1, 11)
pent(X1, T1, X1, Y1 + 2, F[4] - 1, 11)
grid(m, "x", 1, Y1, even(X0 + 6, X1 - 6, 5), 10, [(z + 9, z + 28) for z in F[1:4]], head="seg", bars=(2, 2))
grid(m, "y", -1, X0, even(170, Y1 - 4, 2), 10, [(z + 9, z + 28) for z in F[1:4]], head="seg", bars=(2, 2))
win(m, "x", 1, Y1, 160, 176, 2.2, 32, pane="leaf", bars=(2, 1), sill=False)
# the corner tower, standing a little proud, and its three tiers
TX0, TX1, TY0 = T0, X1 + 3, Y0 - 3
m.add("wall", bx(TX0, TY0, 0, TX1, T1, F[4] + 22))
tw = rect(TX0, TY0, TX1, T1)
band(m, tw, 0, 9, 1.2, mat="base")
for z in F[1:5]:
    band(m, tw, z - 2, z + 0.8, 1.2)
xc, yc = (TX0 + TX1) / 2, (TY0 + T1) / 2
win(m, "x", -1, TY0, xc - 14, xc + 14, 2.2, 40, head="round", bars=(4, 2), sill=False, d=3.0)
win(m, "y", 1, TX1, yc - 14, yc + 14, 2.2, 40, head="round", bars=(4, 2), sill=False, d=3.0)
for z in F[1:4]:
    for a in (-14, 0, 14):
        win(m, "x", -1, TY0, xc + a - 4.6, xc + a + 4.6, z + 7, z + 30, bars=(2, 3))
        win(m, "y", 1, TX1, yc + a - 4.6, yc + a + 4.6, z + 7, z + 30, bars=(2, 3))
curl_roof(m, TX0, TY0, TX1, T1, F[4] + 17, F[4] + 36, over=8, lift=7, flat=17)
z = F[4] + 30
for h, dz, over, last in ((20.0, 24.0, 8.0, False), (14.5, 22.0, 7.0, True)):
    m.add("upper", bx(xc - h, yc - h, z - 6, xc + h, yc + h, z + dz))
    for ax, out, at, c in (("x", -1, yc - h, xc), ("x", 1, yc + h, xc), ("y", -1, xc - h, yc), ("y", 1, xc + h, yc)):
        n = 3 if h > 16 else 2
        grid(m, ax, out, at, even(c - h + 2, c + h - 2, n), (2 * h - 4) / n - 3.4, [(z + 5, z + dz - 4)], bars=(2, 3), mat="upper")
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.add("leaf", bx(xc + sx * h - 1.3, yc + sy * h - 1.3, z - 6, xc + sx * h + 1.3, yc + sy * h + 1.3, z + dz + 1))
    m.add("leaf", bx(xc - h - 2, yc - h - 2, z + 1.6, xc + h + 2, yc + h + 2, z + 3))
    curl_roof(m, xc - h, yc - h, xc + h, yc + h, z + dz - 2, z + dz + (30 if last else 13), over=over, lift=6, flat=0.8 if last else h - 7, power=1.9 if last else 1.6)
    z += dz + 8
m.add("trim", M.sphere(3.4, 24).translate([xc, yc, z + 25]) + M.sphere(2.4, 24).translate([xc, yc, z + 30]) + M.cylinder(12, 1.0, 0.5, 16).translate([xc, yc, z + 30]))
# the association hall next door: three storeys, balconies the whole width, a big tiled roof
H0, H1, HY0, HY1 = 12.0, X0 + 0.5, 28.0, 130.0
m.add("wall", bx(H0, HY0, 0, H1, HY1, 122))
hall = rect(H0, HY0, H1 - 1, HY1)
band(m, hall, 0, 8, 1.2, mat="base")
grid(m, "x", -1, HY0, (30, 78), 20, [(10, 36)], bars=(4, 2), d=2.2)
win(m, "x", -1, HY0, 46, 62, 2.2, 38, pane="leaf", bars=(2, 2), sill=False, d=2.4)
for z0, z1 in ((44, 82), (82, 120)):
    band(m, hall, z0 - 2, z0 + 0.8, 1.2)
    loggia("x", -1, HY0, H0 + 5, H1 - 6, 5, z0, z1)
grid(m, "y", -1, H0, even(HY0 + 14, HY1 - 4, 5), 9, [(14, 34), (52, 74), (90, 110)], bars=(2, 2), lintel=True)
grid(m, "x", 1, HY1, even(H0 + 4, H1 - 6, 4), 9, [(14, 34), (52, 74), (90, 110)], bars=(2, 2), lintel=True)
curl_roof(m, H0, HY0, H1 - 1, HY1, 119, 146, over=7, lift=7, flat=2.0)
m.add("trim", bx(H0 + 38, HY0 + 38, 143, H1 - 39, HY1 - 38, 149))
# its courtyard behind a wall with a moon gate toward the side street
w = CS([[(136, 0), (212, 0), (212, 34), (136, 34)]]) - circle((174, 18), 13, 72) - rect(168, 0, 180, 8)
m.add("wall", face_panel("y", -1, H0 + 4, w, -4.0, 0.0))
m.add("roof", yz_panel([(134, 33), (214, 33), (214, 35), (134, 35)], H0 - 2.5, H0 + 10.5) + bx(H0 + 1, 134, 35, H0 + 7, 214, 38))
m.add("trim", face_panel("y", -1, H0 + 4, circle((174, 18), 14.4, 72) - circle((174, 18), 12.6, 72) - rect(160, 0, 190, 6), -4.6, 0.8))
m.add("wall", bx(H0, 208, 0, X0 + 1, 212, 30))
m.add("roof", bx(H0 - 2, 206, 29, X0 + 1, 214, 31.5))
m.add("deck", bx(H0 + 4, 131, 1, X0, 208, 3))
curl_roof(m, 58, 166, 82, 190, 24, 40, over=5, lift=5, flat=0.8, n=24)          # a little pavilion
posts(m, [(60, 168), (80, 168), (60, 188), (80, 188)], 2, 26, r=1.4, mat="leaf")
man(m, 150, 9, 2)
man(m, 30, 14, 2, 30)
finish(m, sys.argv[2])
