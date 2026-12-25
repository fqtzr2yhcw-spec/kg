"""Massing 132: an electric company's Art Deco headquarters (after the Niagara Hudson Building,
Syracuse, 1932, by Melvin L. King with Bley and Lyman: seven storeys, 112 ft, stepped like a ziggurat).

New: the collection's first skyscraper-style building. Low wings, then three setbacks up to a lit
crown; upright piers run through every storey and stop as stepped fins, and a winged figure stands
over the door. The ground floor has shop windows and a round-cornered garage at the back.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
m.add("base", bx(-122, 4, 0, 122, 216, 2.0))
m.add("base", bx(-34, 10, 0, 34, 46, 6) + bx(-30, 6, 0, 30, 46, 4))
G = 54.0                                                                        # ground storey
FL = 36.0


def tier(cs, z0, z1, d=1.4):
    m.add("wall", slab(cs, z0, z1))


def face(axis, out, at, a, b, n, z0, z1, wf=0.62, spandrel=True, pier=2.6, top=9.0, first=None):
    """Upright bays: a recessed window ribbon in each, piers running up past the parapet as fins."""
    p = (b - a) / n
    for i in range(n):
        c = a + p * (i + 0.5)
        zs = np.arange(z0, z1 - 12, FL)
        ol = rect(c - p * wf / 2, z0 + 4, c + p * wf / 2, z1 - 5)
        m.cut("wall", face_panel(axis, out, at, ol, -2.0, 3.0))
        for z in zs:
            hi = min(z + FL - 9, z1 - 6)
            m.add("glass", face_panel(axis, out, at, rect(c - p * wf / 2, z + 5, c + p * wf / 2, hi), -2.8, -1.6))
            m.add("trim", face_panel(axis, out, at, rect(c - 0.4, z + 4, c + 0.4, hi) + rect(c - p * wf / 2, (z + 5 + hi) / 2 - 0.4, c + p * wf / 2, (z + 5 + hi) / 2 + 0.4), -1.8, -0.9))
            m.add("upper", face_panel(axis, out, at, rect(c - p * wf / 2, hi, c + p * wf / 2, min(z + FL + 5, z1 - 5)), -2.6, -0.9))
    for i in range(n + 1):
        u = a + p * i
        h = top * (1.0 if i in (0, n) else 0.62)
        m.add("wall", face_panel(axis, out, at, rect(u - pier / 2, z0 - 1, u + pier / 2, z1 + h), -3.2, 1.4))
        m.add("trim", face_panel(axis, out, at, rect(u - pier / 2 - 0.4, z1 + h - 0.2, u + pier / 2 + 0.4, z1 + h + 1.6), -3.6, 1.8))


Y0, Y1 = 44.0, 150.0
S1, S2, S3, S4 = 108.0, 78.0, 52.0, 32.0
Z1, Z2, Z3, Z4 = G + 36, G + 76, G + 132, G + 178
tier(rect(-S1, Y0, S1, Y1), 0, Z1)
tier(rect(-S2, Y0 - 6, S2, Y1 - 6), 0, Z2)
tier(rect(-S3, Y0 - 12, S3, Y1 - 18), 0, Z3)
tier(rect(-S4, Y0 - 8, S4, Y1 - 34), Z3 - 2, Z4)
m.add("base", slab(rect(-S1, Y0, S1, Y1).offset(1.4, JoinType.Miter) + rect(-S2, Y0 - 6, S2, Y0).offset(1.4, JoinType.Miter) + rect(-S3, Y0 - 12, S3, Y0).offset(1.4, JoinType.Miter), 0, 9))
# ground storey: wide shop windows between broad piers
for x0, x1, y, n in ((S2 + 2, S1 - 2, Y0, 1), (-S1 + 2, -S2 - 2, Y0, 1), (S3 + 2, S2 - 2, Y0 - 6, 1), (-S2 + 2, -S3 - 2, Y0 - 6, 1)):
    for c in even(x0, x1, n):
        w = (x1 - x0) / n - 6
        win(m, "x", -1, y, c - w / 2, c + w / 2, 10, 42, bars=(3, 1), d=2.4)
for c in (-36, 36):
    win(m, "x", -1, Y0 - 12, c - 10, c + 10, 10, 42, bars=(3, 1), d=2.4)
for s, x in ((-1, -S1), (1, S1)):
    grid(m, "y", s, x, even(Y0 + 4, Y1 - 4, 4), 18, [(10, 42)], bars=(3, 1), d=2.4)
for cs in (rect(-S1, Y0, S1, Y1), rect(-S2, Y0 - 6, S2, Y1 - 6), rect(-S3, Y0 - 12, S3, Y1 - 18)):
    band(m, cs, G - 5, G - 2, 1.6)
    band(m, cs, G - 2, G, 0.8, mat="upper")
# the bays, tier by tier
for x0, x1 in ((-S1 + 3, -S2 - 1), (S2 + 1, S1 - 3)):
    face("x", -1, Y0, x0, x1, 2, G, Z1)
for x0, x1 in ((-S2 + 3, -S3 - 1), (S3 + 1, S2 - 3)):
    face("x", -1, Y0 - 6, x0, x1, 2, G, Z2)
face("x", -1, Y0 - 12, -S3 + 3, -17, 2, G, Z3)
face("x", -1, Y0 - 12, 17, S3 - 3, 2, G, Z3)
face("x", -1, Y0 - 12, -13, 13, 2, G + 40, Z3, top=16, pier=3.4)
for s in (-1, 1):
    ax = "y"
    face(ax, s, s * S1, Y0 + 3, Y1 - 3, 6, G, Z1)
    face(ax, s, s * S2, Y0 - 3, Y1 - 9, 6, Z1 + 1, Z2)
    face(ax, s, s * S3, Y0 - 9, Y1 - 21, 5, Z2 + 1, Z3)
    face(ax, s, s * S4, Y0 - 5, Y1 - 37, 4, Z3 + 2, Z4, top=10)
face("x", -1, Y0 - 8, -S4 + 3, S4 - 3, 4, Z3 + 2, Z4, top=10)
face("x", 1, Y1, -S1 + 3, S1 - 3, 10, G, Z1)
face("x", 1, Y1 - 6, -S2 + 3, S2 - 3, 8, Z1 + 1, Z2)
face("x", 1, Y1 - 18, -S3 + 3, S3 - 3, 5, Z2 + 1, Z3)
face("x", 1, Y1 - 34, -S4 + 3, S4 - 3, 4, Z3 + 2, Z4, top=10)
for cs, z in ((rect(-S1, Y0, S1, Y1), Z1), (rect(-S2, Y0 - 6, S2, Y1 - 6), Z2), (rect(-S3, Y0 - 12, S3, Y1 - 18), Z3), (rect(-S4, Y0 - 8, S4, Y1 - 34), Z4)):
    flat_roof(m, cs, z, ph=4.0, t=2.6)
# the crown: a stepped lantern of glass between fins
yc = (Y0 - 8 + Y1 - 34) / 2
for h, a, b in ((22, Z4 - 1, Z4 + 16), (16, Z4 + 15, Z4 + 30), (10, Z4 + 29, Z4 + 42)):
    m.add("glass", bx(-h + 1.4, yc - h - 4.6, a, h - 1.4, yc + h + 4.6, b - 2))
    m.add("trim", bx(-h - 0.6, yc - h - 6.6, b - 2.4, h + 0.6, yc + h + 6.6, b))
    for u in np.linspace(-h + 1, h - 1, 5):
        for y in (yc - h - 5, yc + h + 5):
            m.add("wall", bx(u - 1.2, y - 1.2, a, u + 1.2, y + 1.2, b + 3))
    for v in np.linspace(yc - h - 4, yc + h + 4, 6):
        for x in (-h, h):
            m.add("wall", bx(x - 1.2, v - 1.2, a, x + 1.2, v + 1.2, b + 3))
m.add("trim", M.cylinder(26, 2.0, 0.8, 24).translate([0, yc, Z4 + 41]))
# the entrance and the winged figure over it
E0 = Y0 - 12
m.add("wall", bx(-20, E0 - 5, 0, 20, E0 + 1, G + 10))
m.add("trim", bx(-21.4, E0 - 6.2, G + 8, 21.4, E0 + 1, G + 11))
for w, h, d in ((28, 40, 1.6), (22, 37, 3.2)):
    m.cut("wall", face_panel("x", -1, E0 - 5, rect(-w / 2, 5, w / 2, h), -d, 2))
win(m, "x", -1, E0 - 3.4, -9.5, 9.5, 6.4, 34, pane="leaf", bars=(3, 2), sill=False, d=2.2)
m.add("trim", bx(-16, E0 - 13, 40, 16, E0 - 4, 43))                              # the canopy
for sx in (-1, 1):
    wing = [(sx * 1.5, G + 14), (sx * 4, G + 40), (sx * 15, G + 56), (sx * 22, G + 57), (sx * 17, G + 44), (sx * 12, G + 30), (sx * 6, G + 16)]
    P = CS([wing if sx > 0 else wing[::-1]], FillRule.NonZero)
    m.add("trim", face_panel("x", -1, E0, P, -0.5, 4.0))
m.add("trim", M.hull_points([(a * 4.4, E0 - 1 + b, G + 10) for a in (-1, 1) for b in (0, -5)] + [(a * 3.4, E0 - 1 + b, G + 40) for a in (-1, 1) for b in (0, -4.6)]) +
      M.sphere(3.4, 24).translate([0, E0 - 4, G + 44]) + bx(-4, E0 - 4.6, G + 10, 4, E0 + 1, G + 40))
# lamp pylons, and the garage behind with rounded corners
for x in (-29, 29):
    m.add("wall", bx(x - 3, 8, 0, x + 3, 14, 26))
    m.add("glass", bx(x - 2.2, 8.8, 25, x + 2.2, 13.2, 38))
    m.add("trim", bx(x - 3, 8, 37.5, x + 3, 14, 40) + bx(x - 0.5, 7.6, 25, x + 0.5, 14.4, 39))
g = rect(-70, Y1 - 1, 96, 192) + rect(-88, Y1 - 1, 96, 174) + circle((-70, 174), 18, 96)
m.add("wall", slab(g, 0, 44))
band(m, g, 0, 7, 1.2, mat="base")
band(m, g, 37, 39.4, 1.4)
band(m, g, 32, 33.4, 0.9)
flat_roof(m, g, 43, ph=5, t=2.6)
for c in (-44, -10, 24):
    win(m, "x", 1, 192, c - 13, c + 13, 0.5, 30, pane="leaf", bars=(4, 4), sill=False)
grid(m, "x", 1, 192, (58, 82), 16, [(14, 29)], bars=(4, 3))
grid(m, "y", 1, 96, (172,), 22, [(14, 29)], bars=(5, 3))
man(m, 48, 14, 2)
man(m, -60, 12, 2, 30)
finish(m, sys.argv[2])
