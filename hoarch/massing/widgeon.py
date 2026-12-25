"""Massing 137: a screw-pile lighthouse (after Thomas Point Shoal Light, Chesapeake Bay, 1875: a
storey-and-a-half six-sided wooden cottage 35 ft across on iron piles screwed into the shoal, 48 ft
to the lantern's centre, six dormers; the last one still on its own foundation).

New: a house with water under it. Six walls, six dormers and a lantern stand on a spider of iron
legs over the sea, with a gallery all round, a boat hanging in its davits, a landing stage and
stair below and rocks against the ice.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
c60 = np.cos(np.radians(30))


def hexa(r, turn=0.0):
    return [(r * np.cos(np.radians(a + turn)), r * np.sin(np.radians(a + turn))) for a in range(0, 360, 60)]


SEA = [(118 * np.cos(np.radians(a)), 108 * np.sin(np.radians(a))) for a in range(0, 360, 5)]
m.add("water", slab(poly(SEA), 0, 3.0))
ZG = 58.0
# the piles: a ring of six leaning out, an inner six, one in the middle, tied by rings and rods
low, up = hexa(78), hexa(66)
lin, uin = hexa(40), hexa(36)
for (a, b, r) in [(p, q, 2.3) for p, q in zip(low, up)] + [(p, q, 2.0) for p, q in zip(lin, uin)] + [((0, 0), (0, 0), 2.6)]:
    tube(m, "chimney", (*a, 2.0), (*b, ZG - 2), r)
    m.add("chimney", M.cylinder(4, 5.4, 3.6, 24).translate([a[0], a[1], 2.4]))


def at(k, z, inner=False):
    p, q = (lin, uin) if inner else (low, up)
    t = (z - 2.0) / (ZG - 4.0)
    return (p[k % 6][0] + (q[k % 6][0] - p[k % 6][0]) * t, p[k % 6][1] + (q[k % 6][1] - p[k % 6][1]) * t, z)


for z in (15.0, 36.0):
    for k in range(6):
        tube(m, "chimney", at(k, z), at(k + 1, z), 1.3)
        tube(m, "chimney", at(k, z), at(k, z, True), 1.3)
        tube(m, "chimney", at(k, z, True), at(k + 1, z, True), 1.1)
        tube(m, "chimney", at(k, z, True), (0, 0, z), 1.1)
for k in range(6):
    for z0, z1 in ((15.0, 36.0), (36.0, 54.0)):
        tube(m, "chimney", at(k, z0), at(k + 1, z1), 0.8)
        tube(m, "chimney", at(k + 1, z0), at(k, z1), 0.8)
# the gallery and the cottage
m.add("deck", slab(poly(hexa(82)), ZG - 1, ZG + 2) + slab(poly(hexa(80)) - poly(hexa(74)), ZG - 4, ZG) + slab(poly(hexa(68)) - poly(hexa(62)), ZG - 4, ZG))
for k in range(6):
    tube(m, "deck", (0, 0, ZG - 2.4), (*hexa(76)[k], ZG - 2.4), 1.6)
R = 61.0
ap = R * c60
ZE = ZG + 40
H6 = hexa(R)
m.add("wall", slab(poly(H6), ZG, ZE + 4))
m.add("trim", slab(poly(hexa(R + 1.4)), ZG + 1, ZG + 5) + slab(poly(hexa(R + 1.2)), ZE - 1.0, ZE + 1.6))
for x, y in H6:
    m.add("trim", M.cylinder(40, 2.2, 2.2, 6).translate([x, y, ZG + 1]))
over = hexa(R + 9)
m.add("roof", skin_roof(over, hip_poly(over, ZE - 1.0, 0.72), th=2.6, zlo=ZG))
m.cut("roof", M.cylinder(80, 19.5, 19.5, 6).translate([0, 0, ZG]))
for k in range(6):
    az = 30 + 60 * k
    door = az in (270,)
    for u in (-15, 15):
        t = Model()
        win(t, "x", -1, 0, u - 5, u + 5, ZG + 13, ZG + 33, bars=(2, 2), lintel=True, sill=True)
        if door and u > 0:
            t = Model()
            win(t, "x", -1, 0, u - 6, u + 6, ZG + 2.4, ZG + 33, pane="leaf", bars=(1, 2), sill=False, lintel=True)
        for c in t.cuts["wall"]:
            m.cut("wall", c.translate([0, -ap, 0]).rotate([0, 0, az + 90]))
        for mat in t.parts:
            m.add(mat, t.solid(mat).translate([0, -ap, 0]).rotate([0, 0, az + 90]))
    # a gabled dormer in the middle of every slope
    d = Model()
    zb = ZE - 1 + 0.72 * 13
    d.add("wall", roof(rect_fp(-9, -ap + 6, 9, -ap + 34), zb - 3, sunk(gable_y(-9, 9, zb + 13, 0.85), 0.9)))
    d.add("roof", skin_roof([(-11.6, -ap + 3), (11.6, -ap + 3), (11.6, -ap + 36), (-11.6, -ap + 36)], gable_y(-9, 9, zb + 13, 0.85), th=1.8, zlo=zb))
    win(d, "x", -1, -ap + 6, -4.6, 4.6, zb + 2, zb + 16, bars=(2, 2))
    merge(m, d, az + 90)
for k in range(6):                                                             # gallery posts and rail
    a, b = np.array(hexa(80)[k]), np.array(hexa(80)[(k + 1) % 6])
    for t in np.linspace(0, 1, 7)[:-1]:
        p = a + (b - a) * t
        m.add("trim", bx(p[0] - 0.9, p[1] - 0.9, ZG + 1.6, p[0] + 0.9, p[1] + 0.9, ZG + 14))
    for z in (6.0, 13.0):
        bar(m, "trim", (*a, ZG + z), (*b, ZG + z), 1.2)
# the lantern: a six-sided watch room, a gallery, the light and its iron cap
ZL = ZE + 37
m.add("wall", M.cylinder(ZL - ZE - 14, 20, 20, 6).translate([0, 0, ZE + 14]))
m.add("trim", M.cylinder(2.4, 26, 26, 6).translate([0, 0, ZL]) + M.cylinder(3, 21, 25, 6).translate([0, 0, ZL - 3]))
for k in range(6):
    a, b = np.array(hexa(25)[k]), np.array(hexa(25)[(k + 1) % 6])
    for t in (0, 0.5):
        p = a + (b - a) * t
        m.add("chimney", M.cylinder(11, 0.8, 0.8, 10).translate([p[0], p[1], ZL + 2]))
    for z in (7.0, 12.0):
        bar(m, "chimney", (*a, ZL + z), (*b, ZL + z), 1.0)
m.add("chimney", M.cylinder(5, 15.4, 15.4, 12).translate([0, 0, ZL + 2]))
m.add("glass", M.cylinder(20, 13.6, 13.6, 12).translate([0, 0, ZL + 6]))
for k in range(12):
    x, y = 14.0 * np.cos(np.radians(30 * k)), 14.0 * np.sin(np.radians(30 * k))
    m.add("chimney", M.cylinder(21, 0.9, 0.9, 8).translate([x, y, ZL + 6]))
m.add("roof", M.cylinder(2.4, 17.6, 17.6, 12).translate([0, 0, ZL + 26]) + M.cylinder(13, 16.4, 3.4, 12).translate([0, 0, ZL + 28]) + M.sphere(4.4, 24).translate([0, 0, ZL + 43]) + M.cylinder(12, 0.9, 0.5, 12).translate([0, 0, ZL + 45]))
# the boat in its davits on the left, the privy on the right, the bell in front
bh = M.hull_points([(-94 + dx, dy, z) for dx, dy, z in ((0, -24, 47), (0, 24, 47), (6, -14, 48), (-6, -14, 48), (6, 14, 48), (-6, 14, 48), (3, -14, 39), (-3, -14, 39), (3, 14, 39), (-3, 14, 39), (0, 19, 40), (0, -19, 40))])
m.add("upper", bh.translate([0, 0, 15]))
for y in (-15, 15):
    bar(m, "chimney", (-72, y, ZG + 1), (-74, y, ZG + 24), 1.8)
    bar(m, "chimney", (-74, y, ZG + 23.4), (-95, y, ZG + 23.4), 1.8)
    bar(m, "chimney", (-94, y, ZG + 3), (-94, y, ZG + 24), 1.0)
m.add("wall", bx(66, -9, ZG - 1, 84, 9, ZG + 27))
block(m, 66, -9, 84, 9, ZG, gable_x(-9, 9, ZG + 27, 0.6), over=2.0, rake=2.0, th=1.6)
m.add("deck", bx(64, -10, ZG - 4, 86, 10, ZG))
# the landing stage and its stair
m.add("deck", bx(-26, -96, 12, 44, -72, 15))
for x in (-23, 8, 41):
    for y in (-93, -75):
        tube(m, "chimney", (x, y, 2), (x, y, 13), 2.0)
for s in (-5, 5):
    bar(m, "deck", (-20, -80 + s, 14), (24, -80 + s, ZG), 1.8)
for k in range(12):
    t = (k + 0.5) / 12
    m.add("deck", bx(-20 + 44 * t - 2.2, -85.6, 14 + (ZG - 13) * t - 0.7, -20 + 44 * t + 2.2, -74.4, 14 + (ZG - 13) * t + 0.7))
m.add("deck", bx(20, -86, ZG - 1, 40, -66, ZG + 2))
rng = np.random.default_rng(4)
for a in np.arange(0, 360, 14):                                                # riprap round the outer legs
    if not 235 < a < 300:
        r = 91 + 7 * rng.random()
        m.add("base", boulder((r * np.cos(np.radians(a)), r * 0.93 * np.sin(np.radians(a))), 6.5 + 4 * rng.random(), 0.9, int(a)).translate([0, 0, 2.0]) ^ bx(-130, -130, 1.0, 130, 130, 60))
man(m, 34, -72, ZG + 2, 20)
man(m, 34, -84, 15)
finish(m, sys.argv[2])
