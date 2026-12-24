"""Massing 124: a storybook cottage by a pond (after the Spadena House, the "Witch's House",
Beverly Hills, California, 1921, by the film art director Harry Oliver: a studio office made
like a fairy tale, with steep, curving, sagging gables, crooked windows and a moat).

New: nothing is straight. The ridges sag and wander, the slopes swoop out to the eaves, the
front gable stands tall and thin beside a long roof that comes nearly to the ground at the back,
a leaning witch's-hat stair turret holds the door in the corner between them, and the chimney is
crooked. A moat bends round the front with a humped plank bridge to the door. Front faces -y.
"""
import math
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, man, finish, face_panel, sag_roof, boulder, posts, bar, win_drum)
from manifold3d import Manifold as M, CrossSection as CS, JoinType
from hoarch.core import rect, slab, circle, poly
import numpy as np

m = Model()
G, ZW = 9.0, 4.5                                     # the garden, the moat's water


def blob(pts, n=14):
    """A smooth closed curve through plan points (Catmull-Rom)."""
    P = np.asarray(pts, float)
    out = []
    for i in range(len(P)):
        a, b, c, d = P[i - 1], P[i], P[(i + 1) % len(P)], P[(i + 2) % len(P)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(tuple(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)))
    return poly(out)


ground = blob([(4, 30), (40, 5), (120, 3), (205, 6), (243, 34), (246, 110), (240, 176), (205, 203), (120, 207), (40, 204), (6, 176), (2, 100)])
moat = blob([(-20, 96), (10, 78), (24, 50), (62, 36), (110, 30), (150, 34), (186, 28), (214, 8), (218, -16), (186, -14), (172, 6), (142, 12), (100, 8), (56, 12),
             (18, 26), (-2, 48), (-20, 60)])
m.add("base", slab(ground, 0.0, 2.6) + slab(ground - moat, 2.0, G))
m.add("water", slab(ground ^ moat.offset(0.4), 2.4, ZW))
for i, (x, y, r) in enumerate(((26, 62, 5), (40, 44, 6), (74, 37, 4.5), (88, 35, 4), (128, 34, 5), (165, 35, 4.5), (196, 24, 5.5), (212, 14, 4), (14, 30, 5),
                               (60, 9, 4.5), (92, 5.6, 4), (150, 9, 5), (176, 5.4, 4.5), (6, 88, 4.5))):
    m.add("base", boulder((x, y), r, squash=0.75, seed=70 + i).translate([0, 0, G - 3.0]) ^ slab(ground, 0, 60))

# the long house, its back slope falling low; the tall front gable; the low kitchen wing
zmain = sag_roof(m, 80.0, 84.0, 184.0, 168.0, G + 40.0, G + 112.0, axis="x", ridge=0.42, sag=11.0, power=1.45, ze2=G + 20.0, twist=3.0, over=8.0, rake=6.0, z0=2.0)
zfront = sag_roof(m, 42.0, 56.0, 104.0, 130.0, G + 34.0, G + 134.0, axis="y", ridge=0.46, sag=7.0, power=1.62, ze2=G + 29.0, twist=2.5, over=8.0, rake=6.0, z0=2.0)
zwing = sag_roof(m, 182.0, 98.0, 228.0, 154.0, G + 24.0, G + 74.0, axis="x", ridge=0.5, sag=6.0, power=1.4, twist=-2.0, over=7.0, rake=6.0, z0=2.0)

# the stair turret with its leaning hat, the door at its foot
TC, TR, ZT = (121.0, 80.0), 17.0, G + 62.0
m.add("wall", M.cylinder(ZT - 2, TR + 1.4, TR, 64).translate([TC[0], TC[1], 2]))


def hat(v):
    k = np.clip((v[:, 2]) / 1.0, 0, 1)
    r = (TR + 7.5) * ((1 - k) ** 1.55) + 0.5
    x, y = v[:, 0] * r, v[:, 1] * r
    return np.c_[TC[0] + x + 9.0 * k ** 2.2, TC[1] + y - 3.0 * k ** 2, ZT - 4 + 72.0 * k + 1.4 * np.sin(3 * np.arctan2(v[:, 1], v[:, 0])) * (1 - k)]


m.add("roof", M.cylinder(1.0, 1.0, 1.0, 64).refine(16).warp_batch(hat))
m.add("trim", M.sphere(2.2, 20).translate([TC[0] + 9.2, TC[1] - 3.0, ZT + 69.5]) + M.cylinder(9.0, 0.9, 0.3, 10).translate([TC[0] + 9.2, TC[1] - 3.0, ZT + 70]))
win_drum(m, TC, TR + 1.0, -86.0, 13.0, G, G + 29, head="round", bars=(3, 1), pane="leaf", d=2.0)
win_drum(m, TC, TR + 0.6, -52.0, 5.0, G + 34, G + 47, head="round", bars=(1, 2), d=1.2)
win_drum(m, TC, TR + 0.6, -118.0, 5.0, G + 40, G + 53, head="round", bars=(1, 2), d=1.2)


def crook(axis, out, at, pts, n=(2, 2), d=1.4, shutters=True, mat="wall"):
    """A crooked window: any four corners (u, z) anticlockwise from the lower left."""
    ol = poly(pts)
    m.cut(mat, face_panel(axis, out, at, ol, -d, 4.0))
    m.add("glass", face_panel(axis, out, at, ol, -d - 0.8, -d + 0.2))
    fr = ol - ol.offset(-0.9, JoinType.Miter)
    a, b, c, e = (np.array(p, float) for p in pts)

    def line(p, q, w=0.7):
        t = (q - p) / np.linalg.norm(q - p)
        nn = np.array([-t[1], t[0]]) * w / 2
        return poly([tuple(p + nn), tuple(p - nn), tuple(q - nn), tuple(q + nn)])
    for i in range(1, n[0]):
        k = i / n[0]
        fr = fr + line(a + (b - a) * k, e + (c - e) * k)
    for j in range(1, n[1]):
        k = j / n[1]
        fr = fr + line(a + (e - a) * k, b + (c - b) * k)
    m.add("trim", face_panel(axis, out, at, fr, -d, -d + 0.7))
    m.add("trim", face_panel(axis, out, at, line(a + (-1.8, -0.8), b + (1.8, -0.8), 1.8), -0.6, 1.4))
    if shutters:
        for p, q, s in ((a, e, -1), (b, c, 1)):
            sh = poly([tuple(p + (s * 1.0, 0.4)), tuple(p + (s * 5.6, -0.6)), tuple(q + (s * 5.0, 1.0)), tuple(q + (s * 0.8, -0.4))])
            m.add("leaf", face_panel(axis, out, at, sh, -0.5, 1.0))


crook("x", -1, 56.0, [(60, G + 13), (78, G + 12), (79, G + 32), (61, G + 34)], (4, 3))
crook("x", -1, 56.0, [(63.5, G + 47), (76, G + 48), (74.6, G + 66), (65, G + 65)], (3, 3))
crook("x", -1, 56.0, [(67.4, G + 79), (74, G + 79.6), (72.4, G + 92), (69.4, G + 91.5)], (1, 2), shutters=False)
crook("x", -1, 84.0, [(148, G + 12), (167, G + 13), (166, G + 31), (149, G + 32)], (4, 3))
crook("y", -1, 42.0, [(68, G + 10), (84, G + 11), (83.4, G + 24), (68.6, G + 24.6)], (4, 2))
crook("y", -1, 42.0, [(100, G + 11), (116, G + 10), (115.4, G + 24), (100.6, G + 23.4)], (4, 2))
crook("y", -1, 80.0, [(139, G + 9), (152, G + 9.6), (151.4, G + 24), (139.8, G + 23.4)], (3, 2), shutters=False)
crook("x", -1, 98.0, [(202, G + 10), (216, G + 9), (216.6, G + 22), (202.6, G + 21)], (3, 2), shutters=False)
crook("y", 1, 228.0, [(118, G + 10), (134, G + 9), (133, G + 26), (119, G + 27)], (3, 3))
crook("y", 1, 228.0, [(123, G + 40), (130, G + 40.4), (128, G + 51), (125, G + 50.6)], (1, 2), shutters=False)
crook("x", 1, 130.0, [(56, G + 44), (68, G + 44), (67, G + 60), (58, G + 60)], (2, 2), shutters=False)
crook("x", 1, 168.0, [(92, G + 4), (106, G + 4.6), (105.4, G + 14), (92.6, G + 13.6)], (3, 1), shutters=False)
crook("x", 1, 168.0, [(140, G + 5.4), (153, G + 5), (152.4, G + 14), (140.6, G + 14.6)], (3, 1), shutters=False)
crook("y", 1, 184.0, [(118, G + 72), (127, G + 72), (125.4, G + 86), (119.8, G + 86)], (2, 2), shutters=False)

# a peaked dormer in the long front slope, a half-round one behind
def dormer(x, y, w, h, zb, back, s, tilt=0.8):
    pts = [(-w, 0, 0), (w, 0, 0), (-w * 0.9, 0, h), (w * 0.9, 0, h), (0.8, 0, h + w * 1.15)]
    b = [(p[0] + x, y, p[2] + zb) for p in pts] + [(p[0] + x, y + s * back, p[2] + zb) for p in pts]
    m.add("wall", M.hull_points(b))
    r = [(-w - 3.0, h - 2.6), (0.8, h + w * 1.15 + 3.2), (w + 3.0, h - 2.6), (w + 1.6, h - 3.6), (0.8, h + w * 1.15 - 0.4), (-w - 1.6, h - 3.6)]
    c = poly([(x + a, zb + bb) for a, bb in r])
    m.add("roof", face_panel("x", -s, y, c, -back, 3.0))
    crook("x", -s, y, [(x - w * 0.58, zb + 2.0), (x + w * 0.6, zb + 2.4), (x + w * 0.5, zb + h + 1.0), (x - w * 0.5, zb + h + 0.6)], (2, 2), shutters=False)


dormer(157.0, 91.0, 8.0, 13.0, G + 50.0, 28.0, 1)
for x, y, w, h in ((104.0, 150.0, 7.0, 11.0), (133.0, 146.0, 10.0, 14.0), (161.0, 151.0, 6.5, 10.0)):
    dormer(x, y, w, h, float(zmain(np.array([[x, y]]))[0]) - 1.0, 34.0, -1)

# the crooked chimney up the east gable of the long house
for (x, y, w, d, z), (x2, y2, w2, d2, z2) in zip(((196, 96, 26, 22, 2), (194, 97, 15, 14, G + 46), (191, 97, 12, 12, G + 88), (194, 96, 11, 11, G + 116)),
                                                  ((194, 97, 22, 19, G + 38), (191, 97, 12, 12, G + 88.3), (194, 96, 11, 11, G + 116.3), (192, 96, 11.6, 11.6, G + 132))):
    if z == 2:
        x, x2 = 192, 192
    m.add("chimney", M.hull_points([(xx + sx * ww / 2, yy + sy * dd / 2, zz) for sx in (-1, 1) for sy in (-1, 1)
                                    for xx, yy, ww, dd, zz in ((x, y, w, d, z), (x2, y2, w2, d2, z2))]))
m.add("chimney", M.hull_points([(xx + sx * ww / 2, yy + sy * dd / 2, zz) for sx in (-1, 1) for sy in (-1, 1)
                                for xx, yy, ww, dd, zz in ((192, 97, 22, 19, G + 37.6), (194, 97, 15, 14, G + 46.4))]))
m.add("chimney", bx(184.6, 88.6, G + 129, 199.4, 103.4, G + 132.6) + M.cylinder(9.0, 2.6, 2.0, 20).translate([189, 96, G + 132]) +
      M.cylinder(7.0, 2.6, 2.0, 20).translate([195.4, 96, G + 132]))
m.add("shadow", M.cylinder(0.6, 1.3, 1.3, 20).translate([189, 96, G + 140.8]) + M.cylinder(0.6, 1.3, 1.3, 20).translate([195.4, 96, G + 138.8]))

# back door under a little hood; the humped bridge and the path
m.cut("wall", face_panel("x", 1, 154.0, rect(198, G, 210, G + 21), -2.0, 4.0))
m.add("leaf", face_panel("x", 1, 154.0, rect(198, G, 210, G + 21), -2.8, -1.6))
BX0, BX1 = 114.0, 130.0
def hump(y):
    return G + 0.6 + 7.0 * math.sin(math.pi * (y - 3.0) / 38.0) if 3.0 < y < 41.0 else G + 0.6
ys = np.linspace(3.0, 41.0, 20)
for a, b in zip(ys[:-1], ys[1:]):
    m.add("deck", M.hull_points([(x, y, hump(y) - d) for x in (BX0, BX1) for y in (a, b + 0.05) for d in (0.0, 2.0)]))
for x in (BX0 + 0.8, BX1 - 0.8):
    for y in (6.0, 14.0, 22.0, 30.0, 38.0):
        m.add("deck", bx(x - 0.9, y - 0.9, hump(y) - 1.0, x + 0.9, y + 0.9, hump(y) + 10.5))
    for a, b in ((6.0, 14.0), (14.0, 22.0), (22.0, 30.0), (30.0, 38.0)):
        for h in (9.6, 5.0):
            bar(m, "deck", (x, a, hump(a) + h), (x, b, hump(b) + h), 1.1)
m.add("deck", slab(blob([(114, 40), (130, 40), (131, 52), (128, 64), (115, 64), (112, 52)]), G - 0.4, G + 0.7))
man(m, 122, 22, hump(22.0) + 0.0, 0)
man(m, 150, 60, G, 40)
finish(m, sys.argv[2])
