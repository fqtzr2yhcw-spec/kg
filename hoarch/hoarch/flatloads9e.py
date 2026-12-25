"""Flatcar loads: the attractions batch, continued (LOADS_ATTRACTIONS.md): giant toys for a toy maker's parade and window,
and a Halloween yard. Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Original designs."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, polar
from .flatloads7 import smooth
from .flatloads8 import chain, stroke, volute
from .locoengine import bolt_z, cyl_x, ext_z, rrect
from .storefront import text_cs

ball = lambda x, y, z, r, seg=20: M.sphere(r, seg).translate([x, y, z])
both = (-1, 1)
egg = lambda x, y, z, a, b, c, seg=32: M.sphere(1.0, seg).scale([a, b, c]).translate([x, y, z])
face_y = lambda cs, s, y0, y1: along_y(cs if s < 0 else cs.mirror((1, 0)), *sorted((s * y0, s * y1)))       # reads right from outside
face_x = lambda cs, s, x0, x1: along_x(cs if s > 0 else cs.mirror((1, 0)), *sorted((s * x0, s * x1)))
star = lambda r, k=0.42, n=5, c=(0, 0): poly([polar(r if i % 2 == 0 else r * k, 90 + 180 * i / n, c) for i in range(2 * n)])

# ================================================================== 1. the toys
BE_Z = 1.6
JB_Z = 15.0
RH_Z = 7.0
AB_Z = 10.6


@solid
def teddy():
    """A teddy bear 9 ft high, sitting up on his pallet with a big bow, stitched seams, foot pads and a patch."""
    z = BE_Z
    m = [_plank_skid(27.0, 25.0, z, plank=2.7, fork=False)]
    b = [egg(-3.2, 0, z + 8.6, 6.8, 7.4, 9.4, 48), rev_z([(0, z - 0.01), (6.2, z - 0.01), (7.0, z + 3.0), (0, z + 6)], 48).translate([-3.2, 0, 0])]
    b += [egg(-2.8, 0, z + 21.2, 6.0, 6.6, 5.9, 48), chain([(-3.0, 0, z + 15.5, 5.2), (-2.8, 0, z + 18.5, 5.4)], 40)]
    b += [chain([(1.2, 0, z + 19.6, 2.9), (2.9, 0, z + 19.9, 2.5)], 30), chain([(5.0, -0.5, z + 21.1, 0.75), (5.0, 0.5, z + 21.1, 0.75), (4.9, 0, z + 20.6, 0.7)], 16)]           # muzzle, nose
    b += [chain([(5.25, 0, z + 20.2, 0.24), (5.35, 0, z + 19.3, 0.24)], 8)] + [chain([(5.35, 0, z + 19.3, 0.24), (5.0, s * 0.9, z + 18.75, 0.24), (4.4, s * 1.5, z + 18.95, 0.24)], 8) for s in both]
    for s in both:
        b += [egg(2.6, s * 2.25, z + 22.6, 0.75, 0.75, 0.8, 18), chain([(-2.9, s * 4.2, z + 25.0, 2.0), (-2.8, s * 4.9, z + 26.2, 2.3)], 28) - egg(-0.6, s * 5.0, z + 26.4, 1.2, 1.35, 1.35, 22)]
        b.append(chain([(-2.4, s * 5.4, z + 14.6, 2.5), (0.4, s * 8.0, z + 10.6, 2.45), (3.2, s * 7.4, z + 7.6, 2.4), (4.4, s * 6.6, z + 6.4, 2.35)], 28))       # arms, paws on his knees
        b.append(chain([(0.6, s * 5.2, z + 3.3, 3.3), (5.4, s * 7.2, z + 2.9, 3.0), (8.4, s * 7.8, z + 2.9, 2.9)], 32))                                       # legs out in front
        b.append(M.batch_hull([egg(9.2, s * 8.0, z + 3.5, 1.5, 3.0, 3.6, 36), ball(8.4, s * 7.8, z + 2.6, 2.6, 24)]))
        pad = [egg(10.0, s * 8.0, z + 2.6, 0.95, 1.6, 1.6, 24)] + [egg(10.15, s * 8.0 + 1.35 * j, z + 5.0 + (0.45 if j == 0 else 0), 0.6, 0.6, 0.65, 14) for j in both + (0,)]
        b += pad
    # the seam down his front in stitches, and a sewn patch
    prof = [(3.55 - 0.055 * (q - 8.6) ** 2 * 0.9, q) for q in np.arange(3.6, 14.2, 1.15)]
    b += [M.batch_hull([ball(x - 0.05, -0.55, z + q, 0.26, 8), ball(x - 0.05, 0.55, z + q + 0.2, 0.26, 8)]) for x, q in prof]
    patch = along_x(rrect(-5.2, z + 5.4, -2.2, z + 8.6, 0.3), -1.0, 6.0) ^ egg(-3.2, 0, z + 8.6, 7.1, 7.7, 9.7, 48)
    b.append(patch)
    b += [chain([(0.2, 0, z + 15.9, 5.35 * 0.0 + 1.5), (2.4, 0, z + 15.6, 1.35)], 20)]                                                                  # bow knot
    for s in both:
        b.append(M.batch_hull([ball(2.4, s * 0.8, z + 15.6, 0.8, 16), ball(1.5, s * 3.0, z + 12.9, 0.7, 14), egg(2.2, s * 4.4, z + 16.7, 0.75, 0.6, 1.9, 18), egg(2.2, s * 4.6, z + 14.7, 0.75, 0.5, 1.2, 18)]))
        b.append(chain([(2.8, s * 0.5, z + 15.0, 0.8), (3.1, s * 1.7, z + 13.0, 0.75), (3.2, s * 2.6, z + 11.2, 0.95)], 14))
    return union(m + [union(b).translate([-1.2, 0, 0]) ^ box([-40, -40, z - 0.01], [40, 40, 60])])


@solid
def jack_box():
    """A jack-in-the-box: the box with a star panel on every side, corner beading and its crank, the lid thrown open, and
    the jester up on his spring, arms wide, bells on his cap."""
    h = JB_Z
    a = 8.0
    m = [slabs9((-a - 0.7, -a - 0.7, a + 0.7, a + 0.7, 0.8, 0.0), (-a - 0.7, -a - 0.7, a + 0.7, a + 0.7, 0.8, 1.3), (-a, -a, a, a, 0.6, 2.0)), ext_z(rrect(-a, -a, a, a, 0.6), 1.9, h - 1.4)]
    m.append(slabs9((-a, -a, a, a, 0.6, h - 2.1), (-a - 0.7, -a - 0.7, a + 0.7, a + 0.7, 0.8, h - 1.4), (-a - 0.7, -a - 0.7, a + 0.7, a + 0.7, 0.8, h)))
    pan = rrect(-6.6, 2.9, 6.6, 12.1, 0.5) - rrect(-6.0, 3.5, 6.0, 11.5, 0.4)
    for k in range(4):
        q = [pan, star(3.4, c=(0, 7.3)) - star(2.1, c=(0, 7.3)), circle((0, 7.3), 0.7, 20)] + [star(1.0, c=(x, y)) for x in (-4.7, 4.7) for y in (4.7, 10.2)]
        m.append(along_y(cs_union(q), -a - 0.42, -a + 0.05).rotate([0, 0, 90 * k]))
        m += [ball(a - 0.1, a - 0.1, z, 0.62, 14).rotate([0, 0, 90 * k]) for z in np.arange(2.9, h - 2.0, 1.1)]
    m += [cyl_x(a, a + 1.9, 0, 7.3, 1.15, 26), M.batch_hull([cyl_x(a + 0.9, a + 1.9, 0, 7.3, 0.9, 20), cyl_x(a + 0.9, a + 1.9, 0, 10.6, 0.75, 20)]), cyl_x(a + 0.9, a + 4.0, 0, 10.6, 0.75, 20),
          M.hull(union([cyl_x(a + 0.2, a + 0.3, 0, 7.3, 1.1, 20), cyl_x(a + 0.0, a + 0.1, 0, 5.2, 0.5, 12)]))]
    m.append(M.hull_points([(a + x, y, q) for x, q in ((0.0, 7.6), (0.0, 9.0), (3.9, 11.0), (3.9, 10.2), (2.0, 9.4)) for y in (-0.4, 0.4)]))        # (the crank's web, so it doesn't hang)
    # the lid, thrown back on its hinge
    lid = box([-a - 0.7, a - 0.9, h - 0.01], [a + 0.7, a + 0.7, h + 14.6])
    m += [lid, along_y(cs_union([rrect(-6.8, h + 1.4, 6.8, h + 13.0, 0.4) - rrect(-6.2, h + 2.0, 6.2, h + 12.4, 0.3), star(4.0, c=(0, h + 7.2))]), a + 0.65, a + 1.1)]
    m += [cyl_x(x - 1.2, x + 1.2, a + 0.5, h + 0.4, 0.75, 16) for x in (-5, 5)]
    # the jester
    y0 = -0.8
    m.append(rev_z([(0, h - 0.01), (5.2, h - 0.01), (4.4, h + 0.7), (0, h + 0.7)], 36).translate([0, y0, 0]))
    coil = M.extrude(circle((0.9, 0), 2.75, 40), 7.0, 140, 360 * 4.0)
    m.append(coil.translate([0, y0, h + 0.3]))
    zz = h + 7.0
    m += [rev_z(smooth([(3.7, zz - 0.4), (4.2, zz + 1.0), (3.9, zz + 4.0), (2.5, zz + 6.6), (1.9, zz + 7.4), (2.0, zz + 8.4)], 5) + [(0, zz + 8.4), (0, zz - 1.6), (2.5, zz - 1.6)], 44).translate([0, y0, 0])]
    m += [M.batch_hull([M.sphere(0.2, 6).translate([*polar(3.4, 45 * k), zz]), M.sphere(0.2, 6).translate([*polar(4.3, 45 * k - 14), zz + 1.4]), M.sphere(0.2, 6).translate([*polar(4.3, 45 * k + 14), zz + 1.4]), M.sphere(0.2, 6).translate([*polar(2.4, 45 * k), zz + 5.6])]).translate([0, y0, 0]) for k in range(8)]
    for s in both:                                                               # arms up and out, hands open
        m.append(chain([(s * 2.0, y0, zz + 5.6, 1.35), (s * 4.6, y0 - 0.6, zz + 7.6, 1.15), (s * 6.4, y0 - 1.0, zz + 10.0, 1.25)], 22))
        m += [ball(s * 6.9, y0 - 1.1, zz + 11.4, 1.0, 18)] + [chain([(s * 6.9, y0 - 1.1, zz + 11.5, 0.5), (s * (7.0 + 0.9 * j), y0 - 1.2, zz + 13.2 - 0.3 * abs(j), 0.36)], 10) for j in (-1, 0, 1)]
    ruf = [M.batch_hull([M.sphere(0.45, 8).translate([*polar(1.6, 30 * k), zz + 6.6]), M.sphere(0.5, 8).translate([*polar(3.3, 30 * k), zz + 8.0]), M.sphere(0.35, 8).translate([*polar(1.6, 30 * k), zz + 8.2])]) for k in range(12)]
    m.append(union(ruf).translate([0, y0, 0]))
    zh = zz + 10.6
    m += [egg(0, y0, zh, 2.75, 2.7, 3.0, 36), chain([(0, y0 - 2.95, zh + 0.1, 0.62), (0, y0 - 2.2, zh - 0.7, 0.4)], 16), chain([(-1.3, y0 - 2.1, zh - 1.0, 0.26), (0, y0 - 2.3, zh - 1.55, 0.32), (1.3, y0 - 2.1, zh - 1.0, 0.26)], 8)]
    m += [ball(s * 1.1, y0 - 2.4, zh + 0.8, 0.42, 14) for s in both] + [ball(s * 1.75, y0 - 1.95, zh - 0.55, 0.5, 14) for s in both]
    m.append(rev_z([(0, zh + 0.9), (2.7, zh + 0.9), (2.95, zh + 1.4), (2.6, zh + 2.1), (0, zh + 2.4)], 36).translate([0, y0, 0]))
    for a0 in (0, 180, 90):
        c, d = math.cos(math.radians(a0)), math.sin(math.radians(a0))
        P = [(1.0, zh + 2.0, 1.75), (2.4, zh + 4.2, 1.35), (4.2, zh + 6.0, 0.9), (5.2, zh + 7.2, 0.75)]
        P = P if a0 != 90 else [(0.2, zh + 2.2, 1.8), (0.4, zh + 5.0, 1.3), (0.4, zh + 7.4, 0.8)]
        m += [chain([(r * c, y0 + r * d, q, w) for r, q, w in P], 20), ball(P[-1][0] * c, y0 + P[-1][0] * d, P[-1][1] + 0.8, 0.95, 18)]
    return union(m)


def slabs9(*rows):
    return M.batch_hull([ext_z(rrect(a, b, c, d, r), z, z + 0.01) for a, b, c, d, r, z in rows])


@solid
def rocking_horse():
    """A rocking horse 9 ft long: bowed rockers and foot boards on their shipping board, then the horse, with his dapples,
    flying mane and tail, saddle and bridle."""
    h = RH_Z
    m = [ext_z(rrect(-16.0, -6.4, 16.0, 6.4, 0.8), 0, 1.0)]
    bow = [(x, 2.0 + 0.0178 * x * x) for x in np.linspace(-15.2, 15.2, 25)]
    for s in both:
        m.append(along_y(stroke(bow, 2.0), *sorted((s * 3.0, s * 5.1))) ^ box([-16.0, -9, 0], [16.0, 9, h]))
        m.append(along_y(poly(bow + [(15.2, 0.6), (-15.2, 0.6)]), *sorted((s * 3.6, s * 4.4))) ^ box([-14.4, -9, 0], [14.4, 9, h]))     # the shipping chocks under the bow, set back
        m += [M.hull_points([(x + dx, s * y, q) for dx, q in ((-1.0, 1.0), (1.0, 1.0), (-0.5, 3.4), (0.5, 3.4)) for y in (4.4, 5.6)]) for x in (-7.0, 7.0)]
        m += [along_y(circle((x, 2.0 + 0.0178 * x * x), 0.45, 14), *sorted((s * 5.05, s * 5.4))) for x in (-12.0, -9.6, -4.2, -2.1, 0, 2.1, 4.2, 9.6, 12.0)]
    m += [box([x - 1.7, -5.1, 0.9], [x + 1.7, 5.1, h]) for x in (-8.6, 8.4)] + [box([-3.4, -3.2, 0.9], [3.4, 3.2, 3.0])]
    m.append(rev_z([(0, 2.9), (2.6, 2.9), (2.4, 3.6), (1.5, 4.4), (1.9, 5.4), (1.5, 6.4), (1.5, h + 0.1), (0, h + 0.1)], 32))
    z = 4.0 - 0.02                                                              # (drawn from 4.0, then lifted to the rockers' tops)
    B = [(-5.2, 0, 15.0, 3.7), (-1.6, 0, 14.5, 3.3), (2.0, 0, 14.6, 3.4), (5.2, 0, 15.6, 3.6)]
    grow = lambda e: chain([(x, y, q, r + e) for x, y, q, r in B], 44)
    b = [grow(0.0)]
    for s in both:                                                               # legs in a gallop, all four on their boards
        b.append(chain([(5.0, s * 1.9, 13.6, 2.3), (7.6, s * 2.5, 9.6, 1.45), (8.4, s * 2.9, 6.4, 1.1), (8.4, s * 3.0, 5.0, 1.2)], 24))
        b.append(chain([(-5.4, s * 1.8, 13.8, 2.8), (-7.8, s * 2.5, 9.4, 1.6), (-9.0, s * 2.9, 6.6, 1.15), (-8.5, s * 3.0, 5.0, 1.2)], 24))
        b += [rev_z([(0, z), (1.6, z), (1.3, z + 1.7), (0, z + 1.7)], 28).translate([x, s * 3.0, 0]) for x in (8.4, -8.5)]
    b += [chain([(5.4, 0, 17.0, 3.4), (7.4, 0, 20.0, 2.8), (8.4, 0, 22.6, 2.3), (8.9, 0, 24.4, 1.9)], 34), chain([(9.2, 0, 24.4, 1.9), (11.0, 0, 24.3, 1.7), (13.2, 0, 24.8, 1.25), (14.2, 0, 25.0, 1.15)], 28), chain([(9.6, 0, 22.4, 1.5), (11.8, 0, 23.9, 1.2)], 20)]
    for s in both:
        b += [ball(11.6, s * 1.35, 25.3, 0.4, 14), ball(15.0, s * 0.55, 25.5, 0.3, 10), chain([(8.9, s * 0.95, 25.8, 0.7), (8.7, s * 1.1, 28.0, 0.2)], 12)]
        for k in range(9):
            t = k / 8.0
            x, q = 4.0 + 4.2 * t, 19.6 + 6.2 * t
            b.append(chain([(x - 0.4, 0, q + 0.6, 0.95), (x - 0.6, s * 1.5, q - 0.2, 0.7), (x - 0.9, s * (3.0 - 0.8 * t), q - 1.7, 0.55), (x - 1.6, s * (3.1 - 0.8 * t), q - 3.0, 0.28)], 12))
        for x, q, r in ((-6.0, 16.6, 0.9), (-4.2, 17.6, 0.7), (-7.3, 14.6, 0.75), (-4.6, 15.2, 0.8), (3.8, 16.6, 0.8), (5.6, 14.8, 0.85), (6.4, 17.0, 0.6), (3.9, 13.7, 0.6)):       # dapples
            b.append((grow(0.24) ^ cyl_y(*sorted((0, s * 9)), x, q, r, 18)) if abs(x) < 7 else M())
        b.append(chain([(13.4, s * 1.15, 24.6, 0.28), (10.6, s * 1.95, 23.6, 0.28), (7.4, s * 2.95, 21.4, 0.28), (2.2, s * 1.4, 19.6, 0.28)], 8))
    b.append(chain([(9.4, 0, 26.1, 0.75), (11.0, 0, 26.1, 0.45)], 14))
    b += [chain([(-8.2, 0, 16.6, 1.2), (-10.8 - 0.3 * j * j, 0.8 * j, 15.6, 1.3), (-12.2, 1.1 * j, 11.6, 1.2), (-11.2, 1.0 * j, 7.4, 0.95), (-9.6, 0.9 * j, 5.0, 0.8), (-9.2, 0.8 * j, z + 0.4, 0.6)], 16) for j in (-1, 0, 1)]
    cut = poly([(-3.4, 99), (-3.8, 12.4), (2.0, 12.4), (1.8, 99)])
    b += [grow(0.34) ^ along_y(cut, -9, 9), grow(0.56) ^ along_y(cut - cut.offset(-0.5, JoinType.Miter), -9, 9), chain([(-3.0, 0, 18.6, 1.0), (-1.6, 0, 17.9, 1.35), (0.6, 0, 17.9, 1.2), (1.7, 0, 18.7, 0.75)], 22)]
    b.append((grow(0.62) - grow(0.2)) ^ box([-1.2, -9, 0], [-0.5, 9, 99]))
    b.append(rev_z([(0, 3.9), (1.5, 3.9), (1.5, 5.0), (2.0, 6.0), (1.4, 7.4), (1.4, 8.2), (3.4, 10.9), (3.4, 12.6), (0, 12.6)], 36))
    body = (union([q for q in b if not q.is_empty()]) ^ box([-40, -40, 3.98], [40, 40, 60])).translate([0, 0, h - 4.0])
    return union(m + [body])


@solid
def blocks():
    """Alphabet blocks, 3 ft on a side: four below in one colour, two on top in another, every face framed and lettered."""
    a = 9.8
    m = [ext_z(rrect(-11.4, -11.4, 11.4, 11.4, 0.6), 0, 0.8)]

    def one(cx, cy, z0, rz, chars):
        q = [slabs9((-a / 2 + 0.3, -a / 2 + 0.3, a / 2 - 0.3, a / 2 - 0.3, 0.4, z0), (-a / 2, -a / 2, a / 2, a / 2, 0.5, z0 + 0.3), (-a / 2, -a / 2, a / 2, a / 2, 0.5, z0 + a - 0.3), (-a / 2 + 0.3, -a / 2 + 0.3, a / 2 - 0.3, a / 2 - 0.3, 0.4, z0 + a))]
        fr = rrect(-4.3, 0.6, 4.3, a - 0.6, 0.4) - rrect(-3.7, 1.2, 3.7, a - 1.2, 0.3)
        for k in range(4):
            t = text_cs(chars[k], 5.6, font="serif", grow=0.16)
            b = t.bounds()
            t = t.translate((-(b[0] + b[2]) / 2, a / 2 - (b[1] + b[3]) / 2))
            q.append(along_y((fr + t).translate((0, z0)), -a / 2 - 0.4, -a / 2 + 0.05).rotate([0, 0, 90 * k]))
        return union(q).rotate([0, 0, rz]).translate([cx, cy, 0])
    p = 5.55
    for (x, y), c in zip(((-p, -p), (p, -p), (p, p), (-p, p)), ("ABCD", "EFGH", "JKLM", "NPRS")):
        m.append(one(x, y, 0.79, 0, c))
    z = AB_Z - 0.02
    top = [one(-4.6, -1.0, z, 14, "TOYS"), one(6.4, 1.6, z, -22, "XYZQ")]
    t = text_cs("Q", 5.4, font="serif", grow=0.16); b = t.bounds()
    for (cx, cy, rz), ch in (((-4.6, -1.0, 14), "O"), ((6.4, 1.6, -22), "W")):
        t = text_cs(ch, 5.2, font="serif", grow=0.16); b = t.bounds()
        fr = rrect(-4.3, -4.3, 4.3, 4.3, 0.4) - rrect(-3.7, -3.7, 3.7, 3.7, 0.3)
        top.append(ext_z(fr + t.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2)), z + a - 0.05, z + a + 0.4).rotate([0, 0, rz]).translate([cx, cy, 0]))
    m += [ext_z(rrect(-10.4, -10.4, 10.4, 10.4, 0.4), AB_Z - 0.3, AB_Z) ^ box([-0.85, -20, 0], [0.85, 20, 99]), ext_z(rrect(-10.4, -10.4, 10.4, 10.4, 0.4), AB_Z - 0.3, AB_Z) ^ box([-20, -0.85, 0], [20, 0.85, 99])]
    return union(m + top)


@solid
def tin_robot():
    """A tin toy robot, 10 ft tall: big ribbed feet, a chest of dials and gauges, the key in his back, claw hands, a
    grille for a mouth and coiled aerials."""
    dr = 3.4
    m = []
    for s in both:                                                               # feet and legs
        m += [slabs9((-3.6, s * 3.3 - 2.6, 5.4, s * 3.3 + 2.6, 1.0, 0.0), (-3.6, s * 3.3 - 2.6, 5.4, s * 3.3 + 2.6, 1.0, 2.2), (-3.0, s * 3.3 - 2.1, 3.4, s * 3.3 + 2.1, 1.0, 3.8))]
        m += [ext_z(rrect(-2.3, s * 3.1 - 1.8, 2.3, s * 3.1 + 1.8, 1.0), 3.7, 11.2)] + [slabs9((-2.3, s * 3.1 - 1.8, 2.3, s * 3.1 + 1.8, 1.0, q), (-2.7, s * 3.1 - 2.2, 2.7, s * 3.1 + 2.2, 1.1, q + 0.4), (-2.7, s * 3.1 - 2.2, 2.7, s * 3.1 + 2.2, 1.1, q + 0.7), (-2.3, s * 3.1 - 1.8, 2.3, s * 3.1 + 1.8, 1.0, q + 1.0)) for q in (4.6, 6.4, 8.2)]
        m += [bolt_z(4.4, s * 3.3 + y, 2.15, 0.45, 0.35) for y in (-1.5, 1.5)]
    m.append(slabs9((-3.2, -5.4, 3.2, 5.4, 1.0, 10.6), (-4.0, -6.4, 4.0, 6.4, 0.8, 11.8), (-4.0, -6.4, 4.0, 6.4, 0.8, 12.6)))
    m.append(slabs9((-4.0, -6.4, 4.0, 6.4, 0.8, 12.5), (-4.4, -7.0, 4.4, 7.0, 0.9, 14.0), (-4.4, -7.0, 4.4, 7.0, 0.9, 23.4), (-3.4, -6.0, 3.4, 6.0, 0.9, 24.6)))
    ch = [rrect(-5.6, 14.6, 5.6, 22.8, 0.5) - rrect(-5.1, 15.1, 5.1, 22.3, 0.4), circle((-3.0, 20.0), 1.65, 30) - circle((-3.0, 20.0), 1.2, 26), circle((3.0, 20.0), 1.65, 30) - circle((3.0, 20.0), 1.2, 26),
          stroke([(-3.0, 20.0), (-2.2, 20.8)], 0.42), stroke([(3.0, 20.0), (2.3, 21.0)], 0.42)] + [circle((x, 16.3), 0.55, 16) for x in (-4.2, -2.7)] + [CS.square((0.5, 1.8)).translate((x, 15.6)) for x in (0.0, 1.0, 2.0, 3.0, 4.0)] + [CS.square((2.0, 0.42)).translate((-1.0, 18.2 + 0.85 * k)) for k in range(4)]
    m.append(along_x(cs_union(ch), 4.3, 4.85))
    m += [bolt_z(x, y, 24.5, 0.4, 0.4) for x in (-2.4, 2.4) for y in (-4.9, 4.9)]
    # the key
    m += [M.batch_hull([cyl_x(-6.4, -4.3, 0, 18.6, 0.7, 18), cyl_x(-4.4, -4.3, 0, 17.0, 0.7, 14)]), along_x(circle((-1.6, 18.6), 1.75, 28) + circle((1.6, 18.6), 1.75, 28) - circle((-1.6, 18.6), 0.7, 18) - circle((1.6, 18.6), 0.7, 18), -7.4, -6.3),
          M.hull_points([(-4.3, y, q) for y in (-1.6, 1.6) for q in (13.6, 17.4)] + [(x, y, 17.2) for x in (-7.35, -6.35) for y in (-2.5, 2.5)] + [(x, y, 16.9) for x in (-7.35, -6.35) for y in (-1.9, 1.9)])]
    for s in both:                                                               # arms: shoulder, ribbed hose, cuff and claw, held a little forward
        m.append(M.batch_hull([M.cylinder(0.1, 1.7, 1.7, 28).rotate([90, 0, 0]).translate([0, s * 6.9, 21.0]), egg(0, s * 8.4, 21.2, 2.1, 1.5, 2.1, 28), M.cylinder(0.1, 0.6, 0.6, 12).rotate([90, 0, 0]).translate([0, s * 6.9, 18.6])]))
        P = [(0, s * 8.5, 20.4), (0.5, s * 8.7, 17.6), (1.8, s * 8.5, 15.0), (3.8, s * 8.3, 13.4)]
        m.append(chain([(*p, 1.25) for p in P], 22))
        for i in range(9):
            t = i / 8.0
            q = [np.interp(t, [0, 0.33, 0.67, 1], [p[j] for p in P]) for j in range(3)]
            m.append(ball(*q, 1.5, 20) ^ box([q[0] - 9, q[1] - 9, q[2] - 0.32], [q[0] + 9, q[1] + 9, q[2] + 0.32]))
        m.append(M.batch_hull([ball(3.8, s * 8.3, 13.4, 1.75, 24), ball(5.0, s * 8.2, 13.3, 1.7, 24)]))
        m.append(M.batch_hull([ball(3.6, s * 8.1, 12.6, 1.0, 14), ball(2.0, s * 5.0, 9.2, 0.6, 10), ball(1.4, s * 4.9, 7.4, 0.5, 10), ball(2.0, s * 6.0, 11.6, 0.6, 10)]))       # (a gusset back to the leg)
        for t in both:
            m.append(chain([(5.6, s * 8.2 + 0.9 * t, 13.6, 0.75), (7.2, s * 8.2 + 1.5 * t, 14.4, 0.65), (8.6, s * 8.2 + 0.9 * t, 15.4, 0.5)], 14))
    m += [rev_z([(0, 24.4), (2.4, 24.4), (2.4, 24.9), (2.0, 25.2), (2.0, 25.6), (0, 25.6)], 36)]
    m.append(slabs9((-2.4, -3.0, 2.4, 3.0, 0.7, 25.2), (-3.4, -4.4, 3.4, 4.4, 0.8, 26.6), (-3.4, -4.4, 3.4, 4.4, 0.8, 32.2), (-2.4, -3.4, 2.4, 3.4, 0.8, 33.4)))
    m.append(along_x(cs_union([rrect(-2.8, 26.9, 2.8, 28.9, 0.3) - rrect(-2.35, 27.35, 2.35, 28.45, 0.2)] + [CS.square((0.42, 1.6)).translate((x - 0.21, 27.1)) for x in (-1.5, -0.5, 0.5, 1.5)]), 3.3, 3.8))
    m += [cyl_x(3.3, 4.2, s * 1.9, 30.7, 1.25, 28) - cyl_x(3.9, 9, s * 1.9, 30.7, 0.85, 24) + ball(3.8, s * 1.9, 30.7, 0.5, 14) for s in both]
    for s in both:                                                               # ears
        m.append(M.batch_hull([M.cylinder(0.1, 1.5, 1.5, 26).rotate([90, 0, 0]).translate([0, s * 4.4, 29.8]), M.cylinder(0.1, 0.9, 0.9, 20).rotate([90, 0, 0]).translate([0, s * 5.5, 30.2]), M.cylinder(0.1, 0.4, 0.4, 8).rotate([90, 0, 0]).translate([0, s * 4.4, 27.9])]))
        m += [M.cylinder(3.6, 0.55, 0.45, 14).translate([0, s * 2.0, 33.2])] + [M.cylinder(0.4, 0.62, 0.95, 16).translate([0, s * 2.0, 33.7 + 0.8 * k]) for k in range(4)] + [ball(0, s * 2.0, 37.1, 0.95, 18)]
    R = 9.8                                                                      # his drum: hoops and zigzag cord
    drum = [M.cylinder(dr, R, R, 96).translate([0.6, 0, 0])] + [(M.cylinder(0.8, R + 0.5, R + 0.5, 96) - M.cylinder(3, R - 1, R - 1, 48).translate([0, 0, -1])).translate([0.6, 0, q]) for q in (0.0, dr - 0.8)]
    for k in range(18):
        a, b = 20 * k, 20 * k + 10
        drum += [M.batch_hull([M.sphere(0.34, 8).translate([*polar(R + 0.05, u), p]), M.sphere(0.34, 8).translate([*polar(R + 0.05, v), q])]).translate([0.6, 0, 0]) for u, p, v, q in ((a, 0.6, b, dr - 0.6), (b, dr - 0.6, a + 20, 0.6))]
    return union(m).translate([0, 0, dr - 0.02]) + (union(drum) ^ box([-20, -20, 0], [20, 20, dr]))


DH_Z = 17.0
TR_Z = 28.4


def _dollrooms(D):
    """The dollhouse's back: six rooms to cut out of it (their ceilings slope down to the back wall, so they need no
    support) and what stands in them: kitchen, stairs and parlour, then bedroom, bathroom and nursery."""
    d, yb = 3.6, D - 3.6
    cx = (-7.7, 0.0, 7.7)
    lo, hi = 2.0, 9.0
    cut = [M.hull_points([(x + t * 3.4, y, q) for t in both for y, q in ((yb, z), (yb, z + 3.5), (D + 0.8, z), (D + 0.8, z + top), (D, z + top))]) for x in cx for z, top in ((lo, 6.0), (hi, 5.4))]
    b = lambda x0, y0, x1, y1, z0, z1: box([x0, yb - 0.1 + y0, z0 - 0.02], [x1, yb - 0.1 + y1, z1])
    x, z = cx[2], lo                                                             # (seen from behind, left to right) the kitchen: range, dresser
    g = [b(x - 3.0, 0, x - 0.4, 2.2, z, z + 2.0), b(x - 3.1, 0, x - 0.3, 2.4, z + 1.8, z + 2.1), M.cylinder(1.5, 0.42, 0.42, 14).translate([x - 2.4, yb + 0.5, z + 2.0]), along_y(rrect(x - 2.6, z + 0.4, x - 0.8, z + 1.5, 0.15), yb + 2.0, yb + 2.4)]
    g += [M.cylinder(0.3, 0.42, 0.42, 14).translate([x - 1.1, yb + 0.6 + 0.95 * k, z + 2.05]) for k in (0, 1)]
    g += [b(x + 0.4, 0, x + 3.1, 1.6, z, z + 1.7), b(x + 0.3, 0, x + 3.2, 1.8, z + 1.5, z + 1.8), b(x + 0.4, 0, x + 3.1, 0.6, z + 1.7, z + 3.4)] + [cyl_y(yb + 0.3, yb + 0.8, x + 0.95 + 0.8 * k, z + 2.7, 0.33, 14) for k in range(3)]
    x = cx[1]                                                                    # the stairs and a potted palm
    g += [b(x - 2.6 + 0.9 * k, 0, x - 1.65 + 0.9 * k, 1.8, z, z + 0.55 * (k + 1)) for k in range(6)] + [M.cylinder(1.9, 0.33, 0.33, 12).translate([x - 2.8, yb + 1.7, z - 0.02]), ball(x - 2.8, yb + 1.7, z + 2.0, 0.45, 12)]
    g += [rev_z([(0, z - 0.02), (0.5, z - 0.02), (0.75, z + 1.0), (0, z + 1.0)], 18).translate([x + 1.4, yb + 2.6, 0])] + [chain([(x + 1.4, yb + 2.6, z + 0.9, 0.3), (x + 1.4 + 0.5 * math.cos(t), yb + 2.6 + 0.4 * math.sin(t), z + 2.0, 0.24), (x + 1.4 + 1.0 * math.cos(t), yb + 2.6 + 0.6 * math.sin(t), z + 2.7, 0.2)], 8) for t in (0.3, 1.6, 2.8, 4.7)]
    x = cx[0]                                                                    # the parlour: fireplace, clock, armchair
    g += [b(x - 0.4, 0, x + 3.0, 1.0, z, z + 2.3) - along_y(poly([(x + 0.5, z), (x + 2.1, z), (x + 2.1, z + 1.0), (x + 1.3, z + 1.7), (x + 0.5, z + 1.0)]), yb + 0.3, yb + 9), M.hull_points([(q, yy, zz) for q in (x - 0.4, x + 3.0) for yy, zz in ((yb, z + 2.0), (yb + 0.9, z + 2.0), (yb + 1.3, z + 2.4), (yb + 1.3, z + 2.7), (yb, z + 2.7))]), cyl_y(yb - 0.1, yb + 0.7, x + 1.3, z + 3.05, 0.5, 16)]
    g += [b(x - 3.0, 1.0, x - 0.9, 3.0, z, z + 1.0), b(x - 3.0, 1.0, x - 2.5, 3.0, z, z + 2.3), b(x - 3.0, 1.0, x - 0.9, 1.45, z, z + 1.5), b(x - 3.0, 2.55, x - 0.9, 3.0, z, z + 1.5)]
    x, z = cx[2], hi                                                             # the bedroom: bed, bedside table and lamp
    g += [b(x - 1.6, 0.2, x + 2.5, 2.7, z, z + 1.1), b(x + 2.4, 0.1, x + 2.9, 2.8, z, z + 2.5), b(x - 2.0, 0.1, x - 1.5, 2.8, z, z + 1.7), M.hull_points([(q, yy, zz) for zz, e in ((z + 1.05, 0.0), (z + 1.5, 0.25)) for q in (x + 1.2 + e, x + 2.4) for yy in (yb + 0.4 + e, yb + 2.3 - e)]), b(x - 1.6, 0.1, x + 0.7, 2.8, z + 0.5, z + 1.3)]
    g += [b(x - 3.2, 0, x - 2.3, 1.1, z, z + 1.2), rev_z([(0, z + 1.1), (0.24, z + 1.1), (0.24, z + 1.7), (0.5, z + 2.0), (0.3, z + 2.6), (0, z + 2.6)], 14).translate([x - 2.75, yb + 0.45, 0])]
    x = cx[1]                                                                    # the bathroom: tub, basin, mirror
    g += [M.batch_hull([ext_z(rrect(x - 2.4, yb + 0.6, x + 0.4, yb + 2.0, 0.6), z - 0.02, z), ext_z(rrect(x - 2.8, yb + 0.2, x + 0.8, yb + 2.4, 1.0), z + 1.4, z + 1.7)]) - ext_z(rrect(x - 2.3, yb + 0.7, x + 0.3, yb + 1.9, 0.6), z + 0.9, z + 5), rev_z([(0, z - 0.02), (0.6, z - 0.02), (0.36, z + 0.4), (0.33, z + 1.1), (0.85, z + 1.7), (0.85, z + 2.0), (0, z + 2.0)], 20).translate([x + 2.2, yb + 0.9, 0]), b(x + 1.6, 0, x + 2.8, 0.4, z + 2.2, z + 3.4), chain([(x + 0.3, yb + 0.1, z + 1.5, 0.24), (x + 0.3, yb + 0.35, z + 2.2, 0.24)], 8)]
    x = cx[0]                                                                    # the nursery: a cradle, a ball and blocks
    g += [M.hull_points([(q, yy, zz) for zz, e in ((z - 0.02, 0.35), (z + 1.3, 0.0)) for q in (x - 0.2 + e, x + 2.8 - e) for yy in (yb + 0.7 + e, yb + 2.4 - e)]) - box([x + 0.2, yb + 1.05, z + 0.8], [x + 2.4, yb + 2.05, z + 5]), M.hull_points([(q, yy, zz) for q in (x + 1.7, x + 2.85) for yy, zz in ((yb + 0.65, z + 1.2), (yb + 2.45, z + 1.2), (yb + 2.1, z + 2.3), (yb + 1.0, z + 2.3))]) - box([x + 1.0, yb + 1.05, z + 0.8], [x + 2.4, yb + 2.05, z + 1.9])]
    g += [ball(x - 1.0, yb + 2.4, z + 0.55, 0.7, 18) ^ box([-50, -50, z - 0.02], [50, 50, 50]), b(x - 3.0, 0.4, x - 1.9, 1.5, z, z + 1.0), b(x - 2.0, 0.9, x - 1.0, 1.9, z, z + 1.0), b(x - 2.5, 0.6, x - 1.5, 1.6, z + 0.9, z + 1.9)]
    return union(cut), union(g)


@solid
def dollhouse():
    """A dollhouse 8 ft wide: clapboards, a porch with turned posts and a panelled door, six furnished rooms open at the
    back, then the slate mansard with three dormers, scalloped shingles, cresting and chimneys."""
    W, D, h = 12.0, 8.0, DH_Z
    m = [box([-W - 1.0, -D - 3.6, 0], [W + 1.0, D + 1.0, 1.4]), box([-W, -D, 1.3], [W, D, h - 1.0])]
    # clapboards
    m += [M.hull_points([(sx * (W + e), sy * (D + e), q) for sx in both for sy in both for e, q in ((0.0, z), (0.28, z), (0.28, z + 0.12), (0.0, z + 1.0))]) for z in np.arange(1.6, h - 2.0, 1.05)]
    m += [box([sx * W - 0.75, sy * D - 0.75, 1.3], [sx * W + 0.75, sy * D + 0.75, h - 1.0]) ^ box([-W - 0.5, -D - 0.5, 0], [W + 0.5, D + 0.5, 99]) for sx in both for sy in both]
    m.append(slabs9((-W, -D, W, D, 0.1, h - 2.2), (-W - 1.3, -D - 1.3, W + 1.3, D + 1.3, 0.1, h - 0.9), (-W - 1.3, -D - 1.3, W + 1.3, D + 1.3, 0.1, h)))
    m += [M.hull_points([(x + t, y, q) for t in (-0.3, 0.3) for y, q in ((-D - 0.1, h - 3.4), (-D - 0.1, h - 1.4), (-D - 1.1, h - 1.4), (-D - 1.1, h - 1.7))]) for x in np.linspace(-W + 0.6, W - 0.6, 13)]

    def win(cx, z0, w, ht):
        o = rrect(-w / 2, 0, w / 2, ht, 0.15)
        return [along_y((o.offset(0.65, JoinType.Miter) - o).translate((cx, z0)), -D - 0.75, -D + 0.05), along_y(cs_union([CS.square((0.42, ht)).translate((-0.21, 0)), CS.square((w, 0.42)).translate((-w / 2, ht * 0.5 - 0.21))]).translate((cx, z0)), -D - 0.55, -D + 0.05),
                along_y(poly([(-w / 2 - 1.0, ht + 0.6), (w / 2 + 1.0, ht + 0.6), (0, ht + 1.9)]).translate((cx, z0)), -D - 0.85, -D + 0.05), box([cx - w / 2 - 0.9, -D - 1.0, z0 - 0.9], [cx + w / 2 + 0.9, -D + 0.05, z0 - 0.4])]
    holes = [along_y(rrect(-1.3, 0, 1.3, 3.8, 0.1).translate((x, 10.0)), -D - 5, -D + 0.6) for x in (-8.4, 0, 8.4)] + [along_y(rrect(-1.3, 0, 1.3, 4.2, 0.1).translate((x, 3.6)), -D - 5, -D + 0.6) for x in (-8.4, 8.4)]
    rooms, goods = _dollrooms(D)
    solid_ = union(m) - union(holes) - rooms
    parts = [solid_, goods]
    for x in (-8.4, 0, 8.4):
        parts += win(x, 10.0, 2.6, 3.8)
    for x in (-8.4, 8.4):
        parts += win(x, 3.6, 2.6, 4.2)
    # the porch: steps, posts and a roof that springs from the wall at 45 degrees
    parts += [box([-4.4, -D - 3.0, 1.3], [4.4, -D + 0.1, 1.9]), along_y(rrect(-1.35, 1.9, 1.35, 6.9, 0.2) - rrect(-0.95, 2.4, 0.95, 4.0, 0.1) - rrect(-0.95, 4.5, 0.95, 6.5, 0.1), -D - 0.7, -D + 0.05), ball(0.95, -D - 0.7, 4.2, 0.24, 8)]
    parts.append(M.hull_points([(x, y, z) for x in (-4.4, 4.4) for y, z in ((-D + 0.1, 7.0), (-D - 2.7, 7.6), (-D - 2.7, 8.4), (-D + 0.1, 9.0))]))
    for s in both:
        parts.append(rev_z([(0, 1.8), (0.85, 1.8), (0.85, 2.4), (0.5, 2.7), (0.7, 3.8), (0.5, 5.4), (0.5, 6.0), (0.9, 6.6), (0.9, 7.7), (0, 7.7)], 24).translate([s * 3.7, -D - 2.0, 0]))
        parts += [along_y(poly([(s * 3.4, 5.6), (s * 3.4, 7.2), (s * 1.6, 7.2)]), -D - 2.3, -D - 1.7), along_x(poly([(-D - 1.6, 5.6), (-D - 1.6, 7.3), (-D + 0.1, 7.3), (-D + 0.1, 5.9)]), s * 3.7 - 0.3, s * 3.7 + 0.3)]
    # the roof
    z = h - 0.02
    r = lambda t: 1.0 - 2.4 * t + 0.9 * math.sin(math.pi * t) * -0.6
    lev = [(z, 0.4), (z + 0.5, 0.4), (z + 2.0, -1.0), (z + 4.0, -2.0), (z + 7.0, -2.7), (z + 7.4, -2.7)]
    roof = union([slabs9((-W - e0, -D - e0, W + e0, D + e0, 0.1, z0), (-W - e1, -D - e1, W + e1, D + e1, 0.1, z1)) for (z0, e0), (z1, e1) in zip(lev, lev[1:])])
    parts += [roof, slabs9((-W + 2.7, -D + 2.7, W - 2.7, D - 2.7, 0.1, z + 6.4), (-W + 1.7, -D + 1.7, W - 1.7, D - 1.7, 0.1, z + 7.4), (-W + 1.7, -D + 1.7, W - 1.7, D - 1.7, 0.1, z + 8.1))]
    for i, (zz, e) in enumerate(((z + 0.9, 0.05), (z + 1.9, -0.95), (z + 3.0, -1.55), (z + 4.1, -2.05), (z + 5.2, -2.3), (z + 6.2, -2.55))):               # courses of scallops
        for sy in both:
            row = cs_union([circle((x + (0.65 if i % 2 else 0), zz), 0.62, 12) for x in np.arange(-W - e + 0.6, W + e - 0.9, 1.3)])
            parts.append(along_y(row, *sorted((sy * (D + e - 0.3), sy * (D + e + 0.24)))))
        for sx in both:
            row = cs_union([circle((y + (0.65 if i % 2 else 0), zz), 0.62, 12) for y in np.arange(-D - e + 0.6, D + e - 0.9, 1.3)])
            parts.append(along_x(row, *sorted((sx * (W + e - 0.3), sx * (W + e + 0.24)))))
    for x in (-7.0, 0, 7.0):
        parts.append(along_y(poly([(x - 1.9, z + 0.4), (x + 1.9, z + 0.4), (x + 1.9, z + 4.6), (x, z + 6.6), (x - 1.9, z + 4.6)]) - rrect(x - 1.0, z + 1.2, x + 1.0, z + 4.4, 0.8), -D - 0.5, 0) + along_y(cs_union([stroke([(x - 2.5, z + 4.3), (x, z + 6.9), (x + 2.5, z + 4.3)], 0.8), CS.square((0.42, 3.4)).translate((x - 0.21, z + 1.1)), CS.square((2.2, 0.42)).translate((x - 1.1, z + 2.7))]), -D - 0.9 + 0.45, 0) + along_y(stroke([(x - 2.5, z + 4.3), (x, z + 6.9), (x + 2.5, z + 4.3)], 0.8), -D - 0.95, 0))
    for sx in both:
        parts += [box([sx * 8.6 - 1.5, 1.2, z], [sx * 8.6 + 1.5, 4.2, z + 12.4]), slabs9((sx * 8.6 - 1.5, 1.2, sx * 8.6 + 1.5, 4.2, 0.1, z + 10.6), (sx * 8.6 - 2.1, 0.6, sx * 8.6 + 2.1, 4.8, 0.1, z + 11.2), (sx * 8.6 - 2.1, 0.6, sx * 8.6 + 2.1, 4.8, 0.1, z + 12.0))]
        parts += [rev_z([(0, z + 12.2), (0.75, z + 12.2), (0.6, z + 13.8), (0.8, z + 14.0), (0.8, z + 14.4), (0, z + 14.4)], 18).translate([sx * 8.6 + t * 0.85, 2.7, 0]) for t in both]
    crest = cs_union([CS.square((20.0, 0.5)).translate((-10.0, z + 8.0))] + [stroke([(x, z + 8.1), (x, z + 9.6)], 0.55) + circle((x, z + 9.9), 0.5, 12) for x in np.arange(-9.6, 9.7, 1.6)] + [stroke([polar(0.8, a, (x + 0.8, z + 8.2)) for a in range(0, 181, 20)], 0.42) for x in np.arange(-9.6, 9.5, 1.6)])
    parts += [along_y(crest, *sorted((sy * (D - 2.2), sy * (D - 2.9)))) for sy in both]
    return union(parts)


def scene_toys():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 12.0
    _place(s, teddy(), "Cocoa Brown", (BE_Z, "Caramel"), x + 12.5, zd, rz=-90)
    x += 25.0 + 3.6
    _place(s, jack_box(), "Cobalt Blue", (JB_Z, "Red"), x + 9.0, zd)
    x += 21.0 + 2.6
    _place(s, rocking_horse(), "Red", (RH_Z, "Ivory White"), x + 16.0, zd)
    x += 32.0 + 3.6
    _place(s, blocks(), "Sunflower Yellow", (AB_Z, "Grass Green"), x + 11.4, zd)
    x += 22.8 + 3.6
    _place(s, dollhouse(), "Ivory White", (DH_Z, "Magenta"), x + 13.0, zd, y=1.4)
    x += 26.0 + 3.6
    _place(s, tin_robot(), "Turquoise", (TR_Z, "Silver"), x + 9.6, zd, rz=-90)
    return s


# ================================================================== 2. Halloween
JL_Z = 20.2
CB_Z = 15.0
SK_Z = 1.6
HH_Z = 16.0


@solid
def jack_o_lantern():
    """A pumpkin 8 ft across, deep ribs and a carved grin, on a bed of leaves and vine; the stem and the black cat sitting
    on top of it print in the second colour."""
    R = 12.6
    rib = lambda k, sc, dr=0.0: M.sphere(1.0, 40).scale([5.4 * sc, 4.6 * sc, 9.9 * sc]).translate([R - 5.5 + dr, 0, 10.0]).rotate([0, 0, 30 * k + 15])
    skin = union([rib(k, 1.0) for k in range(12)] + [M.sphere(1.0, 60).scale([9.8, 9.8, 9.6]).translate([0, 0, 10.0])])
    inner = union([rib(k, 0.82, -0.6) for k in range(12)] + [M.sphere(1.0, 48).scale([9.2, 9.2, 9.0]).translate([0, 0, 10.0])])
    tri = lambda x, z, a, up=1: poly([(x - a, z), (x + a, z), (x + 0.1 * a, z + 1.7 * a * up)] if up > 0 else [(x + a, z), (x - a, z), (x, z - 1.7 * a)])
    g = [(-7.6, 9.6), (-5.6, 7.6), (-2.8, 6.4), (0, 6.0), (2.8, 6.4), (5.6, 7.6), (7.6, 9.6), (5.8, 5.4), (3.0, 3.6), (0, 3.0), (-3.0, 3.6), (-5.8, 5.4)]
    mouth = poly(g[:7] + g[7:]) if poly(g).area() > 0 else poly(g[::-1])
    teeth = cs_union([rrect(-3.6, 5.0, -1.9, 7.2, 0.2), rrect(1.6, 5.0, 3.3, 7.4, 0.2), rrect(-1.0, 2.4, 0.8, 4.4, 0.2), rrect(-5.6, 3.6, -4.4, 5.9, 0.2), rrect(4.2, 3.4, 5.4, 5.8, 0.2)])
    carve = tri(-4.0, 11.2, 2.2) + tri(4.0, 11.2, 2.2) + tri(0, 8.8, 1.1) + (mouth - teeth)
    m = [skin - (along_y(carve, -40, 0) - inner)]
    m += [rev_z([(0, 0), (8.4, 0), (9.2, 1.2), (8.0, 4.0), (0, 4.0)], 48)]
    for k, (a, q) in enumerate(((20, 1.0), (65, 0.85), (118, 1.1), (160, 0.9), (205, 1.0), (335, 0.95))):        # leaves flat on the ground, the vine curling between
        lf = cs_union([circle((0, 0), 2.3 * q, 24)] + [circle(polar(2.2 * q, 72 * j), 1.35 * q, 16) for j in range(5)]).translate(polar(11.2, a))
        rib_ = cs_union([stroke([polar(11.2, a), tuple(np.add(polar(11.2, a), polar(3.0 * q, 72 * j)))], 0.42) for j in range(5)])
        m += [ext_z(lf, 0, 0.8), ext_z(rib_, 0.7, 1.15)]
    vine = [polar(11.0 + 1.3 * math.sin(math.radians(5 * a)), a) for a in range(15, 341, 6) if not 230 < a < 310]
    m.append(ext_z(stroke(vine[:36], 0.95), 0, 1.0))
    m.append(ext_z(stroke(smooth([polar(11.4, 340), polar(13.6, 330), polar(13.2, 318), polar(11.8, 322)], 5), 0.8), 0, 0.9))
    # the lid's cut, zigzag round the stem
    lid = [polar(6.4 + (0.7 if j % 2 else -0.7), 18 * j) for j in range(20)]
    m = [union(m) - ext_z(stroke(lid + lid[:1], 0.5), 17.2, 30) + M.sphere(1.0, 48).scale([9.0, 9.0, 9.0]).translate([0, 0, 9.6])]
    z = 17.6
    m.append(M.extrude(CS([np.array([polar(1.75 if j % 2 else 1.4, 36 * j) for j in range(10)])]), JL_Z - z + 3.4, 12, 40, (0.72, 0.72)).translate([-3.2, 0.0, z]))
    m.append(rev_z([(0, z), (3.4, z), (2.2, JL_Z - 1.2), (2.2, JL_Z), (0, JL_Z)], 30).translate([-3.2, 0, 0]))
    m.append(rev_z([(0, z - 1.0), (5.0, z - 1.0), (4.0, JL_Z), (0, JL_Z)], 36).translate([2.6, 0, 0]))
    # the cat, sitting, tail curled round the front, head to the viewer (-y)
    c, z0 = 2.6, JL_Z - 0.02
    m += [rev_z([(0, z0), (3.3, z0), (3.3, z0 + 0.6), (0, z0 + 1.2)], 32).translate([c, 0.2, 0]), chain([(c, 1.0, z0 + 2.0, 2.5), (c, 0.4, z0 + 4.6, 2.0), (c, -0.3, z0 + 7.0, 1.5)], 30)]
    m += [chain([(c + s * 1.6, 0.6, z0 + 1.4, 1.5), (c + s * 1.7, -1.6, z0 + 0.6, 0.75)], 18) for s in both]
    m += [chain([(c + s * 0.7, -0.9, z0 + 5.4, 0.85), (c + s * 0.75, -1.7, z0 + 2.4, 0.62), (c + s * 0.75, -2.3, z0 + 0.5, 0.62)], 16) for s in both]
    m += [egg(c, -0.8, z0 + 9.2, 2.05, 1.75, 1.75, 30), chain([(c, -2.2, z0 + 8.7, 0.75), (c, -1.4, z0 + 7.8, 0.7)], 16)]
    m += [M.hull(union([ball(c + s * 0.7, -0.6, z0 + 10.4, 0.45, 10), ball(c + s * 1.65, -0.5, z0 + 10.0, 0.4, 10), ball(c + s * 1.55, -0.5, z0 + 12.0, 0.2, 8)])) for s in both]
    m += [ball(c + s * 0.8, -2.3, z0 + 9.55, 0.42, 12) for s in both]
    m.append(chain([(c + 2.0, 1.6, z0 + 1.0, 0.75), (c + 4.0, 1.9, z0 + 1.7, 0.7), (c + 5.0, 1.6, z0 + 3.6, 0.65), (c + 4.6, 1.4, z0 + 5.4, 0.6), (c + 5.4, 1.4, z0 + 7.2, 0.55)], 14))
    m.append(M.hull(union([ball(c + 2.0, 1.6, z0 + 0.6, 0.6, 10), ball(c + 4.0, 1.9, z0 + 1.6, 0.5, 10), ball(c + 1.6, 1.4, z0 + 0.4, 0.4, 8)])))
    return union(m)


@solid
def cauldron():
    """A witch's cauldron 6 ft across on three legs over a log fire, ring handles, runes round its belly; the brew boils
    over the rim in the second colour, with a ladle and a bony hand."""
    h = CB_Z
    prof = smooth([(4.6, 3.0), (7.8, 5.2), (9.3, 8.6), (8.9, 11.6), (7.9, 13.2)], 6)
    m = [rev_z([(0, 3.0)] + prof + [(8.9, 14.2), (9.1, 14.6), (9.1, h), (0, h)], 72), rev_z([(0, 0), (8.6, 0), (8.6, 0.7), (5.6, 1.0), (4.0, 3.2), (0, 3.2)], 48)]
    for k in range(3):
        a = 30 + 120 * k
        m.append(chain([(*polar(8.0, a), 6.2, 1.5), (*polar(8.4, a), 3.0, 1.15), (*polar(9.0, a), 0.6, 1.3)], 20) ^ box([-20, -20, 0], [20, 20, 20]))
    for k in range(9):                                                           # logs laid in, and tongues of flame between
        a = 40 * k + 8
        m.append(chain([(*polar(4.0, a), 3.0, 0.95), (*polar(9.4, a), 0.6, 0.95)], 12) ^ box([-20, -20, 0], [20, 20, 20]))
        m.append(M.batch_hull([M.sphere(0.8, 8).translate([*polar(6.6, a + 20), 0.8]), M.sphere(0.55, 8).translate([*polar(7.3, a + 16), 3.0]), M.sphere(0.2, 6).translate([*polar(8.6, a + 22), 5.6])]) ^ box([-20, -20, 0], [20, 20, 20]))
    shell = lambda e: rev_z([(0, 3.0)] + [(r + e, z) for r, z in prof] + [(0, 13.2)], 72)
    for k in range(10):
        g = [stroke([(-0.7, -1.4), (-0.7, 1.4), (0.8, 0.4), (-0.7, -0.3)], 0.45), circle((0, 0), 1.2, 24) - circle((0, 0), 0.75, 20) + circle((0, 0), 0.32, 10), stroke([(0, -1.4), (0, 1.4)], 0.45) + stroke([(-1.0, 1.0), (0, 0.1), (1.0, 1.0)], 0.45), star(1.4) - star(0.7),
             circle((0, 0), 1.3, 24) - circle((0.6, 0.2), 1.1, 24)][k % 5]
        m.append((shell(0.42) - shell(-0.4)) ^ along_x(g.translate((0, 9.0)), 0, 20).rotate([0, 0, 36 * k + 18]))
    for s in both:                                                               # ring handles held in lugs, flat to the belly
        m.append(M.batch_hull([ball(s * 8.6, 0, 11.6, 1.0, 14), ball(s * 9.9, 0, 12.6, 0.8, 14)]))
        ring = along_x(circle((0, 10.4), 2.5, 32) - circle((0, 10.4), 1.6, 28), *sorted((s * 9.1, s * 10.1)))
        m += [ring, M.hull_points([(s * x, y, q) for y in (-1.7, 1.7) for x, q in ((7.6, 5.4), (8.7, 8.6), (10.1, 8.6), (10.1, 8.0))])]
    # the brew
    z = h - 0.02
    m.append(M.sphere(1.0, 60).scale([8.4, 8.4, 2.0]).translate([0, 0, z]) ^ box([-20, -20, z], [20, 20, 40]))
    rng = np.random.default_rng(13)
    for _ in range(26):
        a, r, q = rng.uniform(0, 360), 7.6 * math.sqrt(rng.uniform(0.02, 1)), rng.uniform(0.6, 1.55)
        zz = z + 2.0 * math.sqrt(max(0, 1 - (r / 8.4) ** 2)) + 0.1 * q
        m.append(ball(*polar(r, a), zz, q, 18) ^ box([-20, -20, z], [20, 20, 40]))
    for a in (250, 285, 40, 160):                                                # runs over the lip
        m.append(M.batch_hull([M.sphere(1.0, 12).translate([*polar(7.4, a), z + 0.6]), M.sphere(0.9, 12).translate([*polar(8.8, a), z + 0.5])]) ^ box([-20, -20, z], [20, 20, 40]))
    m += [chain([(-3.2, 1.0, z + 1.0, 0.75), (-6.4, 2.2, z + 6.2, 0.68), (-8.0, 2.8, z + 9.0, 0.68)], 14), ball(-8.2, 2.9, z + 9.5, 0.95, 16)]
    hx, hy = 3.4, -1.8                                                           # the hand
    m += [chain([(hx, hy, z + 1.0, 0.85), (hx + 0.2, hy, z + 5.0, 0.72)], 12), chain([(hx + 0.75, hy + 0.2, z + 1.0, 0.5), (hx + 0.6, hy + 0.1, z + 5.0, 0.45)], 10), M.batch_hull([ball(hx - 0.7, hy, z + 6.0, 0.55, 12), ball(hx + 1.1, hy, z + 6.0, 0.55, 12), ball(hx + 0.2, hy, z + 5.0, 0.6, 12), ball(hx + 0.2, hy, z + 7.3, 0.6, 12)])]
    for j, (dx, top) in enumerate(((-1.5, 9.8), (-0.5, 10.8), (0.6, 10.9), (1.6, 10.2))):
        P = [(hx + 0.2 + 0.55 * dx, hy, z + 7.0, 0.42), (hx + 0.2 + 0.95 * dx, hy, z + 8.7, 0.46), (hx + 0.2 + 1.0 * dx, hy - 0.5, z + top, 0.36)]
        m += [chain(P, 10), ball(*P[1][:3], 0.55, 10)]
    m.append(chain([(hx - 0.8, hy, z + 6.0, 0.42), (hx - 1.9, hy - 0.2, z + 7.4, 0.42), (hx - 2.2, hy - 0.5, z + 8.6, 0.34)], 10))
    return union(m)


def _coffin_cs(e=0.0, L=27.0, a=6.4, b=3.6, c=3.0):
    """The six-sided coffin's plan, shoulders toward +x."""
    return poly([(-L / 2, -c), (L / 2 - 8.0, -a), (L / 2, -b), (L / 2, b), (L / 2 - 8.0, a), (-L / 2, c)]).offset(e, JoinType.Miter)


@solid
def coffin():
    """The coffin and its lid on one skid: plank sides with corner irons and swing handles, open for its tenant; the lid
    beside it with a raised cross, nails and a name plate."""
    z = 1.6
    m = [_plank_skid(31.0, 27.5, z, plank=2.58, fork=False)]
    o = _coffin_cs()
    y1, y2 = -6.3, 7.0
    side = ext_z(o, z - 0.01, z + 7.2) + ext_z(o.offset(0.45, JoinType.Miter), z - 0.01, z + 1.1) + M.batch_hull([ext_z(o, z + 6.0, z + 6.01), ext_z(o.offset(0.5, JoinType.Miter), z + 6.6, z + 7.2)])
    side -= ext_z(o.offset(-1.0, JoinType.Miter), z + 3.4, 30)
    seams = union([ext_z(o.offset(1, JoinType.Miter) - o.offset(-0.2, JoinType.Miter), q, q + 0.2) for q in (z + 2.6, z + 4.2)])
    side -= seams
    m.append(side.translate([0, y1, 0]))
    for s in both:                                                               # handles, two a side
        for x in (-7.0, 1.0):
            t = (x + 13.5) / 19.0
            y = s * (3.0 + 3.4 * t)
            ang = s * math.degrees(math.atan(3.4 / 19.0))
            hnd = along_y(cs_union([circle((-1.5, 4.6), 0.6, 14), circle((1.5, 4.6), 0.6, 14), stroke([(-1.5, 4.5), (-1.2, 3.4), (1.2, 3.4), (1.5, 4.5)], 0.6)]).translate((0, z)), -0.05, 0.6)
            hnd = hnd if s > 0 else hnd.mirror([0, 1, 0])
            m.append(hnd.rotate([0, 0, ang]).translate([x, y + y1, 0]))
    lid = M.batch_hull([ext_z(o.offset(0.5, JoinType.Miter), z - 0.01, z + 1.0), ext_z(o.offset(-0.9, JoinType.Miter), z + 2.2, z + 2.21)])
    top = [lid, ext_z(stroke([(-9.5, 0), (8.6, 0)], 1.4) + stroke([(3.6, -3.4), (3.6, 3.4)], 1.4), z + 2.1, z + 3.0)]
    top += [ext_z(rrect(-7.4, -1.6, -2.4, 1.6, 0.3), z + 2.1, z + 3.1), ext_z(text_cs("RIP", 1.7, font="serif", grow=0.12).translate((-4.9, -0.85)), z + 3.0, z + 3.5)]
    top += [bolt_z(*p, z + 0.95, 0.42, 0.75) for p in ((-12.4, 2.3), (-12.4, -2.3), (5.2, 5.6), (5.2, -5.6), (12.6, 2.9), (12.6, -2.9), (-4, 4.0), (-4, -4.0))]
    m.append(union(top).rotate([0, 0, 4]).translate([0.3, y2 + 0.4, 0]))
    return union(m)


@solid
def skeleton():
    """The tenant, lying on his tufted cushion with his arms crossed: he prints flat and drops into the coffin."""
    o = _coffin_cs(-1.12)
    m = [ext_z(o, 0, 1.0)]
    m.append(ext_z(o.offset(-0.1, JoinType.Miter), 0.9, SK_Z) - union([ext_z(stroke([(-20 + 3 * k, -10), (0 + 3 * k, 10)], 0.3), SK_Z - 0.3, 9) + ext_z(stroke([(-20 + 3 * k, 10), (0 + 3 * k, -10)], 0.3), SK_Z - 0.3, 9) for k in range(-2, 12)]))
    z = SK_Z - 0.02
    low = lambda pts, seg=12: union([chain(pts, seg), chain([(x, y, z + 0.1, r * 0.9) for x, y, _, r in pts], seg)]) ^ box([-20, -20, z], [20, 20, 20])
    m += [egg(9.2, 0, z + 1.7, 2.0, 1.8, 1.7, 30) ^ box([-20, -20, z], [20, 20, 20]), low([(7.4, 0, z + 1.2, 1.25), (6.8, 0, z + 1.1, 1.05)], 18)]
    sk = union(m[-2:]) - union([ball(9.0, s * 0.8, z + 3.0, 0.62, 14) for s in both] + [ball(7.95, 0, z + 2.8, 0.36, 10)] + [box([6.75, y - 0.1, z + 1.9], [7.25, y + 0.1, 9]) for y in (-0.7, -0.35, 0, 0.35, 0.7)])
    m = m[:-2] + [sk]
    m += [low([(x, 0, z + 0.6, 0.62), (x + 0.3, 0, z + 0.6, 0.62)]) for x in np.arange(-2.4, 5.9, 0.95)] + [low([(-2.8, 0, z + 0.5, 0.45), (6.0, 0, z + 0.5, 0.45)])]
    for k in range(6):                                                           # ribs
        x, w = 4.4 - 0.98 * k, (2.0, 2.5, 2.7, 2.65, 2.4, 2.0)[k]
        for s in both:
            m.append(low([(x + 0.2, s * 0.2, z + 1.3, 0.36), (x - 0.1, s * w * 0.6, z + 1.35, 0.36), (x - 0.5, s * w, z + 0.4, 0.36)], 10))
    m += [low([(4.9, 0, z + 1.5, 0.5), (1.0, 0, z + 1.5, 0.42)])]
    for s in both:
        m += [low([(5.4, 0, z + 0.9, 0.42), (5.2, s * 3.1, z + 0.8, 0.6)]), low([(5.1, s * 3.2, z + 0.6, 0.6), (1.4, s * 3.7, z + 0.5, 0.5)]), low([(1.4, s * 3.6, z + 0.7, 0.55), (2.6, -s * 0.6, z + 1.35 + 0.3 * s, 0.45)])]
        m += [low([(2.6, -s * 0.6, z + 1.35 + 0.3 * s, 0.45), (3.0 + 0.5 * j, -s * 1.9, z + 1.2 + 0.25 * s, 0.32)], 8) for j in (-1, 0, 1)]
        m += [low([(-3.0, 0, z + 0.7, 0.8), (-3.4, s * 1.7, z + 0.9, 0.85), (-4.3, s * 1.2, z + 0.5, 0.6)], 14)]
        m += [low([(-3.9, s * 1.75, z + 0.7, 0.6), (-7.6, s * 1.35, z + 0.6, 0.48)]), low([(-7.6, s * 1.35, z + 0.65, 0.7), (-7.8, s * 1.35, z + 0.65, 0.7)]), low([(-7.9, s * 1.35, z + 0.5, 0.5), (-11.2, s * 1.1, z + 0.4, 0.42)]), low([(-11.3, s * 1.1, z + 0.5, 0.5), (-11.6, s * 1.4, z + 1.5, 0.42)])]
    return union(m)


@solid
def haunted_house():
    """A crooked haunted house 9 ft wide: every wall out of true, boarded windows, a sagging porch and a door like a mouth;
    a cellar hatch behind, then the witch's-hat roofs, all in patched shingles, with a bent chimney and a bat for a weathervane."""
    h = HH_Z
    tilt = lambda x, y, z: (x * (1 + 0.012 * z) + 0.05 * z, y * (1 + 0.010 * z), z)
    bx = lambda x0, x1, y0, y1, z0, z1, k=1.0: M.hull_points([tilt(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    m = [ext_z(rrect(-13.0, -11.0, 13.4, 10.0, 1.2), 0, 1.0)]
    rng = np.random.default_rng(31)
    core = [bx(-9.0, 5.0, -6.0, 7.0, 0.9, h - 1.0), bx(3.4, 11.4, -8.4, 0.4, 0.9, h - 1.0)]

    def boards(x0, x1, y0, y1):
        out, z = [], 1.2
        while z < h - 2.2:
            t = rng.uniform(0.9, 1.25)
            d = [rng.uniform(-0.12, 0.12) for _ in range(4)]
            pts = []
            for i, (sx, sy) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                x, y = (x0, x1)[sx], (y0, y1)[sy]
                ox, oy = (-1, 1)[sx], (-1, 1)[sy]
                for e, q in ((0.0, z + d[i] - 0.3), (0.32, z + d[i]), (0.32, z + d[i] + 0.12), (0.0, z + t + d[i])):
                    a = tilt(x, y, q)
                    pts.append((a[0] + ox * e, a[1] + oy * e, a[2]))
            out.append(M.hull_points(pts))
            z += t
        return out
    core += boards(-9.0, 5.0, -6.0, 7.0) + boards(3.4, 11.4, -8.4, 0.4)
    house = union(core)

    def window(cx, z0, w, ht, y, lean, boarded):
        T = lambda cs: along_y(cs.rotate(lean).translate((cx, z0)), y - 0.0, y + 9)
        o = CS([np.array([(-w / 2, 0), (w / 2, 0), (w / 2, ht * 0.62)] + [polar(w / 2, a, (0, ht * 0.62)) for a in range(20, 161, 20)] + [(-w / 2, ht * 0.62)])])
        fr = o.offset(0.6, JoinType.Miter) - o
        yy = y * (1 + 0.010 * (z0 + ht / 2))
        put = lambda cs, d0, d1: along_y(cs.rotate(lean).translate((cx, z0)), yy - d1, yy - d0)
        add = [put(fr, -0.6, 0.8), put(CS.square((w + 1.8, 0.7)).translate((-w / 2 - 0.9, -1.1)), -0.6, 1.05), put(cs_union([CS.square((0.42, ht)).translate((-0.21, 0)), CS.square((w, 0.42)).translate((-w / 2, ht * 0.45))]) ^ o, -0.7, 0.35)]
        if boarded:
            add += [put(CS.square((w + 2.0, 0.95)).translate((-w / 2 - 1.0, -0.47)).rotate(b).translate((0, ht * q)), -0.6, 1.25) for b, q in ((14, 0.3), (-11, 0.68))]
        return put(o, -0.75, 3), add
    W = [window(-5.6, 9.4, 2.6, 4.0, -6.0, 5, True), window(-0.4, 9.6, 2.6, 4.0, -6.0, -6, False), window(7.9, 9.2, 3.0, 4.6, -8.4, 7, False), window(7.6, 3.0, 2.8, 3.8, -8.4, -5, True)]
    B = [window(5.4, 9.3, 2.6, 4.0, -7.0, -6, True), window(-0.8, 9.6, 2.6, 4.0, -7.0, 5, False), window(-1.2, 3.0, 2.8, 3.8, -7.0, -4, True), window(-8.4, 9.2, 2.8, 4.2, -0.4, 5, False)]       # the back's
    W += [(q[0].rotate([0, 0, 180]), [v.rotate([0, 0, 180]) for v in q[1]]) for q in B]
    house -= union([q[0] for q in W])
    m.append(house)
    for q in W:
        m += q[1]
    yy = -6.0 * 1.04
    door = CS([np.array([(-1.6, 0), (1.6, 0), (1.7, 3.6)] + [polar(1.65, a, (0, 3.6)) for a in range(20, 161, 20)] + [(-1.7, 3.6)])])
    m += [along_y((door.offset(0.7, JoinType.Miter) - door).rotate(3).translate((-3.4, 1.9)), yy - 0.95, yy + 0.6), along_y((door - cs_union([CS.square((0.26, 6)).translate((x, 0)) for x in (-0.85, 0, 0.75)])).rotate(3).translate((-3.4, 1.9)), yy - 0.45, yy + 0.6), ball(-2.4, yy - 0.6, 4.1, 0.38, 10)]
    m += [box([-7.4, -10.2, 0.9], [0.8, yy + 0.2, 1.9]), box([-5.6, -10.9, 0.9], [-1.0, -10.0, 1.45])]                      # porch floor and step
    por = M.hull_points([(x, y, z) for x in (-7.8, 1.0) for y, z in ((yy + 0.3, 7.2), (-10.0, 7.6), (-10.0, 8.1), (yy + 0.3, 9.0))])
    m.append(por.translate([0, 0, 0]))
    for x, b in ((-7.0, 0.35), (0.3, -0.3)):
        m.append(chain([(x, -9.4, 1.8, 0.7), (x + b, -9.4, 4.6, 0.62), (x, -9.4, 7.8, 0.75)], 14))
        m += [along_y(poly([(x, 5.7), (x, 7.7), (x + t * 2.0, 7.7)] if t > 0 else [(x, 5.7), (x + t * 2.0, 7.7), (x, 7.7)]), -9.7, -9.1) for t in ((1,) if x < -3 else (-1,))]
        m.append(along_x(poly([(-9.0, 5.7), (-9.0, 7.7), (yy + 0.1, 7.7), (yy + 0.1, 5.9)]), x - 0.35, x + 0.35))
    # the cellar hatch at the back: two sloping doors with strap hinges and a ring
    hatch = lambda x0, x1, e: M.hull_points([(x, y, z) for x in (x0, x1) for y, z in ((6.9, 0.9), (9.6 + e, 0.9), (9.6 + e, 1.5 + e), (6.9, 4.9 + 1.4 * e))])
    m += [hatch(-7.9, -3.0, 0.0)] + [hatch(x - 1.05, x + 1.05, 0.3) for x in (-6.6, -4.3)] + [hatch(x - 0.85, x + 0.85, 0.5) ^ box([-20, y, 0], [20, y + 0.5, 9]) for x in (-6.6, -4.3) for y in (7.7, 8.9)] + [ball(x, 8.55, 3.2, 0.42, 10) for x in (-5.8, -5.1)]
    # eaves, flaring out to the colour change
    T = lambda x0, x1, y0, y1, e, z: [tilt(x, y, h)[:1] + (tilt(x, y, h)[1],) + (z,) for x in (x0 - e, x1 + e) for y in (y0 - e, y1 + e)]
    for x0, x1, y0, y1 in ((-9.0, 5.0, -6.0, 7.0), (3.4, 11.4, -8.4, 0.4)):
        m.append(M.hull_points(T(x0, x1, y0, y1, 0.0, h - 2.4) + T(x0, x1, y0, y1, 1.5, h - 0.8) + T(x0, x1, y0, y1, 1.5, h)))

    def hat(x0, x1, y0, y1, top, tip, n):
        """A bent, concave witch's-hat roof in n courses of patched shingles."""
        out = []
        P = T(x0, x1, y0, y1, 1.5, h)
        cx, cy = sum(p[0] for p in P) / 4, sum(p[1] for p in P) / 4
        hx, hy = max(p[0] for p in P) - cx, max(p[1] for p in P) - cy

        def ring(t):
            k = (1 - t) ** 1.65 * 0.93 + 0.07 * (1 - t) + 0.02
            bend = tip * t ** 2.2
            return cx + bend, cy, hx * k, hy * k, h - 0.02 + (top - h) * t
        for i in range(n):
            a, b = ring(i / n), ring((i + 1) / n)
            e = 0.3
            lo = [(a[0] + sx * (a[2] + (e if i else 0)), a[1] + sy * (a[3] + (e if i else 0)), a[4] + (0.12 if i else 0)) for sx in both for sy in both]
            base = [(a[0] + sx * a[2], a[1] + sy * a[3], a[4] - (0.35 if i else 0)) for sx in both for sy in both]
            hi = [(b[0] + sx * b[2], b[1] + sy * b[3], b[4] + 0.05) for sx in both for sy in both]
            c = M.hull_points(lo + base + hi)
            # slots between the shingles
            if a[2] > 1.4:
                sl = []
                for x in np.arange(-a[2], a[2], 1.35) + (0.6 if i % 2 else 0):
                    x += rng.uniform(-0.2, 0.2)
                    sl += [box([a[0] + x, a[1] + sy * a[3] - 1.0, a[4] - 1], [a[0] + x + 0.22, a[1] + sy * a[3] + 1.0, a[4] + (b[4] - a[4]) * 0.8]) for sy in both]
                for y in np.arange(-a[3], a[3], 1.35) + (0.6 if i % 2 else 0):
                    y += rng.uniform(-0.2, 0.2)
                    sl += [box([a[0] + sx * a[2] - 1.0, a[1] + y, a[4] - 1], [a[0] + sx * a[2] + 1.0, a[1] + y + 0.22, a[4] + (b[4] - a[4]) * 0.8]) for sx in both]
                inner = M.hull_points([(a[0] + sx * (a[2] - 0.12), a[1] + sy * (a[3] - 0.12), a[4] - 1) for sx in both for sy in both] + [(b[0] + sx * (b[2] - 0.12), b[1] + sy * (b[3] - 0.12), b[4] + 0.05) for sx in both for sy in both])
                c -= union(sl) - inner
            out.append(c)
        return out, ring(1.0)
    r1, t1 = hat(-9.0, 5.0, -6.0, 7.0, h + 13.5, -1.6, 12)
    r2, t2 = hat(3.4, 11.4, -8.4, 0.4, h + 19.5, 2.4, 16)
    m += r1 + r2
    m += [chain([(t2[0], t2[1], t2[4] - 0.6, 0.6), (t2[0] + 0.1, t2[1], t2[4] + 1.6, 0.5)], 12)]
    bat = cs_union([circle((0, 0), 0.75, 16), poly([(-0.6, 0.4), (-0.35, 1.3), (0, 0.7), (0.35, 1.3), (0.6, 0.4)])] + [poly([(0, 0.55), (s * 1.0, 1.1), (s * 1.6, 2.6), (s * 3.6, 2.6), (s * 2.5, 1.95), (s * 2.25, 1.2), (s * 1.45, 0.95), (s * 1.1, 0.2), (0, -0.7)][::(-1 if s > 0 else 1)]) for s in both])
    m.append(along_y(bat, -0.4, 0.4).translate([t2[0] + 0.1, t2[1], t2[4] + 2.6]))
    m += [chain([(t1[0], t1[1], t1[4] - 0.6, 0.55), (t1[0], t1[1], t1[4] + 1.4, 0.4)], 10), ball(t1[0], t1[1], t1[4] + 1.8, 0.7, 14)]
    ch = [M.batch_hull([box([-7.4 + dx, 2.6, z], [-4.6 + dx, 5.4, z + 0.01]) for dx, z in q]) for q in (((0.0, h), (0.0, h + 5.0)), ((0.0, h + 5.0), (-0.9, h + 9.4)))]
    m += ch + [slabs9((-8.3, 2.6, -5.5, 5.4, 0.1, h + 8.6), (-8.9, 2.0, -4.9, 6.0, 0.1, h + 9.2), (-8.9, 2.0, -4.9, 6.0, 0.1, h + 10.0)), rev_z([(0, h + 9.9), (0.9, h + 9.9), (0.7, h + 11.8), (0, h + 11.8)], 18).translate([-6.9, 4.0, 0])]
    dor = poly([(-1.7, 1.2), (1.7, 1.2), (1.7, 5.0), (0.2, 8.0), (-1.7, 5.0)])                                             # a dormer with a round eye
    m.append((along_y(dor.translate((-2.4, h)), -7.3, 0) - along_y(circle((-2.4, h + 4.0), 1.0, 22), -9, -6.6)) + along_y(cs_union([circle((-2.4, h + 4.0), 1.5, 24) - circle((-2.4, h + 4.0), 1.0, 22), CS.square((0.42, 2.1)).translate((-2.61, h + 2.95)), CS.square((2.1, 0.42)).translate((-3.45, h + 3.79))]), -7.75, -6.0))
    m.append(along_y(stroke([(-4.6, h + 4.8), (-2.2, h + 8.4), (-0.2, h + 4.8)], 0.8), -7.9, -4))
    return union(m)


@solid
def grave_gate():
    """The cemetery's stone gateposts on their sill, urns on their caps and gargoyle brackets, slotted for the iron gates,
    with three old headstones in the grass."""
    m = [ext_z(rrect(-15.0, -7.0, 15.0, 7.0, 0.6), 0, 1.2), box([-13.6, 0.4, 1.1], [13.6, 5.4, 2.2])]
    y = 2.9
    for s in both:
        cx = s * 11.0
        q = [slabs9((cx - 2.6, y - 2.6, cx + 2.6, y + 2.6, 0.2, 1.1), (cx - 2.6, y - 2.6, cx + 2.6, y + 2.6, 0.2, 3.4), (cx - 2.1, y - 2.1, cx + 2.1, y + 2.1, 0.2, 4.0)), box([cx - 2.1, y - 2.1, 3.9], [cx + 2.1, y + 2.1, 17.0])]
        body = union(q) - union([box([cx - 9, y - 9, z], [cx + 9, y + 9, z + 0.24]) - box([cx - 1.88, y - 1.88, 0], [cx + 1.88, y + 1.88, 99]) for z in np.arange(5.4, 16.6, 1.75)])
        q = [body, slabs9((cx - 2.1, y - 2.1, cx + 2.1, y + 2.1, 0.2, 16.0), (cx - 3.0, y - 3.0, cx + 3.0, y + 3.0, 0.2, 17.0), (cx - 3.0, y - 3.0, cx + 3.0, y + 3.0, 0.2, 17.8), (cx - 1.4, y - 1.4, cx + 1.4, y + 1.4, 0.2, 19.0))]
        q.append(rev_z([(0, 18.6), (1.3, 18.6), (0.8, 19.6), (0.8, 20.0), (1.9, 21.4), (2.1, 22.4), (1.9, 22.8), (2.2, 23.1), (2.2, 23.5), (1.3, 24.0), (0.5, 25.4), (0, 25.6)], 32).translate([cx, y, 0]))
        sk = [egg(cx, y - 2.1, 12.4, 1.25, 1.0, 1.35, 22), chain([(cx, y - 2.2, 11.2, 0.75), (cx, y - 1.6, 10.2, 0.5)], 14)]            # a skull on each post
        q.append(union(sk) - union([ball(cx + t * 0.55, y - 3.0, 12.4, 0.42, 12) for t in both] + [ball(cx, y - 3.0, 11.65, 0.26, 8)]))
        m.append(union(q) - box([min(s * 7.9, s * 9.6), y - 0.62, 2.9 - 1.1], [max(s * 7.9, s * 9.6), y + 0.62, 40]))
    m.append(box([-9.0, y - 0.2, 0.5], [9.0, y + 0.2, 1.9]))
    m = [union(m) - box([-9.6, y - 0.62, 1.8], [9.6, y + 0.62, 4])]
    for x, w, ht, k, lean in ((-7.6, 4.6, 7.4, 0, 5), (0.3, 4.2, 6.4, 1, -4), (7.8, 4.4, 8.2, 2, 3)):
        top = CS.square((w, ht - w / 2)).translate((-w / 2, 0)) + circle((0, ht - w / 2), w / 2, 36) if k == 0 else poly([(-w / 2, 0), (w / 2, 0), (w / 2, ht - 1.6), (w / 4, ht - 0.6), (0, ht), (-w / 4, ht - 0.6), (-w / 2, ht - 1.6)]) if k == 1 else cs_union([CS.square((1.5, ht)).translate((-0.75, 0)), CS.square((w, 1.5)).translate((-w / 2, ht - 3.4)), circle((0, ht - 2.65), 1.8, 30) - circle((0, ht - 2.65), 1.05, 24), poly([(-w / 2, 0), (w / 2, 0), (1.2, 2.0), (-1.2, 2.0)])])
        st = along_y(top, -0.75, 0.75)
        if k == 0:
            st += along_y(text_cs("RIP", 1.45, font="serif", grow=0.1).translate((0, 3.6)) + stroke([(-1.4, 2.8), (1.4, 2.8)], 0.42), -1.1, -0.7)
        if k == 1:
            st += along_y(text_cs("BOO", 1.2, font="serif", grow=0.1).translate((0, 2.9)), -1.1, -0.7)
        if k == 2:
            st += box([-w / 2 - 0.3, -1.2, 0], [w / 2 + 0.3, 1.2, 0.7])
        m += [st.rotate([0, lean, 0]).translate([x, -3.6, 1.0]) ^ box([-20, -20, 1.0], [20, 20, 40]), M.sphere(1.0, 24).scale([w * 0.62, 1.9, 0.8]).translate([x, -3.8, 1.2]) ^ box([-20, -20, 1.0], [20, 20, 40])]
    rng = np.random.default_rng(5)
    for _ in range(26):
        x, yy, a = rng.uniform(-14, 14), rng.uniform(-6.3, -1.0), rng.uniform(0, 360)
        m += [chain([(x, yy, 1.0, 0.42), (x + 0.5 * math.cos(a + t), yy + 0.5 * math.sin(a + t), 2.1, 0.18)], 6) for t in (0, 2.1, 4.2)]
    return union(m) ^ box([-15.0, -7.0, 0], [15.0, 7.0, 40])


@solid
def iron_gate():
    """The gates and their arch in one iron panel, printed flat: spear bars, scrolls, spider's webs in the corners and a
    bat over the arch. It stands in the slots between the posts."""
    w = 9.45
    top = lambda x: 15.0 + 4.2 * math.sqrt(max(0, 1 - (x / 9.45) ** 2)) - 1.6
    cs = [CS.square((2 * w, 1.3)).translate((-w, 0)), CS.square((1.1, 16.4)).translate((-w, 0)), CS.square((1.1, 16.4)).translate((w - 1.1, 0)), CS.square((0.9, 15)).translate((-1.05, 0)), CS.square((0.9, 15)).translate((0.15, 0)), CS.square((1.2, 0.8)).translate((-0.6, 7.6)),
          CS.square((2 * w, 0.8)).translate((-w, 5.6)), CS.square((2 * w, 0.8)).translate((-w, 11.6))]
    cs += [CS.square((0.62, top(x) - 2.2)).translate((x - 0.31, 0)) for x in (-7.2, -5.9, -4.6, -3.3, -2.1, 2.1, 3.3, 4.6, 5.9, 7.2)]
    cs += [poly([(x - 0.62, top(x) - 2.6), (x + 0.62, top(x) - 2.6), (x, top(x) - 0.7)]) for x in (-7.2, -5.9, -4.6, -3.3, -2.1, 2.1, 3.3, 4.6, 5.9, 7.2)]
    arch = [(x, 16.2 + 4.0 * math.sqrt(max(0, 1 - (x / 9.0) ** 2))) for x in np.linspace(-9.0, 9.0, 41)]
    cs += [stroke(arch, 0.95), stroke([(x, z - 2.4) for x, z in arch if abs(x) < 8.7], 0.75)] + [stroke([(x, z - 2.4), (x, z)], 0.55) for x, z in arch[4:-4:4]]
    cs += [circle((s * x, 8.6), 1.25, 22) - circle((s * x, 8.6), 0.65, 18) for s in both for x in (2.7, 5.25, 7.4)] + [circle((s * x, 3.4), 1.25, 22) - circle((s * x, 3.4), 0.65, 18) for s in both for x in (2.7, 5.25, 7.4)]
    for s in both:                                                               # webs in the bottom corners
        o = (s * 8.4, 11.6)
        cs += [stroke([o, (o[0] - s * 5.0 * math.cos(math.radians(a)), o[1] - 5.0 * math.sin(math.radians(a)))], 0.45) for a in (18, 45, 72)]
        cs += [stroke([(o[0] - s * r * math.cos(math.radians(a)), o[1] - r * math.sin(math.radians(a))) for a in (0, 18, 45, 72, 90)], 0.45) for r in (2.0, 3.6)]
    bat = cs_union([circle((0, 0), 0.95, 18), poly([(-0.75, 0.5), (-0.45, 1.6), (0, 0.9), (0.45, 1.6), (0.75, 0.5)])] + [poly([(0, 0.7), (s * 2.0, 1.9), (s * 4.2, 1.3), (s * 3.5, 0.4), (s * 2.6, 0.7), (s * 2.0, -0.3), (s * 1.1, 0.05), (0, -0.9)][::(-1 if s > 0 else 1)]) for s in both]).translate((0, 21.2))
    flat = cs_union(cs)
    return union([ext_z(flat, 0, 1.0), ext_z(bat, 0, 1.4), ext_z(cs_union([stroke(arch, 0.5), CS.square((2 * w, 0.42)).translate((-w, 0.44)), CS.square((2 * w - 1, 0.4)).translate((-w + 0.5, 5.8)), CS.square((2 * w - 1, 0.4)).translate((-w + 0.5, 11.8))]) ^ CS.square((15.8, 60)).translate((-7.9, -9)), 0.9, 1.4), M.cylinder(0.5, 0.8, 0.6, 16).translate([-0.6, 8.0, 0.95]), M.cylinder(0.5, 0.8, 0.6, 16).translate([0.6, 8.0, 0.95])])


def scene_halloween():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 18.0
    _place(s, jack_o_lantern(), "Pumpkin Orange", (JL_Z, "Black"), x + 14.0, zd)
    x += 28.0 + 3.0
    _place(s, cauldron(), "Black", (CB_Z, "Bright Green"), x + 10.2, zd)
    x += 20.4 + 4.0
    _place(s, haunted_house(), "Titan Gray", (HH_Z, "Purple"), x + 13.4, zd)
    x += 27.0 + 4.0
    _place(s, coffin(), "Black Walnut", None, x + 15.5, zd)
    F_put(s, skeleton(), "Purple", (SK_Z, "Bone White"), x + 15.5, -6.3, zd + 1.6 + 3.4 + 0.02)
    x += 31.0 + 4.0
    _place(s, grave_gate(), "Light Gray", None, x + 15.0, zd)
    F._put(s, "Black", iron_gate().rotate([90, 0, 0]).translate([x + 15.0, 2.9 + 0.55, zd + 1.82]))
    return s


def F_put(s, m, a, ch, x, y, z):
    """Lay a two-colour piece in place without its foot seat."""
    F._put(s, a, (m ^ box([-50, -50, -1], [50, 50, ch[0]])).translate([x, y, z]))
    F._put(s, ch[1], (m ^ box([-50, -50, ch[0]], [50, 50, 90])).translate([x, y, z]))


SCENES = {"toys": scene_toys, "halloween": scene_halloween}
