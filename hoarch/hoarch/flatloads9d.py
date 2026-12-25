"""Flatcar loads: the attractions batch, continued (LOADS_ATTRACTIONS.md): a town's monument and fountain, and a museum's
Egyptian gallery. Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Original designs:
no real monument, person or museum piece is copied."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, polar
from .flatloads7 import smooth
from .flatloads8 import chain, stroke, volute
from .flatloads9 import loft_x
from .locoengine import bolt_z, ext_z, rrect
from .storybook import peel_foot
from .storefront import text_cs

ball = lambda x, y, z, r, seg=20: M.sphere(r, seg).translate([x, y, z])
both = (-1, 1)


def slabs(*rows):
    """The hull of rounded plates: (x0, y0, x1, y1, r, z) each."""
    return M.batch_hull([ext_z(rrect(a, b, c, d, r), z, z + 0.01) for a, b, c, d, r, z in rows])


def ybox(s, x0, x1, y0, y1, z0, z1):
    a, b = sorted((s * y0, s * y1))
    return box([x0, a, z0], [x1, b, z1])


# ================================================================== 1. the town monument and fountain
MN_H = 2.4
MN_IN = 0.5                  # how deep the stone and bronze sit in their skids
LI_Z = 2.4


@solid
def horseman():
    """The bronze: a rider of the 1880s on a walking horse, hat lifted, on his own bronze plate. 10 ft 6 in to the hat."""
    z = 1.2
    m = [slabs((-12.6, -4.6, 12.6, 4.6, 1.0, 0.0), (-12.6, -4.6, 12.6, 4.6, 1.0, 0.8), (-12.2, -4.2, 12.2, 4.2, 1.0, z))]
    B = [(-5.6, 0, 16.4, 3.55), (-2.0, 0, 16.0, 3.35), (2.0, 0, 16.0, 3.4), (5.4, 0, 16.9, 3.5)]
    grow = lambda e: chain([(x, y, q, r + e) for x, y, q, r in B], 44)
    m.append(grow(0.0))
    for s, top, knee, fet, hoof in (                                              # the four legs, walking
            (1, (6.0, 1.7, 14.9, 2.1), (8.9, 1.9, 8.6, 1.25), (9.0, 1.9, 3.9, 0.95), (9.6, 1.9, 2.2, 1.2)),
            (-1, (5.2, 1.7, 14.9, 2.1), (4.6, 1.9, 8.4, 1.25), (3.6, 1.9, 3.8, 0.95), (3.9, 1.9, 2.2, 1.2)),
            (1, (-6.0, 1.6, 15.2, 2.9), (-8.0, 1.9, 8.8, 1.4), (-9.3, 1.9, 4.0, 1.0), (-8.8, 1.9, 2.2, 1.2)),
            (-1, (-5.8, 1.6, 15.2, 2.9), (-5.2, 1.9, 8.8, 1.4), (-5.4, 1.9, 4.0, 1.0), (-4.7, 1.9, 2.2, 1.2))):
        m.append(chain([(x, s * y, q, r) for x, y, q, r in (top, knee, fet, hoof)], 24))
        m.append(rev_z([(0, z - 0.02), (1.5, z - 0.02), (1.2, z + 1.3), (0, z + 1.3)], 24).translate([hoof[0], s * 1.9, 0]))
    # a stump and ferns under the belly, as the founders cast them
    m.append(chain([(-0.2, 0, z, 2.6), (0.0, 0, 5.0, 1.7), (0.1, 0, 10.4, 1.5), (0.2, 0, 13.4, 2.2)], 18))
    for k in range(9):
        a = 40 * k
        m.append(chain([(*polar(1.4, a), z + 0.3, 0.6), (*polar(2.4, a), z + 2.0, 0.45), (*polar(3.0, a + 6), z + 3.0, 0.2)], 8))
        m.append(chain([(*polar(1.55, a + 20), 5.0, 0.3), (*polar(1.45, a + 28), 11.0, 0.24)], 6))
    # neck, head carried up, mane, tail
    m.append(chain([(5.4, 0, 18.4, 3.45), (7.4, 0, 21.4, 2.95), (8.5, 0, 24.2, 2.5), (8.9, 0, 26.6, 2.0)], 36))
    m.append(chain([(9.3, 0, 26.7, 1.95), (10.9, 0, 26.5, 1.8), (13.2, 0, 26.9, 1.25), (14.4, 0, 27.0, 1.15)], 30))
    m.append(chain([(9.8, 0, 24.6, 1.6), (12.0, 0, 26.0, 1.2)], 22))
    for s in both:
        m += [ball(10.6, s * 0.7, 26.2, 1.45), ball(15.2, s * 0.6, 27.5, 0.32, 10), ball(11.8, s * 1.35, 27.5, 0.36, 12)]
        m.append(chain([(8.9, s * 0.95, 28.0, 0.7), (8.6, s * 1.1, 30.3, 0.2)], 12))
        for k in range(8):
            t = k / 7.0
            x, q = 4.2 + 3.9 * t, 21.2 + 6.4 * t
            m.append(chain([(x - 0.4, 0, q + 0.6, 0.85), (x - 0.4, s * 1.5, q - 0.2, 0.62), (x - 0.1, s * (2.95 - 0.8 * t), q - 1.9, 0.5), (x + 0.5, s * (3.0 - 0.8 * t), q - 3.2, 0.26)], 12))
        m.append(chain([(14.0, s * 1.05, 26.9, 0.26), (10.8, s * 2.0, 25.6, 0.28), (7.6, s * 2.85, 23.6, 0.28), (3.4, s * 1.4, 24.6, 0.28)], 8))      # reins
    m += [chain([(-8.6, 0, 18.0, 1.0), (-10.6 - 0.3 * j * j, 0.5 * j, 16.2, 1.2), (-11.4, 0.7 * j, 10.0, 1.05), (-10.9, 0.6 * j, 4.0, 0.8), (-10.8, 0.6 * j, 1.0, 0.7)], 16) for j in (-1, 0, 1)]
    # saddle cloth with its edge and star, girth, saddle
    m.append(grow(0.34) ^ along_y(poly([(-4.6, 99), (-4.9, 13.6), (-3.2, 12.9), (2.4, 14.4), (2.6, 99)]), -9, 9))
    edge = poly([(-4.6, 99), (-4.9, 13.6), (-3.2, 12.9), (2.4, 14.4), (2.6, 99)])
    m.append(grow(0.55) ^ along_y(edge - edge.offset(-0.45, JoinType.Miter), -9, 9))
    m.append(chain([(-2.6, 0, 19.8, 0.95), (-1.2, 0, 19.2, 1.3), (1.0, 0, 19.2, 1.2), (2.2, 0, 20.0, 0.7)], 22))
    # the rider: legs down the barrel, coat skirts, body, sash, epaulettes, head, whiskers, the hat lifted
    for s in both:
        m.append(chain([(-0.6, s * 1.0, 20.6, 1.6), (1.9, s * 3.0, 19.2, 1.45), (1.6, s * 3.75, 16.4, 1.1), (1.0, s * 3.45, 14.6, 0.9), (1.2, s * 2.3, 13.5, 0.5), (1.2, s * 0.9, 12.9, 0.5)], 22))
        m.append(chain([(1.0, s * 3.45, 14.6, 0.88), (2.7, s * 3.45, 15.1, 0.66)], 16))
        m.append(M.hull(union([ball(-0.8, s * 1.2, 21.4, 1.3), ball(-2.9, s * 2.4, 18.6, 0.8), ball(-0.6, s * 3.1, 17.8, 0.6)])))
        m.append(slabs((-1.1, s * 2.9 - 0.95, 0.9, s * 2.9 + 0.95, 0.8, 27.2), (-0.8, s * 2.9 - 0.7, 0.6, s * 2.9 + 0.7, 0.6, 27.8)))
    m.append(M.batch_hull([ball(-0.6, 0, 21.0, 2.0, 32), M.sphere(1.0, 32).scale([1.75, 2.0, 1.6]).translate([-0.5, 0, 23.0])]))
    m.append(M.batch_hull([M.sphere(1.0, 32).scale([1.75, 2.0, 1.6]).translate([-0.5, 0, 23.0]), M.sphere(1.0, 32).scale([1.7, 2.75, 1.3]).translate([-0.2, 0, 26.2])]))
    m += [ball(1.3 + 0.04 * k, 0.55 * s, 22.6 + 0.95 * k, 0.32, 10) for k in range(5) for s in both]
    m.append(rev_z([(0, 21.4), (2.05, 21.4), (2.15, 21.8), (2.05, 22.3), (0, 22.3)], 36).scale([0.95, 1.05, 1]).translate([-0.5, 0, 0]))
    m += [M.cylinder(1.2, 1.0, 0.9, 24).translate([-0.1, 0, 27.0]), M.sphere(1.0, 28).scale([1.4, 1.25, 1.6]).translate([0.1, 0, 29.4])]
    m += [chain([(1.1, 0, 28.6, 0.6), (0.9, 0, 27.6, 0.5)], 12), ball(1.55, 0, 29.4, 0.28, 10)] + [chain([(1.2, s * 0.1, 29.0, 0.26), (1.05, s * 0.9, 28.8, 0.22)], 8) for s in both]
    m += [M.sphere(1.0, 24).scale([1.45, 1.4, 1.2]).translate([-0.15, 0, 30.1])]
    m.append(chain([(-0.2, 2.6, 26.6, 1.05), (0.6, 3.4, 23.9, 0.92), (2.6, 2.2, 23.6, 0.8), (3.2, 1.6, 23.9, 0.75)], 20))                       # rein hand
    m.append(chain([(2.4, 2.4, 23.0, 0.5), (1.4, 1.5, 21.6, 0.5)], 10))
    m.append(chain([(-0.2, -2.6, 26.6, 1.05), (1.0, -4.2, 28.6, 0.95), (2.2, -5.0, 31.2, 0.8), (2.5, -5.1, 32.0, 0.78)], 20))                  # the lifted arm
    hat = [(0, 31.6), (0.9, 31.6), (2.15, 32.85), (2.15, 33.2), (1.35, 33.35), (1.25, 34.6), (0.9, 35.0), (0, 35.0)]
    m.append(rev_z(hat, 36).translate([2.6, -5.1, 0]))
    m.append(chain([(-2.4, 2.9, 20.6, 0.42), (-4.6, 3.4, 17.0, 0.4), (-5.4, 3.5, 15.4, 0.4)], 12))                                             # sabre on his hip
    return union(m) ^ box([-40, -40, 0.0], [40, 40, 60])


@solid
def pedestal():
    """The statue's granite pedestal: three steps, a battered die with raised panels and the dedication, laurel wreaths on
    the ends, a cove cornice; the bronze plate fits its top."""
    m = [box([-15.5, -8.0, 0], [15.5, 8.0, 1.5]), box([-14.6, -7.1, 1.49], [14.6, 7.1, 3.0]), box([-13.7, -6.2, 2.99], [13.7, 6.2, 4.4])]
    m.append(M.batch_hull([box([-13.0, -5.5, 4.39], [13.0, 5.5, 4.4]), box([-13.0, -5.5, 5.0], [13.0, 5.5, 5.01]), box([-12.2, -4.7, 5.9], [12.2, 4.7, 5.91])]))
    m.append(box([-12.0, -4.5, 5.0], [12.0, 4.5, 15.6]))
    for z0, a, z1, b in ((14.2, 0.0, 14.7, 0.5), (14.7, 0.5, 15.0, 0.5), (15.4, 0.4, 16.9, 1.9)):
        m.append(M.batch_hull([box([-12.0 - a, -4.5 - a, z0], [12.0 + a, 4.5 + a, z0 + 0.01]), box([-12.0 - b, -4.5 - b, z1], [12.0 + b, 4.5 + b, z1 + 0.01])]))
    m.append(box([-13.9, -6.4, 16.9], [13.9, 6.4, 17.9]))
    m.append(M.batch_hull([box([-13.9, -6.4, 17.89], [13.9, 6.4, 17.9]), box([-13.2, -5.7, 18.5], [13.2, 5.7, 18.51])]))
    body = union(m) - ext_z(rrect(-12.75, -4.75, 12.75, 4.75, 1.1), 18.0, 30)
    parts = [body]
    pan = rrect(-10.4, 6.9, 10.4, 13.4, 0.5)
    for s in both:
        y = s * 4.5
        fr = pan - pan.offset(-0.6, JoinType.Miter)
        parts.append(along_y(fr, *sorted((y - s * 0.02, y + s * 0.42))))
        words = cs_union([text_cs("TO THOSE", 1.75, font="roman", grow=0.08, track=0.3).translate((0, 10.6)), text_cs("WHO SERVED", 1.75, font="roman", grow=0.08, track=0.12).translate((0, 8.0))])
        parts.append(along_y(words if s < 0 else words.mirror((1, 0)), *sorted((y - s * 0.02, y + s * 0.4))))
        # a wreath on each end
        w = [along_x(stroke([polar(2.5, a, (0, 10.0)), polar(3.05, a + (14 if a < 90 else -14), (0, 10.0))], 0.8, 0.35), *sorted((s * 11.98, s * 12.45))) for a in range(-80, 261, 20)]
        w += [along_x(circle((0, 10.0), 2.75, 40) - circle((0, 10.0), 2.2, 40), *sorted((s * 11.98, s * 12.3))), along_x(poly([(-0.3, 7.6), (0.3, 7.6), (1.7, 6.2), (0.8, 6.3), (0, 7.0), (-0.8, 6.3), (-1.7, 6.2)]), *sorted((s * 11.98, s * 12.45)))]
        w.append(along_x(poly([polar(1.5 if k % 2 == 0 else 0.62, 90 + 36 * k, (0, 10.0)) for k in range(10)]), *sorted((s * 11.98, s * 12.45))))
        parts += w
    return union(parts)


@solid
def monument_skid():
    """The skid under the bronze and its pedestal: a seat for each and cleats."""
    m = [_plank_skid(62.0, 19.0, MN_H, plank=2.82) - ext_z(rrect(-28.75, -8.15, 2.95, 8.15, 0.1), MN_H - MN_IN, 9) - ext_z(rrect(4.0, -4.75, 29.5, 4.75, 1.1), MN_H - MN_IN, 9)]
    for x in (4.9, 28.6):
        for s in both:
            m += [ext_z(rrect(x - 0.9, s * 6.9 - 0.8, x + 0.9, s * 6.9 + 0.8, 0.2), MN_H - 0.01, MN_H + 0.8), bolt_z(x, s * 6.9, MN_H + 0.79, 0.4, 0.3)]
    return union(m)


@solid
def basin():
    """The fountain's pool, 8 ft across: eight bowed sides with a panel in each, a rolled coping, piers with ball caps, and
    the socket for its tiers in the floor."""
    ap = 11.6
    cs = CS([np.array([polar(ap / math.cos(math.pi / 8), 22.5 + 45 * k) for k in range(8)])])
    lobes = cs_union([cs] + [circle(polar(ap - 8.0, 45 * k), 9.4, 60) ^ poly([polar(0, 0), polar(30, 45 * k - 20), polar(30, 45 * k + 20)]) for k in range(8)])
    out = lambda e: lobes.offset(e, JoinType.Round, circular_segments=48)
    m = [ext_z(out(0.9), 0, 1.0), ext_z(out(0.0), 0.9, 6.4)]
    m += [M.batch_hull([ext_z(circle(polar(ap - 8.0, 0), 9.4 + e, 60) ^ poly([(0, 0), polar(30, -20), polar(30, 20)]), z, z + 0.01) for z, e in ((5.0, 0.0), (5.9, 0.85), (6.6, 0.85), (7.0, 0.45))]).rotate([0, 0, 45 * k]) for k in range(8)]
    solid_ = union(m) - ext_z(out(-1.5), 1.6, 20)
    solid_ += rev_z([(0, 1.0), (4.9, 1.0), (4.9, 2.6), (4.4, 3.0), (0, 3.0)], 60) - M.cylinder(9, 3.75, 3.75, 48).translate([0, 0, 1.8])
    parts = [solid_]
    for k in range(8):
        c = polar(ap / math.cos(math.pi / 8) - 0.35, 22.5 + 45 * k)
        parts += [rev_z([(0, 0), (1.45, 0), (1.45, 1.4), (1.15, 1.8), (1.15, 5.2), (1.6, 5.7), (1.6, 7.2), (0.7, 7.5), (0.7, 7.8), (1.25, 8.5), (1.25, 9.0), (0.8, 9.6), (0, 9.8)], 28).translate([*c, 0])]
        q = along_x(rrect(-2.4, 2.0, 2.4, 4.6, 0.4) - rrect(-1.9, 2.5, 1.9, 4.1, 0.3), ap + 0.6, ap + 1.75) + along_x(circle((0, 3.3), 0.55, 16), ap + 0.6, ap + 1.8)
        parts.append(q.rotate([0, 0, 45 * k]))
    return union(parts)


@solid
def tiers():
    """The fountain's tiers in one piece: a fluted stem with four dolphins, the great shell bowl, the upper bowl and a
    pineapple finial. Its peg drops in the pool's floor."""
    lob = lambda r, n, d: CS([np.array([polar(r * (1 + d * abs(math.sin(math.radians(n * a / 2)))), a) for a in np.arange(0, 360, 2.5)])])
    bowl = lambda z0, r0, z1, r1, n: M.batch_hull([ext_z(lob(r0, n, 0.0), z0, z0 + 0.01), ext_z(lob(r1 * 0.8, n, 0.05), z1 - r1 * 0.22, z1 - r1 * 0.22 + 0.01), ext_z(lob(r1, n, 0.0), z1, z1 + 0.01)])
    m = [rev_z([(0, 0), (3.6, 0), (3.6, 1.4), (4.1, 1.9), (4.1, 2.5), (3.6, 3.0), (3.5, 4.1), (2.7, 5.2), (2.45, 8.4), (2.8, 9.0), (2.8, 9.6), (2.4, 10.1), (0, 10.1)], 48)]
    m += [box([2.0, -0.24, 4.4], [2.72, 0.24, 8.4]).rotate([0, 0, 30 * k]) for k in range(12)]
    for k in range(4):                                                           # dolphins, noses down on the foot, tails up the stem
        a = 45 + 90 * k
        P = [(3.2, 2.4, 0.8), (3.7, 3.4, 1.0), (3.6, 4.7, 0.9), (3.1, 6.2, 0.7), (2.7, 7.4, 0.5), (3.0, 9.4, 0.5), (3.6, 11.2, 0.45)]
        m.append(chain([(*polar(r, a), z, q) for r, z, q in P], 16))
        m += [chain([(*polar(2.0, a), 7.2, 0.35), (*polar(2.5, a + s * 16), 8.3, 0.3)], 10) for s in both] + [ball(*polar(4.4, a + s * 10), 3.7, 0.26, 8) for s in both]
    for z0, r0, z1, r1, n in ((9.9, 2.4, 17.0, 8.8, 16), (22.0, 1.6, 25.6, 4.7, 12)):
        b = bowl(z0, r0, z1, r1, n)
        rim = M.batch_hull([ext_z(circle((0, 0), r1 + e, 96), z, z + 0.01) for z, e in ((z1 - 0.2, 0.0), (z1 + 0.25, 0.35), (z1 + 0.6, 0.35), (z1 + 0.9, 0.0))])
        ribs = [M.batch_hull([M.sphere(0.36, 8).translate([*polar(r0 + 0.2, 360 * k / n), z0 + 0.5]), M.sphere(0.5, 8).translate([*polar(r1 * 0.78, 360 * k / n), z1 - r1 * 0.22 - 0.2]), M.sphere(0.4, 8).translate([*polar(r1 - 0.1, 360 * k / n), z1 - 0.1])]) for k in range(n)]
        hol = rev_z([(0, z1 - r1 * 0.12), (r1 * 0.5, z1 - r1 * 0.1), (r1 - 0.75, z1 + 0.5), (r1 - 0.75, z1 + 9), (0, z1 + 9)], 72)
        m.append(union([b, rim] + ribs) - hol)
    m.append(rev_z([(0, 15.0), (1.9, 15.0), (1.9, 17.6), (1.7, 18.2), (1.55, 19.6), (1.95, 20.2), (1.95, 20.7), (1.55, 21.2), (1.55, 22.6), (0, 22.6)], 40))
    pine = [(0, 24.6), (1.1, 24.6), (0.8, 26.4), (0.7, 26.8), (1.35, 27.6), (1.5, 28.6), (1.3, 29.7), (0.7, 30.6), (0, 30.8)]
    m.append(rev_z(pine, 36))
    m += [ball(*polar(1.36 - 0.14 * abs(j - 1.4), 45 * k + 22.5 * (j % 2)), 27.8 + 0.72 * j, 0.34, 8) for j in range(4) for k in range(8)]
    m += [chain([(*polar(0.35, 60 * k), 30.5, 0.3), (*polar(0.75, 60 * k), 31.6, 0.16)], 8) for k in range(6)] + [chain([(0, 0, 30.6, 0.4), (0, 0, 32.0, 0.18)], 10)]
    return union(m)


@solid
def tiers_print():
    """The tiers as they print: on a paper-thin foot that is part of the piece, scored round the peg to snap off."""
    return peel_foot(tiers(), reach=4.5, t=0.2, join=0.1, score=0.5)


@solid
def basin_skid():
    """The skid the fountain rides on, with chocks round the pool."""
    m = [_plank_skid(30.0, 29.0, MN_H, plank=2.73)]
    for k in range(4):
        m.append(M.hull_points([(x, y, z) for y in (-1.6, 1.6) for x, z in ((14.05, MN_H - 0.01), (17.4, MN_H - 0.01), (17.0, MN_H + 0.7), (14.15, MN_H + 1.0))]).rotate([0, 0, 45 + 90 * k]))
    return union(m)


# ---------------------------------------------------------------- lions, and the sphinx after them
def _couchant(z):
    """A great cat lying down, facing +x, its belly on z: haunches, back, chest, forelegs stretched out, tail round its side."""
    low = lambda pts, seg=30: union([chain(pts, seg), chain([(x, y * 1.02, z + r * 0.45, r) for x, y, _, r in pts], seg)])
    m = [low([(-6.3, 0, z + 3.3, 2.9), (-3.2, 0, z + 3.5, 2.6), (0.6, 0, z + 3.7, 2.65), (3.9, 0, z + 4.4, 2.75)])]
    for s in both:
        m += [M.sphere(1.0, 30).scale([2.9, 1.7, 2.9]).translate([-5.6, s * 2.1, z + 2.9]), chain([(-5.4, s * 3.1, z + 0.9, 1.05), (-2.6, s * 3.3, z + 0.75, 0.9), (-1.5, s * 3.3, z + 0.75, 0.95)], 18)]
        m.append(chain([(3.6, s * 2.0, z + 3.3, 1.7), (4.8, s * 2.25, z + 1.5, 1.4), (7.6, s * 2.25, z + 1.0, 1.1), (9.4, s * 2.25, z + 0.9, 1.15)], 22))
        m += [chain([(9.5, s * 2.25 + 0.62 * j, z + 0.75, 0.55), (10.4, s * 2.25 + 0.66 * j, z + 0.34, 0.45)], 12) for j in (-1, 0, 1)]
        m += [chain([(-1.6, s * 3.3 + 0.5 * j, z + 0.6, 0.46), (-0.9, s * 3.3 + 0.52 * j, z + 0.45, 0.38)], 10) for j in (-1, 0, 1)]
    m.append(chain([(-8.7, 0.4, z + 1.4, 0.75), (-9.0, 2.4, z + 0.6, 0.6), (-7.6, 4.0, z + 0.5, 0.55), (-5.2, 4.5, z + 0.5, 0.55), (-4.2, 4.6, z + 0.6, 0.8)], 14))
    return m


def _lion(mouth):
    """A library lion on his block."""
    z = 2.6
    m = [box([-10.4, -5.4, 0], [11.4, 5.4, 0.9]), box([-9.9, -4.9, 0.89], [10.9, 4.9, 2.0]), slabs((-9.9, -4.9, 10.9, 4.9, 0.1, 1.99), (-10.3, -5.3, 11.3, 5.3, 0.1, 2.4), (-10.3, -5.3, 11.3, 5.3, 0.1, z + 0.02))]
    m += _couchant(z)
    H = (6.0, 10.9)                                                              # the head's middle
    m.append(chain([(4.2, 0, z + 4.2, 2.9), (4.9, 0, z + 6.0, 3.0), (5.2, 0, z + 8.0, 2.9)], 34))
    m += [M.sphere(1.0, 32).scale([1.75, 1.7, 1.75]).translate([H[0] + 0.6, 0, H[1]]), chain([(H[0] + 1.4, 0, H[1] - 0.45, 1.15), (H[0] + 2.5, 0, H[1] - 0.6, 1.0)], 22)]
    m.append(chain([(H[0] + 2.6, 0, H[1] - 1.2, 0.72), (H[0] + 1.2, 0, H[1] - 2.7, 1.0), (H[0], 0, H[1] - 4.2, 1.3)], 16))                       # chin and beard, down on the chest
    m += [M.hull(union([ball(H[0] + 3.3, y, H[1] - 0.1, 0.3, 10) for y in (-0.4, 0.4)] + [ball(H[0] + 3.35, 0, H[1] - 0.45, 0.22, 10)]))]
    for s in both:
        m += [ball(H[0] + 2.0, s * 0.85, H[1] + 0.42, 0.34, 12), chain([(H[0] + 2.1, s * 0.35, H[1] + 0.85, 0.3), (H[0] + 1.75, s * 1.25, H[1] + 0.9, 0.28)], 10), M.sphere(1.0, 14).scale([0.4, 0.6, 0.7]).translate([H[0] - 0.3, s * 1.75, H[1] + 1.7])]
    rng = np.random.default_rng(3 + 2 * mouth)
    for ring, (r0, dx, n, L) in enumerate(((1.75, 0.2, 13, 1.6), (2.25, -1.0, 14, 2.2), (2.6, -2.2, 14, 2.6), (2.6, -3.2, 11, 2.6))):      # the mane, in locks
        for k in range(n):
            a = 360 * k / n + 8 * ring + rng.uniform(-4, 4)
            y, q = r0 * math.sin(math.radians(a)), H[1] + r0 * math.cos(math.radians(a)) - 0.25 * ring
            out = 1.22 if q > H[1] - 1 else 1.08
            m.append(chain([(H[0] + dx + 0.3, y * 0.8, q, 0.72), (H[0] + dx - 0.35, y * out, q - 0.42 * L, 0.55), (H[0] + dx - 0.5, y * out * 0.9, q - 0.95 * L, 0.24)], 9))
    return union(m) ^ box([-30, -30, 0], [30, 30, 40])


@solid
def lions():
    """The library's pair of stone lions, on one pallet, nose to tail."""
    m = [_plank_skid(25.0, 25.0, LI_Z, plank=2.78)]
    m += [_lion(0).translate([-0.5, -6.1, LI_Z - 0.01]), _lion(1).rotate([0, 0, 180]).translate([0.5, 6.1, LI_Z - 0.01])]
    return union(m)


def scene_monument():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 7.5
    _place(s, monument_skid(), "Cocoa Brown", None, x + 31.0, zd)
    F._put(s, "Light Gray", pedestal().translate([x + 31.0 - 12.9, 0, zd + MN_H - MN_IN + 0.02]))
    F._put(s, "Bronze", horseman().translate([x + 31.0 + 16.75, 0, zd + MN_H - MN_IN + 0.02]))
    x += 62.0 + 4.0
    _place(s, basin_skid(), "Cocoa Brown", None, x + 15.0, zd)
    F._put(s, "Light Gray", basin().translate([x + 15.0, 0, zd + MN_H + 0.02]))
    F._put(s, "Light Gray", tiers().translate([x + 15.0, 0, zd + MN_H + 1.84]))
    x += 30.0 + 4.0
    _place(s, lions(), "Cocoa Brown", (LI_Z, "Bone White"), x + 12.5, zd)
    return s


# ================================================================== 2. the Egyptian gallery
EG_H = 2.4
OB_Z = 4.4


def _glyph(k):
    """One of a dozen made-up picture signs in a cell 2 wide, 2 high, centred on the origin (a section)."""
    S = lambda *p, w=0.42: stroke(list(p), w)
    g = [lambda: circle((0, 0.45), 0.55, 18) - circle((0, 0.45), 0.24, 14) + S((0, 0), (0, -0.95)) + S((-0.6, -0.2), (0.6, -0.2)),
         lambda: CS.hull(cs_union([circle((-0.85, 0.1), 0.1, 8), circle((0, 0.3), 0.4, 16), circle((0.85, 0.1), 0.1, 8)])) - circle((0, 0.2), 0.36, 14) + circle((0, 0.2), 0.2, 12) + S((0.1, -0.2), (0.0, -0.85)) + S((-0.3, -0.2), (-0.85, -0.75)),
         lambda: cs_union([S(*[(-0.9 + 0.3 * i, y + (0.16 if i % 2 else -0.16)) for i in range(7)], w=0.36) for y in (0.55, -0.35)]),
         lambda: circle((0, 0), 0.85, 28) - circle((0, 0), 0.5, 24) + circle((0, 0), 0.24, 14),
         lambda: S((-0.1, -0.95), (-0.1, 0.9)) + CS.hull(cs_union([circle((0, 0.8), 0.2, 10), circle((0.35, 0.3), 0.35, 12), circle((0.0, -0.3), 0.2, 10)])),
         lambda: CS.hull(cs_union([circle((-0.1, 0.0), 0.42, 16), circle((-0.9, -0.45), 0.12, 8)])) + circle((0.35, 0.62), 0.3, 14) + S((0.2, 0.4), (0.1, 0.1), w=0.4) + S((0.5, 0.6), (0.9, 0.5), w=0.26) + S((0.05, -0.3), (0.05, -0.9), w=0.32) + S((0.05, -0.9), (0.45, -0.9), w=0.3),
         lambda: S((-0.9, -0.5), (-0.5, -0.1), (0, -0.5), (0.4, -0.1), (0.75, 0.5), (0.4, 0.75)),
         lambda: poly([(-0.85, -0.8), (0.85, -0.8), (0, 0.8)]) - poly([(-0.32, -0.55), (0.32, -0.55), (0, 0.1)]),
         lambda: circle((0, -0.15), 0.55, 20).scale((0.9, 1.15)) + cs_union([S((s * 0.4, 0.3 - 0.5 * i), (s * 0.9, 0.55 - 0.6 * i), w=0.28) for s in both for i in range(3)]) + circle((0, 0.72), 0.24, 12),
         lambda: S((0, -0.95), (0, 0.55)) + S((-0.4, 0.4), (0, 0.85), (0.5, 0.7)) + S((-0.25, -0.95), (0.25, -0.95)),
         lambda: CS.square((1.7, 0.42)).translate((-0.85, -0.7)) + circle((0, -0.3), 0.55, 20) ^ poly([(-9, -0.7), (9, -0.7), (9, 9), (-9, 9)]) + S((-0.7, 0.6), (0.7, 0.6)),
         lambda: S((0.0, 0.9), (0.0, 0.0)) + CS.square((0.9, 0.42)).translate((-0.2, -0.5)) + S((0.0, 0.0), (0.0, -0.3), w=0.5)]
    return g[k % 12]()


def _signs(n, seed, pitch=2.3, boxed=None):
    """A row of n picture signs along +x from 0, those in ``boxed`` (first, last) inside a royal ring."""
    rng = np.random.default_rng(seed)
    order, last = [], -1
    for _ in range(n):
        k = int(rng.integers(0, 12))
        while k == last:
            k = int(rng.integers(0, 12))
        order.append(k); last = k
    out = [_glyph(k).rotate(0).translate((pitch * (i + 0.5), 0)) for i, k in enumerate(order)]
    if boxed:
        a, b = pitch * boxed[0] - 0.25, pitch * (boxed[1] + 1) + 0.25
        ring = rrect(a, -1.55, b, 1.55, 1.5)
        out += [ring - ring.offset(-0.4, JoinType.Round), CS.square((0.42, 3.1)).translate((b - 0.1, -1.55))]
    return cs_union(out)


@solid
def sphinx():
    """The sandstone sphinx on its base, 11 ft long: a lion's body, the king's face in his striped headcloth with the beard
    and cobra, a line of picture signs round the base."""
    h = EG_H
    S = 1.55
    z = 0.0
    m = [q.scale([1.02, 0.92, 0.95]) for q in _couchant(z)]
    m.append(chain([(3.6, 0, 4.0, 2.5), (4.6, 0, 6.2, 2.1), (4.9, 0, 8.0, 1.6)], 30))                                       # chest and neck
    cloth = M.hull_points([(x, y, q) for x, y, q in [(2.6, s * 2.9, 5.6) for s in both] + [(5.4, s * 2.6, 5.4) for s in both] + [(2.6, s * 3.3, 8.6) for s in both] + [(5.0, s * 2.9, 8.8) for s in both]
                           + [(3.0, s * 2.5, 11.2) for s in both] + [(5.4, s * 2.0, 11.4) for s in both] + [(3.6, s * 1.4, 12.3) for s in both] + [(5.0, s * 1.2, 12.3) for s in both]])
    cuts = [box([-9, -9, q], [20, 9, q + 0.22]) - box([5.05, -1.55, 0], [20, 1.55, 11.1]) for q in np.arange(6.1, 11.6, 0.62)]
    core = cloth.translate([-4.1, 0, 0]).scale([0.9, 0.9, 1.0]).translate([4.1, 0, 0])
    m.append(cloth - (union(cuts) - core))
    m.append(chain([(3.2, 0, 5.0, 1.6), (3.0, 0, 6.6, 1.5)], 18))
    for s in both:                                                               # the lappets on the chest
        lap = M.hull_points([(x, s * y, q) for x, q in ((5.6, 4.0), (6.9, 4.6), (5.0, 8.8), (6.3, 8.6)) for y in (1.25, 2.55)])
        m.append(lap - (union([box([0, -9, q], [20, 9, q + 0.2]) for q in np.arange(4.9, 8.4, 0.62)]) - lap.translate([-0.22, 0, 0])))
    m += [M.sphere(1.0, 32).scale([1.45, 1.5, 1.85]).translate([5.1, 0, 9.6]), chain([(6.3, 0, 8.1, 0.55), (6.3, 0, 7.0, 0.48), (6.0, 0, 5.4, 0.5), (5.4, 0, 4.6, 0.6)], 14)]                                                # face, beard
    m += [chain([(6.55, 0, 9.9, 0.2), (6.75, 0, 9.25, 0.3), (6.35, 0, 8.7, 0.3)], 10), chain([(6.45, -0.45, 8.65, 0.2), (6.45, 0.45, 8.65, 0.2)], 10), chain([(5.6, 0, 10.4, 0.42), (5.95, 0, 11.2, 0.42), (6.25, 0, 11.9, 0.36), (6.05, 0, 12.5, 0.3)], 12)]
    for s in both:
        m += [M.sphere(1.0, 14).scale([0.24, 0.42, 0.2]).translate([6.36, s * 0.62, 9.95]), chain([(6.4, s * 0.25, 10.45, 0.18), (6.1, s * 1.05, 10.45, 0.18)], 8), M.sphere(1.0, 14).scale([0.4, 0.3, 0.6]).translate([5.2, s * 1.62, 9.7])]
    m.append(chain([(3.4, 0, 12.0, 0.5), (2.2, 0, 10.4, 0.7), (1.0, 0, 7.4, 0.8), (-0.5, 0, 6.2, 0.5)], 14))                # the tail of the cloth down his back
    beast = union(m).scale([S, S, S])
    base = [box([-16.6, -8.2, h - 0.01], [18.4, 8.2, h + 0.8]), box([-16.0, -7.6, h], [17.8, 7.6, h + 4.0]), slabs((-16.0, -7.6, 17.8, 7.6, 0.1, h + 3.4), (-16.6, -8.2, 18.4, 8.2, 0.1, h + 4.0), (-16.6, -8.2, 18.4, 8.2, 0.1, h + 4.6))]
    for s in both:
        row = _signs(14, 21 + s, boxed=(5, 8))
        row = (row if s < 0 else row.mirror((1, 0)).translate((2.3 * 14, 0))).translate((0.9 - 2.3 * 7, h + 2.1))
        base.append(along_y(row ^ rrect(-15.8, h + 0.7, 17.6, h + 3.6, 0.1), *sorted((s * 7.58, s * 7.95))))
    m2 = [_plank_skid(38.0, 20.0, h, plank=2.71), union(base).translate([-0.9, 0, 0]), (beast ^ box([-40, -40, 0], [40, 40, 60])).translate([-0.6, 0, h + 4.58])]
    return union(m2)


@solid
def obelisk():
    """An obelisk of red granite, 15 ft long, lying on its timber cradle: tapered, its cap sharp, picture signs cut proud
    down three faces, the broken foot dressed off."""
    h = EG_H
    L0, L1, L2, a, b = -28.0, 21.5, 26.5, 4.3, 3.1
    m = [_plank_skid(57.0, 14.0, h, plank=2.85)]
    m += [box([-26.5, y - 1.15, h - 0.01], [20.5, y + 1.15, OB_Z]) for y in (-2.45, 0.0, 2.45)]
    m += [box([x - 1.3, -6.5, h - 0.01], [x + 1.3, 6.5, OB_Z]) for x in (-22.0, -3.0, 16.0)]
    m += [bolt_z(x, t * 5.6, OB_Z - 0.75, 0.6, 0.75) for x in (-22.0, -3.0, 16.0) for t in both]
    z = OB_Z - 0.01
    stone = M.hull_points([(L0, y, q) for y in (-a, a) for q in (z, z + 2 * a)] + [(L1, y, q) for y in (-b, b) for q in (z, z + 2 * b)] + [(L2, 0, z + b * 0.55), (L2, 0, z + b * 0.6), (L1 + 2.0, 0, z)])
    m.append(stone)
    top = _signs(20, 5, boxed=(12, 16)).translate((L0 + 2.2, 0))
    slope = -math.degrees(math.atan((2 * a - 2 * b) / (L1 - L0)))
    rail = lambda q: cs_union([stroke([(L0 + 1.0, s * q), (L1 - 0.8, s * (q - (a - b)))], 0.42) for s in both])
    # the top face falls toward the cap; signs stand 0.3 proud of it
    up = M.extrude(top + rail(a - 1.0), 0.6).translate([-L0, 0, -0.3]).rotate([0, -slope, 0]).translate([L0, 0, z + 2 * a])
    m.append(up ^ box([L0, -a, 0], [L1, a, 40]))
    lean = math.degrees(math.atan((a - b) / (L1 - L0)))
    for s in both:
        row = _signs(20, 9 + s, boxed=(12, 16)) if s < 0 else _signs(20, 9 + s, boxed=(3, 7)).mirror((1, 0)).translate((46.0, 0))
        f = along_y(row.translate((2.2, 0)), -0.3, 0.3).rotate([0, 0, -s * lean]).translate([L0, s * a, z + b + 1.0])
        m.append(f)
    return union(m)


def _case(e=0.0):
    """The mummy case's shape grown by e: foot end at -x."""
    st = [(-15.2, 3.6, 5.4), (-14.2, 3.7, 6.2), (-12.6, 3.2, 4.9), (-9.0, 3.5, 4.6), (-3.0, 4.5, 5.0), (3.0, 5.5, 5.5), (6.4, 5.9, 5.6), (8.2, 5.3, 5.4), (9.4, 4.2, 5.4), (11.6, 4.1, 5.7), (13.6, 3.4, 5.0), (14.8, 2.0, 3.6)]

    def sec(q):
        x, w, t = q
        pts = [(w + e, -0.0), (w + e, 2.4)] + [((w + e) * math.cos(u), 2.4 + (t + e - 2.4) * math.sin(u)) for u in np.linspace(0.12, math.pi - 0.12, 26)] + [(-(w + e), 2.4), (-(w + e), 0.0)]
        return CS([np.array(pts)]).hull()
    st = [(x + (e if i == len(st) - 1 else -e if i == 0 else 0), w, t) for i, (x, w, t) in enumerate(st)]
    return loft_x(st, sec)


@solid
def mummy_case():
    """A king's gilded mummy case lying face up on its pallet: the striped headcloth and calm face, crook and flail in his
    crossed hands, a broad collar, wings folded round him, and a column of signs down to his feet."""
    h = EG_H
    on = lambda cs, e=0.32: _case(e) ^ ext_z(cs, 2.6, 30)
    m = [_case()]
    m.append(_case(0.34) ^ box([-40, -40, 1.9], [40, 40, 2.5]))                 # the lid's lip
    m.append(on(cs_union([circle((9.6, 0), 0.7 * 1.0 + 1.15 * k + 0.42 + 1.7, 60) - circle((9.6, 0), 0.7 + 1.15 * k + 1.7, 60) for k in range(2, 5)]) ^ poly([(9.2, -9), (9.2, 9), (-1, 9), (-1, -9)])))       # collar
    arms = [stroke([(5.2, s * 5.4), (3.4, s * 3.6), (3.0, s * 0.6), (3.6, -s * 1.6)], 1.7, 1.5) for s in both]
    m.append(_case(0.85) ^ ext_z(cs_union(arms), 2.6, 30))
    crook = stroke([(2.2, 1.0), (4.2, 2.6), (7.2, 3.3), (8.2, 2.6), (7.6, 1.9)], 0.62)
    flail = cs_union([stroke([(2.2, -1.0), (4.2, -2.6), (7.6, -3.2)], 0.62)] + [stroke([(7.6, -3.2), (6.2 - 0.3 * j, -4.2 - 0.35 * j), (4.6 - 0.2 * j, -4.6 - 0.25 * j)], 0.4) for j in range(3)])
    m.append(_case(1.2) ^ ext_z(crook + flail, 2.6, 30))
    for s in both:                                                               # wings folded round
        for j in range(3):
            for k in range(7):
                x0, y0 = 1.6 - 1.55 * k, s * (0.9 + 0.2 * j)
                m.append(on(stroke([(x0 - 0.2 * j, y0 + s * 1.15 * j), (x0 - 2.0 - 0.2 * j, y0 + s * (1.15 * j + 1.15))], 0.62, 0.42), 0.2 + 0.12 * j))
    col = _signs(5, 40, pitch=2.0).scale((1, 0.62)).translate((-13.4, 0))
    m.append(on(col.rotate(0), 0.34))
    m.append(on(cs_union([stroke([(-13.6, s * 0.95), (-3.6, s * 0.95)], 0.36) for s in both] + [CS.square((0.5, 9.0)).translate((x, -4.5)) for x in (-10.4, -7.2)]) - CS.square((9.0, 1.4)).translate((-13.0, -0.7)), 0.24))
    # headcloth stripes, face
    st = cs_union([circle((9.0, 0), 3.0 + 0.8 * k + 0.42, 60) - circle((9.0, 0), 3.0 + 0.8 * k, 60) for k in range(5)]) ^ poly([(8.6, -9), (8.6, 9), (14.2, 9), (14.2, -9)])
    m.append(on(st, 0.3))
    m += [M.sphere(1.0, 36).scale([2.35, 1.95, 1.9]).translate([10.4, 0, 5.4]), chain([(10.9, 0, 7.35, 0.22), (10.0, 0, 7.4, 0.36)], 12), chain([(9.2, -0.5, 7.05, 0.24), (9.2, 0.5, 7.05, 0.24)], 10), chain([(8.2, 0, 6.6, 0.55), (6.4, 0, 6.35, 0.5)], 14)]
    for s in both:
        m += [M.sphere(1.0, 14).scale([0.26, 0.5, 0.24]).translate([10.95, s * 0.8, 7.0]), chain([(11.45, s * 0.3, 7.0, 0.2), (11.35, s * 1.3, 6.75, 0.2)], 8), chain([(8.8, s * 2.6, 5.4, 0.9), (6.2, s * 2.1, 5.7, 0.8)], 14)]
    m.append(chain([(12.7, 0, 6.6, 0.42), (13.0, 0, 7.4, 0.4)], 12))
    pal = [_plank_skid(33.5, 14.5, h, plank=2.79)]
    m2 = union(m) ^ box([-40, -40, 0.0], [40, 40, 40])
    bed = ext_z(rrect(-14.6, -3.3, 13.6, 3.3, 1.6), h - 0.01, h + 0.05)
    return union(pal + [m2.translate([0, 0, h - 0.01]), bed])


SH_Z = 10.6                  # the shrine: gold chest below, the black jackal above


@solid
def jackal_shrine():
    """The guardian's shrine: a gilded chest on its sledge with a cove cornice and a frieze of pillars and knots, the
    carrying poles lashed along its runners, and the black jackal lying on the lid with his ears up."""
    m = [box([-10.8, s * 4.0 - 0.8, 0], [10.8, s * 4.0 + 0.8, 1.6]) for s in both] + [box([-9.4, -4.6, 0], [9.4, 4.6, 1.6]), box([-8.6, -4.2, 1.5], [8.6, 4.2, 9.0])]
    m += [M.hull(union([box([s * 10.7 - 0.8, t * 4.0 - 0.8, 0.0], [s * 10.7 + 0.2, t * 4.0 + 0.8, 1.6]), box([s * 11.6 - 0.2, t * 4.0 - 0.8, 1.0], [s * 11.6 + 0.2, t * 4.0 + 0.8, 1.7])])) for s in both for t in both]
    m.append(slabs((-8.6, -4.2, 8.6, 4.2, 0.1, 8.0), (-9.0, -4.6, 9.0, 4.6, 0.1, 8.5), (-9.0, -4.6, 9.0, 4.6, 0.1, 8.8)))
    m.append(slabs((-8.7, -4.3, 8.7, 4.3, 0.1, 8.7), (-9.7, -5.3, 9.7, 5.3, 0.1, 9.9), (-9.7, -5.3, 9.7, 5.3, 0.1, SH_Z)))
    fr = []
    for i in range(8):                                                           # pillars and knots by turns
        x = -7.35 + 2.1 * i
        if i % 2:
            fr += [CS.square((0.5, 3.4)).translate((x - 0.25, 2.8))] + [CS.square((1.4, 0.42)).translate((x - 0.7, 4.7 + 0.66 * j)) for j in range(4)]
        else:
            fr += [circle((x, 6.4), 0.62, 18) - circle((x, 6.4), 0.24, 12), stroke([(x, 5.8), (x, 2.9)], 0.5), stroke([(x - 0.75, 3.4), (x - 0.3, 5.5), (x + 0.3, 5.5), (x + 0.75, 3.4)], 0.42)]
    fr += [CS.square((16.4, 0.42)).translate((-8.2, 2.1)), CS.square((16.4, 0.42)).translate((-8.2, 7.3))]
    for s in both:
        m.append(along_y(cs_union(fr), *sorted((s * 4.18, s * 4.56))))
        e = cs_union([rrect(-3.4, 2.2, 3.4, 7.7, 0.1) - rrect(-2.9, 2.7, 2.9, 7.2, 0.1), _glyph(1).scale((1.7, 1.7)).translate((0, 5.1))])
        m.append(along_x(e, *sorted((s * 8.58, s * 8.96))))
        m.append(M.batch_hull([M.cylinder(22.6, 0.55, 0.55, 16).rotate([0, 90, 0]).translate([-11.3, s * 5.5, 1.2]), box([-11.3, s * 5.5 - 0.45, 0], [11.3, s * 5.5 + 0.45, 0.4])]))
        m += [box([x - 0.4, min(s * 4.2, s * 6.2), 0], [x + 0.4, max(s * 4.2, s * 6.2), 1.95]) for x in (-7.0, 7.0)]
    z = SH_Z - 0.02
    m.append(chain([(-5.4, 0, z + 1.4, 1.75), (-1.0, 0, z + 1.5, 1.45), (2.4, 0, z + 1.9, 1.6)], 28))                       # the jackal
    m.append(chain([(-5.4, 0, z + 0.6, 1.6), (2.4, 0, z + 0.6, 1.4)], 22))
    for s in both:
        m += [M.sphere(1.0, 24).scale([2.2, 1.0, 2.0]).translate([-5.0, s * 1.25, z + 1.4]), chain([(-5.0, s * 1.9, z + 0.4, 0.66), (-2.0, s * 2.0, z + 0.4, 0.56)], 14), chain([(2.4, s * 1.1, z + 1.3, 0.95), (3.8, s * 1.25, z + 0.6, 0.7), (7.6, s * 1.25, z + 0.45, 0.58), (8.3, s * 1.25, z + 0.45, 0.62)], 16)]
        m.append(chain([(3.2, s * 0.62, z + 7.3, 0.6), (2.9, s * 0.95, z + 8.9, 0.5), (2.8, s * 1.0, z + 10.6, 0.16)], 14))
    m.append(chain([(2.8, 0, z + 2.6, 1.6), (3.1, 0, z + 4.6, 1.15), (3.4, 0, z + 6.4, 1.1)], 24))
    m.append(chain([(3.5, 0, z + 6.7, 1.15), (4.7, 0, z + 7.0, 0.85), (6.4, 0, z + 7.5, 0.5), (6.9, 0, z + 7.6, 0.46)], 20))
    m.append(chain([(3.3, 0, z + 5.0, 0.9), (4.6, 0, z + 6.6, 0.6)], 14))
    m.append(chain([(-7.0, 0, z + 1.0, 0.7), (-8.4, 0.6, z + 0.5, 0.6), (-8.9, 2.6, z + 0.4, 0.52), (-7.4, 3.6, z + 0.4, 0.5), (-4.6, 3.8, z + 0.4, 0.45)], 12))
    m.append(chain([(2.9, 0, z + 3.6, 1.48), (3.0, 0, z + 4.0, 1.42)], 24))      # his collar
    return union(m)


@solid
def jars():
    """Four stone jars in their tray, each lid a head: a man, an ape, a jackal and a falcon."""
    h = EG_H
    m = [_plank_skid(26.0, 8.4, h, plank=2.6, fork=False)]
    jar = rev_z(smooth([(1.85, 0), (2.1, 1.6), (2.65, 5.0), (2.75, 6.4), (2.3, 7.6)], 5) + [(2.45, 7.6), (2.45, 8.2), (0, 8.2), (0, 0)], 48)
    for i in range(4):
        x = -9.3 + 6.2 * i
        q = [jar, along_y(rrect(-0.95, 2.2, 0.95, 6.0, 0.15) - rrect(-0.55, 2.6, 0.55, 5.6, 0.1), -3.05, -1.6) ^ M.cylinder(9, 3.0, 3.0, 40), along_y(CS.square((0.4, 2.4)).translate((-0.2, 2.9)), -2.95, -1.6)]
        z = 8.15
        cloth = rev_z([(0, z), (2.3, z), (2.45, z + 0.5), (2.1, z + 2.4), (1.4, z + 3.6), (0, z + 3.9)], 40)
        q.append(cloth - (union([box([-9, -9, z + 0.5 + 0.6 * k], [9, 9, z + 0.7 + 0.6 * k]) - box([-1.1, -9, 0], [1.1, 0, 99]) for k in range(5)]) - cloth.scale([0.88, 0.88, 1.0])))
        if i == 0:                                                               # the man
            q += [M.sphere(1.0, 24).scale([1.25, 1.3, 1.6]).translate([0, -1.35, z + 1.9]), chain([(0, -2.65, z + 2.0, 0.18), (0, -2.75, z + 1.6, 0.24)], 8), chain([(0, -2.2, z + 0.7, 0.4), (0, -2.35, z + 0.1, 0.36)], 10)]
        elif i == 1:                                                             # the ape
            q += [M.sphere(1.0, 24).scale([1.45, 1.2, 1.5]).translate([0, -1.2, z + 2.0]), chain([(0, -1.4, z + 0.9, 0.95), (0, -2.6, z + 1.5, 0.75)], 16), chain([(-0.7, -2.2, z + 2.5, 0.3), (0.7, -2.2, z + 2.5, 0.3)], 10)]
        elif i == 2:                                                             # the jackal
            q += [chain([(0, -0.9, z + 1.0, 1.2), (0, -1.6, z + 1.9, 0.9), (0, -3.0, z + 2.5, 0.5)], 16)] + [chain([(s * 0.8, -0.3, z + 3.2, 0.55), (s * 0.95, -0.2, z + 5.2, 0.16)], 12) for s in both]
        else:                                                                    # the falcon
            q += [M.sphere(1.0, 24).scale([1.4, 1.3, 1.5]).translate([0, -1.15, z + 2.0]), M.hull(union([ball(0, -2.2, z + 2.2, 0.5, 12), ball(0, -2.9, z + 1.7, 0.24, 8), ball(0, -2.0, z + 0.9, 0.5, 10)]))]
        if i in (0, 1, 3):
            q += [ball(s * 0.55, -2.35, z + 2.35, 0.24, 8) for s in both]
        m.append(union(q).translate([x, 0, h - 0.01]))
    return union(m)


def scene_egypt():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 11.0
    _place(s, sphinx().rotate([0, 0, 0]), "Cocoa Brown", (EG_H, "Desert Tan"), x + 19.0, zd)
    x += 38.0 + 4.0
    _place(s, mummy_case(), "Cocoa Brown", (EG_H, "Gold"), x + 16.75, zd, y=-7.0)
    _place(s, jars(), "Cocoa Brown", (EG_H, "Bone White"), x + 16.75, zd, y=8.6)
    x += 33.5 + 4.0
    _place(s, obelisk(), "Cocoa Brown", (OB_Z, "Copper Brown Metallic"), x + 28.5, zd)
    x += 57.0 + 4.0
    _place(s, jackal_shrine(), "Gold", (SH_Z, "Black"), x + 12.0, zd)
    return s


SCENES = {"monument": scene_monument, "egypt": scene_egypt}
