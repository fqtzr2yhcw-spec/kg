"""Flatcar loads: the showpiece batch, continued (LOADS_SHOWPIECE.md): the lighthouse and the harbor. Made for the
0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no service's or maker's
marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, cut_ring, gear_cs, polar
from .flatloads5c import bolt_circle
from .flatloads6b import blocked
from .flatloads7 import above, blocked_y, rivets, smooth
from .flatloads8 import chain, stroke
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear
from .storefront import text_cs

S2 = math.sqrt(2.0)


def ngon(ap, n, a0=None):
    """A regular n-sided section, ap to its flats, a flat facing +x."""
    a0 = 180.0 / n if a0 is None else a0
    return CS([np.array([polar(ap / math.cos(math.pi / n), 360.0 * k / n + a0) for k in range(n)])])


def lay(cs, a0, z0, a1, z1):
    """A straight-sided step between two sizes of a section cs(a)."""
    return M.hull(union([ext_z(cs(a0), z0, z0 + 0.01), ext_z(cs(a1), z1 - 0.01, z1)]))


# ================================================================== 4. lighthouse lens
LH_H = 2.4
LN_R = 8.6                   # the lens, to its flats
LN_SOCKET = 6.0              # the ring it stands in, in service


@solid
def fresnel_lens():
    """A first-order lighthouse lens on its skid, chocked by its foot ring: eight panels, each with its bullseye and the rings of
    prisms round it, the prism rows above closing in to the crown and those below, the astragals between the
    panels, the vent on top."""
    oct_ = lambda a: ngon(a, 8)
    h = LH_H
    skid = _plank_skid(22.6, 22.6, h, plank=2.85)
    parts = [rev_z([(0.0, 0.0), (8.6, 0.0), (8.6, 0.7), (8.1, 1.2), (8.1, 2.1), (0.0, 2.1)], 128)] + bolt_circle(0, 0, 0.7, 8.35, 16, 0.18, 0.25)
    zb, zt = 9.0, 19.4                                                           # the bullseye belt
    parts += [ext_z(oct_(LN_R - 0.5), zb - 0.1, zt + 0.2)]
    n = 8
    for k in range(n):                                                           # lower prisms: each row a saw tooth, wider as they rise
        z0 = 2.0 + k * (zb - 2.0) / n
        z1 = 2.0 + (k + 1) * (zb - 2.0) / n
        a = 7.0 + (LN_R - 7.0) * (k + 1) / n
        parts += [lay(oct_, a - 0.5, z0, a, z0 + 0.5), lay(oct_, a, z0 + 0.49, a - 0.16, z1 + 0.01)]
    m = 11
    prof = smooth([(LN_R, zt), (LN_R - 0.5, zt + 3.0), (LN_R - 2.2, zt + 6.2), (LN_R - 4.6, zt + 8.6)], 12)
    za = np.linspace(zt, zt + 8.6, m + 1)
    ra = np.interp(za, [q[1] for q in prof], [q[0] for q in prof])
    for k in range(m):                                                           # upper prisms, closing in
        parts += [lay(oct_, ra[k] - 0.45, za[k] - 0.01, ra[k] - 0.05, za[k] + 0.4), lay(oct_, ra[k] - 0.05, za[k] + 0.39, ra[k + 1] - 0.35, za[k + 1] + 0.01)]
    parts.append(rev_z([(0.0, zt + 8.0), (4.4, zt + 8.0), (4.4, zt + 9.4), (2.4, zt + 10.6), (1.6, zt + 10.6), (1.6, zt + 11.6), (2.3, zt + 12.3), (2.3, zt + 12.8), (0.0, zt + 14.0)], 64))
    parts += bolt_circle(0, 0, zt + 9.4, 3.8, 12, 0.24, 0.25)
    zc = (zb + zt) / 2
    for k in range(8):                                                           # bullseyes
        f = [along_x(rrect(-3.35, zb + 0.25, 3.35, zt - 0.25, 0.3), LN_R - 0.6, LN_R - 0.3)]
        for r in (4.9, 4.15, 3.4, 2.65, 1.9):
            ring = (circle((0, zc), r, 64) - circle((0, zc), r - 0.42, 64)) ^ rrect(-3.35, zb + 0.25, 3.35, zt - 0.25, 0.3)
            f.append(along_x(ring, LN_R - 0.31, LN_R + 0.05))
        f.append(M.sphere(3.0, 64).scale([0.24, 0.46, 0.46]).translate([LN_R - 0.32, 0, zc]))
        parts.append(union(f).rotate([0, 0, 45 * k]))
        x, y = polar(LN_R / math.cos(math.pi / 8) - 0.35, 22.5)                  # astragals: the bronze bars on the corners
        parts.append(ext_z(circle((x, y), 0.55, 16), zb - 0.4, zt + 0.6).rotate([0, 0, 45 * k]))
    for a0, z0, z1 in ((LN_R + 0.25, zb - 0.35, zb + 0.3), (LN_R + 0.25, zt - 0.3, zt + 0.35)):
        parts += [lay(oct_, LN_R - 0.4, z0 - 0.5, a0, z0 + 0.01), ext_z(oct_(a0), z0, z1)]
    chocks = [M.hull_points([(x, y, zz) for y in (-1.5, 1.5) for x, zz in ((8.3, 0.0), (11.0, 0.0), (11.0, 0.7), (8.6, 1.5), (8.3, 1.5))]).rotate([0, 0, a]) for a in (0, 90, 180, 270)]
    return skid + union(parts + chocks).translate([0, 0, h - 0.01])


@solid
def lens_pedestal():
    """The lens's iron pedestal on its skid: the fluted column on its foot, the chariot wheels between their two
    rings, the ring gear, the service door with the clockwork behind its glass, the socket ring the lens stands in."""
    h = LH_H
    parts, cuts = [_plank_skid(23.0, 23.0, h, plank=2.85)], []
    parts.append(rev_z([(0.0, h - 0.01), (8.6, h - 0.01), (8.6, h + 0.8), (7.6, h + 1.4), (6.6, h + 1.8), (5.8, h + 2.6), (5.8, h + 8.2), (8.4, h + 10.8), (8.4, h + 11.8), (7.0, h + 11.8), (7.0, h + 13.4), (8.7, h + 13.4), (8.7, h + 14.6), (LN_SOCKET + 1.6, h + 14.6), (LN_SOCKET + 1.6, h + 15.8), (LN_SOCKET, h + 15.8),
                        (LN_SOCKET, h + 14.4), (0.0, h + 14.4)], 128))
    parts += bolt_circle(0, 0, h + 0.8, 8.1, 16, 0.26, 0.3)
    for k in range(24):                                                          # flutes
        cuts.append(M.cylinder(4.4, 0.42, 0.42, 12).translate([*polar(5.95, 15 * k + 7.5), h + 3.2]))
    for k in range(16):                                                          # chariot wheels
        a = 22.5 * k
        parts.append(cyl_x(6.8, 8.3, 0, h + 12.6, 0.85, 24).rotate([0, 0, a]))
        parts.append(cyl_x(8.2, 8.6, 0, h + 12.6, 0.4, 14).rotate([0, 0, a]))
    parts.append(ext_z(gear_cs(8.95, 72, 0.4), h + 13.6, h + 14.4))
    for a in (-90, 90):                                                          # the clockwork's door
        fr = rrect(-2.0, h + 3.0, 2.0, h + 7.8, 0.4)
        m = [along_x(fr, 4.0, 6.05), along_x(fr - fr.offset(-0.45, JoinType.Miter), 6.0, 6.45)]
        g = [along_x(gear_cs(r, n, 0.25).translate((y, zz)), 5.9, 6.4) for y, zz, r, n in ((-0.45, h + 4.5, 1.0, 16), (0.65, h + 5.9, 0.75, 12), (-0.6, h + 6.7, 0.5, 10))]
        parts.append(union(m + g).rotate([0, 0, a]))
    return union(parts) - union(cuts)


LR_Z = 21.0                  # the lantern: black iron and glass below, the red roof above


@solid
def lantern_room():
    """A lighthouse's lantern off its tower: the ten-sided iron parapet with its panels and door, the glazing bars
    round the storm panes, the gallery with its railing, the ribbed roof with the ventilator ball and lightning
    rod. Black below, the roof red."""
    n = 10
    sec = lambda a: ngon(a, n)
    parts, cuts = [], []
    parts += [M.cylinder(1.4, 13.2, 13.2, 120), ext_z(sec(9.6), 1.39, 8.2), lay(sec, 9.6, 7.6, 10.1, 8.2), ext_z(sec(10.1), 8.19, 8.8), ext_z(sec(9.0), 8.7, LR_Z + 0.01), lay(sec, 9.0, LR_Z - 1.4, 10.4, LR_Z)]
    for k in range(n):                                                           # panels, panes, mullions
        a = 36 * k
        c = [box([9.4, -2.35, 2.4], [10.5, 2.35, 7.0]) - box([9.0, -2.05, 2.7], [10.5, 2.05, 6.7])]
        c += [box([8.62, -2.55, z0], [9.6, 2.55, z1]) for z0, z1 in ((9.3, 14.0), (14.5, 19.2))]
        cuts.append(union(c).rotate([0, 0, a]))
        x, y = polar(9.0 / math.cos(math.pi / n) - 0.1, 18)
        parts.append(ext_z(circle((x, y), 0.55, 16), 8.7, LR_Z - 0.4).rotate([0, 0, a]))
        parts += [bolt_z(*polar(12.0, 36 * k + 18), 1.4, 0.3, 0.3)]
    door = [box([9.5, -1.7, 1.39], [10.05, 1.7, 7.4]), box([10.0, -1.35, 4.6], [10.35, 1.35, 6.9]), box([10.0, -1.35, 1.9], [10.35, 1.35, 4.1]), boss_x(10.05, 1.2, 4.35, 0.28, 0.42, 12)]
    parts.append(union(door).rotate([0, 0, 36]))
    for k in range(20):                                                          # gallery railing: posts with knobs, two rails
        a = 18 * k
        parts.append(rev_z([(0.0, 1.3), (0.62, 1.3), (0.42, 1.7), (0.42, 5.4), (0.62, 5.6), (0.62, 6.0), (0.35, 6.4), (0.0, 6.5)], 14).translate([*polar(12.5, a), 0]))
    for z in (3.0, 5.0):
        parts.append(rev_z([(12.25, z), (12.75, z), (12.75, z + 0.5), (12.25, z + 0.5)], 120))
    z = LR_Z                                                                     # the roof
    roof = smooth([(10.4, z + 0.7), (8.4, z + 2.6), (5.8, z + 4.6), (3.2, z + 6.0), (2.0, z + 6.8)], 4)
    parts.append(ext_z(sec(10.4), z - 0.01, z + 0.71))
    parts += [lay(sec, a, z0, b, z1 + 0.01) for (a, z0), (b, z1) in zip(roof, roof[1:])]
    parts += [M.batch_hull([M.sphere(0.32, 10).translate([*polar(a / math.cos(math.pi / n), 36 * k + 18), zz]) for a, zz in seg]) for k in range(n) for seg in zip(roof[1:], roof[2:])]
    parts.append(rev_z([(0.0, z + 6.4), (2.1, z + 6.4), (2.1, z + 7.6), (1.7, z + 7.6), (1.7, z + 8.2), (2.6, z + 9.1), (2.9, z + 10.3), (2.6, z + 11.5), (1.6, z + 12.4), (0.7, z + 12.8), (0.55, z + 14.6), (0.0, z + 14.8)], 48))
    parts += rivets(2.08, z + 7.1, 16)
    return union(parts) - union(cuts)


@solid
def lamp_pallet():
    """The light station's brass on a pallet: the five-wick lamp with its chimney, the rotation clockwork in its frame
    with the weight drum, two oil cans, the fog bell with its striker."""
    h = LH_H
    parts, cuts = [_plank_skid(22.0, 22.0, h, plank=2.75)], []
    lamp = rev_z([(0.0, 0.0), (2.6, 0.0), (2.6, 0.5), (1.6, 1.1), (1.0, 1.9), (1.0, 3.0), (2.4, 4.4), (2.6, 5.4), (2.2, 6.4), (1.5, 6.9), (1.5, 7.5), (1.8, 7.8), (1.8, 8.3), (1.0, 8.4), (1.35, 9.8), (1.1, 11.6), (0.8, 13.6), (0.8, 15.4), (0.0, 15.4)], 48)
    parts.append(lamp.translate([-6.6, -6.4, h - 0.01]))
    x0, y0, z = 3.6, -6.2, h + 4.4                                               # clockwork: two plates, a drum and three wheels between
    parts.append(box([x0 - 5.2, y0 - 3.4, h - 0.01], [x0 + 5.6, y0 + 3.4, h + 1.0]))
    for s in (-1, 1):
        a, b = sorted((y0 + s * 2.2, y0 + s * 2.9))
        pl = poly([(x0 - 4.8, h + 0.9), (x0 + 5.2, h + 0.9), (x0 + 5.2, h + 3.6), (x0 + 3.0, h + 9.6), (x0 + 1.4, h + 10.6), (x0 - 1.4, h + 10.6), (x0 - 3.6, h + 9.0), (x0 - 4.8, h + 5.0)])
        parts.append(along_y(pl, a, b))
        parts += [boss_y(x, y0 + s * 2.9, zz, 0.6, s * 0.42, 18) for x, zz in ((x0 - 1.6, h + 4.0), (x0 + 2.4, h + 4.8), (x0, h + 8.4))]
        parts += [bolt_y(x, y0 + s * 2.9, zz, s, 0.24) for x, zz in ((x0 - 4.2, h + 1.6), (x0 + 4.6, h + 1.6), (x0 - 4.2, h + 4.6), (x0 + 2.4, h + 9.8), (x0 - 1.2, h + 10.0))]
    parts.append(along_y(CS.square((7.6, 7.6)).translate((x0 - 3.6, h + 0.9)) ^ poly([(x0 - 4.8, h), (x0 + 5.2, h), (x0 + 3.0, h + 7.8), (x0 - 3.6, h + 7.8)]), y0 - 2.25, y0 + 2.25))
    for xx, zz, r, nn, ya in ((x0 - 1.6, h + 4.0, 3.0, 30, -1), (x0 + 2.4, h + 4.8, 2.4, 24, 1), (x0, h + 8.4, 1.5, 16, -1)):
        parts.append(along_y(gear_cs(r, nn, 0.28).translate((xx, zz)) ^ above(h + 0.9), *sorted((y0 + ya * 2.85, y0 + ya * 3.25))))
        cuts.append(along_y(circle((xx, zz), r - 0.75, 40) - circle((xx, zz), 0.85, 24), *sorted((y0 + ya * 3.05, y0 + ya * 3.4))))
    parts.append(M.cylinder(4.6, 0.6, 0.6, 16).translate([x0, y0, h + 7.6]) + M.cylinder(0.5, 1.7, 1.7, 28).translate([x0, y0, h + 11.8]) + rev_z([(0.0, h + 11.2), (1.1, h + 11.2), (1.7, h + 11.81), (0.0, h + 11.81)], 28).translate([x0, y0, 0]))       # governor
    bell = smooth([(4.6, 0.0), (4.7, 0.4), (4.2, 1.3), (3.6, 2.8), (3.2, 4.6), (2.9, 6.0), (2.2, 6.9), (1.0, 7.3)], 5)
    parts.append(rev_z([(0.0, 0.0)] + bell + [(0.0, 7.3)], 72).translate([5.0, 5.0, h - 0.01]))                                                  # fog bell
    parts.append(along_y(cs_union([circle((5.0, h + 8.4), 1.1, 24), CS.square((2.2, 1.5)).translate((3.9, h + 7.0))]) - circle((5.0, h + 8.5), 0.5, 16), 4.5, 5.5))
    parts += [rev_z([(3.9, h + 1.4), (4.17, h + 1.4), (4.35, h + 1.6), (4.35, h + 1.8), (3.6, h + 1.8)], 72).translate([5.0, 5.0, 0])]
    can = rev_z([(0.0, 0.0), (2.1, 0.0), (2.1, 4.4), (2.25, 4.55), (2.25, 4.9), (0.8, 6.2), (0.8, 7.0), (1.05, 7.2), (1.05, 7.7), (0.0, 7.7)], 36)
    for x, y in ((-7.4, 2.4), (-7.0, 7.6)):                                      # oil cans, spouts
        parts.append(can.translate([x, y, h - 0.01]))
        parts.append(M.hull(union([M.sphere(0.55, 12).translate([x + 1.7, y, h + 2.6]), M.sphere(0.3, 12).translate([x + 3.4, y, h + 6.2])])))
        parts.append(rev_z([(1.95, h + 2.0), (2.1, h + 2.0), (2.3, h + 2.2), (2.3, h + 2.5), (1.95, h + 2.5)], 36).translate([x, y, 0]))
    parts.append(M.hull(union([M.sphere(0.4, 14).translate([-3.2, 3.0, h + 0.4]), M.sphere(0.4, 14).translate([-1.0, 9.6, h + 0.4])])) + M.sphere(1.1, 20).translate([-1.0, 9.6, h + 0.7]) ^ box([-99, -99, h - 0.01], [99, 99, 99]))      # striker
    return union(parts) - union(cuts)


def scene_lens():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, fresnel_lens(), "Cocoa Brown", (LH_H, "Turquoise"), 24.5, zd)
    _place(s, lens_pedestal(), "Cocoa Brown", (LH_H, "Gold"), 52.5, zd)
    _place(s, lantern_room(), "Black", (LR_Z, "Red"), 83.5, zd)
    _place(s, lamp_pallet(), "Cocoa Brown", (LH_H, "Gold"), 115.5, zd)
    return s


# ================================================================== 5. channel buoys
BU_H = 2.4


@solid
def bell_buoy():
    """A lighted bell buoy on its skid: the round hull with its fender, pockets, hatches and lifting eyes, the
    four-legged tower with its bracing, the bell and its four tappers, the ladder, the reflector plates, the lantern
    in its cage."""
    h = BU_H
    parts = [_plank_skid(25.4, 25.4, h, plank=2.85)]
    zd = h + 7.0
    parts.append(rev_z([(0.0, h - 0.01), (9.8, h - 0.01), (11.4, h + 1.6), (11.4, h + 3.0), (11.8, h + 3.4), (11.8, h + 4.4), (11.4, h + 4.8), (11.4, h + 5.8), (10.4, zd), (0.0, zd)], 144))
    parts += rivets(11.4, h + 2.2, 56) + rivets(11.4, h + 5.3, 56, 3.2)
    for a in (22, 202):                                                          # battery pockets, lifting eyes
        parts.append((M.cylinder(1.1, 2.1, 2.1, 40).translate([7.6, 0, zd - 0.02]) + union(bolt_circle(7.6, 0, zd + 1.06, 1.7, 8, 0.2, 0.25)) + box([6.4, -0.3, zd + 1.0], [8.8, 0.3, zd + 1.5])).rotate([0, 0, a]))
    for a in (67, 247):
        eye = along_y(cs_union([circle((9.0, zd + 0.9), 1.0, 24), CS.square((2.0, 0.95)).translate((8.0, zd - 0.05))]) - circle((9.0, zd + 1.0), 0.45, 16), -0.4, 0.4)
        parts.append(eye.rotate([0, 0, a]))
    zt = h + 23.6
    foot, head = 8.0, 3.7                                                        # the tower: legs leaning in, rings, bracing
    leg = lambda z: foot + (head - foot) * (z - zd) / (zt - zd)
    for k in range(4):
        a = 90 * k + 45
        parts.append(chain([(foot, 0, zd - 0.2, 0.72), (head, 0, zt, 0.62)], 16).rotate([0, 0, a]))
        parts.append(M.cylinder(0.6, 1.3, 1.3, 20).translate([foot, 0, zd - 0.02]).rotate([0, 0, a]))
        p = lambda z, q: (*polar(leg(z), q), z)
        for z0, z1 in ((zd + 0.4, zd + 6.8), (zd + 8.0, zd + 14.2)):             # X bracing, 45 degrees and steeper
            for u, v in ((a, a + 90), (a + 90, a)):
                mid = tuple((np.array(p(z0, u)) + np.array(p(z1, v))) / 2)
                parts.append(chain([(*p(z0, u), 0.42), (*mid, 0.42)], 12))
                parts.append(chain([(*mid, 0.42), (*p(z1, v), 0.42)], 12))
    zb = zd + 2.9                                                                # the bell on its stand
    parts.append(rev_z([(0.0, zd - 0.02), (2.4, zd - 0.02), (1.3, zd + 0.7), (1.3, zd + 1.3), (3.2, zb + 0.3)] + smooth([(3.5, zb + 0.3), (3.5, zb + 0.8), (2.9, zb + 1.9), (2.4, zb + 3.6), (2.1, zb + 4.8), (1.2, zb + 5.4)], 4) + [(0.7, zb + 5.6), (0.7, zb + 6.6), (0.0, zb + 6.9)], 64))
    for k in range(4):                                                           # tappers on their brackets
        parts.append(chain([(4.9, 0, zd, 0.5), (4.6, 0, zb - 0.2, 0.42), (4.15, 0, zb + 0.7, 0.72)], 16).rotate([0, 0, 90 * k]))
    parts.append(rev_z([(0.0, zt - 3.2), (1.2, zt - 3.2), (4.4, zt), (4.4, zt + 0.9), (0.0, zt + 0.9)], 64))                                             # top platform on its cone
    parts += bolt_circle(0, 0, zt + 0.9, 3.8, 10, 0.24, 0.3)
    for k in range(4):                                                           # reflector plates
        parts.append(M.hull_points([(x, y, z) for y in (-0.28, 0.28) for x, z in ((1.0, zt - 3.0), (1.0, zt - 7.4), (2.9, zt - 5.5), (3.0, zt - 1.6))]).rotate([0, 0, 90 * k]))
    parts.append(M.cylinder(12.0, 0.75, 0.75, 20).translate([0, 0, zb + 6.0]))
    ln = [(0.0, zt + 0.8), (2.2, zt + 0.8), (2.2, zt + 1.8), (1.7, zt + 1.8)]     # lantern: its lens in rings, the cap
    for j in range(5):
        z = zt + 1.8 + 0.72 * j
        ln += [(1.7, z), (2.02, z + 0.32), (2.02, z + 0.42), (1.7, z + 0.72)]
    ln += [(1.7, zt + 5.4), (2.4, zt + 6.1), (2.4, zt + 6.6), (1.0, zt + 7.4), (0.0, zt + 7.6)]
    parts.append(rev_z(ln, 48))
    parts += [M.cylinder(5.0, 0.36, 0.36, 12).translate([*polar(2.75, 60 * k), zt + 0.8]) for k in range(6)] + [rev_z([(2.3, zt + 5.5), (3.15, zt + 5.5), (3.15, zt + 6.1), (2.3, zt + 6.1)], 48)]
    lad = [chain([(leg(z0) / S2 + 0.2, sy * 0.95, z0, 0.3), (leg(z1) / S2 + 0.2, sy * 0.95, z1, 0.3)], 10) for sy in (-1, 1) for z0, z1 in ((zd, zt),)]
    lad += [box([leg(z) / S2 - 0.1, -0.95, z - 0.15], [leg(z) / S2 + 0.45, 0.95, z + 0.2]) for z in np.arange(zd + 1.2, zt - 0.6, 1.3)]
    parts += lad
    return union(parts)


def _number(t, r, z, cap=3.2):
    """A buoy's number on its side, facing +x, wrapped to a cylinder of radius r."""
    cs = text_cs(t, cap=cap, font="sans", grow=0.1)
    b = cs.bounds()
    m = along_x(cs.translate((-(b[0] + b[2]) / 2, z)), 0.0, r + 2)
    return m ^ (M.cylinder(99, r + 0.38, r + 0.38, 96) - M.cylinder(99, r - 0.3, r - 0.3, 96))


@solid
def can_buoys():
    """Two can buoys on a skid, flat topped, for the port side: the float with its fender bands and ballast ring, the
    can above it with its number, the reflective band, the lifting lugs."""
    h = BU_H
    parts = [_plank_skid(28.0, 14.6, h, plank=2.8)]
    for x, t, a in ((-6.9, "7", -90), (6.9, "9", 90)):
        r = 4.3
        m = [rev_z([(0.0, h - 0.01), (4.2, h - 0.01), (4.2, h + 0.8), (3.4, h + 0.8), (3.4, h + 1.6), (6.2, h + 4.4), (6.2, h + 6.0), (6.5, h + 6.3), (6.5, h + 7.0), (6.2, h + 7.3), (6.2, h + 10.6), (6.5, h + 10.9), (6.5, h + 11.6), (6.2, h + 11.9), (6.2, h + 12.8), (5.0, h + 14.0), (r, h + 14.2), (r, h + 26.4), (r + 0.3, h + 26.7), (r + 0.3, h + 27.4), (r - 0.4, h + 27.6), (0.0, h + 27.6)], 96)]
        m.append(rev_z([(r - 0.5, h + 23.2), (r, h + 23.2), (r + 0.25, h + 23.45), (r + 0.25, h + 25.2), (r - 0.5, h + 25.2)], 96))
        m += rivets(6.2, h + 9.0, 32) + rivets(r, h + 15.2, 24)
        m += [_number(t, r, h + 17.2).rotate([0, 0, a]), _number(t, r, h + 17.2).rotate([0, 0, a + 180])]
        m += [(along_y(cs_union([circle((2.6, h + 28.5), 0.95, 22), CS.square((1.9, 1.0)).translate((1.65, h + 27.5))]) - circle((2.6, h + 28.6), 0.42, 14), -0.35, 0.35)).rotate([0, 0, b]) for b in (45, 225)]
        m += [M.hull_points([(xx, y, z) for y in (-0.3, 0.3) for xx, z in ((r - 0.2, h + 14.0), (5.9, h + 13.0), (r - 0.2, h + 16.4))]).rotate([0, 0, b]) for b in (0, 90, 180, 270)]
        parts.append(union(m).translate([x, 0, 0]))
    return union(parts)


@solid
def nun_buoys():
    """Two nun buoys on a skid, with conical tops, for the starboard side: the float with its bands and ballast ring,
    the number, the reflective band, the lifting eye at the point."""
    h = BU_H
    parts = [_plank_skid(28.0, 14.6, h, plank=2.8)]
    for x, t, a in ((-6.9, "6", -90), (6.9, "8", 90)):
        r = 4.7
        m = [rev_z([(0.0, h - 0.01), (4.2, h - 0.01), (4.2, h + 0.8), (3.4, h + 0.8), (3.4, h + 1.6), (6.2, h + 4.4), (6.2, h + 6.0), (6.5, h + 6.3), (6.5, h + 7.0), (6.2, h + 7.3), (6.2, h + 10.2), (6.5, h + 10.5), (6.5, h + 11.2), (6.2, h + 11.5), (6.2, h + 12.2), (5.2, h + 13.2), (r, h + 13.4), (r, h + 20.6), (r + 0.3, h + 20.9), (r + 0.3, h + 21.4), (1.0, h + 28.6), (0.0, h + 28.6)], 96)]
        m.append(rev_z([(r - 0.5, h + 18.6), (r, h + 18.6), (r + 0.25, h + 18.85), (r + 0.25, h + 20.2), (r - 0.5, h + 20.2)], 96))
        m += rivets(6.2, h + 8.8, 32) + rivets(r, h + 14.2, 26)
        m += [_number(t, r, h + 14.9, 3.0).rotate([0, 0, a]), _number(t, r, h + 14.9, 3.0).rotate([0, 0, a + 180])]
        m.append(along_y(cs_union([circle((0, h + 29.5), 1.05, 24), CS.square((2.0, 1.4)).translate((-1.0, h + 28.1))]) - circle((0, h + 29.6), 0.45, 14), -0.4, 0.4))
        m += [M.hull_points([(xx, y, z) for y in (-0.3, 0.3) for xx, z in ((r - 0.2, h + 13.2), (5.9, h + 12.3), (r - 0.2, h + 15.6))]).rotate([0, 0, b]) for b in (0, 90, 180, 270)]
        parts.append(union(m).translate([x, 0, 0]))
    return union(parts)


def _chain_run(x0, x1, y, z, up=0):
    """A run of stud-link chain along x lying at height z: links flat and on edge in turn."""
    p, L, W, d = 1.5, 2.3, 1.55, 0.55
    m = []
    for k, x in enumerate(np.arange(x0, x1, p)):
        o = cs_union([circle((s * (L - W) / 2, 0), W / 2, 18) for s in (-1, 1)] + [CS.square((L - W, W)).translate((-(L - W) / 2, -W / 2))])
        if (k + up) % 2 == 0:
            i = o.offset(-0.42, circular_segments=14) - CS.square((0.4, 9)).translate((-0.2, -4.5))
            m.append(ext_z(o - i, 0, d + 0.35).translate([x, y, z]))
        else:
            m.append(along_y(o ^ above(-W / 2 + 0.22), -d / 2, d / 2).translate([x, y, z + W / 2 - 0.22]) + box([x - L / 2 + 0.35, y - d / 2, z], [x + L / 2 - 0.35, y + d / 2, z + 0.4]))
    return union(m)


@solid
def sinker_pallet():
    """The buoys' moorings on a skid: three concrete sinkers with their cast-in eyes, two layers of chain faked down
    beside them, a row of shackles."""
    h = BU_H
    parts = [_plank_skid(28.0, 24.0, h, plank=2.8)]
    for x in (-8.8, 0.0, 8.8):
        parts.append(M.hull(union([box([x - 4.0, 2.6, h - 0.01], [x + 4.0, 10.8, h + 0.4]), box([x - 3.5, 3.1, h + 5.4], [x + 3.5, 10.3, h + 5.8])])))
        parts.append(along_x(cs_union([circle((6.7, h + 6.6), 1.6, 32) ^ above(h + 5.7), CS.square((3.2, 0.95)).translate((5.1, h + 5.7))]) - circle((6.7, h + 6.7), 0.85, 20), x - 0.55, x + 0.55))
        parts += [box([x - 1.5, 5.4, h + 5.7], [x + 1.5, 8.0, h + 6.0])]
    for t in range(2):
        for j in range(6 - t):
            parts.append(_chain_run(-12.6 + 0.4 * t, 12.6, -10.2 + 1.95 * j + 0.97 * t, h - 0.02 + 1.0 * t, j + t))
    for k in range(5):                                                           # shackles
        x = -9.0 + 4.5 * k
        sh = (circle((0, 0), 1.25, 28) - circle((0, 0), 0.72, 20)) ^ above(-0.2)
        parts.append(ext_z(cs_union([sh, CS.square((0.55, 1.4)).translate((-1.25, -1.5)), CS.square((0.55, 1.4)).translate((0.7, -1.5)), CS.square((3.3, 0.6)).translate((-1.65, -1.7))]), h - 0.01, h + 0.8).translate([x, 1.1, 0]))
    return union(parts)


def scene_buoys():
    L = ft(40.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, bell_buoy(), "Cocoa Brown", (BU_H, "Red"), 21.5, zd)
    _place(s, can_buoys(), "Cocoa Brown", (BU_H, "Green"), 52.5, zd)
    _place(s, nun_buoys(), "Cocoa Brown", (BU_H, "Red"), 84.5, zd)
    _place(s, sinker_pallet(), "Cocoa Brown", (BU_H, "Gray"), 117.5, zd)
    return s


# ================================================================== 6. diving gear
DV_H = 2.4


@solid
def diving_bell():
    """A deep-sea diving sphere in its cradle on a skid: three observation windows with their bolted rings, the
    entrance hatch with its ten nuts and wing bolt behind, the searchlight, the lifting shackle and cable socket on
    top, the skid runners."""
    h, r = DV_H, 8.6
    zc = h + 1.4 + r / S2 + 1.2
    parts = [_plank_skid(22.6, 22.6, h, plank=2.85)]
    parts.append(rev_z([(0.0, h - 0.01), (8.2, h - 0.01), (8.2, h + 1.0), (r / S2 + 0.7, h + 1.6), (r / S2 + 0.7, zc - r / S2 + 0.6), (0.0, zc - r / S2 + 0.6)], 96))
    parts += bolt_circle(0, 0, h + 1.0, 7.7, 12, 0.26, 0.3)
    parts.append(M.sphere(r, 160).translate([0, 0, zc]) ^ box([-99, -99, zc - r / S2 - 0.02], [99, 99, 99]))
    for a, z, rr in ((-90, 1.0, 1.9), (-52, 1.0, 1.7), (-128, 1.0, 1.7)):        # windows: ring, bolts, sunk glass
        x = math.sqrt(r * r - 1.0 - rr * rr) - 0.25
        w = boss_x(x, 0, zc + z, rr, 1.5, 48) - cyl_x(x + 1.1, x + 3, 0, zc + z, rr * 0.5, 32)
        w = union([w] + [bolt_x(x + 1.5, dy, zc + z + dz, 1, 0.22) for dy, dz in (polar(rr * 0.77, 45 * k + 22.5) for k in range(8))])
        parts.append(w.rotate([0, 0, a]))
    x = math.sqrt(r * r - 3.4 ** 2) - 0.3                                        # hatch
    hatch = [boss_x(x, 0, zc + 1.1, 3.4, 1.6, 64), boss_x(x + 1.55, 0, zc + 1.1, 1.0, 0.7, 28), box([x + 2.1, -1.9, zc + 0.8], [x + 2.55, 1.9, zc + 1.4])]
    hatch += [cyl_x(x + 1.5, x + 2.2, *(np.array(polar(2.7, 36 * k)) + np.array([0, zc + 1.1])), 0.4, 6) for k in range(10)]
    parts.append(union(hatch).rotate([0, 0, 90]))
    for a in (0, 180):                                                           # side lugs with their eyes
        parts.append(M.hull_points([(xx, y, z) for y in (-0.8, 0.8) for xx, z in ((r - 0.8, zc - 0.4), (r - 1.2, zc + 3.4), (r + 1.2, zc + 1.6), (r + 1.2, zc + 2.4))]).rotate([0, 0, a]) - along_y(circle((r + 0.5, zc + 1.9), 0.38, 14), -9, 9).rotate([0, 0, a]))
    zt = zc + r
    parts.append(rev_z([(0.0, zt - 1.4), (3.4, zt - 1.4), (3.4, zt - 0.1), (2.6, zt + 0.5), (1.6, zt + 0.5), (1.6, zt + 1.6), (1.1, zt + 2.2), (1.1, zt + 4.6), (0.0, zt + 4.6)], 48))
    parts += bolt_circle(0, 0, zt + 0.3, 2.95, 10, 0.24, 0.3)
    parts += [rev_z([(0.8, z - 0.35), (1.1, z - 0.35), (1.45, z), (1.45, z + 0.3), (0.8, z + 0.3)], 32) for z in (zt + 2.9, zt + 3.9)]
    parts.append((rev_z([(0.0, 0.0), (0.9, 0.0), (0.9, 1.2), (1.35, 1.7), (1.35, 2.9), (0.9, 3.3), (0.0, 3.3)], 28)).translate([3.4, -3.6, zc + 6.3]))                              # searchlight
    return union(parts)


@solid
def recompression_chamber():
    """A recompression chamber on its skid: the welded shell with its stiffening rings and domed end, the door at the
    other end on its hinge with the locking dogs, two side windows a side, the medical lock, the gauge board and
    manifold, the air pipes along the top."""
    h = DV_H
    z, r = h + 8.6, 6.8
    parts = [_plank_skid(47.0, 19.0, h, plank=2.95)]
    parts.append(along_x(circle((0, z), r, 144), -17.0, 16.0) ^ box([-99, -99, z - r / S2], [99, 99, 99]))
    for x in (-13.0, 0.0, 12.4):                                                 # saddles
        parts.append(along_x(poly([(-7.6, h - 0.01), (7.6, h - 0.01), (7.6, h + 1.0), (r / S2 + 0.9, z - r / S2 + 0.9), (-r / S2 - 0.9, z - r / S2 + 0.9), (-7.6, h + 1.0)]), x - 1.5, x + 1.5))
        parts += [bolt_z(x, s * 7.0, h + 1.0, 0.3, 0.35) for s in (-1, 1)]
    parts.append(box([-16.6, -r / S2, h - 0.01], [15.6, r / S2, z - r / S2 + 0.02]))
    for x in (-16.6, -8.6, -4.4, 4.4, 8.8, 15.0):                                # stiffening rings
        parts.append(along_x((circle((0, z), r + 0.55, 144) - circle((0, z), r - 0.3, 96)) ^ above(z - r / S2), x - 0.45, x + 0.45))
    dome = M.sphere(r, 120).scale([0.45, 1.0, 1.0]).translate([-17.0, 0, z]) ^ box([-99, -99, z - r / S2], [-16.9, 99, 99])
    parts += [dome, M.hull_points([(x, y, zz) for x, w in ((-17.0, r / S2), (-18.4, r / S2 - 0.9)) for y in (-w, w) for zz in (h - 0.01, z - r / S2 + 0.02)])]
    parts.append(along_x((circle((0, z), r + 0.8, 144)) ^ above(z - r / S2), 15.9, 17.2) + box([15.9, -r / S2 - 0.8, h - 0.01], [17.2, r / S2 + 0.8, z - r / S2 + 0.02]))         # door frame
    parts += [boss_x(17.15, 0, z + 0.2, 4.4, 0.44, 72), boss_x(17.55, 0, z + 0.2, 3.7, 0.44, 72), boss_x(17.95, 0, z + 0.2, 0.9, 0.44, 24)]
    parts += [along_x(spinbar(k, (0, z + 0.2)), 17.9, 18.3) for k in range(4)]
    parts += [box([17.1, y - 0.6, zz - 0.5], [17.9, y + 0.6, zz + 0.5]) ^ M.hull_points([(xx, yy, q) for xx, q in ((17.1, zz - 1.4), (17.1, zz + 0.5), (17.9, zz - 0.5), (17.9, zz + 0.5)) for yy in (y - 0.6, y + 0.6)]) for y, zz in (polar(5.4, a, (0, z + 0.2)) for a in (20, 65, 115, 160, 200, 340))]
    for s in (-1, 1):                                                            # windows
        for x in (-6.5, 6.6):
            w = boss_y(x, s * (r - 0.7), z + 1.6, 1.9, s * 1.5, 44) - cyl_y(*sorted((s * (r + 0.4), s * 20)), x, z + 1.6, 1.05, 32)
            w = union([w] + [bolt_y(x + dx, s * (r + 0.8), z + 1.6 + dz, s, 0.2) for dx, dz in (polar(1.5, 45 * k + 22.5) for k in range(8))])
            parts.append(w)
    parts.append(union([boss_y(0.0, -(r - 0.9), z + 0.6, 1.7, -1.9, 40), boss_y(0.0, -(r + 1.0), z + 0.6, 1.2, -0.44, 32)]))                                                         # medical lock
    gb = [box([-12.4, r - 1.6, z - 2.4], [-9.4, r + 0.6, z + 3.6]) ^ M.hull_points([(x, y, q) for x in (-12.4, -9.4) for y, q in ((r - 2.0, z - 2.4), (r - 2.0, z + 3.6), (r + 0.6, z - 0.2), (r + 0.6, z + 3.6))])]           # gauge board
    gb += [boss_y(-11.6 + 1.4 * i, r + 0.6, z + 2.6 - 1.5 * j, 0.52, 0.42, 18) for i in range(2) for j in range(2)]
    parts += gb
    for y in (-1.6, 1.6):                                                        # pipes along the top, valves
        zz = z + math.sqrt((r + 0.55) ** 2 - y * y)
        parts.append(along_x(cs_union([circle((y, zz + 0.1), 0.42, 16), CS.square((0.7, 1.2)).translate((y - 0.35, zz - 1.2))]), -15.4, 14.4))
        for x in (-10.8, 2.0, 10.8):
            parts.append(rev_z([(0.0, zz - 0.4), (0.75, zz - 0.4), (0.75, zz + 1.1), (0.3, zz + 1.4), (0.3, zz + 1.8), (0.95, zz + 2.4), (0.95, zz + 2.7), (0.0, zz + 2.7)], 20).translate([x + 0.6 * y, y, 0]))
    return union(parts)


def spinbar(k, c):
    """One spoke of a dogging wheel, as a section about c."""
    return CS.square((0.55, 5.4)).translate((-0.275, -2.7)).rotate(45 * k).translate(c)


@solid
def helmet_pallet():
    """The divers' copper on a pallet: six hard-hat helmets on their breastplates with their grilled windows, the
    wing-nutted studs and the exhaust valve, and the hand air pump with its two flywheels."""
    h = DV_H
    parts = [_plank_skid(24.0, 24.0, h, plank=2.95)]
    z0 = h - 0.01
    H = [rev_z([(0.0, 0.0), (3.2, 0.0), (3.2, 0.5), (2.9, 0.9), (2.0, 1.7), (1.75, 1.9), (1.75, 2.3), (2.1, 2.65), (2.1, 3.0), (1.75, 3.2), (1.75, 3.5)] + [(2.35 * math.cos(math.radians(a)), 5.0 + 2.35 * math.sin(math.radians(a))) for a in np.linspace(-41, 90, 16)], 56)]
    H += [M.cylinder(0.75, 0.26, 0.2, 8).translate([*polar(2.75, 30 * k + 15), 0.7]) for k in range(12)]
    for a, z in ((0, 5.0), (75, 5.0), (-75, 5.0)):                               # windows with their guards
        w = [boss_x(1.75, 0, z, 1.0, 0.95, 28) - cyl_x(2.45, 4, 0, z, 0.68, 24)] + [box([2.3, y - 0.11, z - 0.7], [2.7, y + 0.11, z + 0.7]) for y in (-0.3, 0.3)]
        H.append(union(w).rotate([0, 0, a]))
    H.append(union([M.cylinder(0.7, 0.75, 0.75, 24).translate([0, 0, 0.35]), M.cylinder(0.95, 0.35, 0.35, 12)]).rotate([0, 48, 0]).translate([1.3, 0, 6.5]))
    H += [boss_x(-1.8, 0, 4.6, 0.55, -0.85, 18), boss_x(-1.55, 1.4, 4.3, 0.45, -0.6, 14)]
    H = union(H)
    for i in range(3):
        for j in range(2):
            parts.append(H.rotate([0, 0, -90 + (180 if j else 0) + (i - 1) * 14]).translate([(i - 1) * 7.3, -8.0 + 7.4 * j, z0]))
    x0, y0 = 0.0, 7.4                                                            # the pump in its chest, a flywheel at each end
    parts.append(box([x0 - 5.4, y0 - 3.0, z0], [x0 + 5.4, y0 + 3.0, h + 6.2]))
    parts.append(M.hull(union([box([x0 - 5.4, y0 - 3.0, h + 5.4], [x0 + 5.4, y0 + 3.0, h + 5.5]), box([x0 - 5.8, y0 - 3.4, h + 5.9], [x0 + 5.8, y0 + 3.4, h + 6.4])])))
    parts += [box([x0 + dx - 1.9, y0 + 2.9, h + 1.0], [x0 + dx + 1.9, y0 + 3.3, h + 4.6]) for dx in (-2.5, 2.5)] + [boss_y(x0 + dx, y0 + 3.3, h + 2.8, 0.75, 0.42, 20) for dx in (-2.5, 2.5)]
    parts += [M.cylinder(1.6, 1.0, 1.0, 24).translate([x0 + dx, y0, h + 6.3]) for dx in (-2.4, 0.0, 2.4)] + [M.cylinder(0.5, 1.25, 1.25, 24).translate([x0 + dx, y0, h + 7.8]) for dx in (-2.4, 0.0, 2.4)]
    for s in (-1, 1):
        a, b = sorted((x0 + s * 7.2, x0 + s * 8.4))
        w = blocked(a, b, 3.7, y0, h + 4.2, z0, 0.6)
        f = x0 + s * 8.4
        w = w - union([along_x(CS([np.array([polar(2.95, q, (y0, h + 4.2)) for q in np.linspace(60 * k + 10, 60 * k + 50, 6)] + [polar(0.95, q, (y0, h + 4.2)) for q in np.linspace(60 * k + 42, 60 * k + 18, 3)])]), *sorted((f - s * 0.45, f + s))) for k in range(6)])
        parts += [w, blocked(*sorted((x0 + s * 5.3, x0 + s * 7.3)), 0.8, y0, h + 4.2, z0, 0.9), boss_x(f, y0, h + 4.2, 0.6, s * 0.42, 18)]
        parts.append(union([boss_x(f, y0 + 2.6, h + 5.4, 0.45, s * 0.85, 14)]))
    return union(parts)


@solid
def dive_stage():
    """The rest of the outfit on a skid: the diver's stage with its grating, rails and bail, three coils of air hose
    and a stack of lead weights."""
    h = DV_H
    parts, cuts = [_plank_skid(24.0, 22.6, h, plank=2.95)], []
    z0 = h - 0.01
    cx, cy = -5.6, -4.8                                                          # stage
    parts.append(box([cx - 5.0, cy - 5.0, z0], [cx + 5.0, cy + 5.0, h + 0.9]))
    cuts += [box([cx - 4.4, cy - 4.2 + 1.2 * k, h + 0.5], [cx + 4.4, cy - 4.2 + 1.2 * k + 0.6, h + 2]) for k in range(8)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(M.cylinder(12.0, 0.62, 0.62, 16).translate([cx + sx * 4.3, cy + sy * 4.3, h + 0.8]))
        for z in (h + 4.6, h + 8.4, h + 12.2):
            parts.append(along_y(cs_union([circle((cx + sx * 4.3, z), 0.5, 14)]), cy - 4.3, cy + 4.3))
            parts += [M.hull_points([(cx + sx * 4.3 + d, cy + sy * 4.3, zz) for d in (-0.4, 0.4) for zz in (z - 2.6, z)] + [(cx + sx * 4.3 + d, cy + sy * 1.7, z) for d in (-0.4, 0.4)]) for sy in (-1, 1)]
    for sy in (-1, 1):
        parts.append(chain([(cx - 4.3, cy + sy * 4.3, h + 12.4, 0.62), (cx, cy + sy * 0.6, h + 17.6, 0.62)], 14))
        parts.append(chain([(cx + 4.3, cy + sy * 4.3, h + 12.4, 0.62), (cx, cy + sy * 0.6, h + 17.6, 0.62)], 14))
    parts.append(along_y(cs_union([circle((cx, h + 18.4), 1.35, 28)]) - circle((cx, h + 18.6), 0.6, 16), cy - 0.6, cy + 0.6))
    for x, y, n in ((5.6, -5.6, 5), (6.2, 5.0, 4), (-6.4, 6.2, 3)):              # hose coils
        for j in range(n):
            for rr in (2.0, 3.15, 4.3):
                parts.append(M.revolve(CS.circle(0.68, 18).translate((rr, 0.0)), 72).translate([x, y, h + 0.52 + 1.02 * j]) ^ box([-99, -99, z0], [99, 99, 99]))
        parts.append(rev_z([(2.0, z0), (4.3, z0), (4.3, h + 1.02 * n - 0.5), (2.0, h + 1.02 * n - 0.5)], 72).translate([x, y, 0]))                                                                     # no hollows between the turns
        parts += [box([1.4, -0.35, z0], [5.05, 0.35, h + 1.02 * n + 0.35]).rotate([0, 0, 120 * k + 20]).translate([x, y, 0]) for k in range(3)]
    for k in range(3):                                                           # lead weights
        parts.append(ext_z(rrect(-0.9, 6.6, 1.5, 10.2, 0.4), h + 0.95 * k - 0.01, h + 0.95 * k + 0.85) + ext_z(rrect(-0.7, 6.8, 1.3, 10.0, 0.3), h + 0.95 * k + 0.8, h + 0.95 * k + 0.96))
    return union(parts) - union(cuts)


def scene_diving():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, diving_bell(), "Cocoa Brown", (DV_H, "Sunflower Yellow"), 17.0, zd)
    _place(s, recompression_chamber(), "Cocoa Brown", (DV_H, "Silver"), 55.5, zd)
    _place(s, helmet_pallet(), "Cocoa Brown", (DV_H, "Copper Brown Metallic"), 95.0, zd)
    _place(s, dive_stage(), "Cocoa Brown", (DV_H, "Titan Gray"), 122.0, zd)
    return s


SCENES = {"lens": scene_lens, "buoys": scene_buoys, "diving": scene_diving}
