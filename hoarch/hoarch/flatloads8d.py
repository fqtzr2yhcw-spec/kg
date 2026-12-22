"""Flatcar loads: the showpiece batch, continued (LOADS_SHOWPIECE.md): the observatory and the laboratory. Made for
the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no maker's, agency's or
university's marks."""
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
from .flatloads8 import chain
from .flatloads8c import spokes
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


# ================================================================== 10. observatory telescope
TE_H = 2.4


@solid
def refractor_tube():
    """The tube of a great refracting telescope in its cradles on a skid: the riveted tapering tube, the lens cell with
    its cover and dew cap at one end, the breech with its focusing wheels, position circle and eyepiece at the other,
    two finder telescopes along the top, the saddle where the mount takes it."""
    h = TE_H
    z = h + 8.0
    parts = [_plank_skid(94.0, 17.0, h, plank=2.95)]
    hb = h + 1.0

    def tube(x0, x1, r0, r1, n=10):
        q = np.linspace(x0, x1, n + 1)
        r = np.linspace(r0, r1, n + 1)
        return [M.hull(union([blocked(a, a + 0.02, ra, 0, z, z - ra / S2 - 0.01, 0.7071), blocked(b, b + 0.02, rb, 0, z, z - rb / S2 - 0.01, 0.7071)])) for a, b, ra, rb in zip(q, q[1:], r, r[1:])]
    parts += tube(-34.0, 0.0, 3.7, 5.0) + tube(0.0, 34.0, 5.0, 4.4)
    R = lambda x: float(np.interp(x, [-34.0, 0.0, 34.0], [3.7, 5.0, 4.4]))
    for x in (-26.0, 0.0, 26.0):                                                 # cradles
        r = R(x)
        parts.append(along_x(poly([(-7.0, h - 0.01), (7.0, h - 0.01), (7.0, hb), (r / S2 + 1.0, z - r / S2 + 1.0), (-r / S2 - 1.0, z - r / S2 + 1.0), (-7.0, hb)]), x - 1.5, x + 1.5))
        parts.append(along_x((circle((0, z), r + 0.45, 96) - circle((0, z), r - 0.3, 72)) ^ above(z - r / S2), x - 1.0, x + 1.0))
        parts += [bolt_z(x, s * 6.4, hb, 0.32, 0.4) for s in (-1, 1)]
    parts.append(M.hull_points([(x, y, zz) for x, r in ((-33.0, R(-33)), (0.0, R(0))) for y in (-r / S2, r / S2) for zz in (h - 0.01, z - r / S2 + 0.02)]))       # filled under the tube between them
    parts.append(M.hull_points([(x, y, zz) for x, r in ((0.0, R(0)), (33.0, R(33))) for y in (-r / S2, r / S2) for zz in (h - 0.01, z - r / S2 + 0.02)]))
    for x in np.arange(-31.0, 32.0, 6.2):                                        # riveted joints
        if min(abs(x - q) for q in (-26, 0, 26)) < 1.8:
            continue
        r = R(x)
        parts.append(along_x((circle((0, z), r + 0.18, 96) - circle((0, z), r - 0.3, 72)) ^ above(z - r / S2), x - 0.7, x + 0.7))
        parts += [M.cylinder(0.35, 0.2, 0.14, 8).translate([0, 0, r + 0.1]).rotate([90 - a, 0, 0]).translate([x, 0, z]) for a in np.arange(-24, 205, 14.0)]
    for x0, x1, r in ((33.6, 35.4, 5.6), (35.3, 42.6, 5.0), (42.5, 43.9, 5.5)):  # cell, dew cap, cover
        parts.append(blocked(x0, x1, r, 0.0, z, h - 0.01, 0.62))
    parts += [bolt_x(43.9, dy, z + dz, 1, 0.26) for dy, dz in (polar(4.9, 30 * k + 15) for k in range(12)) if dz > -3.6] + [boss_x(43.9, 0, z, 1.4, 0.44, 28)]
    parts += [bolt_x(33.6, dy, z + dz, -1, 0.22) for dy, dz in (polar(5.15, 24 * k + 12) for k in range(15)) if dz > -3.4]
    for x0, x1, r in ((-36.4, -33.8, 4.8), (-38.8, -36.3, 2.9), (-41.2, -38.7, 1.9), (-43.0, -41.1, 1.2)):                                             # breech, drawtube, eyepiece
        parts.append(blocked(x0, x1, r, 0.0, z, h - 0.01, 0.62))
    parts.append(along_x((gear_cs(5.2, 72, 0.3).translate((0, z)) ^ above(z - 2.6)), -35.6, -34.9))                                                    # position circle
    for a in (35, 90, 145):                                                      # focusing wheels and clamp rods
        y, dz = polar(3.7, a, (0, 0))
        parts.append(along_x((circle((y, z + dz), 1.25, 32) - spokes((y, z + dz), 0.4, 0.95, 4, 16.0)) if a == 90 else circle((y, z + dz), 0.85, 20), -36.85, -36.35))
        parts.append(cyl_x(-36.9, -36.0, y, z + dz, 0.4, 14))
    for y, x0, x1, r in ((-2.3, -30.0, -6.0, 1.15), (2.3, -30.0, -14.0, 0.85)):  # finders on their brackets
        zf = z + 5.0 + 1.5
        body = [cyl_x(x0, x1, y, zf, r, 28), cyl_x(x1 - 0.1, x1 + 1.6, y, zf, r + 0.3, 28), cyl_x(x0 - 1.6, x0 + 0.1, y, zf, r * 0.6, 20)]
        for m, rr, a, b in ((body[0], r, x0, x1), (body[1], r + 0.3, x1 - 0.1, x1 + 1.6), (body[2], r * 0.6, x0 - 1.6, x0 + 0.1)):
            parts += [m, box([a, y - 0.45, z + 2.0], [b, y + 0.45, zf])]
        parts += [along_x(cs_union([circle((y, zf), r + 0.35, 28) ^ above(zf - r * 0.6), poly([(y - 0.8, z + 2.0), (y + 0.8, z + 2.0), (y + 0.8, zf), (y - 0.8, zf)])]), x, x + 0.9) for x in (x0 + 2.0, x1 - 2.6)]
    parts.append(box([-3.4, -2.6, z + 4.0], [3.4, 2.6, z + 5.9]))                # saddle
    parts += [bolt_z(x, y, z + 5.9, 0.36, 0.45) for x in (-2.6, 0.0, 2.6) for y in (-1.9, 1.9)]
    return union(parts)


@solid
def telescope_mount():
    """The telescope's equatorial mount on a skid: the iron pier with its door and foot bolts, the head set over to 45
    degrees with the polar axis through it, the driving wheel and its clock, the declination axis turned up square to
    it with its graduated circle and the saddle the tube bolts to, the counterweights stacked alongside."""
    h = TE_H
    parts, cuts = [_plank_skid(28.0, 24.0, h, plank=2.95)], []
    cx = -4.0
    sq = lambda a: rrect(-a, -a, a, a, 1.0)
    pier = [ext_z(sq(6.2), h - 0.01, h + 1.2), M.hull(union([ext_z(sq(5.4), h + 1.1, h + 1.2), ext_z(sq(3.9), h + 11.4, h + 11.5)])), M.hull(union([ext_z(sq(3.9), h + 11.4, h + 11.5), ext_z(sq(4.6), h + 12.2, h + 13.0)]))]
    parts += [m.translate([cx, 0, 0]) for m in pier]
    parts += [bolt_z(cx + sx * 5.5, sy * 5.5, h + 1.2, 0.4, 0.5) for sx in (-1, 1) for sy in (-1, 1)]
    for s in (-1, 1):                                                            # panels, a clock door on one side
        f = lambda z: 5.4 - 1.5 * (z - h - 1.2) / 10.2
        p = [(x, s * (f(z) + d), z) for d in (-0.35, 1.0) for x, z in ((-3.2, h + 2.6), (3.2, h + 2.6), (2.3, h + 10.0), (-2.3, h + 10.0))]
        q = [(x, s * (f(z) + d), z) for d in (-0.6, -0.12) for x, z in ((-2.7, h + 3.1), (2.7, h + 3.1), (1.9, h + 9.5), (-1.9, h + 9.5))]
        cuts.append((M.hull_points(p) - M.hull_points(q)).translate([cx, 0, 0]))
        parts.append(boss_y(cx + 1.6, s * (f(h + 6.4) - 0.1), h + 6.4, 0.35, s * 0.44, 14))
    # the head: everything about the polar axis, which rises at 45 degrees towards +x
    a0 = np.array([cx - 1.0, 0.0, h + 14.4])
    ax = lambda m, d=0.0: m.rotate([0, 45, 0]).translate(list(a0 + d * np.array([1, 0, 1]) / S2))
    parts.append(M.hull_points([(cx + x, y, h + 12.9) for x in (-4.0, 4.4) for y in (-3.6, 3.6)] + [(cx + x, y, h + zz) for x, zz in ((-4.4, 15.0), (1.6, 18.6), (4.4, 16.4)) for y in (-3.0, 3.0)]))
    keep = box([-99, -99, h + 12.9], [99, 99, 99])
    under = lambda q, r, s: along_y(poly([(q[0] - s * 40, q[2] - 40 - r * S2), (q[0] + s * 40, q[2] + 40 - r * S2), (q[0] + s * 40, q[2] - 90), (q[0] - s * 40, q[2] - 90)]), -40, 40)      # what hangs below an axis's own 45 degree line
    parts += [ax(M.cylinder(13.0, 2.7, 2.7, 48), -3.0) ^ keep]
    parts += [((ax(M.cylinder(1.6, 4.6, 4.6, 72), 4.4) + ax(ext_z(gear_cs(5.0, 60, 0.35), 0.0, 0.9), 4.75)) - under(a0, 2.7, 1)) ^ keep]                                              # driving wheel, its teeth on top
    top = a0 + 10.0 * np.array([1, 0, 1]) / S2                                   # the declination axis, turned up square to it for the trip
    dc = lambda m, d=0.0: m.rotate([0, -45, 0]).translate(list(top + d * np.array([-1, 0, 1]) / S2))
    parts.append(M.sphere(3.5, 48).translate(list(top)) - under(top, 2.7, 1) - under(top, 2.7, -1))
    circle_ = [M.cylinder(0.9, 4.8, 4.8, 96)] + [box([4.0, -0.09, 0.85], [4.7, 0.09, 1.15]).rotate([0, 0, 10 * k]) for k in range(36)] + [M.cylinder(1.3, 2.9, 2.9, 48)]
    dec = [dc(M.cylinder(9.4, 2.2, 2.2, 48), -0.4), dc(union(circle_), 3.0), dc(ext_z(rrect(-4.2, -3.2, 4.2, 3.2, 0.6), 0.0, 1.5), 8.9)]
    dec += [dc(bolt_z(x, y, 0.0, 0.4, 0.45), 10.4) for x in (-3.2, 0.0, 3.2) for y in (-2.3, 2.3)]
    parts.append(union(dec) - under(top, 2.2, -1))
    x1 = 9.4                                                                     # the driving clock on its own stand, its governor
    parts.append(box([x1 - 3.0, -9.6, h - 0.01], [x1 + 3.0, -4.0, h + 5.4]) + box([x1 - 3.4, -10.0, h - 0.01], [x1 + 3.4, -3.6, h + 0.8]) + box([x1 - 3.3, -9.9, h + 5.35], [x1 + 3.3, -3.7, h + 5.9]))
    parts += [along_y(gear_cs(r, n, 0.25).translate((x1 + dx, h + zz)), -9.98, -9.5) for dx, zz, r, n in ((-1.0, 2.8, 1.5, 20), (1.2, 3.8, 1.0, 14))]
    parts.append(M.cylinder(2.6, 0.5, 0.5, 14).translate([x1, -6.8, h + 5.8]) + rev_z([(0.0, h + 6.6), (0.5, h + 6.6), (1.7, h + 7.8), (1.7, h + 8.3), (0.0, h + 8.3)], 28).translate([x1, -6.8, 0]))
    parts += [M.cylinder(7.0, 1.7, 1.7, 32).translate([x1, 6.4, h - 0.01])] + [rev_z([(1.6, q - 0.3), (1.7, q - 0.3), (2.0, q), (2.0, q + 0.5), (1.6, q + 0.5)], 32).translate([x1, 6.4, 0]) for q in (h + 1.8, h + 3.6, h + 5.4)] + [M.cylinder(1.2, 0.5, 0.5, 12).translate([x1, 6.4, h + 6.9])]
    return union(parts) - union(cuts)


@solid
def mirror_blank():
    """A reflecting telescope's glass mirror blank travelling face down on its padded crib: the ribbed back with its
    pockets in rings, the center hole and its collar, the lifting band with its turnbuckles, the timber chocks."""
    h = TE_H
    R = 13.0
    parts, cuts = [_plank_skid(28.4, 28.4, h, plank=2.85)], []
    parts.append(rev_z([(2.2, h - 0.01), (R - 0.5, h - 0.01), (R, h + 0.5), (R, h + 4.6), (R - 0.3, h + 4.9), (2.2, h + 4.9)], 200))
    parts.append(rev_z([(1.7, h - 0.01), (3.0, h - 0.01), (3.0, h + 5.3), (1.7, h + 5.3)], 64))
    p = 3.05                                                                     # hexagonal pockets in the back
    for i in range(-6, 7):
        for j in range(-6, 7):
            x, y = p * (i + 0.5 * (j % 2)), p * j * math.sqrt(3) / 2
            if math.hypot(x, y) < R - 1.35 and math.hypot(x, y) > 4.2:
                cuts.append(M.cylinder(9, 1.52, 1.52, 6).rotate([0, 0, 30]).translate([x, y, h + 1.6]))
    parts.append(rev_z([(R - 0.4, h + 1.7), (R, h + 1.7), (R + 0.3, h + 2.0), (R + 0.3, h + 3.2), (R - 0.4, h + 3.2)], 200))        # band
    for a in (45, 135, 225, 315):
        parts.append((box([R - 0.3, -1.6, h + 1.6], [R + 1.0, 1.6, h + 3.4]) ^ M.hull_points([(x, y, z) for y in (-1.6, 1.6) for x, z in ((R - 0.5, h + 0.2), (R - 0.5, h + 3.4), (R + 1.0, h + 1.7), (R + 1.0, h + 3.4))])).rotate([0, 0, a]))
        parts += [bolt_x(R + 1.0, y, h + 2.5, 1, 0.26).rotate([0, 0, a]) for y in (-1.0, 1.0)]
    return union(parts) - union(cuts)


def scene_telescope():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, refractor_tube(), "Cocoa Brown", (TE_H, "Light Gray"), 54.5, zd)
    _place(s, telescope_mount(), "Cocoa Brown", (TE_H, "Marine Blue"), 120.5, zd)
    _place(s, mirror_blank(), "Cocoa Brown", (TE_H, "Turquoise"), 153.5, zd)
    return s


# ================================================================== 11. radar
RD_H = 2.4


@solid
def radar_dish():
    """A tracking radar's dish lying face up on its shipping ring: the paraboloid with its panel joints, the rolled rim
    with its bolts, the feed horn on its post, the ribs of the back frame running down to the hub."""
    h = RD_H
    R = 13.4
    zr = h + 9.6
    f = 8.6
    z1 = zr - 0.7 - (R - 6.2)                                                    # the bowl's back: 45 degrees, over 1 mm behind its face
    parts, cuts = [_plank_skid(25.4, 25.4, h, plank=2.85)], []
    inner = [(r, zr - R * R / (4 * f) + r * r / (4 * f)) for r in np.linspace(R - 0.7, 0.0, 18)]
    parts.append(rev_z([(0.0, h - 0.01), (6.2, h - 0.01), (6.2, z1), (R, zr - 0.7), (R + 0.35, zr - 0.35), (R + 0.35, zr + 1.5), (R - 0.7, zr + 1.5)] + inner, 180))
    parts += bolt_circle(0, 0, zr + 1.5, R - 0.2, 40, 0.22, 0.28)
    zi = lambda r: zr - R * R / (4 * f) + r * r / (4 * f)
    for k in range(12):                                                          # panel joints
        cuts.append(union([M.hull_points([(r, w, zi(r) + d) for w in (-0.08, 0.08) for r in (a, b) for d in (-0.16, 0.5)]) for a, b in zip(np.linspace(2.6, R - 0.8, 7), np.linspace(2.6, R - 0.8, 7)[1:])]).rotate([0, 0, 30 * k]))
    cuts.append(rev_z([(7.92, zi(8) - 0.16), (8.08, zi(8) - 0.16), (8.08, zi(8) + 0.5), (7.92, zi(8) + 0.5)], 120))
    for k in range(16):                                                          # ribs under it
        parts.append(M.hull_points([(r, w, z) for w in (-0.35, 0.35) for r, z in ((5.8, h - 0.01), (8.2, h - 0.01), (8.2, h + 0.7), (12.9, zr - 1.5), (12.6, zr - 0.6), (5.8, z1 + 0.3))]).rotate([0, 0, 22.5 * k]) ^ M.cylinder(99, 12.95, 12.95, 90))
    zv = zi(0)
    parts.append(rev_z([(0.0, zv - 0.5), (2.2, zv - 0.5), (2.2, zv + 0.5), (1.0, zv + 1.2), (0.85, zv + 7.4), (2.1, zv + 8.7), (2.1, zv + 9.4), (1.4, zv + 10.1), (0.0, zv + 10.3)], 40))
    parts += [rev_z([(0.7, z - 0.25), (0.9, z - 0.25), (1.2, z), (1.2, z + 0.35), (0.7, z + 0.35)], 28) for z in (zv + 3.0, zv + 5.2)]
    return union(parts) - union(cuts)


@solid
def radar_mount():
    """The dish's mount on its skid: the round base with its azimuth ring gear and motor, the turning head, the two
    yoke arms with their bearings, the elevation arc with its teeth, the counterweights, the cable trunk and ladder."""
    h = RD_H
    parts, cuts = [_plank_skid(27.0, 25.4, h, plank=2.95)], []
    parts.append(rev_z([(0.0, h - 0.01), (11.4, h - 0.01), (11.4, h + 0.9), (9.4, h + 0.9), (9.4, h + 5.4), (10.4, h + 6.4), (10.4, h + 7.0), (0.0, h + 7.0)], 128))
    parts += bolt_circle(0, 0, h + 0.9, 10.5, 24, 0.3, 0.35) + [ext_z(gear_cs(10.5, 90, 0.4), h + 6.95, h + 7.9), rev_z([(0.0, h + 7.8), (9.6, h + 7.8), (9.6, h + 9.4), (0.0, h + 9.4)], 96)]
    for a in (-90, 90):
        d = [boss_x(9.2, 0, h + 3.1, 1.7, 0.9, 36), boss_x(10.05, 0, h + 3.1, 1.2, 0.42, 30)] + [bolt_x(10.1, *(np.array(polar(1.45, 45 * k + 22.5)) + np.array([0.0, h + 3.1])), 1, 0.17) for k in range(8)]
        parts.append(union(d).rotate([0, 0, a]))
    zb = h + 9.4
    zt = zb + 12.0
    for s in (-1, 1):                                                            # yoke arms
        a, b = sorted((s * 5.2, s * 7.6))
        arm = poly([(-6.0, zb - 0.01), (6.0, zb - 0.01), (2.6, zt - 1.0), (2.6, zt), (-2.6, zt), (-2.6, zt - 1.0)])
        parts.append(along_y(cs_union([arm, circle((0, zt), 2.6, 48)]), a, b))
        fy = s * 7.6
        cuts.append(along_y(poly([(-3.4, zb + 1.6), (3.4, zb + 1.6), (1.6, zt - 3.4), (-1.6, zt - 3.4)]), *sorted((fy - s * 0.6, fy + s))))
        parts += [boss_y(0, fy, zt, 1.9, s * 0.44, 36), boss_y(0, fy + s * 0.42, zt, 0.9, s * 0.4, 20)] + [bolt_y(dx, fy + s * 0.44, zt + dz, s, 0.18) for dx, dz in (polar(1.45, 60 * k + 30) for k in range(6))]
        parts += [bolt_y(x, fy, zb + 0.8, s, 0.26) for x in np.arange(-5.0, 5.1, 1.7)]
    parts.append(box([-3.0, -5.3, zb - 0.01], [3.0, 5.3, zb + 5.2]))             # the elevation box between them, its arc gear
    arc = (gear_cs(6.6, 64, 0.35).translate((0.0, zb + 5.0)) ^ above(zb + 5.0)) - circle((0.0, zb + 5.0), 4.6, 64)
    parts += [along_y(arc, -1.1, 1.1), along_y(poly([(-6.4, zb - 0.01), (-4.4, zb - 0.01), (-4.4, zb + 5.1), (-6.4, zb + 5.1)]) + poly([(4.4, zb - 0.01), (6.4, zb - 0.01), (6.4, zb + 5.1), (4.4, zb + 5.1)]), -1.1, 1.1)]
    parts.append(along_y(CS.square((9.4, 6.0)).translate((-4.7, zb)) + (circle((0, zb + 5.0), 4.7, 48) ^ above(zb + 5.0)), -0.45, 0.45))
    parts.append(rev_z([(0.0, h - 0.01), (1.9, h - 0.01), (1.9, h + 5.6), (1.4, h + 6.2), (1.4, h + 8.8), (0.9, h + 9.4), (0.0, h + 9.4)], 32).translate([11.4, 10.4, 0]))         # azimuth motor
    cuts += [cut_ring(1.72, 2.4, h + q, h + q + 0.28, 36).translate([11.4, 10.4, 0]) for q in (1.4, 2.1, 2.8, 3.5, 4.2)]
    return union(parts) - union(cuts)


@solid
def search_antenna():
    """A search radar's sail standing on its cradle: the long curved reflector of close horizontal slats on its upright
    ribs, the truss frame behind, the feed horn on its boom in front, the turntable stub."""
    h = RD_H
    parts, cuts = [_plank_skid(50.0, 22.0, h, plank=2.95)], []
    Rc, H, W = 40.0, 21.0, 23.0                                                  # the sail bends round a 40 mm radius
    yb = 4.0
    sweep = math.degrees(math.asin(W / Rc))
    c = (0.0, yb - Rc)                                                           # centre of the bend, in front (-y)
    prof = [(0.0, 0.0), (0.7, 3.0), (1.0, 7.0), (1.0, 13.0), (0.6, 17.4), (0.0, H)]                                    # it leans back and curls over
    z0 = h + 2.4
    bow = lambda z: float(np.interp(z, [q[1] for q in prof], [-q[0] for q in prof]))
    zz = np.unique(np.r_[np.linspace(0, H, 12), [q[1] for q in prof]])
    sec = lambda d0, d1: poly([(Rc - bow(z) + d1, z0 + z) for z in zz] + [(Rc - bow(z) + d0, z0 + z) for z in zz[::-1]])
    top = lambda t: H - 5.4 * (abs(t) / sweep) ** 2.2                            # the outline: an orange peel
    wedge = lambda a, b: ext_z(CS([np.array([(0.0, 0.0)] + [polar(80, q) for q in np.linspace(a, b, 24)])]), 0, 99).translate([c[0], c[1], 0])
    skin = M.revolve(sec(0.0, 0.75), 360).translate([c[0], c[1], 0]) ^ wedge(90 - sweep, 90 + sweep)
    n = 24
    keep = []
    ts = np.linspace(-sweep, sweep, n + 1)
    for a, b in zip(ts, ts[1:]):
        hz = 1.17 + 0.9 * round(((top(a) + top(b)) / 2 - 1.17) / 0.9)            # ends on a slat
        keep.append(ext_z(CS([np.array([(0.0, 0.0)] + [polar(80, 90 + q) for q in (a, b)])]), h - 1, z0 + hz).translate([c[0], c[1], 0]))
    skin = skin ^ union(keep)
    for z in np.arange(1.2, H - 0.4, 0.9):                                       # slats: grooves across the face, and between them across the back
        r = Rc - bow(z)
        cuts.append((M.revolve(CS.square((0.75, 0.42)).translate((r - 0.5, z0 + z)), 360) + M.revolve(CS.square((0.7, 0.42)).translate((r + 0.5, z0 + z + 0.45)), 360)).translate([c[0], c[1], 0]) ^ box([-99, -40, 0], [99, 99, 99]))
    parts.append(skin - union(cuts))
    cuts = []
    for t in np.linspace(-sweep, sweep, 11):                                     # ribs behind, down to the cradle
        hz = top(t)
        rib = M.hull_points([(Rc + d, w, z) for w in (-0.38, 0.38) for d, z in ((0.3, h - 0.01), (3.6, h - 0.01), (3.6, h + 4.0), (0.9, z0 + hz - 0.4), (0.3, z0 + hz - 0.4))])
        parts.append(rib.rotate([0, 0, 90 + t]).translate([c[0], c[1], 0]))
    for z in (h + 5.0, h + 11.0):                                                # the frame's chords, let into the ribs
        d = 3.5 - (z - h - 4.0) * 2.7 / (z0 + H - h - 4.4) if z > h + 4 else 3.5
        ch = M.revolve(poly([(Rc + 0.4, z - max(d - 0.3, 0.6)), (Rc + d + 0.35, z), (Rc + d + 0.35, z + 0.7), (Rc + 0.4, z + 0.7)]), 360).translate([c[0], c[1], 0]) ^ wedge(90 - sweep + 1.0, 90 + sweep - 1.0)
        parts.append(ch)
    face = poly([(0.0, z0), (Rc - bow(0.0), z0)] + [(Rc - bow(z), z0 + z) for z in zz[1:]] + [(0.0, z0 + H)])
    parts = [parts[0]] + [p - M.revolve(face, 360).translate([c[0], c[1], 0]) for p in parts[1:]]        # nothing stands in front of the face
    parts.append(M.revolve(poly([(Rc - 1.6, h - 0.01), (Rc + 4.2, h - 0.01), (Rc + 4.2, h + 1.0), (Rc + 1.4, z0 + 1.6), (Rc - 0.4, z0 + 1.6), (Rc - 1.6, h + 1.0)]), 360).translate([c[0], c[1], 0]) ^ wedge(90 - sweep, 90 + sweep))                 # the cradle
    parts.append(M.hull_points([(x, y, z) for x in (-1.3, 1.3) for y, z in ((yb, h - 0.01), (yb, h + 3.0), (-9.4, h - 0.01), (-9.4, h + 2.0))]))                                      # boom, horn
    parts.append(M.hull_points([(x, -9.6, z) for x in (-0.9, 0.9) for z in (h + 1.9, h + 8.6)] + [(x, -7.6, z) for x in (-0.9, 0.9) for z in (h + 1.9, h + 9.4)]))
    parts.append(M.hull_points([(x, y, z) for x, y, z in ((-0.9, -9.0, h + 7.6), (0.9, -9.0, h + 7.6), (-0.9, -9.0, h + 9.8), (0.9, -9.0, h + 9.8), (-3.0, -6.8, h + 9.6), (3.0, -6.8, h + 9.6), (-3.0, -6.8, h + 12.2), (3.0, -6.8, h + 12.2), (-0.9, -7.8, h + 6.6), (0.9, -7.8, h + 6.6))]) - box([-2.5, -7.1, h + 10.1], [2.5, -5, h + 11.8]))
    return union(parts) - union(cuts)


@solid
def scope_consoles():
    """The radar room's equipment on a skid: three operators' consoles with their round scopes, knobs and slanting
    desks, back to back with two racks of receivers with their meters and handles."""
    h = RD_H
    parts, cuts = [_plank_skid(29.0, 20.0, h, plank=2.9)], []
    for k in range(3):
        x = (k - 1) * 9.0
        prof = poly([(-9.0, h - 0.01), (-0.4, h - 0.01), (-0.4, h + 13.0), (-3.4, h + 13.0), (-5.0, h + 7.6), (-8.4, h + 6.4), (-9.0, h + 5.6), (-7.4, h + 4.0), (-7.4, h + 0.9), (-9.0, h + 0.9)])
        parts.append(along_x(prof, x - 4.2, x + 4.2))
        o = np.array([x, -4.2, h + 10.3])                                        # on the sloping face
        tilt = math.degrees(math.atan2(1.6, 5.4))
        sc = (cyl_y(-0.62, 0.8, 0, 0, 2.15, 48) - cyl_y(-2, -0.3, 0, 0, 1.75, 44)) + box([-1.7, -0.42, -0.07], [1.7, -0.2, 0.07]) + box([-0.07, -0.42, -1.7], [0.07, -0.2, 1.7]) + ((cyl_y(-0.42, -0.2, 0, 0, 1.0, 32)) - cyl_y(-1, 0, 0, 0, 0.86, 30))
        parts.append(sc.rotate([-tilt, 0, 0]).translate([x - 0.9, o[1], o[2]]))
        parts += [cyl_y(-0.5, 0.5, 0, 0, 0.36, 14).rotate([-tilt, 0, 0]).translate([x + 2.6, o[1] + 0.296 * q, o[2] + q]) for q in (-1.6, -0.5, 0.6, 1.7)]
        parts += [M.cylinder(0.6, 0.34, 0.3, 14).translate([x + u, -6.6 - 1.0 * v, h + 6.75 - 0.36 * v]) for u in (-3.2, -1.6, 0.0, 1.6, 3.2) for v in (0, 1)]
        cuts.append(box([x - 3.4, -7.9, h + 1.6], [x + 3.4, -7.15, h + 3.6]) - box([x - 3.1, -7.9, h + 1.9], [x + 3.1, -7.0, h + 3.3]))
    for k in range(2):                                                           # racks behind, facing the other way
        x = (k - 0.5) * 13.6
        parts.append(box([x - 6.2, 1.0, h - 0.01], [x + 6.2, 8.4, h + 15.6]))
        z = h + 1.0
        for j, dz in enumerate((3.6, 2.4, 3.6, 2.4, 2.4)):
            y = 8.4
            parts.append(box([x - 5.8, y - 0.05, z], [x + 5.8, y + 0.3, z + dz - 0.25]))
            if j % 2 == 0:
                parts += [boss_y(x + u, y + 0.3, z + dz / 2, 0.85, 0.35, 28) - cyl_y(y + 0.5, y + 2, x + u, z + dz / 2, 0.66, 24) for u in (-3.6, -1.4)]
                parts += [M.hull_points([(x + u + a, y + 0.62, z + dz / 2 + b) for a, b in ((-0.35, -0.35), (0.4, 0.45), (0.3, 0.5))] + [(x + u, y + 0.45, z + dz / 2)]) for u in (-3.6, -1.4)]
                parts += [cyl_y(y + 0.2, y + 0.72, x + u, z + dz / 2 + v, 0.36, 14) for u in (1.2, 2.6, 4.0) for v in (-0.6, 0.6)]
            else:
                parts += [cyl_y(y + 0.2, y + 0.72, x + u, z + dz / 2 - 0.1, 0.42, 14) for u in (-3.4, -1.7, 0.0, 1.7, 3.4)]
            parts += [box([x + s * 5.3 - 0.18, y + 0.2, z + 0.4], [x + s * 5.3 + 0.18, y + 0.72, z + dz - 0.7]) for s in (-1, 1)]
            z += dz
    cuts += [box([(k - 0.5) * 13.6 - 5.0 + 1.0 * j, 2.0, h + 15.4], [(k - 0.5) * 13.6 - 4.6 + 1.0 * j, 7.4, h + 17]) for k in range(2) for j in range(11)]
    return union(parts) - union(cuts)


def scene_radar():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, radar_dish(), "Cocoa Brown", (RD_H, "Ivory White"), 26.0, zd)
    _place(s, radar_mount(), "Cocoa Brown", (RD_H, "Light Gray"), 57.0, zd)
    _place(s, search_antenna(), "Cocoa Brown", (RD_H, "Pumpkin Orange"), 102.0, zd)
    _place(s, scope_consoles(), "Cocoa Brown", (RD_H, "Mistletoe Green"), 148.0, zd)
    return s


# ================================================================== 12. cyclotron
CY_H = 2.4


@solid
def cyclotron_magnet():
    """A cyclotron on its skid: the laminated yoke, the two round poles with their banded coils, the vacuum tank
    between them, the dee stems in their tanks at the front, the target port with its valve behind, the lifting eyes,
    the coil leads, the cooling pipes."""
    h = CY_H
    parts, cuts = [_plank_skid(58.0, 25.4, h, plank=2.9)], []
    X, x1, Y = 26.0, 17.4, 10.6
    zl, zg0, zg1, zu = h + 6.4, h + 13.6, h + 16.8, h + 24.0                     # lower yoke top, tank, upper yoke underside
    zt = h + 30.4
    parts.append(box([-X, -Y, h - 0.01], [X, Y, zl]))
    parts += [box([min(s * x1, s * X), -Y, zl - 0.01], [max(s * x1, s * X), Y, zu + 0.01]) for s in (-1, 1)]
    parts.append(box([-X, -Y, zu], [X, Y, zt]))
    parts += [M.hull_points([(s * (x1 + 0.01), y, z) for y in (-Y, Y) for z in (zu - 6.4, zu)] + [(s * (x1 - 6.4), y, zu) for y in (-Y, Y)]) for s in (-1, 1)]       # corners of the opening at 45 degrees
    coil = lambda z0, z1: rev_z([(0.0, z0), (11.4, z0)] + [q for j in range(4) for q in ((11.4, z0 + (z1 - z0) * (j + 0.80) / 4), (11.05, z0 + (z1 - z0) * (j + 0.86) / 4), (11.05, z0 + (z1 - z0) * (j + 0.94) / 4), (11.4, z0 + (z1 - z0) * (j + 1.0) / 4))] + [(0.0, z1)], 144)
    parts += [coil(zl - 0.01, zg0), coil(zg1, zu + 0.01)]
    parts.append(rev_z([(0.0, zg0 - 0.01), (10.9, zg0 - 0.01), (10.9, zg0 + 0.6), (10.5, zg0 + 0.6), (10.5, zg1 - 0.9), (11.3, zg1 - 0.1), (11.3, zg1 + 0.01), (0.0, zg1 + 0.01)], 144))        # vacuum tank
    parts += [M.cylinder(2.0, 0.28, 0.28, 6).rotate([0, 90, 0]).translate([9.2, 0, (zg0 + zg1) / 2 - 0.1]).rotate([0, 0, 15 * k + 7.5]) for k in range(24)]
    for y, s in ((-Y, -1), (Y, 1)):                                              # laminations and tie bolts on the faces
        cuts += [box([-X - 1, min(y - s * 0.18, y + s), z - 0.08], [X + 1, max(y - s * 0.18, y + s), z + 0.08]) for z in (h + 1.6, h + 3.2, h + 4.8, zu + 1.6, zu + 3.2, zu + 4.8)]
        cuts += [box([min(q * x, q * x + 0.16), min(y - s * 0.18, y + s), zl], [max(q * x, q * x + 0.16), max(y - s * 0.18, y + s), zu]) for q in (-1, 1) for x in (19.5, 21.6, 23.7)]
        parts += [bolt_y(x, y, z, s, 0.5) for x in (-22.0, -11.0, 0.0, 11.0, 22.0) for z in (h + 3.9, zu + 3.9)]
        parts += [bolt_y(q * 22.6, y, z, s, 0.45) for q in (-1, 1) for z in (h + 10.0, h + 20.4)]
    for s in (-1, 1):                                                            # lifting eyes
        parts.append(along_y(cs_union([circle((s * 20.0, zt + 1.4), 1.6, 32), CS.square((3.2, 1.5)).translate((s * 20.0 - 1.6, zt - 0.05))]) - circle((s * 20.0, zt + 1.5), 0.75, 20), -0.7, 0.7))
        parts.append(box([s * 20.0 - 2.4, -1.6, zt - 0.01], [s * 20.0 + 2.4, 1.6, zt + 0.5]))
    zc = (zg0 + zg1) / 2
    for x in (-4.4, 4.4):                                                        # dee stem tanks in front, on their stand
        parts.append(blocked_y(-12.4, -8.4, 2.0, x, zc, h - 0.01, 0.62))
        parts += [boss_y(x, -12.4, zc, 1.3, -0.44, 32), boss_y(x, -12.82, zc, 0.6, -0.4, 16)] + [bolt_y(x + dx, -12.4, zc + dz, -1, 0.2) for dx, dz in (polar(1.65, 45 * k + 22.5) for k in range(8)) if dz > -1.3]
    parts.append(blocked_y(8.4, 12.5, 1.5, 0.0, zc, h - 0.01, 0.62))             # target port behind
    parts += [boss_y(0.0, 12.5, zc, 1.0, 0.44, 24)] + [bolt_y(dx, 12.5, zc + dz, 1, 0.18) for dx, dz in (polar(1.25, 60 * k + 30) for k in range(6)) if dz > -1.0]
    for z0, z1 in ((zl + 1.0, zg0 - 1.0), (zg1 + 1.0, zu - 2.4)):                # coil terminals
        for q in (-1, 1):
            parts.append((box([10.8, -1.7, z0], [12.6, 1.7, z1]) ^ M.hull_points([(xx, y, z) for y in (-1.7, 1.7) for xx, z in ((10.6, z0 - 2.0 if z0 > zl + 2 else z0), (10.6, z1), (12.6, z0 + 0.2 if z0 > zl + 2 else z0), (12.6, z1))])).rotate([0, 0, -90 + q * 48]))
    parts += [M.cylinder(1.4, 1.5, 1.5, 28).translate([x, y, zt - 0.02]) for x in (-7.0, 7.0) for y in (-6.0, 6.0)] + [along_x(cs_union([circle((y, zt + 0.6), 0.6, 20), CS.square((1.0, 0.7)).translate((y - 0.5, zt - 0.05))]), -12.0, 12.0) for y in (-6.0, 6.0)]
    for s in (-1, 1):                                                            # laminations round the ends, slab joints on top
        cuts += [box([min(s * X - s * 0.18, s * X + s), -Y - 1, z - 0.08], [max(s * X - s * 0.18, s * X + s), Y + 1, z + 0.08]) for z in (h + 1.6, h + 3.2, h + 4.8, h + 6.4, zu, zu + 1.6, zu + 3.2, zu + 4.8)]
        cuts += [box([min(s * X - s * 0.18, s * X + s), y - 0.08, h + 6.4], [max(s * X - s * 0.18, s * X + s), y + 0.08, zu]) for y in (-8.4, 8.4)]
        cuts.append(box([s * 15.6 - 0.1, -Y - 1, zt - 0.24], [s * 15.6 + 0.1, Y + 1, zt + 0.2]))
    more = [bolt_z(s * x, y, zt, 0.42, 0.5) for s in (-1, 1) for x in (17.0, 24.4) for y in (-8.6, 8.6)]
    more += [bolt_x(s * X, y, z, s, 0.45) for s in (-1, 1) for y in (-9.5, 9.5) for z in (h + 8.6, h + 15.2, h + 21.8)]
    more.append(rev_z([(0.0, zt - 0.02), (3.6, zt - 0.02), (3.6, zt + 0.9), (2.2, zt + 0.9), (1.8, zt + 1.3), (1.8, zt + 2.0), (2.3, zt + 2.5), (2.3, zt + 3.1), (0.0, zt + 3.1)], 48))        # ion source on top, at the centre of the poles
    more += [bolt_z(*polar(2.95, 45 * k), zt + 0.9, 0.3, 0.35) for k in range(8)]
    more += [box([X - 0.02, y - 0.3, h - 0.01], [X + 1.1, y + 0.3, zt - 0.6]) for y in (-5.9, -2.1)]                                                      # ladder on one end
    more += [box([X - 0.02, -5.8, z], [X + 0.6, -2.2, z + 0.5]) for z in np.arange(h + 2.4, zt - 1.4, 2.7)]
    more.append(box([-X - 1.7, -5.4, h - 0.01], [-X + 0.02, 3.4, h + 10.4]))                                                                             # switch cabinet and its conduits on the other
    more += [box([-X - 2.0, y0, h + 0.8], [-X - 1.6, y0 + 3.7, h + 9.6]) for y0 in (-5.0, -0.7)]
    more += [box([-X - 2.4, y0, h + 4.6], [-X - 1.9, y0 + 0.4, h + 6.2]) for y0 in (-2.2, -0.3)]
    more += [ext_z(circle((-X - 0.3, y), 0.55, 18), h + 10.3, zt - 0.9) for y in (-3.6, -1.0, 1.6)]
    return (union(parts) - union(cuts)) + union(more)


@solid
def beam_magnets():
    """Three quadrupole magnets on their girder, lined up on the beam pipe: the eight-sided yokes showing four poles and
    their coils, the bellows and flanges between, the jacking screws, the survey targets on top, the ion pump."""
    h = CY_H
    parts, cuts = [_plank_skid(48.0, 16.0, h, plank=2.9)], []
    z = h + 9.6
    parts.append(box([-23.0, -4.6, h - 0.01], [23.0, 4.6, h + 2.0]))
    cuts += [box([x, s * 4.6 - 0.35, h + 0.5], [x + 4.4, s * 4.6 + 0.35, h + 1.5]) for x in np.arange(-22.2, 20.0, 5.5) for s in (-1, 1)]
    R = 6.2
    for x in (-14.0, 0.0, 14.0):
        o = CS([np.array([polar(R / math.cos(math.pi / 8), 45 * k + 22.5, (0, z)) for k in range(8)])])
        parts.append(along_x(o, x - 3.4, x + 3.4))
        parts.append(along_x(poly([(-2.6, h + 1.9), (2.6, h + 1.9), (2.57, z - R + 0.05), (-2.57, z - R + 0.05)]), x - 2.6, x + 2.6))
        for s in (-1, 1):                                                        # the bore: cut away between the poles, coils left standing
            f = x + s * 3.4
            hole = circle((0, z), 4.7, 72)
            poles = cs_union([poly([polar(1.5, 90 * k + 45 - 40, (0, z)), polar(1.5, 90 * k + 45 + 40, (0, z)), polar(4.9, 90 * k + 45 + 13, (0, z)), polar(4.9, 90 * k + 45 - 13, (0, z))]) for k in range(4)])
            coils = cs_union([poly([polar(2.7, 90 * k + 45 - 34, (0, z)), polar(2.7, 90 * k + 45 + 34, (0, z)), polar(4.3, 90 * k + 45 + 28, (0, z)), polar(4.3, 90 * k + 45 - 28, (0, z))]) for k in range(4)])
            cuts.append(along_x((hole - poles) - coils, *sorted((f - s * 0.5, f + s))))
            parts.append(along_x(coils - poles, *sorted((f - s * 0.3, f + s * 0.4))))
            parts += [bolt_x(f, *(np.array(polar(5.5, 45 * k, (0, z)))), s, 0.28) for k in range(8)]
        parts += [M.cylinder(0.9, 0.7, 0.7, 20).translate([x + dx, 0, z + R - 0.02]) + M.sphere(0.6, 16).translate([x + dx, 0, z + R + 1.2]) for dx in (-2.2, 2.2)]
        parts += [M.cylinder(z - R / S2 - h - 1.0, 0.6, 0.6, 14).translate([x + dx, dy, h + 1.9]) ^ box([-99, -99, 0], [99, 99, z - R * 0.42]) for dx in (-2.4, 2.4) for dy in (-3.9, 3.9)]
    parts.append(along_x(cs_union([circle((0, z), 0.95, 28), CS.square((0.9, z - h - 1.9)).translate((-0.45, h + 1.9))]), -22.6, 22.6))
    for x in (-22.6, -8.2, -6.4, 5.8, 7.6, 21.4):
        parts.append(along_x(cs_union([circle((0, z), 1.7, 36), poly([(-1.05, h + 1.9), (1.05, h + 1.9), (1.7 / S2, z - 1.7 / S2), (-1.7 / S2, z - 1.7 / S2)])]), x, x + 1.0))
    parts.append(box([17.9, 4.0, h - 0.01], [22.4, 7.4, h + 6.4]) + box([18.4, 0.2, h + 1.9], [21.0, 4.2, h + 5.0]))                                            # ion pump
    parts += [bolt_y(x, 7.4, q, 1, 0.24) for x in (18.6, 21.7) for q in (h + 1.0, h + 5.6)]
    return union(parts) - union(cuts)


@solid
def control_desk():
    """The laboratory's control room on a skid: the sloping desk with its meters and switches, four tall racks of
    dials, chart recorders and oscilloscopes, a stool."""
    h = CY_H
    parts, cuts = [_plank_skid(31.0, 22.0, h, plank=2.85)], []
    rng = np.random.default_rng(8)
    for k in range(4):                                                           # racks, both faces dressed
        x = (k - 1.5) * 7.2
        parts.append(box([x - 3.5, 3.0, h - 0.01], [x + 3.5, 9.4, h + 17.6]))
        parts.append(M.hull(union([box([x - 3.5, 3.0, h + 17.0], [x + 3.5, 9.4, h + 17.1]), box([x - 3.6, 2.6, h + 17.6], [x + 3.6, 9.8, h + 18.2])])))
        for y, s in ((3.0, -1), (9.4, 1)):
            z = h + 1.0
            for j, dz in enumerate((3.0, 3.8, 3.0, 3.2, 2.8)):
                kind = (j + k + (0 if s < 0 else 2)) % 4
                parts.append(box([x - 3.2, min(y - s * 0.05, y + s * 0.28), z], [x + 3.2, max(y - s * 0.05, y + s * 0.28), z + dz - 0.25]))
                f = y + s * 0.26
                zc = z + dz / 2 - 0.12
                at = lambda u, v, r, d=0.44, n=18: cyl_y(*sorted((f - s * 0.05, f + s * d)), x + u, zc + v, r, n)
                ring = lambda u, v, r: at(u, v, r, 0.4, 32) - cyl_y(*sorted((f + s * 0.18, f + s * 2)), x + u, zc + v, r - 0.2, 28)
                if kind == 0:
                    parts += [ring(-1.7, 0, 1.0), ring(0.7, 0, 1.0), at(2.4, 0.5, 0.32), at(2.4, -0.5, 0.32)]
                elif kind == 1:
                    parts += [ring(-1.3, 0, 1.25), at(1.0, 0.6, 0.4), at(2.2, 0.6, 0.4), at(1.0, -0.6, 0.4), at(2.2, -0.6, 0.4)]
                elif kind == 2:
                    parts += [at(u, v, 0.26) for u in np.arange(-2.6, 2.7, 0.86) for v in (-0.7, 0.0, 0.7)]
                else:
                    fr = rrect(x - 2.5, zc - 0.95, x + 2.5, zc + 0.95, 0.2)
                    parts.append(along_y(fr - fr.offset(-0.28, JoinType.Miter), *sorted((f - s * 0.05, f + s * 0.4))))
                    pts = [(x - 2.0 + 0.4 * i, zc + rng.uniform(-0.5, 0.5)) for i in range(11)]
                    parts.append(along_y(cs_union([CS.hull(cs_union([circle(p, 0.09, 6), circle(q, 0.09, 6)])) for p, q in zip(pts, pts[1:])]), *sorted((f - s * 0.05, f + s * 0.25))))
                z += dz
    prof = poly([(-9.6, h - 0.01), (-2.6, h - 0.01), (-2.6, h + 8.4), (-3.8, h + 8.4), (-5.6, h + 6.6), (-9.2, h + 5.8), (-9.6, h + 5.2)])                  # the desk
    parts.append(along_x(prof, -11.6, 11.6))
    cuts += [box([x, -9.8, h + 0.8], [x + 5.0, -9.35, h + 4.6]) - box([x + 0.3, -9.8, h + 1.1], [x + 4.7, -9.3, h + 4.3]) for x in (-11.0, -5.4, 0.4, 6.0)]
    for i, x in enumerate(np.arange(-10.4, 10.5, 1.6)):
        parts += [M.cylinder(0.75, 0.36, 0.3, 14).translate([x, y, h + 6.55 - 0.222 * (-5.7 - y) - 0.12]) for y in (-8.4, -7.2)]
        if i % 2 == 0:
            g = cyl_y(-0.5, 0.6, 0, 0, 0.72, 24) - cyl_y(-1.0, -0.3, 0, 0, 0.52, 22)
            parts.append(g.rotate([-45, 0, 0]).translate([x, -4.7, h + 7.5]))
    parts.append(rev_z([(0.0, h - 0.01), (1.6, h - 0.01), (1.6, h + 0.4), (0.6, h + 0.9), (0.6, h + 2.9), (1.8, h + 4.1), (1.8, h + 4.7), (0.0, h + 4.9)], 32).translate([13.4, -7.0, 0]))
    return union(parts) - union(cuts)


def scene_cyclotron():
    L = ft(50.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, cyclotron_magnet(), "Cocoa Brown", (CY_H, "Cobalt Blue"), 42.5, zd)
    _place(s, beam_magnets(), "Cocoa Brown", (CY_H, "Red"), 100.5, zd)
    _place(s, control_desk(), "Cocoa Brown", (CY_H, "Gray"), 145.5, zd)
    return s


SCENES = {"telescope": scene_telescope, "radar": scene_radar, "cyclotron": scene_cyclotron}
