"""Flatcar loads: the showpiece batch, continued (LOADS_SHOWPIECE.md): the sawmill and the logging show. Made for
the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no maker's marks."""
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
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


def spokes(c, r0, r1, n, gap=12.0, a0=0.0):
    """The openings between a wheel's n spokes, from r0 out to r1 about c (a section to sink)."""
    out = []
    for k in range(n):
        u, v = 360.0 * k / n + a0 + gap / 2, 360.0 * (k + 1) / n + a0 - gap / 2
        g = min(gap * r1 / r0 / 2, 180.0 / n - 3)
        w, x = 360.0 * k / n + a0 + g, 360.0 * (k + 1) / n + a0 - g
        out.append(poly([polar(r1, a, c) for a in np.linspace(u, v, 8)] + [polar(r0, a, c) for a in np.linspace(x, w, 4)]))
    return cs_union(out)


# ================================================================== 7. band mill
SW_H = 2.4


@solid
def band_mill():
    """A band headrig on its skid: the cast column, the two big spoked band wheels with the saw running over them, the
    upper wheel on its slide with the strain lever and weights, the saw guides, the sawdust hood, the drive pulley
    behind, the sawyer's levers."""
    h = SW_H
    parts, cuts = [_plank_skid(27.0, 25.4, h, plank=2.95)], []
    r = 7.4
    zl, zu = h + 9.0, h + 25.4                                                   # the wheels
    y0, y1 = -8.6, -6.8
    parts.append(M.hull(union([box([-11.4, -10.8, h - 0.01], [11.4, 10.4, h + 0.8]), box([-10.6, -10.0, h + 1.0], [10.6, 9.6, h + 1.6])])))
    col = poly([(-5.6, h + 1.5), (5.6, h + 1.5), (4.4, h + 6.0), (3.4, h + 14.0), (3.4, h + 27.6), (2.6, h + 28.6), (-2.6, h + 28.6), (-3.4, h + 27.6), (-3.4, h + 14.0), (-4.4, h + 6.0)])
    parts.append(along_y(col, -4.6, 4.6))
    for s, y in ((-1, -4.6), (1, 4.6)):                                          # panels in the column
        cuts.append(along_y(poly([(-3.0, h + 7.0), (3.0, h + 7.0), (2.3, h + 13.6), (2.3, h + 19.0), (-2.3, h + 19.0), (-2.3, h + 13.6)]), *sorted((y - s * 0.4, y + s))))
    for s in (-1, 1):
        cuts.append(box([min(s * 3.0, s * 9), -3.6, h + 15.0], [max(s * 3.0, s * 9), 3.6, h + 24.0]))
    parts.append(blocked_y(y0, y1, r, 0.0, zl, h + 1.5, 0.55))
    web = poly([(-3.8, zl), (3.8, zl), (3.8, zu - r / S2 - 1.6), (r / S2, zu - r / S2), (-r / S2, zu - r / S2), (-3.8, zu - r / S2 - 1.6)])
    parts += [along_y(circle((0, zu), r, 144), y0, y1), along_y(web, y1 - 0.9, y1)]
    for z in (zl, zu):
        cuts.append(along_y(spokes((0, z), 2.0, r - 1.0, 6), y0 - 1, y0 + 0.7))
        parts += [boss_y(0, y0, z, 1.5, -0.44, 32), boss_y(0, y0 - 0.42, z, 0.8, -0.4, 20)]
        parts += [bolt_y(dx, y0 - 0.44, z + dz, -1, 0.17) for dx, dz in (polar(1.15, 60 * k) for k in range(6))]
        parts.append(blocked_y(-6.9, -4.5, 2.4, 0.0, z, z - 4.6, 0.9))           # arbor boxes
    saw = (circle((0, zu), r + 0.42, 144) ^ above(zu)) + (circle((0, zl), r + 0.42, 144) ^ poly([(-99, zl), (99, zl), (99, zl - r / S2), (-99, zl - r / S2)]))
    saw = saw - circle((0, zu), r - 0.05, 144) - circle((0, zl), r - 0.05, 144)
    band = [along_y(saw, y0 - 0.35, y1 + 0.2)] + [box([min(s * (r - 0.05), s * (r + 0.42)), y0 - 0.35, zl - 0.02], [max(s * (r - 0.05), s * (r + 0.42)), y1 + 0.2, zu + 0.02]) for s in (-1, 1)]
    teeth = [M.hull_points([(x, y0 - 0.36, z), (x, y0 - 0.36, z + 0.62), (x, y0 + 0.02, z + 0.62)] + [(x + 0.6, y0 - 0.36, z), (x + 0.6, y0 - 0.36, z + 0.62), (x + 0.6, y0 + 0.02, z + 0.62)]) for x in (r - 0.1, -r - 0.5) for z in np.arange(zl + 0.4, zu - 0.4, 0.8)]
    parts += band
    cuts += teeth
    for z in (h + 13.0, h + 20.4):                                               # saw guides: an arm out to the cutting side
        parts.append(M.hull_points([(3.0, y, zz) for y in (-6.6, -4.4) for zz in (z - 3.4, z + 1.2)] + [(r + 1.6, y, zz) for y in (-6.6, -5.0) for zz in (z + 0.4, z + 1.2)]))
        parts.append(M.hull_points([(xx, y, zz) for xx, zz in ((r - 1.2, z - 1.0), (r - 1.2, z + 1.4), (r + 1.8, z + 0.6), (r + 1.8, z + 1.4)) for y in (-6.7, -5.6)]))
    parts.append(M.hull_points([(x, y, z) for x in (-3.0, 3.0) for y, z in ((-4.4, h + 27.0), (4.4, h + 27.0), (-4.4, h + 28.8), (4.4, h + 28.8))]))                        # cap; strain lever and weights
    parts.append(box([-0.7, 4.4, h + 21.6], [0.7, 6.2, h + 28.8]) ^ M.hull_points([(x, y, z) for x in (-0.7, 0.7) for y, z in ((4.4, h + 21.6), (4.4, h + 28.8), (6.2, h + 23.4), (6.2, h + 28.8))]))
    parts.append(M.hull_points([(x, 4.5, z) for x in (-0.5, 0.5) for z in (h + 23.6, h + 24.0)] + [(x, 9.0, z) for x in (-0.5, 0.5) for z in (h + 28.2, h + 29.2)]))
    parts += [M.cylinder(9.6, 1.9, 1.9, 32).translate([0, 8.0, h + 1.5]), M.cylinder(18.5, 0.5, 0.5, 12).translate([0, 8.0, h + 9.0])] + [rev_z([(1.8, z - 0.3), (1.9, z - 0.3), (2.2, z), (2.2, z + 0.5), (1.8, z + 0.5)], 32).translate([0, 8.0, 0]) for z in (h + 3.4, h + 5.4, h + 7.4, h + 9.4)]
    parts.append(blocked_y(4.4, 7.4, 4.6, -6.6, h + 7.4, h + 1.5, 0.6))          # drive pulley on its jackshaft
    cuts.append(along_y(spokes((-6.6, h + 7.4), 1.4, 3.7, 5), 6.7, 9))
    parts.append(blocked_y(-1.0, 4.5, 1.3, -6.6, h + 7.4, h + 1.5, 0.9))
    for x in (6.4, 8.2, 10.0):                                                   # sawyer's levers
        parts.append(M.hull(union([box([x - 0.45, 0.4, h + 1.4], [x + 0.45, 2.0, h + 1.5]), box([x - 0.3, 0.4, h + 9.6], [x + 0.3, 1.0, h + 9.7])])) + M.cylinder(1.2, 0.5, 0.45, 14).translate([x, 0.7, h + 9.4]))
    hood = poly([(-8.8, h + 1.5), (-5.0, h + 1.5), (-5.0, h + 3.4), (-8.8, h + 6.8)])
    parts.append(along_y(hood, y1 + 0.5, -4.4))
    return union(parts) - union(cuts)


def _saw(R, n, t, eye=1.0):
    """A circular saw lying flat: hooked teeth, the eye and its pin holes, the hammer rings."""
    pts = []
    for k in range(n):
        a = 360.0 * k / n
        w = 360.0 / n
        pts += [polar(R - 0.75, a), polar(R, a + 0.18 * w), polar(R - 0.12, a + 0.42 * w), polar(R - 0.85, a + 0.62 * w)]
    return ext_z(poly(pts), 0.0, t)


@solid
def saw_pallet():
    """Two stacks of big circular saws on a skid, four in each with spacers between, bolted down through their eyes:
    hooked teeth, collars and pins."""
    h = SW_H
    parts, cuts = [_plank_skid(37.0, 20.0, h, plank=2.85)], []
    for x, R, n in ((-9.2, 8.8, 36), (9.2, 8.8, 30)):
        z = h - 0.01
        for j in range(4):
            parts.append(_saw(R - 0.35 * j, n, 0.62).rotate([0, 0, 7.0 * j]).translate([x, 0, z]))
            z += 0.6
            if j < 3:
                parts.append(M.cylinder(0.42, R - 1.5 - 0.35 * j, R - 1.5 - 0.35 * j, 80).translate([x, 0, z]))
                z += 0.4
        cuts += [cut_ring(q, q + 0.14, z - 0.12, z + 1, 80).translate([x, 0, 0]) for q in (3.6, 5.4)]
        parts.append(rev_z([(0.0, z - 0.02), (2.6, z - 0.02), (2.6, z + 0.6), (1.2, z + 0.6), (1.2, z + 1.4), (0.6, z + 1.4), (0.6, z + 2.6), (0.0, z + 2.6)], 40).translate([x, 0, 0]))
        parts += [bolt_z(*polar(1.9, 90 * k + 45, (x, 0)), z + 0.6, 0.3, 0.4) for k in range(4)]
    parts += [box([-1.0, y - 0.8, h - 0.01], [1.0, y + 0.8, h + 3.0]) for y in (-8.4, 8.4)]
    return union(parts) - union(cuts)


@solid
def band_pallet():
    """Three band saws coiled for the trip on a pallet, each folded into three lobes and nested one inside the next,
    standing on their backs so the teeth are up, with the filer's leveling block, swage and file beside them."""
    h = SW_H
    parts = [_plank_skid(25.4, 25.4, h, plank=2.85)]

    def coil(c, k, H, a0):
        th = np.radians(np.linspace(0, 360, 181))
        rr = k * (4.9 + 2.1 * np.cos(3 * th))
        p = np.c_[c[0] + rr * np.cos(th + a0), c[1] + rr * np.sin(th + a0)]
        out = [CS([p]).offset(0.27) - CS([p]).offset(-0.27)]
        m = [ext_z(out[0], h - 0.01, h + H)]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = int(d[-1] / 0.95)
        t = []
        for i in range(n):
            s = d[-1] * i / n
            x, y = np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])
            x2, y2 = np.interp(s + 0.3, d, p[:, 0]), np.interp(s + 0.3, d, p[:, 1])
            ang = math.degrees(math.atan2(y2 - y, x2 - x))
            t.append(M.hull_points([(0.0, w, H - 0.55) for w in (-0.5, 0.5)] + [(0.55, w, H + 0.1) for w in (-0.5, 0.5)] + [(-0.35, w, H + 0.1) for w in (-0.5, 0.5)]).rotate([0, 0, ang]).translate([x, y, h]))
        return union(m) - union(t)
    parts += [coil((-1.6, -1.4), 1.36, 4.4, 0.0), coil((-1.6, -1.4), 0.98, 5.2, 0.55), coil((-1.6, -1.4), 0.6, 4.0, 1.0)]
    for k in range(3):                                                           # timber stays through the lobes
        x, y = polar(11.3, 120 * k + 60, (-1.6, -1.4))
        parts.append(ext_z(circle((x * 0.5 - 0.8, y * 0.5 - 0.7), 0.9, 20), h - 0.01, h + 5.4))
    parts.append(box([7.4, 7.6, h - 0.01], [12.0, 11.8, h + 3.2]) + box([8.0, 8.2, h + 3.1], [11.4, 11.2, h + 3.9]))                                         # leveling block, swage
    parts.append(M.hull(union([box([8.6, -11.8, h - 0.01], [12.0, -9.6, h + 1.4]), box([9.2, -11.4, h + 2.6], [11.4, -10.0, h + 2.7])])) + M.cylinder(5.0, 0.42, 0.42, 12).rotate([-40, 0, 0]).translate([10.3, -10.6, h + 2.0]))
    return union(parts)


def scene_bandmill():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, band_mill(), "Cocoa Brown", (SW_H, "Green"), 25.0, zd)
    _place(s, saw_pallet(), "Cocoa Brown", (SW_H, "Silver"), 70.0, zd)
    _place(s, band_pallet(), "Cocoa Brown", (SW_H, "Silver"), 114.0, zd)
    return s


# ================================================================== 8. log carriage and edger


@solid
def log_carriage():
    """A sawmill log carriage on its skid: the timbered frame on its flanged wheels and track, three head blocks with
    their knees, racks and dogs, the setworks with its ratchet wheel and dial, the setter's stand and levers."""
    h = SW_H
    parts, cuts = [_plank_skid(62.0, 21.0, h, plank=2.95)], []
    for y in (-6.0, 6.0):                                                        # rails, wheels on them
        parts.append(box([-30.4, y - 0.8, h - 0.01], [30.4, y + 0.8, h + 1.2]))
        for x in (-24.0, -8.0, 8.0, 24.0):
            s = 1 if y > 0 else -1
            zc = h + 2.9
            w = along_y(circle((x, zc), 2.0, 44) ^ above(h + 0.6), y - 1.0, y + 1.0) + along_y(circle((x, zc), 2.35, 44) ^ above(h + 0.6), *sorted((y - s * 0.4, y - s * 1.2)))
            parts.append(w)
            cuts.append(along_y(spokes((x, zc), 0.8, 1.55, 5) ^ above(h + 1.6), *sorted((y + s * 0.65, y + s * 2))))
    zf = h + 3.4
    parts.append(box([-28.6, -4.6, h - 0.01], [28.6, 4.6, zf]))                  # the frame, blocked up between the rails
    parts.append(M.hull_points([(x, y, z) for x in (-29.4, 29.4) for y, z in ((-4.6, zf - 1.6), (4.6, zf - 1.6), (-7.6, zf + 1.4), (7.6, zf + 1.4), (-7.6, zf + 2.4), (7.6, zf + 2.4))]))
    zt = zf + 2.4
    cuts += [box([x - 0.1, -9, zt - 0.22], [x + 0.1, 9, zt + 0.1]) for x in np.arange(-27.4, 28.0, 2.2)]
    parts += [bolt_y(x, s * 7.6, zf + 1.9, s, 0.26) for x in np.arange(-27.8, 28.0, 3.7) for s in (-1, 1)]
    for x in (-19.0, -1.0, 17.0):                                                # head blocks
        parts.append(box([x - 1.7, -8.4, zt - 0.05], [x + 1.7, 7.4, zt + 1.4]) ^ M.hull_points([(xx, y, z) for xx in (x - 1.7, x + 1.7) for y, z in ((-7.5, zt - 0.05), (7.4, zt - 0.05), (-8.4, zt + 0.9), (-8.4, zt + 1.4), (7.4, zt + 1.4))]))
        cuts += [box([x - 0.35, y, zt + 1.1], [x + 0.35, y + 0.35, zt + 2]) for y in np.arange(-7.8, 0.0, 0.7)]     # the rack
        k = poly([(1.4, zt + 1.35), (7.2, zt + 1.35), (7.2, zt + 2.4), (4.4, zt + 5.2), (4.0, zt + 11.4), (3.2, zt + 12.4), (1.4, zt + 12.4)])
        parts.append(along_x(k, x - 1.2, x + 1.2))                               # knee, its rib and dogs
        cuts += [along_x(poly([(2.6, zt + 2.6), (5.6, zt + 2.6), (3.6, zt + 4.6), (3.2, zt + 9.8), (2.6, zt + 9.8)]), *sorted((x + s * 0.8, x + s * 3))) for s in (-1, 1)]
        parts.append(M.hull_points([(xx, y, z) for xx in (x - 0.5, x + 0.5) for y, z in ((1.5, zt + 8.0), (1.5, zt + 11.6), (-0.4, zt + 10.2), (-0.4, zt + 10.8))]))
        parts.append(M.hull_points([(xx, y, z) for xx in (x - 0.5, x + 0.5) for y, z in ((1.5, zt + 3.0), (1.5, zt + 5.8), (-0.2, zt + 4.8), (-0.2, zt + 5.3))]))
        parts.append(M.hull_points([(xx, y, z) for xx in (x - 0.35, x + 0.35) for y, z in ((3.0, zt + 12.3), (3.7, zt + 12.3), (5.2, zt + 15.4), (5.9, zt + 15.4))]) + M.sphere(0.6, 16).translate([x, 5.5, zt + 15.4]))                         # dog lever
        parts += [bolt_x(x + s * 1.2, y, z, s, 0.24) for s in (-1, 1) for y, z in ((2.0, zt + 2.2), (6.4, zt + 2.0), (2.0, zt + 11.4))]
    parts.append(along_x(cs_union([circle((5.4, zt + 0.9), 0.75, 24), CS.square((1.3, 0.9)).translate((4.75, zt - 0.02))]), -26.6, 27.6))                       # set shaft
    parts.append(blocked(24.2, 25.6, 3.3, 5.4, zt + 3.2, zt - 0.02, 0.62))       # ratchet wheel and its dial
    cuts.append(along_x((circle((5.4, zt + 3.2), 2.7, 48) - circle((5.4, zt + 3.2), 1.1, 24)) ^ above(zt + 1.6), 25.2, 26.2))
    parts.append(along_x(gear_cs(3.5, 28, 0.32).translate((5.4, zt + 3.2)) ^ above(zt + 2.8), 24.2, 25.0))
    parts.append(blocked(22.4, 23.2, 2.4, 5.4, zt + 3.2, zt - 0.02, 0.62))
    parts.append(M.hull_points([(x, y, z) for x in (26.2, 26.9) for y, z in ((4.6, zt - 0.02), (6.2, zt - 0.02), (0.4, zt + 8.6), (1.1, zt + 9.0))]) + M.sphere(0.65, 16).translate([26.55, 0.7, zt + 9.0]))                                          # set lever
    parts.append(M.hull_points([(x, y, z) for x in (10.6, 11.4) for y, z in ((3.4, zt - 0.02), (5.0, zt - 0.02), (3.9, zt + 7.6), (4.5, zt + 7.6))]) + M.sphere(0.6, 16).translate([11.0, 4.2, zt + 7.8]))
    return union(parts) - union(cuts)


@solid
def feed_cylinder():
    """The carriage's direct-acting steam feed on its skid: the long cylinder with its joint flanges and heads, the
    valve in the middle with its lever and steam pipe, the piston rod with its crosshead run out."""
    h = SW_H
    parts, cuts = [_plank_skid(58.0, 11.0, h, plank=2.95)], []
    z, r = h + 4.4, 2.5
    parts.append(blocked(-27.0, 13.0, r, 0.0, z, h + 0.8, 0.6) + box([-27.0, -1.5, h - 0.01], [13.0, 1.5, h + 0.81]))
    for x in (-27.4, -14.4, -7.2, 0.0, 12.0):
        parts.append(blocked(x, x + 1.4, 3.3, 0.0, z, h - 0.01, 0.8))
        parts += [bolt_x(x + (1.4 if s > 0 else 0.0), dy, z + dz, s, 0.24) for s in (-1, 1) for dy, dz in (polar(2.9, 45 * k + 22.5) for k in range(8)) if dz > -2.2]
        cuts.append(along_x((circle((0, z), 4, 64) - circle((0, z), 3.16, 64)) ^ above(z - 1.8), x + 0.62, x + 0.78))
    for x in np.arange(-25.0, 11.0, 2.4):
        parts.append(along_x((circle((0, z), r + 0.2, 72) - circle((0, z), r - 0.2, 48)) ^ above(z - 1.6), x, x + 0.4))
    parts.append(M.hull(union([box([-6.6, -2.2, z + 1.2], [-1.0, 2.2, z + 1.3]), box([-6.6, -2.2, z + 5.0], [-1.0, 2.2, z + 5.1])])))        # valve chest
    parts += [box([-6.9, -2.5, z + 5.05], [-0.7, 2.5, z + 5.6])] + [bolt_z(x, y, z + 5.6, 0.26, 0.32) for x in (-6.4, -3.8, -1.2) for y in (-2.0, 2.0)]
    parts.append(rev_z([(0.0, z + 5.5), (1.1, z + 5.5), (1.1, z + 6.4), (0.75, z + 6.4), (0.75, z + 7.8), (1.4, z + 8.4), (1.4, z + 9.0), (0.0, z + 9.0)], 28).translate([-3.8, 0, 0]))
    parts.append(blocked_y(-4.6, -2.1, 0.7, -3.8, z + 2.6, h - 0.01, 0.9))
    parts.append(M.hull_points([(x, y, zz) for x in (-4.2, -3.4) for y, zz in ((-4.6, z + 2.0), (-3.8, z + 2.0), (-5.0, z + 9.0), (-4.4, z + 9.0))]) + M.sphere(0.65, 16).translate([-3.8, -4.7, z + 9.1]))
    parts.append(along_x(cs_union([circle((0, z), 0.8, 28), CS.square((1.0, z - h)).translate((-0.5, h - 0.01))]), 13.2, 27.0))
    parts.append(box([23.4, -2.6, h - 0.01], [27.6, 2.6, z + 1.8]))
    parts += [bolt_y(x, s * 2.6, zz, s, 0.26) for x in (24.2, 26.8) for s in (-1, 1) for zz in (h + 1.4, z + 0.8)]
    parts.append(boss_y(25.5, -2.6, z - 1.0, 1.0, -0.44, 24))
    return union(parts) - union(cuts)


@solid
def edger():
    """A gang edger on its skid: the cast sides with their arches, the ribbed feed rolls, the press rolls on their
    swing arms, the hood over the saws, the shifting levers and their scale, the driven pulley, the roller tables
    in and out."""
    h = SW_H
    parts, cuts = [_plank_skid(37.0, 24.0, h, plank=2.85)], []
    W = 8.4
    side = cs_union([poly([(-9.4, h - 0.01), (9.4, h - 0.01), (9.4, h + 0.9), (8.4, h + 1.6), (8.4, h + 7.6), (6.2, h + 9.6), (-6.2, h + 9.6), (-8.4, h + 7.6), (-8.4, h + 1.6), (-9.4, h + 0.9)])])
    for s in (-1, 1):
        a, b = sorted((s * W, s * (W + 1.5)))
        parts.append(along_y(side, a, b))
        f = s * (W + 1.5)
        cuts += [along_y(poly([(x - 2.0, h + 1.8), (x + 2.0, h + 1.8), (x + 2.0, h + 3.6), (x, h + 5.4), (x - 2.0, h + 3.6)]), *sorted((f - s * 0.6, f + s))) for x in (-5.0, 5.0)]
        parts += [boss_y(x, f, h + 6.6, 1.25, s * 0.44, 28) for x in (-6.2, 0.0, 6.2)] + [boss_y(x, f + s * 0.42, h + 6.6, 0.55, s * 0.4, 16) for x in (-6.2, 0.0, 6.2)]
        parts += [bolt_y(x, f, z, s, 0.26) for x, z in ((-7.6, h + 2.6), (7.6, h + 2.6), (-3.0, h + 8.8), (3.0, h + 8.8), (0.0, h + 2.6))]
    parts.append(box([-7.4, -W - 0.05, h - 0.01], [7.4, W + 0.05, h + 5.4]))
    for x in (-6.2, 6.2):                                                        # feed rolls, ribbed
        parts.append(along_y(cs_union([gear_cs(1.95, 18, 0.28).translate((x, h + 6.4)) ^ above(h + 5.6), circle((x, h + 6.4), 1.6, 40), CS.square((3.0, 2.0)).translate((x - 1.5, h + 4.6))]), -W - 0.05, W + 0.05))
        parts.append(along_y(cs_union([circle((x * 0.86, h + 10.2), 1.7, 40), poly([(x * 0.86 - 1.2, h + 7.6), (x * 0.86 + 1.2, h + 7.6), (x * 0.86 + 1.2, h + 9.0), (x * 0.86 - 1.2, h + 9.0)])]), -W - 0.05, W + 0.05))
        cuts += [along_y((circle((x * 0.86, h + 10.2), 2.4, 40) - circle((x * 0.86, h + 10.2), 1.52, 40)) ^ above(h + 9.7), y, y + 0.3) for y in np.arange(-7.6, 7.6, 1.5)]
        for s in (-1, 1):
            a, b = sorted((s * W, s * (W + 1.0)))
            parts.append(along_y(CS.hull(cs_union([circle((x * 0.86, h + 10.2), 1.1, 24), CS.square((2.4, 0.4)).translate((x * 0.5 - 1.2, h + 9.3))])), a, b))
    parts.append(along_y(poly([(-3.0, h + 5.3), (3.0, h + 5.3), (3.0, h + 10.4), (1.6, h + 13.4), (-1.6, h + 13.4), (-3.0, h + 10.4)]), -W + 0.4, W - 0.4))                      # hood
    parts += [bolt_y(x, s * (W - 0.4), z, s, 0.24) for x, z in ((-2.4, h + 10.6), (2.4, h + 10.6), (0.0, h + 12.8)) for s in (-1, 1)]
    parts.append(box([-1.3, -5.6, h + 13.3], [1.3, 5.6, h + 13.9]))              # levers on their quadrant
    for k, y in enumerate((-4.2, -1.4, 1.4, 4.2)):
        lean = (-1.4, 0.8, -0.5, 1.6)[k]
        parts.append(M.hull_points([(x, y + d, z) for d in (-0.32, 0.32) for x, z in ((-0.6, h + 13.8), (0.6, h + 13.8), (lean - 0.32, h + 18.6), (lean + 0.32, h + 18.6))]) + M.sphere(0.62, 16).translate([lean, y, h + 18.8]))
    parts.append(blocked_y(-W - 3.6, -W - 1.4, 3.7, 0.0, h + 5.0, h - 0.01, 0.7))                                                                                               # pulley
    cuts.append(along_y(spokes((0.0, h + 5.0), 1.1, 2.9, 5) ^ above(h + 1.4), -W - 5, -W - 3.1))
    for sx in (-1, 1):                                                           # roller tables
        x0, x1 = sorted((sx * 9.6, sx * 17.8))
        parts.append(box([x0, -W + 0.6, h - 0.01], [x1, W - 0.6, h + 3.4]))
        parts += [box([x0, min(s * (W - 0.8), s * W), h - 0.01], [x1, max(s * (W - 0.8), s * W), h + 5.2]) for s in (-1, 1)]
        for x in np.arange(x0 + 1.5, x1 - 0.6, 2.6):
            parts.append(along_y(cs_union([circle((x, h + 4.2), 1.05, 28), CS.square((1.6, 1.0)).translate((x - 0.8, h + 3.2))]), -W + 0.7, W - 0.7))
            parts += [boss_y(x, s * W, h + 4.0, 0.5, s * 0.4, 14) for s in (-1, 1)]
    return union(parts) - union(cuts)


def scene_carriage():
    L = ft(50.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, log_carriage(), "Cocoa Brown", (SW_H, "Dark Red"), 38.0, zd)
    _place(s, edger(), "Cocoa Brown", (SW_H, "Mistletoe Green"), 92.0, zd)
    _place(s, feed_cylinder(), "Cocoa Brown", (SW_H, "Titan Gray"), 144.0, zd)
    return s


# ================================================================== 9. steam donkey
SD_Z = 9.0                   # the sled's logs below, the engine above


@solid
def donkey():
    """A logging donkey on its sled: two adzed runner logs with their noses turned up, cross skids notched across them
    and the planked deck; on it the upright boiler with its riveted seams, fire door, gauges and spark arrester, the
    two-drum winch with its gears, brake bands and friction levers, a steam cylinder each side with its rods to the
    cranks, the water tank."""
    z = SD_Z
    parts, cuts = [], []
    L0, L1 = -35.0, 35.0
    for y in (-8.6, 8.6):                                                        # runner logs
        parts.append(along_x(circle((y, 4.0), 4.2, 28), L0 + 3.4, L1 - 3.4))
        for s in (-1, 1):
            parts.append(M.hull(union([cyl_x(*sorted((s * 31.3, s * 31.7)), y, 4.0, 4.2, 28), cyl_x(*sorted((s * 34.6, s * 35.0)), y, 5.4, 2.7, 28)])))
        rng = np.random.default_rng(5 if y > 0 else 6)
        for x in np.arange(-31.0, 31.0, 1.9):                                    # adze marks along the faces
            a = rng.uniform(-6, 6)
            cuts += [box([x, -0.14, 0.4], [x + rng.uniform(0.9, 1.7), 0.14, rng.uniform(5.4, 7.0)]).rotate([0, a, 0]).translate([0, y + (4.18 if y > 0 else -4.18), 0])]
    core = box([-30.0, -6.0, 0.0], [30.0, 6.0, 6.7])                             # filled between the runners
    parts.append(core)
    for x in (-27.0, -13.5, 0.0, 13.5, 27.0):                                    # cross skids
        parts.append(along_y(cs_union([circle((x, 6.4), 2.0, 20), CS.square((3.4, 2.0)).translate((x - 1.7, 4.4))]), -11.6, 11.6) ^ M.hull_points([(xx, yy, zz) for xx in (x - 3, x + 3) for yy, zz in ((-9.6, 3.0), (9.6, 3.0), (-11.6, 6.0), (11.6, 6.0), (-11.6, 9), (11.6, 9))]))
    parts.append(M.hull_points([(x, y, zz) for x in (-30.4, 30.4) for y, zz in ((-8.8, 6.6), (8.8, 6.6), (-10.6, 8.0), (10.6, 8.0), (-10.6, z + 0.01), (10.6, z + 0.01))]))
    cuts += [box([x - 0.1, -12, z - 0.24], [x + 0.1, 12, z + 0.01]) for x in np.arange(-28.6, 29.0, 2.2)]
    wood = (union(parts) ^ box([-99, -99, 0.0], [99, 99, z])) - union(cuts)
    # the engine
    e, c = [], []
    xb, R = -18.4, 7.0
    e.append(rev_z([(0.0, z - 0.02), (R + 0.6, z - 0.02), (R + 0.6, z + 1.0), (R, z + 1.0), (R, z + 5.6), (R + 0.2, z + 5.8), (R + 0.2, z + 6.6), (R, z + 6.8), (R, z + 12.6), (R + 0.2, z + 12.8), (R + 0.2, z + 13.6), (R, z + 13.8), (R, z + 17.0), (R + 0.45, z + 17.4), (R + 0.45, z + 18.0), (5.4, z + 19.2), (2.9, z + 20.0), (2.9, z + 20.8), (2.2, z + 20.8), (2.2, z + 22.2), (4.2, z + 24.2), (4.2, z + 26.0), (2.8, z + 27.2), (0.0, z + 27.4)], 120).translate([xb, 0, 0]))
    rv = []
    for zz in (z + 1.6, z + 5.2, z + 7.2, z + 12.2, z + 14.2, z + 16.6):
        rv += rivets(R, zz, 44)
    e += [m.translate([xb, 0, 0]) for m in rv + rivets(4.2, z + 25.1, 24) + bolt_circle(0, 0, z + 18.0, 6.8, 24, 0.24, 0.3)]
    door = [boss_x(R - 0.3, 0, z + 3.4, 2.0, 0.9, 40), boss_x(R + 0.55, 0, z + 3.4, 1.5, 0.42, 36), box([R + 0.9, -2.0, z + 3.2], [R + 1.35, 0.6, z + 3.6]), box([R - 0.2, 1.6, z + 2.2], [R + 1.0, 2.6, z + 4.6]) ^ M.hull_points([(xx, y, q) for y in (1.6, 2.6) for xx, q in ((R - 0.4, z + 0.8), (R - 0.4, z + 4.6), (R + 1.0, z + 2.2), (R + 1.0, z + 4.6))])]
    e.append(union(door).rotate([0, 0, -118]).translate([xb, 0, 0]))
    fit = [boss_x(R - 0.2, 0, z + 11.0, 1.15, 0.9, 28), boss_x(R + 0.68, 0, z + 11.0, 0.3, 0.4, 12)] + [boss_x(R - 0.2, 2.6 * s, z + 9.0 + q, 0.5, 1.0, 16) for s, q in ((1, 0.0), (1, 1.6), (1, 3.2))] + [box([R - 1.6, -3.2, z + 6.2], [R + 0.6, -2.6, z + 12.4]) ^ M.hull_points([(xx, y, q) for y in (-3.2, -2.6) for xx, q in ((R - 1.6, z + 5.4), (R - 1.6, z + 12.4), (R + 0.6, z + 7.6), (R + 0.6, z + 12.4))])]
    e.append(union(fit).rotate([0, 0, -62]).translate([xb, 0, 0]))
    e.append(rev_z([(0.0, z + 17.6), (1.5, z + 17.6), (1.5, z + 20.4), (1.9, z + 20.8), (1.9, z + 21.3), (0.6, z + 22.0), (0.6, z + 23.2), (0.0, z + 23.2)], 28).translate([xb + 4.6, 0, 0]))                  # safety valve
    zs = z + 5.6                                                                 # bed, shafts, drums
    for s in (-1, 1):
        a, b = sorted((s * 6.4, s * 7.9))
        e.append(along_y(poly([(-9.4, z - 0.02), (26.0, z - 0.02), (26.0, z + 1.6), (22.6, z + 2.6), (20.6, zs + 1.6), (16.6, zs + 1.6), (14.6, z + 3.0), (9.4, z + 3.0), (7.4, zs + 1.6), (3.4, zs + 1.6), (1.4, z + 3.0), (-9.4, z + 3.0)]), a, b))
        e += [bolt_z(x, s * 7.15, zs + 1.6, 0.3, 0.5) for x in (4.0, 6.8, 17.2, 20.0)] + [bolt_y(x, s * 7.9, z + 1.6, s, 0.28) for x in np.arange(-8.0, 25.0, 3.6)]
    for x, rd, rf in ((5.4, 3.3, 4.9), (18.6, 3.0, 4.7)):                        # drums, their flanges and gears
        e.append(blocked_y(-4.6, 4.6, rd, x, zs, z - 0.02, 0.62))
        c += [along_y((circle((x, zs), rd + 0.8, 72) - circle((x, zs), rd - 0.2, 72)) ^ above(zs - 1.6), y - 0.09, y + 0.09) for y in np.arange(-4.0, 4.1, 0.56)]
        e += [blocked_y(ya, yb, rf, x, zs, z - 0.02, 0.6) for ya, yb in ((-5.4, -4.5), (4.5, 5.4))]
        e.append(along_y((circle((x, zs), rf + 0.4, 96) - circle((x, zs), rf - 0.1, 96)) ^ above(zs - 1.8), 4.3, 5.6))
        e.append(along_y(gear_cs(rf + 0.42, 44, 0.42).translate((x, zs)) ^ above(zs - 1.0), -5.5, -4.6))
        e.append(cyl_y(-7.9, 7.9, x, zs, 1.0, 28))
        e.append(M.hull_points([(xx, y, q) for y in (5.6, 6.3) for xx, q in ((x + 3.2, z - 0.02), (x + 4.6, z - 0.02), (x + 5.2, z + 11.6), (x + 5.9, z + 11.6))]) + M.sphere(0.65, 16).translate([x + 5.55, 5.95, z + 11.8]))                    # friction lever
    for s in (-1, 1):                                                            # cylinders, crossheads, rods, crank discs
        yc = s * 9.4
        e.append(box([-9.6, min(s * 7.8, s * 10.6), z - 0.02], [12.4, max(s * 7.8, s * 10.6), z + 1.4]))
        e.append(blocked(-8.8, -1.4, 2.0, yc, zs - 0.6, z + 1.3, 0.62))
        for x0, x1 in ((-9.4, -8.6), (-1.8, -1.0)):
            e.append(blocked(x0, x1, 2.3, yc, zs - 0.6, z + 1.3, 0.62))
        e += [bolt_x(-9.4, yc + dy, zs - 0.6 + dz, -1, 0.22) for dy, dz in (polar(1.85, 45 * k + 22.5) for k in range(8)) if dz > -1.5]
        e.append(box([-7.8, yc - 1.2, zs + 0.9], [-2.4, yc + 1.2, zs + 2.9]) + box([-8.1, yc - 1.45, zs + 2.85], [-2.1, yc + 1.45, zs + 3.3]))
        e += [bolt_z(x, yc + dy, zs + 3.3, 0.22, 0.28) for x in (-7.4, -5.1, -2.8) for dy in (-1.1, 1.1)]
        e.append(box([-1.2, yc - 1.1, z + 1.3], [3.0, yc + 1.1, zs - 1.6]) + box([0.0, yc - 1.0, zs - 1.65], [2.0, yc + 1.0, zs + 0.5]) + box([-1.2, yc - 0.35, zs - 1.7], [0.2, yc + 0.35, zs - 0.2]))
        cr = (12.0, zs - 0.2)
        e.append(blocked_y(*sorted((s * 7.8, s * 8.9)), 3.1, cr[0], cr[1], z + 1.3, 0.62))
        pin = polar(2.0, 150, cr)
        e.append(along_y(CS.hull(cs_union([circle((1.0, zs - 0.6), 0.55, 18), circle(pin, 0.75, 20)])), *sorted((s * 8.85, s * 9.7))))
        e.append(along_y(poly([(1.0, z + 1.3), (pin[0], z + 1.3), pin, (1.0, zs - 0.6)]), *sorted((s * 9.05, s * 9.5))))
        e.append(along_y(circle(pin, 0.5, 16), *sorted((s * 9.6, s * 10.05))))
    e.append(blocked_y(-7.9, 7.9, 1.0, 12.0, zs - 0.2, z - 0.02, 0.9))
    e.append(blocked_y(-5.4, -4.4, 2.6, 12.0, zs - 0.2, z - 0.02, 0.7))
    e.append(box([24.6, -6.0, z - 0.02], [30.0, 6.0, z + 7.4]))                  # water tank
    for y in (-3.0, 3.0):
        e.append(box([24.2, y - 0.4, z - 0.02], [30.4, y + 0.4, z + 7.7]))
    e += [M.cylinder(0.7, 1.3, 1.3, 24).translate([27.3, 0, z + 7.3])] + [bolt_x(30.0, y, q, 1, 0.22) for y in np.arange(-5.4, 5.5, 1.2) for q in (z + 0.8, z + 6.6)]
    iron = union(e) - union(c)
    return wood + (iron ^ box([-99, -99, z - 0.02], [99, 99, 99]))


@solid
def rigging_pallet():
    """The logging show's iron on a pallet: a spool of main line, three high-lead blocks with their sheaves between
    cheek plates, a coil of chokers."""
    h = SW_H
    parts, cuts = [_plank_skid(27.0, 25.4, h, plank=2.95)], []
    R, x0 = 6.6, -5.8                                                            # spool, axis across the car
    zc = h + R / S2 + 2.0
    parts += [blocked_y(ya, yb, R, x0, zc, h - 0.01, 0.62) for ya, yb in ((-11.4, -10.4), (-0.6, 0.4))]
    parts.append(blocked_y(-10.5, -0.5, 5.0, x0, zc, h - 0.01, 0.62))
    cuts += [along_y((circle((x0, zc), 6, 96) - circle((x0, zc), 4.72, 96)) ^ above(zc - 3.0), y - 0.1, y + 0.1) for y in np.arange(-9.9, -0.9, 0.62)]
    for y, s in ((-11.4, -1), (0.4, 1)):
        cuts.append(along_y(spokes((x0, zc), 2.0, 5.4, 6, 14.0) ^ above(zc - 4.0), *sorted((y - s * 0.4, y + s))))
        parts.append(boss_y(x0, y, zc, 0.9, s * 0.42, 24))

    def block():
        r = 3.9
        m = [M.cylinder(0.75, r + 0.5, r + 0.5, 64), rev_z([(0.0, 0.7), (r - 0.7, 0.7), (r - 0.2, 1.1), (r - 0.75, 1.65), (r - 0.2, 2.2), (r - 0.2, 2.5), (0.0, 2.5)], 64)]
        cheek = cs_union([circle((0, 0), 2.5, 40), poly([(-1.5, 0), (1.5, 0), (1.5, 5.6), (-1.5, 5.6)]), circle((0, 5.6), 1.5, 28)])
        m += [ext_z(cs_union([cheek, circle((0, 0), r - 0.4, 40)]), 0.0, 0.75), ext_z(cheek, 2.45, 3.3), ext_z(circle((0, 5.6), 1.5, 28), 0.0, 3.3), M.cylinder(4.0, 0.9, 0.9, 24), M.cylinder(3.7, 0.55, 0.55, 6).translate([0, 5.6, 0])]
        m += [ext_z(poly([(-1.5, 3.3), (1.5, 3.3), (1.5, 5.6), (-1.5, 5.6)]), 0.0, 3.3)]
        sh = (circle((0, 7.3), 1.9, 32) - circle((0, 7.3), 1.05, 24)) ^ above(5.0)
        return union(m + [ext_z(sh, 0.0, 1.5)])
    for x, y, a in ((7.0, -7.0, 0), (6.4, 5.0, 200)):
        parts.append(block().rotate([0, 0, a]).translate([x, y, h - 0.01]))
    parts.append(block().rotate([0, 0, 95]).translate([-3.4, 7.2, h - 0.01]))
    x, y, r0 = -9.8, 7.6, 2.4                                                    # chokers coiled
    for t in range(3):
        parts.append(M.revolve(CS.circle(0.5, 16).translate((r0 - 0.25 * t, 0.0)), 48).translate([x, y, h + 0.4 + 0.76 * t]) ^ box([-99, -99, h - 0.01], [99, 99, 99]))
        parts.append(M.revolve(CS.circle(0.5, 16).translate((r0 - 1.0 - 0.25 * t, 0.0)), 48).translate([x, y, h + 0.4 + 0.76 * t]) ^ box([-99, -99, h - 0.01], [99, 99, 99]))
    parts.append(rev_z([(0.9, h - 0.01), (2.4, h - 0.01), (1.9, h + 1.9), (0.9, h + 1.9)], 48).translate([x, y, 0]))
    parts.append(M.cylinder(3.6, 0.75, 0.75, 20).translate([x + 2.2, y + 2.6, h - 0.01]))
    return union(parts) - union(cuts)


@solid
def cordwood_pallet():
    """Four-foot cordwood for the boiler, stacked between stakes on a skid: split billets with their end grain
    showing, a few thrown on top."""
    h = SW_H
    parts = [_plank_skid(17.0, 22.0, h, plank=2.8)]
    rng = np.random.default_rng(12)
    z = h - 0.02
    y0, y1 = -9.2, 9.2
    L = 6.7
    for row in range(5):
        y = y0 + rng.uniform(0, 0.3)
        hz = 1.95
        while y < y1 - 0.6:
            w = min(rng.uniform(1.7, 2.6), y1 - y)
            if w < 0.9:
                break
            j = lambda q: rng.uniform(-q, q)
            kind = rng.integers(0, 3)
            if kind == 0:
                pts = [(y, z), (y + w, z), (y + w, z + hz * 0.75), (y + w * 0.6, z + hz + 0.1), (y, z + hz * 0.85)]
            elif kind == 1:
                pts = [(y, z), (y + w, z), (y + w + 0.02, z + hz + j(0.12)), (y + 0.02, z + hz * 0.9 + j(0.12))]
            else:
                pts = [(y + 0.12, z), (y + w - 0.12, z), (y + w, z + 0.7), (y + w, z + hz * 0.8), (y + w / 2, z + hz + 0.12), (y, z + hz * 0.8), (y, z + 0.7)]
            dx = j(0.45)
            parts.append(along_x(CS.hull(CS([np.array(pts)])), -L + dx, L + j(0.45)))
            y += w - 0.04
        parts.append(box([-L + 0.6, y0 + 0.2, z - 0.01], [L - 0.6, y1 - 0.2, z + hz * 0.98]))
        z += hz - 0.06
    for k in range(5):
        pts = np.array([(-0.9, 0.0), (0.9, 0.0), (0.8, 1.1), (0.0, 1.8), (-0.9, 1.0)])
        parts.append(along_x(CS([pts]), -6.0, 6.0).rotate([0, 0, rng.uniform(-24, 24)]).translate([rng.uniform(-0.6, 0.6), -6.4 + 3.2 * k, z - 0.12]))
    parts += [box([sx * 5.2 - 0.7, min(sy * 9.2, sy * 10.8), h - 0.01], [sx * 5.2 + 0.7, max(sy * 9.2, sy * 10.8), h + 12.4]) for sx in (-1, 1) for sy in (-1, 1)]
    return union(parts)


def scene_donkey():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, donkey(), "Caramel", (SD_Z, "Titan Gray"), 43.0, zd)
    _place(s, rigging_pallet(), "Cocoa Brown", (SW_H, "Titan Gray"), 96.0, zd)
    _place(s, cordwood_pallet(), "Cocoa Brown", (SW_H, "Caramel"), 123.0, zd)
    return s


SCENES = {"bandmill": scene_bandmill, "logcarriage": scene_carriage, "donkey": scene_donkey}
