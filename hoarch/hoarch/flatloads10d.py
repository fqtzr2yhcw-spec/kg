"""Flatcar loads: heavy equipment and construction (LOADS_HEAVY.md): an electric mining shovel's dipper with its door, handle and
bail; a dragline bucket with its chains and boom point sheaves; an excavator's boom, stick, cylinders, counterweight and bucket.
Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic equipment: no maker's name, model
number or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, loft, polar
from .flatloads8 import stroke
from .flatloads10 import chain_flat, over_chain, tie_chain
from .flatloads10b import blade_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect


def stamp(pts, seg=40):
    """The hull of successive circles [(x, y, r), ...]: a plate or a box beam's outline that swells and bends."""
    c = [circle((x, y), r, seg) for x, y, r in pts]
    return cs_union([CS.hull(cs_union([a, b])) for a, b in zip(c, c[1:])])


def boss_y(x, z, r, y0, y1, drop=None):
    """A round boss out of a wall at y0 to y1 (either way), its underside carried back to the wall at 45 degrees."""
    d = abs(y1 - y0) if drop is None else drop
    a, b = sorted((y0, y1))
    out = cyl_y(*sorted((y1, y1 - math.copysign(0.4, y1 - y0))), x, z, r, 28)
    wall = cyl_y(*sorted((y0, y0 + math.copysign(0.05, y1 - y0))), x, z, r, 28)
    return cyl_y(a, b, x, z, r, 28) + M.batch_hull([out, wall.translate([0, 0, -d]), wall])


def lying(x0, y, z, segs, d=1, seg=40):
    """A cylinder lying along x on a deck at z, from its [(length, radius), ...], every size with its own 45 degree bed.
    Returns the solids, the axis height and the far x."""
    out, x, zc = [], x0, z + 0.8 + max(r for _, r in segs)
    for L, r in segs:
        a, b = sorted((x, x + d * L))
        out += [cyl_x(a, b, y, zc, r, seg), along_x(keel(y, zc, r, z - 0.01), a, b)]
        x += d * L
    return out, zc, x


def eye_y(x, y, zc, r, z, w=1.2):
    """A cylinder's end eye, its pin across the car, on a block down to the deck at z."""
    q = 0.71 * r
    return cyl_y(y - w, y + w, x, zc, r, 30) + M.hull_points([(x + dx, y + dy, zz) for dy in (-w, w) for dx, zz in ((-r, zc), (r, zc), (q, zc - q), (-q, zc - q))]) + box([x - q, y - w, z - 0.01], [x + q, y + w, zc]) - cyl_y(y - w - 1, y + w + 1, x, zc, r * 0.42, 18)


# ================================================================== 1. the shovel's dipper
DP_Z = 24.9                  # red below, the lip and teeth in steel above
DS_Z = 2.4
DP_H = 24.0
_dx0 = lambda z: -13.0 + 0.045 * z
_dx1 = lambda z: 13.0 - 0.055 * z
_dy = lambda z: 15.5 - 0.040 * z


def _dp_sec(z, g=0.0):
    return rrect(_dx0(z) - g, -_dy(z) - g, _dx1(z) + g, _dy(z) + g, 3.2 + g)


@solid
def shovel_dipper():
    """A 14 cu yd shovel dipper standing on its door frame, mouth up: the box tapering to the lip, six teeth on their adapters
    with shrouds between, wing plates, wear strips down the front, stiffening bands, the bail trunnions and the handle lugs."""
    m = [loft(_dp_sec(0), 0, _dp_sec(DP_H), DP_H)]
    for z, g, h in ((0.0, 0.7, 2.2), (9.0, 0.6, 1.4), (17.6, 0.6, 1.3)):         # door frame flange and two bands
        if z:
            m.append(loft(_dp_sec(z - g, 0.0), z - g, _dp_sec(z, g), z))
        m.append(ext_z(_dp_sec(z + h / 2, g), z, z + h))
    body = union(m)
    wall = 1.25
    body = body - loft(_dp_sec(0, -wall), -0.1, _dp_sec(DP_H + 0.2, -wall), DP_H + 0.2)
    body = body - along_y(poly([(-30, 19.6), (_dx0(20) + 1, 19.6), (_dx1(24) - 2.0, 24.0), (30, 24.0), (30, 50), (-30, 50)]), -40, 40)
    m = [body]
    xl = _dx1(24.0)
    m.append(loft(rrect(xl - 1.7, -13.6, xl, 13.6, 0.5), 23.0, rrect(xl - 1.3, -13.3, xl - 0.2, 13.3, 0.4), 26.8))     # the lip
    for y in np.linspace(-12.1, 12.1, 6):                                 # adapters and teeth
        m.append(M.hull_points([(xl + dx, y + dy, z) for dx, z, w in ((-0.3, 19.2, 1.0), (1.1, 21.0, 1.35), (1.1, 26.4, 1.35), (-2.2, 24.2, 1.35), (-2.2, 26.4, 1.35), (0.8, 28.3, 1.15), (-1.7, 28.3, 1.15)) for dy in (-w, w)]))
        m.append(M.hull_points([(xl + dx, y + dy, z) for dx, z, w in ((0.6, 27.9, 1.05), (-1.5, 27.9, 1.05), (0.1, 32.8, 0.8), (-0.6, 32.8, 0.8)) for dy in (-w, w)]))
        m.append(cyl_y(y - 1.5, y + 1.5, xl - 0.4, 25.8, 0.45, 12))
    for y in np.linspace(-9.68, 9.68, 5):                                 # shrouds
        m.append(M.hull_points([(xl + dx, y + dy, z) for dx, z in ((-1.8, 25.0), (-0.4, 23.2), (0.5, 24.2), (0.5, 26.6), (-1.8, 26.6), (-0.4, 27.8)) for dy in (-0.85, 0.85)]))
    for s in (-1, 1):                                                     # wing plates up the front corners
        y = s * _dy(22)
        m.append(M.hull_points([(x, y + dy, z) for x, z in ((xl - 7.5, 20.0), (xl - 1.2, 18.2), (xl - 1.2, 25.6), (xl - 2.6, 25.6), (xl - 7.5, 22.7)) for dy in (-0.65 * s, 0.35 * s)]))
        m.append(boss_y(-1.0, 13.2, 2.5, s * 14.4, s * 16.3, 2.3) + cyl_y(*sorted((s * 14.6, s * 16.7)), -1.0, 13.2, 1.3, 24))
        for x in (-8.5, 6.2):                                             # side posts between the bands
            m.append(M.hull_points([(x + dx, s * (_dy(z) + g), z) for dx in (-0.6, 0.6) for z in (1.5, 17.8) for g in (-0.3, 0.5)]))
    for y in np.linspace(-11.2, 11.2, 7):                                 # wear strips on the front
        m.append(M.hull_points([(_dx1(z) + g, y + dy, z) for dy in (-0.85, 0.85) for z in (2.0, 17.8) for g in (-0.3, 0.42)]))
    xb = _dx0(0)
    for y in (-9.6, 9.6):                                                 # the handle's lugs, and the pitch braces' above
        for d in (-2.0, 2.0):
            m.append(along_y(CS.hull(cs_union([circle((xb - 2.4, 4.4), 2.1, 28), CS.square((2.4, 11.0)).translate((xb - 0.6, 0.0)), CS.square((2.6, 1.0)).translate((xb - 3.6, 0.0))])) - circle((xb - 2.4, 4.4), 0.85, 20), y + d - 0.65, y + d + 0.65))
        m.append(along_y(poly([(xb + 1.0, 10.8), (xb - 2.4, 14.2), (xb - 2.4, 16.8), (xb - 1.6, 17.6), (xb + 1.2, 17.6)]) - circle((xb - 1.1, 15.4), 0.7, 18), y - 1.0, y + 1.0))
    return union(m)


@solid
def dipper_skid():
    """The plank skid under the dipper, with cleats against its door frame."""
    m = [_plank_skid(32.0, 33.4, DS_Z, plank=2.9)]
    m += [box([x - 0.85, -4.6, DS_Z - 0.01], [x + 0.85, 4.6, DS_Z + 1.5]) for x in (-15.0, 15.0)]
    return union(m)


DD_Z = 2.2


@solid
def dipper_door():
    """The dipper's door lying on a skid, outside up: the ribbed plate, two hinge arms with their eyes, the latch bar with its lever
    and the pair of snubbers."""
    z = DD_Z
    m = [_plank_skid(33.0, 31.4, z, plank=2.75)]
    zb = z - 0.01
    m += [ext_z(rrect(-15.2, -14.2, 9.4, 14.2, 2.4), zb, z + 1.5), ext_z(rrect(-14.6, -13.6, 8.8, 13.6, 2.0) - rrect(-13.6, -12.6, 7.8, 12.6, 1.4), z, z + 2.3)]
    for s in (-1, 1):
        y = s * 8.2
        m += [along_y(poly([(-14.0, zb), (-14.0, z + 2.6), (-11.0, z + 4.0), (6.0, z + 4.6), (13.5, z + 4.4), (13.5, zb)]), y - 1.0, y + 1.0)]
        m += [eye_y(13.8, y, z + 2.3, 2.1, z, 1.7)]
        m += [ext_z(rrect(-14.2, y - 1.7, 9.0, y + 1.7, 0.4), z, z + 1.9)]
        m += [cyl_x(-6.4, -1.2, s * 4.4, z + 2.9, 1.35, 28) + box([-6.4, s * 4.4 - 0.96, z], [-1.2, s * 4.4 + 0.96, z + 2.9]), box([-7.2, s * 4.4 - 1.5, z], [-6.3, s * 4.4 + 1.5, z + 4.2]), box([-1.3, s * 4.4 - 1.5, z], [-0.4, s * 4.4 + 1.5, z + 4.2])]
    for x in (-9.6, 2.4, 7.0):
        m.append(box([x - 0.5, -13.4, z], [x + 0.5, 13.4, z + 2.4]))
    m += [ext_z(rrect(-16.0, -1.4, 5.0, 1.4, 0.4), zb, z + 2.2), ext_z(rrect(-16.4, -0.8, 1.0, 0.8, 0.3), z, z + 3.1), M.cylinder(3.6, 1.9, 1.9, 30).translate([4.6, 0, z]), M.cylinder(4.2, 1.0, 1.0, 6).translate([4.6, 0, z]),
          ext_z(stamp([(4.6, 0, 1.0), (7.0, 5.4, 0.7)]), z, z + 3.2)]
    m += [bolt_z(x, y, z + 1.5, 0.38, 0.35) for x in (-12.2, -7.8, 0.4, 4.6) for y in (-11.4, 11.4)]
    return union(m)


DH_Z = 2.2
DH_L = 90.0


@solid
def dipper_handle():
    """The dipper handle lying on its timbers with the racks up: two box legs with their rack teeth, side plates and stops, the
    torque tube that ties them, and the forked ends that pin to the dipper."""
    z, L = DH_Z, DH_L
    zb, h = z - 0.01, 4.4
    m = [box([x - 1.7, -16.0, 0], [x + 1.7, 16.0, z]) for x in (5.0, 25.0, 45.0, 64.0)] + [box([74.0, -16.0, 0], [85.0, 16.0, z])]
    for s in (-1, 1):
        y = s * 9.6
        m.append(box([0.6, y - 2.9, 0], [L - 0.6, y + 2.9, z]))
        m += [box([1.5, y - 1.9, zb], [L - 6.0, y + 1.9, z + h]), box([1.5, y - 2.3, zb], [L - 6.0, y + 2.3, z + 0.7]), box([1.5, y - 2.3, z + h - 0.75], [L - 6.0, y + 2.3, z + h]) ,
              M.hull_points([(x, y + dy, q) for x in (1.5, L - 6.0) for dy, q in ((-1.9, z + h - 1.2), (1.9, z + h - 1.2), (-2.3, z + h - 0.74), (2.3, z + h - 0.74))])]
        m += [box([x - 0.35, y - 2.3, z], [x + 0.35, y + 2.3, z + h - 0.2]) for x in np.linspace(9, L - 12, 9)]
        n = int((L - 26.0) / 1.7)
        t = poly([(-0.6, 0), (0.6, 0), (0.3, 1.05), (-0.3, 1.05)])
        m += [along_y(t, y - 1.45, y + 1.45).translate([4.6 + 1.7 * k, 0, z + h - 0.02]) for k in range(n)]
        m += [box([1.5, y - 1.9, z + h - 0.1], [3.3, y + 1.9, z + h + 1.5]), box([L - 21.0, y - 1.9, z + h - 0.1], [L - 19.2, y + 1.9, z + h + 1.3])]
        for d in (-1.45, 1.45):                                           # the fork
            m.append(along_y(CS.hull(cs_union([circle((L - 2.6, z + 2.6), 2.3, 28), CS.square((3.0, h)).translate((L - 9.0, z)), CS.square((3.2, 1.0)).translate((L - 4.2, zb))])) - circle((L - 2.6, z + 2.6), 0.9, 20), y + d - 0.62, y + d + 0.62))
    zc = z + 3.0
    m += [cyl_y(-9.0, 9.0, 79.5, zc, 2.7, 40), M.hull_points([(79.5 + dx, y, q) for y in (-8.5, 8.5) for dx, q in ((-1.91, zc - 1.91), (1.91, zc - 1.91), (-0.81, zb), (0.81, zb), (-3.0, zb), (3.0, zb))])]
    m += [cyl_y(y - 0.5, y + 0.5, 79.5, zc, 3.0, 40) for y in (-4.0, 4.0)]
    m += [box([24.0, -8.4, zb], [26.0, 8.4, z + 1.6]), box([63.0, -8.4, zb], [65.0, 8.4, z + 1.6])]
    return union(m)


BA_Z = 2.2


@solid
def dipper_bail():
    """The dipper's bail lying on its skid: the forged yoke down to two trunnion eyes, and the equalizer sheave between its cheeks."""
    z = BA_Z
    zb = z - 0.01
    m = [_plank_skid(25.6, 33.4, z, plank=2.85)]
    pts = [(-9.2, -13.3), (-3.0, -13.0), (2.8, -10.0), (6.6, -5.0), (7.6, 0.0), (6.6, 5.0), (2.8, 10.0), (-3.0, 13.0), (-9.2, 13.3)]
    yoke = cs_union([stroke(pts, 3.4)] + [circle((-9.0, s * 13.2), 3.0, 36) for s in (-1, 1)])
    m += [ext_z(yoke, zb, z + 2.9), ext_z(yoke.offset(-0.5, JoinType.Round), z + 2.8, z + 3.4), ext_z(stroke(pts[1:-1], 1.0), z, z + 3.9)]
    holes = [M.cylinder(9, 1.35, 1.35, 28).translate([-9.0, s * 13.2, z + 0.4]) for s in (-1, 1)]
    m += [ext_z(circle((-9.0, s * 13.2), 2.2, 32), z, z + 3.9) for s in (-1, 1)]
    r, xc = 6.2, 1.2
    ck = CS.hull(cs_union([circle((xc, 0), 4.4, 48), rrect(6.0, -4.0, 9.6, 4.0, 0.8)]))
    m += [ext_z(ck, zb, z + 1.2), rev_z([(0, z + 1.1), (r - 1.0, z + 1.1), (r, z + 2.1), (r, z + 2.35), (r - 1.05, z + 3.2), (r - 1.05, z + 3.5), (r, z + 4.35), (r, z + 4.9), (0, z + 4.9)], 72).translate([xc, 0, 0])]
    m += [ext_z(ck ^ rrect(-1.6, -2.6, 9.6, 2.6, 0.6), z + 4.8, z + 5.7), ext_z(rrect(6.2, -4.0, 9.6, 4.0, 0.8), zb, z + 5.7), M.cylinder(6.6, 1.3, 1.3, 28).translate([xc, 0, zb])]
    m += [bolt_z(xc + polar(3.6, a)[0], polar(3.6, a)[1], z + 4.9, 0.35, 0.35) for a in range(60, 301, 40)]
    return union(m) - union(holes)


@solid
def handle_chain():
    """A chain over the dipper's handle."""
    return over_chain(24.6, 9.7, 32.6)


def scene_dipper():
    L = ft(60.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    F._put(s, "Black", blade_chain().rotate([0, 0, 180]).translate([15.0, 0, zd]))
    x = 34.6
    F._put(s, "Cocoa Brown", dipper_skid().translate([x, 0, zd]))
    b = shovel_dipper().rotate([0, 0, 180])
    for col, part in (("Red", b.trim_by_plane((0, 0, -1), -DP_Z - 1e-3)), ("Silver", b.trim_by_plane((0, 0, 1), DP_Z + 1e-3))):
        F._put(s, col, part.translate([x, 0, zd + DS_Z]))
    x += 18.0
    _place(s, dipper_handle(), "Cocoa Brown", (DH_Z, "Titan Gray"), x + DH_L / 2, zd)
    for q in (15.0, 55.0):
        F._put(s, "Black", handle_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x + q - 0.55, 0, zd]))
    x += DH_L + 2.0
    _place(s, dipper_door(), "Cocoa Brown", (DD_Z, "Red"), x + 16.5, zd)
    _place(s, dipper_bail(), "Cocoa Brown", (BA_Z, "Red"), x + 33.0 + 1.6 + 12.8, zd)
    return s


# ================================================================== 2. the dragline bucket
DG_Z = 2.2                   # shoes, lip and teeth in steel, the bucket red above
RK_Z = 2.2
SH_Z = 2.2
TC_Z = 2.0


@solid
def drag_bucket():
    """A 15 cu yd dragline bucket on its shoes: the bowl with its round heel, stiffening rails and heel plates, the lip with five
    teeth, the drag hitches at the cheeks, the hoist trunnions and the arch over the mouth."""
    H = 17.0
    s0, s1 = rrect(-22.0, -13.4, 17.0, 13.4, 6.0), rrect(-24.2, -15.4, 17.0, 15.4, 7.0)
    at = lambda z, g=0.0: rrect(-22.0 - 2.2 * z / H - g, -13.4 - 2.0 * z / H - g, 17.0, 13.4 + 2.0 * z / H + g, 6.0 + z / H + g)
    m = [loft(s0, 0, s1, H)]
    for z, g, h in ((5.0, 0.5, 1.1), (H - 1.9, 0.9, 1.9)):
        m += [loft(at(z - g), z - g, at(z, g), z), ext_z(at(z + h / 2, g), z, z + h)]
    for y in (-8.0, 0.0, 8.0):                                            # ribs up the heel
        m.append(M.hull_points([(-22.0 - 2.2 * z / H - g, y + dy, z) for dy in (-0.7, 0.7) for z in (0.0, 15.6) for g in (-1.0, 0.75)]))
    for s in (-1, 1):                                                     # and the sides
        for x in (-13.0, 2.0, 9.0):
            m.append(M.hull_points([(x + dx, s * (13.4 + 2.0 * z / H + g), z) for dx in (-0.65, 0.65) for z in (0.0, 15.6) for g in (-1.0, 0.6)]))
    m = [union(m) - loft(rrect(-20.7, -12.1, 45.0, 12.1, 4.7), 1.5, rrect(-22.9, -14.1, 45.0, 14.1, 5.7), H + 0.2)
         - along_y(poly([(17.6, 2.0), (12.6, H + 0.1), (12.6, 40), (60, 40), (60, 2.0)]), -40, 40)]
    lip = poly([(10.0, -13.4), (18.4, -13.4), (21.4, -5.0), (21.4, 5.0), (18.4, 13.4), (10.0, 13.4)])
    m += [ext_z(lip, 0, 1.2), M.hull_points([(x, y, z) for x, y in ((12.0, -12.4), (18.0, -12.4), (20.6, -5.0), (20.6, 5.0), (18.0, 12.4), (12.0, 12.4)) for z in (0.5, 1.7)])]
    for y in (-11.6, -5.8, 0.0, 5.8, 11.6):                               # adapters and teeth
        xe = 18.7 if abs(y) > 8 else 21.2
        m += [M.hull_points([(xe + dx, y + dy, z) for dx, w, z in ((-3.6, 1.5, 0), (-3.6, 1.5, 1.9), (-1.6, 1.5, 2.15), (1.8, 1.25, 2.0), (1.8, 1.25, 0)) for dy in (-w, w)]),
              M.hull_points([(xe + dx, y + dy, z) for dx, w, z in ((1.6, 1.05, 0), (1.6, 1.05, 1.7), (7.2, 0.75, 0), (7.2, 0.75, 0.6)) for dy in (-w, w)])]
    for s in (-1, 1):
        y0 = s * 13.6
        for d in (-0.95, 0.95):                                           # drag hitch: a clevis at each cheek
            m.append(along_y(CS.hull(cs_union([circle((17.6, 6.6), 2.0, 28), CS.square((3.0, 9.6)).translate((11.0, 0)), CS.square((2.0, 1.0)).translate((15.4, 0))])) - circle((17.8, 6.8), 0.8, 20), y0 + d - 0.55, y0 + d + 0.55))
        m.append(boss_y(-7.0, 10.4, 2.3, s * 13.9, s * 16.5, 2.4) + cyl_y(*sorted((s * 14.2, s * 16.8)), -7.0, 10.4, 1.2, 22))
        m.append(ext_z(rrect(-23.0, min(s * 6.0, s * 14.4), -14.0, max(s * 6.0, s * 14.4), 3.0) ^ at(0, 0.8), 0, 1.4))
    arch = poly([(-15.9, 12.0), (-15.9, 18.6), (-7.2, 27.3), (7.2, 27.3), (15.9, 18.6), (15.9, 12.0)]) - poly([(-13.7, 8.0), (-13.7, 17.2), (-5.6, 25.1), (5.6, 25.1), (13.7, 17.2), (13.7, 8.0)])
    m.append(along_x(arch, 8.2, 12.2) ^ (M.cube([200, 200, 200], True).translate([0, 0, 114.2]) + loft(at(12.0, 0.0), 12.0, at(14.21, 0.9), 14.21)))
    m.append(along_x(arch.offset(-0.55, JoinType.Miter), 7.7, 12.7) ^ box([-50, -50, H - 0.5], [50, 50, 60]))
    m += [along_y(CS.hull(cs_union([circle((10.2, 28.6), 1.5, 24), CS.square((4.4, 0.6)).translate((8.0, 26.8))])) - circle((10.2, 28.6), 0.6, 16), y - 0.55, y + 0.55) for y in (-4.6, -2.4, 2.4, 4.6)]
    return union(m)


def big_chain(pts, k=1.9):
    """Dragline chain: links k times a tie-down chain's, along a path."""
    return chain_flat([(x / k, y / k) for x, y in pts]).scale([k, k, k])


@solid
def drag_rigging():
    """The bucket's rigging laid out on a skid: the spreader bar and the hoist chains up to the dump block, and the two drag chains
    folded beside each other with the clevis they share."""
    z = RK_Z
    m = [_plank_skid(52.0, 33.4, z, plank=2.89)]
    lay = lambda s: s.translate([0, 0, z - 0.01])
    q = [ext_z(rrect(-24.0, -10.8, -21.0, 10.8, 1.0), 0, 2.5), ext_z(rrect(-23.2, -9.6, -21.8, 9.6, 0.5), 2.4, 2.9)]       # spreader bar
    q += [ext_z(circle((-22.5, s * 11.4), 2.4, 30) - circle((-22.5, s * 11.4), 0.95, 20), 0, 2.7) for s in (-1, 1)]
    q += [big_chain([(-20.6, s * 11.2), (-8.6, s * 3.0)]) for s in (-1, 1)]
    ck = CS.hull(cs_union([circle((-3.4, 0), 4.2, 44), circle((-8.4, 0), 2.9, 30)]))                             # dump block
    q += [ext_z(ck, 0, 1.0), rev_z([(0, 0.9), (3.6, 0.9), (4.5, 1.8), (3.6, 2.6), (3.6, 2.8), (4.5, 3.6), (4.5, 3.9), (0, 3.9)], 60).translate([-3.4, 0, 0]), ext_z(ck.offset(-0.8, JoinType.Round), 3.8, 4.6), ext_z(rrect(-11.0, -2.6, -7.4, 2.6, 1.0), 0, 4.6),
          ext_z(circle((-3.4, 0), 1.2, 24), 4.5, 5.1)] + [bolt_z(-8.8, y, 4.6, 0.4, 0.35) for y in (-1.5, 1.5)]
    for s in (-1, 1):                                                     # drag chains, folded
        q.append(big_chain([(-14.0, s * 14.2), (20.4, s * 14.2)]))
        q.append(big_chain([(20.4, s * 14.2), (21.6, s * 11.6), (20.4, s * 9.4)]))
        q.append(big_chain([(20.4, s * 9.4), (3.6, s * 9.4)]))
        q.append(big_chain([(3.6, s * 9.4), (8.0, s * 4.4), (15.0, s * 2.0)]))
        q.append(ext_z(circle((-15.0, s * 14.0), 2.2, 26) - circle((-15.0, s * 14.0), 0.9, 18), 0, 2.3))
    cl = CS.hull(cs_union([circle((15.4, 0), 3.2, 32), circle((22.4, 0), 2.0, 26)]))
    q += [ext_z(cl - circle((22.4, 0), 0.9, 18), 0, 2.4), ext_z(cl.offset(-0.7, JoinType.Round) - circle((22.4, 0), 1.2, 18), 2.3, 3.0), M.cylinder(3.7, 0.9, 0.9, 6).translate([15.4, 0, 0])]
    return union(m + [lay(union(q)) ^ box([-26.0, -16.7, 0], [26.0, 16.7, 40])])


@solid
def point_sheaves():
    """The boom point sheaves on a pallet: two pairs of spoked 56 in sheaves lying one on another, grooves and hubs showing."""
    z = SH_Z
    m = [_plank_skid(18.0, 33.4, z, plank=3.0)]
    r = 8.1
    cs = circle((0, 0), r - 2.2, 72) - cs_union([(circle((0, 0), r - 2.6, 60) - circle((0, 0), 2.9, 40)) ^ CS.hull(cs_union([circle(polar(1.9, a), 0.2, 8)] + [circle(polar(12, a + d), 0.2, 8) for d in (-21, 21)])) for a in range(0, 360, 60)])
    for y in (-8.35, 8.35):
        for k in range(2):
            z0 = z + 3.3 * k
            rim = rev_z([(r - 2.4, z0 - 0.02), (r, z0 - 0.02), (r, z0 + 0.35), (r - 1.25, z0 + 1.45), (r - 1.25, z0 + 1.75), (r, z0 + 2.85), (r, z0 + 3.3), (r - 2.4, z0 + 3.3)], 90)
            m.append((rim + ext_z(cs, z0 - 0.02, z0 + 2.2) + ext_z(circle((0, 0), 2.9, 44), z0 - 0.02, z0 + 3.3)).translate([0, y, 0]))
        zt = z + 6.6
        m += [ext_z(circle((0, y), 2.2, 36) - circle((0, y), 1.1, 24), zt - 0.02, zt + 0.5)] + [bolt_z(polar(1.65, a)[0], y + polar(1.65, a)[1], zt + 0.5, 0.26, 0.25) for a in range(0, 360, 60)]
    m += [box([-8.4, -0.85, z - 0.01], [8.4, 0.85, z + 1.4])]
    return union(m)


@solid
def tooth_crate():
    """A low crate of spare teeth, adapters and lip shrouds, in rows."""
    z = TC_Z
    W, Lx = 33.0, 21.0
    m = [_plank_skid(Lx, W, z, plank=3.0)]
    zb = z - 0.01
    for y in np.linspace(-13.4, 13.4, 9):                                 # teeth, points out
        m.append(M.hull_points([(x, y + dy, q) for x, w, q in ((-1.0, 1.15, zb), (-1.0, 1.15, z + 1.9), (-8.4, 0.75, zb), (-8.4, 0.75, z + 0.7)) for dy in (-w, w)]) - box([-1.6, y - 0.55, z + 0.6], [0, y + 0.55, z + 1.4]))
    for y in np.linspace(-12.6, 12.6, 6):                                 # adapters
        m += [M.hull_points([(x, y + dy, q) for x, w, q in ((1.4, 1.7, zb), (1.4, 1.7, z + 1.0), (4.4, 1.7, zb), (4.4, 1.7, z + 2.9)) for dy in (-w, w)]), M.hull_points([(x, y + dy, q) for x, w, q in ((4.2, 1.2, zb), (4.2, 1.2, z + 2.4), (8.0, 0.8, zb), (8.0, 0.8, z + 1.2)) for dy in (-w, w)])]
        m.append(cyl_y(y - 1.75, y + 1.75, 3.4, z + 1.3, 0.55, 14))
    m += [box([-0.4, -W / 2 + 0.6, zb], [0.6, W / 2 - 0.6, z + 1.2]), box([-Lx / 2, -W / 2, zb], [Lx / 2, -W / 2 + 0.8, z + 1.2]), box([-Lx / 2, W / 2 - 0.8, zb], [Lx / 2, W / 2, z + 1.2])]
    return union(m)


def scene_dragline():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    F._put(s, "Black", blade_chain().rotate([0, 0, 180]).translate([15.0, 0, zd]))
    b = drag_bucket()
    bb = b.bounding_box()
    x = 17.5 - bb[0]
    for col, part in (("Titan Gray", b.trim_by_plane((0, 0, -1), -DG_Z - 1e-3)), ("Maroon Red", b.trim_by_plane((0, 0, 1), DG_Z + 1e-3))):
        F._put(s, col, part.translate([x, 0, zd]))
    x += bb[3] + 1.8
    _place(s, drag_rigging(), "Cocoa Brown", (RK_Z, "Iron Gray Metallic"), x + 26.0, zd)
    x += 52.0 + 1.8
    _place(s, point_sheaves(), "Cocoa Brown", (SH_Z, "Titan Gray"), x + 9.0, zd)
    x += 18.0 + 1.8
    _place(s, tooth_crate(), "Cocoa Brown", (TC_Z, "Silver"), x + 10.5, zd)
    F._put(s, "Black", blade_chain().translate([x + 23.0, 0, zd]))
    return s


# ================================================================== 3. the excavator's boom and stick
EB_T = 9.0                   # a boom 2 ft 7 in through, on its side
ES_T = 7.6
CY_Z = 2.2
CW_Z = 2.2
EX_Z = 2.2
_BOOM = [(0.0, 0.0, 2.7), (13.0, 7.6, 4.3), (28.0, 15.0, 5.5), (39.0, 17.9, 6.0), (50.0, 16.6, 5.4), (68.0, 9.8, 4.1), (86.0, 2.0, 2.4)]
_STICK = [(0.0, 3.0, 2.0), (9.0, 1.6, 4.2), (22.0, 0.8, 3.5), (44.0, -0.8, 2.2)]


def _beam(st, T):
    """A welded box beam on its side: the two side plates with the flanges just inside their edges, and a weld line."""
    o = stamp(st)
    i = o.offset(-0.35, JoinType.Round)
    return [ext_z(o, 0, 1.0), ext_z(i, 0, T), ext_z(o, T - 1.0, T)]


def _pin(x, y, r, T, z0=0.0, bore=True):
    p = [ext_z(circle((x, y), r, 32), z0, T + 0.9), ext_z(circle((x, y), r + 0.7, 36), T - 0.1, T + 0.45)]
    return p, ([M.cylinder(3, r * 0.5, r * 0.5, 22).translate([x, y, T - 0.6])] if bore else [M.cylinder(0.01, 0.01, 0.01, 3)])


def _ram(a, b, zc, r, rod, f=0.62):
    """A hydraulic ram in the plane of the bed between two pins, on its own 45 degree bed: barrel, gland, rod and eyes."""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    q, x = [], 1.2
    for ln, rr in ((L * f - 1.2, r), (1.3, r + 0.35), (L * (1 - f) - 2.5, rod)):
        q += [cyl_x(x, x + ln + 0.02, 0, zc, rr, 36), along_x(keel(0, zc, rr, 0.0), x, x + ln + 0.02)]
        x += ln
    q += [ext_z(circle((0, 0), r + 0.2, 28), 0, zc + r * 0.75), ext_z(circle((L, 0), rod + 0.9, 26), 0, zc + rod + 0.2)]
    q += [cyl_x(2.4, L * f - 1.0, r * 0.55, zc + r * 0.9, 0.42, 12)]
    return union(q).rotate([0, 0, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))]).translate([a[0], a[1], 0])


@solid
def excavator_boom():
    """A 90-ton excavator's 25 ft boom lying on its side: the box beam swelling to its bend, doubler plates round the pins, the stick
    cylinder along its back, the oil lines clipped down its side and the work lamp."""
    T = EB_T
    m, cut = _beam(_BOOM, T), []
    for x, y, r in ((0.0, 0.0, 1.9), (38.4, 14.4, 1.9), (86.0, 2.0, 1.7), (37.0, 24.6, 1.5)):
        p, c = _pin(x, y, r, T)
        m += p
        cut += c
    m += [ext_z(stamp([(34.0, 20.0, 1.6), (37.0, 24.6, 2.3), (41.0, 20.0, 1.6)]), 0, T), ext_z(stamp([(-0.6, -0.4, 2.9), (7.0, 4.1, 2.2)]), T - 0.1, T + 0.35), ext_z(stamp([(86.0, 2.0, 2.6), (77.0, 5.9, 2.0)]), T - 0.1, T + 0.35),
          ext_z(stamp([(33.0, 13.0, 2.4), (38.4, 14.4, 3.0), (44.0, 13.6, 2.4)]), T - 0.1, T + 0.35)]
    m.append(_ram((40.0, 25.0), (76.5, 12.0), 4.4, 2.4, 1.2))
    m.append(ext_z(circle((42.6, 22.8), 1.5, 20), 0, 4.0))
    m.append(ext_z(stamp([(73.5, 9.0, 1.2), (76.5, 12.0, 1.7), (79.0, 6.4, 1.2)]), 0, T * 0.75))
    for k in (0.0, 1.15, 2.3):                                            # oil lines
        m.append(ext_z(stroke([(4.0, 4.6 + k * 0.8), (14.0, 10.4 + k), (27.0, 17.2 + k * 0.9), (33.6, 19.0 + k * 0.7)], 0.6), T - 0.2, T + 0.62))
        m.append(ext_z(stroke([(43.2, 20.6 - k), (52.0, 18.4 - k), (66.0, 12.6 - k * 0.9), (74.0, 9.2 - k * 0.8)], 0.6), T - 0.2, T + 0.62))
    for x, y, a in ((9.4, 8.6, 30), (20.6, 14.9, 27), (47.6, 18.6, -14), (60.0, 14.0, -22)):
        m.append(ext_z(rrect(-0.55, -2.1, 0.55, 2.1, 0.2).rotate(a).translate((x, y)), T - 0.2, T + 0.85))
    m += [ext_z(rrect(49.0, 12.6, 52.6, 15.4, 0.4), T - 0.1, T + 0.9), ext_z(rrect(49.5, 13.1, 52.1, 14.9, 0.2), T + 0.8, T + 1.2)]
    return union(m) - union(cut)


@solid
def excavator_stick():
    """The excavator's 12 ft stick on its side, with the bucket cylinder on its back and the bucket links folded against it."""
    T = ES_T
    m, cut = _beam(_STICK, T), []
    for x, y, r in ((0.0, 3.0, 1.3), (9.0, 0.4, 1.8), (44.0, -0.8, 1.4), (38.6, -0.6, 1.2)):
        p, c = _pin(x, y, r, T)
        m += p
        cut += c
    m += [ext_z(stamp([(6.0, 0.6, 2.4), (9.0, 0.4, 3.0), (14.0, 0.8, 2.0)]), T - 0.1, T + 0.35), ext_z(stamp([(6.6, 4.2, 1.4), (9.8, 6.9, 1.8), (13.4, 3.4, 1.4)]), 0, T * 0.8)]
    m.append(_ram((9.8, 6.9), (36.4, 5.0), 3.8, 2.05, 1.05))
    m += [ext_z(stamp([(36.4, 5.0, 1.5), (38.6, -0.6, 1.5)]), 0, T * 0.45), ext_z(stamp([(36.4, 5.0, 1.5), (43.4, 5.6, 1.3)]), 0, T * 0.62)]
    for k in (0.0, 1.0):
        m.append(ext_z(stroke([(13.0, 1.4 - k), (24.0, 0.8 - k), (34.0, 0.1 - k)], 0.55), T - 0.2, T + 0.6))
    m += [ext_z(rrect(-0.5, -1.5, 0.5, 1.5, 0.2).translate((x, 0.4)), T - 0.2, T + 0.8) for x in (17.0, 29.0)]
    return union(m) - union(cut)


@solid
def exc_dunnage():
    """The timbers under the boom and the stick, tied by boards."""
    m = [box([x - 1.6, -16.2, 0], [x + 1.6, 16.2, 2.4]) for x in (5.0, 24.0, 43.0, 62.0, 80.0)] + [box([x - 1.6, -0.6, 0], [x + 1.6, 16.2, 2.4]) for x in (97.0, 114.0, 133.0)]
    m += [box([3.4, y - 1.3, 0], [b, y + 1.3, 1.2]) for y, b in ((-9.0, 81.6), (9.0, 134.6))]
    return union(m)


@solid
def boom_rams():
    """The two boom cylinders on a narrow skid, rods in, banded down."""
    z = CY_Z
    m = [_plank_skid(43.0, 13.6, z, plank=2.87)]
    for y, d in ((-3.35, 1), (3.35, -1)):
        o, zc, xe = lying(-d * 17.0, y, z, [(1.0, 2.2), (25.0, 2.6), (1.4, 3.0), (3.0, 1.5)], d)
        m += o + [eye_y(-d * 18.6, y, zc, 2.1, z, 1.5), eye_y(xe + d * 1.2, y, zc, 1.9, z, 1.5)]
        m += [cyl_x(*sorted((-d * 14.0, d * 7.0)), y, zc + 2.75, 0.45, 12)] + [M.cylinder(1.2, 0.7, 0.7, 14).translate([-d * 14.0 + d * q, y, zc + 2.0]) for q in (0.0, 21.0)]
    for x in (-9.0, 9.0):
        m.append(M.hull_points([(x + dx, y, q) for dx in (-0.45, 0.45) for y, q in ((-6.7, z - 0.01), (-6.7, z + 0.2), (-3.35, z + 6.3), (3.35, z + 6.3), (6.7, z + 0.2), (6.7, z - 0.01))]))
    return union(m)


@solid
def counterweight():
    """The counterweight, 17 tons, 9 ft 5 in across: a casting with its round back and corners, lifting eyes, the tie bolts' pockets."""
    z = CW_Z
    m = [_plank_skid(15.0, 33.0, z, plank=3.0)]
    pl = (circle((-13.0, 0), 20.2, 120) ^ rrect(-6.0, -16.2, 9.0, 16.2, 2.2)) - rrect(-9.0, -7.0, -4.2, 7.0, 0.8)
    a = pl.offset(-0.9, JoinType.Round)
    m += [loft(pl.offset(-0.9, JoinType.Round), z - 0.01, pl, z + 0.9) - ext_z(rrect(-9.0, -7.0, -4.2, 7.0, 0.8), -1, 40), ext_z(pl, z + 0.89, z + 6.2), ext_z(pl.offset(-0.4, JoinType.Round), z + 6.1, z + 6.7), ext_z(pl, z + 6.65, z + 11.2), ext_z(pl.offset(-0.5, JoinType.Round), z + 11.1, z + 11.8), ext_z(a, z + 11.7, z + 12.3)]
    zt = z + 12.3
    for y in (-10.0, 10.0):
        m.append(along_x(CS.hull(cs_union([circle((y, zt + 1.0), 1.4, 22), CS.square((3.6, 0.3)).translate((y - 1.8, zt - 0.1))])) - circle((y, zt + 1.1), 0.6, 14), 0.4, 1.8))
    m += [ext_z(circle((-2.2, y), 1.4, 26) - circle((-2.2, y), 0.75, 18), zt - 0.1, zt + 0.5) for y in (-11.6, 11.6)] + [ext_z(rrect(-1.6, -5.0, 3.6, 5.0, 0.8), zt - 0.1, zt + 0.45), ext_z(rrect(-0.8, -4.2, 2.8, 4.2, 0.5) - cs_union([rrect(-1, y - 0.25, 3, y + 0.25, 0.1) for y in np.linspace(-3, 3, 6)]), zt + 0.4, zt + 0.8)]
    return union(m)


@solid
def rock_bucket():
    """The excavator's rock bucket on its back, mouth up: rolled shell with wear bars, side cutters, lip shrouds and five teeth, and the
    ears it hangs by."""
    z = EX_Z
    W = 8.6
    m = [_plank_skid(19.6, 19.4, z, plank=2.8)]
    out = [(-6.6, 14.0), (-8.2, 8.6), (-7.4, 4.0), (-4.6, 1.0), (-1.6, 0.0), (1.2, 0.0), (3.2, 1.2), (8.4, 6.4)]
    side = poly([(x, z + q) for x, q in out] + [(6.4, z + 8.6), (-3.4, z + 14.0)])
    inn = poly([(x, z + q) for x, q in [(-5.3, 15.0), (-6.9, 8.6), (-6.2, 4.6), (-4.0, 2.2), (-1.4, 1.2), (0.9, 1.2), (2.6, 2.4), (9.6, 9.4), (9.6, 15.0)]])
    m += [along_y(side, -W, W) - along_y(inn, -W + 0.95, W - 0.95)]
    foot = poly([(-4.6, z - 0.01), (3.0, z - 0.01), (3.0, z + 1.2), (1.2, z + 0.4), (-1.6, z + 0.4), (-4.6, z + 1.3)])
    m += [along_y(foot, y - 0.9, y + 0.9) for y in (-6.6, -2.2, 2.2, 6.6)]
    for s in (-1, 1):                                                     # side cutters and corner plates
        m.append(along_y(poly([(8.6, z + 6.6), (6.4, z + 9.0), (1.4, z + 11.6), (0.6, z + 10.2), (5.0, z + 5.6), (7.2, z + 5.2)]), *sorted((s * (W - 0.3), s * (W + 0.5)))))
        m += [along_y(CS.hull(cs_union([circle((x, z + q), 1.5, 24), CS.square((3.0, 1.0)).translate((-6.6, z + 12.4))])) - circle((x, z + q), 0.65, 16), s * 3.4 - 0.7, s * 3.4 + 0.7) for x, q in ((-6.2, 15.0), (-3.4, 16.4))]
    for y in np.linspace(-7.2, 7.2, 5):                                   # teeth, along the lip's 45 degrees
        m += [M.hull_points([(x, y + dy, z + q) for x, q, w in ((5.6, 3.7, 1.2), (4.8, 5.4, 1.2), (9.4, 6.9, 1.1), (7.8, 8.5, 1.1)) for dy in (-w, w)]), M.hull_points([(x, y + dy, z + q) for x, q, w in ((8.9, 6.6, 0.9), (7.6, 7.9, 0.9), (12.0, 10.0, 0.55), (11.6, 10.4, 0.55)) for dy in (-w, w)])]
    return union(m)


@solid
def exb_chain_a():
    """The chain over the boom's foot."""
    return tie_chain(-11.4, -1.6, 13.5)


@solid
def exb_chain_b():
    """The chain over the boom's tip and the stick cylinder."""
    return tie_chain(-7.4, 2.8, 13.5)


@solid
def exb_chain_c():
    """The chain over the stick and the boom cylinders."""
    return tie_chain(-14.4, 14.6, 12.2)


def scene_exboom():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x0 = 3.6
    F._put(s, "Cocoa Brown", exc_dunnage().translate([x0, 0, zd]))
    zb = zd + 2.4
    F._put(s, "Pumpkin Orange", excavator_boom().translate([x0 + 4.0, -12.6, zb]))
    F._put(s, "Pumpkin Orange", excavator_stick().translate([x0 + 93.0, 5.2, zb]))
    _place(s, boom_rams(), "Cocoa Brown", (CY_Z, "Silver"), x0 + 91.6 + 22.0, zd, y=-7.8)
    _place(s, counterweight(), "Cocoa Brown", (CW_Z, "Titan Gray"), x0 + 140.0 + 7.8, zd)
    _place(s, rock_bucket(), "Cocoa Brown", (EX_Z, "Pumpkin Orange"), x0 + 140.0 + 15.6 + 1.6 + 10.8, zd)
    for x, c in ((15.0, exb_chain_a), (71.0, exb_chain_b), (123.0, exb_chain_c)):
        F._put(s, "Black", c().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x0 + x - 0.55, 0, zd]))
    return s


SCENES = {"dipper": scene_dipper, "dragline": scene_dragline, "exboom": scene_exboom}
