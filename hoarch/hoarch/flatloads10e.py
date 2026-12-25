"""Flatcar loads: heavy equipment and construction (LOADS_HEAVY.md): a tower crane taken down, with its mast, slewing unit, cab,
ballast and hoist; fabricated building steel, columns and beams with a stair; precast tunnel lining segments. Made for the
0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic equipment: no maker's name, model number or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, gear_cs, loft, polar
from .flatloads8 import stroke
from .flatloads10 import over_chain, tie_chain
from .flatloads10b import blade_chain
from .flatloads10c import _chords, _lacing, _plan_bar, _wall_bar
from .flatloads10d import eye_y
from .locoengine import bolt_z, cyl_x, ext_z, rrect

# ================================================================== 1. the tower crane
MS_L = 69.0                  # two 3 m sections bolted end to end
MS_W = 15.2                  # 4 ft 4 in square, so two ride side by side
MS_C = 1.8                   # corner angles
MS_LID = 0.9


def _ms_path():
    h = MS_W / 2 - MS_C / 2
    return [(MS_L * k / 8, h) for k in range(9)]


def _joint(x, h, z0, z1):
    """The fish plates of a mast joint on one corner, with their bolts."""
    return [box([x - 2.4, h - 1.25, z0], [x + 2.4, h + 1.25, z1])] + [cyl_y(h - 1.55, h + 1.55, x + d, (z0 + z1) / 2, 0.42, 6) for d in (-1.5, 1.5)]


@solid
def mast_section():
    """Two 3 m mast sections of a tower crane bolted together, lying down: corner angles, laced on three sides here, the joint's fish
    plates, and the climbing ladder up the inside."""
    P, H, c = _ms_path(), MS_W, MS_C
    h = P[0][1]
    zt = H - MS_LID
    m = [ext_z(_chords(P, c), 0, c), ext_z(_lacing(P, 1.0), 0, 0.95), ext_z(_chords(P, c), zt - 0.95, zt)]
    m += [ext_z(_plan_bar((x, -h), (x, h), 1.0), 0, 0.95) for x in (P[4][0], P[2][0], P[6][0])]
    for s in (-1, 1):
        for k in range(8):
            a, b = P[k], P[k + 1]
            za, zb = (0.9, zt - 0.66) if k % 2 == 0 else (zt - 0.66, 0.9)
            m.append(_wall_bar((a[0], s * h, za), (b[0], s * h, zb), 0.6, 1.1))
        for k in (1, 3, 5, 7):
            x, zg = P[k][0], zt - 0.9
            m += [along_y(poly([(x, zg + 0.1), (x + e * 3.4, zg + 0.1), (x + e * 1.3, zg - 2.0), (x, zg - 0.4)]), s * h - 0.5, s * h + 0.5) for e in (-1, 1)]
        for k in (2, 4, 6):
            x = P[k][0]
            m += [along_y(poly([(x, c - 0.2), (x, c + 0.6), (x + e * 1.4, c + 2.0), (x + e * 3.2, c - 0.2)]), s * h - 0.5, s * h + 0.5) for e in (-1, 1)]
        for x in (0.0, MS_L):                                             # end posts and their eyes
            m.append(box([x - c / 2, s * h - c / 2, 0], [x + c / 2, s * h + c / 2, H]))
            d = 1 if x else -1
            for z in (1.3, H - 1.5):
                q = along_y(CS.hull(cs_union([circle((x + d * 1.9, z), 1.0, 20), CS.square((0.6, 2.6)).translate((x + d * 0.7 - 0.3, z - 1.3)), CS.square((0.8, 0.4)).translate((x + d * 1.0 - 0.4, max(0.0, z - 1.3) if z < 5 else z - 1.9))])) - circle((x + d * 1.9, z), 0.42, 14), s * h - 0.6, s * h + 0.6)
                m.append(q)
        xm = MS_L / 2                                                     # the joint between the two
        m.append(box([xm - c / 2, s * h - c / 2, 0], [xm + c / 2, s * h + c / 2, zt]))
        m += [box([xm - 2.6, *sorted((s * (h - 1.0), s * (h + 1.0)))[:1], 0], [xm + 2.6, max(s * (h - 1.0), s * (h + 1.0)), 2.4])]
        m += [cyl_y(*sorted((s * (h + 0.8), s * (h + 1.25))), xm + d, 1.3, 0.45, 6) for d in (-1.6, 1.6)]
    m += [box([0.0, y - 0.35, 0], [MS_L, y + 0.35, 1.2]) for y in (-1.9, 1.9)] + [box([x - 0.3, -1.9, 0], [x + 0.3, 1.9, 0.9]) for x in np.arange(1.7, MS_L - 1, 2.35)]
    return union(m)


@solid
def mast_lid():
    """The mast's fourth side, printed flat: the upper half of the corner angles, the lacing and the joint plates' top. It drops
    between the end posts onto the side lacing."""
    P, c, t = _ms_path(), MS_C, MS_LID
    x0, x1 = c / 2 + 0.12, MS_L - c / 2 - 0.12
    keep = CS.square((x1 - x0, 60)).translate((x0, -30))
    cs = cs_union([_chords(P, c), _lacing(P, 1.0)] + [_plan_bar((P[k][0], -P[k][1]), (P[k][0], P[k][1]), 1.0) for k in (2, 4, 6)])
    m = [ext_z(cs ^ keep, 0, t)]
    m += [box([x, -P[0][1], 0], [x + 1.0, P[0][1], t]) for x in (x0, x1 - 1.0)]
    for s in (-1, 1):
        xm, h = MS_L / 2, P[0][1]
        m.append(ext_z(rrect(xm - 2.6, s * h - 1.0, xm + 2.6, s * h + 1.0, 0.3), 0, t + 0.35))
        m += [bolt_z(xm + d, s * h, t + 0.35, 0.4, 0.35) for d in (-1.6, 1.6)]
        m += [ext_z(rrect(P[k][0] - 2.0, s * h - s * 1.6 - 0.8, P[k][0] + 2.0, s * h - s * 1.6 + 0.8, 0.3), 0, t - 0.25) for k in (1, 3, 5, 7)]
    return union(m)


SL_Z = 2.2


@solid
def slewing_unit():
    """The slewing unit on its skid: the square frame that pins to the mast, the ring support, the toothed slewing ring, and the
    turntable with two slewing motors, the A-frame's lugs and the cable collector."""
    z = SL_Z
    zb = z - 0.01
    m = [_plank_skid(31.0, 33.0, z, plank=2.82)]
    sq = rrect(-9.4, -9.4, 9.4, 9.4, 1.0)
    m += [ext_z(sq - rrect(-7.4, -7.4, 7.4, 7.4, 0.6), zb, z + 3.6), ext_z(rrect(-10.4, -10.4, 10.4, 10.4, 1.0) - rrect(-7.4, -7.4, 7.4, 7.4, 0.6), zb, z + 0.8)]
    m += [ext_z(circle((sx * 8.4, sy * 8.4), 2.1, 28), zb, z + 3.6) for sx in (-1, 1) for sy in (-1, 1)]
    m += [box([-7.6, y - 0.5, zb], [7.6, y + 0.5, z + 3.2]) for y in (-3.4, 3.4)] + [box([x - 0.5, -7.6, zb], [x + 0.5, 7.6, z + 3.2]) for x in (-3.4, 3.4)]
    m += [ext_z(rrect(-9.4, -9.4, 9.4, 9.4, 1.0), z + 3.5, z + 4.2), loft(rrect(-9.4, -9.4, 9.4, 9.4, 1.5), z + 4.1, circle((0, 0), 11.6, 96), z + 6.4)]
    m += [ext_z(circle((0, 0), 11.6, 96), z + 6.3, z + 7.0), ext_z(gear_cs(12.3, 60, 0.6), z + 6.9, z + 8.9), ext_z(circle((0, 0), 11.0, 90), z + 8.8, z + 9.2), ext_z(circle((0, 0), 11.7, 90), z + 9.1, z + 10.4)]
    m += [bolt_z(polar(11.1, a)[0], polar(11.1, a)[1], z + 10.4, 0.3, 0.3) for a in np.arange(0, 360, 15)]
    zt = z + 10.4
    for s in (-1, 1):
        x, y = s * 9.0, -s * 11.6                                         # slewing motors, down beside the ring with their pinions
        m += [ext_z(rrect(x - 2.6, y - 2.6, x + 2.6, y + 2.6, 0.6), zb, z + 1.0), M.cylinder(5.8, 1.5, 1.5, 26).translate([x, y, zb]), M.cylinder(2.8, 2.0, 2.0, 16).translate([x, y, z + 6.3]) + M.cylinder(0.52, 1.5, 2.0, 16).translate([x, y, z + 5.79]),
              M.cylinder(2.8, 2.3, 2.3, 30).translate([x, y, z + 9.0]), M.cylinder(4.0, 1.75, 1.75, 28).translate([x, y, z + 11.7]), M.cylinder(0.6, 1.2, 1.2, 24).translate([x, y, z + 15.6])]
        m += [box([x - 0.25, y - 1.95, z + 11.7], [x + 0.25, y + 1.95, z + 15.0]), box([x - 1.95, y - 0.25, z + 11.7], [x + 1.95, y + 0.25, z + 15.0])]
    for y in (-5.0, 5.0):                                                 # platform beams with the lugs for the jibs and the A frame
        m += [box([-9.4, y - 1.0, zt - 0.05], [9.4, y + 1.0, zt + 1.9]), box([-9.4, y - 1.35, zt + 1.85], [9.4, y + 1.35, zt + 2.4]), M.hull_points([(x, y + dy, q) for x in (-9.4, 9.4) for dy, q in ((-1.0, zt + 1.5), (1.0, zt + 1.5), (-1.35, zt + 1.86), (1.35, zt + 1.86))])]
        for x in (-7.4, 7.4):
            for d in (-0.85, 0.85):
                m.append(along_y(CS.hull(cs_union([circle((x, zt + 4.4), 1.3, 22), CS.square((4.0, 0.4)).translate((x - 2.0, zt + 2.3))])) - circle((x, zt + 4.4), 0.55, 14), y + d - 0.42, y + d + 0.42))
    m += [box([x - 0.7, -5.0, zt - 0.05], [x + 0.7, 5.0, zt + 1.7]) for x in (-5.6, 5.6)]
    m += [M.cylinder(2.0, 3.0, 3.0, 40).translate([0, 0, zt - 0.05]), M.cylinder(3.4, 2.1, 2.1, 36).translate([0, 0, zt]), M.cylinder(4.2, 1.1, 1.1, 24).translate([0, 0, zt]), M.cylinder(0.6, 1.6, 1.6, 28).translate([0, 0, zt + 4.1]) + M.cylinder(0.52, 1.1, 1.6, 28).translate([0, 0, zt + 3.6])]
    return union(m)


CB_L, CB_WD, CB_H = 20.0, 18.0, 22.6      # the operator's cab, printed roof down


def _cab_cs(z, g=0.0):
    """The cab's plan at a height below the roof: the front (+x) slopes in toward the floor."""
    f = CB_L / 2 - max(0.0, z - 11.0) * 0.42
    return rrect(-CB_L / 2 - g, -CB_WD / 2 - g, f + g, CB_WD / 2 + g, 1.6 + g)


def _cab_solid(g, za, zb):
    return union([loft(_cab_cs(0, g), za, _cab_cs(11.0, g), 11.0), loft(_cab_cs(11.0, g), 10.99, _cab_cs(zb, g), zb)])


@solid
def cab_shell():
    """The operator's cab, printed on its roof: the window posts and rails, door and handrail, drip rail and the air conditioner on
    the back. The black glass block drops in from below."""
    H = CB_H
    m = [_cab_solid(0.0, 0.0, H), ext_z(_cab_cs(0, 0.55), 0, 1.0), loft(_cab_cs(0, 0.55), 0.99, _cab_cs(0, 0.0), 1.55), ext_z(_cab_cs(H - 1.2, 0.4), H - 1.3, H), loft(_cab_cs(H - 1.7, 0.0), H - 1.71, _cab_cs(H - 1.3, 0.4), H - 1.3)]
    m += [box([-CB_L / 2 - 3.4, -5.4, 0], [-CB_L / 2 + 0.5, 5.4, 6.4]) - union([box([-CB_L / 2 - 4, y - 0.3, 1.2], [-CB_L / 2 - 3.0, y + 0.3, 5.4]) for y in np.linspace(-4.2, 4.2, 8)])]     # air conditioner
    shell = union(m) - _cab_solid(-1.0, 2.0, H + 0.2)
    w = []
    for y0, y1 in ((-7.4, -0.5), (0.5, 7.4)):                             # front, in two heights
        w += [box([0.0, y0, 2.6], [30, y1, 10.4]), box([0.0, y0, 11.6], [30, y1, 19.4])]
    for s in (-1, 1):
        a, b = sorted((s * 5.0, s * 30.0))
        w += [box([1.6, a, 2.6], [8.0, b, 10.4]), box([-0.6 - 6.6, a, 2.6], [-0.6, b, 12.4])]
        w += [M.hull_points([(x, y, z) for y in (a, b) for x, z in ((1.6, 11.6), (8.0, 11.6), (5.4, 18.2), (1.6, 18.2))])]
    w += [box([-30, -4.0 + d, 8.0], [-5, 4.0 + d, 13.0]) for d in (0,)]
    out = [shell - union(w)]
    for s in (-1, 1):                                                     # door edge, handle
        out += [box([-8.0, *sorted((s * 8.6, s * 9.25))[:1], 14.0], [-7.4, max(s * 8.6, s * 9.25), H - 1.5])]
        out += [box([-1.6, *sorted((s * 8.9, s * 9.5))[:1], 14.6], [-0.4, max(s * 8.9, s * 9.5), 16.2])]
    return union(out)


@solid
def cab_glass():
    """The dark glass block that fills the cab, printed on its floor end's opposite: roof end down."""
    return _cab_solid(-1.18, 2.15, CB_H - 0.05).translate([0, 0, -2.15])


@solid
def cab_pallet():
    """The timbers the cab stands on."""
    m = [box([-11.6, y - 1.5, 0], [11.6, y + 1.5, 2.4]) for y in (-7.6, 0.0, 7.6)] + [box([x - 1.4, -13.0, 0], [x + 1.4, 13.0, 1.4]) for x in (-8.6, 8.0)]
    return union(m)


BL_ZZ = 2.2


@solid
def crane_ballast():
    """Six concrete ballast blocks for the counter jib, in two stacks on a skid: chamfered slabs with hanging lugs and lifting loops."""
    z = BL_ZZ
    m = [_plank_skid(20.0, 33.0, z, plank=2.86)]
    for y in (-8.2, 8.2):
        for k in range(3):
            z0 = z + 4.1 * k
            o = rrect(-8.8, y - 7.6, 8.8, y + 7.6, 0.8)
            m += [loft(o.offset(-0.5, JoinType.Round), z0 - 0.01, o, z0 + 0.5), ext_z(o, z0 + 0.49, z0 + 3.55), loft(o, z0 + 3.54, o.offset(-0.5, JoinType.Round), z0 + 4.05), ext_z(o.offset(-0.55, JoinType.Round), z0, z0 + 4.12)]
            m += [box([x - 1.3, y - 7.6 - 0.35, z0 + 1.0], [x + 1.3, y + 7.6 + 0.35, z0 + 2.9]) for x in (-5.0, 5.0)]
        zt = z + 12.3
        m += [along_y(CS.hull(cs_union([circle((x, zt + 1.0), 1.2, 22), CS.square((2.4, 0.2)).translate((x - 1.2, zt - 0.1))])) - CS.hull(cs_union([circle((x, zt + 0.95), 0.62, 16), circle((x, zt + 0.5), 0.62, 16)])), y - 0.4, y + 0.4) for x in (-4.6, 4.6)]
    return union(m)


HW_Z = 2.2


@solid
def crane_winch():
    """The hoist winch and the jib trolley on one skid: the grooved drum with its rope, gearbox, motor and brake, and the trolley with
    its wheels and sheaves over the hook."""
    z = HW_Z
    zb = z - 0.01
    m = [_plank_skid(28.0, 33.0, z, plank=2.8)]
    xc, zc, R = -6.4, z + 5.6, 3.9                                        # drum, its axis across the car
    m += [cyl_y(-9.0, 5.0, xc, zc, R - 0.35, 56)] + [M.revolve(poly([(0, 0), (R - 0.3, 0), (R + 0.12, 0.42), (R - 0.3, 0.84), (0, 0.84)]), 56).rotate([-90, 0, 0]).translate([xc, -8.9 + 0.84 * k, zc]) for k in range(16)]
    q = R * 0.7072
    m.append(M.hull_points([(xc + dx, y, h) for y in (-9.0, 5.0) for dx, h in ((-q, zc - q), (q, zc - q), (-q + (zc - q - z), zb), (q - (zc - q - z), zb))]) if zc - q - z < q else box([xc - q, -9.0, zb], [xc + q, 5.0, zc - q]))
    for y in (-9.8, 4.8):
        m += [cyl_y(y, y + 0.9, xc, zc, R + 1.25, 60) ^ box([-60, -60, zb], [60, 60, 60]), box([xc - 3.6, y, zb], [xc + 3.6, y + 0.9, zc])]
    m += [box([xc - 4.4, 6.2, zb], [xc + 4.4, 10.4, z + 8.6]), M.hull_points([(xc + dx, y, h) for y in (6.6, 10.0) for dx, h in ((-4.4, z + 8.5), (4.4, z + 8.5), (-2.4, z + 10.2), (2.4, z + 10.2))]), box([xc - 5.0, 5.8, zb], [xc + 5.0, 10.8, z + 0.9]), box([xc - 4.9, 8.0, zb], [xc + 4.9, 8.6, z + 8.9])]
    m += [cyl_y(-15.4, -10.9, xc + 0.6, zc - 1.2, 2.6, 40), box([xc - 1.3, -15.2, zb], [xc + 2.5, -10.9, zc - 1.2]), cyl_y(-16.2, -15.3, xc + 0.6, zc - 1.2, 2.1, 36), box([xc - 0.9, -16.0, zb], [xc + 2.1, -15.2, zc - 1.2]), cyl_y(-11.2, -9.6, xc + 0.6, zc - 1.2, 1.2, 24) + box([xc - 0.2, -11.2, zb], [xc + 1.4, -9.6, zc - 1.2])]
    m += [box([xc - 1.9, 11.0, zb], [xc + 1.9, 15.6, z + 5.0]), box([xc - 1.4, 11.4, z + 4.9], [xc + 1.4, 15.2, z + 5.5]), box([xc - 0.8, 10.3, zb], [xc + 0.8, 11.1, z + 3.0])]
    m += [box([xc - 5.6, -16.3, zb], [xc - 4.6, 15.9, z + 1.1]), box([xc + 4.6, -16.3, zb], [xc + 5.6, 15.9, z + 1.1])]
    for y in (-5.4, 5.4):                                                 # the trolley: side plates, wheels, sheaves
        m += [box([2.2, y - 0.6, zb], [13.2, y + 0.6, z + 4.2])]
        s = 1 if y > 0 else -1
        for x in (4.0, 11.4):
            m += [cyl_y(*sorted((y, y + s * 1.7)), x, z + 1.9, 1.9, 32), box([x - 1.35, min(y, y + s * 1.7), zb], [x + 1.35, max(y, y + s * 1.7), z + 1.9]), cyl_y(*sorted((y, y + s * 2.1)), x, z + 1.9, 0.8, 18) + box([x - 0.57, min(y, y + s * 2.1), zb], [x + 0.57, max(y, y + s * 2.1), z + 1.9])]
    for y in (-2.6, 0.0, 2.6):
        r = 2.9
        m += [cyl_y(y - 0.65, y + 0.65, 7.7, z + 3.0, r, 44) ^ box([-60, -60, zb], [60, 60, 60]), box([7.7 - 2.0, y - 0.65, zb], [7.7 + 2.0, y + 0.65, z + 3.0])]
    m += [box([6.9, -5.4, zb], [8.5, 5.4, z + 3.6]), box([2.2, -5.4, zb], [3.4, 5.4, z + 2.0]), box([12.0, -5.4, zb], [13.2, 5.4, z + 2.0])]
    hk = cs_union([stroke([(4.6, -13.2), (7.0, -13.2), (9.0, -14.6), (11.4, -13.6), (12.0, -11.6), (10.6, -9.8), (8.8, -10.0)], 1.8, 1.3)])
    m += [ext_z(hk, zb, z + 2.0), ext_z(rrect(1.4, -14.8, 5.2, -9.4, 0.8), zb, z + 2.8), ext_z(circle((3.3, -12.1), 1.4, 26), zb, z + 3.4)]
    co = [M.revolve(poly([(4.0 - 0.95 * i + 0.52 * math.cos(q), z + 0.42 + 0.85 * j + 0.52 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 12, endpoint=False)]), 60) for i in range(3) for j in range(2)]
    m += [c.translate([7.7, 12.3 - 0.3, 0]) for c in co] + [ext_z(circle((7.7, 12.0), 4.1, 48) - circle((7.7, 12.0), 1.9, 36), zb, z + 1.0)]
    return union(m)


@solid
def mast_dunnage():
    """The timbers under the mast sections, tied by two boards."""
    m = [box([x - 1.6, -16.6, 0], [x + 1.6, 16.6, 2.4]) for x in (4.0, 22.0, 34.5, 47.0, 65.0)]
    return union(m + [box([2.4, y - 1.3, 0], [66.6, y + 1.3, 1.2]) for y in (-8.2, 8.2)])


@solid
def mast_chain():
    """A chain over the two mast sections side by side."""
    return over_chain(32.4, 2.4 + MS_W + 1.2, 32.6)


def scene_towercrane():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x0 = 3.8
    F._put(s, "Cocoa Brown", mast_dunnage().translate([x0, 0, zd]))
    for y in (-8.0, 8.0):
        F._put(s, "Sunflower Yellow", mast_section().translate([x0, y, zd + 2.4]))
        F._put(s, "Sunflower Yellow", mast_lid().translate([x0, y, zd + 2.4 + MS_W - MS_LID]))
    for x in (13.0, 56.0):
        F._put(s, "Black", mast_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x0 + x - 0.55, 0, zd]))
    x = x0 + MS_L + 4.2
    _place(s, slewing_unit(), "Cocoa Brown", (SL_Z, "Sunflower Yellow"), x + 15.5, zd)
    x += 31.0 + 1.6
    F._put(s, "Cocoa Brown", cab_pallet().translate([x + 13.6, 0, zd]))
    F._put(s, "Ivory White", cab_shell().rotate([180, 0, 0]).rotate([0, 0, 180]).translate([x + 13.6, 0, zd + 2.4 + CB_H]))
    F._put(s, "Black", cab_glass().rotate([180, 0, 0]).rotate([0, 0, 180]).translate([x + 13.6, 0, zd + 2.4 + CB_H - 2.15]))
    x += 28.4
    _place(s, crane_ballast(), "Cocoa Brown", (BL_ZZ, "Light Gray"), x + 10.0, zd)
    x += 21.2
    _place(s, crane_winch(), "Cocoa Brown", (HW_Z, "Sunflower Yellow"), x + 14.0, zd)
    return s


# ================================================================== 2. fabricated building steel
FS_L = 139.0                 # 40 ft members
FS_TX = [6.0, 31.4, 56.8, 82.2, 107.6, 133.0]
FS_D = 2.4
SC_Z = 2.2
BT_Z = 2.0


def _ties(y0, y1):
    """Thin bars under a tier where the timbers cross it: they hold the members together and hide between the timbers."""
    return [box([x - 1.2, y0, 0], [x + 1.2, y1, 0.6]) for x in FS_TX]


@solid
def column_tier():
    """Five 14 in columns lying side by side, tied at the timbers: heavy flanges, base plates with anchor holes at alternate ends,
    stiffeners at the beam seats, and bolt holes for the splices."""
    m, cut = [], []
    bf, d, tf, tw, L = 4.7, 4.9, 0.62, 0.55, FS_L
    for i in range(5):
        y = (i - 2) * 6.35
        e = 1 if i % 2 else -1
        xs = lambda q: (L - q) if e > 0 else q                           # distance from the base end
        x0, x1 = 0.9 + 0.7 * ((i * 7) % 3), L - 0.9 - 0.8 * ((i * 5) % 3)
        m += [box([x0, y + s * d / 2 - (tf if s > 0 else 0), 0], [x1, y + s * d / 2 + (0 if s > 0 else tf), bf]) for s in (-1, 1)]
        m.append(box([x0, y - d / 2, bf / 2 - tw / 2], [x1, y + d / 2, bf / 2 + tw / 2]))
        xb = x1 if e > 0 else x0
        m.append(box([min(xb, xb + e * 1.0), y - 3.55, 0], [max(xb, xb + e * 1.0), y + 3.55, 6.0]))
        m += [cyl_x(*sorted((xb + e * 0.9, xb + e * 1.35)), y + dy, z, 0.5, 6) for dy in (-2.6, 2.6) for z in (1.0, 5.0)]
        xb = L - xb
        for q in (38.0, 41.6, 84.0, 87.6):                                # stiffeners in pairs at the floors
            m.append(box([xs(q) - 0.28, y - d / 2, 0], [xs(q) + 0.28, y + d / 2, bf - 0.35]))
        for q in (39.8, 85.8):
            cut += [M.cylinder(9, 0.36, 0.36, 12).translate([xs(q) + dx, y + dy, -1]) for dx in (-0.75, 0.75) for dy in (-1.0, 0.0, 1.0)]
        cut += [M.cylinder(9, 0.36, 0.36, 12).translate([xs(L - 5.0) + dx, y + dy, -1]) for dx in (-1.6, 0.0, 1.6) for dy in (-1.1, 1.1)]
    m += _ties(-14.6, 14.6)
    return union(m) - union(cut)


@solid
def beam_tier():
    """Four 24 in floor beams lying on their sides, tied at the timbers: coped ends with bolted clip angles, web stiffeners, holes for
    the filler beams, and shear studs along one flange."""
    m, cut = [], []
    bf, d, tf, tw, L = 2.8, 7.0, 0.6, 0.55, 128.0
    for i in range(4):
        y = (i - 1.5) * 8.1
        x0, x1 = 4.7 + 0.9 * ((i * 5) % 3), 5.5 + L - 0.7 * ((i * 3) % 4)
        for s in (-1, 1):
            cop = 3.4 if s > 0 else 0.0
            m.append(box([x0 + cop, y + s * d / 2 - (tf if s > 0 else 0), 0], [x1 - cop, y + s * d / 2 + (0 if s > 0 else tf), bf]))
        m.append(box([x0, y - d / 2, bf / 2 - tw / 2], [x1, y + d / 2 - 1.0, bf / 2 + tw / 2]) + box([x0 + 3.4, y - d / 2, bf / 2 - tw / 2], [x1 - 3.4, y + d / 2, bf / 2 + tw / 2]))
        for x, e in ((x0, 1), (x1, -1)):                                  # clip angles
            a, b = sorted((x, x + e * 0.6))
            m += [box([a, y - 2.4, 0], [b, y + 1.9, bf]), box([min(x, x + e * 2.6), y - 2.4, 0], [max(x, x + e * 2.6), y + 1.9, bf / 2 + tw / 2 + 0.35])]
            m += [bolt_z(x + e * 1.7, y + dy, bf / 2 + tw / 2 + 0.35, 0.42, 0.35) for dy in (-1.7, -0.25, 1.2)]
        for q in np.linspace(24.0, L - 24.0, 4):
            m.append(box([x0 + q - 0.28, y - d / 2, 0], [x0 + q + 0.28, y + d / 2, bf - 0.3]))
            cut += [M.cylinder(9, 0.36, 0.36, 12).translate([x0 + q + 1.5, y + dy, -1]) for dy in (-1.6, 0.0, 1.6)]
    m += _ties(-14.8, 14.8)
    return union(m) - union(cut)


@solid
def steel_dunnage():
    """Timbers across the deck under a tier of steel, tied by two boards."""
    m = [box([x - 1.6, -16.4, 0], [x + 1.6, 16.4, FS_D]) for x in FS_TX]
    return union(m + [box([4.4, y - 1.2, 0], [134.6, y + 1.2, 1.2]) for y in (-9.0, 9.0)])


@solid
def stair_flights():
    """Two flights of steel stair on a skid, lying side by side: channel stringers, pan treads and the landing clips."""
    z = SC_Z
    zb = z - 0.01
    L, n = 42.0, 13
    m = [_plank_skid(L, 33.0, z, plank=2.8)]
    p = (L - 3.0) / n
    for y0, d in ((-8.2, 1), (8.2, -1)):
        prof = [(-L / 2 + 1.5, zb)]
        for k in range(n):                                                # treads and risers as the flight lies on its stringers
            x = -L / 2 + 1.5 + p * k
            prof += [(x, z + 1.0), (x + 0.5, z + 3.3), (x + 1.0, z + 3.3), (x + p, z + 1.2)]
        prof += [(L / 2 - 1.5, zb)]
        q = [along_y(poly(prof), -6.2, 6.2)]
        for s in (-1, 1):
            q += [box([-L / 2 + 0.6, s * 6.6 - 0.4, zb], [L / 2 - 0.6, s * 6.6 + 0.4, z + 4.4]), box([-L / 2 + 0.6, min(s * 6.2, s * 7.4), z + 3.9], [L / 2 - 0.6, max(s * 6.2, s * 7.4), z + 4.4]),
                  M.hull_points([(x, s * y, h) for x in (-L / 2 + 0.6, L / 2 - 0.6) for y, h in ((6.9, z + 3.4), (6.2, z + 3.4), (6.2, z + 3.91), (7.4, z + 3.91))]), box([-L / 2 + 0.6, min(s * 6.6, s * 7.4), zb], [L / 2 - 0.6, max(s * 6.6, s * 7.4), z + 0.5])]
            q += [box([x, min(s * 6.6, s * 7.5), zb], [x + 0.6, max(s * 6.6, s * 7.5), z + 4.4]) for x in (-L / 2 + 0.6, L / 2 - 1.2)]
        u = union(q)
        m.append((u if d > 0 else u.rotate([0, 0, 180])).translate([0, y0, 0]))
    return union(m)


@solid
def bolt_pallet():
    """A pallet of connection material: kegs of high strength bolts, and stacks of gusset plates with their holes."""
    z = BT_Z
    zb = z - 0.01
    m = [_plank_skid(19.6, 33.0, z, plank=2.8)]
    for i, (x, y) in enumerate([(-6.6, -12.6), (-6.6, -7.4), (-1.4, -12.6), (-1.4, -7.4), (3.8, -12.6), (3.8, -7.4)]):
        r = 2.25
        m += [rev_z([(0, zb), (r - 0.25, zb), (r, z + 0.4), (r, z + 1.7), (r + 0.22, z + 1.95), (r, z + 2.2), (r, z + 3.5), (r + 0.22, z + 3.75), (r, z + 4.0), (r, z + 5.2), (r + 0.15, z + 5.35), (r + 0.15, z + 5.7), (r - 0.4, z + 5.7), (r - 0.4, z + 5.4), (0, z + 5.4)], 40).translate([x, y, 0])]
        m += [ext_z(circle((x + 0.9, y), 0.5, 14), z + 5.3, z + 5.75)]
    for x, y, a, n in ((-4.6, 1.4, 0, 6), (4.4, 1.2, 90, 4), (-4.6, 10.6, 90, 5), (4.6, 10.4, 0, 7)):
        g = poly([(-4.0, -4.0), (4.0, -4.0), (4.0, 0.4), (0.6, 4.0), (-4.0, 4.0)]).rotate(a)
        h = cs_union([circle((u, v), 0.36, 10) for u, v in ((-3.0, -3.0), (-1.2, -3.0), (0.6, -3.0), (2.4, -3.0), (-3.0, -1.0), (-3.0, 1.0), (-3.0, 2.8), (1.6, 0.6), (0.4, 1.8))]).rotate(a)
        o = (g - h).translate((x, y))
        m += [ext_z(o, z - 0.01 if k == 0 else z + 0.5 * k - 0.02, z + 0.5 * k + 0.36) for k in range(n)] + [ext_z(o.offset(-0.16, JoinType.Miter), z, z + 0.5 * n - 0.14)]
    return union(m)


@solid
def steel_chain():
    """A chain over the two tiers of steel."""
    return tie_chain(-16.5, 16.5, 2 * FS_D + 4.7 + 2.8 + 0.8)


def scene_fabsteel():
    L = ft(60.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    x0 = 3.0
    F._put(s, "Cocoa Brown", steel_dunnage().translate([x0, 0, zd]))
    F._put(s, "Brown", column_tier().translate([x0, 0, zd + FS_D]))
    F._put(s, "Cocoa Brown", steel_dunnage().translate([x0, 0, zd + FS_D + 4.7]))
    F._put(s, "Brown", beam_tier().translate([x0, 0, zd + 2 * FS_D + 4.7]))
    for x in (18.7, 69.5, 120.3):
        F._put(s, "Black", steel_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x0 + x - 0.55, 0, zd]))
    x = x0 + FS_L + 3.0
    _place(s, stair_flights(), "Cocoa Brown", (SC_Z, "Brown"), x + 21.0, zd)
    x += 42.0 + 1.6
    _place(s, bolt_pallet(), "Cocoa Brown", (BT_Z, "Titan Gray"), x + 9.8, zd)
    return s


# ================================================================== 3. tunnel lining segments
SG_R, SG_T, SG_W = 38.5, 3.4, 15.2         # 11 ft radius outside, 11 3/4 in thick, 4 ft 4 in wide
SG_A = 31.0                                 # half the segment's angle
SG_P = 5.5                                  # one segment above the next
SG_S = (10.9, 13.3)                         # where the spacers sit


def _arc(r0, r1, a, n=48):
    """A ring sector, its lowest point at (0, 0), the centre above."""
    t = np.linspace(-a, a, n)
    pt = lambda r, q: (r * math.sin(math.radians(q)), SG_R - r * math.cos(math.radians(q)))
    return poly([pt(r1, q) for q in t] + [pt(r0, q) for q in t[::-1]])


@solid
def segment_stack():
    """Three tunnel lining segments nested as they ship, hollow side up, printed on edge: bolt pockets along every side, the
    gasket groove round the joints, the grout and lifting sockets. Hidden blocks between them leave slots for the spacers."""
    m, cut = [], []
    a0 = _arc(SG_R - SG_T, SG_R, SG_A)
    for k in range(3):
        m.append(ext_z(a0.translate((0, SG_P * k)), 0, SG_W))
        c = np.array([0.0, SG_R + SG_P * k])
        for a in (-20.5, 0.0, 20.5):                                      # pockets along the two circle joints
            d = np.array([math.sin(math.radians(a)), -math.cos(math.radians(a))])
            p = CS.square((3.0, 1.5)).translate((-1.5, -SG_R + SG_T - 0.3)).rotate(a).translate(tuple(c))
            cut += [ext_z(p, 1.4, 3.6), ext_z(p, SG_W - 3.6, SG_W - 1.4)]
        for s in (-1, 1):                                                 # and the radial ones
            p = CS.square((2.0, 1.5)).translate((-1.0, -SG_R + SG_T - 0.3)).rotate(s * (SG_A - 3.4)).translate(tuple(c))
            cut += [ext_z(p, z - 1.2, z + 1.2) for z in (4.6, SG_W - 4.6)]
            g = CS.square((0.7, 0.55)).translate((-0.35, -SG_R + 0.9)).rotate(s * SG_A).translate(tuple(c))
            cut.append(ext_z(g, -1, SG_W + 1))
        r = _arc(SG_R - 1.45, SG_R - 0.9, SG_A + 1).translate((0, SG_P * k))
        cut += [ext_z(r, SG_W - 0.3, SG_W + 1), ext_z(r, -1, 0.3)]
        for a in (-10.0, 10.0):
            q = M.cylinder(1.2, 0.6, 0.6, 16).rotate([90, 0, 0]).translate([0, -SG_R + SG_T + 0.3, SG_W / 2])
            cut.append(q.rotate([0, 0, a]).translate([0, c[1], 0]))
    for k in range(2):                                                    # the hidden blocks
        for s in (-1, 1):
            for u0, u1 in ((SG_S[0] - 3.4, SG_S[0]), (SG_S[1], SG_S[1] + 2.6)):
                x0, x1 = sorted((s * u0, s * u1))
                f = lambda x, r: SG_R - math.sqrt(r * r - x * x)
                b = poly([(x0, f(x0, SG_R - SG_T) + SG_P * k - 0.3), (x1, f(x1, SG_R - SG_T) + SG_P * k - 0.3), (x1, f(x1, SG_R) + SG_P * (k + 1) + 0.3), (x0, f(x0, SG_R) + SG_P * (k + 1) + 0.3)])
                m.append(ext_z(b, 2.6, SG_W - 2.6))
    return union(m) - union(cut)


def _spacer_cs(g=0.13):
    f = lambda x, r: SG_R - math.sqrt(r * r - x * x)
    a, b = SG_S[0] + g, SG_S[1] - g
    xs = np.linspace(a, b, 5)
    lo = max(f(x, SG_R - SG_T) for x in (a, b))
    pts = [(a, f(a, SG_R - SG_T) + g), (b, f(b, SG_R - SG_T) + g), (b, f(b, SG_R) + SG_P - g), (a, f(a, SG_R) + SG_P - g)]
    return poly(pts)


@solid
def segment_spacer():
    """A hardwood spacer, the car's width long, that slides through both stacks between two segments. Turn it over end for end for
    the other side."""
    cs = _spacer_cs()
    f = lambda x, r: SG_R - math.sqrt(r * r - x * x)
    a, b = SG_S[0] + 0.13, SG_S[1] - 0.13
    t = math.degrees(math.atan2(f(b, SG_R - SG_T) - f(a, SG_R - SG_T), b - a))
    q = M.extrude(cs, 31.8).rotate([0, 0, -t])
    bb = q.bounding_box()
    q = q.translate([-(bb[0] + bb[3]) / 2, -bb[1], -15.9]).rotate([90, 0, 0])
    return q


SG_LOW = 1.9                                # the lowest segment's belly clears the deck by this


@solid
def segment_cradle():
    """The timbers under two stacks: two long timbers cut to the segments' curve, with chocks, tied by boards."""
    f = lambda x: SG_R - math.sqrt(SG_R * SG_R - x * x) + SG_LOW
    m = []
    for s in (-1, 1):
        x = np.linspace(9.2, 15.4, 8)
        prof = [(9.2, 0.0)] + [(u, f(u) - 0.05) for u in x] + [(17.0, f(15.4) - 0.05 + 0.2), (17.0, 0.0)]
        m.append(along_y(poly([(s * u, v) for u, v in prof]), -16.4, 16.4))
    m += [box([-9.4, y - 1.4, 0], [9.4, y + 1.4, 0.8]) for y in (-8.2, 8.2)]
    return union(m)


KP_Z = 2.2


@solid
def key_pallet():
    """The rings' key segments, six of them in two stacks on a skid: tapered blocks with their pockets and gasket grooves."""
    z = KP_Z
    m, cut = [_plank_skid(22.6, 33.0, z, plank=2.82)], []
    for y in (-8.0, 8.0):
        for k in range(3):
            z0 = z + 4.3 * k
            o = CS.hull(poly([(-9.0, y - 7.0), (9.0, y - 5.6), (9.0, y + 5.6), (-9.0, y + 7.0)]))
            m += [ext_z(o, z0 + (-0.01 if k == 0 else 0.0), z0 + SG_T)]
            if k < 2:
                m += [box([x - 1.1, y - 5.0, z0 + SG_T - 0.02], [x + 1.1, y + 5.0, z0 + 4.32]) for x in (-5.6, 5.0)]
            cut += [ext_z(o.offset(1.0, JoinType.Miter) - o.offset(-0.3, JoinType.Miter), z0 + 0.95, z0 + 1.5)]
            if k == 2:
                cut += [box([x - 1.4, yy - 0.9, z0 + SG_T - 1.2], [x + 1.4, yy + 0.9, z0 + 9]) for x in (-6.0, 6.0) for yy in (y - 3.0, y + 3.0)] + [M.cylinder(3, 0.7, 0.7, 18).translate([0, y, z0 + SG_T - 1.2])]
    return union(m) - union(cut)


GP_Z = 2.0


@solid
def gasket_pallet():
    """A pallet of the rings' small parts: rubber gasket frames in two bundles, and boxes of curved bolts and dowels."""
    z = GP_Z
    zb = z - 0.01
    m = [_plank_skid(22.6, 33.0, z, plank=2.82)]
    for k in range(6):                                                    # gasket frames, piled a little out of line
        dx, dy = 0.25 * math.sin(2.3 * k), 0.25 * math.cos(1.7 * k)
        o = rrect(-9.6 + dx, -15.4 + dy, 9.6 + dx, 0.4 + dy, 2.0)
        m.append(ext_z(o - o.offset(-1.5, JoinType.Round), z + 0.75 * k - 0.02, z + 0.75 * k + 0.76 - (0.0 if k % 2 else 0.12)))
    m += [ext_z(rrect(-9.3, -15.1, 9.3, 0.1, 2.0) - rrect(-8.3, -14.1, 8.3, -0.9, 1.4), zb, z + 4.3)]
    m += [box([-9.9, -8.1, z + 4.3], [-7.7, -6.9, z + 4.8]), box([7.7, -8.1, z + 4.3], [9.9, -6.9, z + 4.8]), box([-9.95, -8.1, zb], [-9.4, -6.9, z + 4.8]), box([9.4, -8.1, zb], [9.95, -6.9, z + 4.8])]
    for i, (x, y) in enumerate(((-5.2, 5.6), (5.2, 5.6), (-5.2, 12.4), (5.2, 12.4))):       # boxes, two of them open
        b = box([x - 4.6, y - 2.9, zb], [x + 4.6, y + 2.9, z + 4.6])
        m.append(b - box([x - 4.0, y - 2.3, z + 2.4], [x + 4.0, y + 2.3, z + 9]) if i in (0, 3) else b + box([x - 4.8, y - 3.1, z + 4.5], [x + 4.8, y + 3.1, z + 5.0]))
        m += [box([x - 4.75, y - 3.05, z + q], [x + 4.75, y + 3.05, z + q + 0.5]) for q in (0.8, 3.2)] if i not in (0, 3) else []
        if i in (0, 3):
            m += [cyl_x(x - 3.7, x + 3.7, y + dy, z + 2.75, 0.5, 12) for j, dy in enumerate((-1.7, -0.85, 0.0, 0.85, 1.7))]
    return union(m)


@solid
def segment_chain():
    """A chain over two stacks of segments."""
    return over_chain(32.4, SG_LOW + 2 * SG_P + SG_T + 0.87, 32.6)


def scene_segments():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for i in range(3):
        xc = 22.4 + 44.0 * i
        F._put(s, "Cocoa Brown", segment_cradle().translate([xc, 0, zd]))
        for y in (-0.25, 0.25 + SG_W):
            F._put(s, "Light Gray", segment_stack().rotate([90, 0, 0]).translate([xc, y, zd + SG_LOW]))
        for k in range(2):
            for d in (0, 1):
                q = M.extrude(_spacer_cs(), 31.8)
                q = (q if d == 0 else q.mirror([1, 0, 0])).rotate([90, 0, 0]).translate([xc, 15.9, zd + SG_LOW + SG_P * k])
                F._put(s, "Cocoa Brown", q)
        F._put(s, "Black", segment_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([xc - 0.55, 0, zd]))
    _place(s, key_pallet(), "Cocoa Brown", (KP_Z, "Light Gray"), 133.4 + 11.3, zd)
    _place(s, gasket_pallet(), "Cocoa Brown", (GP_Z, "Black"), 133.4 + 22.6 + 2.0 + 11.3 + 1.0, zd)
    return s


SCENES = {"towercrane": scene_towercrane, "fabsteel": scene_fabsteel, "segments": scene_segments}
