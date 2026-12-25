"""Flatcar loads: the attractions batch, continued (LOADS_ATTRACTIONS.md): a mountain resort's new ski lift. Made for
the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic lift hardware, no maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, polar
from .flatloads8 import chain, stroke
from .locoengine import bolt_z, ext_z, rrect
from .storefront import text_cs

S2 = math.sqrt(2.0)

# ================================================================== 3. the ski lift: gondola cabins
CB_H = 2.4
CB_IN = 0.6                  # how deep a cabin sits in its skid
CB_Z = 11.2                  # a cabin: its colour below the sill, black glass and roof above
CB_P = 11.9                  # half the pitch of the two cabins
_CAB = [(0.0, 8.5, 7.3, 2.4), (0.8, 8.5, 7.3, 2.4), (3.0, 10.0, 8.6, 3.2), (7.0, 10.7, 9.2, 3.6), (11.2, 10.9, 9.4, 3.7), (15.0, 10.6, 9.1, 3.7), (19.0, 9.8, 8.2, 3.6),
        (21.6, 8.7, 7.1, 3.4), (23.2, 7.3, 5.7, 3.0), (24.0, 5.8, 4.2, 2.4)]                          # z, half length, half width, corner


def _shell(e):
    """The cabin's body drawn in by e all round."""
    return M.batch_hull([ext_z(rrect(-(a - e), -(b - e), a - e, b - e, max(r - e, 0.4)), z, z + 0.01) for z, a, b, r in _CAB[1:]])


def _cabin(num):
    """An eight-seat gondola cabin 8 ft long on z = 0: sliding doors on both sides with the ski racks on them, tinted
    windows all round, the bumper rail, roof vents and the short hanger with its spring box and rope grip."""
    out, glass = _shell(0.0), _shell(0.42)
    R = lambda x0, z0, x1, z1, r: rrect(x0, z0, x1, z1, r)
    side, ends = [], []
    for s in (-1, 1):
        a, b = sorted((s * 0.28, s * 3.75))
        side.append(R(a, CB_Z + 0.5, b, 19.4, 0.5))                              # door windows
        a, b = sorted((s * 4.75, s * 8.6))
        side.append(R(a, CB_Z + 0.5, b, 18.6, 0.9))                              # quarter windows
        side.append(R(a, 5.0, b, 8.7, 0.7))                                      # panels below them
    ends.append(R(-6.3, CB_Z + 0.5, 6.3, 18.8, 1.4))
    ends.append(R(-6.0, 4.8, 6.0, 8.7, 1.0))
    m = glass + (out - along_y(cs_union(side), -20, 20) - along_x(cs_union(ends), -20, 20))
    parts = [m, ext_z(rrect(-8.5, -7.3, 8.5, 7.3, 2.4), 0.0, 0.9)]
    seam = cs_union([CS.square((0.22, 17.0)).translate((x - 0.11, 3.4)) for x in (-4.25, 0.0, 4.25)] + [CS.square((8.72, 0.22)).translate((-4.36, z)) for z in (3.4,)])
    parts[0] = m - along_y(seam, -20, 20) + _shell(0.32)
    rail = [M.batch_hull([ext_z(rrect(-(10.85 + e), -(9.35 + e), 10.85 + e, 9.35 + e, 3.7 + e), z, z + 0.01) for z, e in ((9.3, -0.1), (9.75, 0.42), (10.4, 0.42), (10.8, 0.0))])]     # bumper all round
    parts += rail
    for s in (-1, 1):
        q = lambda y: s * y
        for x in (-2.05, 2.05):                                                  # ski racks on the doors: a cup, a comb, tubes
            parts.append(M.hull_points([(x + a, q(y), z) for a in (-1.55, 1.55) for y, z in ((8.2, 3.3), (9.9, 5.0), (10.7, 5.8), (10.7, 6.4), (8.7, 6.4))]))
            parts.append(M.hull_points([(x + a, q(y), z) for a in (-1.55, 1.55) for y, z in ((9.2, 8.2), (10.7, 9.6), (10.7, 10.3), (9.2, 10.5))]))
            for a in (-1.3, -0.43, 0.43, 1.3):
                parts.append(box([x + a - 0.21, min(q(9.0), q(10.55)), 5.6], [x + a + 0.21, max(q(9.0), q(10.55)), 9.6]))
        t = along_y(text_cs(num, 2.5, font="grotesque", grow=0.05, track=0.2), 0, 1.0) if s < 0 else along_y(text_cs(num, 2.5, font="grotesque", grow=0.05, track=0.2).mirror((1, 0)), 0, 1.0)
        b = t.bounding_box()
        cx = 6.65 * (1 if s < 0 else -1)
        t = t.translate([cx - (b[0] + b[3]) / 2, 0, 5.6 - b[2]])
        parts.append(t.translate([0, -9.25, 0]) if s < 0 else t.translate([0, 8.25, 0]))
    # roof: vents, the hanger's plate, spring box, arm and grip
    z = 23.7
    parts += [M.hull(union([ext_z(rrect(x - 1.1, -2.6, x + 1.1, 2.6, 0.5), 22.4, 24.2), ext_z(rrect(x - 0.7, -2.2, x + 0.7, 2.2, 0.4), 24.6, 24.7)])) for x in (-5.4, 5.4)]
    parts.append(M.hull(union([ext_z(rrect(-3.6, -2.9, 3.6, 2.9, 0.6), z, z + 0.8), ext_z(rrect(-3.2, -2.5, 3.2, 2.5, 0.6), z + 1.0, z + 1.1)])))
    parts += [bolt_z(x, y, z + 1.08, 0.38, 0.35) for x in (-2.6, 2.6) for y in (-1.9, 1.9)]
    parts.append(along_y(CS.hull(cs_union([CS.square((5.0, 0.2)).translate((-2.5, z + 0.9)), circle((0, z + 3.3), 1.35, 40)])), -1.25, 1.25))                            # lugs
    parts += [boss_y(0, y, z + 3.3, 0.95, h, 6) for y, h in ((-1.25, -0.5), (1.25, 0.5))]
    parts.append(along_y(CS.hull(cs_union([circle((0, z + 3.3), 1.1, 32), circle((0, z + 8.0), 0.95, 32)])), -0.95, 0.95))                                              # the arm
    g = z + 7.6
    parts.append(along_x(poly([(-0.95, g - 0.9), (0.95, g - 0.9), (1.75, g), (1.75, g + 2.3), (1.2, g + 2.9), (-1.2, g + 2.9), (-1.75, g + 2.3), (-1.75, g)]), -2.6, 2.6)
                 ^ along_y(poly([(-0.95, g - 0.9), (0.95, g - 0.9), (2.6, g + 0.8), (2.6, g + 3), (-2.6, g + 3), (-2.6, g + 0.8)]), -9, 9))                              # the grip
    parts[-1] -= along_x(circle((0, g + 2.75), 0.62, 24), -9, 9)                 # where the rope runs
    for x in (-1.5, 1.5):
        parts += [boss_y(x, y, g + 1.45, 0.62, h, 18) for y, h in ((-1.75, -0.45), (1.75, 0.45))]
    return union(parts)


CB_R = 19.9                  # where the roof lifts off the body
CB_HG = 4.0                  # the roof: the cabin's colour below, the black hanger above


def _cab_body(num):
    b = _cabin(num) ^ box([-20, -20, -1], [20, 20, CB_R])
    return union([b] + [rev_z([(0, CB_R - 0.5), (1.5, CB_R - 0.5), (1.5, CB_R + 0.6), (1.1, CB_R + 1.0), (0, CB_R + 1.0)], 40).translate([x, 0, 0]) for x in (-5.0, 5.0)])


@solid
def cabin_a():
    """Gondola cabin number 7, to the top of its windows."""
    return _cab_body("7")


@solid
def cabin_b():
    """Gondola cabin number 12, to the top of its windows."""
    return _cab_body("12")


@solid
def cabin_roof():
    """A cabin's roof, for either cabin: the gutter all round, vents, and the hanger with its spring box and grip. It
    drops over the two pegs on the body."""
    m = _cabin("7") ^ box([-20, -20, CB_R], [20, 20, 60])
    eave = M.batch_hull([ext_z(rrect(-(a + e), -(b + e), a + e, b + e, c + e), z, z + 0.01) for z, a, b, c, e in ((CB_R, 9.57, 7.95, 3.55, 0.25), (CB_R + 0.3, 9.57, 7.95, 3.55, 0.45), (CB_R + 0.9, 9.3, 7.7, 3.5, 0.45), (CB_R + 1.4, 9.0, 7.4, 3.5, 0.0))])
    sock = [rev_z([(0, CB_R - 1), (1.64, CB_R - 1), (1.64, CB_R + 1.05), (0, CB_R + 2.69)], 40).translate([x, 0, 0]) for x in (-5.0, 5.0)]
    return (union([m, eave]) - union(sock)).translate([0, 0, -CB_R])


@solid
def cabin_skid():
    """The skid both cabins stand in: a shallow seat for each, chocks and tie-down cleats."""
    m = [_plank_skid(48.0, 22.0, CB_H, plank=2.67) - union([ext_z(rrect(x - 8.65, -7.45, x + 8.65, 7.45, 2.5), CB_H - CB_IN, 9) for x in (-CB_P, CB_P)])]
    for x in (-CB_P, CB_P):
        for s in (-1, 1):
            m.append(M.hull_points([(x + a, s * y, z) for a in (-2.4, 2.4) for y, z in ((7.6, CB_H - 0.01), (9.4, CB_H - 0.01), (9.4, CB_H + 0.5), (8.1, CB_H + 0.5))]))
    for x in (-22.3, 0.0, 22.3):
        for y in (-9.6, 9.6):
            m += [ext_z(rrect(x - 0.9, y - 0.7, x + 0.9, y + 0.7, 0.2), CB_H - 0.01, CB_H + 0.8), bolt_z(x, y, CB_H + 0.79, 0.4, 0.3)]
    return union(m)


# ---------------------------------------------------------------- the bullwheel
BW_R, BW_T = 18.0, 3.4
BW_S = 1.3                   # how far its rim sinks into the cradle's timber


@solid
def bullwheel():
    """The drive bullwheel, 10 ft 4 in across, printed flat: the grooved rim, eight I-beam spokes with a tie ring
    between them, the bolted hub and its bearing cap."""
    R, T = BW_R, BW_T
    rim = [(R - 3.0, 0.0), (R - 0.35, 0.0), (R, 0.35), (R, 0.75), (R - 0.95, 1.55), (R - 0.95, T - 1.55), (R, T - 0.75), (R, T - 0.35), (R - 0.35, T), (R - 3.0, T), (R - 3.0, T - 0.55), (R - 2.45, T - 1.1), (R - 2.45, 0.9), (R - 3.0, 0.5)]
    m = [M.revolve(CS([np.array(rim)]), 180)]
    beam = poly([(-1.05, 0), (1.05, 0), (1.05, 0.5), (0.5, 0.95), (0.5, T - 1.1), (1.05, T - 0.55), (1.05, T), (-1.05, T), (-1.05, T - 0.55), (-0.5, T - 1.1), (-0.5, 0.95), (-1.05, 0.5)])
    for k in range(8):
        m.append(along_x(beam, 3.2, R - 2.5).rotate([0, 0, 45.0 * k]))
        for s in (-1, 1):                                                        # gussets at the rim
            m.append(ext_z(poly([(R - 5.2, s * 0.9), (R - 2.5, s * 0.9), (R - 2.5, s * 2.9)]), 0.0, T - 0.5).rotate([0, 0, 45.0 * k]))
        m += [bolt_z(*polar(r, 45.0 * k), T - 0.01, 0.32, 0.25) for r in (6.6, 13.6)]
    m.append(M.revolve(CS([np.array([(9.0, 0), (10.4, 0), (10.4, T - 0.5), (9.0, T - 0.5)])]), 120))
    m.append(rev_z([(0, 0), (5.0, 0), (5.0, T + 0.4), (4.7, T + 0.7), (3.1, T + 0.7), (3.1, T + 1.6), (2.7, T + 2.0), (0, T + 2.0)], 96))
    m += [bolt_z(*polar(4.0, 30.0 * k + 15), T + 0.69, 0.4, 0.35) for k in range(12)]
    m += [bolt_z(*polar(1.9, 60.0 * k), T + 1.99, 0.3, 0.25) for k in range(6)]
    m.append(M.cylinder(0.6, 0.8, 0.6, 24).translate([0, 0, T + 1.99]))
    return union(m)


@solid
def wheel_cradle():
    """The timber cradle the bullwheel stands up in: a slot between two heavy sleepers, cut to the rim's curve, with
    knee braces both sides."""
    h, L, W = 2.4, 27.0, 20.0
    zc = h - BW_S + BW_R
    g = BW_T / 2 + 0.16
    m = [_plank_skid(L, W, h, plank=2.7)]
    m.append(box([-11.5, -4.4, h - 0.01], [11.5, 4.4, h + 3.4]))
    for s in (-1, 1):
        for x in (-8.6, 0.0, 8.6):
            y = lambda a: s * a
            m.append(M.hull_points([(x + a, y(b), z) for a in (-1.0, 1.0) for b, z in ((g, h - 0.01), (9.2, h - 0.01), (9.2, h + 0.8), (g + 1.9, h + 9.2), (g, h + 9.2))]) if x else M.hull_points([(x + a, y(b), z) for a in (-1.0, 1.0) for b, z in ((g, h - 0.01), (9.2, h - 0.01), (9.2, h + 0.8), (g + 1.9, h + 6.0), (g, h + 6.0))]))
        m.append(M.hull_points([(x, y(b), z) for x in (-9.6, 9.6) for b, z in ((g, h + 3.0), (g + 1.6, h + 3.0), (g + 1.6, h + 6.0), (g, h + 6.0))]))
        m += [boss_y(x, s * (g + 1.6), h + 4.9, 0.42, s * 0.35, 6) for x in (-5.9, -3.0, 3.0, 5.9)]
    slot = cyl_y(-g, g, 0, zc, BW_R + 0.12, 180)
    return union(m) - slot


def upright_wheel():
    """The bullwheel stood up in its cradle, its bolted face toward -y."""
    return bullwheel().translate([0, 0, -BW_T / 2]).rotate([90, 0, 0]).translate([0, 0, 2.4 - BW_S + BW_R + 0.02])


# ---------------------------------------------------------------- the chairs
CH_Z = 4.6                   # brown skid and bearers below, the chairs above


def _chair(num):
    """A quad chair facing -y, its back near y = -1.1, seat pan on z = CH_Z: four cushions and four padded backs,
    armrests, the hanger frame running up to the grip, and the chair's number board."""
    z, W = CH_Z, 11.7
    m = [M.hull(union([ext_z(rrect(-W, -7.3, W, -0.9, 0.5), z - 0.01, z + 0.02), ext_z(rrect(-W, -8.0, W, -0.9, 0.7), z + 0.7, z + 0.9)]))]
    top = lambda q: -1.75 + 0.85 * (q - z) / 7.6                                 # the backrest's front, leaning
    m.append(M.hull_points([(x, y, q) for x in (-W, W) for y, q in ((top(z) + 0.0, z + 0.5), (-0.75, z + 0.5), (top(z + 8.0), z + 8.0), (-0.35, z + 8.0))]))
    for k in range(4):
        x = -8.6 + 5.73 * k
        m.append(M.hull(union([ext_z(rrect(x - 2.6, -7.9, x + 2.6, -2.2, 0.8), z + 0.88, z + 1.5), ext_z(rrect(x - 2.2, -7.5, x + 2.2, -2.2, 0.8), z + 2.0, z + 2.1)])))
        rows = [(z + 2.4, 2.2, 0.35), (z + 2.9, 2.55, 0.8), (z + 7.0, 2.55, 0.8), (z + 7.7, 2.1, 0.4)]
        m.append(M.hull_points([(x + s * w, y, q) for q, w, d in rows for s in (-1, 1) for y in (top(q) - d, top(q) + 0.3)]))
    for s in (-1, 1):                                                            # armrests on their side panels
        a, b = sorted((s * (W - 0.1), s * (W - 1.0)))
        prof = poly([(-7.4, z + 0.8), (-7.1, z + 3.6), (-6.5, z + 4.5), (-5.4, z + 4.9), (-1.6, z + 5.3), (-1.4, z + 0.8)])
        m.append(along_x(prof.offset(-0.75, JoinType.Round), a + 0.22, b - 0.22) + along_x(prof - prof.offset(-0.75, JoinType.Round), a, b))
    f = -0.95                                                                    # the hanger frame's plane
    ap = z + 8.3 + W - 0.6
    for s in (-1, 1):
        m.append(chain([(s * (W - 0.6), f, z + 0.9, 0.6), (s * (W - 0.6), f, z + 8.3, 0.62), (0, f, ap, 0.62)], 18))
    m.append(chain([(0, f, z + 7.0, 0.55), (0, f, ap + 1.0, 0.7)], 18))
    m.append(M.hull_points([(x, y, q) for x, q in ((-0.9, ap - 1.2), (0.9, ap - 1.2), (-2.1, ap + 0.4), (2.1, ap + 0.4), (-2.1, ap + 1.9), (2.1, ap + 1.9), (-1.6, ap + 2.4), (1.6, ap + 2.4)) for y in (-1.75, 0.02)]))                            # grip
    m += [boss_y(x, -1.75, ap + 1.1, 0.5, -0.35, 14) for x in (-1.15, 1.15)]
    b = M.hull_points([(x, y, q) for x, q in ((-0.4, z + 9.4), (0.4, z + 9.4), (-2.7, z + 11.7), (2.7, z + 11.7), (-2.7, z + 14.6), (2.7, z + 14.6), (-2.3, z + 15.0), (2.3, z + 15.0)) for y in (-1.55, -0.5)])
    t = along_y(text_cs(num, 2.0, font="grotesque", grow=0.04, track=0.15), -1.9, -1.5)
    c = t.bounding_box()
    m += [b, t.translate([-(c[0] + c[3]) / 2, 0, z + 12.0 - c[2]])]
    return union(m)


@solid
def chairs():
    """Four quad chairs back to back on their shipping skid, the hanger frames tied together at the grips."""
    h = 2.4
    m = [_plank_skid(50.0, 20.0, h, plank=2.78)]
    for s in (-1, 1):
        for y0, y1 in ((7.3, 5.2), (3.0, 0.9)):
            a, b = sorted((s * y0, s * y1))
            m.append(box([-24.6, a, h - 0.01], [24.6, b, CH_Z]))
    for x, (p, q) in ((-12.2, ("41", "43")), (12.2, ("42", "44"))):
        m += [_chair(p).translate([x, 0, 0]), _chair(q).rotate([0, 0, 180]).translate([x, 0, 0])]
        m.append(box([x - 11.0, -0.92, h - 0.01], [x + 11.0, 0.92, CH_Z + 2.2]))                    # blocking between the backs
    return union(m)


# ---------------------------------------------------------------- the sheave trains
SV_Z = 3.6


def ext_y_rib(ax, az, s):
    """The pressed rib between a bogie's axles."""
    return along_y(CS.hull(cs_union([circle((ax[0] + 1.7, az), 0.42, 14), circle((ax[1] - 1.7, az), 0.42, 14)])), *sorted((s * 1.9, s * 2.3)))


def _train():
    """Four grooved sheaves in two rocking bogies on their balance beam, the beam's foot on z = SV_Z."""
    z, r = SV_Z, 3.0
    zt = z + 3.4
    b = poly([(-13.6, z), (13.6, z), (13.6, z + 2.2), (12.4, zt), (-12.4, zt), (-13.6, z + 2.2)])
    holes = cs_union([CS.hull(cs_union([circle((x - 1.2, z + 1.6), 0.75, 20), circle((x + 1.2, z + 1.6), 0.75, 20)])) for x in (-10.0, -3.6, 3.6, 10.0)])
    m = [along_y(b, -1.7, 1.7) - along_y(holes, -9, -1.3) - along_y(holes, 1.3, 9), box([-13.6, -2.3, z], [13.6, 2.3, z + 0.5])]
    for px in (-7.0, 7.0):
        pz = zt + 1.0
        az = pz + 3.6
        ax = (px - 3.55, px + 3.55)
        plate = CS.hull(cs_union([circle((px, pz), 1.9, 32)] + [circle((a, az), 1.35, 32) for a in ax])) + CS.square((3.8, 1.6)).translate((px - 1.9, zt - 0.3))
        plate = plate ^ poly([(-99, zt - 0.4), (99, zt - 0.4), (99, 99), (-99, 99)])
        m.append(along_y(plate, -2.0, 2.0))
        for a in ax:
            out = 1 if a > px else -1
            foot = poly([(a + out * r / S2, az - r / S2), (a - out * r / S2, az - r / S2), (px, zt - 0.2), (a + out * (r / S2 - (az - r / S2 - zt + 0.2)), zt - 0.2)])
            w = along_y(circle((a, az), r, 72) + CS.hull(foot), -1.15, 1.15)
            groove = (cyl_y(-0.36, 0.36, a, az, r + 1, 60) - cyl_y(-0.5, 0.5, a, az, r - 0.45, 60)) ^ box([-99, -9, az + 0.6], [99, 9, 99])
            m.append(w - groove)
            m += [boss_y(a, s * 2.0, az, 0.8, s * 0.5, 6) for s in (-1, 1)]
        m += [boss_y(px, s * 2.0, pz + 0.3, 1.0, s * 0.6, 24) for s in (-1, 1)]
        m += [ext_y_rib(ax, az, s) for s in (-1, 1)]
    return union(m)


@solid
def sheaves():
    """Two sheave trains for the tower heads, side by side on bearers on their skid."""
    h = 2.4
    m = [_plank_skid(31.0, 17.0, h, plank=2.82)]
    m += [box([-14.4, y - 2.5, h - 0.01], [14.4, y + 2.5, SV_Z + 0.01]) for y in (-4.2, 4.2)]
    m += [_train().translate([0, y, 0]) for y in (-4.2, 4.2)]
    return union(m)


def _two(s, m, zc, c0, c1, at):
    hi, lo = m.split_by_plane((0.0, 0.0, 1.0), zc + 1e-3)
    F._put(s, c0, lo.translate(at)); F._put(s, c1, hi.translate(at))


def scene_skilift():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 6.0
    _place(s, cabin_skid(), "Cocoa Brown", None, x + 24.0, zd)
    for m, c, dx in ((cabin_a(), "Red", -CB_P), (cabin_b(), "Cobalt Blue", CB_P)):
        at = [x + 24.0 + dx, 0, zd + CB_H - CB_IN + 0.02]
        _two(s, m, CB_Z, c, "Black", at)
        _two(s, cabin_roof(), CB_HG, c, "Black", [at[0], 0, at[2] + CB_R + 0.02])
    x += 48.0 + 6.0
    _place(s, wheel_cradle(), "Cocoa Brown", None, x + 13.5, zd)
    F._put(s, "Sunflower Yellow", upright_wheel().translate([x + 13.5, 0, zd]))
    x += 27.0 + 6.0
    _place(s, chairs(), "Cocoa Brown", (CH_Z, "Marine Blue"), x + 25.0, zd)
    x += 50.0 + 4.0
    _place(s, sheaves(), "Cocoa Brown", (SV_Z, "Silver"), x + 15.5, zd)
    return s


SCENES = {"skilift": scene_skilift}
