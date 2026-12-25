"""Scenery packs, second batch, part b, continued (SCENERY_BATCH2.md): the filling station of the 1920s and 30s. Made for
the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.scenes2b. Generic: no oil company's or maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads6b import blocked
from .flatloads7 import above, blocked_y, smooth
from .flatloads7c import bar
from .flatloads8 import chain, stroke
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect
from .scenes2 import _gadroon, show_at, sq
from .scenes2b import R
from .storefront import text_cs

S2 = math.sqrt(2.0)

VP_Z = 19.6                  # the visible pumps: red iron below, the glass above
CROWN_Z = 1.2                # the pump tops: red cap below, the opal globe above
FACE_Z = 5.6                 # clock-face pumps, air tower and cooler, on their backs: red case below, white faces above
RACK_Z = 2.6                 # tyre rack and drum stand: red frame below, black above
SIGN_Z = 1.2                 # signs and the oil rack, on their backs: blue below, yellow above
LAMP_Z = 26.0                # island lamps: red post below, opal globe above
PEG_R, PEG_H = 1.2, 0.9      # what a pump top's socket drops over


def _seams(*outlines):
    """Panel joints cut 0.4 mm into the face a piece prints on, so its back is not a blank."""
    return union([ext_z(o - o.offset(-0.4, JoinType.Miter), -1, 0.4) for o in outlines])


def _dial(cx, cy, r, z, hand=40.0, hand2=None, ticks=12):
    """A white dial on a face at z: a disc with its rim, the ticks and the hand cut through to the colour below."""
    m = ext_z(circle((cx, cy), r, 72), z - 0.02, z + 0.4) + ext_z(circle((cx, cy), r, 72) - circle((cx, cy), r - 0.34, 72), z, z + 0.6)
    c = [bar(polar(r - 0.98, 360.0 * k / ticks + 90, (cx, cy)), polar(r - 0.5, 360.0 * k / ticks + 90, (cx, cy)), 0.3) for k in range(ticks)]
    c += [bar(polar(-0.3, hand, (cx, cy)), polar(r - 1.1, hand, (cx, cy)), 0.36), circle((cx, cy), 0.36, 16)]
    if hand2 is not None:
        c.append(bar((cx, cy), polar(r - 1.45, hand2, (cx, cy)), 0.36))
    return m, ext_z(cs_union(c), z - 0.1, z + 2)


@solid
def visible_pump():
    """A visible-bowl gravity pump: the bolted base, the round casing with its door, a fluted neck, the long pump lever,
    the hose hung on its hook, and on top the ten gallon glass with its gauge and guard rods."""
    m = [box([-3.3, -3.3, 0], [3.3, 3.3, 0.8]), rev_z([(0, 0.7), (3.15, 0.7), (3.15, 1.2), (2.85, 1.6), (2.6, 1.7), (2.6, 10.8), (2.95, 11.15), (2.95, 11.7), (2.4, 12.3), (1.95, 13.0), (1.95, 17.0), (2.35, 17.4), (3.0, 18.05), (3.1, 18.2), (3.1, 19.1), (2.9, 19.3), (2.9, VP_Z), (0, VP_Z)], 72)]
    m += [bolt_z(sx * 2.75, sy * 2.75, 0.8, 0.32, 0.35) for sx in (-1, 1) for sy in (-1, 1)]
    cut = [rev_z([(1.72, 13.3), (2.4, 13.3), (2.4, 16.7), (1.72, 16.7)], 24) ^ union([box([1.0, -0.2, 13.0], [3, 0.2, 17.0]).rotate([0, 0, 22.5 * k]) for k in range(16)])]            # flutes
    shell = rev_z([(0, 2.4), (2.82, 2.4), (2.82, 10.2), (0, 10.2)], 72)
    door = along_y(rrect(-1.65, 2.6, 1.65, 10.0, 0.4), -9, 0)
    inner = along_y(rrect(-1.25, 3.0, 1.25, 9.6, 0.25), -9, 0)
    m.append(shell ^ (door - inner))                                             # the door's frame, its hinges and latch
    m += [rev_z([(0, z), (3.0, z), (3.0, z + 0.7), (0, z + 0.7)], 72) ^ box([-1.95, -9, z], [-1.2, 0, z + 0.7]) for z in (3.6, 8.2)]
    m.append(rev_z([(0, 6.0), (3.02, 6.0), (3.02, 6.9), (0, 6.9)], 72) ^ box([1.0, -9, 6.0], [1.5, 0, 6.9]))
    m.append(boss_y(0, -2.55, 7.2, 0.95, -0.42, 24))                             # a maker's plate, left blank
    m.append(boss_x(2.5, 0, 9.3, 0.85, 0.75, 24))                                # pump lever, standing against its keeper
    lever = stroke([(2.9, 9.2), (4.0, 10.6), (4.3, 12.6), (4.3, 17.2)], 1.05, 0.9)
    m += [along_y(lever, -0.5, 0.5), M.sphere(0.66, 16).translate([4.3, 0, 17.4]), along_y(poly([(1.8, 13.9), (4.2, 15.2), (4.2, 15.9), (1.8, 15.9)]), -0.32, 0.32)]
    for y0 in (0.0,):                                                            # the hose: down from the bowl, round on the base, up to its hook
        m.append(chain([(-2.6, 0.5, 18.4, 0.5), (-3.6, 0.6, 17.0, 0.5), (-3.75, 0.6, 9.0, 0.5), (-3.7, 0.9, 1.4, 0.5)], 12))
        m.append(chain([(-3.7, 0.9, 1.4, 0.5), (-3.5, -0.6, 1.25, 0.5), (-3.45, -0.95, 1.4, 0.5), (-3.3, -1.1, 9.0, 0.5), (-3.2, -1.1, 10.4, 0.55), (-2.9, -1.1, 11.6, 0.42)], 12))
        m.append(box([-3.9, -0.4, 0], [-3.2, 1.5, 1.2]) + box([-4.0, -1.7, 0], [-3.0, 1.5, 0.8]))
    m.append(along_y(poly([(-2.4, 7.6), (-3.75, 8.9), (-3.75, 9.7), (-2.4, 9.7)]), -1.5, 1.0))
    g0, g1 = VP_Z, VP_Z + 7.6                                                    # the glass
    m.append(rev_z([(0, g0 - 0.02), (2.2, g0 - 0.02), (2.2, g0 + 0.5), (1.75, g0 + 0.8), (1.75, g1 - 0.9), (2.2, g1 - 0.45), (2.2, g1), (PEG_R, g1), (PEG_R, g1 + PEG_H), (0, g1 + PEG_H)], 64))
    m += [M.cylinder(g1 - g0 - 0.2, 0.27, 0.27, 10).translate([*polar(1.95, 45 + 90 * k), g0 + 0.1]) for k in range(4)]
    m += [box([-0.75 if k % 5 else -1.0, -1.98, g0 + 1.35 + 0.52 * k], [0.75 if k % 5 else 1.0, -1.2, g0 + 1.6 + 0.52 * k]) for k in range(10)]
    return union(m) - union(cut)


@solid
def pump_top():
    """A pump's top: a fluted red cap that drops over the glass, and the opal globe."""
    m = [_gadroon([(2.75, 0.0), (2.75, 0.75), (2.5, CROWN_Z)], 20, 0.25, -0.1, 1.0, 160)]
    m.append(rev_z([(0, CROWN_Z - 0.02), (1.75, CROWN_Z - 0.02), (1.75, CROWN_Z + 0.35), (1.35, CROWN_Z + 0.6), (0, CROWN_Z + 0.6)], 40))
    zc, r = CROWN_Z + 3.0, 2.55
    m.append(blocked_y(-1.0, 1.0, r, 0, zc, CROWN_Z + 0.3, 0.42))
    m.append(blocked_y(-1.25, 1.25, r - 0.35, 0, zc, CROWN_Z + 0.3, 0.42) - along_y(circle((0, zc), r - 0.75, 48), -9, -1.05) - along_y(circle((0, zc), r - 0.75, 48), 1.05, 9))
    return union(m) - M.cylinder(PEG_H + 0.15, PEG_R + 0.12, PEG_R + 0.12, 48).translate([0, 0, -0.05])


@solid
def clock_pump():
    """A clock-face pump, lying on its back: the stepped case with its service door, the big dial counting gallons, the
    word GAS, chrome strips up the front, the hose looped at the side."""
    z = FACE_Z
    out = poly([(-3.8, 0), (3.8, 0), (3.8, 1.5), (3.35, 1.9), (3.2, 12.2), (3.5, 12.8), (3.5, 17.2), (3.35, 18.6), (2.8, 19.4), (-2.8, 19.4), (-3.35, 18.6), (-3.5, 17.2), (-3.5, 12.8), (-3.2, 12.2), (-3.35, 1.9), (-3.8, 1.5)])
    m = [ext_z(out, 0, z)]
    m.append(ext_z(out.offset(-0.55, JoinType.Miter), 0, z))
    m.append(ext_z(R(-3.8, 0, 3.8, 1.3), 0, z))
    m += [box([-3.75, y, 0.9], [3.75, y + 0.35, z - 0.0]) ^ ext_z(out.offset(0.28, JoinType.Miter), 0.6, z) for y in (12.35, 17.4)]
    cut = [ext_z(rrect(-2.3, 2.6, 2.3, 9.2, 0.3) - rrect(-2.08, 2.82, 2.08, 8.98, 0.2), z - 0.35, z + 1)]                       # door
    cut += [box([s * 3.0, 2.8, 1.2], [s * 4, 11.0, 1.42]) for s in (-1, 1)] + [box([s * 3.0 if s > 0 else -4, y, 1.2], [4 if s > 0 else -3.0, y + 0.22, z - 1.0]) for s in (-1, 1) for y in (2.8, 10.8)]
    d, c = _dial(0, 15.0, 2.45, z, 128.0, 20.0)
    white = [d, ext_z(text_cs("GAS", 1.6, "grotesque", 0.03, 0.0).translate((0, 9.9)), z - 0.02, z + 0.4)]
    white += [ext_z(R(s * 2.98 - 0.2, 2.2, s * 2.98 + 0.2, 11.9), z - 0.02, z + 0.4) for s in (-1, 1)]
    white += [ext_z(R(-0.95 + 0.0, 7.2, 0.95, 7.6), z - 0.02, z + 0.4), ext_z(cs_union([R(-1.4, 18.1, 1.4, 18.5)]), z - 0.02, z + 0.4)]                    # door pull, top trim
    cut.append(_seams(R(-2.4, 2.4, 2.4, 11.6), R(-2.4, 13.2, 2.4, 17.0)))
    cut += [c] + [box([x - 0.12, 3.6, z - 0.3], [x + 0.12, 5.8, z + 1]) for x in np.arange(-1.2, 1.3, 0.6)]                     # louvres
    hose = stroke([(3.2, 13.6), (4.6, 12.6), (4.95, 9.5), (4.7, 5.0), (4.2, 3.6), (3.75, 4.6), (3.8, 8.6), (3.8, 10.2)], 0.95)
    m += [ext_z(hose, 0.0, 1.0), ext_z(R(3.0, 9.2, 4.35, 11.4), 0.0, 1.5), ext_z(R(3.1, 13.1, 3.95, 14.1), 0.0, 1.4)]
    m.append(cyl_y(19.3, 19.9, 0, z / 2, PEG_R, 40))                             # the low peg the globe drops over
    return union(m + white) - union(cut)


@solid
def air_tower():
    """An air tower, lying on its back: the pedestal with its pressure dial, AIR over it, a crank, and a hose coiled on
    each side."""
    z = FACE_Z
    out = poly([(-2.9, 0), (2.9, 0), (2.9, 1.1), (2.3, 1.7), (1.95, 9.8), (2.5, 10.5), (2.95, 11.6), (2.95, 14.4), (2.95, 15.0), (3.4, 15.4), (3.4, 18.2), (2.2, 19.6), (-2.2, 19.6), (-3.4, 18.2), (-3.4, 15.4), (-2.95, 15.0), (-2.95, 11.6), (-2.5, 10.5), (-1.95, 9.8), (-2.3, 1.7), (-2.9, 1.1)])
    m = [ext_z(out, 0, z)]
    d, c = _dial(0, 12.9, 2.1, z, 65.0, None, 10)
    white = [d, ext_z(text_cs("AIR", 1.9, "grotesque", 0.03, 0.25).translate((0, 16.1)), z - 0.02, z + 0.4), ext_z(R(-1.9, 1.9, 1.9, 2.3), z - 0.02, z + 0.4)]
    white += [ext_z(stroke([(-2.9, 15.55), (2.9, 15.55)], 0.35), z - 0.02, z + 0.4), ext_z(out.offset(-0.12, JoinType.Miter) - out.offset(-0.5, JoinType.Miter), z - 0.02, z + 0.4) ^ box([-9, 16.0, 0], [9, 30, 9])]
    cut = [c, _seams(R(-1.4, 2.4, 1.4, 9.4), circle((0, 13.0), 1.9, 48))] + [box([x - 0.16, 3.2, z - 0.35], [x + 0.16, 9.0, z + 1]) for x in (-1.0, -0.33, 0.33, 1.0)]                                # reeding down the front
    for s in (-1, 1):                                                            # hose coils on their hooks
        x0, x1 = sorted((s * 1.95, s * 3.35))
        c0 = (6.0, 2.65)
        ring = circle(c0, 2.65, 48) - circle(c0, 1.75, 40)
        coil = along_x(ring ^ above(0.0), x0, x1) - union([along_x(circle(c0, 2.8, 48) - circle(c0, 2.5, 48), s * xx - 0.09, s * xx + 0.09) for xx in (2.55, 2.95)])
        m += [coil, along_x(R(7.7, 0.0, 8.5, 3.4), x0, x1)]
        m.append(ext_z(stroke([(s * 2.9, 8.5), (s * 3.3, 10.2), (s * 2.7, 11.6)], 0.8), 0.0, 0.9))
    return union(m + white) - union(cut)


@solid
def cooler():
    """A drinks cooler, lying on its back: the chest on its legs with a lipped lid, ICE COLD across the front, the bottle
    opener and its cap catcher, lifting handles at the ends."""
    z, W, H = FACE_Z, 7.9, 10.4
    m = [ext_z(R(-W, 1.9, W, H - 1.2), 0, z), ext_z(R(-W - 0.35, H - 1.5, W + 0.35, H), 0, z), ext_z(R(-W + 0.4, H - 0.1, W - 0.4, H + 0.35), 0.4, z - 0.4) + ext_z(R(-W + 0.4, H - 0.1, W - 0.4, H + 0.35), 0, 0.5)]
    m += [ext_z(poly([(s * (W + 0.05), 0), (s * (W - 1.1), 0), (s * (W - 1.5), 2.2), (s * (W + 0.05), 2.2)]), *zz) for s in (-1, 1) for zz in ((0, 1.2), (z - 1.2, z))]
    m += [ext_z(R(-W + 0.1, 1.6, W - 0.1, 2.2), 0, z), box([-1.7, H + 0.2, 0.0], [1.7, H + 0.95, 0.9])]
    m.append(M.hull(union([box([-W - 0.75, 6.0, 1.6], [-W + 0.1, 6.9, 3.6]), box([-W - 0.02, 6.0, 0.8], [-W + 0.1, 6.9, 3.6])])))                       # lifting handle
    face = R(-W, 2.2, W, H - 1.5)
    w = [face.offset(-0.35, JoinType.Miter) - face.offset(-0.72, JoinType.Miter), text_cs("ICE COLD", 1.95, "italic", 0.05, -0.08).translate((0, 5.95)), R(-W - 0.35, H - 1.15, W + 0.35, H - 0.75)]
    w += [text_cs("DRINKS", 1.65, "grotesque", 0.03, 0.35).translate((0, 3.45))]
    m.append(ext_z(cs_union(w), z - 0.02, z + 0.4))
    op = 3.6                                                                     # the bottle opener on the end, its cap catcher
    m += [box([W - 0.1, 4.2, op - 1.0], [W + 0.7, 5.6, op + 0.6]) - box([W + 0.2, 5.2, op - 0.7], [W + 1, 6, op + 0.3]), box([W - 0.1, 6.6, op - 0.6], [W + 0.45, 7.8, op + 0.3])]
    return union(m) - _seams(R(-W + 0.9, 3.0, -0.4, H - 2.2), R(0.4, 3.0, W - 0.9, H - 2.2))


@solid
def lubster():
    """A curb-side oil dispenser on its casters: the ribbed tank, the crank pump on top with its spout and drip pan, a
    measure standing on the pan."""
    m = [rev_z([(0, 0.9), (3.0, 0.9), (3.45, 1.35), (3.45, 1.9), (3.1, 2.1), (3.1, 5.2), (3.28, 5.35), (3.28, 5.75), (3.1, 5.9), (3.1, 9.0), (3.45, 9.35), (3.45, 9.9), (3.2, 10.1), (0, 10.1)], 72), M.cylinder(1.0, 2.6, 3.0, 48), ext_z(rrect(-3.7, -3.7, 3.7, 3.7, 0.8), 0, 0.5)]
    for a in (45, 135, 225, 315):                                                # casters
        m.append(blocked(-0.45, 0.45, 0.85, 0, 0.8, 0.0, 0.8).rotate([0, 0, a + 90]).translate([*polar(3.05, a), 0.3]))
    m += [box([-1.5, -3.36, 2.9], [1.5, -2.6, 4.7]) - box([-1.2, -3.6, 3.2], [1.2, -3.2, 4.4])]
    m += [rev_z([(0, 10.0), (1.5, 10.0), (1.5, 10.5), (1.05, 10.9), (1.05, 14.6), (1.45, 15.0), (1.45, 15.7), (0.9, 16.1), (0.0, 16.3)], 40)]        # pump
    m.append(boss_x(1.0, 0, 13.0, 0.85, 0.7, 24))                                # crank
    m += [along_x(stroke([(0, 13.0), (0.0, 15.4)], 1.0, 0.8), 1.5, 2.1), cyl_x(1.5, 2.9, 0, 15.4, 0.42, 16)]
    m.append(chain([(0, -0.7, 12.0, 0.55), (0, -2.0, 13.5, 0.5), (0, -2.6, 13.9, 0.5)], 14))                                             # spout
    m.append(M.hull(M.sphere(0.5, 14).translate([0, -2.6, 13.9]) + M.cylinder(0.1, 0.36, 0.36, 14).translate([0, -2.75, 13.2])))
    pan = rev_z([(0, 10.0), (1.25, 10.0), (1.5, 10.7), (1.25, 10.7), (1.05, 10.3), (0, 10.3)], 32).translate([0, -1.95, 0])
    m += [pan ^ box([-9, -3.45, 9], [9, 9, 20])]
    can = rev_z([(0, 0), (0.75, 0), (0.6, 1.4), (0.45, 1.6), (0.45, 1.9), (0, 1.9)], 24)
    m.append(can.translate([-1.9, 1.3, 10.05]))
    m += [along_x(stroke([(1.6, 10.2), (1.75, 11.2), (1.3, 11.8)], 0.42), -2.1, -1.7)]
    return union(m)


@solid
def oil_rack():
    """A motor-oil rack, lying on its back: two shelves of glass bottles with their tin spouts, OIL over them."""
    z, W, H = SIGN_Z, 7.0, 19.6
    out = poly([(-W, 0), (-W + 1.2, 0), (-W + 1.2, 1.9), (W - 1.2, 1.9), (W - 1.2, 0), (W, 0), (W, H - 3.4), (4.2, H - 2.7), (3.6, H), (-3.6, H), (-4.2, H - 2.7), (-W, H - 3.4)])
    m = [ext_z(out, 0, z)]
    y = [ext_z(text_cs("OIL", 2.2, "grotesque", 0.03, 0.15).translate((0, H - 3.0)), z - 0.02, z + 0.4), ext_z((out - out.offset(-0.4, JoinType.Miter)) ^ above(1.9), z - 0.02, z + 0.4)]
    for y0 in (2.2, 9.2):                                                        # shelves, bottles, the rail that holds them in
        dep = 5.2 if y0 < 5 else 3.6
        m.append(box([-W, y0 - 0.9, 0], [W, y0, dep]))
        for s in (-1, 1):
            m.append(M.hull_points([(s * W, yy, zz) for yy, zz in ((y0 - 0.1, 0), (y0 - 0.1, dep), (y0 + 1.8, dep), (y0 + 4.6, z), (y0 + 4.6, 0))] + [(s * (W - 0.7), yy, zz) for yy, zz in ((y0 - 0.1, 0), (y0 - 0.1, dep), (y0 + 1.8, dep), (y0 + 4.6, z), (y0 + 4.6, 0))]))
        for k in range(7):
            x, zc = (k - 3) * 1.72, z + 0.62
            b = M.hull(union([cyl_y(y0 - 0.05, y0 + 0.02, x, zc, 0.72, 20), cyl_y(y0 + 2.7, y0 + 2.8, x, zc, 0.72, 20)])) + M.hull(union([cyl_y(y0 + 2.7, y0 + 2.8, x, zc, 0.72, 20), cyl_y(y0 + 3.4, y0 + 3.5, x, zc, 0.5, 20)]))
            b += M.hull(union([cyl_y(y0 + 3.4, y0 + 3.75, x, zc, 0.5, 20), cyl_y(y0 + 5.2, y0 + 5.25, x, zc, 0.24, 14)])) + cyl_y(y0 + 3.55, y0 + 3.85, x, zc, 0.62, 20)
            foot = M.hull_points([(x + s * q, yy, zz) for s in (-1, 1) for yy, q, zz in ((y0, 0.5, zc - 0.5), (y0 + 2.8, 0.5, zc - 0.5), (y0 + 5.2, 0.2, zc - 0.16), (y0, 0.45, z - 0.02), (y0 + 2.8, 0.45, z - 0.02), (y0 + 5.2, 0.3, z - 0.02))])
            m += [b, foot]
        m.append(box([-W, y0 + 1.1, z + 1.2], [W, y0 + 1.6, z + 1.62]))
    m += [box([s * W - (0.7 if s > 0 else 0), 0, 0], [s * W + (0 if s > 0 else 0.7), 2.0, 5.2]) for s in (-1, 1)]                       # legs
    return union(m + y) - union([box([-W - 1, yy - 0.15, -1], [W + 1, yy + 0.15, 0.4]) for yy in np.arange(3.4, H - 1, 2.6)])


@solid
def tyre_rack():
    """A rack of six new tyres standing on edge, in two makes of tread."""
    r, w, pitch, z0 = 4.15, 1.62, 2.35, 1.5
    zc = z0 + r
    L = 6 * pitch + 1.6
    yy = 2.95
    m = [box([-L / 2, -yy - 0.75, 0], [L / 2, yy + 0.75, RACK_Z])]
    cut = []
    for s in (-1, 1):                                                            # side rails: an angle with its rivets
        cut.append(box([-L / 2 + 0.8, *sorted((s * (yy + 0.4), s * 9))[:1], 0.7], [L / 2 - 0.8, *sorted((s * (yy + 0.4), s * 9))[1:], RACK_Z - 0.8]))
        m += [bolt_y(x, s * (yy + 0.75), RACK_Z - 0.4, s, 0.2) for x in np.arange(-L / 2 + 0.9, L / 2, 2.0)]
    for k in range(6):
        x = (k - 2.5) * pitch
        prof = [(2.35, -w / 2 + 0.25), (2.7, -w / 2), (3.5, -w / 2), (3.95, -w / 2 + 0.22), (r, -w / 2 + 0.5), (r, w / 2 - 0.5), (3.95, w / 2 - 0.22), (3.5, w / 2), (2.7, w / 2), (2.35, w / 2 - 0.25)]
        t = M.revolve(poly(prof), 96)
        tread = []
        n = 36
        for j in range(n):                                                       # tread blocks, down to where the rack has it
            a = 360.0 * j / n
            if math.cos(math.radians(a)) > 0.6:
                continue
            if k % 2:
                tread.append(M.hull_points([(rr, d * f + q, zz) for rr, f in ((r - 0.16, 1), (r + 0.1, 3.4)) for zz, q in ((-w / 2, -0.1), (0, 0.12), (w / 2, -0.1)) for d in (-0.08, 0.08)]).rotate([0, 0, a]))
            else:
                tread.append(M.hull_points([(rr, d * f + q, zz) for rr, f in ((r - 0.16, 1), (r + 0.1, 3.4)) for zz, q in ((-w / 2, -0.2), (w / 2, 0.2)) for d in (-0.08, 0.08)]).rotate([0, 0, a]))
        t = t - union(tread) - rev_z([(r - 0.15, -0.09), (r + 1, -0.09), (r + 1, 0.09), (r - 0.15, 0.09)], 96)
        t += M.revolve(poly([(3.05, -w / 2 - 0.12), (3.25, -w / 2 - 0.12), (3.25, w / 2 + 0.12), (3.05, w / 2 + 0.12)]), 96)
        t = t.rotate([0, 90, 0]).translate([x, 0, zc])
        inside = along_x(poly([(-2.75, 0.5), (2.75, 0.5), (2.93, zc - 2.93), (1.66, zc - 1.66), (-1.66, zc - 1.66), (-2.93, zc - 2.93)]) ^ (circle((0, zc), r - 0.3, 96) + R(-2.75, 0.5, 2.75, zc - 2.93)), x - w / 2 + 0.3, x + w / 2 - 0.3) - along_x(circle((0, zc), 2.35, 64), x - 9, x + 9)
        m += [t, inside]
    for s in (-1, 1):                                                            # end hoops
        x0, x1 = sorted((s * (L / 2 - 0.9), s * L / 2))
        hoop = cs_union([stroke([(q * 3.3, 0.5), (q * 3.3, 4.8), (q * 2.6, 7.4), (q * 1.4, 8.7), (0, 9.0)], 0.95) for q in (-1, 1)])
        m.append(along_x(hoop + R(-3.3, 0, 3.3, 1.2) + stroke([(-3.2, 5.0), (3.2, 5.0)], 0.7), x0, x1))
    return union(m) - union(cut)


@solid
def drum_stand():
    """Two oil drums lying on their stand, a tap and a drip pan at each."""
    r, L = 3.35, 10.2
    zc = RACK_Z + r / S2 + 0.15
    yy = 3.62
    m, cut, late = [], [], []
    for s in (-1, 1):
        y = s * yy
        for x in (-3.2, 3.2):                                                    # cradles
            m.append(along_x(poly([(y - 3.4, 0), (y + 3.4, 0), (y + 3.4, 0.9), (y + 2.75, RACK_Z), (y - 2.75, RACK_Z), (y - 3.4, 0.9)]), x - 0.75, x + 0.75))
        m.append(along_x(poly([(y - 0.9, 0), (y + 0.9, 0), (y + r / S2 + 0.12, RACK_Z), (y - r / S2 - 0.12, RACK_Z)]), -L / 2 + 0.2, L / 2 - 0.2))
        body = cs_union([circle((y, zc), r, 96), poly([(y - r / S2 - 0.12, RACK_Z - 0.02), (y + r / S2 + 0.12, RACK_Z - 0.02), (y + r / S2, zc - r / S2), (y - r / S2, zc - r / S2)])])
        m.append(along_x(body, -L / 2, L / 2))
        for x in (-1.75, 1.75):                                                  # rolling hoops, chimes
            m.append(along_x(cs_union([circle((y, zc), r + 0.28, 96) ^ above(RACK_Z + 0.02), R(y - 1, RACK_Z - 0.01, y + 1, RACK_Z + 1)]), x - 0.35, x + 0.35))
        for e in (-1, 1):
            m.append(along_x(circle((y, zc), r + 0.2, 96) ^ above(RACK_Z + 0.02), *sorted((e * L / 2 - e * 0.4, e * L / 2))))
            cut.append(along_x(circle((y, zc), r - 0.3, 72), *sorted((e * (L / 2 - 0.3), e * (L / 2 + 0.05)))))
        late += [boss_x(L / 2 - 0.32, y + 1.4, zc + 1.6, 0.6, 0.42, 16), boss_x(-L / 2 + 0.32, y, zc - 1.0, 0.6, -0.42, 16)]
        zt = zc - 1.9                                                            # tap, on its post
        late.append(along_y(poly([(L / 2 - 0.4, 0.0), (L / 2 + 0.8, 0.0), (L / 2 + 0.8, zt - 0.5), (L / 2 + 1.4, zt + 0.1), (L / 2 + 1.4, zt + 0.5), (L / 2 - 0.4, zt + 0.5)]), y - 0.42, y + 0.42))
        late.append(box([L / 2 + 0.2, y - 0.3, zt + 0.4], [L / 2 + 0.7, y + 0.3, zt + 0.8]) + box([L / 2 + 0.2, y - 0.8, zt + 0.7], [L / 2 + 0.7, y + 0.8, zt + 1.1]))
        m.append(rev_z([(0, 0), (1.7, 0), (1.95, 0.9), (1.65, 0.9), (1.45, 0.35), (0, 0.35)], 40).translate([L / 2 + 1.7, y, 0]))      # drip pan
        m.append(rev_z([(0, 0), (0.8, 0), (0.62, 1.5), (0.95, 1.95), (0.7, 1.95), (0.45, 1.5), (0, 1.5)], 24).translate([L / 2 + 2.0, y, 0.2]))
    m += [box([x - 0.75, -yy - 3.2, 0], [x + 0.75, yy + 3.2, 0.8]) for x in (-3.2, 3.2)]
    return (union(m) - union(cut)) + union(late)


ISLE_L, ISLE_W = 48.0, 13.0


@solid
def pump_island():
    """A concrete pump island: rounded ends, a rolled curb edge with its joints, broomed top, and three raised pads."""
    o = R(-ISLE_L / 2 + 5.2, -ISLE_W / 2 + 5.2, ISLE_L / 2 - 5.2, ISLE_W / 2 - 5.2).offset(5.2, JoinType.Round, circular_segments=96)
    lay = lambda d, z0, z1: ext_z(o.offset(d, JoinType.Round, circular_segments=64) if d else o, z0, z1)
    m = [lay(0, 0, 1.3), lay(-0.12, 1.29, 1.5), lay(-0.3, 1.49, 1.7), lay(-0.6, 1.69, 1.8)]
    cut = [ext_z(o.offset(-1.5, JoinType.Round, circular_segments=64) - o.offset(-1.75, JoinType.Round, circular_segments=64), 1.55, 3)]
    ring = ext_z(o.offset(1, JoinType.Round, circular_segments=64) - o.offset(-1.6, JoinType.Round, circular_segments=64), -1, 3)
    cut += [ring ^ box([x - 0.1, -20, 0.5], [x + 0.1, 20, 3]) for x in (-14.4, 0.0, 14.4)]
    cut += [box([-ISLE_L / 2 + 2.6, y - 0.08, 1.7], [ISLE_L / 2 - 2.6, y + 0.08, 3]) for y in np.arange(-4.4, 4.5, 0.55)]
    pads = [ext_z(rrect(x - 4.4, -4.1, x + 4.4, 4.1, 0.4), 0, 2.3) for x in (-13.5, 13.5)] + [M.cylinder(2.3, 3.9, 3.9, 64)]
    return (union(m) - union(cut)) + union(pads)


@solid
def island_lamp():
    """An island lamp: a fluted iron post on a round foot, a ladder bar, the big opal globe in its collar."""
    z = LAMP_Z
    prof = smooth([(2.3, 1.2), (1.75, 2.6), (1.35, 4.6), (1.2, 6.0)], 6)
    m = [rev_z([(0, 0), (3.7, 0), (3.7, 0.6), (3.2, 0.9), (2.5, 1.2)] + prof + [(1.45, 6.3), (1.45, 6.8), (1.3, 7.1), (1.12, 20.5), (1.4, 21.0), (1.4, 21.6), (1.12, 21.9), (1.12, 23.7), (1.5, 24.4), (2.1, 25.0), (2.1, z), (0, z)], 48)]
    cut = [M.hull_points([(r_ + q, d, zz) for r_, zz in ((1.16, 7.6), (1.0, 20.0)) for q in (0, 1) for d in (-0.13, 0.13)]).rotate([0, 0, 45 * k]) for k in range(8)]
    m += [bolt_z(*polar(3.05, 60 * k), 0.8, 0.28, 0.35) for k in range(6)]
    m.append(M.hull(union([box([-2.4, -0.4, 21.4], [2.4, 0.4, 21.9]), box([-0.9, -0.4, 19.9], [0.9, 0.4, 20.0])])))
    m += [M.sphere(0.5, 12).translate([s * 2.4, 0, 21.65]) for s in (-1, 1)]
    r = 3.0
    ball = [(r * math.cos(t), z + r / S2 + 0.25 + r * math.sin(t)) for t in np.linspace(-math.pi / 4, math.pi / 2, 24)]
    m.append(rev_z([(0, z - 0.02), (r / S2 - 0.25, z - 0.02)] + ball, 64))
    m.append(rev_z([(0, z + 5.0), (0.7, z + 5.0), (0.45, z + 5.7), (0, z + 5.9)], 24))
    return union(m) - union(cut)


SIGN_FOOT = 3.0              # how deep the tall sign's post stands in its block


@solid
def gas_sign():
    """The roadside sign, lying on its back: a bracketed iron post with a round GAS board and a price card under it."""
    z, H = SIGN_Z, 41.0
    b = [R(-1.0, 0, 1.0, H - 12.0), R(-1.5, 0, 1.5, SIGN_FOOT), stroke([(-0.6, H - 13.5), (-2.4, H - 11.0), (-2.6, H - 9)], 0.8), stroke([(0.6, H - 13.5), (2.4, H - 11.0), (2.6, H - 9)], 0.8)]
    disc = circle((0, H - 5.6), 6.3, 96)
    b += [disc, R(-4.6, H - 20.0, 4.6, H - 13.6), circle((0, H + 1.0), 0.9, 24), R(-1.4, SIGN_FOOT + 0.2, 1.4, SIGN_FOOT + 1.2)]
    card = R(-4.6, H - 20.0, 4.6, H - 13.6)
    y = [disc - circle((0, H - 5.6), 5.75, 96), circle((0, H - 5.6), 5.35, 96) - circle((0, H - 5.6), 5.1, 96), text_cs("GAS", 2.8, "grotesque", 0.05, 0.05).translate((0, H - 7.0)),
         card - card.offset(-0.42, JoinType.Miter), text_cs("18¢", 3.2, "grotesque", 0.05, 0.0).translate((0, H - 18.4))]
    y += [R(-0.3, 5.2, 0.3, H - 20.4)]
    return ext_z(cs_union(b), 0, z) + ext_z(cs_union(y), z - 0.02, z + 0.4)


@solid
def sign_block():
    """The concrete block the roadside sign stands in, its corners chamfered."""
    m = [sq([(0, 0), (4.4, 0), (4.4, 2.4), (3.6, 3.2), (0, 3.2)]), sq([(0, 3.1), (2.3, 3.1), (2.1, 3.8), (0, 3.8)])]
    m += [bolt_z(sx * 2.9, sy * 2.9, 3.0, 0.3, 0.4) for sx in (-1, 1) for sy in (-1, 1)]
    return union(m) - box([-1.62, -0.72, 3.8 - SIGN_FOOT], [1.62, 0.72, 9])


def _curb_sign(word, cap):
    """A curb sign on its back: a round board on a short post and a weighted foot."""
    z = SIGN_Z
    c = (0, 14.6)
    disc = circle(c, 4.9, 80)
    b = cs_union([disc, R(-0.75, 0.5, 0.75, 12), poly([(-3.6, 0), (3.6, 0), (3.6, 0.8), (1.6, 2.2), (0.75, 4.2), (-0.75, 4.2), (-1.6, 2.2), (-3.6, 0.8)])])
    y = cs_union([disc - circle(c, 4.45, 80), text_cs(word, cap, "grotesque", 0.05, 0.1).translate((0, 14.6 - cap / 2))])
    foot = M.hull(union([box([-3.6, 0, 0], [3.6, 0.8, 5.6]), box([-1.2, 0, 0], [1.2, 2.4, z + 0.6])]))
    return union([ext_z(b, 0, z), ext_z(y, z - 0.02, z + 0.4), foot])


@solid
def oil_sign():
    """The OIL curb sign."""
    return _curb_sign("OIL", 2.9)


@solid
def tires_sign():
    """The TIRES curb sign."""
    return _curb_sign("TIRES", 1.75)


@solid
def water_cans():
    """Two radiator cans and a wash bucket with its brush, on a slatted duckboard."""
    m = [box([-7.2, -3.0, 0.0], [7.2, 3.0, 0.5])] + [box([-7.2, y - 0.42, 0.45], [7.2, y + 0.42, 0.9]) for y in np.arange(-2.5, 2.6, 1.0)]
    cut = [box([-7.2 - 1, y - 0.08, 0.3], [9, y + 0.08, 2]) for y in np.arange(-2.0, 2.1, 1.0)]
    can = [rev_z([(0, 0), (1.75, 0), (1.75, 0.4), (1.6, 0.55), (1.6, 3.0), (1.75, 3.15), (1.75, 3.45), (1.6, 3.6), (0.95, 4.35), (0.95, 4.8), (0.62, 4.8), (0.62, 4.3), (0, 4.3)], 40)]
    can.append(chain([(1.2, 0, 1.3, 0.55), (2.6, 0, 3.1, 0.42), (3.7, 0, 4.9, 0.36), (4.0, 0, 5.6, 0.36)], 12))
    can.append(along_y(stroke([(-1.4, 1.0), (-2.45, 2.1), (-2.6, 3.4), (-1.9, 4.6), (-0.7, 5.0)], 0.55), -0.28, 0.28) + along_y(R(-1.0, 4.2, -0.62, 5.1), -0.28, 0.28))
    can = union(can)
    m += [can.rotate([0, 0, 25]).translate([-4.6, -0.3, 0.7]), can.rotate([0, 0, -20]).translate([1.0, 0.7, 0.7])]
    pail = rev_z([(0, 0), (1.35, 0), (1.9, 3.3), (1.98, 3.3), (1.98, 3.6), (1.6, 3.6), (1.45, 2.8), (0, 2.8)], 40)
    m.append(pail.translate([5.1, -0.8, 0.7]))
    m.append(M.hull(M.sphere(1.0, 14).scale([1, 0.8, 0.7]).translate([5.2, -0.6, 3.6]) + M.cylinder(0.2, 1.2, 1.2, 16).translate([5.2, -0.6, 3.3])))
    return union(m[:1] + m[1:]) - union(cut) + union([box([-7.2, -3.0, 0.0], [7.2, 3.0, 0.5])])


# ------------------------------------------------------------------ the scene

def _visible(s, x, y, z, rz):
    show_at(s, visible_pump(), "Red", (VP_Z, "Turquoise"), x, y, z, rz)
    show_at(s, pump_top(), "Red", (CROWN_Z, "Ivory White"), x, y, z + VP_Z + 7.6, rz)


def _clock(s, x, y, z):
    show_at(s, clock_pump(), "Mistletoe Green", (FACE_Z, "Ivory White"), x, y + FACE_Z / 2, z, stand=True)
    show_at(s, pump_top(), "Red", (CROWN_Z, "Ivory White"), x, y, z + 19.4)


def scene_station():
    """A crossroads station in about 1932: two pump islands on the concrete, and everything the attendant sells or needs."""
    s = {}
    x0, x1, y0, y1 = -70.0, 70.0, -24.0, 33.0
    slab = box([x0, y0, 0.0], [x1, y1, 1.2]) - union([box([x - 0.12, -99, 0.9], [x + 0.12, 99, 2]) for x in np.arange(x0 + 17.5, x1 - 1, 17.5)] + [box([-99, y - 0.12, 0.9], [99, y + 0.12, 2]) for y in (-5.0, 14.0)])
    F._put(s, "forecourt", slab)
    F._put(s, "street", box([x0 - 8, y0 - 30, 0.0], [x1 + 8, y0 - 0.01, 0.35]))
    F._put(s, "street_line", union([box([x, y0 - 27.6, 0.3], [x + 12, y0 - 26.4, 0.42]) for x in np.arange(x0 - 4, x1, 21.0)]))
    P, T = 1.2, 1.2 + 2.3
    for x in (-31.0, 31.0):
        show_at(s, pump_island(), "Light Gray", None, x, -7.0, P)
        show_at(s, island_lamp(), "Red", (LAMP_Z, "Ivory White"), x, -7.0, T)
    for dx in (-13.5, 13.5):
        _visible(s, -31.0 + dx, -7.0, T, 0)
        _clock(s, 31.0 + dx, -7.0, T)
    show_at(s, air_tower(), "Red", (FACE_Z, "Ivory White"), -58.0, 25.0, P, 0, stand=True)
    show_at(s, oil_rack(), "Dark Blue", (SIGN_Z, "Sunflower Yellow"), -41.0, 27.0, P, stand=True)
    show_at(s, cooler(), "Red", (FACE_Z, "Ivory White"), 13.5, 28.0, P, stand=True)
    show_at(s, tyre_rack(), "Red", (RACK_Z, "Black"), 32.0, 24.0, P, 0)
    show_at(s, lubster(), "Sunflower Yellow", None, -20.0, 25.0, P)
    show_at(s, drum_stand(), "Red", (RACK_Z, "Black"), 56.0, 24.0, P, 0)
    show_at(s, water_cans(), "Silver", None, -8.0, 22.0, P, 8)
    show_at(s, sign_block(), "Light Gray", None, 63.5, 8.0, P)
    show_at(s, gas_sign(), "Dark Blue", (SIGN_Z, "Sunflower Yellow"), 63.5, 8.6, P + 0.8, stand=True)
    show_at(s, oil_sign(), "Dark Blue", (SIGN_Z, "Sunflower Yellow"), -63.0, -15.0, P, stand=True)
    show_at(s, tires_sign(), "Dark Blue", (SIGN_Z, "Sunflower Yellow"), 63.0, -15.0, P, stand=True)
    return s


STANDINS = {"forecourt": ["#A6A199", 0.92, 0.0], "street": ["#4A4A4C", 0.95, 0.0], "street_line": ["#D9D3C0", 0.9, 0.0]}
SCENES = {"station": scene_station}
