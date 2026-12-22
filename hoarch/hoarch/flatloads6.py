"""Flatcar loads: the works batch (LOADS_WORKS.md): machine shop, aviation and shipyard. Made for the 0.2 mm
nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3: every overhang 45 degrees or less (or 0.5 mm or
less, or a short bridge), nothing floating, no sealed pockets, colour changes on the 0.2 mm grid, at most one
per piece. Generic hardware: no maker's, airline, navy or shipyard marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, inch, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5 import wall_tear
from .flatloads5b import _plank_skid, cut_ring, loft, polar
from .flatloads5c import bolt_circle
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


def hand_y(x, y, z, r, sy, knob=True):
    """A handwheel flat against a face at y (looking sy): the rim and hub with four openings, 0.45 proud so
    it prints on a vertical face, and its crank handle."""
    ya, yb = sorted((y - sy * 0.02, y + sy * 0.45))
    m = cyl_y(ya, yb, x, z, r, 40)
    a, b = sorted((y + sy * 0.1, y + sy * 0.6))
    for k in range(4):
        dx, dz = polar(r * 0.56, 45 + 90 * k)
        m = m - cyl_y(a, b, x + dx, z + dz, r * 0.25, 14)
    if knob:
        dx, dz = polar(r * 0.8, 90)
        m = m + cyl_y(*sorted((y, y + sy * 0.85)), x + dx, z + dz, 0.2, 10)
    return m


def under_arch(xa, xb, z0, zt, f, y0, y1):
    """The opening to cut between two legs under a bed: straight sides, 45 degree shoulders f high, a flat top
    short enough to bridge."""
    return along_y(poly([(xa, z0 - 1), (xa, zt - f), (xa + f, zt), (xb - f, zt), (xb, zt - f), (xb, z0 - 1)]), y0, y1)


# ================================================================== 1. machine tools
MT_H = 2.0                   # every machine's skid: brown below, the machine above


@solid
def engine_lathe():
    """A 12 ft geared-head engine lathe on its skid: cabinet leg with louvred doors, two more legs under the
    bed, V ways with the cross girths between them, the headstock with its shift levers and four-jaw chuck
    (blocked up for the trip), the quick-change gearbox, lead screw and feed rod, the carriage with its apron
    handwheels, cross slide, compound and tool post, and the tailstock."""
    h = MT_H
    zb, zt = h + 4.2, h + 7.8                                                    # the bed's underside and its ways
    zs = zt + 4.0                                                                # spindle
    parts, cuts = [_plank_skid(47.0, 13.5, h, plank=2.95)], []
    parts.append(box([-20.5, -3.3, h - 0.01], [-8.4, 3.3, zb + 0.01]))           # cabinet leg
    legs = box([-8.5, -3.0, h - 0.01], [20.5, 3.0, zb + 0.01])
    parts.append(legs - under_arch(-8.45, 3.0, h, zb, 3.2, -9, 9) - under_arch(6.6, 15.4, h, zb, 3.2, -9, 9))
    for xa, xb in ((-20.0, -14.8), (-14.1, -8.9)):                               # cabinet doors, louvred
        parts.append(box([xa, -3.55, h + 0.5], [xb, -3.29, zb - 0.4]))
        for z in np.arange(h + 1.1, h + 2.8, 0.5):
            cuts.append(box([xa + 1.0, -3.7, z], [xb - 1.0, -3.4, z + 0.2]))
        parts.append(bolt_y(xb - 0.5, -3.55, h + 3.1, -1, 0.2))
    bed = poly([(-3.3, zb), (3.3, zb), (3.3, zt - 0.5), (2.75, zt), (2.2, zt - 0.5), (-2.2, zt - 0.5), (-2.75, zt), (-3.3, zt - 0.5)])
    parts.append(along_x(bed, -20.5, 20.5))
    for xa, xb in ((-6.6, -3.8), (-3.2, -0.5), (6.1, 8.5), (9.1, 11.2), (18.0, 20.0)):   # openings between the cross girths
        cuts.append(box([xa, -1.6, zt - 2.0], [xb, 1.6, zt + 0.1]))              # (none under the carriage: it would seal them)
    parts.append(box([-8.0, -3.5, zt - 1.3], [20.0, -3.29, zt - 0.9]))           # rack
    parts += [along_x(wall_tear(-3.3, -1.0, 0.55, zb + 1.75, 0.3, 16), -9.2, 19.2), along_x(wall_tear(-3.3, -1.0, 0.45, zb + 0.85, 0.22, 16), -9.2, 19.2)]
    parts.append(along_x(poly([(-3.2, zb), (-4.2, zb + 0.6), (-4.2, zb + 2.3), (-3.2, zb + 2.3)]), 18.6, 19.7))
    parts.append(along_x(poly([(-3.2, zb - 0.9), (-4.4, zb + 0.3), (-4.4, zt - 0.6), (-3.2, zt - 0.6)]), -19.4, -9.2))   # gearbox
    parts.append(box([-14.4, -4.6, zb + 1.3], [-10.0, -4.39, zb + 2.6]))
    for x in np.arange(-13.9, -10.2, 0.75):
        cuts.append(box([x, -4.8, zb + 1.5], [x + 0.35, -4.5, zb + 2.4]))
    for x in (-18.2, -16.2):
        parts += [cyl_y(-4.8, -4.39, x, zb + 1.7, 0.6, 24), box([x - 0.17, -4.95, zb + 1.7], [x + 0.17, -4.6, zb + 2.9])]
    head = rrect(-3.3, zt - 1.4, 3.3, zt + 7.4, 1.1)                             # headstock
    parts.append(along_x(head, -20.4, -9.8))
    cuts.append(along_x(head - head.offset(-0.2, JoinType.Round, circular_segments=12), -16.2, -16.0))
    parts += [box([-19.2, -2.1, zt + 7.3], [-11.0, 2.1, zt + 7.7]), M.cylinder(0.5, 0.6, 0.6, 20).translate([-18.0, 0, zt + 7.69])]
    for x in (-18.7, -11.5):
        for y in (-1.7, 1.7):
            parts.append(bolt_z(x, y, zt + 7.7, 0.22, 0.2))
    for x, z in ((-18.3, zt + 4.9), (-14.6, zt + 4.9), (-11.4, zt + 4.9), (-14.6, zt + 2.2)):                         # shift levers
        parts += [cyl_y(-3.7, -3.29, x, z, 0.75, 24), box([x - 0.18, -3.85, z - 0.1], [x + 0.18, -3.5, z + 1.6]), cyl_y(-3.95, -3.5, x, z + 1.5, 0.3, 12)]
    parts.append(box([-19.2, -3.5, zt + 0.9], [-16.0, -3.29, zt + 2.9]))         # speed plate
    guard = M.hull(union([along_x(rrect(-2.9, zb + 0.4, 2.9, zt + 6.6, 1.0), -20.41, -20.4), along_x(rrect(-2.6, zb + 1.8, 2.6, zt + 6.3, 0.9), -21.8, -21.79)]))
    parts.append(guard)                                                          # change-gear guard at the end
    rc = 2.8                                                                     # chuck, blocked up off the bed
    chuck = cs_union([circle((0.0, zs), rc, 72), poly([(-1.8, zt - 0.6), (1.8, zt - 0.6), (rc / S2, zs - rc / S2), (-rc / S2, zs - rc / S2)])])
    parts.append(along_x(chuck, -9.81, -7.3))
    for a in (45, 135, 225, 315):
        parts.append(box([-7.31, 0.8, -0.42], [-6.85, 2.6, 0.42]).rotate([a, 0, 0]).translate([0, 0, zs]))
    cuts.append(cyl_x(-8.0, -7.2, 0.0, zs, 0.7, 24))
    sad = poly([(-4.5, zt - 0.1), (-3.3, zt - 0.9), (3.3, zt - 0.9), (4.3, zt + 0.1), (4.3, zt + 0.7), (-4.5, zt + 0.7)])
    parts.append(along_x(sad, 0.0, 5.6))                                         # carriage
    parts.append(along_x(poly([(-3.2, zb + 0.05), (-4.5, zb + 1.35), (-4.5, zt + 0.2), (-3.2, zt + 0.2)]), 0.2, 5.4))   # apron
    parts += [hand_y(1.6, -4.5, zb + 2.5, 1.05, -1), cyl_y(-4.9, -4.49, 4.2, zb + 2.1, 0.45, 16), box([4.05, -5.0, zb + 2.0], [4.35, -4.7, zb + 3.2])]
    parts.append(box([1.3, -3.9, zt + 0.69], [4.3, 3.7, zt + 1.6]))              # cross slide, compound, tool post
    parts.append(hand_y(2.8, -3.9, zt + 1.15, 0.45, -1, knob=False))
    comp = union([M.cylinder(0.35, 1.45, 1.45, 40), box([-1.0, -1.9, 0.34], [1.0, 1.9, 1.3]), box([-0.75, -0.75, 1.29], [0.75, 0.75, 2.5]),
                  box([-0.3, -1.5, 1.7], [0.3, 0.8, 2.1]) ^ box([-9, -1.2, 0], [9, 9, 9]), M.cylinder(0.4, 0.3, 0.3, 6).translate([0, 0, 2.49])])
    parts.append(comp.rotate([0, 0, 28]).translate([2.8, 0.6, zt + 1.59]))
    parts.append(box([11.6, -3.3, zt - 0.9], [17.6, 3.3, zt + 0.9]))             # tailstock
    parts.append(along_x(cs_union([circle((0.0, zs), 1.65, 40), CS.square((4.6, 0.02)).translate((-2.3, zt + 0.88))]).hull(), 12.4, 16.9))
    parts.append(boss_x(12.41, 0.0, zs, 0.75, -1.9, 28))
    wheel = cyl_x(16.88, 17.35, 0.0, zs, 1.6, 40)
    for k in range(4):
        dy, dz = polar(0.95, 45 + 90 * k)
        wheel = wheel - cyl_x(17.0, 17.5, dy, zs + dz, 0.4, 14)
    parts += [wheel, M.cylinder(0.9, 0.25, 0.25, 12).translate([13.6, 0, zs + 1.5]), box([13.45, -0.17, zs + 2.2], [15.4, 0.17, zs + 2.55]) ^ box([13, -1, 0], [14.0, 1, 60])]
    for x in (12.2, 17.0):
        for y in (-2.8, 2.8):
            parts.append(bolt_z(x, y, zt + 0.9, 0.24, 0.3))
    return union(parts) - union(cuts)


@solid
def radial_drill():
    """A radial drill press on its skid, its arm swung in and its head resting on the box table: the slotted
    base, the column with its clamp collars and cap, the arm with its ways and elevating screw, the head with
    its motor, feed wheel, depth dial and levers, the spindle down on a block."""
    h = MT_H
    xc = -7.0
    parts, cuts = [_plank_skid(25.5, 13.5, h, plank=2.85)], []
    parts.append(M.hull(union([box([-11.4, -4.6, h - 0.01], [11.4, 4.6, h + 1.1]), box([-11.1, -4.3, h + 1.1], [11.1, 4.3, h + 1.5])])))
    zb = h + 1.5
    for y in (-2.8, 0.0, 2.8):                                                   # T slots
        cuts.append(box([-2.6, y - 0.22, zb - 0.45], [11.5, y + 0.22, zb + 0.1]))
    parts.append(rev_z([(0.0, zb - 0.1), (3.3, zb - 0.1), (3.3, zb + 0.7), (2.5, zb + 1.5), (2.5, zb + 2.6), (2.05, zb + 3.05), (2.05, zb + 20.6),
                        (1.7, zb + 21.1), (0.0, zb + 21.3)], 64).translate([xc, 0, 0]))              # column
    parts += bolt_circle(xc, 0, zb + 0.7, 2.95, 8, 0.24, 0.3)
    za, zc = zb + 11.2, zb + 16.2                                                # the arm, underside and top
    parts.append(rev_z([(0.0, za - 1.6), (2.05, za - 1.6), (3.0, za - 0.65), (3.0, zc + 0.6), (0.0, zc + 0.6)], 64).translate([xc, 0, 0]))   # its sleeve
    arm = poly([(xc, za - 0.6), (xc + 3.0, za - 0.6), (xc + 5.2, za + 1.4), (8.1, za + 1.4), (8.1, zc - 0.5), (7.6, zc), (xc, zc)])
    parts.append(along_y(arm, -1.3, 1.3))
    for z in (za + 1.7, zc - 0.7):                                               # ways on the arm's face
        parts.append(along_x(poly([(-1.29, z - 0.4), (-1.7, z), (-1.7, z + 0.45), (-1.29, z + 0.45)]), xc + 5.4, 8.1))
    for x in np.arange(xc + 6.0, 6.5, 2.3):
        cuts.append(box([x, 1.05, za + 2.2], [x + 1.6, 1.4, zc - 1.0]))
    parts.append(M.cylinder(21.3 - (zc - zb) - 0.6, 0.42, 0.42, 16).translate([xc + 2.35, 0, zc + 0.5]))   # elevating screw, its cap
    parts.append(M.hull(union([box([xc - 1.2, -1.0, zb + 20.4], [xc + 1.2, 1.0, zb + 20.41]), box([xc - 1.2, -1.0, zb + 21.8], [xc + 3.2, 1.0, zb + 22.4])])))
    parts += [M.cylinder(2.2, 1.15, 1.15, 32).translate([xc + 0.2, 0, zb + 22.39]), M.cylinder(0.3, 1.35, 1.35, 32).translate([xc + 0.2, 0, zb + 23.2])]   # its motor
    xh = 5.4                                                                     # box table, block, spindle, head
    parts.append(box([xh - 3.2, -3.4, zb - 0.01], [xh + 3.2, 3.2, zb + 5.6]))
    for y in (-1.9, 0.0, 1.9):
        cuts.append(box([xh - 4, y - 0.2, zb + 5.2], [xh + 4, y + 0.2, zb + 5.7]))
    for z in (zb + 1.5, zb + 3.7):
        cuts.append(box([xh - 4, -3.5, z], [xh + 4, -3.15, z + 0.4]))
    parts.append(box([xh - 1.5, -3.2, zb + 5.59], [xh + 1.5, -0.2, zb + 7.0]))
    ys = -1.7
    parts.append(rev_z([(0.0, zb + 6.9), (0.45, zb + 6.9), (0.45, zb + 8.0), (0.8, zb + 8.35), (0.8, zb + 9.6), (1.05, zb + 9.85), (1.05, zb + 10.6), (1.5, zb + 11.05),
                        (1.5, zb + 12.0), (0.0, zb + 12.0)], 40).translate([xh, ys, 0]))
    hb = M.hull(union([box([xh - 0.9, -2.6, zb + 10.0], [xh + 0.9, -0.8, zb + 10.01]), box([xh - 2.3, -4.0, zb + 11.9], [xh + 2.3, 1.2, zb + 12.0])]))
    parts += [hb, box([xh - 2.3, -4.0, zb + 11.99], [xh + 2.3, 1.2, za + 1.41]), box([xh - 2.3, -4.0, zb + 11.99], [xh + 2.3, -1.2, zc + 1.6]), box([xh - 1.9, -4.2, zc - 1.6], [xh + 1.9, -3.99, zc + 1.0])]
    parts += [hand_y(xh - 0.9, -4.0, zb + 13.0, 1.15, -1), cyl_y(-4.4, -3.99, xh + 1.3, zb + 12.7, 0.55, 20)]
    parts.append(M.cylinder(3.4, 1.35, 1.35, 40).translate([xh, -2.6, zc + 1.59]))                      # head motor and fan cover
    for z in np.arange(zc + 2.2, zc + 4.3, 0.45):
        cuts.append(cut_ring(1.15, 1.6, z, z + 0.2, 40).translate([xh, -2.6, 0]))
    parts.append(M.cylinder(0.35, 1.5, 1.5, 40).translate([xh, -2.6, zc + 4.98]))
    return union(parts) - union(cuts)


@solid
def shaper():
    """A crank shaper on its skid: the column with its bull-gear cover, speed box and levers, the ram on its
    ways with the stroke scale, the tool head with its feed screw and clapper resting on the vise, the table
    with its T slots on its knee and support, the drive motor behind."""
    h = MT_H
    parts, cuts = [_plank_skid(23.0, 13.5, h, plank=2.9)], []
    zr = h + 11.4                                                                # ram's underside
    parts.append(box([-9.8, -3.6, h - 0.01], [9.6, 3.6, h + 0.9]))               # base
    body = poly([(-2.2, h + 0.8), (8.6, h + 0.8), (8.6, h + 2.0), (8.0, h + 2.8), (8.0, zr - 1.0), (9.2, zr + 0.01), (-3.4, zr + 0.01), (-2.2, zr - 1.2)])
    parts.append(along_y(body, -3.0, 3.0))                                       # column
    parts.append(boss_y(3.6, -2.99, h + 5.6, 2.7, -0.45, 64))                    # bull-gear cover and bolts
    parts += [bolt_y(3.6 + dx, -3.44, h + 5.6 + dz, -1, 0.2) for dx, dz in (polar(2.3, 45 * k) for k in range(8))]
    parts += [boss_y(3.6, -3.43, h + 5.6, 0.8, -0.3, 24)]
    parts.append(box([-1.6, -3.3, h + 1.6], [0.4, -2.99, h + 4.4]))              # speed box and levers
    for z in (h + 2.2, h + 3.4):
        parts += [cyl_y(-3.7, -3.29, -0.6, z, 0.4, 16), box([-0.72, -3.8, z], [-0.48, -3.5, z + 1.0])]
    parts.append(box([1.0, 2.99, h + 1.8], [7.2, 3.3, h + 8.6]))                 # rear cover
    ram = poly([(-1.9, zr - 0.01), (1.9, zr - 0.01), (1.9, zr + 0.5), (2.3, zr + 0.9), (2.3, zr + 1.3), (1.7, zr + 1.3), (1.7, zr + 2.9), (1.3, zr + 3.3), (-1.3, zr + 3.3),
                (-1.7, zr + 2.9), (-1.7, zr + 1.3), (-2.3, zr + 1.3), (-2.3, zr + 0.9), (-1.9, zr + 0.5)])
    parts.append(along_x(ram, -7.4, 9.6))
    cuts.append(box([-3.0, -0.35, zr + 2.7], [6.5, 0.35, zr + 3.4]))             # stroke adjusting slot, its clamp
    parts += [M.cylinder(1.2, 0.55, 0.55, 6).translate([1.0, 0, zr + 2.6]), box([2.4, -0.2, zr + 3.29], [3.2, 0.2, zr + 3.5])]
    xt = -7.9                                                                    # tool head, down on the vise
    zv = h + 8.6                                                                 # top of the vise's jaws
    parts.append(cyl_x(-7.9, -7.35, 0.0, zr + 1.5, 1.7, 48) ^ box([-20, -9, zr], [20, 9, 60]))
    parts.append(box([-9.0, -1.3, zv + 1.4], [-7.38, 1.3, zr + 3.9]))
    parts.append(box([-9.45, -0.85, zv + 1.0], [-8.99, 0.85, zv + 3.4]))
    parts.append(M.hull(union([box([-9.3, -0.45, zv - 0.2], [-8.0, 0.45, zv - 0.19]), box([-9.4, -0.9, zv + 0.99], [-7.6, 0.9, zv + 1.41])])))
    parts += [M.cylinder(1.6, 0.25, 0.25, 12).translate([xt - 0.3, 0, zr + 3.8]), M.cylinder(0.35, 0.95, 0.95, 28).translate([xt - 0.3, 0, zr + 5.0]) -
              union([M.cylinder(2, 0.26, 0.26, 12).translate([xt - 0.3 + dx, dy, zr + 4]) for dx, dy in (polar(0.58, 45 + 90 * k) for k in range(4))])]
    parts.append(M.cylinder(0.71, 0.25, 0.94, 28).translate([xt - 0.3, 0, zr + 4.3]))
    parts.append(box([-9.6, -2.9, h + 3.2], [-4.4, 2.9, h + 7.0]))               # table, on its support, against the knee
    parts.append(M.hull(union([box([-9.0, -1.0, h + 0.8], [-6.6, 1.0, h + 0.81]), box([-9.6, -2.6, h + 3.1], [-5.0, 2.6, h + 3.21])])))
    parts.append(box([-4.5, -3.3, h + 0.8], [-2.1, 3.3, h + 7.6]))               # knee and cross rail
    parts.append(hand_y(-3.3, -3.3, h + 3.4, 0.9, -1))
    for z in (h + 4.0, h + 5.4):
        cuts.append(box([-9.9, -3.0, z], [-4.6, -2.6, z + 0.4]))
    for x in (-8.6, -7.0, -5.4):
        cuts.append(box([x - 0.2, -3, h + 6.6], [x + 0.2, 3, h + 7.1]))
    parts.append(box([-9.3, -1.9, h + 6.99], [-6.0, 1.9, h + 7.8]))              # vise
    parts += [box([-9.3, -1.7, h + 7.79], [-8.0, 1.7, zv]), box([-7.3, -1.7, h + 7.79], [-6.0, 1.7, zv]), box([-8.05, -0.9, h + 7.79], [-7.25, 0.9, zv - 0.15])]
    motor = cs_union([circle((8.3, h + 3.0), 1.7, 48), CS.square((2.6, 2.0)).translate((7.0, h + 0.8))])     # the motor at the back
    parts.append(along_y(motor, -1.9, 1.9))
    return union(parts) - union(cuts)


@solid
def milling_machine():
    """A horizontal knee-type milling machine on its skid: the column with its door and speed dials, the
    overarm and arbor support, the arbor with its collars and a side-milling cutter, the knee on its elevating
    screw, the saddle and the slotted table with handwheels, a vise blocked up under the cutter."""
    h = MT_H
    parts, cuts = [_plank_skid(20.0, 13.5, h, plank=2.85)], []
    parts.append(M.hull(union([box([-7.6, -3.7, h - 0.01], [8.0, 3.7, h + 0.8]), box([-7.3, -3.4, h + 0.8], [7.7, 3.4, h + 1.2])])))
    zo = h + 17.2                                                                # overarm underside
    col = poly([(1.2, h + 1.1), (7.4, h + 1.1), (7.0, h + 3.0), (7.0, zo + 0.6), (6.4, zo + 1.0), (1.2, zo + 1.0)])
    parts.append(along_y(col, -2.7, 2.7))                                        # column
    parts.append(along_x(poly([(-1.5, zo - 0.1), (1.5, zo - 0.1), (1.9, zo + 0.4), (1.9, zo + 1.9), (1.4, zo + 2.4), (-1.4, zo + 2.4), (-1.9, zo + 1.9), (-1.9, zo + 0.4)]), -6.4, 7.2))
    za = h + 13.4                                                                # arbor
    zt = h + 9.4                                                                 # table top
    parts.append(box([2.4, -2.95, h + 2.2], [5.9, -2.69, h + 7.6]))              # door
    parts.append(bolt_y(2.9, -2.95, h + 5.0, -1, 0.2))
    for x, z in ((3.0, h + 10.4), (5.2, h + 10.4), (4.1, h + 13.0)):
        parts += [cyl_y(-3.1, -2.69, x, z, 0.85, 28), box([x - 0.16, -3.25, z - 0.6], [x + 0.16, -2.9, z + 0.7])]
    parts.append(box([1.2, 2.69, h + 3.0], [6.2, 3.0, h + 12.0]))
    for x in np.arange(1.9, 5.8, 0.6):
        cuts.append(box([x, 2.85, h + 4.0], [x + 0.25, 3.1, h + 7.0]))
    parts.append(boss_x(1.21, 0.0, za, 1.35, -0.45, 40))                         # spindle nose
    yoke = cs_union([circle((0.0, za), 1.0, 32), CS.square((2.0, zo + 0.2 - za)).translate((-1.0, za))])
    parts.append(along_x(yoke, -5.9, -4.3))                                      # arbor support
    parts.append(cyl_x(-6.2, 1.3, 0.0, za, 0.5, 24))                             # arbor, collars, cutter
    for x in (-3.9, -3.1, -0.5, 0.2):
        parts.append(along_x(circle((0.0, za), 0.72, 24) ^ CS.square((4.0, 2.0)).translate((-2.0, za)), x, x + 0.45))
    r = 1.9
    teeth = [polar(r if k % 2 == 0 else r - 0.35, 360 * k / 36.0, (0.0, za)) for k in range(36)]
    parts.append(along_x(poly(teeth), -2.4, -1.4))
    parts.append(box([-6.5, -1.5, zt - 0.01], [0.3, 1.5, zt + 0.9]))             # vise, and the blocks under arbor and support
    parts.append(box([-3.0, -1.25, zt + 0.89], [-0.8, 1.25, za - r / S2]) ^ along_x(poly([(-1.3, 0), (1.3, 0), (1.3, 99), (-1.3, 99)]), -9, 9))
    parts.append(box([-6.1, -0.8, zt + 0.89], [-4.1, 0.8, za - 0.6]))
    parts += [box([-5.7, -1.9, zt - 0.01], [-4.3, 1.9, zt + 1.5]), box([-0.7, -1.9, zt - 0.01], [0.3, 1.9, zt + 1.5])]
    parts += [M.cylinder(3.0, 0.95, 0.95, 32).translate([-3.0, 0, h + 1.1]), M.cylinder(1.5, 0.95, 2.4, 40).translate([-3.0, 0, h + 2.95])]   # elevating screw, its boot
    knee = along_y(poly([(1.3, h + 2.0), (1.3, h + 6.9), (-6.6, h + 6.9), (-6.6, h + 5.5), (-4.6, h + 4.4), (-1.4, h + 4.4), (1.0, h + 2.0)]), -2.4, 2.4)
    parts.append(knee)
    parts += [hand_y(-4.9, -2.4, h + 5.75, 0.85, -1), hand_y(-2.4, -2.4, h + 5.75, 0.65, -1)]
    parts.append(box([-6.3, -2.6, h + 6.89], [0.6, 2.6, h + 7.5]))               # saddle
    top = [(-6.0, h + 7.4), (0.2, h + 7.4), (0.2, zt), (-6.0, zt)]
    table = along_y(poly(top), -5.9, 5.9) ^ along_x(poly([(-2.6, h + 7.4), (2.6, h + 7.4), (4.3, h + 8.4), (5.9, h + 8.6), (5.9, zt), (-5.9, zt), (-5.9, h + 8.6), (-4.3, h + 8.4)]), -9, 9)
    parts.append(table)
    for x in (-5.3, -0.55):
        cuts.append(box([x - 0.2, -6.5, zt - 0.4], [x + 0.2, 6.5, zt + 0.05]) - box([-20, -1.95, 0], [20, 1.95, 60]))
    for s in (-1.0, 1.0):
        parts.append(hand_y(-3.0, s * 5.9, zt - 0.4, 0.37, s, knob=False))
    return union(parts) - union(cuts)


def scene_machinetools():
    L = ft(40.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    for m, c, x in ((engine_lathe, "Gray", 27.0), (shaper, "Mistletoe Green", 66.5), (milling_machine, "Gray", 92.0), (radial_drill, "Mistletoe Green", 119.0)):
        _place(s, m(), "Cocoa Brown", (MT_H, c), x, zd)
    return s


# ================================================================== 2. radial aircraft engines
RE_H = 2.4                   # the engine stand: yellow below, the engine above
RE_ZR, RE_ZF = RE_H + 5.0, RE_H + 8.6   # the two rows' centre planes
RE_R = 7.9                   # over the cylinder heads (a 54 in engine)


def _radial_cylinder():
    """One air-cooled cylinder along +x on z = 0: the finned barrel, the finned head, two rocker boxes with
    their caps on the front (up), the pushrod tubes and a spark plug. Fins are parted only above the middle:
    parted underneath, each would start printing in the air."""
    fins = [box([x, -3, -0.55], [x + 0.2, 3, 3]) for x in np.arange(3.35, 5.2, 0.45)]
    barrel = cyl_x(2.7, 5.5, 0.0, 0.0, 1.35, 48)
    barrel = barrel - (union(fins) - cyl_x(0, 9, 0.0, 0.0, 1.0, 40))
    port = lambda w, z0, z1, v, zv: cs_union([rrect(-w, z0, w, z1, 0.5), poly([(-v, zv), (v, zv), (v, zv + 0.1), (-v, zv + 0.1)])]).hull()
    head = along_x(port(1.45, -0.7, 1.6, 0.5, -1.7), 5.4, RE_R - 0.35)           # narrowing underneath to its intake pipe
    fins = [box([x, -3, -0.9], [x + 0.2, 3, 3]) for x in np.arange(5.75, RE_R - 0.6, 0.45)]
    head = head - (union(fins) - along_x(rrect(-1.1, -3.0, 1.1, 1.25, 0.4), 0, 9))
    parts = [barrel, head, along_x(port(1.1, -0.5, 1.2, 0.4, -1.25), RE_R - 0.36, RE_R)]
    for s in (-1.0, 1.0):
        parts.append(box([5.7, s * 0.78 - 0.5, 1.2], [7.4, s * 0.78 + 0.5, 2.15]))
        parts.append(M.cylinder(0.25, 0.42, 0.42, 20).translate([6.55, s * 0.78, 2.14]))
        parts.append(along_x(tear((s * 0.62, 1.55), 0.22, 12), 2.9, 5.8))
    parts.append(M.cylinder(0.8, 0.2, 0.2, 10).translate([5.45, 0, 1.4]))
    return union(parts)


@solid
def radial_engine():
    """An eighteen-cylinder two-row radial aircraft engine standing nose up on its yellow shipping stand: the
    supercharger case with its bolted flange and eighteen intake pipes, two rows of nine finned cylinders with
    their rocker boxes and pushrods, the crankcase, the ignition ring with its leads, two magnetos and the
    governor on the nose, the splined propeller shaft under its thread cap."""
    h = RE_H
    base = box([-8.7, -8.7, 0.0], [8.7, 8.7, h])
    cuts = [box([xf - 1.5, -20, -1], [xf + 1.5, 20, 1.0]) for xf in (-4.4, 4.4)]
    for a in range(4):                                                           # the stand's open corners
        cuts.append(ext_z(poly([(7.9, 7.9), (7.9, 4.6), (4.6, 7.9)]), -1, 9).rotate([0, 0, 90 * a]))
    parts = [base - union(cuts)]
    for a in range(4):                                                           # tie-down lugs on its corners
        lug = box([-0.9, -0.35, h - 0.01], [0.9, 0.35, h + 1.2]) - cyl_y(-2, 2, 0.0, h + 0.7, 0.32, 14)
        parts.append(lug.rotate([0, 0, 45]).translate([8.0, -8.0, 0]).rotate([0, 0, 90 * a]))
    zr, zf = RE_ZR, RE_ZF
    parts.append(rev_z([(0.0, h - 0.01), (5.0, h - 0.01), (5.0, h + 0.6), (4.4, h + 0.6), (4.4, h + 2.1), (4.1, h + 2.4), (3.15, h + 3.3), (3.15, zf + 1.9), (2.75, zf + 2.3),
                        (2.45, zf + 3.2), (1.8, zf + 4.0), (1.15, zf + 4.25), (1.15, zf + 4.75), (0.62, zf + 4.75), (0.62, zf + 7.0), (0.0, zf + 7.0)], 96))   # cases, nose, shaft
    parts += bolt_circle(0, 0, h + 0.6, 4.7, 18, 0.2, 0.25, 10.0)
    cyl = _radial_cylinder()
    for k in range(18):
        a = 20.0 * k
        z = zf if k % 2 else zr
        parts.append(cyl.translate([0, 0, z]).rotate([0, 0, a]))
        d = M.cylinder(0.02, 0.52, 0.52, 20)                                     # its intake pipe, out of the blower and up
        parts.append(M.hull(union([d.translate([4.1, 0, h + 1.2]), d.translate([6.55, 0, h + 3.65])])).rotate([0, 0, a]))
        parts.append(M.cylinder(z - 1.0 - h - 3.64, 0.52, 0.52, 20).translate([6.55, 0, h + 3.64]).rotate([0, 0, a]))
    zi = zf + 1.3                                                                # ignition ring, laid on the front row
    parts.append(rev_z([(3.0, zi - 0.3), (3.75, zi - 0.3), (3.75, zi + 0.2), (3.5, zi + 0.45), (3.0, zi + 0.45)], 72))
    parts += bolt_circle(0, 0, zf + 1.89, 2.95, 18, 0.17, 0.25)                  # crankcase bolts
    for a in (70.0, 250.0):                                                      # magnetos
        m = union([M.cylinder(2.2, 0.75, 0.75, 32).translate([2.35, 0, zf + 1.9]), M.cylinder(0.7, 0.88, 0.88, 32).translate([2.35, 0, zf + 3.4])])
        parts.append(union([m, M.cylinder(0.4, 0.45, 0.45, 6).translate([2.35, 0, zf + 4.09])]).rotate([0, 0, a]))
    gov = union([box([1.4, -0.7, zf + 1.9], [3.0, 0.7, zf + 3.9]), M.cylinder(0.8, 0.5, 0.5, 20).translate([2.3, 0, zf + 3.89])])
    parts.append(gov.rotate([0, 0, 160.0]))                                      # propeller governor
    parts += bolt_circle(0, 0, zf + 4.2, 1.45, 8, 0.16, 0.25)
    splines = [box([0.48, -0.09, zf + 5.0], [0.9, 0.09, zf + 6.3]).rotate([0, 0, 30 * k]) for k in range(12)]
    return union(parts) - union(splines)


PB_H = 1.8                   # pallet tops: brown below


def _prop_blade():
    """A propeller blade lying flat along y, root at y = 0: the round shank, the paddle widest past half way,
    the rounded tip; flat below, cambered above."""
    st = [(2.2, 0.75, 0.75, 1.25), (4.5, 0.95, 0.9, 1.15), (8.0, 1.55, 1.4, 1.0), (13.0, 1.75, 1.65, 0.8), (18.0, 1.6, 1.5, 0.6), (20.6, 1.15, 1.05, 0.5), (21.6, 0.55, 0.5, 0.45)]

    def sec(y, a, b, t):
        pts = [(-a, y, 0.0), (b, y, 0.0), (b, y, 0.22), (b * 0.35, y, t), (-a * 0.45, y, t), (-a, y, 0.3)]
        return pts
    parts = [M.hull_points(sec(*p) + sec(*q)) for p, q in zip(st[:-1], st[1:])]
    root = along_y(tear((0.0, 0.75), 0.75, 24), 0.0, 2.6)
    parts += [root, along_y(tear((0.0, 0.75), 0.95, 24), 0.3, 0.9)]
    return union(parts) ^ box([-9, -1, 0], [9, 30, 9])


@solid
def blade_pallet():
    """Twelve propeller blades for the engines on a pallet, two tiers of six on battens, turned end for end."""
    h = PB_H
    parts = [_plank_skid(25.4, 25.4, h, plank=2.85)]
    b = _prop_blade().translate([0, -10.8, 0])
    for t in range(2):
        z = h - 0.01 + t * 1.75
        for k in range(6):
            m = b if (k + t) % 2 else b.rotate([0, 0, 180])
            parts.append(m.translate([(k - 2.5) * 4.05, 0, z]))
        if t == 0:
            for y in (-8.6, 0.0, 8.6):                                           # battens between the tiers
                parts.append(box([-12.2, y - 0.7, h + 0.55], [12.2, y + 0.7, h + 1.76]))
            for y in (-8.6, 0.0, 8.6):
                for x in (-12.2, 11.4):
                    parts.append(box([x, y - 0.7, h - 0.01], [x + 0.8, y + 0.7, h + 0.6]))
    return union(parts)


def _prop_hub():
    """A three-way propeller hub standing on its back: the barrel, three blade sockets with their clamp rings
    and bolts, the pitch-changing dome."""
    parts = [M.cylinder(3.0, 1.9, 1.9, 48)]
    z = 1.45
    for a in (90, 210, 330):
        sock = [cyl_x(0.0, 3.9, 0.0, z, 1.35, 40), cyl_x(2.5, 3.1, 0.0, z, 1.6, 40) ^ box([-9, -9, z], [9, 9, 9]), box([0.0, -1.0, 0.0], [3.9, 1.0, z])]
        parts.append((union(sock) - cyl_x(3.4, 4.5, 0.0, z, 0.8, 28)).rotate([0, 0, a]))
        for s in (-1.0, 1.0):
            x, y = polar(2.8, a)
            dx, dy = polar(1.25, a + 90 * s)
            parts.append(bolt_z(x + dx, y + dy, z + 0.95, 0.2, 0.3))
    parts.append(rev_z([(0.0, 2.9), (1.6, 2.9), (1.6, 3.4), (1.25, 3.6), (1.25, 5.6), (0.95, 6.4), (0.4, 6.8), (0.0, 6.8)], 48))
    return union(parts)


@solid
def hub_pallet():
    """The propellers' machined parts on a pallet: four hubs with their pitch-changing domes, and four
    spinners nested between them."""
    h = PB_H
    parts = [_plank_skid(21.6, 25.4, h, plank=2.7)]
    hub = _prop_hub()
    for x, y, a in ((-5.2, -7.4, 0), (5.2, -7.4, 180), (-5.2, 4.2, 0), (5.2, 4.2, 180)):
        parts.append(hub.rotate([0, 0, a]).translate([x, y, h - 0.01]))
    cone = rev_z([(0.0, 0.0), (1.9, 0.0), (1.9, 0.5), (1.8, 1.4), (1.45, 2.8), (0.9, 4.0), (0.35, 4.7), (0.0, 4.8)], 56)
    for x, y in ((0.0, -11.0), (0.0, -1.6), (-5.2, 10.4), (5.2, 10.4)):
        parts.append(cone.translate([x, y, h - 0.01]))
    return union(parts)


def scene_radials():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    e = radial_engine()
    for x in (12.0, 31.5, 51.0, 70.5):
        _place(s, e, "Sunflower Yellow", (RE_H, "Titan Gray"), x, zd)
    _place(s, blade_pallet(), "Cocoa Brown", (PB_H, "Black"), 95.0, zd)
    _place(s, hub_pallet(), "Cocoa Brown", (PB_H, "Silver"), 121.5, zd)
    return s


# ================================================================== 3. ship's windlass and deck gear
WL_H = 2.4                   # the windlass's timbers and the pallets: brown below
WL_Z = WL_H + 6.3            # its shaft
WL_ZB = WL_H + 1.0           # its bedplate's top


def _on_block(x0, x1, r, w=0.5):
    """A drum or flange round the windlass shaft from x0 to x1, with a block from the bedplate up to its 45
    degree line, w of its radius wide at the foot."""
    x0, x1 = sorted((x0, x1))
    foot = w * r
    return along_x(cs_union([circle((0.0, WL_Z), r, 96), poly([(-foot, WL_ZB - 0.01), (foot, WL_ZB - 0.01), (r / S2, WL_Z - r / S2), (-r / S2, WL_Z - r / S2)])]), x0, x1)


def _chain(x, r):
    """A length of stud-link chain over a wildcat, up out of one deck pipe and down the other: links a pitch
    apart along the path, turned a quarter turn one from the next."""
    pitch = 1.32
    straight = WL_Z - WL_ZB
    arc = math.pi * r
    n = int(round((2 * straight + arc) / pitch))
    step = (2 * straight + arc) / n
    parts = []
    for k in range(n + 1):
        d = k * step
        if d <= straight:
            y, z, a = -r, WL_ZB + d, 90.0
        elif d >= straight + arc:
            y, z, a = r, WL_Z - (d - straight - arc), 90.0
        else:
            t = (d - straight) / r
            y, z, a = -r * math.cos(t), WL_Z + r * math.sin(t), 90.0 - math.degrees(t)
        plate = cs_union([circle((-0.42, 0.0), 0.62, 20), circle((0.42, 0.0), 0.62, 20)]).hull()
        eyes = cs_union([circle((-0.45, 0.0), 0.22, 10), circle((0.45, 0.0), 0.22, 10)])
        link = ext_z(plate - eyes, -0.25, 0.25) if k % 2 else ext_z(plate, -0.25, 0.25).rotate([90, 0, 0])
        parts.append(link.rotate([0, 0, 90]).rotate([a, 0, 0]).translate([x, y, z]))
    return parts


@solid
def windlass():
    """A ship's anchor windlass on its shipping timbers: the bedplate with its bolts, the gear case with ribs
    and covers, two wildcats with their chain over them and down the deck pipes, brake drums with bands and
    screw-down handwheels, bearing pedestals with bolted caps, a warping head at each end on its block, the
    electric motor behind."""
    h, zb, zs = WL_H, WL_ZB, WL_Z
    parts, cuts = [_plank_skid(54.0, 21.0, h, plank=3.4)], []
    parts.append(M.hull(union([box([-25.6, -7.6, h - 0.01], [25.6, 9.4, h + 0.6]), box([-25.2, -7.2, h + 0.6], [25.2, 9.0, zb])])))   # bedplate
    for x in np.arange(-24.0, 24.1, 4.8):
        for y in (-6.5, 8.3):
            parts.append(bolt_z(x, y, zb, 0.36, 0.35))
    parts.append(cyl_x(-24.2, 24.2, 0.0, zs, 1.0, 40))                           # main shaft
    case = cs_union([circle((0.0, zs), 5.7, 128), CS.square((10.4, zs - zb + 0.01)).translate((-5.2, zb - 0.01))])        # gear case
    parts += [along_x(case, -3.0, 3.0), along_x(case.offset(0.4, JoinType.Round, circular_segments=64) ^ CS.square((40.0, 60.0)).translate((-20.0, zb)), -0.4, 0.4)]
    for a in range(5, 180, 17):                                                  # its joint bolts
        y, dz = polar(6.0, a)
        for d in (-1.0, 1.0):
            parts.append(bolt_x(d * 0.4, y, zs + dz, d, 0.2))
    parts.append(box([-1.5, -6.15, zb + 0.8], [1.5, -5.19, zb + 3.6]) ^ along_x(poly([(-5.1, zb), (-6.15, zb + 1.1), (-6.15, zb + 9), (-5.1, zb + 9)]), -9, 9))
    for s in (-1.0, 1.0):
        def at(a, b):
            return sorted((s * a, s * b))
        parts.append(boss_x(s * 2.99, 0.0, zs, 2.3, s * 0.8, 48))                # shaft gland
        for k in range(8):
            y, dz = polar(1.9, 45 * k + 22.5)
            parts.append(bolt_x(s * 3.79, y, zs + dz, s, 0.22))
        parts += [_on_block(s * 4.7, s * 6.9, 4.0), _on_block(s * 4.5, s * 4.95, 4.35), _on_block(s * 6.65, s * 7.1, 4.35)]           # brake drum
        band = (circle((0.0, zs), 4.35, 96) - circle((0.0, zs), 3.9, 96)) ^ CS.square((40.0, 40.0)).translate((-20.0, zs - 1.0))
        parts.append(along_x(band, *at(5.2, 6.4)))
        wc = 9.7                                                                 # wildcat: two flanges, the pocketed waist
        parts += [_on_block(s * 7.7, s * 8.3, 4.2), _on_block(s * 11.1, s * 11.7, 4.2), _on_block(s * 8.2, s * 11.2, 2.35, 0.7)]
        parts.append(M.hull(union([cyl_x(*at(8.29, 8.3), 0.0, zs, 3.9, 64), cyl_x(*at(8.95, 8.96), 0.0, zs, 2.4, 64)])) ^ box([-99, -20, zs - 1.2], [99, 20, 99]))
        parts.append(M.hull(union([cyl_x(*at(11.1, 11.11), 0.0, zs, 3.9, 64), cyl_x(*at(10.44, 10.45), 0.0, zs, 2.4, 64)])) ^ box([-99, -20, zs - 1.2], [99, 20, 99]))
        parts += _chain(s * wc, 3.0)
        for y in (-3.0, 3.0):                                                    # deck pipes
            parts.append(rev_z([(0.0, zb - 0.01), (1.5, zb - 0.01), (1.5, zb + 0.4), (1.15, zb + 0.75), (0.0, zb + 0.75)], 40).translate([s * wc, y, 0]))
        ped = poly([(-4.4, zb - 0.01), (4.4, zb - 0.01), (4.4, zb + 0.7), (2.2, zs - 0.4), (2.2, zs + 1.0), (1.2, zs + 2.1), (-1.2, zs + 2.1), (-2.2, zs + 1.0), (-2.2, zs - 0.4), (-4.4, zb + 0.7)])
        parts.append(along_x(ped, *at(13.0, 15.4)))                              # bearing pedestal, its cap and web
        cuts.append(along_x(poly([(-2.6, zb + 0.9), (2.6, zb + 0.9), (1.3, zs - 1.7), (-1.3, zs - 1.7)]), *at(15.1, 15.6)))
        cuts.append(box([min(s * 12.9, s * 15.5), -2.5, zs], [max(s * 12.9, s * 15.5), -2.05, zs + 0.18]))
        for y in (-1.75, 1.75):
            parts.append(bolt_z(s * 14.2, y, zs + 1.45, 0.4, 0.55))
        parts += [_on_block(s * 16.6, s * 17.3, 3.2), _on_block(s * 17.2, s * 23.4, 1.9, 0.75), _on_block(s * 23.3, s * 24.0, 2.9)]   # warping head
        for xa, xb, ra in ((17.29, 18.5, 3.1), (23.31, 22.2, 2.8)):              # its flares, above the blocks
            parts.append(M.hull(union([cyl_x(*at(xa, xa + 0.01), 0.0, zs, ra, 64), cyl_x(*at(xb, xb + 0.01), 0.0, zs, 1.9, 64)])) ^ box([-99, -20, zs - 1.0], [99, 20, 99]))
        xw = s * 5.8                                                             # brake screw and handwheel
        parts.append(M.hull(union([box([xw - 0.7, -6.3, zb - 0.01], [xw + 0.7, -4.3, zb + 0.6]), box([xw - 0.45, -5.9, zb + 1.4], [xw + 0.45, -4.6, zb + 1.5])])))
        parts.append(rev_z([(0.0, zb + 1.4), (0.42, zb + 1.4), (0.42, zb + 9.0), (1.75, zb + 10.33), (1.75, zb + 10.7), (0.0, zb + 10.7)], 40).translate([xw, -5.3, 0]))
        for k in range(4):
            dx, dy = polar(1.05, 45 + 90 * k)
            cuts.append(M.cylinder(4, 0.42, 0.42, 16).translate([xw + dx, -5.3 + dy, zb + 9.0]))
        parts.append(box([xw - 0.45, -5.6, zs - 0.2], [xw + 0.45, -3.6, zs + 0.7]) ^ along_x(poly([(-5.72, zs + 0.2), (-5.3, zs - 0.2), (-3.6, zs - 0.2), (-3.6, zs + 0.7), (-5.72, zs + 0.7)]), -99, 99))
    ym, zm = 6.6, zb + 2.35                                                      # motor behind the gear case
    mot = cs_union([circle((ym, zm), 2.25, 64), CS.square((3.6, zm - zb)).translate((ym - 1.8, zb - 0.01))])
    parts.append(along_x(mot, 3.4, 12.6))
    parts.append(along_x(cs_union([circle((ym, zm), 1.5, 40), CS.square((2.4, zm - zb)).translate((ym - 1.2, zb - 0.01))]), -3.2, 3.5))
    for k in range(1, 12):
        parts.append(box([4.6, 2.1, -0.15], [11.4, 2.6, 0.15]).rotate([15 * k, 0, 0]).translate([0, ym, zm]))
    parts += [box([6.4, ym - 1.1, zm + 1.9], [9.4, ym + 1.1, zm + 3.3]), boss_x(12.59, ym, zm, 1.7, 0.4, 40)]
    return union(parts) - union(cuts)


def _capstan():
    prof = [(0.0, 0.0), (4.6, 0.0), (4.6, 0.7), (3.9, 1.0), (3.6, 1.6), (2.9, 2.6), (2.35, 3.9), (2.25, 5.0), (2.45, 6.2), (2.95, 7.1), (3.7, 7.85), (3.7, 9.6),
            (3.3, 10.0), (1.5, 10.0), (1.5, 10.4), (1.1, 10.8), (0.0, 10.8)]
    edge = [(3.5, 1.7), (2.85, 3.6), (2.75, 5.2), (3.6, 7.8)]                    # a whelp's outer edge (r, z)
    whelp = union([M.hull_points([(r, w, z) for w in (-0.38, 0.38) for r, z in (a, b, (1.5, a[1]), (1.5, b[1]))]) for a, b in zip(edge[:-1], edge[1:])])
    parts, holes = [rev_z(prof, 96)], []
    for k in range(8):
        parts.append(whelp.rotate([0, 0, 45 * k]))
        x, y = polar(4.25, 45 * k + 22.5)
        parts.append(bolt_z(x, y, 0.85, 0.28, 0.3))
        holes.append(box([2.6, -0.4, 8.3], [4.2, 0.4, 9.1]).rotate([0, 0, 45 * k + 22.5]))
    return union(parts) - union(holes)


@solid
def capstan_pallet():
    """Two ship's capstans standing on a pallet: the bolted base ring, the waisted barrel with its eight
    whelps, the drumhead with its bar holes and cap."""
    c = _capstan()
    return union([_plank_skid(14.0, 25.4, WL_H, plank=2.8)] + [c.translate([0, y, WL_H - 0.01]) for y in (-6.0, 6.0)])


def _bitts():
    """A pair of mooring bitts on their base, along x: two capped posts and the cross bar."""
    parts = [M.hull(union([box([-6.0, -2.4, 0.0], [6.0, 2.4, 0.5]), box([-5.6, -2.0, 0.5], [5.6, 2.0, 0.85])]))]
    for x in (-3.2, 3.2):
        parts.append(rev_z([(0.0, 0.8), (1.95, 0.8), (1.6, 1.15), (1.6, 6.2), (2.05, 6.65), (2.05, 7.1), (1.6, 7.45), (0.0, 7.45)], 56).translate([x, 0, 0]))
    parts.append(along_x(tear((0.0, 4.3), 0.5, 20), -5.6, 5.6))
    parts += [bolt_z(x, y, 0.7, 0.3, 0.35) for x in (-5.3, 0.0, 5.3) for y in (-1.6, 1.6)]
    return union(parts)


def _fairlead():
    """A roller fairlead along x: two spool rollers on their base between end horns, the top plate."""
    parts = [box([-4.6, -1.8, 0.0], [4.6, 1.8, 0.7]), box([-3.6, -1.5, 4.2], [3.6, 1.5, 4.8])]
    for x in (-1.75, 1.75):
        parts.append(rev_z([(0.0, 0.6), (1.6, 0.6), (1.6, 1.0), (1.15, 1.5), (1.15, 3.2), (1.6, 3.7), (1.6, 4.3), (0.0, 4.3)], 40).translate([x, 0, 0]))
        parts.append(M.cylinder(0.4, 0.6, 0.6, 6).translate([x, 0, 4.79]))
    for s in (-1.0, 1.0):
        parts.append(along_y(poly([(s * 3.5, 0.0), (s * 4.6, 0.0), (s * 4.6, 3.0), (s * 4.0, 4.8), (s * 3.5, 4.8)]), -1.0, 1.0))
    return union(parts)


def _chock():
    """A closed mooring chock standing along x: the rounded ring with its lip on both faces."""
    ring = rrect(-4.2, 0.0, 4.2, 5.4, 1.8) - rrect(-2.5, 1.4, 2.5, 4.0, 1.2)
    lip = rrect(-3.1, 0.9, 3.1, 4.6, 1.5) - rrect(-2.5, 1.4, 2.5, 4.0, 1.2)
    return union([along_y(ring, -0.9, 0.9), along_y(lip, -1.3, 1.3), box([-4.6, -1.5, 0.0], [4.6, 1.5, 0.5])])


def _cleat():
    return along_y(poly([(-1.3, 0.0), (1.3, 0.0), (1.0, 0.7), (1.0, 1.0), (2.6, 2.6), (2.6, 3.0), (-2.6, 3.0), (-2.6, 2.6), (-1.0, 1.0), (-1.0, 0.7)]), -0.5, 0.5)


@solid
def mooring_pallet():
    """The ship's mooring gear on a pallet: four pairs of bitts, two roller fairleads, two closed chocks and
    three horn cleats."""
    h = WL_H
    parts = [_plank_skid(26.0, 25.4, h, plank=2.9)]

    def put(m, x, y, a=90.0):
        parts.append(m.rotate([0, 0, a]).translate([x, y, h - 0.01]))
    for x in (-10.0, -4.4):
        for y in (-6.35, 6.35):
            put(_bitts(), x, y)
    for y in (-7.6, 2.6):
        put(_fairlead(), 1.0, y)
    for y in (-7.4, 2.9):
        put(_chock(), 6.0, y)
    for y in (-8.6, -2.0, 4.6):
        put(_cleat(), 10.4, y)
    return union(parts)


def scene_windlass():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, windlass(), "Cocoa Brown", (WL_H, "Gray"), 32.0, zd)
    for x in (68.5, 84.5):
        _place(s, capstan_pallet(), "Cocoa Brown", (WL_H, "Gray"), x, zd)
    _place(s, mooring_pallet(), "Cocoa Brown", (WL_H, "Black"), 111.0, zd)
    return s


SCENES = {"machinetools": scene_machinetools, "radials": scene_radials, "windlass": scene_windlass}
