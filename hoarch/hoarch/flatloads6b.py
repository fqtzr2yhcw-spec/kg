"""Flatcar loads: the works batch, continued (LOADS_WORKS.md): the machine shop. Made for the 0.2 mm nozzle at
0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, inch, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, cut_ring, gear_cs, loft, polar
from .flatloads5c import bolt_circle
from .flatloads6 import hand_y, under_arch
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


def blocked(x0, x1, r, y, z, zb, w=0.5):
    """A round thing along x at (y, z), on a block from zb up to its 45 degree line; the block's foot is w of
    the radius either side."""
    x0, x1 = sorted((x0, x1))
    foot = poly([(y - w * r, zb), (y + w * r, zb), (y + r / S2, z - r / S2), (y - r / S2, z - r / S2)])
    return along_x(cs_union([circle((y, z), r, 128), foot]), x0, x1)


# ================================================================== 2. locomotive wheel lathe
LW_H = 2.4                   # skids and pallets: brown below
LW_WR = inch(20)             # the 40 in wheels in it


@solid
def wheel_lathe():
    """A double-headed locomotive wheel lathe on its skid with a wheelset between its faceplates: the bed with
    its T slots, two geared headstocks with their guards, control panels and motors, slotted faceplates with
    their drivers against the wheels, the wheelset blocked up off the bed, two tool rests at the treads."""
    h = LW_H
    zb = h + 3.0                                                                 # bed top
    z = zb + 8.2                                                                 # centres
    parts, cuts = [_plank_skid(62.0, 21.0, h, plank=3.1)], []
    parts.append(box([-29.0, -9.8, h - 0.01], [29.0, 7.6, zb]))
    for y in (-8.7, -7.0):
        cuts.append(box([-30.0, y - 0.22, zb - 0.45], [30.0, y + 0.22, zb + 0.05]))
    for x in np.arange(-27.4, 26.0, 6.9):                                        # panels along the bed's front
        cuts.append(box([x, -10.0, h + 0.7], [x + 5.7, -9.45, zb - 0.7]))
    parts.append(cyl_x(-13.0, 13.0, 0.0, z, 1.05, 48))                           # the wheelset's axle, its block
    parts.append(along_x(poly([(-1.6, zb - 0.01), (1.6, zb - 0.01), (0.75, z - 0.6), (-0.75, z - 0.6)]), -1.5, 1.5))
    for s in (-1.0, 1.0):
        def at(a, b):
            return sorted((s * a, s * b))
        xi, xo = inch(53) / 2, inch(53) / 2 + 1.6
        parts += [blocked(s * xi, s * xo, LW_WR, 0.0, z, zb - 0.01), blocked(s * xi, s * (xi + 0.38), LW_WR + 0.35, 0.0, z, zb - 0.01)]
        ring = lambda a, b: cyl_x(*at(a, b), 0.0, z, LW_WR - 0.8, 96) - cyl_x(-99, 99, 0.0, z, 1.9, 48)
        cuts += [ring(xo - 0.25, xo + 0.05), ring(xi - 0.05, xi + 0.25)]
        parts += [cyl_x(*at(xi - 0.6, 12.4), 0.0, z, 1.6, 40)]                   # hub and the lathe's centre
        parts.append(blocked(s * 12.2, s * 13.7, 7.6, 0.0, z, zb - 0.01))        # faceplate, slots, drivers
        for k in range(8):
            slot = box([-0.45, 2.6, -0.3], [0.45, 7.9, 0.3]).rotate([45 * k + 22.5, 0, 0])
            cuts.append(slot.translate([s * 12.2, 0, z]) - box([-99, -99, 0], [99, 99, z - 5.3]))
            y, dz = polar(6.6, 45 * k)
            if dz > -4.0:
                parts.append(bolt_x(s * 12.2, y, z + dz, -s, 0.3))
        for k in range(4):
            drv = box([min(s * (xo - 0.1), s * 12.3), -0.65, 3.9], [max(s * (xo - 0.1), s * 12.3), 0.65, 5.2])
            parts.append(drv.rotate([90 * k + 45, 0, 0]).translate([0, 0, z]))
        tomb = cs_union([circle((0.0, z), 8.2, 128), CS.square((16.4, z - zb + 0.01)).translate((-8.2, zb - 0.01))]) ^ CS.square((15.6, 99.0)).translate((-7.6, 0.0))
        parts.append(along_x(tomb, *at(13.69, 15.4)))                            # gear guard
        body = cs_union([circle((0.0, z - 0.6), 6.4, 96), CS.square((13.2, 0.1)).translate((-6.6, zb - 0.01))]).hull()
        parts.append(along_x(body, *at(15.39, 27.4)))                            # headstock
        parts.append(along_x(body.offset(-0.6), *at(27.39, 28.2)))
        for a in range(15, 180, 25):
            y, dz = polar(7.6, a)
            if abs(y) < 7.2:
                parts.append(bolt_x(s * 15.4, y, z + dz, s, 0.26))
        parts.append(along_x(poly([(-6.3, zb + 1.2), (-7.3, zb + 2.2), (-7.3, zb + 7.4), (-6.3, zb + 7.4)]), *at(17.6, 25.0)))                        # panel
        for x, dz, r in ((19.0, 5.8, 0.75), (21.3, 5.8, 0.75), (23.6, 5.8, 0.75), (19.0, 3.6, 0.5), (20.6, 3.6, 0.5)):
            parts.append(cyl_y(-7.7, -7.29, s * x, zb + dz, r, 24))
        parts.append(hand_y(s * 23.2, -7.3, zb + 3.7, 1.0, -1))
        zm = z + 7.8                                                             # motor on top
        parts.append(along_x(cs_union([circle((1.0, zm), 2.1, 48), CS.square((3.8, 2.6)).translate((-0.9, zm - 2.6))]), *at(17.2, 24.8)))
        for k in range(1, 12):
            parts.append(box([s * 21.0 - 2.7, 1.95, -0.15], [s * 21.0 + 2.7, 2.45, 0.15]).rotate([15 * k, 0, 0]).translate([0, 1.0, zm]))
        x = s * 8.5                                                              # tool rest: base, column, cross slide, post, tool
        parts += [box([x - 3.0, -9.7, zb - 0.01], [x + 3.0, -6.3, zb + 1.0]), box([x - 2.2, -9.5, zb + 0.99], [x + 2.2, -6.7, z - 2.0]),
                  box([x - 1.7, -9.7, z - 2.01], [x + 1.7, -6.5, z - 1.1]), box([x - 1.0, -8.9, z - 1.11], [x + 1.0, -6.9, z + 0.7]),
                  box([x - 0.35, -7.0, z - 0.25], [x + 0.35, -LW_WR + 0.1, z + 0.25])]
        parts += [bolt_z(x + dx, -7.9, z + 0.7, 0.25, 0.35) for dx in (-0.55, 0.55)]
        parts.append(hand_y(x, -9.5, zb + 3.6, 1.05, -1))
        cuts += [box([x - 1.6, -9.6, zb + zz], [x + 1.6, -9.3, zb + zz + 0.3]) for zz in (1.4, 5.3)]
    return union(parts) - union(cuts)


def _chuck(r, h):
    """A four-jaw chuck lying on its back: the body with its rim, four stepped jaws in their slots, the
    adjusting screws' squares, the bore."""
    parts = [rev_z([(0.0, 0.0), (r - 0.4, 0.0), (r, 0.4), (r, h), (0.0, h)], 96)]
    cuts = [M.cylinder(h, 1.2, 1.2, 40).translate([0, 0, 0.5]), cut_ring(r * 0.62, r * 0.62 + 0.18, h - 0.15, h + 0.1, 72)]
    for k in range(4):
        jaw = union([box([1.6, -0.75, h - 0.01], [r - 0.3, 0.75, h + 0.7]), box([1.6, -0.75, h + 0.69], [r - 1.7, 0.75, h + 1.4])])
        parts.append(jaw.rotate([0, 0, 90 * k]))
        cuts.append(box([r - 0.35, -0.3, h * 0.45], [r + 1, 0.3, h * 0.45 + 0.6]).rotate([0, 0, 90 * k]))
        x, y = polar(r * 0.8, 90 * k + 45)
        cuts.append(M.cylinder(1, 0.3, 0.3, 16).translate([x, y, h - 0.35]))
    return union(parts) - union(cuts)


@solid
def chuck_pallet():
    """The lathe's fittings on a pallet: a big and a small four-jaw chuck, a slotted faceplate, a stack of
    driver dogs and a row of boring bars."""
    h = LW_H
    parts = [_plank_skid(25.0, 24.0, h, plank=2.8)]
    parts += [_chuck(5.6, 2.4).translate([-6.0, -5.6, h - 0.01]), _chuck(4.2, 2.0).translate([6.2, -6.8, h - 0.01])]
    fp = rev_z([(0.0, 0.0), (4.9, 0.0), (4.9, 1.1), (4.6, 1.3), (0.0, 1.3)], 96)
    slots = [box([1.7, -0.3, 0.8], [4.2, 0.3, 2]).rotate([0, 0, 60 * k]) for k in range(6)]
    parts.append((fp - union(slots) - M.cylinder(3, 0.9, 0.9, 32).translate([0, 0, 0.4])).translate([-6.0, 6.2, h - 0.01]))
    for k in range(3):
        for j in range(2):
            parts.append(union([box([-0.9, -1.4, 0], [0.9, 1.4, 1.1]), box([-0.9, -1.4, 1.09], [0.9, 0.0, 2.0])]).translate([1.6 + 2.5 * k, 1.6 + 3.4 * j, h - 0.01]))
    for k in range(3):                                                           # boring bars, lying on their flats
        bar = along_x(cs_union([circle((0.0, 0.45), 0.55, 24), CS.square((0.8, 0.45)).translate((-0.4, 0.0))]) ^ CS.square((9.0, 9.0)).translate((-4.5, 0.0)), 0.0, 10.0)
        parts.append(union([bar, box([9.0, -0.3, 0.0], [10.4, 0.3, 1.2])]).translate([1.0, 8.4 + 1.35 * k, h - 0.01]))
    return union(parts)


@solid
def wheelset_skid():
    """Two turned 40 in wheelsets on a skid, their treads bedded in it, a block under each axle and journal."""
    h = LW_H
    z = h + LW_WR / S2
    parts = [_plank_skid(27.0, 25.4, h, plank=3.0)]
    steel, cuts = [], []
    for x in (-6.7, 6.7):
        steel.append(cyl_y(-12.0, 12.0, x, z, 0.95, 40))
        for y, w, r in ((0.0, 1.5, 0.95), (-11.2, 0.6, 0.95), (11.2, 0.6, 0.95)):
            steel.append(along_y(poly([(x - 1.5, h - 0.01), (x + 1.5, h - 0.01), (x + r / S2, z - r / S2), (x - r / S2, z - r / S2)]), y - w, y + w))
        for s in (-1.0, 1.0):
            xi, xo = inch(53) / 2, inch(53) / 2 + 1.6
            steel += [cyl_y(*sorted((s * xi, s * xo)), x, z, LW_WR, 128), cyl_y(*sorted((s * xi, s * (xi + 0.38))), x, z, LW_WR + 0.35, 128), cyl_y(*sorted((s * (xi - 0.5), s * 9.9)), x, z, 1.7, 40)]
            for a, b in ((xo - 0.25, xo + 0.05), (xi - 0.05, xi + 0.25)):
                cuts.append(cyl_y(*sorted((s * a, s * b)), x, z, LW_WR - 0.8, 96) - cyl_y(-99, 99, x, z, 1.9, 48))
    body = (union(steel) - union(cuts)) ^ box([-50, -50, h - 0.3], [50, 50, 50])
    return union(parts + [body])


def scene_wheellathe():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, wheel_lathe(), "Cocoa Brown", (LW_H, "Mistletoe Green"), 36.0, zd)
    _place(s, wheelset_skid(), "Cocoa Brown", (LW_H, "Silver"), 85.0, zd)
    _place(s, chuck_pallet(), "Cocoa Brown", (LW_H, "Gray"), 116.5, zd)
    return s


# ================================================================== 3. forging hammer and press
FH_H = 2.4


@solid
def steam_hammer():
    """A double-frame steam forging hammer on its skid: the two cast legs with their flanged edges meeting under
    the cylinder, the anvil block and dies, the ram down on them between its guides, the lagged cylinder with its
    bolted head, the steam chest with its valve rod and pipe, the working lever."""
    h = FH_H
    parts, cuts = [_plank_skid(27.0, 15.0, h, plank=3.0)], []
    out = [(-12.0, h - 0.01), (-12.0, h + 1.2), (-10.8, h + 1.8), (-9.4, h + 9.0), (-7.4, h + 15.6), (-4.8, h + 20.2), (-4.8, h + 21.6)]
    inn = [(2.2, h + 21.6), (2.2, h + 16.8), (6.0, h + 13.0), (6.9, h + 6.0), (7.2, h - 0.01)]
    leg = poly(out + [(-x, z) for x, z in inn])
    arch = cs_union([leg, leg.mirror((1.0, 0.0)), CS.square((9.6, 2.2)).translate((-4.8, h + 19.5))])
    parts.append(along_y(arch, -3.0, 3.0))
    inset = arch.offset(-0.75)
    web = inset - CS.square((99.0, 1.6)).translate((-50.0, h - 0.1)) - CS.square((11.0, 9.0)).translate((-5.5, h + 14.6))
    for s in (-1.0, 1.0):                                                        # the legs' sunk webs between their flanges
        cuts.append(along_y(web, *sorted((s * 2.5, s * 3.2))))
        for x in (-11.2, -8.0, 8.0, 11.2):
            parts += [box([x - 0.9, min(s * 2.9, s * 4.6), h - 0.01], [x + 0.9, max(s * 2.9, s * 4.6), h + 0.7]), bolt_z(x, s * 3.9, h + 0.7, 0.4, 0.5)]
    parts.append(M.hull(union([box([-4.2, -4.2, h - 0.01], [4.2, 4.2, h + 3.6]), box([-3.2, -3.2, h + 3.6], [3.2, 3.2, h + 5.0])])))   # anvil
    zd = h + 6.2                                                                 # where the dies meet
    parts += [box([-2.1, -2.4, h + 4.99], [2.1, 2.4, zd - 0.1]), box([-1.8, -2.1, zd - 0.11], [1.8, 2.1, zd + 0.01]), box([-2.1, -2.4, zd], [2.1, 2.4, zd + 1.2])]
    parts.append(box([-1.9, -2.2, zd + 1.19], [1.9, 2.2, h + 17.0]))
    cuts += [box([-9, s * 2.2 - 0.2, zd + 1.6], [9, s * 2.2 + 0.2, zd + 1.9]) ^ box([-2.0, -9, 0], [2.0, 9, 99]) for s in (-1.0, 1.0)]
    parts.append(M.cylinder(6.0, 0.8, 0.8, 24).translate([0, 0, h + 16.5]))      # piston rod
    zc = h + 21.5                                                                # cylinder
    parts.append(rev_z([(0.0, zc - 0.01), (4.3, zc - 0.01), (4.3, zc + 0.9), (3.2, zc + 0.9), (3.2, zc + 9.4), (3.45, zc + 9.65), (3.9, zc + 9.65), (3.9, zc + 10.5),
                        (3.0, zc + 10.5), (2.4, zc + 11.2), (0.0, zc + 11.2)], 96) ^ box([-9, -9, 0], [9, 9, 99]))
    parts.append(M.hull(union([box([-4.7, -2.9, zc - 1.4], [4.7, 2.9, zc - 1.39]), M.cylinder(0.01, 4.3, 4.3, 96).translate([0, 0, zc])])))
    parts += bolt_circle(0, 0, zc + 0.9, 3.8, 14, 0.26, 0.3) + bolt_circle(0, 0, zc + 10.5, 3.45, 14, 0.24, 0.3)
    for z in (zc + 2.6, zc + 5.2, zc + 7.8):
        parts.append(M.cylinder(0.4, 3.4, 3.4, 96).translate([0, 0, z]))
    chest = M.hull(union([box([-1.6, -5.4, zc + 3.4], [1.6, -2.4, zc + 8.4]), box([-1.6, -2.5, zc + 0.6], [1.6, -2.4, zc + 0.61])]))    # steam chest
    parts += [chest, box([-1.9, -5.7, zc + 4.0], [1.9, -5.39, zc + 8.0])]
    parts += [bolt_y(x, -5.7, z, -1, 0.2) for x in (-1.5, 0.0, 1.5) for z in (zc + 4.4, zc + 7.6)] + [bolt_y(x, -5.7, zc + 6.0, -1, 0.2) for x in (-1.5, 1.5)]
    parts += [M.cylinder(2.4, 0.75, 0.75, 24).translate([0, -3.9, zc + 8.3]), M.cylinder(0.4, 1.15, 1.15, 24).translate([0, -3.9, zc + 10.3])]
    parts += bolt_circle(0, -3.9, zc + 10.7, 0.9, 6, 0.16, 0.2)
    parts.append(box([7.0, -3.35, h + 7.4], [7.6, -2.9, h + 12.6]))              # working lever on the leg, its quadrant
    parts.append(boss_y(7.3, -2.99, h + 9.0, 0.8, -0.45, 24))
    return union(parts) - union(cuts)


@solid
def punch_press():
    """A gap-frame power press on its skid: the C-shaped frame with its openings, the bolster with its die set,
    the slide down on the dies in its gibs, the crankshaft bearing caps on top, the flywheel in its guard with
    the belt cover, the motor on its bracket behind, the treadle and palm buttons."""
    h = FH_H
    parts, cuts = [_plank_skid(17.5, 17.0, h, plank=2.9)], []
    side = poly([(-6.6, h - 0.01), (6.0, h - 0.01), (6.0, h + 1.2), (5.2, h + 2.0), (5.2, h + 19.0), (3.6, h + 21.6), (-3.8, h + 21.6), (-5.4, h + 20.0), (-5.4, h + 14.6), (-2.6, h + 12.0),
                 (-0.6, h + 12.0), (-0.6, h + 9.4), (-5.6, h + 9.4), (-5.6, h + 1.9), (-6.6, h + 1.2)])   # (y, z), the gap facing -y
    parts.append(along_x(side, -4.6, 4.6))
    for s in (-1.0, 1.0):
        rib = side.offset(-0.9) ^ CS.square((99.0, 99.0)).translate((-50.0, h + 2.6))
        cuts.append(along_x(rib - CS.square((99.0, 3.2)).translate((-50.0, h + 9.2)), *sorted((s * 4.15, s * 5.0))))
    zt = h + 9.4                                                                 # bolster top
    parts.append(box([-5.4, -6.4, zt - 1.0], [5.4, -0.61, zt + 0.7]) ^ along_x(poly([(-6.4, zt - 0.2), (-5.5, zt - 1.1), (0.0, zt - 1.1), (0.0, zt + 9), (-6.4, zt + 9)]), -9, 9))
    for x in (-3.4, 0.0, 3.4):
        cuts.append(box([x - 0.22, -6.6, zt + 0.3], [x + 0.22, -4.9, zt + 0.8]))
    parts += [box([-3.0, -5.0, zt + 0.69], [3.0, -1.3, zt + 1.5]), box([-2.2, -4.4, zt + 1.49], [2.2, -1.9, zt + 2.2]), box([-3.0, -5.0, zt + 2.19], [3.0, -1.3, zt + 2.9])]   # die set
    parts.append(box([-2.5, -4.9, zt + 2.89], [2.5, -1.4, h + 18.6]))            # slide, its gibs
    for s in (-1.0, 1.0):
        parts.append(M.hull(union([box([min(s * 2.4, s * 4.4), -5.9, h + 15.6], [max(s * 2.4, s * 4.4), -5.0, h + 20.4]), box([min(s * 2.4, s * 4.4), -5.41, h + 15.0], [max(s * 2.4, s * 4.4), -5.0, h + 15.01])])))
        parts += [bolt_y(s * 3.4, -5.9, z, -1, 0.24) for z in (h + 16.4, h + 18.0, h + 19.6)]
        cap = cs_union([circle((0.0, h + 21.5), 1.9, 40), CS.square((5.0, 0.9)).translate((-2.5, h + 21.3))]) ^ CS.square((9.0, 9.0)).translate((-4.5, h + 21.3))
        parts.append(along_x(cap, *sorted((s * 2.2, s * 4.4))))                  # crankshaft bearings
        parts += [bolt_z(s * 3.3, y, h + 22.2, 0.3, 0.4) for y in (-2.1, 2.1)]
    parts.append(cyl_x(-4.6, 4.6, 0.0, h + 21.7, 1.0, 32) ^ box([-9, -9, h + 21.3], [9, 9, 99]))
    parts.append(box([-1.5, -1.6, h + 21.5], [1.5, 1.6, h + 22.9]))
    zw = h + 15.6                                                                # flywheel guard down one side
    tomb = cs_union([circle((0.4, zw), 5.6, 96), poly([(-3.2, h - 0.01), (4.0, h - 0.01), (0.4 + 5.6 / S2, zw - 5.6 / S2), (0.4 - 5.6 / S2, zw - 5.6 / S2)])])
    parts.append(along_x(tomb, 4.59, 7.2))
    parts.append(along_x((circle((0.4, zw), 5.0, 96) - circle((0.4, zw), 4.5, 96)), 7.19, 7.55))
    for k in range(5):
        parts.append(box([0.0, 0.9, -0.3], [0.36, 4.7, 0.3]).rotate([72 * k + 18, 0, 0]).translate([7.19, 0.4, zw]))
    parts.append(boss_x(7.19, 0.4, zw, 1.3, 0.45, 32))
    mot = cs_union([circle((6.0, h + 6.0), 1.9, 40), poly([(4.9, h + 1.0), (6.0, h + 1.2), (6.0 + 1.9 / S2, h + 6.0 - 1.9 / S2), (6.0 - 1.9 / S2, h + 6.0 - 1.9 / S2)])])
    parts.append(along_x(mot, -3.4, 3.4))                                        # motor and its bracket
    parts.append(boss_y(-3.0, -5.6, h + 5.6, 0.6, -0.4, 20))
    parts.append(boss_y(3.0, -5.6, h + 5.6, 0.6, -0.4, 20))
    parts.append(box([-2.6, -7.6, h - 0.01], [2.6, -6.5, h + 0.8]))              # treadle
    return union(parts) - union(cuts)


@solid
def die_pallet():
    """Forging dies on a pallet: six die blocks with their impressions sunk (a gear blank, a connecting rod, a
    hook, a lever, a flange, a crank) and their dowel holes, and four finished forgings beside them."""
    h = FH_H
    parts = [_plank_skid(24.0, 24.6, h, plank=2.9)]
    gear = gear_cs(2.3, 14, 0.5)
    rod = cs_union([circle((-2.0, 0.0), 1.15, 32), circle((2.1, 0.0), 0.8, 32), CS.square((4.0, 0.8)).translate((-1.9, -0.4))])
    hook = cs_union([circle((0.3, -0.3), 1.6, 40) - circle((0.3, -0.1), 0.75, 32), CS.square((2.6, 0.9)).translate((-3.0, 0.7)), circle((-2.6, 1.15), 0.7, 24)]) - \
        poly([(0.4, 0.2), (3.0, 0.2), (3.0, 1.0), (0.4, 1.0)])
    lever = cs_union([circle((-2.1, -0.9), 0.95, 32), circle((2.0, 1.0), 0.7, 32), cs_union([circle((-2.1, -0.9), 0.45, 16), circle((2.0, 1.0), 0.4, 16)]).hull()])
    flange = circle((0.0, 0.0), 2.3, 48) - circle((0.0, 0.0), 1.1, 32)
    crank = cs_union([CS.square((1.3, 4.0)).translate((-0.65, -2.0)), CS.square((2.6, 0.9)).translate((-2.9, -1.9)), CS.square((2.6, 0.9)).translate((0.4, 1.0))])
    shapes = (gear, rod, hook, lever, flange, crank)
    for k, cs in enumerate(shapes):
        x, y = -7.6 + 7.6 * (k % 3), -8.0 + 7.4 * (k // 3)
        die = M.hull(union([box([-3.3, -3.1, 0.0], [3.3, 3.1, 2.8]), box([-3.1, -2.9, 0.0], [3.1, 2.9, 3.0])]))
        die = die - ext_z(cs, 2.5, 4) - union([M.cylinder(2, 0.28, 0.28, 14).translate([sx * 2.75, sy * 2.6, 2.4]) for sx, sy in ((-1, -1), (1, 1))])
        parts.append(die.translate([x, y, h - 0.01]))
    for k, cs in enumerate((gear, rod, flange, lever)):
        parts.append((ext_z(cs, 0.0, 1.1) + ext_z(cs.offset(-0.35), 1.09, 1.45)).translate([-8.4 + 5.6 * k, 8.2, h - 0.01]))
    return union(parts)


def scene_forging():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x, r in ((16.5, 0.0), (L - 16.5, 180.0)):
        _place(s, steam_hammer(), "Cocoa Brown", (FH_H, "Titan Gray"), x, zd, rz=r)
    for x in (42.0, L - 42.0):
        _place(s, punch_press(), "Cocoa Brown", (FH_H, "Dark Red"), x, zd)
    _place(s, die_pallet(), "Cocoa Brown", (FH_H, "Gray"), L / 2, zd)
    return s


# ================================================================== 4. planer and boring mill
PL_H = 2.4


@solid
def planer():
    """A double-housing planer on its skid: the long bed with its panels, the table with its T slots and end
    stops, the two housings with their flared feet, the arch between their tops, the crossrail with two tool
    heads down on packing blocks, the elevating screws and their motor on top, the drive motor at the side."""
    h = PL_H
    zb, zt = h + 5.0, h + 7.4                                                    # bed top, table top
    parts, cuts = [_plank_skid(74.0, 21.0, h, plank=3.1)], []
    parts.append(box([-35.0, -5.0, h - 0.01], [35.0, 5.0, zb]))
    for s in (-1.0, 1.0):
        for x in list(np.arange(-33.8, -8.0, 6.6)) + list(np.arange(8.4, 30.0, 6.6)):   # panels along the bed
            cuts.append(box([x, min(s * 4.55, s * 5.2), h + 0.8], [x + 5.4, max(s * 4.55, s * 5.2), zb - 0.8]))
        parts.append(along_x(poly([(s * 4.99, zb - 0.45), (s * 5.4, zb - 0.1), (s * 5.4, zb + 0.4), (s * 4.99, zb + 0.4)]), -35.0, 35.0))
    parts.append(box([-31.0, -4.7, zb - 0.01], [25.0, 4.7, zt]))                 # table
    for y in (-3.4, -1.7, 0.0, 1.7, 3.4):
        cuts.append(box([-31.5, y - 0.2, zt - 0.45], [-5.7, y + 0.2, zt + 0.05]))
        cuts.append(box([0.2, y - 0.2, zt - 0.45], [25.5, y + 0.2, zt + 0.05]))
    for x in np.arange(-28.5, 24.0, 5.0):                                        # stop holes along its edge
        cuts += [cyl_y(*sorted((s * 4.3, s * 4.9)), x, zb + 1.3, 0.25, 12) for s in (-1.0, 1.0)]
    parts += [box([x, -4.4, zt - 0.01], [x + 1.1, 4.4, zt + 0.9]) for x in (-30.8, 23.7)]
    ztop = h + 28.0
    for s in (-1.0, 1.0):
        prof = poly([(-4.6, h - 0.01), (7.0, h - 0.01), (7.0, h + 1.0), (4.6, h + 5.0), (3.4, h + 14.0), (3.0, ztop), (-3.0, ztop), (-3.0, h + 5.0), (-4.6, h + 1.0)])
        ya, yb = sorted((s * 5.3, s * 9.4))
        parts.append(along_y(prof, ya, yb))                                      # housing, its sunk web
        web = prof.offset(-1.1) ^ CS.square((99.0, 99.0)).translate((-50.0, h + 2.4))
        cuts.append(along_y(web, *sorted((s * 9.0, s * 9.6))))
        parts.append(box([-3.3, min(s * 5.6, s * 9.1), h + 8.0], [-2.99, max(s * 5.6, s * 9.1), ztop - 1.0]))   # rail ways
        for x in (-3.9, 6.2):
            parts.append(bolt_z(x, s * 7.35, h + (1.2 if x < 0 else 2.2), 0.4, 0.5))
        parts += [M.cylinder(ztop - h - 18.0, 0.4, 0.4, 16).translate([-3.7, s * 9.0, h + 18.4]), box([-4.2, s * 9.0 - 0.6, ztop - 1.0], [-2.9, s * 9.0 + 0.6, ztop + 0.8]) ^
                  along_y(poly([(-3.0, ztop - 1.3), (-4.3, ztop), (-4.3, ztop + 9), (0.0, ztop + 9), (0.0, ztop - 1.3)]), -99, 99)]
    arch = box([-2.6, -5.4, ztop - 5.4], [2.6, 5.4, ztop]) - along_x(poly([(-5.31, ztop - 9), (-5.31, ztop - 5.0), (-2.0, ztop - 1.9), (2.0, ztop - 1.9), (5.31, ztop - 5.0), (5.31, ztop - 9)]), -9, 9)
    parts.append(arch)
    parts.append(along_y(cs_union([circle((-0.2, ztop + 1.5), 1.5, 36), CS.square((2.4, 1.5)).translate((-1.4, ztop - 0.01))]), -3.6, 3.6))   # rail motor on top
    zr = h + 14.4                                                                # crossrail
    rail = poly([(-3.0, zr - 2.6), (-5.4, zr - 0.2), (-5.4, zr + 4.2), (-3.0, zr + 4.2)])
    parts.append(along_y(rail, -9.4, 9.4))
    for z in (zr + 0.2, zr + 3.2):
        parts.append(along_y(poly([(-5.39, z - 0.2), (-5.75, z), (-5.75, z + 0.5), (-5.39, z + 0.5)]), -9.4, 9.4))
    for y in (-3.0, 2.6):                                                        # tool heads on their packing
        parts.append(box([-7.9, y - 1.3, zt - 0.01], [-4.4, y + 1.3, zt + 2.2]))
        parts.append(M.hull(union([box([-6.7, y - 0.5, zt + 2.1], [-5.7, y + 0.5, zt + 2.11]), box([-7.2, y - 0.9, zt + 3.6], [-5.6, y + 0.9, zt + 3.7])])))
        parts.append(box([-7.4, y - 1.1, zt + 3.69], [-5.3, y + 1.1, zr + 4.9]))
        parts.append(box([-7.8, y - 0.75, zt + 3.9], [-7.39, y + 0.75, zr + 0.4]))
        parts += [cyl_x(-7.8, -7.39, y, zr + 2.4, 0.95, 28), M.cylinder(1.5, 0.3, 0.3, 12).translate([-6.4, y, zr + 4.8]), M.cylinder(0.6, 0.3, 0.9, 24).translate([-6.4, y, zr + 6.0]),
                  M.cylinder(0.35, 0.9, 0.9, 24).translate([-6.4, y, zr + 6.59])]
    mot = cs_union([circle((-7.6, h + 3.0), 2.3, 56), CS.square((3.8, 3.0)).translate((-9.5, h - 0.01))])      # drive motor and gearbox beside the bed
    parts.append(along_x(mot, 15.0, 24.0))
    parts.append(box([8.8, -9.6, h - 0.01], [15.01, -4.9, h + 4.4]))
    for k in range(1, 12):
        parts.append(box([16.2, 2.15, -0.15], [22.8, 2.65, 0.15]).rotate([15 * k, 0, 0]).translate([0, -7.6, h + 3.0]))
    parts.append(box([8.0, -9.9, h + 0.8], [8.81, -7.6, h + 4.0]) ^ box([8.36, -99, 0], [99, 99, 99]))
    return union(parts) - union(cuts)


@solid
def boring_mill():
    """A vertical boring and turning mill on its skid: the base, the round table with its T slots and a gear
    blank clamped on it, two housings and the bridge across their tops, the crossrail with two ram heads down on
    the work, the feed boxes with their handwheels, the control panel."""
    h = PL_H
    parts, cuts = [_plank_skid(25.0, 25.4, h, plank=3.0)], []
    parts.append(M.hull(union([box([-10.8, -8.6, h - 0.01], [6.0, 8.6, h + 2.2]), box([-10.4, -8.2, h + 2.2], [6.0, 8.2, h + 2.6])])))
    xt = -2.6
    zt = h + 5.0                                                                 # table top
    parts.append(rev_z([(0.0, h + 2.5), (6.4, h + 2.5), (6.4, h + 2.9), (7.5, h + 4.0), (7.5, zt), (0.0, zt)], 128).translate([xt, 0, 0]))
    for k in range(8):
        cuts.append(box([5.4, -0.22, zt - 0.45], [7.8, 0.22, zt + 0.1]).rotate([0, 0, 45 * k + 22.5]).translate([xt, 0, 0]))
    blank = ext_z(gear_cs(5.2, 36, 0.5), zt - 0.01, zt + 3.0) - M.cylinder(9, 2.0, 2.0, 56).translate([0, 0, zt + 0.6]) - cut_ring(2.5, 3.1, zt + 2.6, zt + 3.2)
    parts.append(blank.translate([xt, 0, 0]))                                    # the work
    for k in range(4):
        parts.append(box([4.6, -0.5, zt - 0.01], [6.6, 0.5, zt + 1.0]).rotate([0, 0, 90 * k + 45]).translate([xt, 0, 0]))
    ztop = h + 26.0
    for s in (-1.0, 1.0):
        ya, yb = sorted((s * 8.3, s * 12.0))
        prof = poly([(0.5, h - 0.01), (11.5, h - 0.01), (11.5, h + 1.0), (9.6, h + 4.0), (8.6, ztop), (2.0, ztop), (2.0, h + 3.0), (0.5, h + 1.0)])
        parts.append(along_y(prof, ya, yb))
        cuts.append(along_y(prof.offset(-1.1) ^ CS.square((99.0, 99.0)).translate((-50.0, h + 2.4)), *sorted((s * 11.6, s * 12.2))))
        parts.append(box([1.7, min(s * 8.6, s * 11.7), h + 6.0], [2.01, max(s * 8.6, s * 11.7), ztop - 0.6]))
    bridge = box([2.6, -8.4, ztop - 7.0], [8.4, 8.4, ztop]) - along_x(poly([(-8.31, ztop - 9), (-8.31, ztop - 6.4), (-4.0, ztop - 2.2), (4.0, ztop - 2.2), (8.31, ztop - 6.4), (8.31, ztop - 9)]), -99, 99)
    parts.append(bridge)
    parts.append(along_y(cs_union([circle((5.4, ztop + 1.6), 1.6, 40), CS.square((2.6, 1.6)).translate((4.1, ztop - 0.01))]), -4.0, 4.0))
    zr = h + 15.0
    parts.append(along_y(poly([(2.0, zr - 2.9), (-0.7, zr - 0.2), (-0.7, zr + 4.6), (2.0, zr + 4.6)]), -12.0, 12.0))   # crossrail
    for z in (zr + 0.2, zr + 3.6):
        parts.append(along_y(poly([(-0.69, z - 0.2), (-1.05, z), (-1.05, z + 0.5), (-0.69, z + 0.5)]), -12.0, 12.0))
    zw = zt + 3.0
    for y in (-4.0, 4.0):                                                        # ram heads, their tools on the work
        parts.append(rev_z([(0.0, zw - 0.3), (0.6, zw - 0.3), (0.6, zw + 0.5), (1.15, zw + 1.05), (1.15, zw + 2.6), (0.0, zw + 2.6)], 8).translate([-2.6, y, 0]))
        parts.append(box([-3.5, y - 0.9, zw + 2.5], [-1.7, y + 0.9, zr + 8.6]) ^ M.hull(union([box([-3.0, y - 0.4, zw + 1.9], [-2.2, y + 0.4, zw + 1.91]), box([-3.6, y - 1.0, zw + 2.6], [-1.6, y + 1.0, zr + 8.7])])))
        parts.append(M.hull(union([box([-1.8, y - 1.5, zr - 1.1], [-0.6, y + 1.5, zr - 1.09]), box([-3.0, y - 1.7, zr + 0.2], [-0.6, y + 1.7, zr + 4.9])])))
        parts += [cyl_x(-3.95, -3.49, y, zr + 2.4, 0.75, 24), M.cylinder(0.5, 0.65, 0.65, 24).translate([-2.6, y, zr + 8.59])]
    for s in (-1.0, 1.0):                                                        # feed boxes on the rail's ends
        parts.append(M.hull(union([box([-0.75, min(s * 9.0, s * 11.8), zr - 0.2], [-0.7, max(s * 9.0, s * 11.8), zr - 0.19]), box([-2.2, min(s * 9.0, s * 11.8), zr + 1.2], [-0.7, max(s * 9.0, s * 11.8), zr + 4.4])])))
        w = cyl_x(-2.65, -2.19, s * 10.4, zr + 2.7, 1.05, 32)
        for k in range(4):
            dy, dz = polar(0.6, 45 + 90 * k)
            w = w - cyl_x(-3.0, -2.45, s * 10.4 + dy, zr + 2.7 + dz, 0.26, 12)
        parts.append(w)
    parts.append(box([-10.6, -11.6, h - 0.01], [-8.4, -8.9, h + 7.0]))           # control desk
    parts += [bolt_z(-9.5 + dx, -10.3 + dy, h + 7.0, 0.3, 0.3) for dx in (-0.6, 0.6) for dy in (-0.8, 0.0, 0.8)]
    return union(parts) - union(cuts)


def scene_planer():
    L = ft(40.0)
    s = F._car(L, "ttx_yellow")
    zd = F.deck()
    _place(s, planer(), "Cocoa Brown", (PL_H, "Gray"), 44.0, zd)
    _place(s, boring_mill(), "Cocoa Brown", (PL_H, "Marine Blue"), 104.0, zd, rz=0.0)
    return s


SCENES = {"wheellathe": scene_wheellathe, "forging": scene_forging, "planer": scene_planer}
