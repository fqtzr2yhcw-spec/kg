"""Flatcar loads: the railroad shop batch, continued (LOADS_RAILSHOP.md): the steam shop's appliances and the
car shop's parts. Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic
hardware: no railroad, builder or maker marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, inch, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, cut_ring, loft, polar
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


def bolt_circle(x, y, z, r, n, rb=0.22, h=0.25, a0=0.0):
    return [bolt_z(*polar(r, a0 + 360.0 * k / n, (x, y)), z, rb, h) for k in range(n)]


def above(z):
    """The half plane over height z, to keep only the upper part of a section."""
    return CS.square((400.0, 200.0)).translate((-200.0, z))


# ================================================================== 8. steam locomotive appliances
AP_H = 2.4                   # every pallet's top on this load: brown below


def _air_pump():
    """A cross-compound air pump standing on its lower heads, 4 ft 4 in tall: two finned air cylinders below,
    the bolted centre piece, two lagged steam cylinders of the opposite sizes above, their heads, the
    reversing valve chests on top, the steam and air pipe flanges, the wall bracket at its back."""
    parts = []
    for x, ra, rs in ((-2.7, 1.65, 2.4), (2.7, 2.4, 1.75)):
        parts.append(M.cylinder(0.71, ra + 0.35, ra + 0.35, 72).translate([x, 0, 0]))                  # air cylinder
        air = M.cylinder(5.0, ra, ra, 72) - union([cut_ring(ra - 0.4, ra + 1, z, z + 0.2) for z in np.arange(1.0, 4.7, 0.5)])
        parts.append(air.translate([x, 0, 0]))
        parts.append(rev_z([(0.0, 4.6), (ra, 4.6), (ra + 0.35, 4.95), (ra + 0.35, 5.6), (1.25, 5.6), (1.05, 6.0), (1.05, 7.6),
                            (rs + 0.35, 7.6 + rs - 0.7), (rs + 0.35, 8.2 + rs - 0.7), (0.0, 8.2 + rs - 0.7)], 72).translate([x, 0, 0]))
        parts += bolt_circle(x, 0, 5.6, ra + 0.02, 8, a0=22.5)
        zs = 8.2 + rs - 0.71
        parts.append(M.cylinder(14.2 - zs, rs, rs, 72).translate([x, 0, zs]))                          # steam cylinder
        for z in (zs + 0.8, 13.0):                                               # lagging bands
            parts.append(M.cylinder(0.35, rs + 0.18, rs + 0.18, 72).translate([x, 0, z]))
        parts.append(rev_z([(0.0, 13.8), (rs + 0.1, 13.8), (rs + 0.35, 14.05), (rs + 0.35, 14.6), (rs - 0.5, 14.6), (rs - 0.9, 15.0), (0.0, 15.0)], 72).translate([x, 0, 0]))
        parts += bolt_circle(x, 0, 14.6, rs + 0.02, 10, a0=18.0)
        parts += [M.cylinder(1.3, 0.62, 0.62, 24).translate([x, 0, 14.9]), M.cylinder(0.4, 0.42, 0.42, 6).translate([x, 0, 16.15])]
    parts.append(box([-2.7, -0.75, 0.0], [2.7, 0.75, 14.2]))                     # the castings' web between the columns
    parts.append(box([-1.1, -1.6, 9.9], [1.1, 1.6, 14.0]) ^ along_x(poly([(-1.6, 14.0), (-1.6, 11.0), (-0.5, 9.9), (0.5, 9.9), (1.6, 11.0), (1.6, 14.0)]), -2, 2))
    parts += [boss_y(0.0, -1.6, 12.6, 0.85, -0.6, 32), boss_y(0.0, -0.75, 3.4, 0.8, -1.0, 32)]                    # steam and air flanges
    for k in range(4):
        x, z = polar(0.62, 45 + 90 * k)
        parts += [bolt_y(x, -2.2, 12.6 + z, -1, 0.14), bolt_y(x * 0.9, -1.75, 3.4 + z * 0.9, -1, 0.14)]
    return union(parts)


@solid
def pump_pallet():
    """Four cross-compound air pumps standing on a pallet, their pipe flanges outwards."""
    parts = [_plank_skid(15.0, 25.0, AP_H, plank=2.5)]
    pump = _air_pump().rotate([0, 0, 90])                                        # width across the car
    for x, turn in ((-3.7, 180), (3.7, 0)):
        for y in (-6.1, 6.1):
            parts.append(pump.rotate([0, 0, turn]).translate([x, y, AP_H - 0.01]))
    return union(parts)


FH_R = 3.9
FH_Z = AP_H + FH_R / S2


@solid
def feedwater_heater():
    """A closed feedwater heater, the drum that hung over the smokebox front, lying on a timber bed: the lagged
    shell with its bands, the bolted joint rings, the domed end covers with their bolt circles, the exhaust
    steam inlets and the water connections on top under their blanks."""
    z = FH_Z
    L = 25.0
    bed = [box([-L / 2 - 1.6, -3.7, 0.0], [L / 2 + 1.6, 3.7, AP_H])]
    bed += [box([x - 1.4, -7.0, 0.0], [x + 1.4, 7.0, AP_H]) for x in (-L / 2 + 0.6, L / 2 - 0.6)]
    parts = [cyl_x(-L / 2, L / 2, 0.0, z, FH_R, 144)]
    for x in (-L / 2 + 2.6, L / 2 - 2.6):                                        # joint rings, where the covers bolt on
        ring = circle((0.0, z), FH_R + 0.45, 144) ^ above(z)
        parts.append(along_x(ring, x - 0.75, x + 0.75))
        for a in range(8, 180, 15):
            y, dz = polar(FH_R + 0.2, a)
            parts += [bolt_x(x + 0.75, y, z + dz, 1, 0.24), bolt_x(x - 0.75, y, z + dz, -1, 0.24)]
    for x in (-6.0, 0.0, 6.0):                                                   # lagging bands
        parts.append(along_x(circle((0.0, z), FH_R + 0.2, 144) ^ above(z), x - 0.3, x + 0.3))
    for s in (-1.0, 1.0):                                                        # end covers
        parts.append(boss_x(s * (L / 2 - 0.01), 0.0, z + 0.3, 2.5, s * 0.8, 64))
        for k in range(12):
            y, dz = polar(3.3, 30 * k)
            if dz > -1.7:
                parts.append(bolt_x(s * L / 2, y, z + dz, s, 0.26))
        for y, dz in ((-1.1, 0.3), (1.1, 0.3)):
            parts.append(boss_x(s * (L / 2 + 0.79), y, z + dz, 0.75, s * 0.5, 32))
    zt = z + FH_R
    for x, r in ((-8.0, 1.5), (8.0, 1.5), (-2.9, 0.9), (2.9, 0.9)):              # inlets and water connections
        parts += [M.cylinder(1.5, r, r, 40).translate([x, 0, zt - 0.5]), loft(circle((x, 0.0), r, 40), zt + 0.65, circle((x, 0.0), r + 0.45, 40), zt + 1.1),
                  M.cylinder(0.45, r + 0.45, r + 0.45, 40).translate([x, 0, zt + 1.09])]
        parts += bolt_circle(x, 0, zt + 1.54, r + 0.12, 8, 0.17, 0.22)
        parts.append(M.cylinder(0.2, r - 0.35, r - 0.35, 32).translate([x, 0, zt + 1.53]))             # shipping blank
    body = union(parts) ^ box([-60, -60, AP_H - 0.3], [60, 60, 60])
    return union(bed + [body])


def _bell():
    """A locomotive bell standing mouth down in its yoke: the bell with its lip, shoulder bead and crown, the
    yoke's two bearing stands with their caps, the arch over it, the air ringer's bracket on one side."""
    bell = rev_z([(0.0, 0.0), (2.15, 0.0), (2.2, 0.25), (1.9, 0.75), (1.6, 1.6), (1.5, 2.3), (1.55, 2.4), (1.5, 2.55), (1.3, 2.95),
                  (0.85, 3.25), (0.6, 3.35), (0.6, 4.0), (0.0, 4.0)], 96)
    arch = poly([(-3.3, 0.0), (-2.45, 0.0), (-2.45, 2.55), (-1.35, 3.65), (1.35, 3.65), (2.45, 2.55), (2.45, 0.0), (3.3, 0.0), (3.3, 2.9),
                 (1.85, 4.35), (-1.85, 4.35), (-3.3, 2.9)])
    parts = [bell, along_y(arch, -0.45, 0.45), M.cylinder(0.4, 0.75, 0.75, 6).translate([0, 0, 4.34])]
    for s in (-1.0, 1.0):
        parts.append(box([s * 2.85 - 0.75, -1.2, 0.0], [s * 2.85 + 0.75, 1.2, 0.5]))
        for y in (-0.85, 0.85):
            parts.append(bolt_z(s * 2.85, y, 0.5, 0.22, 0.25))
        parts.append(cyl_x(*sorted((s * 3.29, s * 3.65)), 0.0, 2.2, 0.55, 24))   # trunnion caps
    return union(parts)


def _whistle():
    """A steam whistle: the valve bowl with its lever, the cup, the slotted mouth, the long bell and its nut."""
    m = rev_z([(0.0, 0.0), (0.85, 0.0), (0.85, 0.3), (0.55, 0.5), (0.55, 1.0), (0.95, 1.4), (0.95, 1.9), (0.7, 1.9), (0.7, 2.25), (0.95, 2.45),
               (0.95, 5.4), (0.7, 5.7), (0.3, 5.7), (0.3, 6.1), (0.0, 6.1)], 48)
    return union([m, box([0.3, -0.2, 0.0], [1.7, 0.2, 0.75])])


def _safety_valve():
    m = rev_z([(0.0, 0.0), (0.7, 0.0), (0.7, 0.5), (0.95, 0.75), (0.95, 2.1), (0.75, 2.3), (0.75, 2.6), (0.95, 2.6), (0.95, 2.9), (0.4, 3.3), (0.0, 3.3)], 40)
    return union([m, ext_z(circle((0.0, 0.0), 1.1, 6), 0.8, 1.35)])


def _gauge():
    """A steam gauge lying on its back: case, bezel, dial with its needle and pointer stop."""
    m = rev_z([(0.0, 0.0), (1.4, 0.0), (1.4, 0.8), (1.15, 0.8), (1.15, 0.55), (0.0, 0.55)], 56)
    ticks = [box([0.85, -0.1, 0.5], [1.16, 0.1, 0.7]).rotate([0, 0, a]) for a in range(-45, 226, 45)]
    return union([m, box([-0.25, -0.12, 0.5], [0.85, 0.12, 0.75]).rotate([0, 0, 120]), M.cylinder(0.25, 0.3, 0.3, 12).translate([0, 0, 0.54])] + ticks)


def _globe_valve():
    """A brass globe valve standing on its inlet flange: body, bonnet, stem and dished handwheel."""
    m = rev_z([(0.0, 0.0), (1.1, 0.0), (1.1, 0.45), (0.6, 0.7), (1.0, 1.1), (1.0, 1.7), (0.6, 2.1), (0.6, 2.5), (0.25, 2.8), (0.25, 3.1), (1.15, 4.0),
               (1.15, 4.3), (0.0, 4.3)], 40)
    cuts = [M.cylinder(3, 0.3, 0.3, 16).translate([*polar(0.68, 45 + 90 * k), 3.2]) for k in range(4)]
    return m - union(cuts)


@solid
def brass_pallet():
    """The boiler's brass on a pallet: two bells in their yokes, three whistles, four safety valves, six
    steam gauges and four globe valves."""
    h = AP_H
    parts = [_plank_skid(22.0, 25.0, h, plank=2.75)]

    def put(m, x, y, a=0.0):
        parts.append(m.rotate([0, 0, a]).translate([x, y, h - 0.01]))
    for y in (-8.2, -1.6):
        put(_bell(), -6.0, y)
    for k in range(3):
        put(_whistle(), 1.4, -9.6 + 3.9 * k, 0.0)
    for k in range(4):
        put(_safety_valve(), 5.4 + 3.6 * (k % 2), -10.0 + 3.2 * (k // 2))
        put(_globe_valve(), 5.4 + 3.6 * (k % 2), -2.6 + 3.4 * (k // 2))
        put(_gauge(), -8.6 + 3.8 * k, 4.4 if k % 2 else 9.8, 25.0 * k)
    for k in range(2):
        put(_gauge(), 5.8, 5.0 + 4.0 * k, 40.0)
    return union(parts)


def _headlight():
    """A locomotive headlight lying on its back, lens up: the drum case with its bands, the bezel with its
    hinge and latch, the dished reflector and the lamp in the middle, the number boards on its sides."""
    m = rev_z([(0.0, 0.0), (2.0, 0.0), (2.55, 0.55), (2.55, 1.3), (2.7, 1.45), (2.7, 1.7), (2.55, 1.85), (2.55, 3.2), (2.85, 3.5), (2.85, 4.0), (2.35, 4.0),
               (2.1, 3.3), (1.5, 2.6), (0.75, 2.2), (0.55, 2.2), (0.55, 3.0), (0.3, 3.3), (0.0, 3.3)], 96)
    parts = [m]
    for s in (-1.0, 1.0):
        parts.append(box([-1.5, min(s * 2.0, s * 3.2), 0.6], [1.5, max(s * 2.0, s * 3.2), 3.0]) ^
                     along_x(poly([(s * 1.9, 0.0), (s * 2.5, 0.0), (s * 3.2, 0.8), (s * 3.2, 3.2), (s * 1.9, 3.2)]), -2, 2))
        parts.append(box([-1.1, min(s * 3.19, s * 3.4), 1.1], [1.1, max(s * 3.19, s * 3.4), 2.6]))
    parts.append(box([2.6, -0.5, 3.45], [3.15, 0.5, 4.0]))
    parts.append(box([-3.15, -0.35, 3.45], [-2.6, 0.35, 4.0]))
    return union(parts)


def _dynamo():
    """A steam turbo-generator on its feet, along x: the turbine casing with its cover and exhaust, the
    governor bearing between, the ribbed generator with its end cap and terminal box."""
    z = 2.0
    base = box([-3.4, -1.7, 0.0], [3.4, 1.7, 0.45])
    parts = [base]

    def drum(xa, xb, r):
        w = min(r, 1.6)
        parts.append(along_x(cs_union([circle((0.0, z), r, 56), poly([(-w, 0.0), (w, 0.0), (r / S2, z - r / S2), (-r / S2, z - r / S2)])]), xa, xb))
    drum(-3.2, -1.2, 1.95)
    drum(-1.21, -0.5, 1.1)
    drum(-0.51, 2.6, 1.6)
    drum(2.59, 3.1, 1.25)
    for a in range(10, 171, 20):
        parts.append(box([0.0, 1.5, -0.13], [2.2, 1.9, 0.13]).rotate([a, 0, 0]).translate([0, 0, z]))
    for k in range(8):
        y, dz = polar(1.6, 45 * k + 22.5)
        parts.append(bolt_x(-3.2, y, z + dz, -1, 0.17))
    parts.append(boss_x(-3.19, 0.0, z, 0.9, -0.3, 32))
    parts += [M.cylinder(1.0, 0.55, 0.55, 20).translate([-2.2, 0, z + 1.8]), M.cylinder(0.35, 0.85, 0.85, 20).translate([-2.2, 0, z + 2.6])]
    parts.append(box([0.4, -0.7, z + 1.2], [1.8, 0.7, z + 2.3]))
    for x in (-2.9, 2.9):
        for y in (-1.4, 1.4):
            parts.append(bolt_z(x, y, 0.45, 0.2, 0.2))
    return union(parts)


def _lubricator():
    """A mechanical lubricator: the box with its lid and filler, five sight feeds along the front, the
    ratchet arm at the end."""
    parts = [box([-2.4, -1.1, 0.0], [2.4, 1.1, 2.4]), box([-2.6, -1.3, 2.2], [2.6, 1.3, 2.7]), M.cylinder(0.5, 0.6, 0.6, 24).translate([1.4, 0.3, 2.69]),
             box([-1.9, -0.2, 2.69], [-0.1, 0.9, 2.95])]
    for k in range(5):
        x = -1.8 + 0.9 * k
        parts += [M.cylinder(1.3, 0.27, 0.27, 16).translate([x, -1.25, 0.0]), M.cylinder(0.3, 0.38, 0.38, 6).translate([x, -1.25, 1.29])]
    parts.append(boss_x(2.39, 0.0, 1.3, 0.75, 0.4, 32))
    return union(parts)


@solid
def light_pallet():
    """The electrics and lubrication on a pallet: three headlights on their backs with the lens up, three
    turbo-generators, three mechanical lubricators."""
    h = AP_H
    parts = [_plank_skid(22.0, 25.0, h, plank=2.75)]
    for k, y in enumerate((-8.0, 0.0, 8.0)):
        parts.append(_headlight().rotate([0, 0, 90]).translate([-7.0, y, h - 0.01]))
        parts.append(_dynamo().rotate([0, 0, 90]).translate([0.6, y, h - 0.01]))
        parts.append(_lubricator().rotate([0, 0, 90]).translate([7.4, y, h - 0.01]))
    return union(parts)


def scene_appliances():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, pump_pallet(), "Cocoa Brown", (AP_H, "Titan Gray"), 13.0, zd)
    _place(s, brass_pallet(), "Cocoa Brown", (AP_H, "Gold"), 38.0, zd)
    _place(s, feedwater_heater(), "Cocoa Brown", (AP_H, "Black"), L / 2 + 1.0, zd)
    _place(s, light_pallet(), "Cocoa Brown", (AP_H, "Silver"), 105.0, zd)
    _place(s, pump_pallet(), "Cocoa Brown", (AP_H, "Titan Gray"), 128.5, zd)
    return s


# ================================================================== 10. couplers and draft gear
CO_H = 2.4                   # pallet tops: brown below
CO_BIN = 6.0                 # the knuckle bins: blue to the rim, the knuckles above


CO_D, CO_DH = 0.9, 1.5                                                          # half depths: shank, head
CO_TIER = 2.35                                                                  # tier to tier, bedded 0.05 into the last
CO_LEN = inch(33.0)


def _coupler(hole=True):
    """A knuckle coupler lying as it rides, centred on z = 0, its shank's butt at x = 0: the shank with its key
    slot and butt, the head with its flared shoulders, the guard arm a step lower, the knuckle parted from
    the head round its pin, the lock's lift hole
    (left out where the next tier's shank would seal it)."""
    def cs(pts):
        c = poly([(inch(x), inch(y)) for x, y in pts])
        return c.offset(-0.14, JoinType.Round, circular_segments=16).offset(0.28, JoinType.Round, circular_segments=16).offset(-0.14, JoinType.Round, circular_segments=16)
    shank = cs([(0.0, -3.1), (1.2, -3.1), (1.2, -2.6), (21.0, -2.6), (21.0, 2.6), (1.2, 2.6), (1.2, 3.1), (0.0, 3.1)])
    head = cs([(18.0, -2.6), (20.5, -4.6), (22.5, -6.3), (26.0, -7.2), (29.5, -6.8), (32.0, -5.2), (33.0, -2.6), (32.6, 0.2), (30.6, 0.9), (29.0, -0.6),
               (27.0, -0.8), (26.0, 0.8), (26.4, 2.6), (28.6, 4.2), (31.6, 6.4), (32.2, 8.0), (30.4, 8.5), (26.5, 7.6), (22.5, 5.4), (20.0, 2.8)])
    body = head ^ CS.square((40.0, 40.0)).translate((-10.0, -40.0 + inch(1.4)))  # knuckle side, the full depth
    arm = head - body
    parts = [ext_z(shank, -CO_D, CO_D), ext_z(body, -CO_DH, CO_DH), ext_z(arm, -CO_DH, CO_DH - 0.4)]
    px, py = inch(27.0), inch(-3.7)
    groove = (circle((px, py), inch(3.5), 40) - circle((px, py), inch(2.75), 40)) ^ CS.square((9.0, 9.0)).translate((px - 9.0 + 0.3, py - 4.5))
    cuts = [ext_z(groove, CO_DH - 0.3, 9), ext_z(rrect(inch(4.0), -0.33, inch(10.0), 0.33, 0.3), CO_D - 0.35, 9)]
    if hole:
        cuts.append(M.cylinder(2, 0.27, 0.27, 16).translate([inch(23.2), inch(-0.4), CO_DH - 0.35]))
    parts += [M.cylinder(0.25, 0.42, 0.42, 20).translate([px, py, CO_DH - 0.01]), M.cylinder(0.2, 0.22, 0.22, 6).translate([px, py, CO_DH + 0.23])]
    return union(parts) - union(cuts)


@solid
def coupler_stack():
    """Fifteen knuckle couplers on a pallet, three tiers of five, each tier turned end for end so its heads
    nest over the shanks below, a plank under every row of heads."""
    h = CO_H
    pitch, n = 4.75, 5
    W, L = n * pitch + 1.0, CO_LEN + 3.6
    parts = [_plank_skid(L, W, h, plank=2.6)]
    xs = -CO_LEN / 2 + inch(9.6)                                                 # middle of the shank side
    for t in range(3):
        z = h + CO_DH - 0.01 + t * CO_TIER
        d = 1.0 if t % 2 == 0 else -1.0
        c = _coupler(hole=t == 2).translate([-CO_LEN / 2, 0, 0])
        for k in range(n):
            y = (k - (n - 1) / 2) * pitch
            m = c if d > 0 else c.rotate([0, 0, 180])
            parts.append(m.translate([0, y, z]))
        if t == 0:                                                               # packing under the bottom tier's shanks
            for xb in (xs - 1.9, xs + 1.5):
                parts.append(box([xb - 0.5, -W / 2 + 0.6, h - 0.01], [xb + 0.5, W / 2 - 0.6, z - CO_D + 0.05]))
        if t < 2:                                                                # the plank the next tier's heads lie on
            zp = z + CO_D - 0.04
            xa, xb = sorted((d * (-CO_LEN / 2 + 0.1), d * (-CO_LEN / 2 + inch(14.6))))
            parts.append(box([xa, -W / 2 + 0.4, zp - 0.45], [xb, W / 2 - 0.4, zp + 0.01]))
    return union(parts)


def _yoke():
    """A coupler yoke lying on its side with its draft gear in it: the strap with the key slot's boss, the
    gear's housing with its ribs, the friction wedges, the follower block."""
    L, W, t, hh = inch(41.0), inch(13.0), inch(1.9), inch(5.6)
    strap = rrect(0.0, -W / 2, L, W / 2, 0.9) - rrect(t, -W / 2 + t, L - inch(4.0), W / 2 - t, 0.5)
    m = ext_z(strap, 0.0, hh) - box([L - inch(3.0), -0.45, hh - 0.5], [L - inch(1.2), 0.45, hh + 1])
    x0 = t + 0.05
    w = W / 2 - t - 0.15
    parts = [m, box([x0 - 0.1, -w, 0.0], [x0 + 5.4, w, hh + 0.5])]
    for x in np.arange(x0 + 0.5, x0 + 5.0, 1.1):                                 # housing ribs
        parts.append(box([x, -w - 0.16, 0.0], [x + 0.4, w + 0.16, hh + 0.75]))
    parts.append(along_x(poly([(-1.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.45, 1.6), (-0.45, 1.6), (-1.0, 1.0)]), x0 + 5.3, x0 + 6.6))
    parts.append(box([x0 + 6.5, -w, 0.0], [L - inch(4.0) + 0.1, w, hh + 0.15]))
    return union(parts)


@solid
def yoke_pallet():
    """Five coupler yokes with their draft gears in them, laid side by side on a pallet, alternate ways."""
    h = CO_H
    L = inch(41.0)
    parts = [_plank_skid(L + 2.4, 24.6, h, plank=2.9)]
    for k in range(5):
        m = _yoke().translate([-L / 2, 0, 0])
        parts.append((m if k % 2 else m.rotate([0, 0, 180])).translate([0, (k - 2) * 4.75, h - 0.01]))
    for x in (-3.0, 3.0):                                                        # bands
        parts.append(box([x - 0.35, -11.4, h + inch(5.6) + 0.6], [x + 0.35, 11.4, h + inch(5.6) + 1.0]))
    return union(parts)


def _knuckle():
    """A coupler knuckle lying flat: the hooked nose, the pin hole, the tail."""
    pts = [(-2.6, -4.2), (0.6, -4.4), (3.4, -2.6), (4.6, 0.6), (4.0, 4.0), (1.6, 6.4), (-1.6, 6.2), (-2.4, 4.4), (0.4, 3.0), (0.8, 1.4), (-2.0, 0.6), (-6.0, 0.4), (-6.4, -2.4)]
    cs = poly([(inch(x), inch(y)) for x, y in pts]) - circle((inch(1.4), inch(-1.0)), 0.3, 16)
    return ext_z(cs, 0.0, 1.0)


@solid
def knuckle_bin():
    """A corrugated steel tote full of spare knuckles, heaped over the rim. Tote blue, the knuckles gray."""
    L, W, h = 15.0, 12.4, CO_BIN
    parts = [box([-L / 2, -W / 2, 0.0], [L / 2, W / 2, h])]
    cuts = [box([-L / 2 - 1, y - 1.3, -1], [L / 2 + 1, y + 1.3, 0.9]) for y in (-3.2, 3.2)]   # fork pockets
    for x in np.arange(-L / 2 + 1.2, L / 2 - 1.4, 1.45):                         # corrugations
        for s in (-1.0, 1.0):
            cuts.append(box([x, min(s * (W / 2 - 0.35), s * W), 1.6], [x + 0.75, max(s * (W / 2 - 0.35), s * W), h - 0.8]))
    for y in np.arange(-W / 2 + 1.2, W / 2 - 1.4, 1.45):
        for s in (-1.0, 1.0):
            cuts.append(box([min(s * (L / 2 - 0.35), s * L), y, 1.6], [max(s * (L / 2 - 0.35), s * L), y + 0.75, h - 0.8]))
    parts = [parts[0] - union(cuts)]
    rng = np.random.default_rng(7)
    kn = _knuckle()
    for i in range(5):                                                           # bottom layer, bedded in the tote's top
        for j in range(4):
            x, y = (i - 2) * 2.85, (j - 1.5) * 2.85
            parts.append(kn.rotate([0, 0, float(rng.uniform(0, 360))]).translate([x * 0.93, y * 0.93, h - 0.05 + 0.2 * int(rng.integers(0, 2))]))
    parts.append(box([-L / 2 + 0.8, -W / 2 + 0.8, h - 0.1], [L / 2 - 0.8, W / 2 - 0.8, h + 0.4]))
    parts.append(box([-3.6, -2.2, h], [3.6, 2.2, h + 0.96]))                      # filled under the heap: no pocket inside
    for i in range(3):                                                           # and the heap on it
        for j in range(2):
            x, y = (i - 1) * 3.1, (j - 0.5) * 3.2
            parts.append(kn.rotate([0, 0, float(rng.uniform(0, 360))]).translate([x, y, h + 0.95]))
    return union(parts)


def scene_couplers():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    xs = [14.0, 38.0, 57.5, L - 57.5, L - 38.0, L - 14.0]
    for x, m, a, b in zip(xs, (coupler_stack, yoke_pallet, knuckle_bin, knuckle_bin, yoke_pallet, coupler_stack),
                          ("Cocoa Brown", "Cocoa Brown", "Cobalt Blue", "Cobalt Blue", "Cocoa Brown", "Cocoa Brown"),
                          ((CO_H, "Titan Gray"), (CO_H, "Titan Gray"), (CO_BIN, "Titan Gray"), (CO_BIN, "Titan Gray"), (CO_H, "Titan Gray"), (CO_H, "Titan Gray"))):
        _place(s, m(), a, b, x, zd, rz=90.0 if m is knuckle_bin else 0.0)
    return s


# ================================================================== 9. six-wheel passenger trucks
PT_H = 2.4                   # the blocking's top: brown below, the truck gray above
PT_WR = inch(18)             # 36 in wheels
PT_ZA = PT_H + PT_WR / S2    # axles: the wheels sit in the runners to their 45 degree line
PT_AX = (-inch(66), 0.0, inch(66))   # three axles, 5 ft 6 in apart
PT_YW0, PT_YW1 = inch(53) / 2, inch(53) / 2 + 1.6
PT_L = 27.2                  # half the frame's length
PT_ZR0, PT_ZR1 = PT_ZA + 2.5, PT_ZA + 5.0   # the side frame's top rail
PT_ZE = PT_ZA - 2.3          # the equalizers' low run, its underside
PT_YF0, PT_YF1 = 10.2, 12.0  # side frame
PT_YE0, PT_YE1 = 9.7, 10.9   # equalizers, passing inside the pedestals' outer legs


def _pt_frame_cs():
    """A side frame in x-z: the top rail, a pair of pedestal legs at each axle with 45 degree fillets into
    the rail, the ends sloping up from the last leg."""
    z0, z1 = PT_ZR0, PT_ZR1
    zl = PT_ZA - 2.2
    rail = poly([(-PT_L, z1 - 0.7), (-PT_L, z0 + 0.6), (-PT_L + 0.6, z0), (PT_L - 0.6, z0), (PT_L, z0 + 0.6), (PT_L, z1 - 0.7), (PT_L - 0.7, z1), (-PT_L + 0.7, z1)])
    cs = [rail]
    for ax in PT_AX:
        for d in (-1.0, 1.0):
            xi, xo = ax + d * 1.85, ax + d * 2.95
            cs.append(poly([(xi, zl), (xo, zl), (xo, z0 - 1.6), (ax + d * 4.7, z0 + 0.15), (xi, z0 + 0.15)]))
    for d in (-1.0, 1.0):                                                        # brace out to the frame's end
        x = d * (PT_AX[2] + 2.95)
        cs.append(poly([(x - d * 0.1, z0 - 4.0), (x + d * (PT_L - PT_AX[2] - 3.55), z0 - 4.0 + (PT_L - PT_AX[2] - 3.55)), (x + d * (PT_L - PT_AX[2] - 3.55), z0 + 0.2), (x - d * 0.1, z0 + 0.2)]))
    return cs_union(cs)


def _pt_equalizer_cs(xa, xb):
    """A drop equalizer between two axles in x-z: over the journal boxes at its ends, down at 45 degrees,
    along low between the wheels."""
    zt, t = PT_ZA + 2.1, 0.95
    zl = PT_ZE
    drop = zt - zl
    x0, x1 = xa + 1.3, xb - 1.3
    k = t * (S2 - 1)
    return poly([(xa - 1.4, zt), (x0, zt), (x0 + drop, zl), (x1 - drop, zl), (x1, zt), (xb + 1.4, zt), (xb + 1.4, zt + t), (x1 + k, zt + t),
                 (x1 - drop + k, zl + t), (x0 + drop - k, zl + t), (x0 - k, zt + t), (xa - 1.4, zt + t)])


def _coil(x, y, z0, z1, r, wire=0.42):
    """A coil spring standing up: the coil's turns cut as shallow grooves, a seat top and bottom."""
    m = M.cylinder(z1 - z0, r, r, 40).translate([x, y, z0])
    g = [cut_ring(r - 0.2, r + 0.5, z, z + 0.17, 40).translate([x, y, 0]) for z in np.arange(z0 + 0.35, z1 - 0.3, wire)]
    return m - union(g)


def _pt_side(sy):
    """One side of a passenger truck: side frame, two equalizers with their four coil springs, three journal
    boxes with hinged lids, pedestal tie bars with their bolts, the shims it all rests on."""
    def ys(a, b):
        return sorted((sy * a, sy * b))
    parts = [along_y(_pt_frame_cs(), *ys(PT_YF0, PT_YF1))]
    parts.append(along_x(poly([(sy * (PT_YF1 - 0.01), PT_ZR1 - 0.55), (sy * (PT_YF1 + 0.3), PT_ZR1 - 0.35), (sy * (PT_YF1 + 0.3), PT_ZR1), (sy * (PT_YF1 - 0.01), PT_ZR1)]),
                         -PT_L + 0.7, PT_L - 0.7))                               # the rail's lip
    parts.append(along_x(poly([(sy * (PT_YF1 - 0.01), PT_ZR0), (sy * (PT_YF1 + 0.3), PT_ZR0), (sy * (PT_YF1 + 0.3), PT_ZR0 + 0.3), (sy * (PT_YF1 - 0.01), PT_ZR0 + 0.5)]),
                         -PT_L + 0.7, PT_L - 0.7))
    for xa, xb in ((PT_AX[0], PT_AX[1]), (PT_AX[1], PT_AX[2])):
        parts.append(along_y(_pt_equalizer_cs(xa, xb), *ys(PT_YE0, PT_YE1)))
        xm = (xa + xb) / 2
        for dx in (-2.35, 2.35):
            x = xm + dx
            parts.append(box([x - 1.35, ys(9.6, 12.0)[0], PT_ZE], [x + 1.35, ys(9.6, 12.0)[1], PT_ZE + 1.0]))   # spring seat on the equalizer
            parts.append(_coil(x, sy * 10.8, PT_ZE + 0.95, PT_ZR0 + 0.1, 1.12))
            parts.append(box([x - 1.0, ys(9.8, 11.8)[0], PT_H - 0.01], [x + 1.0, ys(9.8, 11.8)[1], PT_ZE + 0.01]))   # its shim
        for dx in (-2.35, 2.35):                                                 # spring caps' bolts on the rail
            parts.append(bolt_y(xm + dx, sy * PT_YF1, PT_ZR0 + 1.35, sy, 0.24))
    for ax in PT_AX:
        parts.append(box([ax - 1.75, ys(9.55, 12.3)[0], PT_ZA - 2.21], [ax + 1.75, ys(9.55, 12.3)[1], PT_ZA + 2.11]))   # journal box
        lid = M.hull(union([box([ax - 1.35, ys(12.29, 12.3)[0], PT_ZA - 1.35], [ax + 1.35, ys(12.29, 12.3)[1], PT_ZA + 1.5]),
                            box([ax - 1.25, ys(12.3, 12.7)[0], PT_ZA - 0.95], [ax + 1.25, ys(12.3, 12.7)[1], PT_ZA + 1.4])]))
        parts.append(lid)
        parts.append(cyl_x(ax - 1.0, ax + 1.0, sy * 12.62, PT_ZA + 1.45, 0.3, 16))                    # lid hinge
        parts.append(along_y(rrect(ax - 0.65, PT_ZA - 0.55, ax + 0.65, PT_ZA + 0.75, 0.4), *ys(12.69, 12.9)))
        parts.append(box([ax - 3.1, ys(PT_YF0 - 0.2, 12.25)[0], PT_ZA - 2.75], [ax + 3.1, ys(PT_YF0 - 0.2, 12.25)[1], PT_ZA - 2.19]))   # tie bar
        parts.append(box([ax - 2.6, ys(10.2, 12.0)[0], PT_H - 0.01], [ax + 2.6, ys(10.2, 12.0)[1], PT_ZA - 2.74]))                    # its shim
        for dx in (-2.4, 2.4):
            parts.append(bolt_y(ax + dx, sy * 12.0, PT_ZA - 1.75, sy, 0.24))
            parts.append(bolt_y(ax + dx, sy * 12.0, PT_ZA + 0.7, sy, 0.2))
    return union(parts)


def _pt_wheelset(ax):
    """Two 36 in wheels on their axle with clasp brake shoes; a jacking block under the axle's middle."""
    r = PT_WR
    parts = [cyl_y(-PT_YW0 - 0.1, PT_YW0 + 0.1, ax, PT_ZA, 1.0, 40)]
    parts.append(along_y(poly([(ax - 1.6, PT_H - 0.01), (ax + 1.6, PT_H - 0.01), (ax + 0.75, PT_ZA - 0.5), (ax - 0.75, PT_ZA - 0.5)]), -1.5, 1.5))
    for sy in (-1.0, 1.0):
        w = cyl_y(*sorted((sy * PT_YW0, sy * PT_YW1)), ax, PT_ZA, r, 128) + cyl_y(*sorted((sy * PT_YW0, sy * (PT_YW0 + 0.38))), ax, PT_ZA, r + 0.33, 128)
        dish = cyl_y(*sorted((sy * (PT_YW1 - 0.25), sy * (PT_YW1 + 0.1))), ax, PT_ZA, r - 0.85, 96) - cyl_y(-20, 20, ax, PT_ZA, 1.75, 48)
        back = cyl_y(*sorted((sy * (PT_YW0 - 0.1), sy * (PT_YW0 + 0.2))), ax, PT_ZA, r - 0.85, 96) - cyl_y(-20, 20, ax, PT_ZA, 1.75, 48)
        parts += [w - dish - back, cyl_y(*sorted((sy * (PT_YW1 - 0.3), sy * 9.6)), ax, PT_ZA, 1.6, 40)]
        parts.append(cyl_y(*sorted((sy * (PT_YW0 - 0.5), sy * (PT_YW0 + 0.3))), ax, PT_ZA, 1.4, 40))
        for sx in (-1.0, 1.0):
            pts = [(ax + sx * (r - 0.3), PT_ZA + 1.5), (ax + sx * (r + 0.7), PT_ZA + 1.5), (ax + sx * (r + 0.7), PT_ZA + 0.05), (ax + sx * (r - 0.1), PT_ZA - 0.8)]
            parts.append(along_y(poly(pts).hull(), *sorted((sy * (PT_YW0 + 0.42), sy * PT_YW1))))
            hang = [(ax + sx * (r + 0.25), PT_ZA + 1.4), (ax + sx * (r + 0.7), PT_ZA + 1.4), (ax + sx * (r + 0.7), PT_ZR1 - 0.4), (ax + sx * (r + 0.25), PT_ZR1 - 0.4)]
            parts.append(along_y(poly(hang), *sorted((sy * (PT_YW0 + 0.6), sy * (PT_YF0 + 0.05)))))   # hanger, up to the frame
    return union(parts)


def _pt_springs(x, y):
    """A bolster's elliptic springs seen end on: a pack of leaves, widest at the middle, on the spring plank."""
    z0, z1 = PT_H + 0.95, PT_ZA + 1.05
    zm = (z0 + z1) / 2
    w0 = 0.9
    w1 = w0 + (zm - z0)
    m = along_x(poly([(y - w0, z0), (y + w0, z0), (y + w1, zm), (y + w0, z1), (y - w0, z1), (y - w1, zm)]), x - 1.5, x + 1.5)
    slots = []
    for z in np.arange(z0 + 0.5, z1 - 0.2, 0.45):                                # the leaves
        for xs in (x - 1.5, x + 1.5):
            slots.append(box([xs - 0.18, y - 5, z], [xs + 0.18, y + 5, z + 0.15]))
    return m - union(slots)


def _pt_middle():
    """Between the sides: two transoms on their elliptic springs and spring planks, the centre bridge over the
    middle axle with the centre plate and side bearing arms, the end pieces."""
    parts = []
    y = PT_YF0 + 0.05
    for s in (-1.0, 1.0):
        x = s * PT_AX[2] / 2
        parts.append(box([x - 2.1, -y, PT_ZA + 1.0], [x + 2.1, y, PT_ZR1 - 0.3]))
        for yy in (-7.6, -4.6, 4.6, 7.6):
            for dx in (-1.6, 1.6):
                parts.append(bolt_z(x + dx, yy, PT_ZR1 - 0.3, 0.24, 0.25))
        parts.append(box([x - 1.0, -8.6, PT_ZR1 - 0.31], [x + 1.0, 8.6, PT_ZR1]))
        parts.append(box([x - 1.9, -7.4, PT_H - 0.01], [x + 1.9, 7.4, PT_H + 1.0]))                  # spring plank
        for yy in (-4.6, 4.6):
            parts.append(_pt_springs(x, yy))
    xi = PT_AX[2] / 2 - 2.0
    side = poly([(-xi - 0.1, PT_ZA + 1.0), (-xi + 0.9, PT_ZA + 1.9), (xi - 0.9, PT_ZA + 1.9), (xi + 0.1, PT_ZA + 1.0), (xi + 0.1, PT_ZR1 - 0.3), (xi - 1.4, PT_ZR1 + 0.5),
                 (-xi + 1.4, PT_ZR1 + 0.5), (-xi - 0.1, PT_ZR1 - 0.3)])
    parts.append(along_y(side, -2.6, 2.6))                                       # centre bridge
    parts.append(box([-0.6, -1.5, PT_ZA + 0.7], [0.6, 1.5, PT_ZA + 2.0]))        # its rest on the axle housing
    arm = poly([(2.5, PT_ZA + 1.9), (6.0, PT_ZR1 + 0.5 - 0.1), (6.9, PT_ZR1 + 0.5), (2.5, PT_ZR1 + 0.5)])
    for s in (-1.0, 1.0):
        a = along_x(arm, -1.3, 1.3)
        parts.append(a if s > 0 else a.mirror([0, 1, 0]))
        parts.append(box([-1.0, s * 5.6 - 0.9, PT_ZR1 + 0.49], [1.0, s * 5.6 + 0.9, PT_ZR1 + 0.85]))   # side bearing
    zc = PT_ZR1 + 0.5
    parts.append((rev_z([(0.0, zc - 0.01), (2.4, zc - 0.01), (2.4, zc + 0.8), (1.9, zc + 0.8), (1.9, zc + 0.3), (0.65, zc + 0.3), (0.65, zc + 0.7), (0.3, zc + 0.7),
                         (0.3, zc + 0.1), (0.0, zc + 0.1)], 72)))                # centre plate and its pin
    x0, x1 = PT_L - 2.4, PT_L                                                    # end pieces, their undersides at 45 degrees
    sec = poly([(x0, PT_ZR1 - 0.2), (x0, PT_ZR0 - 0.4), (x0 + 0.5, PT_ZR0 - 0.4), (x1, PT_ZR0 + 1.5), (x1, PT_ZR1 - 0.7), (x1 - 0.5, PT_ZR1 - 0.2)])
    end = along_y(sec, -y, y)
    parts += [end, end.mirror([1, 0, 0])]
    for s in (-1.0, 1.0):
        for yy in (-7.0, -3.5, 0.0, 3.5, 7.0):
            parts.append(bolt_x(s * PT_L, yy, PT_ZR1 - 1.3, s, 0.22))
        for yy in (-6.0, 6.0):                                                   # brake cylinders on the end pieces' tops
            xb = s * (PT_L - 1.5)
            parts += [M.cylinder(0.45, 1.15, 1.15, 32).translate([xb, yy, PT_ZR1 - 0.21]), M.cylinder(1.3, 0.95, 0.95, 32).translate([xb, yy, PT_ZR1 + 0.23]),
                      M.cylinder(0.35, 0.45, 0.45, 6).translate([xb, yy, PT_ZR1 + 1.52])]
    return union(parts)


def _pt_blocking():
    """Two runners under the wheels and pedestals, a cross timber under each spring plank and axle block."""
    parts = []
    for sy in (-1.0, 1.0):
        parts.append(box([-PT_L - 1.2, min(sy * 7.0, sy * 12.8), 0.0], [PT_L + 1.2, max(sy * 7.0, sy * 12.8), PT_H]))
    for x, w in ((PT_AX[0], 1.9), (PT_AX[0] / 2, 2.4), (0.0, 1.9), (PT_AX[2] / 2, 2.4), (PT_AX[2], 1.9), (-PT_L - 0.1, 1.1), (PT_L + 0.1, 1.1)):
        parts.append(box([x - w, -7.01, 0.0], [x + w, 7.01, PT_H]))
    for s in (-1.0, 1.0):
        for y in (-9.9, -4.5, 4.5, 9.9):
            parts.append(bolt_z(s * (PT_L + 0.1), y, PT_H, 0.3, 0.3))
    return union(parts)


@solid
def passenger_truck():
    """A heavyweight passenger car's six-wheel truck on its shipping blocking, in one piece: cast side frames
    with their pedestals, drop equalizers and coil springs, journal boxes with hinged lids, three wheelsets
    with clasp brakes, the transoms on their elliptic springs, the centre bridge with the centre plate and
    side bearings, the end pieces with the brake cylinders. Blocking brown, truck gray."""
    parts = [_pt_blocking(), _pt_side(1.0), _pt_side(-1.0), _pt_middle()] + [_pt_wheelset(ax) for ax in PT_AX]
    return union(parts)


def scene_sixwheel():
    L = ft(40.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    m = passenger_truck()
    for x in (L * 0.26, L * 0.74):
        _place(s, m, "Cocoa Brown", (PT_H, "Titan Gray"), x, zd)
    return s


# ================================================================== 11. air brake equipment
AB_H = 1.8                   # pallet tops: brown below
AB_L, AB_W = 17.6, 25.4      # every pallet, along and across the car
AR_R = inch(8)               # reservoirs


def _reservoir():
    """A two-compartment air reservoir lying along y on z = 0's axis, 3 ft 6 in long: the welded shell with its
    domed ends, the bolted joint between the compartments, the mounting feet, the pipe bosses and plugs."""
    r, half = AR_R, 6.0
    prof = [(0.0, -half), (0.9, -half), (1.6, -half + 0.2), (2.05, -half + 0.6), (r, -half + 1.1), (r, half - 1.1), (2.05, half - 0.6), (1.6, half - 0.2),
            (0.9, half), (0.0, half)]
    shell = rev_z(prof, 96).rotate([-90, 0, 0])
    up = box([-20, -20, 0], [20, 20, 20])
    parts = [shell, cyl_y(-0.95, -0.35, 0, 0, r + 0.42, 72) ^ up]
    for a in range(15, 180, 25):                                                 # joint bolts, both faces
        x, z = polar(r + 0.2, a)
        parts += [bolt_y(x, -0.35, z, 1, 0.18), bolt_y(x, -0.95, z, -1, 0.18)]
    for y in (-half + 1.35, half - 1.35):                                        # weld beads
        parts.append(cyl_y(y - 0.12, y + 0.12, 0, 0, r + 0.12, 72) ^ up)
    for y in (-3.4, 2.6):                                                        # mounting feet on top
        parts.append(box([-1.0, y - 0.6, r - 0.6], [1.0, y + 0.6, r + 0.35]))
        for x in (-0.65, 0.65):
            parts.append(bolt_z(x, y, r + 0.35, 0.2, 0.2))
    for y in (-2.0, 0.6, 4.1):                                                   # pipe bosses with their plugs
        parts += [M.cylinder(0.9, 0.5, 0.5, 20).translate([0, y, r - 0.4]), M.cylinder(0.3, 0.3, 0.3, 4).translate([0, y, r + 0.49])]
    return union(parts)


@solid
def reservoir_bed():
    """Six two-compartment air reservoirs lying in a grooved timber bed, three abreast and two
    long."""
    parts = [box([-AB_L / 2, -AB_W / 2, 0.0], [AB_L / 2, AB_W / 2, AB_H]) -
             union([box([x - 0.11, -AB_W, AB_H - 0.25], [x + 0.11, AB_W, AB_H + 1]) for x in (-2.75, 2.75)] +
                   [box([-AB_L, y - 1.5, -1], [AB_L, y + 1.5, 0.8]) for y in (-6.3, 6.3)])]
    tank = _reservoir()
    z = AB_H + AR_R / S2
    clip = box([-50, -50, AB_H - 0.3], [50, 50, 50])
    for x in (-5.5, 0.0, 5.5):
        for y, turn in ((-6.25, 0.0), (6.25, 180.0)):
            parts.append(tank.rotate([0, 0, turn]).translate([x, y, z]) ^ clip)
    return union(parts)


def _brake_valve():
    """A freight car control valve standing on its foot: the pipe bracket with its flanged pipe ends and strainer
    cap, the service portion one side and the bigger emergency portion the other, their covers and nuts."""
    parts = [box([-1.15, -1.0, 0.0], [1.15, 1.0, 3.5]), box([-1.5, -1.3, 0.0], [1.5, 1.3, 0.5]), M.cylinder(0.5, 0.75, 0.75, 6).translate([0, 0, 3.49])]
    for sy, r, h in ((1.0, 1.15, 1.0), (-1.0, 1.4, 0.8)):
        zc = 0.1 + r + h
        parts.append(boss_y(0.0, sy * 0.99, zc, r, sy * h, 40))
        parts.append(boss_y(0.0, sy * (0.98 + h), zc, r * 0.62, sy * 0.45, 32))
        for k in range(6):
            x, dz = polar(r - 0.24, 60 * k + 30)
            parts.append(bolt_y(x, sy * (0.99 + h), zc + dz, sy, 0.16))
    for s in (-1.0, 1.0):
        parts += [boss_x(s * 1.14, 0.0, 2.6, 0.55, s * 0.4, 24), bolt_z(s * 1.25, 1.05, 0.5, 0.2, 0.25), bolt_z(s * 1.25, -1.05, 0.5, 0.2, 0.25)]
    return union(parts)


@solid
def valve_pallet():
    """Sixteen freight car control valves standing on a pallet, four rows of four."""
    parts = [_plank_skid(AB_L, AB_W, AB_H, plank=2.95)]
    v = _brake_valve()
    for i in range(4):
        for j in range(4):
            parts.append(v.translate([(i - 1.5) * 4.2, (j - 1.5) * 6.0 + 0.1, AB_H - 0.01]))
    return union(parts)


def _brake_cylinder():
    """A freight car brake cylinder standing on its pressure head: the head's bolted flange, the barrel with
    its band, the coned front head, the hollow rod and the push rod with its jaw, the mounting lugs."""
    m = rev_z([(0.0, 0.0), (2.4, 0.0), (2.4, 0.6), (1.95, 0.6), (1.95, 2.1), (2.1, 2.25), (2.1, 2.6), (1.95, 2.75), (1.95, 4.1), (2.2, 4.35), (2.2, 4.8),
               (1.9, 4.8), (0.95, 5.75), (0.95, 6.0), (0.62, 6.0), (0.62, 6.9), (0.0, 6.9)], 72)
    parts = [m] + bolt_circle(0, 0, 0.6, 2.16, 8, 0.2, 0.25, 22.5) + bolt_circle(0, 0, 4.8, 2.0, 8, 0.17, 0.2, 22.5)
    jaw = along_y(cs_union([rrect(-0.55, 6.8, 0.55, 8.4, 0.25)]) - circle((0.0, 7.9), 0.22, 12), -0.42, 0.42)
    parts.append(jaw)
    for s in (-1.0, 1.0):
        parts.append(box([s * 1.5, -0.75, 0.0], [s * 2.55, 0.75, 1.5]))
    return union(parts)


@solid
def cylinder_pallet():
    """Twelve brake cylinders standing on a pallet, push rods up."""
    parts = [_plank_skid(AB_L, AB_W, AB_H, plank=2.95)]
    c = _brake_cylinder()
    for i in range(3):
        for j in range(4):
            parts.append(c.rotate([0, 0, 90]).translate([(i - 1) * 5.7, (j - 1.5) * 6.1, AB_H - 0.01]))
    return union(parts)


def _hose():
    """An air hose lying along x: the pipe nipple, the clamps, the hose, the hooked coupling head."""
    z = 0.42 / S2
    parts = [cyl_x(0.9, 6.0, 0.0, z, 0.42, 24), cyl_x(0.0, 1.0, 0.0, z, 0.5, 6), cyl_x(1.2, 1.55, 0.0, z, 0.56, 24), cyl_x(5.1, 5.45, 0.0, z, 0.56, 24)]
    head = cs_union([circle((7.1, 0.25), 0.82, 32), poly([(5.7, -0.35), (7.0, -0.55), (7.9, -0.35), (8.3, 0.35), (8.0, 1.0), (7.55, 0.9), (7.6, 0.3), (6.6, 0.9), (5.7, 0.35)])])
    parts.append(ext_z(head, 0.0, 0.8))
    parts.append(M.cylinder(0.3, 0.55, 0.55, 24).translate([7.1, 0.25, 0.79]) - M.cylinder(1, 0.3, 0.3, 16).translate([7.1, 0.25, 0.8]))
    return union(parts) ^ box([-5, -5, 0], [15, 5, 9])


def _angle_cock():
    """An angle cock standing on its pipe end: the body, the key with its cap, the handle, the hose outlet."""
    m = rev_z([(0.0, 0.0), (0.72, 0.0), (0.72, 0.4), (0.5, 0.6), (0.8, 0.95), (0.8, 1.7), (0.55, 1.95), (0.55, 2.2), (0.0, 2.2)], 32)
    out = M.hull(union([cyl_x(0.0, 1.3, 0.0, 1.45, 0.42, 20), box([0.0, -0.35, 0.3], [0.1, 0.35, 0.35])]))
    return union([m, out, box([-1.5, -0.24, 2.0], [0.5, 0.24, 2.4])])


def _slack_adjuster():
    """An automatic slack adjuster lying along x: the housing with its bands, the rod, a jaw at each end."""
    z = 0.62
    foot = lambda r: cs_union([circle((0.0, z), r, 40), CS.square((2 * r * 0.8, z)).translate((-r * 0.8, 0.0))])
    parts = [along_x(foot(0.62), 2.0, 9.0), along_x(foot(0.42) ^ above(0.0), 1.0, 13.6)]
    for x in (2.0, 4.6, 8.6):
        parts.append(along_x(foot(0.8), x, x + 0.5))
    for x0, x1 in ((0.0, 1.5), (13.2, 14.7)):
        parts.append(box([x0, -0.6, 0.0], [x1, 0.6, 1.15]) - M.cylinder(5, 0.25, 0.25, 16).translate([(x0 + x1) / 2, 0, 0.4]))
    return union(parts) ^ box([-5, -5, 0], [25, 5, 9])


@solid
def hose_pallet():
    """The car's small brake gear on a pallet: ten air hoses with their coupling heads, eight angle cocks and
    three slack adjusters."""
    h = AB_H
    parts = [_plank_skid(AB_L, AB_W, h, plank=2.95)]
    hose = _hose()
    for k in range(10):                                                          # two rows, heads to the outside
        m = hose if k % 2 else hose.rotate([0, 0, 180])
        parts.append(m.translate([0.15 if k % 2 else -0.15, -11.0 + 2.45 * (k // 2), h - 0.01]))
    cock = _angle_cock()
    for k in range(8):
        parts.append(cock.rotate([0, 0, 90.0 if k < 4 else -90.0]).translate([-6.3 + 4.2 * (k % 4), 2.6 if k < 4 else 5.6, h - 0.01]))
    adj = _slack_adjuster().translate([-7.35, 0, 0])
    for k in range(3):
        parts.append((adj if k % 2 else adj.rotate([0, 0, 180])).translate([0, 8.2 + 1.75 * k, h - 0.01]))
    return union(parts)


def scene_airbrake():
    L = ft(40.0)
    s = F._car(L, "ttx_yellow")
    zd = F.deck()
    load = [(reservoir_bed, "Black"), (cylinder_pallet, "Gray"), (hose_pallet, "Black"), (valve_pallet, "Titan Gray"), (cylinder_pallet, "Gray"), (reservoir_bed, "Black")]
    for k, (m, c) in enumerate(load):
        _place(s, m(), "Cocoa Brown", (AB_H, c), L / 2 + (k - 2.5) * 22.4, zd)
    return s


SCENES = {"appliances": scene_appliances, "couplers": scene_couplers, "sixwheel": scene_sixwheel, "airbrake": scene_airbrake}
