"""Flatcar loads: the works batch, continued (LOADS_WORKS.md): aviation. Made for the 0.2 mm nozzle at 0.10 mm
layers, to the rules in hoarch.flatloads3. Generic hardware: no maker's, airline or service marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, inch, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, cut_ring, loft, polar
from .flatloads5c import above, bolt_circle
from .flatloads6b import blocked
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


def keeled(profile, z, zb, web):
    """A body of revolution about the x axis at height z from a profile [(x, r), ...], its underside brought down
    at 45 degrees to a web (half width ``web``) standing on zb: it prints lying down without support."""
    parts = []
    for (xa, ra), (xb, rb) in zip(profile[:-1], profile[1:]):
        if xb - xa > 1e-6 and max(ra, rb) > 0:
            a, b = (along_x(tear((0.0, z), max(r, 0.02), 96), x, x + 0.01) for x, r in ((xa, ra), (xb - 0.01, rb)))
            parts.append(M.hull(a + b))
    x0, x1 = profile[0][0], profile[-1][0]
    parts.append(box([x0, -web, zb], [x1, web, z]))
    return union(parts) ^ box([-999, -99, zb], [999, 99, 999])


# ================================================================== 6. jet engines
JE_H = 3.0                   # the transport stand: blue below, the engine above
JE_R = 9.0                   # the fan case
JE_Z = JE_H + 10.2           # the engine's axis
JE_PROFILE = [(0.0, 9.0), (1.0, 9.2), (1.0, 8.9), (7.4, 8.9), (7.4, 9.2), (8.2, 9.2), (8.2, 6.4), (10.4, 4.6), (13.8, 4.4), (15.0, 5.0), (19.4, 5.0), (20.2, 4.4), (24.6, 4.7),
              (29.4, 5.4), (30.6, 5.4), (33.4, 4.2), (36.2, 3.4)]


@solid
def jet_engine():
    """A high-bypass jet engine on its transport stand: the fan in its case with twenty-two swept blades and the
    spinner, the case's flanges, bolt rows and oil tank, the core with its compressor, combustor and turbine
    flanges, pipes and harnesses round it, the accessory gearbox underneath, the exhaust cone and nozzle, the
    mounts; the stand with its tow lugs, casters and shackles. Stand blue, engine gray."""
    h, z = JE_H, JE_Z
    x0, x1 = -1.2, 37.6
    W = 8.6
    stand = box([x0, -W, 0.0], [x1, W, h])
    cuts = [box([a, y0, -1], [b, y1, 9]) for a, b in ((2.6, 10.6), (13.4, 21.4), (24.2, 34.4)) for y0, y1 in ((-W + 2.0, -2.4), (2.4, W - 2.0))]
    for s in (-1.0, 1.0):
        cuts += [box([a, min(s * (W - 0.4), s * 99), 0.7], [a + 10.6, max(s * (W - 0.4), s * 99), h - 0.7]) for a in (0.4, 12.4, 24.6)]
    parts = [stand - union(cuts)]
    cuts = []
    for x in (x0 + 1.3, x1 - 1.3):                                               # shackle posts at its corners
        for s in (-1.0, 1.0):
            y = s * (W - 0.9)
            parts.append(union([box([x - 0.9, y - 0.4, h - 0.01], [x + 0.9, y + 0.4, h + 0.9]), cyl_y(y - 0.4, y + 0.4, x, h + 0.9, 0.9, 24)]) - cyl_y(-99, 99, x, h + 0.95, 0.4, 16))
    parts.append(keeled(JE_PROFILE, z, h - 0.01, 1.3))
    for x in (1.6, 7.9):                                                         # fan case saddles and their straps
        parts.append(along_x(poly([(-7.4, h - 0.01), (7.4, h - 0.01), (7.4, h + 1.2), (JE_R * math.cos(math.radians(-18)), z + JE_R * math.sin(math.radians(-18))), (0.0, z),
                                   (-JE_R * math.cos(math.radians(-18)), z + JE_R * math.sin(math.radians(-18))), (-7.4, h + 1.2)]), x - 0.6, x + 0.6))
    parts.append(along_x(poly([(-5.4, h - 0.01), (5.4, h - 0.01), (5.4, h + 1.2), (5.0, z - 1.8), (0.0, z), (-5.0, z - 1.8), (-5.4, h + 1.2)]), 28.8, 30.2))   # aft mount frame
    cuts.append(cyl_x(-0.1, 2.2, 0.0, z, 8.4, 128))                              # inlet, with the fan in it
    fan = [cyl_x(0.9, 2.3, 0.0, z, 2.6, 64), M.cylinder(1.0, 0.5, 2.6, 48).rotate([0, 90, 0]).translate([-0.09, 0, z])]    # hub and spinner
    for k in range(22):
        a = 360.0 * k / 22
        p = [polar(2.3, a), polar(8.6, a + 9), polar(8.6, a + 6.4), polar(2.3, a - 6)]
        q = [polar(2.3, a + 11), polar(8.6, a + 14.5), polar(8.6, a + 11.9), polar(2.3, a + 5)]
        fan.append(M.hull_points([(0.95, y, z + v) for y, v in p] + [(2.25, y, z + v) for y, v in q]))
    for a in np.arange(-20, 201, 15.0):                                          # case flange bolts
        for x, d, r in ((1.0, 1, 9.05), (7.4, -1, 9.05), (8.2, 1, 8.7)):
            y, v = polar(r, a)
            parts.append(bolt_x(x, y, z + v, d, 0.18))
    up = above(z)
    for x, r in ((4.0, 9.1),):
        parts.append(along_x(circle((0.0, z), r, 128) ^ up, x - 0.25, x + 0.25))
    tank = M.hull(union([box([4.6, 7.0, z - 0.6], [7.0, 8.6, z - 0.59]), box([4.6, 7.0, z + 1.2], [7.0, 10.0, z + 4.4])]))   # oil tank on the case
    parts += [tank, M.cylinder(0.4, 0.5, 0.5, 6).translate([5.8, 9.2, z + 4.39]), along_y(rrect(3.4, z + 1.0, 6.8, z + 3.2, 0.4), -9.3, -8.0)]
    for x, r in ((10.6, 4.95), (12.2, 4.85), (15.0, 5.3), (17.2, 5.25), (19.4, 5.3), (22.4, 4.95), (24.8, 5.05), (27.0, 5.45), (29.4, 5.75), (31.0, 5.7)):   # core flanges
        parts.append(along_x(circle((0.0, z), r, 96) ^ up, x - 0.2, x + 0.2))
        for a in range(12, 180, 24):
            y, v = polar(r - 0.18, a)
            parts.append(bolt_x(x + 0.2, y, z + v, 1, 0.16))
    for a, r0, xa, xb in ((35, 0.38, 9.4, 27.0), (62, 0.28, 10.0, 22.4), (118, 0.32, 10.0, 25.0), (148, 0.38, 9.4, 29.4), (92, 0.24, 11.0, 19.4)):   # pipes along the core
        y, v = polar(5.35, a)
        parts.append(cyl_x(xa, xb, y, z + v, r0, 14))
        clip = circle((y, z + v), r0 + 0.17, 14) ^ above(z + v)
        parts += [along_x(clip, x - 0.2, x + 0.2) for x in np.arange(xa + 2.0, xb - 1.0, 3.6)]
    for a in range(18, 180, 24):                                                 # fuel nozzles round the combustor
        y, v = polar(4.9, a)
        parts.append(M.cylinder(0.9, 0.24, 0.24, 10).rotate([a - 90, 0, 0]).translate([18.4, y, z + v]))
    parts.append(box([10.2, -3.2, h - 0.01], [20.0, 3.2, h + 2.6]))              # accessory gearbox on the stand's beam
    parts += [boss_y(x, -3.19, h + 1.4, r, -0.45, 24) for x, r in ((11.6, 0.95), (14.0, 1.05), (16.4, 0.8), (18.5, 0.95))]
    parts += [boss_y(x, 3.19, h + 1.4, r, 0.45, 24) for x, r in ((12.0, 1.05), (15.0, 0.9), (18.0, 1.05))]
    for x in (9.4, 27.6):                                                        # mounts on top
        r = 5.0 if x < 20 else 5.1
        parts += [box([x - 0.9, -1.5, z + r - 1.2], [x + 0.9, 1.5, z + r + 1.0]), box([x - 0.6, -0.5, z + r + 0.99], [x + 0.6, 0.5, z + r + 1.8])]
    cuts.append(cyl_x(33.6, 40.0, 0.0, z, 2.75, 64))                             # nozzle, the exhaust cone in it
    cone = rev_z([(0.0, 0.0), (2.0, 0.0), (1.5, 1.4), (0.6, 2.7), (0.0, 2.9)], 48).rotate([0, 90, 0]).translate([33.5, 0, z])
    struts = [box([33.5, -0.2, -2.9], [34.9, 0.2, 2.9]).rotate([60 * k, 0, 0]).translate([0, 0, z]) for k in range(3)]
    return (union(parts) - union(cuts)) + union(fan) + cone + union(struts)


@solid
def cowl_pallet():
    """The engines' cowls on a pallet: four fan cowl halves standing on end, nested in pairs, with their hinge
    lugs, latches, stiffeners and scoops."""
    h = 2.0
    parts = [_plank_skid(24.0, 25.4, h, plank=2.9)]

    def half(r, hh):
        sec = cs_union([circle((0.0, 0.0), r, 128) - circle((0.0, 0.0), r - 0.9, 128)]) ^ CS.square((40.0, 40.0)).translate((-20.0, 0.6))
        m = [ext_z(sec, 0.0, hh)]
        for a in (35, 90, 145):                                                  # stiffeners inside
            x, y = polar(r - 1.05, a)
            m.append(box([-0.3, -0.45, 0.0], [0.3, 0.45, hh - 1.0]).rotate([0, 0, a - 90]).translate([x, y, 0]))
        for z in (2.2, hh / 2, hh - 2.2):                                        # hinge lugs and latches at the edges
            for s in (-1.0, 1.0):
                m.append(M.hull(union([box([s * (r - 0.45) - 0.45, 0.1, z - 0.4], [s * (r - 0.45) + 0.45, 0.9, z + 0.4]), box([s * (r - 0.45) - 0.45, 0.85, z - 1.0], [s * (r - 0.45) + 0.45, 0.9, z - 0.99])])))
        sx, sy = polar(r - 0.1, 62)
        scoop = M.hull(union([box([-0.9, -0.2, hh * 0.45], [0.9, 0.8, hh * 0.62]), box([-0.9, -0.2, hh * 0.45 - 1.0], [0.9, 0.0, hh * 0.45 - 0.99])]))
        m.append(scoop.rotate([0, 0, 62 - 90]).translate([sx, sy, 0]))
        return union(m)
    big, small = half(10.6, 12.0), half(8.0, 10.6)
    for s in (-1.0, 1.0):
        m = union([big, small])
        parts.append((m if s < 0 else m.rotate([0, 0, 180])).translate([0.0, s * 12.0, h - 0.01]) ^ box([-12, -12.7, 0], [12, 12.7, 60]))
    return union(parts)


def scene_jets():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    e = jet_engine()
    for x in (28.0, 71.0, 114.0):
        _place(s, e, "Marine Blue", (JE_H, "Light Gray"), x, zd)
    _place(s, cowl_pallet(), "Cocoa Brown", (2.0, "White"), 153.0, zd)
    return s


# ================================================================== 7. landing gear
LG_H = 2.4                   # the shipping frames
LG_R = 5.2                   # the main wheels
LG_Z = LG_H + LG_R / S2      # axles: the tires bed in the frame to their 45 degree line
LG_CH = 11.4                 # just over the tires: frame, bogie and tires black below, the leg bright above


def _aircraft_wheel(r, w):
    """An aircraft main wheel along +z from its inner face: the tire with its tread grooves and rounded
    shoulders, the rim's bead seat, the hub with its lightening holes, tie bolts and cap."""
    prof = [(0.0, 0.0), (r - 1.0, 0.0), (r - 0.35, 0.6), (r, 1.2), (r, w - 0.9), (r - 0.5, w - 0.3), (r - 1.5, w), (r - 2.0, w), (r - 2.2, w - 0.6), (1.5, w - 0.9), (1.3, w), (0.0, w)]
    m = rev_z(prof, 128)
    m = m - union([cut_ring(r - 0.22, r + 1, w / 2 + d - 0.11, w / 2 + d + 0.11, 128) for d in (-0.75, -0.25, 0.25, 0.75)])
    holes = [M.cylinder(2, 0.36, 0.36, 16).translate([*polar(r - 2.95, 40 * k), w - 1.3]) for k in range(9)]
    return union([m - union(holes)] + bolt_circle(0, 0, w - 0.01, 0.95, 6, 0.17, 0.2))


@solid
def main_gear():
    """An airliner's main landing gear leg standing on its four wheels in its shipping frame: the bogie beam and
    axles, the tires bedded in the frame, brake housings, the chromed piston, the torque links, the outer
    cylinder with its collars and hydraulic lines, the side brace and retraction jack up to the trunnion.
    Black to the top of the tires, bright above."""
    h, z = LG_H, LG_Z
    parts = [_plank_skid(25.0, 21.0, h, plank=3.1)]
    steel = []
    wheel = _aircraft_wheel(LG_R, 3.5)
    for x in (-6.2, 6.2):
        steel.append(cyl_y(-6.4, 6.4, x, z, 1.0, 40))
        for s in (-1.0, 1.0):
            steel.append(wheel.rotate([-90 * s, 0, 0]).translate([x, s * 2.9, z]))
            steel.append(cyl_y(*sorted((s * 1.6, s * 3.0)), x, z, 2.2, 40))       # brake housing
    beam = cs_union([circle((-6.2, z), 1.7, 40), circle((6.2, z), 1.7, 40)]).hull()
    steel.append(along_y(beam, -1.15, 1.15))                                     # bogie beam on its packing
    for x in (-6.2, 0.0, 6.2):
        steel.append(along_y(poly([(x - 1.9, h - 0.01), (x + 1.9, h - 0.01), (x + 1.2, z - 1.2), (x - 1.2, z - 1.2)]), -1.1, 1.1))
    body = union(steel) ^ box([-50, -50, h - 0.3], [50, 50, 50])
    top = h + 34.0
    leg = [rev_z([(0.0, z), (2.2, z), (2.2, z + 2.6), (1.65, z + 3.15), (1.65, z + 10.9), (2.0, z + 11.25), (2.45, z + 11.7), (2.45, z + 12.7), (2.05, z + 13.1), (2.05, z + 18.0),
                  (2.45, z + 18.4), (2.45, z + 19.6), (2.05, z + 20.0), (2.05, top - 2.0), (0.0, top - 2.0)], 56)]
    leg.append(M.hull(union([box([-2.0, -2.0, top - 7.6], [2.0, 2.0, top - 7.59]), box([-7.6, -1.5, top - 2.0], [7.6, 1.5, top - 1.99])])))   # flared to the trunnion
    leg.append(along_x(circle((0.0, top - 1.0), 1.75, 48) ^ above(top - 2.0), -8.6, 8.6))
    leg.append(box([-7.6, -1.5, top - 2.01], [7.6, 1.5, top - 1.0]))
    for s in (-1.0, 1.0):
        leg += [along_x(circle((0.0, top - 1.0), 1.2, 32) ^ above(top - 1.85), *sorted((s * 8.59, s * 9.4)))]
    link = poly([(1.2, z + 2.2), (2.4, z + 2.2), (4.9, z + 6.5), (4.9, z + 7.7), (2.6, z + 12.2), (1.6, z + 12.2), (1.6, z + 10.8), (3.7, z + 7.1), (1.2, z + 3.6)])   # torque links
    leg += [along_y(link, -0.7, 0.7), cyl_y(-1.0, 1.0, 4.5, z + 7.1, 0.55, 20)]
    brace = M.hull(union([box([-0.6, 1.6, z + 12.4], [0.6, 2.6, z + 12.41]), box([-0.6, 7.6, z + 20.6], [0.6, 8.6, z + 20.61])]))           # side brace, up and out
    leg += [brace, box([-1.0, 7.2, z + 20.0], [1.0, 9.0, z + 21.6]) ^ along_x(poly([(6.9, z + 19.9), (7.3, z + 19.9), (9.0, z + 20.9), (9.0, z + 21.6), (6.9, z + 21.6)]), -2, 2)]
    leg += [M.hull(union([box([-0.45, -3.0, z + 13.6], [0.45, -1.9, z + 13.61]), box([-0.45, -7.4, z + 20.4], [0.45, -6.4, z + 20.41])])), M.cylinder(1.4, 0.75, 0.75, 20).translate([0, -6.9, z + 20.3])]   # jack
    for a in (150, 210):                                                         # hydraulic lines down the leg
        x, y = polar(2.15, a)
        leg.append(M.cylinder(top - 7.0 - z - 11.7, 0.24, 0.24, 10).translate([x, y, z + 11.7]))
    for zz, r in ((z + 12.2, 2.45), (z + 19.0, 2.45)):
        leg += [M.cylinder(0.5, 0.3, 0.3, 6).rotate([0, 90, 0]).translate([r - 0.05, 0, zz]).rotate([0, 0, a]) for a in (-60, 60, 120, 240)]
    return union(parts + [body, union(leg)])


def _brake_stack():
    """A carbon brake stack lying flat: rotors and stators in turn, the piston housing on top."""
    parts = [M.cylinder(0.5, 2.3 if k % 2 == 0 else 2.05, 2.3 if k % 2 == 0 else 2.05, 56).translate([0, 0, 0.49 * k]) for k in range(6)]
    parts.append(M.cylinder(0.8, 2.15, 2.15, 56).translate([0, 0, 2.9]))
    parts += [M.cylinder(0.35, 0.42, 0.42, 16).translate([*polar(1.6, 60 * k), 3.69]) for k in range(6)]
    return union(parts) - M.cylinder(9, 0.95, 0.95, 36).translate([0, 0, 0.5])


@solid
def wheel_pallet():
    """Spares for the gear on a pallet: four main wheels lying flat with their hubs up and three carbon brake
    stacks between them."""
    h = 2.0
    parts = [_plank_skid(22.4, 25.4, h, plank=2.8)]
    wheel = _aircraft_wheel(LG_R, 3.5)
    parts += [wheel.translate([x, y, h - 0.01]) for x in (-5.6, 5.6) for y in (-7.2, 7.2)]
    parts += [_brake_stack().translate([x, 0, h - 0.01]) for x in (-8.4, 0.0, 8.4)]
    return union(parts)


def scene_landinggear():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x in (14.5, 41.5, 98.0, 125.0):
        _place(s, main_gear(), "Black", (LG_CH, "Silver"), x, zd)
    _place(s, wheel_pallet(), "Cocoa Brown", (2.0, "Black"), L / 2, zd)
    return s


# ================================================================== 8. helicopter transmissions and rotor blades
HR_H = 2.4                   # the stand: orange below, the gearbox gray above
HB_H = 2.0                   # the blade rack's timbers


@solid
def rotor_head():
    """A helicopter's main gearbox with its rotor head, standing on its shipping stand: the ribbed case with its
    bolted flanges, two engine input housings and the tail take-off, oil pump and filter, three servo
    actuators, the swashplate, five pitch links up to the blade grips, the hub with its pins and dampers, the
    cap."""
    h = HR_H
    base = box([-8.7, -8.7, 0.0], [8.7, 8.7, h])
    cuts = [box([xf - 1.5, -20, -1], [xf + 1.5, 20, 1.0]) for xf in (-4.4, 4.4)]
    cuts += [ext_z(poly([(7.9, 7.9), (7.9, 4.4), (4.4, 7.9)]), -1, 9).rotate([0, 0, 90 * a]) for a in range(4)]
    parts = [base - union(cuts)]
    parts.append(rev_z([(0.0, h - 0.01), (5.4, h - 0.01), (5.4, h + 0.7), (4.7, h + 0.7), (4.4, h + 4.4), (4.75, h + 4.75), (4.75, h + 5.4), (4.2, h + 5.4), (3.4, h + 7.4), (3.4, h + 8.0),
                        (1.9, h + 8.0), (1.9, h + 8.75), (5.4, h + 12.25), (5.4, h + 13.1), (4.6, h + 13.4), (1.9, h + 13.4), (1.9, h + 16.55), (2.9, h + 17.55), (2.9, h + 20.8),
                        (1.6, h + 20.8), (1.6, h + 21.6), (2.2, h + 22.0), (1.7, h + 22.9), (0.0, h + 23.4)], 96))
    parts += bolt_circle(0, 0, h + 0.7, 5.05, 20, 0.2, 0.25) + bolt_circle(0, 0, h + 5.4, 4.48, 20, 0.18, 0.25, 9.0) + bolt_circle(0, 0, h + 20.8, 2.25, 10, 0.24, 0.3)
    for k in range(12):                                                          # case ribs
        parts.append(M.hull_points([(r, w, zz) for w in (-0.2, 0.2) for r, zz in ((3.0, h + 0.6), (5.1, h + 0.6), (4.75, h + 4.8), (3.0, h + 4.8))]).rotate([0, 0, 30 * k + 15]))
    for a, r, ln in ((-32, 1.55, 3.4), (32, 1.55, 3.4), (180, 1.2, 3.0)):        # input housings, tail take-off
        m = [boss_x(4.0, 0.0, h + 3.4, r, ln, 40), boss_x(4.0 + ln - 0.01, 0.0, h + 3.4, r * 0.55, 0.45, 24)]
        m += [bolt_x(4.0 + ln, *(np.array(polar(r - 0.25, 60 * k + 30)) + np.array([0.0, h + 3.4])), 1, 0.17) for k in range(6)]
        parts.append(union(m).rotate([0, 0, a]))
    pump = union([M.cylinder(3.6, 1.0, 1.0, 28).translate([5.6, 0, h - 0.01]), M.cylinder(0.4, 1.25, 1.25, 6).translate([5.6, 0, h + 3.5])])
    parts += [pump.rotate([0, 0, 100]), pump.rotate([0, 0, 135])]
    parts.append(box([3.6, -1.4, h + 0.6], [5.9, 1.4, h + 3.2]).rotate([0, 0, -110]))
    for k in range(3):                                                           # servos up to the swashplate
        sv = union([M.cylinder(3.3, 0.72, 0.72, 24).translate([4.0, 0, h + 5.3]), M.cylinder(3.0, 0.4, 0.4, 16).translate([4.0, 0, h + 8.5])])
        parts.append(sv.rotate([0, 0, 120 * k + 60]))
    zb = h + 17.9                                                                # the grips' underside
    for k in range(5):
        prof = poly([(1.0, zb), (6.0, zb), (7.7, zb + 1.7), (7.7, zb + 2.6), (1.0, zb + 2.6)])
        arm = [along_y(prof, -1.25, 1.25), M.cylinder(0.4, 0.7, 0.7, 24).translate([3.9, 0, zb + 2.59]), box([5.0, -0.8, zb + 2.59], [7.4, 0.8, zb + 3.0])]
        arm += [bolt_z(x, y, zb + 3.0, 0.24, 0.3) for x in (5.7, 6.8) for y in (-0.4, 0.4)]
        arm += [M.cylinder(zb - h - 13.7, 0.42, 0.42, 16).translate([5.0, 0, h + 13.0]), M.cylinder(0.75, 0.42, 1.15, 24).translate([5.0, 0, zb - 0.74])]   # pitch link
        parts.append(union(arm).rotate([0, 0, 72 * k]))
        damper = cyl_x(-1.6, 1.6, 0.0, 0.0, 0.5, 20).translate([0, 0, zb + 3.05])
        parts.append(damper.rotate([0, 0, 90]).translate([2.95, 0, 0]).rotate([0, 0, 72 * k]))
    return union(parts)


@solid
def rotor_blade_rack():
    """Eight helicopter rotor blades standing on their leading edges in a shipping rack: each blade with its
    airfoil, root fitting and bolts, trim tab and swept tip, held in three combs."""
    h = HB_H
    L = 92.0
    parts = [_plank_skid(L + 2.0, 25.4, h, plank=3.1)]
    sec = poly([(-0.18, 0.0), (0.18, 0.0), (0.42, 0.35), (0.55, 1.4), (0.5, 2.6), (0.24, 6.2), (-0.24, 6.2), (-0.5, 2.6), (-0.55, 1.4), (-0.42, 0.35)])   # (y, z), leading edge down
    outline = along_y(poly([(-L / 2, 0.0), (L / 2 - 4.0, 0.0), (L / 2, 3.0), (L / 2, 6.0), (L / 2 - 1.0, 6.2), (-L / 2 + 9.0, 6.2), (-L / 2 + 5.0, 4.6), (-L / 2, 4.6)]), -3, 3)
    blade = [along_x(sec, -L / 2, L / 2) ^ outline, box([-L / 2, -0.75, 0.0], [-L / 2 + 6.0, 0.75, 4.2]), box([12.0, -0.3, 6.0], [24.0, 0.3, 6.6])]
    for x in (-L / 2 + 1.4, -L / 2 + 3.6):
        for s in (-1.0, 1.0):
            blade += [bolt_y(x, s * 0.75, z, s, 0.4) for z in (1.3, 3.0)]
    blade = union(blade)
    for k in range(8):
        parts.append(blade.rotate([0, 0, 180.0 * (k % 2)]).translate([0, (k - 3.5) * 3.1, h - 0.01]))
    for x in (-28.0, 0.0, 28.0):                                                 # combs
        parts.append(box([x - 1.0, -12.4, h - 0.01], [x + 1.0, 12.4, h + 2.6]))
    return union(parts)


def scene_helirotor():
    L = ft(50.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, rotor_blade_rack(), "Cocoa Brown", (HB_H, "Black"), 54.0, zd)
    for x in (115.5, 137.5, 159.5):
        _place(s, rotor_head(), "Pumpkin Orange", (HR_H, "Gray"), x, zd)
    return s


SCENES = {"jets": scene_jets, "landinggear": scene_landinggear, "helirotor": scene_helirotor}
