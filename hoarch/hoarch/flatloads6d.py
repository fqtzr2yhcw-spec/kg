"""Flatcar loads: the works batch, continued (LOADS_WORKS.md): the shipyard. Made for the 0.2 mm nozzle at
0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no maker's, shipyard or navy marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, inch, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5 import wall_tear
from .flatloads5b import _plank_skid, cut_ring, gear_cs, loft, polar
from .flatloads5c import above, bolt_circle
from .flatloads6b import blocked
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)

# ================================================================== 10. marine diesel
MD_H = 2.4                   # skid and pallets: brown below
MD_P, MD_N = 6.6, 8          # cylinder pitch, cylinders
MD_L = MD_P * MD_N + 2.0     # the engine's length without its gear


@solid
def marine_diesel():
    """A tug's straight-eight diesel on its skid: the bedplate, the crankcase with sixteen clamped doors, eight
    separate cylinder jackets and heads with their rockers and pushrods, the camshaft box with a fuel pump and
    line to every cylinder, the water-cooled exhaust manifold down the other side, the control stand with its
    wheel and gauges at the front, the flywheel with its barring teeth, the reverse gear and its coupling."""
    h = MD_H
    parts, cuts = [_plank_skid(79.0, 18.0, h, plank=3.0).translate([31.4, 0, 0])], []
    zc = h + 5.4                                                                 # crankshaft
    half = [(6.9, h - 0.01), (6.9, h + 0.6), (6.3, h + 0.6), (6.3, h + 2.1), (6.7, h + 2.5), (6.7, h + 3.1), (5.7, h + 3.1), (4.9, h + 9.4), (5.4, h + 9.9), (5.4, h + 10.5), (0.0, h + 10.5)]
    parts.append(along_x(poly(half + [(-y, z) for y, z in half[-2::-1]]), 0.0, MD_L))                # bedplate and crankcase
    for x in np.arange(1.2, MD_L, 3.3):
        for s in (-1.0, 1.0):
            parts += [bolt_z(x, s * 6.62, h + 0.6, 0.22, 0.3), bolt_y(x, s * 6.7, h + 2.8, s, 0.18), bolt_z(x, s * 5.1, h + 10.5, 0.2, 0.25)]
    slope = math.degrees(math.atan2(0.8, 6.3))
    for k in range(MD_N):
        x = 1.0 + MD_P * (k + 0.5)
        for s in (-1.0, 1.0):                                                    # crankcase doors on the leaning sides
            door = union([along_y(rrect(-2.6, -2.2, 2.6, 2.2, 0.9), *sorted((-s * 0.3, s * 0.35))), along_y(rrect(-2.0, -1.6, 2.0, 1.6, 0.7), *sorted((s * 0.34, s * 0.55)))] +
                         [along_y(rrect(dx - 0.35, dz - 0.35, dx + 0.35, dz + 0.35, 0.15), *sorted((-s * 0.1, s * 0.7))) for dx in (-2.45, 2.45) for dz in (-1.1, 1.1)])
            parts.append(door.rotate([s * slope, 0, 0]).translate([x, s * 5.3, h + 6.3]))
        jac = rrect(x - 3.0, -3.8, x + 3.0, 3.8, 0.8)                            # jacket, its cover, the head
        parts += [ext_z(jac, h + 10.49, h + 16.6), ext_z(rrect(x - 3.15, -4.1, x + 3.15, 4.1, 0.8), h + 16.3, h + 17.0), ext_z(rrect(x - 2.75, -3.5, x + 2.75, 3.5, 0.9), h + 16.99, h + 19.4)]
        parts.append(along_y(rrect(x - 1.9, h + 11.6, x + 1.9, h + 15.4, 0.8), 3.79, 4.1))
        zt = h + 19.4
        for dx in (-2.2, 2.2):
            for y in (-2.9, 2.9):
                parts.append(bolt_z(x + dx, y, zt, 0.36, 0.5))
        parts.append(box([x - 1.7, -0.5, zt - 0.01], [x + 1.7, 0.5, zt + 1.1]))  # rocker bracket, rockers, valves, injector
        for dx in (-1.1, 1.1):
            parts += [M.hull(union([box([x + dx - 0.3, -4.2, zt + 1.0], [x + dx + 0.3, 2.2, zt + 1.3]), box([x + dx - 0.3, -0.6, zt + 0.99], [x + dx + 0.3, 0.6, zt + 1.75])])),
                      M.cylinder(1.05, 0.55, 0.55, 20).translate([x + dx, 1.9, zt - 0.01]),
                      M.cylinder(zt + 1.05 - h - 12.4, 0.3, 0.3, 12).translate([x + dx, -4.0, h + 12.4])]                              # pushrod, close along the jacket
        parts += [M.cylinder(1.5, 0.4, 0.4, 16).translate([x, 1.9, zt - 0.01]), M.cylinder(0.35, 0.55, 0.55, 6).translate([x, 1.9, zt + 1.2])]
        parts += [M.cylinder(1.9, 0.62, 0.62, 24).translate([x, -6.0, h + 12.5]), M.cylinder(0.4, 0.8, 0.8, 6).translate([x, -6.0, h + 13.6])]   # fuel pump
        line = [(-6.0, h + 14.2), (-6.0, h + 14.9), (-4.4, h + 16.6), (-4.4, h + 17.2)]
        dots = [M.cylinder(0.3, 0.24, 0.24, 10).translate([x, y, z]) for y, z in line]
        parts += [M.hull(a + b) for a, b in zip(dots[:-1], dots[1:])]
        parts.append(M.hull(union([box([x - 1.2, 3.7, h + 11.6], [x + 1.2, 3.8, h + 16.0]), box([x - 1.2, 6.4, h + 14.35], [x + 1.2, 6.5, h + 16.6])])))   # exhaust elbow
    parts.append(along_x(poly([(-4.0, h + 9.0), (-4.9, h + 9.0), (-6.8, h + 10.9), (-6.8, h + 12.6), (-3.7, h + 12.6), (-3.7, h + 9.0)]), 0.6, MD_L - 0.6))   # camshaft box
    for k in range(MD_N):
        x = 1.0 + MD_P * (k + 0.5)
        parts += [along_y(rrect(x - 2.4, h + 11.1, x + 2.4, h + 12.3, 0.3), -7.05, -6.79)] + [bolt_y(x + dx, -7.05, h + 11.7, -1, 0.18) for dx in (-1.9, 1.9)]
    ye, ze = 6.4, h + 16.7                                                       # exhaust manifold
    parts.append(along_x(tear((ye, ze), 1.55, 40), 0.8, MD_L + 2.4))
    for k in range(MD_N - 1):
        parts.append(along_x(circle((ye, ze), 1.85, 40) ^ above(ze), 1.0 + MD_P * (k + 1) - 0.3, 1.0 + MD_P * (k + 1) + 0.3))
    parts.append(loft(rrect(MD_L - 0.4, ye - 1.1, MD_L + 2.0, ye + 1.1, 0.5), ze + 1.0, rrect(MD_L - 0.8, ye - 1.5, MD_L + 2.4, ye + 1.5, 0.6), ze + 3.0))
    parts.append(ext_z(rrect(MD_L - 0.8, ye - 1.5, MD_L + 2.4, ye + 1.5, 0.6), ze + 2.99, ze + 3.5))
    parts.append(box([-3.6, -4.6, h - 0.01], [0.01, 4.6, h + 13.0]))             # front: chain case and control stand
    parts.append(box([-6.4, -4.2, h - 0.01], [-3.59, -0.4, h + 8.6]))
    parts.append(along_y(poly([(-6.4, h + 8.59), (-3.59, h + 8.59), (-3.59, h + 11.4), (-4.6, h + 11.4)]), -4.2, -0.4))                             # sloped gauge desk
    parts += [boss_x(-3.59, 2.2, h + 8.8, 1.5, -0.45, 40), boss_x(-3.59, 2.2, h + 4.2, 1.9, -0.9, 40)]
    for k in range(6):
        y, dz = polar(1.5, 60 * k)
        parts.append(bolt_x(-4.49, 2.2 + y, h + 4.2 + dz, -1, 0.18))
    wheel = cyl_x(-6.85, -6.39, -2.3, h + 5.6, 1.6, 48) - union([cyl_x(-7.0, -6.65, -2.3 + dy, h + 5.6 + dz, 0.4, 16) for dy, dz in (polar(0.95, 45 + 90 * k) for k in range(4))])
    parts.append(wheel)
    for y in (-3.4, -2.3, -1.2):                                                 # gauges on the desk
        parts.append(M.cylinder(0.45, 0.48, 0.48, 20).translate([0, 0, -0.1]).rotate([0, -math.degrees(math.atan2(2.8, 1.8)), 0]).translate([-5.5, y, h + 10.0]))
    xf = MD_L                                                                    # flywheel and its teeth
    parts.append(blocked(xf - 0.01, xf + 1.2, 1.8, 0.0, zc, h - 0.01, 1.0))
    parts.append(blocked(xf + 1.2, xf + 4.2, 5.1, 0.0, zc, h - 0.01))
    parts.append(along_x((gear_cs(5.5, 60, 0.35) ^ above(0.0)).translate((0.0, zc)), xf + 1.9, xf + 3.1))
    cuts.append(cyl_x(xf + 3.9, xf + 4.3, 0.0, zc, 4.2, 96) - cyl_x(xf, xf + 9, 0.0, zc, 2.2, 48))
    gx0, gx1 = xf + 5.0, xf + 13.6                                               # reverse gear
    parts.append(blocked(xf + 4.19, gx0 + 0.01, 1.8, 0.0, zc, h - 0.01, 1.0))
    parts.append(along_x(cs_union([circle((0.0, zc), 4.9, 96), CS.square((9.8, zc - h + 0.01)).translate((-4.9, h - 0.01))]), gx0, gx1))
    for x in (gx0 + 0.3, gx1 - 0.7):
        parts.append(along_x(cs_union([circle((0.0, zc), 5.3, 96), CS.square((10.6, zc - h + 0.01)).translate((-5.3, h - 0.01))]), x, x + 0.4))
    parts += [box([gx0 + 2.2, -1.6, zc + 4.5], [gx1 - 2.4, 1.6, zc + 5.5]), M.cylinder(3.6, 0.35, 0.35, 12).translate([gx0 + 4.3, 0.9, zc + 5.4]), M.cylinder(0.6, 0.6, 0.6, 16).translate([gx0 + 4.3, 0.9, zc + 8.8])]
    for x in (gx0 + 2.6, gx1 - 2.8):
        for y in (-1.25, 1.25):
            parts.append(bolt_z(x, y, zc + 5.5, 0.2, 0.25))
    parts += [boss_x(gx1 - 0.01, 0.0, zc, 2.6, 0.9, 48)] + [bolt_x(gx1 + 0.89, *(np.array(polar(2.1, 45 * k)) + np.array([0.0, zc])), 1, 0.26) for k in range(8)]
    return union(parts) - union(cuts)


@solid
def receiver_pallet():
    """Three starting-air receivers standing on a pallet: the skirt, the welded shell with its domed head, the
    head valve with its handwheel, the relief valve, the gauge and drain."""
    h = MD_H
    parts = [_plank_skid(13.0, 24.0, h, plank=2.6)]
    m = [rev_z([(0.0, 0.0), (3.3, 0.0), (3.3, 0.5), (3.0, 0.5), (3.0, 1.6), (3.2, 1.8), (3.2, 7.2), (3.32, 7.32), (3.32, 7.6), (3.2, 7.72), (3.2, 13.2), (3.0, 14.1), (2.4, 14.9), (1.4, 15.4), (0.9, 15.5),
                (0.9, 15.9), (0.5, 15.9), (0.5, 16.8), (1.1, 17.4), (1.1, 17.75), (0.0, 17.75)], 72)]
    m += [M.cylinder(1.6, 0.35, 0.35, 12).translate([1.7, 0.0, 14.7]), M.cylinder(0.4, 0.5, 0.5, 6).translate([1.7, 0, 16.2])]
    m += [boss_x(3.15, 0.0, 11.0, 0.7, 0.4, 24), boss_x(3.15, 0.0, 3.4, 0.35, 0.4, 14), box([3.0, -0.8, 5.0], [3.4, 0.8, 6.4])]
    m += [bolt_z(*polar(3.15, 60 * k + 30), 0.5, 0.2, 0.2) for k in range(6)]
    m = union(m)
    for y in (-7.8, 0.0, 7.8):
        parts.append(m.translate([0, y, h - 0.01]))
    return union(parts)


@solid
def piston_pallet():
    """Eight pistons with their connecting rods standing on their crowns on a pallet: ring grooves, the pin boss,
    the fluted rod and the big end with its cap, split line and bolts."""
    h = MD_H
    parts = [_plank_skid(22.0, 24.0, h, plank=2.75)]
    zt = 13.0
    m = rev_z([(0.0, 0.0), (2.1, 0.0), (2.3, 0.2), (2.3, 4.6), (0.0, 4.6)], 72) - union([cut_ring(2.1, 3.0, z, z + 0.2) for z in (0.8, 1.3, 1.8, 2.3)])
    rod = M.hull(union([box([-0.55, -1.0, 4.5], [0.55, 1.0, 4.51]), box([-0.45, -0.75, 10.5], [0.45, 0.75, 10.51])]))
    flute = [M.hull(union([box([s * 0.27, -0.6, 5.3], [s * 0.7, 0.6, 5.31]), box([s * 0.22, -0.4, 9.6], [s * 0.7, 0.4, 9.61])])) for s in (-1.0, 1.0)]
    big = along_x(tear((0.0, zt), 1.95, 48), -0.85, 0.85)
    lugs = box([-0.85, -2.6, zt - 0.1], [0.85, 2.6, zt + 0.8]) ^ along_x(poly([(-1.5, zt - 1.3), (-2.6, zt - 0.1), (-2.6, zt + 0.8), (2.6, zt + 0.8), (2.6, zt - 0.1), (1.5, zt - 1.3)]), -9, 9)
    split = box([-2, -9, zt], [2, 9, zt + 0.12]) ^ (box([-2, -9, 0], [-0.6, 9, 99]) + box([0.6, -9, 0], [2, 9, 99]))
    m = union([m, rod - union(flute), big, lugs] + [bolt_z(0, s * 2.2, zt + 0.8, 0.32, 0.4) for s in (-1.0, 1.0)]) - cyl_x(-9, 9, 0.0, zt, 1.05, 32) - split
    for x in (-8.1, -2.7, 2.7, 8.1):
        for y in (-6.0, 6.0):
            parts.append(m.rotate([0, 0, 90]).translate([x, y, h - 0.01]))
    return union(parts)


def scene_marinediesel():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, marine_diesel(), "Cocoa Brown", (MD_H, "Grass Green"), 45.0, zd)
    _place(s, piston_pallet(), "Cocoa Brown", (MD_H, "Silver"), 102.0, zd)
    _place(s, receiver_pallet(), "Cocoa Brown", (MD_H, "Gray"), 126.0, zd)
    return s


# ================================================================== 11. rudder and shafting
RU_H = 2.4


@solid
def rudder():
    """A ship's rudder lying on its cribbing: the plated blade tapering to its trailing edge, its weld seams and
    rivet rows, the sacrificial anodes, the lifting eyes, the pintle, the stock with its keyway and coupling
    flange."""
    h = RU_H
    x0, x1 = -24.0, 20.0                                                         # the blade, foot to head
    parts = [box([x0 - 1.0, y - 1.3, 0.0], [x1 + 15.0, y + 1.3, h]) for y in (-8.4, 9.6)]
    parts += [box([x - 1.6, -12.7, 0.0], [x + 1.6, 12.7, h]) for x in np.arange(x0 + 0.6, x1 + 15.0, 8.05)]
    ys = -8.4                                                                    # the stock's line
    out = poly([(x0 + 3.0, -12.0), (x1 - 1.0, -12.0), (x1, -11.0), (x1, 9.0), (x1 - 3.0, 12.0), (x0 + 6.0, 12.0), (x0, 7.0), (x0, -9.0)]).offset(-1.0).offset(1.0, JoinType.Round, circular_segments=32)
    wedge = along_x(poly([(-12.1, h - 0.01), (12.1, h - 0.01), (12.1, h + 1.0), (-6.2, h + 3.4), (-9.6, h + 3.4), (-12.1, h + 1.9)]), x0 - 1, x1 + 1)
    blade = ext_z(out, h - 0.02, h + 9) ^ wedge
    slope = (3.4 - 1.0) / 18.3
    top = lambda y: h + (3.4 if y < -6.2 else 3.4 - (y + 6.2) * slope)
    cuts, dots = [], []
    for x in np.arange(x0 + 7.0, x1 - 3.0, 7.4):                                 # seams across, a rivet row beside each
        seam = M.hull_points([(xx, y, top(y) + dz) for xx in (x - 0.12, x + 0.12) for y in (-6.2, 12.2) for dz in (-0.22, 0.5)])
        cuts.append(seam)
        dots += [bolt_z(x + 0.9, y, top(y) - 0.03, 0.24, 0.25) for y in np.arange(-4.8, 10.6, 1.45)]
    cuts.append(box([x0 - 1, -0.12, top(0.0) - 0.22], [x1 + 1, 0.12, h + 9]))
    for x in (-16.0, -8.6, -1.2, 6.2):                                           # anodes
        dots.append(M.hull(union([box([x - 1.3, 8.7, top(9.2) - 0.1], [x + 1.3, 9.9, top(9.2) + 0.3]), box([x - 1.0, 9.0, top(9.2) + 0.3], [x + 1.0, 9.6, top(9.2) + 0.65])])))
    for x in (x0 + 9.0, x1 - 6.0):                                               # lifting eyes
        eye = union([box([x - 0.9, -8.3, h + 3.3], [x + 0.9, -7.5, h + 4.2]), cyl_y(-8.3, -7.5, x, h + 4.2, 0.9, 24)]) - cyl_y(-9, -7, x, h + 4.3, 0.4, 16)
        dots.append(eye)
    parts.append(union([blade] + dots) - union(cuts))
    zs = h + 1.9 / S2
    clip = box([-99, -99, h - 0.3], [99, 99, 99])
    stock = [blocked(x1 - 2.0, x1 + 13.0, 1.9, ys, zs, h - 0.2, 0.7), blocked(x1 + 12.0, x1 + 13.4, 3.3, ys, zs, h - 0.2, 0.7), blocked(x1 + 2.0, x1 + 4.4, 2.3, ys, zs, h - 0.2, 0.7),
             blocked(x0 - 2.6, x0 + 1.0, 1.3, ys, zs, h - 0.2, 0.7)]
    for k in range(8):
        y, dz = polar(2.7, 45 * k + 22.5)
        if zs + dz > h + 0.4:
            stock.append(bolt_x(x1 + 13.4, ys + y, zs + dz, 1, 0.3))
    parts.append((union(stock) ^ clip) - box([x1 + 6.0, ys - 0.4, zs + 1.5], [x1 + 11.0, ys + 0.4, zs + 9]))
    return union(parts)


@solid
def shaft_bed():
    """Two lengths of propeller shafting bedded side by side in timber: their forged coupling flanges with the
    bolt holes, the bearing journals and liners, the tail shaft's taper, keyway and threaded end."""
    h = RU_H
    L = 62.0
    parts = [box([-L / 2 - 2.0, -9.0, 0.0], [L / 2 + 2.0, 9.0, h]) - union([box([-99, y - 0.12, h - 0.3], [99, y + 0.12, h + 1]) for y in (-3.0, 3.0)])]
    parts += [box([x - 1.6, -12.4, 0.0], [x + 1.6, 12.4, h]) for x in (-L / 2 + 1.0, 0.0, L / 2 - 1.0)]
    r = 1.8
    z = h + r / S2
    clip = box([-99, -99, h - 0.5], [99, 99, 99])
    a = [cyl_x(-L / 2, L / 2, 0, z, r, 64), cyl_x(-L / 2, -L / 2 + 1.5, 0, z, 3.2, 96), cyl_x(L / 2 - 1.5, L / 2, 0, z, 3.2, 96)]
    b = [cyl_x(-L / 2, L / 2 - 14.0, 0, z, r, 64), cyl_x(-L / 2, -L / 2 + 1.5, 0, z, 3.2, 96), cyl_x(L / 2 - 26.0, L / 2 - 14.5, 0, z, r + 0.3, 64),
         M.cylinder(9.0, r, 1.25, 64).rotate([0, 90, 0]).translate([L / 2 - 14.01, 0, z]), cyl_x(L / 2 - 5.02, L / 2 - 1.2, 0, z, 1.1, 48), blocked(L / 2 - 4.4, L / 2 - 2.6, 1.7, 0.0, z, h - 0.2, 0.7)]
    for x in (-18.0, 18.0):
        a.append(cyl_x(x - 3.2, x + 3.2, 0, z, r + 0.25, 64))
    b.append(cyl_x(-14.0, -8.0, 0, z, r + 0.25, 64))
    cuts = [box([L / 2 - 12.5, -0.35, z + 1.2], [L / 2 - 6.5, 0.35, z + 9])]
    a, b = union(a), union(b) - union(cuts)
    holes = []
    for x, d in ((-L / 2, 1), (L / 2, -1)):
        for k in range(8):
            y, dz = polar(2.5, 45 * k + 22.5)
            holes.append(cyl_x(*sorted((x - d * 0.1, x + d * 0.7)), y, z + dz, 0.32, 16))
    groove = [along_x((circle((0.0, z), 9, 24) - circle((0.0, z), 0.9, 40)) ^ above(z), x, x + 0.15) for x in np.arange(L / 2 - 2.3, L / 2 - 1.3, 0.35)]
    parts.append(((a - union(holes)) ^ clip).translate([0, -5.0, 0]))
    parts.append(((b - union(holes) - union(groove)) ^ clip).translate([0, 5.0, 0]))
    return union(parts)


@solid
def bearing_skid():
    """The rest of the shaft line on a pallet: the thrust block with its split housing, oil box and collared
    shaft, two plummer blocks, and the stern tube with its flange and gland."""
    h = RU_H
    parts, cuts = [_plank_skid(28.0, 25.4, h, plank=2.8)], []

    def pillow(xc, yc, w, r, lx, hc, collars=False):
        """A split bearing on its sole plate, its shaft along x."""
        z = h + hc
        out = [box([xc - lx / 2 - 0.8, yc - w / 2 - 1.8, h - 0.01], [xc + lx / 2 + 0.8, yc + w / 2 + 1.8, h + 0.9])]
        sec = cs_union([circle((yc, z), w / 2, 64), CS.square((w, hc)).translate((yc - w / 2, h - 0.01))])
        out.append(along_x(sec, xc - lx / 2, xc + lx / 2))
        out.append(box([xc - lx / 2 + 0.3, yc - w / 2 - 1.1, z - 0.7], [xc + lx / 2 - 0.3, yc + w / 2 + 1.1, z + 0.7]) ^
                   along_x(poly([(yc - w / 2, z - 1.8), (yc - w / 2 - 1.1, z - 0.7), (yc - w / 2 - 1.1, z + 0.7), (yc + w / 2 + 1.1, z + 0.7), (yc + w / 2 + 1.1, z - 0.7), (yc + w / 2, z - 1.8)]), -99, 99))
        out += [bolt_z(xc + dx, yc + s * (w / 2 + 0.55), z + 0.7, 0.36, 0.5) for dx in (-lx / 2 + 1.1, lx / 2 - 1.1) for s in (-1.0, 1.0)]
        out += [bolt_z(xc + dx, yc + s * (w / 2 + 1.2), h + 0.9, 0.36, 0.35) for dx in (-lx / 2, lx / 2) for s in (-1.0, 1.0)]
        out += [box([xc - 1.0, yc - 0.8, z + w / 2 - 0.4], [xc + 1.0, yc + 0.8, z + w / 2 + 0.8]), M.cylinder(0.4, 0.45, 0.45, 6).translate([xc, yc, z + w / 2 + 0.79])]
        out.append(blocked(xc - lx / 2 - 2.6, xc + lx / 2 + 2.6, r, yc, z, h - 0.01, 0.6))
        if collars:
            out += [blocked(xc + d * (lx / 2 + 1.5), xc + d * (lx / 2 + 2.6), r + 1.3, yc, z, h - 0.01, 0.6) for d in (-1.0, 1.0)]
        cuts.append(box([xc - 99, yc - 99, z - 0.06], [xc + 99, yc + 99, z + 0.06]) ^ (box([xc - lx / 2 - 0.1, yc - w / 2 - 9, 0], [xc - lx / 2 + 0.2, yc + w / 2 + 9, 99])))
        return out
    parts += pillow(-3.0, -6.9, 6.4, 1.8, 9.0, 4.6, collars=True)
    parts += pillow(-8.0, 3.4, 4.4, 1.7, 3.6, 3.6) + pillow(4.2, 3.4, 4.4, 1.7, 3.6, 3.6)
    z = h + 2.7 / S2
    tube = [cyl_x(-13.0, 9.0, 9.6, z, 2.5, 72), cyl_x(-13.0, -11.6, 9.6, z, 2.9, 72), cyl_x(9.0, 10.4, 9.6, z, 2.9, 72), cyl_x(2.0, 3.0, 9.6, z, 2.75, 72)]
    tube = union(tube) - cyl_x(10.0, 11.0, 9.6, z, 1.9, 48) - cyl_x(-14.0, -12.4, 9.6, z, 1.9, 48)
    parts.append(tube ^ box([-99, 0, h - 0.3], [99, 99, 99]))
    return union(parts) - union(cuts)


def scene_rudder():
    L = ft(50.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, rudder(), "Cocoa Brown", (RU_H, "Brown"), 34.0, zd)
    _place(s, shaft_bed(), "Cocoa Brown", (RU_H, "Silver"), 100.5, zd)
    _place(s, bearing_skid(), "Cocoa Brown", (RU_H, "Gray"), 153.5, zd)
    return s


# ================================================================== 12. deck winches, ventilators and bridge gear
DW_H = 2.4


@solid
def cargo_winch():
    """A steam cargo winch on its skid: the grooved drum between its flanges, the bull gear in its guard, the side
    frames with their bearing caps, two steam cylinders with their crossheads and rods to the crank discs, a
    warping head at each end on its block, the reversing lever in its quadrant and the brake wheel."""
    h = DW_H
    parts, cuts = [_plank_skid(27.0, 23.0, h, plank=3.0)], []
    zb = h + 1.0
    z = zb + 5.4                                                                 # shaft, along x at y = -3
    yd = -3.0
    parts.append(M.hull(union([box([-9.6, -8.6, h - 0.01], [9.6, 10.6, h + 0.6]), box([-9.2, -8.2, h + 0.6], [9.2, 10.2, zb])])))
    parts.append(cyl_x(-12.6, 12.6, yd, z, 0.9, 36))
    parts += [blocked(-3.6, 4.4, 2.7, yd, z, zb - 0.01, 0.6), blocked(-4.2, -3.5, 4.4, yd, z, zb - 0.01), blocked(4.3, 5.0, 4.4, yd, z, zb - 0.01)]            # drum
    for x in np.arange(-3.0, 4.1, 0.62):                                         # its rope turns
        cuts.append(along_x((circle((yd, z), 3.5, 48) - circle((yd, z), 2.5, 72)) ^ above(z - 1.2), x, x + 0.22))
    guard = cs_union([circle((yd, z), 5.1, 96), CS.square((9.0, z - zb)).translate((yd - 4.5, zb - 0.01))])                                              # gear guard
    parts.append(along_x(guard, -6.3, -4.6))
    parts.append(along_x((circle((yd, z), 4.4, 96) - circle((yd, z), 4.0, 96)) ^ above(z - 2.0), -6.6, -6.29))
    for s in (-1.0, 1.0):
        def at(a, b):
            return sorted((s * a, s * b))
        frame = poly([(yd - 4.4, zb - 0.01), (yd + 4.4, zb - 0.01), (yd + 3.6, zb + 1.2), (yd + 1.7, z - 0.4), (yd + 1.7, z + 0.9), (yd + 0.9, z + 1.7), (yd - 0.9, z + 1.7), (yd - 1.7, z + 0.9),
                      (yd - 1.7, z - 0.4), (yd - 3.6, zb + 1.2)])
        parts.append(along_x(frame, *at(6.55, 7.9)))                             # side frames, caps
        parts += [bolt_z(s * 7.2, yd + dy, z + 1.25, 0.36, 0.5) for dy in (-1.25, 1.25)]
        parts.append(blocked(s * 8.1, s * 9.0, 2.6, yd, z, zb - 0.01))           # crank disc, pin
        parts.append(blocked(s * 9.9, s * 10.5, 2.4, yd, z, h - 0.01))           # warping head
        parts += [blocked(s * 10.4, s * 12.6, 1.5, yd, z, h - 0.01, 0.9), blocked(s * 12.5, s * 13.1, 2.2, yd, z, h - 0.01)]
        yc0, yc1 = 5.0, 9.8                                                      # steam cylinder along y
        xc, zc = s * 7.4, zb + 3.4
        cyl = cs_union([circle((xc, zc), 1.85, 48), poly([(xc - 1.3, zb - 0.01), (xc + 1.3, zb - 0.01), (xc + 1.85 / S2, zc - 1.85 / S2), (xc - 1.85 / S2, zc - 1.85 / S2)])])
        parts.append(along_y(cyl, yc0, yc1))
        for y in (yc0, yc1 - 0.5):
            parts.append(along_y(cs_union([circle((xc, zc), 2.2, 48) ^ above(zc - 1.0), poly([(xc - 1.4, zb - 0.01), (xc + 1.4, zb - 0.01), (xc + 2.0, zc - 1.0), (xc - 2.0, zc - 1.0)])]), y, y + 0.5))
        parts += [bolt_y(xc + dx, yc1, zc + dz, 1, 0.24) for dx, dz in (polar(1.75, 45 * k + 22.5) for k in range(8)) if dz > -1.2]
        parts += [box([xc - 1.1, yc0 + 0.9, zc + 1.4], [xc + 1.1, yc1 - 0.9, zc + 2.9]), M.cylinder(1.2, 0.45, 0.45, 16).translate([xc, 7.4, zc + 2.8]), M.cylinder(0.3, 0.75, 0.75, 16).translate([xc, 7.4, zc + 3.8])]   # steam chest
        guide = along_x(poly([(yd + 2.6, zb - 0.01), (yc0 + 0.1, zb - 0.01), (yc0 + 0.1, zc + 0.75), (yd + 2.6, zc + 0.75)]), *at(6.7, 8.8))         # guides, crosshead, rod
        parts.append(guide)
        parts.append(box([min(s * 6.5, s * 8.2), 1.6, zc + 0.74], [max(s * 6.5, s * 8.2), 3.4, zc + 1.6]))
        parts.append(M.hull(union([box([min(s * 8.1, s * 8.7), 2.0, zc - 0.7], [max(s * 8.1, s * 8.7), 3.0, zc + 1.0]), box([min(s * 8.7, s * 9.3), yd + 0.4, z - 0.5], [max(s * 8.7, s * 9.3), yd + 1.8, z + 0.9])])) ^
                     box([-99, -99, zb], [99, 99, 99]))
        parts.append(boss_x(s * 8.99, yd + 1.1, z + 0.2, 0.7, s * 0.45, 20))
    lever = [box([-0.9, 3.2, zb - 0.01], [0.9, 6.4, zb + 0.8]), box([0.2, 1.0, zb - 0.01], [1.15, 8.6, zb + 0.85]), M.hull(union([box([-0.3, 4.4, zb + 0.7], [0.3, 5.2, zb + 0.71]), box([-0.25, 5.4, zb + 7.6], [0.25, 5.9, zb + 7.61])])),
             along_x((circle((4.8, zb + 0.8), 3.6, 48) - circle((4.8, zb + 0.8), 2.9, 48)) ^ above(zb + 0.79), 0.4, 0.95), M.cylinder(0.9, 0.42, 0.42, 14).translate([0, 5.65, zb + 7.5])]
    parts += lever
    parts.append(rev_z([(0.0, zb - 0.01), (0.7, zb - 0.01), (0.4, zb + 0.6), (0.4, zb + 5.6), (1.5, zb + 6.7), (1.5, zb + 7.05), (0.0, zb + 7.05)], 32).translate([3.4, 5.0, 0]))   # brake wheel on its stand
    cuts += [M.cylinder(3, 0.36, 0.36, 14).translate([3.4 + dx, 5.0 + dy, zb + 6.0]) for dx, dy in (polar(0.9, 45 + 90 * k) for k in range(4))]
    return union(parts) - union(cuts)


def _ventilator():
    """A cowl ventilator standing on its coaming, its mouth to +x: the bolted base ring, the trunk with its seam
    bands and turning handles, the cowl bent over and belling out to its rolled lip, open inside."""
    st = [(0.0, 10.4, 0.0, 1.95), (0.25, 12.0, 18.0, 2.1), (0.85, 13.3, 40.0, 2.45), (1.7, 14.2, 60.0, 3.0), (2.6, 14.6, 76.0, 3.7), (3.1, 14.7, 80.0, 3.95)]

    def disc(cx, cz, a, r):
        return M.cylinder(0.02, r, r, 64).rotate([0, a, 0]).translate([cx, 0, cz])
    outer = [M.hull(disc(*p) + disc(*q)) for p, q in zip(st[:-1], st[1:])]
    lip = M.hull(disc(3.05, 14.7, 80.0, 4.15) + disc(3.45, 14.77, 80.0, 4.15))
    inn = [(0.95, 13.4, 42.0, 1.5), (1.8, 14.2, 60.0, 2.4), (2.7, 14.6, 76.0, 3.1), (3.9, 14.85, 80.0, 3.7)]
    bore = union([M.hull(disc(*p) + disc(*q)) for p, q in zip(inn[:-1], inn[1:])])
    trunk = rev_z([(0.0, 0.0), (3.0, 0.0), (3.0, 0.5), (2.2, 0.5), (1.95, 0.9), (1.95, 4.6), (2.1, 4.75), (2.1, 5.15), (1.95, 5.3), (1.95, 9.3), (2.1, 9.45), (2.1, 9.85), (1.95, 10.0), (1.95, 10.5), (0.0, 10.5)], 64)
    brace = M.hull(union([box([1.5, -0.7, 6.9], [1.9, 0.7, 7.0]), box([3.0, -1.5, 10.6], [4.35, 1.5, 11.2])]))                                             # under the lip
    hand = [M.hull(union([box([-0.4, min(s * 1.8, s * 1.9), 6.0], [0.4, max(s * 1.8, s * 1.9), 6.1]), box([-0.4, min(s * 1.8, s * 3.0), 7.2], [0.4, max(s * 1.8, s * 3.0), 7.7])])) for s in (-1.0, 1.0)]
    return union([trunk, lip, brace] + outer + hand + bolt_circle(0, 0, 0.5, 2.65, 10, 0.22, 0.25)) - bore


@solid
def ventilator_pallet():
    """Four cowl ventilators standing on a pallet, their mouths turned four ways."""
    h = DW_H
    v = _ventilator()
    parts = [_plank_skid(21.0, 25.4, h, plank=2.65)]
    for x, y, a in ((-4.5, -4.8, 235.0), (4.5, -4.8, 305.0), (-4.5, 4.8, 125.0), (4.5, 4.8, 55.0)):
        parts.append(v.rotate([0, 0, a]).translate([x, y, h - 0.01]))
    return union(parts)


def _telegraph():
    """An engine-order telegraph: the round base, the fluted pedestal, the drum head with its dial sunk both
    sides, the pointer and the two handles over the top."""
    z = 9.6
    head = along_y(tear((0.0, z), 1.8, 56), -0.95, 0.95)
    dials = union([cyl_y(*sorted((s * 0.75, s * 1.2)), 0.0, z, 1.35, 48) for s in (-1.0, 1.0)])
    pts = union([box([-0.14, min(s * 0.7, s * 0.95), z - 0.2], [0.14, max(s * 0.7, s * 0.95), z + 1.1]) for s in (-1.0, 1.0)])
    ticks = union([box([1.0, min(s * 0.7, s * 0.95), -0.1], [1.36, max(s * 0.7, s * 0.95), 0.1]).rotate([0, -a, 0]).translate([0, 0, z]) for s in (-1.0, 1.0) for a in range(0, 181, 30)])
    ped = rev_z([(0.0, 0.0), (1.8, 0.0), (1.8, 0.4), (1.1, 1.1), (0.8, 1.6), (0.8, 6.6), (1.15, 7.0), (1.15, 7.4), (0.8, 7.75), (0.8, 8.6), (0.0, 8.6)], 40)
    hands = union([box([-0.25, min(s * 0.72, s * 1.2), z - 0.4], [0.25, max(s * 0.72, s * 1.2), z + 2.6]) for s in (-1.0, 1.0)])
    return union([ped, head - dials, pts, ticks, hands] + [M.cylinder(0.5, 0.35, 0.35, 14).translate([0, s * 1.1, z + 2.5]) for s in (-1.0, 1.0)])


def _binnacle():
    """A binnacle: the panelled pedestal, the compass bowl under its domed hood, the two iron spheres on their
    brackets."""
    ped = rev_z([(0.0, 0.0), (2.0, 0.0), (2.0, 0.6), (1.6, 0.6), (1.3, 6.4), (1.75, 6.85), (1.75, 7.6), (1.6, 7.6), (1.6, 8.3), (1.45, 9.2), (1.0, 9.9), (0.45, 10.25), (0.45, 10.8), (0.0, 10.8)], 8)
    out = [ped]
    for s in (-1.0, 1.0):
        out.append(M.hull(union([box([min(s * 1.0, s * 1.2), -0.45, 4.6], [max(s * 1.0, s * 1.2), 0.45, 4.7]), box([min(s * 1.0, s * 3.0), -0.45, 6.6], [max(s * 1.0, s * 3.0), 0.45, 7.0])])))
        out.append(rev_z([(0.0, 6.6), (0.45, 6.6), (0.85, 7.0), (1.1, 7.5), (1.15, 7.9), (1.05, 8.4), (0.75, 8.8), (0.3, 9.0), (0.0, 9.0)], 28).translate([s * 2.75, 0, 0]))
    return union(out)


def _ships_wheel():
    """A ship's wheel lying flat: the rim with its inlaid ring, eight turned spokes with their handles, the hub."""
    rim = rev_z([(2.7, 0.0), (3.5, 0.0), (3.5, 0.8), (2.7, 0.8)], 72) - cut_ring(3.0, 3.2, 0.65, 0.9, 72)
    spokes = []
    for k in range(8):
        sp = cs_union([CS.square((4.6, 0.36)).translate((0.2, -0.18)), circle((4.25, 0.0), 0.34, 14), circle((4.7, 0.0), 0.28, 12), cs_union([circle((3.7, 0.0), 0.3, 12), circle((4.25, 0.0), 0.34, 14)]).hull()])
        spokes.append(ext_z(sp, 0.0, 0.7).rotate([0, 0, 45 * k]))
    return union([rim] + spokes + [rev_z([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.7, 1.3), (0.0, 1.3)], 40)])


@solid
def bridge_pallet():
    """The bridge's brass on a pallet: two engine telegraphs, a binnacle with its iron spheres, the ship's wheel,
    the ship's bell and four port lights."""
    h = 2.0
    parts = [_plank_skid(19.0, 25.4, h, plank=2.7)]

    def put(m, x, y, a=0.0):
        parts.append(m.rotate([0, 0, a]).translate([x, y, h - 0.01]))
    put(_telegraph(), -6.4, -9.2, 0.0)
    put(_telegraph(), -6.4, -3.4, 0.0)
    put(_binnacle(), 4.6, -8.6, 0.0)
    put(_ships_wheel(), 3.6, 0.6, 12.0)
    put(rev_z([(0.0, 0.0), (1.9, 0.0), (1.95, 0.25), (1.6, 0.8), (1.3, 1.9), (1.2, 2.6), (0.9, 3.0), (0.4, 3.15), (0.4, 3.9), (0.0, 3.9)], 56), -6.4, 2.6)
    light = rev_z([(0.0, 0.0), (1.9, 0.0), (1.9, 0.7), (1.35, 0.95), (1.2, 0.95), (1.2, 0.5), (0.0, 0.5)], 48)
    light = union([light, box([1.7, -0.45, 0.0], [2.5, 0.45, 0.8]), box([-2.4, -0.3, 0.0], [-1.7, 0.3, 0.8])] + bolt_circle(0, 0, 0.68, 1.65, 6, 0.16, 0.2, 30.0))
    for x in (-7.0, -2.4, 2.2, 6.8):
        put(light, x, 8.6, 90.0)
    return union(parts)


@solid
def davit_pallet():
    """Two pairs of radial boat davits lying on a pallet with their heel sockets, four tackle blocks, and two coils
    of rope."""
    h = 2.0
    parts = [_plank_skid(24.0, 25.4, h, plank=2.7)]
    t = np.linspace(math.pi / 2, 0.0, 14)
    path = [(-10.8, 0.0), (1.6, 0.0)] + [(1.6 + 5.2 * math.cos(a), -5.2 + 5.2 * math.sin(a)) for a in t[1:]] + [(6.8, -6.6)]
    line = cs_union([cs_union([circle(p, 0.75, 20), circle(q, 0.75, 20)]).hull() for p, q in zip(path[:-1], path[1:])])
    davit = union([ext_z(line, 0.0, 0.85), ext_z(line.offset(-0.3), 0.84, 1.15), M.cylinder(1.3, 1.05, 1.05, 24).translate([6.8, -6.9, 0]), box([-10.9, -1.0, 0.0], [-9.9, 1.0, 1.4]),
                   box([-4.4, -1.0, 0.0], [-3.7, 1.0, 1.4]), box([0.4, -1.0, 0.0], [1.1, 1.0, 1.4])])
    for k in range(4):
        parts.append(davit.translate([2.8 - 1.0 * k, 11.2 - 2.6 * k, h - 0.01]) ^ box([-12, -12.7, 0], [12, 12.7, 99]))
    block = union([ext_z(cs_union([circle((0.0, 0.0), 1.15, 24), circle((0.0, 0.7), 0.9, 24)]).hull(), 0.0, 1.3), box([-0.3, 1.2, 0.0], [0.3, 2.3, 0.9]), M.cylinder(0.3, 0.4, 0.4, 6).translate([0, 0.1, 1.29])]) - cut_ring(0.85, 2.5, 0.5, 0.8)
    for x in (-10.0, -6.8):
        for y in (-10.6, -6.4):
            parts.append(block.translate([x, y, h - 0.01]))
    coil = union([rev_z([(0.9, 0.42 * k), (2.3 - 0.12 * (k % 2), 0.42 * k), (2.3 - 0.12 * (k % 2), 0.42 * k + 0.43), (0.9, 0.42 * k + 0.43)], 48) for k in range(5)])
    parts += [coil.translate([-2.6, -10.0, h - 0.01]), coil.translate([-2.6, -4.6, h - 0.01])]
    return union(parts)


def scene_deckwinch():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    for x, r in ((16.0, 0.0), (L - 16.0, 180.0)):
        _place(s, cargo_winch(), "Cocoa Brown", (DW_H, "Titan Gray"), x, zd, rz=r)
    _place(s, ventilator_pallet(), "Cocoa Brown", (DW_H, "White"), 42.0, zd)
    _place(s, bridge_pallet(), "Cocoa Brown", (2.0, "Gold"), 64.0, zd)
    _place(s, davit_pallet(), "Cocoa Brown", (2.0, "White"), 88.0, zd)
    return s


SCENES = {"marinediesel": scene_marinediesel, "rudder": scene_rudder, "deckwinch": scene_deckwinch}
