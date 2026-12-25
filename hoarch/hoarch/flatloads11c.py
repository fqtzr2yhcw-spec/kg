"""Flatcar loads: railroad freight, the car retarder (LOADS_FREIGHT.md): the brake a hump yard squeezes rolling cars' wheels with, shipped
as two assembled track panels with its air receivers, valve cabinets and spare shoes. Same print rules as hoarch.flatloads11.
Generic equipment: no maker's name, railroad or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads5b import _plank_skid, polar
from .flatloads10 import chain_flat, over_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect

RT_Z = 2.4                   # ties brown, then steel
RT_L = 63.0                  # an 18 ft panel
RT_P = 10.4                  # one operating cylinder to the next
RT_G = 8.25 + 0.45           # rail's centre from the track's


def _rail(y, x0, x1, z):
    """A rail along x, base on z: base, web and head, 2.2 mm high."""
    return along_x(poly([(y - 0.85, z - 0.01), (y + 0.85, z - 0.01), (y + 0.85, z + 0.3), (y + 0.32, z + 0.6), (y + 0.32, z + 1.35), (y + 0.48, z + 1.55), (y + 0.48, z + 2.2), (y - 0.48, z + 2.2), (y - 0.48, z + 1.55), (y - 0.32, z + 1.35), (y - 0.32, z + 0.6), (y - 0.85, z + 0.3)]), x0, x1)


@solid
def retarder_panel():
    """One track panel of a car retarder: rails on ties, a heavy brake beam with its bolted shoes along both sides of each rail, flared at
    the ends, and at every station a pair of levers squeezed by an air cylinder standing outside the rail; the air main down the
    middle with a branch to each cylinder, and junction boxes."""
    z = RT_Z
    X = RT_L / 2
    m = []
    ties = np.linspace(-X + 2.0, X - 2.0, 11)
    for i, x in enumerate(ties):
        m.append(box([x - 1.35, -16.2, 0], [x + 1.35, 16.2, z]))
    m += [box([-X + 1.0, y - 0.8, 0], [X - 1.0, y + 0.8, 1.2]) for y in (-14.6, 0.0, 14.6)]           # shipping strips that tie the panel
    st = [RT_P * (k - 2.5) for k in range(6)]
    for s in (-1, 1):
        g = s * RT_G
        Y = lambda a, b: tuple(sorted((g + s * a, g + s * b)))
        # base plate under rail and levers, the rail on its chairs
        m.append(box([-X + 0.7, Y(-4.6, 7.0)[0], z - 0.01], [X - 0.7, Y(-4.6, 7.0)[1], z + 0.4]))
        m.append(_rail(g, -X, X, z + 0.4))
        zr = z + 2.6                                                          # the rail's head
        for side, y0 in ((1, 1.45), (-1, 1.45)):                              # brake beams outside and inside
            a, b = Y(side * y0, side * (y0 + 1.5))
            m.append(box([-X + 5.0, a, z + 0.39], [X - 5.0, b, zr + 0.55]))
            for e in (-1, 1):                                                 # flared ends
                m.append(M.hull_points([(e * x, g + s * side * (y0 + d + f), q) for x, f in ((X - 5.01, 0.0), (X - 1.4, 0.9)) for d in (0.0, 1.5) for q in (z + 0.39, zr + 0.55 - 0.9 * f)]))
            # the shoes: steel strips standing over the beam on the rail's side, in lengths with a joint between
            for k in range(5):
                xa = -X + 5.2 + k * (2 * X - 10.4) / 5
                xb = xa + (2 * X - 10.4) / 5 - 0.35
                a2, b2 = Y(side * (y0 - 0.45), side * (y0 + 0.5))
                m.append(M.hull_points([(x, y, q) for x in (xa, xb) for y, q in ((g + s * side * (y0 + 0.4), z + 1.2), (g + s * side * (y0 - 0.45), z + 2.1), (g + s * side * (y0 - 0.45), zr + 0.95), (g + s * side * (y0 + 0.5), zr + 0.95), (g + s * side * (y0 + 0.5), z + 1.2))]))
                m += [M.cylinder(0.75, 0.36, 0.36, 6).translate([x, g + s * side * (y0 + 1.0), zr + 0.2]) for x in np.linspace(xa + 1.1, xb - 1.1, 5)]
        for x in st:
            # outer lever: a ribbed casting from the beam down to the cylinder's foot; the cylinder standing on it
            yo = g + s * 5.6
            m.append(M.hull_points([(x + dx, g + s * d, q) for dx, d, q in ((-1.7, 2.8, z + 0.39), (1.7, 2.8, z + 0.39), (-1.5, 2.8, z + 2.7), (1.5, 2.8, z + 2.7), (-2.2, 6.6, z + 0.39), (2.2, 6.6, z + 0.39), (-2.2, 6.6, z + 0.9), (2.2, 6.6, z + 0.9), (-1.6, 4.0, z + 1.6), (1.6, 4.0, z + 1.6))]))
            m += [M.cylinder(3.7, 1.95, 1.95, 40).translate([x, yo, z + 0.39]), M.cylinder(0.7, 2.2, 2.2, 40).translate([x, yo, z + 1.1]), M.cylinder(0.6, 2.2, 2.2, 40).translate([x, yo, z + 3.5])]
            m += [bolt_z(x + 1.55 * math.cos(math.radians(a)), yo + 1.55 * math.sin(math.radians(a)), z + 4.09, 0.3, 0.35) for a in range(30, 390, 60)] + [M.cylinder(0.9, 0.55, 0.55, 14).translate([x, yo, z + 4.0])]
            # inner lever: down from the inside beam to its pivot, with a web and the adjusting nut
            m.append(M.hull_points([(x + dx, g - s * d, q) for dx, d, q in ((-1.5, 2.8, z + 0.39), (1.5, 2.8, z + 0.39), (-1.3, 2.8, z + 2.6), (1.3, 2.8, z + 2.6), (-1.7, 6.0, z - 0.01), (1.7, 6.0, z - 0.01), (-1.7, 6.0, z + 0.9), (1.7, 6.0, z + 0.9))]))
            m.append(M.hull_points([(x + dx, g - s * d, q) for dx in (-0.4, 0.4) for d, q in ((2.7, z + 0.4), (2.7, zr + 0.7), (3.4, zr + 0.7), (6.0, z + 1.5), (6.0, z + 0.4))]))
            m += [cyl_x(x - 2.1, x + 2.1, g - s * 5.0, z + 1.35, 0.72, 20), box([x - 2.1, *[g - s * 5.0 - 0.72], z + 0.39], [x + 2.1, g - s * 5.0 + 0.72, z + 1.35])]
        # rail braces and spikes on the ties between stations
        for x in ties:
            if min(abs(x - q) for q in st) > 2.6:
                m += [bolt_z(x + dx, g + s * d, z + 0.4, 0.34, 0.5) for dx in (-0.7, 0.7) for d in (3.9, 5.6, -3.7)]
    # the air main down the middle on its saddles, tees and a hose out to each side at every station
    zc = z + 1.5
    m += [cyl_x(-X + 0.6, X - 0.6, 0, zc, 0.85, 28), along_x(keel(0, zc, 0.85, z), -X + 0.6, X - 0.6), box([-X + 1.0, -0.62, z - 0.3], [X - 1.0, 0.62, z + 0.6])]
    m += [cyl_x(*sorted((e * (X - 0.6), e * (X - 1.8))), 0, zc, 1.25, 28) for e in (-1, 1)] + [along_x(keel(0, zc, 1.25, z), *sorted((e * (X - 0.6), e * (X - 1.8)))) for e in (-1, 1)]
    for x in st:
        m += [cyl_x(x + 2.7, x + 4.5, 0, zc, 1.15, 28), along_x(keel(0, zc, 1.15, z), x + 2.7, x + 4.5)] if x + 4.5 < X - 2 else []
        xx = min(x + 3.6, X - 3.4)
        m += [cyl_y(-2.6, 2.6, xx, zc, 0.5, 16), box([xx - 0.4, -2.6, z - 0.01], [xx + 0.4, 2.6, zc])]
        for s in (-1, 1):
            m += [box([xx - 0.45, *sorted((s * 2.2, s * 4.4))[:1], z - 0.01], [xx + 0.45, sorted((s * 2.2, s * 4.4))[1], z + 0.9])]
    # junction boxes at one end
    for s in (-1, 1):
        m += [box([X - 6.2, *sorted((s * 1.6, s * 3.9))[:1], z - 0.01], [X - 2.6, sorted((s * 1.6, s * 3.9))[1], z + 2.6])] + [bolt_z(X - 6.2 + a, s * 2.75 + b, z + 2.6, 0.28, 0.3) for a in (0.5, 3.1) for b in (-0.7, 0.7)]
    return union(m)


@solid
def panel_chain():
    return over_chain(26.0, RT_Z + 4.9, 33.2)


# ------------------------------------------------------------------ air receivers
AR_Z = 2.2


@solid
def air_receivers():
    """Two air receivers lying in saddles on one skid: dished heads, girth seams, manways, gauges, safety valves and drain pipes, under straps."""
    h = AR_Z
    m = [_plank_skid(23.0, 32.6, h, plank=2.9)]
    R = 5.0
    for x in (-5.6, 5.6):
        zc = h + 0.9 + R
        prof = [(-14.6, 1.9), (-14.0, 3.4), (-12.8, 4.5), (-11.4, R), (11.4, R), (12.8, 4.5), (14.0, 3.4), (14.6, 1.9)]
        for (ya, ra), (yb, rb) in zip(prof, prof[1:]):
            m.append(M.hull_points([(x + r_ * math.cos(a), y, zc + r_ * math.sin(a)) for y, r_ in ((ya, ra), (yb, rb)) for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)] ))
        s2 = R * math.sqrt(0.5)
        m.append(M.hull_points([(x + dx, y, z) for y in (-11.4, 11.4) for dx, z in ((-s2, zc - s2), (s2, zc - s2), (-s2 + 1.6, h - 0.01), (s2 - 1.6, h - 0.01))]))   # the bed under each tank
        m += [M.hull_points([(x + dx, y, z) for y, w, zt in ((e * 11.3, s2 - 1.6, zc - s2), (e * 14.3, 1.0, zc - 2.3)) for dx in (-w, w) for z in (h - 0.01, zt)]) for e in (-1, 1)]
        for y in (-11.4, 0.0, 11.4):                                          # girth seams
            m.append(cyl_y(y - 0.3, y + 0.3, x, zc, R + 0.22, 72) ^ box([-50, -50, zc - s2], [50, 50, 50]))
        for y in (-7.0, 7.0):                                                 # saddles with straps
            m += [cyl_y(y - 0.75, y + 0.75, x, zc, R + 0.42, 72) ^ box([-50, -50, zc - 1.0], [50, 50, 50]), box([x - R - 0.42, y - 0.75, h - 0.01], [x + R + 0.42, y + 0.75, zc - 0.9])]
        zt = zc + R
        m += [M.cylinder(1.5, 1.9, 1.9, 40).translate([x, -3.4, zt - 0.6]), M.cylinder(0.6, 2.4, 2.4, 40).translate([x, -3.4, zt + 0.5])] + [bolt_z(x + 2.0 * math.cos(math.radians(a)), -3.4 + 2.0 * math.sin(math.radians(a)), zt + 1.1, 0.26, 0.3) for a in range(0, 360, 45)]
        m += [M.cylinder(2.6, 0.7, 0.7, 20).translate([x, 3.2, zt - 0.4]), M.cylinder(0.7, 1.05, 1.05, 6).translate([x, 3.2, zt + 1.0]), M.cylinder(0.8, 0.45, 0.45, 12).translate([x, 3.2, zt + 2.1])]
        m += [box([x - 1.3, 9.2, zt - 0.9], [x + 1.3, 10.1, zt + 2.4])]
    return union(m)


# ------------------------------------------------------------------ valve cabinets, spare shoes and levers
VC_Z = 2.2


@solid
def valve_skid():
    """Three control valve cabinets with their doors, hinges and vents, a coil of air hose, and a banded stack of spare brake shoes."""
    h = VC_Z
    m = [_plank_skid(20.0, 32.6, h, plank=2.9)]
    for y in (-11.6, -3.8, 4.0):
        x0, x1, H = -8.6, -1.4, 10.0
        m += [box([x0, y - 3.4, h - 0.01], [x1, y + 3.4, h + H]), M.hull_points([(x, yy, z) for x, z in ((x0 - 0.5, h + H), (x1 + 0.7, h + H), (x0 - 0.5, h + H + 0.4), (x1 + 0.7, h + H + 0.4), (x0, h + H - 0.5), (x1, h + H - 0.7), ((x0 + x1) / 2, h + H + 1.0)) for yy in (y - 3.6, y + 3.6)])]
        m += [box([x1 - 0.1, y - 2.9, h + 0.8], [x1 + 0.35, y + 2.9, h + H - 1.2]), box([x1, y + 1.9, h + 0.8], [x1 + 0.75, y + 2.5, h + 5.6])]
        m += [box([x1, y - 3.2, h + q], [x1 + 0.7, y - 2.5, h + q + 1.2]) for q in (1.6, 6.6)]
        m += [M.hull_points([(x1 + d, yy, h + 6.0 + 0.8 * k + e) for yy in (y - 1.8, y + 1.2) for d, e in ((0.3, 0.0), (0.3, 0.6), (0.7, 0.45), (0.7, 0.6))]) for k in range(3)]
        m += [cyl_x(x0 + 1.4, x0 + 2.6, yy, h + 0, 0.01, 8) for yy in ()]
    # hose coil, and spare shoes banded in a stack
    c = (-5.0, 12.0)
    m += [(M.batch_hull([M.cylinder(0.01, r - 0.3, r - 0.3, 64).translate([0, 0, h - 0.01 + 0.9 * k]), M.cylinder(0.01, r, r, 64).translate([0, 0, h + 0.3 + 0.9 * k]), M.cylinder(0.01, r, r, 64).translate([0, 0, h + 0.6 + 0.9 * k]), M.cylinder(0.01, r - 0.3, r - 0.3, 64).translate([0, 0, h + 0.9 + 0.9 * k])]) - M.cylinder(9, 1.9, 1.9, 48).translate([0, 0, h - 1])).translate([c[0], c[1], 0]) for k, r in enumerate((3.8, 3.8, 3.8, 3.8))]
    for k in range(5):
        for j in range(3):
            x = 3.4 + 2.4 * j
            m.append(M.hull_points([(x + d, y, h - 0.01 + 1.0 * k + q) for y in (-14.6 + 0.4 * (k % 2), 14.6 - 0.4 * ((k + j) % 2)) for d, q in ((-1.05, 0.0), (1.05, 0.0), (1.05, 1.02), (-1.05, 1.02))]) - box([x - 0.35, -20, h + k + 0.8], [x + 0.35, 20, h + k + 1.2]) if k == 4 else M.hull_points([(x + d, y, h - 0.01 + 1.0 * k + q) for y in (-14.6 + 0.4 * (k % 2), 14.6 - 0.4 * ((k + j) % 2)) for d, q in ((-1.05, 0.0), (1.05, 0.0), (1.05, 0.72), (0.85, 1.02), (-0.85, 1.02), (-1.05, 0.72))]))
    for y in (-9.0, 0.0, 9.0):
        m.append(box([1.9, y - 0.5, h - 0.01], [9.7, y + 0.5, h + 5.35]))
    return union(m)


def scene_retarder():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 6.0
    for k in range(2):
        _place(s, retarder_panel(), "Cocoa Brown", (RT_Z, "Titan Gray"), x + RT_L / 2, zd, rz=180 * k)
        for dx in (-RT_P, RT_P):
            F._put(s, "Black", panel_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x + RT_L / 2 + dx - 0.55, 0, zd]))
        x += RT_L + 1.0
    x += 1.4
    _place(s, air_receivers(), "Cocoa Brown", (AR_Z, "Red"), x + 11.5, zd)
    x += 23.0 + 1.8
    _place(s, valve_skid(), "Cocoa Brown", (VC_Z, "Silver"), x + 10.0, zd)
    return s


SCENES = {"retarder": scene_retarder}
