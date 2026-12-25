"""Flatcar loads: railroad freight, the locomotive cab (LOADS_FREIGHT.md): a road diesel's wide nose and cab, new from the shop in primer,
with its fuel tank, a snowplow pilot, engine hood doors, and the seats and control stand. Same print rules as hoarch.flatloads11.
Generic equipment: no builder's name, model number, railroad or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads5b import _plank_skid, polar
from .flatloads10 import over_chain, tie_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect

# ================================================================== the cab: 10 ft wide, its walls 1.1, printed on its roof
CA_L = 25.6                  # back wall to the windshields' sill
CA_W = 17.4                  # half width
CA_H = 31.0                  # sill to roof
CA_RAKE = 0.30               # the windshields lean back this much a millimetre
CA_ZW = 17.9                 # sill of the front windows, above the nose
CA_T = 1.1


def _cab_form(g, z0, z1, ex=0.0):
    """The cab's outside, ``g`` in from the skin, between heights z0 and z1 (real pose, x forward): the front leans back above the nose,
    the roof's sides slope."""
    def sec(z):
        xf = CA_L - max(0.0, z - CA_ZW) * CA_RAKE - g
        y = CA_W - g
        if z > CA_H - 3.4:                                                   # the roof's sloping sides
            y -= (z - (CA_H - 3.4)) * 1.05
        return [(x, s * y, z) for x in (g - ex, xf) for s in (-1, 1)]
    zs = sorted({z0, z1, *[z for z in (CA_ZW, CA_H - 3.4) if z0 < z < z1]})
    return union([M.hull_points(sec(a) + sec(b)) for a, b in zip(zs, zs[1:])])


def _side_windows():
    return [(3.4, 10.6), (12.0, 19.2)]


def _wind_cs(g=0.0):
    """One windshield in (y, z): square inside, its lower outer corner cut off."""
    r = 0.7
    a, b, c, d = 1.0 + g + r, CA_W - 2.2 - g - r, CA_ZW + 1.2 + g + r, CA_H - 4.2 - g - r
    return CS.hull(cs_union([circle(p, r, 16) for p in ((a, c), (b - 4.8, c), (b, c + 4.0), (b - 0.6, d), (a, d))]))


def _side_cs(xa, xb, g=0.0):
    r = 0.7
    return CS.hull(cs_union([circle(p, r, 16) for p in ((xa + g + r, 18.2 + g + r), (xb - g - r, 18.2 + g + r), (xa + g + r, 26.2 - g - r), (xb - g - r, 26.2 - g - r))]))


@solid
def cab_shell():
    """The cab, printed on its roof: windows framed and open for the glass block, the doors, handrails' sockets, drip rails and the
    lifting eyes' pads. Its flat front below the windshields glues to the nose."""
    shell = _cab_form(0.0, 0.0, CA_H) - _cab_form(CA_T, -1.0, CA_H - 1.3)
    m = [shell]
    cuts = []
    for s in (-1, 1):                                                        # windshields, cut along x
        w = _wind_cs() if s > 0 else _wind_cs().mirror((1, 0))
        o = _wind_cs(-0.6) if s > 0 else _wind_cs(-0.6).mirror((1, 0))
        cuts.append(along_x(w, CA_L - 8, CA_L + 3))
        m.append(along_x(o, CA_L - 8, CA_L + 3) ^ (_cab_form(-0.32, CA_ZW, CA_H - 1.0) - _cab_form(0.5, CA_ZW - 1, CA_H)))
        for xa, xb in _side_windows():
            cuts.append(along_y(_side_cs(xa, xb), *sorted((s * (CA_W - 3), s * (CA_W + 3)))))
            m.append(along_y(_side_cs(xa, xb, -0.6), *sorted((s * (CA_W - 0.3), s * (CA_W + 0.32)))))
        # sliding sash bar, arm rest under the window, drip rail over it, a mirror's bracket
        for xa, xb, z in ((3.2, 19.4, 16.4), (2.6, 20.0, 26.5)):              # their tops slope, for they print upside down
            m.append(M.hull_points([(x, s * y, q) for x in (xa, xb) for y, q in ((CA_W - 0.2, z), (CA_W + 0.7, z), (CA_W + 0.7, z + 0.3), (CA_W - 0.2, z + 1.1))]))
        # panel under the windows: access door with its hinges and latch, a grab iron
        m.append(along_y(rrect(4.0, 3.0, 12.4, 14.0, 0.5), *sorted((s * (CA_W - 0.2), s * (CA_W + 0.3)))))
        m += [along_y(rrect(12.0, z, 13.4, z + 1.2, 0.3), *sorted((s * (CA_W - 0.2), s * (CA_W + 0.55)))) for z in (4.6, 11.0)]
        m.append(along_y(rrect(4.7, 7.6, 5.5, 9.4, 0.3), *sorted((s * (CA_W - 0.2), s * (CA_W + 0.65)))))
        m.append(along_y(rrect(15.4, 4.0, 22.0, 9.6, 0.4), *sorted((s * (CA_W - 0.2), s * (CA_W + 0.3)))))
        for k in range(5):                                                   # louvres in that panel
            m.append(M.hull_points([(x, s * y, 4.9 + k * 0.95 + dz) for x in (16.0, 21.4) for y, dz in ((CA_W + 0.2, 0.0), (CA_W + 0.62, 0.0), (CA_W + 0.2, 0.45))]))
    # the back wall: a door each side with a window, and the electrical cabinet's hatch between them
    for s in (-1, 1):
        y0, y1 = sorted((s * 6.6, s * 14.4))
        d = rrect(y0, 1.2, y1, 25.2, 0.6)
        m += [along_x(d, -0.32, 0.2), along_x(rrect(y0 + 0.9 if s > 0 else y1 - 1.7, 12.0, y0 + 1.7 if s > 0 else y1 - 0.9, 13.4, 0.3), -0.7, 0.2)]
        wcs = rrect(y0 + 1.6, 16.8, y1 - 1.6, 23.6, 0.7)
        cuts.append(along_x(wcs, -3, 2))
        m.append(along_x(rrect(y0 + 1.1, 16.3, y1 - 1.1, 24.1, 0.9), -0.6, 0.2))
        m += [along_x(rrect(yh - 0.4, z, yh + 0.4, z + 1.4, 0.3), -0.7, 0.2) for z in (3.6, 20.4) for yh in ((y1 - 0.2) if s > 0 else (y0 + 0.2),)]
    m.append(along_x(rrect(-5.2, 2.0, 5.2, 22.0, 0.5) - rrect(-0.2, 1.0, 0.2, 23.0, 0.1), -0.32, 0.2))
    m += [along_x(circle((y, z), 0.32, 10), -0.62, 0.2) for y in (-4.4, -1.0, 1.0, 4.4) for z in (3.4, 9.0, 15.0, 20.6)]
    body = union(m) - union(cuts)
    # turned over: the roof on the plate
    return body.rotate([180, 0, 0]).translate([0, 0, CA_H])


CG_T = 0.18                  # the glass block's clearance


@solid
def cab_glass():
    """The black box that fills the cab behind its windows, printed the same way up as the cab: roof end down, open on top."""
    q = _cab_form(CA_T + CG_T, 13.0, CA_H - 1.5) - _cab_form(CA_T + CG_T + 1.2, 12.0, CA_H - 2.7)
    return q.rotate([180, 0, 0]).translate([0, 0, CA_H - 1.5])


@solid
def cab_roof():
    """What goes on the cab's roof, on one plate: the air conditioner with its louvres and fan, the antenna's dome, a cluster of horns
    and the beacon."""
    p = 0.7
    m = [ext_z(rrect(1.6, -12.4, 20.6, 12.4, 0.8), 0, p)]
    m += [box([3.6, -8.6, 0], [12.4, 2.6, 4.4]) - box([3.2, -9, 4.1], [4.0, 3, 5]) - box([12.0, -9, 4.1], [13, 3, 5])]
    m += [M.cylinder(5.0, 3.4, 3.4, 48).translate([8.0, -4.4, 0]) - M.cylinder(5, 2.9, 2.9, 48).translate([8.0, -4.4, 4.4])]
    m += [box([-0.25, -3.2, 4.0], [0.25, 3.2, 4.9]).rotate([0, 0, 45 * k]).translate([8.0, -4.4, 0]) for k in range(4)]
    m += [M.hull_points([(x, s_y, z) for x in (4.4, 11.6) for s_y, z in ((2.5, 0.9 + 0.9 * k), (3.05, 0.9 + 0.9 * k + 0.5), (2.5, 0.9 + 0.9 * k + 0.6))]) for k in range(4)]
    m += [M.revolve(poly([(0, 0), (2.6, 0), (2.6, 1.0), (2.0, 2.0), (1.0, 2.5), (0, 2.6)]), 48).translate([16.6, 7.6, p - 0.01]), M.cylinder(1.9, 0.9, 0.8, 24).translate([16.6, 1.8, p - 0.01])]
    m += [ext_z(rrect(4.4, 5.4, 11.8, 10.6, 0.4), p - 0.01, p + 0.7)]                 # horn cluster
    for k, (y, L) in enumerate(((6.4, 4.4), (8.0, 5.8), (9.6, 4.9))):
        z = p + 2.0
        m += [cyl_x(5.0, 5.0 + 1.0, y, z, 0.65, 20), M.batch_hull([cyl_x(6.0, 6.01, y, z, 0.35, 20), cyl_x(5.0 + L - 0.01, 5.0 + L, y, z, 0.78, 20)]), box([5.0, y - 0.32, p], [5.0 + L, y + 0.32, z])]
    return union(m)


# ------------------------------------------------------------------ the nose
NS_L = 26.0
NS_H = 17.6
CU_Z = 2.4                   # timbers brown, then primer


@solid
def cab_nose():
    """The wide nose, upright: its face in three planes leaning back above the coupler's height, the front door with its latches, the
    headlight in its housing, blank number boards, sand filler, grab irons and seams. Its back glues to the cab's front."""
    def ring(z):
        e = max(0.0, z - 8.6)
        xf = NS_L - e * 0.34
        w0, w1 = CA_W - 0.9, CA_W - 4.6 - e * 0.10
        return [(0.0, w0), (NS_L - 9.0, w0), (xf - 3.6, w1), (xf, 7.0), (xf, -7.0), (xf - 3.6, -w1), (NS_L - 9.0, -w0), (0.0, -w0)]
    top = lambda x: NS_H - 1.8 * x / NS_L
    lo = M.hull_points([(x, y, z) for z in (0.0, 8.6) for x, y in ring(z)])
    hi = M.hull_points([(x, y, 8.6) for x, y in ring(8.6)] + [(x, y * (1.0 if x < 1 else 0.985), top(x)) for x, y in ring(NS_H)] + [(x, y, top(x) - 1.6) for x, y in ring(NS_H - 1.6)] )
    m = [lo, hi]
    fx = lambda z: NS_L - max(0.0, z - 8.6) * 0.34                              # the front face
    # front door, a little to one side, with its frame, latches and grab irons
    def face(cs_pts, d, z0=None):
        """A panel on the front face standing d proud, from (y, z) corners."""
        return M.hull_points([(fx(z) + q, y, z) for y, z in cs_pts for q in (-0.6, d)])
    def panel(y0, y1, z0, z1, d):
        o = []
        if z0 < 8.6 < z1:
            o = [face([(y, z) for y in (y0, y1) for z in (z0, 8.6)], d), face([(y, z) for y in (y0, y1) for z in (8.6, z1)], d)]
        else:
            o = [face([(y, z) for y in (y0, y1) for z in (z0, z1)], d)]
        return union(o)
    m.append(panel(-3.4, 3.4, 0.0, 13.4, 0.35))
    m.append(panel(-2.7, 2.7, 0.8, 12.8, 0.65) - panel(-2.35, 2.35, 1.15, 12.45, 0.9) + panel(-2.5, 2.5, 1.0, 12.6, 0.4))
    m += [panel(1.4, 2.1, 7.0, 8.4, 0.95), panel(-3.2, -2.6, 2.6, 3.8, 0.8), panel(-3.2, -2.6, 10.0, 11.2, 0.8)]
    for y in (-5.0, 5.0):                                                    # grab irons, standing on the sill
        m.append(panel(y - 0.32, y + 0.32, 0.0, 12.0, 0.75))
    # headlight housing over the door, with its two lamps
    zl = 14.8
    m.append(M.hull_points([(fx(z) + q, y, z) for y in (-3.0, 3.0) for z, q in ((13.5, 0.1), (zl - 0.6, 0.9), (16.4, 0.9), (16.4, -2.0), (13.5, -2.0))]))
    # flat lamp faces: rings with a sunk lens
    lamps = [M.cylinder(2.2, 1.0, 1.0, 28).rotate([0, 90, 0]).translate([fx(15.2) + 0.55, y, 15.2]) for y in (-1.5, 1.5)]
    lens = [M.cylinder(0.5, 0.62, 0.62, 24).rotate([0, 90, 0]).translate([fx(15.2) + 0.45, y, 15.2]) for y in (-1.5, 1.5)]
    # number boards on the cheeks: framed blank panels, on the slanting planes
    m2 = []
    for s in (-1, 1):
        # sand filler hatch and seams on the sides
        m2.append(along_y(rrect(3.0, 10.4, 7.6, 14.0, 0.4), *sorted((s * (CA_W - 1.2), s * (CA_W - 0.55)))))
        m2.append(along_y(circle((5.3, 12.2), 0.9, 20), *sorted((s * (CA_W - 1.2), s * (CA_W - 0.2)))) + M.hull_points([(x, s * (CA_W - 0.9 + d), z) for x in (4.6, 6.0) for d, z in ((0.0, 10.6), (0.0, 12.2), (0.6, 11.6))]))
        for k in range(4):                                                   # side steps let into the skirt, and a grab iron
            m2.append(box([10.2, *sorted((s * (CA_W - 1.2), s * (CA_W - 0.55)))[:1], 1.0 + 2.6 * k], [14.6, sorted((s * (CA_W - 1.2), s * (CA_W - 0.55)))[1], 1.5 + 2.6 * k]))
        m2.append(box([9.2, sorted((s * (CA_W - 1.2), s * (CA_W - 0.4)))[0], 0], [9.7, sorted((s * (CA_W - 1.2), s * (CA_W - 0.4)))[1], 13.0]))
        m2.append(box([15.1, sorted((s * (CA_W - 1.2), s * (CA_W - 0.4)))[0], 0], [15.6, sorted((s * (CA_W - 1.2), s * (CA_W - 0.4)))[1], 13.0]))
    # number boards (blank) over ditch lights on the corners, each in a housing with a sloping underside
    for s in (-1, 1):
        th = s * math.degrees(math.atan2(3.6, CA_W - 4.6 - 7.0))
        at = lambda q, z: q.rotate([0, 0, th]).translate([(fx(z) - 1.8), s * (CA_W - 4.6 + 7.0) / 2, 0])
        nb = M.hull_points([(x, y, z) for y in (-2.7, 2.7) for x, z in ((-2.6, 9.6), (-0.4, 9.6), (0.75, 10.8), (0.75, 13.8), (-2.6, 13.8))]) - box([0.45, -2.3, 11.2], [2, 2.3, 13.4])
        m2.append(at(nb, 12.4))
        dl = M.hull_points([(x, y, z) for y in (-1.5, 1.5) for x, z in ((-1.5, 0.0), (0.7, 0.0), (0.9, 3.4), (-1.5, 3.4))]) - cyl_x(0.45, 3, 0, 1.8, 1.05, 24) + cyl_x(-0.5, 0.75, 0, 1.8, 0.6, 20)
        m2.append(at(dl, 1.0))
    m += m2
    # the hood's top: hatch, two lifting lugs' pads, anti-skid strips
    tilt = lambda b: b.rotate([0, math.degrees(math.atan2(1.8, NS_L)), 0]).translate([0, 0, NS_H])
    m += [tilt(q) for q in ([ext_z(rrect(5.0, -4.0, 13.0, 4.0, 0.6), -0.6, 0.35)] + [box([x, s * 9.0 - 2.4, -0.6], [x + 1.4, s * 9.0 + 2.4, 0.3]) for x in (3.0, 6.0, 9.0, 12.0) for s in (-1, 1)] + [ext_z(circle((x, y), 0.4, 10), -0.6, 0.65) for x in (5.8, 12.2) for y in (-3.2, 3.2)])]
    body = (union(m) - union(lamps)) + union(lens)
    body = body - box([-5, -40, -5], [0.0, 40, 60])
    # seams where the plates meet
    cut = [box([8.0, s * (CA_W - 0.9) - 0.25, 0.4], [8.25, s * (CA_W - 0.9) + 0.25, 30]) for s in (-1, 1)]
    body = body - union(cut)
    up = body.translate([0, 0, CU_Z - 0.01])
    # bearing timbers with spiked cleats, clear of the glued back
    t = [box([x, -16.4, 0], [x + 3.2, 16.4, CU_Z]) for x in (0.0, 7.6, 15.2, 22.8)]
    t += [box([0.2, s * 9.6 - 1.2, 0], [25.8, s * 9.6 + 1.2, CU_Z]) for s in (-1, 1)]
    return union([up] + t)


@solid
def cab_timbers():
    """The blocking under the cab itself: two sills across, two along, and the plywood pads the cab stands on."""
    m = [box([x, -16.4, 0], [x + 3.4, 16.4, CU_Z]) for x in (1.2, 11.0, 20.8)]
    m += [box([1.2, s * 12.6 - 1.4, 0], [24.2, s * 12.6 + 1.4, CU_Z]) for s in (-1, 1)]
    return union(m)


@solid
def cab_chain():
    return over_chain(26.0, CU_Z + CA_H + 0.4, 32.8)


# ------------------------------------------------------------------ the fuel tank
FT_Z = 2.4
FT_L = 58.0
FT_H = 13.0


@solid
def fuel_tank():
    """The locomotive's fuel tank on its cradle timbers: ends dished and welded, lower sides sloped, baffle seams, two fillers, sight glasses,
    vents, the air reservoirs alongside on their shelf, and the lifting lugs and mounting pads on top."""
    h = FT_Z
    m = []
    sec = lambda e: poly([(-9.6 - e, h), (9.6 + e, h), (15.2 + e, h + 5.6), (15.2 + e, h + FT_H), (-15.2 - e, h + FT_H), (-15.2 - e, h + 5.6)])
    m.append(along_x(sec(0.0), -FT_L / 2 + 0.8, FT_L / 2 - 0.8).translate([0, 0, -0.01]))
    m += [along_x(sec(0.45), *sorted((s * (FT_L / 2 - 1.8), s * (FT_L / 2 - 0.7)))) for s in (-1, 1)]
    m += [along_x(sec(-0.7) ^ CS.square((100, 100)).translate((-50, h)), *sorted((s * (FT_L / 2 - 0.9), s * (FT_L / 2)))) for s in (-1, 1)]
    for x in (-18.6, -6.2, 6.2, 18.6):                                        # baffle welds
        m.append(along_x(sec(0.28), x - 0.35, x + 0.35))
    zt = h + FT_H
    for s in (-1, 1):                                                         # mounting pads, lugs, vents
        for x in (-22.0, 22.0):
            m += [box([x - 3.6, s * 9.0 - 3.0, zt - 0.1], [x + 3.6, s * 9.0 + 3.0, zt + 0.9])] + [bolt_z(x + dx, s * 9.0 + dy, zt + 0.9, 0.42, 0.45) for dx in (-2.4, 2.4) for dy in (-1.8, 1.8)]
        m.append(along_x(CS.hull(cs_union([CS.square((4.4, 0.4)).translate((s * 11.0 - 2.2, zt - 0.1)), circle((s * 11.0, zt + 1.9), 1.2, 28)])) - circle((s * 11.0, zt + 1.95), 0.55, 16), -0.6, 0.6))
        # filler, its neck leaning out over a shelf, sight glass, emergency cut-off
        y = s * 15.2
        x = -11.0 * s
        m.append(M.hull_points([(x + dx, y + s * d, z) for dx in (-2.0, 2.0) for d, z in ((-0.3, zt - 6.6), (1.4, zt - 4.9), (1.4, zt - 1.2), (-0.3, zt - 1.2))]))
        m += [cyl_y(*sorted((y, y + s * 2.1)), x, zt - 3.0, 1.35, 28), cyl_y(*sorted((y, y + s * 2.5)), x, zt - 3.0, 0.5, 14), M.hull_points([(x + dx, y + s * d, z) for dx in (-0.95, 0.95) for d, z in ((1.3, zt - 4.8), (2.1, zt - 4.0), (1.3, zt - 3.0), (2.1, zt - 3.0))])]
        xs = 9.2 * s - 0.6
        m += [along_y(rrect(xs - 0.8, zt - 7.0, xs + 0.8, zt - 1.0, 0.7), *sorted((y - s * 0.3, y + s * 0.5))), along_y(rrect(xs + 1.6, zt - 5.0, xs + 3.2, zt - 2.4, 0.3), *sorted((y - s * 0.3, y + s * 0.6)))]
    m += [M.cylinder(1.6, 1.0, 1.0, 24).translate([x, 0, zt - 0.1]) for x in (-14.0, 14.0)] + [M.cylinder(1.9, 0.6, 0.6, 16).translate([x, 3.4, zt - 0.1]) for x in (-14.0, 14.0)]
    m += [cyl_x(-14.0, 14.0, 3.4, zt + 0.55, 0.55, 14), box([-14, 3.0, zt - 0.1], [14, 3.8, zt + 0.5])]
    # an oval manway in the middle
    m += [ext_z(rrect(-3.2, -5.4, 3.2, -0.4, 2.4), zt - 0.1, zt + 0.6)] + [bolt_z(2.5 * math.cos(math.radians(a)), -2.9 + 1.85 * math.sin(math.radians(a)), zt + 0.6, 0.3, 0.35) for a in range(0, 360, 36)]
    # cradle: cross timbers and long wedges up the sloping sides
    m += [box([x - 1.6, -16.2, 0], [x + 1.6, 16.2, h]) for x in np.linspace(-27.2, 27.2, 7)]
    m += [box([-28.6, s * 13.0 - 1.1, 0], [28.6, s * 13.0 + 1.1, 1.4]) for s in (-1, 1)] + [box([-28.6, -9.0, 0], [28.6, -6.6, h]), box([-28.6, 6.6, 0], [28.6, 9.0, h])]
    for x in (-27.2, 0.0, 27.2):
        m += [M.hull_points([(x + dx, s * y, z) for dx in (-1.6, 1.6) for y, z in ((9.5, h - 0.01), (15.6, h - 0.01), (15.6, h + 1.2), (12.2, h + 2.4))]) for s in (-1, 1)]
    return union(m)


@solid
def tank_chain():
    return over_chain(32.0, FT_Z + FT_H + 0.9, 33.8)


# ------------------------------------------------------------------ the snowplow pilot
SP_Z = 2.2


@solid
def plow_pilot():
    """A road engine's snowplow pilot standing on its skid as it hangs on the engine: the curved, pointed blade with its bolted cutting edge
    and coupler notch, the ribs and mounting plate behind, multiple-unit hoses and cable on their hooks."""
    h = SP_Z
    m = [_plank_skid(19.0, 33.0, h, plank=2.7)]
    prof = [(0.0, 0.0), (-1.9, 3.0), (-3.0, 6.0), (-3.2, 9.0), (-2.6, 11.6)]           # (x, z) of the blade's face
    wing = lambda y: 5.6 - 0.30 * abs(y)                                       # the V in plan
    for s in (-1, 1):
        for (xa, za), (xb, zb) in zip(prof, prof[1:]):
            m.append(M.hull_points([(x + wing(y) + d, s * y, h + z) for y in (0.0, 15.8) for x, z in ((xa, za), (xb, zb)) for d in (0.0, -1.1)]))
        m.append(M.hull_points([(wing(y) + d, s * y, h + z) for y in (0.0, 15.8) for d, z in ((0.55, -0.01), (-1.0, -0.01), (-1.1, 2.4), (-0.75, 2.4))]))   # cutting edge
        m += [M.cylinder(1.6, 0.4, 0.4, 6).rotate([0, 90, 0]).translate([wing(y) - 1.6, s * y, h + 1.4]) for y in (3.0, 6.2, 9.4, 12.6)]
        for y in (4.4, 9.6, 14.6):                                             # ribs, back to the mounting plate
            m.append(M.hull_points([(x, s * y + d, h + z) for d in (-0.45, 0.45) for x, z in ((wing(y) - 1.0, -0.01), (wing(y) - 3.4, 6.0), (wing(y) - 3.2, 11.0), (-7.2, 11.0), (-7.2, -0.01))]))
        m.append(box([-8.0, min(s * 3.6, s * 15.6), h - 0.01], [-6.8, max(s * 3.6, s * 15.6), h + 13.2]))
        m += [M.cylinder(0.55, 0.42, 0.42, 6).rotate([0, -90, 0]).translate([-7.9, s * y, h + z]) for y in (5.6, 9.6, 13.6) for z in (3.0, 7.4, 11.6)]
        for y in (5.6, 7.4, 9.2, 11.0):                                        # hoses hanging on the plate's back
            m.append(M.hull_points([(-8.0 + d, s * y + w, h + z) for d, w, z in ((0.1, -0.4, 8.8), (0.1, 0.4, 8.8), (-0.8, -0.35, 9.6), (-0.8, 0.35, 9.6), (-0.8, -0.35, 11.0), (-0.8, 0.35, 11.0), (0.1, -0.4, 11.4), (0.1, 0.4, 11.4))]))
    body = union(m)
    # the coupler's notch in the top
    return body - box([-20, -3.6, h + 7.4], [20, 3.6, h + 30])


# ------------------------------------------------------------------ hood doors, flat in a stack
HD2_Z = 2.0


@solid
def hood_doors():
    """Engine hood door panels stacked flat on stickers: the top one with its four doors, hinges, latches and louvres, banded to the skid."""
    h = HD2_Z
    L, W = 30.6, 21.0
    m = [_plank_skid(L + 2.0, W + 3.0, h, plank=3.0)]
    for k in range(3):
        z = h + 1.5 * k
        m.append(box([-L / 2 + 0.35 * (k % 2), -W / 2, z + 0.55], [L / 2 - 0.35 * (k % 2), W / 2, z + 1.5]))
        m += [box([x - 0.9, -W / 2 + 0.4, z - 0.01], [x + 0.9, W / 2 - 0.4, z + 0.6]) for x in np.linspace(-L / 2 + 1.4, L / 2 - 1.4, 5)]
    zt = h + 4.5
    n = 4
    p = (L - 2.0) / n
    for i in range(n):
        xa, xb = -L / 2 + 1.0 + i * p + 0.3, -L / 2 + 1.0 + (i + 1) * p - 0.3
        m.append(ext_z(rrect(xa, -W / 2 + 1.0, xb, W / 2 - 1.0, 0.5), zt - 0.05, zt + 0.4))
        m += [ext_z(rrect(xa - 0.5 if i % 2 == 0 else xb - 0.9, y - 0.8, xa + 0.9 if i % 2 == 0 else xb + 0.5, y + 0.8, 0.3), zt, zt + 0.8) for y in (-6.4, 0.0, 6.4)]
        xl = xb - 1.1 if i % 2 == 0 else xa + 1.1
        m += [ext_z(rrect(xl - 0.42, y - 0.9, xl + 0.42, y + 0.9, 0.35), zt, zt + 0.9) for y in (-3.4, 3.4)]
        if i in (1, 2, 3):
            xm = (xa + xb) / 2
            m += [M.hull_points([(x, y + dy, zt + 0.35 + dz) for x in (xm - 2.0, xm + 2.0) for dy, dz in ((0.0, 0.0), (0.8, 0.0), (0.0, 0.5))]) for y in np.arange(1.6, 7.0, 1.1)]
    for x in (-L / 4, L / 4):
        m.append(box([x - 0.5, -W / 2 - 0.35, h - 0.01], [x + 0.5, W / 2 + 0.35, zt + 0.95]))
    return union(m)


# ------------------------------------------------------------------ seats and control stand
ST_Z = 2.0


@solid
def cab_seats():
    """The crew's side of the cab on a skid: the control stand with its levers, screen and gauges, and three high-back seats."""
    h = ST_Z
    m = [_plank_skid(17.0, 32.0, h, plank=2.8)]
    # control stand: a desk with a sloping top and the stand of levers
    m.append(M.hull_points([(x, y, z) for y in (6.0, 14.4) for x, z in ((-6.0, h - 0.01), (3.0, h - 0.01), (4.0, h + 5.0), (4.0, h + 5.8), (-1.0, h + 8.2), (-6.0, h + 8.2))]))
    sl = math.degrees(math.atan2(2.4, 5.0))
    pan = lambda q: q.rotate([0, sl, 0]).translate([-1.0, 0, h + 8.2])
    m += [pan(box([0.4, y, -0.4], [2.8, y + 2.4, 0.35])) for y in (6.7, 11.2)] + [pan(ext_z(circle((x, y), 0.5, 14), -0.4, 0.4)) for x in (1.0, 2.4) for y in (9.7, 10.6)]
    m += [pan(box([3.6, y, -0.4], [4.2, y + 0.7, 1.5])) for y in (7.0, 8.4, 9.8, 12.0)]
    m += [box([-5.6, 6.6, h + 8.1], [-3.6, 13.8, h + 11.4])]
    m += [M.hull_points([(-3.7 + d, y + e, z) for d in (0.0, 0.35) for e, z in ((0.0, h + 8.6), (2.8, h + 8.6), (0.0, h + 10.8), (2.8, h + 10.8))]) for y in (7.0, 10.6)]
    # seats: a pedestal, cushion, back and head rest
    def seat(x, y):
        q = [M.cylinder(0.8, 2.3, 2.3, 32).translate([0, 0, h - 0.01]), M.cylinder(2.3, 1.2, 1.2, 24).translate([0, 0, h]), M.batch_hull([M.cylinder(0.01, 1.2, 1.2, 24).translate([0, 0, h + 1.4]), ext_z(rrect(-2.5, -2.4, 2.5, 2.4, 0.7), h + 2.7, h + 4.1)])]
        q += [M.hull(union([ext_z(rrect(-2.7, -2.3, -1.2, 2.3, 0.6), h + 3.0, h + 4.6), ext_z(rrect(-3.7, -2.0, -2.4, 2.0, 0.6), h + 9.0, h + 9.4)])), M.hull(union([ext_z(rrect(-3.6, -1.2, -2.5, 1.2, 0.5), h + 9.0, h + 9.1), ext_z(rrect(-4.0, -1.3, -2.8, 1.3, 0.5), h + 10.6, h + 11.2)]))]
        q += [M.hull_points([(xx, s * yy, z) for xx, z in ((-2.4, h + 5.4), (-2.4, h + 6.4), (1.0, h + 6.4), (1.0, h + 5.8)) for yy in (2.0, 2.9)]) + M.hull_points([(xx, s * yy, z) for yy in (2.0, 2.9) for xx, z in ((-2.4, h + 3.2), (-1.0, h + 3.2), (1.0, h + 6.0), (-2.4, h + 6.0))]) for s in (-1, 1)]
        return union(q).translate([x, y, 0])
    m += [seat(0.6, 0.4), seat(0.6, -6.0), seat(0.6, -12.4)]
    return union(m)


def scene_loccab():
    L = ft(60.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 10.0
    P = "Cobalt Blue"
    # nose toward -x
    turn = lambda q: q.rotate([0, 0, 180])
    xn = x + NS_L + 0.5
    n = cab_nose()
    lo, hi = n.trim_by_plane((0, 0, -1), -CU_Z - 1e-3), n.trim_by_plane((0, 0, 1), CU_Z + 1e-3)
    F._put(s, "Cocoa Brown", turn(lo).translate([xn, 0, zd]))
    F._put(s, P, turn(hi).translate([xn, 0, zd]))
    xc = xn + CA_L
    F._put(s, "Cocoa Brown", turn(cab_timbers()).translate([xc, 0, zd]))
    F._put(s, P, turn(cab_shell().rotate([180, 0, 0]).translate([0, 0, CA_H])).translate([xc, 0, zd + CU_Z]))
    F._put(s, "Black", turn(cab_glass().rotate([180, 0, 0]).translate([0, 0, CA_H - 1.5])).translate([xc, 0, zd + CU_Z]))
    F._put(s, "Light Gray", turn(cab_roof()).translate([xc, 0, zd + CU_Z + CA_H]))
    x = xc + 3.6
    _place(s, plow_pilot(), "Cocoa Brown", (SP_Z, "Sunflower Yellow"), x + 9.5, zd, rz=180)
    x += 19.0 + 2.6
    _place(s, fuel_tank(), "Cocoa Brown", (FT_Z, "Black"), x + FT_L / 2, zd)
    for dx in (-15.4, 15.4):
        F._put(s, "Black", tank_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x + FT_L / 2 + dx - 0.55, 0, zd]))
    x += FT_L + 2.6
    _place(s, cab_seats(), "Cocoa Brown", (ST_Z, "Titan Gray"), x + 8.5, zd)
    x += 17.0 + 2.6
    _place(s, hood_doors(), "Cocoa Brown", (HD2_Z, P), x + 12.0, zd, rz=90)
    return s


SCENES = {"loccab": scene_loccab}
