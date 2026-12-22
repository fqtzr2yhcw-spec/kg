"""Flatcar loads: the showpiece batch (LOADS_SHOWPIECE.md): the carnival. Made for the 0.2 mm nozzle at 0.10 mm
layers, to the rules in hoarch.flatloads3: every overhang 45 degrees or less (or 0.5 mm or less, or a short
bridge), nothing floating, no sealed pockets, colour changes on the 0.2 mm grid, at most one per piece. Generic
hardware: no maker's or show's names."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, cut_ring, gear_cs, polar
from .flatloads5c import bolt_circle
from .flatloads6b import blocked
from .flatloads7 import above, blocked_y, smooth
from .flatloads7c import bar
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear
from .storefront import text_cs

S2 = math.sqrt(2.0)


def chain(pts, seg=22):
    """A limb: the hulls of successive balls [(x, y, z, r), ...]."""
    b = [M.sphere(r, seg).translate([x, y, z]) for x, y, z, r in pts]
    return union([M.batch_hull([p, q]) for p, q in zip(b, b[1:])])


def stroke(pts, w0, w1=None):
    """A curved flat stroke through points, tapering from w0 to w1 wide (a section)."""
    w1 = w0 if w1 is None else w1
    n = len(pts)
    c = [circle(p, (w0 + (w1 - w0) * k / (n - 1)) / 2, 14) for k, p in enumerate(pts)]
    return cs_union([CS.hull(cs_union([a, b])) for a, b in zip(c, c[1:])])


def volute(cx, cy, r, turns=1.35, a0=0.0, sgn=1, w=0.42):
    """A scroll: a spiral stroke with its eye."""
    pts = [polar(r * (1 - 0.8 * t), a0 + sgn * 360 * turns * t, (cx, cy)) for t in np.linspace(0, 1, 26)]
    return stroke(pts, w, w * 0.6) + circle(pts[-1], w * 0.75, 14)


# ================================================================== 1. carousel and band organ
CA_H = 2.4                   # skids and pallets: brown below
OF_Z = 1.2                   # the organ front: ground colour below, its carving gold above


def _horse(pose=0):
    """A carved carousel horse standing on z = 0, facing +x: body, legs with hocks and hooves, the arched neck and
    raised head, ears, flowing mane and tail, saddle on its blanket, jewelled breast collar and bridle. The brass
    pole through the middle carries the belly while it prints; the tail and four hooves stand with it."""
    B = [(-3.9, 0.0, 8.2, 2.35), (0.0, 0.0, 7.95, 2.1), (3.6, 0.0, 8.3, 2.3)]
    grow = lambda e: chain([(x, y, z, r + e) for x, y, z, r in B], 40)
    m = [grow(0.0)]
    step = 0.9 if pose else 0.0
    for sy, dx in ((1, 0.0), (-1, 1.0)):                                         # forelegs, one stepping out
        q = dx * (1.0 + step)
        m.append(chain([(3.5, sy * 1.05, 7.4, 1.45), (3.9 + 0.8 * q, sy * 1.2, 3.8, 0.92), (3.7 + 1.5 * q, sy * 1.2, 1.4, 0.72), (3.9 + 1.7 * q, sy * 1.2, 0.5, 0.82)], 20))
        m.append(M.cylinder(0.9, 1.05, 0.84, 18).translate([3.95 + 1.7 * q, sy * 1.2, 0.0]))
    for sy, dx in ((-1, 0.0), (1, 1.0)):                                         # hind legs
        q = dx * (1.0 + step)
        m.append(chain([(-4.1, sy * 1.0, 7.6, 1.85), (-5.3 - 0.7 * q, sy * 1.25, 3.9, 1.0), (-4.8 - 1.3 * q, sy * 1.25, 1.4, 0.74), (-4.5 - 1.3 * q, sy * 1.25, 0.5, 0.84)], 20))
        m.append(M.cylinder(0.9, 1.05, 0.86, 18).translate([-4.45 - 1.3 * q, sy * 1.25, 0.0]))
    m.append(chain([(3.7, 0.0, 9.3, 2.25), (4.7, 0.0, 11.4, 1.85), (5.3, 0.0, 13.4, 1.5), (5.75, 0.0, 14.7, 1.35)], 34))                                                              # neck
    m += [chain([(5.9, 0.0, 14.7, 1.4), (6.9, 0.0, 15.2, 1.2), (8.3, 0.0, 16.4, 0.82), (8.9, 0.0, 17.0, 0.78)], 28)]                                                                # head, its cheeks and nostrils
    m += [M.sphere(0.95, 20).translate([6.7, sy * 0.42, 14.95]) for sy in (-1, 1)] + [M.sphere(0.24, 10).translate([9.35, sy * 0.42, 17.45]) for sy in (-1, 1)]
    m += [chain([(5.35, sy * 0.72, 15.7, 0.48), (4.95, sy * 0.85, 17.2, 0.16)], 14) for sy in (-1, 1)]                      # ears
    m += [M.sphere(0.24, 12).translate([7.1, sy * 0.98, 15.95]) for sy in (-1, 1)]
    for k in range(6):                                                           # mane, in locks both sides, blown back
        t = k / 5.0
        x, z, r = np.interp(t, [0, 0.55, 1], [2.4, 3.6, 4.5]), np.interp(t, [0, 0.55, 1], [10.9, 13.2, 15.3]), 0.66 - 0.1 * t
        for sy in (-1, 1):
            m.append(chain([(x + 0.35, 0.0, z + 0.35, r), (x + 0.0, sy * 1.0, z - 0.4, 0.5), (x + 0.25, sy * (1.9 - 0.55 * t), z - 1.6, 0.4), (x + 0.75, sy * (1.98 - 0.55 * t), z - 2.4, 0.22)], 14))
    m.append(chain([(5.4, 0.0, 16.0, 0.55), (6.5, 0.0, 16.35, 0.36)], 14))         # forelock
    m += [chain([(-6.0, 0.0, 9.1, 0.8), (-7.6 - 0.4 * j, 0.42 * j, 7.6, 0.85), (-8.0 - 0.25 * j, 0.55 * j, 4.2, 0.72), (-7.3 - 0.1 * j, 0.5 * j, 0.5, 0.5)], 16) for j in (-1, 0, 1)]                      # tail, down to the board
    m.append(grow(0.24) ^ box([-2.5, -9, 7.3], [1.5, 9, 99]))                    # blanket, its fringe
    m += [M.sphere(0.22, 10).translate([x, sy * 2.24, 7.6]) for x in np.arange(-2.3, 1.5, 0.52) for sy in (-1, 1)]
    m.append(chain([(-2.3, 0.0, 10.7, 0.75), (-1.2, 0.0, 10.1, 0.95), (0.4, 0.0, 10.1, 0.9), (1.2, 0.0, 10.6, 0.55)], 22))                                                                             # saddle
    m.append(M.hull(union([M.sphere(0.6, 18).translate([-2.45, sy * 0.65, 11.2]) for sy in (-1, 1)] + [M.sphere(0.5, 18).translate([-2.1, 0, 10.4])])))
    m += [(grow(0.42) - grow(0.1)) ^ box([-0.75, min(0, sy * 3), 7.9], [-0.25, max(0, sy * 3), 10.4]) for sy in (-1, 1)]
    col = chain([(3.3, 0.0, 8.9, 2.42), (3.5, 0.0, 9.1, 2.42)], 40)              # breast collar, a jewel every step
    band = (col ^ M.hull_points([(2.2, y, z) for y in (-9, 9) for z in (11.4, 12.2)] + [(6.4, y, z) for y in (-9, 9) for z in (7.2, 8.0)]))
    m.append(band)
    for a in range(-75, 76, 25):
        c, d = math.cos(math.radians(a)), math.sin(math.radians(a))
        m.append(M.sphere(0.26, 10).translate([3.4 + 2.06 * c, 2.4 * d, 9.15 - 1.03 * c]))
    m += [M.cylinder(0.32, r, r, 24).translate([0, 0, -0.16]).rotate([0, 48, 0]).translate([x, 0, z]) for x, z, r in ((7.75, 15.93, 1.06), (6.35, 14.9, 1.44))]                         # bridle
    pole = M.extrude(CS([np.array([polar(0.78 if k % 2 else 0.62, 45 * k) for k in range(8)])]), 14.6, 90, 900.0)
    m += [pole.translate([-0.5, 0, 0.0]), M.sphere(0.95, 20).translate([-0.5, 0, 14.7]), M.cylinder(0.6, 1.7, 1.4, 28).translate([-0.5, 0, 0])]
    return union(m) ^ box([-30, -30, 0.0], [30, 30, 30])


@solid
def horse_pallet():
    """Three carved carousel horses standing abreast on a pallet, each on its own brass pole."""
    h = CA_H
    parts = [_plank_skid(22.0, 25.4, h, plank=2.75)]
    for k, y in enumerate((-7.9, 0.0, 7.9)):
        parts.append(_horse(k % 2).translate([-0.6 + 0.5 * (k % 2), y, h - 0.02]))
    return union(parts)


OG_W, OG_H = 18.0, 27.0      # the organ front's half width and height


def _front_cs():
    """The organ front's outline: a stepped base, the bays, two scrolled shoulders, the arched crest."""
    half = [(0.0, 0.0), (17.4, 0.0), (17.4, 2.0), (16.6, 2.6), (16.6, 17.2), (17.6, 18.0), (17.8, 19.4), (16.6, 21.0), (14.4, 21.4), (12.6, 20.6), (10.8, 21.2), (9.6, 22.8), (7.6, 24.6), (4.6, 26.2), (1.8, 26.9), (0.0, 27.0)]
    return CS([np.array([(x, y) for x, y in half] + [(-x, y) for x, y in half[::-1][1:-1]])]).simplify(1e-3)


@solid
def organ_front():
    """The front of a fairground band organ, lying on its back: three arched bays of pipes between twisted columns,
    the snare and bass drums in the wings, the conductor's plinth, the scrolled cornice with its bulbs and the shell
    crest. Its carving prints gold on the ground colour."""
    out = _front_cs()
    parts = [ext_z(out, 0.0, OF_Z)]
    z = OF_Z - 0.02
    g = [out - out.offset(-0.5, JoinType.Miter)]                                 # gilt edge
    g.append(CS.square((33.0, 0.6)).translate((-16.5, 2.2)))
    g.append(CS.square((33.0, 0.55)).translate((-16.5, 16.9)))
    up = []
    for x0, w, y1 in ((-6.0, 3.3, 14.6), (0.0, 2.6, 15.8), (6.0, 3.3, 14.6)):    # arched bays, their pipes
        arch = cs_union([circle((x0, y1 - w), w, 48) ^ above(y1 - w), CS.square((2 * w, y1 - w - 3.6)).translate((x0 - w, 3.6))])
        g.append(arch - arch.offset(-0.42, JoinType.Miter))
        n = 6 if w > 3 else 4
        for k in range(n):
            x = x0 + (k - (n - 1) / 2) * (2 * w - 1.1) / n
            t = abs(k - (n - 1) / 2) / ((n - 1) / 2)
            top = y1 - 1.0 - 2.4 * t
            r = 0.38
            up.append(along_y(circle((x, z + 0.1), r, 18) ^ above(z), 4.4, top))
            up.append(box([x - 0.3, 5.3, z], [x + 0.3, 5.7, z + 0.75]))
    for x in (-10.0, -2.9 - 0.15, 2.9 + 0.15, 10.0):                             # twisted columns
        up.append(along_y(circle((x, z), 0.55, 20) ^ above(z), 3.4, 16.0))
        up += [M.hull_points([(x + s * 0.68, y + s * 0.35 + d, zz) for s in (-1, 1) for d in (0.0, 0.3) for zz in (z, z + 0.35)] + [(x, y + 0.15, z + 0.75)]) for y in np.arange(4.0, 15.6, 0.95)]
        up += [ext_z(rrect(x - 0.85, y, x + 0.85, y + 0.7, 0.15), z, z + 0.85) for y in (2.8, 15.9)]
    for x, r in ((-13.4, 2.7), (13.4, 2.7)):                                     # drums in the wings
        up.append(M.cylinder(1.0, r, r, 56).translate([x, 9.4, z]) - M.cylinder(2, r - 0.35, r - 0.35, 56).translate([x, 9.4, z + 0.75]))
        up += [M.cylinder(1.25, 0.2, 0.2, 10).translate([*polar(r + 0.12, 45 * k + 22.5, (x, 9.4)), z]) for k in range(8)]
        g.append(volute(x - 1.5, 14.6, 1.25, a0=0, sgn=1) + volute(x + 1.5, 14.6, 1.25, a0=180, sgn=-1))
        g.append(volute(x - 1.5, 4.7, 1.05, a0=0, sgn=-1) + volute(x + 1.5, 4.7, 1.05, a0=180, sgn=1))
    for s in (-1, 1):                                                            # shoulders and crest
        g.append(volute(s * 15.2, 19.2, 1.5, a0=90, sgn=-s))
        g.append(volute(s * 9.0, 19.8, 1.35, a0=90 + s * 60, sgn=s))
        g.append(stroke([(s * 13.2, 19.0), (s * 11.8, 18.4), (s * 10.4, 18.8)], 0.5, 0.35))
        g.append(stroke([(s * 7.2, 21.6), (s * 5.4, 23.4), (s * 3.2, 24.6)], 0.55, 0.3))
        g.append(stroke([(s * 6.6, 19.0), (s * 5.0, 20.6), (s * 3.4, 21.0)], 0.5, 0.3))
    for k in range(7):                                                           # shell
        a = 90 + (k - 3) * 24
        up.append(M.hull(union([M.cylinder(0.5, 0.42, 0.42, 14).translate([*polar(1.0, a, (0, 20.4)), z]), M.cylinder(0.85, 0.6, 0.5, 14).translate([*polar(3.9, a, (0, 20.4)), z])])))
    up.append(M.cylinder(1.15, 1.15, 0.9, 28).translate([0, 20.4, z]))
    ey = np.array(out.offset(-1.15, JoinType.Miter).to_polygons()[0])            # bulbs following the edge
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([ey, ey[:1]]), axis=0), axis=1))]
    loop = np.vstack([ey, ey[:1]])
    for s in np.arange(0.4, d[-1], 1.45):
        x, y = np.interp(s, d, loop[:, 0]), np.interp(s, d, loop[:, 1])
        if y > 17.6 or abs(x) > 15.2 and y > 3.4:
            up.append(M.cylinder(0.6, 0.32, 0.24, 12).translate([x, y, z]))
    up.append(ext_z(rrect(-2.3, 0.7, 2.3, 1.9, 0.3), z, z + 0.7))
    return union(parts + [ext_z(cs_union(g), z, OF_Z + 0.5)] + up) ^ ext_z(out, -1, 9)


@solid
def organ_case():
    """The band organ's case on its skid, open to its front: the panelled sides and back with the bellows, the crank
    wheel and the music tray behind, the wings standing out to carry the front."""
    h = CA_H
    parts, cuts = [_plank_skid(39.0, 16.0, h, plank=3.0)], []
    parts.append(box([-16.4, -3.8, h - 0.01], [16.4, -1.4, h + 16.8]))           # the board the front glues to
    parts.append(box([-9.4, -3.8, h + 16.7], [9.4, -1.4, h + 21.0]))
    parts.append(box([-10.6, -1.5, h - 0.01], [10.6, 6.0, h + 18.6]))
    parts.append(M.hull(union([box([-10.6, -1.5, h + 18.0], [10.6, 6.0, h + 18.1]), box([-11.1, -1.5, h + 18.6], [11.1, 6.5, h + 19.3])])))
    parts.append(box([-17.4, -4.4, h - 0.01], [17.4, 6.4, h + 1.0]))
    for x0, x1 in ((-9.8, -3.6), (-3.1, 3.1), (3.6, 9.8)):                       # back panels
        for za, zb in ((h + 1.8, h + 8.6), (h + 9.2, h + 17.4)):
            cuts.append(box([x0, 5.75, za], [x1, 9, zb]) - box([x0 + 0.5, 0, za + 0.5], [x1 - 0.5, 5.99, zb - 0.5]))
    for s in (-1, 1):                                                            # side panels
        for za, zb in ((h + 1.8, h + 8.6), (h + 9.2, h + 17.4)):
            a, b = sorted((s * 10.35, s * 12))
            cuts.append(box([a, -0.8, za], [b, 5.3, zb]) - box([min(0, s * 10.58), -0.3, za + 0.5], [max(0, s * 10.58), 4.8, zb - 0.5]))
    wheel = blocked_y(5.5, 7.2, 2.7, 6.7, h + 5.2, h + 0.99, 0.5)                # crank wheel
    wheel = wheel - union([along_y(CS([np.array([polar(2.2, a, (6.7, h + 5.2)) for a in np.linspace(72 * k + 8, 72 * k + 64, 6)] + [polar(0.8, a, (6.7, h + 5.2)) for a in np.linspace(72 * k + 52, 72 * k + 20, 3)])]), 6.75, 8) for k in range(5)])
    works = [wheel, boss_y(6.7, 7.2, h + 5.2, 0.55, 0.42, 18)]
    for j in range(5):                                                           # bellows, folding out as they rise
        z = h + 1.0 + 1.3 * j
        works.append(M.hull_points([(x, y, zz) for x in (-9.4, -3.9) for y, zz in ((5.5, z), (6.5, z), (7.5, z + 0.65), (6.5, z + 1.3), (5.5, z + 1.3))]))
    works.append(M.hull_points([(x, y, zz) for x in (-3.2, 3.2) for y, zz in ((5.5, h + 9.2), (5.5, h + 11.6), (7.7, h + 11.2), (7.7, h + 11.6))]))                         # music tray, its folded book
    works.append(box([-2.5, 5.5, h + 11.5], [2.5, 7.4, h + 13.0]) - union([box([-9, 7.2, z], [9, 9, z + 0.12]) for z in np.arange(h + 11.8, h + 13.0, 0.3)]))
    for s in (-1, 1):                                                            # knees behind the wings
        for x in (12.6, 15.4):
            parts.append(M.hull_points([(s * x + dx, y, zz) for dx in (-0.4, 0.4) for y, zz in ((-1.5, h + 0.9), (4.6, h + 0.9), (-1.5, h + 13.6))]))
    return union([union(parts) - union(cuts)] + works)


@solid
def carousel_center():
    """The carousel's centre casing on its skid: eight sides of mirrors and scrollwork, the bulbs, the moulded base
    and cornice, the bevel gear and sweep sockets on top."""
    h = CA_H
    parts, cuts = [_plank_skid(23.4, 23.4, h, plank=2.9)], []
    ap = 8.8                                                                     # to the flats
    octo = lambda a: CS([np.array([polar(a / math.cos(math.pi / 8), 45 * k + 22.5) for k in range(8)])])
    lay = lambda a0, z0, a1, z1: M.hull(union([ext_z(octo(a0), z0, z0 + 0.01), ext_z(octo(a1), z1 - 0.01, z1)]))
    parts += [ext_z(octo(ap + 1.4), h - 0.01, h + 1.2), lay(ap + 1.4, h + 1.19, ap + 0.3, h + 2.2), ext_z(octo(ap), h + 2.1, h + 18.6), lay(ap, h + 18.0, ap + 1.9, h + 19.9), ext_z(octo(ap + 1.9), h + 19.89, h + 21.6), lay(ap + 1.9, h + 21.59, ap + 1.2, h + 22.2)]
    for k in range(8):
        f = []
        oval = circle((0, 0), 1.0, 48).scale((2.35, 4.0)).translate((0, h + 11.4))
        f.append(along_x(oval.offset(0.45, circular_segments=48) - oval, ap - 0.1, ap + 0.42))
        c = [along_x(oval, ap - 0.25, ap + 1)]
        g = [volute(s * 2.1, h + 16.9, 0.75, a0=90 - s * 90, sgn=s, w=0.36) for s in (-1, 1)] + [volute(s * 2.1, h + 5.2, 0.95, a0=90 - s * 90, sgn=-s, w=0.38) for s in (-1, 1)]
        g += [stroke([(s * 0.2, h + 4.0), (s * 1.0, h + 3.4), (s * 2.6, h + 3.6)], 0.4, 0.3) for s in (-1, 1)] + [circle((0, h + 5.4), 0.5, 20), circle((0, h + 17.1), 0.42, 20)]
        f.append(along_x(cs_union(g), ap - 0.1, ap + 0.38))
        f += [cyl_x(ap + 1.8, ap + 2.25, y, h + 20.75, 0.36, 16) for y in np.arange(-3.3, 3.4, 1.1)]
        f += [boss_x(ap + 1.35, y, h + 0.6, 0.3, 0.3, 12) for y in np.arange(-3.0, 3.1, 1.5)]
        parts.append(union(f).rotate([0, 0, 45 * k]))
        cuts.append(union(c).rotate([0, 0, 45 * k]))
        parts.append(rev_z([(0.0, h + 2.0), (0.62, h + 2.0), (0.62, h + 18.4), (0.0, h + 18.4)], 16).translate([*polar(ap / math.cos(math.pi / 8) - 0.1, 45 * k + 22.5), 0]))
    zt = h + 22.2
    parts.append(ext_z(gear_cs(6.4, 48, 0.5), zt - 0.02, zt + 1.0))              # gear, sockets for the sweeps, the pole's end
    parts.append(rev_z([(0.0, zt), (4.4, zt), (4.4, zt + 1.8), (1.9, zt + 1.8), (1.9, zt + 4.2), (1.4, zt + 4.7), (0.0, zt + 4.7)], 64))
    parts += [(box([1.5, -0.6, zt + 1.7], [4.3, 0.6, zt + 3.2])).rotate([0, 0, 45 * k]) for k in range(8)]
    return union(parts) - union(cuts)


@solid
def pole_rack():
    """The carousel's twisted brass poles in their rack: nine, bedded in three notched timbers."""
    h = CA_H
    parts = [_plank_skid(34.0, 14.6, h, plank=2.85)]
    for j in range(9):
        y = (j - 4) * 1.55
        z = h + 0.62
        rod = M.extrude(CS([np.array([polar(0.62 if k % 2 else 0.44, 45 * k) for k in range(8)])]), 31.0, 180, 1980.0).rotate([0, 90, 0]).translate([-15.5, y, z])
        parts += [rod ^ box([-99, -99, h - 0.01], [99, 99, 99]), box([-15.5, y - 0.42, h - 0.01], [15.5, y + 0.42, z])]
        parts += [blocked(x, x + 0.7, 0.74, y, z, h - 0.01, 0.9) for x in (-16.0, 15.3)]
    parts += [box([x - 0.7, -7.2, h - 0.01], [x + 0.7, 7.2, h + 1.6]) for x in (-10.0, 0.0, 10.0)]
    parts += [bolt_z(x, y, h + 1.6, 0.35, 0.4) for x in (-10.0, 0.0, 10.0) for y in (-6.8, 6.8)]
    return union(parts)


def organ_loaded():
    """The band organ with its front on, as {colour: [solids]} about the origin."""
    hi, lo = organ_front().split_by_plane((0.0, 0.0, 1.0), OF_Z + 1e-3)
    case_hi, case_lo = organ_case().split_by_plane((0.0, 0.0, 1.0), CA_H + 1e-3)
    st = lambda m: m.rotate([90, 0, 0]).translate([0, -3.81, CA_H + 1.01])
    return {"Cocoa Brown": [case_lo], "Maroon Red": [case_hi], "Ivory White": [st(lo)], "Gold": [st(hi)]}


def scene_carousel():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for c, ms in organ_loaded().items():
        for m in ms:
            F._put(s, c, m.translate([23.0, 0, zd]))
    for x in (56.0, 81.0):
        _place(s, horse_pallet(), "Cocoa Brown", (CA_H, "Ivory White"), x, zd)
    _place(s, carousel_center(), "Cocoa Brown", (CA_H, "Turquoise"), 107.0, zd)
    _place(s, pole_rack(), "Cocoa Brown", (CA_H, "Gold"), 139.0, zd)
    return s


# ================================================================== 2. Ferris wheel
FW_H = 2.4


@solid
def wheel_panels():
    """The wheel broken down: six of its twelve pie-shaped panels stacked on a skid, each a truss of tubes from the hub
    pins out to the double rim, laced with cross bracing, the bulbs along the top one."""
    h = FW_H
    parts = [_plank_skid(58.0, 28.6, h, plank=2.9)]
    R0, R1, x0 = 7.0, 54.0, -28.6                                                # radii, and where the axle would be
    c = (x0 - R0 + 2.0, 0.0)
    at = lambda r, a: polar(r, a, c)
    a1 = 14.2
    web = [bar(at(R0 + 0.2, s * 9.0), at(R1, s * a1), 1.3) for s in (-1, 1)]
    arc = lambda r, w: CS([np.array([at(r + w / 2, a) for a in np.linspace(-a1, a1, 24)] + [at(r - w / 2, a) for a in np.linspace(a1, -a1, 24)])])
    web += [arc(R1, 1.5), arc(R1 - 5.0, 1.2), arc(R0 + 1.0, 2.6), arc(24.0, 1.0), arc(37.5, 1.0)]
    for ra, rb in ((R0 + 1.5, 24.0), (24.0, 37.5), (37.5, R1 - 5.0)):
        ha, hb = 9.0 + (a1 - 9.0) * (ra - R0) / (R1 - R0), 9.0 + (a1 - 9.0) * (rb - R0) / (R1 - R0)
        web += [bar(at(ra, -ha), at(rb, hb), 0.75), bar(at(ra, ha), at(rb, -hb), 0.75)]
    na = 8
    for k in range(na):
        u, v = -a1 + 2 * a1 * k / na, -a1 + 2 * a1 * (k + 1) / na
        web.append(bar(at(R1 - 5.0, u if k % 2 else v), at(R1, v if k % 2 else u), 0.7))
    cs = cs_union(web)
    n, t = 6, 1.3
    for k in range(n):                                                           # the stack: a shadow line between panels
        z = h - 0.01 + k * t
        parts.append(ext_z(cs.offset(-0.22, JoinType.Miter), z, z + 0.36))
        parts.append(ext_z(cs, z + 0.35, z + t + 0.01))
    zt = h + n * t
    parts += [M.cylinder(0.65, 0.4, 0.28, 12).translate([*at(R1, a), zt - 0.02]) for a in np.linspace(-a1 + 0.7, a1 - 0.7, 17)]
    for s in (-1, 1):                                                            # and down both sides
        p, q = np.array(at(R0 + 0.2, s * 9.0)), np.array(at(R1, s * a1))
        parts += [M.cylinder(0.6, 0.36, 0.26, 12).translate([*(p + (q - p) * t), zt - 0.02]) for t in np.linspace(0.08, 0.86, 18)]
    parts += [bolt_z(*at(R0 + 1.0, a), zt, 0.45, 0.5) for a in (-6.0, 0.0, 6.0)]
    for sy in (-1, 1):                                                           # brace tubes bundled in the corners, banded
        for y, z in ((12.9, h + 0.75), (11.2, h + 0.75), (12.05, h + 2.2)):
            parts.append(blocked(-28.0, -5.0 - (0.0 if z < h + 1 else 0.8), 0.82, sy * y, z, h - 0.01, 0.8 if z < h + 1 else 0.3))
        parts += [box([x, min(sy * 10.2, sy * 13.9), h - 0.01], [x + 0.6, max(sy * 10.2, sy * 13.9), h + 1.6]) for x in (-25.0, -9.0)]
    return union(parts)


@solid
def seat_pair():
    """Two of the wheel's seats on a skid: the scalloped tub with its rolled sides and crest, the slatted bench, the
    lap bar, the foot board, the hangers with their pins."""
    h = FW_H
    parts = [_plank_skid(13.4, 26.0, h, plank=2.7)]

    def seat():
        W = 4.9
        prof = [(-4.6, 0.0), (4.4, 0.0), (5.2, 0.9), (5.4, 3.0), (5.0, 4.6), (4.3, 5.4), (3.6, 5.0), (3.4, 3.2), (2.9, 1.4), (-0.6, 1.4), (-0.6, 3.6), (-3.2, 3.9), (-3.7, 6.2), (-4.3, 8.6), (-5.2, 9.4), (-5.9, 8.8), (-5.6, 6.0), (-5.2, 3.0)]
        tub = along_y(CS([np.array(prof)]), -W, W)
        side = CS([np.array(smooth([(-5.3, 0.4), (4.4, 0.0), (5.4, 2.6), (4.9, 5.0), (3.0, 5.9), (0.9, 5.0), (-1.2, 5.6), (-2.6, 7.6), (-4.2, 9.1), (-5.7, 9.0), (-5.8, 6.0)], 5))])
        m = [tub]
        for s in (-1, 1):
            a, b = sorted((s * (W - 0.1), s * (W + 0.75)))
            m.append(along_y(side, a, b))
            f = s * (W + 0.75)
            g = [volute(-3.6, 6.2, 1.35, a0=200, sgn=-1, w=0.4), volute(3.6, 3.7, 1.15, a0=0, sgn=1, w=0.38), stroke([(-2.6, 3.0), (-0.6, 2.2), (1.8, 2.6)], 0.42, 0.3), circle((0.0, 3.8), 0.42, 18)]
            m.append(along_y(cs_union(g), *sorted((f - s * 0.05, f + s * 0.38))))
            m.append(along_y(CS([np.array([(-1.6, 4.4), (1.4, 4.4), (0.75, 9.8), (0.4, 11.2), (-0.6, 11.2), (-0.95, 9.8)])]), a, b))        # hanger, its pin
            m.append(boss_y(-0.1, f, 10.2, 0.55, s * 0.42, 18))
            m.append(along_y(circle((-0.1, 10.2), 1.25, 28), a, b))
        slats = [box([x, -W + 0.4, 3.55], [x + 0.14, W - 0.4, 4.2]) for x in np.arange(-2.9, -0.7, 0.55)]
        bar_ = along_y(cs_union([circle((3.95, 5.35), 0.42, 18)]), -W, W)
        crest = along_x(cs_union([circle((0, 9.0), 1.5, 36), circle((-2.4, 8.7), 1.0, 28), circle((2.4, 8.7), 1.0, 28), CS.square((8.4, 1.5)).translate((-4.2, 7.0))]), -5.5, -4.5)
        shell = along_x(volute(0.0, 9.1, 0.95, a0=90, sgn=1, w=0.34), -4.55, -4.12)
        return union(m + [bar_, crest, shell]) - union(slats)
    for y in (-6.6, 6.6):
        parts.append(seat().translate([0.2, y, h - 0.02]))
    return union(parts)


@solid
def wheel_drive():
    """The wheel's hub and works on a skid: the axle standing on its lower spider with twelve pin sockets, the upper
    spider, the lighting slip rings; the gasoline engine with its flywheel, the clutch lever, the cable sheave."""
    h = FW_H
    parts, cuts = [_plank_skid(31.0, 25.4, h, plank=2.85)], []
    cx = -5.4
    hub = [rev_z([(0.0, h - 0.01), (3.0, h - 0.01), (3.0, h + 1.6), (2.0, h + 2.6), (2.0, h + 9.4), (4.4, h + 11.8), (4.4, h + 13.2), (2.0, h + 13.2), (2.0, h + 14.0), (1.4, h + 14.0), (1.4, h + 18.6), (1.0, h + 19.0), (0.0, h + 19.0)], 64)]
    for k in range(12):
        hub.append(box([2.0, -0.8, h - 0.01], [9.4, 0.8, h + 1.3]).rotate([0, 0, 30 * k]))
        hub.append((M.cylinder(1.9, 0.95, 0.95, 20).translate([9.0, 0, h - 0.01]) - M.cylinder(3, 0.4, 0.4, 14).translate([9.0, 0, h + 0.8])).rotate([0, 0, 30 * k]))
        hub.append((box([1.8, -0.55, h + 12.0], [5.0, 0.55, h + 13.1]) ^ rev_z([(0, h + 9), (1.9, h + 9.4), (5.1, h + 12.6), (5.1, h + 14), (0, h + 14)], 48)).rotate([0, 0, 30 * k + 15]))
        hub.append(M.hull_points([(1.9, y, z) for y in (-0.3, 0.3) for z in (h + 1.2, h + 4.6)] + [(6.6, y, h + 1.2) for y in (-0.3, 0.3)]).rotate([0, 0, 30 * k]))
    for z in (h + 15.0, h + 16.2, h + 17.4):                                     # slip rings
        hub.append(rev_z([(1.0, z - 0.45), (1.4, z - 0.45), (1.85, z), (1.85, z + 0.45), (1.0, z + 0.45)], 40))
    parts.append(union(hub).translate([cx, 0, 0]))
    ex, zc = 10.0, h + 5.0                                                       # engine on its rails
    parts.append(box([ex - 4.4, -11.6, h - 0.01], [ex + 4.6, 11.2, h + 1.0]))
    parts.append(box([ex - 2.4, -8.6, h + 0.9], [ex + 2.4, 0.6, h + 5.4]))
    parts += [M.cylinder(3.0, 1.75, 1.75, 32).translate([ex, y, h + 5.3]) + M.cylinder(0.7, 2.0, 2.0, 32).translate([ex, y, h + 8.2]) for y in (-6.2, -2.0)]
    parts += [M.cylinder(0.9, 0.35, 0.35, 10).translate([ex, y, h + 8.8]) for y in (-6.2, -2.0)]
    cuts += [cut_ring(1.55, 2.4, h + z, h + z + 0.22, 40).translate([ex, y, 0]) for y in (-6.2, -2.0) for z in (5.9, 6.5, 7.1, 7.7)]
    parts.append(blocked_y(0.5, 2.0, 4.0, ex, zc, h + 0.9, 0.6))                 # flywheel, rim and spokes
    cuts.append(along_y((circle((ex, zc), 3.3, 64) - circle((ex, zc), 1.3, 28)) ^ above(zc - 2.6), 1.6, 2.2))
    parts += [along_y(CS.square((0.7, 5.4)).translate((-0.35, -2.7)).rotate(60 * k).translate((ex, zc)) ^ above(zc - 2.6), 1.5, 2.0) for k in range(3)]
    parts.append(blocked_y(1.9, 5.8, 1.0, ex, zc, h + 0.9, 0.9))
    parts.append(blocked_y(5.7, 7.6, 3.2, ex, zc, h + 0.9, 0.6) - along_y((circle((ex, zc), 4, 64) - circle((ex, zc), 2.75, 64)) ^ above(zc - 1.9), 6.35, 6.95))       # sheave
    parts.append(boss_y(ex, 7.6, zc, 0.8, 0.42, 20))
    parts.append(M.hull(union([box([ex + 2.6, 8.9, h + 0.9], [ex + 3.6, 9.9, h + 1.0]), box([ex + 0.6, 9.1, h + 9.6], [ex + 1.3, 9.7, h + 9.7])])) + M.cylinder(1.1, 0.55, 0.5, 14).translate([ex + 0.95, 9.4, h + 9.5]))       # clutch lever
    parts.append(rev_z([(0.0, h + 0.9), (1.5, h + 0.9), (1.5, h + 4.4), (1.1, h + 4.8), (0.5, h + 4.8), (0.5, h + 5.3), (0.0, h + 5.3)], 28).translate([ex + 3.0, -10.0, 0]))                                       # fuel can
    return union(parts) - union(cuts)


TB_Z = 15.0                  # the booth: walls below, the roof's colour above


@solid
def ticket_booth():
    """A six-sided midway ticket booth: panelled sides with scrolls, a window with its counter and bars on three of
    them, the word TICKETS over each, bulbs round the frieze, a ribbed roof with a ball on top."""
    ap = 6.4
    hexa = lambda a: CS([np.array([polar(a / math.cos(math.pi / 6), 60 * k + 30) for k in range(6)])])
    lay = lambda a0, z0, a1, z1: M.hull(union([ext_z(hexa(a0), z0, z0 + 0.01), ext_z(hexa(a1), z1 - 0.01, z1)]))
    parts, cuts = [ext_z(hexa(ap + 0.9), 0.0, 1.2), lay(ap + 0.9, 1.19, ap, 2.0), ext_z(hexa(ap), 1.9, TB_Z + 0.01), lay(ap, TB_Z - 1.0, ap + 1.0, TB_Z)], []
    parts.append(ext_z(hexa(ap + 1.0), TB_Z - 0.01, TB_Z + 0.8))
    roof = smooth([(ap + 1.3, TB_Z + 0.8), (ap - 0.9, TB_Z + 2.4), (ap - 3.2, TB_Z + 4.6), (1.5, TB_Z + 7.2), (0.7, TB_Z + 8.6)], 4)
    parts.append(ext_z(hexa(ap + 1.3), TB_Z + 0.79, TB_Z + 0.95))
    parts += [lay(a, z0, b, z1 + 0.01) for (a, z0), (b, z1) in zip(roof, roof[1:])]
    parts += [M.batch_hull([M.sphere(0.3, 10).translate([*polar(a / math.cos(math.pi / 6), 60 * k + 30), z]) for a, z in seg]) for k in range(6) for seg in zip(roof[1:], roof[2:])]
    parts.append(rev_z([(0.0, TB_Z + 8.0), (0.7, TB_Z + 8.0), (0.7, TB_Z + 9.0), (0.45, TB_Z + 9.4), (1.0, TB_Z + 10.0), (1.2, TB_Z + 10.7), (1.0, TB_Z + 11.4), (0.4, TB_Z + 11.9), (0.0, TB_Z + 12.0)], 28))
    word = text_cs("TICKETS", cap=1.25, font="sans", grow=0.04)
    b = word.bounds()
    word = word.translate((-(b[0] + b[2]) / 2, 11.55))
    for k in range(6):
        f, c = [], []
        f.append(along_x(CS.square((6.5, 1.95)).translate((-3.25, 11.2)), ap - 0.1, ap + 0.2))
        f += [cyl_x(ap - 0.1, ap + 0.42, y, 13.55, 0.3, 12) for y in np.arange(-3.0, 3.1, 0.75)]
        f += [along_x(CS.square((0.5, 9.2)).translate((s * 3.15 - 0.25, 1.95)), ap - 0.1, ap + 0.35) for s in (-1, 1)]
        if k % 2 == 0:
            f.append(along_x(word, ap + 0.15, ap + 0.48))
            win = cs_union([CS.square((4.4, 3.0)).translate((-2.2, 6.5)), circle((0, 9.0), 2.2, 40).scale((1.0, 0.75)).translate((0, 2.4)) ^ above(9.4)])
            c.append(along_x(win, ap - 0.7, ap + 1))
            f.append(along_x(win.offset(0.35, JoinType.Miter) - win, ap - 0.1, ap + 0.35))
            f += [box([ap - 0.75, y - 0.13, 6.45], [ap - 0.35, y + 0.13, 11.3]) for y in (-1.3, -0.45, 0.45, 1.3)]
            f.append(M.hull_points([(x, y, z) for y in (-2.7, 2.7) for x, z in ((ap - 0.1, 4.9), (ap - 0.1, 6.5), (ap + 1.2, 6.2), (ap + 1.2, 6.5))]))
            f.append(along_x(volute(-1.2, 3.5, 0.85, a0=0, sgn=1, w=0.34) + volute(1.2, 3.5, 0.85, a0=180, sgn=-1, w=0.34), ap - 0.1, ap + 0.36))
        else:
            fr = CS.square((5.0, 8.0)).translate((-2.5, 2.7))
            f.append(along_x(fr - fr.offset(-0.4, JoinType.Miter), ap - 0.1, ap + 0.36))
            star = CS([np.array([polar(1.9 if j % 2 == 0 else 0.8, 90 + 36 * j, (0, 7.0)) for j in range(10)])])
            f += [along_x(star, ap - 0.1, ap + 0.4), along_x(circle((0, 7.0), 0.5, 18), ap, ap + 0.48)]
            f += [cyl_x(ap - 0.1, ap + 0.42, *polar(2.1, 90 + 36 * j + 36, (0, 7.0)), 0.24, 10) for j in range(0, 10, 2)]
            f.append(along_x(volute(-1.1, 3.9, 0.7, a0=0, sgn=1, w=0.32) + volute(1.1, 3.9, 0.7, a0=180, sgn=-1, w=0.32), ap - 0.1, ap + 0.36))
        cuts.append(union(c).rotate([0, 0, 60 * k]) if c else M.cube([0.01, 0.01, 0.01]).translate([99, 0, 0]))
        parts.append(union(f).rotate([0, 0, 60 * k]))
    bars = parts
    return union(bars) - (union(cuts) - union([box([ap - 0.75, y - 0.13, 6.45], [ap - 0.35, y + 0.13, 11.3]).rotate([0, 0, 60 * k]) for k in (0, 2, 4) for y in (-1.3, -0.45, 0.45, 1.3)]))


def scene_ferris():
    L = ft(50.0)
    s = F._car(L, "ttx_yellow")
    zd = F.deck()
    _place(s, wheel_panels(), "Cocoa Brown", (FW_H, "Ivory White"), 36.0, zd)
    for x, c in ((74.0, "Red"), (89.5, "Sunflower Yellow"), (105.0, "Marine Blue")):
        _place(s, seat_pair(), "Cocoa Brown", (FW_H, c), x, zd)
    _place(s, wheel_drive(), "Cocoa Brown", (FW_H, "Green"), 130.0, zd)
    _place(s, ticket_booth(), "Red", (TB_Z, "Ivory White"), 156.5, zd, rz=30.0)
    return s


# ================================================================== 3. roller coaster
RC_H = 2.4


@solid
def coaster_train():
    """A three-car roller coaster train on its skid: the lead car's prow with its scrolled nose and lamp, two rows of
    seats to a car with their padded backs, lap bars and grab rails, the flashes down the sides, the wheel trucks
    and couplings under them."""
    h = RC_H
    parts = [_plank_skid(62.0, 16.0, h, plank=2.95)]
    W = 5.4
    parts += [box([-29.8, y - 0.9, h - 0.01], [29.6, y + 0.9, h + 1.4]) for y in (-4.1, 4.1)]                            # the rails they stand on

    def car(lead):
        x0, x1 = -8.9, 8.9
        m, c = [], []
        body = [(x0 + 0.5, 2.6), (x1 - (0.2 if lead else 0.5), 2.6), (x1 + (1.4 if lead else 0.0), 4.4), (x1 + (1.0 if lead else 0.0), 6.2), (x1 - 1.6, 7.6), (x1 - 3.4, 7.8), (x1 - 4.2, 6.6), (1.6, 6.2), (0.4, 7.2), (-0.6, 6.6), (-1.6, 6.2), (x0 + 2.0, 6.4), (x0 + 0.6, 8.2), (x0, 7.6)]
        m.append(along_y(CS([np.array(body)]), -W, W))
        if lead:
            m.append(M.hull(union([box([x1 - 2.4, -W, 3.2], [x1 - 2.3, W, 7.6]), M.sphere(1.7, 32).translate([x1 + 1.5, 0, 5.0])])))
            m += [M.hull(union([M.sphere(0.95, 24).translate([x1 + 2.6, 0, 6.0]), M.sphere(0.95, 24).translate([x1 + 0.9, 0, 6.6])])), cyl_x(x1 + 3.2, x1 + 3.75, 0, 6.0, 0.62, 20)]
        for xs in (-7.6, 0.4):                                                   # two rows: the well, the seat, its back, bar
            c.append(box([xs + 2.9, -W + 0.8, 3.6], [xs + 5.4, W - 0.8, 12]))
            c.append(box([xs + 0.9, -W + 0.8, 5.0], [xs + 3.0, W - 0.8, 12]))
            for y in (-2.4, 2.4):
                m.append(M.hull_points([(x, y + dy, z) for dy in (-1.95, 1.95) for x, z in ((xs + 0.9, 4.9), (xs - 0.1, 8.7), (xs - 0.9, 8.6), (xs - 0.2, 4.9))]))
                m.append(M.hull(union([M.cylinder(0.9, 0.9, 0.7, 20).translate([xs - 0.5, y + dy, 8.4]) for dy in (-0.9, 0.9)])))
            m += [along_y(cs_union([circle((xs + 4.0, 7.7), 0.42, 18)]), -W + 0.2, W - 0.2)]
            m += [M.hull_points([(x, y + dy, z) for dy in (-0.35, 0.35) for x, z in ((xs + 3.0, 6.0), (xs + 4.6, 6.0), (xs + 3.7, 8.0), (xs + 4.35, 8.0))]) for y in (-W + 0.35, 0.0, W - 0.35)]
            m.append(box([xs + 3.4, -0.35, 3.5], [xs + 4.6, 0.35, 6.1]))
        out = union(m[:1]) - union(c)
        m = [out] + m[1:]
        m.append(along_x(poly([(-3.3, -0.9), (3.3, -0.9), (3.3, 0.75), (W - 0.1, 2.75), (-W + 0.1, 2.75), (-3.3, 0.75)]), x0 + 1.0, x1 - 0.7))                                                   # the shipping cradle under it
        for s in (-1, 1):                                                        # flashes, trucks
            f = s * W
            z = [(x0 + 1.2, 4.0), (-2.4, 5.6), (-2.9, 4.6), (2.6, 5.7), (2.0, 4.7), (x1 - 0.8, 6.0), (1.2, 3.5), (1.9, 4.3), (-3.6, 3.3), (-3.0, 4.2)]
            m.append(along_y(poly(z), *sorted((f - s * 0.05, f + s * 0.38))))
            m.append(along_y(CS.square((x1 - x0 - 2.0, 0.42)).translate((x0 + 1.0, 2.75)), *sorted((f - s * 0.05, f + s * 0.35))))
            for x in (x0 + 2.6, x1 - 2.6):
                m.append(box([x - 1.9, min(s * 2.7, s * 4.7), 1.2], [x + 1.9, max(s * 2.7, s * 4.7), 2.7]))
                m += [along_y(cs_union([circle((x + dx, 1.35), 0.95, 24), CS.square((1.4, 0.2)).translate((x + dx - 0.7, 0.4))]) ^ above(0.5), *sorted((s * 3.0, s * 5.1))) for dx in (-1.0, 1.0)]
        return union(m)
    for x, lead in ((19.2, True), (-0.2, False), (-19.6, False)):
        parts.append(car(lead).translate([x, 0, h + 0.85]))
    parts += [box([x - 1.4, -0.8, h - 0.01], [x + 1.4, 0.8, h + 4.6]) for x in (9.5, -9.9)]                               # couplings, blocked up
    return union(parts)


@solid
def track_arcs():
    """Two sections of tubular steel track lying on their sides on a skid, one inside the other: the big spine pipe,
    the two running rails, the ties between them, the bolted end flanges, the shipping braces."""
    h = RC_H
    parts = [_plank_skid(60.0, 28.6, h, plank=3.0)]
    gz0, gz1 = h + 0.9, h + 8.4                                                  # the two rails, one above the other
    for R, half in ((58.0, 28.4), (47.0, 33.0)):
        cy = -R + (12.6 if R > 50 else 1.6)
        arc = lambda r, a, b, w, n=60: CS([np.array([polar(r + w / 2, t, (0, cy)) for t in np.linspace(a, b, n)] + [polar(r - w / 2, t, (0, cy)) for t in np.linspace(b, a, n)])])
        a0, a1 = 90 - half * 0.93, 90 + half * 0.93
        ring = lambda r, z, rad: M.revolve(CS.circle(rad, 24).translate((r, 0.0)), 360).translate([0, cy, z])
        wedge = M.extrude(CS([np.array([(0.0, cy)] + [polar(R + 20, t, (0, cy)) for t in np.linspace(a0, a1, 20)])]), 40)
        tube = lambda r, z, rad: ring(r, z, rad) ^ wedge
        rs = R - 5.4                                                             # spine, inside the curve
        zs = (gz0 + gz1) / 2
        parts += [tube(R, gz0, 0.85), tube(R, gz1, 0.85), tube(rs, zs, 1.7)]
        parts.append(ext_z(arc(R, a0, a1, 1.2), h - 0.01, gz0))
        parts.append(ext_z(arc(rs, a0, a1, 1.7), h - 0.01, zs - 1.1) ^ union([box([-0.9, -99, 0], [0.9, 99, 99]).translate([x, 0, 0]) for x in np.arange(-27.0, 28.0, 4.5)]))
        n = int(round((a1 - a0) / math.degrees(3.4 / R)))
        for k in range(n + 1):                                                   # ties: from the spine out to both rails
            t = a0 + 0.9 + (a1 - a0 - 1.8) * k / n
            tie = along_x(CS([np.array([(-0.42, h - 0.01), (0.42, h - 0.01), (0.42, gz1), (-0.42, gz1)])]), R - 0.45, R + 0.45)
            arm = M.hull_points([(x, w, z) for w in (-0.38, 0.38) for x, z in ((rs, zs - 1.2), (rs, zs + 1.2), (R, gz1 - 0.5), (R, gz1 + 0.3), (R, gz0 - 0.4), (R, gz0 + 0.4), (rs + 0.6, h))]) - M.hull_points([(x, w, z) for w in (-1, 1) for x, z in ((rs + 2.6, zs - 0.9), (rs + 2.6, zs + 0.5), (R - 0.9, zs - 1.9), (R - 0.9, zs + 1.0), (R - 1.9, zs + 1.9))])
            parts.append((tie + arm).rotate([0, 0, t]).translate([0, cy, 0]))
        for t, d in ((a0, 1), (a1, -1)):                                         # end flanges
            fl = [along_y(cs_union([circle((r, z), rad, 28) for r, z, rad in ((R, gz0, 1.25), (R, gz1, 1.25), (rs, zs, 2.3))] + [poly([(R - 1.0, h - 0.01), (R + 1.0, h - 0.01), (R + 1.0, gz1), (R - 1.0, gz1)]), poly([(rs - 1.4, h - 0.01), (rs + 1.4, h - 0.01), (rs + 1.6, zs), (rs - 1.6, zs)])]) ^ poly([(-99, h - 0.01), (99, h - 0.01), (99, 99), (-99, 99)]), -0.45, 0.45)]
            parts.append(union(fl).rotate([0, 0, t]).translate([0, cy, 0]))
    return union(parts)


@solid
def lift_drive():
    """The lift hill's drive on its skid: the motor and gearbox, the big chain sprocket with the chain over it, a coil
    of lift chain, the anti-rollback ratchet, a box of brake fins."""
    h = RC_H
    parts, cuts = [_plank_skid(33.0, 22.0, h, plank=2.95)], []
    z = h + 6.4
    parts.append(box([-15.4, -9.8, h - 0.01], [6.4, 1.2, h + 0.9]))
    parts.append(blocked(-15.0, -5.6, 3.4, -4.4, h + 4.8, h + 0.8, 0.7))         # motor
    cuts += [along_x((circle((-4.4, h + 4.8), 4.2, 64) - circle((-4.4, h + 4.8), 3.1, 64)) ^ above(h + 2.9), x, x + 0.32) for x in np.arange(-13.6, -6.8, 0.78)]
    parts.append(box([-12.2, -5.8, h + 7.4], [-8.4, -3.0, h + 9.4]))
    parts += [blocked(-15.6, -14.4, 3.7, -4.4, h + 4.8, h + 0.8, 0.7), blocked(-5.8, -4.0, 1.6, -4.4, h + 4.8, h + 0.8, 0.9)]
    parts.append(M.hull(union([box([-4.2, -8.4, h + 0.8], [2.6, -0.4, h + 0.9]), box([-4.2, -8.4, h + 7.4], [2.6, -0.4, h + 7.5]), box([-3.4, -7.6, h + 8.4], [1.8, -1.2, h + 8.5])])))                        # gearbox
    parts += [bolt_z(x, y, h + 8.5, 0.28, 0.35) for x in (-2.8, 1.2) for y in (-7.0, -1.8)] + [bolt_y(x, -8.4, zz, -1, 0.24) for x in (-3.4, -0.8, 1.8) for zz in (h + 2.0, h + 6.4)]
    parts.append(boss_y(-0.8, -8.4, h + 4.4, 1.6, -0.44, 32))
    r = 6.0                                                                      # sprocket, on its own pedestal, the chain round the top
    ys0, ys1 = 2.6, 4.4
    xs = -1.0
    zc = h + 7.2
    sp = cs_union([gear_cs(r, 20, 0.8).translate((xs, zc)) ^ above(zc - 0.4), circle((xs, zc), r - 0.9, 80), poly([(xs - 3.2, h - 0.01), (xs + 3.2, h - 0.01), (xs + 5.1 / S2, zc - 5.1 / S2), (xs - 5.1 / S2, zc - 5.1 / S2)])])
    parts.append(along_y(sp, ys0, ys1))
    for k in range(5):
        pts = [polar(4.1, a, (xs, zc)) for a in np.linspace(72 * k + 26, 72 * k + 82, 7)] + [polar(1.7, a, (xs, zc)) for a in np.linspace(72 * k + 72, 72 * k + 36, 4)]
        cuts.append(along_y(CS([np.array(pts)]), ys1 - 0.5, ys1 + 1))
    parts += [along_y(CS.hull(cs_union([circle(polar(r - 0.1, a - 6, (xs, zc)), 0.62, 14), circle(polar(r - 0.1, a + 6, (xs, zc)), 0.62, 14)])), *((2.35, 4.65) if j % 2 else (2.75, 4.25))) for j, a in enumerate(np.arange(28.0, 153.0, 15.5))]
    parts += [boss_y(xs, ys1, zc, 1.1, 0.44, 24), blocked_y(-0.5, 2.7, 1.2, xs, zc, h - 0.01, 0.9)]
    cx, cy = 11.6, -4.6                                                          # a coil of lift chain
    for j in range(4):
        z0 = h - 0.01 + 1.12 * j
        for rr in (2.2, 3.6):
            n = int(round(2 * math.pi * rr / 1.9))
            parts += [(box([rr - 0.42, -0.72, z0], [rr + 0.42, 0.72, z0 + 1.13])).rotate([0, 0, 360.0 * k / n + 11 * j]).translate([cx, cy, 0]) for k in range(n)]
            parts.append(rev_z([(rr - 0.26, z0 + 0.1), (rr + 0.26, z0 + 0.1), (rr + 0.26, z0 + 1.05), (rr - 0.26, z0 + 1.05)], 56).translate([cx, cy, 0]) if j else rev_z([(rr - 0.26, z0), (rr + 0.26, z0), (rr + 0.26, z0 + 1.05), (rr - 0.26, z0 + 1.05)], 56).translate([cx, cy, 0]))
    parts.append(box([7.2, 2.6, h - 0.01], [15.6, 9.8, h + 3.8]) - box([7.7, 3.1, h + 1.0], [15.1, 9.3, h + 9]))         # brake fins in their box
    parts += [box([8.3 + 1.15 * k, 3.5, h + 0.9], [8.75 + 1.15 * k, 8.9, h + 5.2]) for k in range(6)]
    cuts += [box([7.0, y, zz], [15.8, y + 0.3, zz + 0.18]) for y in (2.45, 9.65) for zz in (h + 1.3, h + 2.5)]
    parts.append(along_y(CS([np.array([(-14.6, h - 0.01), (-7.0, h - 0.01), (-7.0, h + 2.0)] + [(-7.0 - 0.95 * k + d, h + 2.0 + e) for k in range(8) for d, e in ((0.0, 0.0), (0.0, 0.9), (-0.9, 0.0))] + [(-14.6, h + 2.0)])]), 4.4, 6.4))      # ratchet bar
    return union(parts) - union(cuts)


def scene_coaster():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, coaster_train(), "Cocoa Brown", (RC_H, "Red"), 36.0, zd)
    _place(s, track_arcs(), "Cocoa Brown", (RC_H, "Cyan"), 100.0, zd)
    _place(s, lift_drive(), "Cocoa Brown", (RC_H, "Titan Gray"), 150.0, zd)
    return s


SCENES = {"carousel": scene_carousel, "ferris": scene_ferris, "coaster": scene_coaster}
