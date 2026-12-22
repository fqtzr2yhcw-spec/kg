"""Flatcar loads: the trades batch, continued (LOADS_TRADES.md): Main Street. Made for the 0.2 mm nozzle at
0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no founder's, maker's or paper's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, cut_ring, gear_cs, polar
from .flatloads5c import bolt_circle
from .flatloads6b import blocked
from .flatloads7 import above, blocked_y, smooth
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


def bar(a, b, w):
    """A flat stroke from a to b, w wide (a section)."""
    a, b = np.array(a, float), np.array(b, float)
    n = (b - a) / np.linalg.norm(b - a)
    p = np.array([-n[1], n[0]]) * w / 2
    return poly([tuple(a + p), tuple(a - p), tuple(b - p), tuple(b + p)])


def spin(cs, deg, about):
    """A section turned about a point."""
    return cs.translate((-about[0], -about[1])).rotate(deg).translate(tuple(about))


# ================================================================== 6. church bells and tower clock
CB_H = 2.4


def _bell(R, h, frieze=True):
    """A bell standing mouth down at z = h: soundbow, waist, shoulder and head, its mouldings, a frieze of arches
    round the shoulder, the canons it hangs by."""
    k = R / 10.0
    prof = smooth([(9.7, 0.0), (10.0, 0.6), (9.4, 1.7), (8.3, 3.4), (7.3, 5.6), (6.6, 8.2), (6.2, 10.8), (5.9, 12.6), (5.1, 13.7), (3.4, 14.4)], 6)
    m = [rev_z([(0.0, h - 0.01)] + [(r * k, h + z * k) for r, z in prof] + [(0.0, h + 14.6 * k)], 160)]
    rr = lambda z: float(np.interp(z, [q[1] for q in prof], [q[0] for q in prof]))
    for z in (2.3, 2.9, 9.2, 12.2):                                              # mouldings
        m.append(rev_z([(rr(z) * k - 0.5, h + z * k - 0.2), (rr(z) * k, h + z * k - 0.2), (rr(z) * k + 0.2, h + z * k), (rr(z) * k + 0.2, h + z * k + 0.18), (rr(z) * k - 0.5, h + z * k + 0.3)], 144))
    if frieze:
        n = int(round(2 * math.pi * 6.3 * k / 1.25))
        zf = h + 10.1 * k
        for j in range(n):
            a = 360.0 * j / n
            arch = (circle((0, 0), 0.5, 20) - circle((0, 0), 0.27, 16)) ^ above(0.0)
            leaf = cs_union([arch.translate((0, 0.55 * k)), CS.square((0.2, 0.9 * k)).translate((-0.1, -0.3 * k))])
            m.append(along_x(leaf, rr(10.6) * k - 0.3, rr(10.2) * k + 0.17).translate([0, 0, zf]).rotate([0, 0, a]))
    zc = h + 14.4 * k                                                            # canons: three crossing loops
    for a in (0, 60, 120):
        w, t = 2.6 * k, 0.55 * k
        loop = cs_union([circle((0, zc + 1.5 * k), w, 48) ^ above(zc + 1.5 * k), CS.square((2 * w, 1.7 * k)).translate((-w, zc - 0.2 * k))])
        hole = cs_union([circle((s * 1.45 * k, zc + 1.5 * k), 0.62 * k, 24) for s in (-1, 1)] + [CS.square((1.24 * k, 1.4 * k)).translate((s * 1.45 * k - 0.62 * k, zc + 0.15 * k)) for s in (-1, 1)])
        m.append(along_y(loop - hole, -t, t).rotate([0, 0, a]))
    return union(m)


@solid
def tenor_bell():
    """The tenor bell, five feet and more across the mouth, standing mouth down on its skid with four chocks."""
    h = CB_H
    parts = [_plank_skid(24.0, 24.0, h, plank=3.0), _bell(10.3, h)]
    for a in (45, 135, 225, 315):                                                # chocks bolted round the lip
        parts.append(M.hull_points([(x, y, z) for y in (-1.3, 1.3) for x, z in ((9.9, h - 0.01), (12.6, h - 0.01), (12.6, h + 0.6), (10.2, h + 1.1), (9.9, h + 1.1))]).rotate([0, 0, a]))
        parts.append(bolt_z(*polar(11.7, a), h + 0.75, 0.3, 0.35))
    return union(parts)


@solid
def peal_pallet():
    """Four more bells of the peal on one skid, each smaller than the last."""
    h = CB_H
    parts = [_plank_skid(25.4, 25.4, h, plank=2.85)]
    for R, x, y in ((6.3, -5.9, -5.9), (5.5, 6.5, -6.4), (4.9, -6.8, 6.8), (4.3, 5.0, 6.0)):
        parts.append(_bell(R, h).rotate([0, 0, 17 * R]).translate([x, y, 0]))
    return union(parts)


@solid
def bell_iron():
    """The ironwork the tenor swings in, on a skid: the rope wheel lying flat with its spokes and grooved rim, the
    two A stands with their bearings, the curved yoke and the clapper."""
    h = CB_H
    parts, cuts = [_plank_skid(27.0, 25.4, h, plank=3.0)], []
    cx, cy, R = -2.6, -2.8, 9.5
    wh = [rev_z([(8.3, h - 0.01), (R, h - 0.01), (R, h + 0.4), (R - 0.55, h + 0.95), (R, h + 1.5), (R, h + 1.9), (8.3, h + 1.9)], 160)]
    wh.append(rev_z([(0.0, h - 0.01), (1.8, h - 0.01), (1.8, h + 2.4), (1.0, h + 2.4), (1.0, h + 1.2), (0.0, h + 1.2)], 48))
    for k in range(6):                                                           # curved spokes, a rib on each
        pts = [polar(1.3 + 7.4 * t, 60 * k + 26 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 9)]
        wh.append(ext_z(cs_union([CS.hull(cs_union([circle(a, 0.5, 14), circle(b, 0.5, 14)])) for a, b in zip(pts, pts[1:])]), h - 0.01, h + 0.9))
        wh.append(ext_z(cs_union([CS.hull(cs_union([circle(a, 0.2, 10), circle(b, 0.2, 10)])) for a, b in zip(pts, pts[1:])]), h + 0.8, h + 1.5))
    wh += bolt_circle(0, 0, h + 1.9, 8.9, 18, 0.2, 0.25)
    parts.append(union(wh).translate([cx, cy, 0]))
    H = 13.0
    for y in (8.0, 11.0):                                                        # A stands, bearing blocks on top
        a = poly([(-7.0, h - 0.01), (7.0, h - 0.01), (7.0, h + 0.9), (2.0, h + H - 1.0), (2.0, h + H), (-2.0, h + H), (-2.0, h + H - 1.0), (-7.0, h + 0.9)])
        o = cs_union([poly([(-4.7, h + 1.2), (4.7, h + 1.2), (2.35, h + 5.4), (-2.35, h + 5.4)]), poly([(-1.75, h + 6.7), (1.75, h + 6.7), (0.9, h + 9.1), (0.0, h + 10.0), (-0.9, h + 9.1)])])
        st = along_y(a, y - 0.95, y + 0.95) - along_y(o, y - 2, y + 2)
        rim = along_y(a - a.offset(-0.55), y - 1.2, y + 1.2) - along_y(o, y - 2, y + 2)
        parts += [st, rim ^ box([-99, -99, h - 0.01], [99, 99, h + H + 0.01])]
        parts.append(along_y(cs_union([circle((0, h + H + 0.6), 1.5, 40), CS.square((3.0, 0.7)).translate((-1.5, h + H - 0.05))]) - circle((0, h + H + 0.6), 0.55, 20), y - 1.2, y + 1.2))
        parts += [bolt_z(sx * 1.72, y, h + H, 0.26, 0.5) for sx in (-1, 1)] + [bolt_z(sx * 6.2, y, h + 0.9, 0.3, 0.35) for sx in (-1, 1)]
    yk = [box([8.8, -10.6, h - 0.01], [12.6, 6.2, h + 1.0]), M.hull(union([box([8.9, -7.4, h + 0.9], [12.5, 3.0, h + 1.0]), box([9.7, -4.8, h + 3.3], [11.7, 0.4, h + 3.4])]))]          # yoke, its gudgeons
    yk += [blocked_y(-12.2, -10.4, 0.8, 10.7, h + 0.85, h - 0.01, 0.9), blocked_y(6.0, 7.0, 0.8, 10.7, h + 0.85, h - 0.01, 0.9)]
    yk += [bolt_z(10.7, y, h + 3.4, 0.4, 0.6) for y in (-4.0, -2.2, -0.4)]
    parts += yk
    parts.append(M.sphere(1.5, 40).translate([-10.2, 8.6, h + 1.06]) ^ box([-99, -99, h - 0.01], [99, 99, 99]))
    parts.append(along_y(cs_union([circle((-10.2, h + 0.55), 0.5, 20), CS.square((1.0, 0.56)).translate((-10.7, h - 0.01))]), 1.6, 12.0) ^ box([-99, 7.2, 0], [99, 99, 99]))
    return union(parts) - union(cuts)


@solid
def clock_movement():
    """A flat-bed tower clock movement on its skid: the iron bed on its four legs, the going train and the strike
    train (rope drums, great wheels, second wheels with their pinions), the fly on top, the setting dial, and the
    pendulum with its bob lying alongside."""
    h = CB_H
    parts, cuts = [_plank_skid(27.0, 20.0, h, plank=3.0)], []
    zb = h + 5.6
    yc = 1.8
    bed = box([-11.6, yc - 5.4, h - 0.01], [11.6, yc + 5.4, zb])                 # bed, arched between its legs
    under = [along_y(poly([(xa, h - 1), (xa, zb - 3.4), (xa + 2.2, zb - 1.2), (xb - 2.2, zb - 1.2), (xb, zb - 3.4), (xb, h - 1)]), yc - 9, yc + 9) for xa, xb in ((-10.2, -1.0), (1.0, 10.2))]
    core = box([-10.9, yc - 2.0, h - 0.01], [10.9, yc + 2.0, zb - 0.5])
    parts += [bed - union(under), core]
    parts.append(M.hull(union([box([-11.6, yc - 5.4, zb - 0.6], [11.6, yc + 5.4, zb - 0.5]), box([-11.95, yc - 5.75, zb - 0.2], [11.95, yc + 5.75, zb + 0.4])])))
    zt = zb + 0.4
    for x0, r1 in ((-5.9, 4.4), (5.6, 4.4)):                                     # the two trains
        z = zt + 5.0
        parts.append(blocked_y(yc - 2.6, yc + 2.6, 2.7, x0, z, zt - 0.01, 0.62))                                      # rope drum
        for y in np.arange(yc - 2.2, yc + 2.3, 0.55):
            cuts.append(along_y((circle((x0, z), 3.4, 64) - circle((x0, z), 2.52, 64)) ^ above(z - 1.0), y - 0.09, y + 0.09))
        for sy, r, dx in ((-1, r1, 0.0), (1, 3.4, 0.0)):                         # great wheels, spokes sunk between
            y0, y1 = sorted((yc + sy * 2.6, yc + sy * 3.5))
            wheel = cs_union([gear_cs(r, 40, 0.35).translate((x0, z)) ^ above(z - 1.2), circle((x0, z), r - 0.36, 96), poly([(x0 - r * 0.62, zt - 0.01), (x0 + r * 0.62, zt - 0.01), (x0 + r * 0.66, z - r * 0.66), (x0 - r * 0.66, z - r * 0.66)])])
            parts.append(along_y(wheel, y0, y1))
            f = yc + sy * 3.5
            for k in range(5):
                pts = [polar(r - 0.95, a, (x0, z)) for a in np.linspace(72 * k + 8, 72 * k + 64, 7)] + [polar(1.15, a, (x0, z)) for a in np.linspace(72 * k + 56, 72 * k + 16, 4)]
                cuts.append(along_y(poly(pts), *sorted((f - sy * 0.45, f + sy))))
            for sx in (-1, 1):                                                   # A frames carrying the arbors
                parts.append(along_y(poly([(x0 + sx * 1.0, z + 0.9), (x0 - sx * 0.6, z + 0.9), (x0 - sx * 0.6, z - 0.6), (x0 + sx * 3.4, zt - 0.01), (x0 + sx * 4.6, zt - 0.01), (x0 + sx * 1.2, z - 0.2)]), *sorted((f - sy * 0.02, f + sy * 0.75))))
            parts += [boss_y(x0, f + sy * 0.73, z, 0.75, sy * 0.44, 24)]
        x2, z2 = x0 + (3.9 if x0 < 0 else -3.9), z + 3.6                          # second wheel and pinion, on their cocks
        parts.append(along_y(cs_union([circle((x2, z2), 1.95, 48), poly([(x2 - 1.0, zt - 0.01), (x2 + 1.0, zt - 0.01), (x2 + 1.95 / S2, z2 - 1.95 / S2), (x2 - 1.95 / S2, z2 - 1.95 / S2)])]), yc - 2.3, yc - 1.7))
        parts.append(along_y(cs_union([gear_cs(2.3, 24, 0.3).translate((x2, z2)) ^ above(z2 - 0.8), circle((x2, z2), 1.95, 48), poly([(x2 - 1.0, zt - 0.01), (x2 + 1.0, zt - 0.01), (x2 + 1.95 / S2, z2 - 1.95 / S2), (x2 - 1.95 / S2, z2 - 1.95 / S2)])]), yc - 1.0, yc + 0.2))
        parts.append(along_y(cs_union([circle((x2, z2), 0.8, 24), CS.square((1.6, z2 - zt)).translate((x2 - 0.8, zt - 0.01))]), yc - 2.4, yc + 2.4))
    post = [rev_z([(0.0, zt - 0.01), (1.2, zt - 0.01), (0.9, zt + 1.0), (0.9, zt + 9.6), (1.2, zt + 9.9), (1.2, zt + 10.5), (0.0, zt + 10.5)], 28), box([-0.35, -2.9, zt + 10.4], [0.35, 2.9, zt + 13.2])]     # the fly
    fly = post[1] - box([-1, -1.2, zt + 11.2], [1, -0.5, zt + 12.6]) - box([-1, 0.5, zt + 11.2], [1, 1.2, zt + 12.6])
    fly = fly - union([M.hull_points([(x, s * 2.91, z) for x in (-1, 1) for z in (zt + 10.3, zt + 12.7)] + [(x, s * 0.9, zt + 10.3) for x in (-1, 1)]) for s in (-1, 1)])
    parts += [union([post[0], fly]).translate([0, yc, 0])]
    zd, yd = zt + 3.1, yc - 4.6                                                  # setting dial on its bracket
    parts.append(along_y(cs_union([circle((0, zd), 1.9, 48), CS.square((2.6, zd - zt)).translate((-1.3, zt - 0.01))]), yd - 0.3, yd + 0.9))
    parts.append(boss_y(0, yd - 0.29, zd, 1.7, -0.3, 40) - along_y(circle((0, zd), 1.4, 40), yd - 0.7, yd - 0.42))
    parts += [along_y(spin(CS.square((0.16, 0.35)).translate((-0.08, zd + 0.95)), 30 * k, (0, zd)), yd - 0.62, yd - 0.4) for k in range(12)]
    parts.append(along_y(cs_union([bar((0, zd), polar(0.9, 150, (0, zd)), 0.26), bar((0, zd), polar(1.2, 60, (0, zd)), 0.2)]), yd - 0.75, yd - 0.4))
    y = -7.6                                                                     # pendulum: rod, bob, rating nut
    parts.append(along_x(cs_union([circle((y, h + 0.55), 0.5, 20), CS.square((1.0, 0.56)).translate((y - 0.5, h - 0.01))]), -12.4, 12.0))
    parts.append(rev_z([(0.0, h - 0.01), (1.8, h - 0.01), (2.35, h + 0.55), (2.35, h + 0.9), (1.6, h + 1.5), (0.0, h + 1.7)], 48).translate([8.0, y, 0]))
    parts += [box([-12.6, y - 0.9, h - 0.01], [-11.4, y + 0.9, h + 0.9]), box([11.2, y - 0.7, h - 0.01], [12.0, y + 0.7, h + 1.2])]
    return union(parts) - union(cuts)


CD_R = 8.7                   # tower dials: 5 ft across
CD_Z = 1.2                   # white below, the black work above


@solid
def clock_dial():
    """A tower clock dial lying on its back: the rim, minute track, roman numerals and the hands at ten past ten,
    raised on the white face so they print black."""
    parts = [M.cylinder(CD_Z, CD_R, CD_R, 144)]
    ink = [circle((0, 0), CD_R, 144) - circle((0, 0), CD_R - 0.5, 144), circle((0, 0), 7.55, 144) - circle((0, 0), 7.3, 144), circle((0, 0), 4.55, 120) - circle((0, 0), 4.35, 120)]
    ink += [CS.square((0.34 if k % 5 == 0 else 0.2, 0.75)).translate((-0.17 if k % 5 == 0 else -0.1, 7.45)).rotate(6 * k) for k in range(60)]
    H, w = 1.95, 0.34

    def numeral(t):
        x, out = 0.0, []
        for ch in t:
            if ch == "I":
                out.append(bar((x + 0.17, 0), (x + 0.17, H), w)); x += 0.62
            elif ch == "V":
                out += [bar((x + 0.12, H), (x + 0.66, 0), w), bar((x + 1.2, H), (x + 0.66, 0), w * 0.75)]; x += 1.56
            else:
                out += [bar((x + 0.1, H), (x + 1.2, 0), w), bar((x + 1.2, H), (x + 0.1, 0), w * 0.75)]; x += 1.58
        width = x - 0.28
        return cs_union(out + [CS.square((width + 0.2, 0.2)).translate((-0.1, z)) for z in (-0.1, H - 0.1)]).translate((-width / 2, 4.95))
    for k, t in enumerate(("XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI")):
        ink.append(numeral(t).rotate(-30 * k))
    parts.append(ext_z(cs_union(ink), CD_Z - 0.02, CD_Z + 0.5))

    def hand(L, w0, w1, ring):
        c = [poly([(-w0 / 2, -1.6), (w0 / 2, -1.6), (w1 / 2, L), (0, L + 0.7), (-w1 / 2, L)]), circle((0, ring), 0.85, 32) - circle((0, ring), 0.42, 24), circle((0, -1.7), 0.55, 24)]
        return cs_union(c)
    parts.append(ext_z(hand(3.7, 0.7, 0.45, 2.9).rotate(-305), CD_Z - 0.02, CD_Z + 0.9))
    parts.append(ext_z(hand(6.4, 0.6, 0.35, 4.6).rotate(-60), CD_Z - 0.02, CD_Z + 1.2))
    parts.append(M.cylinder(1.6, 0.85, 0.75, 28).translate([0, 0, CD_Z - 0.02]))
    return union(parts)


CR_TILT, CR_YB = 16.0, 6.8


@solid
def dial_rack():
    """The timber rack the four dials travel in, two leaning each side: the skid, the braced uprights with rails
    between them, the ledges with a stop outside every dial."""
    t = math.tan(math.radians(CR_TILT))
    zf, zt = CB_H + 0.8, 18.4
    side = lambda z: CR_YB - (z - zf) * t
    L = 37.0
    parts, cuts = [_plank_skid(L, 22.0, CB_H, plank=2.85)], []
    parts.append(box([-L / 2 + 0.4, -CR_YB - 3.0, CB_H - 0.01], [L / 2 - 0.4, CR_YB + 3.0, zf]))
    parts.append(along_x(poly([(-side(CB_H), CB_H), (side(CB_H), CB_H), (side(zt), zt), (-side(zt), zt)]), -L / 2 + 0.6, L / 2 - 0.6))
    for s in (-1, 1):
        for x0, x1 in ((-17.2, -1.0), (1.0, 17.2)):                              # the rails, sunk between the uprights
            for za, zb in ((zf + 5.6, zf + 7.8), (zf + 10.6, zf + 13.0)):
                for xa, xb in ((x0, x0 + 2.6), (x1 - 2.6, x1)):
                    cuts.append(M.hull_points([(x, s * (side(z) + dy), z) for x in (xa, xb) for z in (za, zb) for dy in (-0.45, 0.6)]))
        y0, y1 = sorted((s * (CR_YB + 1.75), s * (CR_YB + 2.9)))
        parts.append(box([-L / 2 + 0.5, y0, zf - 0.01], [L / 2 - 0.5, y1, zf + 1.0]))                                 # the lip
        parts += [box([x - 0.45, min(s * (CR_YB - 0.9), y0), zf - 0.01], [x + 0.45, max(s * (CR_YB - 0.9), y1), zf + 1.6]) for x in (-17.75, 0.0, 17.75)]
        parts += [bolt_z(x, s * (CR_YB + 2.35), zf + 1.0, 0.25, 0.3) for x in (-13.0, -4.8, 4.8, 13.0)]
    return union(parts) - union(cuts)


def dials_loaded():
    """The rack with its four dials, as {colour: [solids]} about the origin."""
    out = {"Cocoa Brown": [dial_rack()]}
    d = clock_dial()
    hi, lo = d.split_by_plane((0.0, 0.0, 1.0), CD_Z + 1e-3)
    for x, side in ((-8.85, -1), (8.85, -1), (-8.85, 1), (8.85, 1)):
        for c, p in (("White", lo), ("Black", hi)):
            p = p.translate([0, CD_R, 0]).rotate([90 - CR_TILT, 0, 0]).translate([x, -CR_YB, CB_H + 0.8])
            out.setdefault(c, []).append(p if side < 0 else p.rotate([0, 0, 180]))
    return out


def scene_bells():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    br = "Bronze"
    _place(s, tenor_bell(), "Cocoa Brown", (CB_H, br), 21.0, zd)
    _place(s, peal_pallet(), "Cocoa Brown", (CB_H, br), 49.5, zd)
    _place(s, bell_iron(), "Cocoa Brown", (CB_H, "Black"), 79.5, zd)
    _place(s, clock_movement(), "Cocoa Brown", (CB_H, "Mistletoe Green"), 110.0, zd)
    for c, ms in dials_loaded().items():
        for m in ms:
            F._put(s, c, m.translate([146.5, 0, zd]))
    return s


# ================================================================== 7. newspaper press
NP_H = 2.4


@solid
def press_unit():
    """One unit of a web newspaper press on its skid: the two towers of cylinders between their side frames with the
    gears, bearing caps and handwheels outside, the inking rollers and fountains on top, a roll of newsprint in its
    stand at one end, the folder with its former and the papers coming off the delivery at the other, a gallery and
    steps along each side."""
    h = NP_H
    parts, cuts = [_plank_skid(56.0, 25.4, h, plank=2.95)], []
    zt = h + 21.0
    yi, yo = 7.4, 9.0                                                            # inside and outside of the side frames
    frame = cs_union([CS.square((38.0, 6.6)).translate((-17.0, h - 0.01)),
                      poly([(-14.6, h + 6.5), (-13.6, zt - 1.6), (-12.2, zt), (-3.4, zt), (-2.0, zt - 1.6), (-1.0, h + 6.5)]),
                      poly([(1.4, h + 6.5), (2.4, zt - 1.6), (3.8, zt), (12.6, zt), (14.0, zt - 1.6), (15.0, h + 6.5)])])
    arch = [poly([(x - 2.6, h + 1.2), (x + 2.6, h + 1.2), (x + 2.6, h + 3.0), (x + 0.6, h + 5.0), (x - 0.6, h + 5.0), (x - 2.6, h + 3.0)]) for x in (-12.6, -5.2, 2.2, 9.6)]
    for s in (-1, 1):
        a, b = sorted((s * yi, s * yo))
        f = along_y(frame, a, b)
        c = [along_y(q, *sorted((s * (yo - 0.6), s * (yo + 1)))) for q in arch]
        parts.append(f - union(c))
        o = lambda p, q: sorted((s * (yo + p), s * (yo + q)))
        for x0 in (-7.8, 8.2):                                                   # the gear train and bearings of each tower
            for (dx, z, r, n) in ((-2.4, h + 9.4, 2.45, 26), (2.4, h + 9.4, 2.45, 26), (-2.4, h + 14.5, 2.45, 26), (2.4, h + 14.5, 2.45, 26)):
                parts.append(along_y(gear_cs(r, n, 0.32).translate((x0 + dx, z)), *o(-0.05, 0.42)))
                cuts.append(along_y(circle((x0 + dx, z), r - 0.75, 48) - circle((x0 + dx, z), 0.95, 28), *o(0.22, 0.6)))
                parts.append(boss_y(x0 + dx, s * (yo + 0.4), z, 0.55, s * 0.4, 18))
            for dx in (-2.9, 0.0, 2.9):                                          # ink roller bearings, thumb wheels
                parts += [boss_y(x0 + dx, s * yo, zt - 2.0, 0.8, s * 0.42, 24), boss_y(x0 + dx, s * (yo + 0.4), zt - 2.0, 0.35, s * 0.42, 14)]
        parts += [bolt_y(x, s * yo, h + 6.0, s, 0.22) for x in np.arange(-16.0, 21.0, 2.45)]
    parts.append(box([-16.2, -yi - 0.02, h - 0.01], [21.0, yi + 0.02, h + 5.2])) # the bed between them
    for x0 in (-7.8, 8.2):                                                       # cylinders: plates and blankets, seen through the gaps
        body = [CS.square((5.6, zt - 3.0 - h)).translate((x0 - 2.8, h - 0.01))]
        body += [circle((x0 + dx, z), 2.4, 72) for dx in (-2.4, 2.4) for z in (h + 9.4, h + 14.5)]
        body += [poly([(x0 - 4.8, h + 9.4), (x0 - 2.4, h + 5.0), (x0 + 2.4, h + 5.0), (x0 + 4.8, h + 9.4)]), poly([(x0 - 4.75, h + 14.4), (x0 - 2.8, h + 11.6), (x0 + 2.8, h + 11.6), (x0 + 4.75, h + 14.4)])]
        body += [poly([(x0 - 4.4, zt - 1.6), (x0 - 2.6, zt - 4.2), (x0 + 2.6, zt - 4.2), (x0 + 4.4, zt - 1.6)])]
        parts.append(along_y(cs_union(body), -yi - 0.02, yi + 0.02))
        for dx in (-2.9, 0.0, 2.9):                                              # form rollers along the top
            parts.append(along_y(cs_union([circle((x0 + dx, zt - 1.1), 1.35, 48), CS.square((2.2, 1.4)).translate((x0 + dx - 1.1, zt - 2.4))]), -yi - 0.02, yi + 0.02))
        for dx in (-1.45, 1.45):
            parts.append(along_y(cs_union([circle((x0 + dx, zt + 0.25), 0.85, 32), CS.square((1.4, 2.6)).translate((x0 + dx - 0.7, zt - 2.4))]), -yi - 0.02, yi + 0.02))
        for y in np.arange(-5.6, 5.7, 2.8):                                      # page plates' edges round the cylinders
            cuts.append(along_y(cs_union([circle((x0 + dx, z), 2.55, 48) - circle((x0 + dx, z), 2.28, 48) for dx in (-2.4, 2.4) for z in (h + 9.4, h + 14.5)]) - CS.square((5.4, 40)).translate((x0 - 2.7, 0)), y - 0.09, y + 0.09))
        foun = along_y(poly([(x0 - 1.0, zt + 0.6), (x0 + 1.0, zt + 0.6), (x0 + 1.9, zt + 1.5), (x0 + 1.9, zt + 2.6), (x0 - 1.9, zt + 2.6), (x0 - 1.9, zt + 1.5)]), -yi + 0.4, yi - 0.4)       # ink fountain
        parts.append(foun)
        cuts.append(box([x0 - 1.4, -yi + 0.9, zt + 1.6], [x0 + 1.4, yi - 0.9, zt + 3]))
        parts += [M.cylinder(0.55, 0.28, 0.28, 10).translate([x0 + 1.65, y, zt + 2.55]) for y in np.arange(-6.2, 6.3, 1.55)]
    for s in (-1, 1):                                                            # galleries on brackets, a kick rail, steps
        a, b = sorted((s * (yo - 0.1), s * 12.6))
        zg = h + 6.4
        parts.append(along_x(poly([(s * (yo - 0.1), zg - 3.6), (s * 12.6, zg - 0.2), (s * 12.6, zg + 0.5), (s * (yo - 0.1), zg + 0.5)]), -14.6, 14.8))
        cuts += [box([x, a - 1 if s < 0 else yo, h], [x + 2.6, b if s < 0 else b + 1, zg - 0.35]) for x in np.arange(-13.7, 13.0, 3.45)]
        cuts += [box([x - 0.08, s * 10.95 - 1.5, zg + 0.3], [x + 0.08, s * 10.95 + 1.5, zg + 0.6]) for x in np.arange(-14.0, 14.6, 0.8)]
        parts.append(box([-14.6, min(s * 12.6, s * 12.2), zg + 0.4], [14.8, max(s * 12.6, s * 12.2), zg + 1.2]))
        parts += [box([14.7 + 1.3 * k, a, h - 0.01], [14.8 + 1.3 * (k + 1), b, zg + 0.5 - 1.7 * (k + 1)]) for k in range(3)]
    zr, r = h + 6.3, 5.4                                                         # newsprint in its stand
    xr = -21.6
    parts.append(blocked_y(-6.6, 6.6, r, xr, zr, h - 0.01))
    for s in (-1, 1):
        parts.append(along_y(poly([(xr - 4.0, h - 0.01), (xr + 4.8, h - 0.01), (xr + 1.3, zr + 1.2), (xr - 1.3, zr + 1.2)]), *sorted((s * 6.95, s * 8.2))))
        parts += [boss_y(xr, s * 8.19, zr, 1.1, s * 0.44, 28), along_y(circle((xr, zr), 1.0, 24), *sorted((s * 6.5, s * 7.0)))]
        cuts.append(along_y(sum([circle((xr, zr), q, 96) - circle((xr, zr), q - 0.1, 96) for q in (3.1, 3.9, 4.7)], CS()), *sorted((s * 6.45, s * 6.7))))
    parts.append(M.hull(union([box([-17.8, -6.4, h + 8.0], [-13.4, 6.4, h + 8.1]), box([-15.6, -6.4, h + 11.2], [-13.4, 6.4, h + 11.3])])) + box([-17.8, -6.4, h - 0.01], [-13.4, 6.4, h + 8.05]))        # infeed housing
    xf = 21.0                                                                    # folder: former over the jaws, delivery with papers
    parts.append(box([14.6, -yi, h - 0.01], [xf, yi, h + 7.6]))
    parts.append(M.hull_points([(14.4, -6.6, h + 17.0), (14.4, 6.6, h + 17.0), (16.4, -6.6, h + 17.0), (16.4, 6.6, h + 17.0), (14.4, -6.6, h + 7.5), (14.4, 6.6, h + 7.5), (21.2, -0.5, h + 7.5), (21.2, 0.5, h + 7.5), (20.6, 2.0, h + 7.5), (20.6, -2.0, h + 7.5)]))
    parts.append(along_y(cs_union([circle((15.6, h + 17.2), 1.05, 32), CS.square((1.8, 1.0)).translate((14.7, h + 16.3))]), -7.2, 7.2))
    for s in (-1, 1):
        parts += [boss_y(17.8, s * (yi - 0.02), z, 1.3, s * 0.42, 30) for z in (h + 2.4, h + 5.6)]
        parts.append(along_y(poly([(14.4, h + 6.5), (16.9, h + 6.5), (16.9, h + 18.0), (14.4, h + 18.0)]), *sorted((s * 6.9, s * 7.9))))
    parts.append(M.hull_points([(xf - 0.1, y, z) for y in (-4.4, 4.4) for z in (h - 0.01, h + 3.6)] + [(27.4, y, z) for y in (-4.4, 4.4) for z in (h - 0.01, h + 2.0)]))
    parts += [M.hull_points([(x + dx, y, z0 + dz) for y in (-3.4, 3.4) for dx, dz in ((0.0, 0.0), (2.0, -0.6), (0.0, 0.5), (2.0, 0.22))]) for x, z0 in ((21.0 + 0.95 * k, h + 3.5 - 0.24 * k) for k in range(5))]
    return union(parts) - union(cuts)


@solid
def typecaster():
    """A line-casting typesetting machine on its skid: the keyboard with its rows of keys, the slanting magazine with
    its channels, the distributor bar across the top, the big cams on their shaft behind, the metal pot, the copy
    tray, the first elevator, the operator's stool."""
    h = NP_H
    parts, cuts = [_plank_skid(19.0, 20.6, h, plank=2.7)], []
    parts.append(box([-6.6, -2.0, h - 0.01], [5.2, 6.6, h + 0.9]))               # base and column
    parts.append(box([-5.4, -1.0, h + 0.8], [1.6, 5.4, h + 9.6]))
    parts.append(M.hull_points([(x, y, z) for x in (-5.6, 2.0) for y, z in ((-0.9, h + 1.8), (-0.9, h + 6.6), (-5.0, h + 5.6), (-5.0, h + 5.9))]))                 # keyboard bracket
    for r in range(6):                                                           # six rows of keys, stepping up
        y, z = -4.9 + 0.68 * r, h + 5.9 + 0.17 * r
        parts.append(box([-5.5, y, h + 5.5], [1.9, -0.9, z]))
        parts += [box([x, y + 0.1, z - 0.02], [x + 0.34, y + 0.48, z + 0.24]) for x in np.arange(-5.2, 1.5, 0.555)]
    y0, z0, y1, z1 = -3.6, h + 8.6, 5.2, h + 17.4                                # magazine: a slanting plate, wider at the top, at 45 degrees
    d = 0.95
    lo, hi = [(-4.8, y0, z0), (1.2, y0, z0)], [(-6.4, y1, z1), (2.8, y1, z1)]
    parts.append(M.hull_points([(x, y + q, z - q) for x, y, z in lo + hi for q in (-d / 2, d / 2)]))
    for k in range(13):
        f = k / 12.0
        a, b = -4.5 + 5.4 * f, -6.0 + 8.4 * f
        cuts.append(M.hull_points([(a + e, y0 + 0.5 - q, z0 + 0.5 + q) for e in (-0.09, 0.09) for q in (d / 2 - 0.22, d)] + [(b + e, y1 - 0.8 - q, z1 - 0.8 + q) for e in (-0.09, 0.09) for q in (d / 2 - 0.22, d)]))
    parts.append(M.hull_points([(x, y, z) for x in (-4.9, 1.1) for y, z in ((-0.95, h + 5.8), (5.3, h + 9.5), (5.3, h + 16.6), (-3.2, h + 8.05), (-2.7, h + 8.9))]))        # what carries it
    parts.append(box([-7.0, 4.3, h + 16.8], [3.4, 6.2, h + 18.4]) + M.hull_points([(x, y, h + 14.8) for x in (-4.8, 1.0) for y in (4.6, 5.3)] + [(x, y, h + 16.9) for x in (-6.9, 3.1) for y in (4.3, 6.2)]))   # distributor
    parts.append(box([1.5, 3.4, h + 9.4], [3.2, 5.4, h + 15.2]) + M.hull_points([(x, y, h + 9.5) for x in (-0.1, 3.2) for y in (3.4, 5.4)] + [(x, y, h + 7.4) for x in (-0.1, 0.0) for y in (3.4, 5.4)]))
    parts += [along_x(cs_union([circle((5.2, h + 18.4), 0.5, 20), CS.square((1.0, 0.6)).translate((4.7, h + 17.9))]), -6.8, 3.2)]
    parts += [bolt_y(x, 4.3, h + 17.6, -1, 0.22) for x in np.arange(-6.4, 3.2, 1.55)]
    for x, r in ((2.6, 3.5), (4.0, 2.7), (5.4, 3.7), (6.8, 2.4)):                # cams
        parts.append(blocked(x, x + 0.95, r, 2.4, h + 5.0, h - 0.01, 0.55))
        cuts.append(along_x(sum([circle((2.4, h + 5.0), r - 0.5, 48) - circle((2.4, h + 5.0), 1.0, 24)], CS()) ^ above(h + 3.2), x + 0.75, x + 1.2))
    parts.append(blocked(1.5, 8.4, 0.8, 2.4, h + 5.0, h - 0.01, 0.9))
    parts.append(rev_z([(0.0, h - 0.01), (1.7, h - 0.01), (1.7, h + 0.5), (1.0, h + 1.0), (1.0, h + 4.0), (1.9, h + 4.9), (1.9, h + 7.4), (1.5, h + 7.4), (1.5, h + 6.8), (0.0, h + 6.8)], 36).translate([-7.2, 2.4, 0]))        # metal pot
    parts.append(box([-7.0, 0.6, h + 0.5], [-5.3, 2.2, h + 3.0]))
    parts.append(box([-6.9, -1.6, h - 0.01], [-5.7, -0.4, h + 12.6]) + box([-6.5, -1.3, h + 3.0], [-5.3, -0.6, h + 9.0]))          # first elevator
    parts.append(M.hull(union([box([-7.1, -1.9, h + 11.6], [-5.5, -0.1, h + 11.7]), box([-7.3, -2.1, h + 11.9], [-5.3, 0.1, h + 13.2])])))
    parts.append(rev_z([(0.0, h - 0.01), (1.5, h - 0.01), (1.5, h + 0.4), (0.6, h + 0.9), (0.6, h + 2.6), (1.7, h + 3.7), (1.7, h + 4.3), (0.0, h + 4.5)], 32).translate([-1.6, -8.0, 0]))          # stool
    return union(parts) - union(cuts)


@solid
def newsprint_pallet():
    """Four rolls of newsprint on a pallet, standing on their ends: the wrappers crimped over, the cores and their
    plugs, steel bands."""
    h = NP_H
    parts, cuts = [_plank_skid(25.4, 25.4, h, plank=2.85)], []
    r, H = 5.1, 13.0
    roll = [rev_z([(0.0, h - 0.01), (r - 0.2, h - 0.01), (r, h + 0.25), (r, h + H - 0.4), (r - 0.35, h + H), (0.0, h + H)], 96)]
    c = [M.cylinder(2, 0.95, 0.95, 28).translate([0, 0, h + H - 0.6])] + [box([1.9, -0.06, h + H - 0.16], [r - 0.3, 0.06, h + H + 1]).rotate([0, 0, 15 * k]) for k in range(24)] + [cut_ring(1.75, 1.9, h + H - 0.14, h + H + 1, 48)]
    for z in (h + 3.4, h + 9.2):
        roll.append(rev_z([(r - 0.5, z - 0.15), (r, z - 0.15), (r + 0.14, z), (r + 0.14, z + 0.55), (r - 0.5, z + 0.55)], 96))
    c.append(box([r - 0.12, -0.08, h + 0.5], [r + 0.05, 0.08, h + H - 0.5]))
    roll = union(roll) - union(c)
    for x, y, a in ((-6.4, -6.4, 200), (6.4, -6.4, 290), (-6.4, 6.4, 120), (6.4, 6.4, 40)):
        parts.append(roll.rotate([0, 0, a]).translate([x, y, 0]))
    return union(parts)


def scene_press():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, press_unit(), "Cocoa Brown", (NP_H, "Marine Blue"), 42.0, zd)
    for x in (86.0, 110.5):
        _place(s, typecaster(), "Cocoa Brown", (NP_H, "Gray"), x, zd)
    _place(s, newsprint_pallet(), "Cocoa Brown", (NP_H, "White"), 141.0, zd)
    return s


# ================================================================== 8. theater pipe organ
PO_H = 2.4


@solid
def organ_console():
    """A theater organ's horseshoe console on its skid: three manuals of keys, the two curved tiers of stop tabs
    round them, the music desk, the panelled and scrolled case, the pedalboard fanning out below, the bench."""
    h = PO_H
    parts, cuts = [_plank_skid(25.4, 24.0, h, plank=2.85)], []
    yc = 1.4

    def shoe(r, front, inner=0.0):
        """A horseshoe section: a half round behind yc, straight arms forward to y = front."""
        o = cs_union([circle((0, yc), r, 96) ^ poly([(-99, yc - 0.01), (99, yc - 0.01), (99, 99), (-99, 99)]), CS.square((2 * r, yc - front)).translate((-r, front))])
        if inner:
            o = o - cs_union([circle((0, yc), inner, 96) ^ poly([(-99, yc - 0.02), (99, yc - 0.02), (99, 99), (-99, 99)]), CS.square((2 * inner, yc - front + 2)).translate((-inner, front - 1))])
        return o
    zd = h + 8.2                                                                 # key desk
    parts.append(ext_z(shoe(10.0, -2.6), h - 0.01, h + 0.9))
    parts.append(ext_z(shoe(9.4, -2.0), h + 0.8, zd - 1.4))
    parts.append(M.hull(union([ext_z(shoe(9.4, -2.0), zd - 1.45, zd - 1.4), ext_z(shoe(10.1, -2.7), zd - 0.7, zd)])))
    for k in range(9):                                                           # panels round the case, pilasters between
        a = 180 * k / 8
        parts.append((box([9.2, -0.45, h + 0.8], [9.75, 0.45, zd - 1.4])).rotate([0, 0, a]).translate([0, yc, 0]))
        if k < 8:
            am = a + 11.25
            cuts.append((box([9.15, -1.15, h + 1.6], [10.5, 1.15, zd - 2.2]) - box([9.0, -0.85, h + 1.9], [10.5, 0.85, zd - 2.5])).rotate([0, 0, am]).translate([0, yc, 0]) ^ M.cylinder(99, 9.9, 9.9, 96).translate([0, yc, 0]))
            parts.append(union([boss_x(9.25, 0, (h + zd) / 2 - 0.3, 0.62, 0.42, 20), boss_x(9.6, 0, (h + zd) / 2 - 0.3, 0.26, 0.3, 12)]).rotate([0, 0, am]).translate([0, yc, 0]))
    for x, s in ((-9.4, -1), (9.4, 1)):                                          # scrolls on the arms' fronts
        parts.append(boss_y(x - s * 1.0, -2.0, zd - 2.6, 0.95, -0.44, 28))
        parts.append(boss_y(x - s * 1.0, -2.0, h + 2.4, 0.95, -0.44, 28))
    parts.append(ext_z(shoe(9.7, -2.3, 6.6), zd - 0.02, zd + 3.4))               # the bolster, its two tiers of stop tabs inside, the lid
    parts.append(M.hull(union([ext_z(shoe(9.7, -2.3), zd + 3.3, zd + 3.31), ext_z(shoe(10.1, -2.7), zd + 3.7, zd + 4.3)])) - ext_z(shoe(8.0, -4.0), zd + 3.0, zd + 9))
    parts.append(ext_z(shoe(8.05, -2.3, 6.6), zd + 1.6, zd + 1.7))
    cuts.append(ext_z(shoe(8.0, -4.0), zd + 3.1, zd + 9))
    parts.append(ext_z(shoe(8.1, -2.3, 6.55), zd + 2.0, zd + 3.12))
    tabs = []
    for r, z in ((6.95, zd + 3.1), (7.6, zd + 3.1)):
        n = 30
        for k in range(n):
            a = 180.0 * (k + 0.5) / n
            tabs.append((box([r - 0.24, -0.27, z - 0.02], [r + 0.24, 0.27, z + 0.55])).rotate([0, 0, a]).translate([0, yc, 0]))
        tabs += [box([s * r - 0.24, y - 0.24, z - 0.02], [s * r + 0.24, y + 0.24, z + 0.55]) for s in (-1, 1) for y in np.arange(-1.9, 1.2, 0.68)]
    for m in range(3):                                                           # manuals: naturals cut, sharps raised
        ya, z = -1.9 + 2.3 * m, zd + 0.9 * m
        parts.append(box([-6.5, ya, zd - 0.02], [6.5, 6.4, z + 0.5]) ^ ext_z(shoe(6.7, -9), 0, 99))
        cuts += [box([x - 0.05, ya - 1, z + 0.34], [x + 0.05, ya + 1.9, z + 0.54]) for x in np.arange(-6.2, 6.3, 0.4)]
        tabs += [box([x - 0.11, ya + 0.85, z + 0.48], [x + 0.11, ya + 1.95, z + 0.75]) for j, x in enumerate(np.arange(-6.2, 6.3, 0.4)) if j % 7 not in (2, 6)]
    parts.append(M.hull_points([(x, y, z) for x in (-3.6, 3.6) for y, z in ((5.2, zd + 2.2), (6.6, zd + 2.2), (6.6, zd + 6.6), (6.2, zd + 6.6))]))                           # music desk
    cuts.append(M.hull_points([(x, y, z) for x in (-3.0, 3.0) for y, z in ((5.38 - 0.4, zd + 3.0), (5.38 + 0.12, zd + 3.0), (6.05 - 0.4, zd + 6.0), (6.05 + 0.12, zd + 6.0))]) - box([-0.12, 0, 0], [0.12, 99, 99]))
    for k in range(27):                                                          # pedals fanning out of the kneehole
        f = (k - 13) / 13.0
        z = h + (1.5 if k % 12 in (1, 3, 6, 8, 10) else 0.95)
        parts.append(M.hull(union([box([6.6 * f - 0.17, -2.4, h - 0.01], [6.6 * f + 0.17, -2.0, z]), box([8.0 * f - 0.17, -6.9, h - 0.01], [8.0 * f + 0.17, -6.5, z])])))
    parts.append(box([-8.3, -7.3, h - 0.01], [8.3, -6.8, h + 1.3]))
    bz = h + 5.6                                                                 # bench: panelled ends, a rail, the seat
    parts += [box([s * 6.6 - 0.5, -11.4, h - 0.01], [s * 6.6 + 0.5, -8.2, bz]) for s in (-1, 1)] + [box([-6.7, -10.1, h - 0.01], [6.7, -9.5, bz])]
    parts.append(M.hull(union([box([-7.1, -10.3, bz - 1.3], [7.1, -9.3, bz - 1.2]), box([-7.6, -11.6, bz], [7.6, -8.0, bz + 0.6])])))
    return union([union(parts) - union(cuts)] + tabs)


def _pipe(r, L, z0, mouth=True):
    """A flue pipe standing on its foot, its mouth facing -y: the cone foot, languid, body, open top."""
    f = 2.6
    m = rev_z([(0.0, z0 - 0.3), (0.42, z0 - 0.3), (0.42, z0), (r, z0 + f), (r, z0 + L), (0.0, z0 + L)], 32)
    m = m - M.cylinder(1.2, r - 0.26, r - 0.26, 24).translate([0, 0, z0 + L - 0.9])
    if mouth:
        w = r * 0.72
        m = m - M.hull_points([(x, y, z) for x in (-w, w) for y, z in ((-r - 0.1, z0 + f + 0.1), (-r * 0.55, z0 + f + 0.1), (-r * 0.55, z0 + f + 0.35), (-r - 0.1, z0 + f + 0.35 + r * 0.5))])
        m = m + box([-w - 0.12, -r - 0.1, z0 + f - 0.4], [w + 0.12, -r * 0.6, z0 + f + 0.08]) ^ M.cylinder(99, r + 0.14, r + 0.14, 32)
    return m


@solid
def pipe_chest():
    """A chamber chest of pipes on its skid: the panelled windchest with its pallets and wind trunk, two ranks of metal
    flue pipes from the longest to the shortest, a rank of flared reeds in front, the rack board that holds them."""
    h = PO_H
    parts, cuts = [_plank_skid(35.0, 15.4, h, plank=2.9)], []
    zc = h + 4.4
    parts += [box([-16.6, -6.6, h - 0.01], [16.6, 6.6, h + 0.7]), box([-16.2, -6.2, h + 0.6], [16.2, 6.2, zc]), M.hull(union([box([-16.2, -6.2, zc - 0.6], [16.2, 6.2, zc - 0.5]), box([-16.6, -6.6, zc - 0.1], [16.6, 6.6, zc + 0.3])]))]
    for y, s in ((-6.2, -1), (6.2, 1)):
        for x in np.arange(-14.8, 13.0, 4.95):
            cuts.append(box([x, min(y - s * 0.22, y + s), h + 1.1], [x + 4.2, max(y - s * 0.22, y + s), zc - 0.9]) - box([x + 0.28, -99, h + 1.38], [x + 3.92, 99, zc - 1.18]))
            parts.append(boss_y(x + 2.1, y, h + 2.3, 0.35, s * 0.4, 14))
    z0 = zc + 0.3
    n = 20
    for row, (y, r0, r1, L0, L1, flip) in enumerate(((3.8, 1.22, 0.62, 23.0, 8.0, 1), (0.4, 1.12, 0.58, 17.0, 6.6, -1))):
        rs = np.linspace(r0, r1, n)
        rs = rs * (31.4 / (2 * rs.sum() - 0.06 * n))
        x, xs = -15.7, []
        for r in rs:
            xs.append(x + r); x += 2 * r - 0.06
        for r, xc, L in zip(rs, xs, np.geomspace(L0, L1, n)):
            p = _pipe(r, L, z0)
            parts.append(p.translate([flip * xc, y, 0]))
        parts.append(box([-16.0, y - 0.6, z0 - 0.02], [16.0, y + 0.6, z0 + 0.55]))
    for k in range(15):                                                          # reeds: boot, socket, flared resonator
        L = 11.5 - 0.42 * k
        parts.append(rev_z([(0.0, z0 - 0.3), (0.62, z0 - 0.3), (0.62, z0 + 1.9), (0.42, z0 + 2.1), (0.42, z0 + 2.5), (0.62, z0 + 2.7), (0.62, z0 + 3.1), (0.4, z0 + 3.3), (1.02, z0 + L), (0.74, z0 + L), (0.62, z0 + L - 1.1), (0.0, z0 + L - 1.1)], 28).translate([-14.7 + 2.1 * k, -3.6, 0]))
    zr = z0 + 2.6                                                                # rack board, on its posts
    rb = box([-16.1, -4.9, zr], [16.1, 5.4, zr + 0.55])
    parts.append(rb)
    parts += [box([x - 0.45, y - 0.45, z0 - 0.02], [x + 0.45, y + 0.45, zr + 0.01]) for x in (-15.6, -7.9, 0.0, 7.9, 15.6) for y in (-4.4, -1.9, 2.05, 4.9)]
    return union(parts) - union(cuts)


@solid
def wood_pipes():
    """The big wooden bass pipes, bundled on a skid: six square pipes in two tiers on their stickers, their mouths and
    caps, the stoppers with their handles."""
    h = PO_H
    parts, cuts = [_plank_skid(41.0, 13.6, h, plank=2.95)], []
    w = 3.4
    for t in range(2):
        z = h + t * w
        parts += [box([x - 0.6, -6.2, z - 0.05], [x + 0.6, 6.2, z + 0.95]) for x in np.arange(-15.6, 15.7, 5.2)] if t else []     # stickers
        zb = z + (0.9 if t else 0.0) - 0.01
        for j in range(3):
            y = (j - 1) * 4.0
            L = 37.0 - 2.2 * j - 3.0 * t
            x0 = -18.6
            p = [box([x0, y - w / 2, zb], [x0 + L, y + w / 2, zb + w])]
            c = [box([x0 + 2.9, y - w / 2 + 0.45, zb + w - 1.0], [x0 + 4.4, y + w / 2 - 0.45, zb + w + 1]), box([x0 + 0.7, y - w / 2 + 0.3, zb + w - 0.12], [x0 + 2.4, y + w / 2 - 0.3, zb + w + 1])]
            p += [box([x0 + 0.5, y - w / 2 + 0.55, zb + w - 0.2], [x0 + 2.6, y + w / 2 - 0.55, zb + w + 0.45])]
            p += [bolt_z(x0 + 1.0, y + dy, zb + w + 0.45, 0.17, 0.2) for dy in (-0.75, 0.75)]
            p += [box([x0 + L * f - 0.35, y - w / 2, zb + w - 0.01], [x0 + L * f + 0.35, y + w / 2, zb + w + 0.3]) for f in (0.35, 0.62, 0.9)]
            p.append(blocked(x0 - 1.4, x0 + 0.01, 0.75, y, zb + 0.9, zb, 0.9) if t == 0 else box([x0 - 0.01, y - 0.2, zb], [x0, y + 0.2, zb + 0.5]))
            p.append(box([x0 + L - 0.01, y - w / 2 + 0.35, zb], [x0 + L + 0.45, y + w / 2 - 0.35, zb + w - 0.35]))
            cuts += c
            parts += p
    return union(parts) - union(cuts)


@solid
def trap_pallet():
    """The organ's traps and its blower on a pallet: the bass drum, snare and cymbal, the xylophone with its bars, a
    frame of tubular chimes, and the blower with its scroll case and motor."""
    h = PO_H
    parts, cuts = [_plank_skid(26.0, 24.0, h, plank=2.9)], []
    r, zb = 4.6, h + 5.4                                                         # bass drum on its cradle
    bx = -7.6
    parts.append(blocked_y(-10.6, -6.2, r, bx, zb, h - 0.01))
    for ya, yb in ((-10.9, -10.0), (-6.8, -5.9)):
        parts.append(blocked_y(ya, yb, r + 0.3, bx, zb, h - 0.01))
    for ya in (-10.9, -5.9):
        s = -1 if ya < -8 else 1
        cuts.append(along_y(circle((bx, zb), r - 0.35, 96), *sorted((ya - s * 0.25, ya + s))))
    parts += [cyl_y(-10.4, -6.4, bx + dx, zb + dz, 0.3, 12) for dx, dz in (polar(r + 0.12, 36 * k + 18, (0, 0)) for k in range(5))]
    parts.append(rev_z([(0.0, h - 0.01), (2.9, h - 0.01), (2.9, h + 0.5), (2.6, h + 0.5), (2.6, h + 2.4), (2.9, h + 2.7), (2.9, h + 3.2), (2.55, h + 3.2), (2.55, h + 3.0), (0.0, h + 3.0)], 56).translate([0.8, -8.4, 0]))          # snare
    parts += [box([2.5, -0.2, h + 0.4], [2.95, 0.2, h + 2.9]).rotate([0, 0, 45 * k]).translate([0.8, -8.4, 0]) for k in range(8)]
    parts.append(rev_z([(0.0, h - 0.01), (1.5, h - 0.01), (0.45, h + 0.9), (0.45, h + 5.0), (2.9, h + 7.45), (2.9, h + 7.7), (0.9, h + 7.95), (0.6, h + 8.4), (0.0, h + 8.5)], 56).translate([7.4, -8.4, 0]))                     # cymbal on its stand
    x0 = -11.6                                                                   # xylophone
    parts.append(M.hull_points([(x, y, z) for x, a, b in ((x0, -4.2, 1.6), (x0 + 13.6, -2.7, 0.1)) for y in (a, b) for z in (h - 0.01, h + 4.4)]))
    cuts.append(M.hull_points([(x, y, z) for x, a, b in ((x0 + 2.4, -9, 9), (x0 + 11.2, -9, 9)) for y in (a, b) for z in (h - 1, h + 0.8)] + [(x, y, h + 2.9) for x in (x0 + 4.5, x0 + 9.1) for y in (-9, 9)]) ^ box([-99, -4.6, h + 0.0], [99, 2.0, 99]))
    parts.append(M.hull_points([(x, y, z) for x, a, b in ((x0 + 1.0, -2.6, 0.0), (x0 + 12.6, -1.9, -0.7)) for y in (a, b) for z in (h - 0.01, h + 3.2)]))
    for k in range(17):
        x = x0 + 0.35 + 0.79 * k
        w = 3.3 - 0.075 * k
        parts.append(box([x, -1.3 - w, h + 4.35], [x + 0.5, -1.3 + w, h + 4.8]) ^ box([-99, -1.3 - (3.3 - 0.1 * k) , 0], [99, -1.3 + (3.3 - 0.1 * k), 99]))
    ch = [box([x0, 5.0, h - 0.01], [x0 + 13.6, 8.6, h + 0.7])]                   # chimes: tubes between the foot and the rail
    ch += [box([x, 6.0, h + 0.6], [x + 0.9, 7.6, h + 16.4]) for x in (x0, x0 + 12.7)]
    ch.append(box([x0, 6.0, h + 15.3], [x0 + 13.6, 7.6, h + 16.5]))
    ch += [M.cylinder(15.0, 0.44, 0.44, 20).translate([x0 + 1.55 + 0.955 * k, 6.8, h + 0.5]) for k in range(12)]
    ch += [box([x0 + 0.5, 6.35, z], [x0 + 13.1, 7.25, z + 0.55]) for z in (h + 5.4, h + 10.4)]
    parts += ch
    zv = h + 4.4                                                                 # blower
    bxx = 8.2
    scroll = cs_union([circle((3.6, zv), 4.0, 72), poly([(1.2, h - 0.01), (6.0, h - 0.01), (3.6 + 4.0 / S2, zv - 4.0 / S2), (3.6 - 4.0 / S2, zv - 4.0 / S2)]), CS.square((3.0, 6.4)).translate((-0.4, zv))])
    parts.append(along_x(scroll, bxx - 4.2, bxx - 0.8))
    parts.append(boss_x(bxx - 4.2, 3.6, zv, 1.9, -0.44, 40) - cyl_x(bxx - 5, bxx - 4.35, 3.6, zv, 1.5, 36))
    parts += [bolt_x(bxx - 0.8, 3.6 + dy, zv + dz, 1, 0.22) for dy, dz in (polar(3.5, 30 * k + 15) for k in range(12)) if dz > 0.4]
    parts.append(box([bxx - 4.55, -0.75, zv + 5.6], [bxx - 0.45, 2.95, zv + 6.7]))
    parts += [blocked(bxx - 0.9, bxx + 3.9, 1.9, 3.6, zv, h - 0.01, 0.62)]
    cuts += [along_x((circle((3.6, zv), 2.3, 48) - circle((3.6, zv), 1.72, 48)) ^ above(zv - 0.8), x, x + 0.22) for x in np.arange(bxx + 0.2, bxx + 3.6, 0.55)]
    return union(parts) - union(cuts)


def scene_organ():
    L = ft(50.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, organ_console(), "Cocoa Brown", (PO_H, "Dark Red"), 16.0, zd)
    _place(s, pipe_chest(), "Cocoa Brown", (PO_H, "Silver"), 48.0, zd)
    _place(s, pipe_chest(), "Cocoa Brown", (PO_H, "Silver"), 85.0, zd, rz=180.0)
    _place(s, wood_pipes(), "Cocoa Brown", (PO_H, "Caramel"), 125.5, zd)
    _place(s, trap_pallet(), "Cocoa Brown", (PO_H, "Gold"), 161.0, zd)
    return s


SCENES = {"bells": scene_bells, "press": scene_press, "organ": scene_organ}
