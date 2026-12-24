"""Scenery packs, second batch, part b, continued (SCENERY_BATCH2.md): Main Street's sidewalk. Made for the 0.2 mm nozzle
at 0.10 mm layers, to the rules in hoarch.scenes2b. Generic: no town's, agency's or maker's marks."""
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
from .scenes2 import show_at, sq
from .scenes2b import R, _wheel, grain
from .storefront import text_cs

S2 = math.sqrt(2.0)

DIAL_Z = 1.0                 # the clock's dials: black below, white above
PAD_Z = 0.6                  # hydrants and the alarm post: concrete pad below, red above
ENAMEL_Z = 4.0               # barber pole and penny scale, on their backs: white enamel below, red above
COUNTER_Z = 10.0             # newsstand (green below, ivory above) and popcorn cart (red below, yellow above)
SEAT_Z = 4.2                 # benches: concrete below, wood above
TUB_Z = 6.0                  # planters: wooden box below, box tree above
CLK_HEAD, CLK_C, CLK_W = 31.4, 36.1, 4.7                     # clock head: its underside, the dials' centre, half its width


def _sqb(h, z0, z1):
    return box([-h, -h, z0], [h, h, z1])


@solid
def post_clock():
    """A street clock's post: the panelled pedestal, a fluted column with its collars, scrolled brackets, and the
    four-sided head with a round seat for a dial in each face, under a domed crown."""
    m = [_sqb(4.6, 0, 1.0), _sqb(4.2, 0.9, 1.6)]
    m.append(sq([(0, 1.5), (3.7, 1.5), (3.3, 2.3), (3.1, 2.5), (3.1, 8.6), (3.5, 9.0), (3.5, 9.6), (2.9, 10.2), (0, 10.2)]))
    cut = []
    for k in range(4):                                                           # pedestal panels, each with a lozenge
        pane = along_y(rrect(-2.2, 3.4, 2.2, 8.0, 0.3) - poly([(0, 4.3), (1.1, 5.7), (0, 7.1), (-1.1, 5.7)]), -9, -2.75)
        cut.append(pane.rotate([0, 0, 90 * k]))
        m += [bolt_z(*polar(5.5, 45 + 90 * k), 1.55, 0.32, 0.35)]
    shaft = smooth([(2.7, 10.1), (2.3, 11.2), (2.05, 12.6), (2.0, 14.0), (1.75, 26.4)], 4)
    m.append(rev_z([(0, 10.1)] + shaft + [(2.1, 26.8), (2.1, 27.4), (1.7, 27.8), (1.7, 28.0), (0, 28.0)], 48))
    m += [rev_z([(0, z), (1.9, z), (2.4, z + 0.5), (2.4, z + 0.85), (1.9, z + 1.35), (0, z + 1.35)], 48) for z in (14.2, 24.0)]
    cut += [M.hull_points([(rr + q, d, zz) for rr, zz in ((1.72, 16.0), (1.58, 23.7)) for q in (0, 1) for d in (-0.16, 0.16)]).rotate([0, 0, 36 * k]) for k in range(10)]
    h0, h1, W = CLK_HEAD, CLK_HEAD + 9.4, CLK_W
    m.append(sq([(0, 27.6), (1.3, 27.6), (W - 0.4, h0 - 0.5), (W, h0 - 0.1), (W, h1), (W + 0.4, h1 + 0.4), (W + 0.4, h1 + 1.0), (0, h1 + 1.0)]))
    for k in range(4):                                                           # a leaf up each corner of the bell, dial seats, a pediment
        cut.append(along_y(circle((0, CLK_C), 3.98, 72) - R(-9, CLK_C - 9, 9, CLK_C - 3.4), -9, -W + 1.15).rotate([0, 0, 90 * k]))
        cut.append(along_y(cs_union([circle((s * 3.75, CLK_C + t * 3.75), 0.42, 16) for s in (-1, 1) for t in (-1, 1)]), -9, -W + 0.35).rotate([0, 0, 90 * k]))
        m.append(along_y(circle((0, h1 - 0.8), 3.2, 64) ^ above(h1 + 0.9), -W - 0.3, 0).rotate([0, 0, 90 * k]))
        m.append(chain([(1.35, 0, 27.4, 0.5), (3.1, 0, 29.0, 0.5), (4.6, 0, 30.6, 0.55)], 12).rotate([0, 0, 45 + 90 * k]))
    c0 = h1 + 1.0
    m.append(rev_z(smooth([(3.6, c0 - 0.1), (3.5, c0 + 1.2), (2.9, c0 + 2.4), (1.7, c0 + 3.4), (0.9, c0 + 4.0)], 5) + [(1.05, c0 + 4.2), (1.05, c0 + 4.6), (0.6, c0 + 4.9), (0.95, c0 + 5.5), (0.75, c0 + 6.1), (0.3, c0 + 6.7), (0, c0 + 6.8), (0, c0 - 0.1)], 48))
    m += [rev_z([(0, c0 - 0.1), (0.7, c0 - 0.1), (0.7, c0 + 0.3), (0.45, c0 + 0.6), (0.65, c0 + 1.1), (0.4, c0 + 1.6), (0, c0 + 1.75)], 20).translate([*polar(5.85, 45 + 90 * k), 0]) for k in range(4)]
    return union(m) - union(cut)


@solid
def clock_dial():
    """One of the clock's dials: a black disc with a flat at six o'clock, the white face let through by the hour marks
    and the hands."""
    flat = R(-9, -3.3, 9, 9)
    m = ext_z(circle((0, 0), 3.88, 96) ^ flat, 0, DIAL_Z)
    face = circle((0, 0), 3.4, 96) ^ R(-9, -3.0, 9, 9)
    marks = [bar(polar(2.62, 30 * k), polar(3.05, 30 * k), 0.46 if k % 3 == 0 else 0.3) for k in range(12)]
    hands = [bar(polar(-0.4, 150), polar(1.55, 150), 0.5), bar(polar(-0.5, 32), polar(2.3, 32), 0.38), circle((0, 0), 0.45, 20)]
    ring = circle((0, 0), 2.5, 72) - circle((0, 0), 2.34, 72)
    return m + ext_z(face - cs_union(marks + hands), DIAL_Z - 0.02, DIAL_Z + 0.4) - ext_z(ring - cs_union([bar((0, 0), polar(9, a), 1.2) for a in (150, 32)]), DIAL_Z + 0.2, 3)


def _pad(h=3.2, z=PAD_Z):
    """A square concrete pad with eased corners."""
    return ext_z(rrect(-h, -h, h, h, 0.5), 0, z - 0.2) + ext_z(rrect(-h + 0.2, -h + 0.2, h - 0.2, h - 0.2, 0.4), 0, z)


def _nozzle(y, z, r, out):
    """A hose nozzle on the -y side: its neck, the ribbed cap and the square nut, skirted to print."""
    m = [boss_y(0, -y, z, r, -(out - y), 32), boss_y(0, -out + 0.75, z, r + 0.22, -0.5, 32), boss_y(0, -out + 0.02, z, 0.36, -0.42, 4)]
    return union(m)


@solid
def hydrant_dome():
    """A fire hydrant with a domed bonnet: bolted flanges, the pumper nozzle, two hose nozzles, their chains."""
    m = [_pad(), rev_z([(0, 0.5), (2.3, 0.5), (2.3, 1.1), (1.75, 1.3), (1.6, 1.8), (1.55, 5.4), (1.95, 5.8), (1.95, 6.5), (1.75, 6.6)] + smooth([(1.7, 6.6), (1.62, 7.3), (1.25, 8.0), (0.75, 8.4)], 4) + [(0.75, 8.7), (0, 8.7)], 48)]
    m += [bolt_z(*polar(1.98, 45 * k + 22.5), 1.05, 0.22, 0.3) for k in range(8)] + [bolt_z(*polar(1.78, 45 * k), 6.45, 0.17, 0.3) for k in range(8)]
    m.append(M.cylinder(0.9, 0.5, 0.42, 5).translate([0, 0, 8.6]))
    m += [_nozzle(1.3, 4.0, 1.0, 2.7), _nozzle(1.3, 4.35, 0.72, 2.5).rotate([0, 0, 90]), _nozzle(1.3, 4.35, 0.72, 2.5).rotate([0, 0, -90])]
    m += [chain([(s * 2.15, -0.4, 3.7, 0.27), (s * 1.85, -0.75, 3.1, 0.27), (s * 1.25, -0.75, 2.6, 0.27)], 8) for s in (-1, 1)]
    return union(m)


@solid
def hydrant_fluted():
    """An older hydrant: a fluted barrel, a flat bell-shaped cap with a rim of studs, two hose nozzles in front."""
    m = [_pad(), rev_z([(0, 0.5), (2.35, 0.5), (2.35, 1.0), (1.9, 1.5), (1.9, 1.9), (1.7, 2.1), (1.7, 7.0), (2.15, 7.45), (2.15, 8.0), (1.9, 8.2), (1.75, 8.9), (1.1, 9.5), (0.7, 9.6), (0.7, 9.9), (0, 9.9)], 48)]
    cut = [box([1.52, -0.17, 2.3], [3, 0.17, 6.6]).rotate([0, 0, 22.5 * k + 11.25]) for k in range(16)]
    m = [union(m) - union(cut)]
    m += [bolt_z(*polar(2.05, 60 * k + 30), 0.95, 0.24, 0.35) for k in range(6)] + [bolt_z(*polar(2.0, 45 * k + 22.5), 7.9, 0.17, 0.35) for k in range(8)]
    m += [M.cylinder(0.85, 0.5, 0.42, 5).translate([0, 0, 9.8])]
    m += [_nozzle(1.3, 5.2, 0.85, 2.6).rotate([0, 0, a]) for a in (-52, 52)]
    m.append(boss_y(0, -1.6, 3.4, 0.55, -0.4, 20))
    return union(m)


@solid
def fire_alarm():
    """A fire alarm box on its fluted post: the peaked box with FIRE over the pull door, a lamp on top."""
    m = [_pad(3.3), sq([(0, 0.5), (2.3, 0.5), (2.3, 1.0), (1.9, 1.5), (1.75, 3.0), (1.95, 3.3), (1.95, 3.7), (1.5, 4.1), (0, 4.1)])]
    m.append(rev_z([(0, 4.0), (1.5, 4.0), (1.3, 5.0), (1.2, 9.5), (1.55, 9.9), (1.55, 10.3), (1.2, 10.6), (0, 10.6)], 32))
    cut = [box([1.0, -0.15, 5.2], [3, 0.15, 9.2]).rotate([0, 0, 45 * k]) for k in range(8)]
    W, D, z0, z1 = 2.95, 1.75, 12.4, 18.0
    m.append(M.hull(union([box([-1.1, -0.9, 10.2], [1.1, 0.9, 10.3]), box([-W, -D, z0 - 0.05], [W, D, z0])])))
    m.append(box([-W, -D, z0 - 0.05], [W, D, z1]))
    m.append(along_y(poly([(-W - 0.4, z1 + 0.4), (-W, z1), (W, z1), (W + 0.4, z1 + 0.4), (W + 0.4, z1 + 0.8), (0, z1 + 2.7), (-W - 0.4, z1 + 0.8)]), -D - 0.0, D))
    m.append(rev_z([(0, z1 + 1.6), (0.85, z1 + 1.6), (0.85, z1 + 2.9), (0.65, z1 + 3.1), (0.95, z1 + 3.4), (0.95, z1 + 4.6), (0.55, z1 + 5.2), (0, z1 + 5.3)], 24))
    for s in (1, -1):                                                            # the front, and a plainer back
        f = [along_y(text_cs("FIRE", 1.6, "grotesque", 0.04, 0.0).translate((0, z1 - 2.05)), -D - 0.4, -D + 0.05)]
        f.append(along_y(rrect(-2.1, z0 + 0.5, 2.1, z1 - 2.5, 0.3) - rrect(-1.75, z0 + 0.85, 1.75, z1 - 2.85, 0.2), -D - 0.35, -D + 0.05))
        if s > 0:
            f += [boss_y(0, -D, z0 + 1.75, 0.5, -0.7, 20), along_y(R(-0.95, z0 + 1.55, 0.95, z0 + 1.95), -D - 0.4, -D + 0.05)]
        m += [q.rotate([0, 0, 0 if s > 0 else 180]) for q in f]
    return union(m) - union(cut)


@solid
def mailbox():
    """A corner letter box: the arched top with its pull-down door and handle, MAIL and the collection card on the front,
    riveted seams, four legs on a skid plate."""
    W, D, z0, z1 = 3.1, 2.6, 2.7, 11.0
    m = [ext_z(rrect(-W - 0.35, -D - 0.55, W + 0.35, D + 0.55, 0.5), 0, 0.6)]
    m += [box([sx * W - (1.6 if sx > 0 else 0), sy * D - (1.35 if sy > 0 else 0), 0.5], [sx * W + (0 if sx > 0 else 1.6), sy * D + (0 if sy > 0 else 1.35), z0 + 0.1]) for sx in (-1, 1) for sy in (-1, 1)]
    side = cs_union([R(-D, z0, D, z1), circle((0, z1), D, 72) ^ above(z1 - 0.01)])
    m.append(along_x(side, -W, W))
    m += [along_x((side.offset(0.2, JoinType.Round, circular_segments=48) - side.offset(-1, JoinType.Round)) ^ above(z0 + 0.3), *x) for x in ((-W, -W + 0.55), (W - 0.55, W))]
    hood = along_x((circle((0, z1), D + 0.42, 72) - circle((0, z1), D - 0.5, 72)) ^ poly([(0, z1), (-9, z1 + 0.9), (-9, z1 + 9), (1.2, z1 + 9)]), -W + 0.75, W - 0.75)
    m.append(hood)
    m.append(along_x(cs_union([circle(polar(D + 0.55, 158, (0, z1)), 0.42, 20), bar(polar(D - 0.3, 158, (0, z1)), polar(D + 0.55, 158, (0, z1)), 0.84)]), -1.2, 1.2))
    m.append(along_y(text_cs("MAIL", 1.6, "grotesque", 0.04, -0.12).translate((0, 8.7)), -D - 0.4, -D + 0.05))
    m.append(along_y(rrect(-1.6, 4.2, 1.6, 7.7, 0.2) - R(-1.25, 4.55, 1.25, 7.35), -D - 0.35, -D + 0.05))
    m += [box([-0.95, -D - 0.25, z], [0.95 - 0.5 * (k % 2), -D + 0.05, z + 0.25]) for k, z in enumerate((4.95, 5.55, 6.15, 6.75))]
    m += [bolt_x(s * W, y, z, s, 0.2) for s in (-1, 1) for y in (-D + 0.4, D - 0.4) for z in np.arange(z0 + 0.8, z1, 1.45)]
    m += [along_y(rrect(-2.1, 3.6, 2.1, 9.8, 0.2) - rrect(-1.8, 3.9, 1.8, 9.5, 0.2), D - 0.05, D + 0.3), boss_y(1.3, D, 6.7, 0.4, 0.4, 16)]           # the collection door behind
    return union(m)


@solid
def parking_meter():
    """A parking meter, lying on its back: the domed head with its window, flag, coin slot and winding key, on a post
    with a wide flanged foot."""
    m = [along_y(cs_union([circle((0, 1.0), 2.5, 48), R(-1.2, 0, 1.2, 1)]) ^ above(0), 0, 0.9), along_y(circle((0, 1.0), 1.25, 32) ^ above(0), 0, 2.0)]
    m.append(M.hull(union([box([-0.75, 0.5, 0], [0.75, 13.4, 1.0]), box([-0.45, 0.5, 0], [0.45, 13.4, 1.4])])))
    head = poly([(-0.95, 12.6), (0.95, 12.6), (1.45, 13.5), (1.75, 15.6)] + [polar(1.75, a, (0, 16.2)) for a in np.linspace(0, 180, 19)] + [(-1.75, 15.6), (-1.45, 13.5)])
    m += [ext_z(head, 0, 1.9), ext_z(head.offset(-0.28, JoinType.Round), 0, 2.2)]
    win = circle((0, 16.2), 1.3, 40) ^ R(-9, 15.9, 9, 99)
    cut = [ext_z(win.offset(-0.02), 1.75, 9), box([-0.62, 14.75, 1.8], [-0.36, 15.4, 9])]
    m2 = [ext_z(cs_union([bar((0, 15.9), polar(1.1, 62, (0, 16.0)), 0.36), circle((0, 15.95), 0.36, 12)]), 1.7, 2.1), ext_z(circle((0.55, 14.9), 0.42, 16), 2.1, 2.6), ext_z(R(0.35, 14.45, 0.75, 15.35), 2.1, 2.9)]
    m += [ext_z(R(-1.1, 12.9, 1.1, 13.3), 0, 2.1), boss_x(1.5, 14.6, 1.1, 0.4, 0.5, 16)]
    return union(m) - union(cut) + union(m2)


@solid
def newsstand():
    """A sidewalk newsstand, its roof separate: the panelled counter stacked with newspapers, side wings with an opening,
    and rows of magazines up the back wall."""
    W, y0, y1, H = 13.2, -6.2, 6.2, 23.0
    C = COUNTER_Z
    m = [box([-W - 0.4, y0 - 0.4, 0], [W + 0.4, y1 + 0.4, 0.9]), box([-W, y0, 0.8], [W, y0 + 5.4, C - 0.7]), box([-W, y0 - 0.0, C - 0.75], [W, y0 + 5.4, C])]
    m += [along_x(poly([(y0 + 0.05, C - 1.35), (y0 - 0.55, C - 0.75), (y0 - 0.55, C), (y0 + 0.05, C)]), -W, W)]
    m += [box([-W, y1 - 1.2, 0.8], [W, y1, H]), box([-W, y0 + 5, 0.8], [W, y1, 1.2])]
    side = poly([(y0, 0.8), (y1, 0.8), (y1, H), (y0, H)]) - poly([(y0 + 1.6, C + 1.2), (y1 - 3.4, C + 1.2), (y1 - 3.4, H - 4.2), (y1 - 5.4, H - 2.2), (y0 + 3.6, H - 2.2), (y0 + 1.6, H - 4.2)])
    m += [along_x(side, *x) for x in ((-W, -W + 1.2), (W - 1.2, W))]
    m += [box([sx * W - (1.5 if sx > 0 else 0), y0, 0.8], [sx * W + (0 if sx > 0 else 1.5), y0 + 1.5, H]) for sx in (-1, 1)]                    # corner posts
    cut = []
    for k in range(5):                                                           # counter panels, tall ones on the wings and the back
        x = (k - 2) * 4.75
        cut.append(along_y(rrect(x - 1.95, 2.0, x + 1.95, C - 2.0, 0.2) - rrect(x - 1.35, 2.6, x + 1.35, C - 2.6, 0.2), y0 - 1, y0 + 0.4))
        cut.append(along_y(rrect(x - 1.95, 2.0, x + 1.95, C - 1.2, 0.2) - rrect(x - 1.35, 2.6, x + 1.35, C - 1.8, 0.2), y1 - 0.4, y1 + 1))
    for s in (-1, 1):
        for y in (-3.0, 3.0):
            cut.append(along_x(rrect(y - 2.0, 2.0, y + 2.0, C - 1.2, 0.2) - rrect(y - 1.4, 2.6, y + 1.4, C - 1.8, 0.2), *sorted((s * (W - 0.4), s * (W + 1)))))
    rng = np.random.default_rng(5)
    p = []
    x = -W + 2.3                                                                 # papers in stacks along the counter, some fanned
    for w, n, kind in ((3.0, 7, 0), (3.0, 4, 1), (2.9, 9, 0), (3.1, 5, 0), (3.0, 6, 1), (2.9, 3, 0)):
        for j in range(n):
            dx, dy, a = rng.uniform(-0.1, 0.1), rng.uniform(-0.12, 0.12), rng.uniform(-3, 3)
            p.append(box([-w / 2, -1.95, 0], [w / 2, 1.95, 0.32 if j < n - 1 else 0.4]).rotate([0, 0, a]).translate([x + w / 2 + dx, y0 + 2.75 + dy, C - 0.02 + 0.3 * j]))
        top = C + 0.3 * (n - 1) + 0.36
        p += [box([-1.15, 0.95, 0], [1.15, 1.4, 0.32]).translate([x + w / 2, y0 + 2.75, top]), box([-1.15, -1.4, 0], [-0.2, 0.55, 0.3]).translate([x + w / 2, y0 + 2.75, top])]
        p += [box([0.15, -1.4 + 0.7 * q, 0], [1.15, -1.0 + 0.7 * q, 0.3]).translate([x + w / 2, y0 + 2.75, top]) for q in range(3)]
        x += w + 0.72
    yb = y1 - 1.2                                                                # magazine rows on the back wall, each on its rail
    for r_, z in enumerate((C - 0.6, C + 3.0, C + 6.6)):
        p.append(along_x(poly([(yb + 0.02, z - 0.9), (yb + 0.02, z + 0.9), (yb - 0.95, z + 0.9), (yb - 0.95, z + 0.1)]), -W + 1, W - 1))
        xx = -W + 1.55
        while xx < W - 3.4:
            w = rng.uniform(1.75, 2.35)
            h = round(rng.uniform(2.35, 2.75), 1) + 0.02
            p.append(M.hull_points([(xx + a, yb + b, z + c) for a in (0, w) for b, c in ((0.05, 0.5), (-0.62, 0.5), (-0.62, 0.95), (0.05, 0.7 + h), (-0.2, 0.7 + h))]))
            t = 0.7 + h - 0.35                                                   # a title band across the cover
            f = lambda c: -0.62 + 0.42 * (c - 0.95) / (0.7 + h - 0.95)
            p.append(M.hull_points([(xx + a, yb + f(c) + b, z + c) for a in (0.25, w - 0.25) for c in (t - 0.5, t) for b in (0.1, -0.22)]))
            xx += w + 0.3
    m2 = [along_y(text_cs("PAPERS", 2.4, "serif", 0.05, 0.1).translate((0, H - 5.6)), y1 - 0.05, y1 + 0.4).mirror([1, 0, 0])]
    m2 += [along_y((rrect(-9.6, H - 7.1, 9.6, H - 2.0, 0.6) - rrect(-9.15, H - 6.65, 9.15, H - 2.45, 0.4)), y1 - 0.05, y1 + 0.4)]
    top = union([box([-W, y1 - 1.2, H - 0.1], [W, y1, H + 0.5])] + [box([s * W - (1.2 if s > 0 else 0), y0, H - 0.1], [s * W + (0 if s > 0 else 1.2), y1, H + 0.5]) for s in (-1, 1)])
    return union(m) - union(cut) + union(p + m2) + top


@solid
def news_roof():
    """The newsstand's roof: a hipped metal roof with standing seams, scalloped along the front, and the NEWS board."""
    W, y0, y1 = 15.4, -9.6, 7.6
    m = [box([-W, y0, 0], [W, y1, 1.0]), M.hull(union([box([-W + 0.3, y0 + 0.3, 0.9], [W - 0.3, y1 - 0.3, 1.1]), box([-W + 7.2, -1.2, 5.0], [W - 7.2, -0.8, 5.1])]))]
    seams = []
    for x in np.arange(-12.6, 12.7, 2.8):
        seams.append(box([x - 0.25, -20, 0], [x + 0.25, 20, 20]))
    for y in np.arange(-7.0, 6.0, 2.6):
        seams.append(box([-20, y - 0.25, 0], [20, y + 0.25, 20]))
    big = M.hull(union([box([-W + 0.1, y0 + 0.1, 0.9], [W - 0.1, y1 - 0.1, 1.4]), box([-W + 7.0, -1.3, 5.3], [W - 7.0, -0.7, 5.4])]))
    ends = lambda s: M.hull_points([(s * (W + 0.1), y0, 0), (s * (W + 0.1), y1, 0), (s * (W - 7.2), -1.0, 9), (s * (W + 0.1), y0, 9), (s * (W + 0.1), y1, 9)])
    e = ends(-1) + ends(1)
    m.append(big ^ (union(seams[:10]) - e))
    m.append(big ^ (union(seams[10:]) ^ e))
    m.append(along_x(circle((-1.0, 5.2), 0.62, 16), -W + 6.9, W - 6.9))
    board = cs_union([rrect(-9.4, 0, 9.4, 6.4, 0.3), circle((0, 6.0), 3.0, 48) ^ R(-9, 6, 9, 9)])
    m.append(along_y(board, y0 - 0.02, y0 + 1.5))
    m.append(along_y(board - board.offset(-0.42, JoinType.Miter), y0 - 0.42, y0))
    m.append(along_y(text_cs("NEWS", 3.0, "serif", 0.05, 0.2).translate((0, 1.65)), y0 - 0.42, y0 + 0.02))
    m.append(along_y(poly([polar(1.25 if k % 2 == 0 else 0.55, 90 + 36 * k, (0, 6.95)) for k in range(10)]), y0 - 0.42, y0 + 0.02))
    m += [M.hull(union([box([x - 0.45, y0 + 1.4, 0.9], [x + 0.45, y0 + 4.4, 1.2]), box([x - 0.45, y0 + 1.4, 0.9], [x + 0.45, y0 + 1.5, 5.4])])) for x in (-8.0, 0.0, 8.0)]
    val = cs_union([circle((x, 1.0), 0.72, 20) for x in np.arange(-W + 0.75, W, 1.5)]) ^ R(-W, 0.0, W, 1.0)
    m.append(along_x(cs_union([circle((y, 1.0), 0.72, 20) for y in np.arange(y0 + 0.8, y1, 1.5)]) ^ R(y0, 0.0, y1, 1.0), -W - 0.35, W + 0.35))
    m.append(along_y(val, y1 - 0.05, y1 + 0.35))
    A, a0, a1 = 13.2 + 0.15, -6.2 - 0.15, 6.2 + 0.15                             # a groove for the wall tops
    g = box([-A, a1 - 1.5, -0.1], [A, a1, 0.65]) + union([box([s * A - (1.5 if s > 0 else 0), a0, -0.1], [s * A + (0 if s > 0 else 1.5), a1, 0.65]) for s in (-1, 1)])
    return union(m) - g


@solid
def popcorn_cart():
    """A popcorn vendor's cart, its roof separate: two spoked wheels and prop legs, the panelled red body with its push
    bar, and the glass case full of popcorn."""
    C = COUNTER_Z
    L, D = 7.2, 3.6
    m = [box([-L, -D, 3.4], [L, D, C - 0.8]), box([-L - 0.35, -D - 0.35, C - 0.85], [L + 0.35, D + 0.35, C])]
    m += [along_x(poly([(s * D, C - 1.25), (s * (D + 0.35), C - 0.85), (s * D, C - 0.8), (s * (D - 0.2), C - 0.8), (s * (D - 0.2), C - 1.25)]), -L, L) for s in (-1, 1)]
    m += [along_y(poly([(s * L, C - 1.25), (s * (L + 0.35), C - 0.85), (s * L, C - 0.8), (s * (L - 0.2), C - 0.8), (s * (L - 0.2), C - 1.25)]), -D, D) for s in (-1, 1)]
    wx, wr = -0.6, 4.7
    m.append(box([wx - 4.3, -D + 0.6, 0], [wx + 4.3, D - 0.6, 3.5]))             # the coal chest between the wheels
    for x in (-L + 0.75, L - 0.75):                                              # a leg board across each end
        m.append(along_x(R(-D, 0, D, 3.5), x - 0.75, x + 0.75))
        m.append(along_x(R(-D - 0.25, 0, D + 0.25, 0.6), x - 0.85, x + 0.85))
    for s in (-1, 1):
        a, b = sorted((s * D, s * (D + 1.25)))
        m.append(_wheel(wx, wr, wr, 12, *sorted((s * (D + 0.3), s * (D + 1.25))), rim=0.7, hub=1.0, sp=0.6, a0=15.0, out=s))
        m.append(along_y(circle((wx, wr), 1.0, 32), a, b))
        m.append(along_y(R(wx - 0.6, 0, wx + 0.6, 3), *sorted((s * (D - 1), s * (D + 1.0)))))
    cut = []
    for s in (-1, 1):
        for x in (-5.9, 5.0):                                                    # side panels fore and aft of the wheel
            cut.append(along_y(rrect(x - 0.9, 4.3, x + 0.9 + (0.9 if x > 0 else 0), C - 1.7, 0.2), *sorted((s * (D - 0.35), s * (D + 1)))))
    price = text_cs("5¢", 2.6, "serif", 0.05, 0.0).scale((-1, 1)).translate((0, 5.0))                      # reads from outside, on the -x end
    cut += [along_x(rrect(-2.6, 4.4, 2.6, C - 1.8, 0.2) - price, -L - 1, -L + 0.4), along_x(rrect(-2.6, 4.4, 2.6, C - 1.8, 0.2) - rrect(-1.9, 5.1, 1.9, C - 2.5, 0.2), L - 0.4, L + 1)]
    for s in (-1, 1):                                                            # the push bar
        m.append(chain([(L - 0.5, s * 2.9, 5.2, 0.55), (L + 3.4, s * 2.9, 9.1, 0.5), (L + 4.4, s * 2.9, 9.4, 0.5)], 12))
    m.append(M.cylinder(5.8, 0.5, 0.5, 16).rotate([90, 0, 0]).translate([L + 4.4, 2.9, 9.4]))
    X, Y, z1 = 6.3, 3.1, C + 7.6                                                 # the glass case
    g = [box([-X, -Y, C - 0.02], [X, Y, z1])]
    pane = [along_y(rrect(x - 2.6, C + 1.0, x + 2.6, z1 - 0.9, 0.25), *sorted((s * (Y - 0.5), s * (Y + 1)))) for s in (-1, 1) for x in (-3.05, 3.05)]
    pane += [along_x(rrect(-2.3, C + 1.0, 2.3, z1 - 0.9, 0.25), *sorted((s * (X - 0.5), s * (X + 1)))) for s in (-1, 1)]
    corn = []
    rng = np.random.default_rng(8)
    for s in (-1, 1):                                                            # popcorn heaped behind the glass
        for x in (-3.05, 3.05):
            for q in range(46):
                u, z = rng.uniform(-2.45, 2.45), C + 1.0 + 3.6 * rng.uniform(0, 1) ** 1.0
                if z < C + 4.6 - 0.16 * u * u:
                    corn.append(M.sphere(rng.uniform(0.38, 0.52), 8).scale([1, 0.62, 1]).translate([x + u, s * (Y - 0.5), z]))
        for q in range(30):
            u, z = rng.uniform(-2.1, 2.1), rng.uniform(C + 1.0, C + 4.4)
            corn.append(M.sphere(rng.uniform(0.38, 0.52), 8).scale([0.62, 1, 1]).translate([s * (X - 0.5), u, z]))
    g = union(g) - union(pane) + (union(corn) ^ union(pane))
    plug = box([-X + 0.8, -Y + 0.8, z1 - 0.1], [X - 0.8, Y - 0.8, z1 + 0.7])
    return union(m) - union(cut) + g + plug


@solid
def popcorn_roof():
    """The popcorn cart's roof: a barrel top with ribs, a scalloped edge, POPCORN down both sides and the stove pipe."""
    L, D = 8.2, 4.6
    m = [box([-L, -D, 0], [L, D, 0.9]), along_x(poly([(D * math.cos(t) * 0.97, 0.85 + 2.6 * math.sin(t)) for t in np.linspace(0, math.pi, 41)]), -L + 0.2, L - 0.2)]
    m += [along_x(poly([(D * math.cos(t), 0.85 + 2.95 * math.sin(t)) for t in np.linspace(0, math.pi, 41)]), x - 0.3, x + 0.3) for x in np.arange(-7.6, 7.7, 1.9)]
    m += [along_y(cs_union([circle((x, 0.9), 0.62, 18) for x in np.arange(-L + 0.68, L, 1.366)]) ^ R(-L, 0, L, 0.9), *sorted((s * D, s * (D + 0.35)))) for s in (-1, 1)]
    m += [along_x(cs_union([circle((y, 0.9), 0.62, 18) for y in np.arange(-D + 0.65, D, 1.32)]) ^ R(-D, 0, D, 0.9), *sorted((s * L, s * (L + 0.35)))) for s in (-1, 1)]
    b = rrect(-7.1, 0.5, 7.1, 3.9, 0.7)
    for s in (-1, 1):
        t = text_cs("POPCORN", 1.7, "grotesque", 0.05, 0.05).translate((0, 1.35))
        t = t if s < 0 else t.scale((-1, 1))
        m += [along_y(b, *sorted((s * (D - 1.0), s * (D + 0.1)))), along_y(cs_union([t, b - b.offset(-0.36, JoinType.Miter)]), *sorted((s * (D + 0.05), s * (D + 0.5))))]
    m.append(rev_z([(0, 2.6), (1.15, 2.6), (1.15, 3.6), (0.8, 4.0), (0.8, 5.6), (1.35, 6.15), (1.35, 6.5), (0.3, 7.2), (0, 7.2)], 24).translate([3.8, 0, 0]))
    X, Y = 6.3 - 0.8 + 0.15, 3.1 - 0.8 + 0.15
    return union(m) - box([-X, -Y, -0.1], [X, Y, 0.85])


@solid
def barber_pole():
    """A barber pole that stands against a shop front, lying on its flat back: the enamelled pedestal, the striped drum
    between its collars and the globe."""
    zc = 1.9
    lim = lambda m, z: m ^ box([-50, -50, 0], [50, 90, z])
    turn = lambda pts: rev_z(pts, 72).rotate([-90, 0, 0]).translate([0, 0, zc])
    white = turn([(0, 0), (3.5, 0), (3.5, 1.2), (2.9, 1.8), (2.5, 3.2), (2.1, 4.8), (2.1, 5.6), (2.65, 6.1), (2.65, 21.0), (2.1, 21.5), (2.1, 22.2), (1.6, 22.6), (1.6, 23.0)] + [(2.55 * math.cos(t), 25.0 + 2.55 * math.sin(t)) for t in np.linspace(-0.85, math.pi / 2, 16)] + [(0, 27.55)])
    red = turn([(2.0, 0.0), (3.9, 0.0), (3.9, 0.9), (3.4, 1.3), (2, 1.3)]) + turn([(1.5, 5.8), (3.15, 5.8), (3.15, 7.3), (2.0, 7.3)]) + turn([(1.5, 19.8), (3.15, 19.8), (3.15, 21.3), (2.0, 21.3)]) + turn([(1.2, 22.3), (2.3, 22.3), (2.3, 23.0), (1.2, 23.0)])
    sec = cs_union([poly([(0, 0)] + [polar(3.12, a0 + a) for a in np.linspace(0, 88, 12)]) for a0 in (0, 180)])
    helix = sec.extrude(12.7, 64, -360.0 * 12.7 / 9.5).rotate([-90, 0, 0]).translate([0, 7.2, zc])
    foot = along_y(R(-3.5, 0, 3.5, 2.0), 0, 1.2)
    return lim(white + foot, ENAMEL_Z) + lim(red + helix, ENAMEL_Z + 0.7) + ext_z(circle((0, 25.0), 1.0, 32) - circle((0, 25), 0.55, 24), ENAMEL_Z - 0.02, ENAMEL_Z + 0.4)


@solid
def penny_scale():
    """A penny weighing scale, lying on its back: the enamelled case with its dial, the coin slot, the weight card and
    the ribbed platform you stand on."""
    z = ENAMEL_Z
    out = poly([(-3.6, 0), (3.6, 0), (3.6, 1.7), (2.2, 2.6), (1.75, 11.2), (2.4, 12.2)] + [polar(3.75, a, (0, 15.6)) for a in np.linspace(-50, 230, 29)] + [(-2.4, 12.2), (-1.75, 11.2), (-2.2, 2.6), (-3.6, 1.7)])
    m = [ext_z(out, 0, z), ext_z(circle((0, 19.5), 0.9, 20), 0.6, 2.6) + ext_z(circle((0, 19.5), 0.9, 20) ^ R(-0.6, 18, 0.6, 21), 0, 1)]
    dial = [circle((0, 15.6), 3.3, 72) - circle((0, 15.6), 2.92, 72), bar(polar(-0.7, 55, (0, 15.6)), polar(2.1, 55, (0, 15.6)), 0.42), circle((0, 15.6), 0.5, 20)]
    dial += [bar(polar(2.25, a, (0, 15.6)), polar(3.0, a, (0, 15.6)), 0.34) for a in np.arange(-40, 221, 26)]
    t = [text_cs("1¢", 2.4, "grotesque", 0.05, -0.1).translate((-0.0, 7.6)), rrect(-1.15, 3.6, 1.15, 6.6, 0.2) - rrect(-0.8, 3.95, 0.8, 6.25, 0.15), R(-0.5, 5.4, 0.5, 5.75), R(-0.5, 4.6, 0.3, 4.95)]
    m.append(ext_z(cs_union(dial + t), z - 0.02, z + 0.4))
    m.append(box([-3.6, 0, 0], [3.6, 1.7, 9.4]))
    m += [box([-3.0, 1.6, zz], [3.0, 1.95, zz + 0.4]) for zz in np.arange(4.8, 9.0, 0.8)]
    return union(m)


@solid
def city_bench():
    """A city bench: three cast concrete piers on their footing, oak seat boards and a leaning back."""
    L = 18.4
    m = [ext_z(rrect(-L / 2, -3.5, L / 2, 3.5, 0.5), 0, 0.6)]
    pier = poly([(-2.6, 0.5), (2.6, 0.5), (2.6, 1.2), (1.9, 1.9), (1.9, 2.7), (2.9, 3.7), (2.9, SEAT_Z), (-2.9, SEAT_Z), (-2.9, 3.7), (-1.9, 2.7), (-1.9, 1.9), (-2.6, 1.2)])
    xs = (-7.6, 0.0, 7.6)
    m += [along_x(pier, x - 0.75, x + 0.75) for x in xs]
    cut = [along_x(circle((0, 2.3), 0.7, 24), *sorted((x + s * 0.4, x + s * 1.0))) for x in xs for s in (-1, 1)]
    w = []
    for k, y in enumerate((-2.55, -1.3, -0.05, 1.2)):                            # seat boards
        w.append(along_x(R(y - 0.52, SEAT_Z - 0.02, y + 0.52, SEAT_Z + 1.0), -L / 2 + 0.3, L / 2 - 0.3))
    back = lambda z0, z1, d0, d1: poly([(2.05 + 0.24 * (z - SEAT_Z) + d, z) for z, d in ((z0, d0), (z0, d1), (z1, d1), (z1, d0))])
    w += [along_x(back(SEAT_Z - 0.02, SEAT_Z + 6.4, 0.0, 0.9), x - 0.55, x + 0.55) for x in xs]
    w += [along_x(back(z, z + 1.35, -0.75, 0.05), -L / 2 + 0.3, L / 2 - 0.3) for z in (SEAT_Z + 1.7, SEAT_Z + 3.45, SEAT_Z + 5.2)]
    w += [bolt_z(x, y, SEAT_Z + 0.95, 0.24, 0.3) for x in xs for y in (-2.55, -1.3, -0.05, 1.2)]
    w += [M.hull(union([along_x(R(2.0, SEAT_Z - 0.02, 2.95, SEAT_Z + 0.05), x - 0.55, x + 0.55), along_x(R(2.3, SEAT_Z + 1.4, 3.2, SEAT_Z + 1.5), x - 0.55, x + 0.55)])) for x in xs]
    return union(m) - union(cut) + union(w)


@solid
def litter_basket():
    """A cast-iron litter basket: sixteen flared straps on a footed ring, held by three hoops."""
    m = [rev_z([(0, 0), (3.15, 0), (3.15, 0.7), (2.75, 1.0), (0, 1.0)], 64)]
    prof = smooth([(2.35, 0.8), (2.35, 3.4), (2.45, 6.0), (2.75, 8.0), (3.2, 9.4)], 5)
    n = 16
    for k in range(n):
        for (r0, z0), (r1, z1) in zip(prof, prof[1:] + [(3.3, 9.6)]):
            m.append(M.hull_points([(r + d, w, z) for r, z in ((r0, z0), (r1, z1)) for d in (-0.38, 0.38) for w in (-0.36, 0.36)]).rotate([0, 0, 360 * k / n]))
    hoop = lambda r, z, h, t: rev_z([(r - t, z), (r + t, z), (r + t, z + h), (r - t, z + h)], 64)
    m += [hoop(2.38, 2.6, 0.7, 0.46), hoop(2.5, 6.2, 0.7, 0.46), rev_z([(2.75, 9.2), (3.55, 9.2), (3.7, 9.45), (3.7, 9.8), (3.4, 10.0), (3.0, 10.0), (2.75, 9.7)], 64)]
    return union(m)


def _grow(o, d):
    return o.offset(d, JoinType.Round, circular_segments=72)


def _trough_cs(l, w, r=3.3):
    """The trough's plan: a rectangle with well rounded ends."""
    return _grow(R(-l + r, -w + r, l - r, w - r), r)


@solid
def horse_trough():
    """A granite horse trough and drinking fountain: the round-ended trough with its moulded lip, the fountain block with
    a lion's-head spout over the water, a basin for people on its street face and a low bowl for dogs."""
    L, W, H = 9.6, 4.1, 6.2
    o = _trough_cs(L, W)
    m = [ext_z(_grow(o, 0.5), 0, 0.9), ext_z(_grow(o, 0.2), 0.85, 1.3), ext_z(_grow(o, -0.25), 1.2, H - 0.9), ext_z(_grow(o, 0.1), H - 0.95, H - 0.55), ext_z(_grow(o, 0.3), H - 0.6, H)]
    inner = _grow(o, -1.1)
    cut = [ext_z(inner ^ R(-99, -99, L - 3.4, 99), H - 1.7, H + 1)]
    for s in (-1, 1):                                                            # sunk panels with a boss along the sides
        for x in (-5.0, 0.4):
            cut.append(along_y(rrect(x - 2.2, 1.9, x + 2.2, H - 1.6, 0.3) - circle((x, 3.25), 0.85, 28), *sorted((s * (W - 0.6), s * (W + 1)))))
    fx, hw = L + 0.2, 3.1                                                        # the fountain block
    blk = lambda h, z0, z1: box([fx - h, -h, z0], [fx + h, h, z1])
    m += [blk(hw + 0.5, 0, 1.0), blk(hw + 0.2, 0.9, 1.5), blk(hw, 1.4, 14.0)]
    m += [M.hull(union([blk(hw, 13.4, 13.5), blk(hw + 0.55, 13.95, 14.0)])), blk(hw + 0.55, 13.95, 14.7), M.hull(union([blk(hw + 0.2, 14.6, 14.7), blk(0.9, 16.4, 16.5)]))]
    m.append(rev_z([(0, 16.3), (0.8, 16.3), (0.6, 16.7), (1.15, 17.5), (0.9, 18.4), (0.35, 19.1), (0, 19.2)], 28).translate([fx, 0, 0]))
    cut += [along_y(rrect(fx - 2.6, 8.0, fx + 2.6, 12.8, 0.2) - text_cs("1908", 1.6, "grotesque", 0.04, -0.12).translate((fx, 9.6)), hw - 0.4, hw + 1).mirror([1, 0, 0]).translate([2 * fx, 0, 0])]
    cut.append(along_x(rrect(-2.2, 7.6, 2.2, 12.8, 0.2), fx + hw - 0.4, fx + hw + 1))
    # the lion's head over the trough (looking -x)
    hx = fx - hw
    lion = [boss_x(hx + 0.02, 0, 10.6, 1.65, -0.6, 24), M.sphere(1.05, 18).translate([hx - 0.6, 0, 10.7]), M.hull(union([M.sphere(0.6, 14).translate([hx - 1.3, 0, 10.35]), M.sphere(0.55, 14).translate([hx - 0.4, 0, 9.4])]))]
    lion += [M.sphere(0.4, 10).translate([hx - 0.75, s * 0.85, 11.5]) for s in (-1, 1)]
    lion += [M.hull(union([M.sphere(0.42, 10).translate([hx - 0.35, *(1.5 * np.array([math.cos(a), math.sin(a)]) + np.array([0, 10.6]))]), M.sphere(0.3, 10).translate([hx, *(1.35 * np.array([math.cos(a), math.sin(a)]) + np.array([0, 10.3]))])])) for a in np.arange(0, 2 * math.pi, math.pi / 6)]
    lion.append(chain([(hx - 1.2, 0, 10.1, 0.42), (hx - 1.35, 0, 9.3, 0.36)], 10))
    m += lion
    # the people's basin on the street face (-y): a half bowl on its corbel, under a spout
    bowl = rev_z([(0, 4.8), (0.5, 5.0), (2.3, 7.0), (2.45, 7.2), (2.45, 7.8), (0, 7.8)], 40) - rev_z([(0, 7.0), (1.7, 7.5), (1.85, 9), (0, 9)], 40)
    m.append((bowl ^ box([-9, -9, 0], [9, 0.3, 20])).translate([fx, -hw, 0]))
    cut.append(along_y(cs_union([R(fx - 1.6, 8.4, fx + 1.6, 11.2), circle((fx, 11.2), 1.6, 40)]), -hw - 1, -hw + 0.45))
    late = [boss_y(fx, -hw + 0.46, 10.4, 0.55, -1.0, 16)]
    dog = rev_z([(0, 0), (2.1, 0), (2.1, 1.5), (1.9, 1.8), (1.45, 1.8), (1.2, 1.1), (0, 1.0)], 40).translate([fx, -hw - 2.0, 0])
    return union(m) - union(cut) + union(late) + dog


@solid
def trough_water():
    """The water for the horse trough: a rippled slab that drops into it."""
    o = _grow(_trough_cs(9.6, 4.1), -1.25) ^ R(-99, -99, 9.6 - 3.55, 99)
    m = ext_z(o, 0, 1.0)
    rip = [rev_z([(r - 0.25, 0.9), (r + 0.25, 0.9), (r + 0.1, 1.2), (r - 0.1, 1.2)], 48).translate([4.4, 0, 0]) for r in (0.9, 2.0, 3.3, 4.8, 6.5, 8.4, 10.6)]
    return m + (union(rip) ^ ext_z(o.offset(-0.1), 0, 3))


@solid
def box_tree():
    """A slatted planter box with ball corners, a clipped spiral box tree growing in it."""
    h, z1 = 3.3, 5.3
    m = [box([-h + 0.5, -h + 0.5, 0], [h - 0.5, h - 0.5, z1 - 0.1])]
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.append(box([sx * (h - 0.5) - 0.5, sy * (h - 0.5) - 0.5, 0], [sx * (h - 0.5) + 0.5, sy * (h - 0.5) + 0.5, 5.0]))
            m.append(rev_z([(0, 4.9), (0.42, 4.9), (0.42, 5.05), (0.55, 5.35), (0.5, 5.7), (0.25, 5.9), (0, 5.95)], 16).translate([sx * (h - 0.5), sy * (h - 0.5), 0]))
    cut = []
    for k in range(4):
        m.append(union([box([-h + 0.5, -h + 0.05, 0.0], [h - 0.5, -h + 0.6, 1.1]), box([-h + 0.5, -h + 0.05, 3.9], [h - 0.5, -h + 0.6, 4.8])]).rotate([0, 0, 90 * k]))
        cut += [box([x - 0.1, -h - 1, 1.1], [x + 0.1, -h + 0.75, 3.9]).rotate([0, 0, 90 * k]) for x in np.arange(-1.8, 1.9, 0.72)]
    soil = rev_z([(0, 5.0), (2.55, 5.0), (2.3, 5.5), (1.9, TUB_Z), (0, TUB_Z)], 32)
    H, turns, n = 13.4, 3.0, 84                                                  # the tree: a ridge wound up a tapering stem
    ridge = []
    for k in range(n):
        t = k / (n - 1)
        r, off = 1.75 * (1 - t) + 0.55 * t, 0.95 * (1 - t) + 0.1 * t
        p = polar(off, 360.0 * turns * t)
        ridge.append(rev_z([(0, -r), (r, 0), (0.8 * r, 0.35 * r), (0, 0.6 * r)], 14).translate([p[0], p[1], TUB_Z + 1.6 + (H - 2.6) * t]))
    tree = union([M.batch_hull([p, q]) for p, q in zip(ridge, ridge[1:])]) + rev_z([(0, TUB_Z - 0.5), (1.6, TUB_Z - 0.5), (1.6, TUB_Z + 0.4), (0.4, TUB_Z + H - 1.5), (0, TUB_Z + H - 1.4)], 20)
    rng = np.random.default_rng(3)
    amp = rng.uniform(0, 6.28, 6)

    def leaf(p):
        q = np.array(p)
        w = np.sin(9.0 * q[:, 0] + amp[0]) * np.sin(8.0 * q[:, 2] + amp[1]) + np.sin(8.5 * q[:, 1] + amp[2]) * np.sin(9.5 * q[:, 2] + amp[3])
        r = np.hypot(q[:, 0], q[:, 1]) + 1e-6
        k = 1 + np.where(q[:, 2] > TUB_Z + 0.3, 0.09 * w, 0) / np.maximum(r, 0.6)
        q[:, 0] *= k
        q[:, 1] *= k
        return q
    tree = tree.refine_to_length(0.4).warp_batch(leaf)
    return union(m) - union(cut) + soil + (tree ^ box([-20, -20, TUB_Z - 0.02], [20, 20, 60]))


# ------------------------------------------------------------------ the scene

def _bricks(x0, y0, x1, y1, z, h=1.0, bl=2.7, bw=1.3):
    """A brick sidewalk in running bond, its joints 0.2 mm wide and sunk 0.2 mm."""
    j = []
    for r in range(int((y1 - y0) / bw) + 1):
        y = y0 + r * bw
        j.append(R(x0, y - 0.1, x1, y + 0.1))
        j += [R(x - 0.1, y, x + 0.1, y + bw) for x in np.arange(x0 + (bl / 2 if r % 2 else 0), x1, bl)]
    return box([x0, y0, z - h], [x1, y1, z]) - ext_z(cs_union(j), z - 0.2, z + 1)


def scene_mainstreet():
    """The sidewalk on Main Street, early on a market day."""
    s = {}
    x0, x1, y0, y1, P = -76.0, 76.0, -13.0, 30.0, 2.0
    F._put(s, "brick_walk", _bricks(x0, y0 + 2.0, x1, y1, P))
    F._put(s, "kerb", box([x0, y0, 0.0], [x1, y0 + 1.95, P + 0.05]) - union([box([x - 0.12, -99, 1.4], [x + 0.12, 0, 9]) for x in np.arange(x0 + 15.2, x1 - 1, 15.2)]))
    F._put(s, "street", box([x0 - 5, y0 - 30, 0.0], [x1 + 5, y0 - 0.01, 0.35]))
    F._put(s, "street_line", union([box([x, y0 - 26.6, 0.3], [x + 12, y0 - 25.4, 0.42]) for x in np.arange(x0 + 2, x1 - 8, 21.0)]))
    red = ("Light Gray", (PAD_Z, "Red"))
    # along the kerb
    show_at(s, horse_trough(), "Light Gray", None, -58.0, -4.5, P)
    show_at(s, trough_water(), "Dark Blue", None, -58.0, -4.5, P + 4.5)
    for x in (-30.0, -13.0, 4.0, 21.0):
        show_at(s, parking_meter(), "Silver", None, x, -8.0, P, stand=True)
    show_at(s, hydrant_dome(), *red, 29.5, -6.0, P)
    show_at(s, post_clock(), "Mistletoe Green", None, 44.0, -3.5, P)
    for k in range(4):
        d = clock_dial().rotate([90, 0, 0]).translate([0, -CLK_W + 1.15, 0]).rotate([0, 0, 90 * k])
        a = math.radians(90 * k)
        n = (math.sin(a), -math.cos(a), 0.0)                                     # the way this dial looks
        hi, lo = d.split_by_plane(n, CLK_W - 1.15 + DIAL_Z + 1e-3)
        F._put(s, "Black", lo.translate([44.0, -3.5, P + CLK_C]))
        F._put(s, "Ivory White", hi.translate([44.0, -3.5, P + CLK_C]))
    show_at(s, fire_alarm(), *red, 61.0, -5.5, P)
    show_at(s, hydrant_fluted(), *red, 71.5, -5.5, P)
    # along the shop fronts
    show_at(s, box_tree(), "Cocoa Brown", (TUB_Z, "Mistletoe Green"), -71.0, 24.0, P)
    show_at(s, city_bench(), "Light Gray", (SEAT_Z, "Caramel"), -56.0, 24.0, P)
    show_at(s, litter_basket(), "Mistletoe Green", None, -41.0, 24.5, P)
    show_at(s, newsstand(), "Mistletoe Green", (COUNTER_Z, "Ivory White"), -16.0, 20.5, P)
    show_at(s, news_roof(), "Red", None, -16.0, 20.5, P + 23.0)
    show_at(s, popcorn_cart(), "Red", (COUNTER_Z, "Sunflower Yellow"), 17.0, 15.0, P)
    show_at(s, popcorn_roof(), "Red", None, 17.0, 15.0, P + COUNTER_Z + 7.6)
    show_at(s, barber_pole(), "White", (ENAMEL_Z, "Red"), 37.0, 29.5, P, stand=True)
    show_at(s, penny_scale(), "White", (ENAMEL_Z, "Red"), 50.0, 29.5, P, stand=True)
    show_at(s, mailbox(), "Dark Blue", None, 64.5, 21.0, P)
    show_at(s, mailbox(), "Dark Blue", None, 72.2, 21.0, P)
    show_at(s, box_tree(), "Cocoa Brown", (TUB_Z, "Mistletoe Green"), 27.5, 25.5, P, 90)
    show_at(s, hydrant_dome(), *red, -71.5, 8.0, P)
    return s


STANDINS = {"brick_walk": ["#8E5A48", 0.92, 0.0], "kerb": ["#A9A59C", 0.92, 0.0], "street": ["#4A4A4C", 0.95, 0.0], "street_line": ["#D9D3C0", 0.9, 0.0]}
SCENES = {"mainstreet": scene_mainstreet}
