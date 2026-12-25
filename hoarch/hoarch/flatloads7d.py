"""Flatcar loads: the trades batch, continued (LOADS_TRADES.md): the mill and the crusher house. Made for the
0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no maker's marks."""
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
from .flatloads7 import above, blocked_y, rivets
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


# ================================================================== 10. stamp mill
SM_H = 2.4
SM_W = 8.4                   # half the width between a battery's posts
SM_G = 0.15                  # the ironwork's clearance between them


@solid
def battery_frame():
    """A stamp battery's timber frame on its sills: the two battery posts, the planked back between them, the knee
    braces behind, the cap, all through-bolted. The ironwork stands in it, its back against the planks."""
    h = SM_H
    parts, cuts = [], []
    parts += [box([x - 1.6, -9.6, 0.0], [x + 1.6, 11.6, h]) for x in (-9.6, 0.0, 9.6)]                                 # sills
    parts += [box([-11.6, y - 1.5, 0.0], [11.6, y + 1.5, h]) for y in (-8.1, -2.4, 3.6, 10.1)]
    parts.append(box([-11.2, -6.4, 0.0], [11.2, 2.4, h]))
    zt = h + 27.6
    for s in (-1, 1):
        a, b = sorted((s * SM_W, s * (SM_W + 2.6)))
        parts.append(box([a, -2.6, h - 0.01], [b, 2.2, zt]))                     # battery posts
        parts.append(along_x(poly([(2.1, h - 0.01), (11.2, h - 0.01), (11.2, h + 1.0), (9.4, h + 1.6), (2.1, h + 16.4), (2.1, h + 13.2), (6.9, h + 3.2), (5.2, h + 1.6), (2.1, h + 1.6)]), a + 0.35, b - 0.35))   # knee braces
        parts += [bolt_x(s * (SM_W + 2.6), y, z, s, 0.4) for y, z in ((-1.4, h + 3.0), (1.0, h + 6.0), (-0.2, h + 14.6), (-0.2, h + 22.4), (-0.2, h + 26.0))]
        parts += [bolt_z(s * (SM_W + 1.3), -1.6, zt, 0.4, 0.35), bolt_z(s * (SM_W + 1.3), 1.2, zt, 0.4, 0.35), bolt_z(s * 9.6, 9.9, h + 1.2, 0.35, 0.5)]
    parts.append(box([-SM_W - 0.1, 0.0, h - 0.01], [SM_W + 0.1, 2.0, h + 25.6])) # planked back
    for z in np.arange(h + 2.6, h + 25.0, 2.55):
        cuts += [box([-SM_W, 1.75, z - 0.11], [SM_W, 9.0, z + 0.11]), box([-SM_W, -0.01, z - 0.11], [SM_W, 0.2, z + 0.11])]
    parts += [box([x - 0.9, 1.9, h - 0.01], [x + 0.9, 3.0, h + 25.0]) for x in (-3.4, 3.4)]                             # battens behind
    parts += [bolt_y(x, 3.0, z, 1, 0.3) for x in (-3.4, 3.4) for z in np.arange(h + 1.4, h + 25, 2.55)]
    return union(parts) - union(cuts)


@solid
def battery_iron():
    """Five stamps and their mortar box, lying on their back to print: the box with its screen and lip, the bosses and
    shoes, the stems running up through their two guides, the tappets, and the cam shaft with its five double cams."""
    W = SM_W - SM_G
    parts, cuts = [box([-W, 0.0, 0.0], [W, 24.6, 0.8])], []
    parts.append(M.hull(union([box([-W, 0.0, 0.0], [W, 1.4, 5.2]), box([-W, 0.0, 0.0], [W, 8.4, 3.0])])))              # mortar box
    parts.append(box([-W, 0.0, 0.0], [W, 1.2, 5.8]))
    parts.append(box([-W, 7.6, 0.0], [W, 8.8, 3.6]))
    scr = lambda a, b, u, v, d0, d1: M.hull_points([(x, y, 5.2 - (y - 1.4) * (2.2 / 7.0) + d) for x in (a, b) for y in (u, v) for d in (d0, d1)])
    cuts.append(scr(-6.4, 6.4, 2.4, 6.9, -0.45, 2.0))                            # the screen in its frame
    parts.append(scr(-6.4, 6.4, 2.4, 6.9, -0.9, -0.44))
    bars = [scr(x - 0.11, x + 0.11, 2.4, 6.9, -0.5, -0.2) for x in np.arange(-6.0, 6.1, 0.6)] + [scr(-6.4, 6.4, y - 0.11, y + 0.11, -0.5, -0.2) for y in np.arange(2.9, 6.8, 0.6)]
    bars += [bolt_z(x, y, 5.2 - (y - 1.4) * (2.2 / 7.0) - 0.05, 0.26, 0.35) for x in (-7.2, -3.6, 0.0, 3.6, 7.2) for y in (1.9, 7.25)]
    lift = (0.0, 1.5, 0.4, 2.1, 0.9)
    xs = [(k - 2) * 3.05 for k in range(5)]
    zc = 1.35
    round_y = lambda x, r, y0, y1: along_y(cs_union([circle((x, zc), r, 32), CS.square((2 * r * 0.72, zc)).translate((x - r * 0.72, 0.0))]), y0, y1)
    for x, up in zip(xs, lift):
        parts.append(round_y(x, 0.55, 8.0, 26.6))                                # stem
        parts += [round_y(x, 1.2, 8.7 + up, 10.9 + up), round_y(x, 1.0, 8.6, 11.4 + up)]                              # boss head and shoe
        parts += [round_y(x, 1.1, 17.6 + up, 19.5 + up), round_y(x, 1.22, 17.6 + up, 18.0 + up), round_y(x, 1.22, 19.1 + up, 19.5 + up)]          # tappet
        vee = poly([(14.85, 0.0), (16.75, 0.0), (16.75, 1.5), (24.0, 8.75), (7.6, 8.75), (14.85, 1.5)])                # the web under a cam opens at 45 degrees
        cam = [circle((15.8, 3.3), 1.35, 32), CS.square((1.9, 3.3)).translate((14.85, 0.0))]
        for a in (20 + 30 * up, 200 + 30 * up):                                  # its two arms, each webbed down to the block
            arm = CS.hull(cs_union([circle(polar(0.6, a, (15.8, 3.3)), 0.7, 16), circle(polar(2.1, a - 12, (15.8, 3.3)), 0.42, 12)]))
            cam.append(arm + (CS.hull(arm + CS.square((1.9, 0.1)).translate((14.85, 1.4))) if a > 180 else CS()))
        parts.append(along_x(cs_union(cam) ^ vee, x + 0.62, x + 1.5))
    for y0, y1 in ((11.9, 13.7), (22.0, 24.0)):                                  # guides
        parts.append(box([-W, y0, 0.0], [W, y1, 2.5]))
        parts += [bolt_z((a + b) / 2, (y0 + y1) / 2, 2.5, 0.35, 0.4) for a, b in zip([xs[0] - 3.05] + xs, xs + [xs[-1] + 3.05])]
        cuts += [box([x - 0.08, y0 - 0.1, 2.3], [x + 0.08, y1 + 0.1, 3.0]) for x in xs]
    parts.append(cyl_x(-W, W, 15.8, 3.3, 0.75, 32))                              # cam shaft in its bearings
    for s in (-1, 1):
        a, b = sorted((s * (W - 1.0), s * W))
        parts.append(box([a, 14.2, 0.0], [b, 17.4, 3.4]))
        parts.append(along_x(circle((15.8, 3.3), 1.35, 32) ^ above(3.0), a, b))
    return union(parts) - union(cuts) + union(bars)


@solid
def bull_wheel():
    """A wooden bull wheel lying on its crib: the rim built up in rings of sawn segments, eight arms let into it, the
    iron hub plates with their bolts and the keyed bore."""
    h = SM_H
    parts, cuts = [_plank_skid(22.6, 22.6, h, plank=2.85)], []
    R = 10.9
    parts.append(rev_z([(9.0, h - 0.01), (R, h - 0.01), (R, h + 4.2), (9.0, h + 4.2)], 192))
    for j in range(5):                                                           # laminations: joints break from ring to ring
        z = h + 0.84 * j
        if j:
            cuts += [cut_ring(R - 0.14, R + 1, z - 0.06, z + 0.06, 192)]
        cuts += [box([R - 0.16, -0.07, z], [R + 1, 0.07, z + 0.84]).rotate([0, 0, 45 * k + 22.5 * (j % 2)]) for k in range(8)]
    cuts += [box([8.9, -0.08, h + 4.05], [R + 0.1, 0.08, h + 5]).rotate([0, 0, 45 * k]) for k in range(8)] + [cut_ring(9.9, 10.05, h + 4.08, h + 5, 128)]
    for k in range(8):
        a = 45 * k + 22.5
        parts.append(box([1.5, -0.75, h - 0.01], [9.1, 0.75, h + 2.8]).rotate([0, 0, a]))
        parts += [bolt_z(8.4, 0.0, h + 2.8, 0.35, 0.4).rotate([0, 0, a]), bolt_z(9.45, 0.0, h + 4.2, 0.28, 0.3).rotate([0, 0, a])]
    parts.append(rev_z([(0.0, h - 0.01), (3.3, h - 0.01), (3.3, h + 3.5), (1.9, h + 3.5), (1.9, h + 5.4), (1.0, h + 5.4), (1.0, h + 1.0), (0.0, h + 1.0)], 64))
    parts += [bolt_z(*polar(2.65, 45 * k + 22.5), h + 3.5, 0.32, 0.4) for k in range(8)]
    cuts.append(box([0.8, -0.22, h + 3.0], [1.4, 0.22, h + 6]))
    return union(parts) - union(cuts)


@solid
def stamp_spares():
    """The mill's loose iron on a pallet: the ore feeder with its hopper, a row of new shoes and dies, four spare cams
    leaning in a stack, a crate of tappets."""
    h = SM_H
    parts, cuts = [_plank_skid(20.0, 22.6, h, plank=2.85)], []
    x0, y0 = -4.4, -5.6                                                          # feeder: hopper on its frame, the roller under it
    parts.append(box([x0 - 4.2, y0 - 4.0, h - 0.01], [x0 + 4.2, y0 + 4.0, h + 3.6]))
    arch = lambda x: poly([(x - 1.3, h + 0.6), (x + 1.3, h + 0.6), (x + 1.3, h + 1.6), (x, h + 2.9), (x - 1.3, h + 1.6)])
    cuts += [along_y(arch(x0 + dx), ya, yb) for dx in (-2.0, 2.0) for ya, yb in ((y0 - 9, y0 - 3.4), (y0 + 3.4, y0 + 9))]
    parts.append(M.hull(union([box([x0 - 2.4, y0 - 2.4, h + 3.5], [x0 + 2.4, y0 + 2.4, h + 3.6]), box([x0 - 4.8, y0 - 4.8, h + 8.0], [x0 + 4.8, y0 + 4.8, h + 9.0])])))
    parts.append(box([x0 - 4.8, y0 - 4.8, h + 8.9], [x0 + 4.8, y0 + 4.8, h + 10.6]))
    parts.append(M.hull(union([box([x0 - 4.8, y0 - 4.8, h + 9.9], [x0 + 4.8, y0 + 4.8, h + 10.0]), box([x0 - 5.1, y0 - 5.1, h + 10.3], [x0 + 5.1, y0 + 5.1, h + 10.7])])))
    cuts.append(M.hull(union([box([x0 - 1.6, y0 - 1.6, h + 5.4], [x0 + 1.6, y0 + 1.6, h + 5.5]), box([x0 - 4.2, y0 - 4.2, h + 8.4], [x0 + 4.2, y0 + 4.2, h + 12.0])])))
    parts += [bolt_y(x0 + dx, y0 + s * 4.8, h + 9.4, s, 0.2) for dx in np.arange(-4.2, 4.3, 1.4) for s in (-1, 1)]
    for i in range(3):                                                           # shoes and dies standing in rows
        for j in range(4):
            x, y = 3.0 + 2.7 * i, -9.4 + 2.7 * j
            parts.append(rev_z([(0.0, h - 0.01), (1.15, h - 0.01), (1.15, h + 1.9), (0.8, h + 2.3), (0.55, h + 3.4), (0.0, h + 3.4)], 28).translate([x, y, 0]) if i < 2 else
                         (M.cylinder(1.5, 1.2, 1.2, 8).rotate([0, 0, 22.5]).translate([x, y, h - 0.01]) + M.cylinder(2.3, 0.95, 0.95, 24).translate([x, y, h - 0.01])))
    for k in range(4):                                                           # cams lying in a stack
        c = [circle((0, 0), 1.35, 32)] + [CS.hull(cs_union([circle(polar(0.6, a), 0.8, 16), circle(polar(3.2, a - 16), 0.5, 12)])) for a in (0, 180)]
        m = ext_z(cs_union(c), 0.0, 0.95)
        if k == 3:
            m = m - M.cylinder(3, 0.6, 0.6, 20).translate([0, 0, 0.5])           # the top one's bore
        parts.append(m.rotate([0, 0, 24 * (k % 2)]).translate([-4.2, 5.8, h - 0.01 + 0.93 * k]))
    cx, cy = 5.2, 6.8                                                            # crate of tappets
    parts.append(box([cx - 4.0, cy - 3.0, h - 0.01], [cx + 4.0, cy + 3.0, h + 3.6]) - box([cx - 3.6, cy - 2.6, h + 1.0], [cx + 3.6, cy + 2.6, h + 9]))
    parts += [M.cylinder(2.0, 1.1, 1.1, 24).translate([cx + dx, cy + dy, h + 0.9]) - M.cylinder(1, 0.5, 0.5, 16).translate([cx + dx, cy + dy, h + 2.4]) for dx in (-2.35, 0.0, 2.35) for dy in (-1.3, 1.3)]
    cuts += [box([cx - 9, s * 3.0 + cy - 0.15, z], [cx + 9, s * 3.0 + cy + 0.15, z + 0.2]) ^ box([cx - 4.1, -99, 0], [cx + 4.1, 99, 99]) for s in (-1, 1) for z in (h + 1.1, h + 2.3)]
    return union(parts) - union(cuts)


def battery_loaded():
    """A battery with its ironwork standing in the frame, as {colour: [solids]} about the origin."""
    iron = battery_iron().rotate([90, 0, 0]).translate([0, 0, SM_H])
    return {"Caramel": [battery_frame()], "Titan Gray": [iron]}


def scene_stampmill():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x in (16.0, 43.0):
        for c, ms in battery_loaded().items():
            for m in ms:
                F._put(s, c, m.translate([x, 0, zd]))
    for x in (70.0, 95.0):
        _place(s, bull_wheel(), "Cocoa Brown", (SM_H, "Caramel"), x, zd)
    _place(s, stamp_spares(), "Cocoa Brown", (SM_H, "Titan Gray"), 121.0, zd)
    return s


# ================================================================== 11. ball mill
BM_H = 2.4


@solid
def ball_mill():
    """A ball mill on its skid: the shell with its flanges, manhole covers and lines of liner bolts, the coned heads,
    the ring gear in its guard, the trunnions in their bearings, the drum feeder with its scoop at one end and the
    trommel screen at the other."""
    h = BM_H
    z, r = h + 13.2, 10.6
    parts, cuts = [_plank_skid(76.0, 25.4, h, plank=2.95)], []
    parts.append(blocked(-15.0, 17.0, r, 0.0, z, h - 0.01, 0.62))
    for a in range(12):                                                          # liner bolts, on the up side
        ang = 30 * a + 15
        if math.sin(math.radians(ang)) < 0:
            continue
        for x in np.arange(-13.0, 16.0, 2.35):
            b = M.cylinder(0.45, 0.36, 0.36, 6).translate([0, 0, r - 0.1]).rotate([90 - ang, 0, 0]).translate([x, 0, z])
            parts.append(b)
    for x0, x1 in ((-15.9, -14.4), (16.4, 17.9)):                                # end flanges
        parts.append(blocked(x0, x1, 11.6, 0.0, z, h - 0.01, 0.6))
        cuts.append(along_x((circle((0, z), 13, 96) - circle((0, z), 11.42, 144)) ^ above(z - 7.6), (x0 + x1) / 2 - 0.08, (x0 + x1) / 2 + 0.08))
    parts += [bolt_x(17.9, *(np.array(polar(11.1, 12 * k + 6)) + np.array([0.0, z])), 1, 0.24) for k in range(30) if math.sin(math.radians(12 * k + 6)) > -0.66]
    m = [ext_z(rrect(-2.6, -2.0, 2.6, 2.0, 1.2), r - 0.6, r + 0.5), ext_z(rrect(-2.1, -1.5, 2.1, 1.5, 0.9), r + 0.4, r + 0.9)] + [bolt_z(dx, dy, r + 0.5, 0.24, 0.3) for dx, dy in ((-2.3, 0), (2.3, 0), (-1.4, 1.72), (1.4, 1.72), (-1.4, -1.72), (1.4, -1.72))] + [box([-0.3, -2.2, r + 0.8], [0.3, 2.2, r + 1.3])]   # manhole: frame, cover, strongback
    parts.append(union(m).translate([5.8, 0, z]))
    for s, (xa, xb) in ((-1, (-15.8, -21.0)), (1, (17.8, 23.0))):                # coned heads with ribs
        cone = M.cylinder(abs(xb - xa), 10.4, 4.2, 144).rotate([0, 90 * s, 0]).translate([xa, 0, z])
        parts.append(cone ^ box([-99, -99, z - 7.6], [99, 99, 99]))
        parts.append(M.hull_points([(xa, y, zz) for y, zz in ((-7.0, z - 7.5), (7.0, z - 7.5))] + [(xa, y, h - 0.01) for y in (-6.4, 6.4)] + [(xb, y, z - 3.0) for y in (-3.0, 3.0)] + [(xb, y, h - 0.01) for y in (-3.4, 3.4)]))
        for k in range(12):
            if math.sin(math.radians(30 * k)) > -0.4:
                rib = M.hull_points([(xa + s * u, w, q) for w in (-0.25, 0.25) for u, q in ((0.0, 8.0), (0.0, 10.0), (abs(xb - xa) - 0.1, 4.6), (abs(xb - xa) - 0.1, 3.4))])
                parts.append(rib.rotate([30 * k - 90, 0, 0]).translate([0, 0, z]))
    g = blocked(-20.0, -16.6, 12.3, 0.0, z, h - 0.01, 0.6)                       # ring gear: teeth over the top, its guard below
    teeth = along_x(gear_cs(12.55, 84, 0.55).translate((0, z)) ^ above(z - 1.0), -20.0, -16.6)
    parts += [g ^ box([-99, -99, 0], [99, 99, z - 0.99]), teeth]
    parts.append(along_x(cs_union([(circle((0, z), 12.6, 144) ^ poly([(-99, z - 8.8), (99, z - 8.8), (99, z - 0.99), (-99, z - 0.99)])), poly([(-7.4, h - 0.01), (7.4, h - 0.01), (8.9, z - 8.8), (-8.9, z - 8.8)])]), -20.4, -16.2))
    cuts.append(along_x(circle((0, z), 11.0, 128) - circle((0, z), 9.6, 128), -20.6, -19.7) ^ box([-99, -99, z - 0.9], [99, 99, 99]))
    for s, (x0, x1) in ((-1, (-28.0, -21.6)), (1, (23.6, 30.0))):                # trunnions in their bearings
        parts.append(blocked(min(x0, x1) - 0.8, max(x0, x1) + 0.8, 3.6, 0.0, z, h - 0.01, 0.9))
        xm = (x0 + x1) / 2
        ped = cs_union([poly([(-7.4, h - 0.01), (7.4, h - 0.01), (7.4, h + 1.2), (5.2, h + 3.4), (5.2, z), (-5.2, z), (-5.2, h + 3.4), (-7.4, h + 1.2)]), circle((0, z), 4.9, 72)])
        parts.append(along_x(ped, xm - 2.3, xm + 2.3))
        parts += [box([xm - 2.5, sy * 5.2 - 0.9, z - 0.8], [xm + 2.5, sy * 5.2 + 0.9, z + 0.7]) ^ M.hull_points([(x, y, zz) for x in (xm - 2.5, xm + 2.5) for y, zz in ((sy * 5.1, z - 2.0), (sy * 4.0, z + 0.7), (sy * 6.1, z + 0.7), (sy * 6.1, z - 0.2), (sy * 4.0, z - 2.0))]) for sy in (-1, 1)]
        parts += [bolt_z(x, sy * 5.6, z + 0.7, 0.32, 0.6) for sy in (-1, 1) for x in (xm - 1.5, xm + 1.5)] + [bolt_z(x, sy * 6.8, h + 1.2, 0.3, 0.45) for sy in (-1, 1) for x in (xm - 1.4, xm + 1.4)]
        parts.append(M.cylinder(1.2, 0.8, 0.8, 24).translate([xm, 0, z + 4.7]) + M.cylinder(0.4, 1.05, 1.05, 24).translate([xm, 0, z + 5.6]))
    parts.append(blocked(-34.6, -29.2, 7.6, 0.0, z, h - 0.01, 0.62))             # drum feeder and its scoop
    parts.append(along_x(circle((0, z), 5.0, 64) ^ above(z - 3.4), -35.0, -34.5) )
    cuts.append(cyl_x(-36.0, -34.2, 0.0, z, 2.6, 48))
    parts += [bolt_x(-34.6, *(np.array(polar(6.6, 30 * k + 15)) + np.array([0.0, z])), -1, 0.26) for k in range(12) if math.sin(math.radians(30 * k + 15)) > -0.75]
    scoop = [polar(7.4 + 2.9 * t, 180 - 130 * t, (0, z)) for t in np.linspace(0, 1, 14)] + [polar(7.2, 180 - 130 * t, (0, z)) for t in np.linspace(1, 0, 14)]
    parts.append(along_x(CS([np.array(scoop)[::-1]]), -33.4, -30.6))
    parts.append(blocked(30.4, 36.8, 5.4, 0.0, z, h - 0.01, 0.62))               # trommel: rows of holes, its bands
    for x in (30.4, 33.4, 36.2):
        parts.append(along_x((circle((0, z), 5.75, 72) - circle((0, z), 5.2, 72)) ^ above(z - 3.6), x, x + 0.6))
    for a in np.arange(-24, 205, 11.5):
        for i, x in enumerate((31.6, 32.7, 34.6, 35.6)):
            cuts.append(M.cylinder(0.6, 0.3, 0.3, 4).translate([0, 0, 5.1]).rotate([90 - (a + 5.75 * (i % 2)), 0, 0]).translate([x, 0, z]))
    cuts.append(cyl_x(36.3, 38.0, 0.0, z, 4.4, 64) ^ box([-99, -99, z - 3.0], [99, 99, 99]))
    return union(parts) - union(cuts)


@solid
def mill_drive():
    """The mill's drive on its own skid: the big slow-speed motor with its ribbed case and slip rings, the coupling,
    the pinion on its shaft between two bearings, the oil pump."""
    h = BM_H
    parts, cuts = [_plank_skid(36.0, 18.0, h, plank=2.9)], []
    z = h + 6.6
    parts.append(box([-17.0, -6.8, h - 0.01], [17.0, 6.8, h + 0.8]))
    parts.append(blocked(-15.4, -2.4, 5.6, 0.0, z, h + 0.7, 0.72))               # motor
    for x in np.arange(-13.2, -4.4, 0.95):
        cuts.append(along_x((circle((0, z), 6.6, 96) - circle((0, z), 5.25, 96)) ^ above(z - 3.4), x, x + 0.42))
    for xa, xb in ((-16.2, -14.6), (-3.2, -1.6)):
        parts.append(blocked(xa, xb, 5.95, 0.0, z, h + 0.7, 0.72))
    parts += [bolt_x(-1.6, *(np.array(polar(5.3, 30 * k + 15)) + np.array([0.0, z])), 1, 0.28) for k in range(12) if math.sin(math.radians(30 * k + 15)) > -0.7]
    parts.append(box([-11.6, -2.4, z + 4.6], [-6.2, 2.4, z + 7.6]) + box([-11.9, -2.7, z + 7.5], [-5.9, 2.7, z + 8.0]))                                    # terminal box
    cuts.append(box([-11.6 - 0.2, -99, z + 5.2], [-11.4, 99, z + 5.4]))
    parts += [bolt_z(x, y, z + 8.0, 0.24, 0.28) for x in (-11.4, -6.4) for y in (-2.2, 2.2)]
    parts.append(M.hull(union([box([-9.6, -0.35, z + 7.9], [-8.2, 0.35, z + 8.0]), cyl_y(-0.35, 0.35, -8.9, z + 8.9, 0.75, 20)])) - cyl_y(-1, 1, -8.9, z + 8.95, 0.36, 16))
    parts += [blocked(-18.0 + 0.6, -16.1, 2.6, 0.0, z, h - 0.01, 0.8), blocked(-1.7, 0.2, 1.4, 0.0, z, h + 0.7, 0.9)]
    parts += [blocked(0.1, 1.5, 3.0, 0.0, z, h + 0.7, 0.8), blocked(1.7, 3.1, 3.0, 0.0, z, h + 0.7, 0.8), blocked(1.4, 1.8, 2.5, 0.0, z, h + 0.7, 0.8)]                         # coupling
    parts += [bolt_x(3.1, *(np.array(polar(2.2, 60 * k + 30)) + np.array([0.0, z])), 1, 0.26) for k in range(6)]
    parts.append(blocked(3.0, 16.6, 1.25, 0.0, z, h + 0.7, 0.9))
    for xm in (5.2, 15.0):                                                       # pillow blocks
        ped = cs_union([poly([(-5.0, h + 0.7), (5.0, h + 0.7), (5.0, h + 1.8), (3.0, h + 3.4), (3.0, z), (-3.0, z), (-3.0, h + 3.4), (-5.0, h + 1.8)]), circle((0, z), 2.75, 56)])
        parts.append(along_x(ped, xm - 1.3, xm + 1.3))
        parts += [bolt_z(xm, sy * 4.2, h + 1.8, 0.4, 0.6) for sy in (-1, 1)] + [M.cylinder(0.8, 0.45, 0.45, 16).translate([xm, 0, z + 2.65])]
    pin = cs_union([gear_cs(3.9, 22, 0.6).translate((0, z)) ^ above(z - 1.4), circle((0, z), 3.28, 72), poly([(-2.6, h + 0.7), (2.6, h + 0.7), (3.28 / S2, z - 3.28 / S2), (-3.28 / S2, z - 3.28 / S2)])])
    parts.append(along_x(pin, 7.4, 12.8))
    pump = rev_z([(0.0, h + 0.7), (1.5, h + 0.7), (1.5, h + 1.2), (1.1, h + 1.2), (1.1, h + 3.6), (1.4, h + 3.9), (1.4, h + 4.4), (0.7, h + 4.8), (0.0, h + 4.9)], 28)
    parts += [pump.translate([1.6, 5.2, 0]), pump.translate([1.6, -5.2, 0])]
    return union(parts) - union(cuts)


@solid
def liner_pallet():
    """The mill's wearing parts on a pallet: two stacks of cast wave liners with their bolt holes, and three open drums
    of grinding balls."""
    h = BM_H
    parts, cuts = [_plank_skid(24.0, 22.6, h, plank=2.95)], []
    for sx in (-6.0, 6.0):                                                       # liners: ribbed plates, nested
        for t in range(5):
            z = h - 0.01 + 1.05 * t
            L = 10.4 - 0.35 * (t % 2)
            parts.append(box([sx - 5.3, -L / 2 - 5.2 + 0.2, z], [sx + 5.3, L / 2 - 5.2 - 0.2, z + 1.06]))
            for q in (-1, 1):
                cuts.append(box([sx - 5.5, -5.2 + q * (L / 2 - 0.2) - 0.12, z + 0.95], [sx + 5.5, -5.2 + q * (L / 2 - 0.2) + 0.12, z + 1.1]))
        z = h + 1.05 * 5
        for k in range(4):
            x = sx - 3.9 + 2.6 * k
            parts.append(along_y(CS([np.array([(x - 1.2, z - 0.02)] + [(x + 1.2 * math.cos(math.radians(a)), z + 0.75 * math.sin(math.radians(a))) for a in range(180, -1, -20)] + [(x + 1.2, z - 0.02)])[::-1]]), -10.0, -0.4))
        cuts += [M.cylinder(2, 0.38, 0.38, 14).translate([sx - 2.6 + 2.6 * k, y, z - 0.5]) for k in range(3) for y in (-8.0, -2.4)]
        cuts += [box([sx - 9, -11.5, h + 1.05 * t - 0.06], [sx + 9, 1.2, h + 1.05 * t + 0.06]) - box([sx - 5.1, -10.0, 0], [sx + 5.1, -0.4, 99]) for t in range(1, 5)]
    rng = np.random.default_rng(11)
    for x in (-7.6, 0.0, 7.6):                                                   # drums of balls
        y = 6.2
        parts.append(rev_z([(0.0, h - 0.01), (3.5, h - 0.01), (3.5, h + 3.0), (3.72, h + 3.22), (3.72, h + 3.6), (3.5, h + 3.8), (3.5, h + 6.4), (3.72, h + 6.62), (3.72, h + 7.0), (3.5, h + 7.2), (3.5, h + 9.6), (3.72, h + 9.8), (3.72, h + 10.2), (3.15, h + 10.2),
                            (3.15, h + 8.7), (0.0, h + 8.7)], 72).translate([x, y, 0]))
        balls = []
        for k in range(46):
            q, a = 2.5 * math.sqrt(rng.uniform(0, 1)), rng.uniform(0, 360)
            bx, by = polar(q, a, (x, y))
            zz = h + 9.0 + 0.8 * (1 - (q / 2.6) ** 2) + rng.uniform(-0.1, 0.25)
            balls.append(M.sphere(0.62, 14).translate([bx, by, zz]) + M.cylinder(zz - h - 8.4, 0.45, 0.45, 10).translate([bx, by, h + 8.5]))
        parts.append(union(balls) ^ M.cylinder(9, 3.2, 3.2, 48).translate([x, y, h + 8.4]))
    return union(parts) - union(cuts)


def scene_ballmill():
    L = ft(50.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, ball_mill(), "Cocoa Brown", (BM_H, "Cobalt Blue"), 50.0, zd)
    _place(s, mill_drive(), "Cocoa Brown", (BM_H, "Cobalt Blue"), 113.0, zd)
    _place(s, liner_pallet(), "Cocoa Brown", (BM_H, "Titan Gray"), 149.5, zd)
    return s


# ================================================================== 12. cone crusher and flotation cells
CC_H = 2.4


@solid
def cone_crusher():
    """A cone crusher on its skid: the main frame with its ribs, sixteen release springs round it, the adjusting ring
    with its lugs and locking jacks, the bowl and feed hopper with the mantle's cap showing inside, the countershaft
    box with its grooved sheave, the oil pipes, the ladder."""
    h = CC_H
    parts, cuts = [_plank_skid(33.0, 25.4, h, plank=2.95).translate([4.2, 0, 0])], []
    prof = [(0.0, h - 0.01), (10.6, h - 0.01), (10.6, h + 0.9), (9.0, h + 0.9), (8.2, h + 2.0), (8.2, h + 5.6), (10.7, h + 8.1), (10.7, h + 9.2), (7.5, h + 9.2), (7.5, h + 13.0)]
    prof += [(8.4, h + 13.0), (10.7, h + 13.0), (10.7, h + 14.4), (9.2, h + 14.4), (9.2, h + 17.4), (9.9, h + 18.1), (9.9, h + 18.9), (8.6, h + 18.9), (8.6, h + 20.0), (10.4, h + 21.8), (10.4, h + 24.0), (9.8, h + 24.0), (9.8, h + 22.4), (6.2, h + 18.8), (0.0, h + 18.8)]
    parts.append(rev_z(prof, 160))
    for k in range(16):                                                          # springs: stacked coils between their seats
        x, y = polar(9.45, 22.5 * k)
        pts = [(0.0, h + 9.1)]
        for j in range(5):
            z = h + 9.2 + 0.76 * j
            pts += [(0.72, z), (1.08, z + 0.36), (1.08, z + 0.4), (0.72, z + 0.76)]
        parts.append(rev_z(pts + [(0.0, h + 13.1)], 24).translate([x, y, 0]))
        parts.append(M.cylinder(0.9, 0.38, 0.38, 6).translate([x, y, h + 14.38]))
    for k in (1, 2, 3, 4, 7, 8, 9, 10):                                          # frame ribs, clear of the ladder and the countershaft
        parts.append(M.hull_points([(r, w, z) for w in (-0.35, 0.35) for r, z in ((8.0, h + 0.8), (10.3, h + 0.8), (8.0, h + 5.8), (10.4, h + 8.1), (8.9, h + 5.6))]).rotate([0, 0, 30 * k + 15]))
    parts += bolt_circle(0, 0, h + 0.9, 9.9, 24, 0.28, 0.35, 7.5)
    for k in range(8):                                                           # adjusting ring lugs, jacks between them
        parts.append(M.hull_points([(r, w, z) for w in (-0.6, 0.6) for r, z in ((9.0, h + 14.8), (9.0, h + 17.4), (10.4, h + 16.2), (10.4, h + 17.4))]).rotate([0, 0, 45 * k]))
        parts.append(rev_z([(0.0, h + 14.3), (0.6, h + 14.3), (0.6, h + 15.8), (0.35, h + 16.0), (0.35, h + 17.6), (0.0, h + 17.6)], 18).translate([*polar(9.85, 45 * k + 22.5), 0]))
    parts += bolt_circle(0, 0, h + 18.9, 9.25, 24, 0.22, 0.28)
    parts.append(rev_z([(0.0, h + 18.7), (4.2, h + 18.7), (3.0, h + 20.3), (1.9, h + 21.0), (1.9, h + 21.7), (1.1, h + 22.4), (0.0, h + 22.6)], 64))                                   # the mantle's cap
    parts += [box([1.5, -0.45, h + 18.7], [7.4, 0.45, h + 20.1]).rotate([0, 0, a]) for a in (90, 210, 330)]             # spider arms
    zs = h + 5.4                                                                 # countershaft, its box and sheave
    parts += [blocked(7.0, 13.4, 3.3, 0.0, zs, h - 0.01, 0.72), blocked(13.2, 14.0, 3.8, 0.0, zs, h - 0.01, 0.72), blocked(13.9, 15.0, 1.5, 0.0, zs, h - 0.01, 0.9)]
    parts += [bolt_x(14.0, dy, zs + dz, 1, 0.26) for dy, dz in (polar(3.3, 45 * k + 22.5) for k in range(8)) if dz > -2.4]
    parts.append(blocked(14.9, 18.4, 5.1, 0.0, zs + 0.5, h - 0.01, 0.62))
    cuts += [along_x((circle((0, zs + 0.5), 6, 72) - circle((0, zs + 0.5), 4.72, 96)) ^ above(zs - 2.9), x, x + 0.24) for x in np.arange(15.35, 18.2, 0.56)]
    f = 18.4
    for k in range(5):                                                           # the sheave's spokes: pockets between
        pts = [polar(4.2, a, (0, zs + 0.5)) for a in np.linspace(72 * k + 26, 72 * k + 82, 7)] + [polar(1.9, a, (0, zs + 0.5)) for a in np.linspace(72 * k + 72, 72 * k + 36, 4)]
        cuts.append(along_x(CS([np.array(pts)]), f - 0.5, f + 1))
    parts += [boss_x(f, 0.0, zs + 0.5, 1.1, 0.44, 28)]
    for a in (-90, 90):                                                          # inspection doors, oil pipes
        m = [boss_x(8.1, 0, h + 3.7, 1.6, 0.8, 36), boss_x(8.8, 0, h + 3.7, 1.15, 0.42, 32)] + [bolt_x(8.9, *(np.array(polar(1.37, 60 * k + 30)) + np.array([0.0, h + 3.7])), 1, 0.16) for k in range(6)]
        parts.append(union(m).rotate([0, 0, a]))
    lad = [box([10.5, s * 0.95 - 0.22, h - 0.01], [11.5, s * 0.95 + 0.22, h + 18.4]) for s in (-1, 1)] + [box([10.5, -0.95, z], [11.4, 0.95, z + 0.4]) for z in np.arange(h + 0.9, h + 18.0, 1.25)]
    lad.append(box([8.0, -1.1, h - 0.01], [10.6, 1.1, h + 18.6]))
    parts.append(union(lad).rotate([0, 0, 180]))
    return union(parts) - union(cuts)


@solid
def flotation_bank():
    """A bank of four flotation cells on its skid: the ribbed tank with its feed and tailings boxes, froth standing in
    every cell and spilling to the launder along the front, the beam over the top with four mechanisms, their motors
    and belt guards."""
    h = CC_H
    parts, cuts = [_plank_skid(56.0, 24.0, h, plank=2.95)], []
    n, w = 4, 11.0
    x0 = -n * w / 2
    y0, y1, zt = -6.4, 10.0, h + 11.0
    parts.append(box([x0, y0, h - 0.01], [-x0, y1, zt - 1.6]))
    parts += [box([x0, y1 - 0.8, zt - 1.7], [-x0, y1, zt + 0.6]), box([x0, y0, zt - 1.7], [-x0, y0 + 0.7, zt - 0.7])]
    for k in range(n + 1):                                                       # partitions, ribs outside
        x = x0 + k * w
        a, b = max(x0, x - 0.45), min(-x0, x + 0.45)
        parts.append(box([a, y0, zt - 1.7], [b, y1, zt + 0.6]))
        parts += [M.hull_points([(xx, y, z) for xx in (a, b) for y, z in ((y1, h - 0.01), (y1 + 0.9, h - 0.01), (y1 + 0.9, zt - 1.2), (y1, zt - 0.3))])]
    parts.append(box([x0, y1 - 0.01, h + 5.0], [-x0, y1 + 0.45, h + 5.7]))
    parts += [bolt_y(x, y1 + 0.45, h + 5.35, 1, 0.22) for x in np.arange(x0 + 1.2, -x0, 1.72)]
    ly0, ly1 = -11.2, y0 + 0.01                                                  # the launder: a trough falling to one end
    parts.append(M.hull_points([(x, y, z) for x in (x0, -x0) for y, z in ((ly1, h + 2.0), (ly1, h + 7.6), (ly0, h + 5.2), (ly0, h + 7.6), (ly1, h + 1.0))] + [(x, y, h - 0.01) for x in (x0, -x0) for y in (y0 - 0.8, ly1)]))
    cuts.append(M.hull_points([(x0 + 0.6, y, z) for y, z in ((ly0 + 0.6, h + 7.0), (ly1 - 0.4, h + 7.0), (ly0 + 0.6, h + 9.0), (ly1 - 0.4, h + 9.0))] + [(-x0 - 0.6, y, z) for y, z in ((ly0 + 0.9, h + 5.8), (ly1 - 0.4, h + 5.8), (ly0 + 0.6, h + 9.0), (ly1 - 0.4, h + 9.0))]))
    parts += [box([x - 0.3, ly0, h + 6.6], [x + 0.3, ly0 + 0.5, h + 7.6]) for x in np.arange(x0 + 5.5, -x0, 11.0)]
    rng = np.random.default_rng(21)
    froth = []
    for k in range(n):                                                           # froth
        xa, xb = x0 + k * w + 0.4, x0 + (k + 1) * w - 0.4
        froth.append(box([xa, y0 + 0.6, zt - 1.7], [xb, y1 - 0.7, zt - 0.75]))
        for _ in range(95):
            r = rng.uniform(0.35, 0.95)
            froth.append(M.sphere(r, 18).translate([rng.uniform(xa + 0.6, xb - 0.6), rng.uniform(y0 + 1.0, y1 - 1.8), zt - 0.75 - 0.25 * r]) ^ box([xa, y0 + 0.4, zt - 1.6], [xb, y1 - 0.7, zt + 2]))
    parts.append(union(froth))
    yc = 2.6                                                                     # mechanisms, the beam that carries them
    zb = zt + 4.2
    for k in range(n):
        x = x0 + (k + 0.5) * w
        parts.append(rev_z([(0.0, zt - 1.6), (1.7, zt - 1.6), (1.7, zt + 0.6), (1.2, zt + 1.1), (1.2, zb - 0.9), (2.2, zb + 0.1), (0.0, zb + 0.1)], 40).translate([x, yc, 0]))
        parts.append(rev_z([(0.0, zb + 1.5), (1.5, zb + 1.5), (1.5, zb + 2.1), (1.1, zb + 2.1), (1.1, zb + 3.2), (0.0, zb + 3.2)], 32).translate([x, yc, 0]))
    for k in range(n + 1):
        x = x0 + k * w
        a, b = max(x0, x - 0.45), min(-x0, x + 0.45)
        parts.append(M.hull_points([(xx, y, z) for xx in (a, b) for y, z in ((yc - 3.0, zt + 0.5), (yc + 3.0, zt + 0.5), (yc - 1.6, zb + 0.1), (yc + 1.6, zb + 0.1))]))
        if 0 < k < n + 1 or k == 0:
            xa, xb = max(x0, x - 2.6), min(-x0, x + 2.6)
            parts.append(M.hull_points([(xx, y, zb - 2.2) for xx in (a, b) for y in (yc - 1.2, yc + 1.2)] + [(xx, y, zb + 0.05) for xx in (xa, xb) for y in (yc - 1.2, yc + 1.2)]))
    parts.append(box([x0, yc - 1.8, zb], [-x0, yc + 1.8, zb + 1.6]))
    cuts += [box([x0 + 1, yc + s * 1.8 - 0.25, zb + 0.35], [-x0 - 1, yc + s * 1.8 + 0.25, zb + 1.25]) for s in (-1, 1)]
    for k in range(n):                                                           # motors, guards
        x = x0 + (k + 0.5) * w
        parts.append(ext_z(cs_union([circle((x, yc), 1.75, 40), circle((x + 4.2, yc), 1.3, 32), CS.square((4.2, 2.6)).translate((x, yc - 1.3))]), zb + 3.0, zb + 4.4) ^ M.hull_points([(x + dx, yc + dy, z) for dx, dy, z in
                     [(-1.8, s * 1.8, zb + 3.6) for s in (-1, 1)] + [(-1.2, s * 1.2, zb + 3.0) for s in (-1, 1)] + [(5.6, s * 1.8, zb + 3.6) for s in (-1, 1)] + [(5.6, s * 1.2, zb + 3.0) for s in (-1, 1)] + [(xx, s * 1.8, zb + 4.5) for xx in (-1.8, 5.6) for s in (-1, 1)]]))
        mt = [rev_z([(0.0, zb + 1.5), (1.45, zb + 1.5), (1.45, zb + 6.9), (1.1, zb + 7.5), (0.0, zb + 7.6)], 32), box([1.2, -0.7, zb + 5.0], [1.9, 0.7, zb + 6.3]) ^ M.hull_points([(xx, yy, z) for xx, z in ((1.2, zb + 4.4), (1.2, zb + 6.3), (1.9, zb + 5.1), (1.9, zb + 6.3)) for yy in (-0.7, 0.7)])]
        parts.append(union(mt).translate([x + 4.2, yc, 0]))
        cuts += [box([1.22, -0.1, zb + 4.7], [1.8, 0.1, zb + 6.8]).rotate([0, 0, 24 * j + 36]).translate([x + 4.2, yc, 0]) for j in range(13)]
    for s, xa in ((-1, x0), (1, -x0)):                                           # feed and tailings boxes
        a, b = sorted((xa - s * 0.01, xa + s * 5.0))
        zz = zt - 0.6 if s < 0 else zt - 2.4
        parts.append(box([a, -3.4, h - 0.01], [b, 8.4, zz]))
        cuts.append(box([a + 0.7, -2.7, zz - 2.0], [b - 0.7, 7.7, zz + 9]))
        parts.append(boss_x(xa + s * 5.0, 2.5, h + 4.0, 1.7, s * 0.9, 36))
        parts += [bolt_x(xa + s * 5.9, 2.5 + dy, h + 4.0 + dz, s, 0.2) for dy, dz in (polar(1.35, 45 * k + 22.5) for k in range(8))]
        parts += [boss_y(xa + s * 2.5, y, h + 3.0, 0.7, sg * 0.42, 20) for y, sg in ((-3.4, -1), (8.4, 1))]
    return union(parts) - union(cuts)


@solid
def shaking_table():
    """A concentrating table on its skid: the rhomboid deck with its riffles tapering away, the feed and wash water
    boxes along its top edge, the launders below, the head motion with its flywheel."""
    h = CC_H
    parts, cuts = [_plank_skid(46.0, 20.0, h, plank=2.9)], []
    parts += [box([-20.6, y - 1.0, h - 0.01], [13.0, y + 1.0, h + 2.2]) for y in (-5.4, 0.0, 5.4)]                      # floor beams
    parts += [box([x - 1.2, -7.4, h - 0.01], [x + 1.2, 7.4, h + 3.0]) for x in (-17.0, -9.6, -2.2, 5.2, 11.0)]
    lo, hi = h + 4.6, h + 5.6                                                    # the deck falls a little to the front
    out = [(-21.6, -8.4), (10.6, -8.4), (14.0, 8.4), (-18.2, 8.4)]
    zf = lambda y: lo + (hi - lo) * (y + 8.4) / 16.8
    under = [(x * 0.94 - 0.2, y * 0.84, h + 2.4) for x, y in out]
    parts.append(M.hull_points([(x, y, zf(y)) for x, y in out] + [(x, y, zf(y) + 0.9) for x, y in out] + under))
    parts += [box([-17.8, y - 1.2, h + 2.0], [11.2, y + 1.2, h + 2.6]) for y in (-5.4, 0.0, 5.4)]
    top = lambda y: zf(y) + 0.9
    rif = []
    for k in range(20):                                                          # riffles, longest at the bottom edge
        y = -7.4 + 0.72 * k
        xr = 9.8 + 3.4 * (y + 8.4) / 16.8
        xl = -20.4 + 3.4 * (y + 8.4) / 16.8 + 21.0 * (k / 19.0) ** 1.3 * 0.72
        rif.append(M.hull_points([(xr, y + dy, top(y) + dz) for dy in (-0.13, 0.13) for dz in (-0.1, 0.42)] + [(xl, y + dy, top(y) + dz) for dy in (-0.13, 0.13) for dz in (-0.1, 0.05)]))
    parts += rif
    parts.append(M.hull_points([(x, y, z) for x, y in ((-16.0, 6.9), (12.6, 6.9), (12.9, 8.4), (-15.7, 8.4)) for z in (top(6.9) - 0.4, top(8.4) + 1.7)]))                  # feed box and wash box
    cuts.append(M.hull_points([(x, y, z) for x, y in ((-15.4, 7.3), (12.0, 7.3), (12.2, 8.0), (-15.2, 8.0)) for z in (top(8.4) + 0.5, top(8.4) + 5)]) - box([2.6, -99, 0], [3.2, 99, 99]))
    cuts += [cyl_y(6.0, 7.6, x, top(6.9) + 0.75, 0.2, 10) for x in np.arange(-14.8, 11.8, 1.1)]
    parts.append(M.hull_points([(x, y, z) for x in (-21.4, 10.6) for y, z in ((-9.9, h + 1.6), (-9.9, h + 3.4), (-8.3, h - 0.01), (-6.4, h - 0.01), (-6.4, h + 3.4), (-9.2, h + 0.9))]))     # front launder
    cuts.append(box([-20.8, -9.4, h + 2.2], [10.0, -7.9, h + 3.5]))
    x0 = 14.6                                                                    # head motion
    parts.append(box([x0, -5.0, h - 0.01], [22.0, 5.0, h + 2.0]))
    parts.append(ext_z(rrect(x0 + 0.4, -3.6, 21.4, 3.6, 0.8), h + 1.9, h + 6.6))
    parts.append(ext_z(rrect(x0 + 0.1, -3.9, 21.7, 3.9, 0.8), h + 6.4, h + 7.0))
    parts += [bolt_z(x, y, h + 7.0, 0.26, 0.32) for x in (x0 + 0.8, 18.0, 21.0) for y in (-3.3, 3.3)]
    parts.append(blocked(12.0, x0 + 0.5, 0.9, 0.0, h + 4.4, h + 1.0, 0.9) + box([12.0, -1.0, h - 0.01], [x0 + 0.5, 1.0, h + 1.1]))
    for y0, y1, r in ((3.5, 5.2, 0.9), (5.1, 6.6, 3.9)):
        parts.append(blocked_y(y0, y1, r, 18.0, h + 4.6, h - 0.01, 0.72))
    cuts.append(along_y((circle((18.0, h + 4.6), 5, 72) - circle((18.0, h + 4.6), 3.55, 72)) ^ above(h + 2.2), 5.6, 6.1))
    for k in range(5):
        pts = [polar(3.1, a, (18.0, h + 4.6)) for a in np.linspace(72 * k + 26, 72 * k + 82, 7)] + [polar(1.3, a, (18.0, h + 4.6)) for a in np.linspace(72 * k + 72, 72 * k + 36, 4)]
        cuts.append(along_y(CS([np.array(pts)]), 6.15, 7.0))
    parts.append(boss_y(18.0, 6.6, h + 4.6, 0.8, 0.42, 24))
    parts.append(M.cylinder(1.0, 0.6, 0.6, 20).translate([18.0, 0, h + 6.95]) + M.cylinder(0.3, 0.85, 0.85, 20).translate([18.0, 0, h + 7.7]))
    return union(parts) - union(cuts)


def scene_conecrusher():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, cone_crusher(), "Cocoa Brown", (CC_H, "Sunflower Yellow"), 25.0, zd)
    _place(s, flotation_bank(), "Cocoa Brown", (CC_H, "Mistletoe Green"), 77.0, zd)
    _place(s, shaking_table(), "Cocoa Brown", (CC_H, "Dark Red"), 137.0, zd)
    return s


SCENES = {"stampmill": scene_stampmill, "ballmill": scene_ballmill, "conecrusher": scene_conecrusher}
