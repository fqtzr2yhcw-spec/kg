"""Flatcar loads: the trades batch, continued (LOADS_TRADES.md): the brewery and distillery. Made for the 0.2 mm
nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no maker's or brand marks."""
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
from .flatloads7 import _manway, _port, _valve, above, blocked_y, rivets, smooth
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect

S2 = math.sqrt(2.0)
CU = "Copper Brown Metallic"


# ================================================================== 2. brewhouse
BH_H = 2.4                   # skids and pallets: brown below


def ladder(r, z0, z1, a, w=1.7):
    """A ladder up the side of a round vessel of radius r at angle a: two plates to its wall, rungs between."""
    m = [box([r - 0.4, s * w / 2 - 0.2, z0], [r + 0.75, s * w / 2 + 0.2, z1]) for s in (-1, 1)]
    m += [box([r - 0.4, -w / 2, z], [r + 0.7, w / 2, z + 0.35]) for z in np.arange(z0 + 0.7, z1 - 0.3, 1.15)]
    return union(m).rotate([0, 0, a])


@solid
def brew_kettle():
    """The brew kettle on its skid: the lagged body with its staves and hoops, the great copper dome with its
    riveted gores, a hatch either side with its lid, the vapour stack with its cowl, the ladder, the steam and
    drain connections with their valves."""
    h, R = BH_H, 11.4
    parts, cuts = [_plank_skid(27.0, 25.4, h, plank=3.0)], []
    dome = smooth([(R + 0.1, 9.9), (11.1, 11.5), (9.7, 13.4), (7.3, 15.0), (4.9, 16.1), (3.2, 17.3), (2.6, 19.0)])
    dome = [(r, h + z) for r, z in dome]
    parts.append(rev_z([(0.0, h - 0.01), (R + 0.6, h - 0.01), (R + 0.6, h + 0.8), (R, h + 0.8), (R, h + 8.5), (R + 0.6, h + 9.1), (R + 0.6, h + 9.9)] + dome + [(2.4, h + 24.6), (2.4, h + 25.2), (0.0, h + 25.2)], 180))
    band = rev_z([(0.0, h + 9.0), (R + 0.3, h + 9.0)] + [(r + 0.16, z + 0.16) for r, z in dome] + [(0.0, h + 19.0)], 180)
    for k in range(6):                                                           # gores: a riveted strap over every joint
        parts.append((band ^ box([-20, -0.4, h + 9.0], [20, 0.4, h + 17.2])).rotate([0, 0, 30 * k + 15]))
    parts += bolt_circle(0, 0, h + 9.9, R + 0.36, 44, 0.19, 0.25)
    for z in (h + 2.2, h + 4.6, h + 7.0):                                        # hoops round the lagging
        parts.append(rev_z([(R - 0.5, z - 0.35), (R, z - 0.35), (R + 0.28, z - 0.07), (R + 0.28, z + 0.5), (R - 0.5, z + 0.5)], 180))
        parts += [box([R, -0.5, z - 0.1], [R + 0.7, 0.5, z + 0.5]).rotate([0, 0, a]) ^ rev_z([(0, z - 0.4), (R + 0.1, z - 0.4), (R + 0.9, z + 0.4), (R + 0.9, z + 0.6), (0, z + 0.6)], 60) for a in (42, 222)]
    for k in range(60):                                                          # staves
        cuts.append(box([R - 0.18, -0.08, h + 0.9], [R + 0.2, 0.08, h + 8.4]).rotate([0, 0, 6 * k]))
    stack = [rev_z([(2.3, z - 0.45), (2.45, z - 0.45), (2.9, z), (2.9, z + 0.5), (2.3, z + 0.5)], 64) for z in (h + 19.0, h + 22.0)]
    parts += stack + bolt_circle(0, 0, h + 19.5, 2.67, 14, 0.14, 0.2) + bolt_circle(0, 0, h + 22.5, 2.67, 14, 0.14, 0.2)
    parts.append(rev_z([(0.0, h + 25.0), (2.4, h + 25.0), (3.5, h + 26.1), (3.5, h + 26.5), (0.7, h + 27.7), (0.0, h + 27.8)], 64))   # cowl
    for sy in (-1, 1):                                                           # hatches, lids, hinges, handles
        c = (0.0, sy * 7.3)
        parts.append(M.cylinder(5.5, 2.5, 2.5, 48).translate([*c, h + 10.4]))
        parts += [M.cylinder(0.5, 2.85, 2.85, 48).translate([*c, h + 15.88]), M.cylinder(0.75, 2.2, 1.5, 48).translate([*c, h + 16.36])]
        parts.append(rev_z([(0.0, h + 15.2), (2.45, h + 15.2), (2.85, h + 15.6), (2.85, h + 15.9), (0.0, h + 15.9)], 48).translate([*c, 0]))
        parts += [box([-0.5, sy * 4.6 - 0.45, h + 15.6], [0.5, sy * 4.6 + 0.45, h + 16.9]), box([-1.1, sy * 7.3 - 0.2, h + 17.0], [1.1, sy * 7.3 + 0.2, h + 17.5])]
        parts += [bolt_z(*polar(2.55, 45 * k + 22.5, c), h + 16.38, 0.2, 0.25) for k in range(8)]
    parts.append(ladder(R, h + 0.7, h + 9.9, 180))
    for a in (-36, 144):                                                         # sight glasses low on the dome, thermometers
        parts.append(rev_z([(0.0, 0.0), (1.0, 0.0), (1.0, 2.5), (0.0, 2.5)], 24).translate([9.1, 0, h + 12.2]).rotate([0, 0, a]) - M.cylinder(2, 0.65, 0.65, 20).translate([9.1, 0, h + 14.4]).rotate([0, 0, a]))
        parts.append(boss_x(R - 0.2, 0, h + 3.4, 0.9, 1.0, 28).rotate([0, 0, a]))
    for x, y in ((12.0, 11.2), (-12.0, -11.2)):
        parts.append(_valve(x, y, h))
        parts.append(along_x(cs_union([circle((0, h + 0.55), 0.55, 24), CS.square((1.0, 0.56)).translate((-0.5, h - 0.01))]), 10.0, 16.2).rotate([0, 0, math.degrees(math.atan2(y, x))]))
    return union(parts) - union(cuts)


@solid
def mash_tun():
    """The mash tun, open topped, on its skid: the cast iron shell in bolted panels, the slotted false bottom, the
    four rake arms with their tines round the centre shaft, the bridge across the top with its bevel gears, line
    shaft and pulley, the grain door low down, the ladder."""
    h, R = BH_H, 11.3
    zt = h + 11.6
    parts, cuts = [_plank_skid(27.0, 25.4, h, plank=3.0)], []
    parts.append(rev_z([(0.0, h - 0.01), (R + 0.5, h - 0.01), (R + 0.5, h + 0.8), (R, h + 0.8), (R, zt - 0.9), (R + 0.55, zt - 0.35), (R + 0.55, zt + 0.25), (R - 1.15, zt + 0.25), (R - 1.15, h + 2.0), (0.0, h + 2.0)], 180))
    parts.append(rev_z([(R - 0.5, h + 5.0), (R, h + 5.0), (R + 0.5, h + 5.5), (R + 0.5, h + 6.2), (R - 0.5, h + 6.2)], 180))                     # joint flange
    parts += bolt_circle(0, 0, h + 6.2, R + 0.26, 48, 0.17, 0.22) + bolt_circle(0, 0, h + 0.8, R + 0.26, 48, 0.17, 0.22) + bolt_circle(0, 0, zt + 0.25, R - 0.3, 36, 0.22, 0.25)
    for k in range(12):                                                          # the panels' upright flanges
        a = 30 * k + 15
        parts.append((box([R - 0.3, -0.35, h + 0.7], [R + 0.45, 0.35, zt - 0.4])).rotate([0, 0, a]))
        parts += [bolt_y(R + 0.24, s * 0.35, z, s, 0.17).rotate([0, 0, a]) for z in (h + 2.0, h + 3.6, h + 7.6, h + 9.4) for s in (-1, 1)]
    cuts += [box([x - 0.11, -9.8, h + 1.75], [x + 0.11, 9.8, h + 2.2]) for x in np.arange(-9.6, 9.7, 0.8)]      # false bottom
    inner = []
    inner.append(rev_z([(0.0, h + 1.5), (2.0, h + 1.5), (2.0, h + 2.6), (1.25, h + 3.3), (1.25, zt), (0.0, zt)], 40))
    for k in range(4):                                                           # rakes
        arm = [box([0.8, -0.45, h + 5.6], [9.5, 0.45, h + 6.5])] + [box([x - 0.24, -0.3, h + 1.7], [x + 0.24, 0.3, h + 5.7]) for x in np.arange(2.7, 9.5, 1.3)]
        inner.append(union(arm).rotate([0, 0, 90 * k + 45]))
    ri = R - 1.0
    inner.append(along_y(poly([(-ri, zt - 3.0), (-ri + 3.0, zt - 0.0), (-4.2, zt), (-1.2, zt - 3.0), (1.2, zt - 3.0), (4.2, zt), (ri - 3.0, zt), (ri, zt - 3.0), (ri + 0.6, zt - 0.5), (ri + 0.6, zt + 1.4), (-ri - 0.6, zt + 1.4), (-ri - 0.6, zt - 0.5)]), -1.5, 1.5))   # bridge
    zs = zt + 1.4
    inner.append(ext_z(gear_cs(3.0, 28, 0.35), 0.0, 0.7).translate([0, 0, zs + 1.1]) + rev_z([(0.0, zs - 0.01), (1.5, zs - 0.01), (2.7, zs + 1.15), (0.0, zs + 1.15)], 40))    # bevel gear on the shaft
    inner.append(rev_z([(0.0, zs + 1.7), (1.0, zs + 1.7), (1.0, zs + 2.5), (0.6, zs + 2.9), (0.0, zs + 2.9)], 28))
    zl = zs + 1.5                                                                # line shaft along the bridge, its bearings and pulley
    inner.append(along_x(cs_union([circle((0, zl), 0.5, 20), CS.square((0.7, zl - zs + 0.01)).translate((-0.35, zs - 0.01))]), 3.2, 11.6))
    inner += [blocked(3.0, 3.9, 1.4, 0, zl, zs - 0.01, 0.7), blocked(5.0, 6.1, 1.0, 0, zl, zs - 0.01, 0.9), blocked(8.2, 10.2, 1.9, 0, zl + 0.4, zs - 0.01, 0.7), blocked(10.9, 11.7, 1.0, 0, zl, zs - 0.01, 0.9)]
    parts += inner
    parts.append(ladder(R, h + 0.7, zt + 0.25, 180))
    for a in (-90, 90):                                                          # grain doors, with their clamps
        d = [boss_x(R - 0.3, 0, h + 3.3, 1.75, 1.2, 40), boss_x(R + 0.85, 0, h + 3.3, 1.35, 0.44, 36), box([R + 1.2, -1.7, h + 3.1], [R + 1.65, 1.7, h + 3.5])]
        parts.append(union(d).rotate([0, 0, a]))
    parts.append(_valve(12.0, 11.2, h))                                          # drain
    parts.append(along_x(cs_union([circle((0, h + 0.55), 0.55, 24), CS.square((1.0, 0.56)).translate((-0.5, h - 0.01))]), 10.0, 16.2).rotate([0, 0, math.degrees(math.atan2(11.2, 12.0))]))
    return union(parts) - union(cuts)


@solid
def grant_pallet():
    """The brewhouse's small copper on a pallet: the lauter grant with its row of six swan taps, the hop back with
    its clamped dome, the wort pump and its motor."""
    h = BH_H
    parts, cuts = [_plank_skid(23.0, 24.0, h, plank=2.9)], []
    x0, x1, y0, y1, zt = -10.0, 10.0, -10.8, -5.4, h + 5.4                        # the grant
    parts.append(M.hull(union([box([x0 + 1.0, y0 + 0.9, h - 0.01], [x1 - 1.0, y1 - 0.6, h + 0.6]), box([x0, y0, h + 2.4], [x1, y1, zt])])))
    parts.append(M.hull(union([box([x0, y0, zt - 0.6], [x1, y1, zt - 0.5]), box([x0 - 0.35, y0 - 0.35, zt - 0.15], [x1 + 0.35, y1 + 0.35, zt + 0.2])])))
    cuts.append(M.hull(union([box([x0 + 1.7, y0 + 1.5, h + 1.4], [x1 - 1.7, y1 - 2.0, h + 1.5]), box([x0 + 0.8, y0 + 0.8, zt + 1.0], [x1 - 0.8, y1 - 1.5, zt + 1.1])])))
    parts += [bolt_y(x, y0, zt - 1.2, -1, 0.2) for x in np.arange(-9.0, 9.1, 1.5)]
    taps = [along_x(cs_union([circle((y1 - 0.75, zt + 0.9), 0.75, 28), CS.square((1.5, 1.2)).translate((y1 - 1.5, zt - 0.3))]), -9.6, 9.6)]
    for x in np.arange(-8.0, 8.1, 3.2):                                          # taps: body, handle, the swan spout over the trough
        taps.append(rev_z([(0.0, zt + 0.5), (0.8, zt + 0.5), (0.8, zt + 2.2), (0.45, zt + 2.5), (0.45, zt + 3.1), (0.0, zt + 3.1)], 24).translate([x, y1 - 0.75, 0]))
        taps.append(box([x - 1.0, y1 - 1.0, zt + 3.0], [x + 1.0, y1 - 0.5, zt + 3.45]))
        taps.append(M.hull(union([box([x - 0.4, y1 - 1.5, zt + 0.6], [x + 0.4, y1 - 0.8, zt + 1.7]), box([x - 0.4, y1 - 2.3, zt + 1.4], [x + 0.4, y1 - 2.2, zt + 1.7])])))
    hb = [rev_z([(0.0, h - 0.01), (4.9, h - 0.01), (4.9, h + 0.7), (4.5, h + 0.7), (4.5, h + 6.4), (5.0, h + 6.9), (5.0, h + 7.7)] + [(r, h + z) for r, z in smooth([(4.6, 7.7), (4.2, 8.9), (3.0, 10.1), (1.6, 10.8), (1.0, 11.2)])] +
                [(1.0, h + 12.2), (1.45, h + 12.65), (1.45, h + 13.2), (0.0, h + 13.2)], 96)]
    hb += bolt_circle(0, 0, h + 7.7, 4.8, 20, 0.18, 0.4) + bolt_circle(0, 0, h + 13.2, 1.2, 8, 0.14, 0.2) + rivets(4.5, h + 1.5, 32) + rivets(4.5, h + 5.6, 32)
    hb += [_manway(4.35, h + 3.6, 1.45).rotate([0, 0, 90]), boss_x(4.3, 0, h + 3.4, 0.8, 0.9, 24).rotate([0, 0, 200])]
    parts.append(union(hb).translate([-5.4, 5.4, 0]))
    zp = h + 2.6                                                                 # pump: volute, coupling, motor
    pm = [box([0.9, 3.2, h - 0.01], [10.9, 8.2, h + 0.5]), blocked(1.4, 3.4, 2.1, 5.7, zp, h + 0.4, 0.62), blocked(3.3, 5.2, 0.8, 5.7, zp, h + 0.4, 0.9), blocked(5.1, 10.2, 1.9, 5.7, zp, h + 0.4, 0.62)]
    pm += [M.cylinder(3.0, 0.8, 0.8, 24).translate([2.4, 6.6, zp + 0.8]), rev_z([(0.0, zp + 3.3), (0.8, zp + 3.3), (1.25, zp + 3.75), (1.25, zp + 4.2), (0.0, zp + 4.2)], 28).translate([2.4, 6.6, 0]), boss_x(1.4, 5.7, zp, 0.9, -0.44, 24)]
    pm += [box([6.4, 4.7, zp + 1.5], [8.8, 6.7, zp + 2.6])]
    cuts += [along_x((circle((5.7, zp), 2.2, 48) - circle((5.7, zp), 1.72, 48)) ^ above(zp - 0.9), x, x + 0.22) - box([6.3, 4.6, zp + 1.4], [8.9, 6.8, zp + 9]) for x in np.arange(5.7, 9.9, 0.55)]
    return union(parts + pm) - union(cuts) + union(taps)


@solid
def malt_pallet():
    """Sacks of malt stacked on a pallet, five tiers, each tier crossing the one below, their ears tied, one sack
    slumped on top."""
    h = 1.6
    parts = [_plank_skid(17.0, 17.0, h, plank=2.4)]

    def sack(L, W, t, seed):
        rng = np.random.default_rng(seed)
        o = CS.square((L - 2.0, W - 2.0)).translate((-L / 2 + 1.0, -W / 2 + 1.0)).offset(1.0, circular_segments=16)
        i = CS.square((L - 2.6, W - 2.6)).translate((-L / 2 + 1.3, -W / 2 + 1.3)).offset(0.75, circular_segments=16)
        m = M.hull(union([ext_z(i, 0.0, 0.02), ext_z(o, 0.62, t - 0.62), ext_z(i, t - 0.02, t)]))
        m = m + union([box([sx * (L / 2) - 0.55, y - 0.3, 0.75], [sx * (L / 2) + 0.4, y + 0.3, t - 0.6]) for sx in (-1, 1) for y in (-W / 2 + 0.9, W / 2 - 0.9)])
        seam = [box([-0.06 - 0.3, -W, t - 0.12], [0.06 - 0.3, W, t + 1])]
        return m - union(seam) - union([box([x, y, t - 0.12], [x + 0.9, y + 0.12, t + 1]) for x, y in rng.uniform([-L / 2 + 1, -W / 2 + 1], [L / 2 - 2, W / 2 - 1], (5, 2))])
    t = 2.35
    for k in range(5):
        lay = [sack(8.1, 5.35, t, 10 * k + j).translate([(-4.12 if j % 2 else 4.12), (j // 2 - 1) * 5.45, 0]) for j in range(6)]
        parts.append(union(lay).rotate([0, 0, 90 * (k % 2)]).translate([0, 0, h - 0.02 + k * (t - 0.03)]))
    parts.append(sack(8.6, 5.6, 2.5, 99).rotate([0, 0, 28]).translate([-1.0, 0.6, h - 0.05 + 5 * (t - 0.03)]))
    return union(parts)


def scene_brewhouse():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, brew_kettle(), "Cocoa Brown", (BH_H, CU), 20.0, zd)
    _place(s, mash_tun(), "Cocoa Brown", (BH_H, "Mistletoe Green"), 53.0, zd)
    _place(s, grant_pallet(), "Cocoa Brown", (BH_H, CU), 84.5, zd)
    _place(s, malt_pallet(), "Cocoa Brown", (1.6, "Desert Tan"), 113.0, zd)
    return s


# ================================================================== 3. column still
CS_H = 2.4


def _tray_section(n, top=False):
    """One flanged section of the column: n bubble trays, each with its bead, bolted ring and a sight glass on
    three sides; the top one with its dome and vapour outlet."""
    h, p, r = CS_H, 4.3, 4.6
    z0 = h + 1.0
    m, c = [rev_z([(0.0, h - 0.01), (5.5, h - 0.01), (5.5, h + 0.9), (r, h + 0.9), (r, z0 + n * p + 0.1), (5.1, z0 + n * p + 0.6), (5.5, z0 + n * p + 0.6), (5.5, z0 + n * p + 1.3), (0.0, z0 + n * p + 1.3)], 112)], []
    m += bolt_circle(0, 0, h + 0.9, 5.05, 20, 0.18, 0.25)
    for k in range(1, n):                                                        # tray joints: two flanges face to face
        z = z0 + k * p
        m.append(rev_z([(4.0, z - 0.95), (r, z - 0.95), (5.35, z - 0.2), (5.35, z + 0.65), (4.0, z + 0.65)], 112))
        c.append(cut_ring(5.18, 6.0, z + 0.14, z + 0.3, 112))
        m += bolt_circle(0, 0, z + 0.65, 5.0, 20, 0.17, 0.25, 9.0)
    for k in range(n):
        zc = z0 + (k + 0.5) * p + 0.05
        for a in (0, 120, 240):
            port = boss_x(r - 0.35, 0, zc, 1.35, 0.9, 32) - cyl_x(r + 0.32, r + 3, 0, zc, 0.78, 28)
            port = union([port] + [bolt_x(r + 0.55, dy, zc + dz, 1, 0.14) for dy, dz in (polar(1.07, 45 * j + 22.5) for j in range(8))])
            m.append(port.rotate([0, 0, a]))
    zt = z0 + n * p + 1.3
    if top:
        m.append(rev_z([(r, zt - 0.02)] + [(rr, zt + zz) for rr, zz in smooth([(4.6, 0.0), (4.2, 1.4), (3.1, 2.7), (1.9, 3.5), (1.5, 4.4)])] + [(1.5, zt + 5.2), (2.05, zt + 5.75), (2.05, zt + 6.3), (0.0, zt + 6.3), (0.0, zt - 0.02)], 96))
        m += bolt_circle(0, 0, zt + 6.3, 1.75, 10, 0.15, 0.22)
    else:                                                                        # shipping cover: its bolts and lifting eye
        m += bolt_circle(0, 0, zt, 5.05, 20, 0.18, 0.3)
        m.append(along_y(cs_union([circle((0, zt + 1.0), 0.9, 28), CS.square((1.8, 1.0)).translate((-0.9, zt - 0.01))]) - circle((0, zt + 1.05), 0.42, 16), -0.3, 0.3))
    return union(m) - union(c) if c else union(m)


@solid
def column_sections():
    """The column still broken down for the trip: four copper sections standing on one skid, sixteen trays with their
    sight glasses, the top section domed."""
    parts = [_plank_skid(25.4, 25.4, CS_H, plank=2.85)]
    for (x, y), n, top, a in (((-6.2, -6.2), 5, True, 210), ((6.2, -6.2), 4, False, 270), ((-6.2, 6.2), 4, False, 90), ((6.2, 6.2), 3, False, 30)):
        parts.append(_tray_section(n, top).rotate([0, 0, a]).translate([x, y, 0]))
    return union(parts)


@solid
def doubler():
    """The doubler: a squat copper pot with an onion helmet, its lagged jacket and hoops, manways, the agitator's
    drive on a stool, the vapour outlet, the pipes and valves."""
    h, R = CS_H, 9.6
    parts, cuts = [_plank_skid(24.0, 24.0, h, plank=3.0)], []
    prof = [(0.0, h - 0.01), (R + 0.5, h - 0.01), (R + 0.5, h + 0.7), (R, h + 0.7), (R, h + 8.4), (R + 0.6, h + 9.0), (R + 0.6, h + 9.8)]
    prof += [(r, h + z) for r, z in smooth([(R - 0.2, 9.8), (8.6, 11.1), (6.4, 12.2), (4.6, 13.2), (4.1, 14.4), (4.9, 15.9), (5.6, 17.6), (5.4, 19.3), (4.0, 21.1), (2.4, 22.4), (1.7, 23.8)])]
    parts.append(rev_z(prof + [(1.7, h + 24.6), (2.25, h + 25.15), (2.25, h + 25.7), (0.0, h + 25.7)], 160))
    parts += bolt_circle(0, 0, h + 9.8, R + 0.2, 36, 0.2, 0.28) + bolt_circle(0, 0, h + 25.7, 1.95, 12, 0.15, 0.2)
    parts.append(rev_z([(3.5, h + 13.2), (4.35, h + 13.2), (4.85, h + 13.7), (4.85, h + 14.3), (3.5, h + 14.3)], 96))
    parts += bolt_circle(0, 0, h + 14.3, 4.65, 22, 0.15, 0.2)
    for z in (h + 2.4, h + 4.9, h + 7.4):
        parts.append(rev_z([(R - 0.5, z - 0.3), (R, z - 0.3), (R + 0.26, z - 0.04), (R + 0.26, z + 0.5), (R - 0.5, z + 0.5)], 160))
    cuts += [box([R - 0.16, -0.08, h + 0.8], [R + 0.2, 0.08, h + 8.3]).rotate([0, 0, 7.5 * k]) for k in range(48)]
    for a in (-90, 90):
        parts.append(_manway(R - 0.1, h + 4.4, 1.9).rotate([0, 0, a]))
        parts.append(_port(5.45, h + 18.0, 0.85).rotate([0, 0, a + 12]))
    parts.append(ladder(R, h + 0.6, h + 9.7, 180))
    st = [rev_z([(0.0, 0.0), (1.6, 0.0), (1.6, 2.0), (1.95, 2.35), (1.95, 2.9), (1.35, 2.9), (1.35, 5.9), (0.9, 6.4), (0.0, 6.4)], 32)] + bolt_circle(0, 0, 2.9, 1.65, 8, 0.15, 0.2)       # agitator drive
    parts.append(union(st).translate([7.0, 0, h + 10.6]))
    cuts += [cut_ring(1.18, 1.6, h + 10.6 + z, h + 10.6 + z + 0.2, 32).translate([7.0, 0, 0]) for z in (3.4, 3.9, 4.4, 4.9, 5.4)]
    for x, y in ((10.6, 10.4), (-10.6, -10.4)):
        parts.append(_valve(x, y, h))
        parts.append(along_x(cs_union([circle((0, h + 0.55), 0.55, 24), CS.square((1.0, 0.56)).translate((-0.5, h - 0.01))]), 8.6, 14.6).rotate([0, 0, math.degrees(math.atan2(y, x))]))
    return union(parts) - union(cuts)


@solid
def spirit_tanks():
    """The spirit receivers on a pallet: two steel tanks with their manways, level gauges and vents, the parrot, the
    transfer pump and the control panel."""
    h = CS_H
    parts, cuts = [_plank_skid(22.0, 24.0, h, plank=2.75)], []
    r = 4.4
    tk = [rev_z([(0.0, h - 0.01), (r + 0.4, h - 0.01), (r + 0.4, h + 0.6), (r, h + 0.6), (r, h + 14.0), (r + 0.3, h + 14.3), (r + 0.3, h + 14.8), (2.2, h + 16.6), (2.2, h + 17.4), (2.6, h + 17.8), (2.6, h + 18.2), (0.7, h + 18.6),
                 (0.7, h + 19.6), (1.05, h + 19.95), (1.05, h + 20.3), (0.0, h + 20.3)], 96)]
    for z in (h + 4.9, h + 9.6):
        tk.append(rev_z([(r - 0.5, z - 0.2), (r, z - 0.2), (r + 0.18, z), (r + 0.18, z + 0.35), (r - 0.5, z + 0.35)], 96))
    tk += [_manway(r - 0.1, h + 2.9, 1.35), box([r - 0.2, -0.35, h + 5.6], [r + 0.45, 0.35, h + 13.4]).rotate([0, 0, 52]), boss_x(r - 0.1, 0, h + 12.0, 0.85, 0.42, 24)]
    tk += bolt_circle(0, 0, h + 18.2, 2.1, 10, 0.16, 0.2)
    tk = union(tk)
    parts += [tk.rotate([0, 0, -90]).translate([-5.2, -6.2, 0]), tk.rotate([0, 0, 90]).translate([-5.2, 6.2, 0])]
    x0, x1, y0, y1 = 2.4, 9.8, 7.4, 10.4                                         # control panel, facing both ways
    parts.append(box([x0, y0, h - 0.01], [x1, y1, h + 13.0]))
    parts.append(M.hull(union([box([x0, y0, h + 12.4], [x1, y1, h + 12.5]), box([x0 - 0.4, y0 - 0.4, h + 12.9], [x1 + 0.4, y1 + 0.4, h + 13.3])])))
    for y, s in ((y0, -1), (y1, 1)):
        for x in (x0 + 1.4, x0 + 3.7, x0 + 6.0):
            parts += [boss_y(x, y, h + 10.8, 0.85, s * 0.3, 28), boss_y(x, y + s * 0.28, h + 10.8, 0.24, s * 0.3, 12)]
            parts += [cyl_y(*sorted((y - s * 0.05, y + s * 0.3)), x + dx, h + 8.4, 0.3, 12) for dx in (-0.5, 0.5)]
        cuts.append(box([x0 + 0.5, min(y - s * 0.15, y + s), h + 1.0], [x1 - 0.5, max(y - s * 0.15, y + s), h + 7.0]) - box([x0 + 0.72, -99, h + 1.22], [x1 - 0.72, 99, h + 6.78]))
        parts.append(box([x1 - 1.6, min(y - s * 0.1, y + s * 0.4), h + 3.6], [x1 - 1.2, max(y - s * 0.1, y + s * 0.4), h + 4.8]))
    zp = h + 2.3                                                                 # transfer pump and motor
    parts += [box([2.0, -4.6, h - 0.01], [10.2, 0.4, h + 0.5]), blocked(2.4, 4.0, 1.7, -2.1, zp, h + 0.4, 0.62), blocked(3.9, 5.3, 0.7, -2.1, zp, h + 0.4, 0.9), blocked(5.2, 9.6, 1.55, -2.1, zp, h + 0.4, 0.62), M.cylinder(2.8, 0.65, 0.65, 20).translate([3.2, -1.4, zp + 0.8]),
              rev_z([(0.0, zp + 3.1), (0.65, zp + 3.1), (1.05, zp + 3.5), (1.05, zp + 3.9), (0.0, zp + 3.9)], 24).translate([3.2, -1.4, 0]), box([6.4, -2.9, zp + 1.2], [8.4, -1.3, zp + 2.2])]
    cuts += [along_x((circle((-2.1, zp), 1.9, 48) - circle((-2.1, zp), 1.38, 48)) ^ above(zp - 0.8), x, x + 0.2) - box([6.3, -3.0, zp + 1.1], [8.5, -1.2, zp + 9]) for x in np.arange(5.7, 9.3, 0.5)]
    par = rev_z([(0.0, h - 0.01), (1.5, h - 0.01), (1.5, h + 0.6), (0.7, h + 0.9), (0.7, h + 4.4), (1.5, h + 5.2), (1.5, h + 6.6), (1.15, h + 6.6), (1.15, h + 5.6), (0.4, h + 5.6), (0.4, h + 8.4), (0.0, h + 8.4)], 32)
    parts += [par.translate([5.0, 4.0, 0]), par.translate([5.0, -8.6, 0])]
    return union(parts) - union(cuts)


@solid
def barrel_pallet():
    """Four new oak barrels standing on a pallet: staves, six hoops each, the sunk heads with their boards and
    bung."""
    h = 1.6
    parts = [_plank_skid(15.6, 15.6, h, plank=2.2)]
    prof = [(2.95, 0.0), (3.2, 1.4), (3.42, 3.2), (3.52, 5.1), (3.42, 7.0), (3.2, 8.8), (2.95, 10.2)]
    b = rev_z([(0.0, 0.0)] + smooth(prof, 4) + [(2.6, 10.2), (2.55, 9.75), (0.0, 9.75)], 96)
    cuts = [box([2.0, -0.07, 0.0], [4.0, 0.07, 10.3]).rotate([0, 0, 15 * k]) ^ (M.cylinder(11, 5, 5, 24) - rev_z([(0.0, -1.0), (2.8, -1.0)] + [(r - 0.13, z) for r, z in prof] + [(2.8, 11.0), (0.0, 11.0)], 48)) for k in range(24)]
    b = b - union(cuts)
    R = lambda z: float(np.interp(z, [q[1] for q in prof], [q[0] for q in prof]))
    for z, w in ((0.15, 0.75), (1.7, 0.5), (3.2, 0.5), (6.5, 0.5), (8.0, 0.5), (9.3, 0.75)):
        b = b + rev_z([(2.4, z), (R(z) + 0.1, z), (R(z + 0.12) + 0.2, z + 0.12), (R(z + w) + 0.2, z + w), (2.4, z + w)], 96)
    b = b - union([box([x - 0.06, -2.5, 9.62], [x + 0.06, 2.5, 9.8]) for x in np.arange(-2.0, 2.1, 0.8)])
    b = b + M.cylinder(0.5, 0.35, 0.3, 14).translate([0, 1.7, 9.7])
    for x in (-3.85, 3.85):
        for y in (-3.85, 3.85):
            parts.append(b.rotate([0, 0, 13 * x + 29 * y]).translate([x, y, h - 0.02]))
    return union(parts)


def scene_columnstill():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, column_sections(), "Cocoa Brown", (CS_H, CU), 19.0, zd)
    _place(s, doubler(), "Cocoa Brown", (CS_H, CU), 48.0, zd)
    _place(s, spirit_tanks(), "Cocoa Brown", (CS_H, "Silver"), 76.0, zd)
    for x in (100.0, 119.0):
        _place(s, barrel_pallet(), "Cocoa Brown", (1.6, "Caramel"), x, zd)
    return s


# ================================================================== 4. bottling line
BL_H = 2.4


def _bottle(d=1.0):
    return rev_z([(0.0, 0.0), (0.58, 0.0), (0.58, 1.9), (0.5, 2.2), (0.3, 2.6), (0.27, 3.1), (0.34, 3.17), (0.34, 3.4), (0.0, 3.4)], 16).scale([d, d, d])


@solid
def rotary_filler():
    """A rotary bottle filler on its skid: the base with its doors, the turntable with twenty-eight bottles each under
    its valve, the filler bowl with its bolted cover, float valves and beer main, the infeed and outfeed stars and
    the slat conveyor along the front with its line of bottles."""
    h = BL_H
    parts, cuts = [_plank_skid(29.0, 25.4, h, plank=2.9)], []
    yc, zt = 2.6, h + 4.2
    m = [rev_z([(0.0, h - 0.01), (9.0, h - 0.01), (9.0, h + 0.6), (8.6, h + 0.6), (8.6, zt - 1.7), (9.9, zt - 0.4), (9.9, zt), (6.2, zt), (6.2, zt + 2.3), (9.2, zt + 5.3), (9.2, zt + 7.4), (8.9, zt + 7.7), (0.0, zt + 7.7)], 160)]
    for k in range(28):
        x, y = polar(8.1, 360.0 * k / 28)
        m.append(_bottle().translate([x, y, zt - 0.02]))
        m.append(rev_z([(0.0, zt + 3.3), (0.42, zt + 3.3), (0.62, zt + 3.5), (0.62, zt + 5.2), (0.0, zt + 5.2)], 14).translate([x, y, 0]))
        m.append(box([9.1, -0.16, zt + 5.6], [9.55, 0.16, zt + 7.1]).rotate([0, 0, 360.0 * k / 28]) ^ rev_z([(0, zt + 5.3), (9.2, zt + 5.3), (9.6, zt + 5.8), (9.6, zt + 8), (0, zt + 8)], 48))
    m += bolt_circle(0, 0, zt + 7.7, 8.3, 28, 0.2, 0.25)
    m.append(rev_z([(0.0, zt + 7.6)] + [(r, zt + z) for r, z in smooth([(7.4, 7.7), (6.6, 8.5), (4.6, 9.3), (2.4, 9.7)])] + [(2.4, zt + 11.2), (2.9, zt + 11.7), (2.9, zt + 12.3), (1.7, zt + 12.3), (1.7, zt + 14.6), (1.2, zt + 15.1), (0.0, zt + 15.1)], 112))
    m += bolt_circle(0, 0, zt + 12.3, 2.3, 10, 0.18, 0.22)
    for a in (60, 180, 300):                                                     # float valve housings on the cover
        m.append(rev_z([(0.0, zt + 8.0), (0.9, zt + 8.0), (0.9, zt + 10.6), (0.0, zt + 11.1)], 24).translate([*polar(5.2, a), 0]))
    c = [box([8.45, -1.6, h + 0.9], [9.2, 1.6, zt - 1.9]).rotate([0, 0, 45 * k + 22.5]) - box([8.0, -1.4, h + 1.1], [9.5, 1.4, zt - 2.1]).rotate([0, 0, 45 * k + 22.5]) for k in range(8)]
    c += [cut_ring(1.5, 2.0, zt + z, zt + z + 0.2, 40) for z in (12.8, 13.3, 13.8)]
    parts.append((union(m) - union(c)).translate([0, yc, 0]))
    y0, y1 = -12.3, -8.8                                                         # conveyor
    parts.append(box([-14.2, y0 + 0.3, h - 0.01], [14.2, y1 - 0.3, zt - 0.5]))
    parts.append(M.hull(union([box([-14.2, y0 + 0.3, zt - 0.9], [14.2, y1 - 0.3, zt - 0.8]), box([-14.2, y0, zt - 0.5], [14.2, y1, zt])])))
    cuts += [box([x - 0.07, y0 + 0.5, zt - 0.18], [x + 0.07, y1 - 0.5, zt + 0.01]) for x in np.arange(-13.8, 14.0, 0.7)]
    for x in np.arange(-13.0, 14.0, 6.5):
        cuts.append(box([x - 2.4 + 2.2, y0 - 1, h + 0.7], [x + 2.4 + 2.2, y0 + 0.5, zt - 1.7]) if x < 10 else box([13.4, y0 - 1, h + 0.7], [13.9, y0 + 0.5, zt - 1.7]))
    bt = [_bottle().translate([x, -10.55, zt - 0.02]) for x in np.arange(-13.2, 13.3, 1.5)]
    bt += [box([-14.2, y0 + 0.35, zt - 0.01], [14.2, y0 + 0.75, zt + 0.9]), box([-14.2, y1 - 0.75, zt - 0.01], [14.2, y1 - 0.35, zt + 0.9])]
    for x in (-6.6, 6.6):                                                        # stars
        star = CS([np.array([polar(2.6 if (k % 4) < 2 else 1.9, 360 * k / 32) for k in range(32)])])
        bt += [ext_z(star, zt - 0.6, zt + 0.5).translate([x, -7.6, 0]), M.cylinder(zt + 1.4 - h, 0.9, 0.9, 24).translate([x, -7.6, h - 0.01]),
               M.hull(union([M.cylinder(0.02, 0.9, 0.9, 32), M.cylinder(0.02, 1.9, 1.9, 32).translate([0, 0, 1.0])])).translate([x, -7.6, zt - 1.6])]
    return union([union(parts) - union(cuts)] + bt)


@solid
def crowner_pallet():
    """The crowner and the labeller on one skid: the crowner's twelve heads under their hopper of crown corks, the
    labeller with its bottle table, gum drum, label magazine and guards."""
    h = BL_H
    parts, cuts = [_plank_skid(26.0, 24.0, h, plank=2.9)], []
    zt = h + 4.2
    cr = [rev_z([(0.0, h - 0.01), (5.0, h - 0.01), (5.0, h + 0.6), (4.6, h + 0.6), (4.6, zt - 1.3), (5.6, zt - 0.3), (5.6, zt), (2.7, zt), (2.7, zt + 2.2), (5.0, zt + 4.5), (5.0, zt + 6.9), (4.5, zt + 7.4), (2.0, zt + 7.8), (2.0, zt + 9.0),
                 (4.3, zt + 11.3), (4.3, zt + 13.4), (3.8, zt + 13.4), (3.8, zt + 12.0), (2.4, zt + 11.6), (0.0, zt + 11.6)], 112)]
    for k in range(12):
        x, y = polar(4.2, 30 * k)
        cr += [_bottle().translate([x, y, zt - 0.02]), rev_z([(0.0, zt + 3.3), (0.5, zt + 3.3), (0.65, zt + 3.45), (0.65, zt + 5.5), (0.0, zt + 5.5)], 16).translate([x, y, 0])]
        cr.append(M.cylinder(0.7, 0.35, 0.35, 12).translate([*polar(4.1, 30 * k + 15), zt + 7.3]))
    rng = np.random.default_rng(3)
    cr += [M.cylinder(0.35, 0.42, 0.42, 10).rotate([rng.uniform(-14, 14), rng.uniform(-14, 14), 0]).translate([*polar(3.3 * math.sqrt(rng.uniform(0, 1)), rng.uniform(0, 360)), zt + 11.45 + rng.uniform(0, 0.25)]) for _ in range(70)]   # crown corks
    parts.append(union(cr).translate([-6.6, 0.0, 0]))
    x0, x1, y0, y1 = 1.4, 12.2, -9.4, 9.4                                        # labeller
    lb = [box([x0, y0, h - 0.01], [x1, y1, zt - 0.4]), box([x0 - 0.35, y0 - 0.35, zt - 0.75], [x1 + 0.35, y1 + 0.35, zt])]
    for y in (y0, y1):
        s = -1 if y < 0 else 1
        cuts += [box([x0 + 0.6, min(y - s * 0.2, y + s), h + 0.7], [x1 - 0.6, max(y - s * 0.2, y + s), zt - 1.3]) - box([x0 + 0.85, -99, h + 0.95], [x1 - 0.85, 99, zt - 1.55])]
    lb.append(M.cylinder(0.6, 4.0, 4.0, 72).translate([6.8, -4.6, zt - 0.02]))
    lb += [_bottle().translate([*polar(3.3, 36 * k, (6.8, -4.6)), zt + 0.55]) for k in range(10)]
    lb.append(rev_z([(0.0, zt), (2.0, zt), (2.0, zt + 1.4), (1.3, zt + 2.1), (1.3, zt + 6.0), (1.9, zt + 6.6), (1.9, zt + 8.4), (1.4, zt + 8.9), (0.0, zt + 8.9)], 40).translate([6.8, -4.6, 0]))
    drum = [M.cylinder(4.6, 2.5, 2.5, 56)] + [box([2.4, -0.6, 0.5], [2.75, 0.6, 4.1]).rotate([0, 0, 60 * k]) for k in range(6)] + [M.cylinder(5.4, 0.7, 0.7, 20)]
    lb.append(union(drum).translate([6.8, 2.6, zt - 0.02]))
    lb.append(M.cylinder(4.0, 1.3, 1.3, 32).translate([10.4, 4.6, zt - 0.02]) + M.cylinder(4.7, 0.5, 0.5, 16).translate([10.4, 4.6, zt - 0.02]))
    lb.append(box([2.2, 5.6, zt - 0.02], [7.4, 8.8, zt + 3.4]))                  # label magazine: its stacks
    cuts += [box([2.0 + 1.75 * k, 5.4, zt + 0.6], [2.0 + 1.75 * k + 0.2, 9.0, zt + 9]) for k in (1, 2)] + [box([2.1, 5.3, z], [7.5, 5.72, z + 0.12]) for z in np.arange(zt + 0.6, zt + 3.2, 0.42)]
    parts += lb
    parts += [boss_x(x1, y, h + 2.0, 0.9, 0.44, 24) for y in (-5.0, 5.0)]
    return union(parts) - union(cuts)


@solid
def bottle_soaker():
    """The bottle washer on its skid: the long soaking tank in its panelled case with inspection doors, the round
    housings of the carrier chain at each end, bottles going in on their table, the pumps, the vent stacks and the
    thermometers."""
    h = BL_H
    parts, cuts = [_plank_skid(37.0, 25.4, h, plank=3.05)], []
    y0, y1 = -8.6, 8.6
    zc, r = h + 9.0, 5.6
    prof = cs_union([CS.square((22.0, 14.6)).translate((-9.0, h - 0.01)), circle((-9.0, zc), r, 96), circle((13.0, zc), r, 96), CS.square((6.0, zc - h)).translate((-13.0, h - 0.01)), CS.square((6.0, zc - h)).translate((11.0, h - 0.01))])
    parts.append(along_y(prof, y0, y1))
    parts.append(along_y(cs_union([CS.square((30.6, 0.9)).translate((-13.3, h - 0.01))]), y0 - 0.4, y1 + 0.4))
    for y, s in ((y0, -1), (y1, 1)):
        out = lambda a, b: sorted((y + s * a, y + s * b))
        for xc in (-9.0, 13.0):                                                  # chain housings, their covers and bearings
            parts.append(along_y(circle((xc, zc), 4.9, 96), *out(-0.1, 0.4)))
            parts += [bolt_y(xc + dx, y + s * 0.4, zc + dz, s, 0.2) for dx, dz in (polar(4.45, 30 * k + 15) for k in range(12))]
            parts += [boss_y(xc, y + s * 0.38, zc, 1.5, s * 0.9, 36), boss_y(xc, y + s * 1.25, zc, 0.7, s * 0.4, 20)]
        for x in (-3.6, 2.0, 7.4):                                               # inspection doors: frame, handle, hinges
            w = 2.1
            parts.append(along_y(rrect(x - w, h + 2.4, x + w, h + 7.6, 0.4), *out(-0.1, 0.35)))
            cuts.append(along_y(rrect(x - w + 0.45, h + 2.85, x + w - 0.45, h + 7.15, 0.3) - rrect(x - w + 0.65, h + 3.05, x + w - 0.65, h + 6.95, 0.25), *out(0.15, 0.6)))
            parts += [boss_y(x + w - 0.8, y + s * 0.33, h + 5.0, 0.42, s * 0.4, 16)] + [box([x - w - 0.3, out(0, 0.42)[0], z], [x - w + 0.3, out(0, 0.42)[1], z + 0.7]) for z in (h + 3.0, h + 6.3)]
        for x in (-2.6, 1.4, 5.4):                                               # louvres
            cuts += [box([x, out(-0.25, 1)[0], z], [x + 2.6, out(-0.25, 1)[1], z + 0.25]) for z in np.arange(h + 9.4, h + 12.2, 0.6)]
    for x in np.arange(-6.0, 12.0, 4.4):                                         # seams over the top, their bolts
        parts.append(box([x - 0.3, y0, h + 14.5], [x + 0.3, y1, h + 14.95]))
        parts += [bolt_z(x, y, h + 14.95, 0.18, 0.22) for y in np.arange(-7.6, 7.7, 1.9)]
    for x in (-3.8, 5.0):                                                        # vents
        parts.append(rev_z([(0.0, h + 14.4), (2.1, h + 14.4), (2.1, h + 15.0), (1.6, h + 15.4), (1.6, h + 18.2), (2.5, h + 19.1), (2.5, h + 19.5), (0.0, h + 20.6)], 48).translate([x, 0, 0]))
    tx = -17.6                                                                   # infeed table with its rows of bottles
    parts.append(box([tx, y0 + 0.6, h - 0.01], [-9.0, y1 - 0.6, h + 3.4]))
    parts.append(M.hull(union([box([tx, y0 + 0.6, h + 3.0], [-9.0, y1 - 0.6, h + 3.1]), box([tx - 0.4, y0 + 0.2, h + 3.4], [-9.0, y1 - 0.2, h + 3.9])])))
    for y in np.arange(-6.8, 6.9, 1.7):
        parts += [_bottle().translate([x, y, h + 3.88]) for x in (tx + 0.7, tx + 2.3)]
    cuts += [box([tx - 1, y - 0.1, h + 3.72], [tx + 2.9, y + 0.1, h + 4.6]) for y in np.arange(-5.95, 6.0, 1.7)]
    return union(parts) - union(cuts)


@solid
def bottle_cases():
    """A pallet of wooden bottle cases, four tiers of twelve: slatted sides with hand holds and corner irons, the top
    tier open with the necks of its bottles showing. The bottles' necks print green."""
    h = 1.6
    parts, cuts = [_plank_skid(17.0, 16.4, h, plank=2.4)], []
    L, W, H = 5.4, 3.95, 3.0
    necks = []
    for t in range(4):
        z = h - 0.01 + t * H
        for i in range(3):
            for j in range(4):
                x, y = (i - 1) * (L + 0.14), (j - 1.5) * (W + 0.1)
                parts.append(box([x - L / 2, y - W / 2, z], [x + L / 2, y + W / 2, z + H + 0.01]))
                if t == 3:
                    cuts.append(box([x - L / 2 + 0.35, y - W / 2 + 0.35, z + H - 1.1], [x + L / 2 - 0.35, y + W / 2 - 0.35, z + H + 1]))
                    necks += [rev_z([(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.3, 0.9), (0.27, 1.9), (0.34, 1.97), (0.34, 2.3), (0.0, 2.3)], 14).translate([x + dx, y + dy, z + H - 1.12]) for dx in (-1.76, -0.59, 0.59, 1.76) for dy in (-1.08, 0.0, 1.08)]
        for zz in (z + 0.95, z + 1.9):                                           # slats
            cuts += [box([-9, s * 8.05 - 0.2, zz], [9, s * 8.05 + 0.2, zz + 0.2]) for s in (-1, 1)] + [box([s * 8.25 - 0.2, -9, zz], [s * 8.25 + 0.2, 9, zz + 0.2]) for s in (-1, 1)]
        for j in range(4):                                                       # hand holds in the ends
            y = (j - 1.5) * (W + 0.1)
            cuts += [box([s * 8.25 - 0.45, y - 0.6, z + 1.25], [s * 8.25 + 0.45, y + 0.6, z + 1.75]) for s in (-1, 1)]
    return union(parts) - union(cuts) + union(necks)


def scene_bottling():
    L = ft(50.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, bottle_soaker(), "Cocoa Brown", (BL_H, "Light Gray"), 29.0, zd)
    _place(s, rotary_filler(), "Cocoa Brown", (BL_H, "Silver"), 68.0, zd)
    _place(s, crowner_pallet(), "Cocoa Brown", (BL_H, "Green"), 102.0, zd)
    for x in (131.0, 154.0):
        _place(s, bottle_cases(), "Caramel", (13.6, "Green"), x, zd)
    return s


SCENES = {"brewhouse": scene_brewhouse, "columnstill": scene_columnstill, "bottling": scene_bottling}
