"""Flatcar loads: the trades batch (LOADS_TRADES.md): brewery and distillery, Main Street, mining. Made for the
0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3: every overhang 45 degrees or less (or 0.5 mm
or less, or a short bridge), nothing floating, no sealed pockets, colour changes on the 0.2 mm grid, at most one
per piece. Generic hardware: no maker's, brand or bank's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, cut_ring, polar
from .flatloads5c import bolt_circle
from .flatloads6 import hand_y
from .flatloads6b import blocked
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


def smooth(pts, n=7):
    """A soft curve (Catmull-Rom) through profile points [(r, z), ...]: spun copper, not cones."""
    p = np.array(pts, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(tuple(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)))
    return out + [tuple(p[-1])]


def rivets(r, z, n, a0=0.0, rb=0.2, h=0.22, skip=()):
    """A row of rivet heads round a vertical wall of radius r; skip: (from, to) angle ranges left clear."""
    out = []
    for k in range(n):
        a = (a0 + 360.0 * k / n) % 360
        if any(lo <= a <= hi for lo, hi in skip):
            continue
        out.append(M.cylinder(h + 0.15, rb, rb * 0.7, 8).rotate([0, 90, 0]).translate([r - 0.15, 0, z]).rotate([0, 0, a]))
    return out


def above(z):
    """The half plane of a (y, z) or (x, z) section above z."""
    return poly([(-99, z), (99, z), (99, 99), (-99, 99)])


# ================================================================== 1. copper pot stills
PS_H = 2.4                   # skids and pallets: brown below, the copper (or brass) above


def _swan(r0, r1, z0, R, L, seg=40):
    """The neck's top turning over to 45 degrees: from (0, 0, z0), radius r0, round a bend of radius R, then a
    straight L at 45 degrees up tapering to r1. Its underside never passes 45 degrees. Returns the solid and
    its end (x, z)."""
    ring = lambda x, z, a, r: M.cylinder(0.02, r, r, seg).rotate([0, a, 0]).translate([x, 0, z])
    st = [(R - R * math.cos(math.radians(a)), z0 + R * math.sin(math.radians(a)), a, r0 + (r1 - r0) * 0.4 * a / 45) for a in np.linspace(0, 45, 10)]
    x, z = st[-1][0] + L / S2, st[-1][1] + L / S2
    st.append((x, z, 45.0, r1))
    return union([M.batch_hull([ring(*a), ring(*b)]) for a, b in zip(st, st[1:])]), (x, z)


def _still(lower, neck, r_belt, z_belt, swan, seams):
    """A pot still on its shipping skid from its two profiles: the pot up to the neck, then the neck."""
    h = PS_H
    parts, cuts = [_plank_skid(27.4, 25.4, h, plank=3.0)], []
    prof = [(0.0, h - 0.01), (lower[0][0], h - 0.01)] + [(r, h + z) for r, z in smooth(lower)] + [(r, h + z) for r, z in smooth(neck)][1:]
    ztop = h + neck[-1][1]
    parts.append(rev_z(prof + [(0.0, ztop)], 160))
    parts.append(rev_z([(r_belt - 1.0, h + z_belt - 1.0), (r_belt, h + z_belt - 1.0), (r_belt + 0.55, h + z_belt - 0.4), (r_belt + 0.55, h + z_belt + 0.5), (r_belt - 1.0, h + z_belt + 0.5)], 160))   # the pot's bolted flange
    parts += bolt_circle(0, 0, h + z_belt + 0.5, r_belt + 0.2, 40, 0.2, 0.28)
    cuts.append(cut_ring(r_belt + 0.42, r_belt + 2.0, h + z_belt - 0.02, h + z_belt + 0.12, 160))
    parts.append(M.cylinder(0.9, lower[0][0] + 0.9, lower[0][0] + 0.9, 160).translate([0, 0, h - 0.01]))   # foot ring, holding-down bolts
    parts += bolt_circle(0, 0, h + 0.88, lower[0][0] + 0.45, 16, 0.24, 0.3, 11.25)
    for r, z, n in seams:                                                        # riveted seams
        parts += rivets(r, h + z, n)
    # neck top: a bolted flange, the swan neck turned over to 45 degrees, its open flange with a cover
    rn, L, R = neck[-1][0], swan[0], swan[1]
    parts.append(rev_z([(0.0, ztop - 1.6), (rn, ztop - 1.6), (rn + 0.55, ztop - 1.0), (rn + 0.55, ztop - 0.02), (0.0, ztop - 0.02)], 72))
    parts += bolt_circle(0, 0, ztop - 0.02, rn + 0.27, 12, 0.17, 0.22)
    sw, (xe, ze) = _swan(rn, rn * 0.82, ztop - 0.1, R, L)
    parts.append(sw)
    re = rn * 0.82
    end = M.cylinder(0.7, re + 0.6, re + 0.6, 48) + M.cylinder(0.95, re + 0.05, re + 0.05, 48)
    end = union([end] + [bolt_z(*polar(re + 0.3, 45 * k), 0.7, 0.16, 0.2) for k in range(8)]).translate([0, 0, -0.35]).rotate([0, 45, 0]).translate([xe, 0, ze])
    below = along_y(poly([(xe - 9, ze - 9 - re * S2), (xe + 9, ze + 9 - re * S2), (xe + 9, ze - 30)]), -9, 9)     # nothing hangs below the pipe's own line
    parts.append(end - below)
    return parts, cuts


def _manway(x, z, r=1.9):
    """A manway on the pot's side, facing +x: the ring, the domed door with its crossbar and dogs."""
    m = [boss_x(x - 0.6, 0, z, r, 1.0, 48), boss_x(x + 0.35, 0, z, r - 0.45, 0.42, 40), box([x + 0.7, -r + 0.3, z - 0.22], [x + 1.15, r - 0.3, z + 0.22]), boss_x(x + 1.1, 0, z, 0.36, 0.4, 16)]
    m += [bolt_x(x + 0.39, *(np.array(polar(r - 0.22, 45 * k + 22.5)) + np.array([0.0, z])), 1, 0.17) for k in range(8)]
    return union(m)


def _port(x, z, r=0.8):
    """A sight glass facing +x: a ring standing proud, its glass sunk."""
    return boss_x(x, 0, z, r, 0.44, 32) - cyl_x(x + 0.15, x + 2, 0, z, r - 0.28, 24)


def _valve(x, y, z0, d=1.0):
    """A gate valve standing on the skid beside the pot: pipe up from the timbers, body, bonnet, handwheel."""
    m = rev_z([(0.0, z0 - 0.01), (0.7, z0 - 0.01), (0.7, z0 + 0.3), (0.5, z0 + 0.3), (0.5, z0 + 1.0), (0.9, z0 + 1.4), (0.9, z0 + 2.4), (0.55, z0 + 2.7), (0.55, z0 + 3.2), (0.25, z0 + 3.3), (0.25, z0 + 3.6),
               (1.0, z0 + 4.35), (1.0, z0 + 4.65), (0.0, z0 + 4.65)], 28)
    m = m - union([M.cylinder(2, 0.24, 0.24, 12).translate([*polar(0.62, 90 * k + 45), z0 + 3.9]) for k in range(4)])
    return m.scale([d, d, d]).translate([x, y, z0 * (1 - d)])


@solid
def wash_still():
    """The wash still: a big copper pot still on its skid, onion shouldered, with a boil ball in its neck and the
    swan neck turned over; the bolted belt, riveted seams, manway, two sight glasses in the neck, the vacuum
    valve, the charge and drain pipes with their valves."""
    h = PS_H
    lower = [(10.0, 0.0), (10.9, 1.6), (11.6, 3.4), (11.9, 5.2), (11.9, 7.0), (11.6, 8.2), (10.7, 9.7), (9.0, 11.2), (6.9, 12.5), (5.2, 13.9), (4.35, 15.5), (4.1, 17.0)]
    neck = [(4.1, 17.0), (4.9, 18.2), (5.25, 19.4), (4.9, 20.6), (3.9, 21.8), (3.1, 23.2), (2.7, 24.8), (2.5, 26.4)]
    parts, cuts = _still(lower, neck, 11.9, 6.2, (3.2, 3.2), ((11.72, 4.0, 60), (4.2, 16.3, 26)))
    parts.append(rev_z([(3.0, h + 16.3), (4.05, h + 16.3), (4.55, h + 16.8), (4.55, h + 17.4), (3.0, h + 17.4)], 96))                     # neck joint
    parts.append(_manway(11.75, h + 3.6, 1.9).rotate([0, 0, -98]))
    parts.append(_manway(11.75, h + 3.6, 1.9).rotate([0, 0, 82]))
    for a in (-70, 110):
        parts.append(_port(2.75, h + 23.9, 0.75).rotate([0, 0, a]))
    parts.append(rev_z([(0.0, 0.0), (0.8, 0.0), (0.8, 2.0), (1.15, 2.4), (1.15, 2.8), (0.5, 3.1), (0.5, 3.7), (0.0, 3.8)], 24).translate([-7.2, 3.6, h + 10.6]))                      # vacuum valve on the shoulder
    parts.append(rev_z([(0.0, 0.0), (0.55, 0.0), (0.55, 2.2), (0.95, 2.6), (0.95, 3.0), (0.0, 3.0)], 20).translate([-5.6, -5.4, h + 10.4]))                                       # charging pipe
    for x, y in ((12.2, 11.2), (-12.2, 11.2), (12.2, -11.2)):
        parts.append(_valve(x, y, h))
    for x, y in ((12.2, 11.2), (-12.2, 11.2), (12.2, -11.2)):                    # their pipes into the pot, lying on the timbers
        a = math.degrees(math.atan2(y, x))
        parts.append(along_x(cs_union([circle((0, h + 0.55), 0.55, 24), poly([(-0.5, h - 0.01), (0.5, h - 0.01), (0.5, h + 0.55), (-0.5, h + 0.55)])]), 9.0, 16.4).rotate([0, 0, a]))
    return union(parts) - union(cuts)


@solid
def spirit_still():
    """The spirit still: the smaller, lantern-shaped pot with a tall straight neck, on its skid: riveted seams all
    up the neck, the bolted belt, manway, sight glasses, vacuum valve, pipes and valves."""
    h = PS_H
    lower = [(8.6, 0.0), (9.5, 1.5), (10.2, 3.2), (10.5, 4.9), (10.5, 6.2), (10.1, 7.6), (9.0, 8.9), (7.6, 9.7), (6.6, 10.6), (6.35, 11.8)]
    neck = [(6.35, 11.8), (6.7, 12.9), (6.6, 14.2), (5.7, 15.8), (4.5, 17.6), (3.5, 19.8), (2.8, 22.2), (2.4, 24.6)]
    parts, cuts = _still(lower, neck, 10.5, 5.6, (2.8, 3.0), ((10.32, 3.6, 54), (6.4, 11.2, 36)))
    parts.append(rev_z([(5.0, h + 11.1), (6.3, h + 11.1), (6.85, h + 11.65), (6.85, h + 12.2), (5.0, h + 12.2)], 112))
    parts.append(_manway(10.35, h + 3.2, 1.75).rotate([0, 0, -98]))
    parts.append(_manway(10.35, h + 3.2, 1.75).rotate([0, 0, 82]))
    for a in (-64, 116):
        parts.append(_port(6.5, h + 13.55, 0.8).rotate([0, 0, a]))
    parts.append(rev_z([(0.0, 0.0), (0.7, 0.0), (0.7, 1.8), (1.05, 2.2), (1.05, 2.6), (0.45, 2.9), (0.45, 3.4), (0.0, 3.5)], 24).translate([-7.9, 3.0, h + 8.4]))
    for x, y in ((11.4, 10.6), (-11.4, 10.6), (11.4, -10.6)):
        parts.append(_valve(x, y, h))
        a = math.degrees(math.atan2(y, x))
        parts.append(along_x(cs_union([circle((0, h + 0.55), 0.55, 24), poly([(-0.5, h - 0.01), (0.5, h - 0.01), (0.5, h + 0.55), (-0.5, h + 0.55)])]), 7.6, 15.5).rotate([0, 0, a]))
    return union(parts) - union(cuts)


@solid
def condenser_pallet():
    """What goes with the stills, on a pallet: a copper worm (ten turns of pipe between its three straps), two
    shell-and-tube condensers standing on their feet, and the two lyne arms lying in front."""
    h = PS_H
    parts, cuts = [_plank_skid(27.0, 25.4, h, plank=3.0)], []
    xw, yw, rw, rt, p = -6.4, 3.6, 5.6, 0.72, 1.18                               # the worm: every turn sits on the last
    coil = []
    turns = 10
    for k in range(turns):
        z = h + rt * 0.75 + k * p
        coil.append(M.revolve(CS.circle(rt, 20).translate((rw, 0.0)), 112).translate([0, 0, z]))
    ztop = h + rt * 0.75 + (turns - 1) * p + rt
    for a in (30, 150, 270):                                                     # straps up the outside, their feet
        parts.append(box([rw + 0.3, -0.65, h - 0.01], [rw + rt + 0.35, 0.65, ztop + 0.1]).rotate([0, 0, a]).translate([xw, yw, 0]))
        parts += [bolt_x(rw + rt + 0.35, 0, z, 1, 0.24).rotate([0, 0, a]).translate([xw, yw, 0]) for z in np.arange(h + 1.4, ztop - 0.5, 2.36)]
    parts.append(union(coil).translate([xw, yw, 0]))
    parts.append(rev_z([(0.0, ztop - 1.2), (0.72, ztop - 1.2), (0.72, ztop + 1.5), (1.15, ztop + 1.95), (1.15, ztop + 2.45), (0.0, ztop + 2.45)], 24).translate([xw + rw, yw, 0]))            # its head, turned up, flanged
    cond = [rev_z([(0.0, h - 0.01), (2.9, h - 0.01), (2.9, h + 0.6), (2.45, h + 0.6), (2.45, h + 2.4), (2.95, h + 2.9), (2.95, h + 3.6), (2.45, h + 3.6), (2.45, h + 16.4), (2.95, h + 16.9), (2.95, h + 17.6), (2.45, h + 17.6),
                   (2.45, h + 18.4), (1.9, h + 19.3), (1.2, h + 19.8), (1.2, h + 20.6), (1.65, h + 21.05), (1.65, h + 21.6), (0.0, h + 21.6)], 72)]
    cond += bolt_circle(0, 0, h + 3.6, 2.7, 16, 0.15, 0.2) + bolt_circle(0, 0, h + 17.6, 2.7, 16, 0.15, 0.2) + bolt_circle(0, 0, h + 21.6, 1.35, 8, 0.15, 0.2)
    for z in (h + 7.0, h + 10.0, h + 13.0):                                      # bands
        cond.append(rev_z([(2.0, z - 0.3), (2.45, z - 0.3), (2.65, z - 0.1), (2.65, z + 0.4), (2.0, z + 0.4)], 72))
    cond += [boss_x(2.4, 0, h + 5.2, 0.8, 0.9, 28), boss_x(2.4, 0, h + 14.6, 0.8, 0.9, 28)]
    cond += [bolt_x(3.3, *(np.array(polar(0.55, 60 * k)) + np.array([0.0, zz])), 1, 0.13) for k in range(6) for zz in (h + 5.2, h + 14.6)]
    cond = union(cond)
    for x, y, a in ((5.2, 6.8, 200), (10.2, 0.2, 250)):
        parts.append(cond.rotate([0, 0, a]).translate([x, y, 0]))
    for y in (-6.6, -10.6):                                                      # lyne arms, tapering, a flange each end
        z = h + 1.5
        seg = [blocked(-11.6 + k * 2.3, -11.6 + (k + 1) * 2.3 + 0.02, 1.62 - 0.05 * k, y, z, h - 0.01, 0.62) for k in range(10)]
        parts += seg + [blocked(-12.2, -11.4, 1.95, y, z + 0.0, h - 0.01, 0.7), blocked(11.3, 12.1, 1.6, y, z, h - 0.01, 0.7)]
        parts += [bolt_x(-12.2, y + dy, z + dz, -1, 0.15) for dy, dz in (polar(1.68, 45 * k + 22.5) for k in range(8)) if dz > -1.1]
        parts.append(blocked(-1.6, -0.8, 1.72, y, z, h - 0.01, 0.7))
    return union(parts) - union(cuts)


@solid
def spirit_safe_pallet():
    """The still house's brass on a pallet: the spirit safe with its glazed sides, padlocks and pipes, a rotary hand
    pump, two gate valves and three sight lanterns."""
    h = PS_H
    parts, cuts = [_plank_skid(17.0, 22.0, h, plank=2.85)], []
    x0, x1, y0, y1 = -7.0, 3.6, 2.4, 6.8                                         # the safe: plinth, glazed case, lid
    zb, zt = h + 1.6, h + 7.4
    parts.append(box([x0 - 0.5, y0 - 0.5, h - 0.01], [x1 + 0.5, y1 + 0.5, h + 0.7]))
    parts.append(box([x0, y0, h + 0.6], [x1, y1, zt]))
    parts.append(M.hull(union([box([x0, y0, zt - 0.6], [x1, y1, zt - 0.59]), box([x0 - 0.55, y0 - 0.55, zt - 0.05], [x1 + 0.55, y1 + 0.55, zt + 0.35])])))
    parts.append(M.hull(union([box([x0 - 0.3, y0 - 0.3, zt + 0.34], [x1 + 0.3, y1 + 0.3, zt + 0.45]), box([x0 + 0.9, y0 + 0.9, zt + 1.1], [x1 - 0.9, y1 - 0.9, zt + 1.2])])))
    n = 4
    w = (x1 - x0 - 0.5) / n
    for k in range(n):                                                           # panes, sunk, each with its receiver behind
        a, b = x0 + 0.5 + k * w, x0 + k * w + w
        for ya, yb, yr in ((y0 - 1, y0 + 0.55, y0 + 0.55), (y1 - 0.55, y1 + 1, y1 - 0.55)):
            cuts.append(along_y(poly([(a, zb), (b, zb), (b, zt - 1.6), (b - 0.75, zt - 0.85), (a + 0.75, zt - 0.85), (a, zt - 1.6)]), ya, yb))
    glass = []
    for k in range(n):
        xm = x0 + 0.25 + (k + 0.5) * w
        for y in (y0 + 0.62, y1 - 0.62):
            glass.append(rev_z([(0.0, zb - 0.01), (0.62, zb - 0.01), (0.62, zb + 1.5), (0.3, zb + 1.9), (0.3, zb + 3.0), (0.0, zb + 3.2)], 20).translate([xm, y, 0]))
    for ya, yb in ((y0 + 0.7, y0 + 1.7), (y1 - 1.7, y1 - 0.7)):
        for x, sx in ((x0, -1), (x1, 1)):
            cuts.append(box([min(x - sx * 0.35, x + sx), ya, zb], [max(x - sx * 0.35, x + sx), yb, zt - 1.5]))
    for x in (-4.6, 1.2):                                                        # padlocks hung on the front
        parts.append(M.hull(union([box([x - 0.5, y0 - 0.55, zt - 0.75], [x + 0.5, y0, zt - 0.2]), box([x - 0.5, y0 - 0.01, zt - 1.3], [x + 0.5, y0, zt - 1.2])])))
    pump = [box([-2.0, -1.6, h - 0.01], [2.0, 1.6, h + 0.6]), along_y(cs_union([circle((0, h + 3.4), 2.3, 48), poly([(-1.5, h + 0.5), (1.5, h + 0.5), (2.3 / S2, h + 3.4 - 2.3 / S2), (-2.3 / S2, h + 3.4 - 2.3 / S2)])]), -1.1, 1.1)]
    pump += [boss_y(0, -1.1, h + 3.4, 0.9, -0.45, 24), M.cylinder(1.4, 0.8, 0.8, 24).translate([0, 0, h + 5.4]), M.cylinder(0.45, 1.25, 1.25, 28).translate([0, 0, h + 6.35])]
    pump += [bolt_y(dx, -1.1, h + 3.4 + dz, -1, 0.2) for dx, dz in (polar(1.85, 45 * k + 22.5) for k in range(8))]
    pump += [M.hull(union([box([-0.3, -1.56, h + 3.1], [0.3, -1.1, h + 3.7]), box([2.0, -1.56, h + 5.4], [2.5, -1.1, h + 5.9])]))]
    parts.append(union(pump).translate([-4.6, -5.4, 0]))
    for x, y in ((1.0, -8.2), (1.0, -3.6)):
        parts.append(_valve(x, y, h, 1.45))
    lantern = rev_z([(0.0, h - 0.01), (1.45, h - 0.01), (1.45, h + 0.6), (1.0, h + 0.6), (1.0, h + 3.4), (1.45, h + 3.85), (1.45, h + 4.4), (0.6, h + 4.9), (0.6, h + 5.4), (0.0, h + 5.5)], 32)
    lantern = lantern + union([box([1.0, -0.2, h + 0.5], [1.4, 0.2, h + 3.9]).rotate([0, 0, 60 * k]) for k in range(6)])
    for y in (-8.6, -4.6, 5.0):
        parts.append(lantern.translate([6.0, y, 0]))
    return union([union(parts) - union(cuts)] + glass)


def scene_stills():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    cu = "Copper Brown Metallic"
    _place(s, wash_still(), "Cocoa Brown", (PS_H, cu), 22.0, zd, rz=180.0)
    _place(s, spirit_still(), "Cocoa Brown", (PS_H, cu), 56.0, zd, rz=180.0)
    _place(s, condenser_pallet(), "Cocoa Brown", (PS_H, cu), 90.0, zd)
    _place(s, spirit_safe_pallet(), "Cocoa Brown", (PS_H, "Gold"), 119.0, zd)
    return s


# ================================================================== 2. bank vault doors
VD_R = 12.5                  # the doors: 7 ft across
VD_Z = 3.0                   # steel below, the brass above (the doors print on their backs)
VB_H = 2.4                   # rack, cribs and pallets: brown below


def dial(x, y, z, r, ticks=12):
    """A dial or time lock face looking up: a bezel, the sunk face, its tick marks and knob."""
    m = M.cylinder(0.55, r, r, 36).translate([x, y, z - 0.02]) - M.cylinder(1, r - 0.24, r - 0.24, 36).translate([x, y, z + 0.33])
    m = m + union([box([r - 0.55, -0.09, z + 0.2], [r - 0.15, 0.09, z + 0.5]).rotate([0, 0, 360 * k / ticks]).translate([x, y, 0]) for k in range(ticks)])
    return m + M.cylinder(0.75, r * 0.28, r * 0.22, 16).translate([x, y, z])


@solid
def vault_door_inside():
    """A round bank vault door lying on its back with its bolt work up: the stepped plug, twenty-four bolts thrown
    from its rim, the carrier bars and their guides running in to the drive ring, the pinions, three time locks in
    their case, the two combination locks, the polished ring round the works. Steel below, brass above."""
    parts, cuts = [], []
    parts.append(rev_z([(0.0, 0.0), (VD_R - 0.3, 0.0), (VD_R, 0.3), (VD_R, 1.0), (12.0, 1.0), (12.0, 1.8), (11.0, 1.8), (11.0, 2.6), (10.7, 2.6), (10.7, 2.4), (0.0, 2.4)], 180))
    parts.append(rev_z([(10.0, 2.3), (10.7, 2.3), (10.7, 3.9), (10.45, 4.15), (10.25, 4.15), (10.0, 3.9)], 180))                                # polished ring
    for k in range(24):
        a = 15.0 * k
        bolt = along_x(cs_union([circle((0, 2.35), 0.55, 24), poly([(-0.42, 1.79), (0.42, 1.79), (0.42, 2.35), (-0.42, 2.35)])]), 10.6, 11.85)   # the bolt, on the plug's step
        bar = box([5.9, -0.42, 2.39], [10.1, 0.42, 3.3]) + box([7.6, -0.75, 2.39], [8.5, 0.75, 3.6])                                              # its carrier bar and guide
        parts += [bolt.rotate([0, 0, a]), bar.rotate([0, 0, a])]
        parts.append(bolt_z(*polar(8.05, a), 3.6, 0.24, 0.22))
    parts.append(rev_z([(4.9, 2.39), (6.6, 2.39), (6.6, 3.5), (6.35, 3.75), (5.15, 3.75), (4.9, 3.5)], 144))                                     # drive ring, its bolts
    parts += [bolt_z(*polar(5.75, 15.0 * k + 7.5), 3.74, 0.22, 0.22) for k in range(24)]
    for a in (45, 165, 285):                                                     # pinions on the ring
        x, y = polar(5.75, a)
        g = [polar(0.95 if j % 2 else 1.25, 18 * j) for j in range(20)]
        parts += [ext_z(poly([(x + u, y + v) for u, v in g]), 3.7, 4.5), M.cylinder(0.35, 0.45, 0.45, 6).translate([x, y, 4.48])]
    parts.append(ext_z(rrect(-3.7, -0.9, 3.7, 1.9, 0.5), 2.39, 3.9))             # time lock case, three clocks under their glass
    parts += [dial(x, 0.5, 3.9, 1.05) for x in (-2.35, 0.0, 2.35)]
    for x in (-1.9, 1.9):                                                        # combination locks, their spindles
        parts.append(ext_z(rrect(x - 1.15, -3.5, x + 1.15, -1.5, 0.3), 2.39, 3.5))
        parts += [bolt_z(x + dx, -2.5 + dy, 3.5, 0.18, 0.2) for dx in (-0.85, 0.85) for dy in (-0.7, 0.7)]
        parts.append(M.cylinder(0.45, 0.45, 0.45, 24).translate([x, -2.5, 3.48]))
    parts.append(box([-0.4, -4.95, 2.39], [0.4, -1.0, 3.2]))
    parts.append(ext_z(rrect(-2.6, 2.3, 2.6, 3.7, 0.3), 2.39, 3.3))              # the relocker's plate
    parts += [bolt_z(x, 3.0, 3.3, 0.2, 0.22) for x in (-2.0, -0.7, 0.7, 2.0)]
    parts += [bolt_z(*polar(12.25, 22.5 * k), 1.0, 0.2, 0.22) for k in range(16)]
    return union(parts) - union(cuts)


@solid
def vault_door_outside():
    """The same door from the street side, lying on its back: the stepped and polished rings, the pressure wheel with
    its spokes and handles, two combination dials, the peep of the bolt throw handwheel, and the crane hinge with
    its straps and pivot at the edge. Steel below, brass above."""
    parts = []
    parts.append(rev_z([(0.0, 0.0), (VD_R - 0.3, 0.0), (VD_R, 0.3), (VD_R, 1.6), (12.2, 1.9), (11.4, 1.9), (11.2, 2.1), (11.2, 2.4), (10.9, 2.6), (9.6, 2.6), (9.4, 2.4), (0.0, 2.4)], 180))
    parts += [bolt_z(*polar(11.85, 12.0 * k), 1.9, 0.22, 0.25) for k in range(30)]
    parts.append(rev_z([(9.7, 2.5), (10.7, 2.5), (10.7, 3.2), (10.45, 3.45), (9.95, 3.45), (9.7, 3.2)], 180))                                   # brass ring
    for y in (-3.4, 3.4):                                                        # crane hinge: two straps, the barrel off the edge
        parts.append(ext_z(poly([(-6.4, y - 0.7), (11.0, y - 1.15), (14.6, y - 1.15), (14.6, y + 1.15), (11.0, y + 1.15), (-6.4, y + 0.7)]), 0.0, 2.9) ^ (M.cylinder(9, VD_R, VD_R, 180) + box([8.0, -9, 0], [15.0, 9, 9])))
        parts += [bolt_z(x, y, 2.9, 0.3, 0.3) for x in (-5.6, -3.4, 8.6, 10.6, 12.2)]
    barrel = cs_union([circle((15.2, 1.75), 1.75, 48), CS.square((3.5, 1.75)).translate((13.45, 0.0))])
    parts += [along_y(barrel, -6.0, 6.0)]
    parts += [along_y(cs_union([circle((15.2, 1.75), 2.0, 48) ^ above(1.0), CS.square((4.0, 1.0)).translate((13.2, 0.0))]), y - 0.5, y + 0.5) for y in (-5.4, 0.0, 5.4)]
    # the pressure wheel: hub, rim, five spokes with their handles past the rim
    z = 2.39
    parts.append(rev_z([(0.0, z), (2.0, z), (2.0, z + 1.0), (1.6, z + 1.4), (1.6, z + 1.9), (0.9, z + 2.4), (0.0, z + 2.5)], 64))
    parts.append(rev_z([(4.3, z), (5.1, z), (5.1, z + 0.9), (4.9, z + 1.2), (4.5, z + 1.2), (4.3, z + 0.9)], 112))
    for k in range(8):
        a = 45.0 * k + 22.5
        parts.append(along_x(cs_union([circle((0, z + 0.75), 0.42, 20), CS.square((0.84, 0.76)).translate((-0.42, z - 0.01))]), 1.5, 6.3).rotate([0, 0, a]))
        parts.append(along_x(cs_union([circle((0, z + 0.7), 0.6, 20), CS.square((1.2, 0.7)).translate((-0.6, z - 0.01))]), 6.1, 7.4).rotate([0, 0, a]))
    for x, y in ((-6.5, 5.4), (-6.5, -5.4)):                                     # combination dials on their plates
        parts += [M.cylinder(0.7, 1.75, 1.75, 40).translate([x, y, z]), dial(x, y, z + 0.69, 1.4, 20)]
    parts.append(ext_z(rrect(-9.0, -1.3, -7.9, 1.3, 0.3), z, z + 0.7))           # the bolt throw's plate and handle
    parts.append(ext_z(rrect(-8.75, -1.0, -8.15, 0.6, 0.29), z, z + 1.2))
    return union(parts)


VD_TILT = 13.0               # how far the doors lean back on their frame, degrees
VK_YB = 6.6                  # the frame's half width where the doors sit


@solid
def vault_rack():
    """The timber A-frame the two doors travel on, one leaning on each side: the skid, the planked frame with its
    posts and top rail, the ledges under the doors with their chocks."""
    t = math.tan(math.radians(VD_TILT))
    zf, zt = VB_H + 1.0, 24.0
    yb = VK_YB
    parts, cuts = [_plank_skid(29.0, 25.4, VB_H, plank=2.9)], []
    side = lambda z: yb - (z - zf) * t
    parts.append(along_x(poly([(-yb - 5.6, VB_H - 0.01), (yb + 5.6, VB_H - 0.01), (yb + 5.6, zf), (-yb - 5.6, zf)]), -13.0, 13.0))              # ledges
    parts.append(along_x(poly([(-side(VB_H), VB_H), (side(VB_H), VB_H), (side(zt), zt), (-side(zt), zt)]), -12.4, 12.4))
    w = side(zt + 0.8) - 0.03                                                    # top rail, clear of the doors' backs
    parts.append(along_x(poly([(-w, zt - 0.3), (w, zt - 0.3), (w, zt + 0.8), (-w, zt + 0.8)]), -12.9, 12.9))
    for s in (-1, 1):
        for x in np.arange(-12.4 + 3.1, 12.0, 3.1):                              # planks up the frame
            cuts.append(M.hull_points([(x + dx, s * (side(z) + dy), z) for dx in (-0.12, 0.12) for dy in (-0.2, 0.5) for z in (zf + 0.02, zt - 0.3)]))
        for xs in (-1, 1):                                                       # chocks: the door sits down between them
            xa, xc = 5.2, 11.4
            y0, y1 = side(zf) - 0.3, side(zf) + 4.9
            rise = VD_R - math.sqrt(VD_R ** 2 - xc ** 2)
            pr = [(xs * xa, zf - 0.01), (xs * xc, zf - 0.01), (xs * xc, zf + 5.0), (xs * (xc - 0.8), zf + 5.0)]
            pr += [(xs * x, zf + VD_R - 0.3 - math.sqrt(VD_R ** 2 - x * x)) for x in np.linspace(xc - 0.8, xa, 8) if VD_R - math.sqrt(VD_R ** 2 - x * x) < 5.0]
            parts.append(along_y(CS([np.array(pr if xs > 0 else pr[::-1])]), *sorted((s * y0, s * y1))))
    return union(parts) - union(cuts)


@solid
def vault_frame():
    """The vault's round doorway lying on its crib: the square front with its fluted pilasters and corner rosettes,
    the stepped seat the door closes into, its twenty-four bolt holes, the lugs for the crane hinge."""
    h = VB_H
    parts, cuts = [], []
    crib = [box([-14.6, y - 1.4, 0.0], [14.6, y + 1.4, h]) for y in (-11.6, -5.8, 0.0, 5.8, 11.6)] + [box([x - 1.4, -13.0, 0.0], [x + 1.4, 13.0, h]) for x in (-11.6, 11.6)]
    parts += crib
    W, H = 14.0, 13.0
    parts.append(box([-W, -H, h - 0.01], [W, H, h + 2.0]))
    parts.append(box([-W + 0.5, -H + 0.5, h + 1.9], [W - 0.5, H - 0.5, h + 2.6]))
    seat = [(9.6, h + 1.0), (12.7, h + 1.0), (12.7, h + 4.2), (12.45, h + 4.5), (11.4, h + 4.5), (11.2, h + 4.2), (11.2, h + 3.4), (10.6, h + 3.4), (10.6, h + 2.6), (10.0, h + 2.6), (10.0, h + 1.8), (9.6, h + 1.8)]
    ring = rev_z(seat, 180)
    cuts.append(M.cylinder(20, 9.6, 9.6, 180).translate([0, 0, h - 0.02]))
    parts.append(ring)
    for k in range(24):                                                          # bolt holes round the seat
        cuts.append(cyl_x(9.0, 11.0, 0.0, h + 2.2, 0.36, 12).rotate([0, 0, 15 * k + 7.5]))
    parts += [bolt_z(*polar(11.95, 15 * k), h + 4.5, 0.24, 0.25) for k in range(24)]
    for x in (-1, 1):                                                            # rosettes in the corners
        for y in (-1, 1):
            c = (x * 11.35, y * 10.4)
            parts += [M.cylinder(0.6, 1.5, 1.5, 36).translate([*c, h + 2.58]), M.cylinder(0.95, 0.55, 0.45, 20).translate([*c, h + 2.58])]
            parts += [M.cylinder(0.35, 0.3, 0.3, 12).translate([*polar(1.0, 60 * k, c), h + 3.17]) for k in range(6)]
    for u in (0.75, 1.25, 1.75):                                                 # reeding down both sides, a bolt row at head and foot
        for x in (-1, 1):
            cuts.append(box([min(x * (W - u - 0.14), x * (W - u + 0.14)), -8.2, h + 2.3], [max(x * (W - u - 0.14), x * (W - u + 0.14)), 8.2, h + 9]) - box([12.0, -4.9, 0], [W, 4.9, 99]) - M.cylinder(99, 12.9, 12.9, 120))
        for y in (-1, 1):
            cuts.append(box([-8.8, min(y * (H - u - 0.14), y * (H - u + 0.14)), h + 2.3], [8.8, max(y * (H - u - 0.14), y * (H - u + 0.14)), h + 9]) - M.cylinder(99, 12.9, 12.9, 120))
    for y in (-3.4, 3.4):                                                        # hinge lugs
        parts.append(ext_z(rrect(12.3, y - 1.2, W - 0.1, y + 1.2, 0.3), h + 2.5, h + 4.0))
    return union(parts) - union(cuts)


@solid
def deposit_pallet():
    """Two banks of safe deposit boxes on a pallet, back to back: rows of small doors, each with its keyholes and
    hinges, big ones at the bottom, a moulded plinth and cornice."""
    h = VB_H
    parts = [_plank_skid(17.0, 20.0, h, plank=2.85)]
    for yc in (-4.6, 4.6):
        x0, x1, y0, y1 = -7.2, 7.2, yc - 3.0, yc + 3.0
        z0, z1 = h + 1.2, h + 17.6
        m = [box([x0 - 0.45, y0 - 0.45, h - 0.01], [x1 + 0.45, y1 + 0.45, h + 0.9]), box([x0, y0, h + 0.8], [x1, y1, z1 + 0.2])]
        m.append(M.hull(union([box([x0, y0, z1], [x1, y1, z1 + 0.01]), box([x0 - 0.5, y0 - 0.5, z1 + 0.55], [x1 + 0.5, y1 + 0.5, z1 + 1.1])])))
        c, d = [], []
        rows, z = [2.6, 2.6, 1.55, 1.55, 1.55, 1.05, 1.05, 1.05, 1.05, 1.05, 1.05], z0
        for r, rh in enumerate(rows):
            n = 4 if rh > 2 else (6 if rh > 1.2 else 8)
            w = (x1 - x0 - 0.3) / n
            for s, y in ((-1, y0), (1, y1)):
                c.append(box([x0 - 0.05, min(y - s * 0.22, y + s), z - 0.09], [x1 + 0.05, max(y - s * 0.22, y + s), z + 0.09]))
                for k in range(n + 1):
                    x = x0 + 0.15 + k * w
                    c.append(box([x - 0.09, min(y - s * 0.22, y + s), z], [x + 0.09, max(y - s * 0.22, y + s), z + rh]))
                    if k < n:
                        d.append(cyl_y(min(y - s * 0.02, y + s * 0.16), max(y - s * 0.02, y + s * 0.16), x + w * 0.62, z + rh / 2, min(0.3, rh * 0.24), 14))
                        if rh > 1.2:
                            d.append(cyl_y(min(y - s * 0.02, y + s * 0.16), max(y - s * 0.02, y + s * 0.16), x + w * 0.32, z + rh / 2, min(0.3, rh * 0.2), 14))
            z += rh
        parts.append(union([union(m) - union(c)] + d))
    return union(parts)


def _safe(w, d, hh, double=False):
    """An iron safe on its feet, facing -y: the body with rounded edges, the door (or two) with its raised panels,
    hinges, dial and handle, the cornice."""
    b = [ext_z(rrect(-w / 2, -d / 2, w / 2, d / 2, 0.6), 0.9, hh)]
    b += [M.hull(union([box([-w / 2 - 0.25, -d / 2 - 0.25, 0.0], [w / 2 + 0.25, d / 2 + 0.25, 0.7]), box([-w / 2 + 0.05, -d / 2 + 0.05, 0.9], [w / 2 - 0.05, d / 2 - 0.05, 1.0])]))]
    b.append(M.hull(union([ext_z(rrect(-w / 2, -d / 2, w / 2, d / 2, 0.6), hh - 0.5, hh - 0.49), ext_z(rrect(-w / 2 - 0.4, -d / 2 - 0.4, w / 2 + 0.4, d / 2 + 0.4, 0.5), hh, hh + 0.5)])))
    y = -d / 2
    c = []
    doors = [(-w / 2 + 0.7, -0.08, -1), (0.08, w / 2 - 0.7, 1)] if double else [(-w / 2 + 0.7, w / 2 - 0.7, -1)]
    for xa, xb, hs in doors:
        b.append(box([xa, y - 0.4, 1.7], [xb, y + 0.05, hh - 1.0]))
        c.append(box([xa + 0.5, y - 0.6, 2.3], [xb - 0.5, y - 0.22, hh - 1.6]) - box([xa + 0.8, y - 0.9, 2.6], [xb - 0.8, y, hh - 1.9]))
        for z in (2.6, hh - 2.6):
            b.append(box([(xa - 0.35) if hs < 0 else (xb - 0.35), y - 0.42, z], [(xa + 0.35) if hs < 0 else (xb + 0.35), y, z + 0.9]))
    xk = 0.7 if double else 0.4
    zc = hh * 0.58
    b += [boss_y(xk + 0.3, y - 0.35, zc, 0.75, -0.44, 28), boss_y(xk + 0.3, y - 0.75, zc, 0.3, -0.4, 14)]
    b += [boss_y(xk + 0.3, y - 0.35, zc - 2.0, 0.35, -0.44, 16), M.hull(union([box([xk - 0.9, y - 0.85, zc - 2.2], [xk + 0.5, y - 0.45, zc - 1.8]), box([xk - 0.9, y - 0.45, zc - 2.6], [xk + 0.5, y - 0.4, zc - 2.5])]))]
    return union(b) - union(c)


@solid
def safe_pallet():
    """Three iron safes on a pallet: a tall double-door bank safe, a square one, and a round burglar-proof safe on
    its pedestal with its screw door."""
    h = VB_H
    parts = [_plank_skid(17.0, 22.0, h, plank=2.85)]
    parts.append(_safe(9.0, 6.4, 15.6, True).translate([-3.2, -6.4, h - 0.01]))
    parts.append(_safe(6.4, 5.8, 9.4).rotate([0, 0, 180]).translate([-4.2, 6.2, h - 0.01]))
    r, x, y = 3.4, 4.0, 5.6
    zc = h + 3.2 + r
    ball = [rev_z([(0.0, h - 0.01), (2.9, h - 0.01), (2.9, h + 0.7), (2.3, h + 1.3), (2.0, h + 2.4), (2.0, zc - math.sqrt(r * r - 2.4 ** 2) - 0.4), (2.42, zc - math.sqrt(r * r - 2.4 ** 2) + 0.02), (0.0, zc - 1.0)], 64)]
    ball.append(M.sphere(r, 96).translate([0, 0, zc]) ^ box([-9, -9, zc - r / S2 - 0.02], [9, 9, 99]))
    ball += [boss_y(0, -r + 0.45, zc + 0.2, 1.9, -0.85, 48), boss_y(0, -r - 0.35, zc + 0.2, 1.3, -0.44, 40), boss_y(0, -r - 0.75, zc + 0.2, 0.5, -0.4, 20)]
    ball += [bolt_y(dx, -r - 0.38, zc + 0.2 + dz, -1, 0.17) for dx, dz in (polar(1.6, 45 * k + 22.5) for k in range(8))]
    ball.append(M.cylinder(0.7, 0.8, 0.5, 24).translate([0, 0, zc + r - 0.15]))
    parts.append(union(ball).rotate([0, 0, 180]).translate([x, y, 0]))
    return union(parts)


def _stand_door(m, side):
    """A door as it stands on the rack: up from its print pose to lean on the frame's -y side (side -1) or +y."""
    m = m.translate([0, VD_R, 0]).rotate([90 - VD_TILT, 0, 0]).translate([0, -VK_YB, VB_H + 1.0])
    return m if side < 0 else m.rotate([0, 0, 180])


def rack_loaded(front="inside"):
    """The rack with both doors on it, as {colour: [solids]} about the origin (for scenes and the assembly
    check)."""
    out = {}
    pieces = [(vault_rack(), None, "Cocoa Brown", (99.0, "Cocoa Brown"))]
    fr, bk = (vault_door_inside, vault_door_outside) if front == "inside" else (vault_door_outside, vault_door_inside)
    pieces += [(fr(), -1, "Silver", (VD_Z, "Gold")), (bk(), 1, "Silver", (VD_Z, "Gold"))]
    for m, side, c1, (zc, c2) in pieces:
        hi, lo = m.split_by_plane((0.0, 0.0, 1.0), zc + 1e-3)
        for c, p in ((c1, lo), (c2, hi)):
            if not p.is_empty():
                out.setdefault(c, []).append(p if side is None else _stand_door(p, side))
    return out


def scene_vault():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    for c, ms in rack_loaded().items():
        for m in ms:
            F._put(s, c, m.translate([24.0, 0, zd]))
    _place(s, vault_frame(), "Cocoa Brown", (VB_H, "Silver"), 60.0, zd)
    _place(s, deposit_pallet(), "Cocoa Brown", (VB_H, "Gold"), 90.0, zd)
    _place(s, safe_pallet(), "Cocoa Brown", (VB_H, "Titan Gray"), 115.0, zd)
    return s


# ================================================================== 3. steam mine hoist
MH_H = 2.4                   # skids and pallets: brown below


def blocked_y(y0, y1, r, x, z, zb, w=0.5):
    """blocked for a round thing along y at (x, z)."""
    foot = poly([(x - w * r, zb), (x + w * r, zb), (x + r / S2, z - r / S2), (x - r / S2, z - r / S2)])
    return along_y(cs_union([circle((x, z), r, 144), foot]), *sorted((y0, y1)))


@solid
def mine_hoist():
    """A first-motion steam mine hoist on its skid: the rope drum with its turns of rope and spoked flanges, a band
    brake on each, the two engines on their panelled beds (lagged cylinders, steam chests, crossheads in their
    guides, connecting rods to the crank discs), the engineer's platform between them with its brake and reversing
    levers, the throttle, and the pair of depth dials."""
    h = MH_H
    z, xd = h + 10.4, 21.0                                                       # shaft and drum centre
    zt, zp = z - 3.2, z - 5.2                                                    # bed top under the engines, at the crank pit
    skid = _plank_skid(55.0, 25.4, h, plank=2.9).translate([6.0, 0, 0])
    parts, cuts = [skid], []
    # the drum
    parts.append(blocked_y(-5.3, 5.3, 7.7, xd, z, h - 0.01))
    for y in np.arange(-4.9, 5.0, 0.56):                                         # rope turns on it
        cuts.append(along_y((circle((xd, z), 8.6, 96) - circle((xd, z), 7.48, 144)) ^ above(z - 3.0), y - 0.09, y + 0.09))
    for sy in (-1, 1):
        def at(a, b):
            return sorted((sy * a, sy * b))
        parts.append(blocked_y(sy * 5.2, sy * 6.2, 9.4, xd, z, h - 0.01))
        for k in range(8):                                                       # the flange's spokes: pockets between them
            a0, a1 = 45 * k + 5, 45 * k + 40
            pts = [polar(8.4, a, (xd, z)) for a in np.linspace(a0, a1, 8)] + [polar(3.6, a, (xd, z)) for a in np.linspace(a1 - 5, a0 + 5, 5)]
            cuts.append(along_y(poly(pts) ^ above(z - 5.0), *at(5.85, 6.21)))
        band = (circle((xd, z), 9.85, 144) - circle((xd, z), 9.3, 144)) ^ above(z - 2.2)
        parts.append(along_y(band, *at(5.15, 6.25)))                             # brake band, its lugs and anchor posts
        for sx in (-1, 1):
            px = xd + sx * 10.4
            parts.append(M.hull(union([box([px - 1.3, at(4.9, 6.4)[0], h - 0.01], [px + 1.3, at(4.9, 6.4)[1], h + 0.6]), box([px - 0.75, at(5.0, 6.3)[0], z - 1.6], [px + 0.75, at(5.0, 6.3)[1], z - 1.59])])))
            parts.append(box([px - 0.95, at(5.0, 6.3)[0], z - 1.62], [px + 0.95, at(5.0, 6.3)[1], z - 0.4]))
            parts += [bolt_z(px + sx * 0.4, sy * 5.65, z - 0.4, 0.3, 0.5)]
        # the engine: bed, bearing, crank, rod, crosshead, cylinder
        yc = 9.45
        prof = poly([(-20.0, h - 0.01), (30.5, h - 0.01), (30.5, zp), (15.8, zp), (13.8, zt), (-20.0, zt)])
        parts.append(along_y(prof, *at(6.55, 12.3)))
        parts.append(along_y(poly([(-20.4, h - 0.01), (30.9, h - 0.01), (30.9, h + 0.7), (30.5, h + 1.1), (-20.0, h + 1.1), (-20.4, h + 0.7)]), *at(6.55, 12.65)))
        for xa, xb, zz in ((-18.8, -11.4, zt), (-10.2, -2.8, zt), (-1.6, 5.8, zt), (7.0, 13.4, zt), (17.2, 23.2, zp), (24.2, 29.6, zp)):   # panels
            cuts.append(along_y(rrect(xa, h + 1.8, xb, zz - 0.8, 0.5), *at(12.0, 12.4)))
        parts.append(along_y(poly([(xd - 3.4, zp - 0.01), (xd + 3.4, zp - 0.01), (xd + 2.3, z - 1.4), (xd + 2.3, z + 0.9), (xd + 1.4, z + 1.9), (xd - 1.4, z + 1.9), (xd - 2.3, z + 0.9), (xd - 2.3, z - 1.4)]), *at(6.55, 8.0)))
        parts += [bolt_z(xd + dx, sy * 7.3, z + 1.15, 0.34, 0.6) for dx in (-1.75, 1.75)]
        parts += [M.cylinder(0.9, 0.42, 0.42, 16).translate([xd, sy * 7.3, z + 1.88]), M.cylinder(0.3, 0.6, 0.6, 16).translate([xd, sy * 7.3, z + 2.6])]          # oil cup
        parts.append(blocked_y(sy * 7.9, sy * 9.0, 4.5, xd, z, zp - 0.01))       # crank disc, its rim and hub
        cuts.append(along_y((circle((xd, z), 4.0, 96) - circle((xd, z), 1.7, 48)) ^ above(z - 2.9), *at(8.7, 9.01)))
        pin = polar(3.0, 142, (xd, z))
        xh = 5.2
        rod = cs_union([CS.hull(cs_union([circle(pin, 0.62, 24), circle((xh, z), 0.5, 24)])), circle(pin, 1.15, 32)])
        parts.append(along_y(rod, *at(8.95, 9.95)))
        web = poly([(xh, zt - 0.01), (13.6, zt - 0.01), (15.6, zp - 0.01), (pin[0] + 0.5, zp - 0.01), (pin[0] + 0.5, pin[1]), (xh, z)])
        parts.append(along_y(web, *at(9.2, 9.7)))                                # the oil guard under it, set back
        parts.append(along_y(circle(pin, 0.55, 20), *at(9.9, 10.3)))
        parts.append(box([-0.6, at(8.1, 10.8)[0], zt - 0.01], [11.4, at(8.1, 10.8)[1], z - 1.4]))           # guides, crosshead, piston rod
        parts.append(box([3.7, at(8.2, 10.7)[0], z - 1.41], [6.7, at(8.2, 10.7)[1], z + 1.41]))
        for xa, xb in ((-0.6, 0.6), (10.2, 11.4)):
            parts.append(box([xa, at(10.0, 10.8)[0], z - 1.41], [xb, at(10.0, 10.8)[1], z + 1.41]))
            parts.append(box([xa, at(8.1, 8.8)[0], z - 1.41], [xb, at(8.1, 8.8)[1], z + 1.41]))
        for a, b in ((10.0, 10.8), (8.1, 8.8)):
            parts.append(box([-0.6, at(a, b)[0], z + 1.4], [11.4, at(a, b)[1], z + 2.1]))
        parts += [bolt_z(x, sy * 10.4, z + 2.1, 0.26, 0.3) for x in (0.0, 5.2, 10.8)]
        parts.append(boss_y(xh, sy * 10.69, z, 0.6, sy * 0.3, 20))
        parts.append(along_x(cs_union([circle((sy * yc, z), 0.55, 20), CS.square((0.7, 1.5)).translate((sy * yc - 0.35, z - 1.45))]), -2.5, 3.8))
        parts.append(blocked(-17.4, -2.2, 2.7, sy * yc, z, zt - 0.01, 0.62))     # cylinder: lagging, bands, bolted heads
        for x in np.arange(-15.6, -3.9, 2.1):
            parts.append(along_x((circle((sy * yc, z), 2.86, 96) - circle((sy * yc, z), 2.6, 64)) ^ above(z - 1.9), x, x + 0.4))
        for xa, xb, d in ((-18.0, -17.1, -1), (-2.6, -1.7, 1)):
            parts.append(blocked(xa, xb, 3.05, sy * yc, z, zt - 0.01, 0.62))
            parts += [bolt_x(xb if d > 0 else xa, sy * yc + dy, z + dz, d, 0.26) for dy, dz in (polar(2.55, 36 * k + 18) for k in range(10)) if dz > -2.0]
        parts.append(boss_x(-18.0, sy * yc, z, 1.5, -0.45, 32))
        parts.append(box([-14.6, sy * yc - 1.8, z + 1.6], [-5.0, sy * yc + 1.8, z + 4.0]))                                                                     # steam chest, its cover and studs
        parts.append(box([-14.9, sy * yc - 2.05, z + 3.98], [-4.7, sy * yc + 2.05, z + 4.4]))
        parts += [bolt_z(x, sy * yc + dy, z + 4.4, 0.24, 0.28) for x in np.arange(-14.3, -5.0, 1.8) for dy in (-1.65, 1.65)]
        parts.append(rev_z([(0.0, z + 4.38), (1.2, z + 4.38), (1.2, z + 4.7), (0.85, z + 4.7), (0.85, z + 6.0), (1.35, z + 6.5), (1.35, z + 6.95), (0.0, z + 6.95)], 32).translate([-9.8, sy * yc, 0]))
        parts += bolt_circle(-9.8, sy * yc, z + 6.95, 1.1, 8, 0.16, 0.2)
        parts.append(along_x(cs_union([circle((sy * yc, z + 2.8), 0.35, 16), CS.square((0.7, 0.45)).translate((sy * yc - 0.35, z + 2.09))]), -4.9, 0.0) ^ box([-9, -99, z + 2.09], [0.0, 99, 99]))
    parts.append(cyl_y(-8.5, 8.5, xd, z, 1.3, 40))                               # shaft
    # the engineer's platform
    zf = h + 5.6
    parts.append(box([-16.4, -6.6, h - 0.01], [8.6, 6.6, zf]))
    parts += [box([-16.4 - 1.2 * k, -3.6, h - 0.01], [-16.3, 3.6, zf - 1.4 * k]) for k in (1, 2, 3)]                      # steps up to it
    cuts += [box([x - 0.1, -6.5, zf - 0.25], [x + 0.1, 6.5, zf + 0.1]) for x in np.arange(-15.2, 8.0, 1.45)]
    parts.append(box([-4.6, -3.6, zf - 0.3], [-0.4, 3.6, zf + 0.7]))             # lever stand: four levers in their quadrants
    for y in (-2.7, -0.9, 0.9, 2.7):
        parts.append(along_y((circle((-2.5, zf + 0.7), 1.9, 48) - circle((-2.5, zf + 0.7), 1.35, 48)) ^ above(zf + 0.69), y + 0.15, y + 0.65))
        lean = 1.2 if y in (-2.7, 0.9) else -0.8
        parts.append(M.hull(union([box([-2.9, y - 0.3, zf + 0.5], [-2.1, y + 0.3, zf + 0.6]), box([-2.7 - lean, y - 0.25, zf + 6.4], [-2.2 - lean, y + 0.25, zf + 6.5])])))
        parts.append(M.cylinder(1.1, 0.4, 0.36, 14).translate([-2.45 - lean, y, zf + 6.4]))
    # depth dials on their column, facing the engineer
    body = cs_union([poly([(-4.9, zf - 0.3), (4.9, zf - 0.3), (4.9, zf + 0.7), (3.6, zf + 2.0), (3.6, zf + 3.0), (5.0, zf + 4.4), (-5.0, zf + 4.4), (-3.6, zf + 3.0), (-3.6, zf + 2.0), (-4.9, zf + 0.7)]),
                     circle((-2.55, zf + 6.4), 2.45, 72), circle((2.55, zf + 6.4), 2.45, 72), CS.square((10.0, 2.1)).translate((-5.0, zf + 4.3))])
    parts.append(along_x(body, 5.2, 6.9))
    for y in (-2.55, 2.55):
        parts.append(boss_x(5.2, y, zf + 6.4, 2.3, -0.44, 64) - cyl_x(4.0, 5.1, y, zf + 6.4, 1.95, 64))
        parts += [box([4.95, -0.09, 1.45], [5.21, 0.09, 1.85]).rotate([30 * k, 0, 0]).translate([0, y, zf + 6.4]) for k in range(12)]
        parts.append(box([4.9, -0.14, -0.5], [5.21, 0.14, 1.6]).rotate([-50 if y < 0 else 70, 0, 0]).translate([0, y, zf + 6.4]))
        parts.append(boss_x(5.21, y, zf + 6.4, 0.35, -0.44, 16))
        parts.append(boss_x(6.9, y, zf + 6.4, 1.7, 0.44, 48))
    parts.append(rev_z([(0.0, zf - 0.3), (0.95, zf - 0.3), (0.95, zf + 0.4), (0.6, zf + 0.7), (0.6, zf + 3.2), (1.0, zf + 3.6), (1.0, zf + 4.6), (0.4, zf + 5.0), (0.4, zf + 5.4), (1.5, zf + 6.5), (1.5, zf + 6.85), (0.0, zf + 6.85)], 32).translate([-8.4, 0, 0]))   # throttle
    cuts += [M.cylinder(3, 0.36, 0.36, 14).translate([-8.4 + dx, dy, zf + 5.8]) for dx, dy in (polar(0.92, 45 + 90 * k) for k in range(4))]
    seat = [box([-15.6, -1.5, zf - 0.3], [-12.8, 1.5, zf + 1.9]), box([-15.6, -1.5, zf + 1.8], [-14.9, 1.5, zf + 4.6])]
    parts += seat
    cuts.append(along_y(rrect(-15.0, zf + 0.3, -13.3, zf + 1.4, 0.2), -1.8, -1.2))
    return union(parts) - union(cuts)


@solid
def sheave_crib():
    """A headframe sheave lying on its crib: the grooved rim with its bolted joints, eight ribbed spokes, the hub
    with its shaft keyed in."""
    h = MH_H
    parts, cuts = [_plank_skid(22.6, 22.6, h, plank=2.85)], []
    R = 10.9
    parts.append(rev_z([(9.0, h - 0.01), (R, h - 0.01), (R, h + 0.5), (R - 0.75, h + 1.25), (R, h + 2.0), (R, h + 2.5), (R - 0.4, h + 2.5), (9.4, h + 2.2), (9.0, h + 2.2)], 192))
    for k in range(8):
        a = 45.0 * k
        parts.append(box([1.8, -0.55, h - 0.01], [9.2, 0.55, h + 0.9]).rotate([0, 0, a]))
        parts.append(M.hull_points([(x, w, zz) for w in (-0.2, 0.2) for x, zz in ((1.8, h + 0.8), (9.2, h + 0.8), (9.2, h + 1.7), (1.8, h + 2.9))]).rotate([0, 0, a]))
    for k in range(4):                                                           # rim joints, two bolts each side
        j = [box([8.35, -1.3, h - 0.01], [9.1, 1.3, h + 1.9])] + [bolt_x(8.35, y, h + 1.0, -1, 0.26) for y in (-0.8, 0.8)]
        parts.append(union(j).rotate([0, 0, 90 * k + 22.5]))
        cuts.append(box([8.3, -0.09, h + 1.6], [11.2, 0.09, h + 3]).rotate([0, 0, 90 * k + 22.5]))
    parts.append(rev_z([(0.0, h - 0.01), (2.5, h - 0.01), (2.5, h + 2.9), (2.2, h + 3.2), (1.2, h + 3.2), (1.2, h + 4.6), (1.0, h + 4.8), (0.0, h + 4.8)], 56))
    parts += bolt_circle(0, 0, h + 3.2, 1.75, 6, 0.24, 0.3)
    parts.append(box([1.0, -0.25, h + 3.1], [1.45, 0.25, h + 4.4]))
    return union(parts) - union(cuts)


@solid
def cage_pallet():
    """The shaft's gear on a pallet: a two-deck mine cage with its perforated sides, bonnet and bridle, two iron
    kibbles, one full of ore, and a coil of hoisting rope."""
    h = MH_H
    parts, cuts = [_plank_skid(20.0, 22.6, h, plank=2.85)], []
    cx, cy, w, d = -4.6, -4.6, 7.6, 7.6                                          # the cage
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    zt = h + 16.0
    cg, cc = [box([x0, y0, h - 0.01], [x1, y1, h + 0.8])], []
    for xa, xb in ((x0, x0 + 0.8), (x1 - 0.8, x1)):
        cg.append(box([xa, y0, h + 0.7], [xb, y1, zt]))
    cg += [box([x0, y0, h + 7.9], [x1, y1, h + 8.7]), M.hull(union([box([x0 - 0.3, y0 - 0.3, zt], [x1 + 0.3, y1 + 0.3, zt + 0.4]), box([cx - 1.1, cy - 1.1, zt + 2.0], [cx + 1.1, cy + 1.1, zt + 2.1])]))]
    for za, zb in ((h + 1.4, h + 7.4), (h + 9.3, h + 15.4)):                     # holes through the sides: diamonds, so they print
        for i, zz in enumerate(np.arange(za + 0.7, zb - 0.5, 0.8)):
            for y in np.arange(y0 + 1.1 + (i % 2) * 0.8, y1 - 0.9, 1.6):
                cc.append(along_x(poly([(y - 0.55, zz), (y, zz - 0.55), (y + 0.55, zz), (y, zz + 0.55)]), x0 - 1, x1 + 1))
    for z in (h + 2.6, h + 4.6, h + 11.0, h + 13.0):                             # gate bars across the front and back
        cg += [box([x0 + 0.1, y, z], [x1 - 0.1, y + 0.55, z + 0.5]) for y in (y0 + 0.05, y1 - 0.6)]
    cg += [bolt_y(x, y, z, sy, 0.22) for x in (x0 + 0.4, x1 - 0.4) for y, sy in ((y0, -1), (y1, 1)) for z in (h + 0.4, h + 8.3, h + 15.0)]
    for sx in (-1, 1):                                                           # guide shoes
        cg.append(box([min(cx + sx * (w / 2 - 0.01), cx + sx * (w / 2 + 0.45)), cy - 0.8, h + 0.2], [max(cx + sx * (w / 2 - 0.01), cx + sx * (w / 2 + 0.45)), cy + 0.8, h + 1.8]))
        cg.append(boss_x(cx + sx * w / 2, cy, h + 15.0, 0.7, sx * 0.45, 20))
    cg.append(M.hull(union([box([cx - 0.7, cy - 0.35, zt + 1.9], [cx + 0.7, cy + 0.35, zt + 2.1]), box([cx - 0.7, cy - 0.35, zt + 3.4], [cx + 0.7, cy + 0.35, zt + 3.5])])) + cyl_y(cy - 0.35, cy + 0.35, cx, zt + 3.5, 0.7, 24))
    cc.append(along_y(tear((cx, zt + 3.4), 0.32, 16), cy - 1, cy + 1))
    parts.append(union(cg) - union(cc))
    kib = rev_z([(0.0, h - 0.01), (2.7, h - 0.01), (3.35, h + 2.4), (3.5, h + 4.0), (3.3, h + 6.2), (3.45, h + 6.35), (3.45, h + 6.9), (2.75, h + 6.9), (2.75, h + 6.0), (2.95, h + 4.0), (2.75, h + 2.4), (2.2, h + 0.8), (0.0, h + 0.8)], 72)
    kib = kib + rev_z([(3.0, h + 2.9), (3.44, h + 2.9), (3.62, h + 3.1), (3.62, h + 3.6), (3.0, h + 3.6)], 72)
    kib = kib + union([boss_x(3.35, 0, h + 5.2, 0.8, 0.8, 24).rotate([0, 0, a]) for a in (0, 180)] + rivets(3.58, h + 3.35, 20))
    parts += [kib.rotate([0, 0, 35]).translate([5.2, -6.6, 0]), kib.rotate([0, 0, 80]).translate([5.2, 1.6, 0])]
    rng = np.random.default_rng(7)
    heap = [M.cylinder(3.0, 2.8, 2.9, 40).translate([5.2, 1.6, h + 3.4])]
    for k in range(26):
        a, q = rng.uniform(0, 360), 2.1 * math.sqrt(rng.uniform(0, 1))
        x, y = polar(q, a, (5.2, 1.6))
        pts = rng.normal(size=(9, 3)) * [0.62, 0.62, 0.55]
        heap.append(M.hull_points(np.vstack([pts, [[0, 0, -1.6]]]) + [x, y, h + 6.75 + 0.9 * (1 - q / 2.1)]))
    parts.append(union(heap) ^ M.cylinder(9, 2.85, 2.85, 48).translate([5.2, 1.6, h + 3.0]))
    for k in range(5):                                                           # rope: each lay sits on the last
        parts.append(M.revolve(CS.circle(0.62, 16).translate((2.7 if k % 2 else 2.95, 0.0)), 72).translate([-4.4, 5.6, h + 0.5 + 0.95 * k]))
        parts.append(M.revolve(CS.circle(0.62, 16).translate((1.8 if k % 2 else 1.95, 0.0)), 72).translate([-4.4, 5.6, h + 0.5 + 0.95 * k]))
    parts += [box([1.1, -0.35, h - 0.01], [3.75, 0.35, h + 5.2]).rotate([0, 0, a]).translate([-4.4, 5.6, 0]) for a in (20, 140, 260)]
    return union(parts) - union(cuts)


def scene_minehoist():
    L = ft(40.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    c = "Maroon Red"
    _place(s, mine_hoist(), "Cocoa Brown", (MH_H, c), 33.0, zd)
    for x in (75.5, 100.5):
        _place(s, sheave_crib(), "Cocoa Brown", (MH_H, "Titan Gray"), x, zd)
    _place(s, cage_pallet(), "Cocoa Brown", (MH_H, "Titan Gray"), 124.5, zd)
    return s


SCENES = {"stills": scene_stills, "vault": scene_vault, "minehoist": scene_minehoist}
