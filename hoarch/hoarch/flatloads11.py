"""Flatcar loads: railroad freight, the pilots (LOADS_FREIGHT.md): what railroads haul for themselves and their suppliers, blocked and
tied down the way it ships. This module has the rotary snowplow's wheel, its hood, its shaft and its gears. Made for the 0.2 mm nozzle
at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic equipment: no maker's name, railroad or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, gear_cs, polar
from .flatloads10 import over_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect

# ================================================================== 1. the rotary snowplow's wheel
PW_Z = 2.4                   # skid brown, then steel
PW_R = 17.5                  # a 10 ft wheel
PW_T = PW_Z + 9.8            # the scoops' faces, all in one plane
PW_N = 10


def _scoop(r0, r1, p0, p1, zt, zb, wall=0.75, n=40):
    """One hollow cone scoop lying along +x from radius r0 to r1, its face at zt: the tapered shell, open along its face and at the
    rim, on a 45 degree keel down to zb. Returns (outer, what to cut out of it)."""
    def tear(x, p, base):
        zc = zt - p
        ring = [(x, p * math.sin(a), zc + p * math.cos(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
        lo = max(base, zc - math.sqrt(2) * p)
        w = max(0.0, lo - (zc - math.sqrt(2) * p)) + 0.35
        return ring + [(x, s * w, lo) for s in (-1, 1)]
    out = M.hull_points(tear(r0, p0, zb) + tear(r1, p1, zb))
    q0, q1 = p0 - wall, p1 - wall
    e = 1.5
    k = (q1 - q0) / (r1 - r0)
    ring = lambda x, q, zc: [(x, q * math.sin(a), zc + q * math.cos(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    cut = M.hull_points(ring(r0 + 0.8, q0 + 0.8 * k, zt - p0 - 0.8 * (p1 - p0) / (r1 - r0)) + ring(r1 + e, q1 + e * k, zt - p1 - e * (p1 - p0) / (r1 - r0)))
    slot = M.hull_points([(x, s * 0.66 * p, z) for x, p in ((r0 + 0.8, p0), (r1 + e, p1 + e * k)) for s in (-1, 1) for z in (zt - 0.5 * p, zt + 3)])
    return out, union([cut, slot])


@solid
def plow_wheel():
    """The 10 ft cutting wheel face up on its skid: ten hollow cone scoops round the hub, each open along its face with a pair of hinged
    knives, on the fan's back disc with a vane under each; the hub's nose cap and its bolts; wedges round the rim."""
    h, zt = PW_Z, PW_T
    zb = h + 1.0
    m = [_plank_skid(35.4, 31.2, h, plank=2.95) - union([box([x - 1.6, y0, -1], [x + 2.0, y0 + 2.0, h + 1]) for x in (-8.6, 8.6) for y0 in (14.7, -16.7)])]   # notched for the chains' plates
    disc = [rev_z([(0, h - 0.01), (PW_R - 1.3, h - 0.01), (PW_R, h + 0.8), (PW_R, h + 1.0), (0, h + 1.0)], 180)]
    r0, r1, p0, p1 = 4.4, PW_R, 1.5, 5.1
    o, c = _scoop(r0, r1, p0, p1, zt, zb)
    outs, cuts, knives = [], [], []
    for k in range(PW_N):
        a = 360.0 / PW_N * k
        R = lambda q: q.rotate([0, 0, a])
        outs += [R(o), R(box([3.0, -0.45, h], [PW_R - 0.3, 0.45, zt - 2.6]))]
        cuts.append(R(c))
        # the knives: a hinged plate along each edge of the slot, one up to cut, one laid back
        for s, up in ((1, 1.5), (-1, 0.75)):
            y = lambda x: s * (0.66 * (p0 + (p1 - p0) * (x - r0) / (r1 - r0)))
            xa, xb = r0 + 1.6, r1 - 0.2
            pr = lambda x: p0 + (p1 - p0) * (x - r0) / (r1 - r0)
            low = lambda x: zt - pr(x) * (1 - math.sqrt(max(0.0, 1 - (0.66 + 0.62 / pr(x)) ** 2))) - 0.15   # down on the cone all along
            q = [M.hull_points([(x, y(x) + s * dy, z) for x in (xa, xb) for dy, z in ((-0.05, zt - 0.5), (0.0, low(x) + 0.5), (0.62, low(x)), (0.62, zt + 0.1), (0.05, zt + up), (-0.4, zt + up), (-0.05, zt + 0.1))])]
            for x in np.linspace(xa + 1.2, xb - 1.2, 4):                    # hinge knuckles
                q.append(M.cylinder(0.75, 0.42, 0.42, 10).translate([x, y(x) + s * 0.62, zt - 0.5]))
            knives += [R(b) for b in q]
    scoops = union(outs) ^ M.cylinder(40, PW_R, PW_R, 180).translate([0, 0, h + 0.4])                      # (no lower than the disc)
    body = union([scoops, union(knives) ^ M.cylinder(40, PW_R, PW_R, 180)]) - union(cuts)
    m += disc + [body]
    # hub: the drum the cones run into, the stepped nose cap
    m += [rev_z([(0, h), (4.9, h), (4.9, zt - 1.2), (4.4, zt - 0.4), (4.4, zt + 0.5), (3.5, zt + 1.4), (1.9, zt + 2.2), (1.9, zt + 2.8), (0, zt + 2.8)], 96)]
    m += [bolt_z(*polar(3.95, 36 * k + 18), zt + 0.5, 0.34, 0.4) for k in range(10)]
    # wedges spiked round the rim
    for a in (45, 135, 225, 315):
        q = M.hull_points([(x, y, z) for y in (-2.0, 2.0) for x, z in ((PW_R - 0.7, h - 0.01), (PW_R + 2.6, h - 0.01), (PW_R - 0.7, h + 0.4), (PW_R + 0.5, h + 1.5), (PW_R - 0.1, h + 1.5))])
        m.append((q.rotate([0, 0, a])))
    return union(m)


@solid
def wheel_chain():
    return over_chain(31.6, PW_T + 2.8, 33.8)


# ------------------------------------------------------------------ the hood: drum, flared mouth and chute
HD_R = 18.6                  # the drum's outside
HD_D = 9.0                   # the drum's depth
HD_M = 18.8                  # half the mouth
HD_L = 15.6                  # back to front
HD_YC = HD_M + 0.0           # the wheel's centre above the mouth's bottom edge


@solid
def plow_hood():
    """The plow's hood, printed on its back: the round drum the wheel turns in with its bolted bulkhead and shaft bearing, flaring to a
    square mouth with cutting edges, and the chute on top. In print pose +y is up on the car and +z is forward."""
    W = 1.1
    sq = lambda e: rrect(-HD_M + e, -HD_M + e, HD_M - e, HD_M - e, 1.4)
    m = [M.cylinder(HD_D + 0.01, HD_R, HD_R, 160)]
    # flare: the drum's circle to the square mouth, corners filled at 45 degrees or steeper
    fl = M.hull(union([ext_z(circle((0, 0), HD_R, 160), HD_D - 6.0, HD_D - 5.99), ext_z(sq(0.0), HD_L - 2.4, HD_L)]))
    m.append(fl)
    inner = [M.cylinder(40, HD_R - W, HD_R - W, 160).translate([0, 0, 1.4]),
             M.hull(union([ext_z(circle((0, 0), HD_R - W, 160), HD_D - 6.0, HD_D - 5.99), ext_z(sq(W), HD_L - 1.5, HD_L + 0.01)]))]
    # chute on top: a hopper-sided box round the opening, its hood leaning to one side
    cw, zc0, zc1 = 7.4, 0.0, HD_D - 0.4
    ch = [M.hull(union([box([-cw, 10.0, zc0], [cw, HD_R + 1.0, zc1]), box([-cw - 2.4, HD_R + 6.2, zc0], [cw - 2.4, HD_R + 6.4, zc1])]))]
    ci = M.hull_points([(x + dx, y, z) for y, dx in ((8.0, 0.0), (HD_R + 7.5, -2.8)) for x, z in ((-cw + 1.0, 1.4), (cw - 1.0, 1.4), (-cw + 1.0, zc1 - 3.8), (cw - 1.0, zc1 - 3.8), (-cw + 3.6, zc1 - 1.2), (cw - 3.6, zc1 - 1.2))])
    body = union(m + ch) - union(inner + [ci])
    m = [body]
    # flanges round the chute's joint and lip
    lip = lambda y0, y1, dx: box([-cw + dx - 0.7, y0, 0], [cw + dx + 0.7, y1, zc1 + 0.5]) - M.hull_points([(x + dx, y, z) for y in (y0 - 1, y1 + 1) for x, z in ((-cw + 0.9, 1.4), (cw - 0.9, 1.4), (-cw + 0.9, zc1 - 3.7), (cw - 0.9, zc1 - 3.7), (-cw + 3.5, zc1 - 1.2), (cw - 3.5, zc1 - 1.2))])
    m += [lip(HD_R + 1.0, HD_R + 1.9, -0.45), lip(HD_R + 5.5, HD_R + 6.4, -2.35)]
    # bulkhead: ribs from the bearing out, the bearing and its bolts
    for k in range(8):
        m.append(box([3.0, -0.45, 1.3], [HD_R - 0.5, 0.45, 2.3]).rotate([0, 0, 45 * k + 22.5]) - M.cylinder(5, 3, 3, 48))
    m += [rev_z([(1.6, 0), (5.2, 0), (5.2, 2.2), (4.4, 2.8), (3.2, 2.8), (3.2, 4.2), (1.6, 4.2)], 72)]
    m += [bolt_z(*polar(4.4, 45 * k), 2.5, 0.34, 0.5) for k in range(8)]
    # bands round the drum with their rivets, the flange at the mouth
    band = union([rev_z([(HD_R - 0.3, 0), (HD_R + 0.7, 0), (HD_R + 0.7, 1.2), (HD_R - 0.3, 2.2)], 160),
                  rev_z([(HD_R - 0.3, 4.6), (HD_R + 0.5, 5.4), (HD_R + 0.5, 6.4), (HD_R - 0.3, 6.4)], 160)]) - box([-cw + 0.5, 8, -1], [cw - 0.5, 30, 30])
    m.append(band - M.cylinder(40, HD_R - W, HD_R - W, 160).translate([0, 0, -1]))
    rim = ext_z(sq(-0.7) - sq(W), HD_L - 1.6, HD_L)
    m += [rim, M.hull(union([ext_z(sq(0.0), HD_L - 2.5, HD_L - 2.49), ext_z(sq(-0.7), HD_L - 1.61, HD_L - 1.6)])) - M.hull(union([ext_z(sq(W), HD_L - 2.6, HD_L - 2.59), ext_z(sq(W), HD_L, HD_L + 0.01)]))]
    # cutting edges: bolted plates standing forward at both sides and the bottom
    for s in (-1, 1):
        a, b = sorted((s * (HD_M - 0.6), s * (HD_M + 0.5)))
        m.append(along_x(poly([(-HD_M - 0.6, HD_L - 0.01), (HD_M - 1.0, HD_L - 0.01), (HD_M - 5.0, HD_L + 2.6), (-HD_M - 0.6, HD_L + 2.6)]), a, b))
    m.append(box([-HD_M - 0.6, -HD_M - 0.7, HD_L - 0.01], [HD_M + 0.6, -HD_M + 0.5, HD_L + 2.0]))
    # stiffeners up the back of the mouth, one by each corner
    for sx in (-1, 1):
        for y in (-12.0, 0.0, 9.0):
            xd = math.sqrt(HD_R ** 2 - (abs(y) + 0.45) ** 2)
            m.append(M.hull_points([(sx * x, y + d, z) for d in (-0.45, 0.45) for x, z in ((xd - 1.0, 0.0), (xd + 0.7, 0.0), (HD_M + 0.6, HD_L - 1.6), (HD_M - 0.6, HD_L - 1.6))]) - M.cylinder(40, HD_R - W, HD_R - W, 160) - M.hull(union([ext_z(circle((0, 0), HD_R - W, 160), HD_D - 6.0, HD_D - 5.99), ext_z(sq(W), HD_L - 1.5, HD_L + 0.01)])))
    # the back: the shaft's bore, and in the plate the seams between its segments and the rivets each side of them
    g = [M.cylinder(9, 1.7, 1.7, 40).translate([0, 0, -1]), rev_z([(15.6, -1), (15.95, -1), (15.95, 0.3), (15.6, 0.3)], 160), rev_z([(5.6, -1), (5.95, -1), (5.95, 0.3), (5.6, 0.3)], 96)]
    for k in range(8):
        g.append(box([5.7, -0.17, -1], [HD_R + 2, 0.17, 0.3]).rotate([0, 0, 45 * k]))
        g += [M.cylinder(1.3, 0.24, 0.24, 8).translate([q, d, -1]).rotate([0, 0, 45 * k]) for q in np.arange(6.8, 15.4, 1.2) for d in (-0.75, 0.75)]
    g += [M.cylinder(1.3, 0.26, 0.26, 8).translate([*polar(17.1, 6 * k + 3), -1]) for k in range(60)]
    g += [M.cylinder(1.4, 0.34, 0.34, 8).translate([*polar(4.0, 45 * k + 22.5), -1]) for k in range(8)]
    return union(m) - union(g)


HB_H = 25.0


@solid
def hood_brace():
    """One side of the hood's timber bracing, flat: the sill, the post against the bulkhead, two rakers and the plywood gussets."""
    t = 2.2
    m = [box([0, 0, 0], [19.0, 2.6, t]), box([0, 0, 0], [2.6, HB_H, t])]
    for h, w in ((HB_H - 1.5, 2.4), (13.0, 2.0)):
        L = 18.0 * h / (HB_H - 1.5)
        a = math.degrees(math.atan2(h - 1.0, L - 1.0))
        m.append(box([0, -w / 2, 0], [math.hypot(h - 1.0, L - 1.0), w / 2, t]).rotate([0, 0, 180 - a]).translate([L, 1.2, 0]))
    m = [union(m) ^ box([0, 0, 0], [19.0, HB_H, t])]
    g = t + 0.5
    m += [ext_z(poly([(0.2, 0.2), (6.4, 0.2), (0.2, 6.4)]), 0, g), ext_z(poly([(0.2, HB_H - 0.2), (0.2, HB_H - 7.0), (4.0, HB_H - 5.4)]), 0, g), ext_z(poly([(12.0, 0.2), (18.6, 0.2), (15.0, 5.0)]), 0, g)]
    m += [M.cylinder(g + 0.25, 0.3, 0.3, 8).translate([x, y, 0]) for x, y in ((1.3, 1.3), (4.4, 1.2), (1.2, 4.4), (1.2, HB_H - 1.2), (1.2, HB_H - 4.8), (13.6, 1.1), (17.0, 1.1), (15.0, 3.6))]
    return union(m)


# ------------------------------------------------------------------ the shaft with its bearings, spare scoops, knives
SH_Z = 2.2


@solid
def shaft_skid():
    """The wheel's shaft in its two pillow blocks with the coupling flange and the driven gear's seat, three spare scoops open side up in
    their chocks, and a banded stack of knives, on one skid."""
    h = SH_Z
    m = [_plank_skid(46.0, 32.0, h, plank=2.9)]
    y, zc = -9.6, h + 6.0
    segs = [(-21.0, -19.0, 5.0), (-19.0, -12.5, 2.6), (-12.5, -11.6, 3.2), (-11.6, 7.4, 2.4), (7.4, 8.3, 3.2), (8.3, 14.0, 2.6), (14.0, 15.0, 3.6), (15.0, 20.6, 2.2)]
    for a, b, r in segs:
        m += [cyl_x(a, b, y, zc, r, 56), along_x(keel(y, zc, r, h - 0.01), a, b)]
    m += [M.cylinder(0.5, 0.36, 0.36, 6).rotate([0, -90, 0]).translate([-20.95, y + dy, zc + dz]) for dy, dz in (polar(3.9, 30 * k) for k in range(12)) if zc + dz > h + 1.2]
    m += [box([15.6, y - 0.4, zc], [20.0, y + 0.4, zc + 2.6])]                  # the gear's key
    for x in (-7.6, 4.0):                                                       # pillow blocks
        m += [box([x - 2.4, y - 6.0, h - 0.01], [x + 2.4, y + 6.0, h + 1.5]), along_x(CS.hull(cs_union([circle((y, zc), 4.2, 56), CS.square((9.4, 0.5)).translate((y - 4.7, h + 1.0))])), x - 1.9, x + 1.9)]
        m += [M.cylinder(1.0, 0.65, 0.65, 14).translate([x, y, zc + 3.9]), M.cylinder(0.6, 0.95, 0.95, 6).translate([x, y, zc + 4.7])]
        m += [bolt_z(x + dx, y + s * 5.3, h + 1.5, 0.42, 0.6) for dx in (-1.5, 1.5) for s in (-1, 1)]
    # spare scoops, big ends alternating, in chocks
    zt = h + 9.4
    o, c = _scoop(0.0, 13.0, 1.7, 4.6, zt, h + 0.6)
    for x0, d in ((-21.4, 1), (-7.2, 1), (7.0, 1)):
        q = (o + union([box([0.4, -0.5, h - 0.01], [12.6, 0.5, zt - 3.4]), box([0.2, -1.4, h - 0.01], [12.9, 1.4, h + 0.7])])) - c
        q = union([q] + [M.hull_points([(xx, s * yy, z) for xx in (xa, xa + 1.8) for yy, z in ((0.0, h - 0.01), (5.6, h - 0.01), (5.6, h + 0.8), (3.6, h + 3.0), (0.0, h + 3.0))]) for xa in (4.6, 9.6) for s in (-1, 1)]) - c
        m.append(q.translate([x0, 8.0, 0]))
    return union(m)


GR_Z = 2.2


@solid
def gear_skid():
    """The drive's big bevel gear flat on its skid with the pinion beside it, a banded stack of new knives, and a keg of bolts."""
    h = GR_Z
    m = [_plank_skid(28.0, 32.0, h, plank=2.8)]
    c = (0.0, -5.4)
    R = 10.2
    g = [M.batch_hull([ext_z(circle((0, 0), R - 0.6, 96), h - 0.01, h + 0.8), ext_z(circle((0, 0), R - 0.6, 96), h + 1.0, h + 1.2)])]
    teeth = []
    for k in range(36):                                                         # bevel teeth on the rim's sloping face
        teeth.append(M.hull_points([(r, s * w, z) for s in (-1, 1) for r, z, w in ((R - 0.7, h + 0.2, 0.46), (R, h + 0.6, 0.40), (R, h + 1.6, 0.34), (R - 3.2, h + 4.1, 0.24), (R - 3.4, h + 0.2, 0.30))]).rotate([0, 0, 10 * k]))
    web = rev_z([(0, h), (R - 0.7, h), (R - 0.7, h + 1.3), (R - 3.3, h + 3.4), (R - 4.2, h + 3.4), (R - 4.2, h + 1.7), (3.6, h + 1.7), (3.6, h + 4.8), (0, h + 4.8)], 120)
    web = web - M.cylinder(20, 1.7, 1.7, 48).translate([0, 0, h + 0.8]) - box([-0.45, 0, h + 0.8], [0.45, 2.3, 30]) - union([M.cylinder(9, 0.75, 0.75, 20).translate([*polar(4.75, 60 * k + 30), h + 0.8]) for k in range(6)])
    m += [(union(g + teeth) - M.cylinder(20, R - 4.1, R - 4.1, 96).translate([0, 0, h + 0.5]) + web).translate([c[0], c[1], 0])]
    # pinion, standing on its hub, and the knives
    p = rev_z([(0, h - 0.01), (4.4, h - 0.01), (4.4, h + 0.6), (3.2, h + 4.0), (2.2, h + 4.0), (2.2, h + 5.2), (0, h + 5.2)], 72)
    p = union([p] + [M.hull_points([(r, s * w, z) for s in (-1, 1) for r, z, w in ((3.6, h, 0.42), (4.9, h, 0.42), (4.9, h + 0.7, 0.42), (3.7, h + 4.0, 0.28), (2.6, h + 4.0, 0.28))]).rotate([0, 0, 25.714 * k]) for k in range(14)]) - M.cylinder(20, 1.1, 1.1, 32).translate([0, 0, h + 1.0])
    m.append(p.translate([-7.6, 10.4, 0]))
    for k in range(5):
        w = 3.0 - 0.1 * (k % 2)
        m.append(M.hull_points([(x, 10.4 + s * w * f, h - 0.01 + 0.8 * k + dz) for x, f in ((0.0, 0.55), (12.0, 1.0)) for s in (-1, 1) for dz in (0.0, 0.66 if k < 4 else 0.8)]))
    m.append(box([0.4, 10.4 - 1.5, h], [11.8, 10.4 + 1.5, h + 3.9]))
    for x in (2.6, 9.4):                                                        # steel bands
        w = 3.0 * (0.55 + 0.45 * x / 12.0) + 0.35
        m.append(box([x - 0.45, 10.4 - w, h - 0.01], [x + 0.45, 10.4 + w, h + 4.25]))
    return union(m)


def scene_rotary():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 7.6 + HD_L + 2.6
    hood = plow_hood().rotate([90, 0, 0]).rotate([0, 0, -90])                      # print +y up, print +z toward -x
    b = hood.bounding_box()
    F._put(s, "Brown", hood.translate([x - b[3], 0, zd - b[2]]))
    for y in (-10.0, 10.0):
        F._put(s, "Cocoa Brown", hood_brace().rotate([90, 0, 0]).translate([x, y + 1.1, zd]))
    x += 19.0 + 2.0
    _place(s, plow_wheel(), "Cocoa Brown", (PW_Z, "Titan Gray"), x + 17.5, zd)
    for dx in (-8.6, 8.6):
        F._put(s, "Black", wheel_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x + 17.5 + dx - 0.55, 0, zd]))
    x += 35.0 + 3.0
    _place(s, shaft_skid(), "Cocoa Brown", (SH_Z, "Titan Gray"), x + 23.0, zd)
    x += 46.0 + 3.0
    _place(s, gear_skid(), "Cocoa Brown", (GR_Z, "Titan Gray"), x + 14.0, zd)
    return s


SCENES = {"rotary": scene_rotary}
