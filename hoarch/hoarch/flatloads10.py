"""Flatcar loads: heavy equipment and construction, the pilots (LOADS_HEAVY.md): real freight only, sized from published
specifications and blocked and chained the way it ships. This module has the tie-down chains every load shares and the
haul truck's dump body with its rear axle and hoist cylinders. Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in
hoarch.flatloads3. Generic equipment: no maker's name, model number or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, polar
from .locoengine import bolt_z, cyl_x, ext_z, rrect


# ================================================================== tie-down chain, printed flat
def chain_flat(pts, w=1.2, t=1.0, pitch=1.5):
    """A run of chain along a path [(x, y), ...], flat on the bed: links lying and on edge in turn on a core that ties them."""
    m = []
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        L, a = math.hypot(xb - xa, yb - ya), math.degrees(math.atan2(yb - ya, xb - xa))
        n = max(2, int(round(L / pitch)))
        p = L / n
        o = rrect(-p * 0.62, -w / 2, p * 0.62, w / 2, w / 2)
        lie = [(k + 0.5) * p for k in range(0, n, 2)]
        edge = [(k + 0.5) * p for k in range(1, n, 2)]
        q = [ext_z(cs_union([o.translate((u, 0)) for u in lie]) - cs_union([rrect(-p * 0.26, -w * 0.2, p * 0.26, w * 0.2, 0.2).translate((u, 0)) for u in lie]), 0, t * 0.72),
             ext_z(CS.square((L, 0.62)).translate((0, -0.31)), 0, t * 0.5)]
        if edge:
            q.append(ext_z(cs_union([rrect(-p * 0.66, -0.31, p * 0.66, 0.31, 0.3).translate((u, 0)) for u in edge]), 0, t))
        m.append(union(q).rotate([0, 0, a]).translate([xa, ya, 0]))
    return union(m)


def binder(x, y, a, t=1.35):
    """A ratchet binder in the chain, centred on (x, y) and lying along a degrees: barrel, two screws and the handle."""
    q = [ext_z(rrect(-1.5, -0.85, 1.5, 0.85, 0.35), 0, t), ext_z(CS.square((6.4, 0.8)).translate((-3.2, -0.4)), 0, t * 0.7), ext_z(CS.hull(cs_union([circle((0, 0), 0.6, 16), circle((3.6, 1.5), 0.42, 16)])), 0, t + 0.25)]
    q += [ext_z(circle((s * 3.2, 0), 0.8, 18), 0, t * 0.8) for s in (-1, 1)]
    return union(q).rotate([0, 0, a]).translate([x, y, 0])


# ================================================================== 1. the haul truck's dump body
DB_Z = 2.8                   # timbers brown, then the body yellow
DB_ZF = 4.3                  # the floor plate's underside, on the ribs
DB_L = 72.0                  # inside length of the floor: 20 ft 6 in
DB_TOP = 24.4                # top of the front wall, where the canopy sits
DB_REAR = 18.0               # top of the sides at the open rear end
DB_RIBS = [1.2 + 11.0 * k for k in range(7)] + [73.2]
DB_LEAN = 0.40               # the front wall leans forward this much for each mm it rises
RA_Z = 2.4
HC_Z = 2.4


def _db_hull(out, zb, front, x0=0.0, up=0.0):
    """The tub's outer form, ``out`` proud of the plate all round: a flat bottom at ``zb``, 45 degree corners, sides leaning out."""
    c = 10.3 + out * math.sqrt(2.0)                                       # y - z on the corner plates
    side = lambda z: 22.0 + out + 0.09 * (z - 11.7)
    zc = (22.0 + out - c - 0.09 * 11.7) / (1 - 0.09)                      # where the corner plate meets the side
    xf = lambda z: front + DB_LEAN * (z - DB_ZF)
    top = lambda x: DB_REAR + (DB_TOP - DB_REAR) * x / 78.0 + up
    pts = []
    for s in (-1, 1):
        for z, y in ((zb, zb + c), (zc, side(zc))):
            pts += [(x0, s * y, z), (xf(z), s * y, z)]
        z = top(x0)
        pts.append((x0, s * side(z), z))
        z = DB_TOP + up
        for _ in range(3):
            z = top(xf(z))
        pts.append((xf(z), s * side(z), z))
    return M.hull_points(pts)


@solid
def dump_body():
    """A 55-ton haul truck's body on its bearing timbers: the ribbed tub 20 ft long inside with the corners at 45 degrees, box
    rails along the top, the front wall leaning forward under the canopy's seat, frame rails with the hinge bosses, liner plates
    and wear bars inside, four lifting lugs. The rear end is open, as these are."""
    z0 = DB_Z
    cav = _db_hull(-0.95, DB_ZF + 1.1, DB_L, x0=-9.0, up=4.0)
    tub = _db_hull(0.0, DB_ZF, DB_L + 1.0)
    m = [tub]
    hoop = _db_hull(1.35, z0, DB_L + 1.0)
    for x in DB_RIBS:
        w = 1.0 if x > 2 else 1.3
        m.append(hoop ^ box([x - w, -40, z0 - 0.01], [x + w, 40, 60]))
        if 2 < x < 70:                                                    # the hoop's inner flange shows as a step on its face
            m.append(_db_hull(1.75, z0 + 0.6, DB_L + 1.0) ^ box([x - 0.45, -40, z0 + 0.7], [x + 0.45, 40, 60]))
    # box rails along the top of the sides, undersides at 45 degrees
    top = lambda x: DB_REAR + (DB_TOP - DB_REAR) * x / 78.0
    for s in (-1, 1):
        sec = lambda x: [(x, s * (22.0 + 0.09 * (top(x) - 11.7) + e), top(x) - d) for e, d in ((-0.95, 0.0), (1.9, 0.0), (1.9, 1.5), (-0.1, 3.5), (-0.95, 3.5))]
        m.append(M.hull_points(sec(0.0) + sec(78.0)))
    # the front wall: seat for the canopy, posts and a channel across
    xt = DB_L + 1.0 + DB_LEAN * (DB_TOP - DB_ZF)                           # the wall's face at the top
    m.append(M.hull_points([(x, y, z) for y in (-24.6, 24.6) for x, z in ((xt - 3.4, DB_TOP), (xt + 2.8, DB_TOP), (xt + 2.8, DB_TOP - 1.0), (xt - 1.4, DB_TOP - 5.0), (xt - 3.4, DB_TOP - 5.0))]) - M.hull_points([(x, y, z) for y in (-20.0, 20.0) for x, z in ((xt - 30, DB_TOP + 3), (xt - 0.95 + 0.4 * 3, DB_TOP + 3), (xt - 0.95 - 0.4 * 7, DB_TOP - 7), (xt - 30, DB_TOP - 7))]))
    wall = lambda z: DB_L + 1.0 + DB_LEAN * (z - DB_ZF)
    for y in (-14.0, -7.0, 0.0, 7.0, 14.0):
        m.append(along_y(poly([(wall(4.4) - 0.5, 4.4), (wall(6.0) + 1.5, 6.0), (wall(22.9) + 1.7, 22.9), (wall(22.9) - 0.5, 22.9)]), y - 0.6, y + 0.6))
    m.append(M.hull_points([(wall(z) + e, y, z) for y in (-19.5, 19.5) for z, e in ((11.6, -0.3), (13.1, 1.2), (14.3, 1.2), (14.9, -0.3))]))
    # frame rails with the hinge bosses at the back
    for s in (-1, 1):
        y0, y1 = sorted((s * 6.2, s * 9.4))
        m += [box([0.0, y0, z0 - 0.01], [DB_L + 1.6, y1, DB_ZF + 0.3])]
    body = union(m) - cav - box([CN_X0 - 0.15, -40, DB_TOP], [120, 40, 60])           # level for the canopy
    m = [body]
    # the floor's rear lip, its edge bar and the hinge ears under it
    m.append(M.hull_points([(x, y, z) for y in (-14.4, 14.4) for x, z in ((0.0, z0), (0.0, DB_ZF + 1.1), (-2.7, DB_ZF + 1.1), (-2.7, DB_ZF + 0.7))]))
    for s in (-1, 1):
        for y in (6.0, 8.8):
            m.append(along_y(CS.hull(cs_union([circle((-3.4, z0 + 1.2), 1.2, 28), CS.square((0.5, 2.4)).translate((-0.4, z0))])), *sorted((s * y, s * (y + 1.0)))))
    # liner plates on the floor with their plug welds, wear bars up the corners and sides
    zf = DB_ZF + 1.1
    fl = []
    for i in range(6):
        for j in range(3):
            xa, ya = -2.2 + 12.2 * i, -14.7 + 9.8 * j
            pl = ext_z(rrect(xa + 0.2, ya + 0.2, xa + 12.0, ya + 9.6, 0.4), zf - 0.05, zf + 0.35)
            fl.append(pl - union([M.cylinder(1, 0.4, 0.4, 14).translate([xa + 6.1 + dx, ya + 4.9 + dy, zf + 0.12]) for dx in (-4.2, 0, 4.2) for dy in (-3.2, 3.2)]))
    m.append(union(fl) ^ _db_hull(-0.5, DB_ZF, DB_L + 0.6, x0=-3.0, up=0))
    for s in (-1, 1):
        for q in (2.6, 5.2):                                              # along the corner plates
            a = 14.9 + q
            m.append(M.hull_points([(x, s * (a + dy), zf - 0.35 + q + dz) for x in (2.0, 70.0) for dy, dz in ((0.2, -0.6), (-0.25, -0.15), (-0.25, 0.6), (0.6, 0.6))]))
    for y in np.linspace(-15.6, 15.6, 7):                                 # up the front wall
        m.append(M.hull_points([(wall(z) - 0.95 - e, y + d, z) for d in (-0.6, 0.6) for z in (zf, 20.5) for e in (-0.3, 0.45)]))
    # lifting lugs on the rails
    for s in (-1, 1):
        for x in (12.2, 56.2):
            y = s * (22.0 + 0.09 * (top(x) - 11.7) + 0.55)
            m.append(along_y(CS.hull(cs_union([CS.square((4.0, 0.5)).translate((x - 2.0, top(x) - 0.4)), circle((x, top(x) + 1.7), 1.25, 28)])) - circle((x, top(x) + 1.75), 0.55, 18), y - 0.6, y + 0.6))
    # pegs for the canopy
    m += [M.cylinder(1.1, 1.0, 0.85, 24).translate([xt + 0.8, y, DB_TOP - 0.01]) for y in (-12.0, 12.0)]
    # bearing timbers under the ribs, the cleats nailed along them
    for x in DB_RIBS:
        m.append(box([x - 1.4, -16.6, 0], [x + 1.4, 16.6, z0]))
    for s in (-1, 1):
        a, b = sorted((s * 11.0, s * 13.6))
        m.append(box([-0.2, a, 0], [DB_RIBS[-1] + 1.4, b, 1.3]))
        for x in DB_RIBS:                                                 # wedges against the frame rails, spiked down
            m += [M.hull_points([(x + dx, s * y, z) for dx in (-1.4, 1.4) for y, z in ((10.0, z0 - 0.01), (13.0, z0 - 0.01), (10.0, z0 - 0.02))])]
    return union(m)


DB_XT = DB_L + 1.0 + DB_LEAN * (DB_TOP - DB_ZF)
CN_X0, CN_X1 = DB_XT - 3.4, DB_XT + 24.0


@solid
def canopy():
    """The body's cab guard, printed upside down on its smooth top: tapered ribs, a rolled lip along the front, turned-down
    edges, and two sockets that drop over the pegs on the front wall. x runs forward from the wall."""
    L = CN_X1 - CN_X0
    m = [ext_z(rrect(0, -25.2, L, 25.2, 1.0), 0, 1.3)]
    m = [m[0] - union([box([x - 0.17, -30, -1], [x + 0.17, 30, 0.3]) for x in (L * 0.36, L * 0.70)] + [box([-1, y - 0.17, -1], [L * 0.36, y + 0.17, 0.3]) for y in (-8.5, 8.5)])]
    xs = DB_XT + 2.8 - CN_X0 + 0.2                                          # clear of the seat's edge
    for y in (-20.0, -13.3, -6.65, 0.0, 6.65, 13.3, 20.0):
        m.append(along_y(poly([(xs, 1.2), (L - 0.8, 1.2), (L - 0.8, 2.2), (xs + 3.0, 5.2), (xs, 5.2)]), y - 0.55, y + 0.55))
    for s in (-1, 1):
        a, b = sorted((s * 24.1, s * 25.2))
        m.append(along_y(poly([(xs, 1.2), (L - 0.8, 1.2), (L - 0.8, 2.4), (xs + 2.0, 4.0), (xs, 4.0)]), a, b))
    m.append(box([L - 1.7, -24.4, 1.2], [L - 0.4, 24.4, 2.6]))
    m.append(box([xs + 8.6, -24.4, 1.2], [xs + 9.7, 24.4, 2.4]))
    m = union(m) - union([M.cylinder(3, 1.2, 1.2, 24).translate([DB_XT + 0.8 - CN_X0, y, 0.2]) for y in (-12.0, 12.0)])
    return m


# ------------------------------------------------------------------ its rear axle
RA_ZC = RA_Z + 8.7


@solid
def rear_axle():
    """The truck's rear axle, 13 ft long, on its skid with the input flange up: the banjo housing, its ribs and torque lugs, brake
    drums, wheel hubs with their rim studs, and planetary covers with their bolt circles; it rests in saddles bolted to the skid."""
    z = RA_Z
    zc = RA_ZC
    m = [_plank_skid(49.0, 19.0, z, plank=2.9)]
    k = lambda x0, x1, r: along_x(keel(0, zc, r, z - 0.01), x0, x1)
    m += [cyl_x(-7.0, 7.0, 0, zc, 7.9, 72), k(-5.6, 5.6, 7.9)]
    m += [M.batch_hull([cyl_x(s * 7.0 - 0.01, s * 7.0 + 0.01, 0, zc, 7.9, 72), cyl_x(s * 11.6 - 0.01, s * 11.6 + 0.01, 0, zc, 5.6, 72)]) for s in (-1, 1)]
    for s in (-1, 1):
        X = lambda a, b: tuple(sorted((s * a, s * b)))
        m += [cyl_x(*X(11.5, 13.0), 0, zc, 7.4, 72), k(*X(11.5, 13.0), 7.4), cyl_x(*X(13.0, 17.2), 0, zc, 6.7, 72), k(*X(13.0, 17.2), 6.7)]
        m += [cyl_x(*X(17.2, 18.7), 0, zc, 8.5, 80), k(*X(17.2, 18.7), 8.5), cyl_x(*X(18.7, 21.6), 0, zc, 6.0, 64), k(*X(18.7, 21.6), 6.0)]
        m += [M.batch_hull([cyl_x(*X(21.59, 21.6), 0, zc, 4.6, 48), cyl_x(*X(22.6, 22.61), 0, zc, 3.7, 48)]), cyl_x(*X(22.6, 23.0), 0, zc, 1.5, 24)]
        for a in range(0, 360, 20):                                       # rim studs
            y, q = polar(7.3, a + 10)
            if zc + q > z + 1.6:
                m.append(M.cylinder(1.1, 0.42, 0.42, 8).rotate([0, 90, 0]).translate([s * 18.7 - (0.1 if s > 0 else 1.0), y, zc + q]))
        for a in range(0, 360, 30):                                       # the planetary cover's bolts
            y, q = polar(5.3, a)
            m.append(M.cylinder(0.5, 0.36, 0.36, 6).rotate([0, 90, 0]).translate([s * 21.6 - (0.05 if s > 0 else 0.45), y, zc + q]))
        for a in (45, 90, 135):                                           # cooling oil lines and ribs on the drum
            y, q = polar(6.7, a)
            m.append(cyl_x(*X(12.9, 17.3), y, zc + q, 0.55, 14))
    # ribs round the banjo, the input flange up, torque arm lugs
    for x in (-5.2, 5.2):
        m += [cyl_x(x - 0.45, x + 0.45, 0, zc, 8.5, 72), k(x - 0.45, x + 0.45, 8.5)]
    m += [rev_z([(0, zc), (6.2, zc), (6.2, zc + 7.2), (4.2, zc + 9.4), (4.2, zc + 10.4), (5.2, zc + 11.4), (5.2, zc + 12.2), (2.2, zc + 12.2), (2.2, zc + 13.4), (0, zc + 13.4)], 72)]
    m += [bolt_z(*polar(4.6, a), zc + 12.2, 0.36, 0.45) for a in range(0, 360, 30)]
    m += [box([-0.35, -5.4, zc + 6], [0.35, 5.4, zc + 8.6]) ^ rev_z([(0, zc + 5), (5.4, zc + 5), (5.4, zc + 7.4), (4.0, zc + 9.6), (0, zc + 9.6)], 48)]
    for s in (-1, 1):
        m.append(M.hull_points([(x, s * y, q) for x in (-2.6, 2.6) for y, q in ((6.0, zc - 4.6), (9.0, zc - 1.0), (9.0, zc + 1.4), (6.0, zc + 3.4))]))
        m += [cyl_x(-3.2, 3.2, s * 8.2, zc + 0.4, 1.3, 24)]
    # steel bands over the drums, down to the skid's edge
    for x in (-15.1, 15.1):
        m.append((along_x(CS.hull(cs_union([circle((0, zc), 7.15, 64), CS.square((18.4, 0.01)).translate((-9.2, z))])), x - 0.5, x + 0.5)))
    return union(m)


# ------------------------------------------------------------------ hoist cylinders and suspension struts
@solid
def hoist_skid():
    """The body's two-stage hoist cylinders and a pair of suspension struts, lying in notched timbers on one skid under steel bands."""
    z = HC_Z
    m = [_plank_skid(33.4, 26.0, z, plank=2.8)]

    def lie(x0, y, segs, d=1):
        """A cylinder lying along x from its [(length, radius), ...], every size with its own 45 degree bed on the skid."""
        out, x = [], x0
        zc = z + 1.0 + max(r for _, r in segs)
        for L, r in segs:
            a, b = sorted((x, x + d * L))
            out += [cyl_x(a, b, y, zc, r, 44), along_x(keel(y, zc, r, z - 0.01), a, b)]
            x += d * L
        return out, zc, x

    def eye(x, y, zc, r):
        return [cyl_y(y - 1.15, y + 1.15, x, zc, r, 32), M.hull_points([(x + dx, y + dy, q) for dy in (-1.15, 1.15) for dx, q in ((-r, zc), (r, zc), (r * 0.71, zc - r * 0.71), (-r * 0.71, zc - r * 0.71))]), box([x - r * 0.72, y - 1.15, z - 0.01], [x + r * 0.72, y + 1.15, zc])]
    for y, d in ((-9.0, 1), (-1.9, -1)):
        segs = [(1.4, 2.0), (0.9, 3.0), (13.4, 2.75), (1.2, 3.15), (5.2, 2.2), (1.0, 2.5), (3.4, 1.55)]
        x0 = -d * 13.5
        o, zc, xe = lie(x0, y, segs, d)
        m += o + eye(x0 - d * 0.9, y, zc, 1.9) + eye(xe + d * 0.4, y, zc, 1.7)
        m += [M.cylinder(1.4, 0.75, 0.75, 16).translate([x0 + d * q, y, zc + 2.4]) for q in (4.4, 13.4)] + [cyl_x(*sorted((x0 + d * 4.4, x0 + d * 13.4)), y, zc + 3.2, 0.45, 12)]
    y = 7.6
    for x0, d in ((-14.6, 1), (14.6, -1)):
        segs = [(1.2, 2.6), (7.2, 3.6), (1.0, 4.0), (3.0, 2.5)]
        o, zc, xe = lie(x0, y, segs, d)
        m += o + [cyl_x(*sorted((x0 + d * q, x0 + d * (q + 0.5))), y, zc, 3.85, 44) for q in (3.0, 6.4)]
        m += [M.cylinder(1.0, 0.6, 0.6, 12).translate([x0 + d * 4.9, y, zc + 3.2]), M.cylinder(0.5, 0.95, 0.95, 6).translate([x0 + d * 4.9, y, zc + 4.1])]
    for x in (-7.4, 7.4):                                                 # steel bands across the lot
        m.append(M.hull_points([(x + dx, yy, q) for dx in (-0.5, 0.5) for yy, q in ((-12.9, z - 0.01), (-12.9, z + 0.3), (-9.0, z + 6.85), (-1.9, z + 6.85), (1.5, z - 0.01))]) ^ box([-50, -50, z - 0.01], [50, 50, 60]))
    return union(m)


def over_chain(top, h, foot, t=1.1):
    """A chain over a load, printed flat and stood up across it: along the top (``top`` wide, ``h`` above the deck), down both
    sides to stake pocket plates ``foot`` apart, a ratchet binder on each side. The plates' ends glue flat to the deck."""
    a = [(-foot / 2, 0.4), (-top / 2, h), (top / 2, h), (foot / 2, 0.4)]
    q = [chain_flat(a, t=t)]
    q += [ext_z(circle(p, 0.62, 16), 0, t) for p in a[1:3]]
    for s in (-1, 1):
        d = (foot - top) / 2
        b = binder(-(top / 2 + d * 0.5), h * 0.5, math.degrees(math.atan2(h, d)), t + 0.25)               # both handles outward, clear of the load
        q.append(b if s < 0 else b.mirror([1, 0, 0]))
        x0, x1 = sorted((s * (foot / 2 - 1.9), s * (foot / 2 + 0.5)))
        q.append(ext_z(rrect(x0, 0.0, x1, 1.5, 0.3), 0, t + 0.5))
    return union(q)


def square_chain(half, h, t=1.1):
    """A chain round a load as wide as the deck: straight up both sides, clear of a load ``half`` wide each way, over square corner irons and
    across the top at ``h``, its binder lying along the top. Prints flat; the feet stand at the deck's edges and glue to the load's sides."""
    x = half + 0.85
    q = [chain_flat([(-x, 0.4), (-x, h + 0.6), (x, h + 0.6), (x, 0.4)], t=t)]
    for s in (-1, 1):
        a, b = sorted((s * (x - 0.75), s * (x + 0.85)))
        q.append(ext_z(rrect(a, 0.0, b, 1.5, 0.3), 0, t + 0.5))
        c, d = sorted((s * (half - 1.6), s * (x + 0.75)))
        e, f = sorted((s * (half + 0.1), s * (x + 0.75)))
        q += [ext_z(rrect(c, h + 0.02, d, h + 1.35, 0.25), 0, t + 0.3), ext_z(rrect(e, h - 1.6, f, h + 1.35, 0.25), 0, t + 0.3)]      # corner irons
    b = binder(0.0, h + 0.75, 0.0, t + 0.25)
    lo = b.bounding_box()[1]
    q.append(b if lo >= h + 0.02 else b.translate([0, h + 0.02 - lo, 0]))
    return union(q)


def tie_chain(ya, yb, h, foot=32.6, t=1.1):
    """A chain over a load that is not in the middle of the car: across its top from ya to yb at h, down to the plates ``foot`` apart."""
    def side(y):                                                          # the left side, its top at y < 0 or not
        d = y + foot / 2
        x0, x1 = -foot / 2 - 0.5, -foot / 2 + 1.9
        L = math.hypot(d, h)
        k = min(0.5, 6.5 / L)
        return [chain_flat([(-foot / 2, 0.4), (y, h)], t=t), binder(-foot / 2 + d * k, 0.4 + (h - 0.4) * k, math.degrees(math.atan2(h, d)), t + 0.25), ext_z(circle((y, h), 0.62, 16), 0, t), ext_z(rrect(x0, 0.0, x1, 1.5, 0.3), 0, t + 0.5)]
    return union(side(ya) + [q.mirror([1, 0, 0]) for q in side(-yb)] + [chain_flat([(ya, h), (yb, h)], t=t)])


@solid
def body_chains():
    """The V of tie-down chain off one end of the body, flat: two runs with their ratchet binders to the stake pockets' hooks."""
    m = [ext_z(rrect(-1.6, -9.6, 1.0, 9.6, 0.8), 0, 1.1) - ext_z(rrect(-0.7, -8.4, 0.2, 8.4, 0.3), 0.6, 2)]
    for s in (-1, 1):
        a, b = (0.0, s * 8.2), (17.0, s * 14.8)
        m += [chain_flat([a, b]), binder((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))), ext_z(rrect(15.6, *sorted((s * 13.2, s * 16.6))[:1], 18.8, sorted((s * 13.2, s * 16.6))[1], 0.5), 0, 0.9)]
    return union(m)


def scene_dumpbody():
    L = ft(60.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 22.5
    b = dump_body()
    lo, hi = b.trim_by_plane((0, 0, -1), -DB_Z - 1e-3), b.trim_by_plane((0, 0, 1), DB_Z + 1e-3)
    F._put(s, "Cocoa Brown", lo.translate([x, 0, zd]))
    F._put(s, "Sunflower Yellow", hi.translate([x, 0, zd]))
    F._put(s, "Sunflower Yellow", canopy().rotate([180, 0, 0]).translate([x + CN_X0, 0, zd + DB_TOP + 1.3]))
    c = body_chains()
    F._put(s, "Black", c.translate([x + 77.0, 0, zd]))
    F._put(s, "Black", c.rotate([0, 0, 180]).translate([x - 3.0, 0, zd]))
    _place(s, rear_axle(), "Cocoa Brown", (RA_Z, "Titan Gray"), x + CN_X1 + 2.5 + 24.5, zd)
    _place(s, hoist_skid(), "Cocoa Brown", (HC_Z, "Silver"), x + CN_X1 + 2.5 + 49.0 + 2.5 + 13.0, zd, rz=90)
    return s


SCENES = {"dumpbody": scene_dumpbody}
