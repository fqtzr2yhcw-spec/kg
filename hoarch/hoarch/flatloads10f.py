"""Flatcar loads: heavy equipment and construction (LOADS_HEAVY.md): corrugated steel culvert nested three sizes deep; two combine corn
heads with the machine's dual wheels; new rail in tiers with its track hardware. Made for the 0.2 mm nozzle at 0.10 mm
layers, to the rules in hoarch.flatloads3. Generic equipment: no maker's name, model number or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, inch, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, loft, polar
from .flatloads8 import stroke
from .flatloads10 import over_chain, tie_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect

# ================================================================== 1. nested culvert
CP_L = 35.0                                 # 10 ft lengths
CP_D = (27.4, 23.6, 19.8)                   # 94, 81 and 68 in over the corrugations
CP_T = 0.9
CP_P, CP_A = inch(5.0), 0.24                # 5 in corrugations, a little deeper than scale so they show
CD_Z = 1.5                                  # the pipe's belly over the deck


def spiral(r, L, z0=0.0, sign=1, seg=64, per=16):
    """A solid cylinder with spiral corrugations, four abreast as the strip is rolled, the lock seam a shade proud."""
    n = int(round(L / (CP_P / per)))                                      # crests fall on the mesh, so none is clipped
    m = M.extrude(circle((0, 0), r, seg), L, n)

    def f(v):
        v = np.array(v)
        q = np.hypot(v[:, 0], v[:, 1])
        a = np.arctan2(v[:, 1], v[:, 0])
        ph = 2 * np.pi * v[:, 2] / CP_P - 4 * a * sign
        k = np.minimum(1.0, np.minimum(v[:, 2], L - v[:, 2]) / 0.9)      # plain at the ends
        seam = np.where(np.abs(np.mod(ph + np.pi, 8 * np.pi) - np.pi) < 0.9, 0.12, 0.0)
        v[:, 2] = np.round(v[:, 2], 6)
        d = np.where(q > r * 0.5, (CP_A * np.cos(ph) + seam) * k, 0.0)
        s = np.where(q > 1e-6, (q + d) / np.maximum(q, 1e-6), 1.0)
        v[:, 0] *= s
        v[:, 1] *= s
        return v

    return m.warp_batch(f).translate([0, 0, z0])


def _pipe(D, L, t=CP_T):
    r = D / 2 - CP_A
    return spiral(r, L) - spiral(r - t, L + 0.02, -0.01, per=8)


@solid
def culvert_nest():
    """Three 10 ft lengths of spiral corrugated culvert, 94, 81 and 68 in across, nested one in another, printed standing on end."""
    m, y = [], 0.0
    for i, D in enumerate(CP_D):
        m.append(_pipe(D, CP_L).translate([0, y, 0]))
        if i + 1 < len(CP_D):
            a, b = D / 2 - CP_T - CP_A * 0.5, CP_D[i + 1] / 2
            y1 = y - (a - b) - 0.10                                       # the next size lies in the bottom of this one
            m.append(box([-2.6, y - a - 0.3, 0], [2.6, y - a + 0.75, CP_L]) ^ (M.cylinder(CP_L, a + 0.3, a + 0.3, 96).translate([0, y, 0]) - M.cylinder(CP_L + 1, b - 0.5, b - 0.5, 96).translate([0, y1, -0.5])))
            y = y1
    return union(m)


@solid
def culvert_cradle():
    """Two timbers cut and chocked to a pipe, tied by boards."""
    zc = CD_Z + CP_D[0] / 2
    half = [(16.4, 0.0), (16.4, 2.4), (14.6, 2.4), (12.9, 7.6), (11.0, 7.6), (5.0, 2.4)]
    cs = poly(half + [(-x, z) for x, z in half[::-1]]) - circle((0, zc), CP_D[0] / 2 + 0.28, 96)
    m = [along_x(cs, x - 1.8, x + 1.8) for x in (-10.5, 10.5)]
    return union(m + [box([-16.6, y - 1.4, 0], [16.6, y + 1.4, 1.0]) for y in (-12.6, 0.0, 12.6)] + [box([x - 1.8, -16.4, 0], [x + 1.8, 16.4, 0.9]) for x in (-10.5, 10.5)])


@solid
def culvert_strap():
    """A steel strap over a pipe, printed flat and stood up across the car: over the top, down both sides to its anchor plates, with
    the crimped seal and the tensioner's tail."""
    zc, r = CD_Z + CP_D[0] / 2, CP_D[0] / 2 + 0.72
    pts = [(-16.0, 0.3), (-r - 0.05, zc - 2.0)] + [polar(r, a) for a in range(180, -1, -6)] + [(r + 0.05, zc - 2.0), (16.0, 0.3)]
    pts = pts[:2] + [(x, y + zc) for x, y in pts[2:-2]] + pts[-2:]
    m = [ext_z(stroke(pts, 0.85), 0, 1.5)]
    m += [ext_z(rrect(*sorted((s * 14.4, s * 16.7))[:1], 0.0, max(s * 14.4, s * 16.7), 1.3, 0.3), 0, 1.9) for s in (-1, 1)]
    m += [ext_z(rrect(-1.5, zc + r - 0.42, 1.5, zc + r + 0.72, 0.2), 0, 1.9), ext_z(stroke([(-r * 0.80, zc + r * 0.62), (-r * 0.86 - 0.7, zc + r * 0.52)], 1.0), 0, 1.7)]
    return union(m)


CB_Z = 2.2


@solid
def band_skid():
    """Coupling bands on a skid: three sizes set one inside another, corrugated to match the pipe, each split and drawn up by bolts
    through angle lugs; the bolt bucket in the middle."""
    z = CB_Z
    m = [_plank_skid(33.0, 33.0, z, plank=2.75)]
    for i, D in enumerate((29.6, 24.6, 19.6)):
        L = 7.6
        ring = _pipe(D, L, 0.85)
        a = 200 + 55 * i
        cut = box([D / 2 - 3, -0.45, -1], [D / 2 + 3, 0.45, L + 1])
        lug = [box([D / 2 - 1.3, s * 0.95 - 0.5, 0], [D / 2 + 1.05, s * 0.95 + 0.5, L]) for s in (-1, 1)] + [cyl_y(-1.9, 1.9, D / 2 + 0.55, h, 0.45, 12) for h in (1.6, 3.8, 6.0)]
        m.append((ring - cut + union(lug)).rotate([0, 0, a]).translate([0, 0, z - 0.01]))
    m += [rev_z([(0, 0), (3.0, 0), (3.5, 5.2), (3.8, 5.2), (3.8, 5.8), (3.0, 5.8), (2.9, 5.0), (0, 5.0)], 44).translate([0, 0, z - 0.01])]
    m += [bolt_z(polar(1.7, a)[0], polar(1.7, a)[1], z + 4.9, 0.55, 0.5) for a in range(0, 360, 72)] + [bolt_z(0, 0, z + 4.9, 0.6, 0.7)]
    return union(m)


def _flare(r, W, L, h1, t=0.95):
    """A flared end section standing on its collar, floor toward -y: a round pipe end opening into a flat-floored apron."""
    def body(g):
        w = W / 2 + g
        c = M.cylinder(3.0, r + g, r + g, 72)
        base = M.cylinder(0.05, r + g, r + g, 72).translate([0, 0, 2.95])
        top = ext_z(CS.hull(cs_union([rrect(-w, -r - g, w, -r + 2.6, 0.9), circle((0, 0), r + g, 48)])), L - 0.05, L)
        return c + M.batch_hull([base, top])
    lead = along_x(poly([(r + 5, 2.0), (r + 5, L + 5), (-r + h1, L + 5), (-r + h1, L), (r + 0.4, 5.6), (r + 0.4, 2.0)]), -60, 60)      # sloped open top
    shell = body(0.0) - body(-t) - box([-60, -60, L - 0.04], [60, 60, L + 9]) - M.cylinder(4, r - t, r - t, 72).translate([0, 0, -1])
    rim = (body(0.42) - body(-t)) ^ along_x(CS.hull(cs_union([circle((r - 0.2, 5.9), 0.75, 12), circle((-r + h1 - 0.6, L - 0.5), 0.75, 12)])), -60, 60)
    collar = M.cylinder(1.2, r + 0.95, r + 0.95, 72) + M.cylinder(0.95, r + 0.95, r, 72).translate([0, 0, 1.19]) - M.cylinder(4, r - t, r - t, 72).translate([0, 0, -1])
    return ((shell - lead) + rim + collar).trim_by_plane((0, 1, 0), -r)


@solid
def end_section_big():
    """A flared end section for the 48 in pipe, printed standing on its collar; it rides on its flat floor."""
    return _flare(7.2, 27.0, 18.2, 3.4)


@solid
def end_section_small():
    """The 36 in end section that rides inside the bigger one."""
    return _flare(5.3, 20.2, 14.4, 2.8)


@solid
def flare_skid():
    """The skid under the end sections, with side cleats."""
    m = [_plank_skid(23.6, 33.0, CB_Z, plank=2.62)]
    return union(m + [box([-4.0, s * 15.1 - 0.8, CB_Z - 0.01], [10.4, s * 15.1 + 0.8, CB_Z + 1.4]) for s in (-1, 1)])


def scene_culvert():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    zc = CD_Z + CP_D[0] / 2
    x = 6.2
    for i in range(3):
        F._put(s, "Cocoa Brown", culvert_cradle().translate([x + CP_L / 2, 0, zd]))
        q = culvert_nest().rotate([90, 0, 90]) if i % 2 == 0 else culvert_nest().rotate([90, 0, -90]).translate([CP_L, 0, 0])
        F._put(s, "Silver", q.translate([x, 0, zd + zc]))
        for d in (4.2, CP_L - 4.2):
            F._put(s, "Black", culvert_strap().rotate([90, 0, 90]).translate([x + d - 0.75, 0, zd]))
        x += CP_L + 1.8
    _place(s, band_skid(), "Cocoa Brown", (CB_Z, "Silver"), x + 16.6, zd)
    x += 33.2 + 1.6
    F._put(s, "Cocoa Brown", flare_skid().translate([x + 11.8, 0, zd]))
    F._put(s, "Silver", end_section_big().rotate([90, 0, 90]).translate([x + 1.2, 0, zd + CB_Z + 7.2]))
    F._put(s, "Silver", end_section_small().rotate([90, 0, 90]).translate([x + 6.4, 0, zd + CB_Z + 5.3 + 1.05]))
    return s


# ================================================================== 2. combine corn heads
CH_Z = 2.2
CH_P = inch(30.0)                           # 30 in rows
CR_Z = 1.6
HC_X = 3.5 * CH_P                           # the chains pass over the last row at each end
WS_Z = 2.2


@solid
def corn_frame():
    """An 8-row corn head's frame on its shipping skid: the trough with its cross auger, flights running both ways to the feeder
    opening, the back sheet with its ribs and drive shaft, and the end shields."""
    z = CH_Z
    zb = z - 0.01
    W = 36.5
    yc, zc = 8.2, z + 5.0
    m = [_plank_skid(2 * W, 33.0, z, plank=2.8)]
    tr = poly([(2.4, zb), (15.2, zb), (15.2, z + 2.0), (14.2, z + 3.0), (14.2, z + 13.4), (13.1, z + 13.4), (12.4, z + 5.2), (4.4, z + 3.2), (2.4, z + 2.6)]) - circle((yc, zc), 3.7, 72)
    back = along_x(tr + poly([(13.1, z + 12.3), (14.2, z + 12.3), (15.0, z + 13.2), (15.0, z + 14.8), (12.3, z + 14.8), (12.3, z + 13.2)]), -W + 0.4, W - 0.4)
    m.append(back - along_y(poly([(-8.0, z + 3.4), (8.0, z + 3.4), (8.0, z + 6.6), (3.2, z + 11.4), (-3.2, z + 11.4), (-8.0, z + 6.6)]), 11.0, 40.0))
    fr = poly([(-9.3, z + 2.0), (9.3, z + 2.0), (9.3, z + 7.2), (3.8, z + 12.7), (-3.8, z + 12.7), (-9.3, z + 7.2)]) - poly([(-8.0, z + 3.4), (8.0, z + 3.4), (8.0, z + 6.6), (3.2, z + 11.4), (-3.2, z + 11.4), (-8.0, z + 6.6)])
    m.append(M.batch_hull([along_y(poly([(-9.3, z + 1.9), (9.3, z + 1.9), (9.3, z + 7.2), (3.8, z + 12.7), (-3.8, z + 12.7), (-9.3, z + 7.2)]), 14.1, 15.0)]) ^ along_y(fr, 13.0, 15.0))
    m += [M.hull_points([(x + dx, y, q) for dx in (-0.4, 0.4) for y, q in ((14.0, z + 1.8), (15.4, z + 1.8), (15.4, z + 4.0), (14.8, z + 13.4), (14.0, z + 13.4))]) for x in (-33.0, -25.6, -18.2, -11.6, 11.6, 18.2, 25.6, 33.0)]
    m += [along_x(keel(15.2, z + 3.3, 0.62, z + 1.95), a, b) + cyl_x(a, b, 15.2, z + 3.3, 0.62, 18) for a, b in ((-27.6, -8.8), (8.8, 27.6))]
    m += [box([x - 1.5, 13.6, zb], [x + 1.5, 16.3, z + 4.9]) + ext_z(rrect(x - 1.0, 14.4, x + 1.0, 16.0, 0.3), z + 4.8, z + 5.3) for x in (-21.9, 21.9)]
    # auger
    La = 2 * W - 1.0
    m += [cyl_x(-La / 2, La / 2, yc, zc, 1.45, 36), along_x(keel(yc, zc, 1.45, z + 0.8), -La / 2, La / 2)]
    sec = cs_union([poly([(0, 0)] + [polar(3.85, a) for a in np.linspace(0, 42, 8)])])
    Lf, pitch = La / 2 - 5.2, 6.6
    fl = M.extrude(sec, Lf, int(Lf / 0.22), 360.0 * Lf / pitch)
    m += [fl.rotate([0, 90, 0]).translate([5.2, yc, zc]), fl.rotate([0, 90, 0]).mirror([1, 0, 0]).translate([-5.2, yc, zc])]
    m += [box([-4.4, -0.45, -3.7], [4.4, 0.45, 3.7]).rotate([a, 0, 0]).translate([0, yc, zc]) for a in (0, 90)]
    for s in (-1, 1):                                                     # end shields
        prof = poly([(2.3, zb), (15.6, zb), (15.6, z + 11.6), (13.8, z + 15.2), (9.6, z + 13.6), (4.6, z + 7.6), (2.3, z + 4.6)])
        m.append(along_x(prof, *sorted((s * (W - 1.1), s * W))))
        m.append(along_x(prof.offset(-1.3, JoinType.Round) - prof.offset(-2.0, JoinType.Round), *sorted((s * (W - 0.2), s * (W + 0.3)))) ^ box([-60, -60, z + 1.0], [60, 60, 60]))
    return union(m) - union([box([s * HC_X - 1.1, 13.2, z], [s * HC_X + 1.1, 20.0, z + 2.4]) for s in (-1, 1)])


@solid
def corn_snouts():
    """The head's eight row units and nine snouts as one comb: steel deck plates with their slots, gathering chains with their lugs,
    and the long poly snouts, hinged at the middle."""
    m, cut = [], []
    m.append(ext_z(rrect(-35.8, -8.2, 35.8, 1.9, 0.4), 0, 1.0))
    for i in range(8):
        x = (i - 3.5) * CH_P
        cut.append(box([x - 0.42, -9.5, -1], [x + 0.42, 0.4, 3]))
        for s in (-1, 1):
            m.append(box([x + s * 1.05 - 0.35, -8.8, 0], [x + s * 1.05 + 0.35, 1.8, 1.3]))
            m += [box([x + s * 1.05 - 0.45, y - 0.32, 0.9], [x + s * 1.05 + 0.45, y + 0.32, 1.6]) for y in np.arange(-8.2, 1.4, 1.5)]
    dk = union(m) - union(cut)
    m = [dk]
    for i in range(9):
        x = (i - 4) * CH_P
        w = 5.0 if 0 < i < 8 else 3.0
        st = [(1.9, w / 2, 3.4, 0.30, 5.6), (-2.6, w / 2, 3.2, 0.26, 5.8), (-8.6, w * 0.40, 2.1, 0.22, 3.9), (-13.4, w * 0.26, 1.3, 0.2, 2.1), (-16.4, 0.55, 0.55, 0.25, 0.9)]
        ps = lambda q: [(x + e * a, q[0], b) for e in (-1, 1) for a, b in ((q[1], 0.0), (q[1], q[2]), (q[3] + q[1] * 0.35, q[4]))]
        u = union([M.hull_points(ps(a) + ps(b)) for a, b in zip(st, st[1:])])
        u = u - along_x(poly([(-5.0, 1.8), (-4.6, 1.8), (-4.3, 9), (-4.7, 9)]), x - 9, x + 9) + M.hull_points([(x + e * a, y, b) for e in (-1, 1) for y in (-5.4, -4.0) for a, b in ((w * 0.45 - 0.35, 0.0), (w * 0.43 - 0.4, 2.3), (w * 0.17, 4.3))])
        m.append(u)
    return union(m)


@solid
def wheel_skid():
    """The skid under the combine's dual wheels, with blocks round them."""
    z = WS_Z
    m = [_plank_skid(29.0, 28.6, z, plank=2.6)]
    m += [box([-3.2, -1.0, z - 0.01], [3.2, 1.0, z + 1.8]).rotate([0, 0, a + 90]).translate([*[12.7 * v for v in (math.cos(math.radians(a)), math.sin(math.radians(a)))], 0]) ^ box([-14.4, -14.1, 0], [14.4, 14.1, 9]) for a in (0, 60, 120, 180, 240, 300)]
    return union(m)


TY_R, TY_W = 11.3, 6.4


@solid
def combine_tire():
    """A combine's drive tire, 6 ft 5 in tall, printed flat: rounded shoulders and sidewall rings, and the tractor lugs in two staggered
    rows of chevrons."""
    c = [(5.7, 0), (8.7, 0), (8.95, 0.25), (9.2, 0), (9.6, 0.1), (10.35, 1.0), (10.35, TY_W - 1.0), (9.6, TY_W - 0.1), (9.2, TY_W), (8.95, TY_W - 0.25), (8.7, TY_W), (7.0, TY_W), (6.7, TY_W - 0.35), (6.2, TY_W - 0.35), (5.7, TY_W - 0.7)]
    m = [rev_z(c, 120)]
    n = 18
    for k in range(n):
        for up in (0, 1):
            a = 360.0 / n * (k + 0.5 * up)
            f = (lambda q: q) if not up else (lambda q: TY_W - q)
            pts = []
            for z, da, w, r in ((0.15, 0.0, 6.0, 10.6), (1.0, 3.0, 5.2, TY_R), (3.5, 15.0, 4.4, TY_R)):
                pts += [(*polar(rr, a + da + e * w / 2), f(z)) for e in (-1, 1) for rr in (9.4, r)]
            pts += [(*polar(9.6, a + 17.0 + e * 2.2), f(4.4)) for e in (-1, 1)]
            m.append(M.hull_points(pts))
    return union(m)


@solid
def wheel_disc():
    """The tire's wheel: the rim's edge, the dished disc with its hand holes and the ring of studs round the hub."""
    r = 5.55
    m = rev_z([(0, 0), (r, 0), (r, 5.0), (r - 0.75, 5.0), (r - 1.1, 2.6), (3.3, 1.7), (2.9, 2.5), (1.5, 2.5), (1.5, 3.3), (0, 3.3)], 90)
    m = m - union([M.cylinder(4, 0.55, 0.55, 18).translate([*polar(3.85, a), 1.2]) for a in range(0, 360, 60)])
    return m + union([bolt_z(*polar(2.2, a), 2.45, 0.32, 0.4) for a in range(0, 360, 36)])


@solid
def wheel_chain():
    """The chain over the pair of wheels."""
    return over_chain(24.4, WS_Z + 2 * TY_W + 0.75, 32.6)


@solid
def head_chain():
    """The chain that holds a corn head to its skid: from the front edge up between two snouts, over the back sheet and down."""
    return tie_chain(12.6, 15.75, 15.55, 31.4)


def scene_cornhead():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 2.8
    for i in range(2):
        xc = x + 36.7
        rz = 0 if i == 0 else 180
        fr = corn_frame()
        for col, part in (("Cocoa Brown", fr.trim_by_plane((0, 0, -1), -CH_Z - 1e-3)), ("Red", fr.trim_by_plane((0, 0, 1), CH_Z + 1e-3))):
            F._put(s, col, part.rotate([0, 0, rz]).translate([xc, 0, zd]))
        cb = corn_snouts()
        for col, part in (("Silver", cb.trim_by_plane((0, 0, -1), -CR_Z - 1e-3)), ("Black", cb.trim_by_plane((0, 0, 1), CR_Z + 1e-3))):
            F._put(s, col, part.translate([0, 0.2, CH_Z]).rotate([0, 0, rz]).translate([xc, 0, zd]))
        for d in (-HC_X, HC_X):
            F._put(s, "Black", head_chain().rotate([90, 0, 90]).translate([d - 0.55, 0, CH_Z]).rotate([0, 0, rz]).translate([xc, 0, zd]))
        x += 73.6 + 1.6
    xc = x + 14.7
    F._put(s, "Cocoa Brown", wheel_skid().translate([xc, 0, zd]))
    for k in range(2):
        F._put(s, "Black", combine_tire().rotate([0, 0, 7.0 * k]).translate([xc, 0, zd + WS_Z + TY_W * k]))
        F._put(s, "Ivory White", wheel_disc().rotate([0, 0, 13.0 * k]).translate([xc, 0, zd + WS_Z + TY_W * k]))
    F._put(s, "Black", wheel_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([xc - 0.55, 0, zd]))
    return s


# ================================================================== 3. new rail
RL_L = 136.5                                # 39 ft
RL_H = 2.2                                  # 136 lb rail, 7 5/16 in high, rounded up to a whole layer
RL_N, RL_S = 15, 2.1
RL_TX = [9.0, 32.6, 56.2, 79.8, 103.4, 127.0]
RL_ST = 0.95                                # strips between tiers
RD_H = 2.4
TP_Z = 2.0
SK_Z = 2.0


def _rail_cs(y):
    h = [(0.875, 0.0), (0.875, 0.2), (0.25, 0.52), (0.25, 1.34), (0.475, 1.57), (0.475, 1.98), (0.36, RL_H)]
    return poly([(y + a, b) for a, b in h] + [(y - a, b) for a, b in h[::-1]])


def _rails(seed):
    rng = np.random.default_rng(seed)
    m, cut = [], []
    for i in range(RL_N):
        y = (i - (RL_N - 1) / 2) * RL_S
        a, b = float(rng.uniform(0, 1.6)), float(rng.uniform(0, 1.6))
        m.append(along_x(_rail_cs(y), a, RL_L - b))
    for d in (2.6, 4.0, 5.6):
        cut += [cyl_y(-20, 20, x, 0.95, 0.24, 10) for x in (d + 0.4, RL_L - d - 0.4)]
    w = (RL_N - 1) / 2 * RL_S
    m += [box([x - 1.1, -w, 0], [x + 1.1, w, 0.5]) for x in RL_TX]
    return union(m) - union(cut)


@solid
def rail_tier():
    """A tier of fifteen 39 ft rails, bases down, their ends a little uneven, with the wood strips for the next tier across the heads."""
    w = (RL_N - 1) / 2 * RL_S + 0.55
    return _rails(3) + union([box([x - 1.2, -w, RL_H - 0.03], [x + 1.2, w, RL_H + RL_ST]) for x in RL_TX])


@solid
def rail_tier_top():
    """The top tier, without strips."""
    return _rails(8)


@solid
def rail_dunnage():
    """The timbers under the rail, tied by boards."""
    m = [box([x - 1.6, -16.4, 0], [x + 1.6, 16.4, RD_H]) for x in RL_TX]
    return union(m + [box([RL_TX[0] - 1.6, y - 1.2, 0], [RL_TX[-1] + 1.6, y + 1.2, 1.2]) for y in (-9.0, 9.0)])


RS_H = RD_H + 4 * RL_H + 3 * RL_ST


@solid
def rail_stakes():
    """A pair of side stakes and the board nailed across their tops, printed flat and stood up over the load."""
    a, b = 15.85, 17.5
    m = [ext_z(poly([(s * a, 0), (s * b, 0), (s * b, RS_H + 2.0), (s * a, RS_H + 2.0)]), 0, 2.0) for s in (-1, 1)]
    m += [ext_z(rrect(-b, RS_H + 0.12, b, RS_H + 2.0, 0.2), 0, 1.6)]
    m += [M.cylinder(0.5, 0.35, 0.35, 10).translate([s * (a + 0.8) + dx, RS_H + 1.05, 1.9]) for s in (-1, 1) for dx in (-0.35, 0.35)]
    return union(m)


@solid
def plate_skid():
    """Tie plates in strapped stacks and two bundles of joint bars on a skid."""
    z = TP_Z
    zb = z - 0.01
    m = [_plank_skid(20.6, 33.0, z, plank=2.71)]
    hs = [8, 8, 7, 8, 6, 8, 8, 5, 8]
    for i, x in enumerate((-7.5, -2.5, 2.5, 7.5)):
        for j in range(8):
            y = -14.5 + 2.75 * j
            n = hs[(i * 3 + j) % len(hs)]
            for k in range(n):
                m.append(box([x - 2.1, y - 1.12, z + 0.42 * k - (0.01 if k == 0 else 0)], [x + 2.1, y + 1.12, z + 0.42 * k + 0.30]))
            m.append(box([x - 1.98, y - 1.0, zb], [x + 1.98, y + 1.0, z + 0.42 * n - 0.13]))
            m += [box([x + d - 0.17, y - 1.12, z + 0.42 * n - 0.14], [x + d + 0.17, y + 1.12, z + 0.42 * n + 0.14]) for d in (-0.95, 0.95)]
    for x in (-5.1, 5.1):                                                 # joint bars, 36 in, stacked on their sides
        for j in range(4):
            y = 9.3 + 1.75 * j
            for k in range(3):
                z0 = z + 1.25 * k
                m += [box([x - 4.7, y - 0.78, z0 - 0.01], [x + 4.7, y + 0.78, z0 + 0.8]), M.hull_points([(x + dx, y + dy, q) for dx in (-4.7, 4.7) for dy, q in ((-0.78, z0 + 0.79), (0.78, z0 + 0.79), (-0.45, z0 + 1.26), (0.45, z0 + 1.26))])]
        m += [M.cylinder(0.3, 0.32, 0.32, 10).translate([x + d, 9.3 + 1.75 * j, z + 3.74]) for d in (-3.6, -2.0, -0.6, 0.6, 2.0, 3.6) for j in range(4)]
        m += [box([x + d - 0.4, 8.3, zb], [x + d + 0.4, 15.6, z + 4.15]) for d in (-2.8, 2.8)]
    return union(m)


@solid
def keg_skid():
    """Kegs of track spikes on a skid, twenty-four of them, hooped and headed; three stand open with the spikes showing."""
    z = SK_Z
    m = [_plank_skid(20.6, 33.0, z, plank=2.71)]
    r, h = 2.05, 5.3
    prof = [(0, -0.01), (r - 0.18, -0.01), (r - 0.04, 0.5), (r + 0.12, 0.55), (r + 0.16, 1.0), (r + 0.03, 1.05), (r + 0.1, h / 2), (r + 0.03, h - 1.05), (r + 0.16, h - 1.0), (r + 0.12, h - 0.55), (r - 0.04, h - 0.5), (r - 0.18, h), (r - 0.5, h), (r - 0.5, h - 0.4), (0, h - 0.4)]
    k = 0
    for i, x in enumerate((-7.2, -2.4, 2.4, 7.2)):
        for j in range(6):
            y = -13.25 + 5.3 * j
            m.append(rev_z(prof, 40).translate([x, y, z]))
            if (i * 6 + j) in (4, 11, 21):
                m += [bolt_z(x + 0.75 * math.cos(q), y + 0.75 * math.sin(q), z + h - 0.45, 0.42, 0.5 + 0.12 * (p % 3)) for p, q in enumerate(np.linspace(0, 5.2, 5))]
            else:
                m += [box([x - 1.35, y + d - 0.05, z + h - 0.45], [x + 1.35, y + d + 0.05, z + h - 0.28]) for d in (-0.7, 0.0, 0.7)]
            k += 1
    m += [box([-9.6, y - 0.3, z - 0.01], [9.6, y + 0.3, z + 0.8]) for y in (-10.6, -5.3, 0.0, 5.3, 10.6)]
    return union(m)


def scene_rail():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x0 = 3.0
    F._put(s, "Cocoa Brown", rail_dunnage().translate([x0, 0, zd]))
    for k in range(4):
        z = zd + RD_H + (RL_H + RL_ST) * k
        if k == 3:
            F._put(s, "Titan Gray", rail_tier_top().translate([x0, 0, z]))
            continue
        t = rail_tier()
        t = t if k % 2 == 0 else t.rotate([0, 0, 180]).translate([RL_L, 0, 0])
        for col, part in (("Titan Gray", t.trim_by_plane((0, 0, -1), -RL_H - 1e-3)), ("Cocoa Brown", t.trim_by_plane((0, 0, 1), RL_H + 1e-3))):
            F._put(s, col, part.translate([x0, 0, z]))
    for x in (20.8, 44.4, 68.0, 91.6, 115.2):
        F._put(s, "Cocoa Brown", rail_stakes().rotate([90, 0, 90]).translate([x0 + x - 1.0, 0, zd]))
    x = x0 + RL_L + 2.4
    _place(s, plate_skid(), "Cocoa Brown", (TP_Z, "Titan Gray"), x + 10.3, zd)
    _place(s, keg_skid(), "Cocoa Brown", (SK_Z, "Desert Tan"), x + 20.6 + 1.6 + 10.3, zd)
    return s


SCENES = {"culvert": scene_culvert, "cornhead": scene_cornhead, "rail": scene_rail}
