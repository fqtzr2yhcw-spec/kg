"""Scenery packs, second batch (SCENERY_BATCH2.md): the farmyard. See hoarch.scenes2c for the rules."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads3b import boss_x, boss_y
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads7 import above, smooth
from .flatloads7c import bar
from .flatloads8 import chain, stroke
from .locoengine import bolt_x, bolt_y, bolt_z, ext_z, rrect
from .scenes2 import loft, show_at, sq
from .scenes2c import beam, climb, pigeon, rod

S2 = math.sqrt(2.0)

FY_WOOD = 7.0                # bench, bunk and barrow: wood below, straw above
FY_HIVE = 8.0                # hives and the milk cooler: white below, metal above
FY_PUMP = 2.0                # the pump's platform
FY_MUD = 0.6                 # hens and hogs: the ground under them


# ================================================================== 6. the farmyard: the windmill
WM_A0, WM_K = 12.6, 0.12     # the tower's half width at the ground, and how fast it draws in
WM_AX = 90.0                 # the wheel's shaft
WM_Y = 4.4                   # the gearbox's face, in front of the tower's middle


def _wm(z):
    return WM_A0 - WM_K * z


@solid
def windmill_tower():
    """A wooden windmill tower on its sills: four corner posts drawn in to the top, five panels of cross bracing, girts,
    the ladder, the pump rod down the middle to the pump on its well cover, the platform under the wheel, and the
    gearbox with a socket for the wheel and a slot for the tail."""
    m = [ext_z(rrect(-14.2, -14.2, 14.2, 14.2, 0.4), 0, 0.6)]
    for s in (-1, 1):
        m += [box([-14.0, s * 12.6 - 1.2, 0], [14.0, s * 12.6 + 1.2, 1.8]), box([s * 12.6 - 1.2, -14.0, 0], [s * 12.6 + 1.2, 14.0, 1.8])]
    top = 81.0
    w = 0.85
    post = lambda z, sx, sy: [(sx * _wm(z) + dx, sy * _wm(z) + dy, z) for dx in (-w, w) for dy in (-w, w)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.append(M.hull_points(post(0.6, sx, sy) + post(top, sx, sy)))
    lev = [2.4]
    while lev[-1] < 70:
        lev.append(lev[-1] + 1.0 * 2 * _wm(lev[-1]) / (1 + WM_K))
    lev = [z for z in lev if z < 80]
    faces = []
    for a, b in zip(lev, lev[1:]):
        A, B = _wm(a), _wm(b)
        zm = a + (b - a) * A / (A + B)
        C = _wm(zm)
        for s in (-1, 1):
            faces.append(beam((-s * A, -A - 0.5, a), (s * B, -B - 0.5, b), 0.95, 1.1))
        faces.append(box([-C, -C - 0.95, zm - 0.55], [C, -C - 0.05, zm + 0.55]))
        faces.append(M.hull_points([(x, -C + y, z) for y in (-1.0, 0.2) for x, z in ((-1.3, zm), (1.3, zm), (-0.7, zm - 0.6), (0.7, zm - 0.6), (0, zm + 1.3))]))
        faces += [bolt_y(0.0, -C - 1.0, zm + 0.1, -1, 0.35)]
        if B < 6.5:
            faces.append(box([-B, -B - 0.8, b - 0.5], [B, -B + 0.4, b + 0.5]))
    for k in range(4):
        m.append(union(faces).rotate([0, 0, 90 * k]))
    lad = []                                                                     # the ladder lies on the front face
    z0, z1 = 1.0, 70.6
    y = lambda z: -_wm(z) - 0.9
    for s in (-1, 1):
        lad.append(M.hull_points([(s * 1.9 + dx, y(z) + dy, z) for z in (z0, z1) for dx in (-0.42, 0.42) for dy in (-1.0, 0.1)]))
    lad += [box([-1.9, y(z) - 0.75, z], [1.9, y(z) - 0.2, z + 0.55]) for z in np.arange(z0 + 2.4, z1 - 1.5, 3.4)]
    m += lad
    # the well cover, the pump, the rod and its guides
    m.append(box([-6.0, -6.0, 0], [6.0, 6.0, 2.2]) - union([box([x - 0.1, -9, 1.95], [x + 0.1, 9, 3]) for x in np.arange(-4.5, 5, 1.5)]))
    m.append(rev_z([(0, 2.1), (2.4, 2.1), (2.4, 2.8), (1.6, 3.3), (1.5, 4.0), (1.5, 9.0), (1.9, 9.4), (1.9, 10.2), (1.5, 10.6), (1.3, 13.0), (0.8, 14.0), (0, 14.0)], 32))
    m.append(M.hull_points([(1.0, yy, z) for yy in (-0.5, 0.5) for z in (5.0, 8.2)] + [(3.6, yy, z) for yy in (-0.5, 0.5) for z in (7.5, 8.2)]))
    m.append(M.hull_points([(2.9, yy, z) for yy in (-0.6, 0.6) for z in (6.9, 8.3)] + [(3.9, yy, z) for yy in (-0.6, 0.6) for z in (7.0, 8.3)]))
    m.append(box([-0.75, -0.75, 13.0], [0.75, 0.75, 84.0]))
    for z in (26.0, 50.0):
        q = _wm(z) - 0.4
        r = q * S2
        m += [beam((sx * q, sy * q, z), (sx * 0.3, sy * 0.3, z + r), 0.9, 1.0) for sx in (-1, 1) for sy in (-1, 1)]
        m.append(box([-1.3, -1.3, z + r - 1.0], [1.3, 1.3, z + r + 0.9]) ^ M.hull_points([(x, yy, zz) for h, zz in ((0.6, z + r - 1.2), (2.4, z + r + 0.6), (2.4, z + r + 3)) for x in (-h, h) for yy in (-h, h)]))
    zp, P = 71.0, 7.4                                                            # the platform: planks on joists, on brackets out from the posts
    a = _wm(zp) + w - 0.1
    m.append(box([-P, -P, zp], [P, P, zp + 0.9]) - box([-2.6, -2.6, 0], [2.6, 2.6, 99]) - union([box([x - 0.1, -20, zp + 0.6], [x + 0.1, 20, zp + 2]) for x in np.arange(-5.4, 6, 1.8)]))
    for k in range(4):
        for d in (-a + 0.4, 0.0, a - 0.4):
            m.append(M.hull_points([(d + dx, y, z) for dx in (-0.45, 0.45) for y, z in ((-a + 0.7, zp - (P - a) - 1.5), (-a + 0.7, zp + 0.1), (-P, zp - 0.75), (-P, zp + 0.1), (-a + 0.05, zp - (P - a) - 0.9))]).rotate([0, 0, 90 * k]))
        m.append(M.hull_points([(x, y, z) for x in (-a, a) for y, z in ((-a - 0.05, zp - 2.6), (-a + 0.8, zp - 2.6), (-a - 0.05, zp + 0.1), (-a + 0.8, zp + 0.1))]).rotate([0, 0, 90 * k]))
        m.append(M.hull_points([(x + dx, -y + dy, z) for dx in (-0.45, 0.45) for dy in (-0.45, 0.45) for x, y, z in ((a - 0.5, a - 0.5, zp - (P - a) - 0.9), (a - 0.5, a - 0.5, zp + 0.1), (P - 0.45, P - 0.45, zp - 0.5), (P - 0.45, P - 0.45, zp + 0.1))]).rotate([0, 0, 90 * k]))
    # the head: cap timbers, the mast pipe, the gearbox
    a = _wm(top)
    m.append(M.hull(union([box([-a - w, -a - w, top - 2.5], [a + w, a + w, top - 2.4]), box([-a - w - 0.6, -a - w - 0.6, top - 1.8], [a + w + 0.6, a + w + 0.6, top])])) - M.hull(union([box([-a + w, -a + w, top - 2.6], [a - w, a - w, top - 2.5]), box([-1.0, -1.0, top - 2.5 + a - w - 1.0], [1.0, 1.0, top - 2.4 + a - w - 1.0])])))
    m.append(rev_z([(0, top - 0.1), (2.5, top - 0.1), (2.5, top + 0.6), (1.6, top + 1.4), (1.6, 88.0), (0, 88.0)], 32))
    side = poly([(-1.6, 84.8), (1.6, 84.8), (1.6 + 2.0, 86.8), (3.6, 91.2), (2.6, 92.6), (-3.0, 92.6), (-WM_Y, 91.8), (-WM_Y, 87.6)])
    g = along_x(side, -1.9, 1.9) + M.hull_points([(sx * 2.35, yy, z) for sx in (-1, 1) for yy, z in ((-1.4, 87.6), (1.8, 87.6), (-1.4, 91.4), (1.8, 91.4))] + [(sx * 1.8, yy, z) for sx in (-1, 1) for yy, z in ((-1.4, 87.0), (1.8, 87.0), (-1.4, 92.0), (1.8, 92.0))])
    g = g + boss_y(0, -WM_Y + 0.2, WM_AX, 1.9, -0.2, 32)
    tear = cs_union([circle((0, WM_AX), 1.0, 24), poly([(-1.0 / S2, WM_AX + 1.0 / S2), (1.0 / S2, WM_AX + 1.0 / S2), (0, WM_AX + 1.0 * S2)])])
    m.append(g)
    return union(m) - along_y(tear, -9, -1.4) - box([-0.72, 0.4, 88.8], [0.72, 9, 99])


@solid
def windmill_wheel():
    """The windmill's wheel, printed flat on its face: twenty-four pitched blades on two rims, six arms, the hub and
    the shaft that goes into the gearbox."""
    m = []
    n = 24
    for k in range(n):
        pts = []
        for r, c in ((5.6, 1.15), (14.0, 2.5)):
            t = 0.62
            pts += [(r, -c / 2, 0.0), (r, -c / 2 + t, 0.0), (r, c / 2 - t, c + 0.1), (r, c / 2, c + 0.1), (r, c / 2, c - 0.35), (r, -c / 2, 0.35)]
        m.append(M.hull_points(pts).rotate([0, 0, 360.0 * k / n]))
    m += [ext_z(circle((0, 0), r + 0.5, 120) - circle((0, 0), r - 0.5, 120), 0, 1.0) for r in (6.6, 12.6)]
    for k in range(6):
        m.append(M.hull_points([(1.0, s * 0.75, z) for s in (-1, 1) for z in (0, 1.5)] + [(12.6, s * 0.5, z) for s in (-1, 1) for z in (0, 1.0)]).rotate([0, 0, 60 * k + 7.5]))
    m.append(rev_z([(0, 0), (2.4, 0), (2.4, 1.6), (1.7, 2.0), (1.7, 3.0), (0.85, 3.0), (0.85, 5.6), (0.6, 5.9), (0, 5.9)], 36))
    m += [M.cylinder(0.3, 0.4, 0.3, 6).translate([*polar(2.0, 60 * k + 37.5), 1.55]) for k in range(6)]
    return union(m)


@solid
def windmill_tail():
    """The tail: its vane of ribbed sheet, cut in a swallowtail, on a braced boom with the tongue for the gearbox's
    slot. Printed flat."""
    t = 1.2
    v = poly([(10.0, -3.4), (22.0, -5.2), (20.2, 0.0), (22.0, 5.2), (10.0, 3.4)])
    m = [ext_z(cs_union([poly([(0, -1.4), (3.2, -1.4), (3.2, -0.8), (21.0, -0.6), (21.0, 0.6), (3.2, 0.8), (3.2, 1.9), (0, 1.9)]), v, bar((3.0, 0.4), (10.6, 3.0), 0.9), bar((3.0, -0.4), (10.6, -3.0), 0.9)]), 0, t)]
    rim = v - v.offset(-0.5, JoinType.Miter)
    m.append(ext_z(rim, t - 0.01, t + 0.3))
    m += [ext_z(bar((x, -9), (x, 9), 0.4) ^ v, t - 0.01, t + 0.3) for x in (12.6, 15.2, 17.8)]
    m.append(ext_z(CS.square((20.0, 1.2)).translate((3.6, -0.6)) ^ (v + CS.square((8.0, 9)).translate((3.6, -4))), t - 0.01, t + 0.5))
    return union(m)


# ================================================================== water, bees
@solid
def hand_pump():
    """A pitcher-spout hand pump on its well cover, the handle up, a bucket under the spout."""
    h = FY_PUMP
    m = [box([-8.0, -7.0, 0], [8.0, 7.0, 0.9]), box([-8.0, -7.0, 0.8], [8.0, 7.0, h])]
    m[1] = m[1] - union([box([x - 0.11, -9, h - 0.3], [x + 0.11, 9, h + 1]) for x in np.arange(-6.0, 6.1, 2.0)])
    m += [M.cylinder(0.15, 0.24, 0.2, 8).translate([x, y, h - 0.02]) for x in np.arange(-7.0, 7.1, 2.0) for y in (-5.8, 5.8)]
    m += [box([-8.0, y - 0.6, 0], [8.0, y + 0.6, 0.9]) for y in (-6.4, 0.0, 6.4)]
    p = [rev_z([(0, h - 0.02), (2.5, h - 0.02), (2.5, h + 0.6), (1.7, h + 1.1), (1.25, h + 1.9), (1.15, h + 5.4), (1.6, h + 5.9), (1.6, h + 6.4), (1.45, h + 6.6), (1.45, h + 10.0), (1.8, h + 10.4), (1.8, h + 11.0), (1.0, h + 11.8), (0.7, h + 12.6), (0, h + 12.6)], 40)]
    p += [bolt_z(*polar(2.05, 60 * k + 30), h + 0.6, 0.26, 0.28) for k in range(6)]
    sp = [M.hull(M.sphere(0.85, 18).translate([0, -0.6, h + 6.0]) + M.sphere(0.72, 18).translate([0, -3.4, h + 8.6])), chain([(0, -3.4, h + 8.6, 0.72), (0, -4.1, h + 8.6, 0.62)], 16)]
    sp.append(M.hull_points([(x, y, z) for x in (-0.35, 0.35) for y, z in ((-1.0, h + 2.6), (-1.0, h + 7.4), (-3.9, h + 7.9), (-3.9, h + 8.6), (-3.2, h + 7.2))]))
    p += sp
    p += [box([-0.75, 0.6, h + 9.0], [0.75, 2.0, h + 12.4]) ^ M.hull_points([(x, y, z) for x in (-1, 1) for y, z in ((0.6, h + 9.0), (0.6, h + 12.4), (2.0, h + 10.4), (2.0, h + 12.4))])]
    p.append(chain([(0, 0, h + 12.4, 0.5), (0, 1.4, h + 12.5, 0.6), (0, 2.6, h + 13.4, 0.52), (0, 5.4, h + 16.6, 0.5), (0, 6.2, h + 18.2, 0.62)], 14))     # the handle
    p.append(rev_z([(0, h - 0.02), (1.5, h - 0.02), (1.5, h + 0.3), (1.9, h + 3.6), (2.05, h + 3.75), (2.05, h + 4.1), (1.6, h + 4.1), (1.4, h + 1.4), (0, h + 1.4)], 36).translate([0, -4.7, 0]))
    return union(m) + union(p)


@solid
def stock_trough():
    """A plank water trough on runners, its ends let in, with iron straps and a plug."""
    L, W, H = 16.0, 5.2, 8.0
    m = [box([-L + 0.4, -W + 0.5, 0], [L - 0.4, W - 0.5, 1.4])]
    out = poly([(-W + 0.9, 1.0), (W - 0.9, 1.0), (W, H), (-W, H)])
    inn = poly([(-W + 2.1, 2.4), (W - 2.1, 2.4), (W - 1.2, H + 1), (-W + 1.2, H + 1)])
    m.append(along_x(out, -L, L) - along_x(inn, -L + 2.3, L - 2.3))
    seams = [along_x(cs_union([CS.square((0.4, 0.2)).translate((-W + 0.9 - 0.9 * (z - 1) / 7 - 0.2, z)), CS.square((0.4, 0.2)).translate((W - 0.9 + 0.9 * (z - 1) / 7 - 0.2, z))]), -L - 1, L + 1) for z in (3.3, 5.6)]
    body = union(m) - union(seams)
    ex = []
    for x in (-L + 1.4, -5.0, 5.0, L - 1.4):                                     # cleats up the sides
        for s in (-1, 1):
            ex.append(M.hull_points([(x + dx, s * y, z) for dx in (-0.7, 0.7) for y, z in ((W - 1.2, 0.0), (W - 0.4, 0.0), (W + 0.5, H), (W - 0.5, H))]))
            ex += [bolt_y(x, s * (W - 0.4 + 0.9 * z / H), z, s, 0.26) for z in (2.0, 4.6, 7.0)]
    ex += [box([x - 0.6, -W + 0.5, H - 1.2], [x + 0.6, W - 0.5, H]) for x in (-5.0, 5.0)]
    ex.append(boss_x(L, 0, 3.4, 0.7, 0.7, 20))
    return body + union(ex)


@solid
def hive_pair():
    """Two box hives side by side on a slatted stand: bottom boards with their landing lips, two or three boxes with
    hand holds, tin telescoping lids with a stone to hold one down."""
    m = [box([-9.5, y - 0.8, 0], [9.5, y + 0.8, 1.4]) for y in (-3.0, 0.0, 3.0)] + [box([-9.5, -3.8, 0], [9.5, 3.8, 0.5])]
    m += [box([x - 0.75, -3.8, 0.0], [x + 0.75, 3.8, 1.4]) for x in (-8.7, -6.4, -4.1, -1.8, 1.8, 4.1, 6.4, 8.7)]
    cut = []
    for x0, joints in ((-4.7, (4.6,)), (4.7, (3.6, 5.9))):
        m += [box([x0 - 2.9, -4.2, 1.3], [x0 + 2.9, 3.4, 1.9]), box([x0 - 2.8, -3.0, 0], [x0 + 2.8, 3.0, 1.4])]
        m.append(M.hull_points([(x0 + sx * 2.9, y, z) for sx in (-1, 1) for y, z in ((-3.6, 1.0), (-3.6, 1.9), (-4.9, 1.6), (-4.9, 1.9))]))
        m.append(box([x0 - 2.65, -3.2, 1.8], [x0 + 2.65, 3.2, FY_HIVE]))
        zs = (1.9,) + joints + (FY_HIVE,)
        cut += [box([x0 - 3.4, -9, z - 0.1], [x0 + 3.4, 9, z + 0.1]) - box([x0 - 2.5, -3.05, 0], [x0 + 2.5, 3.05, 20]) for z in joints]
        for a, b in zip(zs, zs[1:]):
            zc = (a + b) / 2 + 0.3
            cut += [box([x0 - 0.8, -3.7, zc - 0.25], [x0 + 0.8, -2.8, zc + 0.25]), box([x0 - 3.2, -0.9, zc - 0.25], [x0 - 2.3, 0.9, zc + 0.25]), box([x0 + 2.3, -0.9, zc - 0.25], [x0 + 3.2, 0.9, zc + 0.25])]
        cut.append(box([x0 - 1.7, -3.7, 1.9], [x0 + 1.7, -2.6, 2.4]))
        z = FY_HIVE
        m.append(M.hull(union([box([x0 - 2.65, -3.2, z - 0.01], [x0 + 2.65, 3.2, z]), box([x0 - 3.05, -3.6, z + 0.35], [x0 + 3.05, 3.6, z + 1.0]), box([x0 - 2.8, -3.35, z + 1.1], [x0 + 2.8, 3.35, z + 1.2])])))
    m.append(M.hull(union([M.sphere(0.9, 10).scale([1.3, 1, 0.6]).translate([4.9, 0.4, FY_HIVE + 1.5]), box([3.9, -0.4, FY_HIVE + 1.0], [5.8, 1.1, FY_HIVE + 1.2])])))
    return union(m) - union(cut)


def _skep(r, h, seed):
    """A straw skep: coils of straw rope laid round, stitched, with its little door."""
    n = int(h / 0.62)
    pts = []
    for i in range(n + 1):
        z = 0.62 * i
        q = r * math.sqrt(max(0.0, 1 - (max(0.0, z - h * 0.28) / (h * 0.76)) ** 2.3))
        pts += [(max(q - 0.16, 0.2), z), (q + 0.06, z + 0.16), (q + 0.06, z + 0.42)]
    m = rev_z([(0, 0)] + pts + [(0, 0.62 * n + 0.42)], 56)
    m = m - M.cylinder(1.3, 0.75, 0.55, 14).scale([1, 3, 1]).translate([0, -r, -0.1]) + rev_z([(0, h - 0.6), (0.7, h - 0.6), (0.75, h + 0.3), (0.5, h + 0.8), (0, h + 0.9)], 16)
    rng = np.random.default_rng(seed)
    st = []
    for i in range(1, n - 1):                                                    # the stitches
        z = 0.62 * i + 0.16
        q = r * math.sqrt(max(0.0, 1 - (max(0.0, z - h * 0.28) / (h * 0.76)) ** 2.3)) + 0.06
        k = max(8, int(2 * math.pi * q / 1.1))
        st += [box([q - 0.4, -0.1, z - 0.1], [q + 0.14, 0.1, z + 0.36]).rotate([0, 0, 360.0 * (j + 0.5 * (i % 2)) / k + rng.uniform(-4, 4)]) for j in range(k)]
    return m + union(st)


@solid
def skep_bench():
    """Three straw skeps on an old plank bench with a shelf under it."""
    h = FY_WOOD
    m = [ext_z(rrect(-14.0, -3.9, 14.0, 3.9, 0.3), 0, 0.6)]
    for x in (-11.6, -3.9, 3.9, 11.6):
        m.append(box([x - 0.65, -3.5, 0], [x + 0.65, 3.5, h - 0.9]))
    m.append(box([-14.0, -4.0, h - 1.2], [14.0, 4.0, h]) - union([box([-99, y - 0.1, h - 0.25], [99, y + 0.1, h + 1]) for y in (-1.3, 1.4)]))
    m += [M.hull_points([(x + dx, s * y, z) for dx in (-0.65, 0.65) for y, z in ((3.2, h - 1.8), (3.2, h - 0.5), (4.0, h - 1.0), (4.0, h - 0.5))]) for x in (-11.6, -3.9, 3.9, 11.6) for s in (-1, 1)]
    m.append(box([-14.0, 2.2, 2.0], [14.0, 3.2, 3.4]))
    sk = [_skep(3.15, 6.4, 1).rotate([0, 0, -8]).translate([-9.2, 0, h - 0.01]), _skep(3.3, 5.8, 2).rotate([0, 0, 6]).translate([0.2, 0.1, h - 0.01]), _skep(3.0, 6.8, 3).rotate([0, 0, 14]).translate([9.4, -0.1, h - 0.01])]
    return union(m + sk)


# ================================================================== the hens
CO_X, CO_Y, CO_H = 10.0, 12.0, 14.0                                              # the hen house: half width and depth, eaves


@solid
def hen_house():
    """The hen house on its skids: board and batten, a cleated ramp to the pop hole, a door and a window in front, a row
    of nest boxes with their lids down one side; its top cut to a 45 degree peak for the roof."""
    X, Y, H = CO_X, CO_Y, CO_H
    z0 = 2.0
    m = [box([-X + 0.6, -Y, 0], [-X + 2.8, Y, z0 + 0.1]), box([X - 2.8, -Y, 0], [X - 0.6, Y, z0 + 0.1]), box([-X + 0.6, -Y + 0.6, 0], [X - 0.6, Y - 0.6, z0 + 0.1])]
    body = along_y(poly([(-X, z0), (X, z0), (X, H), (0, H + X), (-X, H)]), -Y, Y)
    ridge = lambda x: H + X - abs(x) - 1.6
    bat = []
    for s in (-1, 1):
        for x in np.arange(-8.4, 9, 2.1):                                        # battens on the ends
            bat.append(box([x - 0.24, min(s * (Y - 0.1), s * (Y + 0.28)), z0 + 0.6], [x + 0.24, max(s * (Y - 0.1), s * (Y + 0.28)), ridge(x)]))
        for y in np.arange(-10.5, 11, 2.1):
            bat.append(box([min(s * (X - 0.1), s * (X + 0.28)), y - 0.24, z0 + 0.6], [max(s * (X - 0.1), s * (X + 0.28)), y + 0.24, H - 1.0]))
    trim = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            trim.append(box([sx * X - 0.55 if sx > 0 else -X - 0.4, sy * Y - 0.55 if sy > 0 else -Y - 0.4, z0], [X + 0.4 if sx > 0 else -X + 0.55, Y + 0.4 if sy > 0 else -Y + 0.55, H - 0.9]))
    trim.append(M.hull(union([box([-X + 0.6, -Y + 0.6, 1.0], [X - 0.6, Y - 0.6, 1.1]), box([-X - 0.35, -Y - 0.35, z0], [X + 0.35, Y + 0.35, z0 + 0.7])])))
    f, cut = [], []
    yb = -Y
    dx = 4.6                                                                     # the keeper's door, with its strap hinges
    f.append(box([dx - 3.1, yb - 0.5, z0 + 0.5], [dx + 3.1, yb + 0.1, 17.4]) ^ M.hull_points([(x, y, z) for x in (dx - 3.1, dx + 3.1) for y in (yb - 0.5, yb + 0.1) for z in (0, ridge(x) - 0.8)]))
    cut += [box([dx - 2.5, yb - 1, z0 + 1.1], [dx + 2.5, yb - 0.2, 15.0]) ^ box([-99, -99, 0], [99, 99, 15.0])]
    leaf = [box([dx - 2.3, yb - 0.45, z0 + 1.2], [dx + 2.3, yb + 0.1, 14.6]) - union([box([dx + q - 0.09, -99, 0], [dx + q + 0.09, yb - 0.25, 99]) for q in (-0.8, 0.8)])]
    leaf += [box([dx - 2.3, yb - 0.75, z], [dx + 1.6, yb - 0.3, z + 0.75]) for z in (4.8, 11.8)] + [box([dx - 2.2, yb - 0.8, 8.6], [dx - 1.6, yb - 0.3, 9.7])]
    px = -5.2                                                                    # the pop hole, its slide, and the ramp
    f.append(box([px - 2.3, yb - 0.5, z0 + 0.5], [px + 2.3, yb + 0.1, 10.6]))
    cut.append(along_y(cs_union([CS.square((2.8, 3.4)).translate((px - 1.4, z0 + 1.6)), poly([(px - 1.4, z0 + 4.9), (px + 1.4, z0 + 4.9), (px, z0 + 6.3)])]), yb - 1, yb + 2.2))
    f.append(box([px - 1.7, yb - 0.85, 8.8], [px + 1.7, yb - 0.4, 10.4]))
    ramp = along_x(poly([(yb + 0.1, 0), (yb + 0.1, z0 + 1.6), (yb - 0.6, z0 + 1.6), (yb - 8.6, 0.5), (yb - 8.6, 0)]), px - 1.6, px + 1.6)
    f.append(ramp)
    f += [box([px - 1.6, yb - q - 0.2, 0], [px + 1.6, yb - q + 0.2, 0.75 + (8.6 - q) * 3.1 / 8.0]) for q in np.arange(1.4, 8.4, 1.5)]
    # window high in the back gable, louvre in the front one
    for s, zc in ((-1, 19.2), (1, 18.8)):
        f.append(along_y(cs_union([poly([(-2.3, zc - 1.8), (2.3, zc - 1.8), (2.3, zc + 0.4), (0, zc + 2.7), (-2.3, zc + 0.4)])]), *sorted((s * (Y - 0.1), s * (Y + 0.45)))))
        cut += [along_y(poly([(-1.6, z), (1.6, z), (1.6, z + 0.45), (-1.6, z + 0.45)]), *sorted((s * (Y - 0.3), s * (Y + 2)))) for z in (zc - 1.2, zc - 0.2)]
    # nest boxes down the east side, their lid a slope
    n = [along_y(poly([(X - 0.1, 3.0), (X + 0.6, 3.4), (X + 3.6, 6.4), (X + 3.6, 9.0), (X - 0.1, 11.4)]), -7.6, 7.6)]
    n.append(M.hull_points([(x, y, z) for y in (-8.1, 8.1) for x, z in ((X - 0.1, 10.9), (X - 0.1, 11.9), (X + 3.6, 8.5), (X + 4.1, 8.9), (X + 4.1, 9.3))]))
    n += [box([X + 3.0, y - 0.25, 6.0], [X + 3.95, y + 0.25, 8.6]) ^ along_y(poly([(X, 3.0), (X + 3.95, 6.7), (X + 3.95, 9), (X, 11)]), -9, 9) for y in (-7.35, -2.5, 2.5, 7.35)]
    n += [M.hull_points([(X + 3.5, y - 0.6, 7.2), (X + 3.5, y + 0.6, 7.2), (X + 4.0, y - 0.6, 7.7), (X + 4.0, y + 0.6, 7.7), (X + 3.5, y - 0.6, 8.1), (X + 3.5, y + 0.6, 8.1)]) for y in (-5.0, 0.0, 5.0)]
    w = []                                                                       # a four-light window on the west side
    wy, wz = 0.0, 7.6
    w.append(box([-X - 0.6, wy - 3.0, wz - 2.9], [-X + 0.1, wy + 3.0, wz + 2.9]) ^ M.hull_points([(x, y, z) for x, e in ((-X + 0.1, 0.8), (-X - 0.6, 0.0)) for y in (-9, 9) for z in (wz - 2.2 - e, wz + 2.9)]))
    pane = [box([-X - 1, wy + a, wz + b], [-X - 0.1, wy + a + 2.0, wz + b + 1.9]) for a in (-2.25, 0.25) for b in (-2.05, 0.35)]
    return (body + union(m + bat + trim + f + w) - union(cut + pane)) + union(leaf + n)


@solid
def hen_roof():
    """The hen house's roof, a tent of corrugated iron at 45 degrees with its ridge roll, a slatted vent and a rooster on
    it. It stands on its eaves to print."""
    t, e = 1.35, 1.3
    X, Y = CO_X + 0.05, CO_Y + 1.5
    zr = X + e                                                                   # inside peak above the eaves
    sec = poly([(-X - e, 0), (0, zr), (X + e, 0), (X + e + t, 0), (0, zr + t), (-X - e - t, 0)])
    m = [along_y(sec, -Y, Y)]
    m += [along_y(poly([(-X - e - t - 0.25, 0), (0, zr + t + 0.25), (X + e + t + 0.25, 0), (X + e, 0), (0, zr), (-X - e, 0)]), y - 0.25, y + 0.25) for y in np.arange(-Y + 0.6, Y, 1.02)]
    zp = zr + t
    m.append(along_y(poly([(-1.5, zp - 1.6), (-1.5, zp - 1.0), (0, zp + 0.55), (1.5, zp - 1.0), (1.5, zp - 1.6)]) - poly([(-3, zr - 3), (3, zr - 3), (0, zr)]), -Y - 0.15, Y + 0.15))
    v = [box([-1.9, -2.2, zp - 1.9], [1.9, 2.2, zp + 2.4])] + [M.hull(union([box([-1.9, -2.2, zp + 2.3], [1.9, 2.2, zp + 2.4]), box([-2.6, -2.9, zp + 3.1], [2.6, 2.9, zp + 3.4]), box([-0.1, -2.2, zp + 5.4], [0.1, 2.2, zp + 5.5])]))]
    slots = [box([-9, y - 1.4, z], [9, y + 1.4, z + 0.4]) - box([-1.5, -9, 0], [1.5, 9, 99]) for y in (0,) for z in (zp + 0.3, zp + 1.1, zp + 1.9)]
    under = along_y(poly([(-X - e, 0), (0, zr), (X + e, 0)]), -99, 99)
    m = union(m + v) - union(slots) - under
    r = [chain([(0, 0.9, 1.25, 0.7), (0, 0.0, 1.05, 0.95), (0, -0.9, 1.35, 0.7), (0, -1.3, 2.3, 0.45), (0, -1.35, 2.75, 0.46)], 14), M.cylinder(1.2, 0.8, 0.4, 12).translate([0, 0, -0.4]),
         M.cylinder(0.6, 0.24, 0.05, 8).rotate([100, 0, 0]).translate([0, -1.7, 2.75])]
    r += [M.hull_points([(x, y, z) for x in (-0.22, 0.22) for y, z in ((-1.7, 3.0), (-0.95, 3.0), (-0.9, 3.7), (-1.6, 3.55))])]
    r += [M.hull_points([(x, y, z) for x in (-0.25, 0.25) for y, z in ((0.7, 0.9), (1.2, 1.4), (1.9 + 0.25 * k, 2.4 + 0.35 * k), (1.3, 3.3 + 0.2 * k), (0.7, 1.9))]) for k in range(2)]
    return m + union(r).translate([0, -Y + 3.2, zp + 0.5])


@solid
def hen_run():
    """The run: posts on a sill, chicken wire between the rails, a gate with its latch on the front."""
    X, Y, H = 14.0, 10.5, 9.0
    m = [box([-X, -Y, 0], [X, Y, 1.3]) - box([-X + 1.7, -Y + 1.7, -1], [X - 1.7, Y - 1.7, 9])]
    for y, s in ((-Y + 0.6, -1), (Y - 0.6, 1)):
        xs = np.linspace(-X + 0.65, X - 0.65, 5)
        m += [box([x - 0.6, y - 0.6, 0], [x + 0.6, y + 0.6, H + 0.6]) for x in xs]
        m.append(box([-X, y - 0.5, H - 0.9], [X, y + 0.5, H]))
        reg = CS.square((2 * X - 0.6, H - 1.4)).translate((-X + 0.3, 1.0))
        lat = [bar((u, 0), (u + 12, 12), 0.42) for u in np.arange(-X - 12, X, 2.0)] + [bar((u, 0), (u - 12, 12), 0.42) for u in np.arange(-X, X + 13, 2.0)]
        m.append(along_y(cs_union(lat) ^ reg, y - 0.25, y + 0.25))
    for x in (-X + 0.6, X - 0.6):
        ys = np.linspace(-Y + 0.65, Y - 0.65, 4)
        m += [box([x - 0.6, y - 0.6, 0], [x + 0.6, y + 0.6, H + 0.6]) for y in ys]
        m.append(box([x - 0.5, -Y, H - 0.9], [x + 0.5, Y, H]))
        reg = CS.square((2 * Y - 0.6, H - 1.4)).translate((-Y + 0.3, 1.0))
        lat = [bar((u, 0), (u + 12, 12), 0.42) for u in np.arange(-Y - 12, Y, 2.0)] + [bar((u, 0), (u - 12, 12), 0.42) for u in np.arange(-Y, Y + 13, 2.0)]
        m.append(along_x(cs_union(lat) ^ reg, x - 0.25, x + 0.25))
    x0, x1 = np.linspace(-X + 0.65, X - 0.65, 5)[1:3]                            # the gate
    y = -Y + 0.6
    m += [along_y(bar((x0 + 0.4, 1.6), (x1 - 0.4, H - 1.4), 0.9), y - 0.75, y + 0.3), box([x1 - 1.4, y - 0.95, 4.6], [x1 + 0.4, y - 0.4, 5.3]), box([x0 - 0.5, y - 0.85, 6.6], [x0 + 1.6, y - 0.4, 7.3]), box([x0 - 0.5, y - 0.85, 2.0], [x0 + 1.6, y - 0.4, 2.7])]
    return union(m)


def _patch(rx, ry, seed, h=FY_MUD, n=40):
    """A patch of trodden ground with a ragged edge."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = 1 + 0.05 * np.sin(3 * a + rng.uniform(0, 6)) + 0.04 * np.sin(7 * a + rng.uniform(0, 6)) + rng.uniform(-0.02, 0.02, n)
    o = poly([(rx * q * math.cos(t), ry * q * math.sin(t)) for q, t in zip(r, a)])
    m = ext_z(o, 0, h)
    c = [M.sphere(rng.uniform(0.3, 0.7), 8).scale([1.4, 1, 0.35]).rotate([0, 0, rng.uniform(0, 180)]).translate([rx * 0.88 * q * math.cos(t), ry * 0.88 * q * math.sin(t), h + 0.02]) for q, t in zip(rng.uniform(0, 1, int(rx * ry / 5)) ** 0.5, rng.uniform(0, 6.28, int(rx * ry / 5)))]
    return m - union(c)


def _hen(turn=0.0, peck=False, cock=False):
    """A hen standing on z = 0, facing +x: feathered legs to the ground, tail up, comb and wattle."""
    k = 1.12 if cock else 1.0
    b = [chain([(1.0, 0, 1.75, 0.78), (0.0, 0, 1.6, 1.12), (-1.0, 0, 1.75, 0.82), (-1.9, 0, 2.5, 0.42)], 18), M.cylinder(1.3, 0.62, 0.8, 14).translate([0.1, 0, -0.02])]
    b += [M.hull_points([(-1.0, y, 1.6) for y in (-0.5, 0.5)] + [(-2.3, y, 2.7) for y in (-0.3, 0.3)] + [(-2.2, y, 3.5 + 0.4 * cock) for y in (-0.2, 0.2)] + [(-0.8, y, 2.5) for y in (-0.3, 0.3)])]
    if peck:
        hd = (2.35, 0.95)
        b += [chain([(1.0, 0, 1.75, 0.78), (1.8, 0, 1.45, 0.5), (hd[0], 0, hd[1], 0.46)], 14), M.hull(M.sphere(0.3, 10).translate([hd[0] + 0.2, 0, hd[1] - 0.2]) + M.cylinder(0.2, 0.26, 0.3, 8).translate([hd[0] + 0.35, 0, -0.02])), M.hull_points([(hd[0] + x, y, hd[1] + z) for y in (-0.2, 0.2) for x, z in ((-0.1, 0.3), (0.45, 0.25), (0.0, 0.8), (0.4, 0.7))])]
    else:
        hd = (1.75, 3.15 + 0.5 * cock)
        b += [chain([(1.0, 0, 1.85, 0.74), (1.5, 0, hd[1] - 0.6, 0.48), (hd[0], 0, hd[1], 0.48)], 14), M.cylinder(0.65, 0.24, 0.06, 8).rotate([0, 95, 0]).translate([hd[0] + 0.32, 0, hd[1]]),
              M.hull_points([(hd[0] + x, y, hd[1] + z) for y in (-0.2, 0.2) for x, z in ((-0.4, 0.3), (0.35, 0.3), (-0.35, 0.85), (0.25, 0.9))]), M.hull(M.sphere(0.24, 8).translate([hd[0] + 0.3, 0, hd[1] - 0.4]) + M.sphere(0.2, 8).translate([hd[0] - 0.05, 0, hd[1] - 0.6]))]
    b += [M.hull(M.sphere(0.62, 12).scale([1.3, 0.5, 0.9]).translate([0.3, s * 0.95, 1.85]) + M.sphere(0.3, 8).translate([-1.1, s * 0.6, 1.95])) for s in (-1, 1)]
    return union(b).scale([k, k, k]).rotate([0, 0, turn])


@solid
def hens_feeding():
    """Four hens and the rooster round a pan of feed."""
    m = [_patch(10.5, 7.6, 3)]
    h = FY_MUD - 0.02
    m.append(rev_z([(0, h), (2.3, h), (2.6, h + 0.7), (2.35, h + 0.7), (2.1, h + 0.35), (0, h + 0.45)], 36))
    for x, y, t, pk, c in ((-4.9, 0.6, -8, True, False), (4.3, 2.3, 205, True, False), (1.0, -5.2, 100, True, False), (-3.8, 4.6, 140, False, False), (6.2, -3.0, 215, False, True)):
        m.append(_hen(t, pk, c).translate([x, y, h]))
    return union(m)


@solid
def hens_scratching():
    """Four hens scratching about, one on a crate."""
    m = [_patch(10.0, 6.6, 8)]
    h = FY_MUD - 0.02
    m += [box([-7.2, -2.0, h], [-2.6, 2.0, h + 2.6]) - union([box([-9, -9, z - 0.09], [9, 9, z + 0.09]) - box([-7.05, -1.85, 0], [-2.75, 1.85, 9]) for z in (h + 0.95, h + 1.75)])]
    for x, y, t, pk, z in ((-4.9, 0.0, 25, False, 2.58), (0.8, 3.2, 170, True, 0.0), (2.4, -2.8, -35, False, 0.0), (6.6, 1.6, 100, True, 0.0)):
        m.append(_hen(t, pk).translate([x, y, h + z]))
    return union(m)


# ================================================================== the hogs
def _ell(x, y, z, rx, ry, rz, n=22):
    return M.sphere(1.0, n).scale([rx, ry, rz]).translate([x, y, z])


def _hog(turn=0.0, down=True):
    """A hog on z = 0 facing +x: arched back, heavy hams and shoulders, a sagging belly, hocks and trotters, jowls, a
    dished face with its snout disc, lop ears, a curled tail. Rooting, or with its head up."""
    zb = 3.9
    b = [M.hull(_ell(-4.6, 0, 5.7, 2.6, 2.35, 2.6) + _ell(-1.4, 0, 6.15, 2.6, 2.55, 2.75)), M.hull(_ell(-1.4, 0, 6.15, 2.6, 2.55, 2.75) + _ell(2.6, 0, 5.95, 2.4, 2.35, 2.6)),
         M.hull(_ell(2.6, 0, 5.95, 2.4, 2.35, 2.6) + _ell(4.9, 0, 5.6, 1.7, 1.75, 2.1)), M.hull(_ell(-2.4, 0, 4.5, 2.0, 1.9, 1.4) + _ell(2.0, 0, 4.4, 2.0, 1.8, 1.35))]
    b += [_ell(-4.9, s * 1.25, 5.1, 2.0, 1.45, 2.5) for s in (-1, 1)] + [_ell(3.7, s * 1.25, 4.9, 1.55, 1.3, 2.3) for s in (-1, 1)]
    b = [union(b) ^ box([-20, -20, zb], [20, 20, 40])]                           # a flat belly, bridged from leg to leg
    for x, s, bend in ((4.0, -1, 0.0), (3.2, 1, 0.0), (-5.6, -1, 0.55), (-4.7, 1, 0.55)):
        q = s * 1.5
        b.append(M.hull(M.cylinder(0.45, 1.05, 0.96, 12).translate([x + 0.15, q, -0.02]) + M.cylinder(0.1, 0.92, 0.92, 12).translate([x - bend * 0.4, q, 0.8])))
        b.append(M.hull(M.cylinder(0.1, 0.92, 0.92, 12).translate([x - bend * 0.4, q, 0.75]) + M.sphere(0.96, 12).translate([x - bend, q, 2.0])))
        b.append(M.hull(M.sphere(0.96, 12).translate([x - bend, q, 2.0]) + _ell(x + 0.35 * (bend > 0), q * 0.95, 3.9, 1.25, 1.05, 1.0, 16)))
    if down:                                                                     # rooting: the head hangs from the neck to the ground
        N, H, S, dz = (5.6, 5.1), (7.5, 3.7), (9.7, 1.0), -1.0
    else:                                                                        # head up, chin sloping back to the chest
        N, H, S, dz = (5.5, 5.9), (7.4, 6.4), (9.6, 6.0), 0.0
    b.append(M.hull(_ell(4.4, 0, 5.95, 1.5, 1.8, 1.85) + _ell(N[0] + 0.3, 0, N[1], 1.5, 1.65, 1.75)))
    b.append(M.hull(_ell(N[0] + 0.3, 0, N[1], 1.5, 1.65, 1.75) + _ell(H[0], 0, H[1], 1.25, 1.35, 1.35)))
    b.append(M.hull(_ell(H[0], 0, H[1], 1.15, 1.25, 1.2) + _ell(S[0] - 0.7, 0, S[1] + (0.75 if down else 0.0), 0.7, 0.78, 0.75)))
    d = np.array([S[0] - H[0], S[1] - H[1]])
    d = d / np.linalg.norm(d)
    ang = math.degrees(math.atan2(d[1], d[0]))
    b.append(M.cylinder(0.55, 0.8, 0.88, 18).rotate([0, 90 - ang, 0]).translate([S[0] - 0.75 * d[0], 0, S[1] - 0.6 * d[1] + (0.45 if down else 0.0)]))
    if down:
        b.append(M.cylinder(0.9, 0.95, 0.7, 14).translate([S[0] - 0.35, 0, -0.02]))
    else:
        b.append(M.hull(_ell(4.0, 0, 5.2, 0.9, 1.2, 0.9) + _ell(8.3, 0, 5.75, 0.7, 0.75, 0.6)))
    for s in (-1, 1):                                                            # ears: folded triangles off the poll
        e0 = (H[0] - 0.7, s * 0.95, H[1] + 0.95)
        b.append(M.hull(union([M.sphere(0.36, 8).translate([e0[0] - 0.45, e0[1], e0[2] + 0.1]), M.sphere(0.36, 8).translate([e0[0] + 0.35, e0[1] - s * 0.2, e0[2] + 0.25]), M.sphere(0.3, 8).translate([e0[0] + 0.3, e0[1] + s * 0.85, e0[2] + 0.35]), M.sphere(0.24, 8).translate([e0[0] + 1.35 + 0.25 * dz, e0[1] + s * 0.55, e0[2] + 0.1 + 0.2 * dz])])))
    b.append(chain([(-6.9, 0, 6.6, 0.42), (-7.6, 0.25, 7.2, 0.32), (-7.7, 0.75, 7.8, 0.3), (-7.2, 0.6, 8.4, 0.3), (-6.9, 0.1, 8.7, 0.26)], 10))
    m = union(b) ^ box([-20, -20, 0], [20, 20, 40])
    n = np.array([d[1], -d[0]])
    c = (S[0] - 0.75 * d[0], S[1] - 0.6 * d[1] + (0.45 if down else 0.0))
    m = m - union([M.sphere(0.2, 8).translate([c[0] + 0.62 * d[0], t * 0.3, c[1] + 0.62 * d[1]]) for t in (-1, 1)] + [M.sphere(0.16, 8).translate([H[0] + 0.55 + (0.2 if down else 0), t * 1.06, H[1] + (0.35 if not down else 0.15)]) for t in (-1, 1)])
    return m.rotate([0, 0, turn])


@solid
def hogs_standing():
    """Two hogs in the mud, one rooting and one looking up."""
    h = FY_MUD - 0.02
    return union([_patch(13.6, 10.0, 11), _hog(12).translate([-1.6, -4.2, h]), _hog(170, False).translate([1.6, 4.6, h])])


@solid
def sow_and_piglets():
    """A sow lying on her side with six piglets nursing."""
    h = FY_MUD - 0.02
    m = [_patch(12.6, 8.6, 15), ext_z(rrect(-7.5, -5.5, 10.0, 4.5, 2.0), 0, h + 0.01)]
    cl = box([-30, -30, h], [30, 30, 40])
    s = [chain([(-5.0, 2.0, h + 1.8, 2.5), (-1.5, 2.2, h + 1.9, 2.95), (3.0, 2.2, h + 1.8, 2.7), (5.2, 2.0, h + 1.5, 2.1)], 32),
         chain([(5.6, 1.9, h + 1.4, 1.95), (7.6, 1.5, h + 1.0, 1.45), (9.4, 1.1, h + 0.75, 0.95)], 24)]
    s += [chain([(x, y0, h + 1.0, 1.0), (x + dx, y0 - 2.6, h + 0.75, 0.75), (x + dx * 1.6, y0 - 4.6, h + 0.6, 0.62)], 16) for x, y0, dx in ((4.2, 0.6, 1.0), (-4.8, 0.6, -0.9))]
    s += [chain([(3.8, 0.8, h + 2.6, 0.9), (4.6, -1.6, h + 1.6, 0.62), (5.6, -3.0, h + 0.45, 0.58)], 14), chain([(-4.6, 0.8, h + 2.6, 1.0), (-5.8, -1.4, h + 1.6, 0.66), (-6.8, -2.8, h + 0.45, 0.58)], 14)]
    s += [M.hull(union([M.sphere(0.4, 10).translate([6.2, 1.6, h + 2.9]), M.sphere(0.26, 8).translate([7.4, 0.8, h + 2.75]), M.sphere(0.26, 8).translate([7.0, 2.4, h + 2.6])]))]
    s += [_ell(-4.9, 1.2, h + 2.0, 2.3, 2.5, 2.35), _ell(3.9, 1.4, h + 1.9, 1.7, 2.2, 2.3), M.cylinder(0.55, 0.8, 0.88, 18).rotate([0, 90, -22]).translate([9.7, 1.0, h + 0.8])]
    pig = union([chain([(-1.3, 0, 0.75, 0.75), (0.4, 0, 0.8, 0.82), (1.2, 0, 0.75, 0.62), (1.9, 0, 0.65, 0.4)], 14)] + [chain([(x, t * 0.4, 0.5, 0.35), (x - 0.2, t * 0.75, 0.2, 0.28)], 8) for x in (-0.9, 0.7) for t in (-1, 1)] + [M.sphere(0.24, 8).translate([1.1, t * 0.42, 1.35]) for t in (-1, 1)])
    rng = np.random.default_rng(2)
    for i, x in enumerate(np.linspace(-3.4, 3.2, 5)):
        s.append(pig.rotate([0, 0, 90 + rng.uniform(-14, 14)]).translate([x, -2.0 + rng.uniform(-0.2, 0.2), h]))
    s.append(pig.rotate([0, 0, 24]).translate([-0.6, -5.6, h]))
    return union(m + [union(s) ^ cl])


@solid
def hog_trough():
    """A V trough of two planks on end boards, divided by cross bars, corn slop in the bottom."""
    L = 11.0
    out = poly([(-1.6, 0), (1.6, 0), (3.4, 2.6), (3.4, 3.4), (-3.4, 3.4), (-3.4, 2.6)])
    inn = poly([(-0.7, 1.1), (0.7, 1.1), (2.6, 3.0), (2.6, 4), (-2.6, 4), (-2.6, 3.0)])
    m = [along_x(out, -L, L) - along_x(inn, -L + 1.2, L - 1.2)]
    m += [M.hull_points([(x + dx, y, z) for dx in (-0.6, 0.6) for y, z in ((-3.6, 0), (3.6, 0), (-3.9, 1.0), (3.9, 1.0), (-3.9, 3.9), (3.9, 3.9))]) for x in (-L + 0.2, L - 0.2)]
    m += [box([x - 0.45, -3.3, 2.5], [x + 0.45, 3.3, 3.4]) for x in (-6.6, -2.2, 2.2, 6.6)]
    rng = np.random.default_rng(4)
    m += [M.sphere(0.42, 6).translate([rng.uniform(-L + 1.6, L - 1.6), rng.uniform(-0.8, 0.8), 1.15]) for _ in range(46)]
    m += [bolt_z(x, s * 3.0, 3.38, 0.22, 0.2) for x in (-6.6, -2.2, 2.2, 6.6) for s in (-1, 1)]
    return union(m)


# ================================================================== the crop
@solid
def corn_shock():
    """A shock of corn: stalks leaned in to a twine tie, tassels and dry leaves breaking out over it."""
    rng = np.random.default_rng(6)
    zt, rt, rb = 14.6, 2.3, 6.4
    m = [M.hull(M.cylinder(0.1, rb - 0.5, rb - 0.5, 28) + M.cylinder(0.1, rt - 0.3, rt - 0.3, 28).translate([0, 0, zt])), M.hull(M.cylinder(0.1, rt - 0.3, rt - 0.3, 28).translate([0, 0, zt - 0.1]) + M.cylinder(0.1, rt + 1.2, rt + 1.2, 28).translate([0, 0, zt + 3.4]))]
    n = 34
    for i in range(n):
        a = 360.0 * i / n + rng.uniform(-3, 3)
        r0 = rb + rng.uniform(-0.55, 0.35)
        tw = rng.uniform(-14, 14)
        up = rng.uniform(3.4, 7.0)
        out = rng.uniform(0.35, 0.72)
        p0, p1 = polar(r0, a), polar(rt - 0.05, a + tw)
        p2 = polar(rt + up * out, a + tw * 1.3)
        m.append(M.hull(M.sphere(0.46, 7).translate([*p0, 0.2]) + M.sphere(0.4, 7).translate([*p1, zt])))
        m.append(M.hull(M.sphere(0.4, 7).translate([*p1, zt]) + M.sphere(0.32, 7).translate([*p2, zt + up])))
        q = polar(rt + up * out + 0.5, a + tw * 1.3)                             # tassel
        m.append(M.hull(M.sphere(0.34, 6).translate([*p2, zt + up]) + M.sphere(0.24, 6).translate([*q, zt + up + 1.3])))
    for i in range(64):                                                          # dry leaves: blades off the stalks, arching up and out, their tips drooping flat
        a = rng.uniform(0, 360)
        z = rng.uniform(1.5, zt - 0.6)
        r = rb + (rt - rb) * z / zt
        ln = rng.uniform(1.8, 3.4)
        d = rng.uniform(-16, 16)
        w = rng.uniform(0.6, 0.95)
        blade = M.hull_points([(-0.5, s * 0.3, -0.7) for s in (-1, 1)] + [(-0.5, s * 0.3, 0.3) for s in (-1, 1)] + [(ln * 0.42, s * w, ln * 0.55 + dz) for s in (-1, 1) for dz in (-0.22, 0.22)]) + \
            M.hull_points([(ln * 0.42, s * w, ln * 0.55 + dz) for s in (-1, 1) for dz in (-0.22, 0.22)] + [(ln * 0.8, s * 0.12, ln * 1.05 + dz) for s in (-1, 1) for dz in (-0.2, 0.2)])
        m.append(blade.rotate([0, 0, a + d]).translate([*polar(r + 0.1, a), z]))
    m.append(rev_z([(0, zt - 0.7), (rt + 0.1, zt - 0.7), (rt + 0.55, zt - 0.25), (rt + 0.55, zt + 0.25), (rt + 0.1, zt + 0.6), (0, zt + 0.6)], 40))
    for i in range(9):                                                           # ears of corn showing
        a = rng.uniform(0, 360)
        z = rng.uniform(3.5, 9.0)
        r = rb + (rt - rb) * z / zt + 0.2
        A, B = polar(r, a), polar(r - 0.35, a + 4)
        m.append(M.hull(M.sphere(0.6, 9).translate([*A, z]) + M.sphere(0.4, 8).translate([*B, z + 2.2])) + M.hull(M.sphere(0.6, 9).translate([*A, z]) + M.sphere(0.2, 6).translate([*polar(r - 1.0, a), z - 1.4])))
    return union(m) ^ box([-20, -20, 0], [20, 20, 40])


def _bale(rng, tidy=False):
    """A square bale, 36 in by 18 by 14, two strands of twine drawn into it, straw bristling at the ends."""
    l, w, h = 5.25, 2.6, 4.05
    m = M.hull(union([box([-l + 0.25, -w, 0.25], [l - 0.25, w, h - 0.25]), box([-l, -w + 0.25, 0.25], [l, w - 0.25, h - 0.25]), box([-l + 0.25, -w + 0.25, 0], [l - 0.25, w - 0.25, h])]))
    cut = [box([-l - 1, y - 0.16, h - 0.25], [l + 1, y + 0.16, h + 1]) for y in (-1.2, 1.2)] + [box([min(s * l, s * (l - 0.2)), y - 0.16, -1], [max(s * (l + 1), s * (l - 0.2)), y + 0.16, h + 1]) for s in (-1, 1) for y in (-1.2, 1.2)]
    for _ in range(34):                                                          # straw: short scores every way
        a, u, v = rng.uniform(-28, 28), rng.uniform(-l, l), rng.uniform(-w, w)
        L = rng.uniform(0.8, 2.0)
        cut.append(box([-L, -0.09, -0.12], [L, 0.09, 1]).rotate([0, 0, a]).translate([u, v, h]))
        s = 1 if rng.uniform() < 0.5 else -1
        cut.append(box([-L * 0.8, -0.12, -0.09], [L * 0.8, 1, 0.09]).rotate([0, a * 0.6, 0]).rotate([0, 0, 0 if s > 0 else 180]).translate([u, s * w, rng.uniform(0.6, h - 0.5)]))
    for _ in range(14):
        s = 1 if rng.uniform() < 0.5 else -1
        cut.append(box([-0.12, -0.7, -0.09], [1, 0.7, 0.09]).rotate([rng.uniform(-50, 50), 0, 0]).rotate([0, 0, 0 if s > 0 else 180]).translate([s * l, rng.uniform(-w, w), rng.uniform(0.6, h - 0.5)]))
    return m - union(cut)


@solid
def bale_stack():
    """Ten square bales stacked and tied across each other, stepped back like a stair."""
    rng = np.random.default_rng(9)
    m = []
    put = lambda x, y, k, t: m.append(_bale(rng).rotate([0, 0, t + rng.uniform(-1.2, 1.2)]).translate([x + rng.uniform(-0.12, 0.12), y, 4.02 * k]))
    for x in (-10.4, 0.0, 10.4):
        for y in (-2.6, 2.55):
            put(x, y, 0, 0)
    for x in (-7.6, -2.45, 2.7):
        put(x, 0.0, 1, 90)
    put(-5.0, 0.0, 2, 0)
    m.append(box([-15.0, -4.6, 0.3], [15.0, 4.6, 3.6]))
    m.append(box([-9.6, -4.4, 3.9], [4.8, 4.4, 4.3]))
    m.append(box([-9.0, -2.0, 7.9], [-1.0, 2.0, 8.3]))
    return union(m)


@solid
def round_bale():
    """A round bale, net wrapped, the hay wound in a spiral on its ends. Printed on its end; it lies on the flat its own
    weight has pressed."""
    R, W = 8.6, 14.0
    rng = np.random.default_rng(13)
    prof = [(0, 0), (R - 0.7, 0), (R - 0.15, 0.35), (R, 0.9), (R, W - 0.9), (R - 0.15, W - 0.35), (R - 0.7, W), (0, W)]
    m = rev_z(prof, 128)
    sp = stroke([polar(0.4 + 0.86 * t / 360.0, t) for t in np.arange(0, 360 * 7.6, 15)], 0.3)
    cut = [ext_z(sp, W - 0.3, W + 1), ext_z(sp, -1, 0.3)]
    cut += [rev_z([(R - 0.16, z - 0.12), (R + 1, z - 0.12), (R + 1, z + 0.12), (R - 0.16, z + 0.12)], 96) for z in np.arange(1.7, W - 1, 1.18)]
    for _ in range(90):
        a, z = rng.uniform(0, 360), rng.uniform(1.2, W - 1.2)
        cut.append(box([R - 0.14, -0.1, -0.5], [R + 1, 0.1, 0.5]).rotate([rng.uniform(-60, 60), 0, 0]).translate([0, 0, z]).rotate([0, 0, a]))
    for _ in range(26):
        a, r = rng.uniform(0, 360), rng.uniform(1.5, R - 1)
        cut.append(box([-0.6, -0.1, W - 0.22], [0.6, 0.1, W + 1]).rotate([0, 0, rng.uniform(0, 180)]).translate([*polar(r, a), 0]))
    return m - union(cut) - box([-20, -20, -1], [20, -R + 0.75, 40])


# ================================================================== the yard's gear
@solid
def feed_bunk():
    """A feed bunk for the cattle: plank sides braced on sawn legs over a sill, heaped with ground corn."""
    L, h = 18.0, FY_WOOD
    m = [ext_z(rrect(-L, -4.0, L, 4.0, 0.3), 0, 0.6)]
    xs = (-L + 1.1, -9.2, 0.0, 9.2, L - 1.1)
    m += [box([x - 0.8, -3.8, 0], [x + 0.8, 3.8, 2.6]) for x in xs]
    m += [box([x - 0.6, -3.0, 0], [x + 0.6, 3.0, 2.6]) for x in (-13.2, -4.6, 4.6, 13.2)]
    m.append(along_x(poly([(-3.0, 2.4), (3.0, 2.4), (4.4, 4.0), (4.4, h), (-4.4, h), (-4.4, 4.0)]), -L, L))
    m[-1] = m[-1] - union([box([-99, min(s * 4.2, s * 9), 5.4], [99, max(s * 4.2, s * 9), 5.6]) for s in (-1, 1)])
    for x in xs:
        for s in (-1, 1):
            m.append(M.hull_points([(x + dx, s * y, z) for dx in (-0.8, 0.8) for y, z in ((3.4, 0.0), (4.6, 0.0), (4.2, 3.2), (5.1, 3.6), (5.1, h - 0.3), (4.2, h - 0.3))]))
            m += [bolt_y(x, s * 5.1, z, s, 0.28) for z in (4.5, 6.0)]
    m += [M.hull_points([(s * x, y, z) for y in (-4.4, 4.4) for x, z in ((L - 0.4, 3.0), (L + 0.5, 3.9), (L + 0.5, h), (L - 0.4, h))]) for s in (-1, 1)]
    rng = np.random.default_rng(17)
    g = [M.hull_points([(x, y, h - 0.01) for x in (-L + 0.7, L - 0.7) for y in (-3.6, 3.6)] + [(x, y, h + 0.95) for x in (-L + 2.4, L - 2.4) for y in (-1.0, 1.0)])]
    for _ in range(300):
        x, y = rng.uniform(-L + 1.2, L - 1.2), rng.uniform(-3.2, 3.2)
        g.append(M.sphere(rng.uniform(0.24, 0.36), 6).translate([x, y, h + 0.95 * max(0.0, 1 - max(0.0, abs(y) - 1.0) / 2.6) * min(1.0, (L - 0.7 - abs(x)) / 1.7) - 0.05]))
    return union(m) + (union(g) ^ box([-L + 0.6, -3.8, h - 0.01], [L - 0.6, 3.8, h + 9]))


@solid
def hay_barrow():
    """A wooden barrow on two planks, its spoked wheel and shafts, raked legs, slatted sides, heaped with hay and a
    fork stuck in it."""
    h = FY_WOOD
    m = [box([-11.0, y - 1.7, 0], [11.0, y + 1.7, 0.8]) for y in (-2.0, 2.0)] + [box([-11.0, -2.0, 0], [11.0, 2.0, 0.5])]
    m += [box([x - 0.6, -4.4, 0], [x + 0.6, 4.4, 0.5]) for x in (-9.4, 0.0, 9.4)]
    r = 2.75                                                                     # the wheel
    zc = 0.7 + r - 0.2
    wh = [along_y(cs_union([circle((-8.0, zc), r, 48) - circle((-8.0, zc), r - 0.7, 48), circle((-8.0, zc), 0.95, 24)] + [bar(polar(0.5, a, (-8.0, zc)), polar(r - 0.3, a, (-8.0, zc)), 0.55) for a in range(45, 405, 60)] + [poly([(-9.9, 0.7), (-6.1, 0.7), (-6.3, 2.1), (-9.7, 2.1)])]), -0.8, 0.8)]
    hub = M.revolve(poly([(0, -2.8), (0.5, -2.8), (0.5, -1.2), (1.0, -0.7), (1.0, 0.7), (0.5, 1.2), (0.5, 2.8), (0, 2.8)]), 32).rotate([90, 0, 0]).translate([-8.0, 0, zc])
    m += wh + [hub]
    zs = zc + 0.3                                                                # the shafts, level to the legs, then up to the grips
    for s in (-1, 1):
        sy = lambda x: s * (2.2 + (x + 8.6) * 0.1)
        m.append(M.hull_points([(x, sy(x) + dy, zs + dz) for x in (-8.7, 5.0) for dy in (-0.5, 0.5) for dz in (-0.65, 0.65)]))
        m.append(chain([(4.8, sy(4.8), zs, 0.62), (6.4, sy(6.4), zs + 0.5, 0.55), (8.8, sy(8.8), zs + 1.7, 0.52)], 12))
        m.append(M.hull_points([(x, sy(x) + dy, z) for dy in (-0.7, 0.7) for x, z in ((2.4, 0.7), (4.8, 0.7), (3.0, zs), (8.2, zs + 1.4), (4.6, zs))]) - M.hull_points([(x, sy(x) + dy, z) for dy in (-9, 9) for x, z in ((4.0, 1.9), (4.1, 2.6), (4.8, 2.75))]))
    m.append(box([2.8, -3.2, 1.6], [3.5, 3.2, 2.4]))
    zf = zs + 0.6
    tub = poly([(-5.4, 0), (3.6, 0), (4.6, h - zf + 0.01), (-6.6, h - zf + 0.01)])
    m.append(along_y(tub, -3.2, 3.2).translate([0, 0, zf]))
    m.append(M.hull_points([(x, y, z) for y in (-3.2, 3.2) for x, z in ((-5.4, zf + 0.1), (3.6, zf + 0.1), (-5.0, zf - 0.6), (3.2, zf - 0.6))]))
    m += [box([x - 0.35, min(s * 3.1, s * 3.55), zf + 0.1], [x + 0.35, max(s * 3.1, s * 3.55), h]) for s in (-1, 1) for x in (-4.6, -1.0, 2.8)]
    rng = np.random.default_rng(23)
    g = []
    top = M.hull_points([(x, y, h - 0.01) for x, y in ((-6.6, -3.2), (4.6, -3.2), (-6.6, 3.2), (4.6, 3.2))] + [(x, y, h + 2.2) for x, y in ((-3.6, -1.6), (1.8, -1.4), (-3.2, 1.5), (1.4, 1.6))] + [(-0.8, 0, h + 3.0)])
    g.append(top)
    for _ in range(110):
        x, y = rng.uniform(-5.8, 3.9), rng.uniform(-2.8, 2.8)
        z = h + 2.6 * max(0.0, 1 - (abs(x + 1.0) / 6.2) ** 2.2) * max(0.05, 1 - (abs(y) / 3.4) ** 2.4)
        d = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.1, 0.5)])
        d = d / np.linalg.norm(d) * rng.uniform(0.7, 1.2)
        x, y = min(max(x, -5.2), 3.4), min(max(y, -2.3), 2.3)
        g.append(M.hull(M.sphere(0.3, 6).translate([x, y, z - 0.25]) + M.sphere(0.22, 6).translate([x + d[0], y + d[1], z + abs(d[2])])))
    g.append(chain([(-1.6, 0.3, h + 1.6, 0.5), (-5.0, 0.9, h + 10.6, 0.45)], 12))
    hay = union(g) ^ box([-7.4, -4.2, h - 0.01], [5.4, 4.2, h + 30])
    return union(m) + hay


@solid
def milk_cooler():
    """The milk house's cooling tank: insulated plank sides with strap iron, one lid shut, the other half open with
    four cans standing in the water, the tap and overflow."""
    X, Y, H = 12.6, 6.6, FY_HIVE
    m = [box([-X, -Y, 0], [X, Y, H]) - box([-0.4, -Y + 1.3, 4.6], [X - 1.3, Y - 1.3, H + 1]), box([-X - 0.35, -Y - 0.35, 0], [X + 0.35, Y + 0.35, 1.1])]
    m[0] = m[0] - union([box([-99, -99, z - 0.1], [99, 99, z + 0.1]) - box([-X + 0.18, -Y + 0.18, 0], [X - 0.18, Y - 0.18, 99]) for z in (2.7, 4.3, 5.9)])
    m += [box([x - 0.5, -Y - 0.3, 1.0], [x + 0.5, Y + 0.3, H - 0.4]) for x in (-X + 1.4, 0.0, X - 1.4)]
    m += [bolt_y(x, s * (Y + 0.3), z, s, 0.26) for x in (-X + 1.4, 0.0, X - 1.4) for s in (-1, 1) for z in (2.0, 3.5, 5.1, 6.7)]
    m.append(boss_y(5.6, -Y, 2.6, 0.6, -1.5, 18))
    m += [box([5.2, -Y - 1.3, 2.9], [6.0, -Y - 0.8, 4.0]), box([4.7, -Y - 1.3, 3.7], [6.5, -Y - 0.8, 4.2])]
    top = [M.hull(union([box([-X, -Y, H - 0.01], [-0.4, Y, H]), box([-X - 0.35, -Y - 0.35, H + 0.35], [-0.2, Y + 0.35, H + 1.1])])), box([-7.4, -Y + 0.5, H + 1.0], [-5.4, -Y + 1.0, H + 1.7])]
    top += [box([-7.7, -Y + 0.5, H + 1.0], [-7.1, -Y + 1.0, H + 1.9]), box([-5.7, -Y + 0.5, H + 1.0], [-5.1, -Y + 1.0, H + 1.9])]
    top += [box([x - 0.9, Y - 2.2, H + 1.0], [x + 0.9, Y - 0.2, H + 1.4]) for x in (-10.4, -2.4)]
    top.append(ext_z(CS.square((X + 0.4, 2 * Y)).translate((-0.4, -Y)) - CS.square((X - 0.9, 2 * Y - 2.6)).translate((-0.4, -Y + 1.3)), H - 0.01, H + 0.4))
    top.append(M.hull_points([(x, y, z) for x in (0.0, X) for y, z in ((Y - 1.2, H), (Y, H), (Y + 0.5, H + 11.0), (Y - 0.4, H + 11.0))]))                 # the open lid, leaned back on its hinges
    top += [M.hull_points([(x + dx, y, z) for dx in (-0.6, 0.6) for y, z in ((Y - 1.3, H), (Y - 1.5, H + 0.6), (Y - 0.7, H + 10.0), (Y - 0.4, H + 10.0))]) for x in (2.2, X - 2.2)]
    cans = []
    for x in (3.2, 8.4):
        for y in (-2.7, 2.0):
            r = 2.15
            cans.append(rev_z([(0, 4.5), (r, 4.5), (r, H), (0, H)], 40).translate([x, y, 0]))
            top.append(rev_z([(0, H - 0.01), (r, H - 0.01), (r, H + 0.7), (1.35, H + 1.7), (1.25, H + 2.2), (1.25, H + 2.4), (1.75, H + 2.9), (1.75, H + 3.4), (1.4, H + 3.7), (0, H + 3.8)], 40).translate([x, y, 0]))
            top += [M.hull_points([(x + s * dx, y + dy, z) for dy in (-0.4, 0.4) for dx, z in ((1.2, H + 0.7), (2.2, H + 0.5), (2.35, H + 1.6), (1.9, H + 2.0), (1.2, H + 1.9))]) for s in (-1, 1)]
            top.append(M.hull_points([(x + dx, y + dy, H + 3.7) for dx in (-0.8, 0.8) for dy in (-0.25, 0.25)] + [(x + dx, y + dy, H + 4.3) for dx in (-0.6, 0.6) for dy in (-0.25, 0.25)]))
    return union(m + cans) + union(top)


@solid
def harrow():
    """Two sections of spike-tooth harrow on their drawbar, lying teeth up: the bent frames, a spike and its nut at every
    crossing, the hitch ring."""
    m = []
    for sx in (-1, 1):
        xs = [sx * (1.6 + 2.9 * i) for i in range(5)]
        for i, x in enumerate(xs):                                               # zigzag tooth bars
            pts = [(x + (0.75 if j % 2 else -0.75), -7.0 + 3.5 * j) for j in range(5)]
            m += [ext_z(bar(a, b, 1.0), 0, 1.0) for a, b in zip(pts, pts[1:])] + [ext_z(circle(p, 0.75, 14), 0, 1.0) for p in pts]
            for j, (px, py) in enumerate(pts):
                m += [M.cylinder(0.5, 0.75, 0.75, 6).translate([px, py, 0.98]), sq([(0, 1.4), (0.5, 1.4), (0.42, 3.0), (0.16, 4.4), (0, 4.4)]).translate([px, py, 0])]
        for y in (-5.2, 0.0, 5.2):
            a, b = sorted((xs[0] - sx * 0.9, xs[-1] + sx * 0.9))
            m.append(box([a, y - 0.45, 0], [b, y + 0.45, 0.7]))
        m += [ext_z(bar((sx * 4.4, -7.0), (sx * 4.4, -10.0), 0.9), 0, 0.8), ext_z(bar((sx * 10.4, -7.0), (sx * 10.4, -10.0), 0.9), 0, 0.8)]
    m.append(box([-14.2, -11.0, 0], [14.2, -9.6, 1.4]))
    m += [ext_z(bar((s * 9.0, -10.6), (0, -14.6), 0.9), 0, 0.9) for s in (-1, 1)] + [ext_z(circle((0, -15.2), 1.5, 28) - circle((0, -15.2), 0.75, 20), 0, 1.1)]
    m += [bolt_z(x, -10.3, 1.4, 0.35, 0.35) for x in (-10.4, -4.4, 0.0, 4.4, 10.4)]
    return union(m)


def _rail_fence(s, pts, seed=1):
    """A stand-in split-rail fence for the renders."""
    rng = np.random.default_rng(seed)
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, int(round(math.hypot(x1 - x0, y1 - y0) / 24.0)))
        q = [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n + 1)]
        out += [M.cylinder(14.0 + rng.uniform(-0.6, 0.6), 1.0, 0.9, 8).translate([x, y, 0]) for x, y in q]
        out += [rod((*a, z + rng.uniform(-0.3, 0.3)), (*b, z + rng.uniform(-0.3, 0.3)), 0.62, 7) for a, b in zip(q, q[1:]) for z in (4.4, 8.2, 12.0)]
    F._put(s, "rails", union(out))


def scene_farmyard():
    """The barnyard: the windmill at the back, the hens and the hogs, the crop shocked and baled."""
    s = {}
    rng = np.random.default_rng(31)
    a = np.linspace(0, 2 * math.pi, 90, endpoint=False)
    r = 1 + 0.03 * np.sin(5 * a + 1) + 0.02 * np.sin(11 * a) + rng.uniform(-0.008, 0.008, 90)
    F._put(s, "dirt", ext_z(poly([(97 * q * np.sign(math.cos(t)) * abs(math.cos(t)) ** 0.55, 60 * q * np.sign(math.sin(t)) * abs(math.sin(t)) ** 0.55) for q, t in zip(r, a)]), -0.5, 0.3))
    _rail_fence(s, [(-94, -20), (-94, 60), (94, 60), (94, -20)])
    P = 0.3
    put = lambda m, c, ch, x, y, rz=0.0, z=P, **k: show_at(s, m, c, ch, x, y, z, rz, **k)
    wx, wy = -58.0, 32.0
    put(windmill_tower(), "Caramel", None, wx, wy)
    put(windmill_wheel(), "Silver", None, wx, wy - WM_Y - 3.0, 180, P + WM_AX, stand=True)
    put(windmill_tail(), "Red", None, wx - 0.6, wy + 0.5, 90, P + 90.2, stand=True)
    put(stock_trough(), "Caramel", None, wx + 4, wy - 26)
    put(hen_house(), "Red", None, 58, 32)
    put(hen_roof(), "Silver", None, 58, 32, 0, P + CO_H + CO_X - (CO_X + 0.05 + 1.3) + 0.05)
    put(hen_run(), "Caramel", None, 24, 40)
    put(hens_scratching(), "Dark Brown", (FY_MUD, "White"), 24, 40)
    put(hens_feeding(), "Dark Brown", (FY_MUD, "White"), 37, 13, 20)
    put(bale_stack(), "Gold", None, 7, 5, 4)
    rb = round_bale()
    put(rb, "Gold", None, -78, -12, 62, P + 7.85, stand=True)
    put(rb, "Gold", None, -72, -34, 108, P + 7.85, stand=True)
    cs = corn_shock()
    for x, y, t in ((-22, 14, 0), (-4, 20, 130), (-14, -4, 240)):
        put(cs, "Gold", None, x, y, t)
    h = hive_pair()
    put(h, "White", (FY_HIVE, "Silver"), -46, -38, -8)
    put(h, "White", (FY_HIVE, "Silver"), -20, -43, 5)
    put(skep_bench(), "Caramel", (FY_WOOD, "Gold"), -40, -20, 6)
    put(hand_pump(), "Caramel", (FY_PUMP, "Mistletoe Green"), 80, -2, -20)
    put(feed_bunk(), "Caramel", (FY_WOOD, "Gold"), 14, -18, -4)
    put(hay_barrow(), "Caramel", (FY_WOOD, "Gold"), 46, -8, 200)
    put(hogs_standing(), "Dark Brown", (FY_MUD, "Sakura Pink"), 62, -30, 0)
    put(sow_and_piglets(), "Dark Brown", (FY_MUD, "Sakura Pink"), 36, -40, 0)
    put(hog_trough(), "Caramel", None, 68, -48, -6)
    put(milk_cooler(), "White", (FY_HIVE, "Silver"), -16, 44, 0)
    put(harrow(), "Copper Brown Metallic", None, 4, -42, 12)
    return s


STANDINS = {"dirt": ["#8A6F50", 0.95, 0.0], "rails": ["#8B8377", 0.9, 0.0]}
SCENES = {"farmyard": scene_farmyard}
