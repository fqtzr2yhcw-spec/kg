"""Scenery packs, second batch, part b, continued (SCENERY_BATCH2.md): the blacksmith's shop and wagon yard. Made for the
0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.scenes2b."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads7 import blocked_y, smooth
from .flatloads7c import bar
from .flatloads8 import chain, stroke
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect
from .scenes2 import show_at
from .scenes2b import R, _wheel, planks
from .storefront import text_cs

S2 = math.sqrt(2.0)

HEARTH_Z = 8.8               # forge: brick below, the iron hood and the coals above
FRAME_Z = 6.0                # bellows: timber frame below, leather above; grindstone: frame below, stone above
IRON_Z = 5.6                 # anvils and coal bin: wood below, black above
BENCH_Z = 8.0                # benches: wood below, iron above
CRIB_Z = 3.0                 # running gear and wheel rack: timber below, red above
BOARD_Z = 1.2                # tool board and sign, on their backs: wood below, black above; tiring platform: stone below


def _brick_cs(u0, u1, z0, z1, course=0.9, length=2.6, w=0.24):
    """The joints of a brick face in running bond, as a section (u, z)."""
    j = []
    for r in range(int((z1 - z0) / course + 0.5) + 1):
        z = z0 + r * course
        j.append(R(u0, z - w / 2, u1, z + w / 2))
        j += [R(u - w / 2, z, u + w / 2, z + course) for u in np.arange(u0 + (length / 2 if r % 2 else length), u1 - 0.3, length)]
    return cs_union(j) ^ R(u0, z0, u1, z1)


def _rocks(n, x0, x1, y0, y1, z, r, seed, top=None):
    """Lumps of coal heaped over a rectangle: faceted, each bedded in the heap."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y, q = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0.7, 1.25) * r
        zt = z if top is None else top(x, y)
        out.append(M.sphere(q, 6).rotate([rng.uniform(0, 90) for _ in range(3)]).translate([x, y, zt]))
    return union(out)


@solid
def forge():
    """The brick forge: the hearth with its arched ash pit and stone edge, coals banked round the fire, a poker and tongs
    on the ledge, and the riveted iron hood gathering into its stovepipe."""
    X, Y, C = 8.6, 5.6, HEARTH_Z
    m = [box([-X, -Y, 0], [X, Y, C - 0.9]), box([-X - 0.35, -Y - 0.35, 0], [X + 0.35, Y + 0.35, 0.9])]
    m.append(M.hull(union([box([-X, -Y, C - 1.25], [X, Y, C - 1.2]), box([-X - 0.4, -Y - 0.4, C - 0.8], [X + 0.4, Y + 0.4, C])])))
    cut = [along_y(_brick_cs(-X, X, 0.95, C - 1.3), *q) for q in ((-Y - 0.3, -Y + 0.25), (Y - 0.25, Y + 0.3))]
    cut += [along_x(_brick_cs(-Y, Y, 0.95, C - 1.3), *q) for q in ((-X - 0.3, -X + 0.25), (X - 0.25, X + 0.3))]
    late = []
    arch = lambda w, r=0.0: poly([(-w - r, 0.9 - r)] + [(-w - r, 3.6)] + [((w + r) * math.cos(t), 3.6 + (w + r) * math.sin(t)) for t in np.linspace(math.pi, 0, 25)] + [(w + r, 0.9 - r)])
    for cx, w in ((-2.6, 2.0), (4.9, 1.5)):                                      # ash pit and wood store, each under a ring of bricks
        ring = (arch(w, 0.95) - arch(w)) ^ R(-9, 0.9, 9, 9)
        for t in np.linspace(0, 180, 10):
            ring = ring - bar((0, 3.6), polar(9, t, (0, 3.6)), 0.22)
        ring = ring - cs_union([R(-9, z - 0.11, 9, z + 0.11) for z in (1.85, 2.75)])
        cut.append(along_y((arch(w, 1.12) ^ R(-9, 0.9, 9, 9)).translate((cx, 0)), -Y - 0.3, -Y + 0.25))
        late.append(along_y(ring.translate((cx, 0)), -Y - 0.12, -Y + 0.3))
        cut.append(along_y(arch(w).translate((cx, 0)), -Y - 1, -Y + 3.4))
    cut.append(ext_z(cs_union([R(-X - 1, y - 0.1, X + 1, y + 0.1) for y in (-2.9, 0.0, 2.9)] + [R(x - 0.1, -Y - 1, x + 0.1, Y + 1) for x in (-6.0, -2.0, 2.0, 6.0)]), C - 0.25, C + 1) - box([-7, -3.4, 0], [7, 9, 99]))
    top = lambda x, y: C + 1.5 * math.exp(-((x + 0.5) ** 2 / 14.0 + (y + 0.2) ** 2 / 5.0)) - 0.15
    m2 = [_rocks(150, -5.4, 4.4, -2.6, 2.4, C, 0.62, 4, top), M.hull(union([box([-5.6, -2.8, C - 0.02], [4.6, 2.6, C + 0.1]), box([-2, -0.9, C], [1, 0.9, C + 1.0])]))]
    # hood: up the back, out over the fire at 45 degrees, in to the pipe
    yb = Y - 0.2
    side = poly([(yb, C - 0.02), (yb, 21.4), (-3.4, 21.4), (-3.4, 20.2), (4.0, 12.8), (4.0, C - 0.02)])
    m2.append(along_x(side, -6.4, 6.4))
    m2.append(M.hull(union([box([-6.7, -3.7, 20.3], [6.7, yb + 0.0, 20.35]), box([-6.4, -3.4, 20.0], [6.4, yb, 20.05]), box([-6.7, -3.7, 21.2], [6.7, yb, 21.25])])))
    m2.append(M.hull(union([box([-6.4, -3.4, 21.2], [6.4, yb, 21.25]), M.cylinder(0.1, 1.9, 1.9, 40).translate([0, 2.4, 27.0])])))
    m2.append(rev_z([(0, 26.9), (1.9, 26.9), (1.9, 27.3), (2.25, 27.65), (2.25, 28.1), (1.9, 28.45), (1.9, 34.6), (2.2, 34.9), (2.2, 35.3), (1.5, 35.3), (1.5, 34.2), (0, 34.2)], 48).translate([0, 2.4, 0]))
    cut2 = [along_x(poly([(3.6, C + 0.9), (3.6, 12.9), (-2.4, 18.9), (-2.4, 19.6), (4.6, 12.8), (4.6, C + 0.9)]), -5.6, 5.6)]                    # the throat
    m2 += [bolt_y(x, -3.68, 20.8, -1, 0.24) for x in np.arange(-6.0, 6.1, 1.5)] + [bolt_x(s * 6.68, y, 20.8, s, 0.24) for s in (-1, 1) for y in np.arange(-3.0, 5.0, 1.5)]
    m2 += [bolt_x(s * 6.4, y, z, s, 0.24) for s in (-1, 1) for y, z in ((4.7, 10.4), (4.7, 12.4), (4.7, 14.4), (4.7, 16.4), (4.7, 18.4))]
    tool = cs_union([stroke([(5.6, -5.0), (6.8, 3.4)], 0.6), circle((5.55, -5.1), 0.55, 16), stroke([(7.7, -4.6), (7.5, 1.0), (7.9, 2.2), (7.5, 3.6)], 0.55), stroke([(7.1, -4.7), (7.8, 1.0), (7.3, 2.2), (7.6, 3.6)], 0.55)])
    m2.append(ext_z(tool, C - 0.02, C + 0.6))
    return (union(m) - union(cut)) + union(late) + (union(m2) - union(cut2))


@solid
def bellows():
    """The great bellows on its timber frame: pear-shaped boards, the pleated leather nailed round them, the weight on
    top, the rocker pole on its post and the pull chain."""
    Z = FRAME_Z
    pear = CS.batch_hull([circle((3.2, 0), 5.0, 72), circle((-7.0, 0), 1.35, 24)])
    lay = lambda d, z0, z1: ext_z(pear.offset(d, JoinType.Round, circular_segments=48) if d else pear, z0, z1)
    m = [box([-9.0, s * 3.4 - 0.75, 0], [15.2, s * 3.4 + 0.75, 1.3]) for s in (-1, 1)]
    for x, h in ((-6.6, 2.6), (-1.6, 4.2), (3.6, 4.6), (7.4, 4.2)):              # trestles: a plank on edge with a notch cut in its foot
        m.append(along_x(poly([(-4.4, 0), (4.4, 0), (4.4, 1.3), (h * 0.86, Z), (-h * 0.86, Z), (-4.4, 1.3)]) - poly([(-2.2, 1.3), (2.2, 1.3), (0.9, 3.4), (-0.9, 3.4)]), x - 0.7, x + 0.7))
    m += [box([x - 0.7, -4.1, 0], [x + 0.7, 4.1, 1.3]) for x in (11.0, 14.4)]
    m.append(lay(0.15, Z - 0.02, Z + 0.9))
    z, n, f = Z + 0.9, 5, 0.9
    for k in range(n):                                                           # the leather, fold on fold
        a, b, c = (pear.offset(d, JoinType.Round, circular_segments=48) for d in (-0.45, 0.05, -0.45))
        zk = z + f * k
        m.append(M.hull(ext_z(a, zk - 0.02, zk) + ext_z(b, zk + 0.42, zk + 0.5)) + M.hull(ext_z(b, zk + 0.42, zk + 0.5) + ext_z(c, zk + f - 0.02, zk + f)))
    zt = z + n * f
    m.append(M.hull(lay(-0.45, zt - 0.02, zt) + lay(0.15, zt + 0.45, zt + 0.9)))
    pts = pear.offset(-0.3, JoinType.Round, circular_segments=48).to_polygons()[0]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T))]
    P2 = np.vstack([pts, pts[:1]])
    m += [bolt_z(np.interp(q, d, P2[:, 0]), np.interp(q, d, P2[:, 1]), zt + 0.88, 0.22, 0.25) for q in np.arange(0, d[-1] - 0.6, 1.25)]              # nail heads
    cut = [box([-20, y - 0.1, zt + 0.65], [20, y + 0.1, zt + 3]) for y in (-2.6, 0.0, 2.6)]
    late = [M.hull(union([box([-10.6, -0.75, 5.3], [-6.8, 0.75, 7.2]), box([-7.6, -1.2, 5.0], [-6.8, 1.2, 8.6])])), box([-10.6, -0.7, 0.0], [-9.2, 0.7, 5.6]), box([-10.6, -1.6, 0], [-9.0, 1.6, 0.9])]                 # nozzle on its rest
    late += [box([5.2, -1.5, zt + 0.8], [7.4, 1.5, zt + 1.7]) + box([5.4, -1.2, zt + 1.6], [7.2, 1.2, zt + 2.3])]                                 # a weight
    late.append(box([1.2, -0.8, zt + 0.8], [2.8, 0.8, zt + 2.6]))
    zb = zt + 2.5
    late.append(along_y(poly([(0.4, zb), (15.2, zb), (15.2, zb + 0.7), (11.0, zb + 1.2), (0.4, zb + 0.8)]), -0.5, 0.5))                             # the rocker pole
    late += [along_y(poly([(9.7, 1.2), (12.3, 1.2), (11.7, 4.0), (11.7, zb + 2.0), (10.3, zb + 2.0), (10.3, 4.0)]), *q) for q in ((-1.35, -0.45), (0.45, 1.35))]
    late += [box([10.3, -1.35, 0], [11.7, 1.35, zb + 0.05]), cyl_y(-1.75, 1.75, 11.0, zb + 0.75, 0.42, 16)]
    links = [box([-0.5, -0.25, 0], [0.5, 0.25, 0.75]).rotate([0, 0, 90 * (k % 2)]).translate([14.4, 0, 1.2 + 0.65 * k]) for k in range(int((zb - 1.0) / 0.65) + 1)]
    late += links + [box([13.95, -0.45, 0.0], [14.85, 0.45, zb + 0.1]) ^ (union([M.cylinder(99, 0.42, 0.42, 12).translate([14.4, 0, 0])])), M.cylinder(0.5, 0.9, 0.6, 16).translate([14.4, 0, 1.25])]
    return union(m) - union(cut) + union(late)


def _anvil(z):
    """A London-pattern anvil standing at height z: feet, waist, face with its hardy hole, step and horn."""
    b = lambda x0, x1, y, z0, z1: box([x0, -y, z0], [x1, y, z1])
    m = [M.hull(b(-2.1, 2.1, 1.35, 0, 0.45) + b(-1.2, 1.2, 0.85, 1.1, 1.2)), b(-1.2, 1.2, 0.8, 1.1, 1.6), M.hull(b(-1.2, 1.2, 0.8, 1.3, 1.35) + b(-2.7, 2.2, 0.95, 2.75, 2.8)), b(-2.7, 1.7, 0.95, 2.7, 3.5), b(1.6, 2.4, 0.85, 2.7, 3.2)]
    m.append(M.hull(union([b(1.0, 1.1, 0.7, 0.5, 2.8), b(2.3, 2.4, 0.8, 2.1, 3.2), M.sphere(0.32, 12).translate([4.3, 0, 3.15])])))
    return (union(m) - box([-2.2, -0.25, 3.0], [-1.7, 0.25, 9])).translate([0, 0, z])


def _shoe_cs(c, r=1.15, w=0.5, a=0.0):
    """A horseshoe seen flat, its heels pointing down before it is turned by a."""
    t = np.radians(np.linspace(-52, 232, 23))
    pts = [(r * 0.92 * math.cos(q), r * 1.08 * math.sin(q)) for q in t]
    return stroke(pts, w).rotate(a).translate(tuple(c))


@solid
def anvil_stump():
    """An anvil spiked to an iron-bound stump, a hammer resting on its face and a horseshoe hung on the band."""
    z = IRON_Z
    rng = np.random.default_rng(2)
    th = np.linspace(0, 2 * math.pi, 60, endpoint=False)
    edge = lambda f: poly([((3.15 + f + 0.16 * math.sin(7 * t) + 0.1 * math.sin(13 * t + 1)) * math.cos(t), (3.0 + f + 0.16 * math.sin(7 * t)) * math.sin(t)) for t in th])
    m = [M.hull(ext_z(edge(0.35), 0, 0.2) + ext_z(edge(0.0), 1.2, 1.3)), ext_z(edge(0), 1.2, z), ext_z(circle((0, 0), 3.42, 60), 3.6, 4.4)]
    m += [bolt_x(3.4, 0, 4.0, 1, 0.3).rotate([0, 0, a]) for a in (20, 200)]
    cut = [box([2.95 + rng.uniform(0, 0.12), -0.09, z0], [5, 0.09, z1]).rotate([0, 0, a]) for a in range(0, 360, 18) for z0, z1 in ((1.3, 3.6), (4.4, z - 0.1))]
    late = [_anvil(z - 0.02), ext_z(stroke([(-1.9, 1.9), (0.9, 2.1)], 0.5), z - 0.02, z + 0.5), ext_z(R(0.6, 1.4, 1.5, 2.75), z - 0.02, z + 0.9)]
    late += [ext_z(_shoe_cs((0.4, -2.05), 0.75, 0.42, 200), z - 0.02, z + 0.45)]
    return union(m) - union(cut) + union(late)


@solid
def anvil_crib():
    """A second anvil on a crib of bolted timbers, a cone mandrel for hoops standing at its end."""
    z = IRON_Z
    m = [box([-3.4, -2.6, 0], [6.6, 2.6, z])]
    cut = []
    for k in range(4):                                                           # timbers laid crosswise, course on course
        a, b = z * k / 4, z * (k + 1) / 4
        for s in (-1, 1):
            if k < 3:
                cut.append(box([-9, min(s * 2.4, s * 9), b - 0.12], [9, max(s * 2.4, s * 9), b + 0.12]))
            if k % 2:
                cut += [box([x - 0.1, min(s * 2.35, s * 9), a], [x + 0.1, max(s * 2.35, s * 9), b]) for x in (-1.7, 0.0, 1.7, 3.4, 5.0)]
        for e, s in ((-3.4, -1), (6.6, 1)):
            if k < 3:
                cut.append(box([min(e - s * 0.2, e + s), -9, b - 0.12], [max(e - s * 0.2, e + s), 9, b + 0.12]))
            if k % 2 == 0:
                cut += [box([min(e - s * 0.22, e + s), y - 0.1, a], [max(e - s * 0.22, e + s), y + 0.1, b]) for y in (-0.9, 0.9)]
    m += [bolt_y(x, s * 2.6, z * 0.375, s, 0.32) for x in (-2.6, 5.9) for s in (-1, 1)]
    cone = rev_z([(0, z - 0.02), (1.6, z - 0.02), (1.6, z + 0.4), (1.35, z + 0.6), (0.35, z + 7.4), (0, z + 7.6)], 32)
    late = [_anvil(z - 0.02).translate([-0.4, 0, 0]), cone.translate([5.0, 0, 0]), rev_z([(1.0, z + 2.6), (1.4, z + 2.9), (1.4, z + 3.3), (0.6, z + 3.3)], 32).translate([5.0, 0, 0])]
    return union(m) - union(cut) + union(late)


@solid
def slack_tub():
    """The slack tub: a sawn-down barrel with its hoops, two rope handles, and tongs left cooling over the rim."""
    m = [rev_z([(0, 0), (3.2, 0), (3.38, 2.6), (3.4, 4.2), (3.3, 6.4), (2.65, 6.4), (2.65, 5.0), (0, 5.0)], 72)]
    cut = [box([3.12 if z0 > 1 else 3.05, -0.1, z0], [9, 0.1, z1]).rotate([0, 0, 15 * k]) for k in range(24) for z0, z1 in ((-1, 0.8), (1.6, 4.3), (5.1, 9))]
    late = [rev_z([(0.0 + 2.8, z0), (r0, z0), (r1, z1), (2.8, z1)], 72) for z0, z1, r0, r1 in ((0.8, 1.6, 3.3, 3.42), (4.3, 5.1, 3.6, 3.56))]
    ear = lambda s: along_y(cs_union([circle((s * 3.6, 5.6), 0.75, 20), poly([(s * 3.1, 4.4), (s * 4.3, 5.4), (s * 3.1, 5.9)])]) - circle((s * 3.72, 5.75), 0.3, 12), -0.4, 0.4)
    body = union(m) - union(cut) + union([q - M.cylinder(9, 2.6, 2.6, 40) for q in late])
    return body + union([ear(-1) - M.cylinder(9, 2.8, 2.8, 40), ear(1) - M.cylinder(9, 2.8, 2.8, 40)])


@solid
def tub_water():
    """The water in the slack tub: a rippled disc that drops into it."""
    return M.cylinder(0.8, 2.48, 2.48, 64) + union([rev_z([(r - 0.25, 0.75), (r + 0.25, 0.75), (r + 0.1, 1.0), (r - 0.1, 1.0)], 48) for r in (0.7, 1.6)])


def _tongs_cs(x, y, l, open_=0.55, w=0.46):
    """Tongs hanging jaws up: two reins that cross at the rivet."""
    r = y + l * 0.68
    c = [stroke([(x - s * open_, y), (x - s * 0.42, y + l * 0.4), (x, r), (x + s * 0.5, r + l * 0.12), (x + s * 0.18, y + l)], w) for s in (-1, 1)]
    return cs_union(c + [circle((x, r), 0.5, 16)])


def _hammer_cs(x, y, l, head=(1.7, 0.95)):
    return cs_union([stroke([(x, y), (x, y + l)], 0.5), poly([(x - head[0] / 2, y + l - head[1]), (x + head[0] * 0.3, y + l - head[1]), (x + head[0] * 0.62, y + l - head[1] / 2), (x + head[0] * 0.3, y + l), (x - head[0] / 2, y + l)])])


@solid
def tool_board():
    """The tool board, lying on its back: planks on two posts with feet, a rail of horseshoes in three sizes, tongs,
    hammers, a rasp, shears and a coil of chain, and a shelf of swages along the bottom."""
    Z, W = BOARD_Z, 11.4
    m = [ext_z(R(-W, 3.6, W, 20.2), 0, Z), ext_z(R(-W + 0.8, 0, -W + 2.4, 21.0), 0, Z), ext_z(R(W - 2.4, 0, W - 0.8, 21.0), 0, Z)]
    cut = [box([-W - 1, y - 0.1, Z - 0.3], [W + 1, y + 0.1, 9]) for y in np.arange(6.9, 20, 3.3)] + [box([-W - 1, y - 0.15, -1], [W + 1, y + 0.15, 0.4]) for y in np.arange(6.9, 20, 3.3)]
    rng = np.random.default_rng(9)
    for y in np.arange(3.6, 20, 3.3):                                            # grain
        for _ in range(9):
            x, yy, l = rng.uniform(-W + 0.4, W - 5), y + rng.uniform(0.5, 2.8), rng.uniform(1.5, 4.5)
            if 15.8 < yy < 19.4:                                                 # not under the rails
                continue
            cut.append(box([x, yy - 0.07, Z - 0.16], [x + l, yy + 0.07, 9]))
    iron = [_shoe_cs((-9.3 + 2.32 * k, 18.0), (0.98, 0.98, 0.9, 0.9, 0.8, 0.8, 0.9, 0.98, 0.98)[k], 0.46, 180) for k in range(9)]
    iron.append(R(-10.4, 18.75, 10.4, 19.2))
    iron += [_tongs_cs(-9.0, 7.1, 8.6), _tongs_cs(-6.7, 7.9, 7.8), _tongs_cs(-4.4, 7.3, 8.4, 0.5), _hammer_cs(-2.1, 9.2, 6.4), _hammer_cs(0.3, 8.4, 7.2, (2.0, 1.2)), _hammer_cs(2.6, 9.8, 5.8, (1.5, 0.85))]
    iron.append(cs_union([stroke([(4.6, 8.0), (4.6, 10.0)], 0.5), R(4.2, 9.8, 5.0, 15.6)]))                                                       # rasp
    iron.append(cs_union([circle((8.0, 12.6), 2.4, 36) - circle((8.0, 12.6), 1.9, 36), circle((8.0, 12.2), 1.75, 32) - circle((8.0, 12.2), 1.25, 32), R(7.7, 14.6, 8.3, 16.0)]))        # hoops on a peg
    iron.append(R(-10.6, 16.1, 10.6, 16.5))                                      # the rail the tools hang from
    m2 = [ext_z(cs_union(iron), Z - 0.02, Z + 0.6)]
    m2 += [ext_z(circle((x, 16.3), 0.36, 12), Z, Z + 1.0) for x in (-9.0, -6.7, -4.4, -2.1, 0.3, 2.6, 4.6, 8.0)]
    m2.append(box([-W, 3.6, Z - 0.02], [W, 4.4, 4.6]))                           # the shelf, swages and punches standing on it
    for k, x in enumerate(np.arange(-9.6, 9.7, 1.6)):
        h = (1.5, 2.1, 1.7, 2.4)[k % 4]
        m2.append(box([x - 0.5, 4.3, Z - 0.02], [x + 0.5, 4.3 + h, 2.4 + 0.4 * (k % 3)]))
        m2.append(box([x - 0.3, 4.3, Z - 0.02], [x + 0.3, 4.9 + h, 1.9 + 0.3 * (k % 2)]))
    for s in (-1, 1):                                                            # feet
        x0, x1 = sorted((s * (W - 0.8), s * (W - 2.4)))
        m2.append(M.hull(union([box([x0, 0, 0], [x1, 0.9, 6.4]), box([x0, 0, 0], [x1, 6.0, Z])])))
    m2 += [M.hull(union([box([x - 0.35, 3.0, Z - 0.02], [x + 0.35, 3.65, Z]), box([x - 0.35, 1.2, Z - 0.02], [x + 0.35, 3.65, Z]), box([x - 0.35, 3.6, Z], [x + 0.35, 3.65, 4.0])])) for x in (-3.0, 3.0)]
    under = [box([x - 0.35, 1.2, 0], [x + 0.35, 3.7, Z]) for x in (-3.0, 3.0)]
    return union(m) - union(cut) + union(m2 + under)


@solid
def wagon_wheel():
    """A rear wagon wheel, lying flat: fourteen spokes dished into the hub, jointed felloes, the iron tire and its bolts."""
    r = 7.6
    m = [rev_z([(r - 1.35, 0), (r - 0.35, 0), (r - 0.35, 0.1), (r, 0.1), (r, 1.4), (r - 0.35, 1.4), (r - 0.35, 1.3), (r - 1.35, 1.3)], 120)]
    m += [M.hull(union([box([1.0, -0.5, 0.0], [1.2, 0.5, 1.2]), box([r - 1.5, -0.36, 0.1], [r - 1.0, 0.36, 0.9]), box([r - 1.5, -0.36, 0.0], [r - 1.0, 0.36, 0.1])])).rotate([0, 0, 360 * k / 14]) for k in range(14)]
    m.append(rev_z([(0, 0), (1.55, 0), (1.75, 0.5), (1.75, 1.3), (1.45, 1.8), (1.45, 2.4), (1.2, 2.55), (1.2, 2.9), (0.6, 2.9), (0.6, 2.3), (0, 2.3)], 40))
    cut = [box([r - 1.6, -0.1, 1.05], [r - 0.35, 0.1, 9]).rotate([0, 0, 360 * (k + 0.5) / 7 + 12.9]) for k in range(7)]
    m += [bolt_z(*polar(r - 0.85, 360 * (k + 0.5) / 7 + 12.9 + d), 1.25, 0.2, 0.3) for k in range(7) for d in (-5, 5)]
    return union(m) - union(cut)


@solid
def wheel_rack():
    """Four painted wheels standing hub to hub in a timber rack."""
    n, pitch, zb = 4, 2.75, 0.6
    L = n * pitch + 1.4
    m = [box([-L / 2, -5.4, 0], [L / 2, 5.4, 1.2])]
    m += [box([-L / 2 - 0.5, s * 4.0 - 1.0, 0], [L / 2 + 0.5, s * 4.0 + 1.0, CRIB_Z]) for s in (-1, 1)]
    m += [bolt_y(x, s * 5.0, 1.9, s, 0.3) for x in (-L / 2 + 0.6, 0.0, L / 2 - 0.6) for s in (-1, 1)]
    cut = [box([-L, y - 0.1, 0.95], [L, y + 0.1, 9]) for y in (-1.5, 0.0, 1.5)]
    for s in (-1, 1):
        cut += [box([x, s * 4.0 - 0.7 + 0.6 * k, CRIB_Z - 0.15], [x + 3.0, s * 4.0 - 0.56 + 0.6 * k, 9]) for k, x in enumerate((-5.5, -1.0, 1.8))]
    late = []
    for k in range(n):
        x, r = (k - (n - 1) / 2) * pitch, (7.4, 6.2, 7.4, 6.2)[k]
        w = _wheel(0, 0, r, 14 if r > 7 else 12, -0.68, 0.68, rim=1.1, hub=1.45, sp=0.72, a0=7.0 * k, out=1)
        w += cyl_y(-pitch / 2 - 0.05, pitch / 2 + 0.05, 0, 0, 1.15, 28)
        late.append(w.rotate([0, 0, 90]).translate([x, 0, zb + 7.4]))
        if r < 7:                                                                # the smaller wheels stand on a chock
            late.append(box([x - 0.68, -4.0, 0.6], [x + 0.68, 4.0, CRIB_Z]))
    return union(m) - union(cut) + union(late)


@solid
def tiring_platform():
    """The tiring platform: a round stone table with a wheel screwed down on it and the hot tire being driven on, the
    sledges and the traveler left on the edge."""
    Z = BOARD_Z
    m = [rev_z([(0, 0), (10.2, 0), (10.2, 0.9), (9.9, Z), (0, Z)], 120)]
    cut = [ext_z(circle((0, 0), 9.0, 96) - circle((0, 0), 8.8, 96), Z - 0.25, 9)] + [box([1.9, -0.1, Z - 0.25], [8.8, 0.1, 9]).rotate([0, 0, 45 * k + 22.5]) for k in range(8)]
    w = wagon_wheel().scale([0.97, 0.97, 1.0]).translate([0, 0, Z - 0.02])
    late = [w, rev_z([(0, Z), (0.55, Z), (0.55, Z + 3.6), (0, Z + 3.6)], 16), box([-1.5, -0.4, Z + 2.8], [1.5, 0.4, Z + 3.4]).rotate([0, 0, 30])]
    late.append(rev_z([(7.3, Z - 0.02), (7.95, Z - 0.02), (7.95, Z + 1.9), (7.35, Z + 1.9)], 120))                     # the new tire standing a little proud
    late += [M.hull(union([box([7.6, -0.5, Z - 0.02], [9.2, 0.5, Z + 0.6]), box([7.6, -0.5, Z], [8.2, 0.5, Z + 2.2])])).rotate([0, 0, a]) for a in (60, 150, 240, 330)]      # dogs
    return union(m) - union(cut) + union(late)


def _bench(L, D, top=1.0, seed=1):
    """A heavy bench on three plank frames, its foot boards on the ground; top of the top at BENCH_Z."""
    H = BENCH_Z
    m = [box([-L / 2 + 0.3, -D / 2 + 0.3, 0], [L / 2 - 0.3, D / 2 - 0.3, 0.8]), box([-L / 2, -D / 2, H - top], [L / 2, D / 2, H])]
    xs = (-L / 2 + 1.2, 0.0, L / 2 - 1.2)
    m += [along_x(poly([(-D / 2 + 0.2, 0), (D / 2 - 0.2, 0), (D / 2 - 0.2, H - top + 0.02), (-D / 2 + 0.2, H - top + 0.02)]) - rrect(-D / 2 + 2.1, 1.6, D / 2 - 2.1, H - top - 1.4, 0.8), x - 0.8, x + 0.8) for x in xs]
    m += [box([-L / 2 + 0.7, s * (D / 2 - 0.55) - 0.35, H - top - 1.0], [L / 2 - 0.7, s * (D / 2 - 0.55) + 0.35, H - top + 0.02]) for s in (-1, 1)]
    m += [bolt_y(x, s * (D / 2 - 0.2), z, s, 0.28) for x in xs for s in (-1, 1) for z in (1.3, H - top - 0.6)]
    cut = [planks(-L / 2, L / 2, -D / 2, D / 2, H, 4, "x", gap=0.2, seed=seed, nails=False)]
    return union(m) - union(cut)


@solid
def tire_bender():
    """The tire bender on its bench: three rolls between iron cheeks, a crank and gear, a tire half rolled in it, and
    bar stock waiting on the shelf."""
    H = BENCH_Z
    m = [_bench(15.0, 7.2, seed=3)]
    m += [along_x(R(y - 0.36, 0.7, y + 0.36, 1.5), -7.2, 7.2) for y in (-1.6, -0.6, 0.4, 1.4)]
    cheek = poly([(-4.3, H - 0.02), (4.3, H - 0.02), (4.3, H + 0.7), (3.7, H + 1.0), (3.4, H + 3.2), (1.4, H + 4.6), (1.0, H + 5.2), (-1.0, H + 5.2), (-1.4, H + 4.6), (-3.4, H + 3.2), (-3.7, H + 1.0), (-4.3, H + 0.7)])
    m += [along_y(cheek, *q) for q in ((-2.5, -1.5), (1.5, 2.5))]
    m += [cyl_y(-1.6, 1.6, x, H + 2.3, 0.85, 32) + box([x - 0.6, -1.6, H - 0.02], [x + 0.6, 1.6, H + 1.9]) for x in (-2.6, 2.6)]
    m += [box([-1.9, -1.6, H - 0.02], [1.9, 1.6, H + 2.4]), cyl_y(-1.6, 1.6, 0, H + 3.7, 0.85, 32)]
    zc, r = H + 2.35 + 5.0, 5.0
    ring = circle((0, zc), r, 120) - circle((0, zc), r - 0.75, 120)
    gap = poly([(0, zc)] + [polar(20, a, (0, zc)) for a in np.linspace(20, 130, 12)])
    m.append(along_y(ring - gap, -1.0, 1.0))
    m += [along_y(circle((x, z), 0.5, 6), *sorted((s * 2.45, s * 2.85))) for s in (-1, 1) for x, z in ((-2.6, H + 2.3), (2.6, H + 2.3), (0, H + 3.7))]
    # the crank, on the street side
    gear = [polar(1.95 if k % 4 in (0, 1) else 1.65, 360.0 * k / 48, (0, H + 2.3)) for k in range(48)]
    m.append(along_y(cs_union([poly(gear), R(-1.2, H - 0.02, 1.2, H + 2.3)]), -3.35, -2.4))
    m.append(along_y(poly([(-0.45, H + 2.1), (0.3, H + 1.8), (2.6, H + 4.3), (2.2, H + 4.9)]), -3.52, -2.9))
    m.append(M.hull(cyl_y(-4.4, -3.0, 2.3, H + 4.5, 0.4, 14) + cyl_y(-3.5, -3.0, 1.55, H + 3.55, 0.3, 14)))
    return union(m)


@solid
def workbench():
    """The smith's bench: a leg vise at the end, a cone of swages, tongs, a hammer and new shoes on the planks, nail kegs
    under it."""
    H = BENCH_Z
    m = [_bench(18.0, 7.0, seed=6)]
    keg = rev_z([(0, 0.7), (1.35, 0.7), (1.6, 2.2), (1.6, 3.0), (1.35, 4.5), (1.1, 4.5), (1.1, 4.1), (0, 4.1)], 32)
    hoops = [rev_z([(1.2, z), (1.68, z), (1.68, z + 0.4), (1.2, z + 0.4)], 32) for z in (1.2, 3.4)]
    m += [(keg + union(hoops)).translate([x, -0.6, 0]) for x in (-5.4, -2.0, 3.6)]
    late = [ext_z(_shoe_cs((x, y), 1.0, 0.5, a), H - 0.02, H + 0.5) for x, y, a in ((1.0, -2.0, 15), (3.6, -1.5, 190), (2.6, 1.6, 80))]
    late += [ext_z(_shoe_cs((6.4, -1.9), 1.0, 0.55, 20 + 25 * k), H - 0.02 + 0.45 * k, H + 0.5 + 0.45 * k) for k in range(3)]
    late += [ext_z(_tongs_cs(0, 0, 7.6, 0.6, 0.5).rotate(-82).translate((-3.4, 2.4)), H - 0.02, H + 0.6), ext_z(_hammer_cs(0, 0, 4.4, (1.8, 1.0)).rotate(65).translate((0.0, -1.4)), H - 0.02, H + 0.8)]
    late.append(box([5.0, 0.4, H - 0.02], [8.2, 2.9, H + 1.5]) - box([5.35, 0.75, H + 0.5], [6.45, 2.55, H + 9]) - box([6.75, 0.75, H + 0.5], [7.85, 2.55, H + 9]))
    vx = -7.2                                                                    # the vise, its leg down to the foot board
    late += [box([vx - 0.7, -4.1, 0], [vx + 0.7, -3.0, H + 2.9]), M.hull(union([box([vx - 0.7, -4.1, H + 1.6], [vx + 0.7, -3.0, H + 2.9]), box([vx - 1.1, -4.1, H + 2.2], [vx + 1.1, -3.0, H + 2.9])]))]
    late += [box([vx - 0.7, -4.9, 0], [vx + 0.7, -4.0, H + 0.4]), M.hull(union([box([vx - 0.7, -4.9, H + 0.3], [vx + 0.7, -4.05, H + 0.4]), box([vx - 1.1, -5.5, H + 1.2], [vx + 1.1, -4.05, H + 2.9])])), box([vx - 1.0, -5.0, 0], [vx + 1.0, -2.6, 0.8])]
    late.append(M.hull(cyl_y(-6.2, -5.4, vx, H + 1.85, 0.5, 16) + box([vx - 0.3, -5.0, H + 0.3], [vx + 0.3, -4.8, H + 1.6])))                          # its screw
    late.append(M.hull(cyl_y(-6.5, -6.1, vx, H + 1.95, 0.6, 16) + cyl_y(-6.15, -6.1, vx, H + 1.7, 0.6, 16)))
    late.append(M.hull(box([vx - 0.7, -3.2, H - 0.02], [vx + 0.7, -1.6, H + 0.4]) + box([vx - 0.7, -3.2, H], [vx + 0.7, -3.0, H + 1.6])))
    return union(m) + union(late)


@solid
def running_gear():
    """A farm wagon's running gear, wheels off, set up on cribbing: the two axles with their iron skeins, the bolsters and
    stakes, the hounds, and the reach that joins them."""
    Z = CRIB_Z
    m, cut = [], []
    for x in (-13.0, 0.0, 13.0):
        w = 6.6 if x else 3.4
        m.append(box([x - 2.6, -w, 0], [x + 2.6, w, Z]))
        cut += [box([x - 9, -9, z - 0.11], [x + 9, 9, z + 0.11]) - box([x - 2.38, -w + 0.22, 0], [x + 2.38, w - 0.22, 9]) for z in (1.0, 2.0)]
        for s in (-1, 1):                                                        # end grain on one course, side grain on the next
            cut += [box([xx - 0.1, min(s * (w - 0.22), s * 9), z], [xx + 0.1, max(s * (w - 0.22), s * 9), z + 1.0]) for xx in (x - 0.9, x + 0.9) for z in (0.0, 2.0)]
            cut += [box([min(x + s * 2.38, x + s * 4), yy - 0.1, 1.0], [max(x + s * 2.38, x + s * 4), yy + 0.1, 2.0]) for yy in np.arange(-w + 1.1, w, 2.2 if x else 1.7)]
    cut = [c ^ box([-15.7, -9, -1], [15.7, 9, 9]) for c in cut]
    late = []
    for x, s in ((-13.0, 1), (13.0, -1)):                                        # s: toward the middle of the wagon
        late.append(along_y(R(x - 1.0, Z - 0.02, x + 1.0, Z + 1.9), -7.0, 7.0))
        for t in (-1, 1):                                                        # skeins and their nuts
            late.append(M.hull(box([x - 1.0, min(t * 6.9, t * 7.0), Z], [x + 1.0, max(t * 6.9, t * 7.0), Z + 1.9]) + cyl_y(*sorted((t * 7.6, t * 7.7)), x, Z + 1.35, 0.62, 20)))
            late.append(M.hull(cyl_y(*sorted((t * 7.6, t * 7.7)), x, Z + 1.35, 0.62, 20) + cyl_y(*sorted((t * 9.3, t * 9.4)), x, Z + 1.55, 0.42, 20)))
            late.append(cyl_y(*sorted((t * 8.9, t * 9.4)), x, Z + 1.5, 0.6, 6))
            late.append(box([x - 0.55, min(t * 5.2, t * 6.4), Z + 1.8], [x + 0.55, max(t * 5.2, t * 6.4), Z + 8.6]))                 # stakes, braced
            late.append(M.hull(union([box([x - 0.45, min(t * 3.0, t * 5.4), Z + 3.8], [x + 0.45, max(t * 3.0, t * 5.4), Z + 3.9]), box([x - 0.45, min(t * 5.2, t * 5.4), Z + 3.8], [x + 0.45, max(t * 5.2, t * 5.4), Z + 6.6])])))
            late += [box([x - 0.66, min(t * 5.05, t * 6.55), z], [x + 0.66, max(t * 5.05, t * 6.55), z + 0.45]) for z in (Z + 5.0, Z + 7.6)]
            h = [(x + s * 0.9, t * 4.6), (x + s * 6.2, t * 1.15), (x + s * 9.6, t * 0.9)]                                                          # hounds
            late.append(M.hull(union([box([h[0][0] - 0.5, h[0][1] - 0.5, Z + 0.4], [h[0][0] + 0.5, h[0][1] + 0.5, Z + 1.5]), box([x + s * 2.4 - 0.2, t * 3.6 - 0.5, Z - 0.02], [x + s * 2.4 + 0.2, t * 3.6 + 0.5, Z + 1.5])])))
            late.append(M.hull(union([box([x + s * 2.4 - 0.2, t * 3.6 - 0.5, Z - 0.02], [x + s * 2.4 + 0.2, t * 3.6 + 0.5, Z + 1.5]), box([h[1][0] - 0.4, h[1][1] - 0.5, Z + 0.0], [h[1][0] + 0.4, h[1][1] + 0.5, Z + 1.5])])))
            late.append(M.hull(union([box([h[1][0] - 0.4, h[1][1] - 0.5, Z + 0.0], [h[1][0] + 0.4, h[1][1] + 0.5, Z + 1.5]), box([h[2][0] - 0.4, h[2][1] - 0.5, Z + 0.0], [h[2][0] + 0.4, h[2][1] + 0.5, Z + 1.5])])))
        late.append(box([x - 0.9, -6.4, Z + 2.4], [x + 0.9, 6.4, Z + 3.9]))      # bolster on its plates
        late.append(box([x - 1.15, -2.2, Z + 1.85], [x + 1.15, 2.2, Z + 2.45]) + box([x - 0.8, -6.0, Z + 1.85], [x + 0.8, 6.0, Z + 2.45]))
        late += [bolt_z(x, y, Z + 3.85, 0.42, 0.4) for y in (-4.0, 0.0, 4.0)]
        late += [box([x + s * 5.4 - 0.5, -2.0, Z + 1.45], [x + s * 5.4 + 0.5, 2.0, Z + 1.95])]
    late.append(box([-17.4, -0.75, Z - 0.0], [16.0, 0.75, Z + 1.5]) ^ (box([-99, -9, -9], [99, 9, 99]) - along_y(poly([(-15.6, Z - 1), (-15.6, Z), (-17.4, Z + 1.5), (-20, Z + 1.5), (-20, Z - 1)]), -5, 5)))
    late += [bolt_z(x, 0, Z + 1.45, 0.4, 0.4) for x in (-9.6, 0.0, 4.2)]
    return union(m) - union(cut) + union(late)


BOX_L, BOX_W, BOX_H = 37.0, 12.6, 8.0


@solid
def wagon_box():
    """The wagon's box: two boards high on ironed cleats, the end gate on its rods, striped panels, a tool chest across
    the front and the plank floor worn by loads."""
    L, W, H = BOX_L, BOX_W, BOX_H
    m = [box([-L / 2, -W / 2, 0], [L / 2, W / 2, H])]
    cut = [box([-L / 2 + 1.0, -W / 2 + 1.0, 1.1], [L / 2 - 1.0, W / 2 - 1.0, 99]), planks(-L / 2 + 1, L / 2 - 1, -W / 2 + 1, W / 2 - 1, 1.1, 6, "x", gap=0.2, seed=12)]
    ring = box([-L, -W, 4.7], [L, W, 4.95]) - box([-L / 2 + 0.25, -W / 2 + 0.25, 0], [L / 2 - 0.25, W / 2 - 0.25, 9])
    cut.append(ring)                                                             # the joint between the boards
    late = []
    for s in (-1, 1):
        for x in (-16.6, -9.2, 0.0, 9.2, 16.6):                                  # cleats with their straps and nuts
            a, b = sorted((s * (W / 2 - 0.05), s * (W / 2 + 0.45)))
            late.append(box([x - 0.55, a, 0], [x + 0.55, b, H]))
            late += [bolt_y(x, s * (W / 2 + 0.45), z, s, 0.26) for z in (1.4, 3.9, 6.2)]
        for xa, xb in ((-15.4, -10.4), (-8.0, -1.2), (1.2, 8.0), (10.4, 15.4)):  # striping
            p = lambda z0, z1: along_y(rrect(xa, z0, xb, z1, 0.5) - rrect(xa + 0.35, z0 + 0.35, xb - 0.35, z1 - 0.35, 0.3), *sorted((s * (W / 2 - 0.05), s * (W / 2 + 0.22))))
            late += [p(0.9, 4.2), p(5.4, 7.2)]
            c = ((xa + xb) / 2, 2.55)
            late.append(along_y(poly([(c[0] - 1.3, c[1]), (c[0], c[1] + 0.8), (c[0] + 1.3, c[1]), (c[0], c[1] - 0.8)]), *sorted((s * (W / 2 - 0.05), s * (W / 2 + 0.22)))))
        e = s * L / 2
        for y in (-3.9, 0.0, 3.9):
            late.append(box([min(e - s * 0.05, e + s * 0.45), y - 0.5, 0], [max(e - s * 0.05, e + s * 0.45), y + 0.5, H]))
    late.append(box([L / 2 - 6.0, -W / 2 + 0.9, 1.0], [L / 2 - 0.9, W / 2 - 0.9, 5.6]) - box([L / 2 - 6.1, -9, 4.9], [L / 2 - 5.8, 9, 5.1]) - box([L / 2 - 3.6, -9, 5.4], [L / 2 - 3.4, 9, 9]))        # tool chest
    late += [box([L / 2 - 6.35, y - 0.5, 3.9], [L / 2 - 5.9, y + 0.5, 5.6]) ^ along_y(poly([(0, 3.9), (L / 2 - 5.95, 3.9), (L / 2 - 6.35, 4.3), (L / 2 - 6.35, 9), (L / 2, 9), (L / 2, 3.9)]), -9, 9) for y in (-3.0, 3.0)]
    gate = box([-13.5, -4.6, 1.0], [-7.5, 4.6, 1.9]) - union([box([-20, y - 0.1, 1.7], [0, y + 0.1, 9]) for y in (-1.5, 1.5)])                       # the spare gate flat on the floor
    late += [gate, box([-12.6, -4.6, 1.8], [-11.6, 4.6, 2.3]), box([-9.4, -4.6, 1.8], [-8.4, 4.6, 2.3])]
    top = box([-L / 2 - 0.2, -W / 2 - 0.2, H - 0.7], [L / 2 + 0.2, W / 2 + 0.2, H]) - box([-L / 2 + 1.0, -W / 2 + 1.0, 0], [L / 2 - 1.0, W / 2 - 1.0, 99])
    return union(m) - union(cut) + union(late) + top


TR_H, TR_L = 6.4, 16.2


@solid
def trestle():
    """A sawhorse, printed upside down on its beam: splayed legs with gussets and a tie across each pair."""
    m = [box([-1.3, -TR_L / 2, 0], [1.3, TR_L / 2, 1.8])]
    cut = [box([-9, y - 0.09, -1], [9, y + 0.09, 0.35]) for y in (-3.4, 0.9)]                                                                  # saw cuts across the beam
    for t in (-1, 1):
        for s in (-1, 1):
            m.append(M.hull(union([box([min(s * 0.2, s * 1.5), t * 5.0 - 0.65, 0.35], [max(s * 0.2, s * 1.5), t * 5.0 + 0.65, 1.6]), box([min(s * 1.9, s * 3.1), t * 5.6 - 0.65, TR_H - 0.1], [max(s * 1.9, s * 3.1), t * 5.6 + 0.65, TR_H])])))
        m.append(along_y(poly([(-1.5, 0.8), (1.5, 0.8), (2.2, 3.6), (-2.2, 3.6)]), *sorted((t * 5.6, t * 6.3))))
        m += [bolt_y(x, t * 6.3, z, t, 0.26) for x, z in ((-1.2, 2.9), (1.2, 2.9), (0, 1.5))]
    return union(m) - union(cut)


@solid
def grindstone():
    """A treadle grindstone: the stone half out of its trough on a braced timber frame, the crank, and the drip can's
    post."""
    Z, r = FRAME_Z, 4.4
    m = [box([-6.6, -3.0, 0], [6.6, 3.0, 0.8])]
    frame = cs_union([R(-6.0, Z - 1.3, 6.0, Z), stroke([(-5.9, 0.4), (-3.9, Z - 0.6)], 1.2), stroke([(5.9, 0.4), (3.9, Z - 0.6)], 1.2), R(-5.2, 2.2, 5.2, 3.0)]) ^ R(-6.6, 0, 6.6, Z)
    m += [along_y(frame, *q) for q in ((-2.4, -1.4), (1.4, 2.4))]
    m.append(box([-4.2, -1.5, 0.7], [4.2, 1.5, Z]))
    m += [box([s * 5.2 - 0.6, -2.4, Z - 1.3], [s * 5.2 + 0.6, 2.4, Z]) + along_x(poly([(-1.5, Z - 2.6), (1.5, Z - 2.6), (1.5, Z - 1.2), (-1.5, Z - 1.2)]), s * 4.2 - 0.01, s * 4.2 + 0.01) for s in (-1, 1)]
    m += [bolt_y(s * x, t * 2.4, Z - 0.65, t, 0.28) for s in (-1, 1) for x in (4.0, 5.4) for t in (-1, 1)]
    m.append(M.hull(box([-4.6, -2.9, 0.7], [-1.2, -2.4, 1.3]) + box([-4.6, -2.6, 0.7], [-1.2, -2.4, 1.9])))                                            # treadle
    m.append(box([-3.2, -2.75, 1.0], [-2.6, -2.3, Z]))
    stone = along_y(circle((0, Z), r, 96), -0.85, 0.85) ^ box([-9, -9, Z - 0.02], [9, 9, 99])
    late = [stone, along_y(circle((0, Z), 0.9, 24), -1.2, 1.2) ^ box([-9, -9, Z - 0.02], [9, 9, 99])]
    late += [along_y(cs_union([circle((0, Z + 0.2), 0.75, 24), R(-0.9, Z - 0.02, 0.9, Z + 0.35)]) ^ R(-9, Z - 0.02, 9, 99), *q) for q in ((-2.4, -1.3), (1.3, 2.4))]        # bearings
    late.append(along_y(stroke([(0, Z + 0.35), (2.1, Z + 2.4)], 0.8) ^ R(-9, Z - 0.02, 9, 99), 2.35, 2.95) + M.hull(cyl_y(2.4, 4.0, 1.9, Z + 2.3, 0.38, 14) + cyl_y(2.4, 2.9, 1.0, Z + 1.35, 0.3, 14)))
    pits = [M.sphere(0.35, 8).translate([polar(r + 0.14, a)[0], y, Z + polar(r + 0.14, a)[1]]) for a, y in ((25, 0.4), (52, -0.5), (78, 0.2), (103, -0.3), (131, 0.5), (158, -0.1))]
    late2 = union(late) - union(pits)
    guard = [box([-5.6, -0.4, Z - 0.02], [-4.9, 0.4, Z + 4.2])]
    return union(m) + late2 + union(guard)


@solid
def hitching_rail():
    """A hitching rail over a plank water trough: three peeled posts, the rail worn by reins, rings and a hoof-gnawed
    edge."""
    m, cut = [], []
    X, Y, H = 9.6, 2.9, 5.2
    m.append(M.hull(box([-X + 0.4, -Y + 0.4, 0], [X - 0.4, Y - 0.4, 0.1]) + box([-X, -Y, H - 0.1], [X, Y, H])))
    cut.append(box([-X + 1.4, -Y + 1.0, H - 1.6], [X - 1.4, Y - 1.0, H + 1]))
    for s in (-1, 1):
        for x in (-7.6, 0.0, 7.6):                                               # cleats down the sides
            m.append(M.hull(box([x - 0.5, min(s * 1.0, s * (Y + 0.0)), 0], [x + 0.5, max(s * 1.0, s * (Y + 0.0)), 0.1]) + box([x - 0.5, min(s * 1.0, s * (Y + 0.4)), H - 0.4], [x + 0.5, max(s * 1.0, s * (Y + 0.4)), H - 0.3])))
        for z in (1.8, 3.5):                                                     # plank joints
            off = 0.4 * (1 - z / H)
            cut.append(box([-X - 1, min(s * (Y - off - 0.22), s * 9), z - 0.1], [X + 1, max(s * (Y - off - 0.22), s * 9), z + 0.1]))
    late = []
    py = Y + 0.75
    for x in (-9.2, 0.0, 9.2):                                                   # posts and their footing stones
        late.append(rev_z([(0, 0), (1.5, 0), (1.25, 0.8), (0.95, 1.0), (0.85, 12.6), (0.95, 12.8), (0.95, 13.4), (0.5, 13.9), (0, 14.0)], 14).translate([x, py, 0]))
        late.append(box([x - 0.7, Y - 0.9, 0], [x + 0.7, py, 3.6]))
        for t in ((1,) if x < 0 else (-1,) if x > 0 else (-1, 1)):
            late.append(along_y(poly([(x, 9.0), (x + t * 2.4, 11.4), (x + t * 2.4, 11.6), (x, 11.6)]), py - 0.4, py + 0.4))
    rail = [(-11.0, 12.1, 0.78), (-9.2, 12.0, 0.85), (-4.6, 11.92, 0.75), (0, 12.0, 0.85), (4.6, 11.9, 0.75), (9.2, 12.0, 0.85), (11.0, 12.1, 0.78)]
    late.append(union([M.hull(cyl_x(xa, xa + 0.02, py, za, ra, 14) + cyl_x(xb - 0.02, xb, py, zb, rb, 14)) for (xa, za, ra), (xb, zb, rb) in zip(rail, rail[1:])]))
    late += [M.hull(union([cyl_x(*sorted((s * 10.9, s * 11.0)), py, 12.1, 0.7, 14), box([min(s * 9.2, s * 9.4), py - 0.4, 10.2], [max(s * 9.2, s * 9.4), py + 0.4, 10.4])])) for s in (-1, 1)]
    late += [(rev_z([(0.55, -0.22), (0.95, -0.22), (0.95, 0.22), (0.55, 0.22)], 24).rotate([90, 0, 0]) + box([-0.3, -0.22, 0.4], [0.3, 0.6, 1.0])).translate([x, py - 0.98, 7.8]) for x in (-9.2, 0.0, 9.2)]
    return union(m) - union(cut) + union(late)


@solid
def hitch_water():
    """The water for the hitching-rail trough."""
    m = [box([-8.05, -1.75, 0], [8.05, 1.75, 0.9])]
    m += [rev_z([(r - 0.25, 0.85), (r + 0.25, 0.85), (r + 0.1, 1.1), (r - 0.1, 1.1)], 48).translate([-3.0, 0.2, 0]) ^ box([-7.95, -1.65, 0], [7.95, 1.65, 3]) for r in (0.8, 1.9, 3.3, 5.0, 7.0, 9.2)]
    return union(m)


@solid
def coal_bin():
    """A plank coal bin, heaped, with the scoop shovel stuck in it."""
    Z, X, Y = IRON_Z, 5.0, 3.8
    m = [box([-X, -Y, 0], [X, Y, Z])]
    cut = [box([-X - 1, -Y - 1, z - 0.1], [X + 1, Y + 1, z + 0.1]) - box([-X + 0.24, -Y + 0.24, 0], [X - 0.24, Y - 0.24, 9]) for z in (1.4, 2.8, 4.2)]
    late = [box([sx * (X - 0.5) - 0.6, sy * (Y - 0.0) - 0.4, 0], [sx * (X - 0.5) + 0.6, sy * (Y - 0.0) + 0.4, Z]) for sx in (-1, 1) for sy in (-1, 1)]
    late += [bolt_y(sx * (X - 0.5), sy * (Y + 0.4), z, sy, 0.24) for sx in (-1, 1) for sy in (-1, 1) for z in (0.7, 2.1, 3.5, 4.9)]
    top = lambda x, y: Z + 2.2 * max(0.0, 1 - (x / 5.2) ** 2 - (y / 4.0) ** 2) ** 0.7 - 0.1
    late += [_rocks(260, -X + 0.7, X - 0.7, -Y + 0.7, Y - 0.7, Z, 0.68, 3, top), M.hull(union([box([-X + 0.4, -Y + 0.4, Z - 0.02], [X - 0.4, Y - 0.4, Z + 0.1]), box([-2.6, -1.6, Z], [2.6, 1.6, Z + 1.5])]))]
    late.append(chain([(1.0, 0.0, Z + 1.0, 0.55), (3.2, 0.6, Z + 5.4, 0.45), (3.9, 0.8, Z + 6.8, 0.45)], 12))                                      # shovel handle and grip
    late.append(M.hull(M.sphere(0.45, 10).translate([3.95, 0.2, Z + 7.0]) + M.sphere(0.45, 10).translate([3.95, 1.4, Z + 7.0]) + M.sphere(0.4, 10).translate([3.85, 0.8, Z + 6.5])))
    late.append(M.hull(union([box([-0.6, -1.2, Z + 0.4], [1.0, 1.4, Z + 0.6]), box([0.7, -0.7, Z + 2.2], [1.6, 1.0, Z + 2.5])])))
    return union(m) - union(cut) + union(late)


@solid
def smith_sign():
    """The BLACKSMITH sign, lying on its back: an arched board on two posts with feet, a horseshoe over the word."""
    Z, W = BOARD_Z, 14.6
    t = text_cs("BLACKSMITH", 2.4, "serif", 0.05, -0.05)
    bd = cs_union([R(-W, 10.6, W, 17.4), poly([(-6.4, 17.3), (6.4, 17.3)] + [(6.4 * math.cos(a), 17.3 + 3.7 * math.sin(a)) for a in np.linspace(0, math.pi, 31)][1:-1])])
    m = [ext_z(bd, 0, Z)] + [ext_z(R(s * 10.4 - 0.9, 0, s * 10.4 + 0.9, 18.3), 0, Z) for s in (-1, 1)]
    cut = [box([-W - 1, 13.9, -1], [W + 1, 14.2, 0.4])]
    k = t.translate((0, 11.9))
    iron = [k, (bd - bd.offset(-0.5, JoinType.Miter)), _shoe_cs((0, 18.4), 1.25, 0.62, 180)]
    iron += [stroke([(s * 5.4, 16.1), (s * 11.6, 16.1), (s * 12.3, 15.9)], 0.4) for s in (-1, 1)] + [circle((s * 3.6, 18.0), 0.42, 16) for s in (-1, 1)]
    m2 = [ext_z(cs_union(iron), Z - 0.02, Z + 0.5)]
    m2 += [M.hull(union([box([s * 10.4 - 0.9, 0, 0], [s * 10.4 + 0.9, 0.9, 6.2]), box([s * 10.4 - 0.9, 0, 0], [s * 10.4 + 0.9, 5.6, Z])])) for s in (-1, 1)]
    return union(m) - union(cut) + union(m2)


# ------------------------------------------------------------------ the scene

def scene_smithy():
    """The smith's shop floor and the wagon yard beside it, with a wagon in for repair."""
    s = {}
    x0, x1, y0, y1, P = -84.0, 84.0, -29.0, 36.0, 1.6
    fx = 5.0                                                                     # the plank floor runs to here
    F._put(s, "yard", box([x0, y0, 0.0], [x1, y1, 0.8]))
    F._put(s, "shop_floor", box([x0, 2.5, 0.0], [fx, y1, P]) - planks(x0, fx, 2.5, y1, P, 25, "x", gap=0.2, seed=21, nails=False))
    rng = np.random.default_rng(14)
    for y in (-25.4, -21.0, -3.6, 0.8):                                          # wheel ruts
        F._put(s, "rut", box([fx + 3.0, y - 0.5, 0.7], [x1, y + 0.5, 0.86]))
    F._put(s, "stones", union([M.sphere(rng.uniform(0.3, 0.6), 7).scale([1, 1, 0.5]).translate([rng.uniform(x0 + 1, x1 - 1), rng.uniform(y0 + 1, 2), 0.8]) for _ in range(160)]))
    Y = 0.8
    # the shop floor
    show_at(s, tool_board(), "Caramel", (BOARD_Z, "Black"), -67.0, 33.0, P, stand=True)
    show_at(s, coal_bin(), "Cocoa Brown", (IRON_Z, "Black"), -75.0, 10.5, P, 8)
    show_at(s, forge(), "Brown", (HEARTH_Z, "Black"), -34.0, 28.0, P)
    show_at(s, bellows(), "Cocoa Brown", (FRAME_Z, "Caramel"), -13.6, 28.5, P)
    show_at(s, slack_tub(), "Cocoa Brown", None, -37.0, 12.0, P)
    show_at(s, tub_water(), "Dark Blue", None, -37.0, 12.0, P + 5.0)
    show_at(s, anvil_stump(), "Cocoa Brown", (IRON_Z, "Black"), -26.0, 10.5, P, 6)
    show_at(s, anvil_crib(), "Cocoa Brown", (IRON_Z, "Black"), -13.5, 10.0, P, -8)
    # the yard
    show_at(s, smith_sign(), "Caramel", (BOARD_Z, "Black"), -67.0, -14.0, Y, stand=True)
    show_at(s, hitching_rail(), "Cocoa Brown", None, -20.0, -17.0, Y)
    show_at(s, hitch_water(), "Dark Blue", None, -20.0, -17.0, Y + 3.6)
    show_at(s, workbench(), "Cocoa Brown", (BENCH_Z, "Black"), 21.0, 30.0, Y)
    show_at(s, tire_bender(), "Cocoa Brown", (BENCH_Z, "Black"), 43.0, 29.0, Y)
    show_at(s, wheel_rack(), "Cocoa Brown", (CRIB_Z, "Red"), 66.0, 27.0, Y, 90)
    show_at(s, grindstone(), "Cocoa Brown", (FRAME_Z, "Light Gray"), 45.0, 9.5, Y, 0)
    show_at(s, tiring_platform(), "Light Gray", (BOARD_Z, "Caramel"), 22.0, 9.5, Y)
    show_at(s, running_gear(), "Cocoa Brown", (CRIB_Z, "Red"), 12.5, -14.0, Y)
    t, bx = trestle(), 59.0
    for x in (bx - 11.0, bx + 11.0):
        show_at(s, t, "Caramel", None, x, -13.0, Y + TR_H, tilt=180)
    show_at(s, wagon_box(), "Mistletoe Green", None, bx, -13.0, Y + TR_H)
    w = wagon_wheel()                                                            # two wheels lean on the box
    q = math.radians(16)
    d, up = 7.6 * math.sin(q) + 0.5, 7.6 * math.cos(q)
    show_at(s, w, "Red", None, bx + 15.0, -13.0 - BOX_W / 2 - 0.5 - d, Y + up, stand=True, tilt=-16)
    show_at(s, w, "Red", None, bx - BOX_L / 2 - 0.5 - d, -13.0, Y + up, -90, stand=True, tilt=-16)
    return s


STANDINS = {"yard": ["#8C7759", 0.95, 0.0], "shop_floor": ["#9A856A", 0.9, 0.0], "rut": ["#77634A", 0.95, 0.0], "stones": ["#A39A8A", 0.9, 0.0]}
SCENES = {"smithy": scene_smithy}
