"""Scenery packs, second batch (SCENERY_BATCH2.md): the backyard. Same rules as hoarch.scenes2."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads7 import above, smooth
from .flatloads7c import bar
from .flatloads8 import chain, stroke
from .flatloads3b import cyl_y
from .locoengine import cyl_x, ext_z, rrect
from .scenes2 import blob, loft, show_at, sq
from .scenes2d import rod
from .scenes2e import rail_fence  # noqa: F401  (the pumpkin patch's fence, for the render's edge only)

WASH_Z = 1.2                 # clothes lines: posts, line and sheets below, the coloured clothes above
SOIL_Z = 1.0                 # garden beds: soil below, plants above
EAVE_Z = 7.4                 # the dog house: walls below, roof above
PATIO_Z = 0.8                # the patio: flagstones below, chairs and table above
SAND_Z = 2.6                 # the sandbox: sand below, seats and pail above


# ------------------------------------------------------------------ wash day
def _garment(kind):
    """A garment's outline hung from y = 0 (the line) downward, with its folds and trim as grooves."""
    if kind == "shirt":
        s = poly([(-2.6, 0.2), (2.6, 0.2), (4.6, -3.4), (3.3, -4.3), (2.5, -2.9), (2.6, -8.2), (-2.6, -8.2), (-2.5, -2.9), (-3.3, -4.3), (-4.6, -3.4)])
        g = [bar((0, 0.2), (0, -8.4), 0.24), bar((-1.5, -3.2), (-1.6, -8.4), 0.2), bar((1.5, -3.2), (1.6, -8.4), 0.2), poly([(-0.9, 0.3), (0, -1.1), (0.9, 0.3)])]
    elif kind == "union":                                                        # long johns
        s = poly([(-2.0, 0.2), (2.0, 0.2), (4.3, -4.6), (3.3, -5.2), (1.9, -2.6), (2.2, -7.6), (2.35, -14.2), (0.7, -14.4), (0.12, -8.6), (-0.12, -8.6), (-0.7, -14.4), (-2.35, -14.2), (-2.2, -7.6), (-1.9, -2.6), (-3.3, -5.2), (-4.3, -4.6)])
        g = [bar((0, 0.2), (0, -7.0), 0.24), bar((-2.6, -13.2), (-0.5, -13.3), 0.2), bar((2.6, -13.2), (0.5, -13.3), 0.2)]
    elif kind == "overalls":
        s = poly([(-1.5, 0.2), (-0.8, 0.2), (-0.7, -1.6), (0.7, -1.6), (0.8, 0.2), (1.5, 0.2), (1.6, -3.6), (2.5, -5.0), (2.7, -13.6), (0.9, -13.8), (0.12, -7.8), (-0.12, -7.8), (-0.9, -13.8), (-2.7, -13.6), (-2.5, -5.0), (-1.6, -3.6)])
        g = [rrect(-0.8, -4.0, 0.8, -2.5, 0.1) - rrect(-0.58, -3.78, 0.58, -2.72, 0.1), bar((-2.6, -5.0), (2.6, -5.0), 0.22), bar((-1.9, -6.0), (-1.8, -13.9), 0.2), bar((1.9, -6.0), (1.8, -13.9), 0.2)]
    elif kind == "dress":
        s = poly([(-1.5, 0.2), (1.5, 0.2), (3.1, -2.0), (2.2, -2.8), (1.5, -2.2), (1.4, -4.4), (3.7, -11.4), (-3.7, -11.4), (-1.4, -4.4), (-1.5, -2.2), (-2.2, -2.8), (-3.1, -2.0)])
        g = [bar((-1.5, -4.4), (1.5, -4.4), 0.24)] + [bar((x * 0.3, -4.8), (x, -11.6), 0.2) for x in (-2.4, -0.8, 0.8, 2.4)]
    else:                                                                        # towels
        s = poly([(-2.1, 0.2), (2.1, 0.2), (2.15, -7.0), (-2.05, -7.1)])
        g = [bar((-2.4, -5.8), (2.4, -5.8), 0.22), bar((-2.4, -6.3), (2.4, -6.3), 0.22)]
    return s, cs_union(g)


def _line(items):
    """A clothes line between two posts, 52 mm long, with the washing on it, printed on its back. ``items``:
    (kind, x) in colour, or ("sheet", x0, x1) in white."""
    H, L = 23.0, 26.0
    lines = []
    m = [ext_z(cs_union([poly([(s * L - 1.05, 0.4), (s * L, -2.6), (s * L + 1.05, 0.4), (s * L + 0.95, H), (s * L - 0.95, H)]), rrect(s * L - 2.6, H - 2.4, s * L + 2.6, H - 1.0, 0.2),
                         bar((s * L - 2.1, H - 1.8), (s * L, H - 5.0), 0.8), bar((s * L + 2.1, H - 1.8), (s * L, H - 5.0), 0.8)]), 0, WASH_Z) for s in (-1, 1)]      # pointed posts, their crossarms braced
    sag = lambda x: H - 1.7 - 0.7 * (1 - (x / L) ** 2)
    lines = stroke([(x, sag(x)) for x in np.linspace(-L, L, 27)], 0.95)
    m.append(ext_z(lines, 0, 1.0))
    prop = 3.0
    m.append(ext_z(cs_union([bar((prop + 2.2, 0.3), (prop, sag(prop) + 0.6), 1.0)]), 0, 0.95))                    # the clothes prop under the middle
    for it in items:
        if it[0] == "sheet":
            x0, x1 = it[1:]
            z = sag((x0 + x1) / 2)
            s = poly([(x0, z + 0.3), (x1, z + 0.3), (x1 + 0.15, z - 12.6), ((x0 + x1) / 2, z - 13.0), (x0 - 0.1, z - 12.5)])
            m.append(ext_z(s, 0, 0.75))
            n = int((x1 - x0) / 1.7)
            for k in range(n):                                                   # soft folds
                x = x0 + (x1 - x0) * (k + 0.5) / n
                m.append(M.hull(ext_z(bar((x, z), (x + 0.2, z - 12.2), 1.1), 0.7, 0.75) + ext_z(bar((x, z - 0.4), (x + 0.2, z - 11.8), 0.35), WASH_Z - 0.05, WASH_Z)))
            pegs = (x0 + 0.5, x1 - 0.5)
        else:
            s, g = _garment(it[0])
            x, z = it[1], sag(it[1])
            m.append(ext_z(s.translate((x, z)), 0, WASH_Z + 0.5) - ext_z(g.translate((x, z)), WASH_Z + 0.2, 3))
            pegs = (x - 1.0, x + 1.0)
        m += [ext_z(rrect(q - 0.32, sag(q) - 0.9, q + 0.32, sag(q) + 0.9, 0.1), 0, WASH_Z) for q in pegs]
    return union(m)


@solid
def wash_line_a():
    """A line of washing: two sheets, a work shirt, a pair of overalls and a towel, with the prop under it."""
    return _line([("sheet", -23.0, -12.6), ("shirt", -7.0), ("overalls", 0.0), ("towel", 7.6), ("sheet", 12.4, 23.0)])


@solid
def wash_line_b():
    """The other line: long johns, a dress, shirts and towels round a sheet."""
    return _line([("towel", -21.4), ("union", -15.4), ("dress", -7.6), ("sheet", -2.2, 9.0), ("shirt", 14.6), ("towel", 21.6)])


@solid
def wash_bench():
    """The washing bench: two tubs, the wringer clamped between them, a scrubbing board and a bar of soap."""
    m = [box([-8.6, -3.0, 5.6], [8.6, 3.0, 6.6])]
    f = poly([(-3.1, 0), (3.1, 0), (2.5, 5.8), (-2.5, 5.8)]) - circle((0, 0.4), 1.0, 24)                           # plank ends, arched at the foot
    for x in (-7.2, 0.0, 7.2):
        m.append(along_x(f, x - 0.8, x + 0.8))
        m.append(M.hull(box([x - 0.8, -2.4, 3.6], [x + 0.8, 2.4, 3.7]) + box([x - 2.6, -2.4, 5.6], [x + 2.6, 2.4, 5.7])))
    m += [box([-9.0, -4.0 + 1.62 * k, 0], [9.0, -2.52 + 1.62 * k, 0.7]) for k in range(5)] + [box([x - 0.7, -4.0, 0], [x + 0.7, 3.9, 0.5]) for x in (-7.2, 0, 7.2)]     # duckboards under it
    for x, r in ((-4.9, 3.3), (4.9, 3.3)):                                       # galvanised tubs, water in one, suds in the other
        m.append(rev_z([(0, 6.5), (r - 0.65, 6.5), (r - 0.35, 8.2), (r - 0.1, 8.3), (r - 0.1, 8.7), (r - 0.25, 8.8), (r - 0.05, 10.0), (r + 0.15, 10.2), (r + 0.15, 10.7), (r - 0.45, 10.7), (r - 0.65, 10.0), (0, 10.0)], 48).translate([x, 0, 0]))
        m += [M.hull(box([x - 0.7, s * (r - 0.4) - 0.3, 8.9], [x + 0.7, s * (r - 0.4) + 0.3, 9.0]) + box([x - 0.8, s * (r + 0.35) - 0.3, 9.7], [x + 0.8, s * (r + 0.35) + 0.3, 10.2])) for s in (-1, 1)]
    rng = np.random.default_rng(8)
    m += [M.sphere(float(q), 12).translate([4.9 + a, b, 10.0]) for a, b, q in [(*polar(rng.uniform(0, 1.9), rng.uniform(0, 360)), rng.uniform(0.45, 0.8)) for _ in range(16)]]
    m.append(M.hull(box([-6.4, 0.6, 9.2], [-3.4, 1.0, 9.3]) + box([-6.4, 1.7, 13.0], [-3.4, 2.1, 13.1])))           # the scrubbing board leaning in its tub
    m += [cyl_x(-6.0, -3.8, 0.98 + 0.18 * k, 10.5 + 0.62 * k, 0.22, 10) for k in range(4)]
    m.append(box([-1.1, -2.2, 6.5], [1.1, 2.2, 8.4]))                             # the wringer: frame, two rolls, crank
    m += [box([-0.8, s * 2.2 - 0.5, 6.5], [0.8, s * 2.2 + 0.5, 12.6]) for s in (-1, 1)]
    m += [cyl_y(-2.0, 2.0, 0, 9.3, 0.95, 24), cyl_y(-2.0, 2.0, 0, 11.1, 0.95, 24), box([-0.5, -1.9, 8.3], [0.5, 1.9, 8.8]), box([-0.7, -2.7, 12.2], [0.7, 2.7, 12.9])]
    m += [M.hull(box([-0.6, s * 1.6 - 0.1, 11.8], [0.6, s * 1.6 + 0.1, 12.3]) + box([-0.6, s * 2.0 - 0.1, 11.2], [0.6, s * 2.0 + 0.1, 12.3])) for s in (-1, 1)]
    m.append(M.hull(box([-0.35, -3.3, 10.9], [0.35, -2.6, 11.4]) + box([-0.35, -3.3, 13.6], [0.35, -2.6, 14.1])))
    m.append(box([-0.35, -3.3, 9.6], [0.35, -2.5, 14.1]) - box([-9, -9, 0], [9, 9, 9.0]))
    m.append(M.hull(box([-0.35, -3.3, 10.2], [0.35, -2.6, 10.3]) + box([-0.35, -2.75, 9.6], [0.35, -2.6, 9.7])))
    return union(m)


# ------------------------------------------------------------------ the kitchen garden
def _bed(L, W, rows):
    """A raised, raked bed: the furrows between its rows."""
    base = ext_z(rrect(-L / 2, -W / 2, L / 2, W / 2, 1.0), 0, SOIL_Z)
    return base - union([along_x(poly([(y - 0.45, SOIL_Z + 0.1), (y, SOIL_Z - 0.4), (y + 0.45, SOIL_Z + 0.1)]), -L / 2 + 0.8, L / 2 - 0.8) for y in rows])


def _cabbage(r, seed):
    rng = np.random.default_rng(seed)
    m = [M.sphere(0.66 * r, 14).translate([0, 0, 0.62 * r])]
    for ring, (n, tilt, q) in enumerate(((6, 38, 1.05), (5, 58, 0.85))):
        for k in range(n):
            a = 360.0 * (k + 0.5 * ring) / n + rng.uniform(-8, 8)
            leaf = M.hull_points([(0.05, 0, 0.0), (0.4 * q * r, 0.42 * r, 0.0), (0.4 * q * r, -0.42 * r, 0.0), (1.12 * q * r, 0.3 * r, 0.0), (1.12 * q * r, -0.3 * r, 0.0), (0.1, 0, 0.3), (0.6 * r, 0, 0.36), (1.15 * q * r, 0, 0.24)])
            m.append(leaf.rotate([0, -tilt, a]).translate([0, 0, 0.05]))
    return union(m) ^ box([-9, -9, 0], [9, 9, 9])


@solid
def bed_greens():
    """A bed of cabbages, lettuces, onions and carrots."""
    L, W = 40.0, 17.0
    m = [_bed(L, W, (-4.2, 0.0, 4.2))]
    rng = np.random.default_rng(12)
    z = SOIL_Z - 0.02
    m += [_cabbage(rng.uniform(1.65, 1.95), k).translate([-17.0 + 4.85 * k, -6.2, z]) for k in range(8)]
    m += [_cabbage(rng.uniform(1.15, 1.35), 20 + k).translate([-17.8 + 3.24 * k, -2.1, z]) for k in range(12)]
    for k in range(17):                                                          # onions: three or four spears each
        x = -18.0 + 2.25 * k
        for q in range(4):
            a = 90 * q + rng.uniform(-25, 25)
            m.append(rod((x, 2.1, z), (x + 0.85 * math.cos(math.radians(a)), 2.1 + 0.85 * math.sin(math.radians(a)), z + rng.uniform(2.1, 2.8)), 0.36, 0.2, 7))
    for k in range(15):                                                          # carrot tops
        x = -17.8 + 2.54 * k
        for q in range(7):
            a = 360 * q / 7 + rng.uniform(-15, 15)
            m.append(rod((x, 6.3, z), (x + 0.95 * math.cos(math.radians(a)), 6.3 + 0.95 * math.sin(math.radians(a)), z + rng.uniform(1.2, 1.7)), 0.34, 0.28, 7))
        m.append(rod((x, 6.3, z), (x, 6.3, z + 1.9), 0.4, 0.3, 7))
    return union(m)


@solid
def bed_beans():
    """A bed of runner beans up their tepees, with staked tomatoes along the front."""
    L, W = 40.0, 17.0
    m = [_bed(L, W, (-3.0,))]
    rng = np.random.default_rng(5)
    z = SOIL_Z - 0.02
    for x in (-14.0, -4.7, 4.7, 14.0):                                           # four-pole tepees, the vines up them
        m.append(M.cylinder(2.9, 0.9, 0.55, 12).translate([x, 2.7, z + 12.2]))                                 # the knot where they are tied, solid
        for k in range(5):
            a = 72.0 * k + 18
            p0, p1 = np.array([x + 3.3 * math.cos(math.radians(a)), 2.7 + 3.3 * math.sin(math.radians(a)), z]), np.array([x + 0.2 * math.cos(math.radians(a)), 2.7 + 0.2 * math.sin(math.radians(a)), z + 15.0])
            m.append(rod(tuple(p0), tuple(p1), 0.55, 0.45, 8))
            m.append(rod(tuple(p1), tuple(p1 + (p1 - p0) * 0.12), 0.42, 0.32, 8))
            for q in range(17):                                                  # leaves, each on the pole, larger low down
                t = 0.03 + 0.056 * q
                c = p0 + (p1 - p0) * t
                b = math.radians(a + 97 * q)
                r = 0.95 - 0.4 * t
                off = np.array([math.cos(b), math.sin(b), 0.0]) * 0.5
                m.append(M.hull(M.sphere(0.4, 7).translate(list(c)) + M.sphere(1.0, 8).scale([r, r, 0.5 * r]).translate(list(c + off + [0, 0, 0.75]))))
    for k in range(8):                                                           # tomatoes on stakes
        x, y = -16.8 + 4.8 * k, -5.8
        m.append(box([x - 0.45, y - 0.45, z], [x + 0.45, y + 0.45, z + 7.6]))
        for q in range(9):
            a, h = 137.5 * q, 0.3 + 0.62 * q
            r = 1.05 * (1 - 0.45 * q / 9)
            m.append(M.hull(rod((x, y, z + h), (x, y, z + h + 0.2), 0.45, None, 7) + M.sphere(1.0, 9).scale([0.7 * r + 0.1, 0.7 * r + 0.1, 0.55 * r]).translate([x + 0.95 * r * math.cos(math.radians(a)), y + 0.95 * r * math.sin(math.radians(a)), z + h + 1.0])))
    return union(m)


# ------------------------------------------------------------------ the outbuildings
@solid
def privy():
    """The privy: board and batten, the crescent in its door, a vent in each side. The roof is its own piece."""
    a, b, h0, h1 = 7.6, 8.0, 25.0, 29.0                                          # half width, half depth, back and front wall heights
    prof = poly([(-b, 0), (b, 0), (b, h0), (-b, h1)])
    m = [along_x(prof, -a, a) - along_x(poly([(-b + 1.4, 1.2), (b - 1.4, 1.2), (b - 1.4, h0 - 9.0), (0, h0 - 1.8), (-b + 1.4, h0 - 9.0)]), -a + 1.4, a - 1.4)]
    for x in np.arange(-a + 0.4, a, 2.4):                                        # battens
        m += [box([x - 0.32, b - 0.1, 0], [x + 0.32, b + 0.35, h0]) ^ along_x(prof.offset(0.5, JoinType.Miter), -a, a) ^ box([-20, -20, 0], [20, 20, h0])]
        if abs(x) > 5.2:
            m.append(box([x - 0.32, -b - 0.35, 0], [x + 0.32, -b + 0.1, h1 - 0.1]))
    for s in (-1, 1):
        for y in np.arange(-b + 0.4, b, 2.533):
            x0, x1 = sorted((s * (a - 0.1), s * (a + 0.35)))
            m.append(box([x0, y - 0.32, 0], [x1, y + 0.32, 40]) ^ along_x(prof, -20, 20))
    m += [box([-a - 0.6, -b - 0.6, 0], [a + 0.6, b + 0.6, 1.0]), box([-4.8, -b - 3.0, 0], [4.8, -b, 1.4])]         # sill, step
    dx, dz = 4.4, 22.6                                                           # the door, its frame, battens, strap hinges, latch
    fr = cs_union([rrect(-dx - 0.9, 1.0, dx + 0.9, dz + 1.0, 0.1) - rrect(-dx, 1.0, dx, dz, 0.1)])
    m.append(along_y(fr, -b - 0.6, -b + 0.1))
    boards = cs_union([CS.square((1.62, dz - 1.3)).translate((-dx + 0.15 + 1.75 * k, 1.2)) for k in range(5)])
    m.append(along_y(boards, -b - 0.3, -b + 0.1))
    m += [M.hull(along_y(CS.square((2 * dx - 0.6, 1.3)).translate((-dx + 0.3, z)), -b - 0.55, -b) + along_y(CS.square((2 * dx - 0.6, 0.2)).translate((-dx + 0.3, z - 0.4)), -b - 0.2, -b)) for z in (4.0, 17.4)]
    m.append(along_y(bar((-dx + 0.7, 5.0), (dx - 0.7, 17.6), 1.1), -b - 0.5, -b))
    m.append(M.hull(M.sphere(0.45, 10).translate([dx - 0.9, -b - 0.75, 11.0]) + M.sphere(0.3, 8).translate([dx - 0.9, -b, 10.4])))
    moon = circle((0, 20.0), 1.35, 32) - circle((0.75, 20.2), 1.15, 32)
    vents = [along_x(poly([(y - 0.7, h0 - 6.0), (y + 0.7, h0 - 6.0), (y + 0.7, h0 - 4.0), (y, h0 - 3.3), (y - 0.7, h0 - 4.0)]), -20, 20) for y in (-1.6, 1.6)]
    return union(m) - along_y(moon, -b - 3, -b + 2.0) - union(vents)


@solid
def privy_roof():
    """The privy's plank roof with its vent pipe collar; it lies on the sloping tops of the walls."""
    a, b = 9.0, 10.2
    m = [box([-a, -b, 0], [a, b, 1.0])]
    for k in range(9):                                                           # shakes, course over course
        y0 = -b + 2.27 * k
        m.append(M.hull(box([-a, y0, 0.9], [a, y0 + 0.2, 1.75]) + box([-a, y0 + 2.27, 0.9], [a, y0 + 2.3, 1.15])))
    rng = np.random.default_rng(4)
    cut = []
    for k in range(9):
        y0, x = -b + 2.27 * k, -a + rng.uniform(0.6, 1.4)
        while x < a - 0.4:
            cut.append(box([x - 0.09, y0 - 0.05, 1.15], [x + 0.09, y0 + 2.0, 3]))
            x += rng.uniform(0.95, 1.7)
    return union(m) - union(cut) + rev_z([(0, 0.5), (1.5, 0.5), (1.5, 1.9), (1.0, 2.3), (1.0, 6.4), (1.45, 6.85), (1.45, 7.3), (0, 8.3)], 28).translate([5.2, 6.0, 0])


@solid
def dog_house():
    """A clapboard dog house with its owner lying half out of the door."""
    a, b, h = 6.2, 7.6, EAVE_Z
    ridge = h + 6.6
    m = [box([-a, -b, 0], [a, b, h + 0.02])]
    m += [M.hull(box([-a - 0.28, -b - 0.28, 1.13 + 1.3 * k], [a + 0.28, b + 0.28, 1.18 + 1.3 * k]) + box([-a - q, -b - q, z + 1.3 * k], [a + q, b + q, z + 0.05 + 1.3 * k])) for k in range(4) for q, z in ((0.03, 0.9), (0.02, 2.12))]
    m.append(box([-a - 0.4, -b - 0.4, 0], [a + 0.4, b + 0.4, 0.9]))
    roof = poly([(-a - 0.3, h), (a + 0.3, h), (a + 1.4, h + 0.75), (a + 1.4, h + 1.5), (0, ridge + 0.9), (-a - 1.4, h + 1.5), (-a - 1.4, h + 0.75)])
    m.append(along_y(roof, -b - 0.2, b + 0.2))
    m.append(M.hull(along_y(poly([(-a, h), (a, h), (0, ridge - 0.2)]), -b, b)))
    face = cs_union([bar((-a - 1.2, h + 1.0), (0, ridge + 0.3), 1.2), bar((a + 1.2, h + 1.0), (0, ridge + 0.3), 1.2)]) ^ poly([(-9, h), (9, h), (9, 30), (-9, 30)])
    m += [along_y(face, -b - 0.8, -b), along_y(face, b, b + 0.8)]
    for s in (-1, 1):                                                            # shingle courses
        d = np.array([-(a + 1.4), ridge + 0.9 - h - 1.5]); d = d / np.linalg.norm(d)
        n = np.array([d[1], -d[0]])
        for k in range(6):
            p = np.array([a + 1.4, h + 1.5]) + d * 1.58 * k
            q = p + d * 1.58
            m.append(along_y(poly([(s * v[0], v[1]) for v in (p - n * 0.2, p + n * 0.38, q + n * 0.02, q - n * 0.2)]), -b - 0.8, b + 0.8))
    m.append(box([-0.8, -b - 0.8, ridge + 0.6], [0.8, b + 0.8, ridge + 1.35]))
    door = cs_union([CS.square((5.6, 4.2)).translate((-2.8, 0.9)), circle((0, 4.6), 2.8, 40)]) ^ CS.square((9, 6.9)).translate((-4.5, 0.0))
    body = union(m) - along_y(door, -b - 3, 2.0)
    fr = along_y((door.offset(0.75, JoinType.Round) - door) ^ poly([(-9, 0.9), (9, 0.9), (9, h - 0.01), (-9, h - 0.01)]), -b - 0.7, -b + 0.1)
    name = along_y(rrect(-2.6, h + 1.4, 2.6, h + 2.9, 0.3), -b - 0.6, -b + 0.1) + M.hull(along_y(rrect(-2.6, h + 1.4, 2.6, h + 1.5, 0.02), -b - 0.6, -b) + along_y(rrect(-2.6, h + 0.85, 2.6, h + 0.9, 0.02), -b - 0.05, -b))
    y = -b                                                                       # the dog: chest and paws out over the sill, chin up
    dog = [box([-3.4, -b - 6.0, 0], [3.4, -b + 0.2, 0.6]), chain([(0, 0.8, 2.2, 1.7), (0, y + 1.0, 2.4, 1.75), (0, y - 1.2, 2.5, 1.55)], 24)]
    dog += [chain([(s * 1.1, y - 0.6, 1.4, 0.85), (s * 1.2, y - 3.4, 1.15, 0.65), (s * 1.2, y - 4.4, 1.1, 0.7)], 16) for s in (-1, 1)]
    dog += [chain([(0, y - 1.0, 2.8, 1.3), (0, y - 1.9, 4.0, 1.25)], 22), M.sphere(1.35, 24).translate([0, y - 2.3, 4.5]), chain([(0, y - 3.0, 4.15, 0.85), (0, y - 4.4, 4.0, 0.62)], 18), M.sphere(0.36, 10).translate([0, y - 4.95, 4.25])]
    dog += [M.hull(box([-0.6, y - 4.5, 3.5], [0.6, y - 3.0, 3.6]) + box([-0.6, y - 1.9, 1.2], [0.6, y - 1.7, 1.3]))]
    dog += [chain([(s * 0.95, y - 2.1, 5.4, 0.5), (s * 1.35, y - 2.3, 4.9, 0.5), (s * 1.25, y - 2.5, 4.35, 0.45)], 12) for s in (-1, 1)]
    return union([body, fr, name] + dog) + rev_z([(0, 0), (1.5, 0), (1.75, 0.9), (1.35, 0.9), (1.2, 0.5), (0, 0.5)], 24).translate([4.6, -b - 1.6, 0])


@solid
def wood_pile():
    """A quarter cord of split stove wood stacked between two pairs of stakes, bark up on the top row."""
    rng = np.random.default_rng(21)
    L, D = 30.0, 5.4
    m = []
    z, row = 0.0, 0
    while z < 11.0:
        h = rng.uniform(1.95, 2.35)
        x = -L / 2 + rng.uniform(0, 0.5)
        while x < L / 2 - 1.2:
            w = min(rng.uniform(1.9, 3.0), L / 2 - x)
            kind = rng.integers(0, 4)
            if kind == 0:
                s = circle((x + w / 2, z + h / 2), min(w, h) / 2, 18).scale((1.0, 1.0))
                s = s + poly([(x + 0.4, z), (x + w - 0.4, z), (x + w - 0.5, z + 0.6), (x + 0.5, z + 0.6)])
            elif kind == 1:
                s = poly([(x, z), (x + w, z), (x + w * 0.85, z + h * 0.7), (x + w * 0.45, z + h), (x + w * 0.1, z + h * 0.62)])
            elif kind == 2:
                s = poly([(x, z + h * 0.45), (x + w * 0.5, z), (x + w, z + h * 0.4), (x + w * 0.9, z + h), (x + w * 0.1, z + h)]) + poly([(x + 0.3, z), (x + w - 0.3, z), (x + w - 0.2, z + 0.6), (x + 0.2, z + 0.6)])
            else:
                s = poly([(x, z), (x + w, z), (x + w, z + h * 0.9), (x + w * 0.2, z + h)])
            s = s.offset(-0.11, JoinType.Round)
            y0, y1 = -D / 2 - rng.uniform(-0.25, 0.3), D / 2 + rng.uniform(-0.25, 0.3)
            m.append(M.hull(along_y(s, y0, y1)))
            x += w
        z += h
        row += 1
    top = z
    m.append(box([-L / 2, -D / 2 + 0.5, 0], [L / 2, D / 2 - 0.5, top - 0.2]))       # the pile's body, the ends of the logs standing out of it
    for k in range(10):                                                          # the last row, bark up
        x = -L / 2 + 1.6 + (L - 3.2) * k / 9
        m.append(M.hull(along_y(poly([(x - 1.35, top - 0.5), (x + 1.35, top - 0.5), (x + 1.0, top + 0.6), (x, top + 1.15), (x - 1.0, top + 0.6)]), -D / 2 - rng.uniform(-0.2, 0.3), D / 2 + rng.uniform(-0.2, 0.3))))
    for s in (-1, 1):
        m += [box([s * (L / 2 + 0.5) - 0.7, y - 0.7, 0], [s * (L / 2 + 0.5) + 0.7, y + 0.7, top + 2.6]) for y in (-1.7, 1.7)]
    return union(m)


@solid
def rain_barrel():
    """A rain barrel on its stand, a wooden lid, a brass tap, and the watering can filled beside it."""
    m = [box([-3.9, -3.9, 0], [3.9, 3.9, 0.6]), box([-3.5, -3.5, 0.5], [3.5, 3.5, 4.0]) - union([f(poly([(-2.5, 0.9), (2.5, 0.9), (2.5, 1.0), (0, 3.5), (-2.5, 1.0)]), -9, 9) for f in (along_x, along_y)])]
    prof = smooth([(2.75, 4.0), (3.3, 7.2), (3.42, 8.8), (3.3, 10.4), (2.8, 13.6)], 5)
    b = rev_z([(0, 3.9), (2.75, 3.9)] + prof + [(0, 13.6)], 48)
    staves = union([box([3.05, -0.09, 0], [9, 0.09, 30]).rotate([0, 0, 15.0 * k]) for k in range(24)]) ^ rev_z([(q - 0.18, z) for q, z in prof] + [(9, 13.6), (9, 4.0)], 48)
    m.append(b - staves)
    for z in (4.6, 6.6, 10.6, 12.4):                                             # hoops
        r = float(np.interp(z + 0.4, [q[1] for q in prof], [q[0] for q in prof]))
        m.append(rev_z([(r - 0.5, z - 0.2), (r + 0.05, z), (r + 0.17, z + 0.12), (r + 0.17, z + 0.75), (r - 0.5, z + 0.75)], 48))
    lid = rev_z([(0, 13.5), (2.9, 13.5), (3.05, 13.7), (3.05, 14.4), (0, 14.4)], 48) - union([box([x - 0.09, -9, 14.15], [x + 0.09, 9, 15]) for x in (-1.8, -0.6, 0.6, 1.8)])
    m += [lid, box([-2.3, -0.5, 14.3], [2.3, 0.5, 14.9])]
    m.append(M.hull(M.sphere(0.5, 12).translate([0, -3.1, 5.9]) + M.sphere(0.42, 12).translate([0, -4.3, 6.1])) + M.hull(box([-0.35, -4.0, 6.3], [0.35, -3.6, 6.4]) + box([-0.75, -4.05, 7.1], [0.75, -3.55, 7.3])) + M.hull(M.sphere(0.4, 10).translate([0, -3.0, 4.9]) + M.sphere(0.4, 10).translate([0, -4.3, 6.0])))
    can = [rev_z([(0, 0), (1.75, 0), (1.6, 3.0), (1.75, 3.15), (1.75, 3.5), (1.2, 3.5), (1.05, 3.0), (0, 3.0)], 32).translate([5.6, -1.2, 0]), box([3.0, -3.2, 0], [7.4, 1.0, 0.4]),
           rod((5.6, -2.6, 0.9), (5.6, -5.2, 3.7), 0.45, 0.38, 10), rev_z([(0, 0), (0.4, 0), (0.95, 0.6), (0.95, 0.85), (0, 0.85)], 18).rotate([43, 0, 0]).translate([5.6, -5.1, 3.6])]
    can.append(along_x(circle((-1.2, 3.2), 1.75, 30) - circle((-1.2, 3.2), 1.15, 30), 5.25, 5.95) ^ box([-20, -20, 3.2], [20, 20, 20]))
    return union(m + can)


@solid
def sand_box():
    """A sandbox with corner seats, a castle with its moat, a pail and a shovel."""
    a = 9.0
    m = [box([-a, -a, 0], [a, a, SAND_Z]) - box([-a + 1.1, -a + 1.1, 1.2], [a - 1.1, a - 1.1, 9])]
    m += [box([-a - 0.2, s * (a - 0.45) - 0.45, 0], [a + 0.2, s * (a - 0.45) + 0.65, SAND_Z - 0.01]) for s in (-1, 1)]
    o = a + 0.2
    for sx in (-1, 1):                                                           # a seat across each corner, coved out from the walls
        for sy in (-1, 1):
            st = poly([(sx * o, sy * o), (sx * (a - 5.6), sy * o), (sx * (a - 5.6), sy * (a - 1.1)), (sx * (a - 1.1), sy * (a - 5.6)), (sx * o, sy * (a - 5.6))])
            lo = poly([(sx * a, sy * a), (sx * (a - 4.6), sy * a), (sx * a, sy * (a - 4.6))])
            m += [M.hull(ext_z(lo, 1.0, 1.1) + ext_z(st, SAND_Z - 0.05, SAND_Z)), ext_z(st, SAND_Z - 0.01, SAND_Z + 0.8)]
    rng = np.random.default_rng(3)                                               # the sand, heaped, with rake marks
    m += [M.sphere(1.0, 16).scale([rng.uniform(2.0, 3.2), rng.uniform(1.6, 2.6), rng.uniform(0.4, 0.8)]).translate([rng.uniform(-5, 5), rng.uniform(-5, 5), 1.15]) for _ in range(9)]
    keep = [box([-2.0, -1.6, 1.1], [1.6, 2.0, 2.0])] + [rev_z([(0, 1.1), (0.85, 1.1), (0.72, SAND_Z - 0.02), (0, SAND_Z - 0.02)], 16).translate([x, y, 0]) for x, y in ((-2.0, -1.6), (1.6, -1.6), (-2.0, 2.0), (1.6, 2.0), (-0.2, 0.2))]
    m += keep
    pail = rev_z([(0, 0), (1.0, 0), (1.35, 2.2), (1.5, 2.3), (1.5, 2.6), (1.0, 2.6), (0.85, 2.0), (0, 2.0)], 24).translate([a - 2.3, a - 2.3, SAND_Z + 0.75])
    sh = ext_z(cs_union([bar((-7.8, -7.6), (-5.6, -7.6), 0.6), poly([(-5.8, -8.3), (-4.6, -8.2), (-4.1, -7.6), (-4.6, -7.0), (-5.8, -6.9)])]), SAND_Z + 0.75, SAND_Z + 1.35)
    return union(m + [pail, sh])


def yard_chair():
    """A slatted garden chair with a fan back and wide arms."""
    side = cs_union([bar((-3.6, 0), (-3.6, 5.3), 1.1), poly([(-4.1, 3.9), (-3.0, 3.9), (4.7, 0.5), (4.7, 0), (3.0, 0), (-4.1, 3.0)])])
    m = [along_x(side ^ CS.square((20, 20)).translate((-10, 0)), s * 2.85 - 0.55, s * 2.85 + 0.55) for s in (-1, 1)]
    m.append(along_x(poly([(-4.1, 3.0), (-4.1, 3.95), (-3.2, 4.0), (2.6, 1.95), (2.6, 1.0), (1.7, 1.0)]), -2.9, 2.9) - union([along_x(poly([(-4.4 + 1.12 * k, 9), (-4.4 + 1.12 * k, 3.72 - 0.35 * (1.12 * k - 1.2) - 0.05), (-4.2 + 1.12 * k, 3.65 - 0.35 * (1.12 * k - 1.2) - 0.05), (-4.2 + 1.12 * k, 9)]), -2.7, 2.7) for k in range(1, 6)]))
    fan = cs_union([bar((0.75 * (k - 2), 0), (1.18 * (k - 2), 9.6 - 0.34 * (k - 2) ** 2), 1.0) for k in range(5)]) + CS.square((4.4, 1.0)).translate((-2.2, 3.0)) + CS.square((5.0, 0.9)).translate((-2.5, 6.4))
    back = fan.extrude(0.9).rotate([90, 0, 0]).rotate([-24, 0, 0]).translate([0, 1.9, 0.9])                       # leaning back
    m += [back ^ box([-9, -9, 0], [9, 20, 20])]
    m += [M.hull(box([s * 2.2 - 0.5, 1.0, 0], [s * 2.2 + 0.5, 3.6, 0.6]) + box([s * 2.2 - 0.5, 1.7, 2.0], [s * 2.2 + 0.5, 2.8, 2.1])) for s in (-1, 1)]
    for s in (-1, 1):                                                            # the arms, held from below at 45 degrees
        m.append(M.hull(box([s * 3.1 - 0.95, -4.7, 5.6], [s * 3.1 + 0.95, 4.2, 6.2]) + box([s * 3.1 - 0.5, -4.2, 5.1], [s * 3.1 + 0.5, 3.7, 5.2])))
        m.append(along_x(poly([(3.7, 5.3), (-3.6, 5.3), (-3.6, 4.6), (0.2, 1.4), (1.5, 1.4)]), s * 2.85 - 0.45, s * 2.85 + 0.45) - along_x(circle((-0.4, 4.0), 0.75, 20), -9, 9))
    return union(m)


@solid
def patio():
    """Two slatted chairs and a round table with a pitcher and glasses, on a patch of flagstones."""
    rng = np.random.default_rng(19)
    W, D = 13.4, 7.2
    pad = ext_z(cs_union([rrect(-W, -D, W, D, 1.2), rrect(-9.5, -D - 0.9, 7.0, D + 0.7, 1.5)]), 0, PATIO_Z)
    pts = [(x + rng.uniform(-0.9, 0.9), y + rng.uniform(-0.8, 0.8)) for x in np.arange(-16, 17, 4.2) for y in np.arange(-10, 11, 3.9)]
    joints = []                                                                  # crazy paving: the lines midway between neighbouring stones
    for p in pts:
        cell = CS.square((60, 60)).translate((-30, -30))
        for q in pts:
            d = math.hypot(q[0] - p[0], q[1] - p[1])
            if 0 < d < 11:
                n, mid = ((q[0] - p[0]) / d, (q[1] - p[1]) / d), ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
                t = (-n[1], n[0])
                cell = cell ^ poly([(mid[0] + 40 * t[0], mid[1] + 40 * t[1]), (mid[0] - 40 * t[0], mid[1] - 40 * t[1]), (mid[0] - 40 * t[0] - 40 * n[0], mid[1] - 40 * t[1] - 40 * n[1]), (mid[0] + 40 * t[0] - 40 * n[0], mid[1] + 40 * t[1] - 40 * n[1])])
        joints.append(cell.offset(-0.13, JoinType.Miter))
    m = [pad - ext_z(CS.square((60, 60)).translate((-30, -30)) - cs_union(joints), PATIO_Z - 0.3, 9)]
    c = yard_chair()
    m += [c.rotate([0, 0, a]).translate([x, 0.6, PATIO_Z - 0.02]) for x, a in ((-8.3, 16), (8.3, -16))]
    z = PATIO_Z - 0.02
    m.append(rev_z([(0, z), (1.9, z), (1.7, z + 0.6), (1.1, z + 1.2), (1.05, z + 2.6), (2.7, z + 4.4), (2.7, z + 5.1), (0, z + 5.1)], 40))
    m.append(rev_z([(0, z + 5.0), (0.75, z + 5.0), (0.95, z + 5.8), (0.6, z + 6.8), (0.8, z + 7.4), (0, z + 7.4)], 20).translate([-0.4, 0.8, 0]) + M.hull(box([0.3, 0.55, z + 5.7], [0.5, 1.05, z + 7.0]) + box([1.0, 0.55, z + 6.3], [1.15, 1.05, z + 6.8])))
    m += [rev_z([(0, z + 5.0), (0.45, z + 5.0), (0.55, z + 6.2), (0, z + 6.2)], 14).translate([x, y, 0]) for x, y in ((-1.3, -1.1), (1.2, -1.0))]
    return union(m)


@solid
def barbecue():
    """A brick barbecue: firebox, chimney, the grate with the steaks on, and a shelf each side."""
    m = [box([-9.4, -4.6, 0], [9.4, 4.6, 0.6])]
    m += [box([-8.8, -4.0, 0.5], [8.8, 4.0, 9.4]) - box([-3.2, -9, 1.6], [3.2, 2.6, 5.4]) - along_y(poly([(-3.2, 5.39), (3.2, 5.39), (0, 7.2)]), -9, 2.6)]
    m.append(box([-3.6, 0.8, 9.3], [3.6, 4.0, 13.4]) + M.hull(box([-3.6, 0.8, 13.3], [3.6, 4.0, 13.4]) + box([-2.2, 1.4, 16.6], [2.2, 4.0, 16.7])) + box([-2.2, 1.4, 16.6], [2.2, 4.0, 22.0]) + M.hull(box([-2.2, 1.4, 21.6], [2.2, 4.0, 21.7]) + box([-2.8, 0.8, 22.2], [2.8, 4.6, 23.2])))
    wall = union(m)
    cut = []
    z, k = 0.6, 0
    while z < 21.4:                                                              # courses and joints, all round
        cut.append(box([-20, -20, z + 0.82], [20, 20, z + 1.0]))
        hx, y0, y1 = (8.3, -3.5, 3.5) if z < 9.0 else ((3.1, 1.3, 3.5) if z < 13.2 else (1.7, 1.9, 3.5))          # joints clear of the corners
        cut += [box([x - 0.09, -20, z], [x + 0.09, 20, z + 0.9]) for x in np.arange(-10 + (1.2 if k % 2 else 0), 10, 2.4) if abs(x) < hx]
        cut += [box([-20, y - 0.09, z], [20, y + 0.09, z + 0.9]) for y in np.arange(-6 + (1.2 if k % 2 else 0), 6, 2.4) if y0 < y < y1]
        z += 1.0
        k += 1
    keepin = (box([-8.62, -3.82, 0], [8.62, 3.82, 9.4])) + box([-3.42, 0.98, 9.2], [3.42, 3.82, 13.4]) + M.hull(box([-3.42, 0.98, 13.3], [3.42, 3.82, 13.4]) + box([-2.02, 1.58, 16.6], [2.02, 3.82, 16.7])) + box([-2.02, 1.58, 16.6], [2.02, 3.82, 30])
    out = [wall - (union(cut) - keepin)]
    out += [M.hull(box([x0 + q, -4.4 + q, z], [x1 - q, 4.4 - q, z + 0.05])  + box([x0, -4.4, 9.7], [x1, 4.4, 10.1])) for x0, x1 in ((-9.2, -3.5), (3.5, 9.2)) for q, z in ((0.4, 9.3),)]     # stone shelves
    out.append(box([-3.55, -4.2, 9.3], [3.55, 0.9, 9.6]))
    out += [box([-3.5, -4.0 + 0.72 * k, 9.5], [3.5, -3.68 + 0.72 * k, 9.95]) for k in range(7)] + [box([s * 3.2 - 0.35, -4.2, 9.5], [s * 3.2 + 0.35, 0.9, 9.95]) for s in (-1, 1)]
    st = smooth([(-1.0, -0.2), (-0.4, 0.75), (0.8, 0.6), (1.05, -0.3), (0.1, -0.75)], 4)
    out += [ext_z(poly(st).rotate(a).translate((x, y)), 9.6, 10.45) for x, y, a in ((-1.6, -2.7, 20), (1.2, -2.9, 160), (-0.5, -0.9, 80), (1.8, -0.7, 10))]
    out.append(rev_z([(0, 10.0), (1.5, 10.0), (1.75, 10.4), (0, 10.3)], 24).translate([6.0, -1.5, 0]))
    out.append(ext_z(cs_union([bar((-8.0, -2.4), (-5.2, 0.4), 0.55), circle((-4.9, 0.7), 0.7, 14)]), 10.0, 10.6))
    logs = [cyl_x(-2.6, 2.6, y, z, 0.62, 12) for y, z in ((-2.6, 2.15), (-1.2, 2.15), (0.2, 2.15), (-1.9, 3.1), (-0.5, 3.1))]
    return union(out + logs)


@solid
def martin_house():
    """A martin house on its post: two storeys of round doors, a gallery round each, a hipped roof with a ball on it."""
    m = [M.hull(box([-5.0, -5.0, 0], [5.0, 5.0, 0.6]) + box([-4.4, -4.4, 1.1], [4.4, 4.4, 1.2])), sq([(0, 0.8), (1.45, 0.8), (1.3, 25.0), (0, 25.0)])]
    m += [M.hull(box([-0.7, 1.0, 1.0], [0.7, 4.3, 1.1]) + box([-0.7, 0.8, 5.4], [0.7, 1.4, 5.5])).rotate([0, 0, 90 * k]) for k in range(4)]
    z0 = 24.8
    m.append(sq([(0, z0 - 3.1), (1.5, z0 - 3.1), (4.6, z0), (4.6, z0 + 0.7), (0, z0 + 0.7)]))                     # first gallery on its cove
    m.append(sq([(0, z0 + 0.6), (3.4, z0 + 0.6), (3.4, z0 + 3.9), (4.5, z0 + 5.0), (4.5, z0 + 5.6), (0, z0 + 5.6)]))
    m.append(sq([(0, z0 + 5.5), (3.4, z0 + 5.5), (3.4, z0 + 8.7), (4.7, z0 + 10.0), (4.7, z0 + 10.6), (0.7, z0 + 14.6), (0, z0 + 14.6)]))
    m.append(rev_z([(0, z0 + 14.3), (0.6, z0 + 14.3), (0.6, z0 + 14.9), (0.95, z0 + 15.5), (0.6, z0 + 16.2), (0.25, z0 + 17.4), (0, z0 + 17.4)], 18))
    for z in (z0 + 0.65, z0 + 5.55):                                             # low gallery rails
        r = 4.4
        m.append((box([-r, -r, z], [r, r, z + 0.75]) - box([-r + 0.5, -r + 0.5, z - 1], [r - 0.5, r - 0.5, z + 9])))
    holes = []
    for z in (z0 + 2.4, z0 + 7.2):
        for k in range(4):
            holes += [(along_y(circle((x, z), 0.72, 20) + poly([(x - 0.5, z + 0.5), (x + 0.5, z + 0.5), (x, z + 1.0)]), -9, -2.5)).rotate([0, 0, 90 * k]) for x in (-1.7, 1.7)]
    return union(m) - union(holes)


def scene_backyard():
    s = {}
    F._put(s, "soil", ext_z(rrect(-86, 14, -36, 58, 2.0), -0.6, 0.12))
    F._put(s, "path", ext_z(cs_union([stroke([(-20, -60), (-16, -30), (-8, -6), (4, 16), (24, 34), (50, 44)], 7.0), stroke([(-8, -6), (-30, 4), (-60, 8), (-84, 8)], 6.0)]), -0.6, 0.12))
    show_at(s, bed_greens(), "Cocoa Brown", (SOIL_Z, "Mistletoe Green"), -61, 25, 0.1, 0)
    show_at(s, bed_greens(), "Cocoa Brown", (SOIL_Z, "Mistletoe Green"), 0, 52, 0.1, 180)
    show_at(s, bed_beans(), "Cocoa Brown", (SOIL_Z, "Mistletoe Green"), -61, 46, 0.1, 0)
    p = privy()
    show_at(s, p, "Gray", None, 68, 42, 0, -20)
    F._put(s, "Dark Brown", privy_roof().rotate([math.degrees(math.atan2(-4.0, 16.0)), 0, 0]).translate([0, 0, 27.0]).rotate([0, 0, -20]).translate([68, 42, 0]))
    show_at(s, wash_line_a(), "White", (WASH_Z, "Marine Blue"), 26, -6, 0, 8, stand=True)
    show_at(s, wash_line_b(), "White", (WASH_Z, "Red"), 28, 10, 0, 8, stand=True)
    show_at(s, wash_bench(), "Gray", None, 74, 4, 0, -20)
    show_at(s, dog_house(), "Ivory White", (EAVE_Z, "Red"), -42, -16, 0, 20)
    for x, y, a in ((-14, 34, 4), (28, 54, 0)):
        show_at(s, wood_pile(), "Caramel", None, x if x > 0 else -14, y, 0, a)
    show_at(s, rain_barrel(), "Dark Brown", None, 86, 24, 0, 0)
    show_at(s, sand_box(), "Desert Tan", (SAND_Z, "Red"), 8, -36, 0, 12)
    show_at(s, barbecue(), "Brown", None, -72, -14, 0, 14)
    for x, y, a in ((-70, -38, 176), (48, -36, 8)):
        show_at(s, patio(), "Gray", (PATIO_Z, "Mistletoe Green"), x, y, 0, a)
    show_at(s, martin_house(), "Ivory White", None, -22, 14, 0, 10)
    return s


STANDINS = {"soil": ["#5E4630", 0.95, 0.0], "path": ["#A98F68", 0.95, 0.0]}
SCENES = {"backyard": scene_backyard}
