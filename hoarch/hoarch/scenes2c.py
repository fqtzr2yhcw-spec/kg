"""Scenery packs, second batch (SCENERY_BATCH2.md): city rooftops and the farmyard (the wharf and the construction
site are in scenes2c2). Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3: every
overhang 45 degrees or less (or 0.5 mm or less, or a short bridge), nothing floating, no sealed pockets, colour
changes on the 0.2 mm grid, at most one per piece. Generic hardware: no maker's, brand or town's marks."""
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
from .flatloads8b import ngon
from .locoengine import bolt_x, bolt_y, bolt_z, ext_z, rrect
from .scenes2 import show_at, sq

S2 = math.sqrt(2.0)


# ================================================================== helpers
def rod(p, q, r, seg=12):
    """A round rod between two points, its ends balls."""
    return M.batch_hull([M.sphere(r, seg).translate(list(p)), M.sphere(r, seg).translate(list(q))])


def beam(p, q, w, d):
    """A square strut from p to q, each end a small upright box w (x and y) by d (z)."""
    b = lambda c: box([c[0] - w / 2, c[1] - w / 2, c[2] - d / 2], [c[0] + w / 2, c[1] + w / 2, c[2] + d / 2])
    return M.batch_hull([b(p), b(q)])


def climb(z0, z1, w=4.6, pitch=3.2, rail=0.8, deep=0.9, first=1.6):
    """A ladder in the x-z plane, its back at y = 0, standing out to y = -deep: rungs a foot apart."""
    m = [box([min(s * w / 2, s * (w / 2 - rail)), -deep, z0], [max(s * w / 2, s * (w / 2 - rail)), 0.0, z1]) for s in (-1, 1)]
    m += [box([-w / 2 + 0.1, -deep * 0.5 - 0.28, z], [w / 2 - 0.1, -deep * 0.5 + 0.28, z + 0.55]) for z in np.arange(z0 + first, z1 - 0.6, pitch)]
    return union(m)


def pigeon(k=1.0, turn=0.0, up=0.0):
    """A pigeon (or a gull, larger) standing on z = 0, facing +x, on a stump of legs."""
    b = [chain([(0.75, 0, 0.95, 0.44), (0.0, 0, 0.86, 0.66), (-0.8, 0, 0.72, 0.5), (-1.7, 0, 0.62 + 0.3 * up, 0.24)], 14),
         chain([(0.7, 0, 0.95, 0.44), (0.98, 0, 1.55 + up, 0.34), (1.06, 0, 1.78 + up, 0.42)], 14),
         M.cylinder(0.6, 0.24, 0.05, 8).rotate([0, 100, 0]).translate([1.35, 0, 1.76 + up]),
         M.cylinder(0.75, 0.5, 0.4, 10).translate([0.05, 0, -0.15])]
    b += [M.hull(M.sphere(0.4, 10).scale([1.2, 0.6, 1]).translate([0.2, s * 0.5, 0.98]) + M.sphere(0.2, 8).translate([-1.25, s * 0.34, 0.82])) for s in (-1, 1)]
    return union(b).scale([k, k, k]).rotate([0, 0, turn])


# ================================================================== brickwork
BRICK, COURSE = 2.4, 0.8     # a brick and its joint: 8 in by 2 2/3 in


def _course(w, d, odd, e=0.0, rng=None, every=1):
    """One course of a w x d stack: bricks bonded round the corners, their end joints cut 0.2 wide."""
    a, b = w / 2 + e, d / 2 + e
    o = CS.square((2 * a, 2 * b)).translate((-a, -b))
    cut = []
    for L, H, face in ((w, b, 0), (w, b, 1), (d, a, 2), (d, a, 3)):
        head = odd ^ (face in (2, 3))
        xs = np.arange(-L / 2 + (BRICK / 2 if head else BRICK), L / 2 - 0.6, BRICK)
        if face in (1, 3):
            xs = -xs
        for x in xs:
            j = CS.square((0.2, 1.0)).translate((x - 0.1, H - 0.18))
            cut.append(j.rotate({0: 180, 1: 0, 2: 90, 3: 270}[face]))
        if rng is not None:                                                      # weathered faces, set back a hair
            for x in xs:
                if rng.uniform() < 0.16:
                    cut.append(CS.square((BRICK, 1.0)).translate((x, H - rng.uniform(0.07, 0.12))).rotate({0: 180, 1: 0, 2: 90, 3: 270}[face]) ^ o.offset(-0.3 + 0.3))
    return o - cs_union(cut)


def brickwork(w, d, z0, steps, seed=1, odd=False):
    """Courses of brick from z0 up, one for each offset in ``steps`` (0: the face; more: corbelled out), the mortar
    raked 0.18 back between them. w and d are 2.4 n + 1.2."""
    rng = np.random.default_rng(seed)
    out = []
    for k, e in enumerate(steps):
        z = z0 + COURSE * k
        out.append(ext_z(CS.square((w + 2 * e - 0.36, d + 2 * e - 0.36)).translate((-w / 2 - e + 0.18, -d / 2 - e + 0.18)), z - 0.01, z + 0.21))
        out.append(ext_z(_course(w, d, bool(k % 2) ^ odd, e, rng), z + 0.2, z + COURSE))
    return union(out)


def dentils(w, d, z, e0, e1):
    """A dentil course: every other header standing out from e0 to e1."""
    m = []
    for k in range(4):
        L, H = (w, d) if k % 2 == 0 else (d, w)
        n = int((L + 2 * e0) / 2.4)
        xs = (np.arange(n) - (n - 1) / 2) * 2.4
        m += [box([x - 0.6, H / 2, z + 0.2], [x + 0.6, H / 2 + e1, z + 0.81]).rotate([0, 0, 90 * k]) for x in xs]
    return m


# ================================================================== 3. city rooftops
RT_WOOD = 32.0               # the tank and the cooling tower: wood below, their tops gray above
RT_BRICK = 22.4              # chimneys: 28 courses of brick, the clay pots above
RT_LOFT = 20.0               # the pigeon loft: walls below, roof and birds above
RT_GLASS = 0.8               # skylight lids: glass below, painted bars above
TK_R = 16.0
LEG = 10.0                   # the tower's legs, half apart at the top


@solid
def water_tank():
    """A wooden roof tank: 56 staves, iron hoops set closer toward the bottom where the water presses hardest, each
    with its draw lugs, a twelve-sided boarded roof with its hatch and vent, the ladder up the side and over the eave,
    the overflow."""
    R, H = TK_R, RT_WOOD
    parts = [M.cylinder(H + 0.01, R, R, 224) - union([box([R - 0.24, -0.11, -1], [R + 1, 0.11, H - 0.01]).rotate([0, 0, 360.0 * k / 56]) for k in range(56)])]
    zs = [1.4, 3.1, 4.9, 6.8, 8.9, 11.2, 13.8, 16.7, 19.9, 23.4, 27.1, 30.7]
    for i, z in enumerate(zs):
        parts.append(rev_z([(R - 0.4, z - 0.42), (R - 0.02, z - 0.42), (R + 0.4, z), (R + 0.4, z + 0.28), (R + 0.2, z + 0.42), (R - 0.4, z + 0.42)], 224))
        for a in (20.0 + 37.0 * i, 200.0 + 37.0 * i):                            # draw lugs, turned round the tank hoop by hoop
            if min(abs((a + 90 + 180) % 360 - 180), 999) < 14:
                a += 26
            lug = M.hull_points([(x, y, q) for y in (-0.75, 0.75) for x, q in ((R - 0.3, z - 0.95), (R + 0.85, z - 0.1), (R + 0.85, z + 0.35), (R - 0.3, z + 0.6))])
            nuts = [M.hull_points([(x, y, q) for y in (s * 0.6, s * 1.35) for x, q in ((R - 0.2, z - 0.7), (R + 0.6, z - 0.0), (R + 0.6, z + 0.3), (R - 0.2, z + 0.45))]) for s in (-1, 1)]
            parts.append(union([lug] + nuts).rotate([0, 0, a]))
    body = union(parts)
    ze = H + 1.5                                                                 # the eave
    slope = 9.2 / 16.4
    roof = [sq([(0, H - 0.01), (R + 0.05, H - 0.01), (R + 0.05, H + 0.25), (R + 1.3, ze), (R + 1.3, ze + 0.5), (0.9, ze + 0.5 + slope * 16.4), (0, ze + 0.5 + slope * 16.4)], n=12)]
    cone = lambda r: ze + 0.5 + slope * (R + 1.3 - r)
    grooves = []
    for k in range(12):                                                          # boards, and a batten down each hip
        for u in (-3.1, -1.05, 1.05, 3.1):
            grooves.append(M.hull_points([(r, u * r / (R + 1.3) + dy, cone(r) + dz) for r in (2.6, R + 2) for dy in (-0.1, 0.1) for dz in (-0.22, 1.0)]).rotate([0, 0, 30 * k]))
        k15 = 1.0 / math.cos(math.radians(15))
        roof.append(M.hull_points([(r * k15, dy, cone(r) + dz) for r in (1.2, R + 1.3) for dy, dz in ((-0.35, -0.4), (0.35, -0.4), (-0.35, 0.18), (0.35, 0.18))]).rotate([0, 0, 30 * k + 15]))
    top = cone(0.9)
    vent = rev_z([(0, top - 1.6), (1.7, top - 1.6), (1.7, top + 0.5), (2.6, top + 1.4), (2.6, top + 1.8), (0.6, top + 2.9), (0, top + 3.0)], 40)
    ang = math.degrees(math.atan(slope))
    r0 = 9.6
    lid = [box([-3.3, -3.3, -1.6], [3.3, 3.3, 1.7]) - union([box([x - 0.12, -9, 1.45], [x + 0.12, 9, 2]) for x in (-1.65, 0.0, 1.65)])]
    lid += [box([-3.3, y - 0.45, 1.4], [3.3, y + 0.45, 2.15]) for y in (-2.1, 2.1)] + [box([1.9, -0.8, 1.6], [2.5, 0.8, 2.3])]
    lid = union(lid)
    roof = (union(roof) - union(grooves)) + vent
    a = -90.0                                                                    # the ladder and the hatch, on the front
    roof = roof + lid.rotate([0, ang, 0]).translate([r0, 0, cone(r0)]).rotate([0, 0, a + 38.0])
    lad = [climb(0.0, ze + 1.7, pitch=3.2).translate([0, -R - 1.45, 0])]
    lad += [M.hull_points([(s * 1.95 + dx, y, z) for dx in (-0.35, 0.35) for y, z in ((-R + 0.4, zz - 1.9), (-R + 0.4, zz + 0.4), (-R - 1.6, zz), (-R - 1.6, zz + 0.4))]) for s in (-1, 1) for zz in (9.9, 18.2, 25.3)]
    lad += [M.hull_points([(s * 1.9 + dx, y, z) for dx in (-0.4, 0.4) for y, z in ((-R - 2.35, ze + 1.0), (-R - 2.35, ze + 1.7), (-R + 0.8, ze + 0.2), (-R + 0.8, ze + 1.7))]) for s in (-1, 1)]
    over = chain([(R - 0.5, 0, H - 4.4, 0.6), (R + 1.0, 0, H - 4.4 + 1.5, 0.6), (R + 1.0, 0, H - 2.4, 0.6)], 18).rotate([0, 0, 118])
    return union([body, roof, over] + lad)


@solid
def tank_tower():
    """The tank's steel tower, printed upside down: the timber sleepers and grillage beams flat on the plate, four angle
    legs with two panels of tie-rod bracing, girts, the boxed riser down the middle, the ladder, the foot plates."""
    zg, z1 = 5.0, 47.2                                                           # girders' underside, the feet
    at = lambda z: LEG + 1.1 * (z - 4.0) / 43.0
    clip = ext_z(ngon(17.4, 8), -1, 60)
    parts = [box([-20, y - 0.85, 0.0], [20, y + 0.85, 1.6]) for y in np.arange(-16.1, 16.2, 2.3)]
    I = lambda c, w, z0, z2, web=0.9: cs_union([poly([(c - w / 2, z0), (c + w / 2, z0), (c + w / 2, z0 + 0.7), (c - w / 2, z0 + 0.7)]), poly([(c - web / 2, z0), (c + web / 2, z0), (c + web / 2, z2), (c - web / 2, z2)]),
                                                poly([(c - web / 2, z2 - 0.5 - (w - web) / 2), (c + web / 2, z2 - 0.5 - (w - web) / 2), (c + w / 2, z2 - 0.5), (c + w / 2, z2), (c - w / 2, z2), (c - w / 2, z2 - 0.5)])])
    parts += [along_y(I(x, 2.0, 1.5, 4.0), -20, 20) for x in (-14.2, -5.0, 0.0, 5.0, 14.2)]
    parts += [along_y(I(s * LEG, 2.6, 1.5, zg + 0.6), -20, 20) for s in (-1, 1)] + [along_x(I(s * LEG, 2.6, 1.5, zg + 0.6), -20, 20) for s in (-1, 1)]
    top = union(parts) ^ clip
    p = []
    w, t = 1.1, 0.9
    for sx in (-1, 1):
        for sy in (-1, 1):
            def leg(z, wx, wy):                                                  # an angle, its heel outward
                c = at(z)
                X, Y = sorted((sx * (c + w), sx * (c + w - wx))), sorted((sy * (c + w), sy * (c + w - wy)))
                return [(x, y, z) for x in X for y in Y]
            p += [M.hull_points(leg(3.0, 2 * w, t) + leg(z1, 2 * w, t)), M.hull_points(leg(3.0, t, 2 * w) + leg(z1, t, 2 * w))]
            c = at(z1)
            f = lambda q, z: [(sx * c + dx, sy * c + dy, z) for dx in (-q, q) for dy in (-q, q)]
            p.append(M.hull_points(f(w, z1 - 2.0) + f(2.7, z1 - 0.55) + f(2.7, z1)))
            p.append(M.hull_points(f(w, zg - 0.5) + f(w, zg + 0.4) + f(0.6, zg + 1.6)))
    lev = (zg + 0.2, zg + 21.2, z1 - 0.8)
    for k in range(4):
        q = []
        for a, b in zip(lev, lev[1:]):
            A, B, zm = at(a), at(b), (a + b) / 2
            for s in (-1, 1):
                q.append(rod((-s * A, -A, a), (s * B, -B, b), 0.5))
                u = 0.27                                                         # a turnbuckle on each rod
                q.append(rod((-s * A + s * (A + B) * u, -A - (B - A) * u, a + (b - a) * u), (-s * A + s * (A + B) * (u + 0.1), -A - (B - A) * (u + 0.1), a + (b - a) * (u + 0.1)), 0.78))
            C = at(zm)
            q.append(box([-C, -C - 0.45, zm - 0.45], [C, -C + 0.45, zm + 0.45]))  # girt through the crossing
            q.append(M.hull_points([(x, -C + y, z) for y in (-0.5, 0.5) for x, z in ((-1.5, zm), (1.5, zm), (-0.75, zm - 0.75), (0.75, zm - 0.75), (0, zm + 1.5))]))
        for z in lev[1:2]:
            C = at(z)
            for s in (-1, 1):                                                    # gussets at the panel points
                q.append(M.hull_points([(s * x, -C + y, zz) for y in (-0.45, 0.45) for x, zz in ((C + 0.6, z - 3.0), (C - 1.0, z - 1.6), (C - 2.3, z - 0.3), (C - 2.3, z + 0.3), (C - 1.0, z + 1.6), (C + 0.6, z + 3.0))]))
        for s in (-1, 1):
            C = at(lev[0])
            q.append(M.hull_points([(s * x, -C + y, zz) for y in (-0.45, 0.45) for x, zz in ((C + 0.6, zg - 0.5), (C - 3.4, zg - 0.5), (C - 3.4, zg + 0.9), (C - 2.0, zg + 2.3), (C + 0.6, zg + 4.6))]))
        p.append(union(q).rotate([0, 0, 90 * k]))
    b = [box([-2.0, -2.0, 1.0], [2.0, 2.0, z1])]                                 # the riser in its board box
    b += [sq([(1.6, z - 0.35), (2.0, z - 0.35), (2.35, z), (2.35, z + 0.5), (1.6, z + 0.5)]) for z in (12.0, 22.0, 32.0, 42.0)]
    b = union(b) - union([box([x - 0.1, -9, 6.0], [x + 0.1, 9, z1 + 1]) - box([-1.82, -1.82, 0], [1.82, 1.82, 99]) for x in (-0.7, 0.7)])
    b = b - union([box([-9, y - 0.1, 6.0], [9, y + 0.1, z1 + 1]) - box([-1.82, -1.82, 0], [1.82, 1.82, 99]) for y in (-0.7, 0.7)])
    y0 = -17.0
    lad = [climb(0.0, z1, pitch=3.2, deep=1.0).translate([0, y0 - 0.4, 0]), box([-2.3, y0 - 0.9, 0.0], [2.3, y0 + 0.6, 1.6]), box([-2.3, y0 - 0.9, 0.0], [-1.5, y0 + 1.4, 3.8]), box([1.5, y0 - 0.9, 0.0], [2.3, y0 + 1.4, 3.8])]
    for zm in ((lev[0] + lev[1]) / 2, (lev[1] + lev[2]) / 2):                    # its stand-offs, rising at 45 degrees
        C = at(zm)
        L = -y0 - C + 0.7
        lad += [rod((s * 0.3, -C, zm), (s * 1.9, -C - L, min(zm + L * 1.03, z1 - 0.5)), 0.5) for s in (-1, 1)]
    return union([top, b] + p + lad)


def _pot(kind, r=1.7, h=7.6):
    """A clay chimney pot standing on z = 0: 'roll' round with a rolled top, 'crown' eight-sided with a notched top,
    'cannon' straight with a banded head, 'louvre' square with slots."""
    if kind == "crown":
        m = sq([(0, 0), (r + 0.35, 0), (r + 0.35, 0.7), (r + 0.05, 1.0), (r - 0.25, h - 2.2), (r + 0.15, h - 1.8), (r + 0.15, h - 1.4), (r - 0.1, h - 1.2), (r + 0.05, h), (0, h)], n=8)
        m = m - union([box([0, -0.42, h - 0.75], [9, 0.42, h + 1]).rotate([0, 0, 45 * k]) for k in range(8)])
    elif kind == "louvre":
        m = sq([(0, 0), (r + 0.2, 0), (r + 0.2, 0.8), (r - 0.05, 1.05), (r - 0.05, h - 1.5), (r + 0.35, h - 1.1), (r + 0.35, h - 0.7), (r, h - 0.35), (r, h), (0, h)])
        m = m - union([M.hull_points([(r - 0.7, y, z) for y in (-0.8, 0.8) for z in (zz, zz + 0.1)] + [(r + 0.3, y, z) for y in (-0.8, 0.8) for z in (zz - 0.35, zz + 0.95)]).rotate([0, 0, 90 * k]) for k in range(4) for zz in (2.1, 3.7, 5.3) if zz < h - 1.9])
    else:
        p = {"roll": [(r + 0.3, 0), (r + 0.3, 0.6), (r, 0.9), (r - 0.3, h - 1.6), (r + 0.1, h - 1.2), (r + 0.3, h - 0.8), (r + 0.15, h - 0.35), (r - 0.1, h)],
             "cannon": [(r + 0.25, 0), (r + 0.25, 0.7), (r - 0.05, 1.0), (r - 0.05, h * 0.52), (r + 0.2, h * 0.52 + 0.25), (r + 0.2, h * 0.52 + 0.7), (r - 0.05, h * 0.52 + 0.95), (r - 0.05, h - 1.4), (r + 0.3, h - 1.05), (r + 0.3, h - 0.2), (r + 0.1, h)]}[kind]
        m = rev_z([(0, 0)] + p + [(0, h)], 56)
    bore = M.cylinder(4.0, r - 0.75, r - 0.55, 32 if kind != "louvre" else 4, ).rotate([0, 0, 45 if kind == "louvre" else 0]).translate([0, 0, h - 3.0])
    return m - bore


def _flaunch(w, d, z):
    """The mortar bed the pots stand in, sloped off to the edges."""
    return M.hull(union([box([-w / 2, -d / 2, z - 0.01], [w / 2, d / 2, z + 0.4]), box([-w / 2 + 1.1, -d / 2 + 1.1, z + 0.3], [w / 2 - 1.1, d / 2 - 1.1, z + 1.0])]))


@solid
def chimney_row():
    """A party-wall stack of three flues: a plinth, a corbelled head with a dentil course, three clay pots, no two
    alike."""
    w, d, H = 15.6, 6.0, RT_BRICK
    steps = [0.3, 0.3, 0.3] + [0.0] * 17 + [0.22, 0.0, 0.22, 0.44, 0.44, 0.88, 0.88, 0.66]
    m = [brickwork(w, d, 0.0, steps, 3)] + dentils(w, d, 24 * COURSE, 0.44, 0.8)
    top = [_flaunch(w + 1.2, d + 1.2, H)]
    top += [_pot(k, r, h).translate([x, 0, H + 0.6]) for x, k, r, h in ((-5.0, "roll", 1.75, 7.6), (0.0, "crown", 1.9, 8.8), (5.0, "cannon", 1.6, 6.8))]
    return union(m + top)


@solid
def chimney_square():
    """A square stack with a sunk panel in each face, corbelled over it, a stepped head, four square louvred pots."""
    w, d, H = 10.8, 10.8, RT_BRICK
    steps = [0.5, 0.5, 0.25] + [0.0] * 16 + [0.25, 0.5, 0.5, 0.25, 0.25, 0.55, 0.85, 0.85, 0.5]
    m = brickwork(w, d, 0.0, steps, 5)
    cut = []
    for k in range(4):                                                           # the panel: recessed 0.9, its head corbelled out course by course
        cut.append(box([-3.0, w / 2 - 0.9, COURSE * 4 + 0.2], [3.0, w / 2 + 2, COURSE * 13]).rotate([0, 0, 90 * k]))
        for i in (1, 2):
            cut.append(box([-3.0, w / 2 - 0.9 + 0.3 * i, COURSE * (12 + i) - 0.01], [3.0, w / 2 + 2, COURSE * (13 + i)]).rotate([0, 0, 90 * k]))
    m = m - union(cut)
    back = []
    for k in range(4):                                                           # brick laid in the panel's back
        for i in range(9):
            z = COURSE * (4 + i)
            xs = [x for x in np.arange(-3.6 + (1.2 if i % 2 else 0.0), 3.1, 2.4)]
            for x in xs:
                a, b = max(x, -3.1), min(x + 2.2, 3.1)
                if b - a > 0.5:
                    back.append(box([a, w / 2 - 1.3, z + 0.2], [b, w / 2 - 0.72, z + COURSE + 0.01]).rotate([0, 0, 90 * k]))
    top = [_flaunch(w + 1.0, d + 1.0, H)] + [_pot("louvre", 1.75, h).translate([sx * 2.6, sy * 2.6, H + 0.6]) for sx, sy, h in ((-1, -1, 7.4), (1, -1, 7.4), (-1, 1, 7.4), (1, 1, 7.4))]
    return union([m] + back + top)


@solid
def chimney_cap():
    """A tall flat stack with shoulders and iron tie plates, capped with a cast slab on brick feet, two square flue
    liners standing through it."""
    H = RT_BRICK
    m = [brickwork(13.2, 7.2, 0.0, [0.25, 0.25] + [0.0] * 7, 7)]
    for k in range(4):                                                           # shoulders, stepped in
        m.append(brickwork(13.2 - 1.2 * (k + 1), 7.2, 9 * COURSE + k * COURSE, [0.0], 8 + k, odd=bool(k % 2)))
    m.append(brickwork(8.4, 7.2, 13 * COURSE, [0.0] * 10 + [0.2, 0.0, 0.25, 0.5, 0.5], 12, odd=True))
    for s in (-1, 1):                                                            # star plates of the tie rods
        z = 15.2
        star = union([M.hull_points([(-0.55, 0, 0), (0.55, 0, 0), (-0.12, 1.6, 0), (0.12, 1.6, 0), (0, 1.5, 0.3), (0, 0, 0.7)]).rotate([0, 0, 72 * i]) for i in range(5)] + [M.cylinder(0.85, 0.42, 0.35, 12)])
        m.append(star.rotate([90, 0, 0] if s < 0 else [-90, 0, 0]).translate([0, s * (3.6 - 0.06), z]))
    slab = [M.hull(union([box([-5.0, -4.3, H - 0.01], [5.0, 4.3, H + 0.2]), box([-5.3, -4.6, H + 0.5], [5.3, 4.6, H + 1.0]), box([-3.6, -2.9, H + 1.3], [3.6, 2.9, H + 1.5])]))]
    for x, h in ((-2.0, 4.4), (2.0, 3.4)):
        slab.append(sq([(0, 0), (1.55, 0), (1.55, h), (0, h)]).translate([x, 0, H + 1.0]) - sq([(0, h - 2.4), (1.0, h - 2.4), (1.0, h + 1), (0, h + 1)]).translate([x, 0, H + 1.0]))
    return union(m + slab)


SK_W, SK_D, SK_A = 24.5, 17.5, 24.0                                              # skylight: 7 ft by 5, its slope


@solid
def skylight_curb():
    """The curb of a shed skylight: a sheet-metal box on its flashing, the top on a slope for the glazed lid."""
    a, b = SK_W / 2 - 0.5, SK_D / 2 - 0.5
    lo, hi = 3.0, 3.0 + 2 * b * math.tan(math.radians(SK_A))
    side = poly([(-b, 0.5), (b, 0.5), (b, hi), (-b, lo)])
    m = [M.hull(union([box([-a - 1.6, -b - 1.6, 0], [a + 1.6, b + 1.6, 0.4]), box([-a - 0.4, -b - 0.4, 0], [a + 0.4, b + 0.4, 1.3])])), along_x(side, -a, a)]
    for x in np.arange(-a + 3.9, a - 1, 3.9):                                    # standing seams front and back
        m.append(M.hull_points([(x + dx, y, z) for dx in (-0.25, 0.25) for y, z in ((-b - 0.3, 0.9), (-b + 0.1, 0.9), (-b - 0.3, lo - 0.5), (-b + 0.1, lo - 0.1))]))
        m.append(M.hull_points([(x + dx, y, z) for dx in (-0.25, 0.25) for y, z in ((b + 0.3, 0.9), (b - 0.1, 0.9), (b + 0.3, hi - 0.6), (b - 0.1, hi - 0.2))]))
    for y in np.arange(-b + 4.0, b - 1, 4.0):
        zt = lo + (y + b) * math.tan(math.radians(SK_A)) - 0.7
        m += [box([min(s * (a - 0.1), s * (a + 0.3)), y - 0.25, 0.9], [max(s * (a - 0.1), s * (a + 0.3)), y + 0.25, zt]) for s in (-1, 1)]
    return union(m)


@solid
def skylight_lid():
    """A skylight's glazed lid, printed face up: wire glass in lapped panes, the painted frame, bars and puttied edges
    over it, two sashes hinged at the top with their lifting eyes."""
    a, b = SK_W / 2, SK_D / 2
    g = [box([-a, -b, 0.0], [a, b, RT_GLASS])]
    z0, z1 = RT_GLASS - 0.01, RT_GLASS + 0.9
    glass = CS.square((2 * a - 3.0, 2 * b - 3.4)).translate((-a + 1.5, -b + 2.0))
    fr = CS.square((2 * a, 2 * b)).translate((-a, -b)) - glass
    m = g + [ext_z(fr, z0, z1), ext_z(fr ^ CS.square((2 * a - 1.0, 99)).translate((-a + 0.5, -b + 0.5)), z1 - 0.01, z1 + 0.2)]
    n = 7
    for k in range(1, n):
        x = -a + 1.5 + (2 * a - 3.0) * k / n
        w = 0.6 if k in (3, 4) else 0.32
        m.append(box([x - w, -b + 0.4, z0], [x + w, b - 1.0, z1 - 0.2]))
        m.append(box([x - 0.2, -b + 0.4, z0], [x + 0.2, b - 1.0, z1 + 0.15]))
    m.append(box([-a - 0.0, b - 1.5, z1 - 0.01], [a, b, z1 + 0.5]))              # ridge flashing
    m += [box([x - 0.8, b - 2.6, z1 - 0.3], [x + 0.8, b - 1.2, z1 + 0.35]) for x in (-8.6, -2.6, 2.6, 8.6)]
    m += [M.revolve(CS.circle(0.3, 10).translate((0.7, 0)), 20).translate([x, -b + 1.05, z1 + 0.25]) for x in (-6.2, 6.2)]
    lap = [box([-a + 1.4, y - 0.1, RT_GLASS - 0.2], [a - 1.4, y + 0.1, RT_GLASS + 0.05]) for y in (-b + 6.6, -b + 11.2)]
    lap = [q - union([box([-a + 1.5 + (2 * a - 3.0) * k / n - 0.7, -b, -1], [-a + 1.5 + (2 * a - 3.0) * k / n + 0.7, b, 9]) for k in range(1, n)]) for q in lap]
    return union(m) - union(lap)


BH_W, BH_L, BH_H = 19.6, 33.0, 27.4                                              # the stair house: 5 ft 7 wide, 9 1/2 long, 8 high
BH_DOOR = (10.4, 22.0)


@solid
def stair_house():
    """The stair house: sheet metal in standing seams over a flashed curb, its roof level over the landing and then
    down the slope of the stairs, a lamp over the doorway, a louvre one side and a wired window the other, a gutter
    and spout behind. Its door is a piece of its own."""
    w, L, H = BH_W / 2, BH_L, BH_H
    prof = [(0, 0.6), (L, 0.6), (L, 7.4), (13.5, H), (0, H)]                     # (y from the door, z)
    m = [along_x(poly(prof), -w, w)]
    m.append(M.hull(union([box([-w - 1.5, -0.9, 0], [w + 1.5, L + 1.5, 0.4]), box([-w - 0.35, -0.35, 0], [w + 0.35, L + 0.35, 1.5])])))
    ztop = lambda y: H if y <= 13.5 else H - (y - 13.5) * (H - 7.4) / (L - 13.5)
    m += [M.hull_points([(s * x, y, ztop(y) + dz) for s in (-1, 1) for x, dz in ((w - 0.1, -1.35), (w + 0.75, -0.5), (w + 0.75, 0.75)) for y in (y0, y1)]) for y0, y1 in ((-0.1, 13.6), (13.5, L + 0.1))]
    m.append(M.hull_points([(s * (w + dx), y, z) for s in (-1, 1) for dx, y, z in ((-0.1, 0.1, H - 1.35), (0.75, 0.1, H - 0.5), (0.75, 0.1, H + 0.75), (0.0, -0.75, H - 0.5), (0.75, -0.75, H - 0.1), (0.75, -0.75, H + 0.75))]))
    for x in np.arange(-2, 3) * 4.0:                                             # roof seams
        m.append(M.hull_points([(x + dx, y, H + dz) for dx in (-0.25, 0.25) for y in (-0.7, 13.7) for dz in (0.6, 1.25)]))
        m.append(M.hull_points([(x + dx, y, ztop(y) + dz) for dx in (-0.25, 0.25) for y in (13.5, L) for dz in (0.6, 1.35)]))
    for s in (-1, 1):                                                            # wall seams
        for y in np.arange(4.1, L - 1, 4.1):
            m.append(box([min(s * (w - 0.1), s * (w + 0.35)), y - 0.25, 1.2], [max(s * (w - 0.1), s * (w + 0.35)), y + 0.25, ztop(y) - 0.9]))
        m += [box([min(s * (w - 0.1), s * (w + 0.3)), y0, 1.2], [max(s * (w - 0.1), s * (w + 0.3)), y1, ztop(max(y0, y1)) - 0.9]) for y0, y1 in ((0.0, 0.7), (L - 0.7, L))]
    for s in (-1, 1):                                                            # the front: corner strips, seams, a flashed casing round the door
        m += [box([min(s * w, s * (w - 1.0)), -0.35, 1.2], [max(s * w, s * (w - 1.0)), 0.1, H - 0.9]), box([min(s * 7.1, s * 7.6), -0.35, 1.2], [max(s * 7.1, s * 7.6), 0.1, H - 0.9])]
        m.append(box([min(s * 5.2, s * 6.2), -0.5, 1.2], [max(s * 5.2, s * 6.2), 0.1, 24.5]))
        m += [bolt_y(s * 5.7, -0.5, z, -1, 0.2) for z in np.arange(3.0, 24.0, 2.6)]
    m.append(M.hull_points([(x, y, z) for x in (-6.6, 6.6) for y, z in ((0.1, 23.3), (0.1, 24.9), (-0.9, 24.3), (-0.9, 24.6))]))
    m += [box([x - 0.25, L - 0.1, 1.2], [x + 0.25, L + 0.35, 6.3]) for x in np.arange(-2, 3) * 4.0]
    m.append(M.hull_points([(x, y, z) for x in (-w - 0.7, w + 0.7) for y, z in ((L - 0.1, 5.2), (L - 0.1, 7.0), (L + 1.3, 6.5), (L + 1.3, 7.2), (L + 0.9, 7.2))]))                 # gutter
    m.append(chain([(6.0, L + 0.6, 0.6, 0.6), (6.0, L + 0.6, 6.4, 0.6)], 14))
    lx, ly = -(w - 0.1), 8.2                                                     # louvre, west side
    m.append(box([-w - 0.75, ly - 3.2, 10.9], [-w + 0.1, ly + 3.2, 20.6]) ^ M.hull_points([(x, y, z) for x, e in ((-w + 0.1, 1.2), (-w - 0.75, 0.0)) for y in (ly - 3.2, ly + 3.2) for z in (12.2 - e, 20.6)]))
    vents = [M.hull_points([(x, y, z) for y in (ly - 2.5, ly + 2.5) for x, z in ((-w - 0.9, zz - 0.15), (-w - 0.9, zz + 0.95), (-w - 0.05, zz + 0.8), (-w - 0.05, zz + 0.95))]) for zz in np.arange(13.2, 19.4, 1.4)]
    wy = 8.2                                                                     # window, east side: frame, muntins, sill
    win = [box([w - 0.1, wy - 3.6, 10.7], [w + 0.7, wy + 3.6, 20.8]) ^ M.hull_points([(x, y, z) for x, e in ((w - 0.1, 0.9), (w + 0.7, 0.0)) for y in (wy - 3.6, wy + 3.6) for z in (11.8 - e, 20.8)])]
    pane = [box([w - 0.35, wy + y0, z0], [w + 2, wy + y1, z1]) for y0, y1 in ((-2.8, -0.2), (0.2, 2.8)) for z0, z1 in ((12.6, 16.0), (16.5, 19.9))]
    m += win
    d, dh = BH_DOOR
    hole = box([-d / 2, -9, 1.5], [d / 2, 1.2, 1.5 + dh])
    body = union(m) - union(vents + pane + [hole])
    x = [box([-d / 2 - 1.2, -2.2, 0.0], [d / 2 + 1.2, 0.2, 1.5])]                # step
    x.append(M.hull_points([(xx, y, z) for xx in (-0.45, 0.45) for y, z in ((0.1, 24.3), (0.1, 26.0), (-1.4, 25.7), (-1.4, 26.0))]))       # a lamp over the door
    x.append(rev_z([(0, 25.6), (0.45, 25.6), (1.15, 26.3), (1.15, 26.5), (0.4, 27.1), (0, 27.2)], 24).translate([0, -1.5, 0]))
    return body + union(x)


@solid
def stair_door():
    """The stair house's tin-clad fire door, printed face up: lapped sheets nailed round their edges, two strap hinges,
    the hasp and pull."""
    d, h = BH_DOOR[0] - 0.4, BH_DOOR[1] - 0.4
    m = [ext_z(rrect(-d / 2, 0, d / 2, h, 0.2), 0, 1.4)]
    cut = [box([-d, z - 0.1, 1.2], [d, z + 0.1, 2]) for z in (h * 0.27, h * 0.5, h * 0.74)] + [box([-0.1, 0, 1.2], [0.1, h, 2])]
    m[0] = m[0] - union(cut)
    for z in (h * 0.14, h * 0.86):                                               # strap hinges
        m.append(ext_z(cs_union([poly([(-d / 2, z - 0.6), (-d / 2, z + 0.6), (d / 2 - 2.2, z + 0.4), (d / 2 - 2.2, z - 0.4)]), circle((d / 2 - 2.0, z), 0.75, 18)]), 1.39, 1.8))
        m += [M.cylinder(0.3, 0.28, 0.2, 10).translate([x, z, 1.79]) for x in (-d / 2 + 0.9, -1.4, 0.9, d / 2 - 2.0)]
    m += [M.cylinder(0.2, 0.18, 0.14, 8).translate([x, y, 1.39]) for x in (-d / 2 + 0.5, d / 2 - 0.5) for y in np.arange(1.0, h - 0.6, 1.3)]
    m += [box([d / 2 - 2.6, h * 0.46 - 0.5, 1.39], [d / 2 - 0.2, h * 0.46 + 0.5, 1.8]), box([d / 2 - 1.5, h * 0.46 - 0.8, 1.7], [d / 2 - 0.8, h * 0.46 + 0.8, 2.3]), box([d / 2 - 2.3, h * 0.37, 1.39], [d / 2 - 1.6, h * 0.37 + 0.6, 2.0]),
          M.hull(box([d / 2 - 2.3, h * 0.3, 1.39], [d / 2 - 1.6, h * 0.3 + 0.6, 2.0]) + box([d / 2 - 2.3, h * 0.37, 1.39], [d / 2 - 1.6, h * 0.37 + 0.6, 2.0]))]
    return union(m)


@solid
def turbine_vent():
    """A turbine ventilator: its flashing, neck and storm collar, the globe of sixteen curved blades under a riveted
    crown."""
    m = [M.hull(union([box([-6.0, -6.0, 0], [6.0, 6.0, 0.4]), box([-4.6, -4.6, 0], [4.6, 4.6, 0.9])])), rev_z([(0, 0.8), (3.9, 0.8), (3.5, 1.6), (3.5, 5.2), (0, 5.2)], 72)]
    m.append(rev_z([(3.0, 2.6), (3.5, 2.6), (4.0, 3.1), (4.0, 3.4), (3.4, 3.9), (3.0, 3.9)], 72))
    core = rev_z(smooth([(3.0, 4.9), (3.7, 6.2), (3.9, 8.0), (3.6, 9.7), (2.6, 11.0)], 4) + [(0, 11.0), (0, 4.9)], 48)
    z0 = 5.0
    prof = [(3.5, z0), (4.35, z0 + 0.9), (4.95, z0 + 2.1), (5.05, z0 + 3.2), (4.75, z0 + 4.5), (3.95, z0 + 5.7), (3.0, z0 + 6.4)]
    skin = rev_z(prof + [(0, z0 + 6.4), (0, z0)], 96)
    vanes = []
    n = 16
    for k in range(n):
        th = 360.0 * k / n
        vanes.append(ext_z(poly([polar(2.0, th - 4), polar(5.4, th + 9), polar(5.4, th + 16.5), polar(3.6, th + 10), polar(2.0, th + 8)]), z0, z0 + 6.4))
    m += [core, skin ^ union(vanes), rev_z([(0, z0 - 0.01), (3.5, z0 - 0.01), (4.0, z0 + 0.5), (4.0, z0 + 0.8), (0, z0 + 0.8)], 72)]
    m.append(rev_z([(0, z0 + 5.2), (3.6, z0 + 5.2), (4.35, z0 + 5.9), (4.1, z0 + 6.3), (2.4, z0 + 7.0), (0.6, z0 + 7.3), (0.6, z0 + 7.8), (0, z0 + 7.9)], 72))
    m += [bolt_z(*polar(3.35, 45 * k), z0 + 6.4, 0.22, 0.35) for k in range(8)]
    m += [bolt_z(sx * 5.3, sy * 5.3, 0.55, 0.3, 0.25) for sx in (-1, 1) for sy in (-1, 1)]
    return union(m)


@solid
def mushroom_fan():
    """A spun mushroom exhaust fan on its curb: the ribbed skirt, the dome with its motor cap, a disconnect box and
    conduit down the side."""
    m = [M.hull(union([box([-6.2, -6.2, 0], [6.2, 6.2, 0.4]), box([-4.7, -4.7, 0], [4.7, 4.7, 1.0])])), box([-4.4, -4.4, 0.9], [4.4, 4.4, 4.0]), box([-4.7, -4.7, 1.9], [4.7, 4.7, 2.3])]
    m.append(M.hull(union([box([-4.4, -4.4, 3.9], [4.4, 4.4, 4.0]), box([-4.8, -4.8, 4.4], [4.8, 4.8, 4.8])])))
    prof = [(0, 4.7), (4.2, 4.7), (6.3, 6.8), (6.45, 7.2), (6.3, 7.6), (5.9, 7.9), (5.3, 9.0), (3.9, 10.1), (2.7, 10.5), (2.7, 11.9), (2.3, 12.4), (0.9, 12.8), (0, 12.85)]
    dome = rev_z(prof, 96)
    m.append(dome)
    m += [M.hull_points([(r, y, z) for y in (-0.16, 0.16) for r, z in ((5.0, 8.4), (6.0, 7.75), (5.45, 9.05), (4.1, 10.1), (3.4, 9.6))]).rotate([0, 0, 30 * k + 15]) for k in range(12)]
    m += [bolt_z(*polar(2.0, 60 * k), 12.45, 0.24, 0.25) for k in range(6)]
    m += [box([4.3, -1.3, 1.0], [5.6, 1.3, 3.8]), box([5.5, -0.9, 1.3], [5.8, 0.9, 3.5]), box([4.4, 1.2, 0.3], [5.2, 2.0, 2.2])]
    m += [bolt_y(x, s * 4.4, 3.2, s, 0.22) for x in (-3.4, 0.0, 3.4) for s in (-1, 1)]
    return union(m)


@solid
def gooseneck():
    """A sheet-metal gooseneck, printed on its side: the square duct up from its curb, over in mitred gores and down to
    a screened mouth, its seams riveted."""
    w = 7.0
    c = (4.2, 9.6)                                                               # the bend's middle
    r0, r1 = 1.5, 7.3
    pts_o = [polar(r1, a, c) for a in np.linspace(180, 0, 7)]
    pts_i = [polar(r0, a, c) for a in np.linspace(0, 180, 7)]
    duct = poly([(c[0] - r1, 0.6)] + pts_o + [(c[0] + r1, 6.0), (c[0] + r0, 6.0)] + pts_i + [(c[0] - r0, 0.6)])
    base = cs_union([poly([(c[0] - r1 - 1.9, 0), (c[0] - r0 + 1.9, 0), (c[0] - r0 + 1.9, 0.5), (c[0] - r0 + 0.5, 0.9), (c[0] - r0 + 0.5, 2.0), (c[0] - r1 - 0.5, 2.0), (c[0] - r1 - 0.5, 0.9), (c[0] - r1 - 1.9, 0.5)])])
    m = [ext_z(duct, 0, w), ext_z(base, 0, w)]
    rim = poly([(c[0] + r0 - 0.4, 6.0), (c[0] + r1 + 0.4, 6.0), (c[0] + r1 + 0.4, 6.7), (c[0] + r0 - 0.4, 6.7)])
    m.append(ext_z(rim, 0, w))
    cut, riv = [], []
    mitre = [(polar(r0 - 0.5, a, c), polar(r1 + 0.5, a, c)) for a in np.linspace(180, 0, 7)]
    for a, b in mitre:                                                           # seams, both sides
        for z0, z1 in ((-1, 0.2), (w - 0.2, w + 1)):
            cut.append(ext_z(bar(a, b, 0.22), z0, z1))
    for k, (a, b) in enumerate(mitre):
        A, B = np.array(a), np.array(b)
        n = (B - A) / np.linalg.norm(B - A)
        t = np.array([n[1], -n[0]])
        for u in (1.3, 2.8, 4.3, 5.7):
            q = A + n * u + t * 0.55
            if 0.6 < q[1]:
                riv.append(M.cylinder(0.3, 0.2, 0.13, 8).translate([q[0], q[1], w - 0.02]))
    ribs = [ext_z(bar(polar(r1 - 0.2, a, c), polar(r1 + 0.32, a, c), 0.6), 0, w) for a in np.linspace(180, 0, 7)]
    mouth = box([c[0] + r0 + 0.5, 5.0, 0.8], [c[0] + r1 - 0.5, 7.6, w - 0.8])
    grid = [box([c[0] + r0 + 0.4, 6.35, 0.8], [c[0] + r1 - 0.4, 6.75, 0.85])] + [box([x - 0.22, 6.3, 0.7], [x + 0.22, 6.8, w - 0.7]) for x in np.arange(c[0] + r0 + 1.4, c[0] + r1 - 0.8, 1.05)]
    m = union(m + ribs) - union(cut + [mouth]) + union(grid + riv)
    return m


@solid
def pipe_vents():
    """Plumbing vents through one sheet of flashing: a tall stack with a rain cap, two plain ones with their lead
    collars, a small tin elbow stub."""
    m = [M.hull(union([box([-8.2, -4.6, 0], [8.2, 4.6, 0.4]), box([-7.8, -4.2, 0], [7.8, 4.2, 0.7])]))]
    m[0] = m[0] - box([-0.1, -9, 0.5], [0.1, 9, 2])
    for x, y, r, h, cap in ((-4.8, 0.6, 1.5, 11.0, True), (0.4, -0.9, 1.15, 7.4, False), (4.6, 0.8, 1.3, 9.0, False)):
        p = [rev_z([(0, 0.6), (r + 1.5, 0.6), (r + 0.4, 2.0), (r + 0.35, 2.9), (r, 3.3), (r, h), (0, h)], 40), rev_z([(0, h * 0.62 - 0.35), (r, h * 0.62 - 0.35), (r + 0.3, h * 0.62), (r + 0.3, h * 0.62 + 0.8), (r, h * 0.62 + 1.1), (0, h * 0.62 + 1.1)], 40)]
        if cap:
            p.append(rev_z([(0, h - 0.4), (r * 0.6, h - 0.4), (r * 0.6, h + 0.2), (r + 1.3, h + 1.55), (r + 1.3, h + 1.85), (0.3, h + 3.3), (0, h + 3.3)], 40))
            p += [box([-0.35, min(s * r * 0.5, s * (r + 0.05)), h - 1.2], [0.35, max(s * r * 0.5, s * (r + 0.05)), h + 0.9]) for s in (-1, 1)]
            q = union(p)
        else:
            q = union(p) - M.cylinder(3.0, r - 0.5, r - 0.45, 32).translate([0, 0, h - 2.4])
        m.append(q.translate([x, y, 0]))
    m += [bolt_z(sx * 7.3, sy * 3.7, 0.7, 0.26, 0.25) for sx in (-1, 1) for sy in (-1, 1)]
    return union(m)


def _hatch(lid):
    m = [M.hull(union([box([-7.4, -6.0, 0], [7.4, 6.0, 0.4]), box([-6.2, -4.8, 0], [6.2, 4.8, 1.1])])), box([-5.8, -4.4, 1.0], [5.8, 4.4, 4.0])]
    m += [box([-6.0, -4.6, 2.2], [6.0, 4.6, 2.6])] + [bolt_y(x, s * 4.4, 3.2, s, 0.22) for x in np.arange(-4.8, 5, 1.6) for s in (-1, 1)]
    return m


@solid
def roof_hatch():
    """A steel roof hatch, shut: the flanged curb, the crowned cover with its pressed ribs, hinges, hasp and handles."""
    m = _hatch(True)
    m.append(M.hull(union([box([-5.8, -4.4, 3.9], [5.8, 4.4, 3.95]), box([-6.4, -5.0, 4.5], [6.4, 5.0, 5.3])])))
    m.append(M.hull(union([box([-6.4, -5.0, 5.2], [6.4, 5.0, 5.35]), box([-5.0, -3.6, 6.1], [5.0, 3.6, 6.15])])))
    m += [M.hull_points([(x + dx, y, z) for dx in (-0.35, 0.35) for y, z in ((-4.6, 5.5), (4.6, 5.5), (-3.5, 6.5), (3.5, 6.5))]) for x in (-2.9, 0.0, 2.9)]
    m += [box([x - 1.0, 4.3, 3.2], [x + 1.0, 5.5, 5.4]) ^ M.hull_points([(xx, y, z) for xx in (-9, 9) for y, z in ((4.3, 3.2), (4.3, 5.4), (5.5, 4.4), (5.5, 5.4))]) for x in (-3.6, 3.6)]
    m += [M.hull_points([(x, y, z) for x in (-0.7, 0.7) for y, z in ((-4.4, 2.9), (-4.4, 5.0), (-5.5, 4.0), (-5.5, 5.0))]), M.sphere(0.5, 12).translate([0, -5.5, 4.45])]
    return union(m)


@solid
def roofers_stock():
    """What the roofers left: a pallet with rolls of felt standing on it, one lying, three tar buckets, one with its
    mop standing in it."""
    h = RT_PAL
    m = [box([-9.0, y - 1.0, 0], [9.0, y + 1.0, h - 0.5]) for y in (-5.4, 0.0, 5.4)] + [box([-9.0, -6.4, 0], [9.0, 6.4, 0.5])]
    m += [box([x - 1.0, -6.6, h - 0.8], [x + 1.0, 6.6, h]) for x in np.arange(-7.9, 8.0, 2.257)]
    roll = lambda r, L: rev_z([(0.6, 0), (r - 0.12, 0), (r, 0.12), (r, L - 0.12), (r - 0.12, L), (r * 0.72, L), (r * 0.72, L - 0.25), (r * 0.6, L - 0.25), (r * 0.6, L), (0.6, L), (0.6, L - 1.2), (0, L - 1.2), (0, 0)], 40) + box([r - 0.35, -0.5, 0], [r + 0.02, 1.3, L]).rotate([0, 0, 60])
    m += [roll(1.75, 10.5).translate([-6.6, 4.2, h - 0.02]), roll(1.75, 10.5).rotate([0, 0, 140]).translate([-6.9, 0.55, h - 0.02]), roll(1.75, 10.5).rotate([0, 0, 40]).translate([-3.1, 3.0, h - 0.02])]
    y, r = -4.2, 1.75                                                            # one lying down on its flat
    m.append(along_x(cs_union([circle((y, h + 1.4), r, 40), poly([(y - 1.25, h - 0.02), (y + 1.25, h - 0.02), (y + r / S2, h + 1.4 - r / S2), (y - r / S2, h + 1.4 - r / S2)])]) ^ above(h - 0.02), -8.4, 1.8) - along_x(circle((y, h + 1.4), 0.55, 20), 0.8, 3) - along_x(circle((y, h + 1.4), 0.55, 20), -9, -7.4))
    for x, yb in ((2.2, 3.8), (6.4, 3.4), (5.6, -2.6)):
        m.append(rev_z([(0, 0), (1.55, 0), (1.55, 0.3), (1.45, 0.4), (1.75, 3.6), (1.95, 3.8), (1.95, 4.1), (1.5, 4.1), (1.45, 3.2), (0, 3.2)], 40).translate([x, yb, h - 0.02]))
        m += [M.cylinder(0.7, 0.42, 0.42, 12).rotate([0, 90, 0]).translate([1.5, 0, 3.3]).rotate([0, 0, a]).translate([x, yb, h]) ^ box([-99, -99, h], [99, 99, 99]) for a in (30, 210)]
    m.append(chain([(5.6, -2.6, h + 2.6, 0.9), (5.9, -2.4, h + 4.6, 0.6), (6.2, -2.2, h + 5.4, 0.42), (9.0, -0.4, h + 13.2, 0.42)], 14))
    return union(m)


RT_PAL = 2.0


@solid
def cooling_tower():
    """A rooftop cooling tower: the timber basin, posts and three banks of sloped louvre boards each side, the plank
    fan deck; over it the fan in its ring with the guard, the motor and belt cover, the ladder and the riser pipe."""
    W, D, H = 15.0, 12.5, RT_WOOD                                                # half sizes
    zb = 4.0
    m = [M.hull(union([box([-W - 0.6, -D - 0.6, 0], [W + 0.6, D + 0.6, 2.6]), box([-W - 0.9, -D - 0.9, 0.9], [W + 0.9, D + 0.9, 2.3])])), box([-W, -D, 2.5], [W, D, zb + 0.1])]
    m[0] = box([-W - 0.9, -D - 0.9, 0], [W + 0.9, D + 0.9, 3.2]) - union([box([-99, -99, z - 0.1], [99, 99, z + 0.1]) - box([-W - 0.68, -D - 0.68, 0], [W + 0.68, D + 0.68, 9]) for z in (1.1, 2.2)])
    m.append(box([-W + 1.3, -D + 1.3, 0.5], [W - 1.3, D - 1.3, H - 0.6]))
    m.append(M.hull(union([box([-W + 1.3, -D + 1.3, H - 3.4], [W - 1.3, D - 1.3, H - 3.3]), box([-W, -D, H - 2.0], [W, D, H - 1.0])])))
    p = 2.5
    n = int((H - 3.4 - zb) / p)
    z0 = 3.2
    for face, (a, b) in enumerate(((W, D), (D, W), (W, D), (D, W))):             # louvre boards: a deep shadow under each
        q = []
        for i in range(n + 1):
            z = z0 + 0.35 + p * i
            q.append(poly([(-b + 1.5, z - 0.02), (-b + 1.2, z), (-b + 0.1, z + 1.1), (-b + 0.1, z + 1.45), (-b + 1.2, z + p), (-b + 1.5, z + p)]))
        s = along_x(cs_union(q), -a + 0.2, a - 0.2)
        m.append(s.rotate([0, 0, 90 * face]))
        xs = [-a + 0.6, -a / 3, a / 3, a - 0.6]
        m += [box([x - 0.6, -b - 0.15, 3.0], [x + 0.6, -b + 1.6, H - 0.5]).rotate([0, 0, 90 * face]) for x in xs]
        m.append(M.hull_points([(x, y, z) for x in (-a - 0.15, a + 0.15) for y, z in ((-b + 0.2, H - 3.2), (-b + 0.2, H), (-b - 0.45, H - 2.55), (-b - 0.45, H))]).rotate([0, 0, 90 * face]))
        m += [bolt_y(x, -b - 0.45, H - 1.3, -1, 0.3).rotate([0, 0, 90 * face]) for x in xs]
    deck = M.hull(union([box([-W - 0.4, -D - 0.4, H - 1.6], [W + 0.4, D + 0.4, H - 1.5]), box([-W - 1.1, -D - 1.1, H - 0.8], [W + 1.1, D + 1.1, H])]))
    deck = deck - union([box([x - 0.1, -99, H - 0.25], [x + 0.1, 99, H + 1]) for x in np.arange(-W + 0.6, W, 2.3)])
    m.append(deck)
    wood = union(m) + climb(0.0, H, 4.4, 3.2).translate([-W + 5.0 + 0.6, -D - 1.05, 0]) + box([-W + 3.4, -D - 1.2, 0], [-W + 7.8, -D - 0.5, 3.0]) + union([box([-W + 5.6 + s * 1.8 - 0.4, -D - 1.6, z], [-W + 5.6 + s * 1.8 + 0.4, -D + 0.5, z + 0.8]) ^ M.hull_points([(xx, y, zz) for xx in (-99, 99) for y, zz in ((-D + 0.5, z - 2.2), (-D + 0.5, z + 0.8), (-D - 1.6, z), (-D - 1.6, z + 0.8))]) for s in (-1, 1) for z in (12.0, 21.0)])
    cx, r = -2.6, 9.4                                                            # fan ring, off centre; the motor beside it
    t = [rev_z([(r - 0.9, H - 0.02), (r + 1.4, H - 0.02), (r + 1.4, H + 0.6), (r + 0.3, H + 1.9), (r, H + 2.8), (r, H + 4.6), (r + 0.4, H + 5.0), (r + 0.4, H + 5.6), (r - 0.7, H + 5.6), (r - 0.9, H + 2.6)], 128)]
    t += [M.hull_points([(rr, y, z) for y in (-0.25, 0.25) for rr, z in ((r - 0.3, H), (r + 1.3, H + 0.4), (r + 0.35, H + 5.0), (r - 0.3, H + 5.0))]).rotate([0, 0, 45 * k + 22.5]) for k in range(8)]
    t.append(rev_z([(0, H - 0.02), (1.9, H - 0.02), (1.9, H + 3.4), (1.2, H + 4.1), (1.2, H + 5.6), (0, H + 5.6)], 40))
    for k in range(6):                                                           # blades, pitched, standing on the deck
        t.append(M.hull_points([(1.0, -0.6, H - 0.02), (1.0, 0.6, H - 0.02), (1.0, 1.1, H + 2.9), (1.0, 0.5, H + 2.9), (8.2, -1.5, H - 0.02), (8.2, -0.4, H - 0.02), (8.2, 1.7, H + 2.5), (8.2, 1.2, H + 2.5)]).rotate([0, 0, 60 * k]))
    t += [box([0.9, -0.3, H + 5.0], [r - 0.3, 0.3, H + 5.6]).rotate([0, 0, 45 * k]) for k in range(8)]
    t += [ext_z(circle((0, 0), q + 0.25, 96) - circle((0, 0), q - 0.25, 96), H + 5.1, H + 5.6) for q in (3.2, 5.2, 7.2)]
    t = [q.translate([cx, 0, 0]) for q in t]
    mx = 11.6
    t += [box([mx - 1.9, -3.6, H - 0.02], [mx + 1.9, 3.6, H + 0.9]), along_y(cs_union([circle((mx, H + 2.7), 1.6, 32), CS.square((2.4, 2.0)).translate((mx - 1.2, H + 0.8))]), -3.0, 2.2), along_y(circle((mx, H + 2.7), 1.25, 32) ^ above(H + 0.8), -3.5, 2.7)]
    t += [box([mx - 0.2, -2.4, H + 4.0], [mx + 0.2, 1.6, H + 4.75])] + [bolt_z(mx + sx * 1.5, sy * 3.1, H + 0.9, 0.26, 0.3) for sx in (-1, 1) for sy in (-1, 1)]
    pipe = [chain([(W + 2.0, 6.0, 0.9, 1.3), (W + 2.0, 6.0, H - 5.4, 1.3), (W + 0.2, 6.0, H - 3.0, 1.3)], 24) ^ box([-99, -99, 0], [99, 99, 99]), box([W - 0.5, 4.2, 0], [W + 3.8, 7.8, 0.9])]
    pipe += [rev_z([(0, z - 0.45), (1.3, z - 0.45), (1.75, z), (1.75, z + 0.9), (0, z + 0.9)], 32).translate([W + 2.0, 6.0, 0]) for z in (5.0, 6.1, 16.0, 24.8)]
    pipe += [box([W - 0.5, 5.6, 5.0], [W + 2.0, 6.4, 6.2]), box([W + 1.0, 5.6, 15.2], [W - 0.9, 6.4, 16.8])]
    return wood + union(pipe) + union(t)


@solid
def pigeon_loft():
    """A flyer's pigeon loft: tarred boards on a skid, a panelled door, the landing board with its bob holes, a barred
    fly pen with birds in it; a hipped corrugated roof with six more along the ridge."""
    x0, x1, xm, D, H = -16.0, 16.0, 2.6, 9.0, RT_LOFT
    m = [box([x0 - 0.5, -D - 0.5, 0], [x1 + 0.5, D + 0.5, 1.4])]
    house = box([x0, -D, 1.3], [xm, D, H + 0.01])
    g = []
    for y, s in ((-D, -1), (D, 1)):                                              # boards
        g += [box([x - 0.1, min(y - s * 0.2, y + s), 1.4], [x + 0.1, max(y - s * 0.2, y + s), H - 0.01]) for x in np.arange(x0 + 1.7, xm - 0.4, 1.7)]
    g += [box([x0 - 1, y - 0.1, 1.4], [x0 + 0.2, y + 0.1, H - 0.01]) for y in np.arange(-D + 1.8, D - 0.5, 1.8)]
    house = house - union(g)
    f = []
    dx = -12.0                                                                   # the door: a Z-braced leaf in its casing
    f.append(box([dx - 3.4, -D - 0.45, 1.3], [dx + 3.4, -D + 0.3, 17.4]) - box([dx - 2.8, -D - 1, 1.2], [dx + 2.8, -D - 0.1, 16.6]))
    f += [box([dx - 2.7, -D - 0.45, z], [dx + 2.7, -D + 0.1, z + 1.3]) for z in (2.6, 8.4, 14.2)]
    f += [along_y(bar((dx - 2.4, 3.6), (dx + 2.4, 8.7), 1.1), -D - 0.4, -D + 0.1), along_y(bar((dx - 2.4, 9.4), (dx + 2.4, 14.5), 1.1), -D - 0.4, -D + 0.1)]
    f.append(box([dx + 1.7, -D - 0.85, 9.6], [dx + 2.2, -D, 10.6]))
    lx = -3.4                                                                    # bob holes over the landing board
    f.append(M.hull_points([(x, y, z) for x in (lx - 4.0, lx + 4.0) for y, z in ((-D + 0.1, 5.0), (-D + 0.1, 8.0), (-D - 3.0, 8.0), (-D - 3.0, 7.4))]))
    f += [box([lx - 4.0, -D - 0.45, 7.9], [lx + 4.0, -D + 0.1, 13.4])]
    bob = [along_y(cs_union([CS.square((1.5, 2.6)).translate((x - 0.75, 8.6)), circle((x, 11.2), 0.75, 20)]), -D - 1, -D + 1.6) for x in (lx - 2.7, lx, lx + 2.7)]
    f.append(pigeon(1.0, 200).translate([lx + 1.6, -D - 1.7, 7.9]))
    pen = []                                                                     # the fly pen: posts, dowels, rails
    pen.append(box([xm, -D, 1.3], [x1, D, 2.0]))
    walls = ((lambda u: (u, -D), xm, x1), (lambda u: (u, D), xm, x1), (lambda u: (x1, u), -D, D))
    for k, (fn, a, b) in enumerate(walls):
        n = int(round((b - a) / 1.35))
        for i in range(n + 1):
            u = a + (b - a) * i / n
            x, y = fn(u)
            big = i in (0, n) or (k == 2 and i == n // 2)
            r = 0.55 if big else 0.27
            x, y = min(x, x1 - r), max(min(y, D - r), -D + r)
            pen.append(box([x - r, y - r, 1.9], [x + r, y + r, H + 0.01]))
        for z, h in ((1.9, 1.2), (10.6, 0.7), (H - 1.3, 1.31)):
            pen.append(box([a, -D, z], [b, -D + 0.8, z + h]) if k == 0 else (box([a, D - 0.8, z], [b, D, z + h]) if k == 1 else box([x1 - 0.8, a, z], [x1, b, z + h])))
    pen += [box([5.0, -3.4, 1.9], [13.4, 3.6, 5.2]) - box([6.2, -9, 2.4], [8.8, 9, 4.4]) - box([9.8, -9, 2.4], [12.4, 9, 4.4]), pigeon(1.05, 250).translate([7.0, -1.4, 5.1]), pigeon(1.05, 330).translate([11.4, 0.6, 5.1]), pigeon(1.05, 20).translate([14.1, -5.6, 1.9])]
    cove = lambda q, z: [(x, y, z) for x in (xm - 0.1, x1 - 0.7 - q) for y in (-D + 0.7 + q, D - 0.7 - q)]
    pen.append(box([xm - 0.1, -D, H - 2.6], [x1, D, H + 0.01]) - M.hull_points(cove(0.0, H - 2.61) + cove(2.61, H)) - box([-99, -99, 0], [xm, 99, 99]) - box([xm - 1, -D + 3.3, H - 0.02], [x1 - 3.3, D - 3.3, H + 1]))
    pen.append(M.hull_points([(x, y, z) for y in (-D + 0.7, D - 0.7) for x, z in ((xm - 0.1, H - 2.7), (xm - 0.1, H + 0.01), (xm + 2.4, H - 0.2), (xm + 2.4, H + 0.01))]))
    body = union(m) + house + union(f) - union(bob) + union(pen)
    # the roof: hipped, corrugated, its underside sloped out to the eaves
    e, rise = 1.4, 6.4
    A = lambda o, z: [(x, y, z) for x in (x0 - o, x1 + o) for y in (-D - o, D + o)]
    r = [M.hull_points(A(0.0, H) + A(e, H + e) + A(e, H + e + 0.5))]
    zt = H + e + 0.5
    ry = D + e
    r.append(M.hull_points(A(e, zt - 0.01) + [(x, 0.0, zt + rise) for x in (x0 + ry * 0.75, x1 - ry * 0.75)]))
    roof = union(r)
    ribs = [box([x - 0.24, -30, zt - 2], [x + 0.24, 30, zt + 20]) for x in np.arange(x0 - e + 0.45, x1 + e, 0.95)]
    up = lambda dz: M.hull_points([(x, y, zt - 0.5 + dz) for x, y, _ in A(e, 0)] + [(x, 0.0, zt + rise + dz) for x in (x0 + ry * 0.75, x1 - ry * 0.75)] + [(x, y, zt - 0.5) for x, y, _ in A(e, 0)])
    hips = M.hull_points([(x0 - e, -ry, zt - 9), (x0 - e, ry, zt - 9), (x0 + ry * 0.75, 0, zt - 9), (x0 - e, -ry, zt + 20), (x0 - e, ry, zt + 20), (x0 + ry * 0.75, 0, zt + 20)]) + M.hull_points([(x1 + e, -ry, zt - 9), (x1 + e, ry, zt - 9), (x1 - ry * 0.75, 0, zt - 9), (x1 + e, -ry, zt + 20), (x1 + e, ry, zt + 20), (x1 - ry * 0.75, 0, zt + 20)])
    ribs2 = [box([-40, y - 0.24, zt - 2], [40, y + 0.24, zt + 20]) for y in np.arange(-ry + 0.45, ry, 0.95)]
    corr = ((up(0.3) ^ union(ribs)) - hips) + ((up(0.3) ^ union(ribs2)) ^ hips)
    roof = roof + corr
    rx0, rx1 = x0 + ry * 0.75, x1 - ry * 0.75
    cap = [rod((rx0 - 0.2, 0, zt + rise), (rx1 + 0.2, 0, zt + rise), 0.62)] + [rod((sx, sy * ry * 0.98, zt + 0.05), (rx, 0, zt + rise), 0.5) for sx, rx in ((x0 - e * 0.98, rx0), (x1 + e * 0.98, rx1)) for sy in (-1, 1)]
    birds = [pigeon(1.1, t).translate([x, 0, zt + rise + 0.42]) for x, t in zip(np.linspace(rx0 + 0.6, rx1 - 0.4, 6), (-70, -110, 80, -60, -95, 60))]
    birds.append(pigeon(1.1, -75).translate([4.4, -5.6, zt + rise * 0.46 + 0.15]))
    top = union([roof] + cap + birds) ^ box([-60, -60, H - 0.001], [60, 60, 80])
    return body + top


def scene_rooftops():
    """A row of old city roofs behind their brick parapet, everything on them."""
    s = {}
    X, Y, P = 87.0, 55.0, 10.0
    F._put(s, "street", box([-X - 9, -Y - 12, -0.6], [X + 9, Y + 9, 0.3]))
    F._put(s, "roofbrick", box([-X, -Y, 0.2], [X, Y, P - 0.2]))
    nx, ny = 71, 44
    F._put(s, "roofbrick", union([brickwork(2.4 * n + 1.2, 1.2, P - 0.2, [0.0] * 8, 40 + k).rotate([0, 0, a]).translate([x, y, 0]) for k, (n, a, x, y) in enumerate(((nx, 0, 0, -Y + 1.4), (nx, 0, 0, Y - 1.4), (ny, 90, -X + 1.4, 0), (ny, 90, X - 1.4, 0)))]))
    o = CS.square((2 * X, 2 * Y)).translate((-X, -Y))
    F._put(s, "coping", ext_z(o.offset(0.5) - o.offset(-3.2), P + 6.1, P + 7.2) - union([box([x - 0.12, -99, P + 7.0], [x + 0.12, 99, P + 9]) for x in np.arange(-X + 9, X, 9.5)]))
    corn = union([box([-X - e, -Y - e, z0], [X + e, -Y + 1, z1]) for e, z0, z1 in ((0.8, 4.2, 5.2), (2.4, 5.8, 7.0), (3.4, 7.0, 8.0))] + [box([x - 0.6, -Y - 2.0, 4.6], [x + 0.6, -Y, 6.0]) for x in np.arange(-X + 1.5, X, 4.0)])
    F._put(s, "coping", corn)
    tar = box([-X + 2, -Y + 2, 1.0], [X - 2, Y - 2, P]) - union([box([-X, y - 0.12, P - 0.12], [X, y + 0.12, P + 1]) for y in np.arange(-Y + 10, Y, 10.4)])
    F._put(s, "tar", tar)
    rng = np.random.default_rng(3)
    F._put(s, "patch", union([box([-w, -h, P - 0.1], [w, h, P + 0.12]).rotate([0, 0, rng.uniform(-6, 6)]).translate([x, y, 0]) for x, y, w, h in ((-33, -42, 9, 5), (30, -41, 7, 6), (2, 46, 10, 4), (-66, -20, 5, 8), (62, -4, 5, 6))]))
    put = lambda m, c, ch, x, y, rz=0.0, z=P, **k: show_at(s, m, c, ch, x, y, z, rz, **k)
    put(tank_tower(), "Black", None, -59, 27, 180.0, P + 47.2, tilt=180.0)
    put(water_tank(), "Cocoa Brown", (RT_WOOD, "Light Gray"), -59, 27, 0.0, P + 47.2)
    put(cooling_tower(), "Cocoa Brown", (RT_WOOD, "Light Gray"), 22, 34)
    put(stair_house(), "Silver", None, -17, 10)
    put(stair_door(), "Red", None, -17, 11.2, 0.0, P + 1.6, stand=True)
    put(pigeon_loft(), "Marine Blue", (RT_LOFT, "Light Gray"), 64, 24)
    put(chimney_row(), "Brown", (RT_BRICK, "Caramel"), 79.5, -14, 90)
    put(chimney_square(), "Brown", (RT_BRICK, "Caramel"), -76, -44)
    put(chimney_cap(), "Brown", (RT_BRICK, "Caramel"), -79, -10, 90)
    c, l = skylight_curb(), skylight_lid()
    lift = 3.0 + 0.5 * math.tan(math.radians(SK_A)) * (SK_D - 1.0)
    for x, y in ((-49, -20), (-17, -20)):
        put(c, "Titan Gray", None, x, y)
        put(l, "Black", (RT_GLASS, "Mistletoe Green"), x, y, 0.0, P + lift, tilt=SK_A)
    for x, y in ((6, -20), (18, -41)):
        put(turbine_vent(), "Silver", None, x, y, 15)
    for x, y in ((25, -9), (41, -29)):
        put(mushroom_fan(), "Silver", None, x, y)
    g = gooseneck()
    put(g, "Silver", None, 50, -6, -90, stand=True)
    put(g, "Silver", None, 58, -24, 0, stand=True)
    pv = pipe_vents()
    put(pv, "Silver", None, -52, -44, 0)
    put(pv, "Silver", None, -6, -41, 0)
    put(roof_hatch(), "Titan Gray", None, -29, -44, 0)
    put(roof_hatch(), "Titan Gray", None, 63, 2, 0)
    put(roofers_stock(), "Caramel", (RT_PAL, "Black"), 68, -42, 12)
    return s


STANDINS = {"street": ["#6E6C68", 0.95, 0.0], "roofbrick": ["#7A4436", 0.9, 0.0], "coping": ["#B9B2A2", 0.85, 0.0], "tar": ["#5B5956", 0.95, 0.0], "patch": ["#45433F", 0.9, 0.0]}
SCENES = {"rooftops": scene_rooftops}
