"""Scenery packs, second batch (SCENERY_BATCH2.md): the pumpkin patch. Same rules as hoarch.scenes2."""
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
from .locoengine import bolt_y, cyl_x, ext_z, rrect
from .scenes2 import _blooms, blob, loft, show_at, sq
from .scenes2d import rod
from .storefront import text_cs

S2 = math.sqrt(2.0)
VINE_Z = 0.6                 # the patch: vines below, pumpkins above
BIN_Z = 5.6                  # bins and baskets: wood below, pumpkins above
WAGON_Z = 1.6                # the hay wagon's deck: boards below, bales above
CROW_Z = 21.0                # the scarecrow: coat below, sack head and straw hat above
MUM_Z = 4.0                  # boxes of mums: wood below, flowers above
BALE_Z = 4.4                 # jack-o'-lanterns: the straw bale below, the pumpkin above
BOARD_Z = 1.0                # signs: board below, letters above


def pumpkin(r, seed=0, stem=True, ribs=None, drop=0.0):
    """A ribbed pumpkin on z = 0, its flat bottom flaring at 45 degrees; ``drop`` adds a point below, for one that
    sits on others."""
    rng = np.random.default_rng(seed)
    n = ribs or int(rng.integers(9, 12))
    hz = rng.uniform(0.92, 1.08)
    prof = smooth([(0.6, 0.0), (0.86, 0.25), (1.0, 0.62), (0.99, 0.98), (0.82, 1.3), (0.5, 1.47), (0.2, 1.4)], 4)
    a0 = rng.uniform(0, 6)
    rings = []
    for q, z in prof:
        k = 0.13 * min(q / 0.6, 1.0)
        rings.append((r * z * hz, [((q * r * (1 - k * (1 - abs(math.cos(n * a / 2.0 + a0)) ** 0.7))) * math.cos(a), (q * r * (1 - k * (1 - abs(math.cos(n * a / 2.0 + a0)) ** 0.7))) * math.sin(a))
                                   for a in np.linspace(0, 2 * math.pi, n * 8, endpoint=False)]))
    m = [loft(rings)]
    if stem:
        t = rng.uniform(0, 6.28)
        m.append(M.hull(M.cylinder(0.05, 0.3 * r, 0.3 * r, 6).translate([0, 0, 1.36 * r * hz]) + M.cylinder(0.05, 0.17 * r, 0.17 * r, 6).translate([0.18 * r * math.cos(t), 0.18 * r * math.sin(t), 1.36 * r * hz + 0.5 * r])))
    if drop:
        m.append(M.cylinder(drop, max(0.6 * r - drop, 0.1), 0.6 * r, 16).translate([0, 0, -drop]))
    return union(m)


def _leaf(x, y, r, a):
    """A five-lobed vine leaf (a section)."""
    pts = [polar(r * (1.0 if k % 2 == 0 else 0.68) * (0.35 if k == 5 else 1.0), a + 36 * k + 180, (x, y)) for k in range(10)]
    return poly(pts)


@solid
def patch():
    """A stretch of the pumpkin field: the vines and their leaves, and seven or eight pumpkins of all sizes among them."""
    rng = np.random.default_rng(31)
    L, W = 42.0, 15.0
    vines, leaves = [], []
    for y0, ph in ((-3.6, 0.0), (0.4, 1.7), (4.0, 3.6)):
        pts = [(x, y0 + 1.1 * math.sin(0.33 * x + ph)) for x in np.linspace(-L / 2 + 1.5, L / 2 - 1.5, 26)]
        vines.append(stroke(pts, 0.75))
        for x, y in pts:
            for s in (-1, 1):
                leaves.append((x + rng.uniform(-0.7, 0.7), y + s * rng.uniform(0.9, 2.3), rng.uniform(1.15, 1.75), rng.uniform(0, 360)))
    mat = cs_union([_leaf(*q).offset(0.16, JoinType.Round) for q in leaves] + [v.offset(0.35, JoinType.Round) for v in vines])
    parts = [ext_z(mat.offset(0.45, JoinType.Round).offset(-0.45, JoinType.Round), 0, 0.4)]
    parts.append(ext_z(cs_union([_leaf(x, y, r * 0.92, a) for x, y, r, a in leaves[::2]] + vines), 0.38, VINE_Z))
    spots = [(-16.5, -2.6, 2.5), (-12.0, 3.0, 2.0), (-7.0, -1.0, 2.9), (-1.6, 3.2, 1.8), (1.6, -2.8, 2.35), (7.0, 1.9, 3.1), (11.4, -3.2, 1.9), (15.6, 1.4, 2.5)]
    for k, (x, y, r) in enumerate(spots):
        parts.append(ext_z(circle((x, y), 0.68 * r, 24), 0, VINE_Z))
        p = pumpkin(r, 40 + k)
        if k in (2, 6):                                                          # two have rolled on their sides
            p = p.rotate([24, 0, 50 * k]).translate([0, 0, 0.0])
            p = p.translate([0, 0, -p.bounding_box()[2] - 0.35 * r]) ^ box([-9, -9, 0], [9, 9, 9])
        parts.append(p.translate([x, y, VINE_Z - 0.01]))
    return union(parts)


def _heap(spots, z, seed):
    return [pumpkin(r, seed + k, drop=d).translate([x, y, z + dz]) for k, (x, y, r, dz, d) in enumerate(spots)]


@solid
def bin_():
    """A slatted field bin heaped with pumpkins."""
    a, b = 6.6, 5.0
    m = [box([-a, -b, 0], [a, b, 0.9]) - union([along_x(poly([(y - 0.9, -1), (y + 0.9, -1), (y + 0.9, 0.0), (y + 0.4, 0.5), (y - 0.4, 0.5), (y - 0.9, 0.0)]), -9, 9) for y in (-2.3, 2.3)]), box([-a + 0.55, -b + 0.55, 0.5], [a - 0.55, b - 0.55, BIN_Z])]
    for k in range(3):                                                           # slats
        z0 = 1.15 + 1.5 * k
        m.append(box([-a, -b, z0], [a, b, z0 + 1.2]) - box([-a + 0.5, -b + 0.5, 0], [a - 0.5, b - 0.5, 9]))
    for sx in (-1, 1):
        for sy in (-1, 1):
            x0, x1 = sorted((sx * (a + 0.3), sx * (a - 0.9)))
            y0, y1 = sorted((sy * (b + 0.3), sy * (b - 0.9)))
            m.append(box([x0, y0, 0], [x1, y1, BIN_Z]))
    m += [bolt_y(sx * (a - 0.3), sy * (b + 0.3), 1.75 + 1.5 * k, sy, 0.17) for sx in (-1, 1) for sy in (-1, 1) for k in range(3)]
    s = [(-4.2, -2.4, 2.1, 0, 0), (0.1, -2.6, 2.0, 0, 0), (4.2, -2.3, 2.15, 0, 0), (-4.1, 2.3, 2.05, 0, 0), (0.0, 2.2, 2.2, 0, 0), (4.3, 2.4, 1.95, 0, 0), (-2.1, 0.0, 2.1, 1.9, 1.2), (2.2, 0.1, 2.0, 1.95, 1.2)]
    fill = M.hull(box([-a + 0.6, -b + 0.6, BIN_Z - 0.01], [a - 0.6, b - 0.6, BIN_Z + 0.3]) + box([-2.8, -1.2, BIN_Z + 1.6], [2.8, 1.2, BIN_Z + 1.7]))
    return union(m + _heap(s, BIN_Z - 0.01, 70) + [fill])


@solid
def basket():
    """A bushel basket of little pumpkins and gourds."""
    m = [rev_z([(0, 0), (3.5, 0), (3.95, BIN_Z - 1.2), (4.0, BIN_Z - 1.1), (4.0, BIN_Z), (0, BIN_Z)], 48)]
    m += [M.hull(union([box([3.2, -0.42, 0], [3.68, 0.42, 0.05]), box([3.6, -0.5, BIN_Z - 1.1], [4.06, 0.5, BIN_Z - 1.05])])).rotate([0, 0, 360.0 * k / 20]) for k in range(20)]
    m.append(rev_z([(3.4, 2.0), (3.9, 2.2), (3.95, 2.9), (3.5, 3.1)], 48))
    m += [chain([(s * 3.9, -1.1, BIN_Z - 1.0, 0.3), (s * 4.55, -0.6, BIN_Z - 0.45, 0.3), (s * 4.55, 0.6, BIN_Z - 0.45, 0.3), (s * 3.9, 1.1, BIN_Z - 1.0, 0.3)], 10) ^ box([-9, -9, 0], [9, 9, BIN_Z]) for s in (-1, 1)]
    s = [(*polar(2.35, 60 * k + 10), 1.3 + 0.12 * (k % 3), 0, 0) for k in range(6)] + [(0.0, 0.0, 1.45, 1.0, 0.9), (1.5, 1.2, 1.1, 1.75, 0.9), (-1.5, 0.9, 1.2, 1.7, 0.9), (0.1, -1.7, 1.15, 1.7, 0.9)]
    return union(m + _heap(s, BIN_Z - 0.01, 90) + [M.cylinder(1.4, 3.4, 1.2, 24).translate([0, 0, BIN_Z - 0.01])])


def jack(face=0, r=4.4):
    """A carved jack-o'-lantern, its lid cut round the stem."""
    m = pumpkin(r, 7 + face, ribs=11)
    k = r / 4.4
    if face == 0:                                                                # the grin
        eyes = [poly([(s * 1.0, 3.6), (s * 2.5, 3.5), (s * 1.55, 5.0)]) for s in (-1, 1)] + [poly([(-0.45, 2.9), (0.45, 2.9), (0, 3.6)])]
        mouth = poly([(-2.9, 2.7), (-1.6, 1.7), (0, 1.35), (1.6, 1.7), (2.9, 2.7), (1.6, 2.35), (0, 2.1), (-1.6, 2.35)]) - cs_union([CS.square((0.62, 0.55)).translate((-1.5, 1.95)), CS.square((0.62, 0.55)).translate((0.85, 1.9)), CS.square((0.6, 0.5)).translate((-0.3, 1.2))])
    elif face == 1:                                                              # the howl
        eyes = [circle((s * 1.45, 4.1), 0.75, 20) - circle((s * 1.3, 4.0), 0.26, 10) for s in (-1, 1)] + [poly([(-0.35, 3.0), (0.35, 3.0), (0, 3.45)])]
        mouth = circle((0, 1.95), 0.95, 24).scale((1.25, 0.9)) - cs_union([CS.square((0.5, 0.5)).translate((-0.7, 2.35)), CS.square((0.5, 0.5)).translate((0.2, 1.05))])
    else:                                                                        # the scowl
        eyes = [poly([(s * 0.6, 3.5), (s * 2.6, 3.7), (s * 2.7, 4.9)]) for s in (-1, 1)] + [poly([(-0.4, 2.75), (0.4, 2.75), (0, 3.35)])]
        z = [(-2.8, 1.8), (-2.1, 2.5), (-1.4, 1.8), (-0.7, 2.5), (0, 1.8), (0.7, 2.5), (1.4, 1.8), (2.1, 2.5), (2.8, 1.8)]
        mouth = poly(z + [(x, y - 0.75) for x, y in z[::-1]])
    cut = along_y(cs_union(eyes + [mouth]).scale((k, k)), -20, 0)
    core = M.sphere(1.0, 40).scale([0.8 * r, 0.8 * r, 0.64 * r]).translate([0, 0, 0.72 * r])
    lid = rev_z([(0.52 * r, 1.36 * r), (0.56 * r, 1.36 * r), (0.56 * r, 2 * r), (0.52 * r, 2 * r)], 40)
    return m - (cut - core) - lid


@solid
def shock():
    """A corn shock: stalks stood on end and tied, the dry leaves hanging and the tassels spread."""
    rng = np.random.default_rng(15)
    m = [rev_z([(0, 0), (3.6, 0), (3.0, 4.0), (1.45, 14.0), (1.45, 15.2), (1.9, 18.5), (0, 20.0)], 24)]
    for j, (R, n) in enumerate(((4.0, 20), (3.1, 13))):
        for k in range(n):
            a = 360.0 * (k + 0.5 * j) / n + rng.uniform(-5, 5)
            t = rng.uniform(0.9, 1.15)
            q = [(*polar(R * rng.uniform(0.95, 1.08), a), 0.3), (*polar(1.55, a + 9), 14.5), (*polar(2.5 * t, a + 16), 20.5 + 2.4 * rng.random())]
            m += [rod(q[0], q[1], 0.42, 0.36, 7), rod(q[1], q[2], 0.36, 0.26, 7)]
            m.append(M.hull(M.sphere(0.34, 6).translate(list(q[2])) + M.sphere(0.12, 6).translate([q[2][0] * 1.12, q[2][1] * 1.12, q[2][2] + 1.5])))
            if rng.random() < 0.75:                                              # a leaf folded down the outside
                z0 = rng.uniform(3.0, 10.5)
                r0, r1 = (np.interp(z, [0.3, 14.5], [R * 1.02, 1.55]) for z in (z0, z0 + 2.4))
                c, d, e = polar(r0 + 0.1, a + 6), polar(r1 + 0.95, a + 3), polar(r1 + 0.1, a)
                m.append(M.hull_points([(*c, z0), (c[0] + 0.3, c[1] - 0.2, z0 + 0.2), (*d, z0 + 2.2), (d[0] - 0.3, d[1] + 0.3, z0 + 2.5), (*e, z0 + 3.2), (e[0] * 0.8, e[1] * 0.8, z0 + 2.8)]))
    m.append(rev_z([(1.2, 13.7), (2.05, 14.3), (2.05, 14.9), (1.2, 15.4)], 24))
    return union(m) ^ box([-20, -20, 0], [20, 20, 40])


@solid
def scarecrow():
    """A scarecrow on its pole, arms out in a ragged coat, a sack for a head and straw sticking out under its hat."""
    rng = np.random.default_rng(2)
    m = [rev_z([(0, 0), (4.6, 0), (4.4, 0.5), (2.2, 1.2), (1.2, 2.0), (0, 2.0)], 18), sq([(0, 0), (0.85, 0), (0.85, 19), (0, 19)])]
    n = 96
    ring = lambda rx, ry, f, jag=0.0: [(rx * (1 + f * math.cos(9 * a + 1)) * math.cos(a), ry * (1 + f * math.cos(9 * a + 1)) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    m.append(loft([(4.4, ring(0.9, 0.9, 0)), (6.3, ring(2.75, 2.1, 0.1)), (7.6, ring(2.7, 2.0, 0.11)), (11.5, ring(1.95, 1.55, 0.06)), (12.4, ring(1.9, 1.5, 0.05)), (16.0, ring(2.35, 1.55, 0.03)), (18.4, ring(2.3, 1.35, 0.0)), (19.4, ring(1.3, 1.1, 0.0)), (CROW_Z, ring(0.95, 0.95, 0))]))
    for s in (-1, 1):                                                            # sleeves, tattered below at 45 degrees
        top = [(s * 1.0, 18.9), (s * 9.2, 20.9), (s * 9.7, 20.2), (s * 9.2, 19.2)]
        x, low = 9.2, [(s * 9.2, 19.2)]
        while x > 2.6:
            low += [(s * (x - 0.42), 19.2 - 0.92 * (9.2 - x) - 0.2), (s * (x - 0.95), 19.2 - 0.92 * (9.2 - x) - 0.87)]      # always lower toward the coat
            x -= 0.95
        sec = poly(top + low[1:] + [(s * 1.0, low[-1][1] - 1.2)])
        m.append(along_y(sec, -0.85, 0.85))
        m.append(M.hull(along_y(poly([(s * 1.0, 18.7), (s * 9.2, 20.7), (s * 9.5, 20.0), (s * 1.0, 16.2)]), -1.05, 1.05) + rod((s * 1.2, 0, 18.1), (s * 8.8, 0, 20.1), 0.6)))
        for k in range(7):                                                       # straw at the cuffs
            a = rng.uniform(-35, 50)
            m.append(rod((s * 9.2, rng.uniform(-0.5, 0.5), 20.1), (s * (9.2 + 2.0 * math.cos(math.radians(a * 0.5))), rng.uniform(-1.0, 1.0), 20.4 + 2.1 * rng.uniform(0.75, 1.0)), 0.24, 0.16, 6))
    m += [along_y(rrect(x - 0.65, z - 0.65, x + 0.65, z + 0.65, 0.1), -2.35, -1.0) for x, z in ((1.25, 8.4),)]       # a patch, buttons, a rope belt
    m += [chain([(s * 1.2, 0, 0.8, 1.3), (s * 1.15, 0, 3.2, 1.05), (s * 0.95, 0, 6.8, 1.2)], 16) for s in (-1, 1)]     # stuffed trousers, tied at the ankle
    m += [rod((s * 1.2 + 0.8 * math.cos(math.radians(a)), 0.8 * math.sin(math.radians(a)), 0.9), (s * 1.2 + 1.35 * math.cos(math.radians(a)), 1.35 * math.sin(math.radians(a)), 2.1), 0.26, 0.18, 6) for s in (-1, 1) for a in range(0, 360, 40)]
    m += [M.sphere(0.26, 8).translate([0, -1.62 + 0.05 * k, 13.4 + 1.6 * k]) for k in range(3)]
    m.append(loft([(11.4, ring(2.1, 1.7, 0.0)), (11.75, ring(2.3, 1.9, 0.0)), (12.2, ring(2.3, 1.9, 0.0)), (12.5, ring(2.0, 1.6, 0.0))]))
    zc = CROW_Z                                                                  # the sack head, its stitched grin
    head = rev_z(smooth([(0.95, zc - 0.01), (1.5, zc + 0.6), (2.05, zc + 1.7), (2.1, zc + 2.7), (1.7, zc + 3.6)], 5) + [(0, zc + 3.6), (0, zc - 0.01)], 32)
    m.append(head)
    m += [M.sphere(0.36, 10).translate([s * 0.8, -1.88, zc + 2.45]) for s in (-1, 1)] + [M.hull_points([(-0.3, -1.95, zc + 1.7), (0.3, -1.95, zc + 1.7), (0, -1.9, zc + 2.2), (0, -2.4, zc + 1.9), (0, -1.5, zc + 1.8)])]
    m += [M.sphere(0.2, 8).translate([x, -math.sqrt(max(0.0, 1.8 ** 2 - x * x)), zc + 1.15 + 0.28 * x * x]) for x in np.linspace(-1.25, 1.25, 8)]
    for k in range(22):                                                          # straw hair out from under the brim
        a = 360.0 * k / 22
        c, d = polar(1.75, a), polar(rng.uniform(2.7, 3.2), a + rng.uniform(-6, 6))
        m.append(rod((*c, zc + 2.25), (*d, zc + 3.55), 0.28, 0.22, 6))
    m.append(rev_z([(0, zc + 2.0), (1.95, zc + 2.0), (3.75, zc + 3.8), (3.85, zc + 4.05), (2.6, zc + 4.35), (2.1, zc + 4.7), (1.95, zc + 6.6), (1.5, zc + 7.1), (0.0, zc + 6.8)], 40))
    m.append(rev_z([(1.9, zc + 4.6), (2.25, zc + 4.75), (2.2, zc + 5.4), (1.9, zc + 5.6)], 40))
    m.append(M.hull(M.sphere(0.3, 8).translate([1.9, 0.6, zc + 5.0]) + M.sphere(0.16, 8).translate([2.5, 1.0, zc + 7.6])))     # a feather in the band
    return union(m) ^ box([-20, -20, 0], [20, 20, 60])


def _bale(L=10.4, W=5.0, H=4.2, seed=0):
    """A square bale: straw ends and two strings."""
    rng = np.random.default_rng(seed)
    m = box([-L / 2, -W / 2, 0], [L / 2, W / 2, H])
    cut = [box([x - 0.12, -9, -1], [x + 0.12, 9, 9]) - box([x - 1, -W / 2 + 0.22, 0.0], [x + 1, W / 2 - 0.22, H - 0.22]) for x in np.arange(-L / 2 + 0.9, L / 2 - 0.3, 0.86)]
    out = [m - union(cut)]
    out += [box([x - 0.2, -W / 2 - 0.1, 0], [x + 0.2, W / 2 + 0.1, H + 0.1]) for x in (-L * 0.2, L * 0.2)]
    for _ in range(26):                                                          # loose straw on the ends
        s = rng.choice((-1, 1))
        y, z = rng.uniform(-W / 2 + 0.4, W / 2 - 0.4), rng.uniform(0.5, H - 0.6)
        out.append(M.hull(M.sphere(0.24, 6).translate([s * (L / 2 - 0.05), y, z]) + M.sphere(0.16, 6).translate([s * (L / 2 + 0.05), y + rng.uniform(-0.5, 0.5), z + 0.55])))
    return union(out)


@solid
def bale():
    """One square bale."""
    return _bale(seed=1)


@solid
def bale_stack():
    """A stepped stack of six bales, the way they are set out for photographs."""
    m = [_bale(seed=k).translate([0, (k - 1) * 5.15, 0]) for k in range(3)] + [_bale(seed=5).rotate([0, 0, 90]).translate([-2.55, 1.2, 4.18]), _bale(seed=6).rotate([0, 0, 90]).translate([2.65, 1.6, 4.18])]
    return union(m + [_bale(seed=7).translate([0.2, 3.6, 8.36])])


@solid
def wagon_bed():
    """The hay wagon's deck, dressed for hayrides: bales round the edge to sit on, a rack at the front."""
    a, b = 25.0, 11.4
    m = [box([-a, -b, 0], [a, b, WAGON_Z]) - union([box([-30, y - 0.1, WAGON_Z - 0.3], [30, y + 0.1, 9]) for y in np.arange(-b + 1.75, b - 0.5, 1.75)] + [box([-30, y - 0.1, -1], [30, y + 0.1, 0.3]) for y in np.arange(-b + 1.75, b - 0.5, 1.75)])]
    m += [box([-a - 0.6, -b - 0.4, 0], [-a + 0.4, b + 0.4, WAGON_Z]), box([a - 0.4, -b - 0.4, 0], [a + 0.6, b + 0.4, WAGON_Z])]
    z = WAGON_Z - 0.02
    for s in (-1, 1):
        m += [_bale(seed=20 + k + s).translate([-13.9 + 11.0 * k, s * 8.6, z]) for k in range(4)]
    m += [_bale(seed=33).rotate([0, 0, 90]).translate([-21.6, 0, z]), _bale(seed=34).translate([-3.0, 0.3, z]), _bale(seed=35).rotate([0, 0, 8]).translate([8.6, -0.3, z]), _bale(seed=36).rotate([0, 0, 82]).translate([3.0, 0.2, z + 4.18])]
    rack = [CS.square((1.2, 17.0)).translate((y - 0.6, 0)) for y in (-10.4, -5.2, 0.0, 5.2, 10.4)] + [bar((-10.4, 5.0), (10.4, 5.0), 1.0), bar((-10.4, 10.2), (10.4, 10.2), 1.0), bar((-11.0, 16.0), (11.0, 16.0), 1.3)] + [bar((s * 10.4, 5.0), (s * 5.2, 10.2), 0.8) for s in (-1, 1)] + [bar((s * 5.2, 10.2), (0, 15.4), 0.8) for s in (-1, 1)]
    m.append(along_x(cs_union(rack), a - 0.9, a + 0.4).translate([0, 0, z]))
    m += [M.hull(box([a - 5.4, s * 10.4 - 0.5, z], [a - 4.2, s * 10.4 + 0.5, z + 0.1]) + box([a - 1.0, s * 10.4 - 0.5, z + 4.4], [a - 0.6, s * 10.4 + 0.5, z + 4.5]) + box([a - 1.0, s * 10.4 - 0.5, z], [a - 0.6, s * 10.4 + 0.5, z + 0.1])) for s in (-1, 1)]
    return union(m)


@solid
def wagon_gear():
    """The hay wagon's running gear, printed upside down: bolsters, reach and hounds, four spoked wheels, the tongue on
    its prop. The deck glues across the bolsters."""
    zc, r = 5.6, 6.0
    m = [box([-15.0, -0.95, 0], [15.0, 0.95, 2.2])]
    m += [ext_z(cs_union([bar((-14, s * 6.0), (2.0, 0.6 * s), 1.2), bar((14.0, s * 6.0), (4.0, 0.6 * s), 1.2)]), 0, 1.6) for s in (-1, 1)]
    for x in (-14.0, 14.0):
        m += [box([x - 1.6, -10.4, 0], [x + 1.6, 10.4, 1.6]), M.hull(box([x - 1.3, -7.6, 1.5], [x + 1.3, 7.6, 1.6]) + box([x - 1.0, -7.2, zc + 0.9], [x + 1.0, 7.2, zc + 1.0]))]
        for s in (-1, 1):
            y0, y1 = sorted((s * 8.4, s * 10.0))
            foot = poly([(-2.88, 0), (2.88, 0), (r / S2, zc - r / S2), (-r / S2, zc - r / S2)])
            rim = cs_union([circle((0, zc), r, 72), foot]) - circle((0, zc), r - 1.05, 64)
            sp = cs_union([bar((0, zc), polar(r - 0.8, 30 * k + 15, (0, zc)), 0.8) for k in range(12)])
            tyre = cs_union([circle((0, zc), r, 72), foot]) - circle((0, zc), r - 0.45, 72)
            w = [along_y(cs_union([rim, sp]), y0 + 0.2, y1 - 0.2), along_y(tyre, y0, y1), cyl_y(min(s * 7.0, s * 10.5), max(s * 7.0, s * 10.5), 0, zc, 1.35, 28)]
            m += [q.translate([x, 0, 0]) for q in w]
    m.append(box([14.0, -0.8, 0], [34.0, 0.8, 1.6]))                             # tongue, its ring, its prop
    m.append(ext_z(circle((34.6, 0), 1.5, 28) - circle((34.6, 0), 0.7, 20), 0, 1.4))
    m.append(M.hull(box([29.4, -0.8, 1.5], [32.6, 0.8, 1.6]) + box([30.3, -0.8, 5.6], [31.7, 0.8, 5.7])) + box([30.3, -0.8, 5.6], [31.7, 0.8, zc + r]))
    return union(m) ^ box([-60, -40, 0], [60, 40, zc + r])


@solid
def farm_stand():
    """The farm stand: a board counter with sloping bins, plank ends and back, shelves of jugs and jars."""
    a, b, H = 16.0, 8.0, 22.0
    m = [box([-a, -b, 0], [a, b, 0.8]), box([-a, b - 1.2, 0], [a, b, H]), box([-a, -b, 0], [-a + 1.2, b, H]), box([a - 1.2, -b, 0], [a, b, H])]
    m.append(box([-a, -b, 0], [a, -b + 5.0, 8.6]))
    top = along_x(poly([(-b - 0.45, 8.15), (-b + 5.4, 8.6 + 1.6), (-b + 5.4, 8.6), (-b + 5.0, 8.2), (-b, 7.7)]), -a, a)
    m.append(top)
    m += [box([x - 0.35, -b - 0.45, 8.1], [x + 0.35, -b + 5.4, 9.2]) + M.hull(box([x - 0.35, -b - 0.45, 8.1], [x + 0.35, -b - 0.4, 9.2]) + box([x - 0.35, -b + 5.3, 8.6], [x + 0.35, -b + 5.4, 11.2])) for x in (-a + 0.35, -a / 3, a / 3, a - 0.35)]
    m.append(box([-0.8, -b, 8.0], [0.8, -b + 1.4, H]))                           # front posts, the header and its brackets
    m.append(box([-a, -b, H - 2.0], [a, -b + 1.4, H]))
    for x, s in ((-a + 1.2, 1), (a - 1.2, -1), (-0.8, -1), (0.8, 1)):
        m.append(along_y(poly([(x, H - 2.0), (x + s * 3.8, H - 2.0), (x, H - 5.8)]), -b, -b + 1.2))
    cut = [box([x - 0.1, -b - 1, 0.8], [x + 0.1, -b + 0.22, 7.6]) for x in np.arange(-a + 1.9, a - 0.8, 1.9)]
    cut += [box([-a - 1, y - 0.1, 0.8], [-a + 0.22, y + 0.1, H - 0.8]) for y in np.arange(-b + 1.9, b, 1.9)] + [box([a - 0.22, y - 0.1, 0.8], [a + 1, y + 0.1, H - 0.8]) for y in np.arange(-b + 1.9, b, 1.9)]
    cut += [box([x - 0.1, b - 0.22, 0.8], [x + 0.1, b + 1, H - 0.8]) for x in np.arange(-a + 1.9, a, 1.9)]
    m += [box([-a, b - 0.3, z], [a, b + 0.3, z + 1.1]) for z in (3.0, H - 4.0)]
    for z in (8.0, 14.4):                                                        # shelves, coved at 45 degrees, their jugs and jars
        m.append(along_x(poly([(b - 1.0, z - 3.3), (b - 4.6, z + 0.3), (b - 4.6, z + 1.0), (b - 1.0, z + 1.0)]), -a, a))
        for k, x in enumerate(np.arange(-a + 3.0, a - 2.0, 3.05)):
            if (k + int(z)) % 3:
                m.append(rev_z([(0, z + 0.9), (1.05, z + 0.9), (1.05, z + 2.4), (0.45, z + 3.2), (0.45, z + 3.7), (0, z + 3.7)], 18).translate([x, b - 3.0, 0]))
            else:
                m.append(rev_z([(0, z + 0.9), (0.85, z + 0.9), (0.85, z + 2.2), (0.95, z + 2.3), (0.95, z + 2.8), (0, z + 2.8)], 18).translate([x, b - 3.0, 0]))
    return union(m) - union(cut)


@solid
def stand_roof():
    """The stand's striped canvas roof with its scalloped edge; it glues flat on the walls."""
    a, b = 18.2, 10.6
    m = [box([-a, -b, 0], [a, b, 3.0]), along_x(poly([(-b, 2.99), (b, 2.99), (b, 3.2), (0.8, 7.9), (-0.8, 7.9), (-b, 3.2)]), -a, a)]
    n = 14
    for k in range(n):                                                           # stripes, raised every other one, run down into the scallops
        x0, x1 = -a + 2 * a * k / n, -a + 2 * a * (k + 1) / n
        if k % 2 == 0:
            m.append(along_x(poly([(-b - 0.0, 2.99), (b + 0.0, 2.99), (b, 3.55), (0.8, 8.25), (-0.8, 8.25), (-b, 3.55)]), x0, x1))
        sc = cs_union([circle(((x0 + x1) / 2, 1.35), (x1 - x0) / 2 - 0.02, 24), CS.square((x1 - x0 - 0.04, 1.8)).translate((x0 + 0.02, 1.35))]) ^ CS.square((99, 3.2)).translate((-50, 0))
        d = 0.5 if k % 2 == 0 else 0.3
        m += [along_y(sc, -b - d, -b + 0.1), along_y(sc, b - 0.1, b + d)]
    ns = 8
    for k in range(ns):
        y0, y1 = -b + 2 * b * k / ns, -b + 2 * b * (k + 1) / ns
        sc = cs_union([circle(((y0 + y1) / 2, 1.35), (y1 - y0) / 2 - 0.02, 24), CS.square((y1 - y0 - 0.04, 1.8)).translate((y0 + 0.02, 1.35))]) ^ CS.square((99, 3.2)).translate((-50, 0))
        m += [along_x(sc, -a - (0.5 if k % 2 == 0 else 0.3), -a + 0.1), along_x(sc, a - 0.1, a + (0.5 if k % 2 == 0 else 0.3))]
    return union(m) ^ box([-60, -60, 0], [60, 60, 40])


@solid
def stand_sign():
    """PUMPKINS, for the front of the stand."""
    b = rrect(-17.0, 0.0, 17.0, 6.4, 1.0)
    return ext_z(b, 0, BOARD_Z) + ext_z(cs_union([text_cs("PUMPKINS", 3.5, "roman", 0.12, 0.35).translate((0, 1.45)), b - b.offset(-0.5, JoinType.Miter)]), BOARD_Z - 0.01, BOARD_Z + 0.4)


@solid
def field_sign():
    """A roadside board on two stakes: HAYRIDES, with an arrow. It prints on its back."""
    b = poly([(-14.0, 11.6), (11.0, 11.6), (14.6, 16.0), (11.0, 20.4), (-14.0, 20.4)])
    m = [ext_z(b, 0, BOARD_Z)] + [ext_z(poly([(x - 0.9, 0.6), (x, -2.4), (x + 0.9, 0.6), (x + 0.9, 20.0), (x - 0.9, 20.0)]), 0, BOARD_Z) for x in (-7.5, 5.5)] + [ext_z(CS.square((14.0, 1.4)).translate((-8.0, 6.0)), 0, BOARD_Z)]
    ink = cs_union([text_cs("HAYRIDES", 2.4, "roman", 0.1, 0.2).translate((-1.0, 16.4)), text_cs("CIDER", 2.0, "roman", 0.1, 0.4).translate((-1.0, 13.0)), b - b.offset(-0.45, JoinType.Miter)])
    return union(m) + ext_z(ink, BOARD_Z - 0.01, BOARD_Z + 0.4)


@solid
def mums():
    """A slatted box of chrysanthemums, three plants in a row."""
    a, b = 6.6, 2.7
    m = [box([-a + 0.35, -b + 0.35, 0], [a - 0.35, b - 0.35, MUM_Z])]
    m += [box([-a, -b, 0.2 + 1.27 * k], [a, b, 1.25 + 1.27 * k]) for k in range(3)] + [box([-a, -b, 0], [a, b, 0.6])]
    m += [box([sx * (a - 0.45) - 0.65, sy * (b - 0.35) - 0.55, 0], [sx * (a - 0.45) + 0.65, sy * (b - 0.35) + 0.55, MUM_Z]) for sx in (-1, 1) for sy in (-1, 1)]
    return union(m + [_blooms("bloom", 2.55, MUM_Z - 0.01, 14 + k).translate([4.05 * (k - 1), 0, 0]) for k in range(3)])


@solid
def jack_bale(face=0, r=4.0):
    """A jack-o'-lantern set up on a straw bale."""
    return _bale(seed=40 + face) + jack(face, r).rotate([0, 0, (4, -6, 3)[face]]).translate([(0.6, -0.8, 0.3)[face], 0, BALE_Z - 0.25])


@solid
def rail_fence():
    """A run of split-rail fence, two stakes and three rails, printed on its face."""
    rng = np.random.default_rng(77)
    m = []
    for x in (-19.0, 0.0, 19.0):                                                 # posts, split from the log
        pts = [(x - 1.0, 0.0), (x, -2.4), (x + 1.0, 0.0), (x + 1.05, 6.0), (x + 0.9, 14.2), (x + 0.2, 15.2), (x - 0.9, 14.6), (x - 1.05, 7.0)]
        s = poly(pts)
        m += [ext_z(s, 0, 1.3), M.hull(ext_z(s.offset(-0.02), 1.28, 1.3) + ext_z(s.offset(-0.55), 1.95, 2.0))]
    for y in (3.4, 7.8, 12.2):
        for x0, x1 in ((-21.0, 1.6), (-1.6, 21.0)):
            dy = rng.uniform(-0.35, 0.35, 5)
            xs = np.linspace(x0, x1, 5)
            w = rng.uniform(0.7, 0.95, 5)
            off = 0.32 if x0 < -10 else -0.32
            s = poly([(x, y + off + d - q) for x, d, q in zip(xs, dy, w)] + [(x, y + off + d + q) for x, d, q in zip(xs[::-1], dy[::-1], w[::-1])])
            m.append(ext_z(s, 0, 0.95) + union([M.hull(ext_z(poly([(xa, y + off + da - qa + 0.35), (xb, y + off + db - qb + 0.35), (xb, y + off + db + qb - 0.35), (xa, y + off + da + qa - 0.35)]), 1.35, 1.4) + ext_z(poly([(xa, y + off + da - qa), (xb, y + off + db - qb), (xb, y + off + db + qb), (xa, y + off + da + qa)]), 0.9, 0.95)) for xa, xb, da, db, qa, qb in zip(xs, xs[1:], dy, dy[1:], w, w[1:])]))
    return union(m)


def scene_pumpkins():
    s = {}
    F._put(s, "soil", ext_z(rrect(-84, 4, 14, 58, 4.0), -0.6, 0.2))
    F._put(s, "path", ext_z(rrect(-92, -48, 92, -10, 3.0), -0.6, 0.15))
    p = patch()
    for x, y, a in ((-58, 16, 0), (-12, 17, 180), (-56, 36, 180), (-12, 37, 0)):
        show_at(s, p, "Mistletoe Green", (VINE_Z, "Pumpkin Orange"), x, y, 0.2, a)
    show_at(s, scarecrow(), "Dark Blue", (CROW_Z, "Desert Tan"), -34, 27, 0.2, 8)
    sh = shock()
    for x, y in ((-76, 49), (-34, 51), (8, 49), (24, 6)):
        show_at(s, sh, "Desert Tan", None, x, y, 0.1, 40 * x)
    f = rail_fence()
    for x in (-67, -25):
        show_at(s, f, "Dark Brown", None, x, 57, -2.4 + 2.4, 0, stand=True)
    for y in (18, 60 - 21):
        show_at(s, f, "Dark Brown", None, -88, y, 0, 90, stand=True)
    show_at(s, farm_stand(), "Caramel", None, 54, 24, 0.0, 0)
    show_at(s, stand_roof(), "Red", None, 54, 24, 22.0, 0)
    show_at(s, stand_sign(), "Ivory White", (BOARD_Z, "Pumpkin Orange"), 54, 24 - 11.0, 21.6 - 4.2, 0, stand=True)
    b, k = bin_(), basket()
    for x, y, a in ((32, 10, 10), (76, 8, -14), (76, 24, 80)):
        show_at(s, b, "Caramel", (BIN_Z, "Pumpkin Orange"), x, y, 0, a)
    for x, y in ((45, 6), (56, 5), (64, 9)):
        show_at(s, k, "Caramel", (BIN_Z, "Pumpkin Orange"), x, y, 0, 13 * x)
    for q, (x, y) in enumerate(((20, -9), (33, -11), (7, -11))):
        show_at(s, jack_bale(q, (4.0, 3.4, 3.7)[q]), "Desert Tan", (BALE_Z, "Pumpkin Orange"), x, y, 0.1, -14 + 10 * q)
    m = mums()
    for x, y in ((47, -3), (62, -2), (76, -6), (30, 24)):
        show_at(s, m, "Cocoa Brown", (MUM_Z, "Lemon Yellow"), x, y, 0, 7 * x)
    g = wagon_gear()
    zt = g.bounding_box()[5]
    F._put(s, "Mistletoe Green", g.rotate([180, 0, 0]).rotate([0, 0, 186]).translate([-38, -28, zt + 0.1]))
    show_at(s, wagon_bed(), "Mistletoe Green", (WAGON_Z, "Desert Tan"), -38, -28, zt + 0.1, 186)
    show_at(s, bale_stack(), "Desert Tan", None, 12, -40, 0.1, 20)
    show_at(s, bale_stack(), "Desert Tan", None, 78, -22, 0.1, -30)
    for x, y, a in ((30, -40, 10), (42, -24, 70), (54, -31, -12), (62, -16, 20)):
        show_at(s, bale(), "Desert Tan", None, x, y, 0.1, a)
    show_at(s, field_sign(), "Ivory White", (BOARD_Z, "Pumpkin Orange"), -78, -8, 0.0, 6, stand=True)
    return s


STANDINS = {"soil": ["#5E4630", 0.95, 0.0], "path": ["#A98F68", 0.95, 0.0]}
SCENES = {"pumpkins": scene_pumpkins}
