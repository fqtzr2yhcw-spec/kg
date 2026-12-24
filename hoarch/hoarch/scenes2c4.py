"""Scenery packs, second batch (SCENERY_BATCH2.md): the construction site. See hoarch.scenes2c for the rules."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads7c import bar
from .flatloads8 import chain
from .locoengine import bolt_x, bolt_y, bolt_z, ext_z, rrect
from .scenes2 import show_at
from .scenes2c import beam, rod
from .scenes2c3 import field
from .storefront import text_cs

S2 = math.sqrt(2.0)

JS_WC = 23.0                 # portable toilets: blue walls below, white roof above
JS_BIN = 16.0                # dumpsters: green box below, the debris above
JS_MAT = 0.6                 # cones, drums, A-frames: black rubber below, orange above
JS_BD = 1.2                  # barricade boards: white below, orange stripes above
JS_SIGN = 1.0                # signs: orange below, black legend above
JS_RUN = 4.2                 # mixer, barrows, light tower: black running gear below, yellow above
JS_PAL = 2.0                 # pallets: wood below, the goods above


# ================================================================== toilets and dumpsters
@solid
def toilet():
    """A portable toilet: moulded walls with corner columns and ribs, the door in its frame with latch, closer and
    figure, louvres under the eaves, a domed roof and the vent stack, on a skid with fork pockets."""
    X, Y, H = 6.3, 6.8, JS_WC
    m = [ext_z(rrect(-X - 0.5, -Y - 0.5, X + 0.5, Y + 0.5, 0.6), 0, 1.6), ext_z(rrect(-X, -Y, X, Y, 1.0), 1.5, H)]
    cut = [box([x - 1.2, -99, 0.5], [x + 1.2, 99, 1.2]) - box([-99, -Y + 1.2, 0], [99, Y - 1.2, 9]) for x in (-3.4, 3.4)]
    for s in (-1, 1):
        m += [box([min(s * (X - 0.1), s * (X + 0.32)), y - 0.35, 1.5], [max(s * (X - 0.1), s * (X + 0.32)), y + 0.35, 17.6]) for y in np.linspace(-4.4, 4.4, 5)]
        m.append(M.hull_points([(s * (X + e), y, z) for e, d in ((-0.1, 0.0), (0.4, 0.4)) for y in (-5.2 + d, 5.2 - d) for z in (17.4 + d, 22.4 - d)]))
        cut += [M.hull_points([(s * (X + e), y, z + dz) for e in (0.55, -0.35) for y in (-4.2, 4.2) for dz in (0.0, 0.5)]) for z in (18.4, 19.5, 20.6)]
    m += [box([x - 0.35, Y - 0.1, 1.5], [x + 0.35, Y + 0.32, 21.8]) for x in np.linspace(-4.2, 4.2, 5)]
    y0 = -Y
    m.append(box([-5.0, y0 - 0.45, 1.5], [5.0, y0 + 0.1, 22.2]))                 # door frame and door
    cut.append(box([-4.3, y0 - 1, 1.9], [4.3, y0 - 0.1, 21.6]) - box([-4.05, y0 - 1, 2.15], [4.05, y0 + 1, 21.35]))
    door = [box([-4.05, y0 - 0.4, 2.1], [4.05, y0 + 0.1, 21.4])]
    door += [M.hull_points([(x, y0 - e, z) for e, d in ((0.35, 0.0), (0.7, 0.35)) for x in (-3.3 + d, 3.3 - d) for z in (a + d, b - d)]) for a, b in ((3.0, 9.6), (15.8, 20.6))]
    door += [box([2.3, y0 - 0.8, 11.0], [3.6, y0 - 0.3, 14.2]), M.hull_points([(x, y0 - e, z) for x in (2.5, 3.0) for e, z in ((0.7, 11.3), (1.3, 11.9), (1.3, 13.2), (0.7, 13.2))])]
    fig = cs_union([circle((-0.9, 14.35), 0.55, 16), poly([(-1.7, 13.6), (-0.1, 13.6), (0.0, 12.0), (-0.4, 12.0), (-0.45, 10.6), (-1.35, 10.6), (-1.4, 12.0), (-1.8, 12.0)])])
    door.append(along_y(fig, y0 - 0.7, y0 - 0.3))
    door += [box([-4.5, y0 - 0.75, z], [-3.7, y0 - 0.2, z + 1.4]) for z in (4.0, 11.0, 18.0)]
    lo = union(m) - union(cut) + union(door)
    top = [M.hull(ext_z(rrect(-X - 0.4, -Y - 0.6, X + 0.4, Y + 0.4, 1.0), H - 0.01, H + 0.7) + ext_z(rrect(-X + 1.2, -Y + 1.4, X - 1.2, Y - 1.4, 1.6), H + 2.4, H + 2.5))]
    top += [M.hull_points([(x + dx, y, z) for dx in (-0.4, 0.4) for y, z in ((-Y - 0.6, H + 0.1), (-Y - 0.6, H + 1.0), (-Y + 1.3, H + 2.9), (Y - 1.3, H + 2.9), (Y + 0.4, H + 1.0), (Y + 0.4, H + 0.1))]) for x in (-3.4, 0.0, 3.4)]
    top += [M.cylinder(5.4, 0.85, 0.85, 20).translate([-X + 1.5, Y - 1.5, H]), rev_z([(0, H + 5.0), (0.85, H + 5.0), (1.2, H + 5.4), (1.2, H + 5.8), (0.3, H + 6.3), (0, H + 6.3)], 20).translate([-X + 1.5, Y - 1.5, 0])]
    return lo + union(top)


def _rubble(X, Y, z, seed, h=4.2, top=20.0):
    """A heap of demolition debris inside (+-X, +-Y) from z up: broken concrete, blocks, lath and studs on end, bent bar,
    torn sheet, bags."""
    rng = np.random.default_rng(seed)
    hf = lambda x, y: h * max(0.0, 1 - (abs(x) / X) ** 2.6) ** 0.8 * max(0.0, 1 - (abs(y) / Y) ** 2.4) ** 0.8
    m = [field(-X, X, -Y, Y, 0.8, lambda U, V: z + 0.15 + h * 0.86 * np.maximum(0, 1 - np.abs(U / X) ** 2.6) ** 0.8 * np.maximum(0, 1 - np.abs(V / Y) ** 2.4) ** 0.8 + rng.uniform(-0.2, 0.2, U.shape), z - 0.01)]
    n = int(X * Y / 2.6)
    for _ in range(n):
        x, y = rng.uniform(-X + 1.6, X - 1.6), rng.uniform(-Y + 1.6, Y - 1.6)
        r = rng.uniform(0.7, 1.7)
        P = rng.normal(size=(11, 3))
        P = P / np.linalg.norm(P, axis=1)[:, None] * r * np.array([1.2, 0.95, 0.75])
        m.append(M.hull_points([tuple(p) for p in P]).translate([x, y, z + hf(x, y) + 0.1 * r]))
    for _ in range(int(n / 7)):                                                  # blocks
        x, y = rng.uniform(-X + 3, X - 3), rng.uniform(-Y + 3, Y - 3)
        b = box([-2.3, -1.15, -1.1], [2.3, 1.15, 1.1]) - box([-1.7, -0.6, 0.2], [-0.35, 0.6, 9]) - box([0.35, -0.6, 0.2], [1.7, 0.6, 9])
        m.append(b.rotate([rng.uniform(-14, 14), rng.uniform(-14, 14), rng.uniform(0, 180)]).translate([x, y, z + hf(x, y) + 0.35]))
    for _ in range(int(n / 5)):                                                  # studs and pipe standing out of it
        x, y = rng.uniform(-X + 3.4, X - 3.4), rng.uniform(-Y + 3.4, Y - 3.4)
        l, t, a = rng.uniform(3.2, 5.6), rng.uniform(16, 36), rng.uniform(0, 360)
        w = rng.uniform(0.35, 0.8)
        q = box([-w, -0.36, -2.4], [w, 0.36, l]).rotate([0, t, a]).translate([x, y, z + hf(x, y)])
        if q.bounding_box()[0] > -X - 0.6 and q.bounding_box()[3] < X + 0.6 and q.bounding_box()[1] > -Y - 0.6 and q.bounding_box()[4] < Y + 0.6:
            m.append(q)
    return max((union(m) ^ box([-X - 0.6, -Y - 0.6, z - 0.01], [X + 0.6, Y + 0.6, z + top])).decompose(), key=lambda q: q.volume())


@solid
def rolloff():
    """A roll-off dumpster, heaped: long rails and cross channels, ground rollers, ribbed sides under a tube rail, the
    barn door with its hinges and ratchet latch, the cable hook at the front."""
    L, W, H = 29.0, 13.0, JS_BIN
    z0 = 2.2
    m = [box([-L, y - 1.0, 0], [L, y + 1.0, z0 + 0.1]) for y in (-5.0, 5.0)]
    m += [box([x - 0.8, -W + 0.2, 0], [x + 0.8, W - 0.2, z0 + 0.1]) for x in np.linspace(-L + 0.8, L - 0.8, 10)]
    m += [along_y(poly([(x - 0.7, 0), (x + 0.7, 0), (x + 1.4, 0.8), (x + 1.4, 1.9), (x + 0.8, 2.5), (x - 0.8, 2.5), (x - 1.4, 1.9), (x - 1.4, 0.8)]), s * W - 1.3, s * W + 1.3) ^ box([-99, -W - 0.9, 0], [99, W + 0.9, 9]) for x in (-L + 3.4, L - 3.4) for s in (-1, 1)]
    m.append(box([-L, -W, z0], [L, W, H]))
    ribs = []
    for s in (-1, 1):
        for x in np.linspace(-L + 4.2, L - 4.2, 9):
            ribs.append(M.hull_points([(x + dx * e, s * (W + p), z) for dx in (-1, 1) for e, p in ((0.95, -0.1), (0.6, 0.9)) for z in (z0 + 0.9 * (p > 0), H - 1.4)]))
        ribs.append(M.hull_points([(x, s * (W + p), z) for x in (-L, L) for p, z in ((-0.1, z0), (0.5, z0 + 0.5), (0.5, z0 + 1.3), (-0.1, z0 + 1.7))]))
        ribs.append(M.hull_points([(x, s * (W + p), z) for x in (-L - 0.6, L + 0.6) for p, z in ((-0.1, H - 2.9), (1.1, H - 1.7), (1.1, H - 0.4), (0.7, H), (-0.6, H))]))
    for s, x in ((-1, -L), (1, L)):
        ribs.append(M.hull_points([(x + s * p, y, z) for y in (-W - 0.6, W + 0.6) for p, z in ((-0.1, H - 2.7), (0.9, H - 1.7), (0.9, H - 0.4), (0.6, H), (-0.6, H))]))
    # the barn door at -x
    ribs += [M.hull_points([(-L - p, y, z + d) for y in (-W + 0.6, W - 0.6) for p, d in ((-0.1, 0.0), (0.7, 0.8), (0.7, 1.5), (-0.1, 2.3))]) for z in (3.0, 7.2, 10.6)]
    ribs += [box([-L - 0.7, y - 0.7, z0], [-L + 0.1, y + 0.7, H - 0.4]) for y in (-W + 0.7, W - 0.7, 0.0)]
    ribs += [M.cylinder(2.0, 0.85, 0.85, 16).translate([-L - 0.75, W + 0.2, z]) + M.hull(M.cylinder(0.05, 0.85, 0.85, 16).translate([-L - 0.75, W + 0.2, z]) + box([-L - 0.1, W - 0.5, z - 1.7], [-L + 0.1, W - 0.1, z - 1.6])) for z in (3.4, 7.6, 11.4)]
    ribs += [M.hull_points([(-L - p, y, z) for y in (-W + 0.4, -W + 1.8) for p, z in ((0.6, 4.0), (1.4, 4.9), (1.4, 12.2), (0.6, 12.9))]), M.hull_points([(-L - p, y, z) for y in (-W + 0.7, -W + 4.6) for p, z in ((1.0, 8.0), (1.9, 8.9), (1.9, 9.7), (1.0, 10.2))])]
    # the front: braces and the hook plate
    ribs += [M.hull_points([(L + p, y + dy, z) for dy in (-0.7, 0.7) for p, z in ((-0.1, z0), (0.8, z0 + 0.8), (0.8, H - 1.6), (-0.1, H - 1.0))]) for y in (-9.0, -4.6, 4.6, 9.0)]
    ribs += [M.hull_points([(L + p, y, z) for y in (-2.6, 2.6) for p, z in ((-0.1, 0.0), (1.2, 0.0), (1.2, 4.2), (-0.1, 5.6))]), M.hull_points([(L + p, y, z) for y in (-0.9, 0.9) for p, z in ((1.0, 0.0), (2.6, 0.0), (2.6, 1.9), (1.0, 3.6))])]
    lo = union(m + ribs)
    pl = [box([x - 2.6, s * W - 0.6 if s > 0 else -W - 0.62, 7.6], [x + 2.6, s * W + 0.62 if s > 0 else -W + 0.6, 11.2]) for x, s in ((0.0, -1), (0.0, 1))]
    return lo + union(pl) + _rubble(L - 1.4, W - 1.4, H, 5, 4.4)


@solid
def skip_bin():
    """A chain-lift skip, its ends raked, full to the rim: lifting lugs, side ribs, a lap at the drop door, on skids."""
    L, B, W, H = 21.0, 10.8, 10.6, JS_BIN
    z0 = 1.6
    m = [box([x - 1.4, -W + 0.4, 0], [x + 1.4, W - 0.4, z0 + 0.1]) for x in (-B + 1.4, 0.0, B - 1.4)] + [box([-B + 0.2, y - 0.8, 0], [B - 0.2, y + 0.8, z0 + 0.1]) for y in (-W + 1.2, W - 1.2)]
    sec = poly([(-B, z0), (B, z0), (L - 1.0, z0 + (L - 1.0 - B)), (L, 13.6), (L, H), (-L, H), (-L, 13.6), (-L + 1.0, z0 + (L - 1.0 - B))])
    m.append(along_y(sec, -W, W))
    for s in (-1, 1):
        m += [M.hull_points([(x + dx * e, s * (W + p), z) for dx in (-1, 1) for e, p in ((0.9, -0.1), (0.55, 0.7)) for z in (z0 + 0.8 * (p > 0) + max(0.0, abs(x) + 0.9 - B), H - 1.2)]) for x in (-8.0, 0.0, 8.0)]
        m.append(M.hull_points([(x, s * (W + p), z) for x in (-L, L) for p, z in ((-0.1, H - 2.6), (1.0, H - 1.5), (1.0, H - 0.3), (0.7, H), (-0.5, H))]))
        m += [M.hull(M.cylinder(1.5, 1.35, 1.35, 20).rotate([-90 * s, 0, 0]).translate([x, s * (W - 0.1), 11.4]) + box([x - 0.5, min(s * (W - 0.2), s * W), 8.4], [x + 0.5, max(s * (W - 0.2), s * W), 9.0])) for x in (-12.6, 12.6)]
        m += [M.cylinder(0.8, 0.8, 0.6, 16).rotate([-90 * s, 0, 0]).translate([x, s * (W + 1.35), 11.4]) for x in (-12.6, 12.6)]
    for s in (-1, 1):
        n = lambda t, p: (s * (B + t * (L - 1.0 - B) + p / S2), z0 + t * (L - 1.0 - B) - p / S2)      # the raked ends' ribs
        m += [M.hull_points([(n(t, p)[0], y + dy, n(t, p)[1]) for dy in (-0.7, 0.7) for t, p in ((0.05, -0.2), (0.26, 0.7), (0.94, 0.7), (1.0, -0.2))]) for y in (-6.4, 0.0, 6.4)]
        m.append(M.hull_points([(s * (L + p), y, z) for y in (-W - 0.6, W + 0.6) for p, z in ((-0.1, H - 2.4), (0.9, H - 1.4), (0.9, H - 0.3), (0.6, H), (-0.6, H))]))
    m += [box([-3.4, s * W - 0.6 if s > 0 else -W - 0.5, 6.0], [3.4, s * W + 0.5 if s > 0 else -W + 0.6, 9.6]) for s in (-1, 1)]
    return union(m) + _rubble(L - 1.3, W - 1.3, H, 9, 3.2, 7.4)


# ================================================================== traffic
def _cone(z=0.0):
    """A 28 in cone, its square foot and two collars."""
    return rev_z([(0, z), (1.7, z), (1.7, z + 0.55), (1.42, z + 0.75), (1.0, z + 3.7), (1.18, z + 3.75), (0.98, z + 5.2), (0.8, z + 5.25), (0.72, z + 5.8), (0.88, z + 5.85), (0.78, z + 6.6), (0.6, z + 6.65), (0.42, z + 8.1), (0, z + 8.1)], 24) + ext_z(rrect(-2.1, -2.1, 2.1, 2.1, 0.5), z, z + 0.5)


@solid
def cones():
    """Five cones set out on a strip of asphalt, and a stack of spares."""
    h = JS_MAT
    m = [ext_z(rrect(-21.0, -3.4, 21.0, 3.4, 0.8), 0, h)]
    m += [_cone().rotate([0, 0, t]).translate([x, y, h - 0.02]) for x, y, t in ((-18.0, 0.5, 8), (-11.6, 0.2, -5), (-5.2, 0.0, 12), (1.2, -0.3, 3), (7.6, -0.6, -9))]
    for k in range(5):
        z = h - 0.02 + 1.0 * k
        m.append(ext_z(rrect(-2.05, -2.05, 2.05, 2.05, 0.6), z, z + 0.5).rotate([0, 0, 4 * (-1) ** k]).translate([15.6, 0, 0]))
        m.append(ext_z(rrect(-1.65, -1.65, 1.65, 1.65, 0.7), z, z + 1.05).translate([15.6, 0, 0]))
    m.append(_cone().translate([15.6, 0, h - 0.04 + 5.0]))
    return union(m)


@solid
def drums():
    """Four channelizer drums on their rubber rings, one with a flasher."""
    h = JS_MAT
    m = [ext_z(cs_union([circle((x, y), 4.0, 40) for x, y in ((-10.5, 0.8), (-3.5, -0.6), (3.6, 0.9), (10.6, -0.4))] + [CS.square((21.0, 2.4)).translate((-10.5, -1.0))]), 0, h)]
    pr = [(0, 0), (3.0, 0), (3.0, 0.8), (2.72, 1.1), (2.72, 2.4), (2.95, 2.6), (2.95, 3.9), (2.62, 4.2), (2.62, 5.0), (2.85, 5.2), (2.85, 6.5), (2.5, 6.8), (2.5, 7.6), (2.7, 7.8), (2.7, 9.0), (2.35, 9.4), (1.9, 9.8), (0, 9.8)]
    d = rev_z(pr, 44) + M.hull_points([(x, y, z) for y in (-0.55, 0.55) for x, z in ((-1.7, 9.7), (1.7, 9.7), (-1.2, 10.9), (1.2, 10.9))]) - box([-0.75, -9, 9.9], [0.75, 9, 10.4])
    for i, (x, y, t) in enumerate(((-10.5, 0.8, 20), (-3.5, -0.6, -30), (3.6, 0.9, 70), (10.6, -0.4, 10))):
        m.append(d.rotate([0, 0, t]).translate([x, y, h - 0.02]))
    lamp = [box([-0.9, -0.7, 10.6], [0.9, 0.7, 12.6]), M.hull(M.cylinder(1.4, 1.55, 1.55, 24).rotate([90, 0, 0]).translate([0, 0.7, 14.4]) + box([-0.7, -0.7, 12.2], [0.7, 0.7, 12.3])), M.cylinder(0.5, 1.2, 1.0, 24).rotate([90, 0, 0]).translate([0, -0.7, 14.4]), M.cylinder(0.5, 1.2, 1.0, 24).rotate([-90, 0, 0]).translate([0, 0.7, 14.4])]
    m.append(union(lamp).rotate([0, 0, 10]).translate([10.6, -0.4, h - 0.02]))
    return union(m)


@solid
def aframe():
    """A folding A-frame barricade: two leaning panels with striped boards, a flasher on top, rubber feet."""
    h, X, Y, Z = JS_MAT, 4.8, 3.6, 13.0
    m = [box([-X - 0.3, s * Y - 1.2, 0], [X + 0.3, s * Y + 1.2, h]) for s in (-1, 1)]
    y = lambda z: Y - (Y - 0.45) * (z - h) / (Z - h)
    for s in (-1, 1):
        slab = lambda x0, x1, z0, z1, o=0.0: M.hull_points([(x, s * (y(z) + d), z) for x in (x0, x1) for z in (z0, z1) for d in (-0.5, 0.5 + o)])
        m += [slab(a, a + 1.3, h - 0.02, Z) for a in (-X, X - 1.3)] + [slab(-X, X, h - 0.02, 4.4), slab(-X, X, 7.6, Z)]
        for z0, z1 in ((1.1, 4.0), (8.0, 12.6)):                                 # stripes, standing off the boards
            sl = slab(-X, X, z0, z1, 0.28)
            st = union([M.hull_points([(u + dx + (z - z0), v, z) for dx in (0, 1.25) for v in (-9, 9) for z in (z0, z1)]) for u in np.arange(-X - 6, X, 2.5)])
            m.append(sl ^ st)
    m.append(box([-X, -0.95, Z - 0.6], [X, 0.95, Z + 0.3]))
    m += [box([-0.8, -0.7, Z], [0.8, 0.7, Z + 1.6]), M.hull(M.cylinder(1.4, 1.5, 1.5, 24).rotate([90, 0, 0]).translate([0, 0.7, Z + 3.2]) + box([-0.6, -0.7, Z + 1.2], [0.6, 0.7, Z + 1.3]))]
    m += [M.cylinder(0.4, 1.15, 0.95, 24).rotate([90 * s, 0, 0]).translate([0, -0.7 * s, Z + 3.2]) for s in (-1, 1)]
    return union(m)


@solid
def barricade():
    """A type III road barricade, flat on its back: three striped boards on two square posts, pegs below for its feet."""
    X, t = 15.0, JS_BD
    m = [box([x - 0.9, 0, 0], [x + 0.9, 19.4, t]) for x in (-9.0, 9.0)] + [box([x - 0.8, -3.0, 0], [x + 0.8, 0.1, t]) for x in (-9.0, 9.0)]
    top = []
    for y in (4.2, 10.0, 15.8):
        m.append(box([-X, y, 0], [X, y + 3.2, t]))
        reg = CS.square((2 * X - 0.5, 2.7)).translate((-X + 0.25, y + 0.25))
        st = cs_union([poly([(u, y), (u + 2.0, y), (u + 5.2, y + 3.2), (u + 3.2, y + 3.2)]) for u in np.arange(-X - 6, X + 1, 4.0)])
        top.append(ext_z(st ^ reg, t - 0.01, t + 0.5))
    m.append(box([-1.0, 4.2, 0], [1.0, 19.0, 0.8]))
    return union(m) + union(top)


def _sandbag(x, y, z, turn=0.0, l=5.0, w=3.0):
    """A sandbag slumped over whatever is under it."""
    a = [M.sphere(1.0, 14).scale([l * 0.32, w * 0.5, 0.95]).translate([s * l * 0.2, 0, 0.75]) for s in (-1, 1)]
    b = M.batch_hull(a) + box([l * 0.4, -w * 0.3, 0.2], [l * 0.58, w * 0.3, 1.0])
    return (b ^ box([-9, -9, 0], [9, 9, 9])).rotate([0, 0, turn]).translate([x, y, z])


def _socket(x, y, w, t, z=4.6, wall=0.9):
    """A post socket: its body and its hole, for a peg w by t and 3 mm long."""
    a, b = w / 2 + 0.13, t / 2 + 0.13
    return M.hull_points([(x + sx * (a + wall + e), y + sy * (b + wall + e), q) for sx in (-1, 1) for sy in (-1, 1) for e, q in ((0.5, 0), (0.0, 1.4), (0.0, z))]), box([x - a, y - b, z - 3.3], [x + a, y + b, z + 1])


@solid
def barricade_feet():
    """The barricade's skids, with sockets for its posts and a pair of sandbags to hold it down."""
    m, cut = [box([-9.0, -0.7, 0], [9.0, 0.7, 1.2])], []
    for x in (-9.0, 9.0):
        m.append(M.hull_points([(x + dx, y, z) for dx in (-1.1, 1.1) for y, z in ((-8.4, 0), (8.4, 0), (-8.4, 0.9), (8.4, 0.9), (-7.4, 1.6), (7.4, 1.6))]))
        s, c = _socket(x, 0, 1.6, 1.2)
        m.append(s)
        cut.append(c)
    b = [_sandbag(x, 4.9, 0.7, t) for x, t in ((-9.0, 6), (9.0, -8))] + [box([x - 1.6, 3.8, 0], [x + 1.6, 6.0, 1.2]) for x in (-9.0, 9.0)]
    return union(m) - union(cut) + union(b)


def _board_sign(face, y0, lines, extra=(), border=0.55):
    """A sign on its post, flat on its back: ``face`` its outline, ``lines`` of (text, cap, y)."""
    t = JS_SIGN
    m = [ext_z(face, 0, t), box([-0.95, 0, 0], [0.95, y0, t]), box([-0.8, -3.0, 0], [0.8, 0.1, t])]
    f = face.offset(-0.45)
    top = [ext_z(f - f.offset(-border), t - 0.01, t + 0.4)]
    top += [ext_z(text_cs(tx, cap, "sans", 0.03, 0.1).translate((0, y)), t - 0.01, t + 0.4) for tx, cap, y in lines]
    top += [ext_z(e, t - 0.01, t + 0.4) for e in extra]
    return union(m) + union(top)


@solid
def sign_work():
    """ROAD WORK AHEAD on its diamond."""
    d = 11.6
    face = poly([(0, -d), (d, 0), (0, d), (-d, 0)]).offset(-1.2).offset(1.2).translate((0, 6.0 + d))
    c = 6.0 + d
    return _board_sign(face, 8.0, (("ROAD", 2.1, c + 2.2), ("WORK", 2.1, c - 1.05), ("AHEAD", 2.1, c - 4.3)))


@solid
def sign_detour():
    """DETOUR and its arrow."""
    face = rrect(-10.4, 8.0, 10.4, 19.0, 1.0)
    ar = poly([(-6.4, 10.6), (2.6, 10.6), (2.6, 9.6), (6.8, 11.5), (2.6, 13.4), (2.6, 12.4), (-6.4, 12.4)])
    return _board_sign(face, 9.0, (("DETOUR", 2.4, 14.8),), (ar,))


@solid
def sign_foot():
    """A sign's folding stand: four splayed legs, the socket, a sandbag across one."""
    m, cut = [], []
    for k in range(4):
        m.append(M.hull_points([(x, y, z) for y in (-1.0, 1.0) for x, z in ((0, 0), (8.2, 0), (8.2, 0.7), (6.9, 1.2), (0, 2.6))]).rotate([0, 0, 45 + 90 * k]))
    s, c = _socket(0, 0, 1.6, 1.0, 5.0)
    return union(m + [s]) - c + _sandbag(*polar(5.4, 45), 0.8, -45, 4.6, 2.8) + box([-1.2, -1.2, 0], [1.2, 1.2, 1.2]).rotate([0, 0, 45]).translate([*polar(5.4, 45), 0])


# ================================================================== machines
def _tyre(x, y, r, w, s):
    """A tyre standing on the ground, its outer face towards s, with a dished wheel and nuts."""
    c = circle((x, r), r, 44) ^ CS.square((99, 99)).translate((x - 50, 0.0))
    flat = poly([(x - r * 0.5, 0), (x + r * 0.5, 0), (x + r * 0.86, r * 0.5), (x - r * 0.86, r * 0.5)])
    m = along_y(cs_union([c, flat]), y - w / 2, y + w / 2)
    m = m - M.cylinder(9, r * 0.56, r * 0.56, 24).rotate([-90 * s, 0, 0]).translate([x, y + s * (w / 2 - 0.35), r]) + M.cylinder(w / 2 + 0.05, r * 0.3, r * 0.26, 16).rotate([-90 * s, 0, 0]).translate([x, y, r])
    return m


def _fender(x, y, r, w, z):
    """A fender round the top of a tyre, from the colour change up."""
    f = circle((x, r), r + 0.75, 44) ^ CS.square((99, 99)).translate((x - 50, z))
    return along_y(f, y - w / 2 - 0.3, y + w / 2 + 0.3)


@solid
def mixer():
    """A towed mortar mixer: the tub on its frame with the safety grate over the paddles, the dump lever, the engine
    under its louvred cowl, fenders, the draw bar and its jack."""
    h = JS_RUN
    m = [box([-8.0, y - 1.0, 1.6], [10.0, y + 1.0, h]) for y in (-4.4, 4.4)] + [box([x - 1.0, -5.4, 0], [x + 1.0, 5.4, h]) for x in (-7.0, -1.0, 5.0, 9.4)]
    m += [box([-8.0, -5.4, h - 1.0], [10.4, 5.4, h]), box([-0.8, -7.4, 1.8], [0.8, 7.4, 3.4])]
    m += [_tyre(0, s * 7.6, 2.6, 1.9, s) for s in (-1, 1)]
    m.append(M.hull_points([(x, y, z) for x, w in ((10.0, 1.8), (18.0, 0.9)) for y in (-w, w) for z in (h - 1.7, h)]))
    m += [box([15.4, -1.3, 0], [17.8, 1.3, 0.7]), box([15.9, -0.9, 0.5], [17.3, 0.9, h]), M.hull_points([(x, y, z) for y in (-0.8, 0.8) for x, z in ((10.0, 0.0), (11.6, 0.0), (15.6, h - 1.0), (10.0, h - 1.0))])]
    m += [M.hull(M.cylinder(1.0, 1.25, 1.25, 20).translate([19.2, 0, h - 1.0]) + box([17.0, -0.8, h - 1.0], [17.5, 0.8, h])), M.hull_points([(x, y, z) for y in (-0.8, 0.8) for x, z in ((17.0, 0.6), (17.3, 0.6), (20.0, h - 0.9), (17.0, h - 0.9))])]
    lo = union(m)
    top = [_fender(0, s * 7.6, 2.6, 1.9, h - 0.01) for s in (-1, 1)] + [box([-1.4, min(s * 5.2, s * 7), h - 0.01], [1.4, max(s * 5.2, s * 7), h + 0.7]) for s in (-1, 1)]
    zc, r = 9.8, 4.7
    U = cs_union([circle((0, zc), r, 48), poly([(-r / S2, zc - r / S2), (0, zc - r * S2), (r / S2, zc - r / S2)]), poly([(-r, zc), (r, zc), (r + 0.3, zc + 3.2), (-r - 0.3, zc + 3.2)]), poly([(-2.6, h), (2.6, h), (3.4, zc - 3.2), (-3.4, zc - 3.2)])]) ^ CS.square((99, 99)).translate((-50, h - 0.01))
    U = U ^ CS.square((99, 99)).translate((-50, -99 + zc + 3.2))
    inn = cs_union([circle((0, zc), r - 0.9, 48), poly([(-r + 0.9, zc), (r - 0.9, zc), (r - 0.6, zc + 9), (-r + 0.6, zc + 9)])])
    tub = along_x(U, -7.4, 4.0) - (along_x(inn, -6.4, 3.0) ^ box([-20, -20, zc - 1.6], [20, 20, 40]))
    rim = along_x(cs_union([poly([(s * (r - 0.2), zc + 1.9), (s * (r + 0.95), zc + 2.7), (s * (r + 0.95), zc + 3.3), (s * (r - 0.6), zc + 3.3)]) for s in (-1, 1)]), -7.6, 4.2)
    top += [tub, rim]
    top += [box([-7.0, y - 0.32, zc + 2.7], [3.6, y + 0.32, zc + 3.3]) for y in (-3.0, -1.5, 0.0, 1.5, 3.0)] + [box([x - 0.35, -4.6, zc + 2.7], [x + 0.35, 4.6, zc + 3.3]) for x in (-4.4, -1.8, 0.8)]
    top += [box([-6.6, -0.7, zc - 1.7], [3.2, 0.7, zc - 0.5])] + [M.hull_points([(x + dx, s * y, z) for dx in (-0.4, 0.4) for y, z in ((0.0, zc - 1.65), (3.4, zc - 1.65), (2.8, zc + 1.2), (0.0, zc - 0.2))]) for x, s in ((-5.0, 1), (-2.8, -1), (-0.6, 1), (1.6, -1))]
    for x, s in ((-7.4, -1), (4.0, 1)):                                          # end plates and trunnions
        top.append(M.hull(M.cylinder(0.7, 1.9, 1.5, 24).rotate([0, 90 * s, 0]).translate([x - s * 0.05, 0, zc]) + box([min(x, x + s * 0.4), -1.6, h], [max(x, x + s * 0.4), 1.6, h + 0.2])))
    top.append(beam((-7.9, 1.2, zc - 0.4), (-7.9, 5.6, zc + 5.2), 1.1, 1.3) + M.hull(box([-8.4, 0.2, zc - 1.4], [-7.4, 1.8, zc + 0.2]) + box([-8.0, 0.4, zc - 2.4], [-7.4, 1.6, zc - 2.3])))
    e0, e1 = 4.6, 10.4                                                           # the engine
    cowl = M.hull(union([box([e0, -4.6, h - 0.01], [e1, 4.6, h + 5.4]), box([e0, -3.4, h + 5.4], [e1, 3.4, h + 6.6])]))
    cowl = cowl - union([box([e0 + 1.0, min(s * 4.25, s * 9), z], [e1 - 1.0, max(s * 4.25, s * 9), z + 0.45]) for s in (-1, 1) for z in np.arange(h + 1.2, h + 5.0, 0.95)])
    top += [cowl, box([3.6, -2.0, h - 0.01], [e0 + 0.2, 2.0, h + 5.0]), M.hull(M.cylinder(0.6, 2.4, 2.0, 28).rotate([0, 90, 0]).translate([e1 - 0.05, 0, h + 3.2]) + box([e1 - 0.1, -1.4, h], [e1 + 0.1, 1.4, h + 0.2]))]
    top += [M.cylinder(0.9, 0.9, 0.9, 16).translate([e0 + 1.8, 1.6, h + 6.5]), M.cylinder(3.0, 0.75, 0.75, 16).translate([e1 - 1.4, -2.0, h + 6.4])]
    return lo + union(top)


@solid
def wheelbarrow():
    """A steel contractor's barrow on a patch of ground: pressed tray, tube handles and legs, a fat tyre."""
    h = JS_RUN
    g = JS_MAT
    m = [ext_z(rrect(-10.6, -4.6, 10.6, 4.6, 1.6), 0, g)]
    m.append(_tyre(-7.4, 0, 2.15, 1.7, 1).translate([0, 0, g - 0.1]) + along_y(poly([(-9.2, g - 0.1), (-5.6, g - 0.1), (-5.9, 1.6), (-8.9, 1.6)]), -0.85, 0.85))
    m.append(along_y(circle((-7.4, 2.55), 0.55, 14), -2.4, 2.4))
    for s in (-1, 1):
        y = lambda x: s * (2.1 + (x + 8.2) * 0.075)
        m.append(M.hull_points([(x, y(x) + dy, z) for x in (-8.3, 9.8) for dy in (-0.5, 0.5) for z in (h - 1.0, h)]))
        m.append(M.hull_points([(-7.4 + dx, y(-7.4) + dy, z) for dy in (-0.5, 0.5) for dx, z in ((-0.5, 2.0), (0.5, 2.0), (1.4, h - 0.6), (-0.9, h - 0.6))]))
        m.append(M.hull_points([(x, y(x) + dy, z) for dy in (-0.6, 0.6) for x, z in ((1.6, g - 0.1), (6.6, g - 0.1), (1.6, h - 0.9), (9.8, h - 0.9))]) - M.hull_points([(x, y(x) + dy, z) for dy in (-9, 9) for x, z in ((3.0, g + 1.0), (5.2, g + 1.0), (3.0, h - 1.4), (6.0, h - 1.4))]))
    m += [box([2.0, -2.9, 1.6], [3.0, 2.9, 2.6]), box([-5.0, -3.4, h - 1.0], [3.6, 3.4, h])]
    lo = union(m)
    a = [(-4.8, -2.9), (3.4, -2.9), (3.4, 2.9), (-4.8, 2.9)]
    b = [(-8.4, -4.3), (4.9, -4.3), (4.9, 4.3), (-8.4, 4.3)]
    sh = lambda P, d: [(x - d * np.sign(x + 0.7), y - d * np.sign(y)) for x, y in P]
    tray = M.hull_points([(x, y, h - 0.01) for x, y in a] + [(x, y, z) for x, y in b for z in (h + 3.7, h + 3.9)])
    tray = tray - M.hull_points([(x, y, h + 0.7) for x, y in sh(a, 0.7)] + [(x, y, h + 4.2) for x, y in sh(b, 0.75)])
    rim = M.hull_points([(x + e * np.sign(x + 0.7), y + e * np.sign(y), z) for x, y in b for e, z in ((-0.2, h + 3.2), (0.3, h + 3.7), (0.3, h + 4.1), (-0.4, h + 4.1))]) - M.hull_points([(x, y, z) for x, y in sh(b, 0.75) for z in (h, h + 9)])
    return lo + tray + rim


@solid
def light_trailer():
    """A towable light tower's trailer: generator housing with doors, louvres and lifting eye, fenders, outriggers, the
    draw bar, and the mast socket at the front."""
    h = JS_RUN
    m = [box([-11.0, -5.6, 2.2], [11.0, 5.6, h])] + [box([x - 1.1, -5.6, 0], [x + 1.1, 5.6, 2.4]) for x in (-9.8, -4.8, 4.8, 9.8)] + [box([-11.0, y - 0.8, 0], [11.0, y + 0.8, 2.4]) for y in (-3.6, 0.0, 3.6)]
    m += [_tyre(0, s * 7.4, 2.7, 2.2, s) for s in (-1, 1)] + [box([-0.8, -6.6, 1.9], [0.8, 6.6, 3.5])]
    for sx in (-1, 1):                                                           # outriggers down on their pads
        for s in (-1, 1):
            m += [box([sx * 9.6 - 0.8, min(s * 5.0, s * 9.4), 2.4], [sx * 9.6 + 0.8, max(s * 5.0, s * 9.4), h]), M.cylinder(h - 0.4, 0.75, 0.75, 14).translate([sx * 9.6, s * 8.8, 0.2]), M.cylinder(0.7, 1.7, 1.5, 24).translate([sx * 9.6, s * 8.8, 0])]
            m.append(M.hull_points([(sx * 9.6 + dx, s * y, z) for dx in (-0.8, 0.8) for y, z in ((5.4, 0.2), (5.4, 2.6), (8.4, 2.6))]))
    m += [M.hull_points([(x, y, z) for x, w in ((10.8, 2.6), (19.5, 0.8)) for y in (-w, w) for z in (h - 1.5, h)]), M.hull(M.cylinder(1.5, 1.25, 1.25, 20).translate([20.4, 0, h - 1.5]) + box([18.6, -0.8, h - 1.5], [19.0, 0.8, h]))]
    m += [box([17.4, -1.3, 0], [19.8, 1.3, 0.7]), box([17.8, -0.95, 0.5], [19.4, 0.95, h]), M.hull_points([(x, y, z) for y in (-0.9, 0.9) for x, z in ((10.6, 0), (12.4, 0), (15.0, h - 1.2), (10.6, h - 1.2))])]
    m += [M.hull_points([(x, y, z) for y in (-0.8, 0.8) for x, z in ((19.0, 0.6), (19.3, 0.6), (21.6, h - 1.3), (19.0, h - 1.3))])]
    lo = union(m)
    X0, X1, Y, Z = -10.6, 6.2, 5.2, h + 11.0
    top = [M.hull(union([box([X0, -Y, h - 0.01], [X1, Y, Z - 1.4]), box([X0 + 0.9, -Y + 1.4, Z - 0.1], [X1 - 0.9, Y - 1.4, Z])]))]
    cut = []
    for s in (-1, 1):
        cut += [box([a, min(s * (Y - 0.15), s * 9), h + 1.0], [a + 0.25, max(s * (Y - 0.15), s * 9), Z - 2.0]) for a in (X0 + 0.9, -2.3, X1 - 1.15)]
        cut += [box([X0 + 0.9, min(s * (Y - 0.15), s * 9), z], [X1 - 0.9, max(s * (Y - 0.15), s * 9), z + 0.25]) for z in (h + 0.9, Z - 2.2)]
        cut += [box([a, min(s * (Y - 0.4), s * 9), z], [a + 4.6, max(s * (Y - 0.4), s * 9), z + 0.45]) for a in (X0 + 2.2, -0.9) for z in np.arange(h + 2.2, h + 5.2, 0.95)]
        top += [box([a, min(s * Y, s * (Y + 0.35)), h + 6.4], [a + 1.5, max(s * Y, s * (Y + 0.35)), h + 7.2]) for a in (-4.4, -1.6)]
    cut += [box([X0 - 1, y - 1.7, z], [X0 + 0.4, y + 1.7, z + 0.45]) for y in (-2.4, 2.4) for z in np.arange(h + 2.0, h + 8.0, 0.95)]
    top += [_fender(0, s * 7.4, 2.7, 2.2, h - 0.01) for s in (-1, 1)] + [box([-1.6, min(s * 5.0, s * 7), h - 0.01], [1.6, max(s * 5.0, s * 7), h + 0.7]) for s in (-1, 1)]
    top += [along_x(circle((0, Z), 1.5, 24) - circle((0, Z + 0.1), 0.75, 16), -2.6, -1.8), M.cylinder(2.4, 0.7, 0.7, 16).translate([-7.6, -2.4, Z - 0.2])]
    a, w = 1.4, 1.25                                                             # the mast's socket, against the housing's front
    col = M.hull_points([(x, y, z) for x in (X1 - 0.2, X1 + 2 * a + 2 * w) for y in (-a - w, a + w) for z in (h - 0.01, h + 8.6)])
    hole = box([X1 + w - 0.02, -a, h + 2.0], [X1 + w + 2 * a, a, h + 20])
    return lo + ((union(top) - union(cut) + col) - hole)


@solid
def light_mast():
    """The light tower's mast, flat on its back: three telescoping sections with their collars, the winch cable, four
    floodlights on the cross arm, and the foot that drops into the trailer."""
    t = 2.4
    m = [box([-1.25, -6.6, 0], [1.25, 14.0, t]), box([-1.05, 13.0, 0], [1.05, 26.0, t - 0.4]), box([-0.85, 25.0, 0], [0.85, 38.0, t - 0.8])]
    m += [box([-1.7, y - 0.8, 0], [1.7, y + 0.8, t + 0.2 - 0.4 * k]) for k, y in enumerate((13.4, 25.4))]
    m += [box([-0.25, 0.6, t - 0.8], [0.25, 36.0, t + 0.2]) ^ union([box([-1, 0, 0], [1, 13.0, t + 0.2]), box([-1, 13, 0], [1, 26, t - 0.2]), box([-1, 25, 0], [1, 40, t - 0.6])])]
    m += [box([-9.4, 36.6, 0], [9.4, 38.2, 1.6]), ext_z(cs_union([bar((s * 0.4, 32.0), (s * 5.4, 37.2), 1.0) for s in (-1, 1)]), 0, 1.2)]
    for x in (-7.4, -2.5, 2.5, 7.4):
        f = box([x - 2.1, 38.0, 0], [x + 2.1, 41.6, 2.6]) + box([x - 0.7, 37.6, 0], [x + 0.7, 38.2, 1.8])
        f = f - M.hull_points([(x + sx * (1.7 - d), 39.8 + sy * (1.45 - d), z) for sx in (-1, 1) for sy in (-1, 1) for d, z in ((0.0, 2.7), (0.7, 1.7))])
        m += [f, box([x - 0.25, 38.4, 1.4], [x + 0.25, 41.2, 2.3])]
    m += [box([1.0, 4.0, 0], [2.6, 7.0, t]), M.cylinder(0.7, 1.0, 1.0, 18).translate([1.8, 5.5, t - 0.1])]
    return union(m)


# ================================================================== scaffold, trench box
@solid
def scaffold():
    """Two lifts of tube scaffold with planked decks, printed lying on its back: end frames with their rungs, cross braces
    and guard rails behind, toe boards, base plates on mud sills."""
    X, Z, H = 12.5, 17.0, 47.0                                                   # half the bay, its depth (up, as printed), its height (along y)
    r = 0.62
    m = []
    lifts = (21.5, 41.5)
    tube_y = lambda x, z, y0, y1: box([x - r, y0, z - r], [x + r, y1, z + r])
    for x in (-X, X):
        m += [tube_y(x, r, 0.8, H + 6.0), tube_y(x, Z - r, 0.8, H + 6.0)]
        m += [box([x - 0.5, y - 0.5, r], [x + 0.5, y + 0.5, Z - r]) for y in np.arange(3.6, H + 6, 4.45)]       # rungs
        m.append(box([x - 1.6, 0, 0], [x + 1.6, 1.5, Z]))                        # the sill, with the base plates on it
        m += [box([x - 1.2, 1.4, z0], [x + 1.2, 2.1, z0 + 2.4]) for z0 in (0.0, Z - 2.4)]
    for y in lifts:                                                              # decks: planks on edge as printed, their joints as grooves
        d = box([-X - 1.4, y - 0.6, 0.0], [X + 1.4, y + 0.6, Z - 0.6])
        d = d - union([box([-99, y - 9, z - 0.1], [99, y - 0.4, z + 0.1]) for z in np.arange(3.3, Z - 1, 3.3)]) - union([box([-99, y + 0.4, z - 0.1], [99, y + 9, z + 0.1]) for z in np.arange(3.3, Z - 1, 3.3)])
        m += [d, box([-X, y + 0.5, 0], [X, y + 3.2, 0.9])]
    b = [(0.9, 21.0), (22.0, 41.0)]
    fl = []
    for y0, y1 in b:
        fl += [bar((-X, y0 + 1.6), (X, y1 - 1.6), 1.0), bar((-X, y1 - 1.6), (X, y0 + 1.6), 1.0), circle((0, (y0 + y1) / 2), 0.95, 18)]
    fl += [bar((-X, y), (X, y), 1.1) for y in (H + 1.0, H + 5.0, 27.6)]
    m.append(ext_z(cs_union(fl), 0, 1.0))
    m += [box([x - 0.9, y - 0.9, 0], [x + 0.9, y + 0.9, 1.6]) for x in (-X, X) for y0, y1 in b for y in (y0 + 1.6, y1 - 1.6)]
    return union(m)


@solid
def trench_box():
    """A steel trench box: double-walled sides with their knife edges and stiffeners, arched spreaders at both ends, pad
    eyes to lift it by."""
    X, Y, H, t = 19.0, 12.0, 25.2, 2.6
    m, cut = [], []
    for s in (-1, 1):
        m.append(M.hull_points([(x, s * y, z) for x in (-X, X) for y, z in ((Y - 0.3, 0), (Y - t + 0.3, 0), (Y, 1.8), (Y - t, 1.8), (Y, H), (Y - t, H))]))
        for z in (6.2, 12.8, 19.4):
            cut.append(M.hull_points([(x, s * y, q) for y, d in ((Y + 0.1, 0.0), (Y - 0.6, 0.6)) for x in (-X + 1.4 + d, X - 1.4 - d) for q in (z - 2.4 + d, z + 2.4 - d)]))
        m += [box([x - 0.6, min(s * (Y - 1), s * Y), 2.0], [x + 0.6, max(s * (Y - 1), s * Y), H]) for x in (-9.5, 0.0, 9.5)]
        m += [M.hull(M.cylinder(1.2, 1.5, 1.5, 20).rotate([0, 90, 0]).translate([x - 0.6, s * (Y - t / 2), H + 1.0]) + box([x - 0.6, s * (Y - t / 2) - 1.2, H - 0.4], [x + 0.6, s * (Y - t / 2) + 1.2, H])) - M.cylinder(9, 0.6, 0.6, 14).rotate([0, 90, 0]).translate([x - 4, s * (Y - t / 2), H + 1.1]) for x in (-13.0, 13.0)]
    keep = [box([x - 0.6, -99, 2.0], [x + 0.6, 99, H]) for x in (-9.5, 0.0, 9.5)]
    body = union(m) - (union(cut) - union(keep))
    q = Y - t + 0.3
    for x in (-X + 1.6, X - 1.6):                                                # arched spreaders
        a = poly([(-q, 10.4), (-q, H - 0.8), (q, H - 0.8), (q, 10.4), (1.4, 10.4 + q - 1.4), (-1.4, 10.4 + q - 1.4)])
        body = body + along_x(a, x - 1.3, x + 1.3)
        body = body + union([M.hull_points([(x + dx * e, y, z) for dx in (-1, 1) for e, y0, y1, z in ((1.3, -q, q, H - 2.6), (1.9, -q, q, H - 2.0), (1.9, -q, q, H - 0.8)) for y in (y0, y1)])])
        body = body + union([bolt_x(x + dx * 1.3, s * p, zz, dx, 0.4) for dx in (-1, 1) for s in (-1, 1) for p, zz in ((8.4, 15.0), (8.4, 18.0), (5.6, 18.0), (5.6, 20.4))])
    return body


# ================================================================== materials
def _pallet(X, Y, h=JS_PAL):
    m = [box([-X, y - 0.65, 0], [X, y + 0.65, h - 0.4]) for y in (-Y + 0.65, 0.0, Y - 0.65)]
    n = 7
    xs = np.linspace(-X + 0.85, X - 0.85, n)
    m += [box([x - 0.85, -Y, h - 0.5], [x + 0.85, Y, h]) for x in xs] + [box([x - 0.85, -Y, 0], [x + 0.85, Y, 0.4]) for x in (xs[0], xs[3], xs[-1])]
    return union(m)


@solid
def block_pallet():
    """A pallet of concrete block, the top courses broken into, one block set down crooked."""
    h = JS_PAL
    X, Y = 7.2, 6.1
    lo = _pallet(X, Y)
    b = []
    g = 0.11
    blk = box([-2.33 + g, -1.165 + g, 0.0], [2.33 - g, 1.165 - g, 2.33 - 0.18])
    core = union([box([a, -0.62, 0.7], [c, 0.62, 9]) for a, c in ((-1.75, -0.3), (0.3, 1.75))])
    top = {}
    for k in range(5):
        for i, x in enumerate((-4.66, 0.0, 4.66)):
            for j, y in enumerate(np.arange(-2, 3) * 2.33):
                gone = (k == 4 and (i == 2 or j < 2)) or (k == 3 and i == 2 and j < 2)
                if not gone:
                    top[(i, j)] = k
                    b.append((i, j, k, x, y))
    out = []
    for i, j, k, x, y in b:
        q = blk
        if top[(i, j)] == k:
            q = q - core
        out.append(q.translate([x, y, h - 0.01 + 2.33 * k]))
    fill = [box([x - 2.0, y - 0.86, h - 0.01], [x + 2.0, y + 0.86, h + 2.33 * top[(i, j)] + 0.4]) for i, x in enumerate((-4.66, 0.0, 4.66)) for j, y in enumerate(np.arange(-2, 3) * 2.33)]
    fill += [box([2.5, 1.3, h + 7.0], [6.8, 3.36, h + 2.33 * 4 - 0.2])]
    fill += [box([-6.65, -5.45, h - 0.01], [6.65, 5.45, h + 2.33 * 3 - 0.35])]
    out.append((blk - core).rotate([0, 0, 24]).translate([4.7, 2.6, h - 0.24 + 2.33 * 4]))
    return lo + union(out + fill)


@solid
def brick_pallet():
    """A strapped cube of brick on its pallet, some of the top course drawn, the banding round it."""
    h = JS_PAL
    X, Y = 7.2, 6.1
    A, B = 6.6, 5.4
    n = 14
    cz = 0.8
    body = box([-A, -B, h - 0.01], [A, B, h + n * cz - 0.2])
    cut = []
    ring = lambda z0, z1, d=0.22: box([-99, -99, z0], [99, 99, z1]) - box([-A + d, -B + d, z0 - 1], [A - d, B - d, z1 + 1])
    for k in range(n):
        z = h + k * cz
        cut.append(ring(z + 0.6, z + 0.8))
        o = 0.0 if k % 2 else 1.2
        cut += [box([x - 0.1, min(s * (B - 0.22), s * 99), z], [x + 0.1, max(s * (B - 0.22), s * 99), z + 0.7]) for x in np.arange(-A + 1.2 + o, A - 0.3, 2.4) for s in (-1, 1)]
        cut += [box([min(s * (A - 0.22), s * 99), y - 0.1, z], [max(s * (A - 0.22), s * 99), y + 0.1, z + 0.7]) for y in np.arange(-B + 1.2 + o * 0.5, B - 0.3, 1.2 if k % 2 else 2.4) for s in (-1, 1)]
    zt = h + n * cz - 0.2
    cut += [box([-99, y - 0.1, zt - 0.25], [99, y + 0.1, zt + 1]) for y in np.arange(-B + 1.2, B - 0.5, 1.2)] + [box([x - 0.1, -99, zt - 0.25], [x + 0.1, 99, zt + 1]) for x in np.arange(-A + 2.4, A - 0.5, 2.4)]
    cut += [box([1.8 + 0.0, -B - 1, zt - 0.8], [A + 1, -B + 3.6, zt + 1]), box([A - 2.4, -B - 1, zt - 1.6], [A + 1, -B + 2.4, zt + 1])]
    body = body - union(cut)
    strap = [(box([x - 0.45, -B - 0.25, h - 0.01], [x + 0.45, B + 0.25, zt + 0.25]) - box([x - 9, -B + 0.3, h - 1], [x + 9, B - 0.3, zt - 0.3])) for x in (-3.6, 0.9)]
    loose = [box([-1.1, -0.5, 0], [1.1, 0.5, 0.62]).rotate([0, 0, t]).translate([x, y, zt - 0.02 + z]) for x, y, z, t in ((-1.6, 1.8, 0, 14), (-1.3, 3.2, 0, -8), (-1.5, 2.5, 0.6, 62), (3.6, 2.6, 0, 80))]
    return _pallet(X, Y) + body + union(strap + loose)


@solid
def bag_pallet():
    """Bagged mortar on its pallet, five courses laid across each other, one bag split on top."""
    h = JS_PAL
    m = []
    dz = 1.55

    def bag(l, w):
        c = [(sx * (l - e), sy * (w - f), z) for sx in (-1, 1) for sy in (-1, 1) for e, f, z in ((0.55, 0.45, 0.0), (0.0, 0.25, 0.45), (0.0, 0.25, 1.05), (0.55, 0.45, 1.62))]
        b = M.hull_points(c)
        return b - union([box([sx * (l - 0.75) - 0.09, -9, 1.45], [sx * (l - 0.75) + 0.09, 9, 9]) for sx in (-1, 1)])
    for k in range(5):
        if k % 2 == 0:
            P = [(x, y, 0) for x in (-3.5, 3.5) for y in (-4.0, 0.0, 4.0)]
        else:
            P = [(x, y, 90) for x in (-4.7, 0.0, 4.7) for y in (-3.0, 3.0)]
        if k == 4:
            P = P[1:5]
        l, w = (3.4, 1.95) if k % 2 == 0 else (2.95, 2.3)
        rng = np.random.default_rng(k)
        m += [bag(l, w).rotate([0, 0, t + rng.uniform(-1.5, 1.5)]).translate([x, y, h - 0.01 + k * dz]) for x, y, t in P]
    m.append(box([-6.0, -5.0, h - 0.01], [6.0, 5.0, h + 4 * dz - 0.1]))
    return _pallet(7.2, 6.1) + union(m)


@solid
def lumber():
    """Plywood and framing lumber on dunnage: a unit of sheets not quite square, two-by-tens and two-by-fours on it with
    the bands still round them."""
    rng = np.random.default_rng(14)
    m = [box([x - 1.3, -7.6, 0], [x + 1.3, 7.6, 1.6]) for x in (-12.6, -4.2, 4.2, 12.6)]
    z = 1.5
    core = [box([-13.4, -6.6, 1.5], [13.4, 6.6, 6.9])]
    for k in range(13):
        dx, dy = rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18)
        m.append(box([-14.0 + dx, -7.0 + dy, z], [14.0 + dx, 7.0 + dy, z + 0.42 - 0.12 * (k < 12)]))
        z += 0.42
    m += core
    z = 1.5 + 13 * 0.42 - 0.02
    m += [box([x - 0.8, -6.4, z], [x + 0.8, 6.4, z + 0.9]) for x in (-12.0, -6.0, 0.0, 6.0, 12.0)]
    z += 0.88
    for k in range(4):
        for j in range(4 if k < 3 else 3):
            e = rng.uniform(-0.9, 0.9)
            m.append(box([-13.6 + e, -6.0 + 1.72 * j + 0.06, z + 0.5 * k], [13.6 + e, -6.0 + 1.72 * (j + 1) - 0.12 - 0.1 * (k % 2), z + 0.5 * k + 0.52]))
        for j in range(5 if k < 2 else 4 if k < 3 else 2):
            e = rng.uniform(-1.2, 1.2)
            m.append(box([-13.0 + e, 1.2 + 1.02 * j + 0.05, z + 0.5 * k], [13.0 + e, 1.2 + 1.02 * (j + 1) - 0.1 - 0.1 * (k % 2), z + 0.5 * k + 0.52]))
    m += [box([-12.2, -5.8, z], [12.2, 0.6, z + 1.8]), box([-11.4, 1.4, z], [11.4, 6.0, z + 0.9]), box([-11.4, 1.4, z], [11.4, 5.0, z + 1.4])]
    m += [box([x - 0.4, -6.25, z], [x + 0.4, 1.05, z + 1.72]) + box([x - 0.4, -6.25, z + 1.6], [x + 0.4, -0.9, z + 2.2]) for x in (-9.0, 9.0)]
    return union(m)


@solid
def gang_box():
    """A steel job-site chest on its skids: hipped lid with a stay, recessed handles, hasps with their padlocks, folded
    corners."""
    X, Y, H = 9.6, 4.6, 8.6
    m = [box([x - 1.3, -Y, 0], [x + 1.3, Y, 1.3]) for x in (-X + 1.5, 0.0, X - 1.5)] + [box([-X, y - 1.1, 0], [X, y + 1.1, 1.3]) for y in (-3.2, 3.2)] + [box([-X, -Y, 1.2], [X, Y, H])]
    m += [box([sx * (X - 0.35) - 0.55, sy * (Y - 0.35) - 0.55, 1.2], [sx * (X - 0.35) + 0.55, sy * (Y - 0.35) + 0.55, H - 0.6]) for sx in (-1, 1) for sy in (-1, 1)]
    lid = M.hull_points([(sx * (X + 0.3), sy * (Y + 0.3), z) for sx in (-1, 1) for sy in (-1, 1) for z in (H - 0.3, H + 0.7)] + [(sx * (X + 0.0), sy * (Y - 0.0), H - 0.7) for sx in (-1, 1) for sy in (-1, 1)] + [(sx * (X - 0.6), y, H + 2.4) for sx in (-1, 1) for y in (-0.8, 2.6)])
    m.append(lid)
    cut = [box([min(s * (X - 0.7), s * 99), -1.8, 4.2], [max(s * (X - 0.7), s * 99), 1.8, 5.8]) for s in (-1, 1)]
    cut += [box([a, -Y - 1, 2.2], [b, -Y + 0.3, 7.0]) for a, b in ((-X + 1.4, -3.6), (-2.6, 2.6), (3.6, X - 1.4))]
    b = union(m) - union(cut)
    ex = [box([s * (X - 0.45) - 0.35, -1.8, 4.9], [s * (X - 0.45) + 0.35, 1.8, 5.5]) for s in (-1, 1)]
    for x in (-5.6, 5.6):
        ex += [M.hull_points([(x + dx, y, z) for dx in (-0.9, 0.9) for y, z in ((-Y + 0.6, H - 3.4), (-Y - 0.45, H - 2.4), (-Y - 0.45, H + 0.6), (-Y + 0.6, H + 0.6))]), M.hull_points([(x + dx, y, z) for dx in (-0.65, 0.65) for y, z in ((-Y - 0.3, H - 2.4), (-Y - 1.0, H - 1.8), (-Y - 1.0, H - 1.0), (-Y - 0.3, H - 1.0))])]
    return b + union(ex)


@solid
def saw_bench():
    """Two sawhorses with a sheet across them, a circular saw left in the cut, a square, and offcuts on the ground."""
    H = 8.6
    m = [box([-13.0, y - 1.1, 0], [13.0, y + 1.1, 0.7]) for y in (-3.4, 0.0, 3.4)]
    for x in (-12.0, -4.0, 4.0, 12.0):
        m.append(box([x - 1.0, -5.0, 0], [x + 1.0, 5.0, 0.5]))
        m += [along_x(poly([(s * 5.6, 0.4), (s * 3.2, 0.4), (s * 0.2, H - 2.6), (s * 0.2, H - 0.9), (s * 1.6, H - 0.9)]), x - 1.25, x + 1.25) for s in (-1, 1)]
        m += [box([x - 0.55, -3.9, 2.0], [x + 0.55, 3.9, 3.0]), M.hull_points([(x + dx, y, z) for dx, z in ((-0.7, H - 2.6), (0.7, H - 2.6), (-1.1, H - 1.9), (1.1, H - 1.9), (-1.1, H - 0.8), (1.1, H - 0.8)) for y in (-1.2, 1.2)])]
        m.append(M.hull_points([(x + dx, y, z) for dx in (-0.7, 0.7) for y, z in ((-2.0, H - 4.2), (2.0, H - 4.2), (-5.3, H - 0.8), (5.3, H - 0.8))]))
    m.append(box([-13.0, -5.4, H - 0.9], [13.0, 5.4, H]) - box([-1.0, -0.12, H - 0.6], [14, 0.12, H + 1]))
    s = [box([-3.3, -1.4, H - 0.01], [1.6, 1.5, H + 0.4]), M.hull(along_y(circle((-0.4, H + 1.3), 1.55, 28), -0.9, 0.1)) ^ box([-9, -9, H], [9, 9, 99]), M.hull_points([(x, y, z) for x in (-1.5, 0.9) for y, z in ((0.0, H + 0.3), (1.8, H + 1.1), (1.8, H + 2.2), (0.0, H + 2.4), (1.4, H + 0.3))])]
    s += [M.hull_points([(x, y, z) for y in (-0.2, 0.9) for x, z in ((-2.6, H + 0.3), (-1.0, H + 2.2), (-0.8, H + 3.0), (-1.8, H + 3.2), (-3.2, H + 1.8), (-3.2, H + 0.3))]) - M.hull_points([(x, y, z) for y in (-9, 9) for x, z in ((-2.4, H + 1.3), (-1.6, H + 2.1), (-1.8, H + 2.5), (-2.6, H + 1.8))])]
    m += s + [ext_z(poly([(4.6, 1.6), (9.6, 1.6), (9.6, 2.5), (5.5, 2.5), (5.5, 4.8), (4.6, 4.8)]), H - 0.01, H + 0.4)]
    m += [box([-11.6, -4.2, H - 0.01], [-6.2, -2.6, H + 0.6]), box([-10.8, -3.6, H + 0.4], [-5.8, -1.8, H + 1.1])]
    m += [box([-1.6, -4.4, 0.6], [2.0, -2.4, 1.3]), box([-9.4, 1.6, 0.6], [-7.0, 4.4, 1.2])]
    return union(m)


# ================================================================== the scene
def scene_jobsite():
    """A building lot behind its street: the lane closed off with signs, barricades, drums and cones, the dumpsters and
    scaffold at the back, materials and machines between."""
    s = {}
    rng = np.random.default_rng(6)
    X = 95.0
    bump = rng.uniform(-0.12, 0.12, (400, 400))
    F._put(s, "earth", field(-X, X, -31, 60, 1.0, lambda U, V: 0.5 + 0.16 * np.sin(0.21 * U + 0.8 * np.sin(0.17 * V)) * np.sin(0.27 * V) + bump[: U.shape[0], : U.shape[1]], 0.0))
    F._put(s, "asphalt", box([-X, -62, 0], [X, -33, 0.8]))
    F._put(s, "kerb", box([-X, -33.2, 0], [X, -30.8, 1.5]) + box([-34, 24, 0], [32, 58, 0.95]))
    F._put(s, "line", union([box([x, -49.2, 0.7], [x + 14, -48.4, 0.84]) for x in np.arange(-92, 90, 26.0)]))
    G, A = 0.62, 0.8
    put = lambda m, c, ch, x, y, rz=0.0, z=G, **k: show_at(s, m, c, ch, x, y, z, rz, **k)
    GN, BY, BO, PG = "Mistletoe Green", (JS_RUN, "Sunflower Yellow"), (JS_MAT, "Pumpkin Orange"), (JS_PAL, "Light Gray")
    put(rolloff(), GN, (JS_BIN, "Light Gray"), -63, 41, 4)
    put(skip_bin(), GN, (JS_BIN, "Light Gray"), -67, 6, -5)
    sc = scaffold()
    for x in (-15.5, 13.5):
        put(sc, "Sunflower Yellow", None, x, 51, 0, 0.95, stand=True)
    t = toilet()
    put(t, "Marine Blue", (JS_WC, "White"), 42, 50, 3)
    put(t, "Marine Blue", (JS_WC, "White"), 58, 50, -4)
    tx, ty = 60.0, -14.0
    put(light_trailer(), "Black", BY, tx, ty)
    put(light_mast(), "Titan Gray", None, tx + 8.83, ty + 1.2, 0, G + JS_RUN + 8.6, stand=True)
    put(trench_box(), "Sunflower Yellow", None, 73, 22, 5)
    put(block_pallet(), "Caramel", PG, -24, 10, 8)
    put(brick_pallet(), "Caramel", (JS_PAL, "Red"), -5, 12, -4)
    put(bag_pallet(), "Caramel", PG, 14, 10, 6)
    put(mixer(), "Black", BY, 4, -10, 4)
    w = wheelbarrow()
    put(w, "Black", BY, 33, 2, 200)
    put(w, "Black", BY, 33, -17, 168)
    put(lumber(), "Caramel", None, -73, -20, 0)
    put(saw_bench(), "Caramel", None, -36, -15, 6)
    put(gang_box(), "Titan Gray", None, 38, 22, -6)
    # the street
    bf, b = barricade_feet(), barricade()
    for x, r in ((-32.0, 0), (6.0, 0)):
        put(bf, "Titan Gray", None, x, -41, r, A)
        put(b, "White", (JS_BD, "Pumpkin Orange"), x, -40.4, r, A + 4.6, stand=True)
    sf = sign_foot()
    for m, x, y in ((sign_work(), -74.0, -44.0), (sign_detour(), 74.0, -42.0)):
        put(sf, "Titan Gray", None, x, y, 0, A)
        put(m, "Pumpkin Orange", (JS_SIGN, "Black"), x, y + 0.5, 0, A + 5.0, stand=True)
    put(cones(), "Black", BO, -30, -56, 2, A)
    put(drums(), "Black", BO, 40, -48, -8, A)
    f = aframe()
    put(f, "Black", BO, -56, -43, 10, A)
    put(f, "Black", BO, 14, -55, -6, A)
    return s


STANDINS = {"earth": ["#9C8465", 0.97, 0.0], "asphalt": ["#4B4C4E", 0.95, 0.0], "kerb": ["#B9B6AE", 0.9, 0.0], "line": ["#E8E6DE", 0.8, 0.0]}
SCENES = {"jobsite": scene_jobsite}
