"""Scenery packs, second batch (SCENERY_BATCH2.md): the Victorian garden, and the helpers the batch shares. Made for
the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3: every overhang 45 degrees or less (or 0.5 mm
or less, or a short bridge), nothing floating, no sealed pockets, colour changes on the 0.2 mm grid, at most one per
piece."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M, Mesh

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads7 import above, smooth
from .flatloads7c import bar
from .flatloads8 import chain, stroke, volute
from .locoengine import ext_z, rrect

S2 = math.sqrt(2.0)


# ================================================================== shared helpers
def loft(rings):
    """A solid through rings of points [(z, [(x, y), ...]), ...], every ring star-shaped about its middle and with the
    same number of points, drawn anticlockwise."""
    n = len(rings[0][1])
    V, T = [], []
    for z, r in rings:
        V += [(x, y, z) for x, y in r]
    for k in range(len(rings) - 1):
        a, b = k * n, (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            T += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
    for k, up in ((0, False), (len(rings) - 1, True)):
        z, r = rings[k]
        c = np.mean(np.array(r), 0)
        V.append((c[0], c[1], z))
        o, s = len(V) - 1, k * n
        T += [(s + i, s + (i + 1) % n, o) if up else (s + (i + 1) % n, s + i, o) for i in range(n)]
    m = M(Mesh(np.array(V, np.float32), np.array(T, np.uint32)))
    assert not m.is_empty() and m.volume() > 0, "loft is empty or inside out"
    return m


def sq(profile, turn=45.0, n=4):
    """A square (or n-sided) turned profile [(half width, z), ...]: plinths, tubs, steps."""
    k = 1.0 / math.cos(math.pi / n)
    return M.revolve(poly([(r * k, z) for r, z in profile]), n).rotate([0, 0, turn if n == 4 else 180.0 / n])


def blob(x, y, z, r, seg=12, point=1.42):
    """A leaf clump or blossom: a ball drawn down to a 45 degree point, so it prints on the side of anything."""
    return M.hull(M.sphere(r, seg).translate([x, y, z]) + M.cylinder(0.02, 0.02, 0.02, 6).translate([x, y, z - point * r]))


def step_out(outline, z, steps, layer=0.2):
    """Mouldings round any outline: [(offset, height), ...] courses stacked from z up."""
    out = []
    for d, h in steps:
        o = outline.offset(d, JoinType.Round, circular_segments=48) if d else outline
        out.append(ext_z(o, z - 0.01, z + h))
        z += h
    return out


def show_at(mats, m, colour, change=None, x=0.0, y=0.0, z=0.0, rz=0.0, stand=False, tilt=0.0):
    """Put a piece, in its print pose, into a scene: split at its colour change, stood up if it prints on its back,
    turned about the vertical, its origin at (x, y, z)."""
    if change:
        hi, lo = m.split_by_plane((0.0, 0.0, 1.0), change[0] + 1e-3)
        bits = [(colour, lo), (change[1], hi)]
    else:
        bits = [(colour, m)]
    for c, p in bits:
        if stand:
            p = p.rotate([90, 0, 0])
        if tilt:
            p = p.rotate([tilt, 0, 0])
        F._put(mats, c, p.rotate([0, 0, rz]).translate([x, y, z]))


# ================================================================== 1. the Victorian garden
WATER_Z = 0.4                # the fountain's pool: water below, stone above
POT_Z = 7.6                  # urns and tubs: stone below, flowers or leaves above
ARBOR_Z = 13.6               # the arbor: white lattice below, roses above


def _pool():
    """The pool's outline: a round with four round bays."""
    return cs_union([circle((0, 0), 16.5, 160)] + [circle(polar(12.6, 90 * k), 7.6, 96) for k in range(4)])


def _gadroon(pts, n, depth, z0, z1, seg=192):
    """A turned bowl whose sides swell in n lobes between z0 and z1."""
    rings = []
    for r, z in pts:
        w = math.sin(math.pi * min(max((z - z0) / (z1 - z0), 0.0), 1.0)) ** 0.7 if z0 < z < z1 else 0.0
        rings.append((z, [(rr * math.cos(a), rr * math.sin(a)) for a in np.linspace(0, 2 * math.pi, seg, endpoint=False)
                          for rr in (r + depth * w * (abs(math.cos(n * a / 2.0)) - 1.0),)]))
    return loft(rings)


@solid
def fountain():
    """A three-tier garden fountain in its quatrefoil pool: a moulded stone rim, four scrolled brackets round the
    pedestal, two gadrooned bowls with drip lips, and an artichoke finial. The water prints first."""
    o = _pool()
    parts = [ext_z(o.offset(-0.45, JoinType.Round), 0.0, WATER_Z)]
    cuts = [ext_z(circle((0, 0), r + 0.16, 128) - circle((0, 0), r - 0.16, 128), WATER_Z - 0.2, WATER_Z + 0.01) for r in np.arange(6.6, 16.6, 1.5)]
    cuts += [ext_z(circle(polar(13.6, 90 * k), r + 0.14, 64) - circle(polar(13.6, 90 * k), r - 0.14, 64), WATER_Z - 0.2, WATER_Z + 0.01) for k in range(4) for r in (1.2, 2.6)]
    parts[0] = parts[0] - union(cuts)
    rim = union(step_out(o, WATER_Z, [(0.0, 0.8), (-0.2, 0.2), (-0.4, 1.8), (-0.2, 0.2), (0.0, 0.2), (0.2, 0.2), (0.4, 0.6), (0.2, 0.2)]))
    rim = rim - ext_z(o.offset(-2.3, JoinType.Round), WATER_Z - 0.1, 9.0) - ext_z(o.offset(-2.05, JoinType.Round), 4.1, 9.0)
    pan = []                                                                     # sunk panels round the outside of the rim
    for k in range(4):
        cx, cy = polar(12.6, 90 * k)
        for a in np.arange(-67.5, 68, 22.5):
            pan.append(box([-0.2, -1.05, 1.55], [0.5, 1.05, 2.75]).translate([7.6 - 0.62, 0, 0]).rotate([0, 0, 90 * k + a]).translate([cx, cy, 0]))
    parts.append(rim - union(pan))
    ped = [sq([(0, WATER_Z - 0.02), (4.7, WATER_Z - 0.02), (4.7, 2.2), (4.3, 2.6), (4.3, 3.0), (0, 3.0)], n=8),
           _gadroon(smooth([(3.7, 2.9), (3.5, 3.6), (2.3, 5.0), (1.75, 7.0), (2.0, 8.2), (2.4, 8.7), (1.9, 9.2), (2.1, 9.8)], 6), 8, 0.35, 3.2, 7.6)]
    for k in range(4):                                                           # scrolled brackets
        c = cs_union([volute(3.75, 4.55, 1.0, 1.15, 200.0, -1, 0.62), stroke([(2.7, 7.6), (2.95, 6.7), (3.3, 5.9), (4.2, 5.35)], 0.6, 0.75),
                      poly([(1.2, 2.9), (4.55, 2.9), (4.65, 3.9), (4.3, 5.2), (3.2, 6.0), (2.4, 7.9), (1.2, 7.9)])])
        ped.append(along_y(c, -0.55, 0.55).rotate([0, 0, 45 + 90 * k]))
    b1 = smooth([(2.1, 9.7), (3.6, 10.6), (5.6, 12.0), (7.6, 13.7), (8.6, 14.7), (8.9, 15.2)], 6)
    ped.append(_gadroon(b1, 24, 0.55, 10.2, 14.9, 240))                          # lower bowl
    ped.append(rev_z([(8.0, 15.0), (8.95, 15.0), (9.15, 15.3), (9.05, 15.7), (8.6, 15.9), (8.2, 15.8), (7.9, 15.0)], 160) + rev_z([(0, 15.0), (8.2, 15.0), (8.2, 15.3), (0, 15.3)], 96))
    ped.append(_gadroon(smooth([(2.6, 15.2), (2.2, 15.8), (1.35, 17.2), (1.15, 19.0), (1.5, 19.9), (1.75, 20.3), (1.3, 20.8), (1.45, 21.2)], 6), 6, 0.25, 15.9, 19.4))
    b2 = smooth([(1.45, 21.1), (2.5, 21.9), (4.0, 23.2), (5.0, 24.2), (5.25, 24.7)], 6)
    ped.append(_gadroon(b2, 16, 0.42, 21.6, 24.5, 192))
    ped.append(rev_z([(4.6, 24.5), (5.3, 24.5), (5.45, 24.8), (5.3, 25.2), (4.9, 25.3), (4.6, 25.1)], 128) + rev_z([(0, 24.5), (4.8, 24.5), (4.8, 24.8), (0, 24.8)], 64))
    ped.append(rev_z(smooth([(1.9, 24.7), (1.5, 25.4), (0.95, 26.4), (1.0, 27.0), (1.5, 27.6), (1.75, 28.5), (1.5, 29.6), (0.9, 30.6), (0.25, 31.3)], 6) + [(0, 31.3), (0, 24.7)], 48))
    for j in range(6):                                                           # the artichoke's scales
        z = 27.7 + 0.55 * j
        r = float(np.interp(z, [27.6, 28.5, 29.6, 30.6, 31.3], [1.5, 1.75, 1.5, 0.9, 0.3]))
        n = 9 if j < 4 else 6
        ped += [M.hull_points([(r - 0.3, -0.42, z - 0.4), (r - 0.3, 0.42, z - 0.4), (r + 0.28, 0, z + 0.25), (r - 0.4, 0.3, z + 0.5), (r - 0.4, -0.3, z + 0.5)]).rotate([0, 0, 360.0 * (i + 0.5 * (j % 2)) / n]) for i in range(n)]
    parts.append(union(ped))
    return union(parts) - union([ext_z(circle((0, 0), r + 0.14, 96) - circle((0, 0), r - 0.14, 96), 15.1, 15.32) for r in (4.0, 5.6, 7.2)])            # ripples in the lower bowl


def _gown(rings, n=96, folds=11, seed=1):
    """A draped figure's body: elliptical rings (z, rx, ry, cx, cy, fold depth), its folds falling straight."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * math.pi, 3)
    out = []
    zz = [r[0] for r in rings]
    for z in np.arange(zz[0], zz[-1] + 1e-6, 0.3):
        rx, ry, cx, cy, f = (float(np.interp(z, zz, [r[k] for r in rings])) for k in range(1, 6))
        pts = []
        for a in np.linspace(0, 2 * math.pi, n, endpoint=False):
            w = 1.0 + f * (0.62 * math.cos(folds * a + ph[0]) + 0.38 * math.cos((folds - 4) * a + ph[1]))
            pts.append((cx + rx * w * math.cos(a), cy + ry * w * math.sin(a)))
        out.append((float(z), pts))
    return loft(out)


def _pedestal(h=8.0, w=3.4):
    """A square garden pedestal with a sunk panel on each face."""
    m = sq([(0, 0), (w + 0.9, 0), (w + 0.9, 0.9), (w + 0.45, 1.3), (w + 0.1, 1.8), (w - 0.25, 2.0), (w - 0.25, h - 1.5), (w, h - 1.2), (w + 0.45, h - 0.8), (w + 0.45, h - 0.2), (w + 0.2, h), (0, h)])
    p = box([-w + 0.95, -w - 1, 2.7], [w - 0.95, -w + 0.5, h - 2.1])
    ring = box([-w + 1.35, -w - 1, 3.1], [w - 1.35, -w + 0.5, h - 2.5])
    return m - union([(p - ring).rotate([0, 0, 90 * k]) for k in range(4)])


def _head(x, y, z, r=1.12, face=-90.0):
    """A small classical head, its hair waved back to a knot; ``face`` is where it looks."""
    m = [M.sphere(r, 32).scale([0.86, 0.94, 1.16]), chain([(0, 0.1, -r * 1.7, r * 0.6), (0, 0, -r * 0.6, r * 0.5)], 20)]
    m.append(M.hull(M.sphere(r * 0.42, 14).translate([0, -r * 0.42, -r * 0.72]) + M.sphere(r * 0.6, 16).translate([0, -r * 0.2, -r * 0.2])))              # jaw
    m.append(M.hull(M.sphere(0.13, 8).translate([0, -r * 0.88, r * 0.12]) + M.sphere(0.17, 8).translate([0, -r * 0.98, -r * 0.16])))                       # nose
    hair = M.sphere(r * 1.1, 32).scale([0.96, 1.0, 1.1]).translate([0, r * 0.2, r * 0.14])
    face_ = M.sphere(r * 0.86, 24).scale([0.82, 1.0, 1.2]).translate([0, -r * 0.72, -r * 0.18]) + box([-3, -3, -3], [3, -r * 0.1, -r * 0.62])
    m.append((hair - face_) ^ box([-3, -3, -r * 0.75], [3, 3, 3]))
    m += [chain([(s * 0.1, -r * 0.62, r * 0.98, 0.2), (s * r * 0.62, -r * 0.45, r * 0.6, 0.24), (s * r * 0.86, r * 0.05, r * 0.02, 0.26), (s * r * 0.5, r * 0.8, -r * 0.3, 0.3)], 12) for s in (-1, 1)]
    m.append(M.hull(M.sphere(0.56, 16).translate([0, r * 1.2, 0.05]) + M.sphere(0.2, 8).translate([0, r * 0.5, -1.0])))
    return union(m).rotate([0, 0, face + 90.0]).translate([x, y, z])


def _robed(seed, folds, sway=0.0):
    """The draped body both statues share: a gown girdled at the waist under a mantle that falls open from the shoulders."""
    c = lambda z: sway * math.sin(math.pi * min(z / 9.5, 1.0))
    g = _gown([(0, 2.35, 2.2, c(0), -0.1, 0.13), (1.6, 2.1, 2.0, c(1.6), -0.1, 0.12), (5.0, 1.9, 1.7, c(5), -0.1, 0.09), (7.6, 1.85, 1.6, c(7.6), -0.05, 0.06), (9.2, 1.36, 1.15, c(9.2), 0, 0.05),
               (10.0, 1.5, 1.25, 0, -0.1, 0.04), (11.1, 1.7, 1.4, 0, -0.28, 0.025), (12.1, 1.85, 1.15, 0, -0.05, 0.01), (12.9, 1.45, 0.95, 0, 0.05, 0.0), (13.6, 0.62, 0.62, 0, 0.05, 0.0)], n=120, folds=folds, seed=seed)
    mantle = _gown([(0, 2.85, 2.55, c(0), 0.35, 0.11), (3.0, 2.65, 2.3, c(3), 0.35, 0.11), (7.0, 2.5, 2.0, c(7), 0.3, 0.09), (9.8, 2.35, 1.7, c(9.8) * 0.6, 0.25, 0.07), (11.6, 2.25, 1.5, 0, 0.2, 0.04),
                    (12.5, 1.95, 1.25, 0, 0.15, 0.02), (13.1, 1.35, 1.0, 0, 0.2, 0.0), (13.5, 0.8, 0.8, 0, 0.2, 0.0)], n=120, folds=folds + 3, seed=seed + 1)
    front = M.hull(union([box([-1.55, -9, -1], [1.25, -0.5, 0]), box([-0.75, -9, 13.4], [0.75, -0.3, 13.8])]))            # where it falls open
    belt = _gown([(8.95, 1.52, 1.3, c(9.2), 0, 0.0), (9.4, 1.52, 1.3, c(9.2), 0, 0.0)], n=48, folds=1, seed=1)
    return [g, mantle - front, belt]


@solid
def statue_flora():
    """Flora on her pedestal: gowned and mantled, a basket of flowers held against her hip."""
    h = 8.0
    p = _robed(3, 11, 0.18) + [_head(0.05, -0.05, 15.5)]
    p.append(M.hull(M.cylinder(0.05, 1.5, 1.5, 28).translate([0.95, -1.95, 9.75]) + M.cylinder(0.05, 1.05, 1.05, 24).translate([0.9, -1.7, 8.7]) + M.sphere(0.5, 12).translate([0.6, -0.8, 7.1])))
    p.append(rev_z([(0, 9.7), (1.55, 9.7), (1.72, 9.85), (1.72, 10.1), (0, 10.1)], 32).translate([0.95, -1.95, 0]))
    p += [M.hull(M.sphere(0.16, 6).translate([0.95 + 1.0 * math.cos(a), -1.85 + 1.0 * math.sin(a), 8.95]) + M.sphere(0.16, 6).translate([0.95 + 1.52 * math.cos(a), -1.95 + 1.52 * math.sin(a), 9.7])) for a in np.arange(2.6, 6.9, 0.36)]        # its staves
    rng = np.random.default_rng(5)
    p += [M.sphere(0.46, 12).translate([0.95 + 1.0 * q * math.cos(a), -1.95 + 1.0 * q * math.sin(a), 10.3 + 0.5 * (1 - q)]) for a, q in zip(np.arange(16) * 2.4, [1] * 9 + [0.55] * 5 + [0.1] * 2)]
    p.append(chain([(2.0, -0.15, 11.9, 0.6), (2.35, -0.75, 10.4, 0.5), (2.2, -1.6, 9.95, 0.4), (1.95, -2.4, 9.9, 0.36)], 18))                             # one arm round the basket
    p.append(M.hull(union([M.sphere(0.5, 14).translate([2.35, -0.75, 10.35]), M.sphere(0.45, 12).translate([2.0, -0.4, 8.2]), M.sphere(0.35, 12).translate([1.7, -1.1, 8.3])])))
    p.append(chain([(-1.7, -0.7, 10.2, 0.55), (-1.3, -1.25, 9.75, 0.45), (-0.45, -1.45, 9.7, 0.36), (0.0, -1.5, 9.75, 0.32)], 16))                        # the other across her waist
    return union([_pedestal(h)] + [q.translate([0, 0, h - 0.02]) for q in p])


@solid
def statue_bearer():
    """The water bearer on her pedestal: gowned and mantled, steadying a jar on one shoulder."""
    h = 8.0
    p = _robed(8, 12, -0.22) + [_head(-0.2, -0.05, 15.45, face=-105.0)]
    jar = _gadroon(smooth([(0.45, 0.0), (1.05, 0.7), (1.5, 1.8), (1.42, 2.7), (0.85, 3.5), (0.6, 3.9), (0.95, 4.35)], 6), 12, 0.16, 0.3, 2.6, 96)
    p.append(jar.rotate([0, 12, 0]).translate([1.75, 0.1, 12.5]))
    p.append(chain([(1.85, -0.2, 11.9, 0.62), (2.55, -0.85, 12.9, 0.5), (2.9, -0.95, 14.1, 0.42), (2.6, -1.05, 15.1, 0.38), (2.2, -1.1, 15.5, 0.36)], 18))   # arm up round the jar
    p.append(chain([(-1.75, -0.6, 10.2, 0.55), (-1.55, -1.15, 9.0, 0.46), (-1.05, -1.5, 8.1, 0.38)], 16))                                              # a hand gathering her gown
    p += [chain([(-1.0, -1.45, 8.0, 0.4), (-0.95 + d, -1.65, 6.4, 0.34), (-0.9 + 1.4 * d, -1.75, 3.6, 0.42), (-0.85 + 1.6 * d, -1.85, 0.8, 0.5)], 12) for d in (-0.35, 0.05, 0.45)]
    return union([_pedestal(h)] + [q.translate([0, 0, h - 0.02]) for q in p])


@solid
def lion():
    """A lion lying on its plinth, head up, paws out, one of a pair for a gate or the head of the steps."""
    pl = 3.6
    parts = [ext_z(rrect(-9.4, -3.9, 9.4, 3.9, 0.5), 0, 0.9), M.hull(ext_z(rrect(-9.2, -3.7, 9.2, 3.7, 0.5), 0.88, 0.9) + ext_z(rrect(-8.7, -3.2, 8.7, 3.2, 0.5), 1.4, 1.42)),
             ext_z(rrect(-8.7, -3.2, 8.7, 3.2, 0.5), 1.4, 2.7), M.hull(ext_z(rrect(-8.7, -3.2, 8.7, 3.2, 0.5), 2.68, 2.7) + ext_z(rrect(-9.1, -3.6, 9.1, 3.6, 0.5), 3.1, 3.12)),
             ext_z(rrect(-9.1, -3.6, 9.1, 3.6, 0.5), 3.1, pl)]
    L = [chain([(-5.4, 0, 2.2, 2.2), (-2.0, 0, 2.25, 2.05), (1.6, 0, 2.6, 2.05), (3.2, 0, 3.7, 1.9)], 32)]                     # body
    for s in (-1, 1):
        L.append(M.hull(union([M.sphere(1.75, 24).scale([1.15, 0.62, 1]).translate([-5.2, s * 1.65, 1.75]), M.sphere(0.9, 16).translate([-3.2, s * 2.0, 0.85])])))    # haunches
        L.append(chain([(-3.6, s * 2.1, 0.62, 0.72), (-1.2, s * 2.25, 0.5, 0.6), (-0.5, s * 2.25, 0.5, 0.66)], 16))            # hind paws
        L.append(chain([(2.6, s * 1.35, 2.6, 1.25), (2.9, s * 1.5, 0.9, 0.95), (6.6, s * 1.4, 0.58, 0.7), (7.6, s * 1.4, 0.6, 0.86)], 18))                             # forelegs
        L += [box([7.75, s * 1.4 + d - 0.09, 0], [9, s * 1.4 + d + 0.09, 2]).scale([1, 1, 0]) if False else M.sphere(0.36, 10).translate([8.1, s * 1.4 + d, 0.36]) for d in (-0.45, 0.0, 0.45)]
    L.append(chain([(3.3, 0, 0.7, 1.0), (4.7, 0, 0.7, 1.05), (5.0, 0, 2.4, 1.2), (5.3, 0, 4.0, 1.05)], 20))                    # chest
    rng = np.random.default_rng(4)
    L.append(chain([(3.2, 0, 3.0, 2.1), (3.9, 0, 5.0, 2.35), (4.1, 0, 6.6, 1.9)], 32))                                         # mane, in locks
    for j, (zc, r, x) in enumerate(((2.2, 1.9, 3.7), (3.3, 2.15, 3.75), (4.4, 2.35, 3.8), (5.5, 2.3, 3.8), (6.6, 1.95, 3.8), (7.6, 1.35, 3.7))):
        n = 13 - j
        for i in range(n):
            a = 360.0 * (i + 0.5 * (j % 2)) / n
            c, d = polar(r, a)
            L.append(chain([(x + 0.8 * c, 0.8 * d, zc + 0.55, 0.55), (x + 1.02 * c, 1.04 * d, zc - 0.35, 0.42), (x + 0.98 * c, 1.0 * d, zc - 1.0, 0.18)], 9))
    L += [chain([(5.2, 0, 6.35, 1.45), (6.5, 0, 6.0, 0.98), (7.0, 0, 5.75, 0.8)], 24), M.sphere(0.36, 12).scale([0.8, 1.3, 0.8]).translate([7.7, 0, 6.05]),     # face, muzzle, nose
          chain([(5.0, 0, 4.0, 0.9), (6.2, 0, 5.0, 0.72), (6.6, 0, 5.25, 0.6)], 18)]
    L += [chain([(5.9, s * 0.95, 6.9, 0.34), (6.7, s * 0.5, 6.85, 0.3)], 10) for s in (-1, 1)]
    L += [M.hull(M.sphere(0.5, 12).translate([4.7, s * 1.35, 8.0]) + M.sphere(0.4, 10).translate([4.5, s * 1.1, 7.0])) for s in (-1, 1)]
    L.append(chain([(-7.3, 0.4, 1.4, 0.55), (-7.7, 1.6, 0.6, 0.45), (-6.6, 2.85, 0.42, 0.42), (-4.6, 3.0, 0.42, 0.42), (-3.4, 2.95, 0.5, 0.62), (-2.7, 2.9, 0.42, 0.4)], 14))               # tail round the flank
    lion_ = union(L).translate([0, 0, pl - 0.06]) ^ box([-9, -3.6, pl - 0.05], [9, 3.6, 30])
    return union(parts) + lion_


def _blooms(kind, r, z, seed):
    """What grows out of an urn: a mound of geraniums, or a fern."""
    rng = np.random.default_rng(seed)
    out = [M.sphere(1.0, 40).scale([r, r, r * 0.72]).translate([0, 0, z]) ^ box([-9, -9, z - 0.02], [9, 9, z + 20])]
    if kind == "bloom":                                                          # heads of small florets, close together
        n, g = 30, math.pi * (3 - math.sqrt(5))
        for i in range(n):
            zz = 0.97 * (1 - (i + 0.5) / n) + 0.02
            q = math.sqrt(max(0, 1 - zz * zz))
            c = np.array([0.93 * r * q * math.cos(g * i), 0.93 * r * q * math.sin(g * i), z + max(0.72 * r * zz, 0.5) + rng.uniform(0.0, 0.3)])
            u = np.array([q * math.cos(g * i), q * math.sin(g * i), zz + 0.35])
            u /= np.linalg.norm(u)
            v = np.cross(u, [0.0, 0.0, 1.0] if q > 0.2 else [1.0, 0.0, 0.0])
            v /= np.linalg.norm(v)
            w = np.cross(u, v)
            b = rng.uniform(0.62, 0.78)
            out.append(blob(*c, b, 12, 1.0))
            out.append(M.sphere(0.3, 8).translate(list(c + u * b)))
            for k in range(5):
                a = 2 * math.pi * k / 5 + i
                d = c + b * (0.62 * u + 0.8 * (math.cos(a) * v + math.sin(a) * w))
                if d[2] > c[2] + 0.12:
                    out.append(M.sphere(0.38, 8).translate(list(d)))
    else:
        for j, (n, up, ln) in enumerate(((9, 3.6, 3.5), (8, 5.0, 2.7), (5, 6.0, 1.5))):
            for i in range(n):
                a = 360.0 * (i + 0.5 * j) / n + rng.uniform(-6, 6)
                k = rng.uniform(0.9, 1.08)
                ribs = [(0.6, 0, 0.4), (0.35 * ln, 0, up * 0.55 * k), (0.7 * ln * k, 0, up * 0.9 * k), (ln * k, 0, up * k)]
                w = [0.42, 0.55, 0.48, 0.2]
                f = union([M.hull(M.sphere(1, 10).scale([0.3, wa * 1.5, 0.4]).translate(list(p)) + M.sphere(1, 10).scale([0.3, wb * 1.5, 0.4]).translate(list(q))) for p, q, wa, wb in zip(ribs, ribs[1:], w, w[1:])])
                out.append(f.rotate([0, 0, a]).translate([0, 0, z]))
    return union(out) ^ box([-20, -20, z - 0.02], [20, 20, z + 30])


def _urn():
    """A cast garden urn on its foot and plinth, gadrooned below, its rim at POT_Z."""
    m = [sq([(0, 0), (3.2, 0), (3.2, 0.7), (2.8, 1.0), (2.8, 1.3), (0, 1.3)]),
         _gadroon(smooth([(2.55, 1.2), (2.1, 1.7), (1.6, 2.5), (1.62, 2.9), (1.95, 3.4), (2.45, 4.1), (2.75, 4.8), (2.6, 5.5), (2.75, 6.2), (3.35, 6.8), (3.55, 7.1)], 5), 14, 0.42, 3.0, 4.9, 168)]
    m.append(rev_z([(0, 7.0), (3.5, 7.0), (3.75, 7.2), (3.75, 7.45), (3.55, POT_Z), (0, POT_Z)], 96))
    m += [cr for cr in [rev_z([(2.5, 4.95), (2.95, 5.15), (2.95, 5.3), (2.5, 5.5)], 96)]]
    for s in (-1, 1):                                                            # handles
        m.append(along_y(stroke([(1.9, 3.95), (2.85, 4.75), (3.55, 5.5), (3.65, 6.3), (3.1, 6.9)], 0.55, 0.6), -0.4, 0.4).rotate([0, 0, 90 - 90 * s]))
    return union(m)


@solid
def urn_geranium():
    """An urn heaped with geraniums."""
    return _urn() + _blooms("bloom", 3.35, POT_Z, 3)


@solid
def urn_fern():
    """An urn with a fern."""
    return _urn() + _blooms("fern", 2.6, POT_Z, 7)


def _tub():
    """A panelled orangery tub with a cap at each corner post."""
    m = [box([-3.1, -3.1, 0.0], [3.1, 3.1, 1.0]) - box([-2.1, -9, -1], [2.1, 9, 0.6]) - box([-9, -2.1, -1], [9, 2.1, 0.6]), box([-3.0, -3.0, 0.98], [3.0, 3.0, POT_Z - 0.6])]
    m[0] = m[0] + box([-3.6, -3.6, 0], [3.6, 3.6, 0.5])                          # the paver it stands on
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.append(sq([(0, 0), (0.62, 0), (0.62, 6.5), (0.8, 6.7), (0.8, 6.9), (0.3, 7.4), (0.0, POT_Z)]).translate([sx * 2.85, sy * 2.85, 0]))
    cut = []
    for k in range(4):
        cut.append((box([-2.0, -3.3, 1.7], [2.0, -2.75, 6.2]) - box([-1.6, -3.3, 2.1], [1.6, -2.6, 5.8])).rotate([0, 0, 90 * k]))
        cut += [box([x - 0.1, -3.3, 2.1], [x + 0.1, -2.82, 5.8]).rotate([0, 0, 90 * k]) for x in (-0.8, 0.0, 0.8)]
    soil = rev_z([(0, 6.8), (2.4, 6.8), (1.6, 7.3), (0.9, POT_Z), (0, POT_Z)], 32)
    return union(m) - union(cut) + soil


def _clipped(profile, seed, step=0.62, amp=0.24):
    """Clipped box: a turned shape roughened with small leaves."""
    rng = np.random.default_rng(seed)
    out = [rev_z(profile + [(0, profile[-1][1]), (0, profile[0][1])], 48)]
    p = np.array(profile, float)
    for a, b in zip(p, p[1:]):
        L = float(np.linalg.norm(b - a))
        for t in np.arange(step / 2, L, step):
            r, z = a + (b - a) * t / L
            n = max(4, int(2 * math.pi * r / step))
            if z - profile[0][1] < 0.45:
                continue
            for i in range(n):
                th = 2 * math.pi * (i + rng.uniform(0, 1)) / n
                under = b[0] - a[0] > 0.3 * (b[1] - a[1])                       # on an underside, the leaves lie flatter
                q = r - (0.4 if under else 0.2) + rng.uniform(-0.05, amp - 0.05)
                out.append(blob(q * math.cos(th), q * math.sin(th), z + (0.12 if under else 0), 0.42, 6, 0.95 if under else 1.3))
    return union(out)


@solid
def topiary_spiral():
    """A box spiral in a panelled tub."""
    z0 = POT_Z
    n = 60
    prof = [(1.3, z0 - 0.05), (2.9, z0 + 1.7), (2.75, z0 + 3.4), (0.5, z0 + 17.2), (0.12, z0 + 17.8)]
    body = _clipped(prof, 2)
    turns, H = 4.0, 15.6
    cut = []
    for k in range(int(turns * n)):                                              # a helical groove, its roof at 45 degrees
        def tri(k):
            t = k / (turns * n)
            z = z0 + 2.6 + H * t
            r = float(np.interp(z, [z0 + 3.4, z0 + 17.2], [2.95, 0.6]))
            d = 0.62 * r
            q = [(r - d, z), (r + 1.2, z - 0.55 * (d + 0.6)), (r + 1.2, z + 0.95 * (d + 1.0))]
            a = 2 * math.pi * k / n
            return [(rr * math.cos(a), rr * math.sin(a), zz) for rr, zz in q]
        cut.append(M.hull_points(tri(k) + tri(k + 1)))
    return _tub() + (body - union(cut))


@solid
def topiary_balls():
    """A double-ball standard in a panelled tub."""
    z0 = POT_Z
    ball = lambda zc, r: [(r * math.cos(t), zc + r * math.sin(t)) for t in np.linspace(-math.pi / 4, math.pi / 2 - 0.05, 12)]
    r1, r2 = 3.3, 2.3
    p1 = [(1.3, z0 - 0.05), (1.3, z0 + 3.0 - 1.6)] + ball(z0 + 4.55, r1)
    p2 = [(1.25, z0 + 7.0), (1.25, z0 + 8.6)] + ball(z0 + 10.9, r2)
    return _tub() + _clipped(p1, 5) + _clipped(p2, 6)


BENCH_L = 17.4


@solid
def bench():
    """A cast-iron garden settee with a fern-leaf back, printed on its back."""
    L, t = BENCH_L / 2, 0.8
    crest = poly([(x, 8.6 + 1.0 * math.cos(math.pi * x / L * 0.5) + 0.75 * abs(math.cos(1.5 * math.pi * x / L))) for x in np.linspace(L, -L, 90)] + [(-L, 4.7), (L, 4.7)])
    inner = crest.offset(-0.62, JoinType.Round)
    leaf = [crest - inner, CS.square((2 * L, 0.8)).translate((-L, 4.7))]
    for x0 in (-5.55, 0.0, 5.55):                                                # three fern fans, each on its stem
        for a in (90, 62, 118, 36, 144):
            ln = 4.6 if a == 90 else (4.1 if a in (62, 118) else 3.2)
            tip = polar(ln, a, (x0, 5.3))
            leaf.append(stroke([(x0, 5.3), tip], 0.5, 0.42))
            for f in (0.38, 0.62, 0.86):
                b = polar(ln * f, a, (x0, 5.3))
                leaf += [stroke([b, polar(0.95 - 0.3 * f, a + s * 52, b)], 0.42, 0.36) for s in (-1, 1)]
        leaf.append(circle((x0, 5.35), 0.7, 20) ^ above(5.3))
    back = cs_union(leaf) ^ crest
    legs = [stroke([(x, 5.0), (x + s * 0.12, 2.6), (x + s * 0.5, 0.35)], 0.95, 0.85) for x, s in ((-L + 0.75, -1), (L - 0.75, 1), (0, 0))]
    legs.append(stroke([(-L + 0.7, 1.7), (0, 2.5), (L - 0.7, 1.7)], 0.55))       # a stretcher between the back legs
    out = [ext_z(back, 0, t), ext_z(cs_union(legs) ^ above(0.0), 0, t)]
    seat = box([-L + 0.35, 4.7, 0.0], [L - 0.35, 5.35, 5.3])
    holes = [M.cylinder(3, 0.62, 0.62, 4).rotate([-90, 0, 0]).translate([x, 4.0, z]) for i, z in enumerate((1.75, 2.75, 3.75)) for x in np.arange(-L + 1.35 + 0.95 * (i % 2), L - 1.0, 1.9)]
    out.append(seat - union(holes) + box([-L + 0.35, 4.5, 4.7], [L - 0.35, 5.35, 5.45]))
    end = cs_union([poly([(0, 0), (0, 0.8), (5.45, 0.8), (5.45, 0)]),            # the end frame, seen from the side: (height off the back, up)
                    stroke([(4.95, 0.3), (5.05, 2.4), (4.95, 5.0)], 0.85, 0.9), stroke([(4.95, 5.0), (4.85, 6.4), (5.0, 7.6)], 0.75, 0.75),
                    stroke([(0, 8.2), (1.6, 8.0), (3.6, 7.75), (5.15, 7.6)], 0.7, 0.8), circle((5.05, 7.45), 0.62, 18), CS.square((5.4, 0.7)).translate((0, 4.68)),
                    circle((2.8, 2.65), 1.35, 36) - circle((2.8, 2.65), 0.85, 32), stroke([(0.3, 2.65), (1.7, 2.65)], 0.6), stroke([(3.9, 2.65), (4.9, 2.65)], 0.6),
                    stroke([(2.8, 1.5), (2.8, 0.5)], 0.6), stroke([(2.8, 3.8), (2.8, 5.0)], 0.6), circle((2.8, 2.65), 0.4, 16), stroke([(1.7, 2.65), (3.9, 2.65)], 0.4),
                    stroke([(0.4, 5.2), (2.4, 6.2), (3.4, 7.7)], 0.55)])
    # (z off the plate, y up) -> a plate standing on the back
    plate = M.extrude(end, 0.8).transform(np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], float))
    if plate.volume() < 0:
        raise ValueError("bench end inside out")
    for x in (-L - 0.05, L - 0.75):
        out.append(plate.translate([x, 0, 0]))
    return union(out) ^ box([-20, 0, 0], [20, 20, 20])


@solid
def arbor():
    """A lattice arbor on a stone threshold, a rambler rose in full bloom over its top."""
    W, D, zr, z1 = 8.3, 5.2, ARBOR_Z, 17.0                                        # half width, half depth, where the roses start, the springing
    joints = [box([x - 0.12, -9, 0.55], [x + 0.12, 9, 2]) for x in (-3.7, 0.0, 3.7)] + [box([-W + 0.6, -0.12, 0.55], [W - 0.6, 0.12, 2])]
    parts = [box([-W - 0.9, -D - 0.9, 0], [W + 0.9, D + 0.9, 0.8]) - union(joints)]
    a = W - 1.45                                                                 # the arch inside: round to 45 degrees, then straight, a short flat crown
    r = 0.95 * a
    half = [(a - r + r * math.cos(t), z1 + r * math.sin(t)) for t in np.linspace(0, math.pi / 4, 9)]
    x45, z45 = half[-1]
    half += [(1.7, z45 + x45 - 1.7), (0.85, z45 + x45 - 1.3), (0.0, z45 + x45 - 1.15)]
    inner = poly([(-a, z1 - 30), (a, z1 - 30)] + half + [(-x, z) for x, z in half[::-1][1:]])
    outer = inner.offset(1.45, JoinType.Round, circular_segments=48)
    for s in (-1, 1):
        x0, x1 = sorted((s * W, s * (W - 1.4)))
        xm = (x0 + x1) / 2
        for y in (-D, 0, D):
            parts.append(box([x0, y - 0.8, 0.7], [x1, y + 0.8, z1 + 0.4]))
            parts.append(sq([(0, 0.7), (1.1, 0.7), (1.1, 1.7), (0.8, 2.1), (0, 2.1)]).translate([xm, y, 0]))
        lat = []
        for q in np.arange(-3 * D, 24, 1.9):
            lat += [bar((-D, q), (D, q + 2 * D), 0.55), bar((D, q), (-D, q + 2 * D), 0.55)]
        parts.append(along_x(cs_union(lat) ^ CS.square((2 * D, z1 - 1.9)).translate((-D, 1.9)), xm - 0.42, xm + 0.42))
        parts += [along_x(CS.square((2 * D, 0.7)).translate((-D, z)), xm - 0.55, xm + 0.55) for z in (1.9, 9.4)]
        lower = [(y, zr + 0.9 + 0.55 * math.sin(1.9 * y + s) + 0.3 * math.sin(4.3 * y)) for y in np.linspace(-D, D, 40)]
        parts.append(along_x(poly(lower + [(D, z1 + 0.4), (-D, z1 + 0.4)]), xm - 0.35, xm + 0.35))       # leaves behind the climbing roses
    parts.append(along_y((outer - inner) ^ above(z1 - 0.01), -D - 0.55, D + 0.55))
    rng = np.random.default_rng(12)
    path = [(W - 0.45, z) for z in np.arange(zr + 1.2, z1, 0.5)] + [(x + 1.15 * (x / a if abs(x) > 2 else x / a), z + 1.1 * min(1.0, (z - z1) / 5.0)) for x, z in half]
    path = np.array(path + [(-x, z) for x, z in path[::-1][1:]])
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])

    def rose(x, y, z, r, nx, ny, nz):
        """One bloom facing (nx, ny, nz): a ball on a 45 degree point, five petals round its heart."""
        z = max(z, zr + 1.35 * r + 0.02)
        u = np.array([nx, ny, nz], float)
        u /= np.linalg.norm(u)
        v = np.cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0.0, 0.0])
        v /= np.linalg.norm(v)
        w = np.cross(u, v)
        out = [blob(x, y, z, r, 12, 1.35), M.sphere(0.34 * r, 8).translate(list(np.array([x, y, z]) + u * r * 0.92))]
        for k in range(5):
            t = 2 * math.pi * k / 5 + x + y
            p = np.array([x, y, z]) + r * (0.62 * u + 0.62 * (math.cos(t) * v + math.sin(t) * w))
            if p[2] > z - 0.05 * r:
                out.append(M.sphere(0.42 * r, 8).translate(list(p)))
        return out

    for q in np.arange(0.3, cum[-1], 1.25):
        for y in np.arange(-D - 0.2, D + 0.3, 1.3):
            t = min(max(q + rng.uniform(-0.45, 0.45), 0.0), cum[-1])
            x, z = np.interp(t, cum, path[:, 0]), np.interp(t, cum, path[:, 1])
            up = min(max((z - z1) / 9.0, 0.0), 1.0)
            lift = 0.55 * (1 + math.sin(1.1 * q + 0.7 * y)) * up
            parts += rose(x, float(np.clip(y + rng.uniform(-0.4, 0.4), -D - 0.4, D + 0.4)), z + lift, rng.uniform(0.72, 1.12), (1 - up) * np.sign(x) + 0.1 * x / a, 0.05, 0.25 + up)
    mid = [((x + 0.55 * x / a) if z >= z1 else W - 0.55 * np.sign(1), z + 0.5 * min(1.0, max(0.0, (z - z1) / 5.0))) for x, z in half]
    mid = np.array(mid + [(-x, z) for x, z in mid[::-1][1:]])
    cm = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))])
    for q in np.arange(0.2, cm[-1], 1.05):                                        # and round the two faces of the arch
        for sy in (-1, 1):
            x, z = np.interp(q, cm, mid[:, 0]), np.interp(q, cm, mid[:, 1])
            parts += rose(x + rng.uniform(-0.15, 0.15), sy * (D + 0.5), z + rng.uniform(0.0, 0.35), rng.uniform(0.55, 0.78), 0.0, sy, 0.45)
    keep = inner.offset(-0.02, JoinType.Miter) ^ above(1.0)
    return union(parts) - along_y(keep, -9, 9)


def _box_hedge(outline, h, seed):
    """A clipped box hedge: a block of small leaves on its trunk line."""
    rng = np.random.default_rng(seed)
    core = [ext_z(outline.offset(-0.32, JoinType.Round), 0, h - 0.3), ext_z(outline.offset(0.1, JoinType.Round), 0, 0.3)]      # leaves over a flat foot
    for ring in outline.offset(-0.36, JoinType.Round).to_polygons():
        p = np.vstack([ring, ring[:1]])
        for a, b in zip(p, p[1:]):
            L = float(np.linalg.norm(b - a))
            for t in np.arange(0, L, 0.62):
                for z in np.arange(0.55, h, 0.62):
                    q = a + (b - a) * (t + rng.uniform(0, 0.4)) / max(L, 1e-6)
                    core.append(blob(q[0] + rng.uniform(-0.12, 0.12), q[1] + rng.uniform(-0.12, 0.12), min(z + rng.uniform(-0.12, 0.12), h - 0.42), rng.uniform(0.36, 0.48), 6, 1.25))
    x0, y0, x1, y1 = outline.bounds()
    inn = outline.offset(-0.5, JoinType.Round)
    pts = [(x, y) for x in np.arange(x0, x1, 0.62) for y in np.arange(y0, y1, 0.62)]
    for x, y in pts:
        x, y = x + rng.uniform(-0.2, 0.2), y + rng.uniform(-0.2, 0.2)
        if not (circle((x, y), 0.05, 6) ^ inn).is_empty():
            core.append(M.sphere(rng.uniform(0.38, 0.5), 6).translate([x, y, h - 0.45 + rng.uniform(-0.08, 0.05)]))
    return union(core) ^ box([-60, -60, 0], [60, 60, 40])


@solid
def hedge_run():
    """A straight run of clipped box, 9 ft long."""
    return _box_hedge(CS.square((31.0, 4.6)).translate((-15.5, -2.3)), 5.0, 21)


@solid
def hedge_corner():
    """A corner of clipped box with a ball on it."""
    o = poly([(-2.3, -2.3), (12.0, -2.3), (12.0, 2.3), (2.3, 2.3), (2.3, 12.0), (-2.3, 12.0)])
    ball = [(2.15 * math.cos(t), 6.4 + 2.15 * math.sin(t)) for t in np.linspace(-math.pi / 4, math.pi / 2 - 0.05, 10)]
    return _box_hedge(o, 5.0, 22) + _clipped([(1.3, 4.2)] + ball, 9)


@solid
def sundial():
    """A sundial on a turned baluster and two octagonal steps."""
    m = [sq([(0, 0), (4.6, 0), (4.6, 0.9), (3.3, 0.9), (3.3, 1.8), (0, 1.8)], n=8), sq([(0, 1.78), (1.9, 1.78), (1.9, 2.6), (1.5, 2.9), (0, 2.9)]),
         rev_z(smooth([(1.35, 2.85), (1.2, 3.3), (1.55, 4.4), (1.45, 5.6), (0.95, 7.2), (0.8, 8.4), (1.05, 8.9), (1.2, 9.1)], 6) + [(0, 9.1), (0, 2.85)], 48),
         rev_z([(0, 9.05), (1.15, 9.05), (2.5, 10.3), (2.75, 10.4), (2.75, 11.0), (0, 11.0)], 64)]
    dial = [circle((0, 0), 2.5, 64) - circle((0, 0), 2.15, 64)] + [bar(polar(1.35, a), polar(2.2, a), 0.4) for a in range(0, 360, 30)]
    m.append(ext_z(cs_union(dial), 10.95, 11.25))
    m.append(along_y(poly([(-1.5, 10.9), (1.6, 10.9), (1.6, 11.5), (1.45, 13.3)]), -0.28, 0.28))
    return union(m)


@solid
def birdbath():
    """A shell-lobed bird bath with two birds on its rim."""
    m = [sq([(0, 0), (3.7, 0), (3.7, 0.6), (2.7, 0.6), (2.7, 1.0), (2.4, 1.3), (0, 1.3)], n=8),
         _gadroon(smooth([(2.6, 1.1), (2.2, 1.7), (1.9, 3.0), (1.75, 5.2), (1.8, 6.2), (1.9, 6.7)], 6), 8, 0.28, 1.8, 6.2, 128),
         _gadroon(smooth([(1.8, 6.6), (2.5, 7.3), (3.7, 8.7), (4.2, 9.3)], 6), 12, 0.4, 7.0, 9.5, 144)]
    body = union(m) + rev_z([(0, 9.0), (4.0, 9.0), (4.25, 9.3), (4.15, 9.7), (3.8, 9.8), (0, 9.8)], 72)
    body = body - rev_z([(0, 9.25), (2.2, 9.35), (3.3, 9.6), (3.5, 9.81), (3.5, 12), (0, 12)], 64)
    for a, t in ((35, 200), (170, 20)):
        x, y = polar(3.75, a)
        b = union([chain([(0.55, 0, 0.55, 0.42), (-0.1, 0, 0.62, 0.55), (-0.75, 0, 0.6, 0.4), (-1.5, 0, 0.9, 0.2)], 14), M.sphere(0.45, 14).translate([0.72, 0, 1.25]),
                   chain([(0.55, 0, 0.7, 0.42), (0.7, 0, 1.2, 0.4)], 12), M.cylinder(0.5, 0.2, 0.03, 8).rotate([0, 90, 0]).translate([1.05, 0, 1.25]), M.cylinder(0.6, 0.5, 0.36, 12).translate([0.1, 0, -0.1])])
        body = body + b.rotate([0, 0, t]).translate([x, y, 9.7])
    return body


def scene_garden():
    """The garden set out: four beds of clipped box round the fountain, gravel walks between."""
    s = {}
    gravel = ext_z(rrect(-76, -47, 76, 47, 3.0), -0.6, 0.25)
    F._put(s, "gravel", gravel)
    for sx in (-1, 1):
        for sy in (-1, 1):
            bed = rrect(*sorted((sx * 25.5, sx * 63.0))[:1], *sorted((sy * 15.0, sy * 40.0))[:1], *sorted((sx * 25.5, sx * 63.0))[1:], *sorted((sy * 15.0, sy * 40.0))[1:], 0.6)
            F._put(s, "turf", ext_z(bed, 0.2, 0.6))
    P = 0.25
    show_at(s, fountain(), "Turquoise", (WATER_Z, "Bone White"), 0, 0, P)
    hr, hc = hedge_run(), hedge_corner()
    for sx in (-1, 1):                                                           # one L of box in each quarter
        for sy in (-1, 1):
            rz = {(-1, 1): 270, (1, 1): 180, (1, -1): 90, (-1, -1): 0}[(sx, sy)]
            show_at(s, hc, "Mistletoe Green", None, sx * 62.0, sy * 40.0, 0.3, rz)
            show_at(s, hr, "Mistletoe Green", None, sx * 34.3, sy * 40.0, 0.3, 0.0)
    b = bench()
    show_at(s, b, "White", None, -30.0, 33.0, 0.5, 0, stand=True)
    show_at(s, b, "White", None, 30.0, 33.0, 0.5, 0, stand=True)
    show_at(s, b, "White", None, -52.0, 0.0, P, 90, stand=True)
    show_at(s, b, "White", None, 52.0, 0.0, P, -90, stand=True)
    show_at(s, statue_flora(), "Bone White", None, -46.0, 25.0, 0.5)
    show_at(s, statue_bearer(), "Bone White", None, 46.0, 25.0, 0.5)
    show_at(s, arbor(), "White", (ARBOR_Z, "Sakura Pink"), 0, 38.0, P)
    show_at(s, lion(), "Bone White", None, -14.0, -40.0, P, -90)
    show_at(s, lion(), "Bone White", None, 14.0, -40.0, P, -90)
    g, f = urn_geranium(), urn_fern()
    show_at(s, g, "Bone White", (POT_Z, "Red"), -14.0, 26.0, P)
    show_at(s, g, "Bone White", (POT_Z, "Red"), 14.0, 26.0, P)
    show_at(s, f, "Bone White", (POT_Z, "Mistletoe Green"), -26.0, -8.0, P)
    show_at(s, f, "Bone White", (POT_Z, "Mistletoe Green"), 26.0, -8.0, P)
    sp, bl = topiary_spiral(), topiary_balls()
    show_at(s, sp, "Bone White", (POT_Z, "Mistletoe Green"), -30.0, -22.0, 0.5)
    show_at(s, sp, "Bone White", (POT_Z, "Mistletoe Green"), 30.0, -22.0, 0.5)
    show_at(s, bl, "Bone White", (POT_Z, "Mistletoe Green"), -58.0, 20.0, 0.5)
    show_at(s, bl, "Bone White", (POT_Z, "Mistletoe Green"), 58.0, 20.0, 0.5)
    show_at(s, sundial(), "Bone White", None, -46.0, -27.0, 0.5, 90)
    show_at(s, birdbath(), "Bone White", None, 46.0, -27.0, 0.5)
    return s


STANDINS = {"gravel": ["#B9AB92", 0.95, 0.0], "turf": ["#5F7F35", 0.95, 0.0]}
SCENES = {"garden": scene_garden}
