"""Scenery packs, second batch, part b (SCENERY_BATCH2.md): the depot platform (the filling station is in hoarch.scenes2b2,
Main Street in scenes2b3, the smithy in scenes2b4). Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in
hoarch.scenes2: every overhang 45 degrees or less (or 0.5 mm or less, or a short bridge), nothing floating, no sealed
pockets, colour changes on the 0.2 mm grid, at most one per piece. Generic: no railroad's, agency's or maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads6b import blocked
from .flatloads7 import above, blocked_y, smooth
from .flatloads7c import bar
from .flatloads8 import chain, stroke, volute
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect
from .scenes2 import _gadroon, show_at, sq
from .storefront import text_cs

S2 = math.sqrt(2.0)
R = lambda x0, y0, x1, y1: CS.square((x1 - x0, y1 - y0)).translate((x0, y0))      # a rectangle, as a section


# ================================================================== shared helpers
def grain(x0, x1, y0, y1, z, seed=1, along="x", n=None, depth=0.1, w=0.16):
    """Wood grain for a face looking up at z: short hairline grooves (to cut), running along x or y."""
    rng = np.random.default_rng(seed)
    if along == "y":
        return union([box([a, b, z - depth], [c, d, z + 1]) for a, b, c, d in _hair(rng, y0, y1, x0, x1, n, w, True)])
    return union([box([a, b, z - depth], [c, d, z + 1]) for a, b, c, d in _hair(rng, x0, x1, y0, y1, n, w, False)])


def _hair(rng, u0, u1, v0, v1, n, w, swap):
    n = n or max(2, int((u1 - u0) * (v1 - v0) / 14.0))
    out = []
    for _ in range(n):
        L = rng.uniform(0.12, 0.4) * (u1 - u0)
        u, v = rng.uniform(u0, u1 - L), rng.uniform(v0, v1 - w)
        out.append((v, u, v + w, u + L) if swap else (u, v, u + L, v + w))
    return out


def planks(x0, x1, y0, y1, z, n, along="x", gap=0.16, depth=0.3, seed=1, nails=True):
    """The joints, grain and nail holes of a planked top at z (to cut): n boards running along x or y."""
    cuts = [grain(x0, x1, y0, y1, z, seed, along)]
    if along == "x":
        w = (y1 - y0) / n
        cuts += [box([x0 - 1, y0 + k * w - gap / 2, z - depth], [x1 + 1, y0 + k * w + gap / 2, z + 1]) for k in range(1, n)]
    else:
        w = (x1 - x0) / n
        cuts += [box([x0 + k * w - gap / 2, y0 - 1, z - depth], [x0 + k * w + gap / 2, y1 + 1, z + 1]) for k in range(1, n)]
    if nails:
        r = 0.13
        for k in range(n):
            for t in (0.28, 0.72):
                for e in (0, 1):
                    p = ((x0 + 0.5, x1 - 0.5)[e], y0 + (k + t) * w) if along == "x" else (x0 + (k + t) * w, (y0 + 0.5, y1 - 0.5)[e])
                    cuts.append(M.cylinder(1.2, r, r, 6).translate([p[0], p[1], z - 0.2]))
    return union(cuts)


def _wheel(x, z, r, n, y0, y1, rim=0.72, hub=1.0, sp=0.56, a0=0.0, out=1):
    """A spoked wheel standing on edge, its axle along y: tyre and felloe, n spokes set in from the faces, the hub with
    its cap standing out on the ``out`` side."""
    ring = circle((0, 0), r, 96) - circle((0, 0), r - rim, 72)
    tyre = ring - (circle((0, 0), r - 0.28, 96) - circle((0, 0), r - 0.42, 96))
    spokes = cs_union([bar((0, 0), polar(r - rim / 2, a0 + 360.0 * k / n), sp) for k in range(n)])
    P = lambda c: c.translate((x, z))
    m = [along_y(P(ring), y0 + 0.12, y1 - 0.12), along_y(P(tyre), y0, y1), along_y(P(spokes), y0 + 0.16, y1 - 0.16), along_y(P(circle((0, 0), hub, 32)), y0, y1)]
    f = y1 if out > 0 else y0
    m += [cyl_y(*sorted((f - out * 0.02, f + out * 0.3)), x, z, hub * 0.72, 24), cyl_y(*sorted((f, f + out * 0.48)), x, z, hub * 0.42, 6)]
    return union(m)


# ================================================================== 2. the old depot platform
WAG_L, WAG_W = 35.0, 13.0    # a baggage wagon's deck, 10 ft x 3 ft 9 in
WAG_Z = 10.6                 # the underside of its deck off the ground
WAG_T = 1.6                  # deck and sills
WAG_SEAT = 0.4               # the running gear beds this deep into the deck
WAG_RX, WAG_FX = -10.6, 10.4 # rear and front axles
LUG_Z = 4.0                  # luggage: trunks below, bags and boxes above
CRANE_Z = 1.2                # the mail crane, on its back: iron below, the pouch above
FIRE_Z = 1.0                 # the fire bucket rack, on its back: white board below, red above


def _gear_up():
    """A baggage wagon's running gear the right way up, wheels on z = 0: two spoked wheel pairs on their axles, the arched
    bolsters with knee braces, the fifth wheel, the reach and its braces, the foot of the tongue."""
    m, H = [], WAG_Z
    for x, r, n in ((WAG_RX, 5.25, 12), (WAG_FX, 4.5, 10)):
        for s in (-1, 1):
            y0, y1 = sorted((s * 5.15, s * 6.15))
            m.append(_wheel(x, r, r, n, y0, y1, a0=180.0 / n, out=s))
            m.append(box([x - 0.85, s * 5.55 - 0.32, 2 * r - 0.35], [x + 0.85, s * 5.55 + 0.32, H]))      # rub iron over the tyre
        m.append(cyl_y(-5.3, 5.3, x, r, 0.6, 24))
        ax = R(-4.9, r - 0.75, 4.9, r + 0.75)                                    # axle beam, bolster and legs, seen from the end
        top = R(-4.7, H - 1.7, 4.7, H)
        arch = cs_union([ax, top, R(-4.3, r, -2.9, H), R(2.9, r, 4.3, H), R(-0.8, r, 0.8, H)])
        kn = []
        for a, b in ((-2.9, -0.8), (0.8, 2.9)):
            kn += [poly([(a, r + 0.7), (a + 0.95, r + 0.7), (a, r + 1.65)]), poly([(b, r + 0.7), (b - 0.95, r + 0.7), (b, r + 1.65)]),
                   poly([(a, H - 1.65), (a + 0.95, H - 1.65), (a, H - 2.6)]), poly([(b, H - 1.65), (b - 0.95, H - 1.65), (b, H - 2.6)])]
        m.append(along_x(cs_union([arch] + kn), x - 0.8, x + 0.8))
        m.append(along_x(cs_union([R(-4.5, r - 0.45, 4.5, r + 0.45)]), x - 1.1, x + 1.1))
        for s in (-1, 1):                                                        # axle clips
            m += [box([x - 1.15, s * 3.6 - 0.35, r - 0.95], [x + 1.15, s * 3.6 + 0.35, r + 0.95])] + [bolt_x(x + d * 1.15, s * 3.6, r + e, d, 0.2) for d in (-1, 1) for e in (-0.6, 0.6)]
    xf = WAG_FX
    m += [ext_z(circle((xf, 0), 4.1, 72), H - 0.7, H), ext_z(circle((xf, 0), 3.85, 72), H - 1.0, H - 0.69), M.cylinder(2.7, 1.4, 4.1, 64).translate([xf, 0, H - 4.0])]        # fifth wheel
    m.append(M.cylinder(0.75, 4.1, 4.1, 72).translate([xf, 0, H - 1.75]))
    m.append(box([WAG_RX, -0.7, H - 1.5], [xf, 0.7, H]))                          # reach, its two braces
    m.append(along_y(poly([(WAG_RX, 5.0), (WAG_RX + 0.9, 5.0), (WAG_RX + 5.6, H - 1.2), (WAG_RX + 4.2, H - 1.2)]), -0.55, 0.55))
    m.append(along_y(bar((xf + 0.2, 3.9), (xf + 5.75, H + 0.5), 1.05), -0.55, 0.55))      # foot of the tongue, folded up
    for s in (-1, 1):                                                            # its hounds
        m.append(M.hull(union([box([xf + 0.5, s * 2.6 - 0.35, 4.1], [xf + 0.9, s * 2.6 + 0.35, 5.0]), box([xf + 3.1, s * 0.3 - 0.35, 6.4], [xf + 3.5, s * 0.3 + 0.35, 7.3])])))
    m.append(cyl_y(-1.0, 1.0, xf + 3.9, 8.5, 0.55, 20))
    return union(m) ^ box([-99, -99, 0], [99, 99, H])


@solid
def wagon_gear():
    """The running gear, printed upside down on the face that glues under the deck."""
    return _gear_up().rotate([180, 0, 0]).translate([0, 0, WAG_Z])


@solid
def wagon_body():
    """A baggage wagon's body: the planked deck on its sills, stake end racks with their braces, the tongue folded up
    against the front rack. A pocket underneath seats the running gear."""
    L, W, T = WAG_L / 2, WAG_W / 2, WAG_T
    top = [planks(-L, L, -W + 0.75, W - 0.75, T, 6, seed=3)]
    top += [box([-L - 1, s * (W - 0.75) - 0.08, T - 0.3], [L + 1, s * (W - 0.75) + 0.08, T + 1]) for s in (-1, 1)]
    m, cut = [box([-L, -W, 0], [L, W, T]) - union(top)], []
    foot = _gear_up().slice(WAG_Z - 0.05).offset(0.18, JoinType.Miter)
    cut.append(ext_z(foot ^ R(-L + 0.6, -9, L - 0.6, 9), -1, WAG_SEAT))
    m += [box([x - 0.4, s * W - 0.25, 0.25], [x + 0.4, s * W + 0.25, T + 0.05]) for x in (-13.2, -7.9, -2.6, 2.6, 7.9, 13.2) for s in (-1, 1)]                 # sill straps
    m += [bolt_y(x, s * (W + 0.25), 0.85, s, 0.2) for x in (-13.2, -7.9, -2.6, 2.6, 7.9, 13.2) for s in (-1, 1)]
    h = T + 9.6
    for e in (-1, 1):                                                            # end racks
        xo = e * (L - 0.05)
        xi = xo - e * 1.0
        st = [R(y - 0.5, 0.0, y + 0.5, h) for y in (-5.6, -1.9, 1.9, 5.6)]
        cap = [(y, h - 0.55 + 1.35 * math.cos(math.pi * y / 13.6)) for y in np.linspace(-6.3, 6.3, 30)]
        st.append(poly([(-6.3, h - 1.05)] + cap + [(6.3, h - 1.05)]))
        m.append(along_x(cs_union(st), *sorted((xo, xi))))
        sl = [R(-6.1, z, 6.1, z + 1.05) for z in (T + 1.0, T + 3.1, T + 5.2, T + 7.3)]
        m.append(along_x(cs_union(sl), *sorted((xi + e * 0.1, xi - e * 0.45))))
        m += [bolt_x(xo, y, z + 0.52, e, 0.19) for y in (-5.6, -1.9, 1.9, 5.6) for z in (T + 1.0, T + 3.1, T + 5.2, T + 7.3)]
        for s in (-1, 1):                                                        # iron braces down to the sills
            m.append(along_y(cs_union([bar((xi, T + 4.6), (xi - e * 4.6, T), 0.7), R(*sorted((xi - e * 5.4, xi - e * 4.0))[:1], T - 0.01, *sorted((xi - e * 5.4, xi - e * 4.0))[1:], T + 0.35)]), *sorted((s * 5.55, s * 6.25))))
        m += [box([*sorted((xo - e * 0.1, xo + e * 0.28))[:1], y - 0.62, 0.0], [*sorted((xo - e * 0.1, xo + e * 0.28))[1:], y + 0.62, T - 0.2]) for y in (-5.6, -1.9, 1.9, 5.6)]        # stake pockets
    xt = L + 0.05
    m.append(box([xt - 0.1, -0.5, 0.0], [xt + 0.95, 0.5, T + 8.0]))              # the tongue, its D handle and the hook that holds it
    dh = cs_union([stroke([(-0.0, T + 7.6), (-1.35, T + 8.9), (-1.35, T + 10.2), (-0.8, T + 10.75)], 0.75), stroke([(0.0, T + 7.6), (1.35, T + 8.9), (1.35, T + 10.2), (0.8, T + 10.75)], 0.75), bar((-1.0, T + 10.75), (1.0, T + 10.75), 0.75)])
    m.append(along_x(dh, xt + 0.1, xt + 0.9))
    m += [box([xt - 0.1, -0.85, z], [xt + 1.2, 0.85, z + 0.7]) for z in (0.0, T + 5.9)]
    return union(m) - union(cut)


def _battens(l, w, h, lid, t=0.24):
    """The straps and slats of a trunk l x w x h, its lid seam at height ``lid``: end bands, corner caps, the lock."""
    m = []
    for x in (-l / 2 + 0.45, -l / 6, l / 6, l / 2 - 0.45):                       # bands round the body
        m.append(box([x - 0.35, -w / 2 - t, 0.0], [x + 0.35, w / 2 + t, h]))
    m.append(box([-l / 2 - t, -w / 2 - t, 0.0], [l / 2 + t, w / 2 + t, 0.55]))
    m.append(box([-l / 2 - t * 0.8, -w / 2 - t * 0.8, lid - 0.42], [l / 2 + t * 0.8, w / 2 + t * 0.8, lid - 0.1]))
    m.append(box([-l / 2 - t * 0.8, -w / 2 - t * 0.8, lid + 0.1], [l / 2 + t * 0.8, w / 2 + t * 0.8, lid + 0.42]))
    m.append(box([-0.5, -w / 2 - 0.42, lid - 1.05], [0.5, 0.0, lid + 0.5]))     # lock and hasp
    for s in (-1, 1):
        yh = [(-1.15, lid - 0.75), (-0.75, lid - 1.45), (0.75, lid - 1.45), (1.15, lid - 0.75)]                                  # leather handles on the ends
        m.append(along_x(stroke(yh, 0.5), *sorted((s * (l / 2 - 0.1), s * (l / 2 + 0.45)))))
        m += [boss_x(s * l / 2, y, lid - 0.75, 0.42, s * 0.42, 14) for y in (-1.15, 1.15)]
    for sx in (-1, 1):
        for sy in (-1, 1):                                                       # corner caps
            for z in (0.0, h - 0.95 if h > lid + 0.9 else lid - 1.1):
                m.append(box([sx * (l / 2 + t + 0.02) - (0.95 if sx > 0 else 0), sy * (w / 2 + t + 0.02) - (0.95 if sy > 0 else 0), z], [sx * (l / 2 + t + 0.02) + (0.95 if sx < 0 else 0), sy * (w / 2 + t + 0.02) + (0.95 if sy < 0 else 0), z + 0.95]))
    return m


def _trunk(l=10.4, w=5.8, h=4.0):
    """A flat steamer trunk: slatted lid and sides, banded, corner caps, lock and leather handles; flat on top at h."""
    lid = h - 1.1
    m = [box([-l / 2, -w / 2, 0], [l / 2, w / 2, h - 0.2])] + _battens(l, w, h, lid)
    m += [box([-l / 2 - 0.05, y - 0.5, h - 0.4], [l / 2 + 0.05, y + 0.5, h]) for y in (-w / 2 + 0.5, 0.0, w / 2 - 0.5)]                          # slats along the lid
    return union(m) ^ box([-50, -50, 0], [50, 50, h])


def _dome(l=9.2, w=5.4, h=7.0):
    """A dome-top trunk: the barrel lid ribbed with slats, iron bands over it, lock, corner caps and handles."""
    lid = h * 0.6
    r = h - lid
    end = lambda e: cs_union([R(-w / 2 - e, 0, w / 2 + e, lid), poly([((w / 2 + e) * math.cos(a), lid + (r + e) * math.sin(a)) for a in np.linspace(0, math.pi, 40)])])
    m = [along_x(end(0.0), -l / 2, l / 2)]
    for a in np.linspace(18, 162, 7):                                            # slats
        y, z = (w / 2) * math.cos(math.radians(a)), lid + r * math.sin(math.radians(a))
        m.append(along_x(CS.square((0.62, 0.62), True).rotate(a).translate((y * 0.985, lid + (z - lid) * 0.985)), -l / 2, l / 2))
    m += [along_x(end(0.27), x - 0.35, x + 0.35) for x in (-l / 2 + 0.35, -l / 6, l / 6, l / 2 - 0.35)]
    b = _battens(l, w, lid + 0.4, lid)
    m += [union(b) ^ box([-50, -50, 0], [50, 50, lid + 0.55])]
    return union(m)


def _suitcase(l=6.8, w=4.4, t=2.1, up=False):
    """A leather suitcase lying flat (l x w x t): rounded corners, capped, two straps with buckles, a handle on the
    front. ``up``: standing on its hinge edge, handle on top."""
    o = rrect(-l / 2, -w / 2, l / 2, w / 2, 0.6)
    m = [ext_z(o, 0, t)]
    m.append(ext_z(o.offset(0.14, JoinType.Round), t / 2 - 0.16, t / 2 + 0.16))
    cap = o.offset(0.16, JoinType.Round)
    q = cs_union([R(*sorted((sx * l, sx * (l / 2 - 1.0)))[:1], *sorted((sy * w, sy * (w / 2 - 1.0)))[:1], *sorted((sx * l, sx * (l / 2 - 1.0)))[1:], *sorted((sy * w, sy * (w / 2 - 1.0)))[1:]) for sx in (-1, 1) for sy in (-1, 1)])
    m.append(ext_z(cap ^ q, 0, t + 0.14))
    for x in (-l * 0.24, l * 0.24):                                              # straps, buckles
        m.append(box([x - 0.35, -w / 2 - 0.22, 0], [x + 0.35, w / 2 + 0.22, t + 0.22]))
        m.append(box([x - 0.5, -w / 2 - 0.36, t / 2 - 0.4], [x + 0.5, -w / 2, t / 2 + 0.4]))
    if up:                                                                       # turned up on edge, the handle in the open
        m.append(box([-1.15, -w / 2 - 0.85, t / 2 - 0.32], [1.15, -w / 2 - 0.35, t / 2 + 0.32]))
        m += [box([x - 0.25, -w / 2 - 0.8, t / 2 - 0.32], [x + 0.25, -w / 2 + 0.1, t / 2 + 0.32]) for x in (-0.9, 0.9)]
        return union(m).rotate([-90, 0, 0]).rotate([0, 0, 180]).translate([0, t / 2, w / 2]) ^ box([-50, -50, 0], [50, 50, 50])
    m.append(M.hull(union([box([-1.1, -w / 2 - 0.6, t / 2 - 0.1], [1.1, -w / 2, t / 2 + 0.3]), box([-1.1, -w / 2 - 0.01, t / 2 - 0.65], [1.1, -w / 2, t / 2 - 0.6])])))
    return union(m)


def _hatbox(r=2.1, h=2.5):
    """A round hatbox: the lid's rim, a ribbon crossed over it and tied."""
    m = [rev_z([(0, 0), (r, 0), (r, h - 0.85), (r + 0.18, h - 0.7), (r + 0.18, h - 0.1), (r + 0.05, h), (0, h)], 56)]
    for a in (20, 110):
        m.append(box([-r - 0.3, -0.27, 0], [r + 0.3, 0.27, h + 0.18]).rotate([0, 0, a]))
    m += [chain([(0, 0, h + 0.1, 0.4), (*polar(0.85, a), h + 0.3, 0.38)], 12) for a in (65, 245)]
    return union(m)


def _carpetbag(l=5.6, w=2.6, h=3.0):
    """A carpet bag: a soft belly drawn up to its brass jaws, a handle over them."""
    rings = []
    for z, a, b in ((0.0, 0.94, 0.8), (0.5, 1.0, 1.0), (1.2, 1.0, 1.0), (2.0, 0.94, 0.72), (h - 0.35, 0.88, 0.36), (h, 0.88, 0.32)):
        o = [(l / 2 * a * math.copysign(abs(math.cos(t)) ** 0.45, math.cos(t)), w / 2 * b * math.copysign(abs(math.sin(t)) ** 0.7, math.sin(t))) for t in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
        rings.append((z, o))
    from .scenes2 import loft
    m = [loft(rings), box([-l / 2 * 0.95, -0.5, h - 0.45], [l / 2 * 0.95, 0.5, h + 0.1])]
    m.append(along_y(stroke([(-1.3, h), (-1.0, h + 0.95), (1.0, h + 0.95), (1.3, h)], 0.5), -0.28, 0.28))
    m += [box([x - 0.3, -w / 2 * 1.05, 0], [x + 0.3, w / 2 * 1.05, 1.3]) for x in (-1.5, 1.5)]
    return union(m)


def _put_on(m, x, y, z, rz=0.0):
    """Set a bag down at z, sunk 0.2 mm into the bands and slats of what is under it, so no pocket is sealed between."""
    return m.rotate([0, 0, rz]).translate([x, y, z - (0.2 if z > 0 else 0.0)])


@solid
def luggage_a():
    """A pile by the wall: two steamer trunks, a dome-top trunk across them, a suitcase and a hatbox."""
    return union([_put_on(_trunk(10.6, 5.8), 0, 0, 0, 4), _put_on(_trunk(9.4, 5.6), 1.2, 5.75, 0, -3),
                  _put_on(_dome(8.4, 5.0, 6.25), -0.6, 1.2, LUG_Z, 88), _put_on(_suitcase(6.0, 3.9, 1.9), 3.6, 4.6, LUG_Z, 80), _put_on(_hatbox(1.8, 2.2), 3.7, 4.4, LUG_Z + 1.9, 0)])


@solid
def luggage_b():
    """A family's trunks: one long steamer trunk, two suitcases stood beside it, more cases and a carpet bag on top."""
    return union([_put_on(_trunk(11.0, 6.2), 0, 0, 0, 0), _put_on(_suitcase(6.6, LUG_Z, 2.1, True), -1.6, -3.35, 0, 3), _put_on(_suitcase(5.6, LUG_Z - 0.4, 1.9, True), 6.4, -0.6, 0, 88),
                  _put_on(_suitcase(7.0, 4.6, 2.1), -1.7, 0.3, LUG_Z, 6), _put_on(_suitcase(6.0, 4.0, 1.9), -1.4, 0.2, LUG_Z + 2.1, -14), _put_on(_carpetbag(4.6, 2.5, 2.7), 3.75, 0.2, LUG_Z, 78)])


@solid
def luggage_c():
    """The milliner's traveller: two sample trunks and a leaning tower of hatboxes, a dome-top trunk alongside."""
    return union([_put_on(_trunk(8.2, 5.6), -3.0, 0, 0, -5), _put_on(_trunk(7.4, 6.0), 3.9, 0.9, 0, 84),
                  _put_on(_hatbox(2.35, 2.5), -4.4, 0.2, LUG_Z, 10), _put_on(_hatbox(2.0, 2.3), -4.2, 0.35, LUG_Z + 2.45, 50), _put_on(_hatbox(1.6, 2.0), -4.45, 0.1, LUG_Z + 4.7, 25),
                  _put_on(_hatbox(1.7, 2.1), -0.7, -0.4, LUG_Z, 70), _put_on(_dome(6.6, 4.4, 5.4), 3.9, 0.9, LUG_Z, 84)])


@solid
def load_trunks():
    """Trunks for the baggage wagon, one flat-bottomed heap between its racks."""
    return union([_put_on(_trunk(10.0, 5.6), -12.4, 0, 0, 90), _put_on(_trunk(9.6, 5.8), -6.45, 0.15, 0, 88), _put_on(_suitcase(6.6, LUG_Z - 0.2, 2.0, True), -2.4, -1.4, 0, 90),
                  _put_on(_dome(9.4, 5.2, 6.6), -11.6, 0.0, LUG_Z, 94), _put_on(_trunk(8.6, 5.2, 3.2), -5.2, 0.5, LUG_Z, 82), _put_on(_suitcase(5.6, 3.8, 1.8), -5.1, 1.4, LUG_Z + 3.2, 70),
                  _put_on(_hatbox(1.5, 1.9), -5.0, -2.6, LUG_Z + 3.2, 0)])


def _sack(l=8.0, w=4.2, h=2.7, seed=1):
    """A full mail sack lying down along x: slumped on the ground, its neck drawn in and tied, the hem flaring out."""
    rng = np.random.default_rng(seed)
    prof = [(-0.5, 0.42), (-0.46, 0.7), (-0.36, 0.92), (-0.15, 1.0), (0.1, 0.97), (0.22, 0.84), (0.31, 0.5), (0.365, 0.3), (0.44, 0.5), (0.52, 0.62)]
    xs = np.linspace(-0.5, 0.52, 26)
    k = [np.interp(x, [p[0] for p in prof], [p[1] for p in prof]) for x in xs]
    secs, n = [], 44
    ph = rng.uniform(0, 6.28, 4)
    for x, q in zip(xs, k):
        ww, hh = w / 2 * q, h * (0.35 + 0.65 * q)
        pts = []
        for t in np.linspace(0, 2 * math.pi, n, endpoint=False):
            lump = 1 + 0.05 * math.sin(3 * t + ph[0] + 7 * x) + 0.04 * math.sin(5 * t + ph[1] - 9 * x) + (0.05 * math.sin(9 * t) if x > 0.26 else 0)
            c, s_ = math.cos(t), math.sin(t)
            y = ww * lump * math.copysign(abs(c) ** 0.8, c)
            z = hh * (0.42 + (0.58 * lump * abs(s_) ** 0.8 if s_ > 0 else -0.42 * min(1.0, 1.6 * abs(s_))))
            pts.append((y, max(z, 0.0)))
        secs.append((x * l, pts))
    V = [(x, y, z) for x, p in secs for y, z in p]
    T = []
    for a in range(len(secs) - 1):
        for i in range(n):
            j = (i + 1) % n
            A, B = a * n, (a + 1) * n
            T += [(A + i, A + j, B + j), (A + i, B + j, B + i)]
    from manifold3d import Mesh
    for a, up in ((0, False), (len(secs) - 1, True)):
        c = np.mean(np.array([V[a * n + i] for i in range(n)]), 0)
        V.append(tuple(c))
        o = len(V) - 1
        T += [(a * n + i, a * n + (i + 1) % n, o) if up else (a * n + (i + 1) % n, a * n + i, o) for i in range(n)]
    m = M(Mesh(np.array(V, np.float32), np.array(T, np.uint32)))
    assert m.volume() > 0
    xn = 0.365 * l                                                                # the cord round its neck, and a strap down its back
    cord = M.sphere(1.0, 20).scale([0.36, w / 2 * 0.42, h * 0.36]).translate([xn, 0, h * 0.25])
    return union([m, cord ^ box([-50, -50, 0], [50, 50, 50])])


@solid
def load_sacks():
    """Mail sacks heaped between the wagon's racks."""
    g = [(3.0, -1.7, 0, -88, 1, 1.0), (7.3, -1.8, 0, -94, 2, 1.0), (11.8, -1.7, 0, -85, 3, 1.0), (3.4, 2.0, 0, 92, 4, 0.96), (7.8, 1.9, 0, 84, 5, 0.98), (12.2, 2.0, 0, 93, 6, 0.96),
         (5.2, -0.9, 1.9, -70, 7, 1.0), (9.9, -0.6, 1.9, -104, 8, 1.0), (7.6, 0.9, 1.9, 86, 9, 0.95), (7.4, 0.2, 3.7, -24, 10, 0.95)]
    m = union([_sack(7.0 * f, 4.5, 2.7, sd).rotate([0, 0, a]).translate([x, y, z]) for x, y, z, a, sd, f in g] + [ext_z(rrect(2.4, -2.6, 13.0, 2.8, 0.8), 0.0, 2.0), ext_z(rrect(5.4, -1.5, 10.0, 1.8, 0.8), 1.9, 3.8)])
    return m ^ box([0.6, -5.3, 0], [16.0, 5.3, 30])


def _can(lid=True):
    """A ten gallon milk can: hoops at the foot and shoulder, sloping breast, neck, two ears, the mushroom lid."""
    p = [(0, 0), (1.95, 0), (1.95, 0.5), (1.8, 0.62), (1.8, 4.2), (1.92, 4.32), (1.92, 4.62), (1.8, 4.74), (1.12, 5.5), (1.02, 5.7), (1.02, 6.2)]
    p += [(1.4, 6.55), (1.45, 6.7), (1.4, 6.95), (0.85, 7.15), (0.5, 7.2), (0.5, 7.4), (0, 7.4)] if lid else [(1.3, 6.5), (1.34, 6.65), (1.2, 6.75), (0.95, 6.7), (0.85, 5.6), (0, 5.4)]
    m = [rev_z(p, 48)]
    for a in (0, 180):                                                           # ears
        ear = cs_union([stroke([(1.2, 5.25), (1.75, 5.85), (1.55, 6.2), (0.95, 6.15)], 0.42)])
        m.append(along_y(ear, -0.35, 0.35).rotate([0, 0, a]))
    return union(m)


def _cans(at, tag=True):
    m = [_can(lid).rotate([0, 0, a]).translate([x, y, 0]) for x, y, a, lid in at]
    return union(m)


CAN_D = 3.78                 # cans stand touching: each group is one solid


@solid
def cans_five():
    """Five milk cans standing together."""
    d, h = CAN_D, CAN_D * math.sqrt(3) / 2
    return _cans([(-d, 0, 20, True), (0, 0, 75, True), (d, 0, -30, True), (-d / 2, h, 50, True), (d / 2, h, 110, True)])


@solid
def cans_four():
    """Four milk cans, one with its lid off, on the boards beside it."""
    d, h = CAN_D, CAN_D * math.sqrt(3) / 2
    lid = rev_z([(0, 0), (1.4, 0), (1.45, 0.2), (1.38, 0.42), (0.85, 0.62), (0.5, 0.66), (0.5, 0.86), (0, 0.86)], 32)
    return union([_cans([(0, 0, 20, True), (d, 0, -30, False), (d / 2, h, 60, True), (-d / 2, h, 110, True)]), lid.translate([d + 3.0, -1.1, 0])])


@solid
def cans_seven():
    """Seven milk cans in a ring round the middle one, waiting for the morning milk train."""
    return _cans([(0, 0, 15, True)] + [(*polar(CAN_D, 60 * k + 10), (10, 80, 40, 100, 130, 20)[k], True) for k in range(6)])


CRANE_PLAT = 6.4             # the crane's timber platform, up its steps
CRANE_SOCK = 3.0             # how deep the mast's foot stands in it


@solid
def mail_crane():
    """A mail crane, lying on its back: the laddered iron mast, the two arms with their braces, the counterweight on the
    upper arm's tail, and a catcher pouch strapped in at the waist between them."""
    t = 1.0
    ya, yb, H = 19.6, 31.4, 32.6                                                 # lower and upper arms, the top of the mast
    xp = 8.8                                                                     # the pouch hangs here
    c = [R(s * 1.75 - 0.6, 0, s * 1.75 + 0.6, H) for s in (-1, 1)]
    c += [R(-1.8, y, 1.8, y + 0.7) for y in np.arange(4.4, H - 2.4, 2.35)]
    c += [R(-2.35, 0, 2.35, 2.9), circle((0, H), 1.9, 40) ^ above(H - 0.8), circle((0, H + 1.9), 0.75, 20)]
    for y in (ya, yb):
        c += [poly([(-1.8, y - 0.8), (4.0, y - 0.8), (xp + 1.6, y - 0.5), (xp + 1.6, y + 0.5), (4.0, y + 0.8), (-1.8, y + 0.8)]), circle((xp + 1.7, y), 0.8, 24)]
        c.append(stroke([(1.6, y - 5.6), (3.0, y - 5.0), (4.6, y - 3.2), (5.6, y - 0.4)], 0.9, 0.8))
    c += [poly([(-1.6, yb - 0.75), (-1.6, yb + 0.75), (-5.4, yb - 0.4), (-5.4, yb - 1.4)]), circle((-6.0, yb - 1.1), 1.35, 36)]
    c += [stroke([(-1.7, ya + 0.4), (-3.2, ya - 0.6), (-3.6, ya - 2.4)], 0.8, 0.7), circle((-3.6, ya - 2.8), 0.75, 20)]      # the lower arm's drop catch
    strap = R(xp - 0.65, ya - 0.2, xp + 0.65, yb + 0.2)                          # behind the pouch
    m = [ext_z(cs_union(c + [strap]), 0, t), ext_z(strap, 0, CRANE_Z)]
    for y in (ya, yb):                                                           # pivot plates and pins
        m.append(ext_z(cs_union([circle((s * 1.75, y), 0.95, 6) for s in (-1, 1)]), 0, CRANE_Z))
    m += [ext_z(circle(p, 0.5, 6), 0, CRANE_Z) for p in ((-6.0, yb - 1.1), (5.5, ya - 0.5), (5.5, yb - 0.5), (1.65, ya - 5.6), (1.65, yb - 5.6), (0, H + 0.3))]
    ys = np.linspace(ya + 0.9, yb - 0.9, 36)                                     # the pouch: full at both ends, drawn in at the middle, in pleats
    lobe = lambda u: float(np.interp(u, *zip(*smooth([(0.0, 1.15), (0.06, 1.75), (0.16, 2.15), (0.3, 2.2), (0.41, 1.75), (0.5, 1.2), (0.59, 1.75), (0.7, 2.25), (0.84, 2.2), (0.94, 1.8), (1.0, 1.15)], 5))))
    for y, y1 in zip(ys, ys[1:]):
        sec = []
        for yy in (y, y1):
            u = (yy - ys[0]) / (ys[-1] - ys[0])
            w = lobe(u)
            z0, h, d = CRANE_Z - 0.01, 0.5 + w * 0.86, w - 0.6
            o = [(0.6, z0), (w, z0 + d), (w * 1.0, z0 + d + h * 0.25), (w * 0.86, z0 + d + h * 0.6), (w * 0.58, z0 + d + h * 0.85), (w * 0.22, z0 + d + h * 0.94)]
            sec += [(xp + q * x, yy, z) for q in (-1, 1) for x, z in o]
        m.append(M.hull_points(sec))
    for q in (-1, 1):                                                            # gathers either side of the waist strap
        for a in (-50, -17, 17, 50):
            pts = []
            for u in (0.06, 0.1, 0.15, 0.2, 0.26):
                w = lobe(0.5 + q * u)
                pts.append((xp + w * 0.9 * math.sin(math.radians(a)), (ya + yb) / 2 + q * u * (ys[-1] - ys[0]), CRANE_Z + w - 0.6 + (0.5 + w * 0.86) * 0.87 * math.cos(math.radians(a)) ** 0.8, 0.27 - 0.5 * (u - 0.06)))
            m.append(chain(pts, 10))
    ym = (ya + yb) / 2
    m.append(M.hull_points([(xp + s * a, ym + d, z) for s in (-1, 1) for d in (-0.4, 0.4) for a, z in ((0.6, CRANE_Z - 0.01), (1.55, CRANE_Z + 0.9), (1.5, CRANE_Z + 1.75), (0.75, CRANE_Z + 2.4))]))      # the strap round its waist
    for y, s in ((ys[0], -1), (ys[-1], 1)):                                      # the ends made fast to the arms
        m.append(M.hull_points([(xp + sx * a, y + s * q, z) for sx in (-1, 1) for q in (-0.2, 1.15) for a, z in ((0.55, CRANE_Z - 0.01), (0.95, CRANE_Z + 0.4), (0.8, CRANE_Z + 1.3))]))
    return union(m)


@solid
def crane_platform():
    """The mail crane's timber platform: planked top, post and plank sides, three steps up, and the socket for the mast."""
    H, X, Y = CRANE_PLAT, 7.6, 6.2
    ring = box([-X, -Y, 0], [X, Y, H]) - box([-X + 0.85, -Y + 0.85, -1], [X - 0.85, Y - 0.85, H + 1])
    m = [box([-X + 0.4, -Y + 0.4, 0], [X - 0.4, Y - 0.4, H - 0.6]) - union([ring ^ box([-99, -99, z - 0.13], [99, 99, z + 0.13]) for z in (1.1, 2.6, 4.1)])]
    m += [box([x - 0.65, *sorted((q * (Y - 1), q * (Y - 0.05)))[:1], 0], [x + 0.65, *sorted((q * (Y - 1), q * (Y - 0.05)))[1:], H - 0.6]) for x in (-X + 0.7, 0.0, X - 0.7) for q in (-1, 1)]          # posts, the boards between
    m += [box([*sorted((q * (X - 1), q * (X - 0.05)))[:1], y - 0.65, 0], [*sorted((q * (X - 1), q * (X - 0.05)))[1:], y + 0.65, H - 0.6]) for y in (-Y + 0.7, 0.0, Y - 0.7) for q in (-1, 1)]
    m.append(box([-X, -Y, H - 0.8], [X, Y, H]) - planks(-X, X, -Y, Y, H, 7, "y", seed=5))
    for j in range(3):                                                           # steps
        z = H * (3 - j) / 4
        y0 = -Y - 2.5 * (j + 1)
        m.append(box([-4.3, y0, 0], [4.3, -Y + 0.1, z]) - grain(-4.2, 4.2, y0 + 0.2, y0 + 2.4, z, 7 + j, n=5))
        m.append(box([-4.55, y0 - 0.3, z - 0.55], [4.55, y0 + 0.1, z]))
    m += [box([s * 4.5 - 0.3, -Y - 7.6, 0], [s * 4.5 + 0.3, -Y + 0.1, 0.9]) for s in (-1, 1)]
    m.append(box([-3.6, -1.5, H - 0.05], [3.6, 1.5, H + 1.0]))                   # the cleats round its foot
    m += [bolt_z(x, y, H + 1.0, 0.26, 0.25) for x in (-2.9, 2.9) for y in (-1.05, 1.05)]
    return union(m) - box([-2.5, -0.62, H + 0.9 - CRANE_SOCK], [2.5, 0.62, H + 5])


SCALE_W = 7.4


@solid
def freight_scale():
    """A platform freight scale on its four iron wheels: the timbered base with corner castings, the ribbed platform, the
    panelled pillar with its shelf of loose weights, the notched beam and its poise on top."""
    X, Y, h = SCALE_W / 2, 5.0, 2.6
    m = [box([-X, -Y, 0.0], [X, Y, h - 0.5])]
    m += [box([-X - 0.2, -Y - 0.2, 0.55], [X + 0.2, Y + 0.2, 1.0]), box([-X - 0.25, -Y - 0.25, h - 0.95], [X + 0.25, Y + 0.25, h - 0.4])]
    for sx in (-1, 1):
        for sy in (-1, 1):                                                       # wheels and corner castings
            m.append(blocked(*sorted((sx * (X - 0.1), sx * (X + 0.95))), 1.0, sy * (Y - 1.3), 1.0, 0.0, 0.7))
            m.append(boss_x(sx * (X + 0.95), sy * (Y - 1.3), 1.0, 0.36, sx * 0.25, 12))
            m.append(box([sx * X - 0.55, sy * Y - 0.55, 0.0], [sx * X + 0.55, sy * Y + 0.55, h - 0.35]) ^ box([-X - 0.38, -Y - 0.38, 0], [X + 0.38, Y + 0.38, 9]))
    py1 = 2.6                                                                    # platform from the front to the pillar
    m += [box([-X + 0.35, -Y + 0.35, h - 0.6], [X - 0.35, py1, h + 0.1]), box([-X + 0.6, -Y + 0.6, h - 0.1], [X - 0.6, py1 - 0.25, h + 0.4])]
    cut = [box([x - 0.12, -Y + 1.0, h + 0.15], [x + 0.12, py1 - 0.65, h + 1]) for x in np.arange(-X + 1.35, X - 1.0, 0.72)]
    Hc, yc = 15.6, 3.7                                                           # pillar
    m.append(M.hull(union([box([-1.7, yc - 1.0, h - 0.6], [1.7, yc + 1.0, h - 0.5]), box([-1.15, yc - 0.75, Hc - 0.1], [1.15, yc + 0.75, Hc])])))
    m += [sq([(0, 0), (1, 0), (1, 1.0), (0.72, 1.5), (0, 1.5)]).scale([2.05, 1.25, 1.0]).translate([0, yc, h - 0.55]), box([-1.5, yc - 1.1, Hc - 1.7], [1.5, yc + 1.05, Hc - 1.2])]
    pan = lambda a, b, z0, z1: M.hull(union([box([-a, yc - 3, z0], [a, yc - 0.65, z0 + 0.05]), box([-b, yc - 3, z1], [b, yc - 0.55, z1 + 0.05])]))
    cut.append(pan(1.0, 0.78, 4.8, 7.9) - pan(0.68, 0.48, 5.15, 7.5).translate([0, 0.4, 0]) - pan(0.68, 0.48, 5.15, 7.5))
    m.append(M.hull(union([box([-1.3, yc - 2.6, 10.6], [1.3, yc - 0.6, 11.05]), box([-1.3, yc - 0.7, 8.7], [1.3, yc - 0.6, 8.75])])))                       # the weights' shelf
    m += [M.cylinder(0.45, 0.5, 0.5, 20).translate([x, yc - 1.75, 11.0 + 0.43 * k]) for x, n in ((-0.72, 3), (0.62, 2)) for k in range(n)]
    be = cs_union([R(-1.2, Hc - 0.1, 1.2, Hc + 0.5), poly([(-1.2, Hc - 1.0), (1.2, Hc - 1.0), (4.6, Hc + 2.4), (4.6, Hc + 3.0), (-3.4, Hc + 3.0), (-3.4, Hc + 1.2)])])
    hole = cs_union([poly([(0.5, Hc + 0.5), (2.2, Hc + 2.0), (0.2, Hc + 2.0)]), poly([(-0.6, Hc + 0.5), (-0.4, Hc + 2.0), (-2.0, Hc + 2.0)])])
    m += [along_y(be - hole, yc - 0.45, yc + 0.45), box([-3.9, yc - 0.65, Hc + 2.6], [5.0, yc + 0.65, Hc + 3.3])]        # the bracket under the beam
    cut += [box([x - 0.1, yc - 1, Hc + 3.05], [x + 0.1, yc + 1, Hc + 4]) for x in np.arange(-0.2, 4.6, 0.55)]
    m += [box([-1.9, yc - 0.9, Hc + 2.2], [-0.9, yc + 0.9, Hc + 4.1]), M.cylinder(0.75, 0.45, 0.3, 14).translate([-1.4, yc, Hc + 4.05])]                    # poise
    return union(m) - union(cut)


SETTEE_L = 17.6              # a five foot waiting bench


def lay(m):
    """A bench that prints standing on its end, laid down to use: along x, its front to -y, on z = 0."""
    return m.transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], float))


@solid
def waiting_bench():
    """A curved waiting bench of oak slats on cast ends with scrolled arms, printed standing on one end."""
    L = SETTEE_L
    p = np.array(smooth([(-6.35, 4.35), (-5.7, 4.95), (-3.8, 4.95), (-1.6, 4.5), (-0.1, 4.75), (0.75, 6.0), (1.2, 7.8), (1.85, 9.6), (2.75, 10.9), (3.6, 11.1)], 10))
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = lambda s: np.array([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])])
    slats, n = [], 13
    for k in range(n):                                                           # slats, laid on the curve
        s = 0.45 + (d[-1] - 0.9) * k / (n - 1)
        a, b = at(s - 0.42), at(s + 0.42)
        t = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-t[1], t[0]])
        slats.append(poly([tuple(v) for v in (a + nrm * 0.62, b + nrm * 0.62, b - nrm * 0.12, a - nrm * 0.12)]).offset(0.04, JoinType.Round))
    rib = stroke([tuple(v) for v in p[::2]], 0.95)
    m = [ext_z(cs_union(slats), 0.0, L)]
    knee = cs_union([stroke([(-5.2, 4.7), (-5.0, 3.2), (-5.5, 1.6), (-6.3, 0.55)], 1.2, 1.1), stroke([(0.3, 5.2), (0.9, 3.4), (1.9, 1.7), (3.0, 0.55)], 1.2, 1.1), R(-6.9, 0, -5.6, 0.75), R(2.4, 0, 3.6, 0.75)]) ^ above(0.0)
    legs = cs_union([knee, stroke([(-5.1, 2.7), (-2.2, 3.55), (1.2, 2.7)], 0.85), volute(-3.9, 3.7, 0.75, 1.1, 90, 1, 0.42), volute(-0.6, 3.7, 0.75, 1.1, 90, -1, 0.42)]) ^ above(0.0)
    post = stroke([(-5.3, 5.0), (-5.0, 6.2), (-5.4, 7.3)], 0.85)
    arm = cs_union([post, stroke([(-5.9, 7.35), (-4.2, 7.7), (-1.8, 7.6), (1.2, 8.0)], 0.95), circle((-5.85, 7.15), 0.8, 24), volute(-3.0, 6.2, 0.95, 1.25, 90, 1, 0.45), stroke([(-3.0, 5.2), (-3.0, 4.9)], 0.5), stroke([(-3.0, 7.1), (-3.0, 7.6)], 0.5)])
    w = 1.1
    for z0, s in ((0.0, -1), (L - w, 1)):                                        # the ends: legs and arms braced to the seat at 45 degrees
        m.append(ext_z(cs_union([rib, legs, arm]), z0, z0 + w))
        zb = z0 if s > 0 else z0 + w                                             # the inner face of this end
        for cs, y0, q, k in ((knee, 4.4, -1, 5.2), (post, 5.2, 1, 2.6)):
            wedge = M.hull_points([(x, y, z) for x in (-20, 20) for y, z in ((y0 - q * 0.6, zb + s * 0.01), (y0 + q * k, zb + s * 0.01), (y0 - q * 0.6, zb - s * k))])
            m.append(ext_z(cs, *sorted((zb + s * 0.01, zb - s * k))) ^ wedge)
    m.append(ext_z(rib, L / 2 - 0.5, L / 2 + 0.5))
    return union(m)


@solid
def hand_truck():
    """A freight-house hand truck lying on its back: ash rails with turned-out grips, curved cross slats, iron straps, the
    nose iron, and its two wheels on their axle."""
    m, rails, H = [], [], 17.6
    for s in (-1, 1):
        pts = smooth([(s * 1.95, 0.2), (s * 2.05, 5.0), (s * 2.25, 10.5), (s * 2.35, 13.4), (s * 2.75, 15.6), (s * 3.0, H)], 5)
        rails.append(stroke(pts, 1.15, 0.95))
        m.append(ext_z(stroke(pts[-9:], 1.15, 1.15), 0.0, 1.35))                 # grips
    m.append(ext_z(cs_union(rails), 0.0, 1.15))
    m.append(ext_z(cs_union([stroke([(-2.0, y), (0, y + 0.35), (2.0, y)], 0.85) for y in (3.7, 6.6, 9.5, 12.4)]), 0.0, 0.9))
    m.append(ext_z(stroke([(0, 0.4), (0, 12.6)], 0.75), 0.0, 0.7))
    m += [box([s * 2.15 - 0.72, y - 0.35, 0.0], [s * 2.15 + 0.72, y + 0.35, 1.35]) for y in (3.75, 12.4) for s in (-1, 1)]
    m += [bolt_z(s * 2.15, y, 1.35, 0.22, 0.2) for y in (3.75, 12.4) for s in (-1, 1)]
    m.append(M.hull(union([box([-2.75, 0.0, 0.0], [2.75, 0.95, 1.4]), box([-2.3, 0.0, 3.6], [2.3, 0.55, 3.7])])))            # nose iron
    m += [box([-1.95, 0.5, 0.0], [-1.25, 2.0, 1.2]), box([1.25, 0.5, 0.0], [1.95, 2.0, 1.2])]
    yw, r = 2.2, 1.55
    m.append(blocked(-4.1, 4.1, 0.5, yw, 0.95, 0.0, 1.0))
    for s in (-1, 1):
        w = along_x(cs_union([circle((yw, 1.35), r, 48), R(yw - 1.2, 0, yw + 1.2, 1.3)]) ^ above(0.0), *sorted((s * 2.95, s * 3.95)))
        w = w - along_x(cs_union([poly([polar(1.05, a, (yw, 1.35)) for a in np.linspace(90 * k + 14, 90 * k + 76, 6)] + [polar(0.6, 90 * k + 45, (yw, 1.35))]) for k in range(4)]), *sorted((s * 3.7, s * 4.5)))
        m.append(w)
    return union(m)


def _hen():
    """A hen sitting in her crate, facing +x."""
    return union([M.hull(union([M.sphere(1.0, 16).scale([1.45, 0.95, 0.95]).translate([0, 0, 0.85]), M.cylinder(0.1, 1.0, 1.0, 16)])), chain([(1.0, 0, 1.2, 0.55), (1.55, 0, 2.05, 0.4), (1.85, 0, 2.35, 0.36)], 12),
                  M.hull(M.sphere(0.2, 8).translate([2.1, 0, 2.3]) + M.sphere(0.08, 6).translate([2.45, 0, 2.2])), chain([(1.6, 0, 2.75, 0.18), (1.95, 0, 2.72, 0.16)], 8), chain([(-1.1, 0, 1.2, 0.5), (-1.9, 0, 2.0, 0.28)], 10)]) ^ box([-9, -9, 0], [9, 9, 9])


def _coop(l=10.6, w=7.0, h=3.9, seed=1, hatch=False):
    """A slatted poultry crate: boarded floor, dowelled sides, a slatted top with its sliding hatch, hens inside."""
    m = [box([-l / 2, -w / 2, 0], [l / 2, w / 2, 0.7])]
    for x in (-l / 2 + 0.55, 0.0, l / 2 - 0.55):
        for y in (-w / 2 + 0.5, w / 2 - 0.5):
            m.append(box([x - 0.55, y - 0.5, 0], [x + 0.55, y + 0.5, h]))
    m.append(ext_z(R(-l / 2, -w / 2, l / 2, w / 2) - R(-l / 2 + 0.9, -w / 2 + 0.8, l / 2 - 0.9, w / 2 - 0.8) + R(-0.45, -w / 2, 0.45, w / 2), h - 0.7, h))
    for y in (-w / 2 + 0.4, w / 2 - 0.4):                                        # dowels
        m += [box([x - 0.27, y - 0.27, 0.6], [x + 0.27, y + 0.27, h - 0.6]) for x in np.arange(-l / 2 + 1.4, l / 2 - 1.0, 0.96) if abs(x) > 0.6]
    for x in (-l / 2 + 0.45, l / 2 - 0.45):
        m += [box([x - 0.27, y - 0.27, 0.6], [x + 0.27, y + 0.27, h - 0.6]) for y in np.arange(-w / 2 + 1.35, w / 2 - 0.9, 0.96)]
    for y in np.arange(-w / 2 + 1.25, w / 2 - 1.0, 0.93):                        # top slats
        m.append(box([-l / 2 + 0.2, y - 0.32, h - 0.45], [0.3 if hatch and -1.7 < y < 1.5 else l / 2 - 0.2, y + 0.32, h + 0.1]))
    if hatch:                                                                    # the hatch slid back over the slats
        m.append(box([-3.6, -1.9, h - 0.05], [0.6, 1.9, h + 0.55]) - union([box([-4, yy - 0.09, h + 0.35], [1, yy + 0.09, h + 1]) for yy in (-0.65, 0.65)]))
        m.append(box([-2.6, -1.9, h + 0.5], [-1.9, 1.9, h + 0.9]))
    rng = np.random.default_rng(seed)
    for x, y, a in ((-3.0, -1.4, 205), (-2.4, 1.5, 100), (2.2, -1.5, -40), (3.0, 1.4, 60)):
        m.append(_hen().scale([1, 1, 0.95]).rotate([0, 0, a + rng.uniform(-15, 15)]).translate([x, y, 0.65]) ^ box([-l / 2 + 0.3, -w / 2 + 0.3, 0.5], [l / 2 - 0.3, w / 2 - 0.3, h - 0.2]))
    if hatch:                                                                    # and one that has found the way out
        m += [_hen().rotate([0, 0, -35]).translate([2.4, 0.1, h - 1.3]), rev_z([(0, 0.6), (1.4, 0.6), (1.0, h - 1.0), (0, h - 1.0)], 20).translate([2.4, 0.1, 0])]
    return union(m)


@solid
def crates_pair():
    """Two poultry crates stacked, hens inside, one putting her head out of the hatch."""
    return union([_coop(seed=3), _coop(seed=4, hatch=True).rotate([0, 0, 3.5]).translate([0.1, 0.05, 3.9])])


@solid
def crates_three():
    """Three poultry crates, two side by side and one laid across them."""
    return union([_coop(seed=5).translate([0, -3.46, 0]), _coop(seed=6).rotate([0, 0, 180]).translate([0.7, 3.46, 0]), _coop(seed=7).rotate([0, 0, 90]).translate([-1.0, 0.0, 3.9])])


@solid
def fire_buckets():
    """A bench of four red fire buckets under their FIRE board, printed on its back; the board white, the rest red."""
    W, H, z0 = 10.4, 12.6, FIRE_Z
    top = poly([(-W, 0.0), (W, 0.0), (W, H - 1.6), (W - 0.9, H - 0.5), (4.6, H - 0.5), (4.0, H + 0.6), (-4.0, H + 0.6), (-4.6, H - 0.5), (-W + 0.9, H - 0.5), (-W, H - 1.6)])
    arch = poly([(-W + 1.5, -0.1), (W - 1.5, -0.1), (W - 1.5, 1.5), (W - 2.6, 2.6), (-W + 2.6, 2.6), (-W + 1.5, 1.5)])
    m = [ext_z(top - arch, 0, z0)]
    face = [ext_z(top - top.offset(-0.45, JoinType.Miter) - R(-20, -1, 20, 3.0), z0 - 0.02, z0 + 0.4), ext_z(text_cs("FIRE", 2.2, "grotesque", 0.04, 0.35).translate((0, H - 2.9)), z0 - 0.02, z0 + 0.4)]
    d = 5.0                                                                      # the bench standing out: shelf, ends, stretcher
    m += [box([-W, 2.9, 0], [W, 3.9, d]), box([-W, 1.7, 0], [W, 2.9, z0 + 0.6])]
    e = poly([(0.0, 0.0), (3.2, 0.0), (3.2, d), (0.0, d), (0.0, d - 1.4), (1.2, d - 2.4), (1.2, 2.2), (0.0, 1.4)])                    # an end, (up, out)
    m += [M.extrude(e, 1.1).transform(np.array([[0, 0, 1, s * (W - 0.55) - 0.55], [1, 0, 0, 0], [0, 1, 0, 0]], float)) for s in (-1, 1)]
    y0, L = 3.85, 3.5
    for k in range(4):                                                           # the buckets, each with its bail, brim full of sand
        x, zc = (k - 1.5) * 4.75, z0 + 2.05
        cone = M.hull(union([cyl_y(y0, y0 + 0.05, x, zc, 1.42, 40), cyl_y(y0 + L - 0.05, y0 + L, x, zc, 1.95, 40)]))
        foot = M.hull(union([box([x - 0.7, y0, z0 - 0.02], [x + 0.7, y0 + L, z0]), M.hull_points([(x + s * q, y, zc - q) for s in (-1, 1) for y, q in ((y0, 1.42 / S2), (y0 + L, 1.95 / S2))] + [(x, y0, zc), (x, y0 + L, zc)])]))
        b = [cone, foot, cyl_y(y0 + L - 0.45, y0 + L, x, zc, 2.1, 40), cyl_y(y0 + 1.6, y0 + 1.9, x, zc, 1.83, 40)]
        bail = ext_z(stroke([(x - 1.85, y0 + L - 0.3), (x - 1.5, y0 + L + 1.0), (x, y0 + L + 1.55), (x + 1.5, y0 + L + 1.0), (x + 1.85, y0 + L - 0.3)], 0.5), z0 - 0.02, z0 + 0.6)
        m.append(union(b) - cyl_y(y0 + L - 0.55, y0 + L + 1, x, zc, 1.6, 32) + bail)
    return union(m + face)


def _bridge_track(s, y, x0, x1):
    """Stand-in track along x at y: ballast, ties, rails."""
    F._put(s, "ballast", F.ballast(x0, x1).translate([0, y, 0]))
    for k, v in F.track(x0 + 1.5, x1 - 1.0).items():
        for m in v:
            F._put(s, k, m.translate([0, y, 0]))


def _wagon(s, x, y, z, rz=0.0, load=True):
    """A baggage wagon put together, its wheels on z."""
    turn = lambda px, py: (x + px * math.cos(math.radians(rz)) - py * math.sin(math.radians(rz)), y + px * math.sin(math.radians(rz)) + py * math.cos(math.radians(rz)))
    show_at(s, wagon_gear(), "Red", None, x, y, z + WAG_Z, rz, tilt=180)
    show_at(s, wagon_body(), "Mistletoe Green", None, x, y, z + WAG_Z - WAG_SEAT, rz)
    if load:
        zt = z + WAG_Z - WAG_SEAT + WAG_T
        show_at(s, load_trunks(), "Cocoa Brown", (LUG_Z, "Caramel"), x, y, zt, rz)
        show_at(s, load_sacks(), "Bone White", None, x, y, zt, rz)


def scene_depot():
    """Train time: the wagons, the luggage and the milk set out on a planked platform beside the track."""
    s = {}
    x0, x1, y0, y1, P = -78.0, 68.0, -9.0, 47.0, 3.2
    _bridge_track(s, -30.5, -90.0, 92.0)
    top = box([x0, y0, P - 1.4], [x1, y1, P]) - planks(x0, x1, y0, y1, P, 42, "y", gap=0.22, seed=11, nails=False)
    F._put(s, "platform", top)
    F._put(s, "platform_edge", box([x0 + 0.6, y0 + 0.6, 0.0], [x1 - 0.6, y1 - 0.6, P - 1.35]))
    F._put(s, "cinders", box([-90, -51.5, -0.6], [92, 50, 0.02]))
    bench = lay(waiting_bench())
    show_at(s, bench, "Cocoa Brown", None, -74.0, 1.0, P)
    show_at(s, bench, "Cocoa Brown", None, -52.0, 1.0, P)
    show_at(s, luggage_b(), "Dark Blue", (LUG_Z, "Maroon Red"), -22.0, 1.5, P, -8)
    show_at(s, luggage_a(), "Cocoa Brown", (LUG_Z, "Caramel"), -2.0, -1.5, P, 10)
    show_at(s, luggage_c(), "Dark Blue", (LUG_Z, "Maroon Red"), 18.0, 1.0, P, 6)
    show_at(s, cans_seven(), "Silver", None, 38.0, 1.0, P)
    show_at(s, cans_four(), "Silver", None, 52.0, -2.0, P, 15)
    _wagon(s, -46.0, 27.0, P, 0.0)
    _wagon(s, 0.0, 25.0, P, -7.0, load=False)
    show_at(s, freight_scale(), "Mistletoe Green", None, 25.0, 14.0, P, -12)
    show_at(s, fire_buckets(), "White", (FIRE_Z, "Red"), 39.5, 43.0, P, stand=True)
    show_at(s, crates_three(), "Caramel", None, 57.0, 24.0, P, 4)
    show_at(s, crates_pair(), "Caramel", None, 59.5, 10.0, P, -8)
    t = hand_truck()
    show_at(s, t, "Red", None, 50.0, 22.0, P + 0.3, -20, stand=True, tilt=-12)
    show_at(s, t, "Red", None, -31.0, 41.0, P, 75)
    show_at(s, cans_five(), "Silver", None, -20.0, 40.0, P)
    show_at(s, crane_platform(), "Cocoa Brown", None, 81.0, -1.0, 0.0, 90)
    show_at(s, mail_crane(), "Black", (CRANE_Z, "Bone White"), 80.5, -1.0, CRANE_PLAT + 0.9 - CRANE_SOCK, -90, stand=True)
    return s


STANDINS = {"platform": ["#A08F78", 0.9, 0.0], "platform_edge": ["#6E5F4E", 0.9, 0.0], "cinders": ["#77706A", 0.95, 0.0]}
SCENES = {"depot": scene_depot}
