"""Flatcar loads: the attractions batch (LOADS_ATTRACTIONS.md): the museum. Made for the 0.2 mm nozzle at 0.10 mm
layers, to the rules in hoarch.flatloads3. Generic: no museum's or specimen's name."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import cyl_y
from .flatloads5b import _plank_skid, polar
from .flatloads7 import smooth
from .flatloads8 import chain
from .locoengine import bolt_z, ext_z, rrect
from .storefront import text_cs

S2 = math.sqrt(2.0)


def balls(pts, seg=16, sx=1.0):
    """chain, squashed or stretched along x about each point's own x (sx): a flat strap of bone."""
    if sx == 1.0:
        return chain(pts, seg)
    b = [M.sphere(r, seg).scale([sx, 1, 1]).translate([x, y, z]) for x, y, z, r in pts]
    return union([M.batch_hull([p, q]) for p, q in zip(b, b[1:])])


def loft_x(stations, sec):
    """Hulls between sections sec(station) (each a convex (y, z) section) along x = station[0]."""
    s = [along_x(sec(q), q[0] - 0.005, q[0] + 0.005) for q in stations]
    return union([M.batch_hull([a, b]) for a, b in zip(s, s[1:])])


def _table(rows, n=3):
    """Station rows made finer with a soft curve through every column."""
    p = np.array(rows, float)
    t = np.arange(len(p))
    tt = np.linspace(0, len(p) - 1, (len(p) - 1) * n + 1)
    out = []
    for c in range(p.shape[1]):
        q = smooth(list(zip(t, p[:, c])), n)
        out.append([b for _, b in q])
    return list(zip(*out)) if len(out[0]) == len(tt) else rows


# ================================================================== 1. the museum's Tyrannosaurus
MU_S = 2.0                   # skid boards
MU_Z = 3.2                   # brown skids and bearers below, bone above

# the skull from the occiput (x = 0) to the snout: x, half width, half width on top, tooth line, roof
_SK = _table([(0.0, 3.1, 2.2, 4.1, 9.9), (0.8, 4.35, 2.7, 3.4, 10.6), (1.8, 4.75, 2.85, 3.0, 10.9), (3.5, 4.85, 2.6, 2.9, 10.9), (5.6, 4.3, 2.2, 3.1, 10.9),
              (7.6, 3.35, 1.7, 3.35, 10.3), (10.2, 2.75, 1.3, 3.3, 9.7), (13.0, 2.5, 1.15, 3.45, 9.0), (15.4, 2.2, 0.95, 3.8, 8.0), (16.9, 1.7, 0.7, 4.1, 6.9), (17.6, 1.0, 0.35, 4.5, 5.9)])
# the lower jaw: x, half width, underside, top edge
_JW = _table([(0.5, 3.5, 1.9, 3.8), (1.5, 4.2, 0.9, 3.7), (2.6, 4.2, 0.15, 3.7), (4.4, 3.95, 0.0, 3.6), (7.0, 3.0, 0.0, 3.2), (10.0, 2.4, 0.0, 2.8), (13.0, 2.1, 0.0, 2.75), (15.4, 1.75, 0.15, 3.0), (16.8, 1.1, 0.9, 3.3)])


def _col(tab, c):
    x = [q[0] for q in tab]
    y = [q[c] for q in tab]
    return lambda v: float(np.interp(v, x, y))


def _skull():
    """The skull of a Tyrannosaurus on z = 0, nose to +x, jaws shut: the openings right through it (nostril, the big
    one before the eye, the eye, the two behind it), the tooth rows standing out over the lower jaw."""
    def head(q):
        x, w, wt, zb, zt = q
        d = zt - zb
        half = [(0.9 * w, zb), (w, zb + 0.32 * d), (0.86 * w, zb + 0.78 * d), (wt, zt)]
        return CS([np.array([(y, z) for y, z in half] + [(-y, z) for y, z in half[::-1]])]).offset(-0.2, JoinType.Miter).offset(0.2, JoinType.Round, circular_segments=16).hull()

    def hollow(q):
        x, w, wt, zb, zt = q
        c = max(w - 0.85, 0.3)
        top = zt - 1.0
        e = max(top - c, 4.35)
        return CS([np.array([(c, 4.3), (c, e), (0.12, e + c - 0.12), (-0.12, e + c - 0.12), (-c, e), (-c, 4.3)])]).hull()

    def jaw(q):
        x, w, zb, zt = q
        return CS([np.array([(0.55 * w, zb), (w, zb + 0.9), (w, zt), (-w, zt), (-w, zb + 0.9), (-0.55 * w, zb)])]).hull()

    head_s = loft_x(_SK, head)
    hol = loft_x([q for q in _SK if 1.2 <= q[0] <= 14.2], hollow)
    R = lambda pts, r=0.3: poly(pts).offset(-r, JoinType.Miter).offset(r, JoinType.Round, circular_segments=20)
    ell = lambda c, a, b, t=0.0: circle((0, 0), 1.0, 40).scale((a, b)).rotate(t).translate(c)
    fen = [ell((15.75, 6.75), 0.85, 0.5, 28),
           R([(12.9, 4.95), (9.1, 4.9), (8.65, 6.0), (9.3, 8.15), (10.7, 7.75), (12.2, 6.2)], 0.45),
           ell((13.55, 6.0), 0.36, 0.36),
           CS.hull(cs_union([ell((6.55, 8.75), 0.98, 0.95), ell((6.95, 5.75), 0.34, 0.34)])),
           R([(4.15, 9.35), (1.75, 9.35), (1.75, 8.2), (2.5, 7.1), (1.75, 5.9), (1.75, 4.9), (4.55, 4.9), (4.4, 6.0), (3.55, 7.1), (4.1, 8.2)], 0.4).offset(0.5, JoinType.Round, circular_segments=20).offset(-0.5, JoinType.Round, circular_segments=20)]
    m = head_s - hol - union([along_y(f, -9, 9) for f in fen])
    m -= cyl_y(-9, 9, -0.35, 6.9, 1.35, 40)                                       # the notch at the back
    m -= union([ext_z(ell((2.9, s * 1.5), 1.05, 0.72), 8.0, 13) for s in (-1, 1)])                        # upper temporal openings
    zb, w, wj, zj = _col(_SK, 3), _col(_SK, 1), _col(_JW, 1), _col(_JW, 3)
    low = loft_x(_JW, jaw)
    inner = loft_x([(x, max(wj(x) - 0.62, 0.35), 0.8, zb(x) + 0.9) for x in np.linspace(1.6, 16.6, 14)], lambda q: CS([np.array([(q[1], q[2]), (q[1], q[3]), (-q[1], q[3]), (-q[1], q[2])])]))
    out = [m, low, inner]
    xs = [16.75, 15.95, 15.05, 14.15, 13.25, 12.35, 11.5, 10.7, 9.95, 9.25, 8.6, 8.0]
    Ls = [1.0, 1.25, 1.55, 1.85, 2.0, 1.9, 1.75, 1.55, 1.35, 1.15, 0.95, 0.8]
    for s in (-1, 1):
        for x, L in zip(xs, Ls):                                                 # upper teeth, tips on the lower jaw
            z0 = zb(x) + 0.35
            out.append(chain([(x, s * (0.9 * w(x) - 0.22), z0, 0.37), (x - 0.08, s * (wj(x) + 0.06), z0 - 0.35 - 0.55 * L, 0.27), (x - 0.22, s * (wj(x) - 0.06), z0 - 0.35 - L, 0.1)], 12))
        for x in np.array(xs[:-1]) - 0.42:                                       # lower teeth between them
            out.append(chain([(x, s * (wj(x) - 0.3), zj(x) - 0.3, 0.28), (x, s * (wj(x) - 0.42), zb(x) + 0.15, 0.13)], 10))
        out.append(chain([(8.3, s * 1.45, 9.9, 0.5), (7.3, s * 1.95, 10.3, 0.62), (6.3, s * 2.0, 10.45, 0.6), (5.6, s * 2.1, 10.3, 0.4)], 16))      # horn before the eye
        out.append(chain([(5.5, s * 3.05, 9.4, 0.55), (4.7, s * 3.35, 9.2, 0.6), (3.9, s * 3.5, 8.9, 0.4)], 16))                                         # boss behind it
        out.append(chain([(3.2, s * 3.85, 3.2, 0.5), (1.9, s * 4.0, 3.1, 0.72), (1.0, s * 3.6, 3.4, 0.7)], 16))                                      # the jaw's hinge
        out.append(chain([(17.3, s * 0.45, 4.6, 0.3), (16.85, s * 0.5, 3.2, 0.14)], 10))
        out += [M.sphere(0.2, 8).translate([x, s * wj(x), 1.55]) for x in (15.0, 13.9, 12.8, 11.7)]
    out += [M.sphere(0.34 - 0.012 * k, 12).translate([14.9 - 0.8 * k, 0.16 * (-1) ** k, _col(_SK, 4)(14.9 - 0.8 * k) + 0.02]) for k in range(9)]     # rough nose bones
    out.append(M.batch_hull([M.sphere(0.36, 16).translate([0.42, a * y, z]) for a in (-1, 1) for y, z in ((2.7, 8.5), (3.0, 9.7), (2.3, 10.7), (1.0, 11.2))]))             # crest at the back
    out.append(chain([(1.3, 0, 5.6, 0.6), (-0.35, 0, 7.4, 0.62), (0.5, 0, 7.6, 0.75)], 18))                                                    # the ball the neck turns on
    out.append(M.hull_points([(x, y, z) for x, y, z in [(0.6, s * 1.0, 4.0) for s in (-1, 1)] + [(0.6, s * 1.5, 8.4) for s in (-1, 1)] + [(1.6, s * 1.5, 8.4) for s in (-1, 1)] + [(1.6, s * 1.0, 4.0) for s in (-1, 1)]]))     # braincase
    return union(out) ^ box([-9, -9, 0.0], [30, 9, 30])


@solid
def rex_skull():
    """The Tyrannosaurus skull on its padded bearer, on a skid, with a tie-down cleat at each corner."""
    z = MU_Z
    parts = [_plank_skid(25.0, 16.0, MU_S, plank=2.75)]
    parts.append(M.hull(union([ext_z(rrect(-9.2, -4.6, 9.6, 4.6, 0.6), MU_S - 0.01, MU_S + 0.6), ext_z(rrect(-8.8, -4.2, 9.2, 4.2, 0.5), z - 0.02, z)])))
    parts.append(_skull().translate([-8.8, 0, z - 0.02]))
    for x in (-10.9, 10.9):
        for y in (-6.4, 6.4):
            parts += [ext_z(rrect(x - 0.9, y - 0.6, x + 0.9, y + 0.6, 0.2), MU_S - 0.01, MU_S + 0.6), bolt_z(x, y, MU_S + 0.6, 0.35, 0.3)]
    return union(parts)


# ---------------------------------------------------------------- the backbone and what hangs from it
def _vertebra(x, z, p, r, spine, proc=0.0, lean=0.35, w=0.55, sx=0.6):
    """One vertebra along x: the waisted body, the tall spine (a plate, leaning back), the side processes."""
    a = p / 2 - 0.13
    disc = lambda dx, rr: M.cylinder(0.02, rr, rr, 28).rotate([0, 90, 0]).translate([x + dx - 0.01, 0, z])
    m = [M.batch_hull([disc(-a, r), disc(-0.45 * a, 0.8 * r)]), M.batch_hull([disc(-0.45 * a, 0.8 * r), disc(0.45 * a, 0.8 * r)]), M.batch_hull([disc(0.45 * a, 0.8 * r), disc(a, r)]),
         M.batch_hull([disc(-p / 2 - 0.05, 0.78 * r), disc(p / 2 + 0.05, 0.78 * r)])]
    if spine > 0:
        zt = z + r + spine
        d = lean * spine
        m.append(M.hull_points([(x + s * sx * p / 2, t * w * 0.75, z + 0.5 * r) for s in (-1, 1) for t in (-1, 1)] + [(x - d + s * sx * p / 2, t * w / 2, zt - 0.4) for s in (-1, 1) for t in (-1, 1)]))
        m.append(M.hull(union([box([x - d - sx * p / 2 - 0.05, -w * 0.72, zt - 0.5], [x - d + sx * p / 2 + 0.05, w * 0.72, zt - 0.1]), box([x - d - sx * p / 2 + 0.1, -w * 0.4, zt - 0.1], [x - d + sx * p / 2 - 0.1, w * 0.4, zt])])))
    if proc > 0:
        m += [chain([(x, s * 0.5 * r, z + 0.35 * r, 0.42), (x - 0.2, s * proc, z + 0.35 * r + (proc - 0.5 * r) * 0.95, 0.36)], 12) for s in (-1, 1)]
    return m


TX_N, TX_P = 13, 2.5         # back vertebrae and their pitch
TX_X0 = 23.5                 # the first one's x
TX_W = [3.7, 4.7, 5.5, 6.0, 6.3, 6.4, 6.3, 6.1, 5.7, 5.2, 4.5]                   # half widths of the ribs, front to back
TX_XH = -13.4                # hip socket


def _tz(x):
    """The backbone's height: a shallow arch."""
    return 18.3 + 0.8 * math.cos((x + 1.0) / 28.0 * math.pi / 2)


def _rib(w, zs, yb):
    """A rib's line, breast to backbone: (y, z) points."""
    z = MU_Z
    d = zs + 0.9 - z
    return smooth([(yb, z), (0.5 * yb + 0.42 * w, z + 0.12 * d), (0.93 * w, z + 0.3 * d), (w, z + 0.48 * d), (0.93 * w, z + 0.64 * d), (0.7 * w, z + 0.82 * d), (1.75, z + d)], 4)


@solid
def rex_body():
    """The Tyrannosaurus's body, backbone and hips in one, standing in its shipping frame: thirteen back vertebrae
    with their spines, eleven pairs of ribs, the shoulder blades, the hip bones with the pubis on its boot, the first of the
    tail. The frame's trestle carries the backbone, two rods a side tie the ribs, the ribs stand on two bearers."""
    zb = MU_Z
    parts = [_plank_skid(55.0, 19.0, MU_S, plank=2.9)]
    parts += [box([-4.5, s * 3.1 - 0.9, MU_S - 0.01], [25.6, s * 3.1 + 0.9, zb]) for s in (-1, 1)]         # bearers
    parts += [box([x - 0.8, -8.4, MU_S - 0.01], [x + 0.8, 8.4, MU_S + 0.8]) for x in (-25.0, 25.0)]
    parts.append(box([-26.5, -1.3, MU_S - 0.01], [25.6, 1.3, zb]))
    xs = [TX_X0 - TX_P * i for i in range(TX_N + 5 + 2)]
    legs = [22.6, 12.6, 2.6, -7.4, -21.6]                                        # the trestle: legs, pointed arches between
    top = [(x, _tz(x) - 0.55) for x in np.linspace(-25.3, 24.4, 24)]
    web = poly([(24.4, zb - 0.02), (24.4, top[-1][1])] + top[::-1][1:] + [(-25.3, 17.0), (-22.9, 14.6), (-22.9, zb - 0.02)])
    holes = []
    for a, b in zip(legs, legs[1:]):
        u0, u1 = b + 0.75, a - 0.75
        c, h = (u0 + u1) / 2, (u1 - u0) / 2
        zt = min(_tz(u0), _tz(u1)) - 1.9
        holes.append(poly([(u0, zb + 1.0), (u1, zb + 1.0), (u1, zt - h), (c + 0.3, zt - 0.3), (c - 0.3, zt - 0.3), (u0, zt - h)]))
    parts.append(along_y(web - cs_union(holes), -0.6, 0.6))
    for i, x in enumerate(xs):
        z = _tz(x)
        if i < TX_N:
            parts += _vertebra(x, z, TX_P, 1.3, 3.2 + 0.4 * math.sin(i / 12 * math.pi), 2.1 if i < 11 else 1.2, lean=0.12)
        elif i < TX_N + 5:
            parts += _vertebra(x, z, TX_P, 1.3, 3.3, 0, lean=0.05, sx=0.9)
            parts.append(box([x - 0.75, -2.3, z - 1.1], [x + 0.75, 2.3, z + 1.0]))     # sacral ribs, out to the hip blades
        else:
            parts += _vertebra(x, z, TX_P, 1.2, 2.9 - 0.4 * (i - TX_N - 5), 1.3 if i == TX_N + 5 else 2.3, lean=0.3)
    ties = {(s, q): [] for s in (-1, 1) for q in (0, 1)}
    line = []
    for i, w in enumerate(TX_W):                                                 # ribs, leaning back
        x, zs = xs[i], _tz(xs[i])
        pts = _rib(w, zs, 3.1)
        lean = 2.6 if i < 9 else 2.6 - 0.8 * (i - 8)
        X = lambda z: x - 0.2 - lean * (zs + 0.9 - z) / (zs + 0.9 - zb)
        line.append((X, pts))
        for s in (-1, 1):
            parts.append(balls([(X(z), s * y, z, 0.46 if z < 16 else 0.42) for y, z in pts], 12, 1.22))
            for q, zq in enumerate((zb + 4.4, zb + 9.6)):
                y = float(np.interp(zq, [p[1] for p in pts], [p[0] for p in pts]))
                ties[s, q].append((X(zq), s * (y - 0.1), zq, 0.36))
    for t in ties.values():
        parts.append(chain(t, 12))
    out = lambda x, z: float(np.interp(x, [X(z) for X, _ in line][::-1], [np.interp(z, [p[1] for p in pts], [p[0] for p in pts]) for _, pts in line][::-1]))
    for s in (-1, 1):                                                            # shoulder blades
        P = [(21.5, 7.6, 1.2), (20.9, 9.0, 0.95), (18.9, 10.8, 0.62), (16.0, 13.0, 0.6), (13.4, 15.0, 0.72), (12.2, 15.9, 0.85)]
        parts.append(chain([(x, s * (out(x, z) + 0.42), z, r) for x, z, r in P], 14))
    xh, zh = TX_XH, 15.0                                                         # hips
    il = poly([(xh + 8.9, 20.2), (xh + 9.0, 21.2), (xh + 7.4, 22.6), (xh + 3.0, 23.4), (xh - 2.5, 23.5), (xh - 7.2, 22.9), (xh - 9.4, 21.6), (xh - 9.4, 20.4), (xh - 3.4, 14.4), (xh - 2.6, 13.3), (xh + 2.8, 13.3), (xh + 3.4, 14.6)])
    il = il.offset(-0.35, JoinType.Miter).offset(0.35, JoinType.Round, circular_segments=20)
    ridge = cs_union([CS.hull(cs_union([circle((xh + 0.2, 16.8), 0.32, 12), circle((xh + 0.9, 22.8), 0.3, 12)]))]) + (il - il.offset(-0.5, JoinType.Round))
    hole = cs_union([circle((xh, zh), 1.75, 40), poly([(xh - 1.4, 10), (xh + 1.4, 10), (xh + 1.4, zh - 0.9), (xh - 1.4, zh - 0.9)])])
    for s in (-1, 1):
        a, b = sorted((s * 1.9, s * 2.85))
        blade = along_y(il - hole, a, b) + along_y((ridge ^ poly([(-99, 15), (99, 15), (99, 99), (-99, 99)])) - hole, *sorted((s * 2.8, s * 3.15)))
        parts.append(blade.transform(np.array([[1, 0, 0, 0], [0, 1, -s * 0.09, s * 0.09 * 15.0], [0, 0, 1, 0]], float)))
        parts.append(chain([(xh + 2.6, s * 2.45, 14.1, 1.0), (xh + 3.4, s * 1.75, 11.4, 0.74), (xh + 4.1, s * 0.85, 8.0, 0.66), (xh + 4.4, s * 0.35, 5.4, 0.85)], 18))        # pubis
        parts.append(chain([(xh - 2.6, s * 2.45, 14.0, 0.95), (xh - 4.6, s * 1.4, 11.3, 0.62), (xh - 7.0, s * 0.55, 8.4, 0.55), (xh - 8.3, s * 0.3, 6.9, 0.62)], 16))         # ischium
    parts.append(chain([(xh + 6.6, 0, zb + 0.75, 0.95), (xh + 4.4, 0, zb + 1.5, 1.05), (xh + 0.6, 0, zb + 0.75, 0.9)], 22))                                                        # the boot
    parts += [M.hull(union([box([x - 1.3, -1.25, zb - 0.02], [x + 1.3, 1.25, zb]), box([x - 0.75, -0.6, zb + 0.9], [x + 0.75, 0.6, zb + 1.0])])) for x in legs]
    return union(parts) ^ box([-60, -30, 0], [60, 30, 60])


LG_Z = 2.4                   # the flat skids: boards below, bone above


def _bed(pts, h, seg=18):
    """A bone lying on the boards: a chain given as (x, y, r) or (x, y, r, lift), sunk to where its side turns under."""
    return chain([(q[0], q[1], h + 0.62 * q[2] + (q[3] if len(q) > 3 else 0.0), q[2]) for q in pts], seg)


def _leg(h):
    """A hind leg lying on its side, hip to claws along +x: thigh bone, shin with the splint bone beside it, the three long
    foot bones locked together, the toes with their claws. The knee points to +y."""
    m = [_bed([(0.0, 0.0, 1.45), (1.6, 0.9, 1.25), (4.2, 2.3, 1.05), (9.0, 4.4, 1.05), (12.0, 5.4, 1.35), (13.6, 5.9, 1.65)], h)]          # thigh
    m.append(_bed([(-0.6, -1.0, 1.15), (0.0, 0.0, 1.4)], h))                                                                                # its ball
    m.append(_bed([(2.4, 0.6, 0.6), (3.6, 1.2, 0.75), (5.2, 2.0, 0.5)], h))                                                                  # the muscle crest
    m += [_bed([(13.9, 6.6, 1.0), (13.2, 5.2, 1.15)], h), _bed([(14.5, 6.6, 1.05), (16.0, 6.6, 1.5), (18.6, 5.2, 0.95), (23.2, 2.3, 0.85), (25.6, 0.9, 1.25), (26.6, 0.2, 1.3)], h)]       # shin, its crest at the knee
    m.append(_bed([(15.8, 4.6, 0.85), (18.4, 3.5, 0.5), (23.0, 0.7, 0.45), (25.4, -0.8, 0.6)], h))                                             # splint bone
    a = math.radians(24)
    ux, uy = math.cos(a), math.sin(a)
    k = lambda u, v: (27.6 + u * ux - v * uy, 0.1 + u * uy + v * ux)
    for j, v in enumerate((-1.15, 0.0, 1.15)):                                                                                              # foot bones
        m.append(_bed([(*k(0.0, 0.85 * v), 0.85), (*k(3.4, 0.8 * v), 0.6), (*k(6.6, 1.15 * v), 0.88)], h))
        n, L = (4, 1.9) if j == 1 else (3, 2.05)
        sp = math.radians(24 + (-24, 0, 24)[j])
        x, y = k(7.8, 1.35 * v)
        for q in range(n):                                                                                                                 # toes, then the claw
            r = 0.72 - 0.07 * q
            x1, y1 = x + L * math.cos(sp), y + L * math.sin(sp)
            if q < n - 1:
                m.append(_bed([(x, y, r), ((x + x1) / 2, (y + y1) / 2, 0.72 * r), (x1 - 0.35 * math.cos(sp), y1 - 0.35 * math.sin(sp), 0.95 * r)], h, 14))
            else:
                m.append(_bed([(x, y, 0.66), ((x + x1) / 2, (y + y1) / 2, 0.5), (x1 + 0.5 * math.cos(sp), y1 + 0.5 * math.sin(sp), 0.2)], h, 14))
            x, y = x1, y1
    m.append(_bed([(*k(2.4, -2.1), 0.5), (*k(3.8, -2.9), 0.42), (*k(5.0, -3.3), 0.18)], h, 14))                                                  # the small toe
    return union(m)


@solid
def rex_legs():
    """The Tyrannosaurus's two hind legs laid out on a boarded skid, each strapped down between cleats, knees outward."""
    h = LG_Z
    parts = [_plank_skid(46.0, 25.0, h, plank=2.9)]
    leg = _leg(h)
    b = leg.bounding_box()
    x0 = -(b[0] + b[3]) / 2
    parts.append(leg.translate([x0, 3.1, 0]))
    parts.append(leg.mirror([0, 1, 0]).translate([x0, -3.1, 0]))
    for x, y0, y1 in ((-14.6, 4.4, 9.4), (-1.6, 5.6, 11.4), (9.6, 1.4, 6.9)):     # webbing over the bones, to a cleat each side
        for s in (-1, 1):
            over = leg if s > 0 else leg.mirror([0, 1, 0])
            over = over.translate([x0, s * 3.1, 0]) ^ box([x - 0.02, -30, h], [x + 0.02, 30, 30])
            cs = [q for q in over.decompose() if q.volume() > 1e-4]
            if cs:
                c = M.hull(union(cs + [box([x - 0.02, min(s * y0, s * y1), h - 0.01], [x + 0.02, max(s * y0, s * y1), h + 0.35])]))
                parts.append(M.batch_hull([c.translate([-0.42, 0, 0.16]), c.translate([0.42, 0, 0.16])]) - box([-90, -90, -9], [90, 90, h - 0.01]))
                parts += [ext_z(rrect(x - 0.7, s * y - 0.5, x + 0.7, s * y + 0.5, 0.15), h - 0.01, h + 0.7) for y in (y0, y1)]
    parts.append(ext_z(text_cs("T. REX", 4.0, font="sans", grow=0.06, track=0.3), h - 0.02, h + 0.4).translate([-5.6, -2.0, 0]))         # stencilled on the boards
    return union(parts) ^ box([-40, -40, 0], [40, 40, 40])


def _tail_run(x0, n, p0, p1, r0, r1, s0, s1, h, y, proc=1.0):
    """A run of tail along +x on its bearer: n vertebrae shrinking from one end to the other."""
    out, x = [], x0
    tops = []
    for i in range(n):
        t = i / max(n - 1, 1)
        p, r, sp = p0 + (p1 - p0) * t, r0 + (r1 - r0) * t, s0 + (s1 - s0) * t
        z = h + 1.0 + r / S2
        out += [q.translate([0, y, 0]) for q in _vertebra(x + p / 2, z, p, r, sp, 0.0, lean=-0.55, w=0.5, sx=0.55)]
        if proc and t < proc:
            L = r + 1.5 * (1 - t / proc) + 0.2
            out += [chain([(x + p / 2, y + s * 0.5 * r, z + 0.1, 0.4), (x + p / 2 + 0.25, y + s * L, z + 0.1 + (L - 0.5 * r) * 0.45, 0.34)], 12) for s in (-1, 1)]
        tops.append((x, r))
        x += p
    tops.append((x, r1))
    for (xa, ra), (xb, rb) in zip(tops, tops[1:]):                               # the bearer: a rail up to where the bodies turn under
        q = lambda xx, rr: along_x(poly([(y - 0.55 * rr - 0.35, h - 0.01), (y + 0.55 * rr + 0.35, h - 0.01), (y + rr / S2, h + 1.02), (y - rr / S2, h + 1.02)]), xx - 0.005, xx + 0.005)
        out.append(M.batch_hull([q(xa, ra), q(xb, rb)]))
    return out, x


def _neck_bone(x, y, z, p, r):
    """A neck vertebra: broad body, stout spine, wide arms with the short neck ribs under them."""
    m = [q.translate([0, y, 0]) for q in _vertebra(x, z, p, r, 1.9, 0.0, lean=0.2, w=0.8, sx=0.55)]
    for s in (-1, 1):
        m.append(chain([(x, y + s * 0.6 * r, z + 0.3, 0.55), (x - 0.3, y + s * 2.1, z + 1.3, 0.48)], 14))
        m.append(chain([(x + 0.3, y + s * 0.88 * r, z - 0.1, 0.38), (x - 1.1, y + s * 0.95 * r, z - 0.15, 0.3)], 10))
    return m


def _arm(h):
    """The famous little arm: upper arm, the two forearm bones, a hand of two clawed fingers. Lying flat."""
    m = [_bed([(0.0, 0.0, 0.72), (1.0, 0.2, 0.5), (3.0, 0.5, 0.45), (4.2, 0.6, 0.6)], h, 14)]
    m += [_bed([(4.6, 0.3 + v, 0.42), (5.8, -0.3 + v, 0.32), (7.0, -0.9 + v, 0.42)], h, 12) for v in (-0.32, 0.4)]
    for v, d in ((-0.45, -26), (0.4, -58)):
        a = math.radians(d)
        x, y = 7.6, -1.2 + v
        m.append(_bed([(x, y, 0.38), (x + 1.3 * math.cos(a), y + 1.3 * math.sin(a), 0.36), (x + 2.2 * math.cos(a - 0.3), y + 2.2 * math.sin(a - 0.3), 0.36), (x + 3.3 * math.cos(a - 0.6), y + 3.3 * math.sin(a - 0.6), 0.16)], h, 12))
    return union(m)


@solid
def rex_tail():
    """The rest of the Tyrannosaurus on a boarded skid: the tail in two runs on their bearers, the neck, the two little arms,
    the wishbone, a tray of loose chevrons and a plaster field jacket still roped to its splints."""
    h = LG_Z
    parts = [_plank_skid(42.0, 25.0, h, plank=2.8)]
    a, _ = _tail_run(-20.0, 16, 2.55, 2.3, 1.3, 0.98, 2.7, 1.3, h, -9.0, 0.9)
    b, _ = _tail_run(-20.0, 20, 2.15, 1.15, 0.94, 0.45, 1.1, 0.12, h, -2.9, 0.35)
    parts += a + b
    y, z = 3.6, h + 1.0 + 1.35 / S2
    xs = [-18.6 + 2.0 * i for i in range(8)]
    for x in xs:
        parts += _neck_bone(x, y, z, 2.0, 1.35)
    parts.append(along_x(poly([(y - 1.1, h - 0.01), (y + 1.1, h - 0.01), (y + 1.35 / S2, h + 1.02), (y - 1.35 / S2, h + 1.02)]), xs[0] - 1.0, xs[-1] + 1.0))
    arm = _arm(h)
    parts += [arm.translate([-19.2, 9.6, 0]), arm.mirror([0, 1, 0]).translate([-7.4, 8.6, 0])]
    parts.append(_bed([(-1.4, 2.0, 0.42), (-0.6, 3.6, 0.45), (0.9, 4.4, 0.5), (2.4, 3.6, 0.45), (3.2, 2.0, 0.42)], h, 14).translate([0.6, 0.6, 0]))      # wishbone
    for i in range(6):                                                           # chevrons, laid in a row
        x = 6.6 + 1.9 * i
        q = 1.0 - 0.07 * i
        parts.append(_bed([(x - 0.55 * q, 5.2, 0.34), (x, 3.9 - 0.2, 0.36), (x + 0.1, 3.9 - 1.9 * q, 0.34)], h, 10))
        parts.append(_bed([(x + 0.55 * q, 5.2, 0.34), (x, 3.9 - 0.2, 0.36)], h, 10))
    J = [(6.6, 9.3, 1.9), (9.6, 9.6, 2.35), (13.2, 9.2, 2.3), (16.4, 9.4, 1.8)]                                                            # the field jacket
    jac = lambda e: chain([(x, y, h + 0.62 * r, r + e) for x, y, r in J], 30)
    parts.append(jac(0.0))
    parts += [(jac(0.32) ^ box([x - 0.24, -30, h], [x + 0.24, 30, 30])) for x in (7.4, 10.0, 12.8, 15.4)]
    parts.append(jac(0.5) ^ box([5.0, 9.0, h], [17.6, 9.9, 30]))
    return union(parts) ^ box([-21.0, -12.5, 0], [21.0, 12.5, 40])


def scene_museum():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 6.0
    for m, w, h in ((rex_legs(), 46.0, LG_Z), (rex_tail(), 42.0, LG_Z), (rex_body(), 55.0, MU_Z), (rex_skull(), 25.0, MU_Z)):
        _place(s, m, "Cocoa Brown", (h, "Desert Tan"), x + w / 2, zd)
        x += w + 2.3
    return s


SCENES = {"museum": scene_museum}
