"""Flatcar loads: heavy equipment and construction (LOADS_HEAVY.md): a crawler crane's lattice boom, taken down for the rails:
the heel section, a 20 ft insert and the top section with its sheaves, on dunnage under chains, with the hook block, headache ball
and coiled pendants. Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic equipment: no
maker's name, model number or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, polar
from .flatloads8 import stroke
from .flatloads10 import over_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect

# ================================================================== the boom sections: a trough with a lid
CB_W = 15.4                  # the boom is 4 ft 5 in square over its chords
CB_C = 1.7                   # chord tubes
CB_LID = 0.9                 # the lid is the top chords' upper half with the top lacing between them
CB_HALF = 7.4                # lacing nodes this far apart along the chords
DN_Z = 2.4


def _edges(kind):
    """A section's length, and its two chord lines in plan [(x, half width), ...]."""
    h = CB_W / 2 - CB_C / 2
    if kind == "insert":
        return 71.0, [(0.0, h), (71.0, h)]
    if kind == "heel":
        return 98.0, [(3.2, 1.5), (42.0, h), (98.0, h)]
    return 98.0, [(0.0, h), (46.0, h), (95.0, 3.6)]


def _path(kind):
    """The chord lines cut into lacing panels: [(x, half width)], a node at each bend."""
    _, e = _edges(kind)
    out = []
    for (xa, ha), (xb, hb) in zip(e, e[1:]):
        n = max(2, int(round((xb - xa) / CB_HALF)))
        n += n % 2
        out += [(xa + (xb - xa) * k / n, ha + (hb - ha) * k / n) for k in range(n)]
    return out + [e[-1]]


def _plan_bar(p, q, w):
    return CS.hull(cs_union([circle(p, w / 2, 14), circle(q, w / 2, 14)]))


def _wall_bar(p, q, r, y_t=0.95):
    """A lacing tube in a side face between two points (x, y, z)."""
    a = [M.cylinder(y_t, r, r, 14).rotate([90, 0, 0]).translate([0, y_t / 2, 0]).translate(list(v)) for v in (p, q)]
    return M.batch_hull(a)


def _lacing(P, w, last=True):
    """The flat lacing between the two chord lines: a zigzag, with a strut at both ends."""
    b = [_plan_bar((P[k][0], (1 if k % 2 else -1) * P[k][1]), (P[k + 1][0], (-1 if k % 2 else 1) * P[k + 1][1]), w) for k in range(len(P) - 1)]
    b += [_plan_bar((P[k][0], -P[k][1]), (P[k][0], P[k][1]), w) for k in (0, len(P) - 1)]
    return cs_union(b)


def _chords(P, w):
    return cs_union([_plan_bar((a[0], s * a[1]), (b[0], s * b[1]), w) for s in (-1, 1) for a, b in zip(P, P[1:])])


def _section(kind):
    """A boom section without its top face: chords and lacing at the bottom, both sides laced, the lower half of the top chords,
    end posts with their pin lugs, and the heel's foot or the head's sheaves."""
    L, _ = _edges(kind)
    P = _path(kind)
    H = CB_W
    c = CB_C
    m = [ext_z(_chords(P, c), 0, c - 0.35), ext_z(_chords(P, c - 0.7), 0, c), ext_z(_lacing(P, 1.0), 0, 0.95)]
    m += [ext_z(_chords(P, c), H - CB_LID - 0.75, H - CB_LID)]
    zt = H - CB_LID - 0.66
    for s in (-1, 1):
        for k in range(len(P) - 1):                                       # side lacing: up, down, up, down
            a, b = P[k], P[k + 1]
            za, zb = (0.9, zt) if k % 2 == 0 else (zt, 0.9)
            m.append(_wall_bar((a[0], s * a[1], za), (b[0], s * b[1], zb), 0.62, 1.15))
        for k in range(1, len(P) - 1, 2):                                 # gussets under the top nodes
            x, h = P[k]
            zg = H - CB_LID - 0.7                                         # each side of the node, from the tube out along the chord at 45 degrees
            m += [along_y(poly([(x, zg + 0.1), (x + e * 3.6, zg + 0.1), (x + e * 1.35, zg - 2.15), (x, zg - 0.4)][::-e]), s * h - 0.5, s * h + 0.5) for e in (-1, 1)]
        for k in range(0, len(P), 2):                                     # and over the bottom ones
            x, h = P[k]
            m += [along_y(poly([(x, c - 0.2), (x, c + 0.5), (x + e * 1.5, c + 2.2), (x + e * 3.4, c - 0.2)][::-e]), s * h - 0.5, s * h + 0.5) for e in (-1, 1) if P[0][0] <= x + e * 3.0 <= P[-1][0]]
    lug = lambda x, d, z0, z1: along_y(poly([(x, z0), (x, z1), (x + d * 1.2, z1), (x + d * 2.0, (z0 + z1) / 2 + 0.3), (x + d * 1.2, z0 + (1.2 if z0 > 1 else 0.0)), (x, z0)][::1 if d < 0 else -1]) - circle((x + d * 1.0, (z0 + z1) / 2 + 0.3), 0.42, 16), -0.6, 0.6)
    ends = [(P[0], -1), (P[-1], 1)]
    if kind == "heel":
        ends = ends[1:]
    if kind == "top":
        ends = ends[:1]
    for (x, h), d in ends:
        for s in (-1, 1):
            m.append(box([x - c / 2, s * h - c / 2, 0], [x + c / 2, s * h + c / 2, H]))
            x1 = x + d * c / 2 - d * 0.05
            m += [lug(x1, d, 0.0, 2.6).translate([0, s * h, 0]), lug(x1, d, H - 3.8, H).translate([0, s * h, 0])]
    if kind == "heel":                                                    # the foot: plated in, a pin tube top to bottom
        x, h = P[0]
        f = ext_z(circle((0.6, 0), 2.6, 40), 0, H) - M.cylinder(H + 2, 1.05, 1.05, 28).translate([0.6, 0, H - 2.4]) - ext_z(circle((0.6, 0), 1.05, 28), -1, 1.0)
        k = 4
        pl = CS.hull(cs_union([circle((P[0][0], s * P[0][1]), c / 2, 14) for s in (-1, 1)] + [circle((P[k][0], s * P[k][1]), c / 2, 14) for s in (-1, 1)] + [circle((0.6, 0), 1.4, 20)]))
        m += [f, ext_z(pl, 0, 1.0)]
        for s in (-1, 1):
            wl = _plan_bar((P[0][0] - 1.5, s * (P[0][1] - 0.2)), (P[k][0], s * P[k][1]), 0.95)
            v = ext_z(wl, 0, H - CB_LID)
            m.append(v - union([_wall_bar((xq, s * hq, H * 0.36), (xq, s * hq, H * 0.58), 1.6, 4.0) for xq, hq in [((P[q][0] + P[q + 1][0]) / 2, (P[q][1] + P[q + 1][1]) / 2) for q in (1, 2, 3)]]))
    if kind == "top":                                                     # the head: cheek plates and four sheaves on their pin
        xh = 99.0
        r = 5.3
        ck = CS.hull(cs_union([circle((xh, 0), r + 0.1, 64), CS.square((1.0, 2 * P[-1][1] + c)).translate((P[-1][0] - 6.0, -P[-1][1] - c / 2))]))
        n, z0, z1 = 5, 1.0, H - 1.2
        t = (z1 - z0) / n
        prof = [(0, z0)]
        for q in range(n):
            z = z0 + q * t
            prof += [(r, z), (r, z + 0.3), (r - (t / 2 - 0.45), z + t / 2 - 0.15), (r - (t / 2 - 0.45), z + t / 2 + 0.15), (r, z + t - 0.3), (r, z + t)]
        m += [ext_z(ck, 0, z0 + 0.01), rev_z(prof + [(0, z1)], 72).translate([xh, 0, 0]), ext_z(ck, z1 - 0.01, H), rev_z([(0, H - 0.01), (1.9, H - 0.01), (1.9, H + 0.5), (1.5, H + 0.8), (0, H + 0.8)], 32).translate([xh, 0, 0])]
        m += [bolt_z(xh + polar(3.4, a)[0], polar(3.4, a)[1], H, 0.32, 0.35) for a in range(0, 360, 60)]
        xb = P[-1][0] - 5.6
        for s in (-1, 1):
            m.append(box([xb - 0.9, s * (P[-1][1] + 0.4) - 0.55, 0], [xb + 0.9, s * (P[-1][1] + 0.4) + 0.55, H - 0.1]))
    return union(m)


def _lid(kind, straps=True):
    """A section's top face, printed flat: the upper half of both chords and the lacing between them, with the pendant straps
    stowed on top in their racks. It drops between the end posts onto the side lacing."""
    P = _path(kind)
    c = CB_C
    cut = 0.12
    x0 = P[0][0] + (c / 2 + cut if kind != "heel" else -9)
    x1 = P[-1][0] - (c / 2 + cut if kind != "top" else 7.0)
    t = CB_LID
    cs = cs_union([_chords(P, c), _lacing(P, 1.0)])
    keep = CS.square((x1 - x0, 60)).translate((x0, -30))
    m = [ext_z(cs ^ keep, 0, t - 0.3), ext_z(cs.offset(-0.18, JoinType.Round) ^ keep, 0, t)]
    m += [box([x, -h + 0.0, 0], [x + 1.0, h, t - 0.1]) for x, h in ((x0, P[0][1]), (x1 - 1.0, float(np.interp(x1, [p[0] for p in P], [p[1] for p in P])))) if not (kind == "heel" and x == x0)]
    if kind == "heel":
        k = 4
        pl = CS.hull(cs_union([circle((P[0][0], s * P[0][1]), c / 2, 14) for s in (-1, 1)] + [circle((P[k][0], s * P[k][1]), c / 2, 14) for s in (-1, 1)])) - circle((0.6, 0), 2.6 + cut, 48)
        m.append(ext_z(pl, 0, t) - ext_z(rrect(P[1][0], -1.2, P[3][0], 1.2, 0.8), 0.45, 5))
    if kind == "heel":
        m = [union(m) - M.cylinder(9, 2.6 + cut, 2.6 + cut, 48).translate([0.6, 0, -1])]
    if straps:
        a, b = x0 + (44.0 if kind == "heel" else 3.0), x1 - (52.0 if kind == "top" else 3.0)
        for y in (-1.7, 1.7):                                             # two pendant straps, an eye at each end
            m += [box([a, y - 0.42, t - 0.4], [b, y + 0.42, t + 0.75])]
            m += [ext_z(circle((x, y), 1.15, 24) - circle((x, y), 0.45, 14), 0.0, t + 0.75) for x in (a, b)]
        for x in np.linspace(a + 6, b - 6, 3):
            m.append(box([x - 0.5, -3.4, 0], [x + 0.5, 3.4, t + 1.0]))
        for x in (a, b):                                                  # the eyes' rest
            m.append(box([x - 0.6, -float(np.interp(x, [p[0] for p in P], [p[1] for p in P])), 0], [x + 0.6, float(np.interp(x, [p[0] for p in P], [p[1] for p in P])), t - 0.2]))
    return union(m)


@solid
def boom_heel():
    """The boom's heel section, 28 ft long, lying on its side: it tapers to the plated foot with its pin tube."""
    return _section("heel")


@solid
def boom_insert():
    """A 20 ft boom insert: four chords laced on three faces, open for its lid, pin lugs at the corners."""
    return _section("insert")


@solid
def boom_top():
    """The boom's top section, lying on its side: it tapers to the head and its row of five hoist sheaves between cheek plates."""
    return _section("top")


@solid
def heel_lid():
    """The heel's top face with the pendant straps stowed on it."""
    return _lid("heel")


@solid
def insert_lid():
    """The insert's top face with its pendant straps."""
    return _lid("insert")


@solid
def top_lid():
    """The top section's top face with its pendant straps."""
    return _lid("top")


# ================================================================== dunnage, chains
DN_L = 176.0


@solid
def boom_dunnage():
    """The timbers under the boom: cross timbers tied by three boards, with cleats at the sections' ends."""
    m = []
    for x in (4.0, 26.0, 48.0, 69.0, 80.0, 99.0):
        m.append(box([x - 1.6, -16.4, 0], [x + 1.6, 16.4, DN_Z]))
    for x in (124.0, 148.0, 171.0):
        m.append(box([x - 1.6, -16.4, 0], [x + 1.6, 0.2, DN_Z]))
    m += [box([2.4, a, 0], [b, a + 2.6, 1.2]) for a, b in ((-14.6, 172.6), (-3.2, 172.6), (12.0, 100.6))]
    return union(m)


@solid
def boom_chain():
    """A chain over two boom sections side by side."""
    return over_chain(32.6, DN_Z + CB_W + 1.75, 33.2)


# ================================================================== the hook block and the headache ball
HB_Z = 2.2


def _hook_cs(r, w):
    """A crane hook's outline in plan, its shank coming in along +x at y = 0 from x = 0: the neck swings out and the bowl turns
    round (1.9 r, 0) and back to a point, the throat open toward the shank."""
    c = 1.9 * r
    a = [(c - r * math.cos(math.radians(t)), r * math.sin(math.radians(t)) * 1.0) for t in range(62, 292, 11)]
    neck = stroke([(-0.6, 0), (0.25 * r, 0.05 * r), a[0]], w * 0.95, w * 0.85)
    bowl = stroke(a[:12], w * 0.85, w * 1.15)
    return cs_union([neck, bowl, stroke(a[11:], w * 1.15, w * 0.45)])


@solid
def hook_block():
    """A 100-ton hook block and the headache ball, lying on a skid: cheek plates with their weights, three sheaves on the pin,
    the swivel and the forged hook with its latch; the ball has a hook of its own."""
    z = HB_Z
    m = [_plank_skid(36.0, 14.8, z, plank=2.77)]
    zb = z - 0.01
    # the block: x- end is the sheaves, the hook toward +x
    xc, r = -10.4, 5.4
    ck = CS.hull(cs_union([circle((xc, 0), r + 0.5, 64), CS.square((1.0, 7.4)).translate((xc + 9.6, -3.7))]))
    n, z0, z1 = 3, z + 1.2, z + 7.2
    t = (z1 - z0) / n
    prof = [(0, z0 - 0.02)]
    for q in range(n):
        zq = z0 + q * t
        prof += [(r, zq - 0.02), (r, zq + 0.35), (r - (t / 2 - 0.5), zq + t / 2 - 0.15), (r - (t / 2 - 0.5), zq + t / 2 + 0.15), (r, zq + t - 0.35), (r, zq + t)]
    m += [ext_z(ck, zb, z0), rev_z(prof + [(0, z1)], 72).translate([xc, 0, 0]), ext_z(ck, z1 - 0.01, z1 + 1.1)]
    m += [box([xc + 6.0, -3.7, zb], [xc + 10.6, 3.7, z1 + 0.5])]
    m += [ext_z(rrect(xc - 2.4, -4.0, xc + 6.8, 4.0, 1.0), z1 + 1.0, z1 + 1.8), ext_z(circle((xc, 0), 1.7, 32), z1 + 1.7, z1 + 2.6)] + [bolt_z(xc + x, y, z1 + 1.8, 0.4, 0.4) for x in (-1.2, 5.6) for y in (-2.9, 2.9)]
    m += [cyl_x(xc + 10.5, xc + 13.4, 0, z + 3.0, 2.0, 32) + box([xc + 10.5, -1.42, zb], [xc + 13.4, 1.42, z + 3.0]), M.hull_points([(x, y, q) for x in (xc + 11.2, xc + 12.6) for y, q in ((-2.8, z + 3.0), (2.8, z + 3.0), (-2.0, zb), (2.0, zb), (-2.0, z + 5.2), (2.0, z + 5.2))])]
    hk = _hook_cs(3.7, 2.1).translate((xc + 13.3, 0))
    m += [ext_z(hk, zb, z + 2.6), ext_z(hk.offset(-0.4, JoinType.Round), z + 2.5, z + 3.0)]
    m += [ext_z(stroke([(xc + 14.6, 1.0), (xc + 17.0, -2.6)], 0.8, 0.6), zb, z + 1.4)]                       # the latch across the throat
    # the headache ball
    bx, rb = 14.3, 2.9
    zq = z + 3.6
    m += [M.sphere(rb, 48).translate([bx, 3.6, zq]), rev_z([(0, zb), (rb * 0.72, zb), (rb * 0.72, zq - rb * 0.69), (0, zq - rb * 0.69)], 32).translate([bx, 3.6, 0]), rev_z([(0, zq), (1.2, zq + 2.6), (1.2, zq + 3.9), (0.7, zq + 4.3), (0, zq + 4.3)], 24).translate([bx, 3.6, 0])]
    hs = _hook_cs(1.45, 0.95).rotate(-90).translate((bx, -0.6))
    m += [ext_z(hs, zb, z + 1.7), ext_z(CS.square((1.3, 3.2)).translate((bx - 0.65, -1.0)), zb, z + 1.7)]
    # bands across the cheeks
    m.append(box([xc + 3.1, -5.9, zb], [xc + 3.9, 5.9, z + 1.6]))
    return union(m)


# ================================================================== coiled pendants
RG_Z = 2.0


@solid
def pendant_skid():
    """Two wire rope pendants coiled down on a skid, tied in four places, their poured sockets lying across the coils."""
    z = RG_Z
    m = [_plank_skid(28.6, 14.8, z, plank=2.86)]
    for k, xc in enumerate((-7.1, 7.1)):
        d = 1.05
        co = []
        for i in range(4):                                                # wraps lying against each other, the pile stepped in
            for j in range(3 - (1 if i > 2 else 0)):
                R = 6.4 - d * 0.95 * i
                co.append(M.revolve(poly([(R + d / 2 * math.cos(q), z + 0.45 + d * 0.8 * j + d / 2 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 14, endpoint=False)]), 72))
        co.append(rev_z([(2.9, z - 0.01), (6.5, z - 0.01), (6.5, z + 1.9), (2.9, z + 1.9)], 72))
        m += [c.translate([xc, 0, 0]) for c in co]
        for a in (45, 135, 225, 315):                                     # ties
            m.append(box([2.2, -0.45, z - 0.01], [7.15, 0.45, z + 2.95]).rotate([0, 0, a]).translate([xc, 0, 0]))
        for s in (-1, 1):                                                 # sockets
            y = s * 1.5
            sk = [M.hull_points([(x, y + dy, q) for x, w in ((-3.8, 0.6), (-0.4, 1.1)) for dy in (-w, w) for q in (z + 1.5, z + 3.6)]), ext_z(circle((1.0, y), 1.35, 24) - circle((1.0, y), 0.55, 16), z - 0.01, z + 3.6)]
            m.append(union(sk).translate([xc + 0.6 * s, 0, 0]))
        m.append(ext_z(circle((xc, 0), 3.2, 40), z - 0.01, z + 1.5))
    return union(m)


def scene_craneboom():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x0 = 5.5
    F._put(s, "Cocoa Brown", boom_dunnage().mirror([0, 1, 0]).translate([x0, 0, zd]))
    zb = zd + DN_Z
    zl = zb + CB_W - CB_LID
    yr = CB_W / 2 + 0.25
    for base, lid, x, y, rz in ((boom_insert, insert_lid, 2.0, yr, 0), (boom_heel, heel_lid, 77.0 + 98.0, yr, 180), (boom_top, top_lid, 2.0, -yr, 0)):
        F._put(s, "Red", base().rotate([0, 0, rz]).translate([x0 + x, y, zb]))
        F._put(s, "Red", lid().rotate([0, 0, rz]).translate([x0 + x, y, zl]))
    _place(s, hook_block(), "Cocoa Brown", (HB_Z, "Sunflower Yellow"), x0 + 108.5 + 18.0, zd, y=-yr - 0.8)
    _place(s, pendant_skid(), "Cocoa Brown", (RG_Z, "Silver"), x0 + 108.5 + 36.0 + 1.6 + 14.3, zd, y=-yr - 0.8)
    for x in (22.0, 59.0, 88.0):
        F._put(s, "Black", boom_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x0 + x - 0.55, 0, zd]))
    return s


SCENES = {"craneboom": scene_craneboom}
