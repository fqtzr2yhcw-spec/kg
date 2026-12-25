"""Flatcar loads: railroad freight for the line itself (LOADS_FREIGHT.md): catenary masts, arms, weights and contact wire; the working parts
of a track tamper and ballast regulator. Same print rules as hoarch.flatloads11. Generic equipment: no maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads5b import _plank_skid, polar
from .flatloads10 import square_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect


def _bar(p, q, r, base=None):
    """A round bar between two points, flat-bottomed down to ``base`` where given."""
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    u = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.95 else np.cross(d, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    pts = [tuple(c + r * (math.cos(t) * u + math.sin(t) * v)) for c in (p, q) for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    if base is not None:
        pts += [tuple(c + u * r * e)[:2] + (base,) for c in (p, q) for e in (-0.8, 0.8)]
    return M.hull_points(pts)


# ================================================================== catenary masts
CM_Z = 2.4
CM_L = 96.0                  # 27 ft masts
CM_W, CM_H, CM_P = 3.6, 3.5, 6.2


def _mast(flip, z, L):
    """A wide-flange mast lying on its flange edges, its base plate at one end: web between, bolted band brackets, a cap plate, pole number plate."""
    X = L / 2
    t = 0.62
    q = [box([-X, *sorted((s * CM_W / 2, s * (CM_W / 2 - t)))[:1], z - 0.01], [X, sorted((s * CM_W / 2, s * (CM_W / 2 - t)))[1], z + CM_H]) for s in (-1, 1)]
    q.append(along_x(poly([(-CM_W / 2 + 0.1, z + 0.55), (-0.9, z + 1.45), (0.9, z + 1.45), (CM_W / 2 - 0.1, z + 0.55), (CM_W / 2 - 0.1, z + 2.0), (-CM_W / 2 + 0.1, z + 2.0)]), -X, X))
    xb = X
    q.append(box([xb - 0.05, -2.75, z - 0.01], [xb + 0.95, 2.75, z + CM_H + 1.1]))                          # base plate, flush underneath
    q += [M.hull_points([(xb - a, s * y, zz) for a, y in ((0.0, 1.7), (0.0, 2.6), (3.2, 1.7), (3.2, 1.85)) for zz in (z - 0.01, z + 1.0)]) for s in (-1, 1)]
    q += [M.hull_points([(xb - a, y, zz) for y in (s * 1.25 - 0.25, s * 1.25 + 0.25) for a, zz in ((0.0, z + 1.5), (0.0, z + CM_H + 0.9), (2.8, z + CM_H - 0.1), (2.8, z + 1.5))]) for s in (-1, 1)]
    q += [cyl_x(xb + 0.9, xb + 1.25, s * 2.05, zz, 0.42, 6) for s in (-1, 1) for zz in (z + 1.0, z + 3.7)]
    q.append(box([-X - 0.3, -CM_W / 2, z - 0.01], [-X + 0.02, CM_W / 2, z + CM_H]))
    for x in (-X + 8.0, -X + 24.0, -X + 27.0):                                                             # bolted bands where the arm and the wires will hang
        q += [box([x - 0.7, -CM_W / 2 - 0.35, z - 0.01], [x + 0.7, CM_W / 2 + 0.35, z + CM_H + 0.3]) - box([x - 2, -CM_W / 2 + t, z + 2.0], [x + 2, CM_W / 2 - t, z + 9])]
    q.append(box([X - 22, -1.2, z + 1.9], [X - 19, 1.2, z + 2.4]))
    q.append(box([-X + 24.0, -CM_W / 2 + 0.3, z - 0.01], [-X + 27.0, CM_W / 2 - 0.3, z + 1.5]))              # (no sealed pocket between the two bands)
    m = union(q)
    return m.rotate([0, 0, 180]) if flip else m


@solid
def mast_pile():
    """Nine steel masts, five on the boards and four on top with their base plates at the other end."""
    h = CM_Z
    X = CM_L / 2
    m = [_plank_skid(CM_L + 3.4, 32.6, h, plank=3.1, fork=False)]
    for i in range(5):
        m.append(_mast(False, h, CM_L).translate([-0.6, (i - 2) * CM_P, 0]))
    for i in range(4):                                                      # the second layer rides in between, on short packing
        y = (i - 1.5) * CM_P
        m.append(_mast(True, h + CM_H, CM_L - 8.0).translate([-3.0, y, 0]))
    # the packing: solid under the upper masts' flanges
    for i in range(4):
        y = (i - 1.5) * CM_P
        for s in (-1, 1):
            yy = y + s * (CM_W / 2 - 0.31)
            m.append(box([-3.0 - (CM_L - 8.0) / 2 - 1.0, yy - 0.7, h - 0.01], [-3.0 + (CM_L - 8.0) / 2 + 0.3, yy + 0.7, h + CM_H]))
        m.append(box([-3.0 - (CM_L - 8.0) / 2 - 1.0, y - 2.75, h - 0.01], [-3.0 - (CM_L - 8.0) / 2 + 3.4, y + 2.75, h + CM_H]))
    return union(m)


@solid
def mast_chain():
    return square_chain(16.35, CM_Z + 2 * CM_H + 0.45)


# ------------------------------------------------------------------ contact wire on its reels
RL_R, RL_F = 8.4, 1.4
RL_W = 9.6


@solid
def reel_half():
    """Half a reel of contact wire, flange down: bolted planks, the hub plate and its bolts outside, then the wire in its turns. Two make a reel."""
    f = M.cylinder(RL_F, RL_R, RL_R, 96)
    f -= union([box([-20, -9 + 2.05 * k - 0.1, -1], [20, -9 + 2.05 * k + 0.1, 0.3]) for k in range(9)])
    f -= M.cylinder(0.5 + 1, 3.1, 3.1, 48).translate([0, 0, -1]) - M.cylinder(4, 2.6, 2.6, 48).translate([0, 0, -2])
    f -= M.cylinder(2.2, 1.0, 1.0, 24).translate([0, 0, -1])
    w = []
    n = 6
    p = (RL_W / 2 - RL_F) / n
    for k in range(n):
        z = RL_F - 0.01 + k * p
        r = 7.05 - (0.35 if k == n - 1 else 0.0)
        w.append(M.batch_hull([M.cylinder(0.01, r - 0.18, r - 0.18, 96).translate([0, 0, z]), M.cylinder(p * 0.4, r, r, 96).translate([0, 0, z + p * 0.3]), M.cylinder(0.01, r - 0.18, r - 0.18, 96).translate([0, 0, z + p + 0.01])]))
    return union([f] + w)


@solid
def reel_cradle():
    """The timber cradle the three reels stand in, with its wedges and tie rods."""
    zc = 1.6 + RL_R
    L = 3 * 17.4 + 1.0
    m = [box([-L / 2, *sorted((s * 3.4, s * 6.6))[:1], 0], [L / 2, sorted((s * 3.4, s * 6.6))[1], 4.4]) for s in (-1, 1)]
    m += [box([x - 1.5, -16.4, 0], [x + 1.5, 16.4, 2.0]) for x in (-L / 2 + 1.5, -8.7, 8.7, L / 2 - 1.5)]
    for x in (-8.7, 8.7):
        m += [M.hull_points([(x + dx, y, z) for y in (s * 3.4, s * 6.6) for dx, z in ((-3.4, 4.3), (3.4, 4.3), (-0.6, 7.6), (0.6, 7.6))]) for s in (-1, 1)]
    m = union(m)
    return m - union([cyl_y(-20, 20, x, zc, RL_R + 0.15, 96) for x in (-17.4, 0, 17.4)])


# ------------------------------------------------------------------ arms and insulators, weights and pulleys
CA_Z = 2.2


@solid
def arm_skid():
    """Cantilever arms packed flat, two deep: the top tube, strut, register arm and tie of each, with ribbed insulators at the mast end and their
    hinges; a tray of spare insulators beside them."""
    h = CA_Z
    m = [_plank_skid(33.0, 32.6, h, plank=2.75)]
    def ins(p, q, z, base):                                                  # a ribbed insulator along a tube
        p, q = np.array(p, float), np.array(q, float)
        d = q - p
        ang = math.degrees(math.atan2(d[1], d[0]))
        L = np.linalg.norm(d)
        out = [box([0, -0.55, base], [L, 0.55, z]), cyl_x(0, L, 0, z, 0.6, 20)]
        n = int(L / 0.85)
        for k in range(n):
            x = (k + 0.5) * L / n
            out += [cyl_x(x - 0.2, x + 0.2, 0, z, 1.05, 24) ^ box([-50, -50, base], [50, 50, 50]), box([x - 0.2, -0.9, base], [x + 0.2, 0.9, z - 0.3])]
        return union(out).rotate([0, 0, ang]).translate([p[0], p[1], 0])
    for lay in range(2):
        z = h + 0.75 + 1.75 * lay
        base = h - 0.01 if lay == 0 else z - 1.0
        for x0, f in ((-15.4, 1), (5.6, -1)):
            X = lambda u: (x0 + u) if f > 0 else (x0 - 0.0 - u)
            Y = lambda v: v if f > 0 else -v
            P = lambda u, v: (X(u), Y(v), z)
            e = 0.4 * lay
            # mast end at y = -15; arm reaches to y = +15
            m += [_bar(P(1.0 + e, -9.6), P(1.0 + e, 15.0), 0.66, base), _bar(P(12.6 + e, -9.0), P(1.4 + e, 9.0), 0.72, base), _bar(P(4.4 + e, 4.2), P(6.6 + e, 14.8), 0.55, base), _bar(P(1.0 + e, 0.2), P(6.9 + e, 0.2), 0.45, base), _bar(P(5.3 + e, 9.0), P(1.2 + e, 13.2), 0.42, base)]
            m += [ins(P(1.0 + e, -14.6)[:2], P(1.0 + e, -9.4)[:2], z, base), ins(P(16.0 + e, -14.2)[:2], P(12.7 + e, -9.2)[:2], z, base)]
            for u, v, r in ((1.0, 9.0, 1.05), (4.4, 4.2, 0.95), (6.6, 14.8, 0.95), (1.0, 15.0, 0.95), (1.0, 0.2, 0.9), (1.0, -15.1, 1.05), (16.4, -14.8, 1.05)):
                m.append(M.cylinder(z + 0.8 - base, r, r, 20).translate([*P(u + e, v)[:2], base]))
                m.append(M.cylinder(0.35, 0.45, 0.45, 6).translate([*P(u + e, v)[:2], z + 0.78]))
    # spare insulators in a tray
    m += [box([8.2, -15.8, h - 0.01], [16.0, 15.8, h + 0.6])] + [box([a, -15.8, h - 0.01], [a + 0.7, 15.8, h + 1.6]) for a in (7.9, 15.6)]
    for k in range(11):
        y = -14.4 + 2.88 * k
        m += [ins((8.5, y), (15.7, y), h + 1.35, h + 0.5)]
    return union(m)


@solid
def weight_skid():
    """Balance weights: stacks of round iron weights with their rod slots, tie rods through them, and four grooved tension wheels."""
    h = CA_Z
    m = [_plank_skid(21.0, 32.6, h, plank=2.63)]
    def stack(x, y, n, a):
        q = []
        for k in range(n):
            z = h - 0.01 + 1.0 * k
            q += [M.cylinder(0.72, 2.45, 2.45, 48).translate([0, 0, z]), M.cylinder(1.02, 2.1, 2.1, 40).translate([0, 0, z])]
        q = union(q) - box([0.0, -0.42, h + 1.0 * n - 1.0], [4, 0.42, h + 9])
        return union([q, M.cylinder(1.0 * n + 1.3, 0.55, 0.55, 16).translate([0, 0, h - 0.01]), M.cylinder(0.6, 0.95, 0.95, 6).translate([0, 0, h + 1.0 * n - 0.02])]).rotate([0, 0, a]).translate([x, y, 0])
    for i in range(6):
        for j, x in enumerate((-7.6, -2.3)):
            m.append(stack(x, -13.2 + 5.28 * i, 7 if (i + j) % 3 else 6, 180 if j == 0 else 40 * i))
    for i in range(3):                                                       # tension wheels lying flat, in twos
        c = (5.6, -10.6 + 10.6 * i)
        for k in range(2):
            z = h - 0.01 + 1.7 * k
            q = [M.revolve(poly([(3.6, 0), (4.7, 0), (4.7, 0.3), (4.3, 0.85), (4.7, 1.4), (4.7, 1.71), (3.6, 1.71)]), 72), M.cylinder(1.71, 1.25, 1.25, 28)] + [box([-3.8, -0.5, 0], [3.8, 0.5, 1.3]).rotate([0, 0, a]) for a in (0, 60, 120)]
            m.append(union(q).translate([*c, z]))
        m += [M.cylinder(4.4, 0.6, 0.6, 16).translate([*c, h]), M.cylinder(0.5, 1.0, 1.0, 6).translate([*c, h + 3.38])]
    return union(m)


def scene_catenary():
    L = ft(61.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 1.6
    _place(s, mast_pile(), "Cocoa Brown", (CM_Z, "Titan Gray"), x + (CM_L + 3.4) / 2, zd)
    for dx in (18.0, 52.0, 84.0):
        F._put(s, "Black", mast_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x + dx, 0, zd]))
    x += CM_L + 3.4 + 1.4
    xc = x + (3 * 17.4 + 1.0) / 2
    F._put(s, "Cocoa Brown", reel_cradle().translate([xc, 0, zd]))
    for k in (-1, 0, 1):
        hi, lo = reel_half().split_by_plane((0, 0, 1.0), RL_F + 1e-3)
        for part, c in ((lo, "Cocoa Brown"), (hi, "Copper Brown Metallic")):
            for a in (90, -90):
                q = part.rotate([a, 0, 0])
                q = q.translate([0, RL_W / 2 if a > 0 else -RL_W / 2, 0])
                F._put(s, c, q.translate([xc + 17.4 * k, 0, zd + 1.6 + RL_R]))
    x += 3 * 17.4 + 1.0 + 1.4
    _place(s, arm_skid(), "Cocoa Brown", (CA_Z, "Light Gray"), x + 16.5, zd)
    x += 33.0 + 1.4
    _place(s, weight_skid(), "Cocoa Brown", (CA_Z, "Black"), x + 10.5, zd)
    return s


# ================================================================== tamper workheads
TM_Z = 2.4


def _tamping_unit():
    """One rail's tamping unit on its shipping stand, x along the track: eight paddle tines on four arms, squeeze cylinders, the vibrator housing
    with its motor, guide columns, and the lifting yoke over it."""
    h = TM_Z
    q = []
    # stand under the housing
    q.append(M.hull_points([(x, y, z) for x, y, z in [(a, b, h - 0.01) for a in (-2.6, 2.6) for b in (-5.4, 5.4)] + [(a, b, h + 9.0) for a in (-1.9, 1.9) for b in (-4.9, 4.9)]]))
    # arms, one casting to each pair of tines
    for s in (-1, 1):
        for yc in (-3.3, 3.3):
            arm = [(5.7, 4.6), (7.7, 4.6), (7.4, 6.6), (5.2, 11.0), (4.7, 15.2), (3.9, 17.6), (2.7, 17.6), (2.3, 15.2), (2.5, 10.6), (4.4, 7.4)]
            for a, b in zip(range(5), range(9, 4, -1)):                      # quads down the arm
                i2, j2 = a + 1, b - 1
                if i2 > j2:
                    continue
                pts = [arm[a], arm[i2], arm[j2], arm[b % 10]]
                q.append(M.hull_points([(s * x, y, h + z) for x, z in pts for y in (yc - 1.25, yc + 1.25)]))
            q.append(cyl_y(yc - 1.6, yc + 1.6, s * 3.7, h + 11.6, 1.35, 28))
            q.append(cyl_y(yc - 1.75, yc + 1.75, s * 3.7, h + 11.6, 0.7, 6))
            q.append(M.hull_points([(s * x, y, h + z) for x in (5.8, 7.8) for y in (yc - 2.3, yc + 2.3) for z in (3.4, 5.6)] + [(s * x, y, h + 2.6) for x in (6.2, 7.4) for y in (yc - 1.9, yc + 1.9)]))        # tine holder
            for e in (-1, 1):                                                # tines: a round shank and a flared paddle on the timber
                y = yc + e * 1.35
                q += [M.hull_points([(s * 6.8 + a, y + b, h - 0.01) for a in (-0.65, 0.65) for b in (-1.0, 1.0)] + [(s * 6.8 + a, y + b, h + 1.0) for a in (-0.6, 0.6) for b in (-1.0, 1.0)]), M.hull_points([(s * 6.8 + a, y + b, z) for a, b, z in [(a, b, h + 0.9) for a in (-0.6, 0.6) for b in (-1.0, 1.0)] + [(a, b, h + 2.7) for a in (-0.65, 0.65) for b in (-0.65, 0.65)]])]
                q.append(cyl_x(*sorted((s * 7.7, s * 8.15)), y, h + 4.5, 0.42, 6))
    # the vibrator housing, its bearing caps, motor and cover bolts
    q += [box([-3.0, -5.6, h + 8.9], [3.0, 5.6, h + 14.4]), M.hull_points([(x, y, h + z) for y in (-5.6, 5.6) for x, z in ((-1.9, 7.8), (1.9, 7.8), (-3.0, 8.9), (3.0, 8.9))]), M.hull_points([(x, y, h + z) for y in (-5.0, 5.0) for x, z in ((-3.0, 14.3), (3.0, 14.3), (-2.2, 15.4), (2.2, 15.4))])]
    for s in (-1, 1):
        ya, yb = sorted((s * 5.5, s * 6.2))
        q += [cyl_y(ya, yb, 0, h + 11.6, 2.4, 40)] + [cyl_y(*sorted((s * 6.1, s * 6.45)), 1.9 * math.cos(math.radians(a)), h + 11.6 + 1.9 * math.sin(math.radians(a)), 0.3, 6) for a in range(0, 360, 60)]
    ya, yb = 6.1, 7.7
    q += [cyl_y(ya, yb, 0, h + 11.6, 1.3, 28), along_y(poly([(-0.9, h + 10.7), (0.9, h + 10.7), (0.9, h + 9.2), (-0.9, h + 9.2)]) + poly([(-0.9, h + 9.25), (0.9, h + 9.25), (0.0, h + 8.2)]), ya - 1.4, ya + 0.3)]
    # squeeze cylinders from the arms' heads to the middle, their glands and the valve block
    for s in (-1, 1):
        for yc in (-3.3, 3.3):
            zc = h + 16.6
            q += [cyl_x(*sorted((s * 0.6, s * 3.0)), yc, zc, 1.15, 28), box([*sorted((s * 0.3, s * 3.0))[:1], yc - 0.8, h + 14.2], [sorted((s * 0.3, s * 3.0))[1], yc + 0.8, zc]), cyl_y(yc - 1.6, yc + 1.6, s * 3.3, zc, 0.62, 6)]
    q += [box([-1.5, -4.6, h + 15.0], [1.5, 4.6, h + 18.4])] + [M.cylinder(0.9, 0.55, 0.55, 12).translate([x, y, h + 18.3]) for x in (-0.75, 0.75) for y in (-3.2, -1.1, 1.1, 3.2)]
    # guide columns with their bushings, and the yoke across the top
    for s in (-1, 1):
        y = s * 6.35
        q += [M.cylinder(19.4, 0.95, 0.95, 24).translate([-2.4 * s, y, h - 0.01]), M.cylinder(2.2, 1.45, 1.45, 24).translate([-2.4 * s, y, h + 12.6]), M.batch_hull([M.cylinder(0.01, 0.95, 0.95, 24).translate([-2.4 * s, y, h + 11.9]), M.cylinder(0.02, 1.45, 1.45, 24).translate([-2.4 * s, y, h + 12.6])]), M.cylinder(1.2, 1.35, 1.35, 24).translate([-2.4 * s, y, h - 0.01])]
        q.append(M.hull_points([(-2.4 * s + a, y + b, z) for a in (-0.7, 0.7) for b in (-0.5, 0.5) for z in (h + 12.9, h + 14.4)] + [(-2.0 * s + a, s * 5.4, z) for a in (-0.7, 0.7) for z in (h + 12.9, h + 14.4)]))
    return union(q)


@solid
def workhead_skid():
    """The pair of tamping units for both rails, tines down on a timbered skid, with their hoses coiled on top of the housings."""
    h = TM_Z
    m = [_plank_skid(25.0, 32.8, h, plank=2.78)]
    U = _tamping_unit()
    m += [U.translate([0, -8.05, 0]), U.rotate([0, 0, 180]).translate([0, 8.05, 0])]
    # chocks beside the tines, and the ties between the units
    m += [box([-1.2, -1.2, h - 0.01], [1.2, 1.2, h + 13.6])]
    m += [box([s * 9.6 - 0.7, -15.4, h - 0.01], [s * 9.6 + 0.7, 15.4, h + 1.0]) for s in (-1, 1)]
    return union(m)


# ------------------------------------------------------------------ ballast regulator plow, broom, tines, power pack
@solid
def plow_skid():
    """The regulator's ballast plow: a V of two curved blades on a push frame, each with its bolted wear edge, ribs behind and a height cylinder."""
    h = TM_Z
    m = [_plank_skid(27.0, 32.8, h, plank=3.0)]
    # a blade's section across its face, leaning back; swept along the V
    face = [(0.0, 0.0), (0.0, 1.6), (-0.7, 4.2), (-0.9, 6.6), (-0.5, 8.8), (0.35, 10.6)]
    T = 1.1
    for s in (-1, 1):
        a, b = np.array([11.6, 0.0]), np.array([-1.2, s * 15.6])              # nose to wing tip
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([d[1], -d[0]]) * (1 if s > 0 else -1)                   # outward
        L = np.linalg.norm(b - a)
        P = lambda u, v, z: (a[0] + d[0] * u + n[0] * v, (a[1] + d[1] * u + n[1] * v), h + z)
        for (v0, z0), (v1, z1) in zip(face, face[1:]):
            m.append(M.hull_points([P(u, v, z - (0.01 if z == 0 else 0)) for u in (-0.2, L) for v, z in ((v0, z0), (v0 - T, z0), (v1, z1), (v1 - T, z1))]))
        m.append(M.hull_points([P(u, v, z) for u in (0.4, L) for v, z in ((-0.1, -0.01), (0.45, -0.01), (0.45, 1.7), (-0.1, 2.1))]))                      # wear edge
        for u in np.arange(1.6, L - 0.6, 1.9):
            m.append(M.hull_points([P(u + 0.33 * math.cos(t), v, 1.0 + 0.33 * math.sin(t)) for v in (0.4, 0.72) for t in np.linspace(0, 2 * math.pi, 6, endpoint=False)]))
        for u in np.arange(3.0, L, 3.4):                                     # ribs up the back
            m.append(M.hull_points([P(u + e, v, z) for e in (-0.35, 0.35) for v, z in ((-0.8, -0.01), (-3.4, -0.01), (-1.7, 8.0), (-0.9, 8.6))]))
        # push beam and its cylinder
        m += [box([-12.4, s * 5.4 - 1.1, h - 0.01], [6.4, s * 5.4 + 1.1, h + 2.4])]
        m += [_bar((-10.6, s * 5.4, h + 3.9), (-2.4, s * 5.4, h + 5.6), 1.2, h + 2.0), _bar((-2.6, s * 5.4, h + 5.6), (3.2, s * 5.4, h + 6.8), 0.62, h + 2.0)]
        m += [cyl_y(s * 5.4 - 1.5, s * 5.4 + 1.5, -10.9, h + 3.6, 1.0, 20), box([-11.9, s * 5.4 - 1.5, h + 2.3], [-9.9, s * 5.4 + 1.5, h + 3.6])]
    m += [box([-12.4, -9.0, h - 0.01], [-10.0, 9.0, h + 2.6]), box([-3.6, -5.6, h - 0.01], [-1.6, 5.6, h + 2.0])]
    m += [bolt_z(x, y, h + 2.6, 0.35, 0.4) for x in (-11.8, -10.6) for y in (-8.0, -2.6, -1.3, 0.0, 1.3, 2.6, 8.0)]
    return union(m)


BR_Z = 7.4                   # crate, then the broom's black hoses


@solid
def broom_crate():
    """The ballast broom in its shipping crate: a shaft with rows of heavy hose stubs, half sunk between slatted sides."""
    zc, L = 6.6, 28.0
    W = 7.4
    m = [box([-W, -16.4, 0], [W, 16.4, 1.6])]
    for s in (-1, 1):
        xa, xb = sorted((s * W, s * (W - 1.1)))
        m += [box([xa, -16.4, 0], [xb, 16.4, BR_Z])]
        m += [box([*sorted((s * (W + 0.55), s * (W - 0.2)))[:1], y - 0.9, 0], [sorted((s * (W + 0.55), s * (W - 0.2)))[1], y + 0.9, BR_Z]) for y in (-15.3, -5.1, 5.1, 15.3)]
        ya, yb = sorted((s * 16.4, s * 15.2))
        m += [box([-W, ya, 0], [W, yb, BR_Z])]
    grooves = [box([s * (W + 0.05) - 0.2, -20, z - 0.1], [s * (W + 0.05) + 0.2, 20, z + 0.1]) for s in (-1, 1) for z in (2.0, 3.8, 5.6)]
    m = [union(m) - union(grooves)]
    # the broom: solid up to the crate's rim, then the core and its stubs
    m.append(box([-W + 0.9, -15.4, 1.5], [W - 0.9, 15.4, BR_Z - 1.2]))
    m.append(along_y(poly([(-4.4, BR_Z - 1.3), (4.4, BR_Z - 1.3), (3.0, BR_Z + 1.2), (1.6, BR_Z + 2.2), (-1.6, BR_Z + 2.2), (-3.0, BR_Z + 1.2)]), -15.3, 15.3))
    for k, a in enumerate((40, 63, 86, 109, 132)):
        for j in range(15):
            y = -13.8 + 1.96 * j + (0.45 if k % 2 else -0.45)
            t = math.radians(a)
            p = (2.0 * math.cos(t), y, zc + 2.0 * math.sin(t))
            q = (7.3 * math.cos(t), y, zc + 7.3 * math.sin(t))
            m.append(_bar(p, q, 0.62) ^ box([-50, -50, BR_Z - 1.2], [50, 50, 50]))
    return union(m)


@solid
def tine_skid():
    """Spare tines in two banded layers, each with its shank, collar and paddle, beside a chest of wear plates and a pail of pins."""
    h = 2.2
    m = [_plank_skid(17.0, 32.8, h, plank=2.83)]
    def tine(x, y, z, f):
        w = lambda u: x + f * u
        return union([M.hull_points([(w(u), y + b, zz) for u, b, zz in ((-5.2, -0.6, z), (-5.2, 0.6, z), (2.4, -0.6, z), (2.4, 0.6, z), (-5.2, -0.45, z + 1.2), (-5.2, 0.45, z + 1.2), (2.4, -0.45, z + 1.2), (2.4, 0.45, z + 1.2))]),
                      M.hull_points([(w(u), y + b, zz) for u, b in ((2.2, 0.55), (2.2, -0.55), (4.0, 1.05), (4.0, -1.05), (5.4, 1.05), (5.4, -1.05)) for zz in (z, z + 0.85)]),
                      box([min(w(-1.9), w(-1.1)), y - 0.85, z], [max(w(-1.9), w(-1.1)), y + 0.85, z + 1.45])])
    for lay in range(3):
        for k in range(9):
            y = -15.0 + 2.3 * k + (0.0 if lay % 2 == 0 else 0.0)
            m.append(tine(-2.2, y, h - 0.01 + 1.22 * lay, 1 if (k + lay) % 2 else -1))
    m += [box([x - 0.45, -16.0, h - 0.01], [x + 0.45, 4.6, h + 4.0]) for x in (-5.8, 1.4)]
    m += [box([-7.6, 6.6, h - 0.01], [4.2, 15.6, h + 5.4]), box([-7.9, 6.3, h + 4.2], [4.5, 15.9, h + 4.8]), box([-7.3, 6.9, h + 5.3], [3.9, 15.3, h + 5.9])] + [box([x - 0.6, 6.2, h - 0.01], [x + 0.6, 16.0, h + 5.1]) for x in (-6.2, 2.8)]
    for y in (-12.6, -8.0, -3.4, 1.2, 9.0, 13.2):
        m += [M.cylinder(3.0, 1.55, 1.55, 28).translate([6.4, y, h - 0.01]), M.cylinder(0.4, 1.75, 1.75, 28).translate([6.4, y, h + 2.7]), M.cylinder(0.8, 1.3, 1.1, 28).translate([6.4, y, h + 2.9])]
    return union(m)


@solid
def power_skid():
    """The hydraulic power pack: an engine with its radiator and fan guard, the oil tank with filters and gauge, the pump drive and a valve bank."""
    h = TM_Z
    m = [_plank_skid(27.0, 32.8, h, plank=3.0)]
    # radiator with louvres at one end, then the engine under its cover, then pumps
    m += [box([-11.6, -15.6, h - 0.01], [1.2, -12.2, h + 12.6]), box([-12.0, -16.0, h + 11.9], [1.6, -11.8, h + 13.0]), M.cylinder(0.9, 1.0, 1.0, 20).translate([-8.0, -13.9, h + 12.9])]
    m += [M.hull_points([(x, y, z) for x in (-10.8, 0.4) for y, z in ((-15.55, h + 1.6 + 1.25 * k), (-15.55, h + 2.5 + 1.25 * k), (-16.05, h + 2.1 + 1.25 * k), (-16.05, h + 2.5 + 1.25 * k))]) for k in range(8)]
    m += [box([-9.4, -12.3, h - 0.01], [-1.0, 4.6, h + 5.2]), box([-8.6, -11.4, h + 5.1], [-1.8, 3.8, h + 9.4]), M.hull_points([(x, y, h + z) for y in (-10.8, 3.2) for x, z in ((-7.6, 9.3), (-2.8, 9.3), (-6.8, 11.0), (-3.6, 11.0))])]
    m += [box([-9.8, -10.6 + 3.6 * k, h + 2.0], [-9.3, -8.2 + 3.6 * k, h + 4.4]) for k in range(4)]
    m += [box([-7.6, -9.4 + 3.2 * k, h + 10.9], [-2.8, -8.0 + 3.2 * k, h + 11.5]) for k in range(4)]
    m += [M.cylinder(3.0, 0.95, 0.95, 24).translate([-5.2, 1.6, h + 10.9]), M.cylinder(0.5, 1.2, 1.2, 24).translate([-5.2, 1.6, h + 13.4])]
    m += [cyl_y(4.5, 7.6, -5.2, h + 3.4, 2.5, 40), along_y(keel(-5.2, h + 3.4, 2.5, h), 4.5, 7.6), cyl_y(7.5, 12.0, -5.2, h + 3.4, 1.7, 32), along_y(keel(-5.2, h + 3.4, 1.7, h), 7.5, 12.0), cyl_y(11.9, 13.0, -5.2, h + 3.4, 2.1, 32), along_y(keel(-5.2, h + 3.4, 2.1, h), 11.9, 13.0)]
    # the oil tank with its cover, filters and level gauge
    m += [box([4.0, -15.6, h - 0.01], [12.4, 4.6, h + 9.6]), box([3.7, -15.9, h + 9.5], [12.7, 4.9, h + 10.1])]
    m += [M.cylinder(2.4, 1.5, 1.5, 28).translate([8.2, y, h + 10.0]) for y in (-13.0, -8.8)] + [M.cylinder(0.6, 0.7, 0.7, 6).translate([8.2, y, h + 12.3]) for y in (-13.0, -8.8)] + [M.cylinder(1.0, 2.0, 2.0, 32).translate([8.2, -2.0, h + 10.0]), M.cylinder(0.7, 1.0, 1.0, 20).translate([8.2, -2.0, h + 10.9])]
    m += [M.hull_points([(x, y, h + z) for x, z in ((12.3, 1.6), (12.3, 7.6), (12.75, 2.1), (12.75, 7.6))for y in (yy - 0.5, yy + 0.5)]) for yy in (-12.6, -5.4, 1.8)]
    # valve bank with its spools and levers
    m += [box([3.0, 6.8, h - 0.01], [12.4, 15.4, h + 3.4])]
    for k in range(6):
        x = 4.0 + 1.5 * k
        m += [box([x - 0.55, 7.4, h + 3.3], [x + 0.55, 14.8, h + 5.2]), M.cylinder(0.8, 0.42, 0.42, 6).translate([x, 9.0, h + 5.1]), M.hull_points([(x + a, y, z) for a in (-0.42, 0.42) for y, z in ((12.4, h + 5.1), (13.6, h + 5.1), (13.3, h + 7.8), (14.1, h + 7.8))])]
    return union(m)


@solid
def clamp_skid():
    """The lift and line unit: a box frame with roller clamps for both rails, its two lift cylinders and the lining cylinder between them."""
    h = TM_Z
    m = [_plank_skid(22.0, 32.8, h, plank=2.75)]
    for s in (-1, 1):
        y = s * 9.4
        m += [box([-10.0, y - 1.5, h - 0.01], [10.0, y + 1.5, h + 5.6]), box([-10.2, y - 1.9, h + 5.0], [10.2, y + 1.9, h + 5.8])]
        for x in (-7.2, 7.2):                                                # the roller clamps, four to a rail
            for e in (-1, 1):
                yy = y + e * 3.2
                m += [M.cylinder(2.6, 1.7, 1.7, 32).translate([x, yy, h - 0.01]), M.batch_hull([M.cylinder(0.01, 1.7, 1.7, 32).translate([x, yy, h + 2.1]), M.cylinder(0.5, 2.15, 2.15, 32).translate([x, yy, h + 2.6])]), M.cylinder(3.4, 1.0, 1.0, 20).translate([x, yy, h + 2.9]), M.cylinder(0.6, 0.75, 0.75, 6).translate([x, yy, h + 6.2])]
                m.append(M.hull_points([(x + a, b, z) for a in (-0.9, 0.9) for b, z in ((y + e * 1.4, h + 1.6), (yy, h + 3.6), (yy, h + 5.4), (y + e * 1.4, h + 5.4))]))
        m += [M.cylinder(7.4, 1.75, 1.75, 32).translate([0, y, h + 5.7]), M.cylinder(0.8, 2.05, 2.05, 32).translate([0, y, h + 12.4]), M.cylinder(3.4, 0.9, 0.9, 20).translate([0, y, h + 13.1]), M.cylinder(0.9, 2.1, 2.1, 32).translate([0, y, h + 5.7])]
        m += [M.hull_points([(a, y + b, h + z) for a in (-0.7, 0.7) for b, z in ((-0.9, 16.4), (0.9, 16.4), (-0.6, 17.8), (0.6, 17.8))])]
        m += [bolt_z(x, y + e, h + 5.8, 0.36, 0.4) for x in (-9.2, -5.4, -3.4, 3.4, 5.4, 9.2) for e in (-1.2, 1.2)]
    m += [box([-9.6, -8.0, h - 0.01], [-6.6, 8.0, h + 3.4]), box([6.6, -8.0, h - 0.01], [9.6, 8.0, h + 3.4])]
    m += [cyl_y(-5.4, 3.0, 0, h + 2.3, 1.7, 32), along_y(keel(0, h + 2.3, 1.7, h), -5.4, 3.0), cyl_y(2.9, 7.6, 0, h + 2.3, 0.8, 20), along_y(keel(0, h + 2.3, 0.8, h), 2.9, 7.6), cyl_y(-8.0, -5.3, 0, h + 2.3, 1.1, 24), along_y(keel(0, h + 2.3, 1.1, h), -8.0, -5.3), cyl_y(2.3, 3.1, 0, h + 2.3, 2.0, 32) ^ box([-9, -9, h - 0.01], [9, 9, 99]), along_y(keel(0, h + 2.3, 2.0, h), 2.3, 3.1)]
    return union(m)


def scene_tamper():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 2.4
    Y = "Sunflower Yellow"
    for m, w, z, c in ((workhead_skid(), 25.0, TM_Z, Y), (workhead_skid(), 25.0, TM_Z, Y), (clamp_skid(), 22.0, TM_Z, Y), (power_skid(), 27.0, TM_Z, Y), (tine_skid(), 17.0, 2.2, "Titan Gray"), (broom_crate(), 15.9, BR_Z, "Black"), (plow_skid(), 27.0, TM_Z, Y)):
        _place(s, m, "Cocoa Brown", (z, c), x + w / 2, zd)
        x += w + 3.6
    return s


SCENES = {"catenary": scene_catenary, "tamper": scene_tamper}
