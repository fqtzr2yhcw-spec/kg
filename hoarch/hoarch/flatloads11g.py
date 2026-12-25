"""Flatcar loads: railroad freight (LOADS_FREIGHT.md): iron water main with its hydrants, valves and fittings; the scrap a wrecking crew sends
home. Same print rules as hoarch.flatloads11. Generic equipment: no maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads5b import _plank_skid, polar
from .flatloads10 import square_chain
from .flatloads11e import _rev_x, _wheel_flat
from .flatloads11f import _bar
from .locoengine import bolt_z, cyl_x, ext_z, rrect

# ================================================================== iron pipe: 16 in, 18 ft lengths, bell and spigot
WP_Z = 2.4
WP_R, WP_B = 2.55, 2.95      # barrel, bell
WP_L = 63.0
WP_P = 5.52                  # a bell beside a barrel, across and up
WP_N, WP_T = 6, 3


def _pipe(flip):
    X = WP_L / 2
    m = _rev_x([(-X, WP_R - 0.25), (-X + 0.5, WP_R), (X - 2.9, WP_R), (X - 2.3, WP_B), (X - 0.35, WP_B), (X, WP_B - 0.2)], 44)
    bore = M.cylinder(5, 2.0, 2.0, 36).rotate([0, 90, 0])
    m = m - _rev_x([(X - 1.3, 2.0), (X - 1.0, 2.38), (X + 1, 2.38)], 36) - bore.translate([X - 4.5, 0, 0]) - bore.translate([-X - 1.2, 0, 0])
    return m.rotate([0, 0, 180]) if flip else m


@solid
def pipe_stack():
    """Eighteen lengths of iron pipe in three tiers of six, bells and spigots turned about, on timber bearers with strips between the tiers."""
    h = WP_Z
    X = WP_L / 2
    m = [_plank_skid(WP_L + 0.6, 32.6, h, plank=3.0)]
    P = (_pipe(False), _pipe(True))
    for t in range(WP_T):
        z = h + WP_B + t * WP_P
        for i in range(WP_N):
            y = (i - (WP_N - 1) / 2) * WP_P
            f = (i + t) % 2
            m.append(P[f].translate([0, y, z]))
            base = h if t == 0 else z - WP_P
            for xa, xb, r in ((-X + (3.2 if f else 0.5), X - (0.5 if f else 3.2), WP_R),) + (((-X + 0.3, -X + 2.4, WP_B),) if f else ((X - 2.4, X - 0.3, WP_B),)):
                c = keel(0.0, z, r, h) if t == 0 else keel(0.0, z, r, z - WP_P + WP_R * 0.8)
                m.append(along_x(c, xa, xb).translate([0, y, 0]) - (M.cylinder(200, 2.36, 2.36, 36).rotate([0, 90, 0]).translate([-100, y, z - WP_P]) if t else M()))
        if t:
            m += [box([x - 0.8, -WP_P * 2.5, z - WP_P / 2 - 0.55], [x + 0.8, WP_P * 2.5, z - WP_P / 2 + 0.55]) for x in (-20.0, 0.0, 20.0)]
    for s in (-1, 1):                                                        # wedges nailed at the bottom tier
        m += [M.hull_points([(x + d, s * y, z) for d in (-0.9, 0.9) for y, z in ((15.2, h - 0.01), (16.3, h - 0.01), (16.25, h + 1.6), (16.3, h + 1.6))]) for x in (-24.0, -12.0, 12.0, 24.0)]
    return union(m)


@solid
def pipe_stakes():
    """A pair of side stakes with the wires over the top and the block they pull down on. Prints flat."""
    H = WP_Z + WP_B * 2 + 2 * WP_P
    t = 1.7
    q = [ext_z(rrect(*sorted((s * 16.9, s * 18.6))[:1], 0.0, sorted((s * 16.9, s * 18.6))[1], H + 1.6, 0.25), 0, t) for s in (-1, 1)]
    q += [ext_z(rrect(-17.2, H + 0.2, 17.2, H + 1.3, 0.2), 0, 1.1), ext_z(rrect(-15.6, H + 0.02, 15.6, H + 0.6, 0.15), 0, t)]
    for s in (-1, 1):
        q += [ext_z(rrect(s * 17.75 - 1.1, z, s * 17.75 + 1.1, z + 0.45, 0.1), 0, t + 0.25) for z in (H - 0.6, H + 0.1, H + 0.8)]
    return union(q)


HY_Z = 2.2


@solid
def hydrant_skid():
    """Fifteen fire hydrant heads on their breakaway flanges: fluted barrels, two hose nozzles and the pumper nozzle with their caps and chains'
    lugs, bonnets with bolts and the operating nut."""
    h = HY_Z
    m = [_plank_skid(23.0, 32.6, h, plank=2.88)]
    def hyd():
        q = [M.cylinder(0.75, 1.95, 1.95, 32), M.cylinder(0.65, 1.95, 1.95, 32).translate([0, 0, 0.95]), M.cylinder(1.0, 1.7, 1.7, 32).translate([0, 0, 0.3]), M.cylinder(8.0, 1.3, 1.3, 28)]
        q += [bolt_z(*polar(1.6, a), 1.6, 0.26, 0.35) for a in range(0, 360, 45)]
        q += [M.cylinder(5.0, 0.24, 0.24, 8).translate([*polar(1.25, a), 1.5]) for a in range(0, 360, 30)]
        q += [M.batch_hull([M.cylinder(0.01, 1.3, 1.3, 28).translate([0, 0, 7.0]), M.cylinder(0.02, 1.8, 1.8, 28).translate([0, 0, 7.5])]), M.cylinder(0.7, 1.8, 1.8, 28).translate([0, 0, 7.5])]
        q += [bolt_z(*polar(1.5, a + 22), 8.2, 0.24, 0.3) for a in range(0, 360, 45)]
        q += [M.batch_hull([M.cylinder(0.01, 1.3, 1.3, 28).translate([0, 0, 8.15]), M.cylinder(0.01, 1.05, 1.05, 28).translate([0, 0, 9.0]), M.cylinder(0.01, 0.55, 0.55, 28).translate([0, 0, 9.6])]), M.cylinder(1.0, 0.42, 0.42, 5).translate([0, 0, 9.5])]
        for a, r, L, zc in ((0, 1.0, 2.3, 4.9), (90, 0.72, 2.2, 5.3), (270, 0.72, 2.2, 5.3)):
            n = [cyl_x(0, L - 0.55, 0, zc, r - 0.12, 24), cyl_x(L - 0.6, L + 0.15, 0, zc, r + 0.12, 8), cyl_x(L + 0.1, L + 0.5, 0, zc, 0.36, 5), along_x(keel(0, zc, r + 0.12, zc - r * 1.414 - 0.18), 0, L + 0.15)]
            n.append(M.hull_points([(x, y, z) for x, z in ((0.0, zc - r * 1.4 - 0.1), (L + 0.15, zc - r * 1.4 - 0.1), (0.0, zc - r * 1.4 - 2.2), (1.2, zc - r * 1.4 - 1.05)) for y in (-0.25, 0.25)]))
            q += [k.rotate([0, 0, a]) for k in n]
        return union(q)
    H = hyd()
    for i in range(3):
        for j in range(5):
            x, y = -7.4 + 7.2 * i, -13.0 + 6.5 * j
            m.append(H.translate([x, y, h - 0.01]))
    m += [box([x - 0.45, -16.0, h - 0.01], [x + 0.45, 16.0, h + 0.9]) for x in (-3.8 + 0.6, 3.4 + 0.6)]
    return union(m)


@solid
def fitting_skid():
    """Gate valves with flanged bodies, bonnets and square nuts; quarter bends, tees and reducers lying flat with their bolt holes; a crate of glands."""
    h = HY_Z
    m = [_plank_skid(27.0, 32.6, h, plank=3.0)]
    def valve():
        zc, r = 2.35, 2.35
        q = [cyl_y(-1.75, 1.75, 0, zc, 1.75, 32), along_y(keel(0, zc, 1.75, 0), -1.75, 1.75)]
        for s in (-1, 1):
            ya, yb = sorted((s * 1.7, s * 2.4))
            q += [cyl_y(ya, yb, 0, zc, r, 40) ^ box([-9, -9, 0], [9, 9, 99]), along_y(keel(0, zc, r, 0), ya, yb)] + [cyl_y(*sorted((s * 2.35, s * 2.7)), 1.85 * math.cos(math.radians(a)), zc + 1.85 * math.sin(math.radians(a)), 0.27, 6) for a in (-30, 0, 30, 60, 90, 120, 150, 180, 210)]
            q.append(cyl_y(*sorted((s * 2.35, s * 2.62)), 0, zc, 1.3, 28))
        q += [M.cylinder(3.2, 1.35, 1.35, 28).translate([0, 0, zc + 0.6]), M.batch_hull([M.cylinder(0.01, 1.35, 1.35, 28).translate([0, 0, zc + 2.1]), M.cylinder(0.02, 1.9, 1.9, 28).translate([0, 0, zc + 2.65])]), M.cylinder(0.75, 1.9, 1.9, 28).translate([0, 0, zc + 2.65])]
        q += [bolt_z(*polar(1.62, a), zc + 3.4, 0.24, 0.3) for a in range(0, 360, 45)]
        q += [M.batch_hull([M.cylinder(0.01, 1.3, 1.3, 28).translate([0, 0, zc + 3.35]), M.cylinder(0.02, 0.75, 0.75, 28).translate([0, 0, zc + 4.9])]), M.cylinder(1.3, 0.72, 0.72, 20).translate([0, 0, zc + 4.8]), box([-0.55, -0.55, zc + 6.0], [0.55, 0.55, zc + 7.1])]
        return union(q)
    V = valve()
    for i in range(2):
        for j in range(5):
            m.append(V.translate([-10.4 + 5.6 * i, -12.9 + 6.45 * j, h - 0.01]))
    def flange(x, y, a, r=2.3, w=0.75):                                      # a flange standing on edge, its face toward angle a
        f = [cyl_x(-w, 0, 0, r * 0.86, r, 36) ^ box([-9, -9, 0], [9, 9, 99]), along_x(keel(0, r * 0.86, r, 0), -w, 0), cyl_x(-0.1, 0.22, 0, r * 0.86, 1.35, 28) - cyl_x(-0.3, 1, 0, r * 0.86, 0.95, 24)]
        f += [cyl_x(-0.1, 0.3, 1.8 * math.cos(math.radians(b)), r * 0.86 + 1.8 * math.sin(math.radians(b)), 0.26, 6) for b in (-15, 25, 65, 115, 155, 195)]
        return union(f).rotate([0, 0, a]).translate([x, y, 0])
    zc, rb = 2.3 * 0.86, 1.55
    def run(pts):                                                            # a round body along a path, on its keel
        q = []
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            q.append(M.hull_points([(x + rb * math.cos(t) * -(y1 - y0) / math.hypot(x1 - x0, y1 - y0), y + rb * math.cos(t) * (x1 - x0) / math.hypot(x1 - x0, y1 - y0), zc + rb * math.sin(t)) for x, y in ((x0, y0), (x1, y1)) for t in np.linspace(0, 2 * math.pi, 28, endpoint=False)] ))
            n = (-(y1 - y0) / math.hypot(x1 - x0, y1 - y0), (x1 - x0) / math.hypot(x1 - x0, y1 - y0))
            q.append(M.hull_points([(x + n[0] * e, y + n[1] * e, z) for x, y in ((x0, y0), (x1, y1)) for e, z in ((-rb * 0.7, zc - rb * 0.7), (rb * 0.7, zc - rb * 0.7), (-rb * 0.55, 0.0), (rb * 0.55, 0.0))]))
        return q
    bend = union(run([(4.2 * math.sin(a), 4.2 * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2, 7)]) + [flange(-0.6, 0, 180), flange(4.2, 4.8, 90)] + run([(-0.4, 0), (0.1, 0)]) + run([(4.2, 4.1), (4.2, 4.6)]))
    tee = union(run([(-3.4, 0), (3.4, 0)]) + run([(0, 0), (0, 3.0)]) + [flange(-3.4, 0, 180), flange(3.4, 0, 0), flange(0, 3.0, 90)])
    for x, y, a, f in ((4.0, -13.2, 0, bend), (10.6, -3.9, 180, bend), (5.4, 1.6, 0, tee), (9.0, 11.2, 180, tee)):
        m.append(f.rotate([0, 0, a]).translate([x, y, h - 0.01]))
    m += [box([0.6, 12.6, h - 0.01], [12.8, 16.0, h + 2.6]), box([0.3, 12.3, h + 1.7], [13.1, 16.2, h + 2.2])]
    return union(m)


def scene_watermain():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 1.8
    for k in range(2):
        _place(s, pipe_stack(), "Cocoa Brown", (WP_Z, "Black"), x + (WP_L + 0.6) / 2, zd)
        for dx in (12.6, WP_L - 12.0):
            F._put(s, "Cocoa Brown", pipe_stakes().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x + dx - 0.85, 0, zd]))
        x += WP_L + 0.6 + 1.6
    _place(s, hydrant_skid(), "Cocoa Brown", (HY_Z, "Red"), x + 11.5, zd)
    x += 23.0 + 1.4
    _place(s, fitting_skid(), "Cocoa Brown", (HY_Z, "Cobalt Blue"), x + 13.5, zd)
    return s


# ================================================================== the wreck
WK_Z = 2.2


def _torn(pts, seed, amp=1.0, step=2.2):
    """Make the marked runs of an outline ragged: (x, y, torn to the next point)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, (x, y, torn) in enumerate(pts):
        x1, y1, _ = pts[(i + 1) % len(pts)]
        out.append((x, y))
        if torn:
            L = math.hypot(x1 - x, y1 - y)
            n = max(2, int(L / step))
            nx, ny = -(y1 - y) / L, (x1 - x) / L
            for k in range(1, n):
                t = (k + rng.uniform(-0.25, 0.25)) / n
                a = amp * rng.uniform(0.3, 1.0) * (1 if k % 2 else -1)
                out.append((x + (x1 - x) * t + nx * a, y + (y1 - y) * t + ny * a))
    return out


def _post(x, ya, yb, z, w=1.7, h=0.75):
    """A pressed hat post on a panel, along y."""
    return M.hull_points([(x + a, y, z + b) for y, e in ((ya, 0.5), (yb, 0.5)) for a, b in ((-w / 2, -0.02), (w / 2, -0.02))] + [(x + a, y, z + h) for y in (ya + 0.4, yb - 0.4) for a in (-w / 2 + 0.35, w / 2 - 0.35)])


def _rivets(x0, y0, x1, y1, z, p=1.25):
    n = max(1, int(math.hypot(x1 - x0, y1 - y0) / p))
    return [M.cylinder(0.24, 0.27, 0.2, 8).translate([x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, z - 0.02]) for k in range(n + 1)]


def _panel(P, bits, th=0.9):
    """A cut panel lying flat, z 0 up: the plate with whatever is on it, trimmed to its torn outline."""
    cs = poly(P)
    return ext_z(cs, 0.0, th) + (union(bits) ^ ext_z(cs.offset(-0.25), 0.0, 9.0))


def _fold_up(m, xc, a, ya, yb, x1, drop=0.0):
    """Bend a flat panel up along the line x = xc by ``a`` degrees; the raised end is packed from below, the packing set back at 45 degrees."""
    keep, up = m.split_by_plane((-1.0, 0, 0), -xc)
    up = up.translate([-xc, 0, 0]).rotate([0, -a, 0]).translate([xc, 0, 0])
    t = math.radians(a)
    L = x1 - xc - 0.6
    H = L * math.sin(t) + drop
    xe = xc + L * math.cos(t)
    pack = M.hull_points([(xc - 0.8, y, z) for y in (ya, yb) for z in (0.05 - drop, 0.4)] + [(xe, y, H - drop + 0.3) for y in (ya, yb)] + [(xe - H, y, -drop) for y in (ya + min(H, 5), yb - min(H, 5))])
    return union([keep, up, pack])


@solid
def wreck_side():
    """A boxcar's side cut up with torches and stacked: three panels with their hat posts, plate seams and rivets, the side sill, the ladder, and half a
    door on top with its ribs, its free end folded up."""
    h = WK_Z
    m = [_plank_skid(57.0, 31.0, h, plank=3.0)]
    def plate(X, Y, seed, posts, sill=True, ladder=False):
        P = _torn([(-X, -Y, False), (X, -Y, True), (X, Y, False), (-X, Y, True)], seed, 0.55, 2.6)
        z = 0.88
        b = [_post(x, -Y + 1.6, Y - 1.0, z) for x in posts]
        for x in posts:
            b += _rivets(x - 1.25, -Y + 1.8, x - 1.25, Y - 1.2, z + 0.02) + _rivets(x + 1.25, -Y + 1.8, x + 1.25, Y - 1.2, z + 0.02)
        if sill:
            b += [box([-X - 1, -Y - 1, z], [X + 1, -Y + 1.3, z + 0.9]), box([-X - 1, Y - 0.9, z], [X + 1, Y + 1, z + 0.6])]
        b += _rivets(-X, 0.6, X, 0.6, z + 0.02)
        if ladder:
            x = posts[0] + 4.3
            b += [box([x + s * 2.0 - 0.35, -Y + 2, z], [x + s * 2.0 + 0.35, Y - 2, z + 0.9]) for s in (-1, 1)] + [box([x - 2.0, y - 0.3, z], [x + 2.0, y + 0.3, z + 0.75]) for y in np.arange(-Y + 3.2, Y - 2.4, 2.3)]
        return _panel(P, b)
    lay = 0.88 + 0.75
    m.append(plate(28.0, 15.8, 2, (-24.6, -16.0, -7.4, 1.2, 9.8, 18.4), ladder=True).translate([0, 0, h - 0.01]))
    q = plate(20.5, 13.0, 5, (-12.0, -3.4, 5.2, 13.8))
    m += [q.rotate([0, 0, -7]).translate([6.2, 0.6, h + lay]), box([-18.6, -11.4, -1.0], [18.6, 11.4, 0.2]).rotate([0, 0, -7]).translate([6.2, 0.6, h + lay])]
    # half the door, folded
    X, Y = 11.4, 11.8
    P = _torn([(-X, -Y, False), (X, -Y, True), (X, Y, False), (-X, Y, False)], 9, 0.8, 2.4)
    z = 0.88
    b = [box([-X, -Y, z], [-X + 1.1, Y, z + 0.5]), box([-X, -Y, z], [X, -Y + 1.0, z + 0.5]), box([-X, Y - 1.0, z], [X, Y, z + 0.5]), box([-X, -0.5, z], [X, 0.5, z + 0.5])]
    b += [M.hull_points([(x, y + a, z + c) for x, k in ((-X + 1.8, 1.0), (X, 1.0)) for a, c in ((-0.75, -0.02), (0.75, -0.02), (-0.3, 0.6), (0.3, 0.6))]) for y in (-9.4, -7.2, -5.0, -2.8, 2.8, 5.0, 7.2, 9.4)]
    b += [box([-X + 0.2, -3.4, z], [-X + 1.6, 3.0, z + 1.1])]
    door = _fold_up(_panel(P, b), 2.0, 24.0, -10.6, 10.6, X, 0.6)
    m += [door.rotate([0, 0, 9]).translate([9.0, -0.6, h + 2 * lay]), box([-10.4, -10.8, -1.0], [2.4, 10.8, 0.2]).rotate([0, 0, 9]).translate([9.0, -0.6, h + 2 * lay])]
    return union(m)


@solid
def wreck_end():
    """The same car's end, stove in: its lower half flat under the ribs, the upper half bent up along a crease, the corner post torn loose, and the hand
    brake's wheel and housing still bolted on."""
    from .flatloads11d import _rib
    h = WK_Z
    m = [_plank_skid(34.0, 31.0, h, plank=2.84)]
    P = _torn([(-16.6, -15.8, False), (16.4, -15.8, True), (16.4, 15.8, False), (-16.6, 15.8, True)], 4, 0.7, 2.6)
    z = 0.88
    b = [_rib(-14.4, 14.4, -x, z, 2.3, 0.95, "y", 3.6) for x in (-13.8, -10.2, -6.6, 5.4, 9.0, 12.6)]
    b += [_rib(*sorted((s * 14.8, s * 8.6)), -x, z, 1.1, 0.55, "y", 2.4) for x in (-12.0, -8.4, 7.2, 10.8) for s in (-1, 1)]
    b += [box([-4.6, -15.8, z], [-3.4, 15.8, z + 0.35])] + _rivets(-4.0, -15, -4.0, 15, z + 0.35) + [box([-17, s * 15.1 - 0.7, z], [17, s * 15.1 + 0.7, z + 0.45]) for s in (-1, 1)]
    end = _fold_up(_panel(P, b), 1.6, 19.0, -14.2, 14.2, 16.4)
    m.append(end.translate([0, 0, h - 0.01]))
    # the brake: housing, wheel on its hub
    c = (-1.1, -8.4)
    zz = h + z
    m += [box([c[0] - 1.6, c[1] - 1.8, zz - 0.2], [c[0] + 1.6, c[1] + 1.8, zz + 1.7]), M.cylinder(2.4, 0.62, 0.62, 16).translate([*c, zz])]
    zw = zz + 2.9
    m += [union([M.revolve(poly([(2.2, 0), (2.9, 0), (2.9, 0.7), (2.2, 0.7)]), 48), M.batch_hull([M.cylinder(0.02, 2.9, 2.9, 48), M.cylinder(0.02, 1.0, 1.0, 48).translate([0, 0, -1.9])]), M.cylinder(0.9, 0.8, 0.8, 16)] + [box([-2.5, -0.33, -0.02], [2.5, 0.33, 0.6]).rotate([0, 0, a]) for a in (10, 70, 130)]).translate([*c, zw])]
    # the corner post, torn loose and dropped across the lower half
    m.append(union([M.hull_points([(x, y, q) for x, y, q in [(a, b, 0.0) for a in (-1.1, 1.1) for b in (-11.0, 11.0)] + [(a, b, 1.9) for a in (-0.7, 0.7) for b in (-11.0, 11.0)]])]).rotate([0, 0, 24]).translate([-9.6, 3.6, zz - 0.1]))
    return union(m)


def _sideframe():
    """A cast truck side frame lying on its back, 29 mm long: arched top, spring opening, journal jaws, ribs."""
    out = poly([(-14.4, 1.0), (-13.8, 4.4), (-10.4, 5.4), (-6.0, 7.4), (6.0, 7.4), (10.4, 5.4), (13.8, 4.4), (14.4, 1.0), (12.6, 1.0), (12.2, 2.9), (8.6, 2.9), (8.2, 0.6), (4.4, -1.6), (-4.4, -1.6), (-8.2, 0.6), (-8.6, 2.9), (-12.2, 2.9), (-12.6, 1.0)])
    hole = cs_union([rrect(-3.3, -0.2, 3.3, 5.2, 0.6), poly([(4.8, 1.0), (7.4, 2.8), (5.0, 5.2)]), poly([(-4.8, 1.0), (-7.4, 2.8), (-5.0, 5.2)])])
    rib = cs_union([rrect(-6.4, 6.2, 6.4, 7.4, 0.2), poly([(6.2, 7.4), (10.6, 5.4), (10.0, 4.4), (5.8, 6.3)]), poly([(-6.2, 7.4), (-10.6, 5.4), (-10.0, 4.4), (-5.8, 6.3)]), rrect(-4.6, -1.6, 4.6, -0.6, 0.2)])
    q = [ext_z(out - hole, 0, 1.7), ext_z(rib, 1.6, 2.3)]
    for s in (-1, 1):
        q += [ext_z(rrect(*sorted((s * 9.0, s * 11.8))[:1], 2.9, sorted((s * 9.0, s * 11.8))[1], 4.9, 0.3), 1.6, 2.6)]
    return union(q)


@solid
def wreck_trucks():
    """What is left of two trucks: a whole side frame and a snapped one, a bolster under a wheelset with a bent axle, loose springs."""
    h = WK_Z
    m = [box([-18.5, -16.3, 0], [18.5, 16.3, h])]
    m[0] -= union([box([-18.6, -17, h - 0.25], [-18.4, 17, h + 1])] + [box([-18.5 + 3.08 * k - 0.11, -17, h - 0.25], [-18.5 + 3.08 * k + 0.11, 17, h + 1]) for k in range(1, 12)])
    S = _sideframe()
    m.append(S.rotate([0, 0, 8]).translate([-2.4, -13.2, h - 0.01]))
    cut = ext_z(poly([(-40, -40), (1.2, -40), (0.2, -1), (1.8, 2), (0.6, 5), (2.0, 7), (1.0, 40), (-40, 40)]), -5, 9)
    m += [(S ^ cut).rotate([0, 0, 12]).translate([-3.0, 9.4, h - 0.01]), (S - cut).rotate([0, 0, -32]).translate([2.4, 11.6, h - 0.01])]
    # bolster, then the wheelset over it
    m += [M.hull_points([(x, -2.2 + y, z) for x, y, z in [(s * 13.0, b, h - 0.01) for s in (-1, 1) for b in (-2.0, 2.0)] + [(s * 13.0, b, h + 1.5) for s in (-1, 1) for b in (-2.0, 2.0)] + [(s * 5.0, b, h + 2.3) for s in (-1, 1) for b in (-2.0, 2.0)]]).rotate([0, 0, 4])]
    R, zc = 4.8, h + 4.8 * math.sqrt(0.5)
    W = _wheel_flat(False).scale([R / 5.25, R / 5.25, 1.0])
    for x, a, f in ((-8.4, 9, 1), (8.2, -7, -1)):
        w = W.rotate([0, 90 * f, 0]).rotate([0, 0, a]).translate([x, 1.0, zc])
        m.append(w ^ box([-99, -99, h - 0.4], [99, 99, 99]))
    pts = [(-12.6, 0.2, 0), (-8.4, 1.0, 0), (0.0, 2.0, 0), (8.2, 1.0, 0), (12.6, 0.4, 0)]
    for a, b, r in zip(pts, pts[1:], (0.95, 1.15, 1.15, 0.95)):
        m.append(_bar((a[0], a[1], zc), (b[0], b[1], zc), r, h - 0.01))
    for x, y in ((15.6, -13.0), (15.2, -8.8), (11.8, -14.2), (-16.4, 2.6), (15.8, 3.6), (-15.6, -4.8)):                                     # springs, stood up
        m += [M.cylinder(3.1, 1.15, 1.15, 28).translate([x, y, h - 0.01])] + [M.batch_hull([M.cylinder(0.02, 1.2, 1.2, 28).translate([x, y, h + 0.7 * k]), M.cylinder(0.02, 1.55, 1.55, 28).translate([x, y, h + 0.7 * k + 0.28]), M.cylinder(0.02, 1.2, 1.2, 28).translate([x, y, h + 0.7 * k + 0.62])]) for k in range(4)]
    return union(m)


@solid
def bent_rail():
    """Seven lengths of rail, kinked where the cars went over, chained side by side with their joint bars and tie plates still on some."""
    h = WK_Z
    m = [_plank_skid(48.0, 32.0, h, plank=3.0)]
    soft = lambda u, w: np.mean([max(0.0, 1 - abs(u + e) / w) for e in np.linspace(-1.6, 1.6, 9)])                       # a kink, rounded a little
    bend = lambda x, A, c: A * (soft(x - c, 9.0) - 0.7 * soft(x - c - 15.5, 6.5))
    for k in range(7):
        y0, A, c = -11.4 + 3.55 * k, 2.4 + 0.5 * k, -11.0 + 1.3 * k
        xa, xb = -23.0 + (k * 1.7) % 4.1, 23.4 - (k * 2.3) % 4.7
        xs = np.linspace(xa, xb, 44)
        ys = [y0 + bend(x, A, c) for x in xs]
        for i in range(len(xs) - 1):
            seg = ((xs[i], ys[i]), (xs[i + 1], ys[i + 1]))
            for part in ([(-0.85, 0.0), (0.85, 0.0), (0.85, 0.3), (-0.85, 0.3)], [(-0.85, 0.29), (0.85, 0.29), (0.34, 0.6), (-0.34, 0.6)], [(-0.34, 0.55), (0.34, 0.55), (0.34, 1.4), (-0.34, 1.4)], [(-0.34, 1.35), (0.34, 1.35), (0.5, 1.55), (-0.5, 1.55)], [(-0.5, 1.54), (0.5, 1.54), (0.5, 2.2), (-0.5, 2.2)]):
                m.append(M.hull_points([(x, y + a, h - 0.01 + z) for x, y in seg for a, z in part]))
        if k in (0, 2, 5):                                                   # joint bars at one end, with their bolts
            e = 1 if k != 2 else -1
            xj = (xb - 2.4) if e > 0 else (xa + 2.4)
            y = y0 + bend(xj, A, c)
            m += [box([xj - 2.2, y - 0.8, h - 0.01], [xj + 2.2, y + 0.8, h + 1.45])]
        if k in (1, 3, 4, 6):
            for x in (-16.0 + 3 * k % 5, 4.0 - k, 17.0):
                y = y0 + bend(x, A, c)
                m.append(box([x - 1.1, y - 1.7, h - 0.01], [x + 1.1, y + 1.7, h + 0.45]))
    return union(m)


TB_Z = 9.0


@solid
def scrap_tub():
    """A steel scrap tub, ribbed and heaped: hoses, rods, brake beams, couplers' knuckles, plate and springs."""
    m = [box([-11.6, -16.0, 0], [11.6, 16.0, TB_Z])]
    m += [box([-12.2, -16.4, z0], [12.2, 16.4, z1]) for z0, z1 in ((0.0, 1.4),)]
    m += [M.hull_points([(x, y, z) for x, y, z in [(a, b, TB_Z - 1.6) for a in (-11.6, 11.6) for b in (-16.0, 16.0)] + [(a, b, TB_Z - 1.0) for a in (-12.2, 12.2) for b in (-16.4, 16.4)] + [(a, b, TB_Z) for a in (-12.2, 12.2) for b in (-16.4, 16.4)]])]
    for s in (-1, 1):
        m += [box([*sorted((s * 11.5, s * 12.1))[:1], y - 0.6, 0], [sorted((s * 11.5, s * 12.1))[1], y + 0.6, TB_Z - 1.2]) for y in (-13.0, -6.5, 0.0, 6.5, 13.0)]
        m += [box([x - 0.6, *sorted((s * 15.9, s * 16.4))[:1], 0], [x + 0.6, sorted((s * 15.9, s * 16.4))[1], TB_Z - 1.2]) for x in (-9.0, -3.0, 3.0, 9.0)]
    m = [union(m) - box([-11.0, -15.2, TB_Z - 0.8], [11.0, 15.2, TB_Z + 1])]
    rng = np.random.default_rng(12)
    zf = TB_Z - 0.85
    heap = lambda x, y: 3.6 * max(0.0, 1 - (x / 12.5) ** 2) * max(0.0, 1 - (y / 17.5) ** 2)
    m.append(M.hull_points([(x, y, zf + heap(x, y) * 0.8 - 0.1) for x in np.linspace(-10.6, 10.6, 9) for y in np.linspace(-14.8, 14.8, 11)] + [(x, y, zf) for x in (-10.9, 10.9) for y in (-15.1, 15.1)]))
    for k in range(46):
        x, y, a = rng.uniform(-8.5, 8.5), rng.uniform(-12.5, 12.5), rng.uniform(0, 180)
        z = zf + heap(x, y)
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        kind = k % 6
        if kind in (0, 1, 2):                                                # rods and pipes
            L = rng.uniform(2.6, 5.2)
            p, q = np.array([x, y]) - d * L, np.array([x, y]) + d * L
            p, q = [np.clip(v, (-10.4, -14.6), (10.4, 14.6)) for v in (p, q)]
            m.append(_bar((*p, zf + heap(*p) + 0.35 + rng.uniform(0, 0.8)), (*q, zf + heap(*q) + 0.35 + rng.uniform(0, 0.8)), rng.uniform(0.36, 0.6), zf - 0.02))
        elif kind == 3:                                                      # plates
            w, l = rng.uniform(1.4, 2.4), rng.uniform(2.0, 3.4)
            t = rng.uniform(0.3, 1.4)
            m.append(M.hull_points([(e * w, f * l, zz) for e in (-1, 1) for f in (-1, 1) for zz in (0.0, z - zf + 0.5 + (t if e > 0 else 0))]).rotate([0, 0, a]).translate([np.clip(x, -7, 7), np.clip(y, -11, 11), zf]))
        elif kind == 4:                                                      # springs and brake shoes
            m += [M.cylinder(z - zf + 1.6, 1.0, 1.0, 20).translate([x, y, zf]), M.cylinder(0.4, 1.3, 1.3, 20).translate([x, y, z + 0.9])]
        else:                                                                # knuckles: a hooked block
            m.append(ext_z(poly([(-1.8, -1.0), (0.6, -1.2), (1.9, 0.0), (1.7, 1.5), (0.7, 1.7), (0.6, 0.5), (-0.5, 0.4), (-1.8, 1.0)]), 0, z - zf + 1.5).rotate([0, 0, a]).translate([x, y, zf]))
    return union(m)


@solid
def wreck_chain():
    return square_chain(15.95, WK_Z + 4.45)


def scene_wreck():
    L = ft(61.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 1.6
    _place(s, wreck_side(), "Cocoa Brown", (WK_Z, "Mistletoe Green"), x + 28.5, zd)
    for dx in (9.4, 24.6):
        F._put(s, "Black", wreck_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x + dx, 0, zd]))
    x += 58.6
    _place(s, wreck_trucks(), "Cocoa Brown", (WK_Z, "Titan Gray"), x + 18.5, zd)
    x += 38.2
    _place(s, wreck_end(), "Cocoa Brown", (WK_Z, "Mistletoe Green"), x + 17.0, zd)
    x += 35.2
    _place(s, bent_rail(), "Cocoa Brown", (WK_Z, "Dark Brown"), x + 24.0, zd)
    x += 49.6
    _place(s, scrap_tub(), "Sunflower Yellow", (TB_Z, "Dark Brown"), x + 12.2, zd)
    return s


SCENES = {"watermain": scene_watermain, "wreck": scene_wreck}
