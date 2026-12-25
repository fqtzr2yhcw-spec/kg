"""Flatcar loads: railroad freight for the tank car builder and the wheel shop (LOADS_FREIGHT.md): a new tank in its cradles with its stub
sills and fittings; wheels, axles and roller bearings from the foundry. Same print rules as hoarch.flatloads11. Generic equipment."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads5b import _plank_skid, polar
from .locoengine import bolt_z, cyl_x, ext_z, rrect


def _rev_x(prof, seg=128):
    """Turn an (x, r) profile about the x axis."""
    lo, hi = prof[0][0], prof[-1][0]
    cs = poly([(0.0, lo)] + [(r, x) for x, r in prof] + [(0.0, hi)])
    return M.revolve(cs, seg).rotate([0, 90, 0])


# ================================================================== the tank: 9 ft 11 across, 41 ft over the heads
TK_R = 17.3
TK_L = 143.0
TK_HD = 8.6                  # depth of a 2:1 dished head
TK_CR = (-60.0, 60.0)        # the saddles, clear of the pads and the outlet
TK_UP = 3.6                  # the tank's bottom above the deck
TK_SEAMS = (-44.0, -15.0, 15.0, 44.0)


def _tank():
    X = TK_L / 2
    prof = [(-X + TK_HD * (1 - math.sin(t)), TK_R * math.cos(t)) for t in np.linspace(math.pi / 2 - 0.05, 0, 22)]
    prof += [(-x, r) for x, r in prof[::-1]]
    prof = [(-X, prof[0][1] * 0.6)] + prof + [(X, prof[-1][1] * 0.6)]
    m = [_rev_x(prof, 160)]
    m += [_rev_x([(x - 0.45, TK_R - 0.05), (x - 0.2, TK_R + 0.17), (x + 0.2, TK_R + 0.17), (x + 0.45, TK_R - 0.05)], 160) for x in (*TK_SEAMS, -X + TK_HD, X - TK_HD)]
    return m


def _half(m):
    """The upper half of a body on the axis z = 0, hollowed with a 45 degree roof between bulkheads, so it prints flat side down."""
    c = TK_R - 3.1
    X = TK_L / 2 - TK_HD - 1.0
    cav = [along_x(poly([(-c, -1.0), (c, -1.0), (c, 0.0), (0.4, c - 0.4), (-0.4, c - 0.4), (-c, 0.0)]), a, b) for a, b in ((-X, -36.5), (-33.5, -1.5), (1.5, 33.5), (36.5, X))]
    return (m ^ box([-200, -200, 0], [200, 200, 200])) - union(cav)


def _on_top(x, r, h, a=0.0):
    """A round boss standing on the tank ``a`` degrees off the top, from inside the shell to ``h`` above it."""
    return M.cylinder(TK_R + h - 12.0, r, r, 40).translate([0, 0, 12.0]).rotate([a, 0, 0]).translate([x, 0, 0])


@solid
def tank_top():
    """Upper half of the tank: seams, the manway with its hinged cover and eye bolts, the fittings plate with its valves, a safety
    valve, lifting lugs, and the brackets for the platform and ladders."""
    m = _tank()
    z = TK_R
    # manway
    m += [_on_top(0, 3.3, 1.7), _on_top(0, 4.1, 2.1), M.batch_hull([M.cylinder(0.01, 3.9, 3.9, 48).translate([0, 0, z + 2.05]), M.cylinder(0.01, 3.4, 3.4, 48).translate([0, 0, z + 2.9]), M.cylinder(0.01, 1.4, 1.4, 48).translate([0, 0, z + 3.4])])]
    for a in range(0, 360, 45):
        x, y = polar(3.75, a + 22.5)
        m += [M.cylinder(1.6, 0.5, 0.5, 12).translate([x, y, z + 1.6]), M.cylinder(0.5, 0.72, 0.72, 6).translate([x, y, z + 2.75])]
    m += [box([-1.2, 3.2, z - 1.0], [1.2, 5.3, z + 2.6]), cyl_x(-1.5, 1.5, 4.9, z + 2.3, 0.6, 16), box([-1.5, 4.3, z - 1.2], [1.5, 5.5, z + 2.3])]
    # fittings plate with three valves, and the safety valve
    m += [_on_top(-9.6, 3.2, 1.2), _on_top(-9.6, 3.6, 0.8)] + [bolt_z(-9.6 + 3.05 * math.cos(math.radians(a)), 3.05 * math.sin(math.radians(a)), z + 1.2 - 0.0, 0.26, 0.35) for a in range(0, 360, 45)]
    for a, h in ((90, 2.6), (210, 2.0), (330, 2.3)):
        x, y = polar(1.6, a, (-9.6, 0))
        m += [M.cylinder(h, 0.72, 0.72, 20).translate([x, y, z + 1.0]), M.cylinder(0.6, 1.05, 1.05, 6).translate([x, y, z + 1.0 + h * 0.55]), M.cylinder(0.5, 0.9, 0.9, 20).translate([x, y, z + 1.0 + h - 0.1])]
    m += [_on_top(8.6, 1.9, 0.9), M.cylinder(2.6, 1.15, 1.15, 24).translate([8.6, 0, z + 0.7]), M.cylinder(0.7, 1.7, 1.7, 24).translate([8.6, 0, z + 1.9]), M.cylinder(0.6, 0.8, 0.8, 6).translate([8.6, 0, z + 3.2])]
    # platform brackets, ladder clips at the sides, lifting lugs
    for x in (-17.0, 17.0):
        for a in (-24, 24):
            m.append(box([x - 1.0, -0.8, z - 0.6], [x + 1.0, 0.8, z + 1.2]).rotate([a, 0, 0]))
    for x in (-3.0, 3.0):
        for s in (-1, 1):
            m.append(M.hull_points([(x + dx, s * y, zz) for dx in (-0.5, 0.5) for y, zz in ((TK_R - 1.2, 1.0), (TK_R + 0.7, 1.6), (TK_R + 0.7, 3.0), (TK_R - 1.6, 4.4), (TK_R - 1.2, 0.0), (TK_R + 0.1, 0.4))]))
    for x in (-54.0, 54.0):
        m += [box([x - 2.0, -1.6, z - 1.0], [x + 2.0, 1.6, z + 0.35]), M.hull_points([(x + dx, y, zz) for y in (-0.55, 0.55) for dx, zz in ((-1.6, z), (1.6, z), (-0.9, z + 1.9), (0.9, z + 1.9))]) - cyl_y(-2, 2, x, z + 1.15, 0.42, 16)]
    return _half(union(m))


@solid
def tank_bottom():
    """Lower half, printed upside down: the bolster pads and sill pads welded on, the bottom outlet with its flange, the steam coils
    along both sides. Its flat side glues to the upper half."""
    m = _tank()
    z = TK_R
    ring = lambda x0, x1, half, t: _rev_x([(x0, TK_R + t), (x1, TK_R + t)], 160) ^ M.hull_points([(x, y, zz) for x in (x0 - 1, x1 + 1) for y, zz in ((0, 0), (-60 * math.sin(math.radians(half)), 60 * math.cos(math.radians(half))), (60 * math.sin(math.radians(half)), 60 * math.cos(math.radians(half))))])
    for s in (-1, 1):
        a, b = sorted((s * 56.6, s * 28.0))
        m.append(ring(a, b, 14, 0.35))
        a, b = sorted((s * 54.6, s * 50.8))
        m.append(ring(a, b, 58, 0.6))
    m += [_on_top(0, 2.6, 0.9), _on_top(0, 1.7, 2.2), M.cylinder(0.7, 2.6, 2.6, 32).translate([0, 0, z + 1.5]), M.cylinder(0.8, 1.2, 1.2, 6).translate([0, 0, z + 2.1])] + [bolt_z(2.1 * math.cos(math.radians(a)), 2.1 * math.sin(math.radians(a)), z + 2.2, 0.3, 0.3) for a in range(0, 360, 45)]
    m += [_on_top(x, 0.9, 1.0, a) for x in (-7.0, 7.0) for a in (-12, 12)]
    # the steam coils: half pipes welded along the shell, turning back on each other at the ends, with their inlets by the outlet
    def coil(xa, xb, a0, a1):
        q = []
        n = max(1, int(abs(a1 - a0) / 2.4))
        for k in range(n + (a0 == a1)):
            aa, ab = a0 + (a1 - a0) * k / max(n, 1), a0 + (a1 - a0) * min(k + 1, n) / max(n, 1)
            pts = []
            for x, a, dx in ((xa, aa, 0), (xb, ab, 0)):
                for e, up in ((-1.0, -0.2), (-0.62, 0.42), (0.0, 0.62), (0.62, 0.42), (1.0, -0.2)):
                    r = TK_R + up
                    if xa == xb:                                             # a bend: the ridge runs round the shell
                        pts.append((x + e, -r * math.sin(math.radians(a)), r * math.cos(math.radians(a))))
                    else:
                        t = math.radians(a) + e / TK_R
                        pts.append((x, -r * math.sin(t), r * math.cos(t)))
            q.append(M.hull_points(pts))
        return q
    rows = [22 + 8.2 * k for k in range(8)]
    X = 48.6
    for s in (-1, 1):
        for k, a in enumerate(rows):
            m += coil(-X, X, s * a, s * a)
            if k + 1 < len(rows):
                x = X - 0.6 if k % 2 == 0 else -X + 0.6
                m += coil(x, x, s * a, s * rows[k + 1])
    return _half(union(m))


@solid
def tank_locator():
    """A diamond plate that drops into the hollow of both halves and lines them up. Prints flat."""
    c = TK_R - 3.1 - 0.25
    return ext_z(poly([(-c, 0), (0, -c), (c, 0), (0, c)]) - circle((0, 0), 6.0, 32), 0, 3.0)


@solid
def tank_cradle():
    """The cradle: two timber saddles cut to the tank, their bolted build-up showing, on two long sills with cross ties."""
    m = []
    zc = TK_UP + TK_R + 0.15
    ends = TK_CR[-1] + 3.2
    m += [box([-ends, *sorted((s * 8.6, s * 12.0))[:1], 0], [ends, sorted((s * 8.6, s * 12.0))[1], 3.0]) for s in (-1, 1)]
    for x in (*TK_CR, -36.0, -12.0, 12.0, 36.0):
        m.append(box([x - 2.2, -16.4, 0], [x + 2.2, 16.4, 1.8]))
    for x in TK_CR:
        prof = poly([(-16.4, 0), (16.4, 0), (16.4, 4.2), (14.8, 11.6), (-14.8, 11.6), (-16.4, 4.2)]) - circle((0, zc), TK_R + 0.12, 160)
        m.append(along_x(prof, x - 2.6, x + 2.6) - union([box([x + e - 0.12, -20, 3.1], [x + e + 0.12, 20, 20]) for e in (-0.9, 0.9)]))
        for s in (-1, 1):
            for e in (-1, 1):
                m += [cyl_x(*sorted((x + e * 2.5, x + e * 2.95)), s * y, zz, 0.55, 6) for y, zz in ((14.6, 2.6), (13.9, 6.2))]
    return union(m)


@solid
def tank_strap():
    """A steel strap that goes over the tank at a cradle, with its turnbuckles; prints flat on its side."""
    r = TK_R + 0.35
    t = 1.6
    ring = circle((0, 0), r + 0.9, 160) - circle((0, 0), r, 160)
    a = 22.0                                                                 # it ends this far below the middle, at the saddle's top
    keep = poly([(-30, 30), (30, 30), (30, -30 * math.tan(math.radians(a))), (0, 0), (-30, -30 * math.tan(math.radians(a)))])
    q = [ext_z(ring ^ keep, 0, t)]
    for s in (-1, 1):
        x, y = (r + 1.0) * math.cos(math.radians(a)), -(r + 1.0) * math.sin(math.radians(a))
        q.append(ext_z(rrect(-0.95, -1.9, 0.95, 1.2, 0.3), 0, t + 0.2).rotate([0, 0, -s * a]).translate([s * x, y, 0]))
        for b in (2, 26):
            u, v = (r + 0.75) * math.cos(math.radians(b)), (r + 0.75) * math.sin(math.radians(b))
            q.append(ext_z(rrect(-0.7, -1.3, 0.7, 1.3, 0.3), 0, t + 0.2).rotate([0, 0, s * b]).translate([s * u, v, 0]))
    return union(q)


# ------------------------------------------------------------------ stub sills and fittings
ST_Z = 2.2


@solid
def sill_skid():
    """Two stub sills on a skid: the draft pocket with its lugs and striker, the bolster arms and the curved pad that welds to the tank."""
    h = ST_Z
    m = [_plank_skid(26.0, 32.6, h, plank=2.9)]
    for x, f in ((-6.4, 1), (6.4, -1)):
        q = [box([-2.2, -15.0, h - 0.01], [2.2, 15.0, h + 4.4])]
        q += [box([-2.7, -15.0, h - 0.01], [2.7, 15.0, h + 0.5]), box([-2.7, 3.0, h + 3.7], [2.7, 15.0, h + 4.4])]
        q += [M.hull_points([(a, y, z) for a in (-2.7, 2.7) for y, z in ((2.99, h + 3.0), (2.99, h + 4.4), (3.7, h + 3.7))])]
        # striker and coupler opening at one end
        q += [M.hull_points([(a, y, z) for a, y in ((-3.2, -15.4), (3.2, -15.4), (-3.2, -14.4), (3.2, -14.4)) for z in (h - 0.01, h + 5.0)])]
        # bolster arms: tapered webs with flanges, and gussets
        for s in (-1, 1):
            q += [M.hull_points([(s * a, y, z) for y in (1.0, 5.4) for a, z in ((2.0, h - 0.01), (2.0, h + 4.4), (5.6, h - 0.01), (5.6, h + 2.2))]), M.hull_points([(s * a, y, z) for y in (2.7, 3.7) for a, z in ((2.0, h + 4.3), (2.0, h + 5.2), (5.6, h + 2.1), (5.6, h + 3.1))])]
            q += [M.hull_points([(s * a, y, z) for y in (yy - 0.35, yy + 0.35) for a, z in ((2.0, h - 0.01), (3.6, h - 0.01), (2.0, h + 3.8))]) for yy in (-9.0, -5.6, -2.2, 9.6)]
            q += [M.hull_points([(s * (2.18 + d), yy + a, h + 2.3 + b) for d, r in ((0.0, 0.42), (0.25, 0.28)) for a, b in ((-r, -r), (r, -r), (-r, r), (r, r))]) for yy in (-12.6, -11.0, -7.3, -3.9, 11.6, 13.4)]
        # the pad, curved to the tank, with its plug welds
        q.append(M.hull_points([(a, y, z) for y in (6.6, 14.6) for a, z in ((-2.6, h + 4.3), (2.6, h + 4.3), (-2.6, h + 5.4), (2.6, h + 5.4))]) - cyl_y(0, 30, 0, h + 4.75 + 11.0, 11.0, 96))
        b = union(q) - box([-1.45, -20, h + 1.0], [1.45, -12.6, h + 3.9]) - box([-1.3, -11.6, h + 2.6], [1.3, -7.6, h + 9]) - box([-1.3, -5.2, h + 2.6], [1.3, 0.0, h + 9])
        if f < 0:
            b = b.rotate([0, 0, 180])
        m.append(b.translate([x, 0, 0]))
    return union(m)


@solid
def fittings_skid():
    """Platforms with their opening for the manway, railing panels and ladders in piles, and a cleated row of valves with a spare cover."""
    h = ST_Z
    m = [_plank_skid(30.0, 32.6, h, plank=2.9)]
    # two platforms, the upper one an open grid
    x0, x1, y0, y1 = -14.2, 2.6, -15.4, 7.6
    m += [box([x0 + 0.3, y0 + 0.3, h - 0.01], [x1 - 0.3, y1 - 0.3, h + 0.9]), box([x0 + 0.7, y0 + 0.7, h + 0.8], [x1 - 0.7, y1 - 0.7, h + 1.21])]
    z = h + 1.2
    n, k = 9, 12
    px, py = (x1 - x0 - 1.4) / n, (y1 - y0 - 1.4) / k
    grid = box([x0, y0, z - 0.01], [x1, y1, z + 1.0]) - union([box([x0 + 0.7 + px * i + 0.26, y0 + 0.7 + py * j + 0.26, z + 0.15], [x0 + 0.7 + px * (i + 1) - 0.26, y0 + 0.7 + py * (j + 1) - 0.26, z + 3]) for i in range(n) for j in range(k)])
    c = ((x0 + x1) / 2, (y0 + y1) / 2)
    m += [grid, M.cylinder(1.3, 4.9, 4.9, 64).translate([*c, z - 0.01])]
    m[-1] = m[-1] - M.cylinder(4, 4.1, 4.1, 64).translate([*c, z + 0.15])
    m[-2] = m[-2] - M.cylinder(4, 4.5, 4.5, 64).translate([*c, z + 0.15])
    # railing panels on top of the platform's edge would hang: they lie beside it, two deep
    for i in range(2):
        z = h + 0.8 * i
        r = box([3.6 + 0.2 * i, -15.4, z - 0.01], [14.4, 1.0 - 0.2 * i, z + 0.81])
        if i:
            r = r - union([box([4.6 + 3.1 * a, -14.6 + 4.0 * b, z + 0.0], [6.9 + 3.1 * a, -11.4 + 4.0 * b, z + 2]) for a in range(3) for b in range(4)])
        m.append(r)
    m.append(box([3.6, -15.4, h + 1.6], [4.6, 0.8, h + 2.3]))
    # valves in a cleated row, and the spare manway cover
    m += [box([3.4, 2.6, h - 0.01], [14.6, 15.6, h + 1.0])]
    for i, (x, y) in enumerate(((5.6, 5.0), (9.0, 5.0), (12.4, 5.0), (5.6, 9.2), (5.6, 13.2))):
        z = h + 0.99
        m += [M.cylinder(0.8, 1.5, 1.5, 28).translate([x, y, z]), M.cylinder(1.9, 1.0, 1.0, 24).translate([x, y, z + 0.7]), M.batch_hull([M.cylinder(0.01, 1.0, 1.0, 24).translate([x, y, z + 1.8]), M.cylinder(0.5, 1.35, 1.35, 24).translate([x, y, z + 2.2])]), M.cylinder(1.0, 0.6, 0.6, 6).translate([x, y, z + 2.6])]
        m += [bolt_z(x + 1.2 * math.cos(math.radians(a)), y + 1.2 * math.sin(math.radians(a)), z + 0.8, 0.22, 0.25) for a in range(0, 360, 60)]
    cc = (11.0, 11.6)
    m += [M.cylinder(1.0, 3.7, 3.7, 48).translate([*cc, h + 0.99]), M.batch_hull([M.cylinder(0.01, 3.2, 3.2, 48).translate([*cc, h + 1.98]), M.cylinder(0.01, 1.2, 1.2, 48).translate([*cc, h + 2.6])]), M.cylinder(0.8, 0.6, 0.6, 12).translate([*cc, h + 2.5])]
    m += [bolt_z(*polar(3.2, a, cc), h + 1.98, 0.32, 0.4) for a in range(0, 360, 45)]
    # ladders in a pile behind the platform
    for i in range(3):
        z = h + 0.8 * i
        r = box([-14.2 + 0.15 * (i % 2), 9.2, z - 0.01], [2.4 - 0.15 * (i % 2), 15.4, z + 0.81])
        if i == 2:
            r = box([-14.2, 9.2, z - 0.01], [2.4, 15.4, z + 1.1]) - union([box([-13.5 + 2.02 * a, 10.3, z + 0.0], [-12.3 + 2.02 * a, 14.3, z + 3]) for a in range(8)])
        m.append(r)
    return union(m)


def scene_tankshell():
    L = ft(61.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    xc = 2.4 + TK_L / 2
    F._put(s, "Cocoa Brown", tank_cradle().translate([xc, 0, zd]))
    za = zd + TK_UP + TK_R + 0.15
    F._put(s, "Brown", tank_top().translate([xc, 0, za]))
    F._put(s, "Brown", tank_bottom().rotate([180, 0, 0]).translate([xc, 0, za]))
    for x in TK_CR:
        F._put(s, "Black", tank_strap().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([xc + x - 0.8, 0, za]))
    x = xc + TK_L / 2 + 1.6
    _place(s, sill_skid(), "Cocoa Brown", (ST_Z, "Black"), x + 13.0, zd)
    _place(s, fittings_skid(), "Cocoa Brown", (ST_Z, "Light Gray"), x + 26.0 + 1.6 + 15.0, zd)
    return s


# ================================================================== new wheels, axles and bearings
NW_Z = 2.8                   # rack timber, then steel
NW_R = 5.25                  # 36 in tread
NW_FL = 0.42                 # flange
NW_T = 1.7                   # rim width
NW_P = 2.02                  # one row of wheels to the next: the hubs touch
NW_D = 10.9                  # one wheel to the next along a row


def _wheel_flat(bore=True, seg=72):
    """A wheel lying with its flange side down, z 0 to 2.02: rim, coned plate, hub and bore."""
    r, f = NW_R, NW_FL
    o = [(0.0, 0.0), (r + f - 0.25, 0.0), (r + f, 0.25), (r + f, 0.42), (r, 0.8), (r - 0.12, NW_T), (r - 0.85, NW_T), (r - 1.05, NW_T - 0.55), (2.35, NW_T - 0.35), (1.95, NW_P), (0.0, NW_P)]
    m = M.revolve(poly(o), seg)
    m -= M.revolve(poly([(2.3, -0.1), (r - 0.85, -0.1), (r - 0.85, 0.0), (r - 1.25, 0.42), (2.7, 0.42), (2.3, 0.0)]), seg)       # the back of the plate
    return m - M.cylinder(5, 1.15, 1.15, 32).translate([0, 0, -1]) if bore else m


@solid
def wheel_rack():
    """Sixteen rows of new wheels standing on edge in a slotted timber rack, five to a row, every other row set over half a wheel."""
    h = NW_Z
    n, rows = 5, 16
    L = n * NW_D + 1.8
    zc = h - NW_R * (1 - math.sqrt(0.5)) + NW_R
    m = [box([-L / 2, -16.4, 0], [L / 2, 16.4, h])]
    W = _wheel_flat()
    for j in range(rows):
        y = (j - rows / 2) * NW_P
        k = n if j % 2 == 0 else n - 1
        for i in range(k):
            x = (i - (k - 1) / 2) * NW_D
            w = W.rotate([90, 0, 0]) if j < rows / 2 else W.rotate([-90, 0, 0]).translate([0, -NW_P, 0])        # plates' open faces outward
            m.append(w.translate([x, y + NW_P, zc]) ^ box([-200, -200, h - 0.3], [200, 200, 200]))
        if k < n:                                                            # half-round end blocks chock the short rows
            for s in (-1, 1):
                m.append(M.hull_points([(s * x, yy, z) for yy in (y + 0.15, y + NW_P - 0.15) for x, z in ((L / 2 - 0.4, h - 0.1), (L / 2 - 3.6, h - 0.1), (L / 2 - 0.4, h + 3.0), (L / 2 - 1.2, h + 3.0))]))
    m += [box([-L / 2, *sorted((s * 16.4, s * 15.7))[:1], 0], [L / 2, sorted((s * 16.4, s * 15.7))[1], h]) for s in (-1, 1)]
    return union(m)


@solid
def wheel_pallet():
    """Six stacks of wheels lying flat on a skid, four high under crossed bands, their plates, hubs and bores showing on top."""
    h = 2.2
    m = [_plank_skid(23.4, 33.2, h, plank=2.9)]
    W = _wheel_flat()
    for x in (-5.75, 5.75):
        for y in (-10.98, 0.0, 10.98):
            for k in range(4):
                m.append(W.translate([x, y, h - 0.01 + k * NW_P]))
                if k < 3:
                    m += [q.translate([x, y, h - 0.01 + k * NW_P]) for q in (M.cylinder(NW_P + 0.02, 4.0, 4.0, 40), M.batch_hull([M.cylinder(0.01, NW_R - 0.15, NW_R - 0.15, 72).translate([0, 0, NW_T - 0.03]), M.cylinder(0.02, NW_R + NW_FL - 0.28, NW_R + NW_FL - 0.28, 72).translate([0, 0, NW_P])]))]          # each bears on the rim below
    return union(m)


AXL = 25.4


def _axle_prof():
    a = AXL / 2
    return [(-a, 0.62), (-a + 0.25, 0.93), (-a + 2.9, 0.93), (-a + 3.0, 1.08), (-a + 3.7, 1.08), (-a + 3.8, 1.27), (-a + 6.0, 1.27), (-a + 6.3, 1.12), (0.0, 0.98), (a - 6.3, 1.12), (a - 6.0, 1.27), (a - 3.8, 1.27), (a - 3.7, 1.08), (a - 3.0, 1.08), (a - 2.9, 0.93), (a - 0.25, 0.93), (a, 0.62)]


@solid
def axle_pile():
    """Twenty-one bare axles in a pile across the car, three layers deep between cleats, their journals and wheel seats turned bright."""
    h, p = 2.2, 2.66
    m = [_plank_skid(24.0, 32.6, h, plank=2.9)]
    A = _rev_x(_axle_prof(), 32).rotate([0, 0, 90])
    dz = p * math.sqrt(3) / 2
    for t in range(3):
        n = 8 - t
        z = h + 0.95 + t * dz
        for i in range(n):
            x = (i - (n - 1) / 2) * p
            m.append(A.translate([x, 0, z]))
            b = (h - 0.01) if t == 0 else z - dz                               # filled below, back from the ends, so no axle starts in the air
            for ya, yb, r in ((-9.4, 9.4, 0.95), (-AXL / 2 + 3.9, -AXL / 2 + 6.2, 1.2), (AXL / 2 - 6.2, AXL / 2 - 3.9, 1.2), (-AXL / 2 + 0.35, -AXL / 2 + 3.9, 0.85), (AXL / 2 - 3.9, AXL / 2 - 0.35, 0.85)):
                m.append(along_y(poly([(x - r * 0.72, z - r * 0.68), (x + r * 0.72, z - r * 0.68), (x + 0.35, z - r * 0.68 - r * 0.72 + 0.35), (x + 0.35, b), (x - 0.35, b), (x - 0.35, z - r * 0.68 - r * 0.72 + 0.35)]) if z - r * 1.4 > b + 0.1 else poly([(x - r * 0.72, z - r * 0.68), (x + r * 0.72, z - r * 0.68), (x + r * 0.72, b), (x - r * 0.72, b)]), ya, yb))
    for s in (-1, 1):
        m += [M.hull_points([(s * x, y + d, z) for d in (-1.2, 1.2) for x, z in ((9.6, h - 0.01), (11.9, h - 0.01), (10.6, h + 2.4), (11.9, h + 2.4))]) for y in (-7.0, 7.0)]
    return union(m)


@solid
def bearing_pallet():
    """Roller bearings on a skid: forty-five cartridge bearings standing in trays, each with its end cap and three cap screws."""
    h = 2.2
    m = [_plank_skid(17.4, 32.6, h, plank=2.9)]
    m += [box([-8.3, -15.9, h - 0.01], [8.3, 15.9, h + 0.7])]
    for i in range(5):
        for j in range(9):
            x, y = (i - 2) * 3.25, (j - 4) * 3.45
            z = h + 0.69
            m += [M.cylinder(2.3, 1.42, 1.42, 32).translate([x, y, z]), M.cylinder(0.36, 1.52, 1.52, 32).translate([x, y, z + 0.9]), M.cylinder(0.5, 1.05, 1.05, 28).translate([x, y, z + 2.29]), M.cylinder(0.85, 0.42, 0.42, 12).translate([x, y, z + 2.29])]
            m += [bolt_z(x + 0.72 * math.cos(math.radians(a)), y + 0.72 * math.sin(math.radians(a)), z + 2.78, 0.22, 0.24) for a in (90, 210, 330)]
    return union(m)


def scene_newwheels():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 2.0
    for k in range(2):
        m = wheel_rack()
        l = m.bounding_box()[3] * 2
        _place(s, m, "Cocoa Brown", (NW_Z, "Titan Gray"), x + l / 2, zd)
        x += l + 1.2
    for m, w, z, c in ((wheel_pallet(), 23.4, 2.2, "Titan Gray"), (axle_pile(), 24.0, 2.2, "Silver"), (bearing_pallet(), 17.4, 2.2, "Black")):
        _place(s, m, "Cocoa Brown", (z, c), x + w / 2, zd)
        x += w + 1.2
    return s


SCENES = {"tankshell": scene_tankshell, "newwheels": scene_newwheels}
