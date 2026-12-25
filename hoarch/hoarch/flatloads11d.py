"""Flatcar loads: railroad freight for the car shops and truck plants (LOADS_FREIGHT.md): pressed boxcar ends, doors and roof panels; truck
chassis frames stacked at their stations with drive axles. Same print rules as hoarch.flatloads11. Generic equipment: no maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads5b import _plank_skid
from .flatloads10 import square_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect


def _rib(xa, xb, y, z, w, h, along="x", taper=2.2):
    """A pressed corrugation on a flat sheet at height z: a rounded ridge between xa and xb, tapering out at both ends."""
    pts = []
    for x, k in ((xa, 0.12), (xa + taper, 1.0), (xb - taper, 1.0), (xb, 0.12)):
        for a in (0, 35, 70, 90, 110, 145, 180):
            pts.append((x, y + k * w / 2 * math.cos(math.radians(a)), z - 0.02 + k * h * math.sin(math.radians(a))))
        pts += [(x, y - k * w / 2, z - 0.05), (x, y + k * w / 2, z - 0.05)]
    m = M.hull_points(pts)
    return m if along == "x" else m.rotate([0, 0, 90])                       # ("y": along y, at x = -y)


# ================================================================== boxcar ends, nested flat, ten to a stack
BE_Z = 2.2
BE_N, BE_P = 10, 0.8
BE_L, BE_W = 36.4, 32.0      # 10 ft 5 high, 9 ft 2 wide


def _end_cs(d=0.0):
    """A car end in plan, its roof edge toward +x: square at the sill, round corners, the top edge following the roof's pitch."""
    r = 1.1
    a, b = BE_L / 2 - d, BE_W / 2 - d
    return CS.hull(cs_union([circle(p, r, 20) for p in ((-a + r, -b + r), (-a + r, b - r), (a - r - 1.3, -b + r), (a - r - 1.3, b - r), (a - r, 0.0))]))


@solid
def end_stack():
    """Ten pressed car ends nested on a boarded skid, the top one showing its two rows of tapered ribs with the short darts between,
    the seam at mid height, the flange all round and its bolt holes."""
    h = BE_Z
    m = [_plank_skid(33.0, 31.0, h, plank=2.75)]
    for k in range(BE_N):
        z = h + k * BE_P
        m += [ext_z(_end_cs(0.45 if k else 0.0), z - 0.01, z + 0.32), ext_z(_end_cs(0.12 * (k % 2)), z + 0.3, z + BE_P + 0.01)]
    zt = h + BE_N * BE_P
    m.append(ext_z(_end_cs() - _end_cs(1.0), zt - 0.01, zt + 0.25))                                      # the flange
    m += [box([-0.75, -BE_W / 2 + 0.8, zt - 0.01], [0.75, BE_W / 2 - 0.8, zt + 0.3])] + [bolt_z(0.0, y, zt + 0.3, 0.24, 0.2) for y in np.arange(-14, 14.1, 1.75)]
    for x0, n in ((-15.6, 4), (2.6, 4)):                                                                  # two pressings, four ribs in each
        for k in range(n):
            x = x0 + 1.4 + 3.75 * k
            m.append(_rib(-13.6, 13.6, -x, zt, 2.5, 1.0, "y", 4.2))
            if k < n - 1:
                for s in (-1, 1):                                                                         # darts between the ribs' ends
                    m.append(_rib(*sorted((s * 14.0, s * 7.6)), -(x + 1.87), zt, 1.25, 0.6, "y", 2.6))
    m += [bolt_z(x, s * (BE_W / 2 - 0.55), zt + 0.25, 0.2, 0.2) for x in np.arange(-16, 15.6, 2.4) for s in (-1, 1)]
    return union(m)


@solid
def end_chain():
    return square_chain(16.05, BE_Z + BE_N * BE_P + 1.2)


# ------------------------------------------------------------------ sliding doors on an A frame
DR_L = 62.4
DR_LEAN = math.degrees(math.atan2(10.0, 30.6))
DR_FOOT = 2.4


@solid
def door_frame():
    """The timber A frame: sloping posts and rails on a floor with foot blocks the doors stand on, tied inside by three trestles."""
    X = DR_L / 2
    m = [box([-X, -16.4, 0], [X, 16.4, DR_FOOT])]
    out = poly([(-13.0, DR_FOOT - 0.01), (13.0, DR_FOOT - 0.01), (3.0, 33.0), (-3.0, 33.0)])
    inn = poly([(-11.0, DR_FOOT - 1), (11.0, DR_FOOT - 1), (10.6, DR_FOOT), (1.0, 31.0 - 0.4), (-1.0, 31.0 - 0.4), (-10.6, DR_FOOT)])
    shell = along_x(out - inn, -X, X)
    cuts = []                                                                # open the skin into posts and rails; every opening is a tall diamond-headed slot
    nb = 6
    for k in range(nb):
        xa, xb = -X + 2.0 + k * (2 * X - 2.0) / nb, -X + (k + 1) * (2 * X - 2.0) / nb
        c = (xa + xb) / 2
        for z0, z1 in ((5.4, 14.4), (17.4, 28.4)):
            w = (xb - xa) / 2
            cuts.append(along_y(poly([(xa, z0), (xb, z0), (xb, z1 - w), (c, z1), (xa, z1 - w)]), -20, 20))
    m.append(shell - union(cuts))
    for x in (-X + 1.0, 0.0, X - 1.0):                                       # trestles: a tie and a V brace across
        m.append(along_x(out - poly([(-9.0, DR_FOOT + 1.6), (9.0, DR_FOOT + 1.6), (5.6, 12.0), (0.0, 16.4), (-5.6, 12.0)]) - poly([(-3.0, 19.4), (3.0, 19.4), (2.0, 27.0), (0.0, 29.0), (-2.0, 27.0)]), x - 1.0, x + 1.0))
    for s in (-1, 1):
        m.append(box([-X, *sorted((s * 15.9, s * 16.6))[:1], 0], [X, sorted((s * 15.9, s * 16.6))[1], DR_FOOT + 1.0]))
    return union(m)


def _door(w, h, kind):
    """One door face up at the origin's corner, its top edge toward +y: detail over z = 0."""
    q = [ext_z(rrect(0.5, 0.0, w - 0.5, h, 0.3) - rrect(1.5, 1.0, w - 1.5, h - 1.0, 0.3), -0.01, 0.35)]
    if kind == "ribbed":                                                     # three pressed panels, each with its bars broken at the ends
        ph = (h - 1.0) / 3
        for i in range(3):
            y0 = 0.5 + i * ph
            if i:
                q += [box([0.6, y0 - 0.45, -0.01], [w - 0.6, y0 + 0.45, 0.35])] + [bolt_z(x, y0, 0.35, 0.2, 0.2) for x in np.arange(1.6, w - 1, 1.6)]
            n = 5
            for k in range(n):
                y = y0 + 1.35 + k * (ph - 2.7) / (n - 1)
                q.append(_rib(2.0, w - 2.0, y, 0.0, 1.2, 0.65, "x", 0.9))
        q += [box([w - 2.1, 9.5, -0.01], [w - 1.1, 21.5, 0.8]), M.hull_points([(w - 2.6 + a, 14.6 + b, z) for a, b, z in ((0, 0, 0), (2, 0, 0), (0, 3.4, 0), (2, 3.4, 0), (0.4, 0.4, 1.15), (1.6, 0.4, 1.15), (0.4, 3.0, 1.15), (1.6, 3.0, 1.15))])]
        q += [box([2.1, 13.6, -0.01], [2.9, 18.0, 1.0])]
    else:                                                                    # a plug door: smooth panels, lock rods and the opening wheel
        for y in (h * 0.25, h * 0.5, h * 0.75):
            q += [box([1.4, y - 0.4, -0.01], [w - 1.4, y + 0.4, 0.4])]
        for x in (4.2, w - 4.2):
            q += [box([x - 0.4, 0.8, -0.01], [x + 0.4, h - 0.8, 0.85])] + [box([x - 0.9, y - 0.5, -0.01], [x + 0.9, y + 0.5, 1.15]) for y in (2.2, h * 0.36, h * 0.64, h - 2.2)]
        c = (w / 2, h * 0.44)
        q += [box([4.0, c[1] - 0.4, -0.01], [w - 4.0, c[1] + 0.4, 0.75]), M.cylinder(0.9, 1.5, 1.5, 32).translate([*c, -0.01]), (M.cylinder(1.3, 2.6, 2.6, 48) - M.cylinder(2, 2.0, 2.0, 48).translate([0, 0, -0.5])).translate([*c, -0.01])]
        q += [box([-2.3, -0.35, -0.01], [2.3, 0.35, 1.25]).rotate([0, 0, a]).translate([*c, 0]) for a in (20, 80, 140)]
    for x in (3.0, w - 3.0):                                                 # hangers with their rollers at the top
        q += [ext_z(rrect(x - 1.0, h - 1.4, x + 1.0, h + 0.9, 0.3), -0.7, 0.7), M.cylinder(1.6, 0.75, 0.75, 20).translate([x, h + 0.3, -0.7]), M.cylinder(1.95, 0.35, 0.35, 12).translate([x, h + 0.3, -0.7])]
    return union(q)


@solid
def door_set():
    """One side of the frame: three stacks of car doors, three deep, two ribbed sliding doors and a plug door, tied by their spacer bars.
    Prints on its back."""
    W, H, T = 20.2, 30.0, 0.85
    m = []
    for i, kind in enumerate(("ribbed", "plug", "ribbed")):
        x0 = -DR_L / 2 + 0.4 + i * (W + 0.55)
        for k in range(3):
            z = k * T
            e = (0.0, 0.35, 0.15)[k]
            m += [box([x0 + 0.3, 0.3, z - (0.01 if k else 0)], [x0 + W - 0.3, H - 0.3, z + 0.3]), ext_z(rrect(x0 + e, 0.0, x0 + W - 0.35 + e, H - e, 0.35), z + (0.25 if k else 0.0), z + T + 0.01)]
        m.append(_door(W - 0.2, H, kind).translate([x0 + 0.1, 0.0, 3 * T]))
    for y in (5.2, 24.6):                                                    # the bars that tie the three stacks
        m += [box([-DR_L / 2 + 0.4 + i * (W + 0.55) - 1.0, y - 0.9, 0.0], [-DR_L / 2 + 0.4 + i * (W + 0.55) + 0.7, y + 0.9, 2.3]) for i in (1, 2)]
    return union(m)


# ------------------------------------------------------------------ roof panels, running boards, ladders and brake gear
RF_Z = 2.2


@solid
def roof_skid():
    """A stack of pressed roof panels with their diagonal ribs, running boards and ladders in their own piles, and a crate of hand brakes."""
    h = RF_Z
    m = [_plank_skid(43.0, 32.6, h, plank=2.87)]
    # roof panels: two piles of ten, pitched to the middle
    for x0 in (-20.8, -8.2):
        x1 = x0 + 12.0
        for k in range(8):
            z = h + 0.7 * k
            for (ya, yb) in ((-15.8, 0.0), (0.0, 15.8)):
                f = lambda y: 1.5 * (1 - abs(y) / 15.8)
                e = 0.3 if k % 2 else 0.0
                m.append(M.hull_points([(x, y, zz) for x in (x0 + e, x1 - e) for y in (ya, yb) for zz in ((h - 0.01 if k == 0 else z + f(y) - 0.02), z + f(y) + 0.45)]))
                m.append(M.hull_points([(x, y, zz) for x in (x0 + 0.5, x1 - 0.5) for y in (ya + (0.5 if ya < -1 else 0), yb - (0.5 if yb > 1 else 0)) for zz in (z + f(y) + 0.3, z + f(y) + 0.72)]))
        zt = h + 0.7 * 8 + 0.02
        g = lambda x, y, up: (x, y, zt + 1.5 * (1 - abs(y) / 15.8) + up)
        for s in (-1, 1):
            Y = lambda v: s * v
            def bar(p, q, w, t):
                d = np.array([q[0] - p[0], q[1] - p[1]], float); d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
                m.append(M.hull_points([g(a[0] + n[0] * u, a[1] + n[1] * u, v) for a in (p, q) for u, v in ((-w, -0.32), (w, -0.32), (-w * 0.45, t), (w * 0.45, t))]))
            for xe in (x0 + 0.5, x1 - 0.5):
                bar((xe, Y(0.4)), (xe, Y(15.3)), 0.45, 0.4)
            bar((x0 + 0.5, Y(15.2)), (x1 - 0.5, Y(15.2)), 0.45, 0.4)
            bar((x0 + 1.8, Y(1.6)), (x1 - 1.8, Y(7.4)), 0.75, 0.75)
            bar((x1 - 1.8, Y(1.6)), (x0 + 1.8, Y(7.4)), 0.75, 0.75)
            bar((x0 + 1.8, Y(8.6)), (x1 - 1.8, Y(14.2)), 0.75, 0.75)
            bar((x1 - 1.8, Y(8.6)), (x0 + 1.8, Y(14.2)), 0.75, 0.75)
        bar_ = M.hull_points([(x, y, z) for x in (x0 + 0.2, x1 - 0.2) for y, z in ((-0.7, zt + 1.2), (0.7, zt + 1.2), (-0.4, zt + 2.2), (0.4, zt + 2.2))])
        m.append(bar_)
    # running boards: five deep, the top one an open grid
    x0, x1, ya, yb = 5.4, 12.0, -15.6, 15.6
    for k in range(5):
        z = h + 0.8 * k
        e = 0.25 * (k % 2)
        m += [box([x0 + e, ya + e, z - 0.01], [x1 - e, yb - e, z + 0.56]), box([x0 + 0.45, ya + 0.45, z + 0.5], [x1 - 0.45, yb - 0.45, z + 0.81])]
    z = h + 4.0
    grid = box([x0, ya, z - 0.01], [x1, yb, z + 0.9]) - union([box([x0 + 0.6 + 1.42 * i, ya + 0.6 + 1.52 * j, z + 0.0], [x0 + 0.6 + 1.42 * i + 0.95, ya + 0.6 + 1.52 * j + 1.0, z + 2]) for i in range(4) for j in range(20)])
    m.append(grid)
    # ladders lie flat, four deep
    for k in range(3):
        z = h + 0.75 * k
        e = 0.2 * (k % 2)
        m.append(box([13.4 + e, -15.4 + e, z - 0.01], [18.6 - e, -0.6 - e, z + 0.5]))
        m.append(box([13.8, -15.0, z + 0.4], [18.2, -1.0, z + 0.76]))
    z = h + 2.25
    lad = box([13.4, -15.4, z - 0.01], [18.6, -0.6, z + 1.1]) - union([box([14.3, -14.7 + 2.05 * j, z + 0.0], [17.7, -14.7 + 2.05 * j + 1.25, z + 2]) for j in range(7)])
    m.append(lad)
    # the crate, its lid off: six brake wheels on their edges would hide, so they lie in two piles on top
    m += [box([13.4, 0.8, h - 0.01], [20.8, 15.6, h + 4.0])] + [box([13.1, y - 0.6, h - 0.01], [21.1, y + 0.6, h + 4.2]) for y in (1.6, 8.2, 14.8)] + [box([13.0, 0.6, h + a], [21.2, 15.8, h + a + 0.8]) - box([13.4, 0.8, h], [20.8, 15.6, h + 5]) for a in (0.4, 2.9)]
    for y in (4.6, 11.8):
        c = (17.1, y)
        for k in range(3):
            z = h + 3.99 + 0.7 * k
            m += [(M.cylinder(0.71, 3.0, 3.0, 56) - M.cylinder(3, 2.35, 2.35, 56).translate([0, 0, -1])).translate([*c, z]), M.cylinder(0.71, 0.85, 0.85, 24).translate([*c, z])] + [box([-2.6, -0.38, 0], [2.6, 0.38, 0.55 if k < 2 else 0.6]).rotate([0, 0, a]).translate([*c, z]) for a in (15, 75, 135)]
        m.append(M.cylinder(3.0, 0.42, 0.42, 12).translate([*c, h + 3.9]))
    return union(m)


def scene_boxends():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 2.6
    for k in range(2):
        _place(s, end_stack(), "Cocoa Brown", (BE_Z, "Brown"), x + BE_L / 2, zd, rz=180 * (1 - k))
        for dx in (-9.05, 9.05):
            F._put(s, "Black", end_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x + BE_L / 2 + dx - 0.55, 0, zd]))
        x += BE_L + 0.9
    xc = x + 0.8 + DR_L / 2
    F._put(s, "Cocoa Brown", door_frame().translate([xc, 0, zd]))
    for a in (1, -1):
        d = door_set().rotate([90 - DR_LEAN, 0, 0]).translate([0, -13.0 - 0.0, DR_FOOT])
        F._put(s, "Brown", (d if a > 0 else d.rotate([0, 0, 180])).translate([xc, 0, zd]))
    x = xc + DR_L / 2 + 1.2
    _place(s, roof_skid(), "Cocoa Brown", (RF_Z, "Light Gray"), x + 21.5, zd)
    return s


# ================================================================== truck chassis frames
TF_Z = 2.4
TF_W = 9.6                   # 33 in over the rails
TF_H = 2.9                   # 10 in rails
TF_P = 11.0                  # one stack to the next across the car
TF_J = 0.45                  # the rails step out this much each side ahead of the cab, to clear the engine


def _rail_cs(y_out, s, w, first):
    """A rail's section in (y, z): its lower corner is cut back so each frame shows as its own in the stack."""
    a = 0.0 if first else 0.5
    return poly([(s * (y_out - a), -0.01), (s * (y_out - a), 0.32), (s * y_out, 0.32 + a), (s * y_out, TF_H + 0.01), (s * (y_out - w), TF_H + 0.01), (s * (y_out - w), -0.01)][::s])


def _frame(xr, X, tandem, k, top):
    """One chassis frame lying at z = 0, its front at +X and its back end at xr: rails with the step ahead of the cab, bumper, crossmembers,
    spring hangers, brackets and bolts."""
    b, w = TF_W / 2, 1.25
    xj = X - 21.0                                                            # the step
    q = []
    for s in (-1, 1):
        a, c = _rail_cs(b, s, w, k == 0), _rail_cs(b + TF_J, s, w, k == 0)
        q += [along_x(a, xr, xj + 0.01), along_x(c, xj + 2.0, X), M.batch_hull([along_x(a, xj, xj + 0.02), along_x(c, xj + 2.0, xj + 2.02)])]
        xs = (X - 6.0, X - 17.0)
        hang = [xs[0], xs[1]] + [-X + d for d in ((16.0, 25.0, 34.0) if tandem else (17.0, 30.0))]
        for x in hang:                                                        # spring hangers: castings standing proud of the rail
            bb = b + (TF_J if x > xj else 0.0)
            q.append(M.hull_points([(x + dx, s * y, z) for dx, y, z in ((-1.4, bb - 0.1, 0.9), (1.4, bb - 0.1, 0.9), (-1.4, bb - 0.1, 2.8), (1.4, bb - 0.1, 2.8), (-0.8, bb + 0.5, 1.5), (0.8, bb + 0.5, 1.5), (-1.0, bb + 0.5, 2.5), (1.0, bb + 0.5, 2.5))]))
        for x in np.arange(xr + 1.2, X - 1.0, 2.3):                           # bolts along the web, clear of the hangers
            if min(abs(x - q_) for q_ in hang) > 1.9 and not xj - 0.6 < x < xj + 2.6:
                bb = b + (TF_J if x > xj else 0.0)
                for zc in (1.25, 2.3):
                    q.append(M.hull_points([(x + r * math.cos(t), s * y, zc + r * math.sin(t)) for r, y in ((0.3, bb - 0.05), (0.2, bb + 0.2)) for t in np.linspace(0, 2 * math.pi, 6, endpoint=False)]))
    cross = [(xr, 1.4)] + [(-X + d, cw) for d, cw in (((15.3, 1.5), (23.7, 2.6), (33.3, 1.5), (46.0, 1.5)) if tandem else ((16.3, 1.5), (29.3, 1.5)))] + [(X - 17.8, 1.8), (X - 6.8, 2.4)]
    for x, cw in cross:                                                       # crossmembers, haunched into the rails so they span without support
        yb = b - w + (TF_J if x > xj else 0.0) + 0.02
        c = along_x(poly([(-yb, 0.6), (-yb + 1.5, 2.1), (yb - 1.5, 2.1), (yb, 0.6), (yb, TF_H - 0.35), (-yb, TF_H - 0.35)]), x, x + cw)
        q.append(c)
        if top:                                                               # gusset plates at the ends of the crossmembers you can see
            for s in (-1, 1):
                q += [M.hull_points([(x + cw / 2 + dx, s * y, z) for dx, y in ((-1.7, yb + 0.5), (1.7, yb + 0.5), (-cw / 2, yb - 1.9), (cw / 2, yb - 1.9)) for z in (TF_H - 0.36, TF_H + 0.2)] + [(x + cw / 2 + dx, s * (yb - 0.01), 1.2) for dx in (-cw / 2, cw / 2)])]
                q += [bolt_z(x + cw / 2 + dx, s * (yb + 0.25), TF_H + 0.2, 0.22, 0.25) for dx in (-1.1, 0.0, 1.1)]
    if top:
        for s in (-1, 1):
            q += [bolt_z(x, s * (b - w / 2 + (TF_J if x > xj else 0.0)), TF_H, 0.26, 0.3) for x in np.arange(xr + 3.0, X - 1.0, 3.1)]
    # bumper across the front, on the rails' ends
    b1 = b + TF_J
    q.append(M.hull_points([(X + d, y, z) for d, y in ((-0.1, -b1 + 0.2), (-0.1, b1 - 0.2), (0.8, -b1 + 0.2), (0.8, b1 - 0.2), (0.35, -b1 - 0.1), (0.35, b1 + 0.1)) for z in ((0.0 if k == 0 else 0.45), TF_H)] + ([] if k == 0 else [(X + d, y, 0.0) for d in (-0.1, 0.35) for y in (-b1 + 0.2, b1 - 0.2)])))
    return union(q)


def _frame_stacks(L, n, tandem):
    m = []
    X = L / 2
    for i, y in enumerate((-TF_P, 0.0, TF_P)):
        m += [box([-X, y + s * (TF_W / 2 - 0.6) - 1.05, 0], [X + 0.6, y + s * (TF_W / 2 - 0.6) + 1.05, TF_Z]) for s in (-1, 1)]   # a bearer under every rail
        for k in range(n):
            m.append(_frame(-X + 2.9 * k, X, tandem, k, k == n - 1).translate([0, y, TF_Z + k * TF_H]))                      # (the shorter wheelbases on top)
    m += [box([x - 1.5, -16.4, 0], [x + 1.5, 16.4, TF_Z]) for x in np.linspace(-X + 1.5, X - 1.5, 5 if L > 80 else 4)]
    return union(m)


@solid
def long_frames():
    """Fifteen long frames for tandem-axle trucks, 25 ft over the bumper: three stacks of five on their bearers."""
    return _frame_stacks(86.0, 5, True)


@solid
def short_frames():
    """Fifteen short frames for single-axle trucks, 19 ft long, in three stacks of five."""
    return _frame_stacks(65.0, 5, False)


@solid
def stanchion():
    """One hold-down frame: two posts with their feet, the beam that clamps the stacks with a pad over each, gussets and pins. Prints flat."""
    H = TF_Z + 5 * TF_H + 0.45
    t = 1.6
    q = [ext_z(rrect(s * 17.8 - 0.85, 0.0, s * 17.8 + 0.85, H + 2.4, 0.2), 0, t) for s in (-1, 1)]
    q += [ext_z(rrect(-18.65, H + 0.35, 18.65, H + 2.4, 0.3), 0, t), ext_z(rrect(-17.8, H + 0.95, 17.8, H + 1.8, 0.2), 0, t + 0.35)]
    q += [ext_z(rrect(y - 4.4, H, y + 4.4, H + 0.7, 0.15), 0, t) for y in (-TF_P, 0, TF_P)]
    for s in (-1, 1):
        xa, xb = sorted((s * 16.9, s * 18.9))
        q.append(ext_z(rrect(xa, 0.0, xb, 1.6, 0.2), 0, t + 0.4))
        q += [M.cylinder(0.5, 0.42, 0.42, 6).translate([s * 17.8, z, t - 0.02]) for z in (0.8, 5.5, 8.5, 11.5, H + 1.4)]
    return union(q)


# ------------------------------------------------------------------ drive axles
AX_Z = 2.4


@solid
def axle_skid():
    """Four rear axle housings on a skid: banjo centers with their bolted covers, tapered tubes, spring seats and brake drums."""
    h = AX_Z
    m = [_plank_skid(25.0, 32.6, h, plank=2.78)]
    r = 1.05
    for i in range(4):
        x = -9.0 + 6.0 * i
        zc = h + 2.6
        yo = 0.9 if i % 2 else -0.9                                          # the centers staggered, as they nest
        m += [cyl_y(-13.4, 13.4, x, zc, r, 32), along_y(keel(x, zc, r, h - 0.0), -13.4, 13.4)]
        for s in (-1, 1):
            m += [cyl_y(*sorted((s * 11.6, s * 14.6)), x, zc, 2.45, 56), along_y(keel(x, zc, 2.45, h), *sorted((s * 11.6, s * 14.6))), cyl_y(*sorted((s * 11.2, s * 11.65)), x, zc, 2.75, 56) ^ box([-50, -50, h - 0.1], [50, 50, 50]), along_y(keel(x, zc, 2.6, h), *sorted((s * 11.2, s * 11.65))), cyl_y(*sorted((s * 14.5, s * 15.7)), x, zc, 1.3, 32), along_y(keel(x, zc, 1.3, h), *sorted((s * 14.5, s * 15.7)))]
            m += [box([x - 1.3, s * 8.0 - 1.2, h - 0.01], [x + 1.3, s * 8.0 + 1.2, zc + 1.45])] + [bolt_z(x + a, s * 8.0 + b, zc + 1.45, 0.26, 0.45) for a in (-0.8, 0.8) for b in (-0.8, 0.8)]
            m.append(M.hull_points([(x + a * 0.8, yo + s * 1.8, z) for a in (-1.9, 1.9) for z in (h, zc + 1.0)] + [(x + a, s * 6.0, z) for a in (-0.95, 0.95) for z in (h, zc + 0.6)]))
        m += [M.cylinder(zc - h + 1.5, 2.75, 2.75, 48).translate([x, yo, h - 0.01]), M.cylinder(0.55, 2.35, 2.35, 48).translate([x, yo, zc + 1.45]), M.cylinder(1.1, 1.5, 1.1, 32).translate([x, yo, zc + 1.95]), M.cylinder(1.0, 0.75, 0.75, 24).translate([x, yo, zc + 3.0]), M.cylinder(0.5, 1.1, 1.1, 24).translate([x, yo, zc + 3.6])]
        m += [bolt_z(x + 1.95 * math.cos(math.radians(a)), yo + 1.95 * math.sin(math.radians(a)), zc + 2.0, 0.24, 0.3) for a in range(0, 360, 36)]
    return union(m)


def scene_frames():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 1.2
    for fn, l, col in ((long_frames, 86.0, "Black"), (short_frames, 65.0, "Brown")):
        m = fn()
        bb = m.bounding_box()
        _place(s, m, "Cocoa Brown", (TF_Z, col), x - bb[0] + (bb[0] + bb[3]) / 2, zd)
        for dx in (-l / 2 + 13.4, l / 2 - 24.6):
            F._put(s, "Sunflower Yellow", stanchion().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([x - bb[0] + dx, 0, zd]))
        x += bb[3] - bb[0] + 1.3
    _place(s, axle_skid(), "Cocoa Brown", (AX_Z, "Titan Gray"), x + 12.5, zd)
    return s


SCENES = {"boxends": scene_boxends, "frames": scene_frames}
