"""Detail primitives for the fine-detail series (December 2026): the 0.2 mm nozzle at 0.10 mm layers on
the H2C, like the rocketry and third-series loads (LOADS_FINE.md).

Everything is in HO millimetres (ft()/inch() convert from full size). The minimums keep every feature
drawable by the 0.2 nozzle and nothing printing on air:
  - nothing narrower than 0.4 mm (two lines): rails and rungs 0.45-0.5 mm, bolt heads 0.6 mm across;
  - raised detail at least 0.2 mm proud (two layers) on top faces, 0.15-0.3 mm on walls;
  - nothing hangs below what carries it: a horizontal cylinder gets a 45 degree keel down to what it
    sits on (hcyl_x / hcyl_y, keel_*), a sphere a 45 degree cone (ball);
  - horizontal members are square bars, so they bridge flat between the posts that carry them.
Each piece is checked with tools/floatcheck.py and tools/strength_audit.py before release.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, FillRule, Manifold as M, OpType

from ..core import ft, inch  # noqa: F401  (re-exported for the subject modules)

EPS = 0.02          # overlap so details fuse into what they sit on
BAR = 0.5           # a rail, rung or brace: 0.5 mm square
S2 = math.sqrt(0.5)


def cs(pts):
    """A cross-section from a polygon, either winding."""
    return CS([np.array(pts, float)], FillRule.EvenOdd)


def U(*ms):
    """Union of solids and lists of solids."""
    flat = []
    for m in ms:
        if m is None:
            continue
        if isinstance(m, (list, tuple)):
            flat.extend(x for x in m if x is not None)
        else:
            flat.append(m)
    flat = [m for m in flat if not m.is_empty()]
    if not flat:
        return M()
    return flat[0] if len(flat) == 1 else M.batch_boolean(flat, OpType.Add)


def D(a, *bs):
    """a minus the union of bs."""
    b = U(*bs)
    return a if b.is_empty() else a - b


def B(x0, y0, z0, x1, y1, z1):
    lo = np.minimum([x0, y0, z0], [x1, y1, z1])
    hi = np.maximum([x0, y0, z0], [x1, y1, z1])
    return M.cube(list(hi - lo)).translate(list(lo))


def Bc(cx, cy, z0, w, d, h):
    """A box centred on (cx, cy) in plan, from z0 up h."""
    return B(cx - w / 2, cy - d / 2, z0, cx + w / 2, cy + d / 2, z0 + h)


def C(x, y, z0, z1, r, seg=40, r2=None):
    """A cylinder (or frustum to r2) standing along z."""
    return M.cylinder(z1 - z0, r, r if r2 is None else r2, seg).translate([x, y, z0])


def CX(x0, x1, y, z, r, seg=40, r2=None):
    return M.cylinder(x1 - x0, r, r if r2 is None else r2, seg).rotate([0, 90, 0]).translate([x0, y, z])


def CY(y0, y1, x, z, r, seg=40, r2=None):
    return M.cylinder(y1 - y0, r, r if r2 is None else r2, seg).rotate([-90, 0, 0]).translate([x, y0, z])


def flat_bottom(m, z=0.0):
    """Cut everything below z (a flat base on the plate)."""
    return m.trim_by_plane((0.0, 0.0, 1.0), z)


def keel_cs(u, z, r, base):
    """The (u, z) outline of a 45 degree keel under a circle of radius r at (u, z), down to ``base``."""
    dz = z - S2 * r - base
    if dz <= 0:
        return CS()
    pts = [(u - S2 * r, z - S2 * r), (u + S2 * r, z - S2 * r), (u + S2 * r - dz, base - 0.01), (u - S2 * r + dz, base - 0.01)]
    if dz > S2 * r * 0.98:               # the tangents cross above the base: a stem 0.9 mm wide below the crossing
        zx = z - 2 * S2 * r
        pts = [(u - S2 * r, z - S2 * r), (u + S2 * r, z - S2 * r), (u, zx)]
        return cs(pts) + CS.square((0.9, zx - base + 0.4)).translate((u - 0.45, base - 0.01))
    return cs(pts)


def hcyl_x(x0, x1, y, z, r, base=None, seg=48):
    """A horizontal cylinder along x; with ``base``, a 45 degree keel under it down to z = base."""
    m = CX(x0, x1, y, z, r, seg)
    if base is not None and z - r > base - 1e-6:
        k = keel_cs(y, z, r, base)
        if not k.is_empty():
            m = m + M.extrude(k, x1 - x0).transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    return m


def hcyl_y(y0, y1, x, z, r, base=None, seg=48):
    m = CY(y0, y1, x, z, r, seg)
    if base is not None and z - r > base - 1e-6:
        k = keel_cs(x, z, r, base)
        if not k.is_empty():
            m = m + M.extrude(k, y1 - y0).transform(np.array([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]], float))
    return m


def ball(x, y, z, r, base=None, seg=40):
    """A sphere; with ``base``, standing on a 45 degree cone (or a stem) down to z = base."""
    m = M.sphere(r, seg).translate([x, y, z])
    if base is not None:
        dz = z - S2 * r - base
        if dz > 0:
            rb = S2 * r - dz
            if rb >= 0.45:
                m = m + C(x, y, base, z - S2 * r + 0.01, rb, seg, S2 * r)
            else:
                zx = z - 2 * S2 * r
                m = m + C(x, y, zx, z - S2 * r + 0.01, 0.05, seg, S2 * r) + C(x, y, base, zx + 0.3, 0.45, 16)
    return m


def _orient(v):
    """A 3x3 rotation taking +z to the unit vector v."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, v))
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    a = np.cross(z, v)
    s = np.linalg.norm(a)
    k = a / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def place(m, origin, axis):
    """Move a solid built along +z from the origin so its axis runs along ``axis`` from ``origin``."""
    T = np.zeros((3, 4))
    T[:, :3] = _orient(axis)
    T[:, 3] = origin
    return m.transform(T)


def rod(p, q, r=0.25, seg=16):
    """A round bar from p to q (for vertical or steep members; flat ones should be bar())."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.linalg.norm(q - p))
    if L < 1e-6:
        return M()
    return place(M.cylinder(L, r, r, seg), p, q - p)


def bar(p, q, w=BAR, h=None):
    """A square bar from p to q (the hull of two small boxes): rails, braces, struts. Its section stays
    level (a flat bottom), so a horizontal bar bridges between what carries it."""
    h = w if h is None else h
    pts = []
    for c in (np.asarray(p, float), np.asarray(q, float)):
        for dx in (-w / 2, w / 2):
            for dy in (-w / 2, w / 2):
                for dz in (-h / 2, h / 2):
                    pts.append((c[0] + dx, c[1] + dy, c[2] + dz))
    return M.hull_points(pts)


def hull(*ms):
    return M.batch_hull([m for m in ms if not m.is_empty()])


def rev(profile, seg=64):
    """Revolve a list of (r, z) about the z axis."""
    return M.revolve(cs(profile), seg)


def rev_x(profile, x0, y, z, seg=64):
    """Revolve (r, t) and lay it along +x from (x0, y, z)."""
    return place(rev(profile, seg), (x0, y, z), (1, 0, 0))


def ext_z(pts, z0, h):
    """Extrude an (x, y) outline from z0 up h."""
    return M.extrude(cs(pts), h).translate([0, 0, z0])


def ext_x(pts, x0, x1):
    """Extrude a (y, z) outline between x0 and x1."""
    return M.extrude(cs(pts), x1 - x0).transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], float))


def ext_y(pts, y0, y1):
    """Extrude an (x, z) outline between y0 and y1."""
    return M.extrude(cs(pts), y1 - y0).transform(np.array([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]], float))


def ring_z(x, y, z0, z1, ro, ri, seg=48):
    return C(x, y, z0, z1, ro, seg) - C(x, y, z0 - 1, z1 + 1, ri, seg)


# ------------------------------------------------------------------ fasteners and small detail (on top faces)
def hexz(x, y, z, s=0.32, h=0.2):
    """A hex bolt head or nut, 0.64 mm across its corners, two layers tall, standing on z."""
    return M.cylinder(h, s, s, 6).translate([x, y, z - EPS])


def bolts_ring(x, y, z, R, n, s=0.3, h=0.2, phase=0.0):
    """Hex heads on a circle on a top face at z."""
    return U([hexz(x + R * math.cos(phase + 2 * math.pi * i / n), y + R * math.sin(phase + 2 * math.pi * i / n), z, s, h)
              for i in range(n)])


def bolts_line(p, q, n, z, s=0.3, h=0.2):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return U([hexz(*(p + (q - p) * i / max(n - 1, 1)), z, s, h) for i in range(n)])


def flange_z(x, y, z, R, t=0.5, n=8, s=0.28):
    """A flange standing on z (axis up): disc, bolt heads round its face."""
    return U(C(x, y, z, z + t, R, 48), bolts_ring(x, y, z + t, R * 0.75, n, s))


def flange_x(x, y, z, R, t=0.5, base=None):
    """A flange on a pipe running along x: a disc (thick t along x) with its keel to ``base``."""
    return hcyl_x(x - t / 2, x + t / 2, y, z, R, base)


def flange_y(x, y, z, R, t=0.5, base=None):
    return hcyl_y(y - t / 2, y + t / 2, x, z, R, base)


def bolt_faces_x(x, y, z, R, n, out=1, s=0.28, h=0.2):
    """Bolt heads round a flange face normal to x (the face at x, facing +x or -x): drawn as square
    studs 0.5 mm so they print as small wall bumps."""
    ms = []
    for i in range(n):
        a = 2 * math.pi * i / n
        yy, zz = y + R * math.cos(a), z + R * math.sin(a)
        ms.append(B(x - (EPS if out > 0 else -EPS), yy - s * 0.85, zz - s * 0.85, x + out * h, yy + s * 0.85, zz + s * 0.85))
    return U(ms)


def bolt_faces_y(x, y, z, R, n, out=1, s=0.28, h=0.2):
    ms = []
    for i in range(n):
        a = 2 * math.pi * i / n
        xx, zz = x + R * math.cos(a), z + R * math.sin(a)
        ms.append(B(xx - s * 0.85, y - (EPS if out > 0 else -EPS), zz - s * 0.85, xx + s * 0.85, y + out * h, zz + s * 0.85))
    return U(ms)


def rivet_row(p, q, n, h=0.15, s=0.22):
    """Rivet heads, small square studs, from p to q (on a wall or top face)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return U([B(*(c - (s, s, s)), *(c + (s, s, s))) for c in (p + (q - p) * i / max(n - 1, 1) for i in range(n))])


def handwheel_z(x, y, z, r=0.9, stem=0.7):
    """A valve handwheel on top of a stem standing on z: the rim a flat ring 0.45 wide, two spokes."""
    rim = ring_z(x, y, z + stem, z + stem + 0.3, r, r - 0.45, 32)
    sp = [B(x - r + 0.2, y - 0.22, z + stem, x + r - 0.2, y + 0.22, z + stem + 0.3),
          B(x - 0.22, y - r + 0.2, z + stem, x + 0.22, y + r - 0.2, z + stem + 0.3)]
    return U(rim, sp, C(x, y, z - EPS, z + stem + 0.45, 0.3, 12))


def gate_valve_x(x, y, z, r=0.8, base=None, L=None):
    """A flanged gate valve in a pipe along x: body, flanges, bonnet, stem and handwheel on top."""
    L = 3.0 * r if L is None else L
    ms = [hcyl_x(x - L / 2, x + L / 2, y, z, r * 0.85, base), flange_x(x - L / 2, y, z, r * 1.35, 0.5, base),
          flange_x(x + L / 2, y, z, r * 1.35, 0.5, base), C(x, y, z, z + r * 2.2, r * 0.8, 32),
          C(x, y, z + r * 2.2, z + r * 2.6, r * 1.1, 32)]
    ms.append(handwheel_z(x, y, z + r * 2.6, r * 1.1, 0.6))
    return U(ms)


def gate_valve_y(x, y, z, r=0.8, base=None, L=None):
    return gate_valve_x(0, 0, 0, r, None if base is None else base - z, L).rotate([0, 0, 90]).translate([x, y, z])


def nameplate_y(x, y, z, w=1.6, h=1.0, out=-1, t=0.15):
    """A builder's plate on a wall at y facing out (-1: -y)."""
    return B(x - w / 2, y - out * EPS, z - h / 2, x + w / 2, y + out * t, z + h / 2)


def nameplate_x(x, y, z, w=1.6, h=1.0, out=-1, t=0.15):
    return B(x - out * EPS, y - w / 2, z - h / 2, x + out * t, y + w / 2, z + h / 2)


def placard_x(x, y, z, s=1.1, out=-1, t=0.15):
    return _to_x(placard_y(-y, 0, z, s, out, t), x)


# ------------------------------------------------------------------ structural shapes
def ibeam_x(x0, x1, y, z, h=1.2, w=1.0, tw=0.45, tf=0.4):
    """A wide-flange beam along x, base at z, centred on y (prints standing on its flange)."""
    return U(B(x0, y - w / 2, z, x1, y + w / 2, z + tf), B(x0, y - w / 2, z + h - tf, x1, y + w / 2, z + h),
             B(x0, y - tw / 2, z, x1, y + tw / 2, z + h))


def ibeam_y(y0, y1, x, z, h=1.2, w=1.0, tw=0.45, tf=0.4):
    return U(B(x - w / 2, y0, z, x + w / 2, y1, z + tf), B(x - w / 2, y0, z + h - tf, x + w / 2, y1, z + h),
             B(x - tw / 2, y0, z, x + tw / 2, y1, z + h))


def column(x, y, z0, z1, w=1.0, t=0.4, cap=True):
    """A wide-flange column, its web along x, with a base plate."""
    ms = [B(x - w / 2, y - w / 2, z0, x + w / 2, y - w / 2 + t, z1), B(x - w / 2, y + w / 2 - t, z0, x + w / 2, y + w / 2, z1),
          B(x - t / 2, y - w / 2, z0, x + t / 2, y + w / 2, z1)]
    if cap:
        ms.append(Bc(x, y, z0, w + 0.8, w + 0.8, 0.3))
    return U(ms)


def gusset(p, a, b, t=0.45):
    """A triangular plate with its corner at p and legs to p+a and p+b, t thick normal to its plane."""
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    n = np.cross(a, b)
    n = n / np.linalg.norm(n) * t / 2
    return M.hull_points([tuple(v) for v in (p + n, p - n, p + a + n, p + a - n, p + b + n, p + b - n)])


def truss_plane(p0, p1, up, n, chord=0.6, web=0.45, kind="warren"):
    """A flat truss from p0 to p1 (bottom chord), ``up`` the vector to the top chord, n panels.
    kind: warren (zig-zag), pratt (verticals and diagonals), x (crossed), vert (verticals only)."""
    p0, p1, up = (np.asarray(v, float) for v in (p0, p1, up))
    ms = [bar(p0, p1, chord), bar(p0 + up, p1 + up, chord)]
    for i in range(n + 1):
        a = p0 + (p1 - p0) * i / n
        if kind != "warren" or i in (0, n):
            ms.append(bar(a, a + up, web))
        if i < n:
            b = p0 + (p1 - p0) * (i + 1) / n
            if kind == "warren":
                ms.append(bar(a, b + up, web) if i % 2 == 0 else bar(a + up, b, web))
            elif kind == "pratt":
                ms.append(bar(a + up, b, web))
            elif kind == "x":
                ms += [bar(a, b + up, web), bar(a + up, b, web)]
    return U(ms)


def lattice_tower(x, y, z0, z1, w0, w1, n, chord=0.7, web=0.5):
    """A square lattice tower tapering from w0 at the foot to w1 at the top, n bays of X bracing and
    horizontal girts (the girts bridge between the legs)."""
    def corner(z, sx, sy):
        t = (z - z0) / (z1 - z0)
        w = w0 + (w1 - w0) * t
        return (x + sx * (w / 2 - chord / 2), y + sy * (w / 2 - chord / 2), z)
    ms = []
    cs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for sx, sy in cs:
        ms.append(bar(corner(z0, sx, sy), corner(z1, sx, sy), chord))
        ms.append(Bc(corner(z0, sx, sy)[0], corner(z0, sx, sy)[1], z0, chord + 0.8, chord + 0.8, 0.4))
    zs = np.linspace(z0, z1, n + 1)
    for i in range(n + 1):
        for k in range(4):
            a, b = cs[k], cs[(k + 1) % 4]
            if i > 0:
                ms.append(bar(corner(zs[i], *a), corner(zs[i], *b), web))
            if i < n:
                ms.append(bar(corner(zs[i], *a), corner(zs[i + 1], *b), web))
                ms.append(bar(corner(zs[i], *b), corner(zs[i + 1], *a), web))
    return U(ms)


# ------------------------------------------------------------------ access: rails, ladders, grating, stairs
def handrail(pts, h=ft(3.5), post_gap=3.5, mid=True, w=BAR, posts_from=None):
    """A handrail along a polyline of points on the walking surface: square posts, a top rail and a knee
    rail, both bridging between the posts. ``posts_from``: the z the posts start at (default the points' z)."""
    pts = [np.asarray(p, float) for p in pts]
    ms = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        L = np.linalg.norm(b - a)
        n = max(1, int(math.ceil(L / post_gap)))
        for k in range(n + (1 if i == len(pts) - 2 else 0)):
            p = a + (b - a) * k / n
            z0 = p[2] if posts_from is None else posts_from
            ms.append(Bc(p[0], p[1], z0 - EPS, w, w, p[2] + h - z0 + w / 2))
        ms.append(bar(a + (0, 0, h), b + (0, 0, h), w))
        if mid:
            ms.append(bar(a + (0, 0, h / 2), b + (0, 0, h / 2), w * 0.9))
    return U(ms)


def ladder(x, y, z0, z1, w=ft(1.6), along="x", pitch=ft(1.0), bar_w=0.45):
    """A ladder from z0 to z1 standing in a vertical plane: two rails and rungs. along x: the rungs run
    along x (the ladder's plane is x-z at y); along y: the rungs run along y."""
    if along == "x":
        rails = [(x - w / 2, y), (x + w / 2, y)]
    else:
        rails = [(x, y - w / 2), (x, y + w / 2)]
    ms = [Bc(u, v, z0, bar_w, bar_w, z1 - z0) for u, v in rails]
    for z in np.arange(z0 + pitch * 0.7, z1 - 0.2, pitch):
        ms.append(bar((*rails[0], z), (*rails[1], z), bar_w * 0.9))
    return U(ms)


def grating(x0, y0, x1, y1, z, t=0.5, pitch=0.7, gap=0.3, depth=0.2, along="x"):
    """A grating deck: a plate at top z, its top cut into bearing bars (0.4 mm bars, 0.3 mm gaps)."""
    plate = B(x0, y0, z - t, x1, y1, z)
    cuts = []
    if along == "x":
        for y in np.arange(y0 + 0.4, y1 - 0.4 - gap, pitch):
            cuts.append(B(x0 + 0.4, y, z - depth, x1 - 0.4, y + gap, z + 1))
    else:
        for x in np.arange(x0 + 0.4, x1 - 0.4 - gap, pitch):
            cuts.append(B(x, y0 + 0.4, z - depth, x + gap, y1 - 0.4, z + 1))
    return D(plate, cuts)


def stairs(x0, y0, z0, run, rise, w=ft(3.0), dirn=(1, 0), rails=True):
    """A steel stair from (x0, y0, z0) climbing ``rise`` over ``run`` in direction dirn: solid stringers
    with the treads stepped on top (so every tread stands on the one below), and handrails."""
    n = max(2, int(round(rise / ft(0.7))))
    dx, dy = dirn
    d = np.array([dx, dy, 0.0])
    side = np.array([-dy, dx, 0.0])
    o = np.array([x0, y0, z0])
    ms = []
    for i in range(n):
        a = o + d * run * i / n
        b = o + d * run * (i + 1) / n
        zt = z0 + rise * (i + 1) / n
        p0 = a - side * w / 2
        p1 = b + side * w / 2
        ms.append(B(min(p0[0], p1[0]), min(p0[1], p1[1]), z0, max(p0[0], p1[0]), max(p0[1], p1[1]), zt))
    for s in (-w / 2, w / 2):                         # the stringers: plates up the sides, flush with the steps' bottom
        a = o + side * (s + np.sign(s) * 0.25)
        ms.append(M.hull_points([tuple(a + q) for q in ((0, 0, 0), tuple(d * run), tuple(d * run + (0, 0, rise + 0.4)), (0, 0, 0.8))] +
                                [tuple(a - side * np.sign(s) * 0.3 + q) for q in ((0, 0, 0), tuple(d * run), tuple(d * run + (0, 0, rise + 0.4)), (0, 0, 0.8))]))
    if rails:
        for s in (-w / 2, w / 2):
            a = o + side * (s + np.sign(s) * 0.25)
            ms.append(handrail([a + (0, 0, 0.4), a + d * run + (0, 0, rise)], ft(3.0), 4.0, True))
    return U(ms)


def louvres_y(x0, x1, z0, z1, y, out=-1, pitch=0.6):
    """A louvred panel on a wall at y, facing out (-1: -y): a frame and slanted blades, 0.3 mm proud."""
    ms = [B(x0, y - out * EPS, z0, x1, y + out * 0.3, z0 + 0.4), B(x0, y - out * EPS, z1 - 0.4, x1, y + out * 0.3, z1),
          B(x0, y - out * EPS, z0, x0 + 0.4, y + out * 0.3, z1), B(x1 - 0.4, y - out * EPS, z0, x1, y + out * 0.3, z1)]
    for z in np.arange(z0 + 0.5, z1 - 0.5, pitch):
        ms.append(M.hull_points([(x, y + out * dy, z + dz) for x in (x0 + 0.3, x1 - 0.3)
                                 for dy, dz in ((-EPS, 0.0), (-EPS, 0.42), (0.28, 0.12), (0.28, 0.3))]))
    return U(ms)


def _to_x(m, x):
    """A wall feature built on the wall y=0 (along x) turned onto the wall x=const (along y): (x, y) -> (y, -x)."""
    return m.rotate([0, 0, -90]).translate([x, 0, 0])


def louvres_x(y0, y1, z0, z1, x, out=-1, pitch=0.6):
    return _to_x(louvres_y(-y1, -y0, z0, z1, 0, out, pitch), x)


def door_y(x0, x1, z0, z1, y, out=-1):
    """A personnel door on a wall at y: a frame 0.3 mm proud, the leaf, a vision panel, a lever, hinges."""
    ms = [B(x0 - 0.35, y - out * EPS, z0, x0, y + out * 0.3, z1 + 0.35), B(x1, y - out * EPS, z0, x1 + 0.35, y + out * 0.3, z1 + 0.35),
          B(x0 - 0.35, y - out * EPS, z1, x1 + 0.35, y + out * 0.3, z1 + 0.35), B(x0, y - out * EPS, z0, x1, y + out * 0.15, z1),
          B(x0 + 0.35, y - out * EPS, z1 - (z1 - z0) * 0.38, x1 - 0.35, y + out * 0.25, z1 - 0.35),
          B(x1 - 0.7, y - out * EPS, (z0 + z1) / 2 - 0.2, x1 - 0.25, y + out * 0.35, (z0 + z1) / 2 + 0.2)]
    for zh in (z0 + 0.6, z1 - 0.6):
        ms.append(B(x0 - 0.1, y - out * EPS, zh - 0.25, x0 + 0.3, y + out * 0.3, zh + 0.25))
    return U(ms)


def door_x(y0, y1, z0, z1, x, out=-1):
    return _to_x(door_y(-y1, -y0, z0, z1, 0, out), x)


def rollup_x(y0, y1, z0, z1, x, out=-1):
    return _to_x(rollup_y(-y1, -y0, z0, z1, 0, out), x)


def rollup_y(x0, x1, z0, z1, y, out=-1):
    """A roll-up door on a wall at y: slats 0.15 mm proud, guides and the coil hood above (its underside
    at 45 degrees)."""
    ms = [B(x0, y - out * EPS, z0, x1, y + out * 0.12, z1)]
    for z in np.arange(z0 + 0.45, z1 - 0.1, 0.45):
        ms.append(B(x0, y - out * EPS, z - 0.08, x1, y + out * 0.25, z + 0.08))
    ms += [B(x - 0.25, y - out * EPS, z0, x + 0.25, y + out * 0.35, z1) for x in (x0 - 0.25, x1 + 0.25)]
    ms.append(M.hull_points([(x, y + out * dy, z) for x in (x0 - 0.5, x1 + 0.5)
                             for dy, z in ((-EPS, z1 - 0.1), (-EPS, z1 + 1.3), (0.9, z1 + 0.8), (0.9, z1 + 1.3))]))
    return U(ms)


# ------------------------------------------------------------------ vessels, shells, tanks
def tank_x(x0, x1, y, z, R, head=0.5, base=None, seg=72):
    """A horizontal tank along x with ellipsoidal heads (depth head*R); ``base``: a keel to that z."""
    L = x1 - x0
    prof = [(0.0, 0.0)]
    for a in np.linspace(math.pi / 2, 0, 14):
        prof.append((R * math.cos(a), R * head * (1 - math.sin(a))))
    for a in np.linspace(0, math.pi / 2, 14):
        prof.append((R * math.cos(a), L - R * head * (1 - math.sin(a))))
    prof.append((0.0, L))
    m = rev_x(prof, x0, y, z, seg)
    if base is not None:
        k = keel_cs(y, z, R, base)
        if not k.is_empty():
            m = m + M.extrude(k, L - 2 * R * head * 0.6).transform(np.array([[0, 0, 1, x0 + R * head * 0.6], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    return m


def tank_z(x, y, z0, z1, R, top=0.35, seg=72, cone=0.0):
    """A vertical tank on a flat bottom (or a 45 degree cone bottom of height cone): dished top of depth top*R."""
    H = z1 - z0
    prof = [(0.0, 0.0), (R - cone, 0.0)] if cone else [(0.0, 0.0), (R, 0.0)]
    if cone:
        prof.append((R, cone))
    for a in np.linspace(0, math.pi / 2, 14):
        prof.append((R * math.cos(a), H - R * top * (1 - math.sin(a))))
    prof.append((0.0, H))
    return rev(prof, seg).translate([x, y, z0])


def dish_up(R, depth, hub, t=0.6, seg=96):
    """A parabolic dish opening upward, standing on its hub (radius ``hub``) at z=0: the back is a 45
    degree cone from the hub out to the rim, so it prints without supports. Needs hub >= R - depth + t."""
    n = 24
    zi = lambda r: depth * (r / R) ** 2 + t          # the reflector surface
    top = [(R * i / n, zi(R * i / n)) for i in range(n, -1, -1)]
    prof = [(0.0, 0.0), (hub, 0.0), (R, R - hub)] + top
    return rev(prof, seg)


def crate(w, d, h, skids=True):
    """A shipping crate on its skids: sheathing, battens round every face 0.2 mm proud, diagonal braces on
    the long faces, lid cleats."""
    zb = 0.8 if skids else 0.0
    ms = [B(0, 0, zb, w, d, zb + h)]
    if skids:
        ys = [0.0, d - 1.0] + ([d / 2 - 0.5] if d > 8 else [])
        ms += [B(-0.3, y, 0, w + 0.3, y + 1.0, zb + EPS) for y in ys]
    t, bt = 0.2, 0.6
    for (y, o) in ((0.0, -1), (d, 1)):
        xs = [0.0, w - bt] + list(np.linspace(0, w - bt, max(2, int(w / 7)) + 1)[1:-1])
        ms += [B(x, y - o * EPS, zb, x + bt, y + o * t, zb + h) for x in xs]
        ms += [B(0, y - o * EPS, z, w, y + o * t, z + bt) for z in (zb, zb + h - bt)]
        for i in range(len(xs) - 1):
            xa, xb = sorted(xs)[i] + bt, sorted(xs)[i + 1]
            ms.append(M.hull_points([(xa, y - o * EPS, zb + bt), (xa + 0.6, y - o * EPS, zb + bt), (xb, y - o * EPS, zb + h - bt),
                                     (xb - 0.6, y - o * EPS, zb + h - bt), (xa, y + o * t, zb + bt), (xa + 0.6, y + o * t, zb + bt),
                                     (xb, y + o * t, zb + h - bt), (xb - 0.6, y + o * t, zb + h - bt)]))
    for (x, o) in ((0.0, -1), (w, 1)):
        ms += [B(x - o * EPS, 0, z, x + o * t, d, z + bt) for z in (zb, zb + h - bt)]
        ms += [B(x - o * EPS, yy, zb, x + o * t, yy + bt, zb + h) for yy in (0.0, d - bt)]
    for x in np.linspace(1.0, w - 1.6, max(2, int(w / 6)) + 1):
        ms.append(B(x, -t, zb + h - EPS, x + bt, d + t, zb + h + t))
    return U(ms)


def pallet(w=inch(48), d=inch(40), h=inch(5.5)):
    """A stringer pallet: three stringers, top boards with 0.4 mm gaps, three bottom boards (so it stands on
    the plate with a good footprint)."""
    ms = [B(x, 0, 0, x + 1.3, d, 0.45) for x in (0.0, w / 2 - 0.65, w - 1.3)]
    tb = max(0.4, h * 0.22)
    for y in (0.0, d / 2 - 0.3, d - 0.6):
        ms.append(B(0, y, 0, w, y + 0.6, h - tb + EPS))
    n = max(3, int(w / 1.3))
    bw = (w - 0.4 * (n - 1)) / n
    for i in range(n):
        x = i * (bw + 0.4)
        ms.append(B(x, 0, h - tb, x + bw, d, h))
    return U(ms)


def timber(x0, x1, y, z, s=inch(8), h=None):
    """A blocking timber along x, s wide, base at z, centred on y, a check in each end."""
    h = s if h is None else h
    m = B(x0, y - s / 2, z, x1, y + s / 2, z + h)
    return D(m, B(x0 - 1, y - 0.2, z + h * 0.35, x0 + 0.25, y + 0.2, z + h * 0.75),
             B(x1 - 0.25, y - 0.2, z + h * 0.3, x1 + 1, y + 0.2, z + h * 0.65))


def timber_y(y0, y1, x, z, s=inch(8), h=None):
    h = s if h is None else h
    m = B(x - s / 2, y0, z, x + s / 2, y1, z + h)
    return D(m, B(x - 0.2, y0 - 1, z + h * 0.35, x + 0.2, y0 + 0.25, z + h * 0.75))


def band_x(x, y, z0, w, h, t=0.2, bw=0.45):
    """A steel band 0.2 mm proud around a box section (y width w, z0 to z0+h), at x; it stops at z0 (the plate)."""
    return D(B(x - bw / 2, y - w / 2 - t, z0, x + bw / 2, y + w / 2 + t, z0 + h + t), B(x - bw, y - w / 2, z0 - 1, x + bw, y + w / 2, z0 + h))


def band_y(y, x, z0, w, h, t=0.2, bw=0.45):
    return D(B(x - w / 2 - t, y - bw / 2, z0, x + w / 2 + t, y + bw / 2, z0 + h + t), B(x - w / 2, y - bw, z0 - 1, x + w / 2, y + bw, z0 + h))


def tire_flat(x, y, z, r_out, r_in, w, lugs=28):
    """A tyre lying on its side (axle up) at (x, y) from z: rounded shoulders at 45 degrees, tread lugs
    round the outside, the rim's bore."""
    c = min(0.6, w * 0.2)
    prof = [(r_in, 0.0), (r_out - c, 0.0), (r_out, c), (r_out, w - c), (r_out - c, w), (r_in, w)]
    body = rev(prof, 72)
    ms = [body]
    for i in range(lugs):
        a = 360.0 * i / lugs
        ms.append(B(r_out - EPS, -0.3, c, r_out + 0.25, 0.3, w - c).rotate([0, 0, a]))
    return U(ms).translate([x, y, z])


def wheel_flat(x, y, z, r, w, hub=None, holes=8):
    """A steel wheel (rim and disc) lying on its face: the rim, the dished disc with hand holes, the hub."""
    hub = r * 0.35 if hub is None else hub
    ms = [ring_z(0, 0, 0, w, r, r - 0.5, 64), C(0, 0, 0, w * 0.45, r - 0.3, 64)]
    ms.append(C(0, 0, 0, w * 0.75, hub, 32))
    m = U(ms)
    hs = [C(r * 0.62 * math.cos(2 * math.pi * i / holes), r * 0.62 * math.sin(2 * math.pi * i / holes), 0.25, w, r * 0.13, 16)
          for i in range(holes)]
    return D(m, hs, C(0, 0, 0.3, w + 1, hub * 0.4, 16)).translate([x, y, z])


def drum(x, y, z, r=inch(11.25), h=inch(34.5)):
    """A 55 gal drum standing on z: chimes, rolling hoops, two bungs."""
    ms = [C(x, y, z, z + h, r, 40), C(x, y, z + h - 0.3, z + h, r + 0.12, 40)]
    for f in (1 / 3, 2 / 3):
        ms.append(C(x, y, z + h * f - 0.15, z + h * f + 0.15, r + 0.15, 40))
    ms.append(C(x + r * 0.55, y, z + h - EPS, z + h + 0.2, 0.32, 12))
    ms.append(C(x - r * 0.55, y, z + h - EPS, z + h + 0.2, 0.25, 6))
    return U(ms)


def gas_cylinder(x, y, z, r=inch(4.6), h=inch(51), cap=True):
    """A compressed-gas cylinder standing: shoulder at 45 degrees, valve cap."""
    prof = [(0, 0), (r, 0), (r, h - r * 0.7), (r * 0.45, h - r * 0.15), (0, h - r * 0.15)]
    ms = [rev(prof, 28).translate([x, y, z])]
    if cap:
        ms.append(C(x, y, z + h - r * 0.3, z + h + 0.9, max(0.45, r * 0.5), 16))
    return U(ms)


def skid(L, W, h=0.9, x0=0.0, y0=None, n=4):
    """A steel equipment skid: two channels along x and cross members (a solid deck under them so it
    prints flat), lugs at the corners."""
    y0 = -W / 2 if y0 is None else y0
    ms = [B(x0, y0, 0, x0 + L, y0 + W, 0.4)]
    ms += [B(x0, y0, 0, x0 + L, y0 + 0.6, h), B(x0, y0 + W - 0.6, 0, x0 + L, y0 + W, h)]
    for x in np.linspace(x0, x0 + L - 0.6, n):
        ms.append(B(x, y0, 0, x + 0.6, y0 + W, h))
    for x in (x0 + 1.0, x0 + L - 1.0):
        for y, o in ((y0, -1), (y0 + W, 1)):
            ms.append(B(x - 0.5, y - o * EPS, 0, x + 0.5, y + o * 0.45, h + 0.6))
    return U(ms)


def placard_y(x, y, z, s=1.1, out=-1, t=0.15):
    """A diamond placard on a wall at y."""
    sq = B(-s / 2, -s / 2, 0, s / 2, s / 2, t + EPS).rotate([0, 0, 45])
    return place(sq, (x, y - out * EPS, z), (0, out, 0))


def arr(m, n, d):
    """n copies of m stepped by the vector d."""
    return U([m.translate([d[0] * i, d[1] * i, d[2] * i]) for i in range(n)])


def girth_x(x, y, z, R, w=0.45, h=0.15, base=None):
    """A raised band round a horizontal shell (a weld or stiffening ring) at x."""
    return hcyl_x(x - w / 2, x + w / 2, y, z, R + h, base)


def girth_z(x, y, z, R, w=0.45, h=0.2):
    """A raised ring round a vertical shell at height z: its underside at 45 degrees."""
    return rev([(R - 0.1, z - h - w / 2), (R, z - h - w / 2), (R + h, z - w / 2), (R + h, z + w / 2), (R - 0.1, z + w / 2)], 72).translate([x, y, 0])


def bottom_at_zero(m):
    b = m.bounding_box()
    return m.translate([0, 0, -b[2]])


def one_piece(m, name="piece"):
    """Assert the piece is one solid (nothing loose)."""
    parts = [c for c in m.decompose() if abs(c.volume()) > 0.05]
    if len(parts) != 1:
        raise ValueError(f"{name}: {len(parts)} separate bodies, volumes {[round(p.volume(), 2) for p in parts][:8]}")
    return m
