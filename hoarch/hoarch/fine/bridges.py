"""Bridge parts (December 2026): abutment pairs and piers in rock-faced cut stone and board-formed concrete, to
set under the common HO girder and truss bridges, and a pack of cast steel bridge shoes. The abutments and
piers are for the 0.4 mm nozzle at 0.20 mm layers (big, plain-coloured, fast); the shoes for the 0.2 mm nozzle.

Sizes (HO mm):
  - bridge seat SEAT_Z over the footing's foot, the seat WIDTH wide across the track and SEAT_D deep, so a single
    track bridge up to 40 mm wide (Micro Engineering, Atlas and Walthers single-track girders) sits with room;
  - the backwall stands BACK_DECK over the seat for deck girder bridges (girder, ties and the shoes under it), or
    BACK_THRU for through girder and truss bridges, whose floor is close to the bearings;
  - piers carry their seat at SEAT_Z too, so one stands between two abutments under two spans.
Local frame: x across the track, y back into the bank (the breast's face at y = 0, facing -y), z up."""
import math

import numpy as np
from manifold3d import Manifold as M

from .kit import B, C, D, U, CX, hexz
from .base import _p, entry, put

SEAT_Z = 45.0
WIDTH = 60.0
SEAT_D = 10.0
BACK_T = 6.0
BACK_DECK = 23.0
BACK_THRU = 7.0
WING = 40.0
WING_U = 26.0       # stone abutments: the U wings' length back from the breast
WING_T = 7.0
SPLAY = 30.0
FOOT = 3.0          # the footing course
COURSE = 4.4        # stone course height
JOINT = 0.45        # mortar joints
CAP = 2.6           # coping
STONE = "Gray"
CONCRETE = "Bone White"


# ================================================================== stone faces
def stone_face(L, tops, seed, v0=FOOT, course=COURSE, quoins=(True, True), breaks=()):
    """Rock-faced ashlar on a wall face: courses of pillowed blocks with sunk joints over u in [0, L], v from v0
    to the top tops(u) (a whole number of courses), the face plane y = 0, the blocks standing 0.35 mm proud
    of it and embedded 0.7 mm into the core behind (whose face is at y = 0.6). Quoins at the ends are long
    and short blocks in turn."""
    rng = np.random.default_rng(seed)
    out = []
    v = v0
    k = 0
    while True:
        v1 = v + course
        u = 0.0
        first = True
        while u < L - 0.3:
            if first and quoins[0]:
                w = 8.5 if k % 2 == 0 else 5.0
            else:
                w = rng.uniform(5.0, 10.5)
            if u + w > L - 3.0:
                w = L - u
            u1 = min(L, u + w)
            for bk in breaks:
                if u + 1.5 < bk < u1 - 0.01:
                    u1 = bk
                    break
            top = min(tops(u + 0.3), tops(u1 - 0.3))
            if v1 <= top + 1e-6:
                a0, a1, b0, b1 = u + JOINT / 2, u1 - JOINT / 2, v + JOINT / 2, v1 - JOINT / 2
                bulge = rng.uniform(0.25, 0.5)
                ins = rng.uniform(0.35, 0.6)
                pts = [(x, 0.7, z) for x in (a0, a1) for z in (b0, b1)] + [(x, 0.0, z) for x in (a0, a1) for z in (b0, b1)]
                cu, cv = rng.uniform(-0.25, 0.25) * (a1 - a0), rng.uniform(-0.2, 0.2) * (b1 - b0)
                mid = ((a0 + a1) / 2 + cu, -bulge, (b0 + b1) / 2 + cv)
                pts += [(x, -bulge * 0.7, z) for x in (a0 + ins, a1 - ins) for z in (b0 + ins, b1 - ins)] + [mid]
                out.append(M.hull_points(pts))
            u = u1
            first = False
        v = v1
        k += 1
        if v + course > max(tops(x) for x in np.linspace(0.3, L - 0.3, 25)) + 1e-6:
            break
    return out


def steps(L, top0, top1, n, v0=FOOT, course=COURSE):
    """A stepped top: n treads from top0 at u = 0 down to top1, each snapped to the courses."""
    hs = [v0 + course * round((top0 - (top0 - top1) * i / max(n - 1, 1) - v0) / course) for i in range(n)]

    def f(u):
        i = min(n - 1, int(u / (L / n)))
        return hs[i]
    return f, hs


# ================================================================== abutments
def _wing_xform(m, s, hw):
    """Local wing (along u = x from its root, face at y = 0 facing -y) to the abutment: splayed SPLAY degrees
    off the track's line, its root at the breast's corner; s = -1 mirrors it to the left."""
    m = m.rotate([0, 0, 90 - SPLAY]).translate([hw, 0, 0])
    return m.mirror([1, 0, 0]) if s < 0 else m


def abutment_stone(back=BACK_DECK, seed=11):
    """A rock-faced cut stone U abutment, one piece printed upright: the breast in pillowed ashlar courses with
    long-and-short quoins, a dressed coping under the bridge seat, the seat with two pairs of bearing blocks in a
    notch between the wing walls, the backwall rising behind it in ashlar, the wing walls running straight back
    into the bank in ashlar to a coping all round, and a footing course."""
    hw = WIDTH / 2
    zs = SEAT_Z
    zt = zs + back
    depth = SEAT_D + BACK_T
    core = [B(-hw, 0.6, 0, hw, depth, zs - CAP), B(-hw, SEAT_D + 0.6, zs - 0.01, hw, depth, zt - CAP)]
    ms = []
    top_b = FOOT + COURSE * math.floor((zs - CAP - FOOT) / COURSE)
    core[0] = U(core[0], B(-hw, 0.6, 0, hw, depth, top_b), B(-hw, 2.0, top_b - 0.01, hw, depth, zs - CAP))
    ms += [b.translate([-hw, 0, 0]) for b in stone_face(WIDTH, lambda u: top_b, seed)]
    # the coping under the seat and the seat itself
    ms.append(B(-hw - 0.6, -0.8, top_b, hw + 0.6, SEAT_D + 0.5, zs))
    ms.append(M.hull_points([(x, y, z) for x in (-hw - 0.6, hw + 0.6) for (y, z) in ((-0.8, top_b), (0.0, top_b - 1.0), (0.6, top_b), (0.6, top_b - 1.0))]))
    for x in (-13.0, -7.0, 7.0, 13.0):                               # bearing blocks
        ms.append(B(x - 2.6, 1.2, zs - 0.01, x + 2.6, SEAT_D - 1.2, zs + 1.2))
    # the backwall's ashlar and its coping
    tb = FOOT + COURSE * math.floor((zt - CAP - zs - FOOT) / COURSE)
    if back > 10.0:
        bw = [b.translate([-hw, SEAT_D, zs - FOOT]) for b in stone_face(WIDTH, lambda u: tb, seed + 1)]
        ms += bw
        core.append(B(-hw, SEAT_D + 0.6, zs - 0.01, hw, depth, zs - FOOT + tb))
        zbc = zs - FOOT + tb
    else:
        core.append(B(-hw, SEAT_D, zs - 0.01, hw, depth, zt - CAP))
        zbc = zt - CAP
    ms.append(B(-hw + WING_T - 0.1, SEAT_D - 0.7, zbc - 0.01, hw - WING_T + 0.1, depth + 0.3, zt))
    # U wing walls running straight back into the bank, flush with the breast's ends, full height, so the bridge
    # seat sits in a notch between them; ashlar on their outer faces and on their fronts above the seat
    wu = WING_U
    tw = FOOT + COURSE * math.floor((zt - CAP - FOOT) / COURSE)
    for s in (-1, 1):
        x0, x1 = (-hw, -hw + WING_T) if s < 0 else (hw - WING_T, hw)
        core.append(B(x0 + (0.6 if s < 0 else 0), 0.6, 0, x1 - (0.6 if s > 0 else 0), wu, tw))
        core.append(B(x0, 0.6, top_b - 0.01, x1, wu, tw))
        side = [b.rotate([0, 0, -90]).translate([-hw, wu, 0]) for b in stone_face(wu, lambda u: tw, seed + 5 + s, quoins=(False, True))]
        ms += [b.mirror([1, 0, 0]) for b in side] if s > 0 else side
        front = [b.translate([x0, 0, zs - FOOT]) for b in stone_face(WING_T, lambda u: tw - (zs - FOOT), seed + 8 + s, quoins=(False, False))]
        ms += front
        ms.append(B(x0 - (0.7 if s < 0 else 0), -0.7, tw - 0.01, x1 + (0.7 if s > 0 else 0), wu + 0.01, zt))   # coping
    ms += core
    ms.append(M.hull_points([(x, y, z) for x in (-hw - 1.6, hw + 1.6) for (y, z) in ((-1.6, 0.0), (-1.6, FOOT - 0.6), (-0.2, FOOT), (wu + 1.6, 0.0), (wu + 1.6, FOOT))]))
    m = U(ms)
    return m.trim_by_plane((0, 0, 1), 0.0)


def board_lines(L, H, pitch=2.2, depth=0.25, gap=0.3, v0=FOOT):
    """Board-form joints on a face (u along, v up, face at y = 0, cut into +y), with rows of form-tie holes."""
    cuts = [B(-1, -1, v, L + 1, depth, v + gap) for v in np.arange(v0 + pitch, H, pitch)]
    for v in np.arange(v0 + 4.4, H - 2.0, 6.6):
        for u in np.arange(4.0, L - 2.0, 8.0):
            cuts.append(CX(0, 1, 0, 0, 0.32, 10).rotate([0, 0, 90]).translate([u, -0.5, v]))
    return cuts


def abutment_concrete(back=BACK_DECK):
    """A board-formed concrete abutment, one piece printed upright: the breast with its board lines and form-tie
    holes between chamfered corner pilasters, a projecting coping and bridge seat with bearing pads, the backwall
    with its own coping, wing walls splayed back into the bank with sloping copings stopping at end posts, and a
    footing."""
    hw = WIDTH / 2
    zs, zt = SEAT_Z, SEAT_Z + back
    depth = SEAT_D + BACK_T
    br = D(B(-hw, 0, 0, hw, depth, zs - CAP), *[c.translate([-hw, 0, 0]) for c in board_lines(WIDTH, zs - CAP)])
    ms = [br]
    for s in (-1, 1):                                                # corner pilasters
        x = s * (hw - 2.5)
        ms.append(M.hull_points([(x + dx, y, z) for z in (0.0, zs - CAP) for (dx, y) in ((-2.5, 0.0), (2.5, 0.0), (-2.5, 2.0), (2.5, 2.0))] +
                                [(x + dx, -0.8, z) for z in (FOOT, zs - CAP) for dx in (-1.7, 1.7)]))
    ms.append(M.hull_points([(x, y, z) for x in (-hw - 0.8, hw + 0.8) for (y, z) in ((-1.4, zs - CAP + 0.8), (-1.4, zs), (SEAT_D, zs), (SEAT_D, zs - CAP))] +
                            [(x, 0.0, zs - CAP) for x in (-hw - 0.8, hw + 0.8)]))
    for x in (-13.0, -7.0, 7.0, 13.0):
        ms.append(B(x - 2.4, 1.0, zs - 0.01, x + 2.4, SEAT_D - 1.4, zs + 0.8))
    bwall = D(B(-hw, SEAT_D, zs - 0.01, hw, depth, zt - 1.8),
              *[c.translate([-hw, SEAT_D, zs - FOOT]) for c in board_lines(WIDTH, back + FOOT - 1.8, v0=FOOT)])
    ms.append(bwall)
    ms.append(B(-hw - 0.4, SEAT_D - 0.8, zt - 1.8, hw + 0.4, depth + 0.4, zt))
    z_end = max(14.0, zs * 0.35)
    for s in (-1, 1):
        prof = lambda u: zt - 1.8 - (zt - 1.8 - z_end) * u / WING  # noqa: E731
        wall = M.hull_points([(u, y, z) for y in (0.0, WING_T) for (u, z) in ((0.0, 0.0), (WING, 0.0), (WING, z_end), (0.0, zt - 1.8))])
        wall = D(wall, *board_lines(WING, zt))
        cop = M.hull_points([(u, y, prof(u) + dz) for u in (0.0, WING) for y in (-0.8, WING_T + 0.4) for dz in (-0.01, 1.8)])
        post = B(WING - 3.0, -1.0, 0, WING + 0.6, WING_T + 0.6, z_end + 3.2)
        ms.append(_wing_xform(U(wall, cop, post), s, hw))
        ms.append(_wing_xform(B(-1.0, 0.0, 0, 6.0, WING_T, zt - 1.8), s, hw))
    ms.append(M.hull_points([(x, y, z) for x in (-hw - 2.0, hw + 2.0) for (y, z) in ((-2.0, 0.0), (-2.0, FOOT - 0.8), (-0.2, FOOT), (depth, 0.0), (depth, FOOT))]))
    for s in (-1, 1):
        ms.append(_wing_xform(B(0, -2.0, 0, WING + 1.6, WING_T + 0.8, FOOT - 0.8), s, hw))
    return U(ms).trim_by_plane((0, 0, 1), 0.0)


# ================================================================== piers
def pier_stone(seed=21):
    """A rock-faced stone pier with a pointed cutwater at each end, one piece printed upright: ashlar on the two
    long faces and the four nose faces, a footing course, a dressed coping with the bearing blocks for two spans."""
    L, t, nose = WIDTH - 4.0, 16.0, 8.0
    zs = SEAT_Z
    top = FOOT + COURSE * math.floor((zs - CAP - FOOT) / COURSE)
    sec = [(-L / 2 - nose, 0.0), (-L / 2, -t / 2), (L / 2, -t / 2), (L / 2 + nose, 0.0), (L / 2, t / 2), (-L / 2, t / 2)]
    from manifold3d import CrossSection as CS, JoinType
    core = M.extrude(CS([np.array(sec)]).offset(-0.6, JoinType.Miter), top)
    ms = [core]
    for s in (-1, 1):                                                 # long faces
        f = stone_face(L, lambda u: top, seed + s, quoins=(False, False))
        ms += [b.translate([-L / 2, -t / 2, 0]).mirror([0, 1, 0]) if s > 0 else b.translate([-L / 2, -t / 2, 0]) for b in f]
    fl = math.hypot(nose, t / 2)
    ang = math.degrees(math.atan2(t / 2, nose))
    for ex in (-1, 1):                                                # nose faces
        for s in (-1, 1):
            for b in stone_face(fl, lambda u: top, seed + 10 + ex + 3 * s, quoins=(False, False)):
                m = b.rotate([0, 0, ang]).translate([L / 2, -t / 2, 0])
                m = m.mirror([0, 1, 0]) if s > 0 else m
                ms.append(m.mirror([1, 0, 0]) if ex < 0 else m)
    cap = M.hull_points([(x * (1 + 1.0 / (L / 2 + nose)), y * (1 + 1.4 / (t / 2)), z) for x, y in sec for z in (top - 0.01, zs)])
    ms.append(cap)
    for x in (-13.0, -7.0, 7.0, 13.0):
        for s in (-1, 1):
            ms.append(B(x - 2.6, s * 0.8, zs - 0.01, x + 2.6, s * (t / 2 - 0.4), zs + 1.2))
    ms.append(M.hull_points([(x * (1 + 2.0 / (L / 2 + nose)), y * (1 + 2.0 / (t / 2)), z) for x, y in sec for z in (0.0, FOOT - 0.6)] +
                            [(x, y, FOOT) for x, y in sec]))
    return U(ms).trim_by_plane((0, 0, 1), 0.0)


def pier_concrete():
    """A round-nosed board-formed concrete pier, battered 1 in 24, one piece printed upright: the shaft with its
    board lines, a projecting coping cap with bearing pads for two spans, a stepped footing."""
    L = WIDTH - 12.0
    zs = SEAT_Z
    h = zs - CAP

    def stadium(t, z, grow=0.0):
        r = t / 2 + grow
        return [(x + r * math.cos(a), r * math.sin(a), z) for x in (-L / 2, L / 2)
                for a in np.linspace(-math.pi / 2, math.pi / 2, 24) * (1 if x > 0 else -1) + (0 if x > 0 else math.pi)]
    t0, t1 = 18.0, 18.0 - 2 * h / 24
    shaft = M.hull_points(stadium(t0, 0.0) + stadium(t1, h))
    cuts = []
    for z in np.arange(FOOT + 2.2, h - 0.5, 2.2):                    # board lines: a shallow band round the shaft
        t = t0 + (t1 - t0) * z / h
        ring = D(M.hull_points(stadium(t, z, 1.0) + stadium(t, z + 0.3, 1.0)), M.hull_points(stadium(t, z - 0.1, -0.25) + stadium(t, z + 0.4, -0.25)))
        cuts.append(ring)
    ms = [D(shaft, *cuts)]
    ms.append(M.hull_points(stadium(t1, h - 1.4, 0.0) + stadium(t1, h, 1.4) + stadium(t1, zs, 1.4)))
    for x in (-13.0, -7.0, 7.0, 13.0):
        for s in (-1, 1):
            ms.append(B(x - 2.4, s * 0.8, zs - 0.01, x + 2.4, s * 6.0, zs + 0.8))
    ms.append(M.hull_points(stadium(t0, 0.0, 2.0) + stadium(t0, FOOT - 0.8, 2.0) + stadium(t0, FOOT, 0.0)))
    return U(ms).trim_by_plane((0, 0, 1), 0.0)


# ================================================================== bridge shoes (0.2 mm nozzle)
def shoe_fixed():
    """A cast steel fixed bearing: the sole plate with four anchor bolt nuts, the ribbed pedestal, the pin with
    its end nuts, and the saddle the girder sits on."""
    ms = [B(-3.6, -4.4, 0, 3.6, 4.4, 0.8)]
    for x in (-2.7, 2.7):
        for y in (-3.5, 3.5):
            ms.append(hexz(x, y, 0.8 - 0.02, 0.42, 0.35))
    ms.append(M.hull_points([(x, y, 0.79) for x in (-2.0, 2.0) for y in (-4.2, 4.2)] + [(x, y, 3.0) for x in (-0.9, 0.9) for y in (-4.2, 4.2)]))
    for y in (-1.8, 0.0, 1.8):                                        # ribs
        ms.append(M.hull_points([(x, y + dy, z) for dy in (-0.25, 0.25) for (x, z) in ((-3.0, 0.8), (3.0, 0.8), (-0.9, 3.0), (0.9, 3.0))]))
    pin = M.cylinder(7.6, 0.85, 0.85, 24).rotate([-90, 0, 0]).translate([0, -3.8, 3.4])
    ms.append(pin)
    for y in (-3.95, 3.95):
        ms.append(M.cylinder(0.35, 0.8, 0.8, 6).rotate([-90, 0, 0]).translate([0, y - 0.17, 3.4]))
    ms.append(M.hull_points([(x, y, 3.4) for x in (-0.85, 0.85) for y in (-3.4, 3.4)] + [(x, y, 4.9) for x in (-3.2, 3.2) for y in (-3.6, 3.6)] +
                            [(x, y, 5.5) for x in (-3.2, 3.2) for y in (-3.6, 3.6)]))
    return U(ms)


def shoe_rocker():
    """A cast steel expansion rocker: the sole plate with its anchor nuts and keeper bars, the rocker segment
    standing on it with its web stiffeners, the pin and the saddle on top."""
    ms = [B(-4.4, -5.4, 0, 4.4, 5.4, 0.8)]
    for x in (-3.6, 3.6):
        for y in (-4.6, 4.6):
            ms.append(hexz(x, y, 0.78, 0.42, 0.35))
    for y in (-4.75, 4.75):                                           # keeper bars either side of the rocker
        ms.append(B(-2.6, y - 0.3, 0.79, 2.6, y + 0.3, 1.5))
    R = 4.0
    seg = D(M.cylinder(8.4, R, R, 72).rotate([-90, 0, 0]).translate([0, -4.2, R + 0.55]), B(-6, -5, 1.9, 6, 5, 20))
    seg = U(seg, M.hull_points([(x, y, z) for y in (-4.2, 4.2) for (x, z) in ((-2.7, 1.89), (2.7, 1.89), (-0.95, 4.4), (0.95, 4.4))]))
    ms.append(seg.trim_by_plane((0, 0, 1), 0.6))
    for y in (-1.6, 1.6):
        ms.append(M.hull_points([(x, y + dy, z) for dy in (-0.25, 0.25) for (x, z) in ((-2.4, 1.6), (2.4, 1.6), (-0.6, 4.4), (0.6, 4.4))]))
    ms.append(M.cylinder(7.6, 0.85, 0.85, 24).rotate([-90, 0, 0]).translate([0, -3.8, 4.8]))
    for y in (-3.95, 3.95):
        ms.append(M.cylinder(0.35, 0.8, 0.8, 6).rotate([-90, 0, 0]).translate([0, y - 0.17, 4.8]))
    ms.append(M.hull_points([(x, y, 4.8) for x in (-0.85, 0.85) for y in (-3.4, 3.4)] + [(x, y, 6.3) for x in (-3.2, 3.2) for y in (-3.6, 3.6)] +
                            [(x, y, 6.9) for x in (-3.2, 3.2) for y in (-3.6, 3.6)]))
    return U(ms)


# ================================================================== scenes and designs
def _span(L):
    from ..yard import span_girder
    return span_girder(L)


def scene_abutments(fn, colour, back):
    """The pair facing each other across a 110 mm gap with a stand-in deck girder span on their seats."""
    def scene():
        mats = {}
        gap = 110.0
        a = fn()
        for s in (-1, 1):
            m = a if s > 0 else a.rotate([0, 0, 180])
            m = m.translate([0, s * gap / 2, 0])
            mats.setdefault(colour.replace(" ", "_").lower(), []).append(m)
        if back > 10:
            sp = _span(gap + 2 * SEAT_D - 2.0)
            mats.setdefault("iron_gray_metallic", []).append(sp.translate([0, 0, SEAT_Z + 1.2]))
        else:
            from .kit import B as Bx
            Ls = gap + 2 * SEAT_D - 2.0
            g = U([Bx(s * 17.0 - 0.8, -Ls / 2, SEAT_Z + 0.8, s * 17.0 + 0.8, Ls / 2, SEAT_Z + 14.0) for s in (-1, 1)] +
                  [Bx(-17.0, -Ls / 2, SEAT_Z + 0.8, 17.0, Ls / 2, SEAT_Z + 2.2)] +
                  [Bx(s * 17.0 - 1.6, y - 0.4, SEAT_Z + 0.8, s * 17.0 + 1.6, y + 0.4, SEAT_Z + 14.0) for s in (-1, 1)
                   for y in np.linspace(-Ls / 2 + 2, Ls / 2 - 2, 9)])
            mats.setdefault("iron_gray_metallic", []).append(g)
        return mats
    return scene


def scene_pier(fn, colour):
    def scene():
        mats = {colour.replace(" ", "_").lower(): [fn()]}
        for s in (-1, 1):
            sp = _span(70.0).translate([0, s * 36.0, SEAT_Z + 1.2])
            mats.setdefault("iron_gray_metallic", []).append(sp)
        return mats
    return scene


def scene_shoes():
    mats = {}
    for i in range(4):
        put(mats, shoe_fixed(), "Iron Gray Metallic", None, -14.0 + i * 9.5, -7.0, 0.0)
        put(mats, shoe_rocker(), "Iron Gray Metallic", None, -14.0 + i * 9.5, 7.0, 0.0)
    return mats


def _x(ebay, car_, era, colors, ship=6.5, pack=1.5):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


STEAM = "Steam / Modern (1900s-present)"
TRANS = "Transition / Modern (1940s-present)"
DECKFIT = ("deck girder bridges: the backwall stands 23 mm (0.9 in) over the bridge seat, for a girder about 18 mm deep "
           "on our bridge shoes with its ties; seats 60 mm wide, for single-track bridges up to 40 mm wide")
THRUFIT = ("through girder and truss bridges: the backwall stands 7 mm (0.28 in) over the bridge seat, level with a "
           "through bridge's floor; seats 60 mm wide, for single-track bridges up to 40 mm wide")
BVIEWS = {"hero": [-62, 18, 60, 0.80, [0, 0, 0]], "rear": [118, 20, 60, 0.82, [0, 0, 0]]}
SVIEWS = {"hero": [-30, 34, 60, 0.9, [0, 0, 0]], "rear": [150, 34, 60, 0.9, [0, 0, 0]]}

ENTRIES = [
    entry("abutstone", "S", "Cut Stone Bridge Abutments, Deck Girder", 1,
          "A pair of rock-faced cut stone abutments for a deck girder bridge, 68 mm tall: the breast in pillowed ashlar "
          "courses with long-and-short quoins, a dressed coping under the bridge seat, two pairs of bearing blocks, the "
          "backwall in ashlar, and U wing walls running straight back into the bank, ashlar on their faces and a coping "
          "all round; the seat sits in a 46 mm notch between them.",
          [_p("Abutment-stone-deck", abutment_stone, STONE, 2)],
          "32.99", "HO Scale Cut Stone Bridge Abutments, Pair | For Deck Girder Bridges | Printed | 1:87",
          ["bridge abutment", "stone abutment", "deck girder", "bridge parts", "railroad bridge", "cut stone",
           "ho bridge", "masonry", "bridge pier"],
          _x("HO Cut Stone Bridge Abutments Pair for Deck Girder Bridges 1:87 Printed", DECKFIT, STEAM, "Gray"),
          scene=scene_abutments(abutment_stone, STONE, BACK_DECK), views=BVIEWS),
    entry("abutstonethru", "S", "Cut Stone Bridge Abutments, Through Girder", 1,
          "A pair of rock-faced cut stone abutments for a through girder or truss bridge, 52 mm tall: the breast in "
          "pillowed ashlar with long-and-short quoins, a dressed coping and bridge seat with two pairs of bearing blocks, "
          "a low backwall level with the bridge floor, and U wing walls running straight back into the bank under a coping.",
          [_p("Abutment-stone-thru", lambda: abutment_stone(BACK_THRU, 13), STONE, 2)],
          "29.99", "HO Scale Cut Stone Bridge Abutments, Pair | For Through Girder and Truss Bridges | Printed | 1:87",
          ["bridge abutment", "stone abutment", "through girder", "truss bridge", "bridge parts", "railroad bridge",
           "cut stone", "ho bridge", "masonry"],
          _x("HO Cut Stone Bridge Abutments Pair for Through Girder Truss Bridge 1:87", THRUFIT, STEAM, "Gray"),
          scene=scene_abutments(lambda: abutment_stone(BACK_THRU, 13), STONE, BACK_THRU), views=BVIEWS),
    entry("abutconc", "S", "Concrete Bridge Abutments, Deck Girder", 1,
          "A pair of board-formed concrete abutments for a deck girder bridge, 68 mm tall: the breast with its board "
          "lines and form-tie holes between chamfered corner pilasters, a projecting coping and bridge seat with four "
          "bearing pads, the backwall with its coping, and wing walls splayed back into the bank under sloping copings "
          "that stop at end posts.",
          [_p("Abutment-concrete-deck", abutment_concrete, CONCRETE, 2)],
          "29.99", "HO Scale Concrete Bridge Abutments, Pair | For Deck Girder Bridges | Printed | 1:87",
          ["bridge abutment", "concrete abutment", "deck girder", "bridge parts", "railroad bridge", "board formed",
           "ho bridge", "modern railroad", "bridge pier"],
          _x("HO Concrete Bridge Abutments Pair for Deck Girder Bridges 1:87 Printed", DECKFIT, TRANS, "Bone White (concrete)"),
          scene=scene_abutments(abutment_concrete, CONCRETE, BACK_DECK), views=BVIEWS),
    entry("abutconcthru", "S", "Concrete Bridge Abutments, Through Girder", 1,
          "A pair of board-formed concrete abutments for a through girder or truss bridge, 52 mm tall: the breast with "
          "its board lines and form-tie holes between corner pilasters, the coping and bridge seat with four bearing pads, "
          "a low backwall level with the bridge floor, and wing walls splayed back under sloping copings to end posts.",
          [_p("Abutment-concrete-thru", lambda: abutment_concrete(BACK_THRU), CONCRETE, 2)],
          "27.99", "HO Scale Concrete Bridge Abutments, Pair | For Through Girder and Truss Bridges | Printed | 1:87",
          ["bridge abutment", "concrete abutment", "through girder", "truss bridge", "bridge parts", "railroad bridge",
           "board formed", "ho bridge", "modern railroad"],
          _x("HO Concrete Bridge Abutments Pair for Through Girder Truss Bridge 1:87", THRUFIT, TRANS, "Bone White (concrete)"),
          scene=scene_abutments(lambda: abutment_concrete(BACK_THRU), CONCRETE, BACK_THRU), views=BVIEWS),
    entry("pierstone", "S", "Cut Stone Bridge Pier", 1,
          "A rock-faced cut stone bridge pier 46 mm tall, its seat level with our abutments' so it carries two spans "
          "between them: pointed cutwaters at both ends, ashlar on every face, a footing course and a dressed coping "
          "with bearing blocks for both spans.",
          [_p("Pier-stone", pier_stone, STONE, 1)],
          "17.99", "HO Scale Cut Stone Bridge Pier with Cutwaters | Railroad Bridge Part | Printed | 1:87",
          ["bridge pier", "stone pier", "bridge parts", "railroad bridge", "cut stone", "masonry", "ho bridge",
           "creek crossing", "river bridge"],
          _x("HO Scale Cut Stone Bridge Pier with Cutwaters Railroad Bridge 1:87 Printed",
             "two single-track spans up to 40 mm wide; seat 45 mm over the footing, the same as our abutments", STEAM, "Gray"),
          scene=scene_pier(pier_stone, STONE), views=BVIEWS),
    entry("pierconc", "S", "Concrete Bridge Pier", 1,
          "A round-nosed concrete bridge pier 46 mm tall, battered 1 in 24 with its board lines all round, a projecting "
          "coping cap with bearing pads for two spans and a stepped footing; its seat is level with our abutments'.",
          [_p("Pier-concrete", pier_concrete, CONCRETE, 1)],
          "15.99", "HO Scale Round Nose Concrete Bridge Pier | Railroad Bridge Part | Printed | 1:87",
          ["bridge pier", "concrete pier", "bridge parts", "railroad bridge", "board formed", "ho bridge", "river bridge",
           "creek crossing", "modern railroad"],
          _x("HO Scale Round Nose Concrete Bridge Pier Railroad Bridge Part 1:87 Printed",
             "two single-track spans up to 40 mm wide; seat 45 mm over the footing, the same as our abutments", TRANS,
             "Bone White (concrete)"),
          scene=scene_pier(pier_concrete, CONCRETE), views=BVIEWS),
    entry("shoes", "D", "Bridge Shoes Pack", 2,
          "Cast steel bridge bearings for two girder spans: four fixed shoes (sole plate with anchor nuts, ribbed "
          "pedestal, pin with end nuts, saddle) and four expansion rockers (sole plate with anchor nuts and keeper bars, "
          "the rocker segment with its stiffeners, pin and saddle). Glue them under the girder ends on any bridge seat.",
          [_p("Shoe-fixed", shoe_fixed, "Iron Gray Metallic", 4), _p("Shoe-rocker", shoe_rocker, "Iron Gray Metallic", 4)],
          "10.99", "HO Scale Bridge Shoes, 4 Fixed and 4 Rocker Bearings | Girder Bridge Detail | Printed | 1:87",
          ["bridge shoes", "bridge bearings", "rocker bearing", "girder bridge", "bridge parts", "bridge detail",
           "railroad bridge", "ho bridge", "detail parts"],
          _x("HO Scale Bridge Shoes 4 Fixed and 4 Rocker Bearings Girder Bridge 1:87", "girder bridges (glue under the "
             "girder ends; 7 to 9 mm footprint, 5.5 and 6.9 mm tall)", STEAM, "Iron Gray", ship=4.5, pack=0.75),
          scene=scene_shoes, views=SVIEWS),
]


from .waterfront import ENTRIES as _WATERFRONT   # noqa: E402  (the boat pier rides in this subject)
ENTRIES += _WATERFRONT
