"""Drop-in loads for HO open hoppers and gondolas (December 2026): coal, ballast, crushed stone and iron ore
heaped over each bay for hoppers, coal, scrap and old crossties for gondolas. Each load is one solid insert
sized to a named family of common HO cars, sold two to a sale. For the 0.4 mm nozzle at 0.20 mm layers on
any of the Bambu printers: the lumpy tops hide the layer lines and the inserts print in 25 to 50 minutes.

How an insert sits:
  - hopper: its top plane is the car's inside size at the rim; below that it drops DH with 45 degree
    chamfered ends, so it settles on the end slope sheets with its heap standing proud of the rim;
  - gondola: a block standing on the floor, its top plane GON_DROP below the rim.
Every insert has a 2 mm hole near one end: push a toothpick in and lift the load out.

The car sizes come from the prototypes' inside dimensions, less the model's wall thickness. They are
estimates until a printed insert has been tried in each car (DROPINS.md): change the CARS table and
re-release if one is tight or loose. The stand-in cars in the renders are not sold."""
import math

import numpy as np
from manifold3d import Manifold as M, Mesh
from scipy.spatial import cKDTree

from .. import flatloads as F
from .kit import B, C, D, U, ft
from .base import _p, entry, put

DH = 4.0            # hopper insert: depth below its top plane
CHAMFER_TOP = 1.0   # the end chamfers start this far below the top plane
CLEAR = 0.3         # clearance a side inside the car
GON_DROP = 1.2      # gondola insert: top plane this far below the rim
HOLE_R = 1.0        # the toothpick hole
STEP = 0.25         # heightfield grid

# inside size at the rim (mm), bays, rim height over the rail top (mm)
CARS = {
    "h34": dict(kind="hopper", L=112.0, W=30.6, bays=2, rim=37.4, name="34 ft 2-bay hopper",
                fits="34 ft 2-bay offset-side and rib-side hoppers (Athearn / Roundhouse 34 ft, Accurail 55-ton 2-bay)"),
    "h40": dict(kind="hopper", L=137.0, W=30.6, bays=3, rim=37.4, name="40 ft 3-bay hopper",
                fits="40 ft 70-ton 3-bay offset-side hoppers (Accurail 70-ton 3-bay offset, similar 40 ft cars)"),
    "h100": dict(kind="hopper", L=150.0, W=33.8, bays=3, rim=40.0, name="100-ton 3-bay hopper",
                 fits="45 ft 100-ton 3-bay open hoppers (Athearn ribbed 3-bay, Accurail and Atlas 100-ton 3-bay)"),
    "g41": dict(kind="gon", L=143.0, W=31.6, depth=13.0, name="41 ft gondola",
                fits="41 ft steel gondolas (Accurail 41 ft AAR gondola and similar)"),
    "g52": dict(kind="gon", L=181.0, W=31.6, depth=11.5, name="52 ft mill gondola",
                fits="52 ft 6 in mill gondolas (Athearn 52 ft, Walthers 52 ft and similar)"),
}

# heap materials: colour, peak and ridge height over the top plane, edge height, lump cell size and depth, lump shape
HEAPS = {
    "coal": dict(colour="Black", peak=6.2, ridge=2.6, edge=-0.4, cell=1.15, amp=0.6, shape="facet"),
    "ballast": dict(colour="Gray", peak=2.6, ridge=2.2, edge=-0.3, cell=0.75, amp=0.35, shape="facet"),
    "stone": dict(colour="Light Gray", peak=5.2, ridge=2.4, edge=-0.4, cell=1.8, amp=0.75, shape="facet"),
    "ore": dict(colour="Brown", peak=4.4, ridge=1.4, edge=-0.4, cell=1.0, amp=0.5, shape="round"),
}


# ================================================================== heightfield solids
def heightfield(xs, ys, Z, z0=0.0):
    """A closed solid: the surface Z[i, j] over the grid xs x ys on top, flat at z0 below, upright walls."""
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    top = np.stack([X, Y, Z], -1).reshape(-1, 3)
    bot = np.stack([X, Y, np.full_like(Z, z0)], -1).reshape(-1, 3)
    N = nx * ny
    idx = np.arange(N).reshape(nx, ny)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    tris = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3),
            np.stack([a, c, b], -1).reshape(-1, 3) + N, np.stack([a, d, c], -1).reshape(-1, 3) + N]
    loop = list(idx[:, 0]) + list(idx[-1, 1:]) + list(idx[-2::-1, -1]) + list(idx[0, -2:0:-1])
    loop = np.array(loop)
    p, q = loop, np.roll(loop, -1)
    tris += [np.stack([p, p + N, q + N], -1), np.stack([p, q + N, q], -1)]
    t = np.concatenate(tris).astype(np.uint32)
    m = M(Mesh(vert_properties=np.vstack([top, bot]).astype(np.float32), tri_verts=t))
    assert m.status().name == "NoError" and not m.is_empty(), m.status()
    return m


def lumps(X, Y, cell, amp, shape, seed):
    """Lump relief over the grid: Worley cells about ``cell`` across, each its own height; 'facet' gives
    broken faces with cracks between the lumps (coal, stone), 'round' rounded nuggets (ore)."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = X.min() - cell, X.max() + cell, Y.min() - cell, Y.max() + cell
    gx, gy = np.meshgrid(np.arange(x0, x1, cell), np.arange(y0, y1, cell), indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], -1) + rng.uniform(-0.45, 0.45, (gx.size, 2)) * cell
    lift = rng.uniform(0.45, 1.0, len(pts))
    tilt = rng.uniform(-0.35, 0.35, (len(pts), 2))
    q = np.stack([X.ravel(), Y.ravel()], -1)
    dist, near = cKDTree(pts).query(q, k=2)
    f1, f2, i1 = dist[:, 0], dist[:, 1], near[:, 0]
    if shape == "facet":
        body = np.clip((f2 - f1) / (0.42 * cell), 0, 1) ** 0.55
        off = q - pts[i1]
        face = 1.0 + (off * tilt[i1]).sum(-1) / cell
        h = body * lift[i1] * face
    else:
        h = np.sqrt(np.clip(1 - (f1 / (0.62 * cell)) ** 2, 0, 1)) * lift[i1]
    return (amp * h).reshape(X.shape)


def heap(L, W, mat, peaks, seed=1, base=0.0, over=None):
    """Surface heights over the insert's top plane: ``peaks`` mounds along the centre line (one a bay), a ridge
    between them, falling to the edges, with the material's lumps on it."""
    hp = dict(HEAPS[mat], **(over or {}))
    xs = np.arange(0.0, L + 1e-6, STEP)
    xs[-1] = L
    ys = np.arange(-W / 2, W / 2 + 1e-6, STEP)
    ys[-1] = W / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ph = (X / L) * peaks * 2 * math.pi
    ridge = hp["ridge"] + (hp["peak"] - hp["ridge"]) * (0.5 - 0.5 * np.cos(ph)) ** 1.1
    u = np.abs(Y) / (W / 2)
    h = hp["edge"] + (ridge - hp["edge"]) * (1 - u ** 1.25)
    dend = np.minimum(X, L - X)
    h = np.minimum(h, hp["edge"] + 0.55 * dend + 0.25 * (1 - u))      # falls away to the end walls
    rng = np.random.default_rng(seed + 100)
    wob = sum(rng.uniform(0.1, 0.25) * np.sin(X / rng.uniform(5, 11) + rng.uniform(0, 6)) *
              np.cos(Y / rng.uniform(4, 8) + rng.uniform(0, 6)) for _ in range(3))
    h = h + wob * (1 - u ** 3)
    h = h + lumps(X, Y, hp["cell"], hp["amp"], hp["shape"], seed)
    h = h + lumps(X, Y, hp["cell"] * 2.6, hp["amp"] * 0.45, "facet", seed + 7)
    return xs, ys, base + h


def _hole(m, L, ztop):
    return D(m, C(7.0, 0.0, ztop - 5.5, ztop + 20.0, HOLE_R, 24))


def hopper_insert(car, mat, seed=1, over=None):
    """A hopper insert: the heap over the top plane at DH, the body below with 45 degree chamfered ends."""
    c = CARS[car]
    L, W = c["L"] - 2 * CLEAR, c["W"] - 2 * CLEAR
    xs, ys, Z = heap(L, W, mat, c["bays"], seed, DH, over)
    m = heightfield(xs, ys, Z)
    zc = DH - CHAMFER_TOP
    s = math.sqrt(0.5)
    m = m.trim_by_plane((s, 0.0, s), zc * s).trim_by_plane((-s, 0.0, s), (zc - L) * s)
    return _hole(m, L, DH)


def gon_insert(car, mat, seed=1, over=None):
    """A gondola insert: a block standing on the floor, the heap over its top plane."""
    c = CARS[car]
    L, W = c["L"] - 2 * CLEAR, c["W"] - 2 * CLEAR
    top = c["depth"] - GON_DROP
    peaks = max(2, round(L / 48.0))
    xs, ys, Z = heap(L, W, mat, peaks, seed, top, over)
    return _hole(heightfield(xs, ys, Z), L, top)


def _centre(m):
    b = m.bounding_box()
    return m.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])


# ================================================================== gondola scrap
def _hull_down(m, base):
    """A piece merged with its own shadow down to ``base``: nothing hangs, so it prints without support."""
    v = np.asarray(m.to_mesh().vert_properties)[:, :3]
    sh = v.copy()
    sh[:, 2] = base
    return M.hull_points(np.vstack([v, sh]).tolist())


def _rot(m, rx=0.0, ry=0.0, rz=0.0):
    return m.rotate([rx, ry, rz])


def scrap_insert(car, seed=3):
    """Mill scrap: a rubble bed of broken pieces in the gondola, with plate offcuts, beam and channel ends,
    pipe lengths with their bores, wheels, crushed drums and rebar bundles thrown over it."""
    c = CARS[car]
    L, W = c["L"] - 2 * CLEAR, c["W"] - 2 * CLEAR
    top = c["depth"] - GON_DROP - 1.0
    xs, ys, Z = heap(L, W, "stone", max(2, round(L / 48.0)), seed, top,
                     dict(peak=2.6, ridge=1.6, edge=-0.2, cell=2.2, amp=0.9))
    bed = heightfield(xs, ys, Z)
    rng = np.random.default_rng(seed)
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    def zat(x, y):
        i = min(len(xs) - 1, max(0, int(round(x / STEP))))
        j = min(len(ys) - 1, max(0, int(round((y + W / 2) / STEP))))
        return Z[i, j]

    ms = [bed]
    holes = []
    n = int(L / 3.4)
    for k in range(n):
        kind = ["plate", "plate", "beam", "pipe", "plate", "channel", "wheel", "drum", "rebar"][k % 9]
        x = rng.uniform(5.0, L - 5.0)
        y = rng.uniform(-W / 2 + 4.0, W / 2 - 4.0)
        z = zat(x, y) - 0.5
        yaw = rng.uniform(0, 180)
        if kind == "plate":
            a, b, t = rng.uniform(5, 11), rng.uniform(3, 7), 0.6
            p = B(-a / 2, -b / 2, 0, a / 2, b / 2, t)
            if rng.random() < 0.5:                                      # a bent offcut
                p = U(p, B(a / 2 - 0.6, -b / 2, 0, a / 2, b / 2, rng.uniform(1.5, 3.0)))
            p = _rot(p, rng.uniform(-28, 28), rng.uniform(-28, 28), yaw).translate([x, y, z + 1.2])
            ms.append(_hull_down(p, z - 1.0))
        elif kind in ("beam", "channel"):
            Lb = rng.uniform(9, 16)
            d, f, tw = 2.4, 1.6, 0.6
            if kind == "beam":
                sec = U(B(0, -f / 2, 0, Lb, f / 2, tw), B(0, -tw / 2, 0, Lb, tw / 2, d), B(0, -f / 2, d - tw, Lb, f / 2, d))
            else:
                sec = U(B(0, -f / 2, 0, Lb, f / 2, tw), B(0, -f / 2, 0, Lb, -f / 2 + tw, d), B(0, f / 2 - tw, 0, Lb, f / 2, d))
            ms.append(sec.translate([-Lb / 2, 0, 0]).rotate([0, 0, yaw]).translate([x, y, z]))
        elif kind == "pipe":
            Lp, r = rng.uniform(8, 14), rng.uniform(1.1, 1.6)
            pipe = M.cylinder(Lp, r, r, 32).rotate([0, 90, 0]).translate([-Lp / 2, 0, r])
            keel = M.hull_points([(xx, yy, zz) for xx in (-Lp / 2, Lp / 2) for yy, zz in ((-r * 0.7, r * 0.3), (r * 0.7, r * 0.3), (0, -0.6))])
            T = lambda m: m.rotate([0, 0, yaw]).translate([x, y, z + 0.2])  # noqa: E731
            ms.append(T(U(pipe, keel)))
            holes.append(T(M.cylinder(Lp + 2, r - 0.5, r - 0.5, 24).rotate([0, 90, 0]).translate([-Lp / 2 - 1, 0, r])))
        elif kind == "wheel":
            r = 3.2
            w = U(C(0, 0, 0, 1.0, r, 40), C(0, 0, 0.9, 1.5, 1.0, 20), C(0, 0, 0, 0.5, r + 0.35, 40))
            ms.append(_hull_down(_rot(w, rng.uniform(-18, 18), rng.uniform(-18, 18)).translate([x, y, z + 1.0]), z - 1.0))
        elif kind == "drum":
            r, h = 2.0, 4.2
            dr = C(0, 0, 0, h, r, 24).scale([1.0, rng.uniform(0.45, 0.7), 1.0])          # crushed flat
            dr = U(dr, C(0, 0, h * 0.33, h * 0.38, r + 0.15, 24).scale([1, 0.62, 1]), C(0, 0, h * 0.62, h * 0.67, r + 0.15, 24).scale([1, 0.62, 1]))
            ms.append(_hull_down(_rot(dr, 0, 90 - rng.uniform(5, 20), yaw).translate([x, y, z + 1.6]), z - 1.0))
        else:
            Lr = rng.uniform(12, 18)
            bars = U([B(-Lr / 2, -1.2 + i * 0.8, 0, Lr / 2, -1.2 + i * 0.8 + 0.6, 0.6 + 0.25 * (i % 2)) for i in range(4)])
            ms.append(bars.rotate([0, 0, yaw]).translate([x, y, z + 0.3]))
    m = U(ms)
    m = D(m, *holes)
    m = m.trim_by_plane((1, 0, 0), 0.0).trim_by_plane((-1, 0, 0), -L).trim_by_plane((0, 1, 0), -W / 2).trim_by_plane((0, -1, 0), -W / 2)
    m = m.trim_by_plane((0, 0, 1), 0.0)
    return _hole(m, L, top + 1.0)


# ================================================================== gondola crossties
def ties_insert(car, seed=5):
    """Old crossties pulled on a tie-renewal gang, thrown in the gondola: a packed bottom course across the car,
    a second course mostly across with some skewed, a few loose on top, each tie with checked ends and plate
    scars on its top."""
    c = CARS[car]
    L, W = c["L"] - 2 * CLEAR, c["W"] - 2 * CLEAR
    tw, th, tl = ft(0.75), ft(0.6), min(ft(8.5), W - 0.4)             # 9 in x 7 in x 8.5 ft
    rng = np.random.default_rng(seed)
    z0 = c["depth"] - GON_DROP - 2 * th - 0.6
    ms = [B(0, -W / 2, 0, L, W / 2, z0 + 0.3)]

    def tie(x, y, z, yaw, lx=tl):
        t = B(-lx / 2, -tw / 2, 0, lx / 2, tw / 2, th)
        cuts = [B(s * lx / 2 - 0.5 * s - 0.25, -0.12, th - 0.5, s * lx / 2 - 0.5 * s + 0.25, 0.12, th + 0.1) for s in (-1, 1)]
        for s in (-1, 1):                                            # tie plate scars
            cuts.append(B(s * 8.7 - 1.0, -tw / 2 - 0.1, th - 0.12, s * 8.7 + 1.0, tw / 2 + 0.1, th + 0.1))
        cuts.append(B(-lx / 2 - 0.1, rng.uniform(-0.6, 0.6) - 0.06, th - 0.2, -lx / 2 + rng.uniform(3, 7), rng.uniform(-0.6, 0.6) + 0.06, th + 0.1))
        return D(t, *cuts).rotate([0, 0, 90 + yaw]).translate([x, y, z])

    x = tw / 2 + 0.2
    while x < L - tw / 2:                                            # bottom course, packed across the car
        ms.append(tie(x, rng.uniform(-0.3, 0.3), z0, rng.uniform(-2, 2)))
        x += tw + rng.uniform(0.15, 0.45)
    x = tw / 2 + rng.uniform(0.5, 2.0)
    while x < L - tw:                                                # second course, gaps and skews
        if rng.random() < 0.82:
            yaw = rng.uniform(-4, 4) if rng.random() < 0.7 else rng.uniform(-14, 14)
            half = abs(math.sin(math.radians(yaw))) * tl / 2 + tw / 2
            xx = min(max(x, half + 0.1), L - half - 0.1)
            ms.append(tie(xx, rng.uniform(-0.4, 0.4), z0 + th - 0.05, yaw, tl - 2 * abs(math.sin(math.radians(yaw))) * tw))
        x += tw + rng.uniform(0.2, 1.6)
    for k in range(int(L / 18)):                                       # loose ones on top, lengthwise or skewed
        yaw = rng.uniform(60, 120)
        lx = rng.uniform(14, 24)
        xx = rng.uniform(lx / 2 + 2, L - lx / 2 - 2)
        ms.append(tie(xx, rng.uniform(-W / 2 + 4, W / 2 - 4), z0 + 2 * th - 0.1, yaw, lx))
    m = U(ms)
    m = m.trim_by_plane((1, 0, 0), 0.0).trim_by_plane((-1, 0, 0), -L).trim_by_plane((0, 1, 0), -W / 2).trim_by_plane((0, -1, 0), -W / 2)
    return _hole(m, L, z0 + th)


# ================================================================== stand-in cars (renders only)
def stand_in_hopper(car):
    """A plain open hopper at HO size on its track: body with posts and top chord, the bays below with their
    outlet gates, trucks and couplers. Returns (mats, rim z, x of the inside's low end)."""
    c = CARS[car]
    L, W = c["L"], c["W"]
    Lb, Wb = L + 3.0, W + 2.0
    zr = F.RAIL_TOP + c["rim"]
    zb = F.RAIL_TOP + 9.0                                              # centre sill top, over the trucks
    zs = F.RAIL_TOP + 17.0                                             # bottom of the side sheets
    mats = {"ballast": [F.ballast(-12.0, Lb + 12.0)]}
    for k, v in F.track(-12.0, Lb + 12.0).items():
        mats.setdefault(k, []).extend(v)
    body = D(B(0, -Wb / 2, zs, Lb, Wb / 2, zr), B(1.5, -W / 2, zr - 9.0, Lb - 1.5, W / 2, zr + 1))
    parts = [body, D(B(-0.4, -Wb / 2 - 0.5, zr - 1.1, Lb + 0.4, Wb / 2 + 0.5, zr), B(1.5, -W / 2, zr - 2, Lb - 1.5, W / 2, zr + 1))]  # top chord
    n = c["bays"] * 3 + 1
    for x in np.linspace(1.0, Lb - 1.0, n):                            # side posts
        for s in (-1, 1):
            parts.append(B(x - 0.6, s * Wb / 2 - (0.7 if s < 0 else 0), zs - 0.01, x + 0.6, s * Wb / 2 + (0.7 if s > 0 else 0), zr - 0.5))
    tx = (ft(5.5), Lb - ft(5.5))
    a, b = tx[0] + ft(4.0), tx[1] - ft(4.0)
    for xe, xi in ((0.0, a), (Lb, b)):                                 # end slope sheets over the trucks
        parts.append(M.hull_points([(xe, y, zs + 0.01) for y in (-Wb / 2 + 0.6, Wb / 2 - 0.6)] +
                                   [(xi, y, zs + 0.01) for y in (-Wb / 2 + 0.6, Wb / 2 - 0.6)] +
                                   [(xi, y, zb) for y in (-Wb / 2 + 0.6, Wb / 2 - 0.6)]))
    bw = (b - a) / c["bays"]
    zg = F.RAIL_TOP + 4.2
    for i in range(c["bays"]):                                         # bays and gates
        x0 = a + i * bw
        parts.append(M.hull_points([(x, y, zs + 0.01) for x in (x0 + 0.3, x0 + bw - 0.3) for y in (-Wb / 2, Wb / 2)] +
                                   [(x, y, zg) for x in (x0 + bw * 0.35, x0 + bw * 0.65) for y in (-Wb / 2 + 3.5, Wb / 2 - 3.5)]))
        parts.append(B(x0 + bw * 0.3, -Wb / 2 + 3.0, zg - 1.0, x0 + bw * 0.7, Wb / 2 - 3.0, zg + 0.01))
    parts.append(B(0, -1.6, zb - 3.0, Lb, 1.6, zb + 0.01))              # centre sill
    for x0, x1 in ((-2.6, 0.01), (Lb - 0.01, Lb + 2.6)):
        parts.append(B(x0, -1.0, zb - 2.8, x1, 1.0, zb - 1.2))
    for x0 in (-2.0, Lb):                                              # end platforms
        parts.append(B(x0, -Wb / 2, zb - 0.6, x0 + 2.0, Wb / 2, zb))
    for x in tx:
        w, f = F._truck(x)
        mats.setdefault("wheel", []).extend(w)
        parts.append(f)
    return mats, parts, zr, 1.5


def stand_in_gon(car):
    """A plain steel gondola on its track: the flatcar underframe, sides and ends with posts and top chords."""
    c = CARS[car]
    L, W = c["L"], c["W"]
    Lb, Wb = L + 2.0, W + 1.6
    mats = {"ballast": [F.ballast(-12.0, Lb + 12.0)]}
    for k, v in F.track(-12.0, Lb + 12.0).items():
        mats.setdefault(k, []).extend(v)
    fl = F.stand_in_flat(Lb, W=Wb)
    zd = F.deck()
    parts = list(fl["car"]) + list(fl["deck"])
    mats.setdefault("wheel", []).extend(fl["wheel"])
    zr = zd + c["depth"]
    parts.append(D(B(0, -Wb / 2, zd - 0.01, Lb, Wb / 2, zr), B(1.0, -W / 2, zd, Lb - 1.0, W / 2, zr + 1)))
    parts.append(D(B(-0.3, -Wb / 2 - 0.4, zr - 0.9, Lb + 0.3, Wb / 2 + 0.4, zr), B(1.0, -W / 2, zr - 2, Lb - 1.0, W / 2, zr + 1)))
    for x in np.arange(1.0, Lb - 0.5, ft(3.6)):
        for s in (-1, 1):
            parts.append(B(x - 0.5, s * Wb / 2 - (0.6 if s < 0 else 0), zd - 2.0, x + 0.5, s * Wb / 2 + (0.6 if s > 0 else 0), zr - 0.4))
    return mats, parts, zd, 1.0


def scene_of(car, fn, colour, body="car_oxide"):
    """The load in its car on the track, a second insert on the lawn beside it."""
    c = CARS[car]

    def scene():
        if c["kind"] == "hopper":
            mats, parts, zr, x0 = stand_in_hopper(car)
            z = zr - 0.5 - DH
        else:
            mats, parts, z, x0 = stand_in_gon(car)
        mats.setdefault(body, []).append(U(parts))
        m = fn()
        b = m.bounding_box()
        Lb = c["L"] + (3.0 if c["kind"] == "hopper" else 2.0)
        put(mats, m, colour, None, Lb / 2, 0.0, z)
        put(mats, m, colour, None, Lb / 2 + 6.0, -(c["W"] / 2 + 32.0), 0.0, rz=0.0)
        return mats
    return scene


VIEWS = {"hero": [-28, 24, 60, 0.80, [0, -8, 0]], "rear": [158, 15, 60, 0.78, [0, -8, 4]]}


# ================================================================== the designs
def one(m):
    """The insert as one clean solid: drops slivers and the closed voids under stacked pieces."""
    parts = [p for p in m.decompose() if p.volume() > 0.05]
    return parts[0] if len(parts) == 1 else M.compose(parts)


def _x(ebay, car_, era, colors, ship=5.5, pack=1.0):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


ALL = "Steam / Modern (1900s-present)"
FIT = ["Sized from the prototype's inside dimensions for {fits}.",
       "Each insert is {L:.1f} x {W:.1f} mm at its top plane, {clear} mm clear of the car's inside walls a side.",
       "If it binds, sand the long sides or the chamfered ends; if it sits low, put a strip of foam under it.",
       "Push a toothpick into the hole near one end to lift a load out."]

# key: (heap or design, car, title word, colour, price, render body colour)
DESIGNS = {
    "coal34": ("coal", "h34", ""), "coal40": ("coal", "h40", ""), "coal100": ("coal", "h100", ""), "coalg52": ("coal", "g52", ""),
    "ballast34": ("ballast", "h34", ""), "ballast40": ("ballast", "h40", ""),
    "stone40": ("stone", "h40", ""), "stone100": ("stone", "h100", ""),
    "ore34": ("ore", "h34", ""), "ore100": ("ore", "h100", ""),
    "scrap41": ("scrap", "g41", ""), "scrap52": ("scrap", "g52", ""),
    "ties41": ("ties", "g41", ""), "ties52": ("ties", "g52", ""),
}
WHAT = {
    "coal": dict(title="Coal Load", colour="Black", body="car_oxide", piece="Coal-load",
                 blurb="Heaped coal as it comes from the tipple: a mound over each bay and a ridge between, falling to the "
                       "sides and ends, every lump broken and faceted so it catches the light.",
                 tags=["coal load", "hopper load", "coal hopper", "coal", "coal train", "unit train", "mining", "removable load",
                       "ho scale load"],
                 era=ALL, colors="Black"),
    "ballast": dict(title="Ballast Load", colour="Gray", body="car_black", piece="Ballast-load",
                    blurb="Fresh crushed ballast for the maintenance-of-way gang, loaded nearly level with a low ridge and fine, "
                          "sharp stone all over.",
                    tags=["ballast load", "hopper load", "ballast hopper", "mow", "maintenance of way", "track gang", "crushed stone",
                          "removable load", "ho scale load"],
                    era=ALL, colors="Gray"),
    "stone": dict(title="Crushed Limestone Load", colour="Light Gray", body="car_oxide", piece="Stone-load",
                  blurb="Crushed limestone from the quarry, heaped over each bay in big broken chunks that read from across the "
                        "room.",
                  tags=["limestone load", "hopper load", "crushed stone", "quarry", "aggregate", "rock load", "cement plant",
                        "removable load", "ho scale load"],
                  era=ALL, colors="Light Gray"),
    "ore": dict(title="Iron Ore Load", colour="Brown", body="car_black", piece="Ore-load",
                blurb="Red iron ore for the steel mill, heaped lower than coal (it is twice as heavy) in rounded nuggets.",
                tags=["iron ore load", "hopper load", "ore load", "iron ore", "taconite", "steel mill", "mining", "removable load",
                      "ho scale load"],
                era=ALL, colors="Brown (rust red)"),
    "scrap": dict(title="Scrap Metal Load", colour="Cocoa Brown", body="car_black", piece="Scrap-load",
                  blurb="Mill scrap headed for the melt shop: a bed of broken rubble with plate offcuts, bent sheet, beam and "
                        "channel ends, pipe lengths with their bores, wheels, crushed drums and rebar bundles thrown over it.",
                  tags=["scrap load", "gondola load", "scrap metal", "scrap yard", "junk yard", "steel mill", "recycling",
                        "removable load", "ho scale load"],
                  era=ALL, colors="Brown (rust)"),
    "ties": dict(title="Old Crossties Load", colour="Dark Brown", body="car_black", piece="Ties-load",
                 blurb="Old crossties pulled by a tie-renewal gang: a packed course across the car, a second course with gaps "
                       "and skews, a few loose ones thrown lengthwise on top, every tie with its checked ends and tie plate "
                       "scars.",
                 tags=["crossties", "gondola load", "railroad ties", "old ties", "mow", "maintenance of way", "tie gang",
                       "removable load", "ho scale load"],
                 era=ALL, colors="Dark Brown (weathered gray-brown)"),
}
PRICE = {"h34": "11.99", "h40": "12.99", "h100": "12.99", "g41": "12.99", "g52": "13.99"}
PRICE_MAT = {"scrap": 1.0}
SHORT = {"h34": "34ft 2-Bay Hopper", "h40": "40ft 3-Bay Hopper", "h100": "100-Ton 3-Bay Hopper", "g41": "41ft Gondola",
         "g52": "52ft Mill Gondola"}


def _fn(what, car):
    c = CARS[car]
    if what == "scrap":
        return lambda: one(scrap_insert(car))
    if what == "ties":
        return lambda: one(ties_insert(car))
    if c["kind"] == "hopper":
        return lambda: one(hopper_insert(car, what))
    return lambda: one(gon_insert(car, what))


def _entry(key, what, car):
    w, c = WHAT[what], CARS[car]
    fn = _fn(what, car)
    title = f"{w['title']}s for {c['name'].title().replace('Ft', 'ft')}s"
    price = f"{float(PRICE[car]) + PRICE_MAT.get(what, 0.0):.2f}"
    ebay = f"HO {w['title']} Drop-In Pair for {SHORT[car]}s 1:87 Removable"
    if len(ebay) > 80:
        ebay = f"HO {w['title']} Pair for {SHORT[car]}s 1:87 Drop-In"
    blurb = (f"Two drop-in {w['title'].lower()}s for {c['fits']}. " + w["blurb"] +
             " One solid insert per car, no glue: it drops in and lifts out with a toothpick.")
    L, W = c["L"] - 2 * CLEAR, c["W"] - 2 * CLEAR
    fit = [t.format(fits=c["fits"], L=L, W=W, clear=CLEAR) for t in FIT]
    return entry(key, "H", title, 1, blurb, [_p(w["piece"], fn, w["colour"], 2)], price,
                 f"HO Scale {w['title']} for {SHORT[car]}s | Drop-In Removable Load, Set of 2 | Printed | 1:87",
                 list(w["tags"]),
                 _x(ebay, c["fits"], w["era"], w["colors"]), scene=scene_of(car, fn, w["colour"], w["body"]),
                 views=VIEWS, fit_note=fit, car_family=car,
                 load_note="Load only: the car shown is not included. Two inserts per order, one for each car.")


ENTRIES = [_entry(k, d[0], d[1]) for k, d in DESIGNS.items()]
