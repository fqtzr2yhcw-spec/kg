"""Flatcar loads: railroad freight, the airliner fuselage (LOADS_FREIGHT.md): a narrow-body in its green primer, riding whole in its shipping
fixtures over two cars. Made for the 0.4 mm nozzle: four rings standing on end, black strips behind the windows. Generic: no maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M, Mesh

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .locoengine import ext_z, rrect

# x runs aft from the nose's open bulkhead; z = 0 is the level of the cabin floor's edge, where the two lobes meet
FU_L = 350.0                 # 100 ft
FU_JOINTS = (0.0, 86.0, 172.0, 258.0, FU_L)
FU_T = 1.6                   # skin and frames
RU, ZU = 21.5, 1.0           # upper lobe, 12 ft 4 across
RL, ZL = 20.9, -3.2          # lower lobe
N = 128
SEAT = 5.0                   # its belly above the deck


def _station(x):
    """Upper and lower lobe at a station: radii and centers."""
    if x < 62:                                                               # the nose: blunt, drooping
        u = 1 - x / 62.0
        k = math.sqrt(max(0.0, 1 - (u * 0.93) ** 2.15))
        ru, rl = 0.2 * RU + 0.8 * RU * k, 0.2 * RL + 0.8 * RL * k
        dz = -7.2 * u ** 2.0
        return ru, ZU + dz, rl, ZL * k + dz
    if x > 236:                                                              # the tail: its belly sweeps up, its crown stays nearly level
        u = (x - 236) / (FU_L - 236)
        e = u ** 1.55
        ru, rl = RU * (1 - 0.56 * e), RL * (1 - 0.58 * e)
        top = ZU + RU - 2.6 * e
        return ru, top - ru, rl, top - ru - (ZU - ZL) * (1 - 0.75 * e)
    return RU, ZU, RL, ZL


def _ring(x, off=0.0, cap=None):
    ru, zu, rl, zl = _station(x)
    ru, rl = ru + off, rl + off
    if cap is not None:                                                      # the hollow closes at 45 degrees behind a flat end
        k = max(0.05, min(1.0, cap / max(ru, 0.1)))
        zc = (zu + zl) / 2
        ru, rl, zu, zl = ru * k, rl * k, zc + (zu - zc) * k, zc + (zl - zc) * k
    t = np.linspace(0, 2 * math.pi, N, endpoint=False)
    up = t < math.pi
    return np.stack([np.full(N, x), np.where(up, ru, rl) * np.cos(t), np.where(up, zu, zl) + np.where(up, ru, rl) * np.sin(t)], 1)


def _loft(xs, off=0.0, cap=None):
    R = [_ring(x, off, None if cap is None else cap(x)) for x in xs]
    V = np.concatenate(R + [r.mean(0)[None] for r in (R[0], R[-1])])
    n = len(R)
    j = np.arange(N)
    k = (j + 1) % N
    T = []
    for i in range(n - 1):
        a, b = i * N, (i + 1) * N
        T += [np.stack([a + j, b + j, b + k], 1), np.stack([a + j, b + k, a + k], 1)]
    T += [np.stack([np.full(N, n * N), a_ + 0 * j, a_ * 0 + k], 1) for a_ in (j,)]
    T += [np.stack([np.full(N, n * N + 1), (n - 1) * N + k, (n - 1) * N + j], 1)]
    m = M(Mesh(V.astype(np.float32), np.concatenate(T).astype(np.uint32)))
    return m if m.volume() > 0 else M(Mesh(V.astype(np.float32), np.concatenate(T)[:, ::-1].astype(np.uint32)))


def _xs(a, b, step=2.0):
    return np.unique(np.concatenate([np.arange(a, b, step), [b]]))


def _body(a, b, off):
    return _loft(_xs(a, b), off)


WIN = [x for x in np.arange(63.0, 252.0, 5.83)]
SKIP = ((147.0, 151.5),)


def _side_cut(cs, y0=0.0, side=0):
    """A shape in (x, z) cut through one side or both."""
    q = []
    for s in ((-1, 1) if side == 0 else (side,)):
        ya, yb = sorted((s * y0, s * 40.0))
        q.append(along_y(cs, ya, yb))
    return union(q)


def _groove(cs, w=0.45):
    return cs.offset(w / 2) - cs.offset(-w / 2)


def _deck_windows():
    """Openings through the skin for the flight deck's glass, three to a side, set out by station and by angle above the lobe's middle."""
    q = []
    for w in (((12.4, 24), (18.2, 74), (21.6, 71), (20.2, 25)), ((21.5, 26), (22.9, 62), (28.2, 57), (28.2, 27.5)), ((29.6, 28.5), (29.6, 55), (33.4, 47), (33.4, 32))):
        for s in (-1, 1):
            pts = []
            for x, a in w:
                ru, zu, _, _ = _station(x)
                t = math.radians(a)
                pts += [(x, s * r * math.cos(t), zu + r * math.sin(t)) for r in (ru * 0.72, ru + 2.0)]
            q.append(M.hull_points(pts))
    return union(q)


def _whole():
    """The outside of the fuselage with its marks: skin joints, doors, hatches, windows, the wing's root joint, wheel wells, the fin's
    and stabilizer's fittings."""
    out = _body(0.0, FU_L, 0.0)
    skin = lambda d: out - _body(0.0, FU_L, -d)                              # the outer layer, d deep
    thin, deep = skin(0.25), skin(0.55)
    cuts = []
    # frames' skin joints round the body, and lap joints along it
    seams = [box([x - 0.2, -40, -60], [x + 0.2, 40, 60]) for x in (17, 34, 51, 68, 103, 120, 137, 154, 189, 206, 223, 240, 275, 292, 309, 326)]
    laps = [box([12.0, -0.2, 0], [340.0, 0.2, 60]).rotate([a, 0, 0]).translate([0, 0, -1.0]) for a in (24, -24, 62, -62, 104, -104, 146, -146)]
    cuts.append(union(seams + laps) ^ thin)
    # doors: forward and aft on both sides, overwing exits, cargo doors on the right
    door = lambda x, w, z0, z1, r=1.4: rrect(x - w / 2, z0, x + w / 2, z1, r)
    d2 = [_groove(door(x, w, -5.2, 15.0, 1.8), 0.6) for x, w in ((50.0, 9.9), (264.0, 9.0))] + [_groove(door(x, 5.8, -0.4, 10.8), 0.6) for x in (142.5, 156.0)]
    cuts.append(_side_cut(cs_union(d2), 8.0) ^ deep)
    cuts.append(_side_cut(cs_union([rrect(x - 1.6, 3.2, x + 1.6, 4.0, 0.2) for x in (52.5, 262.4)]), 8.0) ^ skin(0.9))
    cuts.append(_side_cut(cs_union([_groove(door(x, 13.6, -17.5, -7.0), 0.6) for x in (92.0, 226.0)]), 8.0, 1) ^ deep)
    # windows
    w = cs_union([rrect(x - 1.4, 1.2, x + 1.4, 5.1, 1.1) for x in WIN if not any(a < x < b for a, b in SKIP)])
    cuts.append(_side_cut(w, 12.0))
    # the flight deck's windows, three to a side
    cuts.append(_deck_windows())
    # nose gear well, main gear wells, the wing's keel recess
    cuts.append(ext_z(rrect(31.0, -4.6, 46.0, 4.6, 0.8), -60, 0) ^ skin(0.9))
    cuts.append(ext_z(cs_union([rrect(160.0, s * 6.6 - 5.4, 169.8, s * 6.6 + 5.4, 1.6) for s in (-1, 1)]), -60, 0) ^ skin(0.9))
    root = poly([(113.0, -13.2), (118.0, -10.6), (128.0, -9.6), (142.0, -10.4), (158.0, -13.0), (158.0, -14.6), (140.0, -16.4), (122.0, -16.6), (114.6, -15.4)])
    cuts.append(_side_cut(root, 8.0) ^ skin(0.9))
    m = out - union(cuts)
    # raised: the wing joint's flange with bolts, door hinges, the pads for the fin and stabilizer
    proud = lambda t: _body(0.0, FU_L, t) - _body(0.0, FU_L, -0.4)
    add = [_side_cut(root.offset(1.6) - root, 8.0) ^ proud(0.45)]
    pts = [p for c in root.offset(0.85).to_polygons() for p in c]
    P = np.array(pts)
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    t = np.concatenate([[0], np.cumsum(seg)])
    Q = np.array([[np.interp(u, t, np.append(P[:, k], P[0, k])) for k in (0, 1)] for u in np.arange(0, t[-1] - 0.6, 2.05)])
    add.append(_side_cut(cs_union([circle(tuple(q), 0.42, 6) for q in Q]), 8.0) ^ proud(0.75))
    ribs = cs_union([rrect(x - 0.45, -17, x + 0.45, -9, 0.1) for x in np.arange(117.5, 157, 4.9)]) ^ root
    add.append(_side_cut(ribs, 8.0) ^ proud(-0.05))
    fin = cs_union([rrect(296.0, s * 2.1 - 0.7, 334.0, s * 2.1 + 0.7, 0.4) for s in (-1, 1)] + [rrect(x - 0.7, -2.8, x + 0.7, 2.8, 0.3) for x in (298, 308, 319, 331)])
    add.append(ext_z(fin, 6.0, 60) ^ proud(0.8))
    stab = rrect(322.0, 6.2, 342.0, 10.4, 1.8)
    m = m - (_side_cut(stab, 2.0) ^ skin(0.9))
    add.append(_side_cut(stab.offset(1.0) - stab, 2.0) ^ proud(0.45))
    return union([m] + add)


def _hollow():
    cap = lambda x: min(x - 1.6, FU_L - 1.6 - x) + 1.0
    core = _loft(_xs(1.7, FU_L - 1.7, 1.5), -FU_T, cap)
    flats = union([box([60.0, *sorted((s * 14.0, s * (RU - 1.35)))[:1], 0.3], [252.0, sorted((s * 14.0, s * (RU - 1.35)))[1], 6.0]) for s in (-1, 1)])
    lips = union([_body(x - 4.0, x + 4.0, 0.5) - _loft([x - 4.0, x - 2.2, x + 2.2, x + 4.0], -FU_T + 0.02, lambda v, x=x: 99.0 if abs(v - x) > 3 else RU - FU_T - 1.9) for x in FU_JOINTS[1:4]])
    return (core - lips) + flats                                             # a lip inside every joint: a broad foot to stand on, and a broad face to glue


_CACHE = {}


def _section(i):
    if "m" not in _CACHE:
        _CACHE["m"] = _whole() - _hollow()
    a, b = FU_JOINTS[i], FU_JOINTS[i + 1]
    m = _CACHE["m"] ^ box([a - (1 if i == 0 else 0), -60, -60], [b + (1 if i == 3 else 0), 60, 60])
    return m


def _stand(m, x0, up):
    """Stand a ring on end: ``up`` -1 with its forward end on top."""
    if up < 0:
        return m.translate([-x0, 0, 0]).rotate([0, 90, 0])                   # forward (-x) goes up
    return m.translate([-x0, 0, 0]).rotate([0, -90, 0])


@solid
def fuselage_nose():
    """The nose: flight deck windows, the forward doors, the nose gear well. Stands on its joint, nose up."""
    ring = [M.cylinder(0.9, 0.5, 0.5, 6).rotate([0, -90, 0]).translate([0.1, 3.1 * math.cos(t), 3.1 * math.sin(t) - 8.2]) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    return _stand(union([_section(0)] + ring), FU_JOINTS[1], -1)


def _deck_glass():
    a, b = 12.0, 37.0
    return _loft(_xs(a, b, 1.0), -FU_T - 0.2, lambda x: x - 0.9) - _loft(_xs(a - 1.0, b + 1.0, 1.0), -FU_T - 1.4, lambda x: x - 2.6)


@solid
def deck_glass():
    """The dark behind the flight deck's windows: a tapered ring that slides up inside the nose until it seats. Stands on its big end."""
    return _stand(_deck_glass(), 37.0, -1)


@solid
def fuselage_forward():
    """The ring ahead of the wing and the wing's root joint, with its bolted flange. Stands on its after end."""
    return _stand(_section(1), FU_JOINTS[2], -1)


@solid
def fuselage_after():
    """The ring behind the wing. Stands on its forward end."""
    return _stand(_section(2), FU_JOINTS[2], 1)


@solid
def fuselage_tail():
    """The tail: the after doors, the pads for the fin and the stabilizer. Stands on its joint, tail up."""
    return _stand(_section(3), FU_JOINTS[3], 1)


def _ring_at(x):
    m = _loft([x - 4.4, x, x + 4.4], -FU_T - 2.2) - _loft([x - 5.0, x, x + 5.0], -FU_T - 4.0)
    return m.translate([0, 0, -(ZU + ZL) / 2])


@solid
def joint_ring():
    """A ring that slips inside two sections and lines them up. It clears the window strips."""
    return _stand(_ring_at(120.0), 124.4, -1)


@solid
def joint_ring_tail():
    """The same for the tail, a touch tapered."""
    return _stand(_ring_at(FU_JOINTS[3]), FU_JOINTS[3] - 4.4, 1)


def _strip(L):
    return box([0, 0, 0], [L, 5.4, 0.8])


@solid
def window_strip():
    """The dark behind the windows; glues to the flat inside the skin."""
    return _strip(74.0)


@solid
def window_strip_short():
    return _strip(18.0)


# ------------------------------------------------------------------ the fixtures
FX_W = 7.0


@solid
def saddle():
    """A shipping saddle, printed lying on its side: the padded arc under the belly, the trussed web, feet with their bolts."""
    zc = SEAT
    body = lambda d: CS.hull(circle((0, ZU - ZL + RL + zc), RU + d, 160) + circle((0, RL + zc), RL + d, 160))
    out = poly([(-16.4, 0), (16.4, 0), (16.4, 2.4), (20.6, 16.5), (20.6, 18.6), (-20.6, 18.6), (-20.6, 16.5), (-16.4, 2.4)])
    web = out - body(0.25)
    open_ = cs_union([poly([(s * 14.6, 3.6), (s * 7.6, 3.6), (s * 13.4, 8.4)]).offset(-0.2) for s in (-1, 1)] + [poly([(s * 17.0, 9.6), (s * 18.6, 15.2), (s * 16.6, 11.6)]).offset(-0.1) for s in (-1, 1)])
    m = [ext_z(web - open_, 0.0, FX_W)]
    rim = (body(1.7) - body(0.25)) ^ out
    m += [ext_z(rim, 0.0, FX_W)]
    cut = [ext_z(((web - open_).offset(-0.9) - body(2.3)), FX_W - 1.0, FX_W + 1)]
    q = union(m) - union(cut)
    return q


@solid
def sled():
    """The steel frame a pair of saddles stands on: two beams, cross members, corner plates and turnbuckles."""
    X = 18.4
    m = [box([-X, *sorted((s * 12.0, s * 15.6))[:1], 0], [X, sorted((s * 12.0, s * 15.6))[1], 2.4]) for s in (-1, 1)]
    m += [box([x - 1.6, -16.4, 0], [x + 1.6, 16.4, 1.6]) for x in (-14.4, 0.0, 14.4)]
    m += [box([x - 3.9, s * 13.8 - 2.6, 0], [x + 3.9, s * 13.8 + 2.6, 2.4]) for x in (-14.4, 0.0, 14.4) for s in (-1, 1)]
    m += [M.cylinder(0.7, 0.55, 0.55, 6).translate([x + a, s * 13.8 + b, 2.38]) for x in (0.0,) for s in (-1, 1) for a in (-2.9, 0.0, 2.9) for b in (-1.6, 1.6)]
    m += [M.hull_points([(x, y, z) for x, y in ((-12.8, -11.4), (-11.4, -12.2), (12.8, 11.4), (11.4, 12.2)) for z in (0, 1.2)]), M.hull_points([(x, y, z) for x, y in ((-12.8, 11.4), (-11.4, 12.2), (12.8, -11.4), (11.4, -12.2)) for z in (0, 1.2)])]
    return union(m)


FX_AT = (92.0, 226.0)        # the two fixtures, on the skin ahead of the wing and behind it


def scene_fuselage():
    L = ft(89.0)
    s = F._car(L, "ttx_yellow", kind="fishbelly")
    L2 = ft(60.0)
    off = L + 5.3
    for k, v in F._car(L2, "car_oxide").items():                             # the idler behind it
        s.setdefault(k, []).extend([m.translate([off, 0, 0]) for m in v])
    zd = F.deck()
    x0 = 26.0
    zb = zd + 2.4 + SEAT - (ZL - RL)
    for i in range(4):
        F._put(s, "Grass Green", _section(i).translate([x0, 0, zb]))
    F._put(s, "Black", _deck_glass().translate([x0, 0, zb]))
    for sgn in (-1, 1):
        F._put(s, "Black", box([61.0, *sorted((sgn * (RU - 1.4), sgn * (RU - 2.2)))[:1], 0.4], [251.0, sorted((sgn * (RU - 1.4), sgn * (RU - 2.2)))[1], 5.9]).translate([x0, 0, zb]))
    for c in FX_AT:
        F._put(s, "Sunflower Yellow", sled().translate([x0 + c, 0, zd]))
        for d, f in ((-14.4, 1), (14.4, -1)):
            q = saddle().translate([0, 0, -FX_W / 2]).rotate([90, 0, 90])
            F._put(s, "Sunflower Yellow", (q if f < 0 else q.rotate([0, 0, 180])).translate([x0 + c + d, 0, zd + 2.4]))
    return s


SCENES = {"fuselage": scene_fuselage}
