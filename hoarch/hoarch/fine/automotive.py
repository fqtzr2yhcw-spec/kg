"""Fine-detail series: automotive. Parts traffic shipped as loads (engine blocks, transmissions, axle housings,
frame rails, stamping dies, crankshafts, a tire curing press, stamped door panels), roadside and plant scenery
(car wash, service garage, Quonset tire shop, showroom, salvage yard crusher, sawtooth plant rail dock) and shop
detail packs. No whole vehicles. For the 0.2 mm nozzle."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .kit import (S2, B, Bc, C, CX, CY, D, EPS, U, ball, band_x, band_y, bar, cs, door_x, door_y, ext_x, ext_y,
                  ext_z, ft, hcyl_x, hcyl_y, hexz, inch, keel_cs, ladder, louvres_x, louvres_y, nameplate_x,
                  nameplate_y, pallet, place, rev, rollup_x, rollup_y, skid, tank_z, timber, timber_y, tire_flat,
                  wheel_flat, bolts_ring, drum, rev_x)
from .base import _p, car, entry, piece as solid, put


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


@solid
def blocking_y(W=30.0, s=2.0, h=1.6):
    return timber_y(-W / 2, W / 2, 0, 0, s, h)


def _cs_hull(pts):
    """The convex outline of a set of (u, z) points."""
    return CS.hull_points([tuple(p) for p in pts])


def _circ(u, z, r, n=28):
    return [(u + r * math.cos(2 * math.pi * i / n), z + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def _keel_pts(u, z, r, base):
    """The bottom corners of a 45 degree keel under a circle (u, z, r) down to base."""
    dz = z - S2 * r - base
    if dz <= 0:
        return [(u - r, base), (u + r, base)]
    w = max(S2 * r - dz, 0.45)
    return [(u - w, base), (u + w, base)]


def _hull_x(pts, x0, x1):
    """Extrude the hull of (y, z) points along x."""
    m = M.extrude(_cs_hull(pts), x1 - x0)
    return m.transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], float))


# ================================================================== 1. engine block racks
def v8_block(x, y, z, L=8.6):
    """A bare V8 block on its pan rail, along x: the crankcase, the two banks at 45 degrees with their decks and
    bores, the lifter valley, freeze plugs, the timing cover face and the bellhousing flange at the back."""
    sec = [(-2.8, 0), (2.8, 0), (2.8, 0.6), (2.5, 0.6), (2.5, 2.6), (3.7, 3.8), (2.0, 5.5), (0.9, 4.4),
           (-0.9, 4.4), (-2.0, 5.5), (-3.7, 3.8), (-2.5, 2.6), (-2.5, 0.6), (-2.8, 0.6)]
    ms = [ext_x(sec, 0.6, L)]
    ms.append(B(L - EPS, -3.3, 0, L + 0.6, 3.3, 4.6))                          # bellhousing flange
    ms.append(B(0.0, -2.2, 0.6, 0.6 + EPS, 2.2, 4.4))                          # timing cover face
    ms.append(C(0.3, 0, 0.6, 1.6, 0.9, 24).rotate([0, 0, 0]))                 # balancer boss
    for o in (-1, 1):                                                         # freeze plugs
        for xx in np.linspace(2.2, L - 1.6, 3):
            ms.append(CY(o * 2.5 - (o < 0) * 0.18 + (o > 0) * (-EPS), o * 2.5 + (o > 0) * 0.18 + (o < 0) * EPS, xx, 1.6, 0.45, 16))
    for xx in np.linspace(1.6, L - 1.0, 4):                                   # lifter valley bosses
        ms.append(B(xx - 0.3, -0.5, 4.4 - EPS, xx + 0.3, 0.5, 4.75))
    m = U(ms)
    bores = []
    for o in (-1, 1):
        n = np.array([o * S2, 0, S2])
        for xx in np.linspace(1.6, L - 1.0, 4):
            c = np.array([xx, o * 2.85, 4.65])
            bores.append(place(C(0, 0, -0.5, 1.0, 0.72, 24), tuple(c), tuple(n)))
    m = D(m, *bores)
    return m.translate([x, y, z])


@solid
def block_rack():
    """A returnable steel engine-block rack: the deck with its fork pockets, the long sides of square tube with
    their windows, corner posts with stacking cups, the ends open for the forks."""
    L, W, H = 30.0, 17.6, 7.6
    ms = [B(0, -W / 2, 0, L, W / 2, 0.8)]
    for o in (-1, 1):
        y0, y1 = (o * W / 2 - (o > 0) * 0.5, o * W / 2 + (o < 0) * 0.5)
        y0, y1 = min(y0, y1), max(y0, y1)
        wall = B(0, y0, 0.8 - EPS, L, y1, H)
        holes = [B(x0 + 1.0, y0 - 1, 1.6, x0 + 9.0 - 0.5, y1 + 1, H - 1.0) for x0 in (0.0, 10.0, 20.0)]
        ms.append(D(wall, *holes))
        for x in (0.0, L - 1.0):
            ms.append(B(x, y0 - (o < 0) * 0.2, 0, x + 1.0, y1 + (o > 0) * 0.2, H + 0.3))
            ms.append(C(x + 0.5, (y0 + y1) / 2, H + 0.3 - EPS, H + 0.8, 0.45, 16))
        ms.append(B(L / 2 - 0.5, y0 - (o < 0) * 0.15, 0.8, L / 2 + 0.5, y1 + (o > 0) * 0.15, H))
    m = U(ms)
    for x in (5.0, L - 8.0):
        m = D(m, B(x, -W / 2 - 1, 0.15, x + 3.0, W / 2 + 1, 0.62) - B(x - 1, -W / 2 + 1.2, -1, x + 4, W / 2 - 1.2, 2))
    return m


@solid
def block_set():
    """Six V8 blocks on their dunnage sheet, sized to drop into the rack."""
    ms = [B(0.6, -8.0, 0, 29.4, 8.0, 0.4)]
    for i in range(3):
        for o in (-1, 1):
            ms.append(v8_block(1.0 + i * 9.6, o * 4.0, 0.4 - EPS, 8.2))
    return U(ms)


def scene_engineblocks():
    s, zd, L = car(50.0)
    for i in range(4):
        x = 18.0 + i * 36.0
        put(s, block_rack(), "Sunflower Yellow", None, x, 0, zd)
        put(s, block_set(), "Iron Gray Metallic", None, x, 0, zd + 0.8)
    return s


# ================================================================== 2. transmissions on pallets
def trans_case(x, y, z, rz=0.0):
    """An automatic transmission standing on its bellhousing: the bell with its ribs and bolt bosses, the case,
    the extension housing and the yoke seal, the pan with its bolts on the side, the cooler line fittings, the
    shift lever and the vent."""
    ms = [rev([(0, 0), (3.1, 0), (3.1, 0.5), (2.7, 0.9), (2.0, 3.0), (0, 3.0)], 64)]
    for a in np.linspace(0, 2 * math.pi, 9)[:-1]:
        ms.append(Bc(2.9 * math.cos(a), 2.9 * math.sin(a), 0.45, 0.55, 0.55, 0.55).rotate([0, 0, 0]))
    for a in np.linspace(0, 2 * math.pi, 7)[:-1] + 0.25:
        ms.append(M.hull_points([(2.3 * math.cos(a) + d * math.sin(a), 2.3 * math.sin(a) - d * math.cos(a), zz)
                                 for d in (-0.15, 0.15) for zz in (0.9, 2.6)] +
                                [(3.0 * math.cos(a) + d * math.sin(a), 3.0 * math.sin(a) - d * math.cos(a), 0.9)
                                 for d in (-0.15, 0.15)]))
    ms.append(C(0, 0, 3.0 - EPS, 7.2, 1.85, 48))                       # the case
    for zz in (4.2, 5.6):
        ms.append(C(0, 0, zz, zz + 0.3, 1.98, 48))
    ms.append(C(0, 0, 7.2 - EPS, 8.0, 1.85, 48, 1.0))                  # taper to the extension
    ms.append(C(0, 0, 8.0 - EPS, 10.0, 0.95, 32))
    ms.append(C(0, 0, 10.0 - EPS, 10.5, 0.7, 24))
    ms.append(M.hull_points([(x, y, z) for x in (-1.45, 1.45) for y, z in ((1.5, 3.25), (2.6, 4.35), (1.5, 7.15), (2.6, 7.15))]))  # pan
    for zz in (4.8, 6.0, 6.9):
        for xx in (-1.15, 1.15):
            ms.append(CY(2.6 - EPS, 2.75, xx, zz, 0.16, 6))
    for zz in (4.6, 5.4):                                              # cooler fittings
        ms.append(CX(1.7, 2.35, -0.9, zz, 0.28, 8))
        ms.append(CX(2.2, 2.4, -0.9, zz, 0.36, 6))
    ms.append(B(-2.3, -0.4, 5.9, -1.7, 0.4, 6.4))                       # shift lever
    ms.append(C(-0.4, -1.4, 7.6, 8.4, 0.2, 8).rotate([0, 0, 0]))       # vent
    return U(ms).rotate([0, 0, rz]).translate([x, y, z])


@solid
def trans_pallet():
    """A pallet of four transmissions, standing on their bells, banded to a top frame below the bells."""
    w, d = 14.0, 14.0
    ms = [pallet(w, d, 1.6).translate([-w / 2, -d / 2, 0])]
    for i, (xx, yy) in enumerate(((-3.4, -3.4), (3.4, -3.4), (-3.4, 3.4), (3.4, 3.4))):
        ms.append(trans_case(xx, yy, 1.6 - EPS, 90.0 * i))
    return U(ms)


def scene_transmissions():
    s, zd, L = car(50.0)
    for i in range(8):
        put(s, trans_pallet(), "Caramel", (2.0, "Silver"), 16.0 + (i // 2) * 34.0 + (i % 2) * 15.5, 0, zd)
    return s


# ================================================================== 3. rear axle housings
def axle_housing(x, y, z, base):
    """A truck rear axle housing along y at height z (its tube axis): the banjo center with the cover and its
    bolts, the pinion snout and its yoke flange, the tubes, spring seats, the brake flanges and spindles."""
    T = 9.0
    ms = [hcyl_y(-T, T, 0, 0, 0.75, base - z)]
    ms.append(ball(0, 0, 0, 2.3, base - z))
    ms.append(hcyl_y(-1.1 - 0.5, -1.1, 0, 0, 2.15, base - z))           # the cover flange
    ms.append(ball(0, -0.8, 0, 2.0, base - z))
    for a in np.linspace(0, 2 * math.pi, 11)[:-1]:
        ms.append(CY(-1.75, -1.55, 1.95 * math.cos(a), 1.95 * math.sin(a), 0.18, 6) if math.sin(a) > -0.5 else B(0, 0, 0, 0, 0, 0))
    ms.append(rev_snout())
    for o in (-1, 1):
        ms.append(B(-0.9, o * 6.0 - 0.9, 0.5, 0.9, o * 6.0 + 0.9, 0.95))   # spring seats
        ms.append(B(-0.25, o * 6.0 - 0.9, 0.6, 0.25, o * 6.0 + 0.9, 1.25))  # u-bolt bosses
        ms.append(hcyl_y(o * T - (o > 0) * 0.35, o * T + (o < 0) * 0.35, 0, 0, 1.55, base - z))
        ms.append(hcyl_y(o * (T + 0.35) - (o > 0) * 1.4, o * (T + 0.35) + (o < 0) * 1.4, 0, 0, 0.55, base - z))
    m = U([q for q in ms if not q.is_empty()])
    return m.translate([x, y, z])


def rev_snout():
    """The pinion snout and its yoke flange, pointing +x, with a 45 degree keel."""
    sn = hcyl_x(1.6, 3.6, 0, 0, 1.0, -1.6)
    fl = hcyl_x(3.6, 4.0, 0, 0, 1.15, -1.6)
    return sn + fl


@solid
def axle_layer():
    """Four axle housings side by side on three notched timbers."""
    zb = 1.6
    ms = [timber(-1.0, 25.0, y, 0, 1.6, zb) for y in (-6.0, 0.0, 6.0)]
    for i in range(4):
        ms.append(axle_housing(2.0 + i * 6.6, 0, zb + 2.45, zb - EPS))
    return U(ms)


def scene_axles():
    s, zd, L = car(50.0)
    for i in range(5):
        put(s, axle_layer(), "Cocoa Brown", (1.6, "Black"), 10.0 + i * 31.0, 0, zd, rz=0.0)
    return s


# ================================================================== 4. truck frame rails
def frame_rail(x0, L, y, z, flip=1):
    """A heavy truck frame rail: a C-channel lying web down, flanges up, the web punched with bolt holes, the
    gussets and crossmember brackets bolted to the flanges, the step where the frame kicks up."""
    wd, fh, t = 2.9, 1.0, 0.3
    ms = [B(x0, y - wd / 2, z, x0 + L, y + wd / 2, z + t)]
    ms += [B(x0, y - wd / 2, z, x0 + L, y - wd / 2 + t, z + fh), B(x0, y + wd / 2 - t, z, x0 + L, y + wd / 2, z + fh)]
    for xx in np.linspace(x0 + 10.0, x0 + L - 10.0, 4):                 # crossmember brackets
        ms.append(B(xx - 0.8, y - wd / 2 + t - EPS, z + t - EPS, xx + 0.8, y - wd / 2 + 0.9, z + fh))
        for dx in (-0.45, 0.45):
            ms.append(hexz(xx + dx, y - wd / 2 + 0.6, z + fh, 0.18, 0.15))
    m = U(ms)
    holes = [C(xx, y + dy, z - 1, z + 1, 0.22, 10) for xx in np.arange(x0 + 2.0, x0 + L - 1.0, 2.2) for dy in (-0.6, 0.6)]
    return D(m, *holes)


@solid
def rail_bundle():
    """Eight frame rails 100 mm long in two layers on wood spacers, banded in four places."""
    L = 100.0
    ms = []
    for k in range(2):
        z = k * 1.6
        if k:
            ms += [B(xx - 0.7, -6.4, 1.0 - EPS, xx + 0.7, 6.4, 1.6 + EPS) for xx in (6.0, 34.0, 66.0, 94.0)]
        for j in range(4):
            ms.append(frame_rail(0.0, L, -4.65 + j * 3.1, z))
    m = U(ms)
    for xx in (14.0, 40.0, 60.0, 86.0):
        m = m + band_x(xx, 0, 0, 12.6, 2.6, 0.18, 0.45)
    return m


def scene_framerails():
    s, zd, L = car(60.0)
    for x in (L / 2 - 40.0, L / 2 + 40.0):
        put(s, blocking_y(16.0), "Cocoa Brown", None, x, 0, zd)
        put(s, blocking_y(16.0), "Cocoa Brown", None, x, 0, zd + 1.6 + 2.6)
    put(s, rail_bundle(), "Black", None, L / 2, 0, zd + 1.6)
    put(s, rail_bundle(), "Black", None, L / 2, 0, zd + 3.2 + 2.6)
    return s


# ================================================================== 5. stamping dies
@solid
def stamping_die(L=34.0, W=22.0):
    """A closed draw die set for a fender: the ribbed cast lower shoe with its lifting lugs and keeper slots, the
    four guide posts with their bushings, the die steels between the shoes, the parallels, the cast upper shoe
    (its edges chamfered underneath) with ribbed pockets, the pressure-pin plate and the stock-guide."""
    zl, zu0, zu1 = 3.2, 9.0, 12.0
    ms = [B(0, -W / 2, 0, L, W / 2, zl)]
    for x in np.linspace(3.0, L - 3.0, 6):                             # cast ribs on the lower shoe's sides
        for o in (-1, 1):
            ms.append(B(x - 0.35, o * W / 2 - (o > 0) * EPS - (o < 0) * 0.4, 0, x + 0.35, o * W / 2 + (o > 0) * 0.4 + (o < 0) * EPS, zl))
    for x in (-1.2, L):                                                # lifting lugs at the ends
        ms.append(D(B(x, -3.0, 0, x + 1.2, 3.0, zl), CX(x - 1, x + 3, 0, 1.6, 0.6, 16)))
    for (x, y) in ((3.0, -W / 2 + 3.0), (L - 3.0, -W / 2 + 3.0), (3.0, W / 2 - 3.0), (L - 3.0, W / 2 - 3.0)):
        ms.append(C(x, y, zl - EPS, zu0 + 0.5, 1.0, 32))                # guide posts
        ms.append(C(x, y, zl - EPS, zl + 0.6, 1.6, 32))                 # the post's boss
    core = [(6.0, zl), (L - 6.0, zl), (L - 6.0, zu0 - 1.4), (L - 9.0, zu0 - 0.6), (L / 2, zu0), (9.0, zu0 - 0.6), (6.0, zu0 - 1.4)]
    ms.append(ext_y(core, -W / 2 + 5.0, W / 2 - 5.0))                  # die steels, a crowned draw line
    ms.append(B(6.0, -W / 2 + 5.0, zu0 - 1.4, L - 6.0, W / 2 - 5.0, zu0 + EPS))
    for x in (6.5, L - 8.5):                                           # parallels
        ms.append(B(x - 1.0, -W / 2 + 1.4, zl - EPS, x + 1.0, -W / 2 + 4.0, zu0 + EPS))
        ms.append(B(x - 1.0, W / 2 - 4.0, zl - EPS, x + 1.0, W / 2 - 1.4, zu0 + EPS))
    # upper shoe: 45 degree chamfer underneath to the full plan
    ms.append(M.hull_points([(x, y, zu0) for x in (2.0, L - 2.0) for y in (-W / 2 + 2.0, W / 2 - 2.0)] +
                            [(x, y, zu0 + 2.0) for x in (0, L) for y in (-W / 2, W / 2)] +
                            [(x, y, zu1) for x in (0, L) for y in (-W / 2, W / 2)]))
    m = U(ms)
    pockets = [B(x0, y0, zu1 - 1.0, x0 + 6.6, y0 + 6.0, zu1 + 1) for x0 in (2.2, 9.8, 17.4, 25.0) for y0 in (-W / 2 + 1.8, W / 2 - 7.8)]
    pockets.append(B(2.2, -W / 2 + 8.8, zu1 - 1.0, L - 2.2, W / 2 - 8.8, zu1 + 1))
    m = D(m, *[p for p in pockets])
    adds = []
    for (x, y) in ((3.0, -W / 2 + 3.0), (L - 3.0, -W / 2 + 3.0), (3.0, W / 2 - 3.0), (L - 3.0, W / 2 - 3.0)):
        adds.append(C(x, y, zu1 - 1.0 - EPS, zu1 + 0.4, 1.4, 32))     # bushing bosses
    for x in (6.0, L - 6.0):
        adds.append(C(x, 0, zu1 - 1.0 - EPS, zu1 - 0.2, 0.9, 24))
    adds.append(nameplate_y(L / 2, -W / 2, 1.0, 4.0, 1.4))
    adds.append(nameplate_y(L / 2, -W / 2, zu1 - 0.5, 3.0, 0.8))
    return U([m] + adds)


def scene_stampdies():
    s, zd, L = car(50.0)
    for i in range(3):
        put(s, blocking_y(24.0), "Cocoa Brown", None, 22.0 + i * 52.0, 0, zd)
        put(s, blocking_y(24.0), "Cocoa Brown", None, 50.0 + i * 52.0, 0, zd)
    for i in range(3):
        put(s, stamping_die(), "Marine Blue", (9.0, "Sunflower Yellow"), 36.0 + i * 52.0, 0, zd + 1.6)
    return s


# ================================================================== 6. crankshafts in cradles
def _crank(x0, z, n=8, base=0.0):
    """An engine crankshaft along x at height z: the main journals, the throws (cheeks with counterweights) at
    90 degree steps, the front snout with its keyway and the flywheel flange; everything keeled at 45 degrees
    down to base."""
    rm, rp, s, rc = 1.5, 1.3, 2.3, 3.4
    ms = []
    x = x0
    ms.append(hcyl_x(x, x + 3.0, 0, z, 0.9, base))                    # snout
    ms.append(hcyl_x(x + 0.8, x + 1.6, 0, z, 1.4, base))              # timing gear
    x += 3.0
    for i in range(n):
        th = math.pi / 2 * (i % 4) + (math.pi / 4)
        ms.append(hcyl_x(x - EPS, x + 1.8, 0, z, rm, base))           # main journal
        x += 1.8
        pu, pz = s * math.cos(th), z + s * math.sin(th)
        cu, cz = -1.3 * math.cos(th), z - 1.3 * math.sin(th)
        pts = _circ(0, z, rm + 0.4) + _circ(pu, pz, rp + 0.5) + _circ(cu, cz, rc - 1.3)
        pts += _keel_pts(0, z, rm + 0.4, base) + _keel_pts(pu, pz, rp + 0.5, base) + _keel_pts(cu, cz, rc - 1.3, base)
        ms.append(_hull_x(pts, x - EPS, x + 0.9))                      # first cheek
        ms.append(hcyl_x(x + 0.9 - EPS, x + 2.7, pu, pz, rp, base))    # crank pin
        ms.append(_hull_x(pts, x + 2.7 - EPS, x + 3.6))                # second cheek
        x += 3.6
    ms.append(hcyl_x(x - EPS, x + 1.8, 0, z, rm, base))
    x += 1.8
    ms.append(hcyl_x(x - EPS, x + 1.0, 0, z, 3.2, base))              # flywheel flange
    m = U(ms)
    bolts = [CX(x + 0.6, x + 2.0, 2.2 * math.cos(a), z + 2.2 * math.sin(a), 0.25, 8)
             for a in np.linspace(0, 2 * math.pi, 9)[:-1] if math.sin(a) > -0.3]
    m = D(m, *bolts, B(x0 - 1, -0.15, z + 0.7, x0 + 1.6, 0.15, z + 1.2))
    return m


@solid
def crank_cradle():
    """A crankshaft on its shipping cradle: two oak sleds, a deck and a saddle at every main."""
    zb = 1.6
    ms = [timber(-1.0, 51.0, y, 0, 1.6, 1.0) for y in (-3.6, 3.6)]
    ms.append(B(-1.0, -4.4, 1.0 - EPS, 51.0, 4.4, zb))
    ms.append(_crank(0.0, zb + 4.4, 8, zb - EPS))
    return U(ms)


def scene_crankshafts():
    s, zd, L = car(50.0)
    for i in range(3):
        put(s, crank_cradle(), "Cocoa Brown", (1.6, "Silver"), 30.0 + i * 57.0, 0, zd)
    return s


# ================================================================== 7. tire curing press
@solid
def tire_press():
    """A twin-cavity tire curing press: the base frame with its steam chests, two dome housings with the
    bladder mechanism caps, the cam side frames with their slots, the loader columns, the hydraulic cylinders,
    the steam and condensate headers with valves, the operator panel."""
    L, W, hb = 30.0, 16.0, 6.0
    ms = [B(0, -W / 2, 0, L, W / 2, hb)]
    ms.append(B(-0.3, -W / 2 - 0.3, 0, L + 0.3, W / 2 + 0.3, 0.8))
    for x in (8.0, 22.0):
        ms.append(C(x, 0, hb - EPS, hb + 3.0, 6.2, 72))                 # lower platen ring
        ms.append(C(x, 0, hb + 3.0 - EPS, hb + 3.5, 6.6, 72))           # parting line
        ms.append(rev([(0, 0), (6.4, 0), (6.4, 1.6), (5.4, 3.4), (3.2, 4.6), (0, 4.9)], 72).translate([x, 0, hb + 3.5 - EPS]))
        ms.append(C(x, 0, hb + 8.3, hb + 10.0, 1.4, 32))                # bladder cylinder cap
        ms.append(C(x, 0, hb + 10.0 - EPS, hb + 10.4, 1.8, 32))
        ms.append(bolts_ring(x, 0, hb + 10.4, 1.4, 8, 0.2, 0.15))
    for x in (-0.2, L - 1.8):                                         # side frames with their cam slots
        plate = ext_y([(x, hb - EPS), (x + 2.0, hb - EPS), (x + 2.0, hb + 13.0), (x, hb + 13.0)], -W / 2 + 1.0, W / 2 - 1.0)
        plate = M.hull_points([(x, y, hb - EPS) for y in (-W / 2 + 0.5, W / 2 - 0.5)] +
                              [(x + 2.0, y, hb - EPS) for y in (-W / 2 + 0.5, W / 2 - 0.5)] +
                              [(x, y, hb + 13.0) for y in (-3.0, 3.0)] + [(x + 2.0, y, hb + 13.0) for y in (-3.0, 3.0)])
        slot = U([C(0, 0, -2, 4, 0.7, 16).rotate([0, 90, 0]).translate([x - 1, 0, zz]) for zz in (hb + 4.5, hb + 9.5)])
        slot = slot + B(x - 1, -0.7, hb + 4.5, x + 3, 0.7, hb + 9.5)
        ms.append(D(plate, slot))
        ms.append(CX(x - 0.5 if x < 1 else x + 2.0 - EPS, x + EPS if x < 1 else x + 2.5, 0, hb + 11.5, 1.0, 24))
    for x in (4.0, 15.0, 26.0):                                       # hydraulic cylinders on the front
        ms.append(C(x, -W / 2 - 0.9, 0.8 - EPS, hb + 4.0, 0.9, 24))
        ms.append(B(x - 0.4, -W / 2 - 0.6, 0.8, x + 0.4, -W / 2 + EPS, hb + 4.0))
        ms.append(C(x, -W / 2 - 0.9, hb + 4.0 - EPS, hb + 5.2, 0.45, 16))
        ms.append(B(x - 0.5, -W / 2 - 1.4, hb + 5.2 - EPS, x + 0.5, -W / 2 + EPS, hb + 5.8))
    for zz, r in ((2.0, 0.55), (3.8, 0.45)):                          # headers along the back
        ms.append(hcyl_x(1.0, L - 1.0, W / 2 + 0.8, zz, r, 0.0))
        ms.append(B(1.0, W / 2 - EPS, zz - 0.3, L - 1.0, W / 2 + 0.8, zz + 0.1))
    for x in (6.0, 15.0, 24.0):
        ms.append(C(x, W / 2 + 0.8, 3.8, 5.6, 0.3, 12))
        ms.append(C(x, W / 2 + 0.8, 5.6 - EPS, 5.9, 0.6, 12))
        ms.append(B(x - 0.35, W / 2 + 0.3, 2.0, x + 0.35, W / 2 + 1.3, 2.9))
    ms.append(B(L / 2 - 2.0, -W / 2 - 1.6, 0.8 - EPS, L / 2 + 2.0, -W / 2 + EPS, 4.8))   # operator panel
    ms.append(M.hull_points([(L / 2 + dx, -W / 2 - 1.6 + dy, zz) for dx in (-2.0, 2.0)
                             for dy, zz in ((0.0, 4.8 - EPS), (1.6, 4.8 - EPS), (1.0, 6.0), (1.6, 6.0))]))
    for dx in (-1.2, -0.4, 0.4, 1.2):
        ms.append(CY(-W / 2 - 1.8, -W / 2 - 1.6 + EPS, L / 2 + dx, 3.8, 0.22, 10))
    ms.append(nameplate_y(L / 2, -W / 2 - 1.6, 2.4, 2.4, 0.9))
    return U(ms)


def scene_tirepress():
    s, zd, L = car(50.0)
    put(s, blocking_y(20.0), "Cocoa Brown", None, L / 2 - 14.0, 0, zd)
    put(s, blocking_y(20.0), "Cocoa Brown", None, L / 2 + 14.0, 0, zd)
    put(s, tire_press(), "Mistletoe Green", None, L / 2, 0, zd + 1.6)
    return s


# ================================================================== 8. stamped door panels
def door_panel(x, y, z):
    """A stamped door inner standing on edge in the comb (in the x-z plane, 0.5 mm thick): the window frame,
    the belt-line reinforcement, the speaker and handle pockets, the hinge pads."""
    out = [(0, 0), (11.0, 0), (11.6, 2.0), (11.6, 5.0), (11.0, 5.6), (8.4, 9.4), (1.2, 9.4), (0.0, 5.6)]
    win = [(1.4, 6.2), (10.0, 6.2), (8.0, 8.8), (1.8, 8.8)]
    m = D(ext_y(out, -0.25, 0.25), ext_y(win, -1, 1))
    ms = [m, B(0.2, -0.45, 5.2, 11.2, 0.45, 5.7)]                       # belt reinforcement
    ms.append(D(CY(-0.45, 0.45, 3.2, 2.6, 1.2, 28), CY(-0.6, 0.6, 3.2, 2.6, 0.9, 28)))  # speaker pocket ring
    ms.append(B(7.0, -0.4, 3.6, 9.6, 0.4, 4.4))                         # handle pocket
    for zz in (1.4, 3.8):
        ms.append(B(10.9, -0.45, zz, 11.6, 0.45, zz + 0.9))              # hinge pads
    return U([q for q in ms if not q.is_empty()]).translate([x, y, z])


@solid
def door_rack():
    """A door rack: the steel deck, the comb dunnage that holds twelve stamped door inners on edge, the stacking
    corner pads."""
    L, W = 14.0, 18.0
    ms = [B(-1.6, -W / 2, 0, L + 1.6, W / 2, 0.8)]
    ms.append(B(-0.6, -W / 2 + 0.6, 0.8 - EPS, L + 0.6, W / 2 - 0.6, 1.6))       # comb base
    for i in range(12):
        y = -W / 2 + 1.5 + i * 1.36
        ms.append(door_panel(1.0, y, 1.6 - EPS))
        ms.append(B(-0.6, y - 0.55, 1.6 - EPS, 1.2, y + 0.55, 3.4))            # comb teeth hug the panel's ends
        ms.append(B(L - 2.2, y - 0.55, 1.6 - EPS, L + 0.6, y + 0.55, 3.0))
    for x in (-1.6, L + 0.4):
        for y in (-W / 2, W / 2 - 1.2):
            ms.append(B(x, y, 0.8 - EPS, x + 1.2, y + 1.2, 1.6))
    return U(ms)


def scene_doorracks():
    s, zd, L = car(50.0)
    for i in range(8):
        put(s, door_rack(), "Sunflower Yellow", (1.6, "Gray"), 14.0 + i * 20.0, 0, zd)
    return s


# ------------------------------------------------------------------ building helpers
def window_y(x0, x1, z0, z1, y, out=-1, cols=2, rows=2, depth=0.4):
    """A window in a wall face at y (facing out): the opening sunk ``depth``, its muntins, a sill 0.3 proud."""
    hole = B(x0, y - out * depth, z0, x1, y + out * 1.0, z1)
    bars = []
    for i in range(1, cols):
        xx = x0 + (x1 - x0) * i / cols
        bars.append(B(xx - 0.15, y - out * (depth + EPS), z0, xx + 0.15, y - out * 0.1, z1))
    for j in range(1, rows):
        zz = z0 + (z1 - z0) * j / rows
        bars.append(B(x0, y - out * (depth + EPS), zz - 0.15, x1, y - out * 0.1, zz + 0.15))
    sill = B(x0 - 0.3, min(y - out * 0.3, y + out * 0.3), z0 - 0.35, x1 + 0.3, max(y - out * 0.3, y + out * 0.3), z0)
    return hole, U(bars + [sill])


def window_x(y0, y1, z0, z1, x, out=-1, cols=2, rows=2, depth=0.4):
    hole = B(x - out * depth, y0, z0, x + out * 1.0, y1, z1)
    hole = B(min(x - out * depth, x + out * 1.0), y0, z0, max(x - out * depth, x + out * 1.0), y1, z1)
    bars = []
    for i in range(1, cols):
        yy = y0 + (y1 - y0) * i / cols
        bars.append(B(min(x - out * (depth + EPS), x - out * 0.1), yy - 0.15, z0, max(x - out * (depth + EPS), x - out * 0.1), yy + 0.15, z1))
    for j in range(1, rows):
        zz = z0 + (z1 - z0) * j / rows
        bars.append(B(min(x - out * (depth + EPS), x - out * 0.1), y0, zz - 0.15, max(x - out * (depth + EPS), x - out * 0.1), y1, zz + 0.15))
    sill = B(min(x - out * 0.3, x + out * 0.3), y0 - 0.3, z0 - 0.35, max(x - out * 0.3, x + out * 0.3), y1 + 0.3, z0)
    return hole, U(bars + [sill])


def wall_with(body, wins, adds=()):
    holes = [w[0] for w in wins]
    return U([D(body, *holes)] + [w[1] for w in wins] + list(adds))


def coursing(x0, x1, y0, y1, z0, z1, pitch=0.9):
    """Block coursing: fine grooves round a box's four faces, 0.12 mm deep."""
    cuts = []
    for z in np.arange(z0 + pitch, z1 - 0.3, pitch):
        cuts.append(D(B(x0 - 1, y0 - 1, z - 0.06, x1 + 1, y1 + 1, z + 0.06), B(x0 + 0.12, y0 + 0.12, z - 1, x1 - 0.12, y1 - 0.12, z + 1)))
    return U(cuts)


# ================================================================== 9. car wash
@solid
def car_wash():
    """A drive-through tunnel car wash: the block building on its slab, the tunnel with its 45 degree ceiling
    and the conveyor track, two brush towers and the drying arch inside, the raised entrance facade with a blank
    sign panel, clerestory windows, the equipment room with louvres and a door, rooftop units."""
    L, W, H = 56.0, 22.0, 14.0
    zs = 0.8
    ms = [B(-6.0, -W / 2 - 3.0, 0, L + 6.0, W / 2 + 8.0, zs)]
    body = B(0, -W / 2, zs - EPS, L, W / 2, H)
    body = D(body, coursing(0, L, -W / 2, W / 2, zs, H - 1.2))
    tun = ext_x([(-7.0, zs), (7.0, zs), (7.0, 9.5), (3.0, 13.0 - 0.0), (-3.0, 13.0), (-7.0, 9.5)], -1, L + 1)
    tun = ext_x([(-7.0, zs), (7.0, zs), (7.0, 9.0), (3.5, 12.5), (-3.5, 12.5), (-7.0, 9.0)], -1, L + 1)
    wins = [window_y(x0, x0 + 6.0, 9.6, 12.2, y, o, 3, 1, 0.35) for x0 in (6.0, 16.0, 26.0, 36.0) for y, o in ((-W / 2, -1),)]
    wins += [window_y(x0, x0 + 6.0, 9.6, 12.2, W / 2, 1, 3, 1, 0.35) for x0 in (6.0, 16.0, 26.0)]
    ms.append(wall_with(D(body, tun), wins))
    ms.append(D(B(0, -W / 2 - 0.3, H - 1.2, L, W / 2 + 0.3, H + 0.5), B(0.5, -W / 2 + 0.5, H - 0.2, L - 0.5, W / 2 - 0.5, H + 1)))  # coping and parapet
    # entrance facade, raised, with the blank sign panel
    fac = M.hull_points([(x, y, z) for x in (-1.0, 0.6) for y in (-W / 2 - 0.6, W / 2 + 0.6) for z in (zs - EPS, H + 2.5)] +
                        [(x, y, H + 5.5) for x in (-1.0, 0.6) for y in (-6.0, 6.0)])
    fac = D(fac, ext_x([(-7.0, zs - 1), (7.0, zs - 1), (7.0, 9.0), (3.5, 12.5), (-3.5, 12.5), (-7.0, 9.0)], -2, 2))
    fac = D(fac, B(-1.2, -5.0, H + 0.4, -0.8, 5.0, H + 4.2))
    ms.append(fac)
    ms.append(B(-1.0, -5.0 - EPS, H + 0.4, -0.8 + EPS, 5.0, H + 4.2))
    # conveyor track and the inside equipment
    for y in (-3.6, -2.6):
        ms.append(B(-1.0, y, zs - EPS, L + 1.0, y + 0.4, zs + 0.35))
    for x in (12.0, 22.0):
        for o in (-1, 1):
            ms.append(C(x, o * 5.2, zs - EPS, 8.0, 1.3, 32))                    # brush towers
            for zz in np.arange(zs + 0.8, 7.6, 0.9):
                ms.append(C(x, o * 5.2, zz, zz + 0.3, 1.5, 32))
            ms.append(B(x - 0.4, o * 5.2 + (o < 0) * 0.0 - 0.4, 8.0 - EPS, x + 0.4, o * 7.0, 8.6))
            ms.append(C(x, o * 5.2, 8.0 - EPS, 8.6, 0.5, 16))
            ms.append(B(x - 0.5, o * 6.4 - 0.5, zs - EPS, x + 0.5, o * 7.0 + 0.0, 8.6) if o > 0 else B(x - 0.5, -7.0, zs - EPS, x + 0.5, -6.4, 8.6))
    for x in (40.0, 47.0):                                              # drying arch: blowers in the ceiling's flanks
        for o in (-1, 1):
            ms.append(M.hull_points([(xx, o * yy, zz) for xx in (x - 1.0, x + 1.0)
                                     for yy, zz in ((7.0 + EPS, 9.0 - 2.0), (7.0 + EPS, 9.0 + 0.0), (5.6, 9.0 - 0.6), (5.6, 9.0 + 1.4))]))
    # equipment room on the back side
    er = B(36.0, W / 2 - EPS, zs - EPS, L, W / 2 + 6.0, 10.0)
    er = D(er, coursing(36.0, L, W / 2, W / 2 + 6.0, zs, 9.0))
    ms.append(er)
    ms.append(B(35.8, W / 2 - EPS, 9.6, L + 0.2, W / 2 + 6.3, 10.4))
    ms.append(door_y(40.0, 42.4, zs, zs + 7.0, W / 2 + 6.0, 1))
    ms.append(louvres_y(46.0, 51.0, 3.0, 7.0, W / 2 + 6.0, 1))
    ms.append(louvres_x(W / 2 + 1.0, W / 2 + 5.0, 3.0, 7.0, L, 1))
    for x in (12.0, 30.0):                                              # rooftop units
        ms.append(B(x, -4.0, H - 0.2 - EPS, x + 6.0, 0.0, H + 2.6))
        ms.append(louvres_y(x + 0.8, x + 5.2, H + 0.4, H + 2.2, -4.0, -1))
        ms.append(C(x + 3.0, 2.0, H - 0.2 - EPS, H + 1.4, 1.0, 24))
    ms.append(B(L, -W / 2 - 0.3, zs - EPS, L + 0.6, W / 2 + 0.3, H + 0.5))   # exit pilaster frame
    return U(ms)


@solid
def vacuum_island():
    """A vacuum and pay island: the curb with its striped ends, three vacuum canisters on pedestals with their
    swing booms and hose cuffs, the pay kiosk with its screen and canopy (chamfered underneath)."""
    ms = [B(0, -2.4, 0, 30.0, 2.4, 0.7)]
    ms.append(B(0.3, -2.1, 0.7 - EPS, 29.7, 2.1, 0.9))
    for x in (4.0, 11.0, 18.0):
        ms.append(B(x - 0.9, -0.9, 0.9 - EPS, x + 0.9, 0.9, 4.2))
        ms.append(C(x, 0, 4.2 - EPS, 7.0, 1.4, 32))
        ms.append(rev([(0, 0), (1.4, 0), (1.5, 0.2), (0.9, 0.8), (0, 0.8)], 32).translate([x, 0, 7.0 - EPS]))
        ms.append(bar((x, 0, 7.6), (x + 1.6, 0, 9.2), 0.45))                # boom at 45 degrees
        ms.append(C(x + 1.6, 0, 8.9, 9.6, 0.35, 12))
        ms.append(CY(-1.0 - 0.3, -0.9 + EPS, x - 0.4, 2.6, 0.35, 12))        # hose cuffs on the pedestal
        ms.append(CY(0.9 - EPS, 1.2, x + 0.4, 3.2, 0.35, 12))
    # pay kiosk
    ms.append(B(23.0, -1.6, 0.9 - EPS, 27.0, 1.6, 6.0))
    ms.append(D(B(23.0, -1.6, 0.9, 27.0, 1.6, 6.0), B(23.8, -2.0, 3.0, 26.2, -1.3, 4.8)))
    ms.append(B(23.6, -1.85, 2.4, 26.4, -1.6 + EPS, 2.8))
    ms.append(M.hull_points([(x, y, z) for x in (23.0, 27.0) for y in (-1.6, 1.6) for z in (6.0 - EPS,)] +
                            [(x, y, z) for x in (22.0, 28.0) for y in (-2.6, 2.6) for z in (7.0, 7.6)]))
    for x in (1.0, 29.0):
        for k, y in enumerate(np.arange(-2.1, 2.1, 0.8)):
            ms.append(B(x - 0.7, y, 0.9 - EPS, x + 0.7, y + 0.4, 1.05))
    return U(ms)


# ================================================================== 10. service garage
@solid
def service_garage():
    """A 1950s two-bay service garage in brick: the office with its corner storefront and door, two bays with
    roll-up doors between pilasters, the stepped false front with coping, side windows, a back door, the
    chimney, the vent stacks, the downspouts."""
    L, W, H = 44.0, 24.0, 13.0
    zs = 0.6
    ms = [B(-4.0, -W / 2 - 8.0, 0, L + 3.0, W / 2 + 2.0, zs)]
    body = B(0, -W / 2, zs - EPS, L, W / 2, H)
    body = D(body, coursing(0, L, -W / 2, W / 2, zs, H - 0.6, 0.55))
    wins = [window_y(1.2, 11.0, 2.6, 9.4, -W / 2, -1, 4, 2, 0.5)]                 # office storefront
    wins += [window_x(-W / 2 + 1.2, -W / 2 + 8.0, 2.6, 9.4, 0.0, -1, 3, 2, 0.5)]  # storefront round the corner
    wins += [window_x(y0, y0 + 4.0, 5.0, 9.4, L, 1, 2, 2, 0.4) for y0 in (-6.0, 2.0)]
    wins += [window_y(x0, x0 + 4.0, 6.0, 9.6, W / 2, 1, 2, 2, 0.4) for x0 in (4.0, 20.0, 34.0)]
    adds = []
    for x0 in (16.0, 30.0):                                            # the bays: doors sunk, pilasters between
        body = D(body, B(x0, -W / 2 - 1, zs, x0 + 11.0, -W / 2 + 0.6, 10.4))
        adds.append(rollup_y(x0, x0 + 11.0, zs, 10.4, -W / 2 + 0.6, -1))
    for x in (13.6, 27.6, 41.6):
        adds.append(B(x, -W / 2 - 0.6, zs - EPS, x + 2.4, -W / 2 + EPS, H + 0.6))
        adds.append(B(x - 0.2, -W / 2 - 0.8, H + 0.6 - EPS, x + 2.6, -W / 2 + EPS, H + 1.0))
    adds.append(door_y(8.0, 10.6, zs, zs + 7.4, W / 2, 1))
    # stepped false front
    ff = ext_y([(-0.4, H - EPS), (L + 0.4, H - EPS), (L + 0.4, H + 2.0), (L - 8.0, H + 2.0), (L - 8.0, H + 3.4),
                (8.0, H + 3.4), (8.0, H + 2.0), (-0.4, H + 2.0)], -W / 2 - 0.4, -W / 2 + 0.8)
    adds.append(ff)
    adds.append(ext_y([(-0.7, H + 1.8), (L + 0.7, H + 1.8), (L + 0.7, H + 2.3), (L - 7.7, H + 2.3), (L - 7.7, H + 3.7),
                       (7.7, H + 3.7), (7.7, H + 2.3), (-0.7, H + 2.3)], -W / 2 - 0.7, -W / 2 + 1.0))
    adds.append(B(L / 2 - 9.0, -W / 2 - 0.6, H + 0.3, L / 2 + 9.0, -W / 2 - 0.4 + EPS, H + 3.0))   # blank sign band
    adds.append(D(B(0, -W / 2 + 0.8, H - 0.4, L, W / 2, H + 0.8), B(0.5, -W / 2 + 1.3, H, L - 0.5, W / 2 - 0.5, H + 2)))  # parapet
    adds.append(B(L - 6.0, W / 2 - 4.0, H - EPS, L - 3.6, W / 2 - 1.6, H + 5.0))     # chimney
    adds.append(B(L - 6.3, W / 2 - 4.3, H + 5.0 - EPS, L - 3.3, W / 2 - 1.3, H + 5.5))
    for x, y in ((12.0, 4.0), (24.0, 0.0), (34.0, 6.0)):
        adds.append(C(x, y, H - EPS, H + 2.2, 0.4, 12))
    for x in (0.4, L - 0.4):
        adds.append(B(x - 0.35, W / 2 - EPS, zs, x + 0.35, W / 2 + 0.5, H))         # downspouts
    adds.append(nameplate_y(L / 2 + 6.0, -W / 2 - 0.6, 11.2, 2.0, 0.8))
    ms.append(wall_with(body, wins, [a for a in adds if not a.is_empty()]))
    # the front apron's oil-stained pad and the air post
    ms.append(B(14.0, -W / 2 - 7.0, zs - EPS, 43.0, -W / 2 - 0.6, zs + 0.15))
    ms.append(C(6.0, -W / 2 - 5.0, zs - EPS, zs + 5.0, 0.5, 16))
    ms.append(C(6.0, -W / 2 - 5.0, zs - EPS, zs + 0.5, 1.2, 24))
    ms.append(B(5.6, -W / 2 - 5.5, zs + 3.0, 6.4, -W / 2 - 4.5, zs + 4.6))
    return U(ms)


# ================================================================== 11. Quonset tire shop
@solid
def quonset_tire_shop():
    """A Quonset hut tire shop: the corrugated arch on its slab, the false front with the big roll-up door, the
    man door, windows and a blank sign band, the rear end wall with its window, skylight strips, a lean-to
    tire rack along the side and the stacks of used tires out front."""
    L, R = 40.0, 11.0
    zs = 0.6
    ms = [B(-8.0, -R - 7.0, 0, L + 2.0, R + 2.0, zs)]
    arch = D(CX(0, L, 0, zs - EPS, R, 96), B(-1, -R - 1, -R, L + 1, R + 1, zs - EPS))
    ribs = U([D(CX(x - 0.15, x + 0.15, 0, zs - EPS, R + 0.15, 96), B(x - 1, -R - 1, -R, x + 1, R + 1, zs - EPS))
              for x in np.arange(1.2, L - 0.5, 1.2)])
    arch = arch + ribs
    ms.append(arch)
    # false front at x = 0
    H = R + 4.0
    ff = B(-1.2, -R - 1.0, zs - EPS, 0.4, R + 1.0, H)
    ff = D(ff, B(-2, -5.5, zs, 1, 5.5, 9.0))                           # the big door opening
    ff = D(ff, coursing(-1.2, 0.4, -R - 1.0, R + 1.0, zs, H - 0.8, 0.6))
    wins = [window_x(y0, y0 + 2.6, 4.0, 7.4, -1.2, -1, 2, 2, 0.4) for y0 in (-R + 0.2, R - 2.8)]
    ms.append(wall_with(ff, wins))
    ms.append(rollup_x(-5.5, 5.5, zs, 9.0, -0.4, -1))
    ms.append(B(-0.4 - EPS, -5.5, zs - EPS, 0.4, 5.5, 9.0))
    ms.append(door_x(-7.8, -6.0, zs, zs + 6.8, -1.2, -1))
    ms.append(B(-1.5, -R - 1.3, H - EPS, 0.7, R + 1.3, H + 0.6))         # coping
    ms.append(B(-1.6, -7.0, 10.4, -1.2 + EPS, 7.0, 13.4))                # blank sign band
    # rear end wall with a window
    ms.append(D(B(L - 0.6, -R + 0.5, zs - EPS, L, R - 0.5, R - 1.5), B(L - 1, -1.5, 4.0, L + 1, 1.5, 7.0)))
    ms.append(B(L - 0.2, -1.5, 3.65, L + 0.3, 1.5, 4.0))
    ms.append(B(L - 0.45, -0.1, 4.0, L - 0.25, 0.1, 7.0))
    # tire stacks out front
    for (x, y, n) in ((-5.0, -R - 4.0, 5), (-5.0, -R + 1.0, 4), (-5.0, R - 2.0, 6), (6.0, -R - 4.5, 3), (12.0, -R - 4.5, 5)):
        for k in range(n):
            ms.append(tire_flat(x, y, zs - EPS + k * 1.08, 2.0, 1.1, 1.1, 18))
    # lean-to tire rack along the side
    for x in (16.0, 24.0, 32.0):
        ms.append(B(x - 0.3, -R - 3.6, zs - EPS, x + 0.3, -R - 3.0, 6.0 + EPS))
    ms.append(B(15.6, -R - 3.8, 6.0, 32.4, -R + 2.0, 6.5))                 # its flat roof, into the arch
    for x in np.arange(17.0, 32.0, 2.4):
        for k in range(2):
            ms.append(tire_flat(x, -R - 1.6, zs - EPS + k * 0.98, 1.1, 0.6, 1.0, 14))
    return U([m for m in ms if not m.is_empty()])


# ================================================================== 12. dealer showroom
@solid
def showroom():
    """A 1960s dealer showroom: the glass curtain wall across the front and round the corner (mullions and a
    spandrel band), the folded-plate roof canopy on round columns over the front walk, the service wing at the
    back with three roll-up doors, the parts counter window, block walls with coursing, roof units."""
    L, W, H = 52.0, 24.0, 11.0
    zs = 0.6
    ms = [B(-3.0, -W / 2 - 9.0, 0, L + 3.0, W / 2 + 14.0, zs)]
    body = B(0, -W / 2, zs - EPS, L, W / 2, H)
    body = D(body, B(-1, -W / 2 - 1, zs + 0.4, 30.0, -W / 2 + 0.6, H - 1.4))      # glass front, sunk
    body = D(body, B(-1, -W / 2 + 0.6 - EPS, zs + 0.4, 0.6, W / 2 - 8.0, H - 1.4))  # and round the corner
    h, b = window_x(W / 2 - 6.0, W / 2 - 2.0, 3.0, 6.6, 0.0, -1, 2, 1, 0.4)
    ms += [D(body, h), b]
    for x in np.linspace(0.6, 29.4, 9):                                 # mullions
        ms.append(B(x - 0.2, -W / 2 + 0.2, zs + 0.4 - EPS, x + 0.2, -W / 2 + 0.6 + EPS, H - 1.4 + EPS))
    for y in np.linspace(-W / 2 + 0.6, W / 2 - 8.0, 6):
        ms.append(B(0.2, y - 0.2, zs + 0.4 - EPS, 0.6 + EPS, y + 0.2, H - 1.4 + EPS))
    ms.append(B(0.4, -W / 2 + 0.2, 6.6, 30.0, -W / 2 + 0.6 + EPS, 7.2))          # transom bar
    ms.append(B(0.2, -W / 2 + 0.6, 6.6, 0.6 + EPS, W / 2 - 8.0, 7.2))
    ms.append(B(12.0, -W / 2 + 0.3, zs - EPS, 16.0, -W / 2 + 0.6 + EPS, 6.6))      # the doors' frame
    ms.append(B(13.95, -W / 2 + 0.25, zs, 14.05, -W / 2 + 0.6, 6.6))
    # folded-plate canopy over the front walk, on round columns
    for i in range(6):
        x0, x1 = -1.0 + i * 9.0, 8.0 + i * 9.0
        ms.append(M.hull_points([(x, y, z) for y in (-W / 2 - 7.0, -W / 2 + EPS)
                                 for x, z in ((x0, H - 0.6), (x1, H - 0.6), ((x0 + x1) / 2, H + 1.4), (x0, H + 0.2), (x1, H + 0.2))]))
    for x in np.linspace(3.5, 48.5, 6):
        ms.append(C(x, -W / 2 - 6.2, zs - EPS, H - 0.6 + EPS, 0.45, 20))
        ms.append(C(x, -W / 2 - 6.2, zs - EPS, zs + 0.3, 0.8, 20))
    ms.append(D(B(-0.3, -W / 2, H - EPS, L + 0.3, W / 2 + 0.3, H + 0.9), B(0.4, -W / 2 + 0.7, H, L - 0.4, W / 2 - 0.4, H + 2)))
    # service wing at the back
    sw = B(18.0, W / 2 - EPS, zs - EPS, L, W / 2 + 12.0, 9.0)
    sw = D(sw, coursing(18.0, L, W / 2, W / 2 + 12.0, zs, 8.4, 0.6))
    for x0 in (20.0, 30.0, 40.0):
        sw = D(sw, B(x0, W / 2 + 11.5, zs, x0 + 8.0, W / 2 + 13.0, 7.4))
    ms.append(sw)
    for x0 in (20.0, 30.0, 40.0):
        ms.append(rollup_y(x0, x0 + 8.0, zs, 7.4, W / 2 + 11.5, 1))
    ms.append(D(B(17.8, W / 2, 8.6, L + 0.2, W / 2 + 12.2, 9.4), B(18.4, W / 2, 9.0, L - 0.4, W / 2 + 11.6, 10)))
    ms.append(door_x(W / 2 - 1.6, W / 2 - 0.2, zs, zs + 6.0, 0.0, -1))
    for x in (10.0, 30.0):
        ms.append(B(x, 2.0, H - EPS, x + 6.0, 6.0, H + 2.4))
        ms.append(louvres_x(2.6, 5.4, H + 0.4, H + 2.0, x + 6.0, 1))
    return U([m for m in ms if m is not None])


@solid
def sign_pylon():
    """The dealer's pylon sign: the planter base, the tapered pylon with its fins, the blank two-faced sign
    cabinet (chamfered underneath), the clock disc and the cap."""
    ms = [B(-4.0, -2.6, 0, 4.0, 2.6, 1.4), B(-3.6, -2.2, 1.4 - EPS, 3.6, 2.2, 1.7)]
    ms.append(M.hull_points([(x, y, 1.4) for x in (-1.6, 1.6) for y in (-0.9, 0.9)] +
                            [(x, y, 18.0) for x in (-1.0, 1.0) for y in (-0.7, 0.7)]))
    for x in (-1.4, 1.4):
        ms.append(M.hull_points([(x * f, y, z) for f in (0.9, 1.0) for y in (-0.15, 0.15) for z in (1.4,)] +
                                [(x * f * 0.62, y, 18.0) for f in (0.9, 1.0) for y in (-0.15, 0.15)]))
    ms.append(M.hull_points([(x, y, 18.0 - EPS) for x in (-1.0, 1.0) for y in (-0.7, 0.7)] +
                            [(x, y, z) for x in (-5.0, 5.0) for y in (-1.0, 1.0) for z in (22.0, 26.0)]))
    ms.append(D(M.hull_points([(x, y, z) for x in (-5.3, 5.3) for y in (-1.25, 1.25) for z in (22.3, 26.3)] +
                              [(x, y, 21.6) for x in (-4.6, 4.6) for y in (-0.8, 0.8)]),
                B(-4.7, -2, 22.6, 4.7, 2, 25.7)))
    ms.append(B(-5.0, -1.0, 22.0, 5.0, 1.0, 26.0))
    ms.append(B(-5.5, -1.4, 26.3 - EPS, 5.5, 1.4, 26.8))
    ms.append(C(0, 0, 26.8 - EPS, 27.2, 1.4, 32))
    ms.append(CY(-1.4, -0.5, 0, 16.0, 1.2, 4))                                   # clock diamonds
    ms.append(CY(0.5, 1.4, 0, 16.0, 1.2, 4))
    return U(ms)


# ================================================================== 13. salvage yard crusher and scale house
@solid
def car_crusher():
    """A portable car crusher on its jack pads: the bed frame, the ribbed crush chamber with its lid down, four
    lift cylinders with crossheads, the loading ramps at 45 degrees, the power unit with engine hood, louvres,
    radiator, exhaust stack and fuel and hydraulic tanks, the operator's lever bank, the towing tongue."""
    L, W = 34.0, 12.0
    zb = 2.4
    ms = []
    for x in (2.0, 28.0):
        for o in (-1, 1):
            ms.append(B(x - 1.2, o * (W / 2 + 0.6) - 1.2, 0, x + 1.2, o * (W / 2 + 0.6) + 1.2, 0.5))
            ms.append(B(x - 0.5, o * (W / 2 + 0.6) - 0.5, 0.5 - EPS, x + 0.5, o * (W / 2 + 0.6) + 0.5, zb))
    ms.append(B(-1.0, -W / 2 - 1.2, 1.2, L + 1.0, W / 2 + 1.2, zb + EPS))
    ms.append(B(-1.0, -W / 2 - 1.2, 0, L + 1.0, W / 2 + 1.2, zb))           # bed frame (solid underneath)
    ms.append(B(3.0, -W / 2, zb - EPS, 26.0, W / 2, 7.5))                    # crush chamber
    for x in np.arange(4.0, 25.5, 2.2):
        for o in (-1, 1):
            ms.append(B(x - 0.3, o * W / 2 - (o < 0) * 0.5 - (o > 0) * EPS, zb, x + 0.3, o * W / 2 + (o > 0) * 0.5 + (o < 0) * EPS, 7.5))
    ms.append(B(2.6, -W / 2 - 0.4, 7.5 - EPS, 26.4, W / 2 + 0.4, 9.0))       # the lid
    for x in np.arange(4.0, 25.5, 3.0):
        ms.append(B(x - 0.3, -W / 2 - 0.4, 9.0 - EPS, x + 0.3, W / 2 + 0.4, 9.6))
    for x in (4.2, 24.8):                                                     # lift cylinders and crossheads
        for o in (-1, 1):
            ms.append(C(x, o * (W / 2 + 1.0), zb - EPS, 11.0, 0.8, 24))
            ms.append(C(x, o * (W / 2 + 1.0), 11.0 - EPS, 12.0, 0.45, 16))
        ms.append(B(x - 0.8, -W / 2 - 1.8, 12.0 - EPS, x + 0.8, W / 2 + 1.8, 13.0))
        ms.append(B(x - 0.5, -W / 2 - 0.4, 9.6 - EPS, x + 0.5, W / 2 + 0.4, 12.0))
    for o in (-1, 1):                                                         # loading ramps
        ms.append(ext_x([(o * (W / 2 + 1.2 - 0.1), 0.0), (o * (W / 2 + 1.2 - 0.1), zb), (o * (W / 2 + 1.2 + zb + 1.0), 0.0)], 6.0, 23.0)
                  if o > 0 else ext_x([(o * (W / 2 + 1.2 + zb + 1.0), 0.0), (o * (W / 2 + 1.2 - 0.1), zb), (o * (W / 2 + 1.2 - 0.1), 0.0)], 6.0, 23.0))
    # power unit
    ms.append(B(27.0, -W / 2, zb - EPS, L, W / 2 - 3.0, 8.0))
    ms.append(M.hull_points([(x, y, z) for x in (27.0, L) for y, z in ((-W / 2, 8.0 - EPS), (W / 2 - 3.0, 8.0 - EPS), (-W / 2 + 1.0, 9.0), (W / 2 - 4.0, 9.0))]))
    ms.append(louvres_y(28.0, 33.0, 4.0, 7.2, -W / 2, -1))
    ms.append(louvres_x(-W / 2 + 0.8, W / 2 - 3.8, 3.4, 7.4, L, 1))
    ms.append(C(29.0, -2.0, 9.0 - EPS, 13.0, 0.4, 12))                       # exhaust stack
    ms.append(C(29.0, -2.0, 12.6, 13.0, 0.55, 12))
    ms.append(hcyl_x(27.0, 33.4, W / 2 - 1.5, zb + 1.5, 1.4, zb - EPS))      # fuel tank
    ms.append(B(27.0, W / 2 - 3.0 - EPS, zb - EPS, 33.4, W / 2 - 2.6, zb + 3.0))
    ms.append(B(27.6, W / 2 - 2.9, zb + 3.0 - EPS, 32.6, W / 2, zb + 5.4))   # hydraulic tank
    ms.append(C(31.0, W / 2 - 1.4, zb + 5.4 - EPS, zb + 6.0, 0.4, 12))
    for k in range(4):                                                        # lever bank
        ms.append(bar((28.3, W / 2 - 2.6 + k * 0.6, zb + 5.4 - 0.1), (27.9, W / 2 - 2.6 + k * 0.6, zb + 7.2), 0.25))
    # towing tongue
    ms.append(ext_z([(-0.9, -4.0), (-0.9, 4.0), (-8.0, 0.6), (-8.0, -0.6)], 1.2, zb))
    ms.append(B(-9.0, -1.0, 0.0, -7.0, 1.0, zb))
    return U([m for m in ms if not m.is_empty()])


@solid
def scale_house():
    """The salvage yard's scale house and truck scale: the clapboard shack with its gable roof (eaves
    chamfered underneath), the sliding window facing the scale, the door with its stoop, the stovepipe, and the
    long scale deck with its frame and approach ramps."""
    ms = [B(-2.0, -12.0, 0, 58.0, 5.0, 0.6)]                                  # pad
    ms.append(B(0, -11.0, 0.6 - EPS, 50.0, -4.0, 1.2))                       # scale deck
    for x in np.arange(5.0, 50.0, 5.0):
        ms.append(B(x - 0.1, -11.0, 1.2 - EPS, x + 0.1, -4.0, 1.35))
    for x0, x1 in ((-2.0, 0.0), (50.0, 52.0)):
        ms.append(ext_y([(x0, 0.6 - EPS), (x1, 0.6 - EPS), (x1 if x0 < 0 else x0, 1.2)], -11.0, -4.0))
    # shack
    x0, x1, y0, y1, h = 51.0, 59.0, -3.0, 4.5, 7.0
    body = B(x0, y0, 0.6 - EPS, x1, y1, h)
    for z in np.arange(1.3, h - 0.2, 0.55):                                  # clapboards
        body = D(body, D(B(x0 - 1, y0 - 1, z - 0.05, x1 + 1, y1 + 1, z + 0.05), B(x0 + 0.1, y0 + 0.1, z - 1, x1 - 0.1, y1 - 0.1, z + 1)))
    wins = [window_y(x0 + 1.4, x0 + 5.0, 3.0, 5.6, y0, -1, 2, 1, 0.3), window_x(-1.6, 1.6, 3.0, 5.6, x1, 1, 2, 1, 0.3)]
    ms.append(wall_with(body, wins, [door_y(x0 + 5.6, x0 + 7.2, 0.6, 6.0, y1, 1)]))
    ms.append(B(x0 + 5.0, y1 - EPS, 0.6 - EPS, x0 + 7.8, y1 + 1.2, 1.1))
    ms.append(ext_x([(y0 - 0.8, h - 0.5), (y1 + 0.8, h - 0.5), (y1 + 0.8, h), ((y0 + y1) / 2, h + 4.0), (y0 - 0.8, h)], x0 - 0.8, x1 + 0.8))
    ms.append(ext_x([(y0, h - 0.5 - 0.8), (y1, h - 0.5 - 0.8), (y1 + 0.8, h - 0.5 + EPS), (y0 - 0.8, h - 0.5 + EPS)], x0 - 0.8, x1 + 0.8))
    ms.append(C(x1 - 1.6, y1 - 2.0, h + 1.0, h + 5.2, 0.35, 12))
    return U(ms)


# ================================================================== 14. sawtooth plant rail dock
@solid
def sawtooth_dock():
    """A section of a daylight auto parts plant: brick walls with pilasters and big steel sash windows, the
    sawtooth roof with its north glazing, the raised rail dock along the long wall with three freight doors,
    the dock canopy (chamfered underneath) and bumpers, the end wall's truck door, the stair and the roof
    ventilators."""
    L, W, H, zd = 80.0, 26.0, 22.0, 4.4
    ms = [B(-2.0, -W / 2 - 7.0, 0, L + 2.0, W / 2 + 1.0, 0.6)]
    body = B(0, -W / 2, 0.6 - EPS, L, W / 2, H)
    body = D(body, coursing(0, L, -W / 2, W / 2, 0.6, H - 0.5, 0.7))
    wins = [window_y(x0 + 1.4, x0 + 8.6, 12.0, 19.0, W / 2, 1, 6, 5, 0.5) for x0 in np.arange(0, L, 10.0)]
    wins += [window_y(73.4, 78.6, 13.0, 19.0, -W / 2, -1, 4, 4, 0.5)]
    wins += [window_x(y0, y0 + 6.0, 12.0, 19.0, L, 1, 4, 4, 0.5) for y0 in (-11.0, 5.0)]
    adds = []
    for x in np.arange(0, L + 0.1, 10.0):                                    # pilasters
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            adds.append(B(x - 0.6, y - (o < 0) * 0.5 - (o > 0) * EPS, 0.6 - EPS, x + 0.6, y + (o > 0) * 0.5 + (o < 0) * EPS, H + 0.4))
    for x0 in (11.0, 31.0, 51.0):                                            # freight doors on the dock
        body = D(body, B(x0, -W / 2 - 1, zd, x0 + 8.0, -W / 2 + 0.5, zd + 9.0))
        adds.append(rollup_y(x0, x0 + 8.0, zd, zd + 9.0, -W / 2 + 0.5, -1))
    body = D(body, B(-1, -4.0, 0.6, 0.6, 4.0, 10.0))                          # truck door, end wall
    adds.append(rollup_x(-4.0, 4.0, 0.6, 10.0, 0.6, -1))
    ms.append(wall_with(body, wins, adds))
    # sawtooth roof: five teeth, glazing facing -x
    for i in range(5):
        x0 = i * 16.0
        tooth = ext_y([(x0, H - EPS), (x0 + 16.0, H - EPS), (x0, H + 5.0)], -W / 2, W / 2)
        tooth = D(tooth, B(x0 - 1, -W / 2 + 1.0, H + 0.6, x0 + 0.3, W / 2 - 1.0, H + 4.4))
        ms.append(tooth)
        for y in np.arange(-W / 2 + 1.0, W / 2 - 0.9, 2.0):
            ms.append(B(x0 + 0.05, y - 0.12, H + 0.6 - EPS, x0 + 0.3, y + 0.12, H + 4.4 + EPS))
        ms.append(B(x0 + 0.05, -W / 2 + 1.0, H + 2.4, x0 + 0.3, W / 2 - 1.0, H + 2.6))
        ms.append(B(x0 - 0.3, -W / 2 - 0.2, H + 5.0 - 0.4, x0 + 0.6, W / 2 + 0.2, H + 5.2))
        ms.append(C(x0 + 8.0, 0, H + 2.4 - 0.4, H + 4.6, 0.9, 24))           # roof ventilators
        ms.append(rev([(0, 0), (1.3, 0), (1.3, 0.3), (0.6, 1.0), (0, 1.0)], 24).translate([x0 + 8.0, 0, H + 4.6 - EPS]))
    # rail dock and its canopy
    ms.append(B(-0.5, -W / 2 - 5.0, 0.6 - EPS, L - 8.0, -W / 2 + EPS, zd))
    for x in np.arange(3.0, L - 9.0, 6.0):
        ms.append(B(x - 0.5, -W / 2 - 5.4, 1.4, x + 0.5, -W / 2 - 5.0 + EPS, zd - 0.6))
    ms.append(B(-0.5, -W / 2 - 5.1, zd - 0.25, L - 8.0, -W / 2 - 4.9, zd))
    ms.append(stairs_d(L - 8.0, -W / 2 - 3.0, zd))
    ms.append(M.hull_points([(x, y, z) for x in (-0.5, L - 8.0) for y, z in ((-W / 2 + 0.3, zd + 9.0), (-W / 2 + 0.3, zd + 14.8),
                                                                       (-W / 2 - 4.2, zd + 13.2), (-W / 2 - 4.2, zd + 14.8))]))
    return U(ms)


def stairs_d(x0, yc, zt, w=3.0):
    """Concrete steps down from the dock's end."""
    n = int(zt / 0.6)
    return U([B(x0 - EPS, yc - w / 2, 0.6 - EPS, x0 + (n - k) * 0.7, yc + w / 2, 0.6 + k * (zt - 0.6) / n + (zt - 0.6) / n) for k in range(n)])


# ================================================================== 15. wheels and tires
@solid
def tire_stack():
    """Two stacks of car tires with tread lugs on a shop-floor pad."""
    ms = [B(-3.2, -3.0, 0, 9.0, 3.0, 0.3)]
    for x, n in ((0.0, 6), (5.8, 4)):
        ms += [tire_flat(x, 0, 0.3 - EPS + k * (1.2 - EPS), 2.3, 1.3, 1.2, 22) for k in range(n)]
    return U(ms)


@solid
def truck_tire_stack(n=4):
    """A stack of truck tires with deep tread on a pad."""
    return U([C(0, 0, 0, 0.3, 4.4, 48)] + [tire_flat(0, 0, 0.3 - EPS + k * (1.9 - EPS), 3.6, 2.0, 1.9, 30) for k in range(n)])


@solid
def wheel_pallet():
    """A pallet of six alloy wheels lying face up, their spokes and hubs showing."""
    w, d = 14.0, 10.0
    ms = [pallet(w, d, 1.6).translate([-w / 2, -d / 2, 0])]
    for x in (-4.4, 0.0, 4.4):
        for y in (-2.4, 2.4):
            ms.append(wheel_flat(x, y, 1.6 - EPS, 2.1, 0.9, 5))
    return U(ms)


# ================================================================== 16. crate engines, shop cranes, transmission jacks
@solid
def crate_engine():
    """A dressed V8 crate engine on its wooden skid: the block and pan, the heads with valve covers, the intake
    and carburetor pad, the water pump pulley and balancer, the flywheel housing."""
    ms = [B(-1.6, -3.6, 0, 11.4, 3.6, 0.6)]
    for y in (-3.2, 3.2):
        ms.append(B(-1.6, y - 0.4, 0.6 - EPS, 11.4, y + 0.4, 1.2))
    ms.append(B(0.4, -1.8, 0.6 - EPS, 9.0, 1.8, 2.6))                          # oil pan
    ms.append(v8_block(0.0, 0, 2.6 - EPS, 8.6))
    for o in (-1, 1):                                                        # heads and valve covers on the decks
        n = np.array([o * S2, 0, S2])
        c = np.array([4.6, o * 2.85, 4.65 + 2.6 - 0.05])
        ms.append(place(B(-4.0, -1.2, 0, 4.0, 1.2, 0.9), tuple(c), tuple(n)))
        ms.append(place(B(-3.6, -0.8, 0, 3.6, 0.8, 0.7), tuple(c + n * 0.85), tuple(n)))
    ms.append(M.hull_points([(x, y, z) for x in (1.2, 8.0) for y, z in ((-1.6, 7.0), (1.6, 7.0), (-0.8, 8.4), (0.8, 8.4))]))  # intake
    ms.append(B(3.6, -1.0, 8.4 - EPS, 5.6, 1.0, 9.2))                          # carburetor pad
    ms.append(hcyl_x(-1.2, 0.0 + EPS, 0, 6.0, 0.9, 0.6))                      # water pump pulley
    ms.append(hcyl_x(-1.2, 0.0 + EPS, 0, 3.4, 1.1, 0.6))                      # balancer
    ms.append(hcyl_x(8.6, 10.4, 0, 5.0, 2.6, 0.6))                            # flywheel housing
    return U(ms)


def shop_crane(x0=0.0):
    """A folding shop crane parked: the two leg rails with casters, the mast and its brace, the boom raised at 60
    degrees, the hydraulic ram with its pump handle, the sheave at the boom's end."""
    ms = []
    for y in (-2.6, 2.6):
        ms.append(B(0, y - 0.6, 0, 12.0, y + 0.6, 0.6))
        ms.append(C(11.4, y, 0, 0.8, 0.55, 12))
    ms.append(B(-0.8, -3.2, 0, 1.4, 3.2, 0.8))                                # cross member
    ms.append(B(-0.5, -0.5, 0.8 - EPS, 0.5, 0.5, 9.0))                        # mast
    ms.append(bar((0.4, 0, 1.2), (3.6, 0, 0.3), 0.6))
    ms.append(bar((0.0, 0, 8.6), (0.0 + 6.0 * 0.5, 0, 8.6 + 6.0 * 0.866), 0.7))   # boom at 60 degrees
    ms.append(bar((0.3, 0, 3.0), (1.9, 0, 10.0), 0.55))                       # the ram
    ms.append(bar((0.3, 0, 3.4), (-1.6, 0, 6.6), 0.3))                        # pump handle
    ms.append(C(3.0, 0, 13.4, 14.1, 0.5, 12))
    return U(ms).translate([x0, 0, 0])


def trans_jack(x0=0.0, y0=0.0):
    """A transmission jack: the four-leg base on casters, the telescoping column, the tilting saddle with its
    chain hooks, the foot pump."""
    ms = []
    for a in (45, 135, 225, 315):
        t = math.radians(a)
        ms.append(bar((0, 0, 0.3), (3.0 * math.cos(t), 3.0 * math.sin(t), 0.3), 0.6))
        ms.append(C(3.0 * math.cos(t), 3.0 * math.sin(t), 0, 0.7, 0.45, 12))
    ms.append(C(0, 0, 0, 1.2, 1.2, 24))
    ms.append(C(0, 0, 1.2 - EPS, 5.0, 0.7, 20))
    ms.append(C(0, 0, 5.0 - EPS, 6.6, 0.45, 16))
    ms.append(M.hull_points([(x, y, 6.6 - EPS) for x in (-0.45, 0.45) for y in (-0.45, 0.45)] +
                            [(x, y, z) for x in (-2.0, 2.0) for y in (-1.6, 1.6) for z in (8.0, 8.4)]))
    for x in (-2.0, 2.0):
        ms.append(B(x - 0.2, -1.6, 8.4 - EPS, x + 0.2, 1.6, 9.2))
    ms.append(B(0.6, -0.3, 0.3, 2.4, 0.3, 0.9))
    return U(ms).translate([x0, y0, 0])


@solid
def crane_and_jack():
    """A shop crane and a transmission jack on a patch of shop floor."""
    return U([B(-2.4, -4.0, 0, 20.0, 4.0, 0.3), shop_crane(0.0).translate([0, 0, 0.3 - EPS]),
              trans_jack(16.4, 0.0).translate([0, 0, 0.3 - EPS])])


# ================================================================== 17. lifts and tire machines
@solid
def two_post_lift():
    """A floor-plate two-post lift: the two columns with their carriages and the floor cover plate between,
    the four swing arms folded down with their pads, the power unit on one column, the safety release."""
    G = 30.0
    ms = [B(-1.6, -1.6, 0, G + 1.6, 1.6, 0.4)]                                 # floor plate
    for x in (0.0, G):
        ms.append(B(x - 1.6, -1.6, 0.4 - EPS, x + 1.6, 1.6, 1.0))
        ms.append(B(x - 1.2, -1.0, 1.0 - EPS, x + 1.2, 1.0, 18.0))              # column
        ms.append(D(B(x - 1.2, -1.0, 1.0, x + 1.2, 1.0, 18.0), B(x - 0.3, -2, 2.0, x + 0.3, -0.7, 17.0)))
        ms.append(B(x - 1.45, -1.25, 17.6 - EPS, x + 1.45, 1.25, 18.2))
        o = 1 if x > 0 else -1
        ms.append(B(x - o * 1.2 - (o > 0) * 1.0, -1.1, 1.0 - EPS, x - o * 1.2 + (o < 0) * 1.0, 1.1, 4.0))   # carriage
        for s in (-1, 1):                                                        # swing arms, folded down on the floor
            ms.append(bar((x - o * 2.0, s * 0.6, 0.35), (x - o * 2.0 - o * 7.0, s * 4.4, 0.35), 0.9, 0.7))
            ms.append(C(x - o * 9.0, s * 4.4, 0.0, 1.3, 0.6, 16))
    ms.append(B(G + 1.2 - EPS, -0.9, 6.0, G + 2.4, 0.9, 9.6))                    # power unit
    ms.append(C(G + 1.8, 0, 9.6 - EPS, 10.6, 0.5, 16))
    ms.append(M.hull_points([(G + 1.2, y, z) for y in (-0.9, 0.9) for z in (4.8, 6.0)] + [(G + 2.4, y, 6.0) for y in (-0.9, 0.9)]))
    return U(ms)


@solid
def alignment_rack():
    """A low alignment rack: two runways on their scissor legs (lowered), the turn plates at the front, the slip
    plates at the back, the approach ramps and the cross tube."""
    L = 36.0
    ms = []
    for y in (-5.2, 5.2):
        ms.append(B(0, y - 2.0, 0, L, y + 2.0, 2.2))
        ms.append(ext_y([(-4.0, 0.0), (0.0 + EPS, 0.0), (0.0 + EPS, 2.2)], y - 2.0, y + 2.0))
        ms.append(C(L - 5.0, y, 2.2 - EPS, 2.5, 1.6, 32))                       # turn plate
        ms.append(B(4.0, y - 1.6, 2.2 - EPS, 8.0, y + 1.6, 2.4))                  # slip plate
        for x in np.arange(10.0, L - 8.0, 1.0):
            ms.append(B(x, y - 1.8, 2.2 - EPS, x + 0.3, y + 1.8, 2.35))
        for x in (8.0, 24.0):                                                   # scissor legs on the runway's side
            ms.append(bar((x, y + (2.0 + 0.2) * (1 if y > 0 else -1), 0.4), (x + 6.0, y + (2.0 + 0.2) * (1 if y > 0 else -1), 1.9), 0.4))
            ms.append(bar((x, y + (2.0 + 0.2) * (1 if y > 0 else -1), 1.9), (x + 6.0, y + (2.0 + 0.2) * (1 if y > 0 else -1), 0.4), 0.4))
    ms.append(B(L - 2.0, -5.2, 0, L, 5.2, 1.2))
    ms.append(B(1.0, -5.2, 0, 3.0, 5.2, 1.2))
    return U(ms)


@solid
def tire_machines():
    """A tire changer (cabinet, turntable with its jaws, the mount-demount column and arm, the bead breaker
    paddle at 45 degrees) and a wheel balancer (cabinet, shaft with its cone and wing nut, the hood raised,
    the display) on one base."""
    ms = [B(-1.0, -3.4, 0, 18.0, 3.4, 0.4)]
    ms.append(B(0, -2.6, 0.4 - EPS, 6.0, 2.6, 4.6))                             # changer cabinet
    ms.append(C(3.0, 0, 4.6 - EPS, 5.0, 2.4, 40))
    for a in np.linspace(0, 2 * math.pi, 5)[:-1]:
        ms.append(Bc(3.0 + 1.6 * math.cos(a), 1.6 * math.sin(a), 5.0 - EPS, 0.6, 0.6, 0.5))
    ms.append(B(5.4, -0.6, 4.6 - EPS, 6.6, 0.6, 10.6))                          # column
    ms.append(M.hull_points([(x, y, z) for y in (-0.4, 0.4) for x, z in ((5.4, 8.6), (6.6, 8.6), (3.4, 10.6), (6.6, 10.6), (3.4, 10.0))]))  # arm
    ms.append(B(3.4, -0.25, 10.6 - EPS, 3.9, 0.25, 11.2))                       # mount head
    ms.append(bar((0.0, -2.0, 2.0), (-1.2, -2.0, 3.6), 0.5))
    # balancer
    ms.append(B(10.0, -2.4, 0.4 - EPS, 16.0, 2.4, 5.0))
    ms.append(M.hull_points([(x, y, z) for x in (10.0, 16.0) for y, z in ((-2.4, 5.0), (2.4, 5.0), (1.0, 6.2), (2.4, 6.2))]))  # display ledge
    ms.append(CX(8.6, 10.0 + EPS, 0, 3.6, 0.35, 16))                            # shaft
    ms.append(rev_x([(0, 0), (0.9, 0), (0.4, 0.9), (0, 0.9)], 8.0, 0, 3.6))
    ms.append(M.hull_points([(x, y, z) for x in (9.6, 10.4) for y, z in ((-2.2, 5.0), (2.2, 5.0), (-2.2, 5.6), (2.2, 5.6))] +
                            [(x, y, 8.4) for x in (8.6, 9.2) for y in (-2.2, 2.2)]))   # the raised hood
    return U(ms)


# ================================================================== 18. returnable racks and bins
@solid
def returnable_rack():
    """An empty stackable steel parts rack: the deck with fork pockets, four corner posts with stacking cones, the
    expanded-metal sides (windows in a grid) and the open front with a hinged drop gate down."""
    L, W, H = 16.0, 12.0, 10.0
    ms = [B(0, 0, 0, L, W, 0.8)]
    for x in (2.0, L - 5.0):
        ms[0] = D(ms[0], B(x, -1, 0.15, x + 3.0, W + 1, 0.6) - B(x - 1, 1.0, -1, x + 4, W - 1.0, 2))
    for (x, y) in ((0, 0), (L - 1.0, 0), (0, W - 1.0), (L - 1.0, W - 1.0)):
        ms.append(B(x, y, 0.8 - EPS, x + 1.0, y + 1.0, H))
        ms.append(C(x + 0.5, y + 0.5, H - EPS, H + 0.6, 0.35, 12, 0.2))
    for y0, y1 in ((0.0, 0.5), (W - 0.5, W)):
        side = B(1.0 - EPS, y0, 0.8 - EPS, L - 1.0 + EPS, y1, H - 0.6)
        holes = [B(x, y0 - 1, z, x + 1.4, y1 + 1, z + 1.4) for x in np.arange(1.6, L - 2.6, 1.9) for z in np.arange(1.4, H - 2.0, 1.9)]
        ms.append(D(side, *holes))
    back = B(L - 0.5, 1.0 - EPS, 0.8 - EPS, L, W - 1.0 + EPS, H - 0.6)
    ms.append(D(back, *[B(L - 1, y, z, L + 1, y + 1.4, z + 1.4) for y in np.arange(1.6, W - 2.6, 1.9) for z in np.arange(1.4, H - 2.0, 1.9)]))
    for y0, y1 in ((0, 0.5), (W - 0.5, W)):
        ms.append(B(0, y0, H - 0.6, L, y1, H))
    ms.append(B(L - 0.5, 0, H - 0.6, L, W, H))
    ms.append(B(-3.0, 1.0, 0, 0.0 + EPS, W - 1.0, 0.4))                         # the drop gate, down
    return U(ms)


@solid
def bulk_bin():
    """A collapsible plastic bulk bin: the pallet base with its feet, the ribbed walls with the drop-door,
    the lid with its corner locators."""
    w, d, h = 12.0, 10.0, 8.0
    ms = [B(0.6, 0.6, 0, w - 0.6, d - 0.6, 0.4)]
    for x in (0.0, w / 2 - 1.0, w - 2.0):
        for y in (0.0, d / 2 - 1.0, d - 2.0):
            ms.append(B(x, y, 0, x + 2.0, y + 2.0, 1.2))
    ms.append(B(0, 0, 1.2 - EPS, w, d, 1.8))
    ms.append(B(0.2, 0.2, 1.8 - EPS, w - 0.2, d - 0.2, h))
    for x in np.arange(1.0, w - 0.5, 1.4):
        for y, o in ((0.2, -1), (d - 0.2, 1)):
            ms.append(B(x - 0.2, y - (o < 0) * 0.3 - (o > 0) * EPS, 1.8, x + 0.2, y + (o > 0) * 0.3 + (o < 0) * EPS, h - 0.6))
    ms.append(B(3.0, -0.25, 2.4, w - 3.0, 0.2 + EPS, 5.6))                       # drop door
    ms.append(B(-0.1, -0.1, h - EPS, w + 0.1, d + 0.1, h + 0.6))                 # lid
    for x in (0.6, w - 1.6):
        for y in (0.6, d - 1.6):
            ms.append(B(x, y, h + 0.6 - EPS, x + 1.0, y + 1.0, h + 0.9))
    return U(ms)


# ================================================================== 19. shop equipment
def tool_chest(x0=0.0):
    """A roll-cab tool chest with its top box: the plinth with casters, the drawers in banks with pulls, the
    side handle, the top box's lid."""
    w, d = 8.0, 3.6
    ms = [B(0.0, 0.0, 0, w, d, 0.5)]
    ms.append(B(0, 0, 0.5 - EPS, w, d, 6.0))
    ms.append(B(0.3, 0.3, 6.0 - EPS, w - 0.3, d - 0.1, 6.3))
    ms.append(B(0.4, 0.4, 6.3 - EPS, w - 0.4, d - 0.2, 9.4))
    ms.append(B(0.3, 0.3, 9.4 - EPS, w - 0.3, d - 0.1, 9.9))
    for z0, z1 in ((0.7, 2.0), (2.1, 3.0), (3.1, 3.8), (3.9, 4.5), (4.6, 5.2), (5.3, 5.85),
                   (6.5, 7.4), (7.5, 8.2), (8.3, 9.2)):
        x0_, x1_, yf = (0.25, w - 0.25, 0.0) if z0 < 6 else (0.6, w - 0.6, 0.4)
        ms.append(B(x0_, yf - 0.12, z0, x1_, yf + EPS, z1))
        ms.append(B((x0_ + x1_) / 2 - 1.2, yf - 0.3, z1 - 0.35, (x0_ + x1_) / 2 + 1.2, yf - 0.12 + EPS, z1 - 0.15))
    ms.append(bar((w + 0.6, d / 2, 4.65), (w + 0.6, d / 2, 5.55), 0.3))
    ms.append(B(w - EPS, d / 2 - 0.2, 4.5, w + 0.75, d / 2 + 0.2, 4.7))
    ms.append(B(w - EPS, d / 2 - 0.2, 5.5, w + 0.75, d / 2 + 0.2, 5.7))
    return U(ms).translate([x0, 0, 0])


@solid
def tool_chests():
    """Two roll-cab tool chests on a patch of shop floor."""
    return U([B(-0.6, -0.8, 0, 19.6, 4.4, 0.3)] + [tool_chest(x).translate([0, 0, 0.3 - EPS]) for x in (0.0, 10.0)])


@solid
def compressor():
    """An upright shop air compressor: the vertical tank on its feet, the pump and motor on the top platform with
    the belt guard, the pressure switch and gauge, the drain valve, the hose reel on the side."""
    R = 2.6
    ms = [B(-3.6, -3.6, 0, 3.6, 3.6, 0.3)]                                         # its pad
    for a in (0, 120, 240):
        t = math.radians(a)
        ms.append(Bc(R * 0.8 * math.cos(t), R * 0.8 * math.sin(t), 0, 1.4, 1.4, 0.6))
    ms.append(C(0, 0, 0.4, 1.2, R * 0.85, 40))
    ms.append(tank_z(0, 0, 1.2 - EPS, 13.0, R, 0.35))
    ms.append(B(-R - 0.2, -R - 0.2, 13.0 - 0.3, R + 0.2, R + 0.2, 13.4))
    ms.append(B(-2.2, -1.2, 13.4 - EPS, 0.4, 1.2, 15.6))                           # pump
    for x in (-1.8, -1.0, -0.2):
        ms.append(B(x - 0.3, -1.4, 13.6, x + 0.3, 1.4, 15.3))
    ms.append(hcyl_x(0.6, 2.6, 0, 14.6, 1.0, 13.4 - EPS))                         # motor
    ms.append(B(-2.4, 1.2 - EPS, 13.4 - EPS, 2.6, 1.8, 16.0))                     # belt guard
    ms.append(B(1.0, -R - 0.6, 11.0, 2.0, -R + 0.6, 12.2))                        # pressure switch
    ms.append(CY(-R - 0.3, -R + 0.2, 0, 10.0, 0.5, 16))
    return U(ms)


@solid
def parts_washer():
    """A solvent parts washer: the drum, the tub with its lid open at 60 degrees on the hinge, the fusible-link
    arm, the brush and spigot in the tub."""
    ms = [B(-3.8, -3.0, 0, 3.8, 3.0, 0.3), drum(0, 0, 0.3 - EPS, 2.2, 6.3)]
    ms.append(B(-3.4, -2.6, 6.6 - EPS, 3.4, 2.6, 8.4))
    ms.append(D(B(-3.4, -2.6, 6.6, 3.4, 2.6, 8.4), B(-3.0, -2.2, 7.4, 3.0, 2.2, 9)))
    ms.append(B(-3.4, 2.2, 8.4 - EPS, 3.4, 2.6, 8.8))                              # hinge rail
    ms.append(M.hull_points([(x, y, z) for x in (-3.4, 3.4) for y, z in ((2.2, 8.8 - EPS), (2.6, 8.8 - EPS), (5.0, 13.0), (5.4, 13.0))]))
    ms.append(bar((2.6, 0.0, 8.4), (2.6, 2.4, 11.0), 0.3))
    ms.append(C(-1.5, 0, 7.4 - EPS, 9.6, 0.25, 8))
    return U(ms)


@solid
def oil_drums():
    """Two oil drums on a steel dolly, one with a hand pump, the drip pan between."""
    ms = [B(-5.6, -2.8, 0, 5.6, 2.8, 0.5)]
    for x in (-3.0, 3.0):
        ms.append(C(x, 0, 0.5 - EPS, 0.9, 2.7, 40) - C(x, 0, 0.7, 1.2, 2.5, 40))
        ms.append(drum(x, 0, 0.7, 2.4, 7.6))
    ms.append(C(3.0, 0.8, 8.3 - EPS, 10.6, 0.3, 12))
    ms.append(C(3.0, 0.8, 9.6, 10.0, 0.5, 12))
    ms.append(bar((3.0, 0.8, 10.6), (4.4, 0.8, 11.4), 0.3))
    ms.append(bar((3.0, 0.8, 10.2), (1.8, 0.8, 10.2), 0.3))
    return U(ms)


# ================================================================== 20. brake rotors, drums and springs
@solid
def rotor_pallet():
    """A pallet of brake rotors in four stacks of six, with a tier sheet and bands."""
    w, d = 12.0, 12.0
    ms = [pallet(w, d, 1.6).translate([-w / 2, -d / 2, 0])]
    for x in (-3.0, 3.0):
        for y in (-3.0, 3.0):
            for k in range(6):
                z = 1.6 - EPS + k * (0.9 - EPS)
                ms.append(D(C(x, y, z, z + 0.6, 2.6, 48), C(x, y, z - 1, z + 2, 0.9, 24)))         # the disc
                ms.append(D(C(x, y, z + 0.6 - EPS, z + 0.9, 1.6, 32), C(x, y, z - 1, z + 2, 0.9, 24)))  # its hat
    return U(ms)


@solid
def drum_pallet():
    """A pallet of truck brake drums, two tiers of four, open side up, with their hub flanges and cooling fins."""
    w, d = 14.0, 14.0
    ms = [pallet(w, d, 1.6).translate([-w / 2, -d / 2, 0])]
    for x in (-3.4, 3.4):
        for y in (-3.4, 3.4):
            for k in range(2):
                z = 1.6 - EPS + k * (3.4 - EPS)
                dr = D(C(x, y, z, z + 3.4, 3.2, 56), C(x, y, z + 0.8, z + 4, 2.6, 56), C(x, y, z - 1, z + 4, 1.0, 24))
                ms.append(dr)
                for zz in (z + 0.5, z + 1.1, z + 1.7):
                    ms.append(D(C(x, y, zz, zz + 0.25, 3.35, 56), C(x, y, zz - 1, zz + 1, 3.0, 56)))
    return U(ms)


@solid
def spring_pallet():
    """Truck leaf springs lying on their sides on a pallet: each pack of graduated leaves (the arc in plan), the
    eyes, the centre bolt and the rebound clips."""
    w, d = 26.0, 10.0
    ms = [pallet(w, d, 1.6).translate([-w / 2, -d / 2, 0])]
    for j, y0 in enumerate((-3.0, 0.8, 4.6)):
        for i in range(5):
            Lh = 12.0 - i * 2.0
            th = 0.35
            pts_o, pts_i = [], []
            for k in range(25):
                u = -Lh + 2 * Lh * k / 24
                v = y0 - 1.6 * (u / 12.0) ** 2 + 1.6 + i * th * 0.95
                pts_o.append((u, v + th))
                pts_i.append((u, v))
            ms.append(ext_z(pts_i + pts_o[::-1], 1.6 - EPS, 3.4))
        for s in (-1, 1):
            ms.append(C(s * 12.4, y0 + 0.0 + 0.0, 1.6 - EPS, 3.4, 0.8, 16) - C(s * 12.4, y0, 1.0, 4.0, 0.4, 12))
        ms.append(C(0, y0 + 2.1, 3.4 - EPS, 3.7, 0.4, 6))
        for u in (-6.0, 6.0):
            ms.append(B(u - 0.3, y0 + 1.2, 1.6 - EPS, u + 0.3, y0 + 3.2, 3.6))
    return U(ms)


MOD = "Transition / Modern (1950s-present)"
ENTRIES = [
    entry("engineblocks", "L", "Engine Block Racks Load", 1,
          "Four returnable steel racks of bare V8 engine blocks for a 50 ft flatcar, six blocks a rack: each block with its "
          "pan rail, the two banks with their decks and bores, the lifter valley, freeze plugs, timing face and bellhousing "
          "flange. The racks have windowed sides, corner posts with stacking cups and fork pockets.",
          [_p("Block-rack", block_rack, "Sunflower Yellow", 4), _p("Engine-block-set", block_set, "Iron Gray Metallic", 4)],
          "21.99", "HO Scale V8 Engine Blocks in Steel Racks | Auto Parts Flatcar Load 24 Blocks | Printed | 1:87",
          ["engine blocks", "v8 engine", "auto parts", "automotive", "parts racks", "foundry", "engine plant",
           "industrial", "ho scale load"],
          _x("HO Scale V8 Engine Blocks in Steel Racks Auto Parts Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Yellow, Iron Gray"), scene=scene_engineblocks),
    entry("transmissions", "L", "Transmission Pallets Load", 1,
          "Eight pallets of automatic transmissions for a 50 ft flatcar, four to a pallet standing on their bellhousings: "
          "the ribbed bells with their bolt bosses, the cases with their bands, the extension housings, the pans and bolts, "
          "the cooler fittings and shift levers. Pallet wood below, cast aluminium above, one colour change.",
          [_p("Transmission-pallet", trans_pallet, "Caramel", 8, (2.0, "Silver"))],
          "19.99", "HO Scale Automatic Transmissions on Pallets | Auto Parts Flatcar Load 32 Units | Printed | 1:87",
          ["transmissions", "auto parts", "automotive", "gearbox", "pallet load", "auto plant", "drivetrain",
           "industrial", "ho scale load"],
          _x("HO Scale Automatic Transmissions on Pallets Auto Parts Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Wood, Silver"), scene=scene_transmissions),
    entry("axles", "L", "Truck Axle Housings Load", 1,
          "Five layers of heavy truck rear axle housings for a 50 ft flatcar, four to a layer on notched timbers: the banjo "
          "center with its bolted cover, the pinion snout and yoke flange, the tubes with their spring seats and U-bolt "
          "bosses, the brake flanges and spindles.",
          [_p("Axle-layer", axle_layer, "Cocoa Brown", 5, (1.6, "Black"))],
          "19.99", "HO Scale Truck Rear Axle Housings Load | Auto Parts Drivetrain Flatcar Load | Printed | 1:87",
          ["truck axles", "axle housing", "auto parts", "automotive", "drivetrain", "truck plant", "parts load",
           "industrial", "ho scale load"],
          _x("HO Scale Truck Rear Axle Housings Auto Parts Drivetrain Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Brown, Black"), scene=scene_axles),
    entry("framerails", "L", "Truck Frame Rails Load", 1,
          "Two banded bundles of heavy truck frame rails for a 60 ft flatcar, eight C-channel rails a bundle in two layers: "
          "the punched webs, the flanges with their crossmember brackets and bolt heads, wood spacers and steel bands, on "
          "blocking.",
          [_p("Rail-bundle", rail_bundle, "Black", 2), _p("Blocking", blocking_y, "Cocoa Brown", 4)],
          "18.99", "HO Scale Truck Frame Rails Bundles | Auto Plant Steel Flatcar Load | Printed | 1:87",
          ["frame rails", "truck frame", "c channel", "auto parts", "automotive", "steel load", "truck plant",
           "industrial", "ho scale load"],
          _x("HO Scale Truck Frame Rails Bundles Auto Plant Steel Flatcar Load 1:87", "a 60 ft flatcar", MOD,
             "Black, Brown"), scene=scene_framerails),
    entry("stampdies", "L", "Stamping Dies Load", 1,
          "Three closed draw dies for a 50 ft flatcar, on their way to the press shop: the ribbed cast lower shoe with lifting "
          "lugs and nameplate, four guide posts and bushings, the parallels, the die steels with a crowned draw line, the "
          "cast upper shoe chamfered underneath with its ribbed pockets. Blue below, yellow above, one colour change.",
          [_p("Stamping-die", stamping_die, "Marine Blue", 3, (9.0, "Sunflower Yellow")), _p("Blocking", blocking_y, "Cocoa Brown", 6)],
          "22.99", "HO Scale Stamping Dies Load | Auto Body Press Shop Tooling Flatcar Load | Printed in Color | 1:87",
          ["stamping die", "press shop", "auto body", "automotive", "tooling", "die set", "heavy load", "industrial",
           "ho scale load"],
          _x("HO Scale Stamping Dies Auto Body Press Shop Tooling Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Blue, Yellow, Brown"), scene=scene_stampdies),
    entry("crankshafts", "L", "Crankshafts in Cradles Load", 1,
          "Three big diesel crankshafts in their shipping cradles for a 50 ft flatcar: eight throws with cheeks and "
          "counterweights at 90 degree steps, the main journals and crank pins, the snout and timing gear, the bolted "
          "flywheel flange, on oak sleds with a deck.",
          [_p("Crankshaft-cradle", crank_cradle, "Cocoa Brown", 3, (1.6, "Silver"))],
          "19.99", "HO Scale Diesel Crankshafts in Cradles | Engine Parts Flatcar Load | Printed | 1:87",
          ["crankshaft", "diesel engine", "engine parts", "automotive", "forge", "machine shop", "parts load",
           "industrial", "ho scale load"],
          _x("HO Scale Diesel Crankshafts in Cradles Engine Parts Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Brown, Silver"), scene=scene_crankshafts),
    entry("tirepress", "L", "Tire Curing Press Load", 1,
          "A twin-cavity tire curing press for a 50 ft flatcar: the base frame, two dome housings with the bladder caps and "
          "bolt rings, the cam side frames with their slots, three hydraulic cylinders on the front, the steam and "
          "condensate headers with valves and the operator panel with its buttons and nameplate.",
          [_p("Tire-press", tire_press, "Mistletoe Green", 1), _p("Blocking", blocking_y, "Cocoa Brown", 2)],
          "21.99", "HO Scale Tire Curing Press | Tire Plant Machinery Flatcar Load | Printed | 1:87",
          ["tire press", "tire plant", "rubber plant", "automotive", "machinery load", "factory", "heavy load",
           "industrial", "ho scale load"],
          _x("HO Scale Tire Curing Press Tire Plant Machinery Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Green, Brown"), scene=scene_tirepress),
    entry("doorracks", "L", "Stamped Door Panel Racks Load", 1,
          "Eight steel racks of stamped car door inners for a 50 ft flatcar, twelve to a rack on edge in the comb dunnage: "
          "each panel with its window frame, belt reinforcement, speaker and handle pockets and hinge pads. Yellow racks, "
          "gray e-coat panels, one colour change.",
          [_p("Door-rack", door_rack, "Sunflower Yellow", 8, (1.6, "Gray"))],
          "19.99", "HO Scale Stamped Car Door Panels in Racks | Auto Parts Flatcar Load | Printed in Color | 1:87",
          ["door panels", "auto body", "stampings", "automotive", "parts racks", "auto plant", "press shop",
           "industrial", "ho scale load"],
          _x("HO Scale Stamped Car Door Panels in Racks Auto Parts Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Yellow, Gray"), scene=scene_doorracks),
    entry("carwash", "S", "Tunnel Car Wash", 1,
          "A drive-through tunnel car wash: the block building on its slab, the tunnel with its 45 degree ceiling and the "
          "conveyor track, four brush towers and the drying blowers inside, the raised entrance facade with a blank sign "
          "panel, clerestory windows, the equipment room, rooftop units; and a vacuum and pay island with three canisters "
          "and the kiosk.",
          [_p("Car-wash", car_wash, "White", 1), _p("Vacuum-island", vacuum_island, "Sunflower Yellow", 1)],
          "26.99", "HO Scale Tunnel Car Wash Building with Vacuum Island | Roadside Scenery | Printed | 1:87",
          ["car wash", "roadside", "town scenery", "automotive", "modern", "business", "ho scenery", "main street",
           "building"],
          _x("HO Scale Tunnel Car Wash Building with Vacuum Island Roadside Scenery 1:87", "scenery (about 68 x 36 mm)",
             "Modern (1970s-present)", "White, Yellow")),
    entry("servicegarage", "S", "Two-Bay Service Garage", 1,
          "A 1950s two-bay service garage in brick: the office with its corner storefront, two bays with roll-up doors "
          "between pilasters, the stepped false front with coping and a blank sign band, side and back windows, the back "
          "door, the chimney, vent stacks, downspouts and the air post on the apron.",
          [_p("Service-garage", service_garage, "Red", 1)],
          "24.99", "HO Scale Two Bay Service Garage Brick Building | Town Scenery | Printed | 1:87",
          ["service garage", "auto repair", "gas station", "brick building", "town scenery", "automotive",
           "ho scenery", "main street", "building"],
          _x("HO Scale Two Bay Service Garage Brick Building Town Scenery 1:87", "scenery (about 51 x 34 mm)",
             "Steam / Transition (1940s-1970s)", "Brick Red")),
    entry("tireshop", "S", "Quonset Tire Shop", 1,
          "A Quonset hut tire shop: the corrugated arch on its slab, the block false front with a big roll-up door, the man "
          "door, windows and a blank sign band, the rear end wall and window, a lean-to tire rack along the side and the "
          "stacks of used tires out front.",
          [_p("Quonset-tire-shop", quonset_tire_shop, "Silver", 1)],
          "22.99", "HO Scale Quonset Hut Tire Shop with Tire Stacks | Town Scenery | Printed | 1:87",
          ["quonset hut", "tire shop", "auto repair", "town scenery", "automotive", "ho scenery", "steel building",
           "roadside", "building"],
          _x("HO Scale Quonset Hut Tire Shop with Tire Stacks Town Scenery 1:87", "scenery (about 50 x 33 mm)",
             "Transition / Modern (1946-present)", "Silver")),
    entry("showroom", "S", "Dealer Showroom", 1,
          "A 1960s dealer showroom: the glass curtain wall across the front and round the corner with its mullions and "
          "transom, the folded-plate canopy on round columns, the service wing with three roll-up doors, block walls, roof "
          "units; and the pylon sign with its fins, blank sign cabinet, clock disc and planter base. No brand marks.",
          [_p("Showroom", showroom, "White", 1), _p("Sign-pylon", sign_pylon, "Red", 1)],
          "27.99", "HO Scale 1960s Car Dealer Showroom with Pylon Sign | Town Scenery | Printed | 1:87",
          ["car dealer", "showroom", "mid century", "town scenery", "automotive", "ho scenery", "main street",
           "pylon sign", "building"],
          _x("HO Scale 1960s Car Dealer Showroom with Pylon Sign Town Scenery 1:87", "scenery (about 58 x 47 mm)",
             MOD, "White, Red")),
    entry("salvageyard", "S", "Salvage Yard Crusher and Scale", 1,
          "The working end of a salvage yard: a portable car crusher on its jack pads (ribbed chamber with the lid down, "
          "four lift cylinders and crossheads, loading ramps, the power unit with hood, louvres, exhaust stack, tanks and "
          "levers, the towing tongue) and the scale house on its truck scale.",
          [_p("Car-crusher", car_crusher, "Pumpkin Orange", 1), _p("Scale-house", scale_house, "Light Gray", 1)],
          "24.99", "HO Scale Salvage Yard Car Crusher and Scale House | Junkyard Scenery | Printed | 1:87",
          ["junkyard", "salvage yard", "car crusher", "scrap yard", "scale house", "automotive", "ho scenery",
           "industrial", "recycling"],
          _x("HO Scale Salvage Yard Car Crusher and Scale House Junkyard Scenery 1:87", "scenery (crusher 44 mm, scale 61 mm)",
             MOD, "Orange, Gray")),
    entry("plantdock", "S", "Sawtooth Auto Plant Rail Dock", 1,
          "A section of a daylight auto parts plant: brick walls with pilasters and big steel sash windows, the sawtooth "
          "roof with its north glazing and ventilators, the raised rail dock with three freight doors, bumpers and the "
          "canopy, the end wall's truck door and the dock steps. Spot boxcars along the dock.",
          [_p("Plant-dock", sawtooth_dock, "Red", 1)],
          "34.99", "HO Scale Sawtooth Roof Auto Plant with Rail Dock | Industry Building | Printed | 1:87",
          ["auto plant", "sawtooth roof", "rail dock", "factory", "industry", "automotive", "ho scenery",
           "brick building", "rail served"],
          _x("HO Scale Sawtooth Roof Auto Plant with Rail Dock Industry Building 1:87", "scenery (about 84 x 34 mm)",
             "Steam / Transition (1920s-1970s)", "Brick Red", ship=7.5, pack=1.75)),
    entry("wheelstires", "D", "Wheels and Tires Pack", 2,
          "Tire stacks and wheel pallets: four stacks of car tires (two to a floor pad), two stacks of truck tires with deep tread, and two "
          "pallets of alloy wheels lying face up.",
          [_p("Tire-stacks", tire_stack, "Black", 2), _p("Truck-tire-stack", truck_tire_stack, "Black", 2),
           _p("Wheel-pallet", wheel_pallet, "Caramel", 2, (1.6, "Silver"))],
          "11.99", "HO Scale Tire Stacks and Wheel Pallets 8 pc | Garage and Tire Shop Details | Printed | 1:87",
          ["tires", "tire stacks", "wheels", "garage", "tire shop", "automotive", "ho details", "junkyard",
           "auto parts"],
          _x("HO Scale Tire Stacks and Wheel Pallets 8 pc Garage Tire Shop Details 1:87", "detail parts", MOD,
             "Black, Wood, Silver")),
    entry("shopcranes", "D", "Crate Engines and Shop Cranes Pack", 2,
          "Two dressed V8 crate engines on skids (heads, valve covers, intake, manifolds, pulleys, flywheel housing), two "
          "folding shop cranes with their rams and pump handles, two transmission jacks with tilting saddles.",
          [_p("Crate-engine", crate_engine, "Cobalt Blue", 2, (1.2, "Iron Gray Metallic")),
           _p("Crane-and-jack", crane_and_jack, "Red", 2)],
          "12.99", "HO Scale Crate Engines, Shop Cranes and Transmission Jacks 6 pc | Garage Details | 1:87",
          ["crate engine", "engine hoist", "shop crane", "garage", "auto repair", "automotive", "ho details",
           "machine shop", "v8 engine"],
          _x("HO Scale Crate Engines Shop Cranes Transmission Jacks 6 pc Garage Details 1:87", "detail parts", MOD,
             "Blue, Gray, Red")),
    entry("lifts", "D", "Garage Lifts and Tire Machines Pack", 2,
          "Two floor-plate two-post lifts with their carriages, folded swing arms and power units, a low alignment rack "
          "with turn and slip plates and approach ramps, and a tire changer with a wheel balancer on one base.",
          [_p("Two-post-lift", two_post_lift, "Cobalt Blue", 2), _p("Alignment-rack", alignment_rack, "Iron Gray Metallic", 1),
           _p("Tire-machines", tire_machines, "Red", 1)],
          "12.99", "HO Scale Two Post Lifts, Alignment Rack and Tire Machines 4 pc | Garage Details | 1:87",
          ["car lift", "garage", "auto repair", "alignment", "tire changer", "automotive", "ho details",
           "service station", "shop equipment"],
          _x("HO Scale Two Post Lifts Alignment Rack Tire Machines 4 pc Garage Details 1:87", "detail parts", MOD,
             "Blue, Gray, Red")),
    entry("partsracks", "D", "Returnable Racks and Bulk Bins Pack", 2,
          "Two empty stackable steel parts racks with expanded-metal sides, stacking cones and drop gates, and two "
          "collapsible plastic bulk bins with ribbed walls, drop doors and lids. For auto plant docks and parts yards.",
          [_p("Returnable-rack", returnable_rack, "Sunflower Yellow", 2), _p("Bulk-bin", bulk_bin, "Gray", 2)],
          "10.99", "HO Scale Returnable Steel Parts Racks and Bulk Bins 4 pc | Plant Dock Details | 1:87",
          ["parts racks", "bulk bins", "auto plant", "loading dock", "warehouse", "automotive", "ho details",
           "industrial", "factory"],
          _x("HO Scale Returnable Steel Parts Racks and Bulk Bins 4 pc Plant Dock Details 1:87", "detail parts", MOD,
             "Yellow, Gray")),
    entry("shopgear", "D", "Garage Shop Equipment Pack", 2,
          "Garage shop gear: two roll-cab tool chests with top boxes and drawer pulls, an upright air compressor with its "
          "pump, motor and belt guard, a solvent parts washer with the lid open, and two oil drums on a dolly with a hand "
          "pump.",
          [_p("Tool-chests", tool_chests, "Red", 1), _p("Air-compressor", compressor, "Light Gray", 1),
           _p("Parts-washer", parts_washer, "Red", 1), _p("Oil-drums", oil_drums, "Mistletoe Green", 1)],
          "11.99", "HO Scale Garage Shop Equipment 6 pc | Tool Chests Compressor Parts Washer Drums | 1:87",
          ["tool chest", "compressor", "garage", "auto repair", "shop equipment", "automotive", "ho details",
           "oil drums", "service station"],
          _x("HO Scale Garage Shop Equipment 6 pc Tool Chests Compressor Parts Washer 1:87", "detail parts", MOD,
             "Red, Gray, Green")),
    entry("brakeparts", "D", "Brake and Spring Pallets Pack", 2,
          "Pallets of heavy parts for a dock or a warehouse: brake rotors in four stacks, truck brake drums in two tiers with "
          "their cooling fins, and truck leaf springs lying on their sides with eyes, centre bolts and rebound clips.",
          [_p("Rotor-pallet", rotor_pallet, "Caramel", 2, (1.6, "Iron Gray Metallic")),
           _p("Drum-pallet", drum_pallet, "Caramel", 1, (1.6, "Iron Gray Metallic")),
           _p("Spring-pallet", spring_pallet, "Caramel", 1, (1.6, "Black"))],
          "11.99", "HO Scale Brake Rotor, Drum and Leaf Spring Pallets 4 pc | Auto Parts Details | 1:87",
          ["brake rotors", "brake drums", "leaf springs", "auto parts", "pallets", "automotive", "ho details",
           "warehouse", "loading dock"],
          _x("HO Scale Brake Rotor Drum and Leaf Spring Pallets 4 pc Auto Parts Details 1:87", "detail parts", MOD,
             "Wood, Iron Gray, Black")),
]
