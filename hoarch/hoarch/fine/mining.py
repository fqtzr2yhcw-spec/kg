"""Mining, fine-detail series (LOADS_FINE.md): 20 designs for the 0.2 mm nozzle, apart from the mining loads
already made (haul-truck tires, mine cars, jaw crusher, excavator buckets, conveyor, TBM cutterhead). No whole
vehicles: parts loads, mine-site scenery and details. Generic equipment, no maker's names.
"""
import math

import numpy as np
from manifold3d import Manifold as M

from .kit import (keel_cs, B, Bc, C, CX, CY, D, EPS, U, bar, bolts_line, bolts_ring, crate, door_x, door_y, ext_x, ext_y,
                  ft, grating, handrail, hcyl_x, hcyl_y, hexz, inch, ladder, louvres_x, louvres_y, pallet, placard_y,
                  rev, ring_z, rivet_row, stairs, tank_x, timber, timber_y, wheel_flat)
from .base import _p, car, entry, piece as solid, put


def blocking(L, W, n=2, s=1.6, axis="y"):
    """n blocking timbers under a piece L long (x) and W wide (y): timbers across (axis y) at the ends."""
    if axis == "y":
        return U([timber_y(-W / 2, W / 2, x, 0, s, s) for x in np.linspace(-L / 2 + 3.0, L / 2 - 3.0, n)])
    return U([timber(-L / 2, L / 2, y, 0, s, s) for y in np.linspace(-W / 2 + 2.0, W / 2 - 2.0, n)])


# ================================================================== 1. haul truck body in sections
def _ribbed_panel(L, W, t, ribs, rib_h=1.0, rib_w=0.7, liner=True, along="x"):
    """A body panel lying flat, outside face up: the plate with its box ribs, the liner bolt rows."""
    ms = [B(0, 0, 0, L, W, t)]
    if along == "x":
        for x in np.linspace(2.0, L - 2.0, ribs):
            ms.append(B(x - rib_w / 2, 0.6, t - EPS, x + rib_w / 2, W - 0.6, t + rib_h))
        ms.append(B(0.4, 0.6, t - EPS, L - 0.4, 1.6, t + rib_h))
        ms.append(B(0.4, W - 1.6, t - EPS, L - 0.4, W - 0.6, t + rib_h))
        if liner:
            for y in np.linspace(3.0, W - 3.0, 3):
                ms.append(bolts_line((1.4, y), (L - 1.4, y), max(2, int(L / 2.8)), t, 0.26, 0.2))
    return U(ms)


@solid
def body_floor():
    """The dump body's floor and front, lying on its back on blocking: the V'd floor plate with its
    longitudinal and cross ribs, the body pivot lugs and the hoist cylinder pads underneath (now on top)."""
    L, W, t = 62.0, 30.0, 1.4
    ms = [B(0, 0, 0, L, W, t)]
    for x in np.linspace(3.0, L - 3.0, 9):
        ms.append(B(x - 0.45, 0.8, t - EPS, x + 0.45, W - 0.8, t + 1.6))
    for y in (6.0, W / 2, W - 6.0):
        ms.append(B(0.8, y - 0.8, t - EPS, L - 0.8, y + 0.8, t + 2.2))
    for y in (5.0, W - 5.0):                              # body pivots and hoist pads
        ms.append(B(L - 6.0, y - 1.4, t - EPS, L - 1.0, y + 1.4, t + 3.6))
        ms.append(hcyl_y(y - 1.6, y + 1.6, L - 3.5, t + 3.0, 1.1, t))
        ms.append(B(22.0, y - 2.0, t + 2.2 - EPS, 28.0, y + 2.0, t + 3.0))
    ms.append(B(0, 0, t - EPS, 2.0, W, t + 4.0))         # the front wall's stub
    return U(ms)


@solid
def body_side():
    """A dump body side panel lying flat: the ribbed outside with the top rail, the rock ejector rails,
    the liner bolt rows."""
    m = _ribbed_panel(62.0, 16.0, 1.2, 9, 1.1)
    return U(m, B(0, 15.0, 0, 62.0, 16.0, 2.8))


@solid
def body_canopy():
    """The cab canopy, lying on its top: the deck plate with its ribs (up as it lies), the front rail and the
    side skirts."""
    L, W = 34.0, 22.0
    ms = [B(0, 0, 0, L, W, 1.2)]
    for x in np.linspace(2.0, L - 2.0, 8):
        ms.append(B(x - 0.4, 0.5, 1.2 - EPS, x + 0.4, W - 0.5, 3.0))
    for y in (0.0, W - 0.6):
        ms.append(B(0, y, 0, L, y + 0.6, 3.6))
    ms.append(B(0, 0, 0, 0.8, W, 3.6))
    return U(ms)


@solid
def body_blocking():
    return timber_y(-17.0, 17.0, 0, 0, 2.0, 1.8)


def scene_dumpbody():
    s, zd, L = car(53.0)
    for x in (55.0, 80.0, 105.0, 142.0, 158.0):
        put(s, body_blocking(), "Cocoa Brown", None, x, 0, zd)
    zb = zd + 1.8
    put(s, body_floor(), "Sunflower Yellow", None, 80.0, 0, zb)
    z = zb + 1.4 + 3.6
    put(s, body_side(), "Sunflower Yellow", None, 76.0, -7.0, z + 0.4)
    put(s, body_side(), "Sunflower Yellow", None, 78.0, 7.0, z + 0.4)
    put(s, body_canopy(), "Sunflower Yellow", None, 150.0, 0, zb, rz=90)
    return s


# ================================================================== 2. dragline bucket
@solid
def dragline_bucket():
    """A dragline bucket standing on its floor: the tub with ribbed sides, the cutting lip with seven teeth
    and their adapters, the arch across the mouth (its legs at 45 degrees), the drag chain lugs, the hoist
    trunnions, the dump block cable lug at the back."""
    L, W, H = 34.0, 22.0, 12.0
    ms = []
    shell = ext_y([(0, 0), (L - 4.0, 0), (L, 3.0), (L, H), (6.0, H), (0, H - 4.0)], -W / 2, W / 2)
    cav = ext_y([(1.6, 1.4), (L - 4.0, 1.4), (L + 1, 4.0), (L + 1, H + 1), (7.0, H + 1), (1.6, H - 4.4)], -W / 2 + 1.4, W / 2 - 1.4)
    ms.append(D(shell, cav))
    for x in (8.0, 16.0, 24.0):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(x - 0.5, y - o * EPS, 0, x + 0.5, y + o * 0.8, H - 0.6))
    for y, o in ((-W / 2, -1), (W / 2, 1)):
        ms.append(B(2.0, y - o * EPS, H - 1.2, L - 1.0, y + o * 0.8, H))
    for k in range(7):                                   # teeth on the lip
        y = -W / 2 + 2.0 + k * (W - 4.0) / 6
        ms.append(M.hull_points([(L - 4.6, y + dy, z) for dy in (-0.9, 0.9) for z in (0.0, 1.8)] +
                                [(L + 3.2, y + dy, z) for dy in (-0.45, 0.45) for z in (0.0, 0.6)]))
    ap = 10.0                                            # the arch: two legs at 45 degrees and a short crown
    for y, o in ((-W / 2 + 0.7, -1), (W / 2 - 0.7, 1)):
        ms.append(M.hull_points([(x, y + dy, z) for dy in (-0.7, 0.7) for (x, z) in
                                 ((L - 3.0, H - 1.0), (L - 0.5, H - 1.0), (L - 0.5, H + 2.0), (L - 3.0, H + 2.0))]))
    leg = lambda s: [(L - 2.5, s * (W / 2 - 0.5), H + 2.0), (L - 2.5, s * (W / 2 - 0.5 - ap), H + 2.0 + ap)]
    for s_ in (-1, 1):
        a, b = leg(s_)
        ms.append(bar(a, b, 1.2))
    ms.append(bar((L - 2.5, -W / 2 + 0.5 + ap, H + 2.0 + ap), (L - 2.5, W / 2 - 0.5 - ap, H + 2.0 + ap), 1.2))
    ms.append(Bc(L - 2.5, 0, H + 2.0 + ap - 0.6, 2.4, 2.4, 1.8))
    for y in (-W / 2 - 0.6, W / 2 + 0.6):                # drag chain lugs at the front
        ms.append(Bc(L - 6.0, y, 0, 3.0, 1.2, 4.0))
    ms.append(Bc(1.4, 0, 0, 2.8, 4.0, H + 1.6))        # dump block lug at the back
    return U(ms)


@solid
def drag_chain():
    """A coil of drag chain lying on the deck: big links, every other one flat and on edge."""
    ms = []
    link = 3.2
    for row in range(3):
        y = row * 3.4
        for i in range(9):
            x = i * link * 0.82
            if i % 2 == 0:
                o = B(x - link / 2, y - 1.1, 0, x + link / 2, y + 1.1, 0.8)
                ms.append(D(o, Bc(x, y, -1, link - 1.6, 0.8, 3)))
            else:
                ms.append(B(x - link / 2, y - 0.3, 0, x + link / 2, y + 0.3, 2.0))
    for x in (-link / 2, 8 * link * 0.82 + link / 2 - 1.2):      # the coil's turns, rows joined at the ends
        ms.append(B(x, -1.1, 0, x + 1.2, 2 * 3.4 + 1.1, 0.8))
    return U(ms)


def scene_dragline():
    s, zd, L = car(50.0)
    put(s, dragline_bucket(), "Sunflower Yellow", None, 60.0, 0, zd)
    put(s, drag_chain(), "Iron Gray Metallic", None, 130.0, -6.0, zd)
    put(s, drag_chain(), "Iron Gray Metallic", None, 130.0, 6.0, zd)
    return s


# ================================================================== 3. shovel dipper and door
@solid
def shovel_dipper():
    """A rope-shovel dipper standing on its door: the box tapering up to the lip, the nine-tooth lip with its
    adapters and shrouds, the side wear plates, the padlock and handle lugs at the back, the latch bar."""
    W0, W1, D0, D1, H = 20.0, 22.0, 18.0, 20.0, 24.0
    outer = M.hull_points([(x, y, z) for z, w, d in ((0, W0, D0), (H, W1, D1)) for x in (-d / 2, d / 2) for y in (-w / 2, w / 2)])
    inner = M.hull_points([(x, y, z) for z, w, d in ((1.6, W0 - 2.4, D0 - 2.4), (H + 1, W1 - 2.0, D1 - 2.0)) for x in (-d / 2, d / 2) for y in (-w / 2, w / 2)])
    ms = [D(outer, inner)]
    ms.append(D(B(-D1 / 2 - 0.4, -W1 / 2 - 0.4, H - 2.4, D1 / 2 + 0.4, W1 / 2 + 0.4, H),
                B(-D1 / 2 + 1.2, -W1 / 2 + 1.2, H - 3.0, D1 / 2 - 1.2, W1 / 2 - 1.2, H + 1)))     # the lip
    for k in range(9):
        y = -W1 / 2 + 1.4 + k * (W1 - 2.8) / 8
        ms.append(M.hull_points([(x, y + dy, z) for x in (D1 / 2 - 2.0, D1 / 2 + 0.3) for dy in (-0.8, 0.8) for z in (H - 0.5, H)] +
                                [(x, y + dy, H + 4.0) for x in (D1 / 2 - 1.2, D1 / 2 - 0.4) for dy in (-0.4, 0.4)]))
    for y, o in ((-W0 / 2, -1), (W0 / 2, 1)):
        for z in (4.0, 10.0, 16.0):
            ms.append(M.hull_points([(x, y - o * 0.3 + o * dz * (W1 - W0) / 2 / H, zz) for x in (-D0 / 2 + 2, D0 / 2 - 2)
                                     for zz, dz in ((z, z), (z + 4.0, z + 4.0))] +
                                    [(x, y + o * 0.4 + o * dz * (W1 - W0) / 2 / H, zz) for x in (-D0 / 2 + 2, D0 / 2 - 2)
                                     for zz, dz in ((z, z), (z + 4.0, z + 4.0))]))
    for y in (-5.0, 5.0):                                       # handle lugs and padlock on the back
        ms.append(B(-D0 / 2 - 2.0, y - 0.8, 2.0, -D0 / 2 + 0.5, y + 0.8, 14.0))
    ms.append(B(-D0 / 2 - 1.2, -2.6, 0, -D0 / 2 + 0.5, 2.6, 6.0))
    ms.append(B(-D0 / 2 + 2.0, -W0 / 2 + 1.0, 0, D0 / 2 - 2.0, W0 / 2 - 1.0, 0.8))    # door plate
    ms.append(Bc(D0 / 2 - 1.0, 0, 0, 2.6, 6.0, 1.8))                                   # latch bar
    return U(ms)


@solid
def dipper_teeth_crate():
    """A crate of spare dipper teeth, open, the teeth in two rows standing on their adapters."""
    L, W = 24.0, 12.0
    ms = [B(0, 0, 0, L, W, 1.0), B(0, 0, 0, L, 0.8, 3.6), B(0, W - 0.8, 0, L, W, 3.6), B(0, 0, 0, 0.8, W, 3.6), B(L - 0.8, 0, 0, L, W, 3.6)]
    for j, y in enumerate((3.2, 8.8)):
        for i in range(6):
            x = 2.6 + i * 3.8
            ms.append(M.hull_points([(x + dx, y + dy, z) for dx in (-1.3, 1.3) for dy in (-1.6, 1.6) for z in (1.0 - EPS, 2.2)] +
                                    [(x + dx, y + dy, 5.4) for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)]))
    return U(ms)


def scene_dipper():
    s, zd, L = car(40.0)
    put(s, shovel_dipper(), "Sunflower Yellow", None, 45.0, 0, zd)
    put(s, dipper_teeth_crate(), "Caramel", (1.0, "Iron Gray Metallic"), 100.0, 0, zd, rz=90)
    return s


# ================================================================== 4. mine hoist drum
HD_R, HD_L = 10.0, 36.0


def _hoist_drum():
    """A double-drum mine hoist's drum along x: two grooved drums, the brake paths at the outer ends, the
    clutch ring between them, the shaft through and its couplings."""
    R, L = HD_R, HD_L
    ms = [CX(-L / 2 - 8.0, L / 2 + 8.0, 0, 0, 2.2, 48)]
    for s in (-1, 1):
        x0, x1 = (0.8, L / 2 - 2.2) if s > 0 else (-L / 2 + 2.2, -0.8)
        ms.append(CX(x0, x1, 0, 0, R, 96))
        for x in np.arange(x0 + 0.6, x1 - 0.3, 0.75):
            ms.append(CX(x - 0.18, x + 0.18, 0, 0, R + 0.25, 96))
        xb0, xb1 = (L / 2 - 2.2, L / 2) if s > 0 else (-L / 2, -L / 2 + 2.2)
        ms.append(CX(xb0, xb1, 0, 0, R + 1.4, 96))
        ms.append(CX(s * (L / 2 + 5.0) - 1.0, s * (L / 2 + 5.0) + 1.0, 0, 0, 3.6, 48))
    ms.append(CX(-0.9, 0.9, 0, 0, R - 1.0, 96))
    return U(ms)


@solid
def hoist_drum_half_a():
    return _hoist_drum().trim_by_plane((0.0, 0.0, 1.0), 0.0)


@solid
def hoist_drum_half_b():
    return _hoist_drum().rotate([180, 0, 0]).trim_by_plane((0.0, 0.0, 1.0), 0.0)


@solid
def hoist_pedestal():
    """A hoist main bearing pedestal: the sole plate with its bolts, the pedestal body, the split cap with
    its bolts, the cut for the shaft. Prints standing."""
    W, H = 12.0, 9.0
    ms = [B(-W / 2, -3.0, 0, W / 2, 3.0, 1.0), B(-4.0, -2.2, 1.0 - EPS, 4.0, 2.2, H - 2.0), B(-3.4, -2.2, H - 2.0 - EPS, 3.4, 2.2, H)]
    m = D(U(ms), CY(-4, 4, 0, H - 1.6, 2.3, 48))
    ms = [m, bolts_line((-W / 2 + 0.9, -2.0), (-W / 2 + 0.9, 2.0), 2, 1.0), bolts_line((W / 2 - 0.9, -2.0), (W / 2 - 0.9, 2.0), 2, 1.0)]
    for x in (-2.8, 2.8):
        ms.append(hexz(x, 0, H, 0.35, 0.3))
    return U(ms)


def scene_hoistdrum():
    s, zd, L = car(53.0)
    d = _hoist_drum()
    for x in (60.0, 120.0):
        put(s, timber_y(-14.0, 14.0, 0, 0, 2.4, 2.0), "Cocoa Brown", None, x - 14.0, 0, zd)
        put(s, timber_y(-14.0, 14.0, 0, 0, 2.4, 2.0), "Cocoa Brown", None, x + 14.0, 0, zd)
    s.setdefault("iron_gray_metallic", []).append(d.translate([90.0, 0, zd + 2.0 + HD_R + 1.4]))
    put(s, hoist_pedestal(), "Gray", None, 25.0, -6.0, zd)
    put(s, hoist_pedestal(), "Gray", None, 25.0, 6.0, zd)
    return s


# ================================================================== 5. ball mill shell
BM_R, BM_L = ft(5.0), ft(18.0)


def _ball_mill():
    """A ball mill along x: the shell with its liner bolt rows and two manholes, the bolted girth-gear flange
    (no gear), the heads with their trunnions and the feed and discharge openings."""
    R, L = BM_R, BM_L
    ms = [CX(0, L, 0, 0, R, 96)]
    for x in (0.0, L - 1.0):
        ms.append(CX(x, x + 1.0, 0, 0, R + 0.9, 96))
    ms.append(CX(L * 0.62, L * 0.62 + 1.2, 0, 0, R + 2.2, 96))
    hp = [(R, 0), (R * 0.35, -4.5), (R * 0.35, -9.0), (0, -9.0), (0, 0)]
    head = rev(hp, 96).rotate([0, 90, 0])
    ms.append(head)
    ms.append(rev(hp, 96).rotate([0, -90, 0]).translate([L, 0, 0]))
    for x in np.arange(3.0, L - 2.0, 3.0):              # liner bolt rows (top and sides)
        for a in np.linspace(-60, 240, 11):
            r = math.radians(a)
            ms.append(B(x - 0.25, -0.25, R - 0.2, x + 0.25, 0.25, R + 0.2).rotate([a - 90, 0, 0]))
    for x in (L * 0.3, L * 0.8):
        ms.append(B(x - 2.0, -2.0, R - 0.5, x + 2.0, 2.0, R + 0.4).rotate([30, 0, 0]))
    return U(ms)


@solid
def mill_half_a():
    return _ball_mill().trim_by_plane((0.0, 0.0, 1.0), 0.0)


@solid
def mill_half_b():
    return _ball_mill().rotate([180, 0, 0]).trim_by_plane((0.0, 0.0, 1.0), 0.0)


@solid
def mill_saddle():
    """A timber shipping saddle cut to the mill shell."""
    W = 2 * BM_R + 4.0
    zc = BM_R * 0.5 + 1.6
    m = D(B(-2.0, -W / 2, 0, 2.0, W / 2, zc + BM_R * 0.1), CX(-3, 3, 0, zc, BM_R + 0.1, 96))
    return U(m, B(-3.0, -W / 2, 0, 3.0, W / 2, 1.0))


def scene_ballmill():
    s, zd, L = car(60.0)
    for x in (55.0, 135.0):
        put(s, mill_saddle(), "Cocoa Brown", None, x, 0, zd)
    m = _ball_mill()
    s.setdefault("mistletoe_green", []).append(m.translate([95.0 - BM_L / 2, 0, zd + BM_R * 0.5 + 1.6]))
    return s


# ================================================================== 6. flotation cells
@solid
def flotation_cell():
    """A flotation cell: the square tank with its stiffeners and the overflow launders on two sides, the
    bridge across the top carrying the agitator drive (motor, belt guard, bearing housing), the air pipe,
    the dart valve box and the level sensor stand. Prints standing."""
    W, H = 22.0, 18.0
    ms = [B(-W / 2, -W / 2, 0, W / 2, W / 2, H)]
    ms[0] = D(ms[0], B(-W / 2 + 1.0, -W / 2 + 1.0, H - 3.0, W / 2 - 1.0, W / 2 - 1.0, H + 1))
    for z in (5.0, 10.0, 14.5):
        for s in (-1, 1):
            ms.append(B(-W / 2 - 0.5, s * W / 2 - (s > 0) * 0 - EPS * s, z, W / 2 + 0.5, s * (W / 2 + 0.5), z + 0.7) if s > 0 else
                      B(-W / 2 - 0.5, -W / 2 - 0.5, z, W / 2 + 0.5, -W / 2 + EPS, z + 0.7))
    for s in (-1, 1):                                          # launders: troughs on the sides with 45 degree bottoms
        x0 = s * W / 2
        ms.append(M.hull_points([(x0, y, z) for y in (-W / 2, W / 2) for z in (H - 6.0, H)] +
                                [(x0 + s * 3.0, y, z) for y in (-W / 2, W / 2) for z in (H - 3.0, H)]))
    ms = [D(U(ms), B(W / 2 + 0.6, -W / 2 + 0.6, H - 2.2, W / 2 + 2.4, W / 2 - 0.6, H + 1),
            B(-W / 2 - 2.4, -W / 2 + 0.6, H - 2.2, -W / 2 - 0.6, W / 2 - 0.6, H + 1))]
    ms.append(B(-W / 2, -2.0, H - 1.6, W / 2, 2.0, H))        # the bridge (bridging the tank)
    ms.append(Bc(0, 0, H - EPS, 6.0, 5.0, 1.2))
    ms.append(C(0, -0.5, H + 1.2 - EPS, H + 4.0, 1.4, 32))      # bearing housing
    ms.append(C(4.0, -0.5, H + 1.2 - EPS, H + 6.5, 1.8, 32))   # motor
    ms.append(B(0, -2.0, H + 4.0 - EPS, 5.0, 1.0, H + 5.0))   # belt guard
    ms.append(handrail([(-W / 2 + 0.4, 2.0, H), (W / 2 - 0.4, 2.0, H)], ft(3.0), 3.5))
    ms.append(B(-W / 2 + 0.5, -4.0, H - EPS, -W / 2 + 1.3, -2.0, H + 6.0))
    ms.append(Bc(-W / 2 + 3.0, W / 2 - 3.0, H - 3.0 - EPS, 3.0, 3.0, 5.4))      # dart valve box, on the froth floor
    return U(ms)


def scene_flotation():
    s, zd, L = car(53.0)
    for x in (45.0, 110.0):
        for xx in (x - 9.0, x + 9.0):
            put(s, timber_y(-12.0, 12.0, 0, 0, 1.6, 1.6), "Cocoa Brown", None, xx, 0, zd)
        put(s, flotation_cell(), "Light Gray", None, x, 0, zd + 1.6)
    return s


# ================================================================== 7. vibrating screen
ZB0 = 4.2      # the vibrating screen's base frame height


@solid
def vibrating_screen():
    """A double-deck vibrating screen standing on its four spring mounts: the bolted side plates with their
    stiffeners and huck bolt rows, the cross tubes, both decks of screen panels, the exciter housing on
    top with its guard, the feed lip and discharge lip."""
    L, W, H = 40.0, 18.0, 14.0
    zb = ZB0 + 2.0
    ms = []
    for y in (-W / 2, W / 2 - 1.0):
        ms.append(B(0, y, zb, L, y + 1.0, zb + H))
        for x in np.linspace(3.0, L - 3.0, 7):
            o = -1 if y < 0 else 1
            yy = y if y < 0 else y + 1.0
            ms.append(B(x - 0.4, yy - o * EPS, zb + 0.6, x + 0.4, yy + o * 0.7, zb + H - 0.6))
        ms.append(rivet_row((1.0, y + 0.5 + (0.6 if y > 0 else -0.6), zb + 1.0), (L - 1.0, y + 0.5 + (0.6 if y > 0 else -0.6), zb + 1.0), 18, s=0.2))
    ms.append(B(0, -W / 2, zb, L, W / 2, zb + 1.2))               # lower deck / pan
    for x in np.linspace(4.0, L - 4.0, 5):                       # cross tubes, bridging between the sides
        ms.append(B(x - 0.7, -W / 2, zb + 6.0, x + 0.7, W / 2, zb + 7.4))
    upper = B(0, -W / 2 + 1.0, zb + 7.4 - EPS, L, W / 2 - 1.0, zb + 8.0)
    for x in np.arange(1.0, L - 1.0, 2.0):
        upper = D(upper, B(x, -W / 2 + 1.6, zb + 7.8, x + 1.4, W / 2 - 1.6, zb + 9))
    ms.append(upper)
    for x in np.arange(1.0, L - 1.0, 2.0):
        ms.append(B(x, -W / 2 + 1.6, zb + 1.2 - EPS, x + 1.4, W / 2 - 1.6, zb + 1.5))
    ms.append(B(L * 0.45, -W / 2 - 1.0, zb + H - EPS, L * 0.65, W / 2 + 1.0, zb + H + 3.0))   # exciter
    for y in (-4.5, 4.5):                                         # the two exciter motors lying on top
        ms.append(hcyl_x(L * 0.45 + 0.4, L * 0.65 - 0.4, y, zb + H + 3.0 + 1.8, 1.8, zb + H + 3.0 - EPS))
    ms.append(B(-3.0, -W / 2, zb + H - 4.0, 0.0 + EPS, W / 2, zb + H))       # feed box
    ms.append(M.hull_points([(x, y, z) for y in (-W / 2, W / 2) for (x, z) in ((-3.0, zb + H - 4.0), (0.0, zb + H - 7.0), (0.0, zb + H - 4.0))]))
    for y in (-W / 2 - 1.5, W / 2 + 1.5):                         # the base frame: a beam under each side
        ms.append(Bc(L / 2, y, 0, L + 2.0, 3.4, ZB0))
        for x in np.linspace(6.0, L - 6.0, 5):
            ms.append(Bc(x, y, ZB0 - EPS, 0.6, 3.6, 0.5))
    for x in (2.0, L - 2.0):                                      # spring mounts on the frame
        for y in (-W / 2 - 1.5, W / 2 + 1.5):
            ms.append(C(x, y, ZB0 - EPS, zb + 1.0, 1.5, 24))
            ms.append(B(x - 1.6, min(y, y * 0.8), zb, x + 1.6, max(y, y * 0.8), zb + 2.0))
    return U(ms)


def scene_vibscreen():
    s, zd, L = car(53.0)
    put(s, vibrating_screen(), "Black", (ZB0 + 2.0, "Sunflower Yellow"), L / 2, 0, zd)
    return s


# ================================================================== 8. mine ventilation fan
@solid
def vent_fan():
    """An axial mine ventilation fan on its skid: the inlet bell, the fan housing with flanges and the
    motor's nacelle struts showing at the inlet, the diffuser cone (evase), the inspection door, the motor
    junction box, the skid's lifting lugs. Prints on its skid."""
    R = 6.0
    zc = 1.6 + R + 1.6
    zb = 1.6
    ms = [B(0, -8.0, 0, 52.0, 8.0, zb)]
    for x in (0.0, 50.0):
        ms.append(B(x, -8.0, 0, x + 2.0, 8.0, zb + 2.0))
    prof = [(R + 3.0, 0.0), (R + 3.0, 0.6), (R + 0.8, 2.6), (R, 5.0), (R, 20.0), (R + 0.9, 20.0), (R + 0.9, 21.0), (R, 21.0),
            (R + 4.0, 44.0), (R + 4.4, 44.0), (R + 4.4, 45.0), (0, 45.0), (0, 0.0)]
    body = rev(prof, 96).rotate([0, 90, 0]).translate([3.0, 0, zc])
    ms.append(body)
    ms.append(M.extrude(keel_cs(0, zc, R, zb - EPS), 44.0).transform(
        np.array([[0, 0, 1, 3.0], [1, 0, 0, 0], [0, 1, 0, 0]], float)))
    ms.append(B(10.0, -2.0, zc + R - 0.6, 15.0, 2.0, zc + R + 0.3))
    ms.append(B(12.0, -R - 0.6, zc - 1.0, 15.0, -R + 0.5, zc + 2.0))
    m = U(ms)
    m = D(m, CX(2.0, 4.0, 0, zc, R - 0.5, 64))
    ms = [m, CX(3.0, 9.0, 0, zc, 2.4, 48)]
    for a in (0, 120, 240):
        ms.append(B(5.0, -0.25, 2.0, 6.2, 0.25, R - 0.3).rotate([a, 0, 0]).translate([0, 0, zc]))
    return U(ms)


def scene_ventfan():
    s, zd, L = car(53.0)
    put(s, vent_fan(), "Mistletoe Green", (1.6, "Iron Gray Metallic"), L / 2, 0, zd)
    return s


# ================================================================== 9. refuge chamber
@solid
def refuge_chamber():
    """An underground refuge chamber on its skid: the steel body with its stiffening ribs, the end airlock
    door with its window and wheel latch, the breathing-air cylinder rack, the scrubber vents, the beacon,
    the skid's tow eyes. Prints on its skid."""
    L, W, H = 46.0, 14.0, 12.0
    zb = 1.4
    ms = [B(-1.0, -W / 2 - 0.6, 0, L + 1.0, W / 2 + 0.6, zb)]
    for x in (-1.0, L - 1.0):
        ms.append(B(x - 1.5, -2.0, 0, x + 2.5, 2.0, zb))
    body = B(0, -W / 2, zb - EPS, L, W / 2, zb + H)
    ms.append(body)
    for x in np.arange(4.0, L - 2.0, 4.0):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(x - 0.4, y - o * EPS, zb, x + 0.4, y + o * 0.5, zb + H))
        ms.append(B(x - 0.4, -W / 2, zb + H - EPS, x + 0.4, W / 2, zb + H + 0.5))
    ms.append(door_x(-3.5, 3.5, zb + 0.5, zb + 9.5, 0.0, -1))
    ms.append(Bc(-0.5, 0, zb + 7.0, 0.6, 2.0, 1.4))
    ms.append(B(L - EPS, -W / 2 + 1.0, zb, L + 4.0, W / 2 - 1.0, zb + 0.8))
    for y in np.linspace(-W / 2 + 2.2, W / 2 - 2.2, 5):
        ms.append(C(L + 2.0, y, zb + 0.8 - EPS, zb + 9.0, 1.1, 20))
    ms.append(B(L + 0.6, -W / 2 + 1.0, zb + 6.0, L + 1.2, W / 2 - 1.0, zb + 7.0))
    ms.append(louvres_y(14.0, 20.0, zb + 6.0, zb + 10.0, -W / 2, -1))
    ms.append(C(L - 5.0, 0, zb + H - EPS, zb + H + 1.6, 1.0, 24))
    return U(ms)


def scene_refuge():
    s, zd, L = car(53.0)
    put(s, refuge_chamber(), "Sunflower Yellow", (1.4, "Iron Gray Metallic"), L / 2, 0, zd)
    return s


# ================================================================== 10. wheel motors
@solid
def wheel_motor():
    """A haul truck's electric wheel motor and planetary drive standing on its mounting flange on a yellow
    fixture: the motor frame with cooling air ports, the bolted mounting flange, the brake disc and caliper,
    the planetary housing with its bolt circle and hub."""
    zb = 1.6
    ms = [C(0, 0, 0, zb, 11.0, 64)]
    for k in range(4):
        a = 2 * math.pi * k / 4
        ms.append(Bc(11.3 * math.cos(a), 11.3 * math.sin(a), 0, 1.8, 1.8, zb))
    ms.append(C(0, 0, zb - EPS, zb + 1.2, 10.0, 96))
    ms.append(bolts_ring(0, 0, zb + 1.2, 9.0, 24, 0.3, 0.25))
    ms.append(C(0, 0, zb + 1.2 - EPS, zb + 16.0, 7.2, 96))
    for z in (zb + 4.0, zb + 8.0):
        for k in range(8):
            a = 2 * math.pi * (k + 0.5) / 8
            ms.append(Bc(7.2 * math.cos(a), 7.2 * math.sin(a), z, 1.6, 1.6, 2.2))
    ms.append(C(0, 0, zb + 16.0 - EPS, zb + 17.0, 8.6, 96))            # brake disc
    ms.append(Bc(6.2, 0, zb + 15.0, 3.0, 3.6, 3.4))                    # caliper
    ms.append(C(0, 0, zb + 17.0 - EPS, zb + 22.0, 6.6, 96, 5.0))       # planetary housing
    ms.append(bolts_ring(0, 0, zb + 22.0, 4.2, 12, 0.3, 0.25))
    ms.append(C(0, 0, zb + 22.0 - EPS, zb + 24.0, 2.4, 48))
    return U(ms)


def scene_wheelmotor():
    s, zd, L = car(40.0)
    put(s, wheel_motor(), "Sunflower Yellow", (1.6, "Iron Gray Metallic"), 38.0, 0, zd)
    put(s, wheel_motor(), "Sunflower Yellow", (1.6, "Iron Gray Metallic"), 102.0, 0, zd)
    return s


# ================================================================== 11. steel headframe
HF_H = 92.0


@solid
def headframe():
    """A steel headframe on its collar: four vertical legs with X bracing, the two backstay legs leaning to
    the hoist, the sheave deck at the top carrying two sheave wheels (spoked, upper halves above the deck),
    the stair-ladders and landings, the dump chute, the concrete collar with the shaft opening."""
    W = 22.0
    ms = [B(-20.0, -16.0, 0, 26.0, 16.0, 2.4)]
    ms[0] = D(ms[0], B(-6.0, -8.0, 1.2, 6.0, 8.0, 3))
    from .kit import lattice_tower, truss_plane
    ms.append(lattice_tower(0, 0, 2.4 - EPS, HF_H, W, 14.0, 8, 1.4, 0.7))
    top = HF_H
    for sx in (-1, 1):                                            # concrete piers under the legs, chamfered tops
        for sy in (-1, 1):
            x, y = sx * (W / 2 - 1.2), sy * (W / 2 - 1.2)
            ms.append(M.hull_points([(x + dx, y + dy, z) for dx in (-2.2, 2.2) for dy in (-2.2, 2.2) for z in (2.4 - EPS, 6.0)] +
                                    [(x + dx, y + dy, 7.0) for dx in (-1.2, 1.2) for dy in (-1.2, 1.2)]))
    for y in (-5.5, 5.5):                                         # backstay legs to +x
        ms.append(bar((24.0, y, 2.4), (6.5, y, top - 6.0), 1.2))
        ms.append(M.hull_points([(24.0 + dx, y + dy, z) for dx in (-2.4, 2.4) for dy in (-2.4, 2.4) for z in (2.4 - EPS, 5.0)] +
                                [(24.0 + dx, y + dy, 6.0) for dx in (-1.4, 1.4) for dy in (-1.4, 1.4)]))
        ms.append(bar((15.0, y, 2.6 + (top - 8.4) * 0.5), (6.5, y, 2.6 + (top - 8.4) * 0.5), 0.8))
    ms.append(B(-9.0, -9.0, top - EPS, 9.0, 9.0, top + 1.2))
    for y in (-4.0, 4.0):
        Rw = 7.0
        wheel = D(CY(y - 0.6, y + 0.6, 0, top + 1.2, Rw, 72), CY(y - 1, y + 1, 0, top + 1.2, Rw - 1.0, 72))
        ms.append(wheel.trim_by_plane((0.0, 0.0, 1.0), top + 1.2 - EPS))
        for a in np.linspace(15, 165, 6):
            r = math.radians(a)
            ms.append(bar((0, y, top + 1.2), (Rw * 0.9 * math.cos(r), y, top + 1.2 + Rw * 0.9 * math.sin(r)), 0.45))
        ms.append(CY(y - 0.9, y + 0.9, 0, top + 1.2, 1.2, 24).trim_by_plane((0.0, 0.0, 1.0), top + 1.2 - EPS))
    hw = lambda z: (W + (14.0 - W) * (z - 2.4) / (top - 2.4)) / 2      # the tower's half width at z
    lands = [top * 0.35, top * 0.7]
    for z in lands:                                               # landings, their undersides at 45 degrees
        xi, xo = -hw(z) + 0.6, -hw(z) - 3.6
        ms.append(M.hull_points([(x, y, z) for x in (xi, xo) for y in (-W / 2 + 1.0, -W / 2 + 6.0)] +
                                [(x, y, z - 0.6) for x in (xi, xo) for y in (-W / 2 + 1.0, -W / 2 + 6.0)] +
                                [(xi, y, z - 4.2) for y in (-W / 2 + 1.0, -W / 2 + 6.0)]))
        ms.append(handrail([(xo + 0.3, -W / 2 + 1.0, z), (xo + 0.3, -W / 2 + 6.0, z)], ft(3.5), 2.5))
    zs = [2.4] + lands + [top]
    for z0, z1 in zip(zs, zs[1:]):                                # ladder flights, each set out from the face above
        ms.append(ladder(-hw(z1) - 1.8, -W / 2 + 3.5, z0, z1, 2.0, "y"))
    zg = 2.4 + 2 * (top - 2.4) / 8                                # the dump chute, its underside at 45 degrees
    xf = -hw(zg) + 0.4                                            # down to the girt it hangs from
    zc = zg + 6.0 + (xf + W / 2 + 6.0)
    ms.append(M.hull_points([(x, y, z) for y in (-3.0, 3.0) for (x, z) in ((xf, zc - 1.0), (-W / 2 - 6.0, zc - 6.0),
                                                                            (-W / 2 - 6.0, zc - 4.0), (xf, zc + 2.0))] +
                            [(xf, y, zc - 6.0 - (xf - (-W / 2 - 6.0))) for y in (-3.0, 3.0)]))
    return U(ms)


# ================================================================== 12. ore loadout bin (prints upside down)
OB_H = 46.0


def _ore_bin():
    """An ore loadout bin as it stands: the bin with its plate stiffeners, the hopper bottom (45 degree sides)
    and the gate, four legs with X bracing, the roof with its feed opening and conveyor stub, the ladder."""
    Wb, Hb = 26.0, 18.0
    zl = 22.0                     # leg height to the bin
    ms = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (Wb / 2 - 0.8), sy * (Wb / 2 - 0.8)
            ms.append(B(x - 0.8, y - 0.8, 0, x + 0.8, y + 0.8, zl + Hb))
            ms.append(Bc(x, y, 0, 3.0, 3.0, 0.8))
    for y in (-Wb / 2 + 0.6, Wb / 2 - 0.6):
        for z0, z1 in ((1.0, 10.5), (10.5, 20.0)):
            ms.append(bar((-Wb / 2 + 0.8, y, z0), (Wb / 2 - 0.8, y, z1), 0.6))
            ms.append(bar((Wb / 2 - 0.8, y, z0), (-Wb / 2 + 0.8, y, z1), 0.6))
    hop = M.hull_points([(x, y, zl) for x in (-Wb / 2, Wb / 2) for y in (-Wb / 2, Wb / 2)] +
                        [(x, y, zl - 9.0) for x in (-3.0, 3.0) for y in (-3.0, 3.0)])
    ms.append(hop)
    ms.append(Bc(0, 0, zl - 12.0, 6.0, 6.0, 3.0 + EPS))
    ms.append(Bc(0, 3.2, zl - 12.0, 2.0, 1.2, 6.0))
    ms.append(B(-Wb / 2, -Wb / 2, zl - EPS, Wb / 2, Wb / 2, zl + Hb))
    for z in np.arange(zl + 3.0, zl + Hb, 4.0):
        for y, o in ((-Wb / 2, -1), (Wb / 2, 1)):
            ms.append(B(-Wb / 2, y - o * EPS, z, Wb / 2, y + o * 0.5, z + 0.6))
    ms.append(D(B(-Wb / 2 - 0.6, -Wb / 2 - 0.6, zl + Hb - EPS, Wb / 2 + 0.6, Wb / 2 + 0.6, zl + Hb + 1.0),
                Bc(4.0, 0, zl + Hb + 0.5, 6.0, 6.0, 1.0)))            # the roof, its feed hatch sunk in it

    ms.append(ladder(Wb / 2 + 0.6, -4.0, 0.0, zl + Hb + 1.0, 2.2, "y"))
    return U(ms)


@solid
def ore_bin():
    """Printed upside down, standing on its roof, so the hopper and gate point up as they print."""
    m = _ore_bin().rotate([180, 0, 0])
    return m.translate([0, 0, -m.bounding_box()[2]])


def scene_orebin():
    s = {}
    m = _ore_bin()
    s.setdefault("iron_gray_metallic", []).append(m)
    return s


# ================================================================== 13. powder magazine
@solid
def powder_magazine():
    """An explosives magazine: the steel box on its sills with the hipped roof, the heavy hinged door with
    its hasp and hood, two screened vents, the earth berm on three sides and the warning board on posts."""
    L, W, H = 20.0, 14.0, 10.0
    ms = [B(-L / 2 - 14.0, -W / 2 - 12.0, 0, L / 2 + 14.0, W / 2 + 14.0, 0.8)]
    ms.append(B(-L / 2, -W / 2, 0.8 - EPS, L / 2, W / 2, H))
    ms.append(M.hull_points([(x, y, H) for x in (-L / 2 - 0.6, L / 2 + 0.6) for y in (-W / 2 - 0.6, W / 2 + 0.6)] +
                            [(x, 0, H + 3.0) for x in (-L / 2 + 3.0, L / 2 - 3.0)]))
    ms.append(door_y(-3.0, 3.0, 0.8, 8.4, -W / 2, -1))
    ms.append(B(-3.6, -W / 2 - 1.0, 8.8, 3.6, -W / 2 + EPS, 9.6))
    for x in (-L / 2 + 3.0, L / 2 - 3.0):
        ms.append(louvres_y(x - 1.6, x + 1.6, 6.0, 8.6, -W / 2, -1))
    berm = M.hull_points([(x, y, 0.8) for x in (-L / 2 - 13.0, L / 2 + 13.0) for y in (-W / 2 + 2.0, W / 2 + 13.0)] +
                         [(x, y, H + 1.0) for x in (-L / 2 - 2.0, L / 2 + 2.0) for y in (-W / 2 + 2.0, W / 2 + 2.0)])
    berm = D(berm, B(-L / 2 - 0.2, -W / 2 - 3, 0, L / 2 + 0.2, W / 2 + 0.2, H + 5))
    berm = D(berm, B(-L / 2 - 20, -W / 2 - 20, 0, L / 2 + 20, -W / 2 + 2.0, H + 5))
    ms.append(berm)
    for x in (-5.0, 5.0):
        ms.append(Bc(x, -W / 2 - 9.0, 0.8 - EPS, 0.8, 0.8, 9.0))
    ms.append(B(-6.0, -W / 2 - 9.4, 5.0, 6.0, -W / 2 - 8.6, 9.0))
    return U(ms)


# ================================================================== 14. adit portal
@solid
def adit_portal():
    """A timbered adit portal in a rock face: the hillside with its rock ledges, the portal set (two posts, the
    cap, the collar brace and the lagging boards over the cap), the dark opening, the track coming out on ties,
    the portal sign board, the waste rock spill to one side."""
    W, Dp, H = 60.0, 34.0, 32.0
    ms = []
    rng = np.random.default_rng(7)
    hill = M.hull_points([(x, y, 0.0) for x in (-W / 2, W / 2) for y in (-4.0, Dp)] +
                         [(x, Dp, H) for x in (-W / 2 + 4.0, W / 2 - 4.0)] + [(x, 8.0, H * 0.55) for x in (-W / 2 + 6.0, W / 2 - 6.0)])
    for i in range(34):                                       # ledges: hull blocks pushed into the face
        x = rng.uniform(-W / 2 + 4, W / 2 - 4)
        z = rng.uniform(2, H - 4)
        y = -4.0 + 12.0 * z / (H * 0.55) if z < H * 0.55 else 8.0 + (Dp - 8.0) * (z - H * 0.55) / (H * 0.45)
        w = rng.uniform(3, 11)
        hill = hill + M.hull_points([(x + dx, y + dy, z + dz) for dx in (-w / 2, w / 2) for dy in (-1.4, 2.0) for dz in (-1.2, 0.0)] +
                                    [(x + dx * 0.6, y + 2.0, z + 1.4) for dx in (-w / 2, w / 2)])
    m = D(hill, B(-6.0, -10.0, 0.0, 6.0, Dp - 6.0, 12.0))      # the opening
    ms.append(m)
    ms.append(B(-6.0, -1.0, 0.0, 6.0, Dp - 6.0, 0.4))           # floor
    for x in (-6.5, 5.0):                                       # posts
        ms.append(B(x, -1.4, 0.4, x + 1.5, 0.6, 12.0))
    ms.append(B(-7.6, -1.6, 12.0 - EPS, 7.6, 0.8, 13.6))        # cap
    for x in np.arange(-6.8, 7.0, 1.2):                          # lagging boards over the cap
        ms.append(B(x, -1.2, 13.6 - EPS, x + 1.0, 4.0, 14.4))
    ms.append(B(-8.0, -1.8, 13.6 - EPS, 8.0, -1.0, 15.8))       # collar board
    for y in np.arange(-16.0, 2.0, 2.0):                         # ties and rails coming out
        ms.append(B(-3.6, y, 0.0, 3.6, y + 0.9, 0.6))
    for x in (-1.6, 1.6):
        ms.append(B(x - 0.3, -17.0, 0.6 - EPS, x + 0.3, Dp - 8.0, 1.3))
    ms.append(B(-16.0, -12.0, 0, -8.0, -2.0, 0.6))
    ms.append(M.hull_points([(-16.0 + dx, -12.0 + dy, 0.6) for dx in (0, 8.0) for dy in (0, 10.0)] + [(-12.0, -7.0, 4.0)]))
    ms.append(Bc(9.0, -4.0, 0, 0.8, 0.8, 10.0))
    ms.append(Bc(13.0, -4.0, 0, 0.8, 0.8, 10.0))
    ms.append(B(8.4, -4.5, 7.0, 13.6, -3.6, 9.6))
    return U(ms)


# ================================================================== 15. shaft collar and cage
@solid
def shaft_collar():
    """A shaft collar at the top of a mine shaft: the concrete collar slab, the two-compartment shaft with
    its steel sets and guides, the cage at the landing (gate, roof bonnet, safety catches), the landing gates
    and fence, the signal bell box on its post, the mine car stop blocks on the landing track."""
    W, Dp = 46.0, 36.0
    ms = [B(-W / 2, -Dp / 2, 0, W / 2, Dp / 2, 3.0)]
    ms[0] = D(ms[0], B(-12.0, -6.0, 0.6, 12.0, 6.0, 4.0))
    ms.append(B(-0.5, -6.0, 0.6 - EPS, 0.5, 6.0, 3.0))           # divider
    for x in (-12.0, 12.0 - 0.8):
        ms.append(B(x, -6.0, 0.6, x + 0.8, 6.0, 3.0))
    for x in (-6.0, 6.0):                                       # guides
        for y in (-5.8, 5.0):
            ms.append(B(x - 0.4, y, 0.6 - EPS, x + 0.4, y + 0.8, 20.0))
    ms.append(B(1.0, -4.6, 0.6 - EPS, 11.0, 4.6, 14.0))          # the cage
    ms.append(D(ms[-1], B(1.6, -5.0, 1.0, 10.4, -4.0, 13.0)))
    ms.pop(-2)
    for z in np.arange(1.6, 13.0, 1.4):                          # gate bars
        ms.append(B(1.6, -4.9, z, 10.4, -4.5, z + 0.45))
    ms.append(M.hull_points([(x, y, z) for x in (1.0, 11.0) for y in (-4.6, 4.6) for z in (14.0 - EPS,)] +
                            [(6.0, y, 16.0) for y in (-4.6, 4.6)]))
    ms.append(B(5.6, -0.4, 16.0 - EPS, 6.4, 0.4, 20.0))
    ms.append(B(-7.0, -3.0, 20.0 - EPS, 7.0, 3.0, 20.8))          # header over the guides
    for x in (-7.0, 6.2):
        ms.append(B(x, -3.0, 0.6 - EPS, x + 0.8, 3.0, 20.0))
    edge = [(-12.0, -6.6, 3.0), (12.0, -6.6, 3.0)]
    ms.append(handrail(edge, ft(3.5), 3.0))
    ms.append(handrail([(-12.0, 6.6, 3.0), (12.0, 6.6, 3.0)], ft(3.5), 3.0))
    ms.append(Bc(16.0, -10.0, 3.0 - EPS, 0.8, 0.8, 10.0))
    ms.append(Bc(16.0, -10.0, 10.0 - EPS, 2.4, 1.6, 3.0))
    for y in (-1.6, 1.6):                                         # landing track to the cage
        ms.append(B(-W / 2, y - 0.3, 3.0 - EPS, -12.0, y + 0.3, 3.6))
    ms.append(Bc(-13.0, 0, 3.0 - EPS, 1.0, 4.0, 1.2))
    return U(ms)


# ================================================================== 16. core boxes
@solid
def core_tray_stack():
    """A stack of five wooden core trays on a pallet, the top one open with five rows of drill core lying in
    its channels, broken pieces and the row dividers; tray ends showing their handholds."""
    L, W = inch(60.0), inch(16.0)
    P = pallet(L + 0.5, W * 1.0 + 1.6)
    h = inch(5.5)
    ms = [P]
    th = 0.9
    for i in range(5):
        z = h + i * th
        ms.append(B(0.2, 0.2, z - EPS, L + 0.3, W + 1.4, z + th))
        for x in (0.2, L - 0.3):
            ms.append(D(B(x, 0.2, z, x + 0.5, W + 1.4, z + th + EPS), Bc(x + 0.25, W / 2 + 0.8, z + th * 0.4, 1.2, 2.4, 0.3)))
    z = h + 5 * th
    tray = B(0.2, 0.2, z - EPS, L + 0.3, W + 1.4, z + 1.2)
    for j in range(5):
        y = 0.8 + j * W / 5
        tray = D(tray, B(0.8, y, z + 0.4, L - 0.3, y + W / 5 - 0.45, z + 2))
    ms.append(tray)
    rng = np.random.default_rng(3)
    for j in range(5):
        y = 0.8 + j * W / 5 + (W / 5 - 0.45) / 2
        x = 0.9
        while x < L - 1.2:
            seg = rng.uniform(1.6, 5.0)
            seg = min(seg, L - 0.4 - x)
            ms.append(hcyl_x(x, x + seg - 0.25, y, z + 0.4 + 0.5, 0.5, z + 0.4))
            x += seg
    return U(ms)


def scene_coreboxes():
    s = {}
    for i in range(3):
        put(s, core_tray_stack(), "Caramel", (inch(5.5) + 5 * 0.9 + 0.4, "Gray"), 0, i * 9.0, 0)
    return s


# ================================================================== 17. timber cribbing and props
@solid
def crib_stack():
    """A stack of square mine timbers cribbed log-cabin fashion, four courses on a sill."""
    s = 1.8
    L = 16.0
    ms = []
    for i in range(6):
        z = i * s
        if i % 2 == 0:
            for y in (0.0, L - s, L / 2 - s / 2):
                ms.append(timber(0, L, y + s / 2, z - EPS * (i > 0), s, s + 2 * EPS))
        else:
            for x in (0.0, L - s, L / 2 - s / 2):
                ms.append(timber_y(0, L, x + s / 2, z - EPS, s, s + 2 * EPS))
    return U(ms)


@solid
def prop_bundle():
    """A banded bundle of round mine props lying on two skids: the props' ends showing round with their saw
    marks and checks, the bands."""
    L, n_x, n_z = 30.0, 6, 4
    r = 0.8
    ms = [B(2.0, 0, 0, 6.5, n_x * 2 * r + 0.4, 0.8), B(L - 6.5, 0, 0, L - 2.0, n_x * 2 * r + 0.4, 0.8)]
    ms.append(B(0.6, 0.2, 0.8 - EPS, L - 0.6, n_x * 2 * r + 0.2, 0.8 + n_z * 2 * r * 0.9))
    for i in range(n_x):
        for j in range(n_z):
            y = 0.2 + r + i * 2 * r + (r if j % 2 else 0) * 0.0
            z = 0.8 + r + j * 2 * r * 0.9 - 0.1
            for x0, x1 in ((0.0, 0.6 + EPS), (L - 0.6 - EPS, L)):
                ms.append(CX(x0, x1, y, z, r * 0.92, 20))
    for x in (6.0, L - 6.0):
        ms.append(B(x - 0.25, 0.0, 0.8, x + 0.25, n_x * 2 * r + 0.4, 0.8 + n_z * 2 * r * 0.9 + 0.2))
    return U(ms)


@solid
def lagging_bundle():
    """A bundle of rough lagging boards, every board end showing, banded on stickers."""
    L, W = 26.0, 9.0
    ms = [B(2.0, 0, 0, 6.5, W, 0.8), B(L - 6.5, 0, 0, L - 2.0, W, 0.8)]
    rng = np.random.default_rng(11)
    for j in range(5):
        z = 0.8 + j * 0.8
        y = 0.0
        while y < W - 0.6:
            w = min(rng.uniform(1.0, 2.0), W - y)
            off = rng.uniform(0, 0.7)
            ms.append(B(off, y, z - EPS, L - rng.uniform(0, 0.7), y + w, z + 0.8 + EPS))
            y += w
    for x in (7.0, L - 7.0):
        ms.append(B(x - 0.25, -0.15, 0.8, x + 0.25, W + 0.15, 0.8 + 5 * 0.8 + 0.2))
    return U(ms)


# ================================================================== 18. rock bolts and mesh
@solid
def bolt_bundle():
    """A banded bundle of rock bolts on a pallet: the threaded ends with their domed plates and nuts at one
    end, the bars' other ends cut square."""
    P = pallet(inch(72.0), inch(36.0))
    h = inch(5.5)
    L, W = inch(72.0), inch(36.0)
    ms = [P, B(1.0, 1.0, h - EPS, L - 1.0, W - 1.0, h + 3.2)]
    for i in range(8):
        for j in range(3):
            y = 1.6 + i * (W - 3.2) / 7
            z = h + 0.6 + j * 1.0
            ms.append(CX(L - 1.0 - EPS, L - 0.2, y, z, 0.42, 12))
            ms.append(CX(0.2, 1.0 + EPS, y, z, 0.42, 12))
    for x in (4.0, L - 4.0):
        ms.append(B(x - 0.25, 0.8, h, x + 0.25, W - 0.8, h + 3.4))
    for i in range(4):                                   # a box of plates on top
        ms.append(Bc(L / 2 - 6.0 + i * 4.0, W / 2, h + 3.2 - EPS, 3.0, 3.0, 1.6))
    return U(ms)


@solid
def mesh_stack():
    """A stack of welded wire mesh sheets on dunnage, the top sheet's grid open (wires 0.45 mm), the edges of
    the sheets below."""
    L, W = 34.0, 14.0
    ms = [B(1.5, 0, 0, 6.0, W, 0.8), B(L - 6.0, 0, 0, L - 1.5, W, 0.8), B(L / 2 - 2.2, 0, 0, L / 2 + 2.2, W, 0.8)]
    ms.append(B(0.2, 0.2, 0.8 - EPS, L - 0.2, W - 0.2, 2.4))
    z = 2.4
    for x in np.arange(0.4, L - 0.2, 1.4):
        ms.append(B(x, 0.0, z - EPS, x + 0.45, W, z + 0.45))
    for y in np.arange(0.3, W - 0.2, 1.4):
        ms.append(B(0.0, y, z + 0.45 - EPS, L, y + 0.45, z + 0.9))
    for zz in np.arange(1.0, 2.4, 0.4):
        ms.append(B(-0.2, 0.2, zz, L + 0.2, W - 0.2, zz + 0.2))
    return U(ms)


@solid
def resin_cartridge_boxes():
    """A pallet of resin cartridge cartons, stacked three high, banded."""
    L, W = inch(48.0), inch(40.0)
    h = inch(5.5)
    ms = [pallet(L, W)]
    bw, bd, bh = (L - 0.4) / 3, (W - 0.4) / 2, 2.2
    for k in range(3):
        for i in range(3):
            for j in range(2):
                ms.append(B(0.2 + i * bw + 0.1, 0.2 + j * bd + 0.1, h + k * bh - EPS, 0.2 + (i + 1) * bw - 0.1, 0.2 + (j + 1) * bd - 0.1, h + (k + 1) * bh))
        ms.append(B(0.25, 0.25, h + k * bh - EPS, L - 0.25, W - 0.25, h + k * bh + 0.3))
    return U(ms)


# ================================================================== 19. trailing cable reels and sleds
@solid
def cable_reel():
    """A large trailing cable reel lying on its flange on timbers (as it is stored), the heavy cable wound on
    it showing its turns, the arbor hole and the flange's spokes on top."""
    R, Rb, H = 12.0, 6.0, 10.0
    ms = [B(-R, -1.2, 0, R, 1.2, 1.4), B(-1.2, -R, 0, 1.2, R, 1.4)]
    z = 1.4
    ms.append(C(0, 0, z - EPS, z + 0.8, R, 96))
    ms.append(C(0, 0, z + 0.8 - EPS, z + H - 0.8, R - 1.4, 96))
    for zz in np.arange(z + 1.2, z + H - 1.0, 0.8):
        ms.append(rev([(R - 1.6, zz - 0.4), (R - 1.2, zz), (R - 1.6, zz + 0.4)], 96))
    top = D(C(0, 0, z + H - 0.8 - EPS, z + H, R, 96), C(0, 0, z + H - 1.0, z + H + 1, Rb, 96))
    for k in range(6):
        a = 2 * math.pi * (k + 0.5) / 6
        top = D(top, C((Rb + 2.6) * math.cos(a), (Rb + 2.6) * math.sin(a), z + H - 0.3, z + H + 1, 1.6, 24))
    ms.append(top)
    ms.append(C(0, 0, z + H - 2.0, z + H, Rb - 0.6, 64))
    ms = [D(U(ms), C(0, 0, z + H - 1.5, z + H + 1, 1.2, 24))]
    return U(ms)


@solid
def cable_sled():
    """A trailing cable sled: a steel skid sled with turned-up ends, the cable loop coiled on it, the splice
    box and the tow eyes."""
    L, W = 26.0, 9.0
    ms = [B(2.0, 0, 0, L - 2.0, W, 1.2)]
    for x0, x1, s in ((0.0, 2.0, -1), (L - 2.0, L, 1)):
        ms.append(M.hull_points([(x, y, z) for y in (0, W) for (x, z) in ((x0 if s < 0 else x1, 1.0), (2.0 if s < 0 else L - 2.0, 0.0),
                                                                         (2.0 if s < 0 else L - 2.0, 1.2), (x0 if s < 0 else x1, 2.2))]))
    for y in (0.0, W - 0.8):
        ms.append(B(2.0, y, 1.2 - EPS, L - 2.0, y + 0.8, 2.6))
    for k in range(3):
        R = 3.2 - k * 0.0
        ms.append(D(C(9.0, W / 2, 1.2 + k * 1.0 - EPS, 1.2 + (k + 1) * 1.0, 3.6, 48), C(9.0, W / 2, 1.0, 5, 2.2, 48)))
    ms.append(B(16.0, 1.8, 1.2 - EPS, 23.0, W - 1.8, 4.6))
    for x in (17.0, 22.0):
        ms.append(hexz(x, 2.5, 4.6, 0.32, 0.2))
        ms.append(hexz(x, W - 2.5, 4.6, 0.32, 0.2))
    return U(ms)


# ================================================================== 20. wear liners and grizzly bars
@solid
def liner_stack():
    """A stack of chrome-moly wear liner plates on dunnage: each plate's countersunk bolt holes showing on the
    top one, the plates' edges stepped."""
    L, W = 22.0, 14.0
    ms = [B(1.5, 0, 0, 5.5, W, 0.8), B(L - 5.5, 0, 0, L - 1.5, W, 0.8)]
    for k in range(5):
        dx = (k % 2) * 0.4
        ms.append(B(dx, 0.3 + dx * 0.5, 0.8 + k * 0.9 - EPS, L - 0.4 + dx, W - 0.3, 0.8 + (k + 1) * 0.9))
    top = 0.8 + 5 * 0.9
    m = U(ms)
    for x in (4.0, 11.0, 18.0):
        for y in (3.5, W - 3.5):
            m = D(m, C(x, y, top - 0.5, top + 1, 0.4, 16, 0.9))
    return m


@solid
def grizzly_set():
    """A set of grizzly bars on blocking: tapered T-section bars side by side with their bolting lugs and the
    two cross beams they bolt to."""
    L, n = 30.0, 6
    ms = [B(4.0, 0, 0, 6.0, 15.0, 1.6), B(L - 6.0, 0, 0, L - 4.0, 15.0, 1.6)]
    for i in range(n):
        y = 1.2 + i * 2.5
        ms.append(M.hull_points([(x, y + dy, 1.6 - EPS) for x in (0.0, L) for dy in (-0.9, 0.9)] +
                                [(x, y + dy, 4.0) for x in (0.0, L) for dy in (-0.45, 0.45)]))
        for x in (5.0, L - 5.0):
            ms.append(hexz(x, y, 4.0, 0.32, 0.2))
    return U(ms)


# ================================================================== registry
def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


_MT = ["mining", "mine scene", "heavy equipment"]

ENTRIES = [
    entry("dumpbody", "L", "Haul Truck Body Load", 1,
          "A big haul truck's dump body shipped in sections, for a 53 ft flatcar: the floor with its V'd plate, ribs, body "
          "pivots and hoist pads lying on its back on blocking, the two ribbed side panels with their top rails and liner "
          "bolt rows, and the cab canopy with its ribs. Parts, not a truck: how the bodies really travel to the mine.",
          [_p("Body-floor", body_floor, "Sunflower Yellow", 1), _p("Body-side", body_side, "Sunflower Yellow", 2),
           _p("Body-canopy", body_canopy, "Sunflower Yellow", 1), _p("Blocking", body_blocking, "Cocoa Brown", 3)],
          "21.99", "HO Scale Haul Truck Dump Body Sections | Mining Truck Body Flatcar Load | Printed in Color | 1:87",
          ["haul truck", "dump body", "mining truck", "mine load", "heavy equipment", "open pit mine", "mining",
           "quarry", "ho scale load"],
          _x("HO Scale Mining Haul Truck Dump Body Sections Flatcar Load 1:87 Printed", "a 53 ft flatcar",
             "Modern (1980s-present)", "Yellow, Brown"), scene=scene_dumpbody,
          assembly=["Glue the blocking across the deck, the floor on it ribs up, the sides on the floor and the canopy where it fits."]),
    entry("dragline", "L", "Dragline Bucket Load", 1,
          "A dragline bucket on a 50 ft flatcar with two coils of drag chain: the tub with its ribbed sides and top rails, "
          "the cutting lip with seven teeth, the arch across the mouth, the drag chain lugs and the dump block lug; the "
          "chain in big links, flat and on edge.",
          [_p("Dragline-bucket", dragline_bucket, "Sunflower Yellow", 1), _p("Drag-chain", drag_chain, "Iron Gray Metallic", 2)],
          "22.99", "HO Scale Dragline Bucket with Drag Chain | Strip Mine Flatcar Load | Printed in Color | 1:87",
          ["dragline", "dragline bucket", "strip mine", "coal mine", "mining", "heavy equipment", "mine load",
           "excavation", "ho scale load"],
          _x("HO Scale Dragline Bucket with Drag Chain Strip Mine Flatcar Load 1:87", "a 50 ft flatcar",
             "Transition / Modern (1950s-present)", "Yellow, Iron Gray"), scene=scene_dragline),
    entry("dipper", "L", "Shovel Dipper Load", 1,
          "A rope shovel's dipper standing on its door, with a crate of spare teeth, for a 40 ft flatcar: the box tapering "
          "to its lip, nine teeth with their adapters, side wear plates, handle lugs and padlock, the latch bar; twelve "
          "spare teeth on their adapters in an open crate.",
          [_p("Shovel-dipper", shovel_dipper, "Sunflower Yellow", 1),
           _p("Teeth-crate", dipper_teeth_crate, "Caramel", 1, (1.0, "Iron Gray Metallic"))],
          "21.99", "HO Scale Mining Shovel Dipper and Teeth Crate | Open Pit Mine Flatcar Load | Printed | 1:87",
          ["shovel dipper", "mining shovel", "open pit mine", "mining", "heavy equipment", "mine load", "quarry",
           "excavator part", "ho scale load"],
          _x("HO Scale Mining Shovel Dipper and Spare Teeth Crate Flatcar Load 1:87", "a 40 ft flatcar",
             "Transition / Modern (1950s-present)", "Yellow, Tan, Gray"), scene=scene_dipper),
    entry("hoistdrum", "L", "Mine Hoist Drum Load", 1,
          "A double-drum mine hoist's drum for a 53 ft flatcar: two grooved drums, the brake paths, the clutch ring and the "
          "shaft with its couplings, lying on timbers, with the two main bearing pedestals (split caps, sole plates and "
          "bolts). The drum prints in halves so every groove is crisp.",
          [_p("Hoist-drum-half-A", hoist_drum_half_a, "Iron Gray Metallic", 1, None, "prints on its joint face"),
           _p("Hoist-drum-half-B", hoist_drum_half_b, "Iron Gray Metallic", 1, None, "prints on its joint face"),
           _p("Bearing-pedestal", hoist_pedestal, "Gray", 2),
           _p("Timber", lambda: timber_y(-14.0, 14.0, 0, 0, 2.4, 2.0), "Cocoa Brown", 4)],
          "22.99", "HO Scale Mine Hoist Drum and Bearing Pedestals | Headframe Hoist Flatcar Load | 1:87",
          ["mine hoist", "hoist drum", "headframe", "underground mine", "mining", "mine load", "industrial load",
           "heavy load", "ho scale load"],
          _x("HO Scale Mine Hoist Drum and Bearing Pedestals Flatcar Load 1:87 Printed", "a 53 ft flatcar",
             "Any (1900s-present)", "Iron Gray, Gray, Brown"), scene=scene_hoistdrum,
          assembly=["Glue the drum's halves together.", "Lay it on two pairs of timbers; set the pedestals at one end."]),
    entry("ballmill", "L", "Ball Mill Shell Load", 1,
          "A 10 ft ball mill for a 60 ft flatcar: the shell with its liner bolt rows, two manholes, end flanges and the "
          "girth-gear mounting flange, the heads with their trunnions, lying in two timber saddles. Prints in halves.",
          [_p("Mill-half-A", mill_half_a, "Mistletoe Green", 1, None, "prints on its joint face"),
           _p("Mill-half-B", mill_half_b, "Mistletoe Green", 1, None, "prints on its joint face"),
           _p("Mill-saddle", mill_saddle, "Cocoa Brown", 2)],
          "21.99", "HO Scale Ball Mill Shell with Trunnions | Ore Concentrator Flatcar Load | Printed | 1:87",
          ["ball mill", "grinding mill", "concentrator", "ore mill", "mining", "mine load", "industrial load",
           "heavy load", "ho scale load"],
          _x("HO Scale Ball Mill Shell with Trunnions Ore Concentrator Flatcar Load 1:87", "a 60 ft flatcar",
             "Any (1920s-present)", "Green, Brown"), scene=scene_ballmill,
          assembly=["Glue the halves together.", "Glue the saddles across the deck and lay the mill in them."]),
    entry("flotation", "L", "Flotation Cell Load", 1,
          "Two flotation cells for a 53 ft flatcar, each on timbers: the square tank with stiffener bands and launders on two "
          "sides, the bridge across the top with the agitator's bearing housing, motor and belt guard, the rail, the air pipe "
          "and the dart valve box.",
          [_p("Flotation-cell", flotation_cell, "Light Gray", 2),
           _p("Timber", lambda: timber_y(-12.0, 12.0, 0, 0, 1.6, 1.6), "Cocoa Brown", 4)],
          "21.99", "HO Scale Flotation Cells 2 pc | Ore Concentrator Mill Equipment | Flatcar Load | Printed | 1:87",
          ["flotation cell", "concentrator", "ore mill", "mining", "mine load", "copper mine", "industrial load",
           "mill equipment", "ho scale load"],
          _x("HO Scale Flotation Cells 2 pc Ore Concentrator Equipment Flatcar Load 1:87", "a 53 ft flatcar",
             "Transition / Modern (1950s-present)", "Gray, Brown"), scene=scene_flotation),
    entry("vibscreen", "L", "Vibrating Screen Load", 1,
          "A double-deck vibrating screen on its four spring mounts, for a 53 ft flatcar: the bolted side plates with their "
          "stiffeners and bolt rows, the cross tubes, both decks of screen panels, the exciter with its guard, the feed box.",
          [_p("Vibrating-screen", vibrating_screen, "Black", 1, (ZB0 + 2.0, "Sunflower Yellow"))],
          "19.99", "HO Scale Vibrating Screen | Quarry Aggregate Mine Screening Plant | Flatcar Load | 1:87",
          ["vibrating screen", "quarry", "aggregate", "gravel pit", "mining", "mine load", "screening plant",
           "crusher plant", "ho scale load"],
          _x("HO Scale Vibrating Screen Quarry Aggregate Screening Plant Flatcar Load 1:87", "a 53 ft flatcar",
             "Transition / Modern (1950s-present)", "Yellow, Black"), scene=scene_vibscreen),
    entry("ventfan", "L", "Mine Ventilation Fan Load", 1,
          "An axial mine ventilation fan on its skid, for a 53 ft flatcar: the inlet bell, the flanged housing with the motor "
          "nacelle and its struts in the inlet, the long diffuser cone, the inspection door and junction box.",
          [_p("Vent-fan", vent_fan, "Iron Gray Metallic", 1, (1.6, "Mistletoe Green"))],
          "19.99", "HO Scale Mine Ventilation Fan on Skid | Underground Mine Axial Fan | Flatcar Load | 1:87",
          ["mine fan", "ventilation fan", "underground mine", "coal mine", "mining", "mine load", "industrial load",
           "axial fan", "ho scale load"],
          _x("HO Scale Underground Mine Ventilation Axial Fan on Skid Flatcar Load 1:87", "a 53 ft flatcar",
             "Transition / Modern (1950s-present)", "Green, Gray"), scene=scene_ventfan),
    entry("refuge", "L", "Mine Refuge Chamber Load", 1,
          "An underground refuge chamber on its skid, for a 53 ft flatcar: the ribbed steel body, the airlock door with its "
          "window and latch, the breathing-air cylinder rack, the scrubber vents, the beacon and tow eyes.",
          [_p("Refuge-chamber", refuge_chamber, "Iron Gray Metallic", 1, (1.4, "Sunflower Yellow"))],
          "18.99", "HO Scale Mine Refuge Chamber | Underground Mine Safety Shelter on Skid | Flatcar Load | 1:87",
          ["refuge chamber", "mine rescue", "underground mine", "coal mine", "mining", "mine load", "safety",
           "industrial load", "ho scale load"],
          _x("HO Scale Underground Mine Refuge Chamber on Skid Flatcar Load 1:87 Printed", "a 53 ft flatcar",
             "Modern (2000s-present)", "Yellow, Gray"), scene=scene_refuge),
    entry("wheelmotor", "L", "Haul Truck Wheel Motor Load", 2,
          "Two haul truck wheel motors with their planetary drives, standing on yellow fixtures, for a 40 ft flatcar: the "
          "motor frame with its cooling ports, the bolted mounting flange, the brake disc and caliper, the planetary "
          "housing's bolt circle and hub.",
          [_p("Wheel-motor", wheel_motor, "Sunflower Yellow", 2, (1.6, "Iron Gray Metallic"))],
          "17.99", "HO Scale Haul Truck Wheel Motors 2 pc | Mining Truck Drive Parts | Flatcar Load | 1:87",
          ["wheel motor", "haul truck", "mining truck", "mining", "mine load", "heavy equipment", "open pit mine",
           "machinery load", "ho scale load"],
          _x("HO Scale Mining Haul Truck Wheel Motors 2 pc on Fixtures Flatcar Load 1:87", "a 40 ft flatcar",
             "Modern (1970s-present)", "Gray, Yellow"), scene=scene_wheelmotor),
    entry("headframe", "S", "Steel Mine Headframe", 1,
          "A steel mine headframe about 33 ft tall over its concrete collar: four braced legs, the two backstay legs leaning "
          "toward the hoist house, the sheave deck with two spoked sheave wheels, the ladder and landings, the dump chute.",
          [_p("Headframe", headframe, "Light Gray", 1, (2.4, "Iron Gray Metallic"), "prints standing; brim recommended")],
          "24.99", "HO Scale Steel Mine Headframe | Shaft Head Frame with Sheave Wheels | Mine Scenery | 1:87",
          ["mine headframe", "headframe", "mine shaft", "underground mine", "mining town", "coal mine", "gold mine",
           "mine scenery", "ho scenery"],
          _x("HO Scale Steel Mine Headframe with Sheave Wheels Shaft Collar Scenery 1:87", "scenery (46 x 32 mm base, 100 mm tall)",
             "Any (1900s-present)", "Steel Gray, Concrete")),
    entry("orebin", "S", "Ore Loadout Bin", 1,
          "An ore loadout bin on four braced legs, tall enough for a car to pass under: the bin with plate stiffeners, the "
          "hopper bottom and gate, the roof with its feed hatch, the ladder. Prints upside down on its roof, so the hopper "
          "comes out clean.",
          [_p("Ore-bin", ore_bin, "Iron Gray Metallic", 1, None, "prints upside down on its roof")],
          "21.99", "HO Scale Ore Loadout Bin | Steel Hopper Bin on Legs for Ore Cars | Mine Scenery | 1:87",
          ["ore bin", "loadout bin", "ore loader", "mining", "mine scenery", "hopper bin", "coal mine", "mining town",
           "ho scenery"],
          _x("HO Scale Steel Ore Loadout Bin on Legs Hopper Gate Mine Scenery 1:87", "scenery (spans one track)",
             "Any (1920s-present)", "Iron Gray"), scene=scene_orebin),
    entry("magazine", "S", "Powder Magazine", 1,
          "A mine's explosives magazine: the steel box with its hipped roof, heavy door with hasp hood, two screened vents, "
          "the earth berm round three sides, and the warning board on its posts.",
          [_p("Powder-magazine", powder_magazine, "Desert Tan", 1, (0.8, "Iron Gray Metallic"))],
          "15.99", "HO Scale Powder Magazine | Mine Explosives Storage with Earth Berm | Mine Scenery | 1:87",
          ["powder magazine", "explosives", "mining", "mine scenery", "quarry", "mining town", "coal mine", "gold mine",
           "ho scenery"],
          _x("HO Scale Mine Powder Magazine Explosives Storage Earth Berm Scenery 1:87", "scenery (48 x 40 mm)",
             "Any (1900s-present)", "Gray, Tan")),
    entry("portal", "S", "Mine Adit Portal", 1,
          "A timbered mine portal in a rock face: the hillside with its ledges, the portal set (posts, cap, collar board "
          "and lagging), the dark opening with track coming out on ties, the portal sign board and a waste rock spill.",
          [_p("Adit-portal", adit_portal, "Gray", 1)],
          "18.99", "HO Scale Mine Portal | Timbered Adit Entrance in Rock Face with Track | Mine Scenery | 1:87",
          ["mine portal", "mine entrance", "adit", "gold mine", "coal mine", "mining town", "narrow gauge",
           "mine scenery", "ho scenery"],
          _x("HO Scale Timbered Mine Portal Adit Entrance Rock Face with Track Scenery 1:87", "scenery (60 x 50 mm)",
             "Any (1880s-present)", "Rock Gray")),
    entry("shaftcollar", "S", "Mine Shaft Collar and Cage", 1,
          "The top of a mine shaft: the concrete collar with its two-compartment shaft, steel sets and guides, the cage at "
          "the landing with its gate bars and bonnet, the guide header, landing rails, the signal bell box and the car stop "
          "on the landing track. Sets under a headframe.",
          [_p("Shaft-collar", shaft_collar, "Light Gray", 1, (3.0, "Iron Gray Metallic"))],
          "17.99", "HO Scale Mine Shaft Collar and Cage | Shaft Landing with Guides and Gate | Mine Scenery | 1:87",
          ["mine shaft", "mine cage", "headframe", "underground mine", "mining town", "coal mine", "gold mine",
           "mine scenery", "ho scenery"],
          _x("HO Scale Mine Shaft Collar Cage Landing Guides Gate Mine Scenery 1:87", "scenery (46 x 36 mm)",
             "Any (1900s-present)", "Concrete, Iron Gray")),
    entry("coreboxes", "D", "Core Box Pallets", 2,
          "Three pallets of drill core trays, five trays high, the top tray open with five rows of core in its channels, "
          "broken lengths and all, the tray ends with their handholds. For an exploration camp or a mine office yard.",
          [_p("Core-tray-stack", core_tray_stack, "Caramel", 3, (inch(5.5) + 5 * 0.9 + 0.4, "Gray"))],
          "11.99", "HO Scale Drill Core Box Pallets 3 pc | Mine Exploration Core Trays | Detail Parts | 1:87",
          ["drill core", "core boxes", "mining", "exploration", "mine details", "geology", "mining town", "ho details",
           "mine scene"],
          _x("HO Scale Drill Core Box Pallets 3 pc Mine Exploration Core Trays Detail 1:87", "detail parts",
             "Any (1950s-present)", "Tan, Gray"), scene=scene_coreboxes),
    entry("cribbing", "D", "Mine Timber Stacks", 2,
          "Mine timber for the yard: two cribbed stacks of square timbers, a banded bundle of round props on skids showing "
          "every prop end, and a bundle of rough lagging boards on stickers.",
          [_p("Crib-stack", crib_stack, "Caramel", 2), _p("Prop-bundle", prop_bundle, "Caramel", 1),
           _p("Lagging-bundle", lagging_bundle, "Caramel", 1)],
          "11.99", "HO Scale Mine Timber Stacks 4 pc | Cribbing, Props, Lagging | Mine Yard Detail Parts | 1:87",
          ["mine timbers", "cribbing", "lumber pile", "mining", "mine details", "mining town", "coal mine",
           "ho details", "mine scene"],
          _x("HO Scale Mine Timber Stacks Cribbing Props Lagging Mine Yard Detail 1:87", "detail parts",
             "Any (1880s-present)", "Tan")),
    entry("rockbolts", "D", "Rock Bolt and Mesh Pallets", 2,
          "Ground-support supplies for an underground mine: a banded bundle of rock bolts on a pallet with a box of plates, a "
          "stack of welded mesh sheets on dunnage with the top sheet's grid open, and a pallet of resin cartridge cartons.",
          [_p("Rock-bolt-bundle", bolt_bundle, "Caramel", 1, (inch(5.5), "Iron Gray Metallic")),
           _p("Mesh-stack", mesh_stack, "Cocoa Brown", 1, (0.8, "Silver")),
           _p("Resin-cartons", resin_cartridge_boxes, "Caramel", 1, (inch(5.5), "Desert Tan"))],
          "11.99", "HO Scale Rock Bolts, Mesh Sheets, Cartons | Underground Mine Supplies | Detail Parts | 1:87",
          ["rock bolts", "mine supplies", "mining", "mine details", "underground mine", "pallet load", "ho details",
           "loading dock", "mine scene"],
          _x("HO Scale Rock Bolt Bundle Mesh Sheets Cartons Mine Supplies Detail 1:87", "detail parts",
             "Modern (1970s-present)", "Gray, Silver, Tan")),
    entry("trailcable", "D", "Trailing Cable Reel and Sleds", 2,
          "Mine power cable gear: a big trailing cable reel lying on its flange on timbers, the cable's turns showing, and "
          "two cable sleds with the loop coiled on them and the splice box bolted down.",
          [_p("Cable-reel", cable_reel, "Caramel", 1, (2.2, "Black")), _p("Cable-sled", cable_sled, "Sunflower Yellow", 2, (1.2, "Black"))],
          "12.99", "HO Scale Mine Trailing Cable Reel and Cable Sleds | Mine Power Cable | Detail Parts | 1:87",
          ["cable reel", "mine cable", "mining", "mine details", "open pit mine", "coal mine", "ho details",
           "industrial detail", "mine scene"],
          _x("HO Scale Mine Trailing Cable Reel and Cable Sleds Detail Parts 1:87", "detail parts",
             "Modern (1960s-present)", "Tan, Black, Yellow")),
    entry("liners", "D", "Wear Liners and Grizzly Bars", 2,
          "Crusher and chute wear parts: two stacks of wear liner plates with their countersunk bolt holes, and a set of "
          "tapered grizzly bars bolted to their cross beams on blocking.",
          [_p("Liner-stack", liner_stack, "Iron Gray Metallic", 2), _p("Grizzly-set", grizzly_set, "Iron Gray Metallic", 1)],
          "10.99", "HO Scale Wear Liner Plates and Grizzly Bars | Crusher Chute Wear Parts | Detail Parts | 1:87",
          ["wear liners", "grizzly", "crusher parts", "quarry", "mining", "mine details", "steel plates", "ho details",
           "mine scene"],
          _x("HO Scale Wear Liner Plates and Grizzly Bars Crusher Wear Parts Detail 1:87", "detail parts",
             "Any (1920s-present)", "Iron Gray")),
]
