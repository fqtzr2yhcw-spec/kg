"""Fine-detail series: aerospace. Aircraft parts as they travel by rail (fuselage barrels, wing and tail panels
in fixtures, engines on stands and in cans, landing gear, rotor parts, flight-control surfaces), airfield
scenery (tower, beacon, fuel farm, radar, VOR) and flight-line detail packs. No whole aircraft. For the
0.2 mm nozzle."""
import math

import numpy as np
from manifold3d import Manifold as M

from .kit import (B, Bc, C, CX, CY, D, EPS, U, bar, cs, door_x, door_y, ext_x, ext_y, ext_z, flange_z, ft, girth_x,
                  handrail, hcyl_x, hcyl_y, keel_cs, ladder, louvres_x, louvres_y, rev, rev_x, stairs, tank_x, timber_y,
                  tire_flat)
from .base import _p, car, entry, piece as solid, put


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


def _cradle_y(x, W, h, r, zc, t=2.0):
    """A shipping cradle across y at x: a plate frame whose top is a saddle of radius r about zc."""
    m = B(x - t / 2, -W / 2, 0, x + t / 2, W / 2, h)
    m = D(m, CX(x - t, x + t, 0, zc, r, 64))
    return U(m, B(x - t / 2 - 1.0, -W / 2, 0, x + t / 2 + 1.0, W / 2, 0.8))


def _shell_x(x0, x1, zc, R, t=0.8, seg=96):
    """A thin round shell (a fuselage barrel) along x, open at both ends, with a 45 degree keel under it."""
    outer = hcyl_x(x0, x1, 0, zc, R, zc - R - 0.4, seg)
    return D(outer, CX(x0 - 1, x1 + 1, 0, zc, R - t, seg))


# ================================================================== 1. fuselage barrel section
@solid
def fuselage_barrel():
    """A narrow-body fuselage barrel section in its cradles: the skin with its lap joints, the window belt both
    sides with the frames showing round the open ends, the floor beam line, the door surround on one side, the
    antenna blisters on top."""
    L, R = 48.0, 11.0
    zc = R + 2.6
    ms = [_shell_x(0.0, L, zc, R, 0.8)]
    for x in np.arange(1.0, L - 0.5, 3.0):                             # frames inside the ends
        if x < 4 or x > L - 4:
            ms.append(D(CX(x, x + 0.6, 0, zc, R - 0.6, 96), CX(x - 1, x + 2, 0, zc, R - 1.6, 96)).trim_by_plane((0, 0, 1), zc - R + 0.6))
    ms.append(B(0.0, -R + 1.0, zc - 3.2, L, R - 1.0, zc - 2.6))          # floor
    m = U(ms)
    for x in np.arange(3.0, L - 2.0, 2.6):
        for o in (-1, 1):
            m = D(m, Bc(x, o * (R + 0.2), zc + 2.4, 1.1, 0.6, 1.6))
    for x in (12.0, 30.0):                                            # lap joints: raised rings
        m = m + D(girth_x(x, 0, zc, R, 0.3, 0.1, zc - R - 0.4), CX(x - 1, x + 1, 0, zc, R - 0.4, 96))
    m = m + D(B(20.0, -R - 0.15, zc - 1.0, 26.0, -R + 1.0, zc + 7.0), B(20.6, -R - 1, zc - 0.4, 25.4, -R + 0.15 - 0.0, zc + 6.4))
    for x in (16.0, 34.0):
        m = m + M.hull_points([(x + dx, dy, zc + R - 0.4) for dx in (-1.6, 1.6) for dy in (-0.6, 0.6)] + [(x, 0, zc + R + 0.8)])
    for x in (8.0, L - 8.0):
        m = m + _cradle_y(x, 2 * R + 4.0, zc - 3.0, R, zc, 4.0)
    return m


def scene_fuselage():
    s, zd, L = car(60.0)
    put(s, fuselage_barrel(), "White", None, 50.0, 0, zd)
    put(s, fuselage_barrel(), "White", None, 150.0, 0, zd)
    return s


# ================================================================== 2. wing panel in its fixture
@solid
def wing_fixture():
    """An outer wing panel standing on its leading edge in a shipping fixture: the tapered wing with its spar
    caps showing at the root, the flap track fairings on the lower skin, the wingtip, the fixture's A-frames with
    their saddles and the base."""
    L = 64.0
    ms = [B(0, -6.0, 0, L, 6.0, 1.0)]
    for x in (8.0, 32.0, 56.0):                                       # A-frames
        ms.append(ext_x([(-6.0, 1.0 - EPS), (6.0, 1.0 - EPS), (1.6, 9.0), (-1.6, 9.0)], x - 0.6, x + 0.6))
    chord0, chord1 = 18.0, 8.0
    t0, t1 = 2.4, 1.0
    pts = []
    for x in (0.0, L):
        c = chord0 + (chord1 - chord0) * x / L
        t = t0 + (t1 - t0) * x / L
        z0 = 3.0
        pts += [(x, 0.0, z0), (x, -t / 2, z0 + c * 0.25), (x, t / 2, z0 + c * 0.25), (x, -t * 0.3, z0 + c), (x, t * 0.3, z0 + c)]
    wing = M.hull_points(pts)
    ms.append(wing)
    for x in (8.0, 32.0, 56.0):                                       # saddles under the leading edge
        ms.append(ext_x([(-2.0, 1.0 - EPS), (2.0, 1.0 - EPS), (0.8, 4.0), (-0.8, 4.0)], x - 0.9, x + 0.9))
    for x in (14.0, 26.0, 38.0):                                      # flap track fairings
        c = chord0 + (chord1 - chord0) * x / L
        t = t0 + (t1 - t0) * x / L
        ms.append(M.hull_points([(x + dx, -t * 0.3, 3.0 + c * 0.55) for dx in (-0.5, 0.5)] +
                                [(x + dx, -t * 0.3 - 0.0, 3.0 + c * 1.05) for dx in (-0.5, 0.5)] +
                                [(x, -t * 0.3 - 1.4, 3.0 + c * 0.95)]))
    return U(ms)


def scene_wing():
    s, zd, L = car(68.0)
    put(s, wing_fixture(), "Light Gray", None, L / 2 - 5.0, -6.5, zd)
    put(s, wing_fixture(), "Light Gray", None, L / 2 + 5.0, 6.5, zd, rz=180)
    return s


# ================================================================== 3. turbofan on its transport stand
def _fan_engine(x0, zc, L=30.0, R=7.0):
    """A turbofan without its cowls: the fan case, the core with its cases and plumbing, the exhaust cone;
    along +x from x0 at height zc."""
    prof = [(0.0, 0.0), (R, 0.0), (R, 8.0), (R * 0.62, 10.0), (R * 0.55, 20.0), (R * 0.45, 26.0), (R * 0.3, L), (0.0, L)]
    m = rev_x(prof, x0, 0, zc, 72)
    ms = [m]
    for t in (1.0, 4.0, 7.0):
        ms.append(girth_x(x0 + t, 0, zc, R, 0.4, 0.25))
    for t in (12.0, 15.0, 18.0, 22.0):
        r = R * (0.62 + (0.55 - 0.62) * (t - 10.0) / 10.0) if t < 20 else R * 0.55
        ms.append(girth_x(x0 + t, 0, zc, r, 0.5, 0.3))
    ms.append(bar((x0 + 10.0, R * 0.62, zc + 1.0), (x0 + 22.0, R * 0.52, zc + 1.0), 0.5))      # plumbing
    ms.append(bar((x0 + 10.0, -R * 0.62, zc + 2.0), (x0 + 22.0, -R * 0.52, zc + 2.0), 0.5))
    ms.append(Bc(x0 + 13.0, 0, 1.2 - EPS, 5.0, 3.0, zc - R * 0.62 + 0.4 - 1.2))   # gearbox on its stand pad
    return U(ms)


@solid
def turbofan_stand():
    """A turbofan on its transport stand: the engine without cowls, its fan case, core, plumbing and gearbox; the
    stand's cradle with the front and rear mount yokes, the frame and the shock mounts."""
    zc = 11.0
    ms = [B(-2.0, -7.0, 0, 34.0, 7.0, 1.2)]
    for x in (0.5, 27.5):
        ms.append(Bc(x, 0, 1.2 - EPS, 3.0, 12.0, 1.0))
    eng = _fan_engine(0.0, zc)
    ms.append(eng)
    ms.append(M.hull_points([(x, y, z) for x in (0.4, 7.6) for y in (-4.0, 4.0) for z in (1.2 - EPS,)] + [(x, y, zc - 6.0) for x in (0.4, 7.6) for y in (-2.0, 2.0)]))
    ms.append(M.hull_points([(x, y, z) for x in (17.0, 24.0) for y in (-4.0, 4.0) for z in (1.2 - EPS,)] + [(x, y, zc - 3.6) for x in (17.0, 24.0) for y in (-1.6, 1.6)]))
    ms.append(B(-2.0, -7.0, 1.2 - EPS, 34.0, -5.8, 2.2))
    ms.append(B(-2.0, 5.8, 1.2 - EPS, 34.0, 7.0, 2.2))
    for x in (1.0, 31.0):
        for y in (-6.4, 6.4):
            ms.append(C(x, y, 2.2 - EPS, 3.0, 0.7, 12))
    return U(ms)


def scene_turbofan():
    s, zd, L = car(40.0)
    put(s, turbofan_stand(), "Silver", None, 40.0, 0, zd)
    put(s, turbofan_stand(), "Silver", None, 100.0, 0, zd)
    return s


# ================================================================== 4. vertical tail in its cradle
@solid
def vertical_tail():
    """A vertical stabilizer lying in its cradle: the swept fin with its rudder hinge line and balance tabs, the
    root fittings, the tip cap, the cradle's three padded saddles."""
    ms = [B(0, -13.0, 0, 50.0, 21.0, 1.0)]
    root, tip, span, sweep = 32.0, 12.0, 40.0, 18.0
    t0, t1 = 3.0, 1.4
    z0 = 3.0
    # the fin lies on its side: span along x, chord along y, thickness up
    fin = M.hull_points([(s, c - 0.0, z0 + tt) for s, c0, c1, th in ((0.0, 0.0, root, t0), (span, sweep, sweep + tip, t1))
                         for c in (c0, c1) for tt in (0.0, th * (0.4 if c == c1 else 0.8))] +
                        [(s, (c0 + c1) * 0.4, z0 + th) for s, c0, c1, th in ((0.0, 0.0, root, t0), (span, sweep, sweep + tip, t1))])
    fin = fin.translate([4.0, -12.0, 0])
    ms.append(fin)
    for x in (8.0, 22.0, 38.0):
        ms.append(Bc(x, 4.0, 1.0 - EPS, 3.0, 32.0, 2.0 + EPS))
    for k in range(3):
        ms.append(Bc(4.0 - 1.2, -12.0 + 6.0 + k * 9.0, 1.0 - EPS, 2.4, 2.0, 3.0))
    return U(ms)


def scene_vtail():
    s, zd, L = car(53.0)
    put(s, vertical_tail(), "White", None, L / 2, 0, zd)
    return s


# ================================================================== 5. nose section
@solid
def nose_section():
    """An airliner nose and cockpit section on its cradle: the nose with its radome joint, the cockpit windows
    with their frames, the forward door surround and the nose gear well's doors, the open aft end with its
    frames."""
    L, R = 34.0, 11.0
    zc = R + 2.6
    prof = [(0.0, 0.0)] + [(R * math.sin(a), R * 1.6 * (1 - math.cos(a))) for a in np.linspace(0.12, math.pi / 2, 16)] + [(R, L), (0.0, L)]
    m = rev_x([(r, t) for r, t in prof], 0.0, 0, zc, 96)
    m = D(m, CX(10.0, L + 1, 0, zc, R - 0.8, 96))
    k = keel_cs(0, zc, R, zc - R - 0.4)
    m = m + M.extrude(k, L - 12.0).transform(np.array([[0, 0, 1, 12.0], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    m = D(m, D(CX(5.85, 6.15, 0, zc, R + 1, 96), CX(5.0, 7.0, 0, zc, R * 0.72, 96)))   # the radome joint
    for k2 in range(-2, 3):                                           # cockpit windows
        a = math.radians(90 + k2 * 22)
        y, z = R * 0.92 * math.cos(a), zc + R * 0.92 * math.sin(a) - 1.4
        m = D(m, Bc(13.0, y, z, 2.6, 1.6, 1.4).translate([0, 0, 0]))
    m = m + D(B(20.0, -R - 0.15, zc - 1.0, 26.0, -R + 1.0, zc + 7.0), B(20.6, -R - 1, zc - 0.4, 25.4, -R + 0.15, zc + 6.4))
    m = m + B(8.0, -1.6, zc - R * 0.95, 16.0, 1.6, zc - R * 0.85)
    for x in (12.0, 30.0):
        m = m + _cradle_y(x, 2 * R + 4.0, zc - 3.0, R, zc, 3.0)
    return m


def scene_nosesection():
    s, zd, L = car(50.0)
    put(s, nose_section(), "White", None, 50.0, 0, zd)
    put(s, nose_section(), "White", None, 120.0, 0, zd)
    return s


# ================================================================== 6. helicopter rotor parts
@solid
def rotor_blade_crate():
    """A long crate for helicopter rotor blades, its lid off: four blades lying in their foam cut-outs, the blade
    root fittings at one end, the crate's battens and skids."""
    L, W, H = 56.0, 12.0, 4.0
    ms = [B(0, 0, 0.8, L, W, 0.8 + H)]
    for x in np.linspace(3.0, L - 3.0, 5):
        ms.append(B(x - 1.0, -0.4, 0, x + 1.0, W + 0.4, 0.8 + EPS))
    m = U(ms)
    m = D(m, B(1.0, 1.0, 0.8 + 1.4, L - 1.0, W - 1.0, 0.8 + H + 1))
    for k in range(4):
        y = 1.8 + k * 2.6
        m = m + ext_x([(y - 1.0, 0.8 + 1.4 - EPS), (y + 1.0, 0.8 + 1.4 - EPS), (y + 1.0, 0.8 + 1.8), (y - 0.2, 0.8 + 2.4), (y - 1.0, 0.8 + 2.0)], 3.0, L - 2.0)
        m = m + Bc(4.0, y, 0.8 + 1.4 - EPS, 2.0, 1.8, 1.6)
    for x in np.linspace(0.0, L - 0.6, 8):
        m = m + B(x, -0.3, 0.8, x + 0.6, 0.0 + EPS, 0.8 + H)
    return m


@solid
def main_gearbox():
    """A helicopter main gearbox on its shipping base: the gear case with its ribs, the mast stub and swashplate,
    the input quills, the oil cooler fan housing, the mount feet."""
    ms = [Bc(0, 0, 0, 14.0, 12.0, 1.0)]
    ms.append(rev([(0, 0), (5.0, 0), (5.4, 3.0), (4.0, 7.0), (2.0, 8.0), (0, 8.0)], 48).translate([0, 0, 1.0 - EPS]))
    for a in range(0, 360, 45):
        r = math.radians(a)
        ms.append(Bc(4.6 * math.cos(r), 4.6 * math.sin(r), 1.0 - EPS, 0.6, 0.6, 3.4).rotate([0, 0, 0]))
    ms.append(C(0, 0, 9.0 - EPS, 13.0, 1.2, 24))                        # mast stub
    ms.append(C(0, 0, 9.4, 10.2, 3.0, 32, 2.6))                        # swashplate
    ms.append(C(0, 0, 8.6, 9.4 + EPS, 2.0, 24, 3.0))
    for y in (-1.6, 1.6):                                             # input quills
        ms.append(hcyl_x(5.0, 8.0, y, 3.4, 1.0, 1.0 - EPS))
    ms.append(hcyl_x(-8.0, -4.6, 0, 4.0, 2.2, 1.0 - EPS))               # oil cooler
    return U(ms)


@solid
def rotor_head():
    """A rotor head on a pallet: the hub with four blade grips and their dampers, the pitch links, the mast nut."""
    ms = [B(-7.0, -7.0, 0, 7.0, 7.0, 1.0)]
    ms.append(C(0, 0, 1.0 - EPS, 3.0, 2.4, 32))
    ms.append(C(0, 0, 3.0 - EPS, 4.4, 3.2, 32))
    for a in (0, 90, 180, 270):
        r = math.radians(a)
        c, s = math.cos(r), math.sin(r)
        ms.append(bar((2.6 * c, 2.6 * s, 3.7), (6.4 * c, 6.4 * s, 3.7), 1.6))
        ms.append(Bc(6.0 * c, 6.0 * s, 1.0 - EPS, 1.6, 1.6, 2.2))
        ms.append(bar((3.0 * c - 1.4 * s, 3.0 * s + 1.4 * c, 1.0), (5.0 * c - 1.4 * s, 5.0 * s + 1.4 * c, 3.2), 0.5))
    ms.append(C(0, 0, 4.4 - EPS, 5.4, 1.4, 6))
    return U(ms)


def scene_rotorparts():
    s, zd, L = car(60.0)
    put(s, rotor_blade_crate(), "Caramel", None, 50.0, 0, zd)
    put(s, main_gearbox(), "Iron Gray Metallic", None, 120.0, 0, zd)
    put(s, rotor_head(), "Iron Gray Metallic", None, 160.0, 0, zd)
    return s


# ================================================================== 7. landing gear on stands
@solid
def main_gear():
    """A main landing gear leg on its transport stand: the shock strut with its chrome piston, the torque links,
    the side brace, the trunnion, the four-wheel bogie beam with its axles and brake stacks (wheels off), the
    stand's frame."""
    ms = [B(-10.0, -5.0, 0, 10.0, 5.0, 1.0)]
    ms.append(bar((-8.0, 0, 1.0), (8.0, 0, 1.0), 2.0))
    zb = 4.0
    ms.append(B(-7.0, -1.0, 1.0 - EPS, 7.0, 1.0, zb + 0.6))            # bogie beam on its rest
    for x in (-5.4, 5.4):
        ms.append(hcyl_y(-4.4, 4.4, x, zb, 0.7, 1.0 - EPS))
        for y in (-3.4, 3.4):
            ms.append(hcyl_y(y - 0.9, y + 0.9, x, zb, 1.6, 1.0 - EPS))
    ms.append(C(0, 0, zb - EPS, zb + 6.0, 1.2, 24))                    # piston
    ms.append(C(0, 0, zb + 6.0 - EPS, zb + 18.0, 1.8, 24))             # cylinder
    ms.append(bar((0.0, -1.4, zb + 1.0), (-1.6, -1.4, zb + 3.4), 0.6))  # torque links
    ms.append(bar((-1.6, -1.4, zb + 3.4), (0.0, -1.4, zb + 6.6), 0.6))
    ms.append(hcyl_y(-4.0, 4.0, 0, zb + 18.0, 1.2, zb + 16.0))         # trunnion
    ms.append(bar((0, 0, zb + 12.0), (-8.0, 0, 1.0), 1.0))              # side brace down to the stand
    return U(ms)


@solid
def nose_gear():
    """A nose gear leg on its stand: the strut with its steering collar, the two axles (wheels off), the drag
    brace, the stand."""
    ms = [B(-6.0, -4.0, 0, 6.0, 4.0, 1.0)]
    ms.append(hcyl_y(-3.0, 3.0, 0, 2.2, 0.7, 1.0 - EPS))
    for y in (-2.2, 2.2):
        ms.append(hcyl_y(y - 0.7, y + 0.7, 0, 2.2, 1.2, 1.0 - EPS))
    ms.append(C(0, 0, 2.2, 7.0, 1.0, 24))
    ms.append(C(0, 0, 7.0 - EPS, 15.0, 1.4, 24))
    ms.append(C(0, 0, 9.0, 10.4, 2.0, 24))
    ms.append(bar((0, 0, 14.0), (5.0, 0, 1.0), 0.8))
    ms.append(hcyl_y(-3.0, 3.0, 0, 15.0, 0.9, 13.6))
    return U(ms)


def scene_landinggear():
    s, zd, L = car(40.0)
    for x in (25.0, 60.0):
        put(s, main_gear(), "Light Gray", None, x, 0, zd)
    for x in (95.0, 120.0):
        put(s, nose_gear(), "Light Gray", None, x, 0, zd)
    return s


# ================================================================== 8. turboprops
@solid
def turboprop_stand():
    """A turboprop engine on its stand, prop off: the reduction gearbox with the prop shaft flange, the intake
    scoop under it, the engine with its exhaust stubs, the mount ring and struts, the stand."""
    zc = 8.0
    ms = [B(-2.0, -5.0, 0, 26.0, 5.0, 1.0)]
    prof = [(0.0, 0.0), (1.6, 0.0), (1.6, 0.8), (3.6, 1.4), (4.0, 5.0), (3.0, 7.0), (2.6, 22.0), (1.8, 24.0), (0.0, 24.0)]
    ms.append(rev_x(prof, 0.0, 0, zc, 64))
    k = keel_cs(0, zc, 2.6, 1.0 - EPS)
    ms.append(M.extrude(k, 16.0).transform(np.array([[0, 0, 1, 6.0], [1, 0, 0, 0], [0, 1, 0, 0]], float)))
    ms.append(hcyl_x(-1.0, 0.0 + EPS, 0, zc, 1.4))
    ms.append(Bc(3.5, 0, 1.0 - EPS, 3.0, 3.0, zc - 3.8 - 1.0 + 2 * EPS))      # the front support under the scoop
    ms.append(M.hull_points([(x, y, z) for x in (2.0, 5.0) for y in (-1.6, 1.6) for z in (zc - 3.8, zc - 2.0)] + [(1.6, 0, zc - 3.0)]))
    for y, o in ((-2.6, -1), (2.6, 1)):                               # exhaust stubs
        ms.append(M.hull_points([(x, y, z) for x in (8.0, 10.0) for z in (zc - 0.6, zc + 0.6)] +
                                [(x, y + o * 1.6, z) for x in (9.4, 11.0) for z in (zc - 0.4, zc + 0.4)]))
    ms.append(girth_x(12.0, 0, zc, 2.6, 1.0, 0.6, 1.0 - EPS))
    for x in (8.0, 20.0):                                             # cradles up to the engine
        ms.append(Bc(x, 0, 1.0 - EPS, 2.0, 6.0, zc - 2.0))
    return U(ms)


def scene_turboprops():
    s, zd, L = car(40.0)
    for x, y in ((35.0, -6.0), (35.0, 6.0), (100.0, -6.0), (100.0, 6.0)):
        put(s, turboprop_stand(), "Silver", None, x, y, zd)
    return s


# ================================================================== 9. engine shipping containers
@solid
def engine_can():
    """A jet engine shipping container on its cradle: the round can with its bolted mid flange, the end domes, the
    humidity indicator and breather, the lifting lugs, the cradle's base and saddles."""
    L, R = 40.0, 8.0
    zc = R + 2.4
    ms = [tank_x(0.0, L, 0, zc, R, 0.35, 0.0)]
    ms.append(girth_x(L / 2, 0, zc, R, 1.4, 0.5, 0.0))
    ms.append(girth_x(L / 2, 0, zc, R + 0.5, 0.3, 0.2, 0.0))
    for x in (8.0, L - 8.0):
        ms.append(girth_x(x, 0, zc, R, 0.5, 0.3, 0.0))
        ms.append(B(x - 2.0, -R - 1.0, 0, x + 2.0, R + 1.0, 0.8))
        ms.append(B(x - 1.2, -R - 0.4, 0.8 - EPS, x + 1.2, R + 0.4, zc - R * 0.3))
    ms.append(C(14.0, 0, zc + R - 0.4, zc + R + 0.8, 1.0, 16))
    ms.append(C(26.0, -2.0, zc + R - 0.5, zc + R + 1.0, 0.5, 12))
    for x in (12.0, L - 12.0):
        ms.append(D(B(x - 0.4, -1.2, zc + R - 0.4, x + 0.4, 1.2, zc + R + 1.8), CX(x - 1, x + 1, 0, zc + R + 1.0, 0.45, 12)))
    return U(ms)


def scene_enginecan():
    s, zd, L = car(53.0)
    put(s, engine_can(), "Marine Blue", None, 45.0, 0, zd)
    put(s, engine_can(), "Marine Blue", None, 120.0, 0, zd)
    return s


# ================================================================== 10. horizontal stabilizers
@solid
def hstab_rack():
    """Two horizontal stabilizer halves standing on their leading edges in a rack: the swept, tapered panels
    with elevator hinge lines, the root ribs with their fittings, the rack's posts and padded saddles."""
    span, root, tip, sweep = 34.0, 14.0, 6.0, 10.0
    ms = [B(-1.0, -9.0, 0, span + 4.0, 9.0, 1.0)]
    for k, y in enumerate((-4.0, 4.0)):
        t0, t1 = 1.8, 0.9
        pts = []
        for s_, c0, c1, t in ((0.0, 0.0, root, t0), (span, sweep, sweep + tip, t1)):
            le = 3.0 + c0 * 0.0
            pts += [(s_ + 1.0, y + dy, le + c0 * 0.0) for dy in (0,)]
            pts += [(s_ + 1.0, y + dy * t / 2, 3.0 + (c1 - c0) * 0.3 + c0 * 0.0) for dy in (-1, 1)]
            pts += [(s_ + 1.0, y, 3.0 + (c1 - c0))]
        ms.append(M.hull_points(pts))
        ms.append(B(0.4, y - 1.2, 1.0 - EPS, 1.6, y + 1.2, 3.0 + root * 0.6))      # root rib fittings
    for x in (4.0, 18.0, 32.0):
        for y in (-4.0, 4.0):
            ms.append(ext_y([(x - 1.6, 1.0 - EPS), (x + 1.6, 1.0 - EPS), (x + 0.6, 3.6), (x - 0.6, 3.6)], y - 1.4, y + 1.4))
        ms.append(Bc(x, 0, 1.0 - EPS, 1.0, 1.0, 8.0))
        ms.append(B(x - 0.5, -6.0, 8.0 - EPS, x + 0.5, 6.0, 8.8))
    return U(ms)


def scene_hstab():
    s, zd, L = car(50.0)
    put(s, hstab_rack(), "White", None, 50.0, 0, zd)
    put(s, hstab_rack(), "White", None, 120.0, 0, zd)
    return s


# ================================================================== 11. nacelle cowls
@solid
def cowl_rack():
    """A rack of engine nacelle cowl halves: three curved fan cowl doors standing on their edges in slotted
    saddles, each with its latches and hinge fittings, the rack's base and end frames."""
    L, R = 30.0, 8.0
    ms = [B(0, -7.0, 0, L, 7.0, 1.0)]
    for k, x0 in enumerate((2.0, 11.0, 20.0)):
        zc = R + 1.6                                                  # a cowl half lying in its saddle (the keel)
        shell = D(hcyl_x(x0, x0 + 8.0, 0, zc, R, 1.0 - EPS, 72), CX(x0 - 1, x0 + 9, 0, zc, R - 0.7, 72))
        shell = D(shell, B(x0 - 1, -20, zc, x0 + 9, 20, 40))
        ms.append(shell)
        for y in (-(R - 0.35), R - 0.35):                             # latches on the split edges
            ms.append(Bc(x0 + 4.0, y, zc - EPS, 1.4, 0.6, 0.6))
    for x in (0.5, L - 0.5):
        ms.append(Bc(x, 0, 1.0 - EPS, 1.0, 14.0, 10.0))
    return U(ms)


def scene_nacelles():
    s, zd, L = car(40.0)
    put(s, cowl_rack(), "Light Gray", None, 35.0, 0, zd)
    put(s, cowl_rack(), "Light Gray", None, 100.0, 0, zd)
    return s


# ================================================================== 12. flap and aileron fixture
@solid
def flap_fixture():
    """Flight control surfaces in their fixture: three flap and aileron panels standing on their leading edges
    side by side in padded slots, each with its hinge fittings and actuator brackets, the fixture base with its
    end frames and tie bar."""
    L = 44.0
    ms = [B(0, -7.0, 0, L, 7.0, 1.2)]
    for k, (y, c, t) in enumerate(((-4.4, 9.0, 1.4), (0.0, 8.0, 1.2), (4.4, 6.0, 1.0))):
        ms.append(M.hull_points([(x, y + dy, 1.2 - EPS) for x in (2.0, L - 2.0) for dy in (-t / 2, t / 2)] +
                                [(x, y + dy, 1.2 + c * 0.3) for x in (2.0, L - 2.0) for dy in (-t / 2, t / 2)] +
                                [(x, y, 1.2 + c) for x in (2.0, L - 4.0)]))
        for x in np.linspace(6.0, L - 6.0, 4):
            ms.append(Bc(x, y - t / 2 - 0.4, 1.2 - EPS, 1.0, 0.8 + EPS, 2.4))
    for x in (0.6, L - 0.6):
        ms.append(Bc(x, 0, 1.2 - EPS, 1.2, 14.0, 9.6))
    ms.append(B(0.0, -0.4, 9.6 + 1.2 - EPS, L, 0.4, 11.6))
    return U(ms)


def scene_flaps():
    s, zd, L = car(50.0)
    put(s, flap_fixture(), "Light Gray", None, 45.0, 0, zd)
    put(s, flap_fixture(), "Light Gray", None, 125.0, 0, zd)
    return s


# ================================================================== 13. control tower (scenery)
@solid
def control_tower():
    """A small airfield control tower: the square shaft with its stair windows, the base building with its door
    and the equipment room, the cab on top with its sloped glass all round and the mullions, the catwalk and
    railing, the roof with the beacon and antenna mast."""
    W, Hs = 10.0, 26.0
    ms = [B(-14.0, -10.0, 0, 14.0, 10.0, 0.8)]
    ms.append(B(-12.0, -8.0, 0.8 - EPS, 4.0, 8.0, 8.0))                 # base building
    ms.append(B(-12.4, -8.4, 8.0 - EPS, 4.4, 8.4, 8.6))
    ms.append(door_y(-4.0, -1.0, 0.8, 6.0, -8.0, -1))
    for x in (-10.0, -7.0):
        ms.append(D(B(x - 1.0, -8.2, 3.0, x + 1.0, -8.0 + EPS, 6.0), B(x - 0.7, -9, 3.3, x + 0.7, -8.05, 5.7)))
    ms.append(B(4.0 - EPS, -W / 2, 0.8 - EPS, 4.0 + W, W / 2, Hs))       # the shaft at the building's end
    for z in np.arange(4.0, Hs - 2.0, 4.0):
        ms.append(D(B(8.0, -W / 2 - 0.2, z, 10.0, -W / 2 + EPS, z + 2.0), B(8.3, -W / 2 - 1, z + 0.3, 9.7, -W / 2 - 0.05, z + 1.7)))
    xc = 4.0 + W / 2
    ms.append(Bc(xc, 0, Hs - EPS, W + 4.0, W + 4.0, 0.8))               # catwalk floor
    ms.append(M.hull_points([(xc + dx, dy, z) for dx in (-W / 2, W / 2) for dy in (-W / 2, W / 2) for z in (Hs - 2.0,)] +
                            [(xc + dx, dy, Hs - EPS) for dx in (-W / 2 - 2.0, W / 2 + 2.0) for dy in (-W / 2 - 2.0, W / 2 + 2.0)]))
    cab = M.hull_points([(xc + dx, dy, z) for z, h in ((Hs + 0.8 - EPS, W / 2 - 0.4), (Hs + 6.0, W / 2 + 0.6)) for dx in (-h, h) for dy in (-h, h)])
    ms.append(cab)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ms.append(bar((xc + sx * (W / 2 - 0.4), sy * (W / 2 - 0.4), Hs + 0.8), (xc + sx * (W / 2 + 0.6), sy * (W / 2 + 0.6), Hs + 6.0), 0.5))
    ms.append(Bc(xc, 0, Hs + 6.0 - EPS, W + 2.4, W + 2.4, 0.8))
    pts = [(xc + sx * (W / 2 + 1.6), sy * (W / 2 + 1.6), Hs + 0.8) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ms.append(handrail(pts + [pts[0]], ft(3.5), 3.0))
    ms.append(C(xc, 0, Hs + 6.8 - EPS, Hs + 8.0, 0.8, 16))
    ms.append(C(xc + 3.0, 3.0, Hs + 6.8 - EPS, Hs + 14.0, 0.3, 8))
    return U(ms)


# ================================================================== 14. beacon tower and windsock (scenery)
@solid
def beacon_tower():
    """An airport rotating beacon on its lattice tower: the four-leg tower with X bracing, the platform with rail
    and the beacon drum on top, the ladder, the footings; and a lighted windsock on its pole beside it on the
    same pad."""
    ms = [B(-8.0, -6.0, 0, 16.0, 6.0, 0.8)]
    from .kit import lattice_tower
    ms.append(lattice_tower(0, 0, 0.8 - EPS, 34.0, 10.0, 4.0, 6, 0.8, 0.5))
    ms.append(Bc(0, 0, 34.0 - EPS, 7.0, 7.0, 0.6))
    ms.append(handrail([(-3.2, -3.2, 34.6), (3.2, -3.2, 34.6), (3.2, 3.2, 34.6), (-3.2, 3.2, 34.6), (-3.2, -3.2, 34.6)], ft(3.5), 3.0))
    ms.append(C(0, 0, 34.6 - EPS, 35.6, 0.8, 16))
    ms.append(hcyl_y(-1.4, 1.4, 0, 36.8, 1.2, 35.6 - EPS))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ms.append(Bc(sx * 4.6, sy * 4.6, 0.8 - EPS, 2.4, 2.4, 3.8))
    ms.append(Bc(12.0, 0, 0.8 - EPS, 3.0, 3.0, 1.2))                    # windsock
    ms.append(C(12.0, 0, 2.0 - EPS, 16.0, 0.4, 12))
    ms.append(rev_x([(0.0, 0.0), (1.0, 0.0), (0.5, 8.0), (0.0, 8.0)], 12.4, 0, 15.0, 32))   # the sock
    ms.append(M.hull_points([(12.0, 0, 13.6), (12.6, 0, 14.0), (12.0, 0, 16.0), (12.6, 0, 16.0)] + [(12.0 + 0.2, dy, 14.2) for dy in (-0.2, 0.2)]))
    return U(ms)


# ================================================================== 15. fuel farm (scenery)
@solid
def fuel_farm():
    """An airport fuel farm: two horizontal tanks on their saddles inside a concrete containment wall, the
    stairs over the wall, the tank vents and gauges, the pump and filter skid, the truck fill stand with its
    canopy and hose reels."""
    ms = [B(-24.0, -14.0, 0, 24.0, 14.0, 0.8)]
    wall = D(B(-24.0, -14.0, 0.8 - EPS, 10.0, 14.0, 4.0), B(-23.0, -13.0, 0.8, 9.0, 13.0, 5.0))
    ms.append(wall)
    for y in (-6.0, 6.0):
        ms.append(tank_x(-21.0, 6.0, y, 0.8 + 1.2 + 4.6, 4.6, 0.5, 0.8 - EPS))
        for x in (-16.0, 1.0):
            ms.append(B(x - 1.0, y - 4.0, 0.8 - EPS, x + 1.0, y + 4.0, 0.8 + 1.2 + 4.6 * 0.6))
        ms.append(C(-8.0, y, 0.8 + 1.2 + 9.0, 0.8 + 1.2 + 11.0, 0.4, 12))
        ms.append(C(-8.0, y, 0.8 + 1.2 + 11.0 - EPS, 0.8 + 1.2 + 11.6, 0.8, 12, 0.4))
        ms.append(C(-2.0, y, 0.8 + 1.2 + 9.0, 0.8 + 1.2 + 10.0, 0.8, 16))
    ms.append(M.hull_points([(x, y, z) for y in (-1.4, 1.4) for (x, z) in ((10.0 - EPS, 0.8), (10.0 - EPS, 4.0), (14.0, 0.8))]))
    ms.append(Bc(14.5, -8.0, 0.8 - EPS, 5.0, 6.0, 0.6))                 # pump and filter skid
    ms.append(C(13.4, -8.0, 1.4 - EPS, 5.0, 1.2, 20))
    ms.append(hcyl_x(15.0, 17.0, -8.0, 2.4, 1.0, 1.4 - EPS))
    for x in (16.0, 22.0):                                            # fill stand canopy
        for y in (2.0, 10.0):
            ms.append(Bc(x, y, 0.8 - EPS, 0.8, 0.8, 12.0 + 2 * EPS))
    ms.append(Bc(19.0, 6.0, 12.8 - EPS, 9.0, 11.0, 0.8))
    ms.append(Bc(19.0, 6.0, 0.8 - EPS, 3.0, 2.0, 4.0))
    ms.append(hcyl_x(17.0, 21.0, 6.0, 5.6, 1.6, 4.8 - EPS))
    return U(ms)


# ================================================================== 16. ASR radar (scenery)
@solid
def radar_site():
    """An airport surveillance radar: the antenna's curved reflector with its feed horn on the rotating pedestal,
    the square tower with its bracing and platform, the equipment shelter with its AC units, the fence posts."""
    ms = [B(-12.0, -10.0, 0, 16.0, 10.0, 0.8)]
    from .kit import lattice_tower
    ms.append(lattice_tower(0, 0, 0.8 - EPS, 22.0, 9.0, 6.0, 4, 0.9, 0.6))
    ms.append(Bc(0, 0, 22.0 - EPS, 8.0, 8.0, 0.8))
    ms.append(handrail([(-3.6, -3.6, 22.8), (3.6, -3.6, 22.8), (3.6, 3.6, 22.8), (-3.6, 3.6, 22.8), (-3.6, -3.6, 22.8)], ft(3.5), 3.5))
    ms.append(C(0, 0, 22.8 - EPS, 25.0, 1.6, 24))
    refl = M.hull_points([(x, y, z) for x in (-8.0, 8.0) for (y, z) in ((-0.5, 25.0 - EPS), (0.5, 25.0 - EPS), (-1.6, 31.0), (-0.6, 31.0))])
    ms.append(refl)
    ms.append(bar((0, 0.4, 25.0), (0, 4.0, 27.0), 0.5))
    ms.append(Bc(0, 4.0, 26.6, 1.2, 1.2, 1.4))
    ms.append(B(4.0, -8.0, 0.8 - EPS, 14.0, -1.0, 6.0))                # equipment shelter
    ms.append(B(3.6, -8.4, 6.0 - EPS, 14.4, -0.6, 6.6))
    ms.append(door_x(-6.0, -3.0, 0.8, 5.0, 14.0, 1))
    ms.append(Bc(9.0, -9.0, 0.8 - EPS, 4.0, 2.0 + EPS, 3.6))
    ms.append(louvres_y(7.2, 10.8, 1.8, 4.0, -10.0, -1, 0.5))
    for x in np.linspace(-11.4, 15.4, 9):
        ms.append(Bc(x, 9.4, 0.8 - EPS, 0.5, 0.5, 5.0))
    ms.append(B(-11.4, 9.2, 4.4, 15.4, 9.6, 4.8))
    ms.append(B(-11.4, 9.2, 2.4, 15.4, 9.6, 2.8))
    return U(ms)


# ================================================================== 17. VOR station (scenery)
@solid
def vor_station():
    """A VOR navigation station: the round counterpoise deck on its legs, the white cone-roofed shelter in the
    middle with its antenna array of alternating radomes round the top, the stair up to the deck, the monitor
    antenna post on the ground."""
    R, h = 20.0, 6.0
    ms = [C(0, 0, 0, 0.8, R + 2.0, 96)]
    for a in np.linspace(0, 2 * math.pi, 13)[:-1]:
        ms.append(Bc((R - 2.0) * math.cos(a), (R - 2.0) * math.sin(a), 0.8 - EPS, 1.8, 1.8, h))
        ms.append(Bc((R - 8.0) * math.cos(a), (R - 8.0) * math.sin(a), 0.8 - EPS, 1.8, 1.8, h))
    ms.append(D(C(0, 0, 0.8 + h - EPS, 0.8 + h + 0.6, R, 96), C(0, 0, 0.8 + h - 1, 0.8 + h + 1, 6.0, 48)))
    ms.append(C(0, 0, 0.8 - EPS, 0.8 + h + 4.0, 6.0, 48))               # shelter through the deck
    ms.append(C(0, 0, 0.8 + h + 4.0 - EPS, 0.8 + h + 8.0, 6.4, 48, 1.4))
    for a in np.linspace(0, 2 * math.pi, 9)[:-1]:
        ms.append(C(5.0 * math.cos(a), 5.0 * math.sin(a), 0.8 + h + 4.6, 0.8 + h + 6.6, 0.5, 12))
    ms.append(C(0, 0, 0.8 + h + 8.0 - EPS, 0.8 + h + 9.6, 0.8, 16))
    ms.append(Bc(6.0, 0, 0.8 + h + 0.6 - EPS, 0.6, 2.4, 3.2))                # the door
    ms.append(M.hull_points([(x, y, z) for y in (-1.4, 1.4) for (x, z) in ((R - 0.0, 0.8 + h + 0.6), (R - 0.0, 0.8 - EPS), (R + 2.0 + 0.0, 0.8 - EPS))]))
    return U(ms)


# ================================================================== 18. baggage carts and ULDs (detail)
@solid
def baggage_cart():
    """A covered baggage cart: the deck on four wheels with its tow bar up, the frame and curtain-rail roof, the
    side rails, a stack of bags on board."""
    L, W = 12.0, 6.0
    ms = []
    for x in (2.0, L - 2.0):
        for y in (0.6, W - 0.6):
            ms.append(hcyl_y(y - 0.5 if y < 1 else y - 0.5, y + 0.5, x, 1.0, 1.0, 0.0))
    ms.append(B(0, 0, 1.6, L, W, 2.2))
    ms.append(B(0.5, 0.5, 0.0, L - 0.5, W - 0.5, 1.6 + EPS))
    for x in (0.0, L - 0.5):
        for y in (0.0, W - 0.5):
            ms.append(B(x, y, 2.2 - EPS, x + 0.5, y + 0.5, 8.0))
    ms.append(B(-0.2, -0.2, 8.0 - EPS, L + 0.2, W + 0.2, 8.5))
    ms.append(B(0, 0, 4.6, L, 0.4, 5.0))
    ms.append(B(-3.0, W / 2 - 0.3, 1.6, 0.0 + EPS, W / 2 + 0.3, 2.0))
    ms.append(Bc(-3.0, W / 2, 0.0, 1.0, 1.0, 2.0))
    ms.append(B(1.0, 0.6, 2.2 - EPS, L - 1.0, W - 0.8, 4.6))          # the bags, heaped
    rng = np.random.default_rng(5)
    for k in range(6):
        ms.append(Bc(rng.uniform(2.6, L - 2.6), rng.uniform(1.8, W - 1.8), 2.2 - EPS, rng.uniform(2.0, 3.2), rng.uniform(1.4, 2.2), rng.uniform(1.2, 2.6)))
    return U(ms)


@solid
def uld_container():
    """An LD3 unit load device on its dolly deck: the contoured container with its sloped side, the door's
    curtain and straps, the base rail."""
    W, D_, H = 7.0, 6.0, 7.0
    ms = [B(-0.3, -0.3, 0, W + 0.3, D_ + 0.3, 0.6)]
    ms.append(ext_y([(0, 0.6 - EPS), (W - 2.6, 0.6 - EPS), (W, 3.4), (W, H), (0, H)], 0, D_))
    for z in (2.0, 4.0, 6.0):
        ms.append(B(-0.2, 0.4, z, EPS, D_ - 0.4, z + 0.4))
    ms.append(D(B(-0.2, 0.4, 1.0, EPS, D_ - 0.4, H - 0.4), B(-1, 0.8, 1.4, -0.1, D_ - 0.8, H - 0.8)))
    return U(ms)


# ================================================================== 19. airstairs, chocks and tow bar (detail)
@solid
def air_stairs():
    """Towable boarding stairs: the stair flight with treads and handrails, the platform at the top with its
    rails, the wheeled base frame, the tow bar."""
    ms = [B(0, -3.0, 0, 20.0, 3.0, 1.2)]
    for x in (2.0, 18.0):
        for y in (-2.4, 2.4):
            ms.append(hcyl_y(y - 0.5, y + 0.5, x, 1.0, 1.0, 0.0))
    ms.append(M.hull_points([(x, y, z) for y in (-2.0, 2.0) for (x, z) in ((2.0, 1.2 - EPS), (16.0, 1.2 - EPS), (16.0, 14.0), (14.0, 14.0))]))
    for k in range(12):
        x = 3.0 + k * 1.1
        z = 1.2 + (x - 2.0) * 12.8 / 14.0
        ms.append(B(x - 0.4, -2.0, z, x + 0.5, 2.0, z + 0.3))
    for y in (-2.0, 2.0):
        ms.append(bar((2.6, y, 4.0), (14.6, y, 17.2), 0.4))
        ms.append(bar((2.6, y, 1.2), (2.6, y, 4.2), 0.4))
        for x in (4.0, 9.0, 14.0):
            z = 1.2 + (x - 2.0) * 12.8 / 14.0
            ms.append(bar((x, y, z), (x, y, z + 3.2), 0.35))
    ms.append(Bc(17.0, 0, 14.0 - EPS, 6.0, 5.0, 0.6))
    for y in (-2.3, 2.3):
        ms.append(B(14.2, y - 0.2, 14.6, 20.0, y + 0.2, 17.6))
    ms.append(B(-3.0, -0.3, 0.6, EPS, 0.3, 1.0))
    ms.append(Bc(-3.0, 0, 0, 1.0, 1.0, 1.0))
    return U(ms)


@solid
def chock_set():
    """Wheel chocks on their rope, traffic cones and a tow bar, on a small pallet of a ground mat."""
    ms = [B(0, 0, 0, 16.0, 6.0, 0.4)]
    for x in (1.0, 4.0, 7.0):
        ms.append(ext_y([(x, 0.4 - EPS), (x + 2.2, 0.4 - EPS), (x + 1.4, 1.4), (x + 0.8, 1.4)], 0.6, 2.6))
    for x in (11.0, 14.0):
        ms.append(Bc(x, 1.6, 0.4 - EPS, 2.0, 2.0, 0.3))
        ms.append(C(x, 1.6, 0.7 - EPS, 3.4, 0.8, 16, 0.2))
    ms.append(B(1.0, 4.0, 0.4 - EPS, 15.0, 4.6, 1.0))
    ms.append(D(Bc(1.4, 4.3, 0.4 - EPS, 1.6, 1.6, 0.6), C(1.4, 4.3, 0, 2, 0.4, 12)))
    return U(ms)


# ================================================================== 20. airfield signs and lights (detail)
@solid
def taxiway_signs():
    """Airfield guidance signs on their frangible legs: three signs with their raised legend panels, on a strip
    of grass edge so they stand."""
    ms = [B(0, 0, 0, 30.0, 4.0, 0.6)]
    for k, (x, w) in enumerate(((2.0, 6.0), (11.0, 8.0), (22.0, 6.0))):
        for xx in (x + 0.8, x + w - 0.8):
            ms.append(Bc(xx, 2.0, 0.6 - EPS, 1.0, 1.0, 1.2 + 2 * EPS))
        ms.append(B(x, 1.4, 1.8 - EPS, x + w, 2.6, 4.6))
        for j in range(int(w / 1.6)):
            ms.append(B(x + 0.6 + j * 1.6, 1.25, 2.4, x + 1.6 + j * 1.6, 1.4 + EPS, 4.0))
    return U(ms)


@solid
def edge_lights():
    """Taxiway and runway edge lights on a strip: the frangible stems with their glass domes, the base cans, and a
    PAPI unit with its four lamp housings."""
    ms = [B(0, 0, 0, 30.0, 4.0, 0.6)]
    for x in np.arange(1.6, 16.0, 2.4):
        ms.append(C(x, 2.0, 0.6 - EPS, 1.2, 0.7, 16))
        ms.append(C(x, 2.0, 1.2 - EPS, 3.2, 0.25, 8))
        ms.append(C(x, 2.0, 3.2 - EPS, 3.8, 0.45, 12, 0.2))
    for k in range(4):                                               # PAPI
        x = 18.0 + k * 3.0
        ms.append(Bc(x, 2.0, 0.6 - EPS, 2.4, 2.4, 1.0))
        ms.append(Bc(x, 2.0, 1.6 - EPS, 2.0, 2.0, 1.6))
        ms.append(hcyl_y(0.4, 1.0 + EPS, x, 2.4, 0.5, 1.6))
    return U(ms)


_AT = ["aerospace", "airport", "aviation"]

ENTRIES = [
    entry("fuselage", "L", "Fuselage Barrel Section Load", 1,
          "Two narrow-body fuselage barrel sections in their cradles on a 60 ft flatcar, the way they ride from the "
          "fuselage plant to final assembly: the skin with its lap joints, the window belt down both sides, the frames "
          "round the open ends, the floor line, a door surround and the antenna blisters.",
          [_p("Fuselage-barrel", fuselage_barrel, "White", 2)],
          "23.99", "HO Scale Airliner Fuselage Barrel Sections Pair | Aircraft Parts Flatcar Load | 1:87",
          ["fuselage", "aircraft parts", "airliner", "aerospace", "aviation", "boxcar alternative", "machinery load",
           "aircraft plant", "ho scale load"],
          _x("HO Scale Airliner Fuselage Barrel Sections Pair Aircraft Parts Flatcar Load", "a 60 ft flatcar",
             "Modern (1960s-present)", "White"), scene=scene_fuselage),
    entry("wing", "L", "Wing Panels in Fixtures Load", 1,
          "Two outer wing panels standing on their leading edges in shipping fixtures on a 68 ft flatcar: the tapered "
          "wings with the flap track fairings on the lower skin, the fixtures' A-frames and padded saddles. Wing plant to "
          "final assembly.",
          [_p("Wing-in-fixture", wing_fixture, "Light Gray", 2)],
          "23.99", "HO Scale Aircraft Wing Panels in Shipping Fixtures | Aerospace Flatcar Load | 1:87",
          ["aircraft wing", "wing panel", "aircraft parts", "aerospace", "aviation", "airliner", "machinery load",
           "aircraft plant", "ho scale load"],
          _x("HO Scale Aircraft Wing Panels in Shipping Fixtures Aerospace Flatcar Load", "a 68 ft flatcar",
             "Modern (1960s-present)", "Light Gray"), scene=scene_wing),
    entry("turbofan", "L", "Turbofan Engines on Stands Load", 1,
          "Two big turbofans on their transport stands for a 40 ft flatcar, cowls off: the fan case with its rings, the "
          "core cases, plumbing and gearbox, the exhaust cone, on stands with front and rear mount yokes and shock mounts.",
          [_p("Turbofan-on-stand", turbofan_stand, "Silver", 2)],
          "21.99", "HO Scale Turbofan Jet Engines on Transport Stands | Aerospace Flatcar Load | 1:87",
          ["jet engine", "turbofan", "aircraft engine", "aerospace", "aviation", "engine stand", "machinery load",
           "airliner", "ho scale load"],
          _x("HO Scale Turbofan Jet Engines on Transport Stands Pair Flatcar Load 1:87", "a 40 ft flatcar",
             "Modern (1970s-present)", "Silver"), scene=scene_turbofan),
    entry("vtail", "L", "Vertical Tail Load", 1,
          "An airliner's vertical stabilizer lying in its cradle on a 53 ft flatcar: the swept fin tapering to its tip, the "
          "root fittings, the cradle's three padded saddles. Big, white and unmistakable.",
          [_p("Vertical-tail", vertical_tail, "White", 1)],
          "21.99", "HO Scale Airliner Vertical Tail Fin in Cradle | Aerospace Flatcar Load | Printed | 1:87",
          ["vertical tail", "tail fin", "aircraft parts", "aerospace", "aviation", "airliner", "machinery load",
           "aircraft plant", "ho scale load"],
          _x("HO Scale Airliner Vertical Tail Fin in Cradle Aerospace Flatcar Load 1:87", "a 53 ft flatcar",
             "Modern (1960s-present)", "White"), scene=scene_vtail),
    entry("nosesection", "L", "Nose Section Load", 1,
          "Two airliner nose and cockpit sections on their cradles for a 50 ft flatcar: the nose with its radome joint, the "
          "cockpit windows, the forward door surround, the nose gear doors and the open aft end.",
          [_p("Nose-section", nose_section, "White", 2)],
          "22.99", "HO Scale Airliner Nose and Cockpit Sections Pair | Aircraft Parts Flatcar Load | 1:87",
          ["nose section", "cockpit", "aircraft parts", "aerospace", "aviation", "airliner", "machinery load",
           "aircraft plant", "ho scale load"],
          _x("HO Scale Airliner Nose and Cockpit Sections Pair Aircraft Parts Flatcar Load", "a 50 ft flatcar",
             "Modern (1960s-present)", "White"), scene=scene_nosesection),
    entry("rotorparts", "L", "Helicopter Rotor Parts Load", 1,
          "Helicopter dynamic parts for a 60 ft flatcar: a long crate of four rotor blades in their cut-outs with the lid "
          "off, the main gearbox on its base with mast stub, swashplate, input quills and oil cooler, and a rotor head "
          "with four grips, dampers and pitch links.",
          [_p("Rotor-blade-crate", rotor_blade_crate, "Caramel", 1), _p("Main-gearbox", main_gearbox, "Iron Gray Metallic", 1),
           _p("Rotor-head", rotor_head, "Iron Gray Metallic", 1)],
          "19.99", "HO Scale Helicopter Rotor Blades, Gearbox and Rotor Head | Aerospace Flatcar Load | 1:87",
          ["helicopter", "rotor blades", "aircraft parts", "aerospace", "aviation", "gearbox", "machinery load",
           "military", "ho scale load"],
          _x("HO Scale Helicopter Rotor Blades Gearbox Rotor Head Flatcar Load 1:87", "a 60 ft flatcar",
             "Modern (1960s-present)", "Tan, Iron Gray"), scene=scene_rotorparts),
    entry("landinggear", "L", "Landing Gear Load", 1,
          "Airliner landing gear on transport stands for a 40 ft flatcar: two main gear legs with chrome pistons, torque "
          "links, trunnions, side braces and four-wheel bogies with brake stacks (wheels off), and two nose gear legs with "
          "steering collars and drag braces.",
          [_p("Main-gear", main_gear, "Light Gray", 2), _p("Nose-gear", nose_gear, "Light Gray", 2)],
          "19.99", "HO Scale Airliner Landing Gear on Stands 4 pc | Aerospace Flatcar Load | Printed | 1:87",
          ["landing gear", "aircraft parts", "aerospace", "aviation", "airliner", "machinery load", "hydraulic",
           "aircraft plant", "ho scale load"],
          _x("HO Scale Airliner Landing Gear on Stands 4 pc Aerospace Flatcar Load 1:87", "a 40 ft flatcar",
             "Modern (1960s-present)", "Light Gray"), scene=scene_landinggear),
    entry("turboprops", "L", "Turboprop Engines Load", 1,
          "Four turboprop engines on their stands for a 40 ft flatcar, props off: the reduction gearbox with its prop "
          "flange, the intake scoop, the engine with its exhaust stubs and mount ring.",
          [_p("Turboprop-on-stand", turboprop_stand, "Silver", 4)],
          "19.99", "HO Scale Turboprop Engines on Stands 4 pc | Aerospace Flatcar Load | Printed | 1:87",
          ["turboprop", "aircraft engine", "aerospace", "aviation", "engine stand", "machinery load", "military",
           "airport", "ho scale load"],
          _x("HO Scale Turboprop Aircraft Engines on Stands 4 pc Flatcar Load 1:87", "a 40 ft flatcar",
             "Transition / Modern (1950s-present)", "Silver"), scene=scene_turboprops),
    entry("enginecan", "L", "Jet Engine Containers Load", 1,
          "Two jet engine shipping containers on their cradles for a 53 ft flatcar: the big round cans with bolted mid "
          "flanges and domed ends, the girth rings, humidity indicator, breather and lifting lugs.",
          [_p("Engine-container", engine_can, "Marine Blue", 2)],
          "19.99", "HO Scale Jet Engine Shipping Containers Pair | Aerospace Flatcar Load | Printed | 1:87",
          ["engine container", "jet engine", "aerospace", "aviation", "shipping can", "machinery load", "military",
           "airliner", "ho scale load"],
          _x("HO Scale Jet Engine Shipping Containers Pair Aerospace Flatcar Load 1:87", "a 53 ft flatcar",
             "Modern (1960s-present)", "Blue"), scene=scene_enginecan),
    entry("hstab", "L", "Horizontal Stabilizers Load", 1,
          "Pairs of horizontal stabilizer halves standing on their leading edges in racks on a 50 ft flatcar: the swept, "
          "tapered panels, the root rib fittings, the rack's padded saddles and tie posts.",
          [_p("Stabilizer-rack", hstab_rack, "White", 2)],
          "19.99", "HO Scale Horizontal Stabilizers in Racks | Aircraft Parts Flatcar Load | Printed | 1:87",
          ["stabilizer", "aircraft parts", "aerospace", "aviation", "airliner", "tail section", "machinery load",
           "aircraft plant", "ho scale load"],
          _x("HO Scale Horizontal Stabilizers in Racks Aircraft Parts Flatcar Load 1:87", "a 50 ft flatcar",
             "Modern (1960s-present)", "White"), scene=scene_hstab),
    entry("nacelles", "L", "Nacelle Cowls Load", 1,
          "Racks of engine nacelle fan cowl halves for a 40 ft flatcar: three curved cowl doors per rack standing on their "
          "edges in slotted saddles, each with latches, between the rack's end frames.",
          [_p("Cowl-rack", cowl_rack, "Light Gray", 2)],
          "17.99", "HO Scale Engine Nacelle Cowl Racks | Aircraft Parts Flatcar Load | Printed | 1:87",
          ["nacelle", "engine cowl", "aircraft parts", "aerospace", "aviation", "airliner", "machinery load",
           "aircraft plant", "ho scale load"],
          _x("HO Scale Engine Nacelle Cowl Racks Aircraft Parts Flatcar Load 1:87 Printed", "a 40 ft flatcar",
             "Modern (1960s-present)", "Light Gray"), scene=scene_nacelles),
    entry("flaps", "L", "Flaps and Ailerons Load", 1,
          "Flight control surfaces in shipping fixtures on a 50 ft flatcar: three flap and aileron panels per fixture "
          "standing on their leading edges in padded slots, the end frames and the tie bar.",
          [_p("Flap-fixture", flap_fixture, "Light Gray", 2)],
          "17.99", "HO Scale Aircraft Flaps and Ailerons in Fixtures | Aerospace Flatcar Load | 1:87",
          ["aircraft flaps", "ailerons", "aircraft parts", "aerospace", "aviation", "airliner", "machinery load",
           "aircraft plant", "ho scale load"],
          _x("HO Scale Aircraft Flaps and Ailerons in Fixtures Aerospace Flatcar Load 1:87", "a 50 ft flatcar",
             "Modern (1960s-present)", "Light Gray"), scene=scene_flaps),
    entry("ctltower", "S", "Airfield Control Tower", 1,
          "A small airfield control tower: the square shaft with its stair windows, the base building with door, windows "
          "and equipment room, the cab with sloped glass and mullions, the catwalk and its rail, the roof beacon and "
          "antenna mast. About 45 mm tall.",
          [_p("Control-tower", control_tower, "White", 1)],
          "21.99", "HO Scale Airfield Control Tower | Small Airport Scenery Building | Printed | 1:87",
          ["control tower", "airport", "airfield", "aviation", "aerospace", "air base", "ho scenery", "building",
           "flight line"],
          _x("HO Scale Airfield Control Tower Small Airport Scenery Building 1:87 Printed", "scenery (about 45 mm tall)",
             "Transition / Modern (1950s-present)", "White")),
    entry("beacon", "S", "Airport Beacon and Windsock", 1,
          "An airport rotating beacon on its lattice tower with platform, rail and beacon drum, and a lighted windsock on "
          "its pole, on one pad. About 45 mm tall.",
          [_p("Beacon-and-windsock", beacon_tower, "White", 1)],
          "16.99", "HO Scale Airport Rotating Beacon Tower and Windsock | Airfield Scenery | 1:87",
          ["airport beacon", "windsock", "airfield", "airport", "aviation", "aerospace", "ho scenery", "air base",
           "flight line"],
          _x("HO Scale Airport Rotating Beacon Tower and Windsock Airfield Scenery 1:87", "scenery (about 45 mm tall)",
             "Transition / Modern (1940s-present)", "White")),
    entry("fuelfarm", "S", "Airport Fuel Farm", 1,
          "An airport fuel farm: two horizontal tanks on saddles inside a concrete containment wall with the stair over it, "
          "vents and gauges, the pump and filter skid, and the truck fill stand under its canopy with a hose reel.",
          [_p("Fuel-farm", fuel_farm, "Light Gray", 1)],
          "21.99", "HO Scale Airport Fuel Farm | Tanks, Containment and Fill Stand | Airfield Scenery | 1:87",
          ["fuel farm", "airport", "airfield", "aviation", "fuel tanks", "oil dealer", "ho scenery", "air base",
           "rail served"],
          _x("HO Scale Airport Fuel Farm Tanks Containment Fill Stand Scenery 1:87", "scenery (about 55 mm long)",
             "Transition / Modern (1950s-present)", "Light Gray")),
    entry("radar", "S", "Airport Radar Site", 1,
          "An airport surveillance radar site: the curved reflector and feed horn on the pedestal atop a braced tower with "
          "platform and rail, the equipment shelter with door and AC unit, and the fence along the back.",
          [_p("Radar-site", radar_site, "Light Gray", 1)],
          "21.99", "HO Scale Airport Surveillance Radar Site | Tower, Antenna, Shelter | Scenery | 1:87",
          ["radar", "airport", "airfield", "aviation", "air base", "cold war", "ho scenery", "antenna",
           "flight line"],
          _x("HO Scale Airport Surveillance Radar Site Tower Antenna Shelter Scenery 1:87", "scenery (about 40 mm tall)",
             "Transition / Modern (1950s-present)", "Light Gray")),
    entry("vor", "S", "VOR Navigation Station", 1,
          "A VOR navigation station: the round counterpoise deck on its two rings of legs, the cone-roofed shelter through "
          "the middle with its antenna array round the top, the door and the ramp up to the deck. A real landmark you see "
          "from the train.",
          [_p("VOR-station", vor_station, "White", 1)],
          "18.99", "HO Scale VOR Navigation Station | Aviation Landmark Scenery | Printed | 1:87",
          ["vor station", "navigation aid", "aviation", "airport", "airfield", "landmark", "ho scenery", "rural",
           "aerospace"],
          _x("HO Scale VOR Aviation Navigation Station Landmark Scenery 1:87 Printed", "scenery (about 50 mm across)",
             "Transition / Modern (1950s-present)", "White")),
    entry("baggage", "D", "Baggage Carts and ULDs", 2,
          "Flight line baggage details: two covered baggage carts with tow bars and bags aboard, and three LD3 containers "
          "with their sloped sides, curtains and straps.",
          [_p("Baggage-cart", baggage_cart, "Sunflower Yellow", 2), _p("ULD-container", uld_container, "Silver", 3)],
          "12.99", "HO Scale Airport Baggage Carts and ULD Containers 5 pc | Flight Line Details | 1:87",
          ["baggage cart", "uld container", "airport", "flight line", "aviation", "airfield", "ho details",
           "aerospace", "ramp"],
          _x("HO Scale Airport Baggage Carts and ULD Containers 5 pc Flight Line 1:87", "detail parts",
             "Modern (1970s-present)", "Yellow, Silver")),
    entry("airstairs", "D", "Air Stairs and Ramp Gear", 2,
          "Ramp details: a towable boarding stair with treads, handrails, top platform and tow bar, plus a ground mat of "
          "three wheel chocks on their rope, two traffic cones and a tow bar.",
          [_p("Air-stairs", air_stairs, "White", 1), _p("Chocks-and-cones", chock_set, "Sunflower Yellow", 1)],
          "11.99", "HO Scale Airport Boarding Stairs, Chocks and Cones | Ramp Details | Printed | 1:87",
          ["air stairs", "boarding stairs", "airport", "flight line", "aviation", "airfield", "ho details",
           "aerospace", "ramp"],
          _x("HO Scale Airport Boarding Stairs Wheel Chocks Cones Ramp Details 1:87", "detail parts",
             "Transition / Modern (1950s-present)", "White, Yellow")),
    entry("airfieldsigns", "D", "Airfield Signs and Lights", 2,
          "Airfield details on grass strips: three taxiway guidance signs on frangible legs with raised legend panels, "
          "six edge lights with domes, and a four-box PAPI unit.",
          [_p("Taxiway-signs", taxiway_signs, "Black", 1, (1.8, "Sunflower Yellow")), _p("Edge-lights", edge_lights, "Mistletoe Green", 1, (0.6, "Silver"))],
          "11.99", "HO Scale Airfield Taxiway Signs, Edge Lights and PAPI | Airport Details | 1:87",
          ["taxiway signs", "runway lights", "airfield", "airport", "aviation", "papi", "ho details", "aerospace",
           "flight line"],
          _x("HO Scale Airfield Taxiway Signs Edge Lights PAPI Airport Details 1:87", "detail parts",
             "Modern (1960s-present)", "Black, Yellow, Green")),
]
