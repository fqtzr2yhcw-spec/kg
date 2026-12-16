"""Fine-detail series: electrical machinery. Electrical plant shipped as loads (a big induction motor, traction
motors, switchgear, air-core reactors, a synchronous condenser, an MG set, battery storage containers, iso-phase
bus, an E-house, dry-type transformers, HV bushings), power scenery (substation dead-end structure, lattice
transmission tower, rotary converter substation, wood pole substation) and electrical detail packs. For the
0.2 mm nozzle."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .kit import (S2, B, Bc, C, CX, CY, D, EPS, U, ball, band_x, bar, door_x, door_y, ext_x, ext_y, ext_z, ft,
                  handrail, hcyl_x, hcyl_y, hexz, inch, ladder, louvres_x, louvres_y, nameplate_x, nameplate_y, pallet,
                  rev, rev_x, ring_z, rollup_y, skid, tank_z, timber, timber_y, crate, bolts_ring)
from .base import _p, car, entry, piece as solid, put


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


MOD = "Transition / Modern (1950s-present)"
ALL = "Steam / Modern (1900s-present)"


@solid
def blocking_y(W=30.0, s=2.0, h=1.6):
    return timber_y(-W / 2, W / 2, 0, 0, s, h)


def fins_x(x0, x1, zc, R, n=24, h=0.5, w=0.3, from_deg=-40, to_deg=220):
    """Cooling fins round a horizontal motor frame along x: radial ribs from from_deg to to_deg (0 = +y)."""
    ms = []
    for a in np.linspace(math.radians(from_deg), math.radians(to_deg), n):
        c, s_ = math.cos(a), math.sin(a)
        ms.append(M.hull_points([(x, (R - 0.1) * c + d * s_, zc + (R - 0.1) * s_ - d * c) for x in (x0, x1) for d in (-w / 2, w / 2)] +
                                [(x, (R + h) * c + d * s_, zc + (R + h) * s_ - d * c) for x in (x0, x1) for d in (-w / 2, w / 2)]))
    return U(ms)


# ================================================================== 1. large induction motor
@solid
def big_motor(L=26.0, R=7.0):
    """A big totally enclosed fan-cooled induction motor on its shipping skid: the finned frame, the cast feet,
    the drive-end shield with bearing cap and shaft with its key, the fan cowl with its grille, the terminal
    box with conduit hub, the lifting eyes, the nameplate."""
    zs = 1.0
    ms = [skid(L + 6.0, 2 * R + 2.0, zs, -3.0)]
    zc = zs + R + 1.4
    for x in (2.0, L - 6.0):                                            # cast feet
        ms.append(B(x, -R - 0.6, zs - EPS, x + 4.0, R + 0.6, zc - R * 0.5))
    ms.append(hcyl_x(0.0, L, 0, zc, R, zs - EPS))
    ms.append(fins_x(1.0, L - 1.0, zc, R, 22, 0.55, 0.35, 5, 175))
    ms.append(hcyl_x(-1.2, 0.0 + EPS, 0, zc, R - 0.6, zs - EPS))             # drive end shield
    ms.append(hcyl_x(-2.0, -1.2 + EPS, 0, zc, 2.2, zs - EPS))
    ms.append(hcyl_x(-5.0, -2.0 + EPS, 0, zc, 1.1, zs - EPS))                # shaft
    ms.append(hcyl_x(L - EPS, L + 3.6, 0, zc, R + 0.3, zs - EPS))             # fan cowl
    m = U(ms)
    m = D(m, *[CX(L + 3.3, L + 4.0, 0, zc + dz, 0.35, 8) for dz in np.linspace(-R * 0.6, R * 0.6, 7)])   # grille
    m = D(m, B(-5.2, -0.15, zc + 0.6, -2.6, 0.15, zc + 1.2))                # keyway
    ms = [m]
    ms.append(M.hull_points([(x, y, z) for x in (L * 0.45, L * 0.45 + 5.0) for y, z in
                             ((R - 1.6, zc - 2.4), (R + 2.4, zc + 1.6), (R + 2.4, zc + 5.0), (R - 1.6, zc + 5.0))]))   # terminal box
    ms.append(B(L * 0.45 - 0.3, R + 2.3, zc + 1.9, L * 0.45 + 5.3, R + 2.6, zc + 5.3))
    ms.append(CY(R + 2.6 - EPS, R + 3.4, L * 0.45 + 2.5, zc + 3.6, 0.6, 12))
    for x in (4.0, L - 6.0):                                                # lifting eyes
        ms.append(D(B(x, -0.4, zc + R - 0.6, x + 2.4, 0.4, zc + R + 2.0), CY(-1, 1, x + 1.2, zc + R + 1.0, 0.5, 12)))
    ms.append(nameplate_y(L * 0.3, -R - 0.55, zc + 1.2, 2.4, 1.4))
    return U(ms)


def scene_bigmotor():
    s, zd, L = car(50.0)
    for x in (L / 2 - 36.0, L / 2 + 36.0):
        put(s, big_motor(), "Marine Blue", None, x, 0, zd)
    return s


# ================================================================== 2. traction motors
def traction_motor(x, y, z):
    """A nose-suspended DC traction motor standing on its pallet: the frame with its commutator inspection covers,
    the nose lugs, the axle bearing caps, the gear case, the armature shaft and pinion, the lead cleats."""
    R, L = 4.4, 9.0
    ms = [hcyl_x(0.0, L, 0, R + 0.6, R, 0.0)]
    for xx in (1.0, L - 1.0):
        ms.append(hcyl_x(xx - 0.4, xx + 0.4, 0, R + 0.6, R + 0.2, 0.0))
    ms.append(B(2.0, -R - 0.4, R - 0.6, 6.0, -R + 0.6, R + 2.0))             # inspection covers
    ms.append(B(2.4, -R - 0.55, R - 0.2, 5.6, -R - 0.35, R + 1.6))
    ms.append(B(0.8, R - 1.0, 0.0, L - 0.8, R + 2.6, 3.2))                    # axle bearing caps on the axle side
    for xx in (1.6, L - 1.6):
        ms.append(CY(R + 2.6 - EPS, R + 3.0, xx, 1.6, 1.0, 16))
    ms.append(B(3.4, -1.2, 2 * R + 0.6 - 0.4, 5.6, 1.2, 2 * R + 1.8))       # nose lug on top
    ms.append(M.hull_points([(x_, y_, z_) for x_ in (L - EPS, L + 2.4) for y_, z_ in ((-R + 0.4, 0.0), (R + 2.4, 0.0), (R + 2.4, 4.6), (-R + 1.0, 5.4))]))  # gear case
    ms.append(hcyl_x(-1.6, 0.0 + EPS, 0, R + 0.6, 0.9, 0.0))                 # armature shaft
    ms.append(hcyl_x(-2.4, -1.6 + EPS, 0, R + 0.6, 1.3, 0.0))                # pinion
    for k in range(3):
        ms.append(B(6.6, -1.3 + k * 1.0, 2 * R + 0.2, 7.2, -0.7 + k * 1.0, 2 * R + 0.9))   # lead cleats
    return U(ms).translate([x, y, z])


@solid
def traction_pallet():
    """Two traction motors on a pallet, shaft ends opposed."""
    w, d = 24.0, 13.0
    ms = [pallet(w, d, 1.6).translate([-w / 2, -d / 2, 0])]
    ms.append(traction_motor(-10.0, -0.0, 1.6 - EPS))
    ms.append(traction_motor(10.0, 0.0, 1.6 - EPS).rotate([0, 0, 180]).translate([0, 0, 0]))
    return U(ms)


def scene_tractionmotors():
    s, zd, L = car(50.0)
    for i in range(6):
        put(s, traction_pallet(), "Caramel", (1.6, "Black"), 16.0 + i * 28.0, 0, zd)
    return s


# ================================================================== 3. metal-clad switchgear
def cubicle(x0, w, y0, d, h, kind):
    """One switchgear cubicle front (facing -y at y0): the two doors with hinges and handles, the breaker door's
    window and racking port, the relay door's meters and switches, the louvres."""
    ms = []
    zh = h * 0.55
    ms.append(B(x0 + 0.3, y0 - 0.15, 0.8, x0 + w - 0.3, y0 + EPS, zh - 0.2))       # lower (breaker) door
    ms.append(B(x0 + 0.3, y0 - 0.15, zh + 0.2, x0 + w - 0.3, y0 + EPS, h - 1.2))   # upper (relay) door
    for z in (1.6, zh - 1.2, zh + 1.0, h - 2.0):
        ms.append(B(x0 + w - 0.7, y0 - 0.35, z, x0 + w - 0.4, y0 - 0.1, z + 0.7))  # hinges
    ms.append(B(x0 + 0.6, y0 - 0.45, zh - 2.6, x0 + 0.9, y0 - 0.1, zh - 1.4))      # handle
    if kind == "breaker":
        ms.append(B(x0 + w / 2 - 1.2, y0 - 0.3, 3.0, x0 + w / 2 + 1.2, y0 - 0.1, 4.6))
        ms.append(CY(y0 - 0.45, y0 - 0.1, x0 + w / 2, 2.0, 0.35, 12))
    for k in range(3):
        ms.append(CY(y0 - 0.45, y0 - 0.1, x0 + 1.2 + k * (w - 2.4) / 2, h - 3.2, 0.45, 16))   # meters
    for k in range(2):
        ms.append(B(x0 + 1.4 + k * 1.6, y0 - 0.4, h - 5.0, x0 + 1.9 + k * 1.6, y0 - 0.1, h - 4.4))
    ms.append(louvres_y(x0 + 0.6, x0 + w - 0.6, zh + 0.6, zh + 2.0, y0 - 0.15, -1, 0.5))
    return U(ms)


@solid
def switchgear():
    """A lineup of six metal-clad switchgear cubicles on their shipping base: the fronts with breaker and relay
    doors, the roof with pressure-relief flaps, lifting angles, the rear covers with bolts, the end panels."""
    n, w, d, h = 6, 5.2, 9.0, 12.0
    L = n * w
    ms = [B(-1.0, -d / 2 - 1.0, 0, L + 1.0, d / 2 + 1.0, 0.8)]
    ms.append(B(0, -d / 2, 0.8 - EPS, L, d / 2, h))
    for i in range(n):
        ms.append(cubicle(i * w, w, -d / 2, d, h, "breaker" if i % 3 else "feeder"))
        ms.append(M.hull_points([(i * w + 0.4 + dx, y, z) for dx in (0.0, w - 0.8) for y, z in ((-d / 2 + 0.6, h - EPS), (d / 2 - 0.6, h - EPS), (-d / 2 + 0.6, h + 0.5), (0.0, h + 1.0))]))
        for z in np.linspace(2.0, h - 2.0, 4):                               # rear cover bolts
            ms.append(CY(d / 2 - EPS, d / 2 + 0.15, i * w + 0.5, z, 0.18, 6))
            ms.append(CY(d / 2 - EPS, d / 2 + 0.15, i * w + w - 0.5, z, 0.18, 6))
        ms.append(B(i * w - 0.05, d / 2 - EPS, 0.8, i * w + 0.05, d / 2 + 0.1, h))
    for x0 in (-0.6, L):                                                     # lifting angles
        ms.append(B(x0, -d / 2, h - 1.6, x0 + 0.6, d / 2, h))
        ms.append(D(B(x0, -1.0, h - EPS, x0 + 0.6, 1.0, h + 1.4), CX(x0 - 1, x0 + 2, 0, h + 0.7, 0.4, 12)))
    return U(ms)


def scene_switchgear():
    s, zd, L = car(50.0)
    for x in (L / 2 - 40.0, L / 2 + 40.0):
        put(s, switchgear(), "Light Gray", None, x - 16.0, 0, zd)
    return s


# ================================================================== 4. air-core reactors
def reactor_coil(x, y, z, R=5.0, H=7.0):
    """A dry-type air-core reactor: the coil with its cooling ducts (vertical slots), the spider arms at the top
    and bottom with their terminals."""
    m = ring_z(x, y, z, z + H, R, R - 1.4, 72)
    slots = [Bc(0, 0, z + 0.8, 0.5, 0.3, H - 1.6).translate([R, 0, 0]).rotate([0, 0, math.degrees(a)]).translate([x, y, 0])
             for a in np.linspace(0, 2 * math.pi, 25)[:-1]]
    ms = [m]
    for zz in (z - EPS, z + H - 0.6):
        for a in np.linspace(0, math.pi, 5)[:-1]:
            ms.append(bar((x - R * math.cos(a), y - R * math.sin(a), zz + 0.3), (x + R * math.cos(a), y + R * math.sin(a), zz + 0.3), 0.6))
    ms.append(C(x, y, z + H - 0.6, z + H + 0.2, 1.0, 16))
    ms.append(B(x + R - 0.6, y - 0.4, z + H - 0.6, x + R + 1.4, y + 0.4, z + H))       # terminal
    ms.append(B(x + R - 0.6, y - 0.4, z, x + R + 1.4, y + 0.4, z + 0.6))
    return U([D(ms[0], *slots)] + ms[1:])


@solid
def reactor_stack():
    """Two air-core reactor coils stacked on their post insulators on a shipping base."""
    ms = [B(-7.0, -7.0, 0, 7.0, 7.0, 0.8)]
    for a in np.linspace(0, 2 * math.pi, 7)[:-1]:                           # post insulators (stubby, sheds)
        x, y = 4.2 * math.cos(a), 4.2 * math.sin(a)
        ms.append(C(x, y, 0.8 - EPS, 3.6, 0.9, 16))
        for zz in (1.4, 2.2, 3.0):
            ms.append(C(x, y, zz, zz + 0.3, 1.2, 16, 0.9))
    ms.append(reactor_coil(0, 0, 3.6 - EPS))
    for a in np.linspace(0, 2 * math.pi, 7)[:-1]:
        x, y = 4.2 * math.cos(a), 4.2 * math.sin(a)
        ms.append(C(x, y, 10.6 - EPS, 12.4, 0.9, 16))
        ms.append(C(x, y, 11.2, 11.5, 1.2, 16, 0.9))
    ms.append(reactor_coil(0, 0, 12.4 - EPS))
    return U(ms)


def scene_reactors():
    s, zd, L = car(50.0)
    for i in range(4):
        put(s, reactor_stack(), "Light Gray", None, 30.0 + i * 38.0, 0, zd)
    return s


# ================================================================== 5. synchronous condenser
@solid
def sync_condenser(L=44.0, R=12.0):
    """A synchronous condenser shipped without its bearings: the cylindrical frame on its sole plates, the end
    shields with bearing pockets blanked, the coolers on top with their water boxes, the terminal enclosure
    with bushings, the lifting trunnions, the shipping skid."""
    zs = 1.4
    zc = zs + R + 1.0
    ms = [B(-2.0, -R, 0, L + 2.0, R, zs)]
    for x in (3.0, L - 9.0):
        ms.append(B(x, -R + 1.0, zs - EPS, x + 6.0, R - 1.0, zc - R * 0.4))
    ms.append(hcyl_x(0.0, L, 0, zc, R, zs - EPS))
    for x in np.linspace(3.0, L - 3.0, 7):
        ms.append(hcyl_x(x - 0.3, x + 0.3, 0, zc, R + 0.3, zs - EPS))
    for x0, x1 in ((-1.6, 0.0 + EPS), (L - EPS, L + 1.6)):
        ms.append(hcyl_x(x0, x1, 0, zc, R - 2.0, zs - EPS))
        ms.append(hcyl_x(x0 - (x0 < 0) * 1.0, x1 + (x0 > 0) * 1.0, 0, zc, 3.0, zs - EPS))
    for x0 in (6.0, L - 18.0):                                               # coolers
        ms.append(B(x0, -R * 0.55, zc + R - 1.6, x0 + 12.0, R * 0.55, zc + R + 3.4))
        ms.append(louvres_y(x0 + 0.6, x0 + 11.4, zc + R - 0.6, zc + R + 2.8, -R * 0.55, -1))
        for xx in (x0 - 1.2, x0 + 12.0 - EPS):
            ms.append(B(xx, -R * 0.45, zc + R - 1.0, xx + 1.2 + EPS, R * 0.45, zc + R + 3.0))
    ms.append(B(L * 0.42, R - 3.0, zc - 1.0, L * 0.42 + 8.0, R + 2.6, zc + 5.0))       # terminal enclosure
    ms.append(M.hull_points([(x, y, zc - 1.0) for x in (L * 0.42, L * 0.42 + 8.0) for y in (R - 1.0, R + 2.6)] +
                            [(x, R - 1.0, zc - 4.6) for x in (L * 0.42, L * 0.42 + 8.0)]))
    for k in range(3):
        ms.append(C(L * 0.42 + 1.6 + k * 2.4, R + 0.8, zc + 5.0 - EPS, zc + 7.0, 0.5, 12))
        for zz in (zc + 5.6, zc + 6.3):
            ms.append(C(L * 0.42 + 1.6 + k * 2.4, R + 0.8, zz, zz + 0.25, 0.8, 12, 0.5))
    ms.append(nameplate_y(L * 0.25, -R, zc + 0.4, 3.0, 1.6))
    return U([q for q in ms if not q.is_empty()])


def scene_syncondenser():
    s, zd, L = car(60.0)
    put(s, sync_condenser(), "Mistletoe Green", None, L / 2 - 22.0, 0, zd)
    return s


# ================================================================== 6. MG set
@solid
def mg_set():
    """A motor-generator set on its common bedplate: the AC motor, the DC generator with its commutator end and
    brush rigging covers, the exciter, the bearing pedestals with oil sight glasses, the couplings, the coupling
    guards."""
    L, W = 56.0, 14.0
    ms = [B(0, -W / 2, 0, L, W / 2, 1.4)]
    for x in np.arange(2.0, L - 1.0, 4.0):
        ms.append(B(x - 0.15, -W / 2 - 0.2, 0.2, x + 0.15, -W / 2 + EPS, 1.2))
    zc = 1.4 + 6.4
    for x0, x1, R, col in ((4.0, 20.0, 6.0, 0), (28.0, 44.0, 6.2, 1), (49.0, 54.0, 3.4, 2)):
        ms.append(hcyl_x(x0, x1, 0, zc, R, 1.4 - EPS))
        ms.append(fins_x(x0 + 0.6, x1 - 0.6, zc, R, 14, 0.35, 0.3, 10, 170) if col == 0 else
                  U([hcyl_x(x - 0.25, x + 0.25, 0, zc, R + 0.25, 1.4 - EPS) for x in np.linspace(x0 + 1.0, x1 - 1.0, 4)]))
        ms.append(B(x0 + 1.0, -R - 0.4, 1.4 - EPS, x1 - 1.0, R + 0.4, zc - R * 0.6))
    for x in (2.6, 22.0, 26.4, 46.4):                                       # bearing pedestals
        ms.append(B(x - 1.0, -2.0, 1.4 - EPS, x + 1.0, 2.0, zc + 1.4))
        ms.append(hcyl_y(-2.0, 2.0, x, zc + 1.4, 1.0, zc))
        ms.append(CY(-2.15, -2.0 + EPS, x, zc - 1.6, 0.35, 12))
    ms.append(hcyl_x(0.0, L, 0, zc, 0.8, 1.4 - EPS))                          # shaft line
    for x in (24.2, 47.6):                                                   # coupling guards
        ms.append(D(hcyl_x(x - 1.4, x + 1.4, 0, zc, 2.6, 1.4 - EPS), B(x - 2, -3, zc + 0.8, x + 2, 3, zc + 3)) +
                  M.hull_points([(xx, y, z) for xx in (x - 1.4, x + 1.4) for y, z in ((-2.6, zc + 0.8), (2.6, zc + 0.8), (0, zc + 2.6))]))
    for k in range(4):                                                       # brush rigging covers at the commutator end
        a = math.radians(30 + k * 40)
        ms.append(M.hull_points([(x, 6.2 * math.cos(a) * s_, zc + 6.2 * math.sin(a) * 1.0) for x in (42.0, 44.0) for s_ in (0.85, 1.08)]
                                + [(x, 6.6 * math.cos(a), zc + 6.6 * math.sin(a)) for x in (42.0, 44.0)]))
    return U(ms)


def scene_mgset():
    s, zd, L = car(60.0)
    put(s, mg_set(), "Iron Gray Metallic", None, L / 2 - 28.0, 0, zd)
    return s


# ================================================================== 7. battery storage containers
@solid
def battery_container(L=ft(20.0) * 1.0, W=ft(8.0), H=ft(9.5)):
    """A battery energy storage container: the corrugated box with its corner castings, the double doors at each
    end with locking bars, the side access doors, two wall-hung HVAC units with grilles, the fire-suppression
    vent, the cable entry box, the warning placards (blank)."""
    ms = [B(0, -W / 2, 0, L, W / 2, H)]
    for x in np.arange(1.2, L - 1.0, 0.9):                                   # corrugation
        for o in (-1, 1):
            ms.append(B(x - 0.25, min(o * W / 2, o * (W / 2 + 0.2)), 0.6, x + 0.25, max(o * W / 2, o * (W / 2 + 0.2)), H - 0.6))
    for x in (0.0, L - 1.0):                                                 # corner castings
        for y in (-W / 2 - 0.2, W / 2 - 0.8):
            for z in (0.0, H - 0.8):
                ms.append(B(x, y, z, x + 1.0, y + 1.0, z + 0.8))
    for x, o in ((0.0, -1), (L, 1)):                                         # end doors and locking bars
        for y in np.linspace(-W / 2 + 1.0, W / 2 - 1.0, 4):
            ms.append(B(min(x, x + o * 0.3), y - 0.15, 1.0, max(x, x + o * 0.3), y + 0.15, H - 1.0))
        ms.append(B(min(x, x + o * 0.15), -0.05, 0.8, max(x, x + o * 0.15) + EPS, 0.05, H - 0.8))
    for x0 in (4.0, L - 12.0):                                               # HVAC units on the side
        ms.append(B(x0, -W / 2 - 2.0, 3.0, x0 + 6.0, -W / 2 + EPS, 13.0))
        ms.append(M.hull_points([(x, y, z) for x in (x0, x0 + 6.0) for y, z in ((-W / 2 + EPS, 1.0), (-W / 2 + EPS, 3.0), (-W / 2 - 2.0, 3.0))]))
        ms.append(louvres_y(x0 + 0.6, x0 + 5.4, 7.0, 12.4, -W / 2 - 2.0, -1))
        ms.append(D(CY(-W / 2 - 2.2, -W / 2 - 2.0 + EPS, x0 + 3.0, 5.0, 1.6, 32), CY(-W / 2 - 3, -W / 2 - 2.05, x0 + 3.0, 5.0, 1.3, 32)))
    ms.append(door_y(L / 2 - 1.6, L / 2 + 1.6, 0.8, 8.0, -W / 2 - 0.2, -1))
    ms.append(B(L / 2 - 2.0, W / 2 - EPS, 0.6, L / 2 + 2.0, W / 2 + 1.6, 4.0))       # cable entry box
    ms.append(C(L - 4.0, 0, H - EPS, H + 1.2, 0.8, 16))
    ms.append(C(L - 4.0, 0, H + 1.2 - EPS, H + 1.6, 1.2, 16))
    for x in (L / 2 + 3.0, L / 2 + 5.0):
        ms.append(B(x, -W / 2 - 0.35, 9.0, x + 1.4, -W / 2 - 0.2 + EPS, 10.4))
    return U(ms)


def scene_batteries():
    s, zd, L = car(53.0)
    for x in (L / 2 - 36.5, L / 2 + 36.5):
        put(s, battery_container(), "White", None, x - ft(10.0), 0, zd)
    return s


# ================================================================== 8. iso-phase bus
@solid
def isophase_section(L=40.0, R=3.4):
    """Three iso-phase bus duct runs side by side on their cradles: each enclosure tube with its welded flange
    joints and the cover bands, the inspection windows, a 90 degree elbow on the end of one, the cradles."""
    zb = 1.4
    ms = []
    for x in (4.0, L / 2, L - 4.0):
        ms.append(B(x - 1.0, -12.0, 0, x + 1.0, 12.0, zb))
    for i, y in enumerate((-8.0, 0.0, 8.0)):
        ms.append(B(0.0, y - 2.2, 0, L + (2.0 + R if y > 0 else 0.0), y + 2.2, zb))
        ms.append(hcyl_x(0.0, L, y, zb + R, R, zb - EPS))
        for x in np.linspace(1.0, L - 1.0, 5):
            ms.append(hcyl_x(x - 0.4, x + 0.4, y, zb + R, R + 0.35, zb - EPS))
        for x in (L * 0.3, L * 0.7):
            ms.append(B(x - 1.0, y - 1.0, zb + 2 * R - 0.4, x + 1.0, y + 1.0, zb + 2 * R + 0.25))
    ms.append(hcyl_x(L - EPS, L + 2.0 + R, 8.0, zb + R, R, zb - EPS))         # elbow turning up
    ms.append(C(L + 2.0, 8.0, zb + R, zb + 2 * R + 6.0, R, 48))
    ms.append(ball(L + 2.0, 8.0, zb + R, R))
    ms.append(C(L + 2.0, 8.0, zb + 2 * R + 6.0 - EPS, zb + 2 * R + 6.6, R + 0.4, 48))
    m = U(ms)
    return D(m, *[CX(-1, 1.0, y, zb + R, R - 0.4, 32) for y in (-8.0, 0.0, 8.0)])


def scene_isophase():
    s, zd, L = car(50.0)
    put(s, isophase_section(), "Light Gray", None, L / 2 - 50.0, 0, zd)
    put(s, isophase_section(), "Light Gray", None, L / 2 + 6.0, 0, zd)
    return s


# ================================================================== 9. E-house
@solid
def e_house(L=60.0, W=22.0, H=18.0):
    """A prefabricated electrical house on its structural skid base: the ribbed wall panels, two personnel doors
    with landings, the equipment double door, the HVAC units on the end, the cable entry boxes under the floor,
    the roof with its slight pitch and drip edge, lifting lugs on the base."""
    zb = 2.0
    ms = [B(0, -W / 2, 0, L, W / 2, zb)]
    for x in np.arange(0.0, L + 0.1, 6.0):
        ms.append(B(x - 0.4, -W / 2 - 0.3, 0, x + 0.4, W / 2 + 0.3, zb))
    for x in (2.0, L / 2, L - 2.0):                                         # lifting lugs
        for o in (-1, 1):
            ms.append(D(B(x - 0.8, min(o * W / 2, o * (W / 2 + 0.6)), 0.4, x + 0.8, max(o * W / 2, o * (W / 2 + 0.6)), zb + 1.0),
                        CY(-W, W, x, zb, 0.35, 12)))
    ms.append(B(0, -W / 2, zb - EPS, L, W / 2, H))
    for x in np.arange(1.0, L - 0.5, 1.6):                                   # panel ribs
        for o in (-1, 1):
            ms.append(B(x - 0.15, min(o * W / 2, o * (W / 2 + 0.25)), zb, x + 0.15, max(o * W / 2, o * (W / 2 + 0.25)), H - 0.6))
    ms.append(ext_x([(-W / 2 - 0.6, H - 0.6), (W / 2 + 0.6, H - 0.6), (W / 2 + 0.6, H), (0, H + 1.4), (-W / 2 - 0.6, H)], -0.6, L + 0.6))
    ms.append(ext_x([(-W / 2, H - 1.4), (W / 2, H - 1.4), (W / 2 + 0.6, H - 0.6 + EPS), (-W / 2 - 0.6, H - 0.6 + EPS)], -0.6, L + 0.6))
    for x0 in (8.0, L - 12.0):
        ms.append(door_y(x0, x0 + 3.2, zb, zb + 7.6, -W / 2 - 0.25, -1))
    ms.append(door_y(L / 2 - 4.0, L / 2 + 4.0, zb, zb + 9.0, -W / 2 - 0.25, -1))
    ms.append(B(L / 2 - 0.05, -W / 2 - 0.5, zb, L / 2 + 0.05, -W / 2 - 0.2, zb + 9.0))
    for y0 in (-W / 2 + 3.0, 2.0):                                          # HVAC units on the end
        ms.append(B(L - EPS, y0, zb + 6.0, L + 2.4, y0 + 6.0, zb + 12.0))
        ms.append(M.hull_points([(x, y, z) for y in (y0, y0 + 6.0) for x, z in ((L - EPS, zb + 3.6), (L - EPS, zb + 6.0), (L + 2.4, zb + 6.0))]))
        ms.append(louvres_x(y0 + 0.5, y0 + 5.5, zb + 6.6, zb + 11.4, L + 2.4, 1))
    return U(ms)


def scene_ehouse():
    s, zd, L = car(60.0)
    put(s, e_house(), "Light Gray", None, L / 2 - 30.0, 0, zd)
    return s


# ================================================================== 10. dry-type transformers
def dry_transformer(x, y, z, w=9.0, d=7.0, h=11.0):
    """A ventilated dry-type transformer enclosure: the louvred lower and upper panels, the bolted covers, the
    lifting holes in the top corners, the base channels with jacking pads, the nameplate."""
    ms = [B(0, 0, 0, w, d, 0.8), B(0.2, 0.2, 0.8 - EPS, w - 0.2, d - 0.2, h)]
    for y0, o in ((0.2, -1), (d - 0.2, 1)):
        ms.append(louvres_y(0.8, w - 0.8, 1.4, 3.6, y0, o))
        ms.append(louvres_y(0.8, w - 0.8, h - 3.0, h - 0.8, y0, o))
        ms.append(B(0.6, min(y0, y0 + o * 0.15), 4.2, w - 0.6, max(y0, y0 + o * 0.15), h - 3.6))
        for xx in (0.9, w - 0.9):
            for zz in (4.6, h - 4.0):
                ms.append(CY(min(y0 + o * 0.15, y0 + o * 0.3), max(y0 + o * 0.15, y0 + o * 0.3), xx, zz, 0.18, 6))
    ms.append(B(0.0, 0.0, h - EPS, w, d, h + 0.4))
    ms.append(nameplate_y(w / 2, 0.2, 5.5, 2.0, 1.2))
    return U(ms).translate([x, y, z])


@solid
def dry_crate():
    """Two dry-type transformers on a skid, banded."""
    ms = [B(-11.0, -4.5, 0, 11.0, 4.5, 1.0)]
    for x in (-9.8, 0.8):
        ms.append(dry_transformer(x, -3.5, 1.0 - EPS))
    m = U(ms)
    for x in (-5.3, 5.3):
        m = m + band_x(x, 0, 0, 8.6, 12.4, 0.15, 0.45)
    return m


def scene_drytx():
    s, zd, L = car(50.0)
    for i in range(6):
        put(s, dry_crate(), "Light Gray", None, 16.0 + i * 27.0, 0, zd)
    return s


# ================================================================== 11. HV bushings in crates
def bushing(x0, L, y, z, base):
    """A long condenser bushing lying along x: the porcelain with its sheds (alternating big and small), the
    mounting flange with its CT pocket, the oil end, the top terminal and expansion dome."""
    ms = [hcyl_x(x0, x0 + L * 0.6, y, z, 1.1, z - 1.1 - 0.4)]
    for i, xx in enumerate(np.arange(x0 + 1.0, x0 + L * 0.6 - 0.5, 0.9)):
        r = 2.0 if i % 2 == 0 else 1.6
        ms.append(hcyl_x(xx - 0.15, xx + 0.15, y, z, r, base))
    ms.append(hcyl_x(x0 + L * 0.6 - EPS, x0 + L * 0.6 + 1.0, y, z, 2.6, base))      # flange
    ms.append(hcyl_x(x0 + L * 0.6 + 1.0 - EPS, x0 + L * 0.6 + 4.0, y, z, 1.8, base))      # CT pocket
    ms.append(hcyl_x(x0 + L * 0.6 + 4.0 - EPS, x0 + L, y, z, 1.0, base))                  # oil end
    ms.append(hcyl_x(x0 - 2.0, x0 + EPS, y, z, 1.6, base))                                # expansion dome
    ms.append(hcyl_x(x0 - 3.0, x0 - 2.0 + EPS, y, z, 0.5, base))
    return U(ms)


@solid
def bushing_crate(L=44.0):
    """An open-sided shipping crate with two HV bushings lying in their cradles: the base, the end frames, the
    saddle boards shaped to each bushing, the top rails."""
    zb = 1.2
    ms = [B(-4.0, -6.0, 0, L + 1.0, 6.0, zb)]
    for x in (-4.0, L):
        ms.append(B(x, -6.0, zb - EPS, x + 1.0, 6.0, 7.0))
    for y in (-6.0, 5.2):
        ms.append(B(-4.0, y, 6.2, L + 1.0, y + 0.8, 7.0))
        for x in np.linspace(-3.0, L - 1.0, 6):
            ms.append(B(x, y, zb - EPS, x + 0.8, y + 0.8, 6.2 + EPS))
    for y in (-2.8, 2.8):
        ms.append(bushing(0.0, L, y, zb + 2.6, zb - EPS))
    return U(ms)


def scene_bushings():
    s, zd, L = car(50.0)
    for i in range(3):
        put(s, bushing_crate(), "Cocoa Brown", None, 10.0 + i * 52.0, 0, zd)
    return s


# ------------------------------------------------------------------ helpers for the power scenery
def post_insulator(x, y, z, h=4.0, r=0.5, sheds=4):
    """A station post insulator standing on z: the core, sheds with 45 degree undersides, the caps."""
    ms = [C(x, y, z, z + h, r, 16), C(x, y, z, z + 0.4, r + 0.4, 16), C(x, y, z + h - 0.4, z + h, r + 0.3, 16)]
    for zz in np.linspace(z + 0.9, z + h - 0.9, sheds):
        ms.append(C(x, y, zz - 0.45, zz, r, 16, r + 0.45))
        ms.append(C(x, y, zz - EPS, zz + 0.15, r + 0.45, 16, r))
    return U(ms)


def lattice_leg(p, q, w=0.7):
    return bar(p, q, w)


def lattice_box(x0, x1, y0, y1, z0, z1, n, w=0.55):
    """A square lattice column from z0 to z1: four corner angles, X bracing on each face (members at 45 degrees
    or steeper), struts at each panel point."""
    ms = []
    for x in (x0, x1):
        for y in (y0, y1):
            ms.append(B(x - w / 2, y - w / 2, z0, x + w / 2, y + w / 2, z1))
    zs = np.linspace(z0, z1, n + 1)
    for a, b in zip(zs[:-1], zs[1:]):
        for (p0, p1) in (((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):
            ms.append(bar((p0[0], p0[1], a + w / 2), (p1[0], p1[1], b - w / 2), w * 0.8))
            ms.append(bar((p1[0], p1[1], a + w / 2), (p0[0], p0[1], b - w / 2), w * 0.8))
            ms.append(bar((p0[0], p0[1], b - w / 2), (p1[0], p1[1], b - w / 2), w * 0.8))
    return U(ms)


# ================================================================== 12. substation dead-end structure
@solid
def deadend_structure():
    """A substation dead-end structure: two square lattice columns on their concrete piers, the lattice beam
    across the top (its bottom chord a bridge, its webs at 45 degrees), the shield-wire peaks, three post
    insulators with line terminals on the beam, the disconnect switch platform at one column, the ground grid
    pad."""
    S, Wc, H = 40.0, 3.0, 30.0
    ms = [B(-4.0, -4.0, 0, S + 4.0, 4.0, 0.6)]
    for x in (0.0, S):
        ms.append(B(x - 2.4, -2.4, 0.6 - EPS, x + 2.4, 2.4, 4.4))                   # piers
        ms.append(lattice_box(x - Wc / 2, x + Wc / 2, -Wc / 2, Wc / 2, 4.4 - EPS, H, 7))
        ms.append(M.hull_points([(x + dx, dy, H - EPS) for dx in (-Wc / 2, Wc / 2) for dy in (-Wc / 2, Wc / 2)] + [(x, 0, H + 4.0)]))  # peak
    zb0, zb1 = H - 3.0, H
    for y in (-Wc / 2, Wc / 2):                                                    # the beam
        ms.append(B(0, y - 0.3, zb0, S, y + 0.3, zb0 + 0.6))
        ms.append(B(0, y - 0.3, zb1 - 0.6, S, y + 0.3, zb1))
        xs = np.arange(Wc / 2, S - Wc / 2 + 0.1, 3.0)
        for a, b in zip(xs[:-1], xs[1:]):
            ms.append(bar((a, y, zb0 + 0.3), ((a + b) / 2, y, zb1 - 0.3), 0.45))
            ms.append(bar((b, y, zb0 + 0.3), ((a + b) / 2, y, zb1 - 0.3), 0.45))
    ms.append(B(0, -Wc / 2, zb1 - 0.6, S, Wc / 2, zb1))                           # the beam's top grating
    for x in (S * 0.25, S * 0.5, S * 0.75):
        ms.append(post_insulator(x, 0, zb1 - EPS, 4.0, 0.45, 4))
        ms.append(B(x - 0.8, -0.3, zb1 + 4.0 - EPS, x + 0.8, 0.3, zb1 + 4.6))
    ms.append(B(S - Wc / 2 - EPS, -2.6, 12.0, S + 4.0, 2.6, 12.6))                  # switch platform
    ms.append(M.hull_points([(S + Wc / 2, y, z) for y in (-2.6, 2.6) for z in (8.6, 12.0)] + [(S + 4.0, y, 12.0) for y in (-2.6, 2.6)]))
    for y in (-1.6, 0.0, 1.6):
        ms.append(post_insulator(S + 3.0, y, 12.6 - EPS, 3.0, 0.35, 3))
    ms.append(B(S + 2.4, -2.0, 15.6 - EPS, S + 3.6, 2.0, 16.0))
    return U(ms)


# ================================================================== 13. lattice transmission tower
@solid
def transmission_tower():
    """A double-circuit lattice transmission tower: the four legs tapering on their footings, X bracing panel by
    panel, three tiers of cross arms each side (bottom chords rising at 45 degrees to the tips), the shield-wire
    peak, line post insulators standing at the arm tips."""
    H = 88.0
    b0, b1 = 13.0, 3.4
    def half(z):
        return b0 / 2 + (b1 / 2 - b0 / 2) * min(z / (H * 0.72), 1.0)
    ms = [B(-b0 / 2 - 2.0, -b0 / 2 - 2.0, 0, b0 / 2 + 2.0, b0 / 2 + 2.0, 0.6)]       # the right-of-way pad
    for sx in (-1, 1):
        for sy in (-1, 1):
            ms.append(B(sx * b0 / 2 - 1.4, sy * b0 / 2 - 1.4, 0, sx * b0 / 2 + 1.4, sy * b0 / 2 + 1.4, 4.4))
            ms.append(bar((sx * half(0.6), sy * half(0.6), 0.6), (sx * half(H * 0.72), sy * half(H * 0.72), H * 0.72), 0.8))
            ms.append(bar((sx * half(H * 0.72), sy * half(H * 0.72), H * 0.72), (sx * b1 / 2, sy * b1 / 2, H), 0.7))
    zs = [4.4, 11.0, 18.0, 25.0, 32.0, 39.0, 45.0, 51.0, H * 0.72, 70.0, 77.0, H]
    for a, b in zip(zs[:-1], zs[1:]):
        ha, hb = half(a), half(b)
        for face in range(4):
            def P(t, z, h):
                # point on a face: t in -1..1 along the face
                if face == 0:
                    return (t * h, -h, z)
                if face == 1:
                    return (t * h, h, z)
                if face == 2:
                    return (-h, t * h, z)
                return (h, t * h, z)
            ms.append(bar(P(-1, a, ha), P(1, b, hb), 0.45))
            ms.append(bar(P(1, a, ha), P(-1, b, hb), 0.45))
            ms.append(bar(P(-1, b, hb), P(1, b, hb), 0.45))
    for z in (56.0, 66.0, 76.0):                                                # cross arms
        for o in (-1, 1):
            h = half(z)
            reach = 9.0 if z != 66.0 else 11.0
            for y in (-h, h):
                ms.append(bar((o * h, y, z), (o * (h + reach), y * 0.3, z), 0.5))                       # top chord
                hl = half(z - reach + 1.0)
                ms.append(bar((o * hl, y / h * hl, z - reach + 1.0), (o * (h + reach), y * 0.3, z), 0.5))   # bottom chord, 45 degrees
            ms.append(post_insulator(o * (h + reach - 0.6), 0, z + 0.2, 3.2, 0.35, 3))
    ms.append(M.hull_points([(x, y, H - EPS) for x in (-b1 / 2, b1 / 2) for y in (-b1 / 2, b1 / 2)] + [(0, 0, H + 5.0)]))
    return U(ms)


# ================================================================== 14. rotary converter substation
@solid
def rotary_substation():
    """An interurban-era rotary converter substation in brick: tall round-arched windows between pilasters, the
    big arched equipment door with its transom, the stone water table and the corbelled cornice, the clerestory
    monitor with its louvres, the roof's ventilators, the outdoor transformer bay on its pad, the lightning
    arrester rack on the wall."""
    L, W, H = 46.0, 24.0, 20.0
    zs = 0.6
    ms = [B(-2.0, -W / 2 - 10.0, 0, L + 2.0, W / 2 + 2.0, zs)]
    body = B(0, -W / 2, zs - EPS, L, W / 2, H)
    cuts = []
    def arch_y(x0, x1, z0, z1, y, o, depth=0.6):
        r = (x1 - x0) / 2
        prof = [(x0, z0), (x1, z0), (x1, z1 - r)] + [((x0 + x1) / 2 + r * math.cos(t), z1 - r + r * math.sin(t)) for t in np.linspace(0, math.pi, 16)] + [(x0, z1 - r)]
        return ext_y(prof, min(y - o * depth, y + o * 1), max(y - o * depth, y + o * 1))
    for x0 in np.arange(3.0, L - 4.0, 6.0):
        if abs(x0 + 2.0 - L / 2) < 4.0:
            continue
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            cuts.append(arch_y(x0, x0 + 4.0, 4.0, 15.0, y, o))
    cuts.append(arch_y(L / 2 - 4.5, L / 2 + 4.5, zs, 16.0, -W / 2, -1, 0.8))
    body = D(body, *cuts)
    ms.append(body)
    for x0 in np.arange(3.0, L - 4.0, 6.0):                                     # muntins in the arches
        if abs(x0 + 2.0 - L / 2) < 4.0:
            continue
        for y, o in ((-W / 2 + 0.45, -1), (W / 2 - 0.45, 1)):
            ms.append(B(x0 + 1.9, y - 0.1, 4.0, x0 + 2.1, y + 0.1, 13.6))
            for z in (7.0, 10.0, 13.0):
                ms.append(B(x0, y - 0.1, z, x0 + 4.0, y + 0.1, z + 0.2))
            ms.append(B(x0 - 0.3, min(y + o * 0.45, y + o * 0.8) - 0.0, 3.6, x0 + 4.3, max(y + o * 0.45, y + o * 0.8), 4.0))
    ms.append(B(L / 2 - 4.5, -W / 2 + 0.6, zs, L / 2 + 4.5, -W / 2 + 0.8, 11.5))     # equipment door leaves
    ms.append(B(L / 2 - 0.1, -W / 2 + 0.4, zs, L / 2 + 0.1, -W / 2 + 0.8, 11.5))
    ms.append(B(L / 2 - 4.5, -W / 2 + 0.6, 11.5, L / 2 + 4.5, -W / 2 + 0.8, 11.8))
    for x in np.arange(0.0, L + 0.1, 6.0):                                       # pilasters
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(x - 0.5, min(y, y + o * 0.45), zs - EPS, x + 0.5, max(y, y + o * 0.45), H))
    ms.append(D(B(-0.5, -W / 2 - 0.5, zs - EPS, L + 0.5, W / 2 + 0.5, 2.2), B(0.2, -W / 2 + 0.2, 0, L - 0.2, W / 2 - 0.2, 3)))  # water table
    for k, (dz, dd) in enumerate(((0.0, 0.25), (0.5, 0.5), (1.0, 0.75))):         # corbelled cornice
        ms.append(D(B(-dd, -W / 2 - dd, H - 1.5 + dz, L + dd, W / 2 + dd, H - 1.0 + dz), B(1, -W / 2 + 1, 0, L - 1, W / 2 - 1, H + 5)))
    ms.append(D(B(-0.5, -W / 2 + 0.4, H - EPS, L + 0.5, W / 2 - 0.4, H + 0.8), B(1.0, -W / 2 + 1.4, H, L - 1.0, W / 2 - 1.4, H + 2)))
    ms.append(B(1.0, -W / 2 + 1.4, H - EPS, L - 1.0, W / 2 - 1.4, H + 0.4))
    ms.append(B(4.0, -4.0, H + 0.4 - EPS, L - 4.0, 4.0, H + 4.0))                  # monitor
    ms.append(ext_x([(-5.0, H + 4.0 - EPS), (5.0, H + 4.0 - EPS), (0, H + 6.0)], 3.4, L - 3.4))
    for x0 in np.arange(5.0, L - 6.0, 4.0):
        ms.append(louvres_y(x0, x0 + 3.2, H + 1.0, H + 3.6, -4.0, -1))
        ms.append(louvres_y(x0, x0 + 3.2, H + 1.0, H + 3.6, 4.0, 1))
    # outdoor transformer bay
    for x in (8.0, 16.0, 24.0):
        ms.append(B(x - 2.6, -W / 2 - 8.0, zs - EPS, x + 2.6, -W / 2 - 3.0, zs + 0.6))
        ms.append(tank_z(x, -W / 2 - 5.5, zs + 0.6 - EPS, zs + 7.0, 2.0, 0.2))
        for k in range(3):
            ms.append(post_insulator(x - 1.0 + k * 1.0, -W / 2 - 5.5, zs + 6.6, 2.0, 0.25, 2))
        for a in (0.0, math.pi):
            ms.append(B(x + 2.0 * math.cos(a) - 0.2 - (a > 0) * 1.2 + 0.0, -W / 2 - 7.0, zs + 1.6, x + 2.0 * math.cos(a) + 0.2 + (a == 0) * 1.2, -W / 2 - 4.0, zs + 6.0))
    return U(ms)


# ================================================================== 15. wood pole substation
@solid
def pole_substation():
    """A small distribution substation on wood poles: two H-frame structures (round poles, double crossarms with
    their braces at 45 degrees), a platform between the second H-frame's poles carrying three pole-type
    transformers, cutouts and arresters on the arms, a regulator on its pad, the chain-link fence and gate."""
    ms = [B(-4.0, -12.0, 0, 44.0, 12.0, 0.6)]
    for x0 in (4.0, 26.0):
        for y in (-6.0, 6.0):
            ms.append(C(x0, y, 0.6 - EPS, 36.0, 0.75, 16, 0.6))                         # poles, tapered
        for z in (30.0, 33.0):
            ms.append(B(x0 - 0.5, -9.0, z, x0 + 0.5, 9.0, z + 0.7))                     # crossarms (bridging)
        for y in (-6.0, 6.0):
            for o in (-1, 1):
                ms.append(bar((x0, y + o * 2.4, 30.0), (x0, y, 27.6), 0.4))                    # crossarm braces
        for y in (-7.5, 0.0, 7.5):
            ms.append(post_insulator(x0, y, 33.7 - EPS, 2.0, 0.25, 2))
    ms.append(B(25.0, -7.0, 14.0, 27.0, 7.0, 15.0))                                    # transformer platform
    ms.append(M.hull_points([(x, y, z) for x in (25.0, 27.0) for y, z in ((-6.0, 12.0), (6.0, 12.0), (-7.0, 14.0), (7.0, 14.0))]))
    for y in (-4.0, 0.0, 4.0):
        ms.append(tank_z(26.0, y, 15.0 - EPS, 21.0, 1.6, 0.2))
        ms.append(post_insulator(26.0, y, 20.8, 1.8, 0.2, 2))
    ms.append(B(12.0, -3.0, 0.6 - EPS, 18.0, 3.0, 1.4))                               # regulator pad
    ms.append(tank_z(15.0, 0.0, 1.4 - EPS, 8.0, 2.2, 0.25))
    for x in np.arange(13.4, 16.8, 0.8):
        ms.append(B(x, -2.8, 2.0, x + 0.3, -1.0, 7.0))
    for k in range(3):
        ms.append(post_insulator(14.0 + k * 1.0, 0.0, 7.6, 2.0, 0.2, 2))
    # chain-link fence: posts, a thin mesh panel (scored), top rail
    fence = []
    for (p, q) in (((-3.0, -11.0), (43.0, -11.0)), ((43.0, -11.0), (43.0, 11.0)), ((43.0, 11.0), (-3.0, 11.0)), ((-3.0, 11.0), (-3.0, 3.0)), ((-3.0, -3.0), (-3.0, -11.0))):
        L_ = math.hypot(q[0] - p[0], q[1] - p[1])
        ang = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
        pan = B(0, -0.12, 0.6 - EPS, L_, 0.12, 7.0)
        pan = D(pan, *[B(t, -1, 1.0, t + 0.12, 1, 6.6) for t in np.arange(0.6, L_ - 0.4, 0.6)])
        pan = pan + B(0, -0.25, 6.8, L_, 0.25, 7.2)
        for t in np.arange(0.0, L_ + 0.1, 4.0):
            pan = pan + C(min(t, L_), 0, 0.6 - EPS, 7.6, 0.3, 10)
        fence.append(pan.rotate([0, 0, ang]).translate([p[0], p[1], 0]))
    ms += fence
    return U(ms)


# ================================================================== 16. pad-mount transformers
def padmount(x, y, z, w=6.0, d=5.0, h=5.4):
    """A pad-mount transformer: the concrete pad, the cabinet with sloped-front hood, the double doors with
    their penta-head latch, the cooling fins on the back, the lifting lugs, the warning placard (blank)."""
    ms = [B(-0.8, -0.8, 0, w + 0.8, d + 0.8, 0.6)]
    ms.append(B(0, 0, 0.6 - EPS, w, d, h))
    ms.append(M.hull_points([(xx, yy, zz) for xx in (0, w) for yy, zz in ((0, h - EPS), (d, h - EPS), (0.8, h + 0.6), (d, h + 0.6))]))
    ms.append(B(0.4, -0.12, 1.0, w / 2 - 0.1, EPS, h - 0.4))
    ms.append(B(w / 2 + 0.1, -0.12, 1.0, w - 0.4, EPS, h - 0.4))
    ms.append(B(w / 2 - 0.3, -0.3, 2.6, w / 2 + 0.3, -0.1, 3.2))
    for xx in np.arange(0.8, w - 0.6, 0.6):
        ms.append(B(xx, d - EPS, 1.2, xx + 0.2, d + 0.7, h - 0.8))
    for xx in (0.2, w - 0.8):
        for yy in (0.2, d - 0.8):
            ms.append(B(xx, yy, h + 0.4, xx + 0.6, yy + 0.6, h + 1.0))
    ms.append(B(1.0, -0.2, h - 1.8, 2.0, -0.1, h - 0.9))
    return U(ms).translate([x, y, z])


@solid
def padmount_pair():
    return U([padmount(0.0, 0.0, 0.0), padmount(7.4, 0.0, 0.0, 5.0, 4.4, 4.6)])


# ================================================================== 17. pole-mount transformer cans
def can(x, y, z, r=1.8, h=4.6):
    """A pole-type distribution transformer can: the tank with its cover and bushings, the hanger bracket, the
    tap changer handle, the ground lug."""
    ms = [tank_z(x, y, z, z + h, r, 0.25)]
    ms.append(C(x, y, z + h - 0.3, z + h + 0.3, r + 0.15, 32))
    for dx in (-0.8, 0.8):
        ms.append(C(x + dx, y - 0.4, z + h + 0.3 - EPS, z + h + 1.6, 0.25, 12))
        ms.append(C(x + dx, y - 0.4, z + h + 0.7, z + h + 0.9, 0.45, 12, 0.25))
    ms.append(B(x - 0.6, y + r - 0.3, z + 1.0, x + 0.6, y + r + 0.6, z + h - 0.8))
    ms.append(B(x - r - 0.3, y - 0.2, z + 2.2, x - r + 0.3, y + 0.2, z + 2.8))
    return U(ms)


@solid
def can_pallet():
    """Three pole-type transformers on a pallet, banded."""
    w, d = 14.0, 5.6
    ms = [pallet(w, d, 1.4)]
    for x in (2.6, 7.0, 11.4):
        ms.append(can(x, d / 2, 1.4 - EPS))
    return U(ms)


# ================================================================== 18. arresters and CTs
@solid
def arrester_rack():
    """A steel stand of three station arresters and three current transformers: the channel base, the arresters
    with their sheds and grading rings (on their caps), the CTs with their tank, sheds and dome heads, the
    junction box."""
    ms = [B(-1.0, -3.0, 0, 25.0, 3.0, 0.8)]
    for x in (0.0, 24.0):
        ms.append(B(x - 0.6, -2.4, 0.8 - EPS, x + 0.6, 2.4, 1.6))
    ms.append(B(-0.6, -2.4, 0.8 - EPS, 24.6, -1.4, 1.6))
    ms.append(B(-0.6, 1.4, 0.8 - EPS, 24.6, 2.4, 1.6))
    for x in (2.0, 6.0, 10.0):
        ms.append(C(x, 0, 0.8 - EPS, 1.6, 1.2, 16))
        ms.append(post_insulator(x, 0, 1.6 - EPS, 9.0, 0.6, 7))
        ms.append(C(x, 0, 10.6 - EPS, 11.4, 0.7, 16))
    for x in (14.6, 19.0, 23.0):
        ms.append(C(x, 0, 0.8 - EPS, 3.0, 1.6, 24))
        ms.append(post_insulator(x, 0, 3.0 - EPS, 6.0, 0.7, 5))
        ms.append(rev([(0, 0), (1.0, 0), (1.6, 0.8), (1.6, 2.0), (0, 2.8)], 24).translate([x, 0, 9.0 - EPS]))
    ms.append(B(11.6, -2.4, 0.8 - EPS, 13.4, -1.0, 3.6))
    return U(ms)


# ================================================================== 19. cable tray and conduit
@solid
def tray_bundle(L=40.0):
    """A banded bundle of ladder-type cable tray sections nested two wide, three high: the side rails and the
    rungs showing on top, the splice plates."""
    ms = []
    for k in range(3):
        z = k * 1.5
        for y in (-3.0, 3.0):
            if k < 2:
                ms.append(B(0, y - 2.8, z, L, y + 2.8, z + 1.5))
            ms.append(B(0, y - 2.8, z, L, y - 2.4, z + 1.5))
            ms.append(B(0, y + 2.4, z, L, y + 2.8, z + 1.5))
            ms.append(B(0, y - 2.4 - EPS, z, L, y + 2.4 + EPS, z + 0.3))
            if k == 2:
                for x in np.arange(1.0, L - 0.5, 1.6):
                    ms.append(B(x, y - 2.4, z + 0.3 - EPS, x + 0.4, y + 2.4, z + 0.6))
    for x in (1.0, L - 3.0):
        ms.append(B(x, -5.9, 0.2, x + 2.0, -5.8 + EPS, 4.2))
    m = U(ms)
    for x in (8.0, L - 8.0):
        m = m + band_x(x, 0, 0, 11.6, 4.5, 0.15, 0.4)
    return m


@solid
def conduit_bundle(L=40.0, r=0.6):
    """A bundle of rigid conduit in two layers with couplings on one end, on two wood strips."""
    ms = [D(B(0, -5.0, 0, L + 1.0, 5.0, 0.8), *[B(-1, y - 0.06, 0.6, L + 2, y + 0.06, 1) for y in (-2.5, 0.0, 2.5)])]   # plank deck
    for k in range(2):
        for i in range(7 - k):
            y = (i - (6 - k) / 2) * (2 * r - 0.05)
            z = 0.8 + r + k * (2 * r - 0.05) * math.sqrt(3) / 2
            ms.append(hcyl_x(0.0, L, y, z, r, 0.8 - EPS if k == 0 else None))
            ms.append(hcyl_x(L - EPS, L + 1.0, y, z, r + 0.15, 0.8 - EPS if k == 0 else None))
    m = U(ms)
    return D(m, *[CX(-1, 1.0, (i - 3) * (2 * r - 0.05), 0.8 + r, r * 0.6, 12) for i in range(7)])


# ================================================================== 20. motor control centers
@solid
def mcc_lineup(n=4, w=5.0, d=5.0, h=14.0):
    """A motor control center lineup: vertical sections, each with its stacked starter buckets (doors with
    disconnect handles and pilot lights), the wireway door, the top hat, the end covers, the shipping base."""
    L = n * w
    ms = [B(-0.4, -0.4, 0, L + 0.4, d + 0.4, 0.8), B(0, 0, 0.8 - EPS, L, d, h)]
    for i in range(n):
        x0 = i * w
        for zb in np.arange(1.4, h - 2.5, 2.4):
            ms.append(B(x0 + 0.3, -0.12, zb, x0 + w - 1.6, EPS, zb + 2.2))
            ms.append(B(x0 + 0.7, -0.4, zb + 0.8, x0 + 1.0, -0.1, zb + 1.6))
            ms.append(CY(-0.3, -0.1, x0 + w - 2.2, zb + 1.7, 0.18, 8))
        ms.append(B(x0 + w - 1.4, -0.12, 1.4, x0 + w - 0.3, EPS, h - 1.0))
        ms.append(B(x0 - 0.05, -0.15, 0.8, x0 + 0.05, EPS, h))
    ms.append(B(-0.2, -0.2, h - EPS, L + 0.2, d + 0.2, h + 1.2))
    return U(ms)


@solid
def vfd_panels():
    """Two free-standing VFD cabinets with their door fans and keypads, and a wall-hung panelboard on a unistrut
    stand."""
    ms = [B(-0.4, -0.4, 0, 16.4, 5.4, 0.8)]
    for x0 in (0.0, 6.0):
        ms.append(B(x0, 0, 0.8 - EPS, x0 + 5.4, 5.0, 13.0))
        ms.append(louvres_y(x0 + 0.8, x0 + 4.6, 2.0, 4.0, 0, -1))
        ms.append(D(CY(-0.3, EPS, x0 + 2.7, 10.0, 1.2, 24), CY(-1, -0.15, x0 + 2.7, 10.0, 0.9, 24)))
        ms.append(B(x0 + 2.0, -0.25, 6.6, x0 + 3.4, EPS, 7.8))
        ms.append(B(x0 + 4.6, -0.4, 5.0, x0 + 4.9, EPS, 7.0))
    for x in (12.6, 15.6):
        ms.append(B(x - 0.3, 3.4, 0.8 - EPS, x + 0.3, 4.0, 13.0))
    ms.append(B(12.0, 2.4, 3.0, 16.2, 3.4 + EPS, 11.0))
    ms.append(B(12.4, 2.2, 3.4, 15.8, 2.4 + EPS, 10.6))
    return U(ms)


ENTRIES = [
    entry("bigmotor", "L", "Large Induction Motor Load", 1,
          "Two big fan-cooled induction motors on their skids for a 50 ft flatcar: the finned frames on cast feet, the drive-end "
          "shields and bearing caps, the shafts with keyways, the fan cowls with grilles, the terminal boxes on 45 degree "
          "bases with conduit hubs, lifting eyes and nameplates.",
          [_p("Big-motor", big_motor, "Marine Blue", 2)],
          "21.99", "HO Scale Large Electric Motors on Skids | Industrial Machinery Flatcar Load | Printed | 1:87",
          ["electric motor", "induction motor", "machinery load", "power plant", "industrial", "factory", "heavy load",
           "electrical", "ho scale load"],
          _x("HO Scale Large Electric Motors on Skids Industrial Machinery Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Blue"), scene=scene_bigmotor),
    entry("tractionmotors", "L", "Traction Motors Load", 1,
          "Six pallets of nose-suspended locomotive traction motors for a 50 ft flatcar, two to a pallet: the frames with "
          "inspection covers, nose lugs, axle bearing caps, gear cases, armature shafts and pinions, lead cleats. Pallet wood "
          "below, black motors above, one colour change.",
          [_p("Traction-pallet", traction_pallet, "Caramel", 6, (1.6, "Black"))],
          "19.99", "HO Scale Locomotive Traction Motors on Pallets | Shop Parts Flatcar Load | Printed | 1:87",
          ["traction motor", "locomotive parts", "diesel shop", "engine terminal", "railroad", "parts load",
           "electrical", "industrial", "ho scale load"],
          _x("HO Scale Locomotive Traction Motors on Pallets Shop Parts Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Wood, Black"), scene=scene_tractionmotors),
    entry("switchgear", "L", "Metal-Clad Switchgear Load", 1,
          "Two lineups of metal-clad switchgear for a 50 ft flatcar, six cubicles each: breaker and relay doors with hinges, "
          "handles, windows, meters and switches, louvres, roof relief flaps, rear covers with bolts, lifting angles.",
          [_p("Switchgear-lineup", switchgear, "Light Gray", 2)],
          "19.99", "HO Scale Metal Clad Switchgear Lineups | Electrical Equipment Flatcar Load | Printed | 1:87",
          ["switchgear", "electrical", "substation", "power plant", "industrial", "factory", "equipment load",
           "utility", "ho scale load"],
          _x("HO Scale Metal Clad Switchgear Lineups Electrical Equipment Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Light Gray"), scene=scene_switchgear),
    entry("reactors", "L", "Air-Core Reactors Load", 1,
          "Four stacks of dry-type air-core reactors for a 50 ft flatcar, two coils a stack on stubby post insulators: the "
          "coils with their cooling ducts, the spider arms top and bottom, the terminals, the shipping bases.",
          [_p("Reactor-stack", reactor_stack, "Light Gray", 4)],
          "19.99", "HO Scale Air Core Reactors | Substation Equipment Flatcar Load | Printed | 1:87",
          ["reactor", "substation", "electrical", "utility", "power grid", "equipment load", "transmission",
           "industrial", "ho scale load"],
          _x("HO Scale Air Core Reactors Substation Equipment Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Light Gray"), scene=scene_reactors),
    entry("syncondenser", "L", "Synchronous Condenser Load", 1,
          "A synchronous condenser for a 60 ft flatcar, shipped without its bearings: the banded cylindrical frame on its "
          "sole plates, the end shields with blanked bearing pockets, two coolers on top with louvres and water boxes, the "
          "terminal enclosure with three bushings, the nameplate, the shipping skid.",
          [_p("Synchronous-condenser", sync_condenser, "Mistletoe Green", 1)],
          "24.99", "HO Scale Synchronous Condenser | Power Grid Heavy Machinery Flatcar Load | Printed | 1:87",
          ["synchronous", "generator", "power plant", "substation", "heavy load", "electrical", "utility",
           "machinery load", "ho scale load"],
          _x("HO Scale Synchronous Condenser Power Grid Heavy Machinery Flatcar Load 1:87", "a 60 ft flatcar", MOD,
             "Green"), scene=scene_syncondenser),
    entry("mgset", "L", "Motor-Generator Set Load", 1,
          "A motor-generator set on its common bedplate for a 60 ft flatcar: the finned AC motor, the banded DC generator "
          "with its brush rigging covers, the exciter, four bearing pedestals with sight glasses, the shaft line and the "
          "coupling guards.",
          [_p("MG-set", mg_set, "Iron Gray Metallic", 1)],
          "22.99", "HO Scale Motor Generator Set on Bedplate | Mill or Mine Power Flatcar Load | Printed | 1:87",
          ["motor generator", "mg set", "generator", "steel mill", "mine", "electrical", "machinery load",
           "industrial", "ho scale load"],
          _x("HO Scale Motor Generator Set on Bedplate Mill Mine Power Flatcar Load 1:87", "a 60 ft flatcar", ALL,
             "Iron Gray"), scene=scene_mgset),
    entry("batteries", "L", "Battery Storage Containers Load", 1,
          "Two battery energy storage containers for a 53 ft flatcar: corrugated boxes with corner castings, end doors with "
          "locking bars, wall-hung HVAC units with grilles and fans, the side access door, the cable entry box, the "
          "fire-suppression vent and blank warning placards.",
          [_p("Battery-container", battery_container, "White", 2)],
          "19.99", "HO Scale Battery Energy Storage Containers | Modern Utility Flatcar Load | Printed | 1:87",
          ["battery storage", "energy storage", "container", "solar farm", "utility", "electrical", "modern",
           "power grid", "ho scale load"],
          _x("HO Scale Battery Energy Storage Containers Modern Utility Flatcar Load 1:87", "a 53 ft flatcar",
             "Modern (2010s-present)", "White"), scene=scene_batteries),
    entry("isophase", "L", "Iso-Phase Bus Duct Load", 1,
          "Two sets of isolated-phase bus duct for a 50 ft flatcar, three runs a set on cradles: the enclosure tubes with "
          "flange joints, the inspection windows, open ends, and an elbow turning up on one run.",
          [_p("Iso-phase-bus", isophase_section, "Light Gray", 2)],
          "19.99", "HO Scale Isolated Phase Bus Duct Sections | Power Plant Flatcar Load | Printed | 1:87",
          ["bus duct", "power plant", "generator", "electrical", "utility", "industrial", "equipment load",
           "substation", "ho scale load"],
          _x("HO Scale Isolated Phase Bus Duct Sections Power Plant Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Light Gray"), scene=scene_isophase),
    entry("ehouse", "L", "E-House Module Load", 1,
          "A prefabricated electrical house for a 60 ft flatcar: the structural skid base with lifting lugs, the ribbed wall "
          "panels, two personnel doors and the equipment double door, the pitched roof with its drip edge, two HVAC units "
          "on the end.",
          [_p("E-house", e_house, "Light Gray", 1)],
          "22.99", "HO Scale E-House Electrical Building Module | Oversize Flatcar Load | Printed | 1:87",
          ["e house", "electrical", "building module", "oversize load", "substation", "oil field", "industrial",
           "utility", "ho scale load"],
          _x("HO Scale E-House Electrical Building Module Oversize Flatcar Load 1:87", "a 60 ft flatcar", MOD,
             "Light Gray"), scene=scene_ehouse),
    entry("drytx", "L", "Dry-Type Transformers Load", 1,
          "Six skids of dry-type transformers for a 50 ft flatcar, two to a skid: the ventilated enclosures with louvred "
          "panels, bolted covers, base channels, nameplates, banded to the skids.",
          [_p("Dry-transformer-skid", dry_crate, "Light Gray", 6)],
          "17.99", "HO Scale Dry Type Transformers on Skids | Electrical Equipment Flatcar Load | Printed | 1:87",
          ["transformer", "dry type", "electrical", "factory", "utility", "equipment load", "industrial",
           "substation", "ho scale load"],
          _x("HO Scale Dry Type Transformers on Skids Electrical Equipment Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Light Gray"), scene=scene_drytx),
    entry("bushings", "L", "HV Bushings in Crates Load", 1,
          "Three open shipping crates of high-voltage condenser bushings for a 50 ft flatcar, two to a crate in their "
          "cradles: the porcelains with alternating sheds, flanges, CT pockets, oil ends and expansion domes.",
          [_p("Bushing-crate", bushing_crate, "Cocoa Brown", 3)],
          "18.99", "HO Scale High Voltage Bushings in Crates | Substation Parts Flatcar Load | Printed | 1:87",
          ["bushings", "insulators", "substation", "transformer", "electrical", "utility", "power grid",
           "crate load", "ho scale load"],
          _x("HO Scale High Voltage Bushings in Crates Substation Parts Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Brown"), scene=scene_bushings),
    entry("deadend", "S", "Substation Dead-End Structure", 1,
          "A substation dead-end structure about 34 mm tall: two square lattice columns on concrete piers, the lattice beam "
          "with its 45 degree webs, the shield-wire peaks, three post insulators with line terminals, the disconnect "
          "switch platform with its insulators.",
          [_p("Dead-end-structure", deadend_structure, "Silver", 1)],
          "19.99", "HO Scale Substation Dead End Lattice Structure | Power Scenery | Printed | 1:87",
          ["substation", "lattice", "power lines", "utility", "electrical", "power grid", "ho scenery",
           "transmission", "industrial"],
          _x("HO Scale Substation Dead End Lattice Structure Power Scenery 1:87", "scenery (about 48 x 34 mm)", ALL,
             "Silver")),
    entry("txtower", "S", "Lattice Transmission Tower", 1,
          "A double-circuit lattice transmission tower about 93 mm tall: four tapering legs on their footings, X bracing panel "
          "by panel, three tiers of cross arms each side with their 45 degree bottom chords, line post insulators at the "
          "tips, the shield-wire peak.",
          [_p("Transmission-tower", transmission_tower, "Silver", 1)],
          "19.99", "HO Scale Lattice Transmission Tower Double Circuit | Power Line Scenery | Printed | 1:87",
          ["transmission tower", "power lines", "lattice tower", "utility", "electrical", "power grid", "ho scenery",
           "high voltage", "landmark"],
          _x("HO Scale Lattice Transmission Tower Double Circuit Power Line Scenery 1:87", "scenery (about 93 mm tall)",
             ALL, "Silver")),
    entry("rotarysub", "S", "Rotary Converter Substation", 1,
          "An interurban-era rotary converter substation in brick: tall round-arched windows with muntins between pilasters, "
          "the big arched equipment door, the stone water table, the corbelled cornice, the louvred clerestory monitor, and "
          "the outdoor transformer bay with three transformers and their radiators.",
          [_p("Rotary-substation", rotary_substation, "Red", 1)],
          "27.99", "HO Scale Interurban Rotary Converter Substation Brick Building | Scenery | Printed | 1:87",
          ["substation", "interurban", "trolley", "brick building", "electrical", "utility", "ho scenery",
           "traction power", "building"],
          _x("HO Scale Interurban Rotary Converter Substation Brick Building Scenery 1:87", "scenery (about 50 x 36 mm)",
             "Steam (1900s-1950s)", "Brick Red")),
    entry("polesub", "S", "Wood Pole Substation", 1,
          "A small distribution substation on wood poles: two H-frames with round tapered poles, double crossarms and 45 "
          "degree braces, post insulators, a platform of three pole-type transformers, a regulator on its pad, and the "
          "chain-link fence with its gate opening. No picket fences here.",
          [_p("Pole-substation", pole_substation, "Cocoa Brown", 1)],
          "22.99", "HO Scale Wood Pole Distribution Substation with Fence | Utility Scenery | Printed | 1:87",
          ["substation", "utility poles", "power lines", "electrical", "utility", "small town", "ho scenery",
           "transformer", "rural"],
          _x("HO Scale Wood Pole Distribution Substation with Fence Utility Scenery 1:87", "scenery (about 48 x 24 mm)",
             ALL, "Brown")),
    entry("padmounts", "D", "Pad-Mount Transformers Pack", 2,
          "Two pairs of pad-mount transformers on their concrete pads: the cabinets with sloped hoods, double doors and "
          "latches, the cooling fins on the back, lifting lugs and blank warning placards.",
          [_p("Pad-mount-pair", padmount_pair, "Mistletoe Green", 2)],
          "10.99", "HO Scale Pad Mount Transformers 4 pc | Modern Town and Industry Details | Printed | 1:87",
          ["pad mount", "transformer", "utility", "electrical", "modern", "town details", "ho details",
           "industrial", "power grid"],
          _x("HO Scale Pad Mount Transformers 4 pc Modern Town and Industry Details 1:87", "detail parts",
             "Modern (1970s-present)", "Green")),
    entry("cans", "D", "Pole Transformer Cans Pack", 2,
          "Two pallets of pole-type distribution transformers, three to a pallet: the tanks with covers, bushings with "
          "sheds, hanger brackets, tap handles and ground lugs. For a utility yard or a flatcar.",
          [_p("Can-pallet", can_pallet, "Caramel", 2, (1.4, "Gray"))],
          "10.99", "HO Scale Pole Transformer Cans on Pallets 6 pc | Utility Yard Details | Printed | 1:87",
          ["transformer", "utility poles", "utility yard", "electrical", "power lines", "pallets", "ho details",
           "loading dock", "power grid"],
          _x("HO Scale Pole Transformer Cans on Pallets 6 pc Utility Yard Details 1:87", "detail parts", ALL,
             "Wood, Gray")),
    entry("arresters", "D", "Arresters and CTs Pack", 2,
          "A steel stand of three station lightning arresters and three current transformers with sheds, grading caps and "
          "dome heads, and the junction box. Two stands a pack.",
          [_p("Arrester-rack", arrester_rack, "Light Gray", 2)],
          "10.99", "HO Scale Substation Arresters and Current Transformers 2 Stands | Details | Printed | 1:87",
          ["substation", "arrester", "insulators", "electrical", "utility", "power grid", "ho details",
           "transmission", "industrial"],
          _x("HO Scale Substation Arresters and Current Transformers 2 Stands Details 1:87", "detail parts", MOD,
             "Light Gray")),
    entry("traycond", "D", "Cable Tray and Conduit Pack", 2,
          "Construction stock for a plant or substation job: two banded bundles of ladder cable tray nested two wide and three "
          "high with their splice plates, and two bundles of rigid conduit with couplings on wood strips.",
          [_p("Tray-bundle", tray_bundle, "Silver", 2), _p("Conduit-bundle", conduit_bundle, "Silver", 2)],
          "10.99", "HO Scale Cable Tray and Conduit Bundles 4 pc | Industrial Job Site Details | Printed | 1:87",
          ["cable tray", "conduit", "electrical", "construction", "industrial", "job site", "ho details",
           "gondola load", "factory"],
          _x("HO Scale Cable Tray and Conduit Bundles 4 pc Industrial Job Site Details 1:87", "detail parts", MOD,
             "Silver")),
    entry("mcc", "D", "Motor Control Centers Pack", 2,
          "Plant electrical room gear: a four-section motor control center with stacked starter buckets, handles and pilot "
          "lights, and two VFD cabinets with door fans and keypads beside a panelboard on its unistrut stand.",
          [_p("MCC-lineup", mcc_lineup, "Light Gray", 1), _p("VFD-panels", vfd_panels, "Light Gray", 1)],
          "10.99", "HO Scale Motor Control Center and VFD Cabinets 2 pc | Plant Electrical Details | 1:87",
          ["motor control", "electrical", "factory", "industrial", "control panel", "power plant", "ho details",
           "mill interior", "e house"],
          _x("HO Scale Motor Control Center and VFD Cabinets 2 pc Plant Electrical Detail 1:87", "detail parts", MOD,
             "Light Gray")),
]
