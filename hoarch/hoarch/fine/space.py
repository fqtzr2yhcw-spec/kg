"""Fine-detail series: space. Spacecraft hardware as it ships (station modules, capsules, satellites, array
crates, truss segments, airlocks, heat shields, docking adapters, telescope tubes, arm booms, a test chamber,
propellant spheres), space-center and future-world scenery, and ground support detail packs. Generic designs,
no agency marks. For the 0.2 mm nozzle."""
import math

import numpy as np
from manifold3d import Manifold as M

from .kit import (pallet, B, Bc, C, CX, CY, D, EPS, U, ball, bar, cs, dish_up, door_x, door_y, ext_x, ext_y, ext_z, flange_z,
                  ft, gas_cylinder, girth_x, handrail, hcyl_x, hcyl_y, keel_cs, ladder, louvres_y, rev, rev_x, stairs,
                  tank_x, tank_z, truss_plane, lattice_tower, timber_y)
from .base import _p, car, entry, piece as solid, put


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


def _ring_x(x, zc, R, w=0.4, h=0.2, base=None):
    """A raised ring round a horizontal shell at x (only the ring: the shell inside stays as it is)."""
    return D(girth_x(x, 0, zc, R, w, h, base), CX(x - 1, x + 1, 0, zc, R - 0.3, 96))


def _cradle(x, W, h, r, zc, t=3.0):
    m = B(x - t / 2, -W / 2, 0, x + t / 2, W / 2, h)
    m = D(m, CX(x - t, x + t, 0, zc, r, 96))
    return U(m, B(x - t / 2 - 1.0, -W / 2, 0, x + t / 2 + 1.0, W / 2, 0.8))


# ================================================================== 1. station module
@solid
def station_module():
    """A pressurized station module in its shipping cradles: the cylinder with the debris shield panels in rows,
    the end cones with their berthing ports, the handrails along the top, the trunnion pins and keel pin, the
    grapple fixture."""
    L, R = 54.0, 8.6
    zc = R + 2.8
    ms = [hcyl_x(4.0, L - 4.0, 0, zc, R, zc - R - 0.4)]
    prof = [(0.0, 0.0), (R, 0.0), (R - 4.0, 4.0 + EPS), (0.0, 4.0 + EPS)]     # end cones at 45 degrees
    cone = rev_x(prof, 0.0, 0, 0, 72)
    ms.append(cone.mirror([1, 0, 0]).translate([4.0 + EPS, 0, zc]))
    ms.append(cone.translate([L - 4.0 - EPS, 0, zc]))
    ms.append(hcyl_x(-0.8, EPS, 0, zc, R * 0.5))                          # berthing ports
    ms.append(hcyl_x(L - EPS, L + 0.8, 0, zc, R * 0.5))
    for x in np.linspace(6.0, L - 6.0, 7):                              # debris shield panel seams
        ms.append(_ring_x(x, zc, R, 0.35, 0.15, zc - R - 0.4))
    for y in (-2.0, 2.0):                                               # handrails along the top
        ms.append(B(8.0, y - 0.2, zc + R - 0.3, L - 8.0, y + 0.2, zc + R + 0.9))
        for x in np.linspace(8.0, L - 8.0, 9):
            ms.append(Bc(x, y, zc + R - 0.3, 0.4, 0.4, 1.2))
    for x in (12.0, L - 12.0):                                         # trunnion pins
        for o in (-1, 1):
            ms.append(hcyl_y(min(o * R - 0.5 * o, o * (R + 1.4)), max(o * R - 0.5 * o, o * (R + 1.4)), x, zc, 0.7))
    ms.append(Bc(L / 2, 0, zc + R - 0.6, 3.0, 3.0, 1.2))               # grapple fixture
    ms.append(C(L / 2, 0, zc + R + 0.6 - EPS, zc + R + 2.0, 0.4, 12))
    for x in (10.0, L - 10.0):
        ms.append(_cradle(x, 2 * R + 5.0, zc - 3.0, R, zc, 4.0))
    return U(ms)


def scene_stationmodule():
    s, zd, L = car(60.0)
    put(s, station_module(), "White", None, L / 2, 0, zd)
    return s


# ================================================================== 2. crew capsule on its fixture
@solid
def capsule_fixture():
    """A crew capsule on its transport fixture, heat shield down: the conical body with its window panes, the
    hatch, the RCS thruster pods, the docking ring on top, the heat shield's rim, the fixture ring on its legs and
    the base."""
    R, H = 12.0, 14.0
    ms = [B(-15.0, -15.0, 0, 15.0, 15.0, 1.0)]
    ms.append(C(0, 0, 1.0 - EPS, 4.0, R, 96))                                   # the fixture's drum pedestal
    for a in np.linspace(0, 2 * math.pi, 7)[:-1]:
        ms.append(Bc((R + 0.2) * math.cos(a), (R + 0.2) * math.sin(a), 1.0 - EPS, 1.6, 1.6, 3.0))
    ms.append(C(0, 0, 4.0 - EPS, 5.0, R + 1.5, 96))
    zs = 5.0
    ms.append(C(0, 0, zs - EPS, zs + 1.2, R, 96, R - 0.6))                 # heat shield rim
    ms.append(C(0, 0, zs + 1.2 - EPS, zs + H, R - 0.6, 96, 4.4))           # the cone (about 30 degrees)
    ms.append(C(0, 0, zs + H - EPS, zs + H + 1.6, 3.6, 48))               # docking ring
    ms.append(D(C(0, 0, zs + H + 1.6 - EPS, zs + H + 2.2, 3.8, 48), C(0, 0, zs + H + 1.6, zs + H + 3, 2.8, 48)))
    for a in (40.0, 80.0, 280.0, 320.0):                                 # windows
        r = math.radians(a)
        z = zs + 7.0
        rr = (R - 0.6) + ((4.4 - (R - 0.6)) * (z - zs - 1.2) / (H - 1.2))
        ms.append(Bc(rr * math.cos(r), rr * math.sin(r), z, 1.4, 1.4, 1.6).rotate([0, 0, 0]))
    for a in np.linspace(0, 2 * math.pi, 5)[:-1]:                         # RCS pods
        z = zs + 3.0
        rr = (R - 0.6) + ((4.4 - (R - 0.6)) * (z - zs - 1.2) / (H - 1.2))
        ms.append(Bc((rr - 0.2) * math.cos(a), (rr - 0.2) * math.sin(a), z, 1.4, 1.4, 1.8))
    z = zs + 6.0
    rr = (R - 0.6) + ((4.4 - (R - 0.6)) * (z - zs - 1.2) / (H - 1.2))
    ms.append(Bc(rr - 0.3, 0, z, 1.0, 4.0, 4.0))                           # hatch
    return U(ms)


def scene_capsule():
    s, zd, L = car(40.0)
    put(s, capsule_fixture(), "White", (5.0, "Black"), 40.0, 0, zd)
    put(s, capsule_fixture(), "White", (5.0, "Black"), 100.0, 0, zd)
    return s


# ================================================================== 3. satellite on its dolly
@solid
def satellite_dolly():
    """A communications satellite on its transport dolly, panels folded: the box bus with its radiator panels
    and thermal blanket seams, the stowed solar wings against two faces, the two reflectors folded on the others,
    the apogee engine nozzle underneath, the dolly's frame with four casters and the adapter ring."""
    W, H = 14.0, 22.0
    ms = [B(-11.0, -11.0, 0, 11.0, 11.0, 1.0)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            ms.append(Bc(sx * 9.0, sy * 9.0, 1.0 - EPS, 2.0, 2.0, 2.0))
    ms.append(C(0, 0, 1.0 - EPS, 4.0, 6.0, 64))                          # adapter ring
    ms.append(B(-W / 2, -W / 2, 4.0 - EPS, W / 2, W / 2, 4.0 + H))
    for z in np.arange(6.0, 4.0 + H - 1.0, 3.2):
        for o in (-1, 1):
            ms.append(B(-W / 2 + 0.4, o * W / 2 - (o > 0) * 0.0, z, W / 2 - 0.4, o * (W / 2 + 0.15), z + 0.2) if o > 0 else
                      B(-W / 2 + 0.4, -W / 2 - 0.15, z, W / 2 - 0.4, -W / 2 + EPS, z + 0.2))
    for o in (-1, 1):                                                   # stowed solar wings on the y faces
        ms.append(B(-W / 2 + 0.6, o * (W / 2) - (0.0 if o > 0 else 1.4), 5.0, W / 2 - 0.6, o * (W / 2) + (1.4 if o > 0 else 0.0), 4.0 + H - 1.0))
        for k in range(4):
            yy = o * (W / 2 + 0.35 * (k + 1))
            ms.append(B(-W / 2 + 0.6, min(yy, yy + 0.1 * o), 5.0, W / 2 - 0.6, max(yy, yy + 0.1 * o), 5.3))
    for o in (-1, 1):                                                   # reflectors folded on the x faces
        refl = C(0, 0, 0, 1.4, 6.0, 64, 5.2).rotate([0, -90 * o, 0]).translate([o * (W / 2 + 0.7), 0, 4.0 + H * 0.55])
        ms.append(refl)
        ms.append(M.hull_points([(o * x, y, z) for y in (-1.0, 1.0) for (x, z) in
                                 ((W / 2 - EPS, 4.0 + H * 0.55 - 8.6), (W / 2 - EPS, 4.0 + H * 0.55 - 5.4),
                                  (W / 2 + 1.4, 4.0 + H * 0.55 - 5.4), (W / 2 + 1.4, 4.0 + H * 0.55 - 7.2))]))
    ms.append(C(0, 0, 4.0 + H - EPS, 4.0 + H + 1.2, 1.4, 24))             # feed and antenna mast on top
    ms.append(C(0, 0, 4.0 + H + 1.2 - EPS, 4.0 + H + 2.4, 2.6, 24, 1.2))
    return U(ms)


def scene_satellite():
    s, zd, L = car(40.0)
    put(s, satellite_dolly(), "Silver", None, 40.0, 0, zd)
    put(s, satellite_dolly(), "Silver", None, 100.0, 0, zd)
    return s


# ================================================================== 4. solar array crates
@solid
def array_crate():
    """A solar array shipping crate with its side panel off: the stack of folded array panels with their cell
    grids showing on the top panel, the hinge brackets, the crate's frame, base skids and lifting eyes."""
    L, W, H = 34.0, 14.0, 10.0
    ms = [B(0, 0, 0, L, W, 1.0)]
    for x in (0.0, L - 1.0):
        for y in (0.0, W - 1.0):
            ms.append(B(x, y, 1.0 - EPS, x + 1.0, y + 1.0, H))
    ms.append(B(0, 0, H - EPS, L, W, H + 0.8))
    ms.append(B(0, W - 0.5, 1.0 - EPS, L, W, H))                          # the back panel stays on
    stack = B(2.0, 1.4, 1.0 - EPS, L - 2.0, W - 1.4, 9.0)                  # eight folded panels, their seams cut
    for k in range(1, 8):
        z = 1.0 + k * 1.0
        stack = D(stack, B(1.0, 1.0, z - 0.08, L - 1.0, 1.6, z + 0.08), B(1.0, 1.0, z - 0.08, 2.2, W - 1.0, z + 0.08),
                  B(L - 2.2, 1.0, z - 0.08, L - 1.0, W - 1.0, z + 0.08))
    ms.append(stack)
    for k in range(8):
        z = 1.0 + k * 1.0
        ms.append(B(2.4, 1.0, z + 0.1, 3.4, 1.4 + EPS, z + 0.6))
        ms.append(B(L - 3.4, 1.0, z + 0.1, L - 2.4, 1.4 + EPS, z + 0.6))
    for x in np.arange(2.6, L - 2.2, 1.2):                                # cell grid on the top panel
        ms.append(B(x, 1.6, 8.7 - EPS, x + 0.15, W - 1.6, 8.8))
    for x in (4.0, L - 4.0):
        ms.append(D(Bc(x, W / 2, H + 0.8 - EPS, 0.6, 2.0, 1.4), CX(x - 1, x + 1, W / 2, H + 1.6, 0.4, 12)))
    return U(ms)


def scene_solararrays():
    s, zd, L = car(50.0)
    for x in (30.0, 90.0, 150.0):
        put(s, array_crate(), "Caramel", None, x, 0, zd)
    return s


# ================================================================== 5. truss segment
@solid
def truss_segment():
    """A station truss segment in its cradle: the square box truss with its longerons, bays and diagonal
    bracing, the utility trays along one face with their cable runs, the rail along the top, the radiator
    attachment fittings, the end bulkheads."""
    L, W = 56.0, 14.0
    c = 1.2
    z0 = 3.0
    ms = [B(4.0, -W / 2 - 2.0, 0, L - 4.0, W / 2 + 2.0, 1.0)]
    for x in (8.0, L / 2, L - 8.0):
        ms.append(Bc(x, 0, 1.0 - EPS, 3.0, W + 2.0, z0 - 1.0 + EPS))
    for y in (-W / 2, W / 2 - c):
        for z in (z0, z0 + W - c):
            ms.append(B(0, y, z, L, y + c, z + c))
    n = 7
    ms.append(truss_plane((0, -W / 2 + c / 2, z0 + c / 2), (L, -W / 2 + c / 2, z0 + c / 2), (0, 0, W - c), n, c, 0.7, "pratt"))
    ms.append(truss_plane((0, W / 2 - c / 2, z0 + c / 2), (L, W / 2 - c / 2, z0 + c / 2), (0, 0, W - c), n, c, 0.7, "pratt"))
    ms.append(truss_plane((0, -W / 2 + c / 2, z0 + c / 2), (L, -W / 2 + c / 2, z0 + c / 2), (0, W - c, 0), n, c, 0.7, "warren"))
    ms.append(truss_plane((0, -W / 2 + c / 2, z0 + W - c / 2), (L, -W / 2 + c / 2, z0 + W - c / 2), (0, W - c, 0), n, c, 0.7, "warren"))
    for x in (0.0, L - 1.4):
        ms.append(D(B(x, -W / 2, z0, x + 1.4, W / 2, z0 + W), B(x - 1, -W / 2 + 1.6, z0 + 1.6, x + 3, W / 2 - 1.6, z0 + W - 1.6)))
    ms.append(ext_x([(-W / 2 + 0.6, z0 + 0.4), (-W / 2 + 0.6, z0 + 5.0), (-W / 2 - 1.6, z0 + 5.0), (-W / 2 - 1.6, z0 + 2.6)], 2.0, L - 2.0))   # utility tray
    for z in (z0 + 2.6, z0 + 3.6, z0 + 4.4):
        ms.append(B(2.0, -W / 2 - 1.9, z, L - 2.0, -W / 2 - 1.6 + EPS, z + 0.4))
    for y in (-2.0, 2.0):                                                # rail on top
        ms.append(B(0, y - 0.4, z0 + W - EPS, L, y + 0.4, z0 + W + 0.8))
    return U(ms)


def scene_trusssegment():
    s, zd, L = car(60.0)
    put(s, truss_segment(), "Light Gray", None, L / 2, 0, zd)
    return s


# ================================================================== 6. airlock
@solid
def airlock():
    """An airlock on its cradle: the crew lock cylinder with its outer hatch and window, the equipment lock with
    the berthing ring, the high-pressure gas tanks strapped round it, the handrails, the cradle."""
    R1, R2 = 7.0, 6.0
    zc = 8.0 + 2.8
    ms = [hcyl_x(0.0, 20.0, 0, zc, 8.0, zc - 8.4)]
    ms.append(hcyl_x(20.0 - EPS, 34.0, 0, zc, R2, zc - 8.4))
    ms.append(hcyl_x(-2.0, 0.0 + EPS, 0, zc, 5.0))
    ms.append(hcyl_x(34.0 - EPS, 35.6, 0, zc, R2 - 1.4))
    for a in (40.0, 140.0):                                             # gas tanks on the shoulder
        r = math.radians(a)
        y, z = 9.4 * math.cos(r), zc + 9.4 * math.sin(r) - 1.0
        ms.append(tank_x(4.0, 16.0, y, z, 1.8, 0.9))
        for x in (6.0, 14.0):
            ms.append(bar((x, y * 0.82, zc + (z - zc) * 0.82), (x, y, z), 0.6))
    ms.append(D(C(28.0, 0, zc + R2 - 0.8, zc + R2 + 0.8, 2.2, 32), C(28.0, 0, zc + R2 + 0.4, zc + R2 + 1.2, 1.4, 32)))
    for x in (6.0, 26.0):
        ms.append(_cradle(x, 2 * 8.0 + 5.0, zc - 3.0, 8.0 if x < 20 else R2, zc))
    return U(ms)


def scene_airlock():
    s, zd, L = car(40.0)
    put(s, airlock(), "White", None, 40.0, 0, zd)
    put(s, airlock(), "White", None, 100.0, 0, zd, rz=180)
    return s


# ================================================================== 7. heat shield in its ring fixture
@solid
def heat_shield():
    """A capsule heat shield lying in its handling ring, face up under its protective cover: the shallow dome
    with the tile pattern on its face, the bolted rim, the handling ring on six pads, the lifting lugs."""
    R = 15.0
    ms = [C(0, 0, 0, 1.0, R + 2.0, 96)]
    for a in np.linspace(0, 2 * math.pi, 7)[:-1]:
        ms.append(Bc((R + 0.6) * math.cos(a), (R + 0.6) * math.sin(a), 1.0 - EPS, 2.6, 2.6, 3.0))
    ms.append(D(C(0, 0, 3.0, 4.6, R + 1.8, 96), C(0, 0, 2.0, 6.0, R - 0.4, 96)))
    dome = rev([(0.0, 1.0 - EPS), (R - 1.0, 1.0 - EPS), (R, 2.6), (R, 4.6)] +
               [(R * math.cos(t), 4.6 + 3.0 * math.sin(t)) for t in np.linspace(0.05, math.pi / 2, 12)], 96)
    ms.append(dome)
    for k in range(1, 5):                                              # tile rings
        r = R * k / 5.0
        t = math.acos(min(1.0, r / R))
        z = 4.6 + 3.0 * math.sin(t)
        ms.append(D(C(0, 0, z - 0.3, z + 0.12, r + 0.12, 96), C(0, 0, z - 1, z + 1, r - 0.12, 96)))
    for a in np.linspace(0, 2 * math.pi, 4)[:-1]:
        ms.append(Bc((R + 2.4) * math.cos(a), (R + 2.4) * math.sin(a), 1.0 - EPS, 1.6, 1.6, 5.0))
    return U(ms)


def scene_heatshield():
    s, zd, L = car(40.0)
    put(s, heat_shield(), "Caramel", None, 40.0, 0, zd)
    put(s, heat_shield(), "Caramel", None, 100.0, 0, zd)
    return s


# ================================================================== 8. docking adapters
@solid
def docking_adapter():
    """A docking adapter on its handling stand: the conical adapter with the active docking ring and its guide
    petals, the hatch tunnel, the berthing ring at the base, the stand's legs and ring."""
    ms = [B(-9.0, -9.0, 0, 9.0, 9.0, 1.0)]
    ms.append(C(0, 0, 1.0 - EPS, 4.0, 7.6, 72))                                  # the stand's drum
    for a in np.linspace(0, 2 * math.pi, 5)[:-1] + math.pi / 4:
        ms.append(Bc(7.6 * math.cos(a), 7.6 * math.sin(a), 1.0 - EPS, 1.6, 1.6, 3.0))
    ms.append(C(0, 0, 4.0 - EPS, 5.2, 8.6, 72))
    ms.append(C(0, 0, 5.2 - EPS, 12.0, 7.6, 72, 5.0))
    ms.append(C(0, 0, 12.0 - EPS, 13.6, 5.4, 72))
    for a in np.linspace(0, 2 * math.pi, 4)[:-1]:                        # guide petals, leaning in at 30 degrees
        x, y = 4.6 * math.cos(a), 4.6 * math.sin(a)
        ms.append(M.hull_points([(x + dx * math.sin(a), y - dx * math.cos(a), 13.6 - EPS) for dx in (-1.6, 1.6)] +
                                [(x * 0.8 + dx * math.sin(a), y * 0.8 - dx * math.cos(a), 16.0) for dx in (-0.4, 0.4)] +
                                [(x * 0.9 + dx * math.sin(a), y * 0.9 - dx * math.cos(a), 13.6 - EPS) for dx in (-1.6, 1.6)]))
    return U(ms)


def scene_dockingadapter():
    s, zd, L = car(40.0)
    for x in (30.0, 70.0, 110.0):
        put(s, docking_adapter(), "Silver", None, x, 0, zd)
    return s


# ================================================================== 9. telescope tube
@solid
def telescope_tube():
    """A space telescope's tube assembly on its cradles: the light shield with the aperture door hinged open on
    top, the forward shell with its handrails, the aft shroud with the instrument bay doors, the stowed solar
    array masts and the high-gain antenna booms."""
    L, R = 60.0, 7.0
    zc = R + 2.8
    ms = [hcyl_x(0.0, L, 0, zc, R, zc - R - 0.4)]
    ms[0] = D(ms[0], CX(-1, 6.0, 0, zc, R - 0.7, 72))
    ms.append(_ring_x(22.0, zc, R, 0.6, 0.3, zc - R - 0.4))
    ms.append(_ring_x(40.0, zc, R, 0.6, 0.3, zc - R - 0.4))
    ms.append(hcyl_x(40.0, L, 0, zc, R + 0.8, zc - R - 0.4))
    for x in (44.0, 50.0, 56.0):                                       # bay doors
        ms.append(Bc(x, 0, zc + R + 0.6, 4.6, 5.0, 0.4))
    ms.append(M.hull_points([(0.0, y, zc + R - 0.3) for y in (-R + 1.0, R - 1.0)] + [(-0.6, y, zc + R + 0.3) for y in (-R + 1.0, R - 1.0)] +
                            [(7.0, y, zc + R + 0.2) for y in (-R + 1.0, R - 1.0)]))               # aperture door, lying back
    for o in (-1, 1):                                                   # array masts and antenna booms along the sides
        ms.append(bar((24.0, o * (R - 0.2), zc + 2.0), (38.0, o * (R - 0.2), zc + 2.0), 1.0))
        ms.append(bar((42.0, o * 6.7, zc + 4.0), (54.0, o * 6.7, zc + 4.0), 0.6))
    for x in np.linspace(8.0, 36.0, 8):
        ms.append(Bc(x, 0, zc + R - 0.3, 0.4, 3.0, 1.0))
    for x in (12.0, L - 10.0):
        ms.append(_cradle(x, 2 * R + 6.0, zc - 3.0, R if x < 40 else R + 0.8, zc))
    return U(ms)


def scene_telescope():
    s, zd, L = car(60.0)
    put(s, telescope_tube(), "Silver", None, L / 2, 0, zd)
    return s


# ================================================================== 10. robotic arm booms
@solid
def arm_crate():
    """An open shipping crate holding a station robotic arm's two booms side by side in foam: the booms with
    their joint housings at the ends, the end effector, the camera on the elbow; the crate with skids and battens."""
    L, W, H = 50.0, 12.0, 4.0
    m = U(B(0, 0, 0.8, L, W, 0.8 + H), *[B(x - 1.0, -0.4, 0, x + 1.0, W + 0.4, 0.8 + EPS) for x in np.linspace(3.0, L - 3.0, 5)])
    m = D(m, B(1.0, 1.0, 0.8 + 1.4, L - 1.0, W - 1.0, 0.8 + H + 1))
    for y in (3.5, 8.5):
        m = m + hcyl_x(6.0, L - 6.0, y, 0.8 + 1.4 + 1.2, 1.2, 0.8 + 1.4 - EPS)
        for x0 in (2.0, L - 6.0 - EPS):
            m = m + Bc(x0 + 2.0, y, 0.8 + 1.4 - EPS, 4.0, 3.2, 3.6)
        m = m + hcyl_x(L - 2.0 - EPS, L - 1.0, y, 0.8 + 1.4 + 1.8, 1.4, 0.8 + 1.4 - EPS)
    for x in np.linspace(0.0, L - 0.6, 8):
        m = m + B(x, -0.3, 0.8, x + 0.6, 0.0 + EPS, 0.8 + H)
    return m


def scene_robotarm():
    s, zd, L = car(53.0)
    put(s, arm_crate(), "Caramel", None, 60.0, 0, zd)
    put(s, arm_crate(), "Caramel", None, 125.0, 0, zd)
    return s


# ================================================================== 11. thermal vacuum chamber
@solid
def tvac_chamber():
    """A thermal vacuum chamber on its saddles: the big horizontal vessel with its stiffener rings, the dished
    door with its hinge arm and clamp ring, the cryopump ports with valves, the shroud feedthrough flanges, the
    ladder and walkway along the top."""
    L, R = 60.0, 9.0
    zc = R + 2.6
    ms = [tank_x(0.0, L - 1.0, 0, zc, R, 0.45, 0.0)]
    for x in np.linspace(8.0, L - 8.0, 6):
        ms.append(girth_x(x, 0, zc, R, 0.8, 0.5, 0.0))
    ms.append(hcyl_x(-0.4, 1.4, 0, zc, R + 0.8, 0.0))                     # door clamp ring
    ms.append(Bc(-0.4, R + 1.0, zc - 2.0, 2.0, 2.4, 4.0))                  # hinge arm
    for x in (16.0, 30.0, 44.0):                                         # cryopumps on top
        ms.append(C(x, 0, zc + R - 0.8, zc + R + 2.2, 1.8, 24))
        ms.append(flange_z(x, 0, zc + R + 2.2 - EPS, 2.4, 0.6, 8))
        ms.append(C(x, 0, zc + R + 2.8 - EPS, zc + R + 6.0, 2.2, 32))
    for x in (22.0, 38.0):                                               # feedthroughs on the side
        ms.append(hcyl_y(-R - 1.4, -R + 1.0, x, zc + 2.0, 1.2, 0.0))
    for x in (10.0, L - 10.0):
        ms.append(B(x - 2.0, -R - 1.0, 0, x + 2.0, R + 1.0, 2.6 + R * 0.5))
        ms.append(B(x - 3.0, -R - 3.0, 0, x + 3.0, R + 3.0, 0.8))
    return U(ms)


def scene_tvac():
    s, zd, L = car(60.0)
    put(s, tvac_chamber(), "Light Gray", None, L / 2, 0, zd)
    return s


# ================================================================== 12. propellant tank spheres
@solid
def sphere_frame():
    """Two titanium propellant tank spheres in a shipping frame: the spheres with their equator weld lands and
    ports, each sitting in a ring seat on the frame, the frame's corner posts and top tie."""
    R = 6.0
    ms = [B(-14.0, -8.0, 0, 14.0, 8.0, 1.0)]
    for x in (-7.0, 7.0):
        ms.append(D(C(x, 0, 1.0 - EPS, 3.0, 5.0, 48), C(x, 0, 2.0, 4.0, 3.6, 48)))
        sph = rev([(0.0, 0.0)] + [(R * math.sin(a), R - R * math.cos(a)) for a in np.linspace(math.radians(45), math.pi, 24)] + [(0.0, 2 * R)], 64)
        sph = U(sph, C(0, 0, 0, R - R * math.cos(math.radians(45)) + EPS, R * math.sin(math.radians(45)) - 0.0, 48, 0.1)).translate([x, 0, 3.0 - 1.4])
        ms.append(sph)
        ms.append(C(x, 0, 1.6 + R - 0.25, 1.6 + R + 0.25, R + 0.3, 64))
        ms.append(C(x, 0, 1.6 + 2 * R - 0.4, 1.6 + 2 * R + 1.0, 0.7, 16))
    for x in (-13.4, 13.4):
        for y in (-7.4, 7.4):
            ms.append(Bc(x, y, 1.0 - EPS, 1.2, 1.2, 16.0))
    for y in (-7.4, 7.4):
        ms.append(B(-14.0, y - 0.6, 17.0 - EPS, 14.0, y + 0.6, 17.8))
    return U(ms)


def scene_propspheres():
    s, zd, L = car(40.0)
    put(s, sphere_frame(), "Silver", None, 40.0, 0, zd)
    put(s, sphere_frame(), "Silver", None, 100.0, 0, zd)
    return s


# ================================================================== 13. radio telescope (scenery)
@solid
def radio_telescope():
    """A big az-el radio telescope pointed at the zenith: the dish with its backing ring, the quadripod and the
    subreflector, the elevation cradle on the alidade's A-frames, the azimuth track and its bogies, the control
    building, the stair."""
    R = 22.0
    ms = [C(0, 0, 0, 1.0, 18.0, 96), B(14.0, -8.0, 0, 30.0, 8.0, 1.0)]
    ms.append(D(C(0, 0, 1.0 - EPS, 2.2, 12.8, 96), C(0, 0, 1.0, 3.0, 11.2, 96)))     # azimuth track
    for a in np.linspace(0, 2 * math.pi, 5)[:-1] + math.pi / 4:
        ms.append(Bc(12.0 * math.cos(a), 12.0 * math.sin(a), 2.2 - EPS, 2.4, 2.4, 1.6))
    for sy in (-1, 1):                                                   # alidade A-frames
        ms.append(D(ext_y([(-13.0, 3.8 - EPS), (13.0, 3.8 - EPS), (2.4, 22.0), (-2.4, 22.0)], sy * 6.0 - 1.0, sy * 6.0 + 1.0),
                    ext_y([(-7.0, 7.0), (7.0, 7.0), (1.2, 17.0), (-1.2, 17.0)], sy * 6.0 - 3.0, sy * 6.0 + 3.0)))
    ms.append(C(0, 0, 3.8 - EPS, 5.0, 13.4, 96))                         # alidade base on the bogies
    ms.append(B(-4.0, -7.0, 5.0 - EPS, 4.0, 7.0, 22.0))                   # the elevation housing between the frames
    ms.append(rev([(0.0, 22.0 - EPS), (4.0, 22.0 - EPS), (11.0, 29.0), (0.0, 29.0)], 72))   # the dish's back cone
    zd, dep = 29.0 - EPS, 12.0
    ms.append(dish_up(R, dep, 11.0, 0.8).translate([0, 0, zd]))
    for a in np.linspace(0, 2 * math.pi, 5)[:-1] + math.pi / 4:         # quadripod
        x, y = (R - 4.0) * math.cos(a), (R - 4.0) * math.sin(a)
        zr = zd + dep * ((R - 4.0) / R) ** 2 + 0.8
        ms.append(bar((x, y, zr - 0.4), (x * 0.08, y * 0.08, zd + dep + 14.0), 0.7))
    ms.append(C(0, 0, zd + dep + 13.0, zd + dep + 15.6, 2.4, 32))
    ms.append(B(16.0, -6.0, 1.0 - EPS, 28.0, 6.0, 8.0))                  # control building
    ms.append(B(15.6, -6.4, 8.0 - EPS, 28.4, 6.4, 8.6))
    ms.append(door_x(-1.6, 1.6, 1.0, 6.0, 28.0, 1))
    return U(ms)


# ================================================================== 14. habitat dome (scenery)
@solid
def habitat_dome():
    """An off-world habitat: the inflatable dome with its restraint straps, the airlock tunnel with its hatch and
    the docking skirt, the regolith berm round the base, the solar panel array on its frames, the antenna mast."""
    R = 16.0
    ms = [B(-R - 4.0, -R - 4.0, 0, R + 30.0, R + 4.0, 0.8)]
    ms.append(C(0, 0, 0.8 - EPS, 3.0, R + 3.0, 96, R))                     # berm
    dome = rev([(0.0, 0.0), (R, 0.0)] + [(R * math.cos(a), R * 0.75 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 18)] + [(0.0, R * 0.75)], 96)
    ms.append(dome.translate([0, 0, 0.8 - EPS]))
    for a in np.linspace(0, math.pi, 7)[:-1]:                            # restraint straps over the top
        strap = D(dome.scale([1.015, 1.015, 1.02]), dome) ^ Bc(0, 0, -1, 2 * R + 4, 0.5, R + 2).rotate([0, 0, math.degrees(a)])
        ms.append(strap.translate([0, 0, 0.8 - EPS]))
    ms.append(hcyl_x(R - 2.0, R + 8.0, 0, 3.6, 2.8, 0.8 - EPS))            # airlock tunnel
    ms.append(hcyl_x(R + 8.0 - EPS, R + 9.0, 0, 3.6, 3.2, 0.8 - EPS))
    ms.append(Bc(R + 9.0, 0, 1.6, 0.6, 2.4, 3.6))
    for k in range(3):                                                  # solar panels on their frames
        y = -R + 2.0 + k * 9.0
        ms.append(M.hull_points([(xx, yy, z) for xx in (R + 12.0, R + 26.0) for (yy, z) in ((y + 0.6, 0.8 - EPS), (y + 1.6, 0.8 - EPS), (y + 6.6, 5.4), (y + 5.6, 5.4))]))
    ms.append(C(-R + 2.0, R - 4.0, 0.8, 18.0, 0.4, 12))
    ms.append(C(-R + 2.0, R - 4.0, 0.8 - EPS, 2.0, 1.4, 16))
    return U(ms)


# ================================================================== 15. surface habitat on legs (scenery)
@solid
def surface_hab():
    """A surface habitat module standing on its four landing legs: the cylinder lying on its side with window
    ports, the hatch and the ladder down, the radiator panels on the roof, the antenna, the footpads, the
    regolith ground plate with rocks."""
    L, R = 36.0, 8.0
    zc = 10.0 + R
    ms = [B(-24.0, -16.0, 0, 24.0, 16.0, 0.8)]
    rng = np.random.default_rng(9)
    for k in range(10):
        x, y = rng.uniform(-22, 22), rng.uniform(-14, 14)
        if abs(y) < 11 and abs(x) < 20:
            continue
        ms.append(M.hull_points([(x + dx, y + dy, 0.8 - EPS) for dx in (-1.6, 1.6) for dy in (-1.2, 1.2)] + [(x, y, 0.8 + rng.uniform(0.8, 2.0))]))
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * 12.0, sy * 9.0
            ms.append(C(x, y, 0.8 - EPS, 1.6, 2.2, 24))                    # footpads
            ms.append(bar((x, y, 1.6), (sx * 10.0, sy * 5.0, zc - R + 1.0), 1.0))
            ms.append(bar((x, y, 1.6), (sx * 4.0, sy * 5.0, zc - R + 1.0), 0.7))
    hab = hcyl_x(-L / 2, L / 2, 0, zc, R)
    ms.append(hab)
    ms.append(C(0, 0, 0.8 - EPS, zc - R + 0.5, 5.0, 48))                  # the access tube down the middle
    for x in (-10.0, 0.0, 10.0):                                       # window ports
        ms.append(D(hcyl_y(-R - 0.4, -R + 1.0, x, zc + 2.0, 1.2), CY(-R - 1, -R - 0.1, x, zc + 2.0, 0.8, 16)))
    for x0 in (-14.0, 2.0):                                            # radiators on top
        ms.append(Bc(x0 + 6.0, 0, zc + R - 0.6, 12.0, 6.0, 1.0))
        for x in np.arange(x0 + 1.0, x0 + 12.0, 1.4):
            ms.append(B(x, -3.0, zc + R + 0.4 - EPS, x + 0.4, 3.0, zc + R + 0.7))
    ms.append(C(L / 2 - 4.0, 0, zc + R - 0.6, zc + R + 6.0, 0.3, 8))
    ms.append(ladder(0.0, -3.0, 0.8, zc - R + 0.6, 2.0, "x"))
    return U(ms)


# ================================================================== 16. payload processing stand (scenery)
@solid
def processing_stand():
    """A payload processing work stand in a clean-room corner: the satellite on its rotation fixture, the three
    working levels of platform with their rails round it, the stairs, the floor with its grounding grid lines,
    the two clean-room walls with the HEPA panel grid."""
    ms = [B(-20.0, -20.0, 0, 20.0, 20.0, 0.8)]
    for t in np.arange(-18.0, 19.0, 4.0):
        ms.append(B(-20.0, t - 0.1, 0.8 - EPS, 20.0, t + 0.1, 0.9))
    ms.append(B(-20.0, 18.0, 0.8 - EPS, 20.0, 20.0, 32.0))                 # walls
    ms.append(B(-20.0, -20.0, 0.8 - EPS, -18.0, 20.0, 32.0))
    for x in np.arange(-16.0, 19.0, 4.0):
        for z in np.arange(4.0, 31.0, 4.0):
            ms.append(B(x - 1.6, 18.0 - 0.2, z - 1.6, x + 1.6, 18.0 + EPS, z + 1.6))
    ms.append(Bc(0, 0, 0.8 - EPS, 10.0, 10.0, 2.0))                      # rotation fixture
    ms.append(C(0, 0, 2.8 - EPS, 5.0, 5.0, 48))
    ms.append(Bc(0, 0, 5.0 - EPS, 10.0, 10.0, 18.0))                    # the satellite bus
    for z in (8.0, 14.0, 20.0):                                          # platform levels round it
        plat = D(Bc(0, 0, z, 22.0, 22.0, 0.6), Bc(0, 0, z - 1, 11.0, 11.0, 3))
        ms.append(plat)
        pts = [(-10.6, -10.6, z + 0.6), (10.6, -10.6, z + 0.6), (10.6, 10.6, z + 0.6)]
        ms.append(handrail(pts, ft(3.5), 3.5))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ms.append(Bc(sx * 10.6, sy * 10.6, 0.8 - EPS, 0.8, 0.8, 20.6))
    ms.append(Bc(0, 0, 23.0 - EPS, 3.0, 3.0, 2.0))
    ms.append(ladder(11.4, -6.0, 0.8, 20.6, 2.0, "y"))
    return U(ms)


# ================================================================== 17. ground station dishes (detail)
@solid
def ground_dish(R=7.0):
    """A ground station dish on its pad: the dish on a king-post mount tilted up, the feed on its struts, the
    pad and the cable box."""
    hub = 0.75 * R + 0.7
    z1 = 2.4
    zd = z1 + max(hub - max(2.8, 0.42 * R), 0.0)
    ms = [Bc(0, 0, 0, 2 * R + 2.0, 2 * R + 2.0, 0.8)]
    rp = max(2.8, 0.42 * R)                                              # a stout pedestal, not a pin
    ms.append(C(0, 0, 0.8 - EPS, z1 + EPS, rp, 32))                      # king post and its 45 degree cone
    ms.append(rev([(0.0, z1), (rp, z1), (max(hub, rp), z1 + max(hub - rp, 0.0)), (0.0, z1 + max(hub - rp, 0.0))], 48))
    ms.append(dish_up(R, R * 0.25, hub, 0.6).translate([0, 0, zd - EPS]))
    ms.append(bar((0, 0, zd + 0.4), (0, 0, zd + R * 0.95), 0.5))           # the feed on its mast
    ms.append(C(0, 0, zd + R * 0.9, zd + R * 1.0, 0.8, 16))
    ms.append(Bc(R * 0.8, R * 0.8, 0.8 - EPS, 2.0, 1.6, 2.4))
    return U(ms)


@solid
def ground_dish_big():
    return ground_dish(7.0)


@solid
def ground_dish_small():
    return ground_dish(4.5)


@solid
def equipment_shelter():
    """An equipment shelter for the dishes: the box with its door, the AC unit and the waveguide bridge stub."""
    ms = [B(0, 0, 0, 14.0, 9.0, 8.0), B(-0.3, -0.3, 8.0 - EPS, 14.3, 9.3, 8.6)]
    ms.append(door_y(2.0, 5.0, 0.0, 6.4, 0.0, -1))
    ms.append(Bc(10.0, -0.8, 0.0, 3.2, 1.6 + EPS, 3.6))
    ms.append(louvres_y(8.6, 11.4, 0.6, 3.2, -1.6, -1, 0.5))
    ms.append(B(14.0 - EPS, 3.6, 6.0, 17.0, 5.4, 7.0))
    ms.append(Bc(16.6, 4.5, 0, 0.8, 0.8, 6.0 + EPS))
    return U(ms)


# ================================================================== 18. recovery gear (detail)
@solid
def recovery_pallet():
    """Recovery gear on a pallet: four packed parachute bags with their riser bundles, a flotation collar folded
    in its bag, and the recovery line coil."""
    ms = [pallet(16.0, 12.0, 1.2)]
    for x, y in ((3.0, 3.0), (8.0, 3.0), (3.0, 8.4), (8.0, 8.4)):
        ms.append(rev([(0, 0), (2.2, 0), (2.4, 1.0), (2.2, 4.0), (1.4, 4.8), (0, 5.0)], 32).translate([x, y, 1.2 - EPS]))
        ms.append(C(x, y, 1.2 + 5.0 - 0.3, 1.2 + 5.6, 0.5, 12))
    ms.append(Bc(13.2, 6.0, 1.2 - EPS, 4.6, 10.0, 3.0))
    for z in np.arange(1.6, 4.0, 0.8):
        ms.append(Bc(13.2, 6.0, z, 4.8, 10.2, 0.25))
    return U(ms)


# ================================================================== 19. spacecraft dollies (detail)
@solid
def rotation_dolly():
    """A spacecraft rotation dolly: the wheeled base with its tow bar, the two uprights with their trunnion
    bearings, the rotating ring fixture between them, the handwheel gearbox."""
    ms = [B(-10.0, -5.0, 0, 10.0, 5.0, 1.0)]
    for x in (-7.0, 7.0):
        for y in (-4.0, 4.0):
            ms.append(hcyl_y(y - 0.6, y + 0.6, x, 1.4, 1.4, 0.0))
    ms.append(B(-10.0, -5.0, 1.4, 10.0, 5.0, 2.4))
    ms.append(B(-9.0, -3.0, 0.0, 9.0, 3.0, 1.4 + EPS))                   # the chassis between the wheels
    for x in (-8.0, 8.0):
        ms.append(Bc(x, 0, 2.4 - EPS, 2.0, 4.0, 10.0))
        ms.append(hcyl_x(min(x, x * 0.85), max(x, x * 0.85), 0, 10.0, 1.4))
    ms.append(B(-7.0 - EPS, -1.0, 8.6, 7.0 + EPS, 1.0, 11.4))            # the fixture beam between the bearings
    ms.append(Bc(-8.0, -2.6, 6.0, 2.0, 1.4 + EPS, 2.0))
    ms.append(B(-13.0, -0.3, 0.6, -10.0 + EPS, 0.3, 1.0))
    ms.append(Bc(-13.0, 0, 0, 1.0, 1.0, 1.0))
    return U(ms)


@solid
def transport_dolly():
    """A low payload transport dolly: the deck with its tie-down rings and load pads, the eight wheels, the tow bar."""
    ms = [B(-12.0, -5.0, 1.4, 12.0, 5.0, 2.4)]
    for x in (-9.0, -5.0, 5.0, 9.0):
        for y in (-4.0, 4.0):
            ms.append(hcyl_y(y - 0.6, y + 0.6, x, 1.4, 1.4, 0.0))
    ms.append(B(-11.0, -3.0, 0.0, 11.0, 3.0, 1.4 + EPS))
    for x in (-8.0, 0.0, 8.0):
        ms.append(Bc(x, 0, 2.4 - EPS, 3.0, 6.0, 0.6))
    for x in (-11.0, 11.0):
        for y in (-4.4, 4.4):
            ms.append(D(Bc(x, y, 2.4 - EPS, 0.8, 0.4, 0.8), CY(y - 1, y + 1, x, 2.8, 0.2, 8)))
    ms.append(B(-15.0, -0.3, 1.0, -12.0 + EPS, 0.3, 1.4))
    ms.append(Bc(-15.0, 0, 0, 1.0, 1.0, 1.4))
    return U(ms)


# ================================================================== 20. dewars and cryo cart (detail)
@solid
def dewar_cart():
    """Liquid nitrogen dewars on a cart: three tall dewars with their domed tops, valve guards and gauges, chained
    to the cart's back rail, the cart with four casters and a handle."""
    ms = [B(0, 0, 0.8, 14.0, 6.0, 1.4)]
    for x in (1.0, 13.0):
        for y in (1.0, 5.0):
            ms.append(C(x, y, 0.0, 0.8 + EPS, 0.6, 12))
    ms.append(B(0.4, 0.4, 0.0, 13.6, 5.6, 0.8 + EPS))
    for x in (2.6, 7.0, 11.4):
        ms.append(rev([(0, 0), (2.0, 0), (2.0, 8.0), (1.2, 9.2), (0, 9.4)], 40).translate([x, 3.0, 1.4 - EPS]))
        ms.append(D(C(x, 3.0, 1.4 + 9.0, 1.4 + 11.0, 1.4, 24), C(x, 3.0, 1.4 + 9.4, 1.4 + 12.0, 1.0, 24)))
        ms.append(C(x + 0.8, 3.0, 1.4 + 9.0, 1.4 + 10.2, 0.4, 12))
    ms.append(B(0, 5.6, 1.4 - EPS, 14.0, 6.0, 9.0))
    ms.append(B(0, 5.4, 6.0, 14.0, 5.6 + EPS, 6.4))
    ms.append(B(-1.6, 2.6, 1.4 - EPS, 0.0 + EPS, 3.4, 9.0))
    return U(ms)


@solid
def cylinder_rack():
    """A rack of high-pressure gas cylinders for spacecraft servicing: six cylinders in the rack with their
    manifold and regulators, the rack's frame and chain rails."""
    ms = [B(0, 0, 0, 16.0, 5.0, 1.0)]
    for x in np.linspace(1.8, 14.2, 6):
        ms.append(gas_cylinder(x, 2.4, 1.0 - EPS, 1.0, 12.0))
    ms.append(B(0, 4.2, 1.0 - EPS, 16.0, 5.0, 16.0))
    for z in (5.0, 10.0):
        ms.append(B(0, 3.4, z, 16.0, 4.2 + EPS, z + 0.6))
    ms.append(B(0, 4.2 - 1.0, 14.6, 16.0, 4.2 + EPS, 15.2))
    for x in np.linspace(1.8, 14.2, 6):
        ms.append(bar((x, 2.4, 13.6), (x, 3.8, 14.8), 0.3))
    return U(ms)


_ST = ["space", "aerospace", "space center"]

ENTRIES = [
    entry("stationmodule", "L", "Space Station Module Load", 1,
          "A pressurized space station module in its shipping cradles on a 60 ft flatcar: the cylinder with its debris "
          "shield seams, end cones with berthing ports, handrails along the top, trunnion pins and the grapple fixture. "
          "Generic hardware, no agency markings.",
          [_p("Station-module", station_module, "White", 1)],
          "23.99", "HO Scale Space Station Module in Cradles | Space Hardware Flatcar Load | Printed | 1:87",
          ["space station", "station module", "space center", "aerospace", "space hardware", "nasa era", "machinery load",
           "rocket", "ho scale load"],
          _x("HO Scale Space Station Module in Shipping Cradles Flatcar Load 1:87 Printed", "a 60 ft flatcar",
             "Modern (1990s-present)", "White"), scene=scene_stationmodule),
    entry("capsule", "L", "Crew Capsule Load", 1,
          "Two crew capsules on transport fixtures for a 40 ft flatcar, heat shields down: the conical bodies with window "
          "panes, hatch and thruster pods, the docking ring on top, each sitting in its ring fixture on legs. Black heat "
          "shield, white body: one filament change.",
          [_p("Capsule-on-fixture", capsule_fixture, "White", 2, (5.0, "Black"))],
          "21.99", "HO Scale Crew Capsules on Transport Fixtures | Space Hardware Flatcar Load | 1:87",
          ["space capsule", "crew capsule", "space center", "aerospace", "space hardware", "spacecraft",
           "machinery load", "rocket", "ho scale load"],
          _x("HO Scale Crew Space Capsules on Transport Fixtures Pair Flatcar Load 1:87", "a 40 ft flatcar",
             "Modern (1960s-present)", "White, Black"), scene=scene_capsule),
    entry("satellite", "L", "Satellite on Dolly Load", 1,
          "Two communications satellites on their transport dollies for a 40 ft flatcar, stowed for shipping: the box bus "
          "with blanket seams, solar wings folded against two faces, reflectors folded on the others, the antenna mast, "
          "the adapter ring and the dolly on its casters.",
          [_p("Satellite-on-dolly", satellite_dolly, "Silver", 2)],
          "21.99", "HO Scale Communications Satellites on Dollies | Space Hardware Flatcar Load | 1:87",
          ["satellite", "space hardware", "space center", "aerospace", "spacecraft", "comsat", "machinery load",
           "rocket", "ho scale load"],
          _x("HO Scale Communications Satellites on Transport Dollies Flatcar Load 1:87", "a 40 ft flatcar",
             "Modern (1970s-present)", "Silver"), scene=scene_satellite),
    entry("solararrays", "L", "Solar Array Crates Load", 1,
          "Three solar array shipping crates for a 50 ft flatcar, side panels off so the load shows: eight folded array "
          "panels in each with hinge brackets and the cell grid on top, the crate frames, skids and lifting eyes.",
          [_p("Array-crate", array_crate, "Caramel", 3)],
          "17.99", "HO Scale Spacecraft Solar Array Crates 3 pc | Space Hardware Flatcar Load | 1:87",
          ["solar array", "space hardware", "space center", "aerospace", "shipping crate", "satellite",
           "machinery load", "crates", "ho scale load"],
          _x("HO Scale Spacecraft Solar Array Crates 3 pc Space Hardware Flatcar Load 1:87", "a 50 ft flatcar",
             "Modern (1970s-present)", "Tan"), scene=scene_solararrays),
    entry("trusssegment", "L", "Station Truss Segment Load", 1,
          "A space station truss segment in its cradle on a 60 ft flatcar: the square box truss with longerons, bays and "
          "bracing, the utility tray with its cable runs, the rail along the top and the end bulkheads.",
          [_p("Truss-segment", truss_segment, "Light Gray", 1)],
          "21.99", "HO Scale Space Station Truss Segment | Space Hardware Flatcar Load | Printed | 1:87",
          ["space station", "truss segment", "space hardware", "space center", "aerospace", "lattice",
           "machinery load", "rocket", "ho scale load"],
          _x("HO Scale Space Station Truss Segment Space Hardware Flatcar Load 1:87", "a 60 ft flatcar",
             "Modern (1990s-present)", "Light Gray"), scene=scene_trusssegment),
    entry("airlock", "L", "Station Airlock Load", 1,
          "Two station airlocks on their cradles for a 40 ft flatcar: the crew lock with its hatch, the equipment lock with "
          "the berthing ring, the high-pressure gas tanks on the shoulders and the top port.",
          [_p("Airlock", airlock, "White", 2)],
          "19.99", "HO Scale Space Station Airlocks Pair | Space Hardware Flatcar Load | Printed | 1:87",
          ["airlock", "space station", "space hardware", "space center", "aerospace", "spacecraft",
           "machinery load", "rocket", "ho scale load"],
          _x("HO Scale Space Station Airlocks Pair Space Hardware Flatcar Load 1:87 Printed", "a 40 ft flatcar",
             "Modern (1990s-present)", "White"), scene=scene_airlock),
    entry("heatshield", "L", "Heat Shield Load", 1,
          "Two capsule heat shields lying in their handling rings for a 40 ft flatcar: the shallow domes with their tile "
          "ring pattern and bolted rims, each handling ring on six pads with lifting lugs.",
          [_p("Heat-shield", heat_shield, "Caramel", 2)],
          "17.99", "HO Scale Capsule Heat Shields in Handling Rings | Space Hardware Flatcar Load | 1:87",
          ["heat shield", "space capsule", "space hardware", "space center", "aerospace", "spacecraft",
           "machinery load", "rocket", "ho scale load"],
          _x("HO Scale Capsule Heat Shields in Handling Rings Flatcar Load 1:87 Printed", "a 40 ft flatcar",
             "Modern (1960s-present)", "Tan"), scene=scene_heatshield),
    entry("dockingadapter", "L", "Docking Adapters Load", 1,
          "Three docking adapters on handling stands for a 40 ft flatcar: the conical adapters with berthing rings, the "
          "docking ring and three guide petals on top, on their legs.",
          [_p("Docking-adapter", docking_adapter, "Silver", 3)],
          "17.99", "HO Scale Spacecraft Docking Adapters 3 pc | Space Hardware Flatcar Load | 1:87",
          ["docking adapter", "space station", "space hardware", "space center", "aerospace", "spacecraft",
           "machinery load", "rocket", "ho scale load"],
          _x("HO Scale Spacecraft Docking Adapters 3 pc Space Hardware Flatcar Load 1:87", "a 40 ft flatcar",
             "Modern (1990s-present)", "Silver"), scene=scene_dockingadapter),
    entry("telescope", "L", "Space Telescope Tube Load", 1,
          "A space telescope tube assembly on its cradles on a 60 ft flatcar: the light shield with its aperture door laid "
          "back, the forward shell with handrails and rings, the aft shroud with instrument bay doors, the stowed array "
          "masts and antenna booms.",
          [_p("Telescope-tube", telescope_tube, "Silver", 1)],
          "22.99", "HO Scale Space Telescope Tube on Cradles | Space Hardware Flatcar Load | Printed | 1:87",
          ["space telescope", "telescope", "space hardware", "space center", "aerospace", "observatory",
           "machinery load", "rocket", "ho scale load"],
          _x("HO Scale Space Telescope Tube Assembly on Cradles Flatcar Load 1:87", "a 60 ft flatcar",
             "Modern (1990s-present)", "Silver"), scene=scene_telescope),
    entry("robotarm", "L", "Station Arm Crates Load", 1,
          "Two open shipping crates on a 53 ft flatcar, each holding a station robotic arm's two booms in foam: the booms "
          "with their joint housings, the end effector, the crate with skids and battens.",
          [_p("Arm-crate", arm_crate, "Caramel", 2)],
          "17.99", "HO Scale Space Station Robotic Arm Crates | Space Hardware Flatcar Load | 1:87",
          ["robotic arm", "space station", "space hardware", "space center", "aerospace", "shipping crate",
           "machinery load", "crates", "ho scale load"],
          _x("HO Scale Space Station Robotic Arm Booms in Crates Flatcar Load 1:87", "a 53 ft flatcar",
             "Modern (1980s-present)", "Tan"), scene=scene_robotarm),
    entry("tvac", "L", "Thermal Vacuum Chamber Load", 1,
          "A thermal vacuum test chamber on its saddles on a 60 ft flatcar: the big vessel with stiffener rings, the door's "
          "clamp ring and hinge arm, three cryopumps with valves on top and the feedthrough ports.",
          [_p("TVAC-chamber", tvac_chamber, "Light Gray", 1)],
          "21.99", "HO Scale Thermal Vacuum Test Chamber | Space Center Heavy Haul Flatcar Load | 1:87",
          ["vacuum chamber", "space center", "test chamber", "aerospace", "pressure vessel", "heavy haul",
           "machinery load", "space hardware", "ho scale load"],
          _x("HO Scale Thermal Vacuum Test Chamber Space Center Heavy Haul Flatcar Load", "a 60 ft flatcar",
             "Modern (1960s-present)", "Light Gray"), scene=scene_tvac),
    entry("propspheres", "L", "Propellant Spheres Load", 1,
          "Pairs of titanium propellant tank spheres in shipping frames for a 40 ft flatcar: each sphere with its equator "
          "weld land and port, seated in a ring on the frame between the corner posts and top ties.",
          [_p("Sphere-frame", sphere_frame, "Silver", 2)],
          "17.99", "HO Scale Spacecraft Propellant Tank Spheres in Frames | Space Hardware Load | 1:87",
          ["propellant tank", "spheres", "space hardware", "space center", "aerospace", "spacecraft",
           "machinery load", "rocket", "ho scale load"],
          _x("HO Scale Spacecraft Propellant Tank Spheres in Frames Flatcar Load 1:87", "a 40 ft flatcar",
             "Modern (1960s-present)", "Silver"), scene=scene_propspheres),
    entry("radiotelescope", "S", "Radio Telescope", 1,
          "A big az-el radio telescope pointed at the sky: the dish with its quadripod and subreflector, the elevation "
          "cradle on the alidade's A-frames, the azimuth track with bogies and the control building. About 70 mm tall.",
          [_p("Radio-telescope", radio_telescope, "White", 1)],
          "23.99", "HO Scale Radio Telescope Dish | Observatory Tracking Station Scenery | Printed | 1:87",
          ["radio telescope", "observatory", "satellite dish", "space center", "tracking station", "science",
           "ho scenery", "landmark", "aerospace"],
          _x("HO Scale Radio Telescope Dish Observatory Tracking Station Scenery 1:87", "scenery (about 70 mm tall)",
             "Transition / Modern (1960s-present)", "White")),
    entry("habitat", "S", "Habitat Dome Outpost", 1,
          "An off-world habitat outpost: the inflatable dome with its restraint straps on a regolith berm, the airlock "
          "tunnel with its hatch and docking skirt, three solar panels on their frames and the antenna mast. A science "
          "fiction scene or a test site on Earth.",
          [_p("Habitat-dome", habitat_dome, "White", 1)],
          "19.99", "HO Scale Habitat Dome Outpost | Space Base Sci-Fi Scenery | Printed | 1:87",
          ["habitat dome", "space base", "sci fi", "moon base", "mars base", "space center", "ho scenery",
           "outpost", "futuristic"],
          _x("HO Scale Habitat Dome Outpost Space Base Sci Fi Scenery 1:87 Printed", "scenery (about 70 mm long)",
             "Future", "White")),
    entry("surfacehab", "S", "Surface Habitat Module", 1,
          "A surface habitat module standing on four landing legs on a regolith plate with rocks: the cylinder with window "
          "ports, the access tube and ladder down, radiator panels on the roof and the antenna.",
          [_p("Surface-habitat", surface_hab, "White", 1)],
          "19.99", "HO Scale Surface Habitat Module on Legs | Moon Mars Base Scenery | Printed | 1:87",
          ["habitat module", "moon base", "mars base", "space base", "sci fi", "space center", "ho scenery",
           "outpost", "futuristic"],
          _x("HO Scale Surface Habitat Module on Legs Moon Mars Base Scenery 1:87", "scenery (about 55 mm long)",
             "Future", "White")),
    entry("procstand", "S", "Payload Processing Stand", 1,
          "A clean-room payload processing corner: a satellite bus on its rotation fixture inside a three-level work stand "
          "with rails and a ladder, the grid floor and two clean-room walls with HEPA panels. An open-front diorama.",
          [_p("Processing-stand", processing_stand, "White", 1)],
          "21.99", "HO Scale Payload Processing Clean Room Stand | Space Center Diorama Scenery | 1:87",
          ["clean room", "payload processing", "satellite", "space center", "aerospace", "diorama", "ho scenery",
           "work stand", "space hardware"],
          _x("HO Scale Payload Processing Clean Room Work Stand Diorama Scenery 1:87", "scenery (about 45 mm square)",
             "Modern (1970s-present)", "White")),
    entry("groundstation", "D", "Ground Station Dishes", 2,
          "A satellite ground station: two big and two small dishes on their pads with feeds, king-post mounts and cable "
          "boxes, and the equipment shelter with its door, AC unit and waveguide bridge stub.",
          [_p("Dish-big", ground_dish_big, "White", 2), _p("Dish-small", ground_dish_small, "White", 2),
           _p("Equipment-shelter", equipment_shelter, "Light Gray", 1)],
          "14.99", "HO Scale Satellite Ground Station Dishes and Shelter 5 pc | Details | Printed | 1:87",
          ["satellite dish", "ground station", "antenna", "space center", "telecom", "tracking station", "ho details",
           "aerospace", "rooftop"],
          _x("HO Scale Satellite Ground Station Dishes and Equipment Shelter 5 pc 1:87", "detail parts",
             "Modern (1970s-present)", "White, Gray")),
    entry("recovery", "D", "Recovery Gear Pallets", 2,
          "Capsule recovery gear on two pallets: four packed parachute bags each with their riser bundles, a flotation "
          "collar folded in its bag and the line coil. For a space center dock or a recovery ship scene.",
          [_p("Recovery-pallet", recovery_pallet, "Pumpkin Orange", 2, (1.2, "Caramel"))],
          "11.99", "HO Scale Capsule Recovery Gear Pallets | Parachutes and Flotation | Details | 1:87",
          ["parachute", "recovery gear", "space capsule", "space center", "aerospace", "pallet load", "ho details",
           "navy", "spacecraft"],
          _x("HO Scale Capsule Recovery Gear Pallets Parachutes Flotation Details 1:87", "detail parts",
             "Modern (1960s-present)", "Orange, Tan")),
    entry("dollies", "D", "Spacecraft Dollies", 2,
          "Spacecraft ground handling: a rotation dolly with uprights, trunnion bearings, fixture beam and handwheel "
          "gearbox; and a low eight-wheel transport dolly with load pads and tie-down rings. Both with tow bars.",
          [_p("Rotation-dolly", rotation_dolly, "Sunflower Yellow", 1), _p("Transport-dolly", transport_dolly, "Sunflower Yellow", 1)],
          "11.99", "HO Scale Spacecraft Rotation and Transport Dollies | Space Center Details | 1:87",
          ["dolly", "ground support", "space center", "aerospace", "spacecraft", "gse", "ho details", "hangar",
           "space hardware"],
          _x("HO Scale Spacecraft Rotation and Transport Dollies Space Center Details 1:87", "detail parts",
             "Modern (1960s-present)", "Yellow")),
    entry("dewars", "D", "Dewars and Gas Cylinder Rack", 2,
          "Cryogenic and gas service details: a cart of three liquid nitrogen dewars with domed tops, valve guards and "
          "gauges, and a rack of six high-pressure cylinders with their manifold. For a lab, a pad or a hangar.",
          [_p("Dewar-cart", dewar_cart, "Silver", 1), _p("Cylinder-rack", cylinder_rack, "Mistletoe Green", 1)],
          "11.99", "HO Scale Dewar Cart and Gas Cylinder Rack | Space Center Lab Details | Printed | 1:87",
          ["dewar", "gas cylinders", "space center", "laboratory", "cryogenic", "hangar", "ho details",
           "aerospace", "industrial"],
          _x("HO Scale Liquid Nitrogen Dewar Cart and Gas Cylinder Rack Details 1:87", "detail parts",
             "Modern (1960s-present)", "Silver, Green")),
]
