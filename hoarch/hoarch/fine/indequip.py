"""Fine-detail series: industrial equipment. Parts and packages, never whole machines: compressor skids, crawler
undercarriage, dozer blades, excavator booms, crane booms and blocks, pumps, heat exchangers, process columns;
scenery (silos, baghouse, pipe rack, skid office, storage racks) and detail packs. For the 0.2 mm nozzle."""
import math

import numpy as np
from manifold3d import Manifold as M

from .kit import (bolt_faces_x, cs, ext_z, flange_y, nameplate_y, B, Bc, C, CX, CY, D, EPS, U, bar, bolts_line, bolts_ring, crate, door_x, door_y, drum, ext_x, ext_y,
                  flange_x, flange_z, ft, gas_cylinder, girth_x, grating, handrail, hcyl_x, hcyl_y, hexz, ibeam_x,
                  inch, ladder, louvres_x, louvres_y, pallet, rivet_row, skid, stairs, tank_x, tank_z, timber, timber_y,
                  wheel_flat, tire_flat, truss_plane, lattice_tower)
from .base import _p, car, entry, piece as solid, put


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


# ================================================================== 1. air compressor skid
@solid
def compressor_skid():
    """A stationary air compressor package on its skid: the horizontal receiver with its heads, saddles, relief
    valve and drain; the two-stage compressor block with finned cylinders, the flywheel guard, the motor with its
    cooling fins and terminal box, the aftercooler with louvred sides, the discharge pipe to the receiver."""
    L, W = 40.0, 16.0
    ms = [skid(L, W, 0.9)]
    z0 = 0.9
    ms.append(tank_x(2.0, 20.0, -3.6, z0 + 3.4, 3.2, 0.5, z0 - EPS))
    for x in (5.0, 17.0):
        ms.append(Bc(x, -3.6, z0 - EPS, 1.2, 6.0, 1.4))
    ms.append(C(11.0, -3.6, z0 + 6.4, z0 + 8.2, 0.45, 12))                 # relief valve
    ms.append(C(11.0, -3.6, z0 + 8.0, z0 + 8.6, 0.7, 12))
    ms.append(C(8.0, -3.6, z0 + 6.4, z0 + 7.2, 0.9, 20))                   # gauge
    ms.append(Bc(10.0, 4.0, z0 - EPS, 7.0, 6.0, 5.0))                     # crankcase
    for x in (8.4, 11.6):                                                  # finned cylinders
        ms.append(C(x, 4.0, z0 + 5.0 - EPS, z0 + 9.4, 1.3, 24))
        for z in np.arange(z0 + 5.6, z0 + 9.0, 0.7):
            ms.append(C(x, 4.0, z, z + 0.3, 1.75, 24))
        ms.append(Bc(x, 4.0, z0 + 9.4 - EPS, 3.0, 3.0, 0.8))
    ms.append(bar((10.0, 4.0, z0 + 10.0), (10.0, 0.0, z0 + 10.0), 0.6))     # crossover pipe
    ms.append(bar((10.0, 0.0, z0 + 10.0), (10.0, -1.6, z0 + 5.4), 0.6))
    ms.append(Bc(14.2, 4.0, z0 - EPS, 1.4, 7.0, 7.4))                     # flywheel guard
    ms.append(M.hull_points([(x, y, z) for x in (13.6, 14.8) for (y, z) in ((0.5, z0 + 6.4), (7.5, z0 + 6.4), (4.0, z0 + 8.6))]))
    ms.append(hcyl_x(15.0, 27.0, 4.0, z0 + 3.0, 2.8, z0 - EPS))              # motor
    for x in np.arange(16.0, 26.5, 0.9):
        ms.append(girth_x(x, 4.0, z0 + 3.0, 2.8, 0.4, 0.25, z0 - EPS))
    ms.append(Bc(21.0, 4.0, z0 + 5.6, 2.4, 2.0, 1.6))                     # terminal box
    ms.append(Bc(32.0, 0.0, z0 - EPS, 10.0, 14.0, 9.0))                    # aftercooler cabinet
    for y, o in ((-7.0, -1), (7.0, 1)):
        ms.append(louvres_y(27.8, 36.2, z0 + 1.0, z0 + 8.0, y, o))
    for x in (29.5, 34.5):
        ms.append(C(x, 0.0, z0 + 9.0 - EPS, z0 + 9.6, 2.0, 32))             # fan rings
        ms.append(C(x, 0.0, z0 + 9.6 - EPS, z0 + 9.9, 0.6, 12))
    ms.append(bar((27.0, 0.0, z0 + 7.0), (17.0, -3.6, z0 + 7.0), 0.6))     # discharge to the receiver
    ms.append(Bc(17.0, -3.6, z0 + 5.6, 1.0, 1.0, 1.8))
    ms.append(Bc(37.8, -4.0, z0 - EPS, 2.6, 4.0, 6.0))                    # control panel
    ms.append(Bc(37.8, -4.0, z0 + 6.0 - EPS, 3.0, 4.6, 0.4))
    return U(ms)


def scene_compressor():
    s, zd, L = car(40.0)
    for x in (35.0, 105.0):
        put(s, compressor_skid(), "Cobalt Blue", None, x, 0, zd)
    return s


# ================================================================== 2. crawler track frames
@solid
def track_frame():
    """A crawler track frame with its track on, lying upright on blocking: the shoes with their grousers round
    the top run and the ends (the idler and sprocket ends rounded), the frame between with its rollers, the
    carrier rollers on top, the sprocket's teeth at one end, the recoil housing."""
    L, R, W = 56.0, 6.0, 9.0
    zc = R + 0.8
    ms = []
    loop = U(hcyl_y(-W / 2, W / 2, R, zc, R), hcyl_y(-W / 2, W / 2, L - R, zc, R), B(R, -W / 2, zc - R, L - R, W / 2, zc + R))
    inner = U(CY(-W, W, R, zc, R - 1.2), CY(-W, W, L - R, zc, R - 1.2), B(R, -W, zc - R + 1.2, L - R, W, zc + R - 1.2))
    track = D(loop, inner)
    for x in np.arange(R, L - R, 1.6):                                   # grousers on the top run
        track = track + B(x, -W / 2, zc + R - EPS, x + 0.45, W / 2, zc + R + 0.5)
    for k in range(1, 10):                                              # and round the ends
        for cx, a0 in ((R, 90.0), (L - R, -90.0)):
            a = math.radians(a0 + k * 18.0)
            pos = (cx + (R + 0.0) * math.cos(a), 0.0, zc + R * math.sin(a))
            if pos[2] > zc - R * 0.7:
                track = track + Bc(pos[0], 0, pos[2] - 0.25, 0.5, W, 0.5)
    ms.append(track)
    ms.append(B(R, -W / 2 + 1.4, 0.8 - EPS, L - R, W / 2 - 1.4, zc - R + 1.2 + EPS))   # the frame and rollers
    ms.append(B(R - 1.0, -2.0, zc - R + 1.2 - EPS, L - R + 1.0, 2.0, zc + R - 1.2 + EPS))
    for x in np.linspace(R + 4.0, L - R - 4.0, 6):
        for y, o in ((-W / 2 + 1.4, -1), (W / 2 - 1.4, 1)):
            ms.append(hcyl_y(min(y, y + o * 0.4), max(y, y + o * 0.4), x, zc - R + 3.0, 1.6, 0.8))
    for x in (L * 0.38, L * 0.62):                                       # carrier rollers
        ms.append(hcyl_y(-2.6, 2.6, x, zc + R - 2.6, 1.3, zc - 2.0))
    for k in range(12):                                                  # sprocket teeth showing through
        a = 2 * math.pi * k / 12
        ms.append(hcyl_y(W / 2 - EPS, W / 2 + 0.5, L - R + (R - 2.2) * math.cos(a), zc + (R - 2.2) * math.sin(a), 0.7,
                         zc - R + 1.2))
    ms.append(hcyl_y(W / 2 - EPS, W / 2 + 0.9, L - R, zc, 2.2, zc - R + 1.2))
    ms.append(hcyl_y(-W / 2 - 0.6, -W / 2 + EPS, R, zc, 1.8, zc - R + 1.2))   # idler hub
    ms.append(B(0.4, -W / 2 - 0.2, 0, L - 0.4, W / 2 + 0.2, 0.8))             # the bottom run, flat on the plate
    for x in np.arange(0.8, L - 0.8, 1.6):
        ms.append(B(x, -W / 2 - 0.2, 0.0, x + 0.6, W / 2 + 0.2, 0.3))
    return U(ms)


@solid
def track_blocking():
    return timber_y(-16.0, 16.0, 0, 0, 2.0, 1.4)


def scene_trackframes():
    s, zd, L = car(60.0)
    for x in (30.0, 95.0, 160.0):
        put(s, track_blocking(), "Cocoa Brown", None, x, 0, zd)
    for y in (-8.0, 8.0):
        put(s, track_frame(), "Black", None, L / 2, y, zd + 1.4)
    return s


# ================================================================== 3. dozer blade and ripper
@solid
def dozer_blade():
    """A big dozer's blade lying on its back on blocking: the curved moldboard (its face up), the end bits and
    cutting edge with bolt rows, the push arm trunnions and tilt cylinder brackets on the back (down, on lugs),
    the top spill guard."""
    L, H = 62.0, 18.0
    sec = [(0.0, 0.0), (H, 0.0)] + [(H * (1 - a), 1.6 + 4.0 * (2 * a - 1) ** 2) for a in np.linspace(0, 1, 17)]
    m = ext_x(sec, 0.0, L).translate([0, -H / 2, 0])          # the moldboard: its curved face up as it lies
    ms = [m]
    for x in (0.0, L - 1.2):                                  # end plates
        ms.append(B(x, -H / 2, 0, x + 1.2, H / 2, 5.6))
    for y in (-H / 2 + 3.0, H / 2 - 3.0):                       # wear liner seams along the face
        z = 1.6 + 4.0 * (2 * (1 - (y + H / 2) / H) - 1) ** 2
        ms.append(B(0.6, y - 0.2, z - 0.4, L - 0.6, y + 0.2, z + 0.25))
    ms.append(B(0, -H / 2 - 1.6, 0, L, -H / 2 + EPS, 2.2))      # cutting edge
    ms.append(bolts_line((2.0, -H / 2 - 0.8), (L - 2.0, -H / 2 - 0.8), 16, 2.2, 0.32, 0.2))
    for x in (0.0, L - 6.0):
        ms.append(B(x, -H / 2 - 2.4, 0, x + 6.0, -H / 2 + EPS, 2.6))   # end bits
    ms.append(B(0, H / 2 - EPS, 0, L, H / 2 + 1.6, 4.0))         # top spill guard
    return U(ms)


@solid
def ripper_shank():
    """A ripper shank lying on its side with the tooth and its pin, and the shank protector."""
    ms = [ext_z([(0, 0), (6.0, 0), (26.0, 4.0), (30.0, 8.0), (30.0, 11.0), (24.0, 11.0), (21.0, 7.0), (4.0, 4.0), (0, 4.0)], 0, 2.4)]
    ms.append(ext_z([(30.0, 8.0), (35.0, 9.2), (30.0, 11.0)], 0.4, 1.6))
    for p in ((2.0, 2.0), (7.0, 2.4)):
        ms.append(C(p[0], p[1], 2.4 - EPS, 3.0, 0.8, 16))
    ms.append(C(27.0, 9.4, 2.4 - EPS, 3.0, 0.6, 12))
    return U(ms)


@solid
def blade_blocking():
    return timber_y(-14.0, 14.0, 0, 0, 2.0, 1.6)


def scene_dozerblade():
    s, zd, L = car(53.0)
    for x in (50.0, 80.0, 110.0):
        put(s, blade_blocking(), "Cocoa Brown", None, x, 0, zd)
    put(s, dozer_blade(), "Sunflower Yellow", None, 80.0, 0, zd + 1.6)
    put(s, ripper_shank(), "Sunflower Yellow", None, 150.0, -4.0, zd)
    put(s, ripper_shank(), "Sunflower Yellow", None, 150.0, 8.0, zd)
    return s


# ================================================================== 4. excavator boom and stick
def _box_member(pts, w, h, z0=0.0):
    """A welded box member lying on its side: an outline in plan extruded w, with a raised weld line round its
    top edge."""
    m = ext_z(pts, z0, h)
    return m


@solid
def boom():
    """An excavator boom lying on its side on cribbing: the banana-curved box section with its side plates,
    the foot pin bosses, the cylinder brackets and the stick pin boss at the tip, the hydraulic lines
    clipped along its top."""
    pts = [(0, 0), (6.0, -2.0), (30.0, 6.0), (52.0, 4.0), (60.0, 1.0), (62.0, 4.0), (56.0, 9.0), (32.0, 12.0), (8.0, 5.0), (0, 5.0)]
    ms = [ext_z(pts, 0, 5.0)]
    ms.append(D(ext_z([(p[0], p[1]) for p in pts], 5.0 - EPS, 0.4),
                ext_z([(p[0] + 0.0, p[1]) for p in pts], 5.0, 1.0).scale([0.96, 0.8, 1]).translate([1.2, 1.2, 0])))
    for (x, y, r) in ((2.0, 2.5, 2.4), (60.0, 2.4, 2.2), (30.0, 9.0, 1.8)):
        ms.append(C(x, y, 0, 6.6, r, 32))
        ms.append(D(C(x, y, 6.6 - EPS, 7.0, r * 0.7, 24), C(x, y, 6.6, 7.2, r * 0.35, 16)))
    ms.append(ext_z([(26.0, 11.0), (34.0, 11.6), (32.0, 14.4), (28.0, 14.0)], 0.6, 3.8))
    for y0 in (6.8, 7.6):
        ms.append(bar((10.0, y0 - 1.0, 5.4), (30.0, y0 + 4.0, 5.4), 0.5))
        ms.append(bar((30.0, y0 + 4.0, 5.4), (54.0, y0 + 1.6, 5.4), 0.5))
    return U(ms)


@solid
def stick():
    """The excavator stick lying on its side: the tapered box with the boom pin boss, the bucket pin and link
    bosses at the tip, the cylinder bracket on the heel."""
    pts = [(0, 0), (40.0, 1.6), (44.0, 0.0), (44.0, 4.0), (38.0, 6.0), (4.0, 8.0), (0, 6.0)]
    ms = [ext_z(pts, 0, 4.4)]
    for (x, y, r) in ((3.0, 3.6, 2.2), (42.0, 2.0, 1.8), (36.0, 4.6, 1.4)):
        ms.append(C(x, y, 0, 5.8, r, 32))
    ms.append(ext_z([(0.0, 6.0), (4.0, 8.0), (2.0, 11.0), (-1.4, 9.0)], 0.4, 3.6))
    ms.append(C(0.6, 9.6, 0.4, 5.0, 1.2, 20))
    return U(ms)


@solid
def boom_crib():
    return timber_y(-12.0, 12.0, 0, 0, 2.0, 1.6)


def scene_boomstick():
    s, zd, L = car(60.0)
    for x in (30.0, 75.0, 120.0, 170.0):
        put(s, boom_crib(), "Cocoa Brown", None, x, 0, zd)
    put(s, boom(), "Sunflower Yellow", None, 75.0, 0, zd + 1.6)
    put(s, stick(), "Sunflower Yellow", None, 160.0, 0, zd + 1.6)
    return s


# ================================================================== 5. crane counterweights
@solid
def counterweight_stack():
    """Three crane counterweight slabs stacked on dunnage: each cast slab with its stepped interlocks, lifting
    lug pockets and cast-in weight numbers, the stacking pins showing on top."""
    L, W, H = 30.0, 12.0, 3.0
    ms = [B(2.0, 0, 0, 6.0, W, 1.0), B(L - 6.0, 0, 0, L - 2.0, W, 1.0)]
    for k in range(3):
        z = 1.0 + k * H
        s = D(B(0.0, 0.0, z - EPS, L, W, z + H), B(L / 2 - 3.0, -1, z + H - 0.6, L / 2 + 3.0, 1.2, z + H + 1),
              B(L / 2 - 3.0, W - 1.2, z + H - 0.6, L / 2 + 3.0, W + 1, z + H + 1))
        ms.append(s)
        ms.append(B(L / 2 - 2.0, -0.2, z + 0.8, L / 2 + 2.0, EPS, z + 2.2))   # cast-in number panel
    zt = 1.0 + 3 * H
    for x in (5.0, L - 5.0):
        ms.append(C(x, W / 2, zt - EPS, zt + 0.8, 1.0, 20))
        ms.append(C(x, W / 2, zt + 0.8 - EPS, zt + 1.3, 0.6, 20))
    for x in (2.0, L - 2.0):
        ms.append(D(B(x - 1.2, W / 2 - 2.0, zt - EPS, x + 1.2, W / 2 + 2.0, zt + 1.4),
                    B(x - 0.5, W / 2 - 3.0, zt + 0.5, x + 0.5, W / 2 + 3.0, zt + 1.0)))
    return U(ms)


def scene_counterweights():
    s, zd, L = car(50.0)
    for x, y in ((35.0, -6.6), (35.0, 6.6), (88.0, -6.6), (88.0, 6.6), (141.0, 0.0)):
        put(s, counterweight_stack(), "Gray", None, x, y, zd)
    return s


# ================================================================== 6. lattice crane boom sections
@solid
def boom_section(L=48.0, W=11.0, H=11.0):
    """A lattice crane boom insert lying on its side: four tube chords, the lacing on all four faces, the pinned
    connection lugs at each corner of both ends."""
    c = 1.1
    ms = []
    for y in (0.0, W - c):
        for z in (0.0, H - c):
            ms.append(B(0, y, z, L, y + c, z + c))
    n = 8
    ms.append(truss_plane((0, c / 2, c / 2), (L, c / 2, c / 2), (0, 0, H - c), n, c, 0.7, "x"))
    ms.append(truss_plane((0, W - c / 2, c / 2), (L, W - c / 2, c / 2), (0, 0, H - c), n, c, 0.7, "x"))
    for x in (2.0, L - 3.4):                                            # the end frames, plated
        ms.append(D(B(x, 0, 0, x + 1.4, W, H), B(x - 1, 1.4, 1.4, x + 3, W - 1.4, H - 1.4)))
    for z in (c / 2, H - c / 2):
        ms.append(truss_plane((0, c / 2, z), (L, c / 2, z), (0, W - c, 0), n, c, 0.6))
    for x, o in ((0.0, -1), (L, 1)):
        for y in (0.0, W - c):
            for z in (0.0, H - c):
                ms.append(B(x, y - 0.2, z, x + o * 2.0, y + c + 0.2, z + c))
                ms.append(D(B(x + o * 1.0 - 0.9, y - 0.2, z, x + o * 1.0 + 0.9, y + c + 0.2, z + c),
                            CY(y - 1, y + c + 1, x + o * 1.0, z + c / 2, 0.35, 12)))
    return U(ms)


@solid
def boom_tip():
    """The boom's tip section: the tapered lattice ending in the sheave head with four sheaves showing."""
    L, W, H = 30.0, 11.0, 11.0
    c = 1.1
    ms = []
    for y in (0.0, W - c):
        ms.append(B(0, y, 0, L - 6.0, y + c, c))
        ms.append(bar((0, y + c / 2, H - c / 2), (L - 6.0, y + c / 2, 5.0), c))
    ms.append(truss_plane((0, c / 2, c / 2), (L - 6.0, c / 2, c / 2), (0, 0, H - c), 5, c, 0.6).trim_by_plane(
        (-0.2, 0, -1.0), -H))
    ms.append(truss_plane((0, c / 2, c / 2), (L - 6.0, c / 2, c / 2), (0, W - c, 0), 5, c, 0.6))
    ms.append(truss_plane((0, W - c / 2, c / 2), (L - 6.0, W - c / 2, c / 2), (0, 0, 5.0), 5, c, 0.6))
    ms.append(B(L - 7.0, 0, 0, L, W, 2.0))                    # sheave head plate on the plate
    for y in np.linspace(1.6, W - 1.6, 4):
        ms.append(D(hcyl_y(y - 0.5, y + 0.5, L - 3.0, 5.0, 3.0, 2.0 - EPS), CY(y - 1, y + 1, L - 3.0, 5.0, 0.6, 12)))
    for y in (0.0, W - 1.0):
        ms.append(B(L - 7.0, y, 0, L - 0.5, y + 1.0, 7.0))
    return U(ms)


def scene_craneboom():
    s, zd, L = car(89.0)
    for x in (30.0, 90.0, 160.0, 230.0, 290.0):
        put(s, timber_y(-15.0, 15.0, 0, 0, 2.0, 1.4), "Cocoa Brown", None, x, 0, zd)
    put(s, boom_section(), "Sunflower Yellow", None, 55.0, -7.0, zd + 1.4)
    put(s, boom_section(), "Sunflower Yellow", None, 55.0, 7.0, zd + 1.4)
    put(s, boom_section(), "Sunflower Yellow", None, 130.0, -7.0, zd + 1.4)
    put(s, boom_section(), "Sunflower Yellow", None, 130.0, 7.0, zd + 1.4)
    put(s, boom_tip(), "Sunflower Yellow", None, 215.0, 0, zd + 1.4)
    put(s, boom_section(), "Sunflower Yellow", None, 268.0, 0, zd + 1.4)
    return s


# ================================================================== 7. hook blocks
@solid
def hook_block():
    """A big crane hook block standing on its hook's back in a cradle: the side plates with the sheave pin
    bosses and weight panels, the sheaves' rims showing between, the trunnion, the swivel and the hook with its
    safety latch, all on a steel cradle."""
    W, Tk, H = 12.0, 6.0, 14.0
    ms = [B(-9.0, -5.0, 0, 9.0, 5.0, 1.2)]                       # cradle
    for x in (-8.0, 8.0):
        ms.append(B(x - 0.8, -5.0, 1.2 - EPS, x + 0.8, 5.0, 6.0))
    ms.append(ext_y([(-3.6, 1.2 - EPS), (3.6, 1.2 - EPS), (2.0, 4.0), (-2.0, 4.0)], -1.2, 1.2))   # hook seat
    hook = ext_y([(-2.0, 4.0), (2.0, 4.0), (3.0, 7.0), (1.2, 9.0), (-1.2, 9.0), (-3.0, 7.0)], -1.0, 1.0)
    hook = D(hook, CY(-2, 2, 0, 6.6, 1.1, 20))
    ms.append(hook)
    ms.append(C(0, 0, 9.0 - EPS, 11.0, 1.2, 24))                 # shank and swivel nut
    ms.append(C(0, 0, 11.0 - EPS, 12.0, 2.0, 6))
    ms.append(Bc(0, 0, 12.0 - EPS, 5.0, 4.0, 1.6))               # trunnion
    for y in (-Tk / 2, Tk / 2 - 1.0):                            # side plates
        ms.append(ext_y([(-W / 2, 13.6), (W / 2, 13.6), (W / 2, 13.6 + H - 4.0), (0, 13.6 + H), (-W / 2, 13.6 + H - 4.0)], y, y + 1.0))
    ms.append(B(-W / 2 + 0.6, -Tk / 2, 13.6 - EPS, W / 2 - 0.6, Tk / 2, 14.4))
    zs = 14.4 + 4.4 - 0.8                                       # the sheave centre: rims sit into the base plate
    for y in np.linspace(-Tk / 2 + 1.4, Tk / 2 - 1.4, 3):        # sheave rims between the plates
        ms.append(D(CY(y - 0.4, y + 0.4, 0, zs, 4.4, 48), CY(y - 1, y + 1, 0, zs, 3.4, 48))
                  .trim_by_plane((0, 0, 1.0), 14.4 - EPS))
    for y, o in ((-Tk / 2, -1), (Tk / 2, 1)):
        ms.append(CY(min(y, y + o * 0.5), max(y, y + o * 0.5), 0, zs, 1.6, 24))
        ms.append(B(-3.6, y, 15.0, 3.6, y + o * 0.3, 17.0) if o > 0 else B(-3.6, y + o * 0.3, 15.0, 3.6, y, 17.0))
    return U(ms)


@solid
def headache_ball():
    """An overhaul ball on its cradle: the ball, the swivel and the hook, the cradle."""
    ms = [B(-5.0, -4.0, 0, 5.0, 4.0, 1.2)]
    ms.append(ext_y([(-3.0, 1.2 - EPS), (3.0, 1.2 - EPS), (2.2, 3.6), (-2.2, 3.6)], -1.6, 1.6))
    ms.append(D(ext_y([(-1.8, 3.4 - EPS), (1.8, 3.4 - EPS), (2.4, 5.8), (1.0, 7.4), (-1.0, 7.4), (-2.4, 5.8)], -1.4, 1.4),
                CY(-2, 2, 0, 5.4, 0.8, 16)))
    ms.append(C(0, 0, 7.4 - EPS, 8.4, 1.4, 24))
    ball = M.revolve(cs([(0, 0), (2.4, 0)] + [
        (3.6 * math.sin(a), 3.6 * (1 - math.cos(a))) for a in np.linspace(math.radians(42), math.pi, 18)]), 48)
    ms.append(ball.translate([0, 0, 8.4 - EPS - 3.6 * (1 - math.cos(math.radians(42)))]).trim_by_plane((0, 0, 1), 8.4 - EPS))
    ms.append(C(0, 0, 8.4 + 7.2 - 3.6 * (1 - math.cos(math.radians(42))) - 0.4, 8.4 + 7.2 + 0.4, 0.8, 16))
    return U(ms)


def scene_hookblock():
    s, zd, L = car(40.0)
    put(s, hook_block(), "Sunflower Yellow", None, 45.0, 0, zd)
    put(s, headache_ball(), "Sunflower Yellow", None, 100.0, -5.0, zd)
    put(s, headache_ball(), "Sunflower Yellow", None, 100.0, 6.0, zd)
    return s


# ================================================================== 8. pump skids
@solid
def pump_skid():
    """A horizontal centrifugal pump set on its baseplate: the volute casing with the suction and discharge
    flanges, the bearing frame, the coupling guard, the motor with fins and terminal box, the drip rim and
    grout holes of the baseplate."""
    L, W = 30.0, 9.0
    ms = [B(0, -W / 2, 0, L, W / 2, 1.0), D(B(0, -W / 2, 1.0 - EPS, L, W / 2, 1.6), B(0.5, -W / 2 + 0.5, 1.0, L - 0.5, W / 2 - 0.5, 2))]
    for x in (4.0, 15.0, 25.0):
        ms.append(Bc(x, 0, 1.0 - EPS, 4.0, 5.0, 1.0))
    zc = 5.2
    ms.append(hcyl_x(2.0, 6.0, 0, zc, 3.2, 1.0 - EPS))                # volute
    ms.append(hcyl_x(0.0, 2.0 + EPS, 0, zc, 1.6, 1.0 - EPS))          # suction nozzle and flange
    ms.append(flange_x(0.0, 0, zc, 2.2, 0.5, 1.0 - EPS))
    ms.append(C(4.0, 0, zc - EPS, zc + 4.6, 1.2, 24))               # discharge
    ms.append(flange_z(4.0, 0, zc + 4.6 - EPS, 1.9, 0.5, 6))
    ms.append(hcyl_x(6.0 - EPS, 12.0, 0, zc, 1.8, 1.0 - EPS))          # bearing frame
    ms.append(B(12.0, -1.6, 2.0 - EPS, 16.0, 1.6, zc + 1.8))           # coupling guard
    ms.append(M.hull_points([(x, y, zc + 1.8) for x in (12.0, 16.0) for y in (-1.6, 1.6)] + [(x, 0, zc + 2.6) for x in (12.0, 16.0)]))
    ms.append(hcyl_x(16.0 - EPS, 28.0, 0, zc, 3.0, 2.0 - EPS))          # motor
    for x in np.arange(17.0, 27.6, 0.8):
        ms.append(girth_x(x, 0, zc, 3.0, 0.35, 0.25, 2.0 - EPS))
    ms.append(Bc(22.0, 0, zc + 2.6, 2.6, 2.2, 1.6))
    ms.append(Bc(22.0, 0, 2.0 - EPS, 10.0, 5.0, 0.8))
    return U(ms)


def scene_pumpskid():
    s, zd, L = car(40.0)
    for x in (30.0, 70.0, 110.0):
        for y in (-7.0, 7.0):
            put(s, pump_skid(), "Cobalt Blue", None, x, y, zd)
    return s


# ================================================================== 9. shell and tube heat exchanger
@solid
def heat_exchanger():
    """A shell-and-tube heat exchanger on its two saddles: the shell with its expansion bellows and girth welds,
    the channel head and its bolted cover, the floating head cover, the nozzles with flanges on top and bottom,
    the nameplate, the lifting lugs."""
    L, R = 60.0, 5.6
    zc = R + 2.2
    ms = []
    ms.append(hcyl_x(6.0, L - 6.0, 0, zc, R, 0.0))
    for x in (14.0, 30.0, 46.0):
        ms.append(girth_x(x, 0, zc, R, 0.4, 0.2, 0.0))
    ms.append(hcyl_x(28.0, 32.0, 0, zc, R + 0.7, 0.0))                 # bellows
    for x in np.arange(28.4, 31.8, 0.7):
        ms.append(girth_x(x, 0, zc, R + 0.7, 0.3, 0.3, 0.0))
    for x0, x1 in ((0.6, 6.0 + EPS), (L - 6.0 - EPS, L - 1.0)):         # channel and head
        ms.append(hcyl_x(x0, x1, 0, zc, R + 0.4, 0.0))
    for x in (6.0, L - 6.0):
        ms.append(hcyl_x(x - 0.6, x + 0.6, 0, zc, R + 1.3, 0.0))       # body flanges
        ms.append(bolt_faces_x(x, 0, zc, R + 1.0, 16, 1))
    ms.append(hcyl_x(0.0, 0.6 + EPS, 0, zc, R + 1.0, 0.0))             # channel cover
    for x, z0, z1 in ((3.0, zc + R - 0.5, zc + R + 3.0), (L - 10.0, zc + R - 0.5, zc + R + 3.0), (10.0, zc + R - 0.5, zc + R + 2.4)):
        ms.append(C(x, 0, z0, z1, 1.2, 24))
        ms.append(flange_z(x, 0, z1 - EPS, 1.9, 0.5, 6))
    for x in (12.0, L - 12.0):                                          # saddles
        ms.append(B(x - 1.5, -R - 0.6, 0, x + 1.5, R + 0.6, 2.2 + R * 0.6))
        ms.append(B(x - 2.5, -R - 2.6, 0, x + 2.5, R + 2.6, 0.8))
    ms.append(B(20.0, -0.5, zc + R - 0.4, 23.0, 0.5, zc + R + 1.4))      # lifting lugs
    ms.append(B(38.0, -0.5, zc + R - 0.4, 41.0, 0.5, zc + R + 1.4))
    ms.append(nameplate_y(36.0, -R + 0.1, zc + 0.0, 2.4, 1.6, -1))
    return U(ms)


def scene_heatex():
    s, zd, L = car(53.0)
    put(s, heat_exchanger(), "Light Gray", None, L / 2 - 30.0, -7.5, zd)
    put(s, heat_exchanger(), "Light Gray", None, L / 2 + 30.0, 7.5, zd, rz=180)
    return s


# ================================================================== 10. packaged cooling tower cell
@solid
def cooling_cell():
    """A factory-assembled cooling tower cell: the casing with its corrugated panels, the air inlet louvres on
    two sides, the fan deck with the fan cylinder and the motor's guard, the access door, the ladder and the
    handrail round the deck, the basin with its outlet."""
    L, W, H = 32.0, 26.0, 22.0
    ms = [B(-L / 2, -W / 2, 0, L / 2, W / 2, 2.6)]
    ms.append(B(-L / 2, -W / 2, 2.6 - EPS, L / 2, W / 2, H))
    for y, o in ((-W / 2, -1), (W / 2, 1)):
        ms.append(louvres_y(-L / 2 + 1.0, L / 2 - 1.0, 3.0, 9.0, y, o, 0.6))
        for x in np.arange(-L / 2 + 1.0, L / 2 - 0.5, 1.2):
            ms.append(B(x, y - o * EPS, 9.6, x + 0.5, y + o * 0.25, H - 0.6) if o > 0 else B(x, y + o * 0.25, 9.6, x + 0.5, y + EPS, H - 0.6))
    for x, o in ((-L / 2, -1), (L / 2, 1)):
        for y in np.arange(-W / 2 + 1.0, W / 2 - 0.5, 1.2):
            ms.append(B(x - o * EPS, y, 3.0, x + o * 0.25, y + 0.5, H - 0.6) if o > 0 else B(x + o * 0.25, y, 3.0, x + EPS, y + 0.5, H - 0.6))
    ms.append(door_x(-3.0, 3.0, 3.0, 11.0, L / 2, 1))
    ms.append(D(C(0, 0, H - EPS, H + 6.0, 9.0, 72), C(0, 0, H + 0.6, H + 7.0, 8.4, 72)))   # fan cylinder
    for a in range(0, 180, 30):                                         # fan guard bars
        ms.append(bar((-8.6 * math.cos(math.radians(a)), -8.6 * math.sin(math.radians(a)), H + 5.6),
                      (8.6 * math.cos(math.radians(a)), 8.6 * math.sin(math.radians(a)), H + 5.6), 0.4))
    ms.append(D(C(0, 0, H + 5.6 - EPS, H + 6.0, 8.8, 72), C(0, 0, H + 5.0, H + 7.0, 8.2, 72)))
    ms.append(C(0, 0, H + 0.6 - EPS, H + 5.6 + EPS, 1.4, 24))           # motor hub
    pts = [(-L / 2 + 0.4, -W / 2 + 0.4, H), (L / 2 - 0.4, -W / 2 + 0.4, H), (L / 2 - 0.4, W / 2 - 0.4, H), (-L / 2 + 0.4, W / 2 - 0.4, H)]
    ms.append(handrail(pts + [pts[0]], ft(3.5), 3.5))
    ms.append(ladder(-L / 2 - 0.2, 6.0, 0.0, H + ft(3.5), 2.2, "y"))
    ms.append(hcyl_y(W / 2 - EPS, W / 2 + 2.0, 8.0, 1.6, 1.4, 0.0))       # basin outlet
    ms.append(flange_y(8.0, W / 2 + 2.0, 1.6, 1.9, 0.5, 0.0))
    return U(ms)


def scene_coolingcell():
    s, zd, L = car(50.0)
    put(s, cooling_cell(), "Light Gray", None, L / 2 - 30.0, 0, zd)
    put(s, cooling_cell(), "Light Gray", None, L / 2 + 30.0, 0, zd, rz=180)
    return s


# ================================================================== 11. process column section
@solid
def column_section():
    """A process column section lying on its saddles: the shell with its girth welds, the platform clips and
    ladder clips in rows, the manways with davits, the nozzles with their flanges, the skirt ring at one end."""
    L, R = 76.0, 6.8
    zc = R + 2.6
    ms = [hcyl_x(0.0, L, 0, zc, R, 0.0)]
    for x in np.arange(8.0, L - 4.0, 12.0):
        ms.append(girth_x(x, 0, zc, R, 0.4, 0.2, 0.0))
    ms.append(hcyl_x(0.0, 3.0, 0, zc, R + 0.6, 0.0))                   # flange rings at the ends
    ms.append(hcyl_x(L - 3.0, L, 0, zc, R + 0.6, 0.0))
    for x in (16.0, 44.0):                                              # manways on top with davits
        ms.append(C(x, 0, zc + R - 1.0, zc + R + 2.0, 2.0, 32))
        ms.append(C(x, 0, zc + R + 2.0 - EPS, zc + R + 2.7, 2.6, 32))
        ms.append(bar((x + 2.4, 0, zc + R + 2.6), (x + 2.4, 0, zc + R + 5.0), 0.5))
        ms.append(bar((x + 2.4, 0, zc + R + 5.0), (x, 0, zc + R + 5.0), 0.5))
    for x in (8.0, 30.0, 58.0, 68.0):
        ms.append(C(x, 0, zc + R - 1.0, zc + R + 2.4, 0.9, 20))
        ms.append(flange_z(x, 0, zc + R + 2.4 - EPS, 1.5, 0.45, 6))
    for x in np.arange(6.0, L - 4.0, 6.0):                              # platform clips along the top
        for y in (-3.0, 3.0):
            ms.append(B(x - 0.4, y - 0.25, zc + R - 1.0, x + 0.4, y + 0.25, zc + R + 0.8))
    for x in (14.0, L - 14.0):
        ms.append(B(x - 1.8, -R - 0.6, 0, x + 1.8, R + 0.6, 2.6 + R * 0.5))
        ms.append(B(x - 3.0, -R - 3.2, 0, x + 3.0, R + 3.2, 0.8))
    return U(ms)


def scene_proctank():
    s, zd, L = car(89.0)
    put(s, column_section(), "Light Gray", None, L / 2 - 42.0, 0, zd)
    put(s, column_section(), "Light Gray", None, L / 2 + 42.0, 0, zd)
    return s


# ================================================================== 12. skid fuel tanks
@solid
def fuel_tank():
    """A double-wall skid fuel tank: the rectangular tank with its rolled corners and stiffeners, the spill
    box and fill, the vent with its mushroom cap, the gauge and leak monitor, the forklift pockets, the
    dispenser pump with hose and nozzle on the end, the lifting lugs."""
    L, W, H = 30.0, 12.0, 10.0
    ms = [B(0, -W / 2, 0, L, W / 2, 1.4)]
    for x in (8.0, L - 8.0):
        ms.append(B(x - 2.0, -W / 2 - 0.3, 0, x + 2.0, W / 2 + 0.3, 1.4))     # forklift pocket channels
    tank = U(B(0.6, -W / 2 + 0.6, 1.4 - EPS, L - 0.6, W / 2 - 0.6, H), B(0, -W / 2, 1.4 - EPS, L, W / 2, H - 0.8),
             B(0.6, -W / 2, H - 0.8 - EPS, L - 0.6, W / 2, H - 0.4), B(0, -W / 2 + 0.6, H - 0.8 - EPS, L, W / 2 - 0.6, H - 0.4))
    ms.append(tank)
    for x in np.linspace(5.0, L - 5.0, 4):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(x - 0.4, y - o * EPS, 1.4, x + 0.4, y + o * 0.4, H - 0.8) if o > 0 else B(x - 0.4, y + o * 0.4, 1.4, x + 0.4, y + EPS, H - 0.8))
    ms.append(Bc(6.0, 0, H - EPS, 3.6, 3.6, 1.4))                     # spill box
    ms.append(Bc(6.0, 0, H + 1.4 - EPS, 3.8, 3.8, 0.3))
    ms.append(C(12.0, 2.0, H - EPS, H + 5.0, 0.4, 12))                 # vent
    ms.append(C(12.0, 2.0, H + 5.0 - EPS, H + 5.8, 1.0, 16, 0.4))
    ms.append(C(16.0, -2.0, H - EPS, H + 1.2, 1.0, 16))                # gauge
    ms.append(Bc(20.0, 2.5, H - EPS, 1.6, 1.6, 1.2))                    # leak monitor
    ms.append(Bc(L - 2.6, 0, H - EPS, 3.0, 4.0, 5.6))                  # dispenser
    ms.append(Bc(L - 2.6, 0, H + 5.6 - EPS, 3.6, 4.6, 0.4))
    ms.append(Bc(L - 4.2, 0, H + 2.0, 0.6, 2.4, 2.4))
    ms.append(bar((L - 1.4, 2.0, H + 4.6), (L - 0.8, 2.0, H + 0.2), 0.5))
    for x in (2.0, L - 6.0):
        ms.append(D(B(x - 0.8, -0.3, H - EPS, x + 0.8, 0.3, H + 1.6), CY(-1, 1, x, H + 1.0, 0.35, 12)))
    return U(ms)


def scene_fueltanks():
    s, zd, L = car(40.0)
    for x in (24.0, 68.0, 112.0):
        put(s, fuel_tank(), "Red", None, x, 0, zd, rz=90)
    return s


# ================================================================== 13. cement silo and batch plant (scenery)
@solid
def batch_silo():
    """A cement silo on its legs over a batch plant weigh hopper: the tall silo with its cone, girth bands, the
    roof with its dust collector and safety rail, the ladder with cage up the side, the fill pipe down to
    truck height, the four legs with X bracing, the screw conveyor out of the cone to the weigh hopper."""
    R, H, zl = 8.0, 44.0, 16.0
    ms = [B(-14.0, -12.0, 0, 18.0, 12.0, 1.0)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * 6.0, sy * 6.0
            ms.append(M.hull_points([(x + dx, y + dy, z) for dx in (-2.2, 2.2) for dy in (-2.2, 2.2) for z in (1.0 - EPS, 4.0)] +
                                    [(x + dx, y + dy, 5.0) for dx in (-1.2, 1.2) for dy in (-1.2, 1.2)]))   # piers
            ms.append(Bc(x, y, 1.0 - EPS, 2.0, 2.0, zl + 2.0))
    for y in (-6.0, 6.0):
        ms.append(bar((-6.0, y, 3.0), (6.0, y, zl - 1.0), 0.6))
        ms.append(bar((6.0, y, 3.0), (-6.0, y, zl - 1.0), 0.6))
    for x in (-6.0, 6.0):
        ms.append(bar((x, -6.0, 3.0), (x, 6.0, zl - 1.0), 0.6))
        ms.append(bar((x, 6.0, 3.0), (x, -6.0, zl - 1.0), 0.6))
    ms.append(tank_z(0, 0, zl - 6.0, zl + H, R, 0.15, 72, 6.0).translate([0, 0, 0]))   # silo with its 45 degree cone
    ms.append(C(0, 0, zl - 9.0, zl - 6.0 + EPS, 2.0, 24))              # outlet
    for z in np.arange(zl + 4.0, zl + H - 2.0, 6.0):
        ms.append(C(0, 0, z, z + 0.4, R + 0.25, 72))
    ms.append(Bc(0, 0, zl + H - 0.4, 5.0, 4.0, 3.0))                   # bin vent dust collector
    ms.append(handrail([(R - 3.0, y, zl + H) for y in (-4.0, 4.0)], ft(3.5), 2.5, posts_from=zl + H - 1.6))
    ms.append(ladder(-R - 1.0, 0.0, 1.0, zl + H + 0.4, 2.0, "y"))
    ms.append(bar((R - 0.6, 3.0, zl + H - 1.0), (R + 1.4, 3.0, zl + H - 1.0), 0.8))   # fill pipe down the side
    ms.append(B(R + 0.9, 2.5, 1.0 - EPS, R + 1.9, 3.5, zl + H - 0.6))
    ms.append(bar((0.0, 0.0, zl - 9.0), (12.0, 0.0, 6.0), 1.6))          # screw conveyor
    ms.append(B(10.0, -3.0, 1.0 - EPS, 16.0, 3.0, 2.0))
    ms.append(M.hull_points([(x, y, z) for x in (10.0, 16.0) for y in (-3.0, 3.0) for z in (6.0,)] +
                            [(x, y, 2.0) for x in (12.0, 14.0) for y in (-1.0, 1.0)]))
    for x in (10.6, 15.4):
        ms.append(B(x - 0.3, -2.6, 2.0 - EPS, x + 0.3, 2.6, 6.0))
    return U(ms)


# ================================================================== 14. baghouse dust collector (scenery)
@solid
def baghouse():
    """A pulse-jet baghouse: the tall housing with its stiffener grid, the walk-in clean-air plenum doors on the
    roof, the hopper bottoms (at 45 degrees) over rotary airlocks, the leg frame, the inlet duct, the fan and its
    stack, the access stair to the roof."""
    L, W, H, zh = 30.0, 14.0, 22.0, 14.0
    ms = [B(-L / 2 - 2.0, -W / 2 - 10.0, 0, L / 2 + 10.0, W / 2 + 2.0, 1.0)]
    for x in (-L / 2 + 1.0, 0.0, L / 2 - 1.0):
        for y in (-W / 2 + 1.0, W / 2 - 1.0):
            ms.append(M.hull_points([(x + dx, y + dy, z) for dx in (-1.9, 1.9) for dy in (-1.9, 1.9) for z in (1.0 - EPS, 4.4)] +
                                    [(x + dx, y + dy, 5.4) for dx in (-1.0, 1.0) for dy in (-1.0, 1.0)]))   # piers
            ms.append(Bc(x, y, 1.0 - EPS, 2.0, 2.0, zh + 1.0))
    for k in range(3):                                                  # hoppers
        x = -L / 2 + 5.0 + k * 10.0
        ms.append(M.hull_points([(x + dx, y, zh) for dx in (-5.0, 5.0) for y in (-W / 2, W / 2)] +
                                [(x + dx, y, zh - 5.0) for dx in (-1.2, 1.2) for y in (-1.2, 1.2)]))
        ms.append(Bc(x, 0, zh - 7.0, 2.4, 2.4, 2.0 + EPS))
        ms.append(Bc(x, 0, 1.0 - EPS, 1.2, 1.2, zh - 7.0))
    ms.append(B(-L / 2, -W / 2, zh - EPS, L / 2, W / 2, zh + H))
    for x in np.linspace(-L / 2 + 2.5, L / 2 - 2.5, 7):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(x - 0.3, y, zh, x + 0.3, y + o * 0.45, zh + H) if o > 0 else B(x - 0.3, y + o * 0.45, zh, x + 0.3, y, zh + H))
    for z in (zh + 7.0, zh + 14.0):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(-L / 2, y, z, L / 2, y + o * 0.45, z + 0.5) if o > 0 else B(-L / 2, y + o * 0.45, z, L / 2, y, z + 0.5))
    for x in np.linspace(-L / 2 + 4.0, L / 2 - 4.0, 4):                 # roof doors
        ms.append(Bc(x, 0, zh + H - EPS, 5.0, W - 4.0, 0.6))
        ms.append(Bc(x, -W / 2 + 2.6, zh + H + 0.6 - EPS, 3.0, 0.6, 0.4))
    pts = [(-L / 2 + 0.4, -W / 2 + 0.4, zh + H), (L / 2 - 0.4, -W / 2 + 0.4, zh + H), (L / 2 - 0.4, W / 2 - 0.4, zh + H), (-L / 2 + 0.4, W / 2 - 0.4, zh + H)]
    ms.append(handrail(pts + [pts[0]], ft(3.5), 3.5))
    ms.append(Bc(-L / 2 - 1.0, 0, zh + 6.0, 2.0 + EPS, 6.0, 6.0))       # inlet duct stub
    ms.append(M.hull_points([(x, y, z) for x in (-L / 2 - 2.0, -L / 2 + EPS) for y in (-3.0, 3.0) for z in (zh + 6.0, zh + 12.0)] +
                            [(-L / 2 + EPS, y, zh + 4.0) for y in (-3.0, 3.0)]))
    fx, fy = L / 2 + 5.0, 0.0                                           # fan and stack
    ms.append(Bc(fx, fy, 1.0 - EPS, 6.0, 8.0, 1.0))
    ms.append(hcyl_y(fy - 2.0, fy + 2.0, fx, 6.0, 4.0, 2.0 - EPS))
    ms.append(C(fx, fy, 6.0, 36.0, 1.8, 32))
    ms.append(bar((L / 2 - EPS, 0, zh + H - 3.0), (fx, 0, zh + H - 3.0), 2.4))
    ms.append(ladder(L / 2 + 0.9, -W / 2 + 3.0, 1.0, zh + H + 0.4, 2.0, "y"))
    return U(ms)


# ================================================================== 15. pipe rack module (scenery)
@solid
def pipe_rack():
    """A pipe rack module: three steel bents with knee braces, two tiers of beams, a run of pipes on the lower
    tier with insulated lines, a steam line with an expansion loop rising over the top tier, cable trays on the
    upper tier, the concrete piers."""
    L, W, h1, h2 = 64.0, 12.0, 14.0, 20.0
    ms = [B(-L / 2 - 2.0, -W / 2 - 3.0, 0, L / 2 + 2.0, W / 2 + 3.0, 0.8)]
    xs = np.linspace(-L / 2 + 2.0, L / 2 - 2.0, 3)
    for x in xs:
        for y in (-W / 2, W / 2):
            ms.append(M.hull_points([(x + dx, y + dy, z) for dx in (-1.9, 1.9) for dy in (-1.9, 1.9) for z in (0.8 - EPS, 4.4)] +
                                    [(x + dx, y + dy, 5.2) for dx in (-1.1, 1.1) for dy in (-1.1, 1.1)]))   # piers
            ms.append(Bc(x, y, 4.4, 1.6, 1.6, h2 - 4.4))
        for z in (h1, h2):
            ms.append(B(x - 0.6, -W / 2, z - 1.0, x + 0.6, W / 2, z))
        for y, o in ((-W / 2, 1), (W / 2, -1)):
            ms.append(bar((x, y + o * 0.6, h1 - 4.0), (x, y + o * 3.6, h1 - 1.0), 0.5))
    for z in (h1, h2):                                                  # longitudinal struts
        for y in (-W / 2, W / 2):
            ms.append(B(-L / 2 + 2.0, y - 0.4, z - 0.8, L / 2 - 2.0, y + 0.4, z))
    for k, y in enumerate(np.linspace(-W / 2 + 1.4, W / 2 - 1.4, 6)):
        r = 0.6 if k % 2 else 0.85
        p = hcyl_x(-L / 2, L / 2, y, h1 + r, r, h1 - EPS)
        if k == 0:                                                     # the insulated line: grooves at its bands
            p = D(p, *[D(CX(x - 0.25, x + 0.25, y, h1 + r, r + 1, 24), CX(x - 1, x + 1, y, h1 + r, r - 0.15, 24))
                       .trim_by_plane((0, 0, 1), h1 + 0.4) for x in np.linspace(-L / 2 + 6.0, L / 2 - 6.0, 6)])
        ms.append(p)
    ms.append(hcyl_x(-L / 2, -6.0, 3.0, h2 + 0.7, 0.7, h2 - EPS))       # steam line with a loop over the top
    ms.append(hcyl_x(6.0, L / 2, 3.0, h2 + 0.7, 0.7, h2 - EPS))
    for x in (-6.0, 6.0):
        ms.append(C(x, 3.0, h2, h2 + 7.0, 0.7, 16))
    ms.append(hcyl_x(-6.7, 6.7, 3.0, h2 + 7.0, 0.7))
    for x in (-6.0, 6.0):
        ms.append(Bc(x, 3.0, h2 + 7.0 - 0.7, 1.4, 1.4, 1.4))
    for y in (-4.0, -1.0):                                              # cable trays
        ms.append(D(B(-L / 2, y - 1.0, h2 - EPS, L / 2, y + 1.0, h2 + 0.8), B(-L / 2 - 1, y - 0.8, h2 + 0.3, L / 2 + 1, y + 0.8, h2 + 1)))
    return U(ms)


# ================================================================== 16. skid office (scenery)
@solid
def skid_office():
    """A skid-mounted site office: the steel box on its skid runners with tow eyes, the ribbed siding, two
    windows with security bars, the door with steps and a landing with handrail, the AC unit on the end wall,
    the roof with its edge and the vent, the meter base."""
    L, W, H = 40.0, 14.0, 12.0
    ms = []
    for y in (-W / 2 + 1.0, W / 2 - 1.0):
        ms.append(B(-L / 2 - 1.0, y - 1.0, 0, L / 2 + 1.0, y + 1.0, 1.4))
        for x, o in ((-L / 2 - 1.0, -1), (L / 2 + 1.0, 1)):
            ms.append(ext_z([(x, y - 1.0), (x + o * 1.4, y), (x, y + 1.0)], 0, 1.4))
    ms.append(B(-L / 2, -W / 2, 1.4 - EPS, L / 2, W / 2, H))
    for x in np.arange(-L / 2 + 0.6, L / 2 - 0.4, 1.0):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(x, y, 1.6, x + 0.4, y + o * 0.25, H - 0.4) if o > 0 else B(x, y + o * 0.25, 1.6, x + 0.4, y, H - 0.4))
    ms.append(B(-L / 2 - 0.3, -W / 2 - 0.3, H - EPS, L / 2 + 0.3, W / 2 + 0.3, H + 0.8))
    for x in (-12.0, 10.0):                                             # windows with bars
        ms.append(D(B(x - 3.0, -W / 2 - 0.5, 5.0, x + 3.0, -W / 2 + EPS, 9.0), B(x - 2.4, -W / 2 - 1, 5.6, x + 2.4, -W / 2 - 0.2, 8.4)))
        for xx in np.linspace(x - 1.8, x + 1.8, 5):
            ms.append(B(xx - 0.2, -W / 2 - 0.45, 5.6, xx + 0.2, -W / 2 - 0.2, 8.4))
    ms.append(door_y(-2.0, 2.0, 1.6, 10.0, -W / 2, -1))
    ms.append(B(-4.0, -W / 2 - 5.0, 0, 4.0, -W / 2 + EPS, 1.4))        # landing and steps
    ms.append(handrail([(-4.0, -W / 2 - 5.0, 1.4), (4.0, -W / 2 - 5.0, 1.4)], ft(3.0), 3.5))
    ms.append(Bc(L / 2 + 1.5, 0, 6.0, 3.0 + 2 * EPS, 6.0, 4.0))        # AC unit
    ms.append(M.hull_points([(x, y, z) for x in (L / 2, L / 2 + 3.0) for y in (-3.0, 3.0) for z in (6.0,)] + [(L / 2, y, 3.0) for y in (-3.0, 3.0)]))
    ms.append(louvres_x(-2.4, 2.4, 6.6, 9.4, L / 2 + 3.0, 1))
    ms.append(C(8.0, 2.0, H + 0.8 - EPS, H + 2.0, 0.8, 16))
    ms.append(Bc(L / 2 - 4.0, W / 2 + 0.3, 6.0, 2.0, 0.6 + EPS, 3.0))
    return U(ms)


# ================================================================== 17. steel storage cantilever rack (scenery)
@solid
def cantilever_rack():
    """A double-sided cantilever rack in a steel yard: three columns on their bases, four levels of arms each
    side with their lips, loaded with pipe bundles on the lower arms and angle iron on the upper, the bracing
    between the columns."""
    L, H = 50.0, 20.0
    ms = [B(-L / 2 - 1.0, -12.0, 0, L / 2 + 1.0, 12.0, 0.8)]
    xs = np.linspace(-L / 2 + 2.0, L / 2 - 2.0, 3)
    for x in xs:
        ms.append(M.hull_points([(x + dx, y, z) for dx in (-1.5, 1.5) for y in (-11.0, 11.0) for z in (0.8 - EPS, 3.2)] +
                                [(x + dx, y, 4.2) for dx in (-0.8, 0.8) for y in (-10.0, 10.0)]))
        ms.append(Bc(x, 0, 2.0 - EPS, 1.6, 2.0, H))
        for z in (6.0, 10.5, 15.0, 19.5):                             # arms at 45 degrees under, a lip at the tip
            for o in (-1, 1):
                ms.append(M.hull_points([(x + dx, o * y, zz) for dx in (-0.6, 0.6) for (y, zz) in
                                         ((1.0, z - 2.4), (1.0, z), (9.5, z), (9.5, z - 0.8), (8.0, z - 0.8))]))
                ms.append(Bc(x, o * 9.2, z - EPS, 1.2, 0.6, 1.0))
    for z in (4.0, 12.0):
        ms.append(B(-L / 2 + 2.0, -0.4, z, L / 2 - 2.0, 0.4, z + 0.8))
    ms.append(bar((xs[0], 0, 4.0), (xs[1], 0, 12.8), 0.7))
    ms.append(bar((xs[2], 0, 4.0), (xs[1], 0, 12.8), 0.7))
    for o in (-1, 1):                                                   # loads: pipe on the lower arms
        for k in range(4):
            y = o * (2.0 + k * 1.8)
            ms.append(hcyl_x(-L / 2 + 1.0, L / 2 - 1.0, y, 6.0 + 0.8, 0.8, 6.0 - EPS))
        for k in range(5):                                              # angle iron on the 3rd level
            y = o * (2.0 + k * 1.4)
            ms.append(B(-L / 2 + 0.5, y - 0.6, 15.0 - EPS, L / 2 - 0.5, y + 0.6, 15.3))
            ms.append(B(-L / 2 + 0.5, y - 0.6, 15.0 - EPS, L / 2 - 0.5, y - 0.3, 16.2))
    return U(ms)


# ================================================================== 18. welders and gas carts (detail)
@solid
def welder():
    """An engine-driven welder on its skid: the cabinet with louvred doors, the control panel and output studs,
    the exhaust and muffler, the lifting eye, the fuel cap."""
    L, W, H = 12.0, 6.0, 6.0
    ms = [B(0, 0, 0, L, W, 0.8), B(0.4, 0.4, 0.8 - EPS, L - 0.4, W - 0.4, H)]
    ms.append(B(0.2, 0.2, H - EPS, L - 0.2, W - 0.2, H + 0.4))
    ms.append(louvres_y(2.0, 9.0, 1.6, 4.8, 0.4, -1, 0.5))
    ms.append(louvres_y(2.0, 9.0, 1.6, 4.8, W - 0.4, 1, 0.5))
    ms.append(B(L - 0.4 - EPS, 0.8, 1.4, L, W - 0.8, 5.4))
    for z in (2.0, 2.8):
        ms.append(C(L, 1.6, z, z + 0.3, 0.3, 8).rotate([0, 0, 0]))
    ms.append(Bc(L, 3.0, 3.6, 0.6, 2.4, 1.2))
    ms.append(C(3.0, 3.0, H + 0.4 - EPS, H + 2.4, 0.4, 12))
    ms.append(C(3.0, 3.0, H + 1.0, H + 1.8, 0.7, 12))
    ms.append(D(Bc(6.0, 3.0, H + 0.4 - EPS, 2.0, 0.6, 1.6), CY(1, 5, 6.0, H + 1.2, 0.4, 12)))
    ms.append(C(9.0, 1.6, H + 0.4 - EPS, H + 0.8, 0.6, 16))
    return U(ms)


@solid
def gas_cart():
    """A two-wheel oxy-acetylene cart: the frame with its handle, the two cylinders chained in it with their
    regulators, the hose coiled on the hook, the wheels."""
    ms = [B(-0.4, -0.6, 0, 7.4, 4.6, 0.8)]
    ms.append(gas_cylinder(2.0, 2.0, 0.8 - EPS, 1.3, 14.0))
    ms.append(gas_cylinder(5.0, 2.0, 0.8 - EPS, 1.1, 12.0))
    ms.append(B(0, 3.6, 0.8 - EPS, 7.0, 4.0, 16.0))
    ms.append(B(0, 3.6, 16.0 - EPS, 7.0, 4.6, 16.6))
    for z in (7.0, 11.0):
        ms.append(B(0.0, 3.0, z, 7.0, 3.7, z + 0.5))                         # chain rails
    for x in (0.0, 7.0):
        ms.append(Bc(x + (-0.4 if x == 0 else 0.4), 3.4, 0, 0.8 + EPS, 2.4, 3.2))   # wheels, on edge
    ms.append(Bc(3.5, 4.4, 13.0, 3.0, 0.8, 0.6))
    return U(ms)


@solid
def weld_skid_lot():
    """A cylinder storage cage: the welded frame with its mesh sides, the cylinders standing inside behind the
    chain, the roof."""
    L, W, H = 14.0, 7.0, 12.0
    ms = [B(0, 0, 0, L, W, 0.8)]
    for x in (0.0, L - 0.8):
        for y in (0.0, W - 0.8):
            ms.append(B(x, y, 0.8 - EPS, x + 0.8, y + 0.8, H))
    for x in np.arange(1.6, L - 1.0, 2.0):
        for y in np.arange(1.6, W - 1.0, 2.6):
            ms.append(gas_cylinder(x, y, 0.8 - EPS, 0.9, 9.0))
    for z in np.arange(1.6, H - 0.6, 1.0):
        ms.append(B(0, -0.2, z, L, 0.3, z + 0.3))
    for x in np.arange(1.0, L - 0.6, 1.0):
        ms.append(B(x, -0.2, 0.8 - EPS, x + 0.3, 0.3, H))
    ms.append(M.hull_points([(x, y, H) for x in (-0.4, L + 0.4) for y in (-0.6, W + 0.4)] + [(x, W + 0.4, H + 1.4) for x in (-0.4, L + 0.4)]))
    return U(ms)


# ================================================================== 19. job boxes (detail)
@solid
def job_box(L=10.0, W=5.0, H=5.0, open_=False):
    """A steel job box: the box with its ribbed sides and lifting handles, the lid (open on one, propped on its
    struts, showing tools inside), the hasp, the casters' skids."""
    ms = [B(0, 0, 0, L, W, 0.6), B(0.2, 0.2, 0.6 - EPS, L - 0.2, W - 0.2, H)]
    for x in np.linspace(1.5, L - 1.5, 4):
        ms.append(B(x - 0.25, -0.05, 1.0, x + 0.25, 0.25, H - 0.6))
    for x in (0.0, L):
        ms.append(Bc(x, W / 2, H - 2.0, 0.6 + 2 * EPS, 2.0, 0.5))
    if open_:
        ms[1] = D(ms[1], B(0.8, 0.8, H - 2.0, L - 0.8, W - 0.8, H + 1))
        for x in np.linspace(1.6, L - 1.6, 5):
            ms.append(B(x - 0.35, 1.0, H - 2.0 - EPS, x + 0.35, W - 1.0, H - 0.8))
        ms.append(B(0.2, W - 0.2 - EPS, H - 0.2, L - 0.2, W + 0.2, H + 4.6))    # lid standing open
        ms.append(bar((0.6, W - 0.4, H), (0.6, W - 0.1, H + 3.6), 0.4))
    else:
        ms.append(B(0, 0, H - EPS, L, W, H + 0.6))
        ms.append(Bc(L / 2, 0.05, H - 1.0, 1.2, 0.5, 1.2))
    return U(ms)


@solid
def gang_box():
    return job_box(12.0, 6.0, 6.0, True)


@solid
def tool_box_small():
    return job_box(8.0, 4.0, 4.0, False)


@solid
def tool_box_big():
    return job_box(12.0, 5.0, 5.0, False)


# ================================================================== 20. rigging gear (detail)
@solid
def spreader_bar():
    """A spreader beam on its stands: the beam with its pad eyes and the four shackles, the slings coiled on it."""
    L = 40.0
    ms = [B(0, -3.4, 0, 5.0, 3.4, 1.6), B(L - 5.0, -3.4, 0, L, 3.4, 1.6)]
    ms.append(ibeam_x(0.0, L, 0.0, 1.6 - EPS, 2.2, 2.0, 0.5, 0.5))
    for x in (1.6, L - 1.6, L / 2 - 6.0, L / 2 + 6.0):
        ms.append(D(B(x - 0.9, -0.3, 3.8 - EPS, x + 0.9, 0.3, 5.2), CY(-1, 1, x, 4.5, 0.4, 12)))
        ms.append(D(hcyl_y(-0.9, 0.9, x, 6.2, 1.0, 5.2 - EPS), CY(-1, 1, x, 6.2, 0.5, 12)))
    return U(ms)


@solid
def chain_hoist():
    """A chain hoist lying on its pallet: the hoist body with its gear case, the hook, the hand chain coiled."""
    P = pallet(9.0, 8.0, 1.2)
    ms = [P]
    ms.append(Bc(4.5, 4.0, 1.2 - EPS, 4.0, 4.0, 3.0))
    ms.append(hcyl_y(2.0 - 0.0, 6.0, 4.5, 5.6, 2.2, 1.2 - EPS))
    for k in range(3):                                                  # the hand chain, coiled
        ms.append(C(1.8, 1.8, 1.2 - EPS + k * 0.5, 1.2 + (k + 1) * 0.5, 1.4 - k * 0.2, 20))
    return U(ms)


@solid
def wire_rope_reel():
    """A wire rope reel standing on its flanges: the flanges with lightening holes, the rope wound showing its
    lay, the arbor hole."""
    R, W = 6.0, 6.0
    ms = [C(0, 0, 0, 0.8, R, 48), C(0, 0, W - 0.8, W, R, 48)]
    ms.append(C(0, 0, 0.8 - EPS, W - 0.8 + EPS, R - 1.2, 48))
    for z in np.arange(1.0, W - 0.9, 0.5):
        ms.append(C(0, 0, z, z + 0.3, R - 1.0, 48))
    m = U(ms)
    return D(m, C(0, 0, -1, W + 1, 0.8, 16), *[C(3.2 * math.cos(a), 3.2 * math.sin(a), W - 0.4, W + 1, 0.7, 12)
                                               for a in np.linspace(0, 2 * math.pi, 7)[:-1]])


@solid
def shackle_crate():
    """An open crate of big shackles: each bow up, the pins across."""
    ms = [B(0, 0, 0, 12.0, 8.0, 0.8)]
    for x in (0.0, 11.4):
        ms.append(B(x, 0, 0.8 - EPS, x + 0.6, 8.0, 3.0))
    for y in (0.0, 7.4):
        ms.append(B(0, y, 0.8 - EPS, 12.0, y + 0.6, 3.0))
    for i in range(3):
        for j in range(2):
            x, y = 2.6 + i * 3.4, 2.4 + j * 3.2
            ms.append(D(CY(y - 0.5, y + 0.5, x, 0.8 + 1.4, 1.4, 24).trim_by_plane((0, 0, 1), 0.8 - EPS), CY(y - 1, y + 1, x, 0.8 + 1.4, 0.7, 16)))
            ms.append(Bc(x, y, 0.8 - EPS, 3.6, 1.2, 0.5))
    return U(ms)


_IT = ["heavy equipment", "industrial", "construction"]

ENTRIES = [
    entry("compressor", "L", "Air Compressor Skid Load", 1,
          "Two stationary air compressor packages on a 40 ft flatcar: each skid carries a horizontal receiver on saddles with "
          "its relief valve and gauge, a two-stage compressor with finned cylinders and crossover pipe, the flywheel guard, a "
          "finned motor with its terminal box, a louvred aftercooler cabinet with two fan rings, the discharge line and a "
          "control panel. Plant equipment, not a vehicle.",
          [_p("Compressor-skid", compressor_skid, "Cobalt Blue", 2)],
          "18.99", "HO Scale Air Compressor Skid Pair | Industrial Plant Equipment Flatcar Load | Printed in Color | 1:87",
          ["air compressor", "compressor skid", "plant equipment", "industrial", "factory", "heavy equipment",
           "machinery load", "industry", "ho scale load"],
          _x("HO Scale Industrial Air Compressor Skid Pair Flatcar Load 1:87 Printed", "a 40 ft flatcar",
             "Transition / Modern (1950s-present)", "Blue"), scene=scene_compressor),
    entry("trackframes", "L", "Crawler Track Frames Load", 1,
          "A pair of big crawler undercarriage track frames shipped on blocking on a 60 ft flatcar: the track chain with "
          "grousers round the top run and both ends, the idler hub, the sprocket teeth showing at the drive end, the roller "
          "frame with six track rollers each side, and two carrier rollers. Undercarriage parts, not a machine.",
          [_p("Track-frame", track_frame, "Black", 2), _p("Blocking", track_blocking, "Cocoa Brown", 3)],
          "22.99", "HO Scale Crawler Track Frames Pair | Undercarriage Parts Flatcar Load | Printed | 1:87",
          ["track frames", "undercarriage", "crawler tracks", "heavy equipment", "mining", "construction",
           "machinery load", "parts load", "ho scale load"],
          _x("HO Scale Crawler Track Frames Pair Undercarriage Parts Flatcar Load 1:87", "a 60 ft flatcar",
             "Transition / Modern (1950s-present)", "Black"), scene=scene_trackframes),
    entry("dozerblade", "L", "Dozer Blade and Ripper Load", 1,
          "A big dozer's blade lying on its back on blocking with two ripper shanks beside it, for a 53 ft flatcar: the "
          "curved moldboard with six ribs, the end plates, cutting edge with its bolt row, end bits and top spill guard; the "
          "shanks with their teeth, pins and protectors. Attachments only.",
          [_p("Dozer-blade", dozer_blade, "Sunflower Yellow", 1), _p("Ripper-shank", ripper_shank, "Sunflower Yellow", 2),
           _p("Blocking", blade_blocking, "Cocoa Brown", 3)],
          "21.99", "HO Scale Dozer Blade and Ripper Shanks | Heavy Equipment Parts Flatcar Load | Printed | 1:87",
          ["dozer blade", "ripper shank", "bulldozer parts", "heavy equipment", "construction", "mining",
           "machinery load", "parts load", "ho scale load"],
          _x("HO Scale Dozer Blade and Ripper Shanks Heavy Equipment Flatcar Load 1:87", "a 53 ft flatcar",
             "Transition / Modern (1950s-present)", "Yellow, Brown"), scene=scene_dozerblade),
    entry("boomstick", "L", "Excavator Boom and Stick Load", 1,
          "A mass excavator's boom and stick shipped separately on cribbing on a 60 ft flatcar: the banana-curved box boom "
          "with its foot, cylinder and stick pin bosses, the cylinder bracket and two hydraulic lines along its top; the "
          "tapered stick with its boom, bucket and link bosses and the heel cylinder bracket.",
          [_p("Boom", boom, "Sunflower Yellow", 1), _p("Stick", stick, "Sunflower Yellow", 1), _p("Cribbing", boom_crib, "Cocoa Brown", 4)],
          "21.99", "HO Scale Excavator Boom and Stick | Heavy Equipment Parts Flatcar Load | Printed in Color | 1:87",
          ["excavator boom", "excavator stick", "heavy equipment", "construction", "mining", "machinery load",
           "parts load", "hydraulic", "ho scale load"],
          _x("HO Scale Excavator Boom and Stick Heavy Equipment Parts Flatcar Load 1:87", "a 60 ft flatcar",
             "Modern (1970s-present)", "Yellow, Brown"), scene=scene_boomstick),
    entry("counterweights", "L", "Crane Counterweight Load", 1,
          "Five stacks of crawler crane counterweight slabs on a 50 ft flatcar, three slabs to a stack on dunnage: the cast "
          "slabs with their lifting pockets and number panels, stacking pins and lifting lugs on top. Heavy, low, and "
          "always something different on a flat.",
          [_p("Counterweight-stack", counterweight_stack, "Gray", 5)],
          "17.99", "HO Scale Crane Counterweight Slabs 5 Stacks | Heavy Haul Flatcar Load | Printed | 1:87",
          ["counterweights", "crane parts", "heavy haul", "crawler crane", "construction", "heavy equipment",
           "machinery load", "parts load", "ho scale load"],
          _x("HO Scale Crane Counterweight Slabs 5 Stacks Heavy Haul Flatcar Load 1:87", "a 50 ft flatcar",
             "Transition / Modern (1950s-present)", "Gray"), scene=scene_counterweights),
    entry("craneboom", "L", "Lattice Crane Boom Load", 1,
          "Lattice crawler crane boom sections on an 89 ft flatcar: five 48 ft inserts with four tube chords, lacing on all "
          "four faces and pinned connection lugs at every corner, and the tapered tip section with its four-sheave head. "
          "Boom sections only, on timber blocking.",
          [_p("Boom-section", boom_section, "Sunflower Yellow", 5), _p("Boom-tip", boom_tip, "Sunflower Yellow", 1)],
          "24.99", "HO Scale Lattice Crane Boom Sections | Crawler Crane Boom Flatcar Load | Printed | 1:87",
          ["crane boom", "lattice boom", "crawler crane", "heavy lift", "construction", "heavy equipment",
           "machinery load", "parts load", "ho scale load"],
          _x("HO Scale Lattice Crane Boom Sections and Tip Flatcar Load 1:87 Printed", "an 89 ft flatcar",
             "Transition / Modern (1950s-present)", "Yellow"), scene=scene_craneboom),
    entry("hookblock", "L", "Crane Hook Block Load", 1,
          "A big crane hook block in its shipping cradle and two overhaul balls on theirs, for a 40 ft flatcar: the block's "
          "side plates with three sheave rims showing, the pin bosses and weight panels, trunnion, swivel and hook; the "
          "balls with their swivels and hooks.",
          [_p("Hook-block", hook_block, "Sunflower Yellow", 1), _p("Headache-ball", headache_ball, "Sunflower Yellow", 2)],
          "17.99", "HO Scale Crane Hook Block and Overhaul Balls | Heavy Lift Flatcar Load | Printed | 1:87",
          ["hook block", "crane hook", "overhaul ball", "heavy lift", "crane parts", "construction",
           "heavy equipment", "machinery load", "ho scale load"],
          _x("HO Scale Crane Hook Block and Two Overhaul Balls Flatcar Load 1:87", "a 40 ft flatcar",
             "Transition / Modern (1950s-present)", "Yellow"), scene=scene_hookblock),
    entry("pumpskid", "L", "Pump Skids Load", 1,
          "Six horizontal centrifugal pump sets on their baseplates for a 40 ft flatcar: each with the volute, suction and "
          "discharge flanges, bearing frame, coupling guard and a finned motor with its terminal box, on a baseplate with "
          "its drip rim. Also good as plant detail.",
          [_p("Pump-set", pump_skid, "Cobalt Blue", 6)],
          "17.99", "HO Scale Centrifugal Pump Sets 6 pc | Industrial Pump Skid Flatcar Load | Printed | 1:87",
          ["pump skid", "centrifugal pump", "industrial", "refinery", "chemical plant", "factory", "machinery load",
           "plant equipment", "ho scale load"],
          _x("HO Scale Centrifugal Pump Sets 6 pc Industrial Flatcar Load 1:87 Printed", "a 40 ft flatcar",
             "Transition / Modern (1950s-present)", "Blue"), scene=scene_pumpskid),
    entry("heatex", "L", "Heat Exchanger Load", 1,
          "Two shell-and-tube heat exchangers on their saddles on a 53 ft flatcar: the shell with girth welds and an "
          "expansion bellows, the channel and floating head with bolted flanges, the channel cover, nozzles with flanges, "
          "lifting lugs and the nameplate. Refinery and chemical plant shipments.",
          [_p("Heat-exchanger", heat_exchanger, "Light Gray", 2)],
          "19.99", "HO Scale Heat Exchanger Pair | Refinery Chemical Plant Flatcar Load | Printed | 1:87",
          ["heat exchanger", "refinery", "chemical plant", "pressure vessel", "industrial", "petrochemical",
           "machinery load", "plant equipment", "ho scale load"],
          _x("HO Scale Shell and Tube Heat Exchanger Pair Refinery Flatcar Load 1:87", "a 53 ft flatcar",
             "Transition / Modern (1950s-present)", "Light Gray"), scene=scene_heatex),
    entry("coolingcell", "L", "Cooling Tower Cell Load", 1,
          "Two factory-assembled cooling tower cells on a 50 ft flatcar: the panelled casing, inlet louvres on two sides, "
          "the access door, the fan cylinder with its guard and motor hub, the deck handrail and ladder, and the basin "
          "outlet. Also stands on its own as plant scenery.",
          [_p("Cooling-cell", cooling_cell, "Light Gray", 2)],
          "21.99", "HO Scale Cooling Tower Cells Pair | Packaged Cooling Tower Flatcar Load or Scenery | 1:87",
          ["cooling tower", "hvac", "power plant", "industrial", "factory", "refinery", "machinery load",
           "plant equipment", "ho scale load"],
          _x("HO Scale Packaged Cooling Tower Cells Pair Flatcar Load or Scenery 1:87", "a 50 ft flatcar",
             "Modern (1960s-present)", "Light Gray"), scene=scene_coolingcell),
    entry("proctank", "L", "Process Column Section Load", 1,
          "Two process column sections on their saddles on an 89 ft flatcar: each shell with girth welds and end flange "
          "rings, two manways with davits, four nozzles with flanges and rows of platform clips along the top. Classic "
          "refinery heavy-haul.",
          [_p("Column-section", column_section, "Light Gray", 2)],
          "21.99", "HO Scale Process Column Sections Pair | Refinery Tower Heavy Haul Flatcar Load | 1:87",
          ["process column", "refinery tower", "pressure vessel", "heavy haul", "refinery", "chemical plant",
           "petrochemical", "machinery load", "ho scale load"],
          _x("HO Scale Refinery Process Column Sections Pair Heavy Haul Flatcar Load 1:87", "an 89 ft flatcar",
             "Transition / Modern (1950s-present)", "Light Gray"), scene=scene_proctank),
    entry("fueltanks", "L", "Skid Fuel Tanks Load", 1,
          "Three double-wall skid fuel tanks for a 40 ft flatcar: rolled corners and stiffeners, spill box and fill, the vent "
          "with its cap, gauge and leak monitor, the dispenser with its hose and nozzle, forklift pockets and lifting lugs. "
          "Also a jobsite or farm detail on their own.",
          [_p("Fuel-tank", fuel_tank, "Red", 3)],
          "16.99", "HO Scale Skid Fuel Tanks 3 pc | Double Wall Tanks with Dispensers | Flatcar Load | 1:87",
          ["fuel tank", "skid tank", "diesel tank", "jobsite", "farm", "construction", "industrial",
           "machinery load", "ho scale load"],
          _x("HO Scale Double Wall Skid Fuel Tanks 3 pc with Dispensers Flatcar Load 1:87", "a 40 ft flatcar",
             "Modern (1970s-present)", "Red"), scene=scene_fueltanks),
    entry("batchsilo", "S", "Cement Silo and Weigh Hopper", 1,
          "A cement silo over a batch plant weigh hopper: the tall silo with its 45 degree cone and girth bands, the roof "
          "dust collector and rail, the caged ladder, the fill pipe down the side, four legs with X bracing, the screw "
          "conveyor to the weigh hopper. About 60 mm tall.",
          [_p("Batch-silo", batch_silo, "Light Gray", 1)],
          "21.99", "HO Scale Cement Silo and Weigh Hopper | Concrete Batch Plant Scenery | Printed | 1:87",
          ["cement silo", "batch plant", "concrete plant", "industrial", "construction", "silo", "ho scenery",
           "industry", "rail served"],
          _x("HO Scale Cement Silo and Weigh Hopper Concrete Batch Plant Scenery 1:87", "scenery (about 60 mm tall)",
             "Transition / Modern (1950s-present)", "Light Gray")),
    entry("baghouse", "S", "Baghouse Dust Collector", 1,
          "A pulse-jet baghouse: the housing with its stiffener grid, roof doors and handrail, three 45 degree hoppers over "
          "rotary airlocks, the leg frame, the inlet duct, the fan and its stack, the ladder to the roof. For any plant, "
          "mill or foundry.",
          [_p("Baghouse", baghouse, "Light Gray", 1)],
          "21.99", "HO Scale Baghouse Dust Collector | Industrial Plant Scenery with Fan and Stack | 1:87",
          ["baghouse", "dust collector", "industrial", "factory", "foundry", "cement plant", "ho scenery",
           "industry", "plant detail"],
          _x("HO Scale Baghouse Dust Collector with Fan and Stack Industrial Scenery 1:87", "scenery (about 45 mm tall)",
             "Modern (1960s-present)", "Light Gray")),
    entry("piperack", "S", "Pipe Rack Module", 1,
          "A pipe rack module: three steel bents with knee braces on concrete piers, two tiers, six pipes on the lower "
          "tier (one insulated, with its bands), a steam line with an expansion loop over the top and two cable trays. "
          "Line several up across a refinery.",
          [_p("Pipe-rack", pipe_rack, "Light Gray", 1)],
          "18.99", "HO Scale Pipe Rack Module | Refinery Chemical Plant Piping Scenery | Printed | 1:87",
          ["pipe rack", "refinery", "chemical plant", "piping", "industrial", "petrochemical", "ho scenery",
           "industry", "plant detail"],
          _x("HO Scale Pipe Rack Module Refinery Chemical Plant Piping Scenery 1:87", "scenery (about 70 mm long)",
             "Transition / Modern (1950s-present)", "Light Gray")),
    entry("skidoffice", "S", "Skid Site Office", 1,
          "A skid-mounted site office: the steel box on its runners with tow ends, ribbed siding, two barred windows, the "
          "door with its landing and rail, the end-wall AC unit, the roof vent and meter base. For a jobsite, yard or "
          "pipeline camp.",
          [_p("Skid-office", skid_office, "White", 1)],
          "16.99", "HO Scale Skid Site Office | Jobsite Yard Office Building Scenery | Printed | 1:87",
          ["site office", "jobsite", "skid building", "construction", "yard office", "industrial", "ho scenery",
           "pipeline camp", "oilfield"],
          _x("HO Scale Skid Mounted Site Office Jobsite Yard Building Scenery 1:87", "scenery (about 45 mm long)",
             "Modern (1970s-present)", "White")),
    entry("cantrack", "S", "Cantilever Steel Rack", 1,
          "A double-sided cantilever rack for a steel or pipe yard: three columns on their bases with bracing, four levels "
          "of arms each side with their lips, loaded with pipe on the lower arms and angle iron on the third. A steel "
          "service center or lumber yard detail.",
          [_p("Cantilever-rack", cantilever_rack, "Pumpkin Orange", 1)],
          "17.99", "HO Scale Cantilever Steel Rack with Pipe and Angle Iron | Steel Yard Scenery | 1:87",
          ["cantilever rack", "steel yard", "pipe yard", "steel service", "industrial", "warehouse", "ho scenery",
           "industry", "lumber yard"],
          _x("HO Scale Cantilever Steel Rack Loaded Pipe Angle Iron Yard Scenery 1:87", "scenery (about 55 mm long)",
             "Transition / Modern (1950s-present)", "Orange")),
    entry("welders", "D", "Welders and Gas Carts", 2,
          "Welding details: two engine-driven welders on skids with louvred doors, panel, studs, exhaust and lifting eye; "
          "two oxy-acetylene carts with cylinders, rails and wheels; and a cylinder storage cage with six cylinders behind "
          "its mesh. For a shop, a pipeline job or a rail yard.",
          [_p("Welder", welder, "Red", 2), _p("Gas-cart", gas_cart, "Mistletoe Green", 2), _p("Cylinder-cage", weld_skid_lot, "Iron Gray Metallic", 1)],
          "12.99", "HO Scale Welders, Gas Carts and Cylinder Cage 5 pc | Shop Jobsite Details | 1:87",
          ["welder", "gas cart", "welding", "jobsite", "machine shop", "pipeline", "ho details", "industrial",
           "construction"],
          _x("HO Scale Welders Gas Carts and Cylinder Cage 5 pc Jobsite Details 1:87", "detail parts",
             "Transition / Modern (1950s-present)", "Red, Green, Gray")),
    entry("jobboxes", "D", "Job Boxes and Gang Boxes", 2,
          "Six steel job boxes: two open gang boxes with tools standing in them and the lid propped, two big and two small "
          "closed boxes with ribbed sides, handles and hasps. Every jobsite and engine house has them.",
          [_p("Gang-box-open", gang_box, "Sunflower Yellow", 2), _p("Job-box-big", tool_box_big, "Sunflower Yellow", 2),
           _p("Job-box-small", tool_box_small, "Mistletoe Green", 2)],
          "11.99", "HO Scale Job Boxes and Gang Boxes 6 pc | Jobsite Shop Details | Printed | 1:87",
          ["job box", "gang box", "tool box", "jobsite", "construction", "machine shop", "ho details",
           "industrial", "engine house"],
          _x("HO Scale Job Boxes and Gang Boxes 6 pc Jobsite Shop Details 1:87 Printed", "detail parts",
             "Modern (1960s-present)", "Yellow, Green")),
    entry("rigging", "D", "Rigging Gear Pack", 2,
          "Heavy rigging gear: a spreader beam on its stands with pad eyes and four shackles, a chain hoist on its pallet, "
          "two wire rope reels with their lay showing, and an open crate of six big shackles. For a crane job, a heavy "
          "haul or a plant yard.",
          [_p("Spreader-beam", spreader_bar, "Sunflower Yellow", 1), _p("Chain-hoist", chain_hoist, "Red", 1),
           _p("Wire-rope-reel", wire_rope_reel, "Caramel", 2), _p("Shackle-crate", shackle_crate, "Caramel", 1)],
          "13.99", "HO Scale Rigging Gear Pack | Spreader Beam, Chain Hoist, Rope Reels, Shackles | 1:87",
          ["rigging", "spreader beam", "shackles", "wire rope", "crane job", "heavy lift", "ho details",
           "industrial", "construction"],
          _x("HO Scale Rigging Gear Spreader Beam Chain Hoist Rope Reels Shackles 1:87", "detail parts",
             "Transition / Modern (1950s-present)", "Yellow, Red, Tan")),
]
