"""Fine-detail series: industrial manufacturing. Machine tools and plant shipped as loads (press crowns and beds,
machining centers, lathes, molding machines, press uprights, ovens, castings, wire drawing, extrusion, air
handlers), plant scenery (pellet silos, loading dock, jib cranes, paint booth) and shop detail packs. For the
0.2 mm nozzle."""
import math

import numpy as np
from manifold3d import Manifold as M

from .kit import (bolt_faces_x, B, Bc, C, CX, CY, D, EPS, U, bar, bolts_line, bolts_ring, crate, door_x, door_y, ext_x, ext_y, ext_z,
                  flange_z, ft, gas_cylinder, girth_x, handrail, hcyl_x, hcyl_y, ibeam_x, ibeam_y, ladder, louvres_x,
                  louvres_y, nameplate_y, pallet, rollup_y, skid, stairs, tank_z, timber, timber_y)
from .base import _p, car, entry, piece as solid, put


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


def _ribs_y(x0, x1, y, z0, z1, n, out, w=0.5, t=0.4):
    """Cast ribs standing proud of a wall at y, n of them between x0 and x1."""
    return U([B(x - w / 2, y - out * EPS, z0, x + w / 2, y + out * t, z1) for x in np.linspace(x0, x1, n)])


@solid
def blocking_y(W=30.0, s=2.0, h=1.6):
    return timber_y(-W / 2, W / 2, 0, 0, s, h)


# ================================================================== 1. press crown and bed
@solid
def press_crown():
    """A hydraulic press crown, a heavy ribbed casting lying on its back: the box with its cast ribs, the four tie
    rod bosses with nuts, the main cylinder flange with its bolt circle, the lifting trunnions, the prefill valve
    and the manifold block."""
    L, W, H = 40.0, 22.0, 10.0
    ms = [B(0, -W / 2, 0, L, W / 2, H)]
    for y, o in ((-W / 2, -1), (W / 2, 1)):
        ms.append(_ribs_y(3.0, L - 3.0, y, 0.6, H - 0.6, 7, o))
    for x in (3.0, L - 3.0):
        for y in (-W / 2 + 3.0, W / 2 - 3.0):
            ms.append(C(x, y, H - EPS, H + 1.2, 2.4, 32))
            ms.append(C(x, y, H + 1.2 - EPS, H + 2.4, 1.6, 6))
    ms.append(C(L / 2, 0, H - EPS, H + 0.8, 7.0, 64))
    ms.append(bolts_ring(L / 2, 0, H + 0.8, 6.2, 16, 0.4, 0.3))
    ms.append(C(L / 2, 0, H + 0.8 - EPS, H + 3.0, 2.6, 32))
    ms.append(Bc(L / 2 + 5.0, 4.0, H + 0.8 - EPS, 3.0, 3.0, 2.0))
    for x in (L / 2 - 8.0, L / 2 + 8.0):
        ms.append(hcyl_y(-W / 2 - 1.6, -W / 2 + EPS, x, H / 2, 1.6, 0.0))
        ms.append(hcyl_y(W / 2 - EPS, W / 2 + 1.6, x, H / 2, 1.6, 0.0))
    return U(ms)


@solid
def press_bed():
    """The press bed lying as it sits: the bolster with its T-slots, the cast base with ribs, the four column
    pads, the die cushion pocket."""
    L, W, H = 40.0, 22.0, 6.0
    ms = [B(0, -W / 2, 0, L, W / 2, H)]
    for y, o in ((-W / 2, -1), (W / 2, 1)):
        ms.append(_ribs_y(3.0, L - 3.0, y, 0.4, H - 0.4, 7, o))
    bol = B(5.0, -W / 2 + 3.0, H - EPS, L - 5.0, W / 2 - 3.0, H + 2.0)
    for y in np.linspace(-W / 2 + 5.0, W / 2 - 5.0, 4):
        bol = D(bol, B(4.0, y - 0.4, H + 1.0, L - 4.0, y + 0.4, H + 3.0))
    ms.append(bol)
    for x in (2.6, L - 2.6):
        for y in (-W / 2 + 2.6, W / 2 - 2.6):
            ms.append(C(x, y, H - EPS, H + 1.0, 2.0, 24))
    return U(ms)


@solid
def tie_rod_bundle():
    """Four press tie rods in a cradle: the rods with their threaded ends, the cradle's two saddles."""
    L = 46.0
    ms = [B(4.0, -5.0, 0, 8.0, 5.0, 1.0), B(L - 8.0, -5.0, 0, L - 4.0, 5.0, 1.0)]
    for x in (4.0, L - 8.0):
        ms.append(D(B(x, -5.0, 1.0 - EPS, x + 4.0, 5.0, 3.0), *[CX(x - 1, x + 5, y, 3.0, 1.6, 24) for y in (-3.3, 0.0, 3.3)]))
    for y in (-3.3, 0.0, 3.3):
        ms.append(hcyl_x(0.0, L, y, 3.0, 1.5, 1.0 - EPS))
        for x0, x1 in ((0.0, 3.0), (L - 3.0, L)):
            for x in np.arange(x0 + 0.2, x1, 0.5):
                ms.append(girth_x(x, y, 3.0, 1.5, 0.2, 0.1, 1.0 - EPS))
    return U(ms)


def scene_hydpress():
    s, zd, L = car(53.0)
    for x in (25.0, 45.0, 75.0, 95.0):
        put(s, blocking_y(), "Cocoa Brown", None, x, 0, zd)
    put(s, press_crown(), "Marine Blue", None, 35.0, 0, zd + 1.6)
    put(s, press_bed(), "Marine Blue", None, 85.0, 0, zd + 1.6)
    put(s, tie_rod_bundle(), "Silver", None, 150.0, 0, zd)
    return s


# ================================================================== 2. machining center
@solid
def machining_center():
    """A vertical machining center on its shipping skid, its doors shut: the enclosure with the sloped front,
    two sliding doors with windows, the swing-arm control pendant, the tool changer drum housing on the side,
    the spindle head's cover above the roof, the chip conveyor out the back, the coolant tank, the beacon."""
    L, W, H = 30.0, 18.0, 18.0
    ms = [skid(L + 4.0, W + 2.0, 1.2, -2.0)]
    z0 = 0.4                                                           # the machine sits down on the skid's deck
    ms.append(B(0, -W / 2, z0 - EPS, L, W / 2, z0 + H))
    ms.append(M.hull_points([(x, y, z) for x in (0, L) for (y, z) in ((-W / 2, z0 + 4.0), (-W / 2 - 1.5, z0 + 4.0), (-W / 2, z0 + 5.5))]))
    for x0, x1 in ((3.0, 14.6), (15.4, 27.0)):                        # doors with windows
        ms.append(D(B(x0, -W / 2 - 0.4, z0 + 5.5, x1, -W / 2 + EPS, z0 + H - 2.0),
                    B(x0 + 1.4, -W / 2 - 1, z0 + 8.0, x1 - 1.4, -W / 2 - 0.15, z0 + H - 4.0)))
        xh = x1 - 0.7 if x0 < 10 else x0 + 0.7                          # handles on the doors' meeting stiles
        ms.append(B(xh - 0.3, -W / 2 - 0.9, z0 + 9.0, xh + 0.3, -W / 2 - 0.3, z0 + 12.0))
    ms.append(Bc(L + 1.2, -2.0, z0 + 2.0, 2.4 + EPS, 10.0, 12.0))      # tool changer housing
    ms.append(M.hull_points([(x, y, z) for x in (L, L + 2.4) for y in (-7.0, 3.0) for z in (z0 + 2.0,)] + [(L, y, z0 + 0.2) for y in (-7.0, 3.0)]))
    ms.append(Bc(L / 2, 2.0, z0 + H - EPS, 8.0, 8.0, 5.0))             # spindle head cover
    ms.append(M.hull_points([(x, y, z) for y in (-W / 2 + 0.4, -W / 2 + 3.0) for (x, z) in       # control pendant on the end wall
                             ((EPS, z0 + 3.0), (EPS, z0 + 11.0), (-2.2, z0 + 11.0), (-2.2, z0 + 5.2))]))
    ms.append(B(4.0, W / 2 - EPS, z0, 10.0, W / 2 + 3.0, z0 + 4.0))     # coolant tank and chip conveyor
    ms.append(M.hull_points([(x, y, z) for x in (12.0, 16.0) for (y, z) in ((W / 2, z0), (W / 2 + 5.0, z0), (W / 2 + 5.0, z0 + 7.0), (W / 2, z0 + 3.0))]))
    ms.append(C(L - 2.0, W / 2 - 2.0, z0 + H - EPS, z0 + H + 2.4, 0.6, 16))
    for k, c in enumerate((0.0, 0.8, 1.6)):
        ms.append(C(L - 2.0, W / 2 - 2.0, z0 + H + 2.4 + c - EPS, z0 + H + 3.2 + c, 0.75, 16))
    return U(ms)


def scene_cncmill():
    s, zd, L = car(50.0)
    put(s, machining_center(), "Light Gray", None, 50.0, 0, zd)
    put(s, machining_center(), "Light Gray", None, 125.0, 0, zd, rz=180)
    return s


# ================================================================== 3. big engine lathe
@solid
def lathe():
    """A big engine lathe on its skid: the bed with its ways and the lead screw and feed rod along the front, the
    headstock with its gear cover and the chuck with its jaws, the carriage with the apron and handwheels, the
    tool post, the tailstock and its quill handwheel, the chip pan."""
    L = 60.0
    ms = [skid(L, 14.0, 1.0)]
    z0 = 0.4
    ms.append(B(1.0, -6.0, z0 - EPS, L - 1.0, 6.0, z0 + 1.2))            # chip pan
    ms.append(D(B(1.0, -6.0, z0 + 1.2 - EPS, L - 1.0, 6.0, z0 + 2.0), B(1.6, -5.4, z0 + 1.4, L - 1.6, 5.4, z0 + 3)))
    for x in (6.0, L - 8.0):                                            # pedestals
        ms.append(Bc(x, 0, z0 + 1.2 - EPS, 7.0, 7.0, 6.0 + 2 * EPS))
    zb = z0 + 7.2
    ms.append(B(4.0, -3.6, zb - EPS, L - 2.0, 3.6, zb + 3.0))           # bed
    for y in (-2.6, 2.6):
        ms.append(ext_x([(y - 0.7, zb + 3.0 - EPS), (y + 0.7, zb + 3.0 - EPS), (y, zb + 3.7)], 4.0, L - 2.0))
    for z in (zb + 0.6, zb + 1.6):                                      # lead screw and feed rod
        ms.append(hcyl_x(10.0, L - 3.0, -3.9, z, 0.3, None))
    ms.append(B(4.0, -4.4, zb - EPS, 13.0, 4.4, zb + 10.0))             # headstock
    ms.append(B(4.0, 4.4 - EPS, zb + 2.0, 13.0, 5.4, zb + 9.0))
    ms.append(hcyl_x(13.0 - EPS, 15.0, 0, zb + 6.0, 4.6, zb + 3.0))      # chuck
    for a in (90, 210, 330):
        r = math.radians(a)
        ms.append(Bc(15.4, 2.6 * math.cos(r), zb + 6.0 + 2.6 * math.sin(r) - 0.6, 0.8 + EPS, 1.2, 1.2).translate([0, 0, 0]))
    ms.append(Bc(16.0 - 0.6, 0, zb + 3.0 - EPS, 1.2, 4.0, 2.0))
    ms.append(Bc(30.0, 0, zb + 3.7 - EPS, 6.0, 9.0, 1.4))               # carriage and cross slide
    ms.append(M.hull_points([(x, y, z) for x in (27.0, 33.0) for (y, z) in ((-3.4, zb + 0.2), (-3.4, zb + 4.6), (-5.2, zb + 4.6), (-5.2, zb + 2.0))]))   # apron
    ms.append(M.batch_hull([CY(-6.0, -5.2 + EPS, 28.5, zb + 3.6, 1.0, 32), Bc(28.5, -4.9, zb + 2.6, 0.6, 0.6, 0.2)]))   # handwheel
    ms.append(Bc(30.0, 0, zb + 5.1 - EPS, 3.0, 3.0, 2.4))               # tool post
    ms.append(Bc(L - 8.0, 0, zb + 3.7 - EPS, 6.0, 6.0, 5.0))           # tailstock
    ms.append(hcyl_x(L - 14.0, L - 11.0 + EPS, 0, zb + 6.0, 1.0, zb + 3.7))
    ms.append(hcyl_x(L - 5.0 - EPS, L - 3.6, 0, zb + 6.0, 1.6, zb + 3.7))
    return U(ms)


def scene_lathe():
    s, zd, L = car(50.0)
    put(s, lathe(), "Mistletoe Green", None, L / 2, 0, zd)
    return s


# ================================================================== 4. injection molding machine
@solid
def molding_machine():
    """A horizontal injection molding machine on its frame: the clamp end's two platens on four tie bars with the
    toggle and its cylinder, the safety gate, the injection unit with the barrel's heater bands, the hopper, the
    hydraulic tank in the frame and the control cabinet."""
    L, W = 70.0, 14.0
    ms = [B(0, -W / 2, 0, L, W / 2, 1.0)]
    ms.append(B(0.5, -W / 2 + 0.5, 1.0 - EPS, L - 0.5, W / 2 - 0.5, 8.0))   # frame and tank
    for x in np.linspace(3.0, L - 3.0, 10):
        ms.append(B(x - 0.4, -W / 2 + 0.2, 1.0, x + 0.4, -W / 2 + 0.6, 7.6))
    zt = 8.0
    for x in (2.0, 18.0, 30.0):                                       # platens
        ms.append(Bc(x, 0, zt - EPS, 3.0, 12.0, 12.0))
    for y in (-4.2, 4.2):
        for z in (zt + 2.0, zt + 10.0):
            ms.append(hcyl_x(2.0, 30.0, y, z, 0.7))
    for z in (zt + 4.0, zt + 8.0):                                      # toggle links, bridging the platens
        for y in (-1.6, 1.6):
            ms.append(B(3.4, y - 0.6, z, 16.6, y + 0.6, z + 1.2))
    ms.append(Bc(10.0, 0, zt - EPS, 3.0, 5.0, 9.4))                     # the crosshead
    ms.append(D(B(19.5, -W / 2, zt - EPS, 28.5, -W / 2 + 0.6, zt + 13.0), B(20.5, -W / 2 - 1, zt + 2.0, 27.5, -W / 2 + 1, zt + 11.0)))
    for x in np.arange(21.0, 27.5, 1.0):
        ms.append(B(x, -W / 2, zt + 2.0 - EPS, x + 0.3, -W / 2 + 0.6, zt + 11.0 + EPS))
    ms.append(Bc(45.0, 0, zt - EPS, 4.0, 6.0, 4.0))                    # injection unit carriage
    ms.append(hcyl_x(31.5 - EPS, 46.0, 0, zt + 6.0, 1.6, zt + 4.0 - EPS))
    for x in np.arange(33.0, 44.0, 1.8):
        ms.append(girth_x(x, 0, zt + 6.0, 1.6, 1.0, 0.35, zt + 4.0 - EPS))
    ms.append(Bc(52.0, 0, zt - EPS, 12.0, 8.0, 9.0))                   # injection cylinder housing
    ms.append(C(40.0, 0, zt + 7.4, zt + 9.0, 0.8, 16))                  # hopper
    ms.append(C(40.0, 0, zt + 9.0 - EPS, zt + 13.0, 0.8, 32, 3.2))
    ms.append(C(40.0, 0, zt + 13.0 - EPS, zt + 13.5, 3.2, 32))
    ms.append(Bc(64.0, -2.0, zt - EPS, 8.0, 8.0, 12.0))               # cabinet
    ms.append(nameplate_y(64.0, -6.0, zt + 7.0, 4.0, 3.0, -1))
    return U(ms)


def scene_injmold():
    s, zd, L = car(60.0)
    put(s, molding_machine(), "Cobalt Blue", None, L / 2, 0, zd)
    return s


# ================================================================== 5. straight-side press uprights
@solid
def press_upright():
    """A straight-side press upright lying flat: the tall box casting with its window, the gibs, the cast ribs on
    its face and the tie rod bores, lifting holes at the top."""
    L, W, T = 56.0, 18.0, 5.0
    m = B(0, -W / 2, 0, L, W / 2, T)
    m = D(m, B(14.0, -4.0, -1, 42.0, 4.0, T + 1))
    ms = [m]
    for x in np.linspace(3.0, L - 3.0, 9):
        if 13.0 < x < 43.0:
            for y0, y1 in ((-W / 2 + 0.8, -4.6), (4.6, W / 2 - 0.8)):
                ms.append(B(x - 0.4, y0, T - EPS, x + 0.4, y1, T + 1.2))
        else:
            ms.append(B(x - 0.4, -W / 2 + 0.8, T - EPS, x + 0.4, W / 2 - 0.8, T + 1.2))
    for y in (-W / 2 + 0.8, W / 2 - 1.6):
        ms.append(B(1.0, y, T - EPS, L - 1.0, y + 0.8, T + 1.2))
    for x in (14.0, 42.0 - 1.0):
        ms.append(B(x, -4.0, 0, x + 1.0, 4.0, T + 0.8))
    m = U(ms)
    return D(m, *[C(x, y, 1.0, T + 2, 1.4, 24) for x in (4.0, L - 4.0) for y in (-W / 2 + 3.0, W / 2 - 3.0)],
             CY(-W, W, 2.0, T / 2, 1.0, 16))


def scene_stamppress():
    s, zd, L = car(60.0)
    for x in (20.0, 60.0, 100.0, 140.0, 180.0):
        put(s, blocking_y(28.0), "Cocoa Brown", None, x, 0, zd)
    put(s, press_upright(), "Red", None, 60.0, 0, zd + 1.6)
    put(s, press_upright(), "Red", None, 150.0, 0, zd + 1.6)
    return s


# ================================================================== 6. industrial oven module
@solid
def oven_module():
    """A conveyor oven module: the insulated panel box with its standing seams, the burner box with its gas
    train, the exhaust stacks, the conveyor openings at both ends with their curtains, the access doors and the
    control panel."""
    L, W, H = 44.0, 14.0, 14.0
    ms = [skid(L, W, 1.0)]
    ms.append(B(0, -W / 2, 0.4 - EPS, L, W / 2, H))
    for x in np.linspace(1.5, L - 1.5, 12):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(x - 0.25, y - o * EPS, 1.4, x + 0.25, y + o * 0.35, H - 0.4) if o > 0 else B(x - 0.25, y + o * 0.35, 1.4, x + 0.25, y + EPS, H - 0.4))
        ms.append(B(x - 0.25, -W / 2, H - EPS, x + 0.25, W / 2, H + 0.35))
    for x, o in ((0.0, -1), (L, 1)):
        ms.append(D(B(x - (o < 0) * 0.6, -4.0, 4.0, x + (o > 0) * 0.6, 4.0, 8.0), B(x - 2, -3.4, 4.4, x + 2, 3.4, 7.4)))
        for y in np.arange(-3.2, 3.3, 0.9):
            ms.append(B(x - (o < 0) * 0.4, y, 4.4, x + (o > 0) * 0.4, y + 0.6, 7.4 + EPS))
    ms.append(Bc(12.0, -W / 2 - 2.0, 4.0, 6.0, 4.0 + 2 * EPS, 6.0))     # burner box
    ms.append(M.hull_points([(x, y, z) for x in (9.0, 15.0) for (y, z) in ((-W / 2, 4.0), (-W / 2 - 4.0, 4.0), (-W / 2, 0.5))]))
    ms.append(C(19.5, -W / 2 - 2.0, 0.0, 7.5, 0.5, 16))                  # the gas train: riser and header
    ms.append(Bc(19.5, -W / 2 - 2.0, 0.0, 2.0, 2.0, 0.6))
    ms.append(hcyl_x(15.0 - EPS, 20.0, -W / 2 - 2.0, 7.0, 0.5))
    ms.append(Bc(17.4, -W / 2 - 2.0, 6.55, 1.2, 1.2, 1.4))
    for x in (8.0, 30.0):                                              # stacks
        ms.append(C(x, 2.0, H - EPS, H + 9.0, 1.2, 24))
        ms.append(C(x, 2.0, H + 9.0 - EPS, H + 10.0, 2.0, 24, 1.0))
    for x in (26.0, 34.0):
        ms.append(door_y(x - 2.5, x + 2.5, 2.0, 11.0, -W / 2, -1))
    ms.append(Bc(40.0, -W / 2 - 0.8, 5.0, 4.0, 1.6 + EPS, 6.0))
    return U(ms)


def scene_ovenload():
    s, zd, L = car(53.0)
    put(s, oven_module(), "Silver", None, 50.0, 0, zd)
    put(s, oven_module(), "Silver", None, 135.0, 0, zd, rz=180)
    return s


# ================================================================== 7. machine tool castings
@solid
def base_casting():
    """A machine base casting on its pallet: the long box with cast pockets on top, coring holes in the sides,
    the way pads machined bright, the cast ribs."""
    L, W, H = 30.0, 12.0, 6.0
    ms = [pallet(L + 2.0, W + 2.0, 1.4).translate([-1.0, -W / 2 - 1.0, 0])]
    body = B(0, -W / 2, 1.4 - EPS, L, W / 2, 1.4 + H)
    for x in np.linspace(3.0, L - 3.0, 5):
        body = D(body, Bc(x, 0, 1.4 + H - 2.4, 4.0, 7.0, 3.0))
    for x in np.linspace(5.0, L - 5.0, 4):
        body = D(body, CY(-W, W, x, 1.4 + H / 2, 1.0, 16))
    ms.append(body)
    for y in (-W / 2 + 0.4, W / 2 - 2.4):
        ms.append(B(0.4, y, 1.4 + H - EPS, L - 0.4, y + 2.0, 1.4 + H + 0.5))
    return U(ms)


@solid
def column_casting():
    """A machine column casting lying on its back on a pallet: the tapered box with its ribs, the ways along the
    face, the head mount pad."""
    L, W = 26.0, 10.0
    ms = [pallet(L + 2.0, W + 2.0, 1.4).translate([-1.0, -W / 2 - 1.0, 0])]
    ms.append(ext_x([(-W / 2, 1.4 - EPS), (W / 2, 1.4 - EPS), (W / 2 - 1.0, 7.4), (-W / 2 + 1.0, 7.4)], 0.0, L))
    for x in np.linspace(2.0, L - 2.0, 6):
        ms.append(ext_x([(-W / 2 - 0.4, 1.4 - EPS), (W / 2 + 0.4, 1.4 - EPS), (W / 2 - 0.6, 7.4), (-W / 2 + 0.6, 7.4)], x - 0.4, x + 0.4))
    for y in (-3.0, 3.0):
        ms.append(B(0.4, y - 0.8, 7.4 - EPS, L - 0.4, y + 0.8, 8.0))
    ms.append(B(L - 6.0, -3.0, 8.0 - EPS, L - 0.6, 3.0, 8.6))
    return U(ms)


def scene_castings():
    s, zd, L = car(50.0)
    put(s, base_casting(), "Gray", None, 30.0, -7.5, zd)
    put(s, base_casting(), "Gray", None, 30.0, 7.5, zd)
    put(s, column_casting(), "Gray", None, 75.0, -7.5, zd)
    put(s, column_casting(), "Gray", None, 75.0, 7.5, zd)
    put(s, base_casting(), "Gray", None, 120.0, -7.5, zd)
    put(s, column_casting(), "Gray", None, 120.0, 7.5, zd)
    return s


# ================================================================== 8. wire drawing machine
@solid
def wire_drawing():
    """A multi-block wire drawing machine on its base: six capstans on their gear cases in a line, the die boxes
    between them, the guards, the pay-off stand and the take-up spooler with a full spool."""
    L, W = 54.0, 12.0
    ms = [B(0, -W / 2, 0, L, W / 2, 1.0)]
    ms.append(B(0.5, -W / 2 + 0.5, 1.0 - EPS, 40.0, W / 2 - 0.5, 6.0))
    for k in range(6):
        x = 4.0 + k * 6.2
        ms.append(C(x, 0, 6.0 - EPS, 9.0, 2.6, 40))                      # capstan
        ms.append(C(x, 0, 9.0 - EPS, 9.4, 2.9, 40))
        ms.append(C(x, 0, 9.4 - EPS, 10.0, 1.0, 16))
        ms.append(Bc(x + 3.1, -2.0, 6.0 - EPS, 1.6, 1.6, 2.4))           # die box
        ms.append(bar((x - 0.4, -2.6, 7.4), (x + 6.6, -2.6, 7.4), 0.25))   # the wire
    ms.append(D(B(0.5, W / 2 - 1.2, 6.0 - EPS, 40.0, W / 2 - 0.5, 10.5), *[B(x, W / 2 - 2, 7.0, x + 4.0, W / 2, 9.6) for x in np.arange(2.0, 38.0, 6.2)]))
    ms.append(Bc(46.0, 0, 1.0 - EPS, 10.0, 10.0, 2.0))                  # spooler
    ms.append(C(46.0, 0, 3.0 - EPS, 11.0 + EPS, 3.4, 48))                  # the spool's barrel
    ms.append(C(46.0, 0, 11.0 - EPS, 11.6, 4.4, 48))
    ms.append(C(46.0, 0, 3.0 - EPS, 4.0, 4.4, 48))
    for z in np.arange(4.4, 10.8, 0.6):
        ms.append(C(46.0, 0, z, z + 0.3, 4.15, 48))
    return U(ms)


def scene_wiredraw():
    s, zd, L = car(50.0)
    put(s, wire_drawing(), "Light Gray", None, 50.0, 0, zd)
    put(s, wire_drawing(), "Light Gray", None, 125.0, 0, zd, rz=180)
    return s


# ================================================================== 9. extrusion press parts
@solid
def extrusion_container():
    """An extrusion press container lying on saddles: the thick round housing with its heater ports, the liner's
    face, the mounting keys and the lifting trunnions."""
    L, R = 24.0, 7.0
    zc = R + 1.6
    ms = [hcyl_x(0.0, L, 0, zc, R, 0.0)]
    ms.append(D(hcyl_x(L - EPS, L + 0.6, 0, zc, R - 1.2), CX(L - 1, L + 1, 0, zc, 2.4, 32)))
    ms[0] = D(ms[0], CX(-1, L + 2, 0, zc, 2.4, 32))
    for x in (4.0, L - 4.0):
        ms.append(girth_x(x, 0, zc, R, 1.2, 0.5, 0.0))
    for x in np.linspace(7.0, L - 7.0, 4):
        ms.append(C(x, 0, zc + R - 0.6, zc + R + 0.9, 0.6, 12))
    for x in (6.0, L - 6.0):
        ms.append(hcyl_y(-R - 1.6, -R + 1.0, x, zc, 1.4, 0.0))
        ms.append(hcyl_y(R - 1.0, R + 1.6, x, zc, 1.4, 0.0))
    for x in (3.0, L - 3.0):
        ms.append(B(x - 1.5, -R - 0.8, 0, x + 1.5, R + 0.8, 1.6 + R * 0.5))
    return D(U(ms), CX(-1, L + 2, 0, zc, 2.4, 32))                     # the bore, open through


@solid
def extrusion_cylinder():
    """The main cylinder of an extrusion press, lying on saddles: the barrel with its flange and bolt circle, the
    ram's face, the oil ports and the decompression valve block."""
    L, R = 34.0, 6.0
    zc = R + 1.8
    ms = [hcyl_x(0.0, L, 0, zc, R, 0.0)]
    ms.append(hcyl_x(L - 3.0, L, 0, zc, R + 1.6, 0.0))
    ms.append(bolt_faces_x(L, 0, zc, R + 0.9, 16, 1))
    ms.append(hcyl_x(L - EPS, L + 2.0, 0, zc, R - 1.6))
    for x in (6.0, 14.0):
        ms.append(C(x, 0, zc + R - 0.6, zc + R + 1.6, 0.9, 16))
        ms.append(flange_z(x, 0, zc + R + 1.6 - EPS, 1.4, 0.4, 4))
    ms.append(Bc(22.0, 0, zc + R - 0.8, 4.0, 3.0, 2.4))
    for x in (5.0, L - 8.0):
        ms.append(B(x - 1.5, -R - 0.8, 0, x + 1.5, R + 0.8, 1.8 + R * 0.5))
    return U(ms)


def scene_extrusion():
    s, zd, L = car(53.0)
    put(s, extrusion_container(), "Iron Gray Metallic", None, 40.0, 0, zd)
    put(s, extrusion_cylinder(), "Iron Gray Metallic", None, 120.0, 0, zd)
    return s


# ================================================================== 10. air handling unit sections
@solid
def ahu_section(L=30.0, fan=True):
    """An air handling unit section on its base rail: the double-wall panels with their standing seams and the
    access doors with handles, the coil connections with their headers, the filter rack door, the fan section's
    louvred inlet; the lifting lugs on the rail."""
    W, H = 14.0, 14.0
    ms = [B(0, -W / 2, 0, L, W / 2, 1.2)]
    for x in (1.0, L - 1.0):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(D(B(x - 0.6, y - o * EPS, 0, x + 0.6, y + o * 0.8, 1.2) if o > 0 else B(x - 0.6, y - 0.8, 0, x + 0.6, y + EPS, 1.2),
                        CX(x - 1, x + 1, y + o * 0.45, 0.6, 0.25, 8)))
    ms.append(B(0, -W / 2 + 0.2, 1.2 - EPS, L, W / 2 - 0.2, H))
    for x in np.arange(2.0, L - 1.0, 4.0):
        ms.append(B(x - 0.2, -W / 2, 1.4, x + 0.2, -W / 2 + 0.3, H - 0.2))
        ms.append(B(x - 0.2, W / 2 - 0.3, 1.4, x + 0.2, W / 2, H - 0.2))
        ms.append(B(x - 0.2, -W / 2 + 0.2, H - EPS, x + 0.2, W / 2 - 0.2, H + 0.3))
    ms.append(door_y(4.0, 9.0, 2.0, 11.0, -W / 2 + 0.2, -1))
    if fan:
        ms.append(louvres_y(L - 12.0, L - 3.0, 4.0, 11.0, -W / 2 + 0.2, -1, 0.7))
    else:
        for z in (4.0, 8.0):
            ms.append(hcyl_y(-W / 2 - 2.0, -W / 2 + 0.2 + EPS, L - 6.0, z, 0.8, None))
            ms.append(Bc(L - 6.0, -W / 2 - 2.0, z - 0.9, 1.8, 1.8 + EPS, 1.8))
        ms.append(Bc(L - 6.0, -W / 2 - 2.0, 0.0, 1.0, 1.0, 4.3 + EPS))
        ms.append(Bc(L - 6.0, -W / 2 - 2.0, 4.9, 1.0, 1.0, 2.2 + EPS))
    return U(ms)


@solid
def ahu_fan():
    return ahu_section(30.0, True)


@solid
def ahu_coil():
    return ahu_section(26.0, False)


def scene_ahu():
    s, zd, L = car(50.0)
    put(s, ahu_fan(), "Light Gray", None, 40.0, 0, zd)
    put(s, ahu_coil(), "Light Gray", None, 110.0, 0, zd)
    return s


# ================================================================== 11. paint booth (scenery)
@solid
def paint_booth():
    """A drive-through paint booth: the panel box with its standing seams, the light fixture windows down both
    sides of the roof, the exhaust plenum and stack, the intake house on the roof, the bi-fold doors at one end,
    the personnel door and the control panel."""
    L, W, H = 60.0, 22.0, 15.0
    ms = [B(-L / 2, -W / 2, 0, L / 2, W / 2, H)]
    for x in np.arange(-L / 2 + 2.0, L / 2 - 1.0, 4.0):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(B(x - 0.2, y - o * EPS, 0.4, x + 0.2, y + o * 0.35, H - 0.2) if o > 0 else B(x - 0.2, y + o * 0.35, 0.4, x + 0.2, y + EPS, H - 0.2))
    for x in np.arange(-L / 2 + 4.0, L / 2 - 4.0, 8.0):              # roof light boxes
        for y in (-W / 2 + 2.0, W / 2 - 2.0):
            ms.append(M.hull_points([(xx, yy, z) for xx in (x - 3.0, x + 3.0) for (yy, z) in ((y - 1.6, H - EPS), (y + 1.6, H - EPS), (y, H + 1.6))]))
    ms.append(Bc(-L / 2 + 8.0, 0, H - EPS, 10.0, 10.0, 6.0))            # intake house
    ms.append(louvres_y(-L / 2 + 4.0, -L / 2 + 12.0, H + 1.0, H + 5.0, -5.0, -1, 0.7))
    ms.append(Bc(L / 2 - 8.0, 0, H - EPS, 8.0, 8.0, 3.0))               # exhaust plenum and stack
    ms.append(C(L / 2 - 8.0, 0, H + 3.0 - EPS, H + 14.0, 1.8, 32))
    ms.append(C(L / 2 - 8.0, 0, H + 14.0 - EPS, H + 15.0, 2.6, 32, 1.8))
    for k in range(4):                                                  # bi-fold doors
        y0 = -W / 2 + 1.0 + k * (W - 2.0) / 4
        ms.append(B(-L / 2 - 0.4, y0 + 0.1, 0, -L / 2 + EPS, y0 + (W - 2.0) / 4 - 0.1, H - 2.0))
        ms.append(B(-L / 2 - 0.6, y0 + 0.6, 2.0, -L / 2 - 0.3, y0 + (W - 2.0) / 4 - 0.6, H - 4.0))
    ms.append(door_y(10.0, 14.0, 0.0, 8.0, -W / 2, -1))
    ms.append(Bc(18.0, -W / 2 - 0.6, 4.0, 4.0, 1.2 + EPS, 5.0))
    return U(ms)


# ================================================================== 12. robot arms (detail)
@solid
def robot_arm():
    """A six-axis industrial robot on its pedestal: the base and turret, the lower arm with its counterbalance
    cylinder, the elbow and motor, the upper arm and wrist with a gripper, the cable dress. Posed tucked so it
    prints standing."""
    ms = [Bc(0, 0, 0, 7.0, 7.0, 1.0), Bc(0, 0, 1.0 - EPS, 4.4, 4.4, 4.0)]
    ms.append(C(0, 0, 5.0 - EPS, 6.6, 3.0, 40))
    ms.append(Bc(0.6, 0, 6.6 - EPS, 4.0, 3.6, 2.4))
    ms.append(bar((0.6, 0.0, 8.0), (2.4, 0.0, 15.0), 2.2))             # lower arm
    ms.append(bar((-1.0, 1.9, 8.2), (1.2, 1.9, 13.0), 0.7))             # counterbalance
    ms.append(Bc(2.4, 0, 14.0, 3.2, 3.2, 3.0))                         # elbow
    ms.append(hcyl_y(1.6 - EPS, 3.4, 2.4, 15.5, 1.2, 14.0))             # motor
    ms.append(bar((2.4, 0, 16.4), (8.0, 0, 14.0), 1.6))                # upper arm, down at 23 degrees
    ms.append(M.hull_points([(x, y, z) for x in (7.0, 9.0) for y in (-0.8, 0.8) for z in (13.0, 15.0)] + [(8.0, 0, 9.0)]))
    ms.append(Bc(8.0, 0, 8.2, 1.4, 2.0, 1.0 + EPS))
    ms.append(M.hull_points([(8.0 + dx, 0.0 + dy, 9.0) for dx in (-0.6, 0.6) for dy in (-0.6, 0.6)] + [(8.0, 0, 7.0)]))
    ms.append(Bc(8.0, 0, 5.0 - EPS, 0.8, 0.8, 4.0))
    ms.append(Bc(8.0, 0, 0.0, 2.8, 2.8, 5.0))                          # work stand under the gripper
    return U(ms)


# ================================================================== 13. pellet silos (scenery)
@solid
def pellet_silos():
    """Two plastic pellet silos on their skirts: the tall aluminum silos with their 45 degree cone tops, girth
    bands, the roof rail and vent, the caged ladder, the fill line up the side from the rail unloading header,
    the blower house at the foot."""
    R, H = 6.0, 46.0
    ms = [B(-16.0, -10.0, 0, 16.0, 12.0, 1.0)]
    for x in (-7.0, 7.0):
        ms.append(tank_z(x, 0, 1.0 - EPS, 1.0 + H, R, 0.6, 64))
        for z in np.arange(5.0, H - 2.0, 5.0):
            ms.append(C(x, 0, z, z + 0.4, R + 0.25, 64))
        ms.append(C(x, 0, 1.0 + H - 1.0, 1.0 + H + 1.6, 0.8, 16))
        ms.append(bar((x + R * 0.7, R * 0.7, 1.0), (x + R * 0.7, R * 0.7, H - 3.0), 0.7))
        ms.append(bar((x + R * 0.7, R * 0.7, H - 3.0), (x, 0, H + 1.0 - 0.6), 0.7))
    ms.append(ladder(0.0, -1.0, 1.0, H - 2.0, 2.0, "x"))
    ms.append(B(-1.2, -2.0, H - 2.0 - EPS, 1.2, 2.0, H - 1.4))
    ms.append(B(-12.0, 8.0, 1.0 - EPS, 12.0, 9.0, 3.0))                 # the unloading header
    ms.append(Bc(0, 10.5, 1.0 - EPS, 6.0, 3.0, 4.0))                    # blower house
    ms.append(louvres_y(-2.0, 2.0, 1.6, 4.2, 12.0, 1, 0.6))
    return U(ms)


# ================================================================== 14. loading dock (scenery)
@solid
def loading_dock():
    """A truck loading dock against a block wall: the concrete dock with its bumpers and three dock levelers, the
    roll-up doors with their seals, the dock lights on arms, the stair with handrail at one end, the canopy over
    the doors on its hangers, the bollards."""
    L, Dd, H = 60.0, 10.0, ft(4.0)
    ms = [B(-L / 2, 0, 0, L / 2, Dd, H), B(-L / 2 - 5.0, -6.0, 0, L / 2 + 8.0, Dd, 0.4)]   # dock and apron
    ms.append(B(-L / 2, Dd - EPS, 0, L / 2, Dd + 3.0, 22.0))            # the wall
    for z in np.arange(1.4, 22.0, 1.4):
        ms.append(B(-L / 2, Dd - 0.12, z, L / 2, Dd + EPS, z + 0.14))     # block courses
    for k, x in enumerate((-16.0, 0.0, 16.0)):
        ms.append(rollup_y(x - 5.0, x + 5.0, H, H + 12.0, Dd, -1))
        for xx in (x - 5.6, x + 5.0):
            ms.append(B(xx, Dd - 0.8, H, xx + 0.6, Dd + EPS, H + 12.6))
        ms.append(B(x - 5.6, Dd - 0.8, H + 12.0, x + 5.6, Dd + EPS, H + 12.8))
        ms.append(B(x - 4.0, -0.2, H - 0.2, x + 4.0, 3.0, H + 0.15))   # leveler lip
        for xx in (x - 4.8, x + 4.0):                                   # bumpers
            ms.append(B(xx, -0.8, H - 3.0, xx + 0.8, EPS, H - 0.6))
        ms.append(bar((x + 6.4, Dd - EPS, H + 8.0), (x + 6.4, Dd - 3.0, H + 8.0), 0.4))   # dock light
        ms.append(Bc(x + 6.4, Dd - 3.4, H + 7.4, 1.0, 1.0, 1.2))
    ms.append(M.hull_points([(x, y, z) for x in (-L / 2 - 1.0, L / 2 + 1.0)            # the canopy, its underside at 45 degrees
                             for (y, z) in ((Dd + EPS, 22.0), (Dd + EPS, 14.0), (Dd - 8.0, 21.6), (Dd - 8.0, 22.0))]))
    for x in (-24.0, -8.0, 8.0, 24.0):                                  # canopy hangers
        ms.append(bar((x, Dd - 7.6, 21.8), (x, Dd, 27.0), 0.5))
    ms.append(B(-L / 2, Dd, 22.0 - EPS, L / 2, Dd + 3.0, 27.4))
    ms.append(M.hull_points([(x, y, z) for (x, z) in ((L / 2 - EPS, 0.0), (L / 2 - EPS, H), (L / 2 + H, 0.0)) for y in (2.0, 6.0)]))
    for k in range(1, 5):
        ms.append(B(L / 2 + H - k * H / 5 - 0.3, 2.0, H * k / 5 - 0.2, L / 2 + H - k * H / 5 + 0.3, 6.0, H * k / 5))
    for x in (-L / 2 - 3.0, L / 2 + 6.0):
        ms.append(C(x, -3.0, 0, 4.0, 0.7, 16))
        ms.append(C(x, -3.0, 4.0 - EPS, 4.4, 0.7, 16, 0.3))
        ms.append(Bc(x, -3.0, 0, 2.0, 2.0, 0.4))
    return U(ms)


# ================================================================== 15. jib cranes (scenery)
@solid
def pillar_jib():
    """A pillar jib crane on its footing: the pipe mast, the I-beam boom with its tie rod and the trolley hoist
    with its pendant, the collar at the head, the boom stop."""
    ms = [Bc(0, 0, 0, 7.0, 7.0, 1.2)]
    ms.append(M.hull_points([(dx, dy, z) for dx in (-2.4, 2.4) for dy in (-2.4, 2.4) for z in (1.2 - EPS, 3.6)] +
                            [(dx, dy, 4.6) for dx in (-1.4, 1.4) for dy in (-1.4, 1.4)]))
    ms.append(C(0, 0, 3.0, 24.0, 1.2, 32))
    ms.append(C(0, 0, 20.0, 22.0, 1.7, 32))
    ms.append(ibeam_x(0.0, 20.0, 0.0, 20.0, 1.6, 1.2, 0.4, 0.35))
    ms.append(bar((0.0, 0, 23.8), (16.0, 0, 21.6), 0.5))
    ms.append(Bc(18.4, 0, 21.6 - EPS, 0.6, 1.2, 0.6))
    ms.append(Bc(10.0, 0, 18.4, 2.4, 1.6, 1.6 + EPS))                   # trolley hoist
    ms.append(M.hull_points([(10.0 + dx, dy, 18.4) for dx in (-1.2, 1.2) for dy in (-0.8, 0.8)] + [(10.0, 0, 17.0)]))
    ms.append(Bc(10.0, 0, 3.2 - EPS, 0.3, 0.3, 13.8 + 2 * EPS))         # hook line down to a hook and its block
    ms.append(Bc(10.0, 0, 0.0, 2.0, 2.0, 3.2))
    return U(ms)


@solid
def wall_jib():
    """A wall jib crane on its building column: the column stub with the hinge brackets, the boom with its tie
    rod, the hoist and the chain to a load block."""
    ms = [Bc(0, 0, 0, 6.0, 6.0, 1.0), Bc(0, 0, 1.0 - EPS, 2.4, 2.4, 22.0)]
    for z in (8.0, 18.0):
        ms.append(Bc(1.8, 0, z, 1.2 + EPS, 1.6, 1.0))
    ms.append(Bc(2.6, 0, 8.0, 0.8, 0.8, 11.0))
    ms.append(ibeam_x(2.6, 18.0, 0.0, 16.0, 1.4, 1.0, 0.4, 0.3))
    ms.append(bar((2.6, 0, 19.0), (16.0, 0, 17.4), 0.45))
    ms.append(Bc(11.0, 0, 14.6, 2.0, 1.4, 1.4 + EPS))
    ms.append(Bc(11.0, 0, 3.0 - EPS, 0.3, 0.3, 11.6 + 2 * EPS))
    ms.append(Bc(11.0, 0, 0.0, 2.2, 2.2, 3.0))
    ms.append(B(0, -0.4, 1.0 - EPS, 11.0, 0.4, 1.6))                    # a floor plate tying the load to the column
    return U(ms)


# ================================================================== 16. rooftop exhaust fans and ducts (detail)
@solid
def roof_fan():
    """A mushroom roof exhaust fan on its curb: the curb, the base, the hood with its bird screen, the motor
    cover on top."""
    ms = [Bc(0, 0, 0, 7.0, 7.0, 2.0), Bc(0, 0, 2.0 - EPS, 5.0, 5.0, 1.0)]
    ms.append(C(0, 0, 3.0 - EPS, 4.0, 1.6, 32))
    ms.append(C(0, 0, 4.0 - EPS, 6.4, 1.6, 32, 3.8))                    # the hood flaring out at 45 degrees
    ms.append(C(0, 0, 6.4 - EPS, 7.0, 3.8, 32, 2.0))
    ms.append(C(0, 0, 7.0 - EPS, 8.0, 1.2, 24))
    return U(ms)


@solid
def upblast_fan():
    """An upblast fan: the curb, the windband with the butterfly dampers, the motor on its mount."""
    ms = [Bc(0, 0, 0, 7.0, 7.0, 2.0)]
    ms.append(C(0, 0, 2.0 - EPS, 7.0, 2.8, 40))
    ms.append(D(C(0, 0, 7.0 - EPS, 9.4, 3.2, 40), C(0, 0, 7.4, 10.0, 2.7, 40)))
    ms.append(B(-2.8, -0.2, 7.0 - EPS, 2.8, 0.2, 9.0))
    ms.append(Bc(3.4, 0, 2.0 - EPS, 1.6, 2.4, 4.0))
    return U(ms)


@solid
def duct_run():
    """A rooftop duct run on its sleepers: the rectangular duct with its flanged joints, an elbow down into a
    curb, the sleepers."""
    L = 30.0
    ms = []
    for x in np.arange(2.0, L - 1.0, 6.0):
        ms.append(Bc(x, 0, 0, 1.4, 6.0, 1.0))
    ms.append(B(0.0, -2.0, 1.0 - EPS, L, 2.0, 4.6))
    for x in np.arange(0.4, L, 5.0):
        ms.append(B(x, -2.3, 1.0 - EPS, x + 0.4, 2.3, 4.9))
    ms.append(Bc(L + 2.0, 0, 0, 4.0 + 2 * EPS, 6.0, 1.8))                  # the curb the duct turns down into
    ms.append(B(L - EPS, -2.0, 1.8 - EPS, L + 3.6, 2.0, 4.6))
    return U(ms)


# ================================================================== 17. conveyor sections (detail)
@solid
def roller_conveyor():
    """A gravity roller conveyor section on its stands: the side channels, rollers, the cross ties and the
    stands with their feet."""
    L, W = 30.0, 6.0
    ms = []
    for x in (2.0, L - 2.0):
        ms.append(Bc(x, 0, 0, 3.4, W + 2.0, 0.6))
        ms.append(Bc(x, 0, 0.6 - EPS, 2.4, W, 5.0 + 2 * EPS))           # the stand: a welded plate frame
    for y in (-W / 2, W / 2 - 0.6):
        ms.append(B(0, y, 5.6 - EPS, L, y + 0.6, 7.0))
    for x in np.arange(0.8, L - 0.4, 1.2):
        ms.append(hcyl_y(-W / 2 + 0.6, W / 2 - 0.6, x, 6.4, 0.45, 5.6))
    return U(ms)


@solid
def belt_conveyor():
    """A powered belt conveyor section: the slider bed with the belt, the drive end with its motor and guard, the
    idler end, the stands."""
    L, W = 34.0, 6.0
    ms = []
    for x in (3.0, L - 3.0):
        ms.append(Bc(x, 0, 0, 3.4, W + 2.0, 0.6))
        ms.append(Bc(x, 0, 0.6 - EPS, 2.4, W, 5.0 + 2 * EPS))
    ms.append(B(0, -W / 2, 5.6 - EPS, L, W / 2, 6.6))
    ms.append(B(0.6, -W / 2 + 0.4, 6.6 - EPS, L - 0.6, W / 2 - 0.4, 6.9))
    for x in (0.8, L - 0.8):
        ms.append(hcyl_y(-W / 2 + 0.4, W / 2 - 0.4, x, 6.4, 0.7, 5.6))
    ms.append(hcyl_y(W / 2 - EPS, W / 2 + 3.0, L - 2.0, 4.0, 1.2, 0.0))
    ms.append(Bc(L - 2.0, W / 2 + 1.6, 0, 2.6, 2.8, 2.8))
    return U(ms)


# ================================================================== 18. shop machines (detail)
@solid
def knee_mill():
    """A knee mill: the column on its base, the knee and saddle with the table and its handwheels, the ram and
    turret, the head with its quill, the motor on top, the power feed."""
    ms = [Bc(0, 0, 0, 6.0, 7.0, 1.0), Bc(0, 1.2, 1.0 - EPS, 4.0, 4.0, 14.0)]
    ms.append(Bc(0, -1.6, 4.0, 3.6, 2.4 + 2 * EPS, 4.0))                 # knee
    ms.append(M.hull_points([(x, y, z) for x in (-1.8, 1.8) for (y, z) in ((-0.8, 4.0), (-2.8, 4.0), (-0.8, 1.0))]))
    ms.append(Bc(0, -2.0, 8.0 - EPS, 3.0, 3.0, 1.0))                    # saddle
    ms.append(Bc(0, -2.0, 9.0 - EPS, 10.0, 1.8, 0.8))                   # table
    for x in (-5.0, 5.0):
        ms.append(B(min(x, x * 1.08), -2.6, 9.0 - EPS, max(x, x * 1.08), -1.4, 9.8))
    ms.append(Bc(0, 1.2, 15.0 - EPS, 3.0, 6.0, 1.6))                     # ram
    ms.append(Bc(0, -2.2, 12.0, 2.2, 2.2, 3.0 + EPS))                   # head
    ms.append(C(0, -2.2, 11.0, 12.0 + EPS, 0.4, 12))
    ms.append(C(0, -2.2, 16.6 - EPS, 18.6, 1.0, 16))
    ms.append(Bc(0, -2.2, 10.4, 0.5, 0.5, 0.6 + EPS))
    ms.append(Bc(0, -2.2, 9.8 - EPS, 1.4, 1.4, 0.6 + EPS))              # vise on the table under the quill
    return U(ms)


@solid
def drill_press():
    """A floor drill press: the base with its T-slots, the column, the table on its arm, the head with the belt
    guard, motor and the feed handles, the chuck."""
    ms = [Bc(0, 0.4, 0, 6.0, 7.0, 0.8)]
    ms.append(C(0, 1.4, 0.8 - EPS, 16.0, 1.0, 24))
    ms.append(Bc(0, 1.4, 7.0, 2.0, 2.0, 1.2))
    ms.append(Bc(0, -0.6, 7.4, 1.0, 2.6, 0.6))
    ms.append(C(0, -1.8, 7.4 - 0.0, 8.0, 1.8, 24))
    ms.append(Bc(0, -0.6, 0.8 - EPS, 1.2, 1.2, 6.6))                    # table support down to the base
    ms.append(Bc(0, 0.4, 14.0, 3.0, 5.0, 3.0))                          # head
    ms.append(M.hull_points([(x, y, z) for x in (-1.3, 1.3) for (y, z) in ((2.8, 14.0), (2.8, 17.0), (4.6, 17.0), (4.6, 15.8))]))   # motor
    ms.append(Bc(0, 0.4, 17.0 - EPS, 3.2, 5.6, 0.8))                    # belt guard
    ms.append(C(0, -1.4, 12.6, 14.0 + EPS, 0.4, 12))
    ms.append(C(0, -1.4, 8.0 - EPS, 12.6 + EPS, 0.25, 8))
    for a in (0, 120, 240):
        r = math.radians(a)
        ms.append(bar((1.5, 0.4, 15.0), (3.1, 0.4 + 1.6 * math.sin(r), 15.0), 0.3))
    return U(ms)


@solid
def bandsaw():
    """A horizontal bandsaw: the base cabinet, the saw frame with its wheel covers and blade, the vise, the
    coolant pan, the outfeed stand."""
    ms = [B(0, 0, 0, 12.0, 5.0, 6.0)]
    ms.append(B(-0.4, -0.4, 6.0 - EPS, 12.4, 5.4, 6.6))
    ms.append(M.hull_points([(x, y, z) for x in (0.6, 11.4) for y in (1.0, 4.0) for z in (6.6 - EPS,)] + [(x, y, 9.4) for x in (1.0, 11.0) for y in (2.0, 3.4)]))
    for x in (2.0, 10.0):
        ms.append(C(x, 2.7, 9.4 - EPS, 10.2, 2.0, 24))
    ms.append(Bc(6.0, 1.2, 6.6 - EPS, 2.0, 1.4, 1.4))
    ms.append(B(11.9, 1.0, 0, 15.5, 4.0, 0.6))
    ms.append(Bc(14.0, 2.5, 0.6 - EPS, 0.8, 0.8, 5.6))
    ms.append(hcyl_y(1.0, 4.0, 14.0, 6.6, 0.6, 6.0))
    return U(ms)


# ================================================================== 19. shelving and pallet rack (detail)
@solid
def shelving_unit():
    """A steel shelving unit with bins: four angle posts, six shelves, rows of parts bins on the shelves, the
    back sway bracing."""
    L, W, H = 12.0, 4.0, 16.0
    ms = []
    for x in (0.0, L - 0.6):                                            # closed end panels and back
        ms.append(B(x, 0, 0, x + 0.6, W, H))
        for y in (0.0, W - 0.6):
            ms.append(B(x - 0.1, y, 0, x + 0.7, y + 0.6, H))
    ms.append(B(0, W - 0.4, 0, L, W, H))
    ms.append(B(-0.6, -0.6, 0, L + 0.6, W + 0.6, 0.6))
    for z in np.linspace(0.6, H - 0.4, 6):
        ms.append(B(0, 0, z - 0.4, L, W, z))
        if z < H - 1.0:
            for x in np.arange(0.4, L - 1.6, 2.0):
                ms.append(D(B(x, 0.2, z - EPS, x + 1.8, W - 0.4, z + 1.4), B(x + 0.3, -1, z + 0.6, x + 1.5, 0.6, z + 2)))
    return U(ms)


@solid
def pallet_rack_bay():
    """A selective pallet rack bay: two upright frames with their bracing, three beam levels, wire decks, pallets
    with stretch-wrapped loads on the lower two levels."""
    L, W, H = 22.0, 9.0, 20.0
    ms = [B(-0.6, -0.6, 0, L + 0.6, W + 0.6, 0.6)]
    for x in (0.0, L - 0.8):
        for y in (0.0, W - 0.8):
            ms.append(B(x, y, 0.6 - EPS, x + 0.8, y + 0.8, H))
        for k in range(5):
            z0 = 0.6 + k * (H - 1.0) / 5
            ms.append(bar((x + 0.4, 0.4, z0), (x + 0.4, W - 0.4, z0 + (H - 1.0) / 5), 0.35))
            ms.append(bar((x + 0.4, 0.4, z0), (x + 0.4, W - 0.4, z0), 0.35))
    for z in (0.6, 7.0, 13.4):
        for y in (0.0, W - 0.8):
            ms.append(B(0, y, z + 1.0, L, y + 0.8, z + 1.8) if z > 1 else B(0, y, z, L, y + 0.8, z + 0.8))
        zd = z + (1.8 if z > 1 else 0.8)
        ms.append(B(0.8, 0.8, zd - 0.4, L - 0.8, W - 0.8, zd))
        if z < 10.0:
            for x0 in (1.4, 11.6):
                ms.append(pallet(9.0, 7.6, 1.2).translate([x0, 0.7, zd - EPS]))
                ms.append(B(x0 + 0.2, 0.9, zd + 1.2 - EPS, x0 + 8.8, 8.1, zd + 4.6))
    return U(ms)


# ================================================================== 20. dumpsters and scrap hoppers (detail)
@solid
def dumpster():
    """A front-load dumpster: the box with its sloped front, the two lids, the fork pockets on the sides, the
    side ribs, the casters' skids."""
    L, W, H = 12.0, 8.0, 6.0
    ms = [B(0, 0, 0, L, W, 0.6)]
    ms.append(M.hull_points([(x, y, z) for x in (0, L) for (y, z) in ((0.4, 0.6), (W, 0.6), (W, H), (2.0, H), (0.4, 3.0))]))
    for y in (2.4, 5.4):
        ms.append(B(-0.8, y - 0.8, 2.0, EPS, y + 0.8, 3.6))
        ms.append(B(L - EPS, y - 0.8, 2.0, L + 0.8, y + 0.8, 3.6))
    for x0, x1 in ((0.0, L / 2 - 0.1), (L / 2 + 0.1, L)):
        ms.append(B(x0, 1.8, H - EPS, x1, W + 0.2, H + 0.4))
    for x in np.linspace(1.0, L - 1.0, 5):
        ms.append(B(x - 0.25, W - EPS, 0.8, x + 0.25, W + 0.3, H - 0.4))
    return U(ms)


@solid
def scrap_hopper():
    """A self-dumping scrap hopper: the tub with its curved front, the latch bar, the fork pockets on its base,
    the chips and turnings heaped in it."""
    L, W = 10.0, 8.0
    ms = [B(0, 0.4, 0, L, 2.8, 1.0), B(0, W - 2.8, 0, L, W - 0.4, 1.0)]
    tub = ext_x([(0.0, 1.0 - EPS), (W, 1.0 - EPS), (W, 6.0), (1.6, 6.0), (0.0, 3.0)], 0.0, L)
    tub = D(tub, ext_x([(0.8, 1.8), (W - 0.6, 1.8), (W - 0.6, 7.0), (1.8, 7.0), (0.6, 3.4)], 0.6, L - 0.6))
    ms.append(tub)
    rng = np.random.default_rng(3)
    for k in range(40):
        x, y = rng.uniform(1.4, L - 1.4), rng.uniform(1.6, W - 1.4)
        ms.append(Bc(x, y, 1.8 - EPS, rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.4), rng.uniform(1.0, 3.6)))
    return U(ms)


_MT = ["manufacturing", "factory", "industrial"]

ENTRIES = [
    entry("hydpress", "L", "Press Crown and Bed Load", 1,
          "A big hydraulic press shipped in pieces on a 53 ft flatcar: the crown, a ribbed casting on its back with four "
          "tie rod bosses and nuts, the main cylinder flange with its bolt circle, prefill valve and lifting trunnions; the "
          "bed with its T-slotted bolster and column pads; and a cradle of three threaded tie rods. On blocking.",
          [_p("Press-crown", press_crown, "Marine Blue", 1), _p("Press-bed", press_bed, "Marine Blue", 1),
           _p("Tie-rod-bundle", tie_rod_bundle, "Silver", 1), _p("Blocking", blocking_y, "Cocoa Brown", 4)],
          "22.99", "HO Scale Hydraulic Press Crown, Bed and Tie Rods | Factory Machinery Flatcar Load | 1:87",
          ["hydraulic press", "press crown", "factory", "manufacturing", "machinery load", "heavy haul",
           "industrial", "castings", "ho scale load"],
          _x("HO Scale Hydraulic Press Crown Bed and Tie Rods Machinery Flatcar Load 1:87", "a 53 ft flatcar",
             "Transition / Modern (1950s-present)", "Blue, Silver, Brown"), scene=scene_hydpress),
    entry("cncmill", "L", "Machining Center Load", 1,
          "Two vertical machining centers on their skids for a 50 ft flatcar: the enclosure with its sloped front and two "
          "windowed sliding doors, the swing-arm control pendant, the tool changer housing, the spindle head cover, the chip "
          "conveyor and coolant tank at the back, and the stack-light beacon.",
          [_p("Machining-center", machining_center, "Light Gray", 2)],
          "21.99", "HO Scale CNC Machining Centers Pair | Machine Tool Flatcar Load | Printed in Color | 1:87",
          ["machining center", "cnc machine", "machine tool", "factory", "manufacturing", "machinery load",
           "industrial", "machine shop", "ho scale load"],
          _x("HO Scale CNC Machining Centers Pair Machine Tool Flatcar Load 1:87 Printed", "a 50 ft flatcar",
             "Modern (1980s-present)", "Light Gray"), scene=scene_cncmill),
    entry("lathe", "L", "Big Engine Lathe Load", 1,
          "A big engine lathe on its skid for a 50 ft flatcar: the bed with its V-ways, the lead screw and feed rod, the "
          "headstock with gear cover and the chuck with three jaws, the carriage with apron, handwheel and tool post, the "
          "tailstock with quill and handwheel, the chip pan on two pedestals. Machine shop green.",
          [_p("Lathe", lathe, "Mistletoe Green", 1)],
          "19.99", "HO Scale Big Engine Lathe on Skid | Machine Shop Machinery Flatcar Load | Printed | 1:87",
          ["engine lathe", "lathe", "machine tool", "machine shop", "factory", "manufacturing", "machinery load",
           "industrial", "ho scale load"],
          _x("HO Scale Big Engine Lathe on Skid Machine Shop Flatcar Load 1:87 Printed", "a 50 ft flatcar",
             "Steam / Transition (1920s-1970s)", "Green"), scene=scene_lathe),
    entry("injmold", "L", "Injection Molding Machine Load", 1,
          "A big horizontal injection molding machine for a 60 ft flatcar: the frame and hydraulic tank, three platens on "
          "four tie bars with the toggle links, the barred safety gate, the injection unit with its heater bands, the hopper "
          "and the control cabinet with its nameplate.",
          [_p("Molding-machine", molding_machine, "Cobalt Blue", 1)],
          "21.99", "HO Scale Injection Molding Machine | Plastics Plant Machinery Flatcar Load | Printed | 1:87",
          ["injection molding", "plastics plant", "factory", "manufacturing", "machinery load", "industrial",
           "machine tool", "molding machine", "ho scale load"],
          _x("HO Scale Injection Molding Machine Plastics Factory Flatcar Load 1:87 Printed", "a 60 ft flatcar",
             "Modern (1970s-present)", "Blue"), scene=scene_injmold),
    entry("stamppress", "L", "Press Upright Castings Load", 1,
          "Two straight-side stamping press uprights lying flat on blocking on a 60 ft flatcar: each tall casting with its "
          "window, gibs, cast ribs and side flanges, the tie rod bores and lifting holes. The kind of load that came out of "
          "the big press builders for the auto plants.",
          [_p("Press-upright", press_upright, "Red", 2), _p("Blocking", blocking_y, "Cocoa Brown", 5)],
          "19.99", "HO Scale Stamping Press Upright Castings | Heavy Machinery Flatcar Load | Printed | 1:87",
          ["press upright", "stamping press", "castings", "auto plant", "factory", "manufacturing",
           "machinery load", "heavy haul", "ho scale load"],
          _x("HO Scale Stamping Press Upright Castings Pair Heavy Machinery Flatcar Load 1:87", "a 60 ft flatcar",
             "Transition / Modern (1950s-present)", "Red, Brown"), scene=scene_stamppress),
    entry("ovenload", "L", "Industrial Oven Modules Load", 1,
          "Two conveyor oven modules on their skids for a 53 ft flatcar: the panel boxes with standing seams, the conveyor "
          "openings with their strip curtains, the burner box with its gas train, two exhaust stacks with caps, access "
          "doors and the control panel.",
          [_p("Oven-module", oven_module, "Silver", 2)],
          "19.99", "HO Scale Industrial Conveyor Oven Modules Pair | Factory Equipment Flatcar Load | 1:87",
          ["industrial oven", "factory", "manufacturing", "bakery", "machinery load", "industrial", "plant equipment",
           "conveyor oven", "ho scale load"],
          _x("HO Scale Industrial Conveyor Oven Modules Pair Factory Flatcar Load 1:87", "a 53 ft flatcar",
             "Modern (1960s-present)", "Silver"), scene=scene_ovenload),
    entry("mfgcastings", "L", "Machine Tool Castings Load", 1,
          "Six raw machine tool castings on pallets for a 50 ft flatcar: three base castings with their cored pockets, side "
          "coring holes and way pads, and three column castings on their backs with ribs, ways and head pads. Foundry to "
          "machine builder.",
          [_p("Base-casting", base_casting, "Gray", 3), _p("Column-casting", column_casting, "Gray", 3)],
          "19.99", "HO Scale Machine Tool Castings 6 pc on Pallets | Foundry Flatcar Load | Printed | 1:87",
          ["castings", "foundry", "machine tool", "factory", "manufacturing", "machinery load", "industrial",
           "gray iron", "ho scale load"],
          _x("HO Scale Machine Tool Castings 6 pc on Pallets Foundry Flatcar Load 1:87", "a 50 ft flatcar",
             "Steam / Transition / Modern", "Gray, Tan"), scene=scene_castings),
    entry("wiredraw", "L", "Wire Drawing Machine Load", 1,
          "Two multi-block wire drawing machines for a 50 ft flatcar: six capstans on their gear case with die boxes between "
          "them and the wire running through, the windowed guard, and the take-up spooler with a full spool.",
          [_p("Wire-drawing-machine", wire_drawing, "Light Gray", 2)],
          "19.99", "HO Scale Wire Drawing Machines Pair | Wire Mill Machinery Flatcar Load | Printed | 1:87",
          ["wire drawing", "wire mill", "steel mill", "factory", "manufacturing", "machinery load", "industrial",
           "copper wire", "ho scale load"],
          _x("HO Scale Wire Drawing Machines Pair Wire Mill Machinery Flatcar Load 1:87", "a 50 ft flatcar",
             "Transition / Modern (1950s-present)", "Light Gray"), scene=scene_wiredraw),
    entry("extrusion", "L", "Extrusion Press Parts Load", 1,
          "Extrusion press parts for a 53 ft flatcar: the container, a thick round housing on saddles with its liner, "
          "heater ports, girth keys and trunnions; and the main cylinder with its bolted flange, ram face, oil ports and "
          "valve block. Aluminum plant heavy haul.",
          [_p("Extrusion-container", extrusion_container, "Iron Gray Metallic", 1),
           _p("Main-cylinder", extrusion_cylinder, "Iron Gray Metallic", 1)],
          "19.99", "HO Scale Extrusion Press Container and Cylinder | Aluminum Plant Flatcar Load | 1:87",
          ["extrusion press", "aluminum plant", "hydraulic", "factory", "manufacturing", "machinery load",
           "heavy haul", "industrial", "ho scale load"],
          _x("HO Scale Extrusion Press Container and Main Cylinder Flatcar Load 1:87", "a 53 ft flatcar",
             "Transition / Modern (1950s-present)", "Iron Gray"), scene=scene_extrusion),
    entry("ahu", "L", "Air Handling Unit Load", 1,
          "A big air handling unit shipped in two sections on a 50 ft flatcar: the double-wall panels with standing seams, "
          "access doors, the fan section's louvred inlet and the coil section's headers and piping, each on its base rail "
          "with lifting lugs.",
          [_p("AHU-fan-section", ahu_fan, "Light Gray", 1), _p("AHU-coil-section", ahu_coil, "Light Gray", 1)],
          "18.99", "HO Scale Air Handling Unit Sections | Factory HVAC Flatcar Load | Printed | 1:87",
          ["air handler", "hvac", "factory", "manufacturing", "industrial", "machinery load", "plant equipment",
           "rooftop unit", "ho scale load"],
          _x("HO Scale Air Handling Unit Sections HVAC Factory Flatcar Load 1:87 Printed", "a 50 ft flatcar",
             "Modern (1960s-present)", "Light Gray"), scene=scene_ahu),
    entry("paintbooth", "S", "Paint Booth Building", 1,
          "A drive-through industrial paint booth: the panel box with standing seams, the roof light boxes down both sides, "
          "the intake house with its louvres, the exhaust plenum and stack, four bi-fold doors at one end, the personnel "
          "door and control panel. About 70 mm long.",
          [_p("Paint-booth", paint_booth, "White", 1)],
          "21.99", "HO Scale Industrial Paint Booth Building | Factory Scenery with Stack | Printed | 1:87",
          ["paint booth", "factory", "manufacturing", "industrial", "body shop", "plant building", "ho scenery",
           "industry", "rail served"],
          _x("HO Scale Industrial Paint Booth Building Factory Scenery 1:87 Printed", "scenery (about 70 mm long)",
             "Modern (1960s-present)", "White")),
    entry("robots", "D", "Industrial Robot Arms", 2,
          "Four six-axis industrial robots on their pedestals: the base and turret, the lower arm with its counterbalance, "
          "the elbow and motor, the upper arm, the wrist and gripper down on a work stand. For an auto plant or a robot "
          "cell, or a flatcar's worth of new machinery.",
          [_p("Robot-arm", robot_arm, "Pumpkin Orange", 4)],
          "13.99", "HO Scale Industrial Robot Arms 4 pc | Auto Plant Factory Details | Printed | 1:87",
          ["robot arm", "industrial robot", "auto plant", "factory", "manufacturing", "assembly line", "ho details",
           "industrial", "automation"],
          _x("HO Scale Industrial Robot Arms 4 pc Auto Plant Factory Details 1:87", "detail parts",
             "Modern (1980s-present)", "Orange")),
    entry("pelletsilos", "S", "Plastic Pellet Silos", 1,
          "Two plastic pellet silos for a rail-served plant: the tall silos with their cone tops, girth bands, vents and the "
          "fill lines up the side, the ladder between with its landing, the rail unloading header and the blower house. "
          "About 55 mm tall.",
          [_p("Pellet-silos", pellet_silos, "Silver", 1)],
          "21.99", "HO Scale Plastic Pellet Silos Pair | Rail Served Plastics Plant Scenery | Printed | 1:87",
          ["pellet silos", "plastics plant", "covered hopper", "rail served", "silo", "factory", "ho scenery",
           "industrial", "industry"],
          _x("HO Scale Plastic Pellet Silos Pair Rail Served Plastics Plant Scenery 1:87", "scenery (about 55 mm tall)",
             "Modern (1960s-present)", "Silver")),
    entry("loadingdock", "S", "Truck Loading Dock", 1,
          "A three-door truck loading dock against a block wall: the concrete dock with bumpers and leveler lips, three "
          "roll-up doors with their frames, dock lights on arms, the canopy on its hangers, the stair down at one end and "
          "the bollards. About 70 mm long.",
          [_p("Loading-dock", loading_dock, "Light Gray", 1)],
          "18.99", "HO Scale Truck Loading Dock with Three Doors and Canopy | Factory Warehouse Scenery | 1:87",
          ["loading dock", "warehouse", "factory", "truck dock", "industrial", "distribution", "ho scenery",
           "industry", "dock doors"],
          _x("HO Scale Truck Loading Dock Three Doors Canopy Warehouse Scenery 1:87", "scenery (about 70 mm long)",
             "Transition / Modern (1950s-present)", "Light Gray")),
    entry("jibcranes", "S", "Jib Cranes Pair", 2,
          "Two jib cranes: a pillar jib with its pipe mast on a footing, I-beam boom, tie rod and trolley hoist with a hook "
          "block on the floor; and a wall jib on its column stub with hinge brackets, boom and hoist. For a yard, a shop "
          "floor or a team track.",
          [_p("Pillar-jib", pillar_jib, "Sunflower Yellow", 1), _p("Wall-jib", wall_jib, "Sunflower Yellow", 1)],
          "13.99", "HO Scale Jib Cranes Pair | Pillar and Wall Jib with Hoists | Factory Yard Scenery | 1:87",
          ["jib crane", "hoist", "factory", "machine shop", "team track", "industrial", "ho scenery", "crane",
           "manufacturing"],
          _x("HO Scale Pillar and Wall Jib Cranes with Hoists Factory Yard Scenery 1:87", "scenery (about 30 mm tall)",
             "Transition / Modern (1940s-present)", "Yellow")),
    entry("rooftop", "D", "Rooftop Fans and Ducts", 2,
          "Rooftop detail for any factory: two mushroom exhaust fans and two upblast fans on their curbs, and two duct runs "
          "on sleepers with flanged joints and an elbow into a curb. Glue them onto a flat roof.",
          [_p("Mushroom-fan", roof_fan, "Silver", 2), _p("Upblast-fan", upblast_fan, "Silver", 2), _p("Duct-run", duct_run, "Silver", 2)],
          "11.99", "HO Scale Rooftop Exhaust Fans and Duct Runs 6 pc | Factory Roof Details | Printed | 1:87",
          ["roof fans", "rooftop", "ductwork", "factory", "hvac", "industrial", "ho details", "roof details",
           "manufacturing"],
          _x("HO Scale Rooftop Exhaust Fans and Duct Runs 6 pc Factory Roof Details 1:87", "detail parts",
             "Transition / Modern (1950s-present)", "Silver")),
    entry("conveyors", "D", "Conveyor Sections", 2,
          "Factory conveyors: two gravity roller conveyor sections on stands with rollers at about 4 inch pitch, and two "
          "powered belt conveyor sections with their end pulleys and drive motor. For a loading dock, warehouse or plant "
          "floor.",
          [_p("Roller-conveyor", roller_conveyor, "Light Gray", 2), _p("Belt-conveyor", belt_conveyor, "Light Gray", 2)],
          "11.99", "HO Scale Roller and Belt Conveyor Sections 4 pc | Factory Warehouse Details | 1:87",
          ["conveyor", "roller conveyor", "warehouse", "factory", "loading dock", "industrial", "ho details",
           "manufacturing", "distribution"],
          _x("HO Scale Roller and Belt Conveyor Sections 4 pc Factory Warehouse Details 1:87", "detail parts",
             "Transition / Modern (1950s-present)", "Light Gray")),
    entry("shopmachines", "D", "Machine Shop Machines", 2,
          "Machine shop details: a knee mill with its table, ram, head and vise; a floor drill press with its table and feed "
          "handles; and a horizontal bandsaw with its outfeed stand. For an engine house, a machine shop or a flatcar of "
          "used machinery.",
          [_p("Knee-mill", knee_mill, "Mistletoe Green", 1), _p("Drill-press", drill_press, "Mistletoe Green", 1),
           _p("Bandsaw", bandsaw, "Marine Blue", 1)],
          "11.99", "HO Scale Machine Shop Machines 3 pc | Knee Mill, Drill Press, Bandsaw | Shop Details | 1:87",
          ["machine shop", "knee mill", "drill press", "bandsaw", "engine house", "factory", "ho details",
           "industrial", "workshop"],
          _x("HO Scale Machine Shop Knee Mill Drill Press Bandsaw 3 pc Details 1:87", "detail parts",
             "Steam / Transition / Modern", "Green, Blue")),
    entry("shelving", "D", "Shelving and Pallet Rack", 2,
          "Warehouse and stockroom details: two steel shelving units with rows of parts bins and back bracing, and a "
          "selective pallet rack bay with braced uprights, three beam levels, wire decks and four wrapped pallet loads.",
          [_p("Shelving-unit", shelving_unit, "Light Gray", 2), _p("Pallet-rack-bay", pallet_rack_bay, "Pumpkin Orange", 1)],
          "12.99", "HO Scale Shelving Units and Pallet Rack Bay | Warehouse Stockroom Details | 1:87",
          ["pallet rack", "shelving", "warehouse", "stockroom", "factory", "distribution", "ho details",
           "industrial", "parts bins"],
          _x("HO Scale Shelving Units and Pallet Rack Bay Warehouse Details 1:87 Printed", "detail parts",
             "Modern (1960s-present)", "Gray, Orange")),
    entry("dumpsters", "D", "Dumpsters and Scrap Hoppers", 2,
          "Two front-load dumpsters with sloped fronts, lids, fork pockets and ribs, and two self-dumping scrap hoppers "
          "heaped with chips and turnings on their fork bases. Every factory has them out back.",
          [_p("Dumpster", dumpster, "Mistletoe Green", 2), _p("Scrap-hopper", scrap_hopper, "Cobalt Blue", 2)],
          "11.99", "HO Scale Dumpsters and Scrap Hoppers 4 pc | Factory Back Lot Details | Printed | 1:87",
          ["dumpster", "scrap hopper", "factory", "industrial", "back lot", "trash", "ho details", "scrap metal",
           "manufacturing"],
          _x("HO Scale Dumpsters and Scrap Hoppers 4 pc Factory Back Lot Details 1:87", "detail parts",
             "Modern (1960s-present)", "Green, Blue")),
]
