"""Fine-detail series: ship and maritime. Shipyard and marine parts shipped as loads (channel buoys, double
bottom hull blocks, a marine diesel and its reverse-reduction gear, a rudder and tailshaft, Kort nozzles, an
anchor windlass and mooring winch, a towboat pilothouse and stacks, Scotch marine boilers, a dredge cutterhead
and pontoon pipe), waterfront scenery (a dockside whirley crane, range light towers, a fish house on pilings)
and waterfront detail packs. For the 0.2 mm nozzle at 0.10 mm layers on the H2C.

Not repeated from the rest of the catalogue: the ship propeller load, the anchor and chain load, the boat pier
and floating dock, the lighthouse keeper's house."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .kit import (S2, B, Bc, C, CX, CY, D, EPS, U, ball, band_x, bar, bolt_faces_x, bolt_faces_y, bolts_line, bolts_ring,
                  crate, door_x, door_y, drum, ext_x, ext_y, ext_z, flange_x, ft, girth_x, girth_z, grating, handrail,
                  handwheel_z, hcyl_x, hcyl_y, hexz, keel_cs, ladder, lattice_tower, louvres_x, louvres_y, nameplate_x,
                  nameplate_y, pallet, place, rev, rev_x, ring_z, rivet_row, rod, tank_x, timber, timber_y, tire_flat,
                  truss_plane)
from .base import _p, car, entry, piece as solid, put


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


MOD = "Transition / Modern (1950s-present)"
ALL = "Steam / Modern (1900s-present)"
STEAM = "Steam / Transition (1890s-1950s)"
WOOD = "Cocoa Brown"


@solid
def blocking_y(W=30.0, s=2.0, h=1.6):
    return timber_y(-W / 2, W / 2, 0, 0, s, h)


def plank_base(x0, y0, x1, y1, h=1.4, pitch=2.2, along="y"):
    """A planked timber base on the plate: the boards' joints cut 0.15 mm into its top, the plank ends checked."""
    m = B(x0, y0, 0, x1, y1, h)
    cuts = []
    if along == "y":
        cuts = [B(x - 0.1, y0 - 1, h - 0.15, x + 0.1, y1 + 1, h + 1) for x in np.arange(x0 + pitch, x1 - 0.5, pitch)]
    else:
        cuts = [B(x0 - 1, y - 0.1, h - 0.15, x1 + 1, y + 0.1, h + 1) for y in np.arange(y0 + pitch, y1 - 0.5, pitch)]
    return D(m, cuts)


SEG = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc",
       "8": "abcdefg", "9": "abcdfg"}


def digits_y(text, x, y, z, h=2.6, out=-1, t=0.2, w=0.4):
    """Raised seven-segment numerals on a wall at y facing out (-1: -y), centred on x, bottom at z."""
    dw = h * 0.55
    ms = []
    n = len(text)
    for i, ch in enumerate(text):
        x0 = x + (i - (n - 1) / 2) * (dw + w * 2.2) - dw / 2
        hz = h / 2
        segs = {"a": (x0, z + h - w, x0 + dw, z + h), "d": (x0, z, x0 + dw, z + w), "g": (x0, z + hz - w / 2, x0 + dw, z + hz + w / 2),
                "f": (x0, z + hz, x0 + w, z + h), "e": (x0, z, x0 + w, z + hz), "b": (x0 + dw - w, z + hz, x0 + dw, z + h),
                "c": (x0 + dw - w, z, x0 + dw, z + hz)}
        for s in SEG[ch]:
            xa, za, xb, zb = segs[s]
            ms.append(B(xa, y - out * EPS, za, xb, y + out * t, zb))
    return U(ms)


# ================================================================== 1. channel buoys
def _buoy_common(R, zb, top, number):
    ms = [plank_base(-R - 1.2, -R - 1.2, R + 1.2, R + 1.2, zb)]
    ms.append(girth_z(0, 0, zb + 8.0, R, 1.1, 0.45))                     # the fender band
    for z in (zb + 4.4, zb + 12.0):                                        # weld seams
        ms.append(girth_z(0, 0, z, R, 0.3, 0.12))
    ms.append(B(-2.8, -R - 0.3, zb + 2.0, 2.8, -R + 1.0, zb + 6.6))      # the number board and its numerals
    ms.append(digits_y(number, 0.0, -R - 0.3, zb + 2.8, 3.0, -1, 0.2, 0.45))
    for a in (math.pi * 0.25, math.pi * 0.75):                             # retroreflective strips
        ms.append(B(-0.8, -R - 0.2, zb + 9.2, 0.8, -R + 1.0, top - 0.6).rotate([0, 0, math.degrees(a) + 90]))
    ms.append(Bc(0, R - 0.4, zb - EPS, 2.4, 1.8, 3.4))                    # the mooring bail pad at the foot
    ms.append(D(B(-0.4, R, zb - EPS, 0.4, R + 1.1, zb + 3.0), CX(-1, 1, R + 0.6, zb + 1.9, 0.4, 12)))
    return ms


@solid
def nun_buoy(R=10.0, number="4"):
    """A red nun buoy standing on its planked shipping base: the knuckled bottom, the body with its fender band and
    weld seams, the cone to the lifting eye, three lifting lugs on the shoulder, the number board with its numerals,
    the reflective strips, the mooring bail pad at the foot."""
    zb = 1.4
    top = zb + 26.0
    ms = [rev([(0, zb - EPS), (R - 1.8, zb - EPS), (R, zb + 1.8), (R, zb + 13.0), (2.4, top), (0, top)], 72)]
    ms += _buoy_common(R, zb, zb + 13.0, number)
    ms.append(C(0, 0, top - EPS, top + 0.4, 2.6, 32))
    ms.append(D(B(-1.7, -0.35, top + 0.4 - EPS, 1.7, 0.35, top + 3.2), CY(-1, 1, 0, top + 2.1, 0.6, 16)))
    for a in (0, 120, 240):
        lug = D(ext_y([(R - 2.6, zb + 13.0), (R - 0.4, zb + 13.0), (R - 0.4, zb + 14.4), (R - 1.4, zb + 16.6), (R - 2.6, zb + 16.6)],
                      -0.3, 0.3), CY(-1, 1, R - 1.5, zb + 15.0, 0.45, 12))
        ms.append(lug.rotate([0, 0, a + 30]))
    return U(ms)


@solid
def can_buoy(R=10.0, number="3"):
    """A green can buoy on its planked base: the knuckled bottom, the body with fender band and seams, the flat top
    with its coaming ring, the bolted manhole and three lifting eyes, the number board, strips and mooring bail."""
    zb = 1.4
    top = zb + 19.8
    ms = [rev([(0, zb - EPS), (R - 1.8, zb - EPS), (R, zb + 1.8), (R, top - 0.8), (R - 0.8, top), (0, top)], 72)]
    ms += _buoy_common(R, zb, top, number)
    ms.append(ring_z(0, 0, top - EPS, top + 0.6, R - 0.8, R - 1.4, 72))
    ms.append(C(0, 0, top - EPS, top + 0.35, 3.0, 40))
    ms.append(bolts_ring(0, 0, top + 0.35, 2.4, 10, 0.25, 0.2))
    ms.append(C(0, 0, top + 0.35 - EPS, top + 0.7, 0.9, 16))
    for a in (90, 210, 330):
        eye = D(ext_y([(-1.3, top - EPS), (1.3, top - EPS), (0.8, top + 2.4), (-0.8, top + 2.4)], -0.3, 0.3),
                CY(-1, 1, 0, top + 1.5, 0.45, 12))
        ms.append(eye.translate([R - 4.0, 0, 0]).rotate([0, 0, a]))
    return U(ms)


def scene_buoys():
    s, zd, L = car(40.0)
    xs = np.linspace(20.0, L - 20.0, 4)
    for i, x in enumerate(xs):
        if i % 2 == 0:
            put(s, nun_buoy(), WOOD, (1.4, "Red"), x, 0, zd)
        else:
            put(s, can_buoy(), WOOD, (1.4, "Bambu Green"), x, 0, zd)
    return s


# ================================================================== 2. double bottom hull block
@solid
def hull_block(L=64.0, W=31.0, H=11.0, side=27.0):
    """A ship's double bottom and bilge block as it leaves the panel line, cut at the centreline: the bottom shell,
    the bilge turned up into the side shell, the floors and side girders with their lightening holes showing in the
    open ends, the tank top with bolted manholes, padeyes and air pipe stubs, the side frames with their bracket
    toes, a side stringer on 45 degree brackets, the shell's raised weld seams and draught marks."""
    t = 0.8
    yb = W / 2 - 6.0                                        # where the bilge starts
    outer = [(-W / 2, 0), (yb, 0), (W / 2 - 1.8, 4.2), (W / 2, 7.0), (W / 2, side), (W / 2 - t, side),
             (W / 2 - t, 7.2), (W / 2 - 1.8 - t * 0.7, 4.6), (yb - t * 0.4, t), (-W / 2, t)]
    ms = [ext_x(outer, 0, L)]
    ms.append(ext_x([(-W / 2, H - t), (W / 2 - t + EPS, H - t), (W / 2 - t + EPS, H), (-W / 2, H)], 0, L))   # tank top
    ms.append(B(0, -W / 2, 0, L, -W / 2 + 1.0, H))                               # centre girder
    floors = np.arange(2.5, L - 2.0, 5.0)
    for x in floors:                                                               # plate floors with lightening holes
        fl = ext_x([(-W / 2, 0), (yb, 0), (W / 2 - 1.8, 4.2), (W / 2 - t + EPS, 7.0), (W / 2 - t + EPS, H), (-W / 2, H)], x - 0.4, x + 0.4)
        holes = [ext_x([(y - 1.4, 3.0), (y + 1.4, 3.0), (y + 1.4, 6.4), (y, 7.8), (y - 1.4, 6.4)], x - 1, x + 1)
                 for y in np.linspace(-W / 2 + 4.0, yb - 1.0, 4)]
        ms.append(D(fl, holes))
    for y in np.linspace(-W / 2 + 6.2, yb - 3.5, 2):                              # side girders
        g = B(0, y - 0.4, 0, L, y + 0.4, H)
        g = D(g, [ext_y([(x - 1.2, 3.0), (x + 1.2, 3.0), (x + 1.2, 6.0), (x, 7.4), (x - 1.2, 6.0)], y - 1, y + 1) for x in floors[:-1] + 2.5])
        ms.append(g)
    for x in floors:                                                               # side frames and bracket toes
        ms.append(B(x - 0.3, W / 2 - t - 1.4, H - EPS, x + 0.3, W / 2 - t + EPS, side))
        ms.append(ext_x([(W / 2 - t + EPS, H - EPS), (W / 2 - t - 4.0, H - EPS), (W / 2 - t - 1.4, H + 2.6), (W / 2 - t + EPS, H + 2.6)],
                        x - 0.3, x + 0.3))
    ms.append(ext_x([(W / 2 - t + EPS, 19.0), (W / 2 - t - 3.4, 19.0), (W / 2 - t - 3.4, 19.6), (W / 2 - t + EPS, 19.6)], 0, L))
    for x in floors:
        ms.append(ext_x([(W / 2 - t + EPS, 15.5), (W / 2 - t + EPS, 19.0 + EPS), (W / 2 - t - 3.4, 19.0 + EPS)], x - 0.25, x + 0.25))
    for x in (12.0, L - 12.0):                                                     # bolted manholes on the tank top
        for y in (-W / 2 + 6.0, -W / 2 + 15.0):
            mh = ext_z([(x + 2.0 * math.cos(a), y + 1.3 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28)[:-1]], H - EPS, 0.4)
            ms.append(mh)
            ms.append(U([hexz(x + 1.6 * math.cos(a), y + 0.95 * math.sin(a), H + 0.4, 0.2, 0.18) for a in np.linspace(0, 2 * math.pi, 11)[:-1]]))
    for x in (6.0, L - 6.0):                                                       # lifting padeyes
        for y in (-W / 2 + 3.0, W / 2 - 6.0):
            ms.append(D(ext_y([(x - 1.6, H - EPS), (x + 1.6, H - EPS), (x + 0.9, H + 2.6), (x - 0.9, H + 2.6)], y - 0.35, y + 0.35),
                        CY(y - 1, y + 1, x, H + 1.7, 0.5, 12)))
            ms.append(B(x - 0.35, y - 1.4, H - EPS, x + 0.35, y + 1.4, H + 1.2))
    for x in (L / 2 - 8.0, L / 2 + 8.0):                                           # air pipe stubs
        ms.append(C(x, W / 2 - 4.0, H - EPS, H + 3.4, 0.7, 16))
        ms.append(C(x, W / 2 - 4.0, H + 3.0, H + 3.4, 1.0, 16))
    for x in np.arange(0.0, L, 21.0)[1:]:                                          # shell butts (raised seams)
        ms.append(B(x - 0.15, W / 2 - EPS, 7.0, x + 0.15, W / 2 + 0.12, side))
    ms.append(B(0, W / 2 - EPS, 16.0 - 0.15, L, W / 2 + 0.12, 16.0 + 0.15))        # the side shell seam
    for i, z in enumerate((9.0, 12.5)):                                            # draught marks at the aft end
        ms.append(digits_y(str(4 + i * 2), 4.0, W / 2, z, 1.8, 1, 0.15, 0.35))
        ms.append(B(1.6, W / 2 - EPS, z - 0.2, 2.4, W / 2 + 0.15, z))
    m = U(ms)
    return m


def scene_hullblock():
    s, zd, L = car(40.0)
    for x in (8.0, 34.0, 62.0, 78.0, 106.0, 132.0):
        put(s, blocking_y(30.0), WOOD, None, x, 0, zd)
    put(s, hull_block(), "Maroon Red", None, L / 2 - 34.0, 0, zd + 1.6)
    put(s, hull_block(), "Maroon Red", None, L / 2 + 34.0, 0, zd + 1.6, rz=180)
    return s


# ================================================================== 3. marine diesel and reverse-reduction gear
@solid
def marine_diesel(L=76.0, n=8):
    """A medium-speed inline eight marine diesel on its shipping skid: the bedplate with its holding-down flange and
    bolts, the crankcase with eight doors and their relief valves, the camshaft ledge carrying the fuel pumps and
    their pipes up to the heads, the entablature, eight cylinder heads under bolted rocker covers with indicator
    cocks, the lagged exhaust manifold and its branches, the turbocharger and its air silencer on the charge air
    cooler at the free end, the flywheel and turning gear at the drive end, lube oil filters, lifting lugs."""
    zs = 1.6
    ms = [plank_base(-16.0, -14.0, L + 6.0, 14.0, zs, 2.4, "y")]
    ms.append(ext_x([(-8.0, zs - EPS), (8.0, zs - EPS), (10.0, zs + 2.0), (10.0, zs + 3.4), (-10.0, zs + 3.4), (-10.0, zs + 2.0)], 0, L))
    for o in (-1, 1):
        ms.append(bolts_line((2.0, o * 9.2), (L - 2.0, o * 9.2), 13, zs + 3.4, 0.28, 0.2))
    zc = zs + 3.4
    ms.append(ext_x([(-10.0, zc - EPS), (10.0, zc - EPS), (10.0, zc + 11.0), (-8.5, zc + 11.0), (-10.0, zc + 9.0)], 0, L))
    pitch = (L - 6.0) / n
    xs = [3.0 + pitch * (i + 0.5) for i in range(n)]
    for x in xs:                                                            # crankcase doors and relief valves
        for o in (-1, 1):
            y = o * 10.0
            ms.append(B(x - 3.0, min(y, y + o * 0.3), zc + 2.2, x + 3.0, max(y, y + o * 0.3), zc + 6.8))
            ms.append(B(x - 0.7, min(y, y + o * 0.8), zc + 4.0, x + 0.7, max(y, y + o * 0.8), zc + 5.2))
            for dx in (-2.4, 2.4):
                for zz in (zc + 2.6, zc + 6.4):
                    ms.append(B(x + dx - 0.2, min(y, y + o * 0.5), zz - 0.2, x + dx + 0.2, max(y, y + o * 0.5), zz + 0.2))
    ze = zc + 11.0
    ms.append(ext_x([(-11.6, ze - 2.4), (-10.0 + EPS, ze - 4.0), (-10.0 + EPS, ze), (-11.6, ze)], 0, L))   # camshaft ledge (45 deg)
    ms.append(B(1.0, -7.5, ze - EPS, L - 1.0, 7.5, ze + 6.0))             # entablature
    for x in xs[:-1]:
        ms.append(B(x + pitch / 2 - 0.4, -7.9, ze - EPS, x + pitch / 2 + 0.4, 7.9, ze + 6.0))
    zh = ze + 6.0
    for x in xs:
        ms.append(Bc(x, 0, zh - EPS, pitch - 0.8, 13.0, 3.4))              # cylinder head
        ms.append(Bc(x, 0, zh + 3.4 - EPS, pitch - 2.6, 8.4, 1.6))          # rocker cover
        ms.append(Bc(x, 0, zh + 5.0 - EPS, pitch - 3.6, 6.0, 0.4))
        for dx in (-(pitch - 3.4) / 2, (pitch - 3.4) / 2):
            for dy in (-3.6, 3.6):
                ms.append(hexz(x + dx, dy, zh + 5.0, 0.25, 0.2))
        ms.append(C(x + pitch / 2 - 1.6, -5.4, zh + 3.4 - EPS, zh + 5.2, 0.35, 10))   # indicator cock
        ms.append(C(x + pitch / 2 - 1.6, -5.4, zh + 5.2 - EPS, zh + 5.6, 0.6, 10))
        ms.append(Bc(x, -12.6, ze - 2.4 - EPS, 3.0, 2.4, 4.4))             # fuel pump on the ledge
        ms.append(C(x, -12.6, ze + 2.0 - EPS, ze + 3.0, 0.8, 12))
        ms.append(bar((x, -12.6, ze + 2.6), (x, -6.6, zh + 1.6), 0.45))    # fuel pipe up to the head
        ms.append(B(x - 1.2, 6.4, zh + 0.6, x + 1.2, 8.6, zh + 2.6))       # exhaust branch
    zx = zh + 1.6
    ms.append(hcyl_x(1.0, L - 2.0, 10.0, zx, 2.2, ze - EPS))                   # lagged exhaust manifold on its brackets
    for x in xs:
        ms.append(B(x - 0.5, 7.5 - EPS, ze + 1.0, x + 0.5, 10.5, zx - 1.4))
        ms.append(ext_x([(7.5 - EPS, ze + 1.0), (9.4, ze + 1.0 + 1.9), (7.5 - EPS, ze + 1.0 + 1.9)], x - 0.5, x + 0.5))
    ms = [m.trim_by_plane((0, 0, 1), 0.0) for m in ms]
    # free end: charge air cooler, turbocharger, air silencer
    ms.append(B(-12.0, -9.0, zs - EPS, 0.0 + EPS, 12.4, zh - 1.0))
    ms.append(louvres_x(-7.5, 7.5, zs + 3.0, zh - 4.0, -12.0, -1, 0.7))
    zt = zh + 3.2
    ms.append(Bc(-7.0, -0.9, zh - 1.0 - EPS, 7.6, 19.0, 1.6))
    ms.append(hcyl_y(1.2, 8.6, -7.0, zt, 3.4, zh + 0.6 - EPS))              # turbine housing
    ms.append(hcyl_y(-1.8, 1.4, -7.0, zt, 1.9, zh + 0.6 - EPS))             # bearing housing
    ms.append(hcyl_y(-6.4, -1.6, -7.0, zt, 3.0, zh + 0.6 - EPS))            # compressor
    ms.append(hcyl_y(-10.4, -6.2, -7.0, zt, 3.8, zh + 0.6 - EPS))           # air silencer
    for y in np.arange(-10.0, -6.4, 0.6):
        ms.append(girth_x(-7.0, 0, 0, 0.1).translate([0, 0, 0]) if False else hcyl_y(y, y + 0.25, -7.0, zt, 3.95, zh + 0.6 - EPS))
    ms.append(C(-7.0, 4.8, zt + 2.6, zt + 6.0, 1.6, 24))                    # exhaust outlet and flange
    ms.append(C(-7.0, 4.8, zt + 6.0 - EPS, zt + 6.6, 2.3, 24))
    ms.append(bolts_ring(-7.0, 4.8, zt + 6.6, 1.95, 8, 0.22, 0.18))
    ms.append(hcyl_x(-7.0, 1.2, 10.0, zx, 2.2, zh - 1.0 - EPS))             # manifold into the turbine
    # drive end: flywheel, turning gear, lube oil filters
    ms.append(hcyl_x(L - EPS, L + 3.4, 0, zs + 11.0, 10.4, zs - EPS))
    for a in np.linspace(0, 2 * math.pi, 49)[:-1]:
        if math.sin(a) > 0.05:
            ms.append(hcyl_x(L + 0.3, L + 3.1, 10.4 * math.cos(a), zs + 11.0 + 10.4 * math.sin(a), 0.3, None, 8))
    ms.append(B(L - 4.0, 6.0, zc + 10.0, L + 0.2, 10.0, zc + 13.0))
    for y in (-12.4, -15.0 + 2.6):
        pass
    for x in (L - 14.0, L - 9.0):
        ms.append(C(x, -12.0, zs - EPS, zs + 9.0, 1.5, 24))
        ms.append(C(x, -12.0, zs + 9.0 - EPS, zs + 9.6, 1.0, 16))
        ms.append(B(x - 0.4, -12.0, zs + 6.0, x + 0.4, -10.0 + EPS, zs + 7.0))
    for x in (6.0, L - 6.0):                                                # lifting lugs on the entablature
        for y in (-5.6, 5.6):
            ms.append(D(ext_y([(x - 1.4, zh - EPS), (x + 1.4, zh - EPS), (x + 0.8, zh + 2.2), (x - 0.8, zh + 2.2)], y - 0.3, y + 0.3),
                        CY(y - 1, y + 1, x, zh + 1.4, 0.45, 12)).translate([0, 0, 0]) if False else
                      B(x - 0.3, y - 0.3, zh - EPS, x + 0.3, y + 0.3, zh + 0.01))
    ms.append(nameplate_x(-12.0, -2.0, zh - 6.0, 4.0, 2.0, -1, 0.2))
    m = U(ms)
    return D(m, [D(CX(x - 0.2, x + 0.2, 10.0, zx, 2.6, 24), CX(x - 1, x + 1, 10.0, zx, 2.05, 24), B(x - 1, 0, 0, x + 1, 20, zx - 0.6))
                 for x in np.arange(4.0, L - 3.0, 6.0)])


@solid
def reduction_gear():
    """A marine reverse-reduction gearbox on its skid: the housing split at the shaft line with a bolted flange on
    45 degree undersides, the stiffening ribs, the input coupling high on one face and the output flange and thrust
    housing low on the other, inspection covers, the oil cooler along one side, breather, dipstick, lifting eyes."""
    zs = 1.6
    ms = [plank_base(-14.0, -13.0, 16.0, 13.0, zs, 2.4, "y")]
    ms.append(ext_y([(-11.0, zs - EPS), (11.0, zs - EPS), (11.0, zs + 1.4), (-11.0, zs + 1.4)], -11.0, 11.0))     # feet
    zb = zs + 1.4
    ms.append(B(-9.0, -9.0, zb - EPS, 9.0, 9.0, zb + 12.0))
    zf = zb + 12.0
    ms.append(ext_y([(-9.0, zf - 1.6), (-10.4, zf), (10.4, zf), (9.0, zf - 1.6)], -10.4, 10.4))
    ms.append(ext_x([(-9.0 + EPS, zf - 1.6), (-10.4, zf), (10.4, zf), (9.0 - EPS, zf - 1.6)], -10.4, 10.4))
    ms.append(B(-10.4, -10.4, zf - EPS, 10.4, 10.4, zf + 0.8))
    for t in np.linspace(-9.0, 9.0, 7):
        for o in (-1, 1):
            ms.append(hexz(t, o * 9.8, zf + 0.8, 0.25, 0.2))
            ms.append(hexz(o * 9.8, t, zf + 0.8, 0.25, 0.2))
    ms.append(ext_y([(-8.0, zf + 0.8 - EPS), (8.0, zf + 0.8 - EPS), (6.0, zf + 9.0), (-6.0, zf + 9.0)], -8.0, 8.0))   # upper half
    zt = zf + 9.0
    for x in (-3.0, 3.0):
        ms.append(Bc(x, 0, zt - EPS, 4.6, 10.0, 0.4))
        for dx in (-1.9, 1.9):
            for dy in (-4.4, 0.0, 4.4):
                ms.append(hexz(x + dx, dy, zt + 0.4, 0.2, 0.18))
    for y in (-9.0, 9.0):                                                    # ribs
        o = 1 if y > 0 else -1
        for x in (-5.0, 0.0, 5.0):
            ms.append(ext_x([(y - EPS * o, zb), (y + o * 1.2, zb), (y + o * 1.2, zf - 2.6), (y - EPS * o, zf - 1.4)], x - 0.3, x + 0.3))
    ms.append(ext_y([(-9.0 + EPS, zf - 5.0), (-14.0, zf), (-9.0 + EPS, zf)], -3.4, 3.4))   # input bearing bracket
    ms.append(hcyl_x(-12.4, -9.0 + EPS, 0, zf + 3.0, 2.4, zf - EPS))   # input shaft and coupling
    ms.append(hcyl_x(-13.6, -12.2, 0, zf + 3.0, 4.0, zf - EPS))
    ms.append(bolt_faces_x(-13.6, 0, zf + 3.0, 3.2, 8, -1))
    ms.append(hcyl_x(9.0 - EPS, 12.0, 0, zb + 6.0, 4.4, zs - EPS))            # thrust housing and output flange
    ms.append(hcyl_x(12.0 - EPS, 13.6, 0, zb + 6.0, 5.6, zs - EPS))
    ms.append(bolt_faces_x(13.6, 0, zb + 6.0, 4.6, 10, 1))
    ms.append(hcyl_x(-7.0, 7.0, -11.8, zb + 5.0, 1.8, zs - EPS))         # oil cooler with its end covers
    for x in (-7.4, 7.4):
        ms.append(hcyl_x(x - 0.4, x + 0.4, -11.8, zb + 5.0, 2.2, zs - EPS))
    ms.append(B(-1.2, -11.8, zb + 6.6, -0.4, -9.0 + EPS, zb + 7.4))
    ms.append(C(4.0, 4.0, zt - EPS, zt + 2.2, 0.6, 12))                       # breather
    ms.append(C(4.0, 4.0, zt + 2.2 - EPS, zt + 2.8, 1.1, 12))
    ms.append(C(-6.0, 6.5, zf + 0.8 - EPS, zf + 3.4, 0.3, 8))                   # dipstick
    for x in (-7.0, 7.0):
        ms.append(D(ext_x([(-2.6, zt - EPS), (2.6, zt - EPS), (1.6, zt + 2.6), (-1.6, zt + 2.6)], x - 0.35, x + 0.35),
                    CX(x - 1, x + 1, 0, zt + 1.6, 0.55, 12)).translate([-x, 5.0 if x > 0 else -5.0, 0]))
    ms.append(nameplate_y(0, -9.0, zb + 9.0, 4.0, 2.0, -1, 0.2))
    return U(ms)


def scene_marinediesel():
    s, zd, L = car(50.0)
    put(s, marine_diesel(), WOOD, (1.6, "Mistletoe Green"), L / 2 - 20.0, 0, zd)
    put(s, reduction_gear(), WOOD, (1.6, "Mistletoe Green"), L / 2 + 58.0, 0, zd)
    return s


# ================================================================== 4. rudder and tailshaft
def _foil(c, t, n=24):
    """(y, z) of the top half of a symmetric aerofoil, chord c along y from -0.3c to 0.7c, half-thickness t/2."""
    pts = []
    for i in range(n + 1):
        u = (1 - math.cos(math.pi * i / n)) / 2
        h = 5 * t * (0.2969 * math.sqrt(u) - 0.126 * u - 0.3516 * u ** 2 + 0.2843 * u ** 3 - 0.1036 * u ** 4)
        pts.append((-0.3 * c + u * c, max(h, 0.22)))
    return pts


def _blade_pts(x, c, t, zb, grow=0.0):
    """The section of a rudder blade standing on its leading edge at span station x: (x, y, z) points."""
    pts = []
    for u, h in _foil(c + 2 * grow, t):
        z = zb - 0.7 + u + 0.3 * (c + 2 * grow) - grow
        pts += [(x, h + grow, z), (x, -h - grow, z)]
    return pts


@solid
def rudder(span=62.0, c0=27.0, c1=21.0, t=4.8):
    """A semi-balanced ship's rudder standing on its leading edge in cradle saddles on a planked base, as it travels:
    the aerofoil blade tapering to the tip, the rounded tip cap, the stock out of the root with its bearing sleeve
    and coupling palm, the plating's raised weld seams on both faces, four zinc anodes, drain plugs, two lifting
    lugs on the trailing edge."""
    zb = 1.6

    def blade(grow=0.0):
        return M.hull_points(_blade_pts(0.0, c0, t, zb, grow) + _blade_pts(span, c1, t * c1 / c0, zb, grow))
    b = blade()
    ms = [plank_base(-17.0, -8.0, span + 3.0, 8.0, zb, 2.4, "y"), b]
    tip = [(span + 1.8, y * 0.6, zb + (z - zb) * 0.9) for _, y, z in _blade_pts(0, c1, t * c1 / c0, zb)]
    ms.append(M.hull_points(_blade_pts(span - EPS, c1, t * c1 / c0, zb) + tip))
    skin = D(blade(0.15), b)
    seams = [B(-1, -9, z - 0.18, span + 1, 9, z + 0.18) for z in (zb + c1 * 0.3, zb + c1 * 0.65)]
    seams += [B(x - 0.18, -9, 0, x + 0.18, 9, 40) for x in (span / 3, 2 * span / 3)]
    ms.append(skin ^ U(seams))
    for x in (8.0, span / 2, span - 8.0):                                     # cradle saddles hugging the blade
        ms.append(D(B(x - 1.2, -6.5, zb - EPS, x + 1.2, 6.5, zb + 5.0), b))
    zs_ = zb + c0 * 0.25
    ms.append(hcyl_x(-12.0, 0.0 + EPS, 0, zs_, 2.4, zb - EPS))                 # stock, bearing sleeve, palm
    ms.append(hcyl_x(-7.0, -4.0, 0, zs_, 2.9, zb - EPS))
    ms.append(hcyl_x(-14.6, -12.0 + EPS, 0, zs_, 4.6, zb - EPS))
    ms.append(bolt_faces_x(-14.6, 0, zs_, 3.6, 8, -1))
    for x, z in ((14.0, 0.45), (span - 16.0, 0.45), (22.0, 0.75), (span - 24.0, 0.72)):   # zinc anodes, both faces
        ms.append(D(blade(0.45), b) ^ Bc(x, 0, zb + c0 * z - 0.8, 4.0, 20, 1.6))
    for x in (6.0, span - 6.0):                                               # drain plugs
        ms.append(D(blade(0.25), b) ^ CY(-10, 10, x, zb + c0 * 0.55, 0.6, 16))
    for x in (span * 0.3, span * 0.7):                                        # lifting lugs on the trailing edge
        c = c0 + (c1 - c0) * x / span
        zt = zb - 0.7 + c
        ms.append(D(ext_y([(x - 1.6, zt - 1.6), (x + 1.6, zt - 1.6), (x + 1.0, zt + 1.8), (x - 1.0, zt + 1.8)], -0.35, 0.35),
                    CY(-1, 1, x, zt + 0.7, 0.5, 12)))
    return U(ms)


@solid
def tailshaft(L=96.0, R=1.75):
    """A propeller tailshaft in four V-cradles: the forged coupling flange with its bolt holes, the two bronze liners,
    the taper at the propeller end with its keyway, the thread and the propeller nut with its locking plate."""
    zb = 1.6
    zc = zb + R + 0.6
    xs = (4.0, L * 0.35, L * 0.65, L - 14.0)
    ms = [plank_base(-3.0, -6.0, L + 1.0, 6.0, 1.0, 2.4, "y")]
    ms += [timber_y(-6.0, 6.0, x, 1.0 - EPS, 2.2, zb - 1.0) for x in xs]
    for x in xs:
        ms.append(D(B(x - 1.1, -4.0, 1.0 - EPS, x + 1.1, 4.0, zc), ext_x([(-R * 1.6, zc + 0.6), (0, zc - R * 0.9), (R * 1.6, zc + 0.6)], x - 2, x + 2)))
    ms.append(hcyl_x(0.0, L - 12.0, 0, zc, R, 1.0 - EPS))
    for x0, x1 in ((L * 0.2, L * 0.3), (L * 0.72, L - 16.0)):                # liners
        ms.append(hcyl_x(x0, x1, 0, zc, R + 0.25, 1.0 - EPS))
    ms.append(rev_x([(0, 0), (R, 0), (R * 0.72, 8.0), (0, 8.0)], L - 12.0 - EPS, 0, zc, 40))   # taper
    ms.append(M.extrude(keel_cs(0, zc, R * 0.72, 1.0 - EPS), 7.0).transform(np.array([[0, 0, 1, L - 12.0], [1, 0, 0, 0], [0, 1, 0, 0]], float)))
    ms.append(hcyl_x(L - 4.0 - EPS, L - 1.0, 0, zc, R * 0.62, 1.0 - EPS))      # thread
    for x in np.arange(L - 3.8, L - 1.2, 0.4):
        ms.append(hcyl_x(x, x + 0.18, 0, zc, R * 0.62 + 0.12, 1.0 - EPS))
    ms.append(hcyl_x(L - 4.6, L - 2.4, 0, zc, R * 1.15, 1.0 - EPS, 6))          # nut (hex) and locking plate
    ms.append(B(L - 4.8, -0.3, zc + R * 0.9, L - 4.2, 0.3, zc + R * 1.5))
    fl = hcyl_x(-1.6, 0.0 + EPS, 0, zc, R * 2.6, 1.0 - EPS)                    # coupling flange
    fl = D(fl, [CX(-2, 1, R * 1.9 * math.cos(a), zc + R * 1.9 * math.sin(a), 0.4, 10) for a in np.linspace(0, 2 * math.pi, 9)[:-1]
                if math.sin(a) > -0.75])
    ms.append(fl)
    m = U(ms)
    return D(m, B(L - 10.5, -0.35, zc + R * 0.55, L - 6.5, 0.35, zc + R + 1))  # keyway in the taper


def scene_rudder():
    s, zd, L = car(53.0)
    put(s, rudder(), WOOD, (1.6, "Dark Red"), 46.0, 0, zd)
    put(s, tailshaft(), WOOD, (1.6, "Silver"), L - 54.0, 0, zd)
    return s


# ================================================================== 5. Kort nozzles
@solid
def kort_nozzle(Ri=12.0, Lz=12.6):
    """A towboat's Kort nozzle lying on its inlet on a planked base: the 19A-section duct (bulbous inlet, the throat,
    the straight outer skin tapering to a thin trailing edge), the stainless liner band at the throat, the headbox
    rising from the top of the duct with its bolted mounting flange and gussets, the outer ring seams, two lifting
    eyes on the trailing edge, zinc anodes and drain plugs."""
    zb = 1.4
    prof = [(Ri + 1.4, zb - EPS), (Ri + 2.9, zb - EPS), (Ri + 3.2, zb + 0.5), (Ri + 3.2, zb + 1.6), (Ri + 1.0, zb + Lz),
            (Ri + 0.4, zb + Lz), (Ri + 0.3, zb + 8.0), (Ri, zb + 3.0)]
    ms = [plank_base(-Ri - 4.2, -Ri - 4.2, Ri + 9.4, Ri + 4.2, zb, 2.2, "y"), rev(prof, 96)]
    ms.append(ring_z(0, 0, zb + 3.4, zb + 7.4, Ri + 0.05, Ri - 0.12, 96))       # the liner band at the throat
    for z in (zb + 4.0, zb + 8.2):                                              # outer ring seams
        r = Ri + 3.2 - (z - zb - 1.6) * 2.2 / (Lz - 1.6)
        ms.append(rev([(r - 0.3, z - 0.45), (r + 0.12, z - 0.12), (r + 0.12, z + 0.12), (r - 0.3, z + 0.3)], 96))
    hx0, hx1 = Ri + 2.0, Ri + 8.6                                               # headbox on its gussets
    ms.append(B(hx0, -2.6, zb - EPS, hx1, 2.6, zb + Lz - 1.0))
    ms.append(B(hx1 - EPS, -3.6, zb - EPS, hx1 + 0.8, 3.6, zb + Lz - 0.4))     # mounting flange
    for y in (-2.6, 0.0, 2.6):
        for z in (zb + 2.0, zb + 5.8, zb + 9.6):
            ms.append(B(hx1 + 0.8 - EPS, y - 0.25 - (0.35 if y > 0 else -0.35 if y < 0 else 0), z - 0.25,
                        hx1 + 1.0, y + 0.25 - (0.35 if y > 0 else -0.35 if y < 0 else 0), z + 0.25))
    for y in (-2.6, 2.6):
        o = 1 if y > 0 else -1
        ms.append(ext_x([(y, zb - EPS), (y + o * 2.4, zb - EPS), (y, zb + 5.0)], hx0 + 1.0, hx1 - 0.6))
    ms.append(Bc((hx0 + hx1) / 2, 0, zb + Lz - 1.0 - EPS, 3.6, 3.4, 0.4))
    ms.append(bolts_ring((hx0 + hx1) / 2, 0, zb + Lz - 0.6, 1.2, 6, 0.2, 0.18))
    for a in (100, 260):                                                        # lifting eyes on the trailing edge
        eye = D(ext_y([(Ri + 0.2, zb + Lz - EPS), (Ri + 1.2, zb + Lz - EPS), (Ri + 1.0, zb + Lz + 2.2), (Ri + 0.4, zb + Lz + 2.2)],
                      -0.9, 0.9), CX(Ri - 1, Ri + 3, 0, zb + Lz + 1.4, 0.45, 12))
        ms.append(eye.rotate([0, 0, a]))
    for a in (40, 140, 220, 320):                                               # zinc anodes on the outer skin
        r = Ri + 3.2 - 4.0 * 2.2 / (Lz - 1.6)
        ms.append(Bc(r - 0.4, 0, zb + 5.0, 1.6, 3.0, 2.2).rotate([0, 0, a]))
    for a in (170, 190):
        ms.append(C((Ri + 3.25) * math.cos(math.radians(a)), (Ri + 3.25) * math.sin(math.radians(a)), zb + 0.6, zb + 1.3, 0.35, 10)
                  if False else Bc(Ri + 3.2, 0, zb + 0.7, 0.4, 0.8, 0.6).rotate([0, 0, a]))
    return U(ms)


def scene_kortnozzle():
    s, zd, L = car(40.0)
    for i, x in enumerate(np.linspace(23.0, L - 23.0, 3)):
        put(s, kort_nozzle(), WOOD, (1.4, "Black"), x, 0, zd, rz=90 if i % 2 == 0 else -90)
    return s


# ================================================================== 6. anchor windlass and mooring winch
def _drum_x(x0, x1, z, r, base, seg=48):
    return hcyl_x(x0, x1, 0, z, r, base, seg)


def _warping_head(x0, x1, z, base, out=1):
    """A warping head (capstan barrel) along x: waisted barrel, flared outer lip; a keel under it."""
    L = x1 - x0
    prof = [(0, 0), (3.0, 0), (2.4, L * 0.5), (2.6, L * 0.85), (3.4, L), (0, L)]
    if out < 0:
        prof = [(0, 0), (3.4, 0), (2.6, L * 0.15), (2.4, L * 0.5), (3.0, L), (0, L)]
    m = rev_x(prof, x0, 0, z, 40)
    k = keel_cs(0, z, 2.4, base)
    return m + M.extrude(k, L).transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], float))


@solid
def windlass(L=56.0):
    """An electro-hydraulic anchor windlass on its bedplate and skid: the two wildcats with their chain whelps, the
    band brakes on their drums with the brake spindles and handwheels, the dog clutches and levers, the central
    gear case with the hydraulic motor and its pipes, the shaft bearings on 45 degree pedestals, the warping heads
    outboard, the chain stoppers with their bars and the spurling pipe bells ahead of each wildcat."""
    zs = 1.6
    zb = zs + 1.0
    zc = zb + 7.4                                                            # the shaft line
    ms = [plank_base(-L / 2 - 1.0, -12.0, L / 2 + 1.0, 12.0, zs, 2.4, "x"),
          B(-L / 2 + 5.0, -8.0, zs - EPS, L / 2 - 5.0, 8.0, zb)]
    ms.append(_drum_x(-L / 2 + 5.0, L / 2 - 5.0, zc, 1.0, zb - EPS))
    ms.append(B(-6.0, -6.0, zb - EPS, 6.0, 6.0, zc + 2.0))                    # gear case
    ms.append(hcyl_x(-6.0, 6.0, 0, zc + 2.0, 6.0, None).trim_by_plane((0, 0, 1), zc + 2.0 - EPS))
    for x in (-4.0, 0.0, 4.0):
        ms.append(girth_x(x, 0, zc + 2.0, 6.0, 0.5, 0.2).trim_by_plane((0, 0, 1), zc + 2.0))
    ms.append(C(0, -2.0, zc + 7.8, zc + 11.0, 2.0, 24))                       # hydraulic motor on top
    ms.append(C(0, -2.0, zc + 11.0 - EPS, zc + 11.6, 2.4, 24))
    for dx in (-1.2, 1.2):
        ms.append(bar((dx, -3.6, zc + 9.4), (dx, -6.6, zb + 0.2), 0.5))
    for o in (-1, 1):
        xw = o * 13.0                                                          # wildcat
        w = D(_drum_x(xw - 2.0, xw + 2.0, zc, 6.2, zb - EPS), _drum_x(xw - 0.9, xw + 0.9, zc, 7.0, None) - CX(xw - 1, xw + 1, 0, zc, 4.4, 48))
        ms.append(w)
        for a in np.linspace(0, 2 * math.pi, 7)[:-1]:                           # whelps
            if math.sin(a) > -0.5:
                ms.append(B(xw - 0.9, -0.5, 4.4, xw + 0.9, 0.5, 6.1).rotate([math.degrees(a) - 90, 0, 0]).translate([0, 0, zc])
                          if False else rod((xw - 0.9, 5.3 * math.cos(a), zc + 5.3 * math.sin(a)), (xw + 0.9, 5.3 * math.cos(a), zc + 5.3 * math.sin(a)), 0.5, 8))
        xd = o * 18.0                                                          # brake drum, band, spindle
        ms.append(_drum_x(xd - 1.6, xd + 1.6, zc, 5.0, zb - EPS))
        ms.append(_drum_x(xd - 1.3, xd + 1.3, zc, 5.3, zb - EPS))
        ms.append(B(xd - 0.8, 5.0, zb - EPS, xd + 0.8, 7.4, zc + 4.0))
        ms.append(C(xd, 6.2, zc + 4.0 - EPS, zc + 8.0, 0.4, 10))
        ms.append(handwheel_z(xd, 6.2, zc + 8.0, 1.4, 0.4))
        xb = o * 22.0                                                          # end bearing pedestal
        ms.append(ext_x([(-3.0, zb - EPS), (3.0, zb - EPS), (2.0, zc), (-2.0, zc)], xb - 1.2, xb + 1.2))
        ms.append(hcyl_x(xb - 1.2, xb + 1.2, 0, zc, 2.0, zb - EPS))
        ms.append(_warping_head(min(xb + o * 1.2, xb + o * 6.4), max(xb + o * 1.2, xb + o * 6.4), zc, zb - EPS, o))
        xk = o * 7.6                                                           # clutch and lever
        ms.append(_drum_x(xk - 0.9, xk + 0.9, zc, 2.0, zb - EPS))
        ms.append(bar((xk, -2.0, zc + 1.0), (xk - o * 1.6, -5.6, zc + 6.0), 0.5))
        ms.append(C(xk - o * 1.6, -5.6, zc + 6.0, zc + 7.0, 0.5, 10))
        ms.append(B(xk - 0.5, -2.4, zb - EPS, xk + 0.5, -1.6, zc + 1.2))
        # chain stopper and spurling pipe bell ahead of the wildcat (on the -y side)
        ms.append(B(xw - 2.4, -11.6, zs - EPS, xw + 2.4, -7.2, zs + 2.4))
        ms.append(D(B(xw - 1.6, -11.2, zs + 2.4 - EPS, xw + 1.6, -7.6, zs + 4.2), B(xw - 0.6, -12, zs + 3.0, xw + 0.6, -7, zs + 5)))
        ms.append(B(xw - 1.6, -10.0, zs + 4.2 - EPS, xw + 1.6, -9.4, zs + 4.6))
        ms.append(ring_z(xw, 9.4, zs - EPS, zs + 2.2, 2.4, 1.4, 32))
    for x in np.linspace(-L / 2 + 6.0, L / 2 - 6.0, 6):
        for y in (-7.4, 7.4):
            ms.append(hexz(x, y, zb, 0.3, 0.2))
    ms.append(nameplate_y(0, -6.0, zb + 4.0, 3.0, 1.6, -1, 0.2))
    return U(ms)


@solid
def mooring_winch(L=46.0):
    """A mooring winch on its bedplate and skid: the barrel wound with mooring wire (each wrap showing), its two
    flanges, the band brake round one flange drum with its spindle and handwheel, the gear case and motor, the
    warping head outboard, the bearing pedestals."""
    zs = 1.6
    zb = zs + 1.0
    zc = zb + 7.0
    ms = [plank_base(-L / 2 - 1.0, -11.0, L / 2 + 1.0, 11.0, zs, 2.4, "x"),
          B(-L / 2 + 3.0, -7.0, zs - EPS, L / 2 - 4.0, 7.0, zb)]
    ms.append(_drum_x(-L / 2 + 3.0, L / 2 - 4.0, zc, 1.0, zb - EPS))
    x0, x1 = -14.0, 6.0
    ms.append(_drum_x(x0, x1, zc, 4.0, zb - EPS))                              # barrel
    for x in np.arange(x0 + 0.45, x1 - 0.2, 0.5):                              # wire wraps
        ms.append(_drum_x(x - 0.2, x + 0.2, zc, 4.35, zb - EPS, 32))
    for x in (x0, x1):
        ms.append(_drum_x(x - 0.6, x + 0.6, zc, 6.6, zb - EPS))
    ms.append(_drum_x(x1 + 0.6 - EPS, x1 + 3.2, zc, 6.0, zb - EPS))            # brake drum and band
    ms.append(_drum_x(x1 + 0.9, x1 + 2.9, zc, 6.3, zb - EPS))
    ms.append(B(x1 + 1.2, 6.3, zb - EPS, x1 + 2.6, 8.6, zc + 4.0))
    ms.append(C(x1 + 1.9, 7.4, zc + 4.0 - EPS, zc + 7.6, 0.4, 10))
    ms.append(handwheel_z(x1 + 1.9, 7.4, zc + 7.6, 1.4, 0.4))
    ms.append(B(x1 + 4.0, -6.0, zb - EPS, x1 + 14.0, 6.0, zc + 3.0))          # gear case and motor
    ms.append(hcyl_x(x1 + 4.0, x1 + 14.0, 0, zc + 3.0, 6.0, None).trim_by_plane((0, 0, 1), zc + 3.0 - EPS))
    ms.append(hcyl_x(x1 + 14.0 - EPS, x1 + 20.0, 0, zc - 1.0, 3.6, zb - EPS))
    for x in np.arange(x1 + 14.8, x1 + 19.6, 0.8):
        ms.append(hcyl_x(x, x + 0.3, 0, zc - 1.0, 3.9, zb - EPS, 32))
    ms.append(Bc(x1 + 17.0, 0, zc + 2.6 - EPS, 2.4, 2.4, 1.4))
    xb = x0 - 3.0
    ms.append(ext_x([(-3.0, zb - EPS), (3.0, zb - EPS), (2.0, zc), (-2.0, zc)], xb - 1.2, xb + 1.2))
    ms.append(hcyl_x(xb - 1.2, xb + 1.2, 0, zc, 2.0, zb - EPS))
    ms.append(_warping_head(xb - 7.0, xb - 1.2, zc, zb - EPS, -1))
    for x in np.linspace(-L / 2 + 4.0, L / 2 - 5.0, 5):
        for y in (-6.4, 6.4):
            ms.append(hexz(x, y, zb, 0.3, 0.2))
    return U(ms)


def scene_windlass():
    s, zd, L = car(40.0)
    put(s, windlass(), WOOD, (1.6, "Marine Blue"), 38.0, 0, zd)
    put(s, mooring_winch(), WOOD, (1.6, "Marine Blue"), L - 34.0, 0, zd)
    return s


# ================================================================== 7. towboat pilothouse and stacks
def _window_y(x0, x1, z0, z1, y, out=-1, mull=0.0):
    """A pilothouse window on a wall at y: the opening sunk 0.4 mm, a raised frame 0.25 mm proud round it."""
    sink = B(x0, y - out * 0.4, z0, x1, y + out * 1.0, z1)
    frame = D(B(x0 - 0.35, y - out * EPS, z0 - 0.35, x1 + 0.35, y + out * 0.25, z1 + 0.35), B(x0, y - 1, z0, x1, y + 1, z1))
    return sink, frame


@solid
def pilothouse(L=36.0, W=30.0, H=24.0):
    """A towboat pilothouse module on its deck plate, for the shipyard: the wheelhouse with raked windows across the
    front and round the sides, the wraparound visor on a 45 degree soffit, side doors with portholes and the deck
    beside them, the roof with its drip rim, railing, radar scanner on its pedestal, twin searchlights, air horn,
    sidelight boards, gooseneck vents and lifting padeyes, the folded mast lying aft, and the ladder up the back."""
    zd = 1.6
    zs = zd + 9.0                                         # window sill (the colour change)
    ms = [B(-2.0, -W / 2 - 0.6, 0, L + 3.0, W / 2 + 0.6, zd)]
    for x in np.arange(0.0, L + 2.0, 3.0):
        ms.append(B(x, -W / 2 - 0.6, zd - EPS, x + 0.3, W / 2 + 0.6, zd + 0.15))
    rake = 2.0
    body = M.hull_points([(x, y, z) for y in (-W / 2 + 2.0, W / 2 - 2.0) for x, z in ((0, zd), (L, zd), (L, zs), (L + rake, zd + H), (0, zd + H), (0, zd))])
    ms.append(body)
    sinks, frames = [], []
    for y0, o in ((-W / 2 + 2.0, -1), (W / 2 - 2.0, 1)):                          # side windows and doors
        for x in (L - 9.5, L - 4.5):
            s_, f_ = _window_y(x, x + 3.8, zs + 1.0, zd + H - 2.6, y0, o)
            sinks.append(s_)
            frames.append(f_)
        ms.append(door_y(6.0, 11.0, zd, zd + 18.0, y0, o))
        ms.append(D(CY(min(y0, y0 + o * 0.35), max(y0, y0 + o * 0.35), 8.5, zd + 13.6, 1.3, 24), CY(y0 - 1, y0 + 1, 8.5, zd + 13.6, 0.8, 20)))
        for x in (16.0, 21.0):                                                        # portholes on the lower wall
            ms.append(D(CY(min(y0, y0 + o * 0.35), max(y0, y0 + o * 0.35), x, zd + 13.0, 1.1, 24), CY(y0 - 1, y0 + 1, x, zd + 13.0, 0.7, 20)))
            sinks.append(CY(y0 - 0.3, y0 + 0.3, x, zd + 13.0, 0.7, 20))
    for i in range(5):                                                               # raked front windows
        y0 = -W / 2 + 2.6 + i * (W - 5.2) / 5
        y1 = y0 + (W - 5.2) / 5 - 0.8
        zz0, zz1 = zs + 1.0, zd + H - 2.6
        t0, t1 = (zz0 - zs) / (H - 9.0) * rake, (zz1 - zs) / (H - 9.0) * rake
        sinks.append(M.hull_points([(L + t - 0.4, y, z) for y in (y0, y1) for t, z in ((t0, zz0), (t1, zz1))] +
                                   [(L + t + 1.0, y, z) for y in (y0, y1) for t, z in ((t0, zz0), (t1, zz1))]))
        frames.append(D(M.hull_points([(L + t - EPS, y, z) for y in (y0 - 0.35, y1 + 0.35) for t, z in ((t0 - 0.03, zz0 - 0.35), (t1 + 0.03, zz1 + 0.35))] +
                                      [(L + t + 0.25, y, z) for y in (y0 - 0.35, y1 + 0.35) for t, z in ((t0 - 0.03, zz0 - 0.35), (t1 + 0.03, zz1 + 0.35))]),
                        M.hull_points([(L + t - 1, y, z) for y in (y0, y1) for t, z in ((t0, zz0), (t1, zz1))] +
                                      [(L + t + 2, y, z) for y in (y0, y1) for t, z in ((t0, zz0), (t1, zz1))])))
    zr = zd + H
    ms.append(M.hull_points([(x, y, z) for y in (-W / 2 + 0.4, W / 2 - 0.4) for x, z in
                             ((-0.4, zr), (L + rake + 1.8, zr), (L + rake + 1.8, zr + 0.8), (-0.4, zr + 0.8))] +
                            [(x, y, zr - 1.6) for y in (-W / 2 + 2.0, W / 2 - 2.0) for x in (0.0, L + rake - 0.1)]))   # roof and visor
    ms.append(D(B(-0.4, -W / 2 + 0.4, zr + 0.8 - EPS, L + rake + 1.8, W / 2 - 0.4, zr + 1.2),
                B(0.2, -W / 2 + 1.0, zr + 0.6, L + rake + 1.2, W / 2 - 1.0, zr + 2.0)))      # drip rim
    for y in (-W / 2 + 2.0, W / 2 - 2.0):                                            # wipers over the front glass
        pass
    ms.append(handrail([(1.0, -W / 2 + 1.4, zr + 0.8), (L - 8.0, -W / 2 + 1.4, zr + 0.8)], ft(2.6), 6.0))
    ms.append(handrail([(1.0, W / 2 - 1.4, zr + 0.8), (L - 8.0, W / 2 - 1.4, zr + 0.8)], ft(2.6), 6.0))
    xr = L - 12.0                                                                    # radar
    ms.append(C(xr, 0, zr + 0.8 - EPS, zr + 4.6, 0.9, 16))
    ms.append(Bc(xr, 0, zr + 4.6 - EPS, 2.4, 2.0, 1.4))
    ms.append(B(xr - 0.6, -7.0, zr + 6.0 - EPS, xr + 0.6, 7.0, zr + 7.0))
    for y in (-5.0, 5.0):                                                            # searchlights
        ms.append(C(L - 3.0, y, zr + 0.8 - EPS, zr + 2.6, 0.5, 12))
        ms.append(hcyl_x(L - 4.4, L - 1.4, y, zr + 3.6, 1.2, zr + 2.4 - EPS, 24))
        ms.append(hcyl_x(L - 1.6, L - 1.2, y, zr + 3.6, 1.35, zr + 0.8 - EPS, 24))
    ms.append(C(L - 6.0, 0, zr + 0.8 - EPS, zr + 2.4, 0.4, 10))                       # air horn
    ms.append(hcyl_x(L - 7.0, L - 4.0, 0, zr + 2.6, 0.5, zr + 2.0, 16))
    ms.append(rev_x([(0, 0), (0.5, 0), (1.0, 1.2), (0, 1.2)], L - 4.0 - EPS, 0, zr + 2.6, 16))
    for y, o in ((-W / 2 + 0.6, -1), (W / 2 - 0.6, 1)):                               # sidelight boards
        ms.append(B(L - 6.0, y - 0.25, zr + 0.8 - EPS, L - 2.0, y + 0.25, zr + 3.6))
        ms.append(B(L - 2.0 - EPS, y - 1.6, zr + 0.8 - EPS, L - 1.5, y + 1.6, zr + 3.6))
    for x, y in ((4.0, -8.0), (4.0, 8.0)):                                            # gooseneck vents
        ms.append(C(x, y, zr + 0.8 - EPS, zr + 3.6, 0.8, 16))
        ms.append(hcyl_x(x - 1.8, x + 0.2, y, zr + 3.6, 0.8, zr + 2.8, 16))
    for x in (2.0, L - 2.0):                                                          # lifting padeyes
        for y in (-W / 2 + 4.0, W / 2 - 4.0):
            ms.append(D(ext_x([(y - 1.2, zr + 0.8 - EPS), (y + 1.2, zr + 0.8 - EPS), (y + 0.7, zr + 2.8), (y - 0.7, zr + 2.8)], x - 0.3, x + 0.3),
                        CX(x - 1, x + 1, y, zr + 2.0, 0.45, 12)))
    ms.append(B(0.2, -1.2, zr + 0.8 - EPS, 24.0, -0.2, zr + 1.8))                    # the folded mast lying aft
    ms.append(B(20.0, -2.8, zr + 0.8 - EPS, 22.0, 1.4, zr + 1.6))
    ms.append(B(0.2, -1.2, zr + 1.8 - EPS, 1.6, 1.6, zr + 2.4))
    ms.append(D(B(22.4, -1.6, zr + 0.8 - EPS, 24.4, 0.6, zr + 3.0), CY(-3, 3, 23.4, zr + 2.2, 0.4, 12)))   # its hinge
    ms.append(B(-2.0, -W / 2 - 0.6, zd - EPS, 0.0 + EPS, -W / 2 + 4.0, zd + 0.6))
    ms.append(ladder(-0.6, -W / 2 + 6.0, zd, zr + 1.0, ft(1.4), "y"))                   # aft ladder
    ms.append(B(-0.6 - 0.25, -W / 2 + 4.8, zd - EPS, 0.0 + EPS, -W / 2 + 7.2, zd + 0.6))
    for z in np.linspace(zd + 3.0, zr - 2.0, 4):
        ms.append(B(-0.6 - 0.25, -W / 2 + 4.8, z, 0.0 + EPS, -W / 2 + 7.2, z + 0.5))
    ms.append(B(-EPS, -W / 2 + 2.0, zs - 0.3, L + 0.3, W / 2 - 2.0, zs + 0.2) if False else M())
    ms.append(D(B(-0.25, -W / 2 + 1.8, zs - 0.5, L + 0.25, W / 2 - 1.8, zs), body.translate([0, 0, 0]).trim_by_plane((0, 0, -1), -zs + 0.6) if False else M()))
    m = U(ms, frames)
    return D(m, sinks)


@solid
def towboat_stack():
    """A towboat exhaust stack: the oval casing on its base flange, tapered and raked aft, the black top band, the
    rain cap and two exhaust pipes rising through it with their flanges, the casing's seams, a ladder of rungs and
    the whistle bracket."""
    zb = 0.8
    H = 26.0
    a, b = 6.0, 4.0                                       # half axes of the oval at the base
    sec = lambda z, s: [((a * s) * math.cos(t) - (z - zb) * 0.12, (b * s) * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 40)[:-1]]
    ms = [B(-a - 1.4, -b - 1.4, 0, a + 1.4, b + 1.4, zb)]
    ms.append(M.hull_points(sec(zb - EPS, 1.0) + sec(zb + H, 0.86)))
    ms.append(M.hull_points(sec(zb + H - 4.0, 0.89) + sec(zb + H - 3.0, 0.89)).scale([1.0, 1.0, 1.0]))
    for z in (zb + 8.0, zb + 16.0):
        ms.append(M.hull_points(sec(z - 0.15, 1.0 - 0.14 * (z - zb) / H + 0.02) + sec(z + 0.15, 1.0 - 0.14 * (z - zb) / H + 0.02)))
    top = zb + H
    for dx in (-2.0, 1.6):
        x = dx - H * 0.12
        ms.append(C(x, 0, top - EPS, top + 3.6, 0.9, 20))
        ms.append(C(x, 0, top + 1.6, top + 2.0, 1.25, 20))
    ms.append(M.hull_points(sec(top - EPS, 0.8) + [(p[0], p[1], top + 1.0) for p in sec(top, 0.6)]))
    for z in np.arange(zb + 2.0, top - 1.0, 1.6):                                   # rungs up the aft face
        xr = -a * (1.0 - 0.14 * (z - zb) / H) - (z - zb) * 0.12
        ms.append(B(xr - 0.6, -1.2, z, xr + 0.6, 1.2, z + 0.45) - B(xr - 0.25, -0.75, z - 1, xr + 0.3, 0.75, z + 1))
    xw = a * 0.9 - 18.0 * 0.12
    ms.append(B(xw - 0.2, -0.3, zb + 17.0, xw + 1.6, 0.3, zb + 19.0))
    ms.append(C(xw + 1.0, 0, zb + 19.0 - EPS, zb + 21.0, 0.45, 12))
    return U(ms)


def scene_pilothouse():
    s, zd, L = car(40.0)
    put(s, pilothouse(), "Red", (10.6, "White"), L / 2, 0, zd)
    for x in (16.0, L - 16.0):
        put(s, towboat_stack(), "Red", (23.4, "Black"), x, 0, zd, rz=90)
    return s


# ================================================================== 8. Scotch marine boilers
@solid
def scotch_boiler(R=16.0, L=36.0):
    """A two-furnace Scotch marine boiler on its saddles, as built: the riveted shell with its circumferential seams,
    the front plate with the two furnace mouths and their doors, the tube nest's tube ends above, the stay nuts,
    the front manhole and the rivet rings round both end plates; on top the steam stop valve, the twin safety valve
    chest and the top manhole; the bottom blowdown at the back."""
    zb = 1.4
    zc = zb + R + 0.4
    ms = [plank_base(-1.6, -R - 0.6, L + 1.6, R + 0.6, zb, 2.4, "y")]
    shell = hcyl_x(0.0, L, 0, zc, R, zb - EPS, 96)
    ms.append(shell)
    for x in (L * 0.33, L * 0.67):                                                     # shell seams with rivets
        ms.append(girth_x(x, 0, zc, R, 1.4, 0.25, zb - EPS))
        for a in np.linspace(0, 2 * math.pi, 37)[:-1]:
            if math.sin(a) > -0.4:
                for dx in (-0.4, 0.4):
                    ms.append(Bc(x + dx, (R + 0.3) * math.cos(a), zc + (R + 0.3) * math.sin(a) - 0.15, 0.3, 0.3, 0.3))
    for x, o in ((0.0, -1), (L, 1)):                                                   # end plate rivet rings
        ms.append(bolt_faces_x(x, 0, zc, R - 1.0, 44, o, 0.2, 0.2))
    for y in (-6.5, 6.5):                                                              # furnaces
        zf = zc - 5.5
        ms.append(hcyl_x(-1.0, 0.0 + EPS, y, zf, 4.6, zb - EPS, 48))
        ms.append(hcyl_x(-1.6, -1.0 + EPS, y, zf, 3.6, zb - EPS, 48))
        ms.append(B(-2.0, y - 0.5, zf + 1.6, -1.6 + EPS, y + 0.5, zf + 2.4))            # door latch
        for dz in (-2.0, 2.0):
            ms.append(B(-2.0, y + 2.2, zf + dz - 0.3, -1.6 + EPS, y + 3.8, zf + dz + 0.3))  # hinges
        ms.append(bolt_faces_x(-1.0, y, zf, 4.1, 14, -1, 0.2, 0.2))
    for j, z in enumerate(np.arange(zc + 0.6, zc + 9.0, 1.4)):                          # tube ends of the tube nest
        for y in np.arange(-9.6 + (0.7 if j % 2 else 0.0), 9.7, 1.4):
            if y * y + (z - zc) ** 2 < (R - 3.0) ** 2:
                ms.append(D(hcyl_x(-0.35, 0.0 + EPS, y, z, 0.5, None, 12), CX(-1, 0.5, y, z, 0.3, 10)))
    for a in np.linspace(math.radians(35), math.radians(145), 7):                       # stay nuts
        y, z = (R - 2.2) * math.cos(a), zc + (R - 2.2) * math.sin(a)
        ms.append(hcyl_x(-0.5, 0.0 + EPS, y, z, 0.45, None, 6))
    ms.append(hcyl_x(-0.6, 0.0 + EPS, 0, zc - 12.0, 1.8, zb - EPS, 32))                # front manhole (lower)
    ms.append(hcyl_x(L, L + 0.8, 0, zc - 13.0, 1.0, zb - EPS, 24))                     # bottom blowdown
    zt = zc + R
    ms.append(B(L * 0.25 - 2.4, -2.4, zt - 1.0, L * 0.25 + 2.4, 2.4, zt + 0.6))          # steam stop valve
    ms.append(C(L * 0.25, 0, zt + 0.6 - EPS, zt + 3.6, 1.6, 24))
    ms.append(C(L * 0.25, 0, zt + 3.6 - EPS, zt + 4.4, 2.4, 24))
    ms.append(bolts_ring(L * 0.25, 0, zt + 4.4, 1.9, 8, 0.22, 0.18))
    ms.append(C(L * 0.25, 0, zt + 4.4 - EPS, zt + 5.4, 0.4, 10))
    ms.append(handwheel_z(L * 0.25, 0, zt + 5.4, 1.4, 0.3))
    ms.append(B(L * 0.62 - 3.4, -2.6, zt - 1.0, L * 0.62 + 3.4, 2.6, zt + 2.2))          # safety valve chest
    for dx in (-1.6, 1.6):
        ms.append(C(L * 0.62 + dx, 0, zt + 2.2 - EPS, zt + 6.2, 0.9, 16))
        ms.append(C(L * 0.62 + dx, 0, zt + 6.2 - EPS, zt + 6.8, 1.2, 16))
    ms.append(B(L * 0.62 + 3.4 - EPS, -0.4, zt + 1.6, L * 0.62 + 5.0, 0.4, zt + 2.0) if False else M())
    mh = [(L * 0.85 + 2.2 * math.cos(t), 1.4 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 28)[:-1]]
    ms.append(ext_z(mh, zt - 0.8, 1.2))                                               # top manhole
    ms.append(U([hexz(L * 0.85 + 1.8 * math.cos(t), 1.1 * math.sin(t), zt + 0.4, 0.2, 0.18) for t in np.linspace(0, 2 * math.pi, 9)[:-1]]))
    for x in (6.0, L - 6.0):                                                           # saddles
        sad = D(B(x - 1.4, -R + 2.0, zb - EPS, x + 1.4, R - 2.0, zc - 7.0), CX(x - 2, x + 2, 0, zc, R + 0.02, 96))
        ms.append(sad)
    return U(ms)


def scene_scotchboiler():
    s, zd, L = car(40.0)
    put(s, scotch_boiler(), WOOD, (1.4, "Black"), 34.0, 0, zd)
    put(s, scotch_boiler(), WOOD, (1.4, "Black"), L - 34.0, 0, zd, rz=180)
    return s


# ================================================================== 9. dredge cutterhead and pontoon pipe
def _sweep(path, w, h):
    """A strip following a path of (x, y, z) points: the hull of a small box at each pair of neighbours."""
    ms = []
    for p, q in zip(path[:-1], path[1:]):
        ms.append(bar(p, q, w, h))
    return U(ms)


@solid
def cutterhead(R0=13.0, H=22.0, n=5):
    """A cutter suction dredge's cutterhead standing on its back ring on a planked base: the heavy back ring with its
    wear segments, five helical arms sweeping in to the nose hub, each arm carrying a row of tooth adapters and
    pick-point teeth on its cutting edge, the hub with its bolted nose cap and the drive shaft bore in the ring."""
    zb = 1.4
    ms = [plank_base(-R0 - 2.6, -R0 - 2.6, R0 + 2.6, R0 + 2.6, zb, 2.2, "y")]
    ms.append(rev([(R0 - 3.6, zb - EPS), (R0, zb - EPS), (R0, zb + 2.6), (R0 - 0.6, zb + 3.2), (R0 - 3.6, zb + 3.2)], 96))
    for a in np.linspace(0, 2 * math.pi, 21)[:-1]:                                       # wear segments on the ring
        ms.append(Bc(R0 - 0.1, 0, zb + 0.6, 0.4, 2.4, 1.6).rotate([0, 0, math.degrees(a)]))
    zt = zb + H
    ms.append(rev([(0, zt - 5.0), (3.4, zt - 5.0), (3.4, zt - 1.0), (2.4, zt), (0, zt)], 48))   # hub
    ms.append(C(0, 0, zt - EPS, zt + 0.6, 1.8, 32))
    ms.append(bolts_ring(0, 0, zt + 0.6, 1.3, 6, 0.2, 0.18))
    ms.append(rev([(0, zt - 6.8), (1.6, zt - 6.8), (3.4, zt - 5.0 + EPS), (0, zt - 5.0 + EPS)], 32))
    ms.append(C(0, 0, zb - EPS, zt - 6.7, 1.6, 32))                                     # the drive shaft stub
    ms.append(C(0, 0, zb - EPS, zb + 1.2, 2.6, 32))
    for k in range(n):
        a0 = 2 * math.pi * k / n
        path = []
        for i in range(25):
            t = i / 24
            r = (R0 - 1.8) * (1 - t) + 2.6 * t
            z = zb + 3.0 + (H - 6.0) * (1 - (1 - t) ** 1.6)
            a = a0 + 1.0 * t
            path.append((r * math.cos(a), r * math.sin(a), z))
        ms.append(_sweep(path, 1.6, 2.6))
        for i in range(2, 22, 3):                                                       # adapters and teeth
            px, py, pz = path[i]
            r = math.hypot(px, py)
            ux, uy = px / r, py / r
            tx, ty = -uy, ux
            ad = M.hull_points([(px + ux * d + tx * e, py + uy * d + ty * e, pz + f) for d in (0.0, 1.2) for e in (-0.4, 0.4)
                                for f in (-0.3, 0.9)])
            tip = M.hull_points([(px + ux * 1.1 + tx * e, py + uy * 1.1 + ty * e, pz + f) for e in (-0.35, 0.35) for f in (0.0, 0.9)] +
                                [(px + ux * 2.2, py + uy * 2.2, pz + 1.9)])
            ms.append(ad)
            ms.append(tip)
    return U(ms)


@solid
def pontoon_pipe(L=50.0):
    """A dredge pipeline pontoon: two float drums with dished ends, girth seams and lifting eyes, the steel frame
    across them, the discharge pipe on its saddles with the flanged ends and a ball joint, the walkway grating along
    one side with its rail and stanchions, and the bitt at each end."""
    Rf = 4.6
    zf = Rf + 0.2
    ms = []
    for y in (-7.2, 7.2):
        ms.append(tank_x(0.0, L, y, zf, Rf, 0.45, 0.0, 64))
        for x in (L * 0.25, L * 0.5, L * 0.75):
            ms.append(girth_x(x, y, zf, Rf, 0.4, 0.15, 0.0))
        for x in (6.0, L - 6.0):
            ms.append(D(ext_y([(x - 1.2, zf + Rf - 0.6), (x + 1.2, zf + Rf - 0.6), (x + 0.7, zf + Rf + 1.6), (x - 0.7, zf + Rf + 1.6)],
                              y + (-2.6 if y < 0 else 2.2), y + (-2.2 if y < 0 else 2.6)), CY(y - 4, y + 4, x, zf + Rf + 0.8, 0.4, 12)))
    zt = zf + Rf - 0.3
    for x in np.linspace(1.2, L - 1.2, 6):                                              # cross frames
        ms.append(B(x - 0.6, -11.0, zt - 1.2, x + 0.6, 11.0, zt + 0.8))
    for y in (-9.0, 9.0):
        ms.append(B(1.0, y - 0.5, zt - 0.4, L - 1.0, y + 0.5, zt + 0.8))
    zp = zt + 0.8 + 3.2
    for x in np.linspace(5.0, L - 5.0, 4):                                              # pipe saddles
        ms.append(D(B(x - 1.0, -3.4, zt + 0.8 - EPS, x + 1.0, 3.4, zp - 1.0), CX(x - 2, x + 2, 0, zp, 3.0, 48)))
    ms.append(hcyl_x(1.0, L - 1.0, 0, zp, 2.8, zt + 0.8 - EPS))
    for x in (1.0, L - 1.0):                                                            # flanged ends
        ms.append(hcyl_x(x - 0.5, x + 0.5, 0, zp, 3.6, zt + 0.8 - EPS))
    for x in (1.2 + 2 * (L - 2.4) / 5,):                                                # the pipe's flanged joint, over a frame
        ms.append(hcyl_x(x - 0.9, x + 0.9, 0, zp, 3.4, zt + 0.8 - EPS))
    ms.append(grating(2.0, 5.0, L - 2.0, 11.0, zt + 1.3, 0.5, 0.7, 0.3, 0.2, "y"))          # walkway
    ms.append(handrail([(2.0, 10.6, zt + 1.3), (L - 2.0, 10.6, zt + 1.3)], ft(3.0), 8.0))
    for x in (2.6, L - 2.6):                                                            # bitts
        for dy in (-0.9, 0.9):
            ms.append(C(x, -8.0 + dy, zt + 0.8 - EPS, zt + 3.0, 0.6, 16))
            ms.append(C(x, -8.0 + dy, zt + 3.0 - EPS, zt + 3.4, 0.8, 16))
        ms.append(B(x - 0.9, -9.6, zt + 0.8 - EPS, x + 0.9, -6.4, zt + 1.3))
    return U(ms)


def keel_cs_pts(u, z, r, base):
    """The outline of keel_cs as a list of points (for ext_x)."""
    dz = z - S2 * r - base
    if dz <= 0:
        return [(u - 0.1, base), (u + 0.1, base), (u, base + 0.1)]
    return [(u - S2 * r, z - S2 * r), (u + S2 * r, z - S2 * r), (u + S2 * r - dz, base - 0.01), (u - S2 * r + dz, base - 0.01)]


def scene_cutterhead():
    s, zd, L = car(50.0)
    put(s, pontoon_pipe(), "Pumpkin Orange", (9.2, "Black"), 34.0, 0, zd)
    put(s, cutterhead(), WOOD, (1.4, "Sunflower Yellow"), L / 2 + 8.0, 0, zd)
    put(s, pontoon_pipe(), "Pumpkin Orange", (9.2, "Black"), L - 32.0, 0, zd, rz=180)
    return s


# ================================================================== 10. dockside whirley crane (scenery kit)
PORTAL_H = 62.0                     # rail top to the portal deck's underside
PORTAL_SPAN = 64.0                  # crane rail centres, across the track
PORTAL_BASE = 56.0                  # leg feet along the rail
PORTAL_TOP = 36.0                   # leg heads along the rail (the deck's length)
DECK_H = 6.0
FRAME_T = 2.0


@solid
def portal_side():
    """One side frame of the portal, printed flat (it stands upright in the crane): the two box legs with their
    raised flanges and rivet rows, the X bracing between them, the sill beam over the two-wheel trucks with their
    wheels, axle boxes and rail sweeps, the head girder, the climbing ladder up one leg."""
    T = FRAME_T
    lw = 4.0
    ms = []
    hb, ht = PORTAL_BASE / 2, PORTAL_TOP / 2
    zs = 8.0                                                         # sill beam: underside of the legs
    for o in (-1, 1):                                                # legs (x along the rail, y = height)
        leg = [(o * (hb - lw), zs), (o * hb, zs), (o * ht, PORTAL_H), (o * (ht - lw), PORTAL_H)]
        ms.append(ext_z(leg, 0, T))
        for e in (0.0, lw - 0.5):                                    # raised flange edges
            ms.append(ext_z([(o * (hb - e), zs), (o * (hb - e - 0.5), zs), (o * (ht - e - 0.5), PORTAL_H), (o * (ht - e), PORTAL_H)], T - EPS, 0.35))
        for i in range(12):                                          # rivets up the leg's centre line
            t = (i + 0.5) / 12
            x = o * ((hb - lw / 2) * (1 - t) + (ht - lw / 2) * t)
            ms.append(hexz(x, zs + (PORTAL_H - zs) * t, T, 0.22, 0.18))
    for t0, t1 in ((0.0, 0.5), (0.5, 1.0)):                         # X bracing in two bays
        def at(t, o):
            return (o * ((hb - lw) * (1 - t) + (ht - lw) * t), zs + (PORTAL_H - 6.0 - zs) * t)
        for a, b in ((at(t0, -1), at(t1, 1)), (at(t0, 1), at(t1, -1))):
            d = np.subtract(b, a)
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * 0.8
            ms.append(ext_z([tuple(np.add(a, n)), tuple(np.add(b, n)), tuple(np.subtract(b, n)), tuple(np.subtract(a, n))], 0, T * 0.6))
    ms.append(ext_z([(-hb - 6.0, zs - 4.0), (hb + 6.0, zs - 4.0), (hb + 6.0, zs), (-hb - 6.0, zs)], 0, T))   # sill beam
    ms.append(ext_z([(-hb - 6.0, zs - 0.5), (hb + 6.0, zs - 0.5), (hb + 6.0, zs), (-hb - 6.0, zs)], T - EPS, 0.3))
    for o in (-1, 1):                                                # trucks: frame, two wheels, axle boxes, sweeps
        xc = o * hb
        ms.append(ext_z([(xc - 7.0, 2.6), (xc + 7.0, 2.6), (xc + 7.0, zs - 4.0 + EPS), (xc - 7.0, zs - 4.0 + EPS)], 0, T))
        for dx in (-4.0, 4.0):
            ms.append(C(xc + dx, 2.6, 0, T + 0.5, 2.6, 32))
            ms.append(C(xc + dx, 2.6, T + 0.5 - EPS, T + 0.9, 1.0, 16))
        ms.append(ext_z([(xc + o * 7.0, 2.6), (xc + o * 8.4, 0.6), (xc + o * 8.4, 2.0), (xc + o * 7.0, 4.0)], 0, T))
    ms.append(ext_z([(-ht - 1.0, PORTAL_H - 5.0), (ht + 1.0, PORTAL_H - 5.0), (ht + 1.0, PORTAL_H), (-ht - 1.0, PORTAL_H)], 0, T))   # head girder
    for x in np.linspace(-ht, ht, 9):
        ms.append(hexz(x, PORTAL_H - 2.5, T, 0.22, 0.18))
    for i in range(16):                                              # ladder rungs up the left leg's inner edge
        t = (i + 0.5) / 16
        x = -((hb - lw) * (1 - t) + (ht - lw) * t)
        z = zs + (PORTAL_H - 6.0 - zs) * t
        ms.append(B(x - 3.2, z - 0.22, T - EPS, x - 0.7, z + 0.22, T + 0.45))
    return U(ms)


@solid
def portal_deck():
    """The portal deck: two plate girders across the track with their stiffeners and flanges, the end girders the
    side frames glue to, the deck plate with the roller path ring and its rivets, the king post boss, and the deck
    railing on two sides."""
    Lx, Ly = PORTAL_TOP + 2.0, PORTAL_SPAN + 2.0 * FRAME_T
    ms = [B(-Lx / 2, -Ly / 2, 0, Lx / 2, Ly / 2, DECK_H)]
    for x0, o in ((-Lx / 2, -1), (Lx / 2, 1)):                       # girder stiffeners and the bottom flange
        for y in np.linspace(-Ly / 2 + 3.0, Ly / 2 - 3.0, 11):
            ms.append(B(min(x0, x0 + o * 0.4), y - 0.25, 0, max(x0, x0 + o * 0.4), y + 0.25, DECK_H))
        ms.append(B(min(x0, x0 + o * 0.5), -Ly / 2, 0, max(x0, x0 + o * 0.5), Ly / 2, 0.6))
    for y0, o in ((-Ly / 2, -1), (Ly / 2, 1)):
        ms.append(nameplate_y(0, y0, DECK_H / 2, 8.0, 2.4, o, 0.15))
    ms.append(ring_z(0, 0, DECK_H - EPS, DECK_H + 1.0, 15.0, 12.6, 96))       # roller path
    ms.append(bolts_ring(0, 0, DECK_H + 1.0, 13.8, 36, 0.2, 0.18))
    ms.append(C(0, 0, DECK_H - EPS, DECK_H + 1.6, 3.0, 32))                    # king post boss
    ms.append(C(0, 0, DECK_H + 1.6 - EPS, DECK_H + 3.6, 1.4, 24))
    for x in (-Lx / 2 + 0.6, Lx / 2 - 0.6):
        ms.append(handrail([(x, -Ly / 2 + 6.0, DECK_H), (x, Ly / 2 - 6.0, DECK_H)], ft(3.5), 6.0))
    return U(ms)


@solid
def crane_house():
    """The whirley's revolving house on its turntable: the corrugated sides, the operator's cab at the front corner
    with big windows, the sliding doors, the louvred machinery vents, the counterweight box at the back with its
    plates, the low-pitched roof with the A-frame gantry rising from it to the sheave head, the boom foot lugs and
    pins at the front, the ladder up the back and a railing round the roof walk."""
    zt = 1.6
    L, W, H = 40.0, 26.0, 20.0
    x0 = -14.0
    ms = [B(x0 - 8.0, -W / 2, 0, x0 + L + 7.0, W / 2, zt), C(0, 0, 0, zt, 14.0, 96)]   # revolving frame and turntable
    ms.append(B(x0, -W / 2, zt - EPS, x0 + L, W / 2, zt + H))
    for y0, o in ((-W / 2, -1), (W / 2, 1)):                                # corrugations and openings
        for x in np.arange(x0 + 0.8, x0 + L - 0.6, 1.0):
            ms.append(B(x - 0.2, min(y0, y0 + o * 0.2), zt + 0.4, x + 0.2, max(y0, y0 + o * 0.2), zt + H - 0.4))
        ms.append(B(x0 + 12.0, min(y0, y0 + o * 0.45), zt, x0 + 20.0, max(y0, y0 + o * 0.45), zt + 15.0))   # sliding door
        ms.append(B(x0 + 11.4, min(y0, y0 + o * 0.7), zt + 15.0, x0 + 26.4, max(y0, y0 + o * 0.7), zt + 15.8))
        ms.append(louvres_y(x0 + 3.0, x0 + 9.0, zt + 8.0, zt + 15.0, y0 + o * 0.2, o, 0.7))
    cab = B(x0 + L - EPS, -W / 2, zt - EPS, x0 + L + 7.0, -W / 2 + 10.0, zt + H - 2.0)   # operator's cab
    ms.append(cab)
    sinks = [B(x0 + L + 0.6, -W / 2 - 1, zt + 9.0, x0 + L + 6.4, -W / 2 + 0.4, zt + H - 4.0),
             B(x0 + L + 6.6, -W / 2 + 0.8, zt + 9.0, x0 + L + 8.0, -W / 2 + 9.2, zt + H - 4.0)]
    ms.append(B(x0 - 8.0, -W / 2 + 1.0, zt + 3.0, x0 + EPS, W / 2 - 1.0, zt + 15.0))     # counterweight box
    ms.append(ext_x([(-W / 2 + 1.0, zt + 3.0), (W / 2 - 1.0, zt + 3.0), (W / 2 - 1.0, zt - EPS), (-W / 2 + 1.0, zt - EPS)], x0 - 8.0, x0)
              .trim_by_plane((0, 0, 1), 0) if False else
              M.hull_points([(x0, y, zt - EPS) for y in (-W / 2 + 1.0, W / 2 - 1.0)] + [(x0 - 3.0, y, zt + 3.0) for y in (-W / 2 + 1.0, W / 2 - 1.0)] +
                            [(x0, y, zt + 3.0) for y in (-W / 2 + 1.0, W / 2 - 1.0)]))
    ms.append(M.hull_points([(x0 - 3.0, y, zt + 3.0) for y in (-W / 2 + 1.0, W / 2 - 1.0)] + [(x0 - 8.0, y, zt + 8.0) for y in (-W / 2 + 1.0, W / 2 - 1.0)] +
                            [(x0, y, zt + 3.0) for y in (-W / 2 + 1.0, W / 2 - 1.0)] + [(x0, y, zt + 8.0) for y in (-W / 2 + 1.0, W / 2 - 1.0)]))
    for z in np.arange(zt + 9.0, zt + 14.6, 1.2):
        ms.append(B(x0 - 8.2, -W / 2 + 1.0, z, x0 - 8.0 + EPS, W / 2 - 1.0, z + 0.3))
    zr = zt + H
    ms.append(M.hull_points([(x, y, zr - EPS) for x in (x0 - 0.6, x0 + L + 0.6) for y in (-W / 2 - 0.6, W / 2 + 0.6)] +
                            [(x, 0, zr + 2.4) for x in (x0 - 0.6, x0 + L + 0.6)]))          # roof
    ms.append(M.hull_points([(x, y, zr - 2.0) for x in (x0 + L, x0 + L + 7.6) for y in (-W / 2 - 0.4, -W / 2 + 10.4)] +
                            [(x, y, zr - 1.4) for x in (x0 + L, x0 + L + 7.6) for y in (-W / 2 - 0.4, -W / 2 + 10.4)]) +
              M.hull_points([(x0 + L, y, zr - 3.0) for y in (-W / 2, -W / 2 + 10.0)] + [(x0 + L + 7.0, y, zr - 2.0) for y in (-W / 2, -W / 2 + 10.0)] +
                            [(x0 + L, y, zr - 2.0) for y in (-W / 2, -W / 2 + 10.0)]))
    # A-frame: front legs from the front of the roof, back legs from the counterweight end, to the apex
    apex = (x0 + 8.0, 34.0 + zr)
    for y in (-W / 2 + 2.0, W / 2 - 2.0):
        ms.append(bar((x0 + L - 8.0, y, zr + 0.5), (apex[0] + 1.0, y * 0.5, apex[1]), 1.2))
        ms.append(bar((x0 - 6.0, y, zr - 6.0), (apex[0] - 1.0, y * 0.5, apex[1]), 1.2))
        ms.append(Bc(x0 + L - 8.0, y, zr - 1.0, 2.0, 2.0, 2.6))
        ms.append(bar((x0 + L - 8.0, y, zr + 0.5), (x0 - 6.0, y, zr - 6.0), 0.8) if False else M())
    ms.append(Bc(apex[0], 0, apex[1] - 1.2, 3.6, W / 2 + 2.0, 2.0))
    for y in (-3.0, -1.0, 1.0, 3.0):                                          # sheaves in the apex
        ms.append(hcyl_y(y - 0.4, y + 0.4, apex[0], apex[1] + 1.6, 2.2, apex[1] + 0.8 - EPS, 32))
    for y in (-8.0, 8.0):                                                     # boom foot lugs
        ms.append(D(B(x0 + L - 3.0, y - 1.0, zt - EPS, x0 + L + 3.0, y + 1.0, zt + 6.0), CY(y - 2, y + 2, x0 + L + 0.6, zt + 3.6, 0.7, 16)))
    ms.append(ladder(x0 - 8.2, -W / 2 + 4.0, zt + 8.2, zr, ft(1.4), "y"))
    m = U(ms)
    return D(m, sinks)


@solid
def crane_boom(L=150.0, W0=12.0, W1=6.0, H=8.0):
    """The whirley's lattice boom lying on its side: four angle chords tapering from the foot to the head, lacing on
    all four faces, the foot with its pin bosses, the head with its sheave set and the hook rope guard."""
    c = 1.0
    ms = []

    def wy(x):
        return W0 + (W1 - W0) * x / L

    for s_ in (-1, 1):
        for z in (0.0, H - c):
            ms.append(M.hull_points([(x, s_ * (wy(x) / 2 - c / 2) + d, z + e) for x in (0.0, L) for d in (-c / 2, c / 2) for e in (0, c)]
                                    if False else
                                    [(0.0, s_ * (W0 / 2 - c / 2) + d, z + e) for d in (-c / 2, c / 2) for e in (0, c)] +
                                    [(L, s_ * (W1 / 2 - c / 2) + d, z + e) for d in (-c / 2, c / 2) for e in (0, c)]))
    n = 16
    for i in range(n):
        xa, xb = L * i / n, L * (i + 1) / n
        for s_ in (-1, 1):                                                    # side faces (vertical)
            ya, yb = s_ * (wy(xa) / 2 - c / 2), s_ * (wy(xb) / 2 - c / 2)
            ms.append(bar((xa, ya, c / 2), (xb, yb, H - c / 2), 0.6))
            ms.append(bar((xb, yb, c / 2), (xb, yb, H - c / 2), 0.6))
        for z in (c / 2, H - c / 2):                                          # top and bottom faces
            ms.append(bar((xa, -(wy(xa) / 2 - c / 2), z), (xb, wy(xb) / 2 - c / 2, z), 0.6))
            ms.append(bar((xb, -(wy(xb) / 2 - c / 2), z), (xb, wy(xb) / 2 - c / 2, z), 0.6))
    for s_ in (-1, 1):                                                        # foot pin bosses
        ms.append(D(B(-3.0, s_ * W0 / 2 - 1.0, 0, 1.0, s_ * W0 / 2 + 1.0, H), CZ(-1.6, s_ * W0 / 2, H)))
    ms.append(B(L - 4.0, -W1 / 2, 0, L + 1.0, W1 / 2, H))                    # head plates and sheaves
    for z in (1.6, 4.0, 6.4) if False else ():
        pass
    for y in (-1.6, 0.0, 1.6):
        ms.append(C(L + 1.0, y, 0, H, 0.01) if False else M())
    head = C(L + 1.0, 0, 0, H, 3.4, 40)
    head = D(head, [ring_z(L + 1.0, 0, z - 0.25, z + 0.25, 3.6, 2.9, 40) for z in (1.3, 3.1, 4.9, 6.7)])
    ms.append(head)
    ms.append(C(L + 1.0, 0, H - EPS, H + 0.4, 1.0, 16))
    return U(ms)


def CZ(x, y, H):
    return C(x, y, -1, H + 1, 0.7, 16)


@solid
def hook_block_small():
    """The crane's two-sheave hook block lying flat: side plates, sheave rims, the hook and its swivel."""
    ms = [ext_z([(-3.0, 0), (3.0, 0), (3.0, 5.0), (0, 7.0), (-3.0, 5.0)], 0, 1.0)]
    ms.append(D(C(0, 3.2, 1.0 - EPS, 1.6, 2.4, 32), C(0, 3.2, 0.5, 2, 1.6, 32)))
    ms.append(ext_z([(-1.0, 0.0), (1.0, 0.0), (1.0, -2.0), (-1.0, -2.0)], 0, 1.2))
    hook = D(C(0, -4.6, 0, 1.2, 2.8, 32), C(0, -4.6, -1, 2, 1.4, 24), B(0.0, -4.8, -1, 4, -2.2, 2))
    ms.append(hook)
    return U(ms)


def scene_whirley():
    mats = {}
    from .. import flatloads as F
    for k, v in F.track(-60.0, 60.0).items():
        mats.setdefault(k, []).extend([m.rotate([0, 0, 90]) for m in v])
    col, sb = "Sunflower Yellow", (None)
    side = portal_side()
    for y, rz in ((-PORTAL_SPAN / 2 - FRAME_T / 2, 0), (PORTAL_SPAN / 2 + FRAME_T / 2, 180)):
        m = side.rotate([90, 0, 0]).translate([0, FRAME_T / 2, 0]).rotate([0, 0, rz]).translate([0, y, 0])
        mats.setdefault("sunflower_yellow", []).append(m)
    for y in (-PORTAL_SPAN / 2, PORTAL_SPAN / 2):                                 # crane rails
        mats.setdefault("rail", []).append(B(-60.0, y - 0.8, -0.6, 60.0, y + 0.8, 0.0))
    deck = portal_deck()
    mats["sunflower_yellow"].append(deck.translate([0, 0, PORTAL_H - DECK_H]))
    house = crane_house().translate([0, 0, PORTAL_H + 1.0])
    mats.setdefault("dark_blue", []).append(house)
    boom = crane_boom()
    foot = (40.0 - 14.0 + 0.6, PORTAL_H + 1.0 + 1.6 + 3.6)
    bm = boom.translate([1.6, 0, -4.0]).rotate([0, -42, 0]).translate([foot[0], 0, foot[1]])
    mats["sunflower_yellow"].append(bm)
    return mats


# ================================================================== 11. range light towers
@solid
def range_tower(H=72.0, w0=18.0, w1=7.0, day=(20.0, 12.0), n=6):
    """A channel range light tower: the four-leg steel lattice on its concrete footing with anchor bolts, X bracing
    and girts bay by bay, the slatted daymark on the channel face with its raised centre stripe, the top platform on
    45 degree knee braces with its grating and railing, the lantern with its hood and vent, the solar panel on its
    bracket, the battery box and the ladder up the back face with its cage hoops."""
    zb = 4.6
    ms = [B(-w0 / 2 - 2.0, -w0 / 2 - 2.0, 0, w0 / 2 + 2.0, w0 / 2 + 2.0, 1.2)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            ms.append(Bc(sx * (w0 / 2 - 0.4), sy * (w0 / 2 - 0.4), 1.2 - EPS, 3.4, 3.4, zb - 1.2 + EPS))
            for d in (-0.7, 0.7):
                ms.append(hexz(sx * (w0 / 2 - 0.4) + d, sy * (w0 / 2 - 0.4) + d, zb, 0.25, 0.25))
    zt = zb + H
    ms.append(lattice_tower(0, 0, zb - EPS, zt, w0, w1, n, 0.8, 0.55))

    def half(z):
        return (w0 + (w1 - w0) * (z - zb) / H) / 2

    dw, dh = day
    z0, z1 = zt - 4.0 - dh, zt - 4.0                    # the daymark on the -y face, in the face's plane
    for k, z in enumerate(np.linspace(z0, z1, 7)):
        hz = half(z)
        ms.append(M.hull_points([(x, -hz - 0.2 + dy, zz) for x in (-dw / 2, dw / 2) for dy in (0.0, 0.7)
                                 for zz in (z - 0.0, z + dh / 6 - 0.35)]) if k < 6 else M())
    for z in np.linspace(z0 + 0.3, z1 - 0.3, 2):
        hz = half(z)
        ms.append(B(-half(z) + 0.4, -hz - 0.1, z - 0.3, half(z) - 0.4, -hz + 0.6, z + 0.3))
    hz0, hz1 = half(z0), half(z1)
    ms.append(M.hull_points([(x, -hz - 0.9 + dy, z) for x in (-dw * 0.14, dw * 0.14) for dy in (0, 0.9) for z, hz in ((z0, hz0), (z1, hz1))]))
    zp = zt + 0.6
    wp = w1 + 10.0
    for sx in (-1, 1):                                  # knee braces under the platform
        for sy in (-1, 1):
            cx, cy = sx * (w1 / 2 - 0.4), sy * (w1 / 2 - 0.4)
            ms.append(M.hull_points([(cx + sx * a, cy + sy * a, z) for a in (0.0, 4.6) for z in (zt - 0.5, zt)] +
                                    [(cx + d, cy + e, zt - 5.0) for d in (-0.3, 0.3) for e in (-0.3, 0.3)]))
    ms.append(M.hull_points([(x, y, zt - 0.6) for x in (-w1 / 2, w1 / 2) for y in (-w1 / 2, w1 / 2)] +
                            [(x, y, zt) for x in (-wp / 2, wp / 2) for y in (-wp / 2, wp / 2)]))
    ms.append(grating(-wp / 2, -wp / 2, wp / 2, wp / 2, zp, 0.6, 0.7, 0.3, 0.2))
    ms.append(handrail([(-wp / 2 + 0.3, -wp / 2 + 0.3, zp), (wp / 2 - 0.3, -wp / 2 + 0.3, zp), (wp / 2 - 0.3, wp / 2 - 0.3, zp),
                        (1.2, wp / 2 - 0.3, zp)], ft(3.0), 4.5))
    ms.append(handrail([(-1.2, wp / 2 - 0.3, zp), (-wp / 2 + 0.3, wp / 2 - 0.3, zp), (-wp / 2 + 0.3, -wp / 2 + 0.3, zp)], ft(3.0), 4.5))
    ms.append(C(0, 0, zp - EPS, zp + 1.2, 1.6, 24))                            # lantern
    ms.append(C(0, 0, zp + 1.2 - EPS, zp + 3.4, 1.2, 24))
    ms.append(rev([(0, zp + 3.4 - EPS), (1.9, zp + 3.4 - EPS), (1.9, zp + 3.7), (0.6, zp + 4.6), (0, zp + 4.6)], 24))
    ms.append(C(0, 0, zp + 4.6 - EPS, zp + 5.2, 0.35, 10))
    ms.append(B(2.6, -0.3, zp - EPS, 3.2, 0.3, zp + 4.0))                       # solar panel on its post
    ms.append(M.hull_points([(x, y, z) for y in (-2.0, 2.0) for x, z in ((2.6, zp + 3.6), (5.4, zp + 5.3), (5.4, zp + 5.8), (2.6, zp + 4.1))]))
    ms.append(Bc(-3.6, 2.6, zp - EPS, 2.6, 1.8, 1.8))                           # battery box
    yl = half(zb + 4.0)                                                         # ladder up the back (+y) face
    for z in np.arange(zb + 1.0, zt - 0.6, 1.2):
        hz = half(z)
        ms.append(B(-1.4, hz - 0.3, z, 1.4, hz + 1.4, z + 0.45))
    for o in (-1, 1):
        ms.append(M.hull_points([(o * 1.4 + d, half(z) + 1.4 + e, z) for d in (-0.25, 0.25) for e in (-0.25, 0.25) for z in (1.2 - EPS, zt - 0.4)]
                                if False else
                                [(o * 1.4 + d, half(zb) + 1.4 + e, z) for d in (-0.25, 0.25) for e in (-0.25, 0.25) for z in (1.2 - EPS, zb)] +
                                [(o * 1.4 + d, half(zb) + 1.4 + e, zb) for d in (-0.25, 0.25) for e in (-0.25, 0.25)]))
        ms.append(M.hull_points([(o * 1.4 + d, half(z) + 1.4 + e, z) for d in (-0.25, 0.25) for e in (-0.25, 0.25) for z in (zb, zt - 0.4)]))
    for z in np.arange(zb + 28.0, zt - 1.0, 4.0):                               # cage hoops, off the rails
        hz = half(z)
        ms.append(D(B(-1.65, hz + 1.2, z, 1.65, hz + 3.8, z + 0.45), B(-1.15, hz + 0.8, z - 1, 1.15, hz + 3.3, z + 1)))
    return U(ms)


@solid
def range_tower_front():
    """The front range light: the same tower, lower and narrower, its daymark smaller."""
    return range_tower(42.0, 14.0, 7.0, (16.0, 10.0), 4)


RT_REAR_CHANGE = 4.6 + 72.0 - 4.0 - 12.0           # the daymark's foot: galvanized below, red above
RT_FRONT_CHANGE = 4.6 + 42.0 - 4.0 - 10.0


def _split(mats, m, lo_c, change, hi_c, dx=0.0, dy=0.0, rz=0.0):
    hi, lo = m.split_by_plane((0, 0, 1), change)
    mats.setdefault(lo_c.replace(" ", "_").lower(), []).append(lo.rotate([0, 0, rz]).translate([dx, dy, 0]))
    mats.setdefault(hi_c.replace(" ", "_").lower(), []).append(hi.rotate([0, 0, rz]).translate([dx, dy, 0]))


def scene_rangelight():
    mats = {}
    _split(mats, range_tower(), "Gray", RT_REAR_CHANGE, "Red", -18.0, 10.0)
    _split(mats, range_tower_front(), "Gray", RT_FRONT_CHANGE, "Red", 22.0, -14.0)
    return mats


# ================================================================== 12. fish house on pilings
FH_L, FH_W = 46.0, 30.0          # the house
FH_DX, FH_DY = 64.0, 44.0        # the deck
FH_DECK = 14.0                   # deck top over the water


def _shingles_y(x0, x1, z0, z1, y, out=-1, course=1.0, w=1.3, seed=7):
    """Cedar shingles on a wall at y facing out: courses 1.0 mm, each course's butt 0.2 mm proud, the joints cut
    and staggered from course to course, a few shingles left proud."""
    rng = np.random.default_rng(seed)
    ms, cuts = [], []
    for k, z in enumerate(np.arange(z0, z1 - 0.3, course)):
        zz = min(z + course, z1)
        ms.append(M.hull_points([(x, y + out * d, zz2) for x in (x0, x1) for d, zz2 in ((-EPS, z), (0.22, z), (-EPS, zz), (0.06, zz))]))
        off = (k % 2) * w * 0.5 + rng.random() * 0.3
        for x in np.arange(x0 + off, x1, w * (0.8 + 0.4 * rng.random())):
            cuts.append(B(x - 0.06, y + out * 0.5 - 0.5, z + 0.1, x + 0.06, y + out * 0.5 + 0.5, zz))
    return D(U(ms), cuts)


def _shingles_x(y0, y1, z0, z1, x, out=-1, **kw):
    return _shingles_y(-y1, -y0, z0, z1, 0, out, **kw).rotate([0, 0, -90]).translate([x, 0, 0])


@solid
def fish_house():
    """A shingled fish house on a timber wharf: pilings on a tie strip with cross bracing and walers, the plank deck,
    the house with cedar-shingled walls and corner boards, a big sliding door on its track facing the water, six
    light windows, a loft door in the gable with the hoisting beam over it, the shingled roof with its ridge board
    and a stovepipe, a gin pole and boom on the deck, a ladder down to the water, bollards and cleats along the edge,
    and floats hung on the wall."""
    zd = FH_DECK
    ms = []
    xs = np.linspace(3.0, FH_DX - 3.0, 6)
    ys = np.linspace(-FH_DY / 2 + 3.0, FH_DY / 2 - 3.0, 4)
    zwl = 4.2                                                            # the water base the piles stand in
    base = B(-2.0, -FH_DY / 2 - 2.0, 0, FH_DX + 2.0, FH_DY / 2 + 2.0, zwl)
    base = D(base, [M.hull_points([(x, y + d, zwl - 0.12) for x in (-3.0, FH_DX + 3.0) for d in (-0.15, 0.15)] +
                                  [(x, y, zwl + 0.1) for x in (-3.0, FH_DX + 3.0)]).rotate([0, 0, 4.0 * math.sin(y)])
                    for y in np.arange(-FH_DY / 2 - 1.0, FH_DY / 2 + 1.0, 1.7)])
    ms.append(base)
    zc = zd - 0.8 - 1.4 - 2.2                                           # pile caps
    for x in xs:
        for y in ys:
            ms.append(C(x, y, 0, zc + 0.4, 1.5, 20))
        ms.append(B(x - 1.3, -FH_DY / 2 + 1.0, zc, x + 1.3, FH_DY / 2 - 1.0, zc + 2.2))
        for i in range(len(ys) - 1):                                    # cross bracing between the piles
            ms.append(bar((x, ys[i], zwl + 0.3), (x, ys[i + 1], zc - 0.4), 0.6))
    for y in (ys[0], ys[-1]):                                           # walers
        ms.append(B(2.0, y - 1.9, zc - 3.0, FH_DX - 2.0, y - 1.3, zc - 1.6) if y < 0 else B(2.0, y + 1.3, zc - 3.0, FH_DX - 2.0, y + 1.9, zc - 1.6))
    for y in np.linspace(-FH_DY / 2 + 1.5, FH_DY / 2 - 1.5, 6):           # stringers
        ms.append(B(0.0, y - 0.7, zc + 2.2 - EPS, FH_DX, y + 0.7, zc + 2.2 + 1.4))
    rng = np.random.default_rng(3)
    x = 0.0
    while x < FH_DX - 0.4:                                              # deck planks across
        xa = min(x + 2.0, FH_DX)
        ms.append(B(x, -FH_DY / 2 + rng.uniform(0, 0.3), zd - 0.8 - EPS, xa, FH_DY / 2 - rng.uniform(0, 0.3), zd))
        x = xa + 0.3
    hx0, hy0 = 4.0, -FH_DY / 2 + 4.0
    hx1, hy1 = hx0 + FH_L, hy0 + FH_W
    zw = zd + 20.0                                                       # eave
    ms.append(B(hx0 + 0.3, hy0 + 0.3, zd - EPS, hx1 - 0.3, hy1 - 0.3, zw))
    ms.append(_shingles_y(hx0 + 0.6, hx1 - 0.6, zd + 0.4, zw - 0.6, hy0 + 0.3, -1))
    ms.append(_shingles_y(hx0 + 0.6, hx1 - 0.6, zd + 0.4, zw - 0.6, hy1 - 0.3, 1, seed=8))
    ms.append(_shingles_x(hy0 + 0.6, hy1 - 0.6, zd + 0.4, zw - 0.6, hx0 + 0.3, -1, seed=9))
    ms.append(_shingles_x(hy0 + 0.6, hy1 - 0.6, zd + 0.4, zw - 0.6, hx1 - 0.3, 1, seed=10))
    yr = (hy0 + hy1) / 2
    rise = FH_W / 2 * 0.9
    for xg, o in ((hx0 + 0.3, -1), (hx1 - 0.3, 1)):                       # gables, shingled
        ms.append(ext_x([(hy0 + 0.3, zw - EPS), (hy1 - 0.3, zw - EPS), (yr, zw + rise - 0.4)], min(xg, xg - o * 0.0) - (0.0), xg + 0.0)
                  if False else M())
    ms.append(M.hull_points([(x, y, zw - EPS) for x in (hx0 + 0.3, hx1 - 0.3) for y in (hy0 + 0.3, hy1 - 0.3)] +
                            [(x, yr, zw + rise - 0.4) for x in (hx0 + 0.3, hx1 - 0.3)]))
    for xg, o in ((hx0 + 0.3, -1), (hx1 - 0.3, 1)):
        for k, z in enumerate(np.arange(zw, zw + rise - 1.5, 1.0)):
            half = (FH_W / 2 - 0.6) * (1 - (z + 1.0 - zw) / rise)
            ms.append(B(min(xg, xg + o * 0.22), yr - half, z, max(xg, xg + o * 0.22), yr + half, z + 0.6))
    # roof: two slabs at 42 degrees on a 45 degree soffit, the shingle courses stepped on, the ridge board
    ov = 1.4
    k = rise / (FH_W / 2)
    tz = 1.3

    def ztop(d):                                       # roof top surface at distance d out from the ridge line
        return zw + 1.2 + (FH_W / 2 - d) * k
    for s_ in (-1, 1):
        de = FH_W / 2 + ov
        pts = [(x, yr + s_ * d, z) for x in (hx0 - ov, hx1 + ov) for d, z in ((0.0, ztop(0.0)), (de, ztop(de)), (de, ztop(de) - tz),
                                                                              (0.0, ztop(0.0) - tz - 2.0))]
        ms.append(M.hull_points(pts))
        ms.append(M.hull_points([(x, yr + s_ * d, z) for x in (hx0 - ov, hx1 + ov) for d, z in
                                 ((FH_W / 2 - 0.3, ztop(FH_W / 2) - tz - ov - 0.3), (FH_W / 2 - 0.3, ztop(FH_W / 2)), (de, ztop(de) - tz + 0.01))]))
        for d in np.arange(1.2, de - 0.3, 0.9):                                 # shingle courses: butts 0.25 mm proud
            P = (yr + s_ * d, ztop(d) - 0.05)
            Q = (yr + s_ * (d - 0.85), ztop(d - 0.85) - 0.05)
            Rr = (yr + s_ * d, ztop(d) + 0.25)
            ms.append(ext_x([P, Q, Rr] if s_ > 0 else [P, Rr, Q], hx0 - ov, hx1 + ov))
    t = 1.0
    ms.append(B(hx0 - ov, yr - 0.4, zw + rise + t * 0.6 - 0.4, hx1 + ov, yr + 0.4, zw + rise + t * 0.6 + 0.4))   # ridge board
    ms.append(C(hx0 + 10.0, yr + 5.0, zw + rise - 5.0, zw + rise + 4.0, 0.7, 16))     # stovepipe and cap
    ms.append(C(hx0 + 10.0, yr + 5.0, zw + rise + 4.0 - EPS, zw + rise + 4.4, 1.1, 16))
    for xc in (hx0 + 0.3, hx1 - 0.3):                                     # corner boards
        for yc in (hy0 + 0.3, hy1 - 0.3):
            ms.append(Bc(xc, yc, zd - EPS, 1.0, 1.0, zw - zd))
    sinks = []
    # sliding door on the water (+x) end, its track and hood
    xe = hx1 - 0.3
    ms.append(B(xe - EPS, yr - 7.0, zd - EPS, xe + 0.5, yr + 3.0, zd + 15.0))
    for y in np.arange(yr - 6.6, yr + 2.8, 1.6):
        ms.append(B(xe + 0.5 - EPS, y - 0.1, zd + 0.3, xe + 0.62, y + 0.1, zd + 14.7) if False else
                  B(xe + 0.5 - EPS, y - 0.08, zd, xe + 0.5 + 0.001, y + 0.08, zd + 15.0) - B(0, 0, 0, 0.001, 0.001, 0.001))
    ms.append(M.hull_points([(xe + 0.5 - EPS + d, y, z) for y in (yr - 7.0, yr + 3.0) for d, z in ((0, zd + 0.6), (0, zd + 14.4), (0.3, zd + 1.0), (0.3, zd + 14.0))]))
    ms.append(bar((xe + 0.6, yr - 6.4, zd + 1.2), (xe + 0.6, yr + 2.4, zd + 13.8), 0.5))
    ms.append(M.hull_points([(xe - EPS, y, z) for y in (yr - 7.6, yr + 9.0) for z in (zd + 15.0, zd + 16.4)] + [(xe + 1.2, y, zd + 16.4) for y in (yr - 7.6, yr + 9.0)]))
    # windows: six lights, a sunk pane and raised muntins
    for (x0w, y0w, o, along) in ((hx0 + 8.0, hy0 + 0.3, -1, "y"), (hx0 + 30.0, hy0 + 0.3, -1, "y"), (hx0 + 18.0, hy1 - 0.3, 1, "y"),
                                 (hx0 + 34.0, hy1 - 0.3, 1, "y")):
        w, h, zz = 5.0, 6.0, zd + 8.0
        sinks.append(B(x0w, y0w - o * 0.6, zz, x0w + w, y0w + o * 1.0, zz + h))
        ms.append(D(B(x0w - 0.6, min(y0w, y0w + o * 0.45), zz - 0.8, x0w + w + 0.6, max(y0w, y0w + o * 0.45), zz + h + 0.6),
                    B(x0w, y0w - 1, zz, x0w + w, y0w + 1, zz + h)))
        for xm in (x0w + w / 3, x0w + 2 * w / 3):
            ms.append(B(xm - 0.22, y0w - o * 0.6, zz, xm + 0.22, y0w - o * 0.1, zz + h))
        ms.append(B(x0w, y0w - o * 0.6, zz + h / 2 - 0.22, x0w + w, y0w - o * 0.1, zz + h / 2 + 0.22))
    # loft door and the hoisting beam in the water-end gable
    sinks.append(B(xe - 0.5, yr - 2.4, zw + 1.0, xe + 1.0, yr + 2.4, zw + 7.0))
    ms.append(D(B(xe - EPS, yr - 3.0, zw + 0.4, xe + 0.45, yr + 3.0, zw + 7.6), B(xe - 1, yr - 2.4, zw + 1.0, xe + 1, yr + 2.4, zw + 7.0)))
    ms.append(M.hull_points([(xe - 1.0, yr + d, zw + rise - 4.0 + e) for d in (-0.5, 0.5) for e in (0.0, 1.0)] +
                            [(xe + 4.0, yr + d, zw + rise - 4.0 + e) for d in (-0.5, 0.5) for e in (0.6, 1.0)]))
    ms.append(M.hull_points([(xe - EPS, yr + d, zw + rise - 7.0) for d in (-0.4, 0.4)] + [(xe + 3.0, yr + d, zw + rise - 4.0) for d in (-0.4, 0.4)] +
                            [(xe - EPS, yr + d, zw + rise - 4.0) for d in (-0.4, 0.4)]))
    # floats hung on the house wall (the -y side)
    for x, z in ((hx0 + 15.5, zd + 12.0), (hx0 + 17.6, zd + 13.4), (hx0 + 19.6, zd + 11.8), (hx0 + 24.0, zd + 12.6)):
        ms.append(CY(hy0 + 0.3 - 1.2, hy0 + 0.5, x, z, 0.85, 20))
        ms.append(CY(hy0 + 0.3 - 1.6, hy0 + 0.5, x, z, 0.3, 10))
    # gin pole and boom on the deck at the water end, bracketed to the house
    xp, yp = hx1 + 4.0, hy0 + 2.4
    ms.append(C(xp, yp, zd - EPS, zd + 30.0, 0.8, 16))
    ms.append(C(xp, yp, zd - EPS, zd + 0.8, 1.6, 16))
    for z in (zd + 10.0, zd + 19.0):
        ms.append(bar((xe, yp, z), (xp, yp, z), 0.6))
    ms.append(bar((xp, yp, zd + 3.0), (xp + 6.0 - 0.6, yp, zd + 9.0), 0.7))
    ms.append(bar((xp, yp, zd + 30.0), (xp + 6.0 - 0.6, yp, zd + 9.0), 0.35))
    # ladder, bollards, cleats on the deck edges
    ms.append(ladder(FH_DX + 0.2, 6.0, zwl - EPS, zd + 2.0, ft(1.6), "y"))
    for x, y in ((FH_DX - 2.0, -FH_DY / 2 + 2.0), (FH_DX - 2.0, FH_DY / 2 - 2.0), (2.0, FH_DY / 2 - 2.0)):
        ms.append(C(x, y, zd - EPS, zd + 1.8, 0.85, 20))
        ms.append(C(x, y, zd + 1.8 - EPS, zd + 2.3, 1.1, 20))
    for x in (20.0, 36.0):
        ms.append(U(B(x - 1.2, FH_DY / 2 - 1.3, zd + 0.5, x + 1.2, FH_DY / 2 - 0.7, zd + 1.0), B(x - 0.35, FH_DY / 2 - 1.35, zd - EPS, x + 0.35, FH_DY / 2 - 0.65, zd + 0.6)))
    m = U(ms)
    return D(m, sinks)


FH_CHANGE = FH_DECK - 0.8 - 1.4 - 2.2               # the pile caps: creosote black below, the house colour above


def scene_fishhouse():
    mats = {}
    _split(mats, fish_house(), "Black", FH_CHANGE, "Dark Red")
    return mats


# ================================================================== 13. dock hardware pack
@solid
def double_bitt():
    """A cast double mooring bitt on its base plate: two barrels with their caps and the web between."""
    ms = [ext_z([(-4.2, -1.6), (4.2, -1.6), (4.8, 0), (4.2, 1.6), (-4.2, 1.6), (-4.8, 0)], 0, 0.8)]
    for x in (-2.4, 2.4):
        ms.append(C(x, 0, 0.8 - EPS, 4.4, 1.2, 24, 1.05))
        ms.append(C(x, 0, 4.4 - EPS, 5.0, 1.6, 24))
        ms.append(C(x, 0, 5.0 - EPS, 5.3, 1.3, 24))
    ms.append(B(-2.4, -0.4, 0.8 - EPS, 2.4, 0.4, 2.4))
    for x in (-4.0, -0.0, 4.0):
        for y in (-1.0, 1.0):
            if x != 0.0:
                ms.append(hexz(x, y, 0.8, 0.22, 0.18))
    return U(ms)


@solid
def mushroom_bollard():
    """A mushroom bollard: the waisted barrel, the domed cap overhanging at 45 degrees, the bolted base."""
    ms = [C(0, 0, 0, 0.6, 2.2, 32), rev([(0, 0.6 - EPS), (1.5, 0.6 - EPS), (1.2, 2.6), (2.1, 3.5), (2.1, 3.9), (1.2, 4.6), (0, 4.6)], 32)]
    ms.append(bolts_ring(0, 0, 0.6, 1.8, 6, 0.2, 0.18))
    return U(ms)


@solid
def dock_cleat():
    """A dock cleat: the base, the two horns, the bolts."""
    ms = [ext_z([(-2.2, -0.7), (2.2, -0.7), (2.2, 0.7), (-2.2, 0.7)], 0, 0.5)]
    ms.append(M.hull_points([(x, y, z) for x in (-0.9, 0.9) for y in (-0.5, 0.5) for z in (0.5 - EPS, 1.3)]))
    for o in (-1, 1):
        ms.append(M.hull_points([(o * 0.6, y, 1.2) for y in (-0.45, 0.45)] + [(o * 3.0, y, 1.6) for y in (-0.4, 0.4)] +
                                [(o * 3.0, y, 2.1) for y in (-0.4, 0.4)] + [(o * 0.6, y, 2.1) for y in (-0.45, 0.45)] +
                                [(o * 0.6, y, 0.5) for y in (-0.45, 0.45)] + [(o * 1.8, y, 1.0) for y in (-0.4, 0.4)] if False else
                                [(o * 0.5, y, 0.5 - EPS) for y in (-0.45, 0.45)] + [(o * 2.2, y, 0.5 - EPS) for y in (-0.45, 0.45)] +
                                [(o * 3.0, y, 1.5) for y in (-0.4, 0.4)] + [(o * 3.0, y, 2.0) for y in (-0.4, 0.4)] +
                                [(o * 0.5, y, 2.0) for y in (-0.45, 0.45)]))
    for x in (-1.6, 1.6):
        ms.append(hexz(x, 0, 0.5, 0.2, 0.15))
    return U(ms)


@solid
def tire_fender_stack():
    """Three old truck tyres for dock fenders, lying stacked, each with its tread and the chain eye bolted through."""
    ms = [C(0, 0, 0, 0.4, 4.6, 40)]
    for k, (dx, dy) in enumerate(((0, 0), (0.6, -0.3), (-0.4, 0.5))):
        ms.append(tire_flat(dx, dy, 0.4 - EPS + k * (2.2 - EPS), 4.0, 2.2, 2.2, 26))
    ms.append(D(ext_z([(-0.4, 3.6), (0.4, 3.6), (0.4, 5.0), (-0.4, 5.0)], 3 * 2.2 - 0.4, 0.5), C(0, 4.4, 0, 10, 0.25, 8)) if False else M())
    return U(ms)


@solid
def panama_chock():
    """A closed (Panama) chock: the oval throat through a cast body on its base plate."""
    ms = [B(-3.4, -1.4, 0, 3.4, 1.4, 0.6)]
    body = M.hull_points([(x, y, z) for x in (-3.0, 3.0) for y in (-1.1, 1.1) for z in (0.6 - EPS, 3.6)] +
                         [(x, y, 4.6) for x in (-2.0, 2.0) for y in (-1.0, 1.0)])
    throat = M.hull_points([(x, y, z) for y in (-2, 2) for x, z in ((-1.4, 2.2), (1.4, 2.2), (-0.9, 1.4), (0.9, 1.4), (-0.6, 3.4), (0.6, 3.4))])
    ms.append(D(body, throat))
    return U(ms)


@solid
def dock_box():
    """A dock box for lines and gear: the planked chest, its lid with a 45 degree lip, hinges and hasp."""
    w, d, h = 10.0, 5.6, 4.6
    ms = [B(0, 0, 0, w, d, h)]
    for z in np.arange(1.0, h - 0.3, 1.0):
        ms.append(B(-0.15, -0.15, z - 0.06, w + 0.15, d + 0.15, z + 0.06) if False else M())
    m = D(U(ms), [B(-1, -0.1, z - 0.05, w + 1, 0.1, z + 0.05) for z in np.arange(1.0, h - 0.3, 1.0)])
    lid = M.hull_points([(x, y, h - EPS) for x in (-0.0, w) for y in (0.0, d)] + [(x, y, h + 0.4) for x in (-0.4, w + 0.4) for y in (-0.4, d + 0.4)] +
                        [(x, y, h + 0.9) for x in (-0.4, w + 0.4) for y in (-0.4, d + 0.4)])
    ms = [m, lid, B(w / 2 - 0.4, -0.55, h - 1.4, w / 2 + 0.4, 0.0 + EPS, h + 0.4)]
    for x in (2.0, w - 2.0):
        ms.append(B(x - 0.5, d - EPS, h - 0.8, x + 0.5, d + 0.55, h + 0.4))
    return U(ms)


@solid
def life_ring_stand():
    """A life ring on its post: the post on a base plate, the bracket and the ring hanging in it, the throw line
    coiled at its foot."""
    ms = [B(-3.6, -2.6, 0, 3.6, 4.6, 0.6), B(-0.5, -0.5, 0.6 - EPS, 0.5, 0.5, 13.0)]
    ms.append(B(-0.5, -0.5, 12.0, 0.5, 1.6, 12.6))
    zr = 0.6 + 3.4 - 0.1
    ring = D(CY(1.0, 1.9, 0, zr, 3.4, 40), CY(0, 3, 0, zr, 2.2, 32))
    ms.append(ring)
    ms.append(B(-0.35, 0.5 - EPS, zr + 2.2 + 0.4, 0.35, 1.9, zr + 3.4 - 0.2))      # the holder over the ring
    ms.append(B(-0.35, 0.5 - EPS, zr + 2.2 + 0.4, 0.35, 1.9, zr + 3.4 - 0.2) if False else M())
    for z in np.arange(1.0, 2.6, 0.5):                                             # the throw line coiled at its foot
        ms.append(ring_z(0, -1.4, z - 0.25, z + 0.26, 1.1, 0.5, 20))
    for a in (0, 90, 180, 270):                                      # the ring's tape bands
        ms.append(D(CY(0.95, 1.95, 0, 8.0, 3.5, 40), CY(0, 3, 0, 8.0, 2.1, 32)) ^ Bc(0, 1.45, 0, 1.2, 2, 20).rotate([0, a, 0]).translate([0, 0, 0]) if False else M())
    ms.append(rev([(0.6, 0.6 - EPS), (1.8, 0.6 - EPS), (1.8, 1.2), (0.6, 1.2)], 32).translate([0, -0.0, 0]) if False else M())
    return U(ms)


# ================================================================== 14. lobster and fishing gear pack
@solid
def lobster_trap_stack(n=3):
    """A stack of wire lobster traps: each trap with its mesh on every face, the runners, the parlour and kitchen
    heads showing as rings, the bait door and its bungee."""
    w, d, h = 13.0, 7.0, 4.4
    ms = []
    for k in range(n):
        z = k * (h - EPS)
        dx = (0.3 if k % 2 else 0.0)
        box = B(dx, 0, z, dx + w, d, z + h)
        cuts = []
        for x in np.arange(dx + 0.8, dx + w - 0.4, 0.8):          # mesh: a square grid cut 0.15 mm into each face
            cuts.append(B(x - 0.1, -1, z + 0.4, x + 0.1, 0.15, z + h - 0.4))
            cuts.append(B(x - 0.1, d - 0.15, z + 0.4, x + 0.1, d + 1, z + h - 0.4))
            if k == n - 1:
                cuts.append(B(x - 0.1, 0.4, z + h - 0.15, x + 0.1, d - 0.4, z + h + 1))
        for zz in np.arange(z + 0.8, z + h - 0.4, 0.8):
            cuts.append(B(dx + 0.4, -1, zz - 0.1, dx + w - 0.4, 0.15, zz + 0.1))
            cuts.append(B(dx + 0.4, d - 0.15, zz - 0.1, dx + w - 0.4, d + 1, zz + 0.1))
        for y in np.arange(0.8, d - 0.4, 0.8):
            if k == n - 1:
                cuts.append(B(dx + 0.4, y - 0.1, z + h - 0.15, dx + w - 0.4, y + 0.1, z + h + 1))
            cuts.append(B(dx - 1, y - 0.1, z + 0.4, dx + 0.15, y + 0.1, z + h - 0.4))
            cuts.append(B(dx + w - 0.15, y - 0.1, z + 0.4, dx + w + 1, y + 0.1, z + h - 0.4))
        ms.append(D(box, cuts))
        for xr in (dx + 4.3, dx + 8.7) if k == n - 1 else ():      # heads showing through the top as rings
            ms.append(ring_z(xr, d / 2, z + h - EPS, z + h + 0.15, 1.3, 0.9, 24))
        ms.append(B(dx + 1.0, -0.15, z + 1.2, dx + 3.6, 0.3, z + 3.4))                # bait door
        ms.append(B(dx + 2.6, -0.35, z + 1.0, dx + 3.0, 0.3, z + 3.8))                # bungee
    return U(ms)


@solid
def buoy_rack():
    """A rack of six lobster buoys on their spindles, standing in a board: each buoy's body and the spindle's grip."""
    ms = [B(0, 0, 0, 19.0, 6.0, 1.0)]
    for i in range(6):
        x = 1.6 + (i % 3) * 6.0 + (i // 3) * 3.0
        y = 1.8 + (i // 3) * 2.6
        ms.append(C(x, y, 1.0 - EPS, 2.0, 0.6, 12))
        ms.append(rev([(0, 0), (0.7, 0), (1.25, 0.8), (1.25, 4.6), (0.6, 5.6), (0, 5.6)], 24).translate([x, y, 2.0 - EPS]))
        ms.append(C(x, y, 7.6 - EPS, 10.0, 0.3, 10))
        ms.append(C(x, y, 10.0 - EPS, 10.6, 0.45, 10))
    return U(ms)


@solid
def fish_tote_stack(n=3):
    """A stack of plastic fish totes: each with its ribbed sides, hand holds and the stacking lip."""
    w, d, h = 10.0, 6.4, 3.2
    ms = []
    for k in range(n):
        z = k * (h - EPS)
        prof = [(0.3, z), (w - 0.3, z), (w, z + 0.4), (w, z + h), (0, z + h), (0, z + 0.4)]
        t = ext_y(prof, 0, d)
        t = D(t, [B(x - 0.08, -1, z + 0.6, x + 0.08, 0.12, z + h - 0.6) for x in np.arange(1.0, w - 0.5, 1.0)] +
              [B(x - 0.08, d - 0.12, z + 0.6, x + 0.08, d + 1, z + h - 0.6) for x in np.arange(1.0, w - 0.5, 1.0)] +
              [B(-1, y - 0.9, z + h - 1.2, 0.25, y + 0.9, z + h - 0.5) for y in (d / 2,)] +
              [B(w - 0.25, y - 0.9, z + h - 1.2, w + 1, y + 0.9, z + h - 0.5) for y in (d / 2,)])
        ms.append(t)
        ms.append(D(B(-0.2, -0.2, z + h - 0.4, w + 0.2, d + 0.2, z + h), B(0.4, 0.4, z + h - 1, w - 0.4, d - 0.4, z + h + 1)))
    ms.append(B(0.4, 0.4, n * (h - EPS) - 0.6, w - 0.4, d - 0.4, n * (h - EPS) - 0.2) if False else M())
    return U(ms)


@solid
def bait_drums():
    """Three bait barrels on a pallet, lids clamped on."""
    ms = [pallet(14.0, 12.0, 1.4)]
    for x, y in ((3.6, 3.4), (10.2, 3.4), (6.9, 8.8)):
        ms.append(drum(x, y, 1.4 - EPS, 3.0, 9.0))
        ms.append(C(x, y, 1.4 + 9.0 - EPS, 1.4 + 9.4, 3.15, 32))
    return U(ms)


@solid
def net_reel():
    """A net reel on its A-frame stand: the drum full of net with its float line, the flanges and the hand crank."""
    ms = [B(-7.0, -4.0, 0, 7.0, 4.0, 0.8)]
    for x in (-6.0, 6.0):
        ms.append(ext_x([(-3.6, 0.8 - EPS), (3.6, 0.8 - EPS), (0.8, 8.0), (-0.8, 8.0)], x - 0.5, x + 0.5))
    ms.append(hcyl_x(-5.5, 5.5, 0, 7.0, 0.6, None))
    ms.append(hcyl_x(-4.6, 4.6, 0, 7.0, 3.6, 0.8 - EPS))
    for x in (-5.0, 5.0):
        ms.append(hcyl_x(x - 0.4, x + 0.4, 0, 7.0, 4.6, 0.8 - EPS))
    for x in np.arange(-4.2, 4.3, 0.6):
        ms.append(hcyl_x(x - 0.15, x + 0.15, 0, 7.0, 3.75, 0.8 - EPS, 24))
    ms.append(B(6.5 - EPS, -0.3, 7.0 - 0.3, 7.3, 0.3, 10.0))
    ms.append(B(7.3 - EPS, -0.3, 9.4, 8.4, 0.3, 10.0))
    return U(ms)


# ================================================================== 15. shipyard pack
@solid
def keel_block():
    """A drydock keel block: the concrete base with its lifting holes, two timber courses across and the soft cap
    on top, the wedges between."""
    ms = [B(-5.0, -4.0, 0, 5.0, 4.0, 5.0)]
    ms[0] = D(ms[0], [CY(-5, 5, x, 3.6, 0.5, 12) for x in (-2.6, 2.6)])
    z = 5.0
    for k, (a, b) in enumerate(((10.4, 2.4), (8.0, 2.0))):
        for i in range(3):
            if k == 0:
                ms.append(B(-a / 2, -3.8 + i * 2.6, z - EPS, a / 2, -3.8 + i * 2.6 + b, z + 1.6))
            else:
                ms.append(B(-4.0 + i * 2.8, -a / 2, z - EPS, -4.0 + i * 2.8 + b, a / 2, z + 1.6))
        z += 1.6
    ms.append(M.hull_points([(x, y, z - EPS) for x in (-1.6, 1.6) for y in (-3.6, 3.6)] + [(x, y, z + 1.0) for x in (-1.6, 0.6) for y in (-3.6, 3.6)]))
    ms.append(B(-4.0, -3.6, z - EPS, 4.0, 3.6, z + 0.8))
    return U(ms)


KB_CHANGE = 5.0


@solid
def plate_stack():
    """A stack of ship plate on dunnage: eight plates, each with its painted heat number and the torch-cut edges."""
    ms = [timber_y(-9.0, 9.0, x, 0, 1.6, 1.2) for x in (2.0, 16.0, 30.0)]
    z = 1.2 - EPS
    rng = np.random.default_rng(4)
    for k in range(8):
        dx, dy = rng.uniform(-0.4, 0.4, 2)
        ms.append(B(dx, -8.0 + dy, z, 32.0 + dx, 8.0 + dy, z + 0.6))
        z += 0.6 - EPS
    ms.append(B(4.0, -2.0, z - EPS, 10.0, 2.0, z + 0.15))
    return U(ms)


@solid
def profile_rack():
    """A rack of bulb-flat stiffeners for the panel line: the steel rack with its uprights, the bars lying in it."""
    bed = B(0, -6.0, 0, 40.0, 6.0, 1.8)
    bed = D(bed, [B(x + 0.6, -7, 0.8, x + 5.9, 7, 1.6) for x in np.arange(0.6, 39.0, 6.5)] if False else
            [B(x - 0.08, -7, 1.6, x + 0.08, 7, 2.0) for x in np.arange(0.6, 39.6, 1.3)])
    ms = [bed]
    for x in (2.0, 20.0, 38.0):
        for y in (-5.4, 5.4):
            ms.append(Bc(x, y, 1.8 - EPS, 1.0, 1.0, 6.0))
    for j in range(3):
        for i in range(5):
            y = -4.2 + i * 2.1
            z = 1.8 + j * 1.7
            ms.append(ext_x([(y - 0.25, z - EPS), (y + 0.25, z - EPS), (y + 0.25, z + 1.2), (y + 0.6, z + 1.4), (y + 0.25, z + 1.7), (y - 0.25, z + 1.7)],
                            0.4, 39.6))
    return U(ms)


# ================================================================== entries
_T = ["ho scale ship", "maritime", "harbor", "shipyard", "waterfront"]
ENTRIES = [
    entry("buoys", "L", "Channel Buoy Load", 1,
          "Four steel channel buoys for a 40 ft flatcar, fresh from the buoy depot: two red nun buoys (number 4) with "
          "their cones, lifting eyes and shoulder lugs, and two green can buoys (number 3) with the coaming, bolted "
          "manhole and three lifting eyes. Each has its fender band, weld seams, raised number board, reflective strips "
          "and mooring bail, standing on a planked shipping base. Wood below, red or green above, one colour change.",
          [_p("Nun-buoy", nun_buoy, WOOD, 2, (1.4, "Red")), _p("Can-buoy", can_buoy, WOOD, 2, (1.4, "Bambu Green"))],
          "19.99", "HO Scale Red Nun and Green Can Channel Buoys 4 pc | Harbor Flatcar Load | Printed | 1:87",
          ["channel buoys", "nun buoy", "can buoy", "coast guard"] + _T,
          _x("HO Scale Red Nun and Green Can Channel Buoys 4 pc Harbor Flatcar Load 1:87", "a 40 ft flatcar", ALL,
             "Red, Green, Wood"), scene=scene_buoys),
    entry("hullblock", "L", "Ship Hull Block Load", 1,
          "Two halves of a ship's double bottom and bilge block for a 40 ft flatcar, port and starboard, in red oxide "
          "primer on the way to the building berth: the bottom shell turning up through the bilge into the side shell, "
          "the floors and side girders with their lightening holes open at both ends, the tank top with bolted manholes, "
          "padeyes and air pipe stubs, the side frames on bracket toes, a side stringer on its brackets, raised weld "
          "seams and draught marks. On blocking (printed separately).",
          [_p("Hull-block", hull_block, "Maroon Red", 2), _p("Blocking", blocking_y, WOOD, 6)],
          "21.99", "HO Scale Ship Double Bottom Hull Block Pair | Shipyard Flatcar Load | Printed | 1:87",
          ["hull block", "ship section", "shipbuilding", "steel fabrication"] + _T,
          _x("HO Scale Ship Double Bottom Hull Block Pair Shipyard Flatcar Load 1:87", "a 40 ft flatcar", MOD,
             "Red Oxide, Wood"), scene=scene_hullblock),
    entry("marinediesel", "L", "Marine Diesel and Reduction Gear Load", 1,
          "A medium-speed inline eight marine diesel and its reverse-reduction gearbox for a 50 ft flatcar, each on its "
          "planked skid. The engine: bedplate and holding-down bolts, eight crankcase doors with relief valves, the fuel "
          "pumps on the camshaft ledge with their pipes up to eight cylinder heads under bolted rocker covers, the "
          "lagged exhaust manifold, the turbocharger and air silencer on the charge air cooler, the flywheel and "
          "turning gear, lube oil filters. The gearbox: split housing with its bolted flange, ribs, input coupling, "
          "output flange and thrust housing, oil cooler, breather and lifting eyes.",
          [_p("Marine-diesel", marine_diesel, WOOD, 1, (1.6, "Mistletoe Green")),
           _p("Reduction-gear", reduction_gear, WOOD, 1, (1.6, "Mistletoe Green"))],
          "24.99", "HO Scale Marine Diesel Engine and Reduction Gearbox | Shipyard Flatcar Load | Printed | 1:87",
          ["marine diesel", "ship engine", "diesel engine", "gearbox"] + _T,
          _x("HO Scale Marine Diesel Engine and Reduction Gearbox Shipyard Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Green, Wood"), scene=scene_marinediesel),
    entry("rudder", "L", "Ship Rudder and Tailshaft Load", 1,
          "A ship's rudder and propeller tailshaft for a 53 ft flatcar. The rudder stands on its leading edge in cradle "
          "saddles: aerofoil blade tapering to a rounded tip, the stock with bearing sleeve and coupling palm, raised "
          "weld seams on both faces, zinc anodes, drain plugs and lifting lugs. The tailshaft lies in four V-cradles: "
          "coupling flange with bolt holes, two bronze liners, the taper with its keyway, the thread and the propeller "
          "nut. Goes with the Ship Propeller Load.",
          [_p("Rudder", rudder, WOOD, 1, (1.6, "Dark Red")), _p("Tailshaft", tailshaft, WOOD, 1, (1.6, "Silver"))],
          "19.99", "HO Scale Ship Rudder and Propeller Tailshaft | Shipyard Flatcar Load | Printed | 1:87",
          ["ship rudder", "tailshaft", "propeller shaft", "marine parts"] + _T,
          _x("HO Scale Ship Rudder and Propeller Tailshaft Shipyard Flatcar Load 1:87", "a 53 ft flatcar", ALL,
             "Red, Silver, Wood"), scene=scene_rudder),
    entry("kortnozzle", "L", "Kort Nozzles Load", 1,
          "Three towboat Kort nozzles for a 40 ft flatcar, lying on their inlets on planked bases: the ducted 19A section "
          "with its bulbous inlet, throat and thin trailing edge, the stainless liner band, the headbox with its bolted "
          "mounting flange and gussets, outer ring seams, zinc anodes and lifting eyes. Wood below, black above.",
          [_p("Kort-nozzle", kort_nozzle, WOOD, 3, (1.4, "Black"))],
          "18.99", "HO Scale Towboat Kort Nozzles 3 pc | River Shipyard Flatcar Load | Printed | 1:87",
          ["kort nozzle", "towboat", "tugboat", "river towing"] + _T,
          _x("HO Scale Towboat Kort Nozzles 3 pc River Shipyard Flatcar Load 1:87", "a 40 ft flatcar", MOD,
             "Black, Wood"), scene=scene_kortnozzle),
    entry("windlass", "L", "Anchor Windlass and Mooring Winch Load", 1,
          "A ship's anchor windlass and mooring winch for a 40 ft flatcar, each on its bedplate and planked skid. The "
          "windlass: two wildcats with chain whelps, band brakes with spindles and handwheels, dog clutches and levers, "
          "the gear case with its hydraulic motor and pipes, bearing pedestals, warping heads, chain stoppers and "
          "spurling pipe bells. The winch: the barrel wound with mooring wire, flanges, band brake, gear case, motor and "
          "warping head.",
          [_p("Windlass", windlass, WOOD, 1, (1.6, "Marine Blue")), _p("Mooring-winch", mooring_winch, WOOD, 1, (1.6, "Marine Blue"))],
          "21.99", "HO Scale Ship Anchor Windlass and Mooring Winch | Deck Machinery Flatcar Load | Printed | 1:87",
          ["anchor windlass", "mooring winch", "deck machinery", "ship parts"] + _T,
          _x("HO Scale Ship Anchor Windlass and Mooring Winch Deck Machinery Flatcar Load 1:87", "a 40 ft flatcar", ALL,
             "Blue, Wood"), scene=scene_windlass),
    entry("pilothouse", "L", "Towboat Pilothouse and Stacks Load", 1,
          "A river towboat's pilothouse module and its twin exhaust stacks for a 40 ft flatcar, headed for the yard. The "
          "pilothouse: raked front windows and side windows in raised frames, wraparound visor, side doors with "
          "portholes, roof with drip rim and railings, radar scanner, twin searchlights, air horn, sidelight boards, "
          "gooseneck vents, lifting padeyes, the folded mast and the ladder up the back. Red below the sills, white "
          "above. The stacks: oval raked casings with seams, black top bands, rain caps, exhaust pipes, rungs and the "
          "whistle bracket.",
          [_p("Pilothouse", pilothouse, "Red", 1, (10.6, "White")), _p("Stack", towboat_stack, "Red", 2, (22.8, "Black"))],
          "22.99", "HO Scale Towboat Pilothouse and Twin Stacks | River Shipyard Flatcar Load | Printed | 1:87",
          ["pilothouse", "towboat", "tugboat", "wheelhouse"] + _T,
          _x("HO Scale Towboat Pilothouse and Twin Stacks River Shipyard Flatcar Load 1:87", "a 40 ft flatcar", MOD,
             "Red, White, Black"), scene=scene_pilothouse),
    entry("scotchboiler", "L", "Scotch Marine Boilers Load", 1,
          "Two new two-furnace Scotch marine boilers for a 40 ft flatcar, from the boiler shop to the shipyard: the "
          "riveted shells with their seams, front plates with the furnace mouths, doors, hinges and latches, the tube "
          "ends of the tube nest, stay nuts, manholes and rivet rings round both end plates; steam stop valve with "
          "handwheel, twin safety valve chest and top manhole; on saddles on a planked base. Steam era to the 1950s.",
          [_p("Scotch-boiler", scotch_boiler, WOOD, 2, (1.4, "Black"))],
          "21.99", "HO Scale Scotch Marine Boilers Pair | Steam Era Shipyard Flatcar Load | Printed | 1:87",
          ["scotch boiler", "marine boiler", "steam boiler", "steamship"] + _T,
          _x("HO Scale Scotch Marine Boilers Pair Steam Era Shipyard Flatcar Load 1:87", "a 40 ft flatcar", STEAM,
             "Black, Wood"), scene=scene_scotchboiler),
    entry("cutterhead", "L", "Dredge Cutterhead and Pontoon Pipe Load", 1,
          "A cutter suction dredge's cutterhead and two pipeline pontoons for a 50 ft flatcar. The cutterhead stands on "
          "its back ring: five helical arms sweeping in to the nose hub, a row of tooth adapters and pick-point teeth on "
          "every arm, wear segments, bolted nose cap. Each pontoon: two float drums with dished ends, seams and lifting "
          "eyes, the cross frames, the discharge pipe on saddles with flanged ends and joint, the walkway grating with "
          "its rail, bitts at both ends. Orange floats, black frame and pipe.",
          [_p("Cutterhead", cutterhead, WOOD, 1, (1.4, "Sunflower Yellow")), _p("Pontoon-pipe", pontoon_pipe, "Pumpkin Orange", 2, (9.2, "Black"))],
          "22.99", "HO Scale Dredge Cutterhead and Pipeline Pontoons 3 pc | Marine Flatcar Load | Printed | 1:87",
          ["dredge", "cutterhead", "dredge pipe", "pontoon"] + _T,
          _x("HO Scale Dredge Cutterhead and Pipeline Pontoons 3 pc Marine Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Yellow, Orange, Black"), scene=scene_cutterhead),
    entry("whirley", "S", "Dockside Whirley Crane", 1,
          "A dockside whirley crane kit about 190 mm tall with its boom up: the portal straddling one track on two "
          "printed-flat side frames (box legs with flanges and rivets, X bracing, sill beams on two-wheel trucks, head "
          "girders, a ladder), the portal deck with plate girders, roller path and railings, the revolving house with "
          "corrugated sides, sliding doors, louvres, operator's cab, counterweight and the A-frame with its sheaves, the "
          "150 mm lattice boom with foot bosses and sheave head, and the hook block. Glue the side frames to the deck "
          "ends; the house sits on the roller path, the boom pins in the foot lugs at any angle.",
          [_p("Portal-side-frame", portal_side, "Sunflower Yellow", 2), _p("Portal-deck", portal_deck, "Sunflower Yellow", 1),
           _p("Crane-house", crane_house, "Dark Blue", 1), _p("Boom", crane_boom, "Sunflower Yellow", 1),
           _p("Hook-block", hook_block_small, "Black", 1)],
          "44.99", "HO Scale Dockside Whirley Crane Kit | Harbor Port Shipyard Scenery | 3D Printed | 1:87",
          ["whirley crane", "portal crane", "dockside crane", "port crane"] + _T,
          _x("HO Scale Dockside Whirley Crane Kit Harbor Port Shipyard Scenery 1:87", "scenery (about 190 mm tall)", ALL,
             "Yellow, Blue"), scene=scene_whirley,
          views={"hero": [-35, 22, 50, 0.95, [0, 0, 0]], "rear": [145, 24, 50, 0.95, [0, 0, 0]]}),
    entry("rangelight", "S", "Channel Range Light Towers", 1,
          "A pair of channel range light towers, rear (about 88 mm) and front (about 58 mm): four-leg steel lattices on "
          "concrete pier footings with anchor bolts, X bracing and girts, the slatted daymark with its raised centre "
          "stripe, the top platform on knee braces with grating and railing, the lantern, solar panel and battery box, "
          "and the ladder with cage hoops. Galvanized gray below, red from the daymark up, one colour change each.",
          [_p("Rear-range-tower", range_tower, "Gray", 1, (RT_REAR_CHANGE, "Red")),
           _p("Front-range-tower", range_tower_front, "Gray", 1, (RT_FRONT_CHANGE, "Red"))],
          "24.99", "HO Scale Channel Range Light Towers Pair | Harbor Waterfront Scenery | 3D Printed | 1:87",
          ["range light", "light tower", "navigation light", "daymark"] + _T,
          _x("HO Scale Channel Range Light Towers Pair Harbor Waterfront Scenery 1:87", "scenery (58 and 88 mm tall)", ALL,
             "Gray, Red"), scene=scene_rangelight),
    entry("fishhouse", "S", "Fish House on Pilings", 1,
          "A New England style fish house on its timber wharf, one piece, 66 x 48 mm and 52 mm tall: pilings on their "
          "water base with cross bracing, walers, stringers and a plank deck; the house in cedar shingles with corner "
          "boards, a big sliding door on its track facing the water, six-light windows, a loft door in the gable under "
          "the hoisting beam, a shingled roof with ridge board and stovepipe, floats hung on the wall, a gin pole and "
          "boom, a ladder down to the water, bollards and cleats. Black pilings, red above, one colour change.",
          [_p("Fish-house", fish_house, "Black", 1, (FH_CHANGE, "Dark Red"))],
          "29.99", "HO Scale Fish House on Pilings | Shingled Harbor Shack Waterfront Building | 3D Printed | 1:87",
          ["fish house", "fishing shack", "lobster shack", "wharf"] + _T,
          _x("HO Scale Fish House on Pilings Shingled Harbor Shack Waterfront Building 1:87", "scenery (66 x 48 mm)", ALL,
             "Black, Red"), scene=scene_fishhouse),
    entry("dockgear", "D", "Dock Hardware Pack", 2,
          "Nineteen pieces of wharf hardware: two cast double bitts, four mushroom bollards, six cleats, two stacks of "
          "old tyre fenders, two Panama chocks, a dock box with hinged lid and hasp, and two life ring posts with the "
          "ring and its coiled throw line.",
          [_p("Double-bitt", double_bitt, "Black", 2), _p("Mushroom-bollard", mushroom_bollard, "Black", 4),
           _p("Cleat", dock_cleat, "Black", 6), _p("Tire-fenders", tire_fender_stack, "Black", 2),
           _p("Panama-chock", panama_chock, "Black", 2), _p("Dock-box", dock_box, "White", 1),
           _p("Life-ring-post", life_ring_stand, "Mandarin Orange", 2)],
          "12.99", "HO Scale Dock Hardware 19 pc | Bitts Bollards Cleats Fenders Life Rings | Harbor Details | 1:87",
          ["bollards", "cleats", "mooring bitts", "life ring"] + _T,
          _x("HO Scale Dock Hardware 19 pc Bitts Bollards Cleats Fenders Harbor Details 1:87", "detail parts", ALL,
             "Black, White, Orange")),
    entry("lobstergear", "D", "Lobster and Fishing Gear Pack", 2,
          "Gear for the fish house and the wharf: two stacks of three wire lobster traps with their mesh, heads, bait "
          "doors and bungees, a rack of six lobster buoys on spindles to paint in your own colours, two stacks of fish "
          "totes, three bait barrels on a pallet and a net reel on its stand.",
          [_p("Lobster-traps", lobster_trap_stack, "Sunflower Yellow", 2), _p("Buoy-rack", buoy_rack, "White", 1),
           _p("Fish-totes", fish_tote_stack, "Cobalt Blue", 2), _p("Bait-barrels", bait_drums, WOOD, 1, (1.4, "Marine Blue")),
           _p("Net-reel", net_reel, "Mistletoe Green", 1)],
          "12.99", "HO Scale Lobster Traps, Buoys, Fish Totes, Bait Barrels, Net Reel 7 pc | Harbor Details | 1:87",
          ["lobster traps", "lobster buoys", "fishing gear", "fish totes"] + _T,
          _x("HO Scale Lobster Traps Buoys Fish Totes Bait Barrels Net Reel 7 pc Harbor 1:87", "detail parts", ALL,
             "Yellow, White, Blue, Green")),
    entry("shipyard", "D", "Shipyard Keel Blocks and Steel Pack", 2,
          "Building berth details: four drydock keel blocks (concrete bases with lifting holes, two timber courses and "
          "the soft cap; gray below, timber above), a stack of eight ship plates on dunnage with heat numbers, and a rack "
          "of bulb-flat stiffeners for the panel line. Goes with the Ship Hull Block Load.",
          [_p("Keel-block", keel_block, "Gray", 4, (KB_CHANGE, WOOD)), _p("Plate-stack", plate_stack, WOOD, 1, (1.2, "Iron Gray Metallic")),
           _p("Profile-rack", profile_rack, "Sunflower Yellow", 1, (1.8, "Iron Gray Metallic"))],
          "11.99", "HO Scale Shipyard Keel Blocks, Ship Plate Stack, Stiffener Rack 6 pc | Shipbuilding Details | 1:87",
          ["keel blocks", "drydock", "ship plate", "shipbuilding"] + _T,
          _x("HO Scale Shipyard Keel Blocks Ship Plate Stack Stiffener Rack 6 pc 1:87", "detail parts", ALL,
             "Gray, Wood, Iron Gray")),
]
