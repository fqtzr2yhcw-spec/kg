"""Fine-detail series: steel industry. Mill products and plant parts shipped as loads (slabs, billets, a furnace
roof, graphite electrodes, a scrap bucket, slag pots, caster segments, a converter vessel, seamless pipe and rail
bundles, a tundish), mill scenery (hot blast stove, dust catcher, ladle preheater, coke quench tower) and mill
detail packs. For the 0.2 mm nozzle."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .kit import (S2, ball, B, Bc, C, CX, CY, D, EPS, U, band_x, band_y, bar, ext_x, ext_y, ext_z, ft, girth_z, handrail,
                  hcyl_x, hcyl_y, hexz, inch, ladder, louvres_x, louvres_y, nameplate_x, nameplate_y, pallet, rev,
                  ring_z, tank_z, timber, timber_y, crate, bolts_ring, door_x, door_y)
from .base import _p, car, entry, piece as solid, put


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


MOD = "Transition / Modern (1950s-present)"
ALL = "Steam / Modern (1900s-present)"


@solid
def blocking_y(W=30.0, s=2.0, h=1.6):
    return timber_y(-W / 2, W / 2, 0, 0, s, h)


# ================================================================== 1. slabs
def slab(x0, L, y, z, W=16.0, T=2.6, seed=0):
    """A cast slab: its rolled edges rounded, torch-cut ends with drag lines, the heat number welded on top."""
    m = B(x0, y - W / 2, z, x0 + L, y + W / 2, z + T)
    for x in (x0, x0 + L):                                       # drag lines on the cut ends
        for zz in np.arange(z + 0.4, z + T - 0.2, 0.45):
            m = D(m, B(x - 0.08, y - W / 2 + 0.3, zz, x + 0.08, y + W / 2 - 0.3, zz + 0.12))
    ms = [m]
    rng = np.random.default_rng(seed)
    for k in range(5):                                           # heat number paint-stick blobs
        ms.append(B(x0 + 4.0 + k * 1.1, y - 0.4, z + T - EPS, x0 + 4.8 + k * 1.1, y + 0.4 + 0.3 * rng.random(), z + T + 0.15))
    return U(ms)


@solid
def slab_stack():
    """Four slabs 70 mm long stacked on dunnage, a dunnage course between each."""
    L, T = 70.0, 2.6
    ms = []
    z = 0.0
    for k in range(4):
        ms += [B(x - 1.5, -8.6, z, x + 1.5, 8.6, z + 1.2) for x in (4.0, 24.0, 46.0, 66.0)]
        z += 1.2 - EPS
        ms.append(slab(0.0, L, 0, z, 16.0, T, k))
        z += T - EPS
    return U(ms)


def scene_slabs():
    s, zd, L = car(53.0)
    put(s, slab_stack(), "Iron Gray Metallic", None, L / 2 - 37.0, 0, zd)
    put(s, slab_stack(), "Iron Gray Metallic", None, L / 2 + 37.0, 0, zd)
    return s


# ================================================================== 2. billet bundles
@solid
def billet_bundle(n=5, rows=3, L=130.0, s=1.9):
    """A bundle of square billets, the corners chamfered so every billet reads, banded in five places, the
    ends cut square with their tags."""
    ms = []
    for r in range(rows):
        for i in range(n):
            y = (i - (n - 1) / 2) * (s - 0.05)
            z = r * (s - 0.05)
            sec = [(y - s / 2 + 0.25, z), (y + s / 2 - 0.25, z), (y + s / 2, z + 0.25), (y + s / 2, z + s - 0.25),
                   (y + s / 2 - 0.25, z + s), (y - s / 2 + 0.25, z + s), (y - s / 2, z + s - 0.25), (y - s / 2, z + 0.25)]
            ms.append(ext_x(sec, 0.0 + 0.3 * ((i + r) % 3), L - 0.3 * ((i * 2 + r) % 3)))
    m = U(ms)
    W, H = n * (s - 0.05) + 0.05, rows * (s - 0.05) + 0.05
    for x in np.linspace(10.0, L - 10.0, 5):
        m = m + band_x(x, 0, 0, W, H, 0.15, 0.45)
    m = m + B(L - 0.1, -0.6, H - 1.4, L + 0.15, 0.6, H - 0.5)          # the tag
    return m


def scene_billets():
    s, zd, L = car(50.0)
    for x in (L / 2 - 50.0, L / 2, L / 2 + 50.0):
        put(s, blocking_y(14.0), "Cocoa Brown", None, x, 0, zd)
    for o in (-1, 1):
        put(s, billet_bundle(), "Copper Brown Metallic", None, L / 2, o * 5.0, zd + 1.6)
    return s


# ================================================================== 3. EAF roof
@solid
def eaf_roof(R=20.0):
    """An electric arc furnace roof: the water-cooled pipe coils round the dome, the refractory delta with its
    three electrode ports, the fume port with its collar, the rim with its water header and hose fittings, the
    four lifting lugs; on its cradle beams."""
    zb = 1.6
    ms = [B(-R * 0.8, y - 1.2, 0, R * 0.8, y + 1.2, zb) for y in (-R * 0.66, -R * 0.22, R * 0.22, R * 0.66)]
    prof = [(0.0, zb - EPS), (R, zb - EPS), (R, zb + 1.4)]
    n = 7
    for i in range(n):                                            # pipe coils: scallops climbing the dome
        r0 = R - 0.6 - i * (R - 8.0) / n
        r1 = R - 0.6 - (i + 1) * (R - 8.0) / n
        z0 = zb + 1.4 + i * 4.4 / n
        z1 = zb + 1.4 + (i + 1) * 4.4 / n
        prof += [(r0, z0 + 0.15), ((r0 + r1) / 2 + 0.15, (z0 + z1) / 2 + 0.35), (r1, z1)]
    prof += [(7.0, zb + 6.0), (4.6, zb + 8.6), (0.0, zb + 8.6)]
    m = rev(prof, 96)
    ports = [C(2.7 * math.cos(a), 2.7 * math.sin(a), zb + 2.0, zb + 12.0, 1.2, 24) for a in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6)]
    m = D(m, *ports)
    ms.append(m)
    for a in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6):     # port rings
        ms.append(ring_z(2.7 * math.cos(a), 2.7 * math.sin(a), zb + 8.6 - EPS, zb + 9.0, 1.6, 1.2, 24))
    ms.append(D(Bc(12.0, -3.0, zb + 3.0, 4.6, 4.6, 3.8 + 1.0), Bc(12.0, -3.0, zb + 3.0, 3.4, 3.4, 6.0)))  # fume port collar
    ms.append(rev([(R - 0.1, zb + 1.4 - EPS), (R + 0.3, zb + 1.4 - EPS), (R + 0.3, zb + 2.2), (R - 0.1, zb + 2.6)], 96))  # header
    for a in np.linspace(0, 2 * math.pi, 13)[:-1]:
        ms.append(C((R - 0.2) * math.cos(a), (R - 0.2) * math.sin(a), zb + 2.0, zb + 2.8, 0.3, 8))
    for a in np.linspace(0, 2 * math.pi, 5)[:-1] + math.pi / 4:   # lifting lugs
        x, y = (R - 1.0) * math.cos(a), (R - 1.0) * math.sin(a)
        ms.append(D(M.hull_points([(x + d * math.sin(a), y - d * math.cos(a), z) for d in (-0.3, 0.3) for z in (zb + 1.4 - EPS,)] +
                                  [(x + d * math.sin(a) + e * math.cos(a), y - d * math.cos(a) + e * math.sin(a), zb + 3.6)
                                   for d in (-0.3, 0.3) for e in (-1.0, 1.0)] +
                                  [(x + d * math.sin(a) + e * math.cos(a), y - d * math.cos(a) + e * math.sin(a), zb + 1.4 - EPS)
                                   for d in (-0.3, 0.3) for e in (-1.5, 1.5)]),
                    C(0, 0, -1, 1, 0.4, 12).rotate([90, 0, 0]).rotate([0, 0, math.degrees(a) + 90]).translate([x, y, zb + 2.7])))
    return U(ms)


def scene_eafroof():
    s, zd, L = car(50.0)
    put(s, eaf_roof(), "Iron Gray Metallic", None, L / 2, 0, zd)
    return s


# ================================================================== 4. graphite electrodes
@solid
def electrode_skid(n=3, L=32.0, r=3.4):
    """Three graphite electrode columns on a skid: the bodies with their threaded sockets in the ends, the
    machined end bands, the V saddles on two timbers, the steel bands."""
    zb = 1.2
    ms = [B(x - 1.0, -12.0, 0, x + 1.0, 12.0, zb) for x in (1.0, L / 3, 2 * L / 3, L - 1.0)]
    for i in range(n):
        y = (i - (n - 1) / 2) * (2 * r + 0.6)
        ms.append(hcyl_x(0.0, L, y, zb + r, r, zb - EPS))
        for x in (0.6, L - 0.6):                                  # end bands
            ms.append(hcyl_x(x - 0.6, x + 0.6, y, zb + r, r + 0.1, zb - EPS))
    m = U(ms)
    sockets = []
    for i in range(n):
        y = (i - (n - 1) / 2) * (2 * r + 0.6)
        for x0, x1 in ((-1.0, 2.0), (L - 2.0, L + 1.0)):
            sockets.append(CX(x0, x1, y, zb + r, 1.6, 32))
    m = D(m, *sockets)
    circ = [((i - (n - 1) / 2) * (2 * r + 0.6), zb + r, r) for i in range(n)]
    for x in (6.0, L - 6.0):
        m = m + hull_band(circ, x, zb)
    return m


def hull_band(circles, x, base, w=0.45, t=0.15):
    """A steel band round a group of round bars (y, z, r) at x, stopping at base."""
    def pts(d):
        return [(y + (r + d) * math.cos(a), z + (r + d) * math.sin(a)) for y, z, r in circles
                for a in np.linspace(0, 2 * math.pi, 32)]
    band = M.extrude(CS.hull_points(pts(t)), w) - M.extrude(CS.hull_points(pts(-0.05)), w + 2).translate([0, 0, -1])
    band = band.transform(np.array([[0, 0, 1, x - w / 2], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    return band.trim_by_plane((0, 0, 1), base)


def scene_electrodes():
    s, zd, L = car(50.0)
    for i in range(4):
        put(s, electrode_skid(), "Cocoa Brown", (1.2, "Black"), 22.0 + i * 38.0, 0, zd)
    return s


# ================================================================== 5. scrap charging bucket
@solid
def scrap_bucket(R=13.0, H=16.0):
    """A clamshell scrap charging bucket: the ribbed shell with its top and middle bands, the two clamshell
    bottom halves (their seam and hinge bosses), the feet, the trunnions with gussets and the two-leg bail."""
    ms = [C(0, 0, 0, 1.2, R - 3.0, 64)]
    for a in np.linspace(0, 2 * math.pi, 5)[:-1] + math.pi / 4:                # feet
        ms.append(Bc((R - 1.6) * math.cos(a), (R - 1.6) * math.sin(a), 0, 2.6, 2.6, 5.4).rotate([0, 0, 0]))
    ms.append(C(0, 0, 1.2 - EPS, 4.2, R - 3.0, 64, R))              # clamshell halves, 45 degrees
    ms.append(D(C(0, 0, 4.2 - EPS, H, R, 72), C(0, 0, 5.0, H + 1, R - 1.0, 72)))
    m = U(ms)
    m = D(m, B(-R - 1, -0.12, 1.25, R + 1, 0.12, 4.2))
    ms = [m]
    for x in (-R + 1.6, R - 1.6):                                   # hinge bosses on the seam
        ms.append(CY(-0.6, 0.6, x, 4.0, 0.6, 16))
    ms.append(girth_z(0, 0, H - 0.4, R, 0.8, 0.4))
    ms.append(girth_z(0, 0, 9.6, R, 0.6, 0.3))
    for a in np.linspace(0, 2 * math.pi, 17)[:-1]:                    # ribs
        ms.append(M.hull_points([((R - 0.1) * math.cos(a) + d * math.sin(a), (R - 0.1) * math.sin(a) - d * math.cos(a), z)
                                 for d in (-0.25, 0.25) for z in (5.6, H - 0.8)] +
                                [((R + 0.35) * math.cos(a) + d * math.sin(a), (R + 0.35) * math.sin(a) - d * math.cos(a), z)
                                 for d in (-0.25, 0.25) for z in (5.95, H - 0.8)]))
    for o in (-1, 1):                                                 # trunnions, their gussets, the bail legs
        ms.append(M.hull_points([(o * R * 0.98, y, z) for y in (-1.2, 1.2) for z in (H - 6.0, H - 2.0)] +
                                [(o * (R + 1.4), y, z) for y in (-1.0, 1.0) for z in (H - 4.6, H - 2.0)]))
        ms.append(CX(o * (R + 1.4) - (o > 0) * EPS - (o < 0) * 0.8, o * (R + 1.4) + (o > 0) * 0.8 + (o < 0) * EPS, 0, H - 2.6, 0.9, 24) +
                  B(min(o * (R + 1.4), o * (R + 2.2)), -0.9, H - 3.5, max(o * (R + 1.4), o * (R + 2.2)), 0.9, H - 2.6))
        ms.append(bar((o * (R + 1.8), 0, H - 2.6), (0, 0, H - 2.6 + R + 1.9), 1.0))
    ze = H - 2.6 + R + 1.9
    ms.append(C(0, 0, ze - 0.8, ze + 1.2, 1.2, 24) - CY(-2, 2, 0, ze + 0.2, 0.55, 16))   # bail eye
    return U(ms)


def scene_scrapbucket():
    s, zd, L = car(50.0)
    for x in (L / 2 - 32.0, L / 2 + 32.0):
        put(s, scrap_bucket(), "Iron Gray Metallic", None, x, 0, zd)
    return s


# ================================================================== 6. slag pots
@solid
def slag_pot(R=9.0, H=11.0):
    """A cast slag pot: the bowl flaring at 30 degrees with its thick lip, the cast ribs, the foot ring, the two
    trunnions with their flanges and the tipping lugs."""
    r0 = R - H * math.tan(math.radians(30))
    ms = [rev([(0, 0), (r0 + 0.8, 0), (r0 + 0.8, 0.8), (r0, 0.8), (R, H), (R + 0.6, H), (R + 0.6, H + 1.0),
               (R - 1.0, H + 1.0), (r0 - 0.2, 2.0), (0, 2.0)], 72)]
    for a in np.linspace(0, 2 * math.pi, 13)[:-1]:
        c, s_ = math.cos(a), math.sin(a)
        ms.append(M.hull_points([((r0 - 0.1) * c + d * s_, (r0 - 0.1) * s_ - d * c, 0.8 - EPS) for d in (-0.3, 0.3)] +
                                [((r0 + 0.6) * c + d * s_, (r0 + 0.6) * s_ - d * c, 0.8 - EPS) for d in (-0.3, 0.3)] +
                                [((R - 0.1) * c + d * s_, (R - 0.1) * s_ - d * c, H) for d in (-0.3, 0.3)] +
                                [((R + 0.5) * c + d * s_, (R + 0.5) * s_ - d * c, H) for d in (-0.3, 0.3)]))
    for o in (-1, 1):
        zt = H - 3.0
        rr = r0 + (R - r0) * zt / H
        ms.append(M.hull_points([(o * (rr - 0.4), y, z) for y in (-1.6, 1.6) for z in (zt - 3.0, zt + 1.4)] +
                                [(o * (rr + 1.6), y, z) for y in (-1.1, 1.1) for z in (zt - 1.3, zt + 1.1)]))
        ms.append(hcyl_x(min(o * (rr + 1.6), o * (rr + 2.6)) - EPS, max(o * (rr + 1.6), o * (rr + 2.6)) + EPS, 0, zt, 1.0))
        ms.append(hcyl_x(min(o * (rr + 2.6), o * (rr + 3.0)), max(o * (rr + 2.6), o * (rr + 3.0)), 0, zt, 1.4))
        ms.append(B(min(o * (r0 + 0.4), o * (rr + 3.2)), -3.6, 0, max(o * (r0 + 0.4), o * (rr + 3.2)), 3.6, zt - 1.6))   # cradle pier
        ms.append(B(min(o * (rr + 1.4), o * (rr + 3.2)), -1.6, zt - 1.6 - EPS, max(o * (rr + 1.4), o * (rr + 3.2)), 1.6, zt))
    zt = H - 3.0
    rr = r0 + (R - r0) * zt / H
    ms.append(B(-(rr + 3.2), -5.0, 0, rr + 3.2, 5.0, 0.8))                       # the cradle's base frame
    return U(ms)


def scene_slagpots():
    s, zd, L = car(50.0)
    for i in range(3):
        put(s, slag_pot(), "Iron Gray Metallic", None, 34.0 + i * 54.0, 0, zd)
    return s


# ================================================================== 7. caster segments
@solid
def caster_segment(L=24.0, W=14.0):
    """One half of a continuous caster segment, rolls up: the base frame, the side plates with their bearing
    chocks at every roll, the row of split rolls, the cylinder clevises at the corners, the water manifold."""
    ms = [B(0, -W / 2, 0, L, W / 2, 1.2)]
    for o in (-1, 1):
        ms.append(B(0, o * (W / 2 - 0.8) - 0.4, 1.2 - EPS, L, o * (W / 2 - 0.8) + 0.4, 5.2))
    xs = np.linspace(2.0, L - 2.0, 9)
    for x in xs:
        ms.append(hcyl_y(-W / 2 + 1.2 - EPS, -0.1, x, 4.2, 0.95, 1.2 - EPS))   # split rolls
        ms.append(hcyl_y(0.1, W / 2 - 1.2 + EPS, x, 4.2, 0.95, 1.2 - EPS))
        ms.append(hcyl_y(-0.2, 0.2, x, 4.2, 0.6, 1.2 - EPS))
        for o in (-1, 1):                                             # bearing chocks
            ms.append(B(x - 0.7, min(o * (W / 2 - 0.8), o * (W / 2 + 0.1)), 2.8, x + 0.7, max(o * (W / 2 - 0.8), o * (W / 2 + 0.1)), 5.0))
    for x in (0.8, L - 0.8):
        for o in (-1, 1):
            ms.append(C(x, o * (W / 2 - 0.8), 5.2 - EPS, 6.4, 0.7, 16))
            ms.append(B(x - 0.6, o * (W / 2 - 0.8) - 0.2, 6.4 - EPS, x + 0.6, o * (W / 2 - 0.8) + 0.2, 7.2))
    ms.append(hcyl_x(1.0, L - 1.0, -W / 2 - 0.5, 0.8, 0.7, 0.0))          # water manifold
    for x in xs:
        ms.append(B(x - 0.15, -W / 2 - 0.3, 0.8, x + 0.15, -W / 2 + EPS, 2.6))
    return U(ms)


def scene_casterseg():
    s, zd, L = car(50.0)
    for i in range(6):
        put(s, caster_segment(), "Iron Gray Metallic", None, 14.0 + i * 26.0 + (i // 3) * 6.0, 0, zd)
    return s


# ================================================================== 8. converter vessel
@solid
def converter(R=19.0):
    """A small steelmaking converter upright on its cradle: the barrel with its cooling-fin bands, the conical
    top and the mouth's lip ring, the dished bottom on the skirt, the trunnion ring with its stiffeners and the
    two trunnion pins on gussets, the tap hole on the cone, lifting lugs."""
    zs = 3.0
    zb0, zb1, zc = zs + 3.0, zs + 30.0, zs + 42.0
    rm = R * 0.55
    ms = [B(-R - 1.0, -R - 1.0, 0, R + 1.0, R + 1.0, 1.0)]
    ms.append(C(0, 0, 1.0 - EPS, zs, R - 3.0, 72))                             # skirt
    ms.append(rev([(0, zs - EPS), (R - 3.0, zs - EPS), (R, zb0)] + [(R, zb1), (rm, zc), (rm + 0.9, zc), (rm + 0.9, zc + 1.2),
               (rm - 1.6, zc + 1.2), (R - 1.6, zb1 - 1.0), (R - 1.6, zb0 + 1.0), (0, zb0 + 1.0)], 96))
    for z in np.arange(zb0 + 2.0, zb1 - 1.0, 2.4):
        if abs(z - (zb0 + zb1) / 2) > 4.0:
            ms.append(girth_z(0, 0, z, R, 0.5, 0.3))
    zt = (zb0 + zb1) / 2
    ms.append(rev([(R - 0.2, zt - 4.6), (R + 0.6, zt - 4.6), (R + 3.2, zt - 2.0), (R + 3.2, zt + 2.0), (R - 0.2, zt + 2.0)], 96))
    for a in np.linspace(0, 2 * math.pi, 17)[:-1]:
        ms.append(M.hull_points([((R + 0.4) * math.cos(a) + d * math.sin(a), (R + 0.4) * math.sin(a) - d * math.cos(a), z)
                                 for d in (-0.2, 0.2) for z in (zt + 2.0 - EPS, zt + 2.4)] +
                                [((R + 3.0) * math.cos(a) + d * math.sin(a), (R + 3.0) * math.sin(a) - d * math.cos(a), zt + 2.0 - EPS)
                                 for d in (-0.2, 0.2)]))
    for o in (-1, 1):
        ms.append(M.hull_points([(o * (R + 3.0), y, z) for y in (-2.6, 2.6) for z in (zt - 2.0, zt + 2.0)] +
                                [(o * (R + 7.4), y, z) for y in (-1.8, 1.8) for z in (zt + 2.4, zt + 4.0)]))
        ms.append(hcyl_x(min(o * (R + 6.0), o * (R + 8.2)), max(o * (R + 6.0), o * (R + 8.2)), 0, zt + 3.9, 1.5, zt + 2.4))
    a = math.radians(30)                                                    # tap hole on the cone
    zh = zb1 + 6.0
    rr = R + (rm - R) * (zh - zb1) / (zc - zb1)
    ms.append(M.hull_points([(rr * math.cos(a) - 0.6 * math.cos(a), rr * math.sin(a) - 0.6 * math.sin(a), z) for z in (zh - 1.8, zh + 1.8)] +
                            [((rr + 2.0) * math.cos(a) + d * math.sin(a), (rr + 2.0) * math.sin(a) - d * math.cos(a), zh + 0.6) for d in (-1.0, 1.0)] +
                            [((rr + 2.0) * math.cos(a) + d * math.sin(a), (rr + 2.0) * math.sin(a) - d * math.cos(a), zh - 0.4) for d in (-1.0, 1.0)]))
    return U(ms)


def scene_converter():
    s, zd, L = car(50.0)
    put(s, converter(), "Iron Gray Metallic", None, L / 2, 0, zd)
    return s


# ================================================================== 9. seamless pipe bundles
@solid
def pipe_bundle(L=120.0, r=1.25, n=4):
    """A hex bundle of seamless pipe: each pipe's bore showing at the ends, the bottom row keeled to the plate,
    the rows nested, banded in five places, the mill's end caps on a few."""
    ms, bores = [], []
    rows = 2 * n - 1
    p = 2 * r - 0.08
    for j in range(rows):
        k = n + j if j < n else 3 * n - 2 - j
        z = r + j * p * math.sqrt(3) / 2
        for i in range(k):
            y = (i - (k - 1) / 2) * p
            ms.append(hcyl_x(0.3 * ((i + j) % 2), L - 0.3 * ((i + 2 * j) % 2), y, z, r, 0.0 if j == 0 else None))
            bores.append(CX(-1, L + 1, y, z, r * 0.62, 20))
    m = D(U(ms), *bores)
    H = r + (rows - 1) * p * math.sqrt(3) / 2 + r
    W = (2 * n - 1) * p + 0.1
    outer, inner = [], []
    for j in range(rows):
        k = n + j if j < n else 3 * n - 2 - j
        z = r + j * p * math.sqrt(3) / 2
        for i in (0, k - 1):
            y = (i - (k - 1) / 2) * p
            outer += [(y + (r + 0.15) * math.cos(t), z + (r + 0.15) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 24)]
            inner += [(y + (r - 0.05) * math.cos(t), z + (r - 0.05) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 24)]
    band = M.extrude(CS.hull_points(outer), 0.45) - M.extrude(CS.hull_points(inner), 0.45).translate([0, 0, -1]).scale([1, 1, 1])
    band = (M.extrude(CS.hull_points(outer), 0.45) - M.extrude(CS.hull_points(inner), 2.45).translate([0, 0, -1]))
    band = band.transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], float)).trim_by_plane((0, 0, 1), 0.0)
    for x in np.linspace(8.0, L - 8.0, 5):
        m = m + band.translate([x - 0.22, 0, 0])
    for x in np.linspace(16.0, L - 16.0, 4):                                # wood side blocks
        blk = ext_x([(-W / 2 - 1.2, 0), (W / 2 + 1.2, 0), (W / 2 + 1.2, 1.6), (W / 4 + 1.0, H * 0.45), (-W / 4 - 1.0, H * 0.45),
                     (-W / 2 - 1.2, 1.6)], x - 1.2, x + 1.2)
        core = M.extrude(CS.hull_points(inner), 2.8).transform(np.array([[0, 0, 1, x - 1.4], [1, 0, 0, 0], [0, 1, 0, 0]], float))
        m = m + D(blk, core)
    return m


def scene_seamless():
    s, zd, L = car(50.0)
    for x in (L / 2 - 45.0, L / 2 + 45.0):
        put(s, blocking_y(28.0), "Cocoa Brown", None, x, 0, zd)
    for o in (-1, 1):
        put(s, pipe_bundle(), "Black", None, L / 2, o * 8.0, zd + 1.6)
    return s


# ================================================================== 10. rail bundle
def rail_section(x0, x1, y, z):
    """A rail lying upright: the base, the web, the head, along x."""
    sec = [(-0.9, 0), (0.9, 0), (0.9, 0.2), (0.3, 0.45), (0.25, 1.3), (0.45, 1.45), (0.45, 2.1), (-0.45, 2.1), (-0.45, 1.45),
           (-0.25, 1.3), (-0.3, 0.45), (-0.9, 0.2)]
    return ext_x([(y + u, z + v) for u, v in sec], x0, x1)


@solid
def rail_bundle(L=134.0, n=8):
    """Two tiers of rail on wood strips: the rails upright with their heads, webs and bases; the cut ends with
    the drilled bolt holes; the strips between the tiers."""
    ms = []
    for t in range(2):
        z = t * (2.1 + 0.8 - EPS)
        if t:
            ms += [B(x - 0.6, -n * 1.0, 2.1 - EPS, x + 0.6, n * 1.0, 2.1 + 0.8) for x in np.linspace(6.0, L - 6.0, 5)]
        for i in range(n):
            ms.append(rail_section(0.0, L, (i - (n - 1) / 2) * 2.0, z))
    m = U(ms)
    holes = [CY(-n * 1.2, n * 1.2, x, z + 0.9, 0.2, 10) for x in (1.2, 2.6, L - 2.6, L - 1.2) for z in (0.0, 2.1 + 0.8 - EPS)]
    return D(m, *holes)


def scene_rails():
    s, zd, L = car(50.0)
    for x in (L / 2 - 50.0, L / 2, L / 2 + 50.0):
        put(s, blocking_y(20.0), "Cocoa Brown", None, x, 0, zd)
    put(s, rail_bundle(), "Copper Brown Metallic", None, L / 2, 0, zd + 1.6)
    return s


# ================================================================== 11. tundish
@solid
def tundish(L=40.0, W=12.0, H=9.0):
    """A continuous caster tundish: the tapered steel shell with its stiffener ribs, the lifting trunnions, the
    three-piece lid with its ladle shroud opening, the two stopper rod mechanisms (columns, arms and levers),
    the nozzle wells underneath on the feet."""
    zf = 0.0
    ms = []
    shell = M.hull_points([(x, y, zf) for x in (0.8, L - 0.8) for y in (-W / 2 + 0.8, W / 2 - 0.8)] +
                          [(x, y, zf + H) for x in (0.0, L) for y in (-W / 2, W / 2)])
    ms.append(shell)
    for x in np.linspace(3.0, L - 3.0, 9):
        for o in (-1, 1):
            ms.append(M.hull_points([(x + d, o * (W / 2 - 0.8 + t * 0.8), zf + t * H) for d in (-0.2, 0.2) for t in (0.05, 0.95)] +
                                    [(x + d, o * (W / 2 - 0.8 + t * 0.8 + 0.4), zf + t * H) for d in (-0.2, 0.2) for t in (0.1, 0.95)]))
    ms.append(B(-0.3, -W / 2 - 0.3, zf + H - 0.6, L + 0.3, W / 2 + 0.3, zf + H))
    for o in (-1, 1):                                                       # trunnions
        for x in (6.0, L - 6.0):
            zt = zf + H - 2.0
            ms.append(M.hull_points([(x + d, o * yy, z) for d in (-0.8, 0.8) for yy, z in
                                     ((W / 2 - 0.8, zt - 3.0), (W / 2 - 0.8, zt + 0.8), (W / 2 + 1.4, zt - 0.8), (W / 2 + 1.4, zt + 0.8))]))
    lid = [B(x0 + 0.1, -W / 2, zf + H - EPS, x1 - 0.1, W / 2, zf + H + 1.0) for x0, x1 in ((0, 14.0), (14.0, 26.0), (26.0, L))]
    m = U(lid)
    m = D(m, C(20.0, 0, zf + H - 1, zf + H + 2, 2.0, 32))
    ms.append(m)
    ms.append(ring_z(20.0, 0, zf + H + 1.0 - EPS, zf + H + 1.6, 2.6, 2.0, 32))
    for x in (6.0, 34.0):                                                   # stopper mechanisms
        ms.append(B(x - 0.6, W / 2 - 2.0, zf + H + 1.0 - EPS, x + 0.6, W / 2 - 0.8, zf + H + 7.0))
        ms.append(B(x - 0.5, -1.0, zf + H + 6.2, x + 0.5, W / 2 - 1.4, zf + H + 7.0))
        ms.append(C(x, -0.5, zf + H + 1.0 - EPS, zf + H + 6.4, 0.45, 12))
        ms.append(bar((x, W / 2 - 1.4, zf + H + 4.0), (x, W / 2 + 0.6, zf + H + 6.0), 0.4))
        for k in range(4):
            ms.append(B(x - 0.7, -2.0 + k * 0.9, zf + H + 1.0 - EPS, x + 0.7, -1.7 + k * 0.9, zf + H + 1.3))
    return U([q for q in ms if not q.is_empty()])


def scene_tundish():
    s, zd, L = car(50.0)
    for x in (L / 2 - 30.0, L / 2 + 30.0):
        put(s, tundish(), "Iron Gray Metallic", None, x, 0, zd)
    return s


def _ring_rail(x, y, z, R, n=24, h=ft(3.5)):
    """A handrail round a circular platform's edge."""
    pts = [(x + R * math.cos(2 * math.pi * i / n), y + R * math.sin(2 * math.pi * i / n), z) for i in range(n + 1)]
    return handrail(pts, h, post_gap=3.2)


def _platform_ring(x, y, z, Ri, Ro, t=0.5):
    """A grated platform round a vertical shell at z, its underside on a 45 degree bracket ring."""
    return rev([(Ri - 0.1, z - (Ro - Ri) - t), (Ri, z - (Ro - Ri) - t), (Ro, z - t), (Ro, z), (Ri - 0.1, z)], 96).translate([x, y, 0])


# ================================================================== 12. hot blast stove
@solid
def hot_blast_stove(R=10.0, H=56.0):
    """A blast furnace hot blast stove: the riveted shell on its foundation ring, the dome with its manhole, the
    hot blast valve and cold blast main stubs, the burner and its combustion air fan, the chimney valve, the two
    platforms with railings, the ladder flights between them, the stub of the hot blast main."""
    zf = 2.0
    ms = [C(0, 0, 0, 0.8, R + 5.0, 72), C(0, 0, 0.8 - EPS, zf, R + 1.2, 72)]
    ms.append(C(0, 0, zf - EPS, H, R, 96))
    ms.append(rev([(0, H - EPS), (R, H - EPS), (R * 0.92, H + R * 0.35), (R * 0.7, H + R * 0.62), (R * 0.4, H + R * 0.78),
                   (0, H + R * 0.82)], 96))
    ms.append(C(0, 0, H + R * 0.8 - EPS, H + R * 0.82 + 0.8, 1.6, 24))
    for z in np.arange(zf + 3.0, H - 1.0, 4.0):                              # riveted courses
        ms.append(girth_z(0, 0, z, R, 0.3, 0.15))
    for zp in (H * 0.45, H - 0.5):                                           # platforms and rails
        ms.append(_platform_ring(0, 0, zp, R - 0.2, R + 2.6))
        ms.append(_ring_rail(0, 0, zp, R + 2.3))
    for z0, z1, xl in ((zf, H * 0.45, -(R - 0.2)), (H * 0.45, H - 0.5, R - 0.2)):
        ms.append(ladder(xl, 0, z0, z1, along="y"))
    for a, zz, rr, Lp in ((0.0, 12.0, 2.6, 6.0), (math.pi * 0.75, 6.0, 2.0, 5.0)):  # hot blast stub, cold blast stub
        c, s_ = math.cos(a), math.sin(a)
        pipe = hcyl_x(R - 1.0, R + Lp, 0, zz, rr, 0.8) .rotate([0, 0, math.degrees(a)])
        ms.append(pipe)
        ms.append(hcyl_x(R + Lp - 0.6, R + Lp, 0, zz, rr + 0.5, 0.8).rotate([0, 0, math.degrees(a)]))
        ms.append(Bc((R + 2.4) * c, (R + 2.4) * s_, 0.8, 2.6 if abs(s_) < 0.5 else 3.4, 3.4 if abs(s_) < 0.5 else 2.6, zz + rr + 2.6)
                  .rotate([0, 0, 0]))                                         # valve body
    ms.append(B(-2.0, -R - 6.0, 0.8 - EPS, 2.0, -R + 0.5, 6.0))               # burner and fan
    ms.append(hcyl_y(-R - 9.0, -R - 5.8, 0, 3.6, 2.4, 0.8 - EPS))
    ms.append(C(0, -R - 9.4, 0.8 - EPS, 3.0, 1.6, 24))
    return U(ms)


# ================================================================== 13. dust catcher
@solid
def dust_catcher(R=9.0):
    """A blast furnace dust catcher: the drum on four braced legs, the cone at 40 degrees to the discharge valve
    and its chute, the downcomer climbing away at 45 degrees with its flange, the gas outlet main on its keel to
    the ground, the top platform with railing and the ladder."""
    zc, z0, z1 = 5.0, 15.0, 33.0
    ms = [B(-R - 4.0, -R - 4.0, 0, R + 4.0, R + 8.0, 0.8)]
    rc = 1.6
    ms.append(rev([(0, zc), (rc, zc), (R, z0), (R, z1), (R * 0.5, z1 + 4.0), (0, z1 + 4.0)], 96))
    ms.append(C(0, 0, 0.8 - EPS, zc + EPS, 1.4, 24))                          # discharge valve
    ms.append(B(-1.8, -1.0, 0.8 - EPS, 1.8, 1.0, zc - 1.0))
    ms.append(bar((0.0, 0.0, 2.2), (0.0, R + 4.0, 0.8), 1.4))                 # chute down to the dump
    for a in np.linspace(0, 2 * math.pi, 5)[:-1] + math.pi / 4:              # legs and bracing
        x, y = (R - 0.6) * math.cos(a), (R - 0.6) * math.sin(a)
        ms.append(B(x - 1.2, y - 1.2, 0.8 - EPS, x + 1.2, y + 1.2, z0 + 1.0))
        ms.append(B(x - 1.8, y - 1.8, 0.8 - EPS, x + 1.8, y + 1.8, 4.4))
    for i in range(4):
        a0 = math.pi / 4 + i * math.pi / 2
        a1 = a0 + math.pi / 2
        p0 = np.array([(R - 0.6) * math.cos(a0), (R - 0.6) * math.sin(a0)])
        p1 = np.array([(R - 0.6) * math.cos(a1), (R - 0.6) * math.sin(a1)])
        ms.append(bar((p0[0], p0[1], 2.0), (p1[0], p1[1], 12.0), 0.5))
        ms.append(bar((p1[0], p1[1], 2.0), (p0[0], p0[1], 12.0), 0.5))
        ms.append(bar((p0[0], p0[1], 12.0), (p1[0], p1[1], 12.0), 0.5))
    # downcomer from the top, leaning out at 45 degrees
    ms.append(C(0, 0, z1 + 4.0 - EPS, z1 + 6.0, 3.0, 48))
    ms.append(M.hull_points([(3.0 * math.cos(t), 3.0 * math.sin(t), z1 + 6.0 - EPS) for t in np.linspace(0, 2 * math.pi, 32)] +
                            [(3.0 * math.cos(t) - 9.0, 3.0 * math.sin(t), z1 + 15.0) for t in np.linspace(0, 2 * math.pi, 32)]))
    ms.append(C(-9.0, 0, z1 + 15.0 - EPS, z1 + 15.8, 3.8, 48))
    # gas outlet on the side, down to the ground on a keel
    ms.append(CY(R - 1.0, R + 5.0, 0, z1 - 4.0, 2.6, 48))
    ms.append(ball(0, R + 5.0, z1 - 4.0, 2.6))
    ms.append(C(0, R + 5.0, 0.8 - EPS, z1 - 4.0, 2.6, 48))
    ms.append(_platform_ring(0, 0, z1 - 0.4, R - 0.2, R + 2.2))
    ms.append(_ring_rail(0, 0, z1 - 0.4, R + 1.9))
    ms.append(ladder(-(R - 0.2), 0, 0.8, z1 - 0.4, along="y"))
    return U(ms)


# ================================================================== 14. ladle preheater
def _ladle(x, y, z, R=8.0, H=13.0):
    """A ladle standing in the preheat stand: tapered shell, bands, trunnions on gussets, the slide gate box."""
    ms = [C(x, y, z, z + H, R - 1.0, 72, R)]
    for zz in (z + 3.0, z + 7.0, z + H - 1.0):
        ms.append(girth_z(x, y, zz, R - 1.0 + (zz - z) / H, 0.6, 0.3))
    for o in (-1, 1):
        zt = z + H - 4.0
        rr = R - 1.0 + (zt - z) / H
        ms.append(M.hull_points([(x + o * (rr - 0.6), y + dy, zz) for dy in (-1.4, 1.4) for zz in (zt - 3.8, zt + 1.2)] +
                                [(x + o * (rr + 2.4), y + dy, zz) for dy in (-1.0, 1.0) for zz in (zt - 1.0, zt + 1.0)]))
        ms.append(hcyl_x(min(x + o * (rr + 1.6), x + o * (rr + 2.4)) - EPS, max(x + o * (rr + 1.6), x + o * (rr + 2.4)) + EPS, y, zt, 1.0))
    return U(ms)


@solid
def ladle_preheater():
    """A ladle preheat station: the concrete stand with its saddle ring, a ladle in it, the swing column with the
    arm reaching out (chamfered underneath) to the refractory-lined lid down on the ladle, the burner and its
    gas and air piping down the column, the combustion air fan and the gas valve train on the pad."""
    ms = [B(-12.0, -14.0, 0, 26.0, 12.0, 0.8)]
    ms.append(D(C(0, 0, 0.8 - EPS, 3.0, 9.5, 72), C(0, 0, 2.0, 4.0, 6.8, 72)))      # stand with the saddle ring
    ms.append(C(0, 0, 0.8 - EPS, 2.0 + EPS, 6.8, 72))
    ms.append(_ladle(0, 0, 2.0 - EPS))
    zl = 2.0 + 13.0
    ms.append(C(0, 0, zl - EPS, zl + 1.6, 9.0, 72))                               # lid
    ms.append(rev([(0, zl + 1.6 - EPS), (9.0, zl + 1.6 - EPS), (6.0, zl + 3.4), (0, zl + 3.4)], 72))
    ms.append(C(0, 0, zl + 3.4 - EPS, zl + 6.0, 1.4, 24))                          # burner
    ms.append(C(0, 0, zl + 5.4, zl + 6.0, 2.0, 24))
    # swing column and arm
    cx = 17.0
    ms.append(B(cx - 2.0, -2.0, 0.8 - EPS, cx + 2.0, 2.0, 2.0))
    ms.append(C(cx, 0, 2.0 - EPS, zl + 9.0, 1.6, 32))
    ms.append(C(cx, 0, zl + 3.0, zl + 4.0, 2.2, 32))
    ms.append(B(1.0, -1.0, zl + 6.4, cx, 1.0, zl + 8.0))                          # the arm bridging to its drop
    ms.append(B(1.0, -1.0, zl + 3.4 - EPS, 3.2, 1.0, zl + 8.0))                    # arm's drop to the lid
    for y in (-2.6, 2.6):                                                        # gas and air piping
        ms.append(C(cx + 0.6, y * 0.6, 0.8 - EPS, zl + 6.0, 0.35, 12))
    ms.append(B(cx + 3.0, -5.0, 0.8 - EPS, cx + 8.0, -1.0, 5.0))                     # air fan
    ms.append(hcyl_y(-1.0 - EPS, 2.0, cx + 5.5, 3.6, 1.2, 0.8 - EPS))
    ms.append(louvres_x(-4.6, -1.4, 1.4, 4.4, cx + 8.0, 1))
    for k in range(3):                                                           # gas valve train
        ms.append(hcyl_x(cx + 3.0, cx + 8.0, 6.0, 1.8, 0.5, 0.8 - EPS))
        ms.append(C(cx + 4.0 + k * 1.6, 6.0, 1.8, 3.4, 0.4, 12))
        ms.append(C(cx + 4.0 + k * 1.6, 6.0, 3.4 - EPS, 3.7, 0.8, 12))
    return U(ms)


# ================================================================== 15. coke quench tower
@solid
def quench_tower():
    """A coke quench tower: the concrete base with the pointed-arch track tunnel for the quench car, the timber
    tower above with its louvred sides and corner posts, the stack on top tapering to its cap, the spray header
    and water pipe up the side, the settling basin beside the track, the stair tower."""
    L, W = 28.0, 20.0
    ms = [B(-4.0, -W / 2 - 6.0, 0, L + 4.0, W / 2 + 10.0, 0.6)]
    base = B(0, -W / 2, 0.6 - EPS, L, W / 2, 16.0)
    tun = ext_x([(-5.0, 0.0), (5.0, 0.0), (5.0, 11.0), (1.0, 15.0), (-1.0, 15.0), (-5.0, 11.0)], -1, L + 1)
    ms.append(D(base, tun))
    for x in (0.0, L):
        ms.append(B(x - 0.4, -W / 2 - 0.4, 0.6 - EPS, x + 0.4, -5.0, 16.0))
        ms.append(B(x - 0.4, 5.0, 0.6 - EPS, x + 0.4, W / 2 + 0.4, 16.0))
    for y in (-0.85, 0.85):                                                    # track through the tunnel
        ms.append(B(-4.0, y - 0.25, 0.6 - EPS, L + 4.0, y + 0.25, 1.1))
    tower = B(1.0, -W / 2 + 1.0, 16.0 - EPS, L - 1.0, W / 2 - 1.0, 40.0)
    ms.append(tower)
    for x0 in np.arange(2.0, L - 3.0, 5.0):
        ms.append(louvres_y(x0, x0 + 4.2, 18.0, 38.0, -W / 2 + 1.0, -1, 0.9))
        ms.append(louvres_y(x0, x0 + 4.2, 18.0, 38.0, W / 2 - 1.0, 1, 0.9))
    for y0 in np.arange(-W / 2 + 2.0, W / 2 - 3.0, 5.0):
        ms.append(louvres_x(y0, y0 + 4.2, 18.0, 38.0, 1.0, -1, 0.9))
        ms.append(louvres_x(y0, y0 + 4.2, 18.0, 38.0, L - 1.0, 1, 0.9))
    for (x, y) in ((1.0, -W / 2 + 1.0), (L - 1.0, -W / 2 + 1.0), (1.0, W / 2 - 1.0), (L - 1.0, W / 2 - 1.0)):
        ms.append(Bc(x, y, 16.0 - EPS, 1.4, 1.4, 24.6))
    ms.append(M.hull_points([(x, y, 40.0 - EPS) for x in (1.0, L - 1.0) for y in (-W / 2 + 1.0, W / 2 - 1.0)] +
                            [(x, y, 46.0) for x in (L / 2 - 6.0, L / 2 + 6.0) for y in (-5.0, 5.0)]))
    ms.append(M.hull_points([(x, y, 46.0 - EPS) for x in (L / 2 - 6.0, L / 2 + 6.0) for y in (-5.0, 5.0)] +
                            [(x, y, 62.0) for x in (L / 2 - 3.6, L / 2 + 3.6) for y in (-2.8, 2.8)]))
    ms.append(M.hull_points([(x, y, 62.0 - EPS) for x in (L / 2 - 3.6, L / 2 + 3.6) for y in (-2.8, 2.8)] +
                            [(x, y, z) for x in (L / 2 - 4.4, L / 2 + 4.4) for y in (-3.6, 3.6) for z in (62.8, 63.4)]))
    ms.append(C(L + 1.4, W / 2 - 3.0, 0.6 - EPS, 38.0, 0.6, 16))               # water pipe
    ms.append(B(L - 1.0 - EPS, W / 2 - 3.4, 37.4, L + 2.0, W / 2 - 2.6, 38.0))
    ms.append(D(B(-4.0, W / 2 + 1.0, 0.6 - EPS, L + 4.0, W / 2 + 9.0, 2.6), B(-3.2, W / 2 + 1.8, 1.4, L + 3.2, W / 2 + 8.2, 3.0)))  # basin
    st = B(-5.0, -W / 2 + 1.0, 0.6 - EPS, 0.0 + EPS, -W / 2 + 7.0, 19.0)            # concrete stair tower
    st = D(st, *[B(-5.6, -W / 2 + 3.4, z, -4.6, -W / 2 + 4.6, z + 2.0) for z in np.arange(3.0, 17.0, 3.2)])
    ms.append(st)
    ms.append(B(-5.3, -W / 2 + 0.7, 19.0 - EPS, 0.3, -W / 2 + 7.3, 19.6))
    ms.append(door_x(-W / 2 + 1.6, -W / 2 + 3.2, 0.6, 6.4, -5.0, -1))
    return U(ms)


# ================================================================== 16. lifting magnets, C-hooks, tongs
@solid
def lift_magnet(R=6.0):
    """A round scrap lifting magnet: the ribbed case, the bottom pole ring, the terminal box with its cable
    entry, three chain legs rising at 60 degrees to the ring."""
    ms = [C(0, 0, 0, 0.8, R - 0.4, 64), C(0, 0, 0.8 - EPS, 3.0, R, 64)]
    ms.append(C(0, 0, 3.0 - EPS, 3.6, R - 1.2, 64))
    for a in np.linspace(0, 2 * math.pi, 13)[:-1]:
        ms.append(M.hull_points([((R - 1.2) * math.cos(a) + d * math.sin(a), (R - 1.2) * math.sin(a) - d * math.cos(a), z)
                                 for d in (-0.2, 0.2) for z in (3.0, 3.6)] +
                                [((R - 0.1) * math.cos(a) + d * math.sin(a), (R - 0.1) * math.sin(a) - d * math.cos(a), 3.0 - EPS)
                                 for d in (-0.2, 0.2)]))
    ms.append(B(-1.2, -1.0, 3.6 - EPS, 1.2, 1.0, 4.8))
    ms.append(C(1.2, 0, 4.0, 4.4, 0.35, 12).rotate([0, 0, 0]))
    zt = 3.6 + (R - 2.0) * math.tan(math.radians(60))
    for a in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6):
        ms.append(bar(((R - 2.0) * math.cos(a), (R - 2.0) * math.sin(a), 3.6), (0.0, 0.0, zt), 0.5))
        ms.append(C((R - 2.0) * math.cos(a), (R - 2.0) * math.sin(a), 3.6 - EPS, 4.2, 0.5, 12))
    ms.append(C(0, 0, zt - 0.5, zt + 1.2, 0.8, 16))
    ms.append(ring_z(0, 0, zt + 1.2 - EPS, zt + 1.6, 1.0, 0.5, 16))
    return U(ms)


@solid
def c_hook():
    """A coil C-hook lying on its side: the C with its tapered nose and the coil saddle, the bail eye at the
    top, the counterweight block."""
    t = 1.6
    outer = [(0, 0), (16.0, 0), (16.0, 3.0), (5.0, 3.0), (5.0, 17.0), (12.0, 17.0), (12.0, 20.0), (0, 20.0)]
    ms = [ext_z(outer, 0, t)]
    ms.append(ext_z([(16.0, 0), (17.0, 0), (17.0, 2.0), (16.0, 3.0)], 0, t))       # nose
    ms.append(ext_z([(5.0, 3.0), (14.0, 3.0), (14.0, 4.0), (5.0, 4.0)], 0, t * 0.6))  # saddle pad
    ms.append(D(C(6.0, 22.0, 0, t, 2.6, 32), C(6.0, 22.0, -1, t + 1, 1.1, 24)))   # bail eye
    ms.append(ext_z([(0.0, 6.0), (-2.6, 6.0), (-2.6, 14.0), (0.0, 14.0)], 0, t))   # counterweight
    for y in (7.0, 10.0, 13.0):
        ms.append(hexz(-1.3, y, t, 0.3, 0.2))
    return U(ms)


@solid
def slab_tongs():
    """A pair of slab tongs lying open on its side: the two scissor legs with their dogs, the pivot boss, the
    linkage plates and the bail."""
    ms = []
    for o in (-1, 1):
        leg = [(0, 0), (o * 6.0, 10.0), (o * 6.0, 16.0), (o * 4.6, 16.0), (o * 4.6, 10.4), (o * -1.0, 1.0)]
        ms.append(ext_z(leg if o > 0 else leg[::-1], 0, 1.2))
        dog = [(o * 4.6, 16.0), (o * 3.4, 16.0), (o * 3.4, 15.0), (o * 4.6, 14.4)]
        link = [(o * 0.6, -1.0), (o * 3.0, -5.0), (o * 2.0, -5.6), (o * -0.2, -1.6)]
        ms.append(ext_z(dog if o < 0 else dog[::-1], 0, 1.2))                     # dogs
        ms.append(ext_z(link if o < 0 else link[::-1], 0, 1.2))                   # links
    ms.append(C(0, 0, 0, 1.6, 1.4, 24))
    ms.append(D(C(0, -6.0, 0, 1.2, 2.0, 24), C(0, -6.0, -1, 2, 0.9, 16)))
    return U(ms)


# ================================================================== 17. pig iron
@solid
def pig_bin(w=14.0, d=10.0, h=6.0, seed=3):
    """A steel pig iron bin with its sloped front, ribs and fork pockets, heaped with pigs."""
    ms = [B(0, 0, 0, w, d, 0.8)]
    ms[0] = D(ms[0], *[B(x, -1, 0.15, x + 2.4, d + 1, 0.6) - B(x - 1, 1.0, -1, x + 3.4, d - 1.0, 2) for x in (2.0, w - 4.4)])
    ms.append(D(ext_x([(0, 0.8 - EPS), (d, 0.8 - EPS), (d, h), (2.0, h), (0, h - 2.0)], 0, w),
                ext_x([(0.5, 1.4), (d - 0.5, 1.4), (d - 0.5, h + 1), (2.2, h + 1), (0.5, h - 1.7)], 0.5, w - 0.5)))
    for x in np.arange(2.0, w - 1.0, 2.4):
        ms.append(B(x - 0.2, d - EPS, 0.8, x + 0.2, d + 0.35, h))
    rng = np.random.default_rng(seed)
    ms.append(B(0.5 - EPS, 0.5 - EPS, 1.4 - EPS, w - 0.5 + EPS, d - 0.5 + EPS, h - 1.4))   # the fill
    for i in range(70):                                                         # pigs on top
        x = 1.2 + rng.random() * (w - 2.4)
        y = 1.4 + rng.random() * (d - 2.8)
        ms.append(ext_z([(0, 0), (2.2, 0), (2.0, 0.7), (0.2, 0.7)], 0, 0.55).rotate([0, 0, rng.random() * 180])
                  .translate([x - 1.0, y - 0.3, h - 1.4 - EPS]))
    return U(ms)


@solid
def pig_pile(seed=5):
    """A pile of pig iron on the ground: the heap and the pigs lying every which way on it."""
    rng = np.random.default_rng(seed)
    ms = [rev([(0, 0), (9.0, 0), (6.0, 2.2), (2.0, 3.4), (0, 3.6)], 48)]
    for i in range(110):
        r = rng.random() * 8.0
        a = rng.random() * 2 * math.pi
        zr = 3.6 - 3.6 * (r / 9.0) ** 1.3
        ms.append(ext_z([(0, 0), (2.2, 0), (2.0, 0.7), (0.2, 0.7)], 0, 0.55).rotate([0, 0, rng.random() * 180])
                  .translate([r * math.cos(a) - 1.0, r * math.sin(a) - 0.3, max(zr - 0.5, 0.0)]))
    return U(ms)


# ================================================================== 18. lances and tuyeres
@solid
def lance_skid(L=70.0, n=4):
    """Oxygen lances on a skid: each lance's barrel with its copper tip and the water and oxygen connection
    head, lying in notched cradle timbers."""
    zb = 1.4
    ms = [timber_y(-n * 1.6, n * 1.6, x, 0, 1.8, zb) for x in (-1.6, 12.0, 26.0, 40.0, 54.0, L - 2.0)]
    for i in range(n):
        y = (i - (n - 1) / 2) * 3.2
        ms.append(hcyl_x(0.0, L - 6.0, y, zb + 1.4, 1.1, zb - EPS))
        ms.append(hcyl_x(L - 6.0 - EPS, L - 2.0, y, zb + 1.4, 1.1, zb - EPS))         # copper tip
        ms.append(hcyl_x(L - 2.0 - EPS, L, y, zb + 1.4, 0.9, zb - EPS))
        ms.append(hcyl_x(-3.0, 0.0 + EPS, y, zb + 1.4, 1.35, zb - EPS))                # head
        ms.append(B(-2.6, y - 0.3, zb + 2.4, -1.6, y + 0.3, zb + 3.4))
    return U(ms)


@solid
def tuyere_crate():
    """An open crate of copper tuyeres standing nose up in rows: each tuyere's water-cooled cone and its
    connection lugs."""
    w, d = 14.0, 10.0
    ms = [B(0, 0, 0, w, d, 1.0)]
    for y0, y1 in ((0, 0.6), (d - 0.6, d)):
        ms.append(B(0, y0, 1.0 - EPS, w, y1, 3.6))
    for x0, x1 in ((0, 0.6), (w - 0.6, w)):
        ms.append(B(x0, 0, 1.0 - EPS, x1, d, 3.6))
    for x in np.linspace(2.4, w - 2.4, 3):
        for y in (2.6, d - 2.6):
            ms.append(rev([(0, 0), (2.0, 0), (2.0, 0.6), (1.0, 5.4), (0.7, 5.8), (0, 5.8)], 40).translate([x, y, 1.0 - EPS]))
            ms.append(B(x + 1.6, y - 0.3, 1.0, x + 2.2, y + 0.3, 2.0))
    return U(ms)


# ================================================================== 19. refractory
@solid
def brick_pallet():
    """A pallet of fire brick, the courses crosswise, the bricks scored, banded and capped."""
    w, d = 12.0, 12.0
    ms = [pallet(w, d, 1.6)]
    z = 1.6 - EPS
    for k in range(6):
        blk = B(0.2, 0.2, z, w - 0.2, d - 0.2, z + 0.9)
        cuts = []
        if k % 2:
            cuts += [B(x - 0.05, 0, z + 0.3, x + 0.05, d, z + 1.0) for x in np.arange(0.2 + 2.6, w - 0.5, 2.6)]
            cuts += [B(0, y - 0.05, z + 0.3, 0.3, y + 0.05, z + 1.0) for y in np.arange(1.4, d - 0.5, 1.3)]
        else:
            cuts += [B(0, y - 0.05, z + 0.3, w, y + 0.05, z + 1.0) for y in np.arange(0.2 + 2.6, d - 0.5, 2.6)]
            cuts += [B(x - 0.05, 0, z + 0.3, x + 0.05, 0.3, z + 1.0) for x in np.arange(1.4, w - 0.5, 1.3)]
        ms.append(D(blk, *cuts))
        z += 0.9 - EPS
    m = U(ms)
    m = m + B(0.1, 0.1, z - EPS, w - 0.1, d - 0.1, z + 0.3)
    for x in (3.0, w - 3.0):
        m = m + band_x(x, d / 2, 0, d - 0.4, z + 0.3, 0.12, 0.4)
    return m


@solid
def bag_pallet():
    """Two bulk bags of castable on a pallet, each with its loops and spout."""
    w, d = 12.0, 12.0
    ms = [pallet(w, d, 1.6)]
    for x in (3.0, 9.0):
        ms.append(rev([(0, 0), (2.6, 0), (2.9, 1.0), (2.9, 7.0), (2.4, 8.0), (0, 8.2)], 32).scale([1.0, 1.9, 1.0]).translate([x, d / 2, 1.6 - EPS]))
        ms.append(C(x, d / 2, 9.6, 10.6, 0.7, 16))
        for dx in (-1.6, 1.6):
            ms.append(bar((x + dx, d / 2 - 4.2, 8.8), (x + dx * 0.6, d / 2 - 3.4, 10.4), 0.35))
            ms.append(bar((x + dx, d / 2 + 4.2, 8.8), (x + dx * 0.6, d / 2 + 3.4, 10.4), 0.35))
    return U(ms)


# ================================================================== 20. scrap boxes and charging pans
def _scrap_top(x0, y0, x1, y1, z, rng, n=60):
    """A heap surface of scrap: plates, bars and bits at all angles, each resting on the fill."""
    ms = []
    for i in range(n):
        x = x0 + 0.8 + rng.random() * (x1 - x0 - 1.6)
        y = y0 + 0.8 + rng.random() * (y1 - y0 - 1.6)
        kind = rng.integers(3)
        if kind == 0:
            p = B(-1.2, -0.8, 0, 1.2, 0.8, 0.3)
        elif kind == 1:
            p = B(-2.0, -0.2, 0, 2.0, 0.2, 0.4)
        else:
            p = B(-0.6, -0.6, 0, 0.6, 0.6, 0.6)
        p = p.rotate([0, 0, rng.random() * 180])
        ms.append(p.translate([x, y, z - EPS]))
    return U(ms).trim_by_plane((1, 0, 0), x0 + 0.2).trim_by_plane((-1, 0, 0), -(x1 - 0.2)).trim_by_plane((0, 1, 0), y0 + 0.2).trim_by_plane((0, -1, 0), -(y1 - 0.2))


@solid
def scrap_box(w=16.0, d=10.0, h=6.0, seed=11):
    """A steel scrap box: the ribbed walls, the corner lifting lugs, the skids, heaped with mixed scrap."""
    rng = np.random.default_rng(seed)
    ms = [B(0, 0, 0, w, d, h)]
    ms[0] = D(ms[0], B(0.6, 0.6, 1.2, w - 0.6, d - 0.6, h + 1))
    ms.append(B(0.6 - EPS, 0.6 - EPS, 1.2 - EPS, w - 0.6 + EPS, d - 0.6 + EPS, h - 1.0))
    ms.append(_scrap_top(0.6, 0.6, w - 0.6, d - 0.6, h - 1.0, rng, 70))
    for x in np.arange(2.0, w - 1.0, 3.0):
        for y, o in ((0, -1), (d, 1)):
            ms.append(B(x - 0.25, min(y, y + o * 0.35), 0.0, x + 0.25, max(y, y + o * 0.35), h - 0.4))
    for x in (0.0, w - 1.2):
        for y, o in ((0, -1), (d, 1)):
            ms.append(D(B(x, min(y, y + o * 0.5), h - 1.6, x + 1.2, max(y, y + o * 0.5), h + 0.8), CY(y - 1, y + 1, x + 0.6, h + 0.1, 0.35, 12)))
    return U(ms)


@solid
def charging_pan(w=22.0, d=8.0, h=2.4, seed=13):
    """A low charging pan for alloys and pig: the sloped ends, the side bails at 45 degrees, half full."""
    rng = np.random.default_rng(seed)
    ms = [D(ext_y([(0, 0), (w, 0), (w + h, h), (-h, h)], 0, d), ext_y([(0.6, 0.6), (w - 0.6, 0.6), (w + h - 0.6, h + 1), (-h + 0.6, h + 1)], 0.6, d - 0.6))]
    ms.append(B(0.6 - EPS, 0.6 - EPS, 0.6 - EPS, w - 0.6, d - 0.6 + EPS, 1.4))
    ms.append(_scrap_top(0.6, 0.6, w - 0.6, d - 0.6, 1.4, rng, 50))
    for x in (2.0, w - 2.0):
        for y, o in ((0, -1), (d, 1)):
            ms.append(bar((x, y - o * 0.1, h - 0.4), (x, y + o * 1.6, h + 1.2), 0.45))
    return U(ms)


ENTRIES = [
    entry("slabs", "L", "Steel Slabs Load", 1,
          "Two stacks of cast steel slabs for a 53 ft flatcar, four slabs a stack on dunnage: each slab 70 mm long with its "
          "torch-cut ends and drag lines and the heat number blobs on top.",
          [_p("Slab-stack", slab_stack, "Iron Gray Metallic", 2)],
          "17.99", "HO Scale Steel Slabs Stacked on Dunnage | Steel Mill Flatcar Load | Printed | 1:87",
          ["steel slabs", "steel mill", "slab load", "steel", "heavy load", "mill traffic", "rust belt", "industrial",
           "ho scale load"],
          _x("HO Scale Steel Slabs Stacked on Dunnage Steel Mill Flatcar Load 1:87", "a 53 ft flatcar", ALL,
             "Iron Gray"), scene=scene_slabs),
    entry("billets", "L", "Steel Billet Bundles Load", 1,
          "Two banded bundles of square steel billets for a 50 ft flatcar, fifteen billets a bundle with chamfered corners "
          "and staggered ends, five bands and the mill tag, on blocking.",
          [_p("Billet-bundle", billet_bundle, "Copper Brown Metallic", 2), _p("Blocking", blocking_y, "Cocoa Brown", 3)],
          "17.99", "HO Scale Steel Billet Bundles | Steel Mill Flatcar Load | Printed | 1:87",
          ["steel billets", "steel mill", "billet load", "steel", "mill traffic", "rolling mill", "rust belt",
           "industrial", "ho scale load"],
          _x("HO Scale Steel Billet Bundles Steel Mill Flatcar Load 1:87", "a 50 ft flatcar", ALL,
             "Rust, Brown"), scene=scene_billets),
    entry("eafroof", "L", "Arc Furnace Roof Load", 1,
          "A water-cooled electric arc furnace roof for a 50 ft flatcar: the pipe coils climbing the dome, the refractory "
          "delta with three electrode ports and their rings, the fume port collar, the rim header and hose fittings, the "
          "four lifting lugs, on its cradle beams.",
          [_p("Furnace-roof", eaf_roof, "Iron Gray Metallic", 1)],
          "21.99", "HO Scale Electric Arc Furnace Roof | Steel Mill Plant Flatcar Load | Printed | 1:87",
          ["arc furnace", "eaf roof", "steel mill", "minimill", "steel", "heavy load", "mill equipment", "industrial",
           "ho scale load"],
          _x("HO Scale Electric Arc Furnace Roof Steel Mill Plant Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Iron Gray"), scene=scene_eafroof),
    entry("electrodes", "L", "Graphite Electrodes Load", 1,
          "Four skids of graphite electrode columns for a 50 ft flatcar, three to a skid: the bodies with their threaded "
          "sockets in both ends and the machined end bands, on timbers with steel bands. Wood below, graphite black "
          "above, one colour change.",
          [_p("Electrode-skid", electrode_skid, "Cocoa Brown", 4, (1.2, "Black"))],
          "18.99", "HO Scale Graphite Electrodes on Skids | Arc Furnace Supply Flatcar Load | Printed | 1:87",
          ["graphite", "electrodes", "arc furnace", "steel mill", "minimill", "steel", "mill supply", "industrial",
           "ho scale load"],
          _x("HO Scale Graphite Electrodes on Skids Arc Furnace Supply Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Brown, Black"), scene=scene_electrodes),
    entry("scrapbucket", "L", "Scrap Charging Buckets Load", 1,
          "Two clamshell scrap charging buckets for a 50 ft flatcar: the ribbed shells with their bands, the clamshell "
          "bottoms with the seam and hinge bosses, the trunnions on gussets and the two-leg bail with its eye.",
          [_p("Scrap-bucket", scrap_bucket, "Iron Gray Metallic", 2)],
          "21.99", "HO Scale Clamshell Scrap Charging Buckets | Steel Mill Flatcar Load | Printed | 1:87",
          ["scrap bucket", "charging bucket", "steel mill", "minimill", "arc furnace", "steel", "heavy load",
           "industrial", "ho scale load"],
          _x("HO Scale Clamshell Scrap Charging Buckets Steel Mill Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Iron Gray"), scene=scene_scrapbucket),
    entry("slagpots", "L", "Slag Pots Load", 1,
          "Three cast slag pots for a 50 ft flatcar: the bowls flaring at 30 degrees with their thick lips, cast ribs, foot "
          "rings, and the trunnions with their flanges on heavy bosses.",
          [_p("Slag-pot", slag_pot, "Iron Gray Metallic", 3)],
          "19.99", "HO Scale Cast Slag Pots | Steel Mill and Smelter Flatcar Load | Printed | 1:87",
          ["slag pot", "steel mill", "smelter", "blast furnace", "steel", "castings", "heavy load", "industrial",
           "ho scale load"],
          _x("HO Scale Cast Slag Pots Steel Mill and Smelter Flatcar Load 1:87", "a 50 ft flatcar", ALL,
             "Iron Gray"), scene=scene_slagpots),
    entry("casterseg", "L", "Caster Segments Load", 1,
          "Six continuous caster segment halves for a 50 ft flatcar, back from the roll shop: each with its base frame, side "
          "plates, nine split rolls with their bearing chocks, the cylinder clevises at the corners and the water manifold.",
          [_p("Caster-segment", caster_segment, "Iron Gray Metallic", 6)],
          "19.99", "HO Scale Continuous Caster Segments | Steel Mill Roll Shop Flatcar Load | Printed | 1:87",
          ["caster segment", "continuous caster", "steel mill", "roll shop", "steel", "mill equipment", "heavy load",
           "industrial", "ho scale load"],
          _x("HO Scale Continuous Caster Segments Steel Mill Roll Shop Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Iron Gray"), scene=scene_casterseg),
    entry("converter", "L", "Converter Vessel Load", 1,
          "A small steelmaking converter upright on its cradle for a 50 ft flatcar: the barrel with its fin bands, the cone "
          "and mouth ring, the dished bottom on its skirt, the trunnion ring with stiffeners and the two trunnion pins on "
          "gussets, the tap hole. A real high-and-wide load.",
          [_p("Converter", converter, "Iron Gray Metallic", 1)],
          "27.99", "HO Scale Steel Converter Vessel | High and Wide Steel Mill Flatcar Load | Printed | 1:87",
          ["converter", "bof vessel", "steel mill", "high and wide", "heavy load", "steel", "mill equipment",
           "industrial", "ho scale load"],
          _x("HO Scale Steel Converter Vessel High and Wide Steel Mill Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Iron Gray", ship=6.5, pack=1.5), scene=scene_converter),
    entry("seamless", "L", "Seamless Pipe Bundles Load", 1,
          "Two hex bundles of seamless steel pipe for a 50 ft flatcar, thirty-seven pipes a bundle with every bore showing "
          "and the ends staggered, five hex bands, on blocking.",
          [_p("Pipe-bundle", pipe_bundle, "Black", 2), _p("Blocking", blocking_y, "Cocoa Brown", 2)],
          "18.99", "HO Scale Seamless Steel Pipe Hex Bundles | Tube Mill Flatcar Load | Printed | 1:87",
          ["steel pipe", "pipe bundle", "tube mill", "oil field", "steel mill", "steel", "pipe load", "industrial",
           "ho scale load"],
          _x("HO Scale Seamless Steel Pipe Hex Bundles Tube Mill Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Black, Brown"), scene=scene_seamless),
    entry("railbundle", "L", "New Rail Bundle Load", 1,
          "Sixteen 39 ft rails in two tiers for a 50 ft flatcar: each rail upright with its head, web and base, the bolt "
          "holes drilled at the ends, wood strips between the tiers, on blocking.",
          [_p("Rail-bundle", rail_bundle, "Copper Brown Metallic", 1), _p("Blocking", blocking_y, "Cocoa Brown", 3)],
          "16.99", "HO Scale New Rail Bundle 39 ft Rails | Rail Mill or MOW Flatcar Load | Printed | 1:87",
          ["new rail", "rail load", "rail mill", "maintenance of way", "mow", "steel mill", "steel", "industrial",
           "ho scale load"],
          _x("HO Scale New Rail Bundle 39 ft Rails Rail Mill or MOW Flatcar Load 1:87", "a 50 ft flatcar", ALL,
             "Rust, Brown"), scene=scene_rails),
    entry("tundish", "L", "Tundish Load", 1,
          "Two continuous caster tundishes for a 50 ft flatcar: the tapered shells with stiffener ribs and lifting "
          "trunnions, the three-piece lids with the shroud opening and its ring, and the two stopper rod mechanisms each "
          "with column, arm, rod and lever.",
          [_p("Tundish", tundish, "Iron Gray Metallic", 2)],
          "19.99", "HO Scale Continuous Caster Tundishes | Steel Mill Flatcar Load | Printed | 1:87",
          ["tundish", "continuous caster", "steel mill", "steel", "mill equipment", "heavy load", "melt shop",
           "industrial", "ho scale load"],
          _x("HO Scale Continuous Caster Tundishes Steel Mill Flatcar Load 1:87", "a 50 ft flatcar", MOD,
             "Iron Gray"), scene=scene_tundish),
    entry("hotstove", "S", "Hot Blast Stove", 1,
          "A blast furnace hot blast stove about 70 mm tall: the riveted shell on its foundation ring, the dome and "
          "manhole, two platforms with railings and the ladders between, the hot blast and cold blast stubs with their "
          "valve bodies, the burner and its fan. Line up three or four beside a furnace.",
          [_p("Hot-blast-stove", hot_blast_stove, "Iron Gray Metallic", 1)],
          "22.99", "HO Scale Blast Furnace Hot Blast Stove | Steel Mill Scenery | Printed | 1:87",
          ["blast furnace", "hot blast stove", "steel mill", "steel", "mill scenery", "rust belt", "ho scenery",
           "industrial", "smelter"],
          _x("HO Scale Blast Furnace Hot Blast Stove Steel Mill Scenery 1:87", "scenery (about 70 mm tall)", ALL,
             "Iron Gray")),
    entry("dustcatcher", "S", "Blast Furnace Dust Catcher", 1,
          "A blast furnace dust catcher about 50 mm tall: the drum on four braced legs, the cone down to the discharge "
          "valve and its chute, the downcomer climbing away at 45 degrees, the gas outlet main and its elbow, the top "
          "platform with railing and the ladder.",
          [_p("Dust-catcher", dust_catcher, "Iron Gray Metallic", 1)],
          "22.99", "HO Scale Blast Furnace Dust Catcher | Steel Mill Scenery | Printed | 1:87",
          ["blast furnace", "dust catcher", "steel mill", "steel", "mill scenery", "rust belt", "ho scenery",
           "industrial", "smelter"],
          _x("HO Scale Blast Furnace Dust Catcher Steel Mill Scenery 1:87", "scenery (about 50 mm tall)", ALL,
             "Iron Gray")),
    entry("ladleheater", "S", "Ladle Preheat Station", 1,
          "A melt shop ladle preheat station: the stand with its saddle ring and a ladle in it, the swing column and arm "
          "down to the lid with its burner, the gas and air piping up the column, the combustion air fan and the gas valve "
          "train on the pad.",
          [_p("Ladle-preheater", ladle_preheater, "Gray", 1)],
          "21.99", "HO Scale Steel Ladle Preheat Station with Ladle | Melt Shop Scenery | Printed | 1:87",
          ["ladle", "steel mill", "melt shop", "steel", "mill scenery", "minimill", "ho scenery", "industrial",
           "foundry"],
          _x("HO Scale Steel Ladle Preheat Station with Ladle Melt Shop Scenery 1:87", "scenery (about 38 x 26 mm)", MOD,
             "Gray")),
    entry("quenchtower", "S", "Coke Quench Tower", 1,
          "A coke plant quench tower about 64 mm tall: the concrete base with the arched track tunnel for the quench car, "
          "the louvred tower and its corner posts, the stack tapering to its cap, the water pipe up the side, the settling "
          "basin and the concrete stair tower.",
          [_p("Quench-tower", quench_tower, "Light Gray", 1)],
          "24.99", "HO Scale Coke Plant Quench Tower | Steel Mill Scenery | Printed | 1:87",
          ["coke plant", "quench tower", "coke oven", "steel mill", "steel", "mill scenery", "ho scenery", "industrial",
           "rust belt"],
          _x("HO Scale Coke Plant Quench Tower Steel Mill Scenery 1:87", "scenery (about 64 mm tall)", ALL,
             "Light Gray")),
    entry("magnets", "D", "Lifting Magnets and Hooks Pack", 2,
          "Mill crane gear: two round scrap magnets with their ribbed cases, terminal boxes and chain legs, two coil "
          "C-hooks and a pair of slab tongs (lying flat, as they wait on the floor).",
          [_p("Lifting-magnet", lift_magnet, "Black", 2), _p("C-hook", c_hook, "Sunflower Yellow", 2),
           _p("Slab-tongs", slab_tongs, "Sunflower Yellow", 1)],
          "10.99", "HO Scale Lifting Magnets, C-Hooks and Slab Tongs 5 pc | Steel Mill Crane Details | 1:87",
          ["lifting magnet", "c hook", "crane hook", "steel mill", "scrap yard", "steel", "ho details", "industrial",
           "overhead crane"],
          _x("HO Scale Lifting Magnets C-Hooks Slab Tongs 5 pc Steel Mill Crane Details 1:87", "detail parts", ALL,
             "Black, Yellow")),
    entry("pigiron", "D", "Pig Iron Bins and Pile Pack", 2,
          "Two steel pig iron bins with sloped fronts, ribs and fork pockets, heaped with pigs, and a pile of pig iron on the "
          "ground, every pig cast with its taper.",
          [_p("Pig-bin", pig_bin, "Copper Brown Metallic", 2), _p("Pig-pile", pig_pile, "Copper Brown Metallic", 1)],
          "10.99", "HO Scale Pig Iron Bins and Pig Iron Pile 3 pc | Steel Mill and Foundry Details | 1:87",
          ["pig iron", "foundry", "steel mill", "scrap yard", "steel", "ho details", "industrial", "mill yard",
           "blast furnace"],
          _x("HO Scale Pig Iron Bins and Pig Iron Pile 3 pc Steel Mill Foundry Details 1:87", "detail parts", ALL,
             "Rust")),
    entry("lances", "D", "Oxygen Lances and Tuyeres Pack", 2,
          "Melt shop consumables: a skid of four oxygen lances with copper tips and connection heads on notched timbers, "
          "and two open crates of copper tuyeres standing nose up.",
          [_p("Lance-skid", lance_skid, "Silver", 1), _p("Tuyere-crate", tuyere_crate, "Cocoa Brown", 2, (1.0, "Copper Brown Metallic"))],
          "10.99", "HO Scale Oxygen Lances and Copper Tuyeres 3 pc | Steel Mill Melt Shop Details | 1:87",
          ["oxygen lance", "tuyeres", "melt shop", "blast furnace", "steel mill", "steel", "ho details", "industrial",
           "foundry"],
          _x("HO Scale Oxygen Lances and Copper Tuyeres 3 pc Steel Mill Melt Shop Details 1:87", "detail parts", MOD,
             "Silver, Brown, Copper")),
    entry("refractory", "D", "Refractory Brick and Bags Pack", 2,
          "Reline material for the melt shop: two pallets of fire brick in crosswise courses, banded and capped, and two "
          "pallets of castable in bulk bags with their loops and spouts.",
          [_p("Brick-pallet", brick_pallet, "Caramel", 2, (1.6, "Desert Tan")), _p("Bag-pallet", bag_pallet, "Caramel", 2, (1.6, "White"))],
          "10.99", "HO Scale Fire Brick and Bulk Bag Pallets 4 pc | Steel Mill and Foundry Details | 1:87",
          ["fire brick", "refractory", "bulk bags", "pallets", "steel mill", "foundry", "ho details", "industrial",
           "loading dock"],
          _x("HO Scale Fire Brick and Bulk Bag Pallets 4 pc Steel Mill Foundry Details 1:87", "detail parts", ALL,
             "Wood, Tan, White")),
    entry("scrapboxes", "D", "Scrap Boxes and Charging Pans Pack", 2,
          "Two steel scrap boxes with ribbed walls and corner lugs, heaped with mixed scrap, and two low charging pans with "
          "sloped ends and side bails, half full.",
          [_p("Scrap-box", scrap_box, "Iron Gray Metallic", 2), _p("Charging-pan", charging_pan, "Iron Gray Metallic", 2)],
          "11.99", "HO Scale Scrap Boxes and Charging Pans 4 pc | Steel Mill and Scrap Yard Details | 1:87",
          ["scrap metal", "scrap box", "scrap yard", "steel mill", "minimill", "steel", "ho details", "industrial",
           "recycling"],
          _x("HO Scale Scrap Boxes and Charging Pans 4 pc Steel Mill Scrap Yard Details 1:87", "detail parts", MOD,
             "Iron Gray")),
]
