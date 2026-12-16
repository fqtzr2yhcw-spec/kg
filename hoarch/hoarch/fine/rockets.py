"""Rockets, fine-detail series (LOADS_FINE.md): 20 designs for the 0.2 mm nozzle, apart from the 20 rocketry
loads of hoarch.flatloads4 (no repeats of those): small and vintage rockets, launch-site scenery and ground
support details. Generic hardware only: no agency or maker names, flags or logos.

Long round bodies print in halves split along their axis, each lying on its joint face, with the fins set at
45 degrees to the joint so every fin leans up and out as it prints (no keel, no supports).
"""
import math

import numpy as np
from manifold3d import Manifold as M

from .kit import (B, Bc, C, CX, CY, D, EPS, S2, U, arr, ball, bar, bolts_ring, crate, door_x, door_y, drum, dish_up,
                  ext_x, ext_y, flange_z, ft, gas_cylinder, grating, handrail, handwheel_z, hcyl_x, hcyl_y, hexz, inch,
                  ladder, lattice_tower, louvres_x, louvres_y, nameplate_y, pallet, placard_y, rev, rev_x, ring_z, rod,
                  stairs, tank_x, tank_z, timber, truss_plane)
from .base import _p, car, entry, piece as solid, put


# ------------------------------------------------------------------ shared
def halves(m):
    """(upper, lower) halves of a body built about the x axis, each on its joint face for printing."""
    up = m.trim_by_plane((0.0, 0.0, 1.0), 0.0)
    lo = m.rotate([180, 0, 0]).trim_by_plane((0.0, 0.0, 1.0), 0.0)
    return up, lo


def fin(x_r0, x_r1, x_t0, x_t1, r_root, r_tip, t, ang):
    """A trapezoidal fin on a body along x: root chord x_r0..x_r1 at radius r_root, tip chord x_t0..x_t1 at
    r_tip, thickness t, at angle ``ang`` (degrees round x from +y); the tip edge bevelled to a 0.4 mm land."""
    a = math.radians(ang)
    rd = np.array([0.0, math.cos(a), math.sin(a)])
    tg = np.array([0.0, -math.sin(a), math.cos(a)])
    pts = []
    for x, r, h in ((x_r0, r_root, t), (x_r1, r_root, t), (x_t0, r_tip, 0.45), (x_t1, r_tip, 0.45)):
        for s in (-h / 2, h / 2):
            pts.append(tuple(np.array([x, 0, 0]) + rd * r + tg * s))
    return M.hull_points(pts)


def ogive_x(x0, L, R, tip=0.25, n=20):
    """A tangent-ogive nose from radius R at x0 to a rounded tip at x0+L, along +x."""
    rho = (R * R + L * L) / (2 * R)
    prof = [(0.0, 0.0), (R, 0.0)]
    for i in range(1, n + 1):
        t = L * i / n
        r = math.sqrt(max(rho * rho - t * t, 0.0)) + R - rho
        prof.append((max(r, tip), t))
    prof.append((0.0, L))
    return rev_x(prof, x0, 0.0, 0.0, 64)


def ogive_z(x, y, z0, L, R, tip=0.3, n=20):
    rho = (R * R + L * L) / (2 * R)
    prof = [(0.0, 0.0), (R, 0.0)]
    for i in range(1, n + 1):
        t = L * i / n
        prof.append((max(math.sqrt(max(rho * rho - t * t, 0.0)) + R - rho, tip), t))
    prof.append((0.0, L))
    return rev(prof, 64).translate([x, y, z0])


def band(x, R, w=0.5, h=0.2):
    """A raised joint band round a body along x."""
    return CX(x - w / 2, x + w / 2, 0.0, 0.0, R + h, 64)


def panel_x(x0, x1, R, ang, w, h=0.15):
    """An access panel 0.15 mm proud on a body along x, centred at angle ``ang``."""
    return B(x0, -w / 2, R - 0.3, x1, w / 2, R + h).rotate([ang - 90.0, 0, 0])


def lug_x(x0, x1, R, ang, w=0.8, h=0.6):
    """A launch lug or fitting block on a body along x, at angle ``ang``."""
    return B(x0, -w / 2, R - 0.3, x1, w / 2, R + h).rotate([ang - 90.0, 0, 0])


def yellow_stand(r_out, h=1.6, r_in=None, lugs=4):
    """A round yellow handling fixture standing on the plate, a lifting lug block at each quarter."""
    ms = [C(0, 0, 0, h, r_out, 64)]
    for i in range(lugs):
        a = 2 * math.pi * i / lugs + math.pi / 4
        ms.append(Bc((r_out + 0.3) * math.cos(a), (r_out + 0.3) * math.sin(a), 0, 1.4, 1.4, h))
    m = U(ms)
    if r_in:
        m = D(m, C(0, 0, 0.6, h + 1, r_in, 64))
    return m


# ================================================================== 1. sounding rocket pair
SR_R1, SR_R2 = inch(8.5), inch(7.0)          # booster 17 in, sustainer 14 in
SR_SPAN = 4.2                                # booster fin span beyond the body
SR_LEN = (ft(13.0), ft(1.0), ft(12.0), ft(7.5), ft(4.0))    # booster, interstage, sustainer, payload, nose


def sounding_rocket():
    """A two-stage sounding rocket along +x from its booster's nozzle: booster with four swept fins and the
    nozzle in its aft skirt, interstage cone, sustainer with four fins, payload section with its access
    doors, joint bands and launch lugs, and the ogive nose."""
    b, i_, s, p, n = SR_LEN
    R1, R2 = SR_R1, SR_R2
    x1 = b
    x2 = x1 + i_
    x3 = x2 + s
    x4 = x3 + p
    ms = [CX(0.0, x1, 0, 0, R1, 64), rev_x([(0, 0), (R1, 0), (R2, i_), (0, i_)], x1, 0, 0, 64),
          CX(x2, x4, 0, 0, R2, 64), ogive_x(x4, n, R2, 0.3)]
    ms.append(rev_x([(0, -1.2), (R1 * 0.75, -1.2), (R1, 0.4), (0, 0.4)], 0, 0, 0, 64))           # aft skirt
    for ang in (45, 135, 225, 315):
        ms.append(fin(0.4, 12.0, 4.6, 12.0, R1 - 0.2, R1 + SR_SPAN, 0.7, ang))
        ms.append(fin(x2 + 0.6, x2 + 10.0, x2 + 4.6, x2 + 10.0, R2 - 0.2, R1 + SR_SPAN, 0.65, ang))
    for x in (x1 - 0.4, x2 + 0.3, x3, x3 + p * 0.5, x4):
        ms.append(band(x, R2 if x > x1 else R1))
    for x in (x1 * 0.35, x1 * 0.75):
        ms.append(band(x, R1, 0.35, 0.15))
    for ang in (0, 180):
        ms.append(panel_x(x3 + 2.0, x3 + 7.0, R2, ang + 30, 2.2))
        ms.append(panel_x(x3 + 14.5, x3 + 18.5, R2, ang - 30, 1.6))
    ms += [lug_x(14.0, 16.0, R1, 90), lug_x(x2 + 18.0, x2 + 20.0, R2, 90)]
    m = U(ms)
    noz = rev_x([(0, -1.3), (R1 * 0.62, -1.3), (R1 * 0.25, 1.8), (0, 1.8)], 0, 0, 0, 48)          # the nozzle's mouth
    return D(m, noz)


@solid
def sounding_half_a():
    return halves(sounding_rocket())[0]


@solid
def sounding_half_b():
    return halves(sounding_rocket())[1]


@solid
def rocket_dolly():
    """A yellow handling dolly: a low frame with a padded saddle cut to the booster, four wheels on its sides,
    and a towbar folded down on the plate."""
    L, W, H = 16.0, 9.0, 2.6
    m = U(B(-L / 2, -W / 2, 0, L / 2, W / 2, H - 0.8), B(-L / 2 + 1.0, -W / 2, H - 0.8 - EPS, L / 2 - 1.0, W / 2, H))
    m = D(m, B(-L / 2 + 1.6, -W / 2 - 1, 0, L / 2 - 1.6, -W / 2 + 0.25, 1.1), B(-L / 2 + 1.6, W / 2 - 0.25, 0, L / 2 - 1.6, W / 2 + 1, 1.1))
    ms = [m]
    for x in (-L / 2 + 2.4, L / 2 - 2.4):
        for y, o in ((-W / 2, -1), (W / 2, 1)):
            ms.append(CY(min(y, y + o * 0.7), max(y, y + o * 0.7), x, 1.2, 1.2, 32))
            ms.append(CY(min(y, y + o * 0.95), max(y, y + o * 0.95), x, 1.2, 0.45, 12))
    for x in (-3.0, 3.0):                       # saddle pads
        ms.append(B(x - 1.0, -2.6, H - EPS, x + 1.0, 2.6, H + 0.5))
    ms.append(bar((L / 2, 0, 1.0), (L / 2 + 5.0, 0, 0.35), 0.7))
    ms.append(C(L / 2 + 5.3, 0, 0, 0.5, 0.7, 20))
    return U(ms)


def scene_sounding():
    s, zd, L = car(50.0)
    rk = sounding_rocket()
    bb = rk.bounding_box()
    for y in (-8.0, 8.0):
        for x in (L / 2 - 38.0, L / 2 + 36.0):
            put(s, rocket_dolly(), "Sunflower Yellow", None, x, y, zd)
        zc = zd + 3.1 + SR_R1
        s.setdefault("white", []).append(rk.translate([L / 2 - (bb[0] + bb[3]) / 2, y, zc]))
    return s


# ================================================================== 2. research rocket on its erector cradle
RR_R = inch(16.0)
RR_L = ft(44.0)


def research_rocket():
    """A 1950s-style liquid-fuel research rocket along +x: rounded ogive nose, the long tank section with its
    weld bands and a row of access ports, the tail with four big fins and their outboard fairings, the
    nozzle in the tail, the graphite vanes' stubs."""
    R = RR_R
    Lb = RR_L - ft(9.0)
    ms = [CX(0.0, Lb, 0, 0, R, 72), ogive_x(Lb, ft(9.0), R, 0.5)]
    ms.append(rev_x([(0, -2.0), (R * 0.85, -2.0), (R, 0.2), (0, 0.2)], 0, 0, 0, 72))          # boat tail
    for ang in (45, 135, 225, 315):
        ms.append(fin(-1.6, 24.0, 2.0, 12.0, R - 0.2, R + 9.5, 0.9, ang))
        a = math.radians(ang)
        tip = np.array([0, math.cos(a), math.sin(a)]) * (R + 9.5)
        ms.append(rev_x([(0, 0), (0.75, 0.4), (0.75, 8.6), (0, 10.0)], 2.0, tip[1], tip[2], 16))    # tip fairing
    for x in np.arange(28.0, Lb - 2.0, 18.0):
        ms.append(band(x, R, 0.45, 0.15))
    ms.append(band(26.0, R, 0.8, 0.25))
    ms.append(band(Lb - 1.0, R, 0.8, 0.25))
    for x in (40.0, 70.0, 100.0):                      # ports, on the sides
        for ang in (30, 210):
            ms.append(C(0, 0, R - 0.3, R + 0.25, 0.65, 20).rotate([ang - 90.0, 0, 0]).translate([x, 0, 0]))
    ms.append(panel_x(Lb - 16.0, Lb - 6.0, R, 0, 3.0))
    ms.append(panel_x(Lb - 16.0, Lb - 6.0, R, 180, 3.0))
    m = U(ms)
    return D(m, rev_x([(0, -2.2), (R * 0.6, -2.2), (R * 0.25, 2.5), (0, 2.5)], 0, 0, 0, 48))


@solid
def research_half_a():
    return halves(research_rocket())[0]


@solid
def research_half_b():
    return halves(research_rocket())[1]


RC_L, RC_W, RC_H = 150.0, 14.0, 4.6


@solid
def erector_cradle():
    """The erector's strongback: two Pratt trusses for sides on a deck, three saddles cut to the rocket's
    curve with their liner pads, the pivot trunnions at the aft end and the lift-cylinder lugs, a hand rail
    walkway down one side. Gray."""
    L, W, H = RC_L, RC_W, RC_H
    ms = [B(0, -W / 2, 0, L, W / 2, 0.8)]
    for y in (-W / 2 + 0.3, W / 2 - 0.3):
        ms.append(truss_plane((0, y, 0.6), (L, y, 0.6), (0, 0, H - 1.2), 14, 0.7, 0.55, "pratt"))
    zc = H + RR_R * 0.55
    for x in (12.0, 70.0, 128.0):
        sad = B(x - 3.0, -W / 2, 0, x + 3.0, W / 2, H + RR_R * 0.75)
        sad = D(sad, CX(x - 4, x + 4, 0, zc, RR_R + 0.25, 72))
        ms.append(sad)
        ms.append(D(B(x - 2.5, -RR_R * 0.9, H, x + 2.5, RR_R * 0.9, H + 1.2), CX(x - 4, x + 4, 0, zc, RR_R, 72)))
    for sy in (-1, 1):                                          # trunnions at the aft end
        ms.append(B(-1.6, sy * (W / 2 - 0.5), 0, 2.4, sy * (W / 2 + 1.4), 4.0))
        ms.append(hcyl_y(min(sy * (W / 2 + 1.3), sy * (W / 2 + 2.2)), max(sy * (W / 2 + 1.3), sy * (W / 2 + 2.2)), 0.4, 2.6, 1.0, 0.0))
    for x in (55.0, 85.0):
        ms.append(B(x - 1.6, -2.0, 0, x + 1.6, 2.0, 1.6))
    return U(ms)


def scene_research():
    s, zd, L = car(50.0)
    put(s, erector_cradle(), "Gray", None, L / 2, 0, zd)
    rk = research_rocket()
    zc = zd + RC_H + RR_R * 0.55
    s.setdefault("white", []).append(rk.translate([L / 2 - RC_L / 2 + 4.0, 0, zc]))
    return s


# ================================================================== 3. strap-on booster pair
SB_R = inch(20.0)
SB_L = ft(36.0)


def strapon_booster():
    """A strap-on solid booster along +x: aft skirt flared over the nozzle, five case segments with their
    joint bands, the systems tunnel down one side, the forward and aft attach fittings, the ogive nose."""
    R = SB_R
    Lc = SB_L - ft(7.0)
    ms = [CX(0.0, Lc, 0, 0, R, 72), ogive_x(Lc, ft(7.0), R, 0.5)]
    ms.append(rev_x([(0, -6.0), (R + 1.4, -6.0), (R + 1.2, -5.4), (R, 0.5), (0, 0.5)], 0, 0, 0, 72))    # aft skirt
    for i in range(1, 5):
        ms.append(band(i * Lc / 5, R, 0.7, 0.2))
    ms.append(B(-5.0, -0.75, R - 0.4, Lc + 2.0, 0.75, R + 0.55).rotate([0, 0, 0]))   # systems tunnel (top)
    for x in (Lc - 4.0, 6.0):
        ms.append(B(x - 1.6, -1.5, -R - 0.9, x + 1.6, 1.5, -R + 0.5))        # attach fittings (on the inboard side)
        ms.append(B(x - 0.6, -0.6, -R - 1.4, x + 0.6, 0.6, -R))
    for ang in (60, 120, 240, 300):
        ms.append(panel_x(-5.0, -1.2, R + 1.0, ang, 2.0))
    m = U(ms)
    return D(m, rev_x([(0, -6.2), (R * 0.85, -6.2), (R * 0.35, -1.0), (0, -1.0)], 0, 0, 0, 48))


@solid
def booster_half_a():
    return halves(strapon_booster().rotate([90, 0, 0]))[0]


@solid
def booster_half_b():
    return halves(strapon_booster().rotate([90, 0, 0]))[1]


@solid
def booster_saddle():
    """A yellow shipping saddle for the booster: base plate, web cut to its curve, liner, gussets."""
    W, T = 2 * SB_R + 3.0, 4.4
    zc = SB_R * 0.55 + 1.2
    web = D(B(-T / 2, -W / 2, 0, T / 2, W / 2, zc + SB_R * 0.2), CX(-2, 2, 0, zc, SB_R + 0.2, 72))
    ms = [web, B(-T / 2 - 1.6, -W / 2, 0, T / 2 + 1.6, W / 2, 0.8)]
    for y in (-W / 2 + 0.8, 0.0, W / 2 - 0.8):
        ms.append(M.hull_points([(x, y + dy, z) for x in (-T / 2 - 1.6, T / 2 + 1.6) for dy in (-0.25, 0.25) for z in (0.8, 0.8)] +
                                [(0, y + dy, z) for dy in (-0.25, 0.25) for z in (0.8, min(zc - SB_R * 0.8, 2.5))]))
    return U(ms)


def scene_boosters():
    s, zd, L = car(50.0)
    rk = strapon_booster()
    bb = rk.bounding_box()
    for y in (-SB_R - 1.2, SB_R + 1.2):
        for x in (L / 2 - 40.0, L / 2 + 40.0):
            put(s, booster_saddle(), "Sunflower Yellow", None, x, y, zd)
        s.setdefault("white", []).append(rk.rotate([180 if y > 0 else 0, 0, 0]).translate([L / 2 - (bb[0] + bb[3]) / 2, y, zd + SB_R * 0.55 + 1.2]))
    return s


# ================================================================== 4. fin can and fin crate
FC_R = inch(24.0)


@solid
def fin_can():
    """A finned aft section standing on its yellow handling ring: the can with its stringers and the
    actuator fairings, four fins with their roots in the fin-attach fittings, the aft ring with its bolt
    heads, the nozzle cut-out. Yellow below the change, white above."""
    R = FC_R
    zb = 1.6
    H = 13.0
    ms = [yellow_stand(R + 1.2, zb, None, 4), C(0, 0, zb - EPS, zb + H, R, 72)]
    for i in range(16):                               # stringers
        a = 2 * math.pi * (i + 0.5) / 16
        ms.append(Bc((R) * math.cos(a), R * math.sin(a), zb, 0.45, 0.45, H).rotate([0, 0, 0]))
    ms.append(ring_z(0, 0, zb + H - 0.6, zb + H, R + 0.3, R - 0.6))
    ms.append(ring_z(0, 0, zb, zb + 0.8, R + 0.4, R - 0.6))
    for ang in (45, 135, 225, 315):
        a = math.radians(ang)
        c, s_ = math.cos(a), math.sin(a)
        f = M.hull_points([(r * c + t * -s_, r * s_ + t * c, z) for (r, z0, z1, th) in
                           ((R - 0.2, zb + 0.6, zb + 11.0, 0.8), (R + 9.0, zb + 0.6, zb + 4.6, 0.5))
                           for t in (-th / 2, th / 2) for z in (z0, z1) for r in (r,)])
        ms.append(f)
        fair = M.hull_points([((R - 0.2) * c + t * -s_, (R - 0.2) * s_ + t * c, z) for t in (-1.0, 1.0) for z in (zb + 0.6, zb + 12.0)] +
                             [((R + 1.0) * c + t * -s_, (R + 1.0) * s_ + t * c, z) for t in (-0.7, 0.7) for z in (zb + 0.6, zb + 10.5)])
        ms.append(fair)
    ms.append(bolts_ring(0, 0, zb + H, R - 0.15, 24, 0.24, 0.2))
    m = U(ms)
    return D(m, C(0, 0, zb + 2.0, zb + H + 1, R - 0.9, 72))


@solid
def fin_crate():
    """An open crate of four spare fins standing on edge in their slotted cradles, the crate's ends braced.
    Wood below the change, the fins white above."""
    L, W, H = 30.0, 14.0, 3.2
    ms = [B(0, 0, 0, L, W, 1.0)]
    for x in (0.0, L - 1.0):
        ms.append(B(x, 0, 0, x + 1.0, W, H + 4.0))
        ms.append(bar((x + 0.5, 0.6, 1.0), (x + 0.5, W - 0.6, H + 3.4), 0.6))
    for y in (0.0, W - 0.8):
        ms.append(B(0, y, 0, L, y + 0.8, H))
    for y in (2.4, 5.4, 8.4, 11.4):
        ms.append(B(2.0, y - 0.9, 1.0 - EPS, L - 2.0, y + 0.9, H))
        ms.append(M.hull_points([(x, y + t, z) for t in (-0.4, 0.4) for (x, z) in
                                 ((3.0, H - 0.1), (27.0, H - 0.1), (27.0, H + 4.2), (16.0, H + 9.0), (12.0, H + 9.0))]))
    return U(ms)


def scene_fincan():
    s, zd, L = car(40.0)
    put(s, fin_can(), "Sunflower Yellow", (1.6, "White"), 40.0, 0, zd)
    put(s, fin_crate(), "Caramel", (3.2, "White"), 100.0, 0, zd, rz=90)
    return s


# ================================================================== 5. payload adapter rings
def _adapter(R0, R1, H, ribs=12):
    """A conical payload adapter standing on its big end: the shell with its ribs, the bolted flange at the
    foot, the clamp band ring at the top with its two half-clamps and tensioning bolts."""
    zb = 1.6
    t = 0.9
    prof = [(R0 - t, 0), (R0, 0), (R1, H), (R1 - t, H)]
    shell = rev(prof, 72).translate([0, 0, zb])
    ms = [yellow_stand(R0 + 1.0, zb, R0 - 2.5, 4), shell, ring_z(0, 0, zb, zb + 0.8, R0 + 0.6, R0 - t)]
    for i in range(ribs):
        a = 2 * math.pi * i / ribs
        c, s_ = math.cos(a), math.sin(a)
        ms.append(M.hull_points([(r * c - w * s_, r * s_ + w * c, z) for (r, z) in ((R0 - 0.1, zb + 0.8), (R0 + 0.35, zb + 0.8),
                                                                                  (R1 - 0.1, zb + H - 1.2), (R1 + 0.35, zb + H - 1.2))
                                 for w in (-0.25, 0.25)]))
    ms.append(bolts_ring(0, 0, zb + 0.8, R0 + 0.1, ribs * 2, 0.24, 0.2, math.pi / ribs / 2))
    ms.append(ring_z(0, 0, zb + H - 1.2, zb + H + 0.4, R1 + 0.5, R1 - t))           # clamp band
    for a in (0.0, math.pi):
        ms.append(Bc((R1 + 0.6) * math.cos(a), (R1 + 0.6) * math.sin(a), zb + H - 1.1, 1.0, 1.6, 1.3))
    return U(ms)


@solid
def adapter_large():
    return _adapter(10.5, 7.0, 8.5)


@solid
def adapter_small():
    return _adapter(7.0, 4.8, 5.6, 10)


@solid
def sep_ring_stack():
    """Three separation rings stacked on spacer blocks on a yellow fixture plate, the top one showing its
    bolt circle and the spring-plunger bosses."""
    R = 7.6
    ms = [yellow_stand(R + 1.0, 1.2, R - 2.4, 4)]
    z = 1.2
    for i in range(3):
        ms.append(ring_z(0, 0, z, z + 1.4, R, R - 1.2))
        ms.append(ring_z(0, 0, z + 0.4, z + 1.0, R + 0.3, R - 1.2))
        z += 1.4
        if i < 2:
            for k in range(8):
                a = 2 * math.pi * k / 8
                ms.append(Bc((R - 0.6) * math.cos(a), (R - 0.6) * math.sin(a), z - EPS, 1.2, 1.4, 0.9 + 2 * EPS).rotate([0, 0, 0]))
            z += 0.9
    ms.append(bolts_ring(0, 0, z, R - 0.6, 24, 0.22, 0.2))
    for k in range(4):
        a = 2 * math.pi * k / 4 + 0.4
        ms.append(C((R - 0.6) * math.cos(a), (R - 0.6) * math.sin(a), z - EPS, z + 0.6, 0.45, 12))
    return U(ms)


def scene_adapters():
    s, zd, L = car(40.0)
    put(s, adapter_large(), "Sunflower Yellow", (1.6, "Silver"), 30.0, 0, zd)
    put(s, adapter_small(), "Sunflower Yellow", (1.6, "Silver"), 62.0, -7.5, zd)
    put(s, adapter_small(), "Sunflower Yellow", (1.6, "Silver"), 62.0, 7.5, zd)
    put(s, sep_ring_stack(), "Sunflower Yellow", (1.2, "Silver"), 95.0, 0, zd)
    put(s, crate(18.0, 12.0, 7.0), "Caramel", None, 124.0, 0, zd, rz=90)
    return s


# ================================================================== 6. engine thrust structure
@solid
def thrust_structure():
    """A rocket stage's engine thrust structure standing on its yellow fixture: the centre thrust post with
    the gimbal block and the engine-mount pad, sixteen struts in V pairs up to the outer thrust ring, its
    bolt circle and the actuator brackets. Yellow fixture, gray structure."""
    zb = 1.6
    R0, R1, H = 2.6, 11.0, 10.0
    ms = [C(0, 0, 0, zb, 6.0, 48), Bc(0, 0, 0, 16.0, 3.0, zb), Bc(0, 0, 0, 3.0, 16.0, zb)]
    ms.append(C(0, 0, zb - EPS, zb + 2.6, R0 + 0.8, 48))                # engine mount pad and gimbal block
    ms.append(Bc(0, 0, zb + 2.6 - EPS, 3.6, 3.6, 1.6))
    ms.append(C(0, 0, zb + 4.2 - EPS, zb + 5.2, R0 + 0.4, 48))
    n = 8
    for i in range(n):
        a = 2 * math.pi * i / n
        for da in (-0.18, 0.18):
            p = (R0 * math.cos(a), R0 * math.sin(a), zb + 4.8)
            q = (R1 * math.cos(a + da), R1 * math.sin(a + da), zb + H - 0.6)
            ms.append(bar(p, q, 0.7))
    ring = ring_z(0, 0, zb + H - 1.0, zb + H, R1 + 0.6, R1 - 0.9, 72)
    ms.append(ring)
    ms.append(bolts_ring(0, 0, zb + H, R1 - 0.15, 32, 0.24, 0.2))
    for a in (0.0, math.pi / 2):                                          # actuator brackets
        ms.append(bar((R0 * math.cos(a), R0 * math.sin(a), zb + 2.0), (7.0 * math.cos(a), 7.0 * math.sin(a), zb + H - 1.0), 0.9))
    for k in range(4):                                                    # fixture legs up to the ring
        a = 2 * math.pi * k / 4 + math.pi / 4
        ms.append(Bc(R1 * math.cos(a), R1 * math.sin(a), 0, 1.6, 1.6, zb + H - 1.0))
    return U(ms)


def scene_thrust():
    s, zd, L = car(40.0)
    put(s, thrust_structure(), "Sunflower Yellow", (1.6, "Gray"), 38.0, 0, zd)
    put(s, thrust_structure(), "Sunflower Yellow", (1.6, "Gray"), 100.0, 0, zd, rz=22.5)
    return s


# ================================================================== 7. truss interstage
@solid
def truss_interstage():
    """A tubular truss interstage standing on its yellow fixture: lower and upper rings joined by 24 struts
    in a zig-zag, the separation fittings on the upper ring with their bolts, and the retro-motor brackets."""
    zb = 1.6
    R, H = 11.0, 11.0
    n = 12
    ms = [yellow_stand(R + 1.2, zb, R - 3.0, 4), ring_z(0, 0, zb - EPS, zb + 1.0, R + 0.4, R - 0.9, 72),
          ring_z(0, 0, zb + H - 1.0, zb + H, R + 0.4, R - 0.9, 72)]
    for i in range(n):
        a0 = 2 * math.pi * i / n
        a1 = 2 * math.pi * (i + 0.5) / n
        a2 = 2 * math.pi * (i + 1) / n
        lo = lambda a: ((R - 0.25) * math.cos(a), (R - 0.25) * math.sin(a), zb + 0.8)
        hi = lambda a: ((R - 0.25) * math.cos(a), (R - 0.25) * math.sin(a), zb + H - 0.8)
        ms += [rod(lo(a0), hi(a1), 0.36, 12), rod(lo(a2), hi(a1), 0.36, 12)]
        ms.append(Bc(*hi(a1)[:2], zb + H - EPS, 1.2, 1.2, 0.6).rotate([0, 0, 0]))
        ms.append(hexz(*hi(a1)[:2], zb + H + 0.6, 0.3, 0.25))
    for k in range(4):
        a = 2 * math.pi * k / 4 + 0.26
        ms.append(Bc((R + 0.9) * math.cos(a), (R + 0.9) * math.sin(a), zb + 0.5, 1.4, 1.4, 4.0))
        ms.append(C((R + 0.9) * math.cos(a), (R + 0.9) * math.sin(a), zb + 4.5 - EPS, zb + 7.5, 0.55, 16))
    return U(ms)


def scene_trussinter():
    s, zd, L = car(50.0)
    put(s, truss_interstage(), "Sunflower Yellow", (1.6, "Silver"), 40.0, 0, zd)
    put(s, truss_interstage(), "Sunflower Yellow", (1.6, "Silver"), 90.0, 0, zd, rz=15)
    put(s, crate(22.0, 14.0, 8.0), "Caramel", None, 138.0, 0, zd, rz=90)
    return s


# ================================================================== 8. cryogenic storage tank with vaporizers
@solid
def cryo_tank():
    """A vertical vacuum-jacketed oxygen tank on its pad: the jacket on a skirt with its access door, the
    dished top with the relief valves and vent stack, the caged ladder and the top platform's rail, the
    instrument panel and the bottom fill and drain piping with its valves. Concrete pad below the change,
    tank white above."""
    R, H = 8.0, 46.0
    pad = 1.2
    ms = [B(-13.0, -13.0, 0, 13.0, 13.0, pad)]
    ms.append(B(-13.0, -13.0, pad - EPS, 13.0, -12.3, pad + 0.8))           # containment curb
    ms.append(tank_z(0, 0, pad - EPS, pad + H, R, 0.3, 96))
    for z in (pad + 4.0, pad + 16.0, pad + 28.0, pad + 40.0):
        ms.append(rev([(R - 0.1, z - 0.6), (R, z - 0.6), (R + 0.2, z - 0.4), (R + 0.2, z), (R - 0.1, z)], 96))
    ms.append(door_y(-2.0, 2.0, pad, pad + 7.0, -R * 0.96, -1).translate([0, 0, 0]))
    ms.append(B(-2.3, -R + 0.4, pad, 2.3, -R * 0.9 - 0.3, pad + 7.5))
    top = pad + H
    for x, y in ((2.0, 1.0), (-1.5, 2.5)):
        ms.append(C(x, y, top - 1.5, top + 1.4, 0.45, 16))
        ms.append(C(x, y, top + 1.4 - EPS, top + 1.9, 0.7, 16))
    ms.append(C(-2.0, -2.0, top - 1.5, top + 5.0, 0.4, 16))
    ms.append(ladder(R + 0.55, 0, pad, top, 2.2, "y"))
    for z in np.arange(pad + 3.0, top - 1, 6.0):
        ms.append(B(R - 0.2, -0.3, z - 0.25, R + 0.6, 0.3, z + 0.25))
    ms.append(handrail([(R * 0.62 * math.cos(a), R * 0.62 * math.sin(a), top - 0.5) for a in np.linspace(-1.2, 1.2, 6)],
                       ft(3.0), 3.0, True, posts_from=top - 1.6))
    ms.append(B(-R - 0.6, -3.0, pad + 9.0, -R + 0.4, 3.0, pad + 15.0))      # instrument panel
    for z in (pad + 10.5, pad + 12.0, pad + 13.5):
        ms.append(CX(-R - 0.9, -R - 0.5, -1.5, z, 0.45, 16))
        ms.append(CX(-R - 0.9, -R - 0.5, 1.5, z, 0.45, 16))
    for y in (-4.0, 4.0):
        ms.append(hcyl_y(min(y, y * 3), max(y, y * 3), 10.0, pad + 1.0, 0.7, pad))
    ms.append(hcyl_x(R - 1.0, 13.0, 0.0, pad + 1.0, 0.8, pad))
    ms.append(B(9.0, -1.0, pad - EPS, 10.6, 1.0, pad + 3.2))
    ms.append(handwheel_z(9.8, 0, pad + 3.2, 0.9, 0.4))
    return U(ms)


@solid
def vaporizer_bank():
    """An ambient-air vaporizer: two rows of finned tubes (eight fins each) between the bottom and top
    headers, the frame posts, cross-bracing and the inlet and outlet piping. Aluminium; prints standing."""
    nx, ny = 4, 2
    p = 3.2
    H = 30.0
    ms = [B(-1.6, -1.6, 0, nx * p - 1.6, ny * p - 1.6, 0.8)]
    for i in range(nx):
        for j in range(ny):
            x, y = i * p, j * p
            ms.append(C(x, y, 0.8 - EPS, H, 0.45, 16))
            for k in range(8):
                ms.append(Bc(x, y, 0.8, 2.7, 0.4, H - 1.6).rotate([0, 0, 0]).translate([-x, -y, 0]).rotate([0, 0, 22.5 * k]).translate([x, y, 0]))
    ms.append(B(-1.6, -0.7, H - 1.0, nx * p - 1.6, 0.7, H))
    ms.append(B(-1.6, p - 0.7, H - 1.0, nx * p - 1.6, p + 0.7, H))
    ms.append(B(-1.6, -1.6, H - 0.6, nx * p - 1.6, ny * p - 1.6, H + 0.4))
    for x in (-1.6, nx * p - 2.4):
        for y in (-1.6, ny * p - 2.4):
            ms.append(B(x, y, 0, x + 0.8, y + 0.8, H + 0.4))
    ms.append(C(nx * p - 1.6 + 0.8, p / 2, 0, H + 0.4, 0.6, 16))
    ms.append(B(nx * p - 1.6 - EPS, p / 2 - 0.6, H - 0.6, nx * p - 1.6 + 1.4, p / 2 + 0.6, H + 0.4))
    return U(ms)


def scene_cryotank():
    s = {}
    put(s, cryo_tank(), "Light Gray", (1.2, "White"), 0, 0, 0)
    put(s, vaporizer_bank(), "Silver", None, 26.0, -8.0, 0)
    put(s, vaporizer_bank(), "Silver", None, 26.0, 8.0, 0)
    return s


# ================================================================== 9. launch mount
LM_W, LM_H = 56.0, 12.0


@solid
def launch_mount():
    """A launch mount: the concrete pedestal with its square flame opening and the flame trench arches
    under it, a stair up one side; on the deck the four hold-down posts with their clamp arms, two tail
    service masts with umbilical plates and cable trays, the deluge spray ring round the opening and its
    riser, the deck's edge rail. Concrete below the change, steel above."""
    W, H = LM_W, LM_H
    o = 10.0
    ms = [B(-W / 2, -W / 2, 0, W / 2, W / 2, H)]
    m = U(ms)
    m = D(m, B(-o, -o, -1, o, o, H + 1))
    arch = ext_y([(-8.0, -1), (8.0, -1), (8.0, 6.0), (0.0, 10.0), (-8.0, 6.0)], -W, W)       # trench under it, both ways
    m = D(m, arch)
    for x in (-W / 2 + 3.0, W / 2 - 3.0):
        m = D(m, B(x - 0.15, -W / 2 - 1, 1.0, x + 0.15, -W / 2 + 0.25, H - 1.0))           # form-tie lines
    ms = [m]
    ms.append(stairs(W / 2 + 2.45, -W / 2 + 4.0, 0, 13.0, H, 5.0, (0, 1), False))
    zd = H
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (o + 3.0), sy * (o + 3.0)
            ms.append(Bc(x, y, zd - EPS, 3.4, 3.4, 0.6))
            ms.append(Bc(x, y, zd + 0.6 - EPS, 2.0, 2.0, 4.0))
            tip = (x - sx * 2.6, y - sy * 2.6)                       # the clamp arm, its underside at 45 degrees into the post
            ms.append(M.hull_points([(x + dx, y + dy, z) for dx in (-1.0, 1.0) for dy in (-1.0, 1.0) for z in (zd + 2.0, zd + 5.4)] +
                                    [(tip[0] + dx, tip[1] + dy, z) for dx in (-0.45, 0.45) for dy in (-0.45, 0.45) for z in (zd + 4.6, zd + 5.4)]))
            ms.append(hexz(x, y, zd + 5.4, 0.4, 0.3))
    for sy in (-1, 1):                         # tail service masts
        y = sy * (o + 11.0)
        ms.append(Bc(0, y, zd - EPS, 7.0, 5.0, 0.8))
        ms.append(Bc(0, y, zd + 0.8 - EPS, 5.0, 3.0, 14.0))
        ms.append(Bc(0, y - sy * 1.5, zd + 8.0, 3.6, 0.6, 4.6).translate([0, -sy * 0.3, 0]))
        yf = y - 1.5 * sy                                   # the mast's face toward the rocket
        for z in np.arange(zd + 2.0, zd + 14.0, 2.4):
            ms.append(B(-2.5, yf + sy * 0.1, z, 2.5, yf - sy * 0.25, z + 0.4))
        ms.append(Bc(0, y, zd + 14.8 - EPS, 5.8, 3.8, 0.6))
        ms.append(Bc(-3.3, y + sy * 0.4, zd - EPS, 1.4, 1.4, 14.0))         # cable tray riser
    ring = D(B(-o - 1.6, -o - 1.6, zd - EPS, o + 1.6, o + 1.6, zd + 0.8), B(-o - 0.8, -o - 0.8, zd - 1, o + 0.8, o + 0.8, zd + 2))
    ms.append(ring)
    for x in np.linspace(-o, o, 7):
        for y in (-o - 1.2, o + 1.2):
            ms.append(C(x, y, zd + 0.8 - EPS, zd + 1.2, 0.3, 8))
    ms.append(C(o + 1.2, o + 1.2, zd - EPS, zd + 3.0, 0.8, 16))
    edge = [(-W / 2 + 0.4, -W / 2 + 0.4, zd), (W / 2 - 0.4, -W / 2 + 0.4, zd), (W / 2 - 0.4, W / 2 - 0.4, zd), (-W / 2 + 0.4, W / 2 - 0.4, zd),
            (-W / 2 + 0.4, -W / 2 + 0.4, zd)]
    ms.append(handrail(edge, ft(3.5), 4.5, True))
    return U(ms)


def scene_launchmount():
    s = {}
    put(s, launch_mount(), "Light Gray", (LM_H, "Gray"), 0, 0, 0)
    return s


# ================================================================== 10. blockhouse
@solid
def blockhouse():
    """A launch-control blockhouse: a thick concrete dome on its ring wall, the entry tunnel with the blast
    door and its lintel, three periscope housings and two vent stacks on the dome, the antenna mast base,
    the cable duct running off to the pad, and the form-board lines on the walls."""
    R = 24.0
    Hw = 6.0
    ms = [C(0, 0, 0, Hw, R + 1.2, 128)]
    dome = rev([(0, 0), (R + 1.2, 0)] + [((R + 1.2) * math.cos(a), (R + 1.2) * 0.62 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 24)][1:], 128)
    ms.append(dome.translate([0, 0, Hw - EPS]))
    for z in np.arange(1.2, Hw, 1.2):
        ms.append(rev([(R + 1.0, z - 0.15), (R + 1.4, z - 0.15), (R + 1.4, z + 0.15), (R + 1.0, z + 0.15)], 128))
    Rt = (R + 1.2)
    ms.append(B(-5.0, -Rt - 9.0, 0, 5.0, -R + 2.0, 9.0))                     # entry tunnel
    ms.append(M.hull_points([(x, y, z) for x in (-5.0, 5.0) for (y, z) in ((-Rt - 9.0, 9.0), (-R + 2.0, 9.0), (-R + 2.0, 11.0), (-Rt - 9.0, 9.6))]))
    ms.append(door_y(-2.6, 2.6, 0.0, 7.0, -Rt - 9.0, -1))
    ms.append(B(-3.4, -Rt - 9.6, 7.4, 3.4, -Rt - 8.9, 8.4))
    dz = lambda r: Hw + (R + 1.2) * 0.62 * math.sqrt(max(0.0, 1 - (r / (R + 1.2)) ** 2))
    for ang, r in ((60, 10.0), (100, 13.0), (140, 9.0)):
        x, y = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
        ms.append(C(x, y, dz(r) - 2.0, dz(r) + 3.2, 1.3, 24))
        ms.append(B(x - 1.0, y - 1.6, dz(r) + 2.0, x + 1.0, y - 0.6, dz(r) + 3.2))
        ms.append(C(x, y, dz(r) + 3.2 - EPS, dz(r) + 3.6, 1.6, 24))
    for ang, r in ((-20, 12.0), (200, 15.0)):
        x, y = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
        ms.append(C(x, y, dz(r) - 2.0, dz(r) + 4.0, 0.9, 20))
        ms.append(C(x, y, dz(r) + 4.0 - EPS, dz(r) + 4.8, 1.5, 20, 0.9))
    ms.append(C(0, 0, dz(0) - 1.0, dz(0) + 1.0, 2.0, 24))
    ms.append(B(R - 2.0, -3.0, 0, R + 26.0, 3.0, 1.6))                         # cable duct to the pad
    for x in np.arange(R + 2.0, R + 26.0, 4.0):
        ms.append(B(x, -3.2, 1.6 - EPS, x + 0.5, 3.2, 1.9))
    return U(ms)


# ================================================================== 11. umbilical mast
UM_PED = 5.0


@solid
def umbilical_mast():
    """An umbilical mast on its concrete plinth: a lattice mast with three platform levels on grating, the
    two swing arms folded down along the mast with their umbilical plates, the cable and propellant line
    bundle up one face, the lightning finial, and the plinth's stairs. Concrete below the change, steel above."""
    pad = 3.0
    W, H = 14.0, 72.0
    ms = [B(-18.0, -18.0, 0, 18.0, 18.0, pad), Bc(0, 0, pad - EPS, W + 2.0, W + 2.0, UM_PED - pad)]
    ms.append(stairs(-18.0 + 3.0, -18.0 - 6.0, 0, 6.0, pad, 4.0, (0, 1), False))
    pad = UM_PED
    ms.append(lattice_tower(0, 0, pad - EPS, pad + H, W, W, 10, 0.9, 0.6))
    for z in (pad + H * 0.33, pad + H * 0.66, pad + H):
        ms.append(grating(-W / 2, -W / 2, W / 2, W / 2, z + 0.5, 0.6, 0.8, 0.35, 0.25))
    ms.append(handrail([(-W / 2 + 0.3, -W / 2 + 0.3, pad + H + 0.5), (W / 2 - 0.3, -W / 2 + 0.3, pad + H + 0.5),
                        (W / 2 - 0.3, W / 2 - 0.3, pad + H + 0.5), (-W / 2 + 0.3, W / 2 - 0.3, pad + H + 0.5),
                        (-W / 2 + 0.3, -W / 2 + 0.3, pad + H + 0.5)], ft(3.5), 3.5))
    for x in (-3.5, 3.5):                                     # swing arms folded down the +y face
        y0 = W / 2 - 0.1
        ms.append(B(x - 1.4, y0 - EPS, pad + 10.0, x + 1.4, y0 + 1.6, pad + 44.0))
        for z in np.arange(pad + 11.0, pad + 43.0, 3.0):
            ms.append(B(x - 1.6, y0 + 1.6 - EPS, z, x + 1.6, y0 + 2.0, z + 0.5))
        ms.append(B(x - 1.8, y0 - EPS, pad + 44.0, x + 1.8, y0 + 2.4, pad + 48.0))     # umbilical plate
        ms.append(B(x - 1.0, y0, pad - EPS, x + 1.0, y0 + 1.6, pad + 10.0 + EPS))      # hinge pedestal
    ms.append(B(W / 2 - 0.2, -3.0, pad, W / 2 + 1.4, 3.0, pad + H - 4.0))        # line and cable bundle
    for y in (-2.2, 0.0, 2.2):
        ms.append(C(W / 2 + 1.4, y, pad, pad + H - 4.0, 0.55, 12))
    ms.append(C(0, 0, pad + H + 0.5 - EPS, pad + H + 9.0, 0.5, 12))
    ms.append(C(0, 0, pad + H + 0.5 - EPS, pad + H + 2.0, 1.2, 16))
    return U(ms)


# ================================================================== 12. vertical engine test stand
TS_H = 14.0


@solid
def test_stand():
    """A vertical rocket-engine test stand: the concrete base with the flame bucket and its exhaust arch
    out one side, the steel test frame on top (four columns, braces, two grated levels), the thrust mount
    plate with its opening for the engine, the run tank standing on the frame's top with its pressurant
    bottles and feed line, the instrument shed and a stair. Concrete below the change, steel above."""
    W, D_, H = 50.0, 40.0, TS_H
    m = B(-W / 2, -D_ / 2, 0, W / 2, D_ / 2, H)
    m = D(m, C(0, 0, 4.0, H + 1, 6.0, 48))                                 # flame bucket
    m = D(m, ext_x([(-6.0, 4.0), (6.0, 4.0), (6.0, 10.0), (0.0, 13.0), (-6.0, 10.0)], 0.0, W))   # exhaust arch out +x
    m = D(m, ext_x([(-7.0, 0.0), (7.0, 0.0), (6.0, 4.0 + EPS), (-6.0, 4.0 + EPS)], 0.0, W))       # sloped exhaust floor
    ms = [m]
    for z in np.arange(1.6, H, 1.6):
        ms.append(B(-W / 2 - 0.15, -D_ / 2 - 0.15, z - 0.1, W / 2 + 0.15, -D_ / 2 + 0.2, z + 0.1))
    zf = H
    Fw, Fh = 18.0, 36.0
    for sx in (-1, 1):
        for sy in (-1, 1):
            ms.append(B(sx * Fw / 2 - 0.6, sy * Fw / 2 - 0.6, zf - EPS, sx * Fw / 2 + 0.6, sy * Fw / 2 + 0.6, zf + Fh))
            ms.append(Bc(sx * Fw / 2, sy * Fw / 2, zf - EPS, 2.2, 2.2, 0.5))
    for k, (a, b) in enumerate((((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1)))):
        p = np.array([a[0] * Fw / 2, a[1] * Fw / 2, 0])
        q = np.array([b[0] * Fw / 2, b[1] * Fw / 2, 0])
        for z0, z1 in ((zf + 0.5, zf + 12.0), (zf + 12.0, zf + 24.0), (zf + 24.0, zf + Fh)):
            ms.append(bar(p + (0, 0, z0), q + (0, 0, z1), 0.6))
            ms.append(bar(q + (0, 0, z0), p + (0, 0, z1), 0.6))
            ms.append(bar(p + (0, 0, z1), q + (0, 0, z1), 0.8))
    plate = D(B(-Fw / 2, -Fw / 2, zf + 10.8, Fw / 2, Fw / 2, zf + 12.0), C(0, 0, zf + 10, zf + 13, 3.4, 32))     # thrust mount
    ms.append(plate)
    ms.append(bolts_ring(0, 0, zf + 12.0, 4.4, 12, 0.26, 0.2))
    ms.append(grating(-Fw / 2, -Fw / 2, Fw / 2, Fw / 2, zf + 24.6, 0.6, 0.8, 0.35, 0.25))
    ms.append(grating(-Fw / 2, -Fw / 2, Fw / 2, Fw / 2, zf + Fh + 0.6, 0.6, 0.8, 0.35, 0.25))
    ms.append(tank_z(0, 0, zf + Fh + 0.6 - EPS, zf + Fh + 18.0, 6.0, 0.4, 64))
    for x in (-6.5, 6.5):
        ms.append(gas_cylinder(x, 6.5, zf + Fh + 0.6 - EPS, 1.3, 10.0, True))
    ms.append(C(-3.0, -3.0, zf + 12.0 - EPS, zf + Fh + 0.6, 0.7, 16))         # feed line down to the engine
    ms.append(handrail([(-Fw / 2 + 0.3, -Fw / 2 + 0.3, zf + Fh + 0.6), (Fw / 2 - 0.3, -Fw / 2 + 0.3, zf + Fh + 0.6),
                        (Fw / 2 - 0.3, Fw / 2 - 0.3, zf + Fh + 0.6)], ft(3.5), 3.5))
    ms.append(B(-W / 2 + 2.0, D_ / 2 - 10.0, zf - EPS, -W / 2 + 12.0, D_ / 2 - 2.0, zf + 7.0))     # instrument shed
    ms.append(M.hull_points([(x, y, z) for x in (-W / 2 + 1.5, -W / 2 + 12.5) for (y, z) in
                             ((D_ / 2 - 10.5, zf + 7.0), (D_ / 2 - 1.5, zf + 7.0), (D_ / 2 - 6.0, zf + 8.6))]))
    ms.append(door_x(D_ / 2 - 8.0, D_ / 2 - 5.0, zf, zf + 5.6, -W / 2 + 12.0, 1))
    ms.append(stairs(W / 2 - 6.0, -D_ / 2 - 12.0, 0, 12.0, H, 5.0, (0, 1), False).translate([0, 0, 0]))
    return U(ms)


@solid
def test_engine():
    """The engine under test, printed standing on its bell's mouth: the bell with its stiffening bands, the
    chamber and injector dome, the turbopump, the gas generator and its exhaust duct, the gimbal block on
    top that glues into the stand's thrust mount."""
    prof = [(0, 0), (4.2, 0), (4.2, 0.6), (3.9, 0.8)]
    for t in np.linspace(0, 1, 12):
        prof.append((3.9 - (3.9 - 1.3) * t ** 0.7, 0.8 + 9.0 * t))
    prof += [(1.3, 10.0), (1.6, 10.6), (1.6, 13.5), (1.2, 14.5), (0, 14.5)]
    ms = [rev(prof, 64)]
    for z in (2.6, 5.0, 7.2):
        r = 3.9 - (3.9 - 1.3) * ((z - 0.8) / 9.0) ** 0.7
        ms.append(rev([(r - 0.2, z - 0.3), (r + 0.18, z - 0.1), (r + 0.18, z + 0.2), (r - 0.2, z + 0.2)], 64))
    ms.append(C(1.7, 0, 10.0 - EPS, 14.0, 1.0, 24))                         # turbopump
    ms.append(C(1.7, 0, 8.6, 10.0, 0.4, 16, 1.0))
    ms.append(C(-1.7, 0.7, 10.5, 13.0, 0.6, 16))                             # gas generator and its duct to the bell
    ms.append(bar((-1.7, 0.7, 10.8), (-1.4, 1.4, 6.2), 0.6))
    ms.append(Bc(0, 0, 14.5 - EPS, 2.6, 2.6, 1.6))
    ms.append(C(0, 0, 16.0, 17.2, 3.3, 32))
    return U(ms)


def scene_teststand():
    s = {}
    put(s, test_stand(), "Light Gray", (TS_H, "Gray"), 0, 0, 0)
    e = test_engine()
    put(s, e, "Silver", None, 0, 0, TS_H + 12.0 - e.bounding_box()[5])
    return s


# ================================================================== 13. rocket park display
@solid
def display_rocket():
    """A vintage rocket raised on a rocket-park plinth: the stepped plinth with its plaque, the rocket on its
    four fins and launch rail shoes, roll-pattern bands, the access hatch and the long ogive nose. Plinth
    below the change, rocket above."""
    pl = 2.8
    ms = [B(-20.0, -20.0, 0, 20.0, 20.0, 1.4), B(-16.0, -16.0, 1.4 - EPS, 16.0, 16.0, pl)]
    ms.append(B(-6.0, -20.6, 0.2, 6.0, -20.0 + EPS, 1.2))               # plaque
    ms.append(B(-5.0, -20.8, 0.4, 5.0, -20.5, 1.0))
    R = 3.4
    zb = pl + 6.0
    Hb = 82.0
    ms.append(C(0, 0, zb, zb + Hb, R, 64))
    ms.append(ogive_z(0, 0, zb + Hb - EPS, 26.0, R, 0.4))
    ms.append(rev([(0, 0), (R * 0.75, 0), (R, 2.0), (0, 2.0)], 64).translate([0, 0, zb - 2.0 + EPS]))
    ms.append(C(0, 0, pl - EPS, zb - 1.9, 2.4, 32))                         # the display mount post
    for k in range(4):
        a = 2 * math.pi * k / 4 + math.pi / 4
        c, s_ = math.cos(a), math.sin(a)
        ms.append(M.hull_points([(r * c - t * s_, r * s_ + t * c, z) for (r, z, th) in
                                 ((R - 0.3, zb - 2.0, 1.0), (R - 0.3, zb + 22.0, 1.0), (R + 10.0, pl, 0.6), (R + 10.0, pl + 8.0, 0.6))
                                 for t in (-th / 2, th / 2)]))
        ms.append(Bc((R + 10.0) * c, (R + 10.0) * s_, pl - EPS, 1.6, 1.6, 0.6))
    for z in (zb + 30.0, zb + 52.0, zb + Hb - 1.0):
        ms.append(rev([(R - 0.1, z - 0.6), (R + 0.2, z - 0.3), (R + 0.2, z + 0.3), (R - 0.1, z + 0.3)], 64))
    ms.append(B(-1.2, -R - 0.15, zb + 40.0, 1.2, -R + 0.3, zb + 44.0))
    return U(ms)


# ================================================================== 14. tracking antenna
@solid
def tracking_antenna():
    """A range tracking antenna, parked looking straight up: the concrete pad, the pedestal and its azimuth
    housing with louvres and door, the elevation yoke, the dish on its hub with the backing ring and the
    quadripod carrying the feed horn. Pad below the change, white above."""
    pad = 1.2
    ms = [B(-16.0, -16.0, 0, 16.0, 16.0, pad)]
    ms.append(Bc(0, 0, pad - EPS, 17.0, 17.0, 3.4))                        # footing
    ms.append(Bc(0, 0, pad + 3.4 - EPS, 10.0, 10.0, 6.6))                  # pedestal
    ms.append(Bc(0, 0, pad + 10.0 - EPS, 13.0, 9.0, 6.0))
    ms.append(louvres_y(-5.0, -1.0, pad + 11.0, pad + 15.0, -4.5, -1))
    ms.append(door_y(1.0, 4.0, pad + 3.6, pad + 9.4, -5.0, -1))
    ms.append(C(0, 0, pad + 16.0 - EPS, pad + 17.0, 6.2, 48))
    for x in (-6.0, 6.0):
        ms.append(M.hull_points([(x + dx, y, z) for dx in (-0.8, 0.8) for (y, z) in
                                 ((-4.0, pad + 17.0 - EPS), (4.0, pad + 17.0 - EPS), (2.0, pad + 23.0), (-2.0, pad + 23.0))]))
        ms.append(hcyl_x(x - 1.1 if x < 0 else x - 0.5, x + 0.5 if x < 0 else x + 1.1, 0, pad + 22.0, 1.6, pad + 20.0))
    zd = pad + 23.0
    R, depth = 20.0, 6.0
    hub = R - depth + 0.7
    ms.append(C(0, 0, pad + 17.0 - EPS, zd + EPS, 5.0, 48))
    dsh = dish_up(R, depth, hub, 0.7, 128).translate([0, 0, zd])
    ms.append(dsh)
    ms.append(rev([(R - 0.4, zd + depth + 0.5), (R + 0.4, zd + depth + 0.5), (R + 0.4, zd + depth + 0.9), (R - 0.4, zd + depth + 0.9)], 128))
    f = R * R / (4 * depth)
    apex = np.array([0.0, 0.0, zd + 0.7 + f])
    for k in range(4):
        a = 2 * math.pi * k / 4 + math.pi / 4
        r = R * 0.55
        foot = np.array([r * math.cos(a), r * math.sin(a), zd + 0.7 + depth * (r / R) ** 2])
        ms.append(rod(foot, apex - (0, 0, 0.5), 0.35, 12))
    ms.append(C(0, 0, apex[2] - 1.5, apex[2] + 1.0, 0.9, 24, 1.4))
    return U(ms)


# ================================================================== 15. vertical integration work platform
WP_W, WP_LV = 40.0, 13.0


def _level(top):
    """One level of the work stand: a grated deck with the hole for the rocket, the rail round its outside
    and round the hole (gate gap at the hole's front), the toe boards, four columns up to the next level
    with pegs, and a caged ladder between levels on one corner."""
    W = WP_W
    t = 1.0
    deck = grating(-W / 2, -W / 2, W / 2, W / 2, t, t, 0.8, 0.35, 0.3)
    deck = D(deck, C(0, 0, -1, t + 1, 11.0, 64))
    ms = [deck, ring_z(0, 0, 0, t + 0.6, 11.5, 11.0, 64)]
    edge = [(-W / 2 + 0.3, -W / 2 + 0.3, t), (W / 2 - 0.3, -W / 2 + 0.3, t), (W / 2 - 0.3, W / 2 - 0.3, t), (-W / 2 + 0.3, W / 2 - 0.3, t),
            (-W / 2 + 0.3, -W / 2 + 0.3, t)]
    ms.append(handrail(edge, ft(3.5), 2.8 if top else 4.0))
    hole = [(12.0 * math.cos(a), 12.0 * math.sin(a), t) for a in np.linspace(-math.pi / 2 + 0.35, 3 * math.pi / 2 - 0.35, 16)]
    ms.append(handrail(hole, ft(3.5), 3.0, mid=False))
    ms += [B(-W / 2, -W / 2, t - EPS, W / 2, -W / 2 + 0.4, t + 0.6), B(-W / 2, W / 2 - 0.4, t - EPS, W / 2, W / 2, t + 0.6)]
    if not top:
        for sx in (-1, 1):
            for sy in (-1, 1):
                x, y = sx * (W / 2 - 1.5), sy * (W / 2 - 1.5)
                ms.append(Bc(x, y, t - EPS, 1.6, 1.6, WP_LV))
                ms.append(C(x, y, t + WP_LV - EPS, t + WP_LV + 1.0, 0.45, 12))
        ms.append(ladder(W / 2 - 6.0, -W / 2 + 2.5, t, t + WP_LV, 2.4, "x"))
    m = U(ms)
    for sx in (-1, 1):                                                 # sockets underneath for the pegs below
        for sy in (-1, 1):
            m = D(m, C(sx * (W / 2 - 1.5), sy * (W / 2 - 1.5), -1, 0.7, 0.55, 12))
    return m


@solid
def platform_level():
    return _level(False)


@solid
def platform_top():
    return _level(True)


@solid
def platform_base():
    """The stand's base frame on the ground: footings, a rail-bound base ring with its wheel boxes, and four
    columns up to the first level with pegs."""
    W = WP_W
    ms = [D(B(-W / 2, -W / 2, 0, W / 2, W / 2, 1.2), B(-W / 2 + 2.0, -W / 2 + 2.0, -1, W / 2 - 2.0, W / 2 - 2.0, 2))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (W / 2 - 1.5), sy * (W / 2 - 1.5)
            ms.append(Bc(x, y, 0, 3.2, 3.2, 2.2))
            ms.append(Bc(x, y, 2.2 - EPS, 1.6, 1.6, WP_LV - 1.2))
            ms.append(C(x, y, WP_LV + 1.0 - EPS, WP_LV + 2.0, 0.45, 12))
            ms.append(bar((x, y, 2.4), (x - sx * 8.0, y, 1.0), 0.8))
    ms.append(ladder(W / 2 - 6.0, -W / 2 + 0.6, 0.0, WP_LV + 1.0, 2.4, "x"))
    return U(ms)


def scene_workplatform():
    s = {}
    put(s, platform_base(), "Sunflower Yellow", None, 0, 0, 0)
    z = WP_LV + 1.0
    for i in range(2):
        put(s, platform_level(), "Gray", (1.0, "Sunflower Yellow"), 0, 0, z)
        z += WP_LV + 1.0
    put(s, platform_top(), "Gray", (1.0, "Sunflower Yellow"), 0, 0, z)
    s.setdefault("white", []).append(C(0, 0, 0, z + 18.0, 10.0, 64))
    return s


# ================================================================== 16. gas cylinder racks
def _rack(nx, ny):
    """A manifolded cylinder rack: a steel skid with forklift pockets, nx x ny cylinders standing in it,
    the frame posts and the restraint bands across their shoulders, the manifold across the valves with a
    pigtail to each, the outlet valve and the regulator. Skid below the change."""
    p = inch(11.0)
    r = inch(4.6)
    h = inch(51.0)
    L, W = nx * p + 1.6, ny * p + 1.6
    zb = 1.2
    ms = [B(0, 0, 0, L, W, zb)]
    m = D(U(ms), B(L * 0.2, -1, 0, L * 0.35, W + 1, 0.6), B(L * 0.65, -1, 0, L * 0.8, W + 1, 0.6))
    ms = [m]
    for i in range(nx):
        for j in range(ny):
            ms.append(gas_cylinder(0.8 + p * (i + 0.5), 0.8 + p * (j + 0.5), zb - EPS, r, h, False))
            ms.append(C(0.8 + p * (i + 0.5), 0.8 + p * (j + 0.5), zb + h - r * 0.2, zb + h + 0.6, 0.45, 12))
    for x in (0.0, L - 0.7):
        for y in (0.0, W - 0.7):
            ms.append(B(x, y, 0, x + 0.7, y + 0.7, zb + h + 1.2))
    for z in (zb + h * 0.35, zb + h * 0.8):
        for y in (0.0, W - 0.7):
            ms.append(B(0, y, z, L, y + 0.7, z + 0.6))
        for x in (0.0, L - 0.7):
            ms.append(B(x, 0, z, x + 0.7, W, z + 0.6))
    zm = zb + h + 1.2
    ms.append(B(0, W / 2 - 0.4, zm - 0.6, L, W / 2 + 0.4, zm))
    for i in range(nx):
        for j in range(ny):
            x, y = 0.8 + p * (i + 0.5), 0.8 + p * (j + 0.5)
            ms.append(bar((x, y, zb + h + 0.4), (x, W / 2, zm - 0.3), 0.45))
    ms.append(B(L - EPS, W / 2 - 0.6, 0, L + 1.2, W / 2 + 0.6, zm))
    ms.append(handwheel_z(L + 0.6, W / 2, zm, 0.7, 0.3))
    return U(ms)


@solid
def rack_6():
    return _rack(3, 2)


@solid
def rack_12():
    return _rack(4, 3)


@solid
def rack_tube_bank():
    """A short tube bank: four long horizontal gas tubes stacked two and two in end frames, valves and the
    manifold at one end. Skid below the change."""
    L, R = 34.0, 1.9
    zb = 1.2
    ms = [B(0, 0, 0, L + 4.0, 9.0, zb)]
    for x in (1.0, L - 1.0):
        ms.append(B(x, 0, zb - EPS, x + 2.0, 9.0, zb + 4 * R + 2.4))
    for j, z in enumerate((zb + R + 0.4, zb + 3 * R + 1.2)):
        for y in (2.4, 6.6):
            ms.append(tank_x(1.6, L + 0.4, y, z, R, 0.5, zb if j == 0 else z - 2 * R - 0.8))
    for y in (2.4, 6.6):
        for z in (zb + R + 0.4, zb + 3 * R + 1.2):
            ms.append(CX(L + 0.4 - EPS, L + 2.0, y, z, 0.45, 12))
    ms.append(B(L + 2.0 - EPS, 1.4, zb - EPS, L + 3.0, 7.6, zb + 4 * R + 1.2))
    ms.append(handwheel_z(L + 2.5, 4.5, zb + 4 * R + 1.2, 0.8, 0.3))
    return U(ms)


# ================================================================== 17. ground support carts
def _cart_chassis(L, W, h=1.4, wr=1.3):
    """A towed GSE cart chassis: a deck on four wheels on its sides, and the towbar folded to the plate."""
    ms = [B(0, 0, wr * 0.5, L, W, wr * 0.5 + h)]
    for x in (wr + 0.6, L - wr - 0.6):
        for y, o in ((0.0, -1), (W, 1)):
            ms.append(CY(min(y, y + o * 0.9), max(y, y + o * 0.9), x, wr, wr, 32))
            ms.append(CY(min(y, y + o * 1.1), max(y, y + o * 1.1), x, wr, wr * 0.4, 12))
    ms.append(B(1.0, 1.0, 0, L - 1.0, W - 1.0, wr * 0.5 + EPS))
    ms.append(bar((0.0, W / 2, wr * 0.5 + 0.6), (-5.0, W / 2, 0.25), 0.6))
    ms.append(C(-5.3, W / 2, 0, 0.5, 0.8, 20))
    return U(ms), wr * 0.5 + h


@solid
def hydraulic_cart():
    """A hydraulic power cart: the louvred cabinet with its access doors, the gauge panel, two hose reels on
    top with their hoses, the fill cap and the vent."""
    L, W = 16.0, 9.0
    ch, z = _cart_chassis(L, W)
    H = 8.0
    ms = [ch, B(0.4, 0.4, z - EPS, L - 0.4, W - 0.4, z + H)]
    ms.append(louvres_y(1.2, 7.0, z + 1.0, z + 6.5, 0.4, -1))
    ms.append(door_y(8.5, 14.5, z + 0.6, z + 7.0, 0.4, -1))
    ms.append(louvres_y(1.2, 7.0, z + 1.0, z + 6.5, W - 0.4, 1).translate([0, 0, 0]))
    ms.append(B(L - 0.4 - EPS, 2.0, z + 3.0, L + 0.1, W - 2.0, z + 6.5))
    for y in (3.5, 5.5):
        ms.append(CX(L + 0.1 - EPS, L + 0.4, y, z + 5.0, 0.5, 16))
    for x in (4.0, 11.0):
        ms.append(B(x - 2.6, W / 2 - 0.4, z + H - EPS, x + 2.6, W / 2 + 0.4, z + H + 1.0))
        ms.append(hcyl_y(1.6, W - 1.6, x, z + H + 2.8, 2.4, z + H))
        ms.append(hcyl_y(1.2, 1.7, x, z + H + 2.8, 2.9, z + H))
        ms.append(hcyl_y(W - 1.7, W - 1.2, x, z + H + 2.8, 2.9, z + H))
    ms.append(C(8.0, 2.0, z + H - EPS, z + H + 0.8, 0.6, 16))
    return U(ms)


@solid
def nitrogen_cart():
    """A nitrogen purge cart: two horizontal storage tubes in saddles on the cart, the regulator panel with
    its gauges and the purge hose on its hanger."""
    L, W = 18.0, 9.0
    ch, z = _cart_chassis(L, W)
    ms = [ch]
    R = 1.8
    for y in (2.3, 6.7):
        ms.append(tank_x(1.0, 13.0, y, z + R + 0.3, R, 0.6, z - EPS))
        for x in (3.0, 11.0):
            ms.append(B(x - 0.6, y - R - 0.3, z - EPS, x + 0.6, y + R + 0.3, z + R * 0.6))
    ms.append(B(14.0, 0.8, z - EPS, 17.2, W - 0.8, z + 7.0))
    for y in (2.5, 4.5, 6.5):
        ms.append(CX(17.2 - EPS, 17.6, y, z + 5.0, 0.55, 16))
    ms.append(B(17.2 - EPS, 3.6, z + 1.0, 17.8, 5.4, z + 3.4))
    return U(ms)


@solid
def cable_reel_cart():
    """An umbilical cable reel cart: the reel of heavy cable standing in its A-frames on the cart, the
    crank and the cable end with its connector hung on a hook."""
    L, W = 15.0, 10.0
    ch, z = _cart_chassis(L, W)
    ms = [ch]
    R, Rb = 5.0, 3.0
    zc = z + R + 0.6
    ms.append(hcyl_y(1.4, W - 1.4, L / 2, zc, Rb + 0.9, z - EPS))
    for y in (1.0, W - 1.4):
        ms.append(hcyl_y(y, y + 0.4, L / 2, zc, R, z - EPS))
    for y in (0.2, W - 0.9):
        ms.append(M.hull_points([(L / 2 + dx, y + dy, zz) for dy in (0, 0.7) for (dx, zz) in ((-4.0, z - EPS), (4.0, z - EPS), (0.0, zc + 0.6))]))
        ms.append(hcyl_y(y - 0.2, y + 0.9, L / 2, zc, 0.8, None))
    return U(ms)


# ================================================================== 18. hazmat drums and pallets
@solid
def spill_pallet():
    """A four-drum spill containment pallet with its grating, the drums standing on it. Yellow pallet below
    the change, blue drums above."""
    W = 2 * inch(24.0) + 1.0
    h = 2.4
    ms = [B(0, 0, 0, W, W, h)]
    ms.append(D(B(0, 0, 0, W, W, h + 0.6), B(0.6, 0.6, h, W - 0.6, W - 0.6, h + 1)))
    for x in (W * 0.3, W * 0.7):
        ms.append(B(x - 1.0, -0.2, 0.2, x + 1.0, 0.0 + EPS, h - 0.4))
    for i in range(2):
        for j in range(2):
            ms.append(drum(0.5 + inch(12.0) + i * (inch(24.0) + 0.0) + 0.1, 0.5 + inch(12.0) + j * inch(24.0) + 0.1, h - EPS))
    return U(ms)


@solid
def drum_pallet():
    """Four drums with their hazard placards on a wooden pallet, banded. Wood below the change, red drums."""
    P = pallet(inch(48.0), inch(48.0))
    h = inch(5.5)
    ms = [P]
    for i in range(2):
        for j in range(2):
            x, y = inch(12.0) + i * inch(24.0), inch(12.0) + j * inch(24.0)
            ms.append(drum(x, y, h - EPS))
            ang = math.atan2(y - inch(24), x - inch(24))          # placard holder on the outward side
            ms.append(Bc(x + inch(11.25) * math.cos(ang), y + inch(11.25) * math.sin(ang), h + 3.8, 1.0, 1.0, 1.2))
    for z in (h + 2.0, h + 7.0):
        ms.append(D(B(0.0, 0.0, z, inch(48), inch(48), z + 0.4), B(0.4, 0.4, z - 1, inch(48) - 0.4, inch(48) - 0.4, z + 1)))
    return U(ms)


@solid
def overpack_pallet():
    """Three salvage overpack drums with their bolted lids on a wooden pallet. Wood below the change, yellow
    drums above."""
    P = pallet(inch(60.0), inch(40.0))
    h = inch(5.5)
    ms = [P]
    r = inch(13.5)
    for x, y in ((r + 0.2, r + 0.2), (inch(60) - r - 0.2, r + 0.2), (inch(30), inch(40) - r + 1.6)):
        ms.append(C(x, y, h - EPS, h + inch(38.0), r, 40))
        for f in (0.3, 0.65):
            ms.append(C(x, y, h + inch(38.0) * f - 0.2, h + inch(38.0) * f + 0.2, r + 0.15, 40))
        ms.append(C(x, y, h + inch(38.0) - EPS, h + inch(38.0) + 0.6, r + 0.25, 40))
        ms.append(bolts_ring(x, y, h + inch(38.0) + 0.6, r - 0.4, 8, 0.26, 0.2))
    return U(ms)


@solid
def hazmat_locker():
    """A prefabricated hazmat storage locker: the steel building on its sump base, double doors, louvred
    vents, the placard holders, the grounding lug and the sloped roof with its drip edge. White."""
    L, W, H = 22.0, 12.0, 12.0
    ms = [B(0, 0, 0, L, W, 1.0), B(0.4, 0.4, 1.0 - EPS, L - 0.4, W - 0.4, H)]
    ms.append(M.hull_points([(x, y, z) for x in (-0.2, L + 0.2) for (y, z) in ((0.0, H), (W, H), (W, H + 0.3), (0.0, H + 1.6), (-0.4, H + 1.4))]))
    ms.append(door_y(4.0, 10.8, 1.0, 9.6, 0.4, -1))
    ms.append(door_y(11.2, 18.0, 1.0, 9.6, 0.4, -1))
    ms.append(louvres_x(3.0, 9.0, 6.0, 10.0, 0.4, -1))
    ms.append(louvres_x(3.0, 9.0, 6.0, 10.0, L - 0.4, 1))
    for x in (2.0, 20.0):
        ms.append(placard_y(x, 0.4, 7.0, 1.6, -1))
    ms.append(B(L - 0.4 - EPS, 1.0, 1.4, L + 0.2, 2.0, 2.4))
    return U(ms)


# ================================================================== 19. nose cones and instrument sections
@solid
def nose_cone_stand():
    """A nose cone standing on its yellow handling stand: the ogive with its tip fitting, the base ring
    with its bolt heads and the access door. Yellow below the change, white above."""
    R, L = 6.2, 24.0
    zb = 1.6
    ms = [yellow_stand(R + 1.4, zb, None, 4), ring_z(0, 0, zb - EPS, zb + 1.2, R + 0.3, R - 1.0)]
    ms.append(ogive_z(0, 0, zb - EPS, L, R, 0.5))
    ms.append(C(0, 0, zb + L - 0.8, zb + L + 0.9, 0.5, 16))
    ms.append(bolts_ring(0, 0, zb + 1.2, R + 0.05, 16, 0.22, 0.2).translate([0, 0, 0]))
    ms.append(B(-1.2, -R - 0.15, zb + 2.5, 1.2, -R + 0.6, zb + 5.5))
    return U(ms)


@solid
def instrument_section():
    """An instrument section standing on its stand: the barrel with its antenna windows, umbilical connector
    panel and access doors, the bolt rings at both ends. Yellow stand, silver barrel."""
    R, H = 6.2, 12.0
    zb = 1.6
    ms = [yellow_stand(R + 1.4, zb, None, 4), C(0, 0, zb - EPS, zb + H, R, 72)]
    for z in (zb, zb + H - 1.0):
        ms.append(ring_z(0, 0, z, z + 1.0, R + 0.3, R - 0.8))
    ms.append(bolts_ring(0, 0, zb + H, R - 0.4, 16, 0.22, 0.2))
    for ang in (0, 120, 240):
        a = math.radians(ang)
        ms.append(Bc((R + 0.05) * math.cos(a), (R + 0.05) * math.sin(a), zb + 3.0, 1.6, 1.6, 2.8).rotate([0, 0, 0]))
    ms.append(Bc(R * math.cos(math.radians(60)), R * math.sin(math.radians(60)), zb + 6.0, 1.8, 1.8, 4.0))
    return U(ms)


def scene_nosecones():
    s, zd, L = car(40.0)
    for x, y in ((18.0, -8.0), (18.0, 8.0), (44.0, 0.0)):
        put(s, nose_cone_stand(), "Sunflower Yellow", (1.6, "White"), x, y, zd)
    for x, y in ((74.0, -7.5), (74.0, 7.5)):
        put(s, instrument_section(), "Sunflower Yellow", (1.6, "Silver"), x, y, zd)
    put(s, crate(24.0, 14.0, 9.0), "Caramel", None, 114.0, 0, zd, rz=90)
    return s


# ================================================================== 20. launch pad details
def _post_box(w, d, h, post_h, foot=6.6):
    """A box on a post on a concrete footing and pier: the box's underside chamfered at 45 degrees into the post."""
    ms = [Bc(0, 0, 0, foot, foot, 1.4), Bc(0, 0, 1.4 - EPS, 2.6, 2.6, 3.0 + 2 * EPS), Bc(0, 0, 4.4 - EPS, 0.8, 0.8, post_h)]
    z = 4.4 + post_h
    bw = max(w, d) / 2
    ms.append(M.hull_points([(x, y, z0) for x, y in ((-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)) for z0 in (z - bw - 0.2,)] +
                            [(x, y, z) for x in (-w / 2, w / 2) for y in (-d / 2, d / 2)]))
    ms.append(Bc(0, 0, z - EPS, w, d, h))
    return U(ms), z


@solid
def pad_camera():
    """A launch-pad camera housing on its post and footing: the blast box with its window hood, sun shade
    and cable gland."""
    m, z = _post_box(3.0, 4.0, 2.6, 5.0)
    ms = [m, B(-1.2, -2.0 - 0.6, z + 0.5, 1.2, -2.0 + EPS, z + 2.2)]
    ms.append(M.hull_points([(x, y, zz) for x in (-1.9, 1.9) for (y, zz) in ((-2.6, z + 2.6 - EPS), (2.2, z + 2.6 - EPS), (2.2, z + 3.0), (-2.6, z + 3.0))]))
    ms.append(C(0, 2.0 - EPS, z + 0.3, z + 0.8, 0.4, 12).translate([0, 0, 0]))
    return U(ms)


@solid
def pad_siren():
    """A warning siren and rotating beacon on a post: the junction box, the twin horn siren, the beacon dome."""
    m, z = _post_box(2.4, 2.4, 1.6, 8.0)
    ms = [m, C(0, 0, z + 1.6 - EPS, z + 2.6, 1.0, 24)]
    for a in (0, 180):                                       # twin horns, flaring up and out at 45 degrees
        c = math.cos(math.radians(a))
        ms.append(M.hull_points([(0.3 * c, dy, z + 2.0 + dz) for dy in (-0.35, 0.35) for dz in (0.0, 0.6)] +
                                [(1.7 * c, dy, z + 3.4 + dz) for dy in (-0.6, 0.6) for dz in (0.0, 1.0)]))
    ms.append(C(0, 0, z + 2.6 - EPS, z + 3.6, 0.6, 20))
    ms.append(ball(0, 0, z + 3.6, 0.6, z + 3.6))
    return U(ms)


@solid
def pad_junction():
    """A weatherproof cable junction box on two legs, its conduits down into the ground pad."""
    ms = [B(-4.6, -2.3, 0, 4.6, 2.3, 0.8)]
    for x in (-2.2, 2.2):
        ms.append(Bc(x, 0, 0.8 - EPS, 1.2, 2.4, 3.0))
    ms.append(M.hull_points([(x, y, z) for x in (-2.8, 2.8) for (y, z) in ((-1.2, 3.0), (1.2, 3.0))] +
                            [(x, y, 3.8) for x in (-3.2, 3.2) for y in (-1.2, 1.2)]))
    ms.append(B(-3.2, -1.2, 3.8 - EPS, 3.2, 1.2, 8.0))
    ms.append(B(-3.0, -1.35, 4.0, 3.0, -1.2 + EPS, 7.8))
    for x in (-1.2, 0.0, 1.2):
        ms.append(C(x, 0.4, 0.8 - EPS, 3.9, 0.3, 10))
    return U(ms)


@solid
def pad_deluge_valve():
    """A deluge valve station: the riser from its footing, the butterfly valve with its gear operator and
    handwheel, the spool to the header stub."""
    ms = [Bc(0, 0.8, 0, 6.6, 7.0, 1.2), C(0, 0, 1.2 - EPS, 9.0, 0.9, 24)]
    for z in (3.0, 6.0):
        ms.append(C(0, 0, z, z + 0.5, 1.5, 24))
    ms.append(B(-0.8, 0.8, 3.5, 0.8, 2.4, 5.5))
    ms.append(M.hull_points([(x, y, z) for x in (-0.8, 0.8) for (y, z) in ((0.8, 3.5), (2.4, 3.5), (0.8, 2.2))]))
    ms.append(CY(2.4 - EPS, 3.1, 0, 4.5, 0.25, 10))
    ms.append(hcyl_y(3.0, 3.3, 0, 4.5, 1.1, 1.2))
    ms.append(C(0, 0, 9.0 - EPS, 9.6, 1.3, 24))
    return U(ms)


# ================================================================== registry
_SHIP = dict(ship=5.5, pack=1.25)

SCENES = {}


def _x(ebay, car_, era, colors, **k):
    d = dict(ebay=ebay, car=car_, era=era, colors=colors)
    d.update(_SHIP)
    d.update(k)
    return d


ENTRIES = [
    entry("sounding", "L", "Sounding Rocket Pair Load", 1,
          "Two two-stage sounding rockets for a 50 ft flatcar, each on two yellow handling dollies: the booster with "
          "four swept fins and the nozzle in its skirt, the interstage cone, the sustainer with its own fins, the "
          "payload section with its access doors, the joint bands, launch lugs and ogive nose. Each rocket prints in "
          "two halves split along its length, the fins leaning up as they print, so the body is perfectly round.",
          [_p("Rocket-half-A", sounding_half_a, "White", 2, None, "prints on its joint face"),
           _p("Rocket-half-B", sounding_half_b, "White", 2, None, "prints on its joint face"),
           _p("Handling-dolly", rocket_dolly, "Sunflower Yellow", 4)],
          "21.99", "HO Scale Sounding Rocket Pair | Two-Stage Research Rockets on Handling Dollies | Flatcar Load | 1:87",
          ["sounding rocket", "research rocket", "rocket model", "space race", "missile range", "aerospace",
           "launch site", "cold war", "ho scale load"],
          _x("HO Scale Sounding Rocket Pair on Handling Dollies Flatcar Load 1:87 Two Stage",
             "a 50 ft flatcar (both rockets side by side)", "Transition / Modern (1950s-present)", "White, Yellow"),
          scene=scene_sounding, base_note="The rocket halves print on their joint faces, the dollies on their wheels.",
          assembly=["Glue each rocket's two halves together on their joint faces; the fins line up in an X.",
                    "Glue two dollies to the deck per rocket, under the booster and the sustainer, and lay the rocket on their pads."]),
    entry("research", "L", "Research Rocket and Erector Cradle Load", 1,
          "A 44 ft liquid-fuel research rocket of the early space age riding in its erector's strongback, for a 50 ft "
          "flatcar: the rocket's ogive nose, tank section with weld bands, ports and access doors, the boat tail, four "
          "big fins with their tip fairings, and the nozzle; the gray strongback with Pratt-truss sides, three padded "
          "saddles, the pivot trunnions and the lift-cylinder lugs. The rocket prints in halves.",
          [_p("Research-rocket-half-A", research_half_a, "White", 1, None, "prints on its joint face"),
           _p("Research-rocket-half-B", research_half_b, "White", 1, None, "prints on its joint face"),
           _p("Erector-strongback", erector_cradle, "Gray", 1)],
          "24.99", "HO Scale Vintage Research Rocket on Erector Cradle | 1950s Space Race Flatcar Load | 1:87",
          ["vintage rocket", "research rocket", "space race", "1950s rocket", "missile range", "erector cradle",
           "rocket model", "cold war", "ho scale load"],
          _x("HO Scale Vintage Research Rocket on Erector Cradle Flatcar Load 1:87 Space Race",
             "a 50 ft flatcar", "Transition (1945-1970)", "White, Gray"),
          scene=scene_research, base_note="The rocket's halves print on their joint faces; the strongback on its deck.",
          assembly=["Glue the rocket's halves together.", "Lay it in the strongback's saddles, nose forward, fins clear of the aft end."]),
    entry("boosters", "L", "Strap-On Booster Pair Load", 1,
          "Two 36 ft strap-on solid boosters for a 50 ft flatcar, side by side in yellow shipping saddles: the flared "
          "aft skirt over the nozzle with its access panels, five case segments and their joint bands, the systems "
          "tunnel down one side, the forward and aft attach fittings and the ogive nose. Each booster prints in halves.",
          [_p("Booster-half-A", booster_half_a, "White", 2, None, "prints on its joint face"),
           _p("Booster-half-B", booster_half_b, "White", 2, None, "prints on its joint face"),
           _p("Booster-saddle", booster_saddle, "Sunflower Yellow", 4)],
          "22.99", "HO Scale Strap-On Solid Rocket Boosters 2 pc | Shipping Saddles | Flatcar Load | Printed | 1:87",
          ["rocket booster", "solid booster", "strap on booster", "launch vehicle", "aerospace", "space load",
           "rocket model", "launch site", "ho scale load"],
          _x("HO Scale Strap-On Solid Rocket Booster Pair Flatcar Load in Saddles 1:87",
             "a 50 ft flatcar (two boosters side by side)", "Modern (1980s-present)", "White, Yellow"),
          scene=scene_boosters, base_note="The booster halves print on their joint faces.",
          assembly=["Glue each booster's halves together.", "Glue two saddles per booster across the deck and set the boosters in them, attach fittings inboard."]),
    entry("fincan", "L", "Fin Can and Fin Crate Load", 2,
          "A rocket's finned aft section standing on its yellow handling ring, with its stringers, aft ring and bolt "
          "heads, the actuator fairings and four fins; and an open crate of four spare fins on edge in their slotted "
          "cradles. For a 40 ft flatcar.",
          [_p("Fin-can", fin_can, "Sunflower Yellow", 1, (1.6, "White")),
           _p("Fin-crate", fin_crate, "Caramel", 1, (3.2, "White"))],
          "17.99", "HO Scale Rocket Fin Can and Fin Crate | Aft Section on Stand | Flatcar Load | Printed | 1:87",
          ["rocket fins", "fin can", "rocket parts", "aerospace", "space load", "launch site", "rocket model",
           "missile range", "ho scale load"],
          _x("HO Scale Rocket Fin Can and Fin Crate Flatcar Load 1:87 Printed in Color",
             "a 40 ft flatcar", "Transition / Modern (1950s-present)", "White, Yellow, Tan"), scene=scene_fincan),
    entry("adapters", "L", "Payload Adapter Load", 2,
          "Three conical payload adapters and a stack of separation rings, each on its yellow handling fixture, for a "
          "40 ft flatcar: the ribbed cone shells, bolted foot flanges with every bolt head, the clamp bands with their "
          "tensioning blocks, the rings' bolt circles and spring bosses, and a crate.",
          [_p("Adapter-large", adapter_large, "Sunflower Yellow", 1, (1.6, "Silver")),
           _p("Adapter-small", adapter_small, "Sunflower Yellow", 2, (1.6, "Silver")),
           _p("Separation-rings", sep_ring_stack, "Sunflower Yellow", 1, (1.2, "Silver")),
           _p("Crate", lambda: crate(18.0, 12.0, 7.0), "Caramel", 1)],
          "18.99", "HO Scale Payload Adapter Cones and Separation Rings | Rocket Parts Flatcar Load | 1:87",
          ["payload adapter", "rocket parts", "satellite", "aerospace", "space load", "launch vehicle",
           "rocket model", "launch site", "ho scale load"],
          _x("HO Scale Rocket Payload Adapters and Separation Rings Flatcar Load 1:87",
             "a 40 ft flatcar", "Modern (1980s-present)", "Silver, Yellow, Tan"), scene=scene_adapters),
    entry("thrustframe", "L", "Engine Thrust Structure Load", 2,
          "Two engine thrust structures, each standing on its yellow fixture, for a 40 ft flatcar: the centre post with "
          "the gimbal block and engine pad, sixteen struts in V pairs to the outer thrust ring with its 32 bolt heads, "
          "and the actuator brackets. The strut lattice is what makes it.",
          [_p("Thrust-structure", thrust_structure, "Sunflower Yellow", 2, (1.6, "Gray"))],
          "17.99", "HO Scale Rocket Engine Thrust Structure 2 pc | Strut Lattice on Fixtures | Flatcar Load | 1:87",
          ["thrust structure", "rocket engine", "rocket parts", "aerospace", "space load", "launch vehicle",
           "rocket model", "launch site", "ho scale load"],
          _x("HO Scale Rocket Engine Thrust Structure 2 pc on Fixtures Flatcar Load 1:87",
             "a 40 ft flatcar", "Modern (1960s-present)", "Gray, Yellow"), scene=scene_thrust),
    entry("trussinter", "L", "Truss Interstage Load", 1,
          "Two tubular truss interstages standing on yellow fixtures, and a crate, for a 50 ft flatcar: lower and upper "
          "rings joined by 24 struts in a zig-zag, the separation fittings with their bolts on the upper ring, and the "
          "retro-motor brackets round the lower one.",
          [_p("Truss-interstage", truss_interstage, "Sunflower Yellow", 2, (1.6, "Silver")),
           _p("Crate", lambda: crate(22.0, 14.0, 8.0), "Caramel", 1)],
          "19.99", "HO Scale Rocket Truss Interstage 2 pc | Strut Ring Section on Fixtures | Flatcar Load | 1:87",
          ["interstage", "rocket truss", "rocket parts", "aerospace", "space load", "launch vehicle",
           "rocket model", "space race", "ho scale load"],
          _x("HO Scale Rocket Truss Interstage 2 pc on Fixtures Flatcar Load 1:87 Printed",
             "a 50 ft flatcar", "Transition / Modern (1960s-present)", "Silver, Yellow, Tan"), scene=scene_trussinter),
    entry("cryotank", "S", "Cryogenic Tank and Vaporizers", 1,
          "A launch site's liquid oxygen storage: a 28 ft vertical vacuum-jacketed tank on its concrete pad with the "
          "containment curb, jacket stiffening rings, access door, relief valves and vent stack, the ladder and top rail, "
          "instrument panel, fill and drain piping with its valve; and two banks of finned ambient vaporizers with their "
          "headers. Also right for any industrial gas plant or hospital.",
          [_p("Cryo-tank", cryo_tank, "Light Gray", 1, (1.2, "White")),
           _p("Vaporizer-bank", vaporizer_bank, "Silver", 2)],
          "21.99", "HO Scale Cryogenic Oxygen Tank with Vaporizers | Launch Site or Industrial Gas Plant | 1:87",
          ["cryogenic tank", "oxygen tank", "industrial gas", "launch site", "vaporizer", "industrial scene",
           "rocket launch", "plant scenery", "ho scenery"],
          _x("HO Scale Cryogenic Oxygen Storage Tank and Vaporizers Industrial Scenery 1:87",
             "scenery (stands on a 26 mm square pad)", "Transition / Modern (1950s-present)", "White, Gray, Silver"),
          scene=scene_cryotank),
    entry("launchmount", "S", "Launch Mount", 1,
          "A launch mount for a rocket scene: the concrete pedestal with its flame opening and the flame trench arches "
          "under it both ways, the form-tie lines and a stair; on the deck four hold-down posts with their clamp arms, two "
          "tail service masts with umbilical plates and cable trays, the deluge ring with its spray nozzles and riser, "
          "and the edge rail. Concrete and steel in their colours.",
          [_p("Launch-mount", launch_mount, "Light Gray", 1, (LM_H, "Gray"))],
          "24.99", "HO Scale Rocket Launch Mount | Launch Pad Pedestal with Hold-Downs and Service Masts | 1:87",
          ["launch pad", "launch mount", "rocket launch", "space center", "missile range", "aerospace",
           "space race", "launch site", "ho scenery"],
          _x("HO Scale Rocket Launch Pad Mount with Hold-Downs Service Masts Scenery 1:87",
             "scenery (56 mm square)", "Transition / Modern (1950s-present)", "Concrete Gray, Steel Gray"),
          scene=scene_launchmount),
    entry("blockhouse", "S", "Launch Blockhouse", 1,
          "A launch-control blockhouse: a thick concrete dome on its ring wall with the form-board lines, the entry "
          "tunnel with its blast door, three periscope housings and two vent stacks on the dome, the antenna mast base "
          "and the covered cable duct running off toward the pad. One piece, about 70 mm across.",
          [_p("Blockhouse", blockhouse, "Light Gray", 1)],
          "22.99", "HO Scale Rocket Launch Blockhouse | Concrete Dome Bunker with Blast Door and Periscopes | 1:87",
          ["blockhouse", "bunker", "launch control", "rocket launch", "space race", "missile range", "cold war",
           "launch site", "ho scenery"],
          _x("HO Scale Rocket Launch Blockhouse Concrete Dome Bunker Blast Door Scenery 1:87",
             "scenery (about 70 mm across)", "Transition (1950s-1970s)", "Concrete Gray")),
    entry("umbmast", "S", "Umbilical Mast", 1,
          "An umbilical mast on its concrete plinth: a lattice mast about 80 ft tall with three grated platform levels "
          "and a top rail, two swing arms folded down along it with their umbilical plates and hinge pedestals, the cable "
          "and line bundle up one face, the lightning finial, and the plinth's stair. Stands on its plinth.",
          [_p("Umbilical-mast", umbilical_mast, "Light Gray", 1, (UM_PED, "Gray"))],
          "21.99", "HO Scale Rocket Umbilical Mast Tower | Lattice Mast with Swing Arms on Plinth | Launch Pad | 1:87",
          ["umbilical tower", "launch tower", "rocket launch", "launch pad", "space center", "lattice tower",
           "aerospace", "launch site", "ho scenery"],
          _x("HO Scale Rocket Umbilical Mast Lattice Launch Tower with Swing Arms Scenery 1:87",
             "scenery (36 mm square plinth, 90 mm tall)", "Modern (1960s-present)", "Steel Gray, Concrete Gray"),
          base_note="The mast prints standing on its plinth: give it a brim and print it on its own or at the back of the plate."),
    entry("teststand", "S", "Rocket Engine Test Stand", 1,
          "A vertical rocket-engine test stand: the concrete base with the flame bucket and its exhaust arch, the steel "
          "test frame with braced bays, two grated levels and the thrust mount, the run tank with its pressurant bottles "
          "and feed line on top, the instrument shed and a stair; and the engine under test (bell, bands, chamber, "
          "turbopump, gas generator duct), which glues up into the thrust mount.",
          [_p("Test-stand", test_stand, "Light Gray", 1, (TS_H, "Gray")),
           _p("Test-engine", test_engine, "Silver", 1, None, "prints standing on its bell's mouth")],
          "26.99", "HO Scale Rocket Engine Test Stand | Concrete Base, Steel Frame, Run Tank, Engine | 1:87",
          ["test stand", "rocket engine", "engine test", "rocket launch", "space race", "aerospace", "missile range",
           "industrial scene", "ho scenery"],
          _x("HO Scale Rocket Engine Test Stand Concrete Base Steel Frame Run Tank 1:87",
             "scenery (50 x 52 mm)", "Transition / Modern (1950s-present)", "Concrete Gray, Steel Gray, Silver"),
          scene=scene_teststand, assembly=["Glue the engine up into the thrust mount from below, its gimbal block in the plate's opening."]),
    entry("displayrocket", "S", "Rocket Park Display", 1,
          "A vintage rocket raised on a rocket-park plinth, for a town square, a museum or a missile range: the stepped "
          "plinth with its plaque, the rocket standing on four fins and their rail shoes, the roll-pattern bands, an "
          "access hatch and the long ogive nose. About 120 mm tall.",
          [_p("Display-rocket", display_rocket, "Light Gray", 1, (2.8, "White"), "prints standing; brim recommended")],
          "18.99", "HO Scale Rocket Park Display | Vintage Rocket on Plinth | Town Square Museum Space Race | 1:87",
          ["rocket display", "vintage rocket", "space race", "town square", "museum", "rocket park", "monument",
           "cold war", "ho scenery"],
          _x("HO Scale Vintage Rocket Park Display on Plinth Town Square Museum Scenery 1:87",
             "scenery (40 mm square plinth)", "Transition / Modern (1960s-present)", "White, Concrete Gray"),
          base_note="The rocket prints standing on its plinth: use a brim and print it on its own plate."),
    entry("tracking", "S", "Range Tracking Antenna", 1,
          "A range tracking antenna parked looking straight up: the concrete pad, the pedestal and azimuth housing with "
          "its louvres and door, the elevation yoke and bearings, a 40 ft dish on its hub with the backing ring, and the "
          "quadripod carrying the feed horn. For a missile range, a space center or a hilltop.",
          [_p("Tracking-antenna", tracking_antenna, "Light Gray", 1, (1.2, "White"))],
          "21.99", "HO Scale Tracking Antenna Radar Dish | Missile Range Space Center Satellite Dish | 1:87",
          ["tracking antenna", "radar dish", "satellite dish", "missile range", "space center", "radar station",
           "aerospace", "cold war", "ho scenery"],
          _x("HO Scale Range Tracking Antenna Radar Dish Missile Range Space Center 1:87",
             "scenery (32 mm pad, 40 mm dish)", "Transition / Modern (1950s-present)", "White, Concrete Gray")),
    entry("workstand", "S", "Rocket Work Platform", 1,
          "A vertical integration work stand that stacks round a rocket 70 mm across: the yellow base frame on its "
          "footings, two grated work levels and a top level, each with its edge rail, the rail round the rocket's "
          "opening, toe boards and a ladder; the levels stack on pegs.",
          [_p("Platform-base", platform_base, "Sunflower Yellow", 1),
           _p("Platform-level", platform_level, "Gray", 2, (1.0, "Sunflower Yellow")),
           _p("Platform-top", platform_top, "Gray", 1, (1.0, "Sunflower Yellow"))],
          "23.99", "HO Scale Rocket Work Platform | Stacking Grated Work Stand with Rails and Ladders | 1:87",
          ["work platform", "rocket stand", "assembly stand", "space center", "launch site", "scaffold", "aerospace",
           "industrial scene", "ho scenery"],
          _x("HO Scale Rocket Vertical Work Platform Stacking Grated Levels Rails Ladders 1:87",
             "scenery (40 mm square, 4 levels)", "Modern (1960s-present)", "Gray, Yellow"),
          scene=scene_workplatform, assembly=["Stack the levels on the pegs: base, two levels, the top.",
                                              "The opening takes a round body up to 22 mm across."]),
    entry("gasracks", "D", "Gas Cylinder Racks", 2,
          "Three high-pressure gas racks for a launch site, a lab or any plant: a six-cylinder and a twelve-cylinder "
          "manifolded rack with their frame posts, restraint bands, manifold, pigtails, outlet valve and regulator, on "
          "skids with fork pockets; and a short tube bank of four long tubes in end frames with its valve.",
          [_p("Rack-6", rack_6, "Iron Gray Metallic", 1, (1.2, "Mistletoe Green")),
           _p("Rack-12", rack_12, "Iron Gray Metallic", 1, (1.2, "Mistletoe Green")),
           _p("Tube-bank", rack_tube_bank, "Iron Gray Metallic", 1, (1.2, "Silver"))],
          "14.99", "HO Scale Gas Cylinder Racks 3 pc | Manifolded Cylinder Packs and Tube Bank | Detail Parts | 1:87",
          ["gas cylinders", "cylinder rack", "industrial detail", "launch site", "welding shop", "plant details",
           "ho details", "factory scene", "loading dock"],
          _x("HO Scale Gas Cylinder Racks 3 pc Manifolded Packs Tube Bank Detail Parts 1:87",
             "detail parts", "Any (1940s-present)", "Green, Gray, Silver")),
    entry("gsecarts", "D", "Ground Support Carts", 2,
          "Three towed ground support carts: a hydraulic power cart with louvred cabinet, doors, gauge panel and two hose "
          "reels; a nitrogen purge cart with two storage tubes in saddles and its regulator panel; and an umbilical cable "
          "reel cart with the reel in its A-frames. Each on four wheels with its towbar down. For a launch site or an airfield.",
          [_p("Hydraulic-cart", hydraulic_cart, "White", 1),
           _p("Nitrogen-cart", nitrogen_cart, "Sunflower Yellow", 1),
           _p("Cable-reel-cart", cable_reel_cart, "Sunflower Yellow", 1)],
          "13.99", "HO Scale Ground Support Carts 3 pc | Hydraulic, Nitrogen, Cable Reel | Launch Site Airfield | 1:87",
          ["ground support", "gse carts", "launch site", "airfield", "airport details", "aerospace", "ho details",
           "space center", "flight line"],
          _x("HO Scale Ground Support Carts 3 pc Hydraulic Nitrogen Cable Reel Airfield 1:87",
             "detail parts", "Modern (1960s-present)", "White, Yellow")),
    entry("hazmat", "D", "Hazmat Drums and Locker", 2,
          "Propellant and chemical storage details: a yellow four-drum spill pallet with blue drums, four red drums with "
          "placard holders banded to a pallet, three yellow overpack drums with bolted lids on a pallet, and a hazmat "
          "storage locker with its sump base, double doors, louvres and placards.",
          [_p("Spill-pallet", spill_pallet, "Sunflower Yellow", 1, (2.4, "Cobalt Blue")),
           _p("Drum-pallet", drum_pallet, "Caramel", 1, (inch(5.5), "Red")),
           _p("Overpack-pallet", overpack_pallet, "Caramel", 1, (inch(5.5), "Sunflower Yellow")),
           _p("Hazmat-locker", hazmat_locker, "White", 1)],
          "13.99", "HO Scale Hazmat Drums and Storage Locker | Spill Pallet, Overpack Drums | Detail Parts | 1:87",
          ["hazmat", "oil drums", "chemical drums", "spill pallet", "industrial detail", "loading dock", "ho details",
           "factory scene", "launch site"],
          _x("HO Scale Hazmat Drums Spill Pallet Overpack Drums Storage Locker Detail 1:87",
             "detail parts", "Modern (1980s-present)", "Yellow, Blue, Red, White, Tan")),
    entry("nosecones", "L", "Nose Cone and Instrument Section Load", 2,
          "Three ogive nose cones and two instrument sections, each standing on a yellow handling stand, and a crate, "
          "for a 40 ft flatcar: the cones' base rings, bolt heads, tip fittings and access doors; the sections' bolt "
          "rings, antenna windows and connector panel.",
          [_p("Nose-cone", nose_cone_stand, "Sunflower Yellow", 3, (1.6, "White")),
           _p("Instrument-section", instrument_section, "Sunflower Yellow", 2, (1.6, "Silver")),
           _p("Crate", lambda: crate(24.0, 14.0, 9.0), "Caramel", 1)],
          "18.99", "HO Scale Rocket Nose Cones and Instrument Sections 5 pc on Stands | Flatcar Load | 1:87",
          ["nose cone", "rocket parts", "aerospace", "space load", "space race", "missile range", "rocket model",
           "launch site", "ho scale load"],
          _x("HO Scale Rocket Nose Cones and Instrument Sections on Stands Flatcar Load 1:87",
             "a 40 ft flatcar", "Transition / Modern (1950s-present)", "White, Silver, Yellow"), scene=scene_nosecones),
    entry("padparts", "D", "Launch Pad Details", 2,
          "The small things round a launch pad: four camera housings with window hoods and sun shades, two warning "
          "sirens with beacons, two cable junction boxes on legs, and two deluge valve stations with gear operator and "
          "handwheel, each on its own footing so it stands anywhere.",
          [_p("Pad-camera", pad_camera, "Light Gray", 4, (1.4, "White")),
           _p("Pad-siren", pad_siren, "Light Gray", 2, (1.4, "Sunflower Yellow")),
           _p("Junction-box", pad_junction, "Light Gray", 2, (0.8, "Gray")),
           _p("Deluge-valve", pad_deluge_valve, "Light Gray", 2, (1.2, "Red"))],
          "12.99", "HO Scale Launch Pad Details 10 pc | Cameras, Sirens, Junction Boxes, Deluge Valves | 1:87",
          ["launch pad", "rocket launch", "space center", "ho details", "industrial detail", "aerospace",
           "missile range", "plant details", "launch site"],
          _x("HO Scale Launch Pad Details 10 pc Cameras Sirens Junction Boxes Valves 1:87",
             "detail parts", "Modern (1960s-present)", "Gray, White, Yellow, Red")),
]
