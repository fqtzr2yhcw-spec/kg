"""Flatcar loads: the rocketry batch (LOADS_ROCKETRY.md). Made for the 0.2 mm nozzle at 0.10 mm layers, to
the rules in hoarch.flatloads3: every overhang 45 degrees or less (or 0.5 mm or less), horizontal pipes as
teardrops, nothing floating, no sealed pockets, colour changes on the 0.2 mm grid. Round things lying down
print in halves split at their axis (hoarch.flatloads3c); bells and cones print standing on their wide
end. Generic hardware: no agency or company names or marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, keel, solid, _place
from .flatloads3b import _head, boss_x, boss_y, cyl_y, oil_skid
from .flatloads3c import radial, rev_x, upper
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear


def rev_z(pts, seg=144):
    """A solid of revolution about the z axis from a profile [(r, z), ...], drawn either way round."""
    return M.revolve(poly(pts), seg)


def lower(m):
    return m ^ box([-500, -500, -500], [500, 500, 0.0])


def saddle(x, r, axis_z, width, base_h=2.4, half_angle=40.0, thick=2.4):
    """A fabricated shipping saddle under a round body of radius r (axis along x at height axis_z):
    base plate, the web cut to the body's curve, a liner pad and gussets each side."""
    ytop = r * math.sin(math.radians(half_angle)) + 0.8
    ztop = axis_z - r * math.cos(math.radians(half_angle))
    parts = [box([x - thick / 2 - 0.8, -width / 2, 0.0], [x + thick / 2 + 0.8, width / 2, base_h])]
    web = box([x - thick / 2, -ytop, base_h - 0.01], [x + thick / 2, ytop, ztop]) - cyl_x(x - thick, x + thick, 0.0, axis_z, r + 0.05, 192)
    parts.append(web)
    for sg in (-1.0, 1.0):
        parts.append(M.hull_points([(x - 0.3, sg * (width / 2 - 0.2), base_h), (x + 0.3, sg * (width / 2 - 0.2), base_h),
                                    (x - 0.3, sg * (ytop - 0.6), base_h), (x + 0.3, sg * (ytop - 0.6), base_h),
                                    (x - 0.3, sg * (ytop - 0.6), ztop - 1.0), (x + 0.3, sg * (ytop - 0.6), ztop - 1.0)]))
    return union(parts)


# ================================================================== 1. solid rocket booster segment
SRB_R, SRB_L = 19.0, 80.0
SRB_AXIS = 22.0              # the segment's axis above the saddles' bottom, assembled


def _srb(half):
    """One half of a booster motor segment (axis on x, split at z = 0): the steel case, the clevis ring
    at the front with its row of pin holes and the clevis slot in its face, the propellant's bore, the
    factory joint midway with its own pin row, the tang end ring the cover fits over, and the handling
    lugs."""
    keep = upper if half > 0 else lower
    sgz = 1.0 if half > 0 else -1.0
    R, L = SRB_R, SRB_L
    prof = [(0.0, 0.0), (0.0, R + 0.6), (3.6, R + 0.6), (3.6, R), (38.4, R), (38.4, R + 0.5), (41.6, R + 0.5), (41.6, R),
            (L - 3.2, R), (L - 3.2, R - 0.4), (L, R - 0.4), (L, 0.0)]
    m = rev_x(prof, 192)
    m = m - (cyl_x(-0.1, 2.2, 0.0, 0.0, R - 0.1, 192) - cyl_x(-0.2, 2.3, 0.0, 0.0, R - 0.7, 192))   # clevis slot
    m = m - cyl_x(-0.1, 4.0, 0.0, 0.0, 6.0, 96)                                        # the propellant's bore
    for x0, rr, n in ((1.8, R + 0.6, 120), (40.0, R + 0.5, 120)):                      # pin holes, sunk
        for k in range(n):
            t = 2 * math.pi * (k + 0.5) / n
            if math.sin(t) * sgz > 0.05:
                pin = M.cylinder(0.6, 0.25, 0.25, 8).translate([0, 0, rr - 0.45])
                m = m - radial(pin, math.degrees(t)).translate([x0, 0, 0])
    parts = [m]
    for x in (12.0, L - 14.0):                                                         # handling lugs
        for th in (60.0, 120.0):
            lug = union([box([-1.4, -0.5, R - 0.5], [1.4, 0.5, R + 1.4]), cyl_y(-0.5, 0.5, 0.0, R + 1.4, 1.4, 24)])
            lug = lug - cyl_y(-0.6, -0.2, 0.0, R + 1.4, 0.6, 16) - cyl_y(0.2, 0.6, 0.0, R + 1.4, 0.6, 16)
            parts.append(radial(lug, th * sgz).translate([x, 0, 0]))
    return keep(union(parts))


@solid
def srb_upper():
    """The booster segment's upper half, lying on its joint face."""
    return _srb(1)


@solid
def srb_lower():
    """The booster segment's lower half, turned over onto its joint face."""
    return _srb(-1).rotate([180, 0, 0])


@solid
def srb_cover():
    """The protective cover over the segment's tang end, printed on its face: the cap with its socket,
    radial stiffeners, the lifting lugs and the centre vent."""
    R = SRB_R
    parts = [M.cylinder(4.6, R + 0.9, R + 0.9, 192) - M.cylinder(4.0, R - 0.3, R - 0.3, 192).translate([0, 0, 1.2])]
    for k in range(12):                                                                # stiffeners across the face (bottom)
        t = math.degrees(2 * math.pi * k / 12)
        parts.append(box([R + 0.89, -0.4, 0.0], [R + 1.5, 0.4, 4.6]).rotate([0, 0, t]))
    for sg in (-1.0, 1.0):                                                             # lifting lugs on the rim
        lug = union([box([-1.2, sg * (R + 0.1) - 0.5, 4.59], [1.2, sg * (R + 0.1) + 0.5, 6.0]), cyl_y(sg * (R + 0.1) - 0.5, sg * (R + 0.1) + 0.5, 0.0, 6.0, 1.2, 24)])
        parts.append(lug)
    return union(parts)


@solid
def srb_saddle():
    """One of the segment's two shipping saddles."""
    return saddle(0.0, SRB_R, SRB_AXIS, 34.0, 2.4, 38.0, 2.8)


def scene_srb():
    L = ft(60.0)
    s = F._car(L, "car_black", W=ft(10.5))
    zd = F.deck()
    x0 = L / 2 - SRB_L / 2 - 2.0
    for x in (x0 + 14.0, x0 + SRB_L - 14.0):
        F._put(s, "Sunflower Yellow", srb_saddle().translate([x, 0.0, zd]))
    for m in (_srb(1), _srb(-1)):
        F._put(s, "Light Gray", m.translate([x0, 0.0, zd + SRB_AXIS]))
    F._put(s, "Black", srb_cover().rotate([0, -90, 0]).translate([x0 + SRB_L + 4.6 - 3.4, 0.0, zd + SRB_AXIS]))
    return s


# ================================================================== 4. heavy rocket engine
HE_STAND = 2.4               # the yellow transport ring below, the engine steel above
HE_RE = 16.0                 # nozzle exit radius


@solid
def heavy_engine():
    """A big kerosene/oxygen rocket engine standing in its transport ring: the nozzle extension and the
    main nozzle, their tube walls ribbed all round and banded by stiffener rings, the turbine exhaust
    manifold round the joint, the throat and combustion chamber, the injector dome and gimbal block, the
    turbopump with its volutes, gas generator and turbine exhaust duct down to the manifold, and the
    two propellant ducts climbing to the dome. Ring yellow, the engine dark steel."""
    z0 = HE_STAND
    RE = HE_RE
    stand = M.cylinder(z0, RE + 1.6, RE + 1.6, 192) - M.cylinder(z0 + 0.2, 6.0, 6.0, 96).translate([0, 0, -0.1])
    for k in range(6):                                                                 # lightening holes into the nozzle
        t = 2 * math.pi * k / 6
        stand = stand - M.cylinder(z0 + 0.2, 2.4, 2.4, 48).translate([10.0 * math.cos(t), 10.0 * math.sin(t), -0.1])
    parts = [stand]
    for k in range(4):                                                                 # the ring's feet and lifting lugs
        t = math.degrees(2 * math.pi * k / 4 + math.pi / 4)
        parts.append(box([RE - 2.0, -1.6, 0.0], [RE + 3.2, 1.6, z0]).rotate([0, 0, t]))
        parts.append(box([RE + 1.7, -0.5, z0 - 0.01], [RE + 3.0, 0.5, z0 + 1.4]).rotate([0, 0, t]))
    zj, zt, zc0, zc1 = z0 + 14.0, z0 + 30.0, z0 + 31.5, z0 + 39.0                       # joint, throat, chamber
    rj, rt, rc = 11.0, 4.6, 6.6
    outer = [(0.0, z0 - 0.01), (RE, z0 - 0.01), (rj, zj), (rt, zt), (rc, zc0), (rc, zc1), (rc - 1.0, zc1 + 1.0), (4.0, zc1 + 3.4),
             (0.0, zc1 + 3.8)]
    inner = [(0.0, z0 - 0.1), (RE - 1.0, z0 - 0.1), (rj - 0.9, zj), (rt + 0.8, zt - 5.0), (0.0, zt - 5.0 + rt + 0.8)]
    nozzle = rev_z(outer, 192) - rev_z(inner, 192)
    parts.append(nozzle)
    for k in range(144):                                                               # the tube wall's ribs, both cones
        t = math.degrees(2 * math.pi * k / 144)
        for (ra, za), (rb, zb) in (((RE, z0), (rj, zj)), ((rj, zj), (rt + 0.6, zt - 2.0))):
            rib = M.hull_points([(ra - 0.05, -0.16, za), (ra + 0.18, 0.0, za), (ra - 0.05, 0.16, za),
                                 (rb - 0.05, -0.13, zb), (rb + 0.16, 0.0, zb), (rb - 0.05, 0.13, zb)])
            parts.append(rib.rotate([0, 0, t]))
    rz = lambda z: RE + (rj - RE) * (z - z0) / (zj - z0) if z < zj else rj + (rt - rj) * (z - zj) / (zt - zj)
    for zb in (z0 + 3.0, z0 + 7.0, z0 + 11.0, zj, z0 + 19.0, z0 + 24.0):                # stiffener bands, 45 degree undersides
        r = rz(zb)
        parts.append(rev_z([(r - 0.3, zb - 0.5), (r + 0.1, zb - 0.5), (r + 0.6, zb), (r + 0.6, zb + 0.4), (r - 0.3, zb + 0.4)]))
    mani = rev_z([(rj + 0.3, zj + 0.4), (rj + 1.6, zj + 1.7), (rj + 2.4, zj + 2.6), (rj + 2.4, zj + 3.6), (rj + 1.6, zj + 4.2),
                  (rj - 1.2, zj + 4.2)])
    parts.append(mani)                                                                 # turbine exhaust manifold
    px, py = 9.4, 0.0                                                                  # turbopump
    zp0 = zj + 4.0
    parts.append(M.cylinder(4.0, 1.3, 1.3, 32).translate([px, py, zp0 - 0.2]))        # turbine exhaust duct
    parts.append(M.cylinder(2.2, 1.3, 3.4, 48).translate([px, py, zp0 + 3.79]))        # turbine housing, 45 degree cone
    parts.append(M.cylinder(12.0, 3.0, 3.0, 48).translate([px, py, zp0 + 5.98]))       # pump body
    for zv in (zp0 + 8.0, zp0 + 13.0):                                                 # volutes
        parts.append(M.cylinder(0.6, 3.0, 3.8, 48).translate([px, py, zv]))
        parts.append(M.cylinder(1.4, 3.8, 3.8, 48).translate([px, py, zv + 0.59]))
    parts.append(M.cylinder(1.0, 3.0, 2.0, 48).translate([px, py, zp0 + 17.97]))
    parts.append(M.cylinder(zp0 + 7.0 - (zj + 4.0), 1.2, 1.2, 24).translate([px - 0.2, py - 4.4, zj + 4.0]))   # gas generator, on the manifold
    parts.append(M.cylinder(1.2, 1.2, 0.5, 24).translate([px - 0.2, py - 4.4, zp0 + 6.99]))
    parts.append(box([px - 0.8, py - 4.4, zp0 + 4.6], [px + 0.4, py - 2.6, zp0 + 5.6]))
    for zv, dy in ((zp0 + 9.0, -1.4), (zp0 + 14.0, 1.4)):                              # propellant ducts, climbing at 45 degrees
        L45 = (px - 3.8 - 4.2) * math.sqrt(2.0)
        duct = M.cylinder(L45, 1.1, 1.1, 32).rotate([0, -45.0, 0]).translate([px - 3.6, py + dy, zv])
        parts.append(duct)
    parts.append(M.cylinder(2.0, 2.4, 2.4, 32).translate([0, 0, zc1 + 3.6]))           # gimbal block
    parts.append(box([-1.6, -2.6, zc1 + 5.5], [1.6, 2.6, zc1 + 6.6]))
    parts.append(cyl_y(-2.6, 2.6, 0.0, zc1 + 6.6, 1.1, 24) ^ box([-2, -3, zc1 + 6.6], [2, 3, zc1 + 8.0]))
    return union(parts)


def scene_heavyengine():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, heavy_engine(), "Sunflower Yellow", (HE_STAND, "Iron Gray Metallic"), L / 2, zd)
    return s


# ================================================================== 8. isogrid interstage
IS_FIX = 2.4                 # the yellow fixture below, the interstage black above
IS_R, IS_H = 18.0, 22.0


def _iso_rib(p, q, rw, d=0.7, w=0.8):
    """A triangular-section isogrid rib on the inside of a cylinder of radius rw, between points
    p and q given as (angle in radians, z): its base on the wall, its crest d inward (45 degree flanks,
    so it prints whichever way it runs)."""
    (ta, za), (tb, zb) = p, q
    pts = []
    for t, z in ((ta, za), (tb, zb)):
        c, s_ = math.cos(t), math.sin(t)
        tx, ty = -s_, c                                                                # tangent
        dz = zb - za
        dt = (tb - ta) * rw
        L = math.hypot(dt, dz) or 1.0
        nx, ny, nz = tx * (-dz / L), ty * (-dz / L), dt / L                             # across the rib, in the wall
        for sgn in (-1.0, 1.0):
            pts.append(((rw + 0.05) * c + sgn * w / 2 * nx, (rw + 0.05) * s_ + sgn * w / 2 * ny, z + sgn * w / 2 * nz))
        pts.append(((rw - d) * c, (rw - d) * s_, z))
    return M.hull_points(pts)


@solid
def interstage():
    """A composite interstage ring standing on its yellow fixture: the shell, the isogrid of
    triangular pockets inside (every rib triangular in section), the inward frames at top and bottom,
    the separation joint band outside with its bolt row, the attach fittings inside the bottom frame.
    Fixture yellow, the interstage black."""
    z0, R, H = IS_FIX, IS_R, IS_H
    ri = R - 0.8
    parts = [M.cylinder(z0, R + 2.6, R + 2.6, 192) - M.cylinder(z0 + 0.2, R - 3.4, R - 3.4, 192).translate([0, 0, -0.1])]
    for k in range(4):                                                                 # fixture feet with lifting eyes
        t = math.degrees(2 * math.pi * k / 4 + math.pi / 4)
        foot = union([box([R + 2.5, -1.4, 0.0], [R + 4.4, 1.4, z0]), box([R + 3.0, -0.5, z0 - 0.01], [R + 4.2, 0.5, z0 + 1.2])])
        parts.append(foot.rotate([0, 0, t]))
    parts.append(M.cylinder(H, R, R, 192).translate([0, 0, z0 - 0.01]) - M.cylinder(H + 0.2, ri, ri, 192).translate([0, 0, z0 - 0.1]))
    parts.append(rev_z([(ri + 0.05, z0 - 0.01), (ri - 1.4, z0 - 0.01), (ri - 1.4, z0 + 0.8), (ri + 0.05, z0 + 2.25)]))   # bottom frame
    zt = z0 + H
    parts.append(rev_z([(ri + 0.05, zt - 2.2), (ri - 1.4, zt - 0.8), (ri - 1.4, zt), (ri + 0.05, zt)]))                # top frame, chamfered
    n = 30                                                                             # isogrid: lines at 0 and +-60 degrees
    dth = 2 * math.pi / n
    hrow = dth * ri * math.sqrt(3.0) / 2
    zs = [z0 + 2.4 + i * hrow for i in range(int((H - 4.6) / hrow) + 1)]
    for i, z in enumerate(zs):
        off = (dth / 2) * (i % 2)
        for k in range(n):
            ta = k * dth + off
            parts.append(_iso_rib((ta, z), (ta + dth, z), ri))
            if i + 1 < len(zs):
                parts.append(_iso_rib((ta, z), (ta + dth / 2, zs[i + 1]), ri))
                parts.append(_iso_rib((ta + dth, z), (ta + dth / 2, zs[i + 1]), ri))
    zb = zt - 3.0                                                                      # separation joint band
    parts.append(rev_z([(R - 0.05, zb - 0.6), (R + 0.2, zb - 0.6), (R + 0.6, zb - 0.2), (R + 0.6, zb + 0.8), (R - 0.05, zb + 0.8)]))
    for k in range(48):
        t = 2 * math.pi * (k + 0.5) / 48
        head = M.cylinder(0.32, 0.2, 0.2, 6).rotate([0, 90, 0]).translate([R + 0.55, 0.0, zb + 0.3])
        parts.append(head.rotate([0, 0, math.degrees(t)]))
    for k in range(8):                                                                 # attach fittings inside the bottom frame
        t = math.degrees(2 * math.pi * k / 8 + math.pi / 8)
        parts.append(box([ri - 2.4, -0.8, z0 - 0.01], [ri - 1.39, 0.8, z0 + 2.4]).rotate([0, 0, t]))
    return union(parts)


def scene_interstage():
    L = ft(40.0)
    s = F._car(L, "car_mineral", kind="depressed", well=ft(24.0), W=ft(10.0))
    _place(s, interstage(), "Sunflower Yellow", (IS_FIX, "Black"), L / 2, F.deck("depressed"))
    return s


# ================================================================== 17. landing legs and grid fins
LG_L = 76.0


@solid
def landing_leg():
    """A reusable booster's landing leg, folded and printed flat: the tapered composite leg with its
    panel lines, the root clevis and its pin bosses, the foot pad, and the telescoping strut lying along
    it with its rod and end lugs. Carbon black."""
    L = LG_L
    s0 = ext_z(rrect(0.0, -3.0, 0.5, 3.0, 0.8), 0.0, 2.4)
    s1 = ext_z(rrect(L - 0.5, -1.7, L, 1.7, 0.6), 0.0, 1.8)
    leg = M.batch_hull([s0, s1])
    for x in np.arange(8.0, L - 6.0, 9.0):                                             # panel lines
        leg = leg - box([x - 0.12, -4.0, 1.6], [x + 0.12, 4.0, 3.0])
    parts = [leg]
    for sg in (-1.0, 1.0):                                                             # root clevis
        ya, yb = sorted((sg * 1.4, sg * 2.8))
        parts.append(box([-3.6, ya, 0.0], [0.5, yb, 2.4]))
        parts.append(M.cylinder(2.4, 1.3, 1.3, 32).translate([-3.0, sg * 2.1, 0.0]))
    parts.append(M.cylinder(2.8, 1.0, 1.0, 24).translate([-3.0, 0.0, 0.0]))            # the pin through it
    parts.append(M.cylinder(1.2, 4.2, 4.2, 64).translate([L + 2.6, 0.0, 0.0]))         # foot pad
    parts.append(M.cylinder(1.4, 2.0, 2.0, 48).translate([L + 2.6, 0.0, 1.19]))        # its crush core
    parts.append(box([L - 0.5, -1.2, 0.0], [L + 1.0, 1.2, 1.8]))
    ys = 5.4                                                                           # the strut alongside
    zc = 1.0 * 1.414 - 0.05
    parts.append(along_x(tear((ys, zc), 1.0, 24), 8.0, 56.0))
    parts.append(along_x(tear((ys, zc - 0.25), 0.6, 20), 55.99, 68.0))
    for x in (8.0, 68.0):                                                              # its end lugs to the leg
        parts.append(box([x - 1.2, 1.5, 0.0], [x + 1.2, ys + 0.5, 1.2]))
        parts.append(M.cylinder(1.6, 0.9, 0.9, 24).translate([x, ys, 0.0]))
    return union(parts) ^ box([-10.0, -10.0, 0.0], [100.0, 10.0, 10.0])               # the strut's teardrop tip trimmed to the bed


@solid
def grid_fin():
    """A titanium grid fin, printed flat: the frame, the lattice of thin walls at 45 degrees, the root
    fitting with its hinge boss and actuator lug."""
    W, Hf, D = 17.0, 13.0, 3.0
    frame = ext_z(rrect(0.0, 0.0, W, Hf, 0.6), 0.0, D) - ext_z(rrect(1.0, 1.0, W - 1.0, Hf - 1.0, 0.3), -0.1, D + 0.1)
    walls = []
    p = 1.8
    for k in range(-12, 22):
        c = k * p
        for sgn in (1.0, -1.0):                                                        # diagonal walls both ways
            line = CS.square((40.0, 0.45)).translate((-20.0, -0.225)).rotate(45.0 * sgn).translate((c, Hf / 2))
            walls.append(line)
    lattice = cs_union(walls) ^ rrect(0.8, 0.8, W - 0.8, Hf - 0.8, 0.3)
    parts = [frame, ext_z(lattice, 0.0, D)]
    parts.append(box([W / 2 - 3.0, -4.0, 0.0], [W / 2 + 3.0, 0.01, D]))                 # root fitting
    parts.append(M.cylinder(D + 0.6, 1.4, 1.4, 32).translate([W / 2 - 1.6, -2.6, 0.0])) # hinge boss
    parts.append(box([W / 2 + 1.0, -5.2, 0.0], [W / 2 + 2.2, -3.99, D]))                # actuator lug
    return union(parts)


def fin_crate():
    """The open crate the four grid fins stand in: base, side boards and the battens between the fins."""
    L, W = 20.0, 16.0
    parts = [box([0.0, -W / 2, 0.0], [L, W / 2, 1.2])]
    for sg in (-1.0, 1.0):
        ya, yb = sorted((sg * W / 2, sg * (W / 2 - 0.8)))
        parts.append(box([0.0, ya, 1.19], [L, yb, 5.0]))
    for k in range(5):
        y = -W / 2 + 0.8 + k * (W - 1.6) / 4
        parts.append(box([0.0, y - 0.4, 1.19], [L, y + 0.4, 2.6]))
    for x in (0.0, L - 0.8):
        parts.append(box([x, -W / 2, 1.19], [x + 0.8, W / 2, 3.6]))
    return union(parts)


def lg_dunnage():
    """A dunnage timber under the legs."""
    return box([0.0, -14.0, 0.0], [2.4, 14.0, 2.4])


def scene_legsfins():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    for x in (14.0, 50.0, 86.0):
        F._put(s, "Cocoa Brown", lg_dunnage().translate([x - 1.2, 0.0, zd]))
    leg = landing_leg()
    for i, (y, flip) in enumerate(((-7.0, False), (7.0, True))):
        for layer in range(2):
            m = leg.rotate([0, 0, 180]).translate([LG_L + 4.0, 0, 0]) if flip else leg
            F._put(s, "Black", m.translate([10.0, y, zd + 2.4 + layer * 2.6]))
    cr = fin_crate()
    F._put(s, "Cocoa Brown", cr.translate([118.0, 0.0, zd]))
    fin = grid_fin()
    for k in range(4):
        y = -8.0 + 0.8 + (k + 0.5) * (16.0 - 1.6) / 4
        F._put(s, "Iron Gray Metallic", fin.rotate([90, 0, 0]).translate([119.5, y + 1.5, zd + 1.2 + 4.0]))
    return s


# ================================================================== 2. booster aft skirt and nozzle
RK_FIX = 2.4                 # yellow fixtures below, the hardware above


def _fixture_ring(r_out, r_in, z0=RK_FIX, feet=4, foot_len=2.4):
    """A yellow shipping fixture: a flat ring with feet and lifting eyes."""
    plate = M.cylinder(z0, r_out, r_out, 192)
    parts = [plate - M.cylinder(z0 + 0.2, r_in, r_in, 128).translate([0, 0, -0.1]) if r_in > 0 else plate]
    for k in range(feet):
        t = math.degrees(2 * math.pi * k / feet + math.pi / feet)
        parts.append(box([r_out - 0.6, -1.4, 0.0], [r_out + foot_len, 1.4, z0]).rotate([0, 0, t]))
        parts.append(box([r_out + foot_len - 1.4, -0.5, z0 - 0.01], [r_out + foot_len - 0.2, 0.5, z0 + 1.2]).rotate([0, 0, t]))
    return union(parts)


@solid
def aft_skirt():
    """A booster's aft skirt standing on its fixture: the flared shell with its external stringers and
    kick ring, the inward attach ring at the top, the four hold-down posts with their shoes.
    Fixture yellow, the skirt white."""
    z0 = RK_FIX
    rb, rt, H = 24.0, 18.6, 20.0
    parts = [_fixture_ring(rb + 2.0, rb - 6.0)]
    shell = rev_z([(rb, z0 - 0.01), (rt, z0 + H), (rt - 1.0, z0 + H), (rb - 1.0, z0 - 0.01)])
    parts.append(shell)
    parts.append(rev_z([(18.46, z0 + H - 3.01), (rt - 2.4, z0 + H - 0.75), (rt - 2.4, z0 + H), (rt - 0.95, z0 + H)]))   # attach ring, growing out of the sloping wall
    rr = lambda z: rb + (rt - rb) * (z - z0) / H
    for k in range(32):                                                                # stringers
        t = math.degrees(2 * math.pi * (k + 0.5) / 32)
        ra, rb2 = rr(z0 + 1.6), rr(z0 + H - 0.6)
        st = M.hull_points([(ra - 0.1, -0.3, z0 + 1.6), (ra + 0.45, 0.0, z0 + 1.6), (ra - 0.1, 0.3, z0 + 1.6),
                            (rb2 - 0.1, -0.3, z0 + H - 0.6), (rb2 + 0.45, 0.0, z0 + H - 0.6), (rb2 - 0.1, 0.3, z0 + H - 0.6)])
        parts.append(st.rotate([0, 0, t]))
    zk = z0 + 3.0                                                                      # kick ring, chamfered under
    r = rr(zk)
    parts.append(rev_z([(r - 0.3, zk - 0.6), (r + 0.1, zk - 0.6), (r + 0.8, zk + 0.1), (r + 0.8, zk + 0.8), (r - 0.3, zk + 0.8)]))
    for k in range(4):                                                                 # hold-down posts
        t = math.degrees(2 * math.pi * k / 4)
        post = M.hull_points([(rb - 2.0, -2.4, z0), (rb + 2.0, -2.4, z0), (rb - 2.0, 2.4, z0), (rb + 2.0, 2.4, z0),
                              (rb - 2.0, -2.4, z0 + 4.0), (rb + 0.6, -2.4, z0 + 6.0), (rb - 2.0, 2.4, z0 + 4.0), (rb + 0.6, 2.4, z0 + 6.0)])
        parts.append(post.rotate([0, 0, t]))
        parts.append(box([rb - 1.4, -1.6, z0 + 3.99], [rb + 0.2, 1.6, z0 + 6.4]).rotate([0, 0, t]))
    return union(parts)


@solid
def booster_nozzle():
    """The booster's nozzle standing on its fixture: the exit cone with its stiffener bands and the
    compliance ring at the exit, the throat housing, the flex bearing's laminated rings and the fixed
    housing flange with its bolt circle. Fixture yellow, the nozzle black."""
    z0 = RK_FIX
    re_, rth = 17.0, 7.0
    parts = [_fixture_ring(re_ + 2.0, 8.0)]
    cone = rev_z([(re_, z0 - 0.01), (rth, z0 + 20.0), (rth + 0.5, z0 + 24.0), (0.0, z0 + 24.0), (0.0, z0 + 12.0),
                  (re_ - 1.4, z0 - 0.01)])
    cone = cone - rev_z([(0.0, z0 - 0.1), (re_ - 1.4, z0 - 0.1), (rth - 1.0, z0 + 18.0), (0.0, z0 + 18.0 + rth - 1.0)])
    parts.append(cone)
    parts.append(rev_z([(re_ - 0.3, z0 - 0.01), (re_ + 0.6, z0 - 0.01), (re_ + 0.6, z0 + 1.2), (re_ - 0.3, z0 + 2.1)]))   # compliance ring
    rr = lambda z: re_ + (rth - re_) * (z - z0) / 20.0
    for zb in (z0 + 5.0, z0 + 10.0, z0 + 15.0):                                        # stiffener bands
        r = rr(zb)
        parts.append(rev_z([(r - 0.3, zb - 0.5), (r + 0.1, zb - 0.5), (r + 0.6, zb), (r + 0.6, zb + 0.5), (r - 0.3, zb + 0.5)]))
    zf = z0 + 24.0
    for i in range(5):                                                                 # flex bearing, chamfered rings
        z = zf + i * 0.8
        parts.append(rev_z([(0.0, z - 0.01), (rth + 0.5, z - 0.01), (rth + 1.1, z + 0.4), (rth + 1.1, z + 0.6), (rth + 0.5, z + 0.8),
                            (0.0, z + 0.8)]))
    zh = zf + 4.0
    parts.append(rev_z([(0.0, zh - 0.01), (rth + 0.6, zh - 0.01), (rth + 2.6, zh + 2.0), (rth + 2.6, zh + 3.0), (0.0, zh + 3.0)]))   # fixed housing
    for k in range(24):
        t = 2 * math.pi * k / 24
        parts.append(bolt_z((rth + 1.9) * math.cos(t), (rth + 1.9) * math.sin(t), zh + 3.0, 0.22, 0.25))
    return union(parts)


def scene_aftskirt():
    L = ft(50.0)
    s = F._car(L, "car_black", W=ft(10.5))
    zd = F.deck()
    _place(s, aft_skirt(), "Sunflower Yellow", (RK_FIX, "Light Gray"), 50.0, zd)
    _place(s, booster_nozzle(), "Sunflower Yellow", (RK_FIX, "Black"), 120.0, zd)
    return s


# ================================================================== 3. booster forward assembly
@solid
def nose_cone():
    """The booster's nose cone standing on its fixture: the ogive with its separation bolt ring, the
    camera and antenna bosses and the tip cap. Fixture yellow, the nose cone white."""
    z0 = RK_FIX
    R, H = 9.0, 24.0
    parts = [_fixture_ring(R + 2.0, 0.0, feet=3)]
    prof = [(0.0, z0 - 0.01)] + [(R * (1 - (i / 24.0) ** 1.7) ** 0.5, z0 + H * i / 24.0) for i in range(24)] + [(0.0, z0 + H)]
    parts.append(rev_z(prof))
    for k in range(20):
        t = 2 * math.pi * k / 20
        parts.append(radial_z(bolt_x(R - 0.05, 0.0, 0.0, 1, 0.18), t, z0 + 1.0))
    for t, zb in ((0.6, z0 + 8.0), (2.8, z0 + 12.0)):                                  # camera and antenna bosses
        r = R * (1 - ((zb - z0) / H) ** 1.7) ** 0.5
        parts.append(radial_z(boss_x(r - 0.4, 0.0, 0.0, 0.9, 0.7, 24), t, zb))
    parts.append(M.cylinder(1.2, 0.8, 0.5, 24).translate([0, 0, z0 + H - 0.4]))
    return union(parts)


def radial_z(m, t, z):
    """Turn a feature built facing +x at the origin round the z axis by t (radians), lifted to z."""
    return m.rotate([0, 0, math.degrees(t)]).translate([0, 0, z])


@solid
def frustum():
    """The booster's frustum standing on its fixture: the cone with its four separation motors in their
    fairings, the parachute deployment port and the rings at both ends. Fixture yellow, frustum white."""
    z0 = RK_FIX
    rb, rt, H = 19.0, 9.0, 12.0
    parts = [_fixture_ring(rb + 2.0, 0.0)]
    parts.append(rev_z([(0.0, z0 - 0.01), (rb, z0 - 0.01), (rb, z0 + 1.0), (rt, z0 + H - 1.0), (rt, z0 + H), (0.0, z0 + H)]))
    for k in range(4):                                                                 # separation motors, upright in fairings
        t = 2 * math.pi * k / 4 + math.pi / 4
        x, y = 14.0 * math.cos(t), 14.0 * math.sin(t)
        parts.append(M.cylinder(5.0, 1.6, 1.6, 32).translate([x, y, z0 + 1.0]))
        parts.append(M.cylinder(1.2, 1.6, 0.8, 32).translate([x, y, z0 + 5.99]))
        parts.append(M.cylinder(0.8, 2.0, 2.0, 32).translate([x, y, z0 + 0.99]))
    parts.append(radial_z(boss_x(13.0, 0.0, 0.0, 1.6, 0.8, 32), 0.0, z0 + 6.0))        # deployment port
    for k in range(24):
        t = 2 * math.pi * k / 24
        parts.append(radial_z(bolt_x(rb - 0.05, 0.0, 0.0, 1, 0.18), t, z0 + 0.5))
    return union(parts)


@solid
def forward_skirt():
    """The booster's forward skirt standing on its fixture: the shell with its internal frames
    (chamfered), the external rate gyro covers, the attach fitting bracket and the bolt rings.
    Fixture yellow, the skirt white."""
    z0 = RK_FIX
    R, H = 19.0, 12.0
    ri = R - 1.0
    parts = [_fixture_ring(R + 2.0, R - 6.0)]
    parts.append(M.cylinder(H, R, R, 192).translate([0, 0, z0 - 0.01]) - M.cylinder(H + 0.2, ri, ri, 192).translate([0, 0, z0 - 0.1]))
    for zf in (z0 + 4.0, z0 + 8.0):                                                    # internal frames
        parts.append(rev_z([(ri + 0.05, zf - 1.2), (ri - 1.2, zf), (ri - 1.2, zf + 0.5), (ri + 0.05, zf + 0.5)]))
    parts.append(rev_z([(ri + 0.05, z0 + H - 1.4), (ri - 1.4, z0 + H), (ri + 0.05, z0 + H)]))
    for t in (0.4, 3.5):                                                               # rate gyro covers
        parts.append(radial_z(box([R - 0.3, -2.0, -2.0], [R + 0.45, 2.0, 2.0]), t, z0 + 6.0))
    parts.append(radial_z(M.hull_points([(R - 0.3, -2.4, -3.0), (R - 0.3, 2.4, -3.0), (R + 2.2, -1.6, 0.0), (R + 2.2, 1.6, 0.0),
                                         (R - 0.3, -2.4, 3.0), (R - 0.3, 2.4, 3.0), (R + 2.2, -1.6, 3.0), (R + 2.2, 1.6, 3.0)]), 1.95, z0 + 6.0))
    for zr in (z0 + 0.6, z0 + H - 0.6):
        for k in range(32):
            t = 2 * math.pi * (k + 0.5) / 32
            parts.append(radial_z(bolt_x(R - 0.05, 0.0, 0.0, 1, 0.18), t, zr))
    return union(parts)


def scene_forward():
    L = ft(40.0)
    s = F._car(L, "car_oxide", W=ft(10.5))
    zd = F.deck()
    _place(s, nose_cone(), "Sunflower Yellow", (RK_FIX, "Light Gray"), 22.0, zd)
    _place(s, frustum(), "Sunflower Yellow", (RK_FIX, "Light Gray"), 64.0, zd)
    _place(s, forward_skirt(), "Sunflower Yellow", (RK_FIX, "Light Gray"), 112.0, zd)
    return s


# ================================================================== 5. hydrogen engine trio
@solid
def hydrogen_engine():
    """A staged-combustion hydrogen engine standing in its handling fixture: the two-cone nozzle with
    its tube wall ribs, stiffener bands and the coolant manifold at the exit, the coolant feed ducts down
    its side, the main combustion chamber, the powerhead with its two hot gas manifold domes, the two
    turbopumps beside the chamber on their feed ducts, the gimbal and the actuator brackets.
    Fixture yellow, the engine bright steel."""
    z0 = RK_FIX
    re_, rm, rt = 9.0, 6.0, 3.2
    zm, zt = z0 + 10.0, z0 + 19.0
    parts = [_fixture_ring(re_ + 1.6, 4.0, feet=3, foot_len=2.0)]
    outer = [(0.0, z0 - 0.01), (re_, z0 - 0.01), (rm, zm), (rt, zt), (4.2, zt + 1.2), (4.2, zt + 5.0), (0.0, zt + 5.0)]
    inner = [(0.0, z0 - 0.1), (re_ - 0.8, z0 - 0.1), (rm - 0.8, zm), (rt + 0.6, zt - 3.0), (0.0, zt - 3.0 + rt + 0.6)]
    parts.append(rev_z(outer, 144) - rev_z(inner, 144))
    for k in range(96):                                                                # tube wall ribs
        t = math.degrees(2 * math.pi * k / 96)
        for (ra, za), (rb, zb) in (((re_, z0), (rm, zm)), ((rm, zm), (rt + 0.4, zt - 1.5))):
            rib = M.hull_points([(ra - 0.05, -0.12, za), (ra + 0.14, 0.0, za), (ra - 0.05, 0.12, za),
                                 (rb - 0.05, -0.1, zb), (rb + 0.12, 0.0, zb), (rb - 0.05, 0.1, zb)])
            parts.append(rib.rotate([0, 0, t]))
    rz = lambda z: re_ + (rm - re_) * (z - z0) / (zm - z0) if z < zm else rm + (rt - rm) * (z - zm) / (zt - zm)
    for zb in (z0 + 4.0, zm, z0 + 14.5):                                               # stiffener bands
        r = rz(zb)
        parts.append(rev_z([(r - 0.3, zb - 0.45), (r + 0.1, zb - 0.45), (r + 0.5, zb), (r + 0.5, zb + 0.35), (r - 0.3, zb + 0.35)]))
    parts.append(rev_z([(re_ - 0.3, z0 - 0.01), (re_ + 0.7, z0 - 0.01), (re_ + 0.7, z0 + 1.0), (re_ - 0.3, z0 + 2.0)]))   # coolant manifold
    zp = zt + 5.0                                                                      # powerhead
    parts.append(M.batch_hull([M.cylinder(0.01, 4.2, 4.2, 48).translate([0, 0, zp - 0.01]),
                               box([-4.6, -3.2, zp + 1.4], [4.6, 3.2, zp + 1.41])]))          # powerhead, flaring at 45 degrees
    parts.append(box([-4.6, -3.2, zp + 1.4], [4.6, 3.2, zp + 3.2]))
    for sg in (-1.0, 1.0):
        parts.append(M.cylinder(1.4, 2.4, 1.2, 32).translate([sg * 2.4, 0.0, zp + 3.19]))   # hot gas manifold domes
    parts.append(M.cylinder(1.6, 1.6, 1.6, 32).translate([0, 0, zp + 3.19]))           # gimbal
    parts.append(box([-1.0, -1.8, zp + 4.6], [1.0, 1.8, zp + 5.4]))
    for sg in (-1.0, 1.0):                                                             # turbopumps on their feed ducts
        px = sg * 6.0
        parts.append(M.cylinder(zt - zm - 0.8, 0.8, 0.8, 20).translate([sg * rm, 0.0, zm + 0.3]))
        parts.append(M.cylinder(1.6, 0.8, 2.2, 32).translate([px, 0.0, zt - 0.6]))     # turbine housing, 41 degree cone
        parts.append(M.cylinder(6.0, 2.2, 2.2, 32).translate([px, 0.0, zt + 0.99]))   # pump body
        ya, yb = sorted((sg * 3.19, sg * 3.7))                                          # actuator brackets
        parts.append(box([-1.0, ya, zp + 0.6], [1.0, yb, zp + 2.6]))
    return union(parts)


def scene_engines():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    for x in (30.0, 70.0, 110.0):
        _place(s, hydrogen_engine(), "Sunflower Yellow", (RK_FIX, "Silver"), x, zd)
    return s


# ================================================================== 6. upper stage
US_R, US_L = 13.0, 52.0
US_AXIS = 16.4


def _upper_stage(half):
    """One half of a rocket upper stage lying in its cradle (axis on x, split at z = 0): the forward
    ring with its closure and lifting fittings, the tank barrel with its triangular stringers and
    frames, the aft skirt cone, and the handling rings."""
    keep = upper if half > 0 else lower
    sgz = 1.0 if half > 0 else -1.0
    R, L = US_R, US_L
    prof = [(0.0, 0.0), (0.0, R + 0.5), (2.0, R + 0.5), (2.0, R), (L - 6.0, R), (L, R - 2.0), (L, 0.0)]
    parts = [rev_x(prof, 192)]
    for k in range(24):                                                                # stringers
        th = 360.0 * (k + 0.5) / 24
        if math.sin(math.radians(th)) * sgz > 0.0:
            st = M.hull_points([(2.0, -0.4, R - 0.1), (2.0, 0.4, R - 0.1), (2.0, 0.0, R + 0.45),
                                (L - 6.0, -0.4, R - 0.1), (L - 6.0, 0.4, R - 0.1), (L - 6.0, 0.0, R + 0.45)])
            parts.append(radial(st, th))
    for x in (12.0, 24.0, 36.0):                                                       # frames, triangular bands
        parts.append(rev_x([(x - 0.8, 0.0), (x - 0.8, R - 0.1), (x, R + 0.7), (x + 0.8, R - 0.1), (x + 0.8, 0.0)], 192))
    for k in range(4):                                                                 # lifting fittings on the forward ring's face
        t = 2 * math.pi * k / 4 + math.pi / 4
        y, z = (R - 1.6) * math.cos(t), (R - 1.6) * math.sin(t)
        if z * sgz > 0.0:
            parts.append(boss_x(0.0, y, z, 1.2, -0.6, 24))
    parts.append(boss_x(0.0, 0.0, 0.0, 4.0, -0.4, 64))                                 # forward closure plate
    return keep(union(parts))


@solid
def us_upper():
    """The upper stage's upper half, lying on its joint face."""
    return _upper_stage(1)


@solid
def us_lower():
    """The upper stage's lower half, turned over onto its joint face."""
    return _upper_stage(-1).rotate([180, 0, 0])


@solid
def us_engine_cover():
    """The cover over the stage's engine, printed standing: a can with its strap bands, end cap and
    lifting lugs; it glues to the aft end."""
    R, H = 9.0, 13.0
    parts = [M.cylinder(H, R, R, 128)]
    for z in (2.5, 6.5, 10.5):
        parts.append(rev_z([(R - 0.05, z - 0.5), (R + 0.1, z - 0.5), (R + 0.45, z - 0.15), (R + 0.45, z + 0.5), (R - 0.05, z + 0.5)]))
    parts.append(M.cylinder(1.0, R, R - 1.0, 128).translate([0, 0, H - 0.01]))
    for sg in (-1.0, 1.0):
        lug = union([box([-0.5, sg * 4.0 - 1.0, H + 0.98], [0.5, sg * 4.0 + 1.0, H + 2.0]), cyl_x(-0.5, 0.5, sg * 4.0, H + 2.0, 1.0, 24)])
        parts.append(lug - cyl_x(-0.6, -0.25, sg * 4.0, H + 2.0, 0.42, 16) - cyl_x(0.25, 0.6, sg * 4.0, H + 2.0, 0.42, 16))
    return union(parts)


@solid
def us_saddle():
    """One of the upper stage's two cradle saddles."""
    return saddle(0.0, US_R, US_AXIS, 26.0, 2.4, 40.0, 2.6)


def scene_upperstage():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x0 = 30.0
    for x in (x0 + 8.0, x0 + US_L - 12.0):
        F._put(s, "Sunflower Yellow", us_saddle().translate([x, 0.0, zd]))
    for m in (_upper_stage(1), _upper_stage(-1)):
        F._put(s, "Silver", m.translate([x0, 0.0, zd + US_AXIS]))
    F._put(s, "Black", us_engine_cover().rotate([0, 90, 0]).translate([x0 + US_L, 0.0, zd + US_AXIS]))
    return s


# ================================================================== 7. payload fairing halves
PF_R, PF_HC, PF_HN = 14.0, 24.0, 26.0


def _ogive(R, Hn, w, z0, n=64):
    """The fairing's outer and cavity profiles [(r, z)]: a tangent ogive on the cylinder top at z0,
    rounded off at the tip; the cavity follows the wall at w and closes under a 45 degree cone where
    the wall leans further than that, so nothing inside overhangs."""
    rho = (R * R + Hn * Hn) / (2 * R)
    zs = np.linspace(0.0, Hn, n)
    ro = np.sqrt(np.maximum(rho * rho - zs * zs, 0.0)) + R - rho
    slope = zs / np.sqrt(np.maximum(rho * rho - zs * zs, 1e-9))
    ri = np.maximum(ro - w * np.sqrt(1 + slope * slope), 0.0)
    rc = ri.copy()
    for k in range(n - 2, -1, -1):
        rc[k] = min(ri[k], rc[k + 1] + (zs[k + 1] - zs[k]))
    keep = ro > 1.0
    outer = [(float(r), float(z0 + z)) for r, z in zip(ro[keep], zs[keep])]
    cav = [(float(r), float(z0 + z)) for r, z in zip(rc, zs) if r > 0.05]
    return outer, cav, rho


@solid
def fairing_half():
    """One payload fairing half standing on its fixture: the half shell (cylinder and tangent-ogive
    nose with its rounded tip), the separation rails along both split edges, the base ring, the ring
    frames inside (chamfered) and the cone bulkhead closing the nose, the acoustic vent door. Fixture
    yellow, the fairing white."""
    z0 = RK_FIX
    R, Hc, Hn = PF_R, PF_HC, PF_HN
    w = 1.0
    zc = z0 + Hc
    outer, cav, rho = _ogive(R, Hn, w, zc)
    parts = [box([-R - 3.0, -6.0, 0.0], [R + 3.0, R + 4.0, z0])]                                     # fixture plate
    for x in (-R - 3.0, R + 1.6):
        parts.append(box([x, -6.0, z0 - 0.01], [x + 1.4, R + 4.0, z0 + 1.2]))
    parts.append(box([-R - 3.0, -6.0, z0 - 0.01], [R + 3.0, -4.6, z0 + 1.2]))
    rt, ztip = outer[-1]
    out_prof = [(0.0, z0 - 0.01), (R, z0 - 0.01)] + outer + [(0.0, ztip)]
    cav_prof = [(0.0, z0 - 0.1), (R - w, z0 - 0.1), (R - w, zc)] + cav + [(0.0, cav[-1][1])]
    half = box([-50, 0.0, -1], [50, 50, 100])
    parts.append((rev_z(out_prof, 192) - rev_z(cav_prof, 192)) ^ half)
    parts.append(M.sphere(rt + 0.1, 32).translate([0, 0, ztip - 0.3]) ^ box([-5, 0.0, ztip - 1.0], [5, 5, 100]) ^ box([-5, -5, ztip - 0.3], [5, 5, 100]))
    parts.append(M.cylinder(0.3, rt, rt, 32).translate([0, 0, ztip - 0.31]) ^ half)
    edge = [(R, z0 - 0.01), (R, zc)] + outer
    edge_in = [(R - w - 0.6, z0 - 0.01), (R - w - 0.6, zc)] + [(max(r - w - 0.6, 0.0), z) for r, z in outer]
    for sgx in (-1.0, 1.0):                                                                        # separation rails
        for k in range(len(edge) - 1):
            (ra, za), (rb, zb) = edge[k], edge[k + 1]
            (qa, _), (qb, _) = edge_in[k], edge_in[k + 1]
            pts = [(sgx * r, y, z) for (r, z) in ((ra + 0.35, za), (qa, za), (rb + 0.35, zb), (qb, zb)) for y in (0.0, 1.2)]
            parts.append(M.hull_points(pts))
    parts.append(rev_z([(R - 0.05, z0 - 0.01), (R + 0.8, z0 - 0.01), (R + 0.8, z0 + 1.0), (R - 0.05, z0 + 1.85)], 192) ^ half)   # base ring
    for zf in (z0 + 8.0, z0 + 16.0):                                                               # ring frames inside
        fr = rev_z([(R - w + 0.05, zf - 1.2), (R - w - 1.2, zf), (R - w - 1.2, zf + 0.5), (R - w + 0.05, zf + 0.5)], 192)
        parts.append(fr ^ half)
    parts.append(box([-1.8, R - 0.3, z0 + 11.0], [1.8, R + 0.3, z0 + 14.4]))                      # acoustic vent door
    parts.append(box([-1.4, R + 0.29, z0 + 11.4], [1.4, R + 0.45, z0 + 14.0]) - box([-1.1, R + 0.2, z0 + 11.7], [1.1, R + 0.6, z0 + 12.2]))
    return union(parts)


def scene_fairing():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    fh = fairing_half()
    for x, rz in ((45.0, 0.0), (95.0, 180.0)):
        _place(s, fh, "Sunflower Yellow", (RK_FIX, "White"), x, zd, rz=rz)
    return s


# ================================================================== 9. tank dome and barrel section
TK_R = 16.0


@solid
def tank_dome():
    """A propellant tank dome standing on its fixture: the ellipsoidal dome with its gore welds, the
    thick Y-ring at its base, the manhole cover with its bolt circle on top and the fill and drain
    fitting. Fixture yellow, the dome bare aluminium."""
    z0 = RK_FIX
    R, Hd = TK_R, 11.0
    parts = [_fixture_ring(R + 2.0, 0.0)]
    prof = [(0.0, z0 - 0.01), (R + 0.6, z0 - 0.01), (R + 0.6, z0 + 2.0), (R, z0 + 2.4)]
    for i in range(1, 25):
        t = math.pi / 2 * i / 24
        prof.append((R * math.cos(t), z0 + 2.4 + Hd * math.sin(t)))
    parts.append(rev_z(prof, 192))
    for k in range(12):                                                                # gore welds
        t = math.degrees(2 * math.pi * k / 12)
        pts = []
        for i in range(0, 21, 4):
            a = math.pi / 2 * i / 24
            r, z = R * math.cos(a), z0 + 2.4 + Hd * math.sin(a)
            pts.append((r, z))
        for (ra, za), (rb, zb) in zip(pts, pts[1:]):
            seg = M.hull_points([(ra - 0.1, -0.25, za), (ra + 0.2, 0.0, za + 0.1), (ra - 0.1, 0.25, za),
                                 (rb - 0.1, -0.25, zb), (rb + 0.2, 0.0, zb + 0.1), (rb - 0.1, 0.25, zb)])
            parts.append(seg.rotate([0, 0, t]))
    ztop = z0 + 2.4 + Hd
    parts.append(M.cylinder(1.0, 4.4, 4.4, 64).translate([0, 0, ztop - 0.6]))          # manhole cover
    for k in range(16):
        t = 2 * math.pi * k / 16
        parts.append(bolt_z(3.8 * math.cos(t), 3.8 * math.sin(t), ztop + 0.4, 0.2, 0.2))
    a = math.radians(50.0)                                                             # fill and drain fitting
    r, z = R * math.cos(a), z0 + 2.4 + Hd * math.sin(a)
    parts.append(M.cylinder(2.6, 1.2, 1.2, 24).translate([r, 0.0, z - 0.4]))
    parts.append(M.cylinder(0.6, 1.2, 1.8, 24).translate([r, 0.0, z + 2.19]))
    parts.append(M.cylinder(0.3, 1.8, 1.8, 24).translate([r, 0.0, z + 2.78]))
    return union(parts)


@solid
def tank_barrel():
    """An orthogrid tank barrel section standing on its fixture: the skin, the grid of vertical ribs
    and chamfered horizontal ribs inside, the thick weld lands at both ends. Fixture yellow, the barrel
    bare aluminium."""
    z0 = RK_FIX
    R, H = TK_R, 18.0
    ri = R - 0.9
    parts = [_fixture_ring(R + 2.0, R - 5.0)]
    parts.append(M.cylinder(H, R, R, 192).translate([0, 0, z0 - 0.01]) - M.cylinder(H + 0.2, ri, ri, 192).translate([0, 0, z0 - 0.1]))
    for k in range(36):                                                                # vertical ribs
        t = math.degrees(2 * math.pi * k / 36)
        parts.append(box([ri - 0.8, -0.25, z0 - 0.01], [ri + 0.05, 0.25, z0 + H]).rotate([0, 0, t]))
    for zr in np.arange(z0 + 3.0, z0 + H - 2.0, 3.0):                                  # horizontal ribs, chamfered
        parts.append(rev_z([(ri + 0.05, zr - 0.8), (ri - 0.8, zr), (ri - 0.8, zr + 0.4), (ri + 0.05, zr + 0.4)], 192))
    parts.append(rev_z([(ri + 0.05, z0 - 0.01), (ri - 1.4, z0 - 0.01), (ri - 1.4, z0 + 1.2), (ri + 0.05, z0 + 2.65)], 192))   # weld lands
    parts.append(rev_z([(ri + 0.05, z0 + H - 2.6), (ri - 1.4, z0 + H - 1.15), (ri - 1.4, z0 + H), (ri + 0.05, z0 + H)], 192))
    return union(parts)


def scene_tank():
    L = ft(40.0)
    s = F._car(L, "car_oxide", W=ft(10.5))
    zd = F.deck()
    _place(s, tank_dome(), "Sunflower Yellow", (RK_FIX, "Silver"), 40.0, zd)
    _place(s, tank_barrel(), "Sunflower Yellow", (RK_FIX, "Silver"), 100.0, zd)
    return s


# ================================================================== 10. liquid hydrogen dewar (cryogenic tank container)
DW_L, DW_W, DW_H = ft(40.0), ft(8.0), ft(8.5)
DW_AX = 15.0                 # the vessel's axis above the container's bottom
DW_R = 12.4


def _dw_end(rear):
    """A container end frame at x = 0 (looking -x), drawn for the front: the corner castings with
    their apertures, the corner posts, the top and bottom rails, the diagonals to the head (none low at
    the rear, where the piping cabinet braces it) and the web plate behind them."""
    W, R = DW_W, DW_R
    zb, zt = -DW_AX, DW_H - DW_AX
    parts = [box([1.2, -W / 2 + 0.2, zb + 0.2], [2.4, W / 2 - 0.2, zt - 0.2])]                      # web plate
    for z0, z1, zc in ((zt - 2.3, zt - 0.2, zt - 3.3), (zb + 2.6, zb + 0.2, zb + 3.6)):             # top and bottom rails, the inner
        parts.append(M.hull_points([(x, y, z) for y in (-W / 2 + 0.2, W / 2 - 0.2)                 # edge chamfered into the web
                                    for (x, z) in ((0.2, z0), (0.2, z1), (2.4, z1), (2.4, zc), (1.2, zc))]))
    cuts = []
    for sy in (-1.0, 1.0):
        ya, yb = sorted((sy * (W / 2 - 2.2), sy * (W / 2 - 0.2)))
        parts.append(box([0.2, ya, zb + 0.2], [2.4, yb, zt - 0.2]))                                 # corner post
        for zc0, zc1 in ((zt - 1.8, zt), (zb, zb + 1.8)):                                         # corner castings
            ya, yb = sorted((sy * (W / 2 - 2.4), sy * W / 2))
            parts.append(box([0.0, ya, zc0], [2.4, yb, zc1]))
            yc, zc = sy * (W / 2 - 1.2), (zc0 + zc1) / 2
            cuts.append(box([-0.01, yc - 0.6, zc - 0.4], [0.5, yc + 0.6, zc + 0.4]))               # end aperture
            ys = sy * W / 2
            cuts.append(box([0.7, min(ys, ys - sy * 0.5), zc - 0.4], [1.7, max(ys, ys - sy * 0.5), zc + 0.4]).translate([0, sy * 0.01, 0]))
            zf = zc1 if zc1 > 0 else zc0                                                           # top or bottom aperture
            cuts.append(box([0.6, yc - 0.4, min(zf, zf - math.copysign(0.5, zf))], [1.8, yc + 0.4, max(zf, zf - math.copysign(0.5, zf))])
                        .translate([0, 0, math.copysign(0.01, zf)]))
        for sz in ((1.0,) if rear else (1.0, -1.0)):                                              # diagonals to the head
            cy, cz = sy * (W / 2 - 1.6), (zt - 1.8) if sz > 0 else (zb + 2.0)
            u = 0.0
            while math.hypot(cy - sy * u, cz - sz * u) > 6.6:
                u += 0.05
            py, pz = cy - sy * u, cz - sz * u
            ny, nz = -sz * 0.9 / math.sqrt(2), sy * 0.9 / math.sqrt(2)
            pts = [(x, y + s * ny, z + s * nz) for x in (0.2, 4.5) for (y, z) in ((cy, cz), (py, pz)) for s in (-1.0, 1.0)]
            parts.append(M.hull_points(pts))
    for sy in (-1.0, 1.0):                                                                         # rail bolts
        for yb in (4.0, 8.0):
            parts.append(bolt_x(0.2, sy * yb, zt - 1.25, -1, 0.25))
    return union(parts) - union(cuts)


def _dewar(half):
    """One half of a cryogenic tank container (axis on x, split at z = 0): the vacuum-jacketed vessel
    with its 2:1 heads and triangular girth rings, the end frames, the gritted walkway along the top,
    the relief valves and their header to the vent stack at the rear, the piping cabinet with its doors
    and louvres under the rear head, the vacuum pump-out port, the pressure-building line and the gauge
    box along the sides."""
    keep = upper if half > 0 else lower
    L, W, R = DW_L, DW_W, DW_R
    zb, zt = -DW_AX, DW_H - DW_AX
    a = R / 2
    xs, xe = 0.3 + a, L - 0.3 - a
    prof = [(0.3, 0.0)]
    for i in range(1, 25):
        t = math.pi / 2 * i / 24
        prof.append((xs - a * math.cos(t), R * math.sin(t)))
    for i in range(1, 25):
        t = math.pi / 2 * i / 24
        prof.append((xe + a * math.sin(t), R * math.cos(t)))
    parts = [rev_x(prof, 192)]
    for x in np.linspace(24.0, L - 24.0, 5):                                                       # girth rings
        parts.append(rev_x([(x - 0.7, 0.0), (x - 0.7, R - 0.1), (x, R + 0.6), (x + 0.7, R - 0.1), (x + 0.7, 0.0)], 192))
    parts.append(_dw_end(False))
    parts.append(_dw_end(True).mirror([1, 0, 0]).translate([L, 0, 0]))
    walk = box([2.3, -2.6, R - 0.6], [L - 2.3, 2.6, R + 0.45])                                     # walkway, gritted
    grit = union([box([x, -2.3, R + 0.15], [x + 0.4, 2.3, R + 0.5]) for x in np.arange(4.0, L - 4.0, 0.9)])
    parts.append(walk - grit)
    # ---- relief valves, their header and the vent stack at the rear
    yv, xst = 7.0, L - 6.5
    for xv in (xe - 6.0, xe - 3.0):
        parts.append(M.cylinder(3.5, 0.8, 0.8, 24).translate([xv, yv, 9.9]))
        parts.append(M.cylinder(0.4, 0.8, 0.45, 24).translate([xv, yv, 13.39]))
    parts.append(along_x(tear((yv, 12.2), 0.55, 24), xe - 6.0, xst))
    parts.append(M.cylinder(zt + 3.0 - 6.0, 1.0, 1.0, 32).translate([xst, yv, 6.0]))
    parts.append(M.cylinder(0.6, 1.0, 1.6, 32).translate([xst, yv, zt + 2.99]))
    parts.append(M.cylinder(0.5, 1.6, 1.6, 32).translate([xst, yv, zt + 3.58]))
    parts.append(box([xst + 0.8, yv - 0.6, zt - 1.6], [L - 2.3, yv + 0.6, zt - 0.6]))             # stack clamp to the frame
    # ---- piping cabinet under the rear head
    xc0, xc1 = xe, L - 1.2
    cab = box([xc0, -11.0, zb + 0.8], [xc1, 11.0, 0.0])
    cuts = []
    for y0, y1 in ((-10.4, -0.25), (0.25, 10.4)):                                                 # rear doors: outline, louvres
        for (ya, yb, za, zb2) in ((y0, y1, zb + 2.9, zb + 3.15), (y0, y1, -0.85, -0.6), (y0, y0 + 0.25, zb + 2.9, -0.6), (y1 - 0.25, y1, zb + 2.9, -0.6)):
            cuts.append(box([xc1 - 0.3, ya, za], [xc1 + 0.01, yb, zb2]))
        for zl in np.arange(-3.0, -1.0, 0.7):
            cuts.append(box([xc1 - 0.3, y0 + 1.2, zl], [xc1 + 0.01, y1 - 1.2, zl + 0.3]))
    for sy in (-1.0, 1.0):                                                                        # side louvres
        for zl in np.arange(zb + 3.0, zb + 7.0, 0.8):
            ya, yb = sorted((sy * 11.01, sy * 10.7))
            cuts.append(box([xc0 + 1.0, ya, zl], [xc1 - 1.6, yb, zl + 0.3]))
    parts.append(cab - union(cuts))
    for yh in (-0.9, 0.9):                                                                        # door handles
        parts.append(box([xc1 - 0.01, yh - 0.2, -6.0], [xc1 + 0.3, yh + 0.2, -4.0]))
    # ---- along the sides, on the joint
    parts.append(cyl_y(R - 0.5, R + 1.0, 26.0, 0.0, 1.5, 48))                                       # vacuum pump-out port
    parts.append(cyl_y(R + 0.99, R + 1.4, 26.0, 0.0, 1.9, 48))
    for k in range(6):
        t = 2 * math.pi * (k + 0.5) / 6
        parts.append(bolt_y(26.0 + 1.6 * math.cos(t), R + 1.4, 1.6 * math.sin(t), 1, 0.2))
    parts.append(cyl_x(30.0, 118.0, R + 0.3, 0.0, 0.6, 24))                                        # pressure-building line
    for x in (30.3, 58.5, 81.5, 104.5, 117.7):
        parts.append(cyl_x(x - 0.3, x + 0.3, R + 0.3, 0.0, 0.95, 24))
    parts.append(box([100.0, -R - 1.2, -2.5], [106.0, -R + 1.0, 2.5]))                              # gauge box
    parts.append(box([100.6, -R - 1.4, -1.9], [105.4, -R - 1.19, 1.9]) - box([101.2, -R - 1.5, -1.3], [104.8, -R - 1.3, 1.3]))
    return keep(union(parts))


@solid
def dewar_upper():
    """The container's upper half, lying on its joint face."""
    return _dewar(1)


@solid
def dewar_lower():
    """The container's lower half, turned over onto its joint face."""
    return _dewar(-1).rotate([180, 0, 0])


@solid
def dw_bolster():
    """A container bolster across the car: the beam with its flanges, the end plates and the twistlock
    cones the corner castings sit over."""
    W = DW_W
    parts = [box([-1.6, -W / 2 - 1.0, 0.0], [1.6, W / 2 + 1.0, 1.8])]
    parts[0] = parts[0] - box([-1.7, -W / 2 + 0.4, 0.4], [-1.3, W / 2 - 0.4, 1.4]) - box([1.3, -W / 2 + 0.4, 0.4], [1.7, W / 2 - 0.4, 1.4])
    for sy in (-1.0, 1.0):
        yc = sy * (W / 2 - 1.2)
        parts.append(M.hull_points([(x, y, 1.79) for x in (-0.5, 0.5) for y in (yc - 0.3, yc + 0.3)] +
                                   [(x, y, 2.24) for x in (-0.25, 0.25) for y in (yc - 0.15, yc + 0.15)]))
    return union(parts)


def scene_dewar():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x0 = L / 2 - DW_L / 2
    for x in (x0 + 1.2, x0 + DW_L - 1.2):
        F._put(s, "Black", dw_bolster().translate([x, 0.0, zd]))
    for m in (_dewar(1), _dewar(-1)):
        F._put(s, "White", m.translate([x0, 0.0, zd + 1.8 + DW_AX]))
    return s


# ================================================================== 11. helium tube bank
HT_R, HT_P = 4.0, 8.4        # tube radius, pitch
HT_BASE = 1.2                # the black deck below, the bank above


@solid
def tube_bank():
    """A bank of nine high-pressure gas tubes: the tubes (teardrop undersides nest each on the one
    below) through five bulkheads with their flanges, clamp collars and corner castings, the tubes'
    domed front ends with their neck plugs, the deck with its channel side rails, and the rear valve
    cabinet with doors, louvres, gauges, the fill connections on its side and the relief vents on its
    roof. Black deck, the bank above."""
    L, W = ft(40.0), ft(8.0)
    R, P = HT_R, HT_P
    zc = [HT_BASE + R + P * i for i in range(3)]
    yc = [-P, 0.0, P]
    H = zc[-1] + R + 1.4
    xf, xr = 4.0, L - 10.0                                                                         # tubes' front ends, the cabinet's front
    parts = [box([0.0, -W / 2, 0.0], [L, W / 2, HT_BASE])]                                          # deck
    for sy in (-1.0, 1.0):                                                                         # channel side rails
        ya, yb = sorted((sy * (W / 2 - 1.2), sy * W / 2))
        parts.append(box([xf, ya, HT_BASE - 0.01], [xr, yb, 3.4]))
    for sy in (-1.0, 1.0):
        ya, yb = sorted((sy * (W / 2 + 0.01), sy * (W / 2 - 0.4)))
        cuts0 = box([xf + 2.0, ya, 1.7], [xr, yb, 2.9])
        parts[-2 if sy < 0 else -1] = parts[-2 if sy < 0 else -1] - cuts0
    tubes = []
    for z in zc:
        for y in yc:
            tubes.append(along_x(tear((y, z), R, 72), xf, xr + 1.0))
            tubes.append(_head(xf + 0.005, -1, z, R, 3.2).translate([0, y, 0]))
            tubes.append(along_x(tear((y, z), 1.1, 24), 0.4, xf - 2.9))                                # neck and plug
            tubes.append(along_x(tear((y, z), 1.45, 32), 0.0, 0.45))
    parts.append(union(tubes) ^ box([-1, -50, 0.0], [L + 1, 50, 100]))
    cuts = []
    for xb in (xf, 37.0, 70.0, 103.0):                                                              # bulkheads
        x0, x1 = xb, xb + 2.0
        parts.append(box([x0, -W / 2, HT_BASE - 0.01], [x1, W / 2, H]))
        for xface, d in ((x0, -1.0), (x1, 1.0)):
            xa, xb2 = sorted((xface, xface + d * 0.4))
            band = box([xa, -W / 2, HT_BASE], [xb2, W / 2, H]) - box([xa - 0.1, -W / 2 + 1.0, HT_BASE + 1.0], [xb2 + 0.1, W / 2 - 1.0, H - 1.0])
            parts.append(band)
            for z in zc:
                for y in yc:
                    col = cyl_x(xa, xb2, y, z, R + 0.6, 64) - cyl_x(xa - 0.1, xb2 + 0.1, y, z, R - 0.1, 64)
                    parts.append(col)
                    for t in (0.25, 0.75, 1.25, 1.75):
                        parts.append(bolt_x(xface + d * 0.4, y + (R + 0.3) * math.cos(t * math.pi), z + (R + 0.3) * math.sin(t * math.pi), d, 0.18))
        for sy in (-1.0, 1.0):                                                                     # corner castings (top)
            ya, yb = sorted((sy * (W / 2 - 2.4), sy * (W / 2 + 0.2)))
            parts.append(box([x0 - 0.2, ya, H - 1.8], [x1 + 0.2, yb, H + 0.2]))
            ycs = sy * (W / 2 - 1.2)
            cuts.append(box([x0 + 0.2, ycs - 0.4, H - 0.31], [x1 - 0.2, ycs + 0.4, H + 0.21]))
            ys = sy * (W / 2 + 0.2)
            cuts.append(box([x0 + 0.3, min(ys, ys - sy * 0.5) - 0.01, H - 1.3], [x1 - 0.3, max(ys, ys - sy * 0.5) + 0.01, H - 0.5]))
    # ---- rear valve cabinet
    xc1 = L
    parts.append(box([xr, -W / 2, HT_BASE - 0.01], [xc1, W / 2, H]))
    parts.append(box([xr - 0.2, -W / 2 - 0.2, H - 0.01], [xc1 + 0.2, W / 2 + 0.2, H + 0.4]) - box([xr + 1.0, -W / 2 + 1.0, H + 0.2], [xc1 - 1.0, W / 2 - 1.0, H + 0.5]))
    for y0, y1 in ((-W / 2 + 1.0, -0.25), (0.25, W / 2 - 1.0)):                                   # rear doors
        for (ya, yb, za, zb2) in ((y0, y1, HT_BASE + 1.0, HT_BASE + 1.3), (y0, y1, H - 1.3, H - 1.0), (y0, y0 + 0.3, HT_BASE + 1.0, H - 1.0), (y1 - 0.3, y1, HT_BASE + 1.0, H - 1.0)):
            cuts.append(box([xc1 - 0.3, ya, za], [xc1 + 0.01, yb, zb2]))
        for zl in np.arange(H - 6.0, H - 2.0, 0.8):
            cuts.append(box([xc1 - 0.3, y0 + 1.4, zl], [xc1 + 0.01, y1 - 1.4, zl + 0.35]))
    for yh in (-0.9, 0.9):
        parts.append(box([xc1 - 0.01, yh - 0.2, H / 2 - 1.5], [xc1 + 0.3, yh + 0.2, H / 2 + 1.5]))
        for zh in (HT_BASE + 4.0, H - 4.0):                                                        # hinges
            parts.append(box([xc1 - 0.01, math.copysign(W / 2 - 1.6, yh) - 0.3, zh - 0.8], [xc1 + 0.3, math.copysign(W / 2 - 1.6, yh) + 0.3, zh + 0.8]))
    for yg in (-5.0, 5.0):                                                                         # gauges on the rear
        parts.append(boss_x(xc1, yg, H - 9.0, 1.0, 0.5, 32))
    for sy in (-1.0, 1.0):                                                                         # fill connections on the side
        ya, yb = sorted((sy * (W / 2 + 0.01), sy * (W / 2 - 0.4)))
        cuts.append(box([xr + 1.5, ya, HT_BASE + 3.0], [L - 1.5, yb, H - 3.0]))
    parts_side = []
    for sy in (-1.0, 1.0):
        ys = sy * (W / 2 - 0.4)
        for i, zf in enumerate((HT_BASE + 6.0, HT_BASE + 13.0, HT_BASE + 20.0)):
            xv = xr + 4.5
            parts_side.append(boss_y(xv, ys, zf, 1.4, sy * 0.8, 32))
            parts_side.append(boss_y(xv, ys + sy * 0.79, zf, 0.9, sy * 0.7, 24))
    for sy in (-1.0, 1.0):                                                                         # relief vents on the roof
        for xv in (xr + 3.0, L - 3.0):
            parts.append(M.cylinder(2.2, 0.7, 0.7, 24).translate([xv, sy * 5.0, H + 0.19]))
            parts.append(M.cylinder(0.4, 0.7, 1.0, 24).translate([xv, sy * 5.0, H + 2.38]))
    m = union(parts) - union(cuts)
    return union([m] + parts_side)


def scene_tubebank():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, tube_bank(), "Black", (HT_BASE, "Light Gray"), L / 2, zd)
    return s


# ================================================================== 12. launch tower module and umbilical swing arm
LT_S, LT_H, LT_BAY = 34.0, 54.0, 18.0


def _bar(p, q, w, d, axis):
    """A straight member from p to q (points in the face plane, (u, z)) of width w in that plane and depth
    d out of it; ``axis`` places the face: ('x', y0) for a face along x at y0..y0+d, ('y', x0) likewise."""
    (u0, z0), (u1, z1) = p, q
    du, dz = u1 - u0, z1 - z0
    n = math.hypot(du, dz)
    nu, nz = -dz / n * w / 2, du / n * w / 2
    kind, c = axis
    pts = []
    for (u, z) in ((u0 + nu, z0 + nz), (u0 - nu, z0 - nz), (u1 + nu, z1 + nz), (u1 - nu, z1 - nz)):
        for t in (c, c + d):
            pts.append((u, t, z) if kind == "x" else (t, u, z))
    return M.hull_points(pts)


@solid
def tower_module():
    """A launch tower module standing upright: the four legs on their base plates, girts at each level,
    chevron braces under every girt's middle and knee braces at the legs (so no girt spans more than
    11 mm), gusset plates at the nodes, the lifting lugs on the legs' tops, the pipe riser with its
    clamps and the cable tray riser inside."""
    S, H, B = LT_S, LT_H, LT_BAY
    h = S / 2
    lw, gw, gd = 2.0, 1.4, 1.2                     # leg size, girt height, member depth
    levels = [0.0, B, 2 * B, H - gw]
    parts = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            xa, xb = sorted((sx * h, sx * (h - lw)))
            ya, yb = sorted((sy * h, sy * (h - lw)))
            parts.append(box([xa, ya, 0.0], [xb, yb, H]))                                           # leg
            xa, xb = sorted((sx * (h + 0.5), sx * (h - lw - 0.5)))
            ya, yb = sorted((sy * (h + 0.5), sy * (h - lw - 0.5)))
            parts.append(box([xa, ya, 0.0], [xb, yb, 0.6]))                                         # base plate
            for bx, by in ((sx * (h + 0.1), sy * (h - lw / 2)), (sx * (h - lw / 2), sy * (h + 0.1))):
                parts.append(bolt_z(bx, by, 0.6, 0.22, 0.25))
            lug = box([sx * (h - lw / 2) - 0.6, sy * (h - lw / 2) - 1.2, H - 0.01], [sx * (h - lw / 2) + 0.6, sy * (h - lw / 2) + 1.2, H + 2.4])
            eye = cyl_x(sx * (h - lw / 2) - 0.7, sx * (h - lw / 2) - 0.2, sy * (h - lw / 2), H + 1.4, 0.55, 20)
            eye2 = cyl_x(sx * (h - lw / 2) + 0.2, sx * (h - lw / 2) + 0.7, sy * (h - lw / 2), H + 1.4, 0.55, 20)
            parts.append(lug - eye - eye2)                                                          # lifting lug, sunk eyes
    for face in (("x", -h), ("x", h - gd), ("y", -h), ("y", h - gd)):
        for k, zl in enumerate(levels):
            parts.append(_bar((-h + lw / 2, zl + gw / 2), (h - lw / 2, zl + gw / 2), gw, gd, face))   # girt
            if k == 0:
                continue
            z0 = levels[k - 1] + gw
            parts.append(_bar((-h + lw * 0.8, z0), (0.0, zl + 0.2), 1.2, gd, face))                # chevron
            parts.append(_bar((h - lw * 0.8, z0), (0.0, zl + 0.2), 1.2, gd, face))
            for su in (-1.0, 1.0):                                                                  # knee braces
                parts.append(_bar((su * (h - lw), zl - 4.6), (su * (h - lw - 4.8), zl + 0.2), 1.0, gd, face))
        kind, c = face
        out = c - 0.3 if c < 0 else c + gd
        plates = []
        for zl in levels:                                                                           # gusset plates: on the legs,
            za, zb = max(zl - 0.8, 0.0), min(zl + gw + 0.8, H)                                      # stepped onto the girts
            for su in (-1.0, 1.0):
                ua, ub = sorted((su * (h - 0.2), su * (h - lw)))
                plates.append((ua, ub, za, zb))
                ua, ub = sorted((su * (h - lw + 0.01), su * (h - lw - 1.6)))
                plates.append((ua, ub, zl, zl + gw))
            plates.append((-1.2, 1.2, max(zl - 0.4, 0.0), zb))
        for ua, ub, za, zb in plates:
            if kind == "x":
                parts.append(box([ua, out, za], [ub, out + 0.3, zb]))
            else:
                parts.append(box([out, ua, za], [out + 0.3, ub, zb]))
    for k, xp in enumerate((-7.0, -4.6, -2.2)):                                                     # pipe riser
        r = (0.9, 0.8, 0.7)[k]
        parts.append(M.cylinder(H - 1.0, r, r, 32).translate([xp, h - gd - 2.4, 0.0]))
    for zl in levels[1:]:                                                                           # riser clamps: a bar on the
        parts.append(box([-8.0, h - gd - 2.8, zl], [-1.4, h - gd - 2.0, zl + 0.8]))                  # pipes, struts to the girt
        for xs_ in (-7.0, -2.2):
            parts.append(box([xs_ - 0.4, h - gd - 2.8, zl], [xs_ + 0.4, h - gd + 0.01, zl + 0.8]))
    parts.append(box([4.0, h - gd - 0.6, 0.0], [10.0, h - gd + 0.01, H - 1.0]))                      # cable tray riser
    parts.append(box([4.0, h - gd - 2.2, 0.0], [4.6, h - gd - 0.59, H - 1.0]))
    parts.append(box([9.4, h - gd - 2.2, 0.0], [10.0, h - gd - 0.59, H - 1.0]))
    return union(parts)


SA_L, SA_D = 100.0, 16.0     # swing arm length and depth
SA_T = 2.4                   # its thickness lying flat: the hoses above in black


@solid
def swing_arm():
    """The umbilical swing arm lying on its side: a Warren truss with its verticals and gussets, the
    hose tray along the top chord with three hoses (black above), the hinge column at the root with its
    knuckles, and the umbilical carrier plate at the tip with its connector plates."""
    L, D, T = SA_L, SA_D, SA_T
    parts = [box([4.0, 0.0, 0.0], [L - 4.0, 1.8, T]), box([4.0, D - 4.0, 0.0], [L - 4.0, D, T])]       # bottom chord, hose tray
    n = 8
    xs = np.linspace(6.0, L - 6.0, n + 1)
    for i, x in enumerate(xs):
        parts.append(box([x - 0.6, 1.0, 0.0], [x + 0.6, D - 3.0, T]))                                  # verticals
        if i < n:
            a, b = (x, 1.8), (xs[i + 1], D - 4.0)
            if i % 2:
                a, b = (x, D - 4.0), (xs[i + 1], 1.8)
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy)
            ny, nx = dx / ln * 0.6, -dy / ln * 0.6
            parts.append(M.hull_points([(px + s * nx, py + s * ny, z) for (px, py) in (a, b) for s in (-1.0, 1.0) for z in (0.0, T)]))
    parts.append(box([0.0, -2.0, 0.0], [5.0, D + 2.0, T]))                                           # hinge column
    for yk in (-1.0, D / 2 - 1.5, D - 2.0):                                                          # hinge knuckles and pins
        parts.append(box([-2.4, yk, 0.0], [0.01, yk + 3.0, T]))
        parts.append(M.cylinder(T, 1.0, 1.0, 24).translate([-1.2, yk + 1.5, 0.0]) - M.cylinder(0.5, 0.45, 0.45, 16).translate([-1.2, yk + 1.5, T - 0.4]))
    parts.append(box([L - 4.5, -1.5, 0.0], [L, D + 1.5, T]))                                         # umbilical carrier plate
    for yc in (1.5, 5.5, 9.5, 13.5):                                                                 # connector plates (black)
        parts.append(M.cylinder(0.81, 1.3, 1.3, 32).translate([L - 2.25, yc, T - 0.01]))
        for t in range(4):
            a = math.pi / 2 * t + math.pi / 4
            parts.append(bolt_z(L - 2.25 + 1.0 * math.cos(a), yc + 1.0 * math.sin(a), T + 0.8, 0.16, 0.2))
    for yh in (D - 3.3, D - 2.0, D - 0.7):                                                          # hoses in the tray
        hose = along_x(CS.circle(0.62, 24).translate((yh, T + 0.3)) ^ CS.square((10.0, 10.0)).translate((yh - 5.0, T - 0.01)), 4.5, L - 4.5)
        parts.append(hose)
    return union(parts)


@solid
def sa_dunnage():
    """A timber under the swing arm."""
    return box([-1.6, -11.0, 0.0], [1.6, 11.0, 2.4]) - box([-1.7, -9.0, 1.9], [1.7, -8.4, 2.5]) - box([-1.7, 8.4, 1.9], [1.7, 9.0, 2.5])


def scene_tower():
    L = ft(50.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    F._put(s, "Red", tower_module().translate([4.0 + LT_S / 2, 0.0, zd]))
    xa = 52.0
    for x in (xa + 12.0, xa + 50.0, xa + 88.0):
        F._put(s, "Cocoa Brown", sa_dunnage().translate([x, 0.0, zd]))
    arm = swing_arm()
    lo, hi = SA_T, SA_T + 2.0
    F._put(s, "Light Gray", (arm ^ box([-50, -50, -1], [200, 50, lo])).translate([xa, -SA_D / 2, zd + 2.4]))
    F._put(s, "Black", (arm ^ box([-50, -50, lo], [200, 50, hi])).translate([xa, -SA_D / 2, zd + 2.4]))
    return s


# ================================================================== 13. crawler tread shoes and rollers
CT_PAL = 2.4                 # the pallet below, the steel above


def _pallet(L, W, h=CT_PAL, runners=3):
    """A pallet: runners along x, deck boards across them."""
    parts = []
    for y in np.linspace(-W / 2 + 0.9, W / 2 - 0.9, runners):
        parts.append(box([0.0, y - 0.9, 0.0], [L, y + 0.9, h - 0.8]))
    nb = max(int(L // 3.4), 2)
    for x in np.linspace(0.0, L - 2.4, nb):
        parts.append(box([x, -W / 2, h - 0.81], [x + 2.4, W / 2, h]))
    return union(parts)


def _shoe(y0, z0):
    """A crawler tread shoe lying grousers-up along x (26 long, 5.2 wide, centred on y0, base z0): the
    cast body, the grouser with its 45 degree flanks and the low side lugs, the hinge knuckles along
    both edges (teardrop undersides, staggered) with their pin bores, the cored pockets in the ends."""
    Ls, Ws, Hs = 26.0, 5.2, 3.0
    parts = [box([0.0, y0 - Ws / 2, z0], [Ls, y0 + Ws / 2, z0 + Hs])]
    parts.append(along_x(poly([(y0 - 1.4, z0 + Hs - 0.01), (y0 + 1.4, z0 + Hs - 0.01), (y0 + 0.6, z0 + Hs + 0.8), (y0 - 0.6, z0 + Hs + 0.8)]), 0.6, Ls - 0.6))
    for sy in (-1.0, 1.0):
        parts.append(along_x(poly([(y0 + sy * 1.8, z0 + Hs - 0.01), (y0 + sy * 2.5, z0 + Hs - 0.01), (y0 + sy * 2.5, z0 + Hs + 0.3), (y0 + sy * 2.1, z0 + Hs + 0.3)]), 1.0, Ls - 1.0))
    cuts = []
    for k in range(8):                                                                              # knuckles, staggered
        xa = 0.4 + k * 3.2
        sy = 1.0 if k % 2 else -1.0
        yk = y0 + sy * (Ws / 2 + 0.2)
        kn = along_x(tear((yk, z0 + 1.5), 1.2, 24), xa, xa + 2.9) ^ box([-1, -100, z0], [30, 100, 100])
        parts.append(kn)
        cuts.append(cyl_x(xa - 0.01, xa + 0.4, yk, z0 + 1.5, 0.5, 16))
        cuts.append(cyl_x(xa + 2.5, xa + 2.91, yk, z0 + 1.5, 0.5, 16))
    for xe in (-0.01, Ls - 0.5):                                                                     # cored pockets in the ends
        cuts.append(box([xe, y0 - 1.6, z0 + 0.8], [xe + 0.51, y0 + 1.6, z0 + 2.2]))
    return union(parts) - union(cuts)


@solid
def shoe_pallet():
    """Two crawler tread shoes on a pallet with their steel bands. Pallet brown, the shoes steel."""
    L, W = 28.0, 15.0
    z0 = CT_PAL
    parts = [_pallet(L, W)]
    for y in (-3.6, 3.6):
        parts.append(_shoe(y, z0).translate([1.0, 0, 0]))
    for xb in (6.0, 22.0):                                                                           # steel bands
        parts.append(box([xb - 0.3, -W / 2 - 0.15, z0 - 0.01], [xb + 0.3, W / 2 + 0.15, z0 + 3.15]))
        parts.append(box([xb - 0.3, -W / 2 - 0.15, 0.0], [xb + 0.3, -W / 2 + 0.01, z0]))
        parts.append(box([xb - 0.3, W / 2 - 0.01, 0.0], [xb + 0.3, W / 2 + 0.15, z0]))
    return union(parts)


@solid
def roller_pallet():
    """Four crawler track rollers lying on a pallet: the tread, the 45 degree chamfered flange, the hub
    with its bolt circle and the sunk bore, the grease fitting. Pallet brown, the rollers steel."""
    L, W = 19.0, 19.0
    z0 = CT_PAL
    parts = [_pallet(L, W)]
    for xc in (L / 2 - 4.7, L / 2 + 4.7):
        for yc in (-4.7, 4.7):
            parts.append(M.cylinder(0.8, 4.2, 4.2, 64).translate([xc, yc, z0 - 0.01]))               # flange
            parts.append(M.cylinder(0.8, 4.2, 3.4, 64).translate([xc, yc, z0 + 0.78]))
            parts.append(M.cylinder(3.0, 3.4, 3.4, 64).translate([xc, yc, z0 + 1.5]))               # tread
            parts.append(M.cylinder(0.6, 1.8, 1.8, 48).translate([xc, yc, z0 + 4.49]))              # hub
            for t in range(6):
                a = 2 * math.pi * t / 6
                parts.append(bolt_z(xc + 1.35 * math.cos(a), yc + 1.35 * math.sin(a), z0 + 5.09, 0.18, 0.22))
            parts.append(M.cylinder(0.5, 0.3, 0.3, 12).translate([xc + 2.5, yc, z0 + 4.49]))
    m = union(parts)
    for xc in (L / 2 - 4.7, L / 2 + 4.7):
        for yc in (-4.7, 4.7):
            m = m - M.cylinder(0.6, 0.7, 0.7, 24).translate([xc, yc, z0 + 4.6])
    return m


def scene_treads():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    sp = shoe_pallet().rotate([0, 0, 90])
    for x in (12.0, 30.0, 48.0, 66.0, 84.0):
        _place(s, sp, "Cocoa Brown", (CT_PAL, "Iron Gray Metallic"), x, zd)
    _place(s, roller_pallet(), "Cocoa Brown", (CT_PAL, "Iron Gray Metallic"), 112.0, zd)
    return s


# ================================================================== 14. launch pad flame deflector
FD_BASE = 5.6                # black wheel frame below, the deflector above
FD_X, FD_Y, FD_Z = 40.0, 16.0, 30.0
FD_Z0 = 6.4                  # the flame surfaces' lips


def _fd_curve(n=48):
    """The deflector's section [(x, z)]: two concave flame surfaces rising from the ends to the ridge."""
    pts = []
    for i in range(n + 1):
        t = i / n
        pts.append((FD_X * (1 - t), FD_Z0 + (FD_Z - FD_Z0) * t * t))
    return pts


@solid
def flame_deflector():
    """A flame deflector for the pad's flame trench, standing on its wheel frame: the two concave flame
    surfaces with their refractory panel joints, the rounded ridge with its spray bar, the deluge
    headers and nozzles along both lower lips, the raised edge angles, the end walls with their ribbed
    frames, the wheel trucks and the lifting lugs. Black frame below, the deflector above."""
    X, Y = FD_X, FD_Y
    right = _fd_curve()
    sec_pts = [(-X, 0.0), (X, 0.0)] + right[:-1] + [(-x, z) for (x, z) in reversed(right)]
    sec = poly(sec_pts)
    body = along_y(sec, -Y, Y)
    cuts = []
    band = sec - sec.offset(-0.3, JoinType.Miter)
    band = band ^ CS.square((2 * X - 3.0, FD_Z)).translate((-X + 1.5, FD_Z0 + 0.4))
    for yg in (-10.8, -5.4, 0.0, 5.4, 10.8):                                                         # panel joints across
        cuts.append(along_y(band, yg - 0.15, yg + 0.15))
    for xa, za in right[3:-2:4]:                                                                     # panel joints along
        for sgx in (-1.0, 1.0):
            cuts.append(cyl_y(-Y + 0.8, Y - 0.8, sgx * xa, za, 0.22, 12))
    parts = [body - union(cuts)]
    lip = (sec.offset(0.5, JoinType.Miter) - sec) ^ CS.square((2 * X + 0.2, FD_Z + 2.0)).translate((-X - 0.1, FD_Z0))
    for ya, yb in ((-Y, -Y + 0.6), (Y - 0.6, Y)):                                                    # edge angles
        parts.append(along_y(lip, ya, yb))
    parts.append(along_y(tear((0.0, FD_Z + 0.2), 0.9, 32), -Y + 1.0, Y - 1.0))                         # ridge spray bar
    for sgx in (-1.0, 1.0):                                                                          # deluge headers and nozzles
        xh = sgx * (X - 2.2)
        zh = FD_Z0 + (FD_Z - FD_Z0) * (2.2 / X) ** 2 + 0.9
        parts.append(along_y(tear((xh, zh), 0.9, 32), -Y + 0.8, Y - 0.8))
        for yn in np.arange(-Y + 2.0, Y - 1.5, 2.4):
            parts.append(M.cylinder(0.7, 0.4, 0.4, 16).translate([xh, yn, zh + 0.6]))
    for sy in (-1.0, 1.0):                                                                           # end walls: ribbed frames
        yf = sy * Y
        ya, yb = sorted((yf, yf - sy * 0.5))
        for xr in np.arange(-X + 6.0, X - 4.0, 6.0):
            ztop = FD_Z0 + (FD_Z - FD_Z0) * (1 - abs(xr) / X) ** 2 - 1.2
            if ztop > FD_BASE + 2.0:
                cuts2 = box([xr + 0.6, ya - 0.01, FD_BASE + 1.0], [xr + 5.4, yb + 0.01, max(FD_BASE + 1.2, ztop - 0.3)])
                parts[0] = parts[0] - (cuts2 ^ along_y(sec.offset(-1.0, JoinType.Miter), -Y - 1, Y + 1))
        for sgx in (-1.0, 1.0):                                                                      # wheel trucks
            xw = sgx * (X - 8.0)
            for dxw in (-2.8, 2.8):
                parts.append(boss_y(xw + dxw, yf, 3.15, 2.2, sy * 0.9, 40))
                parts.append(boss_y(xw + dxw, yf + sy * 0.89, 3.15, 0.8, sy * 0.5, 20))
            ya2, yb2 = sorted((yf, yf + sy * 0.6))
            parts.append(box([xw - 5.6, ya2, 4.4], [xw + 5.6, yb2, 5.4]))
    for sy in (-1.0, 1.0):
        yl = sy * (Y - 2.2)
        lug = box([-1.4, yl - 0.6, FD_Z - 3.0], [1.4, yl + 0.6, FD_Z + 2.6])
        eye = cyl_y(yl - 0.7, yl - 0.25, 0.0, FD_Z + 1.4, 0.55, 20) + cyl_y(yl + 0.25, yl + 0.7, 0.0, FD_Z + 1.4, 0.55, 20)
        parts.append(lug - eye)
    return union(parts)


@solid
def brick_pallet():
    """A pallet of refractory bricks for the flame trench: the courses in running bond on every face,
    two steel bands round them. Pallet brown, the bricks tan."""
    L, W, H = 16.0, 14.0, 9.0
    z0 = CT_PAL
    m = union([_pallet(L, W), box([0.4, -W / 2 + 0.4, z0 - 0.01], [L - 0.4, W / 2 - 0.4, z0 + H])])
    cuts = []
    for k, zc in enumerate(np.arange(z0 + 1.5, z0 + H - 0.2, 1.5)):                                  # course joints
        cuts.append(box([0.2, -W / 2 + 0.2, zc - 0.1], [L - 0.2, W / 2 - 0.2, zc + 0.1]) - box([0.6, -W / 2 + 0.6, zc - 0.2], [L - 0.6, W / 2 - 0.6, zc + 0.2]))
        off = 1.5 if k % 2 else 0.0
        for x in np.arange(0.4 + 1.5 + off, L - 0.6, 3.0):                                           # head joints on the sides
            for ya, yb in ((-W / 2 + 0.2, -W / 2 + 0.6), (W / 2 - 0.6, W / 2 - 0.2)):
                cuts.append(box([x - 0.1, ya, zc - 1.5], [x + 0.1, yb, zc]))
    for x in np.arange(3.4, L - 0.6, 3.0):                                                           # top joints
        cuts.append(box([x - 0.1, -W / 2 + 0.4, z0 + H - 0.2], [x + 0.1, W / 2 - 0.4, z0 + H + 0.01]))
    for y in np.arange(-W / 2 + 1.9, W / 2 - 0.4, 1.5):
        cuts.append(box([0.4, y - 0.1, z0 + H - 0.2], [L - 0.4, y + 0.1, z0 + H + 0.01]))
    m = m - union(cuts)
    bands = []
    for xb in (4.0, L - 4.0):
        bands.append(box([xb - 0.3, -W / 2 + 0.25, z0 - 0.01], [xb + 0.3, W / 2 - 0.25, z0 + H + 0.15]))
    return union([m] + bands)


def scene_deflector():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, flame_deflector(), "Black", (FD_BASE, "Gray"), 52.0, zd)
    for x in (108.0, 126.0):
        _place(s, brick_pallet().rotate([0, 0, 90]), "Cocoa Brown", (CT_PAL, "Desert Tan"), x, zd)
    return s


# ================================================================== 15. satellite shipping container
SC_SKID = 3.0                # blue skid below, the white container above


@solid
def sat_container():
    """An environmental shipping container for a satellite: the skid with its forklift tunnels and tie-
    down rings, the base tub with its vertical ribs, the bolted flange joint (chamfered underneath), the
    cover with its ribs and curved roof, the cover's lifting lugs, the environmental control unit on one
    end (louvres, fan grille), the instrument box, purge fittings and humidity indicator on the other,
    placards along the sides. Blue skid, the container white."""
    L, W, H = 96.0, 32.0, 34.0
    z0, zf = SC_SKID, 12.0
    rr = 70.0
    parts = [box([0.0, -W / 2, 0.0], [L + 7.0, W / 2, z0])]
    cuts = []
    for xt in (L / 2 - 20.0, L / 2 + 14.0):                                                          # forklift tunnels
        cuts.append(box([xt, -W / 2 - 1, -0.01], [xt + 6.0, W / 2 + 1, 1.8]))
    roof = [(y, H - rr + math.sqrt(rr * rr - y * y)) for y in np.linspace(W / 2 - 1.0, -W / 2 + 1.0, 33)]
    sec = poly([(-W / 2 + 1.0, z0 - 0.01), (W / 2 - 1.0, z0 - 0.01)] + roof)
    parts.append(along_x(sec, 1.0, L - 1.0))
    parts.append(M.hull_points([(x, y, z) for x in (1.0, L - 1.0) for y in (-W / 2 + 1.0, W / 2 - 1.0) for z in (zf - 0.6,)] +
                               [(x, y, z) for x in (0.4, L - 0.4) for y in (-W / 2 + 0.4, W / 2 - 0.4) for z in (zf, zf + 0.8)]))   # flange joint
    for x in np.arange(3.0, L - 2.0, 4.0):                                                           # flange bolts
        for sy in (-1.0, 1.0):
            parts.append(bolt_z(x, sy * (W / 2 - 0.7), zf + 0.8, 0.2, 0.2))
    for x in np.arange(6.0, L - 5.0, 7.0):                                                           # ribs: tub and cover
        for sy in (-1.0, 1.0):
            ya, yb = sorted((sy * (W / 2 - 1.01), sy * (W / 2 - 0.5)))
            parts.append(box([x - 0.4, ya, z0], [x + 0.4, yb, zf - 0.6]))
            zr = H - rr + math.sqrt(rr * rr - (W / 2 - 1.0) ** 2)
            parts.append(box([x - 0.4, ya, zf + 0.79], [x + 0.4, yb, zr - 0.6]))
    for xl in (8.0, L - 8.0):                                                                        # cover lifting lugs
        for sy in (-1.0, 1.0):
            yl = sy * 9.0
            zl = H - rr + math.sqrt(rr * rr - yl * yl)
            lug = box([xl - 1.4, yl - 0.6, zl - 1.0], [xl + 1.4, yl + 0.6, zl + 2.2])
            parts.append(lug - cyl_y(yl - 0.7, yl - 0.25, xl, zl + 1.1, 0.5, 20) - cyl_y(yl + 0.25, yl + 0.7, xl, zl + 1.1, 0.5, 20))
    for xr in (6.0, L - 6.0):                                                                         # tie-down rings on the skid
        for sy in (-1.0, 1.0):
            ys = sy * W / 2
            ya, yb = sorted((ys, ys + sy * 0.6))
            parts.append(box([xr - 1.2, ya, 0.0], [xr + 1.2, yb, 2.4]) - box([xr - 0.6, ya - 0.1, 0.8], [xr + 0.6, yb + 0.1, 1.9]))
    # ---- environmental control unit at the far end
    ex0, ex1 = L - 1.0, L + 7.0
    ecu = box([ex0, -11.0, z0], [ex1, 11.0, 24.0])
    ecu_cut = []
    for zl in np.arange(z0 + 2.0, 22.5, 1.0):
        for sy in (-1.0, 1.0):
            ya, yb = sorted((sy * 11.01, sy * 10.7))
            ecu_cut.append(box([ex0 + 1.0, ya, zl], [ex1 - 1.0, yb, zl + 0.4]))
    ecu_cut.append(cyl_x(ex1 - 0.5, ex1 + 0.01, 0.0, 15.0, 5.0, 64))
    ecu = ecu - union(ecu_cut)
    parts.append(ecu)
    parts.append(cyl_x(ex1 - 0.51, ex1 - 0.2, 0.0, 15.0, 1.2, 32))                                    # fan hub and blades
    for t in range(7):
        a = math.degrees(2 * math.pi * t / 7)
        parts.append(box([ex1 - 0.51, -0.35, 0.0], [ex1 - 0.15, 0.35, 4.8]).rotate([a, 0, 0]).translate([0, 0, 15.0]))
    parts.append(box([ex1 - 0.01, -10.0, z0 + 1.0], [ex1 + 0.3, -6.0, z0 + 5.0]))                     # ECU service panel
    # ---- instrument box, purge fittings and humidity indicator on the near end
    parts.append(M.hull_points([(x, y, z) for y in (4.0, 12.0) for (x, z) in ((1.01, 12.4), (-1.6, 15.0), (-1.6, 22.0), (1.01, 22.0))]))   # instrument box
    parts.append(box([-1.7, 5.0, 15.0], [-1.59, 11.0, 21.0]) - box([-1.8, 6.0, 17.0], [-1.5, 10.0, 20.0]))
    for yp in (-10.0, -6.0):
        parts.append(boss_x(1.0, yp, 18.0, 1.0, -1.0, 32))
        parts.append(boss_x(0.01, yp, 18.0, 0.6, -0.6, 24))
    cuts.append(cyl_x(0.99, 1.5, 0.0, 26.0, 1.4, 32))
    for sy in (-1.0, 1.0):                                                                           # placards
        ys = sy * (W / 2 - 1.0)
        ya, yb = sorted((ys, ys + sy * 0.2))
        for xp in (20.0, 66.0):
            parts.append(box([xp, ya, 15.0], [xp + 10.0, yb, 21.0]) - box([xp + 0.6, ya - 0.1 * sy, 15.6], [xp + 9.4, yb + 0.1, 20.4]).translate([0, sy * 0.1, 0]))
    return union(parts) - union(cuts)


def scene_satcon():
    L = ft(50.0)
    s = F._car(L, "car_black", W=ft(10.5))
    zd = F.deck()
    _place(s, sat_container(), "Cobalt Blue", (SC_SKID, "White"), L / 2, zd)
    return s


# ================================================================== 16. solid upper stage motors
SM_BASE = 1.6                # the yellow cup's base plate


def cyl_z_hole(x, y, z0, r):
    """A blind round pocket sunk into a top face at height z0 + 0.6."""
    return M.cylinder(0.61, r, r, 20).translate([x, y, z0])


def _cup(r_out, z_rim, plate):
    """A handling cup: the square base plate with its lifting lugs and the cup with its 45 degree
    shoulder up to the rim, where the colour changes."""
    parts = [box([-plate / 2, -plate / 2, 0.0], [plate / 2, plate / 2, SM_BASE])]
    parts.append(rev_z([(0.0, SM_BASE - 0.01), (r_out + 1.0, SM_BASE - 0.01), (r_out + 1.0, SM_BASE + 0.8), (r_out, SM_BASE + 1.8), (r_out, z_rim), (0.0, z_rim)], 128))
    for t in range(4):
        a = math.degrees(math.pi / 2 * t)
        lug = box([plate / 2 - 0.01, -1.2, 0.0], [plate / 2 + 1.4, 1.2, 1.2]) - cyl_z_hole(plate / 2 + 0.7, 0.0, 0.6, 0.45)
        parts.append(lug.rotate([0, 0, a]))
    return union(parts)


def _nozzle_up(z0, r_t, r_e, h):
    """A solid motor's nozzle pointing up from z0: the flange with its bolt ring, the throat housing and
    the hollow exit cone (18 degrees), its rim rolled out at 45 degrees."""
    parts = [M.cylinder(1.4, r_t + 0.8, r_t + 1.6, 64).translate([0, 0, z0 - 0.6])]
    for k in range(12):
        t = 2 * math.pi * k / 12
        parts.append(bolt_z((r_t + 1.1) * math.cos(t), (r_t + 1.1) * math.sin(t), z0 + 0.79, 0.18, 0.2))
    parts.append(M.cylinder(1.2, r_t + 0.9, r_t + 0.6, 48).translate([0, 0, z0 + 0.78]))
    cone = M.cylinder(h, r_t + 0.6, r_e + 0.6, 96).translate([0, 0, z0 + 1.97])
    bore = M.cylinder(h + 0.02, r_t, r_e, 96).translate([0, 0, z0 + 1.97 + 0.01])
    parts.append(cone - bore)
    rim = M.cylinder(0.5, r_e + 0.6, r_e + 1.1, 96).translate([0, 0, z0 + 1.97 + h - 0.5]) - M.cylinder(0.6, r_e - 0.05, r_e - 0.05, 96).translate([0, 0, z0 + 1.97 + h - 0.55])
    parts.append(rim)
    return union(parts)


def _sphere_rim(R):
    """The cup's rim (the colour change) under a sphere of radius R: above its 45 degree line, on the
    0.2 mm grid."""
    return round(math.ceil((SM_BASE + 0.293 * R + 1.2) / 0.2 - 1e-6) * 0.2, 2)


CM_R, CM_L = 6.0, 24.0
CM_A = 0.6 * CM_R             # the cylindrical motor's dome depth
CM_U = 1.0 / math.sqrt(1 + (CM_A / CM_R) ** 2)   # where the dome's slope reaches 45 degrees (r / R)
CM_RIM = round(math.ceil((SM_BASE + 1.4 + CM_A * (1 - math.sqrt(1 - CM_U * CM_U))) / 0.2 - 1e-6) * 0.2, 2)


def _sphere_motor(R, noz_h):
    """A spherical solid motor sitting in its handling cup: the titanium case with the attach ring round
    its equator (a 45 degree underside), the nozzle up, the cup holding the case to its 45 degree line."""
    z_rim = _sphere_rim(R)
    zc = z_rim + R * math.sqrt(0.5)
    r_cup = R * math.sqrt(0.5) + 1.6
    parts = [_cup(r_cup, z_rim, 2 * r_cup + 4.0), M.sphere(R, 128).translate([0, 0, zc])]
    parts.append(rev_z([(R - 0.4, zc - 1.0), (R + 0.6, zc), (R + 0.6, zc + 0.5), (R - 0.4, zc + 0.9)], 128))   # attach ring
    for k in range(16):
        t = 2 * math.pi * (k + 0.5) / 16
        parts.append(bolt_z((R + 0.25) * math.cos(t), (R + 0.25) * math.sin(t), zc + 0.5, 0.15, 0.18))
    ztop = zc + R
    parts.append(_nozzle_up(ztop - 0.6, R * 0.22, R * 0.55, noz_h))
    return union(parts), z_rim


@solid
def sphere_motor_large():
    """The larger spherical motor in its cup. Cup yellow, the motor bare titanium."""
    return _sphere_motor(9.0, 8.0)[0]


@solid
def sphere_motor_small():
    """The smaller spherical motor in its cup."""
    return _sphere_motor(7.0, 6.0)[0]


@solid
def cyl_motor():
    """A cylindrical solid motor standing nozzle-up in its cup: the forward dome held to its 45 degree
    line, the composite case with its skirts' triangular bands and the cable raceway up its side, the aft
    dome and the nozzle. Cup yellow, the case black."""
    R, Lc, a, u = CM_R, CM_L, CM_A, CM_U
    z_rim = CM_RIM
    zb = SM_BASE + 1.4                              # the forward dome's pole
    prof = [(0.0, zb)]
    for i in range(1, 25):
        t = math.pi / 2 * i / 24
        prof.append((R * math.sin(t), zb + a * (1 - math.cos(t))))
    z1 = zb + a + Lc
    for i in range(1, 25):
        t = math.pi / 2 * i / 24
        prof.append((R * math.cos(t), z1 + a * math.sin(t)))
    parts = [_cup(R * u + 1.6, z_rim, 2 * (R * u + 1.6) + 4.0), rev_z(prof, 128)]
    for zr in (zb + a + 1.0, z1 - 1.0):                                                              # skirt bands
        parts.append(rev_z([(R - 0.05, zr - 0.8), (R + 0.5, zr - 0.3), (R + 0.5, zr + 0.3), (R - 0.05, zr + 0.8)], 128))
    parts.append(M.hull_points([(x, y, z) for x in (-1.0, 1.0) for (y, z) in ((R - 0.3, zb + a + 1.1), (R + 0.6, zb + a + 2.0),
                                                                          (R + 0.6, z1 - 2.0), (R - 0.3, z1 - 2.0))]))   # cable raceway
    for zc in np.arange(zb + a + 4.0, z1 - 3.0, 4.0):
        parts.append(box([-1.2, R + 0.59, zc], [1.2, R + 0.8, zc + 0.6]))
    parts.append(_nozzle_up(z1 + a - 0.6, R * 0.25, R * 0.6, 7.0))
    return union(parts)


def scene_motors():
    L = ft(40.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, sphere_motor_large(), "Sunflower Yellow", (_sphere_rim(9.0), "Silver"), 26.0, zd)
    _place(s, sphere_motor_small(), "Sunflower Yellow", (_sphere_rim(7.0), "Silver"), 60.0, zd)
    _place(s, cyl_motor(), "Sunflower Yellow", (CM_RIM, "Black"), 92.0, zd)
    _place(s, sphere_motor_small(), "Sunflower Yellow", (_sphere_rim(7.0), "Silver"), 122.0, zd)
    return s


# ================================================================== 18. vacuum-jacketed pipe spools
VJ_PAL = 2.0                 # the pallet below, the pipe above: the pipes lie in its grooves to their 45 degree line


def _solid_pallet(L, W):
    """A pallet with a solid plywood top on four broad runners."""
    parts = [box([0.0, -W / 2, 0.6], [L, W / 2, VJ_PAL])]
    for y in np.linspace(-W / 2 + 1.6, W / 2 - 1.6, 4):
        parts.append(box([0.0, y - 1.6, 0.0], [L, y + 1.6, 0.61]))
    return union(parts)


def _vj_slab(x, y, zc, r):
    return along_x(tear((y, zc), r, 48), x - 0.005, x + 0.005)


def _bellows(x0, y, zc, R, n=6):
    """A vacuum jacket's bellows: teardrop convolutions, so their undersides keep the 45 degree keel."""
    return union([M.batch_hull([_vj_slab(x0 + 0.5 * i, y, zc, R), _vj_slab(x0 + 0.5 * i + 0.25, y, zc, R + 0.35),
                                _vj_slab(x0 + 0.5 * i + 0.5, y, zc, R)]) for i in range(n)])


def _vj_spool(x0, x1, y, R=2.0):
    """A straight vacuum-jacketed spool lying on the pallet (keel on the deck): the jacket, a bellows
    near each end, the male bayonet with its flange at one end, the female housing at the other, the
    pump-out port and relief on top, two support shoes with their clamp bands."""
    zc = VJ_PAL + R * math.sqrt(0.5)
    parts = [along_x(tear((y, zc), R, 48), x0 + 3.0, x1 - 2.0)]
    parts.append(_bellows(x0 + 6.0, y, zc, R))
    parts.append(_bellows(x1 - 8.0, y, zc, R))
    parts.append(along_x(tear((y, zc), R * 0.55, 32), x0, x0 + 3.01))                                 # male bayonet
    parts.append(along_x(tear((y, zc), R * 0.95, 40), x0 + 2.2, x0 + 3.0))
    parts.append(along_x(tear((y, zc), R + 0.5, 48), x1 - 2.01, x1))                                   # female housing
    parts.append(along_x(tear((y, zc), R + 0.8, 48), x1 - 0.6, x1))
    xm = (x0 + x1) / 2
    parts.append(M.cylinder(1.6, 0.6, 0.6, 24).translate([xm, y, zc + R - 0.4]))                       # pump-out port
    parts.append(M.cylinder(0.5, 0.6, 0.85, 24).translate([xm, y, zc + R + 1.19]))
    parts.append(M.cylinder(1.2, 0.4, 0.4, 16).translate([xm + 3.0, y, zc + R - 0.3]))                 # relief
    for xs_ in (x0 + 14.0, x1 - 14.0):                                                                 # support shoes, clamp bands
        parts.append(box([xs_ - 1.0, y - R - 0.3, VJ_PAL - 0.01], [xs_ + 1.0, y + R + 0.3, zc]))
        parts.append(along_x(tear((y, zc), R + 0.3, 48), xs_ - 0.4, xs_ + 0.4))
    return union(parts)


@solid
def vj_spools():
    """Four vacuum-jacketed spools of different lengths on a solid-top pallet. Pallet brown, pipe steel."""
    L, W = 82.0, 24.0
    parts = [_solid_pallet(L, W)]
    pipe = union([_vj_spool(a, b, y) for y, (a, b) in zip((-8.4, -2.8, 2.8, 8.4), ((2.0, 80.0), (8.0, 76.0), (1.0, 72.0), (6.0, 81.0)))])
    return union(parts + [pipe ^ box([-1, -50, VJ_PAL - 0.01], [L + 1, 50, 50])])


def _vj_bend(cx, cy, Rb, R, a0, deg):
    """A bend of vacuum-jacketed pipe lying on the pallet: the teardrop section swept round a vertical
    axis at (cx, cy), radius Rb, from angle a0 through deg."""
    zc = VJ_PAL + R * math.sqrt(0.5)
    sec = tear((Rb, zc), R, 48)
    return M.revolve(sec, 96, deg).rotate([0, 0, a0]).translate([cx, cy, 0.0])


@solid
def vj_bends():
    """Vacuum-jacketed U-bends and elbows on a solid-top pallet, with a cryogenic valve on its spool:
    the extended bonnet, the actuator and its position indicator. Pallet brown, pipe steel."""
    L, W = 46.0, 30.0
    R = 2.0
    zc = VJ_PAL + R * math.sqrt(0.5)
    parts = [_solid_pallet(L, W)]
    Rb = 5.0                                                                                           # U-bend
    for sy in (-1.0, 1.0):
        parts.append(along_x(tear((sy * Rb - 7.0, zc), R, 48), 3.0, 30.0))
    parts.append(_vj_bend(30.0, -7.0, Rb, R, -90.0, 180.0))
    parts.append(along_x(tear((-7.0 - Rb, zc), R * 0.55, 32), 0.6, 3.01))
    parts.append(along_x(tear((-7.0 + Rb, zc), R + 0.5, 48), 1.0, 3.0))
    for x in (12.0, 22.0):
        for sy in (-1.0, 1.0):
            parts.append(box([x - 0.8, sy * Rb - 7.0 - R - 0.3, VJ_PAL - 0.01], [x + 0.8, sy * Rb - 7.0 + R + 0.3, zc]))
    cx, cy = 37.0, 9.0                                                                                 # elbow
    parts.append(_vj_bend(cx, cy, 6.0, R, -90.0, 90.0))
    parts.append(along_x(tear((cy - 6.0, zc), R, 48), cx - 6.0, cx + 0.01))
    parts.append(along_x(tear((cy - 6.0, zc), R + 0.8, 48), cx - 6.6, cx - 6.0))
    parts.append(along_y(tear((cx + 6.0, zc), R, 48), cy - 0.01, cy + 5.0))
    parts.append(along_y(tear((cx + 6.0, zc), R + 0.8, 48), cy + 5.0, cy + 5.6))
    yv = 10.0                                                                                          # valve on its spool
    parts.append(along_x(tear((yv, zc), R, 48), 3.0, 27.0))
    parts.append(along_x(tear((yv, zc), R * 0.55, 32), 0.6, 3.01))
    parts.append(along_x(tear((yv, zc), R + 0.5, 48), 25.0, 27.0))
    for xb in (8.0, 22.0):
        parts.append(_bellows(xb - 1.5, yv, zc, R))
    xv = 15.0
    parts.append(M.cylinder(zc + 2.0 - VJ_PAL + 0.01, 2.4, 2.4, 48).translate([xv, yv, VJ_PAL - 0.01]))   # body
    zt = zc + 2.0
    parts.append(M.cylinder(9.03, 1.0, 1.0, 32).translate([xv, yv, zt - 0.01]))                         # extended bonnet
    for zr in (zt + 3.0, zt + 6.0):
        parts.append(M.cylinder(0.4, 1.0, 1.3, 32).translate([xv, yv, zr]))
        parts.append(M.cylinder(0.3, 1.3, 1.3, 32).translate([xv, yv, zr + 0.39]))
    za = zt + 9.0
    parts.append(M.cylinder(1.0, 1.0, 2.0, 48).translate([xv, yv, za - 0.01]))                         # actuator
    parts.append(M.cylinder(3.0, 2.0, 2.0, 48).translate([xv, yv, za + 0.98]))
    parts.append(M.cylinder(0.8, 0.8, 0.8, 24).translate([xv, yv, za + 3.97]))                          # position indicator
    parts.append(box([xv - 1.2, yv + 2.35, VJ_PAL + 1.0], [xv + 1.2, yv + 2.55, VJ_PAL + 2.6]))          # nameplate
    return union([parts[0], union(parts[1:]) ^ box([-1, -50, VJ_PAL - 0.01], [L + 1, 50, 50])])


def scene_vjpipe():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, vj_spools(), "Cocoa Brown", (VJ_PAL, "Silver"), 48.0, zd)
    _place(s, vj_bends(), "Cocoa Brown", (VJ_PAL, "Silver"), 124.0, zd)
    return s


# ================================================================== 19. propellant loading skid
LS_SKID = 2.4                # the black skid below, the plant above


def _vj_valve(x, y, zline, h_bonnet):
    """A cryogenic valve on a line at height zline: the body column down to the skid, the extended
    bonnet with its rings, the actuator on its 45 degree shoulder, the position indicator."""
    zt = zline + 2.0
    parts = [M.cylinder(zt - LS_SKID + 0.01, 1.9, 1.9, 40).translate([x, y, LS_SKID - 0.01])]
    parts.append(M.cylinder(h_bonnet + 0.03, 0.8, 0.8, 24).translate([x, y, zt - 0.01]))
    parts.append(M.cylinder(0.4, 0.8, 1.1, 24).translate([x, y, zt + h_bonnet / 2]))
    parts.append(M.cylinder(0.3, 1.1, 1.1, 24).translate([x, y, zt + h_bonnet / 2 + 0.39]))
    za = zt + h_bonnet
    parts.append(M.cylinder(0.8, 0.8, 1.6, 40).translate([x, y, za - 0.01]))
    parts.append(M.cylinder(2.4, 1.6, 1.6, 40).translate([x, y, za + 0.78]))
    parts.append(M.cylinder(0.6, 0.6, 0.6, 20).translate([x, y, za + 3.17]))
    return union(parts)


@solid
def loading_skid():
    """A cryogenic propellant loading skid: the channel frame with its checker-plate deck and lifting
    lugs; the submerged pump in its jacketed sump with the motor, cooling fins, terminal box and lifting
    eye; the jacketed discharge line on its stands through the filter (bolted head, drain), two valves and
    the flow meter with its transmitter to the outlet bayonet and dust cap; the return line to the vent
    header with its relief valves and vent stack; the control cabinet with its doors, louvres, window and
    push-buttons. Black skid, the plant steel."""
    L, W = 70.0, 28.0
    z0 = LS_SKID
    parts = [box([0.0, -W / 2, 0.0], [L, W / 2, z0])]
    cuts = []
    for sy in (-1.0, 1.0):                                                                             # channel sides
        ya, yb = sorted((sy * (W / 2 + 0.01), sy * (W / 2 - 0.4)))
        cuts.append(box([1.0, ya, 0.6], [L - 1.0, yb, z0 - 0.6]))
    for k in range(-30, 40):                                                                           # checker plate
        x = 3.0 + 1.6 * k
        cuts.append(box([0.0, -0.1, z0 - 0.2], [16.0, 0.1, z0 + 0.01]).rotate([0, 0, 45.0]).translate([x, -W / 2 + 2.0, 0]) ^ box([1.2, -W / 2 + 1.2, -1], [L - 1.2, W / 2 - 1.2, 10]))
    for x in (0.0, L):                                                                                 # lifting lugs on the ends
        for sy in (-1.0, 1.0):
            xa, xb = sorted((x, x + (1.2 if x == 0.0 else -1.2)))
            lug = box([xa, sy * (W / 2 - 3.0) - 1.2, 0.0], [xb, sy * (W / 2 - 3.0) + 1.2, z0])
            parts.append(lug)
            xe = x - 0.01 if x == 0.0 else x - 0.4
            cuts.append(cyl_x(xe, xe + 0.41, sy * (W / 2 - 3.0), z0 / 2, 0.55, 20))
    # ---- pump sump and motor
    xp, yp = 11.0, -2.0
    parts.append(M.cylinder(0.6, 5.2, 5.2, 64).translate([xp, yp, z0 - 0.01]))
    parts.append(M.cylinder(13.0, 4.5, 4.5, 96).translate([xp, yp, z0 + 0.58]))
    zf = z0 + 13.5
    parts.append(M.cylinder(0.7, 4.5, 5.2, 96).translate([xp, yp, zf]))
    parts.append(M.cylinder(0.6, 5.2, 5.2, 96).translate([xp, yp, zf + 0.69]))
    for k in range(16):
        t = 2 * math.pi * (k + 0.5) / 16
        parts.append(bolt_z(xp + 4.85 * math.cos(t), yp + 4.85 * math.sin(t), zf + 1.29, 0.17, 0.2))
    zm = zf + 1.28
    parts.append(M.cylinder(6.0, 3.0, 3.0, 64).translate([xp, yp, zm]))                                 # motor
    for k in range(20):
        t = math.degrees(2 * math.pi * k / 20)
        parts.append(box([2.9, -0.2, zm + 0.6], [3.5, 0.2, zm + 5.6]).rotate([0, 0, t]).translate([xp, yp, 0]))
    parts.append(M.cylinder(0.8, 3.0, 2.2, 64).translate([xp, yp, zm + 5.99]))
    parts.append(M.hull_points([(x, y, z) for x in (xp - 1.3, xp + 1.3) for (y, z) in ((yp + 2.5, zm - 1.1), (yp + 4.6, zm + 1.0),
                                                                                    (yp + 4.6, zm + 3.6), (yp + 2.5, zm + 3.6))]))   # terminal box
    lug = box([xp - 0.5, yp - 1.2, zm + 6.78], [xp + 0.5, yp + 1.2, zm + 8.6])
    parts.append(lug - cyl_x(xp - 0.6, xp - 0.2, yp, zm + 7.7, 0.5, 16) - cyl_x(xp + 0.2, xp + 0.6, yp, zm + 7.7, 0.5, 16))
    parts.append(boss_y(xp, yp - 4.4, z0 + 5.0, 1.0, -1.0, 32))                                        # pump-out port
    # ---- discharge line, filter, valves, flow meter, outlet
    yd, zd = -6.0, z0 + 7.0
    parts.append(boss_x(xp + 4.0, yd, zd, 1.6, 1.2, 40))
    parts.append(along_x(tear((yd, zd), 1.3, 40), xp + 4.0, L - 4.0))
    for xs_ in (24.0, 38.0, 52.0, 62.0):                                                               # pipe stands
        zt = zd - 1.3 * math.sqrt(2)
        parts.append(box([xs_ - 0.6, yd - 0.6, z0 - 0.01], [xs_ + 0.6, yd + 0.6, zt + 0.3]))
        parts.append(box([xs_ - 1.0, yd - 1.4, z0 - 0.01], [xs_ + 1.0, yd + 1.4, z0 + 0.4]))
    xfl = 31.0                                                                                         # filter
    parts.append(M.cylinder(0.5, 3.4, 3.4, 48).translate([xfl, yd, z0 - 0.01]))
    parts.append(M.cylinder(10.0, 2.8, 2.8, 64).translate([xfl, yd, z0 + 0.48]))
    parts.append(M.cylinder(0.5, 2.8, 3.3, 64).translate([xfl, yd, z0 + 8.0]))
    parts.append(M.cylinder(0.5, 3.3, 3.3, 64).translate([xfl, yd, z0 + 8.49]))
    for k in range(12):
        t = 2 * math.pi * (k + 0.5) / 12
        parts.append(bolt_z(xfl + 3.0 * math.cos(t), yd + 3.0 * math.sin(t), z0 + 8.98, 0.15, 0.18))
    parts.append(rev_z([(0.0, z0 + 10.47), (2.8, z0 + 10.47)] + [(2.8 * math.cos(t), z0 + 10.47 + 1.4 * math.sin(t)) for t in np.linspace(0.1, math.pi / 2, 10)], 64).translate([xfl, yd, 0]))
    parts.append(box([xfl - 0.6, yd - 3.6, z0 - 0.01], [xfl + 0.6, yd - 2.6, z0 + 1.6]))               # drain
    parts.append(boss_y(xfl, yd + 2.79, z0 + 6.0, 0.8, 0.6, 24))                                        # gauge
    for xv in (21.0, 56.0):
        parts.append(_vj_valve(xv, yd, zd, 4.0))
    parts.append(along_x(tear((yd, zd), 2.0, 48), 42.0, 49.0))                                         # flow meter
    for xfm in (42.0, 48.4):
        parts.append(along_x(tear((yd, zd), 2.4, 48), xfm - 0.3, xfm + 0.9))
    parts.append(box([44.4, yd - 1.0, zd + 1.6], [46.6, yd + 1.0, zd + 4.0]))
    parts.append(box([41.4, yd - 1.2, z0 - 0.01], [49.6, yd + 1.2, zd - 2.4 * math.sqrt(2) + 0.2]))      # meter pedestal
    parts.append(box([68.6, yd - 0.6, z0 - 0.01], [70.0, yd + 0.6, zd - 1.3 * math.sqrt(2) + 0.2]))      # outlet stand
    parts.append(M.cylinder(0.8, 1.0, 1.0, 32).translate([45.5, yd, zd + 3.99]))
    parts.append(along_x(tear((yd, zd), 0.8, 32), L - 4.01, L - 0.5))                                  # outlet bayonet, cap
    parts.append(along_x(tear((yd, zd), 1.3, 40), L - 0.6, L))
    # ---- return line, vent header, relief valves, vent stack
    yr, zr = 2.0, z0 + 3.0
    parts.append(along_x(tear((yr, zr), 1.0, 32), xp + 1.5, 57.0))
    for xs_ in (22.0, 34.0, 46.0):
        parts.append(box([xs_ - 0.5, yr - 0.5, z0 - 0.01], [xs_ + 0.5, yr + 0.5, zr - 1.2]))
    parts.append(box([56.0, -0.5, z0 - 0.01], [63.0, 4.5, z0 + 4.0]))
    for xr in (58.0, 61.0):
        parts.append(M.cylinder(1.6, 0.6, 0.6, 20).translate([xr, 3.2, z0 + 3.99]))
        parts.append(M.cylinder(0.5, 0.6, 0.85, 20).translate([xr, 3.2, z0 + 5.58]))
    parts.append(M.cylinder(16.0, 0.9, 0.9, 32).translate([59.5, 0.8, z0 + 3.99]))
    parts.append(M.cylinder(0.5, 0.9, 1.4, 32).translate([59.5, 0.8, z0 + 19.98]))
    parts.append(M.cylinder(0.4, 1.4, 1.4, 32).translate([59.5, 0.8, z0 + 20.47]))
    # ---- control cabinet
    cab = box([1.0, 4.0, z0 - 0.01], [9.0, 13.0, z0 + 15.0])
    cc = []
    for (ya, yb, za, zb2) in ((4.6, 12.4, z0 + 1.0, z0 + 1.25), (4.6, 12.4, z0 + 13.75, z0 + 14.0), (4.6, 4.85, z0 + 1.0, z0 + 14.0),
                              (12.15, 12.4, z0 + 1.0, z0 + 14.0), (8.4, 8.6, z0 + 1.0, z0 + 14.0)):
        cc.append(box([8.7, ya, za], [9.01, yb, zb2]))
    for zl in np.arange(z0 + 2.0, z0 + 5.0, 0.7):
        cc.append(box([8.7, 5.4, zl], [9.01, 7.8, zl + 0.3]))
    cc.append(box([8.6, 9.2, z0 + 9.0], [9.01, 11.8, z0 + 12.0]))
    parts.append(cab - union(cc))
    for yb_ in (9.6, 10.5, 11.4):
        parts.append(boss_x(9.0, yb_, z0 + 7.0, 0.3, 0.3, 16))
    parts.append(box([0.6, 3.6, z0 + 14.99], [9.4, 13.4, z0 + 15.5]))
    return union(parts) - union(cuts)


@solid
def hose_pallet():
    """A coil of flexible transfer hose on a pallet: two layers of turns (teardrop sections, the upper
    turns nesting between the lower), the tail out to its bayonet fitting and dust cap, the strapping.
    Pallet brown, the hose black."""
    L = 21.0
    r = 0.8
    pallet = _pallet(L, L).translate([-L / 2, 0, 0])
    z1 = CT_PAL + r * math.sqrt(0.5)                 # the lower turns sit in the deck to their 45 degree line
    z2 = z1 + 1.3
    hose = []
    for rr in (5.0, 6.55, 8.1, 9.65):
        hose.append(M.revolve(tear((rr, z1), r, 24), 96))
    for rr in (5.775, 8.875):                         # apart: no sealed pocket under them
        hose.append(M.revolve(tear((rr, z2), r, 24), 96))
    y, x1 = -9.65, 10.0                               # the tail, its fitting and cap
    hose.append(along_x(tear((y, z1), r, 24), 0.0, x1 - 1.5))
    hose.append(along_x(tear((y, z1), 1.1, 32), x1 - 1.51, x1 - 0.3))
    hose.append(along_x(tear((y, z1), 0.7, 24), x1 - 0.31, x1))
    return union([pallet, union(hose) ^ box([-L, -L, CT_PAL - 0.01], [L, L, 20.0])])


def scene_loadskid():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, loading_skid(), "Black", (LS_SKID, "Silver"), 44.0, zd)
    for x in (98.0, 124.0):
        _place(s, hose_pallet(), "Cocoa Brown", (CT_PAL, "Black"), x, zd)
    return s


# ================================================================== 20. pressure vessel cases
CP_FOAM = 6.0                # the gray case and its foam, the vessels above


def _case(L, W):
    """A foam-filled transport case open on top: the moulded shell with rounded corners, the lid hinge
    knuckles along the back, latches along the front, handles on the ends (45 degree undersides), the
    stacking feet."""
    z = CP_FOAM
    parts = [ext_z(rrect(-L / 2, -W / 2, L / 2, W / 2, 2.0), 0.0, z)]
    for xh in np.linspace(-L / 2 + 5.0, L / 2 - 5.0, 4):                                               # hinge knuckles, back
        parts.append(M.hull_points([(x, y, zz) for x in (xh - 1.6, xh + 1.6) for (y, zz) in ((W / 2 - 0.01, z - 2.3), (W / 2 + 0.7, z - 1.6), (W / 2 + 0.7, z), (W / 2 - 0.01, z))]))
    for xl in (-L / 4, L / 4):                                                                         # latches, front
        parts.append(M.hull_points([(x, y, zz) for x in (xl - 1.4, xl + 1.4) for (y, zz) in ((-W / 2 + 0.01, z - 3.2), (-W / 2 - 0.7, z - 2.5), (-W / 2 - 0.7, z), (-W / 2 + 0.01, z))]))
    for sx in (-1.0, 1.0):                                                                             # handles, ends
        xe = sx * L / 2
        parts.append(M.hull_points([(x, y, zz) for y in (-4.0, 4.0) for (x, zz) in ((xe - sx * 0.01, z - 3.6), (xe + sx * 0.9, z - 2.7), (xe + sx * 0.9, z - 1.4), (xe - sx * 0.01, z - 1.4))]))
    return union(parts)


def _copv_cyl(y, R, Lc, zc):
    """A cylindrical composite pressure vessel lying in the foam: ellipsoidal domes, overwrap band
    joints, polar bosses at both ends (skirted to the dome)."""
    a = 0.6 * R
    prof = [(-Lc / 2 - a, 0.0)]
    for i in range(1, 21):
        t = math.pi / 2 * i / 20
        prof.append((-Lc / 2 - a * math.cos(t), R * math.sin(t)))
    for i in range(1, 21):
        t = math.pi / 2 * i / 20
        prof.append((Lc / 2 + a * math.sin(t), R * math.cos(t)))
    m = rev_x(prof, 96)
    for x in (-Lc / 2 + 4.0, 0.0, Lc / 2 - 4.0):
        m = m - (cyl_x(x - 0.15, x + 0.15, 0.0, 0.0, R + 0.1, 96) - cyl_x(x - 0.2, x + 0.2, 0.0, 0.0, R - 0.2, 96))
    m = m.translate([0, y, zc])
    ends = [boss_x(-Lc / 2 - a + 0.3, y, zc, 0.9, -1.0, 32), boss_x(Lc / 2 + a - 0.3, y, zc, 0.9, 1.0, 32)]
    return union([m] + ends)


@solid
def copv_case_cyl():
    """Three cylindrical composite pressure vessels in their foam case, with finger notches in the foam.
    Case gray, vessels black."""
    L, W = 42.0, 30.0
    R, Lc = 3.4, 30.0
    zc = CP_FOAM + R * math.sqrt(0.5)
    case = _case(L, W)
    for y in (-4.5, 4.5):
        case = case - box([-3.0, y - 0.8, CP_FOAM - 1.5], [3.0, y + 0.8, CP_FOAM + 0.01])
    return union([case] + [_copv_cyl(y, R, Lc, zc) for y in (-9.0, 0.0, 9.0)])


@solid
def copv_case_sph():
    """Six spherical composite pressure vessels in their foam case: the polar boss and its fitting on
    each, finger notches in the foam. Case gray, vessels black."""
    L, W = 42.0, 30.0
    R = 5.4
    zc = CP_FOAM + R * math.sqrt(0.5)
    case = _case(L, W)
    for x in (-6.25, 6.25):
        for y in (-6.1, 6.1):
            case = case - box([x - 0.8, y - 2.0, CP_FOAM - 1.5], [x + 0.8, y + 2.0, CP_FOAM + 0.01])
    parts = [case]
    for x in (-12.5, 0.0, 12.5):
        for y in (-6.1, 6.1):
            parts.append(M.sphere(R, 96).translate([x, y, zc]))
            parts.append(M.cylinder(1.0, 1.0, 1.0, 32).translate([x, y, zc + R - 0.2]))
            parts.append(M.cylinder(0.6, 0.6, 0.6, 6).translate([x, y, zc + R + 0.79]))
    return union(parts)


def scene_copv():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x, m in ((26.0, copv_case_cyl()), (70.0, copv_case_sph()), (114.0, copv_case_cyl())):
        _place(s, m, "Gray", (CP_FOAM, "Black"), x, zd)
    return s


SCENES = {"srb": scene_srb, "heavyengine": scene_heavyengine, "interstage": scene_interstage, "legsfins": scene_legsfins,
          "aftskirt": scene_aftskirt, "forward": scene_forward,
          "engines": scene_engines, "upperstage": scene_upperstage,
          "fairing": scene_fairing, "tank": scene_tank,
          "dewar": scene_dewar, "tubebank": scene_tubebank,
          "tower": scene_tower, "treads": scene_treads, "deflector": scene_deflector, "satcon": scene_satcon,
          "motors": scene_motors, "vjpipe": scene_vjpipe, "loadskid": scene_loadskid, "copv": scene_copv}
