"""Flatcar loads, third series: the heavy industry batch (LOADS_BATCH3.md, 3C). Made for the 0.2 mm nozzle
at 0.10 mm layers, to the rules in hoarch.flatloads3: every overhang 45 degrees or less (or 0.5 mm or
less), horizontal pipes as teardrops, nothing floating, no sealed pockets, colour changes on the 0.2 mm
grid. Round things lying down print in halves split at their axis (hoarch.flatloads3c)."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, keel, solid, _place
from .flatloads3b import boss_x, boss_y, cyl_y, oil_skid
from .flatloads3c import radial, rev_x, upper
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear


def rev_z(pts, seg=144):
    """A solid of revolution about the z axis from a profile [(r, z), ...]."""
    return M.revolve(CS([np.array(pts, float)]), seg)


# ================================================================== 1. steel mill ladle
LD_CRIB = 2.4                # timber cribbing below, the ladle steel gray above


@solid
def ladle():
    """A steel mill teeming ladle standing on timber cribbing: the tapered shell with its twelve vertical
    stiffeners and three bands (45 degree undersides), the heavy lip ring, the refractory lining inside
    with its well block, the two trunnions on their mounting blocks, the slide gate and its hydraulic
    cylinder on the bottom course. Cribbing brown, the ladle gray above."""
    z0 = LD_CRIB
    H, r0, r1 = 34.0, 12.0, 13.6                                                       # height, radius at bottom and top
    parts = []
    crib = box([-13.6, -13.6, 0.0], [13.6, 13.6, z0])                                  # timber platform
    for z in (0.6, 1.2, 1.8):                                                          # its boards, showing on the sides
        crib = crib - (box([-13.8, -13.8, z - 0.1], [13.8, 13.8, z + 0.1]) - box([-13.3, -13.3, z - 0.2], [13.3, 13.3, z + 0.2]))
    parts.append(crib)
    rr = lambda z: r0 + (r1 - r0) * (z - z0) / H
    shell = rev_z([(0.0, z0 - 0.01), (r0 - 1.0, z0 - 0.01), (r0, z0 + 1.0), (r1, z0 + H), (0.0, z0 + H)])
    lining = rev_z([(0.0, z0 + 3.4), (r0 - 2.2, z0 + 3.4), (r1 - 2.0, z0 + H + 0.1), (0.0, z0 + H + 0.1)])
    parts.append(shell - lining)
    parts.append(M.cylinder(0.8, 2.4, 2.0, 32).translate([4.5, 0.0, z0 + 3.39]))       # well block over the nozzle
    parts.append(rev_z([(r1 - 1.6, z0 + H - 0.01), (r1 + 0.4, z0 + H - 0.01), (r1 + 1.6, z0 + H + 1.2), (r1 + 1.6, z0 + H + 2.2),
                        (r1 - 2.0, z0 + H + 2.2), (r1 - 2.0, z0 + H - 0.01)]))       # lip ring, chamfered under
    for zb in (z0 + 7.0, z0 + 17.0, z0 + 27.0):                                        # bands
        r = rr(zb)
        parts.append(rev_z([(r - 0.3, zb), (r + 0.1, zb), (r + 1.1, zb + 1.0), (r + 1.1, zb + 1.8), (r - 0.3, zb + 1.8)]))
    for k in range(12):                                                                # stiffeners
        t = math.degrees(2 * math.pi * k / 12 + math.pi / 12)
        st = M.hull_points([(r0 - 0.3, -0.4, z0 + 1.2), (r0 + 0.9, -0.4, z0 + 1.2), (r0 - 0.3, 0.4, z0 + 1.2), (r0 + 0.9, 0.4, z0 + 1.2),
                            (r1 - 0.3, -0.4, z0 + H - 0.2), (r1 + 0.9, -0.4, z0 + H - 0.2), (r1 - 0.3, 0.4, z0 + H - 0.2), (r1 + 0.9, 0.4, z0 + H - 0.2)])
        parts.append(st.rotate([0, 0, t]))
    zt = z0 + 23.5                                                                     # trunnions
    for sg in (-1.0, 1.0):
        rt = rr(zt)
        ya, yb = sorted((sg * (rt - 0.6), sg * (rt + 2.2)))
        block = M.batch_hull([box([-3.6, ya, zt - 3.6], [3.6, yb, zt + 3.6]),
                              box([-3.6, sg * (rt - 0.6) - 0.01 * sg, zt - 3.6 - 2.8], [3.6, sg * (rt - 0.6), zt - 3.6 - 2.79])])
        parts.append(block)
        y0, y1 = sorted((sg * (rt + 2.19), sg * (rt + 5.6)))
        parts.append(along_y(tear((0.0, zt), 2.3, 48), y0, y1))
        parts.append(boss_y(0.0, sg * (rt + 5.59), zt, 1.4, sg * 0.4, 32))              # its end cap
    parts.append(box([r0 - 1.0, -3.0, z0 - 0.01], [r0 + 1.4, 3.0, z0 + 3.4]))          # slide gate housing
    parts.append(along_y(tear((r0 + 0.2, z0 + 1.2), 0.7, 20), 2.99, 6.6))              # its hydraulic cylinder
    parts.append(box([r0 - 0.4, 6.59, z0 - 0.01], [r0 + 0.8, 7.2, z0 + 2.0]))
    return union(parts)


def scene_ladle():
    L = ft(46.0)
    s = F._car(L, "car_black", kind="depressed", well=ft(26.0), W=ft(10.0))
    _place(s, ladle(), "Cocoa Brown", (LD_CRIB, "Gray"), L / 2, F.deck("depressed"))
    return s


# ================================================================== 2. mill rolls
MR_CRADLE = 1.6              # timber cradles below, the rolls silver above


def _roll(y, zc, rb, lb, rn, ln, wobbler=True):
    """A forged mill roll lying along x at (y, zc): its body (rb, from x = ln to ln + lb) with
    chamfered shoulders, the necks (rn, ln long) and, at the drive end, the wobbler with its flats."""
    parts = [along_x(tear((y, zc), rb, 96), ln + 0.6, ln + lb - 0.6)]
    for xa, xb, ra, rb2 in ((ln, ln + 0.61, rb - 0.6, rb), (ln + lb - 0.61, ln + lb, rb, rb - 0.6)):   # shoulders
        parts.append(M.batch_hull([along_x(tear((y, zc), ra, 96), xa, xa + 0.01), along_x(tear((y, zc), rb2, 96), xb - 0.01, xb)]))
    parts.append(along_x(tear((y, zc), rn, 64), 0.0, ln + 0.61))
    parts.append(along_x(tear((y, zc), rn, 64), ln + lb - 0.61, 2 * ln + lb))
    if wobbler:
        wob = along_x(tear((y, zc), rn * 0.85, 64), -3.0, 0.01) - box([-3.1, y - 2 * rn, zc + rn * 0.55], [0.1, y + 2 * rn, zc + 2 * rn])
        parts.append(wob)
    return union(parts)


@solid
def work_rolls():
    """A pair of work rolls on their timber cradles: ground bodies with chamfered shoulders, necks, the
    drive-end wobblers with their flats, the paper wrap round each body's middle. Cradles brown, the
    rolls silver."""
    z0 = MR_CRADLE
    rb, lb, rn, ln = 4.4, 30.0, 2.5, 7.0
    zc = z0 + rb * 1.414 - 0.6
    parts = []
    for x in (2.5, ln + 4.0, ln + lb / 2, ln + lb - 4.0, 2 * ln + lb - 2.5):          # cradles
        r = rn if (x < ln or x > ln + lb) else rb
        parts.append(box([x - 1.0, -11.0, 0.0], [x + 1.0, 11.0, z0]))
        for y in (-5.2, 5.2):
            parts.append(along_x(keel(y, zc, r, z0 - 0.01) ^ CS.square((2 * rb + 1.0, 20.0)).translate((y - rb - 0.5, z0 - 0.01)), x - 1.0, x + 1.0))
    for y in (-5.2, 5.2):
        parts.append(_roll(y, zc, rb, lb, rn, ln))
        parts.append(cyl_x(ln + lb / 2 - 3.0, ln + lb / 2 + 3.0, y, zc, rb + 0.12, 96) ^ box([-50, -50, zc - rb * 0.71], [50, 50, 50]))   # paper wrap
    return union(parts)


@solid
def backup_roll():
    """A backup roll in its two bearing chocks on a timber cradle: the big ground body, necks, each
    chock with its bearing cover, lifting lugs and the hydraulic balance pads. Cradle brown, roll and
    chocks silver."""
    z0 = MR_CRADLE
    rb, lb, rn, ln = 8.6, 30.0, 5.0, 8.0
    zc = z0 + 10.6
    parts = [box([x - 1.2, -11.0, 0.0], [x + 1.2, 11.0, z0]) for x in (1.8, 6.4, ln + lb / 2, 2 * ln + lb - 6.4, 2 * ln + lb - 1.8)]
    parts.append(along_x(keel(0.0, zc, rb, z0 - 0.01), ln + lb / 2 - 1.2, ln + lb / 2 + 1.2))
    parts.append(_roll(0.0, zc, rb, lb, rn, ln, wobbler=False))
    for x0, x1 in ((0.6, ln - 0.4), (ln + lb + 0.4, 2 * ln + lb - 0.6)):               # chocks
        parts.append(box([x0, -9.0, z0 - 0.01], [x1, 9.0, zc + 7.0]))
        xm = (x0 + x1) / 2
        d = -1 if x0 < 1 else 1
        xf = x0 if d < 0 else x1
        parts.append(boss_x(xf, 0.0, zc, 4.0, d * 0.6, 64))                            # bearing cover
        for k in range(8):
            t = 2 * math.pi * k / 8 + math.pi / 8
            if math.sin(t) > -0.6:
                parts.append(bolt_x(xf + d * 0.6, 3.4 * math.cos(t), zc + 3.4 * math.sin(t), d, 0.22))
        for y in (-6.0, 6.0):                                                          # lifting lugs
            lug = union([box([xm - 0.6, y - 1.2, zc + 6.99], [xm + 0.6, y + 1.2, zc + 8.4]), cyl_x(xm - 0.6, xm + 0.6, y, zc + 8.4, 1.2, 24)])
            parts.append(lug - cyl_x(xm - 0.7, xm - 0.3, y, zc + 8.4, 0.5, 16) - cyl_x(xm + 0.3, xm + 0.7, y, zc + 8.4, 0.5, 16))
        for sg in (-1.0, 1.0):                                                         # balance pads
            ya, yb = sorted((sg * 9.0, sg * 9.5))
            parts.append(box([xm - 1.5, ya, zc - 2.0], [xm + 1.5, yb, zc + 2.0]))
    return union(parts)


def scene_millrolls():
    L = ft(46.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, work_rolls(), "Cocoa Brown", (MR_CRADLE, "Silver"), 34.0, zd)
    _place(s, backup_roll(), "Cocoa Brown", (MR_CRADLE, "Silver"), 103.0, zd)
    return s


# ================================================================== 3. wire rod coils
RC_PAL = 1.4                 # timber pallet below, the coils dark steel above


def rod_coil(x, y, z, seed=1, H=12.6):
    """A loose-wound coil of wire rod standing on its end at (x, y) from z: the coil's wall with its
    turns standing out on the outside and in the eye, each turn wandering a little off round, and the
    four steel bands strapped through the eye and over the top."""
    rng = np.random.default_rng(seed)
    ri, ro, rw = 4.5, 5.5, 0.3
    parts = [M.cylinder(H, ro, ro, 96) - M.cylinder(H + 0.2, ri, ri, 96).translate([0, 0, -0.1])]
    zt = 0.4
    while zt < H - 0.3:
        dx, dy = (float(v) for v in rng.uniform(-0.18, 0.18, 2))
        parts.append(M.revolve(CS.circle(rw, 12).translate((ro - 0.05, 0.0)), 96).translate([dx, dy, zt]))
        parts.append(M.revolve(CS.circle(rw, 12).translate((ri + 0.05, 0.0)), 96).translate([dx, dy, zt]))
        zt += float(rng.uniform(0.42, 0.5))
    for k in range(4):                                                                 # bands
        t = math.degrees(k * math.pi / 2 + math.pi / 4)
        band = union([box([ri - 0.6, -0.3, 0.0], [ri - 0.25, 0.3, H + 0.3]), box([ro + 0.25, -0.3, 0.0], [ro + 0.6, 0.3, H + 0.3]),
                      box([ri - 0.6, -0.3, H - 0.01], [ro + 0.6, 0.3, H + 0.3])])
        parts.append(band.rotate([0, 0, t]))
    return union(parts).translate([x, y, z])


@solid
def coil_pallet():
    """Three wire rod coils standing on a timber pallet: the pallet's deck on three runners, and the
    coils on it, each a little different. Pallet brown, the coils dark steel."""
    z0 = RC_PAL
    parts = [box([0.0, y - 1.0, 0.0], [38.0, y + 1.0, 0.8]) for y in (-5.5, 0.0, 5.5)]
    parts.append(box([0.0, -7.0, 0.79], [38.0, 7.0, z0]))
    for i in range(3):
        parts.append(rod_coil(6.5 + i * 12.5, 0.0, z0 - 0.01, seed=3 + 7 * i))
    return union(parts)


def scene_rodcoils():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    for xp in (12.0, 68.0):
        for y in (-7.5, 7.5):
            _place(s, coil_pallet(), "Cocoa Brown", (RC_PAL, "Iron Gray Metallic"), xp + 19.0, zd, y=y)
    return s


# ================================================================== 5. mill engine flywheel
FW_R, FW_RI, FW_H = 18.0, 14.6, 3.0


@solid
def flywheel_half():
    """One half of a split mill engine flywheel, printed lying flat: the flanged rim with its joint
    pads and shrink links, three elliptical arms tapering to the hub, the half hub with its joint
    flange, bolts and keyway. Cast iron."""
    parts = []
    rim = (M.cylinder(FW_H, FW_R, FW_R, 192) - M.cylinder(FW_H + 0.2, FW_RI, FW_RI, 192).translate([0, 0, -0.1]))
    parts.append(rim)
    parts.append(M.cylinder(FW_H + 0.8, FW_RI + 0.9, FW_RI + 0.9, 192) - M.cylinder(FW_H + 1.0, FW_RI, FW_RI, 192).translate([0, 0, -0.1]))   # rim's inner flange
    parts.append(M.cylinder(FW_H + 1.6, 4.2, 4.2, 96) - M.cylinder(FW_H + 1.8, 2.2, 2.2, 96).translate([0, 0, -0.1]))   # hub
    for k in range(3):                                                                 # arms
        t = math.radians(30.0 + 60.0 * k)
        arm = M.hull_points([(4.0 * math.cos(t) + dx, 4.0 * math.sin(t) + dy, z) for dx, dy in
                             ((-1.1 * math.sin(t), 1.1 * math.cos(t)), (1.1 * math.sin(t), -1.1 * math.cos(t))) for z in (0.0, 2.6)] +
                            [(FW_RI * math.cos(t) + dx, FW_RI * math.sin(t) + dy, z) for dx, dy in
                             ((-0.7 * math.sin(t), 0.7 * math.cos(t)), (0.7 * math.sin(t), -0.7 * math.cos(t))) for z in (0.0, 2.0)])
        parts.append(arm)
    m = union(parts) ^ box([-30.0, 0.0, -1.0], [30.0, 30.0, 10.0])                     # the half
    adds = [m]
    for sg in (-1.0, 1.0):                                                             # rim joint pads and shrink links
        xa, xb = sorted((sg * (FW_RI - 0.4), sg * FW_R))
        adds.append(box([xa, 0.0, 0.0], [xb, 1.4, FW_H + 1.2]))
        for z in (1.0, 2.6):
            adds.append(box([xa + 0.5, 0.0, z], [xb - 0.5, 2.2, z + 0.6]))
        xa, xb = sorted((sg * 2.2, sg * 4.8))                                          # hub joint flange
        adds.append(box([xa, 0.0, 0.0], [xb, 1.2, FW_H + 1.6]))
        adds.append(bolt_z(sg * 3.6, 0.6, FW_H + 1.6, 0.35, 0.3))
    k = box([-0.5, 1.8, -0.1], [0.5, 2.6, FW_H + 1.8])                                 # keyway
    return union(adds) - k


def fw_crib():
    """A cribbing timber under the flywheel halves."""
    return box([0.0, -13.0, 0.0], [2.4, 13.0, 2.4])


def scene_flywheel():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    xc = L / 2
    for x in (xc - 16.0, xc - 6.0, xc + 6.0, xc + 16.0):
        F._put(s, "Cocoa Brown", fw_crib().translate([x - 1.2, 0.0, zd]))
    h = flywheel_half()
    F._put(s, "Black", h.rotate([0, 0, 90]).translate([xc - 1.0, 0.0, zd + 2.4]))     # split faces towards each other
    F._put(s, "Black", h.rotate([0, 0, -90]).translate([xc + 1.0, 0.0, zd + 2.4]))
    return s


# ================================================================== 4. Yankee dryer
YD_R, YD_L = 18.0, 44.0      # shell radius, shell face length (x 0 .. YD_L)
YD_HD = 2.2                  # how far each head's centre stands out beyond the shell end
YD_AXIS = 21.4               # the dryer's axis above the frame's bottom, assembled


def _yd_head_x(r, front):
    """The head's conical face: its x at radius r (from r 7 at the hub to r YD_R - 1.4 at the rim)."""
    f = (r - 7.0) / (YD_R - 1.4 - 7.0)
    return -YD_HD + (YD_HD - 0.6) * f if front else YD_L + YD_HD - (YD_HD - 0.6) * f


def _yankee(half):
    """One half of a Yankee dryer (axis on x, split at z = 0): the ground shell, the two cast heads with
    twelve triangular ribs each (45 degree flanks, so they print on the joint face) and their bolt
    circles, the journals and the steam joint flange at the front."""
    keep = (lambda m: upper(m)) if half > 0 else (lambda m: m ^ box([-500, -500, -500], [500, 500, 0.0]))
    sgz = 1.0 if half > 0 else -1.0
    prof = [(-YD_HD - 9.0, 0.0), (-YD_HD - 9.0, 3.2), (-YD_HD - 7.6, 3.2), (-YD_HD - 7.6, 4.4), (-YD_HD, 4.4), (-YD_HD, 7.0),
            (-0.6, YD_R - 1.4), (0.0, YD_R - 1.4), (0.0, YD_R), (YD_L, YD_R), (YD_L, YD_R - 1.4), (YD_L + 0.6, YD_R - 1.4),
            (YD_L + YD_HD, 7.0), (YD_L + YD_HD, 4.4), (YD_L + YD_HD + 8.0, 4.4), (YD_L + YD_HD + 8.0, 0.0)]
    parts = [rev_x(prof, 192)]
    for front in (True, False):
        out = -1.0 if front else 1.0
        pts = []
        for r in (7.4, YD_R - 2.0):
            xs = _yd_head_x(r, front)
            pts += [(xs - out * 0.1, -0.7, r), (xs - out * 0.1, 0.7, r), (xs + out * 0.7, 0.0, r)]
        rib = M.hull_points(pts)
        for k in range(12):
            parts.append(radial(rib, 360.0 * k / 12 + 15.0))
        xf = 0.0 if front else YD_L
        n = 40
        for k in range(n):                                                             # bolt circle on the shell's end ring
            t = 2 * math.pi * (k + 0.5) / n
            y, z = (YD_R - 0.7) * math.cos(t), (YD_R - 0.7) * math.sin(t)
            if z * sgz > 0.4:
                parts.append(bolt_x(xf, y, z, -1 if front else 1, 0.22))
    for k in range(8):                                                                 # steam joint flange bolts
        t = 2 * math.pi * (k + 0.5) / 8
        y, z = 2.5 * math.cos(t), 2.5 * math.sin(t)
        if z * sgz > 0.3:
            parts.append(bolt_x(-YD_HD - 9.0, y, z, -1, 0.25))
    return keep(union(parts))


@solid
def yankee_upper():
    """The Yankee's upper half, lying on its joint face."""
    return _yankee(1)


@solid
def yankee_lower():
    """The Yankee's lower half, turned over onto its joint face."""
    return _yankee(-1).rotate([180, 0, 0])


@solid
def yankee_frame():
    """The Yankee's shipping frame: two deep box beams, cross members, two saddles shaped to the shell,
    each lined with a timber pad, tie-down lugs."""
    L, yb, h = YD_L + 8.0, 10.6, 3.0
    xo = 4.0                                                                           # the shell's x = 0 on the frame
    parts = [box([0.0, sg * yb - 1.4, 0.0], [L, sg * yb + 1.4, h]) for sg in (-1.0, 1.0)]
    for x in (1.2, xo + 8.0, xo + YD_L / 2, xo + YD_L - 8.0, L - 1.2):
        parts.append(box([x - 1.4, -yb, 0.0], [x + 1.4, yb, h]))
    for xs in (xo + 8.0, xo + YD_L - 8.0):
        ytop = YD_R * math.sin(math.radians(38.0)) + 0.8
        sad = box([xs - 1.4, -ytop, h - 0.01], [xs + 1.4, ytop, YD_AXIS - YD_R * math.cos(math.radians(38.0))])
        parts.append(sad - cyl_x(xs - 1.5, xs + 1.5, 0.0, YD_AXIS, YD_R, 192))
    for x in (2.5, L - 2.5):
        for sg in (-1.0, 1.0):
            lug = union([box([x - 0.5, sg * yb - 0.9, h - 0.01], [x + 0.5, sg * yb + 0.9, h + 0.8]), cyl_x(x - 0.5, x + 0.5, sg * yb, h + 0.8, 0.9, 20)])
            parts.append(lug - cyl_x(x - 0.6, x - 0.25, sg * yb, h + 0.8, 0.4, 12) - cyl_x(x + 0.25, x + 0.6, sg * yb, h + 0.8, 0.4, 12))
    return union(parts)


def scene_yankee():
    L = ft(50.0)
    s = F._car(L, "car_black", kind="depressed", well=ft(30.0), W=ft(10.0))
    zw = F.deck("depressed")
    fr = yankee_frame()
    b = fr.bounding_box()
    x0 = L / 2 - (b[0] + b[3]) / 2
    F._put(s, "Black", fr.translate([x0, 0.0, zw]))
    for m in (_yankee(1), _yankee(-1)):
        F._put(s, "Silver", m.translate([x0 + 4.0, 0.0, zw + YD_AXIS]))
    return s


# ================================================================== 9. rolling mill housings
MH_W, MH_H, MH_T = 22.0, 40.0, 7.0   # width, height (standing), thickness: printed lying flat


@solid
def mill_housing():
    """A cast rolling mill stand housing, printed lying flat: the two posts with their cast ribs and
    window liner plates, the top crosshead with the screwdown nut boss and its bolts, the bottom
    crosshead with its feet and the shoe plate, the lifting holes in the posts. Cast steel."""
    W, H, T = MH_W, MH_H, MH_T
    ww, wy0, wy1 = 10.0, 6.0, H - 8.0                                                  # the window
    out = rrect(0.0, -W / 2, H, W / 2, 1.2)                                            # x along the housing's height
    parts = [ext_z(out - rrect(wy0, -ww / 2, wy1, ww / 2, 0.8), 0.0, T)]
    for sg in (-1.0, 1.0):                                                             # cast ribs down the posts' faces
        yc = sg * 7.2
        parts.append(box([wy0 - 1.0, yc - 0.6, T - 0.01], [wy1 + 1.0, yc + 0.6, T + 0.8]))
        ya, yb = sorted((sg * ww / 2, sg * (ww / 2 - 0.5)))                            # window liner plates
        parts.append(box([wy0 + 1.0, ya, 0.0], [wy1 - 1.0, yb, T]))
        for x in (wy0 + 3.0, wy1 - 3.0):                                               # liner bolts
            parts.append(bolt_z(x, sg * (ww / 2 - 0.25), T, 0.18, 0.15))
    parts.append(M.cylinder(1.2, 3.6, 3.6, 64).translate([H - 4.0, 0.0, T - 0.01]))    # screwdown nut boss
    for k in range(8):
        t = 2 * math.pi * k / 8
        parts.append(bolt_z(H - 4.0 + 3.0 * math.cos(t), 3.0 * math.sin(t), T + 1.19, 0.22, 0.25))
    parts.append(box([0.0, -W / 2 - 1.6, 0.0], [2.4, -W / 2 + 0.1, T]))               # feet
    parts.append(box([0.0, W / 2 - 0.1, 0.0], [2.4, W / 2 + 1.6, T]))
    parts.append(box([1.0, -ww / 2 + 0.5, T - 0.01], [wy0 - 0.4, ww / 2 - 0.5, T + 0.5]))   # shoe plate
    m = union(parts)
    for sg in (-1.0, 1.0):                                                             # lifting holes, sunk into the face
        m = m - M.cylinder(1.1, 0.9, 0.9, 32).translate([H * 0.55, sg * 9.4, T - 1.0])
    return m


def mh_crib():
    """A cribbing timber under the housings."""
    return box([0.0, -14.0, 0.0], [2.4, 14.0, 2.4])


def scene_millhousing():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x in (16.0, 34.0, 52.0, 88.0, 106.0, 124.0):
        F._put(s, "Cocoa Brown", mh_crib().translate([x - 1.2, 0.0, zd]))
    hsg = mill_housing()
    for x0 in (14.0, 86.0):
        F._put(s, "Gray", hsg.translate([x0, 0.0, zd + 2.4]))
    return s


# ================================================================== 6. jaw crusher
JC_SKID = 1.6                # black skid below, the crusher yellow above
JC_SHAFT = (10.0, 16.8)      # eccentric shaft (x, z) above the skid's bottom
JC_SHAFT_R = 1.6


@solid
def jaw_crusher():
    """A quarry jaw crusher on its skid, its flywheels shipped loose: the two side plates with their
    stiffening ribs, the front wall with the fixed jaw's teeth, the swing jaw (pitman) with its teeth
    hanging from the eccentric shaft, the shaft through its four bearing housings, the toggle plate and
    the tension rod with its spring at the back, lifting lugs. Skid black, the crusher yellow."""
    z0 = JC_SKID
    parts = [oil_skid(26.0, 20.0, z0)]
    sx, sz = JC_SHAFT
    side = poly([(1.0, z0 - 0.01), (25.0, z0 - 0.01), (25.0, z0 + 6.0), (sx + 4.0, sz + 1.0), (1.0, sz + 1.0)])
    for sg in (-1.0, 1.0):
        ya, yb = sorted((sg * 6.0, sg * 7.6))
        parts.append(along_y(side, ya, yb))
        for x in (3.0, 7.0, 15.0, 21.0):                                               # ribs on the side plates
            ztop = sz + 1.0 if x < sx + 4.0 else z0 + 6.0 + (25.0 - x) * (sz - 5.0 - z0) / (25.0 - sx - 4.0)
            r0, r1 = sorted((sg * 7.59, sg * 8.2))
            parts.append(box([x - 0.35, r0, z0 + 0.3], [x + 0.35, r1, ztop - 0.4]))
    parts.append(box([1.0, -6.01, z0 - 0.01], [3.6, 6.01, sz + 1.0]))                  # front wall
    for y in np.arange(-5.0, 5.01, 1.25):                                              # fixed jaw teeth
        parts.append(box([3.59, y - 0.3, z0 + 1.0], [4.1, y + 0.3, sz]))
    jaw = M.hull_points([(6.4, -5.8, z0 + 2.0), (8.8, -5.8, z0 + 2.0), (6.4, 5.8, z0 + 2.0), (8.8, 5.8, z0 + 2.0),
                         (sx - 2.0, -5.8, sz), (sx + 2.0, -5.8, sz), (sx - 2.0, 5.8, sz), (sx + 2.0, 5.8, sz)])
    parts.append(jaw)                                                                  # swing jaw
    for y in np.arange(-5.0, 5.01, 1.25):                                              # its teeth, leaning with it
        parts.append(M.hull_points([(7.0, y - 0.3, z0 + 3.0), (7.0, y + 0.3, z0 + 3.0), (5.9, y - 0.3, z0 + 3.0), (5.9, y + 0.3, z0 + 3.0),
                                    (sx - 1.4, y - 0.3, sz - 1.0), (sx - 1.4, y + 0.3, sz - 1.0), (sx - 2.5, y - 0.3, sz - 1.0), (sx - 2.5, y + 0.3, sz - 1.0)]))
    parts.append(box([6.4, -5.8, z0 - 0.01], [8.8, 5.8, z0 + 2.01]))                   # its toe on the skid for shipping
    parts.append(along_y(tear((sx, sz), JC_SHAFT_R, 40), -12.4, 12.4))                 # eccentric shaft
    for sg in (-1.0, 1.0):                                                             # bearing housings
        for yc in (sg * 6.8, sg * 9.0):
            ya, yb = yc - 0.8, yc + 0.8
            parts.append(box([sx - 2.4, ya, sz - 1.0], [sx + 2.4, yb, sz + 2.6]))
            parts.append(bolt_z(sx - 1.8, yc, sz + 2.6, 0.22, 0.2))
            parts.append(bolt_z(sx + 1.8, yc, sz + 2.6, 0.22, 0.2))
        ya, yb = sorted((sg * 7.59, sg * 9.8))
        parts.append(box([sx - 2.4, ya, z0 - 0.01], [sx + 2.4, yb, sz - 0.99]))      # pedestal under the outer bearing
    parts.append(box([8.79, -5.0, z0 + 2.6], [21.01, 5.0, z0 + 3.4]))                    # toggle plate, a level bridge
    parts.append(box([21.0, -6.01, z0 - 0.01], [25.0, 6.01, z0 + 6.0]))                # rear wall and toggle seat
    parts.append(along_x(tear((0.0, z0 + 1.6), 0.5, 16), 8.8, 25.0))                    # tension rod
    parts.append(cyl_x(25.0, 27.4, 0.0, z0 + 1.6, 1.1, 32))                            # its spring
    parts.append(along_x(keel(0.0, z0 + 1.6, 1.1, z0 - 0.01), 25.0, 27.4))
    for x in (2.0, 23.0):                                                              # lifting lugs
        zl = sz + 1.0 if x < 10 else z0 + 6.0
        for sg in (-1.0, 1.0):
            lug = union([box([x - 0.5, sg * 6.8 - 1.0, zl - 0.01], [x + 0.5, sg * 6.8 + 1.0, zl + 1.0]), cyl_x(x - 0.5, x + 0.5, sg * 6.8, zl + 1.0, 1.0, 24)])
            parts.append(lug - cyl_x(x - 0.6, x - 0.25, sg * 6.8, zl + 1.0, 0.42, 16) - cyl_x(x + 0.25, x + 0.6, sg * 6.8, zl + 1.0, 0.42, 16))
    return union(parts)


@solid
def crusher_flywheel():
    """One of the crusher's two flywheels, printed lying flat: the heavy rim with its V-belt grooves,
    six arms, the hub with its bore to slide over the shaft and the keyway. Black."""
    R, Rw, T = 7.0, 1.6, 2.4
    parts = [M.cylinder(T, R, R, 96) - M.cylinder(T + 0.2, R - Rw, R - Rw, 96).translate([0, 0, -0.1])]
    parts.append(M.cylinder(T + 0.4, 2.2, 2.2, 48))
    for k in range(6):
        t = math.degrees(2 * math.pi * k / 6)
        parts.append(box([2.0, -0.5, 0.0], [R - Rw + 0.1, 0.5, 1.6]).rotate([0, 0, t]))
    m = union(parts)
    for z in (0.5, 1.2, 1.9):                                                          # belt grooves
        m = m - (M.cylinder(0.25, R + 0.1, R + 0.1, 96) - M.cylinder(0.25, R - 0.3, R - 0.3, 96)).translate([0, 0, z])
    m = m - M.cylinder(T + 1.0, JC_SHAFT_R + 0.05, JC_SHAFT_R + 0.05, 40).translate([0, 0, -0.1])
    return m - box([JC_SHAFT_R - 0.2, -0.3, -0.1], [JC_SHAFT_R + 0.4, 0.3, T + 0.5])


def scene_crusher():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, jaw_crusher(), "Black", (JC_SKID, "Sunflower Yellow"), 50.0, zd)
    fw = crusher_flywheel()
    for x in (94.0, 112.0):
        F._put(s, "Black", fw.translate([x, 0.0, zd]))
    return s


# ================================================================== 7. tunnel boring machine cutterhead
TBM_R, TBM_T = 20.0, 3.0


@solid
def tbm_cutterhead():
    """A tunnel boring machine's cutterhead, printed lying on its back: the face plate with eight muck
    openings and their scraper teeth, the gauge rim with eight muck buckets and their lips, the centre
    block with its four twin disc cutters, and thirty disc cutters in their saddles spiralling out from
    the centre, each disc standing edge-on to its cutting path."""
    R, T = TBM_R, TBM_T
    parts = [M.cylinder(T, R, R, 192)]
    parts.append(M.cylinder(1.8, R, R - 1.6, 192).translate([0, 0, T - 0.01]) - M.cylinder(2.0, R - 2.0, R - 2.0, 192).translate([0, 0, T - 0.1]))   # gauge rim, its face chamfered
    m = union(parts)
    for k in range(8):                                                                 # muck openings
        t = math.degrees(2 * math.pi * k / 8 + math.pi / 8)
        slot = ext_z(rrect(6.0, -1.1, R - 3.2, 1.1, 1.0), -0.1, T + 2.0).rotate([0, 0, t])
        m = m - slot
        bucket = ext_z(rrect(R - 3.2, -1.6, R + 0.1, 1.6, 0.5), T - 0.6, T + 2.0).rotate([0, 0, t])
        m = m - bucket
    adds = [m]
    for k in range(8):                                                                 # scraper teeth and bucket lips
        t = 2 * math.pi * k / 8 + math.pi / 8
        for r in np.arange(7.5, R - 3.5, 2.4):
            for side in (-1.0, 1.0):
                ya, yb = sorted((side * 1.1, side * 1.8))
                tooth = box([r - 0.5, ya, T - 0.01], [r + 0.5, yb, T + 0.7])
                adds.append(tooth.rotate([0, 0, math.degrees(t)]))
        lip = box([R - 3.2, -1.6, T - 0.61], [R - 2.6, 1.6, T + 0.9])
        adds.append(lip.rotate([0, 0, math.degrees(t)]))
    adds.append(box([-3.0, -3.0, T - 0.01], [3.0, 3.0, T + 1.0]))                      # centre block
    def cutter(r, ang, w=0.5, rd=1.25):
        """A disc cutter in its saddle at radius r, angle ang (radians): the disc edge-on to its path."""
        sad = box([-0.9, -1.2, 0.0], [0.9, 1.2, 1.0])
        disc = cyl_x(-w / 2, w / 2, 0.0, 1.0, rd, 32) ^ box([-1, -2, 1.0], [1, 2, 3])
        hub = cyl_x(-0.8, 0.8, 0.0, 1.0, 0.45, 16) ^ box([-1, -2, 1.0], [1, 2, 3])
        unit = union([sad, disc, hub]).rotate([0, 0, 90.0])                             # disc plane along the path
        return unit.rotate([0, 0, math.degrees(ang)]).translate([r * math.cos(ang), r * math.sin(ang), T - 0.01])
    for k, (dx, dy) in enumerate(((-1.4, -1.4), (1.4, -1.4), (-1.4, 1.4), (1.4, 1.4))):   # twin centre cutters
        sad = box([dx - 0.9, dy - 0.9, T + 0.99], [dx + 0.9, dy + 0.9, T + 1.6])
        disc = cyl_y(dy - 0.25, dy + 0.25, dx, T + 1.6, 1.0, 32) ^ box([-5, -5, T + 1.6], [5, 5, T + 4])
        adds += [sad, disc]
    for k in range(30):                                                                # face cutters, spiralling out
        r = 4.8 + (R - 6.4) * (k + 0.5) / 30
        margin = max(22.5 - math.degrees(3.1 / r), 0.0) if r > 5.8 else 20.0             # clear of the muck openings
        spread = ((k * 7) % 5 - 2) / 2.0
        ang = math.radians(45.0 * (k % 8) + margin * spread)
        adds.append(cutter(r, ang))
    return union(adds)


@solid
def tbm_cradle():
    """The cutterhead's shipping cradle: a base with a curved saddle the cutterhead stands in on edge,
    and raking braces each side. Black."""
    R = TBM_R
    parts = [box([-4.0, -18.0, 0.0], [4.0, 18.0, 2.0])]
    sad = box([-2.0, -13.0, 1.99], [TBM_T + 2.2 - 0.6, 13.0, 7.0]) - cyl_x(-3.0, TBM_T + 3.0, 0.0, R + 2.4, R + 0.05, 192)
    parts.append(sad.translate([-(TBM_T + 0.2) / 2, 0.0, 0.0]))
    for sg in (-1.0, 1.0):                                                             # braces
        parts.append(M.hull_points([(-4.0, sg * 15.0, 2.0), (-4.0, sg * 17.0, 2.0), (-2.6, sg * 13.0, 2.0), (-2.6, sg * 15.0, 2.0),
                                    (-2.6, sg * 13.0, 9.0), (-2.6, sg * 13.8, 9.0), (-2.2, sg * 13.0, 9.0), (-2.2, sg * 13.8, 9.0)]))
    return union(parts)


def scene_tbm():
    L = ft(40.0)
    s = F._car(L, "car_black", kind="depressed", well=ft(24.0), W=ft(10.0))
    zw = F.deck("depressed")
    cr = tbm_cradle()
    F._put(s, "Black", cr.translate([L / 2, 0.0, zw]))
    ch = tbm_cutterhead().rotate([0, -90, 0])                                          # standing on edge, face to the car's end
    b = ch.bounding_box()
    F._put(s, "Red", ch.translate([L / 2 - (b[0] + b[3]) / 2, 0.0, zw + 2.4 - b[2]]))
    return s


# ================================================================== 8. overhead crane
OC_GL = 120.0                # girder length
OC_CHOCK = 1.6               # timber chocks below, the end trucks yellow above


@solid
def crane_girder():
    """One of the bridge crane's box girders, printed upright: the box with its side stiffeners, the
    crane rail on its top flange with its clips, the bolted end connection plates and the walkway
    brackets along one side. Crane yellow."""
    L, w, h = OC_GL, 5.0, 8.0
    parts = [box([0.0, -w / 2, 0.0], [L, w / 2, h])]
    parts.append(box([0.0, -w / 2 - 0.4, h - 0.6], [L, w / 2 + 0.4, h]))               # top flange
    parts.append(box([0.0, -w / 2 - 0.4, 0.0], [L, w / 2 + 0.4, 0.6]))                 # bottom flange
    for x in np.arange(5.0, L - 4.0, 5.0):                                             # stiffeners
        for sg in (-1.0, 1.0):
            ya, yb = sorted((sg * w / 2, sg * (w / 2 + 0.35)))
            parts.append(box([x - 0.25, ya, 0.6], [x + 0.25, yb, h - 0.6]))
    parts.append(box([1.0, -0.5, h - 0.01], [L - 1.0, 0.5, h + 0.7]))                  # crane rail
    parts.append(box([1.0, -0.8, h - 0.01], [L - 1.0, 0.8, h + 0.2]))
    for x in np.arange(4.0, L - 3.0, 8.0):                                             # rail clips
        parts.append(box([x - 0.4, -1.3, h - 0.01], [x + 0.4, 1.3, h + 0.35]))
    for x0, d in ((0.0, -1), (L, 1)):                                                  # end connection plates
        xa, xb = sorted((x0, x0 + d * 0.6))
        parts.append(box([xa, -w / 2 - 1.2, 0.0], [xb, w / 2 + 1.2, h]))
        for y in (-w / 2 - 0.6, w / 2 + 0.6):
            for z in (1.5, 4.0, 6.5):
                parts.append(bolt_x(x0 + d * 0.6, y, z, d, 0.22))
    for x in np.arange(10.0, L - 9.0, 15.0):                                           # walkway brackets, 45 degree knees
        parts.append(M.hull_points([(x - 0.3, w / 2 + 0.3, h - 0.6), (x + 0.3, w / 2 + 0.3, h - 0.6), (x - 0.3, w / 2 + 0.3, h - 2.6),
                                    (x + 0.3, w / 2 + 0.3, h - 2.6), (x - 0.3, w / 2 + 2.3, h - 0.6), (x + 0.3, w / 2 + 2.3, h - 0.6)]))
    return union(parts)


@solid
def crane_end_truck():
    """One of the crane's end trucks on its timber sill: the box frame, the two wheels with their
    flanges and axle caps showing on both sides, the drive's gear reducer and motor on the outside, the
    bumpers at both ends and the girder connection seat on top. Sill brown, the truck yellow."""
    z0 = OC_CHOCK
    L, w = 30.0, 3.6
    zc = z0 + 2.2                                                                       # wheel centres
    parts = [box([0.0, -4.6, 0.0], [L, 4.6, z0])]                                      # timber sill
    parts.append(box([0.6, -w / 2, z0 - 0.01], [L - 0.6, w / 2, zc + 5.0]))            # frame
    for x in (4.0, L - 4.0):                                                           # wheels showing through the frame
        for sg in (-1.0, 1.0):
            parts.append(boss_y(x, sg * w / 2, zc, 2.0, sg * 0.4, 48))
            parts.append(boss_y(x, sg * (w / 2 + 0.4), zc, 0.9, sg * 0.4, 24))         # axle cap
    parts.append(box([6.0, w / 2 - 0.01, z0 - 0.01], [12.0, w / 2 + 2.6, zc + 3.6]))   # gear reducer
    parts.append(cyl_x(12.0, 17.0, w / 2 + 1.3, zc + 1.6, 1.4, 32))                    # motor
    parts.append(along_x(keel(w / 2 + 1.3, zc + 1.6, 1.4, z0 - 0.01), 12.0, 17.0))
    for x0, d in ((0.6, -1), (L - 0.6, 1)):                                            # bumpers
        xa, xb = sorted((x0, x0 + d * 1.6))
        parts.append(along_x(tear((0.0, zc + 3.0), 0.9, 24), xa, xb))
    parts.append(box([10.0, -w / 2 - 0.4, zc + 4.99], [20.0, w / 2 + 0.4, zc + 5.6]))  # girder seat
    return union(parts)


@solid
def hoist_crate():
    """The crated hoist trolley: a timber crate with its battens, corner posts, skids and the stencil
    board."""
    L, W, H = 22.0, 13.0, 10.0
    parts = [box([0.0, -W / 2, 0.0], [L, W / 2, H])]
    for y in (-W / 2 + 1.6, 0.0, W / 2 - 1.6):                                          # skids
        parts.append(box([-0.4, y - 0.8, 0.0], [L + 0.4, y + 0.8, 1.2]))
    for sg in (-1.0, 1.0):                                                             # battens and corner posts
        ya, yb = sorted((sg * W / 2, sg * (W / 2 + 0.3)))
        for z in (1.6, H - 0.8):
            parts.append(box([0.0, ya, z], [L, yb, z + 0.8]))
        for x in (0.0, L / 2 - 0.4, L - 0.8):
            parts.append(box([x, ya, 1.2], [x + 0.8, yb, H]))
        parts.append(M.hull_points([(1.0, ya, 2.4), (1.0, yb, 2.4), (1.8, ya, 2.4), (1.8, yb, 2.4),
                                    (L / 2 - 1.2, ya, H - 0.8), (L / 2 - 1.2, yb, H - 0.8), (L / 2 - 0.4, ya, H - 0.8), (L / 2 - 0.4, yb, H - 0.8)]))
    parts.append(box([L / 2 + 2.0, -W / 2 - 0.2, 4.0], [L - 2.0, -W / 2 + 0.01, 6.6]))  # stencil board
    for x in (6.0, 16.0):                                                              # lid battens
        parts.append(box([x - 0.4, -W / 2, H - 0.01], [x + 0.4, W / 2, H + 0.3]))
    return union(parts)


def oc_dunnage():
    """A dunnage timber under the girders."""
    return box([0.0, -9.0, 0.0], [2.4, 9.0, 2.4])


def scene_crane():
    L = ft(60.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x in (8.0, 40.0, 72.0, 104.0, 128.0):
        F._put(s, "Cocoa Brown", oc_dunnage().translate([x - 1.2, 0.0, zd]))
    g = crane_girder()
    for y in (-4.6, 4.6):
        F._put(s, "Sunflower Yellow", g.translate([6.0, y, zd + 2.4]))
    _place(s, crane_end_truck(), "Cocoa Brown", (OC_CHOCK, "Sunflower Yellow"), 152.0, zd, y=-7.0)
    _place(s, crane_end_truck(), "Cocoa Brown", (OC_CHOCK, "Sunflower Yellow"), 152.0, zd, y=7.0)
    F._put(s, "Cocoa Brown", hoist_crate().translate([168.0, 0.0, zd]))
    return s


# ================================================================== 10. conveyor equipment
CV_AXIS = 8.6                # the pulley's axis above the skid's bottom, assembled
CV_PAL = 1.2                 # timber pallet below, the idlers green above


def _pulley(half):
    """One half of a lagged conveyor head pulley assembly (axis on x, split at z = 0): the shaft, the
    drum with its end discs and hubs, the grooved rubber lagging, and the two pillow block bearings
    with their caps, webs and bolted bases."""
    keep = (lambda m: upper(m)) if half > 0 else (lambda m: m ^ box([-500, -500, -500], [500, 500, 0.0]))
    prof = [(-14.0, 0.0), (-14.0, 1.6), (-9.2, 1.6), (-9.2, 2.6), (-8.0, 2.6), (-8.0, 6.0), (-7.6, 6.0), (-7.6, 6.4),
            (7.6, 6.4), (7.6, 6.0), (8.0, 6.0), (8.0, 2.6), (9.2, 2.6), (9.2, 1.6), (14.0, 1.6), (14.0, 0.0)]
    m = rev_x(prof, 144)
    for k in range(20):                                                                # lagging grooves, along the drum
        t = 360.0 * (k + 0.5) / 20
        m = m - radial(box([-7.0, -0.2, 6.15], [7.0, 0.2, 6.6]), t)
    for x in (-3.8, 0.0, 3.8):                                                         # and round it
        m = m - (cyl_x(x - 0.2, x + 0.2, 0.0, 0.0, 6.6, 144) - cyl_x(x - 0.3, x + 0.3, 0.0, 0.0, 6.15, 144))
    parts = [m]
    for xb in (-11.5, 11.5):                                                           # pillow blocks
        parts.append(cyl_x(xb - 1.2, xb + 1.2, 0.0, 0.0, 2.6, 48))
        if half < 0:
            parts.append(box([xb - 1.2, -1.6, -4.2], [xb + 1.2, 1.6, -1.0]))           # web
            parts.append(box([xb - 1.4, -3.6, -4.2], [xb + 1.4, 3.6, -3.2]))           # base
            for sg in (-1.0, 1.0):                                                     # gussets over the base (under it, printing)
                parts.append(M.hull_points([(xb - 1.2, sg * 1.6, -1.0), (xb + 1.2, sg * 1.6, -1.0), (xb - 1.4, sg * 1.6, -3.21),
                                            (xb + 1.4, sg * 1.6, -3.21), (xb - 1.4, sg * 3.6, -3.21), (xb + 1.4, sg * 3.6, -3.21)]))
        else:
            for y in (-1.9, 1.9):
                parts.append(M.cylinder(0.32, 0.28, 0.28, 6).translate([xb, y, 1.7]))   # cap bolts
            parts.append(M.cylinder(0.6, 0.35, 0.35, 12).translate([xb, 0.0, 2.55]))    # grease fitting
    return keep(union(parts))


@solid
def pulley_upper():
    """The head pulley's upper half, lying on its split face."""
    return _pulley(1)


@solid
def pulley_lower():
    """The head pulley's lower half, turned over onto its split face (the pillow block bases on top)."""
    return _pulley(-1).rotate([180, 0, 0])


@solid
def pulley_skid():
    """The pulley's shipping skid: a steel frame with the two pedestals the pillow blocks bolt to, a
    timber chock under the drum, tie-down lugs. Gray."""
    L, W, h = 32.0, 12.0, 1.6
    parts = [oil_skid(L, W, h, -L / 2)]
    for xb in (-11.5, 11.5):
        parts.append(box([xb - 1.6, -4.0, h - 0.01], [xb + 1.6, 4.0, CV_AXIS - 4.2]))
    parts.append(box([-3.0, -4.0, h - 0.01], [3.0, 4.0, CV_AXIS - 6.4 - 0.2]))        # chock under the drum
    return union(parts)


def _idler_set(x):
    """A 45 degree troughing idler set standing across the belt line at x: the base angle, the four
    brackets, the centre roll and the two wing rolls."""
    parts = [box([x - 1.2, -7.4, 0.0], [x + 1.2, 7.4, 0.5])]
    for y, h in ((-7.0, 6.6), (-2.6, 2.6), (2.6, 2.6), (7.0, 6.6)):
        parts.append(box([x - 0.3, y - 0.45, 0.49], [x + 0.3, y + 0.45, h]))
    parts.append(along_y(tear((x, 2.0), 0.85, 24), -2.6, 2.6))
    for sg in (-1.0, 1.0):
        roll = M.cylinder(6.1, 0.85, 0.85, 24).rotate([-45.0 * sg, 0, 0])
        parts.append(roll.translate([x, sg * 2.3, 2.2]))
    return union(parts)


@solid
def idler_pallet():
    """Four troughing idler sets standing on a timber pallet in a row: base angles, brackets, centre
    and wing rolls. Pallet brown, the idlers green."""
    z0 = CV_PAL
    parts = [box([0.0, y - 1.0, 0.0], [17.0, y + 1.0, 0.7]) for y in (-6.5, 0.0, 6.5)]
    parts.append(box([0.0, -8.0, 0.69], [17.0, 8.0, z0]))
    for i in range(4):
        parts.append(_idler_set(2.3 + i * 4.1).translate([0, 0, z0 - 0.01]))
    return union(parts)


def scene_conveyor():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    sk = pulley_skid()
    xs = 32.0
    F._put(s, "Gray", sk.translate([xs, 0.0, zd]))
    for m in (_pulley(1), _pulley(-1)):
        F._put(s, "Black", m.translate([xs, 0.0, zd + CV_AXIS]))
    for x in (70.0, 92.0):
        _place(s, idler_pallet(), "Cocoa Brown", (CV_PAL, "Mistletoe Green"), x, zd)
    return s


SCENES = {"ladle": scene_ladle, "millrolls": scene_millrolls, "rodcoils": scene_rodcoils, "flywheel": scene_flywheel,
          "yankee": scene_yankee, "millhousing": scene_millhousing,
          "crusher": scene_crusher, "tbm": scene_tbm, "crane": scene_crane, "conveyor": scene_conveyor}
