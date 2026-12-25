"""Flatcar loads: the railroad shop batch (LOADS_RAILSHOP.md), more in the line of the first fine-detail
loads (the locomotive engine, the steam drivers, the truck castings). Made for the 0.2 mm nozzle at
0.10 mm layers, to the rules in hoarch.flatloads3: every overhang 45 degrees or less (or 0.5 mm or less),
horizontal round things as teardrops or sunk in their blocking to their 45 degree line, nothing
floating, no sealed pockets, colour changes on the 0.2 mm grid, at most one per piece. Generic
hardware: no railroad, builder or maker marks. Local z is up from the bed; HO sizes.

Each load's scene is in SCENES at the bottom; the pack entries are in hoarch.loads5."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, ft, inch, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads4 import _pallet, rev_z
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, tear

S2 = math.sqrt(2.0)


def cyl_y(y0, y1, x, z, r, seg=40):
    return M.cylinder(y1 - y0, r, r, seg).rotate([-90, 0, 0]).translate([x, y0, z])


def skirted(c, n, r, h, seg=32):
    """A round boss of radius r standing h proud of a face at point c with outward normal n (a unit
    vector square to x), skirted back to the face at 45 degrees on its -x side: in a piece that prints
    standing on its rear end (+x up), its underside then never overhangs."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    a = math.degrees(math.atan2(n[1], n[2]))                 # turn +z onto n (n lies in the y-z plane)
    disc = M.cylinder(0.01, r, r, seg).rotate([-a, 0, 0])

    def at(p):
        return disc.translate(list(p))
    return M.batch_hull([at(c + n * h), at(c - n * 0.01), at(c - n * 0.01 - np.array([h + 0.01, 0, 0]))])


# ================================================================== 7. steam locomotive cylinder saddle
CY_R = inch(17)              # cylinder barrel radius (a 26 in bore)
CY_Y, CY_Z = inch(44), 6.0   # cylinder centre lines
CY_L = 12.0                  # barrel length, rear face to front flange
VC_R = inch(11)              # valve chest (14 in piston valves)
VC_Y, VC_Z = inch(41), 13.0
VC_L = 12.6
SB_R = inch(43)              # the smokebox the saddle carries
SB_Z = 11.0 + SB_R           # its centre: the seat's lowest point is 11 mm up
SD_L = 10.4                  # saddle body length
SD_W = 11.0                  # saddle body half width
SD_TOP = 16.0                # the seat's flat lands
FR_Y0, FR_Y1 = 5.0, 5.0 + inch(6)   # the bar frames' slots


def _saddle_assembled():
    """The cylinder and saddle casting in its working pose: x forward from the rear face, y across, z up
    from the frame seats. Both cylinders with their front heads, bolt circles and drain cocks; both valve
    chests with their heads and tail-rod bosses; the saddle with the smokebox seat, its bolting lands and
    bolt rows, the exhaust pad, the frame slots and the frame bolts; the steam pipe flanges on the chests;
    the cast lifting lugs."""
    parts = []
    sec = poly([(-SD_W, 0.0), (SD_W, 0.0), (SD_W, SD_TOP), (-SD_W, SD_TOP)])
    seat = CS.circle(SB_R, 192).translate((0.0, SB_Z))
    slots = [poly([(s * FR_Y0, -1.0), (s * FR_Y1, -1.0), (s * FR_Y1, 3.0), (s * FR_Y0, 3.0)]) for s in (-1.0, 1.0)]
    saddle = sec - seat
    for sl in slots:
        saddle = saddle - sl
    parts.append(along_x(saddle, 0.0, SD_L))
    for s in (-1.0, 1.0):
        yc, yv = s * CY_Y, s * VC_Y
        parts.append(cyl_x(0.0, CY_L, yc, CY_Z, CY_R, 128))                                    # cylinder barrel
        parts.append(M.cylinder(0.4, CY_R, CY_R + 0.4, 128).rotate([0, 90, 0]).translate([CY_L - 0.01, yc, CY_Z]))
        parts.append(cyl_x(CY_L + 0.39, CY_L + 0.7, yc, CY_Z, CY_R + 0.4, 128))                # front head flange
        parts.append(cyl_x(CY_L + 0.69, CY_L + 1.1, yc, CY_Z, CY_R - 0.7, 96))                  # front head cover
        parts.append(cyl_x(CY_L + 1.09, CY_L + 1.6, yc, CY_Z, 1.3, 48))                         # its centre boss
        for k in range(16):
            t = 2 * math.pi * (k + 0.5) / 16
            parts.append(bolt_x(CY_L + 0.7, yc + (CY_R + 0.05) * math.cos(t), CY_Z + (CY_R + 0.05) * math.sin(t), 1, 0.2))
        for xd in (1.0, CY_L - 1.0):                                                              # drain cocks
            parts.append(skirted([xd, yc, CY_Z - CY_R + 0.3], [0, 0, -1], 0.42, 1.2, 16))
        parts.append(cyl_x(0.0, VC_L, yv, VC_Z, VC_R, 96))                                       # valve chest
        parts.append(M.cylinder(0.4, VC_R, VC_R + 0.4, 96).rotate([0, 90, 0]).translate([VC_L - 0.01, yv, VC_Z]))
        parts.append(cyl_x(VC_L + 0.39, VC_L + 0.7, yv, VC_Z, VC_R + 0.4, 96))
        parts.append(cyl_x(VC_L + 0.69, VC_L + 1.5, yv, VC_Z, 1.0, 40))                          # tail-rod boss
        for k in range(10):
            t = 2 * math.pi * (k + 0.5) / 10
            parts.append(bolt_x(VC_L + 0.7, yv + (VC_R + 0.05) * math.cos(t), VC_Z + (VC_R + 0.05) * math.sin(t), 1, 0.18))
        for xr in (3.0, 9.0):                                                                     # chest bands
            parts.append(cyl_x(xr - 0.3, xr + 0.3, yv, VC_Z, VC_R + 0.25, 96))
        ztop = VC_Z + VC_R                                                                        # steam pipe flange
        parts.append(skirted([6.5, yv, ztop - 0.6], [0, 0, 1], 1.6, 1.1))
        parts.append(skirted([6.5, yv, ztop + 0.49], [0, 0, 1], 2.1, 0.4))
        for k in range(8):
            t = 2 * math.pi * (k + 0.5) / 8
            parts.append(bolt_z(6.5 + 1.75 * math.cos(t), yv + 1.75 * math.sin(t), ztop + 0.89, 0.17, 0.2))
        for xl in (2.0, CY_L - 2.6):                                                              # cast lifting lugs
            zb = CY_Z + CY_R - 0.6                                                                # (its back slopes at 45)
            lug = along_y(poly([(xl, zb), (xl + 2.6, zb), (xl + 2.6, zb + 2.2), (xl + 2.2, zb + 2.2)]),
                          yc + s * 2.0 - 0.4, yc + s * 2.0 + 0.4)
            eye = cyl_y(yc + s * 2.0 - 0.5, yc + s * 2.0 + 0.5, xl + 1.9, zb + 1.5, 0.35, 16)
            parts.append(lug - eye)
        ya, yb = sorted((s * (SD_W - 0.01), s * (SD_W + 1.2)))                                    # seat bolting lands
        parts.append(box([0.0, ya, SD_TOP - 1.4], [SD_L, yb, SD_TOP]))
        for x in np.arange(1.0, SD_L, 1.4):
            parts.append(bolt_z(x, s * (SD_W + 0.55), SD_TOP, 0.2, 0.22))
        for x in np.arange(1.2, SD_L, 1.6):                                                       # frame bolts
            for z in (0.8, 2.0):
                parts.append(bolt_y(x, s * SD_W, z, s, 0.22))
    parts.append(skirted([5.2, 0.0, 10.7], [0, 0, 1], 2.2, 0.7))                                  # exhaust pad
    for k in range(6):
        t = 2 * math.pi * k / 6
        parts.append(bolt_z(5.2 + 1.8 * math.cos(t), 1.8 * math.sin(t), 11.4, 0.17, 0.2))
    for y in (-7.5, 0.0, 7.5):                                                                    # ribs on the front face
        zt = SB_Z - math.sqrt(SB_R ** 2 - y * y)
        parts.append(box([SD_L - 0.01, y - 0.35, 3.0], [SD_L + 0.5, y + 0.35, zt - 0.2]))
    cuts = []
    for s in (-1.0, 1.0):                                       # the bores open in the rear face, their ends coned
        for yc, zc, rb, rs, n in ((s * CY_Y, CY_Z, CY_R - 0.9, CY_R - 0.45, 12), (s * VC_Y, VC_Z, VC_R - 0.8, VC_R - 0.4, 8)):
            bore = M.cylinder(5.0, rb, rb, 96) + M.cylinder(rb, rb, 0.0, 96).translate([0, 0, 4.99])
            cuts.append(bore.rotate([0, 90, 0]).translate([-0.01, yc, zc]))
            for k in range(n):                                  # stud holes round each bore
                t = 2 * math.pi * (k + 0.5) / n
                cuts.append(cyl_x(-0.01, 1.0, yc + rs * math.cos(t), zc + rs * math.sin(t), 0.17, 12))
    return (union(parts) - union(cuts)) ^ box([0.0, -50, -50], [50, 50, 50])   # the rear face prints on the bed


@solid
def cylinder_saddle():
    """The casting standing on its rear face, so every cylinder, chest and seat line prints upright."""
    m = _saddle_assembled().rotate([0, -90, 0])
    b = m.bounding_box()
    return m.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])


@solid
def saddle_crib():
    """A cribbing timber under the casting."""
    return box([-1.2, -16.0, 0.0], [1.2, 16.0, 2.4])


CS_PAL = 2.4                 # the parts pallet: brown below, machined steel above


@solid
def motion_pallet():
    """The machined parts that go with the casting, on a pallet: two crossheads lying on their sides
    (shoes, wrist-pin hub, rod socket, oil cups), four guide bars with their bolting ends, two front
    cylinder head covers with their bolt circles, two valve chest bushings standing on end with their
    ports. Pallet brown, the steel above."""
    L, W = 30.0, 22.0
    z0 = CS_PAL
    parts = [_pallet(L, W)]
    for yc in (-6.8, -2.0):                                                                       # crossheads
        x0 = 2.0
        parts.append(box([x0, yc - 1.1, z0 - 0.01], [x0 + 4.2, yc + 1.1, z0 + 1.6]))
        for s in (-1.0, 1.0):
            ya, yb = sorted((yc + s * 1.09, yc + s * 1.55))
            parts.append(box([x0 - 0.3, ya, z0 - 0.01], [x0 + 4.5, yb, z0 + 1.0]))
        parts.append(M.cylinder(0.5, 0.85, 0.85, 32).translate([x0 + 1.5, yc, z0 + 1.59]))
        parts.append(box([x0 + 4.19, yc - 0.7, z0 - 0.01], [x0 + 5.2, yc + 0.7, z0 + 1.3]))
        parts.append(M.cylinder(0.6, 0.3, 0.3, 12).translate([x0 + 3.2, yc, z0 + 1.59]))
    for k, yc in enumerate((2.0, 3.8, 5.6, 7.4)):                                                 # guide bars
        x0 = 1.5
        parts.append(box([x0, yc - 0.6, z0 - 0.01], [x0 + 16.0, yc + 0.6, z0 + 0.8]))
        for xe in (x0, x0 + 14.0):
            parts.append(box([xe, yc - 0.8, z0 - 0.01], [xe + 2.0, yc + 0.8, z0 + 1.1]))
            parts.append(bolt_z(xe + 1.0, yc, z0 + 1.1, 0.2, 0.2))
    for xc, yc in ((22.0, -5.0), (22.0, 5.0)):                                                    # head covers
        cover = M.cylinder(0.6, 4.2, 4.2, 96).translate([xc, yc, z0 - 0.01])
        cover = cover + M.cylinder(0.6, 1.4, 1.4, 48).translate([xc, yc, z0 + 0.58])
        for k in range(16):
            t = 2 * math.pi * (k + 0.5) / 16
            cover = cover - M.cylinder(0.4, 0.22, 0.22, 12).translate([xc + 3.75 * math.cos(t), yc + 3.75 * math.sin(t), z0 + 0.3])
        parts.append(cover)
    for xc, yc in ((10.0, -6.0), (14.5, -6.0)):                                                   # valve bushings
        bush = M.cylinder(2.2, 2.0, 2.0, 64).translate([xc, yc, z0 - 0.01]) - M.cylinder(2.4, 1.6, 1.6, 64).translate([xc, yc, z0 + 0.4])
        for k in range(8):
            t = math.degrees(2 * math.pi * k / 8)
            bush = bush - box([1.7, -0.25, z0 + 0.9], [2.1, 0.25, z0 + 1.6]).rotate([0, 0, t]).translate([xc, yc, 0])
        parts.append(bush)
    return union(parts)


def scene_saddle():
    """Two castings, each with its front heads towards the nearer end of the car, on their cribs; the parts
    pallet between them."""
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    cast = _saddle_assembled()
    for xr, d in ((22.0, -1.0), (L - 22.0, 1.0)):               # xr: the rear face; d: the way the front faces
        m = cast if d > 0 else cast.mirror([1, 0, 0])
        for xc in (xr + d * 2.4, xr + d * (SD_L - 2.4)):
            F._put(s, "Cocoa Brown", saddle_crib().translate([xc, 0.0, zd]))
        F._put(s, "Brown", m.translate([xr, 0.0, zd + 2.4]))
    _place(s, motion_pallet(), "Cocoa Brown", (CS_PAL, "Silver"), L / 2, zd)
    return s


# ================================================================== 3. power assembly racks
PA_RACK = 2.4                # the rack's deck: orange below, the assemblies' steel above
PA_PITCH = 4.6               # assemblies side by side
PA_N = 6


def _power_assembly(yc):
    """One engine power assembly lying on its side along x, head outboard at x = 0: the cylinder head with
    its rocker shaft, three rocker arms and hold-down crab, the exhaust port flange on top; the liner with
    its water jacket, sealing flange and the belt of air ports; the piston skirt with its ring grooves;
    the connecting rod (I section, standing on edge) and the big end with its cap, split line and bolts.
    Round parts are teardrops; everything below the deck top is trimmed off."""
    z0 = PA_RACK
    Z = z0 + 1.9                                                                                  # axis height
    parts = [box([0.4, yc - 1.9, z0 - 0.01], [2.2, yc + 1.9, z0 + 3.8])]                         # cylinder head
    parts.append(box([0.0, yc - 1.4, Z - 1.2], [0.41, yc + 1.4, Z + 1.4]))                       # rocker pad
    parts.append(along_y(tear((-0.25, Z + 0.7), 0.35, 16), yc - 1.6, yc + 1.6))                 # rocker shaft
    for dy in (-0.9, 0.0, 0.9):                                                                   # rocker arms
        arm = M.hull_points([(x, yc + dy + sy, z) for sy in (-0.2, 0.2)
                             for (x, z) in ((0.01, Z - 1.1), (0.01, Z + 1.3), (-0.6, Z + 1.3), (-0.6, Z - 0.5))])
        parts.append(arm)
    for dz in (-0.9, 0.9):                                                                        # crab studs
        parts.append(bolt_x(0.0, yc + 1.2 * (1 if dz > 0 else -1), Z + dz * 0.5, -1, 0.2))
    parts.append(box([0.8, yc - 0.8, z0 + 3.79], [2.0, yc + 0.8, z0 + 4.1]))                     # exhaust flange
    for bx, by in ((0.95, -0.6), (0.95, 0.6), (1.85, -0.6), (1.85, 0.6)):
        parts.append(bolt_z(bx, yc + by, z0 + 4.1, 0.13, 0.16))
    parts.append(along_x(tear((yc, Z), 2.04, 48), 2.19, 3.6))                                    # water jacket
    parts.append(along_x(tear((yc, Z), 2.3, 48), 3.59, 4.0))                                      # sealing flange
    parts.append(along_x(tear((yc, Z), 1.68, 48), 3.99, 9.8))                                     # liner
    parts.append(along_x(tear((yc, Z), 1.5, 48), 9.79, 11.0))                                     # piston skirt
    parts.append(box([10.9, yc - 0.25, Z - 0.55], [14.7, yc + 0.25, Z + 0.55]))                  # rod web
    for zf in (Z - 0.7, Z + 0.4):                                                                 # rod flanges
        parts.append(box([10.9, yc - 0.5, zf], [14.7, yc + 0.5, zf + 0.3]))
    parts.append(box([14.6, yc - 0.75, z0 - 0.01], [16.4, yc + 0.75, Z + 1.6]))                   # big end
    for dz in (-1.0, 1.0):
        parts.append(bolt_x(16.4, yc, Z + dz, 1, 0.22))
    m = union(parts)
    cuts = [box([15.45, yc - 0.8, z0], [15.6, yc + 0.8, Z + 1.7])]                               # cap split line
    for sy in (-1.0, 1.0):                                                                        # bearing shells
        ring = cyl_y(0, 0.15, 15.5, Z + 0.1, 1.0, 32) - cyl_y(-0.1, 0.25, 15.5, Z + 0.1, 0.8, 32)
        cuts.append(ring.translate([0, yc + sy * 0.75 - (0.15 if sy > 0 else 0.0), 0]))
    for k in range(-4, 5):                                                                        # air port belt
        t = math.pi / 2 + k * math.pi / 10
        port = box([6.0, -0.15, 1.45], [6.8, 0.15, 1.9]).rotate([math.degrees(t) - 90, 0, 0])
        cuts.append(port.translate([0, yc, Z]))
    for xg in (10.2, 10.6):                                                                       # ring grooves
        cuts.append(cyl_x(xg, xg + 0.12, yc, Z, 1.6, 48) - cyl_x(xg - 0.1, xg + 0.22, yc, Z, 1.38, 48))
    m = m - union(cuts)
    return m ^ box([-5, yc - 3, z0 - 0.01], [25, yc + 3, 20])


@solid
def power_rack():
    """Six power assemblies on their steel shipping rack: the deck with its channel edges, fork pockets
    and corner lifting lugs, two steel saddles under each liner with hold-down straps and their nuts.
    Rack orange, the assemblies steel."""
    z0 = PA_RACK
    Z = z0 + 1.9
    W = PA_N * PA_PITCH + 1.2
    x0, x1 = -1.0, 17.2
    deck = box([x0, -W / 2, 0.0], [x1, W / 2, z0])
    cuts = []
    for s in (-1.0, 1.0):                                                                         # channel edges
        ya, yb = sorted((s * (W / 2 + 0.01), s * (W / 2 - 0.3)))
        cuts.append(box([x0 + 0.6, ya, 0.6], [x1 - 0.6, yb, z0 - 0.6]))
    for xf in (2.6, 11.8):                                                                        # fork pockets
        cuts.append(box([xf, -W / 2 - 1, -0.01], [xf + 3.0, W / 2 + 1, 1.4]))
    parts = [deck - union(cuts)]
    for xl in (x0, x1):                                                                           # lifting lugs
        for s in (-1.0, 1.0):
            ya, yb = sorted((s * (W / 2 - 0.01), s * (W / 2 + 0.6)))
            lug = box([xl - 0.8 if xl > 0 else xl, ya, 0.6], [xl if xl > 0 else xl + 0.8, yb, z0])
            parts.append(lug - cyl_y(min(ya, yb) - 0.1, max(ya, yb) + 0.1, xl - 0.4 if xl > 0 else xl + 0.4, 1.5, 0.3, 12))
    ys = [(-(PA_N - 1) / 2 + k) * PA_PITCH for k in range(PA_N)]
    for yc in ys:
        parts.append(_power_assembly(yc))
        for xs in (5.0, 8.6):                                                                     # saddles and straps
            parts.append(box([xs - 0.5, yc - 2.0, z0 - 0.01], [xs + 0.5, yc + 2.0, Z]))
            strap = cyl_x(xs - 0.3, xs + 0.3, yc, Z, 1.98, 48) ^ box([xs - 1, yc - 3, Z], [xs + 1, yc + 3, Z + 3])
            parts.append(strap)
            for sy in (-1.0, 1.0):
                parts.append(bolt_z(xs, yc + sy * 1.95, Z, 0.22, 0.3))
    return union(parts)


def scene_powerracks():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x in (28.0, 70.0, 112.0):
        _place(s, power_rack(), "Pumpkin Orange", (PA_RACK, "Gray"), x, zd, rz=90.0)
    return s


# ================================================================== 1. diesel locomotive trucks
TR_H0 = 2.4                  # the blocking's top: brown below, the truck black above
TR_WR = inch(20)             # 40 in wheels
TR_ZA = TR_H0 + TR_WR / S2   # axle centre: the wheels sit in the runners to their 45 degree line
TR_AX = (-23.8, 0.0, 23.8)   # three axles
TR_SM = (1.0, 1.0, -1.0)     # which way each axle's traction motor lies from it (two one way, one the other)
TR_MO = 4.6                  # motor centre from its axle
TR_MR = inch(14.5)           # motor frame radius
TR_ZM = TR_ZA + 0.3          # armature centre
TR_L = 33.6                  # half the frame's length
TR_YW0, TR_YW1 = inch(53) / 2, inch(53) / 2 + 1.6   # wheel back and front faces (53 in back to back)
TR_YF0, TR_YF1 = 9.4, 12.8   # frame side members
TR_ZF = TR_ZA + 6.0          # frame top
TR_ZP = TR_ZA - 2.9          # pedestal binder's underside
TR_ZB = TR_ZA + 0.3          # frame's lower edge between the pedestals
TR_TR = ((-12.5, -8.5), (9.9, 13.9))   # the two motor transoms (x), between the axles


def wall_tear(yw, sy, d, z, r, seg=24):
    """The (y, z) section of a round thing along x whose axis stands d out from a wall at y = yw (sy the
    wall's outward side): its circle, and below it a 45 degree web back to the wall, so it prints."""
    c = (yw + sy * d, z)
    foot = (yw - sy * 0.01, z - d - r * S2)
    return union_cs([CS.circle(r, seg).translate(c), CS.square((0.01, 0.01)).translate(foot)]).hull()


def union_cs(cs):
    out = cs[0]
    for c in cs[1:]:
        out = out + c
    return out


def _frame_profile():
    """A frame side member in x-z: deep pedestal jaws down to the binders at each axle, the lower edge
    rising from them at 45 degrees to its run between, and the ends sloping up at 45 degrees too."""
    z0, zb, zt = TR_ZP, TR_ZB, TR_ZF
    d = zb - z0
    x_end_lo = TR_AX[0] - 2.7
    pts = [(-TR_L, zt - 0.6), (-TR_L, z0 + (TR_L + x_end_lo))]
    for ax in TR_AX:
        if ax != TR_AX[0]:
            pts.append((ax - 2.7 - d, zb))
        pts += [(ax - 2.7, z0), (ax + 2.7, z0)]
        if ax != TR_AX[-1]:
            pts.append((ax + 2.7 + d, zb))
    pts += [(TR_L, z0 + (TR_L - TR_AX[-1] - 2.7)), (TR_L, zt - 0.6), (TR_L - 0.6, zt), (-TR_L + 0.6, zt)]
    return poly(pts)


def _frame_side(sy):
    """One side of the truck (sy = +1 or -1): the frame side member with its top lip, recessed panels and
    spring windows; at each axle the journal box with its bearing end cap and bolts, the coil spring pair
    over it, the pedestal binder with its bolts and the shim block it rests on; the brake cylinders; the
    primary dampers at the end axles; the secondary spring nests and the brake pipe on top; the sand
    boxes on the ends."""
    ya, yb = sorted((sy * TR_YF0, sy * TR_YF1))
    yo = sy * TR_YF1
    parts, cuts = [along_y(_frame_profile(), ya, yb)], []
    for ax in TR_AX:
        cuts.append(box([ax - 1.7, ya - 0.1, TR_ZA + 2.0], [ax + 1.7, yb + 0.1, TR_ZA + 4.4]))   # spring window
    pans = [(TR_AX[0] + 7.2, TR_AX[1] - 7.2), (TR_AX[1] + 7.2, TR_AX[2] - 7.2)]
    for xa, xb in pans:                                                                           # recessed panels
        cuts.append(box([xa, min(yo, yo - sy * 0.2), TR_ZB + 0.9], [xb, max(yo, yo - sy * 0.2) + 0.01 * sy, TR_ZF - 1.3]))
    parts = [parts[0] - union(cuts)]
    la, lb = sorted((yo - sy * 0.01, yo + sy * 0.2))
    parts.append(box([-TR_L + 0.8, la, TR_ZF - 0.6], [TR_L - 0.8, lb, TR_ZF]))                  # top lip
    for ax in TR_AX:
        ja, jb = sorted((sy * 9.5, sy * 13.0))                                                    # journal box
        parts.append(box([ax - 1.8, ja, TR_ZA - 2.41], [ax + 1.8, jb, TR_ZA + 2.0]))
        ca, cb = sorted((sy * 12.99, sy * 13.45))                                                 # bearing end cap
        parts.append(cyl_y(ca, cb, ax, TR_ZA, 1.45, 64))
        ea, eb = sorted((sy * 13.44, sy * 13.65))
        parts.append(cyl_y(ea, eb, ax, TR_ZA, 0.55, 32))
        for k in range(3):
            t = math.pi / 2 + 2 * math.pi * k / 3
            parts.append(bolt_y(ax + 1.0 * math.cos(t), sy * 13.45, TR_ZA + 1.0 * math.sin(t), sy, 0.2))
        for dx in (-0.8, 0.8):                                                                    # coil springs
            sp = M.cylinder(2.42, 0.72, 0.72, 32).translate([ax + dx, sy * 11.1, TR_ZA + 1.99])
            ring = M.cylinder(0.15, 0.9, 0.9, 32) - M.cylinder(0.15, 0.56, 0.56, 32)
            for zc in np.arange(TR_ZA + 2.3, TR_ZA + 4.2, 0.42):
                sp = sp - ring.translate([ax + dx, sy * 11.1, zc])
            parts.append(sp)
        ba, bb = sorted((sy * TR_YF0, sy * 13.0))                                                 # pedestal binder
        parts.append(box([ax - 2.7, ba, TR_ZP], [ax + 2.7, bb, TR_ZA - 2.4]))
        for dx in (-2.2, 2.2):
            parts.append(bolt_y(ax + dx, sy * 13.0, TR_ZP + 0.25, sy, 0.18))
        sa, sb = sorted((sy * 9.6, sy * 12.8))                                                    # shim block
        shim = box([ax - 2.2, sa, TR_H0 - 0.01], [ax + 2.2, sb, TR_ZP + 0.01])
        for dz in (0.4, 0.8):                                                                     # its plates
            shim = shim - (box([ax - 2.3, sa - 0.1, TR_H0 + dz], [ax + 2.3, sb + 0.1, TR_H0 + dz + 0.1])
                           - box([ax - 2.05, sa + 0.15, 0.0], [ax + 2.05, sb - 0.15, 9.0]))
        parts.append(shim)
    for ax, sm in zip(TR_AX, TR_SM):                                                              # brake cylinders
        xa = ax + sm * 4.4 if ax != TR_AX[1] else ax + 4.4
        x0, x1 = sorted((xa, xa + sm * 2.6))
        zc = TR_ZA + 2.9
        parts.append(along_x(wall_tear(yo, sy, 0.85, zc, 0.85), x0, x1))
        hx = x0 if sm > 0 else x1 - 0.35                                                           # pressure head
        parts.append(along_x(wall_tear(yo, sy, 0.85, zc, 1.05), hx, hx + 0.35))
        rx = x1 if sm > 0 else x0 - 1.2                                                            # push rod
        parts.append(along_x(wall_tear(yo, sy, 0.85, zc, 0.28), rx - 0.01, rx + 1.21))
        for xb in (x0 + 0.7, x1 - 0.7):
            parts.append(bolt_z(xb, yo + sy * 0.85, zc + 0.84, 0.15, 0.2))                       # strap bolts
    for ax in (TR_AX[0], TR_AX[2]):                                                               # primary dampers
        xd = ax - 3.5 if ax < 0 else ax + 3.5
        z0, z1 = TR_ZA - 1.4, TR_ZA + 3.4
        cs = union_cs([CS.circle(0.45, 24).translate((xd, sy * (TR_YF1 + 0.5))),
                       CS.square((0.9, 0.5)).translate((xd - 0.45, min(yo, yo + sy * 0.5)))])
        body = M.extrude(cs, z1 - z0).translate([0, 0, z0])
        foot = M.hull(union([M.extrude(cs, 0.01).translate([0, 0, z0]),
                             box([xd - 0.45, min(yo, yo - sy * 0.01), z0 - 1.05], [xd + 0.45, max(yo, yo - sy * 0.01), z0 - 1.04])]))
        parts.append(body + foot)
        for zk in (z0 + 0.3, z1 - 0.3):                                                           # its eyes
            parts.append(along_x(wall_tear(yo, sy, 0.5, zk, 0.32, 16), xd - 0.6, xd + 0.6))
    for xs in (-10.5, 11.9):                                                                      # secondary springs
        nest = M.cylinder(0.3, 1.55, 1.55, 48).translate([xs, sy * 11.1, TR_ZF - 0.01])
        coil = M.cylinder(2.0, 1.3, 1.3, 48).translate([xs, sy * 11.1, TR_ZF + 0.28])
        ring = M.cylinder(0.16, 1.5, 1.5, 48) - M.cylinder(0.16, 1.08, 1.08, 48)
        for zc in np.arange(TR_ZF + 0.6, TR_ZF + 2.1, 0.4):
            coil = coil - ring.translate([xs, sy * 11.1, zc])
        cap = M.cylinder(0.3, 1.45, 1.45, 48).translate([xs, sy * 11.1, TR_ZF + 2.27])
        parts += [nest, coil, cap]
    zp = TR_ZF - 0.95                                                                             # brake pipe
    parts.append(along_x(wall_tear(yo, sy, 0.3, zp, 0.27, 16), -TR_L + 1.6, TR_L - 1.6))
    for xc in (-29.0, -18.0, -4.0, 4.0, 18.0, 29.0):                                              # its clips
        parts.append(along_x(wall_tear(yo, sy, 0.3, zp, 0.42, 16), xc - 0.3, xc + 0.3))
    for se in (-1.0, 1.0):                                                                        # sand boxes
        x0, x1 = sorted((se * 28.8, se * (TR_L - 0.5)))
        sa, sb = sorted((sy * 9.5, sy * 12.9))
        sbox = M.hull(union([box([x0, sa, TR_ZF - 0.01], [x1, sb, TR_ZF + 2.0]),
                             box([x0 + 0.4, sa + 0.3, TR_ZF + 2.0], [x1 - 0.4, sb - 0.3, TR_ZF + 2.5])]))
        seam = box([x0 - 0.1, sa - 0.1, TR_ZF + 1.6], [x1 + 0.1, sb + 0.1, TR_ZF + 1.72]) - \
            box([x0 + 0.15, sa + 0.15, TR_ZF], [x1 - 0.15, sb - 0.15, TR_ZF + 3])
        parts.append(sbox - seam)                                                                 # the lid's seam
        hx = (x0 + x1) / 2
        parts.append(M.cylinder(0.3, 0.75, 0.75, 32).translate([hx, sy * 11.2, TR_ZF + 2.49]))   # filler cap
        parts.append(box([hx - 0.15, sy * 11.2 - 0.6, TR_ZF + 2.78], [hx + 0.15, sy * 11.2 + 0.6, TR_ZF + 2.95]))
    return union(parts)


def _motor(ax, sm):
    """A nose-suspended traction motor on its axle (sm: which way it lies from the axle): the frame with
    its axle bearing caps and its flat underside on the blocking, the end bell flanges, two commutator
    covers and the blower inlet with its bellows on top, the terminal box and cable glands, the nose lug
    up under the transom; the gear case over the pinion and the bull gear; the axle."""
    xm = ax + sm * TR_MO
    lo = CS.square((abs((xm + sm * 2.0) - (ax - sm * 0.5)), 0.01)).translate((min(xm + sm * 2.0, ax - sm * 0.5), TR_H0 - 0.01))
    sec = union_cs([tear((xm, TR_ZM), TR_MR, 72), CS.circle(1.6, 32).translate((ax, TR_ZA)), lo]).hull()
    clip = CS.square((80.0, 40.0)).translate((-40.0, TR_H0 - 0.01))
    sec = sec ^ clip
    parts = [along_y(sec, -6.0, 6.0)]
    rim = sec.offset(0.22, JoinType.Round, circular_segments=24) ^ clip
    for y0 in (-6.0, -2.2, 4.8):                                                                  # end bells, frame band
        parts.append(along_y(rim, y0, y0 + 0.5 if y0 != -6.0 else y0 + 0.7))
    top = TR_ZM + TR_MR
    skin = sec.offset(0.25, JoinType.Round, circular_segments=24)                                 # commutator covers:
    for xa, xb in ((xm - 2.8, xm - 0.25), (xm + 0.25, xm + 2.8)):                                 # patches on the frame
        win = CS.square((xb - xa, 6.0)).translate((xa, TR_ZM + 2.0))
        parts.append(along_y(skin ^ win, -5.1, -3.0))
    parts.append(box([xm - 1.3, 1.4, TR_ZM + 3.5], [xm + 1.3, 4.4, top + 0.35]))                  # blower inlet flange
    bel = box([xm - 1.05, 1.65, top + 0.34], [xm + 1.05, 4.15, top + 1.6])
    for zc in np.arange(top + 0.55, top + 1.45, 0.3):
        bel = bel - (box([xm - 1.2, 1.5, zc], [xm + 1.2, 4.3, zc + 0.13]) - box([xm - 0.9, 1.8, zc - 1], [xm + 0.9, 4.0, zc + 1]))
    parts.append(bel)
    parts.append(box([xm - 1.2, 1.55, top + 1.59], [xm + 1.2, 4.25, top + 1.8]))                  # bellows ring
    for bx in (xm - 1.0, xm + 1.0):
        for by in (1.65, 4.15):
            parts.append(bolt_z(bx, by, top + 0.35, 0.14, 0.18))
    tx0, tx1 = sorted((xm + sm * 1.6, xm + sm * 2.8))                                             # terminal box
    parts.append(box([tx0, -1.3, TR_ZM + 2.6], [tx1, 1.3, TR_ZM + 3.75]))
    for gy in (-0.75, 0.0, 0.75):
        parts.append(bolt_x(xm + sm * 2.8, gy, TR_ZM + 3.1, sm, 0.22))
    xa = xm + sm * 3.5                                                                            # nose lug
    zt = TR_ZA + 2.3
    nose = poly([(xa, TR_ZM - 1.5), (xa + sm * (zt - TR_ZM + 1.5), zt), (xa, zt)])
    parts.append(along_y(nose, -1.2, 1.2))
    gsec = union_cs([CS.circle(3.0, 64).translate((ax, TR_ZA)), CS.circle(2.0, 48).translate((xm, TR_ZM)),
                     CS.square((abs((xm + sm * 1.0) - (ax - sm * 1.5)), 0.01)).translate((min(xm + sm * 1.0, ax - sm * 1.5), TR_H0 - 0.01))]).hull()
    gsec = gsec ^ clip
    gear = along_y(gsec, 5.99, TR_YW0 + 0.05)                                                     # gear case
    seam = along_y((gsec - gsec.offset(-0.15, JoinType.Round, circular_segments=16)) ^
                   CS.square((80.0, 40.0)).translate((-40.0, TR_H0 + 0.6)), 6.8, 6.95)
    parts.append(gear - seam)
    parts.append(cyl_y(-TR_YW0 - 0.01, -5.99, ax, TR_ZA, 1.0, 32))                                 # axle
    return union(parts)


def _wheelset(ax):
    """A pair of 40 in wheels: tread, flange, the dished plate on the face and the hub out to the journal
    box; the brake shoes on both sides of each tread, hung from the frame."""
    parts = []
    for sy in (-1.0, 1.0):
        wa, wb = sorted((sy * TR_YW0, sy * TR_YW1))
        wheel = cyl_y(wa, wb, ax, TR_ZA, TR_WR, 128)
        fa, fb = sorted((sy * TR_YW0, sy * (TR_YW0 + 0.38)))
        wheel = wheel + cyl_y(fa, fb, ax, TR_ZA, TR_WR + 0.35, 128)                               # flange
        da, db = sorted((sy * (TR_YW1 - 0.15), sy * (TR_YW1 + 0.01)))
        wheel = wheel - (cyl_y(da, db, ax, TR_ZA, 4.9, 96) - cyl_y(da - 0.1, db + 0.1, ax, TR_ZA, 2.2, 64))
        ha, hb = sorted((sy * (TR_YW1 - 0.01), sy * 9.51))
        wheel = wheel + cyl_y(ha, hb, ax, TR_ZA, 1.7, 48)                                         # hub
        parts.append(wheel)
        for sx in (-1.0, 1.0):                                                                    # brake shoes
            r = TR_WR
            pts = [(ax + sx * (r - 0.3), TR_ZA + 1.1), (ax + sx * (r + 0.75), TR_ZA + 1.1),
                   (ax + sx * (r + 0.75), TR_ZA), (ax + sx * (r - 0.11), TR_ZA - 0.86)]
            parts.append(along_y(poly(pts).hull(), *sorted((sy * (TR_YW0 + 0.42), sy * (TR_YF0 + 0.01)))))
    return union(parts)


def _transoms():
    """The two motor transoms between the axles, with their cover plates and bolts, and the end
    transoms, whose undersides follow the frame ends' 45 degree slope."""
    parts = []
    y = TR_YF0 + 0.01
    for xa, xb in TR_TR:
        parts.append(box([xa, -y, TR_ZA + 2.0], [xb, y, TR_ZF]))
        parts.append(box([xa + 0.4, -8.2, TR_ZF - 0.01], [xb - 0.4, 8.2, TR_ZF + 0.22]))
        for yb in (-7.4, -2.5, 2.5, 7.4):
            for xc in (xa + 0.9, xb - 0.9):
                parts.append(bolt_z(xc, yb, TR_ZF + 0.22, 0.17, 0.2))
    x_end = TR_AX[-1] + 2.7
    for se in (-1.0, 1.0):
        x0, x1 = 30.6, TR_L
        sec = poly([(x0, TR_ZF), (x0, TR_ZP + x0 - x_end), (x1, TR_ZP + x1 - x_end), (x1, TR_ZF - 0.6), (x1 - 0.6, TR_ZF)])
        m = along_y(sec, -y, y)
        parts.append(m if se > 0 else m.mirror([1, 0, 0]))
        for yb in (-6.0, -2.0, 2.0, 6.0):                                                        # end transom bolts
            parts.append(bolt_x(se * TR_L, yb, TR_ZF - 1.4, se, 0.2))
    return union(parts)


def _truck_blocking():
    """The blocking: two runners under the wheels and pedestals, a cross timber under each motor and gear
    case, end timbers, drift bolts in the end timbers."""
    parts = []
    for sy in (-1.0, 1.0):
        ya, yb = sorted((sy * 6.6, sy * 13.8))
        parts.append(box([-TR_L - 2.0, ya, 0.0], [TR_L + 2.0, yb, TR_H0]))
    for ax, sm in zip(TR_AX, TR_SM):
        xm = ax + sm * TR_MO
        x0, x1 = sorted((ax - sm * 2.2, xm + sm * 2.6))
        parts.append(box([x0, -6.61, 0.0], [x1, 6.61, TR_H0]))
    for se in (-1.0, 1.0):
        x0, x1 = sorted((se * (TR_L - 0.8), se * (TR_L + 2.0)))
        parts.append(box([x0, -6.61, 0.0], [x1, 6.61, TR_H0]))
        for yb in (-10.2, -3.0, 3.0, 10.2):
            parts.append(bolt_z(se * (TR_L + 0.6), yb, TR_H0, 0.3, 0.3))
    return union(parts)


@solid
def loco_truck():
    """A rebuilt three-axle diesel locomotive truck on its shipping blocking, in its working pose: both
    frame side members with everything on them, the transoms, three wheelsets with their brake shoes,
    three traction motors with their gear cases, nose lugs and blower inlets. Blocking brown, truck black."""
    parts = [_truck_blocking(), _frame_side(1.0), _frame_side(-1.0), _transoms()]
    for ax, sm in zip(TR_AX, TR_SM):
        parts += [_wheelset(ax), _motor(ax, sm)]
    return union(parts)


def scene_trucks():
    L = ft(50.0)
    s = F._car(L, "ttx_yellow")
    zd = F.deck()
    m = loco_truck()
    for x in (L * 0.25, L * 0.75):
        _place(s, m, "Cocoa Brown", (TR_H0, "Black"), x, zd)
    return s


SCENES = {"saddle": scene_saddle, "powerracks": scene_powerracks, "trucks": scene_trucks}
