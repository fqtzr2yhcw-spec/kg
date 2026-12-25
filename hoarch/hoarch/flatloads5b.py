"""Flatcar loads: the railroad shop batch, continued (LOADS_RAILSHOP.md): the diesel shop's parts. Made for
the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3: every overhang 45 degrees or less
(or 0.5 mm or less, or a short bridge), nothing floating, no sealed pockets, colour changes on the 0.2 mm
grid, at most one per piece. Generic hardware: no railroad, builder or maker marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, inch, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_x, boss_y, cyl_y
from .flatloads4 import _pallet, rev_z
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

S2 = math.sqrt(2.0)


def polar(r, deg, c=(0.0, 0.0)):
    t = math.radians(deg)
    return c[0] + r * math.cos(t), c[1] + r * math.sin(t)


def cut_ring(r0, r1, z0, z1, seg=64):
    """A ring to cut a groove from a round thing about the z axis."""
    return M.cylinder(z1 - z0, r1, r1, seg).translate([0, 0, z0]) - M.cylinder(z1 - z0 + 0.2, r0, r0, seg).translate([0, 0, z0 - 0.1])


def loft(cs0, z0, cs1, z1):
    """The hull between two flat sections: a 45 degree step out from a smaller section to a bigger one."""
    return M.hull(union([ext_z(cs0, z0, z0 + 0.01), ext_z(cs1, z1 - 0.01, z1)]))


def gear_cs(r, n, h=0.45):
    """A gear's outline: n teeth h deep, tips at radius r."""
    pts = []
    for k in range(n):
        a = 360.0 * k / n
        w = 360.0 / n
        pts += [polar(r - h, a - 0.5 * w), polar(r - h, a - 0.28 * w), polar(r, a - 0.14 * w), polar(r, a + 0.14 * w), polar(r - h, a + 0.28 * w)]
    return poly(pts)


# ================================================================== 2. traction motor and wheel combos
# The motor prints standing on its commutator end, so its frame and the axle bore are truly round. Its
# print pose: x from the axle to the motor, y up as it rides, z along the axle.
CB_WR = inch(20)             # 40 in wheels
CB_MO = 4.7                  # motor centre from its axle
CB_L = 14.7                  # motor and gear case, between the wheels (53 in = 15.46 back to back)
CB_AX = 1.0                  # axle radius
CB_SOCK = 1.4                # the axle's seat in each wheel
CB_CHANGE = 2.0              # wheel: bright steel below, the black bearing above
CB_PITCH = 23.0              # combos along the cradle
CB_RAIL = 2.4                # the cradle's rails
CB_ZC = CB_RAIL + CB_WR + 0.06   # axles, as the combos sit in it


def _motor_cs(grow=0.0):
    """The motor frame's section: round, flattened top, bottom and nose."""
    c = circle((CB_MO, 0.0), 4.35 + grow, 96) ^ CS.square((2 * (3.95 + grow), 2 * (3.95 + grow)), True).translate((CB_MO, 0.0))
    return c


@solid
def combo_motor():
    """A traction motor: the frame with its end bell flanges, the axle bearing housing and its two oil
    boxes with lids, two commutator covers with their latches, the blower inlet, the cable leads, the nose
    lug, the pinion end bolts; the gear case with its split flange, bolts and filler."""
    zg = 11.9                                                                    # gear case from here
    frame = _motor_cs()
    parts = [ext_z(frame, 0.0, 12.2)]
    for z0, z1 in ((0.9, 1.5), (10.6, 11.2)):                                    # end bell flanges, their bolts
        parts.append(ext_z(_motor_cs(0.3), z0, z1))
    for a in range(0, 360, 30):
        x, y = polar(3.65, a + 15, (CB_MO, 0.0))
        parts.append(bolt_z(x, y, 12.2, 0.22, 0.25))
    parts.append(ext_z(cs_union([circle((0.0, 0.0), 1.95, 48), CS.square((CB_MO, 3.5)).translate((0.0, -1.75))]), 0.0, 12.2))   # axle bearing housing
    parts.append(ext_z(circle((0.0, 0.0), 2.2, 48), 5.6, 6.6))
    for z0 in (1.6, 7.6):                                                        # the axle caps' oil boxes, lids up
        oil = M.hull(union([box([-3.2, -1.7, z0 + 1.6], [-1.0, 1.3, z0 + 3.1]), box([-1.61, -1.7, z0], [-1.0, 1.3, z0 + 0.01])]))
        parts += [oil, box([-3.35, 1.29, z0 + 1.5], [-1.5, 1.6, z0 + 3.2]), box([-2.7, 1.59, z0 + 2.0], [-2.2, 1.8, z0 + 2.7])]
        for y in (-1.3, 0.9):
            parts.append(bolt_x(-3.2, y, z0 + 2.7, -1, 0.17))
    top = 3.95                                                                   # the frame's flat top (y as it rides)
    inlet = M.hull(union([box([3.1, top - 0.1, 2.4], [6.3, top + 0.8, 5.4]), box([3.1, top - 0.1, 1.55], [6.3, top - 0.09, 1.6])]))   # blower inlet
    parts += [inlet - box([3.6, top - 0.2, 2.85], [5.8, top + 0.9, 4.95])]
    for x in (3.35, 6.05):
        for z in (2.65, 5.15):
            parts.append(bolt_y(x, top + 0.8, z, 1, 0.13))
    skin = _motor_cs(0.28)
    for a0, a1 in ((15.0, 55.0), (-60.0, -20.0)):                                # commutator covers on the nose side
        win = poly([(CB_MO, 0.0)] + [polar(9.0, a, (CB_MO, 0.0)) for a in np.linspace(a0, a1, 5)])
        parts.append(ext_z(skin ^ win, 2.2, 5.6))
        lat = poly([(CB_MO, 0.0)] + [polar(9.0, a, (CB_MO, 0.0)) for a in ((a0 + a1) / 2 - 3.5, (a0 + a1) / 2 + 3.5)])
        parts.append(ext_z(_motor_cs(0.55) ^ lat, 3.0, 4.8))
    for k, x in enumerate((3.0, 4.1, 5.2, 6.3)):                                 # cable leads, clipped along the top
        z1 = 9.7 - 0.5 * (k % 2)
        lead = M.cylinder(z1 - 6.4, 0.32, 0.32, 16).translate([x, top + 0.2, 6.4])
        foot = M.cylinder(0.55, 0.02, 0.32, 16).translate([x, top + 0.2, 5.86])
        parts += [lead, foot, box([x - 0.36, top - 0.1, z1 - 0.01], [x + 0.36, top + 0.4, z1 + 0.6])]
    parts.append(box([2.5, top - 0.1, 7.6], [6.8, top + 0.45, 8.1]))              # the leads' cleat
    parts.append(box([CB_MO - 1.0, -4.2, 5.0], [CB_MO + 1.0, -3.9, 7.0]))        # a blank data plate underneath
    xn = CB_MO + 3.95                                                            # nose lug, its hook over the stand
    parts.append(M.hull(union([box([xn - 0.2, -0.9, 5.2], [xn + 1.5, 1.7, 8.6]), box([xn - 0.2, -0.9, 3.6], [xn - 0.19, 1.7, 3.61])])))
    parts.append(box([xn + 0.3, 1.69, 5.6], [xn + 1.2, 2.0, 8.2]))
    case = cs_union([circle((0.0, 0.0), 3.35, 72), circle((CB_MO, 0.0), 2.3, 48)]).hull()   # gear case
    parts.append(loft(case.offset(-1.4, JoinType.Round, circular_segments=48), zg - 1.4, case, zg))
    parts.append(ext_z(case, zg - 0.01, CB_L - 0.3))
    parts.append(ext_z(case.offset(0.3, JoinType.Round, circular_segments=48), 13.0, 13.3))        # its split flange
    for x, y in ((-1.5, 3.0), (0.9, 3.35), (2.9, 2.95), (-1.5, -3.0), (0.9, -3.35), (2.9, -2.95), (7.05, 0.7), (7.05, -0.7), (-3.3, 0.9), (-3.3, -0.9)):
        parts.append(ext_z(circle((x, y), 0.32, 6), 12.75, 13.55))
    parts.append(ext_z(circle((0.0, 0.0), 1.9, 48), CB_L - 0.31, CB_L))           # its seal round the axle
    parts.append(box([1.4, 2.6, 13.4], [2.4, 3.45, 14.2]))                       # filler
    bore = M.cylinder(CB_L + 1, CB_AX + 0.12, CB_AX + 0.12, 40).translate([0, 0, -0.5])
    seam = cut_ring(1.75, 2.05, -0.1, 0.2).translate([CB_MO, 0, 0])               # the bearing cap on the commutator end
    return union(parts) - bore - seam


CB_WHEEL = [(0.0, 0.0), (CB_WR + 0.35, 0.0), (CB_WR + 0.35, 0.25), (CB_WR + 0.05, 0.5), (CB_WR, 1.6), (CB_WR - 0.75, 1.6),
            (CB_WR - 1.15, 1.05), (3.4, 0.8), (2.35, 1.3), (1.95, CB_CHANGE), (0.0, CB_CHANGE)]


@solid
def combo_wheel():
    """A 40 in wheel lying on its back: flange, tread, rim, curved plate and hub in bright steel, and on
    the axle's end the black roller bearing with its seals, end cap and three cap screws. The axle's seat
    is in the back."""
    parts = [rev_z(CB_WHEEL)]
    z = CB_CHANGE
    parts.append(rev_z([(0.0, z - 0.01), (1.5, z - 0.01), (1.5, z + 0.3), (1.35, z + 0.4), (1.35, z + 0.5), (1.6, z + 0.75), (1.6, z + 1.9),
                        (1.45, z + 2.05), (1.45, z + 2.2), (1.3, z + 2.3), (1.3, z + 2.6), (0.0, z + 2.6)], 72))
    for k in range(3):
        x, y = polar(0.75, 90 + 120 * k)
        parts.append(bolt_z(x, y, z + 2.6, 0.27, 0.3))
    return union(parts) - M.cylinder(CB_SOCK + 0.1, CB_AX + 0.08, CB_AX + 0.08, 40).translate([0, 0, -0.01])


@solid
def combo_axle():
    """The axle, lying on a flat: through the motor and into both wheels."""
    L = inch(53) + 2 * CB_SOCK - 0.1
    return cyl_x(0.0, L, 0.0, CB_AX / S2, CB_AX, 48) ^ box([-1, -3, 0], [L + 1, 3, 3])


@solid
def combo_cradle():
    """The steel shipping cradle for four combos: two rails under the treads with a pair of curved chocks at
    each wheel, a cross channel and a braced stand under each motor's nose, lifting eyes at the ends."""
    x0, x1 = -8.4, 3 * CB_PITCH + 12.4
    y0, y1 = inch(53) / 2 + 0.55, inch(53) / 2 + 2.6
    zc = CB_ZC
    parts = []
    for s in (-1.0, 1.0):
        ya, yb = sorted((s * y0, s * y1))
        parts.append(box([x0, ya, 0.0], [x1, yb, CB_RAIL]) - box([x0 + 2, min(s * y1, s * (y1 - 0.4)), 0.7], [x1 - 2, max(s * y1, s * (y1 - 0.4)), CB_RAIL - 0.6]))
        for k in range(4):
            xw = k * CB_PITCH
            for d in (-1.0, 1.0):
                ch = along_y(poly([(xw + d * 1.6, CB_RAIL - 0.01), (xw + d * 6.2, CB_RAIL - 0.01), (xw + d * 6.2, CB_RAIL + 0.5), (xw + d * 4.6, CB_RAIL + 2.2), (xw + d * 1.6, CB_RAIL + 2.2)]), ya, yb)
                parts.append(ch - cyl_y(-20, 20, xw, zc, CB_WR + 0.12, 128))
        for xe in (x0 + 1.0, x1 - 1.0):                                          # lifting eyes
            ym = s * (y0 + y1) / 2
            eye = union([box([xe - 1.0, ym - 0.5, CB_RAIL - 0.01], [xe + 1.0, ym + 0.5, CB_RAIL + 0.9]), cyl_y(ym - 0.5, ym + 0.5, xe, CB_RAIL + 0.9, 1.0, 32)])
            parts.append(eye - cyl_y(-20, 20, xe, CB_RAIL + 0.95, 0.45, 20))
    zn = zc - 0.95                                                               # the nose's underside
    for k in range(4):
        xn = k * CB_PITCH + CB_MO + 3.95 + 1.25                                  # clear of the frame, under the nose
        parts.append(box([xn - 1.3, -y0 - 0.01, 0.0], [xn + 1.3, y0 + 0.01, 1.8]))
        post = along_x(poly([(-3.4, 1.79), (3.4, 1.79), (1.5, zn), (-1.5, zn)]), xn - 0.8, xn + 0.8)
        parts.append(post - along_x(poly([(-1.5, 2.6), (1.5, 2.6), (0.0, 4.9)]), xn - 1, xn + 1))
        for y in (-2.6, 2.6):
            parts.append(box([xn - 1.3, y - 0.35, 1.79], [xn + 1.3, y + 0.35, 2.4]))
    for xe in (x0 + 1.0, x1 - 1.0):
        parts.append(box([xe - 1.0, -y0 - 0.01, 0.0], [xe + 1.0, y0 + 0.01, 1.8]))
    return union(parts)


def scene_combos():
    L = ft(40.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    x0 = (L - 3 * CB_PITCH - 4.0) / 2
    F._put(s, "Sunflower Yellow", combo_cradle().translate([x0, 0.0, zd]))
    zc = zd + CB_ZC
    motor = combo_motor().rotate([90, 0, 0])                                     # y up, z towards -y
    hi, lo = combo_wheel().split_by_plane((0.0, 0.0, 1.0), CB_CHANGE + 1e-3)
    half = inch(53) / 2
    for k in range(4):
        x = x0 + k * CB_PITCH
        F._put(s, "Titan Gray", motor.translate([x, CB_L / 2, zc]))
        for sy in (-1.0, 1.0):
            for c, m in (("Silver", lo), ("Black", hi)):
                F._put(s, c, m.rotate([-90 * sy, 0, 0]).translate([x, sy * half, zc]))
    return s


# ================================================================== 4. locomotive crankshafts
CK_H = 2.4                   # the timber bed's top: brown below, bright steel above
CK_R = 4.2                   # counterweights, flange and damper
CK_Z = CK_H + CK_R / S2      # axis: they all sit in the bed to their 45 degree line
CK_T = 1.9                   # throw
CK_JR, CK_PR = 1.25, 1.1     # journals, crankpins
CK_WEB, CK_PIN, CK_JOUR = 1.2, 2.0, 1.7
CK_THROWS = (45, 135, 225, 315, 315, 225, 135, 45)


def _web_cs(a):
    """A crank web for a throw at angle a (degrees from +y): the arm round the journal and the pin, and the
    half-round counterweight opposite."""
    arm = cs_union([circle((0.0, 0.0), 2.05, 48), circle(polar(CK_T, a), 1.9, 48)]).hull()
    half = circle((0.0, 0.0), CK_R, 128) ^ CS.square((20.0, 40.0)).translate((-20.0, -20.0)).rotate(a)
    return cs_union([arm, half])


def _collar(x0, x1, y, z, r):
    """The raised collars at the two ends of a journal."""
    return [cyl_x(x0 - 0.01, x0 + 0.25, y, z, r + 0.18, 48), cyl_x(x1 - 0.25, x1 + 0.01, y, z, r + 0.18, 48)]


@solid
def crankshaft():
    """A sixteen-cylinder engine's crankshaft on its timber bed: eight throws a quarter turn apart, each
    between two webs with their counterweights and weight bolts, the journals and crankpins with their
    collars and oil holes, the coupling flange with its bolt holes, the timing gear and the damper."""
    z = CK_Z
    parts, cuts = [cyl_x(0.0, 1.3, 0.0, z, CK_R, 128)], [cyl_x(-0.1, 0.7, 0.0, z, 1.3, 32)]         # coupling flange
    for k in range(10):
        y, dz = polar(3.2, 36 * k + 18)
        cuts.append(cyl_x(-0.1, 1.4, y, z + dz, 0.3, 16))

    def journal(xa, xb, y, zj, r):
        parts.append(cyl_x(xa - 0.01, xb + 0.01, y, zj, r, 48))
        parts.extend(_collar(xa, xb, y, zj, r))
        cuts.append(M.cylinder(1.0, 0.2, 0.2, 12).translate([(xa + xb) / 2, y, zj + r - 0.5]))      # oil hole
    x = 1.3
    journal(x, x + CK_JOUR, 0.0, z, CK_JR)
    x += CK_JOUR
    for a in CK_THROWS:
        py, pz = polar(CK_T, a)
        web = along_x(_web_cs(a).translate((0.0, z)), 0.0, CK_WEB)
        for xw in (x, x + CK_WEB + CK_PIN):
            parts.append(web.translate([xw, 0, 0]))
            for b in (a + 142, a + 180, a + 218):                                 # weight bolts, where they face up
                if math.sin(math.radians(b)) > 0.3:
                    y, dz = polar(CK_R - 0.05, b)
                    parts.append(M.cylinder(0.33, 0.33, 0.33, 6).rotate([b - 90, 0, 0]).translate([xw + CK_WEB / 2, y, z + dz]))
        journal(x + CK_WEB, x + CK_WEB + CK_PIN, py, z + pz, CK_PR)
        x += 2 * CK_WEB + CK_PIN
        journal(x, x + CK_JOUR, 0.0, z, CK_JR)
        x += CK_JOUR
    teeth = cs_union([gear_cs(CK_R, 40, 0.4), circle((0.0, 0.0), CK_R, 96) ^ CS.square((20.0, 20.0)).translate((-10.0, -20.0))])
    parts.append(along_x(teeth.translate((0.0, z)), x, x + 1.3))                  # timing gear (toothed where it shows)
    parts.append(cyl_x(x + 1.29, x + 1.7, 0.0, z, 3.2, 64))
    parts.append(cyl_x(x + 1.69, x + 3.4, 0.0, z, CK_R, 128))                                       # damper
    cuts.append(cyl_x(x + 3.0, x + 3.5, 0.0, z, 3.3, 96) - cyl_x(x + 2.9, x + 3.6, 0.0, z, 1.9, 64))
    for k in range(6):
        y, dz = polar(1.3, 60 * k)
        parts.append(bolt_x(x + 3.4, y, z + dz, 1, 0.25))
    x += 3.4
    steel = union(parts) - union(cuts)
    bed = [box([-1.6, -4.0, 0.0], [x + 1.6, 4.0, CK_H])]                          # the bed: two baulks on sleepers
    for xs in (-1.6, x / 2 - 1.5, x - 1.4):
        bed.append(box([xs, -6.6, 0.0], [xs + 3.0, 6.6, CK_H]))
    joint = box([-2.0, -0.12, CK_H - 0.3], [x + 2.0, 0.12, CK_H + 0.01])
    drift = [bolt_z(xs, y, CK_H, 0.3, 0.25) for xs in (-0.1, x / 2, x + 0.1) for y in (-5.4, 5.4)]
    return union([union(bed) - joint, steel ^ box([-5, -20, CK_H - 0.3], [x + 5, 20, 40])] + drift)


CM_H = 1.6                   # the camshaft rack's timber: brown below, steel above
CM_N, CM_PITCH, CM_L = 6, 4.0, 46.0


@solid
def camshaft_rack():
    """Six camshafts lying in a grooved timber rack: at every cylinder an intake, a fuel and an exhaust lobe
    between bearing journals, each shaft's lobes turned on from the last, a drive gear at the end; two steel
    hold-down bars across them."""
    W = CM_N * CM_PITCH + 1.2
    parts = [box([0.0, -W / 2, 0.0], [CM_L + 2.0, W / 2, CM_H])]
    for k in range(CM_N):
        y = (k - (CM_N - 1) / 2) * CM_PITCH
        z = CM_H + 0.62 / S2
        flip = k % 2
        shaft = [cyl_x(1.0, CM_L + 1.0, 0.0, 0.0, 0.62, 32)]
        for i in range(8):
            x = 5.0 + 5.1 * i
            shaft.append(cyl_x(x - 0.65, x + 0.25, 0.0, 0.0, 1.05, 40))                              # bearing journal
            for j, dx in enumerate((1.1, 2.2, 3.3)):
                a = 45.0 * (3 * i % 8) + 110.0 * j + 60.0 * k
                lobe = cs_union([circle((0.0, 0.0), 0.8, 32), circle(polar(0.75, a), 0.42, 24)]).hull()
                shaft.append(along_x(lobe, x + dx - 0.35, x + dx + 0.35))
        shaft.append(along_x(gear_cs(1.75, 18, 0.3), 1.4, 2.6))
        shaft.append(cyl_x(1.0, 1.41, 0.0, 0.0, 1.2, 32))
        m = union(shaft)
        if flip:
            m = m.mirror([1, 0, 0]).translate([CM_L + 2.0, 0, 0])
        parts.append(m.translate([0.0, y, z]) ^ box([-1, -50, CM_H - 0.3], [CM_L + 5, 50, 20]))
    for x in (14.55, 34.95):                                                     # hold-down bars and their bolts
        parts.append(box([x - 0.45, -W / 2 + 0.2, CM_H + 1.35], [x + 0.45, W / 2 - 0.2, CM_H + 1.75]))
        for y in (-W / 2 + 0.55, W / 2 - 0.55):
            parts.append(box([x - 0.45, y - 0.35, CM_H - 0.01], [x + 0.45, y + 0.35, CM_H + 1.4]))
            parts.append(bolt_z(x, y, CM_H + 1.75, 0.25, 0.25))
    return union(parts)


CP_PAL = 2.4


def main_cap(x, y, z):
    """A main bearing cap standing on its joint face across the pallet: the arch with its bearing half
    shell, two bolt bosses."""
    sec = poly([(-2.3, 0.0), (2.3, 0.0), (2.3, 1.6), (1.3, 2.7), (-1.3, 2.7), (-2.3, 1.6)]) - circle((0.0, 0.0), 1.25, 48)
    m = [along_y(sec, -0.75, 0.75)]
    m.append(along_y((circle((0.0, 0.0), 1.36, 48) - circle((0.0, 0.0), 1.1, 48)) ^ CS.square((4.0, 4.0)).translate((-2.0, 0.0)), -0.85, 0.85))
    for dx in (-1.75, 1.75):
        m.append(M.cylinder(1.95, 0.42, 0.42, 20).translate([dx, 0, 0.0]))
        m.append(bolt_z(dx, 0.0, 1.95, 0.36, 0.3))
    return union(m).rotate([0, 0, 90]).translate([x, y, z])


@solid
def bearing_pallet():
    """The engine's smaller running gear on a pallet: twelve main bearing caps with their shells and bolts,
    two spoked idler gears and a pinion lying flat, a stack of thrust collars."""
    L, W = 27.0, 24.0
    z = CP_PAL
    parts = [_pallet(L, W, z)]
    for i in range(4):
        for j in range(3):                                                       # each column on one deck board
            parts.append(main_cap(1.2 + 4.1 * j, -8.4 + 5.6 * i, z - 0.01))
    for xc, yc, r, n in ((18.3, -6.0, 5.2, 44), (18.3, 5.6, 5.2, 44)):
        g = ext_z(gear_cs(r, n, 0.42), z - 0.01, z + 1.3)
        for k in range(6):                                                       # lightening holes
            hx, hy = polar(2.75, 60 * k)
            g = g - M.cylinder(3, 0.85, 0.85, 24).translate([hx, hy, z + 0.4])
        g = g - cut_ring(3.85, 4.3, z + 1.1, z + 1.4) + M.cylinder(2.0, 1.4, 1.4, 40).translate([0, 0, z - 0.01])
        parts.append((g - M.cylinder(3, 0.75, 0.75, 32).translate([0, 0, z + 0.5])).translate([xc, yc, 0]))
    parts.append((ext_z(gear_cs(1.9, 16, 0.4), z - 0.01, z + 2.4) - M.cylinder(3, 0.8, 0.8, 24).translate([0, 0, z + 0.8])).translate([24.6, -0.2, 0]))
    for k in range(3):
        parts.append(rev_z([(1.0, z + 0.6 * k - 0.01), (1.75 - 0.12 * (k % 2), z + 0.6 * k - 0.01), (1.75 - 0.12 * (k % 2), z + 0.6 * k + 0.6), (1.0, z + 0.6 * k + 0.6)], 48).translate([13.0, -0.2, 0]))
    return union(parts)


def scene_crankshaft():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for y in (-7.2, 7.2):
        _place(s, crankshaft(), "Cocoa Brown", (CK_H, "Silver"), 34.0, zd, y=y, rz=0.0 if y < 0 else 180.0)
    _place(s, camshaft_rack(), "Cocoa Brown", (CM_H, "Silver"), 95.0, zd)
    _place(s, bearing_pallet(), "Cocoa Brown", (CP_PAL, "Silver"), 141.0, zd)
    return s


# ================================================================== 5. radiator cores and cooling fans
FN_H = 1.6                   # the fan's skid: brown below, the fan gray above
FN_R = 7.0                   # a 48 in fan, inside its housing
RD_H = 2.4                   # the radiator rack's steel base: black below, copper cores above
RD_N, RD_PITCH, RD_L = 5, 5.2, 33.0


def _plank_skid(L, W, h, plank=3.0, fork=True):
    """A close-boarded shipping skid centred on the origin: planks across with their joints, fork pockets."""
    m = box([-L / 2, -W / 2, 0.0], [L / 2, W / 2, h])
    n = int(round(L / plank))
    cuts = [box([-L / 2 + k * L / n - 0.11, -W, h - 0.25], [-L / 2 + k * L / n + 0.11, W, h + 1]) for k in range(1, n)]
    if fork:
        cuts += [box([xf - 1.4, -W, -1.0], [xf + 1.4, W, 0.7]) for xf in (-L / 4, L / 4)]
    return m - union(cuts)


@solid
def cooling_fan():
    """A 48 in radiator cooling fan on its skid: the housing with its bolted base flange, stiffening bands,
    lifting ears and terminal box; the motor in the middle and eight pitched blades; the guard over it all,
    sixteen spokes and six rings."""
    h = FN_H
    parts = [_plank_skid(18.6, 18.6, h)]
    parts.append(ext_z(circle((0.0, 0.0), 8.6, 144), h - 0.3, h + 0.6) - M.cylinder(5, FN_R, FN_R, 144).translate([0, 0, h]))
    wall = rev_z([(FN_R, h - 0.01), (FN_R + 0.65, h - 0.01), (FN_R + 0.65, h + 1.9), (FN_R + 0.95, h + 2.2), (FN_R + 0.95, h + 2.5),
                  (FN_R + 0.65, h + 2.5), (FN_R + 0.65, h + 4.0), (FN_R + 1.05, h + 4.4), (FN_R + 1.05, h + 4.8), (FN_R, h + 4.8)])
    parts.append(wall)
    for k in range(20):                                                          # base flange bolts
        x, y = polar(8.15, 18 * k + 9)
        parts.append(bolt_z(x, y, h + 0.6, 0.26, 0.25))
    parts.append(M.cylinder(4.41, 2.6, 2.6, 64).translate([0, 0, h - 0.01]))     # motor
    for k in range(8):                                                           # blades, twisted and pitched
        pts = []
        for r, run in ((2.4, 1.3), (FN_R - 0.3, 2.6)):
            for z, t in ((h - 0.01, 0.0), (h + 3.1, run)):
                pts += [(r, t - run / 2 - 0.3, z), (r, t - run / 2 + 0.3, z)]
        parts.append(M.hull_points(pts).rotate([0, 0, 45 * k]))
    for k in range(16):                                                          # guard spokes, from the motor to the wall
        parts.append(box([2.0, -0.25, h + 4.0], [FN_R + 0.2, 0.25, h + 4.4]).rotate([0, 0, 22.5 * k]))
    for r in np.linspace(3.35, 6.5, 6):                                          # guard rings on the spokes
        parts.append(rev_z([(r - 0.2, h + 4.35), (r + 0.2, h + 4.35), (r + 0.2, h + 4.75), (r - 0.2, h + 4.75)]))
    parts.append(rev_z([(0.0, h + 4.3), (2.75, h + 4.3), (2.75, h + 4.7), (1.9, h + 5.2), (0.0, h + 5.2)], 64))   # motor cap
    for k in range(6):
        x, y = polar(1.45, 60 * k)
        parts.append(bolt_z(x, y, h + 5.2, 0.2, 0.2))
    for a in (45, 135, 225, 315):                                                # lifting ears
        ear = box([FN_R + 0.5, -0.3, h + 0.5], [FN_R + 1.5, 0.3, h + 2.0]) - cyl_y(-1, 1, FN_R + 1.15, h + 1.45, 0.25, 12)
        parts.append(ear.rotate([0, 0, a]))
    parts.append(box([FN_R + 0.4, -1.3, h + 0.5], [FN_R + 1.7, 1.3, h + 3.4]))    # terminal box, its lid and cable
    parts.append(box([FN_R + 1.69, -1.05, h + 0.8], [FN_R + 1.95, 1.05, h + 3.1]))
    return union(parts)


def _core():
    """A radiator core section standing on edge, y the way the air goes: the finned core in four panels
    between side bars, a bolted header tank at each end with its pipe flange."""
    h = RD_H
    zt = h + 12.4
    half = [(1.15, h - 0.3)]
    for z in np.arange(h + 0.8, zt - 0.9, 0.5):                                  # the fins: grooves two layers high
        half += [(1.15, z), (0.85, z), (0.85, z + 0.2), (1.15, z + 0.2)]
    half += [(1.15, zt)]
    comb = poly(half + [(-y, z) for y, z in half[::-1]])
    parts = [along_x(comb, -RD_L / 2 + 2.6, RD_L / 2 - 2.6)]
    for x in np.linspace(-RD_L / 2 + 2.9, RD_L / 2 - 2.9, 5):
        parts.append(box([x - 0.3, -1.35, h - 0.3], [x + 0.3, 1.35, zt]))
    parts.append(box([-RD_L / 2 + 2.6, -1.4, zt - 0.8], [RD_L / 2 - 2.6, 1.4, zt + 0.1]))
    for s in (-1.0, 1.0):
        xi, xo = s * (RD_L / 2 - 2.7), s * (RD_L / 2 - 0.6)
        tank = M.hull(union([box([xi, -1.5, h - 0.3], [xo - s * 0.5, 1.5, zt + 0.3]), box([xi, -1.0, h - 0.3], [xo, 1.0, zt + 0.3])]))
        parts.append(tank)
        xj = s * (RD_L / 2 - 2.9)
        parts.append(box([xj - 0.3, -1.75, h - 0.3], [xj + 0.3, 1.75, zt + 0.1]))                    # joint flange and bolts
        for z in np.arange(h + 0.9, zt, 1.25):
            for sy in (-1.0, 1.0):
                parts.append(bolt_y(xj, sy * 1.75, z, sy, 0.17))
        xm = s * (RD_L / 2 - 1.6)
        parts.append(M.cylinder(0.9, 0.7, 0.7, 24).translate([xm, 0, zt + 0.29]))                    # pipe flange
        parts.append(M.cylinder(0.35, 1.0, 1.0, 24).translate([xm, 0, zt + 1.18]) - M.cylinder(1, 0.5, 0.5, 20).translate([xm, 0, zt + 1.0]))
    return union(parts)


@solid
def radiator_rack():
    """Five radiator core sections standing in their black steel rack: channel base with fork pockets and
    lifting eyes, two bars across the tops of the cores."""
    h = RD_H
    W = RD_N * RD_PITCH + 0.6
    base = box([-RD_L / 2, -W / 2, 0.0], [RD_L / 2, W / 2, h])
    cuts = [box([xf - 1.9, -W, -1.0], [xf + 1.9, W, 1.0]) for xf in (-7.5, 7.5)]
    for s in (-1.0, 1.0):
        ya, yb = sorted((s * (W / 2 + 1), s * (W / 2 - 0.35)))
        cuts += [box([a, ya, 0.55], [b, yb, h - 0.55]) for a, b in ((-RD_L / 2 + 0.7, -10.2), (-4.8, 4.8), (10.2, RD_L / 2 - 0.7))]
    parts = [base - union(cuts)]
    core = _core()
    zt = h + 12.4
    for k in range(RD_N):
        parts.append(core.translate([0, (k - (RD_N - 1) / 2) * RD_PITCH, 0]))
    for x in (-6.0, 6.0):                                                        # bars across the tops
        parts.append(box([x - 0.6, -W / 2 + 1.0, zt + 0.09], [x + 0.6, W / 2 - 1.0, zt + 0.7]))
        for k in range(RD_N):
            parts.append(bolt_z(x, (k - (RD_N - 1) / 2) * RD_PITCH, zt + 0.7, 0.28, 0.25))
    return union(parts)


def scene_radiators():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    for x in (19.5, L - 19.5):
        _place(s, radiator_rack(), "Black", (RD_H, "Copper Brown Metallic"), x, zd)
    for k in (-1, 0, 1):
        _place(s, cooling_fan(), "Cocoa Brown", (FN_H, "Gray"), L / 2 + 20.6 * k, zd)
    return s


# ================================================================== 6. locomotive air compressors
AC_H = 2.4                   # the skid: black below, the machine blue above
AC_ZS = AC_H + 3.9           # shaft
AC_X = 7.6                   # the cylinders' plane
AC_RL, AC_RH = 2.15, 1.75    # low-pressure and high-pressure cylinders


def _lp_cylinder():
    """A low-pressure cylinder along +z from the shaft, y < 0 the side that ends up on top: finned there,
    smooth underneath where it leans over; the head with its joint, bolts and two valve caps."""
    r = AC_RL
    m = M.cylinder(8.9, r, r, 64)
    up = box([-10, -10, -1], [10, 0.0, 20])
    cuts = [cut_ring(r - 0.42, r + 1, z, z + 0.27) for z in np.arange(4.7, 7.1, 0.6)]
    cuts.append(cut_ring(r - 0.25, r + 1, 7.55, 7.75))
    m = m - (union(cuts) ^ up)
    parts = [m]
    for k in range(8):
        x, y = polar(1.72, 45 * k + 22.5)
        parts.append(bolt_z(x, y, 8.9, 0.24, 0.3))
    for x in (-0.72, 0.72):
        parts.append(M.cylinder(0.45, 0.52, 0.52, 24).translate([x, 0, 8.89]))
        parts.append(bolt_z(x, 0, 9.33, 0.24, 0.2))
    return union(parts)


@solid
def air_compressor():
    """A motor-driven locomotive air compressor on its skid. Two low-pressure cylinders lean out at 45
    degrees either side of the upright high-pressure one, all finned; the crankcase with its bolted covers,
    oil filler, gauge and drain; the intercooler across the front with its fan, guard and header tank and the
    air pipes from the heads; the safety valve; the coupling guard; the ribbed motor with its terminal box."""
    h, zs = AC_H, AC_ZS
    W = 6.6
    skid = box([-0.9, -W, 0.0], [26.4, W, h])
    for s in (-1.0, 1.0):
        skid = skid - box([0.0, min(s * W * 1.1, s * (W - 0.4)), 0.6], [25.5, max(s * W * 1.1, s * (W - 0.4)), h - 0.6])
    skid = skid - box([8.0, -20, -1], [11.0, 20, 1.0]) - box([15.5, -20, -1], [18.5, 20, 1.0])
    parts, cuts = [skid], []
    body = poly([(-4.6, h - 0.3), (4.6, h - 0.3), (4.6, h + 0.6), (4.0, h + 0.6), (4.0, zs + 1.05), (2.6, zs + 3.9), (-2.6, zs + 3.9), (-4.0, zs + 1.05), (-4.0, h + 0.6), (-4.6, h + 0.6)])
    parts.append(along_x(body, 3.4, 11.8))                                       # crankcase
    for x in (4.1, 7.6, 11.1):
        for s in (-1.0, 1.0):
            parts.append(bolt_z(x, s * 4.3, h + 0.6, 0.22, 0.25))
    lp = _lp_cylinder()
    parts.append(lp.rotate([-45, 0, 0]).translate([AC_X, 0, zs]))
    parts.append(lp.mirror([0, 1, 0]).rotate([45, 0, 0]).translate([AC_X, 0, zs]))
    hp = M.cylinder(4.2, AC_RH, AC_RH, 64).translate([0, 0, zs + 3.6])            # high-pressure cylinder, upright
    hp = hp - union([cut_ring(AC_RH - 0.4, AC_RH + 1, z, z + 0.2) for z in np.arange(zs + 4.4, zs + 7.0, 0.5)])
    parts += [hp.translate([AC_X, 0, 0]), M.cylinder(1.2, AC_RH + 0.25, AC_RH + 0.25, 64).translate([AC_X, 0, zs + 7.6])]
    ztop = zs + 8.8
    for k in range(8):
        x, y = polar(1.6, 45 * k + 22.5)
        parts.append(bolt_z(AC_X + x, y, ztop, 0.24, 0.3))
    parts += [M.cylinder(0.7, 0.75, 0.75, 32).translate([AC_X, 0, ztop - 0.01]), M.cylinder(0.3, 1.0, 1.0, 32).translate([AC_X, 0, ztop + 0.68])]
    for s in (-1.0, 1.0):                                                        # crankcase covers, under the cylinders
        ya, yb = sorted((s * 3.99, s * 4.35))
        parts.append(along_y(rrect(4.7, h + 1.0, 10.5, zs + 0.7, 0.7), ya, yb))
        for x in np.linspace(5.2, 10.0, 5):
            for z in (h + 1.35, zs + 0.35):
                parts.append(bolt_y(x, s * 4.35, z, s, 0.17))
        for z in (h + 2.3, h + 3.3):
            for x in (5.05, 10.15):
                parts.append(bolt_y(x, s * 4.35, z, s, 0.17))
        parts.append(cyl_y(*sorted((s * 4.34, s * 4.6)), 7.6, h + 2.8, 0.75, 32))   # oil gauge
    parts += [M.cylinder(3.2, 0.5, 0.5, 20).translate([10.9, -4.9, h - 0.01]), M.cylinder(0.5, 0.72, 0.72, 8).translate([10.9, -4.9, h + 3.18])]   # oil filler
    zi = zs + 8.7                                                                # intercooler: header, fins at the back, fan in front
    ic = box([0.2, -6.2, h - 0.3], [2.4, 6.2, zi])
    ic = ic - union([box([2.15, -5.6, z], [2.5, 5.6, z + 0.2]) for z in np.arange(h + 0.8, zi - 1.8, 0.5)])
    ic = ic - union([box([0.6, s * 6.4 - 0.45, h + 0.8], [2.0, s * 6.4 + 0.45, zi - 1.7]) for s in (-1, 1)])
    zf = (h + zi - 1.3) / 2
    ic = ic - cyl_x(0.0, 0.7, 0.0, zf, 4.7, 96)
    parts.append(ic)
    parts.append(box([-0.05, -6.45, zi - 1.4], [2.65, 6.45, zi + 0.2]))           # header tank
    for y in np.linspace(-5.6, 5.6, 7):
        parts.append(bolt_x(-0.05, y, zi - 0.6, -1, 0.2))
        parts.append(bolt_z(1.3, y, zi + 0.2, 0.2, 0.2))
    parts.append(cyl_x(0.1, 0.71, 0.0, zf, 1.2, 40))                              # fan hub, blades, guard
    for k in range(6):
        blade = box([0.35, 0.8, -0.75], [0.71, 4.4, 0.75]).rotate([60 * k + 30, 0, 0])
        parts.append(blade.translate([0, 0, zf]))
    for a in (0, 90):
        parts.append(box([0.0, -4.8, -0.2], [0.36, 4.8, 0.2]).rotate([a + 45, 0, 0]).translate([0, 0, zf]))
    parts.append(cyl_x(0.0, 0.36, 0.0, zf, 2.95, 72) - cyl_x(-1, 1, 0.0, zf, 2.55, 72))
    for s in (-1.0, 1.0):                                                        # air pipes: heads to header, header to the middle
        parts.append(along_x(tear((s * 4.15, zs + 7.75), 0.62, 24), 1.0, AC_X))
        nut = circle((s * 4.15, zs + 7.75), 0.9, 6) ^ CS.square((20.0, 5.0)).translate((-10.0, zs + 7.75))
        parts.append(along_x(nut, 4.4, 5.0))
    parts.append(along_x(tear((0.0, zi - 0.55), 0.62, 24), 1.0, AC_X))
    parts += [M.cylinder(1.5, 0.42, 0.42, 16).translate([1.3, 3.1, zi + 0.1]), M.cylinder(0.5, 0.6, 0.6, 6).translate([1.3, 3.1, zi + 0.9])]   # safety valve
    guard = cs_union([circle((0.0, zs), 2.3, 64), CS.square((4.6, zs - h + 0.3)).translate((-2.3, h - 0.3))])
    parts.append(along_x(guard, 11.7, 14.9))                                     # coupling guard, slotted over the top
    over = box([0, -9, zs], [30, 9, 30])
    for x in np.arange(12.4, 14.3, 0.6):
        cuts.append((cyl_x(x, x + 0.25, 0.0, zs, 2.6, 64) - cyl_x(x - 0.1, x + 0.35, 0.0, zs, 2.0, 64)) ^ over)
    rm = 3.45                                                                    # the motor on its feet
    foot = poly([(-rm / S2, zs - rm / S2), (-3.9, h + 0.6), (-3.9, h - 0.3), (3.9, h - 0.3), (3.9, h + 0.6), (rm / S2, zs - rm / S2)])
    parts.append(along_x(cs_union([circle((0.0, zs), rm, 96), foot]), 15.0, 25.0))
    for x0, x1, r in ((15.0, 15.9, rm + 0.35), (23.3, 24.0, rm + 0.35)):          # end bell joints
        parts.append(along_x(cs_union([circle((0.0, zs), r, 96) ^ CS.square((20.0, 20.0)).translate((-10.0, zs - r / S2)), foot]), x0, x1))
    for k in range(1, 15):                                                       # cooling ribs over the upper half
        rib = box([16.2, rm - 0.2, -0.17], [23.0, rm + 0.4, 0.17]).rotate([12 * k, 0, 0]).translate([0, 0, zs])
        parts.append(rib)
    for z in np.arange(zs - 1.8, zs + 2.4, 0.6):                                 # louvres in the end cover
        w = math.sqrt(2.7 ** 2 - (z + 0.1 - zs) ** 2)
        cuts.append(box([24.7, -w, z], [25.1, w, z + 0.25]))
    for x in (17.0, 22.2):
        for sy in (-1.0, 1.0):
            parts.append(bolt_z(x, sy * 3.55, h + 0.6, 0.24, 0.3))
    top = zs + rm
    parts.append(box([18.2, -1.5, top - 0.5], [21.0, 1.5, top + 1.5]))            # terminal box, its lid and screws
    parts.append(box([18.05, -1.65, top + 1.2], [21.15, 1.65, top + 1.6]))
    for x in (18.4, 20.8):
        for y in (-1.3, 1.3):
            parts.append(bolt_z(x, y, top + 1.6, 0.16, 0.15))
    eye = union([box([22.2, -0.75, top - 0.4], [22.8, 0.75, top + 0.75]), cyl_x(22.2, 22.8, 0.0, top + 0.75, 0.75, 24)])
    parts.append(eye - cyl_x(22, 23, 0.0, top + 0.8, 0.33, 16))                   # lifting eye
    return union(parts) - union(cuts)


def scene_compressors():
    L = ft(40.0)
    s = F._car(L, "ttx_yellow")
    zd = F.deck()
    for k in range(4):
        _place(s, air_compressor(), "Black", (AC_H, "Marine Blue"), L / 2 + (k - 1.5) * 33.0, zd, rz=0.0 if k < 2 else 180.0)
    return s


# ================================================================== 12. V12 locomotive engine
VE_H = 3.0                   # the skid's top: black below, the engine green above
VE_ZC = VE_H + 5.2           # crankshaft
VE_P, VE_END = 6.4, 1.4      # cylinder pitch (22 in), end walls
VE_L = 6 * VE_P + 2 * VE_END
VE_A = 22.5                  # each bank leans this far (a 45 degree V)
VE_CYL = [VE_END + VE_P * (k + 0.5) for k in range(6)]
VE_Y = 7.0                   # crankcase half width
VE_S0 = 8.0                  # deck, along the cylinder from the crankshaft


def _jug():
    """One cylinder unit along +z (y < 0 the V side when it leans over): the water-jacketed barrel with its
    bands, the head on its flared seat, four hold-down nuts, the rocker cover with its rib and two knobs."""
    s0 = VE_S0
    m = M.cylinder(3.6, 2.35, 2.35, 64).translate([0, 0, s0 - 0.6])
    bands = union([cut_ring(2.12, 3.0, z, z + 0.2) for z in (s0 + 0.5, s0 + 1.1, s0 + 1.7)])
    m = m - (bands ^ box([-9, -9, 0], [9, 0.0, 40]))
    head = rrect(-2.5, -2.45, 2.5, 2.45, 1.25)
    parts = [m, loft(circle((0.0, 0.0), 2.35, 64), s0 + 2.6, head, s0 + 3.7), ext_z(head, s0 + 3.69, s0 + 5.4)]
    cover = rrect(-2.0, -1.9, 2.0, 1.9, 0.8)
    parts.append(ext_z(rrect(-2.2, -2.1, 2.2, 2.1, 0.9), s0 + 5.39, s0 + 5.75))
    parts.append(ext_z(cover, s0 + 5.74, s0 + 6.8))
    parts.append(loft(cover, s0 + 6.79, cover.offset(-0.45, JoinType.Round, circular_segments=16), s0 + 7.25))
    parts.append(box([-1.3, -0.2, s0 + 7.2], [1.3, 0.2, s0 + 7.5]))
    for x in (-0.85, 0.85):
        parts.append(M.cylinder(0.6, 0.4, 0.4, 16).translate([x, 0, s0 + 7.2]))
    for x in (-2.15, 2.15):
        for y in (-2.05, 2.05):
            parts.append(bolt_z(x, y, s0 + 5.4, 0.27, 0.5))
    return union(parts)


def _ve_side(sgn):
    """One side of the crankcase: six doors, every other one with its explosion relief valve; the water
    header with its jumpers; the fuel pumps on the ledge with their lines up to the heads."""
    out = []
    yo = sgn * VE_Y

    def out_y(d0, d1):
        return sorted((yo + sgn * d0, yo + sgn * d1))
    for k, x in enumerate(VE_CYL):
        out.append(along_y(rrect(x - 2.5, 7.9, x + 2.5, 11.7, 0.7), *out_y(-0.01, 0.35)))
        if (k + (sgn > 0)) % 2:
            out.append(boss_y(x, yo + sgn * 0.34, 9.8, 1.35, sgn * 0.55, 40))      # relief valve
            out.append(boss_y(x, yo + sgn * 0.88, 9.8, 0.6, sgn * 0.3, 24))
        else:
            out.append(along_y(rrect(x - 1.9, 8.5, x + 1.9, 11.1, 0.5), *out_y(0.34, 0.55)))
            for dx in (-1.0, 1.0):                                               # its two handles
                out.append(along_x(poly([(yo + sgn * 0.54, 9.2), (yo + sgn * 0.95, 9.6), (yo + sgn * 0.95, 10.4), (yo + sgn * 0.54, 10.4)]), x + dx - 0.2, x + dx + 0.2))
        for dx in (-2.15, 2.15):
            for z in (8.3, 9.8, 11.3):
                out.append(bolt_y(x + dx, yo + sgn * 0.35, z, sgn, 0.18))
        xp = x + 1.7                                                             # fuel pump, its line up to the head
        yp = sgn * 6.45
        out += [M.cylinder(2.7, 0.62, 0.62, 24).translate([xp, yp, 12.9]), M.cylinder(0.4, 0.8, 0.8, 6).translate([xp, yp, 14.5]),
                M.cylinder(4.2, 0.3, 0.3, 12).translate([xp, sgn * 6.3, 15.5])]
        out.append(M.cylinder(3.4, 0.42, 0.42, 16).translate([x - 1.7, sgn * 6.45, 12.6]))           # water jumper
        out.append(M.cylinder(0.3, 0.62, 0.62, 16).translate([x - 1.7, sgn * 6.45, 14.2]))
        base = M.hull(union([box([x - 2.4, min(yo, sgn * 5.6), 12.0], [x + 2.4, max(yo, sgn * 5.6), 13.2])]))
        out.append(base)
    zh = 12.55                                                                   # water header along the ledge
    c = (yo + sgn * 0.35, zh)
    sec = cs_union([circle(c, 0.62, 24), CS.square((0.02, 0.02)).translate((yo - sgn * 0.01 - 0.01, zh - 0.35 - 0.62 * S2))]).hull()
    out.append(along_x(sec, 0.4, VE_L - 0.6))
    for x in VE_CYL:
        out.append(along_x(circle(c, 0.82, 24) ^ CS.square((40.0, 5.0)).translate((-20.0, zh)), x - 0.25, x + 0.25))
    for x in np.arange(1.0, VE_L - 0.4, 1.6):                                    # pan flange bolts
        out.append(bolt_y(x, sgn * 7.4, 7.0, sgn, 0.17))
    return out


def _ve_turbo():
    """The turbocharger at the drive end, one with the engine: on its bracket over the flywheel housing,
    the turbine at the exhaust manifold's end, the stack up, the compressor and its covered inlet out."""
    x0 = VE_L
    zt, zp = 22.6, 18.4
    out = [along_y(poly([(x0 - 0.01, 14.0), (x0 + 3.4, 14.0), (x0 + 7.8, zp), (x0 - 0.01, zp)]), -4.6, 4.6)]
    for y in (-3.4, 0.0, 3.4):                                                   # bracket ribs' bolts
        out.append(bolt_z(x0 + 7.2, y, zp, 0.3, 0.3))

    def housing(xa, xb, r):
        w = r * 0.72
        return along_x(cs_union([circle((0.0, zt), r, 72), poly([(-w, zp - 0.1), (w, zp - 0.1), (r / S2, zt - r / S2), (-r / S2, zt - r / S2)])]), xa, xb)
    out += [housing(x0 - 0.6, x0 + 0.1, 3.3), housing(x0 + 0.05, x0 + 3.3, 3.95), housing(x0 + 3.29, x0 + 4.3, 2.7),
            housing(x0 + 4.29, x0 + 6.5, 3.8), housing(x0 + 6.49, x0 + 7.0, 3.0)]
    for r, x, n in ((3.55, x0 + 6.5, 12), (2.1, x0 + 7.0, 8)):                   # compressor cover and inlet cover bolts
        for k in range(n):
            y, dz = polar(r, 360.0 * k / n + 15)
            if dz > -2.5:
                out.append(bolt_x(x, y, zt + dz, 1, 0.2))
    out.append(cyl_x(x0 + 6.99, x0 + 7.3, 0.0, zt, 0.8, 24))
    for a in range(0, 181, 20):                                                  # turbine casing ribs over the top
        out.append(box([x0 + 0.4, 3.7, -0.2], [x0 + 3.0, 4.3, 0.2]).rotate([a, 0, 0]).translate([0, 0, zt]))
    stack = rrect(x0 + 0.5, -1.9, x0 + 2.9, 1.9, 0.6)                             # exhaust stack and its cover
    top = rrect(x0 + 0.1, -2.3, x0 + 3.3, 2.3, 0.8)
    out += [ext_z(stack, zt + 3.0, 28.2), loft(stack, 27.2, top, 27.7), ext_z(top, 27.69, 28.4)]
    for x in (x0 + 0.5, x0 + 2.9):
        for y in (-1.7, 0.0, 1.7):
            out.append(bolt_z(x, y, 28.4, 0.2, 0.2))
    return out


def _ve_free_end():
    """The free end: the gear case with its bolts, the damper housing, the two pumps, the governor; the
    aftercooler on its bracket with its core and water flanges; two oil filters standing on the skid."""
    out = []
    face = -2.6
    case = poly([(-4.6, VE_H - 0.3), (4.6, VE_H - 0.3), (6.6, VE_H + 2.0), (6.6, 12.6), (5.0, 14.2), (-5.0, 14.2), (-6.6, 12.6), (-6.6, VE_H + 2.0)])
    out.append(along_x(case, face, 0.01))
    for y in np.arange(-3.9, 4.0, 1.56):
        for z in (VE_H + 0.5, 12.5):
            out.append(bolt_x(face, y, z, -1, 0.2))
    for z in np.arange(6.0, 12.2, 1.5):
        for y in (-6.1, 6.1):
            out.append(bolt_x(face, y, z, -1, 0.2))
    out += [boss_x(face, 0.0, VE_ZC, 2.5, -1.0, 64), boss_x(face - 0.99, 0.0, VE_ZC, 1.0, -0.4, 32)]                # damper housing
    for k in range(8):
        y, dz = polar(2.1, 45 * k)
        out.append(bolt_x(face - 1.0, y, VE_ZC + dz, -1, 0.2))
    for y, r in ((-4.5, 1.4), (4.5, 1.55)):                                      # lube and water pumps
        out += [boss_x(face, y, 10.0, r, -1.5, 40), boss_x(face - 1.49, y, 10.0, r * 0.5, -0.4, 24)]
        for k in range(6):
            dy, dz = polar(r - 0.3, 60 * k + 30)
            out.append(bolt_x(face - 1.5, y + dy, 10.0 + dz, -1, 0.16))
    ax0 = -4.6                                                                   # aftercooler
    out.append(along_y(poly([(face, 14.0 - 1.2), (0.5, 12.8), (0.5, 15.0), (ax0, 15.0), (ax0, 14.8)]), -5.0, 5.0))
    out.append(box([ax0, -5.0, 14.99], [0.5, 5.0, 23.2]))
    core = [(ax0 - 0.35, 15.6), (ax0 + 0.1, 15.15), (ax0 + 0.1, 22.2), (ax0 - 0.35, 22.2)]
    frame = along_y(poly(core), -4.4, 4.4) - box([ax0 - 1, -3.9, 16.1], [ax0 + 0.01, 3.9, 21.7])
    out.append(frame)
    for z in np.arange(16.3, 21.5, 0.5):                                         # its fins, two layers and two layers
        out.append(box([ax0 - 0.25, -3.95, z], [ax0 + 0.1, 3.95, z + 0.2]))
    out.append(box([ax0 - 0.3, -0.25, 15.9], [ax0 + 0.1, 0.25, 22.0]))
    for s in (-1.0, 1.0):
        for z in (17.0, 21.2):                                                   # water flanges on its ends
            out += [boss_y(-2.0, s * 4.99, z, 0.95, s * 0.9, 32), boss_y(-2.0, s * 5.88, z, 0.55, s * 0.2, 24)]
        for x in (ax0 + 0.6, -0.3):
            for z in np.arange(15.8, 22.9, 1.35):
                out.append(bolt_y(x, s * 5.0, z, s, 0.17))
        yf = s * 4.7                                                             # oil filters
        xf = -6.9
        out += [M.cylinder(8.2, 1.65, 1.65, 48).translate([xf, yf, VE_H - 0.3]), M.cylinder(0.5, 1.95, 1.95, 48).translate([xf, yf, VE_H + 7.4]),
                M.cylinder(0.35, 1.5, 1.95, 48).translate([xf, yf, VE_H + 7.06]), M.cylinder(0.5, 0.5, 0.5, 6).translate([xf, yf, VE_H + 7.89]),
                along_x(tear((yf, VE_H + 4.4), 0.6, 20), xf, face + 0.1), M.cylinder(0.4, 1.8, 1.8, 48).translate([xf, yf, VE_H - 0.01])]
        for k in range(8):
            x, y = polar(1.6, 45 * k)
            out.append(bolt_z(xf + x, yf + y, VE_H + 7.9, 0.17, 0.2))
    out.append(box([-3.9, -1.1, 23.1], [-2.3, 1.1, 24.4]))                       # governor on top
    out += [M.cylinder(0.9, 0.7, 0.7, 24).translate([-3.1, 0, 24.3]), M.cylinder(0.4, 0.4, 0.4, 6).translate([-3.1, 0, 25.1])]
    return out


@solid
def v12_engine():
    """A twelve-cylinder four-stroke locomotive engine on its shipping skid, in one piece: twelve separate
    cylinder units standing out of the crankcase in a 45 degree V, the air manifold and the exhaust manifold
    down the V with an elbow from every head, fuel pumps and lines, the water headers, twelve crankcase
    doors, the free end with its pumps, filters and aftercooler, the flywheel housing and coupling, and the
    turbocharger over it. Skid black, engine green."""
    h, zc = VE_H, VE_ZC
    W = 8.2
    x0, x1 = -10.2, VE_L + 8.6
    skid = box([x0, -W, 0.0], [x1, W, h])
    for s in (-1.0, 1.0):                                                        # its side beams' webs
        for xa in np.arange(x0 + 0.8, x1 - 6.0, 9.65):
            skid = skid - box([xa, min(s * (W - 0.5), s * (W + 1)), 0.7], [xa + 8.85, max(s * (W - 0.5), s * (W + 1)), h - 0.7])
    skid = skid - union([box([xf - 2.0, -20, -1], [xf + 2.0, 20, 1.2]) for xf in (6.0, VE_L - 6.0)])
    parts = [skid]
    for xe in (x0 + 1.2, x1 - 1.2):                                              # lifting eyes
        for s in (-1.0, 1.0):
            y = s * (W - 0.6)
            eye = union([box([xe - 0.9, y - 0.4, h - 0.01], [xe + 0.9, y + 0.4, h + 0.9]), cyl_y(y - 0.4, y + 0.4, xe, h + 0.9, 0.9, 24)])
            parts.append(eye - cyl_y(-20, 20, xe, h + 0.95, 0.4, 16))
    t = math.radians(VE_A)
    c, sn = math.cos(t), math.sin(t)
    yd, zd = VE_S0 * sn, zc + VE_S0 * c
    outer, inner = (yd + 2.55 * c, zd - 2.55 * sn), (yd - 2.55 * c, zd + 2.55 * sn)
    half = [(4.6, h - 0.3), (4.6, h + 1.0), (VE_Y, h + 3.4), (7.4, h + 3.8), (7.4, h + 4.3), (VE_Y, h + 4.3), (VE_Y, 13.2), outer, inner]
    parts.append(along_x(poly(half + [(-y, z) for y, z in half[::-1]]), 0.0, VE_L))                  # crankcase
    for x in np.arange(1.2, VE_L, 4.86):                                         # hold-down bolts to the skid
        for s in (-1.0, 1.0):
            parts += [box([x - 0.7, min(s * 4.5, s * 5.6), h - 0.01], [x + 0.7, max(s * 4.5, s * 5.6), h + 0.5]), bolt_z(x, s * 5.15, h + 0.5, 0.26, 0.3)]
    jug = _jug()
    for x in VE_CYL:
        parts.append(jug.rotate([-VE_A, 0, 0]).translate([x, 0, zc]))
        parts.append(jug.mirror([0, 1, 0]).rotate([VE_A, 0, 0]).translate([x, 0, zc]))
    for s in (-1.0, 1.0):
        parts += _ve_side(s)
    zm = 21.4                                                                    # air manifold in the V, exhaust over it
    parts.append(box([0.4, -1.3, 15.5], [VE_L, 1.3, zm]))
    r = 1.7
    ze = zm - 0.2 + r * S2
    parts.append(along_x(tear((0.0, ze), r, 48), 1.0, VE_L + 0.1))
    ups = CS.square((40.0, 20.0)).translate((-20.0, ze))
    for k, x in enumerate(VE_CYL):
        for s in (-1.0, 1.0):                                                    # elbow, its flange on the head
            head = box([x - 1.0, min(s * 2.5, s * 3.2), 19.7], [x + 1.0, max(s * 2.5, s * 3.2), 22.0])
            pipe = box([x - 1.0, min(s * 0.9, s * 1.0), 21.9], [x + 1.0, max(s * 0.9, s * 1.0), ze + 0.9])
            parts.append(M.hull(union([head, pipe])))
        if k < 5:                                                                # bellows joint
            for dx in (-0.6, 0.0, 0.6):
                parts.append(along_x(circle((0.0, ze), r + 0.28, 48) ^ ups, x + VE_P / 2 + dx - 0.17, x + VE_P / 2 + dx + 0.17))
        parts.append(box([x - 1.5, -0.9, ze + r - 0.4], [x + 1.5, 0.9, ze + r + 0.25]))              # heat shield
        for dx in (-1.1, 1.1):
            parts.append(bolt_z(x + dx, 0.0, ze + r + 0.25, 0.2, 0.2))
    fly = poly([(-4.6, h - 0.3), (4.6, h - 0.3), (6.8, h + 2.2), (6.8, 12.4), (5.0, 14.2), (-5.0, 14.2), (-6.8, 12.4), (-6.8, h + 2.2)])
    parts.append(along_x(fly, VE_L - 0.01, VE_L + 3.4))                          # flywheel housing
    for y in np.arange(-4.0, 4.1, 1.6):
        parts.append(bolt_x(VE_L + 3.4, y, 13.5, 1, 0.2))
    for z in np.arange(6.2, 12.2, 1.4):
        for y in (-6.2, 6.2):
            parts.append(bolt_x(VE_L + 3.4, y, z, 1, 0.2))
    parts += [boss_x(VE_L + 3.4, 0.0, zc, 3.7, 0.6, 72), boss_x(VE_L + 3.99, 0.0, zc, 2.0, 0.4, 48)]                 # coupling disc
    for k in range(12):
        y, dz = polar(3.15, 30 * k)
        parts.append(bolt_x(VE_L + 4.0, y, zc + dz, 1, 0.24))
    parts += _ve_turbo() + _ve_free_end()
    return union(parts)


JG_PAL = 2.4


@solid
def jug_pallet():
    """Six exchange cylinder units for the engine standing on a pallet, banded to a batten."""
    parts = [_plank_skid(20.4, 14.0, JG_PAL, plank=3.4)]
    jug = _jug().translate([0, 0, JG_PAL - VE_S0 + 0.59])
    for x in (-6.4, 0.0, 6.4):
        for y in (-3.4, 3.4):
            parts.append(jug.translate([x, y, 0]))
    m = union(parts)
    return m ^ box([-50, -50, 0], [50, 50, 50])


def scene_v12():
    L = ft(40.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    _place(s, v12_engine(), "Black", (VE_H, "Mistletoe Green"), L / 2, zd)
    for x in (18.0, L - 18.0):
        _place(s, jug_pallet(), "Cocoa Brown", (JG_PAL, "Mistletoe Green"), x, zd, rz=90.0)
    return s


SCENES = {"combos": scene_combos, "crankshaft": scene_crankshaft, "radcores": scene_radiators, "compressors": scene_compressors,
          "v12": scene_v12}
