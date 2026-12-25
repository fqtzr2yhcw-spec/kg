"""Flatcar loads, third series, continued: the oilfield batch's second and third groups (LOADS_BATCH3.md,
3A). Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3: every overhang
45 degrees or less (or 0.5 mm or less), horizontal pipes as teardrops, nothing floating, no sealed
pockets, colour changes on the 0.2 mm grid."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, keel, solid, _place
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear

R45 = math.sqrt(0.5)


def cyl_y(y0, y1, x, z, r, seg=40):
    return M.cylinder(y1 - y0, r, r, seg).rotate([-90, 0, 0]).translate([x, y0, z])


def _lug_cs(c, r, angles):
    """Hammer lugs round a threaded cover of radius r at c: radial bars 0.6 wide standing 0.45 proud."""
    return cs_union([CS.square((0.65, 0.6)).translate((r - 0.2, -0.3)).rotate(t).translate(tuple(c)) for t in angles])


def boss_x(x, y, z, r, h, seg=48):
    """A round cover or boss standing h proud of a face at x, looking +x (h < 0: looking -x). Its
    underside is skirted back to the face at 45 degrees, so it prints on a vertical face without the
    teardrop's point showing."""
    x1 = x + h
    lo, hi = min(x, x1), max(x, x1)
    disc = lambda xa, zc: cyl_x(xa - 0.005, xa + 0.005, y, zc, r, seg)
    xw = x - 0.01 if h > 0 else x + 0.01
    return M.batch_hull([disc(x1, z), disc(xw, z), disc(xw, z - abs(h) - 0.01)]) if abs(h) > 0.45 else cyl_x(lo - 0.01, hi + 0.01, y, z, r, seg)


def boss_y(x, y, z, r, h, seg=48):
    """boss_x for a face at y, looking +y (h > 0) or -y (h < 0)."""
    y1 = y + h
    lo, hi = min(y, y1), max(y, y1)
    disc = lambda ya, zc: cyl_y(ya - 0.005, ya + 0.005, x, zc, r, seg)
    yw = y - 0.01 if h > 0 else y + 0.01
    return M.batch_hull([disc(y1, z), disc(yw, z), disc(yw, z - abs(h) - 0.01)]) if abs(h) > 0.45 else cyl_y(lo - 0.01, hi + 0.01, x, z, r, seg)


def lug_cap_x(x, y, z, r, h=0.9):
    """A threaded valve cover on a face looking +x: the cover (skirted underneath, it prints on a
    vertical face), a hex boss in the middle and hammer lugs round its upper half."""
    return union([boss_x(x, y, z, r, h, 40),
                  along_x(_lug_cs((y, z), r, (0.0, 60.0, 120.0, 180.0)), x - 0.01, x + h - 0.15),
                  along_x(circle((y, z), r * 0.4, 6), x + h - 0.01, x + h + 0.3)])


def lug_cap_z(x, y, z, r, h=1.0):
    """A threaded valve cover on a top face: disc, six hammer lugs and a hex boss."""
    return union([ext_z(circle((x, y), r, 40), z - 0.01, z + h),
                  ext_z(_lug_cs((x, y), r, (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)), z - 0.01, z + h - 0.2),
                  M.cylinder(0.3, r * 0.4, r * 0.4, 6).translate([x, y, z + h - 0.01])])


def oil_skid(L, W, h, x0=0.0):
    """An oilfield skid, solid: deck plate on two side beams (their webs shown by a groove along each
    side), ends cut at 45 degrees for skidding, padeyes at the corners, a bolt row round the deck.
    From x0 to x0 + L (the skidding ends beyond), bottom at z = 0, top at h."""
    sec = poly([(x0, 0.0), (x0 + L, 0.0), (x0 + L + h, h), (x0 - h, h)])
    m = along_y(sec, -W / 2, W / 2)
    m = m - box([x0, -W / 2 - 0.1, 0.7], [x0 + L, -W / 2 + 0.4, h - 0.7]) - box([x0, W / 2 - 0.4, 0.7], [x0 + L, W / 2 + 0.1, h - 0.7])
    parts = [m]
    for x in (x0 + 1.0, x0 + L - 1.0):
        for y in (-W / 2 + 1.3, W / 2 - 1.3):
            pe = union([box([x - 0.45, y - 1.0, h - 0.01], [x + 0.45, y + 1.0, h + 1.0]), cyl_x(x - 0.45, x + 0.45, y, h + 1.0, 1.0, 24)])
            pe = pe - cyl_x(x - 0.55, x - 0.2, y, h + 1.0, 0.42, 16) - cyl_x(x + 0.2, x + 0.55, y, h + 1.0, 0.42, 16)
            parts.append(pe)
    for x in np.arange(x0 + 3.0, x0 + L - 2.0, 3.0):
        for y in (-W / 2 + 0.5, W / 2 - 0.5):
            parts.append(bolt_z(x, y, h, 0.2, 0.2))
    return union(parts)


# ================================================================== 5. triplex mud pump
MP_SKID = 2.8                # black skid below, the pump red above
MP_W = 30.0


@solid
def mud_pump():
    """A triplex drilling mud pump on its skid. Power end: the cast frame with its bull gear cover and
    bolt ring, split line flange, pinion housing, three bolted crosshead covers on the front deck, lube
    pump and cooler behind; the AC motor across the top on its saddles, with blower and terminal box,
    belted down to the pinion in a louvred guard. The spacer with the three pony rods and their clamps
    in open bays, the liner spray header over them. Fluid end: three modules, each with its cylinder
    head cover, suction cover and discharge cover with hammer lugs; discharge manifold across the top
    with the pulsation dampener, relief valve and gauge; suction manifold low across the front."""
    z0 = MP_SKID
    parts = [oil_skid(52.0, MP_W, z0)]
    # ---- power end, x 4..32
    frame = cs_union([CS.square((17.0, 12.6 - z0 + 0.01)).translate((4.0, z0 - 0.01)), circle((14.0, 14.0), 6.5, 72)]).hull()
    frame = cs_union([frame, CS.square((28.0, 12.6 - z0 + 0.01)).translate((4.0, z0 - 0.01))])
    parts.append(along_y(frame, -10.5, 10.5))
    for sg in (-1.0, 1.0):                                                             # split line flange, 45 degree underside
        parts.append(along_x(poly([(sg * 10.49, 11.6), (sg * 10.9, 12.0), (sg * 10.9, 12.6), (sg * 10.49, 12.6)]), 4.0, 32.0))
    parts.append(boss_y(14.0, -10.5, 14.0, 7.0, -1.5, 96))                             # bull gear cover
    parts.append(boss_y(14.0, -11.99, 14.0, 2.2, -0.6, 40))                            # its hub cap
    for k in range(18):
        t = 2 * math.pi * k / 18
        bx, bz = 14.0 + 6.3 * math.cos(t), 14.0 + 6.3 * math.sin(t)
        if bz > 14.0 - 4.4:
            parts.append(bolt_y(bx, -12.0, bz, -1, 0.22))
    parts.append(box([18.0, 10.49, z0 - 0.01], [30.0, 12.5, 11.0]))                    # pinion housing
    for y in (-7.0, 0.0, 7.0):                                                         # crosshead covers
        parts.append(ext_z(rrect(24.0, y - 2.6, 30.6, y + 2.6, 0.6), 12.59, 13.0))
        for bx in (24.6, 27.3, 30.0):
            for dy in (-2.1, 2.1):
                parts.append(bolt_z(bx, y + dy, 13.0, 0.2, 0.2))
    # ---- lube pump and cooler behind the power end
    parts.append(box([0.7, -9.0, z0 - 0.01], [3.6, -2.5, 8.0]))                        # cooler
    for z in np.arange(z0 + 0.8, 7.6, 0.8):
        parts.append(box([0.4, -8.6, z], [0.71, -2.9, z + 0.35]))
    parts.append(cyl_y(3.0, 8.5, 2.2, z0 + 1.6, 1.2, 32))                              # lube pump and motor
    parts.append(along_y(keel(2.2, z0 + 1.6, 1.2, z0 - 0.01), 3.0, 8.5))
    parts.append(cyl_y(8.49, 9.2, 2.2, z0 + 1.6, 1.5, 32))
    parts.append(along_y(keel(2.2, z0 + 1.6, 1.5, z0 - 0.01), 8.49, 9.2))
    # ---- AC motor across the top, belted down to the pinion
    mx, mz, mr = 14.0, 24.5, 4.2
    parts.append(cyl_y(-9.5, 12.5, mx, mz, mr, 72))
    parts.append(cyl_y(-10.3, -9.49, mx, mz, 3.5, 56))                                 # end bell
    for y0 in (-7.6, 5.0):                                                             # saddles
        parts.append(along_y(keel(mx, mz, mr, 16.0), y0, y0 + 1.8))
    for k in range(9):                                                                 # cooling fins, top half
        th = -60.0 + k * 15.0
        fin = box([-0.22, -9.0, mr - 0.1], [0.22, 12.0, mr + 0.45]).rotate([0, th, 0])
        parts.append(fin.translate([mx, 0, mz]))
    parts.append(box([11.0, -8.6, 27.4], [17.0, -3.0, 31.0]))                          # blower
    parts.append(along_x(rrect(-8.0, 28.0, -3.6, 30.4, 0.4), 16.99, 17.3))
    parts.append(box([12.5, 3.0, 28.3], [15.5, 7.0, 29.9]))                            # terminal box
    guard = cs_union([circle((mx, mz), 3.4, 48), circle((24.0, 8.0), 3.0, 40), CS.square((8.0, 4.0)).translate((20.0, z0 - 0.01))]).hull()
    parts.append(along_y(guard, 12.49, 14.5))                                          # belt guard
    for k in range(5):
        a = 0.15 + 0.17 * k
        gx, gz = mx + (24.0 - mx) * a, mz + (8.0 - mz) * a
        parts.append(box([gx - 1.2, 14.49, gz - 0.2], [gx + 1.2, 14.8, gz + 0.2]))     # guard louvres
    # ---- spacer, x 32..35.5, with the pony rods in open bays
    spacer = box([32.0, -10.5, z0 - 0.01], [35.5, 10.5, 10.0])
    for y in (-7.0, 0.0, 7.0):
        spacer = spacer - box([32.3, y - 1.6, 8.0], [35.2, y + 1.6, 10.1])
    parts.append(spacer)
    for y in (-7.0, 0.0, 7.0):
        parts.append(cyl_x(32.0, 35.51, y, 8.0, 0.9, 32))                              # pony rod
        parts.append(cyl_x(33.3, 34.2, y, 8.0, 1.1, 32))                               # clamp
    parts.append(along_y(tear((33.75, 10.6), 0.45, 16), -10.0, 10.0))                  # liner spray header
    # ---- fluid end, x 35.5..43.5
    for y in (-7.0, 0.0, 7.0):
        parts.append(box([35.49, y - 3.0, z0 + 1.2], [43.5, y + 3.0, 13.0]))
        parts.append(box([36.0, y - 2.6, z0 - 0.01], [43.2, y + 2.6, z0 + 1.21]))
        parts.append(lug_cap_x(43.5, y, 9.6, 2.1))                                     # cylinder head cover
        parts.append(lug_cap_x(43.5, y, 5.6, 1.4, 0.7))                                # suction cover
        parts.append(lug_cap_z(40.0, y, 13.0, 1.9))                                    # discharge cover
        for dy in (-2.4, 2.4):
            parts.append(bolt_x(43.5, y + dy, 12.2, 1, 0.2))
    parts.append(box([35.5, -10.0, 12.99], [37.1, 10.0, 13.6]))                        # discharge manifold
    parts.append(along_y(tear((36.3, 14.0), 1.25, 32), -10.0, 10.0))
    for y in (-10.0, 10.0):
        parts.append(along_y(tear((36.3, 14.0), 1.7, 40), y - 0.25, y + 0.25))
    dx, dy = 36.3, 7.0                                                                 # pulsation dampener
    parts += [M.cylinder(1.6, 1.0, 1.0, 24).translate([dx, dy, 14.8]),
              M.cylinder(2.2, 1.0, 3.2, 56).translate([dx, dy, 16.39]),                # its cone, 45 degrees
              M.cylinder(1.0, 3.5, 3.5, 56).translate([dx, dy, 18.58]),                # bolted flange
              M.cylinder(3.0, 3.2, 3.2, 56).translate([dx, dy, 19.57]),
              M.cylinder(1.4, 3.2, 1.8, 56).translate([dx, dy, 22.56]),
              M.cylinder(0.8, 0.9, 0.9, 24).translate([dx, dy, 23.95])]
    for k in range(12):
        t = 2 * math.pi * k / 12
        parts.append(bolt_z(dx + 3.3 * math.cos(t), dy + 3.3 * math.sin(t), 19.58, 0.18, 0.2))
    parts += [M.cylinder(2.6, 0.7, 0.7, 24).translate([dx, -7.5, 14.8]),              # relief valve
              M.cylinder(1.2, 0.95, 0.95, 24).translate([dx, -7.5, 17.39]),
              M.cylinder(0.6, 0.5, 0.5, 6).translate([dx, -7.5, 18.58])]
    parts.append(along_y(tear((dx, 15.6), 0.35, 12), -7.5, -6.0))                      # its vent
    parts.append(M.cylinder(1.0, 0.4, 0.4, 16).translate([dx, -3.5, 14.8]))           # gauge on its stub
    parts.append(along_x(tear((-3.5, 16.6), 0.9, 32), dx - 0.3, dx + 0.3))
    parts.append(along_y(tear((46.5, z0 + 1.2), 1.4, 40), -12.0, 12.0))                # suction manifold
    for y in (-12.0, 11.5):
        parts.append(along_y(tear((46.5, z0 + 1.2), 2.0, 48), y, y + 0.5))
    for y in (-7.0, 0.0, 7.0):
        parts.append(box([43.49, y - 0.9, z0 - 0.01], [46.5, y + 0.9, z0 + 1.6]))       # suction legs
    return union(parts)


CP_SKID = 1.6


@solid
def charging_pump():
    """The mud pump's centrifugal charging pump on its own skid: volute casing with the suction flange
    in front and the discharge rising off the top, bearing frame, coupling guard, AC motor."""
    z0 = CP_SKID
    zc = z0 + 4.2
    parts = [oil_skid(22.0, 11.0, z0)]
    parts.append(cyl_x(2.0, 4.6, 0.0, zc, 3.6, 72))                                    # volute
    parts.append(along_x(keel(0.0, zc, 3.6, z0 - 0.01), 2.0, 4.6))
    parts.append(boss_x(4.6, 0.0, zc, 2.6, -0.4, 48))
    parts.append(cyl_x(-0.5, 2.01, 0.0, zc, 1.3, 40))                                  # suction nozzle and flange
    parts.append(cyl_x(-0.9, -0.49, 0.0, zc, 1.9, 48))
    parts.append(along_x(keel(0.0, zc, 1.9, z0 - 0.01), -0.9, -0.49))
    parts.append(along_x(keel(0.0, zc, 1.3, z0 - 0.01), -0.5, 2.01))
    for k in range(6):
        t = 2 * math.pi * k / 6 + math.pi / 6
        parts.append(bolt_x(-0.9, 1.55 * math.cos(t), zc + 1.55 * math.sin(t), -1, 0.16))
    parts.append(M.cylinder(4.4, 1.0, 1.0, 32).translate([3.3, 1.6, zc + 1.5]))       # discharge and its flange
    parts.append(M.cylinder(0.4, 1.0, 1.5, 40).translate([3.3, 1.6, zc + 5.89]))
    parts.append(M.cylinder(0.4, 1.5, 1.5, 40).translate([3.3, 1.6, zc + 6.28]))
    for k in range(6):
        t = 2 * math.pi * k / 6
        parts.append(bolt_z(3.3 + 1.2 * math.cos(t), 1.6 + 1.2 * math.sin(t), zc + 6.68, 0.15, 0.2))
    parts.append(cyl_x(4.59, 9.5, 0.0, zc, 1.8, 40))                                   # bearing frame
    parts.append(box([5.0, -2.2, z0 - 0.01], [9.2, 2.2, zc - 1.0]))
    parts.append(along_x(keel(0.0, zc, 1.8, zc - 1.01), 5.0, 9.2))
    parts.append(M.cylinder(0.8, 0.35, 0.35, 16).translate([7.0, 0.0, zc + 1.7]))     # oiler
    guard = cs_union([CS.square((4.8, zc - z0 + 0.01)).translate((-2.4, z0 - 0.01)), circle((0.0, zc), 2.4, 40)]).hull()
    parts.append(along_x(guard, 9.49, 12.6))                                           # coupling guard
    parts.append(cyl_x(12.59, 13.4, 0.0, zc, 3.3, 56))                                 # motor
    parts.append(along_x(keel(0.0, zc, 3.3, z0 - 0.01), 12.6, 13.4))
    parts.append(cyl_x(13.39, 20.6, 0.0, zc, 3.0, 56))
    parts.append(along_x(keel(0.0, zc, 3.0, z0 - 0.01), 13.8, 20.2))
    for k in range(9):
        th = -60.0 + k * 15.0
        parts.append(box([13.8, -0.2, 2.9], [20.2, 0.2, 3.35]).rotate([th, 0, 0]).translate([0, 0, zc]))
    parts.append(boss_x(20.59, 0.0, zc, 2.6, 0.45, 48))                                # fan cover
    parts.append(box([15.0, -1.5, zc + 2.6], [17.4, 1.5, zc + 3.9]))                   # terminal box
    return union(parts)


def scene_mudpump():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, mud_pump(), "Black", (MP_SKID, "Red"), L / 2 - 15.0, zd)
    _place(s, charging_pump(), "Black", (CP_SKID, "Red"), L / 2 + 36.0, zd)
    return s


# ================================================================== 6. drawworks
DW_SKID = 2.8                # black skid below, the drawworks gray above
DW_ZC = 14.5                 # the drum's axis


@solid
def drawworks():
    """A rig drawworks on its skid, the drum along the car. The Lebus-grooved drum between its two
    brake discs, three calipers on each; split end housings with their bolted flanges, inspection
    covers and lifting eyes; the transmission and AC motor at one end, the eddy current auxiliary
    brake with its water connections at the other; driller's side walkway grating, brake cooling
    water line along the back, lube pump on the skid."""
    z0, zc = DW_SKID, DW_ZC
    R, RD, RH = 6.0, 10.0, 8.5
    xa, xb = 12.0, 38.0
    parts = [oil_skid(70.0, 28.0, z0, -7.0)]
    zf = zc - RD * R45                                                                 # the discs' 45 degree tangents
    parts.append(box([11.0, -7.4, z0 - 0.01], [39.0, 7.4, zf]))                        # frame under drum and discs
    parts.append(along_x(keel(0.0, zc, R, zf), xa, xb))
    for x in np.arange(xa, xb - 0.05, 0.8):                                            # Lebus grooving
        parts.append(cyl_x(x, x + 0.45, 0.0, zc, R, 96))
    parts.append(cyl_x(xa - 0.01, xb + 0.01, 0.0, zc, R - 0.35, 96))
    for xd in (xa - 1.0, xb):                                                          # brake discs
        parts.append(cyl_x(xd, xd + 1.0, 0.0, zc, RD, 128))
        parts.append(cyl_x(xd - 0.2, xd + 1.2, 0.0, zc, 3.0, 48))                      # hub
        for ang in (45.0, 90.0, 135.0):                                                # calipers
            cal = box([xd - 0.45, -1.5, RD - 2.0], [xd + 1.45, 1.5, RD + 0.8]).rotate([ang - 90.0, 0, 0])
            parts.append(cal.translate([0, 0, zc]))
    hous = cs_union([CS.square((2 * RH, zc - z0 + 0.01)).translate((-RH, z0 - 0.01)), circle((0.0, zc), RH, 72)]).hull()
    for x0, x1 in ((3.0, xa - 0.99), (xb + 0.99, 47.0)):                               # end housings
        parts.append(along_x(hous, x0, x1))
        for sg in (-1.0, 1.0):                                                         # split flanges, 45 degree undersides
            lug = poly([(sg * RH, zc - 0.6), (sg * (RH + 0.6), zc), (sg * (RH + 0.6), zc + 0.5), (sg * (RH - 0.05), zc + 0.5)])
            parts.append(along_x(lug, x0, x1))
            for bx in np.linspace(x0 + 0.8, x1 - 0.8, 4):
                parts.append(bolt_z(bx, sg * (RH + 0.3), zc + 0.5, 0.2, 0.25))
        parts.append(along_y(rrect(x0 + 1.4, z0 + 1.4, x1 - 1.4, zc - 1.6, 0.5), -RH - 0.3, -RH + 0.01))   # inspection cover
        for bx in (x0 + 1.9, x1 - 1.9):
            for bz in (z0 + 1.9, zc - 2.1):
                parts.append(bolt_y(bx, -RH - 0.3, bz, -1, 0.2))
        xm = (x0 + x1) / 2                                                             # lifting eye on the crown
        eye = union([box([xm - 0.5, -1.2, zc + RH - 0.4], [xm + 0.5, 1.2, zc + RH + 1.2]), cyl_x(xm - 0.5, xm + 0.5, 0.0, zc + RH + 1.2, 1.2, 28)])
        parts.append(eye - cyl_x(xm - 0.6, xm - 0.25, 0.0, zc + RH + 1.2, 0.5, 16) - cyl_x(xm + 0.25, xm + 0.6, 0.0, zc + RH + 1.2, 0.5, 16))
    # ---- auxiliary (eddy current) brake, x -6..3
    parts.append(box([-6.0, -7.2, z0 - 0.01], [3.0, 7.2, zf]))
    parts.append(along_x(keel(0.0, zc, 7.0, zf), -6.0, 3.0))
    parts.append(cyl_x(-6.0, 3.01, 0.0, zc, 6.5, 96))
    for x in np.arange(-5.6, 2.6, 1.0):
        parts.append(cyl_x(x, x + 0.45, 0.0, zc, 7.0, 96))
    parts.append(cyl_x(-6.6, -5.99, 0.0, zc, 4.0, 56))                                 # end cover
    for k in range(8):
        t = 2 * math.pi * k / 8 + math.pi / 8
        if math.sin(t) > -0.5:
            parts.append(bolt_x(-6.6, 3.4 * math.cos(t), zc + 3.4 * math.sin(t), -1, 0.2))
    for y in (-2.5, 2.5):                                                              # water in and out
        parts.append(M.cylinder(2.0, 0.8, 0.8, 24).translate([-1.5, y, zc + 6.0]))
        parts.append(M.cylinder(0.4, 1.2, 1.2, 24).translate([-1.5, y, zc + 7.99]))
    # ---- transmission and AC motor, x 47..63
    parts.append(box([47.0, -10.0, z0 - 0.01], [54.0, 10.0, 19.0]))
    for sg in (-1.0, 1.0):
        parts.append(along_x(poly([(sg * 9.99, 11.4), (sg * 10.6, 12.0), (sg * 10.6, 12.5), (sg * 9.99, 12.5)]), 47.0, 54.0))
        for x in (49.0, 50.75, 52.5):
            ya, yb = sorted((sg * 9.99, sg * 10.4))
            parts.append(box([x - 0.25, ya, z0 + 0.6], [x + 0.25, yb, 11.4]))          # ribs
    parts.append(ext_z(rrect(48.0, -7.0, 53.0, 7.0, 0.6), 18.99, 19.3))               # top cover
    for x in (48.5, 52.5):
        for y in (-6.5, -2.2, 2.2, 6.5):
            parts.append(bolt_z(x, y, 19.3, 0.2, 0.2))
    parts.append(M.cylinder(1.2, 0.5, 0.5, 20).translate([50.5, 0.0, 19.29]))          # breather
    parts.append(M.cylinder(0.5, 0.9, 0.9, 20).translate([50.5, 0.0, 20.48]))
    mz, mr = 10.0, 4.8
    parts.append(cyl_x(54.0, 55.0, 0.0, mz, 5.3, 72))                                  # motor flange
    parts.append(along_x(keel(0.0, mz, 5.3, z0 - 0.01), 54.0, 55.0))
    parts.append(cyl_x(54.99, 63.0, 0.0, mz, mr, 72))
    parts.append(along_x(keel(0.0, mz, mr, z0 - 0.01), 55.5, 62.5))
    for k in range(9):
        th = -60.0 + k * 15.0
        parts.append(box([55.4, -0.22, mr - 0.1], [62.6, 0.22, mr + 0.45]).rotate([th, 0, 0]).translate([0, 0, mz]))
    parts.append(box([59.0, -2.5, 14.0], [63.0, 2.5, 17.2]))                           # blower
    parts.append(box([55.6, -2.0, 14.0], [58.2, 2.0, 15.8]))                           # terminal box
    # ---- walkway grating on the driller's side, cooling water line and lube pump at the back
    grate = box([-4.0, -13.6, z0 - 0.01], [46.0, -10.6, z0 + 0.4])
    for x in np.arange(-3.5, 46.0, 0.8):
        grate = grate - box([x, -13.3, z0 + 0.1], [x + 0.4, -10.9, z0 + 0.41])
    parts.append(grate)
    parts.append(along_x(tear((11.6, z0 + 0.8), 0.6, 20), 0.0, 39.5))
    for x in (11.0, 39.0):
        parts.append(box([x - 0.5, 7.39, z0 - 0.01], [x + 0.5, 11.6, z0 + 1.2]))
    parts.append(cyl_x(40.0, 45.5, 11.0, z0 + 1.6, 1.2, 32))
    parts.append(along_x(keel(11.0, z0 + 1.6, 1.2, z0 - 0.01), 40.0, 45.5))
    return union(parts)


def scene_drawworks():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, drawworks(), "Black", (DW_SKID, "Gray"), L / 2, zd)
    return s


# ================================================================== 7. top drive and traveling block
TD_SKID = 2.4                # black shipping skid below, the top drive yellow above
TD_W = 32.0
TD_Y = -3.0                  # the top drive sits off centre on its skid, the links and elevator beside it


def _sweep(sec, pts):
    """A section (in the plane across the path: across, z) swept along a path in the xy plane, as hulls
    of thin slabs, so a teardrop keeps its point down all the way round a bend."""
    slabs = []
    for i, (x, y) in enumerate(pts):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        slabs.append(along_x(sec, -0.005, 0.005).rotate([0, 0, ang]).translate([x, y, 0.0]))
    return union([M.batch_hull([slabs[i], slabs[i + 1]]) for i in range(len(slabs) - 1)])


def _top_drive():
    """The top drive itself, lying on its back on its guide dolly: x runs up the top drive (pipe
    handler at low x, motor and blower at high x), z from its back to its front."""
    zd = 5.4                                                                           # dolly top
    sy = 2.5                                                                           # main shaft, off centre
    zs = 11.0
    parts = [box([9.0, -9.5, TD_SKID - 0.01], [63.0, 9.5, zd])]                        # guide dolly
    for sg in (-1.0, 1.0):
        parts[0] = parts[0] - box([10.0, sg * 9.5 - 0.4, TD_SKID + 0.7], [62.0, sg * 9.5 + 0.4, zd - 0.7])
        for x in (11.5, 20.0, 52.0, 60.5):                                             # guide roller housings
            ya, yb = sorted((sg * 9.49, sg * 10.1))
            parts.append(box([x - 1.2, ya, TD_SKID + 0.4], [x + 1.2, yb, zd - 0.4]))
    # ---- gearbox
    gb = rrect(30.0, -8.5, 44.0, 8.5, 2.0)
    parts.append(ext_z(gb, zd - 0.01, 16.0))
    parts.append(M.batch_hull([ext_z(gb, 10.49, 10.5), ext_z(gb.offset(0.5, circular_segments=12), 10.99, 11.5)]))   # split flange
    for x in np.arange(31.0, 43.6, 1.5):
        for sg in (-1.0, 1.0):
            parts.append(bolt_z(x, sg * 8.75, 11.5, 0.18, 0.2))
    parts.append(ext_z(rrect(32.0, -6.5, 42.0, 6.5, 0.8), 15.99, 16.3))               # inspection cover
    for x in (32.6, 37.0, 41.4):
        for y in (-5.9, 5.9):
            parts.append(bolt_z(x, y, 16.3, 0.2, 0.2))
    parts.append(M.cylinder(0.9, 0.6, 0.6, 20).translate([37.0, 0.0, 16.29]))          # breather
    parts.append(M.cylinder(0.4, 1.0, 1.0, 20).translate([37.0, 0.0, 17.18]))
    # ---- AC motor and its blower
    my, mr = -3.5, 5.0
    parts.append(cyl_x(44.0, 57.0, my, zs, mr, 72))
    parts.append(along_x(keel(my, zs, mr, zd - 0.01), 44.0, 57.0))
    for x in (45.0, 56.0):
        parts.append(cyl_x(x - 0.3, x + 0.3, my, zs, mr + 0.35, 72))                   # end rings
        parts.append(along_x(keel(my, zs, mr + 0.35, zd - 0.01), x - 0.3, x + 0.3))
    parts.append(box([56.99, -9.0, zd - 0.01], [62.0, 1.8, 17.5]))                     # blower housing
    parts.append(ext_z(rrect(57.5, -8.5, 61.5, 1.3, 0.5), 17.49, 17.8))
    parts.append(M.cylinder(2.5, 2.0, 2.0, 40).translate([59.5, -3.6, 17.79]))         # blower motor
    parts.append(M.cylinder(0.6, 2.3, 2.3, 40).translate([59.5, -3.6, 20.28]))
    for k in range(8):                                                                 # intake screen bars
        parts.append(box([62.0 - 0.01, -8.4 + 1.2 * k, zd + 1.0], [62.3, -8.0 + 1.2 * k, 16.5]))
    parts.append(boss_x(62.0, sy, zs, 1.6, 0.6, 40))                                   # encoder cover
    parts.append(box([46.0, 1.5, zd - 0.01], [56.0, 2.5, zs + 3.0]))                   # cable tray
    # ---- swivel and gooseneck off the top of the gearbox, on the main shaft
    path = [(44.0 + 0.5 * i, sy) for i in range(15)]
    path += [(51.0 + 2.6 * math.sin(t), sy + 2.6 - 2.6 * math.cos(t)) for t in np.linspace(0.0, math.pi / 2, 10)[1:]]
    path += [(53.6, sy + 2.6 + 0.5 * i) for i in range(1, 6)]
    parts.append(_sweep(tear((0.0, zs), 1.3, 32), path))
    parts.append(cyl_x(43.99, 46.0, sy, zs, 2.2, 48))                                  # swivel housing
    parts.append(along_x(keel(sy, zs, 2.2, zd - 0.01), 44.0, 46.0))
    parts.append(along_x(keel(sy, zs, 1.3, zd - 0.01), 46.0, 50.0))                    # gooseneck bracket
    ye = sy + 2.6 + 2.5
    parts.append(cyl_y(ye - 0.01, ye + 0.8, 53.6, zs, 1.8, 40))                        # hammer union
    for t in (0.0, 120.0, 240.0):
        r_ = math.radians(t + 90.0)
        parts.append(box([53.6 + 1.6 * math.cos(r_) - 0.35, ye, zs + 1.6 * math.sin(r_) - 0.35],
                         [53.6 + 1.6 * math.cos(r_) + 0.35, ye + 0.8, zs + 1.6 * math.sin(r_) + 0.35]) if math.sin(r_) > -0.6 else None)
    parts.append(along_y(keel(53.6, zs, 1.8, zd - 0.01), ye - 2.0, ye + 0.8))
    # ---- pipe handler below the gearbox
    parts.append(along_x(tear((sy, zs), 1.6, 32), 7.0, 30.01))                         # main shaft and saver sub
    parts.append(cyl_x(7.0, 9.5, sy, zs, 1.5, 32))
    parts.append(along_x(keel(sy, zs, 1.6, TD_SKID - 0.01), 7.0, 9.01))
    parts.append(cyl_x(27.0, 30.01, sy, zs, 5.5, 72))                                  # rotating head
    parts.append(along_x(keel(sy, zs, 5.5, zd - 0.01), 27.0, 30.0))
    for k in range(10):
        t = 2 * math.pi * k / 10
        if math.sin(t) > -0.4:
            parts.append(bolt_x(27.0, sy + 4.7 * math.cos(t), zs + 4.7 * math.sin(t), -1, 0.2))
    for dy in (-6.0, 6.0):                                                             # link ears
        ear = union([box([27.5, sy + dy - 0.7, zd - 0.01], [29.5, sy + dy + 0.7, zs]), cyl_y(sy + dy - 0.7, sy + dy + 0.7, 28.5, zs, 1.0, 24)])
        yo = sy + dy + (0.7 if dy > 0 else -0.7)                                       # sunk eye on the outer face
        parts.append(ear - cyl_y(min(yo, yo - math.copysign(0.35, dy)) - 0.1 * (dy < 0), max(yo, yo - math.copysign(0.35, dy)) + 0.1 * (dy > 0), 28.5, zs, 0.45, 16))
    for x0, x1, r in ((21.0, 24.5, 2.5), (16.5, 20.0, 2.2)):                           # upper and lower IBOP
        parts.append(cyl_x(x0, x1, sy, zs, r, 48))
        parts.append(along_x(keel(sy, zs, r, zd - 0.01), x0, x1))
    parts.append(box([21.5, sy - 3.0, zs + 2.0], [24.0, sy + 3.0, zs + 3.4]))          # IBOP actuator
    for dy in (-2.6, 2.6):
        parts.append(box([21.6, sy + dy - 0.4, zs], [23.9, sy + dy + 0.4, zs + 2.01]))
    bw = cs_union([CS.square((9.0, zs - zd + 0.01)).translate((sy - 4.5, zd - 0.01)), circle((sy, zs), 4.5, 48)]).hull()
    parts.append(along_x(bw, 11.0, 15.5))                                              # torque wrench
    parts.append(along_x(rrect(sy + 4.49, zd - 0.01, sy + 5.6, zs + 1.5, 0.3), 11.5, 15.0))
    return union(parts).translate([0.0, TD_Y, 0.0])


@solid
def top_drive_skid():
    """The top drive on its shipping skid: the top drive lying on its back on its guide dolly (the
    gearbox with its split flange and inspection cover; the AC motor with its blower, intake screen and
    encoder cover; the swivel and gooseneck with its hammer union; the pipe handler's rotating head and
    link ears, upper and lower IBOPs with their actuator, the torque wrench and saver sub), and beside
    it, lying flat on the skid, its pair of elevator links and the elevator."""
    z0 = TD_SKID
    parts = [oil_skid(70.0, TD_W, z0), _top_drive()]
    for yl in (10.3, 13.3):                                                            # elevator links
        parts.append(box([15.0, yl - 0.7, z0 - 0.01], [55.0, yl + 0.7, z0 + 1.2]))
        for x in (15.0, 55.0):
            eye = ext_z(circle((x, yl), 1.8, 32), z0 - 0.01, z0 + 1.2) - ext_z(circle((x, yl), 0.85, 24), z0 + 0.3, z0 + 1.3)
            parts.append(eye)
    ex, ey = 7.5, 11.8                                                                 # elevator, lying flat
    el = ext_z(circle((ex, ey), 3.8, 64), z0 - 0.01, z0 + 2.2) - ext_z(circle((ex, ey), 1.7, 48), z0 + 0.4, z0 + 2.3)
    el = el - box([ex - 4.0, ey - 0.12, z0 + 1.6], [ex - 1.6, ey + 0.12, z0 + 2.3])    # hinge split
    parts.append(el)
    for sg in (-1.0, 1.0):                                                             # link lugs
        parts.append(ext_z(rrect(ex + 2.6, ey + sg * 1.5 - 0.7, ex + 6.0, ey + sg * 1.5 + 0.7, 0.3), z0 - 0.01, z0 + 1.8))
    parts.append(ext_z(circle((ex - 3.8, ey), 1.0, 24), z0 - 0.01, z0 + 2.6))          # hinge pin boss
    parts.append(box([ex - 1.0, ey - 4.6, z0 - 0.01], [ex + 1.0, ey - 3.6, z0 + 1.4]))  # latch handle
    return union(parts)


def traveling_block():
    """A six-sheave traveling block lying on its cheek: cheek plates standing proud of the guard, the
    six V-grooved sheaves showing round the top, the sheave pin's cap with its bolts and grease
    fitting, a bolt row round the cheek, the clevis for the hook with its pin cap. Prints flat."""
    out = cs_union([circle((0.0, 0.0), 9.5, 96), CS.square((6.0, 11.0)).translate((-20.0, -5.5))]).hull()
    out = cs_union([out, CS.square((9.0, 7.0)).translate((-28.0, -3.5)), circle((-28.0, 0.0), 3.5, 48)])
    zb, zt = 1.4, 12.2
    parts = [ext_z(out, 0.0, zb), ext_z(out, zt, zt + 1.4)]
    mid = out.offset(-0.4, circular_segments=48) ^ CS.square((40.0, 30.0)).translate((-42.5, -15.0))      # the guard, open round the sheaves
    parts.append(ext_z(mid, zb - 0.01, zt + 0.01))
    for i in range(6):                                                                 # sheaves with their V grooves
        z = zb + 1.8 * i
        parts += [M.cylinder(0.3, 9.0, 9.0, 96).translate([0, 0, z]), M.cylinder(0.6, 9.0, 8.4, 96).translate([0, 0, z + 0.3]),
                  M.cylinder(0.6, 8.4, 9.0, 96).translate([0, 0, z + 0.9]), M.cylinder(0.3, 9.0, 9.0, 96).translate([0, 0, z + 1.5])]
    parts.append(ext_z(circle((0.0, 0.0), 8.0, 64), zb - 0.01, zt + 0.01))
    m = union(parts)
    m = m - box([-31.6, -2.0, zb], [-24.5, 2.0, zt])                                   # clevis slot for the hook's bail
    ztop = zt + 1.4
    adds = [M.cylinder(0.8, 3.5, 3.5, 64).translate([0, 0, ztop - 0.01])]              # sheave pin cap
    for k in range(8):
        t = 2 * math.pi * k / 8
        adds.append(bolt_z(2.8 * math.cos(t), 2.8 * math.sin(t), ztop + 0.79, 0.22, 0.25))
    adds.append(M.cylinder(0.7, 0.35, 0.35, 12).translate([0, 0, ztop + 0.78]))        # grease fitting
    adds.append(M.cylinder(0.6, 2.4, 2.4, 48).translate([-28.0, 0, ztop - 0.01]))     # clevis pin cap
    adds.append(M.cylinder(0.3, 1.0, 1.0, 6).translate([-28.0, 0, ztop + 0.58]))
    edge = out.offset(-0.75, circular_segments=48)
    pts = edge.to_polygons()[0]
    seg = np.cumsum([0.0] + [math.dist(pts[i], pts[i - 1]) for i in range(1, len(pts))])
    for d in np.arange(0.0, seg[-1], 2.4):                                             # bolt row round the cheek
        i = int(np.searchsorted(seg, d))
        i = min(max(i, 1), len(pts) - 1)
        f = (d - seg[i - 1]) / max(seg[i] - seg[i - 1], 1e-9)
        x, y = pts[i - 1][0] + f * (pts[i][0] - pts[i - 1][0]), pts[i - 1][1] + f * (pts[i][1] - pts[i - 1][1])
        if math.hypot(x, y) > 4.6 and math.hypot(x + 28.0, y) > 3.2:
            adds.append(bolt_z(x, y, ztop, 0.2, 0.2))
    adds.append(ext_z(rrect(-16.0, -2.4, -8.0, 2.4, 0.3), ztop - 0.01, ztop + 0.2))   # nameplate
    return union([m] + adds)


def drilling_hook():
    """A drilling hook lying on its back, opening up: the main hook with its safety latch, the two
    side hooks for the elevator links, the spring housing with its bands, and the bail ears with their
    pin. Prints on its keels."""
    def hook_cs(cx, r, ri, top, neck):
        outer = cs_union([circle((cx, r), r, 72), CS.square((neck - cx, top)).translate((cx, 0.0))]).hull()
        outer = cs_union([outer, keel(cx, r, r, 0.0)])
        inner = cs_union([circle((cx, r + 0.3), ri, 56), CS.square((2 * ri, 2 * r + 2.0)).translate((cx - ri, r + 0.3))])
        return outer - inner
    parts = [along_y(hook_cs(6.0, 5.5, 2.6, 9.0, 15.0), -2.6, 2.6)]
    for sg in (-1.0, 1.0):
        ya, yb = sorted((sg * 2.59, sg * 4.4))
        parts.append(along_y(hook_cs(8.0, 3.6, 1.6, 6.0, 15.0), ya, yb))
    parts.append(box([3.3, -1.8, 9.0], [8.7, 1.8, 10.0]))                              # safety latch
    parts.append(box([8.6, -1.8, 7.8], [10.2, 1.8, 10.4]))
    zc = 4.2
    parts.append(cyl_x(14.99, 26.0, 0.0, zc, 4.2, 72))                                 # spring housing
    parts.append(along_x(keel(0.0, zc, 4.2, 0.0), 15.0, 26.0))
    for x in (16.0, 24.0):
        parts.append(cyl_x(x, x + 0.7, 0.0, zc, 4.6, 72))
        parts.append(along_x(keel(0.0, zc, 4.6, 0.0), x, x + 0.7))
    for sg in (-1.0, 1.0):                                                             # bail ears
        ya, yb = sorted((sg * 1.6, sg * 3.0))
        ear = along_y(cs_union([CS.square((3.5, 6.0)).translate((25.99, 0.0)), circle((29.5, 3.5), 2.5, 48), keel(29.5, 3.5, 2.5, 0.0)]).hull(), ya, yb)
        yo = sg * 3.0
        ear = ear - cyl_y(min(yo, yo - sg * 0.4), max(yo, yo - sg * 0.4), 29.5, 3.5, 1.0, 24)
        parts.append(ear)
    parts.append(along_y(tear((29.5, 3.5), 1.0, 24), -1.61, 1.61))                     # bail pin
    m = union(parts)
    return m ^ box([-5.0, -6.0, 0.0], [40.0, 6.0, 20.0])


def td_blocking():
    """A timber under the block or hook: 2.4 mm square, with a rough end."""
    return box([0.0, -11.0, 0.0], [2.4, 11.0, 2.4]) - box([-0.1, -11.1, 1.9], [0.4, -10.4, 2.5])


def scene_topdrive():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, top_drive_skid(), "Black", (TD_SKID, "Sunflower Yellow"), 44.0, zd)
    for x in (92.0, 106.0, 120.0, 142.0, 160.0):
        F._put(s, "Cocoa Brown", td_blocking().translate([x - 1.2, 0.0, zd]))
    tb = traveling_block()
    b = tb.bounding_box()
    F._put(s, "Sunflower Yellow", tb.translate([108.0 - (b[0] + b[3]) / 2, 0.0, zd + 2.4]))
    hk = drilling_hook()
    b = hk.bounding_box()
    F._put(s, "Sunflower Yellow", hk.translate([152.0 - (b[0] + b[3]) / 2, 0.0, zd + 2.4]))
    return s


# ================================================================== 8. frac iron and manifold
FR_SKID = 2.4                # black skid below, the manifold orange above


def wing_nut_y(x, y, z, r, h, d):
    """A hammer union's wing nut on a pipe along y, looking +y (d = 1) or -y: the nut and three lugs,
    one straight down into whatever carries it and two up at 30 degrees."""
    y0, y1 = sorted((y, y + d * h))
    lugs = cs_union([CS.square((0.6, 0.5)).translate((r - 0.2, -0.25)).rotate(t).translate((x, z)) for t in (30.0, 150.0, 270.0)])
    return union([cyl_y(y0, y1, x, z, r, 32), along_y(lugs, y0 + 0.1, y1 - 0.1)])


@solid
def frac_manifold():
    """A frac missile manifold on its skid: two high-pressure headers on Warren-trussed stringers, their
    flanged joints bolted and bracketed, looped together at one end and teed up to a riser at the
    other; seven outlets down each side, every one with its plug valve and handle, hammer union and cap
    on a stand; the two low-pressure suction headers along the sides with butterfly valves, gear
    operators and handwheels. Black skid, orange iron."""
    z0 = FR_SKID
    L, W = 64.0, 23.0
    parts = [oil_skid(L, W, z0)]
    zp, yh, rp = z0 + 6.0, 2.2, 1.4
    for sg in (-1.0, 1.0):
        y = sg * yh
        web = along_x(CS.square((2.0, zp - z0 + 0.01)).translate((y - 1.0, z0 - 0.01)), 0.8, L - 0.8)
        cuts = [along_y(poly([(x, z0 + 0.9), (x + 1.6, z0 + 2.5), (x, z0 + 4.1), (x - 1.6, z0 + 2.5)]), y - 1.1, y + 1.1)
                for x in np.arange(5.0, L - 4.0, 4.0)]
        parts.append(web - union(cuts))
        parts.append(along_x(tear((y, zp), rp, 40), 0.8, L - 0.8))
        for x in (0.8, 16.0, 32.0, 48.0, L - 1.4):                                     # flanged joints and blind ends
            parts.append(cyl_x(x, x + 0.6, y, zp, 2.0, 48))
            parts.append(along_x(keel(y, zp, 2.0, z0 - 0.01), x, x + 0.6))
            for k in range(8):
                t = 2 * math.pi * k / 8 + math.pi / 8
                if math.sin(t) > -0.5:
                    for xf, d in ((x, -1), (x + 0.6, 1)):
                        parts.append(bolt_x(xf, y + 1.65 * math.cos(t), zp + 1.65 * math.sin(t), d, 0.16))
        for x in np.arange(8.0, L - 7.0, 8.0):                                         # outlets
            ya = sg * 3.6
            ped = box([x - 1.0, min(ya, sg * 7.2), z0 - 0.01], [x + 1.0, max(ya, sg * 7.2), zp - 1.0])
            parts.append(ped)
            parts.append(along_y(tear((x, zp), 0.8, 24), min(y, sg * 4.05), max(y, sg * 4.05)))   # branch
            parts.append(box([x - 1.0, min(sg * 4.0, sg * 5.8), zp - 1.01], [x + 1.0, max(sg * 4.0, sg * 5.8), zp + 1.0]))   # plug valve
            parts.append(box([x - 1.5, sg * 4.9 - 0.25, zp + 0.99], [x + 1.5, sg * 4.9 + 0.25, zp + 1.4]))                # its handle
            parts.append(bolt_z(x, sg * 4.9, zp + 1.4, 0.3, 0.3))
            parts.append(cyl_y(min(sg * 5.79, sg * 6.15), max(sg * 5.79, sg * 6.15), x, zp, 0.8, 32))
            parts.append(wing_nut_y(x, sg * 6.1, zp, 1.2, 0.9, sg))                    # hammer union
            parts.append(cyl_y(min(sg * 6.99, sg * 7.4), max(sg * 6.99, sg * 7.4), x, zp, 0.9, 32))   # cap
    parts.append(along_y(tear((L - 3.4, zp), 1.2, 32), -yh, yh))                       # the loop between the headers
    parts.append(along_y(tear((3.6, zp), 1.2, 32), -yh, yh))                           # the tee to the riser
    parts += [M.cylinder(3.0, 1.2, 1.2, 32).translate([3.6, 0.0, zp]),
              M.cylinder(0.6, 1.2, 1.8, 40).translate([3.6, 0.0, zp + 2.99]),
              M.cylinder(0.5, 1.8, 1.8, 40).translate([3.6, 0.0, zp + 3.58])]
    for k in range(6):
        t = 2 * math.pi * k / 6
        parts.append(bolt_z(3.6 + 1.45 * math.cos(t), 1.45 * math.sin(t), zp + 4.08, 0.16, 0.2))
    for sg in (-1.0, 1.0):                                                             # low pressure suction headers
        y, zl = sg * 9.3, z0 + 2.0
        parts.append(along_x(tear((y, zl), 1.5, 40), 1.5, L - 1.5))
        for x in (1.5, L - 2.1):
            parts.append(cyl_x(x, x + 0.6, y, zl, 2.1, 48))
        for x in (12.0, 32.0, 52.0):                                                   # butterfly valves
            parts.append(cyl_x(x - 0.45, x + 0.45, y, zl, 2.2, 48))
            parts.append(box([x - 0.45, y - 0.6, zl + 2.1], [x + 0.45, y + 0.6, zl + 2.6]))
            parts.append(M.batch_hull([box([x - 0.45, y - 0.6, zl + 2.59], [x + 0.45, y + 0.6, zl + 2.6]),
                                       box([x - 1.0, y - 1.0, zl + 3.14], [x + 1.0, y + 1.0, zl + 3.15])]))
            parts.append(box([x - 1.0, y - 1.0, zl + 3.14], [x + 1.0, y + 1.0, zl + 4.0]))   # gear operator
            wheel = M.cylinder(0.3, 1.0, 1.0, 32) - M.cylinder(0.4, 0.75, 0.75, 32).translate([0, 0, -0.05])
            spokes = union([box([-0.85, -0.12, 0.0], [0.85, 0.12, 0.3]), box([-0.12, -0.85, 0.0], [0.12, 0.85, 0.3])])
            parts.append(union([wheel, spokes]).translate([x, y, zl + 3.99]))            # handwheel, lying on the operator
            parts.append(M.cylinder(0.3, 0.3, 0.3, 6).translate([x, y, zl + 4.28]))
    return union(parts)


def iron_basket(L=34.0, W=13.0):
    """A basket of 10 ft frac iron: forty joints of 3 in high-pressure pipe in five rows of eight, the
    ends showing with their male subs, and the hammer union wing nuts on alternate joints at each end;
    corner posts with lifting eyes, side rails, fork pockets in the base. All orange; prints upright."""
    cw = W / 2 - 1.0
    rows = [1.9 + 1.2 * k for k in range(5)]
    cols = [(j - 3.5) * 1.3 for j in range(8)]
    ztop = rows[-1]
    base = box([0.0, -W / 2, 0.0], [L, W / 2, 1.2])
    for x0 in (5.0, L - 9.0):                                                          # fork pockets
        for sg in (-1.0, 1.0):
            ya, yb = sorted((sg * W / 2, sg * (W / 2 - 0.5)))
            base = base - box([x0, ya - 0.1 * (sg < 0), 0.25], [x0 + 4.0, yb + 0.1 * (sg > 0), 0.75])
    parts = [base, box([1.6, -cw, 1.19], [L - 1.6, cw, ztop])]
    grooves = []
    for zg in (2.5, 4.9):                                                              # rows showing on the sides, clear of the rails
        for sg in (-1.0, 1.0):
            grooves.append(along_x(poly([(sg * cw, zg - 0.3), (sg * (cw - 0.3), zg), (sg * cw, zg + 0.3), (sg * (cw + 0.1), zg)]), 1.5, L - 1.5))
    parts[1] = parts[1] - union(grooves)
    for y in cols:                                                                     # the top row
        parts.append(cyl_x(1.6, L - 1.6, y, ztop, 0.55, 24))
    for xe, d, par in ((1.6, -1.0, 0), (L - 1.6, 1.0, 1)):                             # the joints' ends
        for k, z in enumerate(rows):
            for j, y in enumerate(cols):
                parts.append(cyl_x(min(xe, xe + d * 0.45), max(xe, xe + d * 0.45), y, z, 0.5, 24))
                if (j + k) % 2 == par:
                    parts.append(boss_x(xe, y, z, 0.9, d * 0.6, 32))
                    lugs = _lug_cs((y, z), 0.9, (90.0, 210.0, 330.0))
                    xa, xb = sorted((xe, xe + d * 0.5))
                    parts.append(along_x(lugs, xa, xb))
    for x0 in (0.6, L - 2.2):                                                          # corner posts with lifting eyes
        for sg in (-1.0, 1.0):
            ya, yb = sorted((sg * (cw - 0.6), sg * W / 2))
            parts.append(box([x0, ya, 1.19], [x0 + 1.6, yb, 8.0]))
            yc = sg * (W / 2 - 0.8)
            eye = union([box([x0 + 0.35, yc - 0.8, 7.99], [x0 + 1.25, yc + 0.8, 8.6]), cyl_x(x0 + 0.35, x0 + 1.25, yc, 8.6, 0.8, 20)])
            parts.append(eye - cyl_x(x0 + 0.25, x0 + 0.55, yc, 8.6, 0.35, 12) - cyl_x(x0 + 1.05, x0 + 1.35, yc, 8.6, 0.35, 12))
    for zr in (3.8, 6.4):                                                              # side rails, 45 degree undersides
        for sg in (-1.0, 1.0):
            parts.append(along_x(poly([(sg * cw, zr - 1.0), (sg * W / 2, zr), (sg * W / 2, zr + 0.8), (sg * cw, zr + 0.8)]), 0.6, L - 0.6))
    for sg in (-1.0, 1.0):                                                             # mid posts
        ya, yb = sorted((sg * cw, sg * W / 2))
        parts.append(box([L / 2 - 0.7, ya, 1.19], [L / 2 + 0.7, yb, 7.0]))
    return union(parts)


def scene_frac():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, frac_manifold(), "Black", (FR_SKID, "Pumpkin Orange"), 40.0, zd)
    for y in (-7.5, 7.5):
        F._put(s, "Pumpkin Orange", iron_basket().translate([L - 50.0, y, zd]))
    return s


# ================================================================== 9. pig launcher and pipeline valves
PL_SKID = 2.4                # black skids below, launcher and valves blue above
PV_SKID = 1.6


def handwheel(x, y, z, r, rim=0.25, h=0.3):
    """A handwheel lying flat (axis up): rim, four spokes, hub nut."""
    wheel = M.cylinder(h, r, r, 40) - M.cylinder(h + 0.1, r - rim, r - rim, 40).translate([0, 0, -0.05])
    spokes = union([box([-(r - 0.1), -0.12, 0.0], [r - 0.1, 0.12, h]), box([-0.12, -(r - 0.1), 0.0], [0.12, r - 0.1, h])])
    return union([wheel, spokes, M.cylinder(h, 0.35, 0.35, 6).translate([0, 0, h - 0.01])]).translate([x, y, z])


def gear_operator(x, y, z, rs, half, h):
    """A bevel gear operator on a valve's stem: the stem housing (radius rs) from z, flaring at 45
    degrees into the gearbox (half-width ``half``, h tall), handwheel on top. Returns (solid, top z)."""
    zf = z + 0.6
    zb = zf + (half - rs)
    parts = [M.cylinder(zf - z + 0.01, rs, rs, 32).translate([x, y, z]),
             M.batch_hull([M.cylinder(0.01, rs, rs, 32).translate([x, y, zf]), box([x - half, y - half, zb], [x + half, y + half, zb + 0.01])]),
             box([x - half, y - half, zb], [x + half, y + half, zb + h])]
    zt = zb + h
    parts.append(handwheel(x, y, zt - 0.01, half + 0.2))
    return union(parts), zt


@solid
def pig_launcher():
    """A pipeline pig launcher on its skid: the oversize barrel on three saddles with its lifting lugs,
    the quick-opening closure (hub, door with its locking ring and bar, davit post), the concentric
    reducer to the neck, the pig signaler, the main flange and the launcher valve with its gear
    operator and handwheel, the kicker line bridging over from the neck with its valve, vent and
    gauge. Black skid, blue above."""
    z0 = PL_SKID
    L, W = 58.0, 18.0
    parts = [oil_skid(L, W, z0)]
    zc, R, Rn = z0 + 7.0, 4.4, 3.2
    parts.append(along_x(tear((0.0, zc), R, 96), 6.0, 32.01))                         # barrel
    for x in (10.0, 20.0, 29.0):                                                       # saddles
        sad = cs_union([keel(0.0, zc, R, z0 - 0.01)]) ^ CS.square((9.2, 20.0)).translate((-4.6, z0 - 0.01))
        parts.append(along_x(sad, x - 0.6, x + 0.6))
        parts.append(box([x - 1.4, -4.8, z0 - 0.01], [x + 1.4, 4.8, z0 + 0.5]))
    for x in (12.5, 26.5):                                                             # lifting lugs
        lug = union([box([x - 0.5, -1.2, zc + R - 0.5], [x + 0.5, 1.2, zc + R + 1.0]), cyl_x(x - 0.5, x + 0.5, 0.0, zc + R + 1.0, 1.2, 24)])
        parts.append(lug - cyl_x(x - 0.6, x - 0.25, 0.0, zc + R + 1.0, 0.5, 16) - cyl_x(x + 0.25, x + 0.6, 0.0, zc + R + 1.0, 0.5, 16))
    # ---- the closure
    parts.append(cyl_x(4.6, 6.01, 0.0, zc, R + 1.0, 96))                               # hub
    parts.append(cyl_x(3.4, 4.61, 0.0, zc, R + 0.6, 96))                               # door
    parts.append(along_x(keel(0.0, zc, R + 1.0, z0 - 0.01), 3.4, 6.0))
    ring = cs_union([circle((0.0, zc), 4.4, 72)]) - circle((0.0, zc), 3.4, 72)
    parts.append(along_x(ring, 3.0, 3.41))                                             # locking ring
    for k in range(8):
        t = 2 * math.pi * k / 8
        parts.append(bolt_x(3.0, 3.9 * math.cos(t), zc + 3.9 * math.sin(t), -1, 0.25))
    parts.append(box([2.95, -3.0, zc - 0.3], [3.4, 3.0, zc + 0.3]))                    # locking bar
    parts.append(boss_x(3.4, 0.0, zc + 1.6, 0.6, -0.5, 24))                            # pressure warning lock
    parts.append(M.cylinder(zc + 2.6 - z0, 0.7, 0.7, 24).translate([4.6, 6.0, z0 - 0.01]))   # davit post and hinge
    parts.append(box([4.0, R + 0.4, zc - 0.8], [5.2, 6.0, zc + 0.8]))
    # ---- reducer, neck, launcher valve
    parts.append(M.batch_hull([along_x(tear((0.0, zc), R, 96), 31.99, 32.0), along_x(tear((0.0, zc), Rn, 72), 35.0, 35.01)]))
    parts.append(along_x(tear((0.0, zc), Rn, 72), 35.0, 46.01))
    parts.append(along_x(keel(0.0, zc, Rn, z0 - 0.01) ^ CS.square((7.0, 20.0)).translate((-3.5, z0 - 0.01)), 39.4, 40.6))
    parts.append(box([38.6, -3.8, z0 - 0.01], [41.4, 3.8, z0 + 0.5]))
    parts.append(M.cylinder(1.2, 0.8, 0.8, 24).translate([37.0, 0.0, zc + Rn - 0.2]))  # pig signaler
    parts.append(box([36.4, -0.6, zc + Rn + 0.99], [37.6, 0.6, zc + Rn + 1.8]))
    for x0 in (46.0, 53.0):                                                            # flanges
        parts.append(cyl_x(x0, x0 + 0.8, 0.0, zc, R, 72))
        parts.append(along_x(keel(0.0, zc, R, z0 - 0.01), x0, x0 + 0.8))
        for k in range(12):
            t = 2 * math.pi * k / 12 + math.pi / 12
            if math.sin(t) > -0.5:
                for xf, d in ((x0, -1), (x0 + 0.8, 1)):
                    parts.append(bolt_x(xf, 3.75 * math.cos(t), zc + 3.75 * math.sin(t), d, 0.2))
    parts.append(M.cylinder(zc + 3.6 - z0, 3.6, 3.6, 72).translate([49.9, 0.0, z0 - 0.01]))   # valve body on its foot
    parts.append(M.cylinder(0.6, 3.9, 3.9, 72).translate([49.9, 0.0, zc - 0.3]))      # body joint
    for k in range(12):
        t = 2 * math.pi * k / 12
        parts.append(bolt_z(49.9 + 3.65 * math.cos(t), 3.65 * math.sin(t), zc + 0.3, 0.18, 0.2))
    op, ztop = gear_operator(49.9, 0.0, zc + 3.59, 1.3, 2.2, 2.0)
    parts.append(op)
    parts.append(along_x(tear((0.0, zc), Rn, 72), 53.79, 57.5))                        # outlet pup
    parts.append(cyl_x(57.49, 57.9, 0.0, zc, Rn + 0.2, 72))
    parts.append(along_x(keel(0.0, zc, Rn + 0.2, z0 - 0.01), 55.5, 57.9))
    # ---- kicker line, vent, gauge
    zk = zc + R + 3.0
    parts.append(M.cylinder(zk - zc, 0.9, 0.9, 24).translate([27.0, 0.0, zc]))
    parts.append(M.cylinder(zk - zc, 0.9, 0.9, 24).translate([43.0, 0.0, zc]))
    parts.append(along_x(tear((0.0, zk), 0.9, 24), 27.0, 43.0))
    parts.append(box([34.0, -1.2, zk - 1.27], [36.4, 1.2, zk + 1.0]))                  # kicker valve
    parts.append(handwheel(35.2, 0.0, zk + 0.99, 1.3))
    parts.append(M.cylinder(2.6, 0.5, 0.5, 20).translate([8.5, 0.0, zc + R - 0.2]))   # vent with its valve
    parts.append(box([7.8, -0.7, zc + R + 0.8], [9.2, 0.7, zc + R + 1.8]))
    parts.append(handwheel(8.5, 0.0, zc + R + 1.79, 0.8, 0.2, 0.25))
    parts.append(M.cylinder(1.0, 0.35, 0.35, 16).translate([16.0, 0.0, zc + R - 0.2]))   # gauge
    parts.append(along_x(tear((0.0, zc + R + 1.6), 0.9, 32), 15.7, 16.3))
    return union(parts)


@solid
def ball_valve():
    """A 24 in trunnion ball valve for the pipeline on its own skid: the body on its foot with its
    bolted joint, the pups with their weld bevels and end caps on pipe saddles, the stem extension
    and gear operator with its handwheel, drain and vent fittings. Black skid, blue above."""
    z0 = PV_SKID
    parts = [oil_skid(20.0, 11.0, z0)]
    xc, zc, Rn = 10.0, z0 + 4.8, 2.9
    parts.append(M.cylinder(zc + 3.0 - z0, 3.4, 3.4, 72).translate([xc, 0.0, z0 - 0.01]))
    parts.append(M.cylinder(1.4, 3.4, 2.0, 72).translate([xc, 0.0, zc + 2.99]))       # dished top
    parts.append(M.cylinder(0.6, 3.7, 3.7, 72).translate([xc, 0.0, zc - 0.3]))
    for k in range(14):
        t = 2 * math.pi * k / 14
        parts.append(bolt_z(xc + 3.45 * math.cos(t), 3.45 * math.sin(t), zc + 0.3, 0.17, 0.2))
    parts.append(along_x(tear((0.0, zc), Rn, 72), 0.3, 19.7))                          # pups
    for x0, x1 in ((0.0, 0.31), (19.69, 20.0)):
        parts.append(cyl_x(x0, x1, 0.0, zc, Rn + 0.15, 72))                            # end caps
    for x in (2.2, 17.8):                                                              # pipe saddles
        sad = keel(0.0, zc, Rn + 0.15, z0 - 0.01) ^ CS.square((6.4, 20.0)).translate((-3.2, z0 - 0.01))
        parts.append(along_x(sad, x - 1.0, x + 1.0))
    parts.append(along_x(keel(0.0, zc, Rn + 0.15, z0 - 0.01) ^ CS.square((6.4, 20.0)).translate((-3.2, z0 - 0.01)), 0.0, 0.31))
    parts.append(along_x(keel(0.0, zc, Rn + 0.15, z0 - 0.01) ^ CS.square((6.4, 20.0)).translate((-3.2, z0 - 0.01)), 19.69, 20.0))
    op, _ = gear_operator(xc, 0.0, zc + 4.38, 1.1, 2.0, 1.8)
    parts.append(op)
    parts.append(boss_y(xc, -3.39, z0 + 1.6, 0.6, -0.4, 20))                            # drain
    parts.append(boss_y(xc, 3.39, zc + 2.2, 0.6, 0.4, 20))                              # vent
    return union(parts)


def scene_piglauncher():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, pig_launcher(), "Black", (PL_SKID, "Marine Blue"), 38.0, zd)
    _place(s, ball_valve(), "Black", (PV_SKID, "Marine Blue"), 92.0, zd)
    _place(s, ball_valve(), "Black", (PV_SKID, "Marine Blue"), 120.0, zd)
    return s


# ================================================================== 10. production separator skid
SP_SKID = 2.4                # black skids below, the separator tan above
MR_SKID = 1.6


def control_valve(x, y, z, rb=0.9, ra=2.0):
    """A diaphragm control valve standing on a line at height z (its body's centre): globe body, yoke
    of two posts, the actuator's diaphragm case flaring out at 45 degrees and its domed top."""
    zb = z + rb
    parts = [M.cylinder(2 * rb, rb, rb, 24).translate([x, y, z - rb]),
             M.cylinder(0.4, rb + 0.3, rb + 0.3, 24).translate([x, y, zb - 0.01])]
    zy = zb + 0.39
    for dx in (-0.55, 0.55):
        parts.append(box([x + dx - 0.25, y - 0.25, zy - 0.01], [x + dx + 0.25, y + 0.25, zy + 1.6]))
    zc = zy + 1.59
    parts += [M.cylinder(ra - 0.6, 0.6, ra, 40).translate([x, y, zc]),
              M.cylinder(0.3, ra + 0.15, ra + 0.15, 40).translate([x, y, zc + ra - 0.61]),
              M.cylinder(0.8, ra, 0.8, 40).translate([x, y, zc + ra - 0.32])]
    return union(parts)


def _head(x0, d, zc, R, a, n=14):
    """A 2:1 ellipsoidal head on a horizontal vessel (axis along x) from x0 outward (d = +1 or -1), as
    hulls of teardrop slabs, so its underside keeps the shell's 45 degree ridge."""
    xs = [a * (1 - math.cos(math.pi / 2 * i / n)) for i in range(n + 1)]
    xs[-1] = a * 0.985
    slabs = [along_x(tear((0.0, zc), max(R * math.sqrt(max(1 - (t / a) ** 2, 0.0)), 0.3), 72), -0.005, 0.005).translate([x0 + d * t, 0, 0]) for t in xs]
    return union([M.batch_hull([slabs[i], slabs[i + 1]]) for i in range(n)])


@solid
def separator():
    """A three-phase production separator on its skid: the shell on two saddles with wear plates,
    ellipsoidal heads, nameplate; on top the inlet nozzle with its piping over the end and down to the
    inlet valve, the manway with its bolted cover and handles, the relief valve, and the gas outlet
    with its back-pressure control valve and line down the far end; down the side two sight glasses
    and a level controller cage; the oil and water outlets down to their dump valves on the skid and
    their lines along the side; a ladder up the back; the instrument panel. Black skid, tan above."""
    z0 = SP_SKID
    L, W = 62.0, 22.0
    parts = [oil_skid(L, W, z0)]
    R, a, x0, x1 = 6.1, 3.05, 10.0, 50.0
    zc = z0 + 9.0
    zt = zc + R
    parts.append(along_x(tear((0.0, zc), R, 112), x0, x1))
    parts.append(_head(x0 + 0.005, -1, zc, R, a))
    parts.append(_head(x1 - 0.005, 1, zc, R, a))
    for x in (12.0, 48.0):                                                             # saddles and wear plates
        parts.append(cyl_x(x - 1.3, x + 1.3, 0.0, zc, R + 0.25, 112))
        sad = keel(0.0, zc, R + 0.25, z0 - 0.01) ^ CS.square((11.6, 30.0)).translate((-5.8, z0 - 0.01))
        parts.append(along_x(sad, x - 0.7, x + 0.7))
        parts.append(box([x - 1.6, -6.0, z0 - 0.01], [x + 1.6, 6.0, z0 + 0.5]))
        for yb in (-4.8, 4.8):
            parts.append(bolt_z(x, yb, z0 + 0.5, 0.25, 0.25))
    parts.append(box([31.0, -R - 0.2, zc + 0.3], [36.0, -R + 0.6, zc + 2.3]))          # nameplate
    # ---- inlet: nozzle, piping over the end and down to the inlet valve
    def nozzle(x, r, h):
        zn = zt + h
        out = [M.cylinder(zn - zt + 0.3, r, r, 32).translate([x, 0.0, zt - 0.3]),
               M.cylinder(0.6, r, r + 0.6, 32).translate([x, 0.0, zn - 0.01]),
               M.cylinder(0.5, r + 0.6, r + 0.6, 32).translate([x, 0.0, zn + 0.58])]
        for k in range(8):
            t = 2 * math.pi * k / 8
            out.append(bolt_z(x + (r + 0.35) * math.cos(t), (r + 0.35) * math.sin(t), zn + 1.07, 0.16, 0.2))
        return union(out), zn + 1.08
    noz, zn = nozzle(14.5, 1.5, 1.6)
    parts.append(noz)
    zl = zn + 1.3
    parts.append(M.cylinder(zl - zn + 0.01, 1.2, 1.2, 32).translate([14.5, 0.0, zn - 0.01]))
    parts.append(along_x(tear((0.0, zl), 1.2, 32), 3.0, 14.5))
    parts.append(M.cylinder(zl - z0 + 0.01, 1.2, 1.2, 32).translate([3.0, 0.0, z0 - 0.01]))
    parts.append(box([1.8, -1.6, z0 + 3.0], [4.2, 1.6, z0 + 5.2]))                     # inlet ball valve
    lever = box([-0.25, -0.25, 0.0], [0.25, 0.25, 3.0]).rotate([0, -45.0, 0]).translate([3.0, 1.6, z0 + 5.0])
    parts.append(lever)
    # ---- manway, relief valve
    noz, zm = nozzle(22.0, 2.4, 1.0)
    parts.append(noz)
    parts.append(M.cylinder(0.5, 3.0, 3.0, 40).translate([22.0, 0.0, zm - 0.01]))
    for dy in (-1.6, 1.6):
        hdl = union([box([20.4, dy - 0.25, zm + 0.48], [20.9, dy + 0.25, zm + 1.4]), box([23.1, dy - 0.25, zm + 0.48], [23.6, dy + 0.25, zm + 1.4]),
                     box([20.4, dy - 0.25, zm + 1.2], [23.6, dy + 0.25, zm + 1.6])])
        parts.append(hdl)
    noz, zr = nozzle(31.0, 1.0, 1.0)
    parts.append(noz)
    parts += [M.cylinder(2.0, 1.1, 1.1, 32).translate([31.0, 0.0, zr - 0.01]),       # PSV body
              M.cylinder(2.6, 0.8, 0.8, 32).translate([31.0, 0.0, zr + 1.98]),
              M.cylinder(0.6, 0.45, 0.45, 6).translate([31.0, 0.0, zr + 4.57])]
    parts.append(along_x(tear((0.0, zr + 1.0), 0.6, 20), 31.0, 34.0))                 # its discharge
    parts.append(M.cylinder(zr + 1.0 - zt + 0.3, 0.6, 0.6, 20).translate([34.0, 0.0, zt - 0.3]))
    # ---- gas outlet and back-pressure valve
    noz, zg = nozzle(45.5, 1.3, 1.2)
    parts.append(noz)
    zl = zg + 1.2
    parts.append(M.cylinder(zl - zg + 0.01, 1.0, 1.0, 32).translate([45.5, 0.0, zg - 0.01]))
    parts.append(along_x(tear((0.0, zl), 1.0, 32), 45.5, 58.5))
    parts.append(M.cylinder(zl - z0 + 0.01, 1.0, 1.0, 32).translate([58.5, 0.0, z0 - 0.01]))
    parts.append(control_valve(52.0, 0.0, zl, 1.0, 2.0))
    # ---- sight glasses and level controller down the front
    for x in (19.0, 28.0):
        for dz in (-2.5, 2.5):
            parts.append(along_y(tear((x, zc + dz), 0.5, 16), -R - 2.6, -R + 1.5))
        parts.append(M.cylinder(5.0, 0.55, 0.55, 20).translate([x, -R - 2.0, zc - 2.5]))
        parts.append(box([x - 0.35, -R - 2.65, zc - 1.8], [x + 0.35, -R - 2.5, zc + 1.8]))   # the glass's guard
    for dz in (-2.0, 2.0):                                                             # level controller cage
        parts.append(along_y(tear((40.0, zc + dz), 0.55, 16), -R - 2.2, -R + 1.5))
    parts.append(M.cylinder(0.86, 0.1, 0.95, 32).translate([40.0, -R - 2.2, zc - 2.1]))
    parts.append(M.cylinder(4.9, 0.95, 0.95, 32).translate([40.0, -R - 2.2, zc - 1.25]))
    ctl = M.batch_hull([box([39.4, -R - 3.15, zc - 0.4], [40.6, -R - 3.1, zc - 0.39]), box([39.0, -R - 4.6, zc + 0.6], [41.0, -R - 3.1, zc + 2.4])])
    parts.append(ctl)
    # ---- oil and water outlets, dump valves, lines along the side
    for x, ylin in ((24.0, -8.2), (36.0, -9.8)):
        parts.append(M.cylinder(zc - R + 0.6 - z0, 1.0, 1.0, 32).translate([x, 0.0, z0 - 0.01]))
        parts.append(along_y(tear((x, z0 + 1.0), 1.0, 24), ylin, 0.0))
    for x, xv, ylin in ((24.0, 31.0, -8.2), (36.0, 45.0, -9.8)):
        parts.append(along_x(tear((ylin, z0 + 1.0), 0.9, 24), x, 61.0))
        parts.append(control_valve(xv, ylin, z0 + 1.0, 0.9, 1.6))                     # dump valve
    # ---- ladder up the back
    yl = R + 1.3
    for xr in (41.2, 43.4):
        parts.append(box([xr - 0.4, yl - 0.3, z0 - 0.01], [xr + 0.4, yl + 0.3, zt + 1.5]))
    for zr in np.arange(z0 + 1.2, zt + 1.0, 1.1):
        parts.append(box([41.0, yl - 0.2, zr], [43.6, yl + 0.2, zr + 0.35]))
    for zs in (zc + 2.5, zt - 0.5):
        ys = math.sqrt(max(R * R - (zs - zc) ** 2, 0.0)) - 0.2
        for xr in (41.2, 43.4):
            parts.append(box([xr - 0.3, ys, zs - 0.3], [xr + 0.3, yl, zs + 0.3]))
    # ---- instrument panel
    parts.append(box([53.5, 6.0, z0 - 0.01], [60.5, 8.0, z0 + 8.0]))
    parts.append(box([54.2, 7.99, z0 + 0.8], [59.8, 8.25, z0 + 7.2]))
    parts.append(box([59.0, 8.24, z0 + 3.5], [59.4, 8.5, z0 + 4.5]))
    return union(parts)


@solid
def meter_run():
    """A gas meter run on its skid: the meter tube with its flanges, the straightening vane section,
    the orifice fitting with its operating shafts and handwheels, the chart recorder on its manifold
    on top of the fitting. Black skid, tan above."""
    z0 = MR_SKID
    parts = [oil_skid(30.0, 9.0, z0)]
    zc, r = z0 + 3.4, 1.3
    parts.append(along_x(tear((0.0, zc), r, 40), 0.4, 29.6))
    for x in (0.4, 8.0, 21.5, 28.9):                                                   # flanges
        parts.append(cyl_x(x, x + 0.7, 0.0, zc, 2.1, 48))
        parts.append(along_x(keel(0.0, zc, 2.1, z0 - 0.01), x, x + 0.7))
        for k in range(8):
            t = 2 * math.pi * k / 8 + math.pi / 8
            if math.sin(t) > -0.5:
                parts.append(bolt_x(x + 0.7, 1.75 * math.cos(t), zc + 1.75 * math.sin(t), 1, 0.15))
    parts.append(box([13.0, -2.2, z0 - 0.01], [17.0, 2.2, zc + 2.6]))                  # orifice fitting
    parts.append(box([13.4, -1.6, zc + 2.59], [16.6, 1.6, zc + 4.2]))
    for x in (13.0, 17.0):
        for k in range(4):
            parts.append(bolt_x(x, -1.5 + k, zc + 1.8, -1 if x < 15 else 1, 0.17))
    for x, zs in ((14.2, zc + 1.0), (15.8, zc + 3.2)):                                 # operating shafts and wheels
        parts.append(along_y(tear((x, zs), 0.3, 12), -3.2, -2.19))
        wheel = cs_union([circle((x, zs), 0.9, 24)]) - circle((x, zs), 0.6, 24)
        wheel = cs_union([wheel, CS.square((1.6, 0.25)).translate((x - 0.8, zs - 0.125)), CS.square((0.25, 1.6)).translate((x - 0.125, zs - 0.8))])
        parts.append(along_y(wheel, -3.5, -3.19))
    for x, zs in ((14.2, zc + 1.0), (15.8, zc + 3.2)):
        parts.append(box([x - 0.25, -3.5, z0 - 0.01], [x + 0.25, -3.19, zs - 0.6]))     # wheel supports
    zf = zc + 4.2                                                                      # chart recorder on its manifold
    parts.append(box([14.4, -0.6, zf - 0.01], [15.6, 0.6, zf + 0.8]))
    parts.append(M.batch_hull([box([14.4, -0.6, zf + 0.79], [15.6, 0.6, zf + 0.8]), box([13.4, -1.2, zf + 1.79], [16.6, 1.2, zf + 1.8])]))
    parts.append(box([13.4, -1.2, zf + 1.79], [16.6, 1.2, zf + 4.6]))
    parts.append(boss_y(15.0, -1.2, zf + 3.2, 1.1, -0.3, 40))                          # chart door
    parts.append(box([14.85, -1.55, zf + 3.0], [15.15, -1.49, zf + 4.1]))              # pen arm
    return union(parts)


def scene_separator():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    _place(s, separator(), "Black", (SP_SKID, "Desert Tan"), 42.0, zd)
    _place(s, meter_run(), "Black", (MR_SKID, "Desert Tan"), 108.0, zd)
    return s


SCENES = {"mudpump": scene_mudpump, "drawworks": scene_drawworks, "topdrive": scene_topdrive, "frac": scene_frac,
          "piglauncher": scene_piglauncher, "separator": scene_separator}
