"""Fine-detail series: railroad shop and locomotive parts. What the railroad's own back shops ship and receive:
traction motor combos (motor on its wheelset), three-axle locomotive trucks, diesel fuel tanks, wide-cab shells,
one-piece steam cylinder saddle castings, pilot snowplows and turbochargers, each blocked on its own timbers. For
the 0.2 mm nozzle at 0.10 mm layers on the H2C.

Parts loads only (the owner: no whole vehicles as flatcar loads). Every piece stands on its own planked base and
cribbing, wood below one colour change. Generic designs: no builder's names.

Not repeated from the rest of the catalogue: the freight car wheelset, truck side frame and bolster, steam
driver, locomotive boiler, locomotive diesel engine and generator loads."""
import math

import numpy as np
from manifold3d import Manifold as M

from .kit import (B, Bc, C, CX, CY, D, EPS, U, bar, bolt_faces_x, bolt_faces_y, bolts_ring, cs, ext_x, ext_y, ext_z,
                  hcyl_x, hcyl_y, louvres_y, ring_z)
from .base import _p, car, entry, piece as solid, put
from .maritime import plank_base


def mt(v):
    """Metres full size to HO millimetres."""
    return v * 1000.0 / 87.1


def _x(ebay, car_, era, colors, ship=5.5, pack=1.25):
    return dict(ebay=ebay, car=car_, era=era, colors=colors, ship=ship, pack=pack)


DIESEL = "Transition / Modern (1950s-present)"
STEAM = "Steam (1900s-1950s)"
WOOD = "Cocoa Brown"
CRIB = 4.4               # the top of the cribbing timbers: the colour change on the wheeled pieces


def lift_eye(x, y, z, rz=0.0):
    """A lifting eye standing on a top face."""
    e = D(ext_y([(-0.7, 0), (0.7, 0), (0.45, 1.1), (-0.45, 1.1)], -0.25, 0.25), CY(-1, 1, 0, 0.6, 0.28, 12))
    return e.rotate([0, 0, rz]).translate([x, y, z - EPS])


def timber_x(x0, x1, y, z0, z1, w=3.0, check=True):
    """A shipping timber along x, its end grain checked."""
    m = B(x0, y - w / 2, z0, x1, y + w / 2, z1)
    if check:
        m = D(m, [B(x - 0.08, y - w / 2 - 1, z1 - 0.12, x + 0.08, y + w / 2 + 1, z1 + 1) for x in (x0 + 0.6, x1 - 0.6)])
    return m


def timber_y(y0, y1, x, z0, z1, w=3.0):
    return timber_x(y0, y1, x, z0, z1, w).rotate([0, 0, 90]).mirror([1, 0, 0]) if False else B(x - w / 2, y0, z0, x + w / 2, y1, z1)


# ------------------------------------------------------------------ wheels and motors
WR = mt(1.016) / 2       # 40 in wheel
G2 = mt(1.346) / 2       # half the back-to-back gauge
WW = 1.6                 # wheel width


def wheel_y(x, z, side=1):
    """A locomotive wheel on an axle along y, on the +y side (side -1 mirrors): tread, flange inside, the dished
    plate, hub, the roller bearing adapter and end cap with its three cap screws outside."""
    y0, y1 = G2, G2 + WW
    ms = [CY(y0, y1, x, z, WR, 64), CY(y0, y0 + 0.45, x, z, WR + 0.45, 64)]
    w = D(U(ms), D(CY(y1 - 0.3, y1 + 1, x, z, WR - 0.7, 48), CY(y1 - 1, y1 + 2, x, z, 2.0, 32)))
    w = U(w, CY(y1 - 0.4, y1 + 0.35, x, z, 1.9, 32), CY(y1 + 0.35 - EPS, y1 + 1.4, x, z, 1.45, 32),
          CY(y1 + 1.4 - EPS, y1 + 1.6, x, z, 1.15, 24))
    for a in (90, 210, 330):
        r = math.radians(a)
        w = U(w, CY(y1 + 1.6 - EPS, y1 + 1.8, x + 0.6 * math.cos(r), z + 0.6 * math.sin(r), 0.25, 6))
    return w if side > 0 else w.mirror([0, 1, 0])


def wheelset_y(x, z):
    return U(wheel_y(x, z, 1), wheel_y(x, z, -1), CY(-G2 - EPS, G2 + EPS, x, z, 0.8, 24))


def poly_cyl_y(y0, y1, x, z, r, n=12):
    """A cast motor frame along y: an n-sided prism with a flat on top."""
    pts = [(x + r * math.cos(a), z + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False) + math.pi / n]
    return ext_y(pts, y0, y1)


def traction_motor(xa, z, side=1, y0=-G2 + 0.9, y1=G2 - 2.7, rm=4.5, block=None):
    """A nose-suspended DC traction motor on the axle at xa: the cast frame on the ``side`` (+1: +x) of the axle,
    end bells, the two axle bearing caps hugging the axle, the gear case round the bull gear and pinion on the +y
    end, the nose lug with its rubber pad, two commutator covers with handles, the blower duct flange, the three
    cable leads and their cleat, a lifting eye. ``block``: the top of the timber its frame rests on."""
    xm = xa + side * 6.2
    zm = z + 0.3
    ms = [poly_cyl_y(y0, y1, xm, zm, rm)]
    if block is not None:
        ms.append(ext_y([(xm - rm * 0.55, zm - rm * 0.8), (xm + rm * 0.55, zm - rm * 0.8), (xm + rm * 0.35, block - EPS),
                         (xm - rm * 0.35, block - EPS)], y0 + 0.8, y1 - 0.8))
    for y in (y0, y1):
        ms.append(CY(y - 0.4, y + 0.4, xm, zm, rm - 0.35, 36))
    top = zm + rm * math.cos(math.pi / 12)
    for y in (y0 + 0.4, y1 - 2.6):                                           # axle cap bearings
        ms.append(B(min(xa, xm) + (0.0 if side > 0 else -0.6), y, z - 1.7, max(xa, xm) + (0.6 if side < 0 else 0.0), y + 2.2, z + 1.7))
        ms.append(CY(y - EPS, y + 2.2, xa, z, 1.75, 24))
    gy0, gy1 = y1 + 0.2, G2 - 0.25                                           # gear case
    gc = M.batch_hull([CY(gy0, gy1, xa, z, 4.0, 40), CY(gy0, gy1, xm, zm, 2.4, 32)])
    ms.append(gc)
    if block is not None:
        ms.append(ext_y([(xa - 2.0, z - 3.0), (xa + 2.0, z - 3.0), (xa + 1.2, block - EPS), (xa - 1.2, block - EPS)], gy0, gy1))
    ms.append(CY(gy0 - 0.3, gy0 + 0.1, xa, z, 4.2, 40) if False else M())
    ms.append(B(xa + side * 1.5 - 0.5, gy0, z + 3.2, xa + side * 1.5 + 0.5, gy1, z + 4.6))        # fill cap
    xn = xm + side * rm                                                      # nose lug
    ms.append(B(min(xn - side * 0.5, xn + side * 1.6), -2.2, zm - 1.2, max(xn - side * 0.5, xn + side * 1.6), 2.2, zm + 1.6))
    ms.append(B(min(xn + side * 1.5, xn + side * 2.2), -1.8, zm - 1.0, max(xn + side * 1.5, xn + side * 2.2), 1.8, zm + 1.4))
    for yc in (y0 + 3.2, y0 + 7.4):                                          # commutator covers
        ms.append(B(xm - 2.2, yc - 1.8, top - 0.2, xm + 2.2, yc + 1.8, top + 0.3))
        ms.append(bar((xm - 0.8, yc, top + 0.55), (xm + 0.8, yc, top + 0.55), 0.4))
        for dx in (-0.8, 0.8):
            ms.append(B(xm + dx - 0.2, yc - 0.2, top + 0.3 - EPS, xm + dx + 0.2, yc + 0.2, top + 0.75))
    ms.append(D(Bc(xm + side * 1.2, y1 - 1.8, top - 0.2, 3.4, 2.6, 1.5), Bc(xm + side * 1.2, y1 - 1.8, top + 0.6, 2.4, 1.6, 2.0)))
    for i in range(3):                                                       # leads into a cleat
        yy = y0 + 1.6 + i * 0.9
        ms.append(bar((xm + side * 2.4, yy, top - 0.3), (xm + side * 3.9, yy, top + 0.6), 0.5))
    ms.append(B(min(xm + side * 3.4, xm + side * 4.6), y0 + 1.0, zm, max(xm + side * 3.4, xm + side * 4.6), y0 + 3.6, top + 1.0))
    ms.append(lift_eye(xm - side * 1.6, y0 + 5.2, top, 0.0))
    return U(ms)


# ================================================================== 1. traction motor combos
@solid
def tm_combo():
    """A traction motor combo as it leaves the motor shop: the motor hung on its wheelset, the wheels in notches
    in a cross timber, the motor's frame on its own block, both on a planked skid."""
    zb = 1.2
    zc = CRIB - 1.2 + WR
    ms = [plank_base(-8.5, -12.6, 14.0, 12.6, zb, 2.2, "x")]
    ms.append(timber_y(-12.6, 12.6, 0.0, zb - EPS, CRIB, 4.4))
    ms.append(B(3.0, -7.0, zb - EPS, 10.6, 3.5, CRIB))
    ms.append(wheelset_y(0.0, zc))
    ms.append(traction_motor(0.0, zc, 1, block=CRIB))
    return U(ms)


def scene_tmcombos():
    s, zd, L = car(40.0)
    for i, x in enumerate(np.linspace(13.0, L - 13.0, 6)):
        put(s, tm_combo(), WOOD, (CRIB, "Titan Gray"), x, 0, zd, rz=0 if i % 2 else 180)
    return s


# ================================================================== 2. three-axle locomotive trucks
TK_AX = (-mt(2.07), 0.0, mt(2.07))


@solid
def loco_truck():
    """A three-axle locomotive truck on cribbing: three wheelsets and their nose-suspended traction motors, the
    cast side frames with pedestal legs, tie bars and journal boxes, the coil spring nests, the transoms and the
    bolster with its centre bowl and side bearings, the brake cylinders and shoes. Wheels sit in notches in the
    three cross timbers, the motors on their own blocks."""
    zb = 1.2
    zc = CRIB - 1.2 + WR
    YF0, YF1 = 10.0, 12.4
    ms = [plank_base(-35.0, -14.2, 35.0, 14.2, zb, 2.3, "y")]
    for xa, sd in zip(TK_AX, (1, 1, -1)):
        ms.append(timber_y(-14.2, 14.2, xa, zb - EPS, CRIB, 4.4))
        ms.append(B(xa + sd * 3.2 - 3.6, -7.0, zb - EPS, xa + sd * 3.2 + 3.6, 3.5, CRIB))
        ms.append(wheelset_y(xa, zc))
        ms.append(traction_motor(xa, zc, sd, block=CRIB, rm=4.3))
    ztop0, ztop1 = zc + 3.4, zc + 6.6
    for s_ in (1, -1):
        sf = []
        prof = [(-31.0, ztop0 + 0.8), (-29.0, ztop0), (29.0, ztop0), (31.0, ztop0 + 0.8), (31.0, ztop1 - 0.6), (30.0, ztop1),
                (-30.0, ztop1), (-31.0, ztop1 - 0.6)]
        sf.append(ext_y(prof, YF0, YF1))
        for xa in TK_AX:
            for dx in (-3.6, 3.6):                                           # pedestal legs
                sf.append(B(xa + dx - 0.8, YF0, CRIB - EPS, xa + dx + 0.8, YF1, ztop0 + EPS))
            sf.append(B(xa - 4.4, YF0 - 0.2, CRIB - EPS, xa + 4.4, YF1 + 0.2, CRIB + 0.9))           # tie bar
            sf.append(B(xa - 2.6, G2 + WW - 0.6, zc - 2.4, xa + 2.6, YF1 + 0.5, zc + 2.3))            # journal box
            sf.append(bolt_faces_y(xa, YF1 + 0.5, zc, 1.6, 6, 1, 0.26, 0.2))
            for dx in (-1.5, 1.5):                                           # spring nests
                spr = C(xa + dx, (YF0 + YF1) / 2, zc + 2.3 - EPS, ztop0 + EPS, 0.95, 20)
                spr = D(spr, [ring_z(xa + dx, (YF0 + YF1) / 2, z, z + 0.18, 1.2, 0.75, 20) for z in np.arange(zc + 2.6, ztop0 - 0.2, 0.42)])
                sf.append(spr)
        for x in np.arange(-28.0, 29.0, 4.0):                                # cast ribs on the outer face
            if min(abs(x - xa) for xa in TK_AX) > 4.6:
                sf.append(B(x - 0.25, YF1 - EPS, ztop0 + 0.3, x + 0.25, YF1 + 0.25, ztop1 - 0.3))
        for x in (-mt(1.03), mt(1.03)):                                      # brake cylinders
            sf.append(hcyl_y(YF1 - EPS, YF1 + 1.5, x, ztop0 + 1.6, 1.0, None, 24))
            sf.append(CY(YF1 + 1.5 - EPS, YF1 + 1.9, x, ztop0 + 1.6, 0.7, 24))
        for xa in TK_AX:                                                     # brake shoes on the treads
            for sx in (-1, 1):
                sf.append(B(xa + sx * (WR - 0.2), G2 + 0.1, zc - 1.6, xa + sx * (WR + 0.6), G2 + WW, zc + 1.8))
                sf.append(bar((xa + sx * (WR + 0.4), (G2 + YF0) / 2, zc + 1.6), (xa + sx * (WR + 0.4), (G2 + YF0) / 2, ztop0 + 0.4), 0.5))
        sf.append(B(-4.0, YF1 - EPS, ztop0 + 0.8, 4.0, YF1 + 0.18, ztop0 + 2.4))                    # cast number pad
        m = U(sf)
        ms.append(m if s_ > 0 else m.mirror([0, 1, 0]))
    for x in (-mt(1.03) - 1.4, mt(1.03) - 1.4, -4.2):                         # transoms and the bolster
        w = 2.8 if x != -4.2 else 8.4
        ms.append(B(x, -YF0 - EPS, ztop0 + (0.0 if w < 5 else 1.0), x + w, YF0 + EPS, ztop1))
    ms.append(ring_z(0.0, 0.0, ztop1 - EPS, ztop1 + 0.7, 3.4, 2.5, 48))
    ms.append(C(0.0, 0.0, ztop1 - EPS, ztop1 + 0.2, 2.5, 40))
    for y in (-7.0, 7.0):
        ms.append(Bc(0.0, y, ztop1 - EPS, 2.2, 1.8, 0.9))
    for x in (-mt(1.03) - 1.4, mt(1.03) + 1.4):                              # sand pipe brackets, lifting lugs
        for y in (-8.0, 8.0):
            ms.append(lift_eye(x, y, ztop1, 0.0))
    return U(ms)


def scene_loctrucks():
    s, zd, L = car(40.0)
    for x in (L * 0.26, L * 0.74):
        put(s, loco_truck(), WOOD, (CRIB, "Black"), x, 0, zd)
    return s


# ================================================================== 3. diesel locomotive fuel tanks
@solid
def fuel_tank(L=56.0, W=30.0, H=14.0):
    """A new fabricated locomotive fuel tank in red oxide primer, upside up on four cross timbers: the hull with
    its chamfered bottom edges and the ends stepped up for the trucks, the welded baffle straps, mounting flanges
    along the top with their bolt holes, the fill necks with caps and the sight gauges on both sides, the
    emergency fuel cutoffs, vents, the supply and return fittings and sump plug, the lifting lugs."""
    zb, zt = 1.2, 2.6
    ms = [plank_base(-L / 2 - 1.2, -W / 2 - 0.6, L / 2 + 1.2, W / 2 + 0.6, zb, 2.2, "x")]
    for x in np.linspace(-L / 2 + 5, L / 2 - 5, 4):
        ms.append(B(x - 1.6, -W / 2 - 0.6, zb - EPS, x + 1.6, W / 2 + 0.6, zt))
    z0 = zt - EPS
    sec = [(-W / 2 + 2.2, z0), (W / 2 - 2.2, z0), (W / 2, z0 + 2.2), (W / 2, z0 + H), (-W / 2, z0 + H), (-W / 2, z0 + 2.2)]
    side = [(-L / 2 + 6.0, z0), (L / 2 - 6.0, z0), (L / 2 - 2.0, z0 + 4.0), (L / 2, z0 + 4.0), (L / 2, z0 + H),
            (-L / 2, z0 + H), (-L / 2, z0 + 4.0), (-L / 2 + 2.0, z0 + 4.0)]
    tank = ext_x(sec, -L / 2, L / 2) ^ ext_y(side, -W / 2 - 1, W / 2 + 1)
    ms.append(tank)
    zt2 = z0 + H
    cuts = []
    for sy in (-1, 1):
        ys = sy * W / 2
        for x in np.linspace(-L / 2 + 8.5, L / 2 - 8.5, 5):                  # baffle straps
            ms.append(B(x - 0.3, ys - (EPS if sy > 0 else 0.25), z0 + 2.6, x + 0.3, ys + (0.25 if sy > 0 else EPS), zt2 - 1.6))
        ms.append(ext_x([(ys - sy * 0.4, zt2 - 1.6), (ys + sy * 1.0, zt2 - 0.2), (ys + sy * 1.0, zt2), (ys - sy * 0.4, zt2)],
                        -L / 2 + 0.5, L / 2 - 0.5))                          # mounting flange, 45 degree underside
        for x in np.arange(-L / 2 + 2.5, L / 2 - 2.0, 4.6):
            cuts.append(CY(-1, 1, x, 0, 0.3, 10).rotate([0, 0, 0]).translate([0, ys + sy * 0.55, 0]) if False else
                        C(x, ys + sy * 0.55, zt2 - 0.5, zt2 + 1, 0.28, 10))
        xf = -L / 2 + 13.0                                                   # fill neck and cap
        ms.append(ext_x([(ys - sy * EPS, zt2 - 5.4), (ys + sy * 1.6, zt2 - 3.8), (ys + sy * 1.6, zt2 - 1.8),
                         (ys - sy * EPS, zt2 - 1.8)], xf - 1.4, xf + 1.4))
        ms.append(ext_x([(ys + sy * 1.6 - sy * EPS, zt2 - 3.8), (ys + sy * 2.2, zt2 - 3.2), (ys + sy * 2.2, zt2 - 1.6),
                         (ys + sy * 1.6 - sy * EPS, zt2 - 1.6)], xf - 1.7, xf + 1.7))         # the cap
        for xg in (xf + 4.5, L / 2 - 14.0):                                  # sight gauges
            ms.append(CY(min(ys, ys + sy * 0.35), max(ys, ys + sy * 0.35), xg, zt2 - 4.2, 1.3, 32))
            cuts.append(CY(min(ys + sy * 0.2, ys + sy * 1), max(ys + sy * 0.2, ys + sy * 1), xg, zt2 - 4.2, 0.9, 24))
            ms.append(B(xg - 0.15, min(ys, ys + sy * 0.3), zt2 - 4.9, xg + 0.15, max(ys, ys + sy * 0.3), zt2 - 3.5))
        xc = L / 2 - 6.0                                                     # emergency fuel cutoff, its red button
        ms.append(B(xc - 1.0, min(ys, ys + sy * 0.5), zt2 - 6.0, xc + 1.0, max(ys, ys + sy * 0.5), zt2 - 4.0))
        ms.append(CY(min(ys + sy * 0.5 - sy * EPS, ys + sy * 0.9), max(ys + sy * 0.5 - sy * EPS, ys + sy * 0.9), xc, zt2 - 5.0, 0.5, 16))
        ms.append(B(-L / 2 + 22.0, min(ys, ys + sy * 0.2), z0 + 3.0, -L / 2 + 32.0, max(ys, ys + sy * 0.2), z0 + 5.0))  # data plate band
    # top: supply and return fittings, vents, sump, lifting lugs, weld seam
    for x, y, r in ((-6.0, -4.0, 0.9), (-3.0, -4.0, 0.7), (8.0, 6.0, 0.8), (14.0, -8.0, 1.1)):
        ms.append(C(x, y, zt2 - EPS, zt2 + 0.8, r, 20))
        ms.append(C(x, y, zt2 + 0.8 - EPS, zt2 + 1.1, r + 0.35, 20))
    for x in (-L / 2 + 3.0, L / 2 - 3.0):
        for y in (-W / 2 + 3.0, W / 2 - 3.0):
            ms.append(lift_eye(x, y, zt2, 90.0))
    ms.append(B(-L / 2 + 2.0, -0.2, zt2 - EPS, L / 2 - 2.0, 0.2, zt2 + 0.2))
    for x in (-L / 2 + 1.0, L / 2 - 1.0):                                    # end plate seams
        ms.append(B(x - 0.2, -W / 2 + 1.0, zt2 - EPS, x + 0.2, W / 2 - 1.0, zt2 + 0.2))
    return D(U(ms), cuts)


def scene_loctanks():
    s, zd, L = car(40.0)
    for x in (L * 0.27, L * 0.73):
        put(s, fuel_tank(), WOOD, (2.6, "Maroon Red"), x, 0, zd)
    return s


# ================================================================== 4. wide-cab shells
CAB_L, CAB_W = 26.5, 35.2
NOSE_L = 19.5


def _frame_y(x0, x1, z0, z1, y, out, t=0.25, w=0.45):
    """A raised frame round an opening in a wall at y."""
    o = B(x0 - w, y - out * EPS, z0 - w, x1 + w, y + out * t, z1 + w)
    return D(o, B(x0, y - 2, z0, x1, y + 2, z1))


@solid
def cab_shell():
    """A wide safety cab shell, nose and cab in one, on its shipping skid: the floor and walkway plate, the nose
    with its front door, sand fill hatches, headlights and number boards, the cab with the two raked windshields and
    their centre post, the sliding side windows with frames and visors, the rear door and windows, the roof with
    rain gutters, horn, radio antenna and GPS dome, lifting eyes, grab irons; inside, the control stand and seats."""
    zb = 1.4
    zf = 4.4                                                     # floor top
    L = CAB_L + NOSE_L
    hw = CAB_W / 2
    zr = zf + 33.0                                               # roof edge
    zn = zf + 18.6                                               # nose top at the cab
    ms = [plank_base(-1.6, -hw - 1.2, L + 1.6, hw + 1.2, zb, 2.4, "y")]
    ms.append(B(0.0, -hw, zb - EPS, L, hw, zf))                  # floor and underframe
    ms.append(B(-0.2, -hw - 0.3, zf - 0.6, L + 0.2, hw + 0.3, zf))
    cuts = []
    # the cab box with its raked front, crowned roof, hollowed out
    front = [(0.0, zf), (CAB_L, zf), (CAB_L, zn), (CAB_L - 2.2, zr - 0.4), (CAB_L - 3.0, zr), (0.0, zr)]
    cab = ext_y(front, -hw, hw)
    roof = M.batch_hull([ext_y([(0.0, zr - EPS), (CAB_L - 3.0, zr - EPS), (CAB_L - 3.4, zr + 0.6), (0.0, zr + 0.6)], -hw, hw),
                         ext_y([(0.0, zr + 0.6), (CAB_L - 3.8, zr + 0.6), (CAB_L - 4.4, zr + 1.6), (0.0, zr + 1.6)], -hw + 2.4, hw - 2.4)])
    ms += [cab, roof]
    inner = [(0.8, zf - EPS), (CAB_L - 0.8, zf - EPS), (CAB_L - 0.8, zn - 0.6), (CAB_L - 2.9, zr - 1.2), (0.8, zr - 1.2)]
    cuts.append(ext_y(inner, -hw + 0.8, hw - 0.8))
    # nose: sloping top, chamfered front corners
    nose = ext_z([(CAB_L - EPS, -hw), (L - 3.0, -hw), (L, -hw + 3.0), (L, hw - 3.0), (L - 3.0, hw), (CAB_L - EPS, hw)], zf - EPS, 18.6)
    nose = D(nose, ext_y([(CAB_L - 1, zn), (L + 1, zn - 1.2), (L + 1, zn + 5), (CAB_L - 1, zn + 5)], -hw - 1, hw + 1))
    ms.append(nose)
    zfn = lambda x: zn - (x - CAB_L) * 1.2 / NOSE_L
    # windshields in the raked front: two openings and the centre post
    for sy in (-1, 1):
        y0, y1 = sorted((sy * 1.2, sy * (hw - 2.6)))
        ws = ext_y([(CAB_L - 3, zn + 1.6), (CAB_L + 3, zn + 1.6), (CAB_L + 3, zr - 2.4), (CAB_L - 6, zr - 2.4)], y0, y1)
        cuts.append(ws)
    # side windows (sliding sash with its frame and the visor above), on both sides
    for sy in (-1, 1):
        ys = sy * hw
        for (x0, x1) in ((3.2, 11.2), (13.0, 21.4)):
            cuts.append(B(x0, ys - 2, zf + 18.6, x1, ys + 2, zf + 27.4))
            ms.append(_frame_y(x0, x1, zf + 18.6, zf + 27.4, ys, sy))
            ms.append(ext_x([(ys - sy * EPS, zf + 28.0), (ys + sy * 1.2, zf + 29.2), (ys + sy * 1.2, zf + 29.5), (ys - sy * EPS, zf + 29.5)],
                            x0 - 0.4, x1 + 0.4))                         # visor, 45 degree underside
        ms.append(B(12.0, ys - sy * 0.3, zf + 18.0, 12.4, ys + sy * 0.3, zf + 28.0) if False else M())
        for z in (zf + 6.0, zf + 11.0):                                  # grab irons
            for p in ((1.2, ys + sy * 0.0), (2.8, ys)):
                ms.append(B(p[0] - 0.25, min(ys, ys + sy * 0.7), z - 0.25, p[0] + 0.25, max(ys, ys + sy * 0.7), z + 0.25))
            ms.append(B(1.0, min(ys + sy * 0.45, ys + sy * 0.9), z - 0.25, 3.0, max(ys + sy * 0.45, ys + sy * 0.9), z + 0.25))
        ms.append(B(CAB_L + 2.0, ys - sy * EPS if sy < 0 else ys - 0.2, zf + 2.0, L - 4.0,
                    ys + 0.2 if sy > 0 else ys + EPS, zf + 2.4))             # nose side seam strip
    # rear wall: door (recessed) and two windows
    cuts.append(B(-1, -3.2, zf + 0.4, 0.35, 3.2, zf + 25.0))
    ms.append(B(-0.25, -3.6, zf + 0.0, EPS, 3.6, zf + 25.4) - B(-1, -3.2, zf + 0.4, 1, 3.2, zf + 25.0))
    ms.append(B(-0.6, 1.8, zf + 12.0, 0.2, 2.6, zf + 13.6))                      # door handle
    for sy in (-1, 1):
        y0, y1 = sorted((sy * 5.0, sy * 12.0))
        cuts.append(B(-1, y0, zf + 19.0, 1.2, y1, zf + 27.0))
    # nose front: door with window and handle, number boards, headlights, sand fill hatches, anticlimber
    ms.append(B(L - EPS, -3.4, zf + 0.6, L + 0.25, 3.4, zf + 16.0) - B(L - 1, -2.9, zf + 1.0, L + 1, 2.9, zf + 15.6))
    cuts.append(B(L - 0.35, -2.9, zf + 9.4, L + 1, 2.9, zf + 14.4))
    cuts.append(B(L - 0.15, -2.9, zf + 1.0, L + 1, 2.9, zf + 9.4))
    ms.append(B(L + 0.1, 1.6, zf + 7.8, L + 0.6, 2.4, zf + 8.4))
    ms.append(ext_x([(-hw + 3.4, zf - 0.6), (hw - 3.4, zf - 0.6), (hw - 3.4, zf + 0.9), (-hw + 3.4, zf + 0.9)], L - EPS, L + 0.8))
    for sy in (-1, 1):
        ms.append(Bc(L - 4.0, sy * 7.5, zfn(L - 4.0) - 0.3, 3.0, 4.2, 1.2))                     # headlight housing
        for dy in (-1.0, 1.0):
            ms.append(C(L - 2.6, sy * 7.5 + dy, zfn(L - 2.6) + 0.5, zfn(L - 2.6) + 1.2, 0.75, 20) if False else M())
        ms.append(C(CAB_L + 6.0, sy * 11.0, zfn(CAB_L + 6.0) - 0.4, zfn(CAB_L + 6.0) + 0.5, 1.8, 32))  # sand fill hatch
        ms.append(Bc(CAB_L - 3.0, sy * 9.0, zr + 1.6 - EPS, 6.0, 4.0, 1.0) if False else M())
    for sy in (-1, 1):                                                       # number boards over the windshields
        ms.append(B(CAB_L - 3.2, min(sy * 4.0, sy * 12.0), zr - 1.6, CAB_L - 2.2, max(sy * 4.0, sy * 12.0), zr + 0.4))
    # roof: rain gutters, horn on its bracket, antenna base, GPS dome, lifting eyes
    for sy in (-1, 1):
        ms.append(B(0.0, sy * hw - (0.6 if sy > 0 else -0.6) - (EPS * sy), zr - 0.4, CAB_L - 3.2, sy * hw + sy * 0.3, zr + 0.6) if False
                  else B(0.0, min(sy * (hw - 0.6), sy * (hw + 0.35)), zr - 0.5, CAB_L - 3.2, max(sy * (hw - 0.6), sy * (hw + 0.35)), zr + 0.6))
    zt = zr + 1.6
    ms.append(Bc(6.0, -6.0, zt - EPS, 5.0, 1.8, 0.9))
    for i, dx in enumerate((-1.6, 0.0, 1.6)):
        ms.append(C(6.0 + dx, -6.0, zt + 0.9 - EPS, zt + 2.2 + i * 0.4, 0.55, 16, 0.75))
    ms.append(C(10.0, 6.0, zt - EPS, zt + 0.5, 1.6, 24))
    ms.append(C(10.0, 6.0, zt + 0.5 - EPS, zt + 3.6, 0.3, 10))
    ms.append(C(15.0, 3.0, zt - EPS, zt + 0.9, 1.3, 24, 0.9))
    for x in (2.0, CAB_L - 6.0):
        for y in (-hw + 4.0, hw - 4.0):
            ms.append(lift_eye(x, y, zt, 0.0))
    # inside, seen through the windows: control stand, engineer's and conductor's seats, a console
    ms.append(B(CAB_L - 7.5, -hw + 1.0, zf - EPS, CAB_L - 1.0, -hw + 11.0, zf + 11.0))
    ms.append(B(CAB_L - 7.5, hw - 11.0, zf - EPS, CAB_L - 1.0, hw - 1.0, zf + 9.0))
    for sy in (-1, 1):
        ms.append(Bc(CAB_L - 12.0, sy * 9.0, zf - EPS, 4.0, 4.0, 6.0))
        ms.append(Bc(CAB_L - 14.2, sy * 9.0, zf + 6.0 - EPS, 0.8, 4.0, 6.0))
    return D(U(ms), cuts)


def scene_cabshells():
    s, zd, L = car(40.0)
    for x in (L * 0.26, L * 0.74):
        put(s, cab_shell(), WOOD, (1.4, "Red"), x, 0, zd)
    return s


# ================================================================== 5. steam cylinder saddle castings
@solid
def cylinder_saddle():
    """A one-piece cast steel cylinder and saddle for a big steam locomotive, as it leaves the foundry, on timber
    cribbing: both cylinders with their front heads and bolt rings, the rear heads with the guide yoke pads and
    piston rod glands, the piston valve chests over them with their heads and stem glands, the steam passage webs,
    the saddle's curved seat for the smokebox with its bolt rows and the exhaust stand flange, the bar frame slots
    underneath, the steam pipe flanges, lubricator bosses, the foundry's pattern number."""
    zb = 1.2
    ms = [plank_base(-21.6, -9.6, 21.6, 9.6, zb, 2.2, "x")]
    for x in (-14.5, -6.5, 0.0, 6.5, 14.5):                                  # cribbing
        ms.append(timber_y(-9.6, 9.6, x, zb - EPS, CRIB, 3.2))
    zc, rc, xc = CRIB + 4.9, 4.6, 14.5
    Ly = 7.8
    for sx in (-1, 1):
        x = sx * xc
        ms.append(hcyl_y(-Ly, Ly, x, zc, rc, CRIB - EPS, 64))
        for y, o in ((-Ly, -1), (Ly, 1)):                                    # heads with bolt rings
            ms.append(hcyl_y(min(y, y + o * 0.7), max(y, y + o * 0.7), x, zc, rc + 0.5, CRIB - EPS, 64))
            ms.append(bolt_faces_y(x, y + o * 0.7, zc, rc + 0.05, 14, o, 0.26, 0.2))
        ms.append(CY(-Ly - 0.7 - 1.0, -Ly - 0.7 + EPS, x, zc, rc - 0.8, 48))  # front head cover
        ms.append(CY(-Ly - 1.7 - 0.5, -Ly - 1.7 + EPS, x, zc, 1.6, 24))
        ms.append(B(x - 3.6, Ly + 0.7 - EPS, zc - 2.0, x + 3.6, Ly + 1.4, zc + 2.0))            # guide yoke pad
        ms.append(CY(Ly + 1.4 - EPS, Ly + 2.6, x, zc, 0.9, 20))                  # piston rod gland
        zv, rv, xv = zc + 7.4, 2.8, sx * 12.6
        ms.append(hcyl_y(-Ly - 0.4, Ly + 0.4, xv, zv, rv, None, 48))
        for y, o in ((-Ly - 0.4, -1), (Ly + 0.4, 1)):
            ms.append(CY(min(y, y + o * 0.6), max(y, y + o * 0.6), xv, zv, rv + 0.4, 40))
            ms.append(bolt_faces_y(xv, y + o * 0.6, zv, rv + 0.05, 8, o, 0.24, 0.2))
        ms.append(CY(Ly + 1.0 - EPS, Ly + 2.0, xv, zv, 0.7, 16))
        ms.append(ext_y([(sx * 8.4, zc - 1.0), (sx * 17.0, zc + 1.0), (sx * 15.2, zv), (sx * 8.4, zv)], -Ly + 0.6, Ly - 0.6))   # passage web
        ms.append(C(sx * 14.0, 0.0, zv + rv * 0.8, zv + rv + 0.7, 1.7, 32))       # steam pipe flange
        ms.append(bolts_ring(sx * 14.0, 0.0, zv + rv + 0.7, 1.35, 6, 0.24, 0.2))
        for y in (-4.0, 4.0):                                                # lubricator bosses
            ms.append(C(x + sx * 1.4, y, zc + rc - 0.6, zc + rc + 0.6, 0.6, 16))
    # the saddle: a block between the cylinders, its top cut to the smokebox seat
    Rs, zs = 11.6, 30.4
    sad = B(-8.6, -Ly + 0.4, CRIB - EPS, 8.6, Ly - 0.4, zs - math.sqrt(Rs ** 2 - 8.6 ** 2) + 0.6)
    sad = D(sad, CY(-Ly - 1, Ly + 1, 0.0, zs, Rs, 96))
    ms.append(sad)
    for sx in (-1, 1):                                                       # seat bolt rows
        for y in np.linspace(-Ly + 1.4, Ly - 1.4, 6):
            a = math.asin(7.6 / Rs)
            ms.append(B(sx * 7.6 - 0.3, y - 0.3, zs - Rs * math.cos(a) - 0.2, sx * 7.6 + 0.3, y + 0.3, zs - Rs * math.cos(a) + 0.35))
    ms.append(C(0.0, 0.0, zs - Rs - 0.3, zs - Rs + 1.0, 2.6, 40))              # exhaust stand flange
    ms.append(bolts_ring(0.0, 0.0, zs - Rs + 1.0, 2.0, 8, 0.24, 0.2))
    cuts = [C(0.0, 0.0, zs - Rs + 0.4, zs - Rs + 2.0, 1.4, 32)]
    for sx in (-1, 1):                                                       # frame slots under the saddle
        cuts.append(B(sx * 5.6 - 1.0, -Ly - 1, CRIB - 1, sx * 5.6 + 1.0, Ly + 1, CRIB + 2.4))
    ms.append(B(-3.0, -Ly + 0.4 - 0.2, CRIB + 3.6, 3.0, -Ly + 0.4 + EPS, CRIB + 5.4))       # pattern number pad
    for i in range(4):
        ms.append(B(-2.4 + i * 1.3, -Ly + 0.2 - 0.2, CRIB + 4.0, -1.9 + i * 1.3, -Ly + 0.2, CRIB + 5.0))
    m = D(U(ms), cuts)
    return m


def scene_cylsaddle():
    s, zd, L = car(40.0)
    for x in np.linspace(23.0, L - 23.0, 3):
        put(s, cylinder_saddle(), WOOD, (CRIB, "Iron Gray Metallic"), x, 0, zd)
    return s


# ================================================================== 6. pilot snowplows
def _plow(x0, zb, W=34.4, H=12.6, D_=9.0, lean=2.6):
    """One pilot plow with its point to +x, its mounting plate at x0, standing on zb: the solid V blade raked
    back, the bolted wear edge along the bottom, the cast nose cap, the gussets and mounting plate behind."""
    hw = W / 2
    bot = [(x0, -hw), (x0 + 1.6, -hw), (x0 + D_, 0.0), (x0 + 1.6, hw), (x0, hw)]
    top = [(x0, -hw + 1.0), (x0 + 1.0, -hw + 1.0), (x0 + D_ - lean, 0.0), (x0 + 1.0, hw - 1.0), (x0, hw - 1.0)]
    blade = M.batch_hull([ext_z(bot, zb, 0.02), ext_z(top, zb + H - 0.02, 0.02)])
    ms = [blade]
    # wear edge: a strip proud of the blade's foot, with its bolt heads
    for sy in (-1, 1):
        p0, p1 = np.array([x0 + 1.6, sy * hw]), np.array([x0 + D_, 0.0])
        d = p1 - p0
        n = np.array([d[1], -d[0]]) * (1 if sy > 0 else -1)
        n = n / np.linalg.norm(n) * (1 if n[0] > 0 else -1)
        q = [p0 - n * 0.05, p1 - n * 0.05, p1 + n * 0.35, p0 + n * 0.35]
        ms.append(ext_z([tuple(v) for v in q], zb, 1.8))
        for t in np.linspace(0.08, 0.92, 7):
            c = p0 + d * t + n * 0.35
            ms.append(B(c[0] - 0.25, c[1] - 0.25, zb + 0.6, c[0] + 0.25, c[1] + 0.25, zb + 1.2) if False else
                      Bc(c[0] + n[0] * 0.1, c[1] + n[1] * 0.1, zb + 0.6, 0.5, 0.5, 0.6))
    ms.append(M.batch_hull([C(x0 + D_ - 1.0, 0.0, zb, zb + 0.02, 1.4, 24), C(x0 + D_ - lean - 0.6, 0.0, zb + H - 0.02, zb + H, 1.2, 24)]))
    ms.append(B(x0 - 1.4, -hw + 2.0, zb, x0 + EPS, hw - 2.0, zb + H - 1.0))   # mounting plate
    for y in np.linspace(-hw + 3.5, hw - 3.5, 6):
        for z in (zb + 3.0, zb + H - 4.0):
            ms.append(CX(x0 - 1.6, x0 - 1.4 + EPS, y, z, 0.35, 8))
    return U(ms)


@solid
def plow_pair():
    """Two pilot plows nested one behind the other on a planked skid, painted safety yellow."""
    zb = 1.2
    ms = [plank_base(-2.4, -18.4, 16.6, 18.4, zb, 2.2, "x")]
    ms.append(_plow(0.0, zb - EPS))
    ms.append(_plow(6.0, zb - EPS))
    for y in (-14.0, 0.0, 14.0):
        ms.append(B(-2.4, y - 0.4, zb - EPS, 16.6, y + 0.4, zb + 0.3) if False else M())
    return U(ms)


def scene_pilotplows():
    s, zd, L = car(40.0)
    for i, x in enumerate(np.linspace(16.0, L - 16.0, 4)):
        put(s, plow_pair(), WOOD, (1.2, "Sunflower Yellow"), x, 0, zd, rz=0 if i < 2 else 180)
    return s


# ================================================================== 7. turbochargers
def _volute(r0, r1, thick, y0, outlet, n=48):
    """A snail housing in the x-z plane from y0, thick along +y: radius growing from r0 to r1 round the axis at
    the origin, the tangential outlet ``outlet`` = (length, half width) leaving at the top."""
    pts = []
    for i in range(n + 1):
        a = math.pi / 2 + 2 * math.pi * i / n
        r = r0 + (r1 - r0) * i / n
        pts.append((r * math.cos(a), r * math.sin(a)))
    L_, hw = outlet
    pts = pts + [(-L_, r1), (-L_, r1 - 2 * hw)]
    poly = cs(pts)
    return M.extrude(poly, thick).transform(np.array([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]], float))


def turbocharger(xc, yc, zb):
    """A diesel locomotive turbocharger bolted to its shipping frame, axis across: the compressor volute with its
    discharge flange and the bellmouth inlet, the bearing housing with oil inlet and drain, the turbine scroll
    with the bolted exhaust inlet flange on top and the outlet ring, the support pedestal."""
    za = zb + 7.6
    ms = []
    comp = _volute(4.2, 5.6, 4.4, -7.6, (3.4, 1.6))
    turb = _volute(4.0, 5.2, 4.6, 1.2, (3.0, 1.8)).mirror([1, 0, 0])
    ms += [comp, turb]
    ms.append(CY(-7.6 - 1.4, -7.6 + EPS, 0.0, 0.0, 3.0, 40))                 # bellmouth inlet
    ms.append(CY(-7.6 - 1.8, -7.6 - 1.4 + EPS, 0.0, 0.0, 3.6, 40))
    ms.append(CY(-3.2 - EPS, 1.2 + EPS, 0.0, 0.0, 2.8, 32))                  # bearing housing
    ms.append(C(0.0, -1.0, 2.6, 3.8, 0.6, 12))
    ms.append(CY(5.8 - EPS, 6.8, 0.0, 0.0, 3.1, 40))                         # turbine outlet ring
    ms.append(bolt_faces_y(0.0, 6.8, 0.0, 2.6, 10, 1, 0.24, 0.2))
    ms.append(B(-3.4 - 1.0, -7.6 - EPS, 5.6 - 3.2 - 0.6, -3.4 + EPS, -3.2 + EPS, 5.6 + 0.6))  # compressor flange
    ms.append(B(3.0 - EPS, 1.2 - 0.4, 5.2 - 3.6 - 0.6, 3.0 + 1.0, 5.8 + 0.4, 5.2 + 0.6))    # turbine inlet flange
    m = U(ms).translate([xc, yc, za])
    m = U(m, ext_y([(xc - 4.2, za - 3.6), (xc + 4.2, za - 3.6), (xc + 3.0, zb - EPS), (xc - 3.0, zb - EPS)], yc - 9.2, yc + 6.6))
    return m


@solid
def turbo_pair():
    """Two turbochargers on their shipping frames on a planked skid."""
    zb = 1.2
    ms = [plank_base(-8.6, -17.0, 8.6, 17.0, zb, 2.2, "y")]
    for y in (-8.2, 8.6):
        ms.append(B(-6.0, y - 7.4, zb - EPS, 6.0, y + 6.4, zb + 0.8))
        ms.append(turbocharger(0.0, y, zb + 0.8 - EPS))
    return U(ms)


def scene_turbos():
    s, zd, L = car(40.0)
    for i, x in enumerate(np.linspace(18.0, L - 18.0, 4)):
        put(s, turbo_pair(), WOOD, (1.2, "Silver"), x, 0, zd)
    return s


# ================================================================== entries
_T = ["railroad shop", "locomotive parts", "back shop", "mow"]
ENTRIES = [
    entry("tmcombos", "L", "Traction Motor Combos Load", 1,
          "Six diesel locomotive traction motor combos for a 40 ft flatcar, back from the motor shop: each a "
          "nose-suspended traction motor hung on its wheelset. The motor's cast frame with end bells, axle bearing "
          "caps, gear case over the bull gear and pinion with its fill cap, nose lug and rubber pad, two commutator "
          "covers with handles, blower duct flange, the three cable leads into their cleat and a lifting eye; 40 in "
          "wheels with flanges, dished plates and roller bearing end caps. The wheels sit in a notched cross timber, "
          "the motor on its own block, both on a planked skid. Wood below, dark gray above.",
          [_p("TM-combo", tm_combo, WOOD, 6, (CRIB, "Titan Gray"))],
          "21.99", "HO Scale Traction Motor Combos 6 pc | Locomotive Shop Flatcar Load | Printed | 1:87",
          ["traction motor", "wheelset", "diesel locomotive", "motor combo", "loco parts"] + _T[:4],
          _x("HO Scale Traction Motor Combos 6 pc Locomotive Shop Flatcar Load 1:87", "a 40 ft flatcar", DIESEL,
             "Dark Gray, Wood"), scene=scene_tmcombos),
    entry("loctrucks", "L", "Locomotive Truck Pair Load", 1,
          "Two three-axle diesel locomotive trucks for a 40 ft flatcar, going to or from the back shop. Each truck: "
          "three wheelsets with their nose-suspended traction motors, cast side frames with pedestal legs, tie bars "
          "and bolted journal boxes, the coil spring nests, transoms, the bolster with its centre bowl and side "
          "bearings, brake cylinders, brake shoes on the treads, lifting lugs. The wheels sit in notches in three "
          "cross timbers, the motors on their own blocks, on a planked skid. Wood below, black above.",
          [_p("Locomotive-truck", loco_truck, WOOD, 2, (CRIB, "Black"))],
          "24.99", "HO Scale Three Axle Diesel Locomotive Trucks Pair | Shop Flatcar Load | Printed | 1:87",
          ["locomotive truck", "loco trucks", "diesel locomotive", "six axle", "traction motor"] + _T[:4],
          _x("HO Scale Three Axle Diesel Locomotive Trucks Pair Shop Flatcar Load 1:87", "a 40 ft flatcar", DIESEL,
             "Black, Wood"), scene=scene_loctrucks),
    entry("loctanks", "L", "Locomotive Fuel Tank Pair Load", 1,
          "Two new fabricated diesel locomotive fuel tanks for a 40 ft flatcar, in red oxide primer from the "
          "fabricator to the shop: chamfered bottom edges and the ends stepped up for the trucks, welded baffle "
          "straps, mounting flanges along the top with their bolt holes, fill necks with caps and sight gauges on "
          "both sides, emergency fuel cutoffs, vents, supply and return fittings, lifting lugs. Each on four cross "
          "timbers on a planked skid. Wood below, red oxide above.",
          [_p("Fuel-tank", fuel_tank, WOOD, 2, (2.6, "Maroon Red"))],
          "19.99", "HO Scale Diesel Locomotive Fuel Tanks Pair | Red Primer Shop Flatcar Load | Printed | 1:87",
          ["fuel tank", "locomotive tank", "diesel locomotive", "red primer", "loco parts"] + _T[:4],
          _x("HO Scale Diesel Locomotive Fuel Tanks Pair Red Primer Shop Flatcar Load 1:87", "a 40 ft flatcar", DIESEL,
             "Red Oxide, Wood"), scene=scene_loctanks),
    entry("cabshells", "L", "Locomotive Cab Shell Pair Load", 1,
          "Two wide safety cab shells for a 40 ft flatcar, nose and cab in one, headed for a rebuild: raked twin "
          "windshields and centre post, number boards, sliding side windows with raised frames and visors, rear door "
          "and windows, nose door with window, headlight housings, sand fill hatches, anticlimber, roof with rain "
          "gutters, three-chime horn, radio antenna and GPS dome, lifting eyes, grab irons. You can see the control "
          "stand and seats through the windows. Each on a planked skid. Wood below, red above.",
          [_p("Cab-shell", cab_shell, WOOD, 2, (1.4, "Red"))],
          "24.99", "HO Scale Wide Cab Diesel Locomotive Cab Shells Pair | Shop Flatcar Load | Printed | 1:87",
          ["locomotive cab", "wide cab", "cab shell", "diesel locomotive", "loco parts"] + _T[:4],
          _x("HO Scale Wide Cab Diesel Locomotive Cab Shells Pair Shop Flatcar Load 1:87", "a 40 ft flatcar", MOD if False else DIESEL,
             "Red, Wood"), scene=scene_cabshells),
    entry("cylsaddle", "L", "Steam Cylinder Saddle Castings Load", 1,
          "Three one-piece cast steel cylinder and saddle castings for big steam locomotives, on a 40 ft flatcar from "
          "the foundry to the erecting shop: both cylinders with front heads, covers and bolt rings, rear heads with "
          "guide yoke pads and piston rod glands, the piston valve chests over them with their heads and stem glands, "
          "the steam passage webs, the curved smokebox seat with its bolt rows and exhaust stand flange, bar frame "
          "slots underneath, steam pipe flanges, lubricator bosses and the raised pattern number. On timber cribbing "
          "on a planked skid. Wood below, raw cast steel above.",
          [_p("Cylinder-saddle", cylinder_saddle, WOOD, 3, (CRIB, "Iron Gray Metallic"))],
          "24.99", "HO Scale Steam Locomotive Cylinder Saddle Castings 3 pc | Flatcar Load | Printed | 1:87",
          ["steam locomotive", "cylinder saddle", "steam cylinders", "foundry casting", "erecting shop"] + _T[:4],
          _x("HO Scale Steam Locomotive Cylinder Saddle Castings 3 pc Flatcar Load 1:87", "a 40 ft flatcar", STEAM,
             "Cast Steel Gray, Wood"), scene=scene_cylsaddle),
    entry("pilotplows", "L", "Pilot Snowplows Load", 1,
          "Eight new pilot snowplows for diesel locomotives on a 40 ft flatcar, ready for winter, nested in pairs on "
          "four planked skids: raked V blades with the cast nose cap, bolted wear edges along the foot, the bolted "
          "mounting plates behind. Safety yellow over wood, one colour change.",
          [_p("Plow-pair", plow_pair, WOOD, 4, (1.2, "Sunflower Yellow"))],
          "19.99", "HO Scale Locomotive Pilot Snowplows 8 pc | Winter Shop Flatcar Load | Printed | 1:87",
          ["snowplow", "pilot plow", "snow plow", "winter railroad", "diesel locomotive"] + _T[:4],
          _x("HO Scale Locomotive Pilot Snowplows 8 pc Winter Shop Flatcar Load 1:87", "a 40 ft flatcar", DIESEL,
             "Yellow, Wood"), scene=scene_pilotplows),
    entry("turbos", "L", "Locomotive Turbochargers Load", 1,
          "Eight diesel locomotive turbochargers for a 40 ft flatcar, back from rebuild, two to a planked skid on their "
          "shipping frames: the compressor volute with its discharge flange and bellmouth inlet, the bearing housing "
          "with its oil line, the turbine scroll with the bolted exhaust inlet flange and the outlet ring, the support "
          "pedestal. Silver castings over wood.",
          [_p("Turbo-pair", turbo_pair, WOOD, 4, (1.2, "Silver"))],
          "19.99", "HO Scale Diesel Locomotive Turbochargers 8 pc | Shop Flatcar Load | Printed | 1:87",
          ["turbocharger", "turbo", "diesel locomotive", "engine parts", "loco parts"] + _T[:4],
          _x("HO Scale Diesel Locomotive Turbochargers 8 pc Shop Flatcar Load 1:87", "a 40 ft flatcar", DIESEL,
             "Silver, Wood"), scene=scene_turbos),
]
