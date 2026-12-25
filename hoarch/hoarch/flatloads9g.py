"""Flatcar loads: the attractions batch, finished (LOADS_ATTRACTIONS.md): what a railroad fan stops to look at. Signals and
crossing gates, an interlocking tower's lever machine and its works, and an engine terminal's water column and turntable
parts. Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic hardware: no railroad's or
maker's name or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, polar
from .flatloads7 import smooth
from .flatloads8 import chain, stroke
from .flatloads9e import F_put, ball, both, egg, face_x, face_y, slabs9
from .locoengine import bolt_z, cyl_x, ext_z, rrect
from .storefront import text_cs

SG_Z = 2.2


def lamp(x, y, z, r, L):
    """A signal lamp facing -y at (x, z): its lens ring, the lens, and a visor cut back at 45 degrees so it needs no support."""
    tube = cyl_y(y - L, y + 0.1, x, z, r + 0.42, 32) - cyl_y(y - L - 1, y - 0.25, x, z, r, 28)
    cut = M.hull_points([(x + dx, yy, q) for dx in (-9, 9) for yy, q in ((y - 0.62, z - 0.5), (y - 0.62, z - 20), (y - 30, z - 20), (y - 30, z + 28.9))])
    ring = cyl_y(y - 0.62, y + 0.1, x, z, r + 0.42, 32) - cyl_y(y - 9, y - 0.25, x, z, r, 28)
    return (tube - cut) + ring + (egg(x, y - 0.1, z, r * 0.8, 0.5, r * 0.8, 20) ^ box([x - 9, y - 9, z - 9], [x + 9, y + 0.1, z + 9]))


# ================================================================== 1. signals and crossing gates
@solid
def signal_heads():
    """Four signals bolted down on one skid: the three-light head on its long target, the position-light disc with its seven
    lamps, a searchlight with its case behind, and a two-light dwarf."""
    z = SG_Z
    m = [_plank_skid(43.0, 12.0, z, plank=2.7)]

    def stand(x, top, w=2.6):
        return [slabs9((x - w - 1.1, -2.6, x + w + 1.1, 3.6, 0.3, z - 0.01), (x - w - 1.1, -2.6, x + w + 1.1, 3.6, 0.3, z + 0.7)), rev_z([(0, z + 0.6), (2.2, z + 0.6), (1.5, z + 1.8), (1.25, z + 2.4), (1.25, top), (0, top)], 28).translate([x, 1.0, 0])] + [bolt_z(x + s * (w + 0.4), yy, z + 0.69, 0.4, 0.35) for s in both for yy in (-1.8, 2.8)]
    # three lights on a long target
    x = -15.6
    o = CS.hull(cs_union([circle((x, z + 5.8), 3.1, 40), circle((x, z + 17.0), 3.1, 40)]))
    m += stand(x, z + 18.0) + [along_y(o, -0.45, 0.45), M.hull_points([(x + dx, y, q) for dx in (-1.6, 1.6) for y, q in ((0.3, z + 3.2), (0.3, z + 19.0), (3.0, z + 5.9), (3.0, z + 18.4))]), M.hull_points([(x + dx, y, q) for dx in (-0.6, 0.6) for y, q in ((-0.45, z + 0.6), (0.45, z + 0.6), (-0.45, z + 3.4), (0.45, z + 3.4))])]
    m += [lamp(x, -0.4, z + q, 1.15, 2.3) for q in (5.8, 11.4, 17.0)]
    # seven lamps on a disc
    x = -2.6
    c = z + 9.4
    m += stand(x, c + 3.0) + [cyl_y(-0.45, 0.45, x, c, 6.9, 72), cyl_y(-0.75, 0.0, x, c, 6.9, 72) - cyl_y(-9, 9, x, c, 6.4, 72), M.hull_points([(x + dx, y, q) for dx in (-1.3, 1.3) for y, q in ((0.3, c - 6.4), (0.3, c + 4.0), (2.4, c - 4.2), (2.4, c + 3.0))]), M.hull_points([(x + dx, y, q) for dx in (-3.4, 3.4) for y in (-0.45, 0.45) for q in (z - 0.0, z + 0.7)] + [(x + dx, y, c - 5.8) for dx in (-3.6, 3.6) for y in (-0.45, 0.45)])]
    m += [lamp(x, -0.4, c, 0.75, 1.6)] + [lamp(x + p[0], -0.4, c + p[1], 0.75, 1.6) for p in (polar(4.6, 60 * k + 0.0) for k in range(6))]
    # the searchlight
    x = 9.6
    c = z + 11.2
    m += stand(x, c) + [cyl_y(-0.45, 0.45, x, c, 5.3, 64), M.hull_points([(x + dx, y, q) for dx in (-2.0, 2.0) for y, q in ((0.3, c - 5.0), (0.3, c + 2.8), (4.6, c - 0.7), (4.6, c + 2.8), (1.4, c - 4.6))]), M.hull_points([(x + dx, y, q) for dx in (-0.6, 0.6) for y in (-0.45, 0.45) for q in (z + 0.4, c - 4.0)]), lamp(x, -0.4, c, 1.7, 3.0)]
    m += [box([x - 1.2, 4.5, c - 0.2], [x + 1.2, 4.8, c + 2.4]), cyl_y(-0.7, 0, x, c, 5.3, 64) - cyl_y(-9, 9, x, c, 4.85, 64)]
    m.append(M.hull_points([(x + dx, y, q) for dx in (-2.4, 2.4) for y in (-0.45, 0.45) for q in (z + 0.4,)] + [(x + dx, y, c - 4.6) for dx in (-2.4, 2.4) for y in (-0.45, 0.45)]))
    # the dwarf
    x = 18.4
    m += [slabs9((x - 2.5, -2.4, x + 2.5, 3.0, 0.3, z - 0.01), (x - 2.5, -2.4, x + 2.5, 3.0, 0.3, z + 0.8)), along_y(CS.hull(cs_union([CS.square((4.0, 1.0)).translate((x - 2.0, z + 0.7)), circle((x, z + 7.0), 2.0, 32)])), -0.6, 2.0), lamp(x, -0.55, z + 3.3, 1.05, 2.0), lamp(x, -0.55, z + 6.9, 1.05, 2.0)]
    return union(m)


def _flasher(x, y, z, r=2.9):
    return [cyl_y(y - 0.45, y + 0.45, x, z, r, 44), cyl_y(y - 0.75, y, x, z, r, 44) - cyl_y(-99, 99, x, z, r - 0.45, 44), lamp(x, y - 0.4, z, 1.2, 2.2), M.batch_hull([cyl_y(y + 0.3, y + 0.4, x, z, 1.7, 24), cyl_y(y + 1.5, y + 1.6, x, z + 0.4, 1.0, 20)])]


@solid
def gate_machines():
    """A pair of crossing-gate machines: each a mast on its foundation casting with the mechanism case, the counterweighted
    arm hub, flashing lights and bell; one still carries its crossbuck."""
    z = SG_Z
    m = [_plank_skid(35.0, 13.5, z, plank=2.7)]
    for x, full in ((-8.6, True), (8.6, False)):
        m += [slabs9((x - 3.4, -2.4, x + 3.4, 4.4, 0.4, z - 0.01), (x - 3.4, -2.4, x + 3.4, 4.4, 0.4, z + 0.8))] + [bolt_z(x + s * 2.7, y, z + 0.79, 0.45, 0.4) for s in both for y in (-1.7, 3.7)]
        top = z + (24.6 if full else 16.4)
        m.append(rev_z([(0, z + 0.7), (2.4, z + 0.7), (1.5, z + 2.0), (1.2, z + 2.6), (1.2, top), (0, top)], 30).translate([x, 1.4, 0]))
        m.append(M.hull_points([(x + dx, y, q) for dx in (-2.4, 2.4) for y, q in ((-1.4, z + 0.7), (3.6, z + 0.7), (-2.4, z + 2.6), (3.6, z + 2.6), (-2.4, z + 7.4), (3.6, z + 7.4), (-1.6, z + 8.2), (2.8, z + 8.2))]))          # the case
        m += [along_y((rrect(x - 1.9, z + 2.9, x + 1.9, z + 7.0, 0.3) - rrect(x - 1.5, z + 3.3, x + 1.5, z + 6.6, 0.3)) + circle((x + 0.9, z + 5.0), 0.35, 10), -2.75, -2.3)]
        for s in both:                                                           # hub, counterweight arms and weights
            hub = (0.4, z + 5.6)
            m.append(along_x(circle(hub, 1.3, 26), *sorted((x + s * 2.3, x + s * 3.5))))
            arm = CS.hull(cs_union([circle(hub, 1.1, 20), circle((4.6, z + 4.4), 0.8, 16)]))
            m.append(along_x(arm, *sorted((x + s * 2.7, x + s * 3.5))))
            m.append(along_x(rrect(3.2, z - 0.01, 6.3, z + 5.8, 0.4), *sorted((x + s * 2.4, x + s * 4.4))))
            m += [along_x(rrect(3.5, z + 0.3 + 1.42 * k, 6.0, z + 1.35 + 1.42 * k, 0.2), *sorted((x + s * 4.3, x + s * 4.75))) for k in range(4)]
            fwd = CS.hull(cs_union([circle(hub, 1.1, 20), circle((-4.2, z + 7.8), 0.8, 16)]))
            m.append(along_x(fwd + CS.hull(cs_union([circle(hub, 0.9, 16), circle((-2.0, z + 0.4), 0.5, 10)])), *sorted((x + s * 2.7, x + s * 3.5))) ^ box([-99, -99, z - 0.01], [99, 99, 99]))
        zf = z + 13.4
        m += [M.hull_points([(x + dx, y, q) for y in (0.9, 1.9) for dx, q in ((-0.8, zf - 5.4), (0.8, zf - 5.4), (4.4, zf - 0.7), (4.4, zf + 0.6), (-4.4, zf + 0.6), (-4.4, zf - 0.7))])]
        for s in both:
            m += [q for q in _flasher(x + s * 4.3, 0.6, zf)]
            m.append(M.hull_points([(x + s * 4.3 + dx, y, q) for dx in (-1.0, 1.0) for y, q in ((0.15, zf - 2.7), (1.05, zf - 2.7), (0.9, zf - 4.2), (1.9, zf - 4.2))] + [(x + s * 1.0, y, zf - 6.6) for y in (0.9, 1.9)]))
        if full:
            c = zf + 7.2
            X = cs_union([CS.square((13.0, 2.0)).translate((-6.5, -1.0)).rotate(a) for a in (45, -45)]).translate((x, c))
            m += [along_y(X, -0.4, 0.55), M.hull_points([(x + dx, y, q) for dx in (-0.9, 0.9) for y, q in ((0.4, c - 3.0), (0.4, c + 1.4), (1.6, c - 1.8), (1.6, c + 1.4))])]
            for a in (45, -45):
                E = CS.square((13.0, 2.0)).translate((-6.5, -1.0)); E = (E - E.offset(-0.42, JoinType.Miter)).rotate(a).translate((x, c))
                m.append(along_y(E, -0.75, -0.3))
            m += [box([x + s * 4.3 - 0.9, -0.2, zf + 2.4], [x + s * 4.3 + 0.9, 0.9, zf + 3.7]) for s in both]
        m += [rev_z([(0, top - 0.4), (1.7, top - 0.4), (1.7, top + 0.2), (0.5, top + 0.4), (0.5, top + 0.7), (2.3, top + 2.5), (2.3, top + 2.9), (1.6, top + 3.8), (0.5, top + 4.2), (0, top + 4.2)], 34).translate([x, 1.4, 0])]
    return union(m)


GA_Z = 2.4


@solid
def gate_arms():
    """Three gate arms lying on their bearers: the arms print white, then the stripes, lamps and end straps."""
    L = 50.0
    m = [box([x - 1.2, -5.0, 0], [x + 1.2, 5.0, 1.2]) for x in (-19.0, -6.4, 6.2, 18.8)]
    for y in (-3.3, 0.0, 3.3):
        arm = poly([(-L / 2, y - 1.35), (L / 2, y - 0.85), (L / 2, y + 0.85), (-L / 2, y + 1.35)])
        m.append(ext_z(arm, 0, GA_Z))
        st = [poly([(x, y - 2), (x + 2.8, y - 2), (x + 6.0, y + 2), (x + 3.2, y + 2)]) for x in np.arange(-L / 2 + 1.4, L / 2, 5.6)]
        m.append(ext_z(cs_union(st) ^ arm, GA_Z - 0.01, GA_Z + 0.42))
        for x in (-15.6, 1.2, 23.6):
            m += [ext_z(rrect(x - 0.9, y - 0.75, x + 0.9, y + 0.75, 0.3), GA_Z - 0.01, GA_Z + 0.9), M.cylinder(0.9, 0.62, 0.5, 18).translate([x, y, GA_Z + 0.89])]
        m += [ext_z(rrect(-L / 2, y - 1.35, -L / 2 + 2.6, y + 1.35, 0.2), GA_Z - 0.01, GA_Z + 0.5)] + [bolt_z(-L / 2 + 0.7 + 1.2 * k, y, GA_Z + 0.49, 0.36, 0.35) for k in (0, 1)]
    return union(m)


XS_Z = 1.2


@solid
def crossing_sign():
    """The round advance-warning sign, printed flat: yellow, then the black rim, cross and letters."""
    R = 6.8
    m = [M.cylinder(XS_Z, R, R, 72)]
    cs = [circle((0, 0), R, 72) - circle((0, 0), R - 0.42, 72)] + [CS.square((2 * R - 0.6, 0.84)).translate((-R + 0.3, -0.42)).rotate(a) for a in (45, -45)]
    t = text_cs("R", 2.7, font="grotesque", grow=0.06); q = t.bounds(); t = t.translate((-(q[0] + q[2]) / 2, -(q[1] + q[3]) / 2))
    cs += [t.translate((s * 3.9, 0)) for s in both]
    m.append(ext_z(cs_union(cs) ^ circle((0, 0), R, 72), XS_Z - 0.01, XS_Z + 0.42))
    return union(m)


RACK_A = 18.0


@solid
def sign_rack():
    """An A-frame rack for the round signs, a ledge on each side to stand them on, spare posts and lamp units along the
    foot."""
    m = [_plank_skid(17.0, 15.0, 2.2, plank=2.7, fork=False)]
    t = math.tan(math.radians(RACK_A))
    H = 14.0
    prof = poly([(-(0.7 + H * t), 2.19), (0.7 + H * t, 2.19), (0.7, 2.2 + H), (-0.7, 2.2 + H)])
    hole = poly([(-(H * t - 1.4), 3.6), (H * t - 1.4, 3.6), (0.25, 2.2 + H - 3.4), (-0.25, 2.2 + H - 3.4)])
    m.append(along_x(prof, -7.4, 7.4) - along_x(hole, -20, 20))
    for s in both:
        m.append(M.hull_points([(x, s * y, z) for x in (-7.6, 7.6) for y, z in ((0.7 + H * t - 0.4, 2.19), (0.7 + H * t + 1.9, 2.19), (0.7 + H * t + 1.7, 3.1), (0.7 + H * t - 0.6, 3.1))]))
    m += [cyl_x(-7.4, 7.4, 0, 2.2 + H - 0.3, 0.9, 20)]
    return union(m)


@solid
def relay_case():
    """Two relay cases on one skid: the big one with both doors thrown open on its shelves of relays, terminals and wiring;
    the small one shut, louvred and padlocked."""
    z = SG_Z
    m = [_plank_skid(27.0, 13.0, z, plank=2.65)]
    x0, x1, y0, y1, H = -11.4, 0.6, -1.0, 5.2, 18.0
    case = box([x0, y0, z - 0.01], [x1, y1, z + H]) - box([x0 + 0.8, y0 - 1, z + 1.4], [x1 - 0.8, y0 + 3.2, z + H - 1.2])
    m += [case, slabs9((x0 - 0.3, y0 - 0.3, x1 + 0.3, y1 + 0.3, 0.2, z + H - 0.6), (x0 - 0.9, y0 - 0.9, x1 + 0.9, y1 + 0.9, 0.2, z + H), (x0 - 0.9, y0 - 0.9, x1 + 0.9, y1 + 0.9, 0.2, z + H + 0.4), (x0 + 1.4, y0 + 1.6, x1 - 1.4, y1 - 1.6, 0.2, z + H + 2.2))]
    m += [M.hull_points([(x, y, q) for x in (x0 + 0.7, x1 - 0.7) for y, q in ((y0 + 3.25, z + H - 4.2), (y0 + 3.25, z + H - 1.1), (y0 + 0.2, z + H - 1.1))])]
    yb = y0 + 3.2
    for k, q in enumerate((1.4, 5.6, 9.8)):                                      # shelves and relays, each on a 45-degree lip
        m.append(M.hull_points([(x, y, zz) for x in (x0 + 0.7, x1 - 0.7) for y, zz in ((yb + 0.1, z + q - 1.9), (yb - 2.0, z + q), (yb - 2.0, z + q + 0.42), (yb + 0.1, z + q + 0.42))]) if k else box([x0 + 0.7, yb - 2.0, z + q - 0.1], [x1 - 0.7, yb + 0.1, z + q + 0.42]))
        n = 4 if k != 1 else 5
        for i in range(n):
            w = 10.2 / n
            cx = x0 + 0.95 + w * (i + 0.5)
            m += [box([cx - w / 2 + 0.22, yb - 1.7, z + q + 0.4], [cx + w / 2 - 0.22, yb + 0.1, z + q + 2.5]), along_y(circle((cx, z + q + 1.4), 0.5, 14), yb - 1.95, yb), along_y(CS.square((w - 0.9, 0.42)).translate((cx - w / 2 + 0.45, z + q + 2.0)), yb - 1.95, yb)]
            m += [chain([(cx + t * 0.5, yb - 0.55, z + q + 2.4, 0.24), (cx + t * 0.5, yb - 0.3, z + q + 3.4, 0.24)], 6) for t in both]
    for s, xh in ((-1, x0), (1, x1)):                                            # the doors, square to the case
        d = box([min(xh, xh - s * 0.8), y0 - 5.2, z - 0.01], [max(xh, xh - s * 0.8), y0 + 0.1, z + H - 0.9])
        pl = cs_union([rrect(y0 - 4.6, z + 9.2, y0 - 0.8, z + 15.6, 0.1) - rrect(y0 - 4.2, z + 9.6, y0 - 1.2, z + 15.2, 0.1)] + [CS.square((2.2, 0.32)).translate((y0 - 3.8, z + 10.3 + 0.9 * k)) for k in range(5)] + [rrect(y0 - 4.4, z + 2.4, y0 - 1.0, z + 6.6, 0.2)])
        m += [d, along_x(pl, *sorted((xh - s * 0.75, xh - s * 1.15))), along_x(rrect(y0 - 4.8, z + 1.0, y0 - 0.6, z + H - 1.8, 0.3) - rrect(y0 - 4.3, z + 1.5, y0 - 1.1, z + H - 2.3, 0.3) + circle((y0 - 4.0, z + 8.4), 0.5, 12), *sorted((xh - 0.0 * s, xh + s * 0.4)))]
        m += [M.cylinder(1.2, 0.5, 0.5, 12).translate([xh, y0 - 0.0, z + q]) for q in (1.0, 8.0, 15.0)]
    # the small case
    a0, a1, b0, b1, h = 3.8, 12.2, -3.0, 3.4, 12.6
    m += [box([a0, b0, z - 0.01], [a1, b1, z + h]), slabs9((a0 - 0.2, b0 - 0.2, a1 + 0.2, b1 + 0.2, 0.2, z + h - 0.6), (a0 - 0.8, b0 - 0.8, a1 + 0.8, b1 + 0.8, 0.2, z + h), (a0 - 0.8, b0 - 0.8, a1 + 0.8, b1 + 0.8, 0.2, z + h + 0.4), (a0 + 1.4, b0 + 1.6, a1 - 1.4, b1 - 1.6, 0.2, z + h + 1.9))]
    m += [along_y(rrect(a0 + 0.7, z + 0.9, a1 - 0.7, z + h - 1.2, 0.3) - rrect(a0 + 1.1, z + 1.3, a1 - 1.1, z + h - 1.6, 0.3), b0 - 0.4, b0 + 0.1)]
    m += [M.hull_points([(x, y, q) for x in (a0 + 2.0, a1 - 2.0) for y, q in ((b0 + 0.05, zz), (b0 + 0.05, zz + 0.9), (b0 - 0.42, zz + 0.5), (b0 - 0.42, zz + 0.3))]) for zz in (z + 2.2, z + 3.3, z + 8.0, z + 9.1)]
    m += [box([a1 - 2.4, b0 - 0.7, z + 5.6], [a1 - 1.5, b0 + 0.1, z + 7.0]), M.hull_points([(x, y, q) for x in (a1 - 2.5, a1 - 1.4) for y, q in ((b0 + 0.05, z + 4.4), (b0 + 0.05, z + 5.7), (b0 - 0.9, z + 5.4), (b0 - 0.9, z + 5.7))])]
    return union(m)


@solid
def wigwag():
    """The old swinging-banner crossing signal on its skid: mast, bell, the magnet case out on its bracket and the banner
    hanging from it, chocked for the trip."""
    z = SG_Z
    m = [_plank_skid(17.0, 12.0, z, plank=2.7, fork=False)]
    x0, x1 = -4.6, 3.6
    top = z + 25.0
    m += [slabs9((x0 - 2.6, -2.6, x0 + 2.6, 2.6, 0.4, z - 0.01), (x0 - 2.6, -2.6, x0 + 2.6, 2.6, 0.4, z + 0.8)), rev_z([(0, z + 0.7), (2.0, z + 0.7), (1.4, z + 2.0), (1.1, z + 3.0), (1.1, top + 2.4), (0, top + 2.4)], 28).translate([x0, 0, 0])]
    m += [bolt_z(x0 + p[0], p[1], z + 0.79, 0.42, 0.35) for p in (polar(2.6, 45 + 90 * k) for k in range(4))]
    m += [rev_z([(0, top + 2.2), (0.7, top + 2.2), (2.5, top + 4.0), (2.5, top + 4.4), (1.8, top + 5.4), (0.5, top + 5.9), (0.5, top + 6.6), (0, top + 6.6)], 34).translate([x0, 0, 0])]
    c = z + 5.2                                                                  # banner
    m += [cyl_y(-0.6, 0.6, x1, c, 4.1, 56)] + [cyl_y(-0.95, 0.95, x1, c, q1, 56) - cyl_y(-9, 9, x1, c, q0, 56) for q0, q1 in ((3.5, 4.1), (1.9, 2.5))] + [along_y(CS.square((8.0, 0.8)).translate((-4.0, -0.4)).rotate(a).translate((x1, c)), -0.95, 0.95) for a in (0, 90)]
    m += [cyl_y(-1.5, 1.5, x1, c, 0.95, 24)]
    m.append(M.hull_points([(x, y, q) for y in (-1.5, 1.5) for x, q in ((x1 - 4.4, z - 0.01), (x1 + 4.0, z - 0.01), (x1 + 3.4, z + 1.7), (x1 - 3.4, z + 1.7))]) - cyl_y(-9, 9, x1, c, 4.1, 56))
    m.append(M.hull_points([(x1 + dx, y, q) for dx, y, q in [(s * 0.9, t * 0.6, c + 3.4) for s in both for t in both] + [(s * 0.6, t * 0.6, top - 5.0) for s in both for t in both]]))
    m += [M.hull_points([(x1 + dx, y, q) for y in (-1.5, 1.5) for dx, q in ((-0.7, top - 6.4), (0.7, top - 6.4), (3.4, top - 3.4), (3.4, top + 0.6), (-3.4, top + 0.6), (-3.4, top - 3.4))]), M.hull_points([(x1 + dx, y, q) for y, dd in ((-1.5, 0), (1.5, 0)) for dx, q in ((-3.6, top + 0.5), (3.6, top + 0.5), (0, top + 2.2))])]
    m += [cyl_y(-2.0, 2.0, x1 + s * 1.75, top - 1.4, 1.2, 24) for s in both]
    m += [M.hull_points([(x, y, q) for y in (-0.6, 0.6) for x, q in ((x0 + 0.6, top - 10.0), (x0 + 0.6, top - 7.6), (x1 - 3.0, top - 2.6), (x1 - 3.0, top - 3.6))]), box([x0, -0.6, top - 1.2], [x1 - 3.0, 0.6, top + 0.2]), M.hull_points([(x, y, q) for y in (-0.5, 0.5) for x, q in ((x0 + 0.5, top - 3.9), (x0 + 0.5, top - 1.0), (x0 + 3.4, top - 1.0))]), M.hull_points([(x, y, q) for y in (-0.5, 0.5) for x, q in ((x1 - 3.0, top - 3.6), (x1 - 3.0, top - 1.0), (x1 - 5.2, top - 1.0))])]
    return union(m)


def scene_signals():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 15.4
    _place(s, signal_heads(), "Cocoa Brown", (SG_Z, "Black"), x + 21.5, zd)
    x += 43.0 + 3.6
    _place(s, gate_machines(), "Cocoa Brown", (SG_Z, "Silver"), x + 17.5, zd)
    x += 35.0 + 3.6
    _place(s, gate_arms(), "White", (GA_Z, "Red"), x + 25.0, zd, y=-9.4)
    _place(s, relay_case(), "Cocoa Brown", (SG_Z, "Silver"), x + 13.5, zd, y=4.8)
    _place(s, wigwag(), "Cocoa Brown", (SG_Z, "Ivory White"), x + 38.5, zd, y=4.8)
    x += 50.0 + 3.6
    _place(s, sign_rack(), "Cocoa Brown", None, x + 8.5, zd)
    a, t, H = 90 - RACK_A, math.tan(math.radians(RACK_A)), 14.0
    sg = crossing_sign()
    for sy in both:
        for part, col in ((sg ^ box([-50, -50, -1], [50, 50, XS_Z]), "Yellow"), (sg ^ box([-50, -50, XS_Z], [50, 50, 9]), "Black")):
            q = part.rotate([a, 0, 0])
            q = q if sy < 0 else q.rotate([0, 0, 180])
            up = 3.2 + 6.8 * math.cos(math.radians(RACK_A))
            F._put(s, col, q.translate([x + 8.5, sy * (0.7 + (2.2 + H - up) * t + 0.03), zd + up]))
    return s


# ================================================================== 2. the interlocking tower
LV_Z = 8.6
LB_Z = 3.0
RD_Z = 2.2
MB_Z = 1.2


@solid
def lever_machine():
    """The lever machine: twelve levers in a cast frame, their quadrants and number plates, some pulled and some home; the
    levers print in the second colour."""
    n, p = 12, 3.0
    L = n * p + 3.0
    a = L / 2
    m = [box([-a - 0.6, -7.0, 0], [a + 0.6, 7.0, 1.2]), box([-a, -5.2, 1.1], [a, 5.2, 2.4])]
    end = CS([np.array([(-5.6, 1.1), (5.6, 1.1), (5.0, 3.4), (4.6, 6.0)] + [(5.4 * math.sin(math.radians(q)), LV_Z - 5.0 + 5.0 * math.cos(math.radians(q))) for q in range(60, -61, -10)] + [(-4.6, 6.0), (-5.0, 3.4)])])
    for x in np.linspace(-a, a - 1.4, 5):
        m.append(along_x(end - circle((-2.4, 3.9), 1.0, 20) - circle((2.4, 3.9), 1.0, 20), x, x + 1.4))
    core = CS([np.array([(-4.2, 1.1), (4.2, 1.1), (4.0, 5.0)] + [(4.6 * math.sin(math.radians(q)), LV_Z - 5.3 + 4.7 * math.cos(math.radians(q))) for q in range(60, -61, -10)] + [(-4.0, 5.0)])])
    m.append(along_x(core, -a + 0.5, a - 0.5))
    rng = np.random.default_rng(6)
    pull = [1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1]
    lev = []
    for i in range(n):
        x = (i - (n - 1) / 2) * p
        for d in both:                                                           # the quadrants
            m.append(along_x(CS([np.array([(5.2 * math.sin(math.radians(q)), LV_Z - 5.0 + 5.0 * math.cos(math.radians(q))) for q in range(-54, 55, 9)] + [(4.0, 3.0), (-4.0, 3.0)])]), *sorted((x + d * 0.75, x + d * 1.15))))
        m.append(face_y(rrect(x - 0.95, 2.7, x + 0.95, 4.3, 0.2), -1, 4.0, 4.65))
        k = pull[i]
        y0, y1 = k * 1.2, k * 4.6
        z0, z1 = 4.0, 21.5
        at = lambda t: (y0 + (y1 - y0) * t, z0 + (z1 - z0) * t)
        lev.append(M.hull_points([(x + dx, at(0)[0] + dy, at(0)[1]) for dx in (-0.8, 0.8) for dy in (-1.3, 1.3)] + [(x + dx, at(0.74)[0] + dy, at(0.74)[1]) for dx in (-0.45, 0.45) for dy in (-0.7, 0.7)]))
        lev += [chain([(x, *at(0.70), 0.42), (x, *at(0.77), 0.82)], 16), chain([(x, *at(0.77), 0.55), (x, *at(0.96), 0.5)], 14), ball(x, *at(0.985), 0.78, 16)]
        lev += [M.batch_hull([cyl_y(at(0.44)[0] + s * 0.95 - 0.35, at(0.44)[0] + s * 0.95 + 0.35, x, at(0.44)[1], 1.05, 20), ball(x, at(0.33)[0] + s * 0.6, at(0.33)[1], 0.4, 8)]) for s in both]
        b = -k                                                                   # the latch, on the side away from the lean
        lev += [M.hull_points([(x + dx, at(t)[0] + b * dy, at(t)[1]) for dx in (-0.42, 0.42) for t, dy in ((0.52, 0.5), (0.56, 1.35), (0.86, 1.6), (0.9, 1.15), (0.84, 0.5))]) - M.hull_points([(x + dx, at(t)[0] + b * dy, at(t)[1]) for dx in (-2, 2) for t, dy in ((0.66, 0.72), (0.84, 0.72), (0.84, 1.05), (0.66, 0.95))])]
    m += lev
    m += [bolt_z(x, y, 1.19, 0.5, 0.4) for x in np.linspace(-a + 0.4, a - 0.4, 9) for y in (-6.1, 6.1)]
    m += [cyl_x(-a + 0.5, a - 0.5, s * 5.0, 2.9, 0.62, 14) for s in both]
    return union(m)


@solid
def locking_bed():
    """The mechanical locking from under the machine: a cast tray with the steel cross slides, then the brass bars and dogs
    lying over them."""
    a, b = 18.5, 6.4
    m = [box([-a, -b, 0], [a, b, 1.6])]
    o = rrect(-a, -b, a, b, 0.3)
    m += [ext_z(o - o.offset(-0.9, JoinType.Miter), 1.5, LB_Z)] + [bolt_z(x, s * (b - 0.45), LB_Z - 0.01, 0.4, 0.4) for x in np.linspace(-a + 1.2, a - 1.2, 9) for s in both]
    for i in range(14):                                                          # tappets, notched
        x = (i - 6.5) * 2.5
        t = CS.square((1.5, 2 * b - 2.4)).translate((x - 0.75, -b + 1.2))
        t -= cs_union([poly([(x + s * 0.85, y - 0.75), (x + s * 0.85, y + 0.75), (x + s * 0.2, y)][::s]) for s, y in ((1, -3.0 + (i * 1.7) % 5), (-1, 3.0 - (i * 2.3) % 5))])
        m.append(ext_z(t, 1.5, LB_Z - 0.1))
    m += [box([-a + 0.8, y - 0.35, 1.5], [a - 0.8, y + 0.35, LB_Z]) for y in (-4.9, -2.95, -1.0, 0.95, 2.9, 4.85)]
    z = LB_Z - 0.02
    for j, y in enumerate((-3.95, -2.0, -0.05, 1.9, 3.85)):
        for k, (x0, x1) in enumerate(((-a + 1.4 + 1.1 * (j % 3), -1.6 + 1.7 * (j % 2)), (1.8 + 1.7 * (j % 2), a - 1.4 - 1.3 * ((j + 1) % 3)))):
            m.append(box([x0, y - 0.68, 1.5], [x1, y + 0.68, z + 0.9]))
            for x in np.arange(x0 + 1.2, x1 - 0.8, 2.5):
                m += [M.hull_points([(x + dx, y + dy, q) for q, w in ((z + 0.88, 0.62), (z + 1.6, 0.42)) for dx in (-w, w) for dy in (-w, w)])]
            m += [M.cylinder(0.5, 0.42, 0.36, 12).translate([x, y, z + 0.89]) for x in np.arange(x0 + 2.45, x1 - 0.6, 2.5)]
    m += [box([x - 0.8, -b + 1.0, z - 0.2], [x + 0.8, b - 1.0, z + 0.5]) for x in (-a + 1.7, a - 1.7)] + [cyl_y(-b + 1.2, b - 1.2, x, z + 0.8, 0.55, 14) for x in (-a + 1.7, a - 1.7)]
    m += [ext_z(rrect(x - 1.0, s * (b + 0.6) - 0.7, x + 1.0, s * (b + 0.6) + 0.7, 0.4), 0, 1.0) for x in (-12, 0, 12) for s in both]
    return union(m)


@solid
def control_desk():
    """The dispatcher's machine: a steel cabinet with its sloping desk of signal and switch handles, lamps and buttons, doors
    below, and a slot along the top for the track model board."""
    a, b = 17.0, 6.0
    m = [box([-a, -b, 0], [a, b, 1.0]), box([-a + 0.5, -b + 1.4, 0.9], [a - 0.5, b - 0.4, 9.0])]
    prof = poly([(-b + 1.4, 7.6), (-b + 0.2, 8.9), (-b + 0.2, 9.8), (0.6, 14.4), (b - 0.4, 14.4), (b - 0.4, 7.6)])
    m.append(along_x(prof, -a + 0.2, a - 0.2))
    ang = math.degrees(math.atan2(4.6, 0.6 + b - 0.2))
    panel = lambda q: q.rotate([ang, 0, 0]).translate([0, -b + 0.2, 9.8])        # drawn flat, y up the slope from the front edge
    S = math.hypot(4.6, 0.6 + b - 0.2)
    top = [ext_z(rrect(-a + 0.6, 0.4, a - 0.6, S - 0.3, 0.3) - rrect(-a + 1.0, 0.8, a - 1.0, S - 0.7, 0.2), -0.1, 0.35)]
    for i in range(11):
        x = (i - 5) * 2.85
        for y, k in ((2.1, 0), (5.0, 1)):
            t = (35, -35, 0)[(i * (2 + k) + k) % 3]
            top += [M.cylinder(0.42, 0.95, 0.95, 24).translate([x, y, -0.05]), M.hull_points([(dx, dy, q) for dx, dy, q in ((-0.42, -0.8, 0.3), (0.42, -0.8, 0.3), (-0.26, 0.9, 0.3), (0.26, 0.9, 0.3), (-0.3, -0.7, 1.2), (0.3, -0.7, 1.2), (-0.2, 0.6, 1.0), (0.2, 0.6, 1.0))]).rotate([0, 0, t]).translate([x, y, 0])]
            top += [M.cylinder(0.4, 0.3, 0.24, 10).translate([x + d * 0.62, y + 1.35, -0.05]) for d in both]
    m += [panel(union(top))]
    m += [face_y(cs_union([rrect(x - 3.5, 1.7, x + 3.5, 7.0, 0.3) - rrect(x - 3.1, 2.1, x + 3.1, 6.6, 0.2) + rrect(x + 2.0, 4.0, x + 2.5, 5.0, 0.1) for x in (-12.0, -4.0, 4.0, 12.0)]), -1, b - 1.45, b - 1.0)]
    m += [box([-a + 0.2, 1.6, 14.3], [a - 0.2, b - 0.4, 15.8]) - box([-a + 0.9, 2.9, 14.5], [a - 0.9, 4.75, 30])]
    m += [slabs9((-a + 0.2, 1.6, a - 0.2, b - 0.4, 0.1, 15.3), (-a - 0.1, 1.3, a + 0.1, b - 0.1, 0.1, 15.6), (-a - 0.1, 1.3, a + 0.1, b - 0.1, 0.1, 15.9)) - box([-a + 0.9, 2.9, 14.5], [a - 0.9, 4.75, 30])]
    return union(m)


@solid
def model_board():
    """The track model board, printed flat: the black panel, then the track diagram, signals and lamps in ivory. It stands in
    the slot on the desk."""
    w, h = 31.6, 15.5
    m = [ext_z(rrect(0, 0, w, h, 0.4), 0, MB_Z)]
    T = lambda *p: stroke(list(p), 0.62)
    Y = (4.6, 6.8, 9.0, 11.2)
    cs = [rrect(0, 0, w, h, 0.4) - rrect(0.5, 0.5, w - 0.5, h - 0.5, 0.3)]
    gap = lambda x0, x1, y, cuts: [T((p + 0.25, y), (q - 0.25, y)) for p, q in zip([x0] + cuts, cuts + [x1])]
    cs += gap(1.6, 30.0, Y[1], [7.0, 12.4, 18.6, 24.6]) + gap(1.6, 30.0, Y[2], [5.4, 10.8, 20.2, 26.0])
    cs += [T((8.0, Y[1]), (10.2, Y[2])), T((21.4, Y[2]), (23.6, Y[1])), T((12.8, Y[2]), (15.0, Y[3]), (28.6, Y[3])), T((13.6, Y[1]), (15.8, Y[0]), (24.0, Y[0]), (26.2, Y[1])), T((3.0, Y[2]), (5.2, Y[3]), (9.4, Y[3]))]
    for x, y, s in ((6.2, Y[1], -1), (6.2, Y[2], 1), (11.6, Y[1], -1), (19.4, Y[2], 1), (25.4, Y[1], -1), (25.0, Y[2], 1), (17.0, Y[3], 1), (17.8, Y[0], -1), (28.0, Y[1], -1)):
        cs += [stroke([(x, y + s * 0.75), (x, y + s * 1.25)], 0.42), circle((x, y + s * 1.55), 0.42, 14)]
    cs += [circle((3.0 + 2.13 * k, 2.0), 0.48, 16) for k in range(13)]
    t = text_cs("TOWER 9", 1.35, font="grotesque", grow=0.09, track=0.35); q = t.bounds()
    cs.append(t.translate((w / 2 - (q[0] + q[2]) / 2, 13.05)))
    m.append(ext_z(cs_union(cs), MB_Z - 0.01, MB_Z + 0.4))
    return union(m)


@solid
def rodding():
    """The outside work: pipe with its jaw ends, a gang of pipe carriers, bell cranks and a compensator on their stands, and
    a switch-and-lock movement."""
    z = RD_Z
    m = [_plank_skid(41.0, 12.5, z, plank=2.75)]
    for row in range(2):                                                         # pipe at the back
        for i in range(4 - row):
            y, q = 1.4 + (i + row / 2) * 1.42, z + 0.6 + row * 1.2
            x0, x1 = -19.0 + 0.6 * ((i + row) % 2), 19.2 - 0.7 * ((i * 2 + row) % 3)
            m += [cyl_x(x0, x1, y, q, 0.72, 18), cyl_x(-3.0 + 2.2 * i, -1.2 + 2.2 * i, y, q, 0.86, 18)]
    m += [M.hull_points([(x + dx, y, q) for dx in (-0.6, 0.6) for y, q in ((0.2, z - 0.01), (6.2, z - 0.01), (5.4, z + 2.9), (1.4, z + 2.9))]) for x in (-14.0, 13.6)]
    for k, x in enumerate((-16.4, -10.6, -4.8)):                                 # bell cranks on stands
        y = -3.1
        m += [slabs9((x - 2.4, y - 2.3, x + 2.4, y + 2.3, 0.3, z - 0.01), (x - 2.4, y - 2.3, x + 2.4, y + 2.3, 0.3, z + 0.6), (x - 1.3, y - 1.3, x + 1.3, y + 1.3, 0.3, z + 1.5)), M.cylinder(1.2, 1.1, 1.1, 22).translate([x, y, z + 1.4])]
        ang = (20, 65, 110)[k]
        arm = cs_union([CS.hull(cs_union([circle((0, 0), 1.35, 22), circle(polar(3.3, ang + d), 0.8, 16)])) for d in (0, 90)] if k < 2 else [CS.hull(cs_union([circle((0, 0), 1.35, 22), circle(polar(3.0, a), 0.8, 16)])) for a in (20, 200)])
        ends = [polar(3.3, ang), polar(3.3, ang + 90)] if k < 2 else [polar(3.0, 20), polar(3.0, 200)]
        m += [ext_z(arm, z + 2.5, z + 3.5).translate([x, y, 0]), M.cylinder(0.9, 0.6, 0.5, 14).translate([x, y, z + 3.4])] + [bolt_z(x + e[0], y + e[1], z + 3.49, 0.42, 0.42) for e in ends]
        m += [M.batch_hull([M.cylinder(0.01, 0.75, 0.75, 14).translate([x + e[0], y + e[1], z + 2.5]), M.cylinder(0.01, 0.5, 0.5, 12).translate([x + e[0] * 0.42, y + e[1] * 0.42, z + 0.5])]) for e in ends]
    # carriers, stacked in a rank
    for i in range(3):
        x = 0.6 + 2.2 * i
        cs = rrect(-5.2, z - 0.01, 0.0, z + 0.9, 0.1) + cs_union([CS.square((0.62, 4.0)).translate((yy - 0.31, z)) for yy in (-4.7, -3.2, -1.7, -0.4)]) + CS.square((4.92, 0.7)).translate((-5.0, z + 3.4)) + cs_union([circle((yy, z + 1.5), 0.72, 16) for yy in (-3.95, -2.45, -1.05)]) + cs_union([poly([(yy - 0.75, z + 3.45), (yy + 0.75, z + 3.45), (yy + 0.75, z + 2.7), (yy, z + 3.35), (yy - 0.75, z + 2.7)]) for yy in (-3.95, -2.45, -1.05)])
        m.append(along_x(cs, x, x + 1.0))
    # the switch movement
    x0, x1, y0, y1 = 9.0, 19.4, -5.4, -0.6
    m += [ext_z(rrect(x0, y0, x1, y1, 0.3), z - 0.01, z + 0.6), box([x0 + 0.5, y0 + 0.6, z + 0.5], [x0 + 6.0, y1 - 0.6, z + 3.0]), slabs9((x0 + 0.5, y0 + 0.6, x0 + 6.0, y1 - 0.6, 0.2, z + 2.6), (x0 + 0.2, y0 + 0.3, x0 + 6.3, y1 - 0.3, 0.2, z + 2.9), (x0 + 0.2, y0 + 0.3, x0 + 6.3, y1 - 0.3, 0.2, z + 3.4), (x0 + 1.0, y0 + 1.1, x0 + 5.5, y1 - 1.1, 0.2, z + 3.8))]
    m += [cyl_x(x0 + 5.8, x1 - 0.8, -3.0, z + 1.9, 1.3, 28), M.hull_points([(x, y, q) for x in (x0 + 6.0, x1 - 1.0) for y, q in ((-4.0, z + 0.5), (-2.0, z + 0.5), (-2.2, z + 1.4), (-3.8, z + 1.4))])] + [cyl_x(x, x + 0.42, -3.0, z + 1.9, 1.5, 28) for x in (x0 + 7.0, x0 + 8.2)]
    m += [bolt_z(x, y, z + 0.59, 0.36, 0.3) for x in (x0 + 7.2, x1 - 0.5) for y in (y0 + 0.4, y1 - 0.4)]
    m += [chain([(x0 + 1.4, -3.0, z + 3.7, 0.42), (x0 + 1.4, -3.0, z + 4.6, 0.42), (x0 + 3.8, -3.0, z + 5.4, 0.42)], 10) + M.hull_points([(x, y, q) for y in (-3.3, -2.7) for x, q in ((x0 + 1.4, z + 3.6), (x0 + 3.0, z + 3.6), (x0 + 3.8, z + 5.2), (x0 + 1.4, z + 4.6))])]
    return union(m)


@solid
def telegraph_desk():
    """The operator's desk in the bay: drawers, the ledger and lamp, telegraph sounder in its hood, key, the telephone on
    its stand, train orders on their hooks and the hoops hung on the end."""
    a, b, h = 8.0, 5.4, 9.0
    m = [box([-a, -b, 0], [a, b, 0.8])] + [box([s * 5.0 - 2.5, -b + 0.9, 0.7], [s * 5.0 + 2.5, b - 0.3, h]) for s in both] + [box([-3.0, b - 1.5, 0.7], [3.0, b - 0.3, h])]
    m += [M.hull_points([(x, y, q) for y in (-b + 0.9, b - 0.3) for x, q in ((s * 2.6, h - 2.4), (s * 2.6, h), (s * 0.1, h))]) for s in both]
    m += [slabs9((-a + 0.6, -b + 0.8, a - 0.6, b - 0.2, 0.1, h - 0.6), (-a, -b + 0.2, a, b, 0.2, h), (-a, -b + 0.2, a, b, 0.2, h + 0.7))]
    m += [face_y(cs_union([rrect(s * 5.0 - 2.0, q, s * 5.0 + 2.0, q + 2.0, 0.2) for s in both for q in (1.3, 3.7, 6.1)]), -1, b - 1.0, b - 0.5), union([ball(s * 5.0, -b + 0.45, q + 1.0, 0.36, 10) for s in both for q in (1.3, 3.7, 6.1)])]
    z = h + 0.68
    m += [box([-7.4, 2.4, z], [7.4, 4.9, z + 4.6]) - union([box([x - 0.95, 1.0, q], [x + 0.95, 3.8, q + 1.55]) for x in (-6.2, -3.9, -1.6, 0.7, 3.0) for q in (z + 0.6, z + 2.7)])] + [slabs9((-7.4, 2.4, 7.4, 4.9, 0.1, z + 4.2), (-7.8, 2.0, 7.8, 5.3, 0.1, z + 4.6), (-7.8, 2.0, 7.8, 5.3, 0.1, z + 5.1))]        # pigeonholes
    m += [M.hull_points([(x, y, q) for x in (-1.7, 1.7) for y, q in ((-3.6, z), (0.2, z), (0.2, z + 0.9), (-3.6, z + 0.42))]), box([-0.1, -3.7, z + 0.4], [0.1, 0.2, z + 1.05])]        # the ledger
    m += [box([3.2, -2.2, z], [6.4, 0.6, z + 0.5]), M.hull_points([(x, y, q) for x in (3.4, 6.2) for y, q in ((0.5, z), (-1.4, z + 0.4), (-1.4, z + 0.42), (0.5, z + 3.0), (-1.2, z + 2.2))]) - M.hull_points([(x, y, q) for x in (3.9, 5.7) for y, q in ((-3, z + 0.5), (-3, z + 1.8), (-0.4, z + 0.5), (-0.4, z + 2.0))])]
    m += [cyl_y(-1.6, -0.6, 4.8, z + 0.9, 0.42, 12)]
    m += [rev_z([(0, z), (1.15, z), (1.0, z + 0.5), (0.42, z + 1.0), (0.42, z + 3.2), (0.8, z + 3.6), (1.0, z + 4.2), (0, z + 4.4)], 24).translate([-5.2, -1.6, 0]), M.batch_hull([ball(-5.2, -1.9, z + 3.8, 0.6, 12), ball(-5.2, -2.7, z + 4.2, 0.72, 14)]), M.hull(union([ball(-4.4, -1.6, z + 1.6, 0.45, 10), ball(-4.4, -1.6, z + 3.0, 0.45, 10), ball(-4.9, -1.6, z + 1.0, 0.35, 8)]))]
    m += [rev_z([(0, z + 5.0), (1.2, z + 5.0), (1.2, z + 5.5), (0.42, z + 6.0), (0.8, z + 7.0), (1.0, z + 7.6), (0.7, z + 8.4), (0.7, z + 9.0), (1.7, z + 10.0), (1.9, z + 10.4), (0.8, z + 11.4), (0, z + 11.6)], 28).translate([4.6, 3.6, 0])]
    m += [cyl_y(3.0, 4.4, -3.6, z + 6.6, 1.7, 30), box([-5.3, 3.0, z + 5.0], [-1.9, 4.4, z + 6.4]), cyl_y(2.7, 3.1, -3.6, z + 6.6, 1.35, 28), along_y(stroke([(-3.6, z + 7.5), (-3.6, z + 6.6), (-3.0, z + 6.3)], 0.36), 2.4, 2.75)]
    return union(m)


def scene_interlocking():
    L = ft(40.0)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 1.6
    _place(s, lever_machine(), "Black", (LV_Z, "Red"), x + 20.1, zd)
    x += 40.2 + 1.8
    d = control_desk()
    _place(s, d, "Mistletoe Green", None, x + 17.0, zd)
    b = model_board()
    for part, col in ((b ^ box([-50, -50, -1], [50, 50, MB_Z]), "Black"), (b ^ box([-50, -50, MB_Z], [50, 50, 9]), "Ivory White")):
        F._put(s, col, part.rotate([90, 0, 0]).translate([x + 17.0 - 15.8, 4.62, zd + 14.52]))
    x += 34.0 + 1.8
    _place(s, rodding(), "Cocoa Brown", (RD_Z, "Silver"), x + 20.5, zd, y=7.4)
    _place(s, locking_bed(), "Iron Gray Metallic", (LB_Z, "Gold"), x + 20.5, zd, y=-7.2)
    x += 41.0 + 1.8
    _place(s, telegraph_desk(), "Black Walnut", None, x + 8.0, zd)
    return s


# ================================================================== 3. the water column and turntable parts
WC_Z = 2.4
CP_Z = 5.0
ET_Z = 2.4
RR_Z = 2.0
TC_Z = 17.6


@solid
def water_column():
    """A water column 12 ft high on its skid: flanged base with the valve wheel, fluted standpipe and collar, the swan-neck
    arm with its truss rod, and the drop spout chocked on a timber."""
    z = WC_Z
    m = [_plank_skid(31.0, 13.0, z, plank=2.65)]
    x0 = -7.4
    m += [rev_z([(0, z - 0.01), (5.0, z - 0.01), (5.0, z + 0.9), (3.6, z + 1.4), (3.2, z + 3.4), (3.8, z + 3.9), (3.8, z + 4.7), (2.7, z + 5.3), (2.3, z + 6.6), (2.0, z + 7.4), (1.9, z + 21.6), (2.6, z + 22.4), (2.6, z + 23.2), (2.1, z + 23.8), (2.1, z + 24.6), (0, z + 24.6)], 48).translate([x0, 0, 0])]
    m += [bolt_z(x0 + p[0], p[1], z + 0.89, 0.5, 0.5) for p in (polar(4.3, 45 * k + 22.5) for k in range(8))] + [bolt_z(x0 + p[0], p[1], z + 4.69, 0.36, 0.36) for p in (polar(3.3, 45 * k) for k in range(8))]
    m += [M.batch_hull([ball(x0 + p[0], p[1], z + 8.4, 0.36, 8), ball(x0 + p[0], p[1], z + 21.0, 0.36, 8)]) for p in (polar(1.95, 30 * k) for k in range(12))]
    # arm: rises from the standpipe, carried on a 45-degree web and the shipping post
    A = [(x0, 0, z + 25.0, 2.0), (x0 + 0.6, 0, z + 27.6, 1.95), (x0 + 3.2, 0, z + 29.6, 1.85), (x0 + 7.0, 0, z + 30.2, 1.75), (x0 + 13.0, 0, z + 30.2, 1.65), (x0 + 16.0, 0, z + 29.2, 1.7), (x0 + 17.4, 0, z + 27.0, 1.8), (x0 + 17.6, 0, z + 25.0, 2.0)]
    m.append(chain(A, 32))
    web = poly([(x0 + 1.4, z + 18.0), (x0 + 13.4, z + 29.2), (x0 + 1.4, z + 29.2)]) - poly([(x0 + 3.0, z + 21.6), (x0 + 9.4, z + 27.6), (x0 + 3.0, z + 27.6)])
    m += [along_y(web, -0.6, 0.6), along_y(stroke([(x0 + 13.0, z + 29.2), (x0 + 16.0, z + 26.6)], 1.2), -0.5, 0.5)]
    m += [M.cylinder(0.9, 2.3, 2.3, 32).rotate([0, 90, 0]).translate([x0 + q, 0, z + 30.1]) ^ box([-99, -99, z + 28.0], [99, 99, 99]) for q in (6.4, 11.4)]
    x1 = x0 + 17.6
    m.append(rev_z([(0, z + 9.0), (2.9, z + 9.0), (2.9, z + 9.8), (2.5, z + 10.4), (2.2, z + 17.6), (2.6, z + 18.0), (2.6, z + 18.8), (2.1, z + 19.2), (1.9, z + 24.8), (2.4, z + 25.2), (2.4, z + 26.0), (0, z + 26.0)], 40).translate([x1, 0, 0]))
    m += [M.hull_points([(x1 + dx, dy, q) for q, w in ((z - 0.01, 3.4), (z + 1.2, 3.4)) for dx in (-w, w) for dy in (-w, w)]), box([x1 - 2.1, -2.1, z + 1.1], [x1 + 2.1, 2.1, z + 7.4]), M.batch_hull([box([x1 - 2.1, -2.1, z + 6.6], [x1 + 2.1, 2.1, z + 6.61]), box([x1 - 3.1, -3.1, z + 7.8], [x1 + 3.1, 3.1, z + 9.1])])]
    m += [M.hull_points([(x1 + s * dx, y, q) for y in (-0.6, 0.6) for dx, q in ((2.0, z + 1.1), (4.8, z + 0.0), (5.6, z + 0.0), (2.0, z + 6.0), (2.0, z + 5.2))]) for s in both]
    # the valve wheel beside the base and a drain cock
    m += [cyl_y(-6.4, -2.6, x0, z + 2.9, 0.62, 18), M.hull_points([(x0 + dx, y, q) for dx in (-0.45, 0.45) for y, q in ((-2.8, z - 0.01), (-6.2, z - 0.01), (-6.2, z + 2.6), (-2.8, z + 2.6))]), along_y(circle((x0, z + 2.9), 2.3, 36) - circle((x0, z + 2.9), 1.65, 32) + cs_union([stroke([polar(0, 0, (x0, z + 2.9)), polar(2.0, 60 * k, (x0, z + 2.9))], 0.55) for k in range(6)]) + circle((x0, z + 2.9), 0.9, 18), -6.3, -5.4)]
    m += [rev_z([(0, z + 28.8), (1.1, z + 28.8), (0.7, z + 30.2), (0.7, z + 30.8), (1.15, z + 31.6), (0.9, z + 32.4), (0.2, z + 33.4), (0, z + 33.4)], 24).translate([x0 + 0.4, 0, 0])]
    return union(m)


@solid
def centre_bearing():
    """The turntable's centre bearing: the webbed pedestal casting and its race, then the ring of tapered rollers in their
    cage under the cap."""
    m = [M.cylinder(1.4, 11.4, 11.4, 96), rev_z([(0, 1.3), (10.0, 1.3), (8.6, 2.2), (8.6, 3.6), (9.8, 4.4), (9.8, CP_Z), (0, CP_Z)], 96)]
    m += [bolt_z(*polar(10.6, 22.5 * k + 11), 1.39, 0.55, 0.5) for k in range(16)] + [M.hull_points([(x, y, q) for y in (-0.42, 0.42) for x, q in ((8.0, 1.3), (10.6, 1.3), (9.6, 4.3), (8.0, 4.3))]).rotate([0, 0, 22.5 * k]) for k in range(16)]
    z = CP_Z - 0.02
    m += [rev_z([(0, z), (4.0, z), (4.0, z + 3.0), (0, z + 3.0)], 60)]
    for k in range(16):                                                          # rollers, half sunk in the race so they stand solid
        r = M.batch_hull([cyl_x(4.4, 4.5, 0, z + 0.9, 0.62, 18), cyl_x(8.8, 8.9, 0, z + 1.1, 1.25, 22)]) + cyl_x(8.8, 9.5, 0, z + 1.1, 0.5, 14)
        m.append((r ^ box([0, -9, z], [40, 9, 40])).rotate([0, 0, 22.5 * k]))
    cage = circle((0, 0), 9.75, 96) - circle((0, 0), 9.15, 96)
    m += [ext_z(cage, z, z + 1.7), ext_z(circle((0, 0), 4.5, 60), z, z + 1.7)]
    m += [rev_z([(0, z + 2.4), (4.0, z + 2.4), (5.6, z + 3.9), (5.6, z + 5.1), (4.4, z + 5.8), (2.4, z + 6.2), (2.4, z + 7.6), (0, z + 7.6)], 64)] + [bolt_z(*polar(4.6, 36 * k), z + 5.5, 0.55, 0.6) for k in range(10)]
    m += [M.hull_points([(x, y, q) for y in (-0.4, 0.4) for x, q in ((2.2, z + 5.6), (4.0, z + 5.6), (2.2, z + 7.4))]).rotate([0, 0, 36 * k + 18]) for k in range(10)]
    ring = along_y(circle((0, z + 9.2), 1.7, 28) - circle((0, z + 9.2), 0.95, 22), -0.6, 0.6)                              # the lifting eye
    m += [ring, M.batch_hull([ext_z(rrect(-1.6, -0.6, 1.6, 0.6, 0.2), z + 7.5, z + 7.51), ext_z(rrect(-1.2, -0.6, 1.2, 0.6, 0.2), z + 8.2, z + 8.21)])]
    return union(m)


def _end_truck(motor):
    """One of the turntable's end trucks on its skid: two flanged wheels in a riveted frame with bearing boxes and the seat
    for the girders; the driven one has its motor and gear case on top."""
    z = ET_Z
    m = [_plank_skid(28.0, 11.5, z, plank=2.7)]
    R, zc = 4.4, z + 5.6
    wx = (-7.0, 7.0)
    for x in wx:
        m += [cyl_y(-1.4, 1.4, x, zc, R, 56), cyl_y(-2.0, -1.2, x, zc, R + 0.9, 56), cyl_y(1.2, 2.0, x, zc, R + 0.9, 56)]
        m.append(M.hull_points([(x + dx, y, q) for y in (-2.0, 2.0) for dx, q in ((-4.6, z - 0.01), (4.6, z - 0.01), (4.0, z + 1.7), (-4.0, z + 1.7))]))
    frame = poly([(-12.6, zc - 1.6), (-11.4, zc - 2.8), (-9.4, zc - 2.8), (-4.6, zc - 0.9), (4.6, zc - 0.9), (9.4, zc - 2.8), (11.4, zc - 2.8), (12.6, zc - 1.6), (12.6, zc + 2.0), (9.6, zc + 4.4), (-9.6, zc + 4.4), (-12.6, zc + 2.0)])
    for s in both:
        m.append(along_y(frame, *sorted((s * 2.6, s * 3.6))))
        m.append(along_y(poly([(-1.6, z - 0.01), (1.6, z - 0.01), (1.6, zc), (-1.6, zc)]) + poly([(-11.6, z - 0.01), (-9.0, z - 0.01), (-9.0, zc), (-11.6, zc)]) + poly([(9.0, z - 0.01), (11.6, z - 0.01), (11.6, zc), (9.0, zc)]), *sorted((s * 2.7, s * 3.5))))
        rim = frame - frame.offset(-0.62, JoinType.Miter)
        m.append(along_y(rim, *sorted((s * 3.5, s * 4.05))))
        m += [M.batch_hull([along_y(rrect(x - 1.9, zc - 2.0, x + 1.9, zc + 1.9, 0.4), *sorted((s * 3.5, s * 3.6))), along_y(rrect(x - 1.5, zc - 0.7, x + 1.5, zc + 1.5, 0.4), *sorted((s * 4.9, s * 5.0)))]) for x in wx]
        m += [cyl_y(*sorted((s * 4.9, s * 5.4)), x, zc + 0.4, 0.85, 20) for x in wx] + [cyl_y(*sorted((s * 3.5, s * 3.9)), x, q, 0.32, 8) for x in np.arange(-3.6, 3.7, 1.44) for q in (zc + 0.4, zc + 2.4)]
    m += [M.hull_points([(x, y, q) for y in (-2.7, 2.7) for x, q in ((-2.0, zc - 0.9), (2.0, zc - 0.9), (2.0, zc + 4.4), (-2.0, zc + 4.4))]), box([-2.0, -2.7, z - 0.01], [2.0, 2.7, zc])]
    m += [slabs9((-9.6, -3.6, 9.6, 3.6, 0.2, zc + 3.9), (-9.6, -4.4, 9.6, 4.4, 0.2, zc + 4.7), (-9.6, -4.4, 9.6, 4.4, 0.2, zc + 5.4)) ^ box([-50, -50, zc + 3.9], [50, 50, 90])]
    m += [M.hull_points([(s * x, y, q) for y in (-2.7, 2.7) for x, q in ((1.9, zc + 0.4), (1.9, zc + 4.4), (6.6, zc + 4.4))]) - union([cyl_y(-9, 9, x, zc, R + 1.25, 48) for x in wx]) for s in both]
    top = zc + 5.38
    if motor:
        m += [slabs9((-7.6, -3.2, 7.4, 3.2, 0.3, top - 0.01), (-7.6, -3.2, 7.4, 3.2, 0.3, top + 0.7))]
        m += [cyl_x(-6.6, 0.6, 0, top + 3.6, 2.9, 44), M.hull_points([(x, y, q) for x in (-6.2, 0.2) for y, q in ((-2.9, top + 0.6), (2.9, top + 0.6), (2.3, top + 1.9), (-2.3, top + 1.9))])]
        m += [M.batch_hull([cyl_x(-6.0, -0.2, 2.75 * math.cos(math.radians(a)), top + 3.6 + 2.75 * math.sin(math.radians(a)), 0.36, 6)]) for a in range(-30, 211, 20)]
        m += [cyl_x(-7.2, -6.5, 0, top + 3.6, 2.3, 36), box([-4.4, -1.4, top + 5.6], [-1.4, 1.4, top + 7.4]), cyl_x(0.5, 2.6, 0, top + 3.6, 0.9, 20), M.hull_points([(x, y, q) for x in (0.5, 2.6) for y, q in ((-0.8, top + 0.6), (0.8, top + 0.6), (0.6, top + 3.2), (-0.6, top + 3.2))])]
        m += [slabs9((2.4, -2.6, 7.0, 2.6, 0.4, top + 0.6), (2.4, -2.6, 7.0, 2.6, 0.4, top + 5.4), (3.0, -2.0, 6.4, 2.0, 0.4, top + 6.6)), slabs9((2.1, -2.9, 7.3, 2.9, 0.4, top + 3.0), (2.1, -2.9, 7.3, 2.9, 0.4, top + 3.6)), M.cylinder(0.9, 0.7, 0.5, 16).translate([4.7, 0, top + 6.5])]
    else:
        m += [slabs9((-8.6, -3.4, -2.6, 3.4, 0.2, top - 0.01), (-8.6, -3.4, -2.6, 3.4, 0.2, top + 0.9)), slabs9((2.6, -3.4, 8.6, 3.4, 0.2, top - 0.01), (2.6, -3.4, 8.6, 3.4, 0.2, top + 0.9))] + [bolt_z(x, y, top + 0.89, 0.55, 0.55) for x in (-7.6, -3.6, 3.6, 7.6) for y in (-2.4, 0, 2.4)]
    return union(m)


@solid
def end_truck():
    """An end truck."""
    return _end_truck(False)


@solid
def drive_truck():
    """The driven end truck, with its motor and gear case."""
    return _end_truck(True)


@solid
def ring_rail():
    """Lengths of ring rail for the pit, bent to the circle, nested on their timbers with tie plates, joint bars and a keg of
    spikes."""
    m = []
    C = (0.0, 68.0)
    arc = lambda r, a0, a1: [polar(r, 270 + q, C) for q in np.linspace(a0, a1, 25)]
    for a in (-13.5, -4.5, 4.5, 13.5):
        m.append(box([-1.4, -7.0, 0], [1.4, 7.4, RR_Z]).rotate([0, 0, a]).translate([68.0 * math.sin(math.radians(a)), 68.0 * (1 - math.cos(math.radians(a))), 0]))
    m += [ext_z(stroke(arc(r, -16.0, 16.0), 1.6), 0, 0.8) for r in (62.6, 73.4)]
    z = RR_Z - 0.01
    for i, r in enumerate((63.8, 66.4, 69.0, 71.6)):
        d = 0.35 * (i % 2)
        foot = stroke(arc(r, -16.6 + d, 16.6 - d), 1.9)
        m += [ext_z(foot, z, z + 0.42), ext_z(stroke(arc(r, -16.6 + d, 16.6 - d), 0.62), z + 0.3, z + 1.9)]
        hd = lambda w: stroke(arc(r, -16.6 + d, 16.6 - d), w)
        m += [ext_z(hd(0.85), z + 1.45, z + 1.6), ext_z(hd(1.05), z + 1.55, z + 2.3)]
        for a in (-15.4, 15.2):
            m += [ext_z(stroke(arc(r, a - 0.9, a + 0.9), 1.25), z + 0.35, z + 1.5)]
    under = [ext_z(stroke(arc(r, -16.9, 16.9), 2.3), 0, RR_Z) for r in (63.8, 66.4, 69.0, 71.6)]
    m += under
    return union(m)


@solid
def turntable_cab():
    """The operator's cab off the bridge: matchboard sides, sash windows all round, a panelled door with its step and grab
    irons, then the arched roof with its vent, bell and smoke jack."""
    h = TC_Z
    a, b = 7.6, 6.4
    m = [box([-a - 1.2, s * 4.4 - 1.0, 0], [a + 1.2, s * 4.4 + 1.0, 1.6]) for s in both] + [box([-a, -b, 0], [a, b, 1.6]), box([-a - 0.4, -b - 0.4, 1.5], [a + 0.4, b + 0.4, 2.3])]
    walls = box([-a, -b, 2.2], [a, b, h - 0.6]) - box([-a + 1.3, -b + 1.3, 3.0], [a - 1.3, b - 1.3, h - 1.3])
    grooves = [box([x, -20, 2.6], [x + 0.2, 20, 8.6]) for x in np.arange(-a + 0.9, a - 0.4, 0.95)]
    gy = [box([-20, y, 2.6], [20, y + 0.2, 8.6]) for y in np.arange(-b + 0.9, b - 0.4, 0.95)]
    skin = box([-a + 0.22, -b + 0.22, 0], [a - 0.22, b - 0.22, 50])
    walls -= (union(grooves) + union(gy)) - skin
    win = lambda c, w: rrect(c - w / 2, 9.4, c + w / 2, 15.0, 0.15)
    door = rrect(1.6, 2.3, 5.6, 15.2, 0.15)
    walls -= along_y(win(-3.2, 5.4), -20, 0) + along_y(cs_union([win(-3.6, 5.0), win(3.6, 5.0)]), 0, 20) + along_x(cs_union([win(-2.9, 4.2), win(2.9, 4.2)]), -20, 20) - along_y(door.offset(0.4, JoinType.Miter), -20, 0)
    walls -= along_y(rrect(2.3, 9.8, 4.9, 14.4, 0.1), -20, 0)
    m.append(walls)

    def sash(c, w):
        o = win(c, w)
        return (o.offset(0.55, JoinType.Miter) - o, cs_union([CS.square((0.62, 6)).translate((c - 0.31, 9.2)), CS.square((w, 0.62)).translate((c - w / 2, 11.9))]) ^ o.offset(0.1, JoinType.Miter), CS.square((w + 1.7, 0.6)).translate((c - w / 2 - 0.85, 8.6)))
    for (c, w), f in (((-3.2, 5.4), lambda q, d0, d1: along_y(q, -b - d1, -b - d0)), ((-3.6, 5.0), lambda q, d0, d1: along_y(q, b + d0, b + d1)), ((3.6, 5.0), lambda q, d0, d1: along_y(q, b + d0, b + d1)),
                      ((-2.9, 4.2), lambda q, d0, d1: along_x(q, a + d0, a + d1)), ((2.9, 4.2), lambda q, d0, d1: along_x(q, a + d0, a + d1)), ((-2.9, 4.2), lambda q, d0, d1: along_x(q, -a - d1, -a - d0)), ((2.9, 4.2), lambda q, d0, d1: along_x(q, -a - d1, -a - d0))):
        fr, bars, sill = sash(c, w)
        m += [f(fr, -0.1, 0.42), f(bars, -0.9, 0.05), f(sill, -0.1, 0.75)]
    m += [along_y(door - door.offset(-0.55, JoinType.Miter), -b - 0.42, -b + 0.1), along_y(cs_union([rrect(2.5, 3.2, 4.7, 5.6, 0.1), rrect(2.5, 6.3, 4.7, 8.7, 0.1)]), -b - 0.36, -b + 0.1), along_y(cs_union([CS.square((0.6, 5)).translate((3.3, 9.6)), rrect(1.7, 2.3, 2.2, 15.2, 0.1)]), -b - 0.0, -b + 0.9), ball(5.0, -b - 0.45, 8.0, 0.4, 10)]
    m += [box([1.4, -b - 2.4, 0], [5.8, -b - 0.3, 1.5])] + [M.batch_hull([box([x - 0.3, -b - 1.0, 4.4], [x + 0.3, -b - 0.6, 11.6]), box([x - 0.3, -b, 3.8], [x + 0.3, -b + 0.1, 12.2])]) - box([x - 1, -b - 0.55, 5.6], [x + 1, -b - 0.02, 11.0]) for x in (0.7, 6.5)]
    m.append(slabs9((-a, -b, a, b, 0.1, h - 1.9), (-a - 1.3, -b - 1.3, a + 1.3, b + 1.3, 0.1, h - 0.6), (-a - 1.3, -b - 1.3, a + 1.3, b + 1.3, 0.1, h)) - box([-a + 1.3, -b + 1.3, 0], [a - 1.3, b - 1.3, h - 1.3]))
    z = h - 0.02
    W = b + 1.5
    arch = [(-W, z), (W, z)] + [(W * math.cos(t), z + 0.5 + 3.4 * math.sin(t)) for t in np.linspace(0, math.pi, 30)]
    m += [along_x(poly(arch), -a - 1.5, a + 1.5)] + [along_x(poly([(-W - 0.2, z), (W + 0.2, z)] + [((W + 0.2) * math.cos(t), z + 0.5 + 3.75 * math.sin(t)) for t in np.linspace(0, math.pi, 30)]), x - 0.3, x + 0.3) for x in np.linspace(-a - 1.2, a + 1.2, 7)]
    hol = M.hull_points([(x, y, q) for x in (-a + 1.3, a - 1.3) for y, q in ((-b + 1.3, h - 2.0), (b - 1.3, h - 2.0), (-b + 1.3, h - 1.3), (b - 1.3, h - 1.3), (-0.6, h + 2.8), (0.6, h + 2.8))])   # (the ceiling slopes in, so nothing spans the room)
    m = [union(m) - hol]
    m += [box([-3.4, -1.7, z + 3.2], [1.0, 1.7, z + 5.6]), slabs9((-3.4, -1.7, 1.0, 1.7, 0.1, z + 5.2), (-4.0, -2.3, 1.6, 2.3, 0.1, z + 5.8), (-4.0, -2.3, 1.6, 2.3, 0.1, z + 6.2), (-3.4, -0.4, 1.0, 0.4, 0.1, z + 7.2))]
    m += [rev_z([(0, z + 1.6), (0.9, z + 1.6), (0.9, z + 7.6), (1.7, z + 8.4), (1.7, z + 8.8), (0.3, z + 9.8), (0, z + 9.8)], 26).translate([5.2, 2.6, 0]), rev_z([(0, z + 1.4), (0.8, z + 1.4), (0.8, z + 4.0), (2.0, z + 5.2), (2.0, z + 5.6), (1.2, z + 6.6), (0.36, z + 7.0), (0, z + 7.4)], 28).translate([5.4, -2.8, 0])]
    return union(m)


def scene_turntable():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 14.0
    _place(s, water_column(), "Cocoa Brown", (WC_Z, "Iron Gray Metallic"), x + 15.5, zd)
    x += 31.0 + 4.0
    _place(s, centre_bearing(), "Iron Gray Metallic", (CP_Z, "Silver"), x + 11.4, zd)
    x += 22.8 + 4.0
    _place(s, turntable_cab(), "Dark Red", (TC_Z, "Black"), x + 9.2, zd, y=1.0)
    x += 18.4 + 4.0
    _place(s, end_truck(), "Cocoa Brown", (ET_Z, "Black"), x + 14.0, zd, y=7.4)
    _place(s, drive_truck(), "Cocoa Brown", (ET_Z, "Black"), x + 14.0, zd, y=-7.0)
    x += 28.0 + 4.0
    _place(s, ring_rail(), "Cocoa Brown", (RR_Z, "Silver"), x + 21.4, zd, y=-0.5)
    return s


SCENES = {"signals": scene_signals, "interlocking": scene_interlocking, "turntable": scene_turntable}
