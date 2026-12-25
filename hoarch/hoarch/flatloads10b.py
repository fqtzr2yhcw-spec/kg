"""Flatcar loads: heavy equipment and construction (LOADS_HEAVY.md): what comes off a big bulldozer so that it can ride a
flatcar: the U-blade on its timbers, both track assemblies, the ripper with its shanks pulled, and the push arms. Made for the
0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Generic equipment: no maker's name, model number or mark."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, keel, solid
from .flatloads3b import cyl_y
from .flatloads5b import _plank_skid, polar
from .flatloads10 import binder, chain_flat, over_chain
from .locoengine import bolt_z, cyl_x, ext_z, rrect

# ================================================================== the U-blade, 21 ft wide
BL_Z = 3.0                   # timbers brown, then the blade yellow
BL_R = 24.6                  # the face's curve, and as it happens the blade's height: 7 ft
BL_MID, BL_WING, BL_ANG = 38.0, 17.5, 25.0


def _face(n=15, off=0.0, t0=125.0, t1=65.0):
    """The blade face's curve [(f, z)] from the cutting edge up, f forward; ``off`` moves it back off the face."""
    pts, th = [], np.radians(np.linspace(t0, t1, n))
    for a in th:
        f, z = BL_R * (math.sin(a) - math.sin(th[0])), BL_R * (math.cos(a) - math.cos(th[0]))
        pts.append((-f - off * math.sin(a), z + off * math.cos(a) * 0.0))
    return pts


@solid
def dozer_blade():
    """The blade standing on its cutting edge: the curved face in three panels, the wings turned forward 25 degrees, bolted
    cutting edge and end bits, the slotted spill guard, box stiffeners and ribs up the back, push arm and tilt cylinder ears,
    lifting eyes. x runs along the car; the face looks toward -y."""
    fc = _face()
    z0 = BL_Z
    H = fc[-1][1]
    at = lambda z: float(np.interp(z, [p[1] for p in fc], [p[0] for p in fc]))
    shell = poly(fc + [(f - 1.25, z) for f, z in fc[::-1]])
    # box stiffeners along the back, undersides at 45 degrees
    low = poly([(-0.6, 0.0), (-9.4, 0.0), (-9.4, 4.6), (at(8.2) - 0.8, 8.2), (at(4.0) - 0.4, 4.0)])
    mid = poly([(at(9.6) - 0.6, 9.6), (-9.0, 9.6 + (9.0 + at(9.6) - 0.6)), (-9.0, 15.6), (at(17.2) - 0.6, 17.2)])
    top = poly([(at(17.4) - 0.6, 17.4), (-7.0, 17.4 + (7.0 + at(17.4) - 0.6)), (-7.0, H), (at(H) - 0.3, H)])
    prof = cs_union([shell, low, mid, top])
    rib = poly([(-1.0, 0.0), (-8.2, 0.0), (-8.2, 16.0), (-6.4, H - 0.4), (at(H) - 0.5, H - 0.4)] + [(at(z) - 0.5, z) for z in (20, 16, 12, 8, 4)])
    edge = poly([(f + 0.55, z) for f, z in fc[:4]] + [(f - 0.3, z) for f, z in fc[:4][::-1]])
    zb = [fc[1][1] + 0.35, fc[2][1] + 0.3]

    def panel(L0, L1, ribs, bolts, bit=None):
        """A length of blade along y from L0 to L1 in (f, y, z)."""
        q = [along_y(prof, L0, L1), along_y(edge, L0, L1)]
        q += [along_y(rib, y - 0.5, y + 0.5) for y in ribs]
        for y in bolts:
            for zq in zb[:1]:
                q.append(M.sphere(0.42, 12).translate([at(zq) + 0.62, y, zq]))
        q += [along_y(poly([(f + 0.22, z) for f, z in fc[4:-1]] + [(f - 0.3, z) for f, z in fc[4:-1][::-1]]), y - 0.22, y + 0.22) for y in ribs if L0 + 2 < y < L1 - 2]
        return union(q)
    a = BL_ANG
    n = (math.sin(math.radians(a / 2)), math.cos(math.radians(a / 2)))
    mid_p = panel(-BL_MID / 2 - 6, BL_MID / 2 + 6, (-16.4, -10.6, -8.2, 0.0, 8.2, 10.6, 16.4), np.linspace(-17.4, 17.4, 13))
    for s in (-1, 1):                                                     # keep the side of the mitre plane towards the middle
        mid_p = mid_p.translate([0, -s * BL_MID / 2, 0]).trim_by_plane((-n[0], -s * n[1], 0.0), 0.0).translate([0, s * BL_MID / 2, 0])
    parts = [mid_p]
    wing = panel(-6.0, BL_WING, (4.4, 12.2), np.linspace(1.8, BL_WING - 4.2, 5))
    ends = [along_y(cs_union([poly(fc + [(-6.6, H), (-9.0, 15.6), (-9.4, 4.6), (-9.4, 0.0)])]), BL_WING - 1.0, BL_WING)]
    ends += [along_y(poly([(f + 0.95, z) for f, z in fc[:5]] + [(f - 0.3, z) for f, z in fc[:5][::-1]]), BL_WING - 3.8, BL_WING + 0.35)]       # end bit
    ends += [M.sphere(0.42, 12).translate([at(z) + 0.98, BL_WING - 1.9 + dy, z]) for z in (zb[0], fc[3][1]) for dy in (-0.9, 0.9)]
    wing = union([wing] + ends)
    wing = wing.trim_by_plane((-n[0], n[1], 0.0), 0.0)
    for s in (-1, 1):
        w = wing if s > 0 else wing.mirror([0, 1, 0])
        parts.append(w.rotate([0, 0, -s * a]).translate([0, s * BL_MID / 2, 0]))
    # the spill guard over the middle panel, carried on up the face's curve
    g0, dirn = fc[-1], (math.cos(math.radians(65.0)), math.sin(math.radians(65.0)))
    gy = lambda u, v: (g0[0] + dirn[0] * u + v, g0[1] + dirn[1] * u)
    g = along_y(poly([gy(-0.6, 0), gy(3.6, 0), gy(3.6, -0.95), gy(-0.6, -0.95)]), -17.0, 17.0)
    g -= union([along_y(poly([gy(0.7, 1), gy(2.3, 1), gy(2.3, -2), gy(0.7, -2)]), y - 1.35, y + 1.35) for y in np.linspace(-14.4, 14.4, 9)])
    parts.append(g)
    parts += [along_y(poly([gy(-0.5, -0.5), gy(3.0, -0.5), (g0[0] - 4.4, H - 0.05), (g0[0] - 1.0, H - 0.6)]), y - 0.45, y + 0.45) for y in (-16.2, -9.0, 0.0, 9.0, 16.2)]
    # ears: push arms low, tilt cylinders at the middle box, lifting eyes on top
    for s in (-1, 1):
        for y in (14.6, 18.0):
            parts.append(along_y(CS.hull(cs_union([circle((-11.4, 2.6), 1.7, 28), CS.square((1.0, 4.6)).translate((-9.6, 0.0)), CS.square((2.4, 0.3)).translate((-11.8, 0.0))])) - circle((-11.5, 2.7), 0.75, 20), *sorted((s * y - 0.55, s * y + 0.55))))
        for y in (8.2, 10.6):
            parts.append(along_y(CS.hull(cs_union([circle((-10.5, 15.2), 1.15, 24), poly([(-8.0, 12.0), (-8.0, 16.2), (-8.2, 16.2), (-8.2, 12.0)])])) - circle((-10.6, 15.3), 0.5, 16), *sorted((s * y - 0.5, s * y + 0.5))))
        parts.append(along_y(CS.hull(cs_union([circle((-5.0, H + 1.5), 1.2, 24), CS.square((3.8, 0.2)).translate((-6.9, H - 0.1))])) - circle((-5.0, H + 1.5), 0.55, 18), s * 13.0 - 0.6, s * 13.0 + 0.6))
    blade = union(parts).translate([0, 0, z0])
    # the timbers it stands on, tied by a sill board front and back
    m = [blade]
    for y, f0, f1 in ((-32.6, 8.2, -8.0), (-24.0, 5.0, -11.0), (-14.8, 2.4, -13.2), (-5.0, 2.4, -13.2), (5.0, 2.4, -13.2), (14.8, 2.4, -13.2), (24.0, 5.0, -11.0), (32.6, 8.2, -8.0)):
        m.append(box([f1, y - 1.5, 0], [f0, y + 1.5, z0]))
    m += [box([-7.2, -34.1, 0], [-4.6, 34.1, 1.5])]
    m = union(m)
    return m.rotate([0, 0, -90])                                           # f forward becomes -y


# ================================================================== the track assemblies, printed on their sides
TK_R, TK_S, TK_N = 6.35, 36.4, 44
TK_IN = 5.25                 # inside of the link chain, where the rollers run


def _stadium(r, seg=64):
    return CS.hull(cs_union([circle((-TK_S / 2, 0), r, seg), circle((TK_S / 2, 0), r, seg)]))


def _along(d):
    """The point a distance d round the pitch line, and the outward direction there (degrees)."""
    per = 2 * TK_S + 2 * math.pi * TK_R
    d = d % per
    if d < TK_S:
        return -TK_S / 2 + d, -TK_R, -90.0
    d -= TK_S
    if d < math.pi * TK_R:
        a = -90.0 + math.degrees(d / TK_R)
        return TK_S / 2 + TK_R * math.cos(math.radians(a)), TK_R * math.sin(math.radians(a)), a
    d -= math.pi * TK_R
    if d < TK_S:
        return TK_S / 2 - d, TK_R, 90.0
    d -= TK_S
    a = 90.0 + math.degrees(d / TK_R)
    return -TK_S / 2 + TK_R * math.cos(math.radians(a)), TK_R * math.sin(math.radians(a)), a


@solid
def track_chain():
    """One track, 14 ft 6 in long, printed on its inner side: forty-four shoes with their grousers on the link chain, the pin
    bosses standing out on the links. The roller frame drops into it."""
    per = 2 * TK_S + 2 * math.pi * TK_R
    p = per / TK_N
    m = [ext_z(_stadium(TK_R + 1.0) - _stadium(TK_IN), 0, 4.6)]
    for k in range(TK_N):
        x, y, a = _along((k + 0.5) * p)
        sh = [ext_z(cs_union([CS.square((0.75, p - 0.24)).translate((0.85, -(p - 0.24) / 2)), poly([(1.5, -p / 2 + 0.12), (2.55, -p / 2 + 0.2), (2.55, -p / 2 + 0.62), (1.5, -p / 2 + 0.95)])]), 0, 7.4)]
        sh.append(ext_z(cs_union([circle((-0.05, -p * 0.28), 0.62, 16), circle((-0.05, p * 0.28), 0.62, 16)]), 0, 5.1))
        m.append(union(sh).rotate([0, 0, a]).translate([x, y, 0]))
    return union(m)


@solid
def roller_frame():
    """The track's roller frame, printed on its inner side: idler in front and sprocket behind, seven rollers and their guard, two
    carrier rollers, the recoil spring's housing and the pivot shaft's cap. It fits inside the track, flush on the inner side."""
    r = TK_IN - 0.13
    m = [ext_z(_stadium(r), 0, 1.0)]
    x1 = TK_S / 2
    # idler
    m += [ext_z(circle((x1, 0), r, 72), 0, 4.2), ext_z(circle((x1, 0), r, 72) - circle((x1, 0), r - 0.9, 64), 0, 4.9), ext_z(circle((x1, 0), 2.0, 40), 0, 5.4), ext_z(circle((x1, 0), 1.1, 24), 0, 6.0)]
    m += [ext_z(CS.square((r - 1.2, 0.7)).translate((1.0, -0.35)).rotate(a).translate((x1, 0)), 0, 4.7) for a in range(0, 360, 60)]
    # sprocket: bolted segments and the final drive's cover
    t = cs_union([circle((-x1, 0), r - 0.95, 72)] + [poly([(r - 1.2, -0.62), (r - 0.05, -0.3), (r - 0.05, 0.3), (r - 1.2, 0.62)]).rotate(a).translate((-x1, 0)) for a in np.arange(0, 360, 360 / 13)])
    m += [ext_z(t, 0, 4.6), ext_z(circle((-x1, 0), 3.0, 56), 0, 5.8), M.hull(ext_z(circle((-x1, 0), 2.5, 48), 5.7, 6.3) + ext_z(circle((-x1, 0), 1.7, 40), 6.3, 6.9))]
    m += [bolt_z(-x1 + polar(3.55, a)[0], polar(3.55, a)[1], 4.6, 0.3, 0.35) for a in np.arange(0, 360, 360 / 13)] + [bolt_z(-x1 + polar(2.75, a)[0], polar(2.75, a)[1], 5.8, 0.22, 0.3) for a in range(0, 360, 36)]
    # the frame, its spring housing and ribs
    fr = poly([(-x1 + 4.6, -2.2), (x1 - 4.8, -2.2), (x1 - 1.0, -1.1), (x1 - 1.0, 1.1), (x1 - 5.2, 1.9), (2.0, 2.4), (-x1 + 6.6, 2.4), (-x1 + 4.6, 1.2)])
    m += [ext_z(fr, 0, 4.9), ext_z(fr.offset(-0.5, JoinType.Miter), 0, 5.2)]
    m += [ext_z(rrect(1.6, -0.9, 12.2, 1.6, 0.6), 0, 6.0), ext_z(rrect(12.0, -0.45, 15.4, 1.15, 0.3), 0, 5.7)] + [ext_z(rrect(q, -1.2, q + 0.6, 1.9, 0.2), 0, 6.2) for q in (2.2, 6.6, 11.0)]
    m += [ext_z(circle((-5.6, 0.1), 2.2, 44), 0, 5.9), ext_z(circle((-5.6, 0.1), 1.3, 32), 0, 6.5)] + [bolt_z(-5.6 + polar(1.75, a)[0], 0.1 + polar(1.75, a)[1], 5.9, 0.24, 0.3) for a in range(0, 360, 60)]
    # rollers along the bottom, behind their guard
    xs = np.linspace(-x1 + 6.4, x1 - 6.4, 7)
    m += [ext_z(circle((x, -r + 1.55), 1.5, 32), 0, 4.4) for x in xs] + [ext_z(circle((x, -r + 1.7), 0.75, 20), 0, 5.7) for x in xs]
    gd = poly([(xs[0] - 2.0, -2.0), (xs[-1] + 2.0, -2.0), (xs[-1] + 2.0, -3.6), (xs[-1] + 1.2, -4.0), (xs[0] - 1.2, -4.0), (xs[0] - 2.0, -3.6)])
    m += [ext_z(gd, 0, 5.2)] + [bolt_z(x, -2.75, 5.2, 0.24, 0.3) for x in (xs[:-1] + xs[1:]) / 2]
    # carrier rollers on their brackets
    for x in (-6.4, 6.0):
        m += [ext_z(circle((x, r - 1.25), 1.2, 28), 0, 4.4), ext_z(circle((x, r - 1.25), 0.6, 18), 0, 5.4), ext_z(rrect(x - 0.8, 1.6, x + 0.8, r - 1.4, 0.2), 0, 3.9)]
    return union(m) ^ ext_z(cs_union([_stadium(r)]), -1, 20)


TS_Z = 2.4
TS_Y = 8.0


@solid
def roller_frame_right():
    """The other track's roller frame, the mirror image: both sprockets are at the tractor's rear."""
    return roller_frame().mirror([1, 0, 0])


@solid
def track_skid():
    """The timbers both tracks stand on: cross timbers under two runners, cleats either side of each track and chocks cut to its curve."""
    m = [box([x - 1.4, -15.0, 0], [x + 1.4, 15.0, 1.5]) for x in (-24.4, -12.2, 0.0, 12.2, 24.4)]
    ro = TK_R + 2.55 + 0.15
    for s in (-1, 1):
        y = s * TS_Y
        m.append(box([-26.0, y - 4.7, 0.0], [26.0, y + 4.7, TS_Z]))
        m += [box([-19.0, *sorted((y + e * 4.0, y + e * 4.7))[:1], TS_Z - 0.01], [19.0, sorted((y + e * 4.0, y + e * 4.7))[1], TS_Z + 1.2]) for e in (-1, 1)]
        for e in (-1, 1):
            ch = along_y(poly([(e * 19.6, TS_Z - 0.01), (e * 26.0, TS_Z - 0.01), (e * 26.0, TS_Z + 2.6)][::e]) if e > 0 else poly([(-19.6, TS_Z - 0.01), (-26.0, TS_Z + 2.6), (-26.0, TS_Z - 0.01)]), y - 3.4, y + 3.4)
            m.append(ch - cyl_y(y - 9, y + 9, e * TK_S / 2, TS_Z + ro - 0.15, ro, 72))
    return union(m) - union([box([x - 0.12, -20, TS_Z - 0.25], [x + 0.12, 20, TS_Z + 0.01]) for x in np.arange(-17.1, 18, 5.7)])


@solid
def track_over_chain():
    """The chain over both tracks."""
    return over_chain(25.2, TS_Z + 2 * (TK_R + 2.55) + 0.75, 31.6)


# ================================================================== the ripper, its shanks pulled
RP_Z = 2.2


def _shank_cs():
    """A ripper shank's outline, 8 ft long: straight bar with pin holes, the curved point and its tooth."""
    pts = [(0.0, -1.9), (15.5, -1.9)]
    c, R = (15.5, 9.4), 11.3
    out = [(c[0] + R * math.sin(math.radians(a)), c[1] - R * math.cos(math.radians(a))) for a in range(0, 47, 6)]
    inn = [(15.5 + 7.5 * math.sin(math.radians(a)), 9.4 - 7.5 * math.cos(math.radians(a))) for a in range(0, 41, 6)][::-1]
    tip = (out[-1][0] + 2.9, out[-1][1] + 3.9)
    sh = poly(pts + out + [tip, (inn[0][0] + 0.7, inn[0][1] + 0.3)] + inn + [(0.0, 1.9)])
    return sh - cs_union([circle((x, 0), 0.6, 18) for x in (2.2, 5.4, 8.6)])


@solid
def ripper():
    """A three-shank ripper on its skid: the tool beam with its three pockets, the parallel links and lift cylinders back to the
    mounting bracket, and the shanks pulled and laid nested in front."""
    z = RP_Z
    m = [_plank_skid(33.0, 32.0, z, plank=2.75)]
    # the beam with pockets
    y0, y1 = 0.6, 5.8
    bm = [box([-15.0, y0, z - 0.01], [15.0, y1, z + 5.4])] + [ext_z(rrect(x - 2.0, y0 - 0.9, x + 2.0, y1 + 0.9, 0.3), z - 0.01, z + 6.3) for x in (-11.6, 0.0, 11.6)]
    bm = union(bm) - union([box([x - 0.85, y0 + 0.5, z + 1.2], [x + 0.85, y1 - 0.5, z + 9]) for x in (-11.6, 0, 11.6)])
    m += [bm] + [cyl_y(y0 - 1.5, y0, x, z + 3.4, 0.8, 18) + box([x - 0.57, y0 - 1.5, z - 0.01], [x + 0.57, y0, z + 3.4]) for x in (-11.6, 0.0, 11.6)]
    # links and cylinders back to the bracket
    for s in (-1, 1):
        for x, w in ((8.2, 1.3), (4.2, 1.3)):
            m.append(along_x(CS.hull(cs_union([circle((5.6, z + 3.2), 2.1, 28), circle((13.2, z + 2.6), 1.9, 28), CS.square((9.6, 0.1)).translate((4.6, z - 0.01))])), s * x - w / 2, s * x + w / 2))
            m.append(cyl_x(s * x - 1.05, s * x + 1.05, 13.2, z + 2.6, 0.9, 20))
        m += [cyl_y(6.6, 11.0, s * 6.2, z + 5.0, 1.05, 24), box([s * 6.2 - 0.75, 6.6, z - 0.01], [s * 6.2 + 0.75, 13.2, z + 4.6]), cyl_y(10.9, 13.6, s * 6.2, z + 5.0, 0.6, 18), cyl_y(10.6, 11.2, s * 6.2, z + 5.0, 1.25, 24)]
    m += [box([-10.6, 13.4, z - 0.01], [10.6, 15.2, z + 5.6])] + [box([x - 0.5, 12.2, z - 0.01], [x + 0.5, 13.6, z + 5.6]) for x in (-10.1, -2.4, 2.4, 10.1)]
    m += [bolt_z(x, 14.3, z + 5.6, 0.36, 0.4) for x in np.linspace(-9.4, 9.4, 8)]
    # three shanks nested on their sides, on two laths
    sh = _shank_cs()
    for k in range(3):
        m.append(ext_z(sh.translate((-14.8, -13.0 + 4.5 * k)), z - 0.01, z + 1.9) ^ box([-16.4, -15.9, 0], [16.4, 0.4, 40]))
    m += [box([x - 0.5, -15.6, z - 0.01], [x + 0.5, -1.4, z + 2.25]) for x in (-12.6, 1.6)]
    return union(m)


# ================================================================== push arms and tilt cylinder
PA_Z = 2.0


@solid
def push_arms():
    """The two push arms, 17 ft long, side by side on their skid: box beams with the blade ends' eyes, the ball caps that go on the
    track frame trunnions, stiffener plates, under two steel bands."""
    z = PA_Z
    m = [_plank_skid(62.0, 10.2, z, plank=3.1)]
    for y, d in ((-2.55, 1), (2.55, -1)):
        bar = poly([(-24.5, 0), (24.8, 0), (24.8, 3.4), (18.0, 4.3), (-16.0, 4.3), (-24.5, 3.2)])
        q = [along_y(bar, -1.55, 1.55), along_y(bar.offset(-0.7, JoinType.Miter), -1.8, 1.8)]
        q.append(along_y(CS.hull(cs_union([circle((27.4, 2.2), 2.1, 32), CS.square((3.0, 3.0)).translate((24.0, 0.0)), CS.square((3.4, 0.2)).translate((25.6, 0.0))])) - circle((27.4, 2.2), 0.85, 22), -1.2, 1.2))
        q += [along_y(CS.hull(cs_union([circle((-26.6, 2.4), 2.35, 36), CS.square((3.6, 0.2)).translate((-28.2, 0.0))])), -1.9, 1.9), cyl_y(-2.05, 2.05, -26.6, 2.4, 1.3, 24)]
        q += [along_y(CS.square((0.7, 4.0)).translate((x, 0)), -1.9, 1.9) for x in (-20.0, -8.0, 4.0, 16.0)]
        q += [along_y(CS.hull(cs_union([circle((9.0, 5.6), 0.95, 20), CS.square((3.4, 0.2)).translate((7.3, 4.1))])) - circle((9.0, 5.6), 0.42, 14), e - 0.4, e + 0.4) for e in (-0.9, 0.9)]
        q = union(q)
        m.append((q if d > 0 else q.mirror([1, 0, 0])).translate([0, y, z - 0.01]))
    for x in (-13.0, 13.0):
        m.append(box([x - 0.5, -5.1, z - 0.01], [x + 0.5, 5.1, z + 4.6]))
    return union(m)


@solid
def blade_chain():
    """A chain off the end of the blade, flat on the deck to the stake pockets: two runs, each with its binder."""
    m = [ext_z(circle((0, 0), 1.7, 28) - circle((0, 0), 0.7, 20), 0, 1.2)]
    for s in (-1, 1):
        b = (11.4, s * 13.6)
        m += [chain_flat([(0.6, s * 0.7), b]), binder(b[0] * 0.55, b[1] * 0.55, math.degrees(math.atan2(b[1], b[0]))), ext_z(rrect(b[0] - 1.6, min(b[1] - 1.6, b[1] + 1.6), b[0] + 1.6, max(b[1] - 1.6, b[1] + 1.6), 0.5), 0, 0.9)]
    return union(m)


def scene_dozer():
    L = ft(53.5)
    s = F._car(L, "car_black")
    zd = F.deck()
    x = 17.0
    b = dozer_blade()
    bb = b.bounding_box()
    ym = -6.9
    for part, col in ((b.trim_by_plane((0, 0, -1), -BL_Z - 1e-3), "Cocoa Brown"), (b.trim_by_plane((0, 0, 1), BL_Z + 1e-3), "Sunflower Yellow")):
        F._put(s, col, part.translate([x - bb[0], ym, zd]))
    w = bb[3] - bb[0]
    _place(s, push_arms(), "Cocoa Brown", (PA_Z, "Sunflower Yellow"), x + w / 2, zd, y=11.55)
    c = blade_chain()
    F._put(s, "Black", c.rotate([0, 0, 180]).translate([x - 0.6, 0.0, zd]))
    x += w + 2.5
    k = track_skid()
    xc = x + 26.0
    F._put(s, "Cocoa Brown", k.translate([xc, 0, zd]))
    zt = zd + TS_Z + TK_R + 2.55
    for sg in (-1, 1):                                                    # stood up, the outer side outward
        for m, col in ((track_chain(), "Iron Gray Metallic"), (roller_frame() if sg < 0 else roller_frame_right(), "Sunflower Yellow")):
            q = m.rotate([90, 0, 0]) if sg < 0 else m.rotate([90, 0, 0]).rotate([0, 0, 180])
            F._put(s, col, q.translate([xc, sg * (TS_Y - 3.7), zt]))
    for dx in (-10.0, 9.0):
        F._put(s, "Black", track_over_chain().rotate([90, 0, 0]).rotate([0, 0, 90]).translate([xc + dx - 0.55, 0, zd]))
    x += 52.0 + 3.0
    _place(s, ripper(), "Cocoa Brown", (RP_Z, "Sunflower Yellow"), x + 16.5, zd)
    return s


SCENES = {"dozer": scene_dozer}
