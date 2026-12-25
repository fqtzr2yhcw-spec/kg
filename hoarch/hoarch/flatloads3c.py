"""Flatcar loads, third series: the power station and electrical batch (LOADS_BATCH3.md, 3B). Made for
the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3: every overhang 45 degrees or
less (or 0.5 mm or less), horizontal pipes as teardrops, nothing floating, no sealed pockets, colour
changes on the 0.2 mm grid. Big round casings print in halves split at their horizontal joint, as the
real ones are built: each half lies on its joint face, so its outside is a dome that needs no support,
and the halves glue together on the joint's bolted flanges."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, keel, solid, _place
from .flatloads3b import _head, boss_x, boss_y, cyl_y, handwheel, oil_skid
from .locoengine import bolt_x, bolt_y, bolt_z, cyl_x, ext_z, rrect, tear


def rev_x(pts, seg=144):
    """A solid of revolution about the x axis from a profile [(x, r), ...] running from the axis at the
    low end round the outside to the axis at the high end."""
    cs = CS([np.array([(r, x) for x, r in pts], float)])
    return M.revolve(cs, seg).rotate([0, 90, 0])


def radial(m, theta):
    """Turn a feature built pointing up (+z, on the x axis) to point out at angle theta (degrees, from
    +y towards +z) round the x axis."""
    return m.rotate([theta - 90.0, 0, 0])


def upper(m):
    return m ^ box([-500, -500, 0.0], [500, 500, 500])


def lower_print(m):
    """The lower half of an assembly about the x axis, turned over onto its joint face for printing."""
    return (m ^ box([-500, -500, -500], [500, 500, 0.0])).rotate([180, 0, 0])


# ================================================================== 1. gas turbine
GT_PROFILE = [(0.0, 0.0), (0.0, 12.6), (1.0, 12.6), (1.0, 13.2), (2.0, 13.2), (2.0, 12.8), (10.0, 10.8),
              (10.0, 11.6), (10.9, 11.6), (10.9, 10.0), (30.0, 10.0), (30.0, 10.8), (30.9, 10.8), (30.9, 9.0),
              (44.0, 9.0), (44.0, 12.8), (44.9, 12.8), (44.9, 12.0), (57.1, 12.0), (57.1, 12.8), (58.0, 12.8),
              (58.0, 10.5), (67.1, 10.5), (67.1, 12.3), (68.0, 12.3), (68.0, 11.5), (74.0, 11.5), (74.0, 12.3),
              (74.9, 12.3), (74.9, 11.5), (91.1, 14.0), (91.1, 14.8), (92.0, 14.8), (92.0, 0.0)]
GT_FLANGES = [(1.0, 2.0, 13.2), (10.0, 10.9, 11.6), (30.0, 30.9, 10.8), (44.0, 44.9, 12.8), (57.1, 58.0, 12.8),
              (67.1, 68.0, 12.3), (74.0, 74.9, 12.3), (91.1, 92.0, 14.8)]
GT_LEN = 92.0


def _gt_r(x):
    """The casing's radius at x, flanges left out (where the horizontal joint's lugs run)."""
    body = [(p, q) for p, q in zip(GT_PROFILE[1:-1], GT_PROFILE[2:-1])]
    best = 0.0
    for (x0, r0), (x1, r1) in body:
        if x0 <= x <= x1 and x1 > x0:
            best = r0 + (r1 - r0) * (x - x0) / (x1 - x0)
    return best


def _gt_casing(half):
    """One half of the turbine casing in assembly (axis on x, joint at z = 0): ``half`` = +1 for the
    upper half, -1 for the lower."""
    sgz = 1.0 if half > 0 else -1.0
    keep = (lambda m: upper(m)) if half > 0 else (lambda m: m ^ box([-500, -500, -500], [500, 500, 0.0]))
    parts = [keep(rev_x(GT_PROFILE))]
    # ---- the horizontal joint's lugs, each section's own, with bolt heads (upper) or nuts (lower)
    spans = [(0.0, 1.0), (2.0, 10.0), (10.9, 30.0), (30.9, 44.0), (44.9, 57.1), (58.0, 67.1), (68.0, 74.0), (74.9, 91.1)]
    for x0, x1 in spans:
        r0, r1 = _gt_r(x0 + 0.01), _gt_r(x1 - 0.01)
        for sgy in (-1.0, 1.0):
            lug = poly([(x0, sgy * (r0 - 0.3)), (x1, sgy * (r1 - 0.3)), (x1, sgy * (r1 + 1.4)), (x0, sgy * (r0 + 1.4))])
            za, zb = sorted((0.0, sgz * 1.0))
            parts.append(ext_z(lug, za, zb))
            n = max(int((x1 - x0) / 1.8), 1)
            for i in range(n):
                x = x0 + (x1 - x0) * (i + 0.5) / n
                y = sgy * (r0 + (r1 - r0) * (x - x0) / (x1 - x0) + 0.7)
                if half > 0:
                    parts.append(bolt_z(x, y, 1.0, 0.24, 0.3))
                else:
                    parts.append(M.cylinder(0.32, 0.26, 0.26, 6).translate([x, y, -1.3]))
    # ---- bolt rows on the vertical flanges' faces
    for x0, x1, rf in GT_FLANGES[1:-1]:
        n = int(2 * math.pi * rf / 1.4)
        for k in range(n):
            t = 2 * math.pi * (k + 0.5) / n
            y, z = (rf - 0.45) * math.cos(t), (rf - 0.45) * math.sin(t)
            if z * sgz > 0.4:
                parts.append(bolt_x(x0, y, z, -1, 0.2))
                parts.append(bolt_x(x1, y, z, 1, 0.2))
    # ---- combustion can ports with their blanking covers
    for th in (45.0, 67.5, 90.0, 112.5, 135.0):
        cov = union([M.cylinder(1.3, 1.7, 1.7, 40).translate([0, 0, 11.6])] +
                    [bolt_z(1.35 * math.cos(2 * math.pi * k / 6), 1.35 * math.sin(2 * math.pi * k / 6), 12.9, 0.16, 0.2) for k in range(6)] +
                    [M.cylinder(0.3, 0.6, 0.6, 6).translate([0, 0, 12.89])])
        parts.append(radial(cov, th if half > 0 else -th).translate([51.0, 0, 0]))
    # ---- variable stator vane actuator rings round the compressor front
    for x in (13.0, 15.0, 17.0, 19.0):
        parts.append(keep(cyl_x(x, x + 0.5, 0.0, 0.0, 10.4, 144)))
    if half > 0:
        # ---- lifting lugs and the bleed air pipes on top
        for x, r in ((20.0, 10.0), (62.5, 10.5)):
            lug = union([box([x - 1.6, -0.5, r - 0.6], [x + 1.6, 0.5, r + 1.8]), cyl_y(-0.5, 0.5, x, r + 1.8, 1.6, 32)])
            parts.append(lug - cyl_y(-0.6, -0.2, x, r + 1.8, 0.7, 20) - cyl_y(0.2, 0.6, x, r + 1.8, 0.7, 20))
        for th in (60.0, 120.0):
            yp, zp = 12.5 * math.cos(math.radians(th)), 12.5 * math.sin(math.radians(th))
            parts.append(along_x(tear((yp, zp), 0.6, 20), 37.0, 61.0))
            for x in (37.0, 61.0):
                parts.append(M.cylinder(zp - 6.0, 0.6, 0.6, 20).translate([x, yp, 6.0]))
        parts.append(M.cylinder(2.2, 0.8, 0.8, 24).translate([26.0, 0.0, 9.8]))        # instrument boss
        parts.append(M.cylinder(0.5, 1.1, 1.1, 24).translate([26.0, 0.0, 11.99]))
    # ---- inlet cover and exhaust blank, bolted
    for xf, d, rb in ((0.0, -1, 12.0), (GT_LEN, 1, 14.2)):
        n = int(2 * math.pi * rb / 1.5)
        for k in range(n):
            t = 2 * math.pi * (k + 0.5) / n
            y, z = rb * math.cos(t), rb * math.sin(t)
            if z * sgz > 0.4:
                parts.append(bolt_x(xf, y, z, d, 0.22))
    hub = keep(cyl_x(-0.8, 0.01, 0.0, 0.0, 3.5, 72))
    parts.append(hub)
    return union(parts)


@solid
def gt_upper():
    """The gas turbine casing's upper half, lying on its joint face."""
    return _gt_casing(1)


@solid
def gt_lower():
    """The gas turbine casing's lower half, turned over onto its joint face."""
    return _gt_casing(-1).rotate([180, 0, 0])


GT_AXIS = 18.0               # the turbine's axis above the frame's bottom, assembled
GT_SADDLES = (20.0, 38.0, 62.0, 84.0)


@solid
def gt_frame():
    """The turbine's shipping frame: two box beams with cross members, four saddles shaped to the
    lower casing, tie-down lugs at the corners."""
    L, yb, h = GT_LEN + 4.0, 8.0, 3.0
    parts = []
    for sg in (-1.0, 1.0):
        beam = box([0.0, sg * yb - 1.2, 0.0], [L, sg * yb + 1.2, h])
        beam = beam - box([1.0, sg * yb + (1.21 if sg > 0 else -1.61), 0.6], [L - 1.0, sg * yb + (1.61 if sg > 0 else -1.21), h - 0.6])
        parts.append(beam)
    for x in (1.0,) + tuple(x + 2.0 for x in GT_SADDLES) + (L - 1.0,):
        parts.append(box([x - 1.0, -yb, 0.0], [x + 1.0, yb, h]))
    for xs in GT_SADDLES:
        x = xs + 2.0
        r = _gt_r(xs)
        ytop = r * math.sin(math.radians(40.0)) + 0.8
        sad = box([x - 1.2, -ytop, h - 0.01], [x + 1.2, ytop, GT_AXIS - r * math.cos(math.radians(40.0))])
        sad = sad - cyl_x(x - 1.3, x + 1.3, 0.0, GT_AXIS, r, 144)
        parts.append(sad)
        parts.append(box([x - 0.25, -ytop - 0.01, h], [x + 0.25, ytop + 0.01, h + 1.2]) - cyl_x(x - 1.3, x + 1.3, 0.0, GT_AXIS, r, 144))
    for x in (2.5, L - 2.5):
        for sg in (-1.0, 1.0):
            lug = union([box([x - 0.5, sg * yb - 0.9, h - 0.01], [x + 0.5, sg * yb + 0.9, h + 0.8]), cyl_x(x - 0.5, x + 0.5, sg * yb, h + 0.8, 0.9, 20)])
            parts.append(lug - cyl_x(x - 0.6, x - 0.25, sg * yb, h + 0.8, 0.4, 12) - cyl_x(x + 0.25, x + 0.6, sg * yb, h + 0.8, 0.4, 12))
    return union(parts)


def scene_gasturbine():
    L = ft(52.0)
    s = F._car(L, "car_oxide", kind="depressed", well=ft(30.0), W=ft(10.0))
    zw = F.deck("depressed")
    fr = gt_frame()
    b = fr.bounding_box()
    x0 = L / 2 - (b[0] + b[3]) / 2
    F._put(s, "Black", fr.translate([x0, 0.0, zw]))
    for m in (_gt_casing(1), _gt_casing(-1)):
        F._put(s, "Iron Gray Metallic", m.translate([x0 + 2.0, 0.0, zw + GT_AXIS]))
    return s


# ================================================================== 2. steam turbine rotor
ST_STAGES = 12
ST_X0, ST_PITCH = 19.6, 3.4
ST_AXIS = 12.6               # the rotor's axis above the frame's bottom, assembled


def _st_stage(i):
    """Stage i's blade row: tip radius, row centre."""
    return 4.8 + 1.6 + 0.2 * i, ST_X0 + ST_PITCH * i


def _st_rotor(half):
    """One half of the rotor (axis on x, split at z = 0): the shaft with its coupling flange, journals,
    thrust collar, gland seal fins, the drum and twelve shrouded blade rows growing from the HP end."""
    sgz = 1.0 if half > 0 else -1.0
    keep = (lambda m: upper(m)) if half > 0 else (lambda m: m ^ box([-500, -500, -500], [500, 500, 0.0]))
    prof = [(0.0, 0.0), (0.0, 4.2), (1.0, 4.2), (1.0, 2.2), (7.0, 2.2), (7.0, 4.6), (9.0, 4.6), (9.0, 3.0),
            (12.0, 3.0), (12.0, 3.2), (18.0, 3.2), (18.0, 4.4), (60.5, 4.4), (60.5, 3.2), (66.0, 3.2), (66.0, 2.2),
            (72.0, 2.2), (72.0, 1.6), (74.0, 1.6), (74.0, 0.0)]
    parts = [rev_x(prof, 96)]
    for x in list(np.arange(12.4, 17.8, 0.6)) + list(np.arange(60.9, 65.8, 0.6)):   # gland seal fins
        parts.append(cyl_x(x, x + 0.25, 0.0, 0.0, 3.55, 96))
    for i in range(ST_STAGES):                                                         # blade rows
        rt, xc = _st_stage(i)
        n = 40 if i < 6 else 36
        parts.append(cyl_x(xc - 0.9, xc + 0.9, 0.0, 0.0, 4.8, 96))                     # disc rim
        parts.append(cyl_x(xc - 0.8, xc + 0.8, 0.0, 0.0, rt + 0.35, 128) - cyl_x(xc - 0.9, xc + 0.9, 0.0, 0.0, rt, 128))   # shroud
        blade = box([-0.75, -0.21, 4.7], [0.75, 0.21, rt + 0.05]).rotate([0, 0, 50.0 if i % 2 == 0 else 55.0])
        for k in range(n):
            th = 360.0 * (k + 0.5) / n
            parts.append(radial(blade, th).translate([xc, 0, 0]))
        if i < ST_STAGES - 1:                                                          # interstage seal fins on the drum
            parts.append(cyl_x(xc + ST_PITCH / 2 - 0.15, xc + ST_PITCH / 2 + 0.15, 0.0, 0.0, 4.75, 96))
    n = 8                                                                              # coupling bolts
    for k in range(n):
        t = 2 * math.pi * (k + 0.5) / n
        parts.append(bolt_x(0.0, 3.3 * math.cos(t), 3.3 * math.sin(t), -1, 0.32))
    return keep(union(parts))


@solid
def st_upper():
    """The rotor's upper half, lying on its split face."""
    return _st_rotor(1)


@solid
def st_lower():
    """The rotor's lower half, turned over onto its split face."""
    return _st_rotor(-1).rotate([180, 0, 0])


@solid
def st_cradle():
    """The rotor's shipping cradle: two box beams with cross members and two tapered pedestals with
    cups for the journals, tie-down lugs."""
    L, yb, h = 78.0, 6.5, 2.4
    parts = []
    for sg in (-1.0, 1.0):
        parts.append(box([0.0, sg * yb - 1.1, 0.0], [L, sg * yb + 1.1, h]))
    for x in (1.0, 20.0, 40.0, 58.0, L - 1.0):
        parts.append(box([x - 0.9, -yb, 0.0], [x + 0.9, yb, h]))
    for xj in (4.0 + 2.0, 69.0 + 2.0):                                                # pedestals under the journals
        ped = M.batch_hull([box([xj - 1.4, -5.5, h - 0.01], [xj + 1.4, 5.5, h]), box([xj - 1.4, -3.2, ST_AXIS - 1.0], [xj + 1.4, 3.2, ST_AXIS - 0.99])])
        ped = union([ped, box([xj - 1.4, -3.2, ST_AXIS - 1.0], [xj + 1.4, 3.2, ST_AXIS + 0.6])])
        ped = ped - cyl_x(xj - 1.5, xj + 1.5, 0.0, ST_AXIS, 2.25, 64)
        parts.append(ped)
        parts.append(box([xj - 1.4, -yb, 0.0], [xj + 1.4, yb, h]))                     # cross member under it
        for sg in (-1.0, 1.0):                                                         # cap bolts beside the cup
            parts.append(bolt_z(xj, sg * 2.75, ST_AXIS + 0.6, 0.3, 0.3))
    for x in (2.5, L - 2.5):
        for sg in (-1.0, 1.0):
            lug = union([box([x - 0.5, sg * yb - 0.9, h - 0.01], [x + 0.5, sg * yb + 0.9, h + 0.8]), cyl_x(x - 0.5, x + 0.5, sg * yb, h + 0.8, 0.9, 20)])
            parts.append(lug - cyl_x(x - 0.6, x - 0.25, sg * yb, h + 0.8, 0.4, 12) - cyl_x(x + 0.25, x + 0.6, sg * yb, h + 0.8, 0.4, 12))
    return union(parts)


ST_RACK = 1.6                # timber rack below, the diaphragms silver above


def _diaphragm_half(x0, ri, ro, n=30, t=1.6):
    """A stator diaphragm half standing on its joint face (an arch), its axis along x at z = 0 from
    x0 to x0 + t: the outer ring, the inner ring and the guide vanes between, staggered."""
    parts = [upper(cyl_x(x0, x0 + t, 0.0, 0.0, ro, 128) - cyl_x(x0 - 0.1, x0 + t + 0.1, 0.0, 0.0, ro - 0.9, 128)),
             upper(cyl_x(x0 + 0.1, x0 + t - 0.1, 0.0, 0.0, ri + 0.8, 96) - cyl_x(x0, x0 + t, 0.0, 0.0, ri, 96))]
    vane = box([-0.6, -0.21, ri + 0.6], [0.6, 0.21, ro - 0.8]).rotate([0, 0, 50.0])
    for k in range(n):
        th = 180.0 * (k + 0.5) / n
        parts.append(upper(radial(vane, th).translate([x0 + t / 2, 0, 0])))
    for sg in (-1.0, 1.0):                                                             # joint lugs
        ya, yb = sorted((sg * (ro - 0.9), sg * (ro + 0.8)))
        parts.append(box([x0, ya, 0.0], [x0 + t, yb, 0.8]))
    return union(parts)


@solid
def diaphragm_rack():
    """Four of the turbine's stator diaphragm halves standing in a timber rack, arches up: outer and
    inner rings, the staggered guide vanes, the joint lugs. Rack brown, the diaphragms silver."""
    z0 = ST_RACK
    parts = [box([0.0, -11.0, 0.0], [17.0, 11.0, z0])]
    for y in (-10.6, 10.6):
        parts[0] = parts[0] - box([-0.1, y - 0.25, 0.4], [17.1, y + 0.25, 1.2])
    sizes = [(4.6, 9.4), (4.6, 9.0), (4.4, 8.6), (4.4, 8.2)]
    for i, (ri, ro) in enumerate(sizes):
        x0 = 1.2 + i * 4.0
        parts.append(_diaphragm_half(x0, ri, ro).translate([0, 0, z0 - 0.01]))
        for xb in (x0 - 0.8, x0 + 2.4):                                                # wedges each side of it
            parts.append(box([xb, -10.0, z0 - 0.01], [xb + 0.8, -7.0, z0 + 1.0]))
            parts.append(box([xb, 7.0, z0 - 0.01], [xb + 0.8, 10.0, z0 + 1.0]))
    return union(parts)


def scene_stturbine():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    cr = st_cradle()
    b = cr.bounding_box()
    x0 = L / 2 - (b[0] + b[3]) / 2 - 14.0
    F._put(s, "Black", cr.translate([x0, 0.0, zd]))
    for m in (_st_rotor(1), _st_rotor(-1)):
        F._put(s, "Silver", m.translate([x0 + 2.0, 0.0, zd + ST_AXIS]))
    _place(s, diaphragm_rack(), "Cocoa Brown", (ST_RACK, "Silver"), x0 + b[3] + 16.0, zd)
    return s


# ================================================================== 3. hydro turbine runner
HY_SKID = 2.4                # black cradle below, the runner silver above
HY_PAL = 1.6                 # timber pallet below, the wicket gates silver above


def _ruled_blade(edge_a, edge_b, wrap, phi0, t, nu=8, nv=10, p=1.3):
    """A thin blade between two edges, each a function u -> (r, z): straight lines from edge a to edge
    b at every u, swinging round the axis by ``wrap`` degrees from a to b (eased by p). Built as hulls
    of small cells, each cell its four corners offset +-t/2 round the axis."""
    cells = []
    def pt(u, v, dt):
        ra, za = edge_a(u)
        rb, zb = edge_b(u)
        r, z = ra + (rb - ra) * v, za + (zb - za) * v
        ph = math.radians(phi0 + wrap * v ** p) + dt / max(r, 0.5)
        return (r * math.cos(ph), r * math.sin(ph), z)
    for i in range(nu):
        for j in range(nv):
            u0, u1, v0, v1 = i / nu, (i + 1) / nu, j / nv, (j + 1) / nv
            pts = [pt(u, v, d) for u in (u0, u1) for v in (v0, v1) for d in (-t / 2, t / 2)]
            cells.append(M.hull_points(pts))
    return union(cells)


@solid
def francis_runner():
    """A Francis turbine runner on its shipping cradle, sitting on its crown as it ships: the crown with
    its seal grooves, fifteen twisted blades sweeping from the inlet round to the discharge, the band
    over them with its wear ring, the hub cone and its nose. Cradle black, the runner silver above."""
    z0 = HY_SKID
    parts = [oil_skid(32.0, 34.0, z0, -16.0)]
    crown = [(0.0, z0 - 0.01), (15.0, z0 - 0.01), (15.0, z0 + 1.5), (12.0, z0 + 2.1), (8.0, z0 + 3.0), (5.0, z0 + 4.2),
             (3.4, z0 + 6.0), (2.6, z0 + 9.0), (1.6, z0 + 10.6), (0.0, z0 + 11.2)]
    parts.append(M.revolve(CS([np.array(crown, float)]), 144))
    for z in (z0 + 0.3, z0 + 0.9):                                                     # crown seal grooves
        parts[-1] = parts[-1] - (M.cylinder(0.3, 15.1, 15.1, 144) - M.cylinder(0.3, 14.7, 14.7, 144)).translate([0, 0, z])
    band = [(14.75, z0 + 5.5), (15.0, z0 + 5.5), (15.7, z0 + 6.2), (15.7, z0 + 6.9), (15.1, z0 + 6.9), (12.5, z0 + 10.6),
            (11.7, z0 + 10.6)]                                                          # band, its wear ring chamfered under
    parts.append(M.revolve(CS([np.array(band, float)]), 144))
    inlet = lambda u: (14.9, z0 + 1.3 + 4.4 * u)
    outlet = lambda u: (5.0 + 7.1 * u, z0 + 4.0 + 6.4 * u)
    for k in range(15):
        parts.append(_ruled_blade(inlet, outlet, 55.0, 24.0 * k, 0.55))
    parts.append(M.cylinder(0.9, 1.0, 0.4, 24).translate([0, 0, z0 + 10.7]))          # nose
    return union(parts)


@solid
def wicket_gates():
    """Twelve of the turbine's wicket gates (guide vanes) laid on a timber pallet: each an airfoil vane
    with its upper and lower stems and the lever flat on the upper stem."""
    z0 = HY_PAL
    W, L = 30.0, 26.0
    parts = [box([0.0, -W / 2, 0.0], [L, W / 2, z0])]
    for y in (-W / 2 + 0.2, W / 2 - 0.2):
        parts[0] = parts[0] - box([-0.1, y - 0.3, 0.4], [L + 0.1, y + 0.3, 1.2])
    for i in range(12):
        yc = -W / 2 + 1.6 + i * 2.4
        x0 = 2.0 if i % 2 == 0 else 3.4
        vane = along_x(poly([(yc - 1.0, z0 - 0.01), (yc + 1.0, z0 - 0.01), (yc + 0.8, z0 + 0.4), (yc + 0.2, z0 + 0.95), (yc - 0.5, z0 + 0.85), (yc - 0.95, z0 + 0.35)]), x0 + 3.0, x0 + 17.0)
        parts.append(vane)
        parts.append(along_x(tear((yc, z0 + 0.6), 0.42, 16), x0, x0 + 3.01))                     # lower stem
        parts.append(along_x(tear((yc, z0 + 0.6), 0.5, 16), x0 + 16.99, x0 + 22.0))              # upper stem
        parts.append(box([x0 + 20.0, yc - 0.55, z0 - 0.01], [x0 + 20.8, yc + 0.55, z0 + 1.1]))     # lever flat
    return union(parts)


def scene_hydro():
    L = ft(40.0)
    s = F._car(L, "car_black", kind="depressed", well=ft(30.0), W=ft(10.0))
    zw = F.deck("depressed")
    _place(s, francis_runner(), "Black", (HY_SKID, "Silver"), L / 2 - 12.0, zw)
    _place(s, wicket_gates(), "Cocoa Brown", (HY_PAL, "Silver"), L / 2 + 26.0, zw)
    return s


# ================================================================== 4. high-voltage circuit breakers
BR_CHANGE = 13.6             # gray breaker below, the porcelain bushings brown above


def bushing(x, y, z, h, rc=1.1, rs=1.95, pitch=1.15, cap=0.8):
    """A porcelain bushing standing at (x, y) from z: a core with its sheds, each shed's underside a
    45 degree cone (so it prints) and its top falling away to the core, a metal cap and terminal pad."""
    parts = [M.cylinder(h + 0.01, rc, rc, 32).translate([x, y, z])]
    n = int((h - 1.2) / pitch)
    for i in range(n):
        zs = z + 0.5 + i * pitch
        w = rs - rc
        parts.append(M.cylinder(w, rc, rs, 40).translate([x, y, zs]))                 # underside, 45 degrees
        parts.append(M.cylinder(pitch - w if pitch > w else 0.3, rs, rc + 0.05, 40).translate([x, y, zs + w - 0.01]))
    zt = z + h
    parts.append(M.cylinder(cap, rc + 0.35, rc + 0.35, 32).translate([x, y, zt - 0.01]))   # cap
    parts.append(box([x - 0.35, y - 1.2, zt + cap - 0.02], [x + 0.35, y + 1.2, zt + cap + 0.9]))   # terminal pad
    return union(parts)


@solid
def hv_breaker():
    """A 145 kV dead-tank SF6 circuit breaker for one phase on its shipping skid: the tank on its
    saddles with ellipsoidal heads and its bolted manway, the two current transformer housings on top
    and the porcelain entrance bushings standing on them, the operating mechanism cabinet at one end
    with its door, handle and louvres, the linkage housing, the gas density monitor, ground pads and
    lifting lugs. Gray, the bushings porcelain brown."""
    z0 = 1.6
    parts = [oil_skid(24.0, 12.0, z0)]
    R, zc = 3.6, z0 + 5.6
    xa, xb = 7.0, 21.0
    parts.append(along_x(tear((0.0, zc), R, 72), xa, xb))
    parts.append(_head(xa + 0.005, -1, zc, R, 1.8))
    parts.append(_head(xb - 0.005, 1, zc, R, 1.8))
    for x in (8.5, 19.5):                                                              # saddles
        sad = keel(0.0, zc, R, z0 - 0.01) ^ CS.square((7.4, 20.0)).translate((-3.7, z0 - 0.01))
        parts.append(along_x(sad, x - 0.7, x + 0.7))
    parts.append(boss_y(14.0, -R + 0.4, zc, 1.5, -0.9, 40))                         # manway
    for k in range(8):
        t = 2 * math.pi * k / 8 + math.pi / 8
        if math.sin(t) > -0.5:
            parts.append(bolt_y(14.0 + 1.2 * math.cos(t), -R - 0.5, zc + 1.2 * math.sin(t), -1, 0.15))
    zt = zc + R
    for x in (10.5, 17.5):                                                             # CT housings and bushings
        parts.append(M.cylinder(BR_CHANGE - zt + 0.4, 2.1, 2.1, 48).translate([x, 0.0, zt - 0.4]))
        parts.append(M.cylinder(0.3, 2.35, 2.35, 48).translate([x, 0.0, BR_CHANGE - 0.3]))
        parts.append(bushing(x, 0.0, BR_CHANGE - 0.01, 11.0))
    parts.append(box([0.6, -4.0, z0 - 0.01], [5.4, 4.0, zc + 2.4]))                  # mechanism cabinet
    parts.append(box([0.3, -3.6, z0 + 0.8], [0.61, 3.6, zc + 1.8]))                  # its door
    parts.append(box([0.0, 2.6, zc - 0.6], [0.31, 3.0, zc + 0.6]))                   # handle
    for k in range(5):
        zl = z0 + 1.6 + k * 0.7
        parts.append(box([1.4, -4.3, zl], [4.6, -3.99, zl + 0.3]))                  # louvres
    parts.append(M.batch_hull([box([0.6, -4.0, zc + 2.39], [5.4, 4.0, zc + 2.4]), box([0.9, -3.7, zc + 2.8], [5.1, 3.7, zc + 2.81])]))   # roof
    parts.append(box([5.39, -1.2, zc - 1.0], [7.2, 1.2, zc + 1.4]))                  # linkage housing
    parts.append(M.cylinder(1.4, 0.35, 0.35, 16).translate([14.0, 2.4, zt - 0.8]))   # gas density monitor
    parts.append(M.cylinder(0.5, 0.8, 0.8, 24).translate([14.0, 2.4, zt + 0.59]))
    for x in (7.6, 20.4):                                                              # lifting lugs on the tank
        lug = union([box([x - 0.45, -1.0, zt - 0.4], [x + 0.45, 1.0, zt + 0.9]), cyl_x(x - 0.45, x + 0.45, 0.0, zt + 0.9, 1.0, 24)])
        parts.append(lug - cyl_x(x - 0.55, x - 0.2, 0.0, zt + 0.9, 0.42, 16) - cyl_x(x + 0.2, x + 0.55, 0.0, zt + 0.9, 0.42, 16))
    return union(parts)


def scene_breakers():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x in (24.0, 70.0, 116.0):
        _place(s, hv_breaker(), "Gray", (BR_CHANGE, "Cocoa Brown"), x, zd)
    return s


# ================================================================== 5. disconnect switches and insulators
INS_CHANGE = 3.0             # timber crate below, the insulators and their steel frame gray above
SW_DUN = 1.2                 # dunnage below, the galvanized switch parts silver above


def post_insulator(x, y, z, h, rc=1.0, rs=1.8, pitch=1.1):
    """A station post insulator standing at (x, y) from z to z + h: its base flange, the shed stack
    (every shed's underside a 45 degree cone) and the top cap flaring at 45 degrees to its flange."""
    rf = rs + 0.2
    parts = [M.cylinder(0.5, rf, rf, 40).translate([x, y, z]),
             M.cylinder(0.6, rf, rc, 40).translate([x, y, z + 0.49]),
             M.cylinder(h - 1.0, rc, rc, 32).translate([x, y, z + 0.5])]
    w = rs - rc
    zs = z + 1.3
    while zs + pitch <= z + h - 1.5:
        parts.append(M.cylinder(w, rc, rs, 40).translate([x, y, zs]))
        parts.append(M.cylinder(max(pitch - w, 0.3), rs, rc + 0.05, 40).translate([x, y, zs + w - 0.01]))
        zs += pitch
    parts.append(M.cylinder(rf - rc, rc, rf, 40).translate([x, y, z + h - 0.5 - (rf - rc)]))
    parts.append(M.cylinder(0.5, rf, rf, 40).translate([x, y, z + h - 0.51]))
    return union(parts)


@solid
def insulator_crate():
    """A shipping crate of nine station post insulators standing in rows: the timber pallet and its low
    rim, the insulators, and the steel frame bolted over their caps to the crate's corner posts.
    Timber brown below, the insulators and frame gray above."""
    z0, H = INS_CHANGE, 13.0
    S = 5.2
    half = S * 1.5
    parts = [box([-half, -half, 0.0], [half, half, 1.2])]
    for y in (-half + 0.3, half - 0.3):                                                # pallet's deck board joints
        parts[0] = parts[0] - box([-half - 0.1, y - 0.15, 0.6], [half + 0.1, y + 0.15, 1.21])
    rim = box([-half, -half, 1.19], [half, half, z0]) - box([-half + 0.8, -half + 0.8, 1.2], [half - 0.8, half - 0.8, z0 + 0.1])
    parts.append(rim)
    parts.append(box([-half + 0.79, -half + 0.79, 1.19], [half - 0.79, half - 0.79, 1.6]))   # crate floor
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            parts.append(post_insulator(i * S, j * S, 1.59, H))
    zt = 1.59 + H
    for k in (-1, 0, 1):                                                               # steel frame over the caps
        parts.append(box([-half + 0.3, k * S - 0.5, zt - 0.01], [half - 0.3, k * S + 0.5, zt + 0.5]))
        parts.append(box([k * S - 0.5, -half + 0.3, zt - 0.01], [k * S + 0.5, half - 0.3, zt + 0.5]))
    for sx in (-1, 1):                                                                 # corner posts
        for sy in (-1, 1):
            xa, xb = sorted((sx * half, sx * (half - 0.9)))
            ya, yb = sorted((sy * half, sy * (half - 0.9)))
            parts.append(box([xa, ya, 1.19], [xb, yb, zt + 0.5]))
    for i in (-1, 0, 1):                                                               # bolts where the frame crosses a cap
        for j in (-1, 0, 1):
            for d in (-0.8, 0.8):
                parts.append(bolt_z(i * S + d, j * S, zt + 0.5, 0.2, 0.2))
    return union(parts)


@solid
def switch_bundle():
    """Three phases of a vertical-break disconnect switch knocked down for shipping, banded on
    dunnage: the galvanized base channels with their rotating bearing housings, crank arms and
    interphase pipe clamps, and the switch blades with their contact fingers and hinge castings.
    Dunnage brown, the switch parts silver."""
    z0 = SW_DUN
    L = 32.0
    parts = [box([x - 1.2, -9.0, 0.0], [x + 1.2, 9.0, z0]) for x in (3.0, 9.5, 16.0, 22.5, 29.0)]
    for i, y in enumerate((-6.0, -2.6, 0.8)):                                          # base channels, flanges down
        ch = box([0.5, y - 1.3, z0 - 0.01], [L - 0.5, y + 1.3, z0 + 1.4]) - box([0.4, y - 0.9, z0 - 0.1], [L - 0.4, y + 0.9, z0 + 0.9])
        parts.append(ch)
        for x in (5.0, 27.0):                                                          # bearing housings
            parts.append(M.cylinder(1.6, 1.1, 1.1, 32).translate([x, y, z0 + 1.39]))
            parts.append(M.cylinder(0.4, 1.4, 1.4, 32).translate([x, y, z0 + 2.98]))
            for k in range(4):
                t = math.pi / 4 + k * math.pi / 2
                parts.append(bolt_z(x + 1.15 * math.cos(t), y + 1.15 * math.sin(t), z0 + 3.38, 0.15, 0.15))
        parts.append(box([2.2, y - 0.25, z0 + 1.39], [4.0, y + 0.25, z0 + 1.9]))      # crank arm
        parts.append(box([29.0, y - 1.0, z0 + 1.39], [30.6, y + 1.0, z0 + 2.1]))      # interphase pipe clamp
    for y in (4.6, 7.0):                                                               # blades on the dunnage
        parts.append(along_x(tear((y, z0 + 0.75), 0.55, 20), 2.0, 30.0))
        parts.append(box([1.0, y - 0.9, z0 - 0.01], [3.0, y + 0.9, z0 + 1.5]))         # hinge casting
        parts.append(box([29.0, y - 0.8, z0 - 0.01], [31.2, y + 0.8, z0 + 1.2]))       # contact fingers
        for k in range(4):
            parts.append(box([31.19, y - 0.7 + k * 0.4, z0 - 0.01], [31.8, y - 0.5 + k * 0.4, z0 + 1.0]))
    for x in (9.5, 22.5):                                                              # bands over the bundle
        parts.append(box([x - 0.3, -7.4, z0 + 1.39], [x + 0.3, 2.2, z0 + 1.6]))
    return union(parts)


def scene_switches():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x in (16.0, 36.0, 56.0):
        _place(s, insulator_crate(), "Cocoa Brown", (INS_CHANGE, "Gray"), x, zd)
    _place(s, switch_bundle(), "Cocoa Brown", (SW_DUN, "Silver"), 100.0, zd)
    return s


# ================================================================== 6. transmission tower steel
TW_DUN = 1.2                 # dunnage below, the galvanized steel silver above


def _angle_x(x0, x1, y, z, leg=1.2, t=0.5, up=1):
    """An angle along x lying with one leg flat at height z and the other standing at y (up = +1: the
    standing leg on the +y edge of the flat one, -1 on the -y edge)."""
    ya, yb = (y - leg, y) if up > 0 else (y, y + leg)
    ys = (y - t, y) if up > 0 else (y, y + t)
    return union([box([x0, ya, z], [x1, yb, z + t]), box([x0, ys[0], z], [x1, ys[1], z + leg])])


def _flat_bar(p, q, z, w=0.7, t=0.6):
    """A lacing bar lying flat from p to q (xy) at height z."""
    (x0, y0), (x1, y1) = p, q
    L = math.hypot(x1 - x0, y1 - y0)
    a = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return box([0.0, -w / 2, 0.0], [L, w / 2, t]).rotate([0, 0, a]).translate([x0, y0, z])


def tower_panel(L, w0, w1, z, bays):
    """A tapered tower face panel lying flat at height z: two leg angles standing up along its edges,
    double lacing, struts at every panel point, gusset plates with their bolts."""
    parts = []
    def yl(x, sg):
        return sg * (w0 / 2 + (w1 - w0) / 2 * x / L)
    for sg in (-1.0, 1.0):                                                             # legs, polyline along the taper
        n = 8
        for i in range(n):
            xa, xb = L * i / n, L * (i + 1) / n
            ya, yb = yl(xa, sg), yl(xb, sg)
            leg = _angle_x(0.0, math.hypot(xb - xa, yb - ya) + 0.02, 0.0, 0.0, 1.2, 0.5, 1 if sg > 0 else -1)
            ang = math.degrees(math.atan2(yb - ya, xb - xa))
            parts.append(leg.rotate([0, 0, ang]).translate([xa, ya, z]))
    xs = np.linspace(0.0, L, bays + 1)
    for i, x in enumerate(xs):                                                         # struts and gussets
        ya, yb = yl(x, -1.0) + 1.0, yl(x, 1.0) - 1.0
        parts.append(_flat_bar((x, ya), (x, yb), z))
        for sg in (-1.0, 1.0):
            yg = yl(x, sg) - sg * 1.6
            parts.append(box([x - 1.0, yg - 0.8, z], [x + 1.0, yg + 0.8, z + 0.6]))
            for dx in (-0.5, 0.5):
                parts.append(bolt_z(x + dx, yg, z + 0.6, 0.18, 0.15))
        if i < bays:                                                                   # double lacing, crossed
            xn = xs[i + 1]
            parts.append(_flat_bar((x, yl(x, -1.0) + 1.2), (xn, yl(xn, 1.0) - 1.2), z))
            parts.append(_flat_bar((x, yl(x, 1.0) - 1.2), (xn, yl(xn, -1.0) + 1.2), z))
    return union(parts)


TW_PANEL_L = 64.0


@solid
def tower_panel_a():
    """A tapered tower face panel, printed flat: its two leg angles standing up along the edges,
    crossed lacing, struts and gusset plates with their bolts. Galvanized silver."""
    return tower_panel(TW_PANEL_L, 15.0, 9.0, 0.0, 6)


@solid
def tower_panel_b():
    """The next panel up the tower: narrower, five bays."""
    return tower_panel(TW_PANEL_L, 13.6, 7.8, 0.0, 5)


def tw_dunnage():
    """A dunnage timber, 2.4 mm square."""
    return box([0.0, -9.0, 0.0], [2.4, 9.0, 2.4])


@solid
def angle_bundle():
    """A banded bundle of loose tower angles of mixed lengths, legs up, nested in three rows, on
    dunnage, with the bundle's tag. Dunnage brown, the steel silver."""
    z0 = TW_DUN
    parts = [box([x - 1.2, -5.0, 0.0], [x + 1.2, 5.0, z0]) for x in (2.0, 12.0, 22.0, 32.0, 42.0)]
    rng = np.random.default_rng(7)
    for r in range(3):
        for k in range(6):
            y = -4.2 + k * 1.6 + (0.3 if r % 2 else 0.0)
            x0 = float(rng.uniform(0.0, 3.0))
            x1 = 44.0 - float(rng.uniform(0.0, 4.0))
            parts.append(_angle_x(x0, x1, y + 1.2, z0 - 0.01 + r * 0.5, 1.2, 0.5, 1))
    for x in (8.0, 36.0):                                                              # bands
        parts.append(box([x - 0.25, -4.6, z0 + 1.5], [x + 0.25, 5.0, z0 + 2.4]))
    parts.append(box([20.0, -4.6, z0 + 1.6], [22.4, -3.0, z0 + 2.1]))                  # tag
    return union(parts)


def scene_towersteel():
    L = ft(50.0)
    s = F._car(L, "car_black", bulkhead=ft(6.0))                                     # a bulkhead flat
    zd = F.deck()
    for x in np.linspace(18.0, 78.0, 5):
        F._put(s, "Cocoa Brown", tw_dunnage().translate([x - 1.2, 0.0, zd]))
    for i, fn in enumerate((tower_panel_a, tower_panel_b, tower_panel_a)):
        m = fn()
        F._put(s, "Silver", m.translate([16.0, 0.0, zd + 2.4 + i * 0.6]))
    _place(s, angle_bundle(), "Cocoa Brown", (TW_DUN, "Silver"), 110.0, zd, y=-6.5)
    _place(s, angle_bundle(), "Cocoa Brown", (TW_DUN, "Silver"), 110.0, zd, y=6.5)
    return s


# ================================================================== 7. capacitor bank
CB_SKID = 1.6                # black skid below, the rack and its cans light gray above


@solid
def capacitor_rack():
    """A substation capacitor bank rack on its shipping skid (its post insulators ship separately):
    the galvanized frame of posts and rails, two tiers of six capacitor cans, each can with its lid
    seam, mounting tabs and porcelain bushing, the fuse clips on the top rails and the bus bar.
    Skid black, the rack light gray above."""
    z0 = CB_SKID
    L, W = 26.0, 11.0
    parts = [oil_skid(L, W, z0)]
    parts.append(box([1.0, -4.2, z0 - 0.01], [L - 1.0, 4.2, z0 + 0.6]))               # base frame
    xs = [3.5 + k * 3.9 for k in range(6)]
    gaps = [xs[0] - 1.95] + [x + 1.95 for x in xs]
    zt0 = z0 + 0.59
    tiers = [zt0, zt0 + 5.2]                                                       # the upper tier stands on the rails
    for zt in tiers:
        for x in xs:                                                                   # cans
            parts.append(box([x - 1.5, -3.0, zt], [x + 1.5, 3.0, zt + 3.2]))
            parts.append(box([x - 1.6, -3.1, zt + 3.19], [x + 1.6, 3.1, zt + 3.4]))   # lid seam
            parts.append(M.cylinder(0.6, 0.7, 0.45, 24).translate([x, 0.0, zt + 3.39]))   # bushing
            parts.append(M.cylinder(0.25, 0.45, 0.45, 16).translate([x, 0.0, zt + 3.98]))
            for dy in (-2.2, 2.2):                                                     # mounting tabs
                parts.append(box([x - 1.66, dy - 0.3, zt + 0.4], [x - 1.49, dy + 0.3, zt + 1.2]))
        zr = zt + 3.4 + 1.2                                                            # rails over the tier
        for sg in (-1.0, 1.0):
            ya, yb = sorted((sg * 2.2, sg * 3.2))
            parts.append(box([gaps[0] - 0.3, ya, zr], [gaps[-1] + 0.3, yb, zr + 0.6]))
            for xg in gaps:                                                            # posts between the cans
                parts.append(box([xg - 0.4, ya, zt - 0.01], [xg + 0.4, yb, zr + 0.01]))
    ztop = tiers[-1] + 3.4 + 1.2 + 0.6
    for x in xs:                                                                       # fuse clips across the top rails
        parts.append(box([x - 0.3, -3.2, ztop - 0.01], [x + 0.3, 3.2, ztop + 0.6]))
    parts.append(box([gaps[0] - 0.3, 2.4, ztop + 0.59], [gaps[-1] + 0.3, 3.0, ztop + 1.2]))   # bus bar on the clips
    for x in (2.2, L - 2.2):                                                           # grounding pads
        parts.append(box([x - 0.6, -4.41, z0 + 0.05], [x + 0.6, -4.19, z0 + 0.55]))
    return union(parts)


def scene_capacitors():
    L = ft(40.0)
    s = F._car(L, "car_mineral")
    zd = F.deck()
    for x in (34.0, 74.0, 114.0):
        _place(s, capacitor_rack(), "Black", (CB_SKID, "Light Gray"), x, zd, rz=90.0)
    return s


# ================================================================== 8. cooling tower fan
CF_RACK = 1.6                # timber rack below, the blades light gray above
CF_SKID = 1.6                # black skid below, the gearbox blue above
CF_PAL = 1.2                 # timber pallet below, the hub silver above


def _fan_blade(y, z, L=46.0, c0=6.4, c1=4.6, t0=1.0, t1=0.7):
    """A fibreglass fan blade standing on its leading edge, along x from its root at x = 0 to its tip:
    an airfoil whose chord (standing up) and thickness taper towards the tip, the root shank and its
    clamp collar."""
    n = 10
    slabs = []
    for i in range(n + 1):
        f = i / n
        c, t = c0 + (c1 - c0) * f, t0 + (t1 - t0) * f
        foil = poly([(y - 0.15, z), (y + 0.15, z), (y + t / 2, z + c * 0.3), (y + t * 0.35, z + c * 0.75), (y, z + c),
                     (y - t * 0.2, z + c * 0.75), (y - t * 0.4, z + c * 0.3)])
        slabs.append(along_x(foil, 4.0 + (L - 4.0) * f - 0.005, 4.0 + (L - 4.0) * f + 0.005))
    parts = [M.batch_hull([slabs[i], slabs[i + 1]]) for i in range(n)]
    parts.append(box([0.0, y - 0.8, z], [4.01, y + 0.8, z + 3.4]))                    # root shank
    parts.append(box([1.0, y - 1.0, z], [2.0, y + 1.0, z + 3.6]))                     # clamp collar
    return union(parts)


@solid
def fan_blade_rack():
    """Eight of the fan's fibreglass blades standing on their leading edges in a timber rack, roots
    to one end, held by the rack's slotted sills and the steel ties clamped across their backs.
    Timber brown below, the blades and ties light gray above."""
    z0 = CF_RACK
    L = 47.0
    ys = [-7.0 + k * 2.0 for k in range(8)]
    base = box([0.0, -9.5, 0.0], [L, 9.5, z0])                                         # the rack's timber floor
    for y in [-8.0] + [v + 1.0 for v in ys]:
        base = base - box([-0.1, y - 0.15, z0 - 0.4], [L + 0.1, y + 0.15, z0 + 0.01])  # board joints between the blades
    parts = [base]
    for x in (2.0, 16.0, 31.0, 45.0):                                                  # cross sills under it
        parts.append(box([x - 1.2, -9.5, z0 - 0.6], [x + 1.2, -8.6, z0 + 1.2]))
        parts.append(box([x - 1.2, 8.6, z0 - 0.6], [x + 1.2, 9.5, z0 + 1.2]))
    for y in ys:
        parts.append(_fan_blade(y, z0 - 0.01))
    for x in (8.0, 24.0, 38.0):                                                        # ties across the blades' backs
        top = 6.4 - (6.4 - 4.6) * (x - 4.0) / 42.0
        parts.append(box([x - 0.4, -8.0, z0 + top - 0.3], [x + 0.4, 8.0, z0 + top + 0.3]))
    return union(parts)


@solid
def fan_gearbox():
    """The fan's right-angle gear reducer on its skid with the drive shaft beside it: the ribbed
    housing, the output shaft standing up with its fan hub flange, the input shaft and its flexible
    coupling, the oil level sight glass, fill cap and breather; the drive shaft's tube with its disc
    couplings at both ends on a timber pad. Skid black, the gearbox blue above."""
    z0 = CF_SKID
    parts = [oil_skid(30.0, 14.0, z0)]
    hx0, hx1 = 2.0, 13.0
    parts.append(box([hx0, -4.5, z0 - 0.01], [hx1, 4.5, z0 + 7.0]))                    # housing
    parts.append(M.batch_hull([box([hx0, -4.5, z0 + 6.99], [hx1, 4.5, z0 + 7.0]), box([hx0 + 1.0, -3.5, z0 + 8.0], [hx1 - 1.0, 3.5, z0 + 8.01])]))
    for x in (4.0, 6.5, 9.0, 11.5):                                                    # ribs
        for sg in (-1.0, 1.0):
            ya, yb = sorted((sg * 4.49, sg * 4.9))
            parts.append(box([x - 0.25, ya, z0 + 0.5], [x + 0.25, yb, z0 + 6.6]))
    parts.append(M.cylinder(1.0, 1.6, 1.6, 40).translate([7.5, 0.0, z0 + 8.0]))       # output shaft and hub flange
    parts.append(M.cylinder(1.4, 1.6, 3.0, 48).translate([7.5, 0.0, z0 + 8.99]))      # (flaring at 45 degrees)
    parts.append(M.cylinder(0.21, 3.0, 3.0, 48).translate([7.5, 0.0, z0 + 10.38]))
    for k in range(8):
        t = 2 * math.pi * k / 8
        parts.append(bolt_z(7.5 + 2.5 * math.cos(t), 2.5 * math.sin(t), z0 + 10.59, 0.2, 0.2))
    parts.append(boss_x(hx1, 0.0, z0 + 3.0, 1.4, 0.6, 40))                             # input shaft seal housing
    parts.append(cyl_x(hx1 + 0.59, hx1 + 2.6, 0.0, z0 + 3.0, 0.7, 24))
    parts.append(along_x(keel(0.0, z0 + 3.0, 0.7, z0 - 0.01), hx1 + 0.6, hx1 + 2.6))
    parts.append(cyl_x(hx1 + 2.59, hx1 + 3.4, 0.0, z0 + 3.0, 1.5, 40))                # coupling
    parts.append(along_x(keel(0.0, z0 + 3.0, 1.5, z0 - 0.01), hx1 + 2.6, hx1 + 3.4))
    parts.append(boss_y(5.0, -4.5, z0 + 3.5, 0.7, -0.4, 24))                           # oil sight glass
    parts.append(M.cylinder(0.8, 0.6, 0.6, 24).translate([10.5, 2.5, z0 + 7.9]))      # fill cap
    parts.append(M.cylinder(1.2, 0.35, 0.35, 16).translate([4.0, -2.5, z0 + 7.9]))    # breather
    parts.append(M.cylinder(0.4, 0.6, 0.6, 16).translate([4.0, -2.5, z0 + 9.09]))
    yd = 5.6                                                                           # drive shaft on its pad
    parts.append(box([2.0, yd - 1.0, z0 - 0.01], [28.0, yd + 1.0, z0 + 0.5]))
    parts.append(along_x(tear((yd, z0 + 1.3), 0.75, 24), 3.0, 27.0))
    for x in (3.0, 26.2):
        parts.append(cyl_x(x, x + 0.8, yd, z0 + 1.3, 1.2, 32))
        parts.append(along_x(keel(yd, z0 + 1.3, 1.2, z0 + 0.49), x, x + 0.8))
    return union(parts)


@solid
def fan_hub():
    """The fan hub lying on a timber pallet: the cast hub disc with its centre boss and bolt circle,
    eight blade clamp arms with their clamp bolts. Timber brown, the hub silver."""
    z0 = CF_PAL
    parts = [box([-9.0, -9.0, 0.0], [9.0, 9.0, z0])]
    for y in (-6.0, 0.0, 6.0):
        parts[0] = parts[0] - box([-9.1, y - 0.15, 0.6], [9.1, y + 0.15, z0 + 0.01])
    parts.append(M.cylinder(1.2, 4.2, 4.2, 64).translate([0, 0, z0 - 0.01]))          # disc
    parts.append(M.cylinder(1.2, 2.2, 1.8, 48).translate([0, 0, z0 + 1.18]))          # centre boss
    for k in range(8):
        t = 2 * math.pi * k / 8
        parts.append(bolt_z(3.3 * math.cos(t + 0.39), 3.3 * math.sin(t + 0.39), z0 + 1.19, 0.25, 0.25))
        arm = union([box([3.8, -0.9, 0.0], [8.4, 0.9, 1.0]), box([6.4, -1.3, 0.0], [8.4, 1.3, 1.6])])
        for dx in (6.9, 7.9):
            arm = union([arm, bolt_z(dx, 0.0, 1.6, 0.25, 0.25)])
        parts.append(arm.rotate([0, 0, math.degrees(t)]).translate([0, 0, z0 - 0.01]))
    return union(parts)


def scene_coolingfan():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    _place(s, fan_blade_rack(), "Cocoa Brown", (CF_RACK, "Light Gray"), 32.0, zd)
    _place(s, fan_gearbox(), "Black", (CF_SKID, "Cobalt Blue"), 88.0, zd)
    _place(s, fan_hub(), "Cocoa Brown", (CF_PAL, "Silver"), 124.0, zd)
    return s


# ================================================================== 9. spent fuel cask
CK_R, CK_L = 9.6, 56.0       # body radius, body length (x 0 .. CK_L, the necks beyond)
CK_NECK = 6.0                # the necks the impact limiters fit over
CK_AXIS = 15.6               # the cask's axis above the cradle's bottom, assembled


def _cask(half):
    """One half of the cask body (axis on x, split at z = 0): the shell with its circumferential
    cooling fins, the forged end rings, the necks at both ends that the impact limiters fit over, the
    two pairs of trunnions, the drain and vent port covers and the nameplate."""
    keep = (lambda m: upper(m)) if half > 0 else (lambda m: m ^ box([-500, -500, -500], [500, 500, 0.0]))
    sgz = 1.0 if half > 0 else -1.0
    prof = [(-CK_NECK, 0.0), (-CK_NECK, CK_R - 1.2), (0.0, CK_R - 1.2), (0.0, CK_R + 0.6), (3.0, CK_R + 0.6), (3.0, CK_R),
            (CK_L - 3.0, CK_R), (CK_L - 3.0, CK_R + 0.6), (CK_L, CK_R + 0.6), (CK_L, CK_R - 1.2), (CK_L + CK_NECK, CK_R - 1.2),
            (CK_L + CK_NECK, 0.0)]
    parts = [rev_x(prof, 144)]
    for x in np.arange(13.0, CK_L - 12.9, 1.3):                                        # cooling fins
        parts.append(cyl_x(x, x + 0.55, 0.0, 0.0, CK_R + 1.3, 144))
    for x in (8.5, CK_L - 8.5):                                                        # trunnions, at the joint
        for sg in (-1.0, 1.0):
            ya, yb = sorted((sg * (CK_R - 0.5), sg * (CK_R + 3.2)))
            parts.append(cyl_y(ya, yb, x, 0.0, 2.2, 48))
            yc0, yc1 = sorted((sg * (CK_R + 3.19), sg * (CK_R + 3.7)))
            parts.append(cyl_y(yc0, yc1, x, 0.0, 2.7, 48))
            ya2, yb2 = sorted((sg * (CK_R - 0.5), sg * (CK_R + 0.8)))
            parts.append(cyl_y(ya2, yb2, x, 0.0, 3.4, 48))                              # trunnion base plate
    for x in (5.5, CK_L - 5.5):                                                        # port covers on the end rings
        cov = union([M.cylinder(0.9, 1.0, 1.0, 32).translate([0, 0, CK_R - 0.3])] +
                    [bolt_z(0.75 * math.cos(2 * math.pi * k / 4), 0.75 * math.sin(2 * math.pi * k / 4), CK_R + 0.6, 0.14, 0.15) for k in range(4)])
        parts.append(radial(cov, 90.0 * sgz).translate([x, 0, 0]))
    if half > 0:
        parts.append(box([0.6, -1.3, CK_R + 0.5], [2.4, 1.3, CK_R + 0.8]))               # nameplate on the end ring
    return keep(union(parts))


@solid
def cask_upper():
    """The cask body's upper half, lying on its joint face."""
    return _cask(1)


@solid
def cask_lower():
    """The cask body's lower half, turned over onto its joint face."""
    return _cask(-1).rotate([180, 0, 0])


@solid
def impact_limiter():
    """An impact limiter, printed standing on its outer face: the drum of crushable foam in its steel
    skin, the chamfered outer edge, the socket that fits over the cask's neck, the lifting lugs and the
    stencil plate. Light gray."""
    R, H = 13.6, 11.0
    prof = [(0.0, 0.0), (R - 2.0, 0.0), (R, 2.0), (R, H), (0.0, H)]
    m = M.revolve(CS([np.array(prof, float)]), 144)
    m = m - M.cylinder(CK_NECK + 0.2, CK_R - 1.2 + 0.15, CK_R - 1.2 + 0.15, 144).translate([0, 0, H - CK_NECK])   # socket
    parts = [m]
    for k in range(4):                                                                 # skin seams and lifting lugs
        t = math.pi / 4 + k * math.pi / 2
        parts.append(box([R - 0.1, -0.2, 2.0], [R + 0.25, 0.2, H]).rotate([0, 0, math.degrees(t)]))
    for sg in (-1.0, 1.0):
        lug = union([box([-0.5, sg * (R - 2.5) - 1.0, H - 0.01], [0.5, sg * (R - 2.5) + 1.0, H + 1.0]),
                     cyl_x(-0.5, 0.5, sg * (R - 2.5), H + 1.0, 1.0, 24)])
        parts.append(lug - cyl_x(-0.6, -0.25, sg * (R - 2.5), H + 1.0, 0.42, 16) - cyl_x(0.25, 0.6, sg * (R - 2.5), H + 1.0, 0.42, 16))
    parts.append(box([R - 0.2, -2.5, 4.0], [R + 0.2, 2.5, 8.0]).rotate([0, 0, 90.0]))  # stencil plate
    return union(parts)


@solid
def cask_cradle():
    """The cask's cradle: a heavy steel frame with four trunnion pedestals (their caps off, so the
    trunnions drop into the cups), beams under them, tie-down lugs."""
    L, yb, h = CK_L + 6.0, CK_R + 2.3, 3.0
    parts = []
    for sg in (-1.0, 1.0):                                                             # main beams, webs grooved outside
        beam = box([0.0, sg * yb - 1.8, 0.0], [L, sg * yb + 1.8, h])
        ya, yb2 = sorted((sg * (yb + 1.81), sg * (yb + 1.4)))
        parts.append(beam - box([1.0, ya, 0.7], [L - 1.0, yb2, h - 0.7]))
    for x in (1.2, 16.0, 31.0, 46.0, L - 1.2):
        parts.append(box([x - 1.2, -yb, 0.0], [x + 1.2, yb, h]))
    xo = 3.0                                                                           # the body's x = 0 on the cradle
    for x in (8.5, CK_L - 8.5):                                                        # trunnion pedestals
        xc = xo + x
        for sg in (-1.0, 1.0):
            yc = sg * (CK_R + 2.3)
            ped = M.batch_hull([box([xc - 3.2, yc - 1.8, h - 0.01], [xc + 3.2, yc + 1.8, h]),
                                box([xc - 2.6, yc - 1.0, CK_AXIS - 2.81], [xc + 2.6, yc + 1.0, CK_AXIS - 2.8])])
            ped = union([ped, box([xc - 2.6, yc - 1.0, CK_AXIS - 2.81], [xc + 2.6, yc + 1.0, CK_AXIS + 0.6])])
            ped = ped - cyl_y(yc - 1.1, yc + 1.1, xc, CK_AXIS, 2.25, 48)
            parts.append(ped)
            for dx in (-2.0, 2.0):
                parts.append(bolt_z(xc + dx, yc, CK_AXIS + 0.6, 0.3, 0.3))
    for x in (2.5, L - 2.5):
        for sg in (-1.0, 1.0):
            yl = sg * (yb + 0.6)
            lug = union([box([x - 0.5, yl - 0.9, h - 0.01], [x + 0.5, yl + 0.9, h + 0.8]), cyl_x(x - 0.5, x + 0.5, yl, h + 0.8, 0.9, 20)])
            parts.append(lug - cyl_x(x - 0.6, x - 0.25, yl, h + 0.8, 0.4, 12) - cyl_x(x + 0.25, x + 0.6, yl, h + 0.8, 0.4, 12))
    return union(parts)


def scene_cask():
    L = ft(50.0)
    s = F._car(L, "car_black", W=ft(10.5))
    zd = F.deck()
    cr = cask_cradle()
    b = cr.bounding_box()
    x0 = L / 2 - (b[0] + b[3]) / 2
    F._put(s, "Black", cr.translate([x0, 0.0, zd]))
    for m in (_cask(1), _cask(-1)):
        F._put(s, "Silver", m.translate([x0 + 3.0, 0.0, zd + CK_AXIS]))
    lim = impact_limiter()
    H = 11.0
    F._put(s, "Light Gray", lim.rotate([0, 90, 0]).translate([x0 + 3.0 - H, 0.0, zd + CK_AXIS]))           # socket over the front neck
    F._put(s, "Light Gray", lim.rotate([0, -90, 0]).translate([x0 + 3.0 + CK_L + H, 0.0, zd + CK_AXIS]))     # and the rear
    return s


# ================================================================== 10. wind turbine gearbox
WG_AXIS = 14.8               # the gearbox's axis above the frame's bottom, assembled
WG_PROFILE = [(0.0, 0.0), (0.0, 6.5), (1.2, 6.5), (1.2, 5.0), (4.0, 5.0), (4.0, 11.6), (5.0, 11.6), (5.0, 11.0),
              (15.0, 11.0), (15.0, 11.6), (16.0, 11.6), (16.0, 8.5), (24.0, 8.5), (24.0, 9.0), (25.0, 9.0), (25.0, 8.0),
              (33.0, 8.0), (33.0, 0.0)]
WG_ARM_X = 11.0              # the torque arms' bushings
WG_ARM_Y = 15.0


def _wind_gearbox(half):
    """One half of a wind turbine gearbox (axis on x, split at z = 0): the main shaft flange with its
    bolt circle, the first planetary stage's ring gear housing with its flanges, inspection covers
    and lifting lugs, the second stage, the parallel stage's housing, the high-speed shaft and brake
    disc, the torque arms with their elastomer bushing housings, the oil filter and its line."""
    keep = (lambda m: upper(m)) if half > 0 else (lambda m: m ^ box([-500, -500, -500], [500, 500, 0.0]))
    sgz = 1.0 if half > 0 else -1.0
    parts = [rev_x(WG_PROFILE, 144)]
    for x0, x1, rf in ((4.0, 5.0, 11.6), (15.0, 16.0, 11.6), (24.0, 25.0, 9.0)):        # flange bolts
        n = int(2 * math.pi * rf / 1.3)
        for k in range(n):
            t = 2 * math.pi * (k + 0.5) / n
            y, z = (rf - 0.4) * math.cos(t), (rf - 0.4) * math.sin(t)
            if z * sgz > 0.4:
                parts.append(bolt_x(x0, y, z, -1, 0.2))
                parts.append(bolt_x(x1, y, z, 1, 0.2))
    for k in range(12):                                                                # main shaft flange bolts
        t = 2 * math.pi * (k + 0.5) / 12
        y, z = 5.4 * math.cos(t), 5.4 * math.sin(t)
        if z * sgz > 0.4:
            parts.append(bolt_x(0.0, y, z, -1, 0.3))
    za, zb = sorted((0.0, sgz * 1.6))
    for sg in (-1.0, 1.0):                                                             # torque arms
        arm = cs_union([CS.square((8.0, 7.0)).translate((WG_ARM_X - 4.0, 8.0 if sg > 0 else -15.0)),
                        circle((WG_ARM_X, sg * WG_ARM_Y), 3.2, 48)]).hull()
        parts.append(ext_z(arm, za, zb))
        zc0, zc1 = sorted((0.0, sgz * 3.2))
        parts.append(ext_z(circle((WG_ARM_X, sg * WG_ARM_Y), 2.6, 48), zc0, zc1))       # bushing housing
        zi0, zi1 = sorted((0.0, sgz * 3.6))
        parts.append(ext_z(circle((WG_ARM_X, sg * WG_ARM_Y), 1.4, 32), zi0, zi1))       # the bushing's sleeve
    parts.append(keep(cyl_x(25.0, 33.0, 0.0, 0.0, 8.0, 96)))
    if half > 0:
        parts.append(box([25.0, -6.6, 0.0], [33.0, 6.6, 10.6]))                        # parallel stage housing
        parts.append(M.batch_hull([box([25.0, -6.6, 10.59], [33.0, 6.6, 10.6]), box([25.6, -6.0, 11.2], [32.4, 6.0, 11.21])]))
        parts.append(along_x(tear((0.0, 8.0), 1.3, 32), 32.99, 37.6))                  # high-speed shaft
        parts.append(cyl_x(35.2, 35.8, 0.0, 8.0, 3.8, 64))                             # brake disc
        parts.append(along_x(keel(0.0, 8.0, 3.8, 0.0), 35.2, 35.8))
        parts.append(box([34.8, -1.4, 11.0], [36.2, 1.4, 12.6]))                       # brake caliper
        parts.append(box([34.8, -0.6, 8.0], [35.21, 0.6, 11.01]))
        for x in (8.0, 12.0):                                                          # inspection covers on stage 1
            parts.append(box([x - 1.6, -2.4, 10.7], [x + 1.6, 2.4, 11.4]))
            for dx in (-1.2, 1.2):
                for dy in (-1.9, 1.9):
                    parts.append(bolt_z(x + dx, dy, 11.4, 0.18, 0.2))
        for x in (6.2, 13.8):                                                          # lifting lugs
            lug = union([box([x - 0.5, -1.2, 10.4], [x + 0.5, 1.2, 12.4]), cyl_x(x - 0.5, x + 0.5, 0.0, 12.4, 1.2, 24)])
            parts.append(lug - cyl_x(x - 0.6, x - 0.25, 0.0, 12.4, 0.5, 16) - cyl_x(x + 0.25, x + 0.6, 0.0, 12.4, 0.5, 16))
        parts.append(M.cylinder(4.2, 1.6, 1.6, 40).translate([20.0, 0.0, 8.2]))        # oil filter
        parts.append(M.cylinder(0.6, 1.9, 1.9, 40).translate([20.0, 0.0, 12.39]))
        parts.append(along_x(tear((-2.4, 11.0), 0.5, 16), 12.0, 20.0))                # its line to stage 1
        parts.append(M.cylinder(11.0 - 8.3, 0.5, 0.5, 16).translate([20.0, -2.4, 8.3]))
    else:
        for x, zp in ((8.0, -11.4), (20.0, -8.9), (29.0, -8.4)):                        # drain plugs underneath
            parts.append(M.cylinder(0.5, 0.6, 0.6, 6).translate([x, 0.0, zp]))
    return keep(union(parts))


@solid
def wg_upper():
    """The gearbox's upper half, lying on its joint face."""
    return _wind_gearbox(1)


@solid
def wg_lower():
    """The gearbox's lower half, turned over onto its joint face."""
    return _wind_gearbox(-1).rotate([180, 0, 0])


@solid
def wg_frame():
    """The gearbox's transport frame: a welded base of two box beams and cross members, the two
    pedestals the torque arms' bushings sit on, a saddle under the second stage, tie-down lugs and
    lashing points. Painted yellow."""
    L, yb, h = 40.0, 7.0, 2.4
    xo = 3.0                                                                           # the gearbox's x = 0 on the frame
    parts = []
    for sg in (-1.0, 1.0):
        parts.append(box([0.0, sg * yb - 1.2, 0.0], [L, sg * yb + 1.2, h]))
    for x in (1.2, 9.0, 23.0, 31.0, L - 1.2):
        parts.append(box([x - 1.2, -yb, 0.0], [x + 1.2, yb, h]))
    for sg in (-1.0, 1.0):                                                             # torque arm pedestals
        yc = sg * WG_ARM_Y
        parts.append(box([xo + WG_ARM_X - 4.0, min(sg * yb, yc + 3.2 * sg), 0.0], [xo + WG_ARM_X + 4.0, max(sg * yb, yc + 3.2 * sg), h]))
        ped = M.batch_hull([box([xo + WG_ARM_X - 4.0, yc - 3.2, h - 0.01], [xo + WG_ARM_X + 4.0, yc + 3.2, h]),
                            box([xo + WG_ARM_X - 3.0, yc - 2.8, WG_AXIS - 3.6 - 1.0], [xo + WG_ARM_X + 3.0, yc + 2.8, WG_AXIS - 3.6 - 0.99])])
        ped = union([ped, box([xo + WG_ARM_X - 3.0, yc - 2.8, WG_AXIS - 3.6 - 1.0], [xo + WG_ARM_X + 3.0, yc + 2.8, WG_AXIS - 3.6])])
        parts.append(ped)
        for dx in (-2.4, 2.4):
            for dy in (-2.4, 2.4):
                parts.append(bolt_z(xo + WG_ARM_X + dx * 0.9, yc + dy * 0.9, WG_AXIS - 3.6, 0.25, 0.25))
    xs = xo + 20.0                                                                     # saddle under the second stage
    r = 8.5
    sad = box([xs - 1.4, -6.0, h - 0.01], [xs + 1.4, 6.0, WG_AXIS - r * math.cos(math.radians(40.0))])
    parts.append(sad - cyl_x(xs - 1.5, xs + 1.5, 0.0, WG_AXIS, r, 96))
    for x in (2.5, L - 2.5):
        for sg in (-1.0, 1.0):
            lug = union([box([x - 0.5, sg * yb - 0.9, h - 0.01], [x + 0.5, sg * yb + 0.9, h + 0.8]), cyl_x(x - 0.5, x + 0.5, sg * yb, h + 0.8, 0.9, 20)])
            parts.append(lug - cyl_x(x - 0.6, x - 0.25, sg * yb, h + 0.8, 0.4, 12) - cyl_x(x + 0.25, x + 0.6, sg * yb, h + 0.8, 0.4, 12))
    return union(parts)


def scene_windgearbox():
    L = ft(40.0)
    s = F._car(L, "car_black", W=ft(10.5))
    zd = F.deck()
    fr = wg_frame()
    b = fr.bounding_box()
    x0 = L / 2 - (b[0] + b[3]) / 2
    F._put(s, "Sunflower Yellow", fr.translate([x0, 0.0, zd]))
    for m in (_wind_gearbox(1), _wind_gearbox(-1)):
        F._put(s, "Light Gray", m.translate([x0 + 3.0, 0.0, zd + WG_AXIS]))
    return s


SCENES = {"gasturbine": scene_gasturbine, "stturbine": scene_stturbine, "hydro": scene_hydro, "breakers": scene_breakers,
          "switches": scene_switches, "towersteel": scene_towersteel,
          "capacitors": scene_capacitors, "coolingfan": scene_coolingfan,
          "cask": scene_cask, "windgearbox": scene_windgearbox}
