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
from .flatloads3b import boss_x, cyl_y, handwheel, oil_skid
from .locoengine import bolt_x, bolt_z, cyl_x, ext_z, rrect, tear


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
    s = F._car(L, "car_black", kind="depressed", well=ft(30.0), W=ft(10.0))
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
        blade = box([-0.75, -0.18, 4.7], [0.75, 0.18, rt + 0.05]).rotate([0, 0, 50.0 if i % 2 == 0 else 55.0])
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


def scene_stturbine():
    L = ft(50.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    cr = st_cradle()
    b = cr.bounding_box()
    x0 = L / 2 - (b[0] + b[3]) / 2
    F._put(s, "Black", cr.translate([x0, 0.0, zd]))
    for m in (_st_rotor(1), _st_rotor(-1)):
        F._put(s, "Silver", m.translate([x0 + 2.0, 0.0, zd + ST_AXIS]))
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


SCENES = {"gasturbine": scene_gasturbine, "stturbine": scene_stturbine, "hydro": scene_hydro}
