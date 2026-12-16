"""Flatcar loads: the farm, grain and brewery batch (LOADS_FARM.md), for the 0.4 mm nozzle at 0.20 mm
layers, so they print on the P2S and P1S as well as the H2C. Every overhang 45 degrees or less, nothing
floating, one colour change at most per piece. Generic equipment: no maker's names, colours only.

  hay        round hay bales, net-wrapped and white-wrapped, standing on end
  cornhead   two 8-row corn heads (combine headers) on timber blocking
  binkit     a grain bin kit: corrugated wall-sheet bundles, roof-panel bundles, stiffener bundles, a crate
  fermenter  a cylindroconical brewery fermenter lying on two cradles, printed in halves
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, ft, inch, poly, union
from . import flatloads as F
from .details import _rbox
from .flatloads2 import _place, along_x, flip, solid
from .flatloads3b import cyl_y
from .flatloads3c import radial, rev_x, upper
from .flatloads4 import lower, saddle, rev_z
from .locoengine import cyl_x
from . import packparts as P


# ================================================================== 1. round hay bales
BALE_D = ft(5.0)             # a 5 x 5 ft round bale
BALE_W = ft(5.0)


def round_bale(kind="net", seed=1, d=BALE_D, w=BALE_W):
    """A round bale standing on one end (its axis up), as it prints: the side bulges a little and is
    out of round, ringed with the net wrap's grooves (each groove's upper face at 42 degrees, so it
    prints); the top end shows the roll's spiral as rings, dished a little at the core, with a soft
    shoulder. ``kind`` "film": a bale in stretch film, smooth with the film's overlap ridges and a flatter
    end. The foot is chamfered 0.4 mm against elephant's foot."""
    rng = np.random.default_rng(seed)
    r, h = d / 2, w
    bulge = 0.35 if kind == "net" else 0.25
    rz = lambda z: r + bulge * math.sin(math.pi * z / h)
    pts = [(0.0, 0.0), (r - 0.4, 0.0), (rz(0.4), 0.4)]
    if kind == "net":
        for z in np.arange(1.2, h - 1.0, 1.1):
            rr = rz(z)
            pts += [(rr, z - 0.15), (rr - 0.12, z), (rr, z + 0.15)]
    else:
        for z in (h * 0.3, h * 0.62):                   # the film's overlaps: a step out, back at 45 degrees
            rr = rz(z)
            pts += [(rr, z - 0.15), (rr + 0.2, z + 0.05), (rr + 0.2, z + 0.25), (rr, z + 0.45)]
    pts += [(rz(h - 0.7), h - 0.7), (r - 0.25, h - 0.2), (r - 0.75, h)]
    step = 0.75 if kind == "net" else 1.6
    for rr in np.arange(r - 1.4, 1.2, -step):          # the spiral of the roll, as rings in the end
        pts += [(rr + 0.22, h), (rr, h - (0.16 if kind == "net" else 0.08)), (rr - 0.22, h)]
    pts += [(0.9, h - 0.05), (0.0, h - 0.3)]
    m = M.revolve(CS([np.array(pts, float)]), 96)
    sx, sy = 1.0 + rng.uniform(-0.035, 0.035), 1.0 + rng.uniform(-0.035, 0.035)
    m = m.scale([sx, sy, 1.0]).rotate([0, 0, rng.uniform(0, 360)])
    if kind == "net":                                   # the net's tail, loose down the side
        a = rng.uniform(0, 2 * math.pi)
        tail = box([r - 0.2, -1.6, h * 0.35], [r + 0.3, 1.6, h - 1.2]).rotate([0, 0, math.degrees(a)])
        m = m + (tail ^ M.cylinder(h, r * max(sx, sy) + 0.3, r * max(sx, sy) + 0.3, 96))
    return m


@solid
def bale_net():
    return round_bale("net", 3)


@solid
def bale_film():
    return round_bale("film", 5)


def scene_hay():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    xs = np.linspace(2.0 + BALE_D / 2, L - 2.0 - BALE_D / 2, 6)
    k = 0
    for i, x in enumerate(xs):
        for y in (-BALE_D / 2 - 0.3, BALE_D / 2 + 0.3):
            film = k in (2, 5, 6, 9)
            m = round_bale("film" if film else "net", 11 + k)
            F._put(s, "White" if film else "Desert Tan", m.translate([x, y, zd]))
            k += 1
    return s


# ================================================================== 2. corn heads
CH_W = ft(20.0)              # an 8-row corn head on 30 in rows: 20 ft across
CH_ROW = inch(30.0)
CH_D = ft(10.0)              # tips to back sheet
CH_H = ft(4.4)


def _snout(x, big=False):
    """A row divider's hood: a rounded wedge from its point at the front to the full hood at the
    trough, flat underneath (it prints on its belly)."""
    w1 = 6.2 if big else 5.6
    st = [(0.0, 0.9, 1.1), (6.0, 2.6, 3.6), (14.0, 4.4, 6.6), (21.5, w1, 9.6)]
    pts = []
    for y, w, hgt in st:
        for a in np.linspace(0.0, math.pi, 9):        # a rounded hood: half an ellipse over the belly
            pts += [(x - math.cos(a) * w / 2, y, math.sin(a) * hgt)]
        pts += [(x - w / 2, y, 0.0), (x + w / 2, y, 0.0)]
    m = M.hull_points(pts)
    seam = box([x - 5, 12.6, 0.0], [x + 5, 12.9, 20.0]) - box([x - 5, 12.0, 0.0], [x + 5, 13.5, 1.0])   # the hood's hinge line
    return m - seam


@solid
def corn_head():
    """An 8-row corn head (a combine's header) as it ships, lying on its skid shoes: nine row-divider
    hoods, the deck plates between them with each row's snapping slot, the cross auger in its trough
    with its flights, the back sheet with the feeder-house opening and its frame, the drive shaft
    along the top, the end shields and the skid shoes. One colour; printed on its belly."""
    W, D, H = CH_W, CH_D, CH_H
    x0 = 1.5
    parts = []
    for i in range(9):
        parts.append(_snout(x0 + i * (W - 3.0) / 8, big=i in (0, 8)))
    deck = box([x0, 9.0, 0.0], [x0 + W - 3.0, 22.0, 2.2])
    for i in range(8):                                  # snapping slots between the hoods
        xc = x0 + (i + 0.5) * (W - 3.0) / 8
        deck = deck - M.hull_points([(xc - 0.5, 9.5, 2.3), (xc + 0.5, 9.5, 2.3), (xc - 0.5, 21.0, 2.3), (xc + 0.5, 21.0, 2.3),
                                     (xc - 0.05, 9.5, 1.6), (xc + 0.05, 9.5, 1.6), (xc - 0.05, 21.0, 1.6), (xc + 0.05, 21.0, 1.6)])
    parts.append(deck)
    # the cross auger's trough: a solid block with a half-round channel
    ty0, ty1, ax_y, ax_z, tr = 21.0, 30.0, 25.6, 9.4, 4.2
    trough = box([0.0, ty0, 0.0], [W, ty1, ax_z]) - cyl_x(1.2, W - 1.2, ax_y, ax_z, tr, 64)
    parts.append(trough)
    pitch = 2.6
    for xf in np.arange(2.4, W - 2.0, pitch):           # the auger's flights, standing in the trough
        if abs(xf - W / 2) < 5.5:
            continue                                    # paddles at the centre, not flights
        fl = cyl_x(xf, xf + 0.9, ax_y, ax_z, tr - 0.02, 48) ^ box([xf - 1, ty0, ax_z - tr], [xf + 2, ty1, ax_z + 2.2])
        parts.append(fl)
    tube = cyl_x(1.2, W - 1.2, ax_y, ax_z, 1.5, 32)
    keelw = box([1.2, ax_y - 0.45, ax_z - tr], [W - 1.2, ax_y + 0.45, ax_z])      # a web under the tube, down to the trough
    parts += [tube, keelw]
    for xp in (W / 2 - 3.6, W / 2 - 1.2, W / 2 + 1.2, W / 2 + 3.6):              # retracting fingers' paddles at the centre
        parts.append(box([xp - 0.4, ax_y - 0.5, ax_z - tr], [xp + 0.4, ax_y + 0.5, ax_z + 2.6]))
    # the back sheet with the feeder opening's frame, the top rail and the uprights
    back = box([0.0, ty1 - 0.01, 0.0], [W, ty1 + 1.3, H])
    opening = box([W / 2 - 7.5, ty1 - 0.4, 3.0], [W / 2 + 7.5, ty1 + 0.6, 11.4])
    back = back - opening
    frame = box([W / 2 - 8.6, ty1 + 1.29, 2.0], [W / 2 + 8.6, ty1 + 2.2, 12.6]) - box([W / 2 - 7.6, ty1 + 1.0, 3.0], [W / 2 + 7.6, ty1 + 3.0, 11.6])
    parts += [back, frame]
    parts.append(box([0.0, ty1 - 1.0, H - 1.0], [W, ty1 + 2.0, H]))               # top rail
    parts.append(M.hull_points([(x, y, z) for x in (0.0, W) for y in (ty1 + 1.29, ty1 + 2.1) for z in (H - 1.0, H - 1.0)] +
                               [(x, ty1 + 1.29, H - 1.9) for x in (0.0, W)]))     # its 45 degree underside
    for xu in (2.0, W / 2 - 13.0, W / 2 + 13.0, W - 2.0):                         # back uprights
        parts.append(box([xu - 0.8, ty1 + 1.29, 0.0], [xu + 0.8, ty1 + 2.6, H - 1.0]))
    shaft = cyl_x(0.5, W - 0.5, ty1 - 0.2, H + 0.75, 0.75, 16)                    # the drive shaft along the top
    parts.append(shaft)
    for xb in (3.0, W / 2 - 13.0, W / 2 + 13.0, W - 3.0):
        parts.append(box([xb - 0.6, ty1 - 1.2, H - 0.01], [xb + 0.6, ty1 + 0.8, H + 1.2]))   # its bearings
    for xg in [x0 + (i + 0.5) * (W - 3.0) / 8 for i in range(8)]:                 # row gearboxes on the trough's front lip
        parts.append(_rbox(xg - 1.2, ty0 - 1.6, 2.1, xg + 1.2, ty0 + 0.2, 5.4, 0.3))
    for xe, sg in ((0.0, 1), (W, -1)):                                            # end shields
        parts.append(M.hull_points([(xx, y, z) for y, z in ((17.0, 0.0), (ty1 + 1.3, 0.0), (ty1 + 1.3, H), (ty0, H), (17.0, 6.0))
                                    for xx in (xe, xe + sg * 1.0)]))
    for xs in (6.0, W - 6.0):                                                     # skid shoes
        parts.append(box([xs - 1.0, 10.0, 0.0], [xs + 1.0, ty1 + 2.6, 0.9]))
    return union(parts)


def header_block():
    """Timber blocking under a corn head: a 6 x 8 in timber with a 45 degree chamfered cleat."""
    L = CH_D + 6.0
    t = box([0.0, 0.0, 0.0], [L, 2.4, 1.8])
    for x in (1.0, L - 1.0):
        t = t + M.hull_points([(x - 0.6, 0.2, 1.79), (x + 0.6, 0.2, 1.79), (x - 0.6, 2.2, 1.79), (x + 0.6, 2.2, 1.79),
                               (x - 0.2, 0.5, 2.5), (x + 0.2, 0.5, 2.5), (x - 0.2, 1.9, 2.5), (x + 0.2, 1.9, 2.5)])
    grain = union([box([-0.1, 0.0, z - 0.06], [L + 0.1, 0.12, z + 0.06]) for z in (0.6, 1.2)])
    return t - grain


def scene_cornhead():
    L = ft(53.5)
    s = F._car(L, "ttx_yellow", W=ft(10.0))
    zd = F.deck()
    m = corn_head()
    for i, (xc, col) in enumerate(((L / 2 - CH_W / 2 - 3.0, "Red"), (L / 2 + CH_W / 2 + 3.0, "Mistletoe Green"))):
        for dx in (-CH_W / 2 + 8.0, CH_W / 2 - 8.0):
            F._put(s, "Cocoa Brown", header_block().rotate([0, 0, 90]).translate([xc + dx + 1.2, -(CH_D + 6.0) / 2 + 2.0, zd]))
        hd = m.rotate([0, 0, 0 if i == 0 else 180])
        b = hd.bounding_box()
        F._put(s, col, hd.translate([xc - (b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, zd + 1.8 - b[2]]))
    return s


# ================================================================== 3. grain bin kit
BIN_SKID = 1.2               # timber skids, then the galvanized steel
SHEET_L = ft(9.6)            # a wall sheet: 9 ft 6 in long, 44 in high
SHEET_W = inch(44.0)


def _skids(L, W, n=3, w=1.4):
    xs = np.linspace(w / 2 + 0.6, L - w / 2 - 0.6, n)
    return [box([x - w / 2, -0.4, 0.0], [x + w / 2, W + 0.4, BIN_SKID + 0.01]) for x in xs]


@solid
def sheet_bundle(n=14, seed=1):
    """A bundle of corrugated bin wall sheets on three skids: every sheet's edge as a line on the sides,
    a little ragged, the bolt-hole rows at the sheet's ends, and two steel bands. Printed upside down
    (its top on the plate, like the lumber bundles), so no bundle stands on thin skids: the steel
    prints first and the skids above steel_top(piece)."""
    rng = np.random.default_rng(seed)
    L, W = SHEET_L, SHEET_W
    t = 0.32
    z0 = BIN_SKID
    parts = []
    for k in range(n):
        dx, dy = rng.uniform(-0.15, 0.15), rng.uniform(-0.12, 0.12)
        parts.append(box([dx, dy, z0 + k * t], [L + dx, W + dy, z0 + (k + 1) * t + 0.01]))
    top = z0 + n * t
    holes = []
    for x in (0.9, L - 0.9):
        for y in np.arange(1.2, W - 0.8, 1.5):
            holes.append(M.cylinder(0.5, 0.25, 0.25, 8).translate([x, y, top - 0.1]))
    bands = []
    for x in (L * 0.27, L * 0.73):
        bands.append(box([x - 0.35, -0.3, z0], [x + 0.35, W + 0.3, top]))
    return flip(union(parts + bands + _skids(L, W)) - union(holes))


@solid
def roof_bundle(n=12, seed=2):
    """A bundle of tapered roof panels on skids: each panel narrowing to its peak end, the stack's
    edges stepping a little, the rib up each panel's side flange on top, and two bands."""
    rng = np.random.default_rng(seed)
    L, W0, W1 = ft(13.0), ft(3.3), ft(0.9)
    t = 0.34
    z0 = BIN_SKID
    parts = []
    for k in range(n):
        d = rng.uniform(-0.1, 0.1)
        parts.append(M.extrude(CS([np.array([(d, -W0 / 2), (L + d, -W1 / 2), (L + d, W1 / 2), (d, W0 / 2)], float)]),
                               t + 0.01).translate([0, 0, z0 + k * t]))
    top = z0 + n * t
    ribs = []                                            # the top panel's side flanges and centre rib, pressed in
    for sg in (-1, 1):
        ribs.append(M.extrude(CS([np.array([(0.4, sg * (W0 / 2 - 0.5)), (L - 0.4, sg * (W1 / 2 - 0.3)),
                                            (L - 0.4, sg * (W1 / 2 - 0.7)), (0.4, sg * (W0 / 2 - 1.0))], float)]), 1.0).translate([0, 0, top - 0.25]))
    ribs.append(box([0.6, -0.25, top - 0.25], [L - 0.8, 0.25, top + 1]))
    for x in (L * 0.25, L * 0.68):
        w = W0 + (W1 - W0) * x / L
        parts.append(box([x - 0.35, -w / 2 - 0.3, z0], [x + 0.35, w / 2 + 0.3, top]))
    skids = [box([x - 0.7, -W0 / 2 - 0.3, 0.0], [x + 0.7, W0 / 2 + 0.3, z0 + 0.01]) for x in (1.2, L * 0.5, L - 1.6)]
    return flip(union(parts + skids) - union(ribs))


@solid
def stiffener_bundle(seed=3):
    """A bundle of wall stiffeners (the bin's vertical hat-section columns), 12 ft, three rows of
    four nested hats on skids, banded."""
    L = ft(12.0)
    hw, hh = 2.2, 1.3
    hat = poly([(-hw / 2, 0.0), (-hw / 2 + 0.3, 0.0), (-hw / 2 + 0.6, hh - 0.35), (hw / 2 - 0.6, hh - 0.35), (hw / 2 - 0.3, 0.0),
                (hw / 2, 0.0), (hw / 2 - 0.45, hh), (-hw / 2 + 0.45, hh)])
    z0 = BIN_SKID
    parts = []
    for row in range(3):
        for c in range(4):
            y = -1.5 * (hw + 0.1) + c * (hw + 0.1)
            parts.append(along_x(hat.translate((y, z0 + row * (hh - 0.05))), 0.0, L))
    top = z0 + 3 * (hh - 0.05) + 0.05
    Wb = 4 * (hw + 0.1)
    fill = box([0.0, -Wb / 2 + 0.2, z0], [L, Wb / 2 - 0.2, top - 0.3])          # the hats nest: solid inside
    bands = [box([x - 0.35, -Wb / 2 - 0.25, z0], [x + 0.35, Wb / 2 + 0.25, top]) for x in (L * 0.2, L * 0.5, L * 0.8)]
    skids = [box([x - 0.7, -Wb / 2 - 0.4, 0.0], [x + 0.7, Wb / 2 + 0.4, z0 + 0.01]) for x in (1.0, L / 2, L - 1.0)]
    return flip(union(parts + [fill] + bands + skids))


@solid
def hardware_crate():
    """The crate of bolts, seals, the door and the roof's peak ring: a plank crate on skids (one colour)."""
    c = P.crate(ft(5.0), ft(3.6), ft(3.0))
    b = c.bounding_box()
    skids = [box([b[0] + 0.3, y - 0.6, -0.9], [b[3] - 0.3, y + 0.6, 0.01]) for y in (b[1] + 1.4, b[4] - 1.4)]
    return flip(union([c] + skids))


def steel_top(m):
    """Where the steel ends and the skids start, in a bundle's print pose (it prints upside down)."""
    b = m.bounding_box()
    return round(math.ceil(((b[5] - b[2]) - BIN_SKID) / 0.2 - 1e-6) * 0.2, 1)      # on the layer grid; the skids' first 0.1 mm is steel-coloured, against the steel


def scene_binkit():
    L = ft(53.5)
    s = F._car(L, "car_mineral", bulkhead=ft(9.0))
    zd = F.deck()
    sb, rb, st, cr = sheet_bundle(), roof_bundle(), stiffener_bundle(), hardware_crate()
    ch = lambda m: (steel_top(m), "Cocoa Brown")
    x = 5.0
    for i in range(3):                                   # three rows of wall sheets, two high
        xc = x + SHEET_L / 2
        for j, yy in enumerate((-SHEET_W / 2 - 0.4, SHEET_W / 2 + 0.4)):
            hgt = _place(s, sb, "Silver", ch(sb), xc, zd, yy, upside=True)
            _place(s, sb, "Silver", ch(sb), xc, zd + hgt, yy, upside=True)
        x += SHEET_L + 2.0
    xr = x + ft(13.0) / 2
    for yy in (-ft(3.3) / 2 - 0.2, ft(3.3) / 2 + 0.2):
        _place(s, rb, "Silver", ch(rb), xr, zd, yy, upside=True, rz=180.0 if yy > 0 else 0.0)
    x += ft(13.0) + 2.0
    _place(s, cr, "Caramel", None, L - 5.0 - ft(5.0) / 2, zd, 0.0, upside=True)
    _place(s, st, "Silver", ch(st), x + ft(12.0) / 2 - 22.0, zd + 6.2, 0.0, upside=True)
    return s


# ================================================================== 4. brewery fermenter
FV_R = ft(5.0)               # a 10 ft cylindroconical fermenter, the widest that clears
FV_CYL = ft(26.0)
FV_CONE = FV_R / math.tan(math.radians(30.0))   # a 60 degree cone
FV_DOME = 0.3 * FV_R
FV_AXIS = FV_R + 3.4         # its axis above the cradles' feet, assembled


def _fermenter(half):
    """One half (split at its axis, z = 0) of a fermenter lying along x: the top dome at x = 0 with its
    manway collar and CIP spray ball port on the axis, the shell with the cooling jacket's three zones
    (raised bands, each with its inlet and outlet bosses), the side manway, the leg pads at the
    cone's shoulder, the 60 degree cone and its outlet valve on the axis."""
    keep = upper if half > 0 else lower
    R, Lc, Lk, Ld = FV_R, FV_CYL, FV_CONE, FV_DOME
    prof = [(-Ld, 0.0)]
    for k in range(1, 9):                                # the dished head
        a = math.pi / 2 * k / 8
        prof.append((-Ld * math.cos(a), R * math.sin(a)))
    prof += [(Lc, R), (Lc + Lk, 2.0), (Lc + Lk + 2.0, 2.0), (Lc + Lk + 2.0, 0.0)]
    m = rev_x(prof, 160)
    parts = [m]
    for xa, xb in ((4.0, 27.0), (33.0, 58.0), (64.0, Lc - 3.0)):                # jacket zones
        parts.append(cyl_x(xa, xb, 0.0, 0.0, R + 0.35, 160))
    # the manway collar on the head, with its cover
    parts.append(cyl_x(-Ld - 1.4, -Ld + 0.6, 0.0, 0.0, 5.0, 64))
    parts.append(cyl_x(-Ld - 2.0, -Ld - 1.39, 0.0, 0.0, 5.6, 64))
    for k in range(10):                                  # the cover's swing bolts
        th = 360.0 * (k + 0.5) / 10
        parts.append(radial(box([-Ld - 2.0, -0.35, 5.4], [-Ld - 0.6, 0.35, 6.1]), th))
    parts.append(cyl_x(Lc + Lk + 1.99, Lc + Lk + 4.5, 0.0, 0.0, 2.9, 48))      # the outlet valve's flange and body
    parts.append(cyl_x(Lc + Lk + 4.49, Lc + Lk + 6.5, 0.0, 0.0, 1.8, 32))
    for x0, th in ((15.0, 60.0), (45.0, 60.0), (77.0, 60.0), (15.0, -60.0), (45.0, -60.0), (77.0, -60.0)):   # jacket bosses
        parts.append(radial(M.cylinder(1.4, 0.9, 0.9, 24).translate([0, 0, R + 0.3]), th).translate([x0, 0, 0]))
    sm = M.cylinder(3.0, 4.2, 4.2, 48).scale([1.4, 1.0, 1.0]).translate([0, 0, R - 1.7])
    parts.append(radial(sm, 112.0).translate([Lc - 9.0, 0, 0]))                 # side manway
    for th in (45.0, 135.0, -45.0, -135.0):              # leg pads at the cone's shoulder
        parts.append(radial(box([-2.0, -1.6, R - 0.5], [2.0, 1.6, R + 1.0]), th).translate([Lc + 1.0, 0, 0]))
    return keep(union(parts))


@solid
def fermenter_upper():
    return _fermenter(1)


@solid
def fermenter_lower():
    return _fermenter(-1).rotate([180, 0, 0])


@solid
def fermenter_cradle():
    """A timber shipping cradle under the fermenter's shell: sill, the curved bolster cut to the
    shell with its felt pad, and blocks each side."""
    return saddle(0.0, FV_R + 0.35, FV_AXIS, 2 * FV_R + 6.0, 2.0, 40.0, 3.2)


def scene_fermenter():
    L = ft(53.5)
    s = F._car(L, "car_black", W=ft(10.5))
    zd = F.deck()
    tot = FV_DOME + FV_CYL + FV_CONE + 8.5
    x0 = L / 2 - tot / 2 + FV_DOME + 2.0
    for x in (x0 + 10.0, x0 + FV_CYL - 12.0):
        F._put(s, "Cocoa Brown", fermenter_cradle().translate([x, 0.0, zd]))
    for h in (1, -1):
        F._put(s, "Silver", _fermenter(h).translate([x0, 0.0, zd + FV_AXIS]))
    return s


SCENES = {"hay": scene_hay, "cornhead": scene_cornhead, "binkit": scene_binkit, "fermenter": scene_fermenter}
