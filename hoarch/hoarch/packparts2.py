"""Scenery pack pieces, second series: hay and feed for a farm or feedlot, lineside signal details (relay
bungalow, relay cases, switch-heater propane), and vintage gas station details. As in hoarch.packparts,
each prints in its colours with at most one filament change at a height its plate shares, needs no
supports, and stands lower than it is wide. Local z is up from the bed; HO sizes."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M

from .core import box, ft, inch, poly, union
from .details import _rbox
from .flatloads2 import keel, solid
from .flatloads3c import rev_x
from .locoengine import cyl_x
from .storefront import text_cs

# change heights (the colour above starts here)
BUNK_RUNNER = 2.0         # feed bunk: runners, then the trough
BUNGALOW_PAD = 1.4        # relay bungalow: concrete pad, then the aluminium house
CASE_PAD = 1.4            # relay cases: concrete pad, then the cases
LPG_PLINTH = 4.0          # switch-heater tank: concrete cradle to its 45 degree line, then the white tank
ISLAND = 1.2              # pump island: concrete, then the pumps


def _face_text(text, cap, x, z, y, depth=0.3, font="sans"):
    """Raised letters on a face looking -y at ``y``, centred on x, their foot at z."""
    cs = text_cs(text, cap, font, grow=0.1)
    b = cs.bounds()
    cs = cs.translate((x - (b[0] + b[2]) / 2, z - b[1]))
    return M.extrude(cs, depth + 0.01).rotate([90, 0, 0]).translate([0, y + 0.01, 0])


# ================================================================== hay and feed
@solid
def square_bale_stack(seed=21):
    """A stack of small square bales (14 x 18 x 36 in), three courses cross-tied as a farmer stacks them:
    six along, six across, four along on top. Every bale a little off size and off square, its two twines
    along the top and down the ends, and the flakes showing as grooves across it."""
    rng = np.random.default_rng(seed)
    bl, bw, bh = inch(36), inch(18), inch(14)
    parts, cuts = [], []

    def bale(x, y, z, along):
        l, w = (bl, bw) if along else (bw, bl)
        l += rng.uniform(-0.25, 0.1)
        w += rng.uniform(-0.15, 0.05)
        x += rng.uniform(-0.12, 0.12)
        y += rng.uniform(-0.12, 0.12)
        b = _rbox(x, y, z, x + l, y + w, z + bh + rng.uniform(-0.05, 0.1), 0.35)
        parts.append(b)
        zt = z + bh
        if along:
            for yy in (y + w * 0.28, y + w * 0.72):          # twines
                parts.append(box([x + 0.2, yy - 0.25, zt - 0.2], [x + l - 0.2, yy + 0.25, zt + 0.12]))
            for xx in np.arange(x + 0.9, x + l - 0.6, 0.95):  # flakes
                cuts.append(box([xx - 0.07, y - 1, zt - 0.14], [xx + 0.07, y + w + 1, zt + 1]))
        else:
            for xx in (x + l * 0.28, x + l * 0.72):
                parts.append(box([xx - 0.25, y + 0.2, zt - 0.2], [xx + 0.25, y + w - 0.2, zt + 0.12]))
            for yy in np.arange(y + 0.9, y + w - 0.6, 0.95):
                cuts.append(box([x - 1, yy - 0.07, zt - 0.14], [x + l + 1, yy + 0.07, zt + 1]))

    for i in range(3):                                        # course 1: six along
        for j in range(2):
            bale(i * bl, j * bw, 0.0, True)
    for i in range(6):                                        # course 2: six across
        bale(i * bl / 2, 0.0, bh - 0.05, False)
    for i in range(2):                                        # course 3: four along, set in
        for j in range(2):
            bale(bl * 0.5 + i * bl, j * bw, 2 * bh - 0.1, True)
    return union(parts) - union(cuts)


@solid
def stock_tank():
    """A galvanized round-end stock tank (2 x 2 x 6 ft): rolled rim (its underside at 45 degrees), two
    pressed ribs round the wall, the drain plug, and the water's surface a little below the rim."""
    L, W, H = ft(6.0), ft(2.0), ft(2.0)
    r = W / 2
    outline = lambda o: CS.hull(CS.circle(r + o, 48).translate((r, 0.0)) + CS.circle(r + o, 48).translate((L - r, 0.0)))
    body = M.extrude(outline(0.0), H)
    inner = M.extrude(outline(-0.8), H).translate([0, 0, 1.2])
    body = body - inner
    water = M.extrude(outline(-0.75), H - 1.0 - 1.2 + 0.01).translate([0, 0, 1.19])   # the water fills it to 1 mm below the rim
    rim = M.extrude(outline(0.35), 0.5).translate([0, 0, H - 0.5]) - M.extrude(outline(-0.8), 2).translate([0, 0, H - 1])
    rim_skirt = M.hull(M.extrude(outline(0.0), 0.01).translate([0, 0, H - 0.86]) + M.extrude(outline(0.35), 0.01).translate([0, 0, H - 0.51]))
    rim_skirt = rim_skirt - M.extrude(outline(-0.8), 3).translate([0, 0, H - 2])
    ribs = []
    for z in (H * 0.33, H * 0.62):
        ribs.append(M.hull(M.extrude(outline(0.0), 0.01).translate([0, 0, z - 0.25]) + M.extrude(outline(0.2), 0.2).translate([0, 0, z - 0.05]))
                    - M.extrude(outline(-0.5), 2).translate([0, 0, z - 1]))
    plug = cyl_x(-0.4, 0.01, 0.0, 1.0, 0.5, 16) + M.hull(cyl_x(-0.4, 0.01, 0.0, 1.0, 0.5, 16) + box([-0.4, -0.5, 0.0], [0.01, 0.5, 0.01]))
    return union([body, water, rim, rim_skirt, plug] + ribs)


@solid
def feed_bunk():
    """A wooden feed bunk on two skid runners (12 ft): board sides and ends with their seams, the
    trough's sloped inner sides, corner cleats and the runners' sled ends. Runners below BUNK_RUNNER."""
    L, W, H = ft(12.0), ft(3.0), ft(2.2)
    z0 = BUNK_RUNNER
    trough = box([0.0, 0.0, z0], [L, W, z0 + H])
    inner = M.hull_points([(x, y, z) for x in (0.9, L - 0.9) for y, z in ((W / 2 - 1.6, z0 + 1.0), (W / 2 + 1.6, z0 + 1.0),
                                                                           (0.8, z0 + H + 0.01), (W - 0.8, z0 + H + 0.01))])
    trough = trough - inner
    seams = []
    for z in np.arange(z0 + 1.6, z0 + H - 0.4, 1.7):
        seams.append(box([-1, -0.1, z - 0.07], [L + 1, 0.12, z + 0.07]))
        seams.append(box([-1, W - 0.12, z - 0.07], [L + 1, W + 0.1, z + 0.07]))
    trough = trough - union(seams)
    cleats = [box([x - 0.5, -0.3, z0], [x + 0.5, W + 0.3, z0 + H]) - box([x - 1, 0.0, z0 + 1.0], [x + 1, W, z0 + H + 1])
              for x in (0.5, L / 2, L - 0.5)]
    runners = []
    for y in (0.6, W - 2.0):
        r = M.hull_points([(x, yy, z) for yy in (y, y + 1.4) for x, z in ((1.2, 0.0), (L - 1.2, 0.0), (L + 0.4, z0), (-0.4, z0))])
        runners.append(r)
    return union([trough] + cleats + runners)


@solid
def bale_feeder():
    """A round-bale ring feeder, 8 ft across: the solid sheet skirt, the slanted bars above it, the
    top rail and the two halves' joining lugs."""
    R, H = ft(4.0), ft(4.0)
    skirt_h = 5.2
    skirt = M.cylinder(skirt_h, R, R, 96) - M.cylinder(skirt_h + 1, R - 0.9, R - 0.9, 96).translate([0, 0, -0.5])
    rail = M.cylinder(1.0, R, R, 96) - M.cylinder(3, R - 1.0, R - 1.0, 96).translate([0, 0, -1])
    rail = rail.translate([0, 0, H - 1.0])
    bars = []
    n = 26
    for k in range(n):
        a = 2 * math.pi * k / n
        lean = 0.12                                           # the bars lean a little, as the real ones' slant
        p0 = (math.cos(a) * (R - 0.45), math.sin(a) * (R - 0.45))
        p1 = (math.cos(a + lean) * (R - 0.45), math.sin(a + lean) * (R - 0.45))
        bars.append(M.hull_points([(p0[0] + dx, p0[1] + dy, skirt_h - 0.1) for dx in (-0.45, 0.45) for dy in (-0.45, 0.45)] +
                                  [(p1[0] + dx, p1[1] + dy, H - 0.9) for dx in (-0.45, 0.45) for dy in (-0.45, 0.45)]))
    lugs = [box([-0.8, R - 0.2, 1.0], [0.8, R + 0.7, skirt_h - 0.6]).rotate([0, 0, a]) for a in (0.0, 180.0)]
    return union([skirt, rail] + bars + lugs)


# ================================================================== lineside signal details
@solid
def relay_bungalow():
    """An 8 x 10 ft aluminium relay house on its concrete pad: panelled walls, a double door with its
    hinges, hasp and handle on one end, louvred intake and exhaust vents, a wall air conditioner on a
    45 degree bracket, the conduit riser and cable box at the foot, and a low gable roof with its
    overhang chamfered underneath. Pad to BUNGALOW_PAD, the house above."""
    W, D, H = ft(10.0), ft(8.0), ft(8.6)
    z0 = BUNGALOW_PAD
    pad = _rbox(-2.0, -2.0, 0.0, W + 2.0, D + 2.0, z0, 0.3)
    house = box([0.0, 0.0, z0], [W, D, z0 + H])
    seams = []
    for x in np.arange(W / 5, W - 0.5, W / 5):
        seams += [box([x - 0.08, -0.1, z0 + 0.4], [x + 0.08, 0.12, z0 + H - 0.3]), box([x - 0.08, D - 0.12, z0 + 0.4], [x + 0.08, D + 0.1, z0 + H - 0.3])]
    for y in np.arange(D / 4, D - 0.5, D / 4):
        seams.append(box([W - 0.12, y - 0.08, z0 + 0.4], [W + 0.1, y + 0.08, z0 + H - 0.3]))
    house = house - union(seams)
    parts = [pad, house]
    # the double door on the x = 0 end
    dw, dh = 7.6, ft(7.0)
    y0 = D / 2 - dw / 2
    door = box([-0.25, y0, z0 + 0.3], [0.01, y0 + dw, z0 + dh])
    door = door - box([-1, D / 2 - 0.07, z0], [0.2, D / 2 + 0.07, z0 + 30])
    parts.append(door)
    for y in (y0 - 0.25, y0 + dw - 0.1):
        for z in (z0 + 2.0, z0 + dh - 2.0):
            parts.append(box([-0.5, y, z], [0.01, y + 0.35, z + 1.2]))           # hinges
    parts.append(box([-0.6, D / 2 - 0.9, z0 + dh * 0.5 - 0.3], [0.01, D / 2 + 0.9, z0 + dh * 0.5 + 0.3]))   # hasp bar
    parts.append(box([-0.8, D / 2 + 0.4, z0 + dh * 0.5 - 1.3], [-0.2, D / 2 + 0.8, z0 + dh * 0.5 + 1.3]))   # handle
    parts.append(box([-2.0, y0 - 0.5, 0.0], [0.01, y0 + dw + 0.5, z0 + 0.6]))     # the door's concrete step
    # louvred vents on the far end
    for zc in (z0 + 3.0, z0 + H - 4.0):
        v = box([W - 0.01, D / 2 - 3.0, zc - 1.6], [W + 0.4, D / 2 + 3.0, zc + 1.6])
        for z in np.arange(zc - 1.2, zc + 1.3, 0.6):
            v = v - M.hull_points([(W + 0.41, y, z) for y in (D / 2 - 2.6, D / 2 + 2.6)] + [(W + 0.41, y, z + 0.3) for y in (D / 2 - 2.6, D / 2 + 2.6)] +
                                  [(W + 0.1, y, z + 0.3) for y in (D / 2 - 2.6, D / 2 + 2.6)])
        parts.append(v)
    # the wall air conditioner on the y = 0 side, on a 45 degree bracket
    ax, aw, ah, ad = W * 0.62, 7.0, 6.0, 3.2
    az = z0 + H * 0.42
    ac = _rbox(ax - aw / 2, -ad, az, ax + aw / 2, 0.01, az + ah, 0.25)
    grille = union([box([ax - aw / 2 + 0.6, -ad - 0.1, z], [ax + aw / 2 - 0.6, -ad + 0.12, z + 0.16]) for z in np.arange(az + 0.8, az + ah - 0.6, 0.55)])
    bracket = M.hull_points([(x, y, z) for x in (ax - aw / 2, ax + aw / 2) for y, z in ((0.0, az - ad), (0.0, az), (-ad, az))])
    parts += [ac - grille, bracket]
    # the conduit riser and the cable box at the foot of the y = D side
    parts.append(_rbox(W * 0.3, D - 0.01, z0, W * 0.3 + 4.0, D + 1.6, z0 + 3.0, 0.2))
    parts.append(M.cylinder(3.0, 0.7, 0.7, 20).translate([W * 0.3 + 2.0, D + 0.8, z0 + 2.99]))
    parts.append(M.hull_points([(W * 0.3 + 2.0 + dx, D + dy, z) for dx in (-0.7, 0.7) for dy, z in ((0.0, z0 + 5.6), (0.0, z0 + 7.0), (1.5, z0 + 5.98))]))
    # the roof: a low gable with a 0.8 mm overhang, chamfered at 45 degrees underneath
    o, rise = 0.8, 2.4
    zr = z0 + H
    sec = lambda x: [(x, -o, zr), (x, D + o, zr), (x, D / 2, zr + rise)]
    roof = M.hull_points(sec(-o) + sec(W + o) + [(x, y, zr - o) for x in (0.0, W) for y in (0.0, D)])
    ridge = box([-o, D / 2 - 0.35, zr + rise - 0.3], [W + o, D / 2 + 0.35, zr + rise + 0.25])
    parts += [roof, ridge]
    return union(parts)


@solid
def relay_case_pair():
    """Two relay cases and a battery box on one concrete pad, as at a grade crossing: each case a
    double-door cabinet on its base with a peaked lid, the doors' hinges and handles, a vent under the
    lid; the conduits between them, and the low battery box at the end. Pad to CASE_PAD."""
    z0 = CASE_PAD
    pw, pd = 25.0, 17.0
    parts = [_rbox(0.0, 0.0, 0.0, pw, pd, z0, 0.3)]
    cw, cd, ch = ft(3.2), ft(2.2), ft(5.2)
    for x0 in (1.5, 1.5 + cw + 2.2):
        y0 = pd - cd - 2.0
        parts.append(box([x0 - 0.3, y0 - 0.3, z0], [x0 + cw + 0.3, y0 + cd + 0.3, z0 + 1.0]))     # base
        case = box([x0, y0, z0 + 0.99], [x0 + cw, y0 + cd, z0 + ch])
        case = case - box([x0 + cw / 2 - 0.07, y0 - 1, z0 + 1.4], [x0 + cw / 2 + 0.07, y0 + 0.12, z0 + ch - 1.0])
        lid = M.hull_points([(x, y, z0 + ch - 0.01) for x in (x0 - 0.4, x0 + cw + 0.4) for y in (y0 - 0.4, y0 + cd + 0.4)] +
                            [(x, y, z0 + ch + 1.0) for x in (x0 - 0.4, x0 + cw + 0.4) for y in (y0 + cd / 2 - 0.4, y0 + cd / 2 + 0.4)] +
                            [(x, y, z0 + ch - 0.4) for x in (x0, x0 + cw) for y in (y0, y0 + cd)])
        parts += [case, lid]
        for x in (x0 + cw / 2 - 1.3, x0 + cw / 2 + 0.9):                       # handles
            parts.append(box([x, y0 - 0.35, z0 + ch * 0.5], [x + 0.4, y0 + 0.01, z0 + ch * 0.5 + 1.8]))
        for x in (x0 + 0.1, x0 + cw - 0.45):                                     # hinges
            for z in (z0 + 2.2, z0 + ch - 2.6):
                parts.append(box([x, y0 - 0.3, z], [x + 0.35, y0 + 0.01, z + 1.0]))
        vent = union([box([x0 + 1.0, y0 - 0.12, z], [x0 + cw - 1.0, y0 + 0.01, z + 0.18]) for z in (z0 + ch - 1.7, z0 + ch - 1.25)])
        parts.append(vent)
    bx = 1.5 + 2 * cw + 4.0
    parts.append(_rbox(bx, 3.0, z0 - 0.01, pw - 1.0, pd - 3.0, z0 + 3.4, 0.3))   # the battery box
    parts.append(box([bx + 0.6, 2.7, z0 + 1.2], [pw - 1.6, 3.01, z0 + 2.2]))
    for x in (1.5 + cw / 2, 1.5 + cw * 1.5 + 2.2):                               # conduits down into the pad
        parts.append(M.cylinder(1.6, 0.55, 0.55, 16).translate([x, pd - cd - 2.0 - 1.0, z0 - 0.01]))
    return union(parts)


@solid
def lpg_tank():
    """A 500 gallon propane tank for the switch heaters, bedded in its concrete cradle: hemispherical
    heads, the valve dome's cover on top, a nameplate. The cradle rises to the tank's 45 degree line
    (LPG_PLINTH), so the white tank above it never overhangs past 45 degrees."""
    L, r = ft(10.0), inch(18.5)
    zc = LPG_PLINTH + r * math.sqrt(0.5)
    prof = [(0.0, 0.0)] + [(r - r * math.cos(a), r * math.sin(a)) for a in np.linspace(0.05, math.pi / 2, 10)] + \
           [(L - r, r)] + [(L - r + r * math.sin(a), r * math.cos(a)) for a in np.linspace(0.05, math.pi / 2, 10)] + [(L, 0.0)]
    tank = rev_x(prof, 64).translate([0, 0, zc])
    cradle = M.hull(tank + box([r * 0.4, -r - 1.2, 0.0], [L - r * 0.4, r + 1.2, 0.01]))
    cradle = cradle ^ box([-5, -20, 0.0], [L + 5, 20, LPG_PLINTH])
    base = _rbox(-0.6, -r - 1.4, 0.0, L + 0.6, r + 1.4, 1.0, 0.3)
    dome = M.cylinder(1.2, 2.0, 2.0, 32).translate([L / 2, 0, zc + r - 0.4]) + \
        M.hull(M.cylinder(0.01, 2.0, 2.0, 32).translate([L / 2, 0, zc + r + 0.79]) + M.cylinder(0.6, 1.4, 1.4, 32).translate([L / 2, 0, zc + r + 0.8]))
    nameplate = box([L * 0.3, -r - 0.1, zc - 0.6], [L * 0.3 + 2.2, -r + 0.6, zc + 0.6])
    return union([tank, cradle, base, dome, nameplate])


# ================================================================== vintage gas station
def _pump(x, y, z0):
    """A 1950s gasoline pump: the cabinet with its rounded crown, the face's dial window and price
    window recessed, a lamp globe on a neck (its underside at 45 degrees), the hose in relief down the
    side to the nozzle in its holster, the base plinth."""
    w, d, h = 5.0, 4.0, ft(5.6)
    base = _rbox(x - w / 2 - 0.3, y - d / 2 - 0.3, z0, x + w / 2 + 0.3, y + d / 2 + 0.3, z0 + 1.2, 0.2)
    body = _rbox(x - w / 2, y - d / 2, z0 + 1.19, x + w / 2, y + d / 2, z0 + h - 1.6, 0.5)
    crown = M.hull(_rbox(x - w / 2, y - d / 2, z0 + h - 1.62, x + w / 2, y + d / 2, z0 + h - 1.6, 0.5) +
                   _rbox(x - w / 2 + 0.8, y - d / 2 + 0.6, z0 + h - 0.01, x + w / 2 - 0.8, y + d / 2 - 0.6, z0 + h, 0.3))
    parts = [base, body, crown]
    cuts = []
    for sg in (-1, 1):                                          # both faces: dial and price windows, panel line
        yf = y + sg * d / 2
        cuts.append(cyl_y_face(x, yf, z0 + h - 4.4, 1.5, sg))
        cuts.append(box([x - 1.8, yf - 0.15, z0 + h * 0.42], [x + 1.8, yf + 0.15, z0 + h * 0.42 + 1.2]))
        cuts.append(box([x - w / 2 + 0.5, yf - 0.1, z0 + 2.6], [x + w / 2 - 0.5, yf + 0.1, z0 + 2.75]))
    neck = M.cylinder(0.8, 0.6, 0.6, 20).translate([x, y, z0 + h - 0.01])
    globe = M.hull(M.cylinder(0.01, 0.6, 0.6, 24).translate([x, y, z0 + h + 0.6]) + M.cylinder(1.2, 1.6, 1.6, 32).translate([x, y, z0 + h + 1.6]))
    globe = globe + M.hull(M.cylinder(0.01, 1.6, 1.6, 32).translate([x, y, z0 + h + 2.79]) + M.cylinder(0.01, 0.6, 0.6, 24).translate([x, y, z0 + h + 3.6]))
    parts += [neck, globe]
    xs = x + w / 2                                              # the hose in relief and the holster
    hose = []
    pts = [(xs, y - 1.0, z0 + h - 3.0), (xs, y - 1.3, z0 + 4.0), (xs, y - 0.6, z0 + 2.6), (xs, y + 0.6, z0 + 3.0), (xs, y + 1.0, z0 + 6.5)]
    for a, b in zip(pts, pts[1:]):
        hose.append(M.hull(M.sphere(0.4, 12).translate(list(a)) + M.sphere(0.4, 12).translate(list(b))))
    holster = M.hull_points([(xs - 0.01, y + 0.3, z0 + 6.0), (xs - 0.01, y + 1.7, z0 + 6.0), (xs + 0.9, y + 0.3, z0 + 6.9), (xs + 0.9, y + 1.7, z0 + 6.9),
                             (xs - 0.01, y + 0.3, z0 + 8.6), (xs - 0.01, y + 1.7, z0 + 8.6), (xs + 0.9, y + 0.3, z0 + 8.6), (xs + 0.9, y + 1.7, z0 + 8.6)])
    parts += hose + [holster]
    return union(parts) - union(cuts)


def cyl_y_face(x, yf, z, r, sg):
    return M.cylinder(0.4, r, r, 32).rotate([90, 0, 0]).translate([x, yf + sg * 0.2, z])


@solid
def pump_island():
    """A curbed concrete pump island with two 1950s pumps, a trash barrel and a windshield bucket on
    its stand. Island to ISLAND, the pumps and the rest above in their own colour."""
    L, W = ft(16.0), ft(4.4)
    z0 = ISLAND
    isl = M.extrude(CS.hull(CS.circle(W / 2, 48).translate((W / 2, 0.0)) + CS.circle(W / 2, 48).translate((L - W / 2, 0.0))), z0)
    parts = [isl]
    parts += [_pump(L * 0.3, 0.0, z0 - 0.01), _pump(L * 0.7, 0.0, z0 - 0.01)]
    barrel = M.cylinder(5.0, 1.5, 1.5, 32).translate([L * 0.5, 0.0, z0 - 0.01]) - M.cylinder(5, 1.2, 1.2, 32).translate([L * 0.5, 0.0, z0 + 1.0])
    ribs = union([(M.cylinder(0.35, 1.7, 1.7, 32) - M.cylinder(1, 1.3, 1.3, 32).translate([0, 0, -0.3])).translate([L * 0.5, 0.0, z]) for z in (z0 + 1.5, z0 + 3.5)])
    parts += [barrel, ribs]
    for xb in (W * 0.35, L - W * 0.35):                          # the bollards at the island's ends
        parts.append(M.cylinder(4.2, 0.75, 0.75, 20).translate([xb, 0.0, z0 - 0.01]) +
                     M.hull(M.cylinder(0.01, 0.75, 0.75, 20).translate([xb, 0.0, z0 + 4.19]) + M.cylinder(0.01, 0.3, 0.3, 20).translate([xb, 0.0, z0 + 4.6])))
    return union(parts)


@solid
def oil_rack():
    """A motor-oil display rack: three stepped shelves of quart cans (every can its own, a few gone),
    the rack's side frames with the sign board on top."""
    rng = np.random.default_rng(31)
    L, D = 12.0, 6.6
    parts = []
    steps = [(0.0, 0.0, 2.0), (2.2, 0.0, 4.2), (4.4, 0.0, 6.4)]
    for i, (y0, _, zt) in enumerate(steps):
        parts.append(box([0.0, y0, 0.0], [L, D, zt]))
        for x in np.arange(0.9, L - 0.6, 1.1):
            for yy in (y0 + 0.6, y0 + 1.6):
                if rng.random() < 0.9:
                    parts.append(M.cylinder(1.3, 0.45, 0.45, 16).translate([x, yy, zt - 0.01]))
    for x in (-0.6, L):
        parts.append(M.hull_points([(xx, y, z) for xx in (x, x + 0.6) for y, z in ((-0.2, 0.0), (D, 0.0), (D, 9.6), (4.0, 9.6), (-0.2, 3.6))]))
    sign = box([-0.6, D - 0.7, 7.6], [L + 0.6, D, 10.6])
    parts.append(sign)
    parts.append(_face_text("MOTOR OIL", 1.3, L / 2, 8.4, D - 0.7))
    return union(parts)


@solid
def ice_chest():
    """An outdoor ice merchandiser: the insulated chest with its two lift lids and handles, ICE in
    raised letters on the front, the kick plate and the compressor grille at the side."""
    L, D, H = ft(5.0), ft(2.6), ft(3.6)
    body = _rbox(0.0, 0.0, 0.0, L, D, H, 0.4)
    parts = [body]
    for x0, x1 in ((0.5, L / 2 - 0.2), (L / 2 + 0.2, L - 0.5)):
        parts.append(_rbox(x0, 0.4, H - 0.01, x1, D - 0.4, H + 0.6, 0.2))
        parts.append(box([(x0 + x1) / 2 - 1.2, -0.4, H - 1.4], [(x0 + x1) / 2 + 1.2, 0.01, H - 0.9]))
    parts.append(_face_text("ICE", 3.4, L / 2, H * 0.32, 0.0, 0.35))
    parts.append(box([0.3, -0.25, 0.0], [L - 0.3, 0.01, 0.9]))
    grille = union([box([L - 0.12, 1.0, z], [L + 0.15, D - 1.0, z + 0.2]) for z in np.arange(1.2, H - 2.0, 0.6)])
    return union(parts + [grille])
