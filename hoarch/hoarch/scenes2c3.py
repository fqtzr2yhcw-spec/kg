"""Scenery packs, second batch (SCENERY_BATCH2.md): the fishing wharf. See hoarch.scenes2c for the rules."""
import math

import numpy as np
from manifold3d import CrossSection as CS, Manifold as M, Mesh

from .core import box, circle, cs_union, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads7c import bar
from .flatloads8 import chain
from .locoengine import bolt_z, ext_z, rrect
from .scenes2 import show_at
from .scenes2c import beam, climb, rod

S2 = math.sqrt(2.0)

WF_TOP = 10.4                # fish boxes, barrels, the cleaning table: wood below, fish and ice above
WF_BD = 1.2                  # buoy boards, the life ring, the lobster trays: board below, colour above
WF_PILE = 27.0               # pilings: timber below, gulls and tin caps above
WF_NET = 5.0                 # net heaps: twine below, floats above
WF_H = 16.0                  # the wharf's deck above the water


def field(x0, x1, y0, y1, step, fn, floor=0.0):
    """A solid under a height field: z = fn(X, Y) on a grid, closed down to ``floor``."""
    nx, ny = int(round((x1 - x0) / step)) + 1, int(round((y1 - y0) / step)) + 1
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = np.maximum(fn(X, Y), floor + 0.02)
    top = np.stack([X, Y, Z], -1).reshape(-1, 3)
    bot = np.stack([X, Y, np.full_like(Z, floor)], -1).reshape(-1, 3)
    N = nx * ny
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    a, b, c, d = (i * ny + j).ravel(), ((i + 1) * ny + j).ravel(), ((i + 1) * ny + j + 1).ravel(), (i * ny + j + 1).ravel()
    t = [np.stack([a, b, c], 1), np.stack([a, c, d], 1), np.stack([a + N, c + N, b + N], 1), np.stack([a + N, d + N, c + N], 1)]
    ring = [k * ny for k in range(nx)] + [(nx - 1) * ny + k for k in range(1, ny)] + [k * ny + ny - 1 for k in range(nx - 2, -1, -1)] + [k for k in range(ny - 2, 0, -1)]
    r = np.array(ring)
    q = np.roll(r, -1)
    t += [np.stack([r, r + N, q + N], 1), np.stack([r, q + N, q], 1)]
    m = M(Mesh(np.concatenate([top, bot]).astype(np.float32), np.concatenate(t).astype(np.uint32)))
    assert m.volume() > 0, "inside out"
    return m


# ================================================================== the wharf itself
WD_X, WD_Y = 44.0, 28.0                                                          # half the deck
WD_PEG = [(-36.0, 24.6), (-28.0, 24.6), (28.0, 24.6), (36.0, 24.6)]              # sockets along the back edge for the racks' pegs


@solid
def wharf_section():
    """A length of wharf, printed upside down on its deck: planks with open joints and spike heads, stringers, three
    bents of four piles with their caps and cross braces, and pairs of sockets for the racks. Two butt end to end."""
    X, Y, H = WD_X, WD_Y, WF_H
    rng = np.random.default_rng(5)
    e0, e1 = [], []
    m = [box([-X, -Y, 0], [X, Y, 1.4])]
    cuts = []
    px = np.linspace(-X, X, 30)
    for k, x in enumerate(px[1:-1]):
        cuts.append(box([x - 0.13, -Y - 1, -1], [x + 0.13, Y + 1, 0.4]))
    for a, b in zip(px, px[1:]):                                                 # plank ends not quite in line
        for s in (-1, 1):
            d = rng.uniform(0.0, 0.7)
            cuts.append(box([a - 0.01, min(s * (Y - d), s * (Y + 1)), -1], [b + 0.01, max(s * (Y - d), s * (Y + 1)), 1.0]))
        for y in (-22.0, -11.0, 0.0, 11.0, 22.0):                                # spikes: dimples in the face
            c = 0.5 * (a + b)
            cuts += [box([c + t - 0.2, y - 0.2, -1], [c + t + 0.2, y + 0.2, 0.2]) for t in (-0.75, 0.75)]
        if rng.uniform() < 0.3:
            c, u = 0.5 * (a + b), rng.uniform(-Y + 4, Y - 4)
            cuts.append(box([a + 0.1, u - 0.12, -1], [b - 0.1, u + 0.12, 0.4]))   # a butt joint
    for y in (-22.0, -11.0, 0.0, 11.0, 22.0):
        m.append(box([-X, y - 0.85, 1.3], [X, y + 0.85, 4.0]))
    for x in (-X + 6.0, 0.0, X - 6.0):
        m.append(box([x - 1.3, -Y + 1.2, 1.3], [x + 1.3, Y - 1.2, 5.6]))
        for y in (-22.0, -7.6, 7.6, 22.0):
            m.append(rev_z([(0, 5.0), (1.85, 5.0), (1.85, H - 0.8), (1.6, H), (0, H)], 20).translate([x, y, 0]))
        for a, b in ((-22.0, -7.6), (22.0, 7.6)):
            m += [beam((x + 1.35, a, 5.8), (x + 1.35, a + (1 if b > a else -1) * 8.6, 14.4), 0.9, 1.1), beam((x - 1.35, b, 5.8), (x - 1.35, b - (1 if b > a else -1) * 8.6, 14.4), 0.9, 1.1)]
        m += [M.hull_points([(x + 1.0 + dx, y + dy, z) for dx in (0, 0.9) for dy in (-1.2, 1.2) for z in (5.0, 5.6 + 0.9 * (dx == 0))]) for y in (-22.0, 22.0)]
    for x, y in WD_PEG:
        m.append(box([x - 2.0, y - 1.7, 1.3], [x + 2.0, y + 1.7, 4.0]))
        cuts.append(box([x - 1.0, y - 0.8, -1], [x + 1.0, y + 0.8, 3.0]))
    return union(m) - union(cuts)


# ================================================================== the dories
DY_L, DY_BS, DY_BB, DY_Z = 27.5, 8.4, 4.7, 6.8


def _dory_rings(t=0.0, n=17):
    """Stations of a banks dory along x, stern to bow: bottom and sheer corners, drawn in by ``t``."""
    out = []
    for u in np.linspace(-1, 1, n):
        q = abs(u)
        bs = DY_BS * (1 - q ** 2.5) + (2.0 if u < 0 else 0.42) * q ** 2.5
        bb = DY_BB * (1 - q ** 2.1) + (0.75 if u < 0 else 0.42) * q ** 2.1
        zs = DY_Z + (2.2 if u > 0 else 1.6) * u * u
        xb, xs = u * 20.6, u * (DY_L if u > 0 else DY_L - 2.2)
        out.append((xb, max(bb - t, 0.05), xs, max(bs - t, 0.05), zs))
    return out


def _dory_solid(t=0.0, z0=0.0, over=0.0):
    """The dory's shape as a solid, from z0 up to the sheer (or ``over`` past it), drawn in by t."""
    R = _dory_rings(t)
    if t:
        R = [r for r in R if abs(r[0]) < 20.6 - t]
    sec = []
    for xb, bb, xs, bs, zs in R:
        k = (zs + over) / zs
        xt, bt = xb + (xs - xb) * k, bb + (bs - bb) * k
        sec.append([(xb, -bb, 0.0), (xb, bb, 0.0), (xt, -bt, zs + over), (xt, bt, zs + over)])
    s = union([M.hull_points(a + b) for a, b in zip(sec, sec[1:])])
    return s.trim_by_plane((0, 0, 1), z0) if z0 else s


def _dory_hull(floor=1.0, inside=True):
    """The planked hull: lapped strakes, a gunwale, stem and transom, ribs inside."""
    t = 0.85
    hull = _dory_solid()
    ex = []
    R = _dory_rings()
    P = lambda r, f, s, d: (r[0] + (r[2] - r[0]) * f, s * (r[1] + (r[3] - r[1]) * f + d), r[4] * f)
    for s in (-1, 1):
        for a, b in zip(R, R[1:]):
            for f, h in ((0.33, 0.34), (0.66, 0.34)):                            # laps: each strake stands proud at its lower edge
                pa, pb = P(a, f, s, 0), P(b, f, s, 0)
                ex.append(M.hull_points([(p[0], p[1] - s * 0.3, p[2] - 0.35) for p in (pa, pb)] + [(p[0], p[1] + s * 0.24, p[2] + 0.1) for p in (pa, pb)] + [(p[0], p[1] + s * 0.24, p[2] + 0.3) for p in (pa, pb)] + [(p[0], p[1] + s * 0.1, p[2] + 1.5) for p in (pa, pb)] + [(p[0], p[1] - s * 0.3, p[2] + 1.5) for p in (pa, pb)]))
            pa, pb = P(a, 1.0, s, 0), P(b, 1.0, s, 0)                            # gunwale
            ex.append(M.hull_points([(p[0], s * max(s * p[1] - 1.15, 0.05), p[2] - 1.9) for p in (pa, pb)] + [(p[0], p[1] + s * 0.32, p[2] - 0.4) for p in (pa, pb)] + [(p[0], p[1] + s * 0.32, p[2] + 0.1) for p in (pa, pb)] + [(p[0], s * max(s * p[1] - 0.85, 0.05), p[2] + 0.1) for p in (pa, pb)]))
    b = R[-1]
    ex.append(M.hull_points([(b[0] - 0.9, y, 0) for y in (-0.5, 0.5)] + [(b[0] + 0.5, y, 0) for y in (-0.5, 0.5)] + [(b[2] - 0.9, y, b[4] + 0.7) for y in (-0.5, 0.5)] + [(b[2] + 0.55, y, b[4] + 0.7) for y in (-0.5, 0.5)]))
    m = hull + union(ex)
    inn = _dory_solid(t, 0.0, 3.0).trim_by_plane((0, 0, 1), floor)
    m = m - inn
    if inside:
        rib = []
        for i in (3, 5, 7, 9, 11, 13):
            r = R[i]
            for s in (-1, 1):
                rib.append(M.hull_points([(r[0] + dx, s * (r[1] - 0.2), 0.6) for dx in (-0.4, 0.4)] + [(r[2] + dx, s * (r[3] - 0.2), r[4] - 0.7) for dx in (-0.4, 0.4)] + [(r[0] + dx, s * (r[1] - 1.5), 0.6) for dx in (-0.4, 0.4)] + [(r[2] + dx, s * (r[3] - 1.45), r[4] - 0.7) for dx in (-0.4, 0.4)]))
            rib.append(box([r[0] - 0.4, -r[1], 0.5], [r[0] + 0.4, r[1], floor + 0.35]))
        m = m + (union(rib) ^ _dory_solid(0.3))
    return m


def _thwart(x, z, w=1.9):
    """A seat across the dory with the pen board under it, trimmed to the hull."""
    b = [box([x - w / 2, -12, z], [x + w / 2, 12, z + 0.7]), box([x - 0.4, -12, 0.5], [x + 0.4, 12, z + 0.1]),
         M.hull_points([(x + dx, y, z + dz) for y in (-12, 12) for dx, dz in ((-w / 2, 0.02), (w / 2, 0.02), (-0.3, -w / 2 + 0.3), (0.3, -w / 2 + 0.3))])]
    return union(b) ^ _dory_solid(0.4)


def _oar(x0, x1, y0, y1, z):
    """An oar lying from (x0, y0) to (x1, y1), its blade at x1's end."""
    m = [M.hull_points([(x, y + dy, z + dz) for x, y in ((x0, y0), (x1, y1)) for dy, dz in ((-0.25, 0), (0.25, 0), (-0.42, 0.3), (0.42, 0.3), (-0.25, 0.7), (0.25, 0.7))])]
    a = math.atan2(y1 - y0, x1 - x0)
    bl = ext_z(poly([(-7.5, -0.3), (-5.5, -0.85), (0, -0.85), (0.4, 0), (0, 0.85), (-5.5, 0.85), (-7.5, 0.3)]), 0, 0.5).rotate([0, 0, math.degrees(a)]).translate([x1, y1, z])
    return union(m + [bl])


@solid
def dory_oars():
    """A banks dory ready to go: thwarts over their pen boards, two pair of oars shipped, a trawl tub, a coil of line, a
    bailer."""
    m = [_dory_hull()]
    zt = 4.3
    for x in (-11.0, -1.0, 9.0):
        m.append(_thwart(x, zt))
    m.append(box([-20.0, -9, 0.5], [-16.6, 9, zt + 0.7]) ^ _dory_solid(0.4))      # stern sheets
    z = zt + 0.68
    m += [_oar(10.6, -18.6, -3.9, -1.3, z), _oar(10.8, -18.6, 3.9, 1.3, z)]
    m.append(rev_z([(0, 0.9), (2.3, 0.9), (2.7, 3.7), (2.7, 4.2), (2.2, 4.2), (2.0, 3.5), (0, 3.5)], 32).translate([-6.0, 0, 0]))        # tub of trawl
    rng = np.random.default_rng(3)
    m += [_torus(r, 0.32, 24).translate([-6.0 + 0.15 * math.sin(i * 2.1), 0.15 * math.cos(i * 2.1), 3.55 + 0.1 * (i % 2)]) for i, r in enumerate((0.6, 1.1, 1.6))]
    m += [_torus(r, 0.38, 26).translate([14.0, 0, 1.25 + 0.55 * k]) for k in range(3) for r in (0.7, 1.4)] + [M.cylinder(1.6, 1.4, 1.4, 20).translate([14.0, 0, 0.8])]
    m.append(rev_z([(0, 0.9), (1.0, 0.9), (1.3, 2.6), (0.95, 2.6), (0.8, 1.5), (0, 1.5)], 24).translate([3.6, 1.6, 0]))
    m.append(M.cylinder(0.5, 0.9, 0.9, 16).translate([3.6, 1.6, 0.6]))
    return union(m)


def _torus(r, t, n=28):
    a = np.linspace(0, 2 * math.pi, 9)[:-1]
    return M.revolve(poly([(r + t * math.cos(q), t * math.sin(q)) for q in a]), n)


@solid
def dory_nested():
    """Two dories nested on deck, thwarts out, the oars, a boathook and the thwarts themselves stowed in the top one."""
    r = 2.7
    lo = _dory_hull(inside=False)
    fill = _dory_solid(0.4).trim_by_plane((0, 0, -1), -r - 0.05)
    up = _dory_hull(inside=True)
    solid_up = _dory_solid(0.2)
    m = lo + fill
    m = (m - solid_up.translate([0, 0, r])) + up.translate([0, 0, r])
    z = r + 0.95
    st = [box([-15.0, -2.6, z], [-14.0, 2.6, z + 0.9]), box([-5.0, -3.6, z], [-4.0, 3.6, z + 0.9]), box([4.0, -3.6, z], [5.0, 3.6, z + 0.9]), box([13.0, -2.6, z], [14.0, 2.6, z + 0.9])]
    z += 0.85
    st += [_oar(15.2, -16.0, -2.0, -0.95, z), _oar(15.2, -16.0, 1.9, 0.95, z), _oar(-15.2, 16.0, 0.0, 0.0, z)]
    ck = [M.hull_points([(x + dx, s * y, z) for dx in (-1.1, 1.1) for y, z in ((3.6, 0.0), (8.4, 0.0), (8.4, 0.9), (3.6, 3.2), (6.4, 3.2))]) for x in (-10.0, 9.0) for s in (-1, 1)]
    return m + union(st) + (union(ck) - _dory_solid(0.3))


@solid
def dory_plain():
    """A dory laid up for the season: thwarts in, nothing aboard. It goes bottom up on the trestles; ringbolt strops at
    each end and a plug in the bottom."""
    m = [_dory_hull()]
    for x in (-11.0, -1.0, 9.0):
        m.append(_thwart(x, 4.3))
    m = union(m)
    cut = [box([-30, y - 0.11, -1], [30, y + 0.11, 0.22]) for y in (-3.0, -1.0, 1.0, 3.0)]        # the bottom boards
    cut += [box([x - 0.35, -9, -1], [x + 0.35, 9, 0.0]) for x in (0,)]
    return m - (union(cut) ^ _dory_solid(0.55).translate([0, 0, -0.3]))


@solid
def trestle():
    """A sawhorse to work on a boat: 45 degree legs, a padded top."""
    W, H = 8.4, 7.5
    m = [box([-0.9, -W, H - 1.4], [0.9, W, H]), box([-0.65, -W + 1.0, H - 0.1], [0.65, W - 1.0, H + 0.45])]
    for s in (-1, 1):
        y = s * (W - 2.2)
        m.append(along_y(poly([(-H + 0.2, 0), (-H + 2.0, 0), (0, H - 1.8), (H - 2.0, 0), (H - 0.2, 0), (0.9, H - 0.7), (-0.9, H - 0.7)]).translate((0, 0)).scale((0.62, 1.0)), y - 0.75, y + 0.75))
        m.append(box([-3.4, y - 0.5, 1.6], [3.4, y + 0.5, 2.7]))
        m.append(M.hull_points([(dx, y - s * a, z) for dx in (-0.5, 0.5) for a, z in ((0.3, 1.6), (0.3, 2.9), (5.0, H - 1.0), (3.6, H - 1.0))]))
    m += [box([-4.6, -W + 1.0, 0], [-2.6, W - 1.0, 0.9]), box([2.6, -W + 1.0, 0], [4.6, W - 1.0, 0.9])]
    return union(m)


# ================================================================== the traps
TR_L, TR_W, TR_S = 4.7, 3.55, 2.1                                                # half length, half width (and the bow's radius), straight side


def _trap(door=True):
    """One bowed lobster trap, 32 in long, standing on its sills: laths on three bows, net heads in the ends."""
    L, W, S = TR_L, TR_W, TR_S
    prof = lambda r, z0=0.0: cs_union([CS.square((2 * r, S + z0)).translate((-r, -z0)), circle((0, S), r, 40)]) ^ CS.square((20, 20)).translate((-10, 0))
    out, inn = prof(W - 0.35), prof(W - 1.0)
    m = []
    for x in (-L + 0.53, 0.0, L - 0.53):
        m.append(along_x(out - inn, x - 0.55, x + 0.55))
        m.append(box([x - 0.42, -W + 0.35, 0], [x + 0.42, W - 0.35, 0.7]))
    m += [box([-L, s * (W - 0.45) - 0.45, 0], [L, s * (W - 0.45) + 0.45, 0.8]) for s in (-1, 1)]
    m += [box([-L, y - 0.3, 0.1], [L, y + 0.3, 0.6]) for y in (-1.95, -0.98, 0.0, 0.98, 1.95)]
    for z in (1.35, 2.3):                                                        # side laths
        m += [box([-L, min(s * (W - 0.55), s * W), z - 0.28], [L, max(s * (W - 0.55), s * W), z + 0.28]) for s in (-1, 1)]
    for a in np.linspace(16, 164, 9):                                            # laths over the bow
        m.append(box([-L, -0.31, W - 0.55], [L, 0.31, W]).rotate([a - 90, 0, 0]).translate([0, 0, S]))
    lat = cs_union([bar((u, 0), (u + 9, 9), 0.4) for u in np.arange(-14, 8, 1.45)] + [bar((u, 0), (u - 9, 9), 0.4) for u in np.arange(-7, 15, 1.45)]) ^ out
    head = cs_union([lat, circle((0, 2.7), 1.25, 20)]) - circle((0, 2.7), 0.8, 16)
    m += [along_x(head, x - 0.2, x + 0.2) for x in (-L + 0.4, L - 0.4)]
    m.append(box([-1.9, -1.1, 0.4], [1.9, 1.1, 2.4]))                            # the bricks that sink it
    if door:
        m += [box([x - 0.3, W - 0.6, 0.0], [x + 0.3, W + 0.22, 2.9]) for x in (-2.6, 2.6)]
    return union(m)


@solid
def trap_stack():
    """Twelve traps stacked in a pyramid, two rows deep, the lengths of warp coiled on top."""
    t = _trap(False)
    h = TR_S + TR_W - 0.62
    m = []
    for x in (-TR_L - 0.02, TR_L + 0.02):
        for row, ys in enumerate(((-7.4, 0.0, 7.4), (-3.7, 3.7), (0.0,))):
            m += [t.translate([x, y, row * h]) for y in ys]
    z = 2 * h + TR_S + TR_W
    m += [_torus(1.5, 0.45, 26).translate([-3.6 + 0.12 * math.sin(2.3 * k), 0.12 * math.cos(2.3 * k), z + 0.1 + 0.5 * k]) for k in range(3)] + [M.cylinder(0.7, 1.5, 1.4, 20).translate([-3.6, 0, z - 0.35])]
    m += [box([-9.2, y - 0.5, 0], [9.2, y + 0.5, 0.5]) for y in (-3.7, 3.7)]
    return union(m)


@solid
def trap_row():
    """Four traps along the wharf's edge, three abreast and one on top with its door hanging open, warp and a buoy."""
    h = TR_S + TR_W - 0.62
    t = _trap()
    m = [t.translate([0, y, 0]) for y in (-7.4, 0.0, 7.4)] + [t.rotate([0, 0, 180]).translate([0.0, -3.7, h])]
    m += [box([-4.0, y - 0.5, 0], [4.0, y + 0.5, 0.5]) for y in (-3.7, 3.7)]
    z = TR_S + TR_W - 0.35                                                       # a coil of warp and a spindle buoy on the low end
    m += [M.cylinder(1.2, 1.9, 1.7, 24).translate([-1.0, 6.6, z - 0.4])] + [_torus(1.55 - 0.1 * k, 0.45, 26).translate([-1.0 + 0.1 * k, 6.6, z + 0.55 + 0.45 * k]) for k in range(2)]
    return union(m)


@solid
def trap_on_end():
    """A pair of traps stood on their ends to dry, a warp and its toggle hung round them."""
    t = _trap()
    e = t.rotate([0, 90, 0]).translate([0, 0, TR_L])
    a = e.translate([-TR_W * 0.0 - 5.9, 0, 0])
    m = [a, e.rotate([0, 0, 180]).translate([5.9, 0.6, 0]), box([-6.4, -3.6, 0], [6.4, 4.0, 0.8])]
    m.append(box([-0.6, -2.6, 0.5], [0.6, 3.2, 8.8]) ^ box([-9, -9, 0], [9, 9, 9]))
    return union(m)


# ================================================================== the catch
def _fish(l=5.2, turn=0.0, bend=0.4, h=0.0, seg=10):
    """A cod or a haddock on its side, its back to +y: body, tail, fins, the gill line."""
    b = []
    P = [(-l * 0.38, bend * 0.5, 0.28), (-l * 0.2, bend * 0.1, 0.5), (0.0, 0.0, 0.72), (l * 0.2, 0.0, 0.76), (l * 0.36, bend * 0.15, 0.56), (l * 0.48, bend * 0.3, 0.3)]
    S = [M.sphere(1.0, seg).scale([r * 1.15, r, r * 0.6]).translate([x, y, 0.3]) for x, y, r in P]
    b += [M.batch_hull([p, q]) for p, q in zip(S, S[1:])]
    tx, ty = -l * 0.38, bend * 0.5
    b.append(ext_z(poly([(tx + 0.2, ty - 0.22), (tx + 0.2, ty + 0.22), (tx - 1.0, ty + 0.85), (tx - 0.75, ty), (tx - 1.0, ty - 0.85)]), 0.0, 0.45))
    b.append(ext_z(poly([(-l * 0.18, 0.3), (l * 0.18, 0.5), (l * 0.05, 1.2), (-l * 0.1, 0.95)]), 0.0, 0.42))
    m = union(b) - ext_z((circle((l * 0.42, 0.1), 0.72, 18) - circle((l * 0.42, 0.1), 0.55, 18)) ^ CS.square((0.6, 3)).translate((l * 0.42 - 0.8, -1.5)), 0.55, 2) - M.sphere(0.17, 8).translate([l * 0.42, 0.22, 0.62])
    return m.rotate([0, 0, turn]).translate([0, 0, h])


def _ice(x0, x1, y0, y1, z, seed, top=0.9):
    """Crushed ice heaped in a box, from z up."""
    rng = np.random.default_rng(seed)
    k = 26
    px, py, ph, pw = rng.uniform(x0, x1, k), rng.uniform(y0, y1, k), rng.uniform(0.25, 0.6, k), rng.uniform(0.5, 0.9, k)
    bumps = rng.uniform(-0.09, 0.09, (200, 200))
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2

    def fn(X, Y):
        e = np.minimum(1.0, 2.2 * np.minimum(1 - np.abs((X - cx) / hx), 1 - np.abs((Y - cy) / hy)))
        Z = 0.25 + top * 0.6 * np.maximum(e, 0) ** 0.7
        for a, b, h, w in zip(px, py, ph, pw):
            Z = Z + h * 0.6 * np.maximum(0, 1 - (np.abs(X - a) + np.abs(Y - b)) / w) * np.maximum(e, 0)
        return z + Z + bumps[: X.shape[0], : X.shape[1]]
    return field(x0, x1, y0, y1, 0.3, fn, z - 0.01)


def _fishbox(L, W, H, lid=False, open_=0.0):
    """A nailed fish box: slatted sides with a joint, corner posts, hand slots in the ends."""
    m = [box([-L, -W, 0], [L, W, H])]
    cut = [box([-99, -99, z - 0.1], [99, 99, z + 0.1]) - box([-L + 0.18, -W + 0.18, 0], [L - 0.18, W - 0.18, 99]) for z in (H * 0.36, H * 0.68)]
    cut += [box([min(s * (L - 0.35), s * 99), -0.9, H * 0.68 + 0.05], [max(s * (L - 0.35), s * 99), 0.9, H * 0.68 + 0.6]) for s in (-1, 1)]
    if open_:
        cut.append(box([-L + 0.7, -W + 0.7, H - open_], [L - 0.7, W - 0.7, H + 1]))
    post = [box([sx * L - 0.35 - 0.35 * sx, min(sy * (W - 0.1), sy * (W + 0.22)), 0], [sx * L + 0.35 - 0.35 * sx, max(sy * (W - 0.1), sy * (W + 0.22)), H]) for sx in (-1, 1) for sy in (-1, 1)]
    b = union(m) - union(cut) + union(post)
    if lid:
        b = b - union([box([-99, y - 0.1, H - 0.18], [99, y + 0.1, H + 1]) for y in (-W / 3, W / 3)])
    return b


@solid
def fish_boxes():
    """Fish boxes stacked on the wharf: the top pair full of cod on ice."""
    H = WF_TOP / 3.0
    L, W = 4.6, 3.1
    m, top = [], []
    for i, (x, y, n) in enumerate(((-4.9, 0.0, 3), (4.95, 0.3, 3), (0.2, -6.9, 1))):
        for k in range(n):
            full = k == n - 1 and n == 3
            m.append(_fishbox(L, W, H, lid=not full, open_=0.8 if full else 0.0).translate([x + (0.12 if k % 2 else -0.1), y, k * H - (0.02 if k else 0)]))
        if n == 3:
            z = n * H
            top.append(_ice(x - L + 0.65, x + L - 0.65, y - W + 0.65, y + W - 0.65, z - 0.82, 5 + i, 0.8))
            q = ((-0.5, 1.2, 172, 0.3), (0.5, 0.2, 5, 0.3), (-0.4, -1.0, 188, 0.3)) if i == 0 else ((0.4, 1.1, 10, 0.3), (-0.5, 0.1, 176, 0.3), (0.5, -1.0, -8, 0.3))
            top += [_fish(4.6, t, 0.35 * (-1) ** j).translate([x + a, y + b, z + h - 0.35]) for j, (a, b, t, h) in enumerate(q)]
    m += [box([-9.4, -1.8, 0], [9.4, -0.8, 0.6]), box([-9.4, 0.8, 0], [9.4, 1.8, 0.6]), box([-3.0, -5.0, 0], [3.0, -2.0, 0.6])]
    return union(m) + (union(top) ^ box([-20, -20, WF_TOP - 0.85], [20, 20, 40]))


def _barrel(r=2.9, H=10.0, staves=16, solid_top=False):
    """A fish barrel with its bilge, hoops and sunk head (or open to the brim)."""
    b = 0.55
    n = 11
    pr = [(r - b + b * math.sin(math.pi * k / (n - 1)) ** 0.9, H * k / (n - 1)) for k in range(n)]
    m = rev_z([(0, 0)] + pr + [(0, H)], 48)
    at = lambda z: r - b + b * math.sin(math.pi * z / H) ** 0.9
    cut = [box([at(H / 2) - 0.75, -0.1, -1], [9, 0.1, H + 1]).rotate([0, 0, 360.0 * k / staves]) for k in range(staves)]
    core = rev_z([(0, -1), (r - b - 0.18, -1)] + [(x - 0.18, z) for x, z in pr] + [(r - b - 0.18, H + 1), (0, H + 1)], 48)
    m = m - (union(cut) - core)
    m += union([rev_z([(0, z - 0.42), (at(z - 0.42) - 0.1, z - 0.42), (at(z) + 0.22, z - 0.2), (at(z) + 0.22, z + 0.3), (at(z) - 0.1, z + 0.42), (0, z + 0.42)], 48) for z in (0.55, 2.4, H - 2.4, H - 0.55)])
    return m - M.cylinder(3, r - b - 0.55, r - b - 0.55, 40).translate([0, 0, H - 0.6])


@solid
def bait_barrels():
    """Three barrels on their skid: two of herring in brine for bait, one headed up, a bailing scoop across it."""
    m = [box([-9.4, y - 0.9, 0], [9.4, y + 0.9, 0.6]) for y in (-2.1, 1.6)] + [box([-9.4, -2.4, 0], [9.4, 1.8, 0.5])]
    top = []
    zb = 0.5
    H = WF_TOP - zb
    for i, (x, y) in enumerate(((-6.1, 0.0), (0.05, 0.35), (6.2, -0.1))):
        m.append(_barrel(2.95, H).translate([x, y, zb]))
        if i == 1:
            m += [box([x + u - 0.55, y - 1.9, WF_TOP - 0.62], [x + u + 0.55, y + 1.9, WF_TOP - 0.3]) for u in (-1.2, 0.0, 1.2)]
            continue
        rng = np.random.default_rng(20 + i)
        z = WF_TOP
        top.append(M.cylinder(0.75, 1.9, 1.9, 32).translate([x, y, z - 0.61]))
        for k in range(9):
            a, q = rng.uniform(0, 360), rng.uniform(0.0, 0.95)
            f = _fish(3.0, rng.uniform(0, 360), 0.25, seg=8).scale([1, 0.85, 1.0])
            top.append(f.translate([x + q * math.cos(a), y + q * math.sin(a), z - 0.05 + 0.11 * k]))
        top.append(M.hull(M.cylinder(0.1, 1.7, 1.7, 24).translate([x, y, z - 0.1]) + M.cylinder(0.1, 0.7, 0.7, 24).translate([x, y, z + 0.75])))
    sc = [rev_z([(0, 0), (1.0, 0), (1.15, 1.0), (0.85, 1.0), (0.75, 0.4), (0, 0.4)], 20).translate([-0.4, 0.4, WF_TOP - 0.32]), box([0.3, 0.1, WF_TOP - 0.32], [2.0, 0.7, WF_TOP + 0.1])]
    return union(m) + (union(top + sc) ^ box([-20, -20, WF_TOP - 0.65], [20, 20, 40]))


@solid
def cleaning_table():
    """The fish-cleaning table: a plank top on trestle ends with a shelf, a splashback, cutting boards, fish and fillets,
    the knife, a gut bucket."""
    X, Y, H = 14.0, 4.4, WF_TOP
    m = [box([-X, y - 0.85, 0], [X, y + 0.85, 0.6]) for y in np.linspace(-Y + 0.85, Y - 0.85, 4)]
    fr = np.linspace(-X + 1.0, X - 1.0, 5)
    for x in fr:
        m += [box([x - 0.7, -Y, 0], [x + 0.7, Y, 0.9]), box([x - 0.7, -Y + 0.2, 0.8], [x + 0.7, -Y + 1.7, H - 1.2]), box([x - 0.7, Y - 1.7, 0.8], [x + 0.7, Y - 0.2, H - 1.2])]
        m.append(M.hull_points([(x + dx, y, z) for dx in (-0.55, 0.55) for y, z in ((-Y + 0.8, H - 4.6), (-Y + 0.8, H - 1.0), (Y - 0.8, H - 4.6), (Y - 0.8, H - 1.0))]) - M.hull_points([(x + dx, y, z) for dx in (-9, 9) for y, z in ((-Y + 1.6, H - 4.7), (Y - 1.6, H - 4.7), (-0.6, H - 2.0), (0.6, H - 2.0))]))
    m += [box([-X, y - 0.8, 2.6], [X, y + 0.8, 3.4]) for y in (-Y + 1.2, -0.9, 0.9, Y - 1.2)]
    m += [box([x - 0.55, -Y + 1.0, 0.8], [x + 0.55, Y - 1.0, 2.7]) for x in fr]
    m.append(box([-X, -Y, H - 1.2], [X, Y, H]) - union([box([-99, y - 0.1, H - 0.25], [99, y + 0.1, H + 1]) for y in (-2.2, 0.0, 2.2)]))
    m.append(box([-X + 0.6, Y - 1.3, 0.3], [X - 0.6, Y - 0.4, H - 1.1]) - union([box([-99, Y - 0.6, z - 0.1], [99, 99, z + 0.1]) for z in (3.0, 5.2, 7.4)]))        # boarded back
    # things on the shelf: a tub and folded oilskins
    m += [rev_z([(0, 3.3), (1.9, 3.3), (2.3, 6.4), (1.9, 6.4), (1.6, 4.6), (0, 4.6)], 30).translate([-9.6, 0, 0]), box([2.2, -2.2, 3.3], [6.0, 2.2, 5.4])]
    top = [box([-X, Y - 0.9, H - 0.01], [X, Y, H + 2.4]) - union([box([-99, -99, H + 1.2], [99, Y - 0.75, H + 1.4])]), box([-10.6, -3.0, H - 0.01], [-4.6, 1.6, H + 0.6]), box([-2.6, -3.0, H - 0.01], [3.4, 1.6, H + 0.6])]
    top += [_fish(5.6, 188, 0.3).translate([-7.6, -0.6, H + 0.4]), _fish(4.8, 14, -0.3).translate([-7.4, 0.9, H - 0.15])]
    top += [ext_z(poly([(-1.6, 0.0), (-0.6, 0.55), (1.8, 0.35), (2.2, 0.0), (1.6, -0.35), (-0.6, -0.5)]), 0, 0.4).rotate([0, 0, t]).translate([x, y, H + 0.58]) for x, y, t in ((-0.4, 0.5, 6), (-0.2, -0.6, -4))]
    top += [box([1.0, -2.4, H + 0.55], [2.6, -2.0, H + 0.95]), M.hull_points([(x, y, z) for z in (H + 0.55, H + 0.8) for x, y in ((-1.4, -2.2), (1.1, -2.4), (1.1, -2.0))])]
    top.append(rev_z([(0, H - 0.01), (1.75, H - 0.01), (2.15, H + 2.9), (1.75, H + 2.9), (1.5, H + 1.7), (0, H + 1.7)], 36).translate([6.4, -0.6, 0]))
    top += [_fish(3.4, t, 0.2, seg=8).translate([6.4 + 0.2 * k, -0.6, H + 1.6 + 0.3 * k]) for k, t in enumerate((20, 130))]
    top += [_fish(5.2, t, b).translate([x, y, H + h]) for x, y, t, b, h in ((11.0, 1.8, 175, 0.3, -0.02), (10.9, 0.4, 184, -0.2, 0.0), (11.2, -1.0, 172, 0.3, -0.02), (10.9, -2.5, 180, 0.2, 0.0), (11.1, 1.1, 178, 0.3, 0.42), (10.8, -0.4, 186, 0.2, 0.42), (11.0, -1.8, 176, -0.2, 0.42))]
    return union(m) + (union(top) ^ box([-20, -20, H - 0.2], [20, 20, 40]))


# ================================================================== lobsters and buoys
def _lobster(turn=0.0):
    """A lobster lying flat: carapace, ringed tail and fan, two big claws ahead of it."""
    b = [M.batch_hull([M.sphere(1.0, 12).scale([0.5, 0.42, 0.42]).translate([0.75, 0, 0.3]), M.sphere(1.0, 12).scale([0.6, 0.58, 0.55]).translate([-0.2, 0, 0.3])])]
    b += [M.sphere(1.0, 12).scale([0.36, 0.55 - 0.05 * k, 0.5 - 0.04 * k]).translate([-0.95 - 0.5 * k, 0, 0.25]) for k in range(4)]
    b += [M.hull(M.sphere(0.25, 8).translate([-2.6, 0, 0.2]) + ext_z(circle((-3.15, d), 0.3, 10), 0, 0.4)) for d in (-0.5, 0.0, 0.5)]
    for s in (-1, 1):
        b += [chain([(0.8, s * 0.3, 0.25, 0.25), (1.2, s * 0.95, 0.25, 0.25), (1.7, s * 1.0, 0.3, 0.3)], 8)]
        b.append(M.hull(M.sphere(1.0, 12).scale([0.55, 0.46, 0.42]).translate([2.15, s * 1.0, 0.3]) + M.sphere(0.2, 8).translate([3.1, s * 1.1, 0.25])))
        b.append(M.hull(M.sphere(0.3, 8).translate([2.2, s * 0.6, 0.25]) + M.sphere(0.19, 8).translate([2.95, s * 0.6, 0.22])))
        b += [chain([(0.3 - 0.45 * k, s * 0.4, 0.2, 0.22), (0.45 - 0.75 * k, s * 1.25, 0.18, 0.2)], 6) for k in range(3)]
    return union(b).rotate([0, 0, turn])


@solid
def lobster_tray():
    """A sorting tray of lobsters, claws every way; it sits on a crate."""
    X, Y, h = 7.4, 5.2, WF_BD
    m = box([-X, -Y, 0], [X, Y, h]) - union([box([-99, y - 0.12, h - 0.4], [99, y + 0.12, h + 1]) for y in (-3.1, -1.03, 1.03, 3.1)]) - union([box([x - 0.12, -99, -1], [x + 0.12, -Y + 0.3, 9]) for x in (-6.6, 6.6)])
    L = [(-3.4, 2.4, 8), (3.1, 2.9, 172), (-3.0, -0.4, 186), (3.4, 0.2, -6), (-3.2, -3.2, -4), (3.0, -2.9, 184)]
    b = [_lobster(t).scale([1.08, 1.08, 1.1]).translate([x, y, h]) for x, y, t in L]
    b.append(_lobster(78).scale([1.08, 1.08, 1.1]).translate([0.1, -0.4, h + 0.2]))
    return m + (union(b) ^ box([-20, -20, h - 0.01], [20, 20, 40]))


@solid
def lobster_crate():
    """A lobster crate, the kind that floats alongside: spaced laths on frames, rope beckets, a hinged lid."""
    X, Y, H = 7.6, 5.4, 6.4
    fx = (-X + 0.75, -3.5, 0.0, 3.5, X - 0.75)
    m = [box([x - 0.7, -Y + 0.35, 0], [x + 0.7, Y - 0.35, H - 0.4]) - box([x - 1, -Y + 2.1, 1.0], [x + 1, Y - 2.1, H - 1.3]) for x in fx]
    zs = np.arange(0.5, H - 0.6, 1.02)
    for z in zs:
        m += [box([-X, min(s * (Y - 0.6), s * Y), z - 0.31], [X, max(s * (Y - 0.6), s * Y), z + 0.31]) for s in (-1, 1)]
        m += [box([min(s * (X - 0.7), s * X), -Y + 0.3, z - 0.31], [max(s * (X - 0.7), s * X), Y - 0.3, z + 0.31]) for s in (-1, 1)]
    m.append(box([-X + 0.3, -Y + 0.3, 0], [X - 0.3, Y - 0.3, 0.8]))
    m += [M.hull_points([(x + dx, y, z) for dx in (-0.4, 0.4) for y, z in ((-Y + 1.3, H - 3.2), (-Y + 0.4, H - 3.2), (-Y + 0.4, H - 0.4), (-0.1, H - 0.4), (-0.1, H - 1.0))]) for x in fx]
    m += [M.hull_points([(x + dx, y, z) for dx in (-0.4, 0.4) for y, z in ((Y - 1.3, H - 3.2), (Y - 0.4, H - 3.2), (Y - 0.4, H - 0.4), (0.1, H - 0.4), (0.1, H - 1.0))]) for x in fx]
    m += [box([-X, y - 0.72, H - 0.8], [X, y + 0.72, H]) for y in np.linspace(-Y + 0.72, Y - 0.72, 6)]
    m += [box([x - 0.5, -Y + 0.6, H - 0.1], [x + 0.5, -Y + 2.6, H + 0.25]) for x in (-4.6, 4.6)]
    for s in (-1, 1):                                                            # beckets
        m.append(M.hull_points([(s * (X - 0.1), y, z) for y in (-1.5, 1.5) for z in (3.35, 4.6)] + [(s * (X + 0.5), y, z) for y in (-1.3, 1.3) for z in (4.2, 4.6)]) - box([-99, -0.8, 3.9], [99, 0.8, 9]))
    return union(m)


def _buoy(kind, l=6.0, r=1.35):
    """A wooden buoy lying on its back along -y from its becket at the origin, the top of its stick at y = 0."""
    R = {0: [(0.0, 0.42), (-1.1, 0.42), (-1.15, 0.9), (-1.9, r), (-3.6, r), (-5.2, 0.8), (-5.9, 0.42), (-6.8, 0.42)],
         1: [(0.0, 0.42), (-1.3, 0.42), (-1.35, r * 0.95), (-4.8, r * 0.95), (-4.85, 0.42), (-6.6, 0.42)],
         2: [(0.0, 0.42), (-1.0, 0.42), (-2.6, r), (-3.4, r), (-5.0, 0.42), (-6.4, 0.42)]}[kind]
    pr = poly([(0, R[0][0])] + [(x, y) for y, x in R] + [(0, R[-1][0])])
    m = M.revolve(pr, 28).rotate([-90, 0, 0])
    b = m.bounding_box()
    if b[4] > 0.1:                                                               # y must run to minus
        m = m.mirror([0, 1, 0])
    gr = {0: (-2.1, -3.3), 1: (-2.5, -3.7), 2: (-2.75, -3.25)}[kind]
    return m - union([(box([-9, y - 0.11, -9], [9, y + 0.11, 9]) - M.revolve(poly([(0, -9), (r - 0.24, -9), (r - 0.24, 9), (0, 9)]), 28).rotate([-90, 0, 0])) for y in gr])


def _rack(W, H, pegs, z=WF_BD):
    """A plank rack to hang things on, flat on its back: two posts with the pegs that drop into the wharf, and boards."""
    m = [box([x - 0.9, 0.0, 0], [x + 0.9, H, z]) for x in pegs]
    m += [box([x - 0.75, -2.6, 0], [x + 0.75, 0.1, z]) for x in pegs]
    return m


def _buoys(W, H, pegs, rows, rails):
    """A rack with its buoys: ``rows`` of (height, first kind, [x, ...]), ``rails`` of (height, half width)."""
    z = WF_BD
    m = _rack(W, H, pegs)
    m += [box([-W, y - w, 0], [W, y + w, z]) - (box([-99, y - 0.1, z - 0.3], [99, y + 0.1, z + 1]) if w > 1 else M()) for y, w in rails]
    top = []
    for y0, k0, xs in rows:
        for i, x in enumerate(xs):
            top.append(_buoy((i * 2 + k0) % 3).rotate([0, 0, 4 * (-1) ** (i + k0)]).translate([x, y0 - 0.5, z + 0.42]))
            top.append(ext_z(circle((x, y0 - 0.2), 0.85, 16) - circle((x, y0 - 0.2), 0.42, 12), z - 0.01, z + 0.5))
            top.append(box([x - 0.3, y0 - 0.4, z - 0.01], [x + 0.3, y0 + 1.0, z + 1.1]))
    return union(m) + (union(top) ^ box([-20, -20, z - 0.01], [20, 40, 40]))


@solid
def buoy_rack():
    """Ten buoys hung by their beckets on a two-post rack. Pegs under the posts fit the wharf's sockets."""
    return _buoys(13.0, 19.0, (-4.0, 4.0), ((17.6, 0, (-10.6, -5.9, -1.3, 3.4, 8.0)), (9.2, 1, (-8.4, -3.6, 1.2, 6.0, 10.6))),
                  ((16.9, 1.5), (8.4, 1.5), (12.6, 0.8), (4.2, 0.8), (1.4, 0.8)))


@solid
def buoy_rack_tall():
    """A narrow rack, nine buoys in three rows, on the same pegs."""
    return _buoys(7.4, 26.6, (-4.0, 4.0), ((25.4, 1, (-5.0, -0.2, 5.0)), (17.2, 0, (-4.6, 0.3, 4.9)), (9.0, 2, (-5.1, -0.1, 4.7))),
                  ((24.7, 1.5), (16.5, 1.5), (8.3, 1.5), (20.5, 0.8), (12.3, 0.8), (4.1, 0.8), (1.4, 0.8)))


@solid
def life_ring_rack():
    """A life ring on its board with a boathook and a heaving line, on two posts to fit the wharf's sockets."""
    z = WF_BD
    m = _rack(8.0, 17.0, (-4.0, 4.0))
    m += [box([-7.0, 2.6, 0], [7.0, 17.0, z]) - union([box([x - 0.1, -99, z - 0.3], [x + 0.1, 99, z + 1]) for x in (-4.6, -2.3, 0.0, 2.3, 4.6)])]
    m += [ext_z(poly([(-7.6, 16.6), (7.6, 16.6), (6.4, 18.6), (-6.4, 18.6)]), 0, z)]
    tor = lambda r, t, n=48: M.revolve(poly([(r + t * math.cos(q), t * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 17)[:-1]]), n)
    ring = tor(3.6, 1.05).translate([-0.9, 11.2, z + 0.62])
    top = [ring] + [(tor(3.6, 1.28, 48) ^ box([2.2, -0.75, -9], [9, 0.75, 9])).rotate([0, 0, 45 + 90 * k]).translate([-0.9, 11.2, z + 0.62]) for k in range(4)]
    top += [M.hull_points([(5.6 + dx, y, z + dz) for dx, dz in ((-0.4, 0), (0.4, 0), (-0.25, 0.8), (0.25, 0.8)) for y in (3.4, 16.0)]), ext_z(cs_union([bar((5.6, 15.6), (5.6, 16.6), 0.8), bar((5.6, 15.4), (4.3, 14.6), 0.7), bar((4.4, 14.5), (4.4, 15.4), 0.6)]), z - 0.01, z + 0.8)]
    top += [_torus(1.0, 0.38, 24).translate([-0.9, 4.8, z + 0.25]), _torus(1.55, 0.38, 28).translate([-0.9, 4.8, z + 0.25]), ext_z(circle((-0.9, 4.8), 0.6, 16), z - 0.01, z + 0.5)]
    return union(m) + (union(top) ^ box([-20, -20, z - 0.01], [20, 40, 40]))


# ================================================================== nets
def _net(seed, X, Y, h, plateau, pts):
    """A heap of net fallen in folds, its mesh showing, no higher than ``plateau``; it comes up to that along ``pts``,
    where the corks lie."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 8)
    P = np.array(pts, float)

    def fn(U, V):
        r = np.sqrt((U / X) ** 2 + (V / Y) ** 2)
        a = np.arctan2(V / Y, U / X)
        rim = 1 + 0.07 * np.sin(3 * a + ph[0]) + 0.05 * np.sin(5 * a + ph[1]) + 0.035 * np.sin(9 * a + ph[2])
        q = np.clip(1 - r / (0.96 * rim), 0, 1)
        Z = h * np.minimum(1.0, 1.9 * q) ** 0.6
        fold = 1 - np.abs(np.sin(5.2 * r / rim + 1.1 * np.sin(2 * a + ph[3]) + ph[4]))                # rolled edges, one inside another
        Z = Z + (1.5 * fold ** 0.8 - 0.75) * np.clip(4 * q, 0, 1) + 0.25 * np.sin(8 * a + 3 * r + ph[5]) * np.clip(4 * q, 0, 1)
        d = np.full(U.shape, 99.0)
        for A, B in zip(P, P[1:]):
            t = np.clip(((U - A[0]) * (B[0] - A[0]) + (V - A[1]) * (B[1] - A[1])) / max(1e-6, float(((B - A) ** 2).sum())), 0, 1)
            d = np.minimum(d, np.hypot(U - A[0] - t * (B[0] - A[0]), V - A[1] - t * (B[1] - A[1])))
        flat = plateau + 0.5 - 1.1 * np.maximum(0, d - 0.95)
        w = math.pi / 1.55                                                       # the mesh: cords standing 0.3 off the folds
        k1, k2 = np.abs(np.sin((U + 0.6 * V + 0.5 * Z) * w)), np.abs(np.sin((U - 0.6 * V - 0.5 * Z) * w))
        cord = np.clip(1 - np.minimum(k1, k2) * 1.9, 0, 1)
        Z = np.maximum(np.minimum(Z + 0.42 * cord - 0.2, plateau), np.minimum(flat, plateau))
        return np.where(q > 0, np.clip(Z, 0.25, plateau), -0.45)
    return field(-X * 1.2, X * 1.2, -Y * 1.2, Y * 1.2, 0.2, fn, -0.5).trim_by_plane((0, 0, 1), 0.0)


def _floats(pts, z):
    """Corks on their headrope, lying on the net at z: the rope, and a cork at every step along it."""
    P = [np.array(p, float) for p in pts]
    m = [M.hull_points([(p[0] + dx, p[1] + dy, z + dz) for p in (a, b) for dx, dy in ((-0.28, 0), (0.28, 0), (0, -0.28), (0, 0.28)) for dz in (-0.01, 0.42)]) for a, b in zip(P, P[1:])]
    d = 0.0
    nxt = 1.0
    for a, b in zip(P, P[1:]):
        l = float(np.linalg.norm(b - a))
        while nxt < d + l:
            c = a + (b - a) * (nxt - d) / l
            t = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            m.append(M.revolve(poly([(0, -0.95), (0.55, -0.95), (0.85, -0.6), (0.85, 0.6), (0.55, 0.95), (0, 0.95)]), 16).rotate([0, 90, t]).translate([c[0], c[1], z + 0.55]))
            nxt += 2.5
        d += l
    return union(m) ^ box([-60, -60, z - 0.01], [60, 60, 60])


@solid
def net_heap():
    """A purse net heaped on the wharf, its corks strung over the top."""
    pts = [(8.6 * math.cos(t) * (1 - 0.11 * t), 5.0 * math.sin(t) * (1 - 0.11 * t)) for t in np.arange(0.3, 6.4, 0.35)]
    return _net(4, 13.5, 9.0, 4.3, WF_NET, pts) + _floats(pts, WF_NET)


@solid
def net_flaked():
    """A gill net flaked down in long bights, corks along one side."""
    pts = [(x, 2.3 * math.sin(x * 0.62) + 0.6) for x in np.arange(-10.6, 10.7, 0.7)]
    return _net(12, 15.5, 7.2, 4.3, WF_NET, pts) + _floats(pts, WF_NET)


@solid
def net_drying():
    """A net hung over a rail to dry, spread to the ground on both sides, corks along its foot; you see through it."""
    L, H, B = 21.0, 17.0, 10.6
    m = []
    th = math.atan2(H, B)
    sl = math.hypot(H, B)
    lat = [bar((u, 0), (u + 12.6, 21.8), 0.5) for u in np.arange(-L - 14, L + 1, 1.9)] + [bar((u, 0), (u - 12.6, 21.8), 0.5) for u in np.arange(-L, L + 15, 1.9)]
    edge = poly([(-L, 0), (L, 0)] + [(L - 1.1 * math.sin(math.pi * v) - 0.6 * v, sl * v) for v in np.linspace(0.05, 1, 12)] + [(-L + 1.1 * math.sin(math.pi * v) + 0.6 * v, sl * v) for v in np.linspace(1, 0.05, 12)])
    net = (cs_union(lat) ^ edge) + (edge - edge.offset(-0.75))
    pan = ext_z(net, -0.32, 0.32)
    for s in (-1, 1):
        q = pan.rotate([90, 0, 0])                                               # stood up in x, z
        q = q.rotate([-s * (90 - math.degrees(th)), 0, 0]).translate([0, -s * B, 0])
        m.append(q)
        m.append(M.hull_points([(x, -s * (B + d), z) for x in (-L, L) for d, z in ((0.6, 0), (-0.9, 0), (0.4, 0.8), (-0.6, 0.8))]))
        m += [M.hull(M.cylinder(0.05, 0.75, 0.75, 14) + M.cylinder(0.05, 0.95, 0.95, 14).translate([0, 0, 0.6]) + M.cylinder(0.05, 0.6, 0.6, 14).translate([0, 0, 1.5])).translate([x, -s * (B + 0.1), 0]) for x in np.arange(-L + 1.2, L, 2.65)]
    m.append(M.hull_points([(x, y, z) for x in (-L - 1.4, L + 1.4) for y, z in ((0, H - 1.3), (-0.75, H - 0.5), (0.75, H - 0.5), (-0.6, H + 0.5), (0.6, H + 0.5))]))
    for x in (-L - 0.2, -L / 3, L / 3, L + 0.2):                                 # crossed poles under the rail
        for s in (-1, 1):
            m.append(beam((x, s * (B - 1.6), 0.5), (x, -s * 0.9, H + 1.6), 1.0, 1.1))
        m.append(box([x - 0.7, -B - 0.6, 0], [x + 0.7, B + 0.6, 0.8]))
    return union(m) ^ box([-60, -60, 0], [60, 60, 60])


# ================================================================== piles, gulls, iron
def _gull(turn=0.0, look=0.0):
    """A herring gull standing on z = 0, facing +x, on a stout pair of legs run together."""
    b = [chain([(1.1, 0, 2.2, 0.72), (0.1, 0, 1.95, 1.0), (-1.2, 0, 1.75, 0.72), (-2.6, 0, 1.55, 0.3)], 16),
         M.hull(M.sphere(0.75, 14).translate([0.9, 0, 2.3]) + M.sphere(0.5, 14).translate([1.35, 0, 3.35])), M.sphere(0.62, 16).scale([1.1, 1, 0.95]).translate([1.45, 0, 3.55]),
         M.cylinder(1.05, 0.3, 0.12, 8).rotate([0, 97, 0]).translate([1.9, 0, 3.52]),
         M.hull(M.cylinder(0.2, 0.85, 0.75, 14).translate([0.2, 0, -0.02]) + M.sphere(0.6, 14).translate([0.1, 0, 1.4]))]
    b += [M.hull(union([M.sphere(0.5, 10).scale([1.4, 0.5, 0.9]).translate([0.3, s * 0.85, 2.2]), M.sphere(0.24, 8).translate([-2.2, s * 0.5, 1.95]), M.sphere(0.2, 8).translate([-3.1, s * 0.16, 1.9])])) for s in (-1, 1)]
    b += [M.hull(M.sphere(0.24, 8).translate([-3.1, 0, 1.85]) + M.sphere(0.5, 8).translate([-1.0, 0, 1.5]))]
    return union(b).rotate([0, 0, turn])


def _pile(x0, y0, x1, y1, H, r=1.9):
    """A pile from (x0, y0) at the bottom to (x1, y1) at the top, its bark worn at the tide line."""
    c = [M.cylinder(0.02, a, a, 18).translate([x, y, z]) for x, y, z, a in ((x0, y0, 0, r + 0.1), (x0 + (x1 - x0) * 0.4, y0 + (y1 - y0) * 0.4, H * 0.4, r), (x0 + (x1 - x0) * 0.62, y0 + (y1 - y0) * 0.62, H * 0.62, r - 0.2), (x1, y1, H - 0.02, r - 0.1))]
    return union([M.batch_hull([a, b]) for a, b in zip(c, c[1:])])


@solid
def dolphin():
    """A mooring dolphin: five piles drawn together and lashed with wire, weed at the tide line, tin caps, and a gull on
    the king pile."""
    H = WF_PILE
    m = [ext_z(circle((0, 0), 8.0, 40), 0, 0.6)]
    top = []
    for k in range(4):
        a = 45 + 90 * k
        p, q = polar(5.0, a), polar(2.75, a)
        m.append(_pile(*p, *q, H))
        top.append(rev_z([(0, H - 0.01), (1.8, H - 0.01), (1.95, H + 0.15), (0.4, H + 1.35), (0, H + 1.35)], 24).translate([*q, 0]))
        rng = np.random.default_rng(k)
        m += [M.sphere(rng.uniform(0.45, 0.8), 8).scale([1, 1, 1.5]).translate([*polar(rng.uniform(1.2, 1.7), rng.uniform(0, 360), (p[0] + (q[0] - p[0]) * 0.3, p[1] + (q[1] - p[1]) * 0.3)), rng.uniform(4.5, 9.0)]) for _ in range(9)]
    m.append(_pile(0, 0, 0, 0, H, 1.7))
    for z in (H - 7.2, H - 6.3, H - 5.4, H - 3.4, H - 2.5):
        r = 5.0 + (2.75 - 5.0) * z / H
        s = cs_union([circle(polar(r, 45 + 90 * k), 2.15, 24) for k in range(4)]).hull()
        m.append(M.hull(ext_z(s.offset(-0.35), z - 0.45, z - 0.44) + ext_z(s, z, z + 0.1) + ext_z(s.offset(-0.35), z + 0.44, z + 0.45)))
    top.append(ext_z(circle((0, 0), 1.75, 24), H - 0.01, H + 1.2))
    top.append(_gull(-25).translate([0, 0, H + 1.18]))
    return union(m) + union(top)


@solid
def gull_piles():
    """Two old piles with a cross timber bolted between them, tyre fender and all, three gulls along the top."""
    H = WF_PILE
    m = [ext_z(rrect(-11.0, -4.6, 11.0, 4.6, 3.0), 0, 0.6)]
    for x in (-6.6, 6.6):
        m.append(_pile(x * 1.05, 0, x, 0, H - 3.0, 2.0))
        rng = np.random.default_rng(int(x) + 40)
        m += [M.sphere(rng.uniform(0.45, 0.85), 8).scale([1, 1, 1.5]).translate([*polar(rng.uniform(1.4, 1.9), rng.uniform(0, 360), (x * 1.04, 0)), rng.uniform(4.0, 8.5)]) for _ in range(12)]
        s = 1 if x < 0 else -1
        m.append(beam((x + s * 1.0, 0, H - 9.4), (x + s * 5.4, 0, H - 4.6), 1.5, 1.6))
    m.append(box([-10.4, -1.15, H - 4.0], [10.4, 1.15, H]) - union([box([-99, s * 1.15 - 0.12, H - 2.1], [99, s * 1.15 + 0.12, H - 1.9]) for s in (-1, 1)]))
    m += [M.hull_points([(s * a, y, z) for y in (-1.15, 1.15) for a, z in ((8.0, H - 6.4), (8.0, H - 3.9), (10.4, H - 3.9))]) for s in (-1, 1)]
    m += [beam((-5.2, 0, 3.0), (5.4, 0, 13.6), 1.3, 1.4)]
    m += [M.hull(M.cylinder(0.05, 0.75, 0.75, 4).rotate([0, 0, 45]).rotate([90 * s, 0, 0]).translate([x, -s * 1.1, H - 2.6]) + M.cylinder(0.05, 0.4, 0.4, 4).rotate([0, 0, 45]).rotate([90 * s, 0, 0]).translate([x, -s * 1.5, H - 2.45])) for x in (-6.6, 6.6) for s in (-1, 1)]
    top = [_gull(t).translate([x, 0, H]) for x, t in ((-7.2, -160), (0.4, -20), (7.0, 35))]
    return union(m) + union(top)


@solid
def hand_winch():
    """A two-speed hand winch on its timber bed: cast side frames, the big gear and its pinion, a drum full of rope, the
    crank and its grip."""
    X, Y = 7.4, 5.2
    m = [box([-X, y - 1.2, 0], [X, y + 1.2, 1.8]) for y in (-3.6, 3.6)] + [box([x - 1.1, -Y, 0], [x + 1.1, Y, 1.3]) for x in (-5.6, 0.0, 5.6)]
    zc, r = 7.0, 2.0
    fr = cs_union([poly([(-5.4, 1.7), (-3.4, 1.7), (-0.4, 7.0), (0.4, 7.0), (3.4, 1.7), (5.4, 1.7), (1.6, 8.6), (-1.6, 8.6)]), circle((0, zc), 1.6, 28), poly([(-5.4, 1.7), (5.4, 1.7), (5.0, 2.6), (-5.0, 2.6)]), poly([(-2.9, 4.0), (2.9, 4.0), (2.4, 5.0), (-2.4, 5.0)])])
    m += [along_y(fr, y - 0.55, y + 0.55) for y in (-3.6, 3.6)]
    drum = lambda q: cs_union([circle((0, zc), q, 40), poly([(-q / S2, zc - q / S2), (0, zc - q * S2), (q / S2, zc - q / S2)])])
    m.append(along_y(drum(r), -3.2, 3.2))
    m.append(box([-0.5, -3.3, 1.2], [0.5, 3.3, zc - 1.0]))                       # the web that carries it
    m += [along_y(drum(r + 0.35), y - 0.32, y + 0.32) for y in np.arange(-2.5, 2.6, 0.78)]
    m += [along_y(drum(r + 1.0), y - 0.35, y + 0.35) for y in (-3.05, 3.05)]
    g, n = 3.5, 26                                                               # gear and pinion outside the back frame
    teeth = cs_union([circle((0, zc), g, 60)] + [poly([(g - 0.2, -0.34), (g + 0.5, -0.17), (g + 0.5, 0.17), (g - 0.2, 0.34)]).rotate(360.0 * k / n).translate((0, zc)) for k in range(n)])
    m.append(along_y(teeth - cs_union([circle(polar(2.1, 60 * k, (0, zc)), 0.62, 14) for k in range(6)]), 4.1, 5.0))
    m.append(M.hull_points([(x, y, z) for y in (4.1, 5.0) for x, z in ((-0.9, 1.2), (0.9, 1.2), (-2.6, 3.2), (2.6, 3.2), (-2.6, 4.2), (2.6, 4.2))]))
    m.append(along_y(circle((0, zc), 0.8, 20), 3.5, 5.6))
    for s in (1,):                                                               # the crank, at the front, standing upright
        m.append(along_y(circle((0, zc), 0.95, 20), -5.4, -3.5))
        m.append(M.hull_points([(x, y, z) for x in (-0.55, 0.55) for y, z in ((-5.4, zc - 0.7), (-4.4, zc - 0.7), (-5.4, zc + 5.0), (-4.4, zc + 5.0))]))
        m.append(M.hull_points([(x, y, z) for x in (-0.6, 0.6) for y, z in ((-4.0, zc - 0.5), (-5.4, zc - 0.5), (-4.0, zc - 2.2))]))
        m.append(M.hull_points([(x, y, z) for x, e in ((-0.55, 0), (0.55, 0)) for y, z in ((-5.3, zc + 2.8), (-5.3, zc + 4.9), (-7.2, zc + 4.7), (-7.2, zc + 5.0), (-5.3, zc + 5.0))]))
    m += [bolt_z(x, y, 1.75, 0.4, 0.4) for x in (-6.6, 6.6) for y in (-3.6, 3.6)]
    return union(m)


@solid
def anchor():
    """A fisherman's anchor lying on two timbers, its stock passed through the shank, chain ranged round it to a ring."""
    m = [box([x - 1.0, -7.4, 0], [x + 1.0, 7.4, 1.4]) for x in (-7.6, 7.4)] + [box([-10.0, y - 0.7, 0], [10.0, y + 0.7, 0.8]) for y in (-5.6, 0.0, 5.6)]
    z = 0.75
    sh = M.hull_points([(-8.0, y, q) for y in (-0.8, 0.8) for q in (z, z + 1.5)] + [(8.6, y, q) for y in (-0.6, 0.6) for q in (z, z + 1.5)])
    a = np.linspace(-62, 62, 15)
    c = (0.4, 0.0)
    R = 9.0
    arm = [M.hull_points([(c[0] - (R + e) * math.cos(math.radians(p)), c[1] + (R + e) * math.sin(math.radians(p)), q) for p in (u, v) for e in (-0.7, 0.7) for q in (z - 0.7, z + 1.5)]) for u, v in zip(a, a[1:])]
    pl = []
    for s in (-1, 1):
        t = math.radians(62)
        x, y = c[0] - R * math.cos(t), s * R * math.sin(t)
        pl.append(ext_z(poly([(0.0, -1.7), (1.6, -1.2), (3.3, 0.0), (1.6, 1.2), (0.0, 1.7)]).rotate(s * 38).translate((x - 0.4, y - s * 0.6)), 0, z + 1.9))
    m += [sh] + arm + pl
    m.append(M.hull_points([(6.3 + dx, y, q) for dx in (-0.55, 0.55) for y in (-6.2, 6.2) for q in (0.0, 2.0)]))
    m += [M.sphere(0.95, 14).translate([6.3, y, 1.2]) for y in (-6.4, 6.4)]
    m.append(M.revolve(poly([(1.0, 0.0), (1.9, 0.0), (1.9, 1.1), (1.0, 1.1)]), 28).translate([9.9, 0, 0.3]) + M.cylinder(0.4, 1.9, 1.9, 24).translate([9.9, 0, 0]))
    lk = []                                                                      # stud chain: links laid flat and on edge by turns
    path = [(9.8, -1.8), (8.9, -3.6), (6.8, -4.4), (4.2, -4.6), (1.6, -4.0), (-0.6, -3.2), (-2.8, -3.6), (-4.0, -5.0), (-2.2, -6.2), (0.2, -6.0), (2.6, -6.4), (4.8, -6.8)]
    pts = []
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        n = max(1, int(round(math.hypot(x1 - x0, y1 - y0) / 1.25)))
        pts += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, math.degrees(math.atan2(y1 - y0, x1 - x0))) for i in range(n)]
    for i, (x, y, t) in enumerate(pts):
        if i % 2:
            lk.append(M.hull_points([(u, v, q) for u in (-0.95, 0.95) for v in (-0.28, 0.28) for q in (0.0, 1.5)]).rotate([0, 0, t]).translate([x, y, 0.0]))
        else:
            lk.append(ext_z(rrect(-1.0, -0.72, 1.0, 0.72, 0.6), 0.0, 1.15).rotate([0, 0, t]).translate([x, y, 0.0]))
    m += lk
    return union(m)


@solid
def bollard():
    """A cast mooring bollard on its base plate, a hawser made fast to it."""
    m = [ext_z(rrect(-3.2, -3.2, 3.2, 3.2, 0.7), 0, 0.8), rev_z([(0, 0.7), (2.4, 0.7), (1.75, 1.6), (1.6, 3.0), (1.75, 4.6), (2.5, 5.4), (2.5, 6.0), (1.9, 6.7), (0.8, 7.0), (0, 7.0)], 36)]
    m += [bolt_z(sx * 2.55, sy * 2.55, 0.8, 0.42, 0.35) for sx in (-1, 1) for sy in (-1, 1)]
    m += [_torus(1.9, 0.42, 28).rotate([4 * (-1) ** k, 0, 0]).translate([0, 0, 1.9 + 0.8 * k]) for k in range(3)]
    return union(m)


@solid
def rope_coils():
    """Hawsers coiled down on a grating: one big, one small, a fender of plaited rope lying across."""
    m = [box([-9.0, y - 0.7, 0], [9.0, y + 0.7, 0.7]) for y in (-4.2, -1.4, 1.4, 4.2)] + [box([x - 0.7, -5.2, 0], [x + 0.7, 5.2, 1.3]) for x in (-7.8, -5.2, -2.6, 0.0, 2.6, 5.2, 7.8)]
    c = (-3.8, 0.0)
    m += [_torus(r, 0.55, 34).translate([c[0] + 0.12 * math.sin(k * 1.7), c[1] + 0.12 * math.cos(k * 1.7), 1.65 + 0.85 * k]) for k in range(4) for r in (3.4 - 0.15 * (k % 2), 2.3 - 0.15 * (k % 2))]
    m += [M.cylinder(3.35, 3.3, 3.2, 34).translate([*c, 1.0]) - M.cylinder(9, 1.75, 1.75, 28).translate([*c, 1.6])]
    d = (5.0, -1.4)
    m += [_torus(r, 0.45, 28).translate([*d, 1.6 + 0.7 * k]) for k in range(2) for r in (2.4, 1.5, 0.6)] + [M.cylinder(1.3, 2.2, 2.2, 26).translate([*d, 1.0])]
    f = [M.hull(M.sphere(1.0, 12).translate([2.6, 3.7, 2.2]) + M.sphere(1.0, 12).translate([7.6, 3.4, 2.2]))]
    f += [M.revolve(poly([(0, -0.22), (1.2, -0.22), (1.2, 0.22), (0, 0.22)]), 18).rotate([0, 90 - 18 * (-1) ** k, -3]).translate([3.0 + 0.72 * k, 3.68 - 0.04 * k, 2.2]) for k in range(7)] + [box([2.4, 2.9, 0.6], [7.8, 4.3, 2.0])]
    return union(m + f)


# ================================================================== the scene
def scene_wharf():
    """The wharf: two sections end to end over the water with the catch coming in, the boats laid up on the shore side."""
    s = {}
    rng = np.random.default_rng(8)
    X = 90.0
    F._put(s, "water", field(-X - 6, X + 6, -56, 34, 1.5, lambda U, V: 1.0 + 0.32 * np.sin(0.42 * U + 0.9 * np.sin(0.13 * V)) * np.sin(0.55 * V + 1.2 * np.sin(0.09 * U)) + 0.12 * np.sin(1.3 * U - 0.9 * V), 0.0))
    F._put(s, "shingle", M.hull_points([(x, y, z) for x in (-X - 6, X + 6) for y, z in ((27.5, 0), (76, 0), (31.5, WF_H - 0.2), (76, WF_H - 0.2))]))
    st = []
    for _ in range(330):
        x, y = rng.uniform(-X - 4, X + 4), rng.uniform(33, 75)
        st.append(M.sphere(rng.uniform(0.25, 0.6), 6).scale([1.3, 1, 0.5]).translate([x, y, WF_H - 0.2]))
    F._put(s, "stones", union(st))
    w = wharf_section()
    for x in (-WD_X, WD_X):
        show_at(s, w, "Gray", None, x, 0, WF_H, 180, tilt=180)
    P = WF_H
    put = lambda m, c, ch, x, y, rz=0.0, z=P, **k: show_at(s, m, c, ch, x, y, z, rz, **k)
    put(trap_stack(), "Caramel", None, -72, 12, 90)
    put(trap_row(), "Caramel", None, -76, -16, 90)
    put(trap_on_end(), "Caramel", None, -54, -18, 20)
    put(net_heap(), "Mistletoe Green", (WF_NET, "Pumpkin Orange"), -42, 8, 10)
    put(net_flaked(), "Mistletoe Green", (WF_NET, "Pumpkin Orange"), 62, 14, -6)
    put(cleaning_table(), "Caramel", (WF_TOP, "Silver"), -8, 10, 0)
    put(fish_boxes(), "Caramel", (WF_TOP, "Silver"), 18, 6, 8)
    put(bait_barrels(), "Caramel", (WF_TOP, "Silver"), 34, -10, -12)
    c, t = lobster_crate(), lobster_tray()
    for x, y, r in ((-18, -14, 12), (6, -17, -6)):
        put(c, "Caramel", None, x, y, r)
        put(t, "Caramel", (WF_BD, "Red"), x, y, r, P + 6.45)
    put(hand_winch(), "Black", None, 72, -14, -20)
    put(anchor(), "Black", None, 52, -14, 70)
    b = bollard()
    put(b, "Black", None, -34, -23.5)
    put(b, "Black", None, 22, -23.5)
    put(rope_coils(), "Caramel", None, -34, -11, 90)
    WH = P - 0.0
    # racks: their pegs in the sockets, faces to the water
    show_at(s, buoy_rack(), "Caramel", (WF_BD, "Pumpkin Orange"), -WD_X - 32, 25.2, WH, 0, stand=True)
    show_at(s, life_ring_rack(), "Caramel", (WF_BD, "Pumpkin Orange"), -WD_X + 32, 25.2, WH, 0, stand=True)
    show_at(s, buoy_rack_tall(), "Caramel", (WF_BD, "Pumpkin Orange"), WD_X - 32, 25.2, WH, 0, stand=True)
    # the shore: boats
    put(dory_nested(), "Mistletoe Green", None, -6, 52, 6)
    tr = trestle()
    dx, a = 11.0, math.radians(-8)
    ox, oy = 56.0, 48.0
    for q in (-dx, dx):
        put(tr, "Caramel", None, ox + q * math.cos(a), oy + q * math.sin(a), -8)
    zg = DY_Z + 1.9 * (dx / DY_L) ** 2 + 0.1
    show_at(s, dory_plain(), "Red", None, ox, oy, P + 7.95 + zg, -8, tilt=180)
    put(net_drying(), "Mistletoe Green", None, -62, 54, 4)
    # in the water
    show_at(s, dory_oars(), "Sunflower Yellow", None, -6, -43, 0.4, 187)
    show_at(s, dolphin(), "Cocoa Brown", (WF_PILE, "White"), -62, -42, 0.2, 0)
    show_at(s, gull_piles(), "Cocoa Brown", (WF_PILE, "White"), 56, -41, 0.2, 0)
    return s


STANDINS = {"water": ["#3E6E7E", 0.25, 0.0], "shingle": ["#9A917F", 0.95, 0.0], "stones": ["#B4AC9C", 0.95, 0.0]}
SCENES = {"wharf": scene_wharf}
