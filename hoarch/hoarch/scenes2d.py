"""Scenery packs, second batch (SCENERY_BATCH2.md): the lakeside camp and the pumpkin patch. Same rules as
hoarch.scenes2."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import along_x, along_y, solid
from .flatloads4 import rev_z
from .flatloads5b import polar
from .flatloads7 import above, smooth
from .flatloads7c import bar
from .flatloads8 import chain, stroke
from .locoengine import cyl_x, ext_z, rrect, tear
from .flatloads3b import cyl_y
from .scenes2 import blob, loft, show_at, sq
from .storefront import text_cs

S2 = math.sqrt(2.0)


def rod(a, b, r, r1=None, seg=12):
    """A round stick from a to b."""
    return M.hull(M.sphere(r, seg).translate(list(a)) + M.sphere(r if r1 is None else r1, seg).translate(list(b)))


# ================================================================== 1. the lakeside camp
CAMP_Z = 0.8                 # tents: the board floor below, canvas above
GUNWALE_Z = 3.6              # canoes: painted hull below, wood above
FIRE_Z = 1.8                 # the fire ring: stones below, flame above
TABLE_Z = 9.0                # picnic tables: boards below, the cloth above
BEAR_Z = 0.5                 # the bears: the ground below, the bears above
SIGN_Z = 1.2                 # the trail sign: board below, letters above


def _canoe_half(L, B, n=41):
    """Half widths of a canoe along its length: full amidships, fine at the ends."""
    x = np.linspace(-L / 2, L / 2, n)
    t = np.clip(np.abs(2 * x / L), 0, 1)
    return x, B / 2 * np.maximum(1 - t ** 2.4, 0.0) ** 0.75


def _boat(L, B, z, grow=0.0):
    x, w = _canoe_half(L, B)
    w = np.maximum(w + grow, 0.05)
    return poly([(a, b) for a, b in zip(x, w)] + [(a, -b) for a, b in zip(x[::-1], w[::-1])])


@solid
def canoe():
    """A wood-and-canvas canoe cut at its waterline, so it floats on any water or sits on a beach: planked and ribbed
    inside, two cane seats and a thwart, a paddle and two packs aboard."""
    L, B, h = 56.0, 10.2, GUNWALE_Z
    prof = [(0.0, 0.84, 0.94), (0.8, 0.93, 0.965), (1.6, 0.98, 0.985), (2.6, 1.0, 1.0), (h, 0.985, 1.0)]
    hull = union([M.hull(ext_z(_boat(L * q0, B * b0, 0), z0, z0 + 0.01) + ext_z(_boat(L * q1, B * b1, 0), z1 - 0.01, z1)) for (z0, b0, q0), (z1, b1, q1) in zip(prof, prof[1:])])
    inside = union([M.hull(ext_z(_boat(L * 0.9, B * 0.985 - 1.5, 0), 0.8, 0.81) + ext_z(_boat(L * 0.955, B * 0.985 - 1.5, 0), h + 0.9, h + 0.91))])
    m = [hull - inside]
    ribs = union([box([x - 0.32, -9, 0.7], [x + 0.32, 9, h - 0.3]) for x in np.arange(-22.5, 22.6, 2.5)])
    shell = hull ^ (inside - union([M.hull(ext_z(_boat(L * 0.9, B * 0.985 - 2.1, 0), 1.05, 1.06) + ext_z(_boat(L * 0.955, B * 0.985 - 2.1, 0), h + 0.9, h + 0.91))]))
    m.append(shell ^ ribs)
    m += [box([-23, y - 0.55, 0.7], [23, y + 0.55, 1.0]) ^ hull for y in (-1.7, 0.0, 1.7)]                      # floor slats
    rim = ext_z(_boat(L, B * 0.985, 0, 0.22) - _boat(L * 0.955, B * 0.985 - 1.5, 0), h - 0.01, h + 0.7)          # gunwales
    m.append(rim)
    for s in (-1, 1):                                                            # end decks, their little rise and coaming
        d = M.hull(ext_z(_boat(L, B * 0.985, 0, 0.1) ^ (CS.square((9.5, 12)).translate((L / 2 - 9.0 if s > 0 else -L / 2 - 0.5, -6))), h - 0.01, h + 0.7)
                   + box([s * (L / 2 - 1.6), -0.35, h + 0.7], [s * (L / 2 - 0.5), 0.35, h + 1.7]))
        m.append(d ^ ext_z(_boat(L, B * 0.985, 0, 0.12), 0, 20))
    keep = lambda x0, x1, z1=0.75: ext_z(_boat(L * 0.97, B * 0.985 - 0.8, 0) ^ CS.square((x1 - x0, 12)).translate((x0, -6)), h - 0.01, h + z1)
    for x0, x1 in ((-17.4, -13.9), (12.6, 16.1)):                                # seats, their cane
        m.append(keep(x0, x1) - union([box([x0 + 0.6 + 0.6 * k, y, h + 0.45], [x0 + 0.85 + 0.6 * k, y + 0.28, h + 2]) for k in range(4) for y in np.arange(-2.2, 2.0, 0.6)]))
    m.append(keep(-0.7, 0.7))                                                    # thwart
    pad = cs_union([bar((-15.6, 0), (3.6, 0), 0.75), poly([(2.6, -0.37), (4.0, -0.95), (7.6, -0.9), (8.5, 0.0), (7.6, 0.9), (4.0, 0.95), (2.6, 0.37)]), bar((-15.8, -0.8), (-15.8, 0.8), 0.8)]).rotate(2)
    m.append(ext_z(pad.translate((0.0, -1.2)), h + 0.55, h + 1.45))              # a paddle lying along the seat, the packs and the thwart
    body = cs_union([rrect(-9.2, -2.8, -4.2, 2.6, 1.0)])                          # packs amidships
    m.append(M.hull(ext_z(body.offset(-0.25), 0.7, 0.8) + ext_z(body, 1.6, 3.2) + ext_z(body.offset(-0.7), h + 0.8, h + 0.9)) - union([box([-8.0 + 2.2 * k, -9, h + 0.55], [-7.5 + 2.2 * k, 9, h + 3]) for k in range(2)]))
    b2 = rrect(3.2, -2.6, 8.0, 2.6, 0.5)
    m.append(ext_z(b2, 0.7, h + 1.0) + ext_z(b2.offset(0.2), h + 0.4, h + 1.0) - union([box([3, y - 0.1, h + 0.75], [9, y + 0.1, h + 3]) for y in (-1.3, 0, 1.3)]))
    return union(m)


@solid
def canoe_over():
    """A canoe turned over on the beach: the planked bottom with its keel and rubbing strakes."""
    L, B = 56.0, 10.2
    prof = [(0.0, 1.0, 1.0), (1.2, 1.0, 0.995), (2.4, 0.95, 0.975), (3.4, 0.8, 0.94), (4.0, 0.6, 0.9), (4.3, 0.4, 0.86)]
    m = [M.hull(ext_z(_boat(L * q0, B * b0, 0), z0, z0 + 0.01) + ext_z(_boat(L * q1, B * b1, 0), z1 - 0.01, z1)) for (z0, b0, q0), (z1, b1, q1) in zip(prof, prof[1:])]
    m.append(ext_z(_boat(L, B, 0, 0.35), 0, 0.7))                                # gunwales
    m.append(box([-L * 0.42, -0.35, 3.0], [L * 0.42, 0.35, 4.75]))               # keel
    m += [box([-16, y - 0.22, 2.0], [16, y + 0.22, 4.35]) ^ M.hull(ext_z(_boat(L * 0.95, B, 0, 0.0), 2.0, 2.01) + ext_z(_boat(L * 0.84, B * 0.5, 0), 4.5, 4.51)) for y in (-2.6, 2.6)]
    return union(m) - union([box([x - 0.1, -9, 4.05], [x + 0.1, -0.5, 9]) + box([x - 0.1, 0.5, 4.05], [x + 0.1, 9, 9]) for x in np.arange(-20, 20.1, 4.0)])


@solid
def wall_tent():
    """A canvas wall tent on its board floor: the roof sagging between ridge and eaves, the flaps tied back, two cots,
    a lantern and a trunk inside."""
    W, D, wall, ridge = 13.4, 17.5, 11.0, 27.0                                    # half width, half depth, heights
    fl = box([-W - 1.2, -D - 5.0, 0], [W + 1.2, D + 1.2, CAMP_Z]) - union([box([x - 0.1, -30, CAMP_Z - 0.25], [x + 0.1, 30, 9]) for x in np.arange(-W + 0.4, W, 2.05)])
    curve = [(W + 0.75, wall - 0.9), (W + 0.75, wall)] + [(W * t, wall + (ridge - wall) * (1 - t) - 2.2 * math.sin(math.pi * t) * 0.62) for t in np.linspace(0.94, 0.06, 12)] + [(0.7, ridge), (0, ridge)]
    outer = lambda d: poly([(W - d, 0.0), (W - d, wall - 0.9 - d)] + ([(W + 0.75, wall - 0.15)] if d == 0 else []) + [(x - d * 0.75, z - d) for x, z in curve[(1 if d == 0 else 2):-1]] + [(0, ridge - d * 1.5)] +
                              [(-(x - d * 0.75), z - d) for x, z in curve[(1 if d == 0 else 2):-1]][::-1] + ([(-W - 0.75, wall - 0.15)] if d == 0 else []) + [(-W + d, wall - 0.9 - d), (-W + d, 0.0)])
    sec, inn = outer(0), outer(0.95)
    shell = along_y(sec, -D, D).translate([0, 0, 0]) - along_y(inn, -D - 1, D - 0.95)
    parts = [fl, shell ^ box([-40, -40, CAMP_Z - 0.02], [40, 40, 60])]
    front = sec - poly([(-7.4, 0), (-6.6, 6.0), (0, 21.6), (6.6, 6.0), (7.4, 0)])                                 # the front: flaps tied back
    parts.append(along_y(front, -D, -D + 0.9) ^ box([-40, -40, CAMP_Z - 0.02], [40, 40, 60]))
    for s in (-1, 1):                                                            # the rolled flaps, their ties, and the seams
        parts.append(chain([(s * 7.6, -D + 0.2, CAMP_Z + 0.4, 1.0), (s * 6.9, -D + 0.1, 5.6, 1.2), (s * 3.6, -D + 0.2, 13.6, 0.8), (s * 0.7, -D + 0.3, 20.4, 0.5)], 14) ^ box([-40, -40, CAMP_Z - 0.02], [40, 40, 60]))
        parts.append(rev_z([(0.9, -0.3), (1.5, -0.3), (1.5, 0.3), (0.9, 0.3)], 18).translate([s * 7.0, -D + 0.1, 5.4]))
        parts += [along_y(poly([(s * (W + 0.05), CAMP_Z), (s * (W + 0.3), CAMP_Z), (s * (W + 0.3), wall - 1.2), (s * (W + 0.05), wall - 1.0)]), y - 0.25, y + 0.25) for y in np.arange(-D + 0.25, D, 5.75)]
        # a cot each side, a blanket roll at its head
        x0, x1 = sorted((s * 12.3, s * 6.0))
        parts.append(box([x0, -9, CAMP_Z - 0.02], [x1, 15, 4.6]) - box([x0 + 0.5, -10, CAMP_Z - 1], [x1 - 0.5, 20, 0.0]))
        parts.append(M.hull(box([x0, 9.4, 4.55], [x1, 14.6, 4.6]) + box([x0 + 0.8, 10.2, 6.1], [x1 - 0.8, 13.6, 6.2])))
        parts.append(box([x0 - 0.0, -6.0, 4.5], [x1, 3.0, 5.1]))
    parts.append(box([-2.6, 12.2, CAMP_Z - 0.02], [2.6, 15.8, 4.2]) + rev_z([(0, 4.1), (1.0, 4.1), (1.0, 4.8), (0.7, 5.0), (0.85, 6.0), (0.7, 6.8), (0.9, 7.0), (0.4, 7.7), (0, 7.7)], 20).translate([0, 14, 0]))
    parts.append(chain([(0, -D - 0.6, ridge - 0.65, 0.55), (0, -D + 1, ridge - 0.65, 0.55)], 14))                 # the ridge pole's end
    parts.append(M.hull(M.sphere(0.5, 12).translate([0, -D - 0.6, ridge - 0.7]) + box([-0.3, -D - 0.1, ridge - 2.6], [0.3, -D + 0.4, ridge - 2.5])))
    seams = [along_y((sec.offset(0.16, JoinType.Miter) - sec.offset(-0.4, JoinType.Miter)) ^ above(wall + 0.6), y - 0.22, y + 0.22) for y in np.arange(-D + 0.25, D, 5.75)]
    parts += seams
    return union(parts)


@solid
def pup_tent():
    """A wedge tent, its flaps half open and its hem pegged down."""
    W, D, H = 9.0, 11.0, 17.5
    side = [(W, 0.0), (W - 0.3, 0.5)] + [(W * (1 - t) - 1.5 * math.sin(math.pi * t) * 0.55, 0.5 + (H - 0.5) * t) for t in np.linspace(0.08, 0.95, 10)] + [(0.3, H)]
    sec = poly(side + [(-x, z) for x, z in side[::-1]])
    m = along_y(sec, -D, D) - along_y(sec.offset(-1.0, JoinType.Miter), -D - 1, D - 1.0) ^ box([-30, -30, -1], [30, 30, 40])
    m = m + (along_y(sec, -D, -D + 0.9) - along_y(poly([(-3.8, -1), (0, 13.5), (3.8, -1)]), -D - 1, -D + 2))
    m = m + ext_z(CS.square((2 * W - 1.0, 2 * D - 1.0)).translate((-W + 0.5, -D + 0.5)), 0, 0.6)                   # groundsheet
    out = [m]
    for s in (-1, 1):
        out.append(chain([(s * 3.9, -D - 0.1, 0.7, 0.8), (s * 2.7, -D - 0.1, 4.4, 0.75), (s * 0.5, -D + 0.1, 12.6, 0.4)], 12))
        out += [M.hull(box([s * (W - 0.6) - 0.35, y - 0.4, 0], [s * (W - 0.6) + 0.35, y + 0.4, 0.6]) + box([s * (W + 0.9) - 0.3, y - 0.3, 0], [s * (W + 0.9) + 0.3, y + 0.3, 0.45])) + M.cylinder(1.3, 0.38, 0.3, 8).translate([s * (W + 1.0), y, 0]) for y in (-9.5, -3.2, 3.2, 9.5)]
        out += [along_y(sec.offset(0.16, JoinType.Miter) - sec.offset(-0.4, JoinType.Miter), y - 0.2, y + 0.2) for y in (-3.6, 3.6)]
    out.append(chain([(0, -D - 0.5, H - 0.5, 0.45), (0, D + 0.4, H - 0.5, 0.45)], 12) ^ box([-9, -D - 0.45, 0], [9, D + 0.45, 40]))
    out.append(rod((-1.6, -4.0, 1.4), (1.6, -4.0, 1.4), 1.1) + box([-1.6, -4.7, 0], [1.6, -3.3, 1.2]))            # a bedroll in the door
    return union(out) ^ box([-30, -30, 0], [30, 30, 60])


@solid
def fire_ring():
    """A ring of field stones with the logs well alight."""
    rng = np.random.default_rng(3)
    parts = [M.cylinder(0.6, 6.0, 6.0, 40)]
    for k in range(13):
        a = 360.0 * k / 13 + rng.uniform(-4, 4)
        s = rng.uniform(0.9, 1.15)
        pts = [np.array([1.35, 1.25, 1.0]) * s * v / np.linalg.norm(v) for v in rng.normal(size=(16, 3))]
        st = M.hull_points([tuple(p) for p in pts]).rotate([0, 0, float(rng.uniform(0, 360))])
        x, y = polar(5.0, a)
        b = st.bounding_box()
        parts.append(M.hull(st.translate([x, y, 0.72]) ^ box([-20, -20, 0], [20, 20, FIRE_Z])))
    for k in range(5):                                                           # logs leaning in
        a = 72 * k + 20
        parts.append(rod((*polar(3.3, a), 0.75), (*polar(0.8, a + 12), 3.4), 0.62, 0.5, 10))
    for k, (r, a, h, w) in enumerate(((0.0, 0, 8.6, 1.5), (1.3, 40, 6.0, 1.05), (1.4, 160, 6.8, 1.1), (1.35, 275, 5.4, 1.0), (2.2, 100, 4.2, 0.75), (2.2, 215, 4.4, 0.75), (2.2, 335, 4.0, 0.7))):
        x, y = polar(r, a)
        tw = 0.45 * w
        parts.append(M.hull(M.cylinder(0.1, w * 0.8, w, 10).translate([x, y, 0.5]) + M.sphere(w, 10).translate([x, y, FIRE_Z + 0.35 * h * 0.6])) )
        parts.append(M.hull(M.sphere(w, 10).translate([x, y, FIRE_Z + 0.21 * h]) + M.sphere(w * 0.5, 8).translate([x + tw, y - tw * 0.4, FIRE_Z + 0.55 * h])))
        parts.append(M.hull(M.sphere(w * 0.5, 8).translate([x + tw, y - tw * 0.4, FIRE_Z + 0.55 * h]) + M.sphere(0.12, 6).translate([x - tw * 0.4, y + tw * 0.3, FIRE_Z + h * 0.92])))
    return union(parts) ^ box([-20, -20, 0], [20, 20, 40])


@solid
def log_seat():
    """A split log to sit on, flat side up, on two saddled blocks."""
    c = circle((0, 0), 3.0, 40) ^ poly([(-9, -9), (9, -9), (9, 0.9), (-9, 0.9)])
    m = [along_x(c.translate((0, 3.9)), -11.0, 11.0)]
    for x in (-6.4, 6.4):
        m.append(M.hull(box([x - 1.6, -2.9, 0], [x + 1.6, 2.9, 0.4]) + box([x - 1.2, -2.6, 2.4], [x + 1.2, 2.6, 2.5])))
    m.append(along_x(poly([(-0.6, 0), (0.6, 0), (2.12, 1.78), (-2.12, 1.78)]), -11.0, 11.0))                      # the belly's bark, down to the ground
    body = union(m)
    cuts = [along_x(circle(polar(3.05, a, (0, 3.9)), 0.16, 6), -20, 20) for a in range(188, 353, 14)]
    ends = [ (cyl_x(s * 11.0 - 0.18, s * 11.0 + 0.18, 0, 4.2, r + 0.09, 32) - cyl_x(s * 11.0 - 0.3, s * 11.0 + 0.3, 0, 4.2, r - 0.09, 32)) for s in (-1, 1) for r in (0.7, 1.4, 2.1)]
    grain = [box([-20, y - 0.08, 4.65], [20, y + 0.08, 9]) for y in (-1.6, -0.5, 0.7, 1.8)]
    return body - union(cuts + ends + grain)


@solid
def picnic_table():
    """An eight-foot picnic table with a checked cloth, a basket and a pie on it."""
    L, zt, zs = 28.0, TABLE_Z, 5.2
    m = []
    for y in np.arange(-3.9, 4.0, 1.95):                                         # top boards, their ends held under 1.5 mm past the frames
        m.append(box([-L / 2, y - 0.86, zt - 0.7], [L / 2, y + 0.86, zt]))
    for y in (-8.2, -6.35, 6.35, 8.2):
        m.append(box([-L / 2, y - 0.82, zs - 0.7], [L / 2, y + 0.82, zs]))
    for x in (-L / 2 + 1.7, -L / 6 + 0.2, L / 6 - 0.2, L / 2 - 1.7):              # four frames, braced at 45 degrees both ways
        f = cs_union([bar((-8.3, -1.1), (-2.6, zt - 0.6), 1.7), bar((8.3, -1.1), (2.6, zt - 0.6), 1.7), CS.square((1.8, zt - 0.6)).translate((-0.9, 0)), CS.square((18.0, 1.2)).translate((-9.0, zs - 1.9)), CS.square((9.6, 1.0)).translate((-4.8, zt - 1.6)),
                      poly([(-9.0, zs - 1.9), (-7.6, zs - 1.9), (-6.2, 1.8), (-6.8, 1.6)]), poly([(9.0, zs - 1.9), (7.6, zs - 1.9), (6.2, 1.8), (6.8, 1.6)])])
        m.append(along_x(f ^ poly([(-9.1, 0), (9.1, 0), (9.1, zt), (-9.1, zt)]), x - 0.9, x + 0.9))
        for y in (-3.9, -1.95, 0.0, 1.95, 3.9):
            m.append(M.hull(box([x - 1.65, y - 0.6, zt - 0.72], [x + 1.65, y + 0.6, zt - 0.7]) + box([x - 0.6, y - 0.6, zt - 1.6], [x + 0.6, y + 0.6, zt - 1.55])))
        for y in (-8.2, -6.35, 6.35, 8.2):
            m.append(M.hull(box([x - 1.65, y - 0.6, zs - 0.72], [x + 1.65, y + 0.6, zs - 0.7]) + box([x - 0.6, y - 0.6, zs - 1.75], [x + 0.6, y + 0.6, zs - 1.7])))
    m.append(box([-L / 2 + 1.7, -0.5, zs - 1.9], [L / 2 - 1.7, 0.5, zs - 0.9]))
    m += [box([-L / 2 + 0.6, y - 0.85, 0], [L / 2 - 0.6, y + 0.85, 0.9]) for y in (-7.45, 0.0, 7.45)]             # skids under the feet
    m += [box([x - 0.55, -3.3, zt - 0.75], [x + 0.55, 3.3, zt]) for x in (-L / 2 + 1.7, L / 2 - 1.7)]             # battens under the top
    cloth = box([-8.6, -4.76, zt - 0.01], [8.6, 4.76, zt + 0.4])
    chk = union([box([-8.6 + 0.86 * (i + 0.5) - 0.24, -4.76 + 0.865 * (j + 0.5) - 0.24, zt + 0.2], [-8.6 + 0.86 * (i + 0.5) + 0.24, -4.76 + 0.865 * (j + 0.5) + 0.24, zt + 1]) for i in range(20) for j in range(11) if (i + j) % 2])
    m.append(cloth - chk)
    bk = M.hull(ext_z(rrect(-6.6, -2.4, -1.6, 1.4, 0.6), zt + 0.3, zt + 0.4) + ext_z(rrect(-7.0, -2.8, -1.2, 1.8, 0.7), zt + 2.6, zt + 2.7))
    hand = along_x(circle((-0.5, zt + 2.6), 2.2, 32) - circle((-0.5, zt + 2.6), 1.5, 32), -4.5, -3.7) ^ box([-9, -9, zt + 2.6], [9, 9, zt + 9])
    m += [bk - union([box([-9, -9, z], [9, 9, z + 0.18]) - box([-6.7, -2.5, z - 1], [-1.5, 1.5, z + 1]) for z in (zt + 0.9, zt + 1.5, zt + 2.1)]), hand]
    m.append(rev_z([(0, zt + 0.3), (1.6, zt + 0.3), (2.2, zt + 0.9), (2.2, zt + 1.05), (1.7, zt + 1.35), (0, zt + 1.6)], 32).translate([4.6, 1.4, 0]))
    m += [rev_z([(0, zt + 0.3), (0.55, zt + 0.3), (0.65, zt + 1.7), (0, zt + 1.7)], 14).translate([x, y, 0]) for x, y in ((1.2, -2.6), (3.0, -2.9), (7.0, -2.2))]
    m += [rev_z([(0, zt + 0.3), (1.0, zt + 0.3), (1.25, zt + 0.65), (0, zt + 0.6)], 20).translate([x, y, 0]) for x, y in ((5.0, -2.9), (0.6, 2.9))]
    return union(m)


@solid
def dock():
    """A length of plank dock on log piles, printed upside down so its deck comes off the plate flat."""
    L, W = 30.0, 14.0
    rng = np.random.default_rng(9)
    planks = []
    n = 13
    for k in range(n):
        x0 = -L / 2 + k * L / n
        e0, e1 = rng.uniform(0, 0.5, 2)
        planks.append(box([x0 + 0.08, -W / 2 - e0, 0], [x0 + L / n - 0.08, W / 2 + e1, 0.9]))
    m = planks + [box([-L / 2 + 0.3, y - 0.8, 0.5], [L / 2 - 0.3, y + 0.8, 2.6]) for y in (-5.6, 0.0, 5.6)]        # stringers
    for x in (-10.5, 10.5):
        m.append(box([x - 0.9, -7.4, 2.5], [x + 0.9, 7.4, 4.0]))                  # caps, their ends on 45 degree corbels
        m += [M.hull(box([x - 0.9, s * 6.4, 1.6], [x + 0.9, s * 5.2, 2.6]) + box([x - 0.9, s * 7.4, 2.5], [x + 0.9, s * 5.2, 2.6])) for s in (-1, 1)]
        for y in (-5.6, 5.6):
            pts = [(1.45, 3.9), (1.5, 6.0), (1.36, 9.0), (1.42, 12.6), (1.1, 13.0), (0, 13.0), (0, 3.9)]
            m.append(rev_z(pts, 14).rotate([0, 0, float(rng.uniform(0, 25))]).translate([x, y, 0]))
        m.append(box([x - 0.6, -5.6, 3.9], [x + 0.6, 5.6, 4.6]))
    nails = [M.cylinder(0.3, 0.2, 0.2, 6).translate([-L / 2 + (k + q) * L / n, y, -0.05]) for k in range(n) for q in (0.3, 0.7) for y in (-5.6, 0.0, 5.6)]
    return union(m) - union(nails)


@solid
def trail_sign():
    """A routed board sign on two log posts: LAKE, CAMP, TRAIL, with arrows. It prints on its back."""
    m = [ext_z(rrect(x - 0.95, 0.0, x + 0.95, 26.0, 0.3), 0, SIGN_Z) for x in (-8.0, 8.0)]
    letters = []
    for k, (t, d) in enumerate((("LAKE", 1), ("CAMP", -1), ("TRAIL", 1))):
        y = 20.4 - 5.4 * k
        b = poly([(-10.6, y - 2.1), (10.0, y - 2.1), (12.6, y), (10.0, y + 2.1), (-10.6, y + 2.1)])
        b = b if d > 0 else b.mirror((1, 0))
        m.append(ext_z(b, 0, SIGN_Z))
        letters += [text_cs(t, 2.3, "roman", 0.1, 0.25).translate((-1.4 * d, y - 1.15)), poly([(7.2 * d, y - 0.9), (9.6 * d, y), (7.2 * d, y + 0.9)]), b - b.offset(-0.4, JoinType.Miter)]
    m.append(ext_z(cs_union(letters), SIGN_Z - 0.01, SIGN_Z + 0.4))
    m.append(ext_z(CS.square((15.0, 1.6)).translate((-7.5, 2.4)), 0, SIGN_Z))
    return union(m)


def _bear():
    """A black bear on all fours, head up."""
    p = [chain([(-5.4, 0, 6.4, 2.5), (-2.6, 0, 6.9, 2.85), (0.8, 0, 7.2, 2.7), (3.0, 0, 7.0, 2.4)], 32), M.sphere(1.7, 24).scale([1.5, 1.0, 0.8]).translate([2.0, 0, 8.7])]
    p.append(chain([(2.8, 0, 7.2, 2.35), (4.4, 0, 8.0, 2.05), (5.6, 0, 8.7, 1.75)], 28))                          # neck and skull
    p.append(chain([(6.4, 0, 8.4, 1.15), (7.5, 0, 8.15, 0.86)], 22))                                               # a short blunt muzzle
    p.append(M.sphere(0.42, 12).scale([0.8, 1.15, 0.85]).translate([8.25, 0, 8.45]))
    p += [M.sphere(0.78, 16).scale([0.55, 1, 1]).translate([5.2, s * 1.35, 10.1]) for s in (-1, 1)]
    p += [M.sphere(0.2, 8).translate([6.85, s * 0.78, 9.0]) for s in (-1, 1)]
    p.append(M.hull(box([3.2, -1.1, 4.6], [3.6, 1.1, 4.7]) + box([5.6, -0.7, 7.3], [7.7, 0.7, 7.5])))              # throat
    legs = (((3.0, 1.25, 6.2, 1.6), (3.5, 1.45, 3.4, 1.2), (3.6, 1.45, 0.75, 1.1), (4.5, 1.45, 0.6, 0.9)), ((2.4, -1.25, 6.2, 1.6), (1.7, -1.45, 3.4, 1.2), (1.2, -1.45, 0.75, 1.1), (2.1, -1.45, 0.6, 0.9)),
            ((-5.0, 1.2, 6.0, 2.0), (-5.0, 1.45, 3.4, 1.35), (-5.9, 1.45, 0.75, 1.1), (-5.0, 1.45, 0.6, 0.9)), ((-4.6, -1.2, 6.0, 2.0), (-3.7, -1.45, 3.4, 1.35), (-3.6, -1.45, 0.75, 1.1), (-2.7, -1.45, 0.6, 0.9)))
    p += [chain(list(q), 20) for q in legs]
    p.append(M.hull(M.sphere(0.6, 12).translate([-7.7, 0, 6.8]) + M.sphere(0.8, 12).translate([-6.9, 0, 7.2])))
    return union(p)


def _cub():
    """Her cub, up on its hind legs for a better look."""
    p = [chain([(0, 0, 1.6, 1.55), (0.1, 0, 3.4, 1.5), (0.2, 0, 5.2, 1.2), (0.25, 0, 6.2, 0.95)], 26), M.sphere(1.15, 24).translate([0.35, 0, 7.4]), chain([(0.8, 0, 7.35, 0.75), (1.75, 0, 7.35, 0.45)], 16)]
    p += [M.sphere(0.45, 12).scale([0.6, 1, 1]).translate([0.1, s * 0.85, 8.35]) for s in (-1, 1)]
    p += [M.hull(box([0.5, -0.4, 6.1], [0.7, 0.4, 6.2]) + box([0.8, -0.35, 7.0], [2.0, 0.35, 7.1]))]
    p += [chain([(0.1, s * 0.95, 1.7, 0.95), (0.6, s * 1.05, 0.5, 0.6), (1.4, s * 1.05, 0.45, 0.5)], 14) for s in (-1, 1)]
    p += [chain([(0.3, s * 0.9, 5.4, 0.62), (0.95, s * 1.05, 4.3, 0.5), (1.45, s * 0.7, 3.5, 0.42)], 12) for s in (-1, 1)]
    p += [M.hull(M.sphere(0.42, 10).translate([1.4, s * 0.72, 3.5]) + M.sphere(0.3, 8).translate([1.1, s * 0.6, 2.3])) for s in (-1, 1)]
    return union(p)


@solid
def bears():
    """A black bear and her cub, on a scrap of ground so their feet hold."""
    g = _boat(27.0, 13.5, 0)
    return union([ext_z(g.translate((1.0, 1.3)), 0, BEAR_Z), _bear().translate([0, -0.9, 0.3]), _cub().rotate([0, 0, -20]).translate([1.6, 5.0, 0.35])]) ^ box([-40, -40, 0], [40, 40, 40])


@solid
def chop_block():
    """A chopping block with the axe left in it, and the split wood lying round."""
    rng = np.random.default_rng(6)
    m = [M.cylinder(0.5, 8.5, 8.5, 9).scale([1.15, 0.82, 1]), rev_z([(0, 0), (3.1, 0), (2.75, 1.2), (2.65, 4.6), (2.5, 4.8), (0, 4.8)], 26)]
    m.append(M.hull(box([-0.5, -0.2, 4.4], [1.6, 0.2, 4.5]) + box([-0.9, -0.5, 6.3], [1.9, 0.5, 6.7])))            # axe head, its helve at 45 degrees
    m.append(rod((0.6, 0, 6.2), (-4.4, 0, 11.4), 0.55, 0.62, 10))
    wedge = poly([(-1.15, 0), (1.15, 0), (0.85, 1.25), (0, 1.9), (-0.85, 1.25)])
    for x, y, a in ((5.6, 1.6, 20), (6.0, -2.6, -35), (-5.8, 2.6, 60), (-4.6, -3.9, 5), (3.6, 4.2, -20), (1.8, -4.4, 12)):
        m.append(along_x(wedge, -2.6, 2.6).rotate([0, 0, a]).translate([x, y, 0.4]))
    m.append(along_x(wedge, -2.5, 2.5).rotate([0, 0, 75]).translate([-5.6, 2.4, 1.7]))
    return union(m)


def scene_camp():
    s = {}
    F._put(s, "lake", ext_z(poly([(-92, -80), (92, -80), (92, -26), (60, -22), (25, -27), (-10, -21), (-50, -26), (-92, -22)]), -0.8, 0.15))
    F._put(s, "sand", ext_z(poly([(-92, -27), (-50, -31), (-10, -26), (25, -32), (60, -27), (92, -31), (92, -13), (55, -11), (15, -15), (-25, -9), (-60, -13), (-92, -10)]), -0.8, 0.25))
    show_at(s, canoe(), "Red", (GUNWALE_Z, "Caramel"), -40, -46, 0.1, 14)
    show_at(s, canoe(), "Mistletoe Green", (GUNWALE_Z, "Caramel"), 56, -48, 0.1, -9)
    show_at(s, canoe_over(), "Mistletoe Green", None, -52, -18, 0.25, -6)
    d = dock().rotate([180, 0, 0])
    for k in range(2):
        F._put(s, "Cocoa Brown", d.rotate([0, 0, 90]).translate([8, -30 - 30.3 * k, 8.0]))
    t = wall_tent()
    show_at(s, t, "Cocoa Brown", (CAMP_Z, "Bone White"), -44, 34, 0, 12)
    show_at(s, t, "Cocoa Brown", (CAMP_Z, "Bone White"), 6, 38, 0, -4)
    show_at(s, pup_tent(), "Bone White", None, 47, 36, 0, -24)
    show_at(s, pup_tent(), "Bone White", None, 78, 38, 0, -44)
    show_at(s, fire_ring(), "Gray", (FIRE_Z, "Mandarin Orange"), -14, 2, 0)
    for a in (150, 270, 30):
        x, y = polar(14.5, a, (-14, 2))
        show_at(s, log_seat(), "Cocoa Brown", None, x, y, 0, a + 90)
    show_at(s, picnic_table(), "Caramel", (TABLE_Z, "Red"), 42, 2, 0, 16)
    show_at(s, picnic_table(), "Caramel", (TABLE_Z, "Red"), 74, 12, 0, -30)
    show_at(s, trail_sign(), "Cocoa Brown", (SIGN_Z, "Sunflower Yellow"), -76, 2, -2.0, 24, stand=True)
    show_at(s, bears(), "Cocoa Brown", (BEAR_Z, "Black"), 72, -14, 0.1, 205)
    show_at(s, chop_block(), "Caramel", None, 20, 6, 0, 20)
    return s


STANDINS = {"lake": ["#2F6E86", 0.12, 0.0], "sand": ["#C9B48C", 0.95, 0.0], "soil": ["#6B4F35", 0.95, 0.0], "path": ["#B9A27A", 0.95, 0.0]}
SCENES = {"camp": scene_camp}
