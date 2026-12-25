"""Flatcar loads: the attractions batch, continued (LOADS_ATTRACTIONS.md): the town's Christmas decorations. Made for
the 0.2 mm nozzle at 0.10 mm layers, to the rules in hoarch.flatloads3. Original designs, no show's or maker's marks."""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, ft, poly, union
from . import flatloads as F
from .flatloads2 import _place, along_x, along_y, solid
from .flatloads3b import boss_y, cyl_y
from .flatloads4 import rev_z
from .flatloads5b import _plank_skid, cut_ring, polar
from .flatloads7 import smooth
from .flatloads8 import chain, stroke, volute
from .locoengine import cyl_x, ext_z, rrect, tear
from .storybook import peel_foot

S2 = math.sqrt(2.0)

# ================================================================== 2. giant nutcrackers
NC_Z = 10.4                  # black boots and plinth below, the coat's colour above
NC_TOP = 26.4                # the collar's top, where the head sits
NC_HAT = 9.2                 # head: ivory below, the hat's colour above
NC_PEG, NC_PEGH = 1.35, 1.8


def _oval(a, b, x=0.0, y=0.0, seg=72):
    return circle((0, 0), 1.0, seg).scale((a, b)).translate((x, y))


def _nc_body(royal):
    """A nutcracker 7 ft 6 in from plinth to collar (14 ft with his hat), facing -y: the boots with their turned tops, the lever down his
    back, the skirted coat with its belt, braid and buttons, the epaulettes, the arms at his sides. The soldier holds a
    sabre, the king a sceptre, each standing on the plinth."""
    m = [M.hull(union([ext_z(rrect(-7.6, -6.4, 7.6, 6.4, 1.2), 0.0, 1.4), ext_z(rrect(-7.1, -5.9, 7.1, 5.9, 1.0), 1.4, 1.9)]))]
    m += [M.hull(union([ext_z(rrect(-6.6, -5.4, 6.6, 5.4, 0.9), 1.88, 2.4), ext_z(rrect(-6.2, -5.0, 6.2, 5.0, 0.8), 2.4, 2.8)]))]
    z0 = 2.78
    for s in (-1, 1):                                                            # boots
        m.append(M.hull(union([ext_z(_oval(1.85, 2.0, s * 2.55, 0.5), z0, z0 + 0.7), ext_z(_oval(1.6, 1.5, s * 2.85, -2.7), z0, z0 + 0.7)])))                                          # sole
        m.append(chain([(s * 2.85, -2.7, z0 + 1.0, 1.35), (s * 2.65, -0.7, z0 + 1.7, 1.55), (s * 2.55, 0.5, z0 + 2.4, 1.72)], 28) ^ box([-20, -20, z0], [20, 20, 40]))
        m.append(rev_z([(0, z0), (1.8, z0), (1.65, z0 + 2.6), (1.85, z0 + 5.4), (2.15, z0 + 6.2), (2.15, NC_Z), (0, NC_Z)], 48).translate([s * 2.55, 0.5, 0]))
        m += [M.sphere(0.3, 12).translate([s * 2.55, 0.5 - 2.12, NC_Z - 0.75])]
        m.append(rev_z([(0, NC_Z - 0.02), (1.75, NC_Z - 0.02), (1.95, NC_Z + 4.5), (0, NC_Z + 4.5)], 40).translate([s * 2.45, 0.5, 0]))                                              # trousers
        m.append(box([s * 4.2 - 0.18, 0.1, NC_Z], [s * 4.2 + 0.18, 0.9, NC_Z + 3.0]))
    m.append(ext_z(rrect(-1.7, 1.2, 1.7, 4.1, 0.4), z0 - 0.02, 21.0))                                                                      # the lever's guard down his back
    m.append(M.hull(union([ext_z(rrect(-1.1, 3.9, 1.1, 5.0, 0.3), z0 - 0.02, z0 + 0.3), ext_z(rrect(-1.1, 3.9, 1.1, 4.9, 0.3), 19.0, 19.4)])))
    m.append(ext_z(rrect(-1.6, 3.9, 1.6, 5.0, 0.4), z0 - 0.02, z0 + 1.6))
    a = 0.88                                                                     # his depth to his width
    coat = [(0, 12.3), (3.3, 12.3), (4.3, 13.4), (5.35, 14.4), (5.3, 15.2), (4.75, 17.6), (4.55, 18.6), (4.9, 20.4), (5.35, 22.6), (5.35, 24.0), (4.6, 25.3), (3.3, 25.9), (0, 25.9)]
    body = rev_z(coat, 96).scale([1, a, 1])
    m.append(body)
    grow = lambda e: rev_z([(r + (e if r else 0), z) for r, z in coat], 96).scale([1, a, 1])
    m.append(grow(0.32) ^ box([-9, -9, 14.35], [9, 9, 15.25]))                   # hem, belt
    m.append(rev_z([(0, 17.35), (4.95, 17.35), (5.0, 17.7), (4.95, 19.0), (4.7, 19.25), (0, 19.25)], 96).scale([1, a, 1]))
    m.append(along_y(rrect(-1.15, 17.35, 1.15, 19.25, 0.25) - rrect(-0.62, 17.85, 0.62, 18.75, 0.1), -5.05, -3.6))
    front = lambda e, cs: grow(e) ^ along_y(cs, -9, 0)
    m.append(front(0.22, CS.square((0.3, 3.4)).translate((-0.15, 14.2))))
    if royal:                                                                    # the king: ermine edge, chain of office
        edge = cs_union([stroke([(s * 0.75, 14.4), (s * 0.75, 17.2)], 0.62) for s in (-1, 1)] + [stroke([(s * 0.75, 19.3), (s * 0.95, 21.6), (s * 2.2, 25.0)], 0.75) for s in (-1, 1)])
        m.append(front(0.34, edge))
        for k in range(9):
            t = (k - 4) / 4.0
            x, z = 3.5 * t, 21.0 + 2.7 * t * t
            y = -math.sqrt(max(1 - (x / 5.2) ** 2, 0)) * 5.05 * a
            m.append(M.sphere(0.46, 14).translate([x, y + 0.2, z]))
        m.append(M.hull(union([boss_y(0, -3.8, 20.3, 0.85, -1.05, 6), boss_y(0, -3.8, 20.3, 0.5, -1.35, 6)])))
    else:                                                                        # the soldier: braid across, two rows of buttons
        for z in (20.2, 21.6, 23.0, 24.2):
            w = 2.0 + 0.32 * (z - 20.2)
            m.append(front(0.24, stroke([(-w, z + 0.25), (0, z - 0.25), (w, z + 0.25)], 0.42)))
            for x in (-w, w):
                y = -math.sqrt(1 - (x / 5.25) ** 2) * 5.0 * a
                m.append(M.sphere(0.46, 14).translate([x, y + 0.14, z + 0.25]))
    m.append(rev_z([(0, 25.6), (3.5, 25.6), (3.5, NC_TOP), (0, NC_TOP)], 64).scale([1, 0.95, 1]))        # collar
    m.append(rev_z([(0, NC_TOP - 0.02), (NC_PEG, NC_TOP - 0.02), (NC_PEG - 0.2, NC_TOP + NC_PEGH), (0, NC_TOP + NC_PEGH)], 40))
    for s in (-1, 1):                                                            # arms, fused down his sides; epaulettes
        m.append(chain([(s * 5.2, 0.2, 23.3, 1.75), (s * 6.15, 0.0, 20.6, 1.55), (s * 6.2, -0.6, 17.6, 1.4)], 30))
        m.append(M.batch_hull([M.cylinder(0.9, 1.45, 1.62, 32).translate([s * 6.2, -0.7, 16.0]), M.sphere(0.6, 16).translate([s * 5.0, -0.2, 14.6])]))                               # cuff
        m.append(M.batch_hull([M.sphere(1.12, 26).translate([s * 6.2, -0.9, 15.4]), M.sphere(0.5, 16).translate([s * 4.4, -0.4, 14.1])]))                                            # mitten
        m.append(M.hull(union([ext_z(_oval(2.1, 2.3, s * 5.3, 0.1), 24.2, 24.9), ext_z(_oval(1.4, 1.6, s * 5.0, 0.1), 25.2, 25.5), ext_z(_oval(1.2, 1.4, s * 5.1, 0.1), 23.1, 23.2)])))
        for k in range(11):
            t = -100 + 20 * k if s > 0 else 80 + 20 * k
            x, y = s * 5.3 + 1.95 * math.cos(math.radians(t)), 0.1 + 2.12 * math.sin(math.radians(t))
            if abs(x) > 4.7:
                m.append(chain([(x, y, 24.2, 0.3), (x - s * 0.55, y * 0.86, 22.8, 0.24)], 8))
    if royal:                                                                    # sceptre
        x, y = -6.9, -2.35
        m.append(rev_z([(0, 1.88), (1.0, 1.88), (1.0, z0 + 0.3), (0.62, z0 + 0.9), (0.58, 12.6), (0.6, 19.0), (1.0, 19.6), (0.7, 20.1), (1.35, 21.0), (1.55, 21.7), (1.3, 22.5), (0.55, 23.0), (0.3, 23.8), (0, 23.8)], 30).translate([x, y, 0]))
        m += [M.batch_hull([M.sphere(0.95, 20).translate([-6.5, -1.4, zz]), M.sphere(0.85, 20).translate([x, y, zz])]) for zz in (15.5,)]
    else:                                                                        # sabre, point down on the plinth
        x, y = -6.9, -2.3
        m.append(M.batch_hull([M.cylinder(0.3, 0.75, 0.75, 20).translate([x, y, 1.88]), M.cylinder(0.3, 0.62, 0.62, 20).translate([x, y, 14.0])]))
        m.append(ext_z(rrect(x - 0.4, y - 1.0, x + 0.4, y + 1.0, 0.3), 1.88, 13.6))
        m.append(M.hull(union([ext_z(_oval(0.5, 0.6, x, y), 12.9, 13.0), ext_z(_oval(1.0, 1.5, x, y), 13.9, 14.4)])))
        m += [M.batch_hull([M.sphere(0.95, 20).translate([-6.5, -1.4, 15.5]), M.sphere(0.85, 20).translate([x, y, 15.5])]), M.batch_hull([M.sphere(0.5, 16).translate([x, y, 16.2]), M.sphere(0.72, 18).translate([x, y - 0.1, 17.5])])]
        m.append(chain([(x, y - 1.05, 14.2, 0.3), (x, y - 1.35, 15.8, 0.3), (x, y - 0.5, 17.4, 0.3)], 10))
    return union([q for q in m if not q.is_empty()])


@solid
def soldier_body():
    """The nutcracker soldier from his plinth to his collar."""
    return _nc_body(False)


@solid
def king_body():
    """The nutcracker king from his plinth to his collar."""
    return _nc_body(True)


def _nc_face():
    """A nutcracker's head to the hat line, facing -y: the big jaw with its two rows of teeth, moustache, nose, eyes,
    cheeks, hair rolled at the sides and the beard down over the collar."""
    a = 0.94
    m = [rev_z([(0, 0), (4.15, 0), (4.3, 0.15), (4.3, 1.6), (4.15, 2.2), (4.15, 8.2), (4.0, NC_HAT), (0, NC_HAT)], 96).scale([1, a, 1])]
    f = lambda y: -4.15 * a - y                                                  # the face's front, y proud
    # beard: locks from the jaw down to the collar line and out in front
    for k in range(-3, 4):
        x = 0.85 * k
        d = 1.0 - 0.06 * k * k
        yb = -math.sqrt(1 - (x / 4.3) ** 2) * 3.9
        m.append(chain([(x * 1.02, yb + 0.05, 0.3, 0.52), (x * 1.02, yb - 0.1, 1.0, 0.54), (x, yb - 0.1 * d, 2.1, 0.5)], 12))
    jaw = M.hull(union([box([-1.95, f(-1.6), 1.5], [1.95, f(-1.0), 1.6]), box([-2.2, f(0.45), 2.7], [2.2, f(-1.0), 3.5])]))
    m.append(jaw)
    teeth = box([-2.0, f(0.12), 3.4], [2.0, f(-1.0), 5.3])
    m.append(teeth)
    cuts = [box([-2.0 + 0.5 * k - 0.07, f(0.9), 3.55], [-2.0 + 0.5 * k + 0.07, f(-0.12), 5.05]) for k in range(1, 8)] + [box([-1.95, f(0.9), 4.2], [1.95, f(-0.12), 4.38])]
    m.append(M.hull(union([box([-2.2, f(0.1), 5.15], [2.2, f(-1.0), 5.2]), box([-2.2, f(0.42), 5.5], [2.2, f(-1.0), 5.75])])))              # upper lip
    for s in (-1, 1):
        m.append(chain([(s * 0.35, f(0.35), 5.75, 0.5), (s * 1.5, f(0.2), 5.6, 0.52), (s * 2.5, f(-0.35), 5.85, 0.42), (s * 3.05, f(-0.75), 6.5, 0.3)], 14))                                  # moustache
        m.append(M.sphere(0.72, 24).scale([1, 0.7, 1]).translate([s * 2.35, f(-0.75), 6.75]))                                                 # cheeks
        m.append(M.sphere(0.58, 24).scale([1, 0.6, 1.1]).translate([s * 1.3, f(-0.28), 7.75]))                                                # eyes
        m.append(M.sphere(0.24, 14).translate([s * 1.3, f(0.1), 7.7]))
        m.append(chain([(s * 0.7, f(-0.05), 8.6, 0.22), (s * 1.4, f(-0.15), 8.95, 0.25), (s * 2.1, f(-0.5), 8.75, 0.2)], 10))                                                          # brows
        for j in range(4):                                                       # hair, rolled in rows round the ears
            zz = 2.1 + 1.55 * j
            for t in (8, 38, 68):
                q = math.radians(t)
                x, y = s * 4.05 * math.cos(q), 4.05 * a * math.sin(q)
                m.append(M.batch_hull([M.sphere(0.78, 16).translate([x, y, zz]), M.sphere(0.45, 12).translate([x * 0.86, y * 0.86, zz - 1.0]), M.sphere(0.62, 14).translate([x * 0.98, y * 0.98, zz + 0.5])]))
    m.append(M.hull(union([boss_y(0, f(-0.3), 6.55, 0.35, -0.3, 16), M.sphere(0.55, 20).translate([0, f(0.55), 6.7]), M.sphere(0.32, 14).translate([0, f(-0.1), 7.9]), M.sphere(0.2, 10).translate([0, f(-0.1), 5.9])])))           # nose
    sock = rev_z([(0, -1), (NC_PEG + 0.14, -1), (NC_PEG + 0.14, 0.02), (NC_PEG - 0.06, NC_PEGH + 0.25), (0, NC_PEGH + 0.25 + NC_PEG)], 40)
    return (union(m) - union(cuts) - sock) ^ box([-20, -20, 0], [20, 20, 40])


@solid
def soldier_head():
    """The soldier's head in a tall black shako: peak, chin scales, badge, braid loops and the plume."""
    z = NC_HAT
    m = [_nc_face(), rev_z([(0, z - 0.02), (4.35, z - 0.02), (4.4, z + 0.9), (4.15, z + 1.1), (4.3, z + 5.4), (4.75, z + 7.6), (4.8, z + 8.5), (4.4, z + 8.9), (0, z + 8.9)], 96).scale([1, 0.95, 1])]
    m.append(M.hull(union([box([-3.0, -3.6, z - 0.02], [3.0, -3.0, z + 0.05]), ext_z(_oval(3.5, 5.3) ^ poly([(-9, -9), (9, -9), (9, -3), (-9, -3)]), z + 0.75, z + 1.1)])))                                                            # peak
    y0 = -4.1
    m.append(boss_y(0, y0, z + 3.6, 1.35, -0.45, 40))
    m += [M.hull(union([boss_y(*polar(q, 90 + 45 * k, (0, 0))[:1], y0, z + 3.6 + polar(q, 90 + 45 * k)[1], 0.3, -0.75, 8) for q in (0.2, 1.0)])) for k in range(8)]
    for s in (-1, 1):                                                            # braid loops
        pts = [(s * t, 6.6 - 1.7 * math.sin(math.pi * (t - 12) / 78)) for t in np.linspace(12, 90, 12)]
        m.append(chain([((4.3 + 0.07 * (h - 5)) * math.sin(math.radians(q)), -0.95 * (4.3 + 0.07 * (h - 5)) * math.cos(math.radians(q)), z + h, 0.34) for q, h in pts], 10))
    m.append(M.batch_hull([M.sphere(0.5, 16).translate([0, -3.95, z + 5.4]), M.sphere(0.75, 20).translate([0, -4.45, z + 7.4]), M.sphere(0.8, 20).translate([0, -4.35, z + 8.6])]))                                                          # plume and its socket
    P = [(0, -4.3, 8.6, 0.8), (0, -4.2, 10.0, 1.25), (0, -4.0, 11.6, 1.35), (0, -3.7, 13.0, 0.95), (0, -3.4, 13.8, 0.4)]
    m.append(chain([(x, y, z + h, r) for x, y, h, r in P], 24))
    m += [chain([(0.9 * math.cos(q) * w, -4.25 + 0.9 * math.sin(q) * w + 0.03 * j, z + 9.4 + 0.75 * j, 0.42), (0.9 * math.cos(q) * w * 1.35, -4.2 + 0.9 * math.sin(q) * w * 1.35, z + 10.3 + 0.75 * j, 0.24)], 8)
          for j, w in enumerate((1.0, 1.1, 1.1, 0.9)) for q in np.linspace(0, 2 * math.pi, 9)[:-1] + 0.35 * j]
    return union(m)


@solid
def king_head():
    """The king's head in his crown: the jewelled band, eight arched points with their pearls, the cap and the orb."""
    z = NC_HAT
    m = [_nc_face(), rev_z([(0, z - 0.02), (4.4, z - 0.02), (4.65, z + 0.3), (4.65, z + 1.7), (4.4, z + 2.0), (0, z + 2.0)], 96).scale([1, 0.95, 1])]
    m.append(rev_z(smooth([(3.6, z + 1.9), (4.1, z + 3.4), (3.9, z + 5.2), (2.6, z + 6.9), (0.0, z + 7.6)], 6) + [(0, z + 1.9)], 72).scale([1, 0.95, 1]))                                                                                  # the cap, puffed inside
    for k in range(8):
        t = 45 * k + 22.5
        c, s = math.cos(math.radians(t)), 0.95 * math.sin(math.radians(t))
        P = [(4.35, 1.6, 0.55), (4.75, 3.2, 0.5), (4.7, 5.0, 0.46), (3.7, 6.8, 0.44), (1.9, 7.9, 0.44), (0.5, 8.2, 0.5)]                   # arches over the cap
        m.append(chain([(r * c, r * s, z + h, q) for r, h, q in P], 12))
        m += [M.sphere(0.52, 14).translate([r * c, r * s, z + h]) for r, h in ((5.0, 4.0), (4.55, 6.0), (3.0, 7.5))]
        t2 = 45 * k
        c2, s2 = math.cos(math.radians(t2)), 0.95 * math.sin(math.radians(t2))
        m.append(chain([(4.4 * c2, 4.4 * s2, z + 1.6, 0.7), (4.6 * c2, 4.6 * s2, z + 2.9, 0.42), (4.75 * c2, 4.75 * s2, z + 3.7, 0.62)], 12))                                                                                               # points between
        m.append(M.cylinder(0.6, 0.62, 0.4, 6).rotate([0, 90, 0]).translate([4.5, 0, z + 1.0]).rotate([0, 0, t2]).scale([1, 0.95, 1]))                                                                                                    # jewels
        m.append(M.cylinder(0.5, 0.4, 0.28, 12).rotate([0, 90, 0]).translate([4.5, 0, z + 1.0]).rotate([0, 0, t]).scale([1, 0.95, 1]))
    m.append(rev_z([(0, z + 7.6), (0.9, z + 7.9), (0.8, z + 8.6), (1.25, z + 9.3), (1.4, z + 10.0), (1.1, z + 10.8), (0.45, z + 11.2), (0.42, z + 12.2), (0, z + 12.2)], 36))
    m.append(M.hull(union([box([-0.35, -0.35, z + 11.2], [0.35, 0.35, z + 11.3]), box([-0.85, -0.35, z + 11.8], [0.85, 0.35, z + 12.3])])))
    m.append(box([-0.35, -0.35, z + 12.0], [0.35, 0.35, z + 13.1]))
    return union(m)


def _footed(m):
    """A head as it prints: on a paper-thin foot that is part of it, scored round the beard to snap off (the owner's slicer
    brims never attach); the socket left open."""
    return peel_foot(m, reach=3.4, t=0.2, join=0.1, score=0.5) - M.cylinder(2.0, NC_PEG + 0.14, NC_PEG + 0.14, 40).translate([0, 0, -1.0])


@solid
def soldier_head_print():
    """The soldier's head on its peel-off foot."""
    return _footed(soldier_head())


@solid
def king_head_print():
    """The king's head on its peel-off foot."""
    return _footed(king_head())


def _worn(body, head, lo, coat, face, hat):
    """A nutcracker with his head on, as [(colour, solid)] standing on z = 0."""
    b_hi, b_lo = body.split_by_plane((0.0, 0.0, 1.0), NC_Z + 1e-3)
    h_hi, h_lo = head.split_by_plane((0.0, 0.0, 1.0), NC_HAT + 1e-3)
    up = [0, 0, NC_TOP + 0.02]
    return [(lo, b_lo), (coat, b_hi), (face, h_lo.translate(up)), (hat, h_hi.translate(up))]


# ---------------------------------------------------------------- the sleigh
SL_Z = 4.0                   # gold runners below, the red body above


@solid
def sleigh():
    """The town square's sleigh, 8 ft 6 in long, nose to +x: gold runners on arched struts, the red body with its scrolled
    dash and high rolled back, tufted seat, the toy sack tied at the neck, and presents in the footwell."""
    W = 6.0
    low = box([-10.6, -5.2, 0.0], [8.8, 5.2, SL_Z + 0.4]) - along_x(poly([(-3.1, -1), (3.1, -1), (3.1, 0.7), (0.25, 3.55), (-0.25, 3.55), (-3.1, 0.7)]), -30, 30)
    arches = []
    for a, b in ((-9.2, -5.7), (-3.7, -0.2), (1.8, 5.3)):
        c, q = (a + b) / 2, (b - a) / 2
        arches.append(along_y(poly([(a, 1.35), (b, 1.35), (b, 1.6), (c + 0.15, 1.45 + q), (c - 0.15, 1.45 + q), (a, 1.6)]), -20, 20))
    parts = [low - union(arches)]
    run = [(-13.6, 0.65), (9.8, 0.65), (11.4, 1.9), (13.0, 3.7), (13.9, 5.8), (13.7, 8.0), (12.6, 9.6)]
    for s in (-1, 1):                                                            # runners, curling up into the dash
        y0, y1 = sorted((s * 3.1, s * 5.2))
        parts.append(along_y(stroke(run, 1.3, 1.1) ^ poly([(-99, 0), (99, 0), (99, 99), (-99, 99)]), y0, y1) + box([-13.6, y0, 0], [9.8, y1, 1.0]))
        parts.append(M.hull(union([box([-13.6, y0, 0], [-13.0, y1, 1.3]), box([-10.6, y0, 0], [-10.2, y1, 3.4])])))
    parts.append(box([-13.0, -3.2, 0.0], [9.6, 3.2, 0.8]))                       # a floor between the runners, so the whole foot grips the plate
    side = smooth([(-9.6, 4.0), (-12.2, 7.0), (-13.8, 10.6), (-14.2, 13.8), (-13.2, 15.6), (-11.9, 14.6), (-10.6, 12.6), (-7.6, 10.7), (-3.0, 9.8), (1.6, 9.7), (5.4, 10.4), (8.2, 11.9), (10.4, 13.8), (12.2, 14.6), (13.4, 13.2), (12.9, 11.0), (11.2, 8.8), (8.8, 6.4), (6.4, 4.0)], 5)
    out = poly(side)
    lowbox = lambda e: poly([(-99, 4.0 - 0.01), (99, 4.0 - 0.01), (99, 99), (-99, 99)])
    body = along_y(out ^ lowbox(0), -W + 0.9, W - 0.9)
    skin = along_y(out ^ lowbox(0), -W, W) ^ along_x(poly([(-5.1, 3.9), (5.1, 3.9), (W, 4.9), (W, 40), (-W, 40), (-W, 4.9)]), -40, 40)
    tub = poly([(-7.6, 6.2), (9.0, 6.2), (11.6, 9.6), (12.0, 13.2), (11.0, 20), (-11.4, 20), (-12.4, 14.4), (-12.0, 11.4), (-9.6, 7.6)])
    parts.append((skin + body) - along_y(tub, -W + 1.0, W - 1.0))
    seat = poly([(-13.0, 6.1), (-3.6, 6.1), (-3.2, 8.6), (-3.8, 9.3), (-8.6, 9.3), (-10.4, 11.0), (-11.8, 14.2), (-13.2, 14.4)])
    parts.append(along_y(seat, -W + 0.9, W - 0.9) ^ along_y(out, -W, W))
    parts += [M.sphere(0.95, 22).scale([1.05, 1.0, 0.42]).translate([x, y, 9.3]) for x in (-4.6, -6.6) for y in (-3.6, -1.8, 0.0, 1.8, 3.6)]                                         # tufting
    for s in (-1, 1):                                                            # mouldings and scrolls on the sides
        rel = [out - out.offset(-0.55, JoinType.Round)]
        rel += [volute(-12.0, 13.0, 1.5, a0=200, sgn=-1, w=0.55), volute(11.2, 12.4, 1.45, a0=-20, sgn=1, w=0.55)]
        rel += [stroke([(-9.8, 9.4), (-7.4, 7.6), (-4.0, 6.9), (-0.4, 7.6)], 0.5, 0.35), stroke([(8.6, 9.2), (6.4, 7.4), (3.2, 6.8), (0.4, 7.6)], 0.5, 0.35)]
        rel += [volute(-2.6, 8.0, 0.8, a0=-60, sgn=1, w=0.4), volute(2.8, 8.0, 0.8, a0=240, sgn=-1, w=0.4), circle((0.0, 7.0), 0.5, 16)]
        rel += [CS.hull(cs_union([circle((x, z), 0.42, 12), circle((x + dx, z + 0.9), 0.2, 10)])) for x, z, dx in ((-6.2, 7.6, -0.6), (-8.4, 8.9, -0.6), (5.2, 7.5, 0.6), (7.6, 8.8, 0.6))]
        r = cs_union(rel) ^ out ^ poly([(-99, 5.0), (99, 5.0), (99, 99), (-99, 99)])
        parts.append(along_y(r, *sorted((s * (W - 0.1), s * (W + 0.36)))))
    # the sack of toys on the seat
    sack = [(0, 0), (3.2, 0.2), (4.1, 1.8), (4.25, 3.6), (3.6, 5.4), (2.2, 6.8), (1.15, 7.6), (1.0, 8.1), (1.5, 8.9), (2.0, 9.8), (0, 9.8)]
    k = rev_z(smooth(sack[1:-1], 4) + [(0, 9.8), (0, 0.2)], 64).scale([0.92, 1.12, 1])
    fold = [M.batch_hull([M.sphere(0.34, 10).translate([3.86 * math.cos(q) * 0.92, 3.86 * math.sin(q) * 1.12, 3.9]), M.sphere(0.3, 10).translate([1.12 * math.cos(q) * 0.92, 1.12 * math.sin(q) * 1.12, 7.7])]) for q in np.linspace(0, 2 * math.pi, 11)[:-1]]
    parts.append(union([k] + fold + [rev_z([(0, 7.35), (1.35, 7.35), (1.6, 7.7), (1.6, 8.0), (1.3, 8.3), (0, 8.3)], 32)]).translate([-7.2, 0.0, 8.7]))
    parts.append(chain([(-6.0, 1.0, 16.6, 0.4), (-4.9, 2.0, 15.4, 0.36), (-4.0, 2.4, 13.6, 0.36)], 10))
    # presents
    for x, y, w, d, hh, a in ((0.4, -2.2, 4.4, 4.0, 4.2, 6), (4.9, -2.3, 3.8, 4.2, 3.0, -8), (1.0, 2.6, 3.6, 3.6, 5.4, -10), (5.6, 2.3, 4.2, 3.8, 3.8, 12)):
        g = [box([-w / 2, -d / 2, 0], [w / 2, d / 2, hh]), box([-0.45, -d / 2 - 0.18, 0], [0.45, d / 2 + 0.18, hh + 0.2]), box([-w / 2 - 0.18, -0.45, 0], [w / 2 + 0.18, 0.45, hh + 0.2])]
        for q in (35, 145, 215, 325):
            cx, cy = polar(0.95, q)
            g.append(M.hull(union([M.sphere(0.42, 12).translate([0, 0, hh + 0.35]), M.sphere(0.55, 14).translate([cx, cy, hh + 0.75])])))
        parts.append(union(g).rotate([0, 0, a]).translate([x, y, 6.15]))
    for y in (-0.2, 0.9):                                                        # candy canes hooked over the dash
        parts.append(chain([(7.6, y, 6.5, 0.5), (8.9, y, 14.2, 0.5), (8.5, y, 15.5, 0.5), (7.6, y, 16.1, 0.5), (6.8, y, 16.1, 0.46)], 14))
    return union(parts)


# ---------------------------------------------------------------- ornaments
OR_H = 2.4
OR_Z = 4.2                   # brown skid and cradle rings below, the ornaments above


def _cap(z):
    """An ornament's crimped cap and its hanging ring, on z."""
    crimp = CS([np.array([polar(1.95 if k % 2 else 1.65, 360.0 * k / 28) for k in range(28)])])
    ring = along_y(circle((0, z + 3.05), 1.75, 40) + CS.square((1.6, 1.6)).translate((-0.8, z + 1.2)) - tear((0, z + 3.15), 0.95), -0.45, 0.45)
    return [ext_z(crimp, z - 0.4, z + 1.2), rev_z([(0, z + 1.18), (1.5, z + 1.18), (0.8, z + 1.8), (0, z + 1.8)], 32), ring]


def _flake(r, w=0.42):
    """A six-armed snowflake (a section)."""
    out = []
    for k in range(6):
        a = 60 * k + 30
        out.append(stroke([(0, 0), polar(r, a)], w))
        for f, L in ((0.52, 0.34), (0.8, 0.24)):
            p = polar(r * f, a)
            out += [stroke([p, (p[0] + polar(r * L, a + s * 55)[0], p[1] + polar(r * L, a + s * 55)[1])], w * 0.85) for s in (-1, 1)]
    return cs_union(out)


@solid
def ornaments():
    """Two glass ornaments 4 ft 3 in across for the town tree, each in a cradle ring on one skid: a ball with a band of
    snowflakes between rows of beads, and a drop with a lattice of cords under a tall spire."""
    h = OR_H
    parts = [_plank_skid(34.0, 17.0, h, plank=2.85)]
    R = 7.4
    zc = OR_Z + R / S2
    for x in (-8.3, 8.3):
        parts.append(rev_z([(0, h - 0.01), (R / S2 + 1.7, h - 0.01), (R / S2 + 1.0, OR_Z), (0, OR_Z)], 72).translate([x, 0, 0]))
        parts += [box([-0.55, -8.0, h - 0.01], [0.55, 8.0, h + 0.9]).rotate([0, 0, a]).translate([x, 0, 0]) ^ box([-17, -8.5, 0], [17, 8.5, 9]) for a in (45, 135)]
    top = box([-40, -40, OR_Z - 0.01], [40, 40, 60])
    # the snowflake ball
    b = [M.sphere(R, 120).translate([0, 0, zc])]
    for q in (-2.5, 2.5):                                                        # cords either side of the band
        rr = math.sqrt(R * R - q * q)
        b.append(rev_z([(0, zc + q - 0.55), (rr - 0.12, zc + q - 0.55), (rr + 0.34, zc + q - 0.1), (rr + 0.34, zc + q + 0.15), (rr - 0.12, zc + q + 0.45), (0, zc + q + 0.45)], 120))
    for k in range(9):
        b.append((along_x(_flake(2.05), 0, 12) ^ M.sphere(R + 0.36, 90)).rotate([0, 0, 40 * k]).translate([0, 0, zc]))
    for z in (zc + 3.45, zc - 3.45):
        rr = math.sqrt(R * R - 3.45 ** 2)
        b += [M.batch_hull([M.sphere(0.48, 12).translate([*polar(rr - 0.05, 12 * k), z]), M.sphere(0.4, 12).translate([*polar(rr - 0.55, 12 * k), z - 0.35])]) for k in range(30)]
    for k in range(12):                                                          # petals round the cap
        t = [math.radians(q) for q in (48, 60, 74)]
        b.append(chain([(*polar((R - 0.05) * math.cos(q), 30 * k), zc + (R - 0.05) * math.sin(q), r) for q, r in zip(t, (0.2, 0.52, 0.34))], 12))
    b += _cap(zc + R)
    parts.append((union(b) ^ top).translate([-8.3, 0, 0]))
    # the drop with its spire
    r1 = lambda z: float(np.interp(z, PZ, PR))
    prof = smooth([(R / S2, zc - R / S2), (R * 0.97, zc - 1.8), (R, zc), (R * 0.95, zc + 2.3), (R * 0.72, zc + 5.0), (R * 0.42, zc + 7.6), (R * 0.27, zc + 10.0), (1.7, zc + 12.2)], 6)
    PZ, PR = [q[1] for q in prof], [q[0] for q in prof]
    d = [rev_z([(0, prof[0][1])] + prof + [(0, prof[-1][1])], 120)]
    zs = np.linspace(zc - 5.7, zc + 8.4, 22)
    for k in range(9):
        for s in (-1, 1):
            d.append(chain([(*polar(r1(z) + 0.02, 40 * k + s * 95 * (z - zs[0]) / (zs[-1] - zs[0])), z, 0.33) for z in zs], 8))
    for z, q in ((zc + 8.7, 0.55), (zc + 10.4, 0.42)):
        d.append(rev_z([(0, z - q - 0.3), (r1(z) - 0.1, z - q - 0.3), (r1(z) + q, z), (r1(z) - 0.1, z + q), (0, z + q)], 60))
    d += _cap(zc + 12.2)
    parts.append((union(d) ^ top).translate([8.3, 0, 0]))
    return union(parts)


# ---------------------------------------------------------------- the star and the wreath on their easel
EA_T = 15.0                  # the easel's faces lean back this much, degrees
EA_L = 3.2                   # its ledges, where the star and the wreath stand


@solid
def easel():
    """The A-frame that carries the tree's star on one face and the wreath on the other: a ledge along the foot of each
    face, boards across, two bolted straps, a pointed tunnel through."""
    t = math.tan(math.radians(EA_T))
    H, b0 = 22.6, 7.0
    out = poly([(8.7, 0), (8.7, EA_L - 0.8), (8.2, EA_L), (b0 - t * EA_L, EA_L), (b0 - t * H, H), (-(b0 - t * H), H), (-(b0 - t * EA_L), EA_L), (-8.2, EA_L), (-8.7, EA_L - 0.8), (-8.7, 0)])
    hole = poly([(-4.9, 1.6), (4.9, 1.6), (3.0, 9.6), (0.2, 15.4), (-0.2, 15.4), (-3.0, 9.6)])
    m = along_x(out, -10.0, 10.0) - along_x(hole, -20, 20)
    cuts = []
    for s in (-1, 1):
        for z in np.arange(EA_L + 2.6, H - 1, 2.6):
            y = b0 - t * z
            cuts.append(box([-20, min(s * (y - 0.28), s * 20), z - 0.1], [20, max(s * (y - 0.28), s * 20), z + 0.1]))
    m = m - union(cuts)
    parts = [m, along_x(poly([(-(b0 - t * H), H - 0.02), (b0 - t * H, H - 0.02), (0.6, H + 0.7), (-0.6, H + 0.7)]), -10.0, 10.0)]
    return union(parts)


def on_easel(m, side):
    """A flat-backed piece in its print pose (its foot toward -y) set on the easel's face, side -1 or +1."""
    b = m.bounding_box()
    m = m.translate([0, -b[1], 0.02]).rotate([90 - EA_T, 0, 0])                  # standing, face toward -y, leaning back
    y = -(7.0 - math.tan(math.radians(EA_T)) * EA_L)
    m = m.translate([0, y, EA_L + 0.02])
    return m if side < 0 else m.rotate([0, 0, 180])


@solid
def tree_star():
    """The star for the top of the town tree, 5 ft 6 in across, on its flat back: five long points and five short, each
    folded to a ridge, with a jewelled heart."""
    m = []
    c = [(0, 0, 0), (0, 0, 3.4)]
    for k in range(5):
        a = 90 + 72 * k
        for R, w, zt in ((9.6, 36, 3.4), (6.3, 14, 2.4)):
            a1 = a + (36 if R < 7 else 0)
            tip = polar(R, a1)
            q = [polar(4.0 if R > 7 else 4.4, a1 + s * w) for s in (-1, 1)]
            m.append(M.hull_points([(0, 0, 0), (0, 0, zt), (*tip, 0), (*tip, 0.7), (*q[0], 0), (*q[0], 0.7), (*q[1], 0), (*q[1], 0.7)]))
    m.append(rev_z([(0, 2.0), (2.5, 2.0), (2.5, 2.9), (2.0, 3.5), (0, 3.5)], 40))
    m.append(M.cylinder(0.9, 1.6, 1.0, 10).translate([0, 0, 3.45]))
    m += [M.sphere(0.36, 12).translate([*polar(2.25, 36 * k), 3.2]) for k in range(10)]
    return union(m)


WR_Z = 2.6                   # the wreath's green below, its berries and bow above


@solid
def wreath():
    """A 6 ft evergreen wreath on its flat back: sprays of needles all round, holly leaves, clusters of berries and a
    big ribbon bow with its tails at the foot."""
    rng = np.random.default_rng(12)
    R = 7.0
    m = [M.revolve(CS([np.array([(R - 2.3, 0), (R + 2.3, 0), (R + 2.0, 0.9), (R + 0.9, 1.75), (R - 0.9, 1.75), (R - 2.0, 0.9)])]), 72)]
    for ring, (rr, zz, n) in enumerate(((R + 1.7, 0.7, 34), (R - 1.7, 0.7, 24), (R + 0.6, 1.5, 32), (R - 0.7, 1.5, 28))):
        for k in range(n):                                                       # sprays, all sweeping one way round
            a = 360.0 * k / n + rng.uniform(-3, 3)
            p = polar(rr, a)
            turn = a + 90 + (rng.uniform(-38, -12) if ring in (0, 2) else rng.uniform(12, 38))
            L = rng.uniform(1.5, 2.2)
            e = (p[0] + L * math.cos(math.radians(turn)), p[1] + L * math.sin(math.radians(turn)))
            zt = min(zz + 0.55, WR_Z - 0.3)
            m.append(M.batch_hull([M.cylinder(zz, 0.42, 0.42, 10).translate([*p, 0]), M.cylinder(zt, 0.24, 0.14, 8).translate([*e, 0])]))
    for a in (38, 142, 218, 322, 90):                                            # holly leaves and berries
        for s in (-1, 1):
            p, e = polar(R, a), polar(R + 0.2, a + s * 19)
            leaf = CS.hull(cs_union([circle(p, 0.4, 12), circle(((p[0] + e[0]) / 2, (p[1] + e[1]) / 2), 0.85, 6), circle(e, 0.22, 8)]))
            m.append(ext_z(leaf, 0.0, WR_Z - 0.02))
        m += [M.batch_hull([M.cylinder(0.1, 0.62, 0.62, 16).translate([*polar(R + dr, a + da), WR_Z - 0.3]), M.sphere(0.6, 16).translate([*polar(R + dr, a + da), WR_Z + 0.35])]) for dr, da in ((-0.7, -3.5), (-0.7, 4.5), (0.65, 0.5))]
    bx, by = 0.0, -R
    pad = [ext_z(CS.hull(cs_union([circle((bx, by), 0.9, 14), circle((s * 3.6, by + 1.2), 1.45, 20)])), 0.0, WR_Z) for s in (-1, 1)]
    pad += [ext_z(poly([(s * 0.3, by), (s * 1.6, by + 0.2), (s * 3.9, by - 3.0), (s * 2.7, by - 2.9), (s * 2.0, by - 3.7)]), 0.0, WR_Z) for s in (-1, 1)]
    m += pad
    for s in (-1, 1):                                                            # the bow: two loops, two tails, the knot
        loop = CS.hull(cs_union([circle((bx + s * 0.3, by), 0.75, 14), circle((s * 3.6, by + 1.2), 1.4, 24)]))
        m.append(M.hull(union([ext_z(loop, WR_Z - 0.02, WR_Z + 0.5), ext_z(loop.offset(-0.35, JoinType.Round), WR_Z + 0.9, WR_Z + 1.0)])) - ext_z(CS.hull(cs_union([circle((s * 1.9, by + 0.62), 0.3, 12), circle((s * 3.4, by + 1.15), 0.72, 18)])), WR_Z + 0.45, 9))
        m.append(ext_z(poly([(s * 0.3, by), (s * 1.6, by + 0.2), (s * 3.9, by - 3.0), (s * 2.7, by - 2.9), (s * 2.0, by - 3.7)]), WR_Z - 0.02, WR_Z + 0.4))
        m.append(ext_z(bar_cs((s * 0.9, by - 0.4), (s * 2.7, by - 2.8), 0.32), WR_Z + 0.38, WR_Z + 0.65))
    m.append(M.hull(union([ext_z(rrect(-0.95, by - 0.85, 0.95, by + 0.85, 0.3), WR_Z - 0.02, WR_Z + 0.9), ext_z(rrect(-0.6, by - 0.55, 0.6, by + 0.55, 0.3), WR_Z + 1.25, WR_Z + 1.35)])))
    return union(m)


def bar_cs(a, b, w):
    return stroke([a, b], w)


def scene_christmas():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    for x, bits in ((9.6, _worn(soldier_body(), soldier_head(), "Black", "Red", "Ivory White", "Black")),
                    (L - 9.6, _worn(king_body(), king_head(), "Black", "Green", "Ivory White", "Gold"))):
        for c, m in bits:
            F._put(s, c, m.translate([x, 0, zd]))
    _place(s, sleigh(), "Gold", (SL_Z, "Red"), 34.0, zd)
    _place(s, ornaments(), "Cocoa Brown", (OR_Z, "Cobalt Blue"), 68.6, zd)
    _place(s, easel(), "Cocoa Brown", None, 97.6, zd)
    F._put(s, "Gold", on_easel(tree_star(), -1).translate([97.6, 0, zd]))
    hi, lo = wreath().split_by_plane((0.0, 0.0, 1.0), WR_Z + 1e-3)
    b = wreath().bounding_box()
    for c, m in (("Green", lo), ("Red", hi)):
        F._put(s, c, _on(m, b, 1).translate([97.6, 0, zd]))
    return s


def _on(m, b, side):
    """on_easel for one colour of a piece whose whole box is b."""
    m = m.translate([0, -b[1], 0.02]).rotate([90 - EA_T, 0, 0]).translate([0, -(7.0 - math.tan(math.radians(EA_T)) * EA_L), EA_L + 0.02])
    return m if side < 0 else m.rotate([0, 0, 180])


SCENES = {"christmas": scene_christmas}
