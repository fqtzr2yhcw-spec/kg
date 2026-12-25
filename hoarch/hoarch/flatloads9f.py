"""Flatcar loads: the attractions batch, continued (LOADS_ATTRACTIONS.md): animals on the way to a new zoo, and a farm
windmill with its tank and pump, knocked down for shipping. Made for the 0.2 mm nozzle at 0.10 mm layers, to the rules in
hoarch.flatloads3. The animals ride behind solid boards, so a crate and its passenger are one print with one colour
change. Original designs."""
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
from .flatloads9e import ball, both, egg, face_x, face_y, slabs9, star
from .locoengine import bolt_z, cyl_x, ext_z, rrect
from .storefront import text_cs


def _crate(L, W, h, words=None, straw=0, post=2.0, plank=2.2, skid=1.4):
    """A stout shipping crate, open at the top and filled with straw to the brim: skids, corner posts, planks with gaps,
    diagonal braces at the ends, corner irons and a stencilled name."""
    a, b = L / 2, W / 2
    m = [box([-a, s * (b - 1.6) - 1.4, 0], [a, s * (b - 1.6) + 1.4, skid]) for s in both] + [box([-a + 1.0, -b + 0.5, 0], [a - 1.0, b - 0.5, skid])]
    core = box([-a + 0.5, -b + 0.5, skid - 0.01], [a - 0.5, b - 0.5, h])
    n = max(3, round((h - skid) / plank))
    p = (h - skid) / n
    planks = [box([-a + 0.12, -b + 0.12, skid + k * p + 0.11], [a - 0.12, b - 0.12, skid + (k + 1) * p - 0.11 * (k < n - 1)]) for k in range(n)]
    m += [core] + planks
    k = max(2, round(L / 11) + 1)
    for x in np.linspace(-a + post / 2, a - post / 2, k):
        for s in both:
            m.append(box([x - post / 2, min(s * (b - 0.3), s * (b + 0.65)), 0], [x + post / 2, max(s * (b - 0.3), s * (b + 0.65)), h]))
            m += [cyl_y(*sorted((s * (b + 0.6), s * (b + 0.95))), x, skid + (j + 0.5) * p, 0.32, 10) for j in range(n)]
    for s in both:
        for y in (-b + post / 2, b - post / 2):
            m.append(box([min(s * (a - 0.3), s * (a + 0.65)), y - post / 2, 0], [max(s * (a - 0.3), s * (a + 0.65)), y + post / 2, h]))
        m.append(along_x(stroke([(-b + post, skid + 0.8), (b - post, h - 0.8)], 1.5) ^ rrect(-b, skid, b, h, 0.1), *sorted((s * (a - 0.3), s * (a + 0.5)))))
    if words:
        cap = min(3.0, (h - skid) * 0.32)
        q = text_cs(words, cap, font="grotesque", grow=0.07, track=0.25).bounds()
        cap *= min(1.0, (L - 2 * post - 2.4) / (q[2] - q[0]))
        t = text_cs(words, cap, font="grotesque", grow=0.07, track=0.25)
        q = t.bounds()
        pan = rrect(q[0] - 0.8, q[1] - 0.7, q[2] + 0.8, q[3] + 0.7, 0.2)
        for s in both:
            m.append(face_y(pan.translate((0, skid + (h - skid) * 0.5 - q[3] / 2)), s, b - 0.3, b + 0.7))
            m.append(face_y(t.translate((0, skid + (h - skid) * 0.5 - q[3] / 2)), s, b + 0.6, b + 1.1))
    top = union(m)
    rng = np.random.default_rng(straw + 1)
    st = []
    for _ in range(int(L * W / 5)):                                              # straw, pressed flat, a wisp over the edge here and there
        x, y, t = rng.uniform(-a + 1.4, a - 1.4), rng.uniform(-b + 1.4, b - 1.4), rng.uniform(0, 180)
        d = polar(rng.uniform(0.8, 1.7), t)
        st.append(ext_z(stroke([(x - d[0], y - d[1]), (x + d[0], y + d[1])], 0.42), h - 0.36, h + 0.0))
    rim = box([-a + 0.9, -b + 0.9, h - 0.36], [a - 0.9, b - 0.9, h + 1])
    return (top - rim) + (union(st) ^ rim)


# ================================================================== 1. the zoo
EL_Z = 13.0
GI_Z = 19.0
HI_Z = 9.4
CR_Z = 3.0


@solid
def elephant():
    """An elephant in its crate, back, ears and head above the boards, the trunk thrown up and tusks out. The animal prints
    in the second colour."""
    h = EL_Z
    m = [_crate(35.0, 17.0, h, "ELEPHANT")]
    z = h - 0.38
    b = [chain([(-10.6, 0, h - 1.0, 6.6), (-6.0, 0, h + 2.6, 7.0), (0.5, 0, h + 2.4, 6.9), (5.0, 0, h + 1.4, 6.0)], 48)]
    b += [chain([(5.5, 0, h + 3.4, 5.2), (9.6, 0, h + 6.6, 4.6), (10.8, 0, h + 7.6, 4.3)], 40), egg(9.8, 1.5, h + 11.0, 2.9, 2.3, 2.2, 26), egg(9.8, -1.5, h + 11.0, 2.9, 2.3, 2.2, 26)]
    P = [(12.6, 0, h + 6.0, 3.2), (14.0, 0, h + 5.6, 2.6), (15.4, 0, h + 7.2, 2.15), (16.0, 0, h + 9.8, 1.85), (15.6, 0, h + 12.6, 1.6), (15.8, 0, h + 15.2, 1.4), (17.0, 0, h + 17.2, 1.35)]
    b.append(chain(P, 26))
    b.append(chain([(10.8, 0, h - 1.0, 2.6), (12.8, 0, h + 3.0, 2.6), (13.6, 0, h + 5.0, 2.4)], 24))
    for i in range(16):                                                          # rings of the trunk
        t = i / 15 * 4 + 1.6
        k = min(int(t), 5); f = t - k
        q = [P[k][j] * (1 - f) + P[k + 1][j] * f for j in range(4)]
        d = np.subtract(P[k + 1][:3], P[k][:3]); d = d / np.linalg.norm(d)
        b.append((ball(*q[:3], q[3] + 0.18, 22)) ^ M.cylinder(0.32, 5, 5, 16).rotate([0, math.degrees(math.atan2(d[0], d[2])), 0]).translate(q[:3]))
    for s in both:
        ear = [(8.4, 4.0, h + 10.4), (4.6, 7.0, h + 11.2), (1.8, 8.3, h + 8.4), (2.2, 7.9, h + 4.4), (4.8, 6.6, h + 0.6), (7.6, 4.4, h + 3.0)]
        b.append(M.hull(union([ball(x, s * y, q, 0.62, 10) for x, y, q in ear] + [ball(7.6, s * 3.2, h + 7.0, 1.0, 10)])))
        b += [chain([(8.0, s * 4.3, h + 8.6, 0.45), (4.0, s * 7.8, h + 9.2, 0.35)], 8), chain([(7.8, s * 4.6, h + 6.4, 0.45), (3.2, s * 8.3, h + 5.8, 0.35)], 8)]
        b += [chain([(12.4, s * 2.0, h + 4.4, 0.95), (15.2, s * 2.7, h + 4.6, 0.75), (17.6, s * 2.9, h + 6.4, 0.55), (18.4, s * 2.8, h + 7.8, 0.3)], 14)]
        b += [ball(12.9, s * 3.1, h + 8.6, 0.55, 14), chain([(12.2, s * 3.6, h + 9.3, 0.4), (13.6, s * 2.9, h + 9.2, 0.35)], 10)]
        b.append(M.hull(union([ball(12.4, s * 1.9, h + 3.6, 0.7, 10), ball(11.6, s * 2.2, h - 0.6, 1.1, 12)])))
    b += [chain([(-16.0, 0, h + 2.4, 0.6), (-17.0, 0.4, h - 0.2, 0.5), (-16.8, 0.5, h - 1.0, 0.6)], 10)]
    beast = union(b).scale([0.98, 0.98, 1.0])
    inside = box([-16.4, -7.4, z], [16.4, 7.4, h + 0.01]) + box([-60, -60, h], [60, 60, h + 60])
    m.append(beast.translate([-1.2, 0, 0]) ^ inside)
    return union(m)


@solid
def giraffe():
    """A giraffe in the tall crate, neck and head well clear of the top, with horns, mane and the pattern of its coat in
    relief."""
    h = GI_Z
    m = [_crate(16.0, 15.0, h, "GIRAFFE", straw=3)]
    z = h - 0.38
    P = [(-1.6, 0, h - 1.0, 4.4), (0.2, 0, h + 2.0, 3.5), (1.6, 0, h + 7.0, 2.4), (2.6, 0, h + 12.0, 1.9), (3.2, 0, h + 15.6, 1.7)]
    neck = lambda e: chain([(x, y, q, r + e) for x, y, q, r in P], 40)
    b = [neck(0.0), chain([(-3.0, 0, h - 0.6, 4.6), (-4.4, 0, h - 1.4, 4.6)], 36)]
    b += [chain([(3.2, 0, h + 16.6, 1.85), (4.6, 0, h + 17.2, 1.6), (7.0, 0, h + 17.6, 1.05), (8.0, 0, h + 17.8, 0.95)], 28), chain([(3.6, 0, h + 14.6, 1.4), (5.8, 0, h + 16.4, 0.9)], 18)]
    for s in both:
        b += [chain([(3.0, s * 0.8, h + 18.0, 0.42), (2.7, s * 1.0, h + 20.2, 0.38)], 12), ball(2.65, s * 1.0, h + 20.5, 0.55, 14), M.hull(union([ball(2.6, s * 1.4, h + 17.2, 0.5, 10), ball(1.8, s * 3.0, h + 18.8, 0.25, 8), ball(2.3, s * 2.4, h + 18.6, 0.35, 8)]))]
        b += [ball(5.0, s * 1.35, h + 17.9, 0.42, 14), ball(8.6, s * 0.5, h + 18.3, 0.24, 8)]
    rng = np.random.default_rng(8)
    cells = []
    for row, q in enumerate(np.arange(h - 1.2, h + 14.6, 1.95)):                 # coat pattern, smaller up the neck
        t = (q - h) / 15.0
        n = 8 if t < 0.25 else 7 if t < 0.6 else 6
        cx = np.interp(q, [p[2] for p in P], [p[0] for p in P])
        w = 360 / n
        for k in range(n):
            a = k * w + (w / 2 if row % 2 else 0) + rng.uniform(-3, 3)
            d = 0.40 * w
            pts = [(-d, -0.35), (-0.4 * d, -0.78), (0.5 * d, -0.72), (d, -0.1), (0.7 * d, 0.6), (-0.2 * d, 0.8), (-0.85 * d, 0.45)]
            pts = [(x + rng.uniform(-2, 2), y + rng.uniform(-0.08, 0.08)) for x, y in pts]
            cells.append(M.hull_points([(cx + r * math.cos(math.radians(a + x)), r * math.sin(math.radians(a + x)), q + y) for x, y in pts for r in (0.6, 7.5)]))
    b.append((neck(0.26) - neck(-0.4)) ^ union(cells) ^ box([-20, -20, z], [20, 20, h + 15.0]))
    back = chain([(-3.0, 0, h - 0.6, 4.86), (-4.4, 0, h - 1.4, 4.86)], 36)
    pat = [CS.hull(cs_union([circle((x + 0.45 * math.cos(t), y + 0.45 * math.sin(t)), 0.42, 8) for t in (rng.uniform(0, 1), 1.9, 3.1, 4.4)])) for i, x in enumerate(np.arange(-8.6, -0.6, 1.95)) for y in np.arange(-3.9 + (0.95 if i % 2 else 0), 4.0, 1.95)]
    b.append(back ^ ext_z(cs_union(pat), h, h + 9))
    for i in range(13):                                                          # mane
        t = i / 12
        q = h + 1.6 + 14.4 * t
        cx = np.interp(q, [p[2] for p in P], [p[0] - p[3] for p in P])
        b.append(chain([(cx + 0.5, 0, q - 0.9, 0.42), (cx - 0.15, 0, q + 0.2, 0.42)], 8))
    beast = union(b)
    m.append(beast ^ (box([-7.0, -6.6, z], [7.0, 6.6, h + 0.01]) + box([-60, -60, h], [60, 60, h + 60])))
    return union(m)


@solid
def hippo_tank():
    """A hippo in a travelling tank: riveted steel sides with ribs, a rolled rim, pipes and a drain valve, filled to the
    brim with rippled water; its back, ears and open jaws come up in the second colour."""
    h = HI_Z
    a, b = 15.0, 8.6
    o = rrect(-a, -b, a, b, 3.0)
    m = [ext_z(o.offset(0.6, JoinType.Round, circular_segments=32), 0, 1.2), ext_z(o, 1.1, h - 0.3), M.batch_hull([ext_z(o, h - 1.8, h - 1.79), ext_z(o.offset(0.75, JoinType.Round, circular_segments=32), h - 1.0, h)])]
    for x in (-10.6, -5.3, 0.0, 5.3, 10.6):
        m += [box([x - 0.5, s * b - 0.7, 1.0], [x + 0.5, s * b + 0.7, h - 0.8]) for s in both]
        m += [cyl_y(*sorted((s * b, s * (b + 0.35))), x + t * 1.05, z, 0.27, 8) for s in both for t in both for z in np.arange(2.2, h - 1.9, 1.15)]
    m += [cyl_x(a, a + 1.6, 4.0, 3.2, 1.0, 24), cyl_x(a + 0.9, a + 1.6, 4.0, 3.2, 1.6, 28), M.hull_points([(a - 0.1 + x, 4.0 + y, q) for y in (-0.8, 0.8) for x, q in ((0, 0.4), (0, 2.6), (1.6, 2.4), (1.6, 1.4))]), M.hull_points([(x, y, q) for y in (3.4, 4.6) for x, q in ((a, 0.0), (a + 1.6, 0.0), (a + 1.6, 1.9), (a, 1.9))])]
    m.append(rev_z([(0, 3.8), (0.5, 3.8), (0.5, 5.4), (1.2, 6.0), (1.2, 6.4), (0, 6.6)], 24).translate([a + 1.1, 4.0, 0]))
    body = union(m) - ext_z(o.offset(-0.9, JoinType.Round, circular_segments=32), h - 0.5, 20)
    rng = np.random.default_rng(4)
    lim = ext_z(o.offset(-0.8, JoinType.Round, circular_segments=32), 0, 40)
    rip = [ext_z(cs_union([(circle((0, 0), r + 0.42, 60) - circle((0, 0), r, 60)).scale((1.7, 1.0)) for r in np.arange(4.2, 11, 1.25)]).translate((-1.5, 0)), h - 0.55, h)]
    rip += [ext_z(cs_union([circle((0, 0), r + 0.42, 40) - circle((0, 0), r, 40) for r in (3.6, 4.7, 5.8)]).translate((8.4, 0)), h - 0.55, h)]
    parts = [body, union(rip) ^ lim]
    z = h - 0.52
    beast = [egg(-3.6, 0, h - 1.6, 7.6, 5.0, 4.8, 48), chain([(4.0, 0, h - 1.6, 3.6), (6.4, 0, h - 0.6, 3.1)], 34)]
    beast += [egg(7.0, 0, h + 1.2, 3.0, 2.7, 2.3, 32), chain([(8.2, s_ * 1.2, h + 0.6, 1.9) for s_ in both] + [], 26), M.batch_hull([egg(10.6, s_ * 1.3, h - 0.6, 2.0, 1.6, 1.8, 24) for s_ in both] + [egg(7.6, 0, h - 0.8, 2.0, 2.6, 1.5, 24)])]                                        # the lower jaw
    up = M.batch_hull([egg(7.4, 0, h + 3.0, 1.9, 2.4, 1.6, 26)] + [egg(10.6, s_ * 1.35, h + 6.6, 1.5, 1.6, 1.35, 24) for s_ in both])                                       # the upper, wide open
    beast += [up, M.batch_hull([egg(7.4, 0, h + 1.0, 1.8, 2.2, 1.4, 24), egg(7.6, 0, h + 3.2, 1.7, 2.2, 1.4, 24)])]
    for s_ in both:
        beast += [chain([(11.4, s_ * 1.7, h + 0.4, 0.5), (11.5, s_ * 1.75, h + 2.1, 0.32)], 12), chain([(10.6, s_ * 0.6, h + 0.6, 0.42), (10.8, s_ * 0.6, h + 1.9, 0.3)], 10), ball(11.2, s_ * 1.3, h + 7.9, 0.5, 12), ball(7.6, s_ * 1.9, h + 4.9, 0.7, 14), M.hull(union([ball(6.2, s_ * 1.5, h + 3.0, 0.7, 10), ball(5.3, s_ * 2.5, h + 5.3, 0.5, 12)]))]
    parts.append(union(beast) ^ box([-60, -60, z], [60, 60, 60]))
    return union(parts)


@solid
def crocodile():
    """A crocodile 14 ft long, roped down on its own shipping boards, jaws tied: plates and scutes down the back, the
    tail's double crest, splayed legs."""
    z = CR_Z
    L, W = 46.0, 13.0
    m = [_plank_skid(L, W, z - 0.6, plank=2.7, fork=False)]
    rim = rrect(-L / 2, -W / 2, L / 2, W / 2, 0.2)
    m.append(ext_z(rim - rim.offset(-0.9, JoinType.Miter), z - 0.7, z))
    m.append(ext_z(rim.offset(-0.5, JoinType.Miter), z - 0.7, z - 0.3))
    y = lambda x: 1.7 * math.sin((x + 20) * 0.13) * max(0, min(1, (6 - x) / 20))
    pts = [(-21.0, 0.5, 0.5), (-17.0, 1.1, 1.3), (-12.0, 1.7, 2.1), (-7.0, 2.6, 2.7), (-1.0, 3.3, 3.0), (5.0, 3.0, 2.8), (8.6, 2.3, 2.4), (11.0, 2.4, 2.5), (13.6, 2.2, 2.1), (16.6, 1.4, 1.5), (20.0, 1.25, 1.3), (21.2, 0.9, 1.0)]
    st = [M.sphere(1.0, 26).scale([max(0.9, w * 0.6), w, t]).translate([x, y(x), z - 0.35 + t * 0.55]) for x, w, t in pts]
    body = [M.hull(a + b) for a, b in zip(st, st[1:])]
    H = lambda x: float(np.interp(x, [p[0] for p in pts], [p[2] * 1.55 - 0.35 for p in pts]))
    Wd = lambda x: float(np.interp(x, [p[0] for p in pts], [p[1] for p in pts]))
    for i, x in enumerate(np.arange(-7.4, 7.6, 1.15)):                            # scutes in rows
        for j in range(-2, 3):
            yy = y(x) + j * Wd(x) * 0.36
            q = z + H(x) - 0.13 * j * j * (0.9 if abs(j) < 2 else 1.7)
            body.append(M.hull(union([ball(x - 0.35, yy, q - 0.3, 0.42, 8), ball(x + 0.45, yy, q - 0.35, 0.3, 6), ball(x - 0.35, yy, q + 0.12, 0.2, 6)])))
    for x in np.arange(-20.4, -7.6, 1.05):                                       # tail crest, double then single
        k = Wd(x) * 0.42 if x > -15 else 0
        for s in (both if k else (0,)):
            q = z + H(x) - 0.25
            body.append(M.hull(union([ball(x - 0.4, y(x) + s * k, q - 0.3, 0.36, 8), ball(x + 0.45, y(x) + s * k, q - 0.35, 0.3, 6), ball(x - 0.55, y(x) + s * k * 1.05, q + 0.75, 0.2, 6)])))
    for s in both:
        body += [ball(12.6, s * 1.2, z + 2.95, 0.85, 16), ball(13.05, s * 1.5, z + 3.2, 0.36, 10), ball(20.6, s * 0.5, z + 1.3, 0.42, 10)]
        body += [chain([(14.2 + 1.1 * k, s * (1.62 - 0.08 * k), z + 0.6, 0.42), (14.2 + 1.1 * k, s * (1.72 - 0.08 * k), z + 1.25, 0.24)], 6) for k in range(6)]
        for x, d in ((6.6, 1), (-5.8, -1)):
            y0 = y(x)
            body.append(chain([(x, y0 + s * 2.4, z + 1.6, 1.15), (x - 1.6 * d, y0 + s * 4.3, z + 1.0, 0.85), (x + 0.4 * d, y0 + s * 5.0, z + 0.3, 0.7)], 16))
            body += [chain([(x + 0.4 * d, y0 + s * 5.0, z + 0.1, 0.55), (x + 0.4 * d + 1.5 * math.cos(math.radians(a)) * d, y0 + s * (5.0 + 0.62 * math.sin(math.radians(a))), z + 0.05, 0.36)], 8) for a in (-50, -15, 20, 55)]
    croc = union(body)
    ropes = []
    big = lambda e: union([M.hull(a + b) for a, b in zip(*(lambda t: (t, t[1:]))([M.sphere(1.0, 24).scale([max(0.9, w * 0.6) + e, w + e, t + e]).translate([x, y(x), z - 0.35 + t * 0.55]) for x, w, t in pts]))])
    b1 = big(0.42)
    for x in (-10.0, 9.4, 17.6, 18.5):
        ropes.append(b1 ^ box([x - 0.4, -20, 0], [x + 0.4, 20, 30]))
    for x in (-10.0, 9.4):
        ropes += [chain([(x, y(x) + s * (Wd(x) + 0.2), z + 0.9, 0.42), (x, s * 5.4, z, 0.42)], 8) for s in both] + [M.cylinder(1.0, 0.75, 0.55, 14).translate([x, s * 5.2, z - 0.32]) for s in both]
    m.append(union([croc] + ropes) ^ (box([-L / 2 + 0.95, -W / 2 + 0.95, z - 0.32], [L / 2 - 0.95, W / 2 - 0.95, 40])))
    return union(m)


@solid
def bear_cage():
    """The bear's travelling cage: a boarded floor and dado with sunbursts, iron bars between turned corner posts, open at
    the top for the bear and the roof."""
    a, b = 11.0, 7.4
    m = [box([-a - 1.0, -b - 1.0, 0], [a + 1.0, b + 1.0, 1.4])]
    wall = rrect(-a, -b, a, b, 0.3) - rrect(-a + 1.3, -b + 1.3, a - 1.3, b - 1.3, 0.2)
    m.append(ext_z(wall, 1.3, 5.6))
    m.append(M.batch_hull([ext_z(rrect(-a, -b, a, b, 0.3), 4.6, 4.61), ext_z(rrect(-a - 0.6, -b - 0.6, a + 0.6, b + 0.6, 0.3), 5.2, 5.8)]) - ext_z(rrect(-a + 1.3, -b + 1.3, a - 1.3, b - 1.3, 0.2), 0, 20))
    for s in both:                                                               # sunbursts and stars on the dado
        cs = [circle((0, 1.5), 1.1, 24) ^ CS.square((9, 9)).translate((-4.5, 1.5))] + [stroke([polar(1.6, t, (0, 1.5)), polar(2.9 + (0.0 if i % 2 else 0.0), t, (0, 1.5))], 0.5, 0.42) for i, t in enumerate(range(10, 171, 20))] + [star(1.25, c=(x, 3.1)) for x in (-7.6, -4.6, 4.6, 7.6)]
        m.append(face_y(cs_union(cs) ^ rrect(-10, 1.5, 10, 4.5, 0.1), s, b - 0.1, b + 0.42))
        m.append(face_x(cs_union([star(1.25, c=(y, 3.1)) for y in (-3.6, 0, 3.6)]), s, a - 0.1, a + 0.42))
    top = 16.4
    for sx in both:
        for sy in both:
            m.append(rev_z([(0, 1.3), (1.25, 1.3), (1.25, 6.4), (0.95, 6.8), (1.15, 7.6), (0.85, 9.4), (0.85, 13.2), (1.15, 14.4), (0.95, 14.9), (1.25, 15.4), (1.25, top), (0, top)], 28).translate([sx * (a - 0.7), sy * (b - 0.7), 0]))
    bars = [(x, s * (b - 0.7)) for s in both for x in np.linspace(-a + 3.1, a - 3.1, 7)] + [(s * (a - 0.7), y) for s in both for y in np.linspace(-b + 2.9, b - 2.9, 4)]
    m += [M.cylinder(top - 5.8, 0.46, 0.46, 14).translate([x, y, 5.7]) for x, y in bars]
    m += [M.cylinder(0.7, 0.62, 0.46, 12).translate([x, y, 5.75]) for x, y in bars]
    ring = rrect(-a + 0.7, -b + 0.7, a - 0.7, b - 0.7, 0.2)
    band = ring.offset(0.4, JoinType.Miter) - ring.offset(-0.4, JoinType.Miter)
    m += [ext_z(band, 10.6, 11.4), ext_z(ring.offset(0.62, JoinType.Miter) - ring.offset(-0.62, JoinType.Miter), top - 1.0, top)]
    return union(m)


@solid
def bear():
    """The polar bear, up on his haunches with a paw raised, on a bed of straw that drops in the cage."""
    m = [ext_z(rrect(-9.2, -5.6, 9.2, 5.6, 0.6), 0, 0.8)]
    rng = np.random.default_rng(12)
    for _ in range(46):
        x, y, t = rng.uniform(-8, 8), rng.uniform(-4.6, 4.6), rng.uniform(0, 180)
        d = polar(1.2, t)
        m.append(ext_z(stroke([(x - d[0], y - d[1]), (x + d[0], y + d[1])], 0.42) ^ rrect(-9.2, -5.6, 9.2, 5.6, 0.6), 0.7, 1.15))
    z = 0.7
    m += [chain([(-3.4, 0, z + 3.0, 3.5), (-2.4, 0, z + 6.0, 3.3), (-1.2, 0, z + 8.4, 2.8)], 36), chain([(-0.8, 0, z + 9.6, 2.3), (0.2, 0, z + 11.4, 2.2)], 32), chain([(1.6, 0, z + 11.0, 1.4), (3.4, 0, z + 11.3, 0.95)], 22), chain([(4.2, -0.2, z + 11.6, 0.42), (4.2, 0.2, z + 11.6, 0.42)], 10)]
    for s in both:
        m += [ball(1.75, s * 1.05, z + 12.2, 0.36, 12), ball(-0.6, s * 1.75, z + 12.7, 0.85, 16)]
        m += [chain([(-3.0, s * 2.6, z + 2.2, 2.3), (0.6, s * 3.2, z + 1.6, 1.7), (2.2, s * 3.3, z + 1.4, 1.5)], 24), M.batch_hull([ball(2.4, s * 3.3, z + 1.0, 1.1, 16), ball(2.8, s * 3.3, z + 2.6, 0.9, 16)])]
        m += [chain([(3.4, s * 3.3 + 0.55 * j, z + 2.8, 0.36), (3.9, s * 3.3 + 0.55 * j, z + 3.3, 0.2)], 8) for j in (-1, 0, 1)]
    m += [chain([(-1.0, 2.4, z + 8.2, 1.5), (1.6, 3.4, z + 6.0, 1.25), (3.2, 2.8, z + 4.6, 1.1), (2.4, 2.9, z + 2.6, 1.0)], 20)]
    m += [chain([(-1.0, -2.4, z + 8.2, 1.5), (1.4, -3.0, z + 8.8, 1.2), (4.0, -3.0, z + 10.8, 1.1)], 20)] + [chain([(4.3, -3.0 + 0.55 * j, z + 11.5, 0.42), (4.7, -3.0 + 0.6 * j, z + 12.4, 0.24)], 8) for j in (-1, 0, 1)]
    return union(m) ^ box([-9.2, -5.6, 0], [9.2, 5.6, 40])


CAGE_Z = 2.0


@solid
def cage_roof():
    """The cage's roof: a scalloped valance and mouldings in the first colour, then the ogee top and its ball."""
    a, b = 11.0, 7.4
    o = rrect(-a - 1.3, -b - 1.3, a + 1.3, b + 1.3, 0.5)
    m = [M.batch_hull([ext_z(o.offset(-0.8, JoinType.Miter), 0, 0.01), ext_z(o, 0.8, CAGE_Z)])]
    for s in both:
        for x in np.arange(-10.5, 10.6, 2.1):
            m.append(M.batch_hull([ball(x, s * (b + 1.3), CAGE_Z - 0.62, 0.55, 12)]))
        for y in np.arange(-6.3, 6.4, 2.1):
            m.append(ball(s * (a + 1.3), y, CAGE_Z - 0.62, 0.55, 12))
    z = CAGE_Z - 0.02
    lv = [(0.0, 0.0), (0.5, 0.0), (1.4, 1.6), (2.4, 2.6), (3.6, 3.4), (5.0, 4.6), (6.2, 6.4), (6.8, 8.0)]
    m += [slabs9((-a - 1.3 + e0, -b - 1.3 + e0, a + 1.3 - e0, b + 1.3 - e0, 0.3, z + q0), (-a - 1.3 + e1, -b - 1.3 + e1, a + 1.3 - e1, b + 1.3 - e1, 0.3, z + q1)) for (q0, e0), (q1, e1) in zip(lv, lv[1:])]
    for sx in both:
        for sy in both:
            m.append(chain([(sx * (a + 1.2 - e), sy * (b + 1.2 - e), z + q, 0.42) for q, e in lv[1:]], 8) ^ box([-50, -50, z], [50, 50, 50]))
    m.append(rev_z([(0, z + 6.6), (1.4, z + 6.6), (0.8, z + 7.4), (0.8, z + 7.8), (1.6, z + 8.9), (1.6, z + 9.5), (0.9, z + 10.4), (0.3, z + 11.6), (0, z + 11.8)], 28))
    ring = rrect(-a + 0.7, -b + 0.7, a - 0.7, b - 0.7, 0.2)
    seat = ring.offset(0.8, JoinType.Miter) - ring.offset(-0.8, JoinType.Miter) + cs_union([circle((sx * (a - 0.7), sy * (b - 0.7)), 1.45, 28) for sx in both for sy in both])
    return union(m) - ext_z(seat, -1, 0.42)


def scene_zoo():
    L = ft(53.5)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 7.3
    _place(s, giraffe(), "Desert Tan", (GI_Z, "Caramel"), x + 8.7, zd)
    x += 17.4 + 4.0
    _place(s, elephant(), "Desert Tan", (EL_Z, "Gray"), x + 18.2, zd)
    x += 36.4 + 4.6
    _place(s, hippo_tank(), "Marine Blue", (HI_Z, "Titan Gray"), x + 15.6, zd)
    x += 32.8 + 3.6
    _place(s, bear_cage(), "Red", None, x + 12.0, zd)
    F._put(s, "White", bear().rotate([0, 0, 0]).translate([x + 12.0, 0, zd + 1.42]))
    r = cage_roof().translate([x + 12.0, 0, zd + 16.02])
    F._put(s, "Red", r ^ box([-999, -99, 0], [999, 99, zd + 16.02 + CAGE_Z])); F._put(s, "Gold", r ^ box([-999, -99, zd + 16.02 + CAGE_Z], [999, 99, 999]))
    x += 24.0 + 3.6
    _place(s, crocodile(), "Cocoa Brown", (CR_Z, "Green"), x + 23.0, zd)
    return s


# ================================================================== 2. the farm windmill
WR_Z = 2.0
WT_Z = 19.4
VN_Z = 3.2
PS_Z = 2.4
WH_R = 14.4


@solid
def wind_wheel():
    """The wind wheel, 8 ft across, flat on its back: eighteen pitched blades on two rings, spokes and a flanged hub."""
    m = [M.cylinder(1.4, 2.9, 2.9, 40), rev_z([(0, 1.3), (2.2, 1.3), (1.7, 3.4), (1.7, 4.0), (0, 4.0)], 36)]
    m += [bolt_z(*polar(2.35, 60 * k), 1.35, 0.35, 0.35) for k in range(6)] + [M.cylinder(4.4, 0.7, 0.7, 20)]
    for q0, q1 in ((6.6, 7.5), (11.6, 12.5)):
        m.append(ext_z(circle((0, 0), q1, 96) - circle((0, 0), q0, 96), 0, 1.1))
    m += [ext_z(stroke([polar(1.5, 60 * k + 10), polar(12.0, 60 * k + 10)], 1.1), 0, 1.1) for k in range(6)]
    for k in range(18):                                                          # blades: solid under the pitch, so nothing hangs
        w0, w1 = 0.62, 2.12                                                      # half widths at the inner and outer ends
        pts = []
        for x, w in ((5.6, w0), (WH_R - 0.5, w1), (WH_R, w1 - 0.5)):
            pts += [(x, -w, 0), (x, w, 0), (x, -w, 0.55), (x, w, 0.55 + 0.62 * w)]
        m.append(M.hull_points(pts).rotate([0, 0, 20 * k]))
    return union(m)


@solid
def wheel_rack():
    """The timber rack the wheel ships in, standing on edge in a pair of grooved chocks against a braced back frame."""
    m = [_plank_skid(32.0, 13.0, WR_Z, plank=2.65)]
    cz = WR_Z + 0.9 + WH_R
    blk = M.hull_points([(x, y, z) for y in (-4.2, 2.2) for x, z in ((-13.2, WR_Z - 0.01), (13.2, WR_Z - 0.01), (12.6, WR_Z + 5.4), (8.6, WR_Z + 5.4), (-12.6, WR_Z + 5.4), (-8.6, WR_Z + 5.4))])
    blk -= cyl_y(-9, 9, 0, cz + 1.5, WH_R - 2.0, 80)
    m.append(blk)
    y1 = 2.6                                                                     # the back frame
    m += [box([x - 0.9, y1 - 0.5, WR_Z - 0.01], [x + 0.9, y1 + 1.3, WR_Z + 17.0]) for x in (-8.0, 8.0)]
    m += [M.hull_points([(x + t, y, z) for t in (-0.7, 0.7) for y, z in ((y1 + 1.0, WR_Z - 0.01), (y1 + 3.6, WR_Z - 0.01), (y1 + 1.0, WR_Z + 11.0), (y1 + 1.2, WR_Z + 11.0))]) for x in (-8.0, 8.0)]
    m += [along_y(stroke([(-8.0, WR_Z + 7.2), (8.0, WR_Z + 16.0)], 1.5), y1 - 0.4, y1 + 0.8), along_y(stroke([(8.0, WR_Z + 7.2), (-8.0, WR_Z + 16.0)], 1.5), y1 - 0.4, y1 + 0.8), box([-8.8, y1 - 0.4, WR_Z + 4.0], [8.8, y1 + 1.2, WR_Z + 7.4])]
    m += [cyl_y(y1 + 1.2, y1 + 1.65, x, z, 0.42, 10) for x in (-8.0, 8.0) for z in (WR_Z + 13.0, WR_Z + 15.6)]
    return union(m) - cyl_y(-2.2, 1.12, 0, cz, WH_R + 0.12, 120)


@solid
def vane_head():
    """The mill's head and its tail on one skid: the gear case with its hood, wheel shaft, furling lever and oil cap on a
    stub of mast, and the sheet tail on edge beside it, braced and numbered."""
    z = VN_Z
    m = [_plank_skid(31.0, 11.0, z - 0.8, plank=2.6), box([-14.6, 0.9, z - 0.9], [14.6, 4.9, z]), box([-14.6, -5.1, z - 0.9], [-1.4, -0.3, z])]
    # the tail, on edge in its cleats
    y = 2.9
    v = poly([(-13.6, z), (12.8, z), (14.0, z + 10.6), (9.4, z + 8.6), (5.0, z + 10.6), (-13.6, z + 7.0)])
    m += [along_y(v, y - 0.55, y + 0.55), along_y(v - v.offset(-0.7, JoinType.Miter), y - 0.8, y + 0.8)]
    t = text_cs("No. 12", 3.4, font="roman", grow=0.1, track=0.3); q = t.bounds(); t = t.translate((-(q[0] + q[2]) / 2 + 0.4, z + 2.3))
    m += [along_y(t, y - 0.95, y - 0.4), along_y(t.mirror((1, 0)), y + 0.4, y + 0.95)]
    m += [M.hull_points([(x + dx, y + d, q) for dx in (-0.8, 0.8) for d, q in ((s * 0.5, z - 0.01), (s * 1.9, z - 0.01), (s * 0.5, z + 1.7))]) for x in (-11.4, 11.0) for s in both]
    # the head
    x0, y0 = -8.0, -2.7
    m += [M.cylinder(3.4, 1.35, 1.35, 30).translate([x0, y0, z - 0.01]), rev_z([(0, z - 0.01), (2.3, z - 0.01), (2.3, z + 0.7), (1.35, z + 1.5), (0, z + 1.5)], 32).translate([x0, y0, 0]), M.cylinder(0.8, 1.75, 1.75, 30).translate([x0, y0, z + 1.9])]
    m.append(M.batch_hull([M.cylinder(0.1, 1.4, 1.4, 30).translate([x0, y0, z + 2.9]), ext_z(rrect(x0 - 2.6, y0 - 2.0, x0 + 3.4, y0 + 2.0, 0.8), z + 4.6, z + 5.6)]))
    m.append(M.batch_hull([ext_z(rrect(x0 - 2.6, y0 - 2.0, x0 + 3.4, y0 + 2.0, 0.8), z + 5.5, z + 8.4), ext_z(rrect(x0 - 1.8, y0 - 1.2, x0 + 2.4, y0 + 1.2, 0.8), z + 9.8, z + 10.0)]))
    m += [ext_z(rrect(x0 - 2.9, y0 - 2.3, x0 + 3.7, y0 + 2.3, 0.9), z + 5.7, z + 6.3), M.cylinder(0.9, 0.6, 0.5, 16).translate([x0 + 0.4, y0, z + 9.9]), M.cylinder(0.4, 0.85, 0.85, 16).translate([x0 + 0.4, y0, z + 10.6])]
    m += [bolt_z(x0 + dx, y0 + s * 1.95, z + 6.28, 0.3, 0.3) for dx in (-1.6, 0.4, 2.4) for s in both]
    m += [M.batch_hull([cyl_x(x0 - 4.6, x0 - 2.5, y0, z + 6.9, 1.0, 26), cyl_x(x0 - 2.6, x0 - 2.5, y0, z + 5.0, 0.8, 16)]), cyl_x(x0 - 5.6, x0 - 4.5, y0, z + 6.9, 0.62, 18), M.hull_points([(x, y0 + d, q) for d in (-0.42, 0.42) for x, q in ((x0 - 5.6, z + 6.3), (x0 - 4.5, z + 6.0), (x0 - 2.5, z + 4.4), (x0 - 2.5, z + 6.4))])]
    m += [M.batch_hull([box([x0 + 3.3, y0 - 0.4, z + 5.4], [x0 + 3.4, y0 + 0.4, z + 8.6]), box([x0 + 5.4, y0 - 0.4, z + 7.6], [x0 + 5.5, y0 + 0.4, z + 8.6])]) - cyl_y(y0 - 2, y0 + 2, x0 + 4.6, z + 7.8, 0.3, 14)]
    # spare rings and a drum of chain beside it
    m += [rev_z([(1.4, z - 0.9), (2.5, z - 0.9), (2.5, z + 0.6), (1.4, z + 0.6)], 30).translate([3.0, -2.6, 0]), box([0.2, -4.9, z - 0.9], [14.2, -0.4, z - 0.35]), M.cylinder(4.6, 1.9, 1.9, 30).translate([10.6, -2.6, z - 0.9])]
    m += [rev_z([(0, z - 0.9 + q), (2.15, z - 0.9 + q), (2.15, z - 0.5 + q), (0, z - 0.5 + q)], 30).translate([10.6, -2.6, 0]) for q in (0.0, 1.4, 2.8, 4.2)] + [rev_z([(0, z + 3.5), (0.5, z + 3.5), (0.5, z + 4.1), (0, z + 4.1)], 14).translate([11.4, -2.6, 0])]
    return union(m)


def _tower(w0, w1, H, bays, feet):
    """A section of four-legged angle-iron tower standing up, w0 across at the foot and w1 at the top, cross-braced, with a
    ladder up one side; its foot ring spreads it on the deck."""
    a, b = w0 / 2, w1 / 2
    at = lambda z: a + (b - a) * z / H
    bar = lambda p, q, r=0.5: M.batch_hull([M.sphere(r, 8).translate(list(p)), M.sphere(r, 8).translate(list(q))])
    m = [ext_z(rrect(-a - 1.0, -a - 1.0, a + 1.0, a + 1.0, 0.4) - rrect(-a + 1.0, -a + 1.0, a - 1.0, a - 1.0, 0.3), 0, 0.8)]
    for sx in both:
        for sy in both:
            m.append(M.batch_hull([box([min(sx * a, sx * (a - 1.5)), min(sy * a, sy * (a - 1.5)), 0], [max(sx * a, sx * (a - 1.5)), max(sy * a, sy * (a - 1.5)), 0.01]), box([min(sx * b, sx * (b - 1.5)), min(sy * b, sy * (b - 1.5)), H - 0.01], [max(sx * b, sx * (b - 1.5)), max(sy * b, sy * (b - 1.5)), H])])
                     - M.batch_hull([box([min(0, sx * (a - 0.62)), min(0, sy * (a - 0.62)), -0.1], [max(0, sx * (a - 0.62)), max(0, sy * (a - 0.62)), 0.0]), box([min(0, sx * (b - 0.62)), min(0, sy * (b - 0.62)), H], [max(0, sx * (b - 0.62)), max(0, sy * (b - 0.62)), H + 0.1])]))
    zs = [0.4]
    k = H / bays
    zs = [0.4 + (H - 1.2) * i / bays for i in range(bays + 1)]
    for lo, hi in zip(zs, zs[1:]):
        p, q = at(lo) - 0.4, at(hi) - 0.4
        for j in range(4):
            cross = [bar((-p, -p, lo), (q, -q, hi)), bar((p, -p, lo), (-q, -q, hi))]
            mid = (lo + hi) / 2
            cross.append(M.cylinder(0.9, 0.8, 0.8, 12).rotate([90, 0, 0]).translate([0, -at(mid) + 0.8, mid + 0.2]) ^ box([-9, -99, mid - 0.25], [9, 99, 99]))
            girt = M.hull_points([(x, y, z) for x in (-q, q) for y, z in ((-q - 0.4, hi + 0.42), (-q + 0.5, hi + 0.42), (-q - 0.4, hi - 0.25), (-q + 0.5, hi - 0.25))])
            knee = [M.hull_points([(s * x, y, z) for y in (-q - 0.3, -q + 0.3) for x, z in ((q, hi - 0.6 * q), (q, hi), (q - 0.6 * q, hi))]) for s in both]
            m.append(union(cross + [girt] + knee).rotate([0, 0, 90 * j]))
    lad = []
    for s in both:
        lad.append(M.hull_points([(s * 1.1 + dx, y, z) for dx in (-0.4, 0.4) for y, z in ((-a - 0.75, 0), (-a + 0.1, 0), (-b - 0.75, H), (-b + 0.1, H))]))
    for z in np.arange(1.9, H - 0.6, 1.5):
        lad.append(box([-1.2, -at(z) - 0.6, z], [1.2, -at(z) - 0.05, z + 0.42]))
    m += lad
    return union(m) ^ box([-40, -40, 0], [40, 40, H])


@solid
def tower_base():
    """The tower's bottom section."""
    return _tower(15.0, 11.6, 25.0, 3, True)


@solid
def tower_top():
    """The next section up, with its square platform for the oiler."""
    m = [_tower(11.4, 8.4, 24.0, 3, False)]
    pl = [ext_z(rrect(-6.2, -6.2, 6.2, 6.2, 0.2), 24.6, 25.4) - union([box([-9, y, 25.1], [9, y + 0.24, 30]) for y in np.arange(-5.2, 6.0, 1.45)]) - box([-1.5, -5.6, 0], [1.5, -2.8, 40])]
    pl.append(M.batch_hull([ext_z(rrect(-4.2, -4.2, 4.2, 4.2, 0.2), 22.6, 22.61), ext_z(rrect(-6.2, -6.2, 6.2, 6.2, 0.2), 24.6, 24.7)]) - M.batch_hull([ext_z(rrect(-3.0, -3.0, 3.0, 3.0, 0.2), 22.0, 22.6), ext_z(rrect(-1.2, -1.2, 1.2, 1.2, 0.2), 24.4, 24.41)]) - box([-1.5, -5.6, 0], [1.5, -2.8, 40]))
    return union(m + pl)


@solid
def stave_tank():
    """The stock tank, 7 ft across: staves, five hoops with their lugs, outlet valve and gauge board on a cribbed base;
    then the boarded cone roof, its hatch and ball."""
    h = WT_Z
    R = 11.6
    m = [box([-12.6, -12.6, 0], [12.6, 12.6, 0.8])] + [box([-12.6, y - 1.0, 0], [12.6, y + 1.0, 2.4]) for y in np.linspace(-11.2, 11.2, 7)]
    st = M.cylinder(h - 2.2, R, R, 144).translate([0, 0, 2.2]) - union([box([R - 0.26, -0.12, 0], [R + 1, 0.12, 50]).rotate([0, 0, 7.5 * k]) for k in range(48)])
    m.append(st)
    for i, z in enumerate((3.4, 5.9, 8.8, 12.2, 16.0)):
        m.append(M.batch_hull([M.cylinder(0.01, R, R, 96).translate([0, 0, z - 0.3]), M.cylinder(0.5, R + 0.38, R + 0.38, 96).translate([0, 0, z]), M.cylinder(0.01, R, R, 96).translate([0, 0, z + 0.8])]))
        a = 250 + 33 * i
        m.append(M.hull(union([ball(*polar(R + 0.2, a - 4), z + 0.25, 0.5, 10), ball(*polar(R + 0.2, a + 4), z + 0.25, 0.5, 10)])))
    c = (0.0, -R)
    m += [cyl_y(-R - 1.8, -R + 0.2, 6.0 * 0, 3.6, 0.0 + 0.9, 22).translate([5.0, 1.2, 0.6]), M.hull_points([(5.0 + x, y, q) for x in (-0.7, 0.7) for y, q in ((-R + 1.4, 2.3), (-R - 0.6, 2.3), (-R - 0.6, 3.6), (-R + 1.4, 3.6))]), rev_z([(0, 4.6), (0.5, 4.6), (0.5, 5.8), (1.1, 6.3), (1.1, 6.7), (0, 6.8)], 20).translate([5.0, -R - 0.2, 0])]
    m.append(M.hull_points([(-5.4 + x, y, q) for x in (-0.8, 0.8) for y, q in ((-R + 2.2, 3.0), (-R + 0.9, 3.0), (-R + 0.9, h - 1.8), (-R + 2.2, h - 1.8))]))
    m += [box([-6.1, -R + 0.55, q], [-5.4 + (0.5 if i % 2 else 0.1), -R + 1.1, q + 0.42]) for i, q in enumerate(np.arange(4.0, h - 2.4, 1.15))]
    m.append(M.batch_hull([M.cylinder(0.01, R, R, 96).translate([0, 0, h - 1.5]), M.cylinder(0.6, R + 0.9, R + 0.9, 96).translate([0, 0, h - 0.6])]))
    z = h - 0.02
    cone = lambda e: rev_z([(0, z), (R + 1.5 + e, z), (R + 1.5 + e, z + 0.5), (1.0, z + 8.2 + e), (0, z + 8.2 + e)], 96)
    m[-1] = M.batch_hull([M.cylinder(0.01, R, R, 96).translate([0, 0, h - 2.1]), M.cylinder(0.4, R + 1.5, R + 1.5, 96).translate([0, 0, h - 0.4])])
    m += [cone(0.0), (cone(0.42) - cone(-0.5)) ^ union([box([1.0, -0.42, 0], [30, 0.42, 60]).rotate([0, 0, 15 * k]) for k in range(24)])]
    m.append(rev_z([(0, z + 7.4), (1.9, z + 7.4), (1.5, z + 8.4), (0.9, z + 8.8), (0.9, z + 9.2), (1.35, z + 10.1), (1.0, z + 11.0), (0.25, z + 12.2), (0, z + 12.2)], 28))
    m.append(M.hull_points([(x, y, q) for x in (-2.0, 2.0) for y, q in ((-8.4, z + 1.0), (-8.4, z + 3.4), (-4.4, z + 5.9), (-4.4, z + 3.0))]) + box([-1.5, -8.8, z + 1.7], [1.5, -8.2, z + 2.8]) + M.hull_points([(x, y, q) for x in (-0.3, 0.3) for y, q in ((-9.1, z + 2.4), (-8.5, z + 1.8), (-8.5, z + 2.6), (-9.1, z + 2.6))]))
    return union(m)


@solid
def pump_skid():
    """The well goods: the hand pump with its curled handle and spout, a stack of threaded pipe, and the crate of fittings."""
    z = PS_Z
    m = [_plank_skid(31.0, 12.0, z, plank=2.6)]
    x0 = -11.0                                                                   # the pump
    m += [rev_z([(0, z - 0.01), (2.7, z - 0.01), (2.7, z + 0.6), (1.7, z + 1.4), (1.35, z + 2.4), (1.35, z + 7.6), (2.1, z + 8.6), (2.3, z + 9.2), (2.3, z + 11.6), (1.9, z + 12.2), (1.2, z + 12.8), (0.6, z + 13.2), (0.6, z + 15.2), (0, z + 15.2)], 40).translate([x0, 0, 0])]
    m += [bolt_z(x0 + p[0], p[1], z + 0.55, 0.4, 0.4) for p in (polar(2.15, 45 + 90 * k) for k in range(4))] + [rev_z([(0, z + q), (1.62, z + q), (1.62, z + q + 0.42), (0, z + q + 0.42)], 32).translate([x0, 0, 0]) for q in (3.2, 6.6)]
    m += [chain([(x0 - 1.4, 0, z + 8.4, 0.95), (x0 - 3.0, 0, z + 9.6, 0.95), (x0 - 4.2, 0, z + 9.9, 1.0)], 20), chain([(x0 - 4.2, 0, z + 9.4, 0.9), (x0 - 4.4, 0, z + 9.0, 0.8)], 16), M.hull_points([(x, y, q) for y in (-0.42, 0.42) for x, q in ((x0 - 1.2, z + 5.4), (x0 - 1.2, z + 8.8), (x0 - 4.9, z + 9.0), (x0 - 3.8, z + 8.4))])]
    H = smooth([(x0 + 0.2, z + 14.6), (x0 + 2.6, z + 14.2), (x0 + 4.4, z + 11.4), (x0 + 4.9, z + 7.4), (x0 + 4.4, z + 3.4), (x0 + 5.4, z + 0.8)], 6)
    m += [along_y(stroke(H, 1.1), -0.55, 0.55), M.hull_points([(x, y, q) for y in (-0.42, 0.42) for x, q in ((x0 + 2.0, z + 9.6), (x0 + 2.0, z + 12.2), (x0 + 4.0, z + 11.8), (x0 + 4.3, z + 11.2))])]
    m += [box([x0 + 4.2, -1.4, z - 0.01], [x0 + 6.6, 1.4, z + 0.9])]
    # pipe
    r = 0.95
    for row in range(4):
        for i in range(5 - row):
            y, q = -4.6 + (i + row / 2) * 2 * r * 1.02, z + r * 0.86 + row * r * 1.70
            x1 = 14.6 - 0.5 * ((i + row) % 3)
            m.append((cyl_x(-3.4, x1, y, q, r, 22) + cyl_x(-3.4, -2.4, y, q, r + 0.0, 22)) - cyl_x(x1 - 0.9, 20, y, q, 0.55, 16) - cyl_x(-9, -2.5, y, q, 0.55, 16))
    m += [box([x, -5.8, z - 0.01], [x + 1.3, -4.9, z + 1.6]) for x in (0.0, 10.4)] + [M.hull_points([(x + dx, y, q) for dx in (0, 1.3) for y, q in ((5.0, z - 0.01), (3.4, z - 0.01), (3.4, z + 0.9), (4.4, z + 0.9))]) for x in (0.0, 10.4)]
    band = CS.hull(cs_union([circle((-4.6, z + 0.82), r + 0.28, 24), circle((-4.6 + 8 * r * 1.02, z + 0.82), r + 0.28, 24), circle((-4.6 + 1.5 * 2 * r * 1.02, z + 0.82 + 3 * r * 1.7), r + 0.28, 24), circle((-4.6 + 2.5 * 2 * r * 1.02, z + 0.82 + 3 * r * 1.7), r + 0.28, 24)]))
    m += [along_x(band - band.offset(-0.75, JoinType.Round), x, x + 0.8) ^ box([-99, -99, z - 0.01], [99, 99, 99]) for x in (2.0, 8.6)]
    return union(m)


def scene_windmill():
    L = ft(40.0)
    s = F._car(L, "car_oxide")
    zd = F.deck()
    x = 3.6
    _place(s, stave_tank(), "Caramel", (WT_Z, "Red"), x + 13.0, zd)
    x += 26.2 + 3.4
    _place(s, tower_base(), "Silver", None, x + 8.5, zd)
    x += 17.0 + 3.0
    _place(s, tower_top(), "Silver", None, x + 6.7, zd)
    x += 13.4 + 3.4
    _place(s, wheel_rack(), "Cocoa Brown", None, x + 16.0, zd)
    F._put(s, "Silver", wind_wheel().rotate([90, 0, 0]).translate([x + 16.0, 1.1, zd + WR_Z + 0.9 + WH_R + 0.1]))
    x += 32.0 + 3.4
    _place(s, vane_head(), "Cocoa Brown", (VN_Z, "Red"), x + 15.5, zd, y=6.6)
    _place(s, pump_skid(), "Cocoa Brown", (PS_Z, "Iron Gray Metallic"), x + 15.5, zd, y=-6.6)
    return s


SCENES = {"zoo": scene_zoo, "windmill": scene_windmill}
