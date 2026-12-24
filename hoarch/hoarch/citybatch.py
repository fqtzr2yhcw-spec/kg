"""The city and factory batch, buildings 115 on (the plan is BUILDINGS_BATCH_CITY.md, the reviewed
volume studies are in hoarch/massing). This module holds each building's own pieces (wall
skins, foundations, cornice ornaments and brackets, windows, doors, roofs and towers) and
registers its ornaments on import. Nothing in one building's section is shared with another
building: every registered name carries the building's prefix (tb = the Tannenbrook).
"""
import math

import numpy as np
from manifold3d import JoinType, Manifold as M

from .core import RIB, SLOT, box, circle, cs_union, frame, poly, rect, slab, sweep_ring, union
from .ornament import bezier, chamfer_box, ext, oval, stroke, volute
from . import cornice as CO, openings as O, trimwork as TW
from .colonial import _st
from .colonial4 import _glazed
from .storefront import text_cs

MIT = JoinType.Miter
RND = JoinType.Round
UWV = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])       # (u, w, v) -> (u, v, w)


# ================================================================== the Tannenbrook (building 116)
# After the American Brewery, Gay Street, Baltimore (1887, HAER MD-25): a tower brewery, the
# brewhouse a tall brick block under three wooden towers, a nearly windowless stock house for
# the lagering beer beside it. Every ornament is the brewer's: barley ears, hop cones on their
# bines, grains of malt, staves and hoops, the fir trees and the brook of the name.

def dogtooth_rows(region, rows, h=0.8, pitch=1.6, d=0.5):
    """Courses of bricks set cornerwise at the heights ``rows``: blunt teeth, their edges upright."""
    u0, _, u1, _ = region.bounds()
    if not rows:
        return M()
    teeth = cs_union([poly([(u - 0.55, 0.0), (u + 0.55, 0.0), (u + 0.2, d), (u - 0.2, d)]) for u in np.arange(u0 - pitch, u1 + pitch, pitch)])
    one = M.extrude(teeth, h).transform(UWV)
    return union([one.translate([0, v, 0]) for v in rows]) ^ M.extrude(region, d + 0.1)


def brick_tb(region, datum=0.0, d=0.25, every=6):
    """The Tannenbrook's walls: pressed brick in running bond, every sixth course a dog-tooth
    course (the bricks set cornerwise, their points standing out of the wall)."""
    if region.is_empty():
        return M()
    u0, v0, u1, v1 = region.bounds()
    bh, bl = 0.8, 2.4
    cells, rows = [], []
    for k in range(math.floor((v0 - datum) / bh) - 1, int((v1 - datum) / bh) + 2):
        v = datum + k * bh
        if k % every == every - 1:
            rows.append(v)
            continue
        u = math.floor((u0 - bl) / bl) * bl + (k % 2) * bl / 2
        while u < u1:
            cells.append(rect(u + SLOT / 2, v, u + bl - SLOT / 2, v + bh - 0.2))
            u += bl
    return union([M.extrude(cs_union(cells) ^ region, d), M.extrude(region, 0.04), dogtooth_rows(region, rows)])


def pier_tb(u0, u1, v0, v1, d=0.8, datum=0.0, e0=0.0, e1=0.0, every=6):
    """A brick corner pier standing ``d`` proud: banded, a channel at every dog-tooth course.
    ``e0``/``e1`` run it on past its ends (round a corner)."""
    a, b = u0 - e0, u1 + e1
    body = ext(rect(a, v0, b, v1), -0.05, d - 0.3)
    out = [body]
    bh = 0.8 * every
    k = math.floor((v0 - datum) / bh) - 1
    while datum + k * bh < v1:
        lo, hi = max(v0, datum + k * bh), min(v1, datum + (k + 1) * bh - 0.8)
        if hi - lo > 0.7:
            out.append(M.hull_points([(u, v, w) for u in (a, b) for (v, w) in ((lo, 0.0), (hi, 0.0), (hi - 0.2, d), (lo + 0.4, d))]))
        k += 1
    return union(out)


def watertable_tb(region, h=8.0, d=0.9, seed=0):
    """The stone foot of the ground floor (in the first floor's own part, below its change of
    filament at ``h``): two courses of long rock-cut blocks with drafted edges."""
    rng = np.random.default_rng(116 + seed)
    u0, v0, u1, v1 = region.bounds()
    out = [ext(region ^ rect(u0 - 1, -1, u1 + 1, h), -0.05, d - 0.45)]
    for k in range(2):
        a, b = k * h / 2 + (0.0 if k == 0 else 0.2), (k + 1) * h / 2 - 0.2
        u = u0 - rng.uniform(0, 6)
        while u < u1:
            L = rng.uniform(6.5, 10.0)
            out.append(chamfer_box(u + 0.25, a, u + L - 0.25, b, 0.0, d, c=0.4))
            u += L
    return union(out) ^ M.extrude(region, 3.0).translate([0, 0, -1.0])


def blind_tb(L, v0, v1, centres, hw, d=1.2, e0=0.0, e1=0.0, vtop=None):
    """The stock house's blind arcade: a skin of brick ``d`` thick over a facade ``L`` long from
    v0 to ``vtop``, open in tall round-headed recesses (half width ``hw``) at ``centres``, their
    heads turned in two rings of gauged brick with a keystone, an impost string between them.
    Every arch's soffit is stepped back at 45 degrees, so it prints upright."""
    vtop = v1 + 4.0 if vtop is None else vtop
    vs = v1 - hw
    full = rect(-e0, 0.0, L + e1, vtop)

    def hole(c, g=0.0):
        r = hw + g
        return poly([(c - r, v0 - g), (c + r, v0 - g)] + [(c + r * math.cos(a), vs + r * math.sin(a)) for a in np.linspace(0, math.pi, 33)])
    skin = full - cs_union([hole(c) for c in centres])
    out = [_st(skin, 0.0, d), ext(rect(-e0, 0.0, L + e1, d + 0.4), 0.0, d)]       # (its foot stands on the plate, so no step there)
    bricks = brick_tb(skin - cs_union([hole(c, 3.4) - rect(-999, -999, 999, vs) for c in centres]))
    out.append(bricks.translate([0, 0, d - 0.02]))
    ring, vous, strings = [], [], []
    for c in centres:
        for r0, r1, n, ph in ((hw + 1.05, hw + 2.15, 23, 0.0), (hw + 2.25, hw + 3.35, 25, 0.0)):
            for a in np.linspace(0.0, math.pi, n + 1)[:-1]:
                a2 = a + math.pi / n
                g = 0.25
                pts = [(r0, a), (r1, a), (r1, a2), (r0, a2)]
                q = poly([(c + r * math.cos(t), vs + r * math.sin(t)) for r, t in pts]).offset(-g, MIT, 4.0)
                vous.append(q)
        ring.append(poly([(c - 1.0, v1 + 1.05), (c + 1.0, v1 + 1.05), (c + 1.4, v1 + 3.9), (c - 1.4, v1 + 3.9)]))
    top = skin
    for j in range(1, int(round(d / 0.2))):
        top = top ^ skin.translate((0.0, 0.2 * j))                # where the skin's last layer stands
    out.append(ext(cs_union(vous) ^ top, d - 0.05, d + 0.3))
    out.append(_st(cs_union(ring) ^ top, d, 0.8))
    es = [-e0] + sorted(x for c in centres for x in (c - hw, c + hw)) + [L + e1]
    for a, b in zip(es[0::2], es[1::2]):
        if b - a > 1.0:
            strings.append(chamfer_box(a, vs - 1.6, b, vs + 0.0, d - 0.05, 0.65, c=0.25, square=("u0", "u1"), bottom=0.6))
            strings.append(chamfer_box(a, v0 - 1.4, b, v0 + 0.0, d - 0.05, 0.45, c=0.2, square=("u0", "u1"), bottom=0.4))
    return union(out + strings)


def foundation_tbsetts(reg, seed=0):
    """The brewery's footing: one course of long granite blocks, their faces pitched, a drafted cap."""
    rng = np.random.default_rng(seed + 1887)
    u0, v0, u1, v1 = reg.bounds()
    out = [M.extrude(reg, 0.35)]
    u = u0 - rng.uniform(0, 5)
    while u < u1:
        L = rng.uniform(7.0, 11.0)
        out.append(chamfer_box(u + 0.25, v0, u + L - 0.25, v1 - 1.0, 0.0, 0.8, c=0.4, square=("v0",)))
        u += L
    out.append(chamfer_box(u0, v1 - 1.0, u1, v1, 0.0, 0.7, c=0.3, square=("u0", "u1"), bottom=0.6))
    return union(out) ^ M.extrude(reg, 3.0)


TW.FOUNDATION_EXTRA.update(tbsetts=foundation_tbsetts)


# ---- the brewer's plants, as outlines
def grain(c, L=1.5, wd=0.75, ang=0.0, seg=7):
    """A grain of barley: a pointed oval."""
    ca, sa = math.cos(ang), math.sin(ang)
    s = np.linspace(-1, 1, seg)
    pts = [(x * L / 2, wd / 2 * (1 - x * x) ** 0.8) for x in s] + [(x * L / 2, -wd / 2 * (1 - x * x) ** 0.8) for x in s[::-1][1:-1]]
    return poly([(c[0] + x * ca - y * sa, c[1] + x * sa + y * ca) for x, y in pts])


def barley(c, h, ang=math.pi / 2, k=3, wd=2.2):
    """An ear of barley ``h`` long from its foot ``c``, ``wd`` across: (silhouette, grains). Two
    ranks of grains set like a chevron up the stalk, one at the tip, three awns fanning out."""
    st = 0.2 * h
    ear = 0.52 * h
    ca, sa = math.cos(ang), math.sin(ang)

    def at(x, y):                                    # x along the ear, y across it
        return (c[0] + x * ca - y * sa, c[1] + x * sa + y * ca)
    p = ear / k
    gr = []
    for i in range(k):
        for sg in (-1, 1):
            a = 0.66
            L = wd * 0.5 / math.sin(a) * 1.02
            y0 = 0.12 + L / 2 * math.sin(a)
            gr.append(grain(at(st + p * (i + 0.35), sg * y0), L, max(0.55, p * 0.74), ang + sg * a))
    tip = st + ear
    gr.append(grain(at(tip + 0.1, 0.0), p * 1.5, max(0.55, p * 0.7), ang))
    sil = [stroke([at(0, 0), at(tip, 0)], 0.7)]
    for da in (-0.36, 0.0, 0.36):
        r = h - st - ear * 0.7
        sil.append(stroke([at(st + ear * 0.7, 0), at(st + ear * 0.7 + r * math.cos(da), r * math.sin(da))], 0.5))
    g = cs_union(gr)
    return cs_union(sil) + g.offset(0.2, RND).offset(-0.05, RND), g


def _two(low, d1, top, d2, b, clip):
    """Two flat reliefs, one on the other, for an upright face: ``top`` is kept to where the last
    layer of ``low`` stands (each layer's foot steps up 0.2), so nothing floats."""
    low = low ^ clip
    base, j = low, 1
    while j * 0.2 < d1 - 1e-6:
        base = base ^ low.translate((0.0, 0.2 * j))
        j += 1
    return [_st(low, b, d1), _st(top ^ clip ^ base, b + d1, d2)]


def hopcone(c, wd=2.0, h=2.8, rows=3):
    """A hop cone hanging from ``c`` (its top): (outline, bracts). Overlapping pointed bracts in
    ``rows`` tiers drawing in to a tip."""
    x, y = c
    sil = []
    for i in range(rows):
        f = i / rows
        hw = wd / 2 * (0.78 if i == 0 else 1.0 - 0.75 * f * f)
        yb = y - h * (i + 1) / rows - (0.1 if i < rows - 1 else 0.0)
        yt = y - h * max(0.0, i - 0.15) / rows
        n = 2 if i < rows - 1 else 1
        for j in range(n):
            xa, xb = x - hw + 2 * hw * j / n, x - hw + 2 * hw * (j + 1) / n
            xm = (xa + xb) / 2 + (0.12 * (1 if j else -1) if n == 2 else 0.0)
            sil.append(poly([(xa, yt - h * 0.05), (x - hw * 0.7 if j == 0 else xa, yt), (x + hw * 0.7 if j == n - 1 else xb, yt),
                             (xb, yt - h * 0.05), (xb, yb + h / rows * 0.4), (xm, yb), (xa, yb + h / rows * 0.4)]))
    body = cs_union(sil)
    tiers = []
    for i in range(1, rows):
        yy = y - h * i / rows
        tiers.append(stroke([(x - wd * 0.5, yy + 0.25), (x - wd * 0.24, yy - 0.12), (x, yy + 0.22), (x + wd * 0.24, yy - 0.12), (x + wd * 0.5, yy + 0.25)], 0.3))
    return body, body.offset(-0.18, MIT, 4.0) - cs_union(tiers) if tiers else body.offset(-0.2, MIT, 4.0)


def hopleaf(c, r=1.3, ang=math.pi / 2):
    """A hop leaf: three pointed lobes from its stalk at ``c``, the middle one along ``ang``."""
    out = [circle(c, 0.4, 10)]
    for da, f in ((0.0, 1.0), (0.95, 0.78), (-0.95, 0.78)):
        a = ang + da
        L = r * 1.6 * f
        out.append(grain((c[0] + L / 2 * math.cos(a), c[1] + L / 2 * math.sin(a)), L, r * 0.72 * f, a))
    return cs_union(out)


def fir(c, h, wd):
    """A fir tree standing on ``c``: three tiers of drooping boughs on a stem."""
    x, y = c
    out = [rect(x - 0.3, y, x + 0.3, y + h * 0.3)]
    for i in range(3):
        a = y + h * (0.14 + 0.25 * i)
        t = y + h * min(1.0, 0.14 + 0.25 * i + 0.42)
        hw = wd / 2 * (1.0 - 0.24 * i)
        out.append(poly([(x - hw, a), (x, a + 0.12 * h), (x + hw, a), (x + 0.2, t), (x - 0.2, t)]))
    return cs_union(out)


# ---- the cornices' ornaments (each upright relief stepped back underneath)
def _clip(L, h):
    return rect(0.15, 0.05, L - 0.15, h - 0.05)


def _spread(L, pitch, margin=1.2):
    """Centres of a row about ``pitch`` apart that fills the edge from margin to margin."""
    n = max(1, int(round((L - 2 * margin) / pitch)))
    if L < pitch:
        return [L / 2] if L > 2.4 else []
    p = (L - 2 * margin) / n
    return [margin + p * (i + 0.5) for i in range(n)]


def frieze_tbbarley(L, h, b, pitch, margin, pair, half):
    """The main cornice's gold band: ears of barley standing in a row, a blade between each two."""
    lo, hi = [], []
    v0 = 0.5
    us = _spread(L, 3.6, 0.4)
    for u in us:
        s, g = barley((u, v0), h - 0.9, wd=2.3)
        lo.append(s)
        hi.append(g)
    for u, u2 in zip(us[:-1], us[1:]):
        m_ = (u + u2) / 2 - 0.1
        lo.append(stroke(bezier((m_, v0), (m_, v0 + 1.4), (m_ - 0.2, v0 + 2.4), (m_ + 0.5, v0 + 3.3)), 0.55))
    k = _clip(L, h)
    return _two(cs_union(lo), 0.4, cs_union(hi), 0.4, b, k), []


def frieze_tbfirs(L, h, b, pitch, margin, pair, half):
    """The name: a row of fir trees, tall and short by turns, standing over the brook (two
    running ripples)."""
    k = _clip(L, h)
    trees = [fir((u, 1.0), (h - 1.4) * (1.0 if i % 2 == 0 else 0.74), 2.3 if i % 2 == 0 else 1.9) for i, u in enumerate(_spread(L, 2.7, 0.4))]
    s = np.arange(0.2, L, 0.25)
    wave = stroke([(x, 0.72 + 0.16 * math.sin(2 * math.pi * x / 2.7)) for x in s], 0.5) if len(s) > 2 else rect(0, 0, 0, 0)
    return [_st(cs_union(trees) ^ k, b, 0.5), _st(wave ^ k, b, 0.5)], []


def frieze_tbbine(L, h, b, pitch, margin, pair, half):
    """A hop bine: one stem winding the length of the band, a cone hanging in every crest, a
    three-lobed leaf standing in every hollow."""
    k = _clip(L, h)
    P = 7.0
    n = max(1, int(round((L - 1.0) / P)))
    P = (L - 1.0) / n if L > 4 else P
    vm, amp = h / 2, h * 0.27
    s = np.arange(0.5, L - 0.4, 0.25)
    if len(s) < 3:
        return [], []
    stem = stroke([(x, vm + amp * math.cos(2 * math.pi * (x - 0.5) / P)) for x in s], 0.55)
    low, top = [stem], []
    for i in range(n + 1):
        u = 0.5 + P * i
        c, br = hopcone((u, vm + amp - 0.1), 1.9, h * 0.62)
        low.append(c)
        top.append(br)
        if i < n:
            low.append(hopleaf((u + P / 2, vm - amp + 0.1), 1.35))
    return _two(cs_union(low), 0.4, cs_union(top), 0.4, b, k), []


def frieze_tbshovels(L, h, b, pitch, margin, pair, half):
    """The stock house: a malt shovel crossed with a mash fork in every panel, between blocks."""
    k = _clip(L, h)
    low, top = [], []
    us = _spread(L, 8.4, 0.6)
    for u in us:
        for sg in (-1, 1):
            a = (u - sg * 2.7, 0.75)
            q = (u + sg * 2.7, h - 0.9)
            d = np.array([q[0] - a[0], q[1] - a[1]])
            d = d / np.linalg.norm(d)
            nrm = np.array([-d[1], d[0]])
            (low if sg > 0 else top).append(stroke([a, q], 0.55))
            e = np.array(q)
            if sg > 0:                                # the shovel: a square blade
                blade = poly([tuple(e - d * 1.7 - nrm * 0.75), tuple(e - nrm * 0.95), tuple(e + nrm * 0.95), tuple(e - d * 1.7 + nrm * 0.75)])
                low.append(blade)
            else:                                     # the fork: a ring on the shaft's end
                c = tuple(e - d * 0.8)
                top.append(circle(c, 1.05, 16) - circle(c, 0.45, 10) ^ rect(-1e3, -1e3, 1e3, 1e3))
    p = us[1] - us[0] if len(us) > 1 else 8.4
    for i in range(len(us) + 1 if us else 0):
        u = us[0] - p / 2 + p * i
        low.append(rect(u - 0.5, 0.5, u + 0.5, h - 0.5))
        top.append(rect(u - 0.3, 1.1, u + 0.3, h - 1.1))
    return [_st(cs_union(low) ^ k, b, 0.45), _st(cs_union(top) ^ k, b, 0.75)], []


def frieze_tbicicle(L, h, b, pitch, margin, pair, half):
    """The stock house's eave: a brick corbel table whose pendants run down like icicles, long,
    short, middling (the ice stood behind these walls)."""
    k = rect(0.0, 0.05, L, h - 0.05)
    lens = (0.95, 0.5, 0.75, 0.42)
    a = [rect(0.0, h - 1.0, L, h)]
    c = []
    for i, u in enumerate(np.arange(1.0, L, 1.6)):
        ln = (h - 1.0) * lens[i % 4]
        a.append(poly([(u - 0.55, h - 0.9), (u + 0.55, h - 0.9), (u + 0.42, h - 1.0 - ln * 0.55), (u + 0.25, h - 1.0 - ln), (u - 0.25, h - 1.0 - ln),
                       (u - 0.42, h - 1.0 - ln * 0.55)]))
        c.append(rect(u - 0.4, h - 1.5, u + 0.4, h - 0.6))
    return _two(cs_union(a), 0.6, cs_union(c), 0.2, b, k), []


def frieze_tbdrops(L, h, b, pitch, margin, pair, half):
    """The malt tower's eave: big hop cones hung in threes from a looped bine, in gold."""
    k = _clip(L, h)
    low, top = [], []
    us = _spread(L, 6.0, 0.6)
    for u in us:
        low.append(stroke([(u + x, h - 0.75 - 0.55 * (1 - (x / 3.0) ** 2)) for x in np.linspace(-3.0, 3.0, 13)], 0.55))
        for du, hh in ((-1.75, 0.55), (0.0, 0.74), (1.75, 0.55)):
            c, br = hopcone((u + du, h - 0.9 - (0.35 if du == 0 else 0.0)), 1.6, h * hh)
            low.append(c)
            top.append(br)
    return _two(cs_union(low), 0.4, cs_union(top), 0.4, b, k), []


CO.FRIEZE_EXTRA.update(tbbarley=frieze_tbbarley, tbfirs=frieze_tbfirs, tbbine=frieze_tbbine, tbshovels=frieze_tbshovels,
                        tbicicle=frieze_tbicicle, tbdrops=frieze_tbdrops)


def course_tbhops(L, h, b, pitch, margin, p):
    """Hop cones hung in a close row from a bead."""
    k = _clip(L, h)
    low, top = [rect(0.15, h - 0.65, L - 0.15, h - 0.05)], []
    for u in _spread(L, 2.3, 0.4):
        c, br = hopcone((u, h - 0.5), 1.75, h - 0.6, rows=2)
        low.append(c)
        top.append(br)
    return _two(cs_union(low), 0.4, cs_union(top), 0.2, b, k)


def course_tbmalt(L, h, b, pitch, margin, p):
    """Grains of malt laid aslant one after another, each with its crease."""
    k = _clip(L, h)
    g, cr = [], []
    for u in _spread(L, 1.75, 0.3):
        g.append(grain((u, h / 2), h * 1.12, 1.15, 1.05))
        cr.append(grain((u, h / 2), h * 0.7, 0.55, 1.05))
    return _two(cs_union(g), 0.4, cs_union(cr), 0.2, b, k)


def course_tbstep(L, h, b, pitch, margin, p):
    """A brick course of little stepped pyramids standing on their points, three bricks wide."""
    k = rect(0.0, 0.0, L, h)
    s = h / 4
    out = []
    for i, w_ in enumerate((0.6, 1.5, 2.4, 9.0)):
        rows = [rect(u - w_ / 2, h - s * (4 - i), u + w_ / 2, h - s * (3 - i)) for u in _spread(L, 2.9, 0.2)] if w_ < 5 else [rect(0.0, h - s, L, h)]
        out.append(_st(cs_union(rows) ^ k, b, 0.35 + 0.1 * i))
    return out


def course_tbbrook(L, h, b, pitch, margin, p):
    """The brook: three running ripples, one over another, out of step."""
    k = _clip(L, h)
    s = np.arange(0.1, L, 0.3)
    out = []
    n = max(1, int(h / 0.95))
    for j in range(n):
        v = 0.45 + (h - 0.9) * (j / max(1, n - 1))
        out.append(stroke([(x, v + 0.2 * math.sin(2 * math.pi * x / 3.4 + 2.1 * j)) for x in s], 0.5))
    return [_st(cs_union(out) ^ k, b, 0.45)]


def course_tbbraid(L, h, b, pitch, margin, p):
    """Ears of barley laid end to end along the band, the awns of each lying over the next."""
    k = _clip(L, h)
    lo, hi = [], []
    for u in _spread(L, 5.4, 0.2):
        s, g = barley((u - 2.7, h / 2), 6.2, ang=0.0, wd=h - 0.5)
        lo.append(s)
        hi.append(g)
    return _two(cs_union(lo), 0.4, cs_union(hi), 0.4, b, k)


CO.COURSE_EXTRA.update(tbhops=course_tbhops, tbmalt=course_tbmalt, tbstep=course_tbstep, tbbrook=course_tbbrook, tbbraid=course_tbbraid)


def bracket_tbstave(h, d, t):
    """A cask's stave stood up under the cornice (side profile): its belly swelling out, a hoop
    round it above and below the belly; solid."""
    pts = [(0.0, 0.0), (d, 0.0), (d, -0.5)]
    for s in np.linspace(0.0, 1.0, 15):
        x = d * (0.34 + 0.5 * math.sin(math.pi * (0.16 + 0.84 * (1 - s))) ** 0.9 * (1 - 0.25 * s))
        pts.append((x, -0.5 - (h - 0.5) * s))
    pts.append((0.0, -h))
    prof = poly(pts)
    hoops = cs_union([prof.offset(0.28, MIT, 4.0) ^ rect(0.0, -h * f - 0.35, d, -h * f + 0.35) for f in (0.34, 0.8)])
    return (prof + hoops) ^ rect(0.0, -h, d, 0.01)


def bracket_tbscoop(h, d, t):
    """A malt scoop (side profile): a round bowl under the soffit on a tapering handle; solid."""
    r = min(d / 2, h * 0.42)
    return cs_union([rect(0.0, -0.4, d, 0.0), circle((d - r, -0.3 - r * 0.9), r, 24) ^ rect(0, -h, d, 0.0), rect(0.0, -h * 0.72, d - r, 0.0),
                     poly([(0.0, -h * 0.5), (d * 0.62, -h * 0.5), (0.45, -h), (0.0, -h)])])


TW.BRACKET_EXTRA.update(tbstave=bracket_tbstave, tbscoop=bracket_tbscoop)


# ---- windows: every family its own opening, sash pattern and frame; one part each (a pair or a
# triple of lights shares one frame, tied at its sill and its springing)
def _round_op(w, h, seg=25):
    r = w / 2
    return poly([(-r, 0.0), (r, 0.0)] + [(r * math.cos(a), h - r + r * math.sin(a)) for a in np.linspace(0, math.pi, seg)[1:-1]])


def _flat_op(w, h, rise, seg=25, n=2.0):
    """An opening under a flattened (elliptical) head of the given rise."""
    r = w / 2
    return poly([(-r, 0.0), (r, 0.0)] + [(r * math.cos(a), h - rise + rise * math.sin(a)) for a in np.linspace(0, math.pi, seg)[1:-1]])


def _seg_op(w, h, rise, seg=17):
    r = (w * w / 4 + rise * rise) / (2 * rise)
    vc = h - r
    a0 = math.asin((w / 2) / r)
    return poly([(-w / 2, 0.0), (w / 2, 0.0)] + [(r * math.sin(a), vc + r * math.cos(a)) for a in np.linspace(a0, -a0, seg)])


def _us(n, pitch):
    return [(i - (n - 1) / 2) * pitch for i in range(n)]


def _many(cs, us):
    return cs_union([cs.translate((u, 0.0)) for u in us])


def _band(cs, a, b):
    """The flat band between two offsets of an outline (round corners)."""
    out = cs.offset(b, RND)
    return out - (cs.offset(a, RND) if a else cs)


def _above(v, top=999.0):
    return rect(-999.0, v, 999.0, top)


def _sashes(one, us, bars, lining=0.7):
    """The plug's solids for lights of outline ``one`` at ``us``: linings, glass, and ``bars``
    (a cross-section for one light) in front of the glass."""
    pl = O.PLUG
    out = []
    p1 = one.offset(-O.CLR, MIT, 4.0)
    g = p1.offset(-lining, MIT, 4.0)
    for u in us:
        out += _glazed([ext(p1.translate((u, 0)), -pl, -0.6)], g.translate((u, 0)), pl, (bars ^ g.offset(0.1, MIT, 4.0)).translate((u, 0)), p1.translate((u, 0)))
    return out


def _finish(one, us, sash, parts, top, bottom, land=None):
    op = _many(one, us)
    plug = op.offset(-O.CLR, MIT, 4.0)
    lining = [ext(op - op.offset(-RIB, MIT, 4.0), 0.0, O.CAS)]
    sp = O._one_piece(sash, lining + parts, op, plug, O.PLUG, top, bottom, land_extra=land)
    return sp


def _cone3(c, wd, h, w0, d, rows=3):
    """A hop cone in relief on a frame that prints face-up: its body and its bracts over it."""
    body, br = hopcone(c, wd, h, rows)
    return [ext(body, w0, w0 + d), ext(br, w0 + d - 0.01, w0 + d + 0.4)]


def window_tbmash(w=9.6, h=22.0, n=2, pitch=19.0):
    """The ground floor: round-headed lights, two over four panes, under an archivolt of barley
    grains laid like voussoirs between two fillets, a hop cone for the keystone; the impost
    string runs on between the pair, the sill stands on staves."""
    us = _us(n, pitch)
    one = _round_op(w, h)
    r, vs = w / 2, h - w / 2
    bars = cs_union([rect(-RIB / 2, -1, RIB / 2, vs + 0.2), rect(-r, vs - 0.3, r, vs + 0.4), rect(-r, vs * 0.5 - 0.3, r, vs * 0.5 + 0.3),
                     rect(-r, vs * 0.25 - RIB / 2, r, vs * 0.25 + RIB / 2), rect(-r, vs * 0.75 - RIB / 2, r, vs * 0.75 + RIB / 2),
                     stroke([(0, vs + 0.4), (0, h)], RIB)])
    sash = _sashes(one, us, bars)
    parts = []
    k = 11
    for u in us:
        ring = _band(one, 0.0, 2.3) ^ _above(vs)
        parts.append(ext(ring.translate((u, 0)), 0.0, 0.6))
        parts.append(ext(((_band(one, 0.0, 0.5) + _band(one, 1.85, 2.4)) ^ _above(vs)).translate((u, 0)), 0.0, 1.0))
        g = [grain((u + (r + 1.18) * math.cos(a), vs + (r + 1.18) * math.sin(a)), 1.5, 0.95, a + 0.5) for a in np.linspace(0.12, math.pi - 0.12, k + 4)]
        parts.append(ext(cs_union(g), 0.59, 1.2))
        parts += _cone3((u, h + 3.0), 2.9, 4.2, 0.0, 1.4)
        parts.append(ext((_band(one, 0.0, 0.9) ^ rect(-99, 0.0, 99, vs)).translate((u, 0)), 0.0, 0.6))
    X = us[-1] + r + 2.7
    op = _many(one, us).offset(0.02, MIT, 4.0)
    imp = rect(-X, vs - 1.5, X, vs) - op
    parts.append(ext(imp, 0.0, 0.9))
    parts.append(ext(rect(-X, vs - 0.6, X, vs) - op, 0.0, 1.3))
    parts.append(chamfer_box(-X, -1.4, X, 0.01, 0.0, 1.5, c=0.4))
    for u in us:
        for sg in (-1, 1):
            c = u + sg * (r - 0.4)
            parts.append(ext(poly([(c - 0.8, -1.39), (c + 0.8, -1.39), (c + 0.95, -2.2), (c + 0.55, -3.2), (c - 0.55, -3.2), (c - 0.95, -2.2)]), 0.0, 1.0))
    return _finish(one, us, sash, parts, h + 3.0, -3.2)


def window_tbkettle(w=9.6, h=20.6, n=2, pitch=19.0):
    """The second floor: lights under flat elliptical heads, margin panes round a big one, in an
    eared architrave; over each a swan-necked crest whose two sweeps roll into volutes either
    side of a hop leaf, under each an apron with a swag of hops."""
    us = _us(n, pitch)
    one = _flat_op(w, h, 2.8)
    r = w / 2
    g = one.offset(-0.85, MIT, 4.0)
    vm = h * 0.52
    bars = cs_union([_band(g.offset(-1.9, MIT, 4.0), 0.0, RIB) if False else (g.offset(-1.75, MIT, 4.0) - g.offset(-1.75 - RIB, MIT, 4.0)),
                     rect(-r, vm - 0.35, r, vm + 0.35)])
    sash = _sashes(one, us, bars)
    parts = []
    arch = _band(one, 0.0, 1.4) ^ _above(-0.01)
    ears = cs_union([poly([(sg * (r + 0.6), h - 4.4), (sg * (r + 2.1), h - 3.7), (sg * (r + 2.1), h - 1.7), (sg * (r + 0.6), h - 1.2)]) for sg in (-1, 1)])
    for u in us:
        parts.append(ext((arch + ears).translate((u, 0)), 0.0, 0.8))
        parts.append(ext((_band(one, 0.8, 1.4) ^ _above(-0.01)).translate((u, 0)), 0.0, 1.2))
        crest = []
        for sg in (-1, 1):
            sw = bezier((u + sg * (r + 1.9), h - 0.9), (u + sg * (r * 0.75), h - 0.6), (u + sg * (r * 0.62), h + 2.9), (u + sg * 1.45, h + 2.6))
            crest.append(stroke(sw, 0.95))
            crest.append(circle((u + sg * 1.5, h + 2.45), 0.85, 16))
            crest.append(circle((u + sg * (r + 1.7), h - 1.0), 0.8, 16))
        fill = poly([(u - r - 1.6, h - 1.4), (u - r * 0.8, h - 0.3), (u - 1.5, h + 2.4), (u + 1.5, h + 2.4), (u + r * 0.8, h - 0.3), (u + r + 1.6, h - 1.4)]) - one.translate((u, 0)).offset(0.02, MIT, 4.0)
        parts.append(ext(fill, 0.0, 0.8))
        parts.append(ext(cs_union(crest), 0.0, 1.4))
        parts.append(ext(hopleaf((u, h + 0.5), 1.75).offset(0.05, RND), 0.0, 1.8))
        ap = poly([(u - r - 0.8, -1.2), (u + r + 0.8, -1.2), (u + r * 0.7, -3.4), (u, -4.0), (u - r * 0.7, -3.4)])
        parts.append(ext(ap, 0.0, 0.5))
        sw = stroke([(u + x, -1.7 - 1.1 * (1 - (x / (r * 0.85)) ** 2)) for x in np.linspace(-r * 0.85, r * 0.85, 13)], 0.7)
        parts.append(ext(sw, 0.49, 0.9))
        for x in (-r * 0.45, 0.0, r * 0.45):
            parts.append(ext(circle((u + x, -1.75 - 1.1 * (1 - (x / (r * 0.85)) ** 2)), 0.65, 12), 0.49, 1.3))
    X = us[-1] + r + 1.9
    parts.append(chamfer_box(-X, -1.3, X, 0.01, 0.0, 1.5, c=0.4))
    return _finish(one, us, sash, parts, h + 3.4, -4.0)


def window_tbmalt(w=9.6, h=20.6, n=2, pitch=19.0):
    """The third floor: segmental-headed lights, three panes over one tall pair, joined under one
    flowing hood that rises over each light and dips between them (the brook again), a hop
    cone hanging in every dip and at both ends; a sill cut with malt grains."""
    us = _us(n, pitch)
    one = _seg_op(w, h, 1.7)
    r = w / 2
    vm = h * 0.6
    bars = cs_union([rect(-r, vm - 0.35, r, vm + 0.35), rect(-RIB / 2, -1, RIB / 2, vm)] + [rect(x - RIB / 2, vm, x + RIB / 2, h + 1) for x in (-r / 3 - 0.05, r / 3 + 0.05)])
    sash = _sashes(one, us, bars)
    parts = [ext((_band(one, 0.0, 1.0) ^ rect(-99, 0.0, 99, h - 1.6)).translate((u, 0)), 0.0, 0.8) for u in us]
    s = np.arange(us[0] - pitch / 2, us[-1] + pitch / 2 + 0.01, 0.4)

    def wave(x):
        return h + 0.1 + 1.55 * math.cos(2 * math.pi * (x - us[0]) / pitch)
    low = np.array([(x, wave(x)) for x in s])
    hood = stroke([(x, y + 0.75) for x, y in low], 1.5)
    head = cs_union([hood] + [(_band(one, 0.0, 1.6) ^ _above(h - 1.9)).translate((u, 0)) for u in us]) - _many(one, us).offset(0.02, MIT, 4.0)
    parts.append(ext(head, 0.0, 0.8))
    parts.append(ext(stroke([(x, y + 1.15) for x, y in low], 0.7), 0.0, 1.5))
    parts.append(ext(stroke([(x, y + 0.2) for x, y in low], 0.5) - _many(one, us).offset(0.02, MIT, 4.0), 0.0, 1.1))
    for u in [us[0] - pitch / 2] + [u + pitch / 2 for u in us]:
        parts.append(ext(circle((u, wave(u) + 0.6), 1.15, 18), 0.0, 1.6))
        parts += _cone3((u, wave(u) + 0.2), 2.3, 4.4, 0.0, 1.0)
    for u in us:
        parts.append(ext(poly([(u - 0.8, h - 0.4), (u + 0.8, h - 0.4), (u + 1.15, h + 2.6), (u - 1.15, h + 2.6)]), 0.0, 1.8))
    X = us[-1] + r + 1.6
    parts.append(ext(rect(-X, -1.6, X, 0.01), 0.0, 0.9))
    parts.append(ext(rect(-X, -0.55, X, 0.01), 0.0, 1.5))
    parts.append(ext(cs_union([grain((x, -1.12), 1.35, 0.7, 0.9) for x in np.arange(-X + 0.8, X - 0.5, 1.55)]), 0.89, 1.3))
    return _finish(one, us, sash, parts, h + 2.6, -4.0)


def window_tbhop(w=9.6, h=18.6, n=2, pitch=19.0, col=True):
    """The top floor: round-headed lights with a ringed eye in the head over two tall panes,
    between slim shafts with leaf capitals; a moulded arch over each, its hood ending in curled
    stems that meet between the lights under a hop leaf."""
    us = _us(n, pitch)
    one = _round_op(w, h)
    r, vs = w / 2, h - w / 2
    re_ = r * 0.46
    eye = circle((0.0, vs + r * 0.32), re_ + RIB / 2, 24) - circle((0.0, vs + r * 0.32), re_ - RIB / 2, 24)
    bars = cs_union([eye, rect(-r, vs - 0.75, r, vs - 0.15), rect(-RIB / 2, -1, RIB / 2, vs - 0.2)])
    sash = _sashes(one, us, bars)
    parts = []
    for u in us:
        parts.append(ext((_band(one, 0.0, 1.5) ^ _above(vs)).translate((u, 0)), 0.0, 0.8))
        parts.append(ext((_band(one, 0.9, 1.6) ^ _above(vs)).translate((u, 0)), 0.0, 1.4))
        for sg in (-1, 1):
            x = u + sg * (r + 0.75)
            parts.append(ext(rect(x - 0.6, 0.0, x + 0.6, vs - 1.6), 0.0, 1.1))
            parts.append(ext(rect(x - 0.85, vs * 0.42 - 0.4, x + 0.85, vs * 0.42 + 0.4), 0.0, 1.4))
            parts.append(ext(poly([(x - 0.6, vs - 1.7), (x + 0.6, vs - 1.7), (x + 1.05, vs - 0.5), (x + 1.05, vs), (x - 1.05, vs), (x - 1.05, vs - 0.5)]), 0.0, 1.3))
            parts.append(ext(grain((x, vs - 0.9), 1.5, 0.7, math.pi / 2), 1.29, 1.7))
            a0 = 0.0 if sg > 0 else math.pi
            c = (u + sg * (r + 1.95), vs + 0.75)
            parts.append(ext(circle(c, 1.0, 18), 0.0, 1.4))
            parts.append(ext(circle(c, 0.45, 12), 1.39, 1.8))
        parts.append(ext(hopleaf((u, h + 0.7), 1.35).offset(0.05, RND), 0.0, 1.8))
    if n > 1:
        for u in us[:-1]:
            m_ = u + pitch / 2
            gap = pitch - w
            if gap > 6.5:
                parts.append(ext(stroke([(m_ - gap / 2 + 1.6, vs + 0.6), (m_, vs + 1.7), (m_ + gap / 2 - 1.6, vs + 0.6)], 0.9), 0.0, 1.0))
                parts.append(ext(hopleaf((m_, vs + 1.4), 1.5).offset(0.05, RND), 0.0, 1.4))
    X = us[-1] + r + 1.8
    parts.append(chamfer_box(-X, -1.3, X, 0.01, 0.0, 1.5, c=0.4))
    return _finish(one, us, sash, parts, h + 2.9, -1.3)


def _ogee_op(w, h, k=0.62):
    """An opening under an ogee (keel) head: the sides sweep in, turn over and rise to a point."""
    r = w / 2
    vs = h - w * k
    side = bezier((r, vs), (r, vs + w * k * 0.52), (r * 0.36, vs + w * k * 0.58), (0.0, h), n=18)
    pts = [(-r, 0.0), (r, 0.0)] + [tuple(p) for p in side] + [(-p[0], p[1]) for p in list(side)[::-1][1:]]
    return poly(pts)


def window_tbtower(w=8.0, h=15.0, n=2, pitch=17.0):
    """The side towers: lights under ogee heads, the middle bar parting into a Y, in a sawn
    timber frame whose edge runs up in barley grains to a little fir tree; a scalloped apron
    under each, one sill for the pair."""
    us = _us(n, pitch)
    one = _ogee_op(w, h)
    r, vs = w / 2, h - w * 0.62
    yb = [stroke(bezier((0.0, vs - 0.6), (0.0, vs + 0.8), (sg * r * 0.5, vs + 0.9), (sg * r * 0.72, vs + 2.8)), RIB) for sg in (-1, 1)]
    vm = vs * 0.52
    bars = cs_union(yb + [rect(-RIB / 2, -1, RIB / 2, vs - 0.3), rect(-r, vm - 0.3, r, vm + 0.3)])
    sash = _sashes(one, us, bars, lining=0.6)
    parts = []
    out = one.offset(1.5, RND) - one
    for u in us:
        parts.append(ext((out ^ _above(-0.01)).translate((u, 0)), 0.0, 0.8))
        parts.append(ext((_band(one, 0.0, 0.55) ^ _above(0.0)).translate((u, 0)), 0.0, 1.2))
        side = bezier((r + 1.0, vs + 0.4), (r + 1.0, vs + w * 0.36), (r * 0.36 + 0.9, vs + w * 0.4), (0.75, h + 1.4), n=7)
        gr = []
        for i in range(len(side) - 1):
            a, b = np.array(side[i]), np.array(side[i + 1])
            c, d = (a + b) / 2, b - a
            for sg in (-1, 1):
                gr.append(grain((u + sg * c[0], c[1]), float(np.linalg.norm(d)) * 0.98, 0.85, math.atan2(d[1], sg * d[0]) - sg * 0.35))
        parts.append(ext(cs_union(gr), 0.0, 1.4))
        parts.append(ext(fir((u, h + 0.7), 3.3, 2.7), 0.0, 1.6))
        ap = cs_union([poly([(u - r - 0.7, -0.9), (u + r + 0.7, -0.9), (u + r + 0.7, -1.9), (u - r - 0.7, -1.9)])] +
                      [circle((u + x, -1.9), (r + 0.7) / 3, 16) for x in (-(r + 0.7) * 2 / 3, 0.0, (r + 0.7) * 2 / 3)])
        parts.append(ext(ap, 0.0, 0.6))
        parts.append(ext(cs_union([circle((u + x, -2.0), 0.6, 12) for x in (-(r + 0.7) * 2 / 3, 0.0, (r + 0.7) * 2 / 3)]), 0.59, 1.0))
    X = us[-1] + r + 1.9
    parts.append(chamfer_box(-X, -1.2, X, 0.01, 0.0, 1.5, c=0.4))
    return _finish(one, us, sash, parts, h + 4.0, -3.6)


def _trefoil_op(w, h):
    """An opening under a three-lobed head."""
    r = w / 2
    a = r * 0.62
    vs = h - r * 1.12
    return cs_union([rect(-r, 0.0, r, vs), circle((-r + a, vs), a, 28), circle((r - a, vs), a, 28), circle((0.0, h - a * 1.04), a * 1.04, 28), rect(-r * 0.6, vs - 0.1, r * 0.6, vs + a * 0.6)])


def window_tbloft(w=7.6, h=14.0, pitch=12.2, rise=1.8):
    """The malt loft at the head of the tower: three lights under three-lobed heads, the middle
    one taller, lozenge panes over a plain sash; the hood follows every lobe and carries a
    barley ear over the middle; panels of malt grains under the sill."""
    us = _us(3, pitch)
    sash, parts, ops = [], [], []
    r = w / 2
    for i, u in enumerate(us):
        hh = h + (rise if i == 1 else 0.0)
        one = _trefoil_op(w, hh)
        g = one.offset(-O.CLR - 0.6, MIT, 4.0)
        vm = hh * 0.4
        up = g ^ _above(vm)
        dia = cs_union([stroke([(sg * (-r - 6), vm - 6.3 + k * 5.4), (sg * (r + 6), vm - 6.3 + k * 5.4 + (w + 12) * 1.18)], 0.6) for sg in (-1, 1) for k in range(-3, 4)]) ^ up
        bars = cs_union([rect(-r, vm - 0.35, r, vm + 0.35), dia])
        sash += [m.translate([u, 0, 0]) for m in _sashes(one, [0.0], bars, lining=0.6)]
        ops.append(one.translate((u, 0)))
        parts.append(ext((_band(one, 0.0, 1.35) ^ _above(-0.01)).translate((u, 0)), 0.0, 0.8))
        parts.append(ext((_band(one, 0.75, 1.5) ^ _above(hh * 0.45)).translate((u, 0)), 0.0, 1.4))
        s, gr = barley((u, hh + 0.4), 3.6 if i == 1 else 2.9, wd=2.4 if i == 1 else 2.0)
        parts += [ext(s, 0.0, 1.4), ext(gr, 1.39, 1.8)]
    op = cs_union(ops)
    X = us[-1] + r + 1.6
    parts.append(chamfer_box(-X, -1.2, X, 0.01, 0.0, 1.5, c=0.4))
    parts.append(ext(rect(-X + 0.4, -3.4, X - 0.4, -1.1), 0.0, 0.5))
    parts.append(ext(cs_union([grain((x, -2.3), 1.7, 0.8, 0.95) for x in np.arange(-X + 1.4, X - 1.0, 1.75)]), 0.49, 1.0))
    parts.append(ext(rect(-X + 0.4, -3.5, X - 0.4, -3.0), 0.0, 1.0))
    for a, b in ((us[0], us[1]), (us[1], us[2])):
        m_ = (a + b) / 2
        parts.append(ext(rect(m_ - (pitch - w) / 2 + 0.3, 0.0, m_ + (pitch - w) / 2 - 0.3, h * 0.45), 0.0, 0.8))
        parts.append(ext(circle((m_, h * 0.45 + 1.0), 1.0, 16), 0.0, 1.8))
    plug = op.offset(-O.CLR, MIT, 4.0)
    lining = [ext(op - op.offset(-RIB, MIT, 4.0), 0.0, O.CAS)]
    return O._one_piece(sash, lining + parts, op, plug, O.PLUG, h + rise + 4.0, -3.5)


def _path(op_w, h, off, step=0.5):
    """The line ``off`` outside a round-headed opening, from its foot up over the arch and down:
    points and the outward normal at each."""
    r = op_w / 2
    vs = h - r
    R = r + off
    pts = [((R, v), (1.0, 0.0)) for v in np.arange(0.0, vs, step)]
    pts += [((R * math.cos(a), vs + R * math.sin(a)), (math.cos(a), math.sin(a))) for a in np.arange(0.0, math.pi, step / R)]
    pts += [((-R, v), (-1.0, 0.0)) for v in np.arange(vs, -0.01, -step)]
    return pts


def window_tbgreat(w=24.0, h=56.4):
    """The great window of the brewhouse, two storeys high, that lit the kettles: a pair of tall
    round-headed lights and a wheel in the head, in a stone arch up which two hop bines climb
    from the sill to the crown (stem, leaves and cones), between a roll and a hood on carved
    stops; a cluster of cones hangs for the keystone. The two storeys it spans are tied by it."""
    r, vs = w / 2, h - w / 2
    op = _round_op(w, h, seg=49)
    pl = O.PLUG
    plug = op.offset(-O.CLR, MIT, 4.0)
    mw = 0.95                                                     # half the middle shaft
    lw = r - 0.95 - mw                                            # one light's width
    cx = mw + lw / 2
    vl = vs - 4.2                                                 # the lights' springing
    lights = [cs_union([rect(sg * cx - lw / 2, 0.95, sg * cx + lw / 2, vl), circle((sg * cx, vl), lw / 2, 40) ^ _above(vl - 0.1)]) for sg in (-1, 1)]
    wr = 4.3 * w / 24.0
    wc = (0.0, vs + r - 0.95 - wr)
    wheel = circle(wc, wr, 40)
    eyes = [circle((sg * r * 0.61, vs + r * 0.30), 1.3, 20) for sg in (-1, 1)]
    glass = cs_union(lights + [wheel] + eyes)
    bars = []
    vt0, vt1 = vl * 0.47, vl * 0.47 + 3.0                          # the carved transom
    for sg in (-1, 1):
        bars.append(rect(sg * cx - 0.3, 0, sg * cx + 0.3, vl + lw))
        for v in list(np.linspace(0.95, vt0, 5)[1:-1]) + list(np.linspace(vt1, vl, 5)[1:]):
            bars.append(rect(sg * cx - lw, v - 0.28, sg * cx + lw, v + 0.28))
    wb = [stroke([wc, (wc[0] + wr * 1.1 * math.cos(a), wc[1] + wr * 1.1 * math.sin(a))], 0.6) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
    wb += [circle(wc, 1.25, 20)]
    tr = rect(-r, vt0, r, vt1)
    sash = [ext(plug, -pl, -0.8) - ext(glass, -pl - 1, 0.0), ext(glass, -pl, -pl + O.GLASS), ext(plug - plug.offset(-0.6, MIT, 4.0), -pl, 0.0)]
    sash.append(ext(((cs_union(bars) ^ cs_union(lights).offset(0.1, MIT, 4.0)) + (cs_union(wb) ^ wheel.offset(0.1, MIT, 4.0))) , -pl + O.GLASS - 0.01, -0.6))
    inner = plug.offset(-0.3, MIT, 4.0)
    sash.append(ext(tr ^ inner, -pl + O.GLASS - 0.01, -0.5))
    sash.append(ext(cs_union([grain((x, (vt0 + vt1) / 2), 2.1, 1.0, 0.95) for x in np.arange(-r + 1.6, r - 1.0, 1.9)]) ^ inner, -0.51, 0.1))
    sash.append(ext((rect(-r, vt0, r, vt0 + 0.5) + rect(-r, vt1 - 0.5, r, vt1)) ^ inner, -0.51, 0.1))
    mould = cs_union([_band(l_, 0.0, 0.7) for l_ in lights] + [_band(wheel, 0.0, 0.8)] + [_band(e_, 0.0, 0.6) for e_ in eyes]) ^ inner
    sash.append(ext(mould, -0.81, -0.2))
    sash.append(ext(rect(-mw + 0.25, 0.9, mw - 0.25, vl + 1.0), -0.81, 0.2))
    sash.append(ext(cs_union([rect(-mw - 0.2, v - 0.5, mw + 0.2, v + 0.5) for v in (1.4, vl * 0.24, vl * 0.75, vl - 0.4)]), -0.81, 0.4))
    sash.append(ext(circle(wc, 0.75, 16), -0.61, 0.1))
    # the stone arch
    up = _above(-0.01)
    parts = [ext(op - op.offset(-RIB, MIT, 4.0), 0.0, 0.8)]
    parts.append(ext(_band(op, 0.0, 1.0) ^ up, 0.0, 1.4))
    parts.append(ext(_band(op, 0.9, 4.3) ^ up, 0.0, 0.6))
    parts.append(ext(_band(op, 4.2, 5.3) ^ _above(vs - 4.0), 0.0, 1.8))
    parts.append(ext(_band(op, 4.2, 4.9) ^ up, 0.0, 1.2))
    P = _path(w, h, 2.6)
    half = [p for p in P[:len(P) // 2 + 1]]
    stem, low, top = [], [], []
    wl = 11.0                                                     # the bine's wavelength
    L = 0.5 * (len(half) - 1)
    nw = round(L / wl)
    wl = L / nw
    for sg in (1, -1):
        st_ = []
        for i, ((x, y), (nx, ny)) in enumerate(half):
            s = 0.5 * i
            o = 0.75 * math.sin(2 * math.pi * s / wl)
            st_.append((sg * (x + nx * o), y + ny * o))
        stem.append(stroke(st_, 0.7))
        for k in range(nw * 2):
            s = (k + 0.5) * wl / 2
            i = min(len(half) - 1, int(s / 0.5))
            (x, y), (nx, ny) = half[i]
            side = 1 if k % 2 == 0 else -1
            if s > L - 3.0:
                continue
            c = (sg * (x - side * nx * 0.75), y - side * ny * 0.75)
            if k % 2 == 0:
                body, br = hopcone((c[0], c[1] + 1.7), 2.0, 3.3)
                low.append(body)
                top.append(br)
            else:
                th = math.atan2(ny, sg * nx) + math.pi / 2 * sg
                low.append(hopleaf((c[0], c[1] - 0.6), 1.6, ang=th))
    zone = _band(op, 0.95, 4.35) ^ up
    parts.append(ext(cs_union(stem) ^ zone, 0.0, 1.2))
    parts.append(ext(cs_union(low) ^ zone.offset(0.1), 0.0, 1.4))
    parts.append(ext(cs_union(top) ^ zone, 1.39, 1.8))
    # the crown: leaves and three cones hung as a keystone
    v = h + 6.4
    parts.append(ext(cs_union([hopleaf((sg * 0.9, h + 4.6), 2.5, ang=math.pi / 2 - sg * 0.95) for sg in (-1, 1)]), 0.0, 2.0))
    parts += _cone3((-1.9, h + 5.0), 2.2, 4.2, 0.0, 2.0) + _cone3((1.9, h + 5.0), 2.2, 4.2, 0.0, 2.0) + _cone3((0.0, v), 3.2, 6.6, 0.0, 2.6)
    # the hood's stops, the sill on staves
    for sg in (-1, 1):
        x = sg * (r + 4.75)
        parts.append(ext(circle((x, vs - 4.2), 1.35, 20), 0.0, 2.0))
        parts.append(ext(hopleaf((x, vs - 4.2), 1.5, ang=-math.pi / 2), 0.0, 1.8))
        parts.append(ext(circle((x, vs - 4.2), 0.6, 14), 1.99, 2.4))
    X = r + 5.6
    parts.append(chamfer_box(-X, -1.7, X, 0.01, 0.0, 2.2, c=0.5))
    for x in np.linspace(-X + 2.0, X - 2.0, 5):
        parts.append(ext(poly([(x - 1.0, -1.69), (x + 1.0, -1.69), (x + 1.2, -2.4), (x + 0.6, -3.4), (x - 0.6, -3.4), (x - 1.2, -2.4)]), 0.0, 1.4))
    return O._one_piece(sash, parts, op, plug, pl, v, -3.4)


def sheaf(c, h, wd):
    """A sheaf of barley: five ears fanned out of a tie, the straws' ends splayed under it."""
    x, y = c
    vt = y + h * 0.36
    sil, gr = [], []
    for k, a in enumerate(np.linspace(-0.62, 0.62, 5)):
        ll = h * (0.64 if abs(a) < 0.1 else 0.62 - 0.06 * abs(a))
        s, g = barley((x + math.sin(a) * 0.5, vt), ll, ang=math.pi / 2 - a, wd=wd * 0.27)
        sil.append(s)
        gr.append(g)
        sil.append(stroke([(x + math.sin(a) * 0.4, vt), (x - math.sin(a) * h * 0.42, y)], 0.6))
    return cs_union(sil + [rect(x - 0.8, vt - 0.5, x + 0.8, vt + 0.5)]), cs_union(gr) - cs_union([])


def window_tbloop(w=7.6, h=15.0, drop=13.0):
    """The stock house: a small deep light with an iron grille, in long and short jamb stones
    under a round arch; a moulded sill over a stone panel carved with a sheaf of barley."""
    one = _round_op(w, h)
    r, vs = w / 2, h - w / 2
    bars = cs_union([rect(x - RIB / 2, -1, x + RIB / 2, h) for x in (-r / 3 - 0.05, r / 3 + 0.05)] + [rect(-r, v - 0.3, r, v + 0.3) for v in (vs * 0.36, vs * 0.72 + 0.6)])
    sash = _sashes(one, [0.0], bars)
    parts = []
    hh = vs / 5
    for k in range(5):
        L = 2.5 if k % 2 == 0 else 1.5
        for sg in (-1, 1):
            a, b = sorted((sg * (r - 0.0), sg * (r + L)))
            parts.append(chamfer_box(a, k * hh + 0.12, b, (k + 1) * hh - 0.12, 0.0, 1.0, c=0.3))
            parts.append(ext(rect(a, k * hh - 0.02, b, (k + 1) * hh + 0.02) ^ rect(-r - 1.5, -9, r + 1.5, 99), 0.0, 0.6))
    ring = _band(one, 0.0, 2.1) ^ _above(vs)
    vous = cs_union([poly([((r + a_) * math.cos(t), vs + (r + a_) * math.sin(t)) for a_, t in ((0, t0), (2.1, t0), (2.1, t1), (0, t1))]).offset(-0.13, MIT, 4.0)
                     for t0, t1 in zip(np.linspace(0, math.pi, 8)[:-1], np.linspace(0, math.pi, 8)[1:])])
    parts += [ext(ring, 0.0, 0.6), ext(vous ^ ring, 0.59, 1.0)]
    parts.append(ext(_band(one, 2.0, 2.7) ^ _above(vs - 0.5), 0.0, 1.4))
    parts += _cone3((0.0, h + 2.6), 2.4, 3.4, 0.0, 1.4)
    X = r + 2.7
    parts.append(chamfer_box(-X, -1.4, X, 0.01, 0.0, 1.7, c=0.4))
    pan = rect(-X + 0.6, -drop, X - 0.6, -1.3)
    parts.append(ext(pan, 0.0, 0.4))
    parts.append(ext(pan - pan.offset(-0.8, MIT, 4.0), 0.0, 1.0))
    s, g = sheaf((0.0, -drop + 1.3), drop - 3.1, 8.6)
    k = pan.offset(-0.9, MIT, 4.0)
    parts += [ext(s ^ k, 0.39, 0.8), ext(g ^ k, 0.79, 1.2)]
    parts.append(chamfer_box(-X + 0.2, -drop - 0.9, X - 0.2, -drop + 0.1, 0.0, 1.3, c=0.4))
    return _finish(one, [0.0], sash, parts, h + 2.7, -drop - 0.9)


def window_tbcellar(w=9.0, h=17.0):
    """The stock house's ground floor: a many-paned iron sash under a segmental arch of tapering
    stones that step up to a keystone, jambs in long and short blocks, a thick sill."""
    rise = 1.6
    one = _seg_op(w, h, rise)
    r = w / 2
    g = one.offset(-0.85, MIT, 4.0)
    b = g.bounds()
    bars = cs_union([rect(x - RIB / 2, -1, x + RIB / 2, h) for x in np.linspace(b[0], b[2], 4 if w > 8.0 else 3)[1:-1]] + [rect(-r, v - RIB / 2, r, v + RIB / 2) for v in np.linspace(b[1], b[3] - 0.5, 6)[1:-1]])
    sash = _sashes(one, [0.0], bars)
    parts = []
    rad = (w * w / 4 + rise * rise) / (2 * rise)
    vc = h - rad
    a0 = math.asin(r / rad) * 1.16
    for i, (t0, t1) in enumerate(zip(np.linspace(-a0, a0, 8)[:-1], np.linspace(-a0, a0, 8)[1:])):
        H = (1.7, 2.3, 2.9, 3.8, 2.9, 2.3, 1.7)[i]
        q = poly([((rad + a_) * math.sin(t), vc + (rad + a_) * math.cos(t)) for a_, t in ((0, t0), (0, t1), (H, t1), (H, t0))])
        parts.append(ext(q, 0.0, 0.6))
        parts.append(ext(q.offset(-0.14, MIT, 4.0), 0.0, 1.0 if i != 3 else 1.6))
    vs = h - rise - 0.3
    hh = vs / 4
    for k in range(4):
        L = 1.3 if k % 2 == 0 else 2.4
        for sg in (-1, 1):
            a, c = sorted((sg * r, sg * (r + L)))
            parts.append(chamfer_box(a, k * hh + 0.12, c, (k + 1) * hh - 0.12, 0.0, 1.0, c=0.3))
            parts.append(ext(rect(a, k * hh - 0.05, c, (k + 1) * hh + 0.05) ^ rect(-r - 1.3, -9, r + 1.3, 99), 0.0, 0.6))
    parts.append(chamfer_box(-r - 2.4, -1.6, r + 2.4, 0.01, 0.0, 1.6, c=0.4))
    return _finish(one, [0.0], sash, parts, h + 3.8, -1.6)


# ---- the doors
def _hinge(u, v, L, sg):
    """A strap hinge from the stile at ``u`` running ``L`` toward ``sg``, ending in a barley leaf."""
    e = u + sg * L
    return cs_union([poly([(u, v - 0.5), (e, v - 0.32), (e, v + 0.32), (u, v + 0.5)]), circle((u + sg * L * 0.55, v), 0.62, 14),
                     hopleaf((e - sg * 0.2, v), 1.15, ang=0.0 if sg > 0 else math.pi)])


def door_tbwagon(w=20.0, h=34.0):
    """The brewery's wagon door: a pair of leaves in diagonal matched boards framed and braced,
    three sunk panels in their heads, on strap hinges ending in hop leaves, a cartwheel in
    the head; the arch a row of hop leaves between two rolls, on banded shafts with leafy
    capitals. The leaves stop at the wall's face, so they print in one colour and the stone in
    the next, with one change of filament where the frame starts."""
    r, vs = w / 2, h - w / 2
    op = _round_op(w, h, seg=41)
    pl = O.PLUG
    plug = op.offset(-O.CLR, MIT, 4.0)
    inner = plug.offset(-0.25, MIT, 4.0)
    fan = (op ^ _above(vs + 0.9)).offset(-0.9, MIT, 4.0)
    vl0, vl1 = vs - 6.6, vs - 1.3
    sash = [ext(plug, -pl, -1.2), ext(plug - plug.offset(-0.6, MIT, 4.0), -pl, 0.0)]
    c = (0.0, vs + 0.45)
    spokes = [stroke([c, ((r + 1) * math.cos(a), c[1] + (r + 1) * math.sin(a))], 0.75) for a in np.linspace(0, math.pi, 10)[1:-1]]
    spokes += [circle(c, r * 0.30, 28), circle(c, r * 0.68 + 0.4, 40) - circle(c, r * 0.68 - 0.4, 40)]
    sash.append(ext(cs_union(spokes) ^ fan.offset(0.1, MIT, 4.0), -1.21, -0.4))
    sash.append(ext((op ^ _above(vs + 0.5)).offset(-0.2, MIT, 4.0) - fan, -1.21, -0.2))
    sash.append(ext(circle(c, r * 0.2, 20) ^ _above(vs), -1.21, 0.0))
    sash.append(ext(rect(-r, vs - 0.2, r, vs + 0.9) ^ inner, -1.21, 0.0))
    for sg in (-1, 1):
        a, b = sorted((sg * 0.25, sg * (r - 0.3)))
        leaf = rect(a, 0.3, b, vs - 0.2)
        low = rect(a + 1.1, 1.6, b - 1.1, vl0 - 1.1)
        w3 = (b - a - 2.4 - 1.4) / 3
        lt = cs_union([rect(a + 1.2 + k * (w3 + 0.7), vl0, a + 1.2 + k * (w3 + 0.7) + w3, vl1) for k in range(3)])
        sash.append(ext((leaf - low - lt) ^ inner, -1.21, -0.4))
        bd = [stroke([(k * 1.0, -2), (k + sg * 28.0, 26)], 1.05) for k in np.arange(-30, 30, 1.6)]
        sash.append(ext(cs_union(bd) ^ low.offset(0.05, MIT, 4.0), -1.21, -0.6))
        st_u = b if sg > 0 else a
        for v in (3.2, vl0 - 2.4):
            sash.append(ext(_hinge(st_u, v, r * 0.62, -sg) ^ inner, -1.21, 0.0))
        sash.append(ext(circle((sg * 1.5, vl0 * 0.52), 0.65, 14), -1.21, 0.0))
    parts = [ext(op - op.offset(-RIB, MIT, 4.0), 0.0, 0.8)]
    A1, A2 = 3.6, 4.6
    up = _above(vs)
    parts.append(ext(_band(op, 0.0, 0.9) ^ up, 0.0, 1.4))
    parts.append(ext(_band(op, 0.8, A1 + 0.1) ^ up, 0.0, 0.6))
    parts.append(ext(_band(op, A1, A2) ^ up, 0.0, 1.8))
    lv = [hopleaf(((r + 1.0) * math.cos(a), vs + (r + 1.0) * math.sin(a)), 1.65, ang=a) for a in np.linspace(0.14, math.pi - 0.14, 13)]
    parts.append(ext(cs_union(lv) ^ _band(op, 0.7, A1 + 0.05), 0.59, 1.3))
    parts.append(ext(poly([(-1.7, h - 0.5), (1.7, h - 0.5), (2.4, h + A2 + 0.7), (-2.4, h + A2 + 0.7)]), 0.0, 1.8))
    parts += _cone3((0.0, h + A2 + 0.2), 3.2, 4.9, 1.7, 0.6)
    for sg in (-1, 1):
        x = sg * (r + 2.3)
        parts.append(chamfer_box(x - 2.4, 0.0, x + 2.4, 2.6, 0.0, 2.0, c=0.4, square=("v0",)))
        parts.append(ext(rect(x - 1.5, 2.5, x + 1.5, vs - 3.0), 0.0, 1.2))
        parts.append(ext(rect(x - 0.9, 2.5, x + 0.9, vs - 3.0), 0.0, 1.6))
        for v in np.linspace(5.6, vs - 5.6, 4):
            parts.append(chamfer_box(x - 1.9, v - 0.7, x + 1.9, v + 0.7, 0.0, 1.9, c=0.3))
        parts.append(ext(poly([(x - 1.5, vs - 3.1), (x + 1.5, vs - 3.1), (x + 2.3, vs - 1.1), (x - 2.3, vs - 1.1)]), 0.0, 1.6))
        parts.append(ext(hopleaf((x, vs - 3.2), 1.5), 1.59, 2.0))
        parts.append(chamfer_box(x - 2.4, vs - 1.2, x + 2.4, vs + 0.01, 0.0, 2.1, c=0.3))
    E_ = r + 4.75
    return O._one_piece(sash, parts, op, plug, pl, h + A2 + 0.7, 0.0, land_extra=rect(-E_, 0.0, E_, vs) + op.offset(A2, RND) ^ _above(0.0))


def door_tbice(w=16.0, h=26.0, leaves=2):
    """The stock house's doors: thick insulated leaves, their boards in a herringbone, bevelled
    round the edge like an ice-box lid, on long strap hinges with a bar latch; louvres in the
    segmental head; a hood of stone that sweeps out into scrolls at its ends, icicles cut under
    it."""
    rise = w * 0.14
    op = _seg_op(w, h, rise)
    r = w / 2
    pl = O.PLUG
    plug = op.offset(-O.CLR, MIT, 4.0)
    vt = h - rise - 2.6
    inner = plug.offset(-0.25, MIT, 4.0)
    sash = [ext(plug, -pl, -1.2), ext(plug - plug.offset(-0.7, MIT, 4.0), -pl, 0.0)]
    head = (plug ^ _above(vt + 0.9)).offset(-0.7, MIT, 4.0)
    sash.append(ext(cs_union([rect(-r, v, r, v + 0.6) for v in np.arange(vt + 1.2, h, 1.2)]) ^ head.offset(0.1, MIT, 4.0), -1.21, -0.4))
    sash.append(ext(rect(-r, vt, r, vt + 0.9) ^ inner, -1.21, 0.0))
    n = leaves
    for k in range(n):
        a = -r + 0.45 + (w - 0.9) * k / n + (0.14 if k else 0.0)
        b = -r + 0.45 + (w - 0.9) * (k + 1) / n - (0.14 if k < n - 1 else 0.0)
        c = (a + b) / 2
        leaf = rect(a, 0.3, b, vt - 0.1)
        sash.append(M.hull_points([(u, v, z) for (g, z) in ((0.0, -1.21), (0.0, -0.7), (0.4, -0.3)) for u in (a + g, b - g) for v in (0.3 + g, vt - 0.1 - g)]) - ext(leaf.offset(-1.3, MIT, 4.0), -1.0, 1.0))
        hb = []
        for v in np.arange(-w, h + w, 1.6):
            hb.append(stroke([(a - 1, v + (c - a) * 0.8 + 0.8), (c, v), (b + 1, v + (b - c) * 0.8 + 0.8)], 1.05))
        sash.append(ext(cs_union(hb) ^ leaf.offset(-1.25, MIT, 4.0), -1.21, -0.6))
        sg = -1 if (k == 0 and n > 1) else 1
        stile = a if sg < 0 else b
        for v in (vt * 0.17, vt * 0.83):
            sash.append(ext(_hinge(stile, v, (b - a) * 0.66, -sg) ^ inner, -1.21, 0.0))
    lx = 0.0 if n > 1 else -r + 1.6
    sash.append(ext(rect(lx - (2.4 if n > 1 else 0.8), vt * 0.5 - 0.45, lx + 2.4, vt * 0.5 + 0.45), -1.21, 0.0))
    sash.append(ext(circle((lx, vt * 0.5), 0.8, 14), -1.21, 0.0))
    parts = [ext(op - op.offset(-RIB, MIT, 4.0), 0.0, 0.8)]
    jamb = _band(op, 0.0, 1.5) ^ _above(-0.0)
    parts.append(ext(jamb, 0.0, 0.8))
    hh = (h - rise) / 5
    for k in range(5):
        if k % 2 == 0:
            for sg in (-1, 1):
                a, b = sorted((sg * r, sg * (r + 2.3)))
                parts.append(chamfer_box(a, k * hh + (0.0 if k == 0 else 0.1), b, (k + 1) * hh - 0.1, 0.0, 1.2, c=0.3, square=("v0",) if k == 0 else ()))
    # the hood
    xs = np.linspace(-r - 2.4, r + 2.4, 33)
    hood = [(x, h + 1.7 - (rise + 2.0) * abs(x / (r + 2.4)) ** 2.4) for x in xs]
    parts.append(ext((stroke(hood, 1.6) + stroke([(x, y - 0.8) for x, y in hood], 1.4)) - op.offset(0.02, MIT, 4.0), 0.0, 1.0))
    parts.append(ext(stroke([(x, y + 0.45) for x, y in hood], 0.8), 0.0, 1.8))
    for sg in (-1, 1):
        x, y = hood[-1] if sg > 0 else hood[0]
        parts.append(ext(circle((x, y - 0.6), 1.35, 20), 0.0, 1.8))
        parts.append(ext(circle((x, y - 0.6), 0.6, 14), 1.79, 2.2))
        parts.append(ext(grain((x, y - 2.6), 2.4, 1.1, math.pi / 2), 0.0, 1.4))
    parts += _cone3((0.0, h + 2.6), 2.8, 4.0, 0.0, 2.0)
    top = max(y for _, y in hood) + 1.0
    return O._one_piece(sash, parts, op, plug, pl, top, 0.0, land_extra=rect(-r - 2.4, 0.0, r + 2.4, h - rise))


# ---- the wooden towers
def boards_tb(region, L, pitch=1.6, groove=0.5, d=0.3, band=None, pil=3.4, e=0.6, ends=(True, True)):
    """The towers' wall: matched boards standing upright, a band of them laid slantwise (parting
    from the middle) between the heights ``band``, between corner posts (``pil`` wide, standing
    ``e`` proud and running round the corner) with a sunk panel."""
    if region.is_empty():
        return M()
    u0, v0, u1, v1 = region.bounds()
    b = [rect(u + groove / 2, v0 - 1, u + pitch - groove / 2, v1 + 1) for u in np.arange(L / 2 - math.ceil(L / 2 / pitch + 1) * pitch, u1 + pitch, pitch)]
    up = cs_union(b)
    out = [ext(region, -0.05, 0.05)]
    if band:
        z = rect(u0 - 1, band[0], u1 + 1, band[1])
        sl = []
        for k in np.arange(-8, L + 8, pitch * 1.28):
            sl.append(stroke([(k, band[0] - 2), (k + 9, band[0] + 7)], pitch * 0.62) ^ rect(L / 2 + 0.2, -99, 999, 999))
            sl.append(stroke([(L - k, band[0] - 2), (L - k - 9, band[0] + 7)], pitch * 0.62) ^ rect(-999, -99, L / 2 - 0.2, 999))
        rails = rect(u0 - 1, band[0] - 0.7, u1 + 1, band[0]) + rect(u0 - 1, band[1], u1 + 1, band[1] + 0.7)
        up = (up - z.offset(0.3, MIT, 4.0)) + (cs_union(sl) ^ z)
        out.append(_st(rails ^ region, 0.0, 0.6))
    out.append(_st(up ^ region, 0.0, d))
    for at0, on in ((True, ends[0]), (False, ends[1])):
        if not on:
            continue
        a, c = (-e, pil) if at0 else (L - pil, L + e)
        post = rect(a, v0, c, v1)
        pa, pc = (0.7, pil - 0.8) if at0 else (L - pil + 0.8, L - 0.7)
        out.append(ext(post, -0.05, e))
        zs = [(v0 + 1.4, (band[0] if band else (v0 + v1) / 2) - 0.9), ((band[1] if band else (v0 + v1) / 2) + 0.9, v1 - 1.4)]
        for za, zb in zs:
            if zb - za > 2.0:
                out[-1] = out[-1] - M.hull_points([(u, v, w) for (g, w) in ((0.0, e + 0.01), (0.3, e - 0.3)) for u in (pa + g, pc - g) for v in (za + g, zb - g)])
    return union(out)


def slates_tb(path, z0, z1, d0, d1, rows, d=0.36, seed=0):
    """Slates on each face of a swept slope: ``rows`` equal courses, their tails cut to an
    arrow point in two courses out of five and square in the rest, the joints breaking."""
    P = np.asarray(path, float)
    n = len(P)
    out = []
    from .core import miters
    Mi = miters(P)
    for i in range(n):
        j = (i + 1) % n
        B0, B1 = np.r_[P[i] + d0 * Mi[i], z0], np.r_[P[j] + d0 * Mi[j], z0]
        T0, T1 = np.r_[P[i] + d1 * Mi[i], z1], np.r_[P[j] + d1 * Mi[j], z1]
        u = B1 - B0
        L = np.linalg.norm(u)
        u = u / L
        vv = T0 - B0
        vv = vv - u * (vv @ u)
        H = np.linalg.norm(vv)
        vv = vv / H
        w = np.cross(u, vv)
        reg = poly([(0, 0), (L, 0), ((T1 - B0) @ u, H), ((T0 - B0) @ u, H)])
        p = H / rows
        wt = 2.3
        ncol = int(L / wt) + 3
        pcs = []
        for k in range(rows):
            v = k * p
            for c in range(-1, ncol):
                a = L / 2 + (c - ncol // 2) * wt + (wt / 2 if (k + seed) % 2 else 0.0)
                if (k + seed) % 5 in (2, 3):
                    q = [(a + 0.25, v + 0.55), (a + wt / 2, v), (a + wt - 0.25, v + 0.55), (a + wt - 0.25, v + p + 0.3), (a + 0.25, v + p + 0.3)]
                else:
                    q = [(a + 0.25, v), (a + wt - 0.25, v), (a + wt - 0.25, v + p + 0.3), (a + 0.25, v + p + 0.3)]
                # each slate lies at the slope, its tail raised: a wedge under the course above
                pcs.append(M.hull_points([(x, y, zz) for x, y in q for zz in (-0.05, max(0.04, d * (1 - (y - v) / (p + 0.32))))]))
        tex = union(pcs) ^ M.extrude(reg, 1.5).translate([0, 0, -0.5])
        out.append(tex.transform(frame(B0, u, vv, w)))
    return union(out)


def mansard_tb(path, prof, t=2.6, pitch=1.5, seed=0):
    """A tower's concave roof, hollow, printed upright: slate courses on every segment of
    ``prof`` [(d, z), ...] but the first (the kick at the eave stays smooth, like flashing)."""
    from . import roof as R
    from .core import ccw
    solid, _, inner = R.mansard(path, prof, t=t, tex=None)
    tex, sd = [], seed
    for (d0, z0), (d1, z1) in list(zip(prof[:-1], prof[1:]))[1:]:
        n = max(1, int(round(math.hypot(z1 - z0, d1 - d0) / pitch)))
        tex.append(slates_tb(ccw(path), z0, z1, d0, d1, n, seed=sd))
        sd += n
    tex = union(tex).trim_by_plane([0, 0, -1.0], -prof[-1][1])
    return solid, tex, inner


def cresting_tb(path, z0, h=4.2, t=1.1, pitch=2.9):
    """Iron cresting round a small deck, one closed ring: a solid rail pierced by pointed eyes,
    a hop leaf's three points over every eye, a taller spear at each corner."""
    from .core import facades_of
    out = []
    for f in facades_of(path, z0):
        n = max(1, int(round((f.L - 1.6) / pitch)))
        p = (f.L - 1.6) / n
        body = [rect(0.0, 0.0, f.L, h * 0.5)]
        holes = []
        for k in range(n):
            u = 0.8 + p * (k + 0.5)
            r = min(0.95, p / 2 - 0.45)
            holes.append(poly([(u - r, 0.8), (u + r, 0.8), (u + r, 0.95), (u, h * 0.5 - 0.35), (u - r, 0.95)]))
            body.append(poly([(u - 0.95, h * 0.5 - 0.1), (u - 1.05, h * 0.78), (u - 0.42, h * 0.62), (u, h * 0.95), (u + 0.42, h * 0.62), (u + 1.05, h * 0.78), (u + 0.95, h * 0.5 - 0.1)]))
        for u in (0.55, f.L - 0.55):
            body.append(poly([(u - 0.55, 0.0), (u + 0.55, 0.0), (u + 0.55, h * 0.75), (u + 0.8, h * 0.85), (u, h * 1.25), (u - 0.8, h * 0.85), (u - 0.55, h * 0.75)]) ^ rect(-0.2, 0, f.L + 0.2, 99))
        out.append(f.place(ext(cs_union(body) - cs_union(holes), -t, 0.0)))
    return union(out)


def slotted_boss(w=1.8, t=1.8, h=6.0, r=2.2, clr=0.12):
    """A little moulded pedestal for a vane (foot on z = 0): its stem drops ``h`` into the slot."""
    b = M.cylinder(h - 1.6, r, r * 0.78, 24) + M.cylinder(1.61, r, r, 24).translate([0, 0, h - 1.6]) - M.cylinder(0.8, r + 0.5, r + 0.01, 24).translate([0, 0, h + 5])
    return b


def slot_tb(w, t, h, clr=0.12):
    return box([-w / 2 - clr, -t / 2 - clr, 0.0], [w / 2 + clr, t / 2 + clr, h + 1.0])


def vane_tbfir(h=17.0, t=1.8, stem=(1.8, 5.5)):
    """A side tower's gold vane, flat: the fir tree of the name standing over the brook, on a
    ball and stem (which plugs 5.5 mm down). Outline in (x, z), z = 0 at the pedestal's top."""
    s = np.linspace(-3.6, 3.6, 25)
    wv = stroke([(x, 5.0 + 0.45 * math.sin(2 * math.pi * x / 3.6)) for x in s], 1.0)
    cs = cs_union([rect(-stem[0] / 2, -stem[1], stem[0] / 2, 6.0), circle((0, 1.6), 1.5, 20), wv, rect(-1.0, 4.6, 1.0, 6.4),
                   fir((0.0, 5.0), h - 5.0, 6.4).offset(0.15, RND), rect(-0.8, 5.0, 0.8, 5.0 + (h - 5) * 0.75)])
    return ext(cs, -t / 2, t / 2)


def vane_tbmalt(t=2.0, stem=(2.0, 5.5)):
    """The malt tower's weathervane: a long arrow swinging low over a ball, an ear of barley for
    its feathers, braced to the staff by two scrolls, and lying on the staff a cask, wider than
    it is tall, so that it can't be taken for a cross. Flat, ``t`` thick, 36 long and 18 high."""
    v = 8.0                                                        # the arrow's axis
    s, g = barley((-7.0, v), 11.5, ang=math.pi, k=4, wd=5.2)
    y0, xs = v + 6.6, np.linspace(-5.4, 5.4, 25)                   # the cask's axis
    hw = lambda x, k=1.0: k * (2.5 + 1.0 * math.cos(math.pi / 2 * x / 5.4))
    cask = poly([(x, y0 - hw(x)) for x in xs] + [(x, y0 + hw(x)) for x in xs[::-1]])
    hoop = cs_union([poly([(a, y0 - hw(a) - 0.3), (a + 1.0, y0 - hw(a + 1.0) - 0.3), (a + 1.0, y0 + hw(a + 1.0) + 0.3), (a, y0 + hw(a) + 0.3)]) for a in (-5.2, -2.9, 1.9, 4.2)])
    seam = cs_union([stroke([(x, y0 + hw(x, k)) for x in xs], 0.5) for k in (-0.42, 0.42)])
    sc = []
    for sg in (-1, 1):
        sc.append(stroke([(sg * (0.4 + 6.4 * math.sin(k)), v - 5.6 + 5.4 * (1 - math.cos(k))) for k in np.linspace(0, math.pi / 2, 13)], 1.3))
        sc.append(circle((sg * 3.0, v - 1.5), 1.25, 18))
    cs = cs_union([rect(-stem[0] / 2, -stem[1], stem[0] / 2, v + 3.0), circle((0, 1.9), 1.9, 24), rect(-8.0, v - 0.8, 12.0, v + 0.8),
                   poly([(11.0, v - 3.0), (17.0, v), (11.0, v + 3.0), (12.4, v)]), rect(11.0, v - 0.8, 14.0, v + 0.8), s.offset(0.12, RND),
                   cask, hoop, rect(-1.7, v + 2.4, 1.7, v + 3.6)] + sc)
    return ext(cs, -t / 2, t / 2) + ext(((g.offset(-0.05, MIT, 4.0) + (cask.offset(-0.1) - seam)) ^ cs), t / 2 - 0.01, t / 2 + 0.4) + ext(hoop, t / 2 - 0.01, t / 2 + 0.8)


def lucarne_tb(lean=0.5, back=0.6):
    """A mansard dormer: a flat-backed piece glued by its whole back. Local frame: u across, v up
    the slope, w = 0 on the slates' bed, the face leaning out so that it stands plumb. A
    round-headed opening 4.6 wide right through it, dark on the iron louvres of the roof
    behind, between plain jambs on a sill, under a simple pitched hood. Returns the piece, its
    outline, and the opening (for the louvres)."""
    ro, vs = 2.3, 6.0                                              # the opening's radius and springing
    eye = rect(-ro, 1.6, ro, vs) + circle((0.0, vs), ro, 36)
    hood = stroke([(-5.0, 7.0), (0.0, 11.6), (5.0, 7.0)], 1.5) ^ rect(-5.1, 0, 5.1, 20)
    al = cs_union([rect(-3.8, 0.0, 3.8, 8.6), poly([(-4.6, 7.4), (4.6, 7.4), (0.0, 11.4)]), hood, rect(-4.7, 0.0, 4.7, 1.6)])

    def face(cs, dz):                                              # a prism cut by the leaning face
        m = ext(cs, -back, 1.4 + lean * 13.0 + dz + 2.0)
        lo = [(u, v, -back - 1.0) for u in (-20, 20) for v in (-5, 20)]
        return m ^ M.hull_points(lo + [(u, v, 1.4 + lean * v + dz) for u in (-20, 20) for v in (-5, 20)])
    trim = (eye.offset(0.9, RND) - eye) ^ rect(-9, 1.6, 9, 99)
    body = face(al, 0.0) + face(hood, 1.4) + face(rect(-4.7, 0.0, 4.7, 1.6), 0.9) + face(trim, 0.5)
    return body - ext(eye, -9.0, 99.0), al.offset(0.2, MIT, 4.0), eye


def lantern_tb(w=15.0, d=17.0, h=13.0):
    """The malt tower's lantern (stands on z = 0, centred): corner posts, and on every face a
    pair of louvred arches under a hop leaf; solid, printed upright (the louvres' undersides
    slope at 45 degrees)."""
    body = box([-w / 2, -d / 2, 0], [w / 2, d / 2, h])
    base = M.hull_points([(sx * (w / 2 + e), sy * (d / 2 + e), z) for sx in (-1, 1) for sy in (-1, 1) for e, z in ((0.9, 0.0), (0.9, 1.2), (0.0, 2.1))])
    out = [body, base]
    cut = []
    for ang, L, off in ((0, w, d / 2), (90, d, w / 2), (180, w, d / 2), (270, d, w / 2)):
        A = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -off], [0, 1.0, 0, 0]])
        lw = (L - 2 * 2.0 - 1.2) / 2
        us = [-(lw + 1.2) / 2, (lw + 1.2) / 2]
        arch = _many(_round_op(lw, h - 4.6), us).translate((0, 2.8))
        cut.append(ext(arch, -1.2, 1.0).transform(A).rotate([0, 0, ang]))
        sl = union([M.hull_points([(u, v, z) for u in (-L / 2 + 1, L / 2 - 1) for v, z in ((vv, -1.3), (vv + 1.1, -1.3), (vv + 1.1, -0.15), (vv + 0.85, -0.15))]) for vv in np.arange(2.8, h - 1.6, 1.2)])
        fr = _st(_band(arch, 0.0, 0.7) ^ _above(2.8), 0.0, 0.5) + _st(rect(-L / 2 - 0.4, 0.0, -L / 2 + 1.3, h) + rect(L / 2 - 1.3, 0.0, L / 2 + 0.4, h), 0.0, 0.4)
        fr = fr + _st(hopleaf((0.0, h - 3.6), 1.4), 0.0, 0.7)
        out.append(((sl ^ ext(arch.offset(0.05), -1.4, 0.0)) + fr).transform(A).rotate([0, 0, ang]))
    return union(out[:2]) - union(cut) + union(out[2:])


# ---- roofs of lapped iron sheets
def sheets_tb(L, W, seam=5.2, lap=12.0, d=0.5, seed=0):
    """Iron roofing in the slope's own plane (u along the eave 0..L, v up the slope 0..W): sheets
    between rolled seams, every other bay's cross laps out of step, a turned edge at the eave."""
    n = max(1, int(round(L / seam)))
    p = L / n
    ribs = cs_union([rect(max(0.0, p * k - 0.45), 0.0, min(L, p * k + 0.45), W) for k in range(n + 1)])
    out = [ext(ribs, -0.05, d)]
    laps = []
    for k in range(n):
        for v in np.arange(lap * (0.35 if (k + seed) % 2 else 0.85), W - 1.0, lap):
            laps.append(rect(p * k, v, p * (k + 1), v + 0.7))
    laps.append(rect(0.0, 0.0, L, 0.8))
    out.append(ext(cs_union(laps), -0.05, 0.25))
    return union(out)


def gable_roof_tb(x0, x1, y0, y1, z0, slope, over=3.0, rake=2.4, fascia=1.4, flat=None):
    """A solid low gable roof, ridge along y, on walls x0..x1 (its flat underside at z0): iron
    sheets, a ridge roll, a fascia; the eaves ``over`` past the walls, the ends ``rake``.
    ``flat`` = (ya, yb, half width): a level seat cut into the ridge for a ventilator."""
    xc = (x0 + x1) / 2
    hw = (x1 - x0) / 2 + over
    ya, yb = y0 - rake, y1 + rake
    ze = z0 + fascia
    zr = ze + slope * hw
    prof = poly([(-hw, z0), (hw, z0), (hw, ze), (0.0, zr), (-hw, ze)])
    A = np.array([[1.0, 0, 0, xc], [0, 0, 1.0, ya], [0, 1.0, 0, 0]])
    body = M.extrude(prof, yb - ya).transform(A)
    W = math.hypot(hw, zr - ze)
    c, s = hw / W, (zr - ze) / W
    tex = sheets_tb(yb - ya, W)
    out = [body]
    out.append(tex.transform(frame([xc + hw, ya, ze], [0, 1, 0], [-c, 0, s], [s, 0, c])))
    out.append(sheets_tb(yb - ya, W, seed=1).transform(frame([xc - hw, yb, ze], [0, -1, 0], [c, 0, s], [-s, 0, c])))
    roll = M.extrude(poly([(-1.5, zr - 1.5 * slope - 0.3), (1.5, zr - 1.5 * slope - 0.3), (1.5, zr - 1.5 * slope + 0.5), (0.7, zr + 0.75), (-0.7, zr + 0.75), (-1.5, zr - 1.5 * slope + 0.5)]), yb - ya).transform(A)
    r = union(out + [roll])
    zs = None
    if flat:
        fa, fb, half = flat
        zs = round((zr - half * slope - 0.4) / 0.2) * 0.2
        r = r - box([xc - half - 1.2, fa - 0.3, zs], [xc + half + 1.2, fb + 0.3, zr + 9.0])
    return r, zr, zs


def ventilator_tb(w, L, h=6.0, slope=0.55):
    """A ridge ventilator, long side along y, standing on z = 0 centred: louvred sides between
    posts under its own little roof; returns (body, roof, height of the change of colour)."""
    body = box([-w / 2, -L / 2, 0], [w / 2, L / 2, h])
    cut, sl = [], []
    n = max(1, int(round(L / 9.0)))
    for sx in (-1, 1):
        for k in range(n):
            a, b = -L / 2 + 1.0 + (L - 1.0) * k / n, -L / 2 + (L - 1.0) * (k + 1) / n
            cut.append(M.hull_points([(x, y, z) for y in (a, b) for x, z in ((sx * (w / 2 + 0.01), 1.2), (sx * (w / 2 - 1.2), 1.2), (sx * (w / 2 + 0.01), h - 0.6), (sx * (w / 2 - 1.2), h - 1.8))]))
            for z in np.arange(1.2, h - 1.6, 1.2):
                sl.append(M.hull_points([(x, y, zz) for y in (a - 0.05, b + 0.05) for x, zz in ((sx * (w / 2 - 1.25), z), (sx * (w / 2 - 1.25), z + 1.1), (sx * (w / 2 - 0.1), z + 1.1), (sx * (w / 2 - 0.1), z + 0.85))]))
    for sy in (-1, 1):
        cut.append(M.cylinder(2.4, w * 0.24, w * 0.24, 24, True).rotate([90, 0, 0]).translate([0, sy * L / 2, h * 0.52]))
    body = body - union(cut) + union(sl)
    o = 1.4
    prof = poly([(-w / 2, h - 0.01), (w / 2, h - 0.01), (w / 2 + o, h + o), (w / 2 + o, h + o + 0.6), (0.0, h + o + 0.6 + slope * (w / 2 + o)), (-w / 2 - o, h + o + 0.6), (-w / 2 - o, h + o)])
    A = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, -L / 2 - 0.4], [0, 1.0, 0, 0]])
    roof = M.extrude(prof, L + 0.8).transform(A)
    roof = roof - union([M.hull_points([(x, sy * (L / 2 + e), z) for x in (-w, w) for e, z in ((0.0, h - 0.02), (0.41, h - 0.02), (0.41, h + 0.4))]) for sy in (-1, 1)])
    zt = h + o + 0.6
    ribs = []
    hw = w / 2 + o
    W = math.hypot(hw, slope * hw)
    c, s = hw / W, slope * hw / W
    for sx, y0, dy in ((1, -L / 2 - 0.4, 1), (-1, L / 2 + 0.4, -1)):
        ribs.append(sheets_tb(L + 0.8, W, lap=99.0).transform(frame([sx * hw, y0, zt], [0, dy, 0], [-sx * c, 0, s], [sx * s, 0, c])))
    return body, roof + union(ribs), h


# ---- the stack, its flue, the yard and the dock
def stack_tb(h, r0, r1, z0=0.0, bh=0.8, d=0.25, n=22):
    """A length of the round stack, z0 to z0 + h, in header bond: every course a ring of ``n``
    headers with struck joints; hollow."""
    out = []
    K = int(round(h / bh))
    hole = M.cylinder(h + 2, r0 - 2.6, r1 - 2.6, 32).translate([0, 0, z0 - 1])
    core = M.cylinder(h, r0 - d, r1 - d, 64).translate([0, 0, z0])
    cr = {}
    for k in range(K):
        r = r0 + (r1 - r0) * (k + 0.5) / K
        a0 = (k % 2) * math.pi / n
        key = (round(r, 2), k % 2)
        if key not in cr:
            j = cs_union([stroke([((r - d) * math.cos(a), (r - d) * math.sin(a)), ((r + 1) * math.cos(a), (r + 1) * math.sin(a))], 0.45, caps=False) for a in a0 + np.arange(n) * 2 * math.pi / n])
            cr[key] = circle((0, 0), r, 64) - circle((0, 0), r - d - 0.3, 48) - j
        out.append(M.extrude(cr[key], bh - 0.2).translate([0, 0, z0 + k * bh]))
    return core + union(out) - hole


def stack_cap_tb(r, h=11.0):
    """The stack's head (its foot on z = 0, printed upside down): staves of stone flaring out to
    a rolled rim, two hoops round them, like the mouth of a cask."""
    pts = [(r - 2.6, 0.0), (r + 0.5, 0.0), (r + 0.5, 1.0), (r + 0.9, 1.4), (r + 0.9, 2.2)] +           [(r + 0.9 + 2.3 * (s ** 1.7), 2.2 + (h - 4.4) * s) for s in np.linspace(0.1, 1, 9)] + [(r + 3.9, h - 1.6), (r + 3.9, h - 0.4), (r + 3.5, h), (r - 2.6, h)]
    ring = M.revolve(poly(pts), 72)
    j = [box([r + 0.75, -0.25, 1.0], [r + 9.0, 0.25, h - 2.4]).rotate([0, 0, a]) for a in np.arange(0, 360, 20.0)]
    keep = M.revolve(poly([(r - 2, 0.0), (r + 0.9, 0.0), (r + 0.9, 2.2)] + [(r + 0.6 + 2.3 * (s ** 1.7), 2.2 + (h - 4.4) * s) for s in np.linspace(0.1, 1, 9)] + [(r - 2, h - 2.2)]), 72)
    ring = ring - (union(j) - keep)
    hoops = [M.revolve(poly([(r, z - 0.5), (rr, z - 0.5), (rr + 0.45, z), (rr + 0.45, z + 0.6), (rr, z + 1.0), (r, z + 1.0)]), 72) for z, rr in ((3.4, r + 0.95), (6.4, r + 1.75))]
    return ring + union(hoops)


def pedestal_tb(w=24.0, h=16.0):
    """The stack's square brick pedestal (on z = 0): sunk round-headed panels, a stone-like cap
    moulding, chamfered to take the round shaft."""
    from .core import facades_of
    H = h - 3.0
    body = box([-w / 2, -w / 2, 0], [w / 2, w / 2, H])
    path = [(-w / 2, -w / 2), (w / 2, -w / 2), (w / 2, w / 2), (-w / 2, w / 2)]
    out = []
    for f in facades_of(path, 0.0):
        hole = _round_op(w * 0.46, H - 4.0).translate((f.L / 2, 1.8))
        sk = _st(rect(-0.8, 0.0, f.L + 0.8, H) - hole, 0.0, 0.8)
        out.append(f.place(sk + brick_tb(rect(0, 0, f.L, H) - hole.offset(1.4, RND)).translate([0, 0, 0.78]) + _st(_band(hole, 0.15, 1.2) ^ _above(1.8), 0.78, 0.4) +
                           brick_tb(hole.offset(-0.1, MIT, 4.0))))
    cap = sweep_ring(path, [(-w / 2 + 0.5, H - 0.01), (0.8, H - 0.01), (2.0, H + 1.2), (2.0, H + 1.8), (-1.0, h), (-w / 2 + 0.5, h)])
    cap = cap + box([-w / 2 + 0.2, -w / 2 + 0.2, H - 0.02], [w / 2 - 0.2, w / 2 - 0.2, h - 0.01])
    return body + union(out) + cap


def setts_tb(cs, z, d=0.5, sx=2.4, sy=1.7, seed=0):
    """A yard paved in granite setts, the joints struck ``d`` deep into the top face at ``z``."""
    b = cs.bounds()
    s = []
    rng = np.random.default_rng(seed + 5)
    for j, y in enumerate(np.arange(b[1], b[3], sy)):
        off = (j % 2) * sx / 2 + rng.uniform(-0.2, 0.2)
        for x in np.arange(b[0] - sx + off, b[2], sx):
            s.append(rect(x + 0.25, y + 0.25, x + sx - 0.25, y + sy - 0.25))
    return slab(cs, z - d - 1.0, z - d) + slab(cs_union(s) ^ cs.offset(-0.3, MIT, 4.0), z - d - 0.01, z)


def dock_tb(L, W=13.0, H=9.4, plank=1.8):
    """The loading dock along the track, one part, printed upside down on its deck: x out from the
    wall 0..W, y along 0..L, z 0..H. Planks with open joints struck in the top, a bumper timber
    along the edge, stringers, and square posts braced in pairs with solid knees; cleats on
    the edge."""
    t = 1.6
    deck = box([0, 0, H - t], [W, L, H])
    gr = [box([-1, y - 0.25, H - 0.6], [W - 1.5, y + 0.25, H + 1]) for y in np.arange(plank, L - 0.5, plank)]
    gr.append(box([W - 1.75, -1, H - 0.6], [W - 1.25, L + 1, H + 1]))
    out = [deck - union(gr), box([W - 1.2, 0.0, H - 2.8], [W + 0.4, L, H - 0.6])]
    for x in (0.9, W - 2.4):
        out.append(box([x, 0.0, H - t - 1.8], [x + 1.5, L, H - t + 0.01]))
    n = int(round(L / 14.0))
    ys = np.linspace(1.3, L - 1.3, n + 1)
    for y in ys:
        for x in (1.65, W - 1.65):
            out.append(box([x - 1.3, y - 1.3, 0.0], [x + 1.3, y + 1.3, H - t + 0.01]))
            out.append(M.hull_points([(x + sx * 1.3, y + sy * 1.3, H - t - 1.75) for sx in (-1, 1) for sy in (-1, 1)] + [(x + sx * 1.3, y + sy * 3.2, H - t - 0.01) for sx in (-1, 1) for sy in (-1, 1)]))
        out.append(box([1.65, y - 0.9, H - t - 1.8], [W - 1.65, y + 0.9, H - t + 0.01]))
    x = W - 1.65
    for a, b in zip(ys[:-1], ys[1:]):                              # the X braces between the front posts
        for (p, q) in (((a, 0.9), (b, H - t - 1.4)), ((a, H - t - 1.4), (b, 0.9))):
            br = ext(stroke([p, q], 1.1), -0.6, 0.6)
            out.append(br.transform(np.array([[0, 0, 1.0, x + 0.3], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])))
    return union(out) ^ box([-9, 0, -1], [W + 9, L, H + 9])


def dock_steps_tb(w=10.0, H=9.4, n=5, tread=2.6):
    """Plank steps up the dock's end, solid (print standing): risers along +y down from the dock."""
    out = []
    for k in range(n - 1):
        z = H * (n - 1 - k) / n
        out.append(box([0.0, k * tread - 0.01, 0.0], [w, (k + 1) * tread, z]))
        out.append(box([-0.4, k * tread, z - 0.7], [w + 0.4, (k + 1) * tread + 0.35, z]) - box([-9, (k + 1) * tread + 0.02, 0], [w + 9, 999, z - 0.7 + 0.35]))
    m = union(out)
    gr = [box([-1, k * tread + tread / 2 - 0.25, H * (n - 1 - k) / n - 0.3], [w + 1, k * tread + tread / 2 + 0.25, H * (n - 1 - k) / n + 0.1]) for k in range(n - 1)]
    return m - union(gr)


def canopy_tb(L, W=13.5, slope=0.30, h=12.0, ys=(), hb=4.0):
    """The dock's canopy, one part printed standing on its wall board (the glue face): x out from
    the wall 0..W, y along 0..L, the roof's top at the wall at z = 0. Iron sheets on a board
    roof, brackets like the staves of a cask under it, a scalloped fascia."""
    t = 1.6
    c = math.hypot(1.0, slope)
    A = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    roof = M.extrude(poly([(0.0, 0.0), (W, -slope * W), (W, -slope * W - t * c), (0.0, -t * c)]), L).transform(A)
    tex = sheets_tb(L, W * c, lap=99.0).transform(frame([W, 0, -slope * W], [0, 1, 0], [-1 / c, 0, slope / c], [slope / c, 0, 1 / c]))
    board = box([0.0, 0.0, -hb], [1.4, L, -0.5])
    out = [roof, tex, board]
    r = np.linspace(0, 1, 13)
    for y in ys:
        outer = [(1.0 + (W - 3.4) * (s ** 0.72), -h + 0.2 + (h - slope * (W - 2.4) - t * c - 0.2) * (s ** 1.9)) for s in r]
        web = poly([(0.0, -h + 0.2)] + outer + [(W - 2.4, -slope * (W - 2.4) - 0.6), (0.0, -0.8)])
        out.append(M.extrude(web, 1.6).transform(np.array([[1.0, 0, 0, 0], [0, 0, 1.0, y - 0.8], [0, 1.0, 0, 0]])))
        rib = (stroke(outer, 1.1) + rect(0.0, -h + 0.2, 1.2, -hb)) ^ rect(0.0, -h, W, 0.0)
        out.append(M.extrude(rib, 2.4).transform(np.array([[1.0, 0, 0, 0], [0, 0, 1.0, y - 1.2], [0, 1.0, 0, 0]])))
    # the fascia: a drop board at the edge, its foot scalloped, backed at 45 degrees
    ze = -slope * W - t * c
    f0 = M.extrude(poly([(W - 1.4 - 2.0, ze + 0.6 + slope * 2.0), (W, ze + 0.6), (W, ze - 2.0), (W - 1.4, ze - 2.0)]), L).transform(A)
    sc = union([M.cylinder(9.0, 1.15, 1.15, 20, True).rotate([0, 90, 0]).translate([W, y, ze - 2.35]) for y in np.arange(1.5, L, 3.0)])
    out.append(f0 - sc)
    return union(out)


def keg_tb(L=7.4, r=2.9, back=True):
    """A cask lying along y (one end at y = 0): staves swelling to the belly, four hoops, a sunk
    head with its cant."""
    s = np.linspace(0, 1, 13)
    prof = [(r * (0.80 + 0.20 * math.sin(math.pi * x)), L * x) for x in s]
    b = M.revolve(poly([(0.0, 0.0)] + prof + [(0.0, L)]), 40)
    hp = []
    for f in (0.05, 0.26, 0.74, 0.95):
        rr = r * (0.80 + 0.20 * math.sin(math.pi * f)) + 0.22
        hp.append(M.revolve(poly([(0.0, L * f - 0.4), (rr - 0.2, L * f - 0.4), (rr, L * f - 0.2), (rr, L * f + 0.2), (rr - 0.2, L * f + 0.4), (0.0, L * f + 0.4)]), 40))
    k = b + union(hp)
    for z0, z1 in ((-1.0, 0.45), (L - 0.45, L + 1.0))[:2 if back else 1]:
        k = k - M.cylinder(z1 - z0, r * 0.62, r * 0.62, 32).translate([0, 0, z0])
    for z in (0.44, L - 0.45):
        k = k - box([-0.25, -r, z], [0.25, r, z + 0.01])
    return k


def keg_stack_tb(rows=(4, 3, 2), L=7.4, r=2.9):
    """Casks stacked on a timber cradle, their heads out (printed standing on the heads: y up).
    Stands on z = 0, x along the row, y 0..L."""
    k = keg_tb(L, r, back=False).transform(np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]]))
    out = []
    p = 2 * r - 0.12
    z = 1.2 + r - 0.15
    for j, n in enumerate(rows):
        for i in range(n):
            out.append(k.translate([(i - (n - 1) / 2) * p, 0, z]))
        z += p * math.sqrt(3) / 2
    W = rows[0] * p / 2
    out.append(box([-W - 0.6, 0.0, 0.0], [W + 0.6, L, 1.3]))
    for sg in (-1, 1):
        out.append(M.hull_points([(sg * (W + 0.6), y, zz) for y in (0.0, L) for zz in (0.0, 2.6)] + [(sg * (W - 1.6), y, 1.2) for y in (0.0, L)]))
    return union(out)


def window_tbeye(r=4.6):
    """The boiler house's gable: a round light like a cask's head, its bars the staves, in a ring
    of barley grains between two hoops, a cone at the crown and a leaf at the foot."""
    op = circle((0.0, r), r, 40)
    pl = O.PLUG
    plug = op.offset(-O.CLR, RND)
    g = plug.offset(-0.7, RND)
    bars = cs_union([rect(x - 0.3, -1, x + 0.3, 2 * r + 1) for x in (-r / 3, r / 3)] + [rect(-r, r - 0.4, r, r + 0.4)])
    sash = _glazed([ext(plug, -pl, -0.6)], g, pl, bars ^ g.offset(0.1, RND), plug)
    parts = [ext(op - op.offset(-RIB, RND), 0.0, 0.8), ext(_band(op, 0.0, 2.6), 0.0, 0.6), ext(_band(op, 0.0, 0.6) + _band(op, 2.0, 2.7), 0.0, 1.2)]
    parts.append(ext(cs_union([grain(((r + 1.3) * math.cos(a), r + (r + 1.3) * math.sin(a)), 1.7, 0.9, a + 0.6) for a in np.arange(0, 2 * math.pi, math.pi / 11)]), 0.59, 1.2))
    parts += _cone3((0.0, 2 * r + 3.4), 2.8, 4.2, 0.0, 1.4)
    parts.append(ext(hopleaf((0.0, -1.6), 1.8, ang=-math.pi / 2).offset(0.05, RND), 0.0, 1.6))
    return O._one_piece(sash, parts, op, plug, pl, 2 * r + 3.4, -4.4)


def crow_gable(L, v0, slope, step=6.0, up=2.2):
    """The outline of a crow-stepped gable over a wall ``L`` long, from v0: every step stands at
    least ``up`` over a roof of the given slope behind it."""
    n = int(L / 2 // step)
    pts = [(0.0, v0)]
    for k in range(n):
        u0, u1 = k * step, ((k + 1) * step if k < n - 1 else L / 2)
        v = v0 + round((slope * u1 + up) / 0.2) * 0.2
        pts += [(u0, v), (u1, v)]
    return poly([(0.0, v0 - 1.0)] + pts[1:] + [(L - u, v) for u, v in pts[1:][::-1]] + [(L, v0 - 1.0)])


def coolhouse_tb(x0, x1, y0, y1, h=20.0, t=3.0):
    """The cooling house on the stock house's roof (stands on z = 0): deep sloping louvres
    between posts all round, on a sill, under a frieze of hop leaves; hollow, open on top,
    printed upright (the louvres' undersides slope at 45 degrees)."""
    from .core import facades_of
    cs = rect(x0, y0, x1, y1)
    out = [slab(cs - cs.offset(-t, MIT, 4.0), 0.0, h)]
    cut, add = [], []
    va, vb = 2.4, h - 4.4
    for f in facades_of([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0.0):
        n = max(2, int(round((f.L - 2.6) / 13.0)))
        p = (f.L - 2.6) / n
        for k in range(n):
            a, b = 1.3 + p * k + 0.9, 1.3 + p * (k + 1) - 0.9
            cut.append(f.place(box([a, va, -1.8], [b, vb, 1.0])))
            for v in np.arange(va, vb - 1.0, 2.4):
                add.append(f.place(M.hull_points([(u, vv, w) for u in (a - 0.1, b + 0.1) for vv, w in ((v, -1.9), (min(vb, v + 2.0), -1.9), (min(vb, v + 2.4), -0.1), (v + 1.8, -0.1))])))
        for k in range(n + 1):
            u = 1.3 + p * k
            add.append(f.place(ext(rect(max(-0.5, u - 0.9), 0.0, min(f.L + 0.5, u + 0.9), h), -0.1, 0.5)))
        add.append(f.place(chamfer_box(-1.0, 0.0, f.L + 1.0, 2.2, -0.1, 1.1, c=0.5, square=("u0", "u1", "v0"))))
        add.append(f.place(_st(rect(-0.6, vb + 0.6, f.L + 0.6, h), 0.0, 0.6)))
        add.append(f.place(_st(cs_union([hopleaf((u, vb + 1.3), 1.55) for u in np.arange(f.L / 2 - math.floor((f.L / 2 - 2) / 4.0) * 4.0, f.L - 1.9, 4.0)]) ^ rect(0, 0, f.L, h - 0.2), 0.6, 0.6)))
    return out[0] - union(cut) + union(add)
