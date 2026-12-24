"""The Calloway Machine Works' own pieces (building 118): glazed brick and terracotta drawn with a
machinist's tools. Belts and pulleys, spanners, calipers, twist drills, hexagon nuts. Nothing here is used on
another building; plain plan and insert helpers come from ``foundry`` and ``streamline``.

The roof is the building: ``light`` is one tooth's north light (pale glass on the bed, the iron frame over it),
``slope`` its corrugated back, ``gutter`` the valley both stand in, ``ridge`` the cap with its ventilators.
"""
import math

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold as M

from hoarch.core import box, circle, cs_union, poly, rect, slab
from hoarch.foundry import band, bar, curve, line, many, rise
from hoarch.ornament import ext
from hoarch.streamline import _insert, off

RND, MIT = JoinType.Round, JoinType.Miter


def hexa(c, r, a0=0.0):
    """A hexagon, ``r`` across the corners from its middle; a0 = 0 stands it on a flat side."""
    return poly([(c[0] + r * math.cos(a0 + k * math.pi / 3), c[1] + r * math.sin(a0 + k * math.pi / 3)) for k in range(6)])


def _above(v):
    return rect(-999, v, 999, 999)


def _row(L, pitch, margin=0.6):
    n = max(1, int(round((L - 2 * margin) / pitch)))
    return [margin + (L - 2 * margin) * (i + 0.5) / n for i in range(n)]


def hull(circles, n=32):
    return CrossSection.hull_points(np.vstack([circle(c, r, n).to_polygons()[0] for c, r in circles]))


# ================================================================== the lettering: every curve a belt round a pulley
def _arc(cx, cy, rx, ry, a0, a1, n=11):
    return [(cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]


def _strokes(ch, w, h):
    """The strokes of a letter in a box w x h (between stroke centres)."""
    r, q = w / 2, h / 4
    c = min(r, h * 0.3)
    if ch == "A":
        return [[(0, 0), (0, h - r)] + _arc(r, h - r, r, r, 180, 0) + [(w, 0)], [(0, h * 0.36), (w, h * 0.36)]]
    if ch == "C":
        return [_arc(r, h - r, r, r, 18, 180) + _arc(r, r, r, r, 180, 342)]
    if ch == "D":
        return [[(0, 0), (0, h), (w - c, h)] + _arc(w - c, h - c, c, c, 90, 0) + _arc(w - c, c, c, c, 0, -90) + [(0, 0)]]
    if ch == "E":
        return [[(w, h), (c, h)] + _arc(c, h - c, c, c, 90, 180) + _arc(c, c, c, c, 180, 270) + [(w, 0)], [(0, h / 2), (w * 0.82, h / 2)]]
    if ch == "F":
        return [[(w, h), (c, h)] + _arc(c, h - c, c, c, 90, 180) + [(0, 0)], [(0, h * 0.5), (w * 0.82, h * 0.5)]]
    if ch == "G":
        return [_arc(r, h - r, r, r, 18, 180) + _arc(r, r, r, r, 180, 360) + [(w, h * 0.46), (w * 0.55, h * 0.46)]]
    if ch == "H":
        return [[(0, 0), (0, h)], [(w, 0), (w, h)], [(0, h / 2), (w, h / 2)]]
    if ch in "I1":
        return [[(w / 2, 0), (w / 2, h)]] if ch == "I" else [[(w * 0.12, h * 0.76), (w * 0.62, h), (w * 0.62, 0)]]
    if ch == "K":
        return [[(0, 0), (0, h)], [(w, h), (w * 0.06, h * 0.45)], [(w * 0.4, h * 0.65), (w, 0)]]
    if ch == "L":
        return [[(0, h), (0, c)] + _arc(c, c, c, c, 180, 270) + [(w, 0)]]
    if ch == "M":
        s = w / 4
        return [[(0, 0), (0, h - s)] + _arc(s, h - s, s, s, 180, 0) + [(2 * s, 0)], [(2 * s, h - s)] + _arc(3 * s, h - s, s, s, 180, 0) + [(w, 0)]]
    if ch == "N":
        return [[(0, 0), (0, h), (w, 0), (w, h)]]
    if ch == "O":
        return [_arc(r, h - r, r, r, 0, 180) + _arc(r, r, r, r, 180, 360) + [(w, h - r)]]
    if ch in "PR":
        b = min(h * 0.27, r)
        out = [[(0, 0), (0, h), (w - b, h)] + _arc(w - b, h - b, b, b, 90, -90) + [(0, h - 2 * b)]]
        return out + ([[(w * 0.42, h - 2 * b), (w, 0)]] if ch == "R" else [])
    if ch == "S":
        return [_arc(r, h - q, r, q, 25, 270) + _arc(r, q, r, q, 90, -155)]
    if ch == "T":
        return [[(0, h), (w, h)], [(r, h), (r, 0)]]
    if ch == "U":
        return [[(0, h), (0, r)] + _arc(r, r, r, r, 180, 360) + [(w, h)]]
    if ch == "W":
        s = w / 4
        return [[(0, h), (0, s)] + _arc(s, s, s, s, 180, 360) + [(2 * s, h * 0.9)], [(2 * s, s)] + _arc(3 * s, s, s, s, 180, 360) + [(w, h)]]
    if ch == "Y":
        v = h * 0.42
        return [[(0, h), (0, v + r)] + _arc(r, v + r, r, r, 180, 360) + [(w, h)], [(r, v), (r, 0)]]
    if ch == "2":
        return [_arc(r, h - r, r, r, 165, -30) + [(0, 0), (w, 0)]]
    if ch == "9":
        return [_arc(r, h - r, r, r * 1.0, 0, 360, 21), [(w, h - r), (w, r * 0.9)] + _arc(r, r * 0.9, r, r * 0.9, 0, -150)]
    raise KeyError(ch)


def glyph(ch, w, h, s):
    w = w * {"I": 0.35, "1": 0.7, "M": 1.45, "W": 1.45}.get(ch, 1.0)
    return cs_union([line(st, s) for st in _strokes(ch, w - s, h - s)]).translate((-w / 2 + s / 2, s / 2)), w


def text(t, h, k=0.7, s=0.8, gap=0.9):
    """A line of letters centred on u = 0, standing on v = 0."""
    out, x = [], 0.0
    for ch in t:
        if ch == " ":
            x += h * 0.5
            continue
        g, w = glyph(ch, h * k, h, s)
        out.append(g.translate((x + w / 2, 0.0)))
        x += w + gap
    return cs_union(out).translate((-(x - gap) / 2, 0.0))


# ================================================================== the walls
def tilebrick(region, datum=0.0, d=0.3, w=3.4, h=1.2, u0=0.0, jh=0.2):
    """Glazed brick in stack bond, joints running through; after every five courses a course of the same brick
    stood on end, two to a stretcher. ``jh``: the bed joints, wider on a wall that prints flat."""
    b = region.bounds()
    cyc = 5 * h + 2 * h
    us = np.arange(math.floor((b[0] - u0) / w) * w + u0, b[2] + w, w)
    lay, end = [], []
    v = datum + math.floor((b[1] - datum) / cyc) * cyc
    while v < b[3]:
        lay += [rect(b[0] - 1, v + k * h, b[2] + 1, v + (k + 1) * h - jh) for k in range(5)]
        end.append(rect(b[0] - 1, v + 5 * h, b[2] + 1, v + cyc - jh))
        v += cyc
    full = cs_union([rect(u + 0.2, b[1] - 1, u + w - 0.2, b[3] + 1) for u in us])
    half = cs_union([rect(u + 0.2, b[1] - 1, u + w / 2 - 0.2, b[3] + 1) + rect(u + w / 2 + 0.2, b[1] - 1, u + w - 0.2, b[3] + 1) for u in us])
    cs = ((full ^ cs_union(lay)) + (half ^ cs_union(end))) ^ region
    return ext(cs, -0.05, d)


def pier(w, h, d=(1.0, 1.6), step=4.8, chase=0.0):
    """A stepped pier up a wall: an outer and an inner face, bed joints every few feet; with ``chase`` the inner
    face is left out down the middle for a rain pipe."""
    a = rect(-w / 2, 0, w / 2, h)
    b = rect(-w / 2 + 1.0, 0, w / 2 - 1.0, h)
    out = ext(a, -0.05, d[0]) + ext(b, -0.05, d[1])
    j = cs_union([rect(-w, v, w, v + 0.2) for v in np.arange(step, h - 1.0, step)])
    out = out - ext(j, d[0] - 0.4, 9.0) if d[1] <= d[0] + 0.4 else out - ext(j ^ b, d[1] - 0.4, 9.0) - ext(j - b, d[0] - 0.4, 9.0)
    return out - ext(rect(-chase / 2, -1, chase / 2, h + 1), 0.0, 9.0) if chase else out


# ------------------------------------------------------------------ reliefs for bands: [(outline, depth)]
def rl_studs(L, h):
    """The red tile course: square tiles set corner to corner in a sunk strip."""
    r = h / 2 - 0.15
    return [(cs_union([poly([(u - r, h / 2), (u, h / 2 - r), (u + r, h / 2), (u, h / 2 + r)]) for u in _row(L, 2 * r + 0.8, 0.4)]), 0.8)]


def rl_drill(L, h):
    """A twist drill laid along the wall: the lands wind round it."""
    p, w = 2.6, 1.5
    return [(cs_union([poly([(u, 0), (u + w, 0), (u + w + h, h), (u + h, h)]) for u in np.arange(-h, L + 1, p)]), 1.0)]


def rl_bolts(L, h):
    """Hexagon bolt heads, close set."""
    r = h / 2 / math.cos(math.pi / 6) - 0.1
    return [(cs_union([hexa((u, h / 2), r) for u in _row(L, 2 * r + 0.8, 0.5)]), 1.2)]


def rl_rack(L, h):
    """A rack, its teeth up."""
    return [(cs_union([poly([(u - 1.0, 0), (u + 1.0, 0), (u + 0.5, h - 0.2), (u - 0.5, h - 0.2)]) for u in _row(L, 2.5, 0.3)]), 1.2)]


def belts(L, h, pitch=11.0):
    """The shop's eave: a line of belts, a big pulley and a small one by turns. Flat relief."""
    R, r = min(2.5, h / 2 - 0.1), 1.25
    us = _row(L, pitch, 0.5)
    p = us[1] - us[0] if len(us) > 1 else pitch
    out = []
    for i, u in enumerate(us):
        out.append(circle((u, h / 2), R, 28) - circle((u, h / 2), R - 0.85, 24))
        out.append(circle((u, h / 2), 0.8, 14))
        for sg in (-1, 1):
            q = u + sg * p / 2
            if 0.4 < q < L - 0.4:
                hl = hull([((u, h / 2), R), ((q, h / 2), r)])
                out.append((hl - off(hl, -0.8)) - circle((u, h / 2), R - 0.01, 28))
                if sg > 0:
                    out.append(circle((q, h / 2), r, 18))
    return cs_union(out) ^ rect(0, 0, L, h)


def spur_cs(c, r, n=9, t=0.9, a0=0.0):
    """A gear's outline: ``r`` to the roots, square-shouldered teeth."""
    out = [circle(c, r, 32)]
    for k in range(n):
        a = a0 + 2 * math.pi * k / n
        out.append(poly([(-0.65, r - 0.4), (0.65, r - 0.4), (0.45, r + t), (-0.45, r + t)]).rotate(math.degrees(a) - 90).translate(c))
    return cs_union(out)


def caliper_cs(h, w=4.2, t=0.9):
    """Outside calipers, standing on their points: two bowed legs from one pivot."""
    top = h - 1.1
    leg = lambda sg: curve(lambda s: (sg * (w / 2) * math.sin(min(1.0, s * 1.18) * math.pi * 0.72) ** 0.8 * (1.0 if s < 0.7 else 1 - 1.5 * (s - 0.7)), top - (top - t / 2) * s), 0.02, 1.0, t, 16)
    return leg(-1) + leg(1) + circle((0, top), 1.1, 18)


def frieze_office(L, h):
    """The office eave: calipers and gears by turns between two fillets."""
    out = []
    us = _row(L, 6.4, 0.4)
    for i, u in enumerate(us):
        if i % 2 == 0:
            out.append(caliper_cs(h - 0.3, 4.4).translate((u, 0.15)))
        else:
            out.append(spur_cs((u, h / 2), h / 2 - 1.25) - circle((u, h / 2), 0.7, 14))
    return cs_union(out)


def spanner_cs(L, r=1.9, t=1.3, a=20.0):
    """A double-ended spanner lying along u, its jaws turned opposite ways."""
    out = [bar((r, 0), (L - r, 0), t)]
    for x, sg in ((r, -1), (L - r, 1)):
        jaw = circle((0, 0), r, 24) - poly([(sg * 0.2, -0.75), (sg * 9, -0.75), (sg * 9, 0.75), (sg * 0.2, 0.75)]).rotate(a)
        out.append(jaw.translate((x, 0)))
    return cs_union(out)


def frieze_tower(L, h):
    """The tower's eave: double-ended spanners laid end to end, a hexagon nut between each two."""
    out = []
    n = max(2, int(round(L / 12.6)))
    p = L / n
    for i in range(n):
        out.append(spanner_cs(p - 4.4, 2.0, 1.4, 20.0 if i % 2 else -20.0).translate((p * i + 0.6, h / 2)))
        c = (p * (i + 1) - 1.9, h / 2)
        out.append(hexa(c, 1.75) - circle(c, 0.7, 14))
    return cs_union(out)


# ------------------------------------------------------------------ flat two-colour tiles
def tile_panel(w=13.6, h=6.2):
    """The tile picture under a shop window: a big pulley in the middle, quarter gears in the corners, squares in
    squares either side. (board, relief)"""
    b = rect(-w / 2, 0, w / 2, h)
    c = h / 2
    out = [band(b, -0.6, 0.0), circle((0, c), 1.75, 28) - circle((0, c), 0.9, 24)]
    for sg in (-1, 1):
        u = sg * w * 0.33
        sq = poly([(u - 2.0, c), (u, c - 2.0), (u + 2.0, c), (u, c + 2.0)])
        out += [sq - off(sq, -0.75)]
    return b, cs_union(out)


def plaque_drill(w=3.6, h=9.6):
    """A pier's tile: a twist drill standing on its point, a hexagon collar at its head."""
    b = poly([(-w / 2, 0.8), (-w / 2 + 0.8, 0), (w / 2 - 0.8, 0), (w / 2, 0.8), (w / 2, h - 0.8), (w / 2 - 0.8, h), (-w / 2 + 0.8, h), (-w / 2, h - 0.8)])
    body = poly([(0, 0.7), (0.95, 1.8), (0.95, h - 2.6), (-0.95, h - 2.6), (-0.95, 1.8)])
    fl = cs_union([bar((-1.6, v), (1.6, v + 1.5), 0.8) for v in np.arange(1.0, h - 4.2, 2.1)])
    return b, (body - fl) + hexa((0, h - 1.9), 1.3)


def rain_head(H=42.8, w=8.6):
    """A rain head on its pipe, printed on its back: (green solid, buff solid). v = 0 is the pipe's foot."""
    v0 = H - 9.4
    hop = poly([(-1.4, v0 - 0.6), (1.4, v0 - 0.6), (w / 2 - 0.4, v0 + 4.0), (w / 2 - 0.4, H - 1.4), (w / 2, H - 1.4), (w / 2, H), (-w / 2, H), (-w / 2, H - 1.4), (-w / 2 + 0.4, H - 1.4), (-w / 2 + 0.4, v0 + 4.0)])
    pipe = rect(-1.4, 0, 1.4, v0)
    straps = cs_union([rect(-1.7, v, 1.7, v + 1.6) for v in np.arange(7.0, v0 - 4.0, 9.0)])
    shoe = rect(-1.7, 0, 1.7, 2.4)
    lo = ext(hop + pipe + shoe + straps, 0.0, 2.4)
    nut = hexa((0, v0 + 5.2), 2.7)
    hi = ext((nut - circle((0, v0 + 5.2), 1.25, 20)) + rect(-w / 2 + 0.4, H - 1.0, w / 2 - 0.4, H - 0.2), 2.39, 3.2)
    return lo, hi


def clock(r=8.0):
    """A clock face in an eight-sided terracotta frame, ten to two: (board, relief)."""
    b = poly([((r + 1.9) * math.cos(a), (r + 1.9) * math.sin(a)) for a in np.arange(8) * math.pi / 4 + math.pi / 8])
    out = [b - circle((0, 0), r, 64)]
    for k in range(12):
        a = math.pi / 2 - k * math.pi / 6
        q0, q1 = (r - 2.6, r - 0.4) if k % 3 == 0 else (r - 1.7, r - 0.4)
        out.append(bar((q0 * math.cos(a), q0 * math.sin(a)), ((q1) * math.cos(a), (q1) * math.sin(a)), 1.1 if k % 3 == 0 else 0.8))
    hand = lambda a, L, w: poly([(-w / 2, -1.6), (w / 2, -1.6), (w * 0.65, L * 0.6), (0.3, L), (-0.3, L), (-w * 0.65, L * 0.6)]).rotate(-a)
    out += [hand(305, r * 0.5, 1.1), hand(60, r * 0.74, 0.9), circle((0, 0), 1.0, 16)]
    return b, cs_union([o for o in out if not o.is_empty()])


# ================================================================== windows and doors
def _seg(w, h, rs, n=21):
    r = w / 2
    q = (r * r + rs * rs) / (2 * rs)
    a0 = math.asin(r / q)
    return poly([(-r, 0.0), (r, 0.0)] + [(q * math.sin(a), h - q + q * math.cos(a)) for a in np.linspace(a0, -a0, n)])


def _basket(w, h, rs, n=33, p=2.5):
    """An opening under a flat basket arch (a superellipse)."""
    r = w / 2
    return poly([(-r, 0.0), (r, 0.0)] + [(r * math.copysign(abs(math.cos(a)) ** (2 / p), math.cos(a)), h - rs + rs * math.sin(a) ** (2 / p)) for a in np.linspace(0.0, math.pi, n)])


def _grid(op, us=(), vs=(), w=0.7):
    b = op.bounds()
    return cs_union([rect(u - w / 2, b[1], u + w / 2, b[3]) for u in us] + [rect(b[0], v - w / 2, b[2], v + w / 2) for v in vs])


def window_shop(w=10.6, h=22.0):
    """The shop floor: steel sash with a pivoted panel, under a bow that is a double-ended spanner bent over the
    head, each jaw closed on a hexagon nut; the sill a rack with its teeth down."""
    r = w / 2
    op = _seg(w, h, 1.8)
    us = [w * (k / 4 - 0.5) for k in (1, 2, 3)]
    vs = [h * k / 6 for k in range(1, 6)]
    vent = rect(us[0], vs[1], us[2], vs[3])
    grid = _grid(op, us, vs) + band(vent, -0.35, 0.65)
    jamb = rect(-r - 1.2, 0, r + 1.2, h - 1.2) + (op.offset(1.2, RND) ^ _above(h - 4))
    bow = (_seg(w + 4.4, h + 2.6, 2.4) - _seg(w + 1.4, h + 1.0, 2.0)) ^ _above(h - 1.4)
    jaws = cs_union([circle((sg * (r + 0.4), h + 0.2), 2.1, 26) for sg in (-1, 1)])
    nuts = cs_union([hexa((sg * (r + 0.4), h + 0.2), 1.35) - circle((sg * (r + 0.4), h + 0.2), 0.5, 10) for sg in (-1, 1)])
    key = rect(-1.3, h + 0.4, 1.3, h + 3.4)
    sill = rect(-r - 2.0, -1.2, r + 2.0, 0.05)
    teeth = cs_union([poly([(u - 0.85, -1.1), (u - 0.45, -2.3), (u + 0.45, -2.3), (u + 0.85, -1.1)]) for u in _row(w + 2.4, 2.3, 0.2)]).translate((-r - 1.2, 0))
    return _insert(op, op, [(grid, -0.6)], [(jamb - op, 0.6), (bow - op, 1.0), (jaws - op, 1.0), (nuts - op, 1.8), (key - op, 1.6), (sill, 1.6), (teeth, 1.0)], top=h + 3.4, bottom=-2.3)


def window_belt(w=10.4, h=21.0):
    """The office, downstairs: a basket-headed light in a loop of belting that runs round two small pulleys at the
    sill, swells over the head and closes on an idler at the crown."""
    r = w / 2
    op = _basket(w, h, 4.6)
    tl = h - 6.0
    grid = _grid(op, (-r + 2.7, r - 2.7), (tl * 0.5,)) ^ rect(-r, 0, r, tl)
    fan = cs_union([curve(lambda t, sg=sg: (sg * (0.4 + (r - 0.9) * t ** 1.3), tl + 5.4 * (1 - (1 - t) ** 1.8) * 0.9), 0.0, 1.0, 0.7, 12) for sg in (-1, 1)]) + bar((0, tl), (0, h), 0.7)
    grid = grid + rect(-r, tl - 0.45, r, tl + 0.45) + (fan ^ _above(tl))
    idl = (0.0, h + 3.3)
    H = lambda e: cs_union([hull([((sg * (r + 0.3), 0.6), 1.5 + e) for sg in (-1, 1)] + [((sg * (r - 3.0), h - 3.2), 4.4 + e) for sg in (-1, 1)]),
                            hull([((-1.6, h - 1.0), 2.0 + e), ((1.6, h - 1.0), 2.0 + e), (idl, 1.6 + e)])])
    under = H(0.0)
    belt = under - H(-0.85)
    pul = cs_union([circle((sg * (r + 0.3), 0.6), 1.5, 24) for sg in (-1, 1)])
    hub = cs_union([circle((sg * (r + 0.3), 0.6), 0.55, 12) for sg in (-1, 1)] + [circle(idl, 0.7, 14)])
    ring_ = circle(idl, 1.6, 24)
    sill = rect(-r + 0.9, -1.3, r - 0.9, 0.05)
    return _insert(op, op, [(grid, -0.6)], [(under - op, 0.6), (belt - op, 1.4), (pul - op, 1.0), (ring_ - op, 1.0), (hub - op, 1.8), (sill, 1.4)], top=h + 4.9, bottom=-1.3)


def window_caliper(w=9.6, h=16.0):
    """The office, upstairs: a shouldered light held in a great pair of outside calipers, their pivot over the
    head, their points turned in under the sill; a graduated arc between the legs."""
    r = w / 2
    s = 1.9
    op = poly([(-r, 0), (r, 0), (r, h - s)] + [(r - s + s * math.cos(a), h - s + s * math.sin(a)) for a in np.linspace(0, math.pi / 2, 7)] + [(-r + s - s * math.sin(a), h - s + s * math.cos(a)) for a in np.linspace(0, math.pi / 2, 7)] + [(-r, h - s)])
    grid = _grid(op, (0.0,), (h * 0.36, h * 0.72)) + _grid(op ^ _above(h * 0.72), (-r / 2, r / 2))
    piv = (0.0, h + 3.9)
    pts = [(0.0, h + 3.9), (2.4, h + 3.0), (4.7, h + 0.9), (6.2, h - 2.6), (6.55, h * 0.55), (6.3, h * 0.28), (6.2, 1.4), (5.6, -0.6), (4.3, -1.7)]
    t = np.linspace(0, 1, len(pts))
    P = np.array(pts)
    tt = np.linspace(0, 1, 33)
    from numpy import interp
    # smoothed through the points (Catmull-Rom)
    def cr(k):
        out = []
        for x in tt:
            i = min(int(x * (len(P) - 1)), len(P) - 2)
            f = x * (len(P) - 1) - i
            p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
            out.append(0.5 * ((2 * p1) + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (3 * p1 - p0 - 3 * p2 + p3) * f ** 3))
        return [(k * q[0], q[1]) for q in out]
    legs = cs_union([line(cr(k), 1.35) for k in (-1, 1)])
    plate = poly(cr(1) + cr(-1)[::-1])
    arc = curve(lambda a: (4.0 * math.sin(a), piv[1] - 4.3 * math.cos(a)), -0.72, 0.72, 0.8, 12) ^ _above(h + 0.3)
    nut = hexa(piv, 1.9)
    sill = rect(-r + 0.6, -1.2, r - 0.6, 0.05)
    jamb = op.offset(1.0, RND) ^ _above(0.0)
    return _insert(op, op, [(grid, -0.6)], [((plate + jamb) - op, 0.6), (legs - op, 1.4), (arc - op, 1.0), (nut - op, 1.4), (circle(piv, 0.9, 16), 2.0), (sill, 1.0)], top=h + 5.8, bottom=-2.4)


def window_drill(w=8.0, h=21.0):
    """The tower: a tall pair of lights under a pointed bow, a twist drill standing at each jamb, its flutes winding
    up to the point."""
    r = w / 2
    vs = h - 4.4
    op = poly([(-r, 0), (r, 0), (r, vs)] + [(r * (1 - t ** 1.7), vs + 4.4 * math.sin(t * math.pi / 2) ** 0.9) for t in np.linspace(0.06, 1, 13)] + [(-r * (1 - t ** 1.7), vs + 4.4 * math.sin(t * math.pi / 2) ** 0.9) for t in np.linspace(1, 0.06, 13)[1:]] + [(-r, vs)])
    grid = _grid(op, (0.0,), (vs / 4, vs / 2, vs * 3 / 4)) ^ rect(-r, 0, r, vs)
    grid = grid + rect(-r, vs - 0.45, r, vs + 0.45) + bar((0, vs), (0, h), 0.7)
    a = r + 1.45
    body = lambda sg: poly([(sg * a - 1.25, 0), (sg * a + 1.25, 0), (sg * a + 1.25, vs - 0.4), (sg * a, vs + 2.2), (sg * a - 1.25, vs - 0.4)])
    lands = lambda sg: cs_union([poly([(sg * a - 1.25, v), (sg * a + 1.25, v + sg * 1.6), (sg * a + 1.25, v + 1.0 + sg * 1.6), (sg * a - 1.25, v + 1.0)]) for v in np.arange(-0.8, h, 2.2)]) ^ body(sg)
    jam = body(-1) + body(1)
    fr = op.offset(1.3, RND) ^ _above(vs - 1.0)
    bow = fr - op.offset(0.45, RND)
    tip = poly([(-1.1, h + 0.6), (1.1, h + 0.6), (0.8, h + 2.8), (0.0, h + 4.0), (-0.8, h + 2.8)])
    chuck = cs_union([rect(sg * a - 1.6, -0.1, sg * a + 1.6, 2.4) for sg in (-1, 1)])
    sill = rect(-r - 2.9, -1.3, r + 2.9, 0.0)
    return _insert(op, op, [(grid, -0.6)], [(jam - op, 0.8), (lands(-1) + lands(1) - op, 1.4), (chuck - op, 1.6), (fr - op, 0.6), (bow - op, 1.2), (tip, 1.4), (sill, 1.6)], top=h + 4.0, bottom=-1.3)


def window_nut(r=4.9):
    """The gable of every tooth: a six-sided light in a great hexagon nut, the thread showing inside its rim."""
    op = hexa((0, 0), r)
    nut = hexa((0, 0), r + 2.9)
    cham = circle((0, 0), (r + 2.9) * math.cos(math.pi / 6) - 0.1, 48)
    g = hexa((0, 0), r - 0.9)
    bars = cs_union([bar((0, 0), (r * math.cos(a), r * math.sin(a)), 0.75) for a in np.arange(3) * 2 * math.pi / 3 + math.pi / 2])
    return _insert(op, g, [(bars, -0.6)], [(nut - op, 0.6), ((nut ^ cham) - op, 1.2), (band(op, 0.0, 0.9), 1.8)], top=r + 2.9, bottom=-r - 2.9)


def door_shop(w=17.0, h=24.4):
    """The dock doors: two boarded leaves hung from a rail on grooved wheels, boards running up to the middle like a
    chisel's point; four lights across the top of each pair."""
    r = w / 2
    op = rect(-r, 0, r, h)
    tl = h - 6.2
    L = [(sg, 0.3, r - 0.5) for sg in (-1, 1)]
    leaves = cs_union([rect(min(sg * a, sg * b), 0.3, max(sg * a, sg * b), h - 0.5) for sg, a, b in L])
    lights = cs_union([rect(min(sg * a, sg * b), tl + 1.0, max(sg * a, sg * b), h - 1.7) for sg in (-1, 1) for a, b in ((1.1, 3.9), (4.7, r - 1.3))])
    fld = cs_union([rect(min(sg * 1.1, sg * (r - 1.3)), 1.3, max(sg * 1.1, sg * (r - 1.3)), tl - 0.2) for sg in (-1, 1)])
    gro = cs_union([bar((sg * r, v), (0.0, v + r * 0.8), 0.45) for sg in (-1, 1) for v in np.arange(-6.0, tl, 1.9)]) ^ fld
    ring_ = cs_union([circle((sg * 1.75, tl * 0.5), 1.0, 16) for sg in (-1, 1)])
    jam = rect(-r - 1.3, 0, r + 1.3, h + 1.0)
    rail = rect(-r - 2.2, h + 1.0, r + 2.2, h + 2.4)
    wh = cs_union([circle((sg * u, h + 1.9), 1.5, 22) for sg in (-1, 1) for u in (2.4, r - 1.4)])
    hang = cs_union([rect(sg * u - 0.7, h - 1.0, sg * u + 0.7, h + 1.4) for sg in (-1, 1) for u in (2.4, r - 1.4)])
    guard = cs_union([rect(sg * (r + 1.2) - 1.1, 0, sg * (r + 1.2) + 1.1, 3.6) for sg in (-1, 1)])
    return _insert(op, lights, [(leaves - lights - gro, -0.6), (leaves ^ gro, -1.0), (ring_, 0.0)],
                   [(jam - op, 0.6), (rail, 1.0), (hang - op, 1.0), (wh, 1.4), (guard - op, 1.4)], top=h + 3.4, body=-1.0)


def door_time(w=9.0, h=22.6):
    """The hands' door in the tower's foot: a plank door with a round light, a cam for its latch, a lintel like a
    vernier scale."""
    r = w / 2
    op = rect(-r, 0, r, h)
    eye = hexa((0, h * 0.7), 2.5)
    leaf = rect(-r + 0.5, 0.3, r - 0.5, h - 0.5)
    gro = cs_union([rect(-r + 1.1, v - 0.22, r - 1.1, v + 0.22) for v in np.arange(2.6, h - 1.4, 2.0)]) - off(eye, 1.2)
    cam = hull([((r - 2.0, h * 0.42), 1.1), ((r - 3.6, h * 0.42 - 1.0), 0.55)])
    jam = rect(-r - 1.3, 0, r + 1.3, h + 0.4)
    lint = rect(-r - 2.2, h + 0.2, r + 2.2, h + 3.4)
    tk = cs_union([rect(u - 0.4, h + (1.6 if k % 2 else 0.8), u + 0.4, h + 3.4) for k, u in enumerate(np.linspace(-r - 1.4, r + 1.4, 9))])
    return _insert(op, eye, [(leaf - eye - gro, -0.6), (leaf ^ gro, -1.0), (off(eye, 1.0) - eye, -0.2), (cam, 0.0)], [(jam - op, 0.6), (lint, 0.8), (tk, 1.4)], top=h + 3.4, body=-1.0)


def door_office(w=11.0, h=25.0):
    """The great door on the corner: two leaves under a round head; in each leaf a long light drawn in like a
    caliper's waist, a hexagon in the panel under it, a hand wheel in the fanlight."""
    r = w / 2
    vs = h - r
    op = rect(-r, 0, r, vs) + (circle((0, vs), r, 64) ^ _above(vs - 0.1))
    tl = vs - 0.6
    leaves = cs_union([rect(min(sg * 0.25, sg * (r - 0.5)), 0.3, max(sg * 0.25, sg * (r - 0.5)), tl) for sg in (-1, 1)])
    u = (r + 0.1) / 2
    def waist(c):
        P = [(1.45 - 0.55 * math.sin(math.pi * t) ** 2, 7.6 + (tl - 9.0) * t) for t in np.linspace(0, 1, 17)]
        return poly([(c + a, v) for a, v in P] + [(c - a, v) for a, v in P[::-1]])
    lt = waist(u) + waist(-u)
    fan = (circle((0, vs), r - 0.7, 48) ^ _above(vs + 0.7))
    wheel = circle((0, vs), 1.7, 24) + cs_union([bar((0, vs), (r * math.cos(a), vs + r * math.sin(a)), 0.75) for a in np.linspace(0, math.pi, 5)[1:-1]])
    pan = cs_union([rect(sg * u - 1.75, 1.2, sg * u + 1.75, 6.4) for sg in (-1, 1)])
    hx = cs_union([hexa((sg * u, 3.8), 1.35) for sg in (-1, 1)])
    knob = cs_union([circle((sg * 0.95, 9.4), 0.55, 10) for sg in (-1, 1)])
    return _insert(op, lt + fan, [(leaves - lt, -0.6), (band(pan, -0.55, 0.0), -0.2), (hx, -0.2), (band(lt, 0.0, 0.7) ^ leaves, -0.2), (wheel ^ fan.offset(0.2), -0.6),
                                  (rect(-r, tl - 0.3, r, tl + 1.3), 0.0), (knob, 0.0)],
                   [((op.offset(1.0, RND) ^ _above(0.0)) - op, 0.6)], top=h + 1.0)


# ================================================================== the office corner's portal and the signs
def portal(door, W=26.6, lift=0.6):
    """The terracotta round the office door, printed on its back: (green solid, buff solid). Lead screws for
    columns with hexagon nuts for caps, half a great gear for the arch, OFFICE on the lintel, the head stepping up
    to a gauge disc."""
    vs = 19.5 + lift                                 # (the door stands on a step)
    land = door["landing"].offset(0.3, MIT, 4.0).translate((0.0, lift))
    land = land + rect(land.bounds()[0], -1, land.bounds()[2], lift + 0.1)
    out = rect(-W / 2, 0, W / 2, 36.4) + rect(-W / 2 + 2.0, 36.3, W / 2 - 2.0, 38.2) + rect(-W / 2 + 5.4, 38.1, W / 2 - 5.4, 40.6) + (circle((0, 38.8), 4.8, 40) ^ _above(38.0))
    base = out - land
    a = W / 2 - 3.0
    hi = []
    for sg in (-1, 1):
        col = rect(sg * a - 1.6, 5.0, sg * a + 1.6, vs + 3.4)
        thr = cs_union([bar((sg * a - 2.6, v), (sg * a + 2.6, v + 1.3), 1.0) for v in np.arange(3.0, 26.0, 2.0)]) ^ col
        hi += [thr, rect(sg * a - 2.5, 0.4, sg * a + 2.5, 4.2), hexa((sg * a, vs + 5.6), 2.5) - circle((sg * a, vs + 5.6), 1.0, 16)]
    # half a gear: the ring stands on the springing line, its teeth outwards
    R0 = 7.3
    ring_ = circle((0, vs), R0 + 1.3, 64) - circle((0, vs), R0, 64)
    teeth = cs_union([poly([(-0.95, R0 + 1.0), (0.95, R0 + 1.0), (0.6, R0 + 2.4), (-0.6, R0 + 2.4)]).rotate(math.degrees(t) - 90).translate((0, vs)) for t in np.linspace(0.12, math.pi - 0.12, 11)])
    hi.append(((ring_ + teeth) ^ _above(vs)) - cs_union([rect(sg * a - 2.3, 0, sg * a + 2.3, 60) for sg in (-1, 1)]))
    hi.append(rect(-W / 2 + 0.5, 29.9, W / 2 - 0.5, 30.7))
    hi.append(text("OFFICE", 4.3, 0.76, 0.8, 1.0).translate((0.0, 31.5)))
    hi.append(rect(-W / 2 + 2.5, 36.6, W / 2 - 2.5, 37.4))
    disc = circle((0, 39.7), 3.2, 32)
    hi.append(disc - circle((0, 39.7), 2.3, 28))
    hi.append(bar((0, 39.7), (1.1, 41.0), 0.8) + circle((0, 39.7), 0.7, 14))
    rl = cs_union(hi) ^ (off(out, -0.35) - land)
    return ext(base, 0.0, 2.4), ext(rl, 2.39, 3.2), base


def emblem(w=22.0, h=13.4):
    """The parapet's crest on the corner: a stepped tile with the date under half a gear: (board, relief)."""
    b = rect(-w / 2, 0, w / 2, 7.4) + rect(-w / 2 + 3.2, 0, w / 2 - 3.2, 10.0) + (circle((0, 8.0), 5.6, 40) ^ _above(5.0))
    out = [band(b, -0.75, 0.0) - rect(-3.9, 7.0, 3.9, 9.0), text("1912", 4.8, 0.66, 0.85, 1.3).translate((0, 1.6))]
    g = spur_cs((0, 8.0), 2.7, 12, 0.9) ^ _above(7.6)
    return b, cs_union(out + [g - circle((0, 8.0), 1.2, 18)])


def roof_sign(W=68.0):
    """CALLOWAY over MACHINE WORKS: (board, relief)."""
    b = rect(-W / 2, 0, W / 2, 18.6) + rect(-W / 2 + 7.0, 18.5, W / 2 - 7.0, 20.8)
    for sg in (-1, 1):
        b = b - circle((sg * W / 2, 18.6), 2.0, 24) - circle((sg * W / 2, 0), 2.0, 24)
    rl = band(b, -1.5, -0.7) + text("CALLOWAY", 8.0, 0.76, 1.35, 1.35).translate((0, 8.3)) + text("MACHINE WORKS", 4.4, 0.78, 0.85, 1.05).translate((0, 2.5))
    return b, rl


def sign_stand(W=60.0, H=32.0, D=15.0, foot=17.0):
    """What the roof sign is glued to: a solid back on a wide seat, four raking stays behind, printed standing.
    The back's front face is y = 0; up to ``foot`` it carries ribs, a rail over them, on which the sign rests."""
    out = [box([-W / 2, 0, 0], [W / 2, D, 2.0]), box([-W / 2, 0, 0], [W / 2, 2.4, H])]
    A = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    for x in (-W / 2 + 4.0, -W / 6, W / 6, W / 2 - 4.0):
        out.append(M.extrude(poly([(2.0, 1.9), (D - 0.6, 1.9), (D - 0.6, 3.0), (3.2, H - 0.8), (2.0, H - 0.8)]), 2.4).transform(A).translate([x - 1.2, 0, 0]))
    out += [box([x - 0.8, -1.2, 0], [x + 0.8, 0.1, foot]) for x in np.linspace(-W / 2 + 0.8, W / 2 - 0.8, 13)]
    out.append(M.hull_points([(x, y, z) for x in (-W / 2, W / 2) for y, z in ((0.1, foot - 3.2), (0.0, foot - 3.2), (-1.6, foot - 1.6), (-1.6, foot), (0.1, foot))]))
    return many(out)


# ================================================================== the roof
def light(L, H, seed=0):
    """One tooth's north light, flat on its glass: (pale glass, green iron). Five bays between lead-screw
    mullions; along every bay runs a line shaft with a pulley, its belt going down to a countershaft on the sill;
    curved brackets in the upper corners. u from 0 to L, v from 0 (the foot) to H."""
    n = 5
    mw = 2.6
    fr = rect(0, 0, L, H) - rect(1.8, 3.6, L - 1.8, H - 2.6)
    bays = [(1.8 + (L - 3.6) * k / n, 1.8 + (L - 3.6) * (k + 1) / n) for k in range(n)]
    mul = cs_union([rect(b - mw / 2, 0, b + mw / 2, H) for _, b in bays[:-1]])
    lo, sh, orn, mid = [], [], [], []
    vs = H * 0.66
    for a, b in bays:
        a, b = a + (mw / 2 if a > 2 else 0), b - (mw / 2 if b < L - 2 else 0)
        m = max(3, int(round((b - a) / 5.0)))
        lo += [rect(a + (b - a) * i / m - 0.4, 3.0, a + (b - a) * i / m + 0.4, H - 2.0) for i in range(1, m)]
        lo += [rect(a, v - 0.4, b, v + 0.4) for v in (3.6 + (vs - 3.6) * 0.5,)]
        c = (a + b) / 2
        mid.append(c)
        sh.append(rect(a, vs - 0.75, b, vs + 0.75))
        q = (c + 0.0, 3.4)
        hl = hull([((c, vs), 3.3), (q, 1.9)])
        orn.append((hl - off(hl, -0.9)))
        orn.append(circle((c, vs), 3.3, 32) - circle((c, vs), 2.35, 28))
        orn.append(circle((c, vs), 1.35, 20))
        orn.append(circle(q, 1.9, 20) ^ _above(1.0))
        orn += [bar((c, vs), (c + 2.9 * math.cos(t), vs + 2.9 * math.sin(t)), 0.8) for t in (math.pi / 2, math.pi / 2 + 2 * math.pi / 3, math.pi / 2 - 2 * math.pi / 3)]
        for x, sg in ((a, 1), (b, -1)):
            t = 6.0
            br = poly([(x - sg * 0.1, H - 2.0), (x + sg * t, H - 2.0)] + [(x + sg * (t - t * math.sin(w)), H - 2.6 - t * (1 - math.cos(w)) * 0.95) for w in np.linspace(0, math.pi / 2, 9)])
            orn.append(br)
    thr = cs_union([bar((b - 2.2, v), (b + 2.2, v + 1.1), 0.9) for _, b in bays[:-1] for v in np.arange(4.4, H - 4.0, 2.0)]) ^ mul
    bolts = cs_union([hexa((u, 1.8), 0.95) for u in _row(L, 5.2, 1.4)])
    glass = ext(rect(0, 0, L, H), 0.0, 0.6)
    ir = ext(fr + mul, 0.59, 2.2) + ext(cs_union(lo), 0.59, 1.4) + ext(cs_union(sh), 0.59, 1.8) + ext(cs_union(orn) ^ rect(0, 0, L, H), 0.59, 2.2)
    ir = ir + ext(thr, 2.19, 2.6) + ext(rect(0, H - 1.4, L, H), 2.19, 2.6)
    hubs = ext(cs_union([circle((c, vs), 1.35, 20) for c in mid]), 2.19, 3.0)
    return glass, ir + hubs


def slope(L, W, seed=0):
    """A tooth's back: corrugated sheets in three lapped courses with washered bolts along the purlins, printed
    flat. u from 0 to L along the ridge, v up the slope from 0 to W, w = 0 the underside."""
    rng = np.random.default_rng(seed)
    t = 1.4
    p = 2.0
    out = [ext(rect(0, 0, L, W), 0.0, t - 0.4)]
    n = 3
    for k in range(n):
        v0, v1 = W * k / n, W * (k + 1) / n
        d = 0.2 * (n - 1 - k)                      # each course tucks under the one above ... so the lower is thinner
        out.append(ext(rect(0, v0, L, v1 + 0.01), 0.0, t + 0.4 - d))
        ribs = cs_union([rect(u, v0 + (0.0 if k else 0.0), u + 1.1, v1 - 0.4 if k < n - 1 else v1) for u in np.arange(0.45, L - 0.8, p)])
        out.append(ext(ribs, 0.1, t + 0.8 - d))
    m = many(out)
    bolts = [circle((u, v), 0.62, 10) for v in (W * 0.17, W * 0.5, W * 0.83) for u in np.arange(0.45 + 0.55 + 3 * p, L - 2, 6 * p)]
    return m + ext(cs_union(bolts), 0.1, t + 1.2)


def drum(r=3.3, h=7.6):
    """A roof ventilator: a drum, a storm band and a cone."""
    return M.revolve(poly([(0, 0), (r + 0.5, 0), (r + 0.5, 0.8), (r - 0.5, 1.8), (r - 0.5, 2.6), (r + 0.4, 3.5), (r + 0.4, 5.0), (r - 0.3, 5.0), (0.9, h - 0.4), (0.7, h), (0, h)]), 28)


def ridge(L, w=9.6, n=4):
    """The cap along a tooth's top, printed standing: a moulding with a cable roll and four ventilators on it."""
    prof = [(-w / 2 + 0.6, 0), (w / 2 - 0.6, 0), (w / 2, 0.6), (w / 2, 1.4), (w / 2 - 1.4, 2.2), (-w / 2 + 1.4, 2.2), (-w / 2, 1.4), (-w / 2, 0.6)]
    A = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    m = M.extrude(poly(prof), L).transform(A)
    us = [L * (k + 0.5) / n for k in range(n)]
    d = drum()
    roll = M.extrude(poly([(-1.2, 2.0), (1.2, 2.0), (1.2, 2.8), (0.6, 3.4), (-0.6, 3.4), (-1.2, 2.8)]), L - 1.2).transform(A).translate([0, 0.6, 0])
    clips = [box([-1.7, y - 0.5, 2.0], [1.7, y + 0.5, 3.0]) for y in np.arange(5.0, L - 3, 6.5) if min(abs(y - u) for u in us) > 4.6]
    return many([m, roll] + clips + [d.translate([0, u, 2.1]) for u in us])


# ================================================================== the tank and its tower
def tank(r=14.6, H=22.0, n=36):
    """The sprinkler tank: staves, hoops with their lugs, a chime at the foot. Printed standing."""
    m = M.cylinder(H, r, r, 72)
    g = [box([-0.2, 0, 0.8], [0.2, 0.55, H + 1]).translate([0, r - 0.4, 0]).rotate([0, 0, 360.0 * k / n]) for k in range(n)]
    m = m - many(g)
    hoop = M.revolve(poly([(r - 1, -0.8), (r, -0.8), (r + 0.7, -0.1), (r + 0.7, 0.7), (r - 1, 0.7)]), 72)
    zs = [2.4, 5.2, 8.6, 12.8, 17.6]
    lug = M.hull_points([(x, y, z) for x in (-1, 1) for y, z in ((r - 0.6, -0.8), (r, -0.8), (r + 1.2, 0.4), (r + 1.2, 0.9), (r - 0.6, 0.9))])
    out = [m]
    for i, z in enumerate(zs):
        out.append(hoop.translate([0, 0, z]))
        out += [lug.rotate([0, 0, 40.0 * i + 180 * k + 20]).translate([0, 0, z]) for k in (0, 1)]
    return many(out)


def tank_roof(r=14.6):
    """Its cone of boards with a hexagon hatch and a nut for finial, hollow under."""
    m = M.revolve(poly([(0, 0), (r + 1.8, 0), (r + 1.8, 0.8), (3.2, 9.4), (3.2, 10.4), (0, 10.4)]), 72)
    g = [box([-0.2, 3.8, -1], [0.2, r + 3, 20]).rotate([0, 0, 15.0 * k]) for k in range(24)]
    cone = M.revolve(poly([(0, -1), (r + 3.0, -1), (r + 3.0, -0.35 + 0.0), (r + 1.8, 0.45), (3.2, 9.05), (0, 9.05)]), 72)
    m = (m - many(g)) + (m ^ cone)
    return m + slab(hexa((0, 0), 3.0), 10.3, 12.0) + slab(hexa((0, 0), 2.0), 11.9, 13.0) + M.cylinder(1.4, 1.5, 1.0, 20).translate([0, 0, 12.9])


def tank_stand(r=13.4, h=9.0):
    """The tank's stand: a drum of plate with eight tall slots under pointed heads, a flange top and bottom."""
    m = M.revolve(poly([(r - 2.6, 0), (r + 0.8, 0), (r + 0.8, 1.0), (r, 1.8), (r, h - 2.0), (r + 1.0, h - 1.0), (r + 1.0, h), (r - 2.6, h)]), 72)
    a = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 99.0], [0, 1.0, 0, 0]])
    s = M.extrude(poly([(-2.2, 1.8), (2.2, 1.8), (2.2, h - 4.4), (0.3, h - 2.4), (-0.3, h - 2.4), (-2.2, h - 4.4)]), 198.0).transform(a)
    return m - many([s.rotate([0, 0, 22.5 + 45.0 * k]) for k in range(4)])


def bracket(h=6.0, d=5.0, t=1.8):
    """A solid crown bracket shaped like a cam: its outline for the side (y out, z up)."""
    return poly([(-0.6, 0.0), (0.0, 0.0)] + [(d * math.sin(a) ** 1.4, h * (1 - math.cos(a)) * 0.92) for a in np.linspace(0.12, math.pi / 2, 12)] + [(d, h), (-0.6, h)])


# ================================================================== the yard
def crate(w, d, h, seed=0):
    """A packing case: battens round three edges, boards let in, a diagonal on two sides."""
    m = box([-w / 2, -d / 2, 0], [w / 2, d / 2, h])
    cut = []
    for ax, L, D in (("x", w, d), ("y", d, w)):
        pan = rect(-L / 2 + 1.1, 1.1, L / 2 - 1.1, h - 1.1)
        dg = bar((-L / 2 + 0.6, 0.6), (L / 2 - 0.6, h - 0.6), 1.2) if seed % 2 == 0 else bar((L / 2 - 0.6, 0.6), (-L / 2 + 0.6, h - 0.6), 1.2)
        sunk = pan - dg
        prism = ext(sunk, 0.0, 2.0)
        bd = ext(cs_union([rect(-L, v, L, v + 0.2) for v in np.arange(2.8, h - 1.4, 2.0)]) ^ sunk, -0.35, 2.0)
        P = (prism.translate([0, 0, -0.5]) + bd.translate([0, 0, -0.5]))
        for s in (1, -1):
            A = np.array([[-s * 1.0, 0, 0, 0], [0, 0, s * 1.0, s * D / 2], [0, 1.0, 0, 0]]) if ax == "x" else np.array([[0, 0, s * 1.0, s * D / 2], [s * 1.0, 0, 0, 0], [0, 1.0, 0, 0]])
            cut.append(P.transform(A))
    top = [box([-w, y, h - 0.4], [w, y + 0.4, h + 1]) for y in np.arange(-d / 2 + 2.2, d / 2 - 1, 2.2)]
    return m - many(cut) - many(top)


def crates(kind=0):
    """Two piles of cases, each pile one piece."""
    if kind == 0:
        L = [(15, 10, 9, 0, 0, 0, 0), (10, 8, 7, -1.6, 0.4, 9, 6), (8, 8, 6.4, 11.2, 0.4, 0, -8)]
    else:
        L = [(9, 9, 8, 0, 0, 0, 4), (9, 9, 8, 9.6, -0.2, 0, -3), (11, 7.4, 6, 4.6, 0, 8, 2)]
    return many([crate(w, d, h, i).rotate([0, 0, a]).translate([x, y, z - (0.05 if z else 0)]) for i, (w, d, h, x, y, z, a) in enumerate(L)])


def drums():
    """Five oil drums on one pallet, one lying across the top in the hollow of the rest."""
    r, h = 3.4, 10.0
    d = M.revolve(poly([(0, 0), (r, 0), (r, 3.0), (r + 0.35, 3.35), (r, 3.7), (r, 6.4), (r + 0.35, 6.75), (r, 7.1), (r, h), (r - 0.7, h), (r - 0.7, h - 0.4), (0, h - 0.4)]), 28)
    P = [(-3.6, -3.6), (3.6, -3.6), (-3.6, 3.6), (3.6, 3.6)]
    m = many([d.translate([x, y, 1.6]) for x, y in P] + [box([-8, -8, 0], [8, 8, 1.7])])
    top = d.translate([0, 0, 1.6 + h - 0.05]).rotate([0, 0, 15])
    return m + top.translate([0, 0, 0]) - many([box([-0.2 + x, -9, 1.3], [0.2 + x, 9, 1.8]) for x in (-5.4, 0, 5.4)])


def lathe():
    """An engine lathe for the skid: bed on two box legs, headstock with its cone pulley, chuck, carriage and
    tailstock, all one block. Stands on z = 0, along x."""
    Y = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    leg = poly([(-3.4, 0), (3.4, 0), (2.6, 1.0), (2.3, 5.2), (-2.3, 5.2), (-2.6, 1.0)])
    out = [M.extrude(leg.translate((x, 0)), 6.0).transform(Y).translate([0, -3.0, 0]) for x in (-11.0, 11.0)]
    out.append(box([-8.0, -2.2, 0], [8.0, 2.2, 5.0]))                                     # the chip pan's body, so the bed is not a bridge
    out.append(box([-15.0, -3.0, 4.9], [15.0, 3.0, 7.4]))
    out.append(box([-14.6, -3.0, 7.3], [-6.0, 3.0, 9.0]))
    X = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    def cyl(x0, x1, r):
        c = circle((0, 0), r, 28) + rect(-r * 0.71, -r - 2.0, r * 0.71, 0)
        return M.extrude(c, x1 - x0).transform(X).translate([x0, 0, 11.4]) ^ box([-20, -9, 7.0], [20, 9, 30])
    out += [cyl(-14.4, -12.8, 3.0), cyl(-12.9, -11.1, 3.8), cyl(-11.2, -9.4, 3.0), cyl(-9.5, -7.6, 2.2), cyl(-7.7, -6.4, 3.0), cyl(-6.5, -3.6, 3.9)]
    out.append(cyl(-3.7, 8.4, 1.5))
    out.append(M.hull_points([(x, y, z) for x, z in ((8.0, 7.3), (14.0, 7.3), (13.0, 13.0), (8.0, 13.0)) for y in (-2.2, 2.2)]))
    out.append(M.hull_points([(x, y, z) for x, z in ((1.0, 7.3), (6.0, 7.3), (5.4, 10.4), (1.6, 10.4)) for y in (-3.6, 2.4)]))
    out.append(M.hull_points([(x, y, z) for x in (1.4, 5.6) for y, z in ((-2.0, 3.2), (-3.6, 4.8), (-3.6, 8.0), (-2.0, 8.0))]))      # the apron, sloped under
    out.append(M.extrude(circle((0, 0), 1.6, 20), 0.9).transform(np.array([[1.0, 0, 0, 3.5], [0, 0, -1.0, -3.5], [0, 1.0, 0, 6.9]])))
    return many(out)


def screws(L=26.0):
    """Lead screws laid up in a cradle, three and two and one."""
    r = 1.7
    X = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    one = M.extrude(circle((0, 0), r, 20), L).transform(X)
    th = many([M.extrude(circle((0, 0), r + 0.35, 20), 0.6).transform(X).translate([x, 0, 0]) for x in np.arange(3.0, L - 3, 1.3)])
    s = (one + th).translate([-L / 2, 0, 0])
    p = 2 * r + 0.5
    out = []
    for k, n in enumerate((3, 2, 1)):
        for i in range(n):
            out.append(s.translate([0, (i - (n - 1) / 2) * p, r - 0.1 + k * p * 0.82]))
    fill = [box([x - 1.1, -p * 1.5, -0.1], [x + 1.1, p * 1.5, 2.2]) for x in (-L / 2 + 2.6, L / 2 - 2.6)]
    core = M.hull_points([(x, y, z) for x in (-L / 2 + 1.0, L / 2 - 1.0) for y, z in ((-p, 0.0), (p, 0.0), (-p / 2, p * 0.82 + r), (p / 2, p * 0.82 + r), (0, p * 1.64 + r * 0.6))])
    return many(out + fill + [core])


def press():
    """A fly press: a heavy C frame, its screw through the head, a weighted wheel on top. Stands on z = 0."""
    Y = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    c = poly([(-5.0, 0), (5.0, 0), (5.0, 3.0), (0.6, 3.6), (0.6, 5.6), (-1.0, 7.0), (-1.0, 8.2), (0.2, 10.0), (3.0, 12.6), (4.6, 12.6), (4.6, 16.4), (-2.0, 16.4), (-4.6, 13.0), (-5.0, 8.0)])
    m = M.extrude(c, 5.0).transform(Y).translate([0, -2.5, 0]) + M.hull_points([(x, y, z) for x, y, z in ((-6, -4, 0), (6, -4, 0), (-6, 4, 0), (6, 4, 0), (-5.4, -3.4, 1.6), (5.4, -3.4, 1.6), (-5.4, 3.4, 1.6), (5.4, 3.4, 1.6))])
    ram = box([1.7, -1.3, 2.9], [4.4, 1.3, 13.0])                                           # the ram down on its work: nothing hangs
    wh = M.cylinder(2.0, 1.6, 1.6, 24).translate([3.0, 0, 16.3]) + M.revolve(poly([(0, 18.0), (1.6, 18.0), (4.4, 20.4), (4.4, 21.8), (3.6, 21.8), (3.6, 21.0), (0, 21.0)]), 32).translate([3.0, 0, 0])
    return m + ram + wh


def hobgear(r=6.6, h=3.6, n=16):
    """A blank with its teeth cut, a keyed hub, four round holes: lies flat."""
    cs = spur_cs((0, 0), r, n, 1.2) - cs_union([circle((r * 0.62 * math.cos(a), r * 0.62 * math.sin(a)), 1.15, 18) for a in np.arange(4) * math.pi / 2])
    return slab(cs, 0, h) + slab(circle((0, 0), 2.4, 28), h - 0.01, h + 1.4) - box([-0.45, 0.0, h - 1.0], [0.45, 1.5, h + 3]) - M.cylinder(9, 1.1, 1.1, 20).translate([0, 0, h - 1.0])


def skid(cs, h=2.0):
    """A steel-shod sled under the machines: three long bearers and cross boards."""
    b = cs.bounds()
    m = slab(cs, 0, h)
    gro = [box([b[0] - 1, y - 0.2, h - 0.4], [b[2] + 1, y + 0.2, h + 1]) for y in np.linspace(b[1], b[3], 5)[1:-1]]
    nose = [M.hull_points([(x, y, z) for y in (b[1] - 1, b[3] + 1) for x, z in ((xe, -0.1), (xe + sg * 1.4, -0.1), (xe, 1.0))]) for xe, sg in ((b[0] - 0.01, 1), (b[2] + 0.01, -1))]
    return m - many(gro + nose)


def gantry_side(h=30.0, w=20.0, t=3.0):
    """One end of the yard gantry, flat: an A of timbers on a long sill, a pocket for the beam at its top."""
    legs = bar((-w / 2 + 2.2, 1.5), (-2.4, h - 2.0), t, 4) + bar((w / 2 - 2.2, 1.5), (2.4, h - 2.0), t, 4)
    cs = legs + rect(-w / 2, 0, w / 2, 3.0) + rect(-w * 0.29, h * 0.40, w * 0.29, h * 0.40 + 2.8) + rect(-4.4, h - 6.4, 4.4, h + 2.6)
    return cs - rect(-1.65, h - 2.6, 1.65, h + 9)


def gantry_beam(L=58.0, x=8.0):
    """The gantry's I-beam with its trolley, chain and hook block, one flat outline: (body, raised irons)."""
    b = rect(-L / 2, 0, L / 2, 5.2)
    tro = rect(x - 4.2, -2.6, x + 4.2, 0.2) + rect(x - 1.5, -6.0, x + 1.5, -2.4)
    blk = hull([((x, -7.6), 3.0), ((x, -5.6), 2.4)])
    hk = curve(lambda a: (x + 2.0 * math.cos(a), -12.6 + 2.2 * math.sin(a)), math.pi / 2, -math.pi * 0.95, 1.7, 18) + bar((x, -7.6), (x, -10.4), 1.9)
    body = b + tro + blk + hk
    fl = rect(-L / 2 + 5.0, 0.0, L / 2 - 5.0, 1.0) + rect(-L / 2 + 5.0, 4.2, L / 2 - 5.0, 5.2)
    webs = cs_union([rect(u - 0.5, 0, u + 0.5, 5.2) for u in np.linspace(-L / 2 + 9.0, L / 2 - 9.0, 7)])
    wh = cs_union([circle((x + sg * 2.4, -0.2), 1.5, 20) for sg in (-1, 1)]) + (circle((x, -7.6), 1.9, 24) - circle((x, -7.6), 0.8, 14))
    return body, fl + webs + wh


def coal_pocket(w=24.0, d=15.0, h=30.0):
    """A coal pocket: a boarded hopper on two solid end walls, its floor falling to a gate at the front. Open at
    the top. Printed standing."""
    t = 2.0
    m = box([-w / 2, 0, 0], [w / 2, d, h])
    X = np.array([[0, 0, 1.0, -w / 2 - 1], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    # what is open under the hopper: a passage, its soffit at 45 degrees
    q = h - 20.4                                       # (six deep: the back stands solid under the bin)
    under = M.extrude(poly([(-1, -1), (6.0, -1), (6.0, q - 6.0), (0.0, q), (-1, q)]), w + 2).transform(X) ^ box([-w / 2 + 3.2, -5, -5], [w / 2 - 3.2, d + 5, h])
    inside = M.hull_points([(x, y, z) for x in (-w / 2 + t, w / 2 - t) for y, z in ((t, h - 11.0), (d - t, h - 11.0), (t, h + 1), (d - t, h + 1))])
    m = m - under - inside
    # boards on the hopper, posts on the end walls
    g = []
    for z in np.arange(h - 12.4, h - 0.6, 2.4):
        g += [box([-w, -1, z], [w, 0.4, z + 0.2]), box([-w, d - 0.4, z], [w, d + 1, z + 0.2]), box([-w, -1, z], [-w / 2 + 0.4, d + 1, z + 0.2]), box([w / 2 - 0.4, -1, z], [w, d + 1, z + 0.2])]
    m = m - many(g)
    posts = []
    for x in (-w / 2, w / 2):
        for y in (0.0, d - 2.2):
            posts.append(box([x - 0.7, y, 0], [x + 0.7, y + 2.2, h + 0.6]))
    gate = M.hull_points([(x, y, z) for x in (-3.2, 3.2) for y, z in ((0.5, h - 14.0), (-0.1, h - 14.0), (-1.4, h - 12.7), (-1.4, h - 9.4), (-0.1, h - 8.6), (0.5, h - 8.6))])
    return m + many(posts) + gate


def coal(w, d, h=4.6, seed=5):
    """The coal that fills it: a flat-bottomed heap of lumps."""
    rng = np.random.default_rng(seed)
    base = M.hull_points([(x * w / 2, y * d / 2, 0) for x in (-1, 1) for y in (-1, 1)] + [(x * w / 2, y * d / 2, 1.2) for x in (-1, 1) for y in (-1, 1)] + [(x * w * 0.2, y * d * 0.16, h) for x in (-1, 1) for y in (-1, 1)])
    out = [base]
    for _ in range(130):
        u, v = rng.uniform(-0.46, 0.46, 2)
        z = 1.2 + (h - 1.2) * min(1.0, (0.5 - abs(u)) / 0.3, (0.5 - abs(v)) / 0.34)
        s = rng.uniform(0.9, 1.6)
        out.append(M.cube([s, s, s], True).rotate(list(rng.uniform(0, 90, 3))).translate([u * w, v * d, z - 0.35]))
    return many(out) ^ box([-w / 2, -d / 2, 0], [w / 2, d / 2, 40])


def stack(H=130.0, r=6.4):
    """The boiler stack: a round shaft of glazed brick, thicker towards its foot, on a square base in two steps, a
    corbelled head. Printed standing."""
    foot = 24.0
    s, s0 = 2 * r + 2.6, 2 * r + 4.2
    m = box([-s0 / 2, -s0 / 2, 0], [s0 / 2, s0 / 2, 7.0]) + box([-s / 2, -s / 2, 0], [s / 2, s / 2, foot])
    m = m + M.hull_points([(x * q, y * q, z) for x in (-1, 1) for y in (-1, 1) for q, z in ((s0 / 2, 6.99), (s / 2, 7.8))])
    pan = [box([-s / 2 + 2.4, -99, 10.4], [s / 2 - 2.4, -s / 2 + 0.6, foot - 2.6]).rotate([0, 0, 90 * k]) for k in range(4)]
    m = m - many(pan)
    m = m + M.hull_points([(x * s / 2, y * s / 2, foot - 0.01) for x in (-1, 1) for y in (-1, 1)] + [((r + 0.2) * math.cos(a), (r + 0.2) * math.sin(a), foot + 3.4) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)])
    q = r - 1.4
    sh = M.revolve(poly([(0, foot), (r + 0.2, foot), (q, H - 9.0), (q + 1.2, H - 7.6), (q + 1.2, H - 6.2), (q + 2.4, H - 5.0), (q + 2.4, H - 2.4), (q + 1.6, H - 1.6), (q + 1.6, H), (q - 0.8, H), (q - 0.8, H - 3.0), (0, H - 3.0)]), 48)
    rad = lambda z: r + 0.2 - 1.6 * (z - foot) / (H - 9.0 - foot)
    joints = [M.cylinder(0.2, 30, 30, 8).translate([0, 0, z]) - M.cylinder(3.0, rad(z) - 0.4, rad(z) - 0.4, 48).translate([0, 0, z - 1]) for z in np.arange(foot + 5.0, H - 10.0, 2.4)]
    return m + (sh - many(joints))


def lodge(w=17.0, d=15.0, h=21.0):
    """The time office at the gate: the walls' outline for one storey."""
    return rect(-w / 2, -d / 2, w / 2, d / 2)


def hip_roof(w, d, over=1.8, p=0.75, t=0.8):
    """A little hipped roof of flat tile on a solid block, a nut for its finial; printed standing."""
    a, b = w / 2 + over, d / 2 + over
    zt = t + p * b
    m = slab(rect(-a, -b, a, b), 0, t) + M.hull_points([(x * a, y * b, t - 0.01) for x in (-1, 1) for y in (-1, 1)] + [(x * (a - b), 0, zt) for x in (-1, 1)] + [(x * (a - b), 0.3, zt - 0.2) for x in (-1, 1)])
    g = [box([-99, -99, z], [99, 99, z + 0.2]) - box([-a + (z - t) / p + 0.5, -b + (z - t) / p + 0.5, z - 1], [a - (z - t) / p - 0.5, b - (z - t) / p - 0.5, z + 1]) for z in np.arange(t + 1.0, zt - 1.6, 1.4)]
    m = m - many(g)
    return m + slab(hexa((0, 0), 1.9), zt - 1.2, zt + 1.2) + slab(hexa((0, 0), 1.2), zt + 1.1, zt + 2.2)
