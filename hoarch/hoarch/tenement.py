"""The walk-ups' own ornament (The Donnelly Tenements, building 122): two houses, two sets. Nothing here is shared with
another building, and the two houses share nothing but the way their fire escapes are put together.

- The Donnelly (1889): ribbon. ``bow``, ``ribbon`` (tails that ripple down a jamb), ``lion`` (a mask with a ring in its jaws, the
  frieze's ribbon drawn through the ring), windows ``win_bow``, ``win_curl``, ``win_drape``, ``win_lintel``, ``win_pair_a``.
- The Brandt (1891): peacock. ``feather`` (a stem and an eye), ``fan``, ``peacock``, windows ``win_twin``, ``win_plume``,
  ``win_droop``, ``win_nod``, ``win_stones``, ``win_pair_b``.
- ``text``: a gaslight sign writer's letter, round-shouldered, its strokes flared at the ends on the big sizes.
- ``shop``: a shop's window, door and transom in one part, with the shop's goods hung in the window.
- ``landing``: a fire-escape landing: slotted floor, pierced rails and the flight up to the next one in one stout piece that
  prints as it stands; tongues at the back go under the wall above. ``ladder``: a flat ladder.
- the roofs and yards: tank, pigeon loft, wash line, bulkheads, skylights, ash cans, crates, tomato tubs.

Millimetres at 1:87.1, for a 0.4 mm nozzle at 0.2 mm layers. Local frames are (u, v, w): w = 0 is the wall's face.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, rect, slab, union
from . import desertdeco as _DD
from .desertdeco import CLR, PL, _fit, _spline, line, main_, open_
from .ornament import ext

MIT, RND = JoinType.Miter, JoinType.Round


def _inside(op):
    return op.offset(-0.5, MIT, 4.0)


def _insert(op, bars, frame, seat, **kw):
    """One part (``desertdeco._insert``); what reaches back into the opening keeps inside the plug."""
    plug, fr = op.offset(-CLR, MIT, 4.0), []
    for c, a, b in frame:
        if a < 0:
            fr.append((c ^ plug, a, min(b, 0.01)))
            a = 0.0
        if b > a:
            fr.append((c, a, b))
    return _DD._insert(op, bars, fr, seat, **kw)


# ------------------------------------------------------------------ flowing lines
def band(P, hw):
    """A band along a smooth line through ``P``; ``hw`` its half width, one number or one for each end and between."""
    Q = _spline(P, 10)
    g = np.gradient(Q, axis=0)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    n = np.c_[-g[:, 1], g[:, 0]]
    w = np.interp(np.linspace(0, 1, len(Q)), np.linspace(0, 1, len(hw)), hw) if np.ndim(hw) else np.full(len(Q), hw)
    out = []
    for i in range(len(Q) - 1):                                 # quads and round joints: no knots on a tight curve
        a, b = Q[i], Q[i + 1]
        out.append(CS.hull_points([tuple(a + n[i] * w[i]), tuple(a - n[i] * w[i]), tuple(b + n[i + 1] * w[i + 1]), tuple(b - n[i + 1] * w[i + 1])]))
        if i % 2 == 0:
            out.append(circle(tuple(a), w[i], 12))
    return cs_union(out)


def mirror(cs):
    return cs + cs.mirror((1.0, 0.0))


def loop(c, ang, L, W, t=0.8):
    """One loop of a bow: a drop from ``c``, open in the middle."""
    a = math.radians(ang)
    T = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    x = L / 2 * (1 - np.cos(T))
    y = W / 2 * np.sin(T) * (0.35 + 0.65 * (1 - np.cos(T)) / 2) ** 0.8 * 1.15
    q = poly(np.c_[c[0] + x * math.cos(a) - y * math.sin(a), c[1] + x * math.sin(a) + y * math.cos(a)])
    i = q.offset(-t, RND, 2.0, 16)
    return q, (q - i if i.area() > 0.35 else q)


def bow(c, s=1.0, ang=24):
    """A tied bow: (outline, relief)."""
    x, y = c
    o, r = [], []
    for k in (-1, 1):
        q, e = loop((x, y), 90 - k * (90 - ang), 3.7 * s, 2.7 * s, 0.75)
        o.append(q)
        r.append(e)
    knot = circle((x, y), 0.95 * s, 20)
    return cs_union(o) + knot, cs_union(r) + knot


def lion(c, r):
    """A lion's mask with a ring in its jaws, ``r`` to the mane's edge: [(cross-section, height over the ground)]."""
    x, y = c
    mane = cs_union([circle((x + 0.80 * r * math.cos(a), y + 0.80 * r * math.sin(a)), 0.27 * r, 14) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]) + circle(c, 0.82 * r, 36)
    ears = cs_union([circle((x + s * 0.46 * r, y + 0.52 * r), 0.2 * r, 14) for s in (-1, 1)])
    face = CS.hull_points([(x - 0.50 * r, y + 0.30 * r), (x + 0.50 * r, y + 0.30 * r), (x + 0.36 * r, y - 0.42 * r), (x - 0.36 * r, y - 0.42 * r)]).offset(0.1 * r, RND, 2.0, 16) + ears
    eyes = cs_union([rect(x + s * 0.27 * r - 0.3, y + 0.05 * r, x + s * 0.27 * r + 0.3, y + 0.05 * r + 0.45) for s in (-1, 1)])
    nose = poly([(x - 0.13 * r, y + 0.42 * r), (x + 0.13 * r, y + 0.42 * r), (x + 0.17 * r, y - 0.12 * r), (x - 0.17 * r, y - 0.12 * r)]) + \
        cs_union([circle((x + s * 0.17 * r, y - 0.24 * r), 0.2 * r, 16) for s in (-1, 1)])
    ry = y - 0.98 * r
    ring = circle((x, ry), 0.62 * r, 36) - circle((x, ry), 0.62 * r - 0.85, 32)
    return [(mane + ring, 0.6), (face - eyes + (ring ^ rect(x - 9, ry - 9, x + 9, y - 0.5 * r)), 1.2), (nose, 1.6)]


def lion_frieze(L, h, pads, n=3):
    """The Donnelly's frieze: a lion in each bay between the consoles (``pads``: their centres), ribbon drawn from ring to ring."""
    lay = [(rect(0, 0, L, 0.7) + rect(0, h - 0.7, L, h), 0.6)]
    P = [0.0] + list(pads) + [L]
    bays = [(a + 1.9, b - 1.9) for a, b in zip(pads[:-1], pads[1:])]
    for a, b in bays:
        c, r = ((a + b) / 2, h - 4.35), 3.3
        for cs, z in lion(c, r):
            lay.append((cs, z))
        rib = []
        for s in (-1, 1):
            e = b if s > 0 else a
            x0 = c[0] + s * 1.5
            m = (x0 + e) / 2
            q = band([(x0, c[1] - 3.7), (m - s * 1.6, 1.75), (m + s * 1.4, 2.5), (e - s * 3.0, h - 3.2)], [0.5, 0.9, 1.0, 0.55])
            k = band([(m - s * 2.0, 2.05), (m + s * 0.9, 2.65), (e - s * 3.5, h - 4.4)], [0.2, 0.22, 0.2])
            rib += [q - k]
            o, br = bow((e - s * 2.75, h - 2.55), 0.72, 24)
            rib.append(br)
            rib.append(band([(e - s * 2.7, h - 2.6), (e - s * 1.1, h - 4.5), (e - s * 1.9, h - 6.1), (e - s * 0.7, h - 7.9)], [0.45, 0.72, 0.62, 0.5]))
        lay.append((cs_union(rib) - circle(c, r * 1.02, 32), 0.6))
    return lay


def feather(p, ang, L, w=1.9, bend=0.0, t=0.75):
    """A peacock's tail feather from ``p``: (whole, the eye's raised part, the eye's sunk ring)."""
    a = math.radians(ang)
    d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    p = np.asarray(p, float)
    at = lambda q: p + d * L * q + s * bend * L * q * q
    stem = band([at(0), at(0.35), at(0.7), at(0.92)], [t * 0.62, t * 0.5, t * 0.5, t * 0.62])
    e = at(1.0) - at(0.86)
    e /= np.linalg.norm(e)
    f = np.array([-e[1], e[0]])
    c = at(1.0) - e * w * 0.78
    T = np.linspace(0, 2 * math.pi, 28, endpoint=False)
    drop = lambda k: poly(np.array([c + e * (k * w * 0.78 * math.cos(q) + (0.22 * w * k if math.cos(q) > 0 else -0.1 * w * k) * abs(math.cos(q))) + f * (k * w / 2 * math.sin(q) * (1.0 - 0.18 * math.cos(q))) for q in T]))
    eye = drop(1.0)
    return stem + eye, eye, drop(0.62) - drop(0.26)


def fan(c, R, n=7, a0=10, a1=170, w=1.9, r0=0.0, short=0.12, t=0.75, pattern=False):
    """A fan of feathers, every second one shorter: (whole, eyes, sunk rings)."""
    W, E, K = [], [], []
    for k, a in enumerate(np.linspace(a0, a1, n)):
        L = R * (1 - (short if k % 2 else 0.0))
        q = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * r0
        f, e, s = feather((c[0] + q[0], c[1] + q[1]), a, L - r0, w, bend=0.05 * (a - 90) / 90, t=t)
        W.append(f), E.append(e), K.append(s)
    return cs_union(W), cs_union(E), cs_union(K)


def peacock(c, s=1.0):
    """The bird itself, walking left with its head up: breast, neck, crest, two stout legs."""
    x, y = c
    q = lambda *p: [(x + s * a, y + s * b) for a, b in p]
    body = CS.hull_points(q((-1.9, 3.0), (1.6, 3.4), (2.2, 4.6), (0.6, 6.0), (-1.6, 5.4), (-2.3, 4.2))).offset(0.4 * s, RND, 2.0, 16)
    neck = band(q((-0.9, 4.6), (-1.7, 6.8), (-0.9, 8.6), (-1.6, 10.2)), [1.35 * s, 0.95 * s, 0.75 * s, 0.85 * s])
    head = circle(q((-1.7, 10.4))[0], 1.0 * s, 20) + poly(q((-2.2, 11.1), (-4.0, 10.1), (-2.2, 9.7)))
    crown = cs_union([line(q((-1.4, 11.0), (-1.4 + d, 12.9)), 0.5 * s, False) + circle(q((-1.4 + d, 13.0))[0], 0.5 * s, 12) for d in (-0.75, 0.35, 1.4)])
    legs = rect(x - 1.3 * s, y, x - 0.3 * s, y + 3.4 * s) + rect(x + 0.5 * s, y, x + 1.5 * s, y + 3.4 * s) + rect(x - 2.0 * s, y - 0.1, x + 1.9 * s, y + 0.8 * s)
    return body + neck + head + crown + legs


def feather_frieze(L, h, pads):
    """The Brandt's frieze: a fan of feathers standing in each bay, a drooping feather to each side of it."""
    lay = [(rect(0, 0, L, 0.7) + rect(0, h - 0.7, L, h), 0.6)]
    for a, b in zip(pads[:-1], pads[1:]):
        c = ((a + b) / 2, 1.0)
        f, e, k = fan(c, h - 2.1, 5, 34, 146, w=1.9, short=0.0)
        whole, eyes, ks = [f, circle(c, 1.5, 20) ^ rect(0, 0.6, L, 9)], [e], [k]
        for s in (-1, 1):
            p = (c[0] + s * 1.6, 1.3)
            g = feather(p, 90 - s * 76, (b - a) / 2 - 3.6, 1.9, bend=s * 0.20)
            whole.append(g[0]), eyes.append(g[1]), ks.append(g[2])
        lay += [(cs_union(whole) - cs_union(ks), 0.6), (cs_union(eyes) - cs_union(ks), 1.0)]
    return lay


# ------------------------------------------------------------------ lettering
def _rr(x0, y0, x1, y1, r):
    r = min(r, (x1 - x0) / 2 - 0.01, (y1 - y0) / 2 - 0.01)
    return rect(x0, y0, x1, y1).offset(-r, MIT, 4.0).offset(r, RND, 2.0, 40)


def _letter(ch, S, t, f):
    """(outline in a box 1 high, width). S: the uprights, t: the cross strokes, f: the flare at a stroke's end."""
    w = {"I": S, "1": 0.40, "L": 0.58, "E": 0.60, "T": 0.68, "Y": 0.76, "A": 0.78, "O": 0.76, "D": 0.74, "U": 0.72, "R": 0.74, "B": 0.74, "N": 0.78, "8": 0.74, "9": 0.74}[ch]

    def up(x, y0=0.0, y1=1.0):                                 # an upright, flared at both ends
        q = rect(x, y0, x + S, y1)
        for y, s in ((y0, 1), (y1, -1)):
            q = q + poly([(x - f, y), (x + S + f, y), (x + S, y + s * 0.2), (x, y + s * 0.2)][::s]) if f and ch not in "DB" else q
        return q
    arm = lambda x0, x1, y, s: rect(x0, min(y, y + s * t), x1, max(y, y + s * t)) + (CS.hull_points([(x1 - 0.16, y), (x1, y), (x1, y + s * (t + 2.0 * f)), (x1 - 0.05, y + s * (t + 2.0 * f))]) if f else CS())
    if ch == "I":
        return up(0), w
    if ch == "1":
        x = w - S
        return up(x) + CS.hull_points([(x + 0.02, 1), (x + 0.02, 0.74), (0, 0.68), (0, 0.80)]), w
    if ch == "L":
        return up(0) + arm(0, w, 0, 1), w
    if ch == "E":
        return up(0) + arm(0, w, 0, 1) + arm(0, w, 1, -1) + rect(0, 0.5 - t / 2, w * 0.84, 0.5 + t / 2), w
    if ch == "T":
        return up((w - S) / 2, 0, 1) + arm(w / 2, w, 1, -1) + arm(w / 2, w, 1, -1).mirror((1, 0)).translate((w, 0)), w
    if ch == "Y":
        m = w / 2
        return (up(m - S / 2) ^ rect(-1, 0, 2, 0.44)) + rect(m - S / 2, 0.3, m + S / 2, 0.46) + \
            cs_union([poly([(m + s * (w / 2), 1), (m + s * (w / 2 - S * 1.12), 1), (m - s * S / 2 * 0.9, 0.42), (m + s * S / 2, 0.42)]) for s in (-1, 1)]), w
    if ch == "A":
        m = w / 2
        o = poly([(0, 0), (w, 0), (m + S * 0.62, 1), (m - S * 0.62, 1)])
        k = S * 1.04
        inn = poly([(k, -0.1), (w - k, -0.1), (w - k, 0.0), (m + 0.012, 0.80), (m - 0.012, 0.80), (k, 0.0)])
        return (o - inn) + (rect(0.1, 0.24, w - 0.1, 0.24 + t) ^ o), w
    out = _rr(0, 0, w, 1, 0.33)
    inn = _rr(S, t, w - S, 1 - t, min(0.2, (w - 2 * S) / 2 - 0.01))
    if ch == "O":
        return out - inn, w
    if ch == "D":
        return (out + rect(0, 0, w * 0.45, 1)) - (inn + rect(S, t, w * 0.45, 1 - t)), w
    if ch == "U":
        return (_rr(0, 0, w, 1.8, 0.33) - _rr(S, t, w - S, 2.0, min(0.2, (w - 2 * S) / 2 - 0.01))) ^ rect(0, 0, w, 1), w
    if ch in "RB":
        y = 0.46
        r1 = (1 + 0.0 - y) / 2 - 0.01
        top = _rr(0, y, w * (0.96 if ch == "R" else 0.94), 1, r1) + rect(0, y, w * 0.4, 1)
        ti = _rr(S, y + t, w * (0.96 if ch == "R" else 0.94) - S * 0.95, 1 - t, max(0.02, min((1 - y - 2 * t) / 2 - 0.01, 0.12))) + rect(S, y + t, w * 0.42, 1 - t)
        if ch == "R":
            return up(0) + (top - ti) + poly([(w * 0.42, y + t * 0.6), (w * 0.42 + S * 1.1, y + t * 0.6), (w + f, 0), (w + f - S * 1.18, 0)]), w
        lo = _rr(0, 0, w, y + t, (y + t) / 2 - 0.01) + rect(0, 0, w * 0.4, y + t)
        li = _rr(S, t, w - S * 0.95, y, max(0.02, min((y - t) / 2 - 0.01, 0.12))) + rect(S, t, w * 0.42, y)
        return (top - ti) + (lo - li), w
    if ch == "N":
        q = rect(0, 0, S * 0.94, 1) + rect(w - S * 0.94, 0, w, 1)
        return q + poly([(0, 1), (S * 1.12, 1), (w, 0), (w - S * 1.12, 0)]), w
    if ch == "8":
        y = 0.50
        a = _rr(0.03, y - t / 2, w - 0.03, 1, 0.24) - _rr(S, y + t / 2, w - S, 1 - t, 0.1)
        b = _rr(0, 0, w, y + t / 2, 0.24) - _rr(S, t, w - S, y - t / 2, 0.1)
        return a + b, w
    if ch == "9":
        y = 0.40
        a = _rr(0, y, w, 1, 0.27) - _rr(S, y + t, w - S, 1 - t, 0.12)
        return a + (rect(w - S, 0.30, w, 0.8)) + ((_rr(0, 0, w, 0.9, 0.27) - _rr(S, t, w - S, 1.2, 0.16)) ^ (rect(w * 0.42, 0, w, 0.5) + rect(0, 0, w * 0.5, 0.26))), w
    raise KeyError(ch)


def text(s, h, gap=None, thin=0.8, heavy=0.225, wide=1.0, flare=None):
    """A word ``h`` high from u = 0: (cross-section, width)."""
    t = max(thin / h, 0.13)
    S = max(heavy, 1.12 * t)
    f = (0.05 if h >= 6 else 0.0) if flare is None else flare
    gap = 0.17 * h if gap is None else gap
    x, out = 0.0, []
    for i, ch in enumerate(s):
        if ch == " ":
            x += 0.42 * h * wide
            continue
        q, w = _letter(ch, S / wide, t, f)
        if i and s[i - 1:i + 1] in ("LY", "AY", "LT", "AT", "TA", "YA", "LO", "RY", "EA", "DA"):
            x -= {"LY": 0.16, "LT": 0.16, "TA": 0.12, "AT": 0.12, "AY": 0.14}.get(s[i - 1:i + 1], 0.0) * h * wide
        out.append(q.scale((h * wide, h)).translate((x, 0)))
        x += w * h * wide + gap
    return cs_union(out), x - gap


# ------------------------------------------------------------------ the Donnelly's windows (ribbon)
def _seg_head(w, h, rise, n=17):
    x = np.linspace(-w / 2, w / 2, n)
    return poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], np.c_[x, h - rise + rise * (1 - (2 * x / w) ** 2)][::-1]]))


def _sash2(op, w, h, meet=0.5, cols=2, rail=1.0, bar=0.76):
    b = [rect(-w, h * meet - rail / 2, w, h * meet + rail / 2)]
    b += [rect(-w / 2 + w * k / cols - bar / 2, 0, -w / 2 + w * k / cols + bar / 2, h) for k in range(1, cols)]
    return cs_union(b)


def _sill_a(w):
    s = rect(-w / 2 - 1.9, -1.5, w / 2 + 1.9, 0.3)
    feet = mirror(circle((w / 2 + 0.55, -1.7), 0.95, 20))
    return s, feet


def win_bow(w=9.6, h=17.4):
    """A ribbon tied over the window, its tails rippling down both jambs."""
    op = _seg_head(w, h, 1.6)
    ins = _inside(op)
    g = rect(-60, 0, 60, 99)
    lim = rect(-w / 2 - 2.0, -5, w / 2 + 2.0, h + 9)
    base = op.offset(1.15, MIT, 4.0) ^ g
    hood = (op.offset(2.0, RND, 2.0, 32) ^ rect(-60, h - 3.4, 60, h + 9)) ^ lim
    o, r = bow((0, h + 1.35), 1.0, 20)
    x = w / 2
    tail = band([(0.6, h + 1.1), (x * 0.55, h + 0.75), (x + 0.75, h - 1.6), (x + 0.75, h - 4.4), (x + 1.25, h - 6.6), (x + 0.75, h - 8.8), (x + 1.2, h - 11.2)], [0.62, 0.72, 0.8, 0.72, 0.62, 0.72, 0.5])
    tail = mirror(tail) ^ lim
    end = mirror(circle((x + 1.15, h - 11.7), 0.8, 16)) ^ lim
    s, feet = _sill_a(w)
    seat = cs_union([base, hood, o, tail, end, s, feet, op])
    fr = [(base - ins, 0.0, 0.8), (hood - ins, 0.0, 0.8), (tail + end - ins, 0.0, 1.4), (o - ins, 0.0, 1.4), (r - ins, 1.39, 2.0), (s - ins, 0.0, 2.0), (feet, 0.0, 1.4)]
    return _insert(op, _sash2(op, w, h), fr, seat)


def win_curl(w=9.6, h=17.4):
    """A ribbon laid over the window like an eyebrow, both ends rolled up, a second fold under it; a tassel for a key."""
    op = _seg_head(w, h, 1.6)
    ins = _inside(op)
    g = rect(-60, 0, 60, 99)
    x = w / 2
    lim = rect(-x - 2.0, -5, x + 2.0, h + 9)
    base = op.offset(1.15, MIT, 4.0) ^ g
    brow = mirror(band([(0, h + 2.5), (x * 0.45, h + 2.2), (x * 0.85, h + 1.0), (x + 0.5, h - 1.0)], [1.0, 1.0, 0.95, 0.85]))
    roll = mirror(circle((x + 0.35, h - 1.5), 1.65, 28))
    eye = mirror(circle((x + 0.35, h - 1.5), 0.95, 20) - circle((x + 0.35, h - 1.5), 0.42, 14))
    fold = op.offset(1.7, RND, 2.0, 32) ^ rect(-60, h - 1.2, 60, h + 9)
    jamb = mirror(cs_union([circle((x + 1.0, v), 0.62, 14) for v in np.arange(1.5, h - 4.0, 2.0)] + [rect(x + 0.6, 0.4, x + 1.4, h - 3.4)]))
    tas = CS.hull_points([(-0.6, h + 3.3), (0.6, h + 3.3), (1.0, h + 0.5), (-1.0, h + 0.5)]) + circle((0, h + 3.2), 1.0, 20)
    cut = cs_union([rect(q - 0.17, h - 1, q + 0.17, h + 1.7) for q in (-0.4, 0.4)])
    s, feet = _sill_a(w)
    seat = cs_union([base, brow, roll, fold, jamb, tas, s, feet, op]) ^ lim.offset(0.1, MIT, 4.0)
    fr = [(base - ins, 0.0, 0.8), (fold - ins, 0.0, 1.0), ((brow + roll - ins) ^ lim, 0.0, 1.4), ((brow.offset(-0.35, RND, 2.0, 16) + roll - eye - ins) ^ lim, 1.39, 2.0),
          (jamb - ins, 0.79, 1.3), (tas - ins, 0.0, 2.0), (tas - cut - ins, 1.99, 2.6), (s - ins, 0.0, 2.0), (feet, 0.0, 1.4)]
    return _insert(op, _sash2(op, w, h), fr, seat)


def win_drape(w=9.6, h=17.0):
    """A curtain over a rod: two swags over the head and a fall of folds down each jamb."""
    op = _seg_head(w, h, 1.6)
    ins = _inside(op)
    g = rect(-60, 0, 60, 99)
    x = w / 2
    base = op.offset(1.15, MIT, 4.0) ^ g
    y = h + 2.6
    rod = rect(-x - 1.2, y, x + 1.2, y + 0.9) + mirror(circle((x + 1.2, y + 0.45), 0.85, 18))
    sw = []
    for s in (-1, 1):
        a, b = (0.0, s * x)
        T = np.linspace(0, 1, 14)
        top = np.c_[a + (b - a) * T, np.full(14, y + 0.2)]
        bot = np.c_[a + (b - a) * T, y - 0.5 - 2.3 * np.sin(math.pi * T) ** 0.8]
        sw.append(poly(np.vstack([top, bot[::-1]])).simplify(1e-6) if s > 0 else poly(np.vstack([top[::-1], bot])))
    swag = cs_union(sw)
    fold = cs_union([band([(s * 0.5, y - 0.2), (s * x * 0.5, y - q), (s * (x - 0.5), y - 0.2)], 0.2) for s in (-1, 1) for q in (0.95, 1.85)])
    fall = mirror(poly([(x - 0.6, y), (x + 2.0, y), (x + 2.0, h - 6.6), (x + 1.2, h - 5.4), (x + 1.2, h - 4.0), (x + 0.4, h - 2.8), (x + 0.4, h - 1.4), (x - 0.6, h - 0.2)]))
    pleat = mirror(rect(x + 0.95, h - 4.4, x + 1.3, y - 0.4))
    s, feet = _sill_a(w)
    back = rect(-x - 0.6, h - 1.0, x + 0.6, y + 0.5)
    seat = cs_union([base, rod, swag, fall, back, s, feet, op])
    fr = [(base - ins, 0.0, 0.8), (back - ins, 0.0, 0.8), (rod, 0.0, 2.0), (swag - ins, 0.0, 1.4), (swag - fold - ins, 1.39, 1.8), (fall - ins, 0.0, 1.4), (fall - pleat - ins, 1.39, 2.0), (s - ins, 0.0, 2.0), (feet, 0.0, 1.4)]
    return _insert(op, _sash2(op, w, h), fr, seat)


def win_lintel(w=8.6, h=16.0):
    """The yard side: a stone lintel with a ripple cut in it, a lug sill."""
    op = rect(-w / 2, 0, w / 2, h)
    ins = _inside(op)
    base = op.offset(0.95, MIT, 4.0) ^ rect(-60, 0, 60, 99)
    lin = rect(-w / 2 - 1.6, h - 0.2, w / 2 + 1.6, h + 2.8)
    x = np.linspace(-w / 2 - 0.7, w / 2 + 0.7, 40)
    rip = band(np.c_[x[::3], h + 1.35 + 0.55 * np.sin(x[::3] * 1.9)], 0.24)
    s = rect(-w / 2 - 1.6, -1.6, w / 2 + 1.6, 0.3)
    seat = cs_union([base, lin, s, op])
    fr = [(base - ins, 0.0, 0.8), (lin - ins, 0.0, 1.2), (lin - rip - ins, 1.19, 1.6), (s - ins, 0.0, 1.8)]
    return _insert(op, _sash2(op, w, h), fr, seat)


def win_pair_a(w=12.6, h=15.4):
    """The light shaft: two narrow sashes in one frame, a ribbon knot on the post between them."""
    op = rect(-w / 2, 0, w / 2, h)
    ins = _inside(op)
    bars = rect(-1.05, 0, 1.05, h) + rect(-w, h / 2 - 0.5, w, h / 2 + 0.5)
    base = op.offset(1.0, MIT, 4.0) ^ rect(-60, 0, 60, 99)
    post = rect(-0.75, 0, 0.75, h)
    o, r = bow((0, h * 0.72), 0.55, 8)
    lin = rect(-w / 2 - 1.5, h - 0.2, w / 2 + 1.5, h + 2.0)
    s = rect(-w / 2 - 1.5, -1.5, w / 2 + 1.5, 0.3)
    seat = cs_union([base, lin, s, op])
    fr = [(base - ins, 0.0, 0.8), (post, -0.7, 0.4), (circle((0, h / 2), 1.3, 20) + rect(-1.3, h - 1.6, 1.3, h) + rect(-1.3, 0, 1.3, 1.6), -0.7, 0.9), (lin - ins, 0.0, 1.4), (s - ins, 0.0, 1.8)]
    return _insert(op, bars, fr, seat)


# ------------------------------------------------------------------ the Brandt's windows (peacock)
def _arch(w, h, head="round", x=0.0, n=20):
    """A light with a round or a keel head."""
    if head == "round":
        T = np.linspace(0, math.pi, n)
        top = np.c_[x + w / 2 * np.cos(T), h - w / 2 + w / 2 * np.sin(T)]
    else:
        q = [(w / 2, h - w * 0.62), (w / 2 * 0.93, h - w * 0.36), (w / 2 * 0.60, h - w * 0.13), (w / 2 * 0.24, h - w * 0.05), (0, h + 0.35)]
        r = _spline(q, 4)
        top = np.vstack([r, (r * [-1, 1])[::-1][1:]]) + [x, 0]
    return poly(np.vstack([[(x - w / 2, 0), (x + w / 2, 0)], top]))


def win_twin(h=17.4, head="round", lw=6.6, d=4.4):
    """Two lights side by side with a colonnette between; a peacock's fan opens over the colonnette, a plume lies on each arch."""
    a, b = _arch(lw, h, head, -d), _arch(lw, h, head, d)
    op = a + b + rect(-2.0, 0, 2.0, h - lw * 0.62)
    W = 2 * d + lw
    ins = op.offset(-0.5, MIT, 4.0)
    ga = (a + b).offset(-0.0001, MIT, 4.0)
    bars = (op - ga).offset(0.05, MIT, 4.0) + rect(-1.1, 0, 1.1, h) + rect(-W, h * 0.46 - 0.5, W, h * 0.46 + 0.5) + \
        cs_union([rect(s * d - 0.38, h * 0.46, s * d + 0.38, h + 1) for s in (-1, 1)])
    g = rect(-60, 0, 60, 99)
    lim = rect(-W / 2 - 1.9, -5, W / 2 + 1.9, h + 9)
    base = op.offset(1.15, MIT, 2.0) ^ g
    hood = ((a + b).offset(1.85, RND, 2.0, 32) ^ rect(-60, h - lw * 0.58, 60, 99)) ^ lim
    rib = (((a + b).offset(1.85, RND, 2.0, 32) - (a + b).offset(0.95, RND, 2.0, 32)) ^ rect(-60, h - lw * 0.5, 60, 99)) ^ lim
    f, e, k = fan((0, h - lw * 0.55), 8.2, 5, 38, 142, w=1.9, r0=0.6, short=0.0)
    keep = rect(-60, h - lw * 0.55, 60, h + 4.4)
    drops = mirror(cs_union([circle((W / 2 + 0.75, h - lw * 0.58 - 0.6), 1.05, 18), circle((W / 2 + 0.75, h - lw * 0.58 - 2.0), 0.7, 14)]))
    col = rect(-0.85, 0, 0.85, h - lw * 0.5)
    cap = CS.hull_points([(-0.9, h - lw * 0.75), (0.9, h - lw * 0.75), (1.75, h - lw * 0.52), (-1.75, h - lw * 0.52)])
    foot = rect(-1.4, 0, 1.4, 1.6)
    s = rect(-W / 2 - 1.9, -1.4, W / 2 + 1.9, 0.3)
    drip = cs_union([poly([(q - 0.9, -1.3), (q + 0.9, -1.3), (q, -2.5)]) for q in np.linspace(-W / 2 - 0.6, W / 2 + 0.6, 7)])
    glass = (a + b).offset(-0.75, MIT, 4.0)
    seat = cs_union([base, hood, (f ^ keep) - glass, drops, s, drip, op])
    fr = [(base - ins, 0.0, 0.8), (hood - ins, 0.0, 1.0), (rib - ins, 0.99, 1.4), ((f ^ keep) - glass, 0.0, 1.6), ((e - k) ^ keep, 1.59, 2.2), (col + cap + foot, -0.8, 0.8), (cap + foot, 0.79, 1.4), (rect(-0.45, 1.5, 0.45, h - lw * 0.7), 0.79, 1.2),
          (drops, 0.0, 1.4), (s - ins, 0.0, 2.0), (drip, 0.0, 1.0)]
    fill = rect(-d, h * 0.6, d, h) - a - b                      # no brick hangs between the two heads: the insert fills it
    fr.append(((fill ^ base.offset(0.3, MIT, 4.0)) - glass, 0.0, 0.8))
    return _insert(op + fill, bars + fill, fr, seat + fill, sash=0.75)


def win_plume(h=17.4, head="round", w=6.4):
    """A narrow light between two plumes that rise from the sill and nod to each other over its head."""
    op = _arch(w, h, head)
    ins = _inside(op)
    x = w / 2
    lim = rect(-x - 1.9, -5, x + 1.9, h + 9)
    base = op.offset(1.0, RND, 2.0, 24) ^ rect(-60, 0, 60, 99)
    st, ey, kk = [], [], []
    for s in (-1, 1):
        P = [(s * (x + 1.1), 0.2), (s * (x + 1.05), h * 0.45), (s * (x + 0.75), h - w * 0.45), (s * (x * 0.62), h + 0.9)]
        st.append(band(P, [0.75, 0.62, 0.62, 0.7]))
        f, e, k = feather((s * (x * 0.66), h + 0.6), 90 + s * 26, 3.4, 2.1)
        st.append(f), ey.append(e), kk.append(k)
        for v in np.arange(1.6, h * 0.62, 2.1):               # barbs
            st.append(poly([(s * (x + 0.9), v), (s * (x + 1.9), v + 1.1), (s * (x + 1.9), v + 1.95), (s * (x + 0.9), v + 0.95)]))
    top = feather((0, h + 0.4), 90, 4.0, 2.1)
    st.append(top[0]), ey.append(top[1]), kk.append(top[2])
    st, ey, kk = cs_union(st) ^ lim, cs_union(ey), cs_union(kk)
    s = rect(-x - 1.9, -1.4, x + 1.9, 0.3)
    drip = cs_union([poly([(q - 0.9, -1.3), (q + 0.9, -1.3), (q, -2.5)]) for q in (-x, 0, x)])
    seat = cs_union([base, st, s, drip, op])
    fr = [(base - ins, 0.0, 0.8), (st - ins, 0.0, 1.4), (ey - kk - ins, 1.39, 2.0), (s - ins, 0.0, 2.0), (drip, 0.0, 1.0)]
    bars = rect(-w, h * 0.46 - 0.5, w, h * 0.46 + 0.5) + rect(-0.38, h * 0.46, 0.38, h + 1)
    return _insert(op, bars, fr, seat, sash=0.75)


def win_droop(h=16.6, lw=6.6, d=4.4):
    """The top floor's pair: square heads with clipped corners under one long rail, two tail feathers drooping over it from a
    crest in the middle."""
    one = lambda x: poly([(x - lw / 2, 0), (x + lw / 2, 0), (x + lw / 2, h - 1.3), (x + lw / 2 - 1.3, h), (x - lw / 2 + 1.3, h), (x - lw / 2, h - 1.3)])
    a, b = one(-d), one(d)
    W = 2 * d + lw
    op = a + b + rect(-2.0, 0, 2.0, h - 1.3)
    ins = _inside(op)
    bars = (op - a - b).offset(0.05, MIT, 4.0) + rect(-1.1, 0, 1.1, h) + rect(-W, h * 0.46 - 0.5, W, h * 0.46 + 0.5) + cs_union([rect(s * d - 0.38, h * 0.46, s * d + 0.38, h + 1) for s in (-1, 1)])
    base = op.offset(1.15, MIT, 2.0) ^ rect(-60, 0, 60, 99)
    lim = rect(-W / 2 - 1.9, -5, W / 2 + 1.9, h + 9)
    rail = rect(-W / 2 - 1.5, h - 0.2, W / 2 + 1.5, h + 1.5)
    W1, E, K = [], [], []
    for s in (-1, 1):
        f, e, k = feather((s * 0.6, h + 2.0), 90 - s * 74, 8.6, 2.2, bend=-s * 0.18, t=1.0)
        W1.append(f), E.append(e), K.append(k)
        f, e, k = feather((s * 0.4, h + 1.6), 90 - s * 38, 4.3, 1.9, bend=-s * 0.1)
        W1.append(f), E.append(e), K.append(k)
    f, e, k = feather((0, h + 1.2), 90, 4.2, 2.2)
    W1, E, K = (cs_union(W1 + [f]) + circle((0, h + 1.3), 1.5, 20)) ^ lim, cs_union(E + [e]) ^ lim, cs_union(K + [k])
    col = rect(-0.85, 0, 0.85, h - 0.6)
    cap = rect(-1.7, h - 2.4, 1.7, h - 0.6) + rect(-1.4, 0, 1.4, 1.6) + circle((0, h * 0.46), 1.35, 20)
    drops = mirror(cs_union([poly([(W / 2 + 0.2, h - 0.2), (W / 2 + 1.5, h - 0.2), (W / 2 + 0.95, h - 4.6), (W / 2 + 0.75, h - 4.6)]), circle((W / 2 + 0.85, h - 4.9), 0.8, 16)]))
    s = rect(-W / 2 - 1.9, -1.4, W / 2 + 1.9, 0.3)
    drip = cs_union([poly([(q - 0.9, -1.3), (q + 0.9, -1.3), (q, -2.5)]) for q in np.linspace(-W / 2 - 0.6, W / 2 + 0.6, 7)])
    seat = cs_union([base, rail, W1, drops, s, drip, op])
    fr = [(base - ins, 0.0, 0.8), (rail - ins, 0.0, 1.0), (W1 - ins, 0.0, 1.6), (E - K - ins, 1.59, 2.2), (col + cap, -0.8, 0.8), (cap, 0.79, 1.4), (drops - ins, 0.0, 1.4), (s - ins, 0.0, 2.0), (drip, 0.0, 1.0)]
    fill = rect(-d, h - 3.0, d, h) - a - b                      # no brick hangs between the two heads: the insert fills it
    return _insert(op + fill, bars + fill, fr, seat + fill, sash=0.75)


def win_nod(h=16.6, w=6.4, side=1):
    """The top floor's narrow light: one feather up the jamb that nods over the head."""
    op = poly([(-w / 2, 0), (w / 2, 0), (w / 2, h - 1.3), (w / 2 - 1.3, h), (-w / 2 + 1.3, h), (-w / 2, h - 1.3)])
    ins = _inside(op)
    x, s = w / 2, side
    lim = rect(-x - 1.9, -5, x + 1.9, h + 9)
    base = op.offset(1.15, MIT, 2.0) ^ rect(-60, 0, 60, 99)
    rail = rect(-x - 1.5, h - 0.2, x + 1.5, h + 1.3)
    st = band([(-s * (x + 1.1), 0.2), (-s * (x + 1.05), h * 0.6), (-s * (x + 0.4), h + 1.6), (-s * 0.6, h + 2.9), (s * 1.6, h + 2.3)], [0.75, 0.62, 0.62, 0.6, 0.7])
    f, e, k = feather((s * 0.2, h + 2.8), 90 - s * 112, 4.0, 2.5, bend=0.0)
    brb = cs_union([poly([(-s * (x + 0.9), v), (-s * (x + 1.9), v + 1.1), (-s * (x + 1.9), v + 1.95), (-s * (x + 0.9), v + 0.95)]) for v in np.arange(1.6, h * 0.75, 2.1)])
    dr = poly([(s * (x + 0.2), h - 0.2), (s * (x + 1.5), h - 0.2), (s * (x + 0.95), h - 4.6), (s * (x + 0.75), h - 4.6)]) + circle((s * (x + 0.85), h - 4.9), 0.8, 16)
    sl = rect(-x - 1.9, -1.4, x + 1.9, 0.3)
    drip = cs_union([poly([(q - 0.9, -1.3), (q + 0.9, -1.3), (q, -2.5)]) for q in (-x, 0, x)])
    back = rect(-x - 0.4, h, x + 0.4, h + 2.6).offset(-0.6, MIT, 4.0).offset(0.6, RND, 2.0, 16)
    W1 = (st + f + brb) ^ lim
    seat = cs_union([base, rail, back, W1, dr, sl, drip, op])
    fr = [(base - ins, 0.0, 0.8), (rail + back - ins, 0.0, 1.0), (W1 - ins, 0.0, 1.6), (e - k - ins, 1.59, 2.2), (dr - ins, 0.0, 1.4), (sl - ins, 0.0, 2.0), (drip, 0.0, 1.0)]
    bars = rect(-w, h * 0.46 - 0.5, w, h * 0.46 + 0.5) + rect(-0.38, h * 0.46, 0.38, h + 1)
    return _insert(op, bars, fr, seat, sash=0.75)


def win_stones(w=8.6, h=16.2):
    """The yard side: wedge stones set long and short over a low arch."""
    op = _seg_head(w, h, 1.3)
    ins = _inside(op)
    base = op.offset(0.95, MIT, 4.0) ^ rect(-60, 0, 60, 99)
    c = (0, h - 13.0)
    st = []
    n = 7
    for k in range(n):
        a = math.radians(90 - (k - (n - 1) / 2) * 7.4)
        r = 15.9 if k % 2 else 15.1
        if k == (n - 1) // 2:
            r = 16.6
        d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        q = [np.array(c) + d * 12.6 + s * 0.62, np.array(c) + d * 12.6 - s * 0.62, np.array(c) + d * r - s * 0.86, np.array(c) + d * r + s * 0.86]
        st.append(CS.hull_points([tuple(p) for p in q]))
    lay = op.offset(1.9, MIT, 4.0) ^ rect(-60, h - 1.6, 60, 99)
    st = cs_union(st)
    s = rect(-w / 2 - 1.6, -1.4, w / 2 + 1.6, 0.3)
    drip = cs_union([poly([(q - 0.9, -1.3), (q + 0.9, -1.3), (q, -2.4)]) for q in (-w / 2, 0, w / 2)])
    seat = cs_union([base, lay, st, s, drip, op])
    fr = [(base - ins, 0.0, 0.8), (lay - ins, 0.0, 0.8), (st - ins, 0.0, 1.5), (s - ins, 0.0, 1.8), (drip, 0.0, 1.0)]
    return _insert(op, _sash2(op, w, h, 0.5, 2), fr, seat)


def win_pair_b(w=12.6, h=15.4):
    """The light shaft: a pair of round-headed lights in one flat frame, a feather's eye between the heads."""
    lw = 5.0
    a, b = _arch(lw, h - 0.9, "round", -3.4), _arch(lw, h - 0.9, "round", 3.4)
    op = rect(-w / 2, 0, w / 2, h)
    ins = _inside(op)
    bars = (op - a - b) + rect(-w, h * 0.46 - 0.5, w, h * 0.46 + 0.5)
    base = op.offset(1.4, MIT, 4.0) ^ rect(-60, 0, 60, 99)
    s = rect(-w / 2 - 1.5, -1.5, w / 2 + 1.5, 0.3)
    f, e, k = feather((0, h - 5.0), 90, 4.4, 1.7)
    seat = cs_union([base, s, op])
    rail = rect(-w / 2 - 1.4, h - 0.1, w / 2 + 1.4, h + 1.4)
    fr = [(base - ins, 0.0, 0.8), (rail - ins, 0.0, 1.6), (rect(-0.6, 0, 0.6, h - 4.0) + f, -0.7, 0.2), (s - ins, 0.0, 1.8)]
    return _insert(op, bars, fr, seat)


# ------------------------------------------------------------------ doors (glazed parts of the shopfront plates)
def door_ribbon(w=12.8, h=23.0):
    """The Donnelly's street door: two leaves, an oval light in each held by a ribbon, a transom under a segment; the frame's
    ribbon is wound round both posts."""
    op = _seg_head(w, h, 1.5)
    ins = _inside(op)
    zt = 17.6
    ov = lambda x: circle((0, 0), 1.0, 36).scale((1.75, 4.4)).translate((x, 11.2))
    lights = mirror(ov(w / 4 + 0.05)) + ((_seg_head(w - 1.8, h - 0.9, 1.4) ^ rect(-60, zt + 0.55, 60, 99)) - cs_union([rect(q - 0.4, zt, q + 0.4, 99) for q in (-2.3, 2.3)]))
    split = rect(-0.24, 0, 0.24, zt - 0.5)
    pan = mirror(rect(1.3, 1.2, w / 2 - 1.3, 5.4) - rect(2.1, 2.0, w / 2 - 2.1, 4.6))
    o, r = bow((0, 0), 0.62, 6)
    tie = mirror((r + band([(0, 0), (0.75, -1.2), (0.3, -2.4)], 0.42)).translate((w / 4 + 0.05, 16.0)) ^ rect(0.6, 0, w / 2 - 0.9, 17.0))
    ring = mirror(ov(w / 4 + 0.05).offset(0.7, RND, 2.0, 24) - ov(w / 4 + 0.05))
    base = op.offset(1.9, MIT, 4.0) ^ rect(-60, 0, 60, 99)
    x = w / 2 + 1.0
    post = mirror(rect(x - 0.8, 0, x + 0.9, h + 0.6))
    wind = mirror(cs_union([poly([(x - 0.95, v), (x + 1.05, v + 1.5), (x + 1.05, v + 2.4), (x - 0.95, v + 0.9)]) for v in np.arange(2.2, h - 1.0, 2.5)]))
    blk = mirror(rect(x - 1.0, 0, x + 1.1, 1.9))
    seat = cs_union([base, blk, op])
    fr = [(base - ins, 0.0, 0.8), (post - ins, 0.0, 1.4), (wind - ins, 1.39, 2.0), (blk - ins, 0.0, 2.0), (pan + ring + tie - split, -0.65, 0.0)]
    return _insert(op, op - lights - split, fr, seat, sash=0.6)


def door_fan(w=12.0, h=25.0):
    """The Brandt's street door: one broad leaf with a tall keel-headed light, side lights, a peacock's fan of glass over all."""
    op = _arch(w, h)
    ins = _inside(op)
    yc = h - w / 2
    c = (0, yc + 0.3)
    f, e, k = fan(c, w / 2 - 0.4, 5, 18, 162, w=1.8, r0=0.8, short=0.0, t=0.85)
    lun = (circle(c, w / 2 - 0.9, 48) ^ rect(-60, yc + 1.3, 60, 99)) - f - circle(c, 1.9, 24)
    lun = open_(lun, 0.3)
    leaf = _arch(4.6, yc - 2.0, "keel") ^ rect(-60, 7.0, 60, 99)
    side = mirror(rect(w / 2 - 2.0 - 0.6, 6.6, w / 2 - 0.95, yc - 1.4)) if w > 13 else CS()
    lights = lun + leaf + side
    pan = rect(-2.6, 1.6, 2.6, 5.6) - rect(-1.8, 2.4, 1.8, 4.8)
    p2 = feather((0, 1.7), 90, 3.6, 1.7)
    rail = rect(-w, yc - 0.6, w, yc + 0.8)
    jam = mirror(rect(3.5, 0.6, 3.9, yc - 1.0))
    knob = circle((2.9, 6.6), 0.65, 14)
    base = op.offset(2.0, RND, 2.0, 32) ^ rect(-60, 0, 60, 99)
    x = w / 2 + 1.05
    col = mirror(rect(x - 0.85, 0, x + 0.95, yc))
    fl = mirror(rect(x - 0.2, 2.4, x + 0.25, yc - 1.8))
    cap = mirror(CS.hull_points([(x - 0.9, yc - 1.6), (x + 0.95, yc - 1.6), (x + 1.35, yc + 0.6), (x - 1.05, yc + 0.6)]) + rect(x - 1.05, 0, x + 1.25, 2.0))
    arch = (op.offset(2.0, RND, 2.0, 40) - op.offset(0.9, RND, 2.0, 40)) ^ rect(-60, yc, 60, 99)
    beads = cs_union([circle((math.cos(a) * (w / 2 + 1.45), yc + math.sin(a) * (w / 2 + 1.45)), 0.62, 14) for a in np.linspace(0.16, math.pi - 0.16, 13)])
    key = feather((0, h + 0.3), 90, 4.4, 2.6)
    seat = cs_union([base, cap, key[0], op])
    fr = [(base - ins, 0.0, 0.8), (col - ins, 0.0, 1.4), (col - fl - ins, 1.39, 1.8), (cap - ins, 0.0, 2.2), (arch - ins, 0.0, 1.2), (beads - ins, 1.19, 1.8), (key[0] - ins, 0.0, 1.8), (key[1] - key[2] - ins, 1.79, 2.4),
          ((pan + rail + knob + p2[1] - p2[2]) ^ op.offset(-0.4, MIT, 4.0), -0.65, 0.0)]
    return _insert(op, op - lights - jam, fr, seat, sash=0.6)


def door_yard(w=8.8, h=20.0, kind=0):
    """A yard door: boards and a small light, a slab lintel."""
    op = rect(-w / 2, 0, w / 2, h)
    ins = _inside(op)
    lt = rect(-2.4, 11.4, 2.4, 17.4) - rect(-0.4, 11, 0.4, 18) if kind == 0 else (_arch(4.8, 17.6) ^ rect(-9, 11.0, 9, 99)) - rect(-9, 13.8, 9, 14.6)
    gr = cs_union([rect(q - 0.2, 0.8, q + 0.2, 9.8) for q in (-2.2, 0, 2.2)]) if kind == 0 else rect(-2.6, 1.6, 2.6, 9.4) - rect(-2.1, 2.1, 2.1, 8.9)
    base = op.offset(1.3, MIT, 4.0) ^ rect(-60, 0, 60, 99)
    lin = rect(-w / 2 - 2.0, h, w / 2 + 2.0, h + 2.4)
    knob = circle((w / 2 - 1.7, 10.0), 0.6, 12)
    seat = cs_union([base, lin, op])
    fr = [(base - ins, 0.0, 1.0), (lin - ins, 0.0, 1.8), (knob, -0.65, 0.0)]
    return _insert(op, op - lt - gr, fr, seat, sash=0.6)


# ------------------------------------------------------------------ shops
def goods(kind, x0, x1, y1):
    """What hangs in the window from the transom bar at ``y1``: flat shapes over the glass, nothing under 0.8 wide."""
    n, out = x1 - x0, []
    if kind == "deli":                                          # sausages and hams
        for k, x in enumerate(np.linspace(x0 + 2.0, x1 - 2.0, 5)):
            if k % 2 == 0:
                out += [line([(x, y1 + 0.5), (x, y1 - 1.4)], 0.8, False), CS.hull_points([(x - 0.4, y1 - 1.2), (x + 0.4, y1 - 1.2), (x + 1.35, y1 - 4.2), (x - 1.35, y1 - 4.2)]).offset(0.3, RND, 2.0, 12) + circle((x, y1 - 4.4), 1.5, 20)]
            else:
                out += [line([(x, y1 + 0.5), (x, y1 - 1.0)], 0.8, False), circle((x, y1 - 2.0), 1.05, 16).scale((1, 1)), CS.hull_points([(x - 0.35, y1 - 1.0), (x + 0.35, y1 - 1.0), (x + 0.75, y1 - 5.6), (x - 0.75, y1 - 5.6)]).offset(0.25, RND, 2.0, 12)]
    if kind == "barber":                                        # a shelf of bottles, open scissors over it
        y = y1 - 8.6
        out += [rect(x0 - 1, y - 0.8, x1 + 1, y)]
        for k, x in enumerate(np.linspace(x0 + 1.9, x1 - 1.9, 5)):
            hh = (4.6, 3.6, 5.2, 3.6, 4.6)[k]
            out += [rect(x - 1.05, y - 0.1, x + 1.05, y + hh * 0.6), rect(x - 0.45, y, x + 0.45, y + hh)]
    if kind == "tailor":                                        # a dress form and a coat on a hanger
        x = x0 + n * 0.30
        y = 5.9
        out += [rect(x - 1.7, y - 0.5, x + 1.7, y + 0.6), rect(x - 0.45, y, x + 0.45, y + 3.0),
                poly([(x - 2.1, y + 2.6), (x + 2.1, y + 2.6), (x + 1.1, y + 5.4), (x + 1.75, y + 7.8), (x + 1.3, y + 8.8), (x + 0.5, y + 9.2), (x + 0.5, y + 10.0), (x - 0.5, y + 10.0), (x - 0.5, y + 9.2), (x - 1.3, y + 8.8), (x - 1.75, y + 7.8), (x - 1.1, y + 5.4)])]
        x = x0 + n * 0.74
        t = y1
        out += [rect(x - 0.4, t - 1.6, x + 0.4, t + 0.5), poly([(x - 0.7, t - 1.4), (x + 0.7, t - 1.4), (x + 2.6, t - 2.9), (x + 2.9, t - 7.6), (x + 1.9, t - 7.6), (x + 1.7, t - 5.0), (x + 1.7, t - 9.2), (x - 1.7, t - 9.2), (x - 1.7, t - 5.0), (x - 1.9, t - 7.6), (x - 2.9, t - 7.6), (x - 2.6, t - 2.9)]) - rect(x - 0.2, t - 9.3, x + 0.2, t - 3.6)]
    if kind == "laundry":                                       # shirts on a line
        for k, x in enumerate(np.linspace(x0 + 3.0, x1 - 3.0, 3)):
            t = y1 + 0.3
            out += [poly([(x - 1.0, t), (x + 1.0, t), (x + 2.6, t - 1.7), (x + 1.9, t - 2.7), (x + 1.25, t - 2.2), (x + 1.35, t - 6.4), (x - 1.35, t - 6.4), (x - 1.25, t - 2.2), (x - 1.9, t - 2.7), (x - 2.6, t - 1.7)])]
    return cs_union(out)


def shop(w, ht, kind, side=1, style="a", hg=26.0, dw=8.6, board=False):
    """A shop's whole front in one opening ``w`` wide and ``ht`` high (solid over ``hg``, where the sign goes): a show window over a
    panelled bulkhead, the door to one ``side``, a transom over both, slim iron columns.
    ``board``: a flat board along the top for an awning to be glued to."""
    op = rect(-w / 2, 0, w / 2, ht)
    s = side
    xd0, xd1 = s * (w / 2 - 0.9), s * (w / 2 - 0.9 - dw)          # the door's edges, outer first
    xm = xd1 - s * 0.9                                          # the column between door and window
    xw = -s * (w / 2 - 0.9)
    lo, hi = sorted((xw, xm - s * 0.9))
    yb, yt = 5.4, 19.4
    R = lambda a, b, c, d: rect(min(a, c), b, max(a, c), d)
    col = lambda x, hw, v0=0.0, v1=hg: rect(x - hw, v0, x + hw, v1)
    if style == "a":
        win = _rr(lo, yb + 0.6, hi, yt - 0.5, 0.9)
        n = 4
        q = (hi - lo) / n
        tr = cs_union([_rr(lo + q * k + (0.4 if k else 0.0), yt + 0.6, lo + q * (k + 1) - (0.4 if k < n - 1 else 0.0), hg - 0.9, 0.6) for k in range(n)])
        dl = circle((0, 0), 1.0, 40).scale((2.35, 4.7)).translate(((xd0 + xd1) / 2, 12.4))
        td = _rr(*sorted((xd0 - s * 0.1, xd1 + s * 0.1))[:1], yt + 0.6, max(xd0 - s * 0.1, xd1 + s * 0.1), hg - 0.9, 0.6)
        lights = win + tr + dl + td
        c = (xd0 + xd1) / 2
        o, r = bow((c, 4.3), 0.62, 10)
        rel = r + (dl.offset(0.75, RND, 2.0, 24) - dl) + band([(c - 0.2, 4.2), (c - 1.1, 2.9), (c - 0.6, 1.7)], 0.42) + band([(c + 0.2, 4.2), (c + 1.1, 2.9), (c + 0.6, 1.7)], 0.42)
        m = max(2, int(round((hi - lo) / 5.4)))
        q = (hi - lo) / m
        bulk = cs_union([rect(lo + q * k + 0.5, 1.0, lo + q * (k + 1) - 0.5, yb - 0.5) - rect(lo + q * k + 1.2, 1.7, lo + q * (k + 1) - 1.2, yb - 1.2) + circle((lo + q * (k + 0.5), (yb + 0.5) / 2), 0.72, 16) for k in range(m)])
    else:
        rise = 2.6
        T = np.linspace(0, math.pi, 24)
        ell = np.c_[(lo + hi) / 2 + (hi - lo) / 2 * np.cos(T), yt - 0.5 - 4.0 + 4.0 * np.sin(T) ** 0.7]
        win = poly(np.vstack([[(lo, yb + 0.6), (hi, yb + 0.6)], ell]))
        n = 3
        q = (hi - lo) / n
        tr = cs_union([(circle((lo + q * (k + 0.5), yt + 0.9), q / 2 - 0.45, 32) ^ rect(-60, yt + 0.6, 60, hg - 0.7)) for k in range(n)])
        dl = _arch(4.6, 17.6, "keel", (xd0 + xd1) / 2) ^ rect(-60, 7.4, 60, 99)
        td = circle(((xd0 + xd1) / 2, yt + 0.9), 3.6, 36) ^ rect(-60, yt + 0.6, 60, hg - 0.9)
        lights = win + tr + dl + td
        c = (xd0 + xd1) / 2
        f = feather((c, 1.4), 90, 4.6, 2.2)
        rel = f[0] - f[2] + (rect(c - 2.9, 1.0, c + 2.9, 6.5) - rect(c - 2.2, 1.7, c + 2.2, 5.8))
        m = 7
        q = (hi - lo) / m
        bulk = cs_union([line([(lo + q * k, 1.0), (lo + q * (k + 1), yb - 0.4)], 0.62, False) + line([(lo + q * (k + 1), 1.0), (lo + q * k, yb - 0.4)], 0.62, False) for k in range(m)]) + \
            rect(lo, yb - 0.9, hi, yb - 0.2) + rect(lo, 0.7, hi, 1.4)
        bulk = bulk ^ rect(lo, 0.7, hi, yb)
    knob = circle((xd1 + s * 1.1, 9.4), 0.6, 12)
    gd = goods(kind, lo, hi, yt - 0.6)
    jam = R(xd1 + s * 0.12, 0, xd1 - s * 0.2, yt - 0.9)
    if board:
        lights = lights - rect(-60, hg - 3.1, 60, 60)
    bars = (op - lights) + (gd ^ win)
    bars = bars - jam
    cols = [col(xm, 0.85)]
    ed = [R(-w / 2 - 0.9, 0, -w / 2 + 0.75, hg), R(w / 2 - 0.75, 0, w / 2 + 0.9, hg)]
    cap = cs_union([CS.hull_points([(x - 0.95, hg - 2.6), (x + 0.95, hg - 2.6), (x + 1.35, hg), (x - 1.35, hg)]) for x in (xm, -w / 2 - 0.05, w / 2 + 0.05)] +
                   [rect(x - 1.2, 0, x + 1.2, 1.8) for x in (xm, -w / 2 - 0.05, w / 2 + 0.05)] + [rect(x - 1.2, yt - 0.7, x + 1.2, yt + 0.7) for x in (xm, -w / 2 - 0.05, w / 2 + 0.05)])
    fil = cs_union([rect(x - 0.4, 2.3, x + 0.4, yt - 1.2) for x in (xm, -w / 2 - 0.1, w / 2 + 0.1)])
    sill = R(lo - 0.3, yb - 0.3, hi + 0.3, yb + 0.6)
    trb = rect(-w / 2, yt - 0.5, w / 2, yt + 0.5)
    frame = cs_union(ed)
    if board:
        cap = cap - rect(-60, hg - 3.05, 60, 60)
        frame = frame + rect(-w / 2 - 0.9, hg - 3.0, w / 2 + 0.9, hg)
    seat = op + ((frame + cap) ^ rect(-60, 0, 60, hg))
    fr = [(frame, 0.0, 1.0), (cs_union(cols), -0.7, 1.0), (cap - (lights ^ rect(-60, 0, 60, yt)), -0.7, 1.8), (fil, 0.99, 1.6), (sill, -0.7, 0.9), (trb, -0.7, 0.5), (bulk + rel + knob, -0.65, 0.0),
          (rect(-w / 2 + 0.15, hg, w / 2 - 0.15, ht - 0.15), -0.7, 0.0)]
    r = _insert(op, bars, fr, seat, sash=0.0001)
    r["insert"] = main_(r["insert"] - ext(rect(-60, hg, 60, 99), 0.0, 9.0))      # flush where the sign lies over it
    return r


# ------------------------------------------------------------------ the painted signs' pictures, on a board 36 x 27
def loaf():
    """A round-topped loaf on a board, three slashes in its crust, an ear of wheat to each side, steam over it."""
    top = CS.hull_points([(-10.5, 6.6), (10.5, 6.6), (11.6, 9.4), (10.6, 12.6), (6.0, 15.2), (-6.0, 15.2), (-10.6, 12.6), (-11.6, 9.4)]).offset(-1.0, MIT, 4.0).offset(1.0, RND, 2.0, 24)
    cuts = cs_union([band([(x - 1.7, 9.0), (x + 0.1, 11.0), (x + 0.9, 13.6)], [0.3, 0.62, 0.3]) for x in (-5.6, 0.0, 5.6)])
    brd = _rr(-14.4, 3.4, 14.4, 5.8, 1.1)
    st = cs_union([band([(x, 16.9), (x + 0.9, 18.6), (x - 0.7, 20.6), (x + 0.5, 22.9)], [0.45, 0.7, 0.7, 0.4]) for x in (-5.0, 0.0, 5.0)])
    ear = []
    for k in range(5):
        for s in (-1, 1):
            a = math.radians(90 - s * 30)
            c = np.array([13.7 + s * 0.95, 10.6 + 2.3 * k])
            d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            ear.append(CS.hull_points([tuple(c - d * 1.25), tuple(c + n * 0.62), tuple(c + d * 1.35), tuple(c - n * 0.62)]))
    ear = mirror(cs_union(ear + [rect(13.3, 7.4, 14.1, 21.0), CS.hull_points([(13.2, 20.6), (14.2, 20.6), (13.7, 23.4)])]))
    return [(top - cuts, 1.2), (brd, 0.6), (st, 0.6), (ear, 0.6)]


def teapot():
    """A round-bellied teapot with a curled handle and a swan spout, a cup beside it, steam over both."""
    belly = circle((0, 0), 1.0, 56).scale((7.0, 5.7)).translate((-2.6, 9.9))
    foot = rect(-6.0, 3.6, 0.8, 5.0)
    lid = (circle((0, 0), 1.0, 40).scale((4.2, 2.4)).translate((-2.6, 15.0)) ^ rect(-60, 15.0, 60, 60)) + circle((-2.6, 18.1), 1.0, 20)
    seam = rect(-7.0, 14.45, 1.8, 15.0)
    spout = band([(3.0, 7.4), (6.0, 8.6), (6.6, 11.8), (8.8, 13.8)], [1.7, 1.25, 0.9, 0.85])
    hand = band([(-8.6, 13.0), (-11.6, 14.4), (-13.6, 11.6), (-12.4, 8.0), (-9.2, 6.8)], [0.7, 0.85, 0.9, 0.85, 0.7])
    cup = poly([(9.4, 8.8), (15.0, 8.8), (14.2, 6.2), (13.0, 5.0), (11.4, 5.0), (10.2, 6.2)]) + rect(9.0, 3.6, 15.4, 4.5) + rect(11.5, 4.2, 12.9, 5.4)
    st = cs_union([band([(x, y), (x + 0.8, y + 1.7), (x - 0.6, y + 3.6), (x + 0.5, y + 5.6)], [0.45, 0.68, 0.68, 0.4]) for x, y in ((10.8, 10.6 + 5.4), (13.6, 10.6 + 5.0))])
    leaf = cs_union([CS.hull_points([(-2.6, 7.0), (-2.6 + s * 2.5, 9.2), (-2.6 + s * 3.0, 12.0), (-2.6 + s * 0.8, 10.4)]) for s in (-1, 1)])
    leaf = leaf - rect(-2.95, 6, -2.25, 13)
    return [(belly - seam - leaf + foot, 1.2), (lid - seam, 1.0), (spout + hand, 0.8), (cup, 1.0), (st, 0.6)]


# ------------------------------------------------------------------ the fire escapes
LL, LD, LT = 38.0, 11.0, 1.6                                    # a landing: length, depth, floor
RAIL = 9.4                                                      # its rail over the floor
STO = 33.0                                                      # storey to storey
N9, RUN = 9, 2.12                                               # a flight: steps and going


def _rail_holes(L, style, v0=0.75, v1=RAIL - 1.25, solid=()):
    """What is cut out of a rail ``L`` long, between its floor strip and its top bar; ``solid``: stretches left whole."""
    out = []
    H = v1 - v0
    if style == "a":                                            # pointed leaves standing side by side
        n, q = _fit(L - 1.6, 3.5)
        for k in range(n):
            u = 0.8 + q * (k + 0.5)
            hw = q / 2 - 0.45
            T = np.linspace(0, 1, 13)
            e = np.sin(math.pi * T) ** 0.85 * hw
            P = np.vstack([np.c_[u + e, v0 + H * T], np.c_[u - e, v0 + H * T][::-1][1:-1]])
            out.append(poly(P))
    else:                                                       # hoops under round arches
        n, q = _fit(L - 1.6, 4.4)
        for k in range(n):
            u = 0.8 + q * (k + 0.5)
            r = q / 2 - 0.45
            out.append(circle((u, v0 + r), r, 28))
            c2 = v0 + 2 * r + 0.9
            for s in (-1, 1):
                x = u + s * q / 4
                hw = q / 4 - 0.45
                out.append(poly([(x - hw, c2 + 0.0), (x + hw, c2 + 0.0), (x + hw, v1 - hw), (x, v1), (x - hw, v1 - hw)]))
    cs = cs_union(out)
    for a, b in solid:
        cs = cs - rect(a, -1, b, 99)
    return cs


def landing(style="a", flight=0, hatch=0, slot=0, gate=0):
    """A landing, its wall edge on y = 0, reaching to y = -LD, x from -LL/2 to LL/2, its underside on z = 0. ``flight``: +1 or -1, the
    way the flight to the next landing climbs; ``hatch``: the way the flight that comes up from below climbs; ``slot``: a seat for the
    roof ladder at that x; ``gate``: a whole panel in the rail at that x, for the drop ladder."""
    X, D = LL / 2, LD
    out = rect(-X, -D, X, 0)
    if style == "b":
        out = (out.offset(-4.0, MIT, 4.0).offset(4.0, RND, 2.0, 48) ^ rect(-X, -D, X, -D / 2)) + rect(-X, -D / 2, X, 0)
    n, q = _fit(LL - 2.4, 2.4)
    sl = []
    for k in range(n):
        u = -X + 1.2 + q * (k + 0.5)
        sl += [rect(u - 0.55, -5.0, u + 0.55, -1.2), rect(u - 0.55, -9.6, u + 0.55, -6.2)]
    fl = out - (cs_union(sl) ^ out.offset(-1.6, MIT, 4.0))
    m = slab(fl, 0, LT)
    if hatch:
        a, b = sorted((-hatch * 11.6, hatch * 1.6))
        m = m - box([a, -D + 1.3, -1], [b, -D + 6.0, LT + 1])
        m = m + (slab(rect(a - 1.2, -D + 0.6, b + 1.2, -D + 7.0) - rect(a, -D + 1.3, b, -D + 6.0), 0, LT) ^ slab(out, 0, LT))
    ring = (out - out.offset(-1.2, MIT, 4.0)) - rect(-X + 1.2, -1.2, X - 1.2, 1)
    r = slab(ring, LT - 0.05, LT + RAIL)
    sol = [(gate + X - 3.4, gate + X + 3.4)] if gate else []
    # the front rail's holes, then the ends'
    h = _rail_holes(LL - (0 if style == "a" else 8.0), style, solid=[(a - (0 if style == "a" else 4.0), b - (0 if style == "a" else 4.0)) for a, b in sol])
    x0 = -X + (0 if style == "a" else 4.0)
    A = np.array([[1.0, 0, 0, x0], [0, 0, -1.0, -D], [0, 1.0, 0, LT]])
    r = r - ext(h, -3.0, 1.0).transform(A)
    e = ext(_rail_holes(D - (0 if style == "a" else 4.0), style), -3.0, 3.0)
    for s in (-1, 1):
        r = r - e.transform(np.array([[0, 0, 1.0, s * X], [1.0, 0, 0, -D + (0 if style == "a" else 4.0)], [0, 1.0, 0, LT]]))
    top = (out.offset(0.3, MIT, 4.0) - out.offset(-1.5, MIT, 4.0)) ^ rect(-99, -99, 99, 0)
    top = top - rect(-X + 1.5, -1.5, X - 1.5, 1)
    r = r + slab(top, LT + RAIL - 1.0, LT + RAIL)
    if style == "a":
        r = r + union([slab(rect(s * X - 0.9, -D - 0.3, s * X + 0.9, -D + 1.5) ^ rect(-X - 0.3, -99, X + 0.3, 99), 0, LT + RAIL + 0.8) for s in (-1, 1)])
    for s in (-1, 1):                                           # the ends stand against the wall
        r = r + slab(rect(min(s * X, s * (X - 1.8)), -1.6, max(s * X, s * (X - 1.8)), 0), 0, LT + RAIL)
    m = m + r
    m = m + union([box([u - 3.1, -0.5, 0], [u + 3.1, 1.55, 1.4]) for u in (-13.0, 0.0, 13.0)])
    if gate:                                                    # a pad proud of the rail, for the drop ladder's whole back
        m = m + box([gate - 3.0, -D - 0.3, 0], [gate + 3.0, -D + 0.6, LT + RAIL])
    if slot:
        m = m - box([slot - 2.95, -2.9, LT - 0.8], [slot + 2.95, -1.0, LT + 1])
    if flight:
        rise = (STO - LT - 0.12) / N9
        xs = -15.6
        d = np.array([RUN, rise]) / math.hypot(RUN, rise)
        nn = np.array([d[1], -d[0]])                            # down and to the right
        P0 = np.array([xs + RUN, LT])
        far = 60.0
        strip = lambda a, b: poly([P0 - d * far + nn * a, P0 + d * far + nn * a, P0 + d * far + nn * b, P0 - d * far + nn * b][::-1])
        clip = rect(-X, LT - 0.6, X, STO - 0.12)
        body = strip(-0.05, 1.15) + cs_union([rect(xs + i * RUN, LT + i * rise - 0.05, xs + (i + 1) * RUN + 0.3, LT + (i + 1) * rise) for i in range(N9)])
        body = body ^ clip
        ph = RUN * rise / math.hypot(RUN, rise)
        stringer = strip(-ph - 0.7, 1.15) ^ clip
        hv = 6.6                                                # the handrail over the stringer, upright
        upv = np.array([0.0, 1.0])
        S0 = P0 + nn * (-ph - 0.7)
        par = lambda lo, hi: poly([S0 - d * far + upv * lo, S0 + d * far + upv * lo, S0 + d * far + upv * hi, S0 - d * far + upv * hi])
        pan = par(-0.1, hv) ^ clip ^ rect(xs - 1.0, 0, 99, 99)
        gaps = cs_union([rect(xs + 0.4 + 2.9 * k, 0, xs + 2.35 + 2.9 * k, 99) for k in range(9)]) ^ par(0.0, hv - 1.25)
        pan = pan - gaps
        yo = -D
        zz = lambda cs, y0, y1: ext(cs, -y1, -y0).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]]))      # (x, z) section between two y
        f = zz(body, yo + 0.1, yo + 5.4) + zz(stringer, yo, yo + 1.2) + zz(stringer, yo + 4.4, yo + 5.4) + zz(pan, yo, yo + 1.2)
        if flight < 0:
            f = f.mirror([1.0, 0, 0])
        m = m + f
    return main_(m)


def ladder(L, w=5.4):
    """A flat ladder, printed on its back."""
    q = rect(-w / 2, 0, -w / 2 + 1.3, L) + rect(w / 2 - 1.3, 0, w / 2, L)
    n, p = _fit(L - 1.2, 3.3)
    q = q + cs_union([rect(-w / 2, 0.6 + p * k - 0.5, w / 2, 0.6 + p * k + 0.5) for k in range(n + 1)])
    return ext(q ^ rect(-9, 0, 9, L), 0, 1.6)


# ------------------------------------------------------------------ roofs and yards
def stack(w, d, h, course, pots=2, style="a"):
    """A chimney stack: (solid) its foot on z = 0; ``course(cs, z0, z1)`` lays the brick."""
    cs = rect(-w / 2, -d / 2, w / 2, d / 2)
    m = course(cs, 0, h)
    if style == "a":
        for k, (o, z) in enumerate(((0.35, -4.2), (0.7, -3.4), (1.0, -2.6), (0.6, -0.8))):
            m = m + slab(cs.offset(o, MIT, 4.0), h + z, h + (0 if k == 3 else z + 1.0 if k < 2 else -0.8))
        for y in np.linspace(-d / 2 + 2.4, d / 2 - 2.4, pots):
            m = m + M.cylinder(4.2, 1.75, 1.45, 20).translate([0, y, h - 0.1]) + M.cylinder(0.9, 1.85, 1.85, 20).translate([0, y, h + 3.3]) - M.cylinder(3.0, 0.9, 0.9, 16).translate([0, y, h + 2.0])
    else:
        for o, a, b in ((0.3, -6.2, -5.4), (0.6, -5.4, -4.6), (0.3, -4.6, -3.8), (0.4, -1.8, -1.4), (0.8, -1.4, 0.0)):
            m = m + slab(cs.offset(o, MIT, 4.0), h + a, h + b)
        # a brick hood with two smoke openings under a rounded top
        q = CS.hull_points([(-d / 2, 0), (d / 2, 0), (d / 2, 2.6), (-d / 2, 2.6)]) + circle((0, 2.4), d / 2, 40).scale((1, 0.45)).translate((0, 1.35))
        q = q ^ rect(-d, 0, d, 9)
        hole = cs_union([_arch(2.2, 2.7, "round", s * d * 0.24) for s in (-1, 1)])
        A = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, h - 0.05]])
        m = m + ext(q, -w / 2, w / 2).transform(A) - ext(hole, -w, w).transform(A)
    return m


def tank(r=10.0, h=17.0):
    """The Donnelly's tank: a twelve-sided drum of wide staves, three flat hoops with lugs."""
    a = np.linspace(0, 2 * math.pi, 25)[:-1]
    n = 24
    prof = poly([(r * math.cos(q), r * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 49)[:-1]])
    gr = cs_union([rect(r - 0.35, -0.22, r + 1, 0.22).rotate(360.0 * k / n) for k in range(n)])
    m = slab(prof - gr, 0, h)
    for z, t in ((1.6, 1.0), (5.4, 1.0), (9.6, 1.0), (14.2, 1.0)):
        m = m + slab(prof.offset(0.45, MIT, 4.0), z, z + t) + slab(prof.offset(0.22, MIT, 4.0), z - 0.25, z + 0.01) + box([r - 0.2, -0.9, z - 0.3], [r + 1.0, 0.9, z + t + 0.3])
    return m


def tank_cap(r=10.0):
    """Its roof: six flat falls of felt with a roll on each hip, a hatch, a knob."""
    six = lambda q: poly([(q * math.cos(a), q * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]])
    R = (r + 1.4) / math.cos(math.pi / 6)
    c = M.hull(slab(six(R), 0, 0.9) + slab(six(1.6), 7.4, 7.6))
    for k in range(6):
        a = 2 * math.pi * k / 6
        c = c + M.hull(M.sphere(0.65, 10).translate([(R - 0.5) * math.cos(a), (R - 0.5) * math.sin(a), 0.95]) + M.sphere(0.6, 10).translate([1.4 * math.cos(a), 1.4 * math.sin(a), 7.5]))
    c = c + M.cylinder(1.6, 1.2, 1.2, 16).translate([0, 0, 7.4]) + M.cylinder(1.4, 1.7, 0.6, 16).translate([0, 0, 8.9])
    c = c + (M.hull_points([(x, y, z) for x in (3.2, 7.6) for y in (-2.0, 2.0) for z in (0.5, 5.4 if x < 4 else 3.9)]))
    return c ^ box([-40, -40, 0], [40, 40, 40])


def pigeon(s=1.0):
    """A fat little bird on a round foot."""
    b = M.sphere(1.0, 20).scale([1.5, 0.95, 1.0]).translate([0, 0, 1.0]) + M.sphere(0.72, 16).translate([-1.15, 0, 2.05]) + M.hull_points([(0.9, -0.55, 0.6), (0.9, 0.55, 0.6), (2.5, -0.45, 0.5), (2.5, 0.45, 0.5), (2.4, 0, 1.2), (0.9, 0, 1.7)])
    b = b + M.hull_points([(-1.7, -0.25, 1.9), (-1.7, 0.25, 1.9), (-1.6, 0, 2.4), (-2.3, 0, 1.95)])
    return b.scale([s, s, s]) ^ box([-9, -9, 0.25 * s], [9, 9, 9])


def ash_can(r=3.0, h=8.0, lid=True, ribs=10):
    """A ribbed ash can with its lid on, or heaped."""
    m = M.cylinder(h, r * 0.9, r, 40)
    for k in range(ribs):
        m = m + M.hull(slab(rect(r * 0.9 - 0.4, -0.4, r * 0.9 + 0.35, 0.4), 0.8, 1.0) + slab(rect(r * 0.97 - 0.4, -0.4, r * 0.97 + 0.35, 0.4), h - 1.6, h - 1.4)).rotate([0, 0, 360.0 * k / ribs])
    m = m + slab(circle((0, 0), r * 0.9 + 0.35, 40), 0, 0.8) + M.cylinder(0.5, r * 0.98, r + 0.4, 40).translate([0, 0, h - 1.5]) + slab(circle((0, 0), r + 0.4, 40), h - 1.01, h - 0.2)
    if lid:
        m = m + M.cylinder(1.0, r + 0.6, r * 0.55, 40).translate([0, 0, h - 0.21]) + box([-1.1, -0.5, h + 0.5], [1.1, 0.5, h + 1.8])
    else:
        rng = np.random.default_rng(3)
        for _ in range(8):
            a, q = rng.uniform(0, 6.28), rng.uniform(0, r * 0.55)
            m = m + M.sphere(rng.uniform(1.0, 1.5), 7).rotate([20, 30, 50 * _]).translate([q * math.cos(a), q * math.sin(a), h - 0.2])
    return m


def crate(w=7.0, d=5.4, h=5.0, full=0):
    """A slatted milk crate, bottles' heads showing if ``full``."""
    m = box([-w / 2, -d / 2, 0], [w / 2, d / 2, h])
    for v in (1.35, 3.0):
        g = box([-w / 2 + 1.0, -9, v], [w / 2 - 1.0, 9, v + 0.6]) + box([-9, -d / 2 + 1.0, v], [9, d / 2 - 1.0, v + 0.6])
        m = m - (g - box([-w / 2 + 0.45, -d / 2 + 0.45, -1], [w / 2 - 0.45, d / 2 - 0.45, 99]))
    m = m - box([-w / 2 + 0.9, -d / 2 + 0.9, h - 1.0], [w / 2 - 0.9, d / 2 - 0.9, h + 1])
    if full:
        for i in range(3):
            for j in range(2):
                m = m + M.cylinder(2.4, 0.85, 0.5, 14).translate([(i - 1) * 1.8, (j - 0.5) * 1.8, h - 1.05])
    return m


def flowers(L=9.6, seed=1, z=0.0, d=2.6, hmax=3.2):
    """A row of leaves with heads of bloom standing over them: (leaves, blooms)."""
    rng = np.random.default_rng(seed)
    lv, bl = [], []
    n = int(L / 1.9)
    for k in range(n):
        x = -L / 2 + L * (k + 0.5) / n
        lv.append(M.hull(slab(circle((x, 0), min(d / 2, 1.25), 9), z, z + 0.3) + M.sphere(1.0, 8).scale([1.1, 1.1, 1.0]).translate([x + rng.uniform(-.2, .2), rng.uniform(-.2, .2), z + hmax - 1.4])))
        bl.append(M.sphere(1.0, 9).scale([1.05, 1.05, 0.95]).translate([x + rng.uniform(-.25, .25), rng.uniform(-.25, .25), z + hmax - 0.35]))
    return union(lv), union(bl)


def wash_line(L=44.0, H=19.0):
    """A wash line, flat: two tee posts, the line, a sheet, two shirts, long drawers and stockings."""
    x = L / 2
    q = rect(-x - 1.2, -1.6, -x + 1.2, H) + rect(x - 1.2, -1.6, x + 1.2, H) + rect(-x - 3.2, H - 2.2, -x + 3.2, H - 0.6) + rect(x - 3.2, H - 2.2, x + 3.2, H - 0.6) + \
        mirror(poly([(x - 1.2, H - 6.2), (x - 1.2, H - 4.6), (x - 3.2, H - 2.1), (x - 2.0, H - 1.9)]))
    T = np.linspace(-1, 1, 21)
    y = H - 1.4 - 1.6 * (1 - T ** 2)
    ln = poly(np.vstack([np.c_[T * x, y - 0.55], np.c_[T * x, y + 0.55][::-1]]))
    at = lambda u: H - 1.4 - 1.6 * (1 - (u / x) ** 2)
    cl, cut = [], []
    sh = lambda u, s=1.0: poly([(u + s * a, at(u) + 0.3 + s * b) for a, b in ((-1.3, 0), (1.3, 0), (3.4, -2.2), (2.5, -3.6), (1.8, -3.0), (2.0, -8.0), (-2.0, -8.0), (-1.8, -3.0), (-2.5, -3.6), (-3.4, -2.2))])
    cl += [poly([(-x + 4.6, at(-x + 4.6)), (-x + 14.6, at(-x + 14.6)), (-x + 14.3, 4.2), (-x + 11.4, 4.9), (-x + 8.0, 3.9), (-x + 4.8, 4.7)])]
    cut += [band([(-x + 7.2, at(-x + 7.2) - 1.2), (-x + 7.6, 9), (-x + 7.1, 5.6)], 0.2), band([(-x + 11.6, at(-x + 11.6) - 1.2), (-x + 11.2, 9), (-x + 11.7, 6)], 0.2)]
    cl += [sh(-x + 19.0), sh(-x + 26.6, 0.86)]
    u = -x + 33.0
    cl += [poly([(u - 2.0, at(u) + 0.3), (u + 2.0, at(u) + 0.3), (u + 2.4, at(u) - 9.6), (u + 0.5, at(u) - 9.6), (u + 0.2, at(u) - 3.4), (u - 0.2, at(u) - 3.4), (u - 0.5, at(u) - 9.6), (u - 2.4, at(u) - 9.6)])]
    for u in (-x + 37.6, -x + 39.6):
        cl += [poly([(u - 0.65, at(u) + 0.2), (u + 0.65, at(u) + 0.2), (u + 0.6, at(u) - 4.6), (u + 1.3, at(u) - 5.4), (u + 0.5, at(u) - 6.1), (u - 0.65, at(u) - 5.0)])]
    cl, cut = cs_union(cl), cs_union(cut)
    return ext(q + ln + cl, 0, 1.4) + ext(q, 1.35, 2.2) + ext(cl - cut, 1.35, 1.8)
