"""The desert roadside's own ornament (The Halfway Station and Cafe, building 121). Nothing here is shared with another
building.

- ``roman``: long thin brick, a third of its length out of line from course to course, every bed joint a fine raked line.
- the half sun: a stepped half disc with long and short rays. It is the station's badge (halfway up, halfway down).
- sand-painting bands: ``steps_band`` (stepped terraces nose to nose), ``bolt_band`` (three nested zigzags), ``suns_band``
  (half suns between stepped hills), ``agave_band`` (rosettes of leaves on a line), all flat strips on a coloured ground.
- ``agave``: a fan of curved, pointed leaves; the flowing line in the window and door frames.
- ``text``: the lettering, cut like tin: a heavy left stem, thin strokes, clipped corners and low waists.
- windows and doors, each one part: ``win_mesa``, ``win_agave``, ``win_dune``, ``win_quill``; ``door_sun``, ``door_shop``,
  ``door_tower``, ``door_back``; ``bay_door``.
- the forecourt: pumps with a dial and a globe, tires, an ice chest, a telephone booth, an air stand; the desert plants.

Millimetres at 1:87.1, for a 0.4 mm nozzle at 0.2 mm layers. Local frames are (u, v, w): w = 0 is the wall's face.
"""
import math

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from .core import box, circle, cs_union, poly, rect, slab, union
from .ornament import bezier, ext

MIT, RND = JoinType.Miter, JoinType.Round
PL, GL, CLR = 2.2, 0.4, 0.15                                   # the plug's depth, the glass (two layers), the plug's clearance


# ------------------------------------------------------------------ shapes
def main_(m):
    c = m.decompose()
    return max(c, key=lambda q: q.volume()) if len(c) > 1 else m


def open_(cs, r=0.25):
    """Without the slivers a nozzle cannot lay."""
    return cs.offset(-r, MIT, 4.0).offset(r, MIT, 4.0) ^ cs


def leaf(p0, ang, L, w, bend=0.0, n=14):
    """A pointed leaf from ``p0`` at ``ang`` degrees, ``L`` long and ``w`` wide a third of the way up, bending sideways."""
    a = math.radians(ang)
    t = np.linspace(0, 1, n)
    d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.asarray(p0, float) + np.outer(t * L, d) + np.outer(bend * L * t ** 2, s)
    hw = w / 2 * np.minimum(1.0, 0.62 + 1.2 * t) * np.clip((1 - t ** 2.2), 0, 1) + 0.18 * (1 - t) + 0.16
    g = np.gradient(c, axis=0)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    nr = np.c_[-g[:, 1], g[:, 0]]
    return poly(np.vstack([c + nr * hw[:, None], (c - nr * hw[:, None])[::-1]]))


def agave(c, R, n=7, w=None, a0=8.0, a1=172.0, droop=0.16, gap=0.0):
    """A fan of leaves, the outer ones shorter and curling out; ``gap`` trims them apart."""
    w = R * 0.30 if w is None else w
    out = []
    for k, a in enumerate(np.linspace(a0, a1, n)):
        q = (a - 90.0) / 90.0
        out.append(leaf(c, a, R * (1 - 0.18 * abs(q)), w, bend=droop * q))
    return cs_union(out)


def ray(c, a, r0, r1, w0, w1):
    d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.asarray(c, float)
    return poly([c + d * r0 - s * w0 / 2, c + d * r1 - s * w1 / 2, c + d * r1 + s * w1 / 2, c + d * r0 + s * w0 / 2])


def stepped_dome(c, R, n=4, base=0.0):
    """A half disc drawn in steps, like a stair up and a stair down."""
    out = [rect(c[0] - R, c[1] - base, c[0] + R, c[1] + 0.12 * R)]
    for k in range(n):
        a = (k + 0.55) / n * math.pi / 2
        out.append(rect(c[0] - R * math.cos(a), c[1] - base, c[0] + R * math.cos(a), c[1] + R * math.sin(a) + 0.04 * R))
    return cs_union(out)


def halfsun(c, R, rays=9, core=0.40, w=None):
    """(disc, rays): a half disc and its rays, long and short in turn, square-ended."""
    w = R * 0.11 if w is None else w
    disc = circle(c, R * core, 40) ^ rect(c[0] - R, c[1], c[0] + R, c[1] + R)
    rs = []
    for k, a in enumerate(np.linspace(0, math.pi, rays)):
        if k in (0, rays - 1):
            a += (0.06 if k == 0 else -0.06)
        rs.append(ray(c, a, R * (core + 0.13), R * (1.0 if k % 2 == 0 else 0.80), max(w * 0.75, 0.5), max(w * 1.5, 0.6)))
    return disc, cs_union(rs) ^ rect(c[0] - 2 * R, c[1], c[0] + 2 * R, c[1] + 2 * R)


def ziggurat(w, h, n=3, dx=None, x=0.0):
    """A stepped gable outline, ``w`` wide at the foot."""
    dx = w * 0.12 if dx is None else dx
    return cs_union([rect(x - w / 2 + dx * k, 0, x + w / 2 - dx * k, h * (0.5 + 0.5 * (k + 1) / n) if k else h * (0.5 + 0.5 / n)) for k in range(n)])


def line(pts, w, sq=True):
    """A band of one width along a polyline, mitred."""
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        s = np.array([-d[1], d[0]]) * w / 2
        e = d * (w / 2 if sq else 0)
        out.append(poly([a - e - s, b + e - s, b + e + s, a - e + s]))
    return cs_union(out)


# ------------------------------------------------------------------ brick
def roman(region, bl=6.6, course=1.0, bed=0.2, vj=0.42, datum=0.0, uoff=0.0):
    """Long thin brick inside ``region`` (u, v): the bricks' faces."""
    b = region.bounds()
    if region.is_empty():
        return region
    k0, k1 = int(math.floor((b[1] - datum) / course)) - 1, int(math.ceil((b[3] - datum) / course)) + 1
    joints = []
    for k in range(k0, k1):
        v = datum + k * course
        off = (uoff + bl * ((k % 3) / 3.0)) % bl
        n0, n1 = int(math.floor((b[0] - off) / bl)), int(math.ceil((b[2] - off) / bl))
        joints.append(rect(b[0] - 1, v + course - bed, b[2] + 1, v + course))
        for n in range(n0, n1 + 1):
            u = off + n * bl
            joints.append(rect(u - vj / 2, v - 0.01, u + vj / 2, v + course))
    return region - cs_union(joints)


def soldiers(region, pitch=1.4, gap=0.42, uoff=0.0):
    """Bricks on end."""
    b = region.bounds()
    n0, n1 = int(math.floor((b[0] - uoff) / pitch)), int(math.ceil((b[2] - uoff) / pitch))
    return region - cs_union([rect(uoff + n * pitch - gap / 2, b[1] - 1, uoff + n * pitch + gap / 2, b[3] + 1) for n in range(n0, n1 + 1)])


# ------------------------------------------------------------------ lettering
def _letter(ch, S, t):
    """(outline in a box 1 high, width): S the heavy stem, t the thin stroke."""
    e1, e2 = (2.3, 1.7) if t < 0.14 else (1.0, 1.0)            # small letters have no spurs: they would close the gaps
    c = 0.13                                                   # the clipped corner
    w = {"I": S, "L": 0.62, "F": 0.62, "E": 0.64, "T": 0.72, "W": 0.98, "Y": 0.78, "A": 0.74, "H": 0.74, "C": 0.68, "G": 0.72, "S": 0.68, "O": 0.76, "R": 0.74, "V": 0.76,
         "P": 0.70, "N": 0.86}[ch]
    clip = poly([(c, 0), (w - c, 0), (w, c), (w, 1 - c), (w - c, 1), (c, 1), (0, 1 - c), (0, c)])
    stem = rect(0, 0, S, 1)
    if ch == "I":
        return stem, w
    if ch == "L":
        return stem + rect(0, 0, w, t) + poly([(w - t, 0), (w, 0), (w, e1 * t), (w - t, e2 * t)]), w
    if ch in "FE":
        q = stem + rect(0, 1 - t, w, 1) + rect(0, 0.40, w * 0.84, 0.40 + t) + poly([(w - t, 1), (w, 1), (w, 1 - e1 * t), (w - t, 1 - e2 * t)])
        return (q + rect(0, 0, w, t) + poly([(w - t, 0), (w, 0), (w, e1 * t), (w - t, e2 * t)])) if ch == "E" else q, w
    if ch == "T":
        m = w / 2
        return rect(m - S / 2, 0, m + S / 2, 1) + rect(0, 1 - t, w, 1) + poly([(0, 1), (t, 1), (t, 1 - e2 * t), (0, 1 - e1 * t)]) + \
            poly([(w - t, 1), (w, 1), (w, 1 - e1 * t), (w - t, 1 - e2 * t)]), w
    if ch == "H":
        return stem + rect(w - t * 1.15, 0, w, 1) + rect(0, 0.36, w, 0.36 + t), w
    if ch == "A":
        top = clip ^ rect(-1, 0.5, 2, 2)
        o = top + rect(0, 0, w, 0.51)
        return o - rect(S, -1, w - t * 1.15, 0.36) - rect(S, 0.36 + t, w - t * 1.15, 1 - t), w
    if ch in "WV":
        if ch == "V":
            return poly([(0, 1), (S * 1.05, 1), (w * 0.5 + 0.06, 0.0), (w * 0.5 - 0.10, 0.0)]) + poly([(w, 1), (w - t * 1.1, 1), (w * 0.5 - 0.06, 0), (w * 0.5 + 0.08, 0)]), w
        a, m, b = w * 0.27, w * 0.52, w * 0.77
        return poly([(0, 1), (S, 1), (a + 0.09, 0), (a - 0.09, 0)]) + poly([(a - 0.05, 0), (a + 0.09, 0), (m + 0.03, 0.74), (m - 0.10, 0.74)]) + \
            poly([(m - 0.10, 0.74), (m + 0.10, 0.74), (b + 0.09, 0), (b - 0.09, 0)]) + poly([(b - 0.05, 0), (b + 0.09, 0), (w, 1), (w - t * 1.15, 1)]), w
    if ch == "Y":
        m = w * 0.5
        return rect(m - S / 2, 0, m + S / 2, 0.46) + poly([(0, 1), (S, 1), (m + S / 2, 0.40), (m - S / 2, 0.40)]) + poly([(w, 1), (w - t * 1.2, 1), (m - S * 0.1, 0.40), (m + S / 2, 0.40)]), w
    ring = clip - (rect(S, t, w - t * 1.15, 1 - t))
    if ch == "O":
        return ring, w
    if ch == "C":
        return ring - rect(S, 0.30, w + 1, 0.70), w
    if ch == "G":
        return ring - rect(S, 0.44, w + 1, 0.72) + rect(w * 0.55, 0.44 - t, w, 0.44) + rect(w - t * 1.15, 0.05, w, 0.44), w
    if ch == "S":
        lo = clip ^ rect(-1, 0, 2, 0.46 + t)
        lo = lo - rect(-1, t, w - S, 0.46) - rect(-1, 0.30, 0.0, 1)
        up = (clip ^ rect(-1, 0.46, 2, 1)) - rect(S, 0.46 + t, 2, 1 - t)
        return lo + up + poly([(0, 0), (t, 0), (t, e2 * t), (0, e1 * t)]) + poly([(w, 1), (w - t, 1), (w - t, 1 - e2 * t), (w, 1 - e1 * t)]), w
    if ch in "RP":
        bowl = (clip ^ rect(-1, 0.42, 2, 2)) - rect(S, 0.42 + t, w - t * 1.15, 1 - t)
        q = stem + bowl
        return (q + poly([(S * 0.9, 0.46), (S * 0.9 + S, 0.46), (w, 0), (w - S, 0)])) if ch == "R" else q, w
    if ch == "N":
        return stem + rect(w - t * 1.15, 0, w, 1) + poly([(0, 1), (1.5 * t, 1), (w, 0), (w - 1.5 * t, 0)]), w
    raise KeyError(ch)


def text(s, h, gap=None, thin=0.8, heavy=0.27, wide=1.0):
    """A word ``h`` high from u = 0: (cross-section, width). Thin strokes are at least ``thin`` mm."""
    t = max(thin / h, 0.12)
    S = max(heavy, 1.35 * t)
    gap = 0.13 * h if gap is None else gap
    x, out = 0.0, []
    for ch in s:
        if ch == " ":
            x += 0.45 * h
            continue
        q, w = _letter(ch, S / wide, t / wide)
        out.append(q.scale((h * wide, h)).translate((x, 0)))
        x += w * h * wide + gap
    return cs_union(out), x - gap


def text_down(s, h, pitch, wide=1.0, thin=0.8, heavy=0.27):
    """A word reading downward, its letters centred on u = 0, the first one's top at v = 0."""
    t = max(thin / h, 0.12)
    out = []
    for k, ch in enumerate(s):
        q, w = _letter(ch, max(heavy, 1.35 * t) / wide, t / wide)
        out.append(q.scale((h * wide, h)).translate((-w * h * wide / 2, -h - k * pitch)))
    return cs_union(out)


# ------------------------------------------------------------------ the bands: (ground, relief) flat strips
def _fit(L, p):
    n = max(1, int(round(L / p)))
    return n, L / n


def steps_band(L, h, p=8.0):
    """Stepped terraces standing and hanging, nose to nose, a lightning line left between them."""
    n, q = _fit(L, p)
    out = [rect(0, 0, L, 0.6), rect(0, h - 0.6, L, h)]
    for k in range(n + 1):
        x = k * q
        for j in range(3):
            w = q * (0.36 - 0.12 * j)
            out.append(rect(x - w, 0, x + w, 0.6 + (h - 2.4) * (j + 1) / 3))
            out.append(rect(x + q / 2 - w, h - 0.6 - (h - 2.4) * (j + 1) / 3, x + q / 2 + w, h))
    return cs_union(out) ^ rect(0, 0, L, h)


def bolt_band(L, h, p=6.0):
    """Nested zigzags."""
    n, q = _fit(L, p)
    out = [rect(0, 0, L, 0.6), rect(0, h - 0.6, L, h)]
    a = h * 0.42
    for y in (-0.05 * h, 0.29 * h, 0.63 * h):
        pts = [(q * k / 2, y + (a if k % 2 else 0.0)) for k in range(-1, 2 * n + 2)]
        up = [(x, z + 0.85) for x, z in pts]
        out.append(poly(np.vstack([pts, up[::-1]])))
    return cs_union(out) ^ rect(0, 0, L, h)


def suns_band(L, h, p=13.0):
    """Half suns rising between stepped hills."""
    n, q = _fit(L, p)
    out = [rect(0, 0, L, 0.7), rect(0, h - 0.6, L, h)]
    for k in range(n):
        x = (k + 0.5) * q
        d, r = halfsun((x, 0.6), min(h - 1.5, q * 0.42), rays=7, w=0.6)
        out += [d, r]
    for k in range(n + 1):
        for j in range(3):
            w = q * 0.13 - 0.55 * j
            if w > 0.3:
                out.append(rect(k * q - w, 0, k * q + w, 0.7 + (h - 2.8) * (j + 1) / 3))
    return cs_union(out) ^ rect(0, 0, L, h)


def agave_band(L, h, p=9.0):
    """Agave rosettes on a line, joined by a running wave."""
    n, q = _fit(L, p)
    out = [rect(0, 0, L, 0.7), rect(0, h - 0.6, L, h)]
    for k in range(n):
        x = (k + 0.5) * q
        out.append(agave((x, 0.4), h - 1.5, 5, w=1.05, a0=20, a1=160, droop=0.22))
        if k:
            out.append(circle((k * q, 0.6), 0.9, 20))
    return cs_union(out) ^ rect(0, 0, L, h)


def strip(L, h, relief, t0=1.4, t1=0.6, end=(0.0, 0.0)):
    """A frieze strip: a ground ``t0`` thick and the relief ``t1`` proud of it, its ends cut back by ``end``."""
    g = rect(end[0], 0, L - end[1], h)
    return ext(g, 0, t0) + ext(open_(relief ^ g, 0.2), t0 - 0.05, t0 + t1)


# ------------------------------------------------------------------ windows and doors
def _insert(op, bars, frame, seat, leaf_=None, change=None, sash=0.8, floor=None):
    """One part: glass two layers thick, bars six layers over it, the frame on the wall. ``bars``: a cross-section."""
    plug = op.offset(-CLR, MIT, 4.0)
    if leaf_ is None:
        solid = (plug - plug.offset(-sash, MIT, 4.0)) + (bars ^ plug)
        panes = [c for c in (plug - solid).decompose() if c.offset(-0.8, RND, 2.0, 16).area() < 1e-6]
        solid = solid + cs_union([c.offset(0.06, MIT, 4.0) for c in panes]) if panes else solid
        solid = solid ^ plug
        glass, body = ext(plug, -PL, -PL + GL), ext(solid, -PL + GL - 0.01, -PL + GL + 1.2)
    else:
        glass, body = M(), leaf_(plug)
    lining = plug - plug.offset(-0.62, MIT, 4.0)
    if floor is not None:                                       # a door has no lining along its foot
        lining = lining - rect(-50, -1, 50, floor)
    fr = union([ext(lining, -0.95, 0.3)] + [ext(c, a, b) for c, a, b in frame if not c.is_empty()])
    m = main_(union([glass, body, fr]))
    return dict(insert=m, glass=glass, sash=body, frame=fr - body - glass, cut=op, seat=seat, change=change)


def _inside(op):
    return op.offset(-0.5, MIT, 4.0)


def head_steps(w, h, n=2, dx=1.5, dz=1.5):
    """An opening whose upper corners climb in steps."""
    return cs_union([rect(-w / 2 + dx * k, 0, w / 2 - dx * k, h - dz * (n - k)) for k in range(n + 1)])


def win_mesa(w, h, cols=3, rows=2):
    """The station's window: a stepped head, a half sun set as leaded rays in the transom, fluted jambs under stepped caps,
    a sun coming up over the lintel, a sill on stepped feet."""
    op = head_steps(w, h)
    zt = h * 0.62
    R = min(w / 2 - 0.6, h - zt - 0.6)
    bars = [rect(-w, zt - 0.45, w, zt + 0.45)]
    bars += [rect(-w / 2 + w * k / cols - 0.38, 0, -w / 2 + w * k / cols + 0.38, zt) for k in range(1, cols)]
    bars += [rect(-w, zt * k / rows - 0.35, w, zt * k / rows + 0.35) for k in range(1, rows)]
    bars += [circle((0, zt), R * 0.36, 32) ^ rect(-w, zt, w, h)]
    bars += [ray((0, zt), a, R * 0.3, 40, 0.75, 0.75) for a in np.radians([36, 72, 108, 144])]
    ins = _inside(op)
    out = op.offset(2.1, MIT, 4.0) ^ rect(-50, 0, 50, 99)
    caps = cs_union([rect(s * (w / 2 + 0.95) - 1.6 + 0.35 * j, h - 3.6 + 0.8 * j, s * (w / 2 + 0.95) + 1.6 - 0.35 * j, h - 2.6 + 0.8 * j) for s in (-1, 1) for j in range(3)])
    flutes = cs_union([rect(s * (w / 2 + 0.95) + d - 0.33, 0, s * (w / 2 + 0.95) + d + 0.33, h - 3.6) for s in (-1, 1) for d in (-0.75, 0.55)])
    dsc, rs = halfsun((0, h + 0.5), 5.4, 9, w=0.6)
    back = stepped_dome((0, h + 0.4), 5.8, 4, base=1.2)
    sill = rect(-w / 2 - 2.7, -1.5, w / 2 + 2.7, 0.35)
    feet = cs_union([rect(s * (w / 2 - 0.4) - 1.5 + 0.5 * j, -2.5 - 0.8 * j + 0.2, s * (w / 2 - 0.4) + 1.5 - 0.5 * j, -1.3) for s in (-1, 1) for j in range(2)])
    seat = cs_union([out, back, sill, feet, caps, op])
    fr = [(out - ins, 0.0, 0.8), (flutes - ins, 0.79, 1.4), (caps - ins, 0.79, 1.8), (back - ins, 0.0, 1.0), (rs, 0.99, 1.6), (dsc, 0.99, 2.2),
          (sill - ins, 0.0, 2.2), (feet, 0.0, 1.4), ((op.offset(0.75, MIT, 4.0) - ins) ^ rect(-50, h - 3.2, 50, h + 0.6), 0.79, 1.4)]
    return _insert(op, cs_union(bars), fr, seat)


def win_agave(w, h, mull=True):
    """The shop's show window: two long leaves grow from the sill, up the jambs and cross over the head; a fan of leaves in the
    transom."""
    n = 18
    t = np.linspace(-1, 1, n)
    hd = np.c_[t * w / 2, h - 2.6 + 2.6 * (1 - np.abs(t) ** 2.4)]
    op = poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], hd[::-1]]))
    zt = h * 0.64
    bars = [rect(-w, zt - 0.45, w, zt + 0.45)]
    if mull:
        bars.append(rect(-0.4, 0, 0.4, zt))
    if w < 10:                                                  # a narrow light: three plain leaves
        bars += [leaf((0, zt - 0.3), a, L * (h - zt), 1.3, bend=0.12 * (a - 90) / 90) for a, L in ((38, 0.80), (90, 0.92), (142, 0.80))]
    for a, L in ((24, 0.62), (57, 0.92), (90, 1.02), (123, 0.92), (156, 0.62)) if w >= 10 else ():
        q = leaf((0, zt), a, L * min(h - zt + 1.6, w * 0.62), 1.5, bend=0.18 * (a - 90) / 90)
        bars.append(q - q.offset(-0.75, RND, 2.0, 16))
    ins = _inside(op)
    base = op.offset(1.0, RND, 2.0, 24) ^ rect(-50, 0, 50, 99)
    lv, vein = [], []
    slim = w < 10
    lean = 0.28 if slim else 1.0                                # beside a narrow light the leaves keep close
    for s in (-1, 1):
        x = s * (w / 2 + (0.85 if slim else 1.1))
        ctr = [(x + s * 0.5, -0.6), (x + s * 0.5, h * 0.30), (x - s * 0.15, h * 0.72), (x - s * w * 0.12, h - 0.4), (s * w * 0.06, h + 1.9), (-s * w * 0.18, h + 3.4)]
        P = _spline(ctr, 8)
        g = np.gradient(P, axis=0)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        N = np.c_[-g[:, 1], g[:, 0]]
        tt = np.linspace(0, 1, len(P))
        hw = np.interp(tt, [0, 0.15, 0.7, 1.0], [0.7, 1.15, 1.0, 0.25])
        lv.append(poly(np.vstack([P + N * hw[:, None], (P - N * hw[:, None])[::-1]])))
        k = slice(2, int(len(P) * 0.80))
        vein.append(poly(np.vstack([P[k] + N[k] * 0.25, (P[k] - N[k] * 0.25)[::-1]])))
        lv.append(leaf((x + s * 0.3, -0.4), 90 - s * 28 * lean, h * 0.30, 1.3, bend=-s * 0.12 * lean))
        lv.append(leaf((x + s * 0.2, h * 0.34), 90 - s * 24 * lean, h * 0.26, 1.1, bend=-s * 0.12 * lean))
    fan = agave((0, h + 1.2), 4.4, 5, w=1.2, a0=38, a1=142)
    sl = 2.3 if slim else 2.4
    sill = rect(-w / 2 - sl, -1.7, w / 2 + sl, 0.3) + rect(-w / 2 - 1.4, -2.5, w / 2 + 1.4, -1.6)
    allv = cs_union(lv) ^ (rect(-w / 2 - 2.3, -3, w / 2 + 2.3, h + 9) if slim else rect(-50, -50, 50, 99))
    seat = cs_union([base, allv, fan, sill, op])
    fr = [(base - ins, 0.0, 0.8), (allv - ins, 0.0, 1.2), (allv.offset(-0.3, RND, 2.0, 16) - ins - cs_union(vein), 1.19, 1.8), (fan - ins, 0.0, 1.0),
          (sill - ins, 0.0, 1.2), (rect(-w / 2 - 2.0, -1.2, w / 2 + 2.0, 0.1) - ins, 1.19, 2.0)]
    return _insert(op, cs_union(bars), fr, seat)


def _spline(pts, n=10):
    P = np.asarray(pts, float)
    out = []
    for i in range(len(P) - 1):
        b, c = P[i], P[i + 1]
        a = P[i - 1] if i else 2 * b - c
        d = P[i + 2] if i + 2 < len(P) else 2 * c - b
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    out.append(P[-1:])
    return np.vstack(out)


def win_dune(w, h, cols=2, sense=1):
    """The cafe's window: a low wide light under a drift of dunes, each dune lapping over the one behind; ripples for bars."""
    op = rect(-w / 2, 0, w / 2, h)
    op = op.offset(-1.2, MIT, 4.0).offset(1.2, RND, 2.0, 24)
    x = np.linspace(-w / 2 - 6, w / 2 + 6, 40)

    def wave(y, amp, ph, per):
        return np.c_[x, y + amp * np.sin(2 * math.pi * (sense * x / per + ph))]
    bars = []
    for y, ph in ((h * 0.70, 0.0), (h * 0.84, 0.18)):
        q = wave(y, 0.55, ph, w * 0.9)
        bars.append(poly(np.vstack([q - [0, 0.38], (q + [0, 0.38])[::-1]])))
    bars += [rect(-w / 2 + w * k / cols - 0.45, 0, -w / 2 + w * k / cols + 0.45, h * 0.72) for k in range(1, cols)]
    ins = _inside(op)
    lim = rect(-w / 2 - 2.4, 0, w / 2 + 2.4, h + 9).offset(-1.0, MIT, 4.0).offset(1.0, RND, 2.0, 24)

    def dune(y, amp, ph, y0):
        q = np.array([(a, y + amp * abs(math.sin(math.pi * (sense * a / (w * 0.62) + ph))) ** 1.5) for a in x])
        return poly(np.vstack([[(x[0], y0), (x[-1], y0)], q[::-1]])) ^ lim
    d3, d2, d1 = dune(h + 2.4, 3.0, 0.10, h - 0.8), dune(h + 1.5, 2.4, 0.42, h - 0.8), dune(h + 0.7, 1.7, 0.75, h - 0.8)
    jamb = rect(-w / 2 - 1.9, 0, w / 2 + 1.9, h + 0.6) - ins
    rip = cs_union([rect(s * (w / 2 + 1.05) - 0.34 + 0.85 * j - 0.42, 0.2, s * (w / 2 + 1.05) + 0.34 + 0.85 * j - 0.42, h + 0.4) for s in (-1, 1) for j in range(2)])
    sill = rect(-w / 2 - 2.5, -1.4, w / 2 + 2.5, 0.35)
    seat = cs_union([d3, d2, d1, rect(-w / 2 - 1.9, 0, w / 2 + 1.9, h + 0.6), sill, op])
    fr = [(jamb, 0.0, 0.8), (rip - ins, 0.79, 1.4), (d3 - ins, 0.0, 1.0), (d2 - ins, 0.0, 1.6), (d1 - ins, 0.0, 2.2), (sill - ins, 0.0, 2.0)]
    return _insert(op, cs_union(bars), fr, seat)


def win_quill(w=6.0, h=14.0):
    """The small lights at the back: a pointed head, a quill laid over it with its barbs down the jambs, chevron bars."""
    op = poly([(-w / 2, 0), (w / 2, 0), (w / 2, h - w * 0.55), (0, h), (-w / 2, h - w * 0.55)])
    bars = [line([(-w, k * h / 4 + w * 0.30), (0, k * h / 4 + 1.5 + w * 0.30), (w, k * h / 4 + w * 0.30)], 0.76, False) for k in (0.4, 1.4, 2.35)]
    ins = _inside(op)
    base = op.offset(1.6, MIT, 4.0) ^ rect(-50, 0, 50, 99)
    barbs = []
    for s in (-1, 1):
        for k in range(6):
            v = 0.3 + k * (h - w * 0.55 + 0.6) / 6
            barbs.append(poly([(s * (w / 2 - 0.2), v), (s * (w / 2 + 2.1), v + 1.7), (s * (w / 2 + 2.1), v + 2.45), (s * (w / 2 - 0.2), v + 1.35)]))
        d = np.array([-s * w / 2, w * 0.55])
        d = d / np.linalg.norm(d)
        for k in range(3):
            p = np.array([s * w / 2, h - w * 0.55]) + d * (0.5 + k * 1.35)
            barbs.append(ray(p, math.pi / 2 - s * 0.35, -0.3, 2.9 - 0.25 * k, 0.9, 0.62))
    quill = rect(-0.55, h - 0.6, 0.55, h + 4.4)
    sill = rect(-w / 2 - 2.0, -1.3, w / 2 + 2.0, 0.3) + poly([(-1.8, -1.2), (1.8, -1.2), (0, -2.9)])
    b = open_(cs_union(barbs) + quill, 0.2)
    seat = cs_union([base, b, sill, op])
    fr = [(base - ins, 0.0, 0.8), (b - ins, 0.0, 1.4), (sill - ins, 0.0, 1.8)]
    return _insert(op, cs_union(bars), fr, seat)


def _door(op, light, relief, frame, seat, w):
    """A door leaf in its own colour (no glass: its lights are sunk and dark), the frame and ironwork above 1.4 mm in the frame's."""
    def lf(plug):
        B, F = -PL, -PL + 1.4
        return ext(plug, B, F - 0.6) + ext(plug - light, F - 0.61, F) + ext(open_(relief ^ plug.offset(-0.4, MIT, 4.0), 0.2) - light, F - 0.1, F + 0.6)
    return _insert(op, CS(), frame, seat, leaf_=lf, change=1.4, floor=0.8)


def door_sun(w=15.0, h=25.0):
    """The cafe's doors, a pair on the cut corner: one sun rising across both leaves, agaves under it; the frame two tall
    stepped pylons with leaves arching from one to the other under a sun of their own."""
    op = head_steps(w, h, 2, 1.6, 1.5)
    split = rect(-0.3, 0, 0.3, h)
    c = (0, h * 0.50)
    R = w / 2 - 1.0
    d, rs = halfsun(c, R, 9, core=0.34, w=0.75)
    glass = (circle(c, R, 48) ^ rect(-R, c[1], R, h)) - d - rs - rect(-0.65, 0, 0.65, h)
    glass = open_(glass, 0.35)
    low = cs_union([agave((s * w * 0.25, 1.9), 6.8, 5, w=1.35, a0=28, a1=152, droop=0.2) for s in (-1, 1)])
    push = cs_union([line([(s * 1.5, c[1] - 4.4), (s * 2.3, c[1] - 3.3), (s * 1.5, c[1] - 2.2), (s * 2.3, c[1] - 1.1)], 0.8) for s in (-1, 1)])
    relief = low + d + push
    ins = _inside(op)
    g = rect(-50, 0, 50, 99)
    pyl = cs_union([rect(s * (w / 2 + 2.1) - 2.6 + 0.6 * j, 0, s * (w / 2 + 2.1) + 2.6 - 0.6 * j, h - 2.0 + 1.9 * j) for s in (-1, 1) for j in range(3)])
    fl = cs_union([rect(s * (w / 2 + 2.1) + q - 0.4, 1.8, s * (w / 2 + 2.1) + q + 0.4, h + v) for s in (-1, 1) for q, v in ((-1.25, -3.2), (0.0, 0.2), (1.25, -3.2))])
    lint = op.offset(1.6, MIT, 4.0) ^ rect(-50, h - 5, 50, 99)
    arch = []
    for s in (-1, 1):
        for L, w_, a, b in ((11.0, 1.7, 52, 0.24), (8.4, 1.5, 32, 0.20), (7.4, 1.4, 74, 0.22)):
            arch.append(leaf((s * (w / 2 + 1.2), h - 1.4), 90 + s * (90 - a), L, w_, bend=s * b))
    arch = cs_union(arch) ^ rect(-w / 2 - 4.6, 0, w / 2 + 4.6, h + 9)
    ds, rr = halfsun((0, h + 2.0), 4.8, 7, w=0.7)
    dome = stepped_dome((0, h + 1.9), 5.4, 4, base=2.4)
    seat = cs_union([pyl, lint, arch, dome, op]) ^ g
    fr = [((lint - ins), 0.0, 0.8), (pyl - ins, 0.0, 1.4), (fl - ins, 1.39, 2.0), (dome - ins, 0.0, 1.0), (arch - ins, 0.0, 1.6), (rr, 0.99, 2.0), (ds, 0.99, 2.6)]
    return _door(op, glass + (split ^ rect(-1, 0, 1, h)), relief, fr, seat, w)


def door_shop(w=9.6, h=23.4):
    """The shop's door: a tall light behind a growing agave stalk; bent-leaf jambs."""
    op = poly(np.vstack([[(-w / 2, 0), (w / 2, 0)], [(x, h - 2.2 + 2.2 * (1 - abs(2 * x / w) ** 2.4)) for x in np.linspace(w / 2, -w / 2, 15)]]))
    lt = (op.offset(-1.7, MIT, 4.0) ^ rect(-9, h * 0.36, 9, h))
    stalk = rect(-0.42, 0, 0.42, h) + cs_union([leaf((0, h * z), 90 - s * 48, 3.6, 1.1, bend=s * 0.12) for z in (0.42, 0.55, 0.68, 0.80) for s in (-1, 1)])
    glass = open_(lt - stalk, 0.35)
    relief = agave((0, 1.6), 6.0, 5, w=1.3, a0=30, a1=150, droop=0.2) + rect(w / 2 - 1.9, h * 0.38, w / 2 - 1.1, h * 0.52)
    ins = _inside(op)
    base = op.offset(1.7, RND, 2.0, 24) ^ rect(-50, 0, 50, 99)
    lv = []
    for s in (-1, 1):
        for k in range(4):
            lv.append(leaf((s * (w / 2 + 0.7), 0.2 + k * h * 0.235), 90 - s * 13, h * 0.33, 1.5, bend=s * 0.10))
    lv = cs_union(lv) ^ rect(-50, 0, 50, h + 4)
    fan = agave((0, h + 0.8), 4.6, 7, w=1.1, a0=14, a1=166)
    seat = cs_union([base, lv, fan, op]) ^ rect(-50, 0, 50, 99)
    fr = [(base - ins, 0.0, 0.8), (lv - ins, 0.0, 1.6), (fan - ins, 0.0, 1.4), ((op.offset(0.8, RND, 2.0, 24) - ins) ^ rect(-50, 0, 50, 99), 0.79, 1.2)]
    return _door(op, glass, relief, fr, seat, w)


def door_tower(w=9.4, h=24.0):
    """The office door in the tower's foot: ladder of stepped lights, a lightning bolt for a handle, stepped jambs."""
    op = head_steps(w, h, 2, 1.4, 1.4)
    glass = cs_union([rect(-w / 2 + 1.7 + 0.45 * k, 8.2 + 3.4 * k, w / 2 - 1.7 - 0.45 * k, 10.6 + 3.4 * k) for k in range(4)])
    relief = cs_union([line([(-w / 2 + 1.0, 1.6 + 1.7 * k), (0, 3.6 + 1.7 * k), (w / 2 - 1.0, 1.6 + 1.7 * k)], 0.8, False) for k in range(3)])
    ins = _inside(op)
    g = rect(-50, 0, 50, 99)
    a, b, c = (op.offset(q, MIT, 4.0) ^ g for q in (3.0, 2.0, 1.0))
    ears = cs_union([rect(s * (w / 2 + 2.4) - 1.0, h - 4.4 + 1.3 * j, s * (w / 2 + 2.4) + 1.0 + 0.0 * j, h - 3.7 + 1.3 * j) for s in (-1, 1) for j in range(4)])
    ds, rr = halfsun((0, h + 2.9), 4.2, 7, w=0.7)
    dome = stepped_dome((0, h + 2.8), 4.6, 3, base=1.2)
    seat = cs_union([a, dome, ears, op])
    fr = [(a - ins, 0.0, 0.8), (b - ins, 0.79, 1.4), (c - ins, 1.39, 2.0), (ears - ins, 0.79, 1.6), (dome - ins, 0.0, 1.0), (rr, 0.99, 1.6), (ds, 0.99, 2.0)]
    return _door(op, glass, relief, fr, seat, w)


def door_back(w=8.8, h=22.0, badge="sun"):
    """A plain door with a badge: a sun, a moon or (the kitchen's) a screen of slats."""
    op = rect(-w / 2, 0, w / 2, h)
    if badge == "slats":
        glass = cs_union([rect(-w / 2 + 1.4, h * 0.45 + 1.6 * k, w / 2 - 1.4, h * 0.45 + 1.6 * k + 0.8) for k in range(6)])
        relief = rect(-w / 2 + 1.3, 1.6, w / 2 - 1.3, h * 0.38) - rect(-w / 2 + 2.1, 2.4, w / 2 - 2.1, h * 0.38 - 0.8)
    else:
        glass = CS()
        y = h * 0.68
        disc = circle((0, y), 1.7, 32)
        relief = (disc + cs_union([ray((0, y), a, 2.2, 3.1, 0.6, 0.6) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)])) if badge == "sun" else \
            circle((-0.3, y), 2.5, 36) - circle((0.9, y + 0.4), 2.0, 36)
        relief = relief + rect(-w / 2 + 1.4, 2.0, w / 2 - 1.4, 2.8) + rect(-w / 2 + 1.4, h * 0.40, w / 2 - 1.4, h * 0.40 + 0.8)
    relief = relief + circle((w / 2 - 1.3, h * 0.46), 0.6, 12)
    ins = _inside(op)
    g = rect(-50, 0, 50, 99)
    base = op.offset(1.5, MIT, 4.0) ^ g
    hd = rect(-w / 2 - 2.3, h + 0.5, w / 2 + 2.3, h + 1.9) + rect(-w / 2 - 1.3, h + 1.8, w / 2 + 1.3, h + 2.9) + rect(-w / 2 + 0.6, h + 2.8, w / 2 - 0.6, h + 3.9)
    qu = cs_union([rect(s * (w / 2 + 0.75) - 0.35, 0, s * (w / 2 + 0.75) + 0.35, h) for s in (-1, 1)])
    fr = [(base - ins, 0.0, 0.8), (qu - ins, 0.79, 1.2), (hd - ins, 0.0, 1.8)]
    return _door(op, glass, relief, fr, cs_union([base, hd, op]), w)


def bay_door(w=22.0, h=26.0):
    """A service bay's door: five sections of raised panels, one of them glazed, a stepped brow with a wrench-flat rhythm."""
    op = head_steps(w, h, 2, 2.0, 1.2)
    n = 5
    sec = h / n
    lights, panels = [], []
    for r in range(n):
        for k in range(4):
            u0, u1 = -w / 2 + 0.9 + k * (w - 1.8) / 4 + 0.45, -w / 2 + 0.9 + (k + 1) * (w - 1.8) / 4 - 0.45
            q = rect(u0, r * sec + 0.75, u1, (r + 1) * sec - 0.75)
            (lights if r == 3 else panels).append(q)
    grooves = cs_union([rect(-w, r * sec - 0.25, w, r * sec + 0.25) for r in range(1, n)])
    glass = cs_union(lights) ^ op.offset(-0.9, MIT, 4.0)
    relief = cs_union([(p - p.offset(-0.75, MIT, 4.0)) + rect(p.bounds()[0], (p.bounds()[1] + p.bounds()[3]) / 2 - 0.4, p.bounds()[2], (p.bounds()[1] + p.bounds()[3]) / 2 + 0.4) for p in panels])
    ins = _inside(op)
    g = rect(-50, 0, 50, 99)
    base = op.offset(2.0, MIT, 4.0) ^ g
    ed = (op.offset(2.0, MIT, 4.0) - op.offset(1.1, MIT, 4.0)) ^ g
    keys = cs_union([rect(x - 0.8, h - 0.1, x + 0.8, h + 3.2 - 0.35 * abs(k)) for k, x in zip(range(-3, 4), np.linspace(-w * 0.27, w * 0.27, 7))])
    guard = cs_union([rect(s * (w / 2 + 1.3) - 1.3, 0, s * (w / 2 + 1.3) + 1.3, 5.0) for s in (-1, 1)])
    fr = [(base - ins, 0.0, 0.8), (ed, 0.79, 1.4), (keys - ins, 0.0, 1.8), (guard - ins, 0.0, 2.0)]
    return _door(op, glass + grooves, relief, fr, cs_union([base, keys, guard, op]), w)


# ------------------------------------------------------------------ the forecourt (each stands on z = 0)
def _ring_y(r0, r1, y0, y1, c):
    """A ring about the y axis at c = (x, z)."""
    a = M.cylinder(y1 - y0, r1, r1, 32) - (M.cylinder(y1 - y0 + 2, r0, r0, 28).translate([0, 0, -1]) if r0 > 0 else M())
    return a.rotate([-90, 0, 0]).translate([c[0], y0, c[1]])


def _tube(pts, r, seg=10):
    s = [M.sphere(r, seg).translate(list(map(float, p))) for p in pts]
    return union([M.hull(s[i] + s[i + 1]) for i in range(len(s) - 1)])


def pump(x, y):
    """A filling pump 25 mm to the top of its globe: stepped foot, fluted body, a dial each side, a hose at each end, the globe a
    disc with a half sun on it. Returns (solid, height where the globe begins)."""
    parts = [box([-3.7, -2.9, 0], [3.7, 2.9, 1.8]), box([-3.3, -2.5, 1.7], [3.3, 2.5, 3.0])]
    body = cs_union([rect(-2.6, -2.2, 2.6, 2.2), rect(-3.0, -1.7, 3.0, 1.7)])
    parts.append(slab(body, 2.9, 15.0))
    for j, (hx, hy, z0, z1) in enumerate(((3.0, 1.9, 15.0, 16.4), (2.4, 1.7, 16.3, 17.8), (1.8, 1.45, 17.7, 19.0))):
        parts.append(box([-hx, -hy, z0 - 0.05], [hx, hy, z1]))
    for s in (-1, 1):
        a, b = sorted((s * 2.1, s * 2.7))
        parts.append(_ring_y(1.75, 2.35, a, b, (0, 12.0)))
        parts.append(union([box([-0.35, min(s * 2.1, s * 2.5), 11.7], [0.35, max(s * 2.1, s * 2.5), 13.4]), box([-0.3, min(s * 2.1, s * 2.5), 11.7], [1.4, max(s * 2.1, s * 2.5), 12.3])]))
        for k in range(4):                                     # the meter's grille
            parts.append(box([-1.9, min(s * 2.0, s * 2.55), 4.0 + 1.4 * k], [1.9, max(s * 2.0, s * 2.55), 4.8 + 1.4 * k]))
        e = s * 3.05
        parts.append(_tube([(e, -1.0, 13.6), (e + s * 0.02, -1.25, 11.0), (e + s * 0.02, -1.1, 7.0), (e + s * 0.02, -0.3, 4.9), (e + s * 0.02, 0.7, 5.2), (e + s * 0.02, 1.1, 7.6), (e + s * 0.02, 1.1, 9.6)], 0.55))
        parts.append(box([min(e - s * 0.2, e + s * 0.75), 0.55, 9.2], [max(e - s * 0.2, e + s * 0.75), 1.65, 12.0]))
    zg = 19.0
    globe = _ring_y(0.0, 2.9, -1.3, 1.3, (0, zg + 2.9)) + box([-1.75, -1.3, zg - 0.05], [1.75, 1.3, zg + 1.0])
    d, r = halfsun((0, 0), 2.4, 7, core=0.42, w=0.6)
    for s in (-1, 1):
        q = ext(d + r, 0, 0.5).transform(np.array([[1.0, 0, 0, 0], [0, 0, float(s), s * 1.28], [0, 1.0, 0, zg + 2.3]]))
        globe = globe + (q if q.volume() > 0 else M())
    return (union(parts) + globe).translate([x, y, 0]), zg


def oil_rack(x, y):
    """Bottles of oil in two tiers, half sunk in the rack's core."""
    p = [box([-2.9, -1.3, 0], [2.9, 1.3, 1.6]), box([-2.6, -0.8, 1.5], [2.6, 0.8, 9.2]), box([-2.9, -0.9, 8.6], [2.9, 0.9, 9.6])]
    for z in (1.6, 5.2):
        for s in (-1, 1):
            for k in range(4):
                c = [-1.95 + 1.3 * k, s * 0.95, z]
                p.append(M.cylinder(2.2, 0.55, 0.55, 12).translate(c) + M.cylinder(0.9, 0.55, 0.3, 12).translate([c[0], c[1], z + 2.15]))
        if z > 2:
            p.append(M.hull_points([(sx * 2.6, sy * h, zz) for sx in (-1, 1) for sy in (-1, 1) for h, zz in ((0.75, z - 1.1), (1.5, z - 0.3), (1.5, z + 0.02))]))
    return union(p).translate([x, y, 0])


def tires(x, y, n=4, r=3.9):
    """A stack of tires with tread."""
    p = []
    for k in range(n):
        a = [r, r - 0.55][0]
        prof = [(1.7, 0.0), (a - 0.5, 0.0), (a, 0.45), (a, 1.55), (a - 0.5, 2.0), (1.7, 2.0)]
        t = M.revolve(poly(prof), 40)
        t = t - union([box([a - 0.35, -0.25, 0.5], [a + 1, 0.25, 1.5]).rotate([0, 0, q]) for q in range(0, 360, 15)])
        p.append(t.rotate([0, 0, 7.0 * k]).translate([0, 0, 2.0 * k - 0.02 * k]))
    return union(p).translate([x, y, 0])


def phone_booth(w=12.4, d=11.4):
    """A wooden telephone booth of the 1930s, its door to -y: tall open lights on two sides, a folding door half open, the
    telephone on the back wall over a shelf, a signboard over the door. Returns (solid, (face y, foot of the sign))."""
    a, b, zl, zh = w / 2, d / 2, 7.4, 21.4
    p = [box([-a - 0.7, -b - 0.7, 0], [a + 0.7, b + 0.7, 1.6]), box([-a, b - 1.6, 1.5], [a, b, 24.6])]
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sorted((sx * a, sx * (a - 2.0))), sorted((sy * b, sy * (b - 2.0)))
            p.append(box([x[0], y[0], 1.5], [x[1], y[1], 24.6]))
        x = sorted((sx * (a - 0.3), sx * (a - 1.7)))
        side = rect(-b, 1.5, b, 24.6) - cs_union([rect(s0, z0, s0 + 3.1, z1) for s0 in (-3.55, 0.45) for z0, z1 in ((zl, 13.9), (14.9, zh))])
        p.append(ext(side, 0, 1.4).transform(np.array([[0, 0, 1.0, x[0]], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])))
        for z0, z1 in ((2.6, 3.4), (5.6, 6.4)):                 # a raised panel under the lights
            e = sorted((sx * (a - 0.4), sx * (a + 0.1)))
            p.append(box([e[0], -3.2, z0], [e[1], 3.2, z1]))
    p.append(box([-a, -b, zh], [a, -b + 1.8, 24.6]))
    # the door: two leaves folded in, hung from the right-hand post
    for q0, q1 in (((a - 1.6, -b + 1.0), (a - 3.7, 0.0)), ((a - 3.7, 0.0), (a - 5.9, -b + 1.0))):
        q0, q1 = np.array(q0), np.array(q1)
        u = (q1 - q0) / np.linalg.norm(q1 - q0)
        L = np.linalg.norm(q1 - q0)
        leaf_ = rect(-0.5, 1.5, L + 0.5, 24.0) - rect(L / 2 - 1.35, zl, L / 2 + 1.35, zh)
        p.append(ext(leaf_, -0.6, 0.6).transform(np.array([[u[0], 0, u[1], q0[0]], [u[1], 0, -u[0], q0[1]], [0, 1.0, 0, 0]])))
    # the telephone, its shelf and the handset at its side
    y = b - 1.6
    x = -2.2
    p.append(M.hull_points([(x + s * 1.7, y_, z) for s in (-1, 1) for y_, z in ((y + 0.1, 9.6), (y - 2.2, 12.0), (y - 2.2, 16.2), (y - 1.4, 17.4), (y + 0.1, 17.4))]))
    p.append(_ring_y(0.4, 1.2, y - 2.8, y - 2.1, (x, 14.4)))
    p.append(M.hull_points([(x + s * 0.55 + 2.2, y_, z) for s in (-1, 1) for y_, z in ((y + 0.1, 10.0), (y - 1.4, 11.6), (y - 1.4, 16.4), (y + 0.1, 16.4))]))
    p.append(M.hull_points([(s * (a - 1.5), y_, z) for s in (-1, 1) for y_, z in ((y + 0.1, 5.2), (y - 2.4, 7.8), (y - 2.4, 8.6), (y + 0.1, 8.6))]))
    # the roof: a flat lid and, over the door, the low curved board that carries the sign
    p.append(M.hull(box([-a, -b, 23.6], [a, b, 23.7]) + box([-a - 0.9, -b - 0.9, 24.6], [a + 0.9, b + 0.9, 25.8])))
    x_ = np.linspace(-8.6, 8.6, 21)
    top = 31.4 + 1.6 * (1 - (x_ / 8.6) ** 2)
    board = poly([(-7.7, 25.7), (7.7, 25.7), (8.6, 26.6), *zip(x_[::-1], top[::-1]), (-8.6, 26.6)])
    p.append(ext(board, 0, 2.6).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -b + 1.9], [0, 1.0, 0, 0]])))
    return main_(union(p)), (-b - 0.7, board)


# ------------------------------------------------------------------ the desert
def saguaro(x, y, h=24.0, r=1.9, arms=((8.5, 0, 4.6, 7.5), (11.5, 180, 4.4, 5.5)), turn=0.0):
    """A ribbed trunk with arms that leave it at 45 degrees and turn up: (height, bearing, reach, length) each."""
    def rib(rr, n=10):
        a = np.linspace(0, 2 * math.pi, 6 * n, endpoint=False)
        q = rr * (1 + 0.11 * np.cos(n * a))
        return poly(np.c_[q * np.cos(a), q * np.sin(a)])

    def column(rr, z0, z1):
        cs = rib(rr)
        return slab(cs, z0, z1 - rr) + (M.sphere(rr * 1.02, 28).translate([0, 0, z1 - rr]))
    p = [column(r, 0, h)]
    for z, b, out, L in arms:
        rr = r * 0.74
        ca, sa = math.cos(math.radians(b)), math.sin(math.radians(b))
        P = [(0, 0, z), (ca * out * 0.72, sa * out * 0.72, z + out * 0.78), (ca * out, sa * out, z + out * 1.30)]
        p.append(_tube(P, rr, 16))
        p.append(column(rr, 0, L).translate([ca * out, sa * out, z + out * 1.30 - 0.3]))
    return union(p).rotate([0, 0, turn]).translate([x, y, 0])


def agave_plant(x, y, R=5.0, h=5.6, n=9, turn=0.0, stalk=0.0):
    """A rosette of thick pointed leaves standing at 45 degrees and steeper, two tiers; ``stalk``: a flower stem that tall."""
    p = [M.cylinder(1.6, R * 0.34, R * 0.22, 16)]
    for tier, (k, rr, hh, w) in enumerate(((n, R, h * 0.80, 2.0), (max(5, n - 3), R * 0.56, h, 1.7))):
        for i in range(k):
            a = 2 * math.pi * (i + 0.5 * tier) / k
            d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            sec = []
            for t, ww, th in ((0.05, w * 0.8, 1.5), (0.45, w, 1.2), (0.78, w * 0.62, 1.0), (1.0, 0.62, 0.62)):
                c = d * rr * (0.14 + 0.86 * t)
                zc = hh * (0.10 + 0.90 * t ** 0.92)
                sec.append([(*(c + s * e * ww / 2 + d * g * th * 0.35), zc + g2 * th / 2) for e in (-1, 1) for g, g2 in ((-1, 1), (1, -1), (0.4, 1))])
            sec[0] = sec[0] + [(q[0], q[1], 0.0) for q in sec[0]]
            p += [M.hull_points(sec[j] + sec[j + 1]) for j in range(3)]
    if stalk:
        p.append(M.cylinder(stalk, 1.6, 1.2, 14))
        for j in range(4):
            zz, rr = stalk * (0.62 + 0.11 * j), 2.1 - 0.35 * j
            for q in range(5):
                a = 2 * math.pi * (q / 5 + 0.1 * j)
                e = (rr * math.cos(a), rr * math.sin(a), zz + rr * 1.05)
                p.append(_tube([(0, 0, zz), e], 0.6, 10) + M.sphere(0.95, 12).translate([e[0], e[1], e[2] + 0.2]))
    return union(p).rotate([0, 0, turn]).translate([x, y, 0])


def prickly_pear(x, y, s=1.0, turn=0.0):
    """Flat pads growing out of one another."""
    def pad(cx, cz, rx, rz, a):
        q = CS.circle(1.0, 28).scale((rx, rz)).rotate(a).translate((cx, cz))
        m = ext(q, -0.85, 0.85) + ext(q.offset(-0.6, RND, 2.0, 16), -1.1, 1.1)
        return m.transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]]))
    p = [pad(0, 2.3, 2.1, 2.9, 0), pad(-2.1, 6.0, 1.7, 2.4, 28), pad(1.9, 6.4, 1.8, 2.5, -24), pad(-3.3, 9.4, 1.3, 1.9, 22), pad(-1.0, 9.0, 1.2, 1.8, -14), pad(3.0, 9.9, 1.4, 1.9, -12)]
    q = union(p) + (union(p[:3]).rotate([0, 0, 75]).scale([0.8, 0.8, 0.72]))
    return (q.scale([s, s, s]) ^ box([-20, -20, 0], [20, 20, 40])).rotate([0, 0, turn]).translate([x, y, 0])


def barrel(x, y, r=2.4, h=3.6):
    a = np.linspace(0, 2 * math.pi, 84, endpoint=False)
    out = []
    zs = np.linspace(0, h, 9)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        r0, r1 = (r * math.sqrt(max(1 - ((z - h * 0.42) / (h * 0.60)) ** 2, 0.05)) for z in (z0, z1))
        cs = poly(np.c_[(1 + 0.09 * np.cos(14 * a)) * np.cos(a), (1 + 0.09 * np.cos(14 * a)) * np.sin(a)])
        out.append(M.extrude(cs.scale((r0, r0)), z1 - z0 + 0.01, 0, 0, (r1 / r0, r1 / r0)).translate([0, 0, z0]))
    return union(out).translate([x, y, 0])


def rocks(pts, z, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for x, y, r in pts:
        q = rng.normal(size=(18, 3))
        q = q / np.linalg.norm(q, axis=1, keepdims=True) * np.array([r, r * 0.75, r * 0.62])
        out.append(M.hull_points(q + [x, y, z + 0.05 * r]))
    return union(out)
