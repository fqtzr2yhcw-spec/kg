"""The Aurelia Theatre's own pieces (building 120, the city pilot of the city and factory batch):
a Streamline Moderne corner movie house of 1939. Nothing here is shared with another building.

The language is speed and light: sunk speed lines, ribs like neon tubing, chevrons, portholes,
rounded corners, waterfall fins. Two kinds of helper:
  plan pieces   built from a plan outline (rings, tubes, flutes, tiles), for the upright parts;
  flat pieces   drawn in (u, v) and raised in w, printed face up: shop fronts, doors, signs,
                brick panels, posters.
"""
import math

import numpy as np
from manifold3d import JoinType, Manifold as M

from . import openings as O
from .colonial4 import _glazed
from .core import RIB, box, circle, cs_union, frame, poly, rect, slab, union
from .ornament import ext, stroke

MIT, RND = JoinType.Miter, JoinType.Round
PL, CLR, GL = O.PLUG, O.CLR, O.GLASS


# ================================================================== plan pieces
def off(cs, d):
    return cs.offset(d, MIT, 4.0)


def ring(cs, t=3.0):
    return cs - off(cs, -t)


def rrect(u0, v0, u1, v1, r):
    return rect(u0 + r, v0 + r, u1 - r, v1 - r).offset(r, RND, 2.0, 32)


def fan(c, a0, a1, r=200.0, n=48):
    """A sector of the plan about ``c`` between two azimuths (degrees)."""
    return poly([c] + [(c[0] + r * math.cos(math.radians(a)), c[1] + r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)])


def polar(c, r, az):
    return (c[0] + r * math.cos(math.radians(az)), c[1] + r * math.sin(math.radians(az)))


def az_frame(c, r, az, z=0.0):
    """The local frame (u along, v up, w out) of a tangent plane to a drum."""
    a = math.radians(az)
    n = (math.cos(a), math.sin(a))
    return frame([c[0] + r * n[0], c[1] + r * n[1], z], [-n[1], n[0], 0], [0, 0, 1], [n[0], n[1], 0])


def _runs(cs, turn=25.0):
    """The outline's smooth runs, split at real corners: [points]."""
    out = []
    for q in cs.to_polygons():
        q = np.asarray(q, float)
        d = np.roll(q, -1, 0) - q
        a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        t = (a - np.roll(a, 1) + 180.0) % 360.0 - 180.0
        k = [i for i in range(len(q)) if abs(t[i]) > turn]
        if not k:
            out.append(np.vstack([q, q[:1]]))
            continue
        for i, j in zip(k, k[1:] + [k[0] + len(q)]):
            out.append(np.array([q[m % len(q)] for m in range(i, j + 1)]))
    return out


def stations(cs, pitch, margin=0.0):
    """[(point, outward normal)] evenly spaced along each smooth run of an outline."""
    out = []
    for P in _runs(cs):
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        L = s[-1] - 2 * margin
        n = int(round(L / pitch))
        for k in range(n):
            x = margin + L * (k + 0.5) / n
            i = min(int(np.searchsorted(s, x, "right")) - 1, len(P) - 2)
            d = (P[i + 1] - P[i]) / max(s[i + 1] - s[i], 1e-9)
            out.append((P[i] + d * (x - s[i]), np.array([d[1], -d[0]])))
    return out


def upright(cs, pitch, z0, z1, w, d0, d1, margin=0.0, rnd=False, clip=None):
    """Upright ribs (or, to cut with, grooves) round an outline, ``w`` wide from d0 to d1 off it."""
    prof = rect(-w / 2, d0, w / 2, d1)
    if rnd:
        prof = rect(-w / 2, d0, w / 2, d1 - w / 2) + circle((0.0, d1 - w / 2), w / 2, 12)
    out = []
    for p, n in stations(cs, pitch, margin):
        if clip is not None and not clip(p):
            continue
        out.append(prof.transform(np.array([[n[1] * 1.0, n[0], p[0]], [-n[0], n[1], p[1]]])))
    return M.batch_boolean([slab(c, z0, z1) for c in out], _ADD) if out else M()


from manifold3d import OpType                                              # noqa: E402
_ADD = OpType.Add


def layered(cs, z, offs, inner=None, h=0.2):
    """A band whose outline is ``cs`` offset by one amount a layer; ``inner`` is kept solid inside."""
    out = []
    for k, e in enumerate(offs):
        a = off(cs, e)
        out.append(slab(a - inner if inner is not None else a, z + h * k, z + h * (k + 1) + (0.001 if k < len(offs) - 1 else 0.0)))
    return union(out)


def tube(n, p):
    """The offsets of a rib like a neon tube: ``n`` layers high, ``p`` proud."""
    return [round(p * math.sin(math.pi * (k + 0.5) / n) ** 0.8, 2) for k in range(n)]


def speed(cs, zs, h=0.8, d=0.4):
    """Speed lines: grooves run round an outline (to cut with)."""
    r = off(cs, 3.0) - off(cs, -d)
    return union([slab(r, z, z + h) for z in zs])


def tiles(cs, z0, z1, pitch=2.4, d=0.4, row=2.0):
    """A dado of square tiles laid on a wall's foot: the slab they make and the joints to cut."""
    skin = slab(off(cs, d) - off(cs, -0.05), z0, z1 - 0.2) + slab(off(cs, d - 0.2) - off(cs, -0.05), z1 - 0.21, z1)
    joints = [slab(off(cs, d + 1) - cs, z - 0.4, z) for z in np.arange(z0 + row, z1 - 0.5, row)]
    joints.append(upright(cs, pitch, z0 - 1, z1 + 1, 0.5, 0.0, d + 1, margin=0.6))
    return skin, union(joints)


def ledge(cell, z, reach=1.4):
    """A shelf round the inside of a cell, 45 degrees underneath, its top at z."""
    n = int(round(reach / 0.2))
    return union([slab(off(cell, 0.05) - off(cell, -0.2 * (k + 1)), z - 0.2 * (n - k), z - 0.2 * (n - k - 1) + 0.001 * (k < n - 1)) for k in range(n)])


# ================================================================== the lettering
def _bent(pts, r):
    """A line with its corners bent to radius ``r`` (one radius, or one a corner)."""
    out = [np.asarray(pts[0], float)]
    for i in range(1, len(pts) - 1):
        a, b, c = (np.asarray(q, float) for q in pts[i - 1:i + 2])
        ri = r[i - 1] if isinstance(r, (list, tuple)) else r
        u, v = (a - b) / np.hypot(*(a - b)), (c - b) / np.hypot(*(c - b))
        h = math.acos(max(-1.0, min(1.0, float(u @ v)))) / 2
        t = min(ri / math.tan(h), 0.499 * np.hypot(*(a - b)) * (1 if 1 < i else 2), 0.499 * np.hypot(*(c - b)) * (1 if i < len(pts) - 2 else 2))
        q = t * math.tan(h)
        if q < 0.05:
            out.append(b)
            continue
        m = b + (u + v) / np.hypot(*(u + v)) * q / math.sin(h)
        p0, p1 = b + u * t, b + v * t
        a0, a1 = math.atan2(*(p0 - m)[::-1]), math.atan2(*(p1 - m)[::-1])
        d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        out += [m + q * np.array([math.cos(a0 + d * k / 10), math.sin(a0 + d * k / 10)]) for k in range(11)]
    out.append(np.asarray(pts[-1], float))
    return [tuple(q) for q in out]


def _glyph(ch, w, h, s):
    """One capital of the theatre's own alphabet, bent out of one width of tube: low waists, square
    shoulders with rounded corners. The strokes' middle lines run in a w by h box."""
    r = min(w, h) * 0.36
    L = lambda *p, r_=r: stroke(_bent([(x * w, y * h) for x, y in p], r_), s)
    q = [0.05, r, r, 0.05]
    ring = lambda left: L((0.02, 0), (1, 0), (1, 1), (0, 1), (0, -0.0), r_=[r, r, r if left else 0.0]) if not left else \
        L((0.5, 0), (1, 0), (1, 1), (0, 1), (0, 0), (0.52, 0), r_=[r, r, r, r])
    return {
        "A": lambda: L((0, 0), (0, 1), (1, 1), (1, 0)) + L((0, 0.34), (1, 0.34)),
        "B": lambda: ring(False) + L((0, 0.5), (1, 0.5)) + rect(-s / 2, -s / 2, s / 2, h + s / 2),
        "C": lambda: L((1, 1), (0, 1), (0, 0), (1, 0)),
        "D": lambda: ring(False) + rect(-s / 2, -s / 2, s / 2, h + s / 2),
        "E": lambda: L((1, 1), (0, 1), (0, 0), (1, 0)) + L((0, 0.5), (0.9, 0.5)),
        "F": lambda: L((1, 1), (0, 1), (0, 0)) + L((0, 0.5), (0.9, 0.5)),
        "H": lambda: rect(-s / 2, -s / 2, s / 2, h + s / 2) + rect(w - s / 2, -s / 2, w + s / 2, h + s / 2) + L((0, 0.42), (1, 0.42)),
        "I": lambda: rect(-s / 2, -s / 2, s / 2, h + s / 2),
        "K": lambda: rect(-s / 2, -s / 2, s / 2, h + s / 2) + ((stroke([(1.15 * w, 1.15 * h), (0.0, 0.46 * h)], s) + stroke([(0.3 * w, 0.62 * h), (1.15 * w, -0.17 * h)], s)) ^ rect(-s / 2, -s / 2, w + s / 2 + 0.2, h + s / 2)),
        "L": lambda: L((0, 1), (0, 0), (1, 0)),
        "M": lambda: L((0, 0), (0, 1), (1, 1), (1, 0)) + rect(w / 2 - s / 2, 0.22 * h, w / 2 + s / 2, h),
        "N": lambda: L((0, 0), (0, 1), (1, 1), (1, 0), r_=[0.0, r]) + rect(-s / 2, -s / 2, s / 2, h + s / 2),
        "O": lambda: ring(True),
        "R": lambda: L((0, 1), (1, 1), (1, 0.44), (0, 0.44)) + rect(-s / 2, -s / 2, s / 2, h + s / 2) + (stroke([(0.38 * w, 0.44 * h), (1.1 * w, -0.2 * h)], s) ^ rect(0, -s / 2, w + s, h)),
        "S": lambda: L((1, 1), (0, 1), (0, 0.5), (1, 0.5), (1, 0), (0, 0)),
        "T": lambda: L((0, 1), (1, 1)) + rect(w / 2 - s / 2, -s / 2, w / 2 + s / 2, h),
        "U": lambda: L((0, 1), (0, 0), (1, 0), (1, 1)),
        "W": lambda: L((0, 1), (0, 0), (1, 0), (1, 1)) + rect(w / 2 - s / 2, 0, w / 2 + s / 2, 0.78 * h),
        "Y": lambda: L((0, 1), (0, 0.46), (1, 0.46), (1, 1)) + rect(w / 2 - s / 2, -s / 2, w / 2 + s / 2, 0.46 * h),
    }[ch]()


def text_cs(text, cap, s=None, k=0.7, track=0.7):
    """A word in the theatre's alphabet: capitals ``cap`` high, strokes ``s`` wide, letters ``k``
    of their height wide and ``track`` apart; centred on u = 0, standing on v = 0."""
    s = s or max(0.86, 0.19 * cap)
    out, x = [], 0.0
    for ch in text:
        w = {"I": s, "M": 0.98 * cap, "W": 0.98 * cap, "L": (k - 0.08) * cap, "E": (k - 0.04) * cap, "F": (k - 0.06) * cap}.get(ch, k * cap)
        w = max(w, 3 * s + 1.1) if ch in "MW" else w
        if ch == "I":
            out.append(rect(x, 0, x + s, cap))
        else:
            out.append(_glyph(ch, w - s, cap - s, s).translate((x + s / 2, s / 2)))
        x += w + track
    return cs_union(out).translate((-(x - track) / 2, 0.0))


# ================================================================== flat pieces: helpers
def band(cs, a, b):
    """The ring between two offsets of an outline."""
    return off(cs, b) - off(cs, a)


def bars(cs, vs=(), us=(), w=0.7):
    b = cs.bounds()
    return cs_union([rect(b[0] - 1, v - w / 2, b[2] + 1, v + w / 2) for v in vs] + [rect(u - w / 2, b[1] - 1, u + w / 2, b[3] + 1) for u in us])


def arc(c, r, a0, a1, w, n=24):
    return stroke([(c[0] + r * math.cos(math.radians(a)), c[1] + r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)], w)


def rays(c, r0, r1, a0, a1, n, w):
    """``n`` rays about ``c`` between two radii."""
    out = []
    for a in np.linspace(math.radians(a0), math.radians(a1), n):
        out.append(stroke([(c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a)), (c[0] + r1 * math.cos(a), c[1] + r1 * math.sin(a))], w))
    return cs_union(out)


def chevs(u0, u1, v0, v1, pitch, w, sg=1):
    """A row of chevrons pointing along +u (or -u)."""
    h = (v1 - v0) / 2
    out = [stroke([(u, v0 - 0.5), (u + sg * (h + 0.5), v0 + h), (u, v1 + 0.5)], w) for u in np.arange(u0 - 2 * h, u1 + 2 * h, pitch)]
    return cs_union(out) ^ rect(u0, v0, u1, v1)


def zig(u0, u1, v0, v1, n, w):
    """A zigzag line across a field."""
    us = np.linspace(u0, u1, 2 * n + 1)
    return stroke([(u, v0 if k % 2 == 0 else v1) for k, u in enumerate(us)], w)


# ================================================================== windows
def _insert(op, glass, over, front, change=False, body=-0.6, land=None, top=None, bottom=0.0):
    """One insert: a plug of outline ``op`` with the panes ``glass`` cut through it down to two layers
    of black, ``over`` = [(cs, w1)] raised off the glass or the body behind the wall's face, ``front`` =
    [(cs, w1)] or [(cs, w0, w1)] on the wall's face."""
    plug = off(op, -CLR)
    g = glass ^ off(plug, -0.6)
    parts = [ext(plug - g, -PL, body), ext(g, -PL, -PL + GL), ext(plug - off(plug, -0.6), -PL, 0.0)]
    parts += [ext(cs ^ plug, -PL + GL - 0.01, w1) for cs, w1 in over]
    sur = [ext(op - off(op, -RIB), 0.0, O.CAS)]
    sur += [ext(f[0], 0.0 if len(f) == 2 else f[1], f[-1]) for f in front]
    b = op.bounds()
    return O._one_piece(parts, sur, op, plug, PL, b[3] if top is None else top, bottom, land_extra=land)


def window_ribbon(w=5.6, h=11.6):
    """The lounge over the marquee: tall lights with rounded corners, two bars a third of the way
    from head and sill, in a frame like bent tubing with a fluted mullion each side."""
    op = rrect(-w / 2, 0, w / 2, h, 1.5)
    g = off(op, -0.75)
    fr = rrect(-w / 2 - 1.5, -1.5, w / 2 + 1.5, h + 1.5, 2.6)
    return _insert(op, g, [(bars(g, (h * 0.3, h * 0.7)), -0.8)],
                   [(fr - op, 0.6), (fr - fr.offset(-0.7, RND), 1.2), (band(op, 0.0, 0.5), 1.0)], top=h + 1.5, bottom=-1.5)


def window_block(w=10.6, h=29.6, pitch=3.0):
    """A tall panel of glass block with a rounded head: every block's face sunk in a grid of
    joints, in a stepped frame whose foot runs out in three speed lines."""
    op = rect(-w / 2, 0, w / 2, h / 2) + rrect(-w / 2, 0, w / 2, h, 4.4)
    g = off(op, -0.8)
    b = g.bounds()
    nu, nv = max(2, int(round((b[2] - b[0]) / pitch))), int(round((b[3] - b[1]) / pitch))
    grid = bars(g, np.linspace(b[1], b[3], nv + 1)[1:-1], np.linspace(b[0], b[2], nu + 1)[1:-1], 0.7)
    out = op.offset(2.2, RND, 2.0, 32) ^ rect(-99, -0.01, 99, 99)
    ft = [(rect(-w / 2 - 2.2 - 0.8 * k, -1.2 - 1.6 * k, w / 2 + 2.2 + 0.8 * k, 0.01 - 1.6 * k), 1.4 - 0.4 * k) for k in range(3)] + [(rect(-w / 2 - 2.2, -4.4, w / 2 + 2.2, 0.0), 0.4)]
    return _insert(op, g, [(grid, -1.0)], [(out - op, 0.6), (out - out.offset(-0.8, RND, 2.0, 32) ^ rect(-99, 0, 99, 99), 1.4), (band(op, 0.0, 0.5) ^ rect(-99, 0, 99, 99), 1.0)] + ft,
                   top=h + 2.2, bottom=-4.4)


def window_port(r=4.2):
    """A porthole: a round light with a crossbar like a ship's, in two rings with eight studs."""
    op = circle((0, 0), r, 48)
    g = circle((0, 0), r - 0.8, 48)
    st = cs_union([circle(((r + 1.0) * math.cos(a), (r + 1.0) * math.sin(a)), 0.55, 12) for a in np.arange(8) * math.pi / 4 + math.pi / 8])
    return _insert(op, g, [(rect(-r, -0.4, r, 0.4) + rect(-0.4, 0, 0.4, r), -0.8)],
                   [(circle((0, 0), r + 1.9, 56) - op, 0.6), (circle((0, 0), r + 2.1, 56) - circle((0, 0), r + 1.5, 56), 1.2), (circle((0, 0), r + 0.6, 48) - op, 1.2), (st, 1.2)],
                   top=r + 2.1, bottom=-r - 2.1)


def grille(r=7.2, k=0):
    """The auditorium's round air grilles, a sunburst in each: four kinds, by where the sun stands
    behind its level louvres."""
    op = circle((0, 0), r, 64)
    g = circle((0, 0), r - 0.9, 64)
    c = [(0.0, -r + 0.9), (0.0, 0.0), (-r + 1.2, -r + 1.2), (0.0, r - 0.9)][k]
    lo = [rect(-r, -r, r, -1.0), rect(0, 0, 0, 0), rect(0, 0, 0, 0), rect(-r, 1.0, r, r)][k]
    sun = [rays(c, 2.6, 2 * r, 18, 162, 9, 0.8), rays(c, 2.6, r, 0, 330, 12, 0.8), rays(c, 3.0, 2.2 * r, 0, 90, 8, 0.8), rays(c, 2.6, 2 * r, 198, 342, 9, 0.8)][k]
    disc = circle(c, [2.7, 2.7, 3.2, 2.7][k], 32)
    lv = cs_union([rect(-r, v, r, v + 0.8) for v in np.arange(-r + 0.6, r, 1.7)]) ^ lo
    art = (sun - lo) + disc + lv
    if not lo.is_empty() and lo.area() > 1:
        b = lo.bounds()
        art = art + rect(-r, b[3] - 0.4 if k == 0 else b[1] - 0.4, r, b[3] + 0.4 if k == 0 else b[1] + 0.4)
    return _insert(op, g, [(art, -0.6)],
                   [(circle((0, 0), r + 1.6, 64) - op, 0.6), (circle((0, 0), r + 2.4, 64) - circle((0, 0), r + 1.4, 64), 1.4), (circle((0, 0), r + 0.5, 64) - op, 1.0)],
                   top=r + 2.4, bottom=-r - 2.4)


# ================================================================== doors
def door_lobby(w=11.4, h=24.6):
    """The lobby's doors: a pair of red leaves, a porthole in each, one chromium push bar that
    curves right across them in a circle, ribbed kick plates; a stepped sun in the head; the
    frame two bent tubes."""
    r = w / 2
    op = rect(-r, 0, r, h - 2.2) + rrect(-r, h - 8, r, h, 2.2)
    vt = h - 4.6
    rp = 1.6
    ph = [(-r / 2 + 0.2, vt - 3.7), (r / 2 - 0.2, vt - 3.7)]
    g = cs_union([circle(p, rp, 28) for p in ph])
    head = (off(op, -0.75) ^ rect(-r, vt + 0.7, r, h)) - circle((0, vt + 0.3), 1.6, 24)
    ry = rays((0, vt + 0.3), 1.5, 8, 22, 158, 5, 0.7)
    leaves = cs_union([rect(sg * 0.25, 0.4, sg * (r - 0.7), vt) if sg > 0 else rect(sg * (r - 0.7), 0.4, sg * 0.25, vt) for sg in (-1, 1)])
    ribs = cs_union([rect(-r + 0.9, v, r - 0.9, v + 0.6) for v in (1.0, 2.2, 3.4)]) ^ leaves
    pan = rrect(-r + 1.2, 5.4, -0.9, vt - 6.2, 0.6) + rrect(0.9, 5.4, r - 1.2, vt - 6.2, 0.6)
    vb = (5.4 + vt - 6.2) / 2
    push = (circle((0, vb), 3.0, 40) - circle((0, vb), 2.1, 40))
    rims = cs_union([circle(p, rp + 0.75, 32) - circle(p, rp, 28) for p in ph])
    fr = op.offset(1.5, RND, 2.0, 32) ^ rect(-99, 0, 99, 99)
    return _insert(op, g + head, [(leaves - pan - g, -0.4), (pan, -0.7), (ribs, 0.0), (rims + push, 0.0), (ry, -0.6), (rect(-r, vt - 0.1, r, vt + 0.7), 0.0)],
                   [(fr - op, 0.6), (fr - fr.offset(-0.7, RND, 2.0, 32) ^ rect(-99, 0, 99, 99), 1.4), (band(op, 0.0, 0.5) ^ rect(-99, 0, 99, 99), 1.0), (push + rims + ribs, 0.4)],
                   body=-0.7, top=h + 1.5)


def door_exit(w=13.0, h=25.0):
    """An exit: two flush leaves in bands that step in toward the middle, a half-round light in
    each making one circle across the pair, crash bars; a flat stepped frame."""
    r = w / 2
    op = rect(-r, 0, r, h)
    vg = h * 0.72
    half = circle((0, vg), 3.4, 40) - rect(-0.75, 0, 0.75, h)
    leaves = [(rect(sg * 0.25, 0.4, sg * (r - 0.6), h - 0.6) if sg > 0 else rect(sg * (r - 0.6), 0.4, sg * 0.25, h - 0.6)) for sg in (-1, 1)]
    lv = cs_union(leaves)
    steps = cs_union([rect(-r + 1.2 + 1.1 * k, 1.4 + 2.2 * k, r - 1.2 - 1.1 * k, 2.6 + 2.2 * k) for k in range(4)]) ^ lv
    bar = cs_union([rect(min(sg * 1.0, sg * (r - 1.3)), h * 0.43, max(sg * 1.0, sg * (r - 1.3)), h * 0.43 + 0.9) for sg in (-1, 1)])
    return _insert(op, half, [(lv - half, -0.5), (steps, -0.1), (bar, 0.0), (circle((0, vg), 4.3, 40) - circle((0, vg), 3.4, 40) - rect(-0.25, 0, 0.25, h), 0.0)],
                   [((rect(-r - 1.5, 0, r + 1.5, h + 1.5) - op), 0.6), ((rect(-r - 2.1, 0, r + 2.1, h + 2.1) - rect(-r - 1.3, -1, r + 1.3, h + 1.3)), 1.0), (rect(-r - 2.7, h + 2.0, r + 2.7, h + 3.0), 1.4)],
                   top=h + 3.0)


def door_stage(w=8.6, h=23.0):
    """The stage door: one ribbed leaf with a diamond light, a star over it."""
    r = w / 2
    op = rect(-r, 0, r, h)
    c = (0.0, h * 0.7)
    dia = poly([(c[0] - 2.0, c[1]), (c[0], c[1] - 3.0), (c[0] + 2.0, c[1]), (c[0], c[1] + 3.0)])
    leaf = rect(-r + 0.6, 0.4, r - 0.6, h - 0.6)
    ribs = cs_union([rect(u - 0.4, 1.4, u + 0.4, h * 0.42) for u in np.linspace(-r + 1.8, r - 1.8, 4)])
    star = poly([((2.5 if k % 2 == 0 else 1.05) * math.sin(k * math.pi / 5), h + 4.0 + (2.5 if k % 2 == 0 else 1.05) * math.cos(k * math.pi / 5)) for k in range(10)])
    return _insert(op, dia, [(leaf - dia, -0.5), (ribs, -0.1), (off(dia, 0.8) - dia, -0.1), (circle((r - 1.5, h * 0.48), 0.65, 14), 0.0)],
                   [(rect(-r - 1.3, 0, r + 1.3, h + 1.2) - op, 0.6), (rect(-r - 1.9, 0, -r - 1.1, h + 1.2) + rect(r + 1.1, 0, r + 1.9, h + 1.2) + rect(-r - 1.9, h + 0.9, r + 1.9, h + 1.8), 1.2),
                    (circle((0, h + 4.0), 3.3, 32) ^ rect(-9, h + 1.0, 9, h + 99), 0.6), (star, 1.2)], top=h + 7.3)


def door_balcony(w=8.0, h=21.0):
    """The door to the exit stair: a plain leaf under a square light barred three ways."""
    r = w / 2
    op = rect(-r, 0, r, h)
    g = rect(-r + 1.7, h * 0.56, r - 1.7, h - 2.2)
    leaf = rect(-r + 0.6, 0.4, r - 0.6, h - 0.6)
    return _insert(op, g, [(leaf - g, -0.5), (bars(g, np.linspace(h * 0.56, h - 2.2, 5)[1:-1], (), 0.7), -0.8), (rrect(-r + 1.5, 1.4, r - 1.5, h * 0.36, 0.8), -0.1), (rect(-r + 1.2, h * 0.44, r - 1.2, h * 0.44 + 0.9), 0.0)],
                   [(rect(-r - 1.2, 0, r + 1.2, h + 1.2) - op, 0.6), (rect(-r - 1.8, h + 1.0, r + 1.8, h + 2.0), 1.2)], top=h + 2.0)


# ================================================================== the shops
HW, HV, HT, HF = 12.2, 27.4, 34.4, 5.2         # half width, springing, head and half the flat of the head


def shop_op():
    """A shop front's opening: its head comes in at 45 degrees each side, so the wall over it
    prints with no lintel to bridge; the front's spandrels cover the slopes."""
    return poly([(-HW, 0), (HW, 0), (HW, HV), (HF, HT), (-HF, HT), (-HW, HV)])


def _goods(kind, u, v):
    """What stands in a shop's window: silhouettes, every stroke 0.8 mm or more."""
    T = lambda cs: cs.translate((u, v))
    e = lambda x, y, rx, ry: poly([(x + rx * math.cos(a), y + ry * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)[:-1]])
    if kind == "cake":
        return T(cs_union([rect(-2.6, 0.0, 2.6, 1.6), rect(-1.8, 1.5, 1.8, 3.0), rect(-1.0, 2.9, 1.0, 4.2), circle((0, 4.6), 0.6, 12)]))
    if kind == "loaf":
        return T(cs_union([rect(-1.9, 0, 1.9, 1.5), circle((-1.1, 1.5), 0.95, 16), circle((0.4, 1.7), 0.95, 16), circle((1.3, 1.4), 0.75, 16)]))
    if kind == "shoe":
        return T(poly([(-2.6, 0), (-1.7, 0), (-1.5, 0.7), (-0.4, 0.2), (2.6, 0), (2.7, 0.8), (1.4, 1.4), (0.2, 2.2), (-0.8, 2.4), (-1.6, 3.2), (-2.6, 3.0)]))
    if kind == "camera":
        return T(cs_union([rrect(-2.3, 0, 2.3, 2.9, 0.5), rect(-0.9, 2.8, 0.9, 3.7), rect(1.2, 2.8, 2.0, 3.3)]))
    if kind == "sundae":
        return T(cs_union([rect(-1.3, 0, 1.3, 0.8), rect(-0.45, 0.7, 0.45, 2.0), poly([(-0.8, 1.9), (0.8, 1.9), (1.7, 4.0), (-1.7, 4.0)]), circle((-0.8, 4.4), 0.95, 16), circle((0.8, 4.4), 0.95, 16), circle((0, 5.3), 0.9, 16)]))
    if kind == "books":
        return T(cs_union([rect(x, 0, x + 0.85, h) for x, h in ((-3.2, 3.4), (-1.85, 2.8), (-0.5, 3.6))] + [poly([(0.9, 0), (1.8, 0), (2.8, 3.0), (1.9, 3.3)])]))
    if kind == "flowers":
        return T(cs_union([poly([(-1.1, 0), (1.1, 0), (1.5, 1.9), (-1.5, 1.9)]), rect(-0.4, 1.8, 0.4, 4.0), circle((0, 4.7), 1.15, 14), circle((-1.6, 3.4), 0.95, 14), circle((1.6, 3.4), 0.95, 14),
                           stroke([(0, 1.9), (-1.6, 3.4)], 0.8), stroke([(0, 1.9), (1.6, 3.4)], 0.8)]))
    if kind == "hat":
        return T(cs_union([rect(-0.45, 0, 0.45, 2.2), rect(-1.2, 0, 1.2, 0.8), e(0, 2.6, 2.4, 0.75), poly([(-1.4, 2.6), (1.4, 2.6), (1.1, 4.6), (0.1, 4.3), (-1.1, 4.7)])]))
    if kind == "radio":
        return T((rect(-2.0, 0, 2.0, 2.4) + circle((0, 2.4), 2.0, 32)) - cs_union([rect(-1.2, 2.0 + 1.0 * k - 0.05, 1.2, 2.45 + 1.0 * k) for k in range(2)]))
    raise KeyError(kind)


def _bulk(kind, r):
    """The tiled bulkhead under a shop's glass, no two alike: the raised faces."""
    u0, v0, u1, v1 = r.bounds()
    if kind == "checker":
        n = max(2, int(round((u1 - u0) / 1.7)))
        p = (u1 - u0) / n
        m = max(2, int(round((v1 - v0) / 1.7)))
        q = (v1 - v0) / m
        return cs_union([rect(u0 + p * i, v0 + q * j, u0 + p * (i + 1), v0 + q * (j + 1)).offset(-0.08, MIT) for i in range(n) for j in range(m) if (i + j) % 2 == 0])
    if kind == "level":
        return cs_union([rect(u0, v, u1, v + 0.9) for v in np.arange(v0 + 0.3, v1 - 0.8, 1.5)])
    if kind == "flute":
        n = max(2, int(round((u1 - u0) / 1.5)))
        p = (u1 - u0) / n
        return cs_union([rect(u0 + p * (i + 0.5) - 0.45, v0 + 0.3, u0 + p * (i + 0.5) + 0.45, v1 - 0.3) for i in range(n)])
    if kind == "bubble":
        n = max(1, int(round((u1 - u0) / 2.6)))
        p = (u1 - u0) / n
        return cs_union([circle((u0 + p * (i + 0.5), v0 + 1.6), 1.0, 20) for i in range(n)] + [circle((u0 + p * (i + 0.5) + (p / 2 if i < n - 1 else 0), v0 + 4.0), 0.75, 16) for i in range(n)] +
                        [circle((u0 + p * (i + 0.5), v0 + 5.8), 0.5, 12) for i in range(n)]) ^ off(r, -0.2)
    if kind == "steps":
        c = (u0 + u1) / 2
        w = (u1 - u0) / 2 - 0.3
        return cs_union([rect(c - w + 1.7 * k, v0 + 0.3 + 1.6 * k, c + w - 1.7 * k, v0 + 1.4 + 1.6 * k) for k in range(5) if w - 1.7 * k > 0.6 and v0 + 1.4 + 1.6 * k < v1])
    if kind == "diamond":
        out = []
        for a in (1, -1):
            for x in np.arange(u0 - 12, u1 + 12, 2.8):
                out.append(stroke([(x, v0 - 1), (x + a * (v1 - v0 + 2), v1 + 1)], 0.7))
        return cs_union(out) ^ off(r, -0.2)
    if kind == "chevron":
        return chevs(u0 + 0.2, u1 - 0.2, v0 + 0.3, v1 - 0.3, 2.0, 0.9)
    if kind == "nest":
        out = off(r, -0.3) - off(r, -1.2)
        k = off(r, -1.9)
        return out + (k - off(k, -0.9)) if not k.is_empty() else out
    raise KeyError(kind)


def _trans(kind, g):
    """The lights over a shop's door and windows: the bars that divide them, no two alike."""
    b = g.bounds()
    c = (0.0, b[1])
    if kind == "fan":
        return rays(c, 2.0, 20, 12, 168, 9, 0.7) + circle(c, 2.1, 28)
    if kind == "louvre":
        return bars(g, np.linspace(b[1], b[3], 5)[1:-1], (), 0.8)
    if kind == "block":
        return bars(g, np.linspace(b[1], b[3], 4)[1:-1], np.linspace(b[0], b[2], 10)[1:-1], 0.7)
    if kind == "zig":
        return zig(b[0], b[2], b[1] + 0.6, b[3] - 0.6, 5, 0.8)
    if kind == "vee":
        return chevs(b[0], 0.0, b[1], b[3], 2.8, 0.8, 1) + chevs(0.0, b[2], b[1], b[3], 2.8, 0.8, -1) + rect(-0.4, b[1], 0.4, b[3])
    if kind == "petal":
        return cs_union([arc((x, b[1]), 2.6, 0, 180, 0.7) for x in np.arange(-10.4, 11, 2.6)])
    if kind == "arcs":
        return cs_union([arc(c, r, 0, 180, 0.75, 40) for r in (3.0, 5.6, 8.2, 10.8)]) + rect(-0.35, b[1], 0.35, b[3])
    if kind == "wave":
        us = np.linspace(b[0], b[2], 60)
        return cs_union([stroke([(u, v + 0.8 * math.sin(u * 1.15 + 1.4 * k)) for u in us], 0.7) for k, v in enumerate((b[1] + 1.4, b[1] + 3.6, b[3] - 0.6))])
    raise KeyError(kind)


SHOPS = {   # sign: door's centre, bulkhead, transom, the glass [(outline)], bars, goods
    "BAKERY": dict(dc=0.0, bulk="checker", trans="fan", goods=[("cake", -8.2, 0), ("loaf", 8.2, 0)]),
    "SHOES": dict(dc=-7.2, bulk="level", trans="louvre", goods=[("shoe", 1.4, 0), ("shoe", 8.0, 0), ("shoe", 4.8, 5.4)]),
    "CAMERAS": dict(dc=7.2, bulk="flute", trans="block", goods=[("camera", -8.6, 0), ("camera", -0.9, 0)]),
    "SODA": dict(dc=0.0, bulk="bubble", trans="zig", goods=[("sundae", -8.2, 0), ("sundae", 8.2, 0)]),
    "BOOKS": dict(dc=-7.2, bulk="steps", trans="vee", goods=[("books", 1.8, 0), ("books", 7.9, 0), ("books", 4.8, 6.0)]),
    "FLOWERS": dict(dc=7.2, bulk="diamond", trans="petal", goods=[("flowers", -8.4, 0), ("flowers", -4.5, 0), ("flowers", -0.6, 0)]),
    "HATS": dict(dc=0.0, bulk="chevron", trans="arcs", goods=[("hat", -8.2, 0.4), ("hat", 8.2, 0.4)]),
    "RADIO": dict(dc=-7.2, bulk="nest", trans="wave", goods=[("radio", 1.6, 0), ("radio", 8.0, 0)]),
}
DW, DH = 4.2, 23.2                              # half a doorway's width, its height


def _display(name, a, b, v0, v1):
    """The outline of a shop's show window between u = a and b, and the bars across it."""
    c = (a + b) / 2
    no = rect(0, 0, 0, 0)
    if name == "BAKERY":                        # one corner of each window swept round
        g = rrect(a, v0, b, v1, 0.9) - rect(a, v1 - 5, b, v1)
        big = circle((b - 5.4 if a > 0 else a + 5.4, v1 - 5.4), 5.4, 48)
        return g + (rect(a, v1 - 5.4, b, v1) ^ (big + (rect(a, 0, b - 5.4, v1) if a > 0 else rect(a + 5.4, 0, b, v1)))) + rect(a, v0 + 2, b, v1 - 5.3), no
    if name == "SHOES":                         # a long bowl of glass
        return rrect(a, v0, b, v1, 5.4), bars(rect(a, v0, b, v1), (v0 + 5.2,), (), 0.8)
    if name == "CAMERAS":                       # a lens: a ring with five blades, and a strip below
        r = min((b - a) / 2, (v1 - v0 - 5.4) / 2)
        cc = (c, v1 - r)
        g = circle(cc, r, 64) + rrect(a, v0, b, v0 + 4.6, 0.8)
        bl = [stroke([(cc[0] + r * math.cos(t), cc[1] + r * math.sin(t)), (cc[0] + 2.4 * math.cos(t + 1.15), cc[1] + 2.4 * math.sin(t + 1.15))], 0.75) for t in np.arange(6) * math.pi / 3]
        return g, cs_union(bl) + (circle(cc, 2.9, 32) - circle(cc, 2.1, 32))
    if name == "SODA":                          # stadium lights, a bar like a straw
        return rrect(a, v0, b, v1, (b - a) / 2 - 0.05), bars(rect(a, v0, b, v1), (v1 - 5.0,), (), 0.75)
    if name == "BOOKS":                         # a stepped window
        s = (b - a) / 8
        return cs_union([rect(a, v0, b, v1 - 6), rect(a + s, v0, b - s, v1 - 3), rect(a + 2 * s, v0, b - 2 * s, v1)]), bars(rect(a, v0, b, v1), (v0 + 5.8,), (), 0.8)
    if name == "FLOWERS":                       # a great half round
        r = (b - a) / 2
        return rect(a, v0, b, v1 - r) + (circle((c, v1 - r), r, 64) ^ rect(a, v1 - r - 0.1, b, v1)), arc((c, v1 - r), r * 0.55, 0, 180, 0.75, 30) + rect(a, v1 - r - 0.4, b, v1 - r + 0.4) + rays((c, v1 - r), r * 0.55, r, 36, 144, 4, 0.75)
    if name == "HATS":                          # two rounds, one over the other
        r = (b - a) / 2
        return rrect(a, v0, b, v0 + 8.4, 1.6) + circle((c, v0 + 8.4 + r + 0.9), r, 48), (circle((c, v0 + 9.3 + r), r * 0.45, 28) - circle((c, v0 + 9.3 + r), r * 0.45 - 0.75, 28)) + rect(a, v0 + 9.3 + r - 0.35, c - r * 0.4, v0 + 9.3 + r + 0.35) + rect(c + r * 0.4, v0 + 9.3 + r - 0.35, b, v0 + 9.3 + r + 0.35)
    if name == "RADIO":                         # a pointed cathedral set, its grille at the top
        g = poly([(a, v0), (b, v0), (b, v1 - 7.6), (c + 1.6, v1), (c - 1.6, v1), (a, v1 - 7.6)])
        return g, bars(rect(a, v0 + 9.0, b, v1), (v0 + 7.6,), ()) + (cs_union([rect(u - 0.4, v0 + 7.6, u + 0.4, v1) for u in np.linspace(a, b, 8)[1:-1]]))
    raise KeyError(name)


def shop_front(name):
    """One shop's front: the tiled bulkhead, the show windows with the goods behind the glass, the
    transom under its own lights and the banded head, all one insert; the doorway goes right through, for the shop's recessed entry (``shop_entry``)."""
    s = SHOPS[name]
    op = shop_op()
    dc = s["dc"]
    door = rect(dc - DW, -1.0, dc + DW, DH)
    vb, vt0, vt1 = 6.6, HV - 0.9, HT - 0.95
    body = off(op, -CLR) - door
    tr = (off(op, -1.1) ^ rect(-99, vt0 + 0.8, 99, vt1))
    sides = [(-HW + 1.1, dc - DW - 1.3), (dc + DW + 1.3, HW - 1.1)]
    sides = [x for x in sides if x[1] - x[0] > 3.0]
    g, over, frames, bulks = [tr], [(_trans(s["trans"], tr), -0.6)], [], []
    for a, b in sides:
        d, br = _display(name, a, b, vb + 1.0, HV - 1.9)
        g.append(d)
        over.append((br ^ off(d, 0.1), -0.7))
        frames.append(band(d, 0.0, 0.7))
        bk = rect(a, 0.8, b, vb - 0.4)
        bulks.append(bk)
        over.append((_bulk(s["bulk"], bk), -0.2))
    gc = cs_union(g)
    sill = vb + 1.0
    gd = cs_union([_goods(k, u, sill + dv - 0.1) for k, u, dv in s["goods"]])
    over.append((gd ^ off(gc, 0.1), -0.9))
    plug = off(op, -CLR)
    keep = plug - door
    g_ = gc ^ off(plug, -0.6)
    parts = [ext(keep - g_, -PL, -0.6), ext(g_ - door, -PL, -PL + GL), ext((plug - off(plug, -0.6)) - door, -PL, 0.0), ext(band(door, 0.0, 0.9) ^ keep, -PL, 0.0)]
    parts += [ext(cs ^ keep, -PL + GL - 0.01, w1) for cs, w1 in over]
    face = rect(-HW - 1.0, 0.0, HW + 1.0, HT + 1.2)
    rim = face - off(op, -0.7) - door
    lines = cs_union([rect(-20, v, 20, v + 0.6) for v in np.arange(HV + 1.4, HT + 0.4, 1.5)])
    front = [ext(rim, 0.0, 0.6), ext(((face - off(face, -0.8)) ^ rect(-99, 0.0, 99, 99)) - door, 0.0, 1.2), ext((rim - off(op, 0.3)) ^ lines, 0.59, 1.0)]
    front.append(ext((rect(-HW, HV - 1.7, HW, HV - 0.3) ^ face) - door, -0.61, 1.0))                # the transom bar
    front.append(ext((rect(-HW, vb - 0.4, HW, vb + 0.8) - rect(dc - DW - 0.9, 0, dc + DW + 0.9, 99)) ^ face, -0.61, 1.0))         # the sill
    front.append(ext(band(door, 0.0, 0.9) ^ rect(-HW, 0.0, HW, 99), -0.01, 1.0))
    front.append(ext(cs_union(frames) - door, -0.61, 0.4))
    sp = O._one_piece(parts, front, op, plug, PL, HT + 1.2, 0.0)
    return sp


def _leaf(name, r, h):
    """A shop door's leaf between -r and r: its glass and the metal over it."""
    f = rect(-r, 0, r, h)
    m = -r + 0.9, r - 0.9
    if name == "BAKERY":
        g = rrect(m[0], 5.0, m[1], h - 0.9, 1.6)
        return g, bars(f, (10.0,), (), 0.8)
    if name == "SHOES":
        g = cs_union([circle((0, h - 4.0), 2.1, 32), rrect(m[0], 4.6, m[1], h - 7.4, 0.8)])
        return g, stroke([(m[0], 6.0), (m[1], 11.0)], 0.9)
    if name == "CAMERAS":
        g = rrect(m[0], 2.4, m[1], h - 0.9, 0.6)
        return g, bars(f, np.linspace(2.4, h - 0.9, 7)[1:-1], (), 0.8)
    if name == "SODA":
        g = rrect(m[0], 2.6, m[1], h - 1.0, 2.0)
        return g, circle((0, 9.8), 1.8, 28) - circle((0, 9.8), 0.95, 28)
    if name == "BOOKS":
        g = rect(m[0], 3.4, m[1], h - 4.4) + rect(m[0] + 1.0, 3.4, m[1] - 1.0, h - 1.0)
        return g, bars(f, (8.6, 13.4), (0.0,), 0.8)
    if name == "FLOWERS":
        g = rect(m[0], 8.0, m[1], h - 3.4) + (circle((0, h - 3.4), m[1], 32) ^ rect(-9, h - 3.5, 9, h))
        return g, rect(-0.4, 8.0, 0.4, h - 3.4) + rect(-9, h - 3.8, 9, h - 3.0)
    if name == "HATS":
        g = cs_union([circle((0, v), 1.9, 32) for v in (4.4, 10.0, 15.6)])
        return g, rect(0, 0, 0, 0)
    g = poly([(m[0], 4.0), (m[1], 4.0), (m[1], h - 4.0), (0.0, h - 0.9), (m[0], h - 4.0)])
    return g, cs_union([stroke([(m[0], v), (0, v + 2.2), (m[1], v)], 0.8) for v in (5.2, 9.2, 13.2)])


def shop_entry(name, depth=6.0):
    """A shop's recessed entry, a splayed box glued to the back of its front: the door at the
    inner end (the plate it prints on), side lights in the splays, a step, a flange to glue by.
    Same local frame as the front."""
    dc = SHOPS[name]["dc"]
    w0 = -PL - 0.02
    w1 = w0 - depth
    a, b = DW - 0.1, DW - 1.0                    # half widths inside, at the front and at the door
    t = 0.9
    va, vb = DH - 0.2, DH - 0.8

    def fr(e, x0, x1, lo):
        return M.hull_points([(sx * (x + e), v, w) for sx in (-1, 1) for x, w, top in ((x0, w0 + (0.01 if e == 0 else 0.0), va), (x1, w1, vb)) for v in (lo, top + e)])
    outer = fr(t, a, b, 0.05)
    inner = fr(0.0, a, b, 0.85)
    m = outer - inner
    fl = M.hull_points([(sx * (a + t - 0.1 + g), v, w) for sx in (-1, 1) for g, w in ((0.0, w0 - 1.7), (1.4, w0 - 0.5), (1.4, w0)) for v in (0.05, va + t - 0.1 + g)])
    m = m + (fl - fr(0.01, a, b, 0.85) - box([-99, -9, w1 - 9], [99, 99, w1]))
    slots = [box([-30, v, w1 + 0.9], [30, v + 4.9, w0 - 1.9]) for v in (3.6, 9.5, 15.4)]
    m = m - union(slots)
    r, h = b + 0.4, vb + 0.4                     # the door: two layers of glass, the leaf over it
    g, br = _leaf(name, b, vb - 0.85)
    g, br = g.translate((0, 0.85)), br.translate((0, 0.85))
    slab_ = rect(-b - t, 0.05, b + t, vb + t)
    zg = w1 - 1.6
    leaf = [ext(slab_ - g, zg, w1 + 0.01), ext(g, zg, zg + GL), ext((br ^ off(g, 0.1)), zg + GL - 0.01, w1 - 0.2)]
    leaf.append(ext(band(g, 0.0, 0.6) ^ rect(-b, 0.85, b, vb), w1 - 0.01, w1 + 0.4))
    m = m + union(leaf)
    glass = ext(g, zg, zg + GL)
    T = lambda x: x.translate([dc, 0, 0])
    room = box([-HW + 0.25, -9, -99], [HW - 0.25, 99, 99])       # the shop front goes in from the street with its entry on its back
    return T(m) ^ room, T(glass)


def shop_sign(name, w=25.0, h=6.0, k=0):
    """A shop's name board: the outline changes from shop to shop. (board, relief)"""
    w = 28.2 if len(name) > 6 else w
    r = w / 2
    bd = [rrect(-r, 0, r, h, h / 2 - 0.05), rect(-r + 1.6, 0, r - 1.6, h) + rect(-r, 1.2, r, h - 1.2), poly([(-r, h / 2), (-r + 2.4, 0), (r - 2.4, 0), (r, h / 2), (r - 2.4, h), (-r + 2.4, h)]),
          rrect(-r, 0, r, h, 1.4)][k % 4]
    cap = 3.7
    t = text_cs(name, cap, track=1.1 if len(name) < 6 else 0.75, k=0.76)
    return bd, band(bd, -0.7, 0.0) + t.translate((0.0, (h - cap) / 2))


# ================================================================== signs, posters, panels
BOARDS = {"L": ("DOUBLE", "FEATURE"), "C": ("AURELIA",), "R": ("MATINEE", "DAILY")}


def letter_board(k, w=28.4, h=10.4):
    """One of the marquee's changeable letter boards: white glass with its letter rails, the words
    of the day (no film's name) or, in the middle, the theatre's own. (board, relief)"""
    bd = rect(-w / 2, 0, w / 2, h)
    lines = BOARDS[k]
    out = [band(bd, -0.6, 0.0)]
    if len(lines) == 1:
        t = text_cs(lines[0], 5.0, k=0.62, track=0.75, s=0.95)
        out += [t.translate((0, 2.3)), rect(-w / 2, 1.1, w / 2, 1.6), rect(-w / 2, h - 1.6, w / 2, h - 1.1)]
    else:
        cap = 3.4
        for i, s in enumerate(lines):
            t = text_cs(s, cap, k=0.7, track=0.75)
            out.append(t.translate((0.0, h / 2 + 0.65 if i == 0 else 0.6 + 0.6)))
        out.append(rect(-w / 2, h / 2 - 0.25, w / 2, h / 2 + 0.25))
    return bd, cs_union(out)


def poster(k, w=10.0, h=15.0):
    """A poster in its case: six pictures, no words. (board, relief)"""
    r = w / 2
    bd = rrect(-r, 0, r, h, 1.0)
    f = rect(-r + 1.3, 1.3, r - 1.3, h - 1.3)
    a, b, c, d = f.bounds()
    if k == 0:                                  # a sun going down in the sea
        art = (rays((0, 5.4), 3.2, 14, 10, 170, 7, 0.8) ^ rect(a, 5.6, c, d)) + (circle((0, 5.4), 2.4, 32) ^ rect(a, 5.4, c, d)) + cs_union([rect(a, v, c, v + 0.8) for v in (1.5, 3.2, 4.8)])
    elif k == 1:                                # a city at night, a searchlight and a star
        art = cs_union([rect(x, b, x + w_, b + h_) for x, w_, h_ in ((a, 1.5, 4.0), (a + 1.9, 1.7, 6.4), (a + 4.0, 1.4, 3.4), (a + 5.8, 1.6, 5.2))]) + stroke([(a + 2.7, b + 6.0), (c - 0.6, d - 2.6)], 0.8) + circle((a + 1.4, d - 1.6), 1.0, 16)
    elif k == 2:                                # a top hat, a cane and gloves
        art = cs_union([rect(-2.0, 7.2, 2.0, 11.4), rrect(-3.3, 6.2, 3.3, 7.4, 0.5), stroke([(-2.9, 2.0), (2.4, 5.2)], 0.9), circle((2.6, 5.2), 0.8, 14)])
    elif k == 3:                                # a sail under a moon
        art = cs_union([poly([(-0.4, 4.6), (-0.4, 12.0), (-3.2, 4.6)]), poly([(0.5, 4.6), (0.5, 10.4), (2.9, 4.6)]), poly([(-3.4, 3.8), (3.4, 3.8), (2.4, 2.2), (-2.6, 2.2)]), circle((2.3, 12.0), 1.1, 18)])
    elif k == 5:                                # a palm, a moon and the tide
        art = stroke([(-0.6 + 0.16 * (y - 3.4) - 0.012 * (y - 3.4) ** 2 * 4, y) for y in np.linspace(3.4, 9.4, 9)], 0.9)
        tip = (-0.6 + 0.16 * 6 - 0.048 * 36, 9.4)
        art = art + cs_union([stroke(_bent([tip, (tip[0] + dx * 0.55, tip[1] + 1.1 + dy * 0.2), (tip[0] + dx, tip[1] + dy)], 1.5), 0.85) for dx, dy in ((-2.6, -0.6), (-1.5, 1.9), (0.9, 2.3), (2.4, 0.9), (2.1, -1.2))])
        art = art + cs_union([rect(a, v, c, v + 0.8) for v in (1.9, 3.4)]) + circle((2.6, 5.6), 0.9, 18)
    else:                                       # a train coming out of the page
        art = cs_union([circle((0.0, 8.4), 3.1, 36) - circle((0.0, 8.4), 2.2, 36), circle((0, 8.4), 0.9, 18), rect(-3.3, 3.4, 3.3, 4.8), stroke([(-2.6, 3.4), (-3.3, 1.6)], 0.8), stroke([(2.6, 3.4), (3.3, 1.6)], 0.8), rect(-0.5, 11.2, 0.5, 13.6)])
    return bd, band(bd, -0.9, 0.0) + (art ^ f)


def brickwork(cs, bh=0.85, bl=2.6, j=0.45, every=9):
    """The plain sides' brick: running bond in a soldier border, and through it a chevron of
    headers standing proud, wave after wave. (faces, proud faces)"""
    b = cs.bounds()
    inn = off(cs, -2.6)
    p, q = bh + j, bl + j
    out, proud = [], []
    for k in range(int((b[3] - b[1]) / p) + 2):
        v = b[1] + k * p
        for i in range(int((b[2] - b[0]) / q) + 3):
            u = b[0] + (i - 1) * q + (k % 2) * q / 2
            r = rect(u, v, u + bl, v + bh)
            out.append(r)
            x = (u + bl / 2 - (b[0] + b[2]) / 2) / q
            if abs((x + 100 * every) % every - every / 2) * 2 // 1 == k % every:
                proud.append(r)
    f = cs_union(out) ^ inn
    s = cs_union([rect(u, b[1] - 1, u + bh, b[3] + 1) for u in np.arange(b[0] - p, b[2] + p, p)])
    e = cs_union([rect(b[0] - 1, v, b[2] + 1, v + bh) for v in np.arange(b[1] - p, b[3] + p, p)])
    bd = off(cs, 0.0) - off(cs, -2.15)
    tb = cs_union([rect(b[0], b[1], b[2], b[1] + 2.15), rect(b[0], b[3] - 2.15, b[2], b[3])])
    f = f + ((bd ^ tb) ^ s) + ((bd - off(tb, 0.45)) ^ e)
    return f, cs_union(proud) ^ inn


PD = 1.2                                        # how deep a panel's pocket is


def pocket(cs, grow=0.15):
    """The pocket for a panel in an upright wall, its head sloped 45 degrees (to cut with)."""
    b = cs.bounds()
    n = int(round(PD / 0.2))
    out = [ext(off(cs, grow) ^ rect(-999, -999, 999, b[3] + grow - PD + 0.2 * (k + 1)), -PD + 0.2 * k, -PD + 0.2 * (k + 1) + 0.001) for k in range(n)]
    return union(out) + ext(off(cs, grow), -0.001, 3.0)


def panel(cs, relief=None, plain=None):
    """A brick panel, printed face up: its plate fills the pocket, the bricks stand 0.4 proud;
    ``relief`` (painted letters, say) goes 0.6 over them in the next filament. (solid, change height)"""
    b = cs.bounds()
    n = int(round(PD / 0.2))
    out = [ext(cs ^ rect(-999, -999, 999, b[3] - PD + 0.2 * (k + 1)), -PD + 0.2 * k, -PD + 0.2 * (k + 1) + 0.001) for k in range(n)]
    f, pr = brickwork(cs)
    f = f.offset(-0.22, MIT, 4.0).offset(0.22, MIT, 4.0)
    if relief is not None:                                  # a mortar's width of plain wall round the paint, no slivers of brick
        f = (f - relief.offset(0.45, RND, 2.0, 12)).offset(-0.25, MIT, 4.0).offset(0.25, MIT, 4.0)
    if relief is None:
        out += [ext(f, -0.01, 0.4), ext(pr, 0.39, 0.8)]
    else:
        out += [ext(f, -0.01, 0.4), ext(relief, -0.01, 1.0)]
    return union(out), round(PD + 0.4, 1)


def wall_sign(w, h):
    """The painted sign on the blank side wall: AURELIA THEATRE under half a sunburst."""
    r = w / 2
    f = rrect(-r + 2.6, 2.6, r - 2.6, h - 2.6, 5.0)
    t1 = text_cs("AURELIA", 11.6, k=0.78, track=2.0, s=2.1).translate((0.0, 13.2))
    t2 = text_cs("THEATRE", 5.0, s=1.1, track=3.0).translate((0.0, 5.6))
    sun = (rays((0, 26.4), 4.4, 40, 8, 172, 13, 1.0) + circle((0, 26.4), 3.2, 40)) ^ rect(-r, 26.8, r, h) ^ off(f, -1.6)
    side = cs_union([rect(sg * 24.6 if sg > 0 else -r, v, r if sg > 0 else sg * 24.6, v + 0.9) for sg in (-1, 1) for v in (6.0, 7.8, 9.6)]) ^ off(f, -1.6)
    side = side - off(rect(t2.bounds()[0], 5.0, t2.bounds()[2], 11.0), 1.2)
    return cs_union([band(f, -0.9, 0.0), t1, t2, sun, side])


def cool_sign(w, h):
    """The painted sign on the shops' end wall: AIR COOLED, with a cold wave each way."""
    r = w / 2
    f = rrect(-r + 2.4, 2.4, r - 2.4, h - 2.4, 4.0)
    out = [band(f, -0.9, 0.0)]
    for s, v, cap in (("AIR", 18.0, 7.6), ("COOLED", 8.6, 6.0)):
        out.append(text_cs(s, cap, k=0.8, track=1.5).translate((0.0, v)))
    us = np.linspace(-r + 4.6, r - 4.6, 70)
    out.append(stroke([(u, 5.6 + 0.8 * math.sin(u * 0.9)) for u in us], 0.9))
    for sg in (-1, 1):
        for v in (19.0, 21.4, 23.8):
            out.append(stroke([(sg * x, v + 0.6 * math.sin(x * 1.3)) for x in np.linspace(11.6, r - 4.8, 24)], 0.9))
    return cs_union(out)


def scenery_door(w=26.0, h=32.0):
    """The scenery dock's sliding door: a braced leaf boarded on the slope hung by four rollers
    from its rail; the rail and leaf are one piece, glued flat to the wall."""
    r = w / 2
    f = rect(-r, 0, r, h)
    m = [ext(f, 0.0, 1.0)]
    fr = band(f, -1.8, 0.0) + rect(-r, h / 2 - 0.9, r, h / 2 + 0.9) + rect(-0.9, 0, 0.9, h)
    bd = []
    for k, (a, b, c, d) in enumerate(((-r + 1.8, 1.8, -0.9, h / 2 - 0.9), (0.9, 1.8, r - 1.8, h / 2 - 0.9), (-r + 1.8, h / 2 + 0.9, -0.9, h - 1.8), (0.9, h / 2 + 0.9, r - 1.8, h - 1.8))):
        s = 1 if k in (0, 3) else -1
        bd.append(cs_union([stroke([(x, b - 2), (x + s * 20, b + 18)], 1.05) for x in np.arange(a - 24, c + 24, 2.1)]) ^ rect(a, b, c, d))
    m += [ext(cs_union(bd), 0.99, 1.4), ext(fr, 0.99, 1.8)]
    rail = rect(-r - 5.0, h + 1.2, r + 5.0, h + 3.4)
    m.append(ext(rail, 0.0, 1.8))
    for u in (-r + 2.4, r - 2.4):
        m += [ext(rect(u - 1.2, h - 3.0, u + 1.2, h + 2.6), 0.0, 2.2), ext(circle((u, h + 2.3), 1.7, 28), 0.0, 2.8)]
    m.append(ext(rect(r - 3.4, h * 0.3, r - 2.4, h * 0.3 + 4.2) + rect(-r + 2.4, h * 0.3, -r + 3.4, h * 0.3 + 4.2), 0.99, 2.6))
    return union(m)


def louvre_panel(w, h):
    """A fan-room vent to glue on: a rounded frame round level blades over a closed back."""
    f = rrect(-w / 2, 0, w / 2, h, 2.4)
    i = f.offset(-1.4, RND, 2.0, 24)
    bl = cs_union([rect(-w, v, w, v + 0.9) for v in np.arange(1.0, h, 1.8)]) ^ i
    return union([ext(f, 0.0, 0.6), ext(bl, 0.59, 1.4), ext(f - i, 0.0, 1.8), ext(rect(-0.6, 0.4, 0.6, h - 0.4), 0.0, 1.6)])


# ================================================================== the marquee, the canopies
def tongue(depth=1.4, z1=2.0):
    """The profile (w, z) of a canopy's tongue: flat below, sloped 45 degrees above."""
    return poly([(-depth, 0.0), (0.3, 0.0), (0.3, z1), (0.0, z1), (-depth, z1 - depth)])


def eyebrow(L, d=8.0, h=2.0, r=6.0, ends=(True, True)):
    """A canopy: a flat slab with rounded ends, its edge a double tube, speed lines on its back,
    and a tongue along the wall. Local: u along, w out, z up from its underside (flat on the bed)."""
    e0 = r if ends[0] else 0.05
    e1 = r if ends[1] else 0.05
    out = rect(0, 0, L, d - r) + rect(e0, 0, L - e1, d)
    if ends[0]:
        out = out + circle((e0, d - r), r, 48)
    if ends[1]:
        out = out + circle((L - e1, d - r), r, 48)
    out = out ^ rect(0, 0, L, d)
    m = slab(out.offset(-0.4, RND), 0.0, 0.4) + slab(out, 0.39, 0.8) + slab(out.offset(-0.4, RND), 0.79, 1.2) + slab(out, 1.19, 1.6) + slab(out.offset(-0.5, RND), 1.59, h)
    m = m + box([0.0, 0.0, 0.0], [L, 0.9, h])
    ln = out.offset(-1.4, RND) - out.offset(-2.0, RND) + (out.offset(-3.2, RND) - out.offset(-3.8, RND))
    m = m - slab(ln ^ rect(-1, 1.4, L + 1, d), h - 0.4, h + 1)
    t = M.extrude(tongue(1.4, h), L - 2.0).transform(np.array([[0, 0, 1.0, 1.0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    return m + t                                 # (u, w, z)


# ================================================================== the tower's front and its fins
def tower_face(H, w=12.0, v0=0.0):
    """The sign on the tower's face, AURELIA down it letter under letter; under it a fall of
    tubes that opens over the marquee, over it a small sun. Heights are from the shaft's foot."""
    out = []
    top = H - 13.0
    cap, pitch = 8.8, 13.6
    for i, ch in enumerate("AURELIA"):
        out.append(text_cs(ch, cap, k=0.82, s=1.7).translate((0.0, top - cap - pitch * i)))
    lo = top - cap - pitch * 6
    out.append((rays((0, H - 8.6), 3.0, 8.4, 0, 180, 9, 0.8) + circle((0, H - 8.6), 2.2, 32)) ^ rect(-w / 2 + 0.6, H - 9.0, w / 2 - 0.6, H - 1.2))
    out.append(rect(-w / 2 + 0.8, H - 10.4, w / 2 - 0.8, H - 9.4))
    v = lo - 3.4
    for k, u in enumerate((0.0, 1.8, 3.6)):      # the fall of tubes
        for sg in ((-1, 1) if u else (1,)):
            out.append(rect(sg * u - 0.45, 6.0 + 9.0 * k, sg * u + 0.45, v - 2.2 * (2 - k) * 0 - 1.6 * k))
            out.append(circle((sg * u, 6.0 + 9.0 * k), 0.95, 18))
    out.append(cs_union([stroke([(-w / 2 + 1.2, v + 1.4), (0, v - 0.6 + 0.9), (w / 2 - 1.2, v + 1.4)], 0.9)]))
    return cs_union(out)


def fluted(cs, us, w0, w1, v0=-999, v1=999):
    """Two bent tubes and rib lines laid on a flat fin."""
    return ext(cs_union([rect(u - 0.4, v0, u + 0.4, v1) for u in us]) ^ off(cs, -0.8), w0, w1)


def pylon(h=33.0):
    """The corner's waterfall over the marquee: seven flutes that rise in steps to a sun. (body, neon)"""
    hs = [h - 13.0, h - 8.0, h - 3.6, h, h - 3.6, h - 8.0, h - 13.0]
    p = 2.0
    cs, neon = [], []
    for k, t in enumerate(hs):
        u = (k - 3) * p
        cs.append(rect(u - p / 2 - 0.02, 0.0, u + p / 2 + 0.02, t - p / 2) + circle((u, t - p / 2), p / 2, 24))
        neon.append(rect(u - 0.42, 1.2, u + 0.42, t - p / 2) + circle((u, t - p / 2), 0.42, 16))
    c = (0.0, 9.0)
    body = cs_union(cs)
    return body, cs_union(neon)


# ================================================================== small things for the roofs
def mushroom(r=3.4, h=6.0):
    """A roof ventilator: a collar, a stem, a cap swelling at 45 degrees to a tube and a low dome."""
    prof = [(0, 0), (r + 1.0, 0), (r + 1.0, 0.8), (r, 1.6), (r, h), (r + 1.8, h + 1.8), (r + 1.8, h + 2.8), (r + 0.8, h + 3.8), (r - 0.8, h + 4.6), (0, h + 5.0)]
    return M.revolve(poly(prof), 40)


def skylight(w=16.0, d=22.0, h=3.0):
    """A hipped skylight on a curb: raised bars between sunk panes."""
    a = [(-w / 2, -d / 2), (w / 2, d / 2)]
    cur = slab(rect(*a[0], *a[1]), 0, 1.6)
    rise = w * 0.32
    hip = M.hull_points([(sx * (w / 2 - 0.8), sy * (d / 2 - 0.8), 1.59) for sx in (-1, 1) for sy in (-1, 1)] + [(0.0 + e, sy * (d / 2 - w / 2), 1.6 + rise) for sy in (-1, 1) for e in (-0.5, 0.5)])
    sunk = M.hull_points([(sx * (w / 2 - 1.6), sy * (d / 2 - 1.6), 1.59) for sx in (-1, 1) for sy in (-1, 1)] + [(0.0, sy * (d / 2 - w / 2 - 0.4), 1.6 + rise - 0.62) for sy in (-1, 1)])
    ribs = union([box([-w, y - 0.45, 1.0], [w, y + 0.45, 20]) for y in np.linspace(-d / 2 + 1.2, d / 2 - 1.2, 8)] + [box([-0.6, -d, 1.0], [0.6, d, 20])])
    return cur + sunk + (hip ^ ribs)


def cooler(w=22.0, d=14.0, h=12.0):
    """The cooling plant on the shops' roof: a louvred box on skids with two fan cowls."""
    m = box([-w / 2 - 0.8, -d / 2 - 0.8, 0], [w / 2 + 0.8, d / 2 + 0.8, 1.2]) + box([-w / 2, -d / 2, 1.0], [w / 2, d / 2, h])
    cut = []
    for z in np.arange(2.4, h - 1.6, 1.6):
        cut.append(slab(rect(-w, -d, w, d) - rect(-w / 2 + 0.6, -d / 2 + 0.6, w / 2 - 0.6, d / 2 - 0.6), z, z + 0.8))
    posts = union([box([x - 0.8, y - 0.8, 1.0], [x + 0.8, y + 0.8, h]) for x in (-w / 2 + 0.8, -w / 6, w / 6, w / 2 - 0.8) for y in (-d / 2 + 0.8, d / 2 - 0.8)] +
                  [box([x - 0.8, -0.8, 1.0], [x + 0.8, 0.8, h]) for x in (-w / 2 + 0.8, w / 2 - 0.8)])
    m = m - union(cut) + posts + box([-w / 2 - 0.4, -d / 2 - 0.4, h - 0.8], [w / 2 + 0.4, d / 2 + 0.4, h + 0.4])
    for x in (-w / 4, w / 4):
        c = M.cylinder(1.8, 4.2, 4.2, 40) - M.cylinder(3.0, 3.4, 3.4, 40).translate([0, 0, 0.6]) + slab(cs_union([rect(-3.8, -0.4, 3.8, 0.4), rect(-0.4, -3.8, 0.4, 3.8), circle((0, 0), 1.0, 20)]), 0.0, 1.4)
        m = m + c.translate([x, 0, h + 0.39])
    return m


# ================================================================== the marquee's boards
def marquee_board(k, w, h=13.0, sg=0):
    """A flat board of the marquee: a row of chevrons along its foot running toward the corner,
    and over it the changeable letters on their rails (k = L, C, R); an end board (k = E) is all
    chevrons. (board, relief)"""
    bd = rect(-w / 2, 0, w / 2, h)
    if k == "E":
        big = chevs(-w / 2 + 0.6, w / 2 - 0.6, 0.6, h - 0.6, 4.4, 1.5, sg)
        return bd, band(bd, -0.6, 0.0) + big
    hc = 3.4
    if sg:
        row = chevs(-w / 2, w / 2, 0.6, hc, 2.6, 1.0, sg)
    else:
        row = chevs(-w / 2, -1.5, 0.6, hc, 2.6, 1.0, 1) + chevs(1.5, w / 2, 0.6, hc, 2.6, 1.0, -1) + poly([(-1.3, 0.6), (1.3, 0.6), (0, hc)])
    _, rl = letter_board(k, w, h - hc)
    return bd, row + rl.translate((0, hc)) + band(bd, -0.6, 0.0)


# ================================================================== the box office
def booth_base(r=6.4, h=9.6):
    """The box office's round foot: courses of upright tiles between two tubes, a coin counter."""
    m = M.cylinder(h, r - 0.2, r - 0.2, 64) + M.cylinder(1.2, r + 0.5, r + 0.5, 64) + M.cylinder(0.4, r + 0.2, r + 0.2, 64).translate([0, 0, 1.19])
    ribs = [box([r - 0.6, -0.55, 0.4], [r + 0.3, 0.55, h - 1.2]).rotate([0, 0, 360.0 * k / 22]) for k in range(22)]
    cap = union([M.cylinder(0.201, r - 0.2 + 0.2 * (k + 1), r - 0.2 + 0.2 * (k + 1), 64).translate([0, 0, h - 1.6 + 0.2 * k]) for k in range(5)]) + M.cylinder(0.6, r + 0.8, r + 0.8, 64).translate([0, 0, h - 0.6])
    m = m + union(ribs) + cap
    return m - M.cylinder(1.21, r - 1.6, r - 1.6, 48).translate([0, 0, h - 1.2])     # the glass drum's foot stands in it


def booth_glass(r=5.0, h=14.0):
    """The box office's rounded glass, one drum: a foot peg, sunk joints between the bent panes."""
    m = M.cylinder(1.1, r - 0.35, r - 0.35, 48) + M.cylinder(h, r, r, 64).translate([0, 0, 1.0])
    return m


def booth_frame(r=5.15, h=13.2, t=1.2, face=-90.0):
    """The box office's chromium frame: a sill ring, six mullions, a head ring, and the cap in three
    shrinking tubes, all one piece printed upside down on its cap. The pane toward ``face`` has the
    ticket window: a sunrise grille over a pay slot. z = 0 is the sill's foot."""
    R = r + t
    body = M.cylinder(h, R, R, 72) - M.cylinder(h + 2, r, r, 72).translate([0, 0, -1])
    n = 6
    wp = 2 * math.pi * R / n - 1.7                       # a light's width along the outside
    op = rrect(-wp / 2, 1.6, wp / 2, h - 1.4, 1.5)
    top = poly([(-wp / 2, 2.6), (-wp / 2 + 1.0, 1.6), (wp / 2 - 1.0, 1.6), (wp / 2, 2.6), (wp / 2, h - 2.6), (wp / 2 - 1.0, h - 1.6), (-wp / 2 + 1.0, h - 1.6), (-wp / 2, h - 2.6)])
    cut = []
    for k in range(n):
        A = az_frame((0, 0), 0.0, face + 360.0 * k / n)
        cs = top
        if k == 0:
            dia = poly([(-2.3, 6.4), (0.0, 4.1), (2.3, 6.4), (0.0, 8.7)])
            g = cs_union([rect(-9, 5.9, 9, 6.9), rect(-0.5, 8.0, 0.5, h), dia]) - off(dia, -0.9)
            cs = top - g
        cut.append(ext(cs, 1.0, 20.0).transform(A))
    body = body - union(cut)
    # the cap: every step sloped 45 degrees, for it prints head down
    cap = M.revolve(poly([(0, 0), (R + 1.3, 0), (R + 1.3, 1.2), (R + 0.5, 2.0), (R + 0.5, 2.6), (R - 0.7, 3.8), (R - 0.7, 4.8), (0, 4.8)]), 72)
    fl = M.revolve(poly([(R - 0.4, -1.31), (R, -1.31), (R + 1.3, 0.01), (R - 0.4, 0.01)]), 72)     # a flare under its edge
    return body + (cap + fl).translate([0, 0, h - 0.01])


# ================================================================== the paving
def terrazzo(region, c, t=1.2):
    """The entry's terrazzo: a sunburst that spreads from the box office to the kerb, its rays
    broken by two rings, a wave at the rim. (plate, relief) as plan outlines."""
    R = 64.0
    out = []
    for k in range(18):
        a = math.radians(20.0 * k + 5.0)
        out.append(poly([(c[0] + r * math.cos(a + d / 2), c[1] + r * math.sin(a + d / 2)) for r, d in ((8.6, 0.07), (R, 0.075), (R, -0.075), (8.6, -0.07))]))
    r1 = cs_union(out)
    r2 = cs_union([poly([(c[0] + r * math.cos(math.radians(20.0 * k + 15.0) + d / 2), c[1] + r * math.sin(math.radians(20.0 * k + 15.0) + d / 2)) for r, d in ((13.0, 0.04), (R, 0.075), (R, -0.075), (13.0, -0.04))]) for k in range(18)])
    rings = cs_union([circle(c, r + 1.0, 72) - circle(c, r, 72) for r in (7.4, 12.0, 18.6)])
    gaps = cs_union([circle(c, r + 1.7, 72) - circle(c, r - 0.7, 72) for r in (12.0, 18.6)])
    rel = ((r1 + r2) - gaps + rings) ^ off(region, -0.6)
    return rel + band(region, -0.8, 0.0)


# ================================================================== the masks
def masks(r=13.0):
    """The medallion on the auditorium's front: the two masks of the playhouse, laughing and
    weeping, before a rising sun. (board, relief)"""
    bd = circle((0, 0), r, 96)
    sun = rays((0, 0), r - 3.4, r - 0.8, 0, 348.75, 32, 0.8) ^ circle((0, 0), r - 1.0, 96)

    def face(sad):
        f = poly([(x, y) for x, y in ((-3.9, 4.6), (3.9, 4.6), (3.9, 0.0), (2.9, -3.2), (0.0, -5.4), (-2.9, -3.2), (-3.9, 0.0))]).offset(0.5, RND, 2.0, 16)
        eyes = cs_union([arc((sx * 1.9, 1.5 if not sad else 1.2), 1.1, *((20, 160) if not sad else (200, 340)), 0.8) for sx in (-1, 1)])
        mouth = arc((0, -0.7), 2.1, 200, 340, 1.2) if not sad else arc((0, -4.2), 2.0, 25, 155, 1.2)
        nose = rect(-0.4, -1.0, 0.4, 1.0)
        brow = rect(-3.0, 3.3, 3.0, 4.1)
        return f, f - cs_union([eyes, mouth, nose, brow])
    fa, a = face(False)
    fb, b = face(True)
    ta = lambda c: c.rotate(14.0).translate((-3.9, 1.2))
    tb = lambda c: c.rotate(-14.0).translate((4.0, -1.4))
    rel = ta(a) + (tb(b) - ta(fa).offset(0.7, RND, 2.0, 16))
    return bd, band(bd, -0.9, 0.0) + (sun - ta(fa).offset(0.8, RND) - tb(fb).offset(0.8, RND)) + rel


# ================================================================== the fins
def wall_fin(H, w=5.0, top=6.0):
    """A fin up the auditorium's front: a flat strip with a blade down its middle that comes out
    in three steps to a rounded prow. Printed on its back. Local (u, v, w)."""
    strip = rect(-w / 2, 0, w / 2, H - w / 2) + circle((0, H - w / 2), w / 2, 40)
    m = [ext(strip, 0.0, 0.8), ext(off(strip, -0.4), 0.79, 1.2)]
    for u in (-1.75, 1.75):
        m.append(ext(rect(u - 0.4, 1.4, u + 0.4, H - w / 2 - 0.4), 1.19, 1.8))
    for d, v0, v1 in ((2.4, 0.8, H - 1.4), (4.0, H * 0.34, H - 2.2), (top, H * 0.62, H - 3.4)):
        r = d - 1.2
        prof = rect(v0 + r * 0.0, 1.0, v1 - r, d) + (circle((v1 - r, d - r), r, 40) ^ rect(v0, 1.0, v1, d)) + rect(v1 - r, 1.0, v1, max(1.05, d - r))
        prof = prof - poly([(v0 - 1, d + 0.01), (v0 - 1, 1.0), (v0, 1.0), (v0 + (d - 1.0) * 0.6, d + 0.01)])
        m.append(M.extrude(prof, 1.6).transform(np.array([[0, 0, 1.0, -0.8], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])))
    return union(m)


def blade(d, H, steps=3, t=1.4):
    """A fin of the sign tower, printed flat: its front rises in a fall of rounded steps, flutes
    follow each step. (u across, 0 = the back edge, v up; the flat side w = 0 goes to the tower)."""
    p = 3.4
    cs, neon = [], []
    for k in range(steps):
        r = p / 2
        x0 = d - p * (steps - k) if k else 0.0
        x1 = d - p * (steps - 1 - k)
        top = H - 7.0 * k
        r_ = min(p / 2, (x1 - x0) / 2)
        cs.append(rect(x0, 0, x1 + 0.01, top - r_) + rect(x0, 0, x1 - r_, top) + circle((x1 - r_, top - r_), r_, 32))
        neon.append(rect(x1 - r_ - 0.4, 1.2, x1 - r_ + 0.4, top - r_) + circle((x1 - r_, top - r_), 0.4, 12))
    body = cs_union(cs)
    back = d - p * (steps - 1)
    for x in np.arange(back - 3.4, 1.4, -2.6):
        neon.append(rect(x - 0.4, 1.2, x + 0.4, H - 2.4) + circle((x, H - 2.4), 0.4, 12))
    return union([ext(body, 0.0, t - 0.4), ext(off(body, -0.3), t - 0.41, t), ext(cs_union(neon) ^ off(body, -0.7), t - 0.01, t + 0.5)])


# ================================================================== the exit stair behind
def exit_stair(x0, x1, L, z1, d=8.6, H=11.0):
    """The exit stair: a landing between ``x0`` and ``x1`` on two piers, a closed flight falling
    toward -x over ``L``; printed on its wall side, so treads and piers stand up from the bed.
    Local: x along the wall, y out from it, z up from the pavement. The stair and its rail."""
    t = 1.6
    m = [box([x0, 0, z1 - t], [x1, d, z1])]
    for x in (x0, x1 - 1.8):
        m.append(box([x, 0, 0], [x + 1.8, d, z1 - 0.1]))
        m.append(M.hull_points([(x + (1.8 if x == x0 else 0.0), y, z1 - t - 5.0) for y in (0, d)] + [(x + (6.8 if x == x0 else -5.0), y, z1 - t + 0.01) for y in (0, d)] + [(x + (1.8 if x == x0 else 0.0), y, z1 - t + 0.01) for y in (0, d)]))
    m.append(box([x1 - 1.6, 0, z1 - 0.1], [x1, d, z1 + H - 2.0]))                    # the far end's parapet
    m.append(M.cylinder(d, 1.4, 1.4, 24).rotate([-90, 0, 0]).translate([x1 - 1.4, 0, z1 + H - 2.0]))
    n = int(round(z1 / 2.6))
    st = []
    for k in range(n):
        xa, za = x0 - L * k / n, z1 - z1 * k / n
        st.append(box([xa - L / n - 0.6, 0, za - z1 / n - 0.8], [xa + 0.01, d, za - z1 / n]))
    st = union(st) ^ box([-999, 0, 0], [999, d, 99])
    sl = poly([(x0 + 0.1, z1 + 0.8), (x0 + 0.1, z1 - 5.4), (x0 - L * (1 - 3.0 / z1) , 0.0), (x0 - L - 1.6, 0.0), (x0 - L - 1.6, 1.2)])
    V = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])                   # (x, z) drawn, raised along y
    string = lambda y0, y1: (M.extrude(sl, y1 - y0).transform(V).translate([0, y0, 0]))
    (xa, za), (xb, zb) = (x0 + 0.1, z1 - 5.4), (x0 - L * (1 - 3.0 / z1), 0.0)       # a sloping soffit closes the flight below
    sof = M.extrude(poly([(xa, za), (xb, zb), (xb - 1.6, zb), (xa, za + 1.7)]), d).transform(V)
    m = union(m) + st + sof + string(0.0, 1.4) + string(d - 1.4, d)
    # the rail: two pipes on stout posts, a wide foot band glued to the outer string
    c0, c1 = (x0 - L - 1.0, 0.0), (x0, z1)
    line = lambda dv: [(c0[0], c0[1] + dv + 0.0), (c1[0], c1[1] + dv), (x1, z1 + dv)]
    foot = poly([(c0[0], -0.0 + 0.6), (c0[0] + 4.0, 0.6), (x0 + 2.4, z1 - 3.6), (x1, z1 - 3.6), (x1, z1 + 0.6), (x0 - 0.2, z1 + 0.6), (c0[0], 2.0)])
    rail = [foot, stroke(line(H - 1.0), 1.4), stroke(line(H * 0.52), 1.1)]
    k = 7
    for i in range(k + 1):
        x = c0[0] + 0.7 + (c1[0] - c0[0] - 0.7) * i / k
        z = (x - c0[0]) / (c1[0] - c0[0]) * z1
        rail.append(rect(x - 0.7, z, x + 0.7, z + H - 1.0))
    for x in np.linspace(x0, x1 - 0.7, 4)[1:]:
        rail.append(rect(x - 0.7, z1 - 1, x + 0.7, z1 + H - 1.0))
    r = cs_union(rail) ^ rect(-999, 0.6, x1, 999)
    return m, r


# ================================================================== the roof
def vault(x0, x1, y0, y1, z, rise, over=1.2, pitch=13.0):
    """The bowstring roof, flat on the bed: felt laid across it between raised laps."""
    span = x1 - x0 + 2 * over
    R = (span ** 2 / 4 + rise ** 2) / (2 * rise)
    xm = (x0 + x1) / 2
    seg = circle((xm, z + rise - R), R, 720) ^ rect(x0 - over, z, x1 + over, z + rise + 9)
    rib = circle((xm, z + rise - R), R + 0.5, 720) ^ rect(x0 - over, z, x1 + over, z + rise + 9)
    V = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    m = [M.extrude(seg, y1 - y0).transform(V).translate([0, y0, 0])]
    n = int(round((y1 - y0) / pitch))
    for k in range(1, n):
        y = y0 + (y1 - y0) * k / n
        m.append(M.extrude(rib, 1.0).transform(V).translate([0, y - 0.5, 0]))
    top = lambda x: z + rise - R + math.sqrt(R * R - (x - xm) ** 2)
    return union(m), top


def parapet(W, steps, k=0):
    """A stepped end wall over the bowstring roof, printed face up. ``steps`` = [(from the end, height)].
    Its face: tubes that follow the steps, and in the middle a rising sun (k = 0) or a fall of
    flutes (k = 1). (outline, relief) with u centred."""
    r = W / 2
    cs = cs_union([rect(-r + a, 0, r - a, h) for a, h in steps])
    a, h = steps[-1]
    cs = cs_union([rect(-r + a_, 0, r - a_, h_ - 2.0) + rrect(-r + a_, -9.0, r - a_, h_, 2.0) for a_, h_ in steps]) ^ rect(-r, 0, r, 99)
    low = rect(-r - 9, -9, r + 9, 1.6)
    rel = [band(cs, -1.2, 0.0) - low, band(cs, -3.2, -2.2) - low, band(cs, -5.2, -4.2) - rect(-r - 9, -9, r + 9, 2.4)]
    m = off(cs, -6.0)
    i = r - a - 6.0
    if k == 0:
        sun = rays((0, 2.4), 5.4, 60, 6, 174, 21, 0.9) ^ m ^ rect(-i, 2.4, i, h - 6.0)
        rel += [sun, (circle((0, 2.4), 4.4, 48) - circle((0, 2.4), 3.0, 48)) ^ rect(-9, 2.4, 9, 99), circle((0, 2.4), 1.8, 32) ^ rect(-9, 2.4, 9, 99)]
    else:
        rel += [cs_union([rect(u - 0.6, 2.4, u + 0.6, h - 7.0 - 1.1 * abs(j)) for j, u in ((j, 2.4 * j) for j in range(-9, 10)) if h - 7.0 - 1.1 * abs(j) > 5.0])]
    return cs, cs_union(rel) ^ cs


# ================================================================== the tower's crown
def crown_foot(w, d, h=13.0):
    """The stepped foot of the globe: three blocks with rounded ends, tubes round each."""
    out = []
    z = 0.0
    for k, (a, b, c) in enumerate(((w, d, 4.0), (w - 2.4, d * 0.68, 4.4), (w - 4.4, d * 0.42, h - 8.4))):
        cs = rrect(-a / 2, -b / 2, a / 2, b / 2, min(a, b) / 2 - 0.4 if k else 1.6)
        n = int(round(c / 0.2))
        o = [0.0] * (n - 8) + [-0.2, -0.3, -0.2, 0.0, 0.0, -0.1, -0.3, -0.6]
        out.append(layered(cs, z, o))
        z += c
    return union(out) - M.cylinder(3.0, 1.95, 1.95, 32).translate([0, 0, h - 2.8])


def globe(r=5.6):
    """The globe: its lower half on a stem, its upper half with a spike, each on its flat; the ring
    between them has a pin for the upper half. Heights from the globe's middle."""
    s = M.sphere(r, 72)
    band_ = M.revolve(rect(0, -0.5, r + 0.3, 0.5), 72)
    lo = (s ^ box([-20, -20, -20], [20, 20, 0])) + M.cylinder(3.0, 1.8, 1.8, 32).translate([0, 0, -r - 2.4]) + M.cylinder(2.0, 3.2, 4.4, 48).translate([0, 0, -r + 0.02])
    mer = union([M.cylinder(0.8, r + 0.3, r + 0.3, 72).translate([0, 0, -0.4]).rotate([90, 0, 60.0 * k]) for k in range(3)])
    lo = lo + (mer ^ box([-20, -20, -20], [20, 20, 0]) ^ box([-20, -20, -r + 0.6], [20, 20, 0]))
    hi = (s + mer) ^ box([-20, -20, 0], [20, 20, 20])
    hi = hi + M.cylinder(r + 7.4, 1.5, 0.55, 24) + M.cylinder(1.2, 2.2, 1.4, 24).translate([0, 0, r - 0.3])
    pin = lambda z0, h_: M.cylinder(h_, 1.6, 1.6, 24).translate([0, 0, z0])
    hi = hi - pin(-0.1, 1.5)
    ring_ = M.revolve(poly([(0, -0.6), (r + 3.6, -0.6), (r + 4.2, 0.0), (r + 3.6, 0.6), (0, 0.6)]), 96)
    ring_ = ring_ - M.revolve(rect(r + 1.0, 0.2, r + 2.0, 2.0), 96) + M.cylinder(1.7, 1.45, 1.45, 24).translate([0, 0, 0.3])
    return lo.translate([0, 0, -0.6]), ring_, hi.translate([0, 0, 0.6])
