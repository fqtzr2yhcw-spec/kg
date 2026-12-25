"""Plain massing models (no ornament) for layout review: volumes, roofs, openings."""
import json
import math

import numpy as np
from manifold3d import Manifold as M, CrossSection as CS, JoinType, FillRule

from hoarch.core import poly, slab, union

GREYS = {
    "wall": ["#cfccc6", 0.85, 0.0],
    "upper": ["#c2bfb9", 0.85, 0.0],
    "roof": ["#86898e", 0.8, 0.0],
    "base": ["#a39e95", 0.9, 0.0],
    "trim": ["#ebe9e4", 0.8, 0.0],
    "chimney": ["#ada59c", 0.9, 0.0],
    "deck": ["#b9b4ab", 0.9, 0.0],
    "glass": ["#1d2329", 0.15, 0.0],
    "shadow": ["#2a2a2a", 1.0, 0.0],
    "leaf": ["#6f6a63", 0.8, 0.0],          # doors
    "water": ["#46606c", 0.08, 0.0],
    "context": ["#7d94ad", 0.8, 0.0],       # not part of the model: track, a boxcar, a figure
}


class Model:
    def __init__(self):
        self.parts = {}
        self.cuts = {}
        self.views = {}

    def add(self, mat, m):
        if m is not None and not m.is_empty():
            self.parts.setdefault(mat, []).append(m)

    def cut(self, mat, m):
        """Take ``m`` out of everything in ``mat`` (done once, when saving)."""
        self.cuts.setdefault(mat, []).append(m)

    def solid(self, mat):
        s = union(self.parts.get(mat, []))
        return s - union(self.cuts[mat]) if mat in self.cuts else s

    def floating(self, tol=1.0):
        """Pieces of the model that touch nothing and do not stand on the ground (context left
        out): (volume, low corner, high corner) of each. An empty list is a sound massing."""
        al = union([self.solid(k) for k in self.parts if k != "context"])
        out = []
        for p in al.decompose():
            b = p.bounding_box()
            if b[2] > 0.3 and p.volume() > tol:
                out.append((round(p.volume(), 1), np.round(b[:3], 1).tolist(), np.round(b[3:], 1).tolist()))
        return out

    def save(self, npz, palette):
        out = {}
        for mat in self.parts:
            mesh = self.solid(mat).to_mesh()
            out[mat + "__v"] = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32)
            out[mat + "__f"] = np.asarray(mesh.tri_verts).astype(np.int32)
        np.savez_compressed(npz, **out)
        json.dump({"materials": {k: v for k, v in GREYS.items() if k in self.parts},
                   "views": {"plan": [0, 89.5, 50, 1.0, [0, 0, 0]], "left": [-62, 14, 70, 0.95, [0, 0, 0]], **self.views}},
                  open(palette, "w"), indent=1)
        own = [k for k in out if k.endswith("__v") and not k.startswith("context")]
        lo = np.min([out[k].min(0) for k in own], axis=0)
        hi = np.max([out[k].max(0) for k in own], axis=0)
        return lo, hi


def bx(x0, y0, z0, x1, y1, z1):
    return M.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def below(solid, q, t, z0, s):
    """Keep the part of ``solid`` under the plane z = z0 + s * t.(p - q) (t: unit up-slope
    direction in plan)."""
    t = np.asarray(t, float)
    t = t / np.linalg.norm(t)
    n = np.array([-s * t[0], -s * t[1], 1.0])
    n /= np.linalg.norm(n)
    p = np.array([q[0], q[1], z0], float)
    return solid.trim_by_plane(list(-n), float(-n @ p))


def roof(footprint, zlo, planes, zhi=400.0):
    """Volume over a plan polygon up to a roof made of plane groups. Each group is a list of
    planes (q, t, z0, s) cut in turn; the groups are unioned (so a group's flatter 'kick'
    plane gives a flared eave)."""
    base = slab(poly(footprint), zlo, zhi)
    out = []
    for grp in planes:
        s = base
        for q, t, z0, sl in grp:
            s = below(s, q, t, z0, sl)
        out.append(s)
    return union(out)


def cone(c, r, z0, h, seg=64, r_top=0.0):
    return M.cylinder(h, r, r_top, seg).translate([c[0], c[1], z0])


def bellcone(c, r_eave, z0, h, flare=0.22, seg=64):
    """A conical roof that flares out at the eave (concave, bell-cast)."""
    prof = [(0.0, z0 - 1.2)]
    for i in range(0, 21):
        k = i / 20
        r = r_eave * (1 - k) ** (1 + flare * 3)
        prof.append((r if i < 20 else 0.0, z0 + h * k))
    prof = [(0.0, z0 - 1.2), (r_eave, z0 - 1.2)] + prof[1:]
    return M.revolve(CS([prof]), seg).translate([c[0], c[1], 0])


def ring(c, r, z0, z1, seg=64):
    return M.cylinder(z1 - z0, r, r, seg).translate([c[0], c[1], z0])


def pointed(x0, x1, z0, spring, k=1.0, seg=16):
    """Pointed (two-centred) arch outline in (x, z), base at z0, springing at ``spring``."""
    w = x1 - x0
    R = w * k
    pts = [(x0, z0), (x1, z0), (x1, spring)]
    c1 = x1 - R
    a1 = math.acos(min(1.0, (w / 2 + (R - w)) / R)) if R > w / 2 else 0
    ang_end = math.acos((x0 + w / 2 - c1) / R)
    for i in range(1, seg + 1):
        a = ang_end * i / seg
        pts.append((c1 + R * math.cos(a), spring + R * math.sin(a)))
    c0 = x0 + R
    for i in range(seg - 1, -1, -1):
        a = ang_end * i / seg
        pts.append((c0 - R * math.cos(a), spring + R * math.sin(a)))
    return pts


def round_head(x0, x1, z0, spring, seg=20):
    w = x1 - x0
    r = w / 2
    pts = [(x0, z0), (x1, z0)]
    for i in range(seg + 1):
        a = math.pi * i / seg
        pts.append((x0 + r + r * math.cos(a), spring + r * math.sin(a)))
    return pts


def xz_panel(outline, y0, y1):
    """Extrude an (x, z) outline across y0..y1."""
    m = M.extrude(CS([outline]), y1 - y0)                 # outline in (x, y'), along z'
    # map (x, y', z') -> (x, y0 + z', y')
    A = [[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]]
    return m.transform(A)


def yz_panel(outline, x0, x1):
    """Extrude a (y, z) outline across x0..x1."""
    m = M.extrude(CS([outline]), x1 - x0)
    A = [[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]]
    return m.transform(A)


def win_xz(x0, x1, z0, z1, y, out=-1, d=0.4, head=None):
    """A dark window pane on a wall face at y (the face looks toward -y if out=-1)."""
    if head == "round":
        ol = round_head(x0, x1, z0, z1 - (x1 - x0) / 2)
    elif head == "pointed":
        ol = pointed(x0, x1, z0, z1 - (x1 - x0) * 0.8)
    else:
        ol = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    ya, yb = (y - d, y + 0.3) if out < 0 else (y - 0.3, y + d)
    return xz_panel(ol, ya, yb)


def win_yz(y0, y1, z0, z1, x, out=1, d=0.4, head=None):
    if head == "round":
        ol = round_head(y0, y1, z0, z1 - (y1 - y0) / 2)
    elif head == "pointed":
        ol = pointed(y0, y1, z0, z1 - (y1 - y0) * 0.8)
    else:
        ol = [(y0, z0), (y1, z0), (y1, z1), (y0, z1)]
    xa, xb = (x - 0.3, x + d) if out > 0 else (x - d, x + 0.3)
    return yz_panel(ol, xa, xb)


def win_round(c, r, a_deg, w, z0, z1, d=0.4):
    """A window on a round tower of radius r at azimuth a (deg, 0 = +x, -90 = front)."""
    a = math.radians(a_deg)
    half = w / 2 / r
    ring_ = M.cylinder(z1 - z0, r + d, r + d, 96).translate([c[0], c[1], z0]) - \
        M.cylinder(z1 - z0 + 2, r - 0.3, r - 0.3, 96).translate([c[0], c[1], z0 - 1])
    wedge = poly([(c[0], c[1]), (c[0] + 3 * r * math.cos(a - half), c[1] + 3 * r * math.sin(a - half)),
                  (c[0] + 3 * r * math.cos(a + half), c[1] + 3 * r * math.sin(a + half))])
    return ring_ ^ slab(wedge, z0 - 1, z1 + 1)


def skin_roof(fp, groups, th=2.6, zlo=0.0):
    """A roof skin ``th`` thick over a plan polygon (see roof()); the inner volume runs past
    the outline so the gable ends stay open (the walls close them)."""
    P = np.asarray(fp, float)
    c = P.mean(0)
    big = [tuple(p + np.sign(p - c) * 3.0) for p in P]

    def low(pl):
        q, t, z0, s = pl
        return q, t, z0 - th * math.sqrt(1 + s * s), s
    return roof(fp, zlo, groups) - roof(big, zlo - 5.0, [[low(p) for p in g] for g in groups])


def plane_z(pl, p):
    q, t, z0, s = pl
    t = np.asarray(t, float) / np.linalg.norm(t)
    return z0 + s * ((p[..., 0] - q[0]) * t[0] + (p[..., 1] - q[1]) * t[1])


def eyebrow(pl, c, e, W, H, L, glass=True):
    """An eyebrow dormer rolling out of roof plane ``pl``: front centre ``c`` (plan), ``e`` the
    unit eave direction, up-slope along the plane's t. Returns (hump, window)."""
    q, t, z0, s = pl
    t = np.asarray(t, float) / np.linalg.norm(t)
    e = np.asarray(e, float) / np.linalg.norm(e)
    c = np.asarray(c, float)

    def wave(u):
        k = np.clip(u / W, -1, 1)
        return np.cos(k * math.pi / 2) ** 2

    def warp(v):
        u, w, zl = v[:, 0], v[:, 1], v[:, 2]
        p = c[None, :] + u[:, None] * e[None, :] + w[:, None] * t[None, :]
        tw = np.clip((w / L - 0.25) / 0.75, 0, 1)
        h = H * wave(u) * np.cos(tw * math.pi / 2) ** 2
        z = plane_z(pl, p) - 3.0 + (3.0 + h) * zl
        return np.c_[p, z]
    hump = bx(-W, 0.0, 0.0, W, L, 1.0).refine(30).warp_batch(warp)

    def wwarp(v):
        u, w, zl = v[:, 0], v[:, 1], v[:, 2]
        p = c[None, :] + u[:, None] * e[None, :] + w[:, None] * t[None, :]
        zb = plane_z(pl, c[None, :])[0] + 1.0
        top = np.maximum(H * wave(u) - 2.4, 0.4)
        return np.c_[p, zb + top * zl]
    win = bx(-0.72 * W, -0.4, 0.0, 0.72 * W, 0.3, 1.0).refine(24).warp_batch(wwarp) if glass else None
    return hump, win


def boulder(c, r, squash=0.55, seed=0):
    rng = np.random.default_rng(seed)
    b = M.sphere(r, 20).scale([1.0 + 0.2 * rng.random(), 0.8 + 0.3 * rng.random(), squash])
    return b.translate([c[0], c[1], 0.0])


# ---------------------------------------------------------------- batch helpers (houses 103 on)
def rect_fp(x0, y0, x1, y1, g=0.0):
    return [(x0 - g, y0 - g), (x1 + g, y0 - g), (x1 + g, y1 + g), (x0 - g, y1 + g)]


def gable_x(y0, y1, ze, s):
    """Plane groups of a gable roof with its ridge along x, eaves at y0 and y1 at height ze."""
    return [[((0.0, y0), (0, 1), ze, s), ((0.0, y1), (0, -1), ze, s)]]


def gable_y(x0, x1, ze, s):
    """Ridge along y, eaves at x0 and x1."""
    return [[((x0, 0.0), (1, 0), ze, s), ((x1, 0.0), (-1, 0), ze, s)]]


def hip(x0, y0, x1, y1, ze, s):
    return [[((x0, 0.0), (1, 0), ze, s), ((x1, 0.0), (-1, 0), ze, s),
             ((0.0, y0), (0, 1), ze, s), ((0.0, y1), (0, -1), ze, s)]]


def shed(edge, ze, s):
    """A one-plane roof: low edge (q, t) at height ze rising along t."""
    q, t = edge
    return [[(q, t, ze, s)]]


def sunk(groups, d):
    """The same roof planes lowered by ``d`` measured square to each plane (walls built to them
    end inside the roof skin instead of on its top face)."""
    return [[(q, t, z0 - d * math.sqrt(1 + s * s), s) for q, t, z0, s in g] for g in groups]


def block(m, x0, y0, x1, y1, z0, groups, over=5.0, th=2.6, wall="wall", roofmat="roof", rake=None):
    """Walls up to the roof planes (gable walls included) and a roof skin overhanging the eaves
    by ``over`` (and the rakes by ``rake``, default the same)."""
    rk = over if rake is None else rake
    m.add(wall, roof(rect_fp(x0, y0, x1, y1), z0, sunk(groups, th / 2)))
    fp = [(x0 - rk, y0 - over), (x1 + rk, y0 - over), (x1 + rk, y1 + over), (x0 - rk, y1 + over)]
    m.add(roofmat, skin_roof(fp, groups, th=th))


def posts(m, pts, z0, z1, r=1.3, mat="trim"):
    for p in pts:
        m.add(mat, M.cylinder(z1 - z0, r, r, 16).translate([p[0], p[1], z0]))


def stack(m, x, y, w, d, z0, z1, mat="chimney", cap=1.2):
    m.add(mat, bx(x - w / 2, y - d / 2, z0, x + w / 2, y + d / 2, z1) +
          bx(x - w / 2 - cap, y - d / 2 - cap, z1 - 2.4, x + w / 2 + cap, y + d / 2 + cap, z1))


def rail_x(m, x0, x1, y, z, h=6.0, t=0.8, mat="trim"):
    m.add(mat, bx(x0, y - t / 2, z, x1, y + t / 2, z + h))


def rail_y(m, y0, y1, x, z, h=6.0, t=0.8, mat="trim"):
    m.add(mat, bx(x - t / 2, y0, z, x + t / 2, y1, z + h))


def steps_y(m, x0, x1, y_top, z_top, n, run=2.6, toward=-1, mat="base"):
    """A flight of n steps down from (y_top, z_top) toward -y (toward=-1) or +y."""
    rise = z_top / n if n else 0
    for k in range(n):
        z = z_top - k * rise
        ya, yb = sorted((y_top, y_top + toward * run * (k + 1)))
        m.add(mat, bx(x0, ya, 0.0, x1, yb, z))


def hip_poly(pts, ze, s):
    """A hip roof over any convex plan polygon (counter-clockwise): one plane per edge, through
    the edge at height ze, rising inward."""
    out = []
    P = np.asarray(pts, float)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = (b - a) / np.linalg.norm(b - a)
        n = np.array([-e[1], e[0]])                                     # inward for counter-clockwise
        out.append((tuple(a), tuple(n), ze, s))
    return [out]


# ---------------------------------------------------------------- city batch helpers (115 on)
def _outline(u0, u1, z0, z1, head=None, rise=None):
    if head == "round":
        return round_head(u0, u1, z0, z1 - (u1 - u0) / 2)
    if head == "pointed":
        return pointed(u0, u1, z0, z1 - (u1 - u0) * 0.8)
    if head == "seg":                                                        # segmental arch
        w = u1 - u0
        h = rise if rise is not None else 0.17 * w
        r = (w * w / 4 + h * h) / (2 * h)
        a0 = math.asin(w / 2 / r)
        pts = [(u0, z0), (u1, z0)]
        for i in range(13):
            a = a0 - 2 * a0 * i / 12
            pts.append(((u0 + u1) / 2 + r * math.sin(a), z1 - r + r * math.cos(a)))
        return pts
    return [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]


def face_panel(axis, out, at, cs, a, b):
    """Extrude a CrossSection drawn on a wall face from ``a`` to ``b`` mm outside the face.
    axis 'x': the wall runs along x at y = at; 'y': along y at x = at. out: which way it looks."""
    p, q = sorted((at + out * a, at + out * b))
    e = M.extrude(cs, q - p)
    A = [[1, 0, 0, 0], [0, 0, 1, p], [0, 1, 0, 0]] if axis == "x" else [[0, 0, 1, p], [1, 0, 0, 0], [0, 1, 0, 0]]
    return e.transform(A)


def win(m, axis, out, at, u0, u1, z0, z1, head=None, rise=None, bars=(2, 2), mat="wall", d=1.6, sill=True,
        lintel=False, pane="glass", frame=0.8, barw=0.6):
    """A window (or a door: sill=False, pane='leaf') sunk ``d`` into a wall, with its frame, bars
    (panes across, panes high) and a plain sill."""
    ol = CS([_outline(u0, u1, z0, z1, head, rise)])
    m.cut(mat, face_panel(axis, out, at, ol, -d, 3.0))
    m.add(pane, face_panel(axis, out, at, ol, -d - 0.8, -d + 0.2))
    fr = ol - ol.offset(-frame, JoinType.Miter)
    nx, nz = bars
    for i in range(1, nx):
        u = u0 + (u1 - u0) * i / nx
        fr = fr + (CS.square((barw, z1 - z0 + 2)).translate((u - barw / 2, z0 - 1)) ^ ol)
    for j in range(1, nz):
        z = z0 + (z1 - z0) * j / nz
        fr = fr + (CS.square((u1 - u0 + 2, barw)).translate((u0 - 1, z - barw / 2)) ^ ol)
    m.add("trim", face_panel(axis, out, at, fr, -d, -d + 0.7))
    if sill:
        m.add("trim", face_panel(axis, out, at, CS.square((u1 - u0 + 2.4, 1.4)).translate((u0 - 1.2, z0 - 1.4)), -0.6, 1.0))
    if lintel:
        m.add("trim", face_panel(axis, out, at, CS.square((u1 - u0 + 3.0, 2.4)).translate((u0 - 1.5, z1)), -0.6, 0.6))


def grid(m, axis, out, at, centres, w, rows, **kw):
    """Windows ``w`` wide at each centre along the wall, on each (z0, z1) row."""
    for c in centres:
        for z0, z1 in rows:
            win(m, axis, out, at, c - w / 2, c + w / 2, z0, z1, **kw)


def even(a, b, n):
    """n centres of n equal bays between a and b."""
    p = (b - a) / n
    return [a + p * (i + 0.5) for i in range(n)]


def band(m, cs, z0, z1, d, mat="trim"):
    m.add(mat, slab(cs.offset(d, JoinType.Miter) if d else cs, z0, z1))


def cornice(m, cs, ztop, steps=((1.0, 3.0), (2.2, 2.0), (3.6, 2.0)), mat="trim"):
    """A plain stepped cornice ending at ``ztop``: (projection, height) from the bottom step up."""
    z = ztop - sum(h for _, h in steps)
    for d, h in steps:
        band(m, cs, z, z + h, d, mat)
        z += h


def flat_roof(m, cs, z, ph=6.0, t=3.0, wall="wall", deck="roof", coping=1.4):
    """A parapet standing on the wall line round a flat roof deck."""
    ins = cs.offset(-t, JoinType.Miter)
    m.add(wall, slab(cs, z - 0.5, z + ph) - slab(ins, z - 1.0, z + ph + 1.0))
    m.add(deck, slab(ins.offset(0.3, JoinType.Miter), z - 0.8, z + 0.6))
    if coping:
        m.add("trim", slab(cs.offset(0.8, JoinType.Miter), z + ph, z + ph + coping) -
              slab(cs.offset(-t - 0.4, JoinType.Miter), z + ph - 1.0, z + ph + coping + 1.0))


def bar(m, mat, p, q, t=0.8):
    """A square bar from p to q (a stair string, a brace, a rail)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    pts = [c + np.array([sx, sy, sz]) * t / 2 for c in (p, q) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    m.add(mat, M.hull_points([tuple(v) for v in pts]))


def fire_escape(m, axis, out, at, u0, u1, levels, depth=9.0, wst=4.0, drop=None, mat="chimney"):
    """Iron balconies at each level with a railing and slanting stairs from one to the next."""
    def P(u, w, z):
        return (u, at + out * w, z) if axis == "x" else (at + out * w, u, z)

    def B(ua, ub, wa, wb, za, zb):
        a, b = P(ua, wa, za), P(ub, wb, zb)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        m.add(mat, bx(lo[0], lo[1], za, hi[0], hi[1], zb))
    for i, z in enumerate(levels):
        B(u0, u1, -0.4, depth, z - 1.0, z)
        for h in (4.0, 8.4, 11.0):
            B(u0, u1, depth - 0.8, depth, z + h - 0.8, z + h)
            B(u0, u0 + 0.8, -0.2, depth, z + h - 0.8, z + h)
            B(u1 - 0.8, u1, -0.2, depth, z + h - 0.8, z + h)
        n = max(2, int(round((u1 - u0) / 6.0)))
        for k in range(n + 1):
            u = u0 + (u1 - u0 - 0.8) * k / n
            B(u, u + 0.8, depth - 0.8, depth, z - 0.5, z + 11.0)
        if i:                                                               # the stair up from the balcony below
            zb = levels[i - 1]
            a, b = (u0 + 5, u1 - 6) if i % 2 else (u1 - 5, u0 + 6)
            for w in (depth - 2.0, depth - 2.0 - wst):
                bar(m, mat, P(a, w, zb), P(b, w, z), 0.9)
            for s in range(1, 12):
                k = s / 12
                c = a + (b - a) * k
                B(c - 0.8, c + 0.8, depth - 2.0 - wst, depth - 2.0, zb + (z - zb) * k - 0.3, zb + (z - zb) * k + 0.3)
    if drop is not None:
        for w in (depth - 2.0, depth - 5.0):
            B(u0 + 3.0, u0 + 3.8, w - 0.8, w, drop, levels[0])


def roof_tank(m, x, y, z, r=12.0, h=24.0, leg=14.0, mat="upper"):
    """A wooden water tank under a conical roof on a braced stand."""
    k = r * 0.68
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.add("deck", bx(x + sx * k - 1.1, y + sy * k - 1.1, z - 0.5, x + sx * k + 1.1, y + sy * k + 1.1, z + leg))
    for s in (-1, 1):
        for a, b in ((-1, 1), (1, -1)):
            bar(m, "deck", (x + a * k, y + s * k, z + 1), (x + b * k, y + s * k, z + leg - 1), 1.0)
            bar(m, "deck", (x + s * k, y + a * k, z + 1), (x + s * k, y + b * k, z + leg - 1), 1.0)
    m.add("deck", M.cylinder(1.6, r + 0.8, r + 0.8, 48).translate([x, y, z + leg - 0.2]))
    m.add(mat, M.cylinder(h, r, r * 0.95, 48).translate([x, y, z + leg + 1.0]))
    for q in (0.12, 0.34, 0.6, 0.86):
        m.add("trim", M.cylinder(0.8, r + 0.4, r + 0.4, 48).translate([x, y, z + leg + 1.0 + q * h]))
    m.add("roof", M.cylinder(r * 0.62, r + 1.6, 0.6, 48).translate([x, y, z + leg + 1.0 + h]))


def dock(m, x0, y0, x1, y1, z=13.0, mat="base"):
    m.add(mat, bx(x0, y0, 0.0, x1, y1, z))
    m.add("trim", bx(x0 - 0.6, y0 - 0.6, z - 2.0, x1 + 0.6, y1 + 0.6, z - 0.4))


def track(m, axis, c, lo, hi, z=0.0):
    """Context only: a track, 16.5 mm gauge."""
    def B(ua, ub, wa, wb, za, zb):
        m.add("context", bx(ua, wa, za, ub, wb, zb) if axis == "x" else bx(wa, ua, za, wb, ub, zb))
    for u in np.arange(lo + 2, hi - 2, 6.5):
        B(u, u + 2.6, c - 14.5, c + 14.5, z, z + 2.1)
    for s in (-1, 1):
        w = c + s * 8.75
        B(lo, hi, w - 0.5, w + 0.5, z + 1.8, z + 4.2)


def boxcar(m, axis, c, mid, z=0.0, L=142.0):
    """Context only: a 40 ft boxcar standing on ``track``, for scale."""
    def B(ua, ub, wa, wb, za, zb):
        m.add("context", bx(ua, wa, za, ub, wb, zb) if axis == "x" else bx(wa, ua, za, wb, ub, zb))
    zr = z + 4.2
    B(mid - L / 2, mid + L / 2, c - 17.0, c + 17.0, zr + 9.5, zr + 46.0)
    B(mid - L / 2 - 1, mid + L / 2 + 1, c - 9.0, c + 9.0, zr + 45.5, zr + 48.0)
    B(mid - 12, mid + 12, c - 18.0, c + 18.0, zr + 11.0, zr + 43.0)
    for s in (-1, 1):
        B(mid + s * 50 - 13, mid + s * 50 + 13, c - 13.0, c + 13.0, zr - 0.2, zr + 10.0)


def man(m, x, y, z=0.0, turn=0.0):
    """Context only: a 5 ft 9 in figure (20 mm)."""
    leg = M.cube([1.7, 2.0, 9.5]).translate([-1.9, -1.0, 0]) + M.cube([1.7, 2.0, 9.5]).translate([0.2, -1.0, 0])
    body = M.hull_points([(sx * w, sy * d, zz) for sx in (-1, 1) for sy in (-1, 1) for w, d, zz in ((1.9, 1.1, 9.0), (2.8, 1.3, 15.6), (1.2, 1.0, 16.8))])
    f = leg + body + M.sphere(1.5, 16).translate([0, 0, 18.4])
    m.add("context", f.rotate([0, 0, turn]).translate([x, y, z]))


def frustum(r0, z0, r1, z1):
    """A steep roof block between two plan rectangles (x0, y0, x1, y1): a tower mansard."""
    return M.hull_points([(x, y, z0) for x in (r0[0], r0[2]) for y in (r0[1], r0[3])] +
                         [(x, y, z1) for x in (r1[0], r1[2]) for y in (r1[1], r1[3])])


def blind(m, axis, out, at, u0, u1, z0, z1, head="round", mat="wall", d=1.2):
    """A blind (walled-up) arch: a shallow recess in the wall."""
    m.cut(mat, face_panel(axis, out, at, CS([_outline(u0, u1, z0, z1, head)]), -d, 3.0))


def win_drum(m, c, r, az, w, z0, z1, mat="wall", d=1.6, pane="glass", bars=(1, 2), head=None):
    """A window sunk into a round wall of radius r at azimuth az (deg; -90 looks to the front)."""
    ol = CS([_outline(-w / 2, w / 2, z0, z1, head)])

    def P(cs, a, b):
        return face_panel("x", -1, 0.0, cs, a, b).translate([0, -r, 0]).rotate([0, 0, az + 90.0]).translate([c[0], c[1], 0])
    m.cut(mat, P(ol, -d - 0.6, 4.0))
    m.add(pane, P(ol, -d - 2.2, -d - 0.4))
    fr = ol - ol.offset(-0.8, JoinType.Miter)
    for i in range(1, bars[0]):
        fr = fr + (CS.square((0.6, z1 - z0)).translate((-w / 2 + w * i / bars[0] - 0.3, z0)) ^ ol)
    for j in range(1, bars[1]):
        fr = fr + (CS.square((w, 0.6)).translate((-w / 2, z0 + (z1 - z0) * j / bars[1] - 0.3)) ^ ol)
    m.add("trim", P(fr, -d - 0.8, -d + 0.4))


def sag_roof(m, x0, y0, x1, y1, ze, zr, axis="x", ridge=0.5, sag=6.0, power=1.4, ze2=None, droop=0.0, twist=0.0, over=6.0,
             rake=5.0, th=2.6, z0=0.0, wall="wall", roofmat="roof", n=28):
    """A storybook roof: a gable whose ridge sags in the middle, whose slopes sweep out in a curve
    to the eaves and whose ends lift. Walls are built up to its underside. axis: the ridge's
    direction; ridge: where it lies across the width (0..1); ze2: the far eave's height; twist:
    how far the ridge wanders sideways. Returns z(x, y) of the top surface."""
    ze2 = ze if ze2 is None else ze2
    a0, a1, b0, b1 = (x0, x1, y0, y1) if axis == "x" else (y0, y1, x0, x1)

    def zf(p):
        a, b = (p[..., 0], p[..., 1]) if axis == "x" else (p[..., 1], p[..., 0])
        u = np.clip((a - a0) / (a1 - a0), -0.2, 1.2)
        br = b0 + (b1 - b0) * ridge + twist * np.sin(u * math.pi * 1.3)
        lo = b < br
        k = np.where(lo, (br - b) / (br - b0), (b - br) / (b1 - br))           # 0 at the ridge, 1 at the wall
        e = np.where(lo, ze, ze2)
        zrr = zr - sag * (1 - (2 * u - 1) ** 2)
        f = np.where(k <= 1, np.clip(1 - k, 0, 1) ** power, -(k - 1) * 0.22)   # flatter past the wall
        return e + (zrr - e) * f - droop * np.sin(u * math.pi) * np.clip(k, 0, 1) + 0.8 * np.sin(a * 0.11 + b * 0.05)

    def shell(ea, eb, bot):
        box = bx(0, 0, 0, 1, 1, 1).refine(n)

        def w(v):
            p = np.empty((len(v), 2))
            t = v[:, 0] if axis == "x" else 1 - v[:, 0]                       # keep the solid right side out
            ua = a0 - ea + (a1 - a0 + 2 * ea) * t
            u = np.clip((ua - a0) / (a1 - a0), -0.2, 1.2)
            br = b0 + (b1 - b0) * ridge + twist * np.sin(u * math.pi * 1.3)
            ub = np.where(v[:, 1] < 0.5, (b0 - eb) + (br - b0 + eb) * v[:, 1] * 2, br + (b1 + eb - br) * (v[:, 1] * 2 - 1))
            p[:, 0], p[:, 1] = (ua, ub) if axis == "x" else (ub, ua)
            top = zf(p)
            if bot is None:
                zz = top - th * 1.5 * (1 - v[:, 2])
            else:
                zz = bot + (top - th * 0.8 - bot) * v[:, 2]
            return np.c_[p, zz]
        return box.warp_batch(w)
    m.add(roofmat, shell(rake, over, None))
    m.add(wall, shell(0.0, 0.0, z0))
    return zf


def ribbon(m, cs, region, z0, z1, posts_at=(), mat="wall", d=1.6, rails=(0.5,)):
    """A strip window that follows a wall outline ``cs`` (round corners included) inside the plan
    ``region``; posts_at: (x, y, angle) of its uprights."""
    m.cut(mat, slab((cs.offset(3.0, JoinType.Round, 2.0, 96) - cs.offset(-d, JoinType.Round, 2.0, 96)) ^ region, z0, z1))
    m.add("glass", slab((cs.offset(-d + 0.3, JoinType.Round, 2.0, 96) - cs.offset(-d - 1.2, JoinType.Round, 2.0, 96)) ^ region, z0 - 0.4, z1 + 0.4))
    line = (cs.offset(-d + 1.0, JoinType.Round, 2.0, 96) - cs.offset(-d - 0.2, JoinType.Round, 2.0, 96)) ^ region
    for z in [z0, z1 - 0.9] + [z0 + (z1 - z0) * r - 0.35 for r in rails]:
        m.add("trim", slab(line, z, z + (0.9 if z in (z0, z1 - 0.9) else 0.7)))
    for x, y, a in posts_at:
        c = M.cube([3.4, 0.8, z1 - z0]).translate([-1.7, -0.4, z0]).rotate([0, 0, a]).translate([x, y, 0])
        m.add("trim", c ^ slab(cs.offset(-0.3, JoinType.Round, 2.0, 96), z0 - 1, z1 + 1))


def pipe_rail(m, cs, region, z, h=11.0, pitch=13.0, mat="trim", bars=3):
    """A ship's railing round a deck edge: posts and level pipes along the outline ``cs``."""
    line = (cs - cs.offset(-0.9, JoinType.Round, 2.0, 96)) ^ region
    for k in range(1, bars + 1):
        m.add(mat, slab(line, z + h * k / bars - 0.8, z + h * k / bars))
    for c in cs.to_polygons():
        P = np.vstack([c, c[:1]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        for t in np.arange(0, s[-1], s[-1] / max(1, round(s[-1] / pitch))):
            x, y = np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])
            q = CS.square((2.6, 2.6), True).translate((x, y)) ^ line
            if not q.is_empty():
                m.add(mat, slab(q, z - 0.4, z + h))


def finish(m, out, bed=256.0):
    """Save, print the size, and check: nothing floating, the plan inside the print bed."""
    h = max(p.bounding_box()[5] for ps in m.parts.values() for p in ps)
    for v, (az, el, lens, mg, dz) in dict(hero=(-38, 16, 70, 0.9, 0.06), front=(0, 6, 85, 0.86, 0.0), rear=(150, 18, 70, 0.9, 0.06),
                                          aerial=(-30, 42, 60, 0.92, 0.14)).items():
        m.views.setdefault(v, [az, el, lens, mg, [0, 0, -dz * h]])           # aim a little low: tall models sit low in the frame
    lo, hi = m.save(out + ".npz", out + "_palette.json")
    fl = m.floating()
    size = hi - lo
    print("bbox", np.round(lo, 1), np.round(hi, 1), "size", np.round(size, 1),
          "| plan fits one bed" if max(size[:2]) <= bed else "| PLAN OVER THE BED", "| floating:", fl or "none")
    return lo, hi


# ---------------------------------------------------------------- city batch two (127 on)
def merge(m, sub, rot=0.0, at=(0.0, 0.0, 0.0)):
    """Put another Model into ``m``, turned about z and moved: a wing standing at an angle."""
    for mat in list(sub.parts):
        m.add(mat, sub.solid(mat).rotate([0, 0, rot]).translate(list(at)))


def tube(m, mat, p, q, r=1.0, seg=20, r2=None):
    """A round bar from p to q (a pile, a brace, a pipe)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = float(np.linalg.norm(d))
    az, el = math.degrees(math.atan2(d[1], d[0])), math.degrees(math.acos(max(-1.0, min(1.0, d[2] / L))))
    m.add(mat, M.cylinder(L, r, r if r2 is None else r2, seg).rotate([0, el, az]).translate(p.tolist()))


def gallery(m, mat, p, q, w, h, roofmat="roof", slope=0.35, over=1.6):
    """A covered conveyor bridge from p to q (centre of its floor): a box with a gable roof."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    n = np.array([-d[1], d[0], 0.0]) / np.hypot(d[0], d[1]) * w / 2
    up = np.array([0, 0, 1.0])
    m.add(mat, M.hull_points([tuple(e + s * n + k * h * up) for e in (p, q) for s in (-1, 1) for k in (0, 1)]))
    k = 1 + 2 * over / w
    rise = slope * w / 2
    m.add(roofmat, M.hull_points([tuple(e + s * n * k + (h + z) * up) for e in (p, q) for s in (-1, 1) for z in (-0.4, 1.0)] +
                                 [tuple(e + (h + rise + 1.0) * up) for e in (p, q)]))


def curl_roof(m, x0, y0, x1, y1, ze, zr, over=6.0, lift=5.0, th=2.4, flat=0.0, mat="roof", power=1.7, n=36):
    """A temple roof: hipped, hollow in the slope, its corners swept up. flat: the half width of
    the level top (for a tier that carries another)."""
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 + over, (y1 - y0) / 2 + over
    r = min(hx, hy) - flat

    def w(v):
        x, y = (v[:, 0] * 2 - 1) * hx, (v[:, 1] * 2 - 1) * hy
        d = np.minimum(hx - np.abs(x), hy - np.abs(y))
        k = np.clip(d / r, 0, 1)
        cor = (np.clip(np.abs(x) / hx, 0, 1) * np.clip(np.abs(y) / hy, 0, 1)) ** 9
        top = ze + (zr - ze) * k ** power + lift * cor
        return np.c_[x + cx, y + cy, top - th * (1 - v[:, 2]) * np.where(k > 0.98, 1.6, 1.0)]
    m.add(mat, bx(0, 0, 0, 1, 1, 1).refine(n).warp_batch(w))


def round_roof(m, c, prof, mat="roof", th=2.6, seg=128):
    """A roof turned about c from its outline [(radius, z), ...], eave first, ``th`` thick."""
    lo = [(r, z - th) for r, z in prof]
    m.add(mat, M.revolve(CS([[(p[0], p[1]) for p in prof] + [(p[0], p[1]) for p in lo[::-1]]], FillRule.NonZero), seg).translate([c[0], c[1], 0]))
