"""The Halfway Station and Cafe: an original HO-scale (1:87.1) desert roadside station; building 121 of the city and factory
batch. Its ornament is hoarch.desertdeco.

A filling station, a shop and a cafe of the 1930s in one long low range on a corner lot, where two roads meet. Two canopies
stand out at right angles, one to each road, wide enough to drive under. A tapering tower rises where they meet and says
HALFWAY to both roads; the cafe has its own stepped pylon over a door on the cut corner.

The badge of the place is half a sun, coming up or going down: in the tower's crown, in the tiles, over the doors and in the
joints of the paving.

Walls: long thin brick on a base of glazed tile, one ring for the whole range. The brick courses run round the tower, the
canopy piers and the cafe's pylon too.

Cornices: four, each its own. The tile base has an orange cap; a belt of stepped beam ends runs over the windows; the three
parapets carry sand-painting friezes in two colours under a coping with stepped corners; the tower ends in a corbelled tray
that holds four half suns.

The canopies print upside down, each in one piece with its two thick piers, and the piers stand in sockets in the paving. The
other end lies on the belt and is glued to the parapet and the tower.

No part needs a brim: what stands on a narrow foot has a thin sheet of its own to peel off.

usage: python3 -m hoarch.buildings.halfway [check] [export]
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from hoarch import desertdeco as D
from hoarch.core import Facade, box, circle, cs_union, inv34, poly, rect, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block
from hoarch.storybook import peel_foot

MIT, RND = JoinType.Miter, JoinType.Round
NAME = "The Halfway Station and Cafe"
COLORS = {"Brick": "#D3B7A7", "Tile": "#0A2989", "Sun": "#F99963", "Trim": "#E6DFCB", "Roof": "#8C8D8F", "Paving": "#D1D3D5", "Sand": "#AE835B",
          "Cactus": "#3F8E43", "Agave": "#61C680", "Iron": "#1A1A1A", "Vane": "#E4BD68", "Wood": "#9D432C", "Windows_Doors": "#9D432C",
          "Windows_Leaves": "#0A2989"}
RENDER_MAT = {"Brick": "thinbrick", "Tile": "tileblue", "Sun": "sunorange", "Trim": "bonetrim", "Roof": "roofgray", "Paving": "pavement", "Sand": "sand",
              "Cactus": "cactus", "Agave": "agave", "Iron": "blackiron", "Vane": "vanegold", "Wood": "russet", "Windows_Doors": "russet",
              "Windows_Leaves": "tileblue", "Glass": "glass"}
PALETTE = {"thinbrick": ["#D3B7A7", 0.88, 0.0], "tileblue": ["#0A2989", 0.35, 0.0], "sunorange": ["#F99963", 0.6, 0.0], "bonetrim": ["#E6DFCB", 0.8, 0.0],
           "roofgray": ["#8C8D8F", 0.9, 0.0], "pavement": ["#D1D3D5", 0.92, 0.0], "sand": ["#AE835B", 0.95, 0.0], "cactus": ["#3F8E43", 0.8, 0.0],
           "agave": ["#61C680", 0.8, 0.0], "blackiron": ["#1A1A1A", 0.7, 0.0], "vanegold": ["#E4BD68", 0.45, 0.0], "russet": ["#9D432C", 0.75, 0.0]}
VIEWS = {"hero": [-40, 15, 70, 0.80, [0, 0, -22]], "front": [0, 7, 85, 0.72, [0, 0, -8]], "rear": [150, 20, 70, 0.80, [0, 0, -20]],
         "left": [-90, 10, 85, 0.80, [0, 0, -10]], "right": [62, 14, 70, 0.80, [0, 0, -10]], "aerial": [-32, 42, 60, 0.92, [0, 0, -10]],
         "tower": [-40, 6, 85, None, [95, 117, 128], 360], "cafe": [-22, 9, 85, None, [205, 85, 34], 330], "pumps": [-24, 12, 85, None, [98, 62, 24], 330],
         "garden": [-36, 20, 85, None, [36, 30, 16], 300], "crown": [-34, 10, 85, None, [95, 117, 165], 210], "back": [172, 14, 85, None, [120, 186, 26], 430]}

# ------------------------------------------------------------------ the plan and the heights
G = 4.0                                            # the paving
ZF = 5.0                                           # the door sills
ZD = 13.2                                          # the tile base's top
S1 = 39.2                                          # the walls' top
ZB = 42.4                                          # the belt's top: the parapets, the canopies and the roofs start here
ZS, ZH, ZC = 52.0, 49.4, 50.4                      # the parapets of the station, the shop and the cafe
ZE = ZS
ZK = 50.8                                          # the canopies' tops
T = 3.0
SX0, SX1, SY0, SY1 = 82.0, 142.0, 104.0, 186.0     # the station
HX1, HY0, HY1 = 190.0, 116.0, 180.0                # the shop
CX1, CY0, CUTC = 242.0, 72.0, 20.0                 # the cafe and its cut corner
TX, TY, TH = 95.0, 117.0, 15.0                     # the tower and half its foot
TP = [(TX - TH, TY - TH), (TX + TH, TY - TH), (TX + TH, TY + TH), (TX - TH, TY + TH)]
SP = [(SX0, SY0), (SX1, SY0), (SX1, SY1), (SX0, SY1)]
HP = [(SX1, HY0), (HX1, HY0), (HX1, HY1), (SX1, HY1)]
CP = [(HX1, CY0 + CUTC), (HX1 + CUTC, CY0), (CX1, CY0), (CX1, HY1), (HX1, HY1)]
OUT = cs_union([poly(p) for p in (TP, SP, HP, CP)])
STATION, TOWER, SHOP, CAFE = (Block(n, p, ZF, S1) for n, p in (("station", SP), ("tower", TP), ("shop", HP), ("cafe", CP)))
BLOCKS = [STATION, TOWER, SHOP, CAFE]
TB = 14.0                                          # half the tower's upper block
Z1, Z2, Z3, Z4 = 70.0, 73.2, 113.2, 153.2          # the block's top, the shaft's foot, its joint and its top
Z5 = 160.4                                         # the crown's tray
H0, H1 = 12.0, 7.5                                 # half the shaft at its foot and its top
CA, CB = (80.0, 14.0, 128.0, 104.0), (8.0, 124.0, 82.0, 168.0)      # the two canopies
WALLIN = OUT.offset(-T, MIT, 4.0)
DIV = cs_union([rect(SX1 - 1.0, HY0, SX1 + 1.0, HY1), rect(HX1 - 1.0, CY0 + CUTC, HX1 + 1.0, HY1), poly(TP) - poly(TP).offset(-T, MIT, 4.0)]) ^ OUT.offset(-1.0, MIT, 4.0)


def _f(p, q):
    return Facade(p, q)


FA = dict(tower_s=_f(TP[0], TP[1]), tower_w=_f(TP[3], TP[0]), st_s=_f((TX + TH, SY0), (SX1, SY0)), st_e=_f((SX1, SY0), (SX1, HY0)), st_n=_f((SX1, SY1), (SX0, SY1)),
          st_w=_f((SX0, SY1), (SX0, TY + TH)), sh_s=_f(HP[0], HP[1]), sh_n=_f(HP[2], HP[3]), cf_w=_f((HX1, HY0), CP[0]), cf_c=_f(CP[0], CP[1]),
          cf_s=_f(CP[1], CP[2]), cf_e=_f(CP[2], CP[3]), cf_n=_f(CP[3], CP[4]))
JOINT_TILE = dict(pitch=3.2, margin=0.0, layers=[dict(kind="course", h=8.2, orn="glazedtiles"), dict(kind="crown", h=2.0, orn="orangebullnose")])
JOINT_VIGA = dict(pitch=4.6, margin=0.0, layers=[dict(kind="course", h=1.2, orn="steppedbed"), dict(kind="crown", h=2.0, orn="steppedbeamends")])
EAVE_STATION = dict(pitch=8.0, margin=0.0, layers=[dict(kind="course", h=9.6, orn="terracefrieze"), dict(kind="crown", h=1.8, orn="steppedcorners")])
EAVE_CAFE = dict(pitch=9.0, margin=0.0, layers=[dict(kind="course", h=8.0, orn="agavefrieze"), dict(kind="crown", h=1.8, orn="steppedcorners")])
EAVE_CANOPY = dict(pitch=13.0, margin=0.0, layers=[dict(kind="course", h=8.4, orn="halfsunfrieze"), dict(kind="crown", h=1.8, orn="steppedcorners")])
EAVE_CROWN = dict(pitch=17.0, margin=0.0, layers=[dict(kind="course", h=7.2, orn="corbelledtray"), dict(kind="crown", h=12.0, orn="fourhalfsuns")])


def _windows():
    """[(facade, name, u, v, spec, kind)]"""
    wm, wa, wd, wq = D.win_mesa, D.win_agave, D.win_dune, D.win_quill
    L = FA["cf_e"].L
    out = [
        ("tower_s", "tower-door", TH, ZF, D.door_tower(), "door"),
        ("tower_w", "tower-window", TH, 17.6, wm(10.0, 15.0, 2), "window"),
        ("st_s", "office", 16.0, 17.6, wm(14.0, 15.0), "window"),
        ("st_w", "restroom-moon", 7.4, ZF, D.door_back(badge="moon"), "door"),
        ("st_w", "restroom-sun", 21.4, ZF, D.door_back(badge="sun"), "door"),
        ("st_w", "station-side", 40.6, 17.6, wm(13.0, 15.0), "window"),
        ("st_n", "bay-1", 15.2, ZF, D.bay_door(), "door"),
        ("st_n", "bay-2", 44.8, ZF, D.bay_door(), "door"),
        ("sh_s", "shop-left", 8.6, 16.4, wa(7.2, 16.6, False), "window"),
        ("sh_s", "shop-door", 24.0, ZF, D.door_shop(), "door"),
        ("sh_s", "shop-right", 39.4, 16.4, wa(7.2, 16.6, False), "window"),
        ("sh_n", "store-1", 10.0, 17.6, wq(), "window"),
        ("sh_n", "store-door", 24.0, ZF, D.door_back(badge="slats"), "door"),
        ("sh_n", "store-2", 38.0, 17.6, wq(), "window"),
        ("cf_w", "cafe-west", 12.0, 16.2, wd(10.8, 16.4), "window"),
        ("cf_c", "cafe-door", FA["cf_c"].L / 2, ZF, D.door_sun(), "door"),
        ("cf_s", "cafe-front", 16.0, 16.2, wd(10.8, 16.4, 2, -1), "window"),
        ("cf_n", "kitchen-1", 10.0, 17.6, wq(), "window"),
        ("cf_n", "kitchen-door", 25.0, ZF, D.door_back(9.2, 22.0, "slats"), "door"),
        ("cf_n", "kitchen-2", 40.0, 17.6, wq(), "window"),
    ]
    for k in range(3):
        out.append(("cf_e", f"cafe-east-{k + 1}", L / 2 + (k - 1) * 32.0, 16.2, wd(12.8, 16.4, 2, 1 if k % 2 else -1), "window"))
    return out


WINS = _windows()
_B = {"tower": (TOWER, {"s": 0, "w": 3}), "st": (STATION, {"s": 0, "e": 1, "n": 2, "w": 3}), "sh": (SHOP, {"s": 0, "n": 2}),
      "cf": (CAFE, {"w": 4, "c": 0, "s": 1, "e": 2, "n": 3})}


def _openings():
    out = []
    for fk, name, u, v, sp, kind in WINS:
        b, e = _B[fk.split("_")[0]]
        e = e[fk.split("_")[1]]
        f = FA[fk]
        p = f.p0 + f.u * u
        g = Facade(b.pts[e], b.pts[(e + 1) % len(b.pts)])
        out.append(SimpleNamespace(name=name, kind=kind, block=b, edge=e, u=float((p - g.p0) @ g.u), v0=v - b.z0, spec=dict(cut=sp["cut"], landing=sp["seat"])))
    return out


OPENINGS = _openings()
PIL = [("cf_e", FA["cf_e"].L / 2 + (k - 1.5) * 32.0, "stalk") for k in range(4)] + \
      [("cf_s", 4.4, "stalk"), ("cf_s", 27.6, "stalk"), ("st_s", 29.0, "bolt"), ("st_s", 3.2, "bolt"), ("cf_n", 2.8, "stalk"), ("cf_n", 49.0, "stalk"), 
       ("sh_n", 2.7, "bolt"), ("sh_n", 45.3, "bolt"), ("st_e", 6.0, "bolt"), ("st_w", 51.9, "bolt")]


# ------------------------------------------------------------------ helpers
def _main(m):
    return max(m.decompose(), key=lambda c: c.volume())


def _notched(cs, k, bl=6.6, d=0.25, vj=0.42):
    """The brick outline at course ``k``: a notch at every upright joint, a third of a brick further along each course."""
    out = []
    for P in cs.to_polygons():
        n = len(P)
        for i in range(n):
            a, b = np.array(P[i], float), np.array(P[(i + 1) % n], float)
            L = np.linalg.norm(b - a)
            if L < 2.6:
                continue
            u = (b - a) / L
            nr = np.array([u[1], -u[0]])
            x = (bl * (k % 3) / 3.0 + 1.6) % bl
            while x < L - 1.0:
                if x > 1.0:
                    c = a + u * x
                    out.append(poly([c - u * vj / 2 - nr * d, c + u * vj / 2 - nr * d, c + u * vj / 2 + nr, c - u * vj / 2 + nr]))
                x += bl
    return cs - cs_union(out) if out else cs


def _brick(cs, inner, z0, z1):
    """An upright wall of thin brick between two levels."""
    n = int(round(z1 - z0))
    N = [_notched(cs, k) - inner for k in range(3)]
    R = cs.offset(-0.25, MIT, 4.0) - inner
    out = []
    for k in range(int(math.ceil(z1 - z0 - 1e-6))):
        a, b = z0 + k, min(z0 + k + 1.0, z1)
        last = b >= z1 - 1e-6
        out.append(slab(N[k % 3], a - (0.0 if k == 0 else 0.01), b if last else b - 0.2))
        if not last:
            out.append(slab(R, b - 0.21, b))
    return union(out)


def _brick_taper(section, z0, z1, inner=None, down=False):
    """The same with an outline that changes from course to course: ``section(z)``. ``down``: the joint is under each course."""
    out = []
    n = int(math.ceil(z1 - z0 - 1e-6))
    for k in range(n):
        a, b = z0 + k, min(z0 + k + 1.0, z1)
        cs = section(a)
        q = _notched(cs, k)
        r = cs.offset(-0.25, MIT, 4.0)
        if inner is not None:
            i = inner(a)
            q, r = q - i, r - i
        last = b >= z1 - 1e-6
        if down:
            out.append(slab(q, a + (0.0 if k == 0 else 0.2) - 0.0, b + (0.0 if last else 0.01)))
            if k:
                out.append(slab(r, a - 0.01, a + 0.21))
        else:
            out.append(slab(q, a - (0.0 if k == 0 else 0.01), b if last else b - 0.2))
            if not last:
                out.append(slab(r, b - 0.21, b + 0.005))
    return union(out)


def _pegs(pts, z, w=1.4, L=4.0, h=1.2):
    """Pegs at (x, y, along x?) on a level and the sockets for them."""
    p, s = [], []
    for (x, y, ax) in pts:
        a, b = (L, w) if ax else (w, L)
        p.append(box([x - a / 2, y - b / 2, z - 0.05], [x + a / 2, y + b / 2, z + h]))
        s.append(box([x - a / 2 - 0.18, y - b / 2 - 0.18, z - 1.0], [x + a / 2 + 0.18, y + b / 2 + 0.18, z + h + 0.2]))
    return union(p), union(s)


def _bycolour(m, z, a, b):
    hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z + 0.004)
    return [(a, lo), (b, hi)]


class Range:
    """The parts, built once and shared by the kit."""

    def __init__(self, kit):
        self.kit, self.t0 = kit, time.time()
        self.cuts = {}

    def say(self, *a):
        print(*a, round(time.time() - self.t0, 1), flush=True)

    def flat(self, name, A, m, h, c0, c1, group, back=None):
        """A plate printed on its back in two colours: ``m`` in the face's own frame, its back at w = 0, the change ``h`` up."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], h + 0.004)
        if back is not None:                                    # lines cut in the back, for the side seen from the roof
            lo = lo - ext(back, -0.1, 0.4)
            m = lo + hi
        w = m.transform(A)
        return self.kit.add(name, c0, w, P=inv34(A), group=group, change=(h, c1), render=[(c0, lo.transform(A)), (c1, hi.transform(A))])

    def frieze(self, name, f, u0, u1, v0, h, band, group="cornice", depth=1.0, pitch=None):
        """A frieze strip on face ``f`` and the shallow bed for it (returned, in the world)."""
        L = u1 - u0 - 0.3
        rel = band(L, h - 0.3) if pitch is None else band(L, h - 0.3, pitch)
        m = D.strip(L, h - 0.3, rel).translate([u0 + 0.15, v0 + 0.15, 0.0])
        A = Facade(f.p0 - f.n * depth, f.p1 - f.n * depth).A
        self.flat(name, A, m, 1.4, "Tile", "Sun", group)
        return f.place(ext(rect(u0, v0, u1, v0 + h), -depth, 5.0))

    # -------------------------------------------------------------- the walls and what is in them
    def walls(self):
        kit = self.kit
        cuts, seats = [], []
        for fk, name, u, v, sp, kind in WINS:
            f = FA[fk]
            b = sp["seat"].bounds()
            assert b[0] + u > 0.25 and b[2] + u < f.L - 0.25, (name, "off its wall", b[0] + u, f.L - b[2] - u)
            assert b[3] + v < S1 - 0.1, (name, "too high", b[3] + v)
            A = f.A @ np.vstack([np.c_[np.eye(3), [u, v, 0]], [0, 0, 0, 1]])
            col = "Windows_Leaves" if kind == "door" else "Windows_Doors"
            zones = [("Glass", sp["glass"]), (col, sp["sash"]), ("Windows_Doors", sp["frame"])]
            if kind == "door":
                hi, lo = sp["insert"].split_by_plane([0.0, 0.0, 1.0], -D.PL + 1.404)
                zones = [("Windows_Leaves", lo), ("Windows_Doors", hi)]
            kit.add(("DOOR-" if kind == "door" else "WIN-") + name, col, sp["insert"].transform(A), P=inv34(A), group="inserts",
                    change=(sp["change"], "Windows_Doors") if sp["change"] else None, render=[(c, m.transform(A)) for c, m in zones if not m.is_empty()])
            cuts.append(ext(sp["cut"], -9.0, 3.0).transform(A))
            seats.append(ext(sp["seat"].offset(0.15, MIT, 4.0) + (rect(b[0], b[1], b[2], ZD - v + 1.5) if kind == "door" else CS()), 0.0, 6.0).transform(A))
        self.cut, self.seat = union(cuts), union(seats)

        pil = []
        for i, (fk, u, st) in enumerate(PIL):
            f = FA[fk]
            w, h = 4.0, S1 - ZD - 0.2
            if st == "bolt":
                rel = cs_union([D.line([(0.6, 1.4 + 3.6 * k), (w - 0.6, 3.2 + 3.6 * k), (0.6, 5.0 + 3.6 * k)], 1.0, False) for k in range(6)]) + \
                    rect(0, 0, w, 0.7) + rect(0, h - 0.7, w, h)
            else:
                rel = rect(w / 2 - 0.4, 0, w / 2 + 0.4, h - 3.0) + rect(0, 0, w, 0.7) + D.agave((w / 2, h - 4.8), 4.2, 3, w=1.2, a0=50, a1=130, droop=0.1) + \
                    cs_union([D.leaf((w / 2, 1.6 + 3.1 * k), 90 - s * 34, 3.4, 1.1, bend=s * 0.12) for k in range(6) for s in (-1, 1)])
            m = D.strip(w, h, rel).translate([u - w / 2, ZD + 0.1, 0.0])
            A = Facade(f.p0 - f.n * 0.8, f.p1 - f.n * 0.8).A
            self.flat(f"PILASTER-{i + 1:02d}", A, m, 1.4, "Tile", "Sun", "walls")
            pil.append(f.place(ext(rect(u - w / 2 - 0.15, ZD - 1.0, u + w / 2 + 0.15, S1 + 1.0), -0.8, 5.0)))

        # the tile base
        ring = OUT.offset(0.8, MIT, 4.0)
        lipi = OUT.offset(-T - 1.7, MIT, 4.0)
        m = slab(ring - lipi, 3.0, ZD - 2.0) + slab(OUT.offset(1.1, MIT, 4.0) - lipi, ZD - 2.01, ZD - 1.6) + slab(OUT.offset(1.5, MIT, 4.0) - lipi, ZD - 1.61, ZD - 0.4) + \
            slab(OUT.offset(1.1, MIT, 4.0) - lipi, ZD - 0.41, ZD) + slab((OUT.offset(-T - 0.15, MIT, 4.0) - lipi) - DIV.offset(0.2, MIT, 4.0), ZD - 0.01, ZD + 1.8)
        gr, bump = [], []
        doors = {fk: [(u + sp["seat"].bounds()[0] - 0.6, u + sp["seat"].bounds()[2] + 0.6) for k_, _, u, _, sp, kind in WINS if k_ == fk and kind == "door"] for fk in FA}
        for fk, f in FA.items():
            n, q = D._fit(f.L, 3.2)
            z0, z1 = G + 0.2, ZD - 2.0
            r = (z1 - z0) / 2
            lines = [rect(0.4, z0 + r - 0.2, f.L - 0.4, z0 + r + 0.2)] + [rect(q * k - 0.22, z0, q * k + 0.22, z1) for k in range(1, n)]
            keep = []
            for k in range(3, n - 3, 6):                       # every sixth pair of tiles is one square with a half sun in it
                c = q * (k + 0.5)
                if any(c + 3.4 > a_ and c - 3.4 < b_ for a_, b_ in doors[fk]):
                    continue
                keep.append(rect(c - q * 1.0 + 0.0, z0, c + q * 1.0, z1))
                d_, r_ = D.halfsun((c, z0 + 0.7), 3.1, 5, core=0.42, w=0.7)
                bump.append(f.place(ext(d_ + r_, 0.7, 1.3)))
                lines += [rect(c - q - 0.22, z0, c - q + 0.22, z1), rect(c + q - 0.22, z0, c + q + 0.22, z1)]
            keep = cs_union(keep) if keep else CS()
            gr.append(f.place(ext(cs_union(lines) - keep.offset(-0.22, MIT, 4.0), 0.5, 3.0)))
        m = (m - union(gr)) + (union(bump) ^ slab(OUT.offset(3.0, MIT, 4.0), G, ZD - 2.0))
        m = _main(m - (union([self.cut, self.seat]) ^ box([0, 0, ZF], [300, 300, 60])))
        h = ZD - 2.0 - 3.0
        self.base = kit.add("BASE-tile", "Tile", m, group="foundation", change=(round(h, 1), "Sun"), render=_bycolour(m, 3.0 + h, "Tile", "Sun"))
        self.say("tile base")

        # the brick ring
        w = _brick(OUT, WALLIN, ZD, S1) + slab(DIV, ZD, S1)
        w = w - self.cut - union(pil)
        q = []
        for fk, f in FA.items():
            n = max(1, int(f.L // 34))
            q += [(*(f.p0 + f.u * (f.L * (k + 0.5) / n) - f.n * 1.5), abs(f.u[0]) > 0.5) for k in range(n) if fk != "cf_c"]
        pg, so = _pegs(q, S1)
        kit.add("WALLS", "Brick", _main(w + pg), group="walls")
        self.say("walls")

        # the belt of beam ends
        z = S1
        inn = OUT.offset(-T - 2.2, MIT, 4.0)
        cross = DIV.offset(2.4, MIT, 4.0) ^ OUT
        b = slab((OUT.offset(0.4, MIT, 4.0) - inn) + cross, z, z + 0.6) + slab((OUT.offset(0.9, MIT, 4.0) - inn) + cross, z + 0.59, z + 1.2) + \
            slab((OUT.offset(1.3, MIT, 4.0) - inn) + cross, z + 1.19, ZB)
        ends = []
        for f in FA.values():
            n, p = D._fit(f.L, 4.6)
            for k in range(n):
                u = p * (k + 0.5)
                ends.append(M.hull_points([f.world(u + s * 1.0, v, w_) for s in (-1, 1) for v, w_ in ((z + 0.8, 0.5), (z + 2.2, 1.9), (ZB, 1.9), (ZB, 0.5))]))
                ends.append(f.place(ext(rect(u - 0.5, z + 2.4, u + 0.5, ZB), 1.8, 2.3)))
        b = b + union(ends)
        pts = []
        for fk in ("st_s", "st_n", "st_w", "st_e"):
            f = FA[fk]
            pts += [(*(f.p0 + f.u * (f.L * t) - f.n * 1.5), abs(f.u[0]) > 0.5, "st") for t in ((0.5,) if f.L < 40 else (0.2, 0.8))]
        for fk in ("sh_s", "sh_n", "cf_w", "cf_s", "cf_e", "cf_n"):
            f = FA[fk]
            pts += [(*(f.p0 + f.u * (f.L * t) - f.n * 1.5), abs(f.u[0]) > 0.5, "x") for t in ((0.5,) if f.L < 40 else (0.22, 0.78))]
        tw = [(TX - 8, TY - TB + 1.5, True, "t"), (TX + 8, TY - TB + 1.5, True, "t"), (TX - 8, TY + TB - 1.5, True, "t"), (TX + 8, TY + TB - 1.5, True, "t")]
        pt, self.psock = _pegs([p_[:3] for p_ in pts + tw], ZB)
        kit.add("BELT", "Trim", _main(b - so + pt), group="cornice")
        self.say("belt")

    # -------------------------------------------------------------- the parapets, their friezes and copings, the roofs
    def parapets(self):
        kit = self.kit
        tw = rect(TX - TH, TY - TH, TX + TH, TY + TH)
        out = {"station": (poly(SP) - tw.offset(0.15, MIT, 4.0), ZS), "shop": (rect(SX1 + 0.1, HY0, HX1 - 0.1, HY1), ZH), "cafe": (poly(CP), ZC)}
        W = 15.0                                                # the pylon's width
        fc = FA["cf_c"]
        pyl = fc.place(ext(rect(fc.L / 2 - W / 2 - 0.12, 0, fc.L / 2 + W / 2 + 0.12, 60.0), -8.12, 5.0).rotate([0, 0, 0]))
        beds = {"station": [], "shop": [], "cafe": []}
        fr = self.frieze
        beds["station"] += [fr("FRIEZE-station-front", FA["st_s"], CA[2] - (TX + TH) + 0.6, FA["st_s"].L - 2.0, ZB + 1.6, 6.0, D.steps_band),
                            fr("FRIEZE-station-side", FA["st_w"], 2.0, SY1 - CB[3] - 0.6, ZB + 1.6, 6.0, D.steps_band),
                            fr("FRIEZE-station-back", FA["st_n"], 2.0, 58.0, ZB + 1.6, 6.0, D.steps_band)]
        beds["shop"].append(fr("FRIEZE-shop-back", FA["sh_n"], 2.0, 46.0, ZB + 1.4, 4.6, D.bolt_band, pitch=5.2))
        for a, k in (("front", "cf_s"), ("east", "cf_e"), ("back", "cf_n"), ("west", "cf_w")):
            beds["cafe"].append(fr("FRIEZE-cafe-" + a, FA[k], 2.0, FA[k].L - 2.0, ZB + 1.2, 5.6, D.agave_band))
        for k, (cs, zt) in out.items():
            inn = cs.offset(-T, MIT, 4.0)
            m = _brick(cs, inn, ZB, zt) - union(beds[k]) - self.psock
            cop = slab(cs.offset(0.4, MIT, 4.0) - inn.offset(-0.3, MIT, 4.0), zt, zt + 0.6) + slab(cs.offset(0.9, MIT, 4.0) - inn.offset(-0.5, MIT, 4.0), zt + 0.59, zt + 1.4) + \
                slab(cs.offset(0.4, MIT, 4.0) - inn.offset(-0.2, MIT, 4.0), zt + 1.39, zt + 1.8)
            cor = []
            for (x, y) in cs.to_polygons()[0]:
                if k == "station" and x < TX + TH + 2 and y < TY + TH + 2:
                    continue
                for (h_, r) in ((1.4, 7.0), (2.6, 4.4)):
                    cor.append(slab(rect(x - r, y - r, x + r, y + r) ^ (cs.offset(0.6, MIT, 4.0) - inn.offset(-0.3, MIT, 4.0)), zt + 1.0, zt + 1.4 + h_))
            cop = cop + union(cor)
            if k == "cafe":
                m, cop = m - pyl, cop - pyl
            if k == "shop":                                     # the coping stops behind the sunrise, and does not lap over its neighbours
                cop = (cop ^ box([SX1 + 1.15, 0, 0], [HX1 - 1.0, 300, 99])) - box([(SX1 + HX1) / 2 - 17.15, 0, 0], [(SX1 + HX1) / 2 + 17.15, HY0 + 0.02, 99])
            if k == "station":
                cop = cop - slab(rect(TX - TH - 3, TY - TH - 3, TX + TH, TY + TH), 0, 99) - slab(rect(CB[0], CB[1], CB[2], CB[3] + 0.8) + rect(CA[0], CA[1], CA[2] + 0.8, CA[3]), 0, ZK + 1.9)
            kit.add("PARAPET-" + k, "Brick", _main(m), group="cornice")
            kit.add("COPING-" + k, "Trim", _main(cop), group="roof", P=None)
            # the roof: tarred sheets with their seams, on the belt's ledge
            r = inn.offset(-0.2, MIT, 4.0)
            b = r.bounds()
            z0 = ZB
            seam = cs_union([rect(b[0], y - 0.35, b[2], y + 0.35) for y in np.arange(b[1] + 9, b[3] - 3, 11.0)]) ^ r
            deck = slab(r, z0, z0 + 1.6) + slab(seam, z0 + 1.59, z0 + 2.0)
            if k == "station":
                deck = deck + box([118, 152, z0 + 1], [130, 164, z0 + 4.2]) + box([117.2, 151.2, z0 + 4.1], [130.8, 164.8, z0 + 5.2]) + self.vent(100, 172, z0 + 1.5) + self.vent(128, 120, z0 + 1.5)
            if k == "shop":
                deck = deck + self.vent(156, 160, z0 + 1.5) + union([M.hull_points([(166 + a_, 134 + b_, z) for a_, b_, z in ((-6, -9, z0 + 1), (6, -9, z0 + 1), (-6, 9, z0 + 1), (6, 9, z0 + 1), (-6, -9, z0 + 3.4), (6, -9, z0 + 3.4), (-6, 9, z0 + 6), (6, 9, z0 + 6))]) -
                                                                     union([box([160.8 + 4 * j, 125.8, z0 + 2], [163.9 + 4 * j, 142.2, z0 + 9]).translate([0, 0, 0]) ^ M.hull_points([(166 + a_, 134 + b_, z) for a_, b_, z in ((-7, -8, z0 + 3.13), (7, -8, z0 + 3.13), (-7, 8, z0 + 5.4), (7, 8, z0 + 5.4), (-7, -8, z0 + 9), (7, -8, z0 + 9), (-7, 8, z0 + 9), (7, 8, z0 + 9))]) for j in range(3)])])
            if k == "cafe":
                deck = deck + box([198, 156, z0 + 1], [212, 168, z0 + 2.6]) + self.vent(226, 100, z0 + 1.5)
                deck = deck - box([225.8, 151.8, z0 + 0.6], [234.2, 160.2, z0 + 9])
            d = _main(deck - self.psock - slab(poly(TP).offset(0.2, MIT, 4.0), 0, 99) - (pyl if k == "cafe" else M()))
            kit.add("ROOF-" + k, "Roof", d, group="roof")
        c0 = (230.0, 156.0)
        kit.add("CHIMNEY", "Brick", _brick(rect(c0[0] - 4, c0[1] - 4, c0[0] + 4, c0[1] + 4), CS(), ZB + 0.6, 62.0), group="roof")
        cap = slab(rect(-4.5, -4.5, 4.5, 4.5), 0, 0.6) + slab(rect(-5.0, -5.0, 5.0, 5.0), 0.59, 2.0) + slab(rect(-4.2, -4.2, 4.2, 4.2), 1.9, 3.4) + slab(rect(-3.0, -3.0, 3.0, 3.0) - rect(-1.8, -1.8, 1.8, 1.8), 3.3, 6.0)
        cap = cap - union([f_.place(ext(cs_union([rect(1.2 + 2.2 * j, 2.2, 2.2 + 2.2 * j, 3.2) for j in range(3)]), -0.4, 1)) for f_ in facades(rect(-4.2, -4.2, 4.2, 4.2))])
        kit.add("CHIMNEY-cap", "Trim", cap.translate([c0[0], c0[1], 62.0]), group="roof")
        co = box([-6.4, -5.4, 0], [6.4, 5.4, 9.0]) + box([-6.9, -5.9, 8.0], [6.9, 5.9, 9.4]) + M.cylinder(1.6, 3.4, 3.0, 24).translate([0, 0, 9.3])
        for f_ in facades(rect(-6.4, -5.4, 6.4, 5.4)):
            co = co - f_.place(ext(cs_union([rect(1.2, 1.4 + 1.2 * j, f_.L - 1.2, 2.0 + 1.2 * j) for j in range(5)]), -0.5, 1))
        kit.add("COOLER", "Trim", co.translate([205.0, 162.0, ZB + 2.6]), group="roof")
        # the sunrise over the shop
        f = FA["sh_s"]
        z = D.ziggurat(34.0, 22.0, 5, 2.9)
        d_, r_ = D.halfsun((0, 1.6), 17.5, 13, core=0.34, w=1.0)
        inner = z.offset(-1.0, MIT, 4.0)
        edge = z - z.offset(-0.9, MIT, 4.0)
        rel = ((d_ - (circle((0, 1.6), 3.9, 40) - circle((0, 1.6), 3.1, 40))) + (r_ ^ inner)) ^ inner
        m = ext(z, 0, 1.4) + ext(D.open_(rel + edge + rect(-17, 0, 17, 0.9), 0.2) ^ z, 1.35, 2.4)
        A = f.A @ np.vstack([np.c_[np.eye(3), [f.L / 2, ZB + 0.02, 0.0]], [0, 0, 0, 1]])
        self.flat("SUNRISE", A, m, 1.4, "Tile", "Sun", "cornice", back=((z.offset(-1.4, MIT, 4.0) - z.offset(-2.2, MIT, 4.0)) + (r_ ^ z.offset(-3.0, MIT, 4.0))) ^ rect(-30, 8.0, 30, 40))
        self.say("parapets and roofs")

        # the cafe's pylon and its sign
        c = fc.L / 2
        steps = [(W, 8.0, ZB, 60.0), (W - 3.0, 6.8, 60.0, 78.0), (W - 6.0, 5.6, 78.0, 88.0)]
        A = fc.A @ np.vstack([np.c_[np.eye(3), [c, 0, 0]], [0, 0, 0, 1]])
        toW = np.array([[fc.u[0], fc.n[0], 0, (fc.p0 + fc.u * c)[0]], [fc.u[1], fc.n[1], 0, (fc.p0 + fc.u * c)[1]], [0, 0, 1.0, 0]])      # (u, w, z) to the world
        body = union([_brick(rect(-w / 2, -d, w / 2, 0.0), CS(), a, b) for w, d, a, b in steps])
        sg = rect(-4.6, 50.6, 4.6, 86.6)
        body = body - ext(sg.offset(0.15, MIT, 4.0), -0.8, 3).transform(np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]]))
        body = body - box([-3.2, -6.0, 0], [3.2, -2.6, ZB + 2.2])
        caps = [(W, 8.0, 60.0), (W - 3.0, 6.8, 78.0), (W - 6.0, 5.6, 88.0)]
        kit.add("PYLON-cafe", "Brick", _main(body).transform(toW), group="top", P=None)
        ht = D.text_down("CAFE", 7.4, 8.7, wide=1.12)
        m = ext(sg, 0, 1.4) + ext(D.open_((sg - sg.offset(-0.8, MIT, 4.0)) + ht.translate((0, 85.0)), 0.15) ^ sg, 1.35, 2.2)
        B = Facade(fc.p0 - fc.n * 0.8, fc.p1 - fc.n * 0.8).A @ np.vstack([np.c_[np.eye(3), [c, 0, 0]], [0, 0, 0, 1]])
        self.flat("SIGN-cafe", B, m, 1.4, "Tile", "Trim", "top")
        # its three copings: a cap on each step, open in front for the sign
        notch = rect(-4.9, -1.0, 4.9, 9.0)
        for j, (w, d, zt) in enumerate(caps):
            up = steps[j + 1] if j + 1 < 3 else None
            r = rect(-w / 2, -d, w / 2, 0.0)
            hole = rect(-up[0] / 2 - 0.12, -up[1] - 0.12, up[0] / 2 + 0.12, 9.0) if up else CS()
            q = slab(r.offset(0.5, MIT, 4.0) - hole, zt, zt + 0.6) + slab(r.offset(0.9, MIT, 4.0) - hole, zt + 0.59, zt + 1.6)
            if up is None:
                q = q + slab(rect(-w / 2 + 1.2, -d + 1.0, w / 2 - 1.2, -0.8), zt + 1.5, zt + 3.0) + slab(rect(-w / 2 + 2.6, -d + 1.8, w / 2 - 2.6, -1.6), zt + 2.9, zt + 4.6)
                kit.add("PYLON-cap", "Trim", q.transform(toW), group="top")
            else:
                for s, p_ in zip("lr", sorted(q.decompose(), key=lambda t: t.bounding_box()[0])):
                    kit.add(f"PYLON-shoulder-{j + 1}{s}", "Trim", p_.transform(toW), group="top")
        self.say("pylon")

    @staticmethod
    def vent(x, y, z):
        return union([M.cylinder(4.0, 1.8, 1.8, 20), M.cylinder(1.4, 1.8, 3.0, 20).translate([0, 0, 3.9]), M.cylinder(1.6, 3.0, 1.0, 20).translate([0, 0, 5.2])]).translate([x, y, z])

    # -------------------------------------------------------------- the canopies
    def canopies(self):
        kit = self.kit
        pks = []
        cl = poly(SP).offset(0.1, MIT, 4.0) + rect(TX - TB - 0.15, TY - TB - 0.15, TX + TB + 0.15, TY + TB + 0.15)
        for name, R, piers, word, end in (("front", CA, [(86.6, 21.6), (121.4, 21.6)], "GAS", "s"), ("side", CB, [(15.6, 130.6), (15.6, 161.4)], "TIRES", "w")):
            cs = rect(*R) - cl
            m = slab(cs, ZB, ZK)
            P = [(R[0], R[1]), (R[2], R[1]), (R[2], R[3]), (R[0], R[3])]
            ed = {k: _f(P[i], P[(i + 1) % 4]) for i, k in enumerate("senw")}
            beds = []
            Lc = 27.0 if word == "GAS" else 36.0
            for k in "senw":
                f = ed[k]
                if name == "front" and k == "n" or name == "side" and k == "e":
                    continue
                if k == end:
                    a, b = f.L / 2 - Lc / 2, f.L / 2 + Lc / 2
                    beds.append(self.frieze(f"FASCIA-{name}-1", f, 2.0, a, ZB + 1.4, 5.6, D.bolt_band, "pavilion"))
                    beds.append(self.frieze(f"FASCIA-{name}-2", f, b, f.L - 2.0, ZB + 1.4, 5.6, D.bolt_band, "pavilion"))
                    # the stepped crest with its word, standing in the same bed
                    z = D.ziggurat(Lc - 0.3, 20.4, 3, Lc * 0.085) + rect(-Lc / 2 + 0.15, 0, Lc / 2 - 0.15, 5.3)
                    lh = 8.6
                    t, tw = D.text(word, lh, thin=0.9)
                    t = t.translate((-tw / 2, 4.6))
                    rel = (z - z.offset(-0.9, MIT, 4.0)) + t + rect(-Lc / 2 + 3, 2.2, Lc / 2 - 3, 3.0)
                    d_, r_ = D.halfsun((0, 14.6), 4.6, 7, core=0.40, w=0.7)
                    rel = rel + ((d_ + r_) ^ z)
                    q = ext(z, 0, 1.4) + ext(D.open_(rel, 0.15) ^ z, 1.35, 2.4)
                    A = Facade(f.p0 - f.n * 1.0, f.p1 - f.n * 1.0).A @ np.vstack([np.c_[np.eye(3), [f.L / 2, ZB + 1.55, 0]], [0, 0, 0, 1]])
                    self.flat("SIGN-" + word.lower(), A, q, 1.4, "Tile", "Trim", "pavilion", back=((z.offset(-1.4, MIT, 4.0) - z.offset(-2.2, MIT, 4.0)) + (D.halfsun((0, 7.2), 9.0, 9, core=0.4, w=0.8)[1] ^ z.offset(-3.0, MIT, 4.0))) ^ rect(-30, 7.6, 30, 40))
                    beds.append(f.place(ext(rect(a, ZB + 1.4, b, ZB + 12.0), -1.0, 5.0)))
                    self.crest = f.place(ext(rect(a - 0.2, ZB + 1.4, b + 0.2, 99.0), -1.0, 9.0))
                else:
                    lo, hi = 2.0, f.L - 2.0
                    if name == "front":
                        lo, hi = (lo, f.L - 3.6) if k == "e" else (3.6, hi)
                    else:
                        lo, hi = (3.6, hi) if k == "n" else (lo, f.L - 3.6)
                    beds.append(self.frieze(f"FASCIA-{name}-{k}", f, lo, hi, ZB + 1.4, 5.6, D.suns_band, "pavilion"))
            pier = []
            for (x, y) in piers:
                a, b = (11.0, 12.4) if name == "front" else (12.4, 11.0)

                def sec(z, x=x, y=y, a=a, b=b):
                    t = 1.0 - (z - 2.0) / (ZB - 2.0)
                    ha, hb = a / 2 - 1.5 * (1 - t), b / 2 - 1.5 * (1 - t)
                    return rect(x - ha, y - hb + 1.2, x + ha, y + hb - 1.2) + rect(x - ha + 1.2, y - hb, x + ha - 1.2, y + hb)
                pier.append(_brick_taper(sec, 2.4, ZB, down=True))
                pks.append(slab(sec(2.0).offset(0.2, MIT, 4.0), 2.2, 60.0))
                # the glazed collar round its foot
                o, i = sec(2.0).offset(1.9, MIT, 4.0), sec(2.0).offset(0.2, MIT, 4.0)
                zc = ZD - 2.0
                q = slab(o - i, 3.0, zc) + slab(o.offset(0.4, MIT, 4.0) - i, zc - 0.01, zc + 0.4) + slab(o.offset(0.7, MIT, 4.0) - i, zc + 0.39, zc + 1.4) + slab(o.offset(-0.2, MIT, 4.0) - i, zc + 1.39, ZD)
                pks.append(slab(o.offset(0.15, MIT, 4.0), 3.0, 60.0))
                g = []
                for e in facades(rect(*o.bounds())):
                    g += [e.place(ext(rect(u - 0.22, G + 0.2, u + 0.22, zc), -0.35, 1)) for u in np.linspace(0, e.L, 5)[1:-1]]
                    g += [e.place(ext(rect(0.4, (G + 0.2 + zc) / 2 - 0.2, e.L - 0.4, (G + 0.2 + zc) / 2 + 0.2), -0.35, 1))]
                q = _main(q - union(g))
                kit.add(f"COLLAR-{name}-{len(pier)}", "Tile", q, group="pavilion", change=(round(zc - 3.0, 1), "Sun"), render=_bycolour(q, zc, "Tile", "Sun"))
            slab_ = m - union(beds)
            brick = union(pier)
            whole = _main(slab_ + brick)
            kit.add(f"CANOPY-{name}", "Trim", whole, group="pavilion", P=print_flip(), change=(round(ZK - ZB, 1), "Brick"),
                    render=[("Trim", slab_), ("Brick", brick)])
            # the coping and the roof sheet
            inn = cs.offset(-2.6, MIT, 4.0)
            lim = slab(cs.offset(0.9, MIT, 4.0) - cl.offset(0.1, MIT, 4.0), 0, 99) - self.crest
            cop = slab(cs.offset(0.4, MIT, 4.0) - inn, ZK, ZK + 0.6) + slab(cs.offset(0.9, MIT, 4.0) - inn, ZK + 0.59, ZK + 1.4) + slab(cs.offset(0.3, MIT, 4.0) - inn, ZK + 1.39, ZK + 1.8)
            cor = []
            for (x, y) in P:
                if (name == "front" and y > 100) or (name == "side" and x > 78):
                    continue
                for h_, r in ((1.4, 6.4), (2.6, 4.0)):
                    cor.append(slab(rect(x - r, y - r, x + r, y + r) ^ (cs.offset(0.5, MIT, 4.0) - inn), ZK + 1.0, ZK + 1.4 + h_))
            kit.add(f"CANOPY-{name}-coping", "Trim", _main((cop + union(cor)) ^ lim), group="pavilion")
            r = inn.offset(-0.2, MIT, 4.0)
            b = r.bounds()
            st = [rect(b[0], y - 0.35, b[2], y + 0.35) for y in np.arange(b[1] + 9, b[3] - 3, 11.0)] if name == "front" else [rect(x - 0.35, b[1], x + 0.35, b[3]) for x in np.arange(b[0] + 9, b[2] - 3, 11.0)]
            kit.add(f"CANOPY-{name}-roof", "Roof", slab(r, ZK, ZK + 0.8) + slab(cs_union(st) ^ r, ZK + 0.79, ZK + 1.2), group="pavilion")
        self.pier_pockets = union(pks)
        self.say("canopies")

    # -------------------------------------------------------------- the tower
    def tower(self):
        kit = self.kit

        def at(cs):
            return cs.translate((TX, TY))
        sq = lambda r: rect(-r, -r, r, r)
        faces = [Facade((TX + r * (a[0] * c - a[1] * s), TY + r * (a[0] * s + a[1] * c)), (TX + r * (b[0] * c - b[1] * s), TY + r * (b[0] * s + b[1] * c)))
                 for r in (TB,) for a, b in (((-1, -1), (1, -1)),) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]      # south, east, north, west
        # the block over the station's corner, a half sun on each face
        m = _brick(at(sq(TB)), at(sq(TB - T)), ZB, Z1)
        for k, f in zip(("front", "right", "back", "left"), faces):
            z = D.ziggurat(19.0, 15.0, 4, 1.7) + rect(-9.5, 0, 9.5, 4)
            d_, r_ = D.halfsun((0, 1.4), 11.6, 11, core=0.36, w=0.85)
            inner = z.offset(-0.9, MIT, 4.0)
            rel = ((d_ + r_) ^ inner) + (z - z.offset(-0.8, MIT, 4.0)) + rect(-9.5, 0, 9.5, 1.0)
            q = ext(z, 0, 1.4) + ext(D.open_(rel, 0.2) ^ z, 1.35, 2.2)
            A = Facade(f.p0 - f.n * 0.8, f.p1 - f.n * 0.8).A @ np.vstack([np.c_[np.eye(3), [f.L / 2, 54.2, 0]], [0, 0, 0, 1]])
            self.flat("TOWER-sun-" + k, A, q, 1.4, "Tile", "Sun", "top")
            m = m - f.place(ext(z.offset(0.15, MIT, 4.0).translate((f.L / 2, 54.2)), -0.8, 5.0))
        pts = [(TX - 7, TY - TB + 1.5, True), (TX + 7, TY + TB - 1.5, True), (TX - TB + 1.5, TY + 7, False), (TX + TB - 1.5, TY - 7, False)]
        pg, so = _pegs(pts, Z1)
        kit.add("TOWER-1", "Brick", _main(m - self.psock + pg), group="top")

        def sec(h):
            return at(rect(-h, -h * 0.70, h, h * 0.70) + rect(-h * 0.70, -h, h * 0.70, h) + sq(h * 0.86))

        def hz(z):
            return H0 + (H1 - H0) * (z - Z2) / (Z4 - Z2)
        w = 4.0
        # the first belt: a tile stair up from the block to the shaft
        b = slab(at(sq(TB + 0.4)), Z1, Z1 + 0.6) + slab(at(sq(TB + 0.9)), Z1 + 0.59, Z1 + 1.2) + slab(at(sq(TB + 1.4)), Z1 + 1.19, Z2)
        for f in faces:
            for u in np.linspace(0, f.L, 8)[1:-1]:
                b = b + f.place(ext(rect(u - 1.0, Z1 + 2.0, u + 1.0, Z2), 1.0, 1.9)) + M.hull_points([f.world(u + s_, v, w_) for s_ in (-1, 1) for v, w_ in ((Z1 + 1.2, 1.0), (Z1 + 2.05, 1.9), (Z1 + 2.05, 1.0))])
        b = b - so + slab(at(sq(H0 - w - 0.2)), Z2 - 0.01, Z2 + 2.0)
        for f in faces:                                         # stepped corners standing on the belt
            pass
        kit.add("TOWER-belt", "Trim", _main(b), group="top")
        # the shaft in two lifts, a long panel let into each face across the joint
        slope = (H0 - H1) / (Z4 - Z2)
        c_ = 1.0 / math.hypot(1.0, slope)
        cutp = []
        za, zb = Z2 + 2.6, Z4 - 3.0
        L = (zb - za) / c_
        for k, f in zip(("front", "right", "back", "left"), faces):
            u, n = np.array([*f.u, 0.0]), np.array([*f.n, 0.0])
            up = np.array([*(-f.n * slope), 1.0]) * c_
            nn = np.array([*f.n, slope]) * c_
            org = np.array([TX, TY, za]) + n * (hz(za) - 1.0)
            A = np.c_[u, up, nn, org]
            hw0, hw1 = hz(za) * 0.70 - 1.5, hz(zb) * 0.70 - 0.9
            pan = poly([(-hw0, 0), (hw0, 0), (hw1, L), (-hw1, L)])
            edge = pan - pan.offset(-0.8, MIT, 4.0)
            if k in ("front", "left"):
                pitch, lh = (L - 2.4) / 7.0, (L - 2.4) / 7.0 - 1.7
                rel = [edge]
                for j, ch in enumerate("HALFWAY"):
                    v = L - 1.2 - 0.85 - j * pitch
                    hw = hw0 + (hw1 - hw0) * (v - lh / 2) / L - 1.5
                    q, ww = D._letter(ch, 0.27 * lh * 0.74 / (2 * hw) if ch != "I" else 0.3, 0.125)
                    s_ = 2 * hw / ww
                    rel.append(q.scale((s_, lh)).translate((-hw, v - lh)))
                rel, col = cs_union(rel), "Trim"
            else:
                rel = [edge, rect(-0.6, 0, 0.6, L - 9)]
                for j in range(9):
                    v = 2.0 + j * (L - 14) / 9
                    hw = hw0 + (hw1 - hw0) * v / L
                    rel += [D.leaf((0, v), 90 - s_ * 40, hw * 1.35, 2.0, bend=s_ * 0.16) for s_ in (-1, 1)]
                rel += [D.agave((0, L - 11.5), 7.4, 5, w=1.7, a0=48, a1=132, droop=0.1)]
                rel, col = cs_union(rel), "Sun"
            q = ext(pan, 0, 1.4) + ext(D.open_(rel, 0.15) ^ pan, 1.35, 2.2)
            self.flat("SIGN-tower-" + k if col == "Trim" else "TOWER-stalk-" + k, A, q, 1.4, "Tile", col, "top")
            cutp.append(ext(pan.offset(0.15, MIT, 4.0), 0.0, 6.0).transform(A))
        cutp = union(cutp)
        s1 = _brick_taper(lambda z: sec(hz(z)), Z2, Z3, inner=lambda z: at(sq(hz(Z2) - w)) if z < Z2 + 3 else at(sq(hz(z) - w)))
        hi_ = hz(Z3) - w
        s1 = s1 + union([slab(at(sq(hi_ + 0.6) - sq(hi_ - 0.2 * j)), Z3 - 1.8 + 0.2 * j, Z3 - 1.6 + 0.2 * j) for j in range(9)]) + slab(at(sq(hi_ - 0.2) - sq(hi_ - 1.7)), Z3 - 0.01, Z3 + 2.0)
        kit.add("TOWER-2", "Brick", _main(s1 - cutp), group="top")
        s2 = _brick_taper(lambda z: sec(hz(z)), Z3, Z4, inner=lambda z: at(sq(hz(max(z, Z3 + 0.0) if z > Z3 + 2.1 else Z3) - w)))
        s2 = s2 + slab(at(sq(H1 - 2.4)), Z4 - 3.0, Z4 + 1.6)
        kit.add("TOWER-3", "Brick", _main(s2 - cutp), group="top")
        # the crown: a corbelled tray, four half suns standing in it, a stepped lantern, the vane
        tr = [slab(at(rect(-r, -r * 0.8, r, r * 0.8) + rect(-r * 0.8, -r, r * 0.8, r)), a, b_) for r, a, b_ in
              ((8.3, Z4, Z4 + 1.6), (9.3, Z4 + 1.59, Z4 + 3.0), (10.4, Z4 + 2.99, Z4 + 4.4), (11.6, Z4 + 4.39, Z5))]
        bl = []
        for f in faces:                                         # small stepped corbels under the lip
            g_ = Facade((TX + f.n[0] * 8.2 - f.u[0] * 8, TY + f.n[1] * 8.2 - f.u[1] * 8), (TX + f.n[0] * 8.2 + f.u[0] * 8, TY + f.n[1] * 8.2 + f.u[1] * 8))
            for u in (3.2, 8.0, 12.8):
                bl += [g_.place(ext(rect(u - 1.0, a, u + 1.0, Z5 - 1.0), -0.5, d)) for a, d in ((Z4 + 0.4, 0.9), (Z4 + 2.0, 1.9), (Z4 + 3.6, 3.0))]
        tray = union(tr + bl) - slab(at(sq(H1 - 2.2)), Z4 - 1, Z4 + 1.8)
        fans = []
        for k, f in zip(("front", "right", "back", "left"), faces):
            d_, r_ = D.halfsun((0, 0.0), 8.4, 9, core=0.44, w=1.0)
            back = D.stepped_dome((0, 0.0), 7.4, 4) + D.open_(cs_union([D.ray((0, 0), a, 3.0, 11.6 if j % 2 == 0 else 9.6, 1.6, 2.2) for j, a in enumerate(np.linspace(0.30, math.pi - 0.30, 9))]), 0.3)
            back = (back ^ rect(-8.3, 0, 8.3, 20)) + rect(-4.0, -2.4, 4.0, 0.1)
            rays = cs_union([D.ray((0, 0), a, 4.6, 11.0 if j % 2 == 0 else 9.0, 0.7, 1.2) for j, a in enumerate(np.linspace(0.30, math.pi - 0.30, 9))])
            q = ext(back, 0, 1.4) + ext((rays ^ back.offset(-0.2, MIT, 4.0)) ^ rect(-9, 0.3, 9, 20), 1.35, 2.0) + ext(circle((0, 0), 3.7, 40) ^ rect(-9, 0.3, 9, 20), 1.35, 2.6) - \
                ext((circle((0, 0), 2.5, 32) - circle((0, 0), 1.8, 32)) ^ rect(-9, 0.9, 9, 20), 2.2, 3.0)
            o = np.array([TX, TY]) + f.n * 8.6
            A = np.c_[[*f.u, 0], [0, 0, 1.0], [*f.n, 0], [*o, Z5]]
            fans.append(ext(rect(-4.15, -2.6, 4.15, 0.5), -0.12, 1.52).transform(A))
            kit.add("CROWN-sun-" + k, "Sun", q.transform(A), P=inv34(A), group="top")
        tray = tray - union(fans) - slab(at(sq(2.2)), Z5 - 1.6, Z5 + 1)
        kit.add("CROWN-tray", "Trim", _main(tray), P=print_flip(), group="top")
        st = [(6.6, 0.0, 5.0), (5.6, 5.0, 10.0), (4.5, 10.0, 14.4), (3.3, 14.4, 18.0)]
        lan = [slab(at(rect(-r, -r * 0.78, r, r * 0.78) + rect(-r * 0.78, -r, r * 0.78, r)), Z5 + a - (0.01 if a else 0), Z5 + b_) for r, a, b_ in st]
        lan = union(lan)
        for f in faces:
            for r, a, b_ in st[:3]:
                o = np.array([TX, TY]) + f.n * r
                g_ = Facade(o - f.u * 5, o + f.u * 5)
                lan = lan - g_.place(ext(cs_union([rect(5 + e - 0.45, Z5 + a + 0.8, 5 + e + 0.45, Z5 + b_ - 1.0) for e in ((-2.4, -0.8, 0.8, 2.4) if r > 6 else (-1.5, 0.0, 1.5))]), -0.5, 2))
        lan = lan + slab(at(sq(2.0)), Z5 - 1.4, Z5 + 0.1)
        lan = lan - slab(at(rect(-2.65, -0.95, 2.65, 0.95).rotate(-45)), Z5 + 13.0, Z5 + 20)
        lan = lan - slab(at(sq(9)), Z5 - 5, Z5)                 # (the lantern stands flat; the tray's socket takes a loose glue drop)
        hi, lo = _main(lan).split_by_plane([0.0, 0.0, 1.0], Z5 + 14.4)
        kit.add("CROWN-lantern", "Tile", lo, group="top")
        kit.add("CROWN-lantern-cap", "Trim", hi + slab(at(sq(3.7)) - at(rect(-2.65, -0.95, 2.65, 0.95).rotate(-45)), Z5 + 15.4, Z5 + 16.4), group="top")
        zt = Z5 + 18.0
        d_, r_ = D.halfsun((0, 7.0), 7.6, 7, core=0.42, w=1.5)
        van = rect(-2.4, -4.8, 2.4, 0) + poly([(-2.4, 0), (2.4, 0), (1.5, 3.6), (-1.5, 3.6)]) + rect(-9.0, 3.4, 9.0, 5.4) + poly([(12.6, 4.4), (8.0, 1.6), (8.0, 7.2)]) + poly([(-12.6, 4.4), (-8.0, 1.6), (-8.0, 7.2)]) + \
            (circle((0, 5.0), 3.4, 40) ^ rect(-9, 5, 9, 20)) + cs_union([D.ray((0, 5.0), a, 2.0, 8.4 if j % 2 == 0 else 6.6, 0.9, 2.1) for j, a in enumerate(np.linspace(0.50, math.pi - 0.50, 7))])
        a45 = math.radians(-45)                                 # the arrow points along both roads at once
        u, n = np.array([math.cos(a45), math.sin(a45), 0]), np.array([math.sin(a45), -math.cos(a45), 0])
        A = np.c_[u, [0, 0, 1.0], n, [TX - 0.8 * n[0], TY - 0.8 * n[1], zt]]
        kit.add("VANE", "Vane", (ext(van, 0, 1.6) + ext(circle((0, 5.0), 2.6, 32) ^ rect(-9, 5.4, 9, 20), 1.55, 2.2)).transform(A), P=inv34(A), group="top")
        self.say("tower")


def facades(cs):
    P = cs.to_polygons()[0]
    return [Facade(P[i], P[(i + 1) % len(P)]) for i in range(len(P))]


# ------------------------------------------------------------------ the forecourt
GROUND = [(0, 0), (136, 0), (136, 11), (152, 11), (152, 22), (168, 22), (168, 33), (184, 33), (184, 44), (248, 44), (248, 194), (190, 194), (190, 198), (64, 198), (64, 188), (44, 188),
          (44, 176), (0, 176)]
BED_A = [(3, 3), (62, 3), (62, 12), (52, 12), (52, 21), (42, 21), (42, 31), (31, 31), (31, 42), (21, 42), (21, 52), (12, 52), (12, 62), (3, 62)]
BED_B = [(188, 47), (245, 47), (245, 62), (232, 62), (232, 57), (212, 57), (212, 53), (188, 53)]


def _site(h):
    kit = h.kit
    ground = poly(GROUND)
    beds = [("corner", poly(BED_A)), ("cafe", poly(BED_B))]
    foot = OUT.offset(0.95, MIT, 4.0)
    items = []                                                  # (name, colour, solid, options): what stands on the paving
    # -- the beds: sand inside a kerb
    pots = {"corner": [], "cafe": []}
    plants = []

    def plant(bed, name, colour, m, x, y, r, change=None, foot_=True):
        z0 = G - 0.4                                            # it stands in the sand's own socket
        m = ((m + M.cylinder(1.6, r, r * 0.86, 28)) ^ box([-20, -20, 0], [20, 20, 60])).translate([x, y, z0])
        pots[bed].append(slab(circle((x, y), r + 0.18, 28), z0, 30) + slab((m ^ box([-9, -9, 0], [300, 300, G + 2.6])).project().offset(0.25, RND, 2.0, 12), z0, 30))
        plants.append((name, colour, m, change, foot_))
    plant("corner", "SAGUARO-1", "Cactus", D.saguaro(0, 0, 33.0, 2.3, ((11, 10, 5.2, 11.0), (15.5, 190, 5.0, 8.0)), 0), 12.5, 34, 4.2)
    plant("corner", "SAGUARO-2", "Cactus", D.saguaro(0, 0, 21.0, 1.9, ((8.0, 60, 4.4, 6.5),), 0), 9.0, 49, 3.4)
    plant("corner", "AGAVE-1", "Agave", D.agave_plant(0, 0, 6.4, 7.0, 10, stalk=25.0), 25.0, 29.0, 3.4)
    plant("corner", "AGAVE-2", "Agave", D.agave_plant(0, 0, 5.4, 6.0, 9, 14), 46.0, 13.0, 2.8)
    plant("corner", "AGAVE-3", "Agave", D.agave_plant(0, 0, 4.4, 5.0, 8, 30), 57.0, 7.6, 2.4)
    plant("corner", "PEAR-1", "Cactus", D.prickly_pear(0, 0, 1.0, 25), 35.0, 22.6, 3.4)
    plant("corner", "PEAR-2", "Cactus", D.prickly_pear(0, 0, 0.8, -40), 8.0, 58.0, 2.8)
    plant("cafe", "AGAVE-4", "Agave", D.agave_plant(0, 0, 5.2, 5.8, 9, 0, stalk=17.0), 238.0, 54.5, 2.8)
    plant("cafe", "AGAVE-5", "Agave", D.agave_plant(0, 0, 3.6, 4.6, 8, 20), 194.0, 50.0, 2.2)
    plant("cafe", "PEAR-3", "Cactus", D.prickly_pear(0, 0, 0.9, 10), 217.0, 52.0, 3.0)
    for i, (b, x, y, r) in enumerate((("corner", 18.0, 42.0 - 5.0, 2.4), ("corner", 42.0, 7.6, 2.8), ("corner", 30.6, 13.0, 2.2), ("cafe", 227.5, 52.0, 2.4), ("cafe", 205.0, 50.0, 2.0))):
        plant(b, f"BARREL-{i + 1}", "Cactus", D.barrel(0, 0, r, 3.7) + M.cylinder(1.0, r * 0.42, r * 0.30, 14).translate([0, 0, 3.4]), x, y, r * 0.86, (3.4, "Sun"))
    # -- the road sign: an arrow to the cafe
    arrow = poly([(0, 0), (31, 0), (31, -3.2), (41, 7.0), (31, 17.2), (31, 14.0), (0, 14.0), (3.4, 7.0)])
    posts = rect(7.0, -18.0, 11.0, 1) + rect(23.0, -18.0, 27.0, 1) + rect(5.6, -15.5, 12.4, -14.0) + rect(21.6, -15.5, 28.4, -14.0)
    posts = posts + rect(6.2, -14.1, 11.8, -11.6) + rect(22.2, -14.1, 27.8, -11.6) + rect(10.5, -7.6, 23.5, -5.6)
    t, tw = D.text("EATS", 8.8, thin=0.9)
    rel = (arrow - arrow.offset(-1.0, MIT, 4.0)) + t.translate((17.6 - tw / 2, 2.6))
    ds, rs = D.halfsun((17.0, 14.0), 7.0, 7, core=0.42, w=0.9)
    hump = D.stepped_dome((17.0, 13.6), 8.6, 4)
    sg = ext(arrow + posts + hump, 0, 1.4) + ext(D.open_(rel + ((ds + rs) ^ hump), 0.15), 1.35, 2.6) + ext(posts - arrow.offset(-0.5, MIT, 4.0) - hump, 1.35, 3.4)
    ang = math.radians(-14)
    A = np.c_[[math.cos(ang), math.sin(ang), 0], [0, 0, 1.0], [math.sin(ang), -math.cos(ang), 0], [13.0, 20.6, G + 16.9]]
    pots["corner"].append(ext(rect(6.8, -20.6, 11.2, 0) + rect(22.8, -20.6, 27.2, 0), -0.2, 3.6).transform(A))
    h.flat("SIGN-eats", A, sg, 1.4, "Tile", "Trim", "extras", back=(arrow.offset(-1.4, MIT, 4.0) - arrow.offset(-2.2, MIT, 4.0)) + (D.halfsun((17.0, 3.6), 8.4, 9, core=0.4, w=0.8)[1] ^ arrow.offset(-2.8, MIT, 4.0)))

    rng = np.random.default_rng(7)
    sandz = G + 0.8
    pocket = []
    for name, cs in beds:
        b = cs.bounds()
        curb = cs - cs.offset(-1.8, MIT, 4.0)
        ins = cs.offset(-1.7, MIT, 4.0)
        z0 = 2.8
        rip = []
        for k in range(int((b[2] - b[0] + b[3] - b[1]) / 3.4)):
            c = b[0] + b[1] + 3.4 * k
            t = np.linspace(-90, 90, 60)
            x, y = c / 2 + t, c / 2 - t
            o = 0.8 * np.sin(t / 5.0 + k * 0.7)
            P = np.c_[x + o + b[0] * 0, y + o]
            rip.append(poly(np.vstack([P + [0.35, 0.35], (P - [0.35, 0.35])[::-1]])))
        body = slab(cs, z0, sandz) + slab(cs_union(rip) ^ ins, sandz - 0.01, sandz + 0.4) + slab(curb, z0, G + 2.2)
        rk = []
        for _ in range(9 if name == "corner" else 5):
            for _try in range(40):
                p = (rng.uniform(b[0] + 4, b[2] - 4), rng.uniform(b[1] + 3, b[3] - 3))
                r = rng.uniform(1.2, 2.3)
                c = circle(p, r + 0.6, 16)
                if (c - ins).area() < 1e-6 and all(((q ^ slab(c, 0, 40)).volume() < 1e-6) for q in pots[name]) and all(math.hypot(p[0] - a[0], p[1] - a[1]) > a[2] + r + 1 for a in rk):
                    rk.append((p[0], p[1], r))
                    break
        body = body + (D.rocks(rk, sandz, 3) ^ slab(ins, sandz - 1, 30))
        for q in pots[name]:
            body = body - q
        body = _main(body)
        ch = round(sandz + 0.4 - z0, 1)
        kit.add("BED-" + name, "Sand", body, group="foundation", change=(ch, "Trim"), render=_bycolour(body, z0 + ch, "Sand", "Trim"))
        pocket.append(slab(cs.offset(0.15, MIT, 4.0), z0, 30))
    # -- pump islands
    for name, (x, y), turn in (("front", (104.0, 60.0), 0), ("side", (47.0, 146.0), 90)):
        isl = cs_union([rect(-16.5 + 1.4 * k, -4.0 - 1.4 * k + 1.4, 16.5 - 1.4 * k, 4.0 + 1.4 * k - 1.4) for k in range(3)])
        body = slab(isl, G - 1.0, G + 2.0)
        str_ = rect(-13.6, -3.6, 13.6, 3.6)
        body = body - slab(str_.offset(0.18, MIT, 4.0), G + 1.2, 20)
        for s in (-1, 1):
            body = body + M.cylinder(4.4, 1.25, 1.25, 20).translate([15.0 * s, 0, G + 1.9]) + M.sphere(1.25, 20).translate([15.0 * s, 0, G + 6.3])
        R = lambda m_: m_.rotate([0, 0, turn]).translate([x, y, 0])
        kit.add(f"ISLAND-{name}", "Trim", R(body), group="extras")
        pocket.append(R(slab(isl.offset(0.18, MIT, 4.0), G - 1.0, 30)))
        z = G + 1.2
        p1, zg = D.pump(-8.7, 0)
        p2, _ = D.pump(8.7, 0)
        q = (union([p1, p2, D.oil_rack(0, 0)]).translate([0, 0, 1.0]) + slab(str_, 0.0, 1.2))
        ch = round(zg + 1.0, 1)
        lo_hi = _bycolour(q, ch, "Sun", "Trim")
        pt = kit.add(f"PUMPS-{name}", "Sun", R(q.translate([0, 0, z])), group="extras", change=(ch, "Trim"), render=[(c, R(m_.translate([0, 0, z]))) for c, m_ in lo_hi])
        pt.foot = peel_foot
    # -- the rest of the yard: each sits in a shallow socket of its own outline
    def item(name, colour, m, x, y, turn=0.0, change=None, sink=0.6, foot_=False, group="extras"):
        m = m.rotate([0, 0, turn]).translate([x, y, G - sink])
        r = None
        if change:
            r = _bycolour(m, G - sink + change[0], colour, change[1])
        p = kit.add(name, colour, m, group=group, change=change, render=r)
        if foot_:
            p.foot = peel_foot
        pocket.append(slab((m ^ box([-9, -9, -9], [300, 300, G + 0.02])).project().offset(0.16, MIT, 4.0), G - sink, 60))
    item("TIRES-1", "Iron", D.tires(0, 0, 5), 138.4, 97.4)
    item("TIRES-2", "Iron", D.tires(0, 0, 3), 76.0, 192.0)
    item("TIRES-3", "Iron", D.tires(0, 0, 4), 71.0, 175.0)
    booth, (fy, board) = D.phone_booth()
    item("BOOTH", "Wood", booth, 143.0, 19.0, 0, foot_=True)
    t, tw = D.text("PHONE", 4.2, thin=0.7, heavy=0.22, wide=0.84, gap=0.8)
    x_ = np.linspace(-10.1, 10.1, 21)
    q = poly([(-10.1, 25.8), (10.1, 25.8), *zip(x_[::-1], (33.7 - 1.0 * (x_ / 10.1) ** 2)[::-1])])      # wider than its board: clear air round the word
    assert tw < 17.6, tw
    A = np.c_[[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0], [143.0, 19.0 + fy, G - 0.6]]
    h.flat("SIGN-phone", A, ext(q, 0, 1.4) + ext((q - q.offset(-0.6, MIT, 4.0)) + t.translate((-tw / 2, 27.15)), 1.35, 2.2), 1.4, "Tile", "Trim", "extras")
    air = slab(rect(-3.4, -2.6, 3.4, 2.6), 0, 1.8) + M.hull(slab(rect(-2.8, -2.1, 2.8, 2.1), 1.7, 1.9) + slab(rect(-2.2, -1.7, 2.2, 1.7), 11.0, 11.2)) + slab(rect(-2.8, -2.1, 2.8, 2.1), 11.1, 12.4) + \
        D._ring_y(0.0, 3.0, -1.6, 1.6, (0, 15.2)) + slab(rect(-2.4, -1.6, 2.4, 1.6), 12.3, 14.0)
    for s in (-1, 1):
        air = air + D._ring_y(2.2, 2.8, *sorted((1.5 * s, 2.1 * s)), (0, 15.2)) + box([-0.35, min(1.5 * s, 2.0 * s), 15.0], [0.35, max(1.5 * s, 2.0 * s), 17.2]) + box([-0.3, min(1.5 * s, 2.0 * s), 14.8], [1.5, max(1.5 * s, 2.0 * s), 15.5])
        air = air + D._ring_y(1.0, 2.0, *sorted((1.4 * s, 2.6 * s)), (0, 6.6))
    item("AIR-STAND", "Sun", air, 72.0, 97.0, 45, foot_=True)
    ic = box([-8.5, -3.9, 0], [8.5, 3.9, 10.2]) + box([-9.0, -4.4, 9.4], [9.0, 4.4, 11.0]) + box([-7.6, -3.0, 10.9], [7.6, 3.0, 12.0]) - box([-6.9, -9.0, 1.6], [6.9, -3.1, 8.8])
    item("ICE-CHEST", "Trim", ic, 124.6, SY0 - 6.2)
    t, tw = D.text("ICE", 4.8, thin=0.85)
    q = rect(-6.7, 0, 6.7, 6.9)
    A = np.c_[[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0], [124.6, SY0 - 6.2 - 3.1, G - 0.6 + 1.75]]
    h.flat("SIGN-ice", A, ext(q, 0, 1.4) + ext(t.translate((-tw / 2, 1.05)), 1.35, 2.2), 1.4, "Tile", "Trim", "extras")
    seat_ = union([ext(rect(-9, 0, 9, 1.4), 0, 4.8), ext(cs_union([rect(-9, 4.6 * 0 + 2.0 + 2.6 * k, 9, 3.6 + 2.6 * k) for k in range(3)]), 0, 1.6),
                   ext(rect(-7.6, 0, -5.4, 9.2) + rect(5.4, 0, 7.6, 9.2), 0, 1.7), ext(rect(-7.6, -4.4, -5.4, 0.2) + rect(5.4, -4.4, 7.6, 0.2), 0, 4.6)])
    for i, (x, y, n) in enumerate(((226.0, CY0 - 2.3, (0, -1.0)), (HX1 - 2.3, 103.4, (-1.0, 0)))):
        u = (-n[1], n[0])
        A = np.c_[[u[0], u[1], 0], [0, 0, 1.0], [n[0], n[1], 0], [x, y, G + 4.4]]
        kit.add(f"BENCH-{i + 1}", "Wood", _main(seat_).transform(A), P=inv34(A), group="extras")
    drum = M.cylinder(9.6, 3.1, 3.1, 32) + union([M.cylinder(0.6, 3.4, 3.4, 32).translate([0, 0, z]) for z in (0.0, 3.1, 6.1, 9.0)])
    item("DRUMS", "Wood", union([drum, drum.translate([6.7, 0.6, 0]), drum.translate([3.2, 5.9 - 0.1, 0]), box([0, 0, 0], [6, 5, 9.0]).translate([0.2, 0.4, 0])]), 176.4, 185.6)
    tank = M.cylinder(20.0, 4.0, 4.0, 40).rotate([0, 90, 0]).translate([-10, 0, 6.2]) + union([M.sphere(4.0, 40).scale([0.55, 1, 1]).translate([10.0 * s, 0, 6.2]) for s in (-1, 1)]) + \
        union([box([7.0 * s - 1.2, -3.4, 0], [7.0 * s + 1.2, 3.4, 5.0]) for s in (-1, 1)]) + box([-8.2, -3.4, 0], [8.2, 3.4, 1.2]) + box([-8.0, -1.8, 1.0], [8.0, 1.8, 4.0]) + box([-1.6, -1.6, 8.0], [1.6, 1.6, 11.4])
    item("TANK", "Trim", _main(tank), 199.2, 187.6)
    can = M.cylinder(7.0, 2.8, 2.8, 24) + M.cylinder(1.0, 3.1, 3.1, 24) + M.cylinder(0.8, 3.0, 3.0, 24).translate([0, 0, 6.9]) + M.cylinder(1.2, 3.0, 1.6, 24).translate([0, 0, 7.6])
    item("CAN-1", "Wood", can, 236.0, 187.0)
    item("CAN-2", "Wood", can, 146.0, 112.0)

    for (name, colour, m, change, foot_) in plants:
        r = _bycolour(m, m.bounding_box()[2] + change[0], colour, change[1]) if change else None
        p = kit.add(name, colour, m, group="extras", change=change and (round(change[0], 1), change[1]), render=r)
        if foot_ and m.bounding_box()[5] - m.bounding_box()[2] > 5:
            p.foot = peel_foot

    # -- the paving: slabs in running rows, a great half sun before the shop
    SC, SR = (166.0, 113.0), 46.0
    sun = circle(SC, SR, 96) ^ rect(SC[0] - SR, 0, SC[0] + SR, SC[1])
    walk = OUT.offset(3.4, MIT, 4.0)
    lines = []
    for j in range(17):
        y = 12.0 * j
        lines.append(rect(-1, y - 0.35, 260, y + 0.35))
        for k in range(-1, 12):
            x = 146.0 + 24.0 * (k - 6) + (12.0 if j % 2 else 0.0)
            lines.append(rect(x - 0.35, y, x + 0.35, y + 12.0))
    grid = cs_union(lines) - sun - walk
    rays = [D.ray(SC, a, 9.0, SR, 0.75, 0.75) for a in np.linspace(math.pi, 2 * math.pi, 15)[1:-1]]
    arcs = [circle(SC, r + 0.38, 96) - circle(SC, r - 0.38, 96) for r in (9.0, 22.0, 34.0, SR)]
    steps = CS()
    sj = (cs_union(rays + arcs) ^ circle(SC, SR + 0.4, 96)) ^ rect(0, 0, 300, SC[1])
    walkj = (OUT.offset(3.75, MIT, 4.0) - OUT.offset(3.05, MIT, 4.0))
    keepout = cs_union([poly(BED_A).offset(1.2, MIT, 4.0), poly(BED_B).offset(1.2, MIT, 4.0)])
    joints = ((grid + sj + walkj) - keepout) ^ ground.offset(-1.4, MIT, 4.0)
    g = slab(ground, 0.0, G - 0.4) + slab(ground.offset(-0.4, MIT, 4.0), G - 0.41, G)
    g = g - slab(joints, G - 0.4, G + 1)
    # sockets
    pock = [slab(foot, 3.0, 60.0), h.pier_pockets] + pocket
    # open under the rooms
    rooms = cs_union([poly(SP).offset(-9.0, MIT, 4.0) - poly(TP).offset(4, MIT, 4.0), poly(HP).offset(-9.0, MIT, 4.0), poly(CP).offset(-9.0, MIT, 4.0)])
    g = g - union(pock) - slab(rooms, -1, 10)
    # the joint between the two pieces follows the paving
    left = rect(-1, -1, 146.0, 300) + cs_union([rect(140, 12.0 * j, 158.0, 12.0 * (j + 1)) for j in range(17) if j % 2 and 12.0 * (j + 1) <= 60.0])
    left = left - rect(142.0, SC[1] - 1, 200, 178.0) + CS()
    for nm, cs in (("west", left), ("east", rect(-2, -2, 300, 300) - left.offset(0.08, MIT, 4.0))):
        kit.add("GROUND-" + nm, "Paving", _main(g ^ slab(cs, -1, 60)), group="foundation")
    h.say("ground")


def build():
    kit = Kit(NAME, COLORS, RENDER_MAT)
    h = Range(kit)
    h.walls()
    h.parapets()
    h.canopies()
    h.tower()
    _site(h)
    kit.drop_specks()
    return kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUTD = os.path.join(HERE, "..", "..", "out", "halfway")
    os.makedirs(OUTD, exist_ok=True)
    kit = build()
    print(len(kit.parts), "parts")
    json.dump({"materials": PALETTE, "views": VIEWS}, open(os.path.join(OUTD, "palette.json"), "w"), indent=1)
    if "check" in sys.argv:
        bad = kit.interference()
        print("interfering pairs:", len(bad))
        for b in bad[:80]:
            print("  ", b)
        print("bed:", kit.bed_check())
    kit.render_npz(os.path.join(OUTD, "halfway.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUTD, "kit"), layer=0.2)
        slice_check(os.path.join(OUTD, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
