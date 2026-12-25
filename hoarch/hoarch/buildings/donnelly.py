"""The Donnelly Tenements: an original pair of HO-scale (1:87.1) city walk-ups over shops; building 122 of the city and factory
batch. Their ornament is hoarch.tenement.

Two walk-ups of about 1890 on city lots, a shop floor and three floors of rooms each. The plan is a dumbbell: full width at the
street and at the yard, pinched in the middle, so an open light shaft runs down between the houses and every room gets a window.

They are two complete models. Each has its own pavement and yard, four finished walls, roof and cornice, and stands alone; side
by side they make a street, held by two hidden keys under the pavement.

The Donnelly, 1889, is maroon brick. Its ornament is ribbon: tied in bows over the windows, wound round the door posts and drawn
through the rings of three lions in its tin cornice. The shops are a deli and a barber.

The Brandt, 1891, is caramel brick with its joints two courses high. Its ornament is the peacock: feathers over every window and
door, and the bird itself on the roof line with its tail spread. The shops are a tailor and a laundry.

Fire escapes: every landing is one stout piece, its slotted floor, rails and the flight up to the next landing together. Tongues
at its back go under the wall above, and it rests on brackets that are part of the string course.

usage: python3 -m hoarch.buildings.donnelly [check] [export]
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection as CS, JoinType, Manifold as M

from hoarch import tenement as D
from hoarch.core import Facade, box, circle, cs_union, inv34, poly, rect, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block
from hoarch.storybook import peel_foot

MIT, RND = JoinType.Miter, JoinType.Round
NAME = "The Donnelly Tenements"
HOUSE = {"A": "Donnelly", "B": "Brandt"}                        # every plate and part carries its house's name
_A = {"Donnelly_Brick": "#9D2235", "Donnelly_Trim": "#D1D3D5",
      "Donnelly_Tin": "#847D48", "Windows_Donnelly": "#D1D3D5", "Windows_Donnelly_Shops": "#847D48", "Donnelly_Iron": "#000000",
      "Donnelly_Roof": "#8C8D8F", "Donnelly_Wood": "#6F5034", "Donnelly_Green": "#3F8E43", "Donnelly_Bloom": "#E8AFCF"}
_B = {"Brandt_Brick": "#AE835B", "Brandt_Trim": "#E8DBB7", "Brandt_Tin": "#042F56", "Windows_Brandt": "#E8DBB7", "Windows_Brandt_Shops": "#042F56", "Brandt_Iron": "#000000",
      "Brandt_Roof": "#8C8D8F", "Brandt_Paving": "#D1D3D5", "Brandt_Wood": "#6F5034", "Brandt_Green": "#3F8E43", "Brandt_Bloom": "#C12E1F"}
COLORS = {**_A, **_B}
_M = {"Brick": 0.9, "Trim": 0.8, "Tin": 0.6, "Iron": 0.7, "Roof": 0.9, "Wood": 0.85, "Green": 0.8, "Bloom": 0.8, "Paving": 0.92}
RENDER_MAT = {k: "lightgray" if v == "#D1D3D5" else {"windows_donnelly_shops": "donnelly_tin", "windows_brandt_shops": "brandt_tin", "windows_brandt": "brandt_trim"}.get(k.lower(), k.lower()) for k, v in COLORS.items()}
RENDER_MAT["Glass"] = "glass"
PALETTE = {RENDER_MAT[k]: [v if v != "#000000" else "#161616", _M.get(k.split("_")[-1], 0.7), 0.0] for k, v in COLORS.items()}
VIEWS = {"hero": [-30, 11, 70, 0.80, [0, 0, -6]], "front": [0, 6, 85, 0.72, [0, 0, 0]], "rear": [152, 15, 70, 0.80, [0, 0, -4]], "left": [-78, 10, 85, 0.80, [0, 0, 0]],
         "right": [62, 12, 70, 0.80, [0, 0, -4]], "aerial": [-34, 40, 60, 0.92, [0, 0, 0]], "street": [-16, 5, 85, None, [98, 26, 24], 330], "tops": [-14, 10, 85, None, [98, 40, 158], 330],
         "escape": [-24, 8, 85, None, [49, 26, 78], 250], "roof": [-28, 34, 85, None, [98, 100, 158], 420], "yard": [160, 18, 85, None, [92, 176, 18], 420]}

# ------------------------------------------------------------------ the plan and the heights (each house in its own frame)
W, DP = 86.0, 118.0                                # one house: its lot's width, front wall to yard wall
YA, YB, BITE = 40.0, 82.0, 10.0                    # the waist, from and to, and how deep the light shaft bites
FRONT, YARD = 26.0, 48.0                           # the pavement and the yard
G = 3.2                                            # the pavement
ZF = 4.2                                           # the shops' sills
T = 1.8                                            # the walls: four lines of a 0.4 mm nozzle
S1 = 37.0                                          # the shop floor's walls end
H1, HB, HW = 4.0, 3.0, 30.0                        # the shop cornice, the string courses, a storey of wall
ZU = [41.0, 74.0, 107.0]                           # the upper floors
ZE = 137.0                                         # the walls' top
ZR = 140.0                                         # the roof
ZP = 151.0                                         # the parapet's top
PTS = [(0, 0), (W, 0), (W, YA), (W - BITE, YA), (W - BITE, YB), (W, YB), (W, DP), (0, DP), (0, YB), (BITE, YB), (BITE, YA), (0, YA)]
OUT = poly(PTS)
FC = dict(front=Facade((0, 0), (W, 0)), right=Facade((W, 0), (W, YA)), rwaist=Facade((W - BITE, YA), (W - BITE, YB)), rrear=Facade((W, YB), (W, DP)),
          rear=Facade((W, DP), (0, DP)), lrear=Facade((0, DP), (0, YB)), lwaist=Facade((BITE, YB), (BITE, YA)), left=Facade((0, YA), (0, 0)))
EDGE = dict(front=0, right=1, rwaist=3, rrear=5, rear=6, lrear=7, lwaist=9, left=11)
POSTS = [(4.2, 6.4), (W - 4.2, 6.4), (4.2, DP - 6.4), (W - 4.2, DP - 6.4), (BITE + 4.2, YA + 5.2), (W - BITE - 4.2, YB - 5.2)]
X0 = {"A": 6.0, "B": 6.0 + W + 0.06}
YF = 34.0

JOINT_A1 = dict(pitch=4.3, margin=0.0, layers=[dict(kind="course", h=2.8, orn="ribbonfringe"), dict(kind="crown", h=1.2, orn="shopledgea")])
JOINT_A2 = dict(pitch=4.0, margin=0.0, layers=[dict(kind="course", h=2.0, orn="ripplingribbon"), dict(kind="crown", h=1.0, orn="squareledge")])
JOINT_A3 = dict(pitch=5.0, margin=0.0, layers=[dict(kind="course", h=2.0, orn="buttonsandbars"), dict(kind="crown", h=1.0, orn="squareledge2")])
EAVE_A = dict(pitch=27.4, margin=0.0, layers=[dict(kind="course", h=3.0, orn="hangingtongues"), dict(kind="frieze", h=10.4, orn="lionsandribbon"), dict(kind="crown", h=5.4, orn="ogeewithdrops")])
JOINT_B1 = dict(pitch=2.4, margin=0.0, layers=[dict(kind="course", h=2.8, orn="ribbedcove"), dict(kind="crown", h=1.2, orn="shopledgeb")])
JOINT_B2 = dict(pitch=1.7, margin=0.0, layers=[dict(kind="course", h=2.0, orn="featherbarbs"), dict(kind="crown", h=1.0, orn="chamferledge")])
JOINT_B3 = dict(pitch=3.6, margin=0.0, layers=[dict(kind="course", h=2.0, orn="feathereyes"), dict(kind="crown", h=1.0, orn="chamferledge2")])
EAVE_B = dict(pitch=20.55, margin=0.0, layers=[dict(kind="course", h=3.0, orn="reedsandgaps"), dict(kind="frieze", h=10.4, orn="peacockfans"), dict(kind="crown", h=5.4, orn="steppedcovewithkeys")])

PADS = {"A": [1.9, 29.3, 56.7, 84.1], "B": [1.9, 22.45, 43.0, 63.55, 84.1]}
FINS = {"A": (30.0, 56.0), "B": (28.4, 57.6)}
FLIGHT = {"A": 1, "B": -1}                          # which way the first flight climbs, seen from the street
GATE = {"A": -10.0, "B": -11.4}                     # where the drop ladder is drawn up, from the landing's middle
SHOPS = {"A": [("deli", 17.0, 27.2, 1, "DELI"), ("barber", 69.0, 27.2, -1, "BARBER")],
         "B": [("tailor", 35.6, 28.6, 1, "TAILOR"), ("laundry", 67.9, 28.6, -1, "LAUNDRY")]}
GW, GH = 36.0, 27.0                                 # one board of the painted sign on the blind flank
AWN = {"A": "deli", "B": "laundry"}


def _windows(k):
    """[(facade, name, u, v, spec, kind, colour)]"""
    w, s = f"Windows_{HOUSE[k]}", f"Windows_{HOUSE[k]}_Shops"
    out = []
    if k == "A":
        sty = [D.win_bow(), D.win_curl(), D.win_drape()]
        rw, pr = D.win_lintel(), D.win_pair_a()
        out += [("front", f"front-{f + 2}-{i + 1}", u, ZU[f] + 6.5, sty[f], "window", w) for f in range(3) for i, u in enumerate((17.0, 43.0, 69.0))]
        out.append(("front", "street-door", 43.0, 8.2, D.door_ribbon(), "door", s))
        ru, dy = (17.0, 43.0, 69.0), D.door_yard(kind=0)
    else:
        a, b, c = D.win_twin(), D.win_plume(), D.win_droop()
        for f in range(3):
            t = f == 2
            out += [("front", f"front-{f + 2}-1", 14.0, ZU[f] + 6.5, D.win_nod(side=1) if t else b, "window", w), ("front", f"front-{f + 2}-2", 43.0, ZU[f] + 6.5, c if t else a, "window", w),
                    ("front", f"front-{f + 2}-3", 72.0, ZU[f] + 6.5, D.win_nod(side=-1) if t else b, "window", w)]
        rw, pr = D.win_stones(), D.win_pair_b()
        out.append(("front", "street-door", 10.6, 8.2, D.door_fan(h=23.4), "door", s))
        ru, dy = (16.0, 43.0, 70.0), D.door_yard(kind=1)
    out += [("rear", f"rear-{f + 2}-{i + 1}", u, ZU[f] + 7.0, rw, "window", w) for f in range(3) for i, u in enumerate(ru)]
    out += [("rear", f"rear-1-{i}", u, 13.0, rw, "window", w) for i, u in ((1, ru[0]), (2, ru[2]))] + [("rear", "yard-door", 43.0, 4.6, dy, "door", s)]
    out += [(fc, f"shaft-{fc[0]}-{f + 2}", 21.0, ZU[f] + 7.2, pr, "window", w) for f in range(3) for fc in ("lwaist", "rwaist")]
    for nm, u, wd, sd, _ in SHOPS[k]:
        out.append(("front", "shop-" + nm, u, ZF, D.shop(wd, S1 - ZF, nm, sd, k.lower(), board=nm == AWN[k]), "shop", s))
    return out


WINS = {k: _windows(k) for k in "AB"}
BLOCKS = [Block(n, [(x + X0[k], y + YF) for x, y in PTS], ZF, ZE) for k, n in (("A", "donnelly"), ("B", "brandt"))]
OPENINGS = [SimpleNamespace(name=HOUSE[k] + "-" + n, kind=kind, block=BLOCKS["AB".index(k)], edge=EDGE[fk], u=u, v0=v - ZF, spec=dict(cut=sp["cut"], landing=sp["seat"]))
            for k in "AB" for fk, n, u, v, sp, kind, _ in WINS[k]]


# ------------------------------------------------------------------ helpers
def _main(m):
    return max(m.decompose(), key=lambda c: c.volume())


def _notched(cs, off, bl=3.2, d=0.25, vj=0.42):
    """A course's outline: a notch at every upright joint, the joints ``off`` along the wall."""
    out = []
    for P in cs.to_polygons():
        n = len(P)
        for i in range(n):
            a, b = np.array(P[i], float), np.array(P[(i + 1) % n], float)
            L = np.linalg.norm(b - a)
            if L < 3.0:
                continue
            u = (b - a) / L
            nr = np.array([u[1], -u[0]])
            q = L / max(1, round(L / bl))                       # whole bricks on every wall
            x = off * q
            while x < L - 0.9:
                if x > 0.9:
                    c = a + u * x
                    out.append(poly([c - u * vj / 2 - nr * d, c + u * vj / 2 - nr * d, c + u * vj / 2 + nr, c - u * vj / 2 + nr]))
                x += q
    return cs - cs_union(out) if out else cs


def brick_a(cs, inner, z0, z1, bands=()):
    """The Donnelly's: courses half a brick apart; ``bands``: heights where two courses of rubbed brick stand proud."""
    N = [_notched(cs, o) - inner for o in (0.25, 0.75)]
    R = cs.offset(-0.25, MIT, 4.0) - inner
    b = cs.bounds()
    B = (cs.offset(0.3, MIT, 4.0) ^ rect(b[0], b[1] - 9, b[2], b[3] + 9)) - inner
    out = []
    n = int(math.ceil(z1 - z0 - 1e-6))
    for k in range(n):
        a, c = z0 + k, min(z0 + k + 1.0, z1)
        last = c >= z1 - 1e-6
        q = B if any(abs(a - v) < 0.01 or abs(a - v - 1) < 0.01 for v in bands) else N[k % 2]
        out.append(slab(q, a - (0.0 if k == 0 else 0.01), c if last else c - 0.2))
        if not last:
            out.append(slab(R, c - 0.21, c))
    return union(out)


def brick_b(cs, inner, z0, z1, bands=()):
    """The Brandt's: two courses to every upright joint, a fine line between them, a raked bed round each pair."""
    N = [_notched(cs, o, 4.2) - inner for o in (0.2, 0.7)]
    R = cs.offset(-0.3, MIT, 4.0) - inner
    F = [q.offset(0.0) ^ (cs.offset(-0.15, MIT, 4.0)) for q in N]
    out = []
    n = int(math.ceil(z1 - z0 - 1e-6))
    for k in range(n):
        a, c = z0 + k, min(z0 + k + 1.0, z1)
        last = c >= z1 - 1e-6
        q = N[(k // 2) % 2]
        out.append(slab(q, a - (0.0 if k == 0 else 0.01), c if last else c - 0.2))
        if not last:
            out.append(slab(R if k % 2 else F[(k // 2) % 2], c - 0.21, c))
    return union(out)


def _bycolour(m, z, a, b):
    hi, lo = m.split_by_plane([0.0, 0.0, 1.0], z + 0.004)
    return [(a, lo), (b, hi)]


def _at(A, u, v, w=0.0):
    """A face's frame moved along it."""
    A = np.array(A, float)
    return np.c_[A[:, :3], A[:, 3] + A[:, 0] * u + A[:, 1] * v + A[:, 2] * w]


def _rep(cs, L, p, m=0.0):
    """A motif drawn round u = 0, repeated along ``L``."""
    n, q = D._fit(L - 2 * m, p)
    return cs_union([cs.translate((m + q * (k + 0.5), 0)) for k in range(n)])


class House:
    """One of the two: ``k`` is A (the Donnelly) or B (the Brandt)."""

    def __init__(self, kit, k):
        self.kit, self.k, self.o = kit, k, np.array([X0[k], YF, 0.0])
        self.t0 = time.time()
        self.brick = brick_a if k == "A" else brick_b
        self.pock = []                                          # sockets in the pavement and the yard
        self.rock = []                                          # and in the roof

    def say(self, *a):
        print(self.k, *a, round(time.time() - self.t0, 1), flush=True)

    def col(self, c):
        return c if c.startswith("Windows") else f"{HOUSE[self.k]}_{c}"

    def add(self, name, colour, m, P=None, A=None, group="", change=None, render=None, foot=False):
        """A part in the house's own frame, moved to its lot. ``A``: the frame it is printed face up in."""
        mv = lambda q: q.translate(self.o.tolist())
        if A is not None:
            A = np.array(A, float)
            P = inv34(np.c_[A[:, :3], A[:, 3] + self.o])
        if change:
            change = (round(change[0], 1), self.col(change[1]))
        p = self.kit.add(f"{HOUSE[self.k]}-{name}", self.col(colour), mv(m), P=P, group=group, change=change, render=[(c if c == "Glass" else self.col(c), mv(q)) for c, q in render] if render else None)
        if foot:
            p.foot = peel_foot
        return p

    def flat(self, name, A, m, h=1.4, c0="Tin", c1="Trim", group="cornice", back=None):
        """A plate printed on its back in two colours, the change ``h`` up."""
        hi, lo = m.split_by_plane([0.0, 0.0, 1.0], h + 0.004)
        if back is not None:
            lo = lo - ext(back, -0.1, 0.4)
            m = lo + hi
        return self.add(name, c0, m.transform(A), A=A, group=group, change=(h, c1), render=[(c0, lo.transform(A)), (c1, hi.transform(A))])

    # -------------------------------------------------------------- the walls, a ring a storey, and what is in them
    def walls(self):
        k = self.k
        cuts, seats = [], []
        for fk, name, u, v, sp, kind, colour in WINS[k]:
            f = FC[fk]
            b = sp["seat"].bounds()
            assert b[0] + u > 0.2 and b[2] + u < f.L - 0.2, (k, name, "off its wall", b[0] + u, f.L - b[2] - u)
            z1 = S1 if v < S1 else ZU[max(i for i in range(3) if ZU[i] <= v)] + HW
            assert kind == "shop" or b[3] + v < z1 - 0.1, (k, name, "too high", b[3] + v, z1)
            A = _at(f.A, u, v)
            self.add(("DOOR-" if kind == "door" else "SHOP-" if kind == "shop" else "WIN-") + name.replace("shop-", ""), colour, sp["insert"].transform(A), A=A, group="inserts",
                     render=[(c, m.transform(A)) for c, m in (("Glass", sp["glass"]), (colour, sp["insert"] - sp["glass"]))])
            cut = sp["cut"] + (rect(-60, 20, 60, 60) ^ rect(sp["cut"].bounds()[0], 20, sp["cut"].bounds()[2], S1 - ZF + 2) if kind == "shop" else CS())
            cuts.append(ext(cut, -9.0, 3.0).transform(A))
            seats.append(ext(sp["seat"].offset(0.15, MIT, 4.0), 0.0, 6.0).transform(A))
            if name == "street-door":
                self.street_door = ext(sp["seat"].offset(0.15, MIT, 4.0), -1.0, 2.6).transform(A)
        cut = union(cuts + seats)
        inner = OUT.offset(-T, MIT, 4.0)
        post = cs_union([rect(x - 2.7, y - 2.4, x + 2.7, y + 2.4) for x, y in POSTS]) ^ OUT.offset(-T + 0.4, MIT, 4.0)
        pin = cs_union([rect(x - 1.5, y - 1.5, x + 1.5, y + 1.5) for x, y in POSTS])
        hole = pin.offset(0.18, MIT, 4.0)
        # the ghost sign's bed on the outer flank
        f = FC["left" if k == "A" else "right"]
        self.gA = [_at(Facade(f.p0 - f.n * 0.8, f.p1 - f.n * 0.8).A, f.L / 2, ZU[i] + 1.4) for i in (1, 2)]
        bed = union([ext(rect(-GW / 2 - 0.15, -0.15, GW / 2 + 0.15, GH + 0.15), 0.0, 6.0).transform(A) for A in self.gA])
        thick = union([M.hull(ext(rect(-GW / 2 - 0.5, 0.6, GW / 2 + 0.5, GH + 0.5), -1.7, -1.0).transform(A) + ext(rect(-GW / 2 - 0.5, -0.9, GW / 2 + 0.5, GH + 0.5), -1.05, -1.0).transform(A)) for A in self.gA])
        # the first floor: open to the top where the shops go in
        w = self.brick(OUT, inner, 2.0, S1) + slab(post, 2.0, S1)
        for a, b_ in {"A": ((30.8, 36.3), (49.7, 55.2)), "B": ((17.0, 21.1), (50.1, 53.4))}[k]:
            w = w + box([a, 0.8, 2.0], [b_, 5.2, S1])
        w = w - cut + slab(pin, S1 - 0.05, S1 + H1 + 1.6)
        self.add("WALLS-1", "Brick", _main(w), group="walls")
        for i, z in enumerate(ZU):
            w = self.brick(OUT, inner, z, z + HW, bands=(z + 3.0, z + 14.0)) + slab(post, z, z + HW)
            if i >= 1:
                w = (w + (thick ^ slab(OUT, z, z + HW))) - bed
            tong = union([box([43 + a - 3.35, y0, z - 1], [43 + a + 3.35, y1, z + 1.65]) for a in (-13.0, 0.0, 13.0) for y0, y1 in ((-1, 2.6), (DP - 2.6, DP + 1))])
            w = w - cut - tong - slab(hole, z - 1, z + 1.9)
            if k == "B":
                w = self.basket(w, z)
            w = w - union([box([x - 1.35, y0, z - 1], [x + 1.35, y1, z + 12.2]) for x in (43 - D.LL / 2 + 0.75, 43 + D.LL / 2 - 0.75) for y0, y1 in ((-2, 0), (DP, DP + 2))])      # flat where a landing's rails end
            w = w + slab(pin, z + HW - 0.05, z + HW + HB + (1.6 if i < 2 else 1.1))
            self.add(f"WALLS-{i + 2}", "Brick", _main(w), group="walls")
        self.say("walls")

    def basket(self, w, z):
        """Moulded brick between the front windows: a basket weave in a proud border of headers, its joints alike both ways."""
        f, q, j = FC["front"], 2.6, 0.2
        slab_ = lambda cs, a, b: f.place(ext(cs, a, b))
        for x in (26.25, 59.75):
            u0, v0 = x - 1.5 * q - j, z + 6.0
            u1, v1 = u0 + 3 * q + 2 * j, v0 + 5 * q + 2 * j
            pan, brd = rect(u0, v0, u1, v1), rect(u0 - 1.4, v0 - 1.4, u1 + 1.4, v1 + 1.4)
            bk = []                                             # the bricks of the weave
            for i in range(3):
                for n in range(5):
                    a, b = u0 + j + q * i, v0 + j + q * n
                    for t in (0, 1):
                        c = q / 2 * t
                        bk.append(rect(a + j, b + c + j, a + q - j, b + c + q / 2 - j) if (i + n) % 2 else rect(a + c + j, b + j, a + c + q / 2 - j, b + q - j))
            hd = []                                             # the headers round it
            n = 8
            for k in range(n):
                c = (u1 - u0) / n
                hd += [rect(u0 + c * k + j, e, u0 + c * (k + 1) - j, e + 1.2) for e in (v0 - 1.4, v1 + 0.2)]
            n = 10
            for k in range(n):
                c = (v1 - v0) / n
                hd += [rect(e, v0 + c * k + j, e + 1.2, v0 + c * (k + 1) - j) for e in (u0 - 1.4, u1 + 0.2)]
            hd += [rect(a, b, a + 1.2, b + 1.2) for a in (u0 - 1.4, u1 + 0.2) for b in (v0 - 1.4, v1 + 0.2)]
            w = w - slab_(brd.offset(0.2, MIT, 4.0), -0.35, 3.0) + slab_(brd.offset(0.25, MIT, 4.0), -1.0, -0.34)
            w = w + slab_(cs_union(bk), -0.4, 0.15) + slab_(cs_union(hd), -0.4, 0.3)
        return w

    # -------------------------------------------------------------- the string courses: printed upside down, brackets and all
    def belts(self):
        k = self.k
        hole = cs_union([rect(x - 1.68, y - 1.68, x + 1.68, y + 1.68) for x, y in POSTS])
        pads = cs_union([rect(x - 3.2, y - 3.0, x + 3.2, y + 3.0) for x, y in POSTS]) ^ OUT.offset(-0.6, MIT, 4.0)
        f, r = FC["front"], FC["rear"]

        def ring(inn, a, b, pf, pr, pw):
            cs = OUT + rect(0, -pf, W, 1) + rect(0, DP - 1, W, DP + pr) + rect(BITE - pw, YA, BITE + 1, YB) + rect(W - BITE - 1, YA, W - BITE + pw, YB)
            return slab((cs - OUT.offset(-inn, MIT, 4.0)) + pads, a, b)
        T_ = lambda cs, z, a, b: f.place(ext(cs.translate((0, z)) ^ rect(0.15, 0, W - 0.15, 300), a, b))
        sl = lambda z0, z1, d0, d1: M.hull_points([(x, y, z) for x in (0, W) for y, z in ((0.5, z0), (-d0, z0), (-d1, z1), (0.5, z1))])
        for i, (z, h) in enumerate(((S1, H1), (ZU[0] + HW, HB), (ZU[1] + HW, HB), (ZE, HB))):
            inn = T + (2.6 if i == 3 else 1.0)
            if i == 0:                                          # over the shops
                m = ring(inn, z, z + 1.6, 1.0, 0.6, 0.4) + ring(inn, z + 1.59, z + 2.8, 1.0, 1.0, 0.8) + ring(inn, z + 2.79, z + 4.0, 4.6, 1.0, 0.8) + sl(z + 1.0, z + 2.9, 1.0, 3.0)
                if k == "A":                                    # a ribbon fringe hung from the ledge
                    tab = D._seg_head(3.5, 2.5, 1.5).mirror((0, 1)).translate((0, 2.9))
                    m = m + T_(_rep(tab, W, 4.3), z, 2.9, 4.0) + T_(_rep(circle((0, 1.25), 0.5, 12), W, 4.3), z, 3.9, 4.35)
                else:                                           # ribs across a cove
                    n, q = D._fit(W, 2.6)
                    m = m + union([M.hull_points([(q * (j + 0.5) + s * 0.62, y, zz) for s in (-1, 1) for y, zz in ((-0.8, z + 0.3), (-1.7, z + 0.3), (-4.1, z + 2.9), (-0.8, z + 2.9))]) for j in range(n)])
            else:
                m = ring(inn, z, z + 2.0, 0.6, 0.6, 0.4) + ring(inn, z + 1.99, z + 3.0, 1.7, 1.0, 0.8)
                if i == 3:
                    m = m + (T_(_rep(CS.hull_points([(-0.95, 2.1), (0.95, 2.1), (0.95, 1.3), (0.3, 0.1), (-0.3, 0.1), (-0.95, 1.3)]), W, 2.45), z, 0.5, 1.3) if k == "A" else
                             T_(_rep(rect(-0.5, 0.0, 0.5, 2.1), W, 1.75), z, 0.5, 1.2))
                elif k == "A":
                    x = np.linspace(0, W, 175)
                    m = m + (T_(D.band(np.c_[x, 1.0 + 0.45 * np.sin(x * 2 * math.pi / 4.0)], 0.42), z, 0.5, 1.3) if i == 1 else
                             T_(_rep(circle((-1.35, 1.0), 0.85, 16) + rect(0.35, 0.15, 1.15, 1.85) + rect(1.65, 0.15, 2.45, 1.85), W, 5.0), z, 0.5, 1.3))
                else:
                    e = CS.hull_points([(-1.5, 1.0), (0, 1.9), (1.5, 1.0), (0, 0.1)]).offset(-0.2, MIT, 4.0).offset(0.2, RND, 2.0, 16)
                    m = m + (T_(_rep(D.line([(-0.5, 0.0), (0.5, 1.0), (-0.5, 2.0)], 0.8, False), W, 1.72), z, 0.5, 1.2) if i == 1 else T_(_rep(e - circle((0, 1.0), 0.42, 12), W, 3.6), z, 0.5, 1.3))
            m = m - slab(hole, z - 1, z + 9)
            if i < 3:                                           # the brackets the landings rest on
                top = z + h
                for face in ((r,) if i == 0 else (f, r)):
                    for x in FINS[k]:
                        u = x if face is f else W - x
                        q = self.fin(k)
                        A = np.array([[face.n[0], 0, face.u[0], face.p0[0] + face.u[0] * u], [face.n[1], 0, face.u[1], face.p0[1] + face.u[1] * u], [0, 1.0, 0, top]])
                        eye = ext(circle((2.35, -6.7), 0.72, 16), -3, -0.75) + ext(circle((2.35, -6.7), 0.72, 16), 0.75, 3)
                        m = m + (ext(q, -1.15, 1.15) - eye).transform(A)
            self.add(("CORNICE-shops", "COURSE-2", "COURSE-3", "COURSE-4")[i], "Trim", _main(m), P=print_flip(), group="cornice")
        self.say("string courses")

    @staticmethod
    def fin(k):
        """A landing's bracket, seen from the side: (out from the wall, up), its top at 0."""
        if k == "A":                                            # a scroll
            top = poly([(0.05, 0), (8.9, 0), (8.9, -1.4), (8.0, -2.2), (5.6, -2.9), (4.2, -4.4), (3.9, -6.4), (0.05, -7.2)])
            return (top + circle((2.35, -6.7), 1.75, 28) + rect(0.05, -8.6, 1.6, 0) + circle((7.7, -1.3), 1.25, 20)) ^ rect(0.05, -9, 9, 0)
        a = np.linspace(0, math.pi / 2, 14)                     # a quarter round between two steps
        q = poly(np.vstack([[(0.05, 0), (8.9, 0), (8.9, -1.5), (7.9, -1.5)], np.c_[7.9 - 4.1 * np.sin(a), -1.5 - 4.6 * (1 - np.cos(a))], [(3.8, -8.0), (2.8, -9.0), (0.05, -9.0)]]))
        return q

    # -------------------------------------------------------------- the roof, the parapet and the tin
    def top(self):
        k, f = self.k, FC["front"]
        inner = OUT.offset(-T, MIT, 4.0)
        m = self.brick(OUT, inner, ZR, ZP - 1.2)
        for o, a, b in ((0.0, ZP - 1.21, ZP - 1.0), (0.3, ZP - 1.01, ZP - 0.8), (0.6, ZP - 0.81, ZP)):      # the coping steps out as it climbs
            m = m + slab((OUT.offset(o, MIT, 4.0) ^ rect(0, 0, W, DP + 2)) - OUT.offset(-T - o, MIT, 4.0), a, b)
        m = m - box([0.8, -1, ZR + 0.25], [W - 0.8, 0.8, ZP - 0.25])
        x = W - 43.0 + 13.0                                     # a pad on the rear coping for the roof ladder's back
        m = m + M.hull(box([x - 2.9, DP - 0.5, ZP - 1.6], [x + 2.9, DP + 0.05, ZP]) + box([x - 2.9, DP, ZP - 0.6], [x + 2.9, DP + 1.0, ZP]))
        self.add("PARAPET", "Brick", _main(m), group="cornice", change=(ZP - ZR - 1.2, "Trim"), render=_bycolour(m, ZP - 1.2, "Brick", "Trim"))
        # the frieze
        L, h = W - 1.9, ZP - ZR - 0.8
        pads = [p - 0.95 for p in PADS[k]]
        lay = D.lion_frieze(L, h, pads) if k == "A" else D.feather_frieze(L, h, pads)
        clear = cs_union([rect(p - 1.65, -1, p + 1.65, h + 1) for p in pads])
        g = rect(0, 0, L, h)
        q = ext(g, 0, 1.4) + union([ext(D.open_((c ^ g) - clear, 0.2), 1.35, 1.4 + t) for c, t in lay])
        A = _at(Facade(f.p0 - f.n * 0.8, f.p1 - f.n * 0.8).A, 0.95, ZR + 0.4)
        self.flat("FRIEZE", A, q)
        # the crown: printed upside down on its top, the consoles standing up from it
        z = ZP
        sl = lambda z0, z1, d0, d1: M.hull_points([(x, y, q_) for x in (0, W) for y, q_ in ((1.9, z0), (-d0, z0), (-d1, z1), (1.9, z1))])
        if k == "A":
            m = sl(z, z + 1.0, 2.6, 2.6) + sl(z + 0.99, z + 1.7, 3.0, 3.4) + sl(z + 1.69, z + 2.5, 3.4, 4.6) + sl(z + 2.49, z + 3.4, 4.6, 7.0) + sl(z + 3.39, z + 4.4, 7.6, 7.6) + sl(z + 4.39, z + 5.4, 8.6, 8.6)
            prof = poly([(0.65, 1.0), (7.0, 1.0), (7.0, -1.0), (6.2, -2.0), (4.4, -2.7), (3.5, -4.0), (3.5, -5.6), (0.65, -7.0)]) + circle((2.75, -6.4), 1.75, 28) + circle((5.7, -0.9), 1.5, 24) + \
                poly([(0.65, -5.0), (2.6, -7.0), (1.9, -10.0), (0.65, -10.0)])
            eyes = [((2.75, -6.4), 0.75), ((5.7, -0.9), 0.65)]
            for p in np.linspace(0, W, 31)[1:-1]:               # drops under the crown
                if min(abs(p - c) for c in PADS[k]) > 2.4:
                    m = m + M.hull(box([p - 0.75, -4.4, z + 1.8], [p + 0.75, -2.7, z + 1.9]) + box([p - 0.4, -3.6, z - 0.4], [p + 0.4, -2.8, z]))
        else:
            m = sl(z, z + 1.0, 2.6, 2.6) + sl(z + 0.99, z + 1.8, 3.6, 3.6) + sl(z + 1.79, z + 3.4, 4.2, 7.6) + sl(z + 3.39, z + 4.0, 8.0, 8.0) + sl(z + 3.99, z + 5.4, 8.8, 8.8)
            a = np.linspace(0, math.pi / 2, 14)
            prof = poly(np.vstack([[(0.65, 1.0), (7.4, 1.0), (7.4, -0.8)], np.c_[6.8 - 3.6 * np.sin(a), -1.4 - 4.0 * (1 - np.cos(a))], [(3.2, -8.0), (1.9, -10.0), (0.65, -10.0)]])) + circle((3.0, -6.2), 1.3, 20)
            eyes = [((3.0, -6.2), 0.6), ((4.0, -0.6), 0.75)]
            n = 40
            for j in range(n):                                  # keys: two short, one long
                p = W * (j + 0.5) / n
                if min(abs(p - c) for c in PADS[k]) > 2.3:
                    m = m + box([p - 0.62, -3.6, z - (0.9 if j % 2 else 0.1)], [p + 0.62, -2.5, z + 1.1])
        for p in PADS[k]:
            c = ext(prof, -1.35, 1.35)
            for (e, r_) in eyes:
                c = c - ext(circle(e, r_, 16), -3, -0.95) - ext(circle(e, r_, 16), 0.95, 3)
            m = m + c.transform(np.array([[0, 0, 1.0, p], [-1.0, 0, 0, 0], [0, 1.0, 0, z]]))
        m = m ^ box([0, -20, 0], [W, 20, 300])
        cr, foot = self.crest()
        zt = z + 5.4
        A = np.array([[1.0, 0, 0, W / 2], [0, 0, -1.0, -3.4], [0, 1.0, 0, zt]])
        m = m - ext(foot.offset(0.14, MIT, 4.0), -0.12, 1.55).transform(A)
        self.add("CROWN", "Tin", _main(m), P=print_flip(), group="cornice")
        self.flat("CREST", A, cr, back=self.back)
        b0, b1, hw, hs = (-24.4, 24.4, 9.6, ((-21.0, 9.6), (-8.0, 18.0), (8.0, 18.0), (21.0, 9.6))) if k == "A" else (-25.0, 25.0, 6.2, ((-19.0, 8.6), (-7.0, 21.0), (7.0, 21.0), (19.0, 8.6)))
        y0, y1 = -3.35, 1.8                                     # from the crest's back to the crown's back edge
        bt = box([W / 2 + b0, y0, zt], [W / 2 + b1, y1, zt + 1.6]) + box([W / 2 + b0, y0, zt], [W / 2 + b1, y0 + 1.6, zt + hw])
        for x, h_ in hs:
            bt = bt + M.hull_points([(W / 2 + x + q, y, v) for q in (-1.2, 1.2) for y, v in ((y0, zt), (y1, zt), (y1, zt + 1.6), (y0, zt + h_), (y0 + 1.7, zt + h_))])
        self.add("CREST-BACK", "Tin", bt, group="cornice")
        # the blind flank's painted sign: the words over the picture, a board to a storey
        g = rect(-GW / 2, 0, GW / 2, GH)
        fr = g.offset(-0.6, MIT, 4.0) - g.offset(-1.5, MIT, 4.0)
        rel = [fr]
        hh = 7.8
        for s, v in ((("DAILY" if k == "A" else "INDIA"), 15.4), (("BREAD" if k == "A" else "TEA"), 3.6)):
            t, tw = D.text(s, hh, thin=1.05, wide={"BREAD": 0.95, "TEA": 1.3}.get(s, 1.08), gap={"TEA": 2.4}.get(s, 1.1))
            assert tw < GW - 4.4, (s, tw)
            rel.append(t.translate((-tw / 2, v)))
        rel.append(cs_union([rect(-14.0, 13.05, -2.2, 13.85), rect(2.2, 13.05, 14.0, 13.85), circle((0, 13.45), 0.9, 16)]))
        self.flat("WALL-SIGN-words", self.gA[1], ext(g, 0, 1.4) + ext(cs_union(rel), 1.35, 2.0), group="walls")
        pic = [(fr, 0.6)] + (D.loaf() if k == "A" else D.teapot())
        self.flat("WALL-SIGN-picture", self.gA[0], ext(g, 0, 1.4) + union([ext(D.open_(c ^ g, 0.2), 1.35, 1.4 + t) for c, t in pic]), group="walls")
        self.say("cornice")

    def crest(self):
        """The showpiece over the cornice, flat: the builder's name and the year."""
        if self.k == "A":                                       # a ribbon unrolled, a tablet and a great bow over it
            t, tw = D.text("DONNELLY", 6.6, thin=0.95, gap=1.15)
            y, yw = D.text("1889", 5.0, thin=0.85, gap=0.95)
            bn = rect(-tw / 2 - 3.0, 0.8, tw / 2 + 3.0, 11.0)
            x = tw / 2 + 3.0
            tail = D.mirror(poly([(x - 0.1, 0.0), (x + 10.5, 0.0), (x + 7.6, 4.0), (x + 10.5, 8.0), (x - 0.1, 8.0)]))
            fold = D.mirror(poly([(x, 0.0), (x, 0.8), (x - 4.0, 0.8)]))
            tab = D._seg_head(yw + 6.4, 9.4, 1.8).translate((0, 10.6))
            xs = yw / 2 + 3.2
            scr = D.mirror(D.band([(xs - 0.4, 17.8), (xs + 3.4, 16.4), (xs + 5.2, 13.0), (xs + 9.0, 11.6), (xs + 11.6, 13.2), (xs + 10.2, 15.2), (xs + 8.8, 14.0)], [0.6, 0.95, 1.1, 1.1, 1.0, 0.8, 0.55]))
            o, r = D.bow((0, 21.6), 1.75, 16)
            tl = D.mirror(D.band([(0.4, 21.0), (3.6, 19.6), (xs - 0.6, 19.4), (xs + 2.6, 18.6)], [0.7, 1.0, 1.0, 0.5]))
            whole = cs_union([bn, tail, fold, tab, scr, o, tl])
            gnd = whole.offset(1.5, RND, 2.0, 32).offset(-0.7, RND, 2.0, 32) ^ rect(-60, 0, 60, 60)
            gnd = cs_union([CS([p]) for p in gnd.to_polygons() if poly(p).area() > 0 and len(p) > 2 and _ccw(p)])
            rl = [((bn - bn.offset(-0.8, MIT, 4.0)) + t.translate((-tw / 2, 2.6)), 0.8), ((tail - tail.offset(-0.7, MIT, 4.0)), 0.6), ((tab - tab.offset(-0.75, MIT, 4.0)) + y.translate((-yw / 2, 12.3)), 0.8),
                  (scr - bn, 1.0), (tl - tab.offset(0.4, MIT, 4.0) - o.offset(0.3, RND, 2.0, 16), 0.8), (r, 1.4)]
        else:                                                   # the peacock, its tail spread over the name
            t, tw = D.text("BRANDT", 6.4, thin=0.95, gap=1.1)
            y, yw = D.text("1891", 4.6, thin=0.85, gap=0.9)
            Lb = tw / 2 + 3.0
            bn = rect(-Lb, 0, Lb, 10.2)
            wing = D.mirror(poly([(Lb - 0.1, 0), (Lb + yw / 2 + 3.6, 0), (Lb + yw / 2 + 3.6, 4.6), (Lb + 4.0, 7.4), (Lb - 0.1, 8.6)]))
            c = (0.0, 9.0)
            fw, fe, fk = D.fan(c, 18.2, 11, 6, 174, w=3.1, r0=2.4, short=0.24, t=1.0)
            web = cs_union([(circle(c, q + 0.42, 64) - circle(c, q - 0.42, 64)) for q in (9.6,)])      # a rib from feather to feather
            tips = [(18.2 * (1 - (0.24 if j % 2 else 0)) + 1.0, a) for j, a in enumerate(np.linspace(6, 174, 11))]
            back = cs_union([circle((c[0] + (r_ - 2.6) * math.cos(math.radians(a)), c[1] + (r_ - 2.6) * math.sin(math.radians(a))), 3.0, 28) for r_, a in tips]) + (circle(c, 16.4, 64) ^ rect(-60, 9, 60, 60))
            bird = D.peacock((0.5, 9.6), 1.22)
            halo = bird.offset(0.7, RND, 2.0, 16)
            sd = D.mirror(sum_([D.feather((Lb + 0.4, 1.8 + 1.8 * j), 14 + 9 * j, 6.4 - 0.9 * j, 1.9)[0] for j in range(2)]))
            gnd = (cs_union([bn, wing, back]) ^ rect(-60, 0, 60, 60))
            lim = gnd.offset(-0.4, RND, 2.0, 24)
            rl = [((bn - bn.offset(-0.8, MIT, 4.0)) + t.translate((-tw / 2, 1.9)), 0.8), ((wing - wing.offset(-0.7, MIT, 4.0)) + (sd ^ wing.offset(-0.9, MIT, 4.0)), 0.8),
                  (((fw + (web ^ rect(-60, 11.4, 60, 60))) - fk - halo - bn) ^ lim, 0.6), ((fe - fk - halo) ^ lim, 1.0), (bird - circle((0.5 - 1.75 * 1.22, 9.6 + 10.5 * 1.22), 0.34, 10) - bn.offset(-0.8, MIT, 4.0), 1.4)]
        bx = gnd.bounds()
        i_ = gnd.offset(-1.8, MIT, 4.0) ^ rect(-60, 12.0, 60, 60)
        self.back = (i_ - i_.offset(-0.5, MIT, 4.0)) + (cs_union([rect(q - 0.2, 12.0, q + 0.2, 60) for q in np.arange(-32, 33, 4.0)]) ^ i_)      # its seams, seen from the roof
        foot = rect(bx[0] + 4.0, -1.2, bx[2] - 4.0, 0.4)
        m = ext(gnd + foot, 0, 1.4) + union([ext(D.open_(c_ ^ gnd, 0.2), 1.35, 1.4 + h) for c_, h in rl])
        return _main(m), foot

    # -------------------------------------------------------------- what is hung on the front and the rear
    def street(self):
        k, f = self.k, FC["front"]
        for nm, u, wd, sd, word in SHOPS[k]:
            L, h = wd + (2.0 if k == "A" else 1.8), 6.6
            g = rect(-L / 2, 0, L / 2, h)
            t, tw = D.text(word, 4.7 if word != "LAUNDRY" else 4.5, thin=0.82, wide={"DELI": 1.12, "LAUNDRY": 0.94}.get(word, 1.0), gap={"DELI": 1.4, "LAUNDRY": 0.85}.get(word, 0.95))
            assert tw < L - 2.4, (word, tw, L)
            rel = [rect(-L / 2, 0, L / 2, 0.6), rect(-L / 2, h - 0.6, L / 2, h), t.translate((-tw / 2, (h - (4.7 if word != "LAUNDRY" else 4.5)) / 2))]
            if word in ("DELI", "BARBER", "TAILOR"):
                for s in (-1, 1):
                    x = s * (tw / 4 + L / 4 - 0.2)
                    if word == "DELI":
                        rel.append(D.bow((x, 3.5), 0.72, 14)[1] + D.mirror(D.band([(0.2, 0), (0.9, -1.0), (0.5, -2.0)], 0.4)).translate((x, 3.4)))
                    else:
                        rel.append(circle((x, h / 2), 0.7, 14) if word == "BARBER" else poly([(x - 1.0, h / 2), (x, h / 2 - 1.3), (x + 1.0, h / 2), (x, h / 2 + 1.3)]))
            self.flat("SIGN-" + nm, _at(f.A, u, ZF + 26.05), ext(g, 0, 1.4) + ext(cs_union(rel), 1.35, 2.0), group="street")
            if nm == AWN[k]:
                self.awning(nm, u, wd + 1.6)
        pw = G
        if k == "A":                                            # the door's hood and the stoop between its cheeks
            sh = D._seg_head(21.6, 8.6, 2.6).mirror((0, 1)).translate((43, 0))
            z = 33.45
            m = slab(sh, z + 1.2, z + 3.4) + slab(sh.offset(-0.8, MIT, 4.0) + rect(33, -2, 53, 0), z, z + 1.21)
            m = m ^ box([0, -20, 0], [W, -0.0, 90])
            prof = poly([(0.1, 0.5), (6.4, 0.5), (6.4, -0.6), (4.6, -1.8), (3.4, -3.6), (2.9, -5.4), (0.1, -7.9)]) + circle((1.95, -5.6), 1.45, 24)
            for x in (33.1, 52.9):
                m = m + ext(prof, -0.9, 0.9).transform(np.array([[0, 0, 1.0, x], [-1.0, 0, 0, 0], [0, 1.0, 0, z]]))
            o, r = D.bow((0, 0), 0.8, 14)
            self.add("DOOR-HOOD", "Tin", _main(m), P=print_flip(), group="stoop")
            st = union([box([35.0, -3.2 * (3 - j) - 0.4, pw - 0.5], [51.0, -0.05, pw + 1.6 * (j + 1)]) for j in range(3)])
            ck = poly([(0.05, -0.5), (12.0, -0.5), (12.0, 1.6), (10.6, 3.0), (8.6, 3.4), (6.4, 5.2), (4.0, 6.7), (0.05, 6.9)]) + (circle((10.9, 1.7), 1.7, 28) ^ rect(0, -0.5, 20, 9))
            st = st + union([(ext(ck, -1.1, 1.1) - ext(circle((10.9, 1.7), 0.8, 16), -3, -0.7) - ext(circle((10.9, 1.7), 0.8, 16), 0.7, 3)).transform(np.array([[0, 0, 1.0, x], [-1.0, 0, 0, 0], [0, 1.0, 0, pw]])) for x in (34.0, 52.0)])
            self.add("STOOP", "Trim", _main(st - self.street_door), group="stoop")
            self.pock.append(slab(rect(32.9, -12.2, 53.1, 0), G - 0.5, 60))
        else:
            c = 10.6
            st = union([box([c - 7.6, -3.2 * (3 - j) - 0.4, pw - 0.5], [c + 7.6, -0.05, pw + 1.6 * (j + 1)]) for j in range(3)])
            ck = poly([(0.05, -0.5), (11.6, -0.5), (11.6, 1.8), (9.6, 1.8), (9.6, 3.4), (6.4, 3.4), (6.4, 5.0), (3.6, 5.0), (3.6, 6.4), (0.05, 6.4)])
            slot = []
            for s, nm in ((-1, "l"), (1, "r")):
                x = c + s * 8.4
                st = st + ext(ck, -1.0, 1.0).transform(np.array([[0, 0, 1.0, x], [-1.0, 0, 0, 0], [0, 1.0, 0, pw]]))
                # an iron rail, flat: it steps down with the cheek; its foot goes into a slot
                r_ = poly([(2.5, 6.45), (3.65, 6.45), (3.65, 5.05), (6.45, 5.05), (6.45, 3.45), (9.65, 3.45), (9.65, 1.85), (11.4, 1.85), (11.4, 11.2), (10.2, 12.4), (9.0, 11.6), (3.6, 14.2), (2.5, 14.2)])
                hole = cs_union([rect(a, b, a + 1.75, 30) for a, b in ((4.3, 6.1), (7.1, 4.5))]) ^ poly([(0.5, 0), (9.0, 0), (9.0, 10.3), (3.6, 12.9), (0.5, 12.9)])
                r_ = r_ - hole + circle((10.4, 12.6), 1.35, 20)
                ft = rect(2.7, 3.7, 4.1, 6.6) + rect(9.8, 0.4, 11.1, 2.0)
                A = np.array([[0, 0, 1.0, x - 0.8], [-1.0, 0, 0, 0], [0, 1.0, 0, pw]])
                self.add("STOOP-RAIL-" + nm, "Iron", ext(r_ + ft, 0, 1.6).transform(A), A=A, group="stoop")
                slot.append(ext(ft.offset(0.16, MIT, 4.0), -0.14, 1.74).transform(A))
            self.add("STOOP", "Trim", _main(st - union(slot) - self.street_door), group="stoop")
            self.pock.append(slab(rect(c - 9.55, -11.75, c + 9.55, 0), G - 0.5, 60))
        self.escapes()
        self.boxes()
        self.say("street")

    def awning(self, nm, u, L):
        """A striped awning, printed face down: the stripes, then the cloth, its cheeks and the scalloped edge."""
        k = self.k
        a0, a1 = (1.05, ZF + 26.0), (10.2, 26.0)                 # its top and front edges: (out, up)
        th = math.atan2(a0[1] - a1[1], a1[0] - a0[0])
        c, s = math.cos(th), math.sin(th)
        A = np.array([[1.0, 0, 0, u], [0, -c, s, -a0[0]], [0, -s, -c, a0[1]]])
        ln = math.hypot(a1[0] - a0[0], a0[1] - a1[1])
        sec = lambda pts: ext(poly(pts), -L / 2, L / 2).transform(np.array([[0, 0, 1.0, u], [-1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
        n0 = np.array([-s, -c]) * 0.6                            # into the cloth, in (out, up)
        t0, t1 = np.array(a0) + n0, np.array(a1) + n0
        n1 = n0 / 0.6 * 1.2
        m = sec([t0, t0 + n1, t1 + n1, t1])
        m = m + sec([(a0[0], t0[1] - 0.1), (a0[0], t0[1] - 2.6), (a0[0] + 2.2, t0[1] - 1.9), (a0[0] + 2.2, t0[1] - 1.0)])
        drop = 2.9
        m = m + sec([(a1[0] - 1.4, a1[1] - 0.2), (a1[0] - 1.4, a1[1] - drop), (a1[0] - 0.2, a1[1] - drop), (a1[0] - 0.2, a1[1] - 0.5)])
        ed = poly([(a0[0], t0[1] - 0.3), (a0[0], t0[1] - 2.6), (a0[0] + 1.4, t0[1] - 3.4), (a1[0] - 0.3, a1[1] - 1.7), (a1[0] - 0.3, a1[1] - 0.5)])
        for x in (-L / 2 + 0.6, L / 2 - 0.6):
            m = m + ext(ed, x - 0.6, x + 0.6).transform(np.array([[0, 0, 1.0, u], [-1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
        p = 3.0 if k == "A" else 4.1
        n, q = D._fit(L, p)
        if n % 2 == 0:
            n, q = n + 1, L / (n + 1)
        cut = []
        for j in range(n):                                      # the edge: round scallops, or points
            x = -L / 2 + q * (j + 0.5)
            cut.append((circle((x, a1[1] - drop + 1.0), q / 2 + 0.12, 24) + rect(x - q / 2, a1[1] - drop + 1.0, x + q / 2, 99)) if k == "A" else
                       (poly([(x - q / 2, a1[1] - drop + 1.4), (x, a1[1] - drop), (x + q / 2, a1[1] - drop + 1.4)]) + rect(x - q / 2, a1[1] - drop + 1.39, x + q / 2, 99)))
        F = np.array([[1.0, 0, 0, u], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])
        m = m - box([u - L, -a0[0], 0], [u + L, 9, 90])
        m = m - ext(rect(-L, 0, L, a1[1] - 0.8) - cs_union(cut), a1[0] - 1.6, a1[0] + 1).transform(F)
        st = ext(cs_union([rect(-L / 2 + q * j, 0.0, -L / 2 + q * (j + 1), ln) for j in range(0, n, 2)]), 0.0, 0.65).transform(A)
        st = st - box([u - L, -a0[0], 0], [u + L, 9, 90])
        self.add("AWNING-" + nm, "Trim", m + st, A=A, group="street", change=(0.6, "Green" if k == "A" else "Bloom"), render=[("Trim", st - m), ("Green" if k == "A" else "Bloom", m)])

    def escapes(self):
        """Front and rear: three landings each, a drop ladder drawn up on the lowest, and at the rear a ladder to the roof."""
        k, d = self.k, FLIGHT[self.k]
        s = k.lower()
        L1, L2, L3 = D.landing(s, d, 0, gate=GATE[k]), D.landing(s, -d, d), D.landing(s, 0, -d, slot=-13.0)
        z0 = ZU[0] + 0.1                                        # the drop ladder, drawn up against the lowest landing's rail
        drop = D.ladder(24.0)
        up = D.ladder(ZP + 5.0 - (ZU[2] + D.LT - 0.75))
        turn = lambda m, r: m.rotate([0, 0, 180]).translate([W, DP, 0]) if r else m
        for r, nm in ((0, "front"), (1, "rear")):
            for i, m in enumerate((L1, L2, L3)):
                self.add(f"ESCAPE-{nm}-{i + 2}", "Iron", turn(m.translate([43.0, 0, ZU[i]]), r), group="escape")
            A = np.array([[1.0, 0, 0, 43.0 + GATE[k]], [0, 0, -1.0, -D.LD - 0.35], [0, 1.0, 0, z0]])
            if r:
                A = np.array([[-1.0, 0, 0, W - 43.0 - GATE[k]], [0, 0, 1.0, DP + D.LD + 0.35], [0, 1.0, 0, z0]])
            self.add(f"LADDER-{nm}", "Iron", drop.transform(A), A=A, group="escape")
        A = np.array([[-1.0, 0, 0, W - 43.0 + 13.0], [0, 0, 1.0, DP + 1.03], [0, 1.0, 0, ZU[2] + D.LT - 0.75]])
        self.add("LADDER-roof", "Iron", up.transform(A), A=A, group="escape")

    def boxes(self):
        """Flower boxes under three of the front windows, standing on the string courses."""
        k = self.k
        for i, (f, x) in enumerate(((0, 69.0), (1, 17.0), (2, 69.0)) if k == "A" else ((0, 14.0), (1, 72.0), (2, 14.0))):
            z = ZU[f]
            L = 10.4
            m = box([-L / 2, -4.6, 0], [L / 2, -0.35, 3.5]) + box([-L / 2 - 0.4, -5.0, 2.5], [L / 2 + 0.4, -2.75, 3.5])
            m = m - union([box([q - 0.25, -9, 0.6], [q + 0.25, -4.3, 2.0]) for q in np.linspace(-L / 2 + 1.4, L / 2 - 1.4, 6)])
            lv, bl = D.flowers(L - 0.4, seed=i + (3 if k == "A" else 9), z=3.4, hmax=3.0)
            lv, bl = lv.translate([0, -3.75, 0]), bl.translate([0, -3.75, 0])
            q = _main(((m + lv + bl) ^ box([-9, -9, 0], [9, -2.6, 20])) + m).translate([x, 0, z])
            self.add(f"FLOWERS-{i + 1}", "Green", q, group="street", change=(5.0, "Bloom"), render=_bycolour(q, z + 5.0, "Green", "Bloom"), foot=True)


def _ccw(p):
    p = np.asarray(p)
    x, y = p[:, 0], p[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) > 0


def sum_(cs):
    return cs_union(list(cs))


# ------------------------------------------------------------------ the roofs
def _roof(h):
    k = h.k
    deck = OUT.offset(-T - 0.2, MIT, 4.0)
    z, zt = ZR, ZR + 2.2
    seams = cs_union([rect(-1, y - 0.4, W + 1, y + 0.4) for y in np.arange(9.0, DP - 4, 11.0)]) ^ deck.offset(-0.6, MIT, 4.0)
    m = slab(deck, z, zt) + slab(seams, zt - 0.01, zt + 0.4)
    m = m - slab(cs_union([rect(x - 1.7, y - 1.7, x + 1.7, y + 1.7) for x, y in POSTS]), z - 1, z + 1.3)
    vent = lambda x, y, q=1.3, t=7.0: M.cylinder(1.4, 2.6, 2.6, 24).translate([x, y, zt - 0.01]) + M.cylinder(t, q, q, 20).translate([x, y, zt]) + M.cylinder(1.2, q + 0.1, q + 0.6, 20).translate([x, y, zt + t - 1.2]) - M.cylinder(3.0, 0.7, 0.7, 14).translate([x, y, zt + t - 2.0])
    sk = []

    def put(name, colour, q, x, y, turn=0.0, foot=False, sink=0.8, **kw):
        q = q.rotate([0, 0, turn]).translate([x, y, zt - sink])
        sk.append(slab((q ^ box([-9, -9, zt - sink - 1], [300, 300, zt + 0.5])).project().offset(0.16, MIT, 4.0), zt - sink, zt + 40))
        return h.add(name, colour, q, group=kw.pop("group", "roof"), foot=foot, **kw)
    crs = (lambda cs, a, b: brick_a(cs, CS(), a, b)) if k == "A" else (lambda cs, a, b: brick_b(cs, CS(), a, b))
    if k == "A":
        put("CHIMNEY-1", "Brick", D.stack(6.0, 12.0, 25.0, crs, 3, "a"), 5.6, 25.0, foot=True)
        put("CHIMNEY-2", "Brick", D.stack(6.0, 9.0, 23.0, crs, 2, "a"), W - 5.6, 101.0, foot=True)
        # the stair's bulkhead: matched boards, a door to the front, a tin lid
        w, d = 15.0, 21.0
        body = M.hull_points([(x, y, q) for x in (-w / 2, w / 2) for y, q in ((-d / 2, 0), (d / 2, 0), (-d / 2, 23.0), (d / 2, 11.0))])
        bv = cs_union([rect(q - 0.2, 0, q + 0.2, 40) for q in np.arange(-d / 2 + 2.1, d / 2 - 1, 2.1)])
        for s in (-1, 1):
            body = body - ext(bv, 0, 3).transform(np.array([[0, 0, float(s), s * (w / 2 - 0.35)], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
        dr = rect(-4.4, 1.2, 4.4, 20.0)
        body = body - ext(dr.offset(0.3, MIT, 4.0) - dr, -0.6, 1).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -d / 2], [0, 1.0, 0, 0]])) - \
            ext(cs_union([rect(-3.2, 2.6, 3.2, 8.6), rect(-3.2, 10.0, 3.2, 18.4)]) - cs_union([rect(-3.2, 14.0, 3.2, 14.8), rect(-0.4, 10, 0.4, 19)]), -0.5, 1).transform(np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -d / 2], [0, 1.0, 0, 0]]))
        put("BULKHEAD", "Wood", body, 43.0, 60.0)
        th = math.atan2(12.0, d)
        A = np.array([[1.0, 0, 0, 43.0], [0, math.cos(th), math.sin(th), 60.0 - d / 2], [0, -math.sin(th), math.cos(th), zt - 0.8 + 23.0]])
        ln = d / math.cos(th)
        rf = rect(-w / 2 - 1.2, -1.6, w / 2 + 1.2, ln + 1.0)
        h.add("BULKHEAD-lid", "Roof", (ext(rf, 0.02, 1.2) + ext(cs_union([rect(q - 0.45, -1.6, q + 0.45, ln + 1.0) for q in (-6.9, -2.3, 2.3, 6.9)]), 1.15, 1.9)).transform(A), A=A, group="roof")
        # a gabled skylight
        w, d = 13.0, 21.0
        kb = box([-w / 2, -d / 2, 0], [w / 2, d / 2, 3.4]) + box([-w / 2 - 0.5, -d / 2 - 0.5, 2.8], [w / 2 + 0.5, d / 2 + 0.5, 3.8])
        gb = M.hull_points([(x, y, q) for y in (-d / 2, d / 2) for x, q in ((-w / 2, 3.7), (w / 2, 3.7), (-0.5, 9.4), (0.5, 9.4))])
        a = math.atan2(5.7, w / 2 - 0.5)
        pn = []
        for s in (-1, 1):
            B = np.array([[0, -s * math.cos(a), s * math.sin(a), s * w / 2], [1.0, 0, 0, 0], [0, math.sin(a), math.cos(a), 3.7]])
            pn.append(ext(cs_union([rect(-d / 2 + 1.0 + 3.9 * j, 1.2, -d / 2 + 4.0 + 3.9 * j, 7.4) for j in range(5)]), -0.6, 2).transform(B))
        put("SKYLIGHT", "Iron", kb + (gb - union(pn)) + box([-0.8, -d / 2, 9.2], [0.8, d / 2, 10.0]), 66.0, 98.0 - 6.0)
        m = m + vent(28.0, 24.0) + vent(58.0, 22.0, 1.6, 6.0) + vent(34.0, 84.0, 1.2, 6.0)
        # the water tank: two brick piers, a frame of beams, a plank floor, the drum, its roof
        x, y = 21.0, 99.0
        for s, nm in ((-1, "l"), (1, "r")):
            put(f"TANK-pier-{nm}", "Brick", crs(rect(-2.4, -9.6, 2.4, 9.6), 0, 10.0) + slab(rect(-2.8, -10.0, 2.8, 10.0), 9.0, 10.0), x + s * 7.4, y)
        zb = zt - 0.8 + 10.0
        ib = union([box([x - 11.4, y + q - 1.3, zb], [x + 11.4, y + q + 1.3, zb + 0.8]) + box([x - 11.4, y + q - 0.6, zb + 0.7], [x + 11.4, y + q + 0.6, zb + 2.0]) + box([x - 11.4, y + q - 1.3, zb + 1.9], [x + 11.4, y + q + 1.3, zb + 2.7]) for q in (-7.4, 0, 7.4)])
        ib = ib + union([box([x + s - 0.8, y - 7.4, zb], [x + s + 0.8, y + 7.4, zb + 2.7]) for s in (-10.0, 0.0, 10.0)])
        h.add("TANK-beams", "Iron", ib, group="roof")
        zp = zb + 2.72
        fl = circle((x, y), 12.4, 12)
        gr = cs_union([rect(x - 13, y + q - 0.18, x + 13, y + q + 0.18) for q in np.arange(-10.6, 12, 2.4)])
        h.add("TANK-floor", "Wood", slab(fl, zp, zp + 1.0) + slab(fl - gr, zp + 0.99, zp + 1.4) - slab(circle((x, y), 10.75, 48), zp + 0.8, zp + 3), group="roof")
        zd = zp + 0.82
        rung = union([box([x + 9.6, y - 1.9, zd + 2.2 + 2.6 * j], [x + 11.6, y + 1.9, zd + 3.2 + 2.6 * j]) for j in range(5)]) if False else M()
        h.add("TANK", "Wood", D.tank().translate([x, y, zd]) + rung, group="roof")
        h.add("TANK-roof", "Roof", D.tank_cap().translate([x, y, zd + 17.02]), group="roof")
    else:
        put("CHIMNEY-1", "Brick", D.stack(6.0, 11.0, 24.0, crs, style="b"), W - 5.6, 25.0, foot=True)
        put("CHIMNEY-2", "Brick", D.stack(6.0, 9.0, 22.0, crs, style="b"), 5.6, 100.0, foot=True)
        # the bulkhead: a little gabled house with its door to the side and a round light in the gable
        w, d = 17.0, 19.0
        body = M.hull_points([(x, y, q) for y in (-d / 2, d / 2) for x, q in ((-w / 2, 0), (w / 2, 0), (-w / 2, 15.0), (w / 2, 15.0), (0, 21.0))])
        hz = cs_union([rect(-20, q - 0.12, 20, q + 0.12) for q in np.arange(1.9, 21, 1.9)])
        for s in (-1, 1):
            body = body - ext(hz, 0, 3).transform(np.array([[0, 0, float(s), s * (w / 2 - 0.3)], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
            fr = np.array([[1.0, 0, 0, 0], [0, 0, float(s), s * (d / 2 - 0.3)], [0, 1.0, 0, 0]])
            dr = rect(-4.2, 0.0, 4.2, 15.4)
            body = body - ext(hz - (dr.offset(1.0, MIT, 4.0) if s < 0 else CS()), 0, 3).transform(fr)
            if s < 0:
                body = body - ext((dr.offset(0.3, MIT, 4.0) - dr) + cs_union([rect(q - 0.2, 0.8, q + 0.2, 14.6) for q in (-2.1, 0, 2.1)]), -0.3, 3).transform(fr) + \
                    ext(cs_union([rect(-4.2, v, 2.6, v + 1.0) for v in (3.0, 11.6)]) + circle((3.2, 7.4), 0.6, 12), 0.2, 0.8).transform(fr)
            else:
                body = body - ext(circle((0, 14.2), 2.6, 28) - rect(-0.4, 9, 0.4, 19) - rect(-4, 13.8, 4, 14.6), -0.4, 3).transform(fr)
        put("BULKHEAD", "Wood", body, 43.0, 60.0)
        a = math.atan2(6.0, w / 2)
        ln = w / 2 / math.cos(a)
        for s, nm in ((-1, "l"), (1, "r")):
            A = np.array([[0, -s * math.cos(a), s * math.sin(a), 43.0 + s * w / 2], [1.0, 0, 0, 60.0], [0, math.sin(a), math.cos(a), zt - 0.8 + 15.0]])
            if np.linalg.det(A[:, :3]) < 0:
                A = np.array([[0, -s * math.cos(a), s * math.sin(a), 43.0 + s * w / 2], [-1.0, 0, 0, 60.0], [0, math.sin(a), math.cos(a), zt - 0.8 + 15.0]])
            e = ln - 0.75 if s < 0 else ln + 2.0
            sh = rect(-d / 2 - 1.2, -1.5, d / 2 + 1.2, e)
            lap = cs_union([rect(-d / 2 - 1.2, q, d / 2 + 1.2, q + 1.35) for q in np.arange(-1.5, e - 0.8, 1.75)]) ^ sh
            q = (ext(sh, 0.02, 1.2) + ext(lap, 1.15, 1.6)).transform(A)      # the second sheet laps over the ridge
            h.add("BULKHEAD-roof-" + nm, "Roof", q, A=A, group="roof")
        # a hipped skylight
        w = 15.0
        kb = box([-w / 2, -w / 2, 0], [w / 2, w / 2, 3.2]) + box([-w / 2 - 0.5, -w / 2 - 0.5, 2.6], [w / 2 + 0.5, w / 2 + 0.5, 3.6])
        py = M.hull(slab(rect(-w / 2, -w / 2, w / 2, w / 2), 3.5, 3.6) + slab(rect(-1.6, -1.6, 1.6, 1.6), 9.6, 9.7))
        a = math.atan2(6.1, w / 2 - 1.6)
        pn = []
        for j in range(4):
            B = np.array([[1.0, 0, 0, 0], [0, math.cos(a), -math.sin(a), -w / 2], [0, math.sin(a), math.cos(a), 3.6]])
            q = (poly([(-6.3, 1.1), (6.3, 1.1), (1.9, 6.9), (-1.9, 6.9)]) - rect(-0.45, 0, 0.45, 9) - rect(-3.6, 0, -2.75, 9) - rect(2.75, 0, 3.6, 9))
            pn.append(ext(D.open_(q, 0.3), -0.6, 2).transform(B).rotate([0, 0, 90.0 * j]))
        put("SKYLIGHT", "Iron", kb + (py - union(pn)) + M.cylinder(1.6, 1.6, 1.0, 16).translate([0, 0, 9.6]), 24.0, 98.0)
        m = m + vent(20.0, 14.0) + vent(66.0, 14.0, 1.6, 6.0) + vent(54.0, 80.0, 1.2, 6.0)
        # the pigeon loft: two rows of round-headed holes over landing boards, a run at the end, birds on the roof
        w, d = 27.0, 14.0
        lf = M.hull_points([(x, y, q) for x in (-w / 2, w / 2) for y, q in ((-d / 2, 0), (d / 2, 0), (-d / 2, 17.0), (d / 2, 12.0))])
        F = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -d / 2], [0, 1.0, 0, 0]])
        hl = cs_union([D._arch(2.5, 3.8, "round", -10.8 + 3.7 * i).translate((0, v)) for i in range(4) for v in (4.6, 11.0)])
        run = rect(3.2, 1.4, 12.2, 14.8)
        lf = lf - ext(hl, -0.9, 1).transform(F) - ext(run - cs_union([rect(q - 0.42, 0, q + 0.42, 20) for q in (5.4, 7.7, 10.0)] + [rect(0, q - 0.42, 20, q + 0.42) for q in (5.4, 9.8)]), -0.9, 1).transform(F)
        lf = lf + union([M.hull_points([(x, -d / 2 + 0.3, v - 1.5) for x in (-12.6, 1.8)] + [(x, -d / 2 - q, v) for x in (-12.6, 1.8) for q in (-0.3, 1.8)] + [(x, -d / 2 - q, v - 0.6) for x in (-12.6, 1.8) for q in (-0.3, 1.8)]) for v in (4.5, 10.9)])
        vg = cs_union([rect(q - 0.2, 0, q + 0.2, 40) for q in np.arange(-d / 2 + 2.0, d / 2 - 1, 2.0)])
        for s in (-1, 1):
            lf = lf - ext(vg, 0, 3).transform(np.array([[0, 0, float(s), s * (w / 2 - 0.3)], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
        vg = cs_union([rect(q - 0.2, 0, q + 0.2, 40) for q in np.arange(-w / 2 + 2.1, w / 2 - 1, 2.1)])
        lf = lf - ext(vg, 0, 3).transform(np.array([[-1.0, 0, 0, 0], [0, 0, 1.0, d / 2 - 0.3], [0, 1.0, 0, 0]]))
        lx, ly = 60.0, 100.0
        put("LOFT", "Wood", lf, lx, ly)
        a = math.atan2(5.0, d)
        A = np.array([[1.0, 0, 0, lx], [0, math.cos(a), math.sin(a), ly - d / 2], [0, -math.sin(a), math.cos(a), zt - 0.8 + 17.0]])
        ln = d / math.cos(a)
        rf = rect(-w / 2 - 1.2, -2.4, w / 2 + 1.2, ln + 1.0)
        q = ext(rf, 0.02, 1.2) + ext(cs_union([rect(-w / 2 - 1.2, -2.4 + 4.5 * j, w / 2 + 1.2, -2.4 + 4.5 * j + 3.9) for j in range(4)]) ^ rf, 1.15, 1.6)
        for x, y, t in ((-9.4, 1.4, 20), (-4.6, 3.0, 200), (3.6, 1.0, -30), (9.0, 9.6, 80), (-2.6, 10.4, 150)):
            q = q + D.pigeon(1.3).rotate([0, 0, t]).translate([x, y, 1.0])
        h.add("LOFT-roof", "Roof", _main(q).transform(A), A=A, group="roof")
        # the wash line in its two sockets, and tomatoes in troughs
        A = np.array([[1.0, 0, 0, 43.0], [0, 0, -1.0, 27.0], [0, 1.0, 0, zt + 0.6]])
        wl = D.wash_line(46.0, 19.5)
        h.add("WASH-LINE", "Trim", wl.transform(A), A=A, group="roof")
        for s in (-1, 1):
            sk.append(box([43.0 + s * 23.0 - 1.4, 24.6, zt - 1.05], [43.0 + s * 23.0 + 1.4, 27.2, zt + 9]))
        m = m + union([box([43.0 + s * 23.0 - 3.0, 23.0, zt - 0.01], [43.0 + s * 23.0 + 3.0, 28.8, zt + 1.0]) for s in (-1, 1)])
        for i, (x, y) in enumerate(((27.0, 46.0), (60.0, 47.0))):      # tomatoes in troughs, bushy, the fruit on top
            tb = M.hull(box([-6.2, -2.2, 0], [6.2, 2.2, 0.1]) + box([-6.8, -2.8, 3.0], [6.8, 2.8, 3.4])) + box([-7.2, -3.2, 2.7], [7.2, 3.2, 3.4])
            rng = np.random.default_rng(5 + i)
            lv = [box([-6.2, -2.2, 3.3], [6.2, 2.2, 4.4])]
            for q_ in np.linspace(-5.4, 5.4, 7):
                for v in (-1.5, 1.5):
                    c = np.array([q_ + rng.uniform(-0.3, 0.3), v + rng.uniform(-0.2, 0.2)])
                    lv.append(M.hull(M.cylinder(0.1, 1.5, 1.5, 9).translate([c[0], c[1], 3.3]) + M.cylinder(0.1, 0.8, 0.8, 9).translate([c[0], c[1], 4.9])).rotate([0, 0, 0]))
            to = [M.sphere(1.05, 12).translate([q_ + rng.uniform(-0.2, 0.2), v, 5.5]) + M.cylinder(1.0, 0.8, 0.95, 12).translate([q_, v, 4.4]) for q_, v in ((-4.8, 1.0), (-2.7, -1.1), (-0.6, 1.2), (1.5, -1.0), (3.4, 1.1), (5.2, -0.9))]
            q = _main(tb + union(lv) + union(to))
            put(f"TOMATOES-{i + 1}", "Green", q, x, y, change=(5.0, "Bloom"), render=_bycolour(q.translate([x, y, zt - 0.8]), zt - 0.8 + 5.0, "Green", "Bloom"))
    h.add("ROOF", "Roof", _main(m - union(sk)), group="roof")
    h.say("roof")


# ------------------------------------------------------------------ the pavement and the yard
def _site(h):
    k = h.k
    pv = "Trim" if k == "A" else "Paving"
    y0, y1 = -FRONT, DP + YARD
    lot = rect(0, y0, W, y1)

    def item(name, colour, m, x, y, turn=0.0, foot=False, sink=0.6, **kw):
        q = m.rotate([0, 0, turn]).translate([x, y, G - sink])
        h.pock.append(slab((q ^ box([-9, -60, G - sink - 1], [300, 300, G + 0.4])).project().offset(0.16, MIT, 4.0), G - sink, 60))
        r = _bycolour(q, G - sink + kw["change"][0], colour, kw["change"][1]) if kw.get("change") else None
        return h.add(name, colour, q, group="extras", foot=foot, render=r, **kw)
    # -- the yard's board fence: one piece round three sides, a gate in the back
    fo = rect(0.6, DP + 0.4, W - 0.6, y1 - 0.6)
    ring = (fo - fo.offset(-1.5, MIT, 4.0)) - rect(2.2, 0, W - 2.2, DP + 3)
    zt = G + (15.0 if k == "A" else 14.0)
    f = slab(ring, G - 1.0, zt)
    rails = (fo.offset(-1.4, MIT, 4.0) - fo.offset(-2.3, MIT, 4.0)) - rect(2.0, 0, W - 2.0, DP + 3)
    f = f + union([M.hull(slab(rails, a + 0.9, a + 1.8)) if False else slab(rails, a + 0.9, a + 1.8) + slab((fo.offset(-1.4, MIT, 4.0) - fo.offset(-1.85, MIT, 4.0)) - rect(2.0, 0, W - 2.0, DP + 3), a + 0.4, a + 0.91) for a in (G + 2.2, zt - 4.4)])
    faces = [(Facade((W - 0.6, y1 - 0.6), (0.6, y1 - 0.6)), W - 1.2), (Facade((0.6, y1 - 0.6), (0.6, DP + 0.4)), YARD - 1.0), (Facade((W - 0.6, DP + 0.4), (W - 0.6, y1 - 0.6)), YARD - 1.0)]
    rng = np.random.default_rng(4 if k == "A" else 8)
    for fc, L in faces:
        gr, tp = [], []
        if k == "A":                                            # upright boards, their tops uneven
            n, p = D._fit(L, 2.9)
            for j in range(n):
                gr.append(rect(p * j - 0.22, 0, p * j + 0.22, 40))
                t = rng.uniform(0.0, 1.5)
                tp.append(rect(p * j, zt - t, p * (j + 1), 60))
            f = f - fc.place(ext(cs_union(tp), -1.6, 1.0))
        else:                                                   # boards laid level between posts, a flat cap
            gr += [rect(0, G + 2.3 * j - 0.12, L, G + 2.3 * j + 0.12) for j in range(1, 6)]
            f = f + fc.place(ext(cs_union([rect(max(0.0, q - 0.8), G - 1.0, min(L, q + 0.8), zt) for q in np.linspace(0.8, L - 0.8, 7 if L > 60 else 4)]), -0.2, 0.5))
        f = f - fc.place(ext(cs_union(gr), -0.35, 0.02 if k == "B" else 1.0))
        f = f - fc.place(ext(cs_union(gr), -2.0, -1.2).translate([0, 0, 0])) if k == "A" else f
    if k == "B":
        f = f + slab((fo.offset(0.5, MIT, 4.0) - fo.offset(-1.9, MIT, 4.0)) - rect(2.6, 0, W - 2.6, DP + 3) - rect(-1, 0, 100, DP + 0.4), zt - 0.01, zt + 0.9)
    gt = Facade((W - 0.6, y1 - 0.6), (0.6, y1 - 0.6))
    gx = 20.0 if k == "A" else 57.7
    gate = rect(gx, G + 0.6, gx + 11.0, zt - 1.7)
    f = f - gt.place(ext(gate.offset(0.3, MIT, 4.0) - gate, -0.5, 2)) + gt.place(ext(cs_union([rect(gx + 0.4, v, gx + 8.0, v + 1.1) for v in (G + 2.4, zt - 5.0)]) + rect(gx + 9.0, G + 6.0, gx + 10.2, G + 7.4), -0.3, 0.5))
    f = f ^ slab(rect(0, 0, W, y1), 0, 90)
    h.add("FENCE", "Wood", _main(f), group="extras")
    h.pock.append(slab((f ^ slab(rect(-9, 0, 300, 300), G - 1.1, G + 0.3)).project().offset(0.16, MIT, 4.0), G - 1.0, 90))

    # -- the yard and the street
    can, heap = D.ash_can(), D.ash_can(lid=False)
    if k == "A":
        for i, (x, y, q) in enumerate(((58.0, DP + 6.0, can), (66.4, DP + 5.2, heap), (74.4, DP + 6.4, can))):
            item(f"ASH-CAN-{i + 1}", "Iron", q, x, y, 20 * i, foot=True)
        w, d = 19.0, 12.0                                       # the privy: two doors, a moon in each, a lean-to roof
        pr = M.hull_points([(x, y, q) for x in (-w / 2, w / 2) for y, q in ((-d / 2, 0), (d / 2, 0), (-d / 2, 20.6), (d / 2, 17.0))])
        F = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, -d / 2], [0, 1.0, 0, 0]])
        for s in (-1, 1):
            dr = rect(s * 4.7 - 3.6, 1.2, s * 4.7 + 3.6, 17.6)
            moon = circle((s * 4.7, 14.6), 1.35, 24) - circle((s * 4.7 + 0.75, 14.9), 1.1, 24)
            pr = pr - ext((dr.offset(0.32, MIT, 4.0) - dr) + moon + cs_union([rect(s * 4.7 + q - 0.18, 2.0, s * 4.7 + q + 0.18, 12.2) for q in (-1.8, 0, 1.8)]), -0.6, 1).transform(F)
            pr = pr - ext(cs_union([rect(q - 0.2, 0, q + 0.2, 40) for q in np.arange(-4, 5, 2.0)]), 0, 3).transform(np.array([[0, 0, float(s), s * (w / 2 - 0.35)], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
        px, py = 16.0, y1 - 9.6
        item("PRIVY", "Wood", pr, px, py)
        a = math.atan2(3.6, d)
        A = np.array([[1.0, 0, 0, px], [0, math.cos(a), math.sin(a), py - d / 2], [0, -math.sin(a), math.cos(a), G - 0.6 + 20.6]])
        ln = d / math.cos(a)
        h.add("PRIVY-roof", "Roof", (ext(rect(-w / 2 - 1.0, -1.6, w / 2 + 1.0, ln + 0.6), 0.02, 1.2) + ext(cs_union([rect(q - 0.45, -1.6, q + 0.45, ln + 0.6) for q in np.linspace(-w / 2 - 0.4, w / 2 + 0.4, 6)]), 1.15, 1.8)).transform(A), A=A, group="extras")
        cb = M.hull_points([(x, y, q) for x in (-8, 8) for y, q in ((-4.4, 0), (4.4, 0), (-4.4, 6.0), (4.4, 9.4))]) - union([box([q - 0.22, -9, 0.8], [q + 0.22, -4.1, 5.4]) for q in np.arange(-6, 7, 2.0)])
        a = math.atan2(3.4, 8.8)
        item("COAL-BIN", "Wood", cb + (box([-8.4, 0.35, 0], [8.4, 9.9, 1.0]).rotate([math.degrees(a), 0, 0]).translate([0, -4.4, 5.6]) - box([-0.2, -9, 5], [0.2, 9, 20])), 74.0, y1 - 8.2)
        item("CRATES-1", "Wood", D.crate(full=1) + D.crate().translate([0, 0, 0]), 9.0, -5.4, foot=True)
        item("CRATES-2", "Wood", D.crate() + D.crate(full=1).rotate([0, 0, 14]).translate([0.2, 0.1, 4.9]), 57.6, -5.2, 6, foot=True)
        br = union([M.cylinder(4.1, 2.6, 3.3, 28), M.cylinder(4.1, 3.3, 2.6, 28).translate([0, 0, 4.0])]) + union([M.cylinder(0.8, 3.0 if q in (0.0, 7.3) else 3.35, 3.0 if q in (0.0, 7.3) else 3.35, 28).translate([0, 0, q]) for q in (0.0, 2.4, 4.9, 7.3)])
        item("BARREL", "Wood", br - M.cylinder(2, 2.1, 2.1, 24).translate([0, 0, 7.3]), 18.4, -5.6, foot=True)
        hatch = (69.0, -11.2)
    else:
        for i, (x, y, q) in enumerate(((60.0, DP + 5.6, heap), (68.2, DP + 6.2, can))):
            item(f"ASH-CAN-{i + 1}", "Iron", q, x, y, 30 * i, foot=True)
        bn = box([-11, -4, 5.4], [11, 4, 6.8]) + box([-10.4, -3.4, 0], [10.4, 3.4, 5.5])      # two wash tubs on a boarded stand, a board in one
        for f in (-1, 1):
            bn = bn - union([box([q - 0.22, min(f * 3.05, f * 9), 0.9], [q + 0.22, max(f * 3.05, f * 9), 4.6]) for q in np.arange(-8.4, 9, 2.1)])
        for s in (-1, 1):
            tb = M.cylinder(4.4, 3.4, 4.0, 28).translate([s * 5.4, 0, 6.7]) + M.cylinder(0.8, 4.2, 4.2, 28).translate([s * 5.4, 0, 10.3]) + M.cylinder(0.8, 3.85, 3.95, 28).translate([s * 5.4, 0, 7.8]) - M.cylinder(3, 3.0, 3.2, 28).translate([s * 5.4, 0, 9.4])
            bn = bn + tb
        wb = box([-2.2, -0.7, 0], [2.2, 0.7, 8.2]) - union([box([-1.5, -2, 2.6 + 0.9 * j], [1.5, -0.3, 3.05 + 0.9 * j]) for j in range(5)])
        bn = bn + wb.rotate([-14, 0, 0]).translate([5.4, 0.2, 8.6])
        item("WASH-TUBS", "Wood", bn, 66.0, y1 - 13.0)
        pu = M.cylinder(1.4, 3.0, 3.0, 24) + M.cylinder(11.0, 1.7, 1.5, 20) + M.cylinder(1.0, 2.1, 2.1, 20).translate([0, 0, 8.6]) + M.sphere(1.7, 20).translate([0, 0, 11.4])      # the yard's water tap, a trough before it
        pu = pu + M.hull(box([-0.8, -3.6, 7.0], [0.8, -3.2, 8.0]) + box([-0.8, -0.6, 6.0], [0.8, -0.2, 9.4])) + box([-3.6, -9.4, 0], [3.6, -2.4, 3.4]) - box([-2.7, -8.5, 1.4], [2.7, -3.3, 9.0]) + box([-1.0, -3.2, 0], [1.0, 0, 1.4])
        item("WATER-TAP", "Iron", _main(pu), 18.0, y1 - 9.0, foot=True)
        item("CRATES-1", "Wood", D.crate(full=1), 56.6, -5.4, -8, foot=True)
        item("CRATES-2", "Wood", D.crate() + D.crate().rotate([0, 0, -10]).translate([0, 0, 4.9]), 33.0, DP + 5.6, foot=True)
        bh = box([-8.6, -2.4, 4.6], [8.6, 2.4, 6.0]) + union([box([s * 6.6 - 0.9, -2.0, 0], [s * 6.6 + 0.9, 2.0, 5.0]) for s in (-1, 1)]) + box([-6.6, -0.6, 1.4], [6.6, 0.6, 4.8])
        item("BENCH", "Wood", bh, 32.4, -4.6, P=print_flip())
        hatch = (76.0, -11.6)
    # the cellar doors
    hx, hy = hatch
    cd = M.hull_points([(x, y, q) for x in (-6.4, 6.4) for y, q in ((-4.6, 0), (4.6, 0), (-4.6, 1.6), (4.6, 3.4))])
    a = math.atan2(1.8, 9.2)
    B = np.array([[1.0, 0, 0, 0], [0, math.cos(a), -math.sin(a), -4.6], [0, math.sin(a), math.cos(a), 1.6]])
    lf = cs_union([rect(s * 3.1 - 2.6, 0.9, s * 3.1 + 2.6, 8.5) for s in (-1, 1)])
    cd = cd - ext(lf.offset(0.3, MIT, 4.0) - lf, -0.5, 2).transform(B) + ext(cs_union([(circle((s * 1.7, 4.7), 1.0, 20) - circle((s * 1.7, 4.7), 0.42, 12)) for s in (-1, 1)] + [rect(s * 3.1 - 1.8, v, s * 3.1 + 1.8, v + 0.8) for s in (-1, 1) for v in (1.9, 6.7)]), -0.1, 0.5).transform(B)
    item("CELLAR-DOORS", "Iron", cd, hx, hy)

    # -- the slab: kerb and gutter, flags on the pavement, brick or slabs in the yard, a drained court in each light shaft
    ln = []
    n, p = D._fit(W, 12.3 if k == "A" else 14.3)
    for j in range(1, n):
        ln.append(rect(p * j - 0.32, y0 + 5.0, p * j + 0.32, 0))
    ln += [rect(0, v - 0.32, W, v + 0.32) for v in ((-14.0, -7.0) if k == "A" else (-10.6,))]
    ln.append(rect(0, y0 + 4.4, W, y0 + 5.0))
    n, p = D._fit(W, 21.5)
    kj = cs_union([rect(p * j - 0.3, y0 - 1, p * j + 0.3, y0 + 4.6) for j in range(1, n)])
    yd = rect(0, DP, W, y1)
    if k == "A":                                                # the yard: broad slabs, a gutter down the middle
        yl = cs_union([rect(0, v - 0.32, W, v + 0.32) for v in np.arange(DP + 12, y1, 12.0)] + [rect(x - 0.32, DP + 12 * j, x + 0.32, DP + 12 * (j + 1)) for j in range(4) for x in np.arange(8.0 + 7.0 * (j % 2), W, 17.0)])
    else:                                                       # brick on edge, laid in squares
        q = 6.0
        yl = []
        for i in range(int(W / q) + 1):
            for j in range(int(YARD / q) + 1):
                a, b = q * i, DP + q * j
                yl += [rect(a - 0.25, b, a + 0.25, b + q), rect(a, b - 0.25, a + q, b + 0.25)] + [rect(a + 2.0 * t - 0.2, b, a + 2.0 * t + 0.2, b + q) if (i + j) % 2 else rect(a, b + 2.0 * t - 0.2, a + q, b + 2.0 * t + 0.2) for t in (1, 2)]
        yl = cs_union(yl)
    ct = cs_union([rect(a, YA + 6 * j - 0.3, b, YA + 6 * j + 0.3) for a, b in ((0, BITE), (W - BITE, W)) for j in range(1, 7)])
    dr = cs_union([circle((x, 61.0), 2.3, 28) for x in (4.6, W - 4.6)])
    joints = cs_union(ln) + kj + (yl ^ yd.offset(-0.4, MIT, 4.0)) + (ct - dr.offset(0.6, MIT, 4.0)) + (dr.offset(0.35, RND, 2.0, 28) - dr) + cs_union([rect(x - 1.5, 61 + v - 0.25, x + 1.5, 61 + v + 0.25) for x in (4.6, W - 4.6) for v in (-1, 0, 1)])
    m = slab(lot - rect(-1, y0 - 1, W + 1, y0 + 1.6), 0, G) + slab(rect(0, y0, W, y0 + 1.7), 0, 1.6)
    m = m - slab(joints - OUT, G - 0.4, G + 1)
    # sills before the shops, the steps at the two yard doors
    for nm, u, wd, sd, _ in SHOPS[k]:
        m = m + box([u - wd / 2 - 0.9, -3.0, G - 0.1], [u + wd / 2 + 0.9, 0.2, ZF - 0.05])
    m = m + box([37.0, DP - 0.2, G - 0.1], [49.0, DP + 4.0, G + 1.3])
    ringseat = OUT.offset(0.15, MIT, 4.0) - OUT.offset(-T - 0.25, MIT, 4.0)
    m = m - slab(ringseat, 2.0, 60) - slab(cs_union([rect(x - 2.9, y - 2.6, x + 2.9, y + 2.6) for x, y in POSTS]), 2.0, 60) - slab(cs_union([rect(a - 0.2, 0.5, b + 0.2, 5.4) for a, b in {"A": ((30.8, 36.3), (49.7, 55.2)), "B": ((17.0, 21.1), (50.1, 53.4))}[k]]), 2.0, 60)
    room = OUT.offset(-9.5, MIT, 4.0)
    room = room - cs_union([rect(0, y - 2.5, W, y + 2.5) for y in (30.0, 90.0)])
    m = m - slab(room, -1, 60)
    if h.pock:
        m = m - union(h.pock)
    # the keys under the edge that meets the other house
    x = W if k == "A" else 0.0
    for y in (-13.0, DP + 26.0):
        m = m - slab(_key(x, y).offset(0.15, MIT, 4.0), -1, 1.6)
        if k == "A":
            h.add("KEY-" + ("street" if y < 0 else "yard"), "Iron", slab(_key(x + 0.03, y), 0.0, 1.4), group="foundation")
    h.add("GROUND", pv, _main(m), group="foundation")
    h.say("ground")


def _key(x, y):
    return D.mirror(poly([(0, -2.0), (0, 2.0), (6.0, 4.0), (6.0, -4.0)])).translate((x, y))


def build(which="AB"):
    kit = Kit(NAME, COLORS, RENDER_MAT)
    for k in which:
        h = House(kit, k)
        h.walls()
        h.belts()
        h.top()
        h.street()
        _roof(h)
        _site(h)
    kit.drop_specks()
    return kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUTD = os.path.join(HERE, "..", "..", "out", "donnelly")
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
    kit.render_npz(os.path.join(OUTD, "donnelly.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUTD, "kit"), layer=0.2)
        slice_check(os.path.join(OUTD, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
