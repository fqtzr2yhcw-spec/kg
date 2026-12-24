"""The Thistledown: an original HO-scale (1:87.1) storybook cottage; building 124, the house pilot of the city and factory
batch. Its ornament is hoarch.storybook.

A cottage of the 1920s storybook style, built so that nothing in it is straight, and all of it on purpose: a tall thin front
gable, a long low house whose back roof comes nearly to the ground, a leaning stair turret under a tall pointed hat in the
corner between them with the front door at its foot, a crooked field-stone chimney and a kitchen wing, in a planted garden
behind a moat with a humped bridge.

Walls: rough trowelled plaster, one ring for the ground storey and one piece on its own floor for everything above it (three
gables and the turret). Odd field stones push out through the plaster and climb the corners.

Roofs: shingles in wandering courses on ridges that sag. They are cut where the slopes flatten out: the steep tops are hollow
and print upright; the eaves have flat soffits and drop over pegs on the wall tops. The courses run level at the cut, so the
joint is just another course.

Cornices: at the joint, snail-shell joist ends under a crooked log; at the eaves, a hewn beam grown over with ivy under
toadstool corbels; the turret has both as rings let into its wall.

Windows: frames of boughs with crazy diamond leads below, toadstool frames above, burdock leaves over the attic lights.

No part needs a brim: the chimney comes in short lengths with tenons, and what stands on a narrow foot has a thin sheet of its
own to peel off.

usage: python3 -m hoarch.buildings.thistledown [check] [export]
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import JoinType, Manifold as M

from hoarch import storybook as S
from hoarch.core import Facade, box, circle, cs_union, inv34, poly, rect, slab, union
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block

NAME = "The Thistledown"
COLORS = {"Plaster": "#E6DFCB", "Timber": "#4F3F24", "Shingle": "#6F5034", "Shutters": "#950051", "Stone": "#8C8D8F", "Caps": "#AE835B",
          "Ivy": "#057748", "Water": "#0078BF", "Lawn": "#3F8E43", "Earth": "#7D6556", "Path": "#A6A9AA", "Thistle": "#AE96D4", "Pots": "#9D432C",
          "Windows_Doors": "#4F3F24", "Windows_Leaves": "#950051"}
RENDER_MAT = {"Plaster": "plaster", "Timber": "timber", "Shingle": "shingle", "Shutters": "shutters", "Stone": "fieldstone", "Caps": "caps", "Ivy": "ivy",
              "Water": "water", "Lawn": "lawngreen", "Earth": "earth", "Path": "path", "Thistle": "thistle", "Pots": "pots", "Windows_Doors": "timber",
              "Windows_Leaves": "shutters", "Glass": "glass"}
PALETTE = {"plaster": ["#E6DFCB", 0.92, 0.0], "timber": ["#4F3F24", 0.8, 0.0], "shingle": ["#6F5034", 0.75, 0.0], "shutters": ["#950051", 0.8, 0.0],
           "fieldstone": ["#8C8D8F", 0.9, 0.0], "caps": ["#AE835B", 0.75, 0.0], "ivy": ["#057748", 0.8, 0.0], "water": ["#0078BF", 0.25, 0.0],
           "lawngreen": ["#3F8E43", 0.9, 0.0], "earth": ["#7D6556", 0.95, 0.0], "path": ["#A6A9AA", 0.9, 0.0], "thistle": ["#AE96D4", 0.8, 0.0],
           "pots": ["#9D432C", 0.8, 0.0]}
VIEWS = {"hero": [-34, 15, 70, 0.69, [0, -6, -14]], "front": [0, 7, 85, 0.66, [0, 0, -8]], "rear": [152, 20, 70, 0.68, [0, 0, -10]],
         "door": [-14, 10, 85, None, [112, 56, 40], 330], "aerial": [-28, 42, 60, 0.86, [0, 0, -10]], "right": [48, 16, 70, 0.80, [0, 0, -14]],
         "bridge": [-24, 20, 85, None, [122, 34, 20], 260], "table": [20, 24, 85, None, [196, 66, 22], 300], "back": [168, 16, 85, None, [150, 160, 40], 420],
         "gable": [-22, 8, 85, None, [72, 56, 92], 330], "west": [-70, 14, 85, None, [42, 90, 40], 420]}

# ------------------------------------------------------------------ the plan and the heights
G = 9.0                                            # the garden
ZF = 13.0                                          # the plinth's top: the ground floor
S1 = ZJ = 44.0                                     # the upper floor
ZE = 200.0                                         # (the gables run up to the ridges: no level eave)
T = 3.0
FX0, FX1, FY0, FY1 = 42.0, 104.0, 56.0, 130.0      # the tall front gable
MX0, MX1, MY0, MY1 = 80.0, 184.0, 84.0, 168.0      # the long house
WX0, WX1, WY0, WY1 = 184.0, 228.0, 98.0, 154.0     # the kitchen wing
TC, TR = (121.0, 80.0), 17.0                       # the stair turret
TB = 15.0                                          # its wall drawn in behind the cornice rings
ZT = 67.0                                          # the hat's soffit
SW, SE, SM, SR, SK = 40.0, 35.0, 46.0, 31.0, 34.0  # soffits: front gable west and east, long house front and rear, the wing
CUTF, CUTM = 49.0, 55.0                            # where the tops leave the eaves
RF = S.Roof("y", FY0, FY1, FX0, FX1, (SW, SE), 143.0, ridge=0.46, sag=7.5, twist=2.5, over=(8.0, 8.0), rake=(6.0, 6.0), power=(2.2, 2.2),
            wave=1.8, cut=CUTF, seed=3)
RM = S.Roof("x", MX0, MX1, MY0, MY1, (SM, SR), 121.0, ridge=0.42, sag=11.0, twist=3.0, over=(8.0, 8.5), rake=(6.0, 6.0), power=(1.83, 1.97),
            wave=1.9, cut=CUTM, seed=4)
RK = S.Roof("x", WX0, WX1, WY0, WY1, (SK, SK), 86.0, ridge=0.5, sag=6.0, twist=-2.0, over=(7.0, 7.0), rake=(0.0, 6.0), power=(1.8, 1.8),
            wave=1.7, cut=None, seed=6, lift=2.0)
CS1 = rect(FX0, FY0, FX1, FY1) + rect(MX0, MY0, MX1, MY1) + rect(WX0 - 2.0, WY0, WX1, WY1) + circle(TC, TR, 96)
FRONT = Block("front", [(FX0, FY0), (FX1, FY0), (FX1, FY1), (FX0, FY1)], ZF, S1)
MAIN = Block("long house", [(MX0, MY0), (MX1, MY0), (MX1, MY1), (MX0, MY1)], ZF, S1)
WING = Block("wing", [(WX0, WY0), (WX1, WY0), (WX1, WY1), (WX0, WY1)], ZF, S1)
TURRET = Block("turret", [(TC[0] + TR * math.cos(a), TC[1] + TR * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)], ZF, S1)
BLOCKS = [FRONT, MAIN, WING, TURRET]
FS, FE, FN, FW = (Facade(a, b) for a, b in (((FX0, FY0), (FX1, FY0)), ((FX1, FY0), (FX1, MY0)), ((FX1, FY1), (FX0, FY1)), ((FX0, FY1), (FX0, FY0))))
MS, ME, MN, MW = (Facade(a, b) for a, b in (((MX0, MY0), (MX1, MY0)), ((MX1, MY0), (MX1, MY1)), ((MX1, MY1), (MX0, MY1)), ((MX0, MY1), (MX0, FY1))))
KS, KE, KN = (Facade(a, b) for a, b in (((WX0, WY0), (WX1, WY0)), ((WX1, WY0), (WX1, WY1)), ((WX1, WY1), (WX0, WY1))))


def _drum(az, D):
    """A flat facade standing off the turret's axis by D, facing azimuth az, u = 0 on its middle."""
    a = math.radians(az)
    n = np.array([math.cos(a), math.sin(a)])
    u = np.array([-n[1], n[0]])
    c = np.array(TC) + n * D
    return Facade(tuple(c), tuple(c + u))


FD = _drum(-90.0, 17.6)                            # the front door's face
JOINT = dict(pitch=6.4, margin=0.0, layers=[dict(kind="course", h=3.4, orn="snailjoist"), dict(kind="crown", h=3.2, orn="crookedlog")])
EAVE = dict(pitch=9.5, margin=0.0, layers=[dict(kind="course", h=3.0, orn="ivybeam"),
                                           dict(kind="bed", h=5.0, brackets=dict(style="toadstool", t=1.9, h=5.0))])


def _windows():
    """[(storey, facade, name, u, v, spec, kind)]: every window is drawn for its own crooked hole."""
    cb, ct, ll = S.casement_bough, S.casement_toadstool, S.light_leaf
    return [
        (1, FS, "front", 29.0, 18.6, cb([(-9.2, 0), (9.0, -0.8), (9.4, 13.4), (-8.6, 14.6)], 1.2, 1), "window"),
        (1, FW, "west-1", 54.0, 17.4, cb([(-5.6, 0), (5.4, 0.5), (5.1, 11.4), (-5.3, 10.7)], 1.0, 2), "window"),
        (1, FW, "west-2", 21.5, 17.6, cb([(-5.3, 0.3), (5.6, -0.4), (5.4, 10.6), (-5.0, 11.4)], 1.0, 3), "window"),
        (1, MS, "south", 80.5, 17.8, cb([(-8.4, 0), (8.6, 0.6), (8.0, 13.2), (-8.0, 12.2)], 1.2, 4), "window"),
        (1, MW, "yard", 23.0, 17.0, cb([(-5.8, 0.2), (5.8, 0), (5.4, 10.4), (-5.6, 11.0)], 1.0, 5), "window"),
        (1, KS, "kitchen", 32.4, 16.8, cb([(-4.9, 0), (4.9, 0.4), (4.7, 7.8), (-4.7, 7.4)], 0.9, 6), "window"),
        (1, KE, "east", 28.0, 18.0, cb([(-7.2, 0.4), (7.0, 0), (6.5, 12.2), (-6.7, 12.8)], 1.1, 7), "window"),
        (1, MN, "back-1", 85.0, 16.3, cb([(-6.6, 0), (6.6, 0.2), (6.3, 6.0), (-6.3, 5.7)], 0.7, 8, 2.7), "window"),
        (1, MN, "back-2", 38.0, 16.3, cb([(-6.4, 0.2), (6.6, 0), (6.2, 5.8), (-6.2, 6.0)], 0.7, 9, 2.7), "window"),
        (2, FS, "gable", 28.0, 55.0, ct([(-5.9, 0), (6.0, 0.7), (5.0, 15.4), (-4.9, 14.6)], 1.1, 11), "window"),
        (2, FS, "attic", 28.3, 85.0, ll([(-2.7, 0), (2.6, 0.3), (1.9, 7.2), (-2.0, 7.0)], 1.0, 12), "window"),
        (2, FN, "north", 41.5, 54.0, ct([(-4.4, 0.4), (4.2, 0), (3.8, 11.0), (-4.0, 11.6)], 0.9, 13), "window"),
        (2, ME, "loft", 36.0, 88.8, ll([(-2.6, 0), (2.6, 0.2), (2.0, 5.6), (-2.1, 5.4)], 0.8, 14), "window"),
        (1, KE, "kitchen-loft", 28.0, 49.5, ll([(-2.8, 0.2), (2.7, 0), (2.1, 7.0), (-2.2, 7.4)], 1.0, 15), "window"),
        (2, _drum(-50.0, 16.45), "stair-1", 0.0, 47.0, ll([(-3.2, 0), (3.2, 0.5), (2.7, 6.6), (-2.8, 6.0)], 1.0, 16), "window"),
        (2, _drum(-128.0, 16.45), "stair-2", 0.0, 47.5, ll([(-3.2, 0.4), (3.2, 0), (2.8, 5.8), (-2.7, 6.4)], 1.0, 17), "window"),
        (1, FD, "front-door", 0.0, ZF, S.door_storybook(12.4, 22.0, 1), "door"),
        (1, KN, "kitchen-door", 24.0, ZF, S.door_kitchen(9.0, 17.6, 2), "door"),
    ]


def _openings():
    """The same windows as hoarch.audit wants them: on their blocks' walls."""
    walls = {id(f): (b, e) for b, fs in ((FRONT, (FS, FE, FN, FW)), (MAIN, (MS, ME, MN, MW)), (WING, (KS, KE, KN))) for e, f in enumerate(fs)}
    out = []
    for (st, f, name, u, v, sp, kind) in _windows():
        b, e = walls.get(id(f), (TURRET, 0 if "stair-1" in name else 1))
        out.append(SimpleNamespace(name=name, kind=kind, block=b, edge=e, u=u, v0=v - b.z0, spec=dict(cut=sp["cut"], landing=sp["seat"])))
    return out


SHUTTERS = [  # facade, u of the lower left corner, v, width, height, seed, sense (which side hangs)
    (FS, 12.0, 18.6, 5.2, 14.0, 1, -1), (FS, 40.9, 18.0, 5.2, 13.2, 2, 1),
    (FW, 42.0, 17.6, 4.6, 10.4, 3, -1), (FW, 61.9, 17.8, 4.6, 10.8, 4, 1), (FW, 9.6, 17.8, 4.6, 10.6, 5, -1), (FW, 29.6, 17.4, 4.6, 10.2, 6, 1),
    (MS, 65.4, 17.8, 5.0, 11.8, 7, -1), (MS, 91.8, 18.4, 5.0, 12.4, 8, 1),
    (KE, 13.9, 18.4, 4.8, 11.8, 9, -1), (KE, 37.6, 18.0, 4.8, 11.6, 10, 1)]

STONES = [  # facade, [(u, v, r), ...], seed: field stones pushed through the plaster
    (FS, [(5.4, 27.0, 2.2), (6.2, 32.0, 1.8)], 1), (FS, [(53.4, 22.0, 2.4), (55.0, 27.4, 2.0), (51.8, 31.8, 1.7)], 2),
    (FW, [(38.4, 19.6, 1.9), (37.8, 25.0, 1.6)], 3),
    (MW, [(8.2, 21.0, 2.1), (9.4, 26.0, 1.7)], 8), (MN, [(62.0, 18.6, 2.2), (57.0, 21.2, 1.7)], 6), (MN, [(12.0, 19.4, 2.3), (17.0, 17.4, 1.8)], 7),
    (KE, [(6.6, 21.4, 2.0), (6.0, 26.4, 1.6)], 9), (KE, [(49.4, 22.0, 2.3)], 10), (KN, [(8.2, 19.0, 2.1), (9.6, 24.0, 1.6)], 11),
    (FN, [(33.8, 21.0, 2.4), (29.8, 25.6, 1.8)], 12)]

OPENINGS = _openings()

CHIM = [(G - 1.0, 195.6, 91.0, 21.6, 13.2), (38.0, 195.4, 91.0, 21.0, 13.0), (48.0, 193.2, 91.2, 15.2, 12.8), (62.0, 192.6, 91.4, 14.0, 12.4),
        (92.0, 189.6, 91.6, 12.4, 11.8), (120.0, 194.2, 91.2, 11.6, 11.2), (137.0, 192.4, 91.4, 12.2, 11.8)]
CHCUT = (40.0, 62.0, 87.0, 112.0)                    # the chimney's joints; at 62 the roof's overhang comes down between two lengths


def _above(rf, zs0, zs1, gap=0.18):
    """What a roof takes up over its soffits, plus a hair: the room to clear in the walls and cornices below it."""
    o0, o1 = rf.b0 - rf.over[0] - 3, rf.b1 + rf.over[1] + 3
    mid = rf.b0 + (rf.b1 - rf.b0) * rf.ridge
    a0, a1 = rf.a0 - rf.rake[0] - 0.1, rf.a1 + rf.rake[1] + 0.1
    out = []
    for lo, hi, zs in ((o0, mid, zs0), (mid, o1, zs1)):
        out.append(box([a0, lo, zs], [a1, hi, 170.0]) if rf.axis == "x" else box([lo, a0, zs], [hi, a1, 170.0]))
    return union(out) - rf.inside(gap)


def _main(m):
    return max(m.decompose(), key=lambda c: c.volume())


def _bits(m, vmin=20.0):
    return [c for c in m.decompose() if c.volume() >= vmin]


def _keep(m, vmin=3.0):
    return union(_bits(m, vmin))


def _pegs(pts, z, w=1.5, L=3.6, h=1.4):
    """Pegs on a wall's top at (x, y, along x?) and their sockets."""
    p, s = [], []
    for (x, y, alongx) in pts:
        a, b = (L, w) if alongx else (w, L)
        p.append(box([x - a / 2, y - b / 2, z - 0.05], [x + a / 2, y + b / 2, z + h]))
        s.append(box([x - a / 2 - 0.18, y - b / 2 - 0.18, z - 1.0], [x + a / 2 + 0.18, y + b / 2 + 0.18, z + h + 0.2]))
    return union(p), union(s)


def _split(sol, z, up=True):
    """(below, above) a level."""
    hi, lo = sol.split_by_plane([0.0, 0.0, 1.0], z)
    return lo, hi


def _cyl(r, z0, z1):
    return M.cylinder(z1 - z0, r, r, 96).translate([TC[0], TC[1], z0])


class House:
    """The parts of the house, built once and shared by the kit."""

    def __init__(self, kit):
        self.kit = kit
        self.t0 = time.time()

    def say(self, *a):
        print(*a, round(time.time() - self.t0, 1), flush=True)

    # -------------------------------------------------------------- the roofs (the walls are cut to them)
    def roofs(self):
        kit = self.kit
        f, m, k = RF.solid(), RM.solid(), RK.solid()
        env_f = RF._core(-0.9)                                   # the front roof's room in the long house's
        env_m = RM._core(-0.9)
        chim = self.chim_env = box([MX1 + 0.1, 83.3, 0], [MX1 + 24.2, WY0, 47.0]) + box([MX1 + 0.1, 83.3, 46.0], [MX1 + 17.2, 98.6, 62.0]) + \
            M.hull_points([(x, y, z) for y in (83.3, 98.6) for x, z in ((MX1 + 0.1, 61.9), (MX1 + 0.1, 62.4), (MX1 + 17.2, 79.5), (MX1 + 17.2, 61.9))])
        f_lo, f_hi = _split(f - RF.inside(), CUTF)
        m_lo, m_hi = _split(m - RM.inside(), CUTM)
        drum = _cyl(TR + 0.7, 0, ZT + 0.2)

        def tie(rf, a0, a1, z, h=1.4):                           # a flat strip across the hollow, on the bed: it holds the two slopes and stops
            r = box([a0, 0, z], [a1, 300, z + h]) if rf.axis == "x" else box([0, a0, z], [300, a1, z + h])       # against the gable's wall
            return r ^ rf.inside(-0.5)
        # the ties clear the ribs behind the gables and butt against their backs: that stops the roof end to end; the gables fill its hollow
        top_f = _main(f_hi) + tie(RF, FY0 + 11.4, FY0 + 17.4, CUTF) + tie(RF, FY1 - 17.4, FY1 - 11.4, CUTF) + tie(RF, 90.0, 96.0, CUTF)
        top_m = (m_hi + tie(RM, MX1 - 16.4, MX1 - 10.4, CUTM) + tie(RM, 146.0, 152.0, CUTM)) - env_f - drum - chim
        self.dormers = []
        top_m = self.add_dormers(_main(top_m))
        self.top_f, self.top_m = _main(top_f), _main(top_m)
        # the eaves
        sf = f_lo - RF.soffit(0) - RF.soffit(1)
        sf = sf ^ (box([0, 0, SW], [70, 300, 90]) + box([70, 0, SE], [200, 300, 90]))
        west = _main(sf ^ box([0, 0, 0], [70, 300, 90]))
        east = _main((sf ^ box([85, 0, 0], [200, MY0 - 4.0, 90])) - _cyl(TR + 1.2, 0, 90) - FD.place(ext(rect(-10.0, 0, 10.0, 90), -9.0, 0.2)))
        sm = m_lo - RM.soffit(0) - RM.soffit(1)
        sm = sm ^ (box([0, 0, SM], [300, 115, 90]) + box([0, 115, SR], [300, 300, 90]))
        south = _main((sm ^ box([120, 0, 0], [300, 110, 90])) - _cyl(TR + 1.2, 0, 90) - chim - box([188.7, 70.0, 48.0], [195.0, 78.1, 48.6]))
        north = sm ^ box([0, 118, 0], [300, 300, 90])
        for x in (92.0, 118.0, 146.0, 172.0):                    # webs inside, down to the bed: it leans in over nothing without them
            north = north + (box([x - 0.9, 149.5, SR], [x + 0.9, 166.0, CUTM - 0.2]) ^ RM.inside(-0.4))
        north = _main(north - env_f)
        self.env_main_low = box([0, 100, SR - 0.1], [300, 300, CUTM]) ^ (RM._core(-0.9) - RM.inside(0.2))
        wing = (k - RK.inside()) - RK.soffit(0) - RK.soffit(1)
        wing = wing ^ box([WX0 + 0.12, 0, SK], [300, 300, 200])
        wing = _main(wing - (_above(RM, SM, SR, 0.3) ^ env_m) - chim - box([0, 0, 0], [WX0 + 0.12, 300, 200]))
        self.eaves = dict(west=west, east=east, south=south, north=north, wing=wing)
        # the hat
        hsol, hol, tip = S.hat(TC, 24.5, ZT, 71.0)
        hsol = hsol - hol - env_m
        hsol = _main(hsol)
        ball = M.sphere(2.0, 28).translate([tip[0], tip[1], tip[2] + 0.6]) + M.cylinder(3.2, 1.3, 0.7, 16).translate([tip[0], tip[1], tip[2] + 1.8]) + \
            self.neck(hsol, tip)
        self.hat = hsol + ball
        self.say("roofs")

    @staticmethod
    def neck(hsol, tip):
        """The hat's last few millimetres, thickened along its own lean so that the finial stands on something."""
        def disc(x, y, z, r):
            return [(x + r * math.cos(a), y + r * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 20, endpoint=False)]
        out, last = [], disc(tip[0], tip[1], tip[2] + 0.4, 1.35)
        for d, r in ((2.0, 1.5), (4.0, 1.75), (6.5, 1.9)):
            sec = hsol.slice(tip[2] - d)
            b = max(sec.decompose(), key=lambda c: c.area()).bounds()
            now = disc((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, tip[2] - d, r)
            out.append(M.hull_points(last + now))
            last = now
        return union(out)

    def add_dormers(self, top):
        """The dormers: swept up out of the slope in its own shingles, their fronts filled by a carved board with its light."""
        for i, (xc, yf, sgn, hw, zb, ze, zr, seed) in enumerate(((158.0, 90.6, -1, 7.6, 57.4, 67.0, 80.5, 21), (134.0, 146.2, 1, 8.2, 56.8, 66.5, 81.0, 22),
                                                                 (106.5, 147.0, 1, 6.4, 56.4, 63.5, 74.5, 23), (163.5, 146.6, 1, 6.0, 57.0, 64.0, 74.0, 24))):
            back = yf - sgn * 32.0
            a0, a1 = min(yf, back), max(yf, back)
            rk = (1.8, 0.0) if sgn < 0 else (0.0, 1.8)
            d = S.Roof("y", a0, a1, xc - hw, xc + hw, (ze - 3.2, ze - 3.2), zr, ridge=0.5 + 0.03 * (-1) ** i, sag=1.4, twist=0.8 * (-1) ** i, over=(2.0, 2.0), rake=rk,
                       power=(1.45, 1.45), wave=0.7, cut=None, pitch=2.0, seed=seed, edge=2.2)
            s = d.solid(da=0.36, ds=0.3)
            # the eaves' and the front's undersides run back to the wall at 45 degrees
            y0, y1 = (yf, back) if sgn < 0 else (back, yf)
            keep = [box([xc - hw, min(y0, y1), 0], [xc + hw, max(y0, y1), 200])]
            for sg in (-1, 1):
                x_ = xc + sg * hw
                keep.append(M.hull_points([(x_ - sg * 0.5, y, z) for y in (y0, y1) for z in (ze - 4.9, 200)] + [(x_ + sg * 3.2, y, z) for y in (y0, y1) for z in (ze - 1.2, 200)]))
            body = s ^ union(keep)
            for j in range(9):
                ya, yb = yf + sgn * 0.2 * j, yf + sgn * 0.2 * (j + 1)
                sl = box([xc - 20, min(ya, yb), 0], [xc + 20, max(ya, yb), 200])
                drop = 2.7 - 0.2 * j
                body = body + ((s ^ sl ^ box([xc - hw - 2.6, 0, 0], [xc + hw + 2.6, 300, 200])) - d._core(drop * 0.8))
            body = body ^ box([0, 0, 0], [300, 300, 200])
            body = body - RM.inside(0.0) - box([xc - 30, 0, 0], [xc + 30, 300, zb - 0.6 if sgn < 0 else 55.0])
            f = Facade((xc - 10, yf), (xc + 10, yf)) if sgn < 0 else Facade((xc + 10, yf), (xc - 10, yf))
            # the board and its light
            sec = d._core(2.9).transform(inv34(f.A)).slice(-0.5) ^ rect(10 - hw - 0.1, zb, 10 + hw + 0.1, 200)
            sec = max(sec.decompose(), key=lambda c: c.area())
            w = S.dormer_board(sec, zb, seed=seed)
            top = (top + body) - f.place(ext(sec.offset(0.12, JoinType.Miter, 4.0), 0.0, 9.0) + ext(w["cut"], -3.0, 1.0))
            self.dormers.append((f"dormer-{i}", f, w))
        return top

    # -------------------------------------------------------------- the walls
    def walls(self):
        kit = self.kit
        wins = self.wins = _windows()
        above = [_above(RF, SW, SE) - _cyl(TR + 1.5, 0, 200), _above(RM, SM, SR) - _cyl(TR + 1.5, 0, 200), _above(RK, SK, SK) - box([0, 0, 0], [WX0, 300, 300])]
        ab = union(above)
        # the ground storey: one ring
        w1 = S.plaster_wall(CS1, ZF, ZJ, T, seed=1, foot=ZF)
        drum = S.skin_ring(circle(TC, TR, 120), ZF, ZJ, lambda s, z: S.plaster_depth(s, z, 5, ZF), r=0.2)
        inner = CS1.offset(-T, JoinType.Miter, 4.0)
        w1 = w1 + ((_cyl(TR - 0.3, ZF, ZJ) - _cyl(TR - 4.0, ZF - 1, ZJ + 1)) - slab(CS1.offset(-T - 1.0, JoinType.Miter, 4.0), 0, 90)) + (drum - slab(inner, 0, 90))
        # the door's bay: a flat face standing out of the turret, round-topped
        door = next(w for w in wins if w[2] == "front-door")
        bay = door[5]["cut"].offset(3.6, JoinType.Round, 2.0, 48) ^ rect(-9.6, 0, 9.6, 60)
        w1 = w1 + (FD.place(ext(bay, -8.0, 0.0).translate([0, ZF, 0])) - _cyl(TR - 4.0, 0, 90))
        band_t = _cyl(TR + 6, ZJ - 6.6, ZJ + 1) - _cyl(TB, 0, 90)
        band_t = band_t ^ box([FX1 + 0.02, 0, 0], [150, MY0 - 0.02, 90])
        w1 = w1 - ab - band_t - box([MX1 + 0.02, 83.6, 0], [MX1 + 24.0, WY0 - 0.02, 90])       # (a flat seat for the chimney)
        self.band_t = band_t
        # the kitchen's gable stands on the same ring (its plaster changes under the gable's lowest timber)
        zg, inK = 36.6, RK.inside(0.2)
        w1 = w1 - box([WX1 - 0.36, WY0, zg], [WX1 + 3.0, WY1, 90])
        w1 = w1 + (S.plaster_face(KE, 0.0, WY1 - WY0, zg, 90.0, inK, T, 25) ^ box([0, WY0, 0], [300, WY1, 200]))
        for u in (17.0, 39.0):                                   # ribs up its back
            w1 = w1 + (KE.place(M.hull_points([(u + du, v, w) for du in (-1.0, 1.0) for v, w in ((ZF, -T + 0.1), (ZF, -T - 7.0), (74.0, -T + 0.1), (74.0, -T - 1.2))])) ^ inK) - \
                KE.place(ext(rect(u - 1.2, ZF - 1, u + 1.2, ZF + 1.6), -T - 1.7, -T - 0.02))     # (over the plinth's lip)
        w1 = w1 - self.eaves["east"] - self.eaves["east"].translate([0, 0, -0.16])
        pg, so = _pegs([(53.0, FY0 + 1.5, True), (92.0, FY0 + 1.5, True), (152.0, MY0 + 1.5, True), (MX1 - 1.5, 142.0, False), (MX0 + 1.5, 142.0, False)], ZJ)
        pg2, so2 = _pegs([(FX0 + 1.5, 70.0, False), (FX0 + 1.5, 114.0, False)], SW)
        pg3, so3 = _pegs([(98.0, MY1 - 1.5, True), (160.0, MY1 - 1.5, True)], SR)
        pg4, so4 = _pegs([(FX1 - 1.5, 61.0, False)], SE)
        pg5, so5 = _pegs([(218.0, WY0 + 1.5, True), (192.0, WY1 - 1.5, True)], SK)
        w1 = w1 + union([pg, pg2, pg3, pg4, pg5])
        self.sock1 = so
        self.eaves["west"] = self.eaves["west"] - so2
        self.eaves["north"] = self.eaves["north"] - so3
        self.eaves["east"] = self.eaves["east"] - so4
        self.eaves["wing"] = self.eaves["wing"] - so5

        # the upper storey: its floor, three gables, the turret's drum
        plan = (rect(FX0, FY0, FX1, FY1) + rect(MX0, MY0, MX1, 148.0)) ^ rect(0, 0, 300, 148.0)
        floor = slab(plan + rect(MX0, 140.0, MX0 + T, MY1) + rect(MX1 - T, 140.0, MX1, MY1), ZJ, SM) + _cyl(TR, ZJ, SM)
        inF, inM = RF.inside(0.2), RM.inside(0.2)
        room = inF ^ box([0, FY0, 0], [300, FY1, 200])
        room = room + (inM ^ box([MX0, 0, 0], [MX1, 300, 200])) + _cyl(TR + 2, 0, ZT)
        floor = floor ^ room
        gs = [S.plaster_face(FS, -4.0, 66.0, ZJ, 146.0, inF, T, 21),
              S.plaster_face(FN, -4.0, 66.0, ZJ, 146.0, inF ^ box([0, 0, 0], [MX0 + T, 300, 300]), T, 22),
              S.plaster_face(ME, -4.0, 88.0, ZJ, 126.0, inM, T, 23),
              S.plaster_face(MW, -4.0, 41.0, ZJ, 126.0, inM ^ (box([0, FY1, 0], [300, 300, 300]) + (inF ^ box([0, FY1 - 3.0, 0], [300, FY1 + 0.5, 300]))), T, 24)]
        # the front roof's rake runs on inside the long house: its end wall gives way to it (nothing of the wall is above it there)
        gs[3] = gs[3] - (box([0, FY1 + 0.02, 0], [300, FY1 + 6.2, 200]) - RF.inside(-0.2))
        # ribs up the gables' backs, so each stands on more than its own thickness
        ribs = []
        for fc, u, reg in ((FS, 14.0, inF), (FS, 42.0, inF), (FN, 56.0, inF), (ME, 24.0, inM), (ME, 48.0, inM)):
            ribs.append(fc.place(M.hull_points([(u + du, v, w) for du in (-1.0, 1.0) for v, w in ((ZJ, -T + 0.1), (ZJ, -T - 9.0), (ZJ + 46.0, -T + 0.1), (ZJ + 46.0, -T - 1.2))])) ^ reg)
        dr = (_cyl(TR - 0.3, ZJ, ZT) - _cyl(TR - 4.0, 0, 90)) + S.skin_ring(circle(TC, TR, 120), ZJ, ZT, lambda s, z: S.plaster_depth(s, z, 6), r=0.2)
        eave_band = _cyl(TR + 6, ZT - 8.5, ZT + 1) - _cyl(TB, 0, 90)
        dr = dr - eave_band + (_cyl(14.25, ZT - 0.1, ZT + 1.4) - _cyl(TR - 4.0, 0, 90))
        w2 = union([floor] + gs + ribs) - _cyl(TR - 0.5, SM, 200) + dr
        w2 = w2 - (self.sock1 ^ box([0, 0, 0], [300, 300, ZJ + 1.6]))
        pg6, so6 = _pegs([(150.0, MY0 + 1.5, True), (176.0, MY0 + 1.5, True)], SM)
        w2 = w2 + pg6
        self.eaves["south"] = self.eaves["south"] - so6
        for nm, q in (("front top", self.top_f), ("long top", self.top_m), ("wing", self.eaves["wing"])):
            print("  upper walls trimmed for", nm, round((w2 ^ q).volume(), 1), [round(v, 1) for v in (w2 ^ q).bounding_box()])
        w2 = w2 - self.eaves["wing"] - self.eaves["wing"].translate([-0.15, 0, 0]) - self.top_f - self.top_m - (RK._core(-1.05) ^ box([MX1 + 0.02, 0, 0], [300, 300, 200])) - box([MX1 + 0.02, 83.6, 0], [MX1 + 8.0, 98.4, 62.0])
        self.w1, self.w2 = w1, w2
        self.say("walls")

    # -------------------------------------------------------------- what is let into the walls
    def openings(self):
        kit = self.kit
        G_ = 0.16
        for (st, f, name, u, v, sp, kind) in self.wins:
            A = f.A.copy()
            A[:, 3] = f.world(u, v, 0.0)
            cut = ext(sp["cut"], -T - 1.6, 4.0) + ext(sp["seat"].offset(G_, JoinType.Round, 2.0, 24), 0.0, 5.0)
            if name.startswith("stair"):                          # a little bay of plaster behind the flat frame
                self.w2 = self.w2 + (ext(sp["seat"].offset(0.6, JoinType.Round, 2.0, 24), -3.0, 0.0).transform(A) - _cyl(TR - 3.0, 0, 99) - _cyl(TR + 6, ZT - 8.5, ZT + 9))
            cut = cut.transform(A)
            if st == 1:
                self.w1 = self.w1 - cut
            else:
                self.w2 = self.w2 - cut
            col = "Windows_Leaves" if kind == "door" else "Windows_Doors"
            zones = [("Glass", sp["glass"]), (col, sp["sash"]), ("Timber", sp["frame"])]
            kit.add(("DOOR-" if kind == "door" else "WIN-") + name, col, sp["insert"].transform(A), P=inv34(A), group="inserts" if st == 1 else "upper windows",
                    render=[(c, m.transform(A)) for c, m in zones], change=(sp["change"], "Timber") if kind == "door" else None)
        for name, f, sp in self.dormers:
            A = f.A
            zones = [("Glass", sp["glass"]), ("Windows_Doors", sp["sash"]), ("Timber", sp["frame"])]
            kit.add("WIN-" + name, "Windows_Doors", sp["insert"].transform(A), P=inv34(A), group="dormers", render=[(c, m.transform(A)) for c, m in zones])
        for i, (f, u, v, w, h, seed, sense) in enumerate(SHUTTERS):
            m, cs = S.shutter(w, h, seed, sense)
            for q in self.wins:
                if q[1] is f and q[0] == 1:
                    c_ = q[5]["seat"].offset(0.2, JoinType.Round, 2.0, 16).translate((q[3] - u, q[4] - v))
                    m, cs = m - ext(c_, -1.0, 9.0), cs - c_
            m, cs = _main(m), max(cs.decompose(), key=lambda c: c.area())
            A = f.A.copy()
            A[:, 3] = f.world(u, v, 0.0)
            self.w1 = self.w1 - ext(cs.offset(G_, JoinType.Round, 2.0, 16), 0.0, 5.0).transform(A)
            kit.add(f"SHUTTER-{i}", "Shutters", m.transform(A), P=inv34(A), group="inserts")
        for i, (f, where, seed) in enumerate(STONES):
            m, holes = S.stones(where, seed)
            self.w1 = self.w1 - f.place(holes)
            back = f.place(ext(rect(-20, ZF + 1.6, 200, 60), -9.0, -T - 0.02)) ^ slab(CS1.offset(-T - 0.04, JoinType.Miter, 4.0), 0, 90)
            m = f.place(m)
            m = (m ^ f.place(ext(rect(-20, 0, 200, 60), -T - 0.04, 9.0))) + (m ^ back)
            kit.add(f"STONES-{i}", "Stone", _main(m), P=inv34(f.A), group="inserts")
        self.say("openings")

    def timbers(self):
        """The gables' timbers, one piece to a gable."""
        kit = self.kit
        specs = [
            ("TIMBER-front", FS, RF.inside(1.0), 2, 31, [
                ([(17.0, 44.6), (16.4, 54.0), (17.6, 66.0), (18.8, 80.0)], 2.5, 2.1, 1), ([(39.4, 44.6), (39.9, 55.0), (38.4, 67.0), (37.0, 80.0)], 2.4, 2.1, 1),
                ([(15.0, 80.4), (27.0, 82.0), (41.0, 80.6)], 2.7, 2.4, 1), ([(4.6, 45.4), (10.4, 50.2), (14.6, 58.0), (17.6, 68.0)], 2.4, 1.9, 1),
                ([(52.6, 45.4), (46.6, 50.4), (42.4, 58.0), (38.4, 69.0)], 2.4, 1.9, 1)], [(17.6, 67.0), (38.4, 68.0), (18.9, 80.8), (37.0, 81.0)]),
            ("TIMBER-north", FN, RF.inside(1.0) ^ box([0, 0, 0], [MX0 - 7.0, 300, 300]) - _above(RM, SM, SR), 2, 32, [
                ([(33.4, 45.0), (34.0, 58.0), (33.0, 72.0)], 2.4, 2.0, 1), ([(49.8, 45.0), (49.2, 57.0), (47.6, 72.0)], 2.4, 2.0, 1),
                ([(31.0, 71.4), (40.0, 72.8), (51.0, 71.0)], 2.5, 2.2, 1), ([(58.0, 45.6), (53.6, 51.0), (49.4, 60.0)], 2.2, 1.8, 0)], [(33.2, 71.8), (47.8, 71.8)]),
            ("TIMBER-kitchen", KE, RK.inside(1.0), 1, 33, [
                ([(6.6, 36.4), (18.0, 37.4), (30.0, 36.2), (49.6, 36.8)], 2.9, 2.7, 2), ([(20.0, 36.8), (19.4, 46.0), (21.0, 59.0)], 2.3, 1.9, 1),
                ([(36.6, 36.6), (36.9, 47.0), (34.6, 59.0)], 2.3, 1.9, 1), ([(9.6, 37.0), (14.6, 42.0), (20.0, 50.0)], 2.1, 1.7, 0), ([(46.8, 37.0), (41.6, 42.6), (36.4, 50.6)], 2.1, 1.7, 0),
                ([(18.4, 60.4), (28.0, 61.4), (37.4, 60.0)], 2.3, 2.1, 1)], [(20.0, 37.2), (36.6, 37.0), (20.8, 60.6), (34.8, 60.4)]),
        ]
        for name, f, reg, st, seed, boughs, pegs in specs:
            m, cut = S.frame_timbers(boughs, seed, pegs=pegs)
            # trimmed to the gable: its slice through the roof's hollow
            sec = reg.transform(inv34(f.A)).slice(0.0)
            if st == 2:
                sec = sec - rect(-50, 0, 200, ZJ + 0.3)
            m = _main(m ^ ext(sec, -3, 5))
            taken = [w for w in self.wins if w[1] is f]
            for w in taken:
                m = m - ext(w[5]["seat"].offset(0.2, JoinType.Round, 2.0, 16).translate((w[3], w[4])), -3, 6)
            m = _keep(m, 6.0)
            c = f.place(cut ^ ext(sec.offset(0.2, JoinType.Round, 2.0, 16), -3, 6))
            if st == 2:
                self.w2 = self.w2 - c
            else:
                self.w1 = self.w1 - c
            for j, pc in enumerate(sorted(_bits(m, 6.0), key=lambda q: -q.volume())):
                kit.add(name + (f"-{j}" if j else ""), "Timber", f.place(pc), P=inv34(f.A), group="walls" if st == 2 else "inserts")
        self.say("timbers")

    def cornices(self):
        kit = self.kit
        ab = union([_above(RF, SW, SE), _above(RM, SM, SR), _above(RK, SK, SK) - box([0, 0, 0], [WX0, 300, 300])])
        frames = union([ext(w[5]["seat"].offset(0.2, JoinType.Round, 2.0, 16).translate((w[3], w[4])), -0.1, 9.0).transform(w[1].A) for w in self.wins if w[0] == 1])
        

        def run(name, f, u0, u1, zs, hb, hc, s, seed, pitch=9.5):
            """One eave: its ivy beam and its toadstools, the beam's foot at zs - hc - hb."""
            L = u1 - u0
            A = f.A.copy()
            A[:, 3] = f.world(u0, zs - hc - hb, 0.0)
            b = S.eave_beam(L, hb, seed, s=min(1.0, hb / 2.9)).transform(A)
            At = f.A.copy()
            At[:, 3] = f.world(u0, zs, 0.0)
            t = S.toadstools(L, hc, seed, pitch, s, dmax=6.6).transform(S.HANG).transform(At)
            band = f.place(ext(rect(u0 - 0.2, zs - hc - hb - 1.0, u1 + 0.2, zs + 0.2), 0.0, 6.0))
            self.w1 = self.w1 - band
            self.w2 = self.w2 - band
            env = self.chim_env + frames + _cyl(TR + 1.2, 0, 90)
            b, t = _main(b - env), _main(t - env)
            lo = f.place(ext(rect(u0 - 5, 0, u1 + 5, 90), -1.0, 1.6))
            kit.add(name + "-beam", "Timber", b, P=inv34(A), group="cornice", change=(1.6, "Ivy"), render=[("Timber", b ^ lo), ("Ivy", b - lo)]).foot = S.peel_foot
            cz = zs - 1.8
            hi = t.trim_by_plane([0, 0, 1.0], cz)
            q = kit.add(name + "-toadstools", "Caps", t, P=print_flip(), group="cornice", change=(1.8, "Plaster"), render=[("Caps", hi), ("Plaster", t - hi)])
            q.foot = S.peel_foot if L > 40 else None
        run("EAVE-west", FW, 0.4, 73.8, SW, 3.0, 4.0, 0.85, 1, 9.2)
        run("EAVE-east", FE, 0.4, 10.6, SE, 2.8, 3.6, 0.8, 2, 7.0)
        run("EAVE-south", MS, 61.0, 103.6, SM, 3.0, 5.0, 1.0, 3)
        run("EAVE-north", MN, 0.4, 103.6, SR, 2.8, 3.4, 0.76, 4, 8.6)
        run("EAVE-wing-s", KS, 22.6, 43.8, SK, 2.8, 3.4, 0.76, 5, 8.0)
        run("EAVE-wing-n1", KN, 0.4, 15.6, SK, 2.8, 3.4, 0.76, 6, 8.0)
        run("EAVE-wing-n2", KN, 32.6, 43.8, SK, 2.8, 3.4, 0.76, 7, 8.0)
        # the joint across the front gable: snails under the log
        fr = [w for w in self.wins if w[1] is FS and w[0] == 1]
        u0, u1 = 0.3, 61.7
        for nm, m, zb, h, ch in (("JOINT-snails", S.snails(u1 - u0, 3.4, 2), ZJ - 6.6, 3.4, (1.6, "Caps")), ("JOINT-log", S.log(u1 - u0, 3.2, 3), ZJ - 3.2, 3.2, None)):
            A = FS.A.copy()
            A[:, 3] = FS.world(u0, zb, 0.0)
            band = FS.place(ext(rect(u0 - 0.2, zb - 0.05, u1 + 0.2, zb + h + 0.05), 0.0, 6.0))
            self.w1, self.w2 = self.w1 - band, self.w2 - band
            w = _main(m.transform(A) - ab - frames)
            lo = FS.place(ext(rect(-5, 0, 80, 90), -1.0, 1.6))
            kit.add(nm, "Timber", w, P=inv34(A), group="cornice", change=ch, render=[("Timber", w ^ lo), ("Caps", w - lo)] if ch else None).foot = S.peel_foot
        # the turret's rings, let into its wall
        ri = TB + 0.15
        room = box([FX1 + 0.15, 0, 0], [150, MY0 - 0.15, 90])
        door = next(w for w in self.wins if w[2] == "front-door")
        dcut = FD.place(ext(door[5]["seat"].offset(0.25, JoinType.Round, 2.0, 16).translate((0, ZF)), -4.0, 9.0) + ext(rect(-9.8, ZF, 9.8, ZF + 26.0) ^ (door[5]["cut"].offset(3.75, JoinType.Round, 2.0, 48).translate((0, ZF))), -9.0, 9.0))
        for nm, m in (("TURRET-snails", S.turret_snails(TC, ri, ZJ - 6.6, 3.4)), ("TURRET-log", S.turret_log(TC, ri, ZJ - 3.2, 3.15))):
            m = (m ^ room) - self.eaves["east"] - self.eaves["east"].translate([0, 0, 0.16]) - self.top_f - dcut
            for j, pc in enumerate(sorted(_bits(m, 12.0), key=lambda q: q.bounding_box()[0])):
                p = kit.add(f"{nm}-{j}", "Caps" if "snails" in nm else "Timber", pc, P=print_flip() if "snails" in nm else None, group="cornice")
                p.foot = S.peel_foot
        env_m = RM._core(-0.9)
        w = _main(S.turret_wreath(TC, ri, ZT - 8.4) - env_m)
        lo, hi = _split(w, ZT - 6.4)
        kit.add("TURRET-wreath", "Timber", w, group="cornice", change=(2.0, "Ivy"), render=[("Timber", lo), ("Ivy", hi)]).foot = S.peel_foot
        t = _main(S.turret_toadstools(TC, ri, ZT, 4.58, n=11) - env_m)
        lo, hi = _split(t, ZT - 1.8)
        kit.add("TURRET-toadstools", "Caps", t, P=print_flip(), group="cornice", change=(1.8, "Plaster"), render=[("Caps", hi), ("Plaster", lo)])
        self.say("cornices")

    def finish(self):
        """The shells, the roofs and the chimney, once everything has been let into them."""
        kit = self.kit
        kit.add("WALLS-1", "Plaster", _main(self.w1), group="walls")
        kit.add("WALLS-2", "Plaster", _main(self.w2), group="walls")
        names = dict(west="ROOF-front-west-eave", east="ROOF-front-east-eave", south="ROOF-long-south-eave", north="ROOF-long-north-slope", wing="ROOF-wing")
        for k, m in self.eaves.items():
            kit.add(names[k], "Shingle", _main(m), group="roof").foot = S.peel_foot if k in ("west", "east", "wing") else None
        kit.add("ROOF-front-top", "Shingle", self.top_f, group="roof").foot = S.peel_foot
        kit.add("ROOF-long-top", "Shingle", _main(self.top_m), group="roof").foot = S.peel_foot
        kit.add("ROOF-hat", "Shingle", self.hat, group="roof").foot = S.peel_foot
        # the bargeboards: a climbing briar on every rake that shows
        for nm, rf, f, lo_hi, seed in (("BARGE-front", RF, Facade((FX0, FY0 - 6.0), (FX1, FY0 - 6.0)), None, 1), ("BARGE-north", RF, Facade((FX1, FY1 + 6.0), (FX0, FY1 + 6.0)), "n", 2),
                                       ("BARGE-kitchen", RK, Facade((WX1 + 6.0, WY0), (WX1 + 6.0, WY1)), None, 3)):
            m = S.bargeboard(rf, f, seed)
            w = f.place(m)
            if lo_hi == "n":
                w = _main(w - RM._core(-1.1))
            kit.add(nm, "Timber", w, P=inv34(f.A), group="roof")
        # the chimney: five short lengths, tenoned
        st, pots, zp = S.chimney(CHIM, seed=8)
        st = st - (box([0, 0, 0], [MX1 + 0.12, 300, 58.0]) + box([0, WY0 - 0.12, 0], [300, 300, 46.0]) + self.top_m + self.eaves["south"] + self.eaves["wing"] +
                   (RM._core(-1.0) ^ box([MX1, 0, CHCUT[1] + 0.01], [300, 300, 200])))      # (nothing of it reaches in under the overhang)
        zs = [CHIM[0][0], *CHCUT, 400.0]
        for j in range(5):
            pc = st ^ box([150, 0, zs[j]], [250, 300, zs[j + 1]])
            for q, z in enumerate(CHCUT):
                cx, cy = (np.interp(z, [c[0] for c in CHIM], [c[k] for c in CHIM]) for k in (1, 2))
                if q == j:
                    pc = pc + box([cx - 2.6, cy - 2.0, z - 0.5], [cx + 2.6, cy + 2.0, z + 3.0])
                if q == j - 1:
                    pc = pc - box([cx - 2.8, cy - 2.2, z - 0.5], [cx + 2.8, cy + 2.2, z + 3.3])
            pc = _main(pc)
            if j < 4:
                p = kit.add(f"CHIMNEY-{j + 1}", "Stone", pc, group="roof")
            else:
                h = round((zp - zs[4]) / 0.2) * 0.2
                p = kit.add("CHIMNEY-5", "Stone", _main(pc + pots), group="roof", change=(h, "Pots"), render=[("Stone", pc), ("Pots", pots - pc)])
            p.foot = S.peel_foot
        self.say("roofs, chimney")

    def plinth(self):
        kit = self.kit
        out = CS1 + rect(TC[0] - 10.4, 62.2, TC[0] + 10.4, 75.0)
        ring = S.rubble_ring(out.offset(0.5, JoinType.Miter, 4.0), G - 1.0, ZF, seed=12, t=4.9, batter=0.35)
        lip = slab(CS1.offset(-T - 0.18, JoinType.Miter, 4.0) - CS1.offset(-T - 1.5, JoinType.Miter, 4.0), ZF - 0.5, ZF + 1.4)
        ring = ring + ((lip ^ slab(out.offset(0.5, JoinType.Miter, 4.0) - out.offset(0.5, JoinType.Miter, 4.0).offset(-4.8, JoinType.Miter, 4.0), 0, 90)) - _cyl(TR + 0.3, 0, 90))
        ring = ring - self.chim_env
        # stones climbing the corners
        for f, at, sg, seed, L, h in ((FS, 0.0, 1, 1, 9.0, 8.4), (FW, 74.0, -1, 2, 7.6, 9.6), (FS, 62.0, -1, 3, 8.0, 7.4), (MW, 0.0, 1, 4, 8.6, 6.4), (MN, 104.0, -1, 5, 9.6, 6.8),
                                      (KE, 0.0, 1, 6, 9.0, 7.6), (KS, 44.0, -1, 7, 7.4, 7.0), (KE, 56.0, -1, 8, 8.0, 6.2), (KN, 0.0, 1, 9, 6.6, 7.2), (FW, 0.0, 1, 10, 7.4, 6.0), (FN, 62.0, -1, 11, 9.0, 7.6)):
            o, m = S.climb(seed, L, h, sg)
            A = f.A.copy()
            A[:, 3] = f.world(at, ZF, 0.0)
            seats = union([ext(w[5]["seat"].offset(0.25, JoinType.Round, 2.0, 16).translate((w[3], w[4])), -1.0, 9.0).transform(w[1].A) for w in self.wins if w[1] is f])
            m = m.transform(A) - seats
            self.w1 = self.w1 - (ext(o.offset(0.18, JoinType.Round, 2.0, 16), 0.0, 6.0) ^ ext(rect(-60, 0.0, 60, 40), -1, 9)).transform(A)
            ring = ring + m
        for i in range(len(SHUTTERS)):
            p = next(q for q in kit.parts if q.name == f"SHUTTER-{i}")
            ring = ring - M.hull(p.solid).translate([0, 0, -0.2]) if (p.solid ^ ring).volume() > 0 else ring
        kit.add("PLINTH", "Stone", _main(ring), group="foundation")
        self.say("plinth")


def build(kit=None, garden=True):
    kit = kit or Kit(NAME, COLORS, RENDER_MAT)
    kit.parts.clear()
    h = House(kit)
    h.roofs()
    h.walls()
    h.openings()
    h.timbers()
    h.cornices()
    h.plinth()
    h.finish()
    if garden:
        _garden(kit, h)
    print("specks dropped:", kit.drop_specks())
    h.say("done")
    return kit


GROUND = [(9, 32), (42, 7.5), (120, 4), (203, 8), (237, 36), (241, 110), (236, 176), (203, 202), (120, 206), (42, 203), (12, 176), (8.5, 100)]
MOAT = [(-20, 96), (10, 78), (24, 50), (62, 36), (110, 30), (150, 34), (186, 28), (214, 8), (218, -16), (186, -14), (172, 8), (142, 14), (100, 11.5), (56, 15), (20, 28), (0, 48), (-20, 60)]
WET, BED = 4.0, 8.4                                 # the water; the floor of the pockets the garden's pieces sit in
BX0, BX1, BY0, BY1 = 114.0, 130.0, 3.6, 41.0         # the bridge


def _hump(y):
    return G + 0.7 + 7.0 * math.sin(math.pi * min(max((y - BY0) / (BY1 - BY0), 0.0), 1.0))


def _garden(kit, h):
    """The ground, in the pieces the water divides it into; everything planted or paved sits in its own pocket."""
    ground = S.blob(GROUND) ^ rect(8.0, 3.0, 242.0, 206.6)
    wet = S.blob(MOAT) ^ ground
    lands = sorted((ground - wet).decompose(), key=lambda c: -c.area())
    island, bank = lands[0], lands[1]
    items = []                                      # (name, colour, solid, change, render, print pose, foot)

    def put(name, color, m, change=None, render=None, P=None, foot=None):
        items.append((name, color, m, change, render, P, foot))

    def two(name, c1, c2, m, dz, **kw):
        lo, hi = _split(m, m.bounding_box()[2] + dz)
        put(name, c1, m, (dz, c2), [(c1, lo), (c2, hi)], **kw)

    # paving: from the bridge to the door, along the front to the toadstool table, and from the kitchen door to the lane
    walk = S.blob([(113, 41.6), (131, 41.6), (136, 45), (152, 53.5), (172, 58), (192, 55), (196, 63), (174, 67.5), (150, 63.5), (134, 55.6), (131, 61), (111, 61), (109, 52)]) + circle((206, 60), 14.5, 48)
    walk = walk ^ island.offset(-1.0, JoinType.Round, 2.0, 24)
    steps_f = (circle((TC[0], 60.4), 10.4, 48) ^ rect(0, 0, 300, 60.4))
    put("PATH-front", "Path", S.flags(walk - steps_f.offset(0.2, JoinType.Round, 2.0, 24), BED, G + 0.4, 3))
    back = S.blob([(197, 161.4), (212, 161.4), (214, 172), (208, 184), (199, 199), (194, 214), (181, 214), (189, 196), (196, 182), (198, 172)]) ^ ground.offset(-0.4, JoinType.Round, 2.0, 24)
    put("PATH-back", "Path", S.flags(back, BED, G + 0.4, 5))
    st = slab(steps_f, BED, 11.0) + slab(circle((TC[0], 60.4), 7.2, 48) ^ rect(0, 0, 300, 60.4), BED, ZF)
    st = st - M.hull_points([(x, y, z) for x in (100, 142) for (y, z) in ((49, 11.6), (49, 10.6), (50.6, 11.6))])
    put("STEPS-front", "Stone", st)
    put("STEPS-back", "Stone", slab(S.blob([(197.5, 156.6), (210.5, 156.6), (211.4, 160.4), (204, 161.6), (196.8, 160.4)], 6) ^ rect(0, 156.6, 300, 200), BED, 11.0))

    # the table under the gable end: toadstools round a toadstool
    tb = circle((206, 60), 14.5, 48)
    seats = [S.toadstool_seat((206, 60), 4.6, 7.6, G + 0.6, 1, flat=True)] + [S.toadstool_seat((206 + 8.6 * math.cos(a), 60 + 8.6 * math.sin(a)), 2.7, 5.6, G + 0.6, 2 + k) for k, a in enumerate((0.5, 2.2, 3.7, 5.3))]
    plate = S.flags(circle((206, 60), 11.8, 48), G + 0.0, G + 1.0, 8, size=5.4)
    table = plate + union(seats)
    two("TOADSTOOL-table", "Path", "Caps", table, 3.0)
    items[0] = (items[0][0], items[0][1], items[0][2] - slab(circle((206, 60), 12.0, 48), G - 0.01, G + 9), *items[0][3:])

    # beds and shrubs
    pl = next(p for p in kit.parts if p.name == "PLINTH").solid
    foot_house = (pl.slice(ZF - 2.0) + pl.slice(G + 0.3)).offset(0.3, JoinType.Round, 2.0, 16)
    free = island.offset(-0.8, JoinType.Round, 2.0, 24) - foot_house - walk.offset(0.5, JoinType.Round, 2.0, 24) - back.offset(0.5, JoinType.Round, 2.0, 24) - \
        steps_f.offset(0.5, JoinType.Round, 2.0, 16)
    beds = [("BED-front", [(48, 47.5), (62, 45.4), (80, 46.5), (96, 45.0), (99, 49), (98, 56), (47, 56)], 1), ("BED-west-1", [(34.4, 62), (33.6, 74), (35, 90), (42, 91), (42, 60)], 2),
            ("BED-west-2", [(35.0, 95), (33.4, 108), (34.6, 124), (42, 126), (42, 94)], 3), ("BED-south", [(146, 73.6), (160, 71.6), (177, 73.4), (180, 78), (180, 86), (143, 86), (142, 79)], 4),
            ("BED-east", [(228, 106), (235.4, 108), (236.6, 122), (235.0, 140), (228, 144)], 5), ("BED-north", [(86, 171), (92, 178.6), (112, 180), (132, 178), (150, 180), (160, 177), (163, 171)], 6)]
    for nm, pts, sd in beds:
        c = S.blob(pts, 8) ^ free
        if nm.startswith("BED-west"):
            c = c ^ (rect(0, 0, 80, 91.4) if nm.endswith("1") else rect(0, 93.6, 80, 200))
        c = max(c.offset(-1.2, JoinType.Round, 2.0, 24).offset(1.2, JoinType.Round, 2.0, 24).decompose(), key=lambda q: q.area())
        fr = union([ext(w[5]["seat"].offset(0.3, JoinType.Round, 2.0, 16).translate((w[3], w[4])), -1.0, 5.0).transform(w[1].A) for w in h.wins if w[0] == 1])
        c = max((c - fr.project()).offset(-0.8, JoinType.Round, 2.0, 24).offset(0.8, JoinType.Round, 2.0, 24).decompose(), key=lambda q: q.area())
        two(nm, "Ivy", "Thistle", S.flower_bed(c, BED, sd, hc=4.4), 4.4)
    for k, (x, y, r, hh) in enumerate(((24, 112, 7.0, 9.5), (19, 134, 8.6, 12.0), (30, 160, 8.4, 11.0), (60, 190, 8.0, 10.5), (226, 172, 9.0, 12.5), (232, 90, 5.6, 8.0), (26.4, 82, 5.0, 6.5), (228, 48, 6.4, 8.5), (160, 44, 6.4, 7.5), (88, 39.6, 3.6, 5.0),
                                       (178, 192, 5.4, 7.0))):
        put(f"SHRUB-{k}", "Ivy", S.bush((x, y), r, hh, BED, 40 + 7 * k))
    for k, (x, y, L, W, a) in enumerate(((84.0, 184.0, 30.0, 12.0, 2.0), (120.0, 185.6, 34.0, 11.6, -3.0))):
        two(f"CABBAGES-{k}", "Earth", "Ivy", S.cabbages(L, W, 60 + k).rotate([0, 0, a]).translate([x, y, BED]), 1.6)
    sk = S.skeps(0.0).rotate([0, 0, 188.0]).translate([72.0, 157.0, BED])
    two("SKEPS", "Timber", "Caps", sk, 4.0)
    for k, (x, y) in enumerate(((107.0, 45.4), (137.6, 41.0))):
        two(f"LANTERN-{k}", "Stone", "Timber", S.lantern_pier(70 + k).rotate([0, 0, 8.0 - 20 * k]).translate([x, y, BED]), 7.8)

    # the bridge: the deck on its side, two twig parapets glued along its edges
    ys = np.linspace(BY0, BY1, 60)
    top = np.array([(y, _hump(y)) for y in ys])
    low = np.array([(y, max(_hump(y) - 3.2, BED)) for y in ys])
    sec = poly(np.r_[low, top[::-1]])
    cuts = []
    for y in np.arange(BY0 + 2.2, BY1 - 1.0, 2.45):
        z, dz = _hump(y), (_hump(y + 0.1) - _hump(y - 0.1)) / 0.2
        a = math.atan(dz)
        cuts.append(rect(-0.25, -0.45, 0.25, 1.0).rotate(math.degrees(a)).translate((y, z)))
    A = np.array([[0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])                 # (y, z, x)
    deck = ext(sec - cs_union(cuts), BX0 + 1.8, BX1 - 1.8).transform(A)
    put("BRIDGE-deck", "Timber", deck, P=inv34(A), foot=S.peel_foot)
    for k, x in enumerate((BX0, BX1 - 1.8)):
        cs = S.twig_rail(_hump, BY0 + 0.4, BY1 - 0.4, 8.6, 90 + k) - rect(-50, -50, 300, G + 0.02)
        cs = max(cs.decompose(), key=lambda c: c.area())
        r = ext(cs, 0.0, 1.4) + ext(cs.offset(-0.35, JoinType.Round, 2.0, 16), 1.39, 1.8)
        if k == 0:                                                       # its relief faces out
            Ak = np.array([[0, 0, -1.0, x + 1.8 - 0.02], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
            r = r.mirror([1, 0, 0])
            Ak = np.array([[0, 0, -1.0, x + 1.78], [-1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        else:
            Ak = np.array([[0, 0, 1.0, x + 0.02], [1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        put(f"BRIDGE-rail-{k}", "Timber", r.transform(Ak), P=inv34(Ak))

    # the water, with lily pads; the boulders along both shores stand on its edges
    rng = np.random.default_rng(4)
    ripple = []
    core = wet.offset(-5.6, JoinType.Round, 2.0, 24)
    for (x, y) in ((40, 30), (84, 22), (150, 22), (186, 14), (18, 66), (122, 21)):
        for r in (2.2, 4.4, 6.6):
            ripple.append(circle((x, y), r, 40) - circle((x, y), r - 1.0, 40))
    water = slab(wet, 0.0, WET) + slab(cs_union(ripple) ^ core, WET - 0.1, WET + 0.4)
    pads = []
    for (x, y) in ((58, 24), (62.6, 21.4), (54.5, 27.6), (66.4, 24.8), (100, 19), (104.4, 21.6), (99, 23.6), (160, 19.6), (164.6, 22.4), (166, 17.4), (30, 40), (33.6, 36.4), (28, 45)):
        r = rng.uniform(1.5, 2.2)
        a = rng.uniform(0, 360)
        c = circle((0, 0), r, 24) - poly([(0, 0), (r * 1.4, -0.55), (r * 1.4, 0.55)])
        pads.append(slab(c.rotate(a).translate((x, y)), WET - 0.1, WET + 0.8))
    water = water + (union(pads) ^ slab(core, 0, 20))
    two("WATER", "Water", "Ivy", water, WET + 0.4)
    for nm, land in (("SHORE-house", island), ("SHORE-lane", bank)):
        side = land.offset(5.2, JoinType.Round, 2.0, 24)
        sh = S.shore(S.blob(MOAT), side ^ ground.offset(-0.3, JoinType.Round, 2.0, 16), WET + 0.02, G + 0.6, 11 if land is island else 12)
        room = ext(poly(np.r_[[(BY0 - 1, 60.0)], low - (0, 0.35), [(BY1 + 1, 60.0)]][:, :]), BX0 - 0.5, BX1 + 0.5).transform(A)
        put(nm, "Stone", sh - room)

    # the paving gives way to what stands on it
    solid = {i[0]: i[2] for i in items}
    solid["PLINTH"] = pl
    for i, it in enumerate(items):
        if it[0].startswith("PATH"):
            m = it[2]
            for q in ("PLINTH", "LANTERN-0", "LANTERN-1", "BRIDGE-deck", "BRIDGE-rail-0", "BRIDGE-rail-1", "STEPS-back"):
                lap = solid[q] ^ slab(ground, BED - 0.2, G + 2.0)
                m = m - slab(lap.project().offset(0.2, JoinType.Round, 2.0, 16), BED - 1, G + 5)
            items[i] = (it[0], it[1], _main(m), *it[3:])

    # the ground itself
    def terrain(cs, seed):
        n = S.Noise(seed)
        b = cs.bounds()
        x, y = np.arange(b[0] - 1, b[2] + 1.6, 1.2), np.arange(b[1] - 1, b[3] + 1.6, 1.2)
        X, Y = np.meshgrid(x, y, indexing="ij")
        Z = G + 0.25 + 0.55 * np.clip(n(X / 17.0, Y / 17.0) + 0.2, -0.3, 1) + 0.14 * n(X / 3.2, Y / 3.2)
        body = S.sheet(np.dstack([X, Y, Z]), np.dstack([X, Y, np.zeros_like(X)]))
        tuft = []
        r_ = np.random.default_rng(seed)
        for _ in range(int(cs.area() / 75)):
            p = (r_.uniform(b[0], b[2]), r_.uniform(b[1], b[3]))
            for _ in range(3):
                q = (p[0] + r_.uniform(-1.3, 1.3), p[1] + r_.uniform(-1.3, 1.3))
                tuft.append(M.cylinder(1.6, 0.85, 0.62, 8).translate([q[0], q[1], G - 0.3 + 0.3 * r_.uniform(0, 1)]))
        m = (body + (union(tuft) ^ slab(cs, 0, 40))) ^ slab(cs, 0.0, 40.0)
        return m
    pockets = [slab(foot_house, G - 1.0, 60.0), slab(CS1.offset(-7.0, JoinType.Miter, 4.0), 1.6, 60.0)]
    ch = next(p for p in kit.parts if p.name == "CHIMNEY-1").solid
    pockets.append(slab((ch ^ slab(ground, 0, G + 1.6)).project().offset(0.2, JoinType.Round, 2.0, 16), G - 1.0, 60.0))
    for (name, color, m, *_r) in items:
        if name in ("WATER",) or name.startswith("SHORE"):
            continue
        z0 = m.bounding_box()[2]
        if z0 > G + 2.0 or name.startswith("BRIDGE-rail") or name.startswith("TOADSTOOL"):
            continue
        cs = (m ^ slab(ground.offset(5.0, JoinType.Round, 2.0, 8), z0, z0 + 2.2)).project()
        if name == "BRIDGE-deck":
            cs = rect(BX0 + 1.8, BY0, BX1 - 1.8, 9.6) + rect(BX0 + 1.8, 33.0, BX1 - 1.8, BY1)
        pockets.append(slab(cs.offset(0.2, JoinType.Round, 2.0, 16), z0, 60.0))
    rails = box([BX0 - 1.0, 0, G + 0.01], [BX1 + 1.0, BY1 + 1.6, 40.0])
    cut = union(pockets) + rails + slab(S.blob(MOAT), -1, 60)
    solids = [p.solid for p in kit.parts if p.name in ("PLINTH",)]
    for nm, cs, sd in (("GROUND-garden", island, 31), ("GROUND-lane", bank, 32)):
        g = _main(terrain(cs, sd) - cut)
        for s_ in solids:                                        # a hair of room round the plinth's stones
            low = s_ ^ box([0, 0, 0], [300, 300, G + 6.0])
            g = g - union([low.translate([0.15 * math.cos(q), 0.15 * math.sin(q), -0.02]) for q in np.arange(8) * math.pi / 4])
        lo, hi = _split(g, 6.0)
        kit.add(nm, "Earth", _main(g), group="foundation", change=(6.0, "Lawn"), render=[("Earth", lo), ("Lawn", hi)])
    for (name, color, m, change, render, P, foot) in items:
        p = kit.add(name, color, _main(m), P=P, group="foundation" if name == "WATER" or name.startswith("SHORE") else "garden", change=change, render=render)
        p.foot = foot
    h.say("garden")


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = os.path.join(HERE, "..", "..", "out", "thistledown")
    os.makedirs(OUT, exist_ok=True)
    kit = build()
    print(len(kit.parts), "parts")
    json.dump({"materials": PALETTE, "views": VIEWS}, open(os.path.join(OUT, "palette.json"), "w"), indent=1)
    if "check" in sys.argv:
        bad = kit.interference()
        print("interfering pairs:", len(bad))
        for b in bad[:80]:
            print("  ", b)
        print("bed:", kit.bed_check())
    kit.render_npz(os.path.join(OUT, "thistledown.npz"))
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
        slice_check(os.path.join(OUT, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
