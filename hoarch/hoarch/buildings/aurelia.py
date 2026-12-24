"""The Aurelia Theatre: an original HO-scale (1:87.1) neighbourhood movie theatre of 1939, after the
Streamline Moderne corner houses built up and down California in that decade, such as the Tower
Theatre in Fresno (NRHP 92001276); building 120.

A corner made of speed. The lobby is a drum on the street corner under a marquee that sweeps
right round it, with changeable letters, running chevrons and neon ribs; under it stands a round
glass box office on a terrazzo sunburst, with three pairs of red doors behind. A tall sign tower
climbs beside it in falls of silver fins, AURELIA down its face, to a ringed globe. Eight shops
run back along the two streets, every front of its own design, and over them rises the
auditorium, under a bowstring roof with stepped, tubed gables.

No side is blank. The plain walls have brick panels with a wave of headers running through them,
a big painted wall sign, exits under rounded canopies, sunburst air grilles, a stage door under
its star, a scenery door on rollers and a concrete exit stair from the balcony.

The whole ground floor is one part, and so is everything above it: smooth stucco with sunk speed
lines on a foot of turquoise tile. The bands between them are rings of tube like neon, reeds and
dashes, each its own colour.

usage: python3 -m hoarch.buildings.aurelia [check] [export]
"""
# The fronts face -y (the shops with the tower) and -x; the corner drum looks to azimuth -135.
import json
import math
import os
import sys
import time

import numpy as np
from manifold3d import JoinType, Manifold as M

from hoarch.core import box, circle, cs_union, frame, inv34, poly, rect, slab, union
from hoarch import openings as O, streamline as S
from hoarch.kit import Kit, print_flip
from hoarch.ornament import ext
from hoarch.shell import Block, Opening
from hoarch.streamline import off

NAME = "The Aurelia Theatre"
COLORS = {"Beige": "#F7E6DE", "Turquoise": "#00B1B7", "Red": "#C12E1F", "Silver": "#C8C8C8", "Yellow": "#FEC600", "Gray": "#8C8D8F",
          "Caramel": "#AE835B", "Black": "#212721", "Windows_Silver": "#C8C8C8", "Windows_Red": "#C12E1F", "Windows_Turquoise": "#00B1B7"}
RENDER_MAT = {"Beige": "beige", "Turquoise": "turquoise", "Red": "red", "Silver": "silver", "Yellow": "yellow", "Gray": "gray", "Caramel": "caramel",
              "Black": "glass", "Windows_Silver": "silver", "Windows_Red": "red", "Windows_Turquoise": "turquoise", "Glass": "glass"}
PALETTE = {"beige": ["#F7E6DE", 0.75, 0.0], "turquoise": ["#00B1B7", 0.5, 0.0], "red": ["#C12E1F", 0.45, 0.0], "silver": ["#C8C8C8", 0.3, 0.6],
           "yellow": ["#FEC600", 0.5, 0.0], "gray": ["#8C8D8F", 0.85, 0.0], "caramel": ["#AE835B", 0.85, 0.0]}
VIEWS = {"hero": [-40, 10, 70, 0.62, [0, 0, 0]], "steps": [-40, 24, 70, 0.76, [0, 0, -34]], "front": [0, 6, 85, 0.62, [0, 0, 0]], "rear": [146, 14, 70, 0.64, [0, 0, 0]],
         "street": [-90, 6, 85, 0.62, [0, 0, 0]], "closeup": [-41, 3, 85, None, [44, 40, 40], 420],
         "shops": [-24, 5, 85, None, [186, 14, 28], 400], "tower": [-34, 10, 85, None, [112, 30, 176], 480], "yard": [160, 14, 85, None, [180, 238, 46], 460]}


def _q(z):
    return round(round(z / 0.2) * 0.2, 3)


# the bands: each a stack of rings of its own colour
JOINT = dict(layers=[dict(kind="course", h=2.2, orn="autwin", role="Turquoise"), dict(kind="course", h=1.6, orn="autube", role="Red")])
DRUM_EAVE = dict(layers=[dict(kind="course", h=2.2, orn="audash", role="Turquoise"), dict(kind="course", h=1.6, orn="autube", role="Yellow"),
                         dict(kind="crown", h=2.0, orn="aucap", role="Turquoise")])
EAVE = dict(layers=[dict(kind="course", h=1.6, orn="autube", role="Turquoise"), dict(kind="course", h=3.0, orn="aureeds", role="Red"),
                    dict(kind="crown", h=2.0, orn="aucap", role="Turquoise")])
HJ = lambda sp: _q(sum(x["h"] for x in sp["layers"]))

T = 3.0                                              # the walls
C, R, RF = (62.0, 62.0), 50.0, 33.0                  # the lobby drum and the back of its open entry
X1, Y1, FY = 246.0, 238.0, 14.0                      # the shops' far ends; the street walls stand at y = 14 and x = 14
AX, AY = 72.0, 72.0                                  # the auditorium in the angle
ZF, HT = 2.0, 8.0                                    # the pavement; the tiled foot (the change of filament on the ground floor)
Z1 = 48.4
RJ = HJ(JOINT)
S1 = Z1
ZA = _q(Z1 + JOINT["layers"][0]["h"])                # the coping of the shops = the lower band's top
ZU = _q(Z1 + RJ)                                     # the upper walls' foot
ZDT = 72.0                                           # the drum's wall top
ZDW = _q(ZDT + HJ(DRUM_EAVE))
ZE = 96.0
ZW = _q(ZE + HJ(EAVE))
ZR = 40.4                                            # the shops' roof trays stand on ledges here
ZM0, ZM1, ZM2 = 31.0, 33.0, 46.4                     # the marquee: soffit, fascia, top plate (to Z1)
A0, A1 = -176.0, -94.0                               # the open entry's sides
B0, B1 = -187.0, -78.0                               # the marquee's ends
RM = 62.0
AZ = -135.0
TX, TY0, TY1 = 114.0, 8.0, 34.0                      # the tower's axis and its base's front and back
SLOT = rect(TX - 6.15, -9.0, TX + 6.15, 26.15)       # the shaft's slot through every stage


def _r(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


FACETS = [8.25, 18.75, 29.25, 39.75, 50.25]          # the drum's flats for the pylon and the ribbon of lights
_az = sorted([AZ - a for a in FACETS] + [AZ + a for a in FACETS]) + list(np.linspace(AZ + 50.25, AZ + 360 - 50.25, 88)[1:-1])
DRUM = Block("drum", [S.polar(C, R, a) for a in _az], ZF, ZDW)
AUD = Block("auditorium", _r(AX, AY, X1, Y1), ZF, ZW)
SHOPF = Block("shops-front", _r(C[0], FY, X1, AY + 2), ZF, Z1)
SHOPW = Block("shops-side", _r(FY, C[1], AX + 2, Y1), ZF, Z1)
_v = [S.polar(C, RF, a) for a in np.linspace(A0, A1, 4)]
LOBBY = Block("lobby", [C] + _v, ZF, ZM0)
TOWER = Block("tower", _r(TX - 12, TY0, TX + 12, TY1), ZF, 94.2)
BLOCKS = [AUD, DRUM, SHOPF, SHOPW, LOBBY, TOWER]
circ = lambda r: circle(C, r, 180)
D50 = circ(R)
AUDI = off(AUD.cs, -T)                               # the auditorium's inside
GP = cs_union([D50, DRUM.cs, AUD.cs, SHOPF.cs, SHOPW.cs, TOWER.cs])
UP = cs_union([D50, AUD.cs])                         # the plan of everything above the shops
CDRUM = circ(R - T) - AUD.cs                         # the drum's inside (upstairs)
CU = AUDI + CDRUM


def _plan(cs):
    return cs.offset(-0.02, JoinType.Miter, 4.0).offset(0.02, JoinType.Miter, 4.0)


# the open entry
ENTRY = S.fan(C, A0, A1, 90.0) - LOBBY.cs            # what is open, out to the street
LOBW = off(LOBBY.cs, -T)
_n0, _n1 = (math.sin(math.radians(A0)), -math.cos(math.radians(A0))), (-math.sin(math.radians(A1)), math.cos(math.radians(A1)))
WIDE = cs_union([S.fan(C, A0, A1, 90.0), S.fan(C, A0, A1, 90.0).translate((_n0[0] * T, _n0[1] * T)), S.fan(C, A0, A1, 90.0).translate((_n1[0] * T, _n1[1] * T))])
LOBRING = (WIDE ^ circ(R - 1.0)) - LOBW - ENTRY      # the entry's back and side walls
TOWU = TOWER.cs - SLOT
RING = (GP - off(GP, -T)) + ((AUD.cs - AUDI) + ((D50 - circ(R - T)) - AUDI)) + TOWU
WPLAN = _plan((RING - ENTRY) + LOBRING - SLOT)       # the ground floor's walls, up to the soffit
VOIDS = sorted((GP - WPLAN - ENTRY).decompose(), key=lambda c: -c.area())
CELLS = [c for c in VOIDS if c.area() > 300.0]


def _cell(x, y):
    d = rect(x - 0.5, y - 0.5, x + 0.5, y + 0.5)
    return next(c for c in CELLS if not (c ^ d).is_empty())


CF, CS_ = _cell(200, 40), _cell(40, 200)             # under the front and the side shops' roofs


# ================================================================== openings
def _facing(blk, nx, ny):
    return max(range(len(blk.pts)), key=lambda i: float(blk.facades()[i].n @ np.array([nx, ny])))


SHOPX = [(n, 142.1 + 29.25 * k) for k, n in enumerate(("BAKERY", "SHOES", "CAMERAS", "SODA"))]
SHOPY = [(n, 131.2 + 30.0 * k) for k, n in enumerate(("BOOKS", "FLOWERS", "HATS", "RADIO"))]
SHOPCOL = {"BAKERY": "Silver", "SHOES": "Red", "CAMERAS": "Silver", "SODA": "Turquoise", "BOOKS": "Red", "FLOWERS": "Silver", "HATS": "Turquoise", "RADIO": "Silver"}
XM = (AX + X1) / 2
YM = (AY + Y1) / 2
EXITS = (YM - 38.5, YM + 38.5)                       # the exits on the blank side
XST, XSC, XBD = 184.0, 215.0, 159.0                  # behind: the stage door, the scenery door, the balcony's door


def _ops():
    out = []

    def add(blk, n, pt, z, sp, name, fam, col, kind="window"):
        i = _facing(blk, *n)
        f = blk.facades()[i]
        u = f.L / 2 if pt is None else float((np.array(pt, float) - f.p0) @ f.u)
        o = Opening(blk, i, u, _q(z - blk.z0), sp, name, kind)
        o.fam, o.col = fam, col
        out.append(o)
        return o
    fr = {n: S.shop_front(n) for n, _ in SHOPX + SHOPY}
    for n, x in SHOPX:
        add(SHOPF, (0, -1), (x, FY), ZF + 0.6, fr[n], "SHOP-" + n, "SHOP-" + n, "Windows_" + SHOPCOL[n], "shop")
    for n, y in SHOPY:
        add(SHOPW, (-1, 0), (FY, y), ZF + 0.6, fr[n], "SHOP-" + n, "SHOP-" + n, "Windows_" + SHOPCOL[n], "shop")
    dl = S.door_lobby()
    for k in range(3):
        a = math.radians(np.linspace(A0, A1, 4)[k:k + 2].mean())
        add(LOBBY, (math.cos(a), math.sin(a)), None, ZF + 0.6, dl, f"DOORS-lobby-{k + 1}", "DOORS-lobby", "Windows_Red", "door")
    wr = S.window_ribbon()
    for j, s in enumerate((-1, 1)):
        for k in range(4):
            a = math.radians(AZ + s * (13.5 + 10.5 * k))
            add(DRUM, (math.cos(a), math.sin(a)), None, 55.6, wr, f"WINDOW-lounge-{4 * j + k + 1}", "WINDOW-lounge", "Windows_Silver")
    wb = S.window_block()
    for k, x in enumerate((XM - 12.5, XM + 12.5)):
        add(AUD, (0, -1), (x, AY), 58.4, wb, f"WINDOW-block-{k + 1}", "WINDOW-block", "Windows_Silver")
    for k, (n, y) in enumerate(SHOPY):
        add(AUD, (-1, 0), (AX, y), 73.0, S.grille(k=k), f"GRILLE-{k + 1}", f"GRILLE-{k + 1}", "Windows_Turquoise")
    wp = S.window_port()
    for s, t in ((-1, "w"), (1, "e")):
        for k in range(3):
            add(TOWER, (s, 0), (TX + 12 * s, 20.6), 60.0 + 13.0 * k, wp, f"PORTHOLE-{t}{k + 1}", "PORTHOLE", "Windows_Silver")
    dx = S.door_exit()
    for k, y in enumerate(EXITS):
        add(AUD, (1, 0), (X1, y), ZF + 0.6, dx, f"DOORS-exit-{k + 1}", "DOORS-exit", "Windows_Red", "door")
    add(AUD, (0, 1), (XBD, Y1), ZF + 0.6, S.door_exit(w=10.4, h=24.0), "DOORS-exit-3", "DOORS-exit-3", "Windows_Red", "door")
    add(AUD, (0, 1), (XST, Y1), ZF + 0.6, S.door_stage(), "DOOR-stage", "DOOR-stage", "Windows_Red", "door")
    add(AUD, (0, 1), (XBD, Y1), ZU + 1.6, S.door_balcony(), "DOOR-balcony", "DOOR-balcony", "Windows_Red", "door")
    return out


OPENINGS = _ops()


def _cuts(z0, z1):
    out = []
    for o in OPENINGS:
        z = o.block.z0 + o.v0
        if z0 <= z < z1:
            out.append(o.facade.place(ext(o.cs_on_facade(o.spec["cut"]), -T - 1.6, 3.0)))
    return union(out)


def _lands(z0, z1, g=0.3, w0=-0.02):
    """The clear ground round every insert, for the speed lines, tiles and ribs to stop at."""
    out = []
    for o in OPENINGS:
        z = o.block.z0 + o.v0
        if z0 <= z < z1:
            out.append(o.facade.place(ext(o.cs_on_facade(o.spec["landing"]).offset(g, JoinType.Miter, 4.0), w0 - 1.0, 4.0)))
    return union(out)


# ================================================================== flat pieces on the walls
FACE = {"e": lambda y, z: frame([X1, y, z], [0, 1, 0], [0, 0, 1], [1, 0, 0]), "n": lambda x, z: frame([x, Y1, z], [-1, 0, 0], [0, 0, 1], [0, 1, 0]),
        "s": lambda x, z: frame([x, AY, z], [1, 0, 0], [0, 0, 1], [0, -1, 0]), "f": lambda x, z: frame([x, FY, z], [1, 0, 0], [0, 0, 1], [0, -1, 0]),
        "w": lambda y, z: frame([FY, y, z], [0, -1, 0], [0, 0, 1], [-1, 0, 0]), "a": lambda y, z: frame([AX, y, z], [0, -1, 0], [0, 0, 1], [-1, 0, 0])}
_P = lambda w, h: rect(-w / 2, 0, w / 2, h)
PANELS = [   # name, face, middle, foot, width, height, relief
    ("SIGN-wall", "e", YM, 55.4, 96.0, 36.0, "wall"), ("PANEL-u1", "e", AY + 17.0, 55.4, 23.0, 36.0, None), ("PANEL-u2", "e", Y1 - 17.0, 55.4, 23.0, 36.0, None),
    ("PANEL-g1", "e", AY + 17.0, 11.4, 23.0, 32.0, None), ("PANEL-g2", "e", Y1 - 17.0, 11.4, 23.0, 32.0, None), ("PANEL-g3", "e", YM, 11.4, 50.0, 32.0, None),
    ("SIGN-cooled", "e", 43.0, 11.4, 47.0, 32.0, "cool"),
    ("PANEL-u3", "n", AX + 17.0, 55.4, 23.0, 36.0, None), ("PANEL-u4", "n", X1 - 17.0, 55.4, 23.0, 36.0, None),
    ("PANEL-u5", "n", XBD - 34.0, 55.4, 32.0, 36.0, None), ("PANEL-u6", "n", XBD + 34.0, 55.4, 32.0, 36.0, None),
    ("PANEL-g4", "n", 43.0, 11.4, 40.0, 32.0, None)]
PILE = [("e", y) for y in (AY + 2.6, YM - 50.7, YM + 50.7, Y1 - 2.6)] + [("n", x) for x in (AX + 2.6, AX + 31.2, X1 - 31.2, X1 - 2.6)] + [("n", x) for x in (XBD - 15.0, XBD + 15.0)]


PIERW = (116.2, 146.2, 176.2, 206.2, Y1 - 2.6)          # and on the auditorium's west wall


def _pierbox(piers):
    return union([box([-2.1, 0, -2.0], [2.1, 200, 0.5]).transform(FACE[f](c, 0.0)) for f, c in piers])


def _panels(z0, z1):
    return [p for p in PANELS if z0 <= p[3] < z1]


def _pilaster(w, h, d=0.8):
    """A pier of three tubes standing on its own foot, sloped under where it starts in the air."""
    m = [ext(_P(w, h), -0.02, d)]
    for u in (-w / 2 + 0.7, 0.0, w / 2 - 0.7):
        m.append(ext(rect(u - 0.4, 0.0, u + 0.4, h), d - 0.01, d + 0.5))
    m = union(m)
    e = np.arange(0, d + 0.5, 0.2)
    return m - union([ext(rect(-w, -1, w, 0.2 * (k + 1)), 0.2 * (k + 1), 9.0) for k in range(len(e) + 1)])


def _sign(kit, name, c1, c2, board, relief, A, t=1.4, r=0.8, group="signs", key=None):
    """A flat two-colour piece printed face up: its whole back is the glue face."""
    h = _q(t)
    a = ext(board, 0.0, h)
    b = ext(relief ^ board, h - 0.01, _q(h + r))
    m = a + b
    top = m ^ ext(board.offset(2.0), h, 20.0)
    kit.add(name, c1, m.transform(A), P=inv34(A), key=key, group=group, change=(h, c2), render=[(c1, a.transform(A)), (c2, top.transform(A))])
    return m.transform(A)


# ================================================================== the rings of the bands
def _ring(layer, plan, void, z, slot=None):
    h, orn = layer["h"], layer["orn"]
    n = int(round(h / 0.2))
    if orn == "autube":
        m = S.layered(plan, z, S.tube(n, 0.9), void)
    elif orn == "autwin":
        m = S.layered(plan, z, S.tube(5, 0.8) + [0.1] + S.tube(5, 0.8), void)
    elif orn == "audash":
        m = S.layered(plan, z, S.tube(5, 0.9) + [0.1] + S.tube(5, 0.9), void)
        g = lambda z0, z1, ph: S.upright(plan.offset(0.0), 7.0, z0, z1, 1.0, 0.1, 3.0, margin=ph)
        m = m - g(z - 1, z + 1.1, 0.0) - g(z + 1.1, z + 9, 3.5)
    elif orn == "aureeds":
        m = slab(off(plan, 0.2) - void, z, z + h) + (S.upright(plan, 2.0, z, z + h, 1.0, 0.0, 1.0, margin=0.4, rnd=True) - slab(void, z - 1, z + 9))
    elif orn == "aucap":
        o = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.3, 1.2, 1.0, 0.6]
        m = S.layered(plan, z, o[:n], void)
    else:
        raise KeyError(orn)
    return m


def _lip(cell, z, h, reach=2.0, wide=1.8):
    """A locating wall on a shelf inside a cell, for the rings and the storey above to go over."""
    return S.ledge(cell, z, reach) + slab(off(cell, -0.15) - off(cell, -wide), z - 0.01, z + h)


NOTCH = []                                           # what the bands give way to: the pylon, the fins, the stair


def _notches():
    if NOTCH:
        return NOTCH[0]
    A = S.az_frame(C, R * math.cos(math.radians(FACETS[0])), AZ, 0.0)
    m = [ext(rect(-7.25, ZM2, 7.25, 90.0), 0.0, 12.0).transform(A)]
    for x in (XM - 25, XM, XM + 25):
        m.append(box([x - 2.65, AY - 9, ZU], [x + 2.65, AY, 140.0]))
    m.append(box([XBD - 17.0, Y1, 40.0], [XBD + 10.6, Y1 + 9, ZU + 0.01]))
    NOTCH.append(union(m))
    return NOTCH[0]


def _ribs():
    """A rib behind each slim pier between two shop fronts: the pier alone, 3.4 x 5 mm, would print by itself for 34 mm."""
    xs = [(p + q) / 2 for (_, p), (_, q) in zip(SHOPX, SHOPX[1:])]
    ys = [(p + q) / 2 for (_, p), (_, q) in zip(SHOPY, SHOPY[1:])]
    return cs_union([rect(x - 2.2, FY + T - 0.1, x + 2.2, FY + T + 3.6) for x in xs] + [rect(FY + T - 0.1, y - 2.2, FY + T + 3.6, y + 2.2) for y in ys])


# ================================================================== the storeys
def walls(kit, keep):
    # ---- the ground floor
    z0, z1 = ZF, Z1
    m = slab(WPLAN, z0, ZM0) + slab(WPLAN - off(WIDE, 0.15), ZM0 - 0.01, z1)
    front = GP - ENTRY
    skin, joints = S.tiles(front, z0, z0 + HT)
    inside = slab(cs_union([off(GP, -0.3) - off(ENTRY, 0.0)]), 0, 99)
    skin = skin - slab(SLOT, 0, 99)
    lands = _lands(ZF, Z1)
    speeds = S.speed(front, (42.2, 44.2, 46.2)) + S.speed(front, (12.0,), h=0.6)
    stair = box([XBD - 70.0, Y1, 0.0], [XBD + 10.6, Y1 + 12, Z1 + 0.1])
    scen = box([XSC - 12.3, Y1 - 1, 0.0], [XSC + 12.3, Y1 + 9, 40.0])
    signs = union([box([x - 13.5, 0, 38.0], [x + 13.5, FY + 1.0, 48.0]) for _, x in SHOPX] + [box([0, y - 13.5, 38.0], [FY + 1.0, y + 13.5, 48.0]) for _, y in SHOPY])
    m = m - (speeds - signs - lands - scen - _pierbox(PILE) - slab(off(ENTRY, 2.0), 0, 99) - slab(D50.offset(1.0) ^ S.fan(C, B0 - 1, B1 + 1, 90), 0, 99))
    m = m + (skin - joints - lands - stair - scen)
    # panels in their pockets, piers between them
    piers = []
    for f, c in PILE:
        if f == "n" and 80.0 < c < 240.0:                                         # the stair, the stage door, the scenery door
            continue
        piers.append(_pilaster(4.0, z1 - z0 - HT).transform(FACE[f](c, z0 + HT)))
    m = m + union(piers)
    m = m - union([S.pocket(_P(w, h)).transform(FACE[f](c, z)) for _, f, c, z, w, h, _ in _panels(0, Z1)])
    m = m - _posters(None, cut=True)
    m = m - _cuts(0, Z1)
    # the grooves the canopies' tongues go into
    m = m - _canopies(None, cut=True)
    # ledges for the shops' roofs, the lip for the bands
    m = m + S.ledge(CF, ZR, 1.6) + S.ledge(CS_, ZR, 1.6)
    m = m + _lip(AUDI, Z1, RJ + 1.2) + (_lip(circ(R - T), Z1, RJ + 1.2) - slab(AUD.cs + off(WIDE, 0.3), 0, 99))
    m = m - slab(SLOT, 0, 99)
    m = m - _entries(None, cut=True)
    m = m ^ slab(rect(-20, -20, 300, 300), z0, 99)
    m = m + (slab(_ribs(), z0, 37.4) - _entries(None, cut=True) - lands - _cuts(0, Z1))
    kit.add("WALLS-1", "Turquoise", m, group="walls", change=(HT, "Beige"),
            render=[("Turquoise", m.trim_by_plane([0, 0, -1.0], -(z0 + HT))), ("Beige", m.trim_by_plane([0, 0, 1.0], z0 + HT))])
    # ---- everything above
    up = (AUD.cs - AUDI) + (((DRUM.cs - circ(R - T)) - AUDI))
    m = slab(up, ZU, ZDT) + slab(AUD.cs - AUDI, ZDT - 0.01, ZE)
    lands = _lands(ZU, 200.0)
    inn = slab(off(UP, -1.0), 0, 200)
    sp = S.speed(AUD.cs, (88.6, 90.8, 93.0)) + (S.speed(DRUM.cs, (69.8,), h=0.6))
    zp = lambda f, c: FACE[f](c, ZU)
    m = m - (sp - lands - _pierbox(PILE + [("a", y) for y in PIERW]))
    ribs = [_pilaster(4.0, ZE - ZU).transform(zp(f, c)) for f, c in PILE]
    ribs += [_pilaster(4.0, ZE - ZU).transform(FACE["a"](y, ZU)) for y in PIERW]
    m = m + union(ribs) - slab(AUDI, 0, 99)
    m = m - union([S.pocket(_P(w, h)).transform(FACE[f](c, z)) for _, f, c, z, w, h, _ in _panels(Z1, 200)])
    m = m - _cuts(ZU, 200.0) - union([box([x - 2.65, AY - 3, ZU - 1], [x + 2.65, AY, 140.0]) for x in (XM - 25, XM, XM + 25)])
    m = m - _masks(None, cut=True)
    m = m + _lip(AUDI, ZE, HJ(EAVE) + 1.0)
    d = circ(R - T) - AUD.cs
    m = m + (S.ledge(d, ZDT, 3.6) + slab((off(circ(R - T), -0.15) - off(circ(R - T), -1.8)) - AUD.cs, ZDT - 0.01, ZDT + 4.4)) - slab(AUDI, 0, ZE - 3)
    kit.add("WALLS-2", "Beige", m, group="walls")
    # ---- the bands
    zz = Z1
    a, b = JOINT["layers"]
    ra = _ring(a, GP, off(GP, -T), zz) + _ring(a, UP, CU, zz)
    ra = ra + slab(TOWU, zz, zz + a["h"])
    ra = ra - slab(SLOT, 0, 99) - slab(CU, 0, 99)
    kit.add("BAND-1-lower", "Turquoise", ra - _notches(), group="bands")
    kit.add("BAND-1-upper", "Red", _ring(b, UP, CU, ZA) - _notches() - slab(TOWER.cs - circ(R + 1.45), 0, 99), group="bands")
    zz = ZDT
    dp = D50 - off(AUD.cs, 0.15)
    for k, L in enumerate(DRUM_EAVE["layers"]):
        r = (_ring(L, D50, circ(R - T), zz) ^ slab(rect(-20, -20, 300, 300) - off(AUD.cs, 0.15), 0, 200)) - _notches()
        kit.add(f"BAND-2-{('lower', 'middle', 'crown')[k]}", L["role"], r, group="bands")
        zz = _q(zz + L["h"])
    zz = ZE
    for k, L in enumerate(EAVE["layers"]):
        kit.add(f"BAND-3-{('lower', 'middle', 'crown')[k]}", L["role"], _ring(L, AUD.cs, AUDI, zz) - _notches(), group="bands")
        zz = _q(zz + L["h"])
    _place(kit, OPENINGS)
    _entries(kit)
    _posters(kit)
    _canopies(kit)
    _masks(kit)
    for name, f, c, z, w, h, rel in PANELS:
        cs = _P(w, h)
        rl = None if rel is None else (S.wall_sign(w, h) if rel == "wall" else S.cool_sign(w, h))
        p, hc = S.panel(cs, rl)
        A = FACE[f](c, z)
        p = p.transform(A)
        fam = f"PANEL-{w:.0f}x{h:.0f}" if rel is None else name
        if rel is None:
            kit.add(name, "Caramel", p, P=inv34(A), key=fam, group="panels")
        else:
            At = np.vstack([A, [0, 0, 0, 1]])
            loc = p.transform(np.linalg.inv(At)[:3])
            hi = loc ^ ext(cs.offset(3.0), 0.4, 9.0)
            kit.add(name, "Caramel", p, P=inv34(A), key=fam, group="panels", change=(hc, "Beige"),
                    render=[("Caramel", (loc - ext(cs.offset(3.0), 0.4, 9.0)).transform(A)), ("Beige", hi.transform(A))])


def _place(kit, ops):
    for o in ops:
        world, P, zones = O.place(o.spec, o.local_frame(), o.col, o.col, "Glass")
        kit.add(o.name, o.col, world, P=P, key=o.fam, group="signtower" if o.name.startswith("PORTHOLE") else "inserts", render=zones)


def _entries(kit, cut=False):
    """The shops' recessed entries, glued behind their fronts."""
    out = []
    for o in OPENINGS:
        if o.kind != "shop":
            continue
        n = o.name[5:]
        A = o.local_frame()
        if cut:
            dc = S.SHOPS[n]["dc"]
            out.append(ext(rect(dc - 6.6, -0.6, dc + 6.6, 26.0), -11.0, -2.0).transform(A))
            continue
        m, g = S.shop_entry(n)
        col = {"Silver": "Windows_Red", "Red": "Windows_Silver", "Turquoise": "Windows_Silver"}[SHOPCOL[n]]
        kit.add("ENTRY-" + n, col, m.transform(A), P=inv34(A), group="inserts", render=[("Glass", g.transform(A)), (col, (m - g).transform(A))])
    return union(out) if cut else None


def _poster_frames():
    """Where the five poster cases hang: two in the entry, one either side of the drum, one by the tower."""
    out = []
    zc = ZF + HT + 2.6
    for k, (az, s) in enumerate(((A0, 1), (A1, -1))):           # on the entry's side walls, facing across it
        a = math.radians(az)
        n = (-math.sin(a) * s, math.cos(a) * s)
        p = S.polar(C, 40.6, az)
        out.append(frame([p[0], p[1], zc], [-n[1], n[0], 0], [0, 0, 1], [n[0], n[1], 0]))
    out.append(FACE["f"](83.0, zc))
    out.append(FACE["f"](95.6, zc))
    out.append(FACE["w"](88.6, zc))
    out.append(FACE["w"](101.4, zc))
    return out


def _posters(kit, cut=False):
    out = []
    cols = [("Beige", "Red"), ("Turquoise", "Yellow"), ("Red", "Yellow"), ("Beige", "Red"), ("Yellow", "Red"), ("Turquoise", "Beige")]
    for k, A in enumerate(_poster_frames()):
        bd, rl = S.poster(k)
        if cut:
            out.append(ext(bd.offset(0.15, JoinType.Round), -0.4, 2.0).transform(A))
            continue
        B = A.copy()
        B[:, 3] = A[:, 3] - A[:, 2] * 0.4
        _sign(kit, f"POSTER-{k + 1}", *cols[k], bd, rl, B, t=1.2, r=0.6)
    return union(out) if cut else None


def _canopies(kit, cut=False):
    """The rounded eyebrows: a long one over the shops on each street, short ones over the doors."""
    z = 38.6
    items = [("CANOPY-front", 127.0, 245.4, "f", "Red", 8.6), ("CANOPY-side", 115.6, 236.8, "w", "Red", 8.6)]
    items += [(f"CANOPY-exit-{k + 1}", y - 9.6, y + 9.6, "e", "Turquoise", 3.8) for k, y in enumerate(EXITS)]
    items += [("CANOPY-stage", XST - 9.0, XST + 9.0, "n", "Turquoise", 8.0)]
    out = []
    for name, a, b, f, col, d in items:
        L = b - a
        zc = z if f in "fw" else 33.4
        A = FACE[f](a if f in "fe" else b, zc)
        X = np.array([A[:, 0], A[:, 2], A[:, 1], A[:, 3]]).T                  # the canopy's (u, w, z)
        if cut:
            g = M.extrude(S.tongue(1.4, 2.0).offset(0.15, JoinType.Miter, 4.0), L - 1.6).transform(np.array([[0, 0, 1.0, 0.8], [1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
            out.append(g.transform(X))
            continue
        m = S.eyebrow(L, d=d, h=2.0, r=min(d - 0.4, 6.0))
        m = m.transform(X)
        P = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
        kit.add(name, col, m, P=P, group="canopies", key="CANOPY-exit" if "exit" in name else name)
    return union(out) if cut else None


def _masks(kit, cut=False):
    A = FACE["s"](216.0, 73.0)
    bd, rl = S.masks()
    if cut:
        return ext(bd.offset(0.15), -0.6, 3.0).transform(A)
    B = A.copy()
    B[:, 3] = A[:, 3] - A[:, 2] * 0.6
    _sign(kit, "MEDALLION-masks", "Turquoise", "Yellow", bd, rl, B, t=1.2, r=0.8)


# ================================================================== the marquee, the box office, the paving
def marquee(kit, keep):
    d50 = circ(R + 0.15)
    sweep = lambda r: ((S.fan(C, B0, B1, 160.0) ^ circ(r)) - circ(20.0)).offset(-3.6, JoinType.Miter, 4.0).offset(3.6, JoinType.Round, 2.0, 48)
    walls1 = off(WPLAN, 0.15) - off(WIDE, 0.0)
    inner = (off(WIDE, -0.15) ^ circ(R + 1.0)) - off(LOBW, 0.0)
    zone = lambda r: ((sweep(r) - d50) + inner) - walls1 ^ (off(WIDE, -0.15) + (sweep(r) - d50))
    street = zone(RM) - off(WPLAN, 0.3)                                        # what is seen from below
    # soffit: printed face down in the model, face up on the bed
    e = S.tube(10, 0.8)
    sof = union([slab(zone(RM - 0.4 + x), ZM0 + 0.2 * k, ZM0 + 0.2 * (k + 1) + 0.001 * (k < 9)) for k, x in enumerate(e)])
    seen = (street ^ circ(RM - 1.6)) - off(LOBW, 4.6)
    ribs = cs_union([circ(r + 0.45) - circ(r - 0.45) for r in (36.0, 45.6, 48.2, 57.6)] + [S.rays(C, 36.0, 45.6, A0 + 4, A1 - 4, 19, 0.9)])
    lamps = cs_union([circle(S.polar(C, r, a), 1.0, 16) for r, da in ((53.0, 4.0),) for a in np.arange(B0 + 6, B1 - 4, da)])
    kiosk = circle(S.polar(C, 42.0, AZ), 3.0, 32)
    rel = ((ribs + lamps) - kiosk) ^ seen
    rel = rel.offset(-0.3, JoinType.Miter, 4.0).offset(0.3, JoinType.Miter, 4.0)
    sof = sof + slab(rel, ZM0 - 0.6, ZM0 + 0.01)
    kit.add("MARQUEE-soffit", "Beige", sof, P=print_flip(), group="marquee", change=(2.0, "Yellow"),
            render=[("Beige", sof.trim_by_plane([0, 0, 1.0], ZM0)), ("Yellow", sof.trim_by_plane([0, 0, -1.0], -ZM0))])
    # fascia: a frame on its edge, three flats for the letter boards and an end each side
    H = ZM2 - ZM1
    da = 26.6
    flats = [(AZ - da, 28.4, "L", 1), (AZ, 28.4, "C", 0), (AZ + da, 28.4, "R", -1)]
    ap = 60.0                                                                 # the flats' distance from the middle
    vR = ap / math.cos(math.radians(da / 2))
    va = [AZ - 1.5 * da, AZ - 0.5 * da, AZ + 0.5 * da, AZ + 1.5 * da]
    e0, e1 = B0 + 2.6, B1 - 2.6
    face = poly([C] + [S.polar(C, vR, a) for a in [e0] + va + [e1]])
    pl = ((face - d50) + (inner)) - walls1
    pl = pl ^ (off(WIDE, -0.15) + (face - d50))
    fr = S.band(pl, -2.6, 0.0) + ((circ(R) - circ(R - T)) ^ pl)
    fr = fr + (cs_union([S.rays(C, 30.0, vR, a, a + 0.001, 1, 2.0) for a in va + [AZ - 0.0]]) ^ pl)
    fas = slab(fr, ZM1, ZM2)
    fas = fas + union([M.cylinder(H, 0.95, 0.95, 20).translate([*S.polar(C, vR + 0.35, a), ZM1]) for a in va])
    boards = []
    cols = {"L": ("Beige", "Red"), "C": ("Red", "Yellow"), "R": ("Beige", "Red"), "E": ("Red", "Yellow")}
    items = [(ap, a, 26.0, k, s) for a, _, k, s in flats]
    for a_, b_, s, nm in ((e0, va[0], 1, "E"), (va[-1], e1, -1, "E")):
        w = 2 * vR * math.sin(math.radians((b_ - a_) / 2))
        items.append((vR * math.cos(math.radians((b_ - a_) / 2)), (a_ + b_) / 2, w - 2.2, nm, s))
    for i, (r, a, w, k, s) in enumerate(items):
        A = S.az_frame(C, r, a, ZM1)
        bd, rl = S.marquee_board(k, w, H, s)
        boards.append(_sign(kit, "BOARD-" + ("left", "middle", "right", "end-1", "end-2")[i], *cols[k], bd, rl, A, t=1.2, r=0.6, group="marquee"))
    kit.add("MARQUEE-frame", "Red", fas - union(boards), group="marquee")
    # top: a plate edged like the soffit, speed ribs on its back, the lip for the bands
    top = union([slab(zone(RM - 0.4 + x), ZM2 + 0.2 * k, ZM2 + 0.2 * (k + 1) + 0.001 * (k < 9)) for k, x in enumerate(e)])
    A = S.az_frame(C, R * math.cos(math.radians(FACETS[0])), AZ, 0.0)
    pyl = ext(rect(-7.6, ZM2, 7.6, 90.0), 0.0, 12.0).transform(A)
    speedr = cs_union([circ(r + 0.45) - circ(r - 0.45) for r in (53.4, 55.4, 57.4)]) ^ off(zone(RM), -1.4)
    top = top + (slab(speedr, Z1 - 0.01, Z1 + 0.4) - pyl)
    lip = (circ(R - T - 0.15) - circ(R - T - 1.8)) ^ off(zone(RM), -0.4)
    top = top + slab(lip, Z1 - 0.01, ZU + 1.2)
    kit.add("MARQUEE-top", "Turquoise", top, group="marquee")
    # the pylon on it, against the drum
    body, neon = S.pylon()
    B = A.copy()
    B[:, 3] = A[:, 3] + np.array([0, 0, Z1]) + A[:, 2] * 0.02
    _sign(kit, "PYLON", "Red", "Yellow", body, neon, B, t=1.2, r=1.2, group="marquee")


def entry(kit, keep):
    """The box office on the terrazzo."""
    bc = S.polar(C, 42.0, AZ)
    region = _terr()
    rel = S.terrazzo(region, bc)
    seat = circle(bc, 6.95, 64)
    b = slab(off(region, -0.15), ZF - 1.2, ZF) + slab((rel ^ off(region, -0.15)) - seat, ZF - 0.01, ZF + 0.4)
    kit.add("TERRAZZO", "Red", b, group="foundation", change=(1.2, "Beige"),
            render=[("Red", slab(off(region, -0.15), ZF - 1.2, ZF)), ("Beige", slab((rel ^ off(region, -0.15)) - seat, ZF, ZF + 0.4))])
    base = S.booth_base().translate([*bc, ZF])
    kit.add("BOOTH-foot", "Turquoise", base, group="marquee")
    kit.add("BOOTH-glass", "Black", S.booth_glass(h=13.0).translate([*bc, ZF + 9.6 - 1.0]), group="marquee")
    kit.add("BOOTH-frame", "Silver", S.booth_frame(face=AZ).translate([*bc, ZF + 9.6]), P=print_flip(), group="marquee")


def _terr():
    return (S.fan(C, A0 + 0.6, A1 - 0.6, 90.0) ^ circ(57.6)) - off(LOBBY.cs, 0.6) - off(WPLAN, 0.6)


# ================================================================== the tower
def tower(kit, keep):
    def stage(name, w, y0, y1, z0, z1, flutes=True):
        cs = rect(TX - w / 2, y0, TX + w / 2, y1)
        m = slab(cs - SLOT, z0, z1)
        g = []
        for x in np.arange(-w / 2 + 1.6, w / 2 - 1.0, 2.4):                    # flutes down the cheeks and the back
            for y, s in ((y0, 1), (y1, -1)):
                if s > 0 and abs(x) < 7.4:
                    continue
                g.append(box([TX + x - 0.4, y - 1, z0 + 2.4], [TX + x + 0.4, y + 0.4, z1 + 1] if s > 0 else [TX + x + 0.4, y + 1, z1 + 1]) if s > 0 else
                         box([TX + x - 0.4, y - 0.4, z0 + 2.4], [TX + x + 0.4, y + 1, z1 + 1]))
        return m - union(g)

    def cap(w, y0, y1, z, h=2.4, sides=True):
        cs = rect(TX - w / 2, y0, TX + w / 2, y1)
        n = int(round(h / 0.2))
        m = S.layered(cs, z, [0.2, 0.5, 0.8, 0.9, 0.9, 0.8, 0.5, 0.5, 0.8, 0.9, 0.7, 0.3][:n])
        return m - slab(SLOT, 0, 400)
    z = ZA
    zs = [94.2, 96.6, 127.0, 129.0, 159.0, 161.0]
    m = stage("a", 24.0, TY0, TY1, z, zs[0]) - _cuts_tower()
    kit.add("TOWER-1", "Beige", m - slab(circ(R + 1.5), 0, 99), group="signtower")
    kit.add("TOWER-band-1", "Turquoise", cap(24.0, TY0, TY1, zs[0]), group="signtower")
    kit.add("TOWER-2", "Beige", stage("b", 20.4, 9.0, 33.0, zs[1], zs[2]), group="signtower")
    f2, f3 = 1.8, 1.8
    side2 = union([box([TX + s * 10.2 if s > 0 else TX - 30, 0, 0], [TX + 30 if s > 0 else TX - 10.2, 60, 400]) for s in (-1, 1)])
    side3 = union([box([TX + s * 8.0 if s > 0 else TX - 30, 0, 0], [TX + 30 if s > 0 else TX - 8.0, 60, 400]) for s in (-1, 1)])
    kit.add("TOWER-band-2", "Red", cap(20.4, 9.0, 33.0, zs[2], 2.0) - side2, group="signtower")
    kit.add("TOWER-3", "Beige", stage("c", 16.0, 10.0, 31.0, zs[3], zs[4]), group="signtower")
    kit.add("TOWER-band-3", "Turquoise", cap(16.0, 10.0, 31.0, zs[4], 2.0) - side3, group="signtower")
    # the shaft, on its back: the letters are the last layers
    zt, yf, yb = 212.0, 5.0, 26.0
    A = frame([TX, yf, ZF], [1, 0, 0], [0, 0, 1], [0, -1, 0])
    H = zt - ZF
    body = ext(rect(-6.0, 0, 6.0, H), -(yb - yf), -0.8) + union([ext(rect(-6.0 + c, 0, 6.0 - c, H - c), -0.81 + 0.2 * k, -0.6 + 0.2 * k + 0.001 * (k < 3)) for k, c in enumerate((0.1, 0.2, 0.4, 0.7))])
    # the back, clear of the stages: three sunk speed lines, the middle one tallest
    body = body - union([ext(rect(u - 0.4, 162.0, u + 0.4, t), -(yb - yf) - 1.0, -(yb - yf) + 0.4) for u, t in ((-2.6, 199.0), (0.0, 204.0), (2.6, 199.0))])
    rel = S.tower_face(H) ^ rect(-5.2, 0, 5.2, H - 1.0)
    P = inv34(A)
    m = body + ext(rel, -0.01, 0.8)
    kit.add("TOWER-shaft", "Red", m.transform(A), P=P, group="signtower", change=(yb - yf, "Yellow"),
            render=[("Red", body.transform(A)), ("Yellow", ext(rel, 0.0, 0.8).transform(A))])
    # the fins, flat against the flanks of each stage, standing on the stage below
    for tag, x, y0, y1, za, Hb, n in (("low", 10.2, 7.6, 33.0, zs[1], 41.0, 3), ("middle", 8.0, 8.0, 31.0, zs[3], 43.0, 3), ("top", 6.0, 2.4, 26.4, zs[5], 65.0, 4)):
        for s in (-1, 1):
            # u from the back edge forward, w away from the tower
            F = frame([TX + s * (x + 0.02), y1, za], [0, -1, 0], [0, 0, 1], [s, 0, 0])
            b = S.blade(y1 - y0, Hb, n)
            if s > 0:                                                          # mirror so that the axes stay right-handed
                F = frame([TX + s * (x + 0.02), y1, za], [0, 1, 0], [0, 0, 1], [1, 0, 0])
                b = b.mirror([1, 0, 0])
            kit.add(f"FIN-{tag}-{'w' if s < 0 else 'e'}", "Silver", b.transform(F), P=inv34(F), group="signtower")
    # the crown
    yc = 15.4
    kit.add("CROWN-foot", "Turquoise", S.crown_foot(11.7, 20.0).translate([TX, yc, zt]), group="signtower")
    lo, rg, hi = S.globe()
    zc = zt + 13.0 + 5.6 + 0.6
    at = lambda q: q.translate([TX, yc, zc])
    kit.add("GLOBE-lower", "Yellow", at(lo), P=print_flip(), group="signtower")
    kit.add("GLOBE-ring", "Silver", at(rg), group="signtower")
    kit.add("GLOBE-upper", "Yellow", at(hi), group="signtower")


def _cuts_tower():
    return union([o.facade.place(ext(o.cs_on_facade(o.spec["cut"]), -2.6, 3.0)) for o in OPENINGS if o.block is TOWER])


# ================================================================== roofs
RISE = 18.0


def roofs(kit, keep):
    # the shops' trays
    def tray(cs, z, ribs):
        pl = slab(off(cs, -0.15), z, z + 2.0)
        b = cs.bounds()
        inn = off(cs, -2.0)
        sm = cs_union(ribs(b)) ^ inn
        return pl + slab(sm + (off(cs, -0.15) - inn), z + 1.99, z + 2.4)
    pads = {"f": [("cooler", (212.0, 45.0), 0), ("sky", (170.0, 45.0), 90), ("vent", (140.0, 48.0), 0), ("vent", (236.0, 26.0), 0)],
            "s": [("sky", (44.0, 170.0), 0), ("vent", (44.0, 138.0), 0), ("vent", (30.0, 214.0), 0), ("vent", (54.0, 214.0), 0)]}
    foot = {"cooler": rect(-11.8, -7.8, 11.8, 7.8), "sky": rect(-8, -11, 8, 11), "vent": circle((0, 0), 4.4, 40)}
    make = {"cooler": S.cooler, "sky": S.skylight, "vent": S.mushroom}
    n = {"cooler": 0, "sky": 0, "vent": 0}
    for tag, cs in (("f", CF), ("s", CS_)):
        t = tray(cs, ZR, (lambda b: [rect(x - 0.4, b[1], x + 0.4, b[3]) for x in np.arange(b[0] + 7.0, b[2], 9.0)]) if tag == "f" else
                 (lambda b: [rect(b[0], y - 0.4, b[2], y + 0.4) for y in np.arange(b[1] + 7.0, b[3], 9.0)]))
        for kind, (x, y), rot in pads[tag]:
            f = foot[kind].rotate(rot).translate((x, y))
            t = t + slab(off(f, 1.0), ZR + 1.99, ZR + 2.4) - slab(off(f, 0.15), ZR + 2.0, ZR + 9)
            n[kind] += 1
            nm = {"cooler": "ROOF-cooler", "sky": f"ROOF-skylight-{n[kind]}", "vent": f"ROOF-ventilator-{n[kind]}"}[kind]
            kit.add(nm, "Silver" if kind != "sky" else "Gray", make[kind]().rotate([0, 0, rot]).translate([x, y, ZR + 2.0]), key=nm if kind == "cooler" else nm[:-2], group="roof")
        kit.add("ROOF-shops-" + ("front" if tag == "f" else "side"), "Gray", t, group="roof")
    # the drum's roof: a disc of rings round a flat dome
    d = off(circ(R - T) - AUD.cs, -0.15) ^ circ(R - T - 1.95)
    c0 = (52.0, 52.0)
    t = slab(d, ZDT, ZDT + 2.0) + slab((cs_union([circle(c0, r + 0.4, 96) - circle(c0, r - 0.4, 96) for r in np.arange(16.0, 90.0, 6.0)]) ^ off(d, -1.4)) + (d - off(d, -1.4)), ZDT + 1.99, ZDT + 2.4)
    dome = M.revolve(poly([(0, 0), (12.0, 0), (12.0, 1.6), (11.2, 2.4), (9.6, 4.0), (7.0, 5.4), (3.6, 6.2), (0, 6.6)]), 72)
    dome = dome + union([(M.revolve(poly([(0, 0), (12.4, 0), (12.4, 2.0), (11.6, 2.9), (10.0, 4.5), (7.2, 5.9), (3.7, 6.7), (0, 7.1)]), 72) ^ box([-20, -0.45, 0], [20, 0.45, 20])).rotate([0, 0, 22.5 * k]) for k in range(8)]) + M.cylinder(8.2, 1.8, 1.8, 24)
    t = t + dome.translate([*c0, ZDT + 1.99])
    kit.add("ROOF-drum", "Gray", t - slab(off(AUD.cs, 0.15), 0, 200), group="roof")
    # the bowstring roof between its two end walls
    v, top = S.vault(AX, X1, AY + 3.2, Y1 - 3.2, ZW, RISE)
    v = v - slab(off(AUDI, 0.05) - off(AUDI, -2.1), ZW - 1, ZW + 1.2)
    vents = [(x, y) for x in (118.0, 200.0) for y in (114.4, 194.4)]
    for k, (x, y) in enumerate(vents):
        zf = _q(min(top(x - 5.4), top(x + 5.4)) + 1.0)
        v = v + M.cylinder(zf - ZW - 2.0, 5.4, 5.4, 40).translate([x, y, ZW + 2.0]) - M.cylinder(9.0, 4.55, 4.55, 40).translate([x, y, zf - 0.4])
        kit.add(f"ROOF-ventilator-{k + 6}", "Silver", S.mushroom().translate([x, y, zf - 0.4]), key="ROOF-ventilator", group="roof")
    kit.add("ROOF-auditorium", "Gray", v, group="roof")
    W = X1 - AX + 2.0
    st = [(0.0, 10.0), (23.0, 16.6), (47.0, 25.0)]
    for tag, k, A in (("front", 0, frame([XM, AY, ZW], [1, 0, 0], [0, 0, 1], [0, -1, 0])), ("rear", 1, frame([XM, Y1, ZW], [-1, 0, 0], [0, 0, 1], [0, 1, 0]))):
        cs, rel = S.parapet(W, st, k)
        B = A.copy()
        B[:, 3] = A[:, 3] - A[:, 2] * 3.0
        if k == 0:
            rel = rel - cs_union([rect(x - 2.65, -1, x + 2.65, 99) for x in (-25, 0, 25)])
        _sign(kit, "PARAPET-" + tag, "Beige", "Turquoise", cs, rel, B, t=3.0, r=0.8, group="roof")
        pt = kit.parts[-1]                                                      # its back shows over the roof: sunk lines follow the steps
        low = rect(-200, -9, 200, 3.0)
        gr = ext(cs_union([S.band(cs, -2.4 - 2.2 * j, -1.6 - 2.2 * j) for j in range(3)]) - low, -1.0, 0.4).transform(B)
        pt.solid = pt.solid - gr
        pt.render = [(c, m - gr) for c, m in pt.render]
    for k, x in enumerate((XM - 25, XM, XM + 25)):
        A = FACE["s"](x, ZU)
        Hf = (ZW + 30.0 if k == 1 else ZW + 27.0) - ZU
        kit.add(f"FIN-wall-{k + 1}", "Silver", S.wall_fin(Hf).transform(A), P=inv34(A), key="FIN-wall-middle" if k == 1 else "FIN-wall-side", group="signtower")


# ================================================================== signs over the shops
def signs(kit, keep):
    cols = [("Red", "Yellow"), ("Turquoise", "Beige"), ("Yellow", "Red"), ("Red", "Beige")]
    cols2 = [("Turquoise", "Yellow"), ("Red", "Beige"), ("Beige", "Red"), ("Yellow", "Red")]
    z = 41.2
    for k, (n, x) in enumerate(SHOPX):
        bd, rl = S.shop_sign(n, k=(0, 1, 3, 2)[k])
        _sign(kit, "NAME-" + n, *cols[k], bd, rl, FACE["f"](x, z), t=1.2, r=0.6)
    for k, (n, y) in enumerate(SHOPY):
        bd, rl = S.shop_sign(n, k=(2, 3, 0, 1)[k])
        _sign(kit, "NAME-" + n, *cols2[k], bd, rl, FACE["w"](y, z), t=1.2, r=0.6)
    # behind: the scenery door, the stage door's lamp is its star, a fan-room vent, the exit stair
    A = FACE["n"](XSC, ZF)
    sc = S.scenery_door(24.0, 31.0)
    kit.add("DOOR-scenery", "Turquoise", sc.transform(A), P=inv34(A), group="rear")
    st, rl = S.exit_stair(XBD - 10.0, XBD + 10.0, 48.0, ZU + 1.0 - ZF)
    y0 = Y1 + 0.02
    m = st.translate([0, y0, ZF])
    Pst = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])
    kit.add("STAIR", "Gray", m, P=Pst, group="rear")
    Ar = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, y0 + 8.6], [0, 1.0, 0, ZF]])
    Pr = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    rm = M.extrude(rl, 1.2).transform(Ar)
    kit.add("STAIR-rail", "Red", rm, P=np.array([[-1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]]), group="rear")


# ================================================================== the ground
XJ = 127.4                                           # the pavement's joint, beside the tower


def base(kit, keep):
    walk = cs_union([rect(C[0], 2.0, X1 + 4.0, 248.6), rect(2.0, C[1], X1 + 4.0, 248.6), circ(60.0)])
    holes = cs_union([off(c, -9.0) for c in CELLS]) - rect(XJ - 14, 0, XJ + 14, 300) - off(_terr(), 6.0)
    tb = rect(XJ - 14, 0, XJ + 14, 300) - cs_union([rect(0, y0, 300, y1) for y0, y1 in ((-9, 34), (66, 92), (218, 300))])
    holes = holes + (cs_union([off(c, -9.0) for c in CELLS]) ^ tb)
    pl = walk - holes
    m = slab(off(pl, 0.0), 0.0, ZF - 0.6) + slab(pl - S.band(walk, -0.5, 0.0), ZF - 0.61, ZF)
    # joints: a kerb line, then flags across the walk
    out = walk - off(GP, 0.8)
    j = [S.band(walk, -2.6, -2.1)]
    fl = []
    for x in [XJ + 11.8 * k for k in range(-4, 11)]:
        fl.append(rect(x - 0.25, 0, x + 0.25, 60.0))
        fl.append(rect(x - 0.25, Y1, x + 0.25, 300))
    for y in [104.6 + 11.9 * k for k in range(-1, 12)]:
        fl.append(rect(0, y - 0.25, 60.0, y + 0.25))
        fl.append(rect(X1, y - 0.25, 300, y + 0.25))
    arcs = [S.rays(C, 40.0, 90.0, a, a + 0.001, 1, 0.5) for a in np.arange(B0 - 8, B1 + 14, 11.0)]
    fl = (cs_union(fl) - circ(62.0)) + (cs_union(arcs) ^ (S.fan(C, 160, 292, 90.0) ^ circ(62.0)))
    j.append(fl ^ off(walk, -2.4))
    m = m - slab(cs_union(j) ^ out, ZF - 0.4, ZF + 1)
    m = m - slab(_terr(), ZF - 1.2, ZF + 1)
    # low lips inside the walls
    lips = union([slab(off(c, -0.2) - off(c, -1.6), ZF - 0.01, ZF + 1.2) for c in CELLS])
    clr = []
    for o in OPENINGS:
        if o.block.z0 + o.v0 < 10:
            b = o.spec["cut"].bounds()
            clr.append(ext(rect(b[0] - 1.0, -9, b[2] + 1.0, 9), -12.0, 3.0).transform(o.local_frame()))
    m = m + ((lips - union(clr) - slab(off(_ribs(), 0.3), 0, 9)) ^ slab(pl, 0, 9))
    cut = lambda s: slab(rect(-50, -50, XJ - 0.05, 400) if s < 0 else rect(XJ + 0.05, -50, 400, 400), -1, 20)
    # dovetails under the building tie the halves
    dv = cs_union([poly([(XJ - 0.2, y - 3.4), (XJ + 5.0, y - 5.0), (XJ + 5.0, y + 5.0), (XJ - 0.2, y + 3.4)]) for y in (25.6, 80.0, 226.0)])
    w = (m ^ cut(-1)) + slab(dv, 0.0, ZF)
    e = (m ^ cut(1)) - slab(off(dv, 0.12), -1, 20)
    kit.add("BASE-west", "Gray", w, group="foundation")
    kit.add("BASE-east", "Gray", e, group="foundation")


SECTIONS = (walls, marquee, entry, tower, roofs, signs, base)


def build(kit=None, only=None):
    kit = kit or Kit(NAME, COLORS, RENDER_MAT)
    kit.parts.clear()
    t0 = time.time()
    keep = []
    for fn in SECTIONS:
        if only and fn.__name__ not in only:
            continue
        fn(kit, keep)
        print(fn.__name__, round(time.time() - t0, 1), flush=True)
    print("specks dropped:", kit.drop_specks())
    return kit


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = os.path.join(HERE, "..", "..", "out", "aurelia")
    os.makedirs(OUT, exist_ok=True)
    only = [a[5:] for a in sys.argv if a.startswith("only=")] or None
    kit = build(only=only)
    print(len(kit.parts), "parts")
    json.dump({"materials": PALETTE, "views": VIEWS}, open(os.path.join(OUT, "palette.json"), "w"), indent=1)
    if "check" in sys.argv:
        bad = kit.interference()
        print("interfering pairs:", len(bad))
        for b in bad[:80]:
            print("  ", b)
        print("bed:", kit.bed_check())
        for p in kit.parts:
            n = [c.volume() for c in p.solid.decompose() if c.volume() > 0.01]
            if len(n) > 1:
                print("pieces:", p.name, len(n), [round(v, 1) for v in sorted(n)[:4]])
    kit.render_npz(os.path.join(OUT, "aurelia.npz"))
    if "parts" in sys.argv:                          # the parts, the plates and their list, unsliced
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
    if "export" in sys.argv:
        from hoarch.kit import slice_check
        kit.export(os.path.join(OUT, "kit"), layer=0.2)
        slice_check(os.path.join(OUT, "kit"), os.path.join(HERE, "..", "..", "slicer", "bambu_like.ini"), layer=0.2,
                    supported=("Windows_",))
