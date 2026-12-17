"""Waterfront (December 2026): a timber boat pier on pilings, a floating dock with two finger slips and the
aluminium gangway between them, sold as one set. For the 0.4 mm nozzle at 0.20 mm layers, printed upright.

The pier's piles stand on a 0.6 mm ladder of strips that ties their feet together on the plate; it goes under
the water pour (or trim it off and set the piles in holes). The piles are creosote black up to the pile caps,
the timber above weathered gray-brown: one colour change, which reads as the tide line on the piles. The
floating dock's floats are white, its frame and deck gray-brown, one change."""
import numpy as np
from manifold3d import Manifold as M

from .kit import B, C, D, U, ft
from .base import _p, entry, put

PIER_L, PIER_W = 130.0, 30.0
DECK_Z = 16.0                       # the pier's deck top over the water
PLANK_T, STRINGER, CAP_H = 0.8, 1.6, 2.6
CAP_Z = DECK_Z - PLANK_T - STRINGER - CAP_H          # bottom of the pile caps: the colour change
PILE_R = 1.75
TIMBER = "Dark Brown"
CREOSOTE = "Black"
FLOAT = "White"


def _planks_across(x0, x1, y0, y1, z, t=PLANK_T, w=2.2, gap=0.35, seed=1):
    """Deck planks laid across (along y) from x0 to x1, small random end offsets, nail lines at the stringers."""
    rng = np.random.default_rng(seed)
    out = []
    x = x0
    while x < x1 - 0.5:
        xa = min(x + w, x1)
        e0, e1 = rng.uniform(0, 0.35), rng.uniform(0, 0.35)
        out.append(B(x, y0 + e0, z, xa, y1 - e1, z + t))
        x = xa + gap
    return out


def bollard(x, y, z):
    return U(C(x, y, z - 0.01, z + 1.8, 0.85, 20), C(x, y, z + 1.8, z + 2.3, 1.1, 20))


def cleat(x, y, z, along="x"):
    a = B(-1.2, -0.3, 0.0, 1.2, 0.3, 0.7) if along == "x" else B(-0.3, -1.2, 0.0, 0.3, 1.2, 0.7)
    return U(a, B(-0.35, -0.35, -0.01, 0.35, 0.35, 0.5)).translate([x, y, z])


def boat_pier():
    """The timber pier: seven bents of two piles with caps, five stringers, the plank deck across them, walers
    along both rows of piles, fender piles standing proud along the boat side with a rub rail, a ladder down the
    boat side, bollards at the corners, cleats along the edge and a dock box at the outer end."""
    xs = np.linspace(4.0, PIER_L - 4.0, 7)
    yp = PIER_W / 2 - 2.5
    ms = []
    for x in xs:
        for y in (-yp, yp):
            ms.append(C(x, y, 0.0, CAP_Z + 0.5, PILE_R, 24))
        ms.append(B(x - 1.5, -PIER_W / 2, CAP_Z, x + 1.5, PIER_W / 2, CAP_Z + CAP_H))          # pile cap
    for y in np.linspace(-PIER_W / 2 + 1.5, PIER_W / 2 - 1.5, 5):                             # stringers
        ms.append(B(0.0, y - 0.8, CAP_Z + CAP_H - 0.01, PIER_L, y + 0.8, CAP_Z + CAP_H + STRINGER))
    ms += _planks_across(0.0, PIER_L, -PIER_W / 2, PIER_W / 2, DECK_Z - PLANK_T - 0.01)
    for y in (-yp - PILE_R, yp + PILE_R - 1.2):                                               # walers
        ms.append(B(1.0, y, 6.0, PIER_L - 1.0, y + 1.2, 7.6))
    yf = -PIER_W / 2 - 1.4                                                                   # fender piles, boat side
    for x in np.arange(10.0, PIER_L - 5.0, 15.0):
        ms.append(C(x, yf, 0.0, DECK_Z + 2.2, 1.3, 20))
        ms.append(B(x - 1.0, yf + 0.5, CAP_Z, x + 1.0, -PIER_W / 2 + 0.3, CAP_Z + CAP_H))        # chock to the cap line
    ms.append(B(2.0, yf - 1.0, DECK_Z - 2.6, PIER_L - 2.0, yf + 0.6, DECK_Z - 0.8))           # rub rail
    lx = 52.0                                                                                 # ladder down the boat side
    for dx in (-2.2, 2.2):
        ms.append(B(lx + dx - 0.5, yf - 0.3, 0.0, lx + dx + 0.5, yf + 0.6, DECK_Z + 0.8))
    ms.append(B(lx - 3.2, yf - 0.6, 0.0, lx + 3.2, -yp, 0.6))                                   # the ladder's foot strip
    for z in np.arange(2.5, DECK_Z - 1.0, 2.6):
        ms.append(B(lx - 2.2, yf - 0.1, z, lx + 2.2, yf + 0.4, z + 0.5))
    for x in (5.0, PIER_L - 5.0):
        for y in (-PIER_W / 2 + 2.0, PIER_W / 2 - 2.0):
            ms.append(bollard(x, y, DECK_Z))
    for x in (30.0, 75.0, 100.0):
        ms.append(cleat(x, -PIER_W / 2 + 1.2, DECK_Z - 0.01))
    ms.append(U(B(PIER_L - 16.0, 4.0, DECK_Z - 0.01, PIER_L - 9.0, 9.5, DECK_Z + 3.4),
                B(PIER_L - 16.3, 3.7, DECK_Z + 3.4, PIER_L - 8.7, 9.8, DECK_Z + 3.9)))            # dock box and lid
    # the ladder of strips tying the pile feet on the plate
    for y in (-yp, yp):
        ms.append(B(xs[0] - 2.4, y - 2.4, 0.0, xs[-1] + 2.4, y + 2.4, 0.6))
    for x in xs:
        ms.append(B(x - 1.6, -yp, 0.0, x + 1.6, yp, 0.6))
    for x in np.arange(10.0, PIER_L - 5.0, 15.0):
        ms.append(B(x - 1.6, yf, 0.0, x + 1.6, -yp, 0.6))
    return U(ms)


FD_L, FD_W, FD_Z = 100.0, 14.0, 3.6          # floating dock: main walk length, width, deck top
FIN_L, FIN_W = 42.0, 8.0
FLOAT_H = 2.4


def floating_dock():
    """A floating dock: the main walk and two finger slips in one piece, white float tubs under a timber frame
    with its fascia, planks across, cleats at every slip and a bumper strip along the outer edges."""
    ms = []
    walks = [(0.0, FD_L, 0.0, FD_W)] + [(x, x + FIN_W, -FIN_L, 0.01) for x in (30.0, 70.0)]
    for x0, x1, y0, y1 in walks:
        n = max(1, int((x1 - x0) / 15.0)) if x1 - x0 > FIN_W + 1 else 1
        m = max(1, int((y1 - y0) / 15.0)) if y1 - y0 > FD_W + 1 else 1
        for i in range(n):
            for j in range(m):
                a0, a1 = x0 + (x1 - x0) * i / n + 0.6, x0 + (x1 - x0) * (i + 1) / n - 0.6
                b0, b1 = y0 + (y1 - y0) * j / m + 0.6, y0 + (y1 - y0) * (j + 1) / m - 0.6
                ms.append(M.hull_points([(x, y, 0.0) for x in (a0 + 0.4, a1 - 0.4) for y in (b0 + 0.4, b1 - 0.4)] +
                                        [(x, y, FLOAT_H) for x in (a0, a1) for y in (b0, b1)]))          # float tubs
        ms.append(B(x0, y0, FLOAT_H - 0.01, x1, y1, FD_Z - PLANK_T))                                 # frame
        ms.append(B(x0 - 0.4, y0 - 0.4 if y0 < -1 else y0, FLOAT_H - 0.3, x1 + 0.4, y1 + (0.4 if y1 > 1 else 0), FD_Z - PLANK_T))  # fascia
    ms += _planks_across(0.0, FD_L, 0.0, FD_W, FD_Z - PLANK_T - 0.01, seed=3)
    for x0 in (30.0, 70.0):
        for k, y in enumerate(np.arange(-FIN_L, -0.5, 2.55)):
            ms.append(B(x0 + 0.1, y, FD_Z - PLANK_T - 0.01, x0 + FIN_W - 0.1, y + 2.2, FD_Z))
        for y in (-FIN_L + 3.0, -FIN_L / 2):
            ms.append(cleat(x0 + 0.9, y, FD_Z - 0.01, "y"))
            ms.append(cleat(x0 + FIN_W - 0.9, y, FD_Z - 0.01, "y"))
    for x in (8.0, 50.0, 92.0):
        ms.append(cleat(x, FD_W - 1.0, FD_Z - 0.01))
    return U(ms)


def gangway(L=48.0, W=8.0):
    """An aluminium gangway: the tread plate with its cleats, the two side trusses (top and bottom chords, posts
    and 45 degree diagonals) and the roller plate at the low end, printed upright on its tread."""
    ms = [B(0, -W / 2, 0, L, W / 2, 0.8)]
    for x in np.arange(2.0, L - 1.0, 2.4):
        ms.append(B(x - 0.25, -W / 2 + 0.8, 0.79, x + 0.25, W / 2 - 0.8, 1.15))
    H = 5.0
    for s in (-1, 1):
        y0, y1 = (s * W / 2 - 0.6, s * W / 2) if s > 0 else (s * W / 2, s * W / 2 + 0.6)
        ms.append(B(0, y0, 0, L, y1, 1.6))
        ms.append(B(0, y0, H - 0.8, L, y1, H))
        posts = np.linspace(0.3, L - 0.3, 9)
        for x in posts:
            ms.append(B(x - 0.3, y0, 0, x + 0.3, y1, H))
        for a, b in zip(posts[:-1], posts[1:]):
            m = M.hull_points([(xx, y, z) for y in (y0, y1) for (xx, z) in ((a, 1.5), (a + 0.6, 1.5), (b - 0.6, H - 0.7), (b, H - 0.7))])
            ms.append(m)
    return U([m for m in ms if m.volume() > 0.001])


def scene_pier():
    mats = {"water": [B(-40.0, -95.0, -0.2, PIER_L + 30.0, 40.0, 0.25)]}
    put(mats, boat_pier(), CREOSOTE, (CAP_Z, TIMBER), PIER_L / 2, 0.0, 0.0)
    fd = floating_dock()
    lh = (48.0 ** 2 - (DECK_Z - FD_Z) ** 2) ** 0.5
    y_walk = -13.0 - lh + 8.0                              # the main walk's edge nearest the pier
    fb = fd.bounding_box()
    put(mats, fd, FLOAT, (FLOAT_H, TIMBER), 50.0, y_walk - FD_W + (fb[4] - fb[1]) / 2 - (fb[4] - FD_W), 0.0)
    g = gangway()
    ang = np.degrees(np.arcsin((DECK_Z - FD_Z) / 48.0))
    g = g.rotate([0, 0, 90]).rotate([ang, 0, 0])
    gb = g.bounding_box()
    mats.setdefault("silver", []).append(g.translate([90.0 - (gb[0] + gb[3]) / 2, -13.0 - gb[4], FD_Z - gb[2] + 0.1]))
    return mats


ENTRIES = [
    entry("boatpier", "S", "Boat Pier and Floating Dock", 1,
          "A lakeside or harbour boat landing in three pieces: a 130 mm timber pier on fourteen creosoted piles with pile "
          "caps, stringers and a plank deck, walers, fender piles and a rub rail along the boat side, a ladder, bollards, "
          "cleats and a dock box; a floating dock with two finger slips on white float tubs, its plank deck, fascia and "
          "cleats; and an aluminium gangway with trussed sides to run down from the pier to the float.",
          [_p("Boat-pier", boat_pier, CREOSOTE, 1, (CAP_Z, TIMBER),
              note="the 0.6 mm strips at the piles' feet go under the water pour"),
           _p("Floating-dock", floating_dock, FLOAT, 1, (FLOAT_H, TIMBER)),
           _p("Gangway", gangway, "Silver", 1)],
          "34.99", "HO Scale Boat Pier and Floating Dock with Gangway | Lake or Harbor Scenery | Printed | 1:87",
          ["boat dock", "boat pier", "floating dock", "fishing pier", "marina", "lake scene", "harbor", "waterfront",
           "wood pier"],
          dict(ebay="HO Scale Boat Pier and Floating Dock with Gangway Marina Lake Scenery 1:87", car="lake, river or "
               "harbour scenes (pier deck 16 mm over the water, 130 x 30 mm; float 100 x 56 mm)",
               era="Steam / Modern (1900s-present)", colors="Black and gray-brown timber, white floats, silver gangway",
               ship=6.5, pack=1.5),
          scene=scene_pier, views={"hero": [-24, 30, 60, 0.82, [0, 0, 0]], "rear": [160, 30, 60, 0.85, [0, 0, 0]]},
          mats={"water": ["#3E5E6A", 0.06, 0.0]}),
]
