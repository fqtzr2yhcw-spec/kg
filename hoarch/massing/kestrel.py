"""Massing 130: a salmon cannery on pilings (after the Kake Cannery, Alaska, two-storey frame
buildings on about 500 posts joined by boardwalks: National Historic Landmark, HAER AK-26).

New: a building with no ground. Everything stands on piles over the water: the long cannery and
a hip-roofed warehouse side by side, a net loft across a gap of open water with a covered bridge
to it, a dock along the front with a fish ladder climbing out of the water, a derrick and a
scale house. Front faces -y (the water).
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab

m = Model()
ZD = 25.0
m.add("water", bx(4, 4, 0, 250, 236, 2.0))
decks = [(8, 10, 168, 60), (8, 58, 146, 228), (176, 84, 246, 214), (146, 64, 178, 84), (166, 40, 246, 86)]
for x0, y0, x1, y1 in decks:
    m.add("deck", bx(x0, y0, ZD - 4, x1, y1, ZD))
D = None
for d in decks:
    D = rect(*d) if D is None else D + rect(*d)
D = D.offset(-2.2, JoinType.Miter)
for x in np.arange(12, 246, 19.4):                                             # the pile rows
    for y in np.arange(13, 230, 19.4):
        q = CS.circle(1.9, 14).translate((x, y)) ^ D
        if q.area() > 9:
            m.add("chimney", slab(CS.circle(2.0, 14).translate((x, y)), 1, ZD - 3))
for y in (13.0, 32.4):   # sway braces on the front rows
    for x in np.arange(12, 150, 19.4):
        bar(m, "chimney", (x, y, 4), (x + 19.4, y, ZD - 2), 1.8)
# the cannery: long gable, two storeys, gable end to the water
A = (14, 60, 82, 224)
block(m, A[0], A[1], A[2], A[3], ZD - 1, gable_y(A[0], A[2], ZD + 58, 0.66), over=3.4, rake=3.4)
RA = ZD + 58 + 0.66 * 34
grid(m, "x", -1, 60, (25, 48, 71), 11, [(ZD + 34, ZD + 50)], bars=(3, 3), lintel=True)
grid(m, "x", -1, 60, (24, 72), 12, [(ZD + 9, ZD + 24)], bars=(3, 3), lintel=True)
win(m, "x", -1, 60, 38, 58, ZD + 0.5, ZD + 26, pane="leaf", bars=(2, 1), sill=False, lintel=True)
grid(m, "x", -1, 60, (48,), 13, [(ZD + 60, ZD + 74)], bars=(3, 3), lintel=True)
grid(m, "y", -1, 14, even(64, 220, 9), 11, [(ZD + 9, ZD + 25), (ZD + 35, ZD + 50)], bars=(3, 3), lintel=True)
grid(m, "x", 1, 224, (28, 48, 68), 11, [(ZD + 9, ZD + 25), (ZD + 35, ZD + 50)], bars=(3, 3), lintel=True)
grid(m, "y", 1, 82, even(64, 220, 9), 10, [(ZD + 42, ZD + 52)], bars=(3, 2), lintel=True) if False else None
block(m, 40, 92, 56, 200, RA - 8, gable_y(40, 56, RA + 7, 0.6), over=2.2, wall="upper", th=1.8)     # the steam vent
grid(m, "y", -1, 40, even(94, 198, 8), 9, [(RA - 0.5, RA + 6)], bars=(3, 1), mat="upper", sill=False)
grid(m, "y", 1, 56, even(94, 198, 8), 9, [(RA - 0.5, RA + 6)], bars=(3, 1), mat="upper", sill=False)
# the warehouse: lower, hipped, set back from the dock
block(m, 81, 84, 142, 222, ZD - 1, hip(81, 84, 142, 222, ZD + 44, 0.62), over=3.2)
grid(m, "x", -1, 84, (96, 127), 12, [(ZD + 24, ZD + 38)], bars=(3, 3), lintel=True)
win(m, "x", -1, 84, 103, 121, ZD + 0.5, ZD + 25, pane="leaf", bars=(2, 1), sill=False, lintel=True)
grid(m, "y", 1, 142, [98, 112, 170, 188, 206], 11, [(ZD + 24, ZD + 38)], bars=(3, 3), lintel=True)
win(m, "y", 1, 142, 134, 152, ZD + 0.5, ZD + 25, pane="leaf", bars=(2, 1), sill=False, lintel=True)
grid(m, "x", 1, 222, (96, 111, 126), 11, [(ZD + 24, ZD + 38)], bars=(3, 3), lintel=True)
# the net loft across the water, gable facing the front, its hoist beam, the covered bridge
block(m, 182, 96, 240, 208, ZD - 1, gable_y(182, 240, ZD + 52, 0.85), over=3.4, rake=4.0)
grid(m, "x", -1, 96, (196, 226), 11, [(ZD + 10, ZD + 25), (ZD + 34, ZD + 48)], bars=(3, 3), lintel=True)
win(m, "x", -1, 96, 204, 218, ZD + 34, ZD + 56, pane="leaf", bars=(2, 1), sill=False, lintel=True)
win(m, "x", -1, 96, 204, 218, ZD + 0.5, ZD + 25, pane="leaf", bars=(2, 1), sill=False, lintel=True)
bar(m, "deck", (211, 104, ZD + 68), (211, 84, ZD + 68), 2.4)
for s, x in ((-1, 182), (1, 240)):
    grid(m, "y", s, x, even(100, 204, 6), 11, [(ZD + 10, ZD + 25), (ZD + 34, ZD + 47)] if s > 0 else [(ZD + 34, ZD + 47)], bars=(3, 3), lintel=True)
grid(m, "x", 1, 208, (196, 211, 226), 11, [(ZD + 10, ZD + 25), (ZD + 34, ZD + 48)], bars=(3, 3), lintel=True)
gallery(m, "upper", (141, 126, ZD + 27), (183, 126, ZD + 27), 18, 17)
grid(m, "x", -1, 117, (153, 171), 9, [(ZD + 32, ZD + 41)], bars=(3, 2), mat="upper")
grid(m, "x", 1, 135, (153, 171), 9, [(ZD + 32, ZD + 41)], bars=(3, 2), mat="upper")
# fish ladder out of the water up to the cannery's loft
bar(m, "deck", (140, 8, 3), (90, 72, ZD + 42), 1.0)
m.add("trim", M.hull_points([(146, 4, 1.5), (138, 4, 1.5), (146, 4, 6.5), (138, 4, 6.5), (100, 70, ZD + 40), (92, 70, ZD + 40), (100, 70, ZD + 46), (92, 70, ZD + 46)]))
for t in (0.36, 0.68):
    x, y, z = 142 - 46 * t, 4 + 66 * t, 2 + (ZD + 38) * t
    for s in (-1, 1):
        bar(m, "deck", (x + s * 5, y, ZD - 2), (x + s * 3, y, z + 2), 2.0)
m.add("upper", bx(84, 62, ZD - 1, 104, 85, ZD + 52))
block(m, 84, 62, 104, 85, ZD, gable_y(84, 104, ZD + 54, 0.6), over=2.2, wall="upper", th=1.8)
grid(m, "x", -1, 62, (89,), 6, [(ZD + 8, ZD + 24)], bars=(1, 2), mat="upper", lintel=True)
# scale house, derrick, boiler stack, rails
block(m, 206, 48, 240, 76, ZD - 1, hip(206, 48, 240, 76, ZD + 27, 0.6), over=3.0)
win(m, "x", -1, 48, 210, 219, ZD + 0.5, ZD + 22, pane="leaf", bars=(1, 3), sill=False, lintel=True)
grid(m, "x", -1, 48, (230,), 11, [(ZD + 9, ZD + 21)], bars=(3, 2), lintel=True)
grid(m, "y", 1, 240, (62,), 13, [(ZD + 9, ZD + 21)], bars=(3, 2), lintel=True)
tube(m, "deck", (22, 20, ZD - 1), (22, 20, ZD + 58), 2.0)
tube(m, "deck", (22, 20, ZD + 6), (60, 8, ZD + 48), 1.5)
tube(m, "deck", (22, 20, ZD + 57), (60, 8, ZD + 47), 0.9)
for p in ((12, 38), (40, 40)):
    tube(m, "deck", (p[0], p[1], ZD - 1), (22, 20, ZD + 56), 1.2)
m.add("chimney", M.cylinder(86, 3.6, 3.0, 32).translate([112, 200, ZD + 40]) + bx(104, 192, ZD + 40, 120, 208, ZD + 62))
for x0, x1, y in ((168, 246, 41), (178, 246, 213)):
    pass
for a, b in (((8, 11), (130, 11)), ((150, 11), (167, 11)), ((167, 11), (167, 40)), ((167, 41), (245, 41)), ((245, 41), (245, 84)), ((9, 11), (9, 58))):
    a, b = np.array(a, float), np.array(b, float)
    for k in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 13) + 1)):
        p = a + (b - a) * k
        m.add("deck", bx(p[0] - 0.8, p[1] - 0.8, ZD - 1, p[0] + 0.8, p[1] + 0.8, ZD + 11))
    for z in (5.0, 10.4):
        bar(m, "deck", (*a, ZD + z), (*b, ZD + z), 1.2)
man(m, 118, 26, ZD)
man(m, 196, 60, ZD, 30)
finish(m, sys.argv[2])
