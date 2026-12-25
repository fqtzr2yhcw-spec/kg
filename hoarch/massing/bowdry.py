"""Massing 131: a county courthouse (after James Riely Gordon's Texas courthouses: Ellis County,
Waxahachie, 1897, red sandstone and granite; Wise County, Decatur, 1896).

New: a building with four fronts. A Greek cross with a gable on each arm, a round arcaded porch in
each corner between the arms with a balcony over it, stair turrets beside the gables and a great
clock tower growing out of the crossing. It stands on a stepped terrace on the square.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
A, W, C = 100.0, 35.0, 66.0                                                    # arm length, half width, the core
Z0, Z1, Z2, ZE = 14.0, 58.0, 100.0, 104.0
T = rect(-118, -118, 118, 118) - rect(-118, -118, -84, -84) - rect(84, -118, 118, -84) - rect(-118, 84, -84, 118) - rect(84, 84, 118, 118)
m.add("base", slab(T, 0, 2.4))
P = rect(-A, -W, A, W) + rect(-W, -A, W, A) + rect(-C, -C, C, C)
m.add("base", slab(P.offset(1.6, JoinType.Miter), 0, Z0))
m.add("wall", slab(rect(-C, -C, C, C), Z0 - 1, ZE - 1))
m.add("roof", skin_roof(rect_fp(-C, -C, C, C, 3.0), hip(-C - 3, -C - 3, C + 3, C + 3, ZE - 4, 1.0), th=2.8, zlo=Z0))
for k in range(4):
    s = Model()
    # one arm, drawn as the front one (toward -y)
    s.add("wall", roof(rect_fp(-W, -A, W, 0), Z0 - 1, sunk(gable_y(-W, W, ZE, 1.12), 1.4)))
    s.add("roof", skin_roof([(-W - 2.6, -A + 2.5), (W + 2.6, -A + 2.5), (W + 2.6, 0), (-W - 2.6, 0)], gable_y(-W, W, ZE, 1.12), th=2.8))
    g = CS([[(-W - 1, ZE - 6), (W + 1, ZE - 6), (W + 1, ZE + 3), (6, ZE + 44), (6, ZE + 52), (-6, ZE + 52), (-6, ZE + 44), (-W - 1, ZE + 3)]])
    s.add("wall", face_panel("x", -1, -A, g, -4.0, 0.0))
    s.add("trim", face_panel("x", -1, -A, (g.offset(1.8, JoinType.Miter) - g) ^ rect(-60, ZE + 1, 60, ZE + 90), -4.6, 0.8))
    for z in (Z0 + 1.5, Z1, Z2 + 1):
        s.add("trim", slab(rect(-W, -A, W, -C + 1).offset(1.0, JoinType.Miter), z - 1.4, z + 1.0))
    grid(s, "x", -1, -A, (-22, 0, 22), 13, [(Z0 + 11, Z1 - 7)], bars=(2, 3), lintel=True)
    grid(s, "x", -1, -A, (-22, 0, 22), 13, [(Z1 + 7, Z2 - 4)], head="round", bars=(2, 4))
    grid(s, "x", -1, -A, (-8.5, 8.5), 9, [(ZE + 6, ZE + 24)], head="round", bars=(2, 2))
    for sx in (-1, 1):
        grid(s, "y", sx, sx * W, (-A + 13,), 11, [(Z0 + 11, Z1 - 7)], bars=(2, 3), lintel=True)
        grid(s, "y", sx, sx * W, (-A + 13,), 11, [(Z1 + 7, Z2 - 4)], head="round", bars=(2, 4))
    # a stair turret at one side of the gable, a pier at the other
    c = (-W, -A + 3)
    s.add("wall", slab(circle(c, 9.5, 48), Z0 - 1, ZE + 20))
    for z in (Z1, Z2 + 1, ZE + 16):
        s.add("trim", slab(circle(c, 10.6, 48), z - 1.4, z + 1.4))
    s.add("roof", cone(c, 11.6, ZE + 20, 32, 48))
    for z0, z1 in ((Z0 + 14, Z1 - 12), (Z1 + 10, Z2 - 10), (ZE, ZE + 13)):
        win_drum(s, c, 9.5, -110, 4.6, z0, z1, bars=(1, 2), d=1.2)
    s.add("wall", bx(W - 4, -A - 1.8, Z0 - 1, W + 4, -A + 6, ZE + 12))
    s.add("roof", M.hull_points([(W + a * 5, -A + 2 + b * 5, ZE + 12) for a in (-1, 1) for b in (-1, 1)] + [(W, -A + 2, ZE + 25)]))
    # the corner porch between this arm and the next: a round arcade, a balcony, an upper loggia
    q = (C - 5, -C + 5)
    R = 35.0
    ring_ = circle(q, R, 96) - circle(q, R - 6, 96)
    s.add("base", slab(circle(q, R + 2, 96), 0, Z0))
    for n, dr in enumerate((6.5, 10.0, 13.5, 17.0)):
        s.add("base", slab(circle(q, R + dr - 1.5, 96) ^ poly([q, (q[0] + 90, q[1] - 34), (q[0] + 90, q[1] - 90), (q[0] + 34, q[1] - 90)]), 0, Z0 - 3 * (n + 1)))
    s.add("wall", slab(ring_, Z0 + 26, Z1 - 5))
    s.add("trim", slab(circle(q, R + 1.4, 96) - circle(q, R - 7, 96), Z1 - 6, Z1 - 2.6))
    s.add("deck", slab(circle(q, R, 96), Z1 - 4, Z1 - 1.5))
    s.add("wall", slab(ring_ ^ circle(q, R + 1, 96), Z1 - 3, Z1 + 8) - slab(circle(q, R - 2.4, 96), Z1 - 9, Z1 + 20))
    s.add("trim", slab(circle(q, R + 0.8, 96) - circle(q, R - 3.2, 96), Z1 + 8, Z1 + 9.6))
    azs = (-105, -75, -45, -15, 15)
    for az in np.arange(-120, 31, 30):
        x, y = q[0] + (R - 3) * np.cos(np.radians(az)), q[1] + (R - 3) * np.sin(np.radians(az))
        s.add("trim", M.cylinder(Z1 - Z0 - 14, 2.6, 2.3, 20).translate([x, y, Z0 - 0.5]) + bx(-3.4, -3.4, Z0 + 24, 3.4, 3.4, Z0 + 27).rotate([0, 0, az]).translate([x, y, 0]))
    for az in azs:                                                             # the arches cut through the ring
        s.cut("wall", face_panel("x", -1, 0.0, CS([round_head(-6.2, 6.2, Z0, Z0 + 31)]), -10, 6).translate([0, -R, 0]).rotate([0, 0, az + 90]).translate([q[0], q[1], 0]))
    win(s, "x", -1, -C, C - 28, C - 16, Z0 + 0.5, Z1 - 12, head="round", pane="leaf", bars=(2, 1), sill=False)
    win(s, "y", 1, C, -C + 16, -C + 28, Z0 + 0.5, Z1 - 12, head="round", pane="leaf", bars=(2, 1), sill=False)
    merge(m, s, 90.0 * k)
    m.cut("wall", face_panel("x", -1, -C, CS([round_head(C - 28, C - 16, Z0 + 0.5, Z1 - 18)]), -1.6, 3).rotate([0, 0, 90 * k]))
    m.cut("wall", face_panel("y", 1, C, CS([round_head(-C + 16, -C + 28, Z0 + 0.5, Z1 - 18)]), -1.6, 3).rotate([0, 0, 90 * k]))
    for a, b in ((C - 26, C - 15),):
        t = Model()
        win(t, "x", -1, -C, a, b, Z1 + 12, Z2 - 4, head="round", bars=(2, 3))
        win(t, "y", 1, C, -b, -a, Z1 + 12, Z2 - 4, head="round", bars=(2, 3))
        for mat in t.cuts:
            for c_ in t.cuts[mat]:
                m.cut(mat, c_.rotate([0, 0, 90 * k]))
        merge(m, t, 90.0 * k)
# the clock tower
def stage(h, z0, z1):
    m.add("wall", bx(-h, -h, z0, h, h, z1))
stage(27, 100, 196)
for z, d in ((150, 1.4), (194, 2.8), (196.5, 4.2)):
    m.add("trim", bx(-27 - d, -27 - d, z, 27 + d, 27 + d, z + 2.6))
for ax, out, at in (("x", -1, -27), ("x", 1, 27), ("y", -1, -27), ("y", 1, 27)):
    grid(m, ax, out, at, (-13, 0, 13), 8.6, [(156, 188)], head="round", bars=(1, 4), d=2.2)
stage(24, 196, 236)                                                            # the clock stage
for ax, out, at in (("x", -1, -24), ("x", 1, 24), ("y", -1, -24), ("y", 1, 24)):
    m.add("trim", face_panel(ax, out, at, circle((0, 218), 14, 64), -0.5, 1.4))
    m.add("glass", face_panel(ax, out, at, circle((0, 218), 12, 64), 0.5, 1.8))
    m.add("trim", face_panel(ax, out, at, rect(-0.7, 217, 0.7, 227) + rect(0, 217.3, 7, 218.7), 1.0, 2.4))
for sx in (-1, 1):                                                             # corner turrets with their own caps
    for sy in (-1, 1):
        c = (sx * 25, sy * 25)
        m.add("wall", slab(circle(c, 6.4, 40), 190, 246))
        m.add("trim", slab(circle(c, 7.4, 40), 244, 247))
        m.add("roof", cone(c, 8.2, 247, 22, 40))
m.add("trim", bx(-26.5, -26.5, 235, 26.5, 26.5, 238.5))
m.add("roof", M.hull_points([(a * 26, b * 26, 238) for a in (-1, 1) for b in (-1, 1)] + [(a * 3, b * 3, 292) for a in (-1, 1) for b in (-1, 1)]))
for ax, out, at in (("x", -1, -22), ("x", 1, 22), ("y", -1, -22), ("y", 1, 22)):   # a gabled dormer on each slope
    t = Model()
    t.add("wall", face_panel(ax, out, at, CS([[(-7, 238), (7, 238), (7, 252), (0, 262), (-7, 252)]]), -9, 0.5))
    t.add("glass", face_panel(ax, out, at, CS([round_head(-3.4, 3.4, 240, 249)]), 0.2, 0.9))
    merge(m, t)
m.add("trim", M.cylinder(26, 1.5, 0.7, 16).translate([0, 0, 290]) + M.sphere(3.2, 24).translate([0, 0, 297]))
man(m, 96, -112)
man(m, -20, -114, 2.4, 20)
finish(m, sys.argv[2])
