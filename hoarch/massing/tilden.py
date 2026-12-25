"""Massing 135: a junction station in the fork of two lines (after Point of Rocks, Maryland,
Baltimore & Ohio, 1873-76, by E. Francis Baldwin: roughly triangular, a four-storey tower at the
point and a storey-and-a-half wing at the base, High Victorian Gothic. HAER MD-14).

New: the plan is a wedge. The tower stands at the point where the lines part, a waiting room
widens behind it between the two platforms, and a cross-gabled wing with dormers closes the wide
end. Platform canopies follow the tracks at an angle down both sides. The point faces -y.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import *                                                              # noqa: F403
from hoarch.core import rect, slab, circle

m = Model()
TA = 21.0                                                                       # each side leans out this many degrees
tn = np.tan(np.radians(TA))


def half(y, x0=19.0, y0=52.0):
    return x0 + (y - y0) * tn


YB = 172.0                                                                      # where the wedge meets the wing
plat = poly([(-30, 6), (30, 6), (half(228) + 26, 228), (-half(228) - 26, 228)])
m.add("base", slab(plat ^ rect(-124, 0, 124, 236), 0, 3.0))
# the wedge
wedge = [(-half(48), 48), (half(48), 48), (half(YB), YB), (-half(YB), YB)]
hp = hip_poly([(p[0] + (3 if p[0] > 0 else -3), p[1]) for p in wedge], 62, 0.95)
hp = [[g for i, g in enumerate(hp[0]) if i in (1, 3)]]
m.add("wall", roof(wedge, 0, sunk(hp, 1.3)))
m.add("roof", skin_roof([(p[0] + (4.5 if p[0] > 0 else -4.5), p[1]) for p in wedge], hp, th=2.6, zlo=20))
m.add("base", slab(poly(wedge).offset(1.3, JoinType.Miter), 0, 9))
for s in (-1, 1):                                                               # its two long sides, drawn flat and turned
    t = Model()
    L = (YB - 48) / np.cos(np.radians(TA))
    for i, u in enumerate(even(6, L - 4, 6)):
        door = i in (1, 4)
        win(t, "x", -1, 0, u - 5.5, u + 5.5, 3.4 if door else 15, 48, head="pointed", pane="leaf" if door else "glass", bars=(2, 2 if door else 3), sill=not door)
    t.add("trim", bx(0, -0.9, 28, L, 0.3, 30) + bx(0, -0.9, 55, L, 0.3, 58))
    rot = 90 - TA if s > 0 else 90 + TA
    if s > 0:
        base = (half(48), 48, 0)
        cuts = [c.rotate([0, 0, rot]).translate(list(base)) for c in t.cuts.get("wall", [])]
        merge(m, t, rot, base)
    else:
        mir = lambda x: x.mirror([1, 0, 0])                                     # noqa: E731
        base = (half(48), 48, 0)
        cuts = [mir(c.rotate([0, 0, 90 - TA]).translate(list(base))) for c in t.cuts.get("wall", [])]
        for mat in t.parts:
            m.add(mat, mir(t.solid(mat).rotate([0, 0, 90 - TA]).translate(list(base))))
    for c in cuts:
        m.cut("wall", c)
    # the canopy along that platform: posts, brackets, a deep plain roof
    c = Model()
    c.add("roof", skin_roof([(-4, -21), (L + 2, -21), (L + 2, 1), (-4, 1)], shed(((0, -21), (0, 1)), 46, 0.26), th=2.0))
    c.add("trim", bx(-4, -21.4, 43.2, L + 2, -20.2, 47))
    for u in np.linspace(4, L - 5, 5):
        c.add("trim", M.cylinder(43, 1.7, 1.4, 16).translate([u, -16, 2.6]) + bx(u - 1.2, -17.2, 42, u + 1.2, -14.8, 46.5))
        for e in (-7.5, 7.5):
            bar(c, "trim", (u, -16, 34), (u + e, -16, 43.6), 1.4)
        bar(c, "trim", (u, -16, 33), (u, -7, 47), 1.4)
    for mat in c.parts:
        S = c.solid(mat).rotate([0, 0, 90 - TA]).translate([half(48), 48, 0])
        m.add(mat, S if s > 0 else S.mirror([1, 0, 0]))
# the tower at the point
h = 20.0
TY0, TY1 = 16.0, 56.0
T = rect(-h, TY0, h, TY1)
ZT = 142.0
m.add("wall", slab(T, 0, ZT))
m.add("base", slab(T.offset(1.4, JoinType.Miter), 0, 9))
for z in (52, 84, 112):
    band(m, T, z - 1.2, z + 1.4, 1.1)
for x in (-h, h):
    for y in (TY0, TY1):
        m.add("wall", bx(x - 3.6, y - 3.6, 0, x + 3.6, y + 3.6, 86) + bx(x - 2.8, y - 2.8, 80, x + 2.8, y + 2.8, ZT))
win(m, "x", -1, TY0, -7, 7, 3.4, 44, head="pointed", pane="leaf", bars=(2, 1), sill=False)
for ax, out, at, c in (("x", -1, TY0, 0), ("y", -1, -h, 36), ("y", 1, h, 36), ("x", 1, TY1, 0)):
    if at != TY1:
        grid(m, ax, out, at, (c - 6.5, c + 6.5), 8.5, [(58, 78)], head="pointed", bars=(2, 2))
    grid(m, ax, out, at, (c - 6.5, c + 6.5), 8.5, [(88, 107)], head="pointed", bars=(2, 2))
    m.cut("wall", face_panel(ax, out, at, CS([pointed(c - 14, c - 5.2, 116, 126)]) + CS([pointed(c - 4.4, c + 4.4, 116, 126)]) + CS([pointed(c + 5.2, c + 14, 116, 126)]), -3.0, 3))
    m.add("shadow", face_panel(ax, out, at, rect(c - 14.4, 115.6, c + 14.4, 138), -4.0, -2.8))
cornice(m, T, ZT + 1, ((3.4, 2.6), (4.8, 1.8), (6.4, 1.8)))
m.add("roof", M.hull_points([(a * 27, 36 + b * 27, ZT + 0.8) for a in (-1, 1) for b in (-1, 1)] + [(a * 24, 36 + b * 24, ZT + 5) for a in (-1, 1) for b in (-1, 1)] + [(a * 2, 36 + b * 2, ZT + 70) for a in (-1, 1) for b in (-1, 1)]))
for ax, out, at, c in (("x", -1, TY0 - 1, 0), ("y", -1, -h - 1, 36), ("y", 1, h + 1, 36), ("x", 1, TY1 + 1, 0)):
    g = CS([[(c - 9, ZT + 1), (c + 9, ZT + 1), (c + 9, ZT + 16), (c, ZT + 33), (c - 9, ZT + 16)]])
    m.add("wall", face_panel(ax, out, at, g, -16, 0))
    m.add("trim", face_panel(ax, out, at, (g.offset(2.0, JoinType.Miter) - g) ^ rect(c - 30, ZT + 13, c + 30, ZT + 60), -16, 1.6))
    m.add("trim", face_panel(ax, out, at, circle((c, ZT + 15), 7.0, 48), -0.4, 0.9))
    m.add("glass", face_panel(ax, out, at, circle((c, ZT + 15), 5.6, 48), 0.5, 1.4))
m.add("trim", M.cylinder(24, 1.6, 0.6, 16).translate([0, 36, ZT + 69]) + M.sphere(2.4, 20).translate([0, 36, ZT + 74]) +
      M.hull_points([(d, y, z) for d in (-0.6, 0.6) for y, z in ((26, ZT + 85), (31, ZT + 82), (31, ZT + 88))]) + bx(-0.6, 30, ZT + 84.2, 0.6, 45, ZT + 85.8) + bx(-0.6, 42, ZT + 82, 0.6, 46, ZT + 88))
# the wing across the wide end: two cross gables to the platforms, dormers, big stacks
WX, WY0, WY1 = 96.0, 168.0, 214.0
W = rect(-WX, WY0, WX, WY1)
block(m, -WX, WY0, WX, WY1, 0, gable_x(WY0, WY1, 64, 1.25), over=5.0, rake=4.0)
m.add("base", slab(W.offset(1.3, JoinType.Miter), 0, 9))
band(m, W, 28, 30, 0.9)
for s in (-1, 1):
    x = s * WX
    grid(m, "y", s, x, (WY0 + 12, WY1 - 12), 10, [(15, 46)], head="pointed", bars=(2, 3))
    grid(m, "y", s, x, (191 - 6, 191 + 6), 9, [(62, 84)], head="pointed", bars=(2, 2))
    cx = s * 72
    block(m, cx - 17, WY1 - 12, cx + 17, WY1 + 6, 0, gable_y(cx - 17, cx + 17, 64, 1.3), over=3.0, rake=3.6)
    grid(m, "x", 1, WY1 + 6, (cx - 7, cx + 7), 10, [(15, 46)], head="pointed", bars=(2, 3))
    win(m, "x", 1, WY1 + 6, cx - 5, cx + 5, 60, 80, head="pointed", bars=(2, 2))
    block(m, cx - 14, WY0 - 4, cx + 14, WY0 + 22, 0, gable_y(cx - 14, cx + 14, 64, 1.3), over=3.0, rake=3.6)
    win(m, "x", -1, WY0 - 4, cx - 5, cx + 5, 60, 78, head="pointed", bars=(2, 2))
    grid(m, "x", -1, WY0 - 4, (cx,), 10, [(15, 46)], head="pointed", bars=(2, 3))
    stack(m, s * 44, 191, 10, 10, 84, 126)
for x in (-28, 0, 28):
    zb = 64 + 1.25 * 8
    block(m, x - 8, WY1 - 9, x + 8, WY1 + 0.0, 60, gable_y(x - 8, x + 8, zb + 12, 1.3), over=2.0, rake=3.0, th=2.0) if False else None
    m.add("wall", roof(rect_fp(x - 8, 195, x + 8, WY1 + 0.6), 62, sunk(gable_y(x - 8, x + 8, zb + 10, 1.3), 1.0)))
    m.add("roof", skin_roof([(x - 10.5, 192), (x + 10.5, 192), (x + 10.5, WY1 + 3.4), (x - 10.5, WY1 + 3.4)], gable_y(x - 8, x + 8, zb + 10, 1.3), th=2.0, zlo=62))
    win(m, "x", 1, WY1 + 0.6, x - 4.4, x + 4.4, zb - 3, zb + 14, head="pointed", bars=(2, 2))
for i, x in enumerate(even(-52, 52, 7)):
    d = i in (1, 5)
    win(m, "x", 1, WY1, x - 5, x + 5, 3.4 if d else 15, 46, head="pointed", pane="leaf" if d else "glass", bars=(2, 2 if d else 3), sill=not d)
# the two lines, for scale
for s in (-1, 1):
    t = Model()
    track(t, "x", -34.0, -56, 214, z=0.0)
    for mat in t.parts:
        S = t.solid(mat).rotate([0, 0, 90 - TA]).translate([half(48), 48, 0])
        m.add(mat, S if s > 0 else S.mirror([1, 0, 0]))
man(m, 48, 74, 3)
man(m, -9, 4, 0, 30)
finish(m, sys.argv[2])
