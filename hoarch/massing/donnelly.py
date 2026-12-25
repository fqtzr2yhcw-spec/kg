"""Massing 122: a pair of dumbbell tenements with shops (after the dumbbell plan that won the
1878-79 Plumber and Sanitary Engineer competition for James E. Ware, and the "Old Law"
tenements New York built to it from 1879 to 1901 on 25 by 100 ft lots).

New: the plan. Each house is a dumbbell: full width at the street and at the yard, pinched in
the middle by light shafts, so two side by side leave a long shaft open between them, and the
row shows notched side walls instead of flat ones. Five storeys over shops, iron fire escapes
front and back, stoops up between the shopfronts, and a whole second place on the roofs: stair
bulkheads, a tank, a pigeon loft, washing lines. Front faces -y.
Depth compressed from 90 ft to 54.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, win, grid, even, band, cornice, flat_roof, bar, man, finish, face_panel, fire_escape, roof_tank, stack,
                steps_y, skin_roof)
from manifold3d import Manifold as M, CrossSection as CS, JoinType
from hoarch.core import rect, slab
import numpy as np

m = Model()
X0, XM, X1 = 12.0, 102.0, 192.0
YF, YA, YB, YR = 26.0, 84.0, 150.0, 214.0            # street front, the waist from and to, yard front
ZF = 7.0
Z = [ZF, 54.0, 93.0, 132.0, 171.0, 210.0]            # floors and roof
IN = 11.0                                            # how deep the shafts bite
houses = [rect(a, YF, b, YR) - rect(a - 1, YA, a + IN, YB) - rect(b - IN, YA, b + 1, YB) for a, b in ((X0, XM), (XM, X1))]
P = houses[0] + houses[1]
m.add("base", slab(rect(X0 - 8, 8, X1 + 8, 252), 0.0, 2.0))
m.add("wall", slab(P, 1.0, Z[5]))
band(m, P, 1.0, ZF, 0.8, mat="base")
band(m, P, Z[1] - 1.6, Z[1] + 0.8, 0.8)
flat_roof(m, P, Z[5], ph=7.0)
fronts = rect(X0 - 9, 0, X1 + 9, YF + 20)
for z in Z[2:5]:
    m.add("trim", slab(P.offset(0.7, JoinType.Miter) ^ fronts, z - 1.0, z + 0.6))
# the two houses' cornices: one with a pediment, one with a raised round-topped panel
for i, (a, b) in enumerate(((X0, XM), (XM, X1))):
    F = rect(a + 0.6, YF, b - 0.6, YF + 8)
    zc = Z[5] + (5.0 if i == 0 else 9.0)
    m.add("wall", bx(a, YF, Z[5], b, YF + 4, zc))
    cornice(m, F, zc + 2.0, ((1.4, 6.0), (3.4, 2.0), (6.0, 1.6), (7.4, 1.6)))
    c = (a + b) / 2
    if i == 0:
        g = CS([[(c - 22, zc + 1.5), (c + 22, zc + 1.5), (c, zc + 14)]])
    else:
        g = (CS.circle(15.0, 64).translate((c, zc + 2)) ^ rect(c - 20, zc + 1.5, c + 20, zc + 40)) + rect(c - 21, zc + 1.5, c + 21, zc + 7)
    m.add("wall", face_panel("x", -1, YF, g, -3.0, 1.0))
    m.add("trim", face_panel("x", -1, YF, g.offset(1.4, JoinType.Miter) - g.offset(-0.4), -3.0, 2.6) ^ bx(0, 0, zc + 1.0, 300, 300, 400))
    for x in (a + 2.4, b - 2.4):
        m.add("trim", bx(x - 2.0, YF - 7.0, zc - 8.0, x + 2.0, YF + 1, zc + 4.0))

    # the shops, two to a house, with the stoop and street door between them
    door = c
    m.add("wall", bx(door - 7.6, YF - 1.2, 1.0, door + 7.6, YF + 1, Z[1] - 8))
    win(m, "x", -1, YF - 1.2, door - 5.2, door + 5.2, ZF, ZF + 32, head="round" if i else "seg", bars=(2, 1), sill=False, pane="leaf", d=2.4)
    steps_y(m, door - 7.6, door + 7.6, YF - 1.0, ZF, 4, run=3.0)
    for s in (-1, 1):
        lo, hi = sorted((door + s * 9.2, door + s * 43.0))
        dr = (lo, lo + 10.0) if s > 0 else (hi - 10.0, hi)
        wn = (lo + 11.6, hi) if s > 0 else (lo, hi - 11.6)
        win(m, "x", -1, YF, dr[0], dr[1], 2.0, 34, bars=(1, 1), sill=False, pane="leaf", d=3.0)
        win(m, "x", -1, YF, wn[0], wn[1], 10, 34, bars=(2, 1), sill=False)
        win(m, "x", -1, YF, lo, hi, 36.5, 43.5, bars=(6, 1), sill=False)
    band(m, rect(a + 0.8, YF, b - 0.8, YF + 5), Z[1] - 9.0, Z[1] - 3.0, 1.6)
    # an awning over one shop of each pair
    ax0, ax1 = (door - 43, door - 9.6) if i == 0 else (door + 9.6, door + 43)
    m.add("roof", skin_roof([(ax0, YF - 13), (ax1, YF - 13), (ax1, YF + 1), (ax0, YF + 1)], [[((0.0, YF - 13), (0, 1), 34.0, 0.62)]], th=1.4))

    # windows: four to a floor front and back, narrow pairs down the shafts
    cs = [c - 32.5, c - 12.0, c + 12.0, c + 32.5]
    rows = [(z + 10, z + 32) for z in Z[1:5]]
    grid(m, "x", -1, YF, cs, 10.0, rows, head="round" if i else "seg", bars=(2, 2))
    grid(m, "x", 1, YR, cs, 10.0, [(ZF + 12, ZF + 34)] + rows, head="seg", bars=(2, 2))
    for s, x in ((-1, a + IN), (1, b - IN)):
        grid(m, "y", s, x, even(YA + 4, YB - 4, 4), 8.0, [(z + 10, z + 31) for z in Z[1:5]], bars=(2, 2))
    fire_escape(m, "x", -1, YF, c - 20.5, c + 20.5, [z + 5 for z in Z[1:5]], depth=10.0, drop=26.0)
    fire_escape(m, "x", 1, YR, c - 20.5, c + 20.5, [z + 5 for z in Z[1:5]], depth=9.0, drop=20.0)
    # roof: stair bulkhead, party-wall stacks, skylight
    m.add("upper", M.hull_points([(x, y, z) for x in (c - 9, c + 9) for y, z in ((104, Z[5]), (130, Z[5]), (104, Z[5] + 26), (130, Z[5] + 15))]))
    m.add("roof", M.hull_points([(x, y, z) for x in (c - 10.4, c + 10.4) for y, z in ((102.5, Z[5] + 26.4), (131.5, Z[5] + 14.2), (102.5, Z[5] + 28), (131.5, Z[5] + 15.8))]))
    win(m, "x", -1, 104.0, c - 4.5, c + 4.5, Z[5] + 0.6, Z[5] + 22, bars=(1, 1), sill=False, pane="leaf", mat="upper", d=1.0)
    m.add("trim", bx(c + 14, 160, Z[5], c + 30, 184, Z[5] + 5))
    m.add("glass", M.hull_points([(x, y, Z[5] + 4.8) for x in (c + 15, c + 29) for y in (161, 183)] + [(c + 22, y, Z[5] + 12) for y in (165, 179)]))
for x in (X0 + 4, XM, X1 - 4):
    for y in (66.0, 172.0):
        stack(m, x, y, 7, 14, Z[5] - 1, Z[5] + 24)
# end walls: a blind brick flank with a few windows
for s, x in ((-1, X0), (1, X1)):
    grid(m, "y", s, x, (YF + 36, YB + 30), 9.0, [(z + 10, z + 31) for z in Z[1:5]], bars=(2, 2))
roof_tank(m, 34.0, 196.0, Z[5], r=10.5, h=21.0, leg=16.0)
# the pigeon loft and the washing lines
m.add("deck", M.hull_points([(x, y, z) for x in (150, 180) for y, z in ((186, Z[5]), (206, Z[5]), (186, Z[5] + 13.6), (206, Z[5] + 17.6))]))
m.add("shadow", bx(152, 185.4, Z[5] + 3, 178, 186.4, Z[5] + 11))
for x in np.linspace(152, 178, 9):
    m.add("deck", bx(x - 0.4, 185.0, Z[5] + 2, x + 0.4, 186.2, Z[5] + 12))
m.add("roof", M.hull_points([(x, y, z) for x in (148, 182) for y, z in ((183, Z[5] + 12.6), (208, Z[5] + 17.6), (183, Z[5] + 14), (208, Z[5] + 19))]))
for y in (40.0, 58.0):
    for x in (118.0, 176.0):
        m.add("deck", bx(x - 0.9, y - 0.9, Z[5], x + 0.9, y + 0.9, Z[5] + 20))
    m.add("deck", bx(118, y - 0.4, Z[5] + 18.4, 176, y + 0.4, Z[5] + 19.2))
for x, w, h in ((124, 10, 9), (136, 7, 12), (145, 12, 8), (160, 8, 11)):
    m.add("trim", bx(x, 39.6, Z[5] + 18.8 - h, x + w, 40.4, Z[5] + 19))
# the yard: board fence, privy sheds
for a, b, c_, d in ((X0 - 6, 216, X0 - 4.4, 250), (X1 + 4.4, 216, X1 + 6, 250), (XM - 0.8, 226, XM + 0.8, 250), (X0 - 6, 248.4, X1 + 6, 250)):
    m.add("deck", bx(a, b, 1.5, c_, d, 20))
for x in (XM - 34, XM + 12):
    m.add("deck", bx(x, 234, 1.5, x + 22, 249, 25))
    m.add("roof", M.hull_points([(xx, yy, zz) for xx in (x - 1.4, x + 23.4) for yy, zz in ((232, 27.5), (251, 23.6), (232, 29), (251, 25.1))]))
    for k in (3.5, 12.5):
        win(m, "x", -1, 234.0, x + k, x + k + 6.5, 2.4, 22, bars=(1, 1), sill=False, pane="leaf", mat="deck", d=0.8)
man(m, 84, 14, 2.0, 0)
man(m, 122, 15, 2.0, 20)
finish(m, sys.argv[2])
