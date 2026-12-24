"""Massing 120: a neighbourhood movie theatre on a corner (after the Tower Theatre, Olive and
Wishon Avenues, Fresno, California, 1939, by S. Charles Lee: a Streamline Moderne theatre with
shops either side and an off-centre fluted spire, 80 ft tall, over the entrance: NRHP 92001276).

New: a corner that curves, and three heights behind it. The lobby is a drum on the street
corner under a marquee that sweeps round it, with the ticket booth out in the open entry; one-storey
shops run back from it along both streets; the big plain auditorium with its bowstring roof
fills the angle behind; and a fluted sign tower stands off-centre where drum and shops meet.
Fronts face -y and -x.
"""
import sys
sys.path.insert(0, sys.argv[1])
from mk import (Model, bx, win, grid, even, band, cornice, flat_roof, bar, man, finish, face_panel, win_drum, blind)
from manifold3d import Manifold as M, CrossSection as CS, JoinType
from hoarch.core import rect, slab, circle, poly
import numpy as np

m = Model()
C, R = (62.0, 62.0), 50.0
X1, Y1, SH = 246.0, 238.0, 44.0                      # shops' height
front, side = rect(C[0], 14, X1, 74), rect(14, C[1], 74, Y1)
shops = front + side
AX0, AY0 = 72.0, 72.0                                # the auditorium in the angle
aud = rect(AX0, AY0, X1, Y1)
drum = circle(C, R, 128)
ZF, ZD, ZA = 2.0, 70.0, 100.0
walk = (rect(C[0], 2, X1, Y1) + rect(2, C[1], X1, Y1) + circle(C, 60.0, 128))
m.add("base", slab(walk, 0.0, ZF))
m.add("wall", slab(shops, ZF - 0.5, SH))
flat_roof(m, shops - drum, SH, ph=5.0)
for z in (SH - 1.0, SH + 1.6):                                                 # speed lines along the parapet
    m.add("trim", slab(shops.offset(0.9, JoinType.Miter) - shops.offset(-1.0, JoinType.Miter) - aud, z, z + 1.0))

# the auditorium: bowstring roof, a stepped parapet to the front, piers down the sides
m.add("wall", slab(aud, ZF - 0.5, ZA))
span, rise = X1 - AX0 + 4.0, 21.5
Rr = (span ** 2 / 4 + rise ** 2) / (2 * rise)
xm = (AX0 + X1) / 2
arc = circle((xm, ZA + rise - Rr), Rr, 240)
m.add("roof", face_panel("x", -1, AY0, (arc ^ rect(AX0 - 1.4, ZA - 1.2, X1 + 1.4, ZA + 60)), -(Y1 - AY0) + 1, -1.0))
par = CS([[(AX0, ZA - 2), (X1, ZA - 2), (X1, ZA + 6), (X1 - 26, ZA + 6), (X1 - 26, ZA + 14), (X1 - 50, ZA + 14), (X1 - 50, ZA + 25),
           (AX0 + 50, ZA + 25), (AX0 + 50, ZA + 14), (AX0 + 26, ZA + 14), (AX0 + 26, ZA + 6), (AX0, ZA + 6)]])
m.add("wall", face_panel("x", -1, AY0, par, -4.0, 0.0) + face_panel("x", 1, Y1, par, -4.0, 0.0))
for out, y in ((-1, AY0), (1, Y1)):
    cap = (par.offset(0.9, JoinType.Miter) - par.offset(-0.6, JoinType.Miter)) ^ rect(0, ZA + 4.5, 300, ZA + 60)
    m.add("trim", face_panel("x", out, y, cap, -4.8, 0.9))
for x in (AX0 + 62, xm, X1 - 62):                                              # three fins up the front parapet
    m.add("trim", bx(x - 2.2, AY0 - 2.4, SH + 6, x + 2.2, AY0 + 1, ZA + 30))
for y in np.linspace(AY0 + 4, Y1 - 4, 7):
    m.add("wall", bx(X1 - 1, y - 3, ZF, X1 + 1.8, y + 3, ZA - 5) + bx(AX0 - 1.8, y - 3, SH, AX0 + 1, y + 3, ZA - 5))
band(m, aud, ZA - 5.0, ZA - 2.6, 2.2)
for x in (110, 150, 190, 220):                                                 # roof ventilators
    zt = ZA + rise - Rr + (Rr ** 2 - (x - xm) ** 2) ** 0.5
    for y in (120, 190) if x in (110, 190) else ():
        m.add("chimney", M.cylinder(11.0, 3.4, 3.4, 24).translate([x, y, zt - 2]) + M.cylinder(4.0, 5.4, 2.0, 24).translate([x, y, zt + 7]))

# the lobby drum, open at the foot under the marquee
m.add("wall", slab(drum, ZF - 0.5, ZD))
flat_roof(m, drum, ZD, ph=5.0)
for z in (ZD - 10.0, ZD - 6.5, ZD - 3.0):
    m.add("trim", slab(circle(C, R + 1.0, 128), z, z + 1.4))
wedge = poly([C] + [(C[0] + 120 * np.cos(np.radians(a)), C[1] + 120 * np.sin(np.radians(a))) for a in np.linspace(-176, -94, 12)])
m.cut("wall", slab((drum.offset(2.0) - circle(C, R - 17, 96)) ^ wedge, ZF - 1.0, 34.0))
for az in (-166, -150, -120, -104):
    win_drum(m, C, R - 17, az, 7.4, ZF + 0.4, 29.0, bars=(1, 2), pane="leaf", d=0.8)
win_drum(m, C, R - 17, -135, 7.4, ZF + 0.4, 29.0, bars=(1, 2), pane="leaf", d=0.8)
for az in np.linspace(-170, -100, 8):                                          # a ribbon of tall lights over the marquee
    win_drum(m, C, R, az, 5.0, 49.0, 58.0, bars=(1, 2))
bc = (C[0] - 42 * np.cos(np.pi / 4), C[1] - 42 * np.sin(np.pi / 4))
m.add("upper", M.cylinder(12.0, 6.4, 6.4, 48).translate([bc[0], bc[1], ZF - 0.5]) + M.cylinder(4.0, 7.4, 7.4, 48).translate([bc[0], bc[1], 24.0]))
m.add("glass", M.cylinder(12.6, 5.8, 5.8, 48).translate([bc[0], bc[1], 13.0]))
for a in range(0, 360, 60):
    m.add("trim", M.cylinder(12.8, 0.6, 0.6, 8).translate([bc[0] + 5.8 * np.cos(np.radians(a)), bc[1] + 5.8 * np.sin(np.radians(a)), 12.2]))
sweep = poly([C] + [(C[0] + 160 * np.cos(np.radians(a)), C[1] + 160 * np.sin(np.radians(a))) for a in np.linspace(-187, -78, 16)])
mq = (circle(C, R + 12, 128) - circle(C, R - 20, 96)) ^ sweep
m.add("trim", slab(mq, 33.5, 35.5) + slab(mq, 44.0, 46.0))
m.add("shadow", slab(mq.offset(-1.2), 35.0, 44.5))
m.add("trim", slab(circle(C, R + 12.6, 128) ^ sweep, 39.2, 40.0) - slab(circle(C, R - 5, 96), 30, 50))

# the sign tower: a fluted shaft between two lower fins, off-centre at the end of the marquee
TX, TY, ZT = 114.0, 8.0, 212.0
m.add("wall", bx(TX - 12, TY, ZF - 0.5, TX + 12, TY + 26, 96.0))
for k, (w, z) in enumerate(((10.0, 128.0), (7.4, 160.0))):
    m.add("upper", bx(TX - w, TY + 1 + k, 94.0, TX + w, TY + 23 - k * 2, z))
    m.add("trim", bx(TX - w - 0.8, TY + 0.2 + k, z - 1, TX + w + 0.8, TY + 23.8 - k * 2, z + 1.6))
m.add("trim", bx(TX - 12.8, TY - 0.8, 94.6, TX + 12.8, TY + 26.8, 97.4))
m.add("wall", bx(TX - 4.6, TY - 3, ZF - 0.5, TX + 4.6, TY + 18, ZT))
for z in (110.0, 142.0, 174.0):
    pass
for x in (-3.6, -1.2, 1.2, 3.6):
    m.add("trim", bx(TX + x - 0.6, TY - 4.2, 48.0, TX + x + 0.6, TY + 1, ZT - 2))
for y in np.linspace(TY + 1, TY + 15, 5):
    m.add("trim", bx(TX - 5.6, y - 0.6, 160.0, TX + 5.6, y + 0.6, ZT - 2))
m.add("trim", bx(TX - 6.2, TY - 4.8, ZT - 2.4, TX + 6.2, TY + 19.4, ZT + 0.6) + bx(TX - 4.0, TY - 1.0, ZT, TX + 4.0, TY + 16.0, ZT + 4))
yc = TY + 7.5
m.add("trim", M.cylinder(8.0, 2.4, 1.4, 24).translate([TX, yc, ZT + 3.6]) + M.sphere(6.4, 48).translate([TX, yc, ZT + 16.0]) +
      M.cylinder(1.4, 9.2, 9.2, 64).translate([TX, yc, ZT + 15.3]) + M.cylinder(13.0, 1.0, 0.4, 12).translate([TX, yc, ZT + 21.5]))

# the shops on both streets
for axis, cs in (("x", even(128, X1 - 2, 4)), ("y", even(116, Y1 - 2, 4))):
    for c in cs:
        w = 11.6
        win(m, axis, -1, 14.0, c - w, c + 1.0, 9, 28, bars=(2, 1), sill=False)
        win(m, axis, -1, 14.0, c + 3.0, c + w - 0.6, ZF + 0.4, 28, bars=(1, 1), sill=False, pane="leaf")
        win(m, axis, -1, 14.0, c - w, c + w - 0.6, 30, 36, bars=(5, 1), sill=False)
        e = c + (cs[1] - cs[0]) / 2
        m.add("trim", face_panel(axis, -1, 14.0, rect(e - 1.4, ZF, e + 1.4, SH + 5), -0.5, 1.0))
    lo, hi = cs[0] - 14, cs[-1] + 14
    m.add("roof", bx(lo, 6.0, 37.6, hi, 14.5, 39.2) if axis == "x" else bx(6.0, lo, 37.6, 14.5, hi, 39.2))
# exits, stage door and an iron stair behind
for c in (100.0, 210.0):
    win(m, "x", 1, Y1, c - 8, c + 8, ZF, 30, bars=(2, 1), sill=False, pane="leaf")
    m.add("roof", bx(c - 11, Y1 - 1, 32, c + 11, Y1 + 8, 33.6))
win(m, "x", 1, Y1, 146, 156, 52, 78, bars=(1, 1), sill=False, pane="leaf")
m.add("chimney", bx(140, Y1 - 0.5, 50, 162, Y1 + 9, 51.4) + bx(140, Y1 + 8.2, 60, 162, Y1 + 9, 61) + bx(140, Y1 + 8.2, 50.5, 140.8, Y1 + 9, 61) +
      bx(161.2, Y1 + 8.2, 50.5, 162, Y1 + 9, 61))
for yy in (Y1 + 2.0, Y1 + 8.0):
    bar(m, "chimney", (161, yy, 50.6), (196, yy, ZF), 1.0)
for k in np.linspace(0.05, 0.95, 16):
    m.add("chimney", bx(161 + 35 * k - 0.9, Y1 + 2, 50.6 - 48.6 * k - 0.3, 161 + 35 * k + 0.9, Y1 + 8, 50.6 - 48.6 * k + 0.4))
grid(m, "x", 1, Y1, (30.0, 56.0), 10.0, [(14, 32)], bars=(2, 2))
for y in (100.0, 190.0):
    win(m, "y", 1, X1, y - 8, y + 8, ZF, 30, bars=(2, 1), sill=False, pane="leaf")
man(m, 18, 34, ZF, -60)
man(m, 172, 6, ZF, 0)
man(m, 34, 14, ZF, -20)
finish(m, sys.argv[2])
