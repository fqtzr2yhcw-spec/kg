"""Plates that need the P2S or the H2C: the P1S keeps the front-left 18 x 28 mm of its 256 mm bed clear for the filament cutter
(Bambu's wiki, "Print volume limitations"; the P2S and H2C profiles in bambu/ have no such corner). Bambu Studio refuses a plate
with the outline of any piece in that corner, so a one-piece base of about 244 x 244 mm fits those two printers only."""
import io
import itertools
import os
import re
import zipfile

import numpy as np
from scipy.spatial import ConvexHull

BED, CORNER = 256.0, (18.0, 28.0)
NOTE = "P2S or H2C only: too wide for the P1S, which keeps a corner of the bed clear for its cutter"


def _outlines(path):
    """The outline (convex hull, seen from above) of every piece on a plate."""
    z, out = zipfile.ZipFile(io.BytesIO(open(path, "rb").read())), []
    for n in z.namelist():
        if not n.endswith(".model"):
            continue
        t = z.read(n).decode()
        objs = {}
        for m in re.finditer(r"<object\b([^>]*)>(.*?)</object>", t, re.S):
            v = re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', m[2])
            if v:
                objs[re.search(r'\bid="(\d+)"', m[1])[1]] = np.array(v, float)
        for m in re.finditer(r"<item\b([^>]*)>", t):
            v = objs[re.search(r'objectid="(\d+)"', m[1])[1]]
            tr = re.search(r'transform="([^"]+)"', m[1])
            if tr:
                a = np.array(tr[1].split(), float).reshape(4, 3)
                v = v @ a[:3] + a[3]
            p = np.unique(v[:, :2].round(3), axis=0)
            out.append(p[ConvexHull(p).vertices])
    return out


def _in_corner(h):
    b = np.array([[-50, -50], [CORNER[0], -50], CORNER, [-50, CORNER[1]]])
    for poly in (h, b):
        e = np.roll(poly, -1, 0) - poly
        for n in np.c_[e[:, 1], -e[:, 0]]:
            if (h @ n).max() <= (b @ n).min() + 1e-6 or (b @ n).max() <= (h @ n).min() + 1e-6:
                return False
    return True


def fits_p1s(path):
    """Can the plate, as laid out, sit clear of the corner in some quarter turn and place on the bed?"""
    hulls = _outlines(path)
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        g = [h @ np.array([[c, s], [-s, c]]) for h in hulls]
        p = np.vstack(g)
        lo, w = p.min(0), np.ptp(p, axis=0)
        if (w > BED).any():
            continue
        for x, y in itertools.product(np.linspace(0, BED - w[0], 5), np.linspace(0, BED - w[1], 5)):
            if not any(_in_corner(h - lo + [x, y]) for h in g):
                return True
    return False


def too_wide(kit, man):
    """The plate files of an exported building that do not fit the P1S."""
    return [pl["file"] for pl in man["plates"] if not fits_p1s(os.path.join(kit, pl["file"]))]


if __name__ == "__main__":
    import json
    import sys
    for key in sys.argv[1:]:
        kit = os.path.join("out", key, "kit")
        print(key, too_wide(kit, json.load(open(os.path.join(kit, "manifest.json")))))
