"""Find printed pieces that start on thin, separate legs: ones that stand alone for a good while before the piece ties them
together (the Lockridge door shell stood on four, two of them 6 mm wide, for 22 mm). Such a piece is better turned over, so that
it starts on the part that ties the legs. ``strength_audit.py`` looks at a piece as a whole and does not see this.

    python tools/legcheck.py calloway ellery        # reads out/<key>/kit/parts/*.stl, in print pose
A leg is flagged when it stands alone for more than RATIO times its width, and for more than TALL mm."""
import glob
import math
import os
import sys

import numpy as np
import trimesh
from manifold3d import Manifold as M, Mesh

HERE = os.path.dirname(os.path.abspath(__file__))
RATIO, TALL, SKIP = 3.0, 8.0, 0.6                          # SKIP: over a peel-off foot


def width(cs):
    """The least width of a footprint, seen from any side."""
    p = np.vstack(cs.hull().to_polygons())
    a = np.radians(np.arange(0, 180, 6))
    q = p @ np.array([np.cos(a), np.sin(a)])
    return float((q.max(0) - q.min(0)).min())


def legs(path):
    m = trimesh.load(path)
    m.merge_vertices()
    x = M(Mesh(np.array(m.vertices, np.float32), np.array(m.faces, np.uint32)))
    if x.is_empty():
        return None
    b = x.bounding_box()
    z0, high = b[2], b[5] - b[2]
    if high < TALL:
        return []
    x = x.trim_by_plane((0, 0, 1.0), z0 + SKIP)
    out, h = {}, TALL
    while h < high:
        cs = [c for c in x.trim_by_plane((0, 0, -1.0), -(z0 + h)).decompose() if c.volume() > 2 and c.bounding_box()[2] < z0 + SKIP + 0.1]
        cs = [c for c in cs if c.bounding_box()[5] > z0 + h - 0.1]
        if len(cs) < 2:
            break
        for c in cs:
            f = c.slice(z0 + SKIP + 0.4)
            if f.area() < 0.3:
                continue
            w = width(f)
            if h / w > RATIO:
                k = tuple(round(v / 2) for v in f.bounds())
                out[k] = (h, w, f.area())
        h += 2.0
    return sorted(out.values(), key=lambda t: -t[0] / t[1])


def main(keys):
    n = bad = 0
    for key in keys:
        for p in sorted(glob.glob(os.path.join(HERE, "..", "out", key, "kit", "parts", "**", "*.stl"), recursive=True)):
            n += 1
            r = legs(p)
            if r is None:
                print(f"{key:12s} {os.path.basename(p)}: could not be read as one solid")
            elif r:
                bad += 1
                h, w, a = r[0]
                print(f"{key:12s} {os.path.basename(p)[:-4]:34s} {len(r)} thin leg(s); the worst stands alone {h:.0f} mm on {w:.1f} mm ({a:.0f} mm2)")
    print(f"pieces checked: {n}, on thin legs: {bad}")


if __name__ == "__main__":
    main(sys.argv[1:])
