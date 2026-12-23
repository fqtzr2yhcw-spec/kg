"""Floating regions (Bambu Studio's "has floating regions") in scenery packs and flatcar loads: every
piece, in its print orientation, layer by layer at its print layer (0.2 mm, 0.1 for the 0.2 nozzle loads). A patch of a layer with nothing under it
prints on air; the propane tanks' cradle webs between their openings were the case this was written
against. Fix every one before releasing.

A building's pieces are read from its export (out/<key>/kit/parts, not the windows, which have supports). There a
patch counts when it is wider than a nozzle line and either stays loose for more than three layers or covers 4 mm2
more than 0.1 mm from anything held: small texture that touches the wall a layer or two later prints fine.

usage: python3 tools/floatcheck.py [pack ...]                              (no packs: all of them)
       python3 tools/floatcheck.py --buildings [building ...] [--part 1/4]   (none named: all of them)
"""
import glob
import os
import sys

import manifold3d as m3
import numpy as np

from _common import OUT
from hoarch.lint import floating
from hoarch.packs import PACKS
from hoarch.loadnames import LAYER


def main(keys):
    bad = 0
    for k in keys:
        for pc in PACKS[k]["pieces"]:
            f = floating(pc["fn"](), LAYER.get(k, 0.2))
            if f:
                bad += 1
                print(f"{k:14s} {pc['name']:26s} {len(f)} floating: " +
                      "; ".join(f"z={z} {a} mm2 at {bb}" for z, a, bb in f[:4]), flush=True)
    print(f"pieces with floating regions: {bad}")
    return bad


def loose(m, layer=0.2, least=1.0, wide=0.4, late=3, big=4.0, near_mm=0.1):
    """[(z, mm2, layers until it joins a supported patch, bounds)] of the patches that start in the air in a
    building's piece ``m``, by the rule above."""
    cut = [m.slice(float(z)) for z in np.arange(layer / 2, m.bounding_box()[5], layer)]
    held, out = None, []                                    # held: the layer below, whatever carries it
    for j, cs in enumerate(cut):
        patches = [] if cs.is_empty() else cs.decompose()
        if held is not None:
            up = [c for c in patches if (c ^ held).area() > 1e-4]
            air = [c for c in patches if (c ^ held).area() <= 1e-4 and c.area() >= least]
            sup = m3.CrossSection.batch_boolean(up, m3.OpType.Add) if up else m3.CrossSection()
            for c in air:
                if c.offset(-(wide / 2 + 0.01), m3.JoinType.Miter).is_empty():
                    continue
                cur, n = c, 0
                for nxt in cut[j + 1:j + 40]:
                    n += 1
                    cur = [q for q in nxt.decompose() if (q ^ cur).area() > 1e-4]
                    cur = m3.CrossSection.batch_boolean(cur, m3.OpType.Add) if cur else m3.CrossSection()
                    if cur.is_empty() or (cur ^ sup).area() > 1e-3:
                        break
                near = (c.offset(near_mm, m3.JoinType.Miter) ^ sup).area() > 1e-4
                if n > late or (c.area() >= big and not near):
                    out.append((round((j + 0.5) * layer, 2), round(c.area(), 1), n, [round(float(q), 1) for q in c.bounds()]))
        held = cs
    return out


def buildings(keys):
    bad = 0
    for k in keys:
        for f in sorted(glob.glob(os.path.join(OUT, k, "kit", "parts", "*.stl"))):
            name = os.path.basename(f)[:-4]
            if name.startswith("Windows_"):
                continue
            u, i = np.unique(_stl(open(f, "rb").read()).reshape(-1, 3), axis=0, return_inverse=True)
            m = m3.Manifold(m3.Mesh(np.array(u, np.float32, order="C"), np.array(i.reshape(-1, 3), np.uint32, order="C")))
            if m.is_empty():
                print(f"{k:14s} {name:34s} the export does not read as a solid", flush=True)
                bad += 1
                continue
            r = loose(m)
            if r:
                bad += 1
                print(f"{k:14s} {name:34s} {len(r)} floating: " +
                      "; ".join(f"z={z} {a} mm2 for {n} layers at {bb}" for z, a, n, bb in r[:3]), flush=True)
    print(f"{len(keys)} buildings, pieces with floating regions: {bad}")
    return bad


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--buildings" in args:
        from hoarch.guide import BUILDINGS
        from mastercheck import _stl
        args.remove("--buildings")
        part = (1, 1)
        if "--part" in args:
            at = args.index("--part")
            part = tuple(int(q) for q in args[at + 1].split("/"))
            del args[at:at + 2]
        sys.exit(1 if buildings((args or [k for k, _ in BUILDINGS])[part[0] - 1::part[1]]) else 0)
    sys.exit(1 if main(args or list(PACKS)) else 0)
