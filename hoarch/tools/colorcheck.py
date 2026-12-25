"""Does each two-colour piece of a building change colour where the pictures show it? The kit gives the change as a
height in the print pose and the render its own coloured solids in the model's pose; a piece laid the wrong way up
gets its colours swapped (the Raquette's top balcony, which printed plank-coloured post heads under a bark deck).
Builds every building it checks (half a minute each), so split a full run.

usage: python3 tools/colorcheck.py [building ...] [--part 1/3]     (none named: all of them)
"""
import contextlib
import importlib
import io
import sys

import _common  # noqa: F401  (puts the project on the path)
from hoarch.guide import BUILDINGS


def check(key, least=0.5):
    """(two-colour pieces, [(piece, share of its volume in the picture's colour)] of those under ``least``)."""
    with contextlib.redirect_stdout(io.StringIO()):
        kit = importlib.import_module("hoarch.buildings." + key).build()
    n, bad = 0, []
    for p in kit.parts:
        if not p.change or not p.render:
            continue
        n += 1
        height, above = p.change
        z = p.solid.transform(p.P).bounding_box()[2] + height
        same = total = 0.0
        for color, m in p.render:
            if m is None or m.is_empty() or color not in (p.color, above):      # (Glass, Door: the picture's own)
                continue
            hi, lo = m.transform(p.P).split_by_plane((0, 0, 1.0), z)
            total += hi.volume() + lo.volume()
            same += lo.volume() * (color == p.color) + hi.volume() * (color == above)
        if same < least * total:
            bad.append((p.name, round(same / total, 2)))
    return n, bad


if __name__ == "__main__":
    args, part = sys.argv[1:], (1, 1)
    if "--part" in args:
        at = args.index("--part")
        part = tuple(int(q) for q in args[at + 1].split("/"))
        del args[at:at + 2]
    wrong = 0
    for key in (args or [k for k, _ in BUILDINGS])[part[0] - 1::part[1]]:
        n, bad = check(key)
        wrong += len(bad)
        print(f"{key:14s} {n} two-colour pieces" + "".join(f"; {a} matches its picture only {f:.0%}" for a, f in bad), flush=True)
    print(f"pieces with swapped colours: {wrong}")
    sys.exit(1 if wrong else 0)
