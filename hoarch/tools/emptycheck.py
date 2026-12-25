"""Parts that silently come out empty in scenery packs and flatcar loads.

A section drawn clockwise (``CS([points])``) has no area, so whatever is made from it is missing from the
piece and no other check notices: the piece is still one solid, strong and with nothing floating. Five rocketry
loads shipped without their ring frames that way (December 2026), and the radar's reflector was caught by eye.
This runs every piece and lists each line that made an empty section or passed an empty solid to ``union``. Use
``core.poly`` for profiles: it takes them either way round.

An empty solid can be harmless (a groove that falls off the edge of a deck): look at each line it lists.

usage: python3 tools/emptycheck.py [pack ...]     (no packs: all of them)
       python3 tools/emptycheck.py --buildings <building> ...
"""
import collections
import sys
import traceback

import _common  # noqa: F401  (puts the project on the path)
import numpy as np
from manifold3d import CrossSection as CS

from hoarch import core
from hoarch.packs import PACKS

hits = collections.defaultdict(set)
current = [None]


def _note(tag):
    st = [t for t in traceback.extract_stack() if "/hoarch/hoarch/" in t.filename and not t.filename.endswith("/core.py")]
    if st:
        f = st[-1]
        hits[(f.filename.rsplit("/", 1)[-1], f.lineno, tag, (f.line or "")[:110])].add(current[0])


def _area(p):
    x, y = np.asarray(p, float).T[:2]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


class _Sections:
    """manifold3d's CrossSection, noting the ones drawn clockwise."""

    def __call__(self, *a, **k):
        r = CS(*a, **k)
        if a and isinstance(a[0], (list, tuple)) and len(a[0]) == 1 and r.is_empty() and abs(_area(a[0][0])) > 1e-6:
            _note("clockwise section")
        return r

    def __getattr__(self, name):
        return getattr(CS, name)

    def __instancecheck__(self, x):
        return isinstance(x, CS)


def _union(parts, _plain=core.union):
    parts = list(parts)
    if any(p.is_empty() for p in parts):
        _note("empty solid")
    return _plain(parts)


def main(keys, buildings=False):
    if buildings:
        mods = [_common.building(k) for k in keys]                   # (imported first, so their sections are watched too)
    sections, plain = _Sections(), core.union
    for name, m in list(sys.modules.items()):
        if name.startswith("hoarch.") and m is not core:
            if getattr(m, "CS", None) is CS:
                m.CS = sections
            if getattr(m, "union", None) is plain:
                m.union = _union
    for k, mod in zip(keys, mods) if buildings else ():
        current[0] = k
        mod.build()
    for k in keys if not buildings else ():
        for pc in PACKS[k]["pieces"]:
            current[0] = f"{k}/{pc['name']}"
            pc["fn"]()
    for (f, line, tag, text), where in sorted(hits.items()):
        print(f"{f}:{line} {tag}: {', '.join(sorted(where)[:4])}\n    {text}")
    print(f"{'buildings' if buildings else 'loads'} checked: {len(keys)}; lines with something empty: {len(hits)}")
    return any(t == "clockwise section" for _, _, t, _ in hits)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--buildings"]:
        sys.exit(main(sys.argv[2:], buildings=True))
    sys.exit(main(sys.argv[1:] or list(PACKS)))
