"""Registry helpers for the fine-detail series: pack entries in the schema of hoarch.packs.PACKS, and the
render scenes (on a stand-in flatcar for the loads, on the lawn for scenery and detail packs)."""
import numpy as np

from .. import flatloads as F
from ..flatloads2 import _place, solid  # noqa: F401  (re-exported)
from ..loads2 import _p  # noqa: F401
from .names import ITEMS

_TAIL_LOAD = ["ho flatcar load", "model railroad load", "1:87 scale", "gift for railfan"]
_TAIL_SCENE = ["ho scale scenery", "model railroad", "1:87 scale", "gift for railfan"]
_TAIL_DROP = ["drop in load", "model railroad load", "1:87 scale", "gift for railfan"]
KINDS = {"L": "flatcar load", "S": "scenery", "D": "detail pack", "H": "drop-in load"}


def entry(key, kind, title, per_run, blurb, pieces, price, title_listing, tags, extra, scene=None, **more):
    """One design: kind L (flatcar load), S (scenery piece), D (detail pack) or H (drop-in hopper or gondola load)."""
    tags = tags + (_TAIL_LOAD if kind == "L" else _TAIL_DROP if kind == "H" else _TAIL_SCENE)
    assert len(tags) == 13 and all(len(t) <= 20 for t in tags), (key, len(tags), [t for t in tags if len(t) > 20])
    assert len(extra["ebay"]) <= 80, (key, len(extra["ebay"]))
    assert len(title_listing) <= 140, key
    for pc in pieces:
        pc.setdefault("show", None)
        if pc.get("change"):                      # colour changes sit on the 0.2 mm layer grid
            pc["change"] = (round(round(pc["change"][0] / 0.2) * 0.2, 4), pc["change"][1])
    return key, dict(title=title, zipname=ITEMS[key][1], per_run=per_run, kind=KINDS[kind], subject=ITEMS[key][0],
                     scene=scene, blurb=blurb, pieces=pieces, listing=dict(price=price, title=title_listing, tags=tags),
                     extra=extra, **more)


def car(L_ft, body="car_oxide", **kw):
    """A stand-in flatcar L_ft long: (mats, deck z, length mm)."""
    L = F.ft(L_ft)
    return F._car(L, body, **kw), F.deck(kw.get("kind", "flat")), L


def put(mats, m, colour, change=None, x=0.0, y=0.0, z=0.0, rz=0.0, upside=False):
    """Set a piece (print pose) centred on (x, y), its bottom at z, turned rz degrees, split at its change."""
    return _place(mats, m, colour, change, x, z, y=y, upside=upside, rz=rz)


def piece(fn):
    """A piece in its print pose: trimmed flat at z = 0 (nothing below the plate), slivers dropped."""
    import functools

    @functools.wraps(fn)
    def wrapped(*a, **k):
        m = fn(*a, **k).trim_by_plane((0.0, 0.0, 1.0), 0.0)
        parts = [c for c in m.decompose() if abs(c.volume()) > 0.05]
        return parts[0] if len(parts) == 1 else m
    return wrapped
