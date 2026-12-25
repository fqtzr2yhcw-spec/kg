"""A building's render palette (out/<building>/palette.json: {"materials": {material: [hex, roughness, metal]}, "views"}).

The newer modules carry PALETTE and VIEWS and write the file themselves. The older ones had theirs written by hand
into out/, which is not kept in git, and those files were lost with the machine they were on. ``write`` makes the
file again from the module: COLORS (the printing colours) through RENDER_MAT (which material each one is), the
usual finish for each material, and the colours that are only ever painted (door leaves, gilding) from PAINTED.

    python3 -m hoarch.palettes camellia fowler       # (check.py and release.py do it when the file is missing)
"""
import importlib
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")

VIEWS = {"hero": [-38, 16, 70, 0.95, [0, 0, 0]], "front": [0, 6, 85, 0.92, [0, 0, 0]], "rear": [150, 18, 70, 0.95, [0, 0, 0]]}   # as render.VIEWS

# roughness and metal by material, as in the palettes that survive; anything else is satin paint
FINISH = {"roof": (0.75, 0.0), "slate": (0.75, 0.0), "tile": (0.8, 0.0), "shingle": (0.85, 0.0), "stone": (0.9, 0.0), "stone_wall": (0.85, 0.0),
          "granite": (0.9, 0.0), "brick": (0.85, 0.0), "brick2": (0.85, 0.0), "stucco": (0.9, 0.0), "walls": (0.85, 0.0),
          "siding": (0.7, 0.0), "trim": (0.6, 0.0), "accent": (0.5, 0.0), "door": (0.45, 0.0), "sash": (0.45, 0.0),
          "planks": (0.75, 0.0), "porchfloor": (0.7, 0.0), "deck": (0.85, 0.0), "timber": (0.9, 0.0), "iron": (0.45, 0.3),
          "bronze": (0.45, 0.4), "copper": (0.55, 0.2), "gilt": (0.35, 0.6), "tin": (0.45, 0.35), "glass": (0.06, 0.0)}
PAINTED = {"door": "#4A2616", "planks": "#6F5034", "gilt": "#C9A24B", "letters": "#D8B45A", "pink": "#E88FB0"}
OWN = {"primrose": {"door": "#5A1A24", "sash": "#5A1A24"}, "ashcombe": {"door": "#7A5230"}}      # from the modules' own notes


def palette(key):
    """{"materials", "views"} for a building."""
    m = importlib.import_module("hoarch.buildings." + key)
    mats = {}
    for colour, mat in m.RENDER_MAT.items():
        if colour in m.COLORS:
            mats.setdefault(mat, m.COLORS[colour])
    painted = dict(PAINTED, sash=m.COLORS.get("Windows_Doors", "#F0EBDD"), glass="#1B2228")
    painted.update(OWN.get(key, {}))
    for mat in m.RENDER_MAT.values():
        mats.setdefault(mat, painted.get(mat, "#B8B2A6"))
    out = {n: [h, *FINISH.get(n, (0.6, 0.0))] for n, h in mats.items()}
    out.update({n: list(v) for n, v in getattr(m, "PALETTE", {}).items()})
    return {"materials": out, "views": getattr(m, "VIEWS", None) or VIEWS}


def write(key, force=False):
    """Write the building's palette.json if it has none; returns its path."""
    p = os.path.join(OUT, key, "palette.json")
    if force or not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            json.dump(palette(key), f, indent=1)
    return p


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print(write(k, force=True))
