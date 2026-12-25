"""The buildings' pricing and listings sheet, all of them in one: out/listings/HO_Buildings_Pricing_and_Listings.md.

Houses 1-50 and 81-100 are written from hoarch/listings_data.py; 51-80 and 101-114 keep the text of their batches'
sheets (hoarch/listings/*.md). Parts, plates, print times, grams and sizes come from each building's export in out/, so
export them first (tools/check.py); a building with no export is left out and named.

usage: python3 tools/building_listings.py
"""
import glob
import importlib
import json
import os
import re
import sys

import numpy as np

from _common import OUT, ROOT
from hoarch.guide import BUILDINGS, NUMBERS
from hoarch.listings_data import DATA, HOUSE, SHOP

FIL, WASTE, POWER = 20.0, 1.12, 0.30                       # $ a kg, waste, $ of power a building
PACK, PAINT, SHIP, HOURS = (2.50, 5.00), (0.50, 2.00), (9.0, 15.0), (1, 4)   # kit, built
FEE, ORDER = 0.136, 0.40                                   # eBay: of item + shipping, and an order
HALF = {"Painted", "Two", "Three", "3", "Story", "Old", "New", "Main", "Double", "Amish", "Connecticut", "Hudson", "City", "Oriental", "Bay",
        "Witch", "Red", "Tin", "Greek", "Christmas", "Stick", "False", "Purple", "Street", "Wraparound", "Gable", "Arched", "Curved", "Southern"}   # first halves
SHOPS = {k for k, _ in BUILDINGS[10:20]}
# colours worth naming to a buyer (the other keys in COLORS are parts and materials: roof, planks, blades)
PAINT_NAMES = {"Brick": "brick red", "Slate": "slate", "Iron": "iron black", "White": "white", "Cream": "cream", "Granite": "granite grey",
               "Green": "green", "Ivory": "ivory", "Brownstone": "brownstone", "Oxblood": "oxblood", "Fieldstone": "fieldstone",
               "Forest": "forest green", "Sandstone": "sandstone", "Ochre": "ochre", "Sage": "sage", "Gold": "gold", "Charcoal": "charcoal",
               "Limestone": "limestone", "Navy": "navy", "Plum": "plum", "Copper": "copper", "Verdigris": "verdigris", "Buff": "buff",
               "Tile": "tile red", "Terracotta": "terracotta", "Blue": "blue", "Olive": "olive", "Teal": "teal", "Mustard": "mustard",
               "Rose": "rose", "Marble": "marble white", "TinRed": "tin red", "Fawn": "fawn", "Lavender": "lavender", "Turquoise": "turquoise",
               "Burgundy": "burgundy", "Black": "black", "Moss": "moss green", "Chocolate": "chocolate", "Walnut": "walnut", "Claret": "claret",
               "Oxide": "oxide red", "Robin": "robin's-egg blue", "Tawny": "tawny", "Red": "red", "Maroon": "maroon", "Orange": "orange",
               "Coral": "coral", "Aqua": "aqua", "Brown": "brown", "Pink": "pink", "Raspberry": "raspberry", "Butterscotch": "butterscotch",
               "Buttermilk": "buttermilk", "Butter": "butter yellow", "Charleston": "Charleston green", "Delft": "Delft blue", "Silver": "silver grey",
               "Oyster": "oyster", "Dove": "dove grey", "Celadon": "celadon", "Apricot": "apricot", "BarnRed": "barn red", "Indigo": "indigo",
               "Bluestone": "bluestone", "Peach": "peach", "Azure": "azure", "Bronze": "bronze", "Crimson": "crimson", "Grey": "grey",
               "Wedgwood": "Wedgwood blue", "Prussian": "Prussian blue", "Stucco": "stucco", "Stone": "stone", "Gilt": "gilt", "Sand": "sand"}


def hm(minutes):
    minutes = round(minutes)
    return f"{minutes // 60} h {minutes % 60} m"


def joined(words):
    return ", ".join(words[:-1]) + " and " + words[-1] if len(words) > 1 else words[0]


def fit(base, words, limit):
    """``base`` with as many of the search words after it as fit, not ending halfway through a phrase."""
    got = []
    for w in words.split():
        if len(" ".join([base] + got + [w])) > limit:
            break
        got.append(w)
    while got and got[-1] in HALF:
        got.pop()
    return " ".join([base] + got)


def facts(key):
    """Parts, plates, minutes, grams and size (mm) from the export; None if there isn't a finished one."""
    mf, nz = os.path.join(OUT, key, "kit", "manifest.json"), os.path.join(OUT, key, key + ".npz")
    man = json.load(open(mf)) if os.path.exists(mf) and os.path.exists(nz) else {}
    if "totals" not in man:                                                      # (written when the slicing is done)
        return None
    z = np.load(nz)
    v = np.concatenate([z[k] for k in z.files if k.endswith("__v") and len(z[k])])
    return dict(parts=sum(p["qty"] for p in man["parts"]), plates=len(man["plates"]), minutes=man["totals"]["print_minutes"],
                grams=man["totals"]["filament_g"], size=v.max(0) - v.min(0))


def money(f, kit, built):
    """Filament cost, materials and eBay net, each for the kit and the built model."""
    fil = f["grams"] * WASTE / 1000 * FIL
    mat = [fil + POWER + a + b for a, b in zip(PACK, PAINT)]
    return fil, mat, [p - FEE * (p + s) - ORDER - m for p, s, m in zip((kit, built), SHIP, mat)]


def new_section(n, key, name, f):
    style, kit, built, title, words, phrase, tags, intro, feats = DATA[key]
    colors = importlib.import_module("hoarch.buildings." + key).COLORS
    cols = list(dict.fromkeys(PAINT_NAMES[c] for c in colors if c in PAINT_NAMES))[:6]
    e = [fit(f"HO Scale {title} Kit 1:87", words, 80), fit(f"HO Scale {title} Built Painted 1:87", words, 80)]
    s = [f"HO Scale {title} Kit, 1:87 {phrase}", f"HO Scale {title}, Built and Painted, 1:87 {phrase}"]
    s = [next((t for t in (x + ", Model Railroad Building", x + ", HO Train Layout", x) if len(t) <= 140), x) for x in s]
    tags = (SHOP if key in SHOPS else HOUSE) + tags.split(",")
    assert all(len(x) <= 80 for x in e) and all(len(x) <= 140 for x in s), (key, e, s)
    assert len(tags) == len(set(tags)) == 13 and all(len(t) <= 20 for t in tags), (key, tags)
    w, d, h = f["size"]
    kind = "building" if key in SHOPS else "house"
    return f"""## {name}: {style} (building {n})

**Suggested price:** kit ${kit}, built & painted ${built}.

### eBay titles

- **Kit** ({len(e[0])}/80): `{e[0]}`
- **Built & painted** ({len(e[1])}/80): `{e[1]}`

### Etsy titles

- **Kit** ({len(s[0])}/140): `{s[0]}`
- **Built & painted** ({len(s[1])}/140): `{s[1]}`

### Etsy tags (13)

`{', '.join(tags)}`

### Description (paste, then keep the Kit or Built paragraph)

```
{name.upper()} - HO SCALE (1:87) {title.upper()}

{intro}

An original design, drawn and 3D printed by us. You won't find this {kind} anywhere else.

FEATURES
""" + "\n".join("- " + x for x in feats) + f"""

KIT VERSION
- {f['parts']} parts, printed in their own colours ({joined(cols)}): it looks finished without painting.
- Windows and doors are one piece each: the frame and glass push into the wall opening.
- Supports removed, parts bagged by assembly step, with an illustrated build guide.
- Parts locate on lips, pegs or flat glue faces, so everything lines up square. Assemble with CA (super) glue.

BUILT & PAINTED VERSION
- Fully assembled and glued, windows and doors hand-painted. Ready to set on your layout.

SIZE
- Footprint {w / 25.4:.1f} x {d / 25.4:.1f} in ({w:.0f} x {d:.0f} mm) including steps and porches; {h / 25.4:.1f} in ({h:.0f} mm) tall.
- Hollow inside, with room for LED lighting (not included).
- [Only after an LED test: The printed window glass glows softly when lit from inside.]

MATERIAL
- PLA plastic, 3D printed at 0.2 mm layers. Fine layer lines are visible up close; at layout viewing distance they read as siding and courses.

Perfect for HO model railroads and dioramas.
Not a toy: small parts, for ages 14+. Ships in a padded box.
```
"""


def batch_sections():
    """{building number: (style, kit $, built $, section text)} from the batches' saved sheets."""
    out = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "hoarch", "listings", "*.md"))):
        for sec in re.split(r"\n---\n", open(p).read()):
            m = re.search(r"^## (.+) \((?:house|building) (\d+)\)$", sec, re.M)
            if m:
                pr = re.search(r"kit \$(\d+), built & painted \$(\d+)", sec)
                body = sec[m.start():].strip().replace(f"(house {m.group(2)})", f"(building {m.group(2)})") + "\n"
                out[int(m.group(2))] = (m.group(1).split(": ", 1)[-1], int(pr.group(1)), int(pr.group(2)), body)
    return out


def main():
    old, missing, rows, costs, secs, notes = batch_sections(), [], [], [], [], []
    for key, name in BUILDINGS:
        n = NUMBERS[key]
        f = facts(key)
        if f is None:
            missing.append(key)
            continue
        if key in DATA:
            style, kit, built = DATA[key][:3]
            text = new_section(n, key, name, f)
        else:
            style, kit, built, text = old[n]
            said = re.search(r"^- (\d+) parts", text, re.M)
            if said and int(said.group(1)) != f["parts"]:                          # the sheet follows the files
                notes.append(f"{name}: {said.group(1)} parts in the old text, {f['parts']} in the files")
                text = text.replace(said.group(0), f"- {f['parts']} parts", 1)
        fil, mat, net = money(f, kit, built)
        rows.append(f"| {n} | {name} | {style} | ${kit} | ${built} | ${net[0]:.0f} | ${net[1]:.0f} | {hm(f['minutes'])} | {f['parts']} |")
        w, d, h = f["size"] / 25.4
        costs.append(f"| {name} | {f['grams'] * WASTE:.0f} g, ${fil:.2f} | {hm(f['minutes'])} | {f['parts']} | {f['plates']} | "
                     f"${mat[0]:.2f} / ${mat[1]:.2f} | {w:.1f} x {d:.1f} x {h:.1f} in |")
        secs.append(text)
    head = f"""# HO Buildings: Pricing and Listings

_All {len(rows)} buildings. Parts, print times, filament and sizes are read from the print files themselves. Prices are suggestions on the same ladder as the earlier sheets, not checked against sold listings._

## The short version

One sale is one building, either as a kit or built and painted.

| # | Building | Style | Kit | Built & painted | Your net, kit (eBay) | Your net, built (eBay) | Print time | Parts |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

- **Lead with built & painted.** The finished models are what earn $100+; the kit is the cheaper option for modellers who like to build.
- **Main Street sells as a set.** Buildings 11 to 20 share one street: offer the second and third at a small discount in the same order.
- **Seasonal listings.** The Ravenhurst, Harcourt, Delacroix, Carrow and Hawthorn make haunted houses: list them by early September. The Marigold, Vogel's Bakery, the Ashcombe and the Lindenwald suit Christmas villages: list them by mid-October.
- **Treat these as launch prices.** No watchers after two weeks: drop 10%. Sells in days: raise the next one.

## What each building costs you

| Building | Filament (with ~12% waste) | Print time | Parts | Plates | Materials, kit / built | Size (W x D x H) |
|---|---|---|---|---|---|---|
""" + "\n".join(costs) + f"""

Filament at ${FIL:.0f}/kg, about ${POWER:.2f} of power, packing (${PACK[0]:.2f} kit / ${PACK[1]:.0f} built) and paint and glue (${PAINT[0]:.2f} / ${PAINT[1]:.0f}). Fees: eBay 13.6% of item + shipping, plus $0.40 per order; Etsy nets about $3-7 more per sale. Shipping charged at cost (about ${SHIP[0]:.0f} kit, ${SHIP[1]:.0f} boxed built-up; use calculated shipping). Labour is not counted: about 1 hour per kit and 4 or more per built-up. Print time is the slicer's estimate at 0.20 mm.

## Before you list

- **Photos first:** the real printed model in the main photo, then front 3/4, side, rear, close-ups (the porch, the door, the roof detail) and a scale shot with an HO figure or car. The renders in each zip can go last, captioned "digital render".
- **eBay:** Toys & Hobbies > Model Railroads & Trains > HO Scale > Buildings, Tunnels & Bridges. Item specifics: Type: Building. Scale: HO (1:87). Material: Plastic. Assembly Required: Yes (kit) / No (built). Handmade: Yes. Country of Manufacture: United States.
- **Etsy:** Who made it: I did. What is it: A finished product. When was it made: Made to order.
- **Kits ship with the illustrated build guide** (the PDF in each zip).
- **Styles and places are fine to name** (these are our own designs); don't present one as a licensed replica of a real building.
- **Before claiming the windows glow when lit,** test one with an LED inside. If it glows, add the bracketed lighting line.

---

"""
    out = os.path.join(OUT, "listings", "HO_Buildings_Pricing_and_Listings.md")
    with open(out, "w") as fh:
        fh.write(head + "\n---\n\n".join(secs))
    print(out, len(rows), "buildings")
    for x in notes:
        print("  ", x)
    if missing:
        print("no export for:", ", ".join(missing))
    return not missing


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
