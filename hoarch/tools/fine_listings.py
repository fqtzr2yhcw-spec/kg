"""Pricing and listings sheet for one subject of the fine-detail series (hoarch.fine, LOADS_FINE.md):
out/listings/HO_<Subject>_Fine_Detail_Pricing_and_Listings.md. Flatcar loads, scenery pieces and detail packs
together; every count per sale. Costs and the per-sale figures come from tools/loads_listings.py.

usage: python3 tools/fine_listings.py <subject> ...
"""
import os
import re
import sys
import time

from _common import OUT
from hoarch.fine.names import TITLES
from hoarch.packs import PACKS
from loads_listings import FIL, POWER, WASTE, check, data, hm, sale_lines

WHAT = {"flatcar load": "Flatcar load", "scenery": "Scenery", "detail pack": "Detail pack"}


def sheet(subject):
    keys = [k for k, p in PACKS.items() if p.get("subject") == subject]
    D = {k: data(k) for k in keys}
    for k, d in D.items():
        check(k, d)
    title = TITLES[subject]
    L = [f"# HO {title}, Fine-Detail Series: Pricing and Listings", "",
         f"_{len(D)} designs: flatcar loads, scenery pieces and detail packs. Updated {time.strftime('%d %B %Y').lstrip('0')}. "
         "All made for the 0.2 mm nozzle at 0.10 mm layers on the H2C (each zip has its H2C Bambu project). Prices are "
         "the ones in each LISTING.txt; costs use the flatcar loads' sheet's assumptions._", "",
         "## The short version", "",
         "Every count in this sheet is **per sale**: what goes in the box for one buyer.", "",
         "| Design | Kind | Price | Your net, eBay | Your net, Etsy | Pieces per sale | Print time per sale | Filament per sale |",
         "|---|---|---|---|---|---|---|---|"]
    for k, d in D.items():
        L.append(f"| {d['pk']['title']} | {WHAT[d['pk']['kind']]} | ${d['price']:.2f} | ${d['net_e']:.2f} | ${d['net_y']:.2f} | "
                 f"{d['npieces']} | {hm(d['mins'])} | {d['grams'] * WASTE:.0f} g |")
    L += ["",
          "- **Everything prints in its colours on the 0.2 mm nozzle.** Fit the 0.2 nozzle on the H2C and open the "
          "`_H2C_v1.0.3mf` project; the plates, colours and the one colour change per piece are set.",
          "- **Pieces per sale** is what one buyer gets. Where one print run makes more than one sale (last column "
          "below), keep the extras in stock.",
          "- **Combine shipping** on two or more, and treat these as launch prices: no watchers after two weeks, drop "
          "10%; sells in days, raise the next one.", "",
          "## What each design costs you", "",
          "| Design | Filament per sale (with ~12% waste) | Print time per sale | Materials per sale | In each sale (L x W x H) | One print run makes |",
          "|---|---|---|---|---|---|"]
    for k, d in D.items():
        pcs = "; ".join(f"{q} x {n} {s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm" for n, q, s, _ in d["sale"])
        L.append(f"| {d['pk']['title']} | {d['grams'] * WASTE:.0f} g, ${d['fil']:.2f} | {hm(d['mins'])} | ${d['mat']:.2f} | {pcs} | "
                 f"{d['pk']['per_run']} sale{'s' if d['pk']['per_run'] > 1 else ''} |")
    L += ["",
          f"Filament at ${FIL:.0f}/kg, power about ${POWER:.2f} a print hour, packing $1.25. eBay: 13.6% of item + "
          "shipping, plus $0.40 an order. Etsy: 6.5% transaction and 3% + $0.25 payment processing on item + shipping, "
          "plus the $0.20 listing fee. Shipping charged at cost (about $5.50 USPS Ground Advantage for a small box).", "",
          "## eBay: categories and item specifics", "",
          "- **Flatcar loads:** Toys & Hobbies > Model Railroads & Trains > HO Scale > **Freight Cars** (category 262302); "
          "Type / Car Type: Flat Car Load (custom value); Features: Printed in color, Detailed, Load only (car not included).",
          "- **Scenery and detail packs:** type \"HO scale scenery\" into the category picker and take the HO scenery or "
          "accessories category it suggests; Type: Scenery / Accessories; Features: Printed in color, Detailed.",
          "- **Every design:** Brand: your shop name (or Unbranded). Scale / Gauge: HO (1:87) / HO. Material: Plastic (PLA). "
          "Handmade: Yes. Country of Manufacture: United States. Recommended Age: 14+. Era, Color, Number of Pieces per "
          "design, below. No agency, maker or railroad names.", "",
          "## Etsy", "",
          "Type \"model train\" (loads) or \"model train scenery\" (scenery and details) into the Category box and take the "
          "model train category under Toys & Games. Who made it: I did. What is it: A finished product. When was it made: "
          "Made to order. Material: Plastic.", "",
          "## Before you list", "",
          "- **Photos first:** the printed piece on the layout (a load on a real HO flatcar) in the main photo, then "
          "close-ups and a scale shot with an HO figure. The renders in each zip go last, captioned \"digital render\".",
          "- These are **not test-printed yet**: print one of each before listing.", ""]
    for k, d in D.items():
        pk, ex = d["pk"], d["ex"]
        load = pk["kind"] == "flatcar load"
        pieces = "\n".join(f"  - {q} x {n}" for n, q, _, _ in d["sale"])
        sizes = "\n".join(f"- {n}{f' (each of {q})' if q > 1 else ''}: {s[0] / 25.4:.1f} x {s[1] / 25.4:.1f} x "
                          f"{s[2] / 25.4:.1f} in ({s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm)" for n, q, s, _ in d["sale"])
        npieces = d["npieces"]
        glue = bool(pk.get("assembly")) and bool(re.search(r"glue|stack|together|halves|into|onto|peg",
                                                             " ".join(pk.get("assembly") or []).lower()))
        L += ["---", "", f"## {pk['title']}", "",
              f"**{WHAT[pk['kind']]}.** **Price:** ${d['price']:.2f}. **Suits:** {ex['car']}.", "",
              f"**In each sale ({npieces} piece{'s' if npieces > 1 else ''}):**", "", sale_lines(d["sale"]), "",
              "### eBay", "",
              f"- **Title** ({len(ex['ebay'])}/80): `{ex['ebay']}`",
              f"- **Item specifics:** Era: {ex['era']}. Color: {ex['colors']}. Number of Pieces: {npieces}. "
              f"Assembly Required: {'Yes' if glue else 'No'}.", "",
              "### Etsy", "",
              f"- **Title** ({len(pk['listing']['title'])}/140): `{pk['listing']['title']}`",
              f"- **Tags (13):** `{', '.join(ex['tags'])}`",
              f"- **Colours:** {ex['colors']}", "",
              "### Description (paste on both)", "", "```",
              f"{pk['title'].upper()} - HO SCALE (1:87) {'FLATCAR LOAD' if load else 'SCENERY' if pk['kind'] == 'scenery' else 'DETAIL PARTS'}", "",
              pk["blurb"], "", "What's in it:", pieces, ""]
        if load:
            L += ["Load only: the flatcar shown is not included. The load stands on its own blocking, so it sits on any "
                  f"deck. It suits {ex['car']}.", ""]
        L += ["Printed in colour: every piece comes off the printer in its finished colours. No painting"
              + ("; a few pieces glue together, and the steps come with it." if glue else ", no assembly: ready to place."), "",
              "SIZE", sizes, "",
              "HO scale (1:87). An original design, drawn and 3D printed by us in PLA with a 0.2 mm nozzle at 0.1 mm "
              "layers. Weather it with chalks or washes if you like.",
              "Not a toy: small parts, for ages 14+.", "```", ""]
    name = f"HO_{title.replace(' ', '_')}_Fine_Detail_Pricing_and_Listings.md"
    path = os.path.join(OUT, "listings", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L))
    print(path)
    for k, d in D.items():
        print(f"  {k:14s} ${d['price']:.2f}  net eBay ${d['net_e']:.2f} Etsy ${d['net_y']:.2f}  {hm(d['mins'])}  {d['grams'] * WASTE:.0f} g")
    return path


if __name__ == "__main__":
    for s in sys.argv[1:]:
        sheet(s)
