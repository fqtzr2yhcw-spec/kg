"""Pricing and listings sheet for the December 2026 0.4 mm nozzle series (hoarch.fine.dropin, hoarch.fine.bridges,
hoarch.fine.waterfront): out/listings/HO_<Subject>_Pricing_and_Listings.md. Every count is per sale; costs and per-sale
figures come from tools/loads_listings.py and each design's export.

usage: python3 tools/series_listings.py dropin|bridges ...
"""
import os
import sys
import time

from _common import OUT
from hoarch.fine.names import TITLES
from hoarch.loadnames import NOZZLE
from hoarch.packs import PACKS
from loads_listings import FIL, POWER, WASTE, check, data, hm, sale_lines

WHAT = {"drop-in load": "Drop-in load", "scenery": "Scenery", "detail pack": "Detail pack"}


def nozzle(k):
    return "0.2 mm nozzle, 0.10 mm layers, H2C project" if NOZZLE.get(k) == 0.2 else "0.4 mm nozzle, 0.20 mm layers, P2S project"


def sheet(subject):
    keys = [k for k, p in PACKS.items() if p.get("subject") == subject]
    D = {k: data(k) for k in keys}
    for k, d in D.items():
        check(k, d)
    title = TITLES[subject]
    drop = subject == "dropin"
    L = [f"# HO {title}: Pricing and Listings", "",
         f"_{len(D)} designs. Updated {time.strftime('%d %B %Y').lstrip('0')}. Prices are the ones in each LISTING.txt; costs "
         "use the flatcar loads' sheet's assumptions. Each zip has its Bambu project (P2S for the 0.4 mm nozzle designs, "
         "H2C for the 0.2 mm nozzle ones)._", "",
         "## The short version", "",
         "Every count in this sheet is **per sale**: what goes in the box for one buyer.", "",
         "| Design | Kind | Price | Your net, eBay | Your net, Etsy | Pieces per sale | Print time per sale | Filament per sale | Nozzle |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, d in D.items():
        L.append(f"| {d['pk']['title']} | {WHAT[d['pk']['kind']]} | ${d['price']:.2f} | ${d['net_e']:.2f} | ${d['net_y']:.2f} | "
                 f"{d['npieces']} | {hm(d['mins'])} | {d['grams'] * WASTE:.0f} g | {nozzle(k).split(',')[0]} |")
    L += [""]
    if drop:
        L += ["## How to list the drop-in loads", "",
              "- **One eBay listing per material, with the car as a variation** (Coal: 34 ft 2-bay / 40 ft 3-bay / 100-ton "
              "3-bay / 52 ft gondola), if the category accepts variations; otherwise one listing per car. A buyer searches "
              "by car, so put the car in the title of each variation's photo and in the item specifics.",
              "- **Sold in pairs**: two inserts per sale, one for each of two cars. Most buyers run several hoppers; offer "
              "\"buy 3 pairs, save 10%\" with eBay volume pricing.",
              "- **Test fit before listing.** The sizes are from the prototypes' inside dimensions less the model's wall. "
              "Print one insert per car size, try it in the real car (see the test-print list), and if it binds or rattles "
              "send the caliper readings and I will re-size the whole family in one run.",
              "- **Photos:** the insert in a real car, a second insert beside it on the bench showing its chamfered body, "
              "and a third photo lifting it out with a toothpick. The renders go last, captioned \"digital render\".", ""]
    L += ["## What each design costs you", "",
          "| Design | Filament per sale (with ~12% waste) | Print time per sale | Materials per sale | In each sale (L x W x H) | One print run makes | Print settings |",
          "|---|---|---|---|---|---|---|"]
    for k, d in D.items():
        pcs = "; ".join(f"{q} x {n} {s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm" for n, q, s, _ in d["sale"])
        L.append(f"| {d['pk']['title']} | {d['grams'] * WASTE:.0f} g, ${d['fil']:.2f} | {hm(d['mins'])} | ${d['mat']:.2f} | {pcs} | "
                 f"{d['pk']['per_run']} sale{'s' if d['pk']['per_run'] > 1 else ''} | {nozzle(k)} |")
    L += ["",
          f"Filament at ${FIL:.0f}/kg, power about ${POWER:.2f} a print hour, packing as listed. eBay: 13.6% of item + "
          "shipping, plus $0.40 an order. Etsy: 6.5% transaction and 3% + $0.25 payment processing on item + shipping, "
          "plus the $0.20 listing fee. Shipping charged at cost.", "",
          "## eBay: categories and item specifics", ""]
    if drop:
        L += ["- **Category:** Toys & Hobbies > Model Railroads & Trains > HO Scale > Freight Cars (where HO car loads list; "
              "category 262302). Type: Car Load (custom value). Features: Removable load, Printed in color. Car not included.", ""]
    else:
        L += ["- **Category:** type \"HO bridge abutment\" (or \"HO scale scenery\" for the pier and dock) into the category "
              "picker and take the HO structures, bridges or scenery category it suggests. Type: Bridge / Scenery. Features: "
              "Printed, Detailed. Unpainted stone and concrete are printed in their colour; weathering is up to the buyer.", ""]
    L += ["- **Every design:** Brand: your shop name (or Unbranded). Scale / Gauge: HO (1:87) / HO. Material: Plastic (PLA). "
          "Handmade: Yes. Country of Manufacture: United States. Recommended Age: 14+. No maker or railroad names in "
          "titles except where a listing says what it fits (\"fits Athearn 34 ft hoppers\" is a fitment statement; keep it "
          "in the description, not the title).", "",
          "## Etsy", "",
          "Type \"model train\" into the Category box and take the model train category under Toys & Games. Who made it: "
          "I did. What is it: A finished product. When was it made: Made to order. Material: Plastic.", "",
          "- These are **not test-printed yet**: print one of each before listing (see the test-print list).", ""]
    for k, d in D.items():
        pk, ex = d["pk"], d["ex"]
        pieces = "\n".join(f"  - {q} x {n}" for n, q, _, _ in d["sale"])
        sizes = "\n".join(f"- {n}{f' (each of {q})' if q > 1 else ''}: {s[0] / 25.4:.1f} x {s[1] / 25.4:.1f} x "
                          f"{s[2] / 25.4:.1f} in ({s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm)" for n, q, s, _ in d["sale"])
        npieces = d["npieces"]
        L += ["---", "", f"## {pk['title']}", "",
              f"**{WHAT[pk['kind']]}.** **Price:** ${d['price']:.2f}. **{'Fits' if drop else 'Suits'}:** {ex['car']}.", "",
              f"**In each sale ({npieces} piece{'s' if npieces > 1 else ''}):**", "", sale_lines(d["sale"]), "",
              "### eBay", "",
              f"- **Title** ({len(ex['ebay'])}/80): `{ex['ebay']}`",
              f"- **Item specifics:** Era: {ex['era']}. Color: {ex['colors']}. Number of Pieces: {npieces}. "
              "Assembly Required: No.", "",
              "### Etsy", "",
              f"- **Title** ({len(pk['listing']['title'])}/140): `{pk['listing']['title']}`",
              f"- **Tags (13):** `{', '.join(pk['listing']['tags'])}`",
              f"- **Colours:** {ex['colors']}", "",
              "### Description (paste on both)", "", "```",
              f"{pk['title'].upper()} - HO SCALE (1:87) {'DROP-IN LOADS' if drop else 'BRIDGE PARTS' if 'abut' in k or 'pier' in k and k != 'boatpier' or k == 'shoes' else 'SCENERY'}", "",
              pk["blurb"], "", "What's in it:", pieces, ""]
        if drop:
            L += ["FITS", f"{ex['car']}.", *pk.get("fit_note", [])[1:], "",
                  "Loads only: the cars shown are not included. No glue: each insert drops in and lifts out.", ""]
        L += ["Printed in colour: every piece comes off the printer in its finished colour. No painting, no assembly.", "",
              "SIZE", sizes, "",
              f"HO scale (1:87). An original design, drawn and 3D printed by us in PLA ({nozzle(k).split(',')[0]}). Weather it with "
              "chalks or washes if you like.",
              "Not a toy: small parts, for ages 14+.", "```", ""]
    name = f"HO_{title.replace(' ', '_')}_Pricing_and_Listings.md"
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
