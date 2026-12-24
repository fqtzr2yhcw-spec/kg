"""Pricing and listings sheet for the scenery packs: out/listings/HO_Scenery_Packs_Pricing_and_Listings.md.

Titles, prices, tags, blurbs and pieces come from the pack registry (hoarch/packs.py); print times, grams
and sizes from each pack's export (python3 -m hoarch.packs <key> export); the eBay titles and colours are
below. Costs use the same assumptions as the flatcar loads' sheet (tools/loads_listings.py).

usage: python3 tools/scenery_listings.py
"""
import json
import os
import re
import sys
import time

from _common import OUT
from hoarch.loadnames import FINE_SCENES
from hoarch.packs import PACKS
from loads_listings import ETSY, FEE, FIL, ORDER, POWER, WASTE, _minutes, hm, per_sale, sale_lines

SHIP, PACK = 5.00, 1.00              # USPS Ground Advantage for a small box; a padded mailer or small box and fill

EBAY = {
    "pallets": "HO Scale Loaded Pallets 11 pc Cartons Sacks Drums Blocks Printed in Color 1:87",
    "drums": "HO Scale 55 Gallon Oil Drums 24 pc and Wooden Barrels 6 pc Printed in Color 1:87",
    "walls": "HO Scale Retaining Wall Set Tie Wall Concrete Crib Board Form Culvert 1:87",
    "clutter": "HO Scale Industrial Clutter Set Crates Barrels Tires Pipe Cable Reel 1:87",
    "military": "HO 1:87 Military Diorama Set Sandbags Gun Pit Dragons Teeth Trench WW2",
    "mow": "HO Scale Railroad Tie Piles Rail Rack Spike Kegs Maintenance of Way 1:87",
    "modern": "HO Scale EV Charging Stations Rooftop Solar Panels AC Units Modern 1:87",
    "cemetery": "HO Scale Cemetery Set Headstones Mausoleum Iron Fence Dead Trees Halloween",
    "treelot": "HO Scale Christmas Tree Lot 9 Trees Sales Shack Fence Sign Christmas Village",
    "signs": "HO Scale Railroad Signs 20 pc Whistle Posts Mileposts Speed Boards Yard Limit",
    "telpoles": "HO Scale Telephone Poles 6 pc Crossarms Glass Insulators Transformers 1:87",
    "lamps": "HO Scale Victorian Street Lamps 6 pc Acorn Boulevard Platform Cast Iron Look",
    "ironfence": "HO Scale Wrought Iron Fence with Gate Stone Curb Spear Bars Victorian 1:87",
}
EBAY.update({k: p["extra"]["ebay"] for k, p in PACKS.items() if p.get("kind") != "flatcar load" and p.get("extra")})
SCENERY = list(EBAY)


def data(key):
    pk = PACKS[key]
    man = json.load(open(os.path.join(OUT, key, "kit", "manifest.json")))
    runs = max(pk["per_run"], 1)
    grams = sum((p.get("slice") or {}).get("grams") or 0.0 for p in man["plates"]) / runs
    mins = sum(_minutes((p.get("slice") or {}).get("time") or "0s") for p in man["plates"]) / runs
    fil = grams * WASTE / 1000 * FIL
    mat = fil + POWER * mins / 60 + PACK
    price = float(pk["listing"]["price"])
    net_e = price - FEE * (price + SHIP) - ORDER - mat
    net_y = price - ETSY[0] * (price + SHIP) - ETSY[1] - mat
    sizes = []
    trimmed = {pc["name"]: pc["trimmed"] for pc in pk["pieces"] if pc.get("trimmed")}      # without the peel-off foot
    for p in man["parts"]:
        name = re.sub(r"-\d+$", "", p["instances"][0].split("__")[-1])
        sizes.append((name, p["qty"], trimmed.get(name) or sorted(p["size_mm"], reverse=True)))
    colours = []
    for pc in pk["pieces"]:
        for c in (pc["colour"], (pc["change"] or (0, None))[1]):
            if c and c not in colours:
                colours.append(c)
    sale = per_sale(pk, man)
    return dict(pk=pk, grams=grams, mins=mins, fil=fil, mat=mat, price=price, net_e=net_e, net_y=net_y, sizes=sizes,
                sale=sale, npieces=sum(q for _, q, _, _ in sale), nplates=len(man["plates"]), colours=colours, runs=runs)


def check(key, d):
    pk = d["pk"]
    assert len(EBAY[key]) <= 80, (key, len(EBAY[key]))
    assert len(pk["listing"]["title"]) <= 140, (key, "etsy title")
    tags = pk["listing"]["tags"]
    assert len(tags) == 13 and len(set(tags)) == 13 and all(len(t) <= 20 for t in tags), (key, "tags")


def sheet(scenes=False):
    """Every scenery pack, or with ``scenes`` only the fine-detail scenes (SCENERY_BATCH2.md), on their own sheet."""
    D = {k: data(k) for k in SCENERY if not scenes or k in FINE_SCENES}
    for k, d in D.items():
        check(k, d)
    L = [f"# HO {'Fine-Detail Scenery Scenes' if scenes else 'Scenery Packs'}: Pricing and Listings", "",
         f"_{'The' if scenes else 'All'} {len(D)} {'fine-detail scenery scenes (0.2 mm nozzle, 0.10 mm layers)' if scenes else 'scenery packs'}. Updated {time.strftime('%d %B %Y').lstrip('0')}. Prices are the ones in each pack's "
         "LISTING.txt; costs use the flatcar loads' sheet's assumptions for a small parcel._", "",
         "## The short version", "",
         "Every count in this sheet is **per sale**: what goes in the box for one buyer. Each pack's section below lists "
         "every piece in it.", "",
         "| Pack | Price | Your net, eBay | Your net, Etsy | Pieces per sale | Print time per sale | Filament per sale |",
         "|---|---|---|---|---|---|---|"]
    for k, d in D.items():
        L.append(f"| {d['pk']['title']} | ${d['price']:.2f} | ${d['net_e']:.2f} | ${d['net_y']:.2f} | {d['npieces']} | "
                 f"{hm(d['mins'])} | {d['grams'] * WASTE:.0f} g |")
    L += ["",
          "- **Every piece prints in its colours, ready to place:** one colour, or one filament change at a height the "
          "whole plate shares. Say \"printed in color, no painting\" in every listing.",
          *(["- **When to list:** the pumpkin patch from August; the garden, backyard and camp from early spring; the rest "
             "sell on layouts all year. Say \"0.10 mm layers\" and show a close-up: the detail is what the price is for.",
             "- **Bundle them:** the depot platform with the blacksmith yard, the rooftops with Main Street, the farmyard "
             "with the pumpkin patch. Offer a discount on two or more and set combined shipping.",
             "- **The prices are drafts.** They follow what the fine-detail loads list at and have not been checked "
             "against sold listings. Print and photograph one of each before listing it."] if scenes else
            ["- **Seasonal packs:** list the Christmas tree lot by late September and the cemetery by late August, when "
             "village and Halloween buyers shop.",
             "- **The fine-detail scenes** (Victorian Garden to Construction Site: 0.2 mm nozzle, 0.10 mm layers) are priced "
             "as whole scenes. Say \"0.10 mm layers\" and show a close-up. The pumpkin patch sells from August, the garden "
             "and camp in spring.",
             "- **Bundle them:** the pallets, drums, clutter and track crew stock go together on any industrial layout; "
             "offer a discount on two or more and set combined shipping."]),
          "- **Pieces per sale** is what one buyer gets, and one run of the plates makes one sale." if scenes else
          "- **Pieces per sale** is what one buyer gets. One run of a pack's plates makes several sales' worth (the last "
          "column of the costs table below), so keep the extras in stock.", "",
          "## What each pack costs you", "",
          "| Pack | Filament per sale (with ~12% waste) | Print time per sale | Materials per sale | In each sale (L x W x H) | One print run makes |",
          "|---|---|---|---|---|---|"]
    for k, d in D.items():
        pcs = "; ".join(f"{q} x {n} {s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm" for n, q, s, _ in d["sale"])
        L.append(f"| {d['pk']['title']} | {d['grams'] * WASTE:.0f} g, ${d['fil']:.2f} | {hm(d['mins'])} | "
                 f"${d['mat']:.2f} | {pcs} | {d['runs']} sale{'s' if d['runs'] > 1 else ''} |")
    L += ["",
          f"Filament at ${FIL:.0f}/kg, power about ${POWER:.2f} a print hour, packing ${PACK:.2f} a pack. eBay: 13.6% of "
          "item + shipping, plus $0.40 an order. Etsy: 6.5% transaction and 3% + $0.25 payment processing on item + "
          f"shipping, plus the $0.20 listing fee. Shipping charged at cost (about ${SHIP:.2f} USPS Ground Advantage).", "",
          "## eBay: category and item specifics (every pack)", "",
          "**Category:** type \"HO scale scenery\" into the category picker and take the HO Scale scenery or accessories "
          "category it suggests (under Toys & Hobbies > Model Railroads & Trains). The military set also fits the "
          "diorama and wargame categories; list it where the picker puts \"HO military diorama\".", "",
          "| Field | Value |", "|---|---|",
          "| Brand | Your shop name (or Unbranded) |",
          "| Scale / Gauge | HO (1:87) / HO |",
          "| Type | Scenery / Accessories |",
          "| Material | Plastic (PLA) |",
          "| Features | Printed in color, Detailed |",
          "| Assembly Required | No (the packs whose description says a few parts glue together: Yes, minor) |",
          "| Handmade | Yes |",
          "| Country/Region of Manufacture | United States |",
          "| Recommended Age | 14+ |",
          "| Color, Number of Pieces, Item Size | per pack, below |", "",
          "## Etsy: category and attributes", "",
          "Type \"model train scenery\" into the Category box and take the model train category under Toys & Games (check "
          "the suggestion it shows). Who made it: I did. What is it: A finished product. When was it made: Made to order. "
          "Material: Plastic. Colours: per pack, below.", "",
          "## Before you list", "",
          "- **Photos first:** the printed pack on a layout or a scenic base, then close-ups and a scale shot with an HO "
          "figure or car. The renders in each zip can go last, captioned \"digital render\".",
          ""]
    for k, d in D.items():
        pk = d["pk"]
        tags = pk["listing"]["tags"]
        pieces = "\n".join(f"  - {q} x {n}" for n, q, _, _ in d["sale"])
        sizes = "\n".join(f"- {n}{f' (each of {q})' if q > 1 else ''}: {s[0] / 25.4:.1f} x {s[1] / 25.4:.1f} x "
                          f"{s[2] / 25.4:.1f} in ({s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm)" for n, q, s, _ in d["sale"])
        npieces = d["npieces"]
        colours = ", ".join(c.replace("_", " ") for c in d["colours"])
        L += ["---", "", f"## {pk['title']}", "",
              f"**Price:** ${d['price']:.2f}.", "",
              f"**In each sale ({npieces} piece{'s' if npieces > 1 else ''}):**", "",
              sale_lines(d["sale"]), "",
              "### eBay", "",
              f"- **Title** ({len(EBAY[k])}/80): `{EBAY[k]}`",
              f"- **Item specifics for this pack:** Color: {colours}. Number of Pieces: {npieces}. Item size: see SIZE below.",
              "",
              "### Etsy", "",
              f"- **Title** ({len(pk['listing']['title'])}/140): `{pk['listing']['title']}`",
              f"- **Tags (13):** `{', '.join(tags)}`",
              f"- **Colours:** {colours}", "",
              "### Description (paste on both)", "",
              "```",
              f"{pk['title'].upper()} - HO SCALE (1:87) SCENERY PACK", "",
              pk["blurb"], "",
              "What's in the pack:", pieces, "",
              "Printed in colour: every piece comes off the printer in its finished colours, so it is ready to place. "
              + ("No painting. A few parts glue together (super glue): " + " ".join(pk["assembly"]) if pk.get("assembly") else "No painting, no assembly."), "",
              *([pk["shown"], ""] if pk.get("shown") else []),
              "SIZE", sizes, "",
              "HO scale (1:87). An original design, drawn and 3D printed by us in PLA. Weather it with chalks or washes "
              "if you like.",
              "Not a toy: small parts, for ages 14+.",
              "```", ""]
    path = os.path.join(OUT, "listings", "HO_Fine_Detail_Scenery_Scenes_Pricing_and_Listings.md" if scenes else "HO_Scenery_Packs_Pricing_and_Listings.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L))
    print(path)
    for k, d in D.items():
        print(f"  {k:10s} ${d['price']:.2f}  net eBay ${d['net_e']:.2f} Etsy ${d['net_y']:.2f}  {hm(d['mins'])}  "
              f"{d['grams'] * WASTE:.0f} g  {len(EBAY[k])} ch")
    return path


if __name__ == "__main__":
    sheet("--scenes" in sys.argv[1:])
