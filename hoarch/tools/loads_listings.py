"""Pricing and listings sheet for the flatcar loads: out/listings/HO_Flatcar_Loads_Pricing_and_Listings.md.

Titles, prices, descriptions and pieces come from the pack registry (hoarch/packs.py); print times,
grams and sizes from each load's export (python3 -m hoarch.packs <key> export); the eBay titles,
Etsy tags, era, colours and the car each load suits are below.

usage: python3 tools/loads_listings.py
"""
import json
import os
import re
import time

from _common import OUT
from hoarch.loadnames import LAYER
from hoarch.packs import PACKS

LOADS = ["windtower", "nacelle", "transformer", "linepipe", "tarps", "steel", "vessel", "propeller"]
LOADS += [k for k, pk in PACKS.items() if pk.get("extra")]          # the second series (hoarch/loads2.py) carries its own

# costs (the houses' sheets' assumptions, scaled to a small parcel)
FIL = 20.0            # $ per kg
WASTE = 1.12
POWER = 0.02          # $ per print hour
FEE, ORDER = 0.136, 0.40               # eBay: 13.6 % of item + shipping, $0.40 an order
ETSY = 0.065 + 0.03, 0.20 + 0.25       # Etsy: transaction + payment processing, listing + processing fixed

EXTRA = {
    "windtower": dict(
        ebay="HO Scale Wind Turbine Tower Section Flatcar Load 1:87 Transport Frames 89 ft",
        car="an 89 ft heavy-duty flatcar", era="Modern (2000-present)", colors="Gray, Blue", ship=8.0, pack=2.50,
        tags=["ho scale load", "wind turbine model", "wind tower load", "ho flatcar load", "flatcar load", "89 ft flatcar",
              "dimensional load", "model railroad load", "ho train load", "modern railroad", "wind farm diorama",
              "1:87 scale", "gift for railfan"]),
    "nacelle": dict(
        ebay="HO Scale Wind Turbine Nacelle and Rotor Hub Flatcar Load 1:87 Printed in Color",
        car="a heavy-duty flatcar (one load each, or both on one long car)", era="Modern (2000-present)",
        colors="Yellow, White", ship=5.5, pack=1.25,
        tags=["ho scale load", "ho flatcar load", "wind turbine model", "turbine nacelle", "wind turbine hub",
              "wind farm diorama", "flatcar load", "model railroad load", "ho train load", "modern railroad", "1:87 scale",
              "train layout", "gift for railfan"]),
    "transformer": dict(
        ebay="HO Scale Power Transformer Load for Depressed Center Flatcar 1:87 in Color",
        car="a depressed-centre flatcar (it sits in the well)", era="Transition / Modern (1950s-present)",
        colors="Gray, Brown", ship=5.5, pack=1.25,
        tags=["ho scale load", "transformer load", "depressed flatcar", "ho flatcar load", "flatcar load",
              "model railroad load", "power plant", "substation", "heavy load", "electrical load", "ho train load",
              "1:87 scale", "gift for railfan"]),
    "linepipe": dict(
        ebay="HO Scale Coated Line Pipe Flatcar Load 1:87 Pipeline Pipe Bulkhead Flat Car",
        car="a 53 ft bulkhead flatcar, or any flatcar 42 ft and longer", era="Modern (1980s-present)",
        colors="Green, Brown", ship=5.5, pack=1.25,
        tags=["ho scale pipe load", "pipe load", "line pipe", "pipeline", "ho flatcar load", "bulkhead flatcar",
              "flatcar load", "model railroad load", "oil and gas", "ho scale pipes", "ho train load", "1:87 scale",
              "gift for railfan"]),
    "tarps": dict(
        ebay="HO Scale Tarped Flatcar Loads 3 Pack 1:87 Covered Machinery Crate Long Load",
        car="any flatcar (all three fit a 50 ft car; one each on shorter cars)", era="Any (steam to modern)",
        colors="Tan, Blue, Black, Brown", ship=5.5, pack=1.25,
        tags=["ho scale load", "tarped load", "covered load", "ho flatcar load", "flatcar load", "model railroad load",
              "machinery load", "freight load", "ho scale freight", "flat car tarp", "ho train load", "1:87 scale",
              "gift for railfan"]),
    "steel": dict(
        ebay="HO Scale Steel Loads 5 pc Coils Plate I-Beam Bundle 1:87 Flatcar Gondola Load",
        car="flatcars and gondolas (the coils also suit a coil car)", era="Transition / Modern (1950s-present)",
        colors="Silver, Gray, Rust Brown, Brown", ship=5.5, pack=1.25,
        tags=["ho scale steel", "steel coils", "steel load", "i beam load", "steel plate", "ho flatcar load",
              "gondola load", "flatcar load", "model railroad load", "steel mill", "ho train load", "1:87 scale",
              "gift for railfan"]),
    "vessel": dict(
        ebay="HO Scale Pressure Vessel Flatcar Load 1:87 Refinery Chemical Plant Tank Skid",
        car="a 60 ft flatcar", era="Transition / Modern (1950s-present)", colors="White, Black", ship=5.5, pack=1.25,
        tags=["ho scale load", "pressure vessel", "refinery load", "chemical plant", "oil refinery", "ho flatcar load",
              "flatcar load", "model railroad load", "industrial load", "heavy load", "ho train load", "1:87 scale",
              "gift for railfan"]),
    "propeller": dict(
        ebay="HO Scale Bronze Ship Propeller Flatcar Load 1:87 Shipyard Harbor Port Scene",
        car="a 40 ft flatcar, or a dockside or shipyard scene", era="Any (steam to modern)",
        colors="Bronze Gold, Brown", ship=5.5, pack=1.25,
        tags=["ho scale load", "ship propeller", "bronze propeller", "shipyard", "harbor diorama", "port scene",
              "ho flatcar load", "flatcar load", "model railroad load", "marine load", "ho train load", "1:87 scale",
              "gift for railfan"]),
}


def _minutes(t):
    """A slicer time like "2h 5m 5s" in minutes."""
    return sum(float(v) * {"d": 1440, "h": 60, "m": 1, "s": 1 / 60}[u] for v, u in re.findall(r"([\d.]+)\s*([dhms])", t))


def hm(minutes):
    return f"{int(minutes // 60)} h {int(round(minutes % 60))} m" if minutes >= 60 else f"{int(round(minutes))} m"


def per_sale(pk, man):
    """What one sale holds: [(piece name, how many, size L x W x H mm sorted, note)] from the pack's pieces (qty is
    per pack, per sale), with each piece's size from the export."""
    size = {}
    for p in man["parts"]:
        size.setdefault(re.sub(r"-\d+$", "", p["instances"][0].split("__")[-1]), sorted(p["size_mm"], reverse=True))
    return [(pc["name"].replace("-", " "), pc["qty"], size.get(pc["name"], [0, 0, 0]), pc.get("note") or "") for pc in pk["pieces"]]


def sale_lines(sale):
    return "\n".join(f"- {q} x {n} ({s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm)" for n, q, s, _ in sale)


def data(key):
    pk = PACKS[key]
    ex = EXTRA.get(key) or dict(pk["extra"], tags=pk["listing"]["tags"])
    man = json.load(open(os.path.join(OUT, key, "kit", "manifest.json")))
    runs = max(pk["per_run"], 1)
    share = {}                                         # a piece printed by the batch (batch=) counts only
    for pc in pk["pieces"]:                            # the copies one run needs
        if pc.get("batch"):
            share[pc["name"]] = min(1.0, pc["qty"] * runs / pc["batch"])
    def part_share(pl):
        names = {re.sub(r"-\d+$", "", n) for n in pl.get("parts", [])}
        return min((share.get(n, 1.0) for n in names), default=1.0) if names and names <= set(share) else 1.0
    grams = sum(((p.get("slice") or {}).get("grams") or 0.0) * part_share(p) for p in man["plates"]) / runs
    mins = sum(_minutes((p.get("slice") or {}).get("time") or "0s") * part_share(p) for p in man["plates"]) / runs
    fil = grams * WASTE / 1000 * FIL
    mat = fil + POWER * mins / 60 + ex["pack"]
    price = float(pk["listing"]["price"])
    net_e = price - FEE * (price + ex["ship"]) - ORDER - mat
    net_y = price - ETSY[0] * (price + ex["ship"]) - ETSY[1] - mat
    sizes = []
    for p in man["parts"]:
        d = sorted(p["size_mm"], reverse=True)
        sizes.append((re.sub(r"-\d+$", "", p["instances"][0].split("__")[-1]), p["qty"], d))
    sale = per_sale(pk, man)
    return dict(pk=pk, ex=ex, grams=grams, mins=mins, fil=fil, mat=mat, price=price, net_e=net_e, net_y=net_y,
                sizes=sizes, sale=sale, npieces=sum(q for _, q, _, _ in sale), nplates=len(man["plates"]))


def check(key, d):
    ex, pk = d["ex"], d["pk"]
    assert len(ex["ebay"]) <= 80, (key, len(ex["ebay"]))
    assert len(pk["listing"]["title"]) <= 140, (key, "etsy title")
    assert len(ex["tags"]) == 13 and all(len(t) <= 20 for t in ex["tags"]), (key, "tags")


def sheet(keys=None, out=None):
    """keys: only these (a batch's own sheet, written to out/listings/<out>)."""
    D = {k: data(k) for k in (keys or LOADS)}
    for k, d in D.items():
        check(k, d)
    L = ["# HO Flatcar Loads: Pricing and Listings", "",
         f"_{'All ' if not keys else ''}{len(D)} flatcar loads{' (this batch)' if keys else ''}. Updated {time.strftime('%d %B %Y').lstrip('0')}. Prices are the ones in each load's "
         "LISTING.txt; costs use the houses' sheets' assumptions, scaled to a small parcel. The loads made for the 0.2 mm "
         "nozzle print at 0.1 mm layers on the H2C; the rest at 0.2 mm._", "",
         "## The short version", "",
         "Every count in this sheet is **per sale**: what goes in the box for one buyer. Each load's section below lists "
         "every piece in it.", "",
         "| Load | Price | Your net, eBay | Your net, Etsy | Pieces per sale | Print time per sale | Filament per sale |",
         "|---|---|---|---|---|---|---|"]
    for k, d in D.items():
        L.append(f"| {d['pk']['title']} | ${d['price']:.2f} | ${d['net_e']:.2f} | ${d['net_y']:.2f} | {d['npieces']} | "
                 f"{hm(d['mins'])} | {d['grams'] * WASTE:.0f} g |")
    L += ["",
          "- **Every load prints in its colours, with no painting.** Most need no assembly; the rest glue together on "
          "pegs and flat faces (each says so below). Say \"printed in color\" in every listing; most HO loads on eBay "
          "are kits or need paint.",
          "- **List first:** the coated line pipe (the steady Etsy seller), the wind tower section and the nacelle "
          "(no HO wind tower load is on the market; list the two together and offer both at a discount), and the "
          "transformer (big castings and transformers fetch the higher prices).",
          "- **Combine shipping.** Several loads ship in one small box for about the same postage, so offer a "
          "discount on two or more and set combined shipping in eBay.",
          "- **Pieces per sale** is what one buyer gets. The print files make more than one sale's worth in a run for "
          "some loads (the last column of the costs table below), so keep the extras in stock.",
          "- **Treat these as launch prices.** No watchers after two weeks: drop 10%. Sells in days: raise the next one.",
          "",
          "## What each load costs you", "",
          "| Load | Filament per sale (with ~12% waste) | Print time per sale | Materials per sale | In each sale (L x W x H) | One print run makes |",
          "|---|---|---|---|---|---|"]
    for k, d in D.items():
        pcs = "; ".join(f"{q} x {n} {s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm" for n, q, s, _ in d["sale"])
        L.append(f"| {d['pk']['title']} | {d['grams'] * WASTE:.0f} g, ${d['fil']:.2f} | {hm(d['mins'])} | "
                 f"${d['mat']:.2f} | {pcs} | {d['pk']['per_run']} sale{'s' if d['pk']['per_run'] > 1 else ''} |")
    L += ["",
          f"Filament at ${FIL:.0f}/kg, power about ${POWER:.2f} a print hour, packing $1.25 a load ($2.50 for the "
          "wind tower's long box). eBay: 13.6% of item + shipping, plus $0.40 an order. Etsy: 6.5% transaction and "
          "3% + $0.25 payment processing on item + shipping, plus the $0.20 listing fee. Shipping charged at cost "
          "(about $5.50 USPS Ground Advantage for a small box, $8 for the wind tower).", "",
          "## eBay: category and item specifics (every load)", "",
          "**Category:** Toys & Hobbies > Model Railroads & Trains > HO Scale > **Freight Cars** (category 262302), "
          "where HO flat car loads sold on their own are listed. If the menu reads differently, type \"HO flat car load\" "
          "into the category picker and choose Freight Cars.", "",
          "| Field | Value |", "|---|---|",
          "| Brand | Your shop name (or Unbranded) |",
          "| Scale / Gauge | HO (1:87) / HO |",
          "| Type / Car Type | Flat Car Load (custom value) |",
          "| Material | Plastic (PLA) |",
          "| Railroad / Corporate Roadname | None (no railroad or maker lettering) |",
          "| Features | Printed in color, Detailed, Load only (car not included) |",
          "| Assembly Required | per load, below |",
          "| Handmade | Yes |",
          "| Country/Region of Manufacture | United States |",
          "| Modified Item / Custom Bundle | No |",
          "| Recommended Age | 14+ |",
          "| Era, Color, Number of Pieces, Item Size | per load, below |", "",
          "Don't pick plain \"Flat Car\" as the car type (a buyer filtering on it expects a car), and don't name a "
          "turbine or transformer maker or a real railroad.", "",
          "## Etsy: category and attributes", "",
          "Type \"model train\" into the Category box and pick the model train category under Toys & Games (Etsy "
          "doesn't publish its category tree, so check the suggestion it shows). Who made it: I did. What is it: "
          "A finished product. When was it made: Made to order. Material: Plastic. Colours: per load, below.", "",
          "## Before you list", "",
          "- **Photos first:** the printed load on a real HO flatcar in the main photo (most buyers want to see it "
          "on a car), then close-ups and a scale shot with an HO figure. The renders in each zip can go last, "
          "captioned \"digital render; flatcar not included\".",
          "- **Say \"load only\" in the title or first line**, as the descriptions below do.",
          ""]
    for k, d in D.items():
        pk, ex = d["pk"], d["ex"]
        pieces = "\n".join(f"  - {q} x {n}" for n, q, _, _ in d["sale"])
        sizes = "\n".join(f"- {n}{f' (each of {q})' if q > 1 else ''}: {s[0] / 25.4:.1f} x {s[1] / 25.4:.1f} x "
                          f"{s[2] / 25.4:.1f} in ({s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm)" for n, q, s, _ in d["sale"])
        npieces = d["npieces"]
        glue = bool(re.search(r"together|halves|socket|pegs? |spigot|slides onto|onto the shaft|onto its|into the",
                              " ".join(pk.get("assembly") or []).lower()))   # parts glue to each other, not just to the car
        layer = "0.1 mm" if LAYER.get(k) == 0.1 else "0.2 mm"
        L += ["---", "", f"## {pk['title']}", "",
              f"**Price:** ${d['price']:.2f}. **Suits:** {ex['car']}.", "",
              f"**In each sale ({npieces} piece{'s' if npieces > 1 else ''}):**", "",
              sale_lines(d["sale"]), "",
              "### eBay", "",
              f"- **Title** ({len(ex['ebay'])}/80): `{ex['ebay']}`",
              f"- **Item specifics for this load:** Era: {ex['era']}. Color: {ex['colors']}. Number of Pieces: {npieces}. "
              f"Assembly Required: {'Yes' if glue else 'No'}. Item size: see SIZE below.", "",
              "### Etsy", "",
              f"- **Title** ({len(pk['listing']['title'])}/140): `{pk['listing']['title']}`",
              f"- **Tags (13):** `{', '.join(ex['tags'])}`",
              f"- **Colours:** {ex['colors']}", "",
              "### Description (paste on both)", "",
              "```",
              f"{pk['title'].upper()} - HO SCALE (1:87) FLATCAR LOAD", "",
              pk["blurb"], "",
              "What's in the pack:", pieces, "",
              "Load only: the flatcar shown is not included. The load stands on its own blocking, so it sits on any deck. "
              f"It suits {ex['car']}.", "",
              "Printed in colour: every piece comes off the printer in its finished colours. No painting"
              + ("; a few pieces glue together, and the steps come with it." if glue else ", no assembly: ready to place."), "",
              "SIZE", sizes, "",
              f"HO scale (1:87). An original design, drawn and 3D printed by us in PLA at {layer} layers. Weather it "
              "with chalks or washes if you like.",
              "Not a toy: small parts, for ages 14+.",
              "```", ""]
    path = os.path.join(OUT, "listings", out or "HO_Flatcar_Loads_Pricing_and_Listings.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L))
    print(path)
    for k, d in D.items():
        print(f"  {k:12s} ${d['price']:.2f}  net eBay ${d['net_e']:.2f} Etsy ${d['net_y']:.2f}  {hm(d['mins'])}  "
              f"{d['grams'] * WASTE:.0f} g  {[(n, [round(x) for x in s]) for n, q, s in d['sizes']]}")
    return path


if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    sheet([k for k in a if not k.endswith(".md")] or None, next((k for k in a if k.endswith(".md")), None))
