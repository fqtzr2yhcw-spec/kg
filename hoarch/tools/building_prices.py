"""Every building's prices in one short list: out/listings/HO_Building_Price_List.md, and hoarch/building_prices.json, from
which the master's INDEX.txt takes them. Read from the pricing and listings sheets (tools/building_listings.py and the city
batch's sheet), so run it after those change.

usage: python3 tools/building_prices.py
"""
import json
import os
import re
import sys
import time

from _common import OUT, ROOT
from hoarch.guide import BUILDINGS, NUMBERS

SHEETS = ("HO_Buildings", "HO_City_and_Factory_Buildings", "HO_Landmark_Buildings")      # the last is a copy of hoarch/listings/Landmarks.md
STORE = os.path.join(ROOT, "hoarch", "building_prices.json")
FLOOR = 0.75                                                 # the lowest offer to take, of the price
GROUPS = ((1, 10, "Victorian houses"), (11, 20, "Main Street shops"), (21, 30, "Victorian houses, second set"), (31, 50, "Colonial houses"),
          (51, 60, "Craftsman and Western houses"), (61, 70, "Railroad and town buildings"), (71, 80, "Engine terminal, bridges and portals"),
          (81, 90, "Mansard houses"), (91, 100, "Grand houses"), (101, 114, "New layouts"), (115, 126, "City, factory and storybook buildings"),
          (127, 138, "City, railroad and landmark buildings"))


def rows():
    """{number: dict} for every building in the sheets."""
    out = {}
    for s in SHEETS:
        for line in open(os.path.join(OUT, "listings", f"{s}_Pricing_and_Listings.md")):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if line.startswith("| ") and c[0].isdigit():
                money = [int(re.sub(r"\D", "", x)) for x in c[3:7]]
                h, m = map(int, re.match(r"(\d+) h (\d+) m", c[7]).groups())
                out[int(c[0])] = dict(kit=money[0], built=money[1], net_kit=money[2], net_built=money[3], minutes=60 * h + m, style=c[2])
    return out


def main():
    R = rows()
    gone = [n for k, n in BUILDINGS if NUMBERS[k] not in R]
    if gone:
        sys.exit("no price for: " + ", ".join(gone))
    json.dump({k: dict(R[NUMBERS[k]], name=n) for k, n in BUILDINGS}, open(STORE, "w"), indent=0, sort_keys=True)
    five = lambda p: int(5 * round(p * FLOOR / 5))
    L = [f"# HO Buildings: Price List", "", f"_All {len(BUILDINGS)} buildings, {time.strftime('%d %B %Y').lstrip('0')}. Buyer pays shipping on top. "
         "\"Lowest offer\" is a quarter off, for Best Offer. \"You keep\" is after eBay fees, filament, power, paint and packing, "
         "but not your own time building and painting._", ""]
    for a, b, title in GROUPS:
        L += [f"## {title} ({a}-{b})", "", "| # | Building | Kit | Lowest offer, kit | Built & painted | Lowest offer, built | You keep, built | Print time |",
              "|---|---|---|---|---|---|---|---|"]
        for k, name in BUILDINGS:
            n = NUMBERS[k]
            if a <= n <= b:
                r = R[n]
                L.append(f"| {n} | {name} | ${r['kit']} | ${five(r['kit'])} | **${r['built']}** | ${five(r['built'])} | ${r['net_built']} | {r['minutes'] / 60:.0f} h |")
        L.append("")
    path = os.path.join(OUT, "listings", "HO_Building_Price_List.md")
    open(path, "w").write("\n".join(L))
    print(path, len(R))
    best = sorted(BUILDINGS, key=lambda kn: -R[NUMBERS[kn[0]]]["net_built"] / (R[NUMBERS[kn[0]]]["minutes"] / 60))
    for k, n in [q for q in best if R[NUMBERS[q[0]]]["built"] >= 129][:12]:
        r = R[NUMBERS[k]]
        print(f"  {n:34s} built ${r['built']} keeps ${r['net_built']} in {r['minutes'] / 60:.1f} h: ${r['net_built'] / r['minutes'] * 60:.1f}/h")


if __name__ == "__main__":
    main()
