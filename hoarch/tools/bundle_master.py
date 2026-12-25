"""The whole collection as a master: every building, scenery pack and flatcar load at its current version, with the
three pricing and listings sheets and an INDEX.txt. It is far over the 400 MB that can be sent in one file, so it is
written as numbered zips, each under LIMIT, that all unzip into one folder, HO_Master_<date>:

  Part 1     INDEX.txt, the sheets, the scenery packs and the flatcar loads
  Part 2 on  the buildings, in number order, in folders by series

Every zip opens by itself. Older masters in out/ are removed. Run tools/mastercheck.py and tools/buildingcheck.py first.
What the master held, and at which versions, is written to hoarch/master.json.

With --add only what is new or changed since that master is written, as HO_Master_<its date>_Add-on_<n>of<m> zips that
unzip into the same folder: for when the master's older files aren't on this machine. Their INDEX.txt covers the whole
collection and lists the old files to delete. master.json stays as it is, so the next add-on replaces this one.

usage: python3 tools/bundle_master.py [--add]
"""
import glob
import json
import os
import sys
import time
import zipfile

from _common import OUT
from bundle_packs import current
from hoarch import assembly as AS
from hoarch.guide import BUILDINGS, NUMBERS
from hoarch.loadnames import FINE, NOZZLE
from hoarch.packs import PACKS
from hoarch.versions import version

LIMIT = 390 * 2 ** 20
SHEETS = [os.path.join(OUT, "listings", f"HO_{x}.md") for x in ("Building_Price_List", "Buildings_Pricing_and_Listings", "City_and_Factory_Buildings_Pricing_and_Listings",
                                                                       "Flatcar_Loads_Pricing_and_Listings", "Attractions_Loads_Pricing_and_Listings", "Heavy_Equipment_Loads_Pricing_and_Listings", "Railroad_Freight_Loads_Pricing_and_Listings", "Scenery_Packs_Pricing_and_Listings")]
PRICES = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hoarch", "building_prices.json")))
HELD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hoarch", "master.json")
SERIES = ((1, 10, "Houses"), (11, 20, "Main_Street"), (21, 30, "Houses"), (31, 50, "Colonials"), (51, 60, "Craftsman"),
          (61, 70, "Railroad_and_Town"), (71, 80, "Engine_Terminal"), (81, 90, "Mansards"), (91, 100, "Grand_Houses"), (101, 114, "New_Layouts"), (115, 126, "City_and_Factory"))


def files(stem, ver, machine):
    """The current zip and project, or None if either isn't at ``ver``."""
    got = [current(f"{stem}_Print_Files_v*.zip"), current(f"{stem}_{machine}_v*.3mf")]
    return got if all(f and f"_v{ver}." in f for f in got) else None


def main(add=False):
    held = json.load(open(HELD)) if add else {"date": time.strftime("%Y-%m-%d"), "buildings": {}, "packs": {}}
    top = f"HO_Master_{held['date']}"
    missing, index, old, fresh = [], [], [], 0
    packs = []                                                                   # [(path in the master, file)]
    for folder, keys, printer in (
            ("Scenery_Packs_0.4mm_Nozzle", [k for k in PACKS if PACKS[k].get("kind") != "flatcar load" and k not in NOZZLE], "P2S, 0.4 mm nozzle"),
            ("Scenery_Packs_0.2mm_Fine_Detail", [k for k in PACKS if PACKS[k].get("kind") != "flatcar load" and k in NOZZLE], "H2C, 0.2 mm nozzle"),
            ("Flatcar_Loads_0.4mm_Nozzle", [k for k in PACKS if PACKS[k].get("kind") == "flatcar load" and k not in FINE], "P2S, 0.4 mm nozzle"),
            ("Flatcar_Loads_0.2mm_Fine_Detail", [k for k in PACKS if k in FINE], "H2C, 0.2 mm nozzle")):
        index += ["", f"{folder.replace('_', ' ')} ({len(keys)}){'' if add else ', Part 1'}. Bambu projects: {printer}", ""]
        for k in sorted(keys, key=lambda k: PACKS[k]["title"]):
            line = f"  {PACKS[k]['title']:<46s} v{version(k):<5s} ${PACKS[k]['listing']['price']}"
            was = held["packs"].get(k)
            if was == version(k):
                index.append(line)
                continue
            fresh += 1
            m = "H2C" if k in NOZZLE else "P2S"
            if was:
                old += [f"{folder}/{PACKS[k]['zipname']}_Print_Files_v{was}.zip", f"{folder}/{PACKS[k]['zipname']}_{m}_v{was}.3mf"]
            got = files(PACKS[k]["zipname"], version(k), m)
            if not got:
                missing.append(k)
                continue
            packs += [(f"{folder}/{os.path.basename(f)}", f) for f in got]
            index.append(line + (("  updated" if was else "  new") if add else ""))
    parts, size = [packs], [0]
    houses = ["", f"Buildings ({len(BUILDINGS)}). Bambu projects: P2S, 0.4 mm nozzle", ""]
    parts.append([])
    size.append(0)
    for k, name in BUILDINGS:
        n = NUMBERS[k]
        a, b, series = next(s for s in SERIES if s[0] <= n <= s[1])
        stem = AS.ZIPNAME.get(k, k.capitalize())
        folder = f"Buildings/{a:03d}-{b:03d}_{series}/{n:03d}_{stem}"
        pr = PRICES[k]
        line = f"  {n:>3d}  {name:<42s} v{version(k):<5s} kit ${pr['kit']:<4d} built ${pr['built']:<4d} "
        was = held["buildings"].get(k)
        if was == version(k):
            houses.append(line.rstrip())
            continue
        fresh += 1
        if was:
            old += [f"{folder}/{stem}_Print_Files_v{was}.zip", f"{folder}/{stem}_P2S_v{was}.3mf"]
        got = files(stem, version(k), "P2S")
        if not got:
            missing.append(k)
            continue
        s = sum(os.path.getsize(f) for f in got)
        if size[-1] + s > LIMIT:
            parts.append([])
            size.append(0)
        size[-1] += s
        parts[-1] += [(f"{folder}/{os.path.basename(f)}", f) for f in got]
        houses.append(line + (("updated" if was else "new") if add else f"Part {len(parts)}"))
    if missing:
        sys.exit("no current files for (export or release them first): " + ", ".join(missing))
    if add:
        how = [f"This is the {top.replace('_', ' ')} with its add-on: {fresh} items are new or updated since, and are marked below.",
               f"Unzip the add-on where you unzipped the master. It fills the same folder, {top}; say yes to replacing",
               "INDEX.txt and the listing sheets."]
        how += ["", "Delete these older versions:"] + [f"  {f}" for f in old] if old else []
    else:
        how = ["It replaces every earlier combined zip.", "",
               f"The master comes as {len(parts)} zips, because one file can't be over 400 MB. Unzip them all in the same place: they fill one folder, {top}."]
    head = [top.replace("_", " "), "", f"{len(BUILDINGS)} buildings, {sum(PACKS[k].get('kind') != 'flatcar load' for k in PACKS)} scenery packs and "
            f"{sum(PACKS[k].get('kind') == 'flatcar load' for k in PACKS)} flatcar loads, each at its latest version."] + how + ["",
            "Each building, pack and load has its print-file zip (plates, notes, listing or build guide, pictures, version history)",
            "and its Bambu Studio project.", "", "Prices, titles, tags and descriptions:"] + [f"  {os.path.basename(f)}" for f in SHEETS]
    text = "\n".join(head + houses + index) + "\n"
    made = []
    for i, entries in enumerate(parts, 1):
        path = os.path.join(OUT, f"{top}_{'Add-on_' if add else 'Part'}{i}of{len(parts)}_{'Scenery_and_Loads' if i == 1 else 'Buildings'}.zip")
        with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_STORED) as z:       # (the files inside are compressed already)
            if i == 1:
                z.writestr(f"{top}/INDEX.txt", text)
                for f in SHEETS:
                    z.write(f, f"{top}/{os.path.basename(f)}", zipfile.ZIP_DEFLATED)
            for name, f in entries:
                z.write(f, f"{top}/{name}")
        os.replace(path + ".part", path)
        made.append(path)
        print(f"{os.path.basename(path)}  {os.path.getsize(path) / 2 ** 20:.0f} MiB  {len(entries)} files")
    for f in glob.glob(os.path.join(OUT, "HO_Master_*_Add-on_*.zip" if add else "HO_Master_*.zip")):
        if f not in made:
            os.remove(f)
    if not add:
        json.dump({"date": held["date"], "buildings": {k: version(k) for k, _ in BUILDINGS}, "packs": {k: version(k) for k in PACKS}},
                  open(HELD, "w"), indent=0, sort_keys=True)
    return made


if __name__ == "__main__":
    main("--add" in sys.argv[1:])
