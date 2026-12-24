"""The master zip of every scenery pack and flatcar load (everything in hoarch/packs.py, none of the
buildings): each one's current print-file zip and Bambu Studio project, both pricing and listings sheets,
and an INDEX.txt. The flatcar loads are in two folders, by nozzle. Run tools/mastercheck.py first (every file is
the latest), then the two listings tools. An older master in out/ is removed: one current master is kept.

usage: python3 tools/bundle_packs.py            (everything)
       python3 tools/bundle_packs.py --scenes   (only the fine-detail scenery scenes, SCENERY_BATCH2.md, with the scenery sheet)
"""
import glob
import os
import re
import sys
import time
import zipfile

from _common import OUT
from hoarch.loadnames import FINE, NOZZLE
from hoarch.packs import PACKS
from hoarch.versions import version


SHEETS = [os.path.join(OUT, "listings", f"HO_{x}_Pricing_and_Listings.md") for x in ("Flatcar_Loads", "Scenery_Packs")]


def current(pattern):
    """The newest versioned file matching ``pattern`` (..._v1.2.zip beats ..._v1.10.zip correctly)."""
    def key(p):
        m = re.search(r"_v(\d+)\.(\d+)\.", os.path.basename(p))
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    hits = glob.glob(os.path.join(OUT, pattern))
    return max(hits, key=key) if hits else None


def bundle(scenes=False):
    name = f"{'HO_Fine_Detail_Scenery_Scenes' if scenes else 'HO_Master_Scenery_and_Flatcar_Loads'}_{time.strftime('%Y-%m-%d')}.zip"
    sheets = [os.path.join(OUT, "listings", "HO_Fine_Detail_Scenery_Scenes_Pricing_and_Listings.md")] if scenes else SHEETS
    top = name[:-4]
    path = os.path.join(OUT, name)
    groups = (("Scenery_Packs_0.4mm_Nozzle", [k for k in PACKS if PACKS[k].get("kind") != "flatcar load" and k not in NOZZLE], "P2S, 0.4 mm nozzle"),
              ("Scenery_Packs_0.2mm_Fine_Detail", [k for k in PACKS if PACKS[k].get("kind") != "flatcar load" and k in NOZZLE], "H2C, 0.2 mm nozzle"),
              ("Flatcar_Loads_0.4mm_Nozzle", [k for k in PACKS if PACKS[k].get("kind") == "flatcar load" and k not in FINE], "P2S, 0.4 mm nozzle"),
              ("Flatcar_Loads_0.2mm_Fine_Detail", [k for k in PACKS if k in FINE], "H2C, 0.2 mm nozzle"))
    if scenes:
        groups = groups[1:2]
    index = [top.replace("_", " "), "",
             f"The latest version of {'the fine-detail scenery scenes' if scenes else 'every scenery pack and flatcar load'}. Each has its print-file zip (plates, README with",
             "the print notes, LISTING, VERSION history, renders) and its Bambu Studio project.",
             "It goes beside the master zip of the other packs and loads." if scenes else "It replaces every earlier combined zip.", "",
             "Prices, titles, tags, item specifics and descriptions, with what goes in each sale:"]
    index += [f"  {os.path.basename(f)}" for f in sheets] + [""]
    missing, n = [], 0
    with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_STORED) as z:   # (the zips inside are compressed already)
        for folder, keys, printer in groups:
            index += [f"{folder.replace('_', ' ')} ({len(keys)}): Bambu projects for the {printer}", ""]
            for key in sorted(keys, key=lambda k: PACKS[k]["title"]):
                pk = PACKS[key]
                files = [current(f"{pk['zipname']}_Print_Files_v*.zip"),
                         current(f"{pk['zipname']}_{'H2C' if key in NOZZLE else 'P2S'}_v*.3mf")]
                if not all(f and f"_v{version(key)}." in f for f in files):
                    missing.append(key)
                    continue
                for f in files:
                    z.write(f, f"{top}/{folder}/{os.path.basename(f)}")
                n += 1
                index.append(f"  {pk['title']:<44s} v{version(key):<5s} ${pk['listing']['price']:<6s} {pk['zipname']}")
            index.append("")
        for f in sheets:
            z.write(f, f"{top}/{os.path.basename(f)}")
        z.writestr(f"{top}/INDEX.txt", "\n".join(index) + "\n")
    if missing:
        os.remove(path + ".part")
        sys.exit("no current files for (export them first): " + ", ".join(missing))
    os.replace(path + ".part", path)
    for f in glob.glob(os.path.join(OUT, "HO_Fine_Detail_Scenery_Scenes_*.zip")) if scenes else glob.glob(os.path.join(OUT, "HO_Master_*.zip")) + glob.glob(os.path.join(OUT, "HO_Scenery_Packs_and_Flatcar_Loads_*.zip")):
        if f != path:
            os.remove(f)
    print(path, f"{os.path.getsize(path) / 1e6:.1f} MB, {n} packs and loads")
    return path


if __name__ == "__main__":
    bundle("--scenes" in sys.argv[1:])
