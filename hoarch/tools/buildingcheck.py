"""Are a building's released files whole and current? For each building, in out/:

  version    one print-file zip and one P2S project, both at the version in hoarch/versions.py
  plates     every plate in the zip is the export's own, sliced with no serious warning
  package    the print notes, the build guide, the front and rear pictures and VERSION.txt are in the zip
  project    layer by layer, every object in the Bambu project has the area of the same piece on the plates
  opens      the project passes bambu/check_project.py

usage: python3 tools/buildingcheck.py [building ...] | --part 1/3     (none named: all of them)
"""
import glob
import json
import os
import re
import subprocess
import sys
import zipfile

import numpy as np

import package
from _common import OUT, ROOT
from hoarch import assembly as AS
from hoarch.bambu import _read_plate
from hoarch.guide import BUILDINGS
from hoarch.versions import version
from mastercheck import _layers, _objects, _off


def check(key):
    bad, ver, cap = [], version(key), AS.ZIPNAME.get(key, key.capitalize())
    zips = [os.path.basename(p) for p in glob.glob(os.path.join(OUT, f"{cap}_Print_Files*.zip"))]
    projs = [os.path.basename(p) for p in glob.glob(os.path.join(OUT, f"{cap}_P2S_v*.3mf"))]
    if zips != [f"{cap}_Print_Files_v{ver}.zip"] or projs != [f"{cap}_P2S_v{ver}.3mf"]:
        return [f"version: {zips} {projs}, want v{ver}"]
    kit = os.path.join(OUT, key, "kit")
    man = json.load(open(os.path.join(kit, "manifest.json")))
    bad += [f"plates: {f} {m[:120]}" for f, m in package.slice_problems(man)]
    with zipfile.ZipFile(os.path.join(OUT, zips[0])) as z:
        names = {os.path.basename(n): n for n in z.namelist()}
        if z.testzip():
            bad.append("package: the zip is damaged")
        for pl in man["plates"]:
            b = os.path.basename(pl["file"])
            if b not in names or z.read(names[b]) != open(os.path.join(kit, pl["file"]), "rb").read():
                bad.append(f"plates: {b} is missing or not the export's")
        for want in ("PRINT_NOTES.txt", "VERSION.txt", f"{cap}_hero.jpg", f"{cap}_rear.jpg"):
            if want not in names:
                bad.append(f"package: no {want}")
        if not any(n.endswith("Build_Guide.pdf") for n in names):
            bad.append("package: no build guide")
        if "VERSION.txt" in names and f"version {ver}" not in z.read(names["VERSION.txt"]).decode().split("\n")[0]:
            bad.append("version: VERSION.txt says otherwise")
    pieces = []
    for pl in man["plates"]:
        for name, v, t in _read_plate(os.path.join(kit, pl["file"])):
            tri = v[t] - np.array([0, 0, v[:, 2].min()])
            top = tri[:, :, 2].max()
            zs = np.arange(1, max(2, int(top / 0.2))) * 0.2 + 0.0137
            zs = zs[::len(zs) // 80 + 1]
            pieces.append((name, top, zs, _layers(tri, zs)))
    n = 0
    with zipfile.ZipFile(os.path.join(OUT, projs[0])) as z:
        for soup in _objects(z):
            n += 1
            top = soup[:, :, 2].max()
            offs = []
            for name, h, zs, a in pieces:
                if abs(h - top) < 0.02:
                    got = _layers(soup, zs)
                    offs.append((np.abs(got - a).sum(), name, _off(a, got)))
                    if offs[-1][2] is None:
                        break
            if not offs or min(offs)[2]:
                bad.append(f"project: an object {top:.1f} mm high matches no piece" + (f" ({min(offs)[1]}: {min(offs)[2]})" if offs else ""))
    if n != len(pieces):
        bad.append(f"project: {n} objects, the plates have {len(pieces)}")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "bambu", "check_project.py"), os.path.join(OUT, projs[0])], capture_output=True, text=True)
    if not re.search(r"; OK", r.stdout):
        bad.append("opens: " + (r.stdout + r.stderr).strip()[-200:])
    return bad


def main(keys):
    n = 0
    for k in keys:
        try:
            bad = check(k)
        except Exception as e:                                                    # a file that can't be read is a finding too
            bad = [f"{type(e).__name__}: {e}"]
        n += bool(bad)
        for b in bad:
            print(f"{k:14s} {b}", flush=True)
    print(f"checked: {len(keys)}; to fix: {n}")
    return n > 0


if __name__ == "__main__":
    args = sys.argv[1:]
    keys = [k for k, _ in BUILDINGS]
    if args[:1] == ["--part"]:
        i, m = map(int, args[1].split("/"))
        args = keys[i - 1::m]
    sys.exit(main(args or keys))
