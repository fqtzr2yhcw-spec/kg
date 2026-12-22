"""Are the released files the latest? For every scenery pack and flatcar load, the current print-file zip and
Bambu Studio project are compared with the project's code as it stands:

  version    one zip and one project in out/, both carrying the version in hoarch/versions.py
  models     every part's STL in the zip has the size and volume of the piece the code exports today
  shape      layer by layer, every STL and every object in the Bambu project has the area of the piece as
             modelled (its flat faces nudged off the slicing planes, which the export does on purpose). The
             export once bent nearly flat faces: the wood tie bundles lost up to 12 % of a layer (December 2026)
  listing    LISTING.txt says what the pack's entry says now (title, price, blurb, pieces, tags)
  readme     README.txt says what it would say now
  opens      the Bambu project passes bambu/check_project.py

Anything it lists needs `python3 -m hoarch.packs <pack> export` before it goes in a master zip.

usage: python3 tools/mastercheck.py [pack ...]     (no packs: all of them)
"""
import glob
import json
import os
import re
import subprocess
import sys
import zipfile

import numpy as np

from _common import OUT
from hoarch import packs as P
from hoarch.core import mesh_arrays
from hoarch.kit import ground
from hoarch.loadnames import LAYER
from hoarch.versions import version

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _measure(tri):
    """Sorted size and volume of a triangle soup (n, 3, 3)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    size = tri.reshape(-1, 3).max(0) - tri.reshape(-1, 3).min(0)
    return np.r_[np.sort(size), float(np.einsum("ij,ij->i", a, n).sum()) / 6]


def _stl(raw):
    n = int(np.frombuffer(raw[80:84], "<u4")[0])
    d = np.frombuffer(raw[84:84 + 50 * n], np.dtype([("f", "<f4", (4, 3)), ("a", "<u2")]))
    return d["f"][:, 1:].astype(float)


def _layers(tri, zs):
    """Area of a triangle soup's section at each height. Each cut segment runs from the edge going down through the
    plane to the edge going up, so the order of the corners alone gives its direction (slivers can't upset it)."""
    out, lo, hi = np.zeros(len(zs)), tri[:, :, 2].min(1), tri[:, :, 2].max(1)
    for i, z in enumerate(zs):
        t = tri[(lo <= z) & (hi > z)]
        up, ends = t[:, :, 2] > z, np.zeros((2, len(t), 2))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            for k, cross in enumerate((up[:, a] & ~up[:, b], ~up[:, a] & up[:, b])):
                j = np.flatnonzero(cross)
                f = (z - t[j, a, 2]) / (t[j, b, 2] - t[j, a, 2])
                ends[k, j] = t[j, a, :2] + f[:, None] * (t[j, b, :2] - t[j, a, :2])
        p, q = ends
        out[i] = (p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() / 2
    return out


def _off(want, got):
    """The worst layer, if any is off by more than 0.25 mm2 and 0.2 %."""
    d = np.abs(got - want)
    over = d > np.maximum(0.25, 0.002 * want)
    i = int(np.argmax(np.where(over, d, 0)))
    return f"{over.sum()} of {len(want)} layers off, the worst {want[i]:.1f} -> {got[i]:.1f} mm2" if over.any() else None


def _modelled(part, layer):
    """The piece in its print pose as modelled, its points nudged as kit.unmid does but never re-read as a solid."""
    s = part.solid.transform(part.P)
    b = s.bounding_box()
    s = s.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])
    v, f = mesh_arrays(s if part.change else ground(s))
    ph = (v[:, 2] - layer / 2) / layer
    v[np.abs(ph - np.round(ph)) * layer < 0.012, 2] += 0.3 * layer
    return v[f]


def _objects(z):
    """Every object in a Bambu project as one triangle soup standing on z = 0."""
    model = z.read("3D/3dmodel.model").decode()
    for comps in re.findall(r"<object id=\"\d+\"[^>]*>\s*<components>(.*?)</components>", model, re.S):
        soup = []
        for f, mid, tr in re.findall(r'<component p:path="/([^"]+)" objectid="(\d+)"[^>]*?transform="([^"]+)"', comps):
            blk = re.search(r'<object id="%s"[^>]*>(.*?)</object>' % mid, z.read(f).decode(), re.S).group(1)
            p = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', blk), float)
            t = np.array(re.findall(r'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"', blk), int)
            soup.append(p[t] + np.array([float(q) for q in tr.split()][9:12]))
        soup = np.concatenate(soup)
        yield soup - np.array([0.0, 0.0, soup[:, :, 2].min()])


def check(key):
    pk, bad = P.PACKS[key], []
    ver, stem = version(key), pk["zipname"]
    zips = glob.glob(os.path.join(OUT, f"{stem}_Print_Files*.zip"))
    projs = [p for m in ("P2S", "H2C") for p in glob.glob(os.path.join(OUT, f"{stem}_{m}_v*.3mf"))]
    if [os.path.basename(p) for p in zips] != [f"{stem}_Print_Files_v{ver}.zip"]:
        return [f"version: zips {[os.path.basename(p) for p in zips]}, want v{ver}"]
    if len(projs) != 1 or not projs[0].endswith(f"_v{ver}.3mf"):
        return [f"version: projects {[os.path.basename(p) for p in projs]}, want v{ver}"]
    man = json.load(open(os.path.join(OUT, key, "kit", "manifest.json")))
    now, qty, want = {}, {}, {}
    lay = LAYER.get(key, 0.2)
    for fname, members in P.build(key).unique(lay):              # just as the export makes them
        v, f = mesh_arrays(members[0][1])
        now[fname], qty[fname] = _measure(v.astype("<f4").astype(float)[f]), len(members)
        t = _modelled(members[0][0], lay)
        zs = np.arange(1, int(t[:, :, 2].max() / lay)) * lay + 0.0137         # just off the layers' edges, where no face lies
        want[fname] = (zs, _layers(t, zs))
    if qty != {os.path.basename(p["file"])[:-4]: p["qty"] for p in man["parts"]}:
        bad.append("models: the pieces or how many of each on the plates have changed")
    with zipfile.ZipFile(zips[0]) as z:
        names = z.namelist()
        read = lambda n: z.read(f"{stem}/{n}").decode()
        if f"version {ver}" not in read("VERSION.txt").split("\n")[0]:
            bad.append("version: VERSION.txt " + read("VERSION.txt").split("\n")[0])
        raw = {os.path.basename(n)[:-4]: _stl(z.read(n)) for n in names if n.endswith(".stl")}
        stl = {n: _measure(t) for n, t in raw.items()}
        for n in sorted(set(stl) ^ set(now)):
            bad.append(f"models: {n} is only in the {'zip' if n in stl else 'code'}")
        for n in sorted(set(stl) & set(now)):
            d = np.abs(stl[n] - now[n]) / np.maximum(np.abs(now[n]), 1.0)
            if d.max() > 5e-4:
                bad.append(f"models: {n} differs, zip {np.round(stl[n], 2).tolist()} code {np.round(now[n], 2).tolist()}")
            o = _off(want[n][1], _layers(raw[n], want[n][0]))
            if o:
                bad.append(f"shape: {n} in the zip, {o}")
        for name, text in (("LISTING.txt", P.listing_text(key, man)), ("README.txt", P.readme(key, man))):
            if read(name) != text:
                a, b = read(name).split("\n"), text.split("\n")
                i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) - 1)
                bad.append(f"{name[:-4].lower()}: line {i + 1}, zip {a[i][:150]!r} now {b[i][:150]!r}")
        for v in ("hero", "rear"):
            if f"{stem}/renders/{v}.jpg" not in names:
                bad.append(f"renders: no {v}.jpg")
    with zipfile.ZipFile(projs[0]) as z:
        for soup in _objects(z):
            near = [(n, zs, a) for n, (zs, a) in want.items() if abs(soup[:, :, 2].max() - zs[-1]) < 2 * lay + 0.15]
            offs = [(np.abs(got - a).sum(), n, _off(a, got)) for n, zs, a in near for got in [_layers(soup, zs)]]
            if not offs:
                bad.append(f"project: an object {soup[:, :, 2].max():.1f} mm high matches no piece")
            elif min(offs)[2]:
                bad.append(f"shape: {min(offs)[1]} in the project, {min(offs)[2]}")
    r = subprocess.run([sys.executable, os.path.join(HERE, "bambu", "check_project.py"), projs[0]], capture_output=True, text=True)
    if "OK" not in r.stdout:
        bad.append("opens: " + (r.stdout + r.stderr).strip()[-200:])
    return bad


def main(keys):
    stale = 0
    for k in keys:
        try:
            bad = check(k)
        except Exception as e:                                                    # a file that can't be read is a finding too
            bad = [f"{type(e).__name__}: {e}"]
        stale += bool(bad)
        for b in bad:
            print(f"{k:14s} {b}", flush=True)
    print(f"checked: {len(keys)}; not the latest: {stale}")
    return stale > 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--part"]:                                                    # --part 1/4: every fourth pack, to run side by side
        i, n = map(int, args[1].split("/"))
        args = list(P.PACKS)[i - 1::n]
    sys.exit(main(args or list(P.PACKS)))
