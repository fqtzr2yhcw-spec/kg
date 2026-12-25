"""A flatcar load's scene before it is registered, on its car, to look at while it is being drawn.

usage: python3 tools/loadlook.py out.png <module> <scene key> az,el,lens,margin[,dx,dy,dz] [WxH]      e.g. flatloads9b christmas -20,14,60,0.95"""
import sys, importlib, json, os, subprocess
import _common  # noqa: F401
import numpy as np
from hoarch.core import mesh_arrays
from hoarch.packs import SPOOL, FINISH
from hoarch import flatloads as F
out, mod, key, view = sys.argv[1:5]
res = sys.argv[5] if len(sys.argv) > 5 else "1400x800"
cam = [float(q) for q in view.split(",")]
data = {}
for mat, ms in importlib.import_module("hoarch." + mod).SCENES[key]().items():
    vs, fs, o = [], [], 0
    for m in ms:
        if m.is_empty():
            continue
        v, f = mesh_arrays(m)
        vs.append(v); fs.append(f + o); o += len(v)
    data[mat + "__v"] = np.concatenate(vs).astype(np.float32)
    data[mat + "__f"] = np.concatenate(fs).astype(np.int32)
d = out + ".d"
os.makedirs(d, exist_ok=True)
np.savez(d + "/s.npz", **data)
mats = {n.replace(" ", "_").lower(): [h, *FINISH.get(n, (0.75, 0.0))] for n, h in SPOOL.items()}
mats.update(F.CAR_COLOURS)
json.dump({"materials": mats, "views": {"v": cam[:4] + [(cam[4:] + [0.0] * 3)[:3]]}}, open(d + "/p.json", "w"))
r = subprocess.run([sys.executable, "-m", "hoarch.render", "--npz", d + "/s.npz", "--palette", d + "/p.json", "--views", "v", "--samples", "24", "--res", res, "--out", d], capture_output=True, text=True)
print(r.stderr[-600:] if r.returncode else "ok")
if not r.returncode:
    os.replace(d + "/v.png", out)
