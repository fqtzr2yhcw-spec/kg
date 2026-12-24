"""Pack pieces in a row, close up, in their colours, to look at while they are being drawn.

usage: python3 tools/piecelook.py out.png <module> az,el[,lens] fn:Colour[:height:Colour_2][:stand][:rz90] ...
e.g.   python3 tools/piecelook.py out/look.png scenes2 -25,18 fountain:Turquoise:WATER_Z:Bone_White bench:White:stand
(height: a number or a name in the module; stand: it prints on its back; rz: turned that many degrees)"""
import sys, importlib, json, os, subprocess
import _common
import numpy as np
from hoarch.core import mesh_arrays
from hoarch.packs import SPOOL, FINISH
from hoarch import flatloads as F
from hoarch.scenes2 import show_at
out, mod, view = sys.argv[1:4]
m = importlib.import_module("hoarch." + mod)
v = [float(q) for q in view.split(",")]
s, x = {}, 0.0
for spec in sys.argv[4:]:
    p = spec.split(":"); stand = "stand" in p; p = [q for q in p if q != "stand"]
    rz = [float(q[2:]) for q in p if q.startswith("rz")]; p = [q for q in p if not q.startswith("rz")]; rz = rz[0] if rz else 0
    sol = getattr(m, p[0])()
    ch = (float(getattr(m, p[2]) if not p[2].replace('.', '').isdigit() else p[2]), p[3].replace("_", " ")) if len(p) > 2 else None
    q = sol.rotate([90, 0, 0]) if stand else sol
    b = q.rotate([0, 0, rz]).bounding_box()
    show_at(s, sol, p[1].replace("_", " "), ch, x - b[0], -b[1], -b[2] if stand else 0, rz, stand=stand)
    x += b[3] - b[0] + 3
data = {}
for mat, ms in s.items():
    vs, fs, o = [], [], 0
    for q in ms:
        if q.is_empty(): continue
        a, f = mesh_arrays(q); vs.append(a); fs.append(f + o); o += len(a)
    if vs:
        data[mat + "__v"] = np.concatenate(vs).astype(np.float32); data[mat + "__f"] = np.concatenate(fs).astype(np.int32)
d = out + ".d"; os.makedirs(d, exist_ok=True)
np.savez_compressed(d + "/x.npz", **data)
mats = {n.replace(" ", "_").lower(): [h, *FINISH.get(n, (0.75, 0.0))] for n, h in SPOOL.items()}; mats.update(F.CAR_COLOURS); mats.update(getattr(m, "STANDINS", {}))
json.dump({"materials": mats, "views": {"v": [v[0], v[1], v[2] if len(v) > 2 else 70, 0.95, [0, 0, 0]]}}, open(d + "/p.json", "w"))
r = subprocess.run([sys.executable, "-m", "hoarch.render", "--npz", d + "/x.npz", "--palette", d + "/p.json", "--views", "v", "--samples", "24", "--res", "1500x900", "--out", d], cwd=_common.ROOT, capture_output=True, text=True)
if r.returncode: print(r.stdout[-1500:], r.stderr[-1500:])
os.replace(d + "/v.png", out)
