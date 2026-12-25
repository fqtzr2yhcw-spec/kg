"""Quick test of pack pieces while they are being drawn (0.2 mm nozzle, 0.10 mm layers): one solid, size, area on the
plate, floating patches and overhangs over about 65 degrees, by layer.

usage: python3 tools/piecetest.py <module> <function> ...      e.g. scenes2 fountain bench"""
import sys, importlib, time
import _common  # noqa: F401  (puts the project on the path)
from hoarch.lint import floating, overhangs
m = importlib.import_module("hoarch." + sys.argv[1])
for n in sys.argv[2:]:
    t = time.time()
    s = getattr(m, n)()
    b = [round(v, 1) for v in s.bounding_box()]
    fl = floating(s, 0.1, 0.02)
    ov = overhangs(s, 0.1, 0.22, 0.4)
    print(f"{n:16s} solids {len(s.decompose())} vol {s.volume():7.0f} tri {s.num_tri():6d} bb {b} foot {s.slice(0.05).area():.0f}  {time.time()-t:.1f}s")
    print("   float", len(fl), fl[:5]); print("   hang", ov["area"], ov["spots"][:5])
