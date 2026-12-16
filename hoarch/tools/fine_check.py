"""Quick check of the fine-detail series' pieces: one solid each, size, the strength audit's flags and
floating regions (tools/strength_audit.py, tools/floatcheck.py), piece by piece.

usage: python3 tools/fine_check.py <key|subject> ...
"""
import sys
import time

import _common  # noqa: F401
from hoarch.packs import PACKS
from hoarch.lint import floating
from strength_audit import audit, flagged


def keys_of(args):
    out = []
    for a in args:
        if a in PACKS:
            out.append(a)
        else:
            out += [k for k, p in PACKS.items() if p.get("subject") == a]
    return out


def main(args):
    bad = 0
    for k in keys_of(args):
        for pc in PACKS[k]["pieces"]:
            t = time.time()
            m = pc["fn"]()
            parts = [c for c in m.decompose() if abs(c.volume()) > 0.05]
            b = m.bounding_box()
            fl = floating(m, 0.1)
            a = audit(m, 0.1, 0.2)
            why = flagged(a)
            msg = []
            if len(parts) != 1:
                msg.append(f"{len(parts)} BODIES")
            if fl:
                msg.append(f"{len(fl)} FLOATING e.g. " + "; ".join(f"z={z} {ar}mm2 {bb}" for z, ar, bb in fl[:3]))
            if why:
                msg.append(f"WEAK {why}")
            if b[3] - b[0] > 250 or b[4] - b[1] > 250:
                msg.append("TOO BIG")
            bad += bool(msg)
            print(f"{'!!' if msg else 'ok'} {k:14s} {pc['name']:24s} {b[3]-b[0]:6.1f} x {b[4]-b[1]:5.1f} x {b[5]-b[2]:5.1f}  "
                  f"vol {m.volume():8.0f}  {time.time()-t:4.1f}s  " + " | ".join(msg), flush=True)
    print("pieces with problems:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
