"""Pieces that run into each other in a load's assembled scene, and anything wider than the stand-in car's deck.

usage: python3 tools/scenecheck.py <module> <scene key>        e.g. flatloads10b dozer
(overlaps under about 0.2 mm3 are pieces resting on each other)"""
import importlib
import sys

from hoarch import flatloads as F

module, key = sys.argv[1:3]
scene = importlib.import_module("hoarch." + module).SCENES[key]()
zd = F.deck()
own = [(c, p) for c, l in scene.items() for p in l if hasattr(p, "volume") and p.bounding_box()[2] >= zd - 0.3 and p.bounding_box()[5] > zd + 0.5]
for c, p in own:
    if p.bounding_box()[2] < zd - 0.01:
        print(f"  sunk {zd - p.bounding_box()[2]:.2f} into the deck: {c}")
print(key, len(own), "solids on the deck")


def name(c, p):
    b = p.bounding_box()
    return f"{c}[x {b[0]:.0f}..{b[3]:.0f} y {b[1]:.1f}..{b[4]:.1f} z {b[2] - zd:.1f}..{b[5] - zd:.1f}]"


for i, a in enumerate(own):
    b = a[1].bounding_box()
    if max(-b[1], b[4]) > 16.8:
        print("  past the deck", name(*a))
    for o in own[:i]:
        v = (a[1] ^ o[1]).volume()
        if v > 0.05:
            print(f"  overlap {v:8.2f} {name(*a)} | {name(*o)}")
