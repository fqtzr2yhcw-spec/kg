"""Pack entries for the second batch of scenery packs (SCENERY_BATCH2.md): the garden, the camp, the pumpkin patch and
the backyard (geometry in hoarch.scenes2 and scenes2d). hoarch.packs2b and packs2c hold the rest. All are made for the
0.2 mm nozzle; hoarch.packs merges them in. Generic hardware only: no maker's, shop's or railroad's names or marks."""
from . import scenes2 as G
from .loadnames import SCENE_ZIPNAMES
from .loads2 import _p

TAIL = ["ho scale scenery", "ho scale details", "model train gift", "1:87 scale"]      # four of every pack's 13 tags
NOTE = " Printed in its colours with a 0.2 mm nozzle: nothing to paint."


def scene_pack(key, title, per_run, blurb, pieces, price, title_listing, tags, extra, scene, standins, assembly=None, **more):
    """One pack. ``pieces`` are _p(...) entries (quantities per sale); ``extra``: ebay (title, 80 at most), colors, era;
    ``scene``: the render's layout, {material: [solids]}; ``standins``: colours of what is shown but not sold."""
    assert len(tags) == 13 and len(set(tags)) == 13 and all(len(t) <= 20 for t in tags), (key, len(tags), [t for t in tags if len(t) > 20])
    assert len(extra["ebay"]) <= 80 and len(title_listing) <= 140, (key, len(extra["ebay"]), len(title_listing))
    d = dict(title=title, zipname=SCENE_ZIPNAMES[key], per_run=per_run, blurb=blurb + NOTE, pieces=pieces, scene=scene, standins=standins,
             listing=dict(price=price, title=title_listing, tags=tags), extra=extra,
             shown="The ground and anything else in the pictures that the list above does not name is not included.", **more)
    if assembly:
        d["assembly"] = assembly
    return key, d


PACKS = dict([
    scene_pack("garden", "Victorian Garden", 1,
               "A formal Victorian garden for the big house on the hill, or the town park. A three-tier fountain stands in its "
               "quatrefoil pool of blue water, gadrooned bowls over scrolled brackets, an artichoke on top. Round it go two "
               "draped statues on panelled pedestals, a pair of lions lying on their plinths, four cast urns heaped with "
               "geraniums and ferns, four clipped topiaries in orangery tubs (two spirals, two double balls), four fern-back "
               "iron settees, a lattice arbor under a rambler rose, a sundial, a bird bath with its birds, and eight lengths "
               "of clipped box hedge to lay out the beds.",
               [_p("Fountain", G.fountain, "Turquoise", 1, (G.WATER_Z, "Bone White"), "the water turquoise, the stone bone white"),
                _p("Statue-Flora", G.statue_flora, "Bone White", 1),
                _p("Statue-water-bearer", G.statue_bearer, "Bone White", 1),
                _p("Lion", G.lion, "Bone White", 2),
                _p("Sundial", G.sundial, "Bone White", 1),
                _p("Bird-bath", G.birdbath, "Bone White", 1),
                _p("Urn-geraniums", G.urn_geranium, "Bone White", 2, (G.POT_Z, "Red"), "the flowers red"),
                _p("Urn-fern", G.urn_fern, "Bone White", 2, (G.POT_Z, "Mistletoe Green"), "the fern green"),
                _p("Topiary-spiral", G.topiary_spiral, "Bone White", 2, (G.POT_Z, "Mistletoe Green"), "tub white, box green"),
                _p("Topiary-double-ball", G.topiary_balls, "Bone White", 2, (G.POT_Z, "Mistletoe Green"), "tub white, box green"),
                {**_p("Fern-settee", G.bench, "White", 4), "show": "stand"},
                _p("Rose-arbor", G.arbor, "White", 1, (G.ARBOR_Z, "Sakura Pink"), "the lattice white, the roses pink"),
                _p("Hedge-straight", G.hedge_run, "Mistletoe Green", 4),
                _p("Hedge-corner", G.hedge_corner, "Mistletoe Green", 4)],
               "34.99", "HO Scale Victorian Garden Set 28 pc | Fountain Statues Lions Topiary Rose Arbor Hedges | Printed in Color | 1:87",
               ["ho scale fountain", "victorian garden", "garden statues", "miniature garden", "ho scale park", "topiary", "rose arbor",
                "train layout scenery", "diorama garden"] + TAIL,
               dict(ebay="HO Scale Victorian Garden 28 pc Fountain Statues Lions Topiary Arbor Hedges 1:87", era="Any (Victorian to modern)"),
               G.SCENES["garden"], G.STANDINS),
])
