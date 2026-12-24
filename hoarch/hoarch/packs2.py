"""Pack entries for the second batch of scenery packs (SCENERY_BATCH2.md): the garden, the camp, the pumpkin patch and
the backyard (geometry in hoarch.scenes2, scenes2d, scenes2e and scenes2f). hoarch.packs2b and packs2c hold the rest. All are made for the
0.2 mm nozzle; hoarch.packs merges them in. Generic hardware only: no maker's, shop's or railroad's names or marks."""
from . import scenes2 as G
from . import scenes2d as C
from . import scenes2e as K
from . import scenes2f as Y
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
             views={"hero": [-30, 26, 60, 0.7, [0, 0, 0]], "rear": [150, 28, 60, 0.7, [0, 0, 0]], "close": [-24, 14, 85, 0.36, [0, 0, 2]]},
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
    scene_pack("camp", "Lakeside Camp", 1,
               "A summer camp at the water's edge. Two canvas wall tents on board floors with their flaps tied back, two cots "
               "and a trunk inside each, and two smaller wedge tents; three wood-and-canvas canoes, two of them cut at the "
               "waterline so they float on any water, ribbed inside with cane seats, a paddle and packs, the third turned "
               "over on the beach; two lengths of plank dock on log piles, a fire ring well alight with three split-log "
               "seats round it, two picnic tables with checked cloths, a basket and a pie, a chopping block with the axe "
               "left in it, a routed trail sign, and a black bear with her cub up on its hind legs.",
               [_p("Wall-tent", C.wall_tent, "Cocoa Brown", 2, (C.CAMP_Z, "Bone White"), "the board floor brown, the canvas bone white"),
                _p("Wedge-tent", C.pup_tent, "Bone White", 2),
                _p("Canoe-red", C.canoe, "Red", 1, (C.GUNWALE_Z, "Caramel"), "the hull red, the woodwork caramel"),
                _p("Canoe-green", C.canoe, "Mistletoe Green", 1, (C.GUNWALE_Z, "Caramel"), "the hull green, the woodwork caramel"),
                _p("Canoe-turned-over", C.canoe_over, "Mistletoe Green", 1),
                _p("Dock-section", C.dock, "Cocoa Brown", 2),
                _p("Fire-ring", C.fire_ring, "Gray", 1, (C.FIRE_Z, "Mandarin Orange"), "the stones gray, the fire orange"),
                _p("Log-seat", C.log_seat, "Cocoa Brown", 3),
                _p("Picnic-table", C.picnic_table, "Caramel", 2, (C.TABLE_Z, "Red"), "the table caramel, the cloth and what is on it red"),
                {**_p("Trail-sign", C.trail_sign, "Cocoa Brown", 1, (C.SIGN_Z, "Sunflower Yellow"), "the boards brown, the lettering yellow"), "show": "stand"},
                _p("Bear-and-cub", C.bears, "Cocoa Brown", 1, (C.BEAR_Z, "Black"), "the ground brown, the bears black"),
                _p("Chopping-block", C.chop_block, "Caramel", 1)],
               "34.99", "HO Scale Lakeside Camp Set 18 pc | Canvas Tents Canoes Dock Campfire Picnic Tables Bear | Printed in Color | 1:87",
               ["ho scale tent", "ho scale canoe", "miniature campsite", "campfire miniature", "ho scale dock", "picnic table mini", "black bear miniature",
                "train layout scenery", "lake diorama"] + TAIL,
               dict(ebay="HO Scale Lakeside Camp 18 pc Tents Canoes Dock Campfire Picnic Tables Bear 1:87", era="1900s to modern"),
               C.SCENES["camp"], C.STANDINS),
    scene_pack("pumpkins", "Pumpkin Patch", 1,
               "The farm at the end of October. Four stretches of field where ribbed pumpkins of every size lie in their "
               "vines, a scarecrow in a ragged coat with straw at its cuffs, and a hay wagon dressed for rides, bales round "
               "its deck and spoked wheels under it. The farm stand has its board counter, shelves of jugs and jars, a "
               "ribbed red canvas roof with a scalloped edge and a PUMPKINS sign; round it stand three slatted bins and three "
               "bushel baskets heaped full, four boxes of mums and three carved jack-o'-lanterns on straw bales, each with its own face. Four "
               "corn shocks, two stepped stacks of bales, six single bales, four lengths of split-rail fence and a HAYRIDES "
               "sign finish the set.",
               [_p("Pumpkin-field", K.patch, "Mistletoe Green", 4, (K.VINE_Z, "Pumpkin Orange"), "the vines green, the pumpkins orange"),
                _p("Scarecrow", K.scarecrow, "Dark Blue", 1, (K.CROW_Z, "Desert Tan"), "the coat dark blue, the sack head and straw hat tan"),
                _p("Hay-wagon-deck", K.wagon_bed, "Mistletoe Green", 1, (K.WAGON_Z, "Desert Tan"), "the deck green, the bales tan"),
                _p("Hay-wagon-gear", K.wagon_gear, "Mistletoe Green", 1),
                _p("Farm-stand", K.farm_stand, "Caramel", 1),
                _p("Farm-stand-roof", K.stand_roof, "Red", 1),
                {**_p("Farm-stand-sign", K.stand_sign, "Ivory White", 1, (K.BOARD_Z, "Pumpkin Orange"), "the board white, the lettering orange"), "show": "stand"},
                _p("Pumpkin-bin", K.bin_, "Caramel", 3, (K.BIN_Z, "Pumpkin Orange"), "the bin caramel, the pumpkins orange"),
                _p("Bushel-basket", K.basket, "Caramel", 3, (K.BIN_Z, "Pumpkin Orange"), "the basket caramel, the pumpkins orange"),
                _p("Jack-o-lantern-grin", lambda: K.jack_bale(0, 4.0), "Desert Tan", 1, (K.BALE_Z, "Pumpkin Orange"), "the straw bale tan, the pumpkin orange"),
                _p("Jack-o-lantern-howl", lambda: K.jack_bale(1, 3.4), "Desert Tan", 1, (K.BALE_Z, "Pumpkin Orange"), "the straw bale tan, the pumpkin orange"),
                _p("Jack-o-lantern-scowl", lambda: K.jack_bale(2, 3.7), "Desert Tan", 1, (K.BALE_Z, "Pumpkin Orange"), "the straw bale tan, the pumpkin orange"),
                _p("Box-of-mums", K.mums, "Cocoa Brown", 4, (K.MUM_Z, "Lemon Yellow"), "the box brown, the flowers yellow"),
                _p("Corn-shock", K.shock, "Desert Tan", 4),
                _p("Bale-stack", K.bale_stack, "Desert Tan", 2),
                _p("Straw-bale", K.bale, "Desert Tan", 6),
                {**_p("Split-rail-fence", K.rail_fence, "Dark Brown", 4), "show": "stand"},
                {**_p("Hayrides-sign", K.field_sign, "Ivory White", 1, (K.BOARD_Z, "Pumpkin Orange"), "the board white, the lettering orange"), "show": "stand"}],
               "36.99", "HO Scale Pumpkin Patch Set 40 pc | Farm Stand Scarecrow Hay Wagon Corn Shocks Jack-o-Lanterns | Printed in Color | 1:87",
               ["ho scale pumpkins", "pumpkin patch", "ho scale farm stand", "halloween diorama", "ho scale scarecrow", "hay wagon miniature", "fall train layout",
                "jack o lantern mini", "corn shock"] + TAIL,
               dict(ebay="HO Scale Pumpkin Patch 40 pc Farm Stand Scarecrow Hay Wagon Jack-o-Lanterns 1:87", era="Any autumn, 1900s to modern"),
               K.SCENES["pumpkins"], K.STANDINS,
               assembly=["Hay wagon: turn the running gear over onto its wheels and glue the deck across the two bolsters.",
                         "Farm stand: glue the roof flat on top of the walls, then the sign to the front board."]),
    scene_pack("backyard", "Backyard", 1,
               "Behind the house on a washing day. Two clothes lines hang full between their iron posts, sheets and towels, a "
               "work shirt, overalls, long johns and a dress, each line with a colour of its own, and the bench stands ready "
               "with its two tubs, wringer and scrubbing board. A privy with a crescent moon in its door has a shake roof; the "
               "dog lies half out of a clapboard dog house beside its dish. The kitchen garden has two beds of cabbages, "
               "lettuces, onions and carrots and one of runner beans on tepees with staked tomatoes. Two stacks of split stove "
               "wood, a rain barrel on its stand with the watering can under the tap, a sandbox with a castle, a brick "
               "barbecue with the steaks on, two flagstone patios, each with a pair of slatted chairs and a table, and a two-storey martin house on its post fill the yard.",
               [{**_p("Wash-line-A", Y.wash_line_a, "White", 1, (Y.WASH_Z, "Marine Blue"), "the posts and sheets white, the clothes blue"), "show": "stand"},
                {**_p("Wash-line-B", Y.wash_line_b, "White", 1, (Y.WASH_Z, "Red"), "the posts and sheets white, the clothes red"), "show": "stand"},
                _p("Washing-bench", Y.wash_bench, "Gray", 1),
                _p("Privy", Y.privy, "Gray", 1),
                _p("Privy-roof", Y.privy_roof, "Dark Brown", 1),
                _p("Dog-house", Y.dog_house, "Ivory White", 1, (Y.EAVE_Z, "Red"), "the walls and the dog white, the roof red"),
                _p("Garden-bed-greens", Y.bed_greens, "Cocoa Brown", 2, (Y.SOIL_Z, "Mistletoe Green"), "the soil brown, the plants green"),
                _p("Garden-bed-beans", Y.bed_beans, "Cocoa Brown", 1, (Y.SOIL_Z, "Mistletoe Green"), "the soil brown, the plants green"),
                _p("Wood-pile", Y.wood_pile, "Caramel", 2),
                _p("Rain-barrel", Y.rain_barrel, "Dark Brown", 1),
                _p("Sandbox", Y.sand_box, "Desert Tan", 1, (Y.SAND_Z, "Red"), "the sand and boards tan, the seats and pail red"),
                _p("Brick-barbecue", Y.barbecue, "Brown", 1),
                _p("Patio-chairs-and-table", Y.patio, "Gray", 2, (Y.PATIO_Z, "Mistletoe Green"), "the flagstones gray, the furniture green"),
                _p("Martin-house", Y.martin_house, "Ivory White", 1)],
               "32.99", "HO Scale Backyard Set 17 pc | Clothes Lines Outhouse Dog House Garden Barbecue Wood Pile | Printed in Color | 1:87",
               ["ho scale clothesline", "ho scale outhouse", "miniature garden", "dog house miniature", "ho scale backyard", "mini vegetable patch",
                "wood pile miniature", "train layout scenery", "bird house miniature"] + TAIL,
               dict(ebay="HO Scale Backyard 17 pc Clothes Lines Outhouse Dog House Garden Barbecue 1:87", era="1900s to 1960s"),
               Y.SCENES["backyard"], Y.STANDINS,
               assembly=["Privy: glue the roof flat on the sloping tops of the walls, the vent pipe at the back."]),
])
