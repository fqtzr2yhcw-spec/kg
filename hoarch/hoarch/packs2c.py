"""Pack entries for the second batch of scenery packs (SCENERY_BATCH2.md), part c: city rooftops, the farmyard, the
fishing wharf and the construction site (geometry in hoarch.scenes2c, scenes2c2 and scenes2c3). See hoarch.packs2."""
from . import scenes2c as R, scenes2c2 as Y, scenes2c3 as W, scenes2c4 as J
from .loads2 import _p
from .packs2 import TAIL, scene_pack

_views = lambda m, dz=0.0: {"hero": [-30, 24, 60, m, [0, 0, dz]], "rear": [150, 26, 60, m, [0, 0, dz]]}     # the usual two views, closer in
_stand = lambda p: {**p, "show": "stand"}

PACKS = dict([
    scene_pack("rooftops", "City Rooftops", 1,
               "Everything that belongs on top of an old city block. A wooden water tank, 56 staves in twelve iron hoops under "
               "a boarded roof with its hatch, stands on a braced steel tower with a ladder. Three brick chimneys are laid up "
               "course by course with corbelled heads and clay pots, no two alike. There is a slatted timber cooling tower "
               "with its fan, motor and guard; a pigeon loft with a barred fly pen and birds along the ridge; a sheet-metal "
               "stair house with a red tin-clad door; two glazed skylights on their curbs; turbine ventilators, mushroom "
               "exhaust fans, goosenecks, pipe vents and hatches on their flashings; and the pallet of felt and tar buckets "
               "the roofers left.",
               [_p("Water-tank", R.water_tank, "Cocoa Brown", 1, (R.RT_WOOD, "Light Gray"), "the staves brown, the roof gray"),
                _p("Tank-tower", R.tank_tower, "Black", 1, None, "prints upside down, the platform on the plate"),
                _p("Cooling-tower", R.cooling_tower, "Cocoa Brown", 1, (R.RT_WOOD, "Light Gray"), "the timber brown, the fan ring gray"),
                _p("Chimney-three-pots", R.chimney_row, "Brown", 1, (R.RT_BRICK, "Caramel"), "the brick red-brown, the pots clay"),
                _p("Chimney-four-pots", R.chimney_square, "Brown", 1, (R.RT_BRICK, "Caramel"), "the brick red-brown, the pots clay"),
                _p("Chimney-capped", R.chimney_cap, "Brown", 1, (R.RT_BRICK, "Caramel"), "the brick red-brown, the cap and liners clay"),
                _p("Pigeon-loft", R.pigeon_loft, "Marine Blue", 1, (R.RT_LOFT, "Light Gray"), "the boards blue, the roof and birds gray"),
                _p("Stair-house", R.stair_house, "Silver", 1),
                _stand(_p("Stair-house-door", R.stair_door, "Red", 1, None, "glues into the stair house's doorway")),
                _p("Skylight-curb", R.skylight_curb, "Titan Gray", 2),
                _p("Skylight-lid", R.skylight_lid, "Black", 2, (R.RT_GLASS, "Mistletoe Green"), "the glass black, the bars green; glues onto its curb"),
                _p("Turbine-ventilator", R.turbine_vent, "Silver", 2),
                _p("Mushroom-fan", R.mushroom_fan, "Silver", 2),
                _stand(_p("Gooseneck", R.gooseneck, "Silver", 2)),
                _p("Pipe-vents", R.pipe_vents, "Silver", 2),
                _p("Roof-hatch", R.roof_hatch, "Titan Gray", 2),
                _p("Roofers-pallet", R.roofers_stock, "Caramel", 1, (R.RT_PAL, "Black"), "the pallet tan, the felt and buckets black")],
               "36.99", "HO Scale City Rooftop Details 24 pc | Water Tank on Tower, Chimneys, Skylights, Cooling Tower, Pigeon Loft | Color 1:87",
               ["ho scale rooftop", "ho water tank", "rooftop details", "ho scale chimney", "ho city buildings", "ho scale skylight",
                "cooling tower", "urban diorama", "train layout scenery"] + TAIL,
               dict(ebay="HO Scale City Rooftop Details 24 pc Water Tank Tower Chimneys Skylights 1:87", era="1890s to modern"),
               R.SCENES["rooftops"], R.STANDINS, views=_views(0.72, -9.0),
               assembly=["Stand the tower on its four foot plates and glue the water tank to its platform by the tank's whole flat bottom, "
                         "the tank's ladder over the tower's ladder.",
                         "Glue each skylight lid, glass side down, onto the sloped top of its curb.",
                         "Glue the red door into the stair house's doorway, flat on the back of the recess, its bottom on the sill."]),
    scene_pack("farmyard", "Farmyard", 1,
               "A working barnyard. The wooden windmill stands 109 mm to the top of its wheel, braced on all four sides, with a "
               "ladder, a platform, the pump rod running down the middle to its pump, and a 24-blade wheel and swallowtail "
               "vane. The red hen house has a tin roof with a rooster on it, nest boxes and a ramp down to the wired run, and "
               "hens to fill it. Two hogs root in the mud, a sow nurses six piglets beside the slop trough, and the crop is in: "
               "corn shocks, a stack of square bales, round bales. Add the hand pump and bucket, box hives and straw skeps, "
               "a plank stock tank, a feed bunk, a hay barrow with its fork, a milk cooler with cans, and a spike-tooth "
               "harrow lying teeth up.",
               [_p("Windmill-tower", Y.windmill_tower, "Caramel", 1),
                _stand(_p("Windmill-wheel", Y.windmill_wheel, "Silver", 1, None, "its shaft pushes into the gearbox")),
                _stand(_p("Windmill-tail", Y.windmill_tail, "Red", 1, None, "its tongue drops into the slot behind the gearbox")),
                _p("Stock-tank", Y.stock_trough, "Caramel", 1),
                _p("Hen-house", Y.hen_house, "Red", 1),
                _p("Hen-house-roof", Y.hen_roof, "Silver", 1, None, "glues onto the hen house's peaked top"),
                _p("Hen-run", Y.hen_run, "Caramel", 1),
                _p("Hens-feeding", Y.hens_feeding, "Dark Brown", 1, (Y.FY_MUD, "White"), "the ground brown, the hens white"),
                _p("Hens-scratching", Y.hens_scratching, "Dark Brown", 1, (Y.FY_MUD, "White"), "the ground brown, the hens white"),
                _p("Hogs", Y.hogs_standing, "Dark Brown", 1, (Y.FY_MUD, "Sakura Pink"), "the mud brown, the hogs pink"),
                _p("Sow-and-piglets", Y.sow_and_piglets, "Dark Brown", 1, (Y.FY_MUD, "Sakura Pink"), "the mud brown, the sow and piglets pink"),
                _p("Hog-trough", Y.hog_trough, "Caramel", 1),
                _p("Corn-shock", Y.corn_shock, "Gold", 3),
                _p("Bale-stack", Y.bale_stack, "Gold", 1),
                _stand(_p("Round-bale", Y.round_bale, "Gold", 2, None, "prints on its end; lies on its flat")),
                _p("Box-hives", Y.hive_pair, "White", 2, (Y.FY_HIVE, "Silver"), "the hives white, their lids metal"),
                _p("Skep-bench", Y.skep_bench, "Caramel", 1, (Y.FY_WOOD, "Gold"), "the bench tan, the skeps straw"),
                _p("Hand-pump", Y.hand_pump, "Caramel", 1, (Y.FY_PUMP, "Mistletoe Green"), "the platform tan, the pump green"),
                _p("Feed-bunk", Y.feed_bunk, "Caramel", 1, (Y.FY_WOOD, "Gold"), "the bunk tan, the feed gold"),
                _p("Hay-barrow", Y.hay_barrow, "Caramel", 1, (Y.FY_WOOD, "Gold"), "the barrow tan, the hay gold"),
                _p("Milk-cooler", Y.milk_cooler, "White", 1, (Y.FY_HIVE, "Silver"), "the tank white, the lid and cans metal"),
                _p("Harrow", Y.harrow, "Copper Brown Metallic", 1)],
               "36.99", "HO Scale Farmyard Set 26 pc | Wooden Windmill, Hen House, Hogs, Beehives, Corn Shocks, Hay Bales, Hand Pump | Color 1:87",
               ["ho scale farm", "ho windmill", "ho scale chickens", "ho farm animals", "chicken coop ho", "hay bales ho scale",
                "corn shocks", "farm diorama", "train layout scenery"] + TAIL,
               dict(ebay="HO Scale Farmyard Set 26 pc Windmill Hen House Hogs Beehives Hay Bales 1:87", era="1890s to 1950s"),
               Y.SCENES["farmyard"], Y.STANDINS, views=_views(0.72, -16.0),
               assembly=["Push the windmill wheel's shaft into the hole in the front of the gearbox, blades outward, with a drop of glue.",
                         "Drop the tail's tongue into the slot behind the gearbox, the vane pointing away from the wheel.",
                         "Glue the hen house's roof down onto its peaked top, the rooster over the pop door."]),
    scene_pack("wharf", "Fishing Wharf", 1,
               "A working fishing wharf, and the wharf to put it on: two planked sections on piles, each 88 x 56 mm, that butt "
               "end to end into a pier 176 mm long. Lobster traps are stacked three high, laths, bows, net heads and all. There "
               "are four banks dories: one with her oars and trawl tub aboard, two nested, and one to turn bottom up on the "
               "trestles. Cod lie on ice in the fish boxes, herring in the bait barrels, and lobsters on their sorting trays. "
               "Add the cleaning table with its knife and fillets, buoys on their racks, a life ring, nets heaped with their "
               "corks on, a net hung out to dry that you can see through, a hand winch, a fisherman's anchor, bollards, coiled "
               "hawsers, and gulls on the pilings.",
               [_p("Wharf-section", W.wharf_section, "Gray", 2, None, "prints upside down, the deck on the plate"),
                _p("Trap-stack", W.trap_stack, "Caramel", 1),
                _p("Trap-row", W.trap_row, "Caramel", 1),
                _p("Traps-on-end", W.trap_on_end, "Caramel", 1),
                _p("Dory-with-oars", W.dory_oars, "Sunflower Yellow", 1),
                _p("Dories-nested", W.dory_nested, "Mistletoe Green", 1),
                _p("Dory-laid-up", W.dory_plain, "Red", 1, None, "goes bottom up on the trestles"),
                _p("Trestle", W.trestle, "Caramel", 2),
                _p("Fish-boxes", W.fish_boxes, "Caramel", 1, (W.WF_TOP, "Silver"), "the boxes tan, the fish and ice silver"),
                _p("Bait-barrels", W.bait_barrels, "Caramel", 1, (W.WF_TOP, "Silver"), "the barrels tan, the herring silver"),
                _p("Cleaning-table", W.cleaning_table, "Caramel", 1, (W.WF_TOP, "Silver"), "the table tan, the fish and tools silver"),
                _p("Lobster-crate", W.lobster_crate, "Caramel", 2),
                _p("Lobster-tray", W.lobster_tray, "Caramel", 2, (W.WF_BD, "Red"), "the tray tan, the lobsters red; sits on a crate"),
                _stand(_p("Buoy-rack", W.buoy_rack, "Caramel", 1, (W.WF_BD, "Pumpkin Orange"), "the rack tan, the buoys orange")),
                _stand(_p("Buoy-rack-tall", W.buoy_rack_tall, "Caramel", 1, (W.WF_BD, "Pumpkin Orange"), "the rack tan, the buoys orange")),
                _stand(_p("Life-ring-rack", W.life_ring_rack, "Caramel", 1, (W.WF_BD, "Pumpkin Orange"), "the board tan, the ring orange")),
                _p("Net-heap", W.net_heap, "Mistletoe Green", 1, (W.WF_NET, "Pumpkin Orange"), "the net green, the corks orange"),
                _p("Net-flaked", W.net_flaked, "Mistletoe Green", 1, (W.WF_NET, "Pumpkin Orange"), "the net green, the corks orange"),
                _p("Net-drying", W.net_drying, "Mistletoe Green", 1),
                _p("Mooring-dolphin", W.dolphin, "Cocoa Brown", 1, (W.WF_PILE, "White"), "the piles brown, the caps and gull white"),
                _p("Gull-piles", W.gull_piles, "Cocoa Brown", 1, (W.WF_PILE, "White"), "the piles brown, the gulls white"),
                _p("Hand-winch", W.hand_winch, "Black", 1),
                _p("Anchor-and-chain", W.anchor, "Black", 1),
                _p("Bollard", W.bollard, "Black", 2),
                _p("Rope-coils", W.rope_coils, "Caramel", 1)],
               "36.99", "HO Scale Fishing Wharf Set 30 pc | Pier Sections, Dories, Lobster Traps, Nets, Buoys, Fish Boxes, Gulls | Color 1:87",
               ["ho scale wharf", "ho scale dock", "ho lobster traps", "ho scale dory", "fishing pier ho", "harbor diorama",
                "ho scale boat", "nautical miniature", "train layout scenery"] + TAIL,
               dict(ebay="HO Scale Fishing Wharf Set 30 pc Pier Dories Lobster Traps Nets Buoys Gulls 1:87", era="1890s to modern"),
               W.SCENES["wharf"], W.STANDINS, views=_views(0.72, 0.0),
               assembly=["Butt the two wharf sections end to end, the sockets along the shore side.",
                         "Drop the pegs under the buoy racks and the life ring's board into the pairs of sockets.",
                         "Lay the red dory bottom up across the two trestles, and a lobster tray on each crate."]),
    scene_pack("jobsite", "Construction Site", 1,
               "Everything for a job in progress, and for closing the street in front of it. Two bays of tube scaffold, each two "
               "lifts high with planked decks. A roll-off dumpster 58 mm long and a chain-lift skip, both heaped with broken "
               "block, concrete and lath. An arched-spreader trench box, a towed mortar mixer with its grate and paddles, a "
               "light tower on its trailer, two steel wheelbarrows and two portable toilets. Pallets of concrete block, "
               "strapped brick and bagged mortar, a unit of plywood and framing lumber, a saw bench with the saw left in the "
               "cut, and a gang box. For the street there are striped road barricades, folding A-frames with flashers, drums, "
               "cones, and ROAD WORK AHEAD and DETOUR signs on their stands.",
               [_stand(_p("Scaffold-bay", J.scaffold, "Sunflower Yellow", 2, None, "prints on its back")),
                _p("Rolloff-dumpster", J.rolloff, "Mistletoe Green", 1, (J.JS_BIN, "Light Gray"), "the box green, the debris gray"),
                _p("Skip", J.skip_bin, "Mistletoe Green", 1, (J.JS_BIN, "Light Gray"), "the skip green, the debris gray"),
                _p("Trench-box", J.trench_box, "Sunflower Yellow", 1),
                _p("Portable-toilet", J.toilet, "Marine Blue", 2, (J.JS_WC, "White"), "the walls blue, the roof and vent white"),
                _p("Mortar-mixer", J.mixer, "Black", 1, (J.JS_RUN, "Sunflower Yellow"), "the running gear black, the machine yellow"),
                _p("Light-tower-trailer", J.light_trailer, "Black", 1, (J.JS_RUN, "Sunflower Yellow"), "the running gear black, the housing yellow"),
                _stand(_p("Light-tower-mast", J.light_mast, "Titan Gray", 1, None, "drops into the socket on the trailer")),
                _p("Wheelbarrow", J.wheelbarrow, "Black", 2, (J.JS_RUN, "Sunflower Yellow"), "the frame and tyre black, the tray yellow"),
                _p("Block-pallet", J.block_pallet, "Caramel", 1, (J.JS_PAL, "Light Gray"), "the pallet tan, the block gray"),
                _p("Bag-pallet", J.bag_pallet, "Caramel", 1, (J.JS_PAL, "Light Gray"), "the pallet tan, the bags gray"),
                _p("Brick-pallet", J.brick_pallet, "Caramel", 1, (J.JS_PAL, "Red"), "the pallet tan, the brick red"),
                _p("Lumber-stack", J.lumber, "Caramel", 1),
                _p("Saw-bench", J.saw_bench, "Caramel", 1),
                _p("Gang-box", J.gang_box, "Titan Gray", 1),
                _stand(_p("Road-barricade", J.barricade, "White", 2, (J.JS_BD, "Pumpkin Orange"), "the boards white, the stripes orange")),
                _p("Barricade-feet", J.barricade_feet, "Titan Gray", 2),
                _p("A-frame-barricade", J.aframe, "Black", 2, (J.JS_MAT, "Pumpkin Orange"), "the feet black, the barricade orange"),
                _p("Drums", J.drums, "Black", 1, (J.JS_MAT, "Pumpkin Orange"), "the rubber rings black, the drums orange"),
                _p("Cones", J.cones, "Black", 1, (J.JS_MAT, "Pumpkin Orange"), "the asphalt black, the cones orange"),
                _stand(_p("Sign-road-work", J.sign_work, "Pumpkin Orange", 1, (J.JS_SIGN, "Black"), "the sign orange, the legend black")),
                _stand(_p("Sign-detour", J.sign_detour, "Pumpkin Orange", 1, (J.JS_SIGN, "Black"), "the sign orange, the legend black")),
                _p("Sign-stand", J.sign_foot, "Titan Gray", 2)],
               "36.99", "HO Scale Construction Site Set 30 pc | Scaffold, Dumpsters, Mixer, Light Tower, Barricades, Cones, Signs | Color 1:87",
               ["ho scale construction", "ho scaffolding", "ho scale dumpster", "ho traffic cones", "road work signs ho", "portable toilet ho",
                "job site diorama", "ho street scene", "train layout scenery"] + TAIL,
               dict(ebay="HO Scale Construction Site Set 30 pc Scaffold Dumpster Barricade Cone Signs 1:87", era="modern"),
               J.SCENES["jobsite"], J.STANDINS, views=_views(0.72, 0.0),
               assembly=["Drop the pegs under each road barricade into the two sockets of its feet, and each sign's peg into its stand.",
                         "Drop the light tower's mast into the socket at the front of the trailer's housing, lamps facing the side you like.",
                         "Stand the scaffold bays on their sills; set side by side, their decks make one run."]),
])
