"""Pack entries for the second batch of scenery packs (SCENERY_BATCH2.md), part c: city rooftops, the farmyard, the
fishing wharf and the construction site (geometry in hoarch.scenes2c, scenes2c2 and scenes2c3). See hoarch.packs2."""
from . import scenes2c as R, scenes2c2 as Y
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
])
