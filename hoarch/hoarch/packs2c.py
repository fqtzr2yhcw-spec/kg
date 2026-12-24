"""Pack entries for the second batch of scenery packs (SCENERY_BATCH2.md), part c: city rooftops, the farmyard, the
fishing wharf and the construction site (geometry in hoarch.scenes2c, scenes2c2 and scenes2c3). See hoarch.packs2."""
from . import scenes2c as R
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
])
