"""Pack entries for the second batch of scenery packs (SCENERY_BATCH2.md), part b: the depot platform, the filling
station, Main Street and the blacksmith (geometry in hoarch.scenes2b, scenes2b2, scenes2b3 and scenes2b4); see
hoarch.packs2."""
from . import scenes2b as D, scenes2b2 as G, scenes2b3 as T, scenes2b4 as B
from .loads2 import _p
from .packs2 import TAIL, scene_pack

STAND = {"show": "stand"}


def _views(margin, dz=0.0):
    """The hero and rear cameras, drawn in close enough that the scene fills the picture."""
    return {"hero": [-30, 24, 60, margin, [0, 0, dz]], "rear": [150, 26, 60, margin, [0, 0, dz]]}


PACKS = dict([
    scene_pack("depot", "Old Depot Platform", 1,
               "Everything a small-town depot sets out for train time, from about 1890 to 1950. Two high-wheeled baggage wagons "
               "with stake end racks and spoked wheels: one heaped with trunks and mail sacks, one empty. Three piles of luggage "
               "(steamer and dome-top trunks with their bands, locks and handles, strapped suitcases, a carpet bag, a tower of "
               "hatboxes), sixteen ten-gallon milk cans standing in three groups, a mail crane with its catcher pouch strapped "
               "between the arms and the stepped timber platform it stands on, a platform freight scale with its beam and loose "
               "weights, two curved slatted waiting benches, two freight-house hand trucks, five slatted poultry crates with hens "
               "in them (one has her head out of the hatch), and a bench of four fire buckets under a FIRE board.",
               [_p("Baggage-wagon-body", D.wagon_body, "Mistletoe Green", 2),
                _p("Baggage-wagon-running-gear", D.wagon_gear, "Red", 2, note="prints upside down; glues under the deck"),
                _p("Wagon-load-trunks", D.load_trunks, "Cocoa Brown", 1, (D.LUG_Z, "Caramel"), "the lower trunks brown, the rest caramel"),
                _p("Wagon-load-mail-sacks", D.load_sacks, "Bone White", 1),
                _p("Luggage-trunks-and-hatbox", D.luggage_a, "Cocoa Brown", 1, (D.LUG_Z, "Caramel"), "the lower trunks brown, the rest caramel"),
                _p("Luggage-suitcases", D.luggage_b, "Dark Blue", 1, (D.LUG_Z, "Maroon Red"), "the trunks blue, the bags on top maroon"),
                _p("Luggage-hatbox-tower", D.luggage_c, "Dark Blue", 1, (D.LUG_Z, "Maroon Red"), "the trunks blue, the boxes on top maroon"),
                _p("Milk-cans-seven", D.cans_seven, "Silver", 1),
                _p("Milk-cans-five", D.cans_five, "Silver", 1),
                _p("Milk-cans-four", D.cans_four, "Silver", 1),
                {**_p("Mail-crane", D.mail_crane, "Black", 1, (D.CRANE_Z, "Bone White"), "the crane black, the pouch bone white; prints lying flat"), **STAND},
                _p("Mail-crane-platform", D.crane_platform, "Cocoa Brown", 1),
                _p("Freight-scale", D.freight_scale, "Mistletoe Green", 1),
                _p("Waiting-bench", D.waiting_bench, "Cocoa Brown", 2, note="prints standing on one end"),
                {**_p("Hand-truck", D.hand_truck, "Red", 2), **STAND},
                _p("Poultry-crates-three", D.crates_three, "Caramel", 1),
                _p("Poultry-crates-two", D.crates_pair, "Caramel", 1),
                {**_p("Fire-bucket-bench", D.fire_buckets, "White", 1, (D.FIRE_Z, "Red"), "the board white, the bench, buckets and lettering red"), **STAND}],
               "36.99", "HO Scale Old Depot Platform Set 22 pc | Baggage Wagons Trunks Milk Cans Mail Crane Freight Scale | Printed in Color | 1:87",
               ["ho scale depot", "baggage wagon", "train station set", "milk cans", "mail crane", "railroad details", "depot platform",
                "steam era scenery", "ho scale luggage"] + TAIL,
               dict(ebay="HO Scale Depot Platform 22 pc Baggage Wagons Trunks Milk Cans Mail Crane 1:87", era="Steam era to 1950s (about 1890-1955)"),
               D.SCENES["depot"], D.STANDINS,
               assembly=["Wagons: glue each running gear into the pocket under a deck, its short tongue foot at the end where the tongue stands "
                         "folded against the rack. The faces are flat, so a thin film of glue is enough.",
                         "Load one wagon: the trunks sit at the rear, the mail sacks at the tongue end. Glue their flat undersides, or leave them loose.",
                         "Mail crane: stand its foot in the slot in the platform with a drop of glue, the arms pointing to the track.",
                         "Nothing else needs putting together. The hand trucks can stand, lie flat or lean on a wall."],
               views=_views(0.66, -8.0)),

    scene_pack("station", "Roadside Filling Station", 1,
               "The forecourt of a filling station of the 1920s and 30s, without the building. Two visible-bowl gravity pumps with "
               "their glass cylinders, gallon markers, long pump levers and hoses, and two clock-face pumps, all four with a globe on "
               "top; two concrete islands with rolled curbs, each with its lamp; an air tower with a pressure dial and coiled hoses; "
               "an ICE COLD DRINKS cooler; a rack of fourteen oil bottles; a rack of six new tires; two oil drums on their stand with "
               "taps and drip pans; a crank-pump oil dispenser; two radiator cans and a wash bucket on a duckboard; and three signs: "
               "a tall GAS sign with an 18-cent price card in its concrete block, and OIL and TIRES curb signs. No oil company's name "
               "or colours are used, so it suits any town.",
               [{**_p("Visible-gas-pump", G.visible_pump, "Red", 2, (G.VP_Z, "Turquoise"), "the pump red, the glass and its gasoline turquoise")},
                {**_p("Clock-face-gas-pump", G.clock_pump, "Mistletoe Green", 2, (G.FACE_Z, "Ivory White"), "the case green, the dial, lettering and trim ivory"), **STAND},
                _p("Pump-globe", G.pump_top, "Red", 4, (G.CROWN_Z, "Ivory White"), "the cap red, the globe ivory"),
                _p("Pump-island", G.pump_island, "Light Gray", 2),
                _p("Island-lamp", G.island_lamp, "Red", 2, (G.LAMP_Z, "Ivory White"), "the post red, the globe ivory"),
                {**_p("Air-tower", G.air_tower, "Red", 1, (G.FACE_Z, "Ivory White"), "the case red, the dial and lettering ivory"), **STAND},
                {**_p("Drinks-cooler", G.cooler, "Red", 1, (G.FACE_Z, "Ivory White"), "the chest red, the lettering ivory"), **STAND},
                {**_p("Oil-bottle-rack", G.oil_rack, "Dark Blue", 1, (G.SIGN_Z, "Sunflower Yellow"), "the back blue, the shelves, bottles and lettering yellow"), **STAND},
                _p("Tire-rack", G.tyre_rack, "Red", 1, (G.RACK_Z, "Black"), "the base red, the tires black"),
                _p("Oil-drum-stand", G.drum_stand, "Red", 1, (G.RACK_Z, "Black"), "the stand and drip pans red, the drums black"),
                _p("Oil-dispenser", G.lubster, "Sunflower Yellow", 1),
                _p("Water-cans-and-bucket", G.water_cans, "Silver", 1),
                {**_p("Gas-price-sign", G.gas_sign, "Dark Blue", 1, (G.SIGN_Z, "Sunflower Yellow"), "the sign blue, the lettering and trim yellow"), **STAND},
                _p("Sign-block", G.sign_block, "Light Gray", 1),
                {**_p("Curb-sign-oil", G.oil_sign, "Dark Blue", 1, (G.SIGN_Z, "Sunflower Yellow"), "the sign blue, the lettering, rim and foot yellow"), **STAND},
                {**_p("Curb-sign-tires", G.tires_sign, "Dark Blue", 1, (G.SIGN_Z, "Sunflower Yellow"), "the sign blue, the lettering, rim and foot yellow"), **STAND}],
               "36.99", "HO Scale Filling Station Set 23 pc | Visible Gas Pumps Islands Oil Rack Drinks Cooler Air Tower Signs | Printed in Color | 1:87",
               ["ho scale gas station", "gas pumps", "visible gas pump", "filling station", "vintage gas station", "gas station diorama",
                "1930s diorama", "oil rack", "roadside scenery"] + TAIL,
               dict(ebay="HO Scale Gas Station 23 pc Visible Pumps Islands Oil Rack Cooler Air Tower 1:87", era="1920s to 1950s"),
               G.SCENES["station"], G.STANDINS,
               assembly=["Visible pumps and clock-face pumps: drop a globe over the round peg on top of each, with a drop of glue inside the cap. Turn it so "
                         "the flat faces look up and down the road.",
                         "Glue the pumps to the raised square pads on the islands and a lamp to the round pad in the middle, on their flat bases.",
                         "Price sign: stand the foot of its post in the slot in the concrete block with a drop of glue.",
                         "The rest stands by itself: set it out as you like."],
               views=_views(0.66, -8.0)),

    scene_pack("mainstreet", "Main Street Sidewalk", 1,
               "The street furniture of a small-town Main Street, about 1910 to 1950. A four-sided post clock with a panelled pedestal, "
               "a domed crown and four separate black and white dials; a newsstand with papers stacked on the counter, three rows of "
               "magazines behind and a NEWS board on its roof; a popcorn vendor's cart with spoked wheels and popcorn in the glass; a "
               "granite horse trough and drinking fountain with a lion's-head spout, a basin for people, a low bowl for dogs, and "
               "water; a striped barber pole and a penny weighing scale (both stand against a shop front); three fire hydrants in two "
               "patterns; a fire alarm box on its post; two letter boxes; four parking meters; a city bench; a cast-iron litter "
               "basket; and two spiral box trees in slatted planters. No town, agency or maker is named.",
               [_p("Post-clock", T.post_clock, "Mistletoe Green", 1),
                {**_p("Post-clock-dial", T.clock_dial, "Black", 4, (T.DIAL_Z, "Ivory White"), "the rim, hours and hands black, the face ivory"), **STAND},
                _p("Newsstand", T.newsstand, "Mistletoe Green", 1, (T.COUNTER_Z, "Ivory White"), "the counter green, the papers and the walls above ivory"),
                _p("Newsstand-roof", T.news_roof, "Red", 1),
                _p("Popcorn-cart", T.popcorn_cart, "Red", 1, (T.COUNTER_Z, "Sunflower Yellow"), "the cart red, the popcorn case yellow"),
                _p("Popcorn-cart-roof", T.popcorn_roof, "Red", 1),
                _p("Horse-trough-fountain", T.horse_trough, "Light Gray", 1),
                _p("Horse-trough-water", T.trough_water, "Dark Blue", 1),
                {**_p("Barber-pole", T.barber_pole, "White", 1, (T.ENAMEL_Z, "Red"), "the pole white, the stripes and collars red"), **STAND},
                {**_p("Penny-scale", T.penny_scale, "White", 1, (T.ENAMEL_Z, "Red"), "the case white, the dial, lettering and platform red"), **STAND},
                _p("Fire-hydrant-domed", T.hydrant_dome, "Light Gray", 2, (T.PAD_Z, "Red"), "the concrete pad gray, the hydrant red"),
                _p("Fire-hydrant-fluted", T.hydrant_fluted, "Light Gray", 1, (T.PAD_Z, "Red"), "the concrete pad gray, the hydrant red"),
                _p("Fire-alarm-post", T.fire_alarm, "Light Gray", 1, (T.PAD_Z, "Red"), "the concrete pad gray, the post and box red"),
                _p("Letter-box", T.mailbox, "Dark Blue", 2),
                {**_p("Parking-meter", T.parking_meter, "Silver", 4), **STAND},
                _p("City-bench", T.city_bench, "Light Gray", 1, (T.SEAT_Z, "Caramel"), "the concrete piers gray, the boards caramel"),
                _p("Litter-basket", T.litter_basket, "Mistletoe Green", 1),
                _p("Box-tree-planter", T.box_tree, "Cocoa Brown", 2, (T.TUB_Z, "Mistletoe Green"), "the planter brown, the tree green")],
               "36.99", "HO Scale Main Street Set 27 pc | Post Clock Newsstand Popcorn Cart Barber Pole Hydrants Horse Trough | Printed in Color | 1:87",
               ["ho scale main street", "street clock", "ho newsstand", "barber pole", "fire hydrant", "parking meter", "popcorn cart",
                "horse trough", "street furniture"] + TAIL,
               dict(ebay="HO Scale Main Street 27 pc Post Clock Newsstand Popcorn Cart Barber Pole 1:87", era="1910s to 1950s"),
               T.SCENES["mainstreet"], T.STANDINS,
               assembly=["Post clock: glue a dial into the round seat on each side of the head, its flat edge down.",
                         "Newsstand and popcorn cart: set each roof on its walls. The wall tops fit a groove under the newsstand's roof (the NEWS board to "
                         "the counter side), and the top of the popcorn case fits a pocket under the cart's.",
                         "Horse trough: lay the water in the trough, its square end to the fountain block.",
                         "The barber pole and the penny scale have flat backs to stand against a wall. The rest stands by itself."],
               views=_views(0.64, -6.0)),

    scene_pack("smithy", "Blacksmith and Wagon Yard", 1,
               "A country blacksmith's shop floor and the wagon yard beside it, about 1870 to 1930. The brick forge with its arched ash "
               "pit, banked coals and riveted iron hood; the great bellows, pleated and studded, on a timber frame with its rocker pole "
               "and pull chain; an anvil on an iron-bound stump and another on a timber crib with a cone mandrel; a slack tub; a tool "
               "board hung with tongs, hammers and horseshoes; a workbench with a leg vise; a three-roll tire bender with a tire half "
               "rolled; a heaped coal bin; and a treadle grindstone. In the yard: a wagon box on two sawhorses, a farm wagon's running "
               "gear on cribbing, four painted wheels in a rack, two loose wheels, a new wheel on the tiring platform, a hitching rail "
               "with its water trough, and a BLACKSMITH sign.",
               [_p("Forge", B.forge, "Brown", 1, (B.HEARTH_Z, "Black"), "the brick hearth brown, the coals and iron hood black"),
                _p("Great-bellows", B.bellows, "Cocoa Brown", 1, (B.FRAME_Z, "Caramel"), "the frame brown, the leather and boards caramel"),
                _p("Anvil-on-stump", B.anvil_stump, "Cocoa Brown", 1, (B.IRON_Z, "Black"), "the stump brown, the anvil black"),
                _p("Anvil-on-crib", B.anvil_crib, "Cocoa Brown", 1, (B.IRON_Z, "Black"), "the timbers brown, the anvil and cone black"),
                _p("Coal-bin", B.coal_bin, "Cocoa Brown", 1, (B.IRON_Z, "Black"), "the bin brown, the coal and shovel black"),
                _p("Slack-tub", B.slack_tub, "Cocoa Brown", 1),
                _p("Slack-tub-water", B.tub_water, "Dark Blue", 1),
                {**_p("Tool-board", B.tool_board, "Caramel", 1, (B.BOARD_Z, "Black"), "the boards caramel, the tools, shelf and feet black"), **STAND},
                _p("Workbench", B.workbench, "Cocoa Brown", 1, (B.BENCH_Z, "Black"), "the bench brown, the vise and tools black"),
                _p("Tire-bender", B.tire_bender, "Cocoa Brown", 1, (B.BENCH_Z, "Black"), "the bench brown, the machine black"),
                _p("Grindstone", B.grindstone, "Cocoa Brown", 1, (B.FRAME_Z, "Light Gray"), "the frame brown, the stone and crank gray"),
                _p("Wagon-box", B.wagon_box, "Mistletoe Green", 1),
                _p("Sawhorse", B.trestle, "Caramel", 2, note="prints upside down"),
                _p("Wagon-running-gear", B.running_gear, "Cocoa Brown", 1, (B.CRIB_Z, "Red"), "the cribbing brown, the gear red"),
                _p("Wheel-rack", B.wheel_rack, "Cocoa Brown", 1, (B.CRIB_Z, "Red"), "the rack brown, the wheels red"),
                _p("Wagon-wheel", B.wagon_wheel, "Red", 2),
                _p("Tiring-platform", B.tiring_platform, "Light Gray", 1, (B.BOARD_Z, "Caramel"), "the stone gray, the new wheel caramel"),
                _p("Hitching-rail-trough", B.hitching_rail, "Cocoa Brown", 1),
                _p("Hitching-trough-water", B.hitch_water, "Dark Blue", 1),
                {**_p("Blacksmith-sign", B.smith_sign, "Caramel", 1, (B.BOARD_Z, "Black"), "the board caramel, the lettering and feet black"), **STAND}],
               "36.99", "HO Scale Blacksmith Shop Set 22 pc | Forge Bellows Anvils Tool Board Wagon Wheels Wagon Box Sign | Printed in Color | 1:87",
               ["ho scale blacksmith", "blacksmith shop", "ho wagon wheels", "forge and anvil", "farm wagon parts", "old west diorama",
                "hitching rail", "wagon yard", "western scenery"] + TAIL,
               dict(ebay="HO Scale Blacksmith Shop 22 pc Forge Bellows Anvils Wagon Wheels Tools Sign 1:87", era="1870s to 1930s"),
               B.SCENES["smithy"], B.STANDINS,
               assembly=["Bellows: stand it beside the forge with its nozzle to the brickwork.",
                         "Drop the round piece of water into the slack tub and the long one into the hitching-rail trough, on a thin film of glue.",
                         "Wagon box: stand the two sawhorses on their feet, about 22 mm apart, and glue the flat floor of the box across them.",
                         "The loose wheels lean on the box or a wall, or lie flat. The rest stands by itself."],
               views=_views(0.74, -6.0)),
])
