"""Pack entries for the heavy equipment and construction flatcar loads (geometry in hoarch.flatloads10 and 10b to 10f), made for the
0.2 mm nozzle (LOADS_HEAVY.md). Real freight only, sized from published specifications. Same schema as hoarch.loads2;
hoarch.packs merges them in. Generic equipment: no maker's names, model numbers or marks."""
from . import flatloads10 as H
from . import flatloads10b as B
from . import flatloads10c as C
from . import flatloads10d as D
from . import flatloads10e as E
from . import flatloads10f as G
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    for pc in a[3]:                                                        # colour changes fall on whole 0.2 mm steps
        ch = pc.get("change")
        assert not ch or abs(ch[0] / 0.2 - round(ch[0] / 0.2)) < 1e-6, (key, pc["name"], ch)
    return _load(key, *a, scene={k: v for m in (H, B, C, D, E, G) for k, v in m.SCENES.items()}[key], **{"join": True, **k})       # (join: pieces glue to each other)


_NOTE = " Made for the 0.2 mm nozzle. Generic equipment: no maker's marks."
_WOOD, _CAT = "Cocoa Brown", "Sunflower Yellow"

PACKS10 = dict([
    _L("dumpbody", "Haul Truck Dump Body Load", 1,
       "The bed of a 55-ton mine haul truck, too wide for the highway, on its way to the pit by rail. The body is 20 ft long inside "
       "and 12 ft wide, ribbed outside, with liner plates and wear bars inside, box rails, lifting lugs and hinge ears. It sits on "
       "bearing timbers with its cab canopy in place, and chains with ratchet binders hold both ends. The truck's rear axle follows "
       "on its own skid, with the brake drums, studded hubs, planetary covers and input flange. The last skid carries the two hoist "
       "cylinders and a pair of suspension struts under steel bands. It rides 14 ft 5 in wide, a high and wide load on a 60 ft flat." + _NOTE,
       [_p("Dump-body", H.dump_body, _WOOD, 1, (H.DB_Z, _CAT), "timbers brown, the body yellow"),
        _p("Cab-canopy", H.canopy, _CAT, 1, None, "yellow, printed upside down"),
        _p("Rear-axle", H.rear_axle, _WOOD, 1, (H.RA_Z, "Titan Gray"), "skid brown, the axle gray"),
        _p("Hoist-cylinders", H.hoist_skid, _WOOD, 1, (H.HC_Z, "Silver"), "skid brown, the cylinders silver"),
        _p("Tie-down-chains", H.body_chains, "Black", 2, None, "black")],
       "44.99", "HO Scale Haul Truck Dump Body Load | Mining Truck Bed, Rear Axle, Hoist Cylinders | Flatcar Load | 1:87",
       ["haul truck bed", "dump truck body", "mining truck", "mining equipment", "heavy equipment", "oversize load", "construction load",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Haul Truck Dump Body Load Mining Truck Bed Axle Flatcar Load 1:87",
            car="a 60 ft flatcar", era="Modern (1970s-present)", colors="Yellow, Gray, Silver, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 20, 60, 0.66, [0, 0, 0]], rear=[150, 26, 60, 0.7, [0, 0, 0]], close=[-34, 26, 60, 0.42, [-42, 0, 4]], axle=[-24, 22, 60, 0.33, [60, 0, 2]]),
       base_note="The canopy prints upside down and the chains flat; everything else prints upright.",
       assembly=["Glue the canopy to the top of the body's front wall: it drops over the two pegs.",
                 "Glue the body's timbers to the deck, then a chain at each end, the plain bar against the end timber and the plates toward the car's edges.",
                 "Glue the axle and cylinder skids to the deck ahead of the canopy."]),
    _L("dozer", "Dozer Blade and Tracks Load", 1,
       "A mine dozer taken apart to ride the rails, the way big ones ship. The 22 ft U-blade stands on timbers, wings forward, with its bolted cutting "
       "edge, end bits and slotted spill guard, and full box framing up the back. Both track assemblies are here: 44 shoes a side "
       "with their grousers on a linked chain, and inside each one a yellow roller frame with idler, sprocket, rollers and spring housing. "
       "They stand in cut chocks under two chains with ratchet binders. A skid carries the three-shank ripper with its shanks pulled, "
       "and the push arms ride behind the blade." + _NOTE,
       [_p("U-blade", B.dozer_blade, _WOOD, 1, (B.BL_Z, _CAT), "timbers brown, the blade yellow"),
        _p("Track", B.track_chain, "Iron Gray Metallic", 2, None, "iron gray"),
        _p("Roller-frame-left", B.roller_frame, _CAT, 1, None, "yellow; fits inside a track"),
        _p("Roller-frame-right", B.roller_frame_right, _CAT, 1, None, "yellow; the mirror image, for the other track"),
        _p("Track-timbers", B.track_skid, _WOOD, 1, None, "brown"),
        _p("Track-chains", B.track_over_chain, "Black", 2, None, "black"),
        _p("Ripper", B.ripper, _WOOD, 1, (B.RP_Z, _CAT), "skid brown, the ripper yellow"),
        _p("Push-arms", B.push_arms, _WOOD, 1, (B.PA_Z, _CAT), "skid brown, the arms yellow"),
        _p("Blade-chain", B.blade_chain, "Black", 1, None, "black")],
       "44.99", "HO Scale Bulldozer Blade and Tracks Load | U-Blade, Track Assemblies, Ripper | Flatcar Load | 1:87",
       ["bulldozer blade", "dozer tracks", "mining equipment", "heavy equipment", "earthmoving", "ripper", "construction load",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Bulldozer Blade Tracks Ripper Heavy Equipment Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Modern (1960s-present)", colors="Yellow, Iron Gray, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-24, 18, 60, 0.68, [0, 0, 0]], rear=[154, 24, 60, 0.7, [0, 0, 0]], close=[-20, 18, 60, 0.3, [38, 0, 3]]),
       base_note="The tracks and roller frames print on their sides and the chains flat; everything else prints upright.",
       assembly=["Drop the left roller frame into one track and the right one into the other, flat sides down on the table, and glue round the edge.",
                 "Stand the tracks in the timbers' channels between the chocks, flat sides facing each other and both toothed sprockets at the same end, and glue them.",
                 "Stand the two tall chains over the tracks and glue their plates to the deck's edges.",
                 "Glue the blade to the deck with the push arms behind it, the flat chain at its end and the ripper past the tracks."]),
    _L("craneboom", "Crane Boom Load", 1,
       "A crawler crane's lattice boom knocked down for the next job. The 28 ft heel section with its plated foot, a 20 ft insert and "
       "the top section with five hoist sheaves lie side by side on dunnage, laced on all four faces, with pin lugs at the corners and the "
       "pendant straps stowed on top. Three chains with ratchet binders go over the lot. One skid carries the 100-ton hook block "
       "and the headache ball, and another carries the wire rope pendants, coiled and tied. For a 50 ft flat." + _NOTE,
       [_p("Boom-heel", C.boom_heel, "Red", 1, None, "red"), _p("Boom-heel-top", C.heel_lid, "Red", 1, None, "red; the heel's top face"),
        _p("Boom-insert", C.boom_insert, "Red", 1, None, "red"), _p("Boom-insert-top", C.insert_lid, "Red", 1, None, "red; the insert's top face"),
        _p("Boom-head", C.boom_top, "Red", 1, None, "red"), _p("Boom-head-top", C.top_lid, "Red", 1, None, "red; the head section's top face"),
        _p("Dunnage", C.boom_dunnage, _WOOD, 1, None, "brown"),
        _p("Chains", C.boom_chain, "Black", 3, None, "black"),
        _p("Hook-block", C.hook_block, _WOOD, 1, (C.HB_Z, _CAT), "skid brown, the block and ball yellow"),
        _p("Pendants", C.pendant_skid, _WOOD, 1, (C.RG_Z, "Silver"), "skid brown, the wire rope silver")],
       "44.99", "HO Scale Crane Boom Load | Lattice Boom Sections, Hook Block, Rigging, Chains | Flatcar Load | 1:87",
       ["crane boom", "lattice boom", "crawler crane", "crane hook block", "heavy equipment", "construction load", "crane parts",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Crane Boom Load Lattice Sections Hook Block Rigging Flatcar 1:87",
            car="a 50 ft flatcar", era="Transition / Modern (1950s-present)", colors="Red, Yellow, Silver, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-24, 18, 60, 0.68, [0, 0, 0]], rear=[154, 24, 60, 0.7, [0, 0, 0]], close=[-20, 20, 60, 0.32, [44, 0, 3]]),
       base_note="Each boom section prints as an open trough with its top face flat beside it.",
       assembly=["Glue each boom section's top face on, straps up: it drops between the end posts onto the side lacing.",
                 "Glue the dunnage to the deck and lay the sections on it: insert and heel end to end on the long side, the head section beside them.",
                 "Stand the three chains over the sections and glue their plates to the deck's edges.",
                 "Glue the hook block and pendant skids in the space past the sheaves."]),
    _L("dipper", "Mining Shovel Dipper Load", 1,
       "The business end of an electric mining shovel, unbolted for the trip to the mine. The 14 cubic yard dipper stands on its door frame "
       "on a plank skid, mouth up, with six teeth on their adapters, lip shrouds, wing plates and wear strips down the front. Behind it lies "
       "the dipper handle, a pair of 25 ft box legs with their rack teeth up and the torque tube between them, chained down on "
       "timbers. The dipper door with its hinge arms, snubbers and latch bar rides next, then the bail with its equalizer sheave. For a "
       "60 ft flat." + _NOTE,
       [_p("Dipper", D.shovel_dipper, "Red", 1, (D.DP_Z, "Silver"), "red, the teeth silver"),
        _p("Dipper-skid", D.dipper_skid, _WOOD, 1, None, "brown"),
        _p("Dipper-handle", D.dipper_handle, _WOOD, 1, (D.DH_Z, "Titan Gray"), "timbers brown, the handle gray"),
        _p("Dipper-door", D.dipper_door, _WOOD, 1, (D.DD_Z, "Red"), "skid brown, the door red"),
        _p("Bail", D.dipper_bail, _WOOD, 1, (D.BA_Z, "Red"), "skid brown, the bail red"),
        _p("Handle-chains", D.handle_chain, "Black", 2, None, "black"),
        _p("End-chain", B.blade_chain, "Black", 1, None, "black")],
       "44.99", "HO Scale Mining Shovel Dipper Load | Shovel Bucket, Handle, Door, Bail | Flatcar Load | 1:87",
       ["shovel dipper", "mining shovel", "shovel bucket", "mining equipment", "heavy equipment", "open pit mine", "mine load",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Mining Shovel Dipper Bucket Handle Door Heavy Flatcar Load 1:87",
            car="a 60 ft flatcar", era="Transition / Modern (1950s-present)", colors="Red, Silver, Gray, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 20, 60, 0.66, [0, 0, 0]], rear=[152, 26, 60, 0.7, [0, 0, 0]], close=[-34, 28, 60, 0.36, [-62, 0, 8]], door=[-28, 34, 60, 0.32, [64, 0, 2]]),
       base_note="The dipper prints standing on its door frame, teeth up, and the chains print flat; everything else prints as it rides.",
       assembly=["Glue the dipper to its skid between the two cleats, then the skid to the deck with the teeth toward the car's end.",
                 "Glue the handle's timbers behind it, forked ends away from the dipper, and stand the two chains over the legs.",
                 "Glue the door and bail skids to the deck, and the flat chain in front of the dipper."]),
    _L("dragline", "Dragline Bucket Load", 1,
       "A 15 cubic yard dragline bucket and everything it hangs from. The bucket rides on its own shoes with the arch over its mouth, five "
       "teeth on the lip, drag hitches at the cheeks and hoist trunnions on the sides, chained at its heel. On the first skid the "
       "rigging is laid out: the spreader bar, the hoist chains up to the dump block, and two heavy drag chains folded back on "
       "themselves. The boom point sheaves are stacked in pairs on the next, and a low crate carries spare teeth and adapters. For a "
       "50 ft flat." + _NOTE,
       [_p("Bucket", D.drag_bucket, "Titan Gray", 1, (D.DG_Z, "Maroon Red"), "shoes, lip and teeth gray, the bucket maroon"),
        _p("Rigging", D.drag_rigging, _WOOD, 1, (D.RK_Z, "Iron Gray Metallic"), "skid brown, the chains iron gray"),
        _p("Point-sheaves", D.point_sheaves, _WOOD, 1, (D.SH_Z, "Titan Gray"), "skid brown, the sheaves gray"),
        _p("Tooth-crate", D.tooth_crate, _WOOD, 1, (D.TC_Z, "Silver"), "crate floor brown, the teeth silver"),
        _p("End-chain", B.blade_chain, "Black", 2, None, "black")],
       "44.99", "HO Scale Dragline Bucket Load | Bucket, Drag Chains, Dump Block, Sheaves | Flatcar Load | 1:87",
       ["dragline bucket", "dragline", "mining equipment", "drag chains", "heavy equipment", "strip mine", "mine load",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Dragline Bucket Load Drag Chains Sheaves Mining Flatcar 1:87",
            car="a 50 ft flatcar", era="Transition / Modern (1950s-present)", colors="Maroon, Gray, Silver, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 22, 60, 0.66, [0, 0, 0]], rear=[152, 26, 60, 0.7, [0, 0, 0]], close=[24, 24, 60, 0.4, [-42, 0, 6]], rigging=[-24, 38, 60, 0.34, [22, 0, 2]]),
       base_note="The bucket prints upright on its shoes and the end chains print flat; everything else prints as it rides.",
       assembly=["Glue the bucket to the deck with its teeth toward the middle of the car and a flat chain at its heel.",
                 "Glue the rigging, sheave and tooth skids behind each other, and the second flat chain at the far end."]),
    _L("exboom", "Excavator Boom and Stick Load", 1,
       "The front end of a big excavator, off the machine for the move. The 25 ft gooseneck boom lies on its side across timbers with the stick "
       "cylinder on its back, doubler plates round the pins and the oil lines clipped down its flank. The 12 ft stick lies ahead of it "
       "with its bucket cylinder and links. The pair of boom cylinders are banded to a skid, then come the counterweight with its lifting "
       "eyes and a five-tooth rock bucket. Three chains with ratchet binders tie it down. For a 50 ft flat." + _NOTE,
       [_p("Boom", D.excavator_boom, "Pumpkin Orange", 1, None, "orange"), _p("Stick", D.excavator_stick, "Pumpkin Orange", 1, None, "orange"),
        _p("Timbers", D.exc_dunnage, _WOOD, 1, None, "brown"),
        _p("Boom-cylinders", D.boom_rams, _WOOD, 1, (D.CY_Z, "Silver"), "skid brown, the cylinders silver"),
        _p("Counterweight", D.counterweight, _WOOD, 1, (D.CW_Z, "Titan Gray"), "skid brown, the counterweight gray"),
        _p("Rock-bucket", D.rock_bucket, _WOOD, 1, (D.EX_Z, "Pumpkin Orange"), "skid brown, the bucket orange"),
        _p("Chain-boom-foot", D.exb_chain_a, "Black", 1, None, "black"), _p("Chain-boom-tip", D.exb_chain_b, "Black", 1, None, "black"),
        _p("Chain-stick", D.exb_chain_c, "Black", 1, None, "black")],
       "44.99", "HO Scale Excavator Boom and Stick Load | Boom, Counterweight, Cylinders, Bucket | Flatcar Load | 1:87",
       ["excavator boom", "excavator parts", "excavator bucket", "counterweight", "heavy equipment", "construction load", "digger parts",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Excavator Boom Stick Counterweight Bucket Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Modern (1980s-present)", colors="Orange, Gray, Silver, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-28, 28, 60, 0.64, [0, 0, 2]], rear=[152, 30, 60, 0.68, [0, 0, 0]], close=[-30, 30, 60, 0.38, [-50, 0, 3]], bucket=[-26, 26, 60, 0.32, [62, 0, 4]]),
       base_note="The boom and stick print on their sides, as they ride, and the chains print flat.",
       assembly=["Glue the timbers to the deck. Lay the boom on the five long ones, its foot at the car's end and its bend toward one side, and the stick on the three short ones.",
                 "Glue the cylinder skid beside the stick, then the counterweight and the bucket behind.",
                 "Stand the chains over the load and glue their plates to the deck's edges: one at the boom's foot, one at its tip, one over the stick and cylinders."]),
    _L("towercrane", "Tower Crane Load", 1,
       "A tower crane between jobs. Two lengths of mast, each a pair of 10 ft sections bolted together and laced on all four faces with the climbing ladder "
       "inside, lie side by side on timbers under two chains. The slewing unit rides on its own skid: a toothed ring, two slewing motors and "
       "the lugs for the jibs. Behind it stand the operator's cab with its dark glass, six concrete ballast blocks, and a skid with the "
       "hoist winch, the jib trolley, the hook and a coil of rope. For a 50 ft flat." + _NOTE,
       [_p("Mast", E.mast_section, _CAT, 2, None, "yellow"), _p("Mast-top", E.mast_lid, _CAT, 2, None, "yellow; the mast's fourth face"),
        _p("Mast-timbers", E.mast_dunnage, _WOOD, 1, None, "brown"), _p("Mast-chains", E.mast_chain, "Black", 2, None, "black"),
        _p("Slewing-unit", E.slewing_unit, _WOOD, 1, (E.SL_Z, _CAT), "skid brown, the slewing unit yellow"),
        _p("Cab", E.cab_shell, "Ivory White", 1, None, "white, printed roof down"), _p("Cab-glass", E.cab_glass, "Black", 1, None, "black; the block that fills the cab"),
        _p("Cab-timbers", E.cab_pallet, _WOOD, 1, None, "brown"),
        _p("Ballast", E.crane_ballast, _WOOD, 1, (E.BL_ZZ, "Light Gray"), "skid brown, the concrete light gray"),
        _p("Winch-and-trolley", E.crane_winch, _WOOD, 1, (E.HW_Z, _CAT), "skid brown, the machinery yellow")],
       "44.99", "HO Scale Tower Crane Load | Mast Sections, Slewing Ring, Cab, Ballast, Winch | Flatcar Load | 1:87",
       ["tower crane", "crane mast", "crane cab", "slewing ring", "heavy equipment", "construction load", "crane parts",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Tower Crane Load Mast Sections Cab Slewing Ring Flatcar 1:87",
            car="a 50 ft flatcar", era="Modern (1960s-present)", colors="Yellow, White, Gray, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 22, 60, 0.64, [0, 0, 2]], rear=[152, 26, 60, 0.7, [0, 0, 0]], close=[32, 24, 60, 0.42, [36, 0, 4]], mast=[-26, 24, 60, 0.36, [-50, 0, 4]]),
       base_note="Each mast prints as an open trough with its fourth face flat beside it. The cab prints on its roof; everything else prints as it rides.",
       assembly=["Glue each mast's fourth face on: it drops between the end posts onto the side lacing.",
                 "Slide the black glass block into the cab from below, narrow face to the front, and glue the cab to its timbers.",
                 "Glue the mast timbers to the deck, lay the masts on them and stand the two chains over both.",
                 "Glue the slewing unit, the cab, the ballast and the winch skid to the deck in that order."]),
    _L("fabsteel", "Fabricated Building Steel Load", 1,
       "The steel for one bay of a building, straight from the fabricator's shop in red oxide primer. Five 40 ft columns lie on the "
       "timbers with their base plates, stiffeners and bolt holes. Four floor beams ride on a second set of timbers above them, with coped "
       "ends and bolted clip angles, and three chains with ratchet binders go over both tiers. Behind the steel are two flights of pan stairs on a "
       "skid and a pallet of gusset plates and bolt kegs. For a 60 ft flat." + _NOTE,
       [_p("Columns", E.column_tier, "Brown", 1, None, "red oxide brown; five columns in one piece"), _p("Beams", E.beam_tier, "Brown", 1, None, "red oxide brown; four beams in one piece"),
        _p("Timbers", E.steel_dunnage, _WOOD, 2, None, "brown"), _p("Chains", E.steel_chain, "Black", 3, None, "black"),
        _p("Stairs", E.stair_flights, _WOOD, 1, (E.SC_Z, "Brown"), "skid brown, the stairs red oxide brown"),
        _p("Plates-and-bolts", E.bolt_pallet, _WOOD, 1, (E.BT_Z, "Titan Gray"), "skid brown, the plates and kegs gray")],
       "44.99", "HO Scale Fabricated Building Steel Load | Columns, Beams, Stairs, Bolt Kegs | Flatcar Load | 1:87",
       ["structural steel", "steel beams", "i beam load", "steel columns", "building steel", "construction load", "steel load",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Fabricated Structural Steel Load Columns Beams Stairs Flatcar 1:87",
            car="a 60 ft flatcar", era="Transition / Modern (1940s-present)", colors="Red oxide, Gray, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 24, 60, 0.64, [0, 0, 0]], rear=[152, 26, 60, 0.7, [0, 0, 0]], close=[-40, 26, 60, 0.36, [-60, 0, 4]], stairs=[-26, 30, 60, 0.32, [66, 0, 2]]),
       base_note="Each tier prints flat as one piece, its members tied where the timbers hide the ties. The chains print flat.",
       assembly=["Glue one set of timbers to the deck, then the columns, the second set of timbers and the beams, each lined up on the one below.",
                 "Stand the three chains over the steel between the timbers and glue their plates to the deck's edges.",
                 "Glue the stairs and the plate pallet to the deck behind the steel."]),
    _L("segments", "Tunnel Lining Segment Load", 1,
       "Precast concrete lining for a subway or water tunnel, 22 ft across outside, on its way from the casting yard. Eighteen curved segments ride "
       "hollow side up in six stacks of three on cut timber cradles, with hardwood spacers between them and a chain with ratchet "
       "binders over each pair of stacks. The bolt pockets, gasket grooves and lifting sockets are all there. Six tapered "
       "key segments follow on a skid, then a pallet of black rubber gasket frames and boxes of bolts. For a 50 ft flat." + _NOTE,
       [_p("Segment-stack", E.segment_stack, "Light Gray", 6, None, "light gray concrete; three segments in one piece"),
        _p("Spacer", E.segment_spacer, _WOOD, 12, None, "brown"), _p("Cradle", E.segment_cradle, _WOOD, 3, None, "brown"),
        _p("Chains", E.segment_chain, "Black", 3, None, "black"),
        _p("Key-segments", E.key_pallet, _WOOD, 1, (E.KP_Z, "Light Gray"), "skid brown, the concrete light gray"),
        _p("Gaskets-and-bolts", E.gasket_pallet, _WOOD, 1, (E.GP_Z, "Black"), "skid brown, the gaskets and boxes black")],
       "44.99", "HO Scale Tunnel Lining Segment Load | Precast Concrete Segments, Key Segments | Flatcar Load | 1:87",
       ["tunnel segments", "precast concrete", "concrete load", "tunnel lining", "subway construction", "construction load", "civil engineering",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Tunnel Lining Segment Load Precast Concrete Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Modern (1970s-present)", colors="Concrete gray, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 22, 60, 0.64, [0, 0, 2]], rear=[152, 26, 60, 0.7, [0, 0, 0]], close=[-34, 28, 60, 0.36, [-56, 0, 5]], keys=[-26, 28, 60, 0.32, [60, 0, 3]]),
       base_note="Each stack of three prints on edge as one piece and the chains print flat; everything else prints as it rides.",
       assembly=["Glue the three cradles to the deck, their timbers across the car.",
                 "Set two stacks side by side in each cradle, then slide the spacers through both stacks from the side, four to a pair. Turn a spacer end for end to fit the other side.",
                 "Stand a chain over each pair and glue its plates to the deck's edges.",
                 "Glue the key segment and gasket skids to the deck behind."]),
    _L("culvert", "Corrugated Culvert Load", 1,
       "Galvanized corrugated culvert, nested to save freight. Nine 10 ft lengths ride as three bundles, each with 94, 81 and 68 in pipe one inside "
       "another, every one with real spiral corrugations inside and out. They sit in cut and chocked timbers under six steel straps. A skid "
       "carries three sizes of coupling band with their bolts and lugs, and another a pair of flared end sections, one nested in the other. For a "
       "50 ft flat." + _NOTE,
       [_p("Nested-pipe", G.culvert_nest, "Silver", 3, None, "silver; three pipes in one piece"),
        _p("Pipe-cradle", G.culvert_cradle, _WOOD, 3, None, "brown"), _p("Strap", G.culvert_strap, "Black", 6, None, "black"),
        _p("Coupling-bands", G.band_skid, _WOOD, 1, (G.CB_Z, "Silver"), "skid brown, the bands silver"),
        _p("End-section-large", G.end_section_big, "Silver", 1, None, "silver"), _p("End-section-small", G.end_section_small, "Silver", 1, None, "silver"),
        _p("End-section-skid", G.flare_skid, _WOOD, 1, None, "brown")],
       "44.99", "HO Scale Corrugated Culvert Load | Nested Galvanized Pipe, Bands, End Sections | Flatcar Load | 1:87",
       ["culvert pipe", "corrugated pipe", "steel pipe load", "galvanized pipe", "drainage pipe", "construction load", "road construction",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Corrugated Culvert Pipe Load Nested Galvanized Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Transition / Modern (1950s-present)", colors="Galvanized silver, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 22, 60, 0.64, [0, 0, 2]], rear=[152, 26, 60, 0.7, [0, 0, 0]], close=[28, 24, 60, 0.42, [38, 0, 4]], pipe=[-52, 18, 60, 0.32, [-62, 0, 8]]),
       base_note="The pipe and the end sections print standing on end and the straps print flat; everything else prints as it rides.",
       assembly=["Glue the three cradles to the deck and lay a bundle of pipe in each, the smaller pipes lying at the bottom.",
                 "Stand two straps over each bundle, outside the chocks, and glue their plates to the deck.",
                 "Glue the end section skid to the deck, the large end section on it flat side down, and the small one inside the large one."]),
    _L("cornhead", "Combine Corn Head Load", 1,
       "Two 8-row corn heads headed for the dealer before harvest, each lashed to its own shipping skid and set back to back so both sides show. "
       "Nine long snouts reach out in front of every head, with the row units between them: deck plates, slots and gathering chains with "
       "their lugs. Behind them is the cross auger, its flights wound both ways to the feeder opening, and on the back the ribs, drive "
       "shaft and gearboxes. The combine's pair of dual wheels rides at the end, lugged tires and all. For a 50 ft flat." + _NOTE,
       [_p("Head-frame", G.corn_frame, _WOOD, 2, (G.CH_Z, "Red"), "skid brown, the head red"),
        _p("Row-units", G.corn_snouts, "Silver", 2, (G.CR_Z, "Black"), "deck plates silver, the snouts black"),
        _p("Head-chains", G.head_chain, "Black", 4, None, "black"),
        _p("Wheel-skid", G.wheel_skid, _WOOD, 1, None, "brown"), _p("Tire", G.combine_tire, "Black", 2, None, "black"),
        _p("Wheel", G.wheel_disc, "Ivory White", 2, None, "white; drops into a tire"), _p("Wheel-chain", G.wheel_chain, "Black", 1, None, "black")],
       "44.99", "HO Scale Combine Corn Head Load | Two 8-Row Heads, Dual Wheels, Skids | Farm Flatcar Load | 1:87",
       ["corn head", "combine header", "farm equipment", "farm machinery", "harvest equipment", "ag equipment", "tractor tires",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Combine Corn Head Load Farm Equipment Dual Wheels Flatcar 1:87",
            car="a 50 ft flatcar", era="Modern (1970s-present)", colors="Red, Black, Silver, White, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 28, 60, 0.64, [0, 0, 0]], rear=[152, 28, 60, 0.7, [0, 0, 0]], close=[-30, 34, 60, 0.42, [-40, 0, 4]], wheels=[-30, 30, 60, 0.3, [66, 0, 3]]),
       base_note="Everything prints flat on its base, the tires on their sides and the chains flat.",
       assembly=["Glue a set of row units to the skid in front of each head, snouts forward, its back edge against the auger trough.",
                 "Stand a chain at each end of a head: the long side runs down between the last two snouts, the short side down the back into the notch.",
                 "Glue the heads to the deck facing opposite ways.",
                 "Drop a wheel into each tire, studs up, stack the pair on its skid, and stand the chain over them."]),
    _L("rail", "Bundled Rail Load", 1,
       "Sixty new 39 ft rails for the track gang. They ride heads up in four tiers of fifteen, every rail with its own base, web and "
       "head, bolt holes at the ends and the ends a little uneven, with wood strips between the tiers. Five pairs of side stakes "
       "with boards across the tops hold the stack on its timbers. The hardware comes along on two skids: tie plates in stacks, "
       "banded joint bars, and 24 kegs of spikes, three of them open. For a 50 ft flat." + _NOTE,
       [_p("Rail-tier", G.rail_tier, "Titan Gray", 3, (G.RL_H, _WOOD), "rail gray, the wood strips brown; fifteen rails in one piece"),
        _p("Rail-tier-top", G.rail_tier_top, "Titan Gray", 1, None, "gray; the top tier, without strips"),
        _p("Rail-timbers", G.rail_dunnage, _WOOD, 1, None, "brown"), _p("Stakes", G.rail_stakes, _WOOD, 5, None, "brown"),
        _p("Tie-plates", G.plate_skid, _WOOD, 1, (G.TP_Z, "Titan Gray"), "skid brown, the plates and joint bars gray"),
        _p("Spike-kegs", G.keg_skid, _WOOD, 1, (G.SK_Z, "Desert Tan"), "skid brown, the kegs tan")],
       "44.99", "HO Scale Bundled Rail Load | 60 Rails, Tie Plates, Spike Kegs, Joint Bars | MOW Flatcar Load | 1:87",
       ["rail load", "track materials", "mow load", "maintenance of way", "railroad rail", "tie plates", "spike kegs",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Bundled Rail Load Tie Plates Spike Kegs MOW Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Steam / Transition / Modern (1900s-present)", colors="Steel gray, Tan, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 24, 60, 0.64, [0, 0, 0]], rear=[152, 26, 60, 0.7, [0, 0, 0]], close=[-46, 24, 60, 0.32, [-64, 0, 4]], hardware=[-26, 32, 60, 0.3, [66, 0, 2]]),
       base_note="Each tier prints as one piece, bases down. The stakes print flat.",
       assembly=["Glue the timbers to the deck and stack the tiers on them, turning every other tier end for end, with the plain tier on top.",
                 "Stand the five stake frames over the stack between the timbers and glue their feet to the deck's edges.",
                 "Glue the tie plate and spike keg skids to the deck at the end."]),
])
