"""Pack entries for the heavy equipment and construction flatcar loads (geometry in hoarch.flatloads10, 10b and 10c), made for the
0.2 mm nozzle (LOADS_HEAVY.md). Real freight only, sized from published specifications. Same schema as hoarch.loads2;
hoarch.packs merges them in. Generic equipment: no maker's names, model numbers or marks."""
from . import flatloads10 as H
from . import flatloads10b as B
from . import flatloads10c as C
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**H.SCENES, **B.SCENES, **C.SCENES}[key], **{"join": True, **k})       # (join: pieces glue to each other)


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
])
