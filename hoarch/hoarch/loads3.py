"""Pack entries for the third series of flatcar loads (geometry in hoarch.flatloads3), made for the
0.2 mm nozzle (LOADS_BATCH3.md). Same schema as hoarch.loads2; hoarch.packs merges them in."""
from . import flatloads3 as G
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene=G.SCENES[key], **k)

PACKS3 = dict([
    _L("drivers", "Steam Locomotive Driver Load", 2,
          "Four 63 in driver sets for a heavy Mikado, on their way to or from the back shop on a 50 ft flatcar: sixteen "
          "spokes to a wheel, rounded on their faces, the crescent counterweights with their lead plugs, the crank pins "
          "quartered and the main set with its return cranks, tire faces, hubs and crank pins in bright steel; the "
          "journals resting on cribbed cradles with wedges; and both sides' main and side rods banded to a pallet, every "
          "rod fluted and every eye bushed in brass. Made for the 0.2 mm nozzle.",
          [_p("Driver", G.driver, "Black", 6, (G.DR_CHANGE, "Silver"), "tire face, hub and crank pin silver"),
           _p("Main-driver", G.main_driver, "Black", 2, (G.DR_CHANGE, "Silver"), "with the return crank"),
           _p("Axle", G.driver_axle, "Iron Gray Metallic", 4, None, "lies on its flat"),
           _p("Cradle", G.driver_cradle, "Cocoa Brown", 1, None, "cribbing for all four sets"),
           _p("Rod-pallet", G.rod_pallet, "Cocoa Brown", 1, (G.ROD_PALLET, "Silver"), "main and side rods on their pallet")],
          "29.99", "HO Scale Steam Locomotive Driver Sets and Rods | Back Shop Flatcar Load | Printed in Color | 1:87",
          ["steam locomotive", "driving wheels", "locomotive drivers", "back shop", "steam era", "roundhouse",
           "locomotive parts", "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Steam Locomotive Driver Sets and Rods Flatcar Load 1:87 Back Shop",
               car="a 50 ft flatcar, or a back shop scene", era="Steam (1900s-1950s)",
               colors="Black, Silver, Steel Gray, Brown", ship=6.0, pack=1.50),
          base_note="The wheels print flat on their inner faces, the axles on their flats, the cradle and the rod pallet "
                    "flat.",
          assembly=["Axles: each axle's ends go into two drivers' sockets. Turn the right-hand wheel so its crank pin is a "
                    "quarter turn ahead of the left-hand one (quartered, as on the locomotive), then glue.",
                    "The main drivers (with the return cranks) go on one axle together.",
                    "Lay each set on the cradle: the journals' flats sit on the blocks between the wedges. Glue them there.",
                    "The rod pallet goes at the end of the car."]),
    _L("castings", "Truck Side Frame and Bolster Load", 1,
          "A foundry's shipment of new 70-ton freight car truck castings for a 40 ft flatcar: thirty-two cast side frames "
          "in stacks of four, each with its bolster window, lightening openings, pedestal jaws with wear plates, "
          "friction-wedge column guides, brake hanger lugs and pattern plate, rimmed all round; and sixteen fish-belly "
          "bolsters bundled two layers deep, with centre plates, side bearings, gibs and pockets. All on dunnage. Made for "
          "the 0.2 mm nozzle.",
          [_p("Side-frame-stacks", G.side_frame_stacks, "Cocoa Brown", 4, (G.SF_DUN, "Black"), "two stacks of four on dunnage"),
           _p("Bolster-bundle", G.bolster_bundle, "Cocoa Brown", 2, (G.SF_DUN, "Black"), "eight bolsters on dunnage")],
          "24.99", "HO Scale Freight Car Truck Side Frames and Bolsters | Foundry Castings Flatcar Load | Printed | 1:87",
          ["truck side frames", "freight car trucks", "bolsters", "foundry", "castings", "car shop", "steel castings",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Freight Car Truck Side Frames and Bolsters Foundry Flatcar Load 1:87",
               car="a 40 ft flatcar or a gondola", era="Transition / Modern (1950s-present)", colors="Black, Brown",
               ship=5.5, pack=1.25),
          base_note="Each stack and bundle stands on three dunnage strips; the castings above lie flat."),
    _L("bop", "Blowout Preventer Load", 1,
          "A wellhead blowout preventer stack, broken down for shipment on an oilfield skid for a 40 ft flatcar: the "
          "annular preventer with its bolted head and domed top on a shipping plate, a double ram preventer with stacked "
          "bonnets, operators and lock housings, the drilling spool with its choke and kill lines (a manual gate valve "
          "with a dished handwheel and a hydraulic one each side), and a single ram; every flange studded and nutted, "
          "twenty studs to a flange. Oilfield red. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("BOP-skid", G.bop_skid, "Cocoa Brown", 1, (G.BOP_SKID, "Black"), "timber runners, then the steel deck"),
           _p("Annular", G.bop_annular, "Red", 1),
           _p("Double-ram", G.bop_double, "Red", 1),
           _p("Drilling-spool", G.bop_spool, "Red", 1),
           _p("Single-ram", G.bop_single, "Red", 1)],
          "34.99", "HO Scale Blowout Preventer BOP Stack | Oilfield Drilling Flatcar Load | Printed in Color | 1:87",
          ["blowout preventer", "oilfield", "drilling rig", "bop stack", "oil and gas", "wellhead", "fracking",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Blowout Preventer BOP Stack Oilfield Flatcar Load 1:87 Drilling Rig",
               car="a 40 ft flatcar, or an oilfield or pipe yard scene", era="Modern (1970s-present)",
               colors="Red, Black, Brown", ship=5.5, pack=1.25),
          base_note="The skid stands on five timber runners; each preventer on its bottom flange and its stands.",
          assembly=["Glue the four preventers on the skid's deck in a row, the rams' operators along the car: annular, "
                    "double ram, drilling spool, single ram."]),
    _L("xtrees", "Wellhead Christmas Tree Load", 1,
          "Six completed wellhead trees laid on steel saddles over timber blocks for a 40 ft flatcar, as they ship to the "
          "well: tubing head adapter, lower and upper master valves, the studded flow cross with its wing valve, "
          "adjustable choke and outlet flange, the kill side blind flange, swab valve and tree cap with its gauge; every "
          "valve stem up with its handwheel, and on three of the trees a pneumatic safety valve on the upper master and "
          "a hydraulic wing valve. Every flange joint studded and nutted. Made for the 0.2 mm nozzle.",
          [_p("Tree", G.xtree, "Cocoa Brown", 3, (G.XT_SILL, "Cobalt Blue"), "manual valves"),
           _p("Tree-SSV", G.xtree_ssv, "Cocoa Brown", 3, (G.XT_SILL, "Cobalt Blue"), "safety valve and hydraulic wing valve")],
          "27.99", "HO Scale Wellhead Christmas Trees 6 pc | Oilfield Valve Flatcar Load | Printed in Color | 1:87",
          ["christmas tree", "wellhead", "oilfield", "frac", "gas well", "valves", "oil and gas", "flatcar load",
           "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Wellhead Christmas Tree Valves Oilfield Flatcar Load 6 pc 1:87",
               car="a 40 ft flatcar, or a wellsite or pipe yard", era="Modern (1950s-present)", colors="Blue, Brown",
               ship=5.5, pack=1.25),
          base_note="Each tree lies on its timber pad, its flanges on steel saddles."),
    _L("mast", "Drilling Mast Section Load", 1,
          "Two open-face land-rig mast sections for a 50 ft flatcar, lying on their backs on timber sills: angle legs at "
          "the four corners, Warren lacing with struts on the back and both sides, gusset plates and pin ears at the "
          "section ends, a ladder up the back, and on the upper section the racking board brackets with the folded "
          "fingerboard strapped inside. Made for the 0.2 mm nozzle.",
          [_p("Mast-lower", G.mast_lower, "Sunflower Yellow", 1, None, "100 mm section"),
           _p("Mast-upper", G.mast_upper, "Sunflower Yellow", 1, None, "with the racking board"),
           _p("Mast-sill", G.mast_dunnage, "Cocoa Brown", 5)],
          "26.99", "HO Scale Drilling Rig Mast Sections | Oilfield Lattice Derrick Flatcar Load | Printed | 1:87",
          ["drilling rig", "rig mast", "derrick", "oilfield", "lattice", "oil and gas", "drilling", "flatcar load",
           "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Drilling Rig Mast Sections Oilfield Lattice Derrick Flatcar Load 1:87",
               car="a 50 ft flatcar", era="Modern (1950s-present)", colors="Yellow, Brown", ship=6.0, pack=1.50),
          base_note="The sections print on their backs, every brace standing up or lying flat; the sills are loose timbers.",
          assembly=["Glue the five sills across the deck, then the sections on them, backs down."]),
    _L("pumpjack", "Pumpjack Load", 1,
          "A beam pumping unit knocked down for a 60 ft flatcar, as it ships to the lease: the base with the gearbox on "
          "its subbase (split flange, ribs, bearing bosses), both cranks hanging with their counterweights, the belt guard "
          "with its expanded-metal face, the motor on its slide rails, and the Samson post strapped on the base's front; "
          "the walking beam with its saddle and equalizer bearings, the horsehead with its wireline groove, and the "
          "pitman arms on the equalizer, all on timber blocking. Made for the 0.2 mm nozzle.",
          [_p("Base-and-gearbox", G.pj_base, "Black", 1, (G.PJ_BASE, "Mistletoe Green"), "base black, the unit green above"),
           _p("Samson-post", G.pj_samson, "Mistletoe Green", 1, None, "front frame with the rear leg and ladder"),
           _p("Walking-beam", G.pj_beam, "Mistletoe Green", 1),
           _p("Horsehead", G.pj_horsehead, "Mistletoe Green", 1),
           _p("Pitman-arms", G.pj_pitmans, "Mistletoe Green", 1),
           _p("Blocking", G.pj_dunnage, "Cocoa Brown", 3)],
          "39.99", "HO Scale Pumpjack Oil Well Pumping Unit | Knocked Down Oilfield Flatcar Load | Printed | 1:87",
          ["pumpjack", "pumping unit", "oil well", "oilfield", "horsehead", "oil and gas", "texas oil", "flatcar load",
           "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Pumpjack Oil Well Pumping Unit Knocked Down Flatcar Load 1:87",
               car="a 60 ft flatcar", era="Any (1930s-present)", colors="Green, Black, Brown", ship=6.5, pack=1.75),
          base_note="The base prints upright; the beam, horsehead, Samson post and pitmans lie flat.",
          assembly=["Base on the deck at one end; the Samson post lies on its front part, between the cranks' reach.",
                    "Three blocking timbers across the deck; the walking beam, horsehead and pitman arms on them."]),
])
