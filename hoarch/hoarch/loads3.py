"""Pack entries for the third series of flatcar loads (geometry in hoarch.flatloads3), made for the
0.2 mm nozzle (LOADS_BATCH3.md). Same schema as hoarch.loads2; hoarch.packs merges them in."""
from . import flatloads3 as G
from . import flatloads3b as G2
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**G.SCENES, **G2.SCENES}[key], **k)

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
    _L("mudpump", "Triplex Mud Pump Load", 1,
          "A drilling rig's triplex mud pump on its skid for a 40 ft flatcar, with its centrifugal charging pump on a "
          "skid of its own. The power end: the cast frame with its bull gear cover and bolt ring, split line flange, "
          "pinion housing, three bolted crosshead covers, lube pump and cooler; the AC motor across the top with its "
          "fins, blower and terminal box, belted down to the pinion in a louvred guard. The spacer shows the three pony "
          "rods and clamps under the liner spray header. The fluid end: three modules, each with its cylinder head, "
          "suction and discharge covers and their hammer lugs; the discharge manifold with the pulsation dampener, "
          "relief valve and gauge; the suction manifold across the front. Oilfield red on a black skid. Made for the "
          "0.2 mm nozzle. Generic: no maker's name.",
          [_p("Mud-pump", G2.mud_pump, "Black", 1, (G2.MP_SKID, "Red"), "skid black, the pump red above"),
           _p("Charging-pump", G2.charging_pump, "Black", 1, (G2.CP_SKID, "Red"), "skid black, the pump red above")],
          "34.99", "HO Scale Triplex Mud Pump and Charging Pump | Oilfield Drilling Rig Flatcar Load | Printed | 1:87",
          ["mud pump", "triplex pump", "drilling rig", "oilfield", "oil and gas", "rig equipment", "fracking",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Triplex Mud Pump Oilfield Drilling Rig Flatcar Load 1:87 Printed",
               car="a 40 ft flatcar, or a rig yard scene", era="Modern (1970s-present)", colors="Red, Black",
               ship=5.5, pack=1.25),
          base_note="Both pumps print upright on their skids; every pipe and cover is shaped to print without supports.",
          assembly=["Glue the mud pump on the deck, fluid end toward the car's end, and the charging pump beside it."]),
    _L("drawworks", "Drawworks Load", 1,
          "A land rig's drawworks on its skid for a 40 ft flatcar, the drum along the car: the Lebus-grooved drum between "
          "its two brake discs, three calipers to a disc; split end housings with bolted flanges, inspection covers and "
          "lifting eyes; the transmission with its ribs, top cover and breather; the AC motor with its fins, blower and "
          "terminal box; the eddy current auxiliary brake at the other end with its cooling ribs and water connections; "
          "a walkway grating along the driller's side, the brake cooling water line along the back and a lube pump. "
          "Gray on a black skid. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Drawworks", G2.drawworks, "Black", 1, (G2.DW_SKID, "Gray"), "skid black, the drawworks gray above")],
          "32.99", "HO Scale Drilling Rig Drawworks on Skid | Oilfield Hoist Drum Flatcar Load | Printed | 1:87",
          ["drawworks", "drilling rig", "rig hoist", "oilfield", "oil and gas", "rig equipment", "winch drum",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Drilling Rig Drawworks on Skid Oilfield Flatcar Load 1:87 Printed",
               car="a 40 ft flatcar, or a rig yard scene", era="Modern (1970s-present)", colors="Gray, Black",
               ship=5.5, pack=1.25),
          base_note="Prints upright on its skid; the drum and discs stand on 45 degree keels inside the frame.",
          assembly=["Glue the skid on the deck, centred."]),
    _L("topdrive", "Top Drive and Traveling Block Load", 1,
          "A drilling rig's top drive, traveling block and hook for a 50 ft flatcar. The top drive lies on its back on "
          "its guide dolly in a shipping skid: the gearbox with its split flange and inspection cover, the AC motor with "
          "its blower, intake screen and encoder cover, the swivel and gooseneck with its hammer union, and the pipe "
          "handler with the rotating head, link ears, upper and lower IBOP valves with their actuator, torque wrench and "
          "saver sub. Its elevator links and elevator lie on the skid beside it. The six-sheave traveling block lies on "
          "its cheek, every sheave's groove showing, with its pin cap and bolt rows; the drilling hook lies on its back "
          "with its latch, side hooks, spring housing and bail ears. Both on timber blocking. Rig yellow. Made for the "
          "0.2 mm nozzle. Generic: no maker's name.",
          [_p("Top-drive-skid", G2.top_drive_skid, "Black", 1, (G2.TD_SKID, "Sunflower Yellow"),
              "skid black, the top drive, links and elevator yellow above"),
           _p("Traveling-block", G2.traveling_block, "Sunflower Yellow", 1, None, "prints on its cheek"),
           _p("Hook", G2.drilling_hook, "Sunflower Yellow", 1, None, "prints on its back"),
           _p("Blocking", G2.td_blocking, "Cocoa Brown", 5)],
          "36.99", "HO Scale Top Drive Traveling Block and Hook | Oilfield Drilling Rig Flatcar Load | Printed | 1:87",
          ["top drive", "traveling block", "drilling hook", "drilling rig", "oilfield", "oil and gas", "rig equipment",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Top Drive Traveling Block Hook Oilfield Drilling Flatcar Load 1:87",
               car="a 50 ft flatcar, or a rig yard scene", era="Modern (1980s-present)",
               colors="Yellow, Black, Brown", ship=6.0, pack=1.50),
          base_note="The top drive prints on its skid; the block prints flat on its cheek and the hook on its back keels.",
          assembly=["Glue the top drive's skid at one end of the deck.",
                    "Lay three blocking timbers across the deck for the block and two for the hook, then glue the block "
                    "(cheek down) and the hook (opening up) on them."]),
    _L("frac", "Frac Iron and Manifold Load", 1,
          "A frac crew's high-pressure iron for a 40 ft flatcar: the missile manifold on its skid, two headers on "
          "Warren-trussed stringers with their flanged joints bolted and bracketed, looped at one end and teed up to a "
          "riser at the other, seven outlets down each side with a plug valve and handle, hammer union and cap on its "
          "stand, and the low-pressure suction headers along both sides with butterfly valves, gear operators and "
          "handwheels; and two baskets of 10 ft frac iron, forty joints apiece with their subs and wing nuts showing at "
          "the ends, corner posts with lifting eyes. Orange iron on a black skid. Made for the 0.2 mm nozzle.",
          [_p("Missile-manifold", G2.frac_manifold, "Black", 1, (G2.FR_SKID, "Pumpkin Orange"), "skid black, the iron orange above"),
           _p("Iron-basket", G2.iron_basket, "Pumpkin Orange", 2, None, "forty joints of 3 in iron")],
          "32.99", "HO Scale Frac Missile Manifold and Frac Iron Baskets | Oilfield Flatcar Load | Printed | 1:87",
          ["frac", "fracking", "frac iron", "missile manifold", "oilfield", "oil and gas", "hammer union",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Frac Missile Manifold and Frac Iron Baskets Oilfield Flatcar Load 1:87",
               car="a 40 ft flatcar, or a frac site scene", era="Modern (1990s-present)", colors="Orange, Black",
               ship=5.5, pack=1.25),
          base_note="The manifold prints upright on its skid, the baskets upright on their bases.",
          assembly=["Glue the manifold at one end of the deck and the two baskets side by side at the other."]),
    _L("piglauncher", "Pig Launcher and Pipeline Valve Load", 1,
          "Pipeline station equipment for a 40 ft flatcar: a pig launcher on its skid (the oversize barrel on three "
          "saddles with lifting lugs, the quick-opening closure with its locking ring, bar and davit post, the reducer "
          "to the neck, the pig signaler, the launcher valve with its gear operator and handwheel, and the kicker line "
          "with its valve bridging over from the neck), and two 24 in trunnion ball valves on their own skids, each with "
          "its bolted body joint, pups with end caps on pipe saddles, gear operator and handwheel. Pipeline blue on "
          "black skids. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Pig-launcher", G2.pig_launcher, "Black", 1, (G2.PL_SKID, "Marine Blue"), "skid black, the launcher blue above"),
           _p("Ball-valve", G2.ball_valve, "Black", 2, (G2.PV_SKID, "Marine Blue"), "skid black, the valve blue above")],
          "32.99", "HO Scale Pipeline Pig Launcher and Ball Valves | Gas Pipeline Flatcar Load | Printed | 1:87",
          ["pipeline", "pig launcher", "ball valve", "gas pipeline", "oil and gas", "pump station", "oilfield",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Pipeline Pig Launcher and Ball Valves Gas Pipeline Flatcar Load 1:87",
               car="a 40 ft flatcar, or a pipeline yard scene", era="Modern (1960s-present)", colors="Blue, Black",
               ship=5.5, pack=1.25),
          base_note="Each piece prints upright on its skid; the barrel and pipes are teardrops between their saddles.",
          assembly=["Glue the launcher's skid at one end of the deck and the two valve skids beyond it."]),
    _L("separator", "Production Separator Skid Load", 1,
          "Lease production equipment for a 40 ft flatcar: a three-phase horizontal separator on its skid (the shell on "
          "two saddles with wear plates, ellipsoidal heads, nameplate; on top the inlet nozzle with its piping over the "
          "end and down to the inlet valve, the manway with its bolted cover and handles, the relief valve and the gas "
          "outlet with its back-pressure control valve; down the side two sight glasses and a level controller cage; "
          "oil and water outlets to their dump valves and lines along the skid; a ladder up the back; the instrument "
          "panel), and a gas meter run on its own skid with its orifice fitting, handwheels and chart recorder. Tan on "
          "black skids. Made for the 0.2 mm nozzle.",
          [_p("Separator", G2.separator, "Black", 1, (G2.SP_SKID, "Desert Tan"), "skid black, the separator tan above"),
           _p("Meter-run", G2.meter_run, "Black", 1, (G2.MR_SKID, "Desert Tan"), "skid black, the meter run tan above")],
          "34.99", "HO Scale Oil Production Separator and Gas Meter Run | Oilfield Flatcar Load | Printed | 1:87",
          ["separator", "oil lease", "production", "gas meter", "oilfield", "oil and gas", "wellsite",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Oil Production Separator and Gas Meter Run Oilfield Flatcar Load 1:87",
               car="a 40 ft flatcar, or a lease or wellsite scene", era="Modern (1950s-present)", colors="Tan, Black",
               ship=5.5, pack=1.25),
          base_note="Both skids print upright; the vessel is a teardrop between its saddles and outlets, the heads too.",
          assembly=["Glue the separator's skid on the deck and the meter run beside it."]),
])
