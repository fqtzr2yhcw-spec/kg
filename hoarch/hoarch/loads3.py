"""Pack entries for the third series of flatcar loads (geometry in hoarch.flatloads3), made for the
0.2 mm nozzle (LOADS_BATCH3.md). Same schema as hoarch.loads2; hoarch.packs merges them in."""
from . import flatloads3 as G
from . import flatloads3b as G2
from . import flatloads3c as G3
from . import flatloads3d as G4
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**G.SCENES, **G2.SCENES, **G3.SCENES, **G4.SCENES}[key], **k)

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

    _L("gasturbine", "Gas Turbine Load", 1,
          "An industrial gas turbine in its shipping frame for a depressed-centre flatcar: the casing split at its "
          "horizontal joint like the real one, every section's joint lugs bolted; the inlet casing with its shipping "
          "cover, the compressor with its variable stator vane rings, the combustion wrapper with ten can ports "
          "blanked off, the turbine shell, exhaust frame and the flaring exhaust diffuser with its blank; vertical "
          "flanges bolted all round, lifting lugs and the bleed air pipes over the top. Steel gray in a black frame. "
          "Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Upper-casing", G3.gt_upper, "Iron Gray Metallic", 1, None, "prints on its joint face"),
           _p("Lower-casing", G3.gt_lower, "Iron Gray Metallic", 1, None, "prints on its joint face"),
           _p("Shipping-frame", G3.gt_frame, "Black", 1, None, "four saddles shaped to the casing")],
          "44.99", "HO Scale Industrial Gas Turbine in Shipping Frame | Power Plant Flatcar Load | Printed | 1:87",
          ["gas turbine", "power plant", "power station", "turbine", "energy", "depressed center", "heavy load",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Industrial Gas Turbine in Shipping Frame Power Plant Flatcar Load 1:87",
               car="a depressed-centre flatcar (30 ft well), or a power plant scene", era="Modern (1960s-present)",
               colors="Steel Gray, Black", ship=6.5, pack=1.75),
          base_note="The casing prints in two halves, each lying on its joint face, so the round outside needs no support.",
          assembly=["Glue each casing's two halves together on their joint faces, the bolted flanges matching.", "Set the lower half in the frame's saddles, inlet towards the frame's short end, and glue it."]),
    _L("stturbine", "Steam Turbine Rotor Load", 1,
          "A steam turbine's HP/IP rotor on its shipping cradle for a 50 ft flatcar: twelve shrouded blade rows "
          "growing from the high-pressure end, every blade staggered and every row on its disc rim, seal fins between "
          "the stages, gland seal fins, journals, thrust collar and the bolted coupling flange; and four of the "
          "turbine's stator diaphragm halves standing in a timber rack, guide vanes and all. Bright steel. Made for "
          "the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Rotor-upper", G3.st_upper, "Silver", 1, None, "prints on its split face"),
           _p("Rotor-lower", G3.st_lower, "Silver", 1, None, "prints on its split face"),
           _p("Cradle", G3.st_cradle, "Black", 1, None, "pedestals with journal cups"),
           _p("Diaphragm-rack", G3.diaphragm_rack, "Cocoa Brown", 1, (G3.ST_RACK, "Silver"), "rack brown, diaphragms silver")],
          "36.99", "HO Scale Steam Turbine Rotor with Blades and Diaphragms | Power Plant Flatcar Load | 1:87",
          ["steam turbine", "turbine rotor", "power plant", "power station", "turbine blades", "energy", "heavy load",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Steam Turbine Rotor and Diaphragms Power Plant Flatcar Load 1:87",
               car="a 50 ft flatcar, or a power plant scene", era="Any (1920s-present)", colors="Silver, Black, Brown",
               ship=6.0, pack=1.50),
          base_note="The rotor prints in two halves on its split face; the diaphragms stand in their rack as arches.",
          assembly=["Glue the rotor's two halves together on their split faces, the blade rows matching.",
                    "Lay the rotor's journals in the cradle's cups and glue them; the diaphragm rack goes beside it."]),
    _L("hydro", "Hydro Turbine Runner Load", 1,
          "A hydroelectric Francis turbine runner for a depressed-centre flatcar, sitting on its crown on a shipping "
          "cradle as it ships: fifteen twisted blades sweeping from the inlet round to the discharge between the crown "
          "and the band, the band's wear ring, the crown's seal grooves and the hub cone with its nose; and twelve of "
          "the turbine's wicket gates laid on a timber pallet, each with its stems and lever flat. Stainless silver. "
          "Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Runner", G3.francis_runner, "Black", 1, (G3.HY_SKID, "Silver"), "cradle black, the runner silver above"),
           _p("Wicket-gates", G3.wicket_gates, "Cocoa Brown", 1, (G3.HY_PAL, "Silver"), "pallet brown, the gates silver")],
          "34.99", "HO Scale Francis Hydro Turbine Runner and Wicket Gates | Dam Power Flatcar Load | Printed | 1:87",
          ["hydro turbine", "francis runner", "hydroelectric", "dam", "power plant", "turbine", "heavy load",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Francis Hydro Turbine Runner and Wicket Gates Flatcar Load 1:87 Printed",
               car="a depressed-centre flatcar, or a dam or power plant scene", era="Any (1920s-present)",
               colors="Silver, Black, Brown", ship=5.5, pack=1.25),
          base_note="The runner prints on its crown, its blades rising to the band; the gates lie flat on their pallet.",
          assembly=["Glue the runner's cradle and the gate pallet in the car's well, side by side."]),
    _L("breakers", "High-Voltage Circuit Breaker Load", 1,
          "Three 145 kV dead-tank SF6 circuit breakers, one per phase, each on its shipping skid for a 40 ft flatcar: "
          "the tank on its saddles with ellipsoidal heads and bolted manway, two current transformer housings and the "
          "porcelain entrance bushings standing on them, shed by shed, the operating mechanism cabinet with its door, "
          "handle, louvres and roof, the linkage housing, gas density monitor and lifting lugs. Substation gray with "
          "brown porcelain. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Breaker", G3.hv_breaker, "Gray", 3, (G3.BR_CHANGE, "Cocoa Brown"), "gray, the bushings porcelain brown above")],
          "32.99", "HO Scale High Voltage Circuit Breakers 3 pc | Substation Electrical Flatcar Load | Printed | 1:87",
          ["circuit breaker", "substation", "high voltage", "electrical", "power grid", "utility", "insulators",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale High Voltage Circuit Breakers 3 pc Substation Flatcar Load 1:87 Printed",
               car="a 40 ft flatcar, or a substation scene", era="Modern (1960s-present)", colors="Gray, Brown",
               ship=5.5, pack=1.25),
          base_note="Each breaker prints upright on its skid; the bushings' sheds have 45 degree undersides.",
          assembly=["Glue the three breakers along the deck, cabinets all at the same end."]),
    _L("switches", "Disconnect Switch and Insulator Load", 1,
          "Substation hardware for a 40 ft flatcar: three crates of nine station post insulators each, standing in "
          "rows with the steel frame bolted over their caps, and three phases of a vertical-break disconnect switch "
          "knocked down and banded on dunnage: galvanized base channels with their rotating bearing housings, crank "
          "arms and interphase clamps, the blades with their hinge castings and contact fingers. Made for the 0.2 mm "
          "nozzle. Generic: no maker's name.",
          [_p("Insulator-crate", G3.insulator_crate, "Cocoa Brown", 3, (G3.INS_CHANGE, "Gray"), "crate brown, insulators gray above"),
           _p("Switch-bundle", G3.switch_bundle, "Cocoa Brown", 1, (G3.SW_DUN, "Silver"), "dunnage brown, the switches silver")],
          "29.99", "HO Scale Substation Insulator Crates and Disconnect Switches | Electrical Flatcar Load | 1:87",
          ["insulators", "substation", "disconnect switch", "electrical", "power grid", "utility", "high voltage",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Substation Insulator Crates and Disconnect Switches Flatcar Load 1:87",
               car="a 40 ft flatcar, or a substation scene", era="Modern (1950s-present)", colors="Gray, Silver, Brown",
               ship=5.5, pack=1.25),
          base_note="The crates print upright, the insulators standing; the switch bundle prints flat on its dunnage.",
          assembly=["Glue the three crates in a row at one end of the deck and the switch bundle at the other."]),
    _L("towersteel", "Transmission Tower Steel Load", 1,
          "Galvanized steel for a transmission line on a bulkhead flatcar: three tapered tower face panels stacked on "
          "dunnage, each with its leg angles, crossed lacing, struts and bolted gusset plates, and two banded bundles "
          "of loose tower angles of mixed lengths with their tags. Galvanized silver on brown dunnage. Made for the "
          "0.2 mm nozzle.",
          [_p("Tower-panel-A", G3.tower_panel_a, "Silver", 2, None, "prints flat, legs up"),
           _p("Tower-panel-B", G3.tower_panel_b, "Silver", 1, None, "prints flat, legs up"),
           _p("Angle-bundle", G3.angle_bundle, "Cocoa Brown", 2, (G3.TW_DUN, "Silver"), "dunnage brown, angles silver"),
           _p("Dunnage", G3.tw_dunnage, "Cocoa Brown", 5)],
          "27.99", "HO Scale Transmission Tower Steel Panels and Angle Bundles | Bulkhead Flatcar Load | 1:87",
          ["transmission tower", "power line", "lattice tower", "galvanized steel", "utility", "electrical",
           "steel load", "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Transmission Tower Steel Panels and Angle Bundles Flatcar Load 1:87",
               car="a bulkhead flatcar (50 ft), or a line construction scene", era="Any (1920s-present)",
               colors="Silver, Brown", ship=5.5, pack=1.25),
          base_note="The panels print flat with their legs standing up; the bundles print on their dunnage.",
          assembly=["Glue five dunnage timbers across the deck, then the panels on them: a wide panel, the narrow "
                    "one, the other wide one, each resting on the legs of the one below.",
                    "The two angle bundles go side by side at the other end."]),
    _L("capacitors", "Capacitor Bank Load", 1,
          "Three substation capacitor bank racks on their shipping skids for a 40 ft flatcar, set across the car: the "
          "galvanized frame of posts and rails, two tiers of six capacitor cans per rack, each can with its lid seam, "
          "mounting tabs and porcelain bushing, the fuse clips on the top rails and the bus bar. Light gray on black "
          "skids. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Capacitor-rack", G3.capacitor_rack, "Black", 3, (G3.CB_SKID, "Light Gray"), "skid black, the rack light gray")],
          "29.99", "HO Scale Substation Capacitor Bank Racks 3 pc | Electrical Flatcar Load | Printed in Color | 1:87",
          ["capacitor bank", "substation", "electrical", "power grid", "utility", "high voltage", "power station",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Substation Capacitor Bank Racks 3 pc Electrical Flatcar Load 1:87",
               car="a 40 ft flatcar, or a substation scene", era="Modern (1960s-present)", colors="Light Gray, Black",
               ship=5.5, pack=1.25),
          base_note="Each rack prints upright on its skid; the upper tier stands on its rails.",
          assembly=["Glue the three racks across the deck, evenly spaced."]),
    _L("coolingfan", "Cooling Tower Fan Load", 1,
          "A mechanical-draft cooling tower's fan, shipped in three lots on a 40 ft flatcar: eight fibreglass blades "
          "standing on their leading edges in a timber rack, roots to one end, with steel ties across their backs; the "
          "right-angle gear reducer on its skid (ribbed housing, output shaft and hub flange, input shaft and coupling, "
          "sight glass, fill cap and breather) with the drive shaft beside it; and the cast hub with its eight blade "
          "clamps on a pallet. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Blade-rack", G3.fan_blade_rack, "Cocoa Brown", 1, (G3.CF_RACK, "Light Gray"), "rack brown, the blades light gray"),
           _p("Gearbox", G3.fan_gearbox, "Black", 1, (G3.CF_SKID, "Cobalt Blue"), "skid black, the gearbox blue"),
           _p("Hub", G3.fan_hub, "Cocoa Brown", 1, (G3.CF_PAL, "Silver"), "pallet brown, the hub silver")],
          "32.99", "HO Scale Cooling Tower Fan Blades Gearbox and Hub | Power Plant Flatcar Load | Printed | 1:87",
          ["cooling tower", "fan blades", "power plant", "gearbox", "industrial", "power station", "refinery",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Cooling Tower Fan Blades Gearbox and Hub Power Plant Flatcar Load 1:87",
               car="a 40 ft flatcar, or a power plant or refinery scene", era="Modern (1950s-present)",
               colors="Light Gray, Blue, Silver, Brown", ship=5.5, pack=1.25),
          base_note="The blades print standing on their leading edges; the gearbox and hub print upright.",
          assembly=["Glue the blade rack, the gearbox skid and the hub pallet along the deck."]),
    _L("cask", "Spent Fuel Cask Load", 1,
          "A nuclear spent fuel shipping cask on its cradle for a heavy-duty flatcar: the body with its circumferential "
          "cooling fins, forged end rings, port covers and nameplate, split at its joint for printing, resting on its "
          "four trunnions in the cradle's pedestals, and the two big impact limiters over its ends with their lifting "
          "lugs, skin seams and stencil plates. Stainless silver and light gray on a black cradle. Made for the 0.2 mm "
          "nozzle. Generic: no maker's name.",
          [_p("Cask-upper", G3.cask_upper, "Silver", 1, None, "prints on its joint face"),
           _p("Cask-lower", G3.cask_lower, "Silver", 1, None, "prints on its joint face"),
           _p("Impact-limiter", G3.impact_limiter, "Light Gray", 2, None, "prints on its outer face"),
           _p("Cradle", G3.cask_cradle, "Black", 1, None, "four trunnion pedestals")],
          "39.99", "HO Scale Nuclear Spent Fuel Cask with Impact Limiters | Heavy Flatcar Load | Printed | 1:87",
          ["nuclear cask", "spent fuel", "nuclear power", "power plant", "heavy load", "energy", "special load",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Nuclear Spent Fuel Cask with Impact Limiters Heavy Flatcar Load 1:87",
               car="a heavy-duty flatcar (50 ft), or a power plant scene", era="Modern (1970s-present)",
               colors="Silver, Light Gray, Black", ship=6.0, pack=1.50),
          base_note="The cask's body prints in two halves on its joint face; the limiters print on their outer faces.",
          assembly=["Glue the cask's two halves together on their joint faces, fins and trunnions matching.",
                    "Drop the trunnions into the cradle's cups and glue; slide an impact limiter over each end's neck."]),
    _L("windgearbox", "Wind Turbine Gearbox Load", 1,
          "A wind turbine's main gearbox on its yellow transport frame for a 40 ft flatcar: the main shaft flange with "
          "its bolt circle, the first planetary stage with its flanges, inspection covers and lifting lugs, the second "
          "stage, the parallel stage housing, the high-speed shaft with its brake disc and caliper, the torque arms "
          "resting on the frame's pedestals by their elastomer bushings, the oil filter and its line. Split at its "
          "joint for printing. Light gray on a yellow frame. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Gearbox-upper", G3.wg_upper, "Light Gray", 1, None, "prints on its joint face"),
           _p("Gearbox-lower", G3.wg_lower, "Light Gray", 1, None, "prints on its joint face"),
           _p("Transport-frame", G3.wg_frame, "Sunflower Yellow", 1, None, "pedestals under the torque arms")],
          "39.99", "HO Scale Wind Turbine Gearbox on Transport Frame | Wind Energy Flatcar Load | Printed | 1:87",
          ["wind turbine", "gearbox", "wind energy", "renewable", "wind farm", "power", "heavy load",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Wind Turbine Gearbox on Transport Frame Wind Energy Flatcar Load 1:87",
               car="a 40 ft flatcar, or a wind farm scene", era="Modern (1990s-present)",
               colors="Light Gray, Yellow", ship=6.0, pack=1.50),
          base_note="The gearbox prints in two halves on its joint face; the torque arms lie in the joint.",
          assembly=["Glue each casing's two halves together on their joint faces, the bolted flanges matching.", "Set the torque arms' bushings on the frame's pedestals and glue; the second stage rests "
                    "in the frame's saddle."]),

    _L("ladle", "Steel Mill Ladle Load", 1,
          "A steel mill teeming ladle for a depressed-centre flatcar, standing on a timber platform: the tapered shell "
          "with twelve vertical stiffeners and three bands, the heavy lip ring, the refractory lining inside with its "
          "well block, the two trunnions on their mounting blocks with end caps, and the slide gate with its hydraulic "
          "cylinder. Steel gray on brown timber. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Ladle", G4.ladle, "Cocoa Brown", 1, (G4.LD_CRIB, "Gray"), "platform brown, the ladle gray above")],
          "34.99", "HO Scale Steel Mill Teeming Ladle | Steel Plant Depressed Center Flatcar Load | Printed | 1:87",
          ["steel mill", "ladle", "steel plant", "foundry", "heavy industry", "depressed center", "heavy load",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Steel Mill Teeming Ladle Steel Plant Depressed Center Flatcar Load 1:87",
               car="a depressed-centre flatcar, or a steel mill scene", era="Any (1900s-present)", colors="Gray, Brown",
               ship=6.0, pack=1.50),
          base_note="The ladle prints upright on its timber platform; its bands and lip have 45 degree undersides.",
          assembly=["Glue the platform in the car's well, the trunnions across the car."]),
    _L("millrolls", "Mill Roll Load", 1,
          "Rolling mill rolls for a 46 ft flatcar: a pair of ground work rolls on timber cradles with their necks, "
          "drive-end wobblers and paper wraps, and a big backup roll in its two bearing chocks (bearing covers, "
          "lifting lugs, balance pads) on its own cradle. Bright steel on brown timber. Made for the 0.2 mm nozzle.",
          [_p("Work-rolls", G4.work_rolls, "Cocoa Brown", 1, (G4.MR_CRADLE, "Silver"), "cradles brown, the rolls silver"),
           _p("Backup-roll", G4.backup_roll, "Cocoa Brown", 1, (G4.MR_CRADLE, "Silver"), "cradle brown, roll and chocks silver")],
          "32.99", "HO Scale Rolling Mill Work Rolls and Backup Roll | Steel Mill Flatcar Load | Printed | 1:87",
          ["mill rolls", "rolling mill", "steel mill", "backup roll", "heavy industry", "steel plant", "forgings",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Rolling Mill Work Rolls and Backup Roll Steel Mill Flatcar Load 1:87",
               car="a 46 ft flatcar, or a steel mill scene", era="Any (1900s-present)", colors="Silver, Brown",
               ship=6.0, pack=1.50),
          base_note="The rolls print lying on their cradles, their undersides teardrops between the cradles.",
          assembly=["Glue the work roll cradle and the backup roll's cradle along the deck."]),
    _L("rodcoils", "Wire Rod Coil Load", 1,
          "Twelve coils of hot-rolled wire rod for a 40 ft flatcar, three to a pallet: every coil standing on end, its "
          "turns showing outside and in the eye, wandering a little off round as they do, and the four steel bands "
          "strapped through each eye. Dark steel on brown pallets. Made for the 0.2 mm nozzle.",
          [_p("Coil-pallet", G4.coil_pallet, "Cocoa Brown", 4, (G4.RC_PAL, "Iron Gray Metallic"), "pallet brown, the coils dark steel")],
          "29.99", "HO Scale Wire Rod Coils 12 pc on Pallets | Steel Mill Flatcar Load | Printed in Color | 1:87",
          ["wire rod", "steel coils", "steel mill", "rod coils", "heavy industry", "steel products", "pallets",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Wire Rod Coils 12 pc on Pallets Steel Mill Flatcar Load 1:87 Printed",
               car="a 40 ft flatcar or a gondola, or a steel mill scene", era="Any (1920s-present)",
               colors="Dark Steel, Brown", ship=5.5, pack=1.25),
          base_note="Each pallet prints with its three coils standing on it.",
          assembly=["Glue the four pallets on the deck, two side by side at each end."]),
    _L("yankee", "Yankee Dryer Load", 1,
          "A paper machine's Yankee dryer in its shipping frame for a depressed-centre flatcar: the ground shell, the "
          "two cast heads with their ribs and bolt circles, the journals and the steam joint flange; split at its "
          "joint for printing and resting in the frame's two saddles. Bright steel in a black frame. Made for the "
          "0.2 mm nozzle. Generic: no maker's name.",
          [_p("Yankee-upper", G4.yankee_upper, "Silver", 1, None, "prints on its joint face"),
           _p("Yankee-lower", G4.yankee_lower, "Silver", 1, None, "prints on its joint face"),
           _p("Frame", G4.yankee_frame, "Black", 1, None, "two saddles shaped to the shell")],
          "42.99", "HO Scale Paper Mill Yankee Dryer in Shipping Frame | Depressed Center Flatcar Load | 1:87",
          ["yankee dryer", "paper mill", "paper machine", "heavy industry", "depressed center", "heavy load",
           "high wide load", "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Paper Mill Yankee Dryer in Shipping Frame Depressed Center Flatcar Load",
               car="a depressed-centre flatcar, or a paper mill scene", era="Any (1930s-present)", colors="Silver, Black",
               ship=6.5, pack=1.75),
          base_note="The dryer prints in two halves on its joint face; the heads' ribs have 45 degree flanks.",
          assembly=["Glue the two halves together on their joint faces, the flanges matching.", "Set the dryer in the frame's saddles and glue it."]),
    _L("flywheel", "Mill Engine Flywheel Load", 1,
          "A split flywheel for a mill engine, its two halves laid on cribbing on a 40 ft flatcar as they ship: the "
          "flanged rim with its joint pads and shrink links, three elliptical arms to each half tapering to the hub, "
          "the half hubs with their joint flanges, bolts and keyway. Cast iron black on brown timber. Made for the "
          "0.2 mm nozzle.",
          [_p("Flywheel-half", G4.flywheel_half, "Black", 2, None, "prints flat"),
           _p("Cribbing", G4.fw_crib, "Cocoa Brown", 4)],
          "24.99", "HO Scale Mill Engine Split Flywheel Halves | Heavy Industry Flatcar Load | Printed | 1:87",
          ["flywheel", "mill engine", "steam engine", "cast iron", "heavy industry", "power house", "machinery",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Mill Engine Split Flywheel Halves Heavy Industry Flatcar Load 1:87",
               car="a 40 ft flatcar, or a mill or power house scene", era="Steam (1880s-1950s)", colors="Black, Brown",
               ship=5.0, pack=1.00),
          base_note="Each half prints lying flat on its face.",
          assembly=["Glue four cribbing timbers across the deck and the two halves on them, their split faces together."]),
    _L("crusher", "Jaw Crusher Load", 1,
          "A quarry jaw crusher on its skid for a 40 ft flatcar, with its two flywheels shipped loose beside it: the "
          "side plates with their ribs, the front wall and the fixed jaw's teeth, the swing jaw with its teeth hanging "
          "from the eccentric shaft, the shaft in four bearing housings, the toggle plate, tension rod and spring, "
          "lifting lugs; the flywheels with their belt grooves, arms and keyed hubs. Yellow on a black skid. Made for "
          "the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Crusher", G4.jaw_crusher, "Black", 1, (G4.JC_SKID, "Sunflower Yellow"), "skid black, the crusher yellow"),
           _p("Flywheel", G4.crusher_flywheel, "Black", 2, None, "prints flat; slides onto the shaft")],
          "32.99", "HO Scale Quarry Jaw Crusher with Flywheels | Mining Aggregate Flatcar Load | Printed | 1:87",
          ["jaw crusher", "quarry", "rock crusher", "mining", "aggregate", "gravel pit", "heavy industry",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Quarry Jaw Crusher with Flywheels Mining Aggregate Flatcar Load 1:87",
               car="a 40 ft flatcar, or a quarry scene", era="Any (1900s-present)", colors="Yellow, Black",
               ship=5.5, pack=1.25),
          base_note="The crusher prints upright on its skid; the flywheels print flat.",
          assembly=["Glue the crusher's skid on the deck. Ship the flywheels loose beside it, or slide them onto the "
                    "shaft's ends (keyways up) and glue."]),
    _L("tbm", "Tunnel Boring Machine Cutterhead Load", 1,
          "A tunnel boring machine's cutterhead standing on edge in its shipping cradle on a depressed-centre flatcar: "
          "the face plate with eight muck openings and their scraper teeth, the gauge rim with eight muck buckets, the "
          "centre block with four twin disc cutters, and thirty disc cutters in their saddles spiralling out from the "
          "centre, each disc edge-on to its path. Red in a black cradle. Made for the 0.2 mm nozzle. Generic.",
          [_p("Cutterhead", G4.tbm_cutterhead, "Red", 1, None, "prints lying on its back"),
           _p("Cradle", G4.tbm_cradle, "Black", 1, None, "curved saddle and braces")],
          "34.99", "HO Scale Tunnel Boring Machine Cutterhead | TBM Depressed Center Flatcar Load | Printed | 1:87",
          ["tunnel boring", "tbm", "cutterhead", "tunneling", "construction", "subway", "heavy load",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Tunnel Boring Machine Cutterhead TBM Depressed Center Flatcar Load 1:87",
               car="a depressed-centre flatcar, or a tunnel portal scene", era="Modern (1970s-present)",
               colors="Red, Black", ship=6.0, pack=1.50),
          base_note="The cutterhead prints flat on its back, every cutter and tooth standing up off its face.",
          assembly=["Glue the cradle in the car's well, then stand the cutterhead in its saddle, face towards the car's end."]),
    _L("crane", "Overhead Crane Load", 1,
          "An overhead travelling crane knocked down for a 60 ft flatcar: the two box girders on dunnage, each with "
          "its side stiffeners, crane rail and clips, bolted end plates and walkway brackets; the two end trucks on "
          "their sills, with wheels, drive reducers and motors, bumpers and girder seats; and the hoist trolley in its "
          "crate. Crane yellow, the crate and timber brown. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Girder", G4.crane_girder, "Sunflower Yellow", 2, None, "prints upright, 122 mm long"),
           _p("End-truck", G4.crane_end_truck, "Cocoa Brown", 2, (G4.OC_CHOCK, "Sunflower Yellow"), "sill brown, the truck yellow"),
           _p("Hoist-crate", G4.hoist_crate, "Cocoa Brown", 1),
           _p("Dunnage", G4.oc_dunnage, "Cocoa Brown", 5)],
          "36.99", "HO Scale Overhead Bridge Crane Girders End Trucks and Hoist | 60 ft Flatcar Load | 1:87",
          ["overhead crane", "bridge crane", "crane girder", "steel mill", "factory", "heavy industry", "machinery",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Overhead Bridge Crane Girders End Trucks and Hoist 60 ft Flatcar Load",
               car="a 60 ft flatcar, or a factory or mill scene", era="Any (1920s-present)", colors="Yellow, Brown",
               ship=6.5, pack=1.75),
          base_note="The girders print upright, the end trucks on their sills, the crate on its skids.",
          assembly=["Glue five dunnage timbers across the deck and the two girders on them, walkway brackets outward.",
                    "The end trucks go side by side beyond the girders and the hoist crate at the far end."]),
    _L("millhousing", "Rolling Mill Housing Load", 1,
          "A pair of cast rolling mill stand housings laid flat on cribbing for a 40 ft flatcar, as they travel from the "
          "foundry: the posts with their cast ribs and window liner plates, the top crosshead with the screwdown nut "
          "boss and bolts, the bottom crosshead with its feet and shoe plate, the lifting holes in the posts. Cast "
          "steel gray on brown timber. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Housing", G4.mill_housing, "Gray", 2, None, "prints flat"),
           _p("Cribbing", G4.mh_crib, "Cocoa Brown", 6)],
          "27.99", "HO Scale Rolling Mill Stand Housings Pair | Steel Mill Castings Flatcar Load | Printed | 1:87",
          ["mill housing", "rolling mill", "steel mill", "castings", "foundry", "heavy industry", "heavy load",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Rolling Mill Stand Housings Pair Steel Mill Castings Flatcar Load 1:87",
               car="a 40 ft flatcar, or a steel mill or foundry scene", era="Any (1900s-present)", colors="Gray, Brown",
               ship=5.5, pack=1.25),
          base_note="Each housing prints lying flat, its window open.",
          assembly=["Glue three cribbing timbers across the deck under each housing, then the housings on them."]),
    _L("conveyor", "Conveyor Equipment Load", 1,
          "Belt conveyor equipment for a mine or plant on a 40 ft flatcar: the lagged head pulley with its shaft and "
          "two pillow block bearings, split at its axis for printing and bolted to the pedestals of its gray skid, and "
          "two pallets of 45 degree troughing idler sets, four to a pallet, each with its base angle, brackets, centre "
          "roll and wing rolls. Made for the 0.2 mm nozzle. Generic: no maker's name.",
          [_p("Pulley-upper", G4.pulley_upper, "Black", 1, None, "prints on its split face"),
           _p("Pulley-lower", G4.pulley_lower, "Black", 1, None, "prints on its split face"),
           _p("Pulley-skid", G4.pulley_skid, "Gray", 1, None, "pedestals for the pillow blocks"),
           _p("Idler-pallet", G4.idler_pallet, "Cocoa Brown", 2, (G4.CV_PAL, "Mistletoe Green"), "pallet brown, the idlers green")],
          "29.99", "HO Scale Conveyor Head Pulley and Troughing Idlers | Mining Plant Flatcar Load | Printed | 1:87",
          ["conveyor", "head pulley", "idlers", "mining", "coal mine", "quarry", "heavy industry",
           "flatcar load", "ho scale load"] + _TAIL,
          dict(ebay="HO Scale Conveyor Head Pulley and Troughing Idlers Mining Flatcar Load 1:87",
               car="a 40 ft flatcar, or a mine or quarry scene", era="Any (1930s-present)", colors="Black, Gray, Green, Brown",
               ship=5.5, pack=1.25),
          base_note="The pulley prints in two halves on its split face; the idlers print upright on their pallets.",
          assembly=["Glue the pulley's two halves together on their split faces, then its pillow blocks onto the skid's "
                    "pedestals.", "The idler pallets go side by side beyond it."]),
])
