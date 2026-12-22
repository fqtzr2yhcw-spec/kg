"""Pack entries for the works flatcar loads: machine shop, aviation and shipyard (geometry in hoarch.flatloads6,
6b, 6c and 6d), made for the 0.2 mm nozzle (LOADS_WORKS.md). Same schema as hoarch.loads2; hoarch.packs merges
them in. Generic hardware only: no maker's, airline, navy or shipyard names or marks."""
from . import flatloads6 as G
from . import flatloads6b as S
from . import flatloads6c as A
from . import flatloads6d as Y
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**G.SCENES, **S.SCENES, **A.SCENES, **Y.SCENES}[key], **k)


_NOTE = " Made for the 0.2 mm nozzle. Generic hardware: no maker's marks."
_CROSS = {"reduce_crossing_wall": "1"}
_WORKS = "Transition / Modern (1930s-present)"

PACKS6 = dict([
    _L("machinetools", "Machine Tool Load", 1,
       "Four machine tools on their skids, on the way to or from the shop on a 40 ft flatcar, or ready to stand on a "
       "machine shop floor. A 12 ft geared-head engine lathe with its shift levers, four-jaw chuck, carriage, tool post "
       "and tailstock; a crank shaper with its ram, tool head and vise; a horizontal milling machine with its arbor, "
       "cutter, knee and slotted table; and a radial drill with its arm swung in over the box table." + _NOTE,
       [_p("Lathe", G.engine_lathe, "Cocoa Brown", 1, (G.MT_H, "Gray"), "skid brown, the lathe gray"),
        _p("Shaper", G.shaper, "Cocoa Brown", 1, (G.MT_H, "Mistletoe Green"), "skid brown, the shaper green"),
        _p("Milling-machine", G.milling_machine, "Cocoa Brown", 1, (G.MT_H, "Gray"), "skid brown, the mill gray"),
        _p("Radial-drill", G.radial_drill, "Cocoa Brown", 1, (G.MT_H, "Mistletoe Green"), "skid brown, the drill green")],
       "44.99", "HO Scale Machine Tools Lathe Milling Machine Drill Shaper | Machine Shop Interior or Flatcar Load | 1:87",
       ["machine shop", "ho scale lathe", "milling machine", "drill press", "machine tools", "shop interior", "factory interior",
        "roundhouse", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Machine Tools Lathe Mill Drill Shaper 4 pc Machine Shop Flatcar Load",
            car="a 40 ft flatcar, or a machine shop interior", era=_WORKS, colors="Gray, Green, Brown", ship=5.5, pack=1.25),
       base_note="Each machine prints upright on its skid.",
       assembly=["Glue the four machines in a row down the car, the lathe first; or set them out on a shop floor."]),
    _L("wheellathe", "Locomotive Wheel Lathe Load", 1,
       "A double-headed locomotive wheel lathe on a 40 ft flatcar, with a 40 in wheelset between its faceplates: the bed "
       "with its T slots, two geared headstocks with their guards, control panels and motors, slotted faceplates with "
       "drivers against the wheels, and two tool rests at the treads. With it go two turned wheelsets on a skid, and a "
       "pallet of chucks, a faceplate, driver dogs and boring bars." + _NOTE,
       [_p("Wheel-lathe", S.wheel_lathe, "Cocoa Brown", 1, (S.LW_H, "Mistletoe Green"), "skid brown, the lathe green"),
        _p("Wheelset-skid", S.wheelset_skid, "Cocoa Brown", 1, (S.LW_H, "Silver"), "skid brown, two wheelsets silver"),
        _p("Chuck-pallet", S.chuck_pallet, "Cocoa Brown", 1, (S.LW_H, "Gray"), "pallet brown, the fittings gray")],
       "39.99", "HO Scale Locomotive Wheel Lathe with Wheelsets | Railroad Machine Shop Flatcar Load | Printed | 1:87",
       ["wheel lathe", "machine shop", "locomotive wheels", "railroad shop", "roundhouse", "machine tools", "shop interior",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Locomotive Wheel Lathe w/ Wheelsets Railroad Machine Shop Load 1:87",
            car="a 40 ft flatcar, or a railroad shop interior", era=_WORKS, colors="Green, Silver, Gray, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints upright on its skid.",
       assembly=["Glue the lathe at one end of the car, then the wheelset skid and the chuck pallet."]),
    _L("forging", "Forging Hammer and Press Load", 1,
       "A forge shop's heavy tools on a 40 ft flatcar: two double-frame steam hammers, each with its anvil, dies, ram, "
       "lagged cylinder and steam chest; two gap-frame punch presses with their die sets, slides and guarded flywheels; "
       "and a pallet of six forging dies, their impressions sunk in the blocks, with four finished forgings." + _NOTE,
       [_p("Steam-hammer", S.steam_hammer, "Cocoa Brown", 2, (S.FH_H, "Titan Gray"), "skid brown, the hammer dark gray"),
        _p("Punch-press", S.punch_press, "Cocoa Brown", 2, (S.FH_H, "Dark Red"), "skid brown, the press red"),
        _p("Die-pallet", S.die_pallet, "Cocoa Brown", 1, (S.FH_H, "Gray"), "pallet brown, the dies gray")],
       "39.99", "HO Scale Steam Forging Hammers and Punch Presses | Forge Shop Interior or Flatcar Load | Printed | 1:87",
       ["steam hammer", "forging hammer", "punch press", "forge shop", "blacksmith shop", "machine shop", "factory interior",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Steam Forging Hammers and Punch Presses Forge Shop Flatcar Load 1:87",
            car="a 40 ft flatcar, or a forge shop interior", era=_WORKS, colors="Gray, Red, Brown", ship=6.0, pack=1.50),
       process=_CROSS,
       base_note="Every machine prints upright on its skid.",
       assembly=["Glue a hammer at each end of the car, a press inside each, and the die pallet in the middle."]),
    _L("planer", "Planer and Boring Mill Load", 1,
       "Two big machine tools on a 40 ft flatcar. A double-housing planer with its long slotted table, flared housings, "
       "crossrail and two tool heads down on packing blocks, and its drive motor; and a vertical boring mill with a gear "
       "blank clamped on its round table, the bridge across its housings, two ram heads and the feed boxes with their "
       "handwheels." + _NOTE,
       [_p("Planer", S.planer, "Cocoa Brown", 1, (S.PL_H, "Gray"), "skid brown, the planer gray"),
        _p("Boring-mill", S.boring_mill, "Cocoa Brown", 1, (S.PL_H, "Marine Blue"), "skid brown, the mill blue")],
       "39.99", "HO Scale Planer and Vertical Boring Mill | Machine Shop Interior or Flatcar Load | Printed | 1:87",
       ["machine shop", "metal planer", "boring mill", "machine tools", "shop interior", "factory interior", "heavy machinery",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Planer and Vertical Boring Mill Machine Shop Interior Flatcar Load 1:87",
            car="a 40 ft flatcar, or a machine shop interior", era=_WORKS, colors="Gray, Blue, Brown", ship=6.0, pack=1.50),
       base_note="Both machines print upright on their skids.",
       assembly=["Glue the planer along the car from one end and the boring mill at the other."]),
    _L("radials", "Radial Aircraft Engine Load", 1,
       "Four eighteen-cylinder radial aircraft engines standing nose up on yellow stands on a 40 ft flatcar. Each has two "
       "rows of nine finned cylinders with their rocker boxes and pushrods, eighteen intake pipes, the ignition ring, "
       "magnetos and governor, and the splined propeller shaft. With them go twelve propeller blades on a pallet, and "
       "four hubs with their pitch domes and four spinners on another." + _NOTE,
       [_p("Radial-engine", G.radial_engine, "Sunflower Yellow", 4, (G.RE_H, "Gray"), "stand yellow, the engine gray"),
        _p("Blade-pallet", G.blade_pallet, "Cocoa Brown", 1, (G.PB_H, "Black"), "pallet brown, twelve blades black"),
        _p("Hub-pallet", G.hub_pallet, "Cocoa Brown", 1, (G.PB_H, "Silver"), "pallet brown, the hubs and spinners silver")],
       "39.99", "HO Scale Radial Aircraft Engines and Propellers 4 Engines | Airplane Parts Flatcar Load | Printed | 1:87",
       ["radial engine", "aircraft engine", "airplane parts", "propeller", "aviation", "aircraft factory", "airport diorama",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Radial Aircraft Engines and Propellers Airplane Parts Flatcar Load 1:87",
            car="a 40 ft flatcar", era="Transition (1940s-1960s)", colors="Yellow, Gray, Black, Silver, Brown", ship=5.5, pack=1.25),
       base_note="The engines print nose up on their stands, the pallets flat.",
       assembly=["Glue the four engines in a row from one end of the car, then the blade pallet and the hub pallet."]),
    _L("jets", "Jet Engine Load", 1,
       "Three high-bypass jet engines on blue transport stands on a 50 ft flatcar. Each has its fan in the inlet, "
       "twenty-two swept blades round the spinner, the bolted fan case with its oil tank, and the core with its compressor, "
       "combustor and turbine flanges wrapped in pipes and fuel nozzles, the accessory gearbox underneath, and the exhaust "
       "cone in its nozzle. A pallet carries four white fan cowl halves, nested in pairs." + _NOTE,
       [_p("Jet-engine", A.jet_engine, "Marine Blue", 3, (A.JE_H, "Light Gray"), "stand blue, the engine light gray"),
        _p("Cowl-pallet", A.cowl_pallet, "Cocoa Brown", 1, (2.0, "White"), "pallet brown, the cowls white")],
       "44.99", "HO Scale Jet Engines on Transport Stands 3 pc | Aircraft Parts Flatcar Load | Printed in Color | 1:87",
       ["jet engine", "turbofan engine", "aircraft engine", "airplane parts", "aviation", "airport diorama", "aircraft factory",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Jet Engines on Transport Stands 3 pc Airplane Parts Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Modern (1970s-present)", colors="Blue, Light Gray, White, Brown", ship=6.5, pack=1.75),
       base_note="The engines print lying in their stands, the cowls standing on end.",
       assembly=["Glue the three engines in a row down the car and the cowl pallet at the end."]),
    _L("landinggear", "Landing Gear Load", 1,
       "Four airliner main landing gear legs standing on their wheels in shipping frames on a 40 ft flatcar. Each has a "
       "four-wheel truck with treaded tires, hubs and brake housings, the piston, torque links, outer cylinder with its "
       "hydraulic lines, side brace and retraction jack, up to the trunnion. Between them is a pallet of four spare wheels "
       "and three carbon brake stacks." + _NOTE,
       [_p("Gear-leg", A.main_gear, "Black", 4, (A.LG_CH, "Silver"), "frame, truck and tires black, the leg silver"),
        _p("Wheel-pallet", A.wheel_pallet, "Cocoa Brown", 1, (2.0, "Black"), "pallet brown, the wheels black")],
       "39.99", "HO Scale Airliner Landing Gear 4 pc with Spare Wheels | Aircraft Parts Flatcar Load | Printed | 1:87",
       ["landing gear", "airplane parts", "aircraft wheels", "airliner parts", "aviation", "aircraft factory", "airport diorama",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Airliner Landing Gear 4 pc w/ Spare Wheels Aircraft Parts Flatcar Load",
            car="a 40 ft flatcar", era="Modern (1970s-present)", colors="Black, Silver, Brown", ship=6.0, pack=1.50),
       process=_CROSS,
       base_note="The legs print standing on their wheels, the pallet flat.",
       assembly=["Glue two gear legs at each end of the car and the wheel pallet in the middle."]),
    _L("helirotor", "Helicopter Rotor Load", 1,
       "The top end of three helicopters on a 50 ft flatcar. Three main gearboxes stand on orange shipping stands, each "
       "with its ribbed case, engine inputs, servo actuators and swashplate, and five pitch links up to the grips of the "
       "rotor head. Beside them a long rack holds eight rotor blades standing on their leading edges." + _NOTE,
       [_p("Rotor-head", A.rotor_head, "Pumpkin Orange", 3, (A.HR_H, "Gray"), "stand orange, the gearbox gray"),
        _p("Blade-rack", A.rotor_blade_rack, "Cocoa Brown", 1, (A.HB_H, "Black"), "rack brown, eight blades black")],
       "39.99", "HO Scale Helicopter Rotor Heads Gearboxes and Blades | Aircraft Parts Flatcar Load | Printed | 1:87",
       ["helicopter parts", "rotor blades", "helicopter rotor", "aircraft parts", "aviation", "airport diorama", "aircraft factory",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Helicopter Rotor Heads Gearboxes and Blades Aircraft Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Modern (1960s-present)", colors="Orange, Gray, Black, Brown", ship=6.0, pack=1.50),
       process=_CROSS,
       base_note="The gearboxes print upright on their stands, the blades on edge in their rack.",
       assembly=["Glue the blade rack along the car from one end and the three gearboxes in a row after it."]),
    _L("windlass", "Ship's Windlass Load", 1,
       "Deck machinery for a ship, on a 40 ft flatcar. An anchor windlass on its bedplate, with its gear case, two "
       "wildcats with the chain over them and down the deck pipes, brake drums with their handwheels, a warping head at "
       "each end and the motor behind; four capstans on two pallets; and a pallet of mooring gear: four pairs of bitts, "
       "two roller fairleads, two chocks and three cleats." + _NOTE,
       [_p("Windlass", G.windlass, "Cocoa Brown", 1, (G.WL_H, "Gray"), "skid brown, the windlass gray"),
        _p("Capstan-pallet", G.capstan_pallet, "Cocoa Brown", 2, (G.WL_H, "Gray"), "pallet brown, two capstans gray"),
        _p("Mooring-pallet", G.mooring_pallet, "Cocoa Brown", 1, (G.WL_H, "Black"), "pallet brown, the mooring gear black")],
       "36.99", "HO Scale Ship Anchor Windlass Capstans and Bollards | Shipyard Harbor Flatcar Load | Printed | 1:87",
       ["anchor windlass", "ship capstan", "bollards", "shipyard", "harbor diorama", "dock scene", "ship parts",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Ship Anchor Windlass Capstans Bollards Shipyard Harbor Flatcar Load",
            car="a 40 ft flatcar, or a dock scene", era=_WORKS, colors="Gray, Black, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints flat on its skid or pallet.",
       assembly=["Glue the windlass at one end of the car, the two capstan pallets next, and the mooring pallet at the other end."]),
    _L("marinediesel", "Marine Diesel Load", 1,
       "A tugboat's straight-eight diesel on its skid on a 40 ft flatcar: the bedplate and crankcase with sixteen doors, "
       "eight cylinders with their rockers and pushrods in the open, a fuel pump and line to each, the exhaust manifold, "
       "the control stand with its wheel and gauges, the toothed flywheel and the reverse gear. With it go eight pistons "
       "on their connecting rods and three starting-air receivers, each on a pallet." + _NOTE,
       [_p("Marine-diesel", Y.marine_diesel, "Cocoa Brown", 1, (Y.MD_H, "Grass Green"), "skid brown, the engine sea green"),
        _p("Piston-pallet", Y.piston_pallet, "Cocoa Brown", 1, (Y.MD_H, "Silver"), "pallet brown, eight pistons silver"),
        _p("Receiver-pallet", Y.receiver_pallet, "Cocoa Brown", 1, (Y.MD_H, "Gray"), "pallet brown, three receivers gray")],
       "44.99", "HO Scale Marine Diesel Engine Tugboat Straight Eight | Shipyard Harbor Flatcar Load | Printed | 1:87",
       ["marine diesel", "tugboat engine", "ship engine", "diesel engine", "shipyard", "harbor diorama", "engine load",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Marine Diesel Engine Tugboat Straight Eight Shipyard Flatcar Load 1:87",
            car="a 40 ft flatcar", era=_WORKS, colors="Green, Silver, Gray, Brown", ship=6.5, pack=1.75),
       base_note="The engine prints upright on its skid, the pallets flat with their parts standing on them.",
       assembly=["Glue the engine along the car from one end, then the piston pallet and the receiver pallet."]),
    _L("rudder", "Rudder and Shafting Load", 1,
       "A ship's stern gear on a 50 ft flatcar. The rudder lies on cribbing in red-oxide primer, with its plate seams, "
       "rivet rows, anodes, lifting eyes and flanged stock; two lengths of propeller shafting lie bedded in timber, with "
       "their coupling flanges, journals and the tail shaft's taper; and a pallet carries the thrust block, two plummer "
       "blocks and the stern tube." + _NOTE,
       [_p("Rudder", Y.rudder, "Cocoa Brown", 1, (Y.RU_H, "Brown"), "cribbing brown, the rudder red oxide"),
        _p("Shaft-bed", Y.shaft_bed, "Cocoa Brown", 1, (Y.RU_H, "Silver"), "bed brown, two shafts silver"),
        _p("Bearing-pallet", Y.bearing_skid, "Cocoa Brown", 1, (Y.RU_H, "Gray"), "pallet brown, the bearings gray")],
       "34.99", "HO Scale Ship Rudder and Propeller Shafts | Shipyard Harbor Flatcar Load | Printed in Color | 1:87",
       ["ship rudder", "propeller shaft", "ship parts", "shipyard", "harbor diorama", "dock scene", "shipbuilding",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Ship Rudder and Propeller Shafts Shipyard Harbor Flatcar Load 1:87",
            car="a 50 ft flatcar", era=_WORKS, colors="Red Oxide, Silver, Gray, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints flat on its timbers.",
       assembly=["Glue the rudder at one end of the car, the shaft bed in the middle and the bearing pallet at the other end."]),
    _L("deckwinch", "Deck Winch and Ventilator Load", 1,
       "Fittings for a steamship's decks on a 40 ft flatcar: two steam cargo winches with their roped drums, cylinders, "
       "rods and warping heads; four cowl ventilators, open-mouthed, on a pallet; the bridge's brass, with two engine "
       "telegraphs, the binnacle, the ship's wheel, the bell and four port lights; and four boat davits with their tackle "
       "blocks and rope." + _NOTE,
       [_p("Cargo-winch", Y.cargo_winch, "Cocoa Brown", 2, (Y.DW_H, "Titan Gray"), "skid brown, the winch dark gray"),
        _p("Ventilator-pallet", Y.ventilator_pallet, "Cocoa Brown", 1, (Y.DW_H, "White"), "pallet brown, four ventilators white"),
        _p("Bridge-pallet", Y.bridge_pallet, "Cocoa Brown", 1, (2.0, "Gold"), "pallet brown, the brass gold"),
        _p("Davit-pallet", Y.davit_pallet, "Cocoa Brown", 1, (2.0, "White"), "pallet brown, the davits white")],
       "39.99", "HO Scale Steamship Cargo Winches Cowl Vents Telegraph Ship's Wheel | Shipyard Flatcar Load | 1:87",
       ["cargo winch", "cowl ventilator", "ship telegraph", "ship wheel", "steamship", "shipyard", "harbor diorama",
        "ship parts", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Steamship Cargo Winches Cowl Vents Telegraph Ship Wheel Flatcar Load",
            car="a 40 ft flatcar, or a shipyard scene", era="Steam / Transition (1900s-1960s)", colors="Gray, White, Brass, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints flat on its skid or pallet, the ventilators standing.",
       assembly=["Glue a winch at each end of the car and the three pallets between them."]),
])
