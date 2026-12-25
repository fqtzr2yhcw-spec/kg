"""Pack entries for the railroad freight flatcar loads (geometry in hoarch.flatloads11, 11b and 11c), made for the 0.2 mm nozzle
(LOADS_FREIGHT.md): what railroads haul for themselves and their suppliers. Same schema as hoarch.loads2; hoarch.packs merges them
in. Generic equipment: no maker's names, railroads, model numbers or marks."""
from . import flatloads11 as H
from . import flatloads11b as B
from . import flatloads11c as C
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    for pc in a[3]:                                                        # colour changes fall on whole 0.2 mm steps
        ch = pc.get("change")
        assert not ch or abs(ch[0] / 0.2 - round(ch[0] / 0.2)) < 1e-6, (key, pc["name"], ch)
    return _load(key, *a, scene={k: v for m in (H, B, C) for k, v in m.SCENES.items()}[key], **{"join": True, **k})       # (join: pieces glue to each other)


_NOTE = " Made for the 0.2 mm nozzle. Generic equipment: no maker's or railroad's marks."
_WOOD, _STEEL = "Cocoa Brown", "Titan Gray"

PACKS11 = dict([
    _L("rotary", "Rotary Snowplow Wheel Load", 1,
       "The working end of a railroad rotary snowplow, on its way to the mountain division before winter. The 10 ft cutting wheel lies face up "
       "on its skid under two chains: ten hollow cone scoops round the hub, each with its pair of hinged knives. The hood it turns in stands at "
       "the end of the car, braced with timber, a round drum flaring to a square mouth with cutting edges and the discharge chute on top. "
       "Behind the wheel come its shaft in two pillow blocks, three spare scoops, the big bevel gear and its pinion, and a banded stack "
       "of new knives. For a 50 ft flat." + _NOTE,
       [_p("Plow-wheel", H.plow_wheel, _WOOD, 1, (H.PW_Z, _STEEL), "skid brown, the wheel steel gray"),
        _p("Plow-hood", H.plow_hood, "Brown", 1, None, "red oxide brown, printed on its back"),
        _p("Hood-brace", H.hood_brace, _WOOD, 2, None, "brown, printed flat"),
        _p("Wheel-chains", H.wheel_chain, "Black", 2, None, "black"),
        _p("Shaft-and-scoops", H.shaft_skid, _WOOD, 1, (H.SH_Z, _STEEL), "skid brown, the shaft and scoops steel gray"),
        _p("Gears-and-knives", H.gear_skid, _WOOD, 1, (H.GR_Z, _STEEL), "skid brown, the gears and knives steel gray")],
       "44.99", "HO Scale Rotary Snowplow Wheel Load | Plow Hood, Shaft, Bevel Gear, Scoops | MOW Flatcar Load | 1:87",
       ["rotary snowplow", "snow plow train", "railroad snowplow", "mow load", "maintenance of way", "winter railroad", "steam railroad",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Rotary Snowplow Wheel Load Hood Shaft Gears MOW Flatcar 1:87",
            car="a 50 ft flatcar", era="Steam / Transition / Modern (1890s-present)", colors="Steel gray, Red oxide, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-28, 24, 60, 0.66, [0, 0, 4]], rear=[150, 26, 60, 0.7, [0, 0, 2]], close=[-24, 40, 60, 0.34, [-28, 0, 4]], gears=[-28, 32, 60, 0.36, [48, 0, 2]]),
       base_note="The hood prints on its back and the braces and chains flat; everything else prints as it rides.",
       assembly=["Stand the hood at the end of the deck on its cutting edge, mouth outward and chute up, and glue it down.",
                 "Glue the two braces to the deck behind it with their upright posts flat against the hood's back.",
                 "Glue the wheel's skid to the deck behind the braces and stand the two chains over it, their plates on the deck's edges.",
                 "Glue the shaft skid and the gear skid to the deck behind the wheel."]),
    _L("loccab", "Locomotive Cab Load", 1,
       "A new wide-nose cab for a road diesel, riding from the fabricator to the shop. The nose has its front door, headlights, blank "
       "number boards, ditch lights, side steps and sand hatches. The cab has framed windshields with cut corners, sliding side windows, "
       "dark glass, rear doors, and an air conditioner, antenna dome and horns on its roof. With it on the car come a snowplow pilot, the "
       "fuel tank on its cradle under two chains with fillers, sight glasses and mounting pads, the crew's seats and control stand, and a stack "
       "of engine hood doors. For a 60 ft flat." + _NOTE,
       [_p("Nose", B.cab_nose, _WOOD, 1, (B.CU_Z, "Cobalt Blue"), "timbers brown, the nose blue"),
        _p("Cab", B.cab_shell, "Cobalt Blue", 1, None, "blue, printed roof down"),
        _p("Cab-glass", B.cab_glass, "Black", 1, None, "black; the box that fills the cab behind its windows"),
        _p("Cab-roof-gear", B.cab_roof, "Light Gray", 1, None, "light gray"),
        _p("Cab-timbers", B.cab_timbers, _WOOD, 1, None, "brown"),
        _p("Snowplow-pilot", B.plow_pilot, _WOOD, 1, (B.SP_Z, "Sunflower Yellow"), "skid brown, the plow yellow"),
        _p("Fuel-tank", B.fuel_tank, _WOOD, 1, (B.FT_Z, "Black"), "timbers brown, the tank black"),
        _p("Tank-chains", B.tank_chain, "Black", 2, None, "black"),
        _p("Seats-and-stand", B.cab_seats, _WOOD, 1, (B.ST_Z, _STEEL), "skid brown, the seats and control stand gray"),
        _p("Hood-doors", B.hood_doors, _WOOD, 1, (B.HD2_Z, "Cobalt Blue"), "skid brown, the doors blue")],
       "44.99", "HO Scale Locomotive Cab Load | Wide Nose Diesel Cab, Fuel Tank, Snowplow Pilot, Seats | Flatcar Load | 1:87",
       ["locomotive cab", "diesel locomotive", "locomotive parts", "wide cab", "fuel tank load", "railroad shop", "snowplow pilot",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Locomotive Cab Load Wide Nose Diesel Fuel Tank Plow Flatcar 1:87",
            car="a 60 ft flatcar", era="Modern (1990s-present)", colors="Blue, Black, Yellow, Gray, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-28, 22, 60, 0.66, [0, 0, 4]], rear=[150, 24, 60, 0.7, [0, 0, 2]], close=[-40, 20, 60, 0.36, [-70, 0, 8]], parts=[-28, 28, 60, 0.42, [50, 0, 2]]),
       base_note="The cab prints on its roof with its glass beside it, and the chains flat; everything else prints as it rides.",
       assembly=["Drop the black glass box into the cab, flat end toward the roof and its sloping side to the front, and glue it to the ceiling.",
                 "Glue the roof gear onto the roof with the dome toward the front.",
                 "Glue the nose and the cab's timbers to the deck, butted together, then glue the cab to its timbers and flat against the back of the nose.",
                 "Glue the plow skid behind the cab, then the fuel tank with its two chains over it, the seats and the hood doors."]),
    _L("retarder", "Car Retarder Load", 1,
       "The brake from a hump yard, the one that squeezes rolling cars' wheels to slow them on their way into the classification tracks. Two 18 ft panels ride "
       "assembled on their ties: rails with heavy brake beams and bolted shoes on both sides of each one, twelve air cylinders a panel with "
       "their levers, and the air main with its tees down the middle. Each panel is chained down twice. Behind them are two red air receivers in "
       "their saddles with manways and safety valves, three control valve cabinets, a coil of hose and a stack of spare brake shoes. For a 50 ft flat." + _NOTE,
       [_p("Retarder-panel", C.retarder_panel, _WOOD, 2, (C.RT_Z, _STEEL), "ties brown, the retarder steel gray"),
        _p("Panel-chains", C.panel_chain, "Black", 4, None, "black"),
        _p("Air-receivers", C.air_receivers, _WOOD, 1, (C.AR_Z, "Red"), "skid brown, the tanks red"),
        _p("Valves-and-shoes", C.valve_skid, _WOOD, 1, (C.VC_Z, "Silver"), "skid brown, the cabinets, hose and shoes silver")],
       "44.99", "HO Scale Car Retarder Load | Hump Yard Track Brake Panels, Air Tanks, Valve Cabinets | Flatcar Load | 1:87",
       ["car retarder", "hump yard", "classification yard", "railroad yard", "track panel", "mow load", "maintenance of way",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Hump Yard Car Retarder Load Track Brake Panels Flatcar 1:87",
            car="a 50 ft flatcar", era="Steam / Transition / Modern (1930s-present)", colors="Steel gray, Red, Silver, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 28, 60, 0.66, [0, 0, 0]], rear=[152, 28, 60, 0.7, [0, 0, 0]], close=[-30, 32, 60, 0.32, [-52, 0, 2]], tanks=[-28, 28, 60, 0.32, [66, 0, 4]]),
       base_note="The chains print flat; everything else prints as it rides.",
       assembly=["Glue the two panels to the deck end to end, turning one round so the junction boxes are at the outer ends.",
                 "Stand two chains over each panel between the cylinders and glue their plates to the deck's edges.",
                 "Glue the air receivers and the valve cabinet skid to the deck behind the panels."]),
])
