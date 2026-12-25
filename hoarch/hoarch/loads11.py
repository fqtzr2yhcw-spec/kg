"""Pack entries for the railroad freight flatcar loads (geometry in hoarch.flatloads11, 11b and 11c), made for the 0.2 mm nozzle
(LOADS_FREIGHT.md): what railroads haul for themselves and their suppliers. Same schema as hoarch.loads2; hoarch.packs merges them
in. Generic equipment: no maker's names, railroads, model numbers or marks."""
from . import flatloads11 as H
from . import flatloads11b as B
from . import flatloads11c as C
from . import flatloads11d as D
from . import flatloads11e as E
from . import flatloads11f as F
from . import flatloads11g as G
from . import flatloads11h as J
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    for pc in a[3]:                                                        # colour changes fall on whole 0.2 mm steps
        ch = pc.get("change")
        assert not ch or abs(ch[0] / 0.2 - round(ch[0] / 0.2)) < 1e-6, (key, pc["name"], ch)
    return _load(key, *a, scene={k: v for m in (H, B, C, D, E, F, G, J) for k, v in m.SCENES.items()}[key], **{"join": True, **k})       # (join: pieces glue to each other)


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
                 "Slip two chains over each panel between the cylinders. Glue the corner irons to the load and the feet to the deck's edges.",
                 "Glue the air receivers and the valve cabinet skid to the deck behind the panels."]),
    _L("boxends", "Boxcar End and Door Load", 1,
       "Pressed steel for the car shop. Two stacks of ten boxcar ends lie nested on their skids, the top ones showing two rows of tapered ribs with the darts "
       "between, the seam, the flange and its bolt holes. Eighteen car doors stand against a timber A frame, nine to a side: ribbed sliding doors with their "
       "hangers, rollers and latches, and plug doors with lock rods and opening wheels. The third skid has two piles of pitched roof panels with "
       "diagonal ribs, open-grid running boards, ladders and a crate of hand brake wheels. For a 50 ft flat." + _NOTE,
       [_p("Car-end-stack", D.end_stack, _WOOD, 2, (D.BE_Z, "Brown"), "skid brown, the ends red oxide brown"),
        _p("Stack-chains", D.end_chain, "Black", 4, None, "black"),
        _p("A-frame", D.door_frame, _WOOD, 1, None, "brown"),
        _p("Door-set", D.door_set, "Brown", 2, None, "red oxide brown, printed on its back"),
        _p("Roof-panel-skid", D.roof_skid, _WOOD, 1, (D.RF_Z, "Light Gray"), "skid brown, the panels, boards, ladders and brake wheels light gray")],
       "44.99", "HO Scale Boxcar End and Door Load | Pressed Steel Car Ends, Sliding Doors, Roof Panels | Flatcar Load | 1:87",
       ["boxcar parts", "car shop", "boxcar door", "freight car parts", "railroad car builder", "steel load", "railroad shop", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Boxcar End and Door Load Pressed Steel Car Shop Flatcar 1:87",
            car="a 50 ft flatcar", era="Transition / Modern (1940s-present)", colors="Red oxide brown, Light gray, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-28, 26, 60, 0.66, [0, 0, 4]], rear=[150, 26, 60, 0.7, [0, 0, 2]], close=[-30, 40, 60, 0.36, [-52, 0, 4]], doors=[-24, 22, 60, 0.34, [18, 0, 10]], parts=[-24, 36, 60, 0.34, [66, 0, 4]]),
       base_note="The door sets print on their backs and the chains flat; everything else prints as it rides.",
       assembly=["Glue the two stacks of car ends to the deck and slip two chains over each. Glue the corner irons to the load and the feet to the deck's edges.",
                 "Glue the A frame to the deck behind them, then stand a set of doors on the ledge at each side, leaning on the frame, and glue it along the posts.",
                 "Glue the roof panel skid to the deck behind the frame."]),
    _L("frames", "Truck Frame Load", 1,
       "Truck chassis on the way to the assembly plant, stacked flat the way frame plants ship them. Fifteen long frames for tandem-axle trucks and fifteen "
       "short ones in primer ride in two stations, three stacks across and five high, each frame with its crossmembers, front bumper, spring hangers and bolted "
       "webs, the shorter wheelbases on top. The stacks stand on timber bearers under yellow hold-down frames with their pads and pins. Behind them is a skid of rear axles with "
       "bolted covers, spring seats and brake drums. For a 50 ft flat." + _NOTE,
       [_p("Long-frames", D.long_frames, _WOOD, 1, (D.TF_Z, "Black"), "bearers brown, the frames black"),
        _p("Short-frames", D.short_frames, _WOOD, 1, (D.TF_Z, "Brown"), "bearers brown, the frames in red primer"),
        _p("Hold-down-frames", D.stanchion, "Sunflower Yellow", 4, None, "yellow"),
        _p("Axle-skid", D.axle_skid, _WOOD, 1, (D.AX_Z, _STEEL), "skid brown, the axles steel gray")],
       "44.99", "HO Scale Truck Frame Load | Stacked Truck Chassis Frames, Rear Axles, Hold-Down Frames | Flatcar Load | 1:87",
       ["truck frames", "truck chassis", "auto parts load", "assembly plant", "truck plant", "automotive freight", "rear axles", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Truck Frame Load Stacked Chassis Frames Axles Auto Parts Flatcar 1:87",
            car="a 50 ft flatcar", era="Transition / Modern (1950s-present)", colors="Black, Red primer, Yellow, Steel gray, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-28, 28, 60, 0.66, [0, 0, 2]], rear=[150, 28, 60, 0.7, [0, 0, 2]], close=[-34, 34, 60, 0.36, [-56, 0, 4]], axles=[-28, 34, 60, 0.32, [70, 0, 4]]),
       base_note="The hold-down frames print flat; everything else prints as it rides.",
       assembly=["Glue the long frames and then the short frames to the deck, bumpers toward the same end.",
                 "Stand two yellow hold-down frames over each station with the beam on the top frames, and glue the feet to the deck's edges.",
                 "Glue the axle skid to the deck behind them."]),
    _L("tankshell", "Tank Car Tank Load", 1,
       "The tank for a new tank car, on its way to the car builder. It is 10 ft across and 41 ft over its dished heads, in red primer, with its weld seams, "
       "lifting lugs, the manway with eye bolts and a hinged cover, a fittings plate with three valves, the safety valve, and the brackets for its "
       "platform. Underneath are the steam coils in long loops up both sides, the bolster pads, sill pads and bottom outlet. It rides in a timber cradle under two steel straps. "
       "Behind it come a skid with its two stub sills, draft pockets and curved pads, and another with platforms, railings, ladders, valves and a spare "
       "cover. For a 60 ft flat." + _NOTE,
       [_p("Tank-top", E.tank_top, "Brown", 1, None, "red oxide primer"),
        _p("Tank-bottom", E.tank_bottom, "Brown", 1, None, "red oxide primer, printed upside down"),
        _p("Locator", E.tank_locator, "Brown", 2, None, "any color; hidden inside, lines the halves up"),
        _p("Cradle", E.tank_cradle, _WOOD, 1, None, "brown"),
        _p("Straps", E.tank_strap, "Black", 2, None, "black"),
        _p("Stub-sill-skid", E.sill_skid, _WOOD, 1, (E.ST_Z, "Black"), "skid brown, the sills black"),
        _p("Fittings-skid", E.fittings_skid, _WOOD, 1, (E.ST_Z, "Light Gray"), "skid brown, the platforms, railings, ladders and valves light gray")],
       "49.99", "HO Scale Tank Car Tank Load | New Tank in Cradle, Manway, Stub Sills, Platforms, Ladders | Flatcar Load | 1:87",
       ["tank car", "tank load", "railroad car builder", "pressure tank", "car shop", "steel tank", "oversize load", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Tank Car Tank Load New Tank in Cradle Stub Sills Fittings Flatcar 1:87",
            car="a 60 ft flatcar", era="Modern (1960s-present)", colors="Red primer, Black, Light gray, Brown", ship=6.95, pack=1.95),
       views=dict(hero=[-28, 24, 60, 0.7, [0, 0, 8]], rear=[150, 24, 60, 0.74, [0, 0, 8]], close=[-24, 34, 60, 0.36, [-32, 0, 26]], parts=[-28, 32, 60, 0.36, [74, 0, 4]]),
       base_note="Both halves of the tank print on their flat side and the straps lie flat; everything else prints as it rides.",
       assembly=["Drop the two diamond locators into the hollow of the lower half, one toward each end, and glue the upper half on over them.",
                 "Glue the cradle to the deck and set the tank in its saddles, outlet down.",
                 "Stand a strap over the tank at each saddle and glue its ends to the timber.",
                 "Glue the stub sill skid and the fittings skid to the deck behind the tank."]),
    _L("newwheels", "New Car Wheel Load", 1,
       "New wheels from the foundry for the car shop's wheel press. Two slotted timber racks hold 144 wheels standing on edge, five to a row with every other "
       "row set over half a wheel, so whole wheel faces show along both sides of the car. Behind them are six stacks of wheels lying flat with their plates and bores up, "
       "a pile of twenty-one turned axles between cleats, and a skid of forty-five cartridge roller bearings with their end caps and cap "
       "screws. For a 50 ft flat." + _NOTE,
       [_p("Wheel-rack", E.wheel_rack, _WOOD, 2, (E.NW_Z, _STEEL), "rack brown, the wheels steel gray"),
        _p("Wheel-stacks", E.wheel_pallet, _WOOD, 1, (2.2, _STEEL), "skid brown, the wheels steel gray"),
        _p("Axle-pile", E.axle_pile, _WOOD, 1, (2.2, "Silver"), "skid brown, the axles silver"),
        _p("Bearing-skid", E.bearing_pallet, _WOOD, 1, (2.2, "Black"), "skid brown, the bearings black")],
       "44.99", "HO Scale New Car Wheel Load | Railroad Wheels in Racks, Axles, Roller Bearings | Wheel Shop Flatcar Load | 1:87",
       ["railroad wheels", "wheel load", "wheel shop", "axles", "roller bearings", "car shop", "steel foundry", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale New Railroad Wheel Load Racks of Wheels Axles Bearings Flatcar 1:87",
            car="a 50 ft flatcar", era="Transition / Modern (1950s-present)", colors="Steel gray, Silver, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 26, 60, 0.66, [0, 0, 2]], rear=[152, 26, 60, 0.7, [0, 0, 2]], close=[-20, 26, 60, 0.34, [-58, 0, 4]], parts=[-28, 36, 60, 0.38, [58, 0, 4]]),
       base_note="Everything prints as it rides.",
       assembly=["Glue the two wheel racks to the deck end to end.",
                 "Glue the wheel stacks, the axle pile and the bearing skid to the deck behind them."]),
    _L("catenary", "Catenary Load", 1,
       "Everything for stringing wire over an electrified main line. Nine steel masts with bolted base plates, gussets and arm bands lie in two layers, the upper ones "
       "turned end for end, under three chains. Three planked reels of copper contact wire stand in a timber cradle. The third skid holds cantilever arms "
       "with their ribbed insulators and hinges, two deep, and a tray of eleven spare insulators. The last has twelve stacks of slotted balance weights on their rods "
       "and three pairs of grooved tension wheels. For a 60 ft flat." + _NOTE,
       [_p("Mast-pile", F.mast_pile, _WOOD, 1, (F.CM_Z, _STEEL), "skid brown, the masts steel gray"),
        _p("Mast-chains", F.mast_chain, "Black", 3, None, "black"),
        _p("Reel-half", F.reel_half, _WOOD, 6, (F.RL_F, "Copper Brown Metallic"), "flange brown, the wire copper; two make a reel"),
        _p("Reel-cradle", F.reel_cradle, _WOOD, 1, None, "brown"),
        _p("Arms-and-insulators", F.arm_skid, _WOOD, 1, (F.CA_Z, "Light Gray"), "skid brown, the arms light gray"),
        _p("Weights-and-wheels", F.weight_skid, _WOOD, 1, (F.CA_Z, "Black"), "skid brown, the weights and wheels black")],
       "44.99", "HO Scale Catenary Load | Overhead Wire Masts, Contact Wire Reels, Arms, Insulators | Electric Railroad Flatcar Load | 1:87",
       ["catenary", "electric railroad", "overhead wire", "electrification", "traction", "interurban", "mow load", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Catenary Load Overhead Wire Masts Reels Arms Electric Railroad 1:87",
            car="a 60 ft flatcar", era="Steam / Transition / Modern (1910s-present)", colors="Steel gray, Copper, Light gray, Black, Brown", ship=6.95, pack=1.95),
       views=dict(hero=[-28, 26, 60, 0.7, [0, 0, 4]], rear=[150, 26, 60, 0.74, [0, 0, 2]], close=[-30, 28, 60, 0.38, [-58, 0, 6]], parts=[-28, 34, 60, 0.38, [66, 0, 4]]),
       base_note="The reel halves print flange down and the chains flat; everything else prints as it rides.",
       assembly=["Glue the reel halves together in pairs, wire to wire.",
                 "Glue the mast pile to the deck and slip its three chains over it. Glue the corner irons to the load and the feet to the deck's edges.",
                 "Glue the reel cradle to the deck behind it and set the three reels in the cradle's hollows.",
                 "Glue the arm skid and the weight skid to the deck behind the reels."]),
    _L("tamper", "Track Tamper Workhead Load", 1,
       "The working parts of the machines that line and surface track, going to the shop between seasons. Two skids each carry a pair of tamping units, one for either "
       "rail, with eight paddle tines apiece on four squeezing arms, the vibrator housing, squeeze cylinders, valve blocks and guide columns. Then come the "
       "lift and line unit with its roller clamps and cylinders, a hydraulic power pack with radiator, oil tank and valve bank, a rack of "
       "spare tines, the ballast broom half sunk in its crate, and the regulator's V plow. For a 50 ft flat." + _NOTE,
       [_p("Tamping-units", F.workhead_skid, _WOOD, 2, (F.TM_Z, "Sunflower Yellow"), "skid brown, the units yellow"),
        _p("Lift-and-line-unit", F.clamp_skid, _WOOD, 1, (F.TM_Z, "Sunflower Yellow"), "skid brown, the unit yellow"),
        _p("Power-pack", F.power_skid, _WOOD, 1, (F.TM_Z, "Sunflower Yellow"), "skid brown, the power pack yellow"),
        _p("Spare-tines", F.tine_skid, _WOOD, 1, (2.2, _STEEL), "skid brown, the tines and chest steel gray"),
        _p("Broom-crate", F.broom_crate, _WOOD, 1, (F.BR_Z, "Black"), "crate brown, the broom black"),
        _p("Ballast-plow", F.plow_skid, _WOOD, 1, (F.TM_Z, "Sunflower Yellow"), "skid brown, the plow yellow")],
       "44.99", "HO Scale Track Tamper Workhead Load | Tamping Units, Ballast Plow, Broom, Power Pack | MOW Flatcar Load | 1:87",
       ["track tamper", "tamping machine", "mow load", "maintenance of way", "ballast regulator", "railroad track", "work train", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Track Tamper Workhead Load Ballast Plow Broom MOW Flatcar 1:87",
            car="a 50 ft flatcar", era="Modern (1960s-present)", colors="Yellow, Steel gray, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-28, 24, 60, 0.66, [0, 0, 4]], rear=[150, 24, 60, 0.7, [0, 0, 2]], close=[-34, 18, 60, 0.34, [-62, 0, 9]], parts=[-28, 32, 60, 0.4, [48, 0, 4]]),
       base_note="Everything prints as it rides.",
       assembly=["Glue the skids to the deck in the order shown, with even gaps: the two pairs of tamping units, the lift and line unit, the power pack, the spare tines, the broom and the plow."]),
    _L("watermain", "Water Main Load", 1,
       "Iron pipe for a town's water main and everything that goes in the trench with it. Two stacks of eighteen 18 ft pipes lie in three tiers, bells and spigots turned about, "
       "with strips between the tiers and side stakes wired over the top. Behind them are a skid of fifteen red fire hydrant heads with their nozzles, caps, bonnets and "
       "operating nuts, and a skid of ten flanged gate valves with bends, tees and a crate of glands. For a 50 ft flat." + _NOTE,
       [_p("Pipe-stack", G.pipe_stack, _WOOD, 2, (G.WP_Z, "Black"), "bearers brown, the pipe black"),
        _p("Pipe-stakes", G.pipe_stakes, _WOOD, 4, None, "brown"),
        _p("Hydrant-skid", G.hydrant_skid, _WOOD, 1, (G.HY_Z, "Red"), "skid brown, the hydrants red"),
        _p("Valve-skid", G.fitting_skid, _WOOD, 1, (G.HY_Z, "Cobalt Blue"), "skid brown, the valves and fittings blue")],
       "44.99", "HO Scale Water Main Load | Iron Pipe, Fire Hydrants, Gate Valves, Fittings | Flatcar Load | 1:87",
       ["water main", "iron pipe", "fire hydrant", "gate valve", "pipe load", "waterworks", "town construction", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Water Main Load Iron Pipe Fire Hydrants Gate Valves Flatcar 1:87",
            car="a 50 ft flatcar", era="Steam / Transition / Modern (1900s-present)", colors="Black, Red, Blue, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 26, 60, 0.66, [0, 0, 4]], rear=[152, 26, 60, 0.7, [0, 0, 2]], close=[-40, 22, 60, 0.36, [-62, 0, 8]], parts=[-24, 34, 60, 0.32, [66, 0, 4]]),
       base_note="The stakes print flat; everything else prints as it rides.",
       assembly=["Glue the two pipe stacks to the deck end to end.",
                 "Stand two pairs of stakes over each stack and glue them to the deck's edges.",
                 "Glue the hydrant skid and the valve skid to the deck behind the pipe."]),
    _L("wreck", "Wreck Cleanup Load", 1,
       "What the wrecking crew sends home after a pileup. A green boxcar's side, cut up with torches, lies stacked and chained at the head of the car: panels with their posts, rivets, sill and ladder, and half a folded "
       "door. Next are the remains of two trucks: a snapped side frame, a wheelset with a bent axle and loose springs. The car's stove-in end follows, bent up along a crease, with its brake "
       "wheel and a loose corner post, then seven kinked rails with joint bars and tie plates, and a yellow scrap tub heaped with rods, plate, springs and knuckles. For a 60 ft flat." + _NOTE,
       [_p("Boxcar-side", G.wreck_side, _WOOD, 1, (G.WK_Z, "Mistletoe Green"), "skid brown, the wreckage green"),
        _p("Chains", G.wreck_chain, "Black", 2, None, "black"),
        _p("Truck-parts", G.wreck_trucks, _WOOD, 1, (G.WK_Z, _STEEL), "boards brown, the truck parts steel gray"),
        _p("Boxcar-end", G.wreck_end, _WOOD, 1, (G.WK_Z, "Mistletoe Green"), "skid brown, the wreckage green"),
        _p("Bent-rail", G.bent_rail, _WOOD, 1, (G.WK_Z, "Dark Brown"), "skid brown, the rail dark brown"),
        _p("Scrap-tub", G.scrap_tub, "Sunflower Yellow", 1, (G.TB_Z, "Dark Brown"), "tub yellow, the scrap dark brown")],
       "44.99", "HO Scale Wreck Cleanup Load | Crushed Boxcar Side and End, Broken Trucks, Bent Rail, Scrap Tub | Flatcar Load | 1:87",
       ["train wreck", "derailment", "wreck train", "work train", "scrap load", "crushed boxcar", "mow load", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Train Wreck Cleanup Load Crushed Boxcar Bent Rail Trucks Flatcar 1:87",
            car="a 60 ft flatcar", era="Steam / Transition / Modern (1920s-present)", colors="Green, Steel gray, Dark brown, Yellow, Black, Brown", ship=6.95, pack=1.95),
       views=dict(hero=[-28, 28, 60, 0.7, [0, 0, 2]], rear=[150, 28, 60, 0.74, [0, 0, 2]], close=[-30, 38, 60, 0.4, [-60, 0, 2]], parts=[-28, 34, 60, 0.42, [62, 0, 2]]),
       base_note="The chains print flat; everything else prints as it rides.",
       assembly=["Glue the pieces to the deck in the order shown: boxcar side, truck parts, boxcar end, bent rail, scrap tub.",
                 "Slip the two chains over the boxcar side. Glue the corner irons to the load and the feet to the deck's edges."]),
    _L("fuselage", "Airliner Fuselage Load", 1,
       "A narrow-body airliner's fuselage in green primer, on its way whole from the factory that builds it to the plant that puts the wings on. It is 100 ft long and rides "
       "in two yellow shipping fixtures, its tail out over the next car the way the real ones travel. The skin has its frame and lap joints, passenger and "
       "cargo doors, overwing exits, real window openings with the dark cabin behind them, the flight deck's six windows, wheel wells, "
       "the bolted flange where the wing joins, and the pads for the fin and stabilizer. For an 89 ft flat with an idler car behind it (any flat). "
       "Made for the 0.4 mm nozzle. Generic aircraft: no maker's or railroad's marks.",
       [_p("Nose", J.fuselage_nose, "Grass Green", 1, None, "primer green, printed nose up"),
        _p("Flight-deck-glass", J.deck_glass, "Black", 1, None, "black; slides up inside the nose behind its windows"),
        _p("Forward-section", J.fuselage_forward, "Grass Green", 1, None, "primer green, printed on end"),
        _p("After-section", J.fuselage_after, "Grass Green", 1, None, "primer green, printed on end"),
        _p("Tail", J.fuselage_tail, "Grass Green", 1, None, "primer green, printed tail up"),
        _p("Joint-ring", J.joint_ring, "Grass Green", 2, None, "any color; hidden inside, joins the sections"),
        _p("Joint-ring-tail", J.joint_ring_tail, "Grass Green", 1, None, "any color; hidden inside, joins the tail"),
        _p("Window-strip", J.window_strip, "Black", 4, None, "black; behind the windows"),
        _p("Window-strip-short", J.window_strip_short, "Black", 2, None, "black; behind the nose section's windows"),
        _p("Saddle", J.saddle, "Sunflower Yellow", 4, None, "yellow, printed on its side"),
        _p("Fixture-sled", J.sled, "Sunflower Yellow", 2, None, "yellow")],
       "69.99", "HO Scale Airliner Fuselage Load | Green Primer Jet Fuselage in Shipping Fixtures | 89 ft Flatcar Load | 1:87",
       ["airliner fuselage", "aircraft load", "airplane parts", "jet fuselage", "aerospace train", "oversize load", "modern railroad", "89 ft flatcar", "flatcar load", "ho scale load"] + _TAIL[:3],
       dict(ebay="HO Scale Airliner Fuselage Load Green Jet Body in Fixtures 89 ft Flatcar 1:87",
            car="an 89 ft flatcar with a second flat behind it", era="Modern (1967-present)", colors="Primer green, Yellow, Black", ship=9.95, pack=2.75),
       views=dict(hero=[-26, 18, 60, 0.78, [0, 0, 12]], rear=[152, 18, 60, 0.8, [0, 0, 12]], close=[-34, 14, 60, 0.36, [-150, 0, 26]], tail=[-150, 16, 60, 0.4, [120, 0, 24]], wing=[-20, 6, 60, 0.36, [-40, 0, 22]]),
       base_note="The four fuselage sections print standing on their joints, the saddles on their sides, the rest flat.",
       assembly=["Slide the black ring up inside the nose until it seats behind the flight deck's windows, and glue it.",
                 "Glue the black strips to the flats inside the skin behind the windows: the short ones in the nose section, a long one each side in the forward and after sections. Keep them 5 mm back from the joints.",
                 "Glue a joint ring halfway into the back of the nose section and slide the forward section onto it, windows in line; do the same for the after section. The tail has its own ring, a little smaller at one end: that end goes into the tail.",
                 "Glue two saddles upright on each yellow sled, one at each end.",
                 "Glue the sleds to the deck of the 89 ft car, one ahead of the wing joint and one behind it, and set the fuselage in the saddles. It can stay loose, so the cars can be handled separately."]),
])
