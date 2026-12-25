"""Pack entries for the rocketry flatcar loads (geometry in hoarch.flatloads4), made for the 0.2 mm nozzle
(LOADS_ROCKETRY.md). Same schema as hoarch.loads2; hoarch.packs merges them in. Generic hardware only: no
agency or company names, marks or flags."""
from . import flatloads4 as G
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene=G.SCENES[key], **k)


_ERA = "Space age (1960s-present)"
_NOTE = " Made for the 0.2 mm nozzle. Generic hardware: no agency or maker's marks."

PACKS4 = dict([
    _L("srb", "Solid Rocket Booster Segment Load", 1,
       "A solid rocket booster motor segment on its way from the casting plant, on a 60 ft flatcar: the steel case with "
       "its clevis joint ring at one end (the row of pin holes all round it and the clevis slot in its face), the "
       "propellant's bore, the factory joint midway with its own pin row, the tang end under its protective cover with "
       "radial stiffeners and lifting lugs, and the handling lugs; on two fabricated yellow shipping saddles with liner "
       "pads and gussets. The segment prints in two halves split along its axis." + _NOTE,
       [_p("Segment-upper", G.srb_upper, "Light Gray", 1, None, "prints on its joint face"),
        _p("Segment-lower", G.srb_lower, "Light Gray", 1, None, "prints on its joint face"),
        _p("End-cover", G.srb_cover, "Black", 1, None, "prints on its face"),
        _p("Saddle", G.srb_saddle, "Sunflower Yellow", 2)],
       "36.99", "HO Scale Solid Rocket Booster Segment | Space Program 60 ft Flatcar Load | Printed | 1:87",
       ["rocket booster", "solid rocket motor", "booster segment", "space program", "rocket parts", "launch site",
        "space shuttle era", "aerospace", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Solid Rocket Booster Segment Space Program 60 ft Flatcar Load 1:87",
            car="a 60 ft flatcar", era=_ERA, colors="Light Gray, Yellow, Black", ship=6.5, pack=1.75),
       base_note="The segment prints in two halves on their joint faces, the cover on its face, the saddles upright.",
       assembly=["Glue the segment's two halves together on their joint faces, the pin holes lined up.",
                 "Glue the saddles across the deck, then lay the segment in them and fit the cover over its tang end."]),
    _L("heavyengine", "Heavy Rocket Engine Load", 1,
       "A big kerosene and oxygen rocket engine standing in its yellow transport ring on a 40 ft flatcar: the bell "
       "nozzle with its tube-wall bands and stiffener rings, the combustion chamber, the injector dome, the turbopump "
       "with its turbine exhaust manifold, the propellant ducts with their flanges, the gimbal block and the transport "
       "ring's feet and tie-down lugs. Printed in one piece, the colour changing above the ring." + _NOTE,
       [_p("Engine", G.heavy_engine, "Sunflower Yellow", 1, (G.HE_STAND, "Iron Gray Metallic"), "ring yellow, the engine dark steel")],
       "29.99", "HO Scale Heavy Rocket Engine in Transport Ring | Space Program Flatcar Load | Printed | 1:87",
       ["rocket engine", "liquid rocket", "space program", "rocket nozzle", "launch site", "aerospace", "moon rocket",
        "rocket parts", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Heavy Rocket Engine in Transport Ring Space Program Flatcar Load 1:87",
            car="a 40 ft flatcar", era=_ERA, colors="Yellow, Dark Steel", ship=5.5, pack=1.25),
       base_note="The engine prints standing on its ring, nozzle down."),
    _L("interstage", "Isogrid Interstage Load", 1,
       "A rocket interstage ring standing on its yellow fixture in the well of a depressed-centre flatcar: the black "
       "composite barrel with its isogrid of triangular pockets inside, the ring frames at both ends with their attach "
       "fittings and bolt rows, the separation joint, and the fixture's lugs. Printed in one piece." + _NOTE,
       [_p("Interstage", G.interstage, "Sunflower Yellow", 1, (G.IS_FIX, "Black"), "fixture yellow, the interstage black")],
       "26.99", "HO Scale Rocket Interstage on Fixture | Depressed Center Flatcar Load | Printed | 1:87",
       ["rocket interstage", "isogrid", "space program", "rocket parts", "launch site", "aerospace", "rocket stage",
        "depressed center", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Rocket Isogrid Interstage on Fixture Depressed Center Flatcar Load 1:87",
            car="a depressed-centre flatcar", era=_ERA, colors="Yellow, Black", ship=5.5, pack=1.25),
       base_note="The interstage prints standing on its fixture; the isogrid ribs inside lean at 45 degrees."),
    _L("legsfins", "Landing Legs and Grid Fins Load", 1,
       "The landing gear of a reusable booster on a 50 ft flatcar: four landing legs with their telescoping struts and "
       "foot pads stacked two high on dunnage, and four titanium grid fins standing in their crate. Black legs, dark "
       "steel fins, timber crate." + _NOTE,
       [_p("Landing-leg", G.landing_leg, "Black", 4, None, "prints flat"),
        _p("Grid-fin", G.grid_fin, "Iron Gray Metallic", 4, None, "prints flat"),
        _p("Fin-crate", G.fin_crate, "Cocoa Brown", 1),
        _p("Dunnage", G.lg_dunnage, "Cocoa Brown", 3)],
       "27.99", "HO Scale Booster Landing Legs and Grid Fins | Reusable Rocket Flatcar Load | Printed | 1:87",
       ["landing legs", "grid fins", "reusable rocket", "rocket booster", "space program", "rocket parts", "aerospace",
        "launch site", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Reusable Booster Landing Legs and Grid Fins Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Modern (2010s-present)", colors="Black, Dark Steel, Brown", ship=5.5, pack=1.25),
       base_note="The legs and fins print flat, the crate on its skids.",
       assembly=["Glue three dunnage timbers across the deck and the legs on them, two layers, feet at opposite ends.",
                 "Stand the four grid fins in the crate's slots at the far end."]),
    _L("aftskirt", "Booster Aft Skirt and Nozzle Load", 1,
       "The aft end of a solid rocket booster on a 50 ft flatcar, each part in its yellow shipping fixture: the flared "
       "aft skirt with its stiffening ribs, hold-down posts and their shoes, the attach ring and access doors; and the "
       "nozzle with its flex bearing, throat housing and exit cone in black." + _NOTE,
       [_p("Aft-skirt", G.aft_skirt, "Sunflower Yellow", 1, (G.RK_FIX, "Light Gray"), "fixture yellow, the skirt gray"),
        _p("Nozzle", G.booster_nozzle, "Sunflower Yellow", 1, (G.RK_FIX, "Black"), "fixture yellow, the nozzle black")],
       "29.99", "HO Scale Rocket Booster Aft Skirt and Nozzle | Space Program Flatcar Load | Printed | 1:87",
       ["booster aft skirt", "rocket nozzle", "solid rocket motor", "space program", "rocket parts", "launch site",
        "aerospace", "space shuttle era", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Rocket Booster Aft Skirt and Nozzle Space Program Flatcar Load 1:87",
            car="a 50 ft flatcar", era=_ERA, colors="Light Gray, Black, Yellow", ship=6.0, pack=1.50),
       base_note="Both print standing on their fixtures."),
    _L("forward", "Booster Forward Assembly Load", 1,
       "The forward end of a solid rocket booster on a 40 ft flatcar, in three yellow fixtures: the nose cone with its "
       "tip and access panels, the frustum with its separation motor ports and stiffening rings, and the forward skirt "
       "with its attach fittings and bolt rows." + _NOTE,
       [_p("Nose-cone", G.nose_cone, "Sunflower Yellow", 1, (G.RK_FIX, "Light Gray")),
        _p("Frustum", G.frustum, "Sunflower Yellow", 1, (G.RK_FIX, "Light Gray")),
        _p("Forward-skirt", G.forward_skirt, "Sunflower Yellow", 1, (G.RK_FIX, "Light Gray"))],
       "27.99", "HO Scale Rocket Booster Nose Cone Frustum and Skirt | Space Flatcar Load | Printed | 1:87",
       ["nose cone", "rocket booster", "space program", "rocket parts", "launch site", "aerospace", "space shuttle era",
        "booster frustum", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Rocket Booster Nose Cone Frustum Forward Skirt Space Flatcar Load 1:87",
            car="a 40 ft flatcar", era=_ERA, colors="Light Gray, Yellow", ship=5.5, pack=1.25),
       base_note="Each prints standing on its fixture."),
    _L("engines", "Hydrogen Engine Trio Load", 1,
       "Three staged-combustion hydrogen and oxygen engines in their yellow handling fixtures on a 40 ft flatcar: each "
       "with its long regeneratively cooled nozzle and tube-wall bands, the powerhead with its high-pressure "
       "turbopumps and hot-gas manifold, the feed ducts and the gimbal mount. Bright steel." + _NOTE,
       [_p("Engine", G.hydrogen_engine, "Sunflower Yellow", 3, (G.RK_FIX, "Silver"), "fixture yellow, the engine silver")],
       "32.99", "HO Scale Hydrogen Rocket Engines 3 pc in Fixtures | Space Program Flatcar Load | 1:87",
       ["rocket engines", "hydrogen engine", "space program", "space shuttle era", "rocket parts", "launch site",
        "aerospace", "rocket nozzle", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Hydrogen Rocket Engines 3 pc in Fixtures Space Program Flatcar Load",
            car="a 40 ft flatcar", era=_ERA, colors="Silver, Yellow", ship=5.5, pack=1.25),
       base_note="Each engine prints standing on its fixture, nozzle down."),
    _L("upperstage", "Upper Stage Load", 1,
       "A rocket upper stage lying in its yellow transport saddles on a 50 ft flatcar: the tank barrel with its "
       "triangular stringers and frames, the forward ring with its closure plate and lifting fittings, the aft skirt "
       "cone, and the engine under its black shipping cover with strap bands and lifting lugs. The stage prints in two "
       "halves split along its axis." + _NOTE,
       [_p("Stage-upper", G.us_upper, "Silver", 1, None, "prints on its joint face"),
        _p("Stage-lower", G.us_lower, "Silver", 1, None, "prints on its joint face"),
        _p("Engine-cover", G.us_engine_cover, "Black", 1, None, "prints standing"),
        _p("Saddle", G.us_saddle, "Sunflower Yellow", 2)],
       "29.99", "HO Scale Rocket Upper Stage in Transport Saddles | Space Program Flatcar Load | 1:87",
       ["upper stage", "rocket stage", "space program", "rocket parts", "launch site", "aerospace", "satellite launch",
        "rocket tank", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Rocket Upper Stage in Transport Saddles Space Program Flatcar Load",
            car="a 50 ft flatcar", era=_ERA, colors="Silver, Black, Yellow", ship=5.5, pack=1.25),
       base_note="The stage prints in two halves on their joint faces, the cover standing, the saddles upright.",
       assembly=["Glue the stage's halves together on their joint faces.",
                 "Glue the saddles across the deck, lay the stage in them, and glue the cover over its aft end."]),
    _L("fairing", "Payload Fairing Load", 1,
       "The two halves of a rocket's payload fairing standing in their yellow fixtures on a 40 ft flatcar, one turned "
       "to show its inside: the cylinder and tangent-ogive nose with its rounded tip, the separation rails along both "
       "split edges, the base ring, the ring frames inside and the cone bulkhead closing the nose, the acoustic vent "
       "door. White." + _NOTE,
       [_p("Fairing-half", G.fairing_half, "Sunflower Yellow", 2, (G.RK_FIX, "White"), "fixture yellow, the half white; print with a brim")],
       "27.99", "HO Scale Rocket Payload Fairing Halves on Fixtures | Space Flatcar Load | Printed | 1:87",
       ["payload fairing", "rocket nose", "space program", "satellite launch", "rocket parts", "launch site", "aerospace",
        "rocket fairing", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Rocket Payload Fairing Halves on Fixtures Space Program Flatcar Load",
            car="a 40 ft flatcar", era=_ERA, colors="White, Yellow", ship=6.0, pack=1.50),
       base_note="Each half prints standing on its fixture; the nose's inside closes under a 45 degree cone."),
    _L("tank", "Tank Dome and Barrel Load", 1,
       "Rocket propellant tank sections from the weld shop on a 40 ft flatcar, each on a yellow fixture: an ellipsoidal "
       "tank dome with its twelve gore welds, Y-ring, manhole cover and bolt circle, and fill and drain fitting; and an "
       "orthogrid barrel section with its vertical ribs, chamfered horizontal ribs and weld lands inside. Bare "
       "aluminium." + _NOTE,
       [_p("Dome", G.tank_dome, "Sunflower Yellow", 1, (G.RK_FIX, "Silver")),
        _p("Barrel", G.tank_barrel, "Sunflower Yellow", 1, (G.RK_FIX, "Silver"))],
       "26.99", "HO Scale Rocket Tank Dome and Orthogrid Barrel | Space Program Flatcar Load | 1:87",
       ["rocket tank", "tank dome", "orthogrid", "space program", "rocket parts", "launch site", "aerospace",
        "weld shop", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Rocket Tank Dome and Orthogrid Barrel Space Program Flatcar Load 1:87",
            car="a 40 ft flatcar", era=_ERA, colors="Silver, Yellow", ship=5.5, pack=1.25),
       base_note="Both print standing on their fixtures; the barrel's ribs inside are chamfered to print."),
    _L("dewar", "Liquid Hydrogen Dewar Load", 1,
       "A 40 ft cryogenic tank container for liquid hydrogen on two container bolsters on a 50 ft flatcar: the vacuum-"
       "jacketed vessel with 2:1 heads and girth rings, the end frames with corner castings, posts, rails and diagonals "
       "to the heads, the gritted walkway along the top, relief valves piped to the vent stack, the piping cabinet "
       "with its doors and louvres under the rear head, the vacuum pump-out port, the pressure-building line and the "
       "gauge box. White. Prints in two halves split along its axis." + _NOTE,
       [_p("Container-upper", G.dewar_upper, "White", 1, None, "prints on its joint face"),
        _p("Container-lower", G.dewar_lower, "White", 1, None, "prints on its joint face"),
        _p("Bolster", G.dw_bolster, "Black", 2, None, "twistlock cones locate the corner castings")],
       "29.99", "HO Scale Liquid Hydrogen Cryogenic Tank Container | Space Program Flatcar Load | 1:87",
       ["liquid hydrogen", "cryogenic tank", "tank container", "space program", "launch site", "rocket fuel",
        "aerospace", "iso container", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Liquid Hydrogen Cryogenic Tank Container Space Program Flatcar Load",
            car="a 50 ft flatcar", era=_ERA, colors="White, Black", ship=5.5, pack=1.25),
       base_note="The container prints in two halves on their joint faces; the bolsters print flat.",
       assembly=["Glue the container's halves together on their joint faces.",
                 "Glue the bolsters across the deck 136 mm apart; the container's bottom corner castings sit over their "
                 "twistlock cones."]),
    _L("tubebank", "Helium Tube Bank Load", 1,
       "A bank of nine high-pressure helium tubes on a 50 ft flatcar: the tubes through five bulkheads with flanges, "
       "clamp collars, bolts and corner castings; the domed front ends with their neck plugs; the deck with its channel "
       "side rails; and the rear valve cabinet with its doors, louvres, hinges, gauges, the fill connections on both "
       "sides and the relief vents on its roof. Printed in one piece." + _NOTE,
       [_p("Tube-bank", G.tube_bank, "Black", 1, (G.HT_BASE, "Light Gray"), "deck black, the bank gray")],
       "27.99", "HO Scale Helium Tube Bank Module | Space Program Gas Flatcar Load | Printed | 1:87",
       ["helium tubes", "tube trailer", "gas cylinders", "space program", "launch site", "industrial gas", "aerospace",
        "high pressure", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Helium Tube Bank Module Space Program Gas Flatcar Load 1:87",
            car="a 50 ft flatcar", era=_ERA, colors="Light Gray, Black", ship=5.5, pack=1.25),
       base_note="The bank prints upright on its deck; the tubes' undersides nest each on the one below."),
    _L("tower", "Launch Tower Module Load", 1,
       "A launch tower module with its umbilical swing arm on a 50 ft flatcar: the module standing upright, its four "
       "legs on base plates, girts at each level with chevron and knee braces, gusset plates at the nodes, lifting "
       "lugs on the legs, the pipe riser with its clamps and the cable tray riser inside; and the swing arm lying on "
       "its side on dunnage, a Warren truss with its hose tray and three black hoses, the hinge column with its "
       "knuckles and the umbilical carrier plate with its connector plates. Pad red." + _NOTE,
       [_p("Tower-module", G.tower_module, "Red", 1, None, "prints upright; print with a brim"),
        _p("Swing-arm", G.swing_arm, "Light Gray", 1, (G.SA_T, "Black"), "prints on its side, the hoses black"),
        _p("Dunnage", G.sa_dunnage, "Cocoa Brown", 3)],
       "29.99", "HO Scale Launch Tower Module and Umbilical Swing Arm | Launch Pad Flatcar Load | 1:87",
       ["launch tower", "launch pad", "umbilical arm", "space program", "launch site", "lattice tower", "aerospace",
        "steel structure", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Launch Tower Module and Umbilical Swing Arm Launch Pad Flatcar Load",
            car="a 50 ft flatcar, or a launch pad scene", era=_ERA, colors="Red, Light Gray, Black, Brown", ship=6.0,
            pack=1.50),
       base_note="The module prints upright (no girt spans more than 11 mm); the swing arm prints on its side.",
       assembly=["Glue the module at one end of the deck.",
                 "Glue three dunnage timbers across the rest of the deck and lay the swing arm on them, hoses up."]),
    _L("treads", "Crawler Tread Shoe Load", 1,
       "Replacement parts for a giant tracked crawler transporter on a 40 ft flatcar: five pallets of cast tread shoes, "
       "two to a pallet, each shoe with its grouser, side lugs, staggered hinge knuckles with pin bores and cored "
       "pockets, banded down; and a pallet of four track rollers with flanges, hubs and bolt circles." + _NOTE,
       [_p("Shoe-pallet", G.shoe_pallet, "Cocoa Brown", 5, (G.CT_PAL, "Iron Gray Metallic"), "pallet brown, the shoes dark steel"),
        _p("Roller-pallet", G.roller_pallet, "Cocoa Brown", 1, (G.CT_PAL, "Iron Gray Metallic"), "pallet brown, the rollers dark steel")],
       "24.99", "HO Scale Crawler Transporter Tread Shoes and Rollers | Space Program Flatcar Load | 1:87",
       ["crawler transporter", "tread shoes", "track rollers", "space program", "launch site", "steel castings",
        "aerospace", "heavy equipment", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Crawler Transporter Tread Shoes and Rollers Space Program Flatcar Load",
            car="a 40 ft flatcar", era=_ERA, colors="Dark Steel, Brown", ship=5.0, pack=1.25),
       base_note="Every pallet prints flat, the steel on top."),
    _L("deflector", "Launch Pad Flame Deflector Load", 1,
       "A flame deflector for a launch pad's flame trench on a 40 ft flatcar: the two concave flame surfaces with "
       "their refractory panel joints, the rounded ridge with its spray bar, the deluge headers and nozzles along both "
       "lips, the raised edge angles, the ribbed end walls, the wheel trucks that run it into the trench and the "
       "lifting lugs; with two pallets of refractory brick in running bond." + _NOTE,
       [_p("Deflector", G.flame_deflector, "Black", 1, (G.FD_BASE, "Gray"), "wheel frame black, the deflector gray"),
        _p("Brick-pallet", G.brick_pallet, "Cocoa Brown", 2, (G.CT_PAL, "Desert Tan"), "pallet brown, the bricks tan")],
       "27.99", "HO Scale Launch Pad Flame Deflector and Refractory Brick | Space Flatcar Load | 1:87",
       ["flame deflector", "launch pad", "flame trench", "space program", "launch site", "refractory brick",
        "aerospace", "steel structure", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Launch Pad Flame Deflector and Refractory Brick Space Flatcar Load",
            car="a 40 ft flatcar, or a launch pad scene", era=_ERA, colors="Gray, Black, Tan, Brown", ship=5.5, pack=1.25),
       base_note="The deflector prints upright, its flame surfaces facing up; the brick pallets print flat."),
    _L("satcon", "Satellite Shipping Container Load", 1,
       "A satellite on its way to the launch site in an environmental shipping container on a 50 ft flatcar: the skid "
       "with its forklift tunnels and tie-down rings, the ribbed base tub, the bolted flange joint, the ribbed cover "
       "with its curved roof and lifting lugs, the environmental control unit with its louvres and fan, the "
       "instrument box, purge fittings and humidity indicator, and placards along both sides. White on a blue "
       "skid." + _NOTE,
       [_p("Container", G.sat_container, "Cobalt Blue", 1, (G.SC_SKID, "White"), "skid blue, the container white")],
       "26.99", "HO Scale Satellite Shipping Container | Space Program Flatcar Load | Printed in Color | 1:87",
       ["satellite", "shipping container", "space program", "launch site", "aerospace", "satellite launch",
        "clean room", "spacecraft", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Satellite Environmental Shipping Container Space Program Flatcar Load",
            car="a 50 ft flatcar", era=_ERA, colors="White, Blue", ship=5.5, pack=1.25),
       base_note="The container prints upright on its skid."),
    _L("motors", "Solid Upper Stage Motor Load", 1,
       "Solid kick-stage motors in their yellow handling cups on a 40 ft flatcar: a large and two small spherical "
       "titanium motors, each with the attach ring round its equator and its nozzle pointing up, and a cylindrical "
       "black composite motor with its skirt bands, cable raceway and nozzle. Each motor prints in one piece with its "
       "cup." + _NOTE,
       [_p("Sphere-motor-large", G.sphere_motor_large, "Sunflower Yellow", 1, (G._sphere_rim(9.0), "Silver"), "cup yellow, the motor silver"),
        _p("Sphere-motor-small", G.sphere_motor_small, "Sunflower Yellow", 2, (G._sphere_rim(7.0), "Silver"), "cup yellow, the motor silver"),
        _p("Cylinder-motor", G.cyl_motor, "Sunflower Yellow", 1, (G.CM_RIM, "Black"), "cup yellow, the motor black")],
       "24.99", "HO Scale Solid Rocket Kick Stage Motors in Cups | Space Program Flatcar Load | 1:87",
       ["solid rocket motor", "kick stage", "space program", "satellite launch", "rocket parts", "launch site",
        "aerospace", "upper stage", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Solid Rocket Kick Stage Motors 4 pc in Cups Space Program Flatcar Load",
            car="a 40 ft flatcar", era=_ERA, colors="Silver, Black, Yellow", ship=5.0, pack=1.25),
       base_note="Each motor prints standing in its cup; the cup holds it to its 45 degree line."),
    _L("vjpipe", "Vacuum-Jacketed Pipe Load", 1,
       "Cryogenic vacuum-jacketed pipe for a launch pad on a 50 ft flatcar: four straight spools on a timber pallet, "
       "each with its bellows, male bayonet and female housing, pump-out port, relief and support shoes; and a pallet "
       "of a U-bend, an elbow and a cryogenic valve on its spool with the extended bonnet, actuator and position "
       "indicator. Bright steel." + _NOTE,
       [_p("Spool-pallet", G.vj_spools, "Cocoa Brown", 1, (G.VJ_PAL, "Silver"), "pallet brown, the pipe silver"),
        _p("Bend-pallet", G.vj_bends, "Cocoa Brown", 1, (G.VJ_PAL, "Silver"), "pallet brown, the pipe silver")],
       "24.99", "HO Scale Vacuum Jacketed Cryogenic Pipe Spools | Launch Pad Flatcar Load | Printed | 1:87",
       ["cryogenic pipe", "vacuum jacketed", "pipe spools", "space program", "launch pad", "launch site", "aerospace",
        "industrial pipe", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Vacuum Jacketed Cryogenic Pipe Spools Launch Pad Flatcar Load 1:87",
            car="a 50 ft flatcar", era=_ERA, colors="Silver, Brown", ship=5.0, pack=1.25),
       base_note="Both pallets print flat; the pipe lies in the deck to its 45 degree line."),
    _L("loadskid", "Propellant Loading Skid Load", 1,
       "A cryogenic propellant loading skid for a launch pad on a 40 ft flatcar: the submerged pump in its jacketed "
       "sump with motor, cooling fins, terminal box and lifting eye; the jacketed discharge line on its stands through "
       "the filter, two valves and the flow meter to the outlet bayonet; the return line to the vent header with its "
       "relief valves and vent stack; the control cabinet; and two pallets of coiled transfer hose." + _NOTE,
       [_p("Loading-skid", G.loading_skid, "Black", 1, (G.LS_SKID, "Silver"), "skid black, the plant silver"),
        _p("Hose-pallet", G.hose_pallet, "Cocoa Brown", 2, (G.CT_PAL, "Black"), "pallet brown, the hose black")],
       "27.99", "HO Scale Cryogenic Propellant Loading Skid and Hose | Launch Pad Flatcar Load | 1:87",
       ["propellant skid", "cryogenic pump", "launch pad", "space program", "launch site", "rocket fuel", "aerospace",
        "industrial skid", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Cryogenic Propellant Loading Skid and Hose Launch Pad Flatcar Load",
            car="a 40 ft flatcar", era=_ERA, colors="Silver, Black, Brown", ship=5.0, pack=1.25),
       base_note="The skid prints upright; the hose pallets flat."),
    _L("copv", "Pressure Vessel Crate Load", 1,
       "Composite overwrapped pressure vessels for a launch vehicle in foam-lined transport cases on a 40 ft flatcar: "
       "two cases of three cylinders with their domes, overwrap band joints and polar bosses, and a case of six "
       "spheres with their bosses and fittings; each case with its hinge knuckles, latches, handles and finger "
       "notches in the foam. Black carbon in gray cases." + _NOTE,
       [_p("Cylinder-case", G.copv_case_cyl, "Gray", 2, (G.CP_FOAM, "Black"), "case gray, the vessels black"),
        _p("Sphere-case", G.copv_case_sph, "Gray", 1, (G.CP_FOAM, "Black"), "case gray, the vessels black")],
       "22.99", "HO Scale Composite Pressure Vessels in Foam Cases | Space Program Flatcar Load | 1:87",
       ["pressure vessels", "copv", "carbon fiber", "space program", "rocket parts", "launch site", "aerospace",
        "transport case", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Composite Pressure Vessels in Foam Cases Space Program Flatcar Load",
            car="a 40 ft flatcar", era="Modern (1990s-present)", colors="Black, Gray", ship=5.0, pack=1.25),
       base_note="Each case prints flat; the vessels sit in the foam to their 45 degree line."),
])
