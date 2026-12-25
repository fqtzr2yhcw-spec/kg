"""Pack entries for the railroad shop flatcar loads (geometry in hoarch.flatloads5, 5b and 5c), made for the
0.2 mm nozzle (LOADS_RAILSHOP.md). Same schema as hoarch.loads2; hoarch.packs merges them in. Generic hardware
only: no railroad, builder or maker names or marks."""
from . import flatloads5 as G
from . import flatloads5b as D
from . import flatloads5c as C
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**G.SCENES, **D.SCENES, **C.SCENES}[key], **k)


_NOTE = " Made for the 0.2 mm nozzle. Generic hardware: no railroad or builder's marks."

PACKS5 = dict([
    _L("trucks", "Diesel Locomotive Truck Load", 1,
       "Two rebuilt three-axle diesel locomotive trucks out of the shop, on their blocking on a 50 ft flatcar. Each "
       "side frame has deep pedestal jaws with binders and shim blocks, the journal boxes with their bearing end "
       "caps, a pair of coil springs in each spring window, recessed panels, three brake cylinders, the primary "
       "dampers at the end axles, two secondary spring nests on top, the brake pipe in its clips under the top lip, "
       "and a sand box on each end. Between the frames are the motor transoms with their cover plates, the sloped "
       "end transoms, three wheelsets with their brake shoes, and three nose-suspended traction motors, two facing "
       "one way and one the other, each with its gear case, commutator covers, blower inlet and bellows, terminal "
       "box and nose lug. Each truck prints in one piece, the colour changing at the top of the blocking." + _NOTE,
       [_p("Truck", G.loco_truck, "Cocoa Brown", 2, (G.TR_H0, "Black"), "blocking brown, the truck black")],
       "39.99", "HO Scale Diesel Locomotive Trucks 2 pc | Three-Axle Rebuilt Trucks Flatcar Load | Printed | 1:87",
       ["diesel locomotive", "locomotive trucks", "three axle truck", "traction motors", "diesel shop",
        "locomotive parts", "rebuilt trucks", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Diesel Locomotive Trucks 2 pc Three Axle Traction Motors Flatcar Load",
            car="a 50 ft flatcar", era="Diesel (1950s-present)", colors="Black, Brown", ship=6.0, pack=1.50),
       base_note="Each truck stands on its own blocking (two runners and the cross timbers) and prints upright.",
       assembly=["Glue the trucks along the deck, one towards each end, their blocking square to the car."]),
    _L("powerracks", "Power Assembly Rack Load", 1,
       "Eighteen diesel engine power assemblies going to or from the rebuild shop, six to a steel shipping rack, three "
       "racks across a 40 ft flatcar. Each assembly lies on its side: the cylinder head with its rocker shaft, three "
       "rocker arms, hold-down crab and exhaust flange; the liner with its water jacket, sealing flange and the belt "
       "of air ports; the piston skirt with its ring grooves; the I-section connecting rod and the big end with its "
       "cap, split line and bolts. Each rack has channel edges, fork pockets, corner lifting lugs, and two saddles "
       "under every liner with a strap and nuts. Each rack prints in one piece, the colour changing at its deck."
       + _NOTE,
       [_p("Rack", G.power_rack, "Pumpkin Orange", 3, (G.PA_RACK, "Gray"), "rack orange, six assemblies gray")],
       "32.99", "HO Scale Diesel Engine Power Assemblies 18 pc on 3 Racks | Locomotive Shop Flatcar Load | 1:87",
       ["power assemblies", "diesel engine parts", "locomotive engine", "diesel shop", "cylinder liners",
        "engine rebuild", "locomotive parts", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Diesel Engine Power Assemblies 18 pc on Racks Flatcar Load 1:87",
            car="a 40 ft flatcar", era="Diesel (1950s-present)", colors="Orange, Gray", ship=5.5, pack=1.25),
       base_note="Each rack prints flat on its deck.",
       assembly=["Glue the racks across the deck, evenly spaced."]),
    _L("saddle", "Steam Cylinder Saddle Load", 1,
       "Two new cast steel cylinder and saddle castings for big steam locomotives, in red-oxide primer, on cribbing on "
       "a 40 ft flatcar, each with its front heads towards the nearer end of the car. Each casting has: both cylinders, "
       "with their front head flanges, covers, sixteen-bolt circles and drain cocks; both valve chests, with heads, "
       "tail-rod bosses and bands; the steam pipe flanges and the cast lifting lugs; and the saddle itself, with the "
       "smokebox seat, its bolting lands and bolt rows, the exhaust pad, the frame slots and frame bolts, and the ribs "
       "on its front face. At the back the bores stand open, ringed with stud holes, as they come from the foundry. "
       "Between the castings rides a pallet of the machined parts that go with them: two crossheads, four guide bars, "
       "two cylinder head covers and two valve chest bushings. Each casting prints standing on its rear face." + _NOTE,
       [_p("Saddle", G.cylinder_saddle, "Brown", 2, None, "prints standing on its rear face"),
        _p("Crib", G.saddle_crib, "Cocoa Brown", 4),
        _p("Parts-pallet", G.motion_pallet, "Cocoa Brown", 1, (G.CS_PAL, "Silver"), "pallet brown, the parts silver")],
       "34.99", "HO Scale Steam Locomotive Cylinder Saddle Castings 2 pc | Back Shop Foundry Flatcar Load | 1:87",
       ["steam locomotive", "cylinder saddle", "steam cylinders", "back shop", "steam era", "locomotive parts",
        "foundry casting", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Steam Locomotive Cylinder Saddle Castings 2 pc and Parts Flatcar Load",
            car="a 40 ft flatcar", era="Steam (1900s-1950s)", colors="Red Oxide, Brown, Silver", ship=5.5, pack=1.25),
       base_note="Each casting prints standing on its rear face; the cribs and the pallet print flat.",
       assembly=["Glue two cribs across the deck near each end, then a casting on each pair, its cylinders across the "
                 "car and its front heads towards the end.",
                 "The parts pallet goes in the middle of the car."]),
    _L("combos", "Traction Motor and Wheel Combo Load", 1,
       "Four rebuilt traction motor and wheel sets, combos as the diesel shop calls them, riding in a yellow steel "
       "cradle on a 40 ft flatcar. Each motor has its frame with bolted end bells, commutator covers, blower inlet, "
       "cable leads, axle caps with their oil boxes, the nose lug, and the gear case with its split flange; it hangs on "
       "a 40 in wheelset in bright steel with black roller bearings and end caps. The cradle has curved chocks at every "
       "wheel, a braced stand under every motor's nose, and lifting eyes." + _NOTE,
       [dict(_p("Motor", D.combo_motor, "Titan Gray", 4, None, "stands on its end; print with a brim, and keep copies 10 mm apart"), space=3.5),
        _p("Wheel", D.combo_wheel, "Silver", 8, (D.CB_CHANGE, "Black"), "wheel silver, the bearing black"),
        _p("Axle", D.combo_axle, "Titan Gray", 4, None, "lies on its flat"),
        _p("Cradle", D.combo_cradle, "Sunflower Yellow", 1)],
       "39.99", "HO Scale Traction Motor and Wheel Combos 4 pc in Cradle | Diesel Shop Flatcar Load | Printed | 1:87",
       ["traction motor", "wheel combos", "locomotive wheels", "diesel locomotive", "diesel shop", "locomotive parts",
        "railroad shop", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Traction Motor Wheel Combos 4 pc in Cradle Diesel Shop Flatcar Load",
            car="a 40 ft flatcar", era="Diesel (1950s-present)", colors="Gray, Silver, Black, Yellow", ship=6.0, pack=1.50),
       process={"reduce_crossing_wall": "1"},
       base_note="The motors print standing on end, the wheels on their backs, the axles on their flats, the cradle flat.",
       assembly=["Slide an axle through each motor's axle bore and glue its ends into the wheels' sockets; the "
                 "bearings face out.",
                 "Set each combo in the cradle: the wheels go between the chocks and the motor's nose on its stand. Glue the "
                 "treads to the chocks.",
                 "Glue the cradle down the middle of the car."]),
    _L("crankshaft", "Locomotive Crankshaft Load", 1,
       "The running gear of two sixteen-cylinder diesel engines, machined and ready to ship on a 50 ft flatcar. Two "
       "crankshafts lie in timber beds, each with eight throws a quarter turn apart between their counterweights, "
       "collared journals with oil holes, the drilled coupling flange, the timing gear and the damper. A grooved rack "
       "holds six camshafts with every lobe turned. A pallet carries twelve main bearing caps with their shells and "
       "bolts, two idler gears, a pinion and thrust collars." + _NOTE,
       [_p("Crankshaft", D.crankshaft, "Cocoa Brown", 2, (D.CK_H, "Silver"), "timber bed brown, the shaft silver"),
        _p("Camshaft-rack", D.camshaft_rack, "Cocoa Brown", 1, (D.CM_H, "Silver"), "rack brown, the shafts silver"),
        _p("Bearing-pallet", D.bearing_pallet, "Cocoa Brown", 1, (D.CP_PAL, "Silver"), "pallet brown, the parts silver")],
       "36.99", "HO Scale Diesel Engine Crankshafts and Camshafts | Locomotive Shop Flatcar Load | Printed | 1:87",
       ["crankshaft", "camshafts", "diesel engine parts", "locomotive engine", "machine shop", "locomotive parts",
        "engine rebuild", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Diesel Locomotive Crankshafts and Camshafts Machine Shop Flatcar Load",
            car="a 50 ft flatcar", era="Diesel (1950s-present)", colors="Silver, Brown", ship=5.5, pack=1.25),
       base_note="Everything prints flat on its timber.",
       assembly=["Glue the two crankshafts side by side at one end of the car, turned end for end.",
                 "The camshaft rack goes in the middle and the bearing pallet at the other end."]),
    _L("radcores", "Radiator and Cooling Fan Load", 1,
       "New cooling gear for a pair of big diesels on a 40 ft flatcar. Ten radiator cores stand in two black steel racks, "
       "five to a rack, every one finned on both faces between its side bars, with bolted header tanks and pipe flanges. "
       "Between the racks are three 48 in cooling fans on plank skids: bolted base flanges, eight pitched blades round the "
       "motor, and the guard over them with its sixteen spokes and six rings, open so the blades show." + _NOTE,
       [_p("Radiator-rack", D.radiator_rack, "Black", 2, (D.RD_H, "Copper Brown Metallic"), "rack black, the cores copper"),
        _p("Cooling-fan", D.cooling_fan, "Cocoa Brown", 3, (D.FN_H, "Gray"), "skid brown, the fan gray")],
       "36.99", "HO Scale Locomotive Radiators and Cooling Fans | Diesel Shop Flatcar Load | Printed | 1:87",
       ["radiator cores", "cooling fans", "diesel locomotive", "diesel shop", "locomotive parts", "radiator load",
        "railroad shop", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Diesel Locomotive Radiators and Cooling Fans Shop Flatcar Load 1:87",
            car="a 40 ft flatcar", era="Diesel (1950s-present)", colors="Copper, Black, Gray, Brown", ship=6.0, pack=1.50),
       base_note="The racks and the fans print upright on their bases.",
       assembly=["Glue a radiator rack at each end of the car and the three fans in a row between them."]),
    _L("compressors", "Locomotive Air Compressor Load", 1,
       "Four motor-driven locomotive air compressors on their steel skids on a 40 ft flatcar. Each one has two finned "
       "low-pressure cylinders leaning out either side of the upright high-pressure one, bolted heads with their valve "
       "caps, the crankcase with its covers, gauge and oil filler, the intercooler across the front with its fan, guard "
       "and header, the air pipes and safety valve, the slotted coupling guard, and the ribbed electric motor. Each "
       "prints in one piece, the colour changing at the top of the skid." + _NOTE,
       [_p("Compressor", D.air_compressor, "Black", 4, (D.AC_H, "Marine Blue"), "skid black, the machine blue")],
       "36.99", "HO Scale Locomotive Air Compressors 4 pc on Skids | Railroad Shop Flatcar Load | Printed | 1:87",
       ["air compressor", "compressor skids", "locomotive parts", "diesel shop", "railroad shop", "industrial load",
        "machinery load", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Locomotive Air Compressors 4 pc on Skids Railroad Shop Flatcar Load",
            car="a 40 ft flatcar", era="Diesel (1950s-present)", colors="Blue, Black", ship=5.5, pack=1.25),
       base_note="Each compressor prints upright on its skid.",
       assembly=["Glue the four compressors in a row down the car, evenly spaced."]),
    _L("v12", "V12 Locomotive Engine Load", 1,
       "A twelve-cylinder four-stroke locomotive engine on its shipping skid, with a full set of exchange cylinders, on a "
       "40 ft flatcar. The engine is one piece: twelve separate cylinder units standing out of the crankcase in a 45 degree "
       "V, each with its head, rocker cover, fuel pump and line; the exhaust manifold down the V with an elbow from every "
       "head and bellows joints between them; water headers; twelve crankcase doors, every other one with its relief "
       "valve; the free end with its pumps, oil filters and aftercooler; and the turbocharger over the flywheel housing. "
       "Two pallets carry the twelve spare cylinder units." + _NOTE,
       [_p("Engine", D.v12_engine, "Black", 1, (D.VE_H, "Mistletoe Green"), "skid black, the engine green; the turbocharger is part of it"),
        _p("Cylinder-pallet", D.jug_pallet, "Cocoa Brown", 2, (D.JG_PAL, "Mistletoe Green"), "pallet brown, the cylinders green")],
       "44.99", "HO Scale V12 Diesel Locomotive Engine on Skid with Spare Cylinders | Flatcar Load | Printed | 1:87",
       ["locomotive engine", "v12 engine", "diesel engine", "prime mover", "diesel shop", "engine load", "locomotive parts",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale V12 Diesel Locomotive Engine on Skid w/ Spare Cylinders Flatcar Load",
            car="a 40 ft flatcar", era="Diesel (1950s-present)", colors="Green, Black, Brown", ship=6.0, pack=1.50),
       base_note="The engine prints upright on its skid, the pallets flat.",
       assembly=["Glue the engine in the middle of the car and a cylinder pallet at each end."]),
    _L("appliances", "Steam Locomotive Appliance Load", 1,
       "Everything that hung on the outside of a steam locomotive, back from the shop on a 40 ft flatcar: eight "
       "cross-compound air pumps on two pallets, finned below and lagged above; a closed feedwater heater on its timber "
       "bed; a pallet of brass with two bells in their yokes, three whistles, four safety valves, six steam gauges and four "
       "globe valves; and a pallet of three headlights with their dished reflectors, three turbo-generators and three "
       "mechanical lubricators." + _NOTE,
       [_p("Air-pumps", C.pump_pallet, "Cocoa Brown", 2, (C.AP_H, "Titan Gray"), "pallet brown, four pumps gray"),
        _p("Feedwater-heater", C.feedwater_heater, "Cocoa Brown", 1, (C.AP_H, "Black"), "bed brown, the heater black"),
        _p("Brass-pallet", C.brass_pallet, "Cocoa Brown", 1, (C.AP_H, "Gold"), "pallet brown, the brass gold"),
        _p("Headlight-pallet", C.light_pallet, "Cocoa Brown", 1, (C.AP_H, "Silver"), "pallet brown, the parts silver")],
       "39.99", "HO Scale Steam Locomotive Bells Headlights Air Pumps and Whistles | Back Shop Flatcar Load | 1:87",
       ["steam locomotive", "locomotive bell", "steam whistle", "headlight", "air pump", "back shop", "steam era",
        "locomotive parts", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Steam Locomotive Bells Headlights Air Pumps Whistles Flatcar Load",
            car="a 40 ft flatcar, or a back shop scene", era="Steam (1900s-1950s)", colors="Brass, Black, Gray, Silver, Brown", ship=5.5, pack=1.25),
       base_note="Every pallet prints flat with its parts standing on it.",
       assembly=["Glue an air pump pallet at each end of the car.",
                 "The heater goes in the middle, with the brass pallet on one side of it and the headlight pallet on the other."]),
    _L("sixwheel", "Six-Wheel Passenger Truck Load", 1,
       "Two heavyweight passenger car trucks out of the car shop, blocked up on a 40 ft flatcar. Each six-wheel truck has "
       "cast side frames with their pedestals, drop equalizers with four coil springs a side, six journal boxes with "
       "hinged lids, three 36 in wheelsets with clasp brakes, the transoms on their elliptic springs, the centre bridge "
       "with its centre plate, pin and side bearings, and the end pieces with the brake cylinders. Each prints in one "
       "piece, the colour changing at the top of the blocking." + _NOTE,
       [_p("Truck", C.passenger_truck, "Cocoa Brown", 2, (C.PT_H, "Titan Gray"), "blocking brown, the truck gray")],
       "36.99", "HO Scale Heavyweight Six-Wheel Passenger Trucks 2 pc | Car Shop Flatcar Load | Printed | 1:87",
       ["passenger trucks", "six wheel truck", "heavyweight car", "passenger car", "car shop", "steam era", "railroad shop",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Heavyweight Six Wheel Passenger Car Trucks 2 pc Car Shop Flatcar Load",
            car="a 40 ft flatcar", era="Steam / Transition (1910s-1960s)", colors="Gray, Brown", ship=5.5, pack=1.25),
       base_note="Each truck stands on its own blocking and prints upright.",
       assembly=["Glue the trucks along the deck, one towards each end, their blocking square to the car."]),
    _L("couplers", "Coupler and Draft Gear Load", 1,
       "New castings for the car shop on a 40 ft flatcar: thirty knuckle couplers on two pallets, nested head over shank "
       "in three tiers, each with its guard arm, knuckle and pin, key slot and butt; ten coupler yokes with their draft "
       "gears fitted, banded on two pallets; and two corrugated steel totes heaped with spare knuckles." + _NOTE,
       [_p("Coupler-pallet", C.coupler_stack, "Cocoa Brown", 2, (C.CO_H, "Titan Gray"), "pallet brown, fifteen couplers gray"),
        _p("Yoke-pallet", C.yoke_pallet, "Cocoa Brown", 2, (C.CO_H, "Titan Gray"), "pallet brown, five yokes gray"),
        _p("Knuckle-tote", C.knuckle_bin, "Cobalt Blue", 2, (C.CO_BIN, "Titan Gray"), "tote blue, the knuckles gray")],
       "29.99", "HO Scale Freight Car Couplers Yokes and Knuckles | Car Shop Foundry Flatcar Load | Printed | 1:87",
       ["knuckle couplers", "draft gear", "freight car parts", "car shop", "foundry", "steel castings", "railroad shop",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Freight Car Couplers Draft Gear Knuckles Car Shop Flatcar Load 1:87",
            car="a 40 ft flatcar or a gondola", era="Steam to Modern (1920s-present)", colors="Gray, Brown, Blue", ship=5.0, pack=1.25),
       base_note="Every pallet and tote prints flat.",
       assembly=["Glue a coupler pallet at each end of the car, then a yoke pallet inside each, and the two totes in the middle."]),
    _L("airbrake", "Air Brake Equipment Load", 1,
       "Freight car air brake gear on its way to the car shop on a 40 ft flatcar: twelve two-compartment air reservoirs in "
       "two timber beds, twenty-four brake cylinders with their push rods, sixteen control valves with both portions "
       "bolted up, and a pallet of ten air hoses with their coupling heads, eight angle cocks and three slack "
       "adjusters." + _NOTE,
       [_p("Reservoir-bed", C.reservoir_bed, "Cocoa Brown", 2, (C.AB_H, "Black"), "bed brown, six reservoirs black"),
        _p("Brake-cylinder-pallet", C.cylinder_pallet, "Cocoa Brown", 2, (C.AB_H, "Gray"), "pallet brown, twelve cylinders gray"),
        _p("Control-valve-pallet", C.valve_pallet, "Cocoa Brown", 1, (C.AB_H, "Titan Gray"), "pallet brown, sixteen valves dark gray"),
        _p("Hose-pallet", C.hose_pallet, "Cocoa Brown", 1, (C.AB_H, "Black"), "pallet brown, the hoses black")],
       "32.99", "HO Scale Air Brake Equipment | Reservoirs Cylinders Valves Hoses Car Shop Flatcar Load | Printed | 1:87",
       ["air brake parts", "brake cylinders", "air reservoirs", "freight car parts", "car shop", "railroad shop",
        "brake equipment", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Railroad Air Brake Equipment Reservoirs Cylinders Valves Flatcar Load",
            car="a 40 ft flatcar", era="Steam to Modern (1930s-present)", colors="Black, Gray, Brown", ship=5.5, pack=1.25),
       base_note="Every pallet prints flat with its parts on it.",
       assembly=["Glue a reservoir bed at each end of the car, a brake cylinder pallet inside each, and the hoses and valves "
                 "in the middle."]),
])
