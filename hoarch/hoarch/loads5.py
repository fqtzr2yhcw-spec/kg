"""Pack entries for the railroad shop flatcar loads (geometry in hoarch.flatloads5), made for the 0.2 mm
nozzle (LOADS_RAILSHOP.md). Same schema as hoarch.loads2; hoarch.packs merges them in. Generic hardware
only: no railroad, builder or maker names or marks."""
from . import flatloads5 as G
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene=G.SCENES[key], **k)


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
])
