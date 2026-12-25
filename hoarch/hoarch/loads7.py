"""Pack entries for the trades flatcar loads: brewery and distillery, Main Street, mining (geometry in
hoarch.flatloads7, 7b, 7c and 7d), made for the 0.2 mm nozzle (LOADS_TRADES.md). Same schema as hoarch.loads2;
hoarch.packs merges them in. Generic hardware only: no maker's, brand, bank's or paper's names or marks."""
from . import flatloads7 as G
from . import flatloads7b as B
from . import flatloads7c as T
from . import flatloads7d as D
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**G.SCENES, **B.SCENES, **T.SCENES, **D.SCENES}[key], **k)


_NOTE = " Made for the 0.2 mm nozzle. Generic hardware: no maker's marks."
_CROSS = {"reduce_crossing_wall": "1"}
_WOOD = "Cocoa Brown"
_CU = "Copper Brown Metallic"

PACKS7 = dict([
    _L("stills", "Copper Pot Still Load", 1,
       "A distillery's copper on a 40 ft flatcar, or ready to stand in a still house. Two pot stills on their skids: the "
       "big onion-shouldered wash still with a boil ball in its neck, and the lantern-shaped spirit still, each with its "
       "riveted seams, bolted belt, manways, sight glasses, swan neck, pipes and valves. A pallet carries the copper worm, "
       "ten turns of pipe in its straps, two standing condensers and the two lyne arms; another the still house brass: the "
       "glazed spirit safe with its padlocks, a hand pump, two valves and three lanterns." + _NOTE,
       [_p("Wash-still", G.wash_still, _WOOD, 1, (G.PS_H, _CU), "skid brown, the still copper"),
        _p("Spirit-still", G.spirit_still, _WOOD, 1, (G.PS_H, _CU), "skid brown, the still copper"),
        _p("Condenser-pallet", G.condenser_pallet, _WOOD, 1, (G.PS_H, _CU), "pallet brown, the worm and condensers copper"),
        _p("Spirit-safe-pallet", G.spirit_safe_pallet, _WOOD, 1, (G.PS_H, "Gold"), "pallet brown, the brass gold")],
       "44.99", "HO Scale Copper Pot Stills Distillery Load | Whiskey Still House Detail or Flatcar Load | Printed in Copper | 1:87",
       ["copper still", "pot still", "distillery", "whiskey distillery", "still house", "brewery scene", "copper worm",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Copper Pot Stills Worm Condensers Distillery Whiskey Flatcar Load 1:87",
            car="a 40 ft flatcar, or a distillery scene", era="Any (steam to modern)", colors="Copper, Gold, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints upright on its skid or pallet.",
       assembly=["Glue the two stills at one end of the car, then the condenser pallet and the brass; or set them out in a still house."]),
    _L("brewhouse", "Brewhouse Kettle Load", 1,
       "A brewery's brewhouse on a 40 ft flatcar. The great copper brew kettle on its skid, with its lagged and hooped "
       "body, riveted dome, two hatches, vapour stack and ladder; the open-topped mash tun in bolted cast iron panels, its "
       "rakes and slotted false bottom showing inside under the bridge with its bevel gear and line shaft; a pallet of "
       "small copper with the lauter grant and its six taps, the hop back and the wort pump; and a pallet of malt sacks "
       "stacked five high." + _NOTE,
       [_p("Brew-kettle", B.brew_kettle, _WOOD, 1, (B.BH_H, _CU), "skid brown, the kettle copper"),
        _p("Mash-tun", B.mash_tun, _WOOD, 1, (B.BH_H, "Mistletoe Green"), "skid brown, the tun green"),
        _p("Grant-pallet", B.grant_pallet, _WOOD, 1, (B.BH_H, _CU), "pallet brown, the grant and hop back copper"),
        _p("Malt-pallet", B.malt_pallet, _WOOD, 1, (1.6, "Desert Tan"), "pallet brown, the sacks tan")],
       "44.99", "HO Scale Copper Brew Kettle and Mash Tun Brewhouse Load | Brewery Interior or Flatcar Load | 1:87",
       ["brew kettle", "brewery model", "brewhouse", "mash tun", "copper kettle", "brewery interior", "beer brewing",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Copper Brew Kettle Mash Tun Brewery Brewhouse Flatcar Load 1:87 Detail",
            car="a 40 ft flatcar, or a brewery scene", era="Any (steam to modern)", colors="Copper, Green, Tan, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints upright on its skid or pallet.",
       assembly=["Glue the kettle and the mash tun at one end of the car, then the grant and the malt pallets."]),
    _L("columnstill", "Column Still Load", 1,
       "A copper column still broken down for the trip on a 40 ft flatcar: four column sections standing on one skid, "
       "sixteen trays with bolted sight glasses all the way up, the top one domed; the doubler with its onion helmet, "
       "lagged jacket and agitator; a pallet with two steel spirit tanks, the transfer pump and the control panel; and two "
       "pallets of new oak barrels, four on each." + _NOTE,
       [_p("Column-sections", B.column_sections, _WOOD, 1, (B.CS_H, _CU), "skid brown, the column copper"),
        _p("Doubler", B.doubler, _WOOD, 1, (B.CS_H, _CU), "skid brown, the doubler copper"),
        _p("Spirit-tanks", B.spirit_tanks, _WOOD, 1, (B.CS_H, "Silver"), "pallet brown, the tanks silver"),
        _p("Barrel-pallet", B.barrel_pallet, _WOOD, 2, (1.6, "Caramel"), "pallet brown, four barrels oak")],
       "44.99", "HO Scale Copper Column Still with Oak Barrels Distillery Load | Bourbon Still House or Flatcar Load | 1:87",
       ["column still", "distillery", "bourbon distillery", "copper still", "oak barrels", "whiskey barrels", "still house",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Copper Column Still Oak Barrels Tanks Distillery Flatcar Load 1:87",
            car="a 40 ft flatcar, or a distillery scene", era="Transition / Modern (1940s-present)", colors="Copper, Silver, Oak, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints upright on its skid or pallet.",
       assembly=["Glue the column skid and the doubler at one end of the car, then the tanks and the two barrel pallets."]),
    _L("bottling", "Bottling Line Load", 1,
       "A bottling hall on a 50 ft flatcar. The bottle washer with its round chain housings, inspection doors and rows of "
       "bottles going in; the rotary filler with twenty-eight bottles under their valves and more on the conveyor in "
       "front; the crowner under its hopper of crown corks with the labeller beside it; and two pallets of wooden cases, "
       "the green necks of 144 bottles showing in the top tier of each." + _NOTE,
       [_p("Bottle-washer", B.bottle_soaker, _WOOD, 1, (B.BL_H, "Light Gray"), "skid brown, the washer light gray"),
        _p("Rotary-filler", B.rotary_filler, _WOOD, 1, (B.BL_H, "Silver"), "skid brown, the filler silver"),
        _p("Crowner-and-labeller", B.crowner_pallet, _WOOD, 1, (B.BL_H, "Green"), "skid brown, the machines green"),
        _p("Bottle-cases", B.bottle_cases, "Caramel", 2, (13.6, "Green"), "pallet and cases wood, the bottles green")],
       "44.99", "HO Scale Bottling Line Rotary Filler Crowner Bottle Washer Cases | Brewery or Soda Bottling Plant Load | 1:87",
       ["bottling plant", "bottling line", "brewery model", "soda bottling", "bottle filler", "beer bottles", "factory interior",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Bottling Line Filler Washer Bottle Cases Brewery Soda Plant Load 1:87",
            car="a 50 ft flatcar, or a bottling plant interior", era="Transition / Modern (1930s-present)", colors="Gray, Silver, Green, Wood", ship=6.5, pack=1.75),
       process=_CROSS,
       base_note="Everything prints upright on its skid or pallet.",
       assembly=["Glue the washer at one end of the car, then the filler, the crowner and labeller, and the two pallets of cases."]),
    _L("vault", "Bank Vault Load", 1,
       "A bank's vault on a 40 ft flatcar. Two round vault doors lean on a timber A-frame: one shows its bolt work, with "
       "twenty-four bolts, carrier bars, drive ring and three time locks in brass; the other its street side, with the "
       "pressure wheel, two combination dials and the crane hinge. With them go the vault's round doorway lying on its crib, "
       "two banks of safe deposit boxes with their rows of little doors, and three iron safes, one of them round." + _NOTE,
       [_p("Vault-door-inside", G.vault_door_inside, "Silver", 1, (G.VD_Z, "Gold"), "steel silver, the bolt work brass"),
        _p("Vault-door-outside", G.vault_door_outside, "Silver", 1, (G.VD_Z, "Gold"), "steel silver, the wheel and dials brass"),
        _p("Door-rack", G.vault_rack, _WOOD, 1, None, "the timber A-frame"),
        _p("Vault-doorway", G.vault_frame, _WOOD, 1, (G.VB_H, "Silver"), "crib brown, the doorway steel"),
        _p("Deposit-box-pallet", G.deposit_pallet, _WOOD, 1, (G.VB_H, "Gold"), "pallet brown, the boxes brass"),
        _p("Safe-pallet", G.safe_pallet, _WOOD, 1, (G.VB_H, "Titan Gray"), "pallet brown, the safes gray")],
       "44.99", "HO Scale Bank Vault Doors Safes and Deposit Boxes | Bank Interior or Flatcar Load | Printed in Color | 1:87",
       ["bank vault", "vault door", "bank interior", "safe deposit box", "antique safe", "main street", "town scene",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Bank Vault Doors Safes Deposit Boxes Town Bank Interior Flatcar Load",
            car="a 40 ft flatcar, or a bank interior", era="Any (1900s-present)", colors="Silver, Gold, Gray, Brown", ship=6.0, pack=1.50),
       base_note="The doors print flat on their backs, the rest upright or flat on their pallets.",
       assembly=["Glue each vault door by its flat back onto its side of the A-frame, its rim down between the two chocks; the two sides are alike.",
                 "Glue the loaded frame at one end of the car, then the doorway, the deposit boxes and the safes."]),
    _L("bells", "Church Bell and Tower Clock Load", 1,
       "A church tower's bells and clock on a 50 ft flatcar. The tenor bell, nearly six feet across the mouth, stands on its own "
       "skid with its canons, mouldings and a frieze of arches; four smaller bells of the peal stand on another. A skid of "
       "ironwork carries the rope wheel, the A stands, the yoke and the clapper. The tower clock movement stands on its iron "
       "bed with its trains of gears, rope drums, fly and pendulum, and four black and white dials with roman numerals ride "
       "in a timber rack, two on each side." + _NOTE,
       [_p("Tenor-bell", T.tenor_bell, _WOOD, 1, (T.CB_H, "Bronze"), "skid brown, the bell bronze"),
        _p("Peal-pallet", T.peal_pallet, _WOOD, 1, (T.CB_H, "Bronze"), "skid brown, four bells bronze"),
        _p("Bell-ironwork", T.bell_iron, _WOOD, 1, (T.CB_H, "Black"), "skid brown, the wheel and stands black"),
        _p("Clock-movement", T.clock_movement, _WOOD, 1, (T.CB_H, "Mistletoe Green"), "skid brown, the movement green"),
        _p("Clock-dial", T.clock_dial, "White", 4, (T.CD_Z, "Black"), "face white, the numerals and hands black"),
        _p("Dial-rack", T.dial_rack, _WOOD, 1, None, "the timber rack")],
       "44.99", "HO Scale Church Bells and Tower Clock with Dials | Church Steeple Clock Tower Flatcar Load | Printed | 1:87",
       ["church bell", "tower clock", "clock tower", "bronze bells", "church steeple", "clock face", "main street",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Church Bells Tower Clock Movement and Dials Flatcar Load 1:87 Printed",
            car="a 50 ft flatcar", era="Any (1880s-present)", colors="Bronze, Black, White, Green, Brown", ship=6.5, pack=1.75),
       base_note="The dials print flat on their backs, everything else standing on its skid.",
       assembly=["Glue each dial by its flat back onto its place on the rack, its rim down on the ledge behind the lip, twelve o'clock up: two on each side.",
                 "Glue the tenor bell at one end of the car, then the four bells, the ironwork, the clock movement and the rack of dials."]),
    _L("press", "Newspaper Press Load", 1,
       "A newspaper's pressroom on a 50 ft flatcar. A web press unit with its two towers of cylinders between their side "
       "frames, the gears and bearings outside, ink rollers and fountains on top, a roll of newsprint in its stand at one "
       "end and the folder with papers coming off at the other, galleries and steps along both sides; two line-casting "
       "typesetting machines with their keyboards, slanting magazines, cams and stools; and four rolls of newsprint in their "
       "wrappers." + _NOTE,
       [_p("Press-unit", T.press_unit, _WOOD, 1, (T.NP_H, "Marine Blue"), "skid brown, the press blue"),
        _p("Typesetting-machine", T.typecaster, _WOOD, 2, (T.NP_H, "Gray"), "skid brown, the machine gray"),
        _p("Newsprint-pallet", T.newsprint_pallet, _WOOD, 1, (T.NP_H, "White"), "pallet brown, the rolls white")],
       "39.99", "HO Scale Newspaper Printing Press and Typesetting Machines | Print Shop Interior or Flatcar Load | 1:87",
       ["printing press", "newspaper press", "print shop", "typesetting machine", "newspaper office", "main street", "factory interior",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Newspaper Printing Press Typesetting Machines Print Shop Flatcar Load",
            car="a 50 ft flatcar, or a print shop interior", era="Transition (1920s-1970s)", colors="Blue, Gray, White, Brown", ship=6.5, pack=1.75),
       base_note="Everything prints upright on its skid or pallet.",
       assembly=["Glue the press at one end of the car, then the two typesetting machines and the newsprint."]),
    _L("organ", "Theater Pipe Organ Load", 1,
       "A movie palace's pipe organ on a 50 ft flatcar. The horseshoe console on its skid, with three manuals of keys, the "
       "curved rows of stop tabs, the pedalboard and bench; two chamber chests, each with two ranks of metal pipes falling "
       "from the longest to the shortest and a rank of flared reeds in front; six big wooden bass pipes bundled on a skid; "
       "and a pallet with the bass drum, snare, cymbal, xylophone, tubular chimes and the blower." + _NOTE,
       [_p("Organ-console", T.organ_console, _WOOD, 1, (T.PO_H, "Dark Red"), "skid brown, the console red"),
        _p("Pipe-chest", T.pipe_chest, _WOOD, 2, (T.PO_H, "Silver"), "skid brown, the chest and pipes silver"),
        _p("Wood-pipes", T.wood_pipes, _WOOD, 1, (T.PO_H, "Caramel"), "skid brown, the pipes wood"),
        _p("Trap-pallet", T.trap_pallet, _WOOD, 1, (T.PO_H, "Gold"), "pallet brown, the drums and chimes gold")],
       "44.99", "HO Scale Theater Pipe Organ with Horseshoe Console | Movie Palace or Church Flatcar Load | Printed | 1:87",
       ["pipe organ", "theater organ", "organ pipes", "movie palace", "church organ", "theater model", "main street",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Theater Pipe Organ Console Pipes Drums Movie Palace Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Any (1910s-present)", colors="Red, Silver, Gold, Wood, Brown", ship=6.5, pack=1.75),
       process=_CROSS,
       base_note="Everything prints upright on its skid; the pipes stand as they do in the organ.",
       assembly=["Glue the console at one end of the car, then the two pipe chests, their reeds facing opposite sides of the car, the wood pipes and the drums."]),
    _L("minehoist", "Steam Mine Hoist Load", 1,
       "A mine's hoisting plant on a 40 ft flatcar. The first-motion steam hoist on its skid: two engines with lagged "
       "cylinders, steam chests, crossheads and connecting rods either side of the big rope drum, a band brake on each "
       "flange, and the engineer's platform between them with its levers, throttle and two depth dials. With it go two spoked "
       "headframe sheaves on their cribs and a pallet with a two-deck mine cage, two iron ore buckets, one full, and a coil "
       "of hoisting rope." + _NOTE,
       [_p("Mine-hoist", G.mine_hoist, _WOOD, 1, (G.MH_H, "Maroon Red"), "skid brown, the hoist maroon"),
        _p("Sheave", G.sheave_crib, _WOOD, 2, (G.MH_H, "Titan Gray"), "crib brown, the sheave gray"),
        _p("Cage-pallet", G.cage_pallet, _WOOD, 1, (G.MH_H, "Titan Gray"), "pallet brown, the cage and buckets gray")],
       "39.99", "HO Scale Steam Mine Hoist with Headframe Sheaves and Cage | Hoist House or Mining Flatcar Load | 1:87",
       ["mine hoist", "mining model", "hoist house", "headframe", "gold mine", "coal mine", "steam engine",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Steam Mine Hoist Sheaves Cage Ore Buckets Mining Flatcar Load 1:87",
            car="a 40 ft flatcar, or a hoist house", era="Steam / Transition (1880s-1960s)", colors="Maroon, Gray, Brown", ship=6.0, pack=1.50),
       process=_CROSS,
       base_note="Everything prints upright or flat on its skid.",
       assembly=["Glue the hoist at one end of the car, then the two sheaves and the cage pallet."]),
    _L("stampmill", "Stamp Mill Load", 1,
       "A gold mill on a 40 ft flatcar. Two five-stamp batteries, each a heavy timber frame with its planked back, knee "
       "braces and bolts, and in it the ironwork: the mortar box with its screen, five stamps in their guides with their "
       "tappets at different heights, and the cam shaft with five double cams. With them go two wooden bull wheels built up "
       "in segments and a pallet of the mill's iron: the ore feeder and hopper, new shoes and dies, spare cams and a crate of "
       "tappets." + _NOTE,
       [_p("Battery-frame", D.battery_frame, "Caramel", 2, None, "the timber frame"),
        _p("Battery-ironwork", D.battery_iron, "Titan Gray", 2, None, "the stamps, mortar box and cams"),
        _p("Bull-wheel", D.bull_wheel, _WOOD, 2, (D.SM_H, "Caramel"), "crib brown, the wheel wood"),
        _p("Mill-iron-pallet", D.stamp_spares, _WOOD, 1, (D.SM_H, "Titan Gray"), "pallet brown, the iron gray")],
       "39.99", "HO Scale Gold Mine Stamp Mill Batteries with Bull Wheels | Western Mining Scene or Flatcar Load | 1:87",
       ["stamp mill", "gold mine", "mining model", "gold rush", "western mining", "narrow gauge", "ore mill",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Gold Mine Stamp Mill 2 Batteries Bull Wheels Mining Flatcar Load 1:87",
            car="a 40 ft flatcar, or a stamp mill", era="Steam / Transition (1870s-1950s)", colors="Wood, Gray, Brown", ship=6.0, pack=1.50),
       base_note="The timber frames print standing, the ironwork flat on its back.",
       assembly=["Glue each set of ironwork by its flat back into the timber frame: stand it on the sill between the two posts and push it back against the planks.",
                 "Glue the two batteries at one end of the car, then the bull wheels and the pallet of iron."]),
    _L("ballmill", "Ball Mill Load", 1,
       "An ore mill's grinding section on a 50 ft flatcar. The ball mill on its skid, with its flanged shell and lines of "
       "liner bolts, coned heads, ring gear, trunnion bearings, scoop feeder and trommel screen; its drive on another skid, "
       "with the big ribbed motor, coupling and pinion between two bearings; and a pallet with two stacks of shell liners "
       "and three open drums of grinding balls." + _NOTE,
       [_p("Ball-mill", D.ball_mill, _WOOD, 1, (D.BM_H, "Cobalt Blue"), "skid brown, the mill blue"),
        _p("Mill-drive", D.mill_drive, _WOOD, 1, (D.BM_H, "Cobalt Blue"), "skid brown, the motor and pinion blue"),
        _p("Liner-pallet", D.liner_pallet, _WOOD, 1, (D.BM_H, "Titan Gray"), "pallet brown, the liners and balls gray")],
       "39.99", "HO Scale Ball Mill with Motor Drive and Liners | Mining Ore Mill Flatcar Load | Printed in Color | 1:87",
       ["ball mill", "mining model", "ore mill", "mine equipment", "cement plant", "heavy machinery", "copper mine",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Ball Mill Motor Drive Liners Grinding Balls Mining Ore Flatcar Load",
            car="a 50 ft flatcar", era="Transition / Modern (1930s-present)", colors="Blue, Gray, Brown", ship=6.5, pack=1.75),
       base_note="Everything prints upright on its skid.",
       assembly=["Glue the mill at one end of the car, then its drive and the pallet of liners."]),
    _L("conecrusher", "Cone Crusher and Flotation Load", 1,
       "A concentrator's machinery on a 50 ft flatcar. A cone crusher with its ribbed frame, sixteen release springs, "
       "adjusting ring, feed hopper and grooved sheave; a bank of four flotation cells with froth standing in every one, "
       "their motors and belt guards on the beam above and the launder along the front; and a shaking table with its tapered "
       "riffles, wash water box and head motion." + _NOTE,
       [_p("Cone-crusher", D.cone_crusher, _WOOD, 1, (D.CC_H, "Sunflower Yellow"), "skid brown, the crusher yellow"),
        _p("Flotation-cells", D.flotation_bank, _WOOD, 1, (D.CC_H, "Mistletoe Green"), "skid brown, the cells green"),
        _p("Shaking-table", D.shaking_table, _WOOD, 1, (D.CC_H, "Dark Red"), "skid brown, the table red")],
       "39.99", "HO Scale Cone Crusher Flotation Cells and Shaking Table | Mining Concentrator Flatcar Load | 1:87",
       ["cone crusher", "flotation cells", "mining model", "ore mill", "mine equipment", "rock crusher", "heavy machinery",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Cone Crusher Flotation Cells Shaking Table Mining Ore Mill Flatcar Load",
            car="a 50 ft flatcar", era="Transition / Modern (1930s-present)", colors="Yellow, Green, Red, Brown", ship=6.5, pack=1.75),
       process=_CROSS,
       base_note="Everything prints upright on its skid.",
       assembly=["Glue the crusher at one end of the car, then the flotation cells and the shaking table."]),
])
