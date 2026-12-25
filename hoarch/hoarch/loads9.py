"""Pack entries for the attractions flatcar loads: museum, holiday, resort and zoo, lineside (geometry in hoarch.flatloads9
and 9b to 9g), made for the 0.2 mm nozzle (LOADS_ATTRACTIONS.md). Same schema as hoarch.loads2; hoarch.packs merges them in.
Original designs and generic hardware only: no museum's, maker's, show's or resort's names or marks."""
from . import flatloads9 as T
from . import flatloads9b as N
from . import flatloads9c as K
from . import flatloads9d as D
from . import flatloads9e as E
from . import flatloads9f as W
from . import flatloads9g as R
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**T.SCENES, **N.SCENES, **K.SCENES, **D.SCENES, **E.SCENES, **W.SCENES, **R.SCENES}[key], **k)


_NOTE = " Made for the 0.2 mm nozzle."
_WOOD = "Cocoa Brown"
_FOOT = ". It stands on a paper-thin foot that is part of the piece: snap or trim it off along the scored line"

PACKS9 = dict([
    _L("museum", "T. Rex Skeleton Load", 1,
       "A Tyrannosaurus rex on its way to the natural history museum, taken apart for shipping on a 50 ft flatcar. The "
       "skull rides on its own padded skid, jaws shut on two rows of teeth, with the openings before the eye, for the eye "
       "and behind it right through the bone. Next to it the backbone, ribs and hips stand on their mounting frame, every "
       "vertebra with its spine and every rib separate. Both hind legs lie strapped to a stencilled skid, down to the claws, and "
       "the last one carries the tail and neck bones, the little two-fingered arms, the wishbone and a plaster field jacket still "
       "to be opened." + _NOTE,
       [_p("Skull", T.rex_skull, _WOOD, 1, (T.MU_Z, "Desert Tan"), "skid brown, the skull tan"),
        _p("Ribs-and-hips", T.rex_body, _WOOD, 1, (T.MU_Z, "Desert Tan"), "skid brown, the bones tan"),
        _p("Hind-legs", T.rex_legs, _WOOD, 1, (T.LG_Z, "Desert Tan"), "skid brown, the bones tan"),
        _p("Tail-neck-and-arms", T.rex_tail, _WOOD, 1, (T.LG_Z, "Desert Tan"), "skid brown, the bones tan")],
       "44.99", "HO Scale T. Rex Dinosaur Skeleton Load | Museum Fossil Flatcar Load with Skull, Ribs, Legs and Tail | 1:87",
       ["t rex skeleton", "dinosaur skeleton", "dinosaur fossil", "museum model", "natural history", "tyrannosaurus rex",
        "dinosaur gift", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale T Rex Dinosaur Skeleton Skull Ribs Museum Fossil Flatcar Load 1:87",
            car="a 50 ft flatcar, or a museum or dig scene", era="Any (steam to modern)", colors="Desert Tan, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 17, 60, 0.66, [0, 0, 0]], rear=[156, 20, 60, 0.7, [0, 0, 0]], close=[-18, 14, 60, 0.33, [58, 0, 5]]),
       base_note="Everything prints upright or flat on its skid.",
       assembly=["Glue the skids down in order: the legs, the tail, the ribs with their front end forward, then the skull, so the animal lies "
                 "nose to tail along the car."]),
    _L("christmas", "Giant Nutcrackers and Christmas Load", 1,
       "The town square's Christmas decorations on a 40 ft flatcar. Two nutcrackers 14 ft tall to the tops of their hats "
       "stand at the ends: a soldier in a red braided coat and black shako with his sabre, and a "
       "king in green with a gold crown and sceptre, both with the big jaw and two rows of teeth, curled hair and beard. "
       "Between them are a scrolled red sleigh on gold runners with a sack of toys, presents and candy canes; two blue "
       "glass ornaments 6 ft high, one banded with snowflakes; and an easel with the tree's gold star on one side and a "
       "bowed evergreen wreath on the other." + _NOTE + " An original design.",
       [_p("Soldier-body", N.soldier_body, "Black", 1, (N.NC_Z, "Red"), "boots black, the coat red"),
        dict(_p("Soldier-head", N.soldier_head_print, "Ivory White", 1, (N.NC_HAT, "Black"), "face ivory, the shako black" + _FOOT), foot=True, trimmed=[9.6, 10.4, 23.4]),
        _p("King-body", N.king_body, "Black", 1, (N.NC_Z, "Green"), "boots black, the coat green"),
        dict(_p("King-head", N.king_head_print, "Ivory White", 1, (N.NC_HAT, "Gold"), "face ivory, the crown gold" + _FOOT), foot=True, trimmed=[10.8, 10.2, 22.3]),
        _p("Sleigh", N.sleigh, "Gold", 1, (N.SL_Z, "Red"), "runners gold, the sleigh red"),
        _p("Ornament-pair", N.ornaments, _WOOD, 1, (N.OR_Z, "Cobalt Blue"), "skid brown, the ornaments blue"),
        _p("Easel", N.easel, _WOOD, 1, None, "brown"),
        _p("Tree-star", N.tree_star, "Gold", 1, None, "gold"),
        _p("Wreath", N.wreath, "Green", 1, (N.WR_Z, "Red"), "the wreath green, its bow and berries red")],
       "44.99", "HO Scale Christmas Train Load | Giant Nutcrackers, Sleigh, Ornaments, Star and Wreath | Holiday Flatcar Load | 1:87",
       ["christmas train", "nutcracker", "christmas flatcar", "holiday train", "santa sleigh", "christmas village",
        "train under tree", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Christmas Train Load Giant Nutcrackers Sleigh Ornaments Flatcar 1:87",
            car="a 40 ft flatcar, or a Christmas village square", era="Any (steam to modern)", colors="Red, Green, Gold, Ivory, Black, Blue, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 14, 60, 0.72, [0, 0, 0]], rear=[158, 16, 60, 0.74, [0, 0, 0]], close=[-10, 9, 60, 0.38, [-50, 0, 9]]),
       base_note="The star and the wreath print flat on their backs; everything else prints upright.",
       assembly=["Snap the paper-thin foot off each head along its scored line, then glue the head on the peg at its body's collar, looking the same way as the boots.",
                 "Glue the star to one face of the easel and the wreath to the other, each standing on the ledge.",
                 "Glue the nutcrackers at the two ends of the car, facing the side, with the sleigh, the ornaments and the easel between them."]),
    _L("skilift", "Ski Lift and Gondola Load", 1,
       "A mountain resort's new lift on a 50 ft flatcar. Two gondola cabins, a red number 7 and a blue number 12, stand in "
       "one skid with their sliding doors, ski racks, black tinted windows and rope grips on top. The big yellow bullwheel, "
       "10 ft 4 in across with I-beam spokes and a grooved rim, stands on edge in a timber cradle. Then come four padded quad "
       "chairs, back to back with their hanger frames and number boards, and two sheave trains for the tower heads, four "
       "grooved wheels in each." + _NOTE + " Generic hardware: no maker's marks.",
       [_p("Cabin-skid", K.cabin_skid, _WOOD, 1, None, "brown"),
        _p("Cabin-7", K.cabin_a, "Red", 1, (K.CB_Z, "Black"), "the cabin red, its windows black"),
        _p("Cabin-7-roof", K.cabin_roof, "Red", 1, (K.CB_HG, "Black"), "the roof red, the hanger black"),
        _p("Cabin-12", K.cabin_b, "Cobalt Blue", 1, (K.CB_Z, "Black"), "the cabin blue, its windows black"),
        _p("Cabin-12-roof", K.cabin_roof, "Cobalt Blue", 1, (K.CB_HG, "Black"), "the roof blue, the hanger black"),
        _p("Bullwheel", K.bullwheel, "Sunflower Yellow", 1, None, "yellow"),
        _p("Bullwheel-cradle", K.wheel_cradle, _WOOD, 1, None, "brown"),
        _p("Quad-chairs-4", K.chairs, _WOOD, 1, (K.CH_Z, "Marine Blue"), "skid brown, the chairs blue"),
        _p("Sheave-trains-pair", K.sheaves, _WOOD, 1, (K.SV_Z, "Silver"), "skid brown, the sheaves silver")],
       "44.99", "HO Scale Ski Lift Load | Gondola Cabins, Bullwheel and Quad Chairs | Ski Resort Flatcar Load | Printed in Color | 1:87",
       ["ski lift", "ski resort", "gondola cabin", "chairlift", "mountain scene", "ski gift", "winter layout", "flatcar load",
        "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Ski Lift Load Gondola Cabins Chairlift Bullwheel Resort Flatcar 1:87",
            car="a 50 ft flatcar, or a ski resort scene", era="Modern (1980s-present)", colors="Red, Blue, Yellow, Black, Silver, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-26, 16, 60, 0.66, [0, 0, 0]], rear=[154, 18, 60, 0.7, [0, 0, 0]], close=[-26, 15, 60, 0.36, [-45, 0, 6]]),
       base_note="The bullwheel prints flat; everything else prints upright.",
       assembly=["Glue each roof over the two pegs on its cabin, then stand the cabins in the seats of their skid.",
                 "Stand the bullwheel in the slot of its cradle, bolted face out.",
                 "Glue the cabins at one end of the car, then the wheel, the chairs and the sheave trains."]),
    _L("monument", "Town Monument and Fountain Load", 1,
       "New ornaments for the courthouse square on a 40 ft flatcar. The bronze is a rider of the 1880s on a walking horse, hat "
       "lifted, 10 ft tall. He travels beside his granite pedestal, which has three steps, raised panels, laurel wreaths on the ends "
       "and a dedication. Next is a park fountain 8 ft across: a panelled pool with ball-capped piers, a fluted stem ringed by "
       "dolphins, two shell bowls and a pineapple on top. The library's two stone lions lie nose to tail on the last pallet. Set the "
       "bronze on its pedestal and the same pieces make a finished town square." + _NOTE + " An original design.",
       [_p("Statue-skid", D.monument_skid, _WOOD, 1, None, "brown"),
        _p("Pedestal", D.pedestal, "Light Gray", 1, None, "light gray"),
        _p("Bronze-rider", D.horseman, "Bronze", 1, None, "bronze"),
        _p("Fountain-skid", D.basin_skid, _WOOD, 1, None, "brown"),
        _p("Fountain-pool", D.basin, "Light Gray", 1, None, "light gray"),
        dict(_p("Fountain-tiers", D.tiers_print, "Light Gray", 1, None, "light gray" + _FOOT), foot=True, trimmed=[18.3, 18.3, 32.2]),
        _p("Stone-lions", D.lions, _WOOD, 1, (D.LI_Z, "Bone White"), "pallet brown, the lions white")],
       "39.99", "HO Scale Town Monument and Fountain Load | Bronze Horseman Statue, Pedestal, Park Fountain, Stone Lions | 1:87",
       ["horse statue", "bronze statue", "park fountain", "town square", "library lions", "monument model", "city park scene",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Town Monument Statue Park Fountain Stone Lions Flatcar Load 1:87",
            car="a 40 ft flatcar, or a town square or park scene", era="Any (steam to modern)", colors="Bronze, Light Gray, White, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 16, 60, 0.7, [0, 0, 0]], rear=[156, 18, 60, 0.74, [0, 0, 0]], close=[-20, 13, 60, 0.4, [-34, 0, 8]]),
       base_note="Everything prints upright.",
       assembly=["Snap the paper-thin foot off the fountain's tiers along its scored line, then glue their peg into the socket in the pool.",
                 "Glue the pedestal and the bronze into their seats in the long skid, and the pool between the chocks of its own skid.",
                 "For a town scene instead, glue the bronze's plate on top of the pedestal and leave the skids off."]),
    _L("egypt", "Egyptian Gallery Load", 1,
       "An Egyptian gallery on its way to the museum, on a 50 ft flatcar. The sandstone sphinx is 11 ft long, with the king's striped "
       "headcloth, beard and cobra. A gilded mummy case lies face up, with crook and flail, a broad collar and folded wings. Four stone "
       "jars stand in a tray, each lid a different head: a man, an ape, a jackal and a falcon. The red granite obelisk, 16 ft "
       "long, lies on its timber cradle with picture signs down three faces. Last comes the guardian's gilded shrine with the "
       "black jackal on its lid." + _NOTE + " Original designs: the picture signs are made up.",
       [_p("Sphinx", D.sphinx, _WOOD, 1, (D.EG_H, "Desert Tan"), "skid brown, the sphinx tan"),
        _p("Mummy-case", D.mummy_case, _WOOD, 1, (D.EG_H, "Gold"), "pallet brown, the case gold"),
        _p("Jars", D.jars, _WOOD, 1, (D.EG_H, "Bone White"), "tray brown, the jars white"),
        _p("Obelisk", D.obelisk, _WOOD, 1, (D.OB_Z, "Copper Brown Metallic"), "cradle brown, the obelisk copper brown"),
        _p("Jackal-shrine", D.jackal_shrine, "Gold", 1, (D.SH_Z, "Black"), "the shrine gold, the jackal black")],
       "44.99", "HO Scale Egyptian Museum Load | Sphinx, Mummy Case, Obelisk, Jackal Shrine | Flatcar Load Printed in Color | 1:87",
       ["egyptian sphinx", "mummy case", "obelisk model", "egypt gift", "museum model", "ancient egypt", "jackal statue",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Egyptian Museum Load Sphinx Mummy Case Obelisk Shrine Flatcar 1:87",
            car="a 50 ft flatcar, or a museum or dig scene", era="Any (steam to modern)", colors="Tan, Gold, Black, Copper Brown, White, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 16, 60, 0.66, [0, 0, 0]], rear=[156, 20, 60, 0.7, [0, 0, 0]], close=[-20, 17, 60, 0.36, [-50, 0, 6]]),
       base_note="Everything prints upright on its own skid.",
       assembly=["Nothing to put together: glue the five skids to the deck, the mummy case and the jars side by side."]),
    _L("toys", "Toy Workshop Load", 1,
       "The big toy-shop window display on a 50 ft flatcar. A teddy bear sits nearly 9 ft tall with a bow, stitched "
       "seams and a patch. The jester is up out of his box on a spring, bells on his cap. There is a dappled rocking horse 9 ft long, a "
       "pyramid of alphabet blocks, a dollhouse with a porch and shingled mansard in front and six furnished rooms open at the back, and a tin robot 11 ft tall on his drum, with dials on his "
       "chest and the key in his back." + _NOTE + " Original designs: no toy maker's characters.",
       [_p("Teddy-bear", E.teddy, _WOOD, 1, (E.BE_Z, "Caramel"), "pallet brown, the bear caramel"),
        _p("Jack-in-the-box", E.jack_box, "Cobalt Blue", 1, (E.JB_Z, "Red"), "the box blue, the jester red"),
        _p("Rocking-horse", E.rocking_horse, "Red", 1, (E.RH_Z, "Ivory White"), "the rockers red, the horse ivory"),
        _p("Alphabet-blocks", E.blocks, "Sunflower Yellow", 1, (E.AB_Z, "Grass Green"), "the lower blocks yellow, the upper ones green"),
        _p("Dollhouse", E.dollhouse, "Ivory White", 1, (E.DH_Z, "Magenta"), "the walls ivory, the roof magenta"),
        _p("Tin-robot", E.tin_robot, "Turquoise", 1, (E.TR_Z, "Silver"), "the drum and body turquoise, the head silver")],
       "44.99", "HO Scale Toy Workshop Load | Teddy Bear, Jack in the Box, Rocking Horse, Dollhouse, Robot | Christmas Flatcar | 1:87",
       ["christmas train", "toy workshop", "teddy bear", "rocking horse", "jack in the box", "tin robot", "train under tree",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Toy Train Load Teddy Bear Jack in the Box Rocking Horse Robot 1:87",
            car="a 50 ft flatcar, or a Christmas village or toy shop scene", era="Any (steam to modern)",
            colors="Caramel, Red, Blue, Ivory, Yellow, Green, Magenta, Turquoise, Silver, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 13, 60, 0.7, [0, 0, 0]], rear=[156, 16, 60, 0.72, [0, 0, 0]], close=[-14, 10, 60, 0.38, [-44, 0, 9]], rooms=[162, 14, 60, 0.24, [48, 0, 6]]),
       base_note="Everything prints upright in one piece.",
       assembly=["Nothing to put together: glue the six toys to the deck in any order, the bear at one end and the robot at the other."]),
    _L("halloween", "Halloween Load", 1,
       "October's special on a 50 ft flatcar. A grinning pumpkin 8 ft across sits on its vines with a black cat on top. A witch's cauldron "
       "boils over in green, with a ladle and a bony hand coming up out of the brew. The crooked haunted house has boarded windows, a door like a mouth and "
       "patched witch's-hat roofs. An open coffin has its tenant laid out on a tufted cushion and the lid beside him. Last come the cemetery "
       "gates: stone posts with urns and skulls, a wrought-iron arch with webs and a bat, and three old headstones."
       + _NOTE + " An original design.",
       [_p("Jack-o-lantern", E.jack_o_lantern, "Pumpkin Orange", 1, (E.JL_Z, "Black"), "the pumpkin orange, the cat and stem black"),
        _p("Cauldron", E.cauldron, "Black", 1, (E.CB_Z, "Bright Green"), "the cauldron black, the brew green"),
        _p("Haunted-house", E.haunted_house, "Titan Gray", 1, (E.HH_Z, "Purple"), "the walls gray, the roofs purple"),
        _p("Coffin", E.coffin, "Black Walnut", 1, None, "dark brown"),
        _p("Skeleton", E.skeleton, "Purple", 1, (E.SK_Z, "Bone White"), "the cushion purple, the bones white"),
        _p("Cemetery-gateposts", E.grave_gate, "Light Gray", 1, None, "light gray"),
        _p("Iron-gates", E.iron_gate, "Black", 1, None, "black")],
       "44.99", "HO Scale Halloween Train Load | Pumpkin, Witch Cauldron, Haunted House, Coffin, Cemetery Gate | Spooky Flatcar | 1:87",
       ["halloween train", "haunted house", "jack o lantern", "halloween village", "witch cauldron", "skeleton coffin",
        "spooky train", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Halloween Train Load Pumpkin Cauldron Haunted House Coffin Flatcar 1:87",
            car="a 50 ft flatcar, or a Halloween village", era="Any (steam to modern)",
            colors="Orange, Black, Green, Gray, Purple, White, Dark Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 15, 60, 0.7, [0, 0, 0]], rear=[156, 18, 60, 0.72, [0, 0, 0]], close=[-16, 13, 60, 0.38, [-44, 0, 8]]),
       base_note="The skeleton and the iron gates print flat; everything else prints upright.",
       assembly=["Lay the skeleton on his cushion in the open coffin with a little glue under it.",
                 "Stand the iron gates in the slots between the stone posts, bat at the top, with a drop of glue in each slot.",
                 "Glue the pieces to the deck, the pumpkin at one end and the cemetery gates at the other."]),
    _L("zoo", "Zoo Animal Load", 1,
       "The new zoo's animals arriving on a 50 ft flatcar. A giraffe stands with neck and head well clear of a tall slatted crate, 11 ft to "
       "the horns. An elephant fills the next crate, trunk thrown up. A hippo rides in a riveted steel tank "
       "full to the brim with rippled water, mouth open. The polar bear sits up on straw, one paw raised, in a red cage "
       "with a gold-topped roof. The crocodile, 13 ft of plates and scutes, is roped down on boards with its jaws tied." + _NOTE,
       [_p("Giraffe", W.giraffe, "Desert Tan", 1, (W.GI_Z, "Caramel"), "crate tan, the giraffe caramel"),
        _p("Elephant", W.elephant, "Desert Tan", 1, (W.EL_Z, "Gray"), "crate tan, the elephant gray"),
        _p("Hippo-tank", W.hippo_tank, "Marine Blue", 1, (W.HI_Z, "Titan Gray"), "the tank and water blue, the hippo gray"),
        _p("Bear-cage", W.bear_cage, "Red", 1, None, "red"),
        _p("Polar-bear", W.bear, "White", 1, None, "white"),
        _p("Bear-cage-roof", W.cage_roof, "Red", 1, (W.CAGE_Z, "Gold"), "the valance red, the roof gold"),
        _p("Crocodile", W.crocodile, _WOOD, 1, (W.CR_Z, "Green"), "boards brown, the crocodile green")],
       "44.99", "HO Scale Zoo Animal Train Load | Giraffe, Elephant, Hippo, Polar Bear, Crocodile in Crates | Circus Flatcar | 1:87",
       ["zoo train", "circus train", "giraffe car", "elephant model", "polar bear", "crocodile", "animal train", "flatcar load",
        "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Zoo Circus Animal Load Giraffe Elephant Hippo Bear Croc Flatcar 1:87",
            car="a 50 ft flatcar, or a zoo or circus scene", era="Any (steam to modern)",
            colors="Tan, Caramel, Gray, Blue, Red, Gold, White, Green, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 15, 60, 0.68, [0, 0, 0]], rear=[156, 18, 60, 0.72, [0, 0, 0]], close=[-18, 14, 60, 0.38, [-44, 0, 8]]),
       base_note="Everything prints upright.",
       assembly=["Glue the polar bear's bed of straw to the floor of the cage, the bear facing the bars, then glue the roof down over the cage's top rail.",
                 "Glue the crates to the deck, the giraffe at one end and the crocodile at the other."]),
    _L("windmill", "Farm Windmill Load", 1,
       "A water-pumping windmill as the farm supply house shipped it, on a 40 ft flatcar. The wind wheel is 8 ft across with "
       "eighteen pitched blades and stands on edge in its timber rack. Two sections of the "
       "lattice tower stand beside it, one with the oiler's platform. The mill's gear head and its red tail ride on one skid, the hand pump, "
       "well pipe and crate of fittings on another. The stock tank has staves, five hoops and a boarded cone roof." + _NOTE + " Generic hardware: no maker's name on the tail.",
       [_p("Stock-tank", W.stave_tank, "Caramel", 1, (W.WT_Z, "Red"), "the staves caramel, the roof red"),
        _p("Tower-bottom-section", W.tower_base, "Silver", 1, None, "silver"),
        _p("Tower-top-section", W.tower_top, "Silver", 1, None, "silver"),
        _p("Wheel-rack", W.wheel_rack, _WOOD, 1, None, "brown"),
        _p("Wind-wheel", W.wind_wheel, "Silver", 1, None, "silver"),
        _p("Head-and-tail", W.vane_head, _WOOD, 1, (W.VN_Z, "Red"), "skid brown, the head and tail red"),
        _p("Pump-and-pipe", W.pump_skid, _WOOD, 1, (W.PS_Z, "Iron Gray Metallic"), "skid brown, the pump and pipe iron gray")],
       "39.99", "HO Scale Farm Windmill Load | Water Pumping Windmill Wheel, Tower, Tail and Stock Tank | Flatcar Load | 1:87",
       ["farm windmill", "water windmill", "windmill model", "stock tank", "ranch scene", "farm scene", "hand water pump",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Farm Windmill Load Wheel Tower Tail Stock Tank Pump Flatcar 1:87",
            car="a 40 ft flatcar, or a farm supply or ranch scene", era="Any (steam to modern)", colors="Silver, Red, Caramel, Iron Gray, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-24, 16, 60, 0.7, [0, 0, 0]], rear=[156, 18, 60, 0.74, [0, 0, 0]], close=[-22, 14, 60, 0.4, [30, 0, 8]]),
       base_note="The wind wheel prints flat; everything else prints upright.",
       assembly=["Stand the wind wheel in the groove of its rack, hub out, leaning back on the frame, and glue it where it touches.",
                 "Glue the tank at one end of the car, then the two tower sections, the wheel, and the last two skids side by side."]),
    _L("signals", "Signals and Crossing Gates Load", 1,
       "A signal gang's order on a 50 ft flatcar. One skid carries four signal heads: three lights on a long target, a disc of seven "
       "lamps, a searchlight and a two-light dwarf. Two crossing-gate machines follow, with counterweights, flashing lights and "
       "bells, one with its crossbuck. Three red and white gate arms lie strapped together. Behind them are a relay case with both "
       "doors open on its shelves of relays, a smaller case and an old wig-wag with its banner chocked for the trip. The last rack holds a pair of "
       "round yellow crossing signs." + _NOTE + " Generic hardware: no railroad's or maker's marks.",
       [_p("Signal-heads", R.signal_heads, _WOOD, 1, (R.SG_Z, "Black"), "skid brown, the signals black"),
        _p("Gate-machines", R.gate_machines, _WOOD, 1, (R.SG_Z, "Silver"), "skid brown, the machines silver"),
        _p("Gate-arms", R.gate_arms, "White", 1, (R.GA_Z, "Red"), "the arms white, the stripes and lamps red"),
        _p("Relay-cases", R.relay_case, _WOOD, 1, (R.SG_Z, "Silver"), "skid brown, the cases silver"),
        _p("Wig-wag", R.wigwag, _WOOD, 1, (R.SG_Z, "Ivory White"), "skid brown, the signal ivory"),
        _p("Sign-rack", R.sign_rack, _WOOD, 1, None, "brown"),
        _p("Crossing-sign", R.crossing_sign, "Yellow", 2, (R.XS_Z, "Black"), "the disc yellow, the rim, cross and letters black")],
       "44.99", "HO Scale Railroad Signal Load | Crossing Gates, Wig Wag, Relay Cases, Searchlight Signals | Flatcar Load | 1:87",
       ["railroad signal", "crossing gate", "wig wag signal", "crossbuck", "relay case", "railroad crossing", "signal maintainer",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Railroad Signal Load Crossing Gates Wig Wag Relay Case Flatcar 1:87",
            car="a 50 ft flatcar, or a signal department yard", era="Any (steam to modern)", colors="Black, Silver, White, Red, Ivory, Yellow, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 15, 60, 0.68, [0, 0, 0]], rear=[156, 18, 60, 0.72, [0, 0, 0]], close=[-18, 13, 60, 0.38, [-44, 0, 8]]),
       base_note="The gate arms and the round signs print flat; everything else prints upright.",
       assembly=["Glue one round sign to each side of the rack, standing on its ledge, letters out and level.",
                 "Glue the skids to the deck, with the gate arms along the edge in front of the relay cases and the wig-wag."]),
    _L("interlocking", "Interlocking Tower Load", 1,
       "The works of a railroad's interlocking tower on a 40 ft flatcar. The lever machine has twelve red levers in a cast frame, some "
       "pulled and some home, each with its latch, quadrant and number plate. The operator's control desk has two rows of handles "
       "under a track model board that shows the junction in ivory on black. The locking bed comes out from under the machine with its brass bars "
       "and dogs. A skid of pipe, bell cranks, pipe carriers and a switch movement follows, then the desk from the bay window with "
       "its telephone, telegraph, lamp and pigeonholes." + _NOTE + " Generic hardware: no railroad's or maker's marks.",
       [_p("Lever-machine", R.lever_machine, "Black", 1, (R.LV_Z, "Red"), "the frame black, the levers red"),
        _p("Control-desk", R.control_desk, "Mistletoe Green", 1, None, "green"),
        _p("Track-model-board", R.model_board, "Black", 1, (R.MB_Z, "Ivory White"), "the board black, the track plan ivory"),
        _p("Locking-bed", R.locking_bed, "Iron Gray Metallic", 1, (R.LB_Z, "Gold"), "the tray iron gray, the bars gold"),
        _p("Rodding-and-cranks", R.rodding, _WOOD, 1, (R.RD_Z, "Silver"), "skid brown, the ironwork silver"),
        _p("Operators-desk", R.telegraph_desk, "Black Walnut", 1, None, "dark brown")],
       "39.99", "HO Scale Interlocking Tower Load | Lever Machine, Track Model Board, Rodding, Telegraph Desk | Flatcar Load | 1:87",
       ["interlocking tower", "signal tower", "switch tower", "lever frame", "railroad telegraph", "tower interior", "railroad gift",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Interlocking Tower Load Lever Frame Model Board Telegraph Flatcar 1:87",
            car="a 40 ft flatcar, or a tower or signal shop interior", era="Any (steam to modern)", colors="Black, Red, Green, Ivory, Gold, Silver, Dark Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 17, 60, 0.7, [0, 0, 0]], rear=[156, 20, 60, 0.74, [0, 0, 0]], close=[-18, 16, 60, 0.4, [-30, 0, 8]]),
       base_note="The track model board prints flat; everything else prints upright.",
       assembly=["Stand the track model board in the slot along the top of the control desk, with the title at the top, and glue it.",
                 "Glue the pieces to the deck, with the locking bed in front of the rodding."]),
    _L("turntable", "Water Column and Turntable Load", 1,
       "Parts for a steam engine terminal on a 50 ft flatcar. The water column stands 10 ft tall on its skid, with a fluted "
       "standpipe, swan-neck arm, valve wheel and drop spout. The turntable's centre bearing shows its ring of tapered rollers under a bolted cap. The "
       "operator's cab has beaded siding, sash windows on every side and an arched roof with vent, bell and stovepipe. There are two end trucks "
       "with flanged wheels in riveted frames, one with its motor and gear case, and four lengths of curved ring rail on their "
       "timbers." + _NOTE + " Generic hardware: no railroad's or maker's marks.",
       [_p("Water-column", R.water_column, _WOOD, 1, (R.WC_Z, "Iron Gray Metallic"), "skid brown, the column iron gray"),
        _p("Centre-bearing", R.centre_bearing, "Iron Gray Metallic", 1, (R.CP_Z, "Silver"), "the casting iron gray, the rollers and cap silver"),
        _p("Operators-cab", R.turntable_cab, "Dark Red", 1, (R.TC_Z, "Black"), "the cab dark red, the roof black"),
        _p("End-truck", R.end_truck, _WOOD, 1, (R.ET_Z, "Black"), "skid brown, the truck black"),
        _p("End-truck-with-motor", R.drive_truck, _WOOD, 1, (R.ET_Z, "Black"), "skid brown, the truck and motor black"),
        _p("Ring-rail", R.ring_rail, _WOOD, 1, (R.RR_Z, "Silver"), "timbers brown, the rail silver")],
       "44.99", "HO Scale Water Column and Turntable Parts Load | Steam Engine Terminal Flatcar Load | Printed in Color | 1:87",
       ["water column", "turntable parts", "steam railroad", "roundhouse", "engine terminal", "railroad water spout",
        "engine facility", "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Water Column Turntable Parts Load Steam Engine Terminal Flatcar 1:87",
            car="a 50 ft flatcar, or a roundhouse yard", era="Steam / Transition (1900s-1950s)", colors="Iron Gray, Silver, Dark Red, Black, Brown", ship=6.5, pack=1.75),
       views=dict(hero=[-22, 16, 60, 0.68, [0, 0, 0]], rear=[156, 18, 60, 0.72, [0, 0, 0]], close=[-20, 14, 60, 0.38, [-44, 0, 8]]),
       base_note="Everything prints upright.",
       assembly=["Nothing to put together: glue the pieces to the deck, the water column at one end and the ring rail at the other, with the end "
                 "trucks side by side."]),
])
