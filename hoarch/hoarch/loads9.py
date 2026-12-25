"""Pack entries for the attractions flatcar loads: museum, holiday, mountain resort (geometry in hoarch.flatloads9, 9b
and 9c), made for the 0.2 mm nozzle (LOADS_ATTRACTIONS.md). Same schema as hoarch.loads2; hoarch.packs merges them in.
Original designs and generic hardware only: no museum's, maker's, show's or resort's names or marks."""
from . import flatloads9 as T
from . import flatloads9b as N
from . import flatloads9c as K
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**T.SCENES, **N.SCENES, **K.SCENES}[key], **k)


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
])
