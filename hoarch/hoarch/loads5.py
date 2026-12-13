"""Pack entries for the farm, grain and brewery flatcar loads (geometry in hoarch.flatloads5), for the 0.4 mm
nozzle (LOADS_FARM.md). Same schema as hoarch.loads2; hoarch.packs merges them in. Generic equipment: no
maker's names or marks, only colours."""
from . import flatloads5 as G
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene=G.SCENES[key], **k)



PACKS5 = dict([
    _L("hay", "Round Hay Bale Load", 2,
       "Twelve 5 x 5 ft round hay bales for a 40 ft flatcar, two rows of six standing on end: eight in net wrap, the "
       "net's grooves ringing the side and its loose tail hanging down, the roll's spiral showing in the end; and four "
       "in white stretch film with the film's overlaps. Each bale is a little bulged and out of round, as real bales "
       "are. They stand on their own, so they make a field or a feedlot scene too.",
       [_p("Bale-net-wrap", G.bale_net, "Desert Tan", 8, None, "prints standing on its end"),
        _p("Bale-white-film", G.bale_film, "White", 4, None, "prints standing on its end")],
       "15.99", "HO Scale Round Hay Bales 12 pc | Net Wrap and White Film | Farm Flatcar Load or Field Scene | 1:87",
       ["round hay bales", "ho scale hay", "farm scene", "hay bales", "farm layout", "feedlot", "rural diorama",
        "agriculture", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Round Hay Bales 12 pc Net Wrap and Film Flatcar Load or Farm Scene 1:87",
            car="a 40 ft flatcar (two rows of six), or a farm field", era="Modern (1970s-present)",
            colors="Tan, White", ship=5.5, pack=1.25),
       base_note="Each bale prints standing on its end, with a 0.4 mm chamfer at its foot."),
    _L("cornhead", "Corn Head Load", 1,
       "Two new 8-row corn heads (combine headers) for a 53 ft flatcar, one red and one green, each on two timber "
       "blocks as they ship from the factory: nine row-divider hoods with their hinge lines, the deck plates with "
       "every row's snapping slot, the cross auger in its trough with its flights and centre paddles, the row "
       "gearboxes, the back sheet with the feeder-house opening and its frame, the drive shaft along the top in its "
       "bearings, the end shields and the skid shoes. Generic: no maker's names.",
       [_p("Corn-head-red", G.corn_head, "Red", 1, None, "prints on its belly"),
        _p("Corn-head-green", G.corn_head, "Mistletoe Green", 1, None, "prints on its belly"),
        _p("Header-blocking", G.header_block, "Cocoa Brown", 4)],
       "21.99", "HO Scale Corn Head Combine Headers 2 pc | Red and Green | Farm Machinery Flatcar Load | 1:87",
       ["corn head", "combine header", "farm machinery", "farm equipment", "combine", "grain harvest", "agriculture",
        "implement dealer", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Corn Head Combine Headers 2 pc Red Green Farm Machinery Flatcar Load",
            car="a 50-53 ft flatcar (both heads lengthwise)", era="Modern (1970s-present)",
            colors="Red, Green, Brown", ship=6.5, pack=1.50),
       base_note="The corn heads print on their bellies, the blocking flat.",
       assembly=["Glue two blocking timbers across the deck under each head's skid shoes.",
                 "Set the heads on them, points facing the car's ends or both the same way."]),
    _L("binkit", "Grain Bin Kit Load", 2,
       "A steel grain bin on its way to the farm, as the dealer ships it, for a 53 ft bulkhead flat: six bundles of "
       "corrugated wall sheets, every sheet's edge showing, with the bolt-hole rows "
       "at the ends; two bundles of tapered roof panels with their ribs; a bundle of hat-section wall stiffeners; and "
       "the crate of bolts and fittings. All banded on timber skids, the steel galvanized.",
       [_p("Wall-sheet-bundle", G.sheet_bundle, "Silver", 6, (G.steel_top(G.sheet_bundle()), "Cocoa Brown"), "prints upside down"),
        _p("Roof-panel-bundle", G.roof_bundle, "Silver", 2, (G.steel_top(G.roof_bundle()), "Cocoa Brown"), "prints upside down"),
        _p("Stiffener-bundle", G.stiffener_bundle, "Silver", 1, (G.steel_top(G.stiffener_bundle()), "Cocoa Brown"), "prints upside down"),
        _p("Hardware-crate", G.hardware_crate, "Caramel", 1, None, "prints upside down")],
       "17.99", "HO Scale Grain Bin Kit Load | Corrugated Steel Sheets, Roof Panels | Bulkhead Flatcar | 1:87",
       ["grain bin", "grain bin kit", "corrugated steel", "farm co-op", "grain elevator", "farm scene", "agriculture",
        "bulkhead flatcar", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Grain Bin Kit Flatcar Load Corrugated Steel Sheets Roof Panels 1:87",
            car="a 53 ft bulkhead flatcar, or a few bundles in a gondola", era="Transition / Modern (1950s-present)",
            colors="Galvanized Silver, Brown", ship=5.5, pack=1.25),
       base_note="The bundles print upside down, like our lumber loads: the steel on the plate, the brown skids last, so no bundle stands on thin skids.",
       assembly=["Glue the wall-sheet bundles two high in three rows, the roof bundles beside each other, the stiffeners on top.",
                 "Put the hardware crate against the far bulkhead."]),
    _L("fermenter", "Brewery Fermenter Load", 1,
       "A 10 ft stainless cylindroconical fermenter for a craft brewery, lying on two timber cradles on a 53 ft "
       "flatcar: the dished head with its manway and swing-bolt cover, the shell with the cooling jacket's three "
       "zones and their inlet bosses, the side manway, the leg pads at the shoulder, the 60 degree cone and its outlet "
       "valve. The tank prints in two halves split along its axis.",
       [_p("Fermenter-upper", G.fermenter_upper, "Silver", 1, None, "prints on its joint face"),
        _p("Fermenter-lower", G.fermenter_lower, "Silver", 1, None, "prints on its joint face"),
        _p("Cradle", G.fermenter_cradle, "Cocoa Brown", 2)],
       "19.99", "HO Scale Brewery Fermenter Tank | Stainless Cylindroconical Tank | Flatcar Load | Printed | 1:87",
       ["brewery tank", "fermenter", "brewery", "stainless tank", "craft brewery", "beer tank", "industrial load",
        "brewery diorama", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Brewery Fermenter Stainless Cylindroconical Tank Flatcar Load 1:87",
            car="a 50-53 ft flatcar", era="Modern (1980s-present)", colors="Silver, Brown", ship=6.5, pack=1.50),
       base_note="The tank prints in two halves on their joint faces, the cradles upright.",
       assembly=["Glue the two halves together on their joint faces.",
                 "Glue the cradles across the deck, then lay the tank in them, cone towards one end."]),
])
