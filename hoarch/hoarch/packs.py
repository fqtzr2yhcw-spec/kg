"""Scenery and detail packs: what goes in each pack, its colours (the owner's spools), how many
packs one print run makes, the review renders, the print package and the listing copy.

Every piece prints in its colours straight off the plate: one colour, or one filament change at
a height its plate shares. A pack's plates hold ``per_run`` packs, so one run of the plates
stocks that many packs.

usage: python3 -m hoarch.packs <key>... [render] [export] [all]
       (no step names: everything; "all" for every pack)"""
import json
import math
import os
import shutil
import subprocess
import sys
import zipfile

import numpy as np

from . import details as D, flatloads as F, packparts as P, scenery as S
from . import flatloads5 as F5, packparts2 as P2
from .core import mesh_arrays
from .kit import Kit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out")
INI = os.path.join(ROOT, "slicer", "bambu_like.ini")
INI_02 = os.path.join(ROOT, "slicer", "bambu_like_0.2.ini")      # the loads made for the 0.2 mm nozzle

# the owner's spools (bambu/filament_library.json): name -> hex
SPOOL = {"Caramel": "#AE835B", "Latte Brown": "#D3B7A7", "Bone White": "#E6DFCB", "Cobalt Blue": "#0056B8",
         "Gray": "#8C8D8F", "Light Gray": "#D1D3D5", "Red": "#C12E1F", "Black": "#1A1A1A", "Mistletoe Green": "#3F8E43",
         "Cocoa Brown": "#6F5034", "Black Walnut": "#4F3F24", "Dark Brown": "#7D6556", "Copper Brown Metallic": "#AA6443",
         "Desert Tan": "#E8DBB7", "Bronze": "#847D48", "Iron Gray Metallic": "#43403D", "Silver": "#A6A9AA",
         "Dark Blue": "#042F56", "Ivory White": "#FFFFFF", "White": "#F4F4F2", "Turquoise": "#00B1B7",
         "Green": "#16924A", "Marine Blue": "#0078BF", "Sunflower Yellow": "#FEC600", "Iridium Gold Metallic": "#B39B84"}


def _library_colours():
    """Every PLA colour in the owner's spool library (bambu/filament_library.json), so a colour the
    table above leaves out still renders as itself, not as the renderer's fallback."""
    try:
        lib = json.load(open(os.path.join(ROOT, "bambu", "filament_library.json")))
    except (OSError, ValueError):
        return {}
    out = {}
    for f in lib:
        if isinstance(f, dict) and f.get("colour") and f.get("hex") and "PLA" in str(f.get("series", "")):
            out.setdefault(f["colour"], f["hex"].upper())
    return out


for _name, _hex in _library_colours().items():
    SPOOL.setdefault(_name, _hex)
FINISH = {"Copper Brown Metallic": (0.45, 0.5), "Iron Gray Metallic": (0.42, 0.55), "Silver": (0.35, 0.6),
          "Cobalt Blue": (0.45, 0.15), "Dark Blue": (0.25, 0.1), "Turquoise": (0.15, 0.0), "Iridium Gold Metallic": (0.35, 0.65)}


def _piece(name, fn, colour, qty=1, change=None, show=None, note=""):
    """One kind of piece in a pack: built by ``fn`` in its print pose, ``qty`` of them per pack,
    in ``colour`` (a SPOOL name) or with ``change`` = (height, colour above). ``show``: how it
    stands in the renders ("stand" for face-up panels, "plant" for signs with a spike)."""
    return {"name": name, "fn": fn, "colour": colour, "qty": qty, "change": change, "show": show, "note": note}


PACKS = {
    "pallets": dict(
        title="Loaded Pallets", zipname="Loaded_Pallets_Pack", per_run=3,
        blurb="Ten loaded 48 x 40 in stringer pallets and a stack of empties for docks, warehouses and team tracks. "
              "The pallets print in wood colour and the loads in their own: shipping cartons, cement sacks, 55 gallon "
              "drums and concrete blocks.",
        pieces=[_piece("Pallet-cartons", D.load_cartons, "Caramel", 3, (D.PALLET_TOP, "Latte Brown")),
                _piece("Pallet-sacks", D.load_sacks, "Caramel", 3, (D.PALLET_TOP, "Bone White")),
                _piece("Pallet-drums", D.load_drums, "Caramel", 2, (D.PALLET_TOP, "Cobalt Blue")),
                _piece("Pallet-blocks", D.load_blocks, "Caramel", 2, (D.PALLET_TOP, "Gray")),
                _piece("Pallet-stack", D.pallet_stack, "Caramel", 1)],
        listing=dict(price="12.99", title="HO Scale Loaded Pallets 11 pc | Cartons Sacks Drums Blocks | Printed in Color, No Painting | 1:87",
                     tags=["ho scale pallets", "model railroad loads", "ho scale details", "1:87 diorama", "warehouse details",
                           "loading dock", "train layout scenery", "ho scale drums", "industrial details", "model train gift",
                           "3d printed scenery", "ho scale crates", "railroad diorama"])),
    "drums": dict(
        title="Oil Drums and Barrels", zipname="Oil_Drums_and_Barrels_Pack", per_run=4,
        blurb="Twenty-four 55 gallon steel drums with rolled chimes, rolling hoops and bungs, six each in blue, red, black "
              "and green, plus six bulged wooden barrels with iron hoops.",
        pieces=[_piece("Drum-blue", lambda: D._drum(0, 0, 0), "Cobalt Blue", 6),
                _piece("Drum-red", lambda: D._drum(0, 0, 0), "Red", 6),
                _piece("Drum-black", lambda: D._drum(0, 0, 0), "Black", 6),
                _piece("Drum-green", lambda: D._drum(0, 0, 0), "Mistletoe Green", 6),
                _piece("Barrel", P.barrel, "Cocoa Brown", 6)],
        listing=dict(price="11.99", title="HO Scale 55 Gallon Oil Drums 24 + Wooden Barrels 6 | Printed in Color | 1:87 Model Railroad",
                     tags=["ho scale oil drums", "ho scale barrels", "55 gallon drum", "railroad details", "1:87 scale",
                           "diorama barrels", "train layout", "ho scale details", "industrial scenery", "gas station details",
                           "3d printed", "railroad scenery", "model train gift"])),
    "walls": dict(
        title="Retaining Walls", zipname="Retaining_Walls_Pack", per_run=2,
        blurb="Three kinds of retaining wall in 50 mm panels that lap at their ends, so a run hides its joints: crossties on "
              "steel H-piles, a precast concrete crib wall with the earth fill showing in its cells (printed in two colours), "
              "and board-formed concrete with a coping. Plus a culvert headwall with wingwalls and a corrugated pipe.",
        pieces=[_piece("Wall-ties", D.tie_wall, "Black Walnut", 2, show="stand"),
                _piece("Wall-crib", D.crib_wall, "Dark Brown", 2, (D.CRIB_FILL, "Light Gray"), show="stand"),
                _piece("Wall-concrete", P.concrete_wall, "Light Gray", 2, show="stand"),
                _piece("Culvert-headwall", D.culvert_headwall, "Gray", 1)],
        listing=dict(price="16.99", title="HO Scale Retaining Wall Set | Tie Wall, Concrete Crib, Board-Form Concrete, Culvert | 1:87",
                     tags=["ho retaining wall", "model railroad walls", "ho culvert", "crib wall", "tie wall",
                           "1:87 scenery", "train layout", "ho scale details", "railroad scenery", "diorama wall",
                           "3d printed scenery", "model train gift", "concrete wall"])),
    "clutter": dict(
        title="Industrial Clutter", zipname="Industrial_Clutter_Pack", per_run=3,
        blurb="The yard clutter every industry needs: four wooden crates with braces and battens, four hooped barrels, two "
              "stacks of worn tyres, a pyramid of rusty pipe on chocks, and a cable reel with its cable in black.",
        pieces=[_piece("Crate-large", lambda: P.crate(), "Caramel", 1),
                _piece("Crate-long", lambda: P.crate(17.5, 10.5, 8.8), "Caramel", 1),
                _piece("Crate-medium", lambda: P.crate(10.5, 7.0, 7.0), "Caramel", 1),
                _piece("Crate-small", lambda: P.crate(7.0, 7.0, 7.0), "Caramel", 1),
                _piece("Barrel", P.barrel, "Cocoa Brown", 4),
                _piece("Tyre-stack", P.tire_stack, "Black", 2),
                _piece("Pipe-stack", P.pipe_stack, "Copper Brown Metallic", 1),
                _piece("Cable-reel", P.cable_reel, "Caramel", 1, (P.REEL_FLANGE, "Black")),
                _piece("Cable-reel-flange", P.reel_flange, "Caramel", 1, note="glue onto the reel's cable end")],
        listing=dict(price="13.99", title="HO Scale Industrial Clutter Set | Crates Barrels Tires Pipe Cable Reel | Color Printed 1:87",
                     tags=["ho scale clutter", "ho scale crates", "junkyard details", "railroad details", "1:87 diorama",
                           "industrial scenery", "ho scale tires", "cable reel", "pipe load", "train layout", "3d printed scenery",
                           "model train gift", "ho scale barrels"])),
    "military": dict(
        title="HO Military Defences", zipname="HO_Military_Defences_Pack", per_run=1,
        blurb="Field works for 1:87 military dioramas, where almost nothing is made at this scale: sandbag breastworks two "
              "bags thick (straight, corner and a round gun pit), a row of concrete dragon's teeth, stacked ammunition "
              "boxes and jerrycans, plank and wattle trench revetments, and duckboards.",
        pieces=[_piece("Sandbag-wall", D.sandbag_wall, "Desert Tan", 2),
                _piece("Sandbag-corner", D.sandbag_corner, "Desert Tan", 1),
                _piece("Sandbag-pit", D.sandbag_pit, "Desert Tan", 1),
                _piece("Dragons-teeth", D.teeth_row, "Light Gray", 1),
                _piece("Ammo-boxes", D.ammo_stack, "Bronze", 1),
                _piece("Jerrycans", P.jerrycan_stack, "Bronze", 1),
                _piece("Revetment-planks", P.revetment, "Cocoa Brown", 2, show="stand"),
                _piece("Revetment-wattle", lambda: P.revetment(kind="wattle"), "Cocoa Brown", 2, show="stand"),
                _piece("Duckboard", P.duckboard, "Cocoa Brown", 2)],
        listing=dict(price="17.99", title="1:87 HO Military Diorama Set | Sandbags Gun Pit Dragon's Teeth Trench Revetments | WW2",
                     tags=["1:87 military", "ho scale military", "sandbags", "ww2 diorama", "dragons teeth", "trench",
                           "minitanks diorama", "herpa diorama", "wargame terrain", "gun pit", "military diorama",
                           "3d printed terrain", "roco minitanks"])),
    "mow": dict(
        title="Track Crew Stock", zipname="Track_Crew_Stock_Pack", per_run=3,
        blurb="What a section gang leaves along the right of way: a crisscrossed pile of new crossties, two heaps of old ties "
              "pulled from the track, a rack of relay rail (timbers in wood, rails in steel colour), and spike and tie-plate "
              "kegs on a skid.",
        pieces=[_piece("Tie-pile", D.tie_pile, "Black Walnut", 1),
                _piece("Tie-heap", P.tie_heap, "Black Walnut", 2),
                _piece("Rail-rack", P.rail_rack, "Black Walnut", 1, (P.RACK_TOP, "Iron Gray Metallic")),
                _piece("Kegs", P.keg_cluster, "Cocoa Brown", 2)],
        listing=dict(price="12.99", title="HO Scale Railroad Tie Piles, Rail Rack, Spike Kegs | Maintenance of Way Details | 1:87",
                     tags=["ho scale ties", "tie pile", "maintenance of way", "mow details", "railroad details",
                           "ho scale rail", "1:87 scale", "railroad scenery", "section house", "train layout",
                           "3d printed", "model train gift", "right of way"])),
    "modern": dict(
        title="EV Chargers and Rooftop Solar", zipname="EV_Chargers_and_Solar_Pack", per_run=2,
        blurb="Up-to-date details for modern layouts: two curbed EV charging islands with two pedestal chargers and bollards "
              "each, three flush rooftop solar arrays on aluminium rails, four house air-conditioning condensers on pads, and "
              "two commercial rooftop units.",
        pieces=[_piece("EV-island", P.ev_island, "Gray", 2, (P.EV_PAD, "Ivory White")),
                _piece("Solar-2x2", lambda: P.solar_array(2, 2), "Silver", 1, (P.SOLAR_FRAME, "Dark Blue")),
                _piece("Solar-3x2", lambda: P.solar_array(3, 2), "Silver", 1, (P.SOLAR_FRAME, "Dark Blue")),
                _piece("Solar-4x2", lambda: P.solar_array(4, 2), "Silver", 1, (P.SOLAR_FRAME, "Dark Blue")),
                _piece("AC-condenser", P.ac_condenser, "Gray", 4, (P.AC_PAD, "Light Gray")),
                _piece("Rooftop-unit", P.rooftop_unit, "Light Gray", 2)],
        listing=dict(price="14.99", title="HO Scale EV Charging Stations + Rooftop Solar Panels + AC Units | Modern 1:87 Details",
                     tags=["ho scale ev charger", "ho solar panels", "modern layout", "ac unit", "rooftop details",
                           "1:87 scale", "railroad details", "diorama", "electric car charger", "train layout",
                           "3d printed scenery", "model train gift", "hvac"])),
    "cemetery": dict(
        title="Old Cemetery", zipname="Old_Cemetery_Pack", per_run=1,
        blurb="A churchyard for HO, or a Halloween scene: fifteen headstones in five shapes (one leaning), two obelisks, a "
              "Greek-revival family tomb, a cemetery railing on a granite curb with cross-topped posts (curb and iron in "
              "their own colours), and two bare, crooked trees.",
        pieces=[_piece("Headstone-round", lambda: P.headstone("round", 5.0, 8.0), "Light Gray", 3),
                _piece("Headstone-gothic", lambda: P.headstone("gothic", 5.0, 9.0), "Light Gray", 3),
                _piece("Headstone-shouldered", lambda: P.headstone("shoulder", 6.0, 7.0), "Light Gray", 3),
                _piece("Headstone-cross", lambda: P.headstone("cross", 5.0, 9.5), "Light Gray", 3),
                _piece("Headstone-leaning", lambda: P.headstone("tablet", 4.4, 6.0, lean=6.0), "Light Gray", 3),
                _piece("Obelisk", P.obelisk, "Light Gray", 2),
                _piece("Mausoleum", P.mausoleum, "Light Gray", 1),
                _piece("Railing", P.cemetery_fence, "Gray", 2, (P.FENCE_CURB, "Black"), note="a post built on at one end"),
                _piece("Railing-end", lambda: P.cemetery_fence(posts=(True, True)), "Gray", 2, (P.FENCE_CURB, "Black"),
                       note="posts built on at both ends"),
                _piece("Dead-tree", P.dead_tree, "Black Walnut", 2)],
        listing=dict(price="19.99", title="HO Scale Cemetery Set | Headstones Mausoleum Iron Fence Dead Trees | Halloween Village 1:87",
                     tags=["ho scale cemetery", "halloween village", "headstones", "tombstones", "graveyard diorama",
                           "1:87 scale", "model railroad", "mausoleum", "spooky village", "halloween decor",
                           "3d printed", "church yard", "iron fence"])),
    "treelot": dict(
        title="Christmas Tree Lot", zipname="Christmas_Tree_Lot_Pack", per_run=2,
        blurb="A winter scene in a box: nine cut firs in three sizes standing in wooden stands (stand and tree in their own "
              "colours), the sales shack in red with a snow-white roof, split-rail lot fence and a TREES sign.",
        pieces=[_piece("Tree-6ft", lambda: P.xmas_tree(21.0, 91), "Cocoa Brown", 4, (P.TREE_STAND, "Mistletoe Green")),
                _piece("Tree-7ft", lambda: P.xmas_tree(24.5, 92), "Cocoa Brown", 3, (P.TREE_STAND, "Mistletoe Green")),
                _piece("Tree-5ft", lambda: P.xmas_tree(17.5, 93), "Cocoa Brown", 2, (P.TREE_STAND, "Mistletoe Green")),
                _piece("Shack", P.lot_shack, "Red", 1, (P.SHACK_EAVE, "Ivory White")),
                _piece("Lot-fence", P.lot_fence, "Cocoa Brown", 3, show="stand"),
                _piece("Sign-TREES", lambda: S.station_sign("TREES", 3.2), "White", 1, (S.ZS, "Red"), show="plant")],
        listing=dict(price="16.99", title="HO Scale Christmas Tree Lot | 9 Trees, Sales Shack, Fence, Sign | Christmas Village 1:87",
                     tags=["ho scale christmas", "christmas tree lot", "christmas village", "winter layout", "1:87 scale",
                           "christmas railroad", "holiday diorama", "christmas trees", "train layout", "village accessories",
                           "3d printed", "model train gift", "snow scene"])),
    "signs": dict(
        title="Trackside Signs", zipname="Trackside_Signs_Pack", per_run=3,
        blurb="Twenty steam-to-diesel era trackside signs, white with raised black lettering straight off the printer: whistle "
              "posts, mileposts, speed boards, yard-limit boards, flanger signs and two station name boards. Each has a "
              "spike to push into the scenery.",
        pieces=[_piece("Whistle-post", S.whistle_post, "White", 4, (S.ZS, "Black"), show="plant"),
                _piece("Milepost-12", lambda: S.milepost(12), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Milepost-37", lambda: S.milepost(37), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Milepost-58", lambda: S.milepost(58), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Milepost-104", lambda: S.milepost(104), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Speed-10", lambda: S.speed_board(10), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Speed-25", lambda: S.speed_board(25), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Speed-40", lambda: S.speed_board(40), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Speed-60", lambda: S.speed_board(60), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Yard-limit", S.yard_limit, "White", 2, (S.ZS, "Black"), show="plant"),
                _piece("Flanger-sign", S.flanger_sign, "White", 4, (S.ZS, "Black"), show="plant"),
                _piece("Station-FAIRVIEW", lambda: S.station_sign("FAIRVIEW"), "White", 1, (S.ZS, "Black"), show="plant"),
                _piece("Station-CEDAR-GAP", lambda: S.station_sign("CEDAR GAP"), "White", 1, (S.ZS, "Black"), show="plant")],
        listing=dict(price="10.99", title="HO Scale Railroad Signs 20 pc | Whistle Posts Mileposts Speed Boards Yard Limit | 1:87",
                     tags=["ho scale signs", "railroad signs", "whistle post", "milepost", "railroad details",
                           "trackside details", "1:87 scale", "yard limit sign", "train layout", "station sign",
                           "3d printed", "model train gift", "transition era"])),
    "poles": dict(
        title="Telephone Poles", zipname="Telephone_Poles_Pack", per_run=2,
        blurb="Six 30 ft creosoted poles with pole steps, printed upright so they stay round, and crossarms that drop over "
              "the pole-top spigot: four-pin and six-pin, the glass insulators printed in aqua. Two pole-top transformers "
              "with saddles shaped to the pole.",
        pieces=[_piece("Pole", P.telephone_pole, "Black Walnut", 6, note="print with a brim"),
                _piece("Crossarm-4pin", P.crossarm, "Cocoa Brown", 4, (P.ARM_TOP, "Turquoise")),
                _piece("Crossarm-6pin", lambda: P.crossarm(6), "Cocoa Brown", 2, (P.ARM_TOP, "Turquoise")),
                _piece("Transformer", P.transformer, "Gray", 2)],
        listing=dict(price="13.99", title="HO Scale Telephone Poles 6 pc with Crossarms, Glass Insulators, Transformers | 1:87",
                     tags=["ho scale telephone poles", "utility poles", "railroad details", "1:87 scale", "power lines",
                           "telegraph poles", "train layout", "ho scale details", "railroad scenery", "crossarm",
                           "3d printed", "model train gift", "trackside"])),
    "lamps": dict(
        title="Victorian Street Lamps", zipname="Victorian_Street_Lamps_Pack", per_run=4,
        blurb="Six cast-iron street lamps for a Victorian town, two each of three designs: an acorn-globe park lamp, a twin "
              "boulevard lamp and a square platform post. Iron and globes print in their own colours.",
        pieces=[_piece("Lamp-acorn", S.lamp_acorn, "Iron Gray Metallic", 2, (S.ZG, "Ivory White"), note="print with a brim"),
                _piece("Lamp-boulevard", S.lamp_boulevard, "Iron Gray Metallic", 2, (S.ZG, "Ivory White"), note="print with a brim"),
                _piece("Lamp-platform", S.lamp_platform, "Iron Gray Metallic", 2, (S.ZG, "Ivory White"), note="print with a brim")],
        listing=dict(price="12.99", title="HO Scale Victorian Street Lamps 6 pc | Acorn, Boulevard, Platform | Cast Iron Look | 1:87",
                     tags=["ho street lamps", "victorian lamp posts", "gas lamps", "model railroad", "1:87 scale",
                           "street lights", "victorian village", "train layout", "dickens village", "diorama",
                           "3d printed", "model train gift", "lamp post"])),
    "ironfence": dict(
        title="Wrought Iron Fence", zipname="Wrought_Iron_Fence_Pack", per_run=1,
        blurb="About 230 mm of Victorian wrought-iron fence on a dressed stone curb: four 48 mm runs with spear bars, dog bars "
              "and an arcade band, five posts with ball finials built onto the runs, and a double gate built onto its two tall gate "
              "posts, so no post stands on its own. Curb and iron in their own colours.",
        pieces=[_piece("Fence-run", S.fence_section, "Gray", 3, (S.ZC, "Black"), note="a post built on at one end"),
                _piece("Fence-run-end", lambda: S.fence_section(posts=(True, True)), "Gray", 1, (S.ZC, "Black"),
                       note="posts built on at both ends: start the fence with it"),
                _piece("Gate", S.fence_gate, "Gray", 1, (S.ZC, "Black"), note="its two gate posts built on")],
        listing=dict(price="14.99", title="HO Scale Wrought Iron Fence with Gate | Stone Curb, Spear Bars | Victorian 1:87 | No Painting",
                     tags=["ho scale fence", "wrought iron fence", "victorian fence", "model railroad", "1:87 scale",
                           "iron gate", "train layout", "victorian house", "diorama fence", "ho scale details",
                           "3d printed", "model train gift", "garden fence"])),
    # ---------------------------------------------------------------- second series of scenery packs (hoarch.packparts2)
    "hayfeed": dict(
        title="Hay and Feed", zipname="Hay_and_Feed_Pack", per_run=2,
        blurb="Everything a farm or feedlot scene needs to look worked: six 5 x 5 ft round bales in net wrap, the spiral "
              "in their ends and the net's tail hanging down; two stacks of small square bales, cross-tied three courses "
              "high with their twines and flakes; two galvanized round-end stock tanks with the water in them; two wooden "
              "feed bunks on skid runners; and two round-bale ring feeders.",
        pieces=[_piece("Round-bale", F5.bale_net, "Desert Tan", 6),
                _piece("Square-bale-stack", P2.square_bale_stack, "Desert Tan", 2),
                _piece("Stock-tank", P2.stock_tank, "Silver", 2),
                _piece("Feed-bunk", P2.feed_bunk, "Black Walnut", 2, (P2.BUNK_RUNNER, "Caramel")),
                _piece("Bale-feeder", P2.bale_feeder, "Mistletoe Green", 2)],
        listing=dict(price="13.99", title="HO Scale Hay and Feed Set 14 pc | Round Bales, Square Bale Stacks, Stock Tanks, Feeders | 1:87",
                     tags=["ho scale farm", "hay bales", "round bales", "farm scene", "feedlot", "stock tank", "farm details",
                           "1:87 scale", "train layout", "rural diorama", "3d printed", "model train gift", "cattle ranch"])),
    "lineside": dict(
        title="Lineside Signal Details", zipname="Lineside_Signal_Details_Pack", per_run=2,
        blurb="The signal department's hardware that stands beside every modern main line and grade crossing: an 8 x 10 ft "
              "aluminium relay house on its pad with a double door, louvred vents, a wall air conditioner, the conduit "
              "riser and a low gable roof; two pairs of relay cases with a battery box on their concrete pads; and two "
              "propane tanks for the switch heaters, bedded in their concrete cradles.",
        pieces=[_piece("Relay-house", P2.relay_bungalow, "Light Gray", 1, (P2.BUNGALOW_PAD, "Silver")),
                _piece("Relay-case-pair", P2.relay_case_pair, "Light Gray", 2, (P2.CASE_PAD, "Silver")),
                _piece("Switch-heater-tank", P2.lpg_tank, "Light Gray", 2, (P2.LPG_PLINTH, "White"))],
        listing=dict(price="12.99", title="HO Scale Signal Relay House, Relay Cases, Switch Heater Tanks | Grade Crossing Details | 1:87",
                     tags=["ho relay house", "signal bungalow", "relay case", "grade crossing", "railroad details",
                           "trackside details", "modern railroad", "1:87 scale", "switch heater", "train layout",
                           "3d printed", "model train gift", "ho scale details"])),
    "gasstation": dict(
        title="Vintage Gas Station Details", zipname="Vintage_Gas_Station_Pack", per_run=2,
        blurb="A 1950s filling station's forecourt: two curbed pump islands, each with two pumps with their rounded crowns, "
              "dial and price windows, lamp globes and hoses holstered at the side, a trash barrel and end bollards (one "
              "island with red pumps, one with blue); a stepped motor-oil rack with every quart can on it; an ice chest with "
              "ICE in raised letters; and two stacks of tyres. No brands, so it suits any town.",
        pieces=[_piece("Pump-island-red", P2.pump_island, "Light Gray", 1, (P2.ISLAND, "Red")),
                _piece("Pump-island-blue", P2.pump_island, "Light Gray", 1, (P2.ISLAND, "Cobalt Blue")),
                _piece("Oil-rack", P2.oil_rack, "Iron Gray Metallic", 1),
                _piece("Ice-chest", P2.ice_chest, "White", 1),
                _piece("Tyre-stack", P.tire_stack, "Black", 2)],
        listing=dict(price="13.99", title="HO Scale Vintage Gas Station Details | 1950s Pump Islands, Oil Rack, Ice Chest, Tires | 1:87",
                     tags=["ho gas station", "gas pumps", "vintage gas pump", "1950s diorama", "service station", "filling station",
                           "1:87 scale", "transition era", "train layout", "ho scale details", "3d printed", "model train gift",
                           "small town scene"])),
    # ---------------------------------------------------------------- flatcar loads (hoarch.flatloads)
    "windtower": dict(
        title="Wind Tower Section Load", zipname="Wind_Tower_Section_Load", per_run=1, kind="flatcar load",
        scene=lambda: F.pack_scene("windtower"),
        blurb="A tapered wind turbine tower section, about 70 ft long and 13 ft across its big end, in blue transport frames for "
              "an 89 ft heavy-duty flatcar. The shell shows its rolled cans, raised girth welds and staggered long seams, with "
              "the bolting flange inside each open end. The frames glue to the tower's ends and stand on their foot plates.",
        pieces=[_piece("Tower-section", F.tower_section, "Light Gray", 1, note="prints standing, 245 mm tall; use a brim"),
                _piece("Frame-big-end", lambda: F.tower_frame(F.TOWER_R0), "Cobalt Blue", 1),
                _piece("Frame-small-end", lambda: F.tower_frame(F.TOWER_R1), "Cobalt Blue", 1)],
        listing=dict(price="27.99", title="HO Scale Wind Turbine Tower Section Flatcar Load | Transport Frames | 89 ft Flat Car Load | 1:87",
                     tags=["ho scale load", "wind turbine", "wind tower", "flatcar load", "ho flat car load", "model railroad load",
                           "89 ft flatcar", "heavy duty flatcar", "dimensional load", "modern railroad", "1:87 scale",
                           "train layout", "3d printed load"])),
    "nacelle": dict(
        title="Wind Turbine Nacelle and Hub Loads", zipname="Wind_Nacelle_and_Hub_Load", per_run=1, kind="flatcar load",
        scene=lambda: F.pack_scene("nacelle"),
        blurb="The rest of a wind turbine on the rails: the nacelle on its yellow transport frame, with panel seams, roof "
              "hatch, louvred intakes, lifting points and the main-shaft flange at the nose, and the cast rotor hub on its "
              "stand with its three blade flanges, each with its bearing seat, bore and bolt circle cut into the face. Pairs "
              "with our wind tower section load.",
        pieces=[_piece("Nacelle", F.nacelle, "Sunflower Yellow", 1, (F.NAC_FRAME, "White")),
                _piece("Rotor-hub", F.hub, "Sunflower Yellow", 1, (F.NAC_FRAME, "White"))],
        listing=dict(price="29.99", title="HO Scale Wind Turbine Nacelle and Rotor Hub Flatcar Loads | Printed in Color | 1:87 Model Railroad",
                     tags=["ho scale load", "wind turbine", "turbine nacelle", "rotor hub", "wind farm", "flatcar load",
                           "ho flat car load", "model railroad load", "heavy duty flatcar", "modern railroad", "1:87 scale",
                           "train layout", "3d printed load"])),
    "transformer": dict(
        title="Power Transformer Load", zipname="Power_Transformer_Load", per_run=2, kind="flatcar load",
        scene=lambda: F.pack_scene("transformer"),
        blurb="A large power transformer the way they really travel: radiators, conservator and bushings taken off and every "
              "opening blanked, a dry-nitrogen bottle strapped to one end, an impact recorder on the side, lifting lugs and "
              "jacking pads, on its base skid and timber cribbing. Sized for a depressed-centre flatcar's well.",
        pieces=[_piece("Transformer", F.transformer, "Cocoa Brown", 1, (F.XF_BLOCK, "Gray"))],
        listing=dict(price="22.99", title="HO Scale Power Transformer Flatcar Load | Depressed Center Flat Car | Printed in Color | 1:87",
                     tags=["ho scale load", "transformer load", "depressed flatcar", "flatcar load", "ho flat car load",
                           "model railroad load", "power plant", "substation", "heavy load", "electrical load",
                           "1:87 scale", "train layout", "3d printed load"])),
    "linepipe": dict(
        title="Coated Line Pipe Load", zipname="Coated_Line_Pipe_Load", per_run=2, kind="flatcar load",
        scene=lambda: F.pack_scene("linepipe"),
        blurb="Five joints of 36 in pipeline pipe, 40 ft long, in green fusion-bonded coating with bevel protectors on the "
              "ends, stacked three and two on dunnage and banded. Fits a 53 ft bulkhead flat or any flatcar 42 ft and longer.",
        pieces=[_piece("Pipe-load", F.pipe_load, "Cocoa Brown", 1, (F.PIPE_DUN, "Green"))],
        listing=dict(price="14.99", title="HO Scale Coated Line Pipe Flatcar Load | Bulkhead Flat Car Pipe Load | Printed in Color | 1:87",
                     tags=["ho scale pipe load", "pipe load", "line pipe", "pipeline", "flatcar load", "bulkhead flatcar",
                           "ho flat car load", "model railroad load", "oil and gas", "ho scale pipes", "1:87 scale",
                           "train layout", "3d printed load"])),
    "tarps": dict(
        title="Tarped Flatcar Loads", zipname="Tarped_Flatcar_Loads", per_run=2, kind="flatcar load",
        scene=lambda: F.pack_scene("tarps"),
        blurb="Three loads under lashed tarpaulins on timber blocking: a machine in canvas, a tall crate under a blue poly "
              "tarp and a long bundle under black. The cloth hangs in folds to a stitched hem, gathers at the corners and "
              "bulges between the ropes. Right for any era.",
        pieces=[_piece("Tarp-machine", lambda: F.tarp_load("machine"), "Cocoa Brown", 1, (F.TARP_BLOCK, "Desert Tan")),
                _piece("Tarp-tall", lambda: F.tarp_load("tall"), "Cocoa Brown", 1, (F.TARP_BLOCK, "Marine Blue")),
                _piece("Tarp-long", lambda: F.tarp_load("long"), "Cocoa Brown", 1, (F.TARP_BLOCK, "Black"))],
        listing=dict(price="14.99", title="HO Scale Tarped Flatcar Loads 3 pc | Covered Machinery, Crate, Long Load | Printed in Color | 1:87",
                     tags=["ho scale load", "tarped load", "covered load", "flatcar load", "ho flat car load",
                           "model railroad load", "machinery load", "freight load", "ho scale freight", "1:87 scale",
                           "train layout", "3d printed load", "flat car tarp"])),
    "steel": dict(
        title="Steel Mill Loads", zipname="Steel_Mill_Loads", per_run=2, kind="flatcar load",
        scene=lambda: F.pack_scene("steel"),
        blurb="Steel for the flatcars and gondolas: three galvanized coils eye-to-sky on timber skids, banded through the "
              "eye and round the wrap; a bundle of plate with every plate's edge showing; and two tiers of wide-flange beams "
              "in mill rust, all banded on dunnage.",
        pieces=[_piece("Steel-coil", F.coil, "Cocoa Brown", 3, (F.STEEL_DUN, "Silver")),
                _piece("Plate-bundle", F.plate_bundle, "Cocoa Brown", 1, (F.STEEL_DUN, "Iron Gray Metallic")),
                _piece("Beam-bundle", F.beam_bundle, "Cocoa Brown", 1, (F.STEEL_DUN, "Copper Brown Metallic"))],
        listing=dict(price="15.99", title="HO Scale Steel Loads 5 pc | Steel Coils, Plate Bundle, I-Beam Bundle | Flatcar Gondola Load | 1:87",
                     tags=["ho scale steel", "steel coils", "steel load", "i beam load", "steel plate", "flatcar load",
                           "gondola load", "ho flat car load", "model railroad load", "steel mill", "1:87 scale",
                           "train layout", "3d printed load"])),
    "vessel": dict(
        title="Pressure Vessel Load", zipname="Pressure_Vessel_Load", per_run=1, kind="flatcar load",
        scene=lambda: F.pack_scene("vessel"),
        blurb="A refinery pressure vessel on its shipping skid: a 34 ft shell with girth welds and 2:1 ellipsoidal heads, two "
              "saddles with wear plates on a black arched cradle, flanged nozzles with blind flanges, a manway, lifting lugs and a "
              "nameplate. For a 60 ft flatcar.",
        pieces=[_piece("Pressure-vessel", F.pressure_vessel, "Black", 1, (F.VESSEL_CHANGE, "White"))],
        listing=dict(price="21.99", title="HO Scale Pressure Vessel Flatcar Load | Refinery Chemical Plant Tank on Skid | Printed in Color | 1:87",
                     tags=["ho scale load", "pressure vessel", "refinery load", "chemical plant", "oil refinery", "flatcar load",
                           "ho flat car load", "model railroad load", "industrial load", "heavy load", "1:87 scale",
                           "train layout", "3d printed load"])),
    "propeller": dict(
        title="Ship Propeller Load", zipname="Ship_Propeller_Load", per_run=2, kind="flatcar load",
        scene=lambda: F.pack_scene("propeller"),
        blurb="A four-bladed bronze ship's propeller about 10 1/2 ft across, printed in metallic bronze-gold, lying face down on a timber platform: skewed blades "
              "rising from thin edges to a thick root, the boss with its bore and keyway. For a 40 ft flatcar or a dockside "
              "scene.",
        pieces=[_piece("Propeller", F.propeller, "Cocoa Brown", 1, (F.PROP_SKID, "Iridium Gold Metallic"))],
        listing=dict(price="16.99", title="HO Scale Bronze Ship Propeller Flatcar Load | Shipyard Harbor Load | Printed in Color | 1:87",
                     tags=["ho scale load", "ship propeller", "bronze propeller", "shipyard", "harbor diorama", "port scene",
                           "flatcar load", "ho flat car load", "model railroad load", "marine load", "1:87 scale",
                           "train layout", "3d printed load"])),
}

from .loads2 import PACKS2 as _PACKS2      # the second series of flatcar loads (hoarch.flatloads2)
PACKS.update(_PACKS2)
from .loads3 import PACKS3 as _PACKS3      # the third series: fine-nozzle loads (hoarch.flatloads3)
PACKS.update(_PACKS3)
from .loads4 import PACKS4 as _PACKS4      # the rocketry series: fine-nozzle loads (hoarch.flatloads4)
PACKS.update(_PACKS4)
from .loads5 import PACKS5 as _PACKS5      # the farm, grain and brewery series (hoarch.flatloads5)
PACKS.update(_PACKS5)
from .fine.registry import PACKS_FINE as _PACKS_FINE      # the fine-detail series (hoarch.fine), 0.2 mm nozzle
PACKS.update(_PACKS_FINE)


def zipnames():
    return {k: p["zipname"] for k, p in PACKS.items()}


def _colours(pk):
    names = []
    for pc in pk["pieces"]:
        for c in [pc["colour"]] + ([pc["change"][1]] if pc["change"] else []):
            if c not in names:
                names.append(c)
    return {n.replace(" ", "_"): SPOOL[n] for n in names}


def build(key, runs=None):
    """The pack's kit: every piece ``qty`` x per_run times (one print run)."""
    pk = PACKS[key]
    cols = _colours(pk)
    kit = Kit(pk["title"], cols, {c: c.lower() for c in cols})
    runs = pk["per_run"] if runs is None else runs
    for pc in pk["pieces"]:
        m = pc["fn"]()
        ch = None if not pc["change"] else (pc["change"][0], pc["change"][1].replace(" ", "_"))
        for k in range(pc.get("batch") or pc["qty"] * runs):    # batch: its own count on its plate
            kit.add(f"{pc['name']}-{k + 1}", pc["colour"].replace(" ", "_"), m, key=pc["name"], change=ch,
                    space=pc.get("space", 0.0))
    return kit


def _show(pc, m):
    if pc["show"] == "stand":
        return m.rotate([90, 0, 0])
    if pc["show"] == "plant":
        return m.rotate([90, 0, 0]).translate([0, 0, -2.4])
    return m


def scene(key):
    """One pack's pieces set out on the lawn as they would stand, in their colours:
    {material: [solids]}. Telephone poles get their crossarms and transformers fitted, the cable
    reel its top flange."""
    pk = PACKS[key]
    if pk.get("scene"):
        return pk["scene"]()
    mats = {}

    def put(colour, m):
        mats.setdefault(colour.replace(" ", "_").lower(), []).append(m)

    def coloured(pc, m):
        """[(colour, solid)] of a piece in its print pose."""
        if not pc["change"]:
            return [(pc["colour"], m)]
        hi, lo = m.split_by_plane((0.0, 0.0, 1.0), pc["change"][0] + 1e-3)
        return [(pc["colour"], lo), (pc["change"][1], hi)]

    items = []
    for pc in pk["pieces"]:
        m = pc["fn"]()
        for _ in range(pc["qty"]):
            items.append((pc, m))
    if key == "poles":
        poles = [it for it in items if it[0]["name"] == "Pole"]
        arms = [it for it in items if it[0]["name"].startswith("Crossarm")]
        xf = [it for it in items if it[0]["name"] == "Transformer"]
        for i, (pc, m) in enumerate(poles):
            x = i * 26.0
            for c, s in coloured(pc, m):
                put(c, s.translate([x, 0, 0]))
            h = m.bounding_box()[5] - 1.4
            if i < len(arms):
                apc, am = arms[i]
                for c, s in coloured(apc, am):                  # crossarms stand across the line of poles
                    put(c, s.rotate([0, 0, 90]).translate([x, 0, h - 0.01]))
            if i < len(xf):
                xpc, xm = xf[i]
                for c, s in coloured(xpc, xm):
                    put(c, s.translate([x, 2.3 + 1.33 + 0.5, h - 16.0]))
        return mats
    if key == "clutter":
        flange = [it for it in items if it[0]["name"] == "Cable-reel-flange"]
        items = [it for it in items if it[0]["name"] != "Cable-reel-flange"]
    shown = []
    for pc, m in items:
        s = [(c, _show(pc, x)) for c, x in coloured(pc, m)]
        b = np.array(union_bb([x for _, x in s]))
        shown.append((pc, s, b))
    # shelf-pack the footprints into rows about 170 mm wide
    x = y = row_d = 0.0
    width = 170.0
    for pc, s, b in sorted(shown, key=lambda t: -(t[2][4] - t[2][1])):
        w, d = b[3] - b[0], b[4] - b[1]
        if x > 0 and x + w > width:
            x, y, row_d = 0.0, y + row_d + 6.0, 0.0
        dx, dy = x - b[0], y - b[1]
        for c, sol in s:
            put(c, sol.translate([dx, dy, 0]))
        if pc["name"] == "Cable-reel" and key == "clutter" and flange:
            fpc, fm = flange[0]
            top = b[5]
            put(fpc["colour"], fm.translate([dx + (b[0] + b[3]) / 2, dy + (b[1] + b[4]) / 2, top - 0.01]))
        x += w + 6.0
        row_d = max(row_d, d)
    return mats


def union_bb(ms):
    bbs = np.array([m.bounding_box() for m in ms if not m.is_empty()])
    return [*bbs[:, :3].min(0), *bbs[:, 3:].max(0)]


def render(key, samples=36, res="1600x1000"):
    out = os.path.join(OUT, key)
    os.makedirs(out, exist_ok=True)
    data = {}
    for mat, ms in scene(key).items():
        ms = [m for m in ms if not m.is_empty()]
        vs, fs, o = [], [], 0
        for m in ms:
            v, f = mesh_arrays(m)
            vs.append(v)
            fs.append(f + o)
            o += len(v)
        data[mat + "__v"] = np.concatenate(vs).astype(np.float32)
        data[mat + "__f"] = np.concatenate(fs).astype(np.int32)
    npz = os.path.join(out, f"{key}.npz")
    np.savez_compressed(npz, **data)
    mats = {}
    for name, hexc in SPOOL.items():
        r, mt = FINISH.get(name, (0.75, 0.0))
        mats[name.replace(" ", "_").lower()] = [hexc, r, mt]
    mats.update(F.CAR_COLOURS)
    mats.update(PACKS[key].get("mats") or {})
    views = PACKS[key].get("views") or {"hero": [-30, 24, 60, 0.95, [0, 0, 0]], "rear": [150, 26, 60, 0.95, [0, 0, 0]]}
    json.dump({"materials": mats, "views": views}, open(os.path.join(out, "palette.json"), "w"), indent=1)
    r = subprocess.run([sys.executable, "-m", "hoarch.render", "--npz", npz, "--palette", os.path.join(out, "palette.json"),
                        "--views", "hero,rear", "--samples", str(samples), "--res", res, "--out", os.path.join(out, "renders")],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
    return os.path.join(out, "renders")


def readme(key, man):
    pk = PACKS[key]
    cols = _colours(pk)
    lines = [f"{pk['title'].upper()} - HO scale (1:87.1) {pk.get('kind', 'scenery pack')}", "", pk["blurb"], "",
             f"ONE PACK HOLDS", ""]
    for pc in pk["pieces"]:
        col = pc["colour"] + (f", then {pc['change'][1]} above {pc['change'][0]:.1f} mm" if pc["change"] else "")
        lines.append(f"  {pc['qty']:>2} x {pc['name'].replace('-', ' ')}  ({col})" + (f"  - {pc['note']}" if pc["note"] else ""))
    lines += ["", f"ONE RUN OF THE PLATES MAKES {pk['per_run']} PACK{'S' if pk['per_run'] > 1 else ''}", ""]
    tot_g = 0.0
    for p in man["plates"]:
        sl = p.get("slice") or {}
        tot_g += sl.get("grams") or 0.0
        ch = p.get("change")
        what = p["colour"].replace("_", " ") + (f", change to {ch['to'].replace('_', ' ')} at {ch['at_mm']:.1f} mm" if ch else "")
        lines.append(f"  {os.path.basename(p['file'])}: {p['objects']} pieces, {what}; {sl.get('time', '?')}, {sl.get('grams', '?')} g")
    lines += ["", f"  about {tot_g:.0f} g of filament per run, {tot_g / max(pk['per_run'], 1):.1f} g per pack", "",
              "COLOURS (the spools in the Bambu project)", ""]
    for n, h in cols.items():
        lines.append(f"  {n.replace('_', ' ')}  {h}")
    from .loadnames import NOZZLE
    if NOZZLE.get(key) == 0.2:
        lines += ["", "PRINTING", "",
                  "  Made for the 0.2 mm NOZZLE at 0.10 mm layers: the detail goes down to 0.4 mm, finer than a 0.4 nozzle",
                  "  draws. Fit the 0.2 nozzle and pick it in Bambu Studio (the project is set for it). No supports. Two-colour",
                  "  plates change filament once, at the height above; the Bambu project does it on its own.", ""]
    else:
        lines += ["", "PRINTING", "",
                  "  0.20 mm layers, no supports. Two-colour plates change filament once, at the height above; the Bambu",
                  "  project does it on its own. Single-colour plates print on any printer, the P1S included.",
                  "  Tall, slim pieces (poles, lamps) stand better with a brim.", ""]
    if pk.get("kind") == "flatcar load":
        lines += ["  The project is set for the Textured PEI plate. On a smooth (cool) plate, pick that plate in Bambu Studio",
                  "  so the bed runs at its temperature, wash a new plate with dish soap first, and use a glue stick for the",
                  "  long loads. " + pk.get("base_note", "Each load stands on a 0.6 mm sheet that fills its footprint, so its ends stay down."), ""]
    if pk.get("fit_note"):
        lines += ["FIT", ""] + [f"  {t}" for t in pk["fit_note"]] + [""]
    if pk.get("assembly"):
        lines += ["ASSEMBLY", ""] + [f"  {i}. {t}" for i, t in enumerate(pk["assembly"], start=1)] + [""]
    return "\n".join(lines)


def listing_text(key, man):
    pk = PACKS[key]
    L = pk["listing"]
    lines = [f"TITLE: {L['title']}", f"PRICE: ${L['price']} (free shipping on orders over $35 suggested)", "", "DESCRIPTION", "",
             pk["blurb"], "", "What's in the pack:"]
    for pc in pk["pieces"]:
        lines.append(f"  - {pc['qty']} x {pc['name'].replace('-', ' ')}")
    if pk.get("kind") == "flatcar load":
        lines += ["", "Load only: the flatcar shown is not included. The load stands on its own blocking, so it sits on any deck."]
    if pk.get("load_note"):
        lines += ["", pk["load_note"]]
    lines += ["", "Printed in colour: every piece comes off the printer in its finished colours, so it is ready to place.",
              "HO scale (1:87). Designed and printed by us. Weather them with chalks or washes if you like.", "",
              "TAGS (13): " + ", ".join(L["tags"])]
    return "\n".join(lines) + "\n"


def export(key):
    """Plates, slicing, the print package zip (released as v1.0+), and the Bambu project."""
    from .kit import slice_check
    from . import versions as V, bambu as B
    out = os.path.join(OUT, key)
    kitdir = os.path.join(out, "kit")
    if os.path.isdir(kitdir):
        shutil.rmtree(kitdir)
    from .loadnames import NOZZLE, LAYER
    lay = LAYER.get(key, 0.2)
    kit = build(key)
    man = kit.export(kitdir, layer=lay)
    man = slice_check(kitdir, INI_02 if NOZZLE.get(key) == 0.2 else INI, layer=lay, manifest=man)
    stem = PACKS[key]["zipname"] + "_Print_Files"
    top = PACKS[key]["zipname"]
    zpath = os.path.join(OUT, stem + ".zip")
    with open(os.path.join(out, "README.txt"), "w") as fh:
        fh.write(readme(key, man))
    with open(os.path.join(out, "LISTING.txt"), "w") as fh:
        fh.write(listing_text(key, man))
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(out, "README.txt"), f"{top}/README.txt")
        z.write(os.path.join(out, "LISTING.txt"), f"{top}/LISTING.txt")
        for sub in ("plates", "parts", "previews"):
            for f in sorted(os.listdir(os.path.join(kitdir, sub))):
                z.write(os.path.join(kitdir, sub, f), f"{top}/{sub}/{f}")
        for v in ("hero", "rear"):
            p = os.path.join(out, "renders", f"{v}.png")
            if os.path.exists(p):
                z.write(p, f"{top}/renders/{v}.png")
    rel = V.release(key)
    proj = B.write_project(key, verbose=False)[0]
    return rel, proj


if __name__ == "__main__":
    args = sys.argv[1:]
    keys = list(PACKS) if "all" in args else [a for a in args if a in PACKS]
    steps = [a for a in args if a in ("render", "export")] or ["render", "export"]
    for k in keys:
        if "render" in steps:
            print(k, "renders", render(k))
        if "export" in steps:
            print(k, "export", export(k))
