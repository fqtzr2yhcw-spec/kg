"""Pack entries for the showpiece flatcar loads: carnival, lighthouse and harbor, sawmill and logging, observatory
and science (geometry in hoarch.flatloads8, 8b, 8c and 8d), made for the 0.2 mm nozzle (LOADS_SHOWPIECE.md). Same
schema as hoarch.loads2; hoarch.packs merges them in. Generic hardware only: no maker's, show's, service's or
laboratory's names or marks."""
from . import flatloads8 as C
from . import flatloads8b as H
from . import flatloads8c as W
from . import flatloads8d as E
from .loads2 import _TAIL, _load, _p


def _L(key, *a, **k):
    return _load(key, *a, scene={**C.SCENES, **H.SCENES, **W.SCENES, **E.SCENES}[key], **k)


_NOTE = " Made for the 0.2 mm nozzle. Generic hardware: no maker's marks."
_CROSS = {"reduce_crossing_wall": "1"}
_WOOD = "Cocoa Brown"

PACKS8 = dict([
    _L("carousel", "Carousel and Band Organ Load", 1,
       "A carousel on the move, packed on a 50 ft flatcar. The fairground band organ comes first, its white front carved "
       "in gold: three arched bays of pipes between twisted columns, the drums in the wings, a scrolled cornice and a shell "
       "crest, on a maroon case with the bellows and crank wheel behind. Then six carved horses standing three to a pallet, "
       "each on its pole with its saddle and mane; the eight-sided centre casing with its mirrors, bulbs and bevel gear; "
       "and a rack of nine twisted brass poles." + _NOTE,
       [_p("Organ-case", C.organ_case, _WOOD, 1, (C.CA_H, "Maroon Red"), "skid brown, the case maroon"),
        _p("Organ-front", C.organ_front, "Ivory White", 1, (C.OF_Z, "Gold"), "the ground ivory, the carving gold"),
        _p("Horse-pallet-3-horses", C.horse_pallet, _WOOD, 2, (C.CA_H, "Ivory White"), "pallet brown, the horses ivory"),
        _p("Carousel-center", C.carousel_center, _WOOD, 1, (C.CA_H, "Turquoise"), "skid brown, the casing turquoise"),
        _p("Pole-rack-9-poles", C.pole_rack, _WOOD, 1, (C.CA_H, "Gold"), "skid brown, the poles gold")],
       "44.99", "HO Scale Carousel Horses and Fairground Band Organ Load | Carnival or Circus Train Flatcar Load | 1:87",
       ["carousel horses", "merry go round", "band organ", "carnival train", "circus train", "amusement park", "fairground",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Carousel Horses Band Organ Center Poles Carnival Flatcar Load 1:87",
            car="a 50 ft flatcar, or a carnival lot", era="Any (steam to modern)", colors="Ivory, Gold, Turquoise, Maroon, Brown", ship=6.5, pack=1.75),
       base_note="The organ's front prints flat on its back; everything else prints upright on its skid or pallet.",
       assembly=["Glue the organ's front and case together: stand the front on the case's sill, between the wings, and press it back flat.",
                 "Glue the organ at one end of the car, then the two pallets of horses, the centre casing and the rack of poles."]),
    _L("ferris", "Ferris Wheel Load", 1,
       "A Ferris wheel knocked down for the road on a 50 ft flatcar. Six of its pie-shaped panels lie stacked on one "
       "skid, trusses of tube from the hub out to the double rim with the bulbs along the top one, and the bundles of brace "
       "tubes beside them. Three skids carry six of its seats, scalloped tubs with slatted benches and lap bars, in red, "
       "yellow and blue. Another has the hub, axle and spider with the engine and clutch that turn it, and at the end "
       "stands the six-sided ticket booth." + _NOTE,
       [_p("Wheel-panel-stack-6-panels", C.wheel_panels, _WOOD, 1, (C.FW_H, "Ivory White"), "skid brown, the wheel ivory"),
        _p("Red-seats-pair", C.seat_pair, _WOOD, 1, (C.FW_H, "Red"), "skid brown, the seats red"),
        _p("Yellow-seats-pair", C.seat_pair, _WOOD, 1, (C.FW_H, "Sunflower Yellow"), "skid brown, the seats yellow"),
        _p("Blue-seats-pair", C.seat_pair, _WOOD, 1, (C.FW_H, "Marine Blue"), "skid brown, the seats blue"),
        _p("Wheel-drive", C.wheel_drive, _WOOD, 1, (C.FW_H, "Green"), "skid brown, the hub and engine green"),
        _p("Ticket-booth", C.ticket_booth, "Red", 1, (C.TB_Z, "Ivory White"), "the booth red, its frieze and roof ivory")],
       "44.99", "HO Scale Ferris Wheel Knocked Down Load with Seats and Ticket Booth | Carnival Train Flatcar Load | 1:87",
       ["ferris wheel", "carnival train", "circus train", "amusement park", "ticket booth", "carnival ride", "fairground",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Ferris Wheel Parts Seats Ticket Booth Carnival Train Flatcar Load 1:87",
            car="a 50 ft flatcar, or a carnival lot", era="Any (steam to modern)", colors="Ivory, Red, Yellow, Blue, Green, Brown", ship=6.5, pack=1.75),
       process=_CROSS,
       base_note="Everything prints upright or flat on its skid.",
       assembly=["Glue the wheel panels at one end of the car, then the three pairs of seats, the drive and the ticket booth."]),
    _L("coaster", "Roller Coaster Load", 1,
       "A roller coaster on its way to the park, on a 50 ft flatcar. A three-car train rides on its own skid, the lead "
       "car with a scrolled nose and lamp, two rows of padded seats to a car with their lap bars, the wheel trucks and "
       "couplings underneath. Behind it lie two curved sections of tubular steel track, spine, rails and ties, with their "
       "bolted end flanges, and the lift hill's drive: the motor and gearbox, the chain over its sprocket and a coil of "
       "lift chain." + _NOTE,
       [_p("Coaster-train", C.coaster_train, _WOOD, 1, (C.RC_H, "Red"), "skid brown, the train red"),
        _p("Track-sections-pair", C.track_arcs, _WOOD, 1, (C.RC_H, "Cyan"), "skid brown, the track cyan"),
        _p("Lift-drive", C.lift_drive, _WOOD, 1, (C.RC_H, "Titan Gray"), "skid brown, the drive gray")],
       "39.99", "HO Scale Roller Coaster Train, Track and Lift Drive Load | Amusement Park Flatcar Load | Printed in Color | 1:87",
       ["roller coaster", "amusement park", "carnival train", "coaster train", "theme park", "carnival ride", "coaster track",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Roller Coaster Train Track Sections Amusement Park Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Modern (1960s-present)", colors="Red, Cyan, Gray, Brown", ship=6.5, pack=1.75),
       base_note="Everything prints upright or flat on its skid.",
       assembly=["Glue the train at one end of the car, then the track sections and the lift drive."]),
    _L("lens", "Lighthouse Lens and Lantern Load", 1,
       "The top of a lighthouse on a 40 ft flatcar, or ready to stand on a harbor front. The great Fresnel lens, eight "
       "panels each with its bullseye and rings of prisms; its fluted iron pedestal with the chariot wheels it turns on and "
       "the clockwork behind a glass door; the ten-sided lantern itself, black iron and storm panes inside a railed gallery "
       "under a red ribbed roof; and a pallet of the keeper's brass: the lamp, the weight clockwork, two oil cans and the "
       "fog bell." + _NOTE,
       [_p("Fresnel-lens", H.fresnel_lens, _WOOD, 1, (H.LH_H, "Turquoise"), "skid brown, the glass turquoise"),
        _p("Lens-pedestal", H.lens_pedestal, _WOOD, 1, (H.LH_H, "Gold"), "skid brown, the pedestal gold"),
        _p("Lantern-room", H.lantern_room, "Black", 1, (H.LR_Z, "Red"), "the lantern black, the roof red"),
        _p("Lamp-pallet", H.lamp_pallet, _WOOD, 1, (H.LH_H, "Gold"), "pallet brown, the brass gold")],
       "44.99", "HO Scale Lighthouse Fresnel Lens and Lantern Room Load | Harbor Scene or Flatcar Load | Printed in Color | 1:87",
       ["lighthouse model", "fresnel lens", "lighthouse lens", "harbor scene", "nautical model", "lantern room", "fog bell",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Lighthouse Fresnel Lens Lantern Room Fog Bell Harbor Flatcar Load 1:87",
            car="a 40 ft flatcar, or a harbor scene", era="Any (steam to modern)", colors="Turquoise, Gold, Black, Red, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints upright on its skid or pallet.",
       assembly=["Glue the lens and its pedestal at one end of the car, then the lantern and the pallet of brass; or set them out on a dock."]),
    _L("buoys", "Channel Buoy Load", 1,
       "A harbor depot's buoys on a 40 ft flatcar. A lighted bell buoy with its braced tower, bell and four tappers, ladder "
       "and caged lantern; two green can buoys, numbers 7 and 9; two red nuns with their conical tops, numbers 6 and 8; and "
       "their moorings on a pallet, three concrete sinkers, two layers of heavy chain and a row of shackles." + _NOTE,
       [_p("Bell-buoy", H.bell_buoy, _WOOD, 1, (H.BU_H, "Red"), "skid brown, the buoy red"),
        _p("Green-can-buoys-pair", H.can_buoys, _WOOD, 1, (H.BU_H, "Green"), "skid brown, the buoys green"),
        _p("Red-nun-buoys-pair", H.nun_buoys, _WOOD, 1, (H.BU_H, "Red"), "skid brown, the buoys red"),
        _p("Sinker-and-chain-pallet", H.sinker_pallet, _WOOD, 1, (H.BU_H, "Gray"), "skid brown, the sinkers and chain gray")],
       "39.99", "HO Scale Channel Buoys Load | Lighted Bell Buoy, Red Nuns, Green Cans and Moorings | Harbor Flatcar Load | 1:87",
       ["bell buoy", "channel buoy", "harbor scene", "nautical model", "navigation buoy", "waterfront", "dock scene",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Channel Buoys Bell Buoy Nun Can Sinkers Chain Harbor Flatcar Load 1:87",
            car="a 40 ft flatcar, or a harbor scene", era="Transition / Modern (1920s-present)", colors="Red, Green, Gray, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints upright on its skid.",
       assembly=["Glue the bell buoy at one end of the car, then the cans, the nuns and the moorings."]),
    _L("diving", "Salvage Diving Gear Load", 1,
       "A salvage diver's outfit on a 40 ft flatcar. A yellow deep-sea diving sphere in its cradle, with three bolted "
       "windows, a searchlight and the ten-nut hatch; a silver recompression chamber with its dogged door, side windows, "
       "medical lock and gauge board; a pallet of copper, six hard-hat helmets on their breastplates and the two-wheeled "
       "hand air pump; and a skid with the diver's stage, three coils of air hose and the lead weights." + _NOTE,
       [_p("Diving-sphere", H.diving_bell, _WOOD, 1, (H.DV_H, "Sunflower Yellow"), "skid brown, the sphere yellow"),
        _p("Recompression-chamber", H.recompression_chamber, _WOOD, 1, (H.DV_H, "Silver"), "skid brown, the chamber silver"),
        _p("Helmet-pallet-6-helmets", H.helmet_pallet, _WOOD, 1, (H.DV_H, "Copper Brown Metallic"), "pallet brown, the helmets and pump copper"),
        _p("Diver-stage", H.dive_stage, _WOOD, 1, (H.DV_H, "Titan Gray"), "skid brown, the stage and hoses gray")],
       "44.99", "HO Scale Deep Sea Diving Load | Copper Helmets, Diving Bell and Recompression Chamber | Harbor Flatcar Load | 1:87",
       ["diving helmet", "deep sea diver", "diving bell", "harbor scene", "nautical model", "salvage diver", "shipwreck",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Deep Sea Diving Bell Copper Helmets Chamber Salvage Flatcar Load 1:87",
            car="a 40 ft flatcar, or a harbor scene", era="Transition / Modern (1930s-present)", colors="Yellow, Silver, Copper, Gray, Brown", ship=6.0, pack=1.50),
       base_note="Everything prints upright on its skid or pallet.",
       assembly=["Glue the diving sphere at one end of the car, then the chamber, the helmets and the diver's stage."]),
    _L("bandmill", "Sawmill Band Mill Load", 1,
       "The head saw for a big mill, on a 40 ft flatcar. The band mill stands on its skid with the saw running over two "
       "spoked wheels, the cast column between them, the strain lever and its weights, the saw guides, the drive pulley and "
       "the sawyer's levers. With it go two stacks of big circular saws, eight in all with every tooth cut, and three band "
       "saws coiled for the trip beside the filer's block." + _NOTE,
       [_p("Band-mill", W.band_mill, _WOOD, 1, (W.SW_H, "Green"), "skid brown, the mill green"),
        _p("Circular-saw-stacks-8-saws", W.saw_pallet, _WOOD, 1, (W.SW_H, "Silver"), "skid brown, the saws silver"),
        _p("Coiled-band-saws-3-saws", W.band_pallet, _WOOD, 1, (W.SW_H, "Silver"), "pallet brown, the saws silver")],
       "39.99", "HO Scale Sawmill Band Mill with Circular Saws and Coiled Band Saws | Logging Scene or Flatcar Load | 1:87",
       ["sawmill machinery", "band mill", "sawmill model", "logging railroad", "saw blades", "lumber mill", "logging scene",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Sawmill Band Mill Circular Saw Blades Band Saws Logging Flatcar Load",
            car="a 40 ft flatcar, or a sawmill interior", era="Steam / Transition (1890s-1960s)", colors="Green, Silver, Brown", ship=6.0, pack=1.50),
       process=_CROSS,
       base_note="Everything prints upright or flat on its skid.",
       assembly=["Glue the band mill at one end of the car, then the circular saws and the coiled band saws; or stand them in a sawmill."]),
    _L("logcarriage", "Log Carriage and Edger Load", 1,
       "The rest of the sawmill, on a 50 ft flatcar. The log carriage on its wheels and track, with three head blocks, "
       "their knees and dogs, the setworks and the setter's levers; the gang edger with its ribbed feed rolls, press rolls, "
       "saw hood and roller tables; and the long steam feed cylinder that shoots the carriage past the saw, with its valve "
       "and piston rod." + _NOTE,
       [_p("Log-carriage", W.log_carriage, _WOOD, 1, (W.SW_H, "Dark Red"), "skid brown, the carriage red"),
        _p("Gang-edger", W.edger, _WOOD, 1, (W.SW_H, "Mistletoe Green"), "skid brown, the edger green"),
        _p("Steam-feed", W.feed_cylinder, _WOOD, 1, (W.SW_H, "Titan Gray"), "skid brown, the cylinder gray")],
       "39.99", "HO Scale Sawmill Log Carriage, Gang Edger and Steam Feed | Sawmill Interior or Flatcar Load | Printed in Color | 1:87",
       ["sawmill machinery", "log carriage", "sawmill model", "sawmill interior", "logging railroad", "lumber mill", "gang edger",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Sawmill Log Carriage Gang Edger Steam Feed Logging Flatcar Load 1:87",
            car="a 50 ft flatcar, or a sawmill interior", era="Steam / Transition (1890s-1960s)", colors="Red, Green, Gray, Brown", ship=6.5, pack=1.75),
       process=_CROSS,
       base_note="Everything prints upright on its skid.",
       assembly=["Glue the log carriage at one end of the car, then the edger and the steam feed; or set them out behind the band mill."]),
    _L("donkey", "Steam Donkey Load", 1,
       "A logging show on a 40 ft flatcar, or set down in the woods. The steam donkey sits on its sled of two big "
       "adzed logs with their noses turned up: the riveted upright boiler with its fire door, gauges and spark arrester, "
       "the two-drum winch with its gears and friction levers, a steam cylinder on each side and the water tank. A pallet "
       "carries the rigging, a spool of main line, three high-lead blocks and a coil of chokers, and there is cordwood "
       "for the fire." + _NOTE,
       [_p("Steam-donkey", W.donkey, "Caramel", 1, (W.SD_Z, "Titan Gray"), "the log sled wood, the engine gray"),
        _p("Rigging-pallet", W.rigging_pallet, _WOOD, 1, (W.SW_H, "Titan Gray"), "pallet brown, the rigging gray"),
        _p("Cordwood", W.cordwood_pallet, _WOOD, 1, (W.SW_H, "Caramel"), "skid brown, the cordwood wood")],
       "39.99", "HO Scale Steam Donkey Logging Engine on Log Sled with Rigging and Cordwood | Logging Scene or Flatcar Load | 1:87",
       ["steam donkey", "logging railroad", "logging scene", "donkey engine", "logging model", "lumber camp", "steam winch",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Steam Donkey Engine Log Sled Rigging Cordwood Logging Flatcar Load 1:87",
            car="a 40 ft flatcar, or a logging scene", era="Steam / Transition (1880s-1950s)", colors="Wood, Gray, Brown", ship=6.0, pack=1.50),
       base_note="The donkey prints upright on its sled, the rest on their pallets.",
       assembly=["Glue the donkey at one end of the car, then the rigging and the cordwood; or set them down at a landing in the woods."]),
    _L("telescope", "Observatory Telescope Load", 1,
       "A great telescope on its way up the mountain, on a 50 ft flatcar. The riveted, tapering tube of the refractor lies "
       "in its cradles, with the capped lens cell at one end, the focusing wheels and eyepiece at the other and two finder "
       "telescopes along the top. Its iron pier follows with the polar axis set over at 45 degrees, the driving wheel, "
       "clock and counterweights; and on a padded crib a glass mirror blank for the next one, its ribbed back up." + _NOTE,
       [_p("Telescope-tube", E.refractor_tube, _WOOD, 1, (E.TE_H, "Light Gray"), "skid brown, the tube light gray"),
        _p("Telescope-mount", E.telescope_mount, _WOOD, 1, (E.TE_H, "Marine Blue"), "skid brown, the mount blue"),
        _p("Mirror-blank", E.mirror_blank, _WOOD, 1, (E.TE_H, "Turquoise"), "crib brown, the glass turquoise")],
       "44.99", "HO Scale Observatory Telescope Load with Mount and Glass Mirror Blank | Astronomy Flatcar Load | 1:87",
       ["telescope model", "observatory", "astronomy gift", "refractor telescope", "science model", "mirror blank", "space lover",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Observatory Telescope Mount Mirror Blank Astronomy Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Any (steam to modern)", colors="Light Gray, Blue, Turquoise, Brown", ship=6.5, pack=1.75),
       base_note="Everything prints upright or flat on its skid.",
       assembly=["Glue the telescope tube at one end of the car, then the mount and the mirror blank."]),
    _L("radar", "Radar Station Load", 1,
       "An early radar station on a 50 ft flatcar. The tracking dish lies face up with its feed horn on the post and the "
       "ribs of its back frame below; its mount follows, with the azimuth ring gear, yoke arms and elevation arc; the big "
       "orange search antenna stands on its cradle, a curved sail of close slats with the truss behind; and the "
       "operators' room comes last, three scope consoles and two racks of receivers." + _NOTE,
       [_p("Radar-dish", E.radar_dish, _WOOD, 1, (E.RD_H, "Ivory White"), "skid brown, the dish ivory"),
        _p("Radar-mount", E.radar_mount, _WOOD, 1, (E.RD_H, "Light Gray"), "skid brown, the mount light gray"),
        _p("Search-antenna", E.search_antenna, _WOOD, 1, (E.RD_H, "Pumpkin Orange"), "skid brown, the antenna orange"),
        _p("Scope-consoles", E.scope_consoles, _WOOD, 1, (E.RD_H, "Mistletoe Green"), "skid brown, the consoles green")],
       "44.99", "HO Scale Radar Dish, Search Antenna and Scope Consoles Load | Cold War Era Flatcar Load | Printed in Color | 1:87",
       ["radar dish", "radar antenna", "cold war model", "radar station", "science model", "air traffic", "airport model",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Radar Dish Search Antenna Mount Scope Consoles Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Transition / Modern (1940s-present)", colors="Ivory, Gray, Orange, Green, Brown", ship=6.5, pack=1.75),
       base_note="Everything prints upright on its skid.",
       assembly=["Glue the dish and its mount at one end of the car, then the search antenna and the consoles."]),
    _L("cyclotron", "Cyclotron Load", 1,
       "An atom smasher for the university, on a 50 ft flatcar. The cyclotron's big blue magnet stands on its skid, a "
       "laminated yoke round two poles with their banded coils, the vacuum tank between them, the dee stems at the front, "
       "the target port behind, a ladder up one end. Three red quadrupole magnets follow on their girder, lined up on the "
       "beam pipe; and then the control room, a sloping desk of meters and switches, its stool and four tall racks of "
       "dials and scopes." + _NOTE,
       [_p("Cyclotron-magnet", E.cyclotron_magnet, _WOOD, 1, (E.CY_H, "Cobalt Blue"), "skid brown, the magnet blue"),
        _p("Beam-magnets-set-of-3", E.beam_magnets, _WOOD, 1, (E.CY_H, "Red"), "skid brown, the magnets red"),
        _p("Control-desk", E.control_desk, _WOOD, 1, (E.CY_H, "Gray"), "skid brown, the desk and racks gray")],
       "44.99", "HO Scale Cyclotron Particle Accelerator Magnet Load with Control Room | Physics Lab Flatcar Load | 1:87",
       ["cyclotron", "physics gift", "particle accelerator", "science model", "atomic age", "physics lab", "atom smasher",
        "flatcar load", "ho scale load"] + _TAIL,
       dict(ebay="HO Scale Cyclotron Magnet Particle Accelerator Atomic Age Flatcar Load 1:87",
            car="a 50 ft flatcar", era="Transition / Modern (1930s-present)", colors="Blue, Red, Gray, Brown", ship=6.5, pack=1.75),
       base_note="Everything prints upright on its skid.",
       assembly=["Glue the magnet at one end of the car, then the beam magnets and the control room."]),
])
