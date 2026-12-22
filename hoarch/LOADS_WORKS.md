# Works flatcar loads (12), for the 0.2 mm nozzle: machine shop, aviation, shipyard

The owner, December 2026, after the railroad shop batch: "these look great. lets make some more." Same standard
as the batches before it (LOADS_BATCH3.md, LOADS_ROCKETRY.md, LOADS_RAILSHOP.md): the 0.2 mm nozzle at 0.10 mm
layers, pieces in their colours with at most one change each, no supports, no weak connections, no floating
regions, H2C projects, generic hardware only (no maker's, airline, navy or shipyard marks). Parts and machines,
no whole vehicles.

Why these three lines: the first five batches cover the railroad shop, oilfield, power, heavy industry and
rocketry. A quick look at what is on sale (December 2026) found single unpainted HO machine tools at about $32
each, flatcars with whole airplanes at $47-65 but no aircraft engine loads, and next to nothing for ship's deck
gear. Those are asking prices, not sales. The machine tools also sell a second time as machine shop interiors.

The geometry is in `hoarch/flatloads6.py` (the pilots, one from each line), `flatloads6b.py` (machine shop),
`flatloads6c.py` (aviation) and `flatloads6d.py` (shipyard); the pack entries are in `hoarch/loads6.py`. The
owner approved the three pilots and said "Build all nine" (December 2026).

| # | Line | Load | What is in one sale | Car | Status |
|---|------|------|---------------------|-----|--------|
| 1 | Machine shop | Machine Tool Load | An engine lathe, a crank shaper, a horizontal mill and a radial drill, each on its skid. | 40 ft flat | v1.0 (`machinetools`) |
| 2 | Machine shop | Locomotive Wheel Lathe Load | A double-headed wheel lathe with a 40 in wheelset between its faceplates, two turned wheelsets on a skid, a pallet of chucks, dogs and boring bars. | 40 ft flat | v1.0 (`wheellathe`) |
| 3 | Machine shop | Forging Hammer and Press Load | Two double-frame steam hammers, two gap-frame punch presses, a pallet of six dies and four forgings. | 40 ft flat | v1.0 (`forging`) |
| 4 | Machine shop | Planer and Boring Mill Load | A double-housing planer and a vertical boring mill with a gear blank on its table. | 40 ft flat | v1.0 (`planer`) |
| 5 | Aviation | Radial Aircraft Engine Load | Four eighteen-cylinder radials nose up on yellow stands, twelve propeller blades, four hubs and four spinners. | 40 ft flat | v1.0 (`radials`) |
| 6 | Aviation | Jet Engine Load | Three high-bypass engines on blue transport stands with their fans showing, a pallet of four fan cowl halves. | 50 ft flat | v1.0 (`jets`) |
| 7 | Aviation | Landing Gear Load | Four main gear legs standing on their four-wheel trucks in shipping frames, a pallet of four wheels and three brake stacks. | 40 ft flat | v1.0 (`landinggear`) |
| 8 | Aviation | Helicopter Rotor Load | Three main gearboxes with their five-blade rotor heads on orange stands, eight rotor blades on edge in a rack. | 50 ft flat | v1.0 (`helirotor`) |
| 9 | Shipyard | Ship's Windlass Load | An anchor windlass with its chain, four capstans on two pallets, a pallet of bitts, fairleads, chocks and cleats. | 40 ft flat | v1.0 (`windlass`) |
| 10 | Shipyard | Marine Diesel Load | A tug's straight-eight diesel with its flywheel and reverse gear, eight pistons on their rods, three starting-air receivers. | 40 ft flat | v1.0 (`marinediesel`) |
| 11 | Shipyard | Rudder and Shafting Load | A rudder with its stock on cribbing, two lengths of propeller shaft bedded in timber, a pallet with the thrust block, two plummer blocks and the stern tube. | 50 ft flat | v1.0 (`rudder`) |
| 12 | Shipyard | Deck Winch and Ventilator Load | Two steam cargo winches, four cowl ventilators, the bridge's brass (telegraphs, binnacle, wheel, bell, port lights), four davits with their tackle. | 40 ft flat | v1.0 (`deckwinch`) |

How they print whole: horizontal round work (shafts, tires, jet engines, chain wheels) rests in its timbers or
stand up to the 45 degree line; fins, gear teeth and pipes stay on the up-facing side wherever the underside would
start them in the air; landing gear stands on its wheels and takes its one colour change at the axles.
