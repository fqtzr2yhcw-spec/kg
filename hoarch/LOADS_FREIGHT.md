# Railroad freight flatcar loads (12), for the 0.2 mm nozzle

The owner, December 2026, asked which realistic batch comes next: "More railroad freight". These are the things a railroad hauls for
itself, for its car and locomotive shops, and for the plants on its line. Same rules as `LOADS_HEAVY.md`: every load starts from a real
shipment and published sizes where they could be found, is blocked and tied down the way it ships, and has no maker's name, railroad or
mark. 0.2 mm nozzle, 0.10 mm layers, one colour change a piece at most, no supports, no weak connections, H2C projects. Parts, no
whole vehicles.

Checked against all 208 packs so nothing repeats: `wheelsets`, `castings`, `couplers`, `airbrake`, `trucks`, `turnout`, `signals`, `turntable` and `rail`
already cover those parts.

The geometry is in `hoarch/flatloads11.py` (rotary snowplow), `flatloads11b.py` (locomotive cab) and `flatloads11c.py` (car retarder); the pack
entries are in `hoarch/loads11.py`.

| # | Load | What is in one sale | Car | Status |
|---|------|---------------------|-----|--------|
| 1 | Rotary Snowplow Wheel Load | The 10 ft cutting wheel face up under chains, its hood standing in timber braces, the shaft in its bearings, spare scoops, bevel gears, knives. | 50 ft flat | v1.0 (`rotary`) |
| 2 | Locomotive Cab Load | A road diesel's wide nose and cab with dark glass and roof gear, a snowplow pilot, the fuel tank under chains, seats and control stand, hood doors. | 60 ft flat | v1.0 (`loccab`) |
| 3 | Car Retarder Load | Two hump yard retarder panels under chains, air receivers, valve cabinets, hose and spare shoes. | 50 ft flat | v1.0 (`retarder`) |
| 4 | Boxcar End and Door Load | Pressed steel car ends nested in stacks, sliding doors with their corrugations, roof panels and running boards. | 50 ft flat | planned (`boxends`) |
| 5 | Truck Frame Load | Truck chassis frames stacked flat and nested, with their crossmembers and spring hangers, between stakes. | 50 ft flat | planned (`frames`) |
| 6 | Tank Car Tank Load | A new tank with its dished heads, manway and valve housing in cradles, the stub sills, a skid of fittings. | 60 ft flat | planned (`tankshell`) |
| 7 | New Car Wheel Load | Wheels from the foundry standing in chocked rows, bare axles in racks, cartons of roller bearings. | 50 ft flat | planned (`newwheels`) |
| 8 | Catenary Load | Steel masts, bracket arms with their insulators, balance weights, reels of contact wire. | 60 ft flat | planned (`catenary`) |
| 9 | Track Tamper Workhead Load | Tamping units with their tools, a ballast regulator's plow and broom, spare tools in crates. Parts, not the machine. | 50 ft flat | planned (`tamper`) |
| 10 | Water Main Load | Bell-end iron pipe in bundles, hydrants, gate valves and fittings on pallets. | 50 ft flat | planned (`watermain`) |
| 11 | Wreck Cleanup Load | What the wrecking crew sends home: a crushed car end, bent rail, trucks and wheels off their centers, couplers, chained down any way it fits. | 50 ft flat | planned (`wreck`) |
| 12 | Airliner Fuselage Load | A green narrow-body fuselage in its shipping fixtures, whole, riding over two cars. The showpiece of the batch, priced above the others. | two flats | planned (`fuselage`) |

What the sizes and shipments rest on (searched December 2026):

- **Rotary snowplow.** Two sources give a 10 ft wheel for the older plows and 12 ft for the newest. This is a 10 ft one. Ten cone scoops with hinged
  knives follow the common pattern. The hood, shaft and gears are estimates. No photograph of a wheel riding on a flatcar was found.
- **Locomotive cab.** The wide nose is a crash-rated structure of plate, with a door in it, on a cab about 10 ft wide. The rest is drawn by eye
  to a modern road engine's proportions. No dimensioned drawing was found, and no published account of a cab shipped by flatcar.
- **Car retarder.** Electro-pneumatic retarders are built up from sections, with levers either side of each rail closed by air cylinders. The 18 ft
  panel and its cylinder spacing are estimates.
- **Truck frames.** Documented: from the late 1950s railroads carried automobile and truck frames stacked flat on dedicated flatcars.
- **Fuselage.** Documented: narrow-body fuselages have gone by rail from Wichita to Renton since 1967, one to a load over two cars, in a green
  protective coat. The frames are 20 in apart.
- **Boxcar ends and doors.** 6, 7 and 8 ft door openings were usual, and the pressed ends came from specialist suppliers.
- **Tank car tank.** One builder lists a 30,600 gallon tank at 10 ft 8 in outside diameter.
- **New wheels, catenary, tamper, water main.** How these are blocked on a flatcar was not found; look again before drawing each one.

How the pilots print and go together:

- The **plow wheel** prints face up. Every scoop is a tapered shell on a 45 degree keel that runs down to the back disc, and the vane under it carries
  its inner end. The **hood** prints on its back, so the drum and the flare go up at 45 degrees or steeper.
- The **cab** prints on its roof, open at the bottom, with its rails sloping the right way for that; a black box drops in as the glass. The
  **nose** prints upright on its timbers, and the two glue face to face.
- The **retarder panel** prints as it rides: ties brown, everything above them steel.

Found by the checks before release: the scoops' bottoms coming out below the back disc; a drip rail starting in the air; the cab
timbers a hair taller than their colour change; chains cutting into the wheel's skid and the fuel tank's sight glasses.

None of these has been test printed yet.
