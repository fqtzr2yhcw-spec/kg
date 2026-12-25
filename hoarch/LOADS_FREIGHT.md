# Railroad freight flatcar loads (12), for the 0.2 mm nozzle

The owner, December 2026, asked which realistic batch comes next: "More railroad freight". These are the things a railroad hauls for
itself, for its car and locomotive shops, and for the plants on its line. Same rules as `LOADS_HEAVY.md`: every load starts from a real
shipment and published sizes where they could be found, is blocked and tied down the way it ships, and has no maker's name, railroad or
mark. 0.2 mm nozzle, 0.10 mm layers, one colour change a piece at most, no supports, no weak connections, H2C projects. Parts, no
whole vehicles.

Checked against all 208 packs so nothing repeats: `wheelsets`, `castings`, `couplers`, `airbrake`, `trucks`, `turnout`, `signals`, `turntable` and `rail`
already cover those parts.

The geometry is in `hoarch/flatloads11.py` (rotary snowplow), `flatloads11b.py` (locomotive cab), `flatloads11c.py` (car retarder), `11d` (boxcar
ends, truck frames), `11e` (tank, wheels), `11f` (catenary, tamper), `11g` (water main, wreck) and `11h` (fuselage); the pack entries are in `hoarch/loads11.py`.

| # | Load | What is in one sale | Car | Status |
|---|------|---------------------|-----|--------|
| 1 | Rotary Snowplow Wheel Load | The 10 ft cutting wheel face up under chains, its hood standing in timber braces, the shaft in its bearings, spare scoops, bevel gears, knives. | 50 ft flat | v1.0 (`rotary`) |
| 2 | Locomotive Cab Load | A road diesel's wide nose and cab with dark glass and roof gear, a snowplow pilot, the fuel tank under chains, seats and control stand, hood doors. | 60 ft flat | v1.0 (`loccab`) |
| 3 | Car Retarder Load | Two hump yard retarder panels under chains, air receivers, valve cabinets, hose and spare shoes. | 50 ft flat | v1.1 (`retarder`) |
| 4 | Boxcar End and Door Load | Two stacks of ten pressed car ends under chains, six sliding doors leaning on an A frame, roof panels, running boards and hand brakes. | 50 ft flat | v1.0 (`boxends`) |
| 5 | Truck Frame Load | Two stations of truck frames, three stacks of five in each, under hold-down stanchions; a skid of rear axle housings. | 50 ft flat | v1.0 (`frames`) |
| 6 | Tank Car Tank Load | A 41 ft tank in red primer with its manway, valve housing and steam coils, on two cradles under straps; two stub sills; platforms, railings, ladders and valves. | 60 ft flat | v1.0 (`tankshell`) |
| 7 | New Car Wheel Load | Two racks of 72 new wheels standing on edge, 24 more flat in stacks, 21 bare axles, cartons of roller bearings. | 50 ft flat | v1.0 (`newwheels`) |
| 8 | Catenary Load | A pile of tapered steel masts under three chains, three reels of contact wire in a cradle, bracket arms with insulators, balance weights. | 60 ft flat | v1.0 (`catenary`) |
| 9 | Track Tamper Workhead Load | Two pairs of tamping units, rail clamps, the ballast plow and broom, a power pack, spare tines. Parts, not the machine. | 50 ft flat | v1.0 (`tamper`) |
| 10 | Water Main Load | Two stacks of eighteen 18 ft bell-end pipes between stakes, fifteen hydrant heads, ten gate valves with bends and tees. | 50 ft flat | v1.0 (`watermain`) |
| 11 | Wreck Cleanup Load | A boxcar's side cut into panels and chained down, its stove-in end, broken trucks, seven kinked rails, a scrap tub. | 60 ft flat | v1.0 (`wreck`) |
| 12 | Airliner Fuselage Load | A 100 ft green narrow-body fuselage in two shipping fixtures, its tail out over the next car. For the 0.4 mm nozzle; priced above the others. | 89 ft flat and any second flat | v1.0 (`fuselage`) |

What the sizes and shipments rest on (searched December 2026):

- **Rotary snowplow.** Two sources give a 10 ft wheel for the older plows and 12 ft for the newest. This is a 10 ft one. Ten cone scoops with hinged
  knives follow the common pattern. The hood, shaft and gears are estimates. No photograph of a wheel riding on a flatcar was found.
- **Locomotive cab.** The wide nose is a crash-rated structure of plate, with a door in it, on a cab about 10 ft wide. The rest is drawn by eye
  to a modern road engine's proportions. No dimensioned drawing was found, and no published account of a cab shipped by flatcar.
- **Car retarder.** Electro-pneumatic retarders are built up from sections, with levers either side of each rail closed by air cylinders. The 18 ft
  panel and its cylinder spacing are estimates.
- **Truck frames.** Documented: they ship in stations, separated by spacers, on flatcars fitted with cushioned stanchions (a Railway
  Association of Canada loading rule). The frames' shapes and lengths are drawn by eye.
- **Fuselage.** Documented: narrow-body fuselages have gone by rail from Wichita to Renton since 1967, one to a load, in a green
  protective coat. The longest is about 138 ft; this is a 100 ft one, 12 ft 4 in wide. Skin joints, doors and fixtures are drawn by eye.
- **Boxcar ends and doors.** 6, 7 and 8 ft door openings were usual, and the pressed ends came from specialist suppliers. How they were
  stacked is an estimate.
- **Tank car tank.** One builder lists a tank 9 ft 10 3/4 in outside and 53 ft 5 in long for 29,000 gallons. This one is 41 ft long, an
  older and smaller car. No account of a bare tank shipped by flatcar was found.
- **New wheels.** Mounted wheelsets ride in racks two rows high, blocked against rolling. Bare wheels on edge in slotted timber are an
  estimate from that.
- **Tamper.** Tamping units carry 8 or 16 tines, squeezed by cylinders and shaken from an eccentric shaft. No dimensions were found.
- **Water main.** Bell pipe rides on spacers with the bells turned about (a road loading rule, 49 CFR 393.124). The rest is an estimate.
- **Catenary, wreck.** No source for the loading was found; drawn by eye.

How they print and go together:

- The **plow wheel** prints face up. Every scoop is a tapered shell on a 45 degree keel that runs down to the back disc, and the vane under it carries
  its inner end. The **hood** prints on its back, so the drum and the flare go up at 45 degrees or steeper.
- The **cab** prints on its roof, open at the bottom, with its rails sloping the right way for that; a black box drops in as the glass. The
  **nose** prints upright on its timbers, and the two glue face to face.
- The **retarder panel** prints as it rides: ties brown, everything above them steel.

- The **fuselage** prints as four hollow rings standing on their joints, 43 mm across, with a lip inside each joint: a broad foot on the
  plate and a broad face to glue. A ring slips inside every joint and lines the windows up. Black strips and a black ring sit behind the
  windows. It is the one load of the twelve for the 0.4 mm nozzle at 0.20 mm.
- The **wreck's** panels lie flat, one on another; the raised ends are packed from below, set back at 45 degrees.
- **Chains round a full-width stack** use `square_chain` (`flatloads10.py`): straight up both sides, clear of the load.

Found by the checks before release: the scoops' bottoms coming out below the back disc; a drip rail starting in the air; the cab
timbers a hair taller than their colour change; chains cutting into the wheel's skid and the fuel tank's sight glasses. In the other nine: chains
cutting into the car ends and the masts, a saddle under the wing's flange, sealed pockets in the mast pile, the lowest wheel of a stack
starting in the air. The retarder's chains had the same fault and had slipped past `tools/scenecheck.py`, because they reached 0.02 mm
into the deck and it skipped anything below the deck; it no longer does, and every other load was swept for it (v1.1 has new chains).

None of these has been test printed yet.
