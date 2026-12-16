# Farm, grain and brewery batch (flatcar loads) and the second series of scenery packs

December 2026. The suite had 112 flatcar loads and 12 scenery packs, and the last 53 loads were all made for
the H2C's 0.2 mm nozzle. These two batches fill the gaps: the farm and grain belt had only the 1920s
steel-wheel tractors, and scenery was thin next to the loads. Everything here is for the 0.4 mm nozzle at
0.20 mm layers, so it prints on the P2S, the P1S and the H2C, and it gets a P2S Bambu project.

The corn head and brewery fermenters were on the "ideas for later" list in LOADS_BATCH3.md.

## Batch 1: farm, grain and brewery loads (hoarch/flatloads5.py, hoarch/loads5.py)

| # | Load | What it is | Car | Price | Status |
|---|------|------------|-----|-------|--------|
| 1 | Round Hay Bale Load | 12 round bales on end, 8 net-wrapped, 4 in white film; double as field scenery | 40 ft flat | $15.99 | v1.0 (`hay`) |
| 2 | Corn Head Load | Two 8-row corn heads (combine headers), red and green, on timber blocking | 53 ft flat | $21.99 | v1.0 (`cornhead`) |
| 3 | Grain Bin Kit Load | 6 wall-sheet bundles, 2 roof-panel bundles, a stiffener bundle, a hardware crate | 53 ft bulkhead flat | $17.99 | v1.0 (`binkit`) |
| 4 | Brewery Fermenter Load | 10 ft cylindroconical fermenter in two halves, on two timber cradles | 53 ft flat | $19.99 | v1.0 (`fermenter`) |

The bin kit's bundles print upside down, like the lumber bundles, so none stands on thin skids (the
strength audit flagged them on their skids). The fermenter is 10 ft across, the widest that clears.

## Batch 2: scenery packs, second series (hoarch/packparts2.py, registered in hoarch/packs.py)

| # | Pack | What's in it | Price | Status |
|---|------|--------------|-------|--------|
| 1 | Hay and Feed | 6 round bales, 2 square-bale stacks, 2 stock tanks, 2 feed bunks, 2 ring feeders | $13.99 | v1.0 (`hayfeed`) |
| 2 | Lineside Signal Details | Relay house, 2 relay-case pairs with battery boxes, 2 switch-heater propane tanks | $12.99 | v1.0 (`lineside`) |
| 3 | Vintage Gas Station Details | 2 pump islands (red pumps, blue pumps), oil rack, ice chest, 2 tyre stacks | $13.99 | v1.0 (`gasstation`) |

## Not test-printed
Checked with tools/strength_audit.py and tools/floatcheck.py (no flags, no floating regions). Print one of
each before listing.

## Ideas for later
Diesel locomotive trucks, traction motors, couplers and draft gear, boxcar doors, airliner fuselage sections,
drill pipe, center-pivot irrigation spans, anhydrous nurse tanks; scenery: grade crossing (crossbucks need
the 0.2 nozzle for their lettering), loading-dock carts, junkyard.
