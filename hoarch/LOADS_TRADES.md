# Trades flatcar loads (12), for the 0.2 mm nozzle: brewery and distillery, Main Street, mining

The owner, December 2026, after the works batch: "these are fantastic!" and "lets keep going. I like how this is
going!" Same standard as the batches before it (LOADS_RAILSHOP.md, LOADS_WORKS.md): the 0.2 mm nozzle at 0.10 mm
layers, pieces in their colours with at most one change each, no supports, no weak connections, no floating
regions, H2C projects, generic hardware only (no maker's, brand or bank's marks). Parts and machines, no whole
vehicles.

Why these three lines: none of the 135 loads so far touches them, and each one sells a second time as a scene (a
still house, a bank, a mine). A quick search (December 2026) found no HO loads of stills, vault doors, bells or
presses at all, and for mining only a printed HO mine head at $19.99 and a stamp mill at $50 in On30. Finding no
competition is not the same as finding buyers: list one load from each line first. Farm implements were looked at
and left out: several makers already sell them in HO at $11-24.

The geometry is in `hoarch/flatloads7.py` (the pilots, one from each line), `flatloads7b.py` (brewery and
distillery), `flatloads7c.py` (Main Street) and `flatloads7d.py` (mining); the pack entries are in
`hoarch/loads7.py`. The owner saw the plan and the pilots and said "ok lets goooo" (December 2026).

| # | Line | Load | What is in one sale | Car | Status |
|---|------|------|---------------------|-----|--------|
| 1 | Brewery and distillery | Copper Pot Still Load | A wash still and a spirit still, a pallet with the copper worm, two condensers and the lyne arms, a pallet of still house brass with the spirit safe. | 40 ft flat | v1.0 (`stills`) |
| 2 | Brewery and distillery | Brewhouse Kettle Load | A domed copper brew kettle, an open mash tun with its rakes, a pallet with the lauter grant, hop back and wort pump, a pallet of malt sacks. | 40 ft flat | v1.1 (`brewhouse`) |
| 3 | Brewery and distillery | Column Still Load | A column still in four sections with sixteen trays of sight glasses, the doubler with its onion helmet, two spirit tanks with a pump and control panel, two pallets of four oak barrels. | 40 ft flat | v1.0 (`columnstill`) |
| 4 | Brewery and distillery | Bottling Line Load | A bottle washer, a rotary filler with its conveyor, a crowner and a labeller on one skid, two pallets of wooden bottle cases. | 50 ft flat | v1.0 (`bottling`) |
| 5 | Main Street | Bank Vault Load | Two round vault doors on an A-frame, bolt work out on one side and pressure wheel on the other; the round doorway, two banks of deposit boxes, three iron safes. | 40 ft flat | v1.0 (`vault`) |
| 6 | Main Street | Church Bell and Tower Clock Load | The tenor bell, four smaller bells, the ringing ironwork, a tower clock movement, four dials in their rack. | 50 ft flat | v1.1 (`bells`) |
| 7 | Main Street | Newspaper Press Load | A two-tower web press unit with its folder, two line-casting typesetting machines, four rolls of newsprint. | 50 ft flat | v1.0 (`press`) |
| 8 | Main Street | Theater Pipe Organ Load | The horseshoe console, two chests of pipes, six wooden bass pipes, a pallet of drums, xylophone, chimes and the blower. | 50 ft flat | v1.0 (`organ`) |
| 9 | Mining | Steam Mine Hoist Load | A first-motion hoist with its two engines, rope drum, band brakes and depth dials; two headframe sheaves; a pallet with a two-deck cage, two ore buckets and a coil of rope. | 40 ft flat | v1.0 (`minehoist`) |
| 10 | Mining | Stamp Mill Load | Two five-stamp batteries in timber frames, two wooden bull wheels, a pallet with the ore feeder, shoes, dies, cams and tappets. | 40 ft flat | v1.0 (`stampmill`) |
| 11 | Mining | Ball Mill Load | A ball mill with its ring gear, feeder and trommel, its motor and pinion on another skid, a pallet of liners and three drums of balls. | 50 ft flat | v1.0 (`ballmill`) |
| 12 | Mining | Cone Crusher and Flotation Load | A cone crusher, a bank of four flotation cells, a shaking table. | 50 ft flat | v1.0 (`conecrusher`) |

What assembles, all of it on big flat faces:

- the vault's two doors print on their backs and glue to the sloping sides of the A-frame, each on its ledge between two chocks;
- the four clock dials do the same on their rack;
- each stamp battery's ironwork prints on its back and glues against the planks of its timber frame, between the posts.

How the rest prints whole: the stills' swan necks turn over to 45 degrees and stop; column sections, pipes, barrels, bells
and bottles stand as they are; drums, cylinders and gears lie on blocks up to their 45 degree line; pipes on the organ
chests touch their neighbours and pass through a rack board, so none stands alone.
