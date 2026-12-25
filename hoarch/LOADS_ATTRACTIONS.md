# Attractions flatcar loads (12 planned), for the 0.2 mm nozzle: museum, holiday, resort and zoo, lineside

The owner, December 2026, after the showpiece batch and the city buildings: "Start the pilots". Same standard as the
batches before it (LOADS_SHOWPIECE.md): the 0.2 mm nozzle at 0.10 mm layers, pieces in their colours with at most one
change each, no supports, no weak connections, no floating regions, H2C projects, original designs and generic
hardware only (no museum's, maker's, show's, resort's or railroad's marks). Parts, no whole vehicles.

Why these four lines: none of the 159 loads before them touches any of the four, and the first three reach buyers
outside the hobby (dinosaur, Christmas and ski gifts). A quick search (December 2026, asking prices only) found no HO
flatcar load of a museum skeleton, nutcrackers or ski lift parts. The nearest things: a Christmas flatcar with a tree
load at $32.99 (sold out), an HO gondola with lighted trees at $39.95, and complete working HO chairlift kits from about
$75-90 up to $484. Finding no competition is not the same as finding buyers: list one load from each line first. The
Christmas load sells from about September; list it by then.

The geometry is in `hoarch/flatloads9.py` (museum), `flatloads9b.py` (holiday) and `flatloads9c.py` (mountain resort);
the pack entries are in `hoarch/loads9.py`.

| # | Line | Load | What is in one sale | Car | Status |
|---|------|------|---------------------|-----|--------|
| 1 | Museum | T. Rex Skeleton Load | The skull, the ribs and hips on their mounting frame, both hind legs, a skid of tail, neck, arms and a plaster field jacket. | 50 ft flat | v1.0 (`museum`) |
| 2 | Museum | Town Monument and Fountain Load | A bronze statue off its pedestal, the pedestal, a tiered fountain's basins. | 40 ft flat | idea |
| 3 | Museum | Egyptian Gallery Load | A sphinx, an obelisk, a sarcophagus and crated treasures. | 50 ft flat | idea |
| 4 | Holiday | Giant Nutcrackers and Christmas Load | A soldier and a king, a sleigh, two giant ornaments, an easel with the tree's star and a wreath. | 40 ft flat | v1.0 (`christmas`) |
| 5 | Holiday | Toy Workshop Load | Toy machinery, a rocking horse, a doll's house, stacked presents. | 40 ft flat | idea |
| 6 | Holiday | Halloween Load | A giant jack-o'-lantern, a coffin and gate, a cauldron, a haunted-house organ. | 40 ft flat | idea |
| 7 | Resort and zoo | Ski Lift and Gondola Load | Two gondola cabins, the bullwheel in its cradle, four quad chairs, two sheave trains. | 50 ft flat | v1.0 (`skilift`) |
| 8 | Resort and zoo | Zoo Animal Load | Animals in open-barred travelling crates. | 50 ft flat | idea |
| 9 | Resort and zoo | Farm Windmill Load | A water-pumping windmill's wheel, tail, tower sections and tank. | 40 ft flat | idea |
| 10 | Lineside | Signals and Crossing Gates Load | Signal heads and masts, crossing gates, bells, relay cases. | 50 ft flat | idea |
| 11 | Lineside | Interlocking Tower Load | A lever frame, its locking bed, a model board, rodding and cranks. | 40 ft flat | idea |
| 12 | Lineside | Water Column and Turntable Load | A water column, a turntable's centre bearing and end trucks, a sand tower's parts. | 50 ft flat | idea |

What assembles, in the first three:

- each nutcracker's head drops on a peg at the collar (a flat joint as wide as the collar round it);
- the star and the wreath print on their flat backs and glue to the easel, standing on its ledges;
- each gondola's roof sits over two pegs on its cabin, so the cabin is coloured, then black glass, then coloured again
  with only one change in each piece, and both cabins drop into seats in one skid;
- the bullwheel prints flat and stands in a slot cut to its rim.

How the rest prints whole:

- the backbone, ribs and hips stand on the steel frame a museum would mount them on: posts under the hips, a rail under
  the rib ends, a web of arches under the spine, every rib footed on the rail;
- the legs, tail, neck and arms lie half sunk in their skid's bearers and are strapped across;
- the nutcrackers' arms are fused down their sides, and the sabre and sceptre stand on the plinth and join the hand;
- the ornaments sit in cradle rings up to their 45 degree line;
- the chairs' hanger frames rise at 45 degrees to the grip.
