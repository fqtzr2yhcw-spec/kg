# Attractions flatcar loads (12 planned), for the 0.2 mm nozzle: museum, holiday, resort and zoo, lineside

**The last batch of its kind.** The owner, December 2026, on seeing it: "i dont really like these loads... there not
realistic. finish them. but in the future lets focus on realistic loads." The batch was finished as planned; new loads
start from real shipments (the rule is in `CLAUDE.md`).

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

The geometry is in `hoarch/flatloads9.py` (T. rex), `flatloads9b.py` (nutcrackers), `flatloads9c.py` (ski lift),
`flatloads9d.py` (monument, Egypt), `flatloads9e.py` (toys, Halloween), `flatloads9f.py` (zoo, windmill) and
`flatloads9g.py` (signals, interlocking, turntable); the pack entries are in `hoarch/loads9.py`.

| # | Line | Load | What is in one sale | Car | Status |
|---|------|------|---------------------|-----|--------|
| 1 | Museum | T. Rex Skeleton Load | The skull, the ribs and hips on their mounting frame, both hind legs, a skid of tail, neck, arms and a plaster field jacket. | 50 ft flat | v1.0 (`museum`) |
| 2 | Museum | Town Monument and Fountain Load | A bronze rider beside his granite pedestal, a park fountain (pool and tiers), two stone lions. | 40 ft flat | v1.0 (`monument`) |
| 3 | Museum | Egyptian Gallery Load | A sphinx, a gilded mummy case, four lidded jars, an obelisk on its cradle, a shrine with a black jackal. | 50 ft flat | v1.0 (`egypt`) |
| 4 | Holiday | Giant Nutcrackers and Christmas Load | A soldier and a king, a sleigh, two giant ornaments, an easel with the tree's star and a wreath. | 40 ft flat | v1.0 (`christmas`) |
| 5 | Holiday | Toy Workshop Load | A teddy bear, a jack-in-the-box, a rocking horse, alphabet blocks, a dollhouse, a tin robot. | 50 ft flat | v1.0 (`toys`) |
| 6 | Holiday | Halloween Load | A jack-o'-lantern with a black cat, a cauldron, a haunted house, an open coffin with its skeleton, cemetery gates. | 50 ft flat | v1.0 (`halloween`) |
| 7 | Resort and zoo | Ski Lift and Gondola Load | Two gondola cabins, the bullwheel in its cradle, four quad chairs, two sheave trains. | 50 ft flat | v1.0 (`skilift`) |
| 8 | Resort and zoo | Zoo Animal Load | A giraffe and an elephant in crates, a hippo in its tank, a polar bear in a cage, a crocodile. | 50 ft flat | v1.0 (`zoo`) |
| 9 | Resort and zoo | Farm Windmill Load | The wind wheel in its rack, two tower sections, the head and tail, the pump and pipe, a stock tank. | 40 ft flat | v1.0 (`windmill`) |
| 10 | Lineside | Signals and Crossing Gates Load | Four signal heads, two gate machines, three gate arms, two relay cases, a wig-wag, a rack with two round signs. | 50 ft flat | v1.0 (`signals`) |
| 11 | Lineside | Interlocking Tower Load | A twelve-lever machine, the control desk and track model board, the locking bed, rodding and cranks, the operator's desk. | 40 ft flat | v1.0 (`interlocking`) |
| 12 | Lineside | Water Column and Turntable Load | A water column, a turntable's centre bearing, operator's cab, two end trucks and ring rail. | 50 ft flat | v1.0 (`turntable`) |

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

What assembles, in the other nine:

- the fountain's tiers print on a paper-thin foot that snaps off, and their peg glues into the pool's socket;
- the bronze and its pedestal glue into shallow seats in one skid, or the bronze goes on the pedestal for a town scene;
- the skeleton lies in the open coffin, and the iron gates stand in slots between the stone posts;
- the polar bear's bed of straw glues to the cage floor and the roof fits over the cage's top rail;
- the wind wheel prints flat and stands on edge in its rack; the round signs lean on theirs; the track model board stands in
  a slot in the control desk;
- the Egyptian, toy and turntable loads have nothing to put together.

Found by the audits before release: the tin robot stood on 92 mm2 of feet 38 mm tall (he now stands on a toy drum), the
fountain's stem and the upper tower's legs were too thin at the foot, and the lever machine's quadrants had been drawn
clockwise and were missing.
