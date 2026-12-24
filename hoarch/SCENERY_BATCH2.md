# Scenery packs, second batch (12), for the 0.2 mm nozzle

The owner, December 2026, after the showpiece loads: "Lets me more for the scenery packs." The first twelve packs
(COLLECTION.md) are small stock at 0.2 mm layers for $11-20. These twelve take the standard the fine loads set
(the 0.2 mm nozzle at 0.10 mm layers, H2C projects) to whole scenes, for the price the loads sell at: every pack is a
place on a layout, not a bag of one thing. The rules in NOTES.md hold: pieces in their colours with at most one change
each, no supports, no weak connections, no floating regions, nothing repeated from an earlier pack, generic names only.

Why these: a quick search (December 2026, asking prices only) found an HO garden fountain kit at about $57, an HO
gazebo kit at $18, a rooftop detail kit at about CA$48 and a milk platform kit at $23-27, all of them kits to build and
paint; no HO garden statues, and no single set for a depot platform. Finding no competition is not the same as finding
buyers: list the pilots first.

| # | Key | Pack | What is in one sale | Status |
|---|-----|------|---------------------|--------|
| 1 | garden | Victorian Garden | Fountain, two statues, two lions, four flower urns, four topiaries, four fern settees, rose arbor, eight box hedges, sundial, bird bath (28) | drawn |
| 2 | depot | Old Depot Platform | Baggage wagons, trunks, milk cans, mail crane, freight scale, benches, hand trucks, poultry crates, fire buckets | pilot |
| 3 | rooftops | City Rooftops | Water tank on its tower, chimneys, skylights, stair house, ventilators, pigeon loft, cooling tower, hatches | pilot |
| 4 | station | Filling Station | Visible-bowl gas pumps, air tower, oil rack, tyre rack, drinks cooler, blank price signs | planned |
| 5 | mainstreet | Main Street Sidewalk | Post clock, hydrants, mailboxes, parking meters, newsstand, barber pole, benches, horse trough | planned |
| 6 | farmyard | Farmyard | Hand pump and trough, beehives, hen house, corn shocks, hay bales, wheelbarrow, feed bunk, windmill pump | planned |
| 7 | wharf | Fishing Wharf | Lobster trap stacks, dories, net piles, float strings, fish boxes, pilings with gulls | planned |
| 8 | smithy | Blacksmith and Wagon Yard | Forge and bellows, anvils, wagon wheels, a wagon box and running gear, hitching rail | planned |
| 9 | camp | Lakeside Camp | Two wall tents, two wedge tents, three canoes, two dock lengths, fire ring, three log seats, two picnic tables, trail sign, bear and cub, chopping block (18) | drawn |
| 10 | pumpkins | Pumpkin Patch | Four pumpkin-field strips, scarecrow, hay wagon, farm stand, three bins, three baskets, three jack-o'-lanterns on bales, four boxes of mums, four corn shocks, bales, split-rail fence, HAYRIDES sign (40) | drawn |
| 11 | backyard | Backyard | Two clothes lines, washing bench, privy, dog house, three garden beds, two wood piles, rain barrel, sandbox, barbecue, two patios with chairs and table, martin house (17) | drawn |
| 12 | jobsite | Construction Site | Portable toilets, skips, barricades, cones, mortar mixer, trench box, block stacks | planned |

Geometry: `hoarch/scenes2.py` (garden, and the helpers every pack shares), `scenes2d.py` (camp), `scenes2e.py` (pumpkins),
`scenes2f.py` (backyard),
`scenes2b.py` (depot, station, mainstreet, smithy), `scenes2c.py` (rooftops, farmyard, wharf, jobsite); the entries are in
`hoarch/packs2.py`, `packs2b.py` and `packs2c.py`. While drawing: `tools/piecetest.py` (one solid, floats, overhangs) and
`tools/piecelook.py` (close-up renders).
