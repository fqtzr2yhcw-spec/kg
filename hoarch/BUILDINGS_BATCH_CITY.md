# City and factory batch: buildings 115 to 126

Asked for: more buildings, "factories, city style buildings, business, maybe some other styles of
houses also". Status, 24 December 2026:

| Building | State |
|---|---|
| Tannenbrook (116) | released, v1.1 |
| Ellery (115), Harkness (117), Calloway (118), Aurelia (120), Halfway (121), Donnelly (122), Dockett (123), Thistledown (124) | released, v1.0 |
| Lockridge (119) | being detailed |
| Halloran (125), Windward (126) | massing only |

None has been test printed. The owner, on the brewery and the cottage: "They look amazing".
Released models may differ from the massing below: Halfway has its own crown, colours and a smaller,
furnished forecourt, and Donnelly drops a storey and becomes two houses that also sell singly.
The massing scripts are in `massing/<key>.py`; the sheets come out in `out/massing/` (not in git).

Four factories, five city and business buildings, three houses. Each starts from one real building
or a documented type, none shares a layout with another or with houses 1 to 114, and every plan
fits one 256 mm bed. All names are invented; no real company, railroad or town appears on a sign.

## The twelve

Sizes are the massing's own, in mm (width x depth, height to the highest point), docks and ground
included, the blue track, boxcar and figures left out.

| No. | Key | Name | Type | After | Plan | Height |
|---|---|---|---|---|---|---|
| 115 | `ellery` | The Ellery Mills | Textile mill over a river | [Crown and Eagle Mills](https://www.loc.gov/resource/hhh.ma0578.photos?st=list), North Uxbridge, Massachusetts, 1825, 1830 and 1851 (HABS MA-991) | 248 x 242 | 252 |
| 116 | `tannenbrook` | The Tannenbrook Brewery | Tower brewery with a stock house | [American Brewery](https://sah-archipedia.org/buildings/MD-01-BC78), Gay Street, Baltimore, 1887 ([HAER MD-25](https://www.loc.gov/item/md0151)) | 248 x 200 | 302 |
| 117 | `harkness` | The Harkness Foundry | Iron foundry with a two-tier roof | [Phoenix Iron Company foundry](https://sah-archipedia.org/buildings/PA-02-CH36), Phoenixville, Pennsylvania, 1882 ([HAER PA-493-A](https://loc.gov/pictures/item/pa3839/)) | 236 x 232 | 164 |
| 118 | `calloway` | The Calloway Machine Works | Sawtooth-roofed factory | [Kawneer factory, the Sawtooth Building](https://en.wikipedia.org/wiki/Sawtooth_Building), Berkeley, California, 1913 | 244 x 236 | 159 |
| 119 | `lockridge` | Lockridge & Vane | Corner department store | [Schlesinger & Mayer / Carson Pirie Scott store](https://sah-archipedia.org/buildings/IL-01-031-0080), Chicago, 1899-1904, by Louis Sullivan | 229 x 222 | 302 |
| 120 | `aurelia` | The Aurelia Theatre | Corner movie theatre with shops | [Tower Theatre](https://en.wikipedia.org/wiki/Tower_Theatre_(Fresno,_California)), Fresno, California, 1939, by S. Charles Lee | 249 x 248 | 247 |
| 121 | `halfway` | The Halfway Station and Cafe | Highway filling station, shop and cafe | [Tower Station and U-Drop Inn](https://www.nps.gov/places/tower-station-and-u-drop-inn-cafe.htm), Shamrock, Texas, 1936 | 250 x 206 | 199 |
| 122 | `donnelly` | The Donnelly Tenements | Pair of walk-ups over shops | New York ["Old Law" dumbbell tenements](https://en.wikipedia.org/wiki/Old_Law_Tenement), 1879-1901, from James E. Ware's prize plan | 196 x 244 | 255 |
| 123 | `dockett` | The Dockett Terminal Stores | Railroad terminal warehouse | [Terminal Warehouse Central Stores](https://daytoninmanhattan.blogspot.com/2012/09/the-goliath-1891-terminal-warehouse.html), Eleventh Avenue, New York, 1890-91 | 239 x 249 | 264 |
| 124 | `thistledown` | The Thistledown | Storybook cottage | [Spadena House](https://en.wikipedia.org/wiki/Spadena_House), Beverly Hills, California, 1921, by Harry Oliver | 247 x 205 | 150 |
| 125 | `halloran` | The Halloran | New England three-decker | [Worcester three-deckers](https://college.holycross.edu/projects/worcester/immigration/3deckers.htm), Massachusetts, about 1885-1930 | 162 x 239 | 181 |
| 126 | `windward` | The Windward | Streamline Moderne house | [Earl Butler House](https://sah-archipedia.org/buildings/IA-01-CE154), Des Moines, Iowa, 1935-37 | 251 x 183 | 168 |

## What is new about each layout

- **Ellery.** A factory with a river through the middle: two mills on the banks, gable ends to the
  front, and a third built over the water between them on two open arches, a U round the mill pool.
  Clerestory attics, a stair tower with a bell, a loading gable with a hoist, a boiler house and stack.
- **Tannenbrook.** An industry that climbs: a tall brewhouse with three towers on its roof, the malt
  tower breaking forward and rising highest, beside a lower, nearly windowless stock house with
  blind arches, a cooling house on its roof and a dock on the track. Two modules.
- **Harkness.** The section: a high nave the track runs straight into through a great arch, low
  aisles either side, clerestories between the two roofs, a ridge ventilator, and a cupola house
  standing up through one aisle with a skip incline from the yard.
- **Calloway.** The roof is the building: six saw teeth across the whole bed, glass one way and
  slopes the other, the zigzag showing on the front. A cut-corner office and a tank tower make the L.
- **Lockridge & Vane.** The round corner: two equal street fronts turned by a drum that holds the
  entrance; two floors of show windows, a grid of Chicago windows, a loggia under a slab cornice,
  and an L round a light court above the second floor.
- **Aurelia.** A corner that curves, with three heights behind it: a lobby drum under a sweeping
  marquee, one-storey shops along both streets, the big auditorium in the angle, an off-centre tower.
- **Halfway.** Cars drive under it: two canopies at right angles, one to each road, a tapering tower
  where they meet, then shop and cafe in one low range. The apron and pump islands are included.
- **Donnelly.** The plan is a dumbbell, twice: pinched by light shafts in the middle, so the flanks are
  notched and a shaft stands open between the houses. Fire escapes front and back, a busy roof.
- **Dockett.** A track goes through it, two storeys high, front to back, between inside platforms.
  Fire walls step over the roof, twelve stores each with a dock door. It stands over the layout's
  own track. The opening is 64 mm wide and 90 mm to the crown of the arch.
- **Thistledown.** Nothing is straight: ridges sag and wander, slopes swoop to the eaves, a tall thin
  front gable, a leaning witch's-hat turret in the corner, a crooked chimney, a moat with a humped bridge.
- **Halloran.** The stack: three equal flats, a three-tier round bow on one front corner, three-tier
  porches round the other, a square bay and a stair hall on the sides, porches and an open stair behind.
- **Windward.** A house like a ship: three flat decks set back one above another, a half circle of
  glass at the end, strip windows bending round corners, a round stair tower, railings everywhere.

## Walls, cornices and colours (plan)

Colours are the owner's spools (`bambu/filament_library.json`). The wall skins, friezes and trim are
ideas to be drawn new. They were checked by keyword against `COLLECTION.md`, where chain links, rope,
tassels, garlands, tulips, a brick diaper and plaster fallen away to adobe are already used; check each
one again before drawing.

| Building | Wall skin | Cornice idea | Colours |
|---|---|---|---|
| Ellery | the bank mills in split granite in long even courses, the river mill in brick with corduroy (ribbed) spandrels | a frieze of thread bobbins between granite billets | PLA Basic Light Gray and Brown, PLA Matte Ivory White, roof PLA Silk+ Titan Gray, doors PLA Matte Dark Blue |
| Tannenbrook | pressed brick with a sawtooth (dog-tooth) course every sixth row, blind arches in gauged brick; matched boards on the towers | barley ears under hop-cone drops, brackets like keg staves; a different level on each tower stage | PLA Matte Dark Red and Desert Tan, towers PLA Basic Mistletoe Green, roofs PLA Metal Iron Gray Metallic, vanes PLA Basic Gold |
| Harkness | hammer-dressed sandstone with buttresses | star-shaped anchor plates on an iron channel over a course of pouring ladles | PLA Matte Dark Brown and Latte Brown, roof Inland PLA Gray, doors PLA Matte Dark Blue, ironwork PLA Metal Iron Gray Metallic |
| Calloway | buff brick in stack-bond panels between plain piers | gear-tooth dentils and hexagon nuts | PLA Matte Caramel, sash PLA Basic Mistletoe Green, roof PLA Basic Light Gray, tank PLA Wood Black Walnut |
| Lockridge & Vane | smooth glazed terra-cotta blocks with a beaded edge round every window | original leaf-and-berry ironwork on the two lower floors, a carved soffit under the slab | PLA Matte Ivory White, ironwork PLA Basic Bronze, accents PLA Metal Iridium Gold Metallic, sides Inland PLA Bone White |
| Aurelia | smooth stucco with sunk speed lines, tile bases to the shops | ribs like neon tubing, a chevron band on the marquee; no brackets | PLA Basic Beige, Turquoise and Red, tower fins PLA Silk+ Silver, letters PLA Basic Sunflower Yellow |
| Halfway | long light brick with panels of glazed tile | stepped sunrise tiles, a band of overlapping disks on the piers | PLA Matte Desert Tan, tile PLA Basic Bambu Green, pumps PLA Basic Red, apron PLA Basic Light Gray |
| Donnelly | machine-pressed brick, one house with rubbed-brick bands, the other with moulded-brick basket panels | pressed tin, two designs: lion masks with ring handles; rayed half wheels over pendant keys | PLA Basic Maroon Red and PLA Matte Caramel, trim PLA Basic Light Gray and Bronze, fire escapes PLA Basic Black |
| Dockett | hard red brick in tall piers with chamfered corners, iron shutters | corbels like stacked barrel heads under a crate-strap moulding, battlements on the towers | PLA Basic Brown, trim PLA Matte Latte Brown, shutters PLA Basic Black, roof Inland PLA Gray, tank PLA Wood Black Walnut |
| Thistledown | rough trowelled plaster with odd field stones set in it, crooked timbers | no straight cornice: a carved beam under each wavy eave with toadstool and vine corbels | Inland PLA Bone White, timbers PLA Wood Black Walnut, roof PLA Basic Cocoa Brown, shutters PLA Matte Plum, water PLA Matte Marine Blue |
| Halloran | three lap sidings, one to each flat | paired spool brackets, a sawn ribbon frieze, a different one for each porch floor | the flats shaded dark to light, PLA Matte Caramel, Latte Brown and Desert Tan; trim PLA Matte Ivory White, accents PLA Matte Dark Red |
| Windward | smooth concrete with board-mark bands at each deck | three round pipe mouldings per deck, portholes | PLA Matte Ivory White, bands PLA Basic Turquoise, base PLA Basic Black, railings PLA Silk+ Silver, glass block as its own strip in PETG Translucent Light Blue |

## Printing notes from the massing

- Everything breaks into storey rings, roof trays and a base, each inside one bed. The largest single
  pieces are the bases and the flat roofs near 250 mm; at that size there is no room for a brim, so
  split those along a hidden line (the river, the module joint, the edge of a pavement).
- Tannenbrook is two modules on a flat face (brewhouse 150 mm, stock house 94 mm wide).
- Donnelly prints as two houses, so each has its own brick with no colour change.
- Dockett's lower two storeys are two separate halves with the track between them; the third storey ties
  them together. The arch and the track bay's ceiling are the bridges to solve.
- Thistledown's roofs flatten out toward the eaves. Cut them there: a steep hollow upper piece printed
  upright, the flared eave printed upside down as its own ring.
- Halloran's porches print as one piece with the floor above, the way the pink house's do.
- Harkness, Calloway and Halfway have big low roofs: flat-printed trays, tooth by tooth on Calloway.
- Fire escapes, pipe railings and the pump details must be drawn at 0.7 to 0.8 mm or more and joined to
  a bigger part; as massing they are only shapes.

## Recommended pilots

1. **Factory: Tannenbrook.** The strongest trackside industry of the four and the closest to what the
   owner likes to detail: towers, mansards, arched brick, layered cornices. It also proves the two-module
   joint and the rail dock that Harkness, Calloway and Dockett will use.
2. **City: Aurelia.** The corner marquee and tower catch the eye from across a room, and it brings the
   techniques the other modern buildings need: curved walls, shopfronts, sign letters by one colour change.
3. **House: Thistledown.** Like nothing else in the collection. It is also the riskiest to print (the
   curved roofs), so it should be tried first, not last.

Next after those: Halfway (the smallest, and a Route 66 favourite) and Dockett (the one the layout's own
trains run through).

## Weak points to settle when detailing

- **Halloran** is the plainest massing and the closest to a box; its bow, porches and three sidings have to
  carry it. At 162 mm wide it also fills the least of the bed.
- **Halfway** is a small building on a big apron: about half the footprint is bare paving. It needs its
  pumps, sign and paving pattern, or a smaller apron.
- **Aurelia** has two blank sides and a plain back. True to the type, but they need brick panels, a painted
  sign or posters, since a finished model is seen from all four sides.
- **Windward** has almost no ornament, so it can look bland: the metal windows, glass block and railings must be crisp.
- **Lockridge & Vane** repeats one window many times, so it is a long print and slow to assemble.
- **Donnelly**'s notches show from the side and above, hardly from the front.
- **Ellery**'s mill pool is narrow and dark behind the footbridge; the arches show best from the front.
- **Thistledown**'s house covers only part of its base; the garden must be planted and paved, not left flat.

## Kept in reserve

A country grain elevator with its annex; a waterfront cannery in two buildings joined by a conveyor
bridge over the street; a market head house with its long open shed; a Greek Revival temple front between
two smaller temples; a U-shaped Chicago courtyard apartment block.

## What was and was not checked

- Sources were read through web search summaries only; the source pages themselves could not be opened from
  the session. Dates, architects, storey counts and general form come from those summaries. The models'
  measurements are compressions made for a 256 mm bed, not surveyed dimensions, and details the summaries
  did not cover (the arrangement of Ellery's mills in a U, Tannenbrook's window pattern and stock house,
  Halloran's bow, Windward's stair tower) are our own.
- Checked by script for every model: no piece is loose, and the whole plan is inside 256 x 256 mm. All four
  views of each were looked at. The size counts the whole model; only context (track, boxcar, figures) is left out.
- Not checked: print time, plastic weight, overhangs and strength. That belongs to the detailed pilots.
