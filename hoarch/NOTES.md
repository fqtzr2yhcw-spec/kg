# hoarch — construction notes for HO-scale printed buildings

These are the construction standards behind `hoarch`. They come from taking apart a
well-made commercial HO Victorian kit and rebuilding its part types in code. That rebuild
is a private study, kept out of this repository because the kit's license forbids sharing
derivatives. The library and these notes hold only general techniques; no geometry from
that kit is in the repo.

## How a detailed kit is split into parts

| Part family | How it is made | Print orientation |
|---|---|---|
| Wall shell | **One piece per storey**: the whole first floor (with one-storey wings), then the whole second floor; 3.0 mm walls, plain openings | Upright |
| Belt ring | The string course between the storey shells, full wall thickness plus the moulding; it is the joint | Upright |
| Foundation | Ring the shape of the plan, stone faces, locating lip for the shell | Upright |
| Window / door | **One part:** a plug with the glass and sash that fits the opening, and the surround with casing, sill, hood and crest | Face-up, supports under the surround |
| Cornice | Ring swept along the plan with a real moulding profile; brackets and dentils added | Upside down |
| Mansard | Stacked slices: curb ring, then two slate slices. Dormers drop into notches in the slices | Upright |
| Top deck | Top cornice ring and flat roof deck in one part | Upside down |
| Dormer | Body with pilasters and arch, a barrel hood, and a bare sash | Body upright; hood standing on its front arch |
| Porch | Deck (floor, brick piers, lattice), flat post-and-arcade panels, roof with fascia and dentils | Deck and roof upside down; panels front-face down |
| Tower | Its own wall shell on a lower roof; cornice ring; bell-cast cap; cresting strips | Shell upright; cornice upside down |

**The key idea is "stacking slices".** A complex roof and cornice profile is cut into
horizontal rings. Each ring has a flat bottom and prints with no supports. Stacked, the
rings rebuild the full moulded silhouette: cornice → curb → mansard A → mansard B → top
cornice and deck. The seams fall on shadow lines, where a real building has joints anyway.

## Numbers that work at 1:87.1

- Wall core: **3.0 mm**. Clapboard: **1.2 mm pitch** (six 0.2 mm layers), relief 0.05–0.3 mm.
  Anything deeper looks toy-like.
- Window plug: **1.6 mm deep**, **0.15 mm clearance per side**. Glass is the plug's back
  face, **0.4 mm** thick (two 0.2 mm layers), so it glows if the building is ever lit.
- Casing 0.6 mm proud with a 0.5 mm bead to 1.0; hood mouldings 1.0 → 1.4 → 1.8 mm; keystone 2.0 mm.
  Three stepped layers read as a moulded profile at this scale.
- Cornice: about 11 mm tall, frieze 1 mm proud, soffit about 4.4 mm, crown about 6.6 mm.
  Brackets are paired every 10 mm.
- Mansard: about 75° slope, a bell-cast flare in the lowest 2 mm, slate rows 1.55 mm
  with 1.8 mm tabs.
- Porch: floor 14 mm above grade (1 mm under the first floor); posts 35.5 mm;
  roof fascia 3.2 mm with dentils. The porch roof tucks under the belt course, which acts
  as the ledger.

## What makes it read as a real building rather than a typical AI model

1. **Real moulding profiles everywhere.** Cornices, curbs, hoods and belt courses have
   stepped or ogee sections, not flat bands.
2. **Ornament at the right density.** Paired brackets, dentils under every soffit,
   keystones, a crest on first-floor hoods only, corbels under the hood ends.
3. **One style vocabulary.** Every opening uses the same eared casing and segmental hood
   family, with variations by floor (crest / keystone / flat cap).
4. **Masonry and siding at true scale:** random ashlar courses, running-bond brick, lap
   siding aligned to one datum, quoins that alternate long and short.
5. **Massing from a real building.** Offset blocks, a bay, a one-storey wing and a tower
   that rises through the roof line.

## Detail vocabulary (what makes it look great, not just good)

Rich HO detail comes from a few devices repeated at every scale, each shaped to print:

- **Chamfered square blocks** (`ornament.chamfer_box`): quoins that wrap the corners,
  the modillion blocks on the belt ring, pedestal and capital blocks on porch posts. The
  45° chamfer catches light like the real thing, and no edge overhangs more than
  depth − chamfer, whichever way the part prints.
- **Raised and sunk panels**: frieze panels with a diamond boss between the eave's
  bracket pairs, panelled aprons under first-floor sills, sunk panels on chimney faces
  (45° top edge), sunk panels and rosettes cut into the bed face of porch posts.
- **Consoles under every cap**: the flat window caps sit on scroll consoles; the eaves
  carry paired brackets.
- **Porch** (`features.porch_turned`):
  - A gray tongue-and-groove floor as its own part: 0.5 mm slots every 1.8 mm on its bed
    face, a border board framing the yard edges, a nosing, and a square socket for each
    post.
  - **Round turned posts printed standing up.** Rings, a vase, a necked ring and a bell
    capital flaring at 45° into a square abacus, never thinner than 1.9 mm. A post at a
    corner is shared by both runs.
  - **Railings printed standing up**, so every baluster is a real round spindle. End
    stiles carry the rounded hand rail; small feet lift the bottom rail off the floor.
  - **Posts and railings in one piece** (`joined=True`): each run of posts and its
    railings print together, standing on the plinths and the railing feet (both run
    0.4 mm into sockets in the floor). The only spans are short bridges: the bottom rail
    between feet and the hand rail over the balusters. The post's ringed collar is placed
    at the hand rail (`turned_post(collar=...)`), so the rail runs into the ring rather
    than the thin shaft; PrusaSlicer flags "loose extrusions" on the frame otherwise. The arcade stays its own piece:
    printed upright with the posts its arches and drops would start in mid-air, and
    printed upside down with them the hand rails would.
  - **An open terrace's railing** (no roof to hang it from, the Fontaine's): newels and
    railings joined, printed upright on their own, the railings standing on one
    continuous plinth instead of feet (`rail_plinth=True`), keyed 0.4 mm into a groove in
    the deck. On feet alone a long upright railing stood on a few square millimetres; the
    plinth puts its whole length on the bed, and a stone terrace's balustrade has one
    anyway. PrusaSlicer's stability check still says "low bed adhesion, loose extrusions"
    for any upright baluster railing (tested: turned or tulip balusters, 1.1 or 1.4 mm hand
    rail, 1.2 or 2.0 mm plinth, with or without newels); it is the heuristic, not the part.
    The Bambu projects' auto brim covers it.
  - **The arcade** (beam, a square rosette block over each post, sawn-work spandrels with
    an elliptical arch, roundels, teardrops and a crown drop) **prints on its top edge**,
    so front and back come out alike. Flat panels printed face-down were glossy on the
    bed side and stepped on the other, and read as boxy.
- Corners where a wing meets the main house get no quoins (they are inside corners).
- **Flowing Queen Anne work on the surrounds** (`ornament`: `stroke`, `volute`,
  `sunburst`, `quatrefoil`, `bullseye`, `swag`, `urn_cs`, `scroll_bracket`): outlines
  drawn as curves in the wall plane and built up in flat terraces, each level inside
  the one below. The surround prints face-up, so the curves come out as clean perimeters,
  with no overhang at all; bands at least 0.5 mm, levels on the 0.2 mm grid.
  - First-floor windows (`style="pediment"`): bullseye corner blocks, a segmental
    pediment with a carved fan, a shaped apron that sweeps down to a drop, a quatrefoil
    boss.
  - Second-floor windows (`style="scroll"`): an eyebrow hood whose ends roll into
    volutes, a keystone with a fan crest, a sill on two scroll brackets and a pendant.
  - Bays with no headroom (`style="blocks"`): the corner blocks and a moulded shelf.
  - Doors (`openings.door_ornate`): round-headed glazed leaves with spandrel rosettes and
    quatrefoil panels, a sunburst transom, fluted pilasters on plinths with bullseye
    capitals; a frieze of swags round a cartouche under a broken swan-neck pediment with
    an urn (front), or a segmental pediment with a fan (back).

## Windows and doors: one part each (after the Ashby test prints)

Each window or door is ONE part, the way the reference kit makes them: a plug with the glass
and the sash (or the door leaves) that slides into the wall opening, and the surround on top.

- The glass is the plug's back face, two 0.2 mm layers; the sash sits recessed in the wall.
- It prints face-up. The surround is wider than the plug and starts 1.6 mm above the bed,
  so this is the one kind of part printed WITH supports (tree/organic, on the build plate
  only). The supports touch only the back of the surround, which lies against the wall.
- All windows and doors share one plate ("Windows_Doors"), so supports are switched on for
  that plate alone.
- They print in one colour; the glass and the trim are painted.

## Printability rules (checked by slicing every plate)

- Anything that would overhang goes in its own part, printed with that face down.
  Examples: window surrounds, the balcony, cresting strips.
- Windows and doors are the one exception: plug and surround in one part, printed with
  supports under the surround (see above), like the reference kit.
- Use a brim on thin standing parts: dormer bodies and hoods, cresting, steps, finial,
  chimney.
- Long bridges over flat door heads in the wall shell are acceptable in PLA.
- **The P1S's bed corner.** The P1S keeps the front-left 18 x 28 mm of its bed clear for the filament cutter; the P2S and H2C
  do not. A one-piece base over about 240 x 230 mm fits those two only. `hoarch/bedcorner.py` finds such plates, and the
  guide and print notes say so by themselves. Keep a base below that, or in pieces, if it should print on any printer.

## FDM detail standard (after the Beaumont Rev B test prints)

The first printed parts of the Beaumont (Rev B) came out poorly, and each failure had
one clear cause:

- **Fish-scale wall panels printed flat, face up**: 1.9 mm scales with **0.16 mm**
  joints. The top-skin lines are 0.4–0.45 mm wide, so the joints fused and the scales
  turned into "popcorn".
- **Slate roof**: the same 0.16 mm joints. The slates merged into noisy ridges.
- **Tower spire**: the finial (0.3–1.4 mm radius) was the only thing printing on the top
  16 mm of the plate. Each layer was a dot with no time to cool, and it came out as a
  squiggle.
- **Porch panels**: spindles of 0.6–0.9 mm, right at the nozzle limit. The best of the
  batch, but the junctions blobbed.
- **Gable trim (the Marigold's gold bargeboards, printed later)**: 0.8 mm thick, it snapped
  on the plate. Every gable ornament, bargeboard and applied gable piece is now one
  thickness, `gables.TRIM_D` = 2.2 mm (11 layers), with small raised details on top.
- **Glue and joints (the owner, after printing the Marigold)**: super glue leaves a crust,
  so small pieces on tiny glue spots are a problem. The standard now:
  - Porches the pink-house way (`features.porch_turned(top=True)`): the roof, beams, posts
    and railings are one part, printed upside down on the roof's flat top (the posts stand
    upright, the arches are upside down and need nothing under them, the hand rails are
    short flat bridges). A 1.6 mm square peg under each post drops into a socket in the
    deck. Lace arches that must print flat are applied pieces (`applied_arcade`) glued by
    their whole flat back to the beam and post faces, which stand flush for them.
  - Lace and V trim (`lace.lace_bargeboard`): blunt quatrefoil piercings (no loose spikes)
    with 1.2 mm ties, no eyelets, cusps that stop at the V's corner, a solid apex round the
    medallion, thick-banded scroll feet, the finial on a block; `lace.sturdy` thickens any
    remaining bar under 1 mm instead of cutting it away.
  - Small add-ons get a flat foot (the rocking chair stands on a mat).
  - Porticos with a flat deck (the Whitmore, the Westbrook) are done the same way: the
    entablature, deck and columns are one part, printed upside down, each column's foot
    in a snug recess in the floor. Columns that must stay separate (a beam that prints
    upright, a portico printed on its back) sit in sockets at both ends
    (`features.column_seats`): the foot 1.0-1.6 mm down into a recess in the floor, a peg on
    the capital up into a pocket in the beam, 0.15 mm clear all round.
  - Finials print in one piece with the roof they top (`features.crown`), with one
    filament change at the tip when the colours differ. The Rosecroft's vane is a flat piece
    whose stem plugs 5.5 mm down into the finial.
  - Signs, hoists, drops, crest strips and rails that met their wall or deck on a thin edge
    get a tongue into a snug slot (`features.key_into`); steps and stoops that stood off
    the foundation run on to it and take the shape of its stonework (`conform=True`).
  - The audit (`glue_audit.py`, scratchpad) estimates each small part's glue area by
    nudging it 0.25 mm each way; anything under 12 mm2 is fixed. A socket with clearance
    counts at about half its true area, so a plug that reads 10 mm2 is really about 20.

The standard every part now follows (0.4 mm nozzle; design for **0.20 mm layers**,
**0.16 mm** at the finest):

1. **Walls are upright shells, one per storey**, with the belt ring as the joint and
   locating lips on 45° corbels (`shell.storey_shells`). Texture on vertical faces with
   horizontal features (clapboards, shingle and brick courses) is resolved by the layers
   and prints crisp. That is why the reference kit prints its walls standing.
2. **In the layer plane, nothing is narrower than 0.5 mm (`RIB`) and no slot is narrower
   than 0.5 mm (`SLOT`).** This covers dentils (0.6 teeth, 0.5 gaps), mortar head
   joints, shingle joints, muntins, beads, louvers, cresting bars and pot walls.
3. **Along print z, steps and pitches sit on the 0.2 mm grid**: clapboard 1.2, brick
   course 0.8 (a 0.2 bed joint), plug 1.6, glass 0.4, casing 0.6 / 1.0, and profile
   heights of rings printed upside down, measured from their top. A flat face must never
   sit on a slicing plane (0.1 + 0.2 k): the slicer then gets a zero-thickness sliver.
   PrusaSlicer failed a whole plate over a railing whose hand rail sat at 7.7 mm.
   `lint.midlayer_faces` finds these.
4. **Upward-facing texture only as ribs** (0.5 mm wide, 0.5 mm apart, two layers or more
   deep): standing seams, louvers, panel mouldings. Never scales or slates on a top skin.
5. **Upright mouldings have 45° undersides**, and corbels step out at most 0.25 mm per
   0.2 mm layer (belt ring, chimney cap). Blocks on upright faces (quoins) get a full 45°
   bottom bevel. Dentils under an upside-down cornice run up to the soffit, and the ring
   reaches past its own locating lip, so nothing hangs over a gap. The first test
   plate got support under the dentils in Bambu Studio because they stopped 0.2 mm short.
6. **Slender tips are separate parts** printed beside taller parts (finials, 0.8 mm
   minimum section); they must never be the lone top of a plate.
7. Before export, run `hoarch.lint` (sub-nozzle ribs and slots per layer, in print
   orientation), `lint.overhang_kit` (area printed over air at Bambu Studio's default 30°
   support threshold: only opening heads, which bridge, may remain; the windows and doors
   are the one exception and print with supports), the fit check and the slicer. Then print
   the **detail test plate**
   (`buildings/sampler.py`, about 1.5 h) before a full kit.

## Library map

- `core.py`: units, primitives, mitred profile sweeps (`sweep_ring`, `sweep_run`),
  facades, textures (clapboard, slate and shingle rows in square, diamond, hexagon and
  staggered shapes, ashlar, brick, lattice, board-and-batten `battens`), pointed arches
  (`pointed_cs`, `pointed_rise`).
- `skins.py`: more wall skins, one per building: lined sidings (beaded lap, Dutch lap,
  drop siding, shiplap, V-groove), beadboard, diagonal and chevron boards, staggered
  shingles, brick in six bonds (Flemish with an optional diaper, running, English, common,
  Roman, stack) with a soldier band, scored stucco and half-timbering.
- `porchwork.py`: porch styles, one per building: eight posts (turned, Tuscan, fluted,
  chamfered, clustered, stick, spindle, Eastlake), railing fills (Chippendale, X, pierced
  quatrefoil, sawn) and balusters (vase, urn, spindle), five friezes (scroll, entablature,
  valance, spindle, fret) and eight skirts.
- `trimwork.py`: ten chimneys, six finials, ten foundation facings, ten belt-course
  profiles (`BELTS`) and six eave bracket styles (`bracket`, used by
  `roof.bracketed_cornice` through `brackets=dict(style=...)`).
- `openings.py`: one-piece window, door and twin-arch inserts (plug + surround), balcony;
  Italianate, Queen Anne and brick-house ("voussoir": long-and-short stone voussoirs and a
  keystone) heads; per-style families: Second Empire (`window_se`, `door_se`), Gothic
  (`window_gothic`, `door_gothic`: tracery, crockets, fleurs, label stops, engaged shafts),
  Romanesque (`window_romanesque`, `door_romanesque`: voussoir rings, cushion capitals,
  arcaded groups, open porch arch), Stick (`window_stick`, `door_stick`: crossed-stick
  casings, pent hoods on knee braces), Folk Victorian (`window_folk`, `door_folk`), Greek
  Revival (`window_greek`, `door_greek` with sidelights), San Francisco (`window_sf`,
  `door_sf`) and Free Classic (`window_fc`, `window_palladian`, `door_fc`). Door leaves
  (`_leaf`: arched, arched panels, studded, crossbuck, half glass, two panel, glazed, oval)
  and transoms (sunburst, plain, stick, diamond, leaded) are picked per building, and so is
  the sash pattern (`lites`, `rows`, `qa`, `upper="diamond"`).
- `moulding.py`: sculpted mouldings as height fields on the 0.2 grid (band, run; profiles
  ARCHITRAVE, CASING, CROWN, SILL, BED) and carved ornament (cartouche, anthemion, scroll
  keystone, pendant, rosette).
- `gables.py`: gabled roofs (`gabled_roof`: hollow body cut back to the gable walls, rake
  skins, fascia), gable ornaments hung on the rake ends (`bargeboard`, `gable_truss`,
  `gable_sunburst`, `gable_tudor`, `gable_gingerbread`), `ridge_cap`, `hip_cap`,
  `chimney_seat`.
- `ornament.py`: console brackets, dentils, keystones, fan crest, rosettes, finials,
  spandrels, chimney pots.
- `shell.py`: wall shell from plan blocks (openings, siding, corners: long-and-short or
  equal quoins, or a corner-board style from `CORNER_BOARDS`: board, pilaster, chamfer,
  stepped, capital, panel; belt
  course, water table, gable walls built in with `gables=`), per-storey shells with belt
  ring and lips, foundation.
- `roof.py`: bracket and dentil runs, slope textures (square, diamond, hexagon and
  staggered slate, standing seam, 5V crimp, lapped barrel tile), hip roofs by planes,
  cresting (pointed-arch or spear-and-ball) and
  flat-printed cresting strips. **Mansards**: `mansard` builds a hollow band on a convex plan
  from any outer profile (straight with a bell-cast kick, or a concave tower cap), its inner
  face parallel to the chord so it prints upright with banded slate rows; `mansard_top` is the
  moulded curb ring (upside down, locating lip and a 45 degree seat in its profile) and a
  separate standing-seam deck plate that drops onto the seat.
- `features.py`: dormer, tower cap, chimney, porch (deck, arcade panels, roof, steps);
  turned porches with sawn, Gothic (pointed arches) or braced (Stick) arcades, or any
  `porchwork` frieze; porch roof edges (`ROOF_EDGES`: dentil, modillion, fillet, cove,
  Gothic drops, stick battens, buttons, reeded) and pier facings matched to each
  building's foundation (`_pier_skin`); panel, board and louvered shutters.
- `kit.py`: parts with colour and print orientation, fit check, single-colour plate
  packing, 3MF/STL export, slice check, flat-lay and exploded render data, `drop_specks`
  (removes detached offcuts under 2 mm^3 that trims leave floating).
- `lint.py`: sub-nozzle detail check of every part in its print orientation.
- `render.py`: Cycles renders driven by a palette/views JSON.

## Second Empire (the Harcourt)

- **Mansard over a bracketed eave.** The eave ring prints upside down and the mansard band
  upright, so neither can carry a lip into the other (both joint faces are bed faces). The
  band is located by what passes through it instead: its opening hugs the centre tower
  (0.5 mm clear of the brick). A band with nothing through it is glued, aligned by its edges.
- **Flat top = curb + deck.** The curb ring and the deck are separate parts. One piece would
  only touch along faces (curb, lip, deck and dentils as loose shells). The deck drops onto a
  45 degree seat in the curb, so both print without support, and the deck can be a roof colour.
- **Chimneys on a deck** stand in 0.6 mm pockets, not on pegs: a peg under a chimney makes
  the whole chimney an overhang.
- **Dormers in a mansard** notch right through the band and sit on the eave ring. Keep their
  face, plinth, capital and keystone tops, the notch top and the hood length on the 0.2 grid.
- **A notched mansard prints upside down**, on its top rim. Upright, each round notch top is
  a bridge across a leaning band (PrusaSlicer: "collapsing overhang"). Upside down every notch
  widens as the print rises, the band leans out only 15 degrees, and the slate rows' ledges
  face up. The bell-cast kick is left smooth: upside down it is a 45 degree face.
- **Cresting strips** stop half a fence-thickness short of each corner and take only their
  own fence, so no sliver of the crossing strip rides along.

## The mansard batch's roof system (houses 81 to 90, `secondempire.py`)

The owner asked for the reference kits' roof storey: layered eaves, a flat-topped mansard and
small windows plugged into it. Our version (the Montclair and the Lafayette are the pilots):

- **A deep eave**: five rings (architrave course, frieze, second course, bracket bed, crown),
  three parts: the two upright rings, the second course alone, and the bed with the crown.
- **Window add-ins, one part each.** A slate-coloured plug goes into a pocket in the band; the
  frame stands in front, upright, so its head stands proud of the leaning roof like a
  dormer's. The plug's sides and top are the dormer's cheeks and little roof, its front face
  is the glass: the add-in prints on its back, plug colour first, and changes once to the
  frame colour where the frame starts. Every add-in on one roof has one plug length
  (`addin_place` takes the deepest), so they share a plate and its change height. Supports
  under the frames only (the "Addins" plates, like the windows).
- **The pocket** runs right through the band at the add-in's foot and stops 0.8 mm into it at
  its head, leaving a back wall there. The slates are cleared 0.25 round each frame.
- **The crest** sits on the band's flat top: a course ring and a crown, one part printed upside
  down (crown first, one change), a 45 degree seat for the deck. A key under it drops into a
  groove cut in the band's top (`crest_ring(...)["groove"]`: cut it from the band) to locate
  it. Not a lip inside the band: where a band is thick at its top (the Lafayette's pavilion)
  a lip's profile crosses itself and the crest prints as loose pieces. Its relief is stepped
  from the top (`_st_down`) because it prints upside down.
- **Cresting** stands on `crest_ring(...)["rail"]`, not a fixed offset from the crown's edge:
  its key slot (0.6 mm) must sit over solid crown. Under a cove (cavetto) or torus crown the
  crown's top is a thin lip over a hollow, and a slot near its edge cuts the lip free (a loose
  ring printed on the bed). `rail` is P - 1.4 for convex crowns and further in for those.
- **Two mansards that meet** (the Lafayette's pavilion): each is cut back to the other's
  outer face grown 0.5 mm, past its slates. A pavilion flush with the house's wall does not
  work when its roof is the other shape: the two faces cross. Break it forward and out.
- **Bell-cast faces** (`bell_profile`) are facets a whole even number of slate courses long, so
  the courses run on without a break and keep their half-slate stagger.
- **Patterned slating**: `scallop_rows` takes a function of (course, slate) for patterns laid
  slate by slate (the Montclair's lozenges of diamond-cut slate in a field of square slate). Keep the shapes angular: at HO a clipped ("hex") or pointed-arch slate reads as a fish
  scale, which the owner does not want; diamond, arrow (a narrow V point) and square read crisp.
- **Turrets and caps**: an octagonal turret (the Marchand) is a Block on `ngon`, engaged at a
  corner; the eave wraps it and is parted by `tower_cuts` at the inside corners and once
  through the far side. A bell cap (`bell_cap`) leans most at its two ends: keep
  (1 + a)(d0 - d1)/h under 1 so it prints upside down. A convex dome (`bell_profile(...,
  convex=True)`, the Fontaine) leans most at its top: the same limit there.
- **Hoods and lower roofs meeting a higher one** (the Rochambeau's bays): the lower roof, its
  crest, deck and cresting are each cut back to the higher roof's volume grown 0.5 mm.

## One part, one piece

Every part must come out of the slicer as one object. Check it (not just interference): build
the kit and decompose every part; anything over 1 mm^3 that is not the main piece is a fault.
What the scan of the mansard batch found:

- **Faces that only touch do not fuse.** A union of two solids meeting on a shared plane can
  stay two pieces (the Beauvais's veranda roof sat on its beams that way). Overlap them by 0.1.
  A raised detail goes into the face it stands on, never just onto it.
- **Thin members vanish in a one-piece porch top**: anything under about 0.6 mm in a railing
  fill is dropped there, and what it held falls loose. Rings, bars and splats 0.7 mm wide, and
  every member running into a stile or a rail.
- **Mirrored frames**: when a face's frame is flipped for the opposite side, check which way
  is in (the Montclair's chimney diamonds stood outside the wall on two faces).
- **Style names are global.** A key registered in `CO.FRIEZE_EXTRA`, `COURSE_EXTRA`,
  `PW.FILLS` and the rest is looked up before the built-in styles, so a key that matches a
  built-in name (eggdart, rinceau, chippendale, ...) silently replaces another building's
  ornament. Give every new style a name no module uses yet.

## Gabled roofs and gable walls (the Whitby onward)

- **The gable wall is part of the top wall shell**, a pentagon standing on the facade, so it
  takes the facade's siding and openings and prints upright with the storey below it. A
  separate gable piece would stand on a joint with nothing to locate it.
- **The roof body stops 0.15 mm inside each gable wall** and only a rake skin (1.8 mm, the
  top layer of the roof) runs over the wall and past it. The wall's top edge sits 0.15 mm
  under the skin. The roof drops in between the gable walls onto the lip on the eave walls.
- **Steep roofs are hollow**: with a slope over 1 the underside leans less than 45 degrees
  from vertical and prints upright. Chimneys stand in blind pockets over a downward
  pyramid of fill (`chimney_seat`), never over the hollow.
- **Ridge and hip caps** cover the joint where two slate faces meet (otherwise every layer at
  the ridge is a hairline sliver), with a flat top two nozzles wide on the layer grid. Trim
  a cap clear of the gable walls and of the space under the rake skin.
- **Gable ornaments hang on the rake's end** (w = rake): bargeboard, truss or sunburst. They
  print flat, face-up, one piece each; make sure the near-apex cuts leave the two halves
  joined (skip scallops that fall inside the other half).
- **A tower rising through a roof**: carry its wall down through the storey below inside
  the house (it otherwise starts in mid-air at the eave), and make the upper walls, the
  tower and any gable one piece above the first belt, so nothing is orphaned by a joint.

## Textures must overlap what they sit on

A texture that only touches its surface (skin face on the wall face) can come out of the
boolean union as a separate body: the brick foundation fell into 230 bodies and a crimped
roof into 127, and `drop_specks` then threw the small ones away. Every wall skin, foundation
facing and roof texture is now sunk 0.02-0.03 mm into its surface (`shell.wall_shell`,
`shell.foundation`, `roof.hip_texture`, `trimwork._skin`), and ornament keeps the 0.2 mm
overlap rule. Mount shutters just proud of the deepest siding (Dutch lap butts stand 0.46).

## Nothing may start in the air

The slicer prints a feature whose underside has nothing under it as strands in mid-air.
The owner saw this on the Oakhurst's pediment fan: its rays and hub started 0.6 mm above
a sunk field, because the field was cut after the relief was added. Three habits caused
every case found so far:
- Cutting a recess after adding the relief that sits in it. Add the relief last, standing
  on the recess floor.
- A groove in a flat fill's (u, v) outline. It is extruded through the panel, so it
  becomes a slot and each course hangs from the posts. A `porchwork.FILLS` style returns
  `dict(cs=..., grooves=..., t=1.2, depth=0.15)` to sink its grooves into both faces.
- A texture laid on a plane that its slab does not quite follow. The Van Tassel's dormer
  roof had its corners 1 x slope off, so its shakes floated by up to 0.35 mm.

`python3 -m hoarch.airstrands --building <key>` slices every plate except the
supported window plates. It reports thin material over air and how far it reaches from
support. A reach of 1 mm or less is a ledge that prints. A long reach on a member wider
than a nozzle line is a bridge between two supports, and prints as one. A long reach on a
thin strip is the fault.

More habits found later (October 2026, after the owner's Westbrook roof showed loose stilts
where its chimney seats should be):
- **A floor on posts inside a hollow.** `gables.pocket_seat` used to stand the chimney's
  floor on thin posts rising from the roof's bed through its hollow. They printed as loose
  stilts. It now builds a bucket: walls round the pocket rise from the roof's bed to its
  slates, and the floor sits on a corbel that steps in from those walls at 45 degrees. Never
  carry anything inside a hollow on a post; hang it from the walls.
- **A hair of air between stacked solids.** The pallets' block courses stood 0.05 mm apart,
  the carton tiers up to 0.2 mm, the ammo boxes 0.02 mm. When a slicing plane falls in the
  gap, a whole course starts in mid-air. Stacked pieces overlap by 0.02 mm. Show the joint
  with a 0.15 mm step at the upper piece's foot instead.
- **Cuts that leave a piece loose.** The pallets' fork notches cut away the stringer above
  two bottom boards, so those boards printed as loose sticks. Check every piece is one solid
  (`len(m.decompose()) == 1`) after its cuts.
- **A run-on cut back to its target.** `FT.key_into(..., conform=True)` runs a part's face
  on into its neighbour, then subtracts the neighbour. Where the neighbour's face kept
  stepping back behind its nearest point (the Lindenwald's rim board, 0.35 mm behind the deck's
  nosing), the run-on reached only 0.25 mm past that point. So the piece in front of the face
  further back stood 0.05 mm off the steps, a loose 0.3 mm strip. This hit nine buildings'
  steps. When the cut leaves a piece loose, it now reaches 0.85 mm past the point, so the
  piece joins up. Dropping the strip instead left the Lindenwald's steps with a 12 mm² glue
  face, against about 50 mm² joined. Among the 73 multi-shell parts, check each extra
  shell's gap to the rest (`min_gap`): over 0.02 mm it is loose. Shells that only touch
  print as one. Separate pieces that are each a whole on the plate (the Fontaine's mansard
  wings) are by design.
- **Hidden faces still print.** The drugstore turret's back corners stand inside the
  building. Their brick-course ends stood as a column one line thick, joined to the wall only
  every other course. Cut off what a part puts inside a neighbour's footprint.
- **Scan the solid, not the STL.** An exported STL is written in float32, and where shells
  touch along an edge (brick corners, porch-top joints) it is not strictly manifold. Slicers
  print it fine, but rebuilding it as a manifold drops triangles. 41 of the 3157 parts lost
  volume that way (the drugstore turret 250 mm³), and a scan of the rebuilt mesh reported a
  sliver that was really a torn hole. Check a scanner's loaded volume against the STL's
  signed triangle volume. Scan suspect parts on the in-memory `Part.printed()` solid
  (`kit.unique()`) instead.
- **Tips holding a print off the bed.** The Camellia's and Hawthorn's hip caps dipped 0.4 mm
  below the eaves, so each roof stood on its cap ends and its first layers started in mid
  air. `kit.ground`, run by `Part.printed()` before `unmid`, cuts such tips off at the
  print's real underside. It acts when what touches the bed is under 2 % of the area 1 mm
  up. Two-colour parts are left alone, because their change height is measured from the
  bottom. Over all 3157 parts it changes only those two roofs and the culvert headwall.
  Filling shallow regions near the bed was tried and dropped: on parts that print on their
  show face (porch roofs upside down), it left ridges.

## Glazing: every opening 1.6 mm or more

The owner's prints set the rule. The sash windows' panes (1.6 to 3 mm wide, 0.5 mm bars) print
clean. The Oakhurst's lozenges printed as a blur at 0.77 mm openings, and still as rows of
little loops at about 1 mm (0.8-0.9 mm leads). So every glazing opening is at least 1.6 mm
across:

- `openings.muntins` fits square bars to a light, in panes of about 2 x 3 mm.
- `openings.lozenges` fits whole lozenges (1.6 mm openings or more, 0.8 mm leads) and falls
  back to `muntins` in a light too small for them.
- `openings._fill_scraps`, run by `_one_piece` on every window and door, fills what is
  narrower than 1.6 mm and shorter than 2.5 mm: small lights, corner scraps, the tips of fan
  rays. Square pane corners and long narrow gaps (louvres, margin lights) are kept.
- `window_insert` keeps its bars where every pane is 1.6 mm or wider. Otherwise it splits the
  light inside the sash stiles into equal panes, fewer if it must. The old layout over the
  whole opening left the outer panes 0.8-1.2 mm on the narrower sashes. A sidelight too narrow
  for a 1.6 mm pane drops its stile line, then thins its frame.
- `python3 -m hoarch.glazetest` writes a test plate: slots 0.8 to 2 mm wide and 2 to 6 mm
  long, plus lozenge lattices with 1.0 to 2.0 mm openings. Long slots of 1.0-1.5 mm (several
  door designs) wait on its print.
- `python3 -m hoarch.fineopen --building <key>` counts, per window or door part, the openings
  narrower than 1.5 mm on its worst layer. A dense count on a low layer (just above the glass)
  is a lattice that will blur.

## Colour changes in the Bambu projects

The P2S projects carry the colours in the pieces themselves. Each piece of a two- or three-colour
plate is cut at its change heights into parts, each with its own filament. The AMS (P2S, H2C)
then switches filament by itself, and the colours show on screen. The owner had been reading the
change heights off the zip and painting them in by hand. Single-colour plates stay whole, for
the P1S, which has no AMS.

A colour change is a weak plane: the first layer of a new filament bonds less well. Thin features
that start exactly at a change hold on by one fresh layer, like sash bars over the glass or raised
letters on a sign. So the glass colour runs two layers on into the frame
(`bambu.GLASS_BOND`, the owner's own practice). The bars then start on their own filament, and
the change falls inside the frame's body, behind the wall face. Design with this in mind: put a
change where the part is broad (a ring on a ring, a frame over its plug), not at the foot of thin
work.

Write the parts the way Bambu Studio writes its own projects. Each part's mesh is centred on itself
and moved into place by its component transform; the part's `matrix` in model_settings is the same
move, and `source_*` names the project file. A one-part piece is centred and placed by its build
item. Bambu centres every mesh it loads. The v1.2 projects wrote the parts uncentred in one shared
frame, and on the owner's Mac the Fontaine deck's white frame loaded about 6 mm above its brown
boards. The Bambu Studio command line and the Linux app loaded the same file correctly, so a check
there proves little. Compare against a project Bambu saved itself (`--export-3mf`): its components
must match ours. Bambu re-multiplies a part's `matrix` into itself on every save, its own files
included; only the components carry the position.

## Size standard (houses 21 to 30, Rev C)

The first cut of the second batch read as skinny next to the reference kits. Both references
are true HO: the pink house is 206 x 137 mm with a 40.6 mm storey pitch, and the tan house is
216 x 147 mm with storeys about 46 mm tall. They are simply mansion-sized. The houses now match:

- The main block is 180 to 210 mm long, so a house fills most of a 256 x 256 bed (P1S, P2S).
  The deepest parts still fit it.
- The first storey is 42 mm and the second 38 mm, over a 12 to 14 mm foundation. The joint
  band between them is about 10 mm; its height comes from the cornice there (next section).
- Windows are 8.4 mm wide, 24 mm tall downstairs and 21 mm upstairs, spaced well apart. A
  window no longer fills its storey's height or its wall's width.
- Porch posts are 20 to 30 mm apart, and round towers and porches use fewer facets.
- The Main Street shops (Rev C) follow the same standard: about twice their first floor plans
  (fronts of 60 to 130 mm, 110 to 150 mm deep), 42 mm ground floors (44 to 50 for the tall
  shop floors) and 38 mm upper storeys, house-size windows, and more bays rather than bigger
  ones. Signs, cornices, balconies and galleries grew with them.

## Built-up cornices (`cornice.py`)

Every level has a cornice: each storey joint, each eave, and the tower and bay tops. As in
the reference kits, a cornice is several rings stacked round the wall, each in its own
colour. No two cornice levels in the collection are alike: see the cornice table in
`COLLECTION.md`.

- **The wall carries it.** Where the cornice goes, the wall is a plain band standing on a
  45° ledge (`ledge`, `joint_profile`). The band has no siding and no openings.
  - `wall_shell(undress=...)` keeps the siding and corner boards out of the band.
  - The next storey, or the roof, sits on the band as before.
- **The rings wrap the band** 0.15 mm off the wall, stacked low to high:
  - a *frieze*: panels, medallions, swags, fret, triglyphs and so on;
  - a *course*: dentils, egg and dart, cable, billets and so on;
  - a *bed* with brackets or modillions hanging in front of the rings below;
  - a *crown* moulding.
- **Print orientation.** The frieze and course print upright, with their relief stepped back
  0.2 mm a layer underneath. The bed and crown print upside down, so they widen toward the bed.
- **Two parts per level, one colour change each** (`CO.add_level`). The upright rings merge
  into `-lower` (frieze + course) and the upside-down ones into `-upper` (bed + crown). A
  two-colour part changes filament once, at the height where its second ring starts in the
  print pose. It gets a plate of its own named for the change.
- **The crown carries the bed.** Upside down, the bed prints on the crown's foot, which is
  only the crown's `b` off the wall; its soffit would hang flat in the air. So where a bed
  lies directly under a crown, the crown gets a 45° cove from the bed's soffit edge up into
  the crown's curve. It reads as the corona under the cymatium.
- **Spacing.** One pitch and margin per level, so the frieze ornaments centre between the
  brackets above them.
- **Towers.** A ring that meets a tower rising through its level is cut back to it. Each
  remaining piece is its own part.
- **Fitting order.** Each ring drops over its band from above, so the joint rings go on before
  the storey above them and the eave rings before the roof.
- **Rings that wrap a tower.** An eave cornice can also wrap a tower (the Beaumont, Harcourt,
  Ardmore and Carrow). A closed ring could not be fitted, because the tower's top storey and
  its ledge are in the way. `CO.tower_cuts` and `CO.blades` part the rings with 0.3 mm cuts:
  - at the inside corners where the tower meets the house;
  - where a tower face runs on flush with a wall;
  - once through the tower's far side.

  No piece then wraps more than half the tower, and each one fits on from the side.
- **The roof.** It sits on the band's top. Its eave projects past the crown, so the crown
  shows under it.
- **Gable ornaments** are trimmed where they meet the roof.
- **End gables.** Where the gable ornament hangs off a rake, the rake overhangs further than
  the eave.
- `CO.signature(spec)` gives a level's pattern. `CO.specs_of(module)` collects a building's
  levels for the uniqueness check.

## Framed windows v2

- Every sash has a frame lining, from 0.55 mm wide on narrow lights to 0.9 mm on a
  full-size window (`openings.sash_frame`).
- The frame has stiles, and the upper and lower sashes meet at a 0.8 mm meeting rail.
- The houses use 1.3 mm casings with a back band (`casing=1.3, band=True`).
  `window_commercial(band=True)` gives shop windows one too.
- Renders colour the sash zone in the trim colour and the glass dark.
- For dark glass in a print, change filament at 0.4 mm on the `Windows_Doors` plate (the
  glass is the first two layers, printed face-up).

## Flat faces off the slicing planes at export (`kit.unmid`)

Upright ornament (frieze reliefs, course teeth) meets the 0.2 mm grid wherever its curves
fall. A flat face exactly on a slicing plane (0.1 + 0.2k above the bed) slices to
zero-thickness slivers. `Part.printed()` now runs `unmid`, which lifts every vertex within
0.012 mm of a slicing plane by 0.06 mm. Nothing visible moves, and the print checks no
longer report mid-layer faces.

## Scenery and detail packs (`packs.py`, `details.py`, `packparts.py`, `scenery.py`)

Small pieces that sell by the pack. The rules:

- No painting. Every piece prints in its colours off the plate: one colour, or one filament
  change at a height every piece on its plate shares. Use a height on the layer grid: the
  pallet's top, a curb's top, the base of a lamp's globe, a sign's face.
- Two-colour shapes are drawn around the change: the lower colour wholly below it, the upper
  wholly above it. Keep loose texture under the line (the crib wall's pebbles sit below the fill
  height, so none print in concrete).
- Faced pieces print face-up: retaining walls, revetments, signs. Signs and wall faces carry
  their colour in the raised top layers. Lettering 2.4 mm or taller, raised 0.4 mm; smaller
  text (a crossbuck's RAILROAD CROSSING at 1.75 mm) is for the resin printer.
- Round things print upright so they stay round: poles, lamp shafts, drums, barrels. A tall
  slim piece gets a brim note.
- Nothing hangs in the air. Lying pipe is cut flat 0.3 r above its bottom, so no overhang
  passes 45 degrees. A tree's tiers flare at 45 degrees and slope back up. Branches climb at
  45 degrees or steeper. Eaves sit on a 45 degree undercut or a coved soffit (the tree-lot
  shack's cove stays below its colour change). A culvert pipe lies in a concrete cradle, and its
  bore has a 45 degree pointed top behind the face.
- Every piece is one solid. Check `len(m.decompose()) == 1`: loose ties, floating panels and
  unattached ornament all came up in the first build.
- Joins glue on full faces. Wall panels lap at their ends on a 45 degree scarf
  (`details.scarf`), so neither end's lip prints in the air. The cable reel's top flange covers
  the whole cable end. Crossarms drop over a spigot on the pole. The transformer has a saddle
  shaped to the pole.
- Colours are the owner's spools, exactly (`packs.SPOOL`), so the Bambu project's slots match
  with no colour difference.
- A pack's plates hold `per_run` packs. The README gives grams per pack, and LISTING.txt is the
  draft listing.

### The second batch: whole scenes for the 0.2 mm nozzle (`scenes2*.py`, `packs2*.py`, `SCENERY_BATCH2.md`)

- Each pack is a place on a layout, not a bag of one thing, made like the fine loads: the 0.2 mm nozzle, 0.10 mm
  layers, an H2C project. `packs2.scene_pack` makes an entry; `loadnames.SCENE_ZIPNAMES` holds the names.
- A slender thing gets a real base, and the base is part of the scene: chairs in pairs on a flagstone patio,
  jack-o'-lanterns on straw bales, mums in a plank box, a wash bench on duckboards. One thin-footed chair or pot by
  itself failed `strength_audit.py` (contact under 40 mm2).
- The stem under a big top is at least 15 % of the top's area (urn, bird bath, martin house, table legs).
- Texture made of small balls (hedges, roses, leaves) starts on a flat foot 0.3 mm high, and each ball is set on a 45
  degree point (`blob`), so none starts in mid-air.
- Cloth hung from an outstretched arm is ragged in steps that always go lower toward the body; a sawtooth hem has
  tips that print on air (the scarecrow's sleeves).
- Brick joints cut round a corner leave loose slivers: keep vertical joints 0.4 mm clear of every corner.
- The render's scene shows exactly the pieces of one sale. Water, soil and paths are stand-ins, and the listing says so.
- An animal needs its head clear of its legs: a bear nosing the ground read as an elephant.


## Flatcar loads (`flatloads.py`)

Freight for HO flatcars, under the pack rules above. What is particular to loads:

- Size a load to the cars buyers own. Deck about 34 mm wide (9 ft 8 in); keep a load
  within 37 mm (10 ft 8 in) unless it is a real dimensional load, like a tower section. Lengths
  are matched to common cars: 40-42 ft (140-147 mm), 53 ft bulkhead (187 mm), 60 ft (210 mm),
  89 ft (312 mm), and the well of a 52 ft depressed-centre flat (about 105 mm).
- A load stands on its own blocking, cribbing or dunnage, so it sits flat on any deck. The
  timber prints in brown up to the change height, and the load starts above it. The end
  timbers carry the load's ends. The spans between timbers are bridges, kept under 30 mm.
- Round loads lying down (pipe) stand on 45 degree keels and valley webs inside the stack.
  These stop 0.4 mm short of the ends, so the ends read round, and the ledge left is under 1 mm.
- A long round load stands up instead. The tower section prints upright (245 mm, inside a
  256 mm build height), and its transport frames print flat and glue to its end faces.
- Round castings that stand on a flange (the rotor hub) rise from it in a 45 degree waist cut
  into the sphere. Anything on the waist (the blade rings) is clipped to it plus 0.7 mm.
- A lying vessel stands on a cradle web, the hull of the shell with the skid's beams. The web is
  pierced with gable-topped openings, and each apex stays a mm under the shell.
- Flat-bottomed castings lie face down on a full platform: the propeller's blades are lofted
  from flat-bottomed airfoil sections with thin edges.
- Coils stand eye-to-sky on planked skids. Beams stand on their bottom flanges: inner flanges
  meet their neighbours' (a bridge), outer flange tips stop at 0.9 mm. Bands stand on dunnage
  strips, never in the air.
- Every load stands on a bed sheet (`flatloads._sheeted`, 0.6 mm, in its base colour) that fills
  the gaps between its feet, so the whole footprint grips the plate. Standing on its blocking
  alone, a load touched the plate with only 6 to 29 % of its footprint, and the nacelle's ends
  lifted off the owner's new cool plate as the housing above shrank. Pockets sealed between
  the sheet and the load are filled.
- The stand-in cars are drawn for the renders only. Listings say the car is not included.


## Flatcar loads, second series (`flatloads2.py`, `loads2.py`)

Fifty more loads (November 2026), under the rules above. The owner dropped the six whole-vehicle loads
(tank, APCs, military trucks, excavator, dozer, crawler tractors: "parts are good, whole vehicles
don't look good") and they were replaced with parts: excavator buckets, a locomotive diesel engine,
transformer radiators, anchors and chain, hydraulic cylinders, turnout frogs and switch points. The geometry and render scenes are in
`flatloads2.py`; the pack entries (pieces, colours, listing copy and the listings sheet's extras) in
`loads2.py`, which `packs.PACKS` merges in; zip names in `loadnames.py`, which `assembly.ZIPNAME`
reads. What they added to the rules:

- Print a stack upside down when its top is the big flat face: lumber and wrapped bundles, piggyback
  trailers (roof on the plate, running gear growing up from the floor), double tees (flange down),
  The base colour is then the load and the change colour what sits on top (stickers, dunnage, black
  running gear). `flatloads2.flip` turns a display pose over.
- Split a piece rather than overhang it. Cable drum flanges print flat and the cable barrel upright;
  the truss sides and blade fixtures print flat and stand on edge; the wind blade prints in three
  pegged sections (peg and socket on the flat side, the socket open to the plate).
- Round things standing on edge (tires, wheels, wheelsets, mine-car and tractor wheels) stand on
  45 degree keels in their own colour; a keel under a tire reads as its chock. A tire that prints
  upside down hangs on `_wheel_keel` up to the plane above it, out of sight under the body.
- A bore whose wall is thinner than 0.41 r (48 in concrete pipe) cannot take a full 45 degree
  point: stop the point 0.6 mm under the outside in a flat bridge.
- A lying round body rides one cradle web (`_cradle`) its whole length. Three short cradles under
  the column left the shell spanning 57 mm between them.
- Stack bigger under smaller (crushed cars), so nothing overhangs the piece below by more than a
  ledge; upper pieces stack on the one below at most 0.3 mm off.
- Every piece that touches the plate with less than about a third of its footprint gets the bed
  sheet; the crates and tie rows came out at 9 to 29 % without it.
- Stencils on a face overlap it by 0.05 mm (a stencil only touching the face is a separate part).
  Crate stencils get a plain panel above a mid batten, clear of the diagonal brace.
- Cradles cover the whole body, heads and doors included, and anything hung on its side (a water
  column) comes down into the shell on a 45 degree gusset. A hollow end (a column's skirt) is a
  recess a couple of millimetres deep, not a tunnel; a 27 mm round tunnel has no support at its top.
- Features under 0.8 mm across (lifting loops, lugs, a steering-wheel rim) are dropped by the slicer,
  which leaves what sits on them in the air ("Empty layer" in its warnings). Make them 0.8 to 1 mm.
- Check with `lint.overhangs` on every piece: the big spots should all be bridges under 30 mm
  (bundle bottoms between dunnage, bellies between tracks, a culvert's roof), and anything else is
  a fix.
- Never read a finished mesh back in as a manifold3d solid (`Manifold(Mesh(...))`) on its way to a file: the
  library "tidies" nearly flat triangles and bends the piece (the wood tie bundles lost up to 12 % of a
  layer). Move points with `warp_batch` (`kit.unmid`) and cut with `bambu._cut`. `tools/mastercheck.py`
  compares every released file with its model, layer by layer.
- Nothing missing: `python3 tools/emptycheck.py <pack>` lists every section or solid that came out empty.
  A profile drawn clockwise (`CS([points])`) has no area, so its part is simply not there, and the strength
  and floating checks still pass. Draw profiles with `core.poly`, which takes them either way round.
- No floating regions: `python3 tools/floatcheck.py <pack>` (`lint.floating`) finds any patch of a
  layer with nothing under it, which Bambu Studio warns of ("has floating regions"). The owner hit it
  on the propane tanks: the cradle web between its openings started in mid-air over the bed sheet,
  and an opening sat right over the middle timber, so the tanks didn't touch it. Each of these
  started on air and was fixed in v1.1:
  - a web or cradle between openings: land it on a runner, and keep openings off the timbers;
  - anything hanging below a shaft past its cradle (a rod eye, a coupling flange, a collector ring,
    a tubesheet, a floating head): a keel or cradle of its own, on a cross member;
  - a tilted flange (column nozzles): a 45 degree collar under it, from the neck;
  - flanges standing off the end of a bank (radiator headers): put them against the end panel;
  - lugs and cleats low on a wheel or tire: taper the cleat's root, and leave the tread uncut where
    the saddle carries it;
  - a keel whose tip lands in the gap between two logs: run it down to the log beneath;
  - band straps beside a stack or over a void: run them into the stack or the joint.
  `keel()` puts a 1.6 mm stem where its two tangents cross (a small body high up); the bowtie it
  made pinched to a point, and the slicer drops a neck that thin.
- Keep a piece lower than it is wide, on timbers that run the full width. The pony truss's floor-beam
  bundle stood two layers high (19 mm tall, 10.5 mm wide, 56 mm long) on three 2 mm timbers, 162 mm2
  on the plate, and its ends lifted off the plate as it cooled, brim or not (the owner's photos,
  November 2026). One layer of six beams on four full-width timbers: 10 mm tall, 24 mm wide,
  1,165 mm2 on the plate. Stiff, long stacks (beams, plate) pull hardest.
- No weak connections, anywhere (the owner, November 2026: "fix everything that has weak connection").
  `python3 tools/strength_audit.py [pack]` checks every piece in its print orientation and flags:
  taller than its base is wide (over 1.2) with under half its shadow on the plate; under 40 mm2 on
  the plate for a slender piece (or one touching with under 70 % of its base); a neck under 15 % of
  the layer above it in the bottom 4 mm (the join to the base, dunnage or stand); floating regions.
  What fixed the first audit (46 pieces flagged, none now):
- Slim legs (December 2026): a piece that starts on thin separate legs, tied together only high up, wobbles or comes loose while it prints,
  and the strength audit does not see it. `tools/legcheck.py <building>` lists them from the exported pieces. Turn the piece over so it starts
  on the part that ties the legs (Lockridge's door shell), tie them lower down (the foundry's arcades), or give each a rib (the theatre's shop piers).
  - posts are built onto their fence runs or railings, and gate posts onto the gate, so no post
    stands alone on 6 to 9 mm2 (as the porch posts are one piece with the porch top);
  - slender uprights stand on a thin footing (0.4 mm): lamps, headstones, obelisks, a root mound
    under the dead trees, a board under the Christmas tree stands;
  - a tree's lowest boughs come down to its stand at 45 degrees, not on a bare trunk;
  - a fence with no colour change prints lying on its face;
  - racks stand on sill frames and solid piers, not four thin posts;
  - dunnage 2.4 mm wide or more, spaced under about 25 mm; webs and flanges 0.8 mm or more;
  - nothing below the base plane (the culvert headwall's collar dipped 0.1 mm under it, so the plate
    got only that sliver).

## Fine-nozzle loads: the locomotive engine (`locoengine.py`, November 2026)
The owner asked for a "very detailed, very realistic" locomotive engine load and accepted a finer
print for it. It is made for the **0.2 mm nozzle at 0.10 mm layers**: detail down to 0.4 mm
(two 0.22 mm lines), bolt heads 0.4 mm across, pipes 1.4 mm and up.
- Register such a load in `loadnames.NOZZLE` and `loadnames.LAYER`. Then `packs.export` slices it
  with `slicer/bambu_like_0.2.ini` and exports at its layer (`kit.unmid` nudges faces off the
  0.05 + 0.1 k slicing planes, 0.03 mm), `bambu.write_project` uses `bambu/p2s_profiles_0.2.json`
  (Bambu Studio's "Bambu Lab P2S 0.2 nozzle", "0.10mm Standard @BBL P2S 0.2 nozzle" and each
  filament's "0.2 nozzle" preset; `python3 bambu/snapshot.py <BambuStudio checkout> 0.2`; PLA Wood
  has no 0.2 preset and falls back to Generic PLA), and the audits use its layer and a 0.4 mm thin
  limit. Colour changes still sit on the 0.2 grid (the kit asserts it), so they suit both.
- Their Bambu projects are for the H2C (`<Name>_H2C_v1.0.3mf`, bambu/h2c_profiles_0.2.json, snapshot
  `h2c-0.2`): two extruders, so the per-extruder settings keep both values (the template is an H2D
  project, the H2C's sibling), a purge matrix per extruder, and `filament_map_mode` Auto For Flush so
  Bambu Studio picks the extruder for each filament. bambu/check_project.py checks both machines.
- Prototype: the 16-cylinder two-stroke of the 3,000 hp 1970s road diesels and its main generator, on
  a steel skid over timber blocking. Generic, no maker's name. Four pieces, four colours: skid
  (Cocoa Brown, Black above the timbers), engine (Gray), turbocharger (Iron Gray Metallic), generator
  (Black). They peg together: four pegs on the skid beams into the engine's mounting flange, a
  teardrop spigot on the flywheel housing into the generator's flange, two pegs on the turbo platform.
- What makes it read: the repetition done right (16 crankcase doors with dog bars, 16 air box
  covers, 16 top-deck covers with raised panels, hinges and pulls, 16 exhaust elbows, a collar at
  every cylinder on both water manifolds), the exhaust manifold standing proud down the V in
  flanged sections with heat-shield plates, and a busy accessory end (pumps with bolt rings and
  risers, lube pump, governor, strainer) under the turbo on its 45 degree support.
- Print poses: engine upright on its full-length mounting flange (no oil pan hanging below the
  mounting face: anything under the beams' line would be a cantilever); generator standing on its
  engine flange (every round part a circle in the layer; feet run the full length from the flange,
  and every boss on its side has a 45 degree engine-side face); turbo upright on a pedestal with
  45 degree keels under its housings; skid flat. Horizontal pipes are teardrops, and a pipe on a
  ledge is filled to the wall (a pocket under it sealed into a void).
- First print (the owner, November 2026): "the motors turned out really good". The 0.2 mm detail
  holds up; build the next showpiece loads to this standard.
- A small part that stands on a small base should carry its own foot, not rely on the slicer's brim (v1.5: the owner's
  brims never attached, at any setting). `turbo_print`: a 0.2 mm sheet reaching 4.5 mm out all round, part of the solid,
  scored 0.5 mm wide along the base so one 0.10 mm layer holds it: it snaps off. Mark the piece `foot=True` so the Bambu
  project turns the brim off. The scene shows the piece without it.
- Things that went wrong on the way: the turbo's ducts to the aftercoolers floated when the turbo
  printed alone (they are now saddles on the engine, cut to the compressor's shape); timber grain
  grooves under the cross members sealed into voids; the closed-up bed sheet left scalloped edges
  between the timbers (two straight runners under the beams instead).
