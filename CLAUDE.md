# HO Victorian buildings: the owner's rules

These are the owner's own directions and fixes, collected from the whole project. Follow them on
every building. Construction standards are in `hoarch/NOTES.md`, and the building list and
uniqueness tables are in `hoarch/COLLECTION.md`.

## Product
- The models are sold printed and finished (eBay; HO houses have sold for $100+ plus shipping).
  They have to be really good. Nothing bland, easy or "anyone can make it". No typical
  AI-model look.
- Scale is HO (1:87.1). There are no lights inside and no removable roof, for now.
- The owner paints and colours the models. Label the files with the colours in the render.
- The colour schemes so far are liked. Keep that approach.

## Printing
- Printers: Bambu Lab H2C, P2S and P1S (the P2S and P1S have a 256 x 256 bed), and a
  Snapmaker Artisan. Layers are 0.20 mm preferred, 0.16 mm at the finest.
- A showpiece where realism matters most may use the 0.2 mm nozzle at 0.10 mm layers (the owner,
  November 2026, for the locomotive engine load). Register it in `hoarch/hoarch/loadnames.py`
  (NOZZLE, LAYER) so it is sliced, audited and given a Bambu project for the 0.2 nozzle: for the
  H2C (the owner, November 2026: "make them for the h2c printer"; bambu/h2c_profiles_0.2.json).
- H2C nozzles the owner has: 0.2, 0.4, 0.4 HF, 0.6, 0.6 HF, 0.8, 0.8 HF. The H2C prints several
  materials in one job. Mixed nozzle diameters in one job (detail on the 0.2, the body on a bigger
  nozzle) came to Bambu Studio 2.9.2 (24 Nov 2026) for the H2D, H3C and P3C; the H2C was promised
  but not yet in it (resources/info/multi_nozzle_rules.json). Use it for the fine loads when it lands.
- A house should fill the P1S/P2S bed. Make buildings big, not skinny.
- Plates:
  - Single-colour plates, so a part prints on any printer.
  - A part may be two colours, as long as that is only one colour change (a filament change at
    one layer height). Waste is negligible. The Ashby Villa windows were done this way.
  - Single-colour parts are fine too when they're easy.
  - Count colour changes per part, not colours.
- Supports:
  - None, except under window and door frames.
  - No support squiggles inside eaves or under trim.
- No slicer brims: the owner's brims never attach, at any setting (December 2026, the locomotive engine's
  turbocharger). A part that is tall for its foot gets a wider base, or a thin peel-off foot built into the
  part itself (`hoarch/NOTES.md`). The owner does not want such a part split.
- Window glass needs at least 2 layers; one layer lets light through.
- Everything in front of the glass (sash bars, door leaves, rails, panels) needs at least 4 layers over
  it; at 1-2 layers the glass colour showed through the Ashby's doors.
- Porch posts are round, not boxy, and printed upright. A post printed on its side comes out
  glossy on one face and boxy on the other.

## Construction (like the pink house)
- Walls: one part for the whole first floor, one part for the whole second floor.
- Use stacking slices. Put layered trim between the main parts (floors, roof, porch):
  multiple eave and ornament layers.
- Cornices:
  - A cornice between every level, including under the roof.
  - Each cornice is built from several parts in several colours.
  - Never the same design on two buildings. It should look expert, not generic.
  - Double eaves are welcome for more detail.
- Porch floors are slotted boards (planks), with extra detail (blocks and so on) like the pink
  house.
- Porches are built like the pink house: the posts are one piece with the porch top (roof,
  beams, railings), so no post is glued on its own; pegs under the posts drop into the floor.
- Every part needs a surface that is easy to glue. Super glue leaves a crust, so small pieces
  (posts, finials, little accents) must not hang on a tiny glue spot: join them to a bigger
  part, or give them a flat face, a socket or a peg.
- V-shaped gable trim (bargeboards like the Marigold's): solid ties between the accents
  (flowers, scrolls, medallion, finial) so nothing breaks off.
- Windows and doors:
  - Frame and glass/inlay are one part (a plug plus a frame), with supports under the frame.
  - Frames must fit into the window openings.
  - Windows must not fill a storey's whole height or a wall's whole width.

## Style and uniqueness
- Every building is unique. Never reuse wall skins, porch parts, trim, cornices or anything
  else between buildings.
- Wall skins:
  - Prefer lined paneling (lap siding).
  - No "U"-shaped (fish-scale) shingle panels.
  - Offer more brick options.
- Window frames and doors are where the ornament goes to the next level:
  - Flowing, not boxy.
  - Upper and lower frames differ.
  - Doors and door frames extra ornate and unique.
- Detail has to be unique and cool, not the easy way.
- No white picket fences.
- Towers and cupolas:
  - Big enough that their windows aren't tiny.
  - Windows as a real tower of that style would have them, realistic in number, size and
    shape (the owner, October 2026). The Rosecroft's crown, a ring of glass, was the one that
    had too many.
  - A porch round a tower is liked.
- Layouts must be new too, not just the trim:
  - Start each new house from a real building's plan and massing: plan shape, roof form,
    towers, porches, the ground it stands on.
  - No two houses share a layout. The same box with a corner tower, a front porch and new
    ornament is not a new house.
  - Every batch balances building on what's done with genuinely new real-world architecture.
  - Show plain massing renders (no ornament) for review before detailing.

## Fixes already asked for (don't regress them)
- The Ashby floors were 35-40% smaller than the pink house. All houses were too skinny and
  are now the house-size standard.
- Rosecroft:
  - Widen it and give it a bigger cupola.
  - Put a porch round the tower.
  - Crown: fewer windows, with visible frames.
- Larkspur:
  - The round dormer turret was too small and weird; it is now a gabled dormer.
  - The gable window must not be covered.
- Camellia: fewer tower windows; the gable window must not be covered.
- Marigold: no bicycle.
- Wisteria: fewer porch posts.
- Houses 91-100 (the grand batch) reused one chassis: a rectangle, the mansard batch's roof
  generator or a flat deck, a corner tower and a front porch, with only the ornament new.
  Don't repeat that.
- Cornice brackets are solid and 1.6 mm thick. No hole goes through a bracket; a sunk eye
  is fine. The Camellia's pierced 0.8 mm ring brackets printed as strings.
- Flatcar loads: no whole vehicles (tanks, military trucks, excavators, dozers, crawler tractors);
  they don't look good. Parts loads are good (buckets, engines, cylinders, wheelsets and so on).
- Flatcar loads must be realistic (the owner, December 2026, on the attractions batch: "i dont really like these
  loads... there not realistic ... in the future lets focus on realistic loads"). Model freight a railroad really hauls:
  industrial, railroad, oilfield, power, construction and farm equipment parts, the way it is really blocked and tied
  down. No novelty loads (toys, holiday figures, animals, fantasy). Start each new load from a real shipment.
- No weak connections in any model (November 2026). The pony truss's floor-beam bundle, two layers
  high on three small timbers, lifted off the plate even with a brim:
  - keep pieces lower than they are wide, on full-width timbers;
  - no post or slender piece standing alone on a tiny base;
  - no thin join at the dunnage or stand;
  - no floating regions (Bambu Studio's warning).
  Check with `tools/strength_audit.py` and `tools/floatcheck.py` before every release.
- Zips are versioned (`<Name>_Print_Files_v1.1.zip`). Every update adds a line to
  `hoarch/hoarch/versions.py` and bumps the version.

## Working with the owner
- Show a render before going all in; the owner reviews renders and asks for revisions.
- Include a rear view in every building's renders, so parts at the back (a kitchen ell's
  three-sided cornice, say) have a picture to match against.
- Provide finished print files as zips, and each building as a Bambu Studio project for the P2S too
  (`python3 -m hoarch.bambu <key>` after packaging): every plate laid out, coloured from the owner's
  spools (hoarch/bambu/filament_library.json, pasted from Bambu Studio's Filament Manager). Rebuild
  it with every release. The 0.2 mm nozzle loads get an H2C project instead (`<Name>_H2C_v1.0.3mf`).
  - Two-colour pieces are cut into coloured parts, each with its own filament, so the AMS changes
    colour by itself. The owner must not have to paint changes in by hand.
  - The windows' glass colour runs two layers into the frame, so the glass bonds to the frame.
- Once a new version is sent, delete the old version, so only the current zip for each
  building is kept (a combined zip holding superseded versions goes too).
- Get a few pilot buildings right before rolling a change across the collection. Don't pile
  fix on fix across every model at once.
- Mind usage limits and keep working between them.
- Use other agents freely, and keep moving (the owner, December 2026: "feel free to spin up other agents to help
  complete tasks. You dont need to wait or ask my permission. just get er done"):
  - Start agents for parts of a job that can run side by side, without asking first.
  - Don't stop for a go-ahead on work the owner has asked for. Show renders as they are ready and carry on; the
    owner says so if something should change.

## References (private study only)
- The MakerWorld kits are:
  - the pink Victorian house;
  - the Italianate / "Victorian 2" house;
  - the tan Victorian house;
  - the Opera House.
- Also: the owner's Ashby Villa colour split, and the owner's photos.
- The kits' licenses forbid sharing derivatives. Keep any study of them out of git
  (`hoarch/study/` is git-ignored) and never publish it.
