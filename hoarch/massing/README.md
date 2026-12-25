# Massing models

Plain grey volume studies for reviewing a building's layout (plan shape, roof form, towers,
porches, the ground it stands on) before any ornament is drawn.

    cd hoarch
    PYTHONPATH=. python3 massing/pilot_a.py massing out/massing/pilot_a
    PYTHONPATH=. python3 -m hoarch.render --npz out/massing/pilot_a.npz \
        --palette out/massing/pilot_a_palette.json --views hero,front,rear,aerial --out out/massing/pilot_a
    python3 massing/sheet.py out/massing/pilot_a out/massing/Pilot_A.png "Title" "note|note"

- `pilot_a.py`: a Shingle Style house under one great gable (after the W. G. Low House and
  Kragsyde).
- `pilot_b.py`: a Federal brick house in a standing Gothic skeleton with a carriage-arch link
  and a matching barn (after the Wedding Cake House).

New-layouts batch, houses 103 to 114 (each after a real building's plan and massing):

- `marisol.py`: a lighthouse keeper's house, the light tower out of the middle of the roof (Point Fermin).
- `fevre.py`: a hillside house set into a slope, a walk-out stone storey toward the street (Galena).
- `bethel.py`: three camp-meeting cottages on an arc round a green (Oak Bluffs).
- `piney.py`: a dogtrot, two log pens and an open breezeway under one roof (Sam Houston's Woodland).
- `marigny.py`: a camelback shotgun double (New Orleans).
- `paloma.py`: a Monterey Colonial adobe, balcony on three sides, wings round a courtyard (Larkin House).
- `severn.py`: a five-part Palladian house (Hammond-Harwood House).
- `raquette.py`: an Adirondack great camp lodge with stacked gable balconies (Sagamore).
- `sebago.py`: a New England connected farm, big house to barn.
- `prow.py`: a flatiron block on a wedge-shaped lot (Gooderham Building).
- `laurel.py`: a water-powered gristmill on a creek bank with the miller's cabin (Mabry Mill).
- `ashgrove.py`: an estate gate lodge with the drive passing through it (Biltmore Lodge Gate).

City and factory batch, buildings 115 to 126 (the plan is `BUILDINGS_BATCH_CITY.md`):

- `ellery.py`: a textile mill built across its river on arches (Crown and Eagle Mills).
- `tannenbrook.py`: a brewery with three towers and a stock house by the track (American Brewery, Baltimore).
- `harkness.py`: an iron foundry, high nave and low aisles, a cupola house (Phoenix Iron Company foundry).
- `calloway.py`: a machine works under six saw teeth (Kawneer's Sawtooth Building, Berkeley).
- `lockridge.py`: a round-cornered department store (Carson Pirie Scott, Chicago).
- `aurelia.py`: a corner movie theatre with shops and a sign tower (Tower Theatre, Fresno).
- `halfway.py`: a highway filling station and cafe with two drive-under canopies (Tower Station, Shamrock).
- `donnelly.py`: two dumbbell-plan tenements over shops (New York's Old Law tenements).
- `dockett.py`: a terminal warehouse with a track through it (Terminal Warehouse, New York).
- `thistledown.py`: a storybook cottage with sagging roofs and a moat (Spadena House).
- `halloran.py`: a three-decker with stacked porches (Worcester, Massachusetts).
- `windward.py`: a Streamline Moderne house in three decks (Earl Butler House, Des Moines).

City, railroad and landmark batch, buildings 127 to 138 (the plan is `BUILDINGS_BATCH_TWO.md`):

- `corrigan.py`: a coal breaker stepping down over its loading track (Huber Breaker).
- `barlow.py`: a country grain elevator with its annex, tanks and drive shed (Penfield, Illinois).
- `merriam.py`: a streetcar powerhouse, two halls and two stacks (St. Louis, West Allis).
- `kestrel.py`: a salmon cannery on pilings (Kake, Alaska).
- `bowdry.py`: a county courthouse, a Greek cross with round corner porches and a clock tower (Waxahachie).
- `halcyon.py`: a stepped Art Deco company tower (Niagara Hudson Building, Syracuse).
- `jade.py`: a Chinatown corner bazaar with a pagoda tower (Sing Fat and Sing Chong, San Francisco).
- `toulouse.py`: a French Quarter corner with two storeys of iron gallery (LaBranche buildings).
- `tilden.py`: a wedge-plan junction station (Point of Rocks, Maryland).
- `ingersoll.py`: a lumber baron's mansion (Carson house, Eureka).
- `widgeon.py`: a six-sided lighthouse on iron legs (Thomas Point Shoal).
- `amberly.py`: a round barn with its bank, silo and milk house (Fulton County, Indiana).

They add `merge`, `tube`, `gallery`, `curl_roof` and `round_roof` to `mk.py`.

These use the "city batch helpers" at the end of `mk.py`: sunk windows with bars, cornices, flat roofs,
fire escapes, tanks, sagging roofs, strip windows. `finish()` prints the size and checks that nothing
floats and that the plan fits one bed. Anything added as `context` (a track, a boxcar, 20 mm figures)
renders blue, is there for scale only, and is left out of the size. `heroes.py` makes the contact sheet.

Each runs as `PYTHONPATH=. python3 massing/<key>.py massing out/massing/<key>`, rendered with
`--views hero,front,rear,aerial`.
