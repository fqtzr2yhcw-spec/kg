# Drop-in loads, bridge parts and waterfront (December 2026)

Built from the Dec 17 2026 demand review: hopper and gondola loads (~160 eBay sales a month, almost none 3D printed),
then bridge parts (the biggest 3D-printed HO seller), plus a boat pier and dock Ken asked for. Fewer, stronger designs:
one bold colour each that fills the car, renders reviewed and revised before release.

Code: `hoarch/fine/dropin.py`, `hoarch/fine/bridges.py`, `hoarch/fine/waterfront.py` (subjects `dropin` and `bridges` in
`hoarch/fine/names.py`). These are **0.4 mm nozzle, 0.20 mm layers, P2S projects** (names.STANDARD), except the bridge
shoes (`shoes`, names.FINE_KEYS) on the 0.2 mm nozzle and the H2C.

Release: `sh tools/fine_release.sh dropin 24` and `... bridges 24`, then `tools/series_listings.py dropin bridges`.

## Drop-in loads (sold two to a sale)

| Car family (key suffix) | Inside size at the rim used | Designs |
|---|---|---|
| 34 ft 2-bay offset/rib-side hopper (34) | 112.0 x 30.6 mm | coal, ballast, iron ore |
| 40 ft 70-ton 3-bay offset hopper (40) | 137.0 x 30.6 mm | coal, ballast, limestone |
| 100-ton 3-bay open hopper (100) | 150.0 x 33.8 mm | coal, limestone, iron ore |
| 41 ft steel gondola (41), 13 mm deep | 143.0 x 31.6 mm | scrap, old crossties |
| 52 ft 6 in mill gondola (g52, 52), 11.5 mm deep | 181.0 x 31.6 mm | coal, scrap, old crossties |

The sizes are estimates from prototype inside dimensions less a model's walls (`CARS` in dropin.py). Each insert is
0.3 mm a side smaller. **Re-size after a test fit**: change the car's L, W (or gondola depth) in `CARS` and re-release
that family with `force`.

Hopper inserts: heap over a top plane at the rim, a 4 mm body below it with 45 degree chamfered ends that settle on
the end slope sheets. Gondola inserts: a block on the floor, its top plane 1.2 mm under the rim. All have a 2 mm
toothpick hole near one end to lift them out.

## Bridge parts and waterfront

- Cut stone U abutments (pair), deck girder (backwall 23 mm over the seat) and through girder (7 mm).
- Board-formed concrete abutments (pair), splayed wings, same two backwall heights.
- Cut stone pier with cutwaters; round-nosed concrete pier. Seat 45 mm over the footing, the same as the abutments.
- Bridge shoes pack: 4 fixed, 4 rocker (0.2 mm nozzle).
- Boat pier and floating dock: timber pier on 14 piles (creosote black below the caps, gray-brown above), floating
  dock with two finger slips (white floats), aluminium gangway.

Seats are 60 mm wide (stone: a 46 mm notch between the wing walls), for single-track bridges up to 40 mm wide.
