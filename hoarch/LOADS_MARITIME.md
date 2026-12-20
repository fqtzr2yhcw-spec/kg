# Ship and maritime fine-detail batch (December 2026)

Fifteen designs for the 0.2 mm nozzle at 0.10 mm layers on the H2C (H2C Bambu projects), FDM only. Built to the
Dec 17 2026 catalogue rules: each load fills most of the car, comes in pairs or sets, has a bold colour against a
wood base (one colour change), and a silhouette that reads at thumbnail size. Not repeated from the catalogue: the
Ship Propeller Load (`propeller`), Ship Anchor and Chain Load (`anchor`), the Boat Pier and Floating Dock
(`boatpier`) and the lighthouse keeper's house (The Marisol).

Code: `hoarch/fine/maritime.py` (subject `maritime` in `hoarch/fine/names.py`).
Check: `.venv/bin/python tools/fine_check.py maritime` (0 problems at release).
Release: `sh tools/fine_release.sh maritime 24`; listings `tools/fine_listings.py maritime`;
deliver `sh tools/fine_deliver.sh maritime Ship_and_Maritime`. Not test printed yet.

| Key | Item | Kind | Car / size | Price |
|---|---|---|---|---|
| `buoys` | Channel Buoy Load (2 red nun, 2 green can) | Flatcar load | 40 ft flat | $19.99 |
| `hullblock` | Ship Hull Block Load (port and starboard) | Flatcar load | 40 ft flat | $21.99 |
| `marinediesel` | Marine Diesel and Reduction Gear Load | Flatcar load | 50 ft flat | $24.99 |
| `rudder` | Ship Rudder and Tailshaft Load | Flatcar load | 53 ft flat | $19.99 |
| `kortnozzle` | Kort Nozzles Load (3) | Flatcar load | 40 ft flat | $18.99 |
| `windlass` | Anchor Windlass and Mooring Winch Load | Flatcar load | 40 ft flat | $21.99 |
| `pilothouse` | Towboat Pilothouse and Stacks Load | Flatcar load | 40 ft flat | $22.99 |
| `scotchboiler` | Scotch Marine Boilers Load (2) | Flatcar load | 40 ft flat | $21.99 |
| `cutterhead` | Dredge Cutterhead and Pontoon Pipe Load | Flatcar load | 50 ft flat | $22.99 |
| `whirley` | Dockside Whirley Crane (kit, about 190 mm tall) | Scenery | portal spans one track | $44.99 |
| `rangelight` | Channel Range Light Towers (pair) | Scenery | 88 and 58 mm tall | $24.99 |
| `fishhouse` | Fish House on Pilings | Scenery | 66 x 48 mm | $29.99 |
| `dockgear` | Dock Hardware Pack (19 pc) | Detail pack | | $12.99 |
| `lobstergear` | Lobster and Fishing Gear Pack (7 pc) | Detail pack | | $12.99 |
| `shipyard` | Shipyard Keel Blocks and Steel Pack (6 pc) | Detail pack | | $11.99 |

Notes:
- Whirley crane: the two portal side frames print flat and glue to the ends of the portal deck (glue faces 36 x 4 mm);
  the house sits on the roller path, the boom pins in the foot lugs at any angle. Portal clearance 62 mm over the
  rail, crane rails 64 mm apart.
- Fish house and range towers stand on their own bases (the fish house on a 4.2 mm water base the pilings rise from)
  so the bottom layers pass the neck check; trim or bury them in a water pour.
- Buoy numbers are raised seven-segment numerals (4 on the nuns, 3 on the cans).
