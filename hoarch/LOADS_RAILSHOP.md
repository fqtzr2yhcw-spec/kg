# Railroad shop and locomotive parts fine-detail batch (December 2026)

Seven flatcar loads for the 0.2 mm nozzle at 0.10 mm layers on the H2C (H2C Bambu projects), FDM only. Parts
loads only: the owner's rule is no whole vehicles as flatcar loads (CLAUDE.md), so the first idea for this batch,
military vehicles, was dropped. Built to the Dec 17 2026 catalogue rules: each load fills most of a 40 ft car,
comes in pairs or sets, has a bold colour over a wood base (one colour change) and reads at thumbnail size.
Every piece stands on its own planked skid and cribbing; wheeled pieces sit in notched cross timbers so the
bottom 4 mm passes the neck check.

Code: `hoarch/fine/railshop.py` (subject `railshop` in `hoarch/fine/names.py`).
Check: `.venv/bin/python tools/fine_check.py railshop` (0 problems at release).
Release: `sh tools/fine_release.sh railshop 24`; deliver `sh tools/fine_deliver.sh railshop Railroad_Shop`.
Not test printed yet.

| Key | Item | Pieces per sale | Colours | Price |
|---|---|---|---|---|
| `tmcombos` | Traction Motor Combos Load (motor on wheelset) | 6 | Titan Gray over wood | $21.99 |
| `loctrucks` | Locomotive Truck Pair Load (three-axle) | 2 | Black over wood | $24.99 |
| `loctanks` | Locomotive Fuel Tank Pair Load | 2 | Maroon Red (red oxide) over wood | $19.99 |
| `cabshells` | Locomotive Cab Shell Pair Load (wide cab) | 2 | Red over wood | $24.99 |
| `cylsaddle` | Steam Cylinder Saddle Castings Load | 3 | Iron Gray Metallic over wood | $24.99 |
| `pilotplows` | Pilot Snowplows Load (nested pairs) | 4 (8 plows) | Sunflower Yellow over wood | $19.99 |
| `turbos` | Locomotive Turbochargers Load | 4 (8 turbos) | Silver over wood | $19.99 |

Not repeated from the catalogue: freight car wheelset, truck side frame and bolster, steam driver, locomotive
boiler, locomotive diesel engine and generator loads.
