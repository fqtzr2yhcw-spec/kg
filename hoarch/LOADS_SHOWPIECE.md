# Showpiece flatcar loads (12), for the 0.2 mm nozzle: carnival, harbor, sawmill, science

The owner, December 2026, after the trades batch: "lets keep keep going here. these are awesome and there is never
enough". Same standard as the batches before it (LOADS_WORKS.md, LOADS_TRADES.md): the 0.2 mm nozzle at 0.10 mm
layers, pieces in their colours with at most one change each, no supports, no weak connections, no floating
regions, H2C projects, generic hardware only (no maker's, show's, service's or laboratory's marks). Parts and
machines, no whole vehicles.

Why these four lines: none of the 147 loads before them touches any of the four, and most sell a second time as a
scene (a carnival lot, a harbor front, a sawmill, the woods). A quick search (December 2026, asking prices only)
found no HO loads of carousel horses, band organs, buoys, lighthouse lenses, telescopes, radar dishes or cyclotrons.
Ride kits run about $30-38 and one circus flatcar was $64.95; a complete HO sawmill interior with brass machinery is
$369.95 and the common plastic sawmill kit about $95-105. Finding no competition is not the same as finding buyers:
list one load from each line first.

The geometry is in `hoarch/flatloads8.py` (carnival), `flatloads8b.py` (lighthouse and harbor), `flatloads8c.py`
(sawmill and logging) and `flatloads8d.py` (observatory and science); the pack entries are in `hoarch/loads8.py`.

| # | Line | Load | What is in one sale | Car | Status |
|---|------|------|---------------------|-----|--------|
| 1 | Carnival | Carousel and Band Organ Load | A band organ with its gold-carved front, six carved horses on two pallets, the mirrored centre casing, a rack of nine twisted poles. | 50 ft flat | v1.0 (`carousel`) |
| 2 | Carnival | Ferris Wheel Load | Six wheel panels stacked with their brace tubes, six seats on three skids in red, yellow and blue, the hub and engine, a ticket booth. | 50 ft flat | v1.0 (`ferris`) |
| 3 | Carnival | Roller Coaster Load | A three-car train, two curved track sections, the lift hill's drive with its chain. | 50 ft flat | v1.0 (`coaster`) |
| 4 | Lighthouse and harbor | Lighthouse Lens and Lantern Load | A Fresnel lens, its pedestal, the lantern room with its gallery, a pallet with the lamp, clockwork, two oil cans and the fog bell. | 40 ft flat | v1.0 (`lens`) |
| 5 | Lighthouse and harbor | Channel Buoy Load | A lighted bell buoy, two green cans (7, 9), two red nuns (6, 8), three sinkers with chain and shackles. | 40 ft flat | v1.0 (`buoys`) |
| 6 | Lighthouse and harbor | Salvage Diving Gear Load | A diving sphere, a recompression chamber, six copper helmets with a hand air pump, the diver's stage with hoses and weights. | 40 ft flat | v1.0 (`diving`) |
| 7 | Sawmill and logging | Sawmill Band Mill Load | A band headrig, eight circular saws in two stacks, three coiled band saws with the filer's block. | 40 ft flat | v1.0 (`bandmill`) |
| 8 | Sawmill and logging | Log Carriage and Edger Load | A log carriage on its track, a gang edger, the steam feed cylinder. | 50 ft flat | v1.0 (`logcarriage`) |
| 9 | Sawmill and logging | Steam Donkey Load | A steam donkey on its log sled, a pallet of rigging, a stack of cordwood. | 40 ft flat | v1.0 (`donkey`) |
| 10 | Observatory and science | Observatory Telescope Load | A refractor's tube, its equatorial mount, a glass mirror blank on its crib. | 50 ft flat | v1.0 (`telescope`) |
| 11 | Observatory and science | Radar Station Load | A tracking dish, its mount, a search antenna, three scope consoles with two receiver racks. | 50 ft flat | v1.0 (`radar`) |
| 12 | Observatory and science | Cyclotron Load | The cyclotron's magnet, three beam magnets on their girder, the control desk with four racks. | 50 ft flat | v1.0 (`cyclotron`) |

What assembles: only the band organ. Its front prints on its back, white ground with gold carving, and glues by its
whole flat back to the front of the case, between the wings.

How the rest prints whole:

- the carousel horses stand on their hooves and tails with the pole through the belly;
- the telescope's polar axis sits at 45 degrees, with the declination axis square to it, so neither hangs;
- the counterweights ride on the skid beside the mount;
- the tube, the chamber, the steam cylinder and the track lie on blocks up to their 45 degree line;
- the radar dish lies face up on its hub, its bowl's back a 45 degree cone;
- the search antenna stands on its cradle, its slats cut as grooves in one curved wall, front and back in turn;
- the buoys stand on their ballast rings.

Found on the way: a profile drawn clockwise comes out empty, and nothing else notices. The search antenna had no
reflector until it was looked at closely, and five rocketry loads had shipped without their inside frames (now v1.1:
`forward`, `tank`, `interstage`, `aftskirt`, `fairing`). `tools/emptycheck.py` finds these; run it before a release.
