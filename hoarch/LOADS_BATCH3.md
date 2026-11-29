# Batch 3: fine-detail flatcar loads for the 0.2 mm nozzle

The owner, November 2026: "Lets make a project batch of 30 freight and flat car loads that take
advantage of the .02 detail", after the locomotive engine load's first print came out "really
good". Then, after the pilots ("those are pretty cool"): "Maybe do like a batch of 10 oil field
loads. 10 batch of electrical power station and equipment. and a 10 batch of heavy industry
equipment".

Every load is made for the 0.2 mm nozzle at 0.10 mm layers (`loadnames.NOZZLE`, `LAYER`) and held to
the engine load's standard (NOTES.md, "Fine-nozzle loads"): detail down to 0.4 mm, pieces in their
colours with at most one change each, pegs or flat faces for every glue joint, no supports, no weak
connections, no floating regions. Parts loads only, no whole vehicles, and none repeats a load we
already sell. Each batch is built in groups of three or four, rendered and shown before release.

## 3A. Oilfield (10)

| # | Load | What it is, and what the 0.2 detail adds | Car | Status |
|---|------|-------------------------------------------|-----|--------|
| 1 | Blowout Preventer Load (`bop`) | Annular, double and single rams with stacked bonnets and operators, drilling spool with gate valves and dished handwheels; every flange studded and nutted; oilfield skid. | 40 ft flat | v1.0 |
| 2 | Wellhead Christmas Tree Load | Completed trees laid on steel saddles: master valves, studded flow cross, wing valve, adjustable choke, swab valve, tree cap with its gauge; every valve stem up with its handwheel. | 40 ft flat | v1.0 (`xtrees`) |
| 3 | Drilling Mast Section Load | Open-face land-rig mast sections: lattice of angle legs and lacing, racking board brackets, ladder, pin connections. | 50 ft flat | v1.0 (`mast`) |
| 4 | Pumpjack Load | A beam pumping unit knocked down: base with gearbox, cranks and counterweights; walking beam; horsehead; Samson post frames; pitman arms. | 60 ft flat | v1.0 (`pumpjack`) |
| 5 | Triplex Mud Pump Load | Drilling mud pump: three fluid-end modules with lugged valve covers, discharge manifold, pulsation dampener, relief valve, power end with bull gear cover and crosshead covers, AC motor belted down in a louvred guard, pony rods in open bays, on its skid; plus its centrifugal charging pump skid. | 40 ft flat | v1.0 (`mudpump`) |
| 6 | Drawworks Load | Rig drawworks: Lebus-grooved drum, two brake discs with calipers, split end housings, transmission and AC motor, eddy current auxiliary brake, walkway grating, on its skid. | 40 ft flat | v1.0 (`drawworks`) |
| 7 | Top Drive and Traveling Block Load | Top drive on its back on its guide dolly in a shipping skid (gearbox, motor and blower, swivel and gooseneck, rotating head, IBOPs, torque wrench), links and elevator beside it; six-sheave traveling block on its cheek with every groove showing; drilling hook on its back. | 50 ft flat | v1.0 (`topdrive`) |
| 8 | Frac Iron and Manifold Load | Missile manifold on its skid (headers on trussed stringers, fourteen outlets with plug valves and hammer unions, suction headers with butterfly valves) and two baskets of 10 ft frac iron with wing nuts at the ends. | 40 ft flat | v1.0 (`frac`) |
| 9 | Pig Launcher and Pipeline Valve Load | Pig launcher on its skid (barrel on three saddles, quick-opening closure, reducer, launcher valve with gear operator, kicker line) and two 24 in trunnion ball valves on skids. | 40 ft flat | v1.0 (`piglauncher`) |
| 10 | Production Separator Skid Load | Three-phase separator on its skid (saddles, ellipsoidal heads, inlet piping, manway, relief valve, back-pressure valve, sight glasses, level cage, dump valves, ladder, panel) and a gas meter run with its chart recorder. | 40 ft flat | v1.0 (`separator`) |

## 3B. Power station and electrical equipment (10)

Big round casings (the gas turbine, the steam rotor, the cask, the wind gearbox) print in two halves split
at their horizontal joint, as the real ones are built: each half lies on its joint face, so its outside is
a dome that needs no support, and the halves glue together on the joint's flanges.

| # | Load | What it is | Car | Status |
|---|------|------------|-----|--------|
| 1 | Gas Turbine Load | Industrial gas turbine casing in halves (joint lugs bolted, inlet cover, VSV rings, can ports blanked, exhaust diffuser, bleed pipes) in a shipping frame with four shaped saddles. | depressed-centre flat | v1.0 (`gasturbine`) |
| 2 | Steam Turbine Rotor Load | HP/IP rotor in halves with twelve shrouded, staggered blade rows, seal fins, journals and coupling, on a pedestal cradle; four stator diaphragm halves in a timber rack. | 50 ft flat | v1.0 (`stturbine`) |
| 3 | Hydro Turbine Runner Load | Francis runner on its crown on a cradle: fifteen twisted blades between crown and band, wear ring, hub cone; twelve wicket gates on a pallet. | depressed-centre flat | v1.0 (`hydro`) |
| 4 | High-Voltage Circuit Breaker Load | Three 145 kV dead-tank breakers on skids: tank, CT housings, porcelain bushings shed by shed (brown above the change), mechanism cabinet. | 40 ft flat | v1.0 (`breakers`) |
| 5 | Disconnect Switch and Insulator Load | Three crates of nine station post insulators with their steel frame; three disconnect switch phases banded on dunnage. | 40 ft flat | v1.0 (`switches`) |
| 6 | Transmission Tower Steel Load | Tapered lattice face panels printed flat (legs up), stacked on dunnage; two banded bundles of loose angles. | bulkhead flat | v1.0 (`towersteel`) |
| 7 | Capacitor Bank Load | Three capacitor racks on skids: posts and rails, two tiers of six cans with bushings, fuse clips, bus bar. | 40 ft flat | v1.0 (`capacitors`) |
| 8 | Cooling Tower Fan Load | Eight fibreglass blades on edge in a rack, the right-angle gear reducer with its drive shaft on a skid, the hub on a pallet. | 40 ft flat | v1.0 (`coolingfan`) |
| 9 | Spent Fuel Cask Load | Finned cask body in halves on four trunnions in a cradle, two impact limiters over its ends. | heavy flat | v1.0 (`cask`) |
| 10 | Wind Turbine Gearbox Load | Planetary gearbox in halves (main flange, stages, parallel stage, brake disc, torque arms with bushings, oil filter) on a yellow transport frame. | 40 ft flat | v1.0 (`windgearbox`) |

## 3C. Heavy industry (10)

| # | Load | What it is | Car | Status |
|---|------|------------|-----|--------|
| 1 | Steel Mill Ladle Load | Teeming ladle on a timber platform: tapered shell, twelve stiffeners, three bands, lip ring, lining and well block, trunnions, slide gate. | depressed-centre flat | v1.0 (`ladle`) |
| 2 | Mill Roll Load | A pair of work rolls with wobblers and paper wraps on cradles; a backup roll in its chocks. | 46 ft flat | v1.0 (`millrolls`) |
| 3 | Wire Rod Coil Load | Twelve standing coils, three to a pallet, every turn showing, banded through the eye. | 40 ft flat | v1.0 (`rodcoils`) |
| 4 | Yankee Dryer Load | Yankee dryer in halves (shell, ribbed heads, bolt circles, journals, steam joint) in a saddled frame. | depressed-centre flat | v1.0 (`yankee`) |
| 5 | Mill Engine Flywheel Load | A split flywheel's two halves on cribbing: flanged rim, joint pads and shrink links, elliptical arms, hub. | 40 ft flat | v1.0 (`flywheel`) |
| 6 | Jaw Crusher Load | Jaw crusher on its skid (side plates, jaws and teeth, eccentric shaft and bearings, toggle, tension rod) with its two flywheels loose. | 40 ft flat | v1.0 (`crusher`) |
| 7 | Tunnel Boring Machine Cutterhead Load | Cutterhead on edge in its cradle: muck openings and buckets, scraper teeth, centre and thirty face disc cutters. | depressed-centre flat | v1.0 (`tbm`) |
| 8 | Overhead Crane Load | Two box girders on dunnage, two end trucks on sills, the crated hoist trolley. | 60 ft flat | v1.0 (`crane`) |
| 9 | Rolling Mill Housing Load | A pair of cast mill stand housings laid flat on cribbing. (Took the place of the crane hook block, which would have repeated the oilfield traveling block and hook.) | 40 ft flat | v1.0 (`millhousing`) |
| 10 | Conveyor Equipment Load | Lagged head pulley with pillow blocks (in halves) on its skid; two pallets of 45 degree troughing idlers. | 40 ft flat | v1.0 (`conveyor`) |

## Built outside the three batches
- Steam Locomotive Driver Load (`drivers`), v1.0.
- Truck Side Frame and Bolster Load (`castings`), v1.0: a whole freight truck can't print in one piece
  without supports (its side frames hang below the axles), so it ships as castings, printed flat.

## Ideas for later (not in the three batches)
Diesel locomotive trucks (frames and wheelsets as separate pieces that peg together), traction motors,
couplers and draft gear, signal department load, locomotive scrap gondola, boxcar doors, airliner
fuselage sections, rocket motor segments, combine header, brewery fermenters, drill pipe.
