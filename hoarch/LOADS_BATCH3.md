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

| # | Load | What it is | Car |
|---|------|------------|-----|
| 1 | Gas Turbine Load | Combustion turbine in its shipping frame: split casing flanges with rows of bolts, inlet bell, exhaust diffuser. | depressed-centre flat |
| 2 | Steam Turbine Rotor Load | Turbine rotor with its rows of blades, stage by stage, on a shipping cradle with covers. | depressed-centre flat |
| 3 | Hydro Turbine Runner Load | Francis runner, curved blades between crown and band, on a cradle. | depressed-centre flat |
| 4 | High-Voltage Circuit Breaker Load | Three dead-tank breakers with porcelain bushings (shed by shed), current transformers, control cabinets. | flat |
| 5 | Disconnect Switch and Insulator Load | Substation air-break switches on their bases, crates of post insulators, switch operating mechanisms. | flat |
| 6 | Transmission Tower Steel Load | Lattice tower panels and crossarms in bundles: angle legs, lacing, bolted gusset plates. | bulkhead flat |
| 7 | Capacitor Bank Load | Racks of capacitor cans, each with its bushing, on steel frames with insulators. | flat |
| 8 | Cooling Tower Fan Load | Big cooling tower fan: hub and blades, gearbox, drive shaft, fan stack sections. | flat |
| 9 | Spent Fuel Cask Load | Nuclear spent fuel cask on its cradle: cooling fins, trunnions, impact limiters at the ends. | heavy flat |
| 10 | Wind Turbine Gearbox Load | Planetary gearbox with torque arms, cooling lines and oil pump, on its transport frame. | flat |

## 3C. Heavy industry (10)

| # | Load | What it is | Car |
|---|------|------------|-----|
| 1 | Steel Mill Ladle Load | Teeming ladle with trunnions, ribbed shell, refractory lip, slide gate. | depressed-centre flat |
| 2 | Mill Roll Load | Forged work and backup rolls with necks and bearing chocks, on cradles. | flat |
| 3 | Wire Rod Coil Load | Loose wound wire rod coils, every turn showing, with bands. | gondola or coil car |
| 4 | Yankee Dryer Load | Paper machine dryer cylinder: ribbed cast heads, bolt circles, journals. | depressed-centre flat |
| 5 | Mill Engine Flywheel Load | A split spoked flywheel in halves, bolted rim and hub joints, on cribbing. | flat |
| 6 | Jaw Crusher Load | Quarry jaw crusher: flywheels, pitman, toggle, ribbed frame. | flat |
| 7 | Tunnel Boring Machine Cutterhead Load | Cutterhead with disc cutters, muck buckets and spokes, on its frame. | depressed-centre flat |
| 8 | Overhead Crane Load | Bridge crane box girders with end trucks and a crated hoist trolley. | 60 ft flat |
| 9 | Crane Hook Block Load | Multi-sheave hook block, counterweight slabs, wire rope reels. | flat |
| 10 | Conveyor Equipment Load | Lagged head pulley with bearings, take-up pulley, racks of troughing idlers. | flat or gondola |

## Built outside the three batches
- Steam Locomotive Driver Load (`drivers`), v1.0.
- Truck Side Frame and Bolster Load (`castings`), v1.0: a whole freight truck can't print in one piece
  without supports (its side frames hang below the axles), so it ships as castings, printed flat.

## Ideas for later (not in the three batches)
Diesel locomotive trucks (frames and wheelsets as separate pieces that peg together), traction motors,
couplers and draft gear, signal department load, locomotive scrap gondola, boxcar doors, airliner
fuselage sections, rocket motor segments, combine header, brewery fermenters, drill pipe.
