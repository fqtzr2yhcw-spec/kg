# Heavy equipment and construction flatcar loads (12 planned), for the 0.2 mm nozzle

The owner, December 2026: "in the future lets focus on realistic loads", then "Start the pilots". So every load here is
freight a railroad really carries, sized from published specifications where they could be found, and blocked, banded and
chained the way it ships. Same print standard as the batches before it: the 0.2 mm nozzle at 0.10 mm layers, pieces in their
colours with at most one change each, no supports, no weak connections, no floating regions, H2C projects, generic
equipment with no maker's name, model number or mark. Parts, no whole vehicles.

The geometry is in `hoarch/flatloads10.py` (tie-down chains, dump body), `flatloads10b.py` (dozer) and `flatloads10c.py`
(crane boom); the pack entries are in `hoarch/loads10.py`.

| # | Load | What is in one sale | Car | Status |
|---|------|---------------------|-----|--------|
| 1 | Haul Truck Dump Body Load | The ribbed body on timbers with its cab canopy, the rear axle, a skid of hoist cylinders and struts, two chain sets. | 60 ft flat | v1.0 (`dumpbody`) |
| 2 | Dozer Blade and Tracks Load | A 22 ft U-blade, both track assemblies in chocks under chains, the ripper with its shanks pulled, the push arms. | 50 ft flat | v1.0 (`dozer`) |
| 3 | Crane Boom Load | Heel, insert and head sections on dunnage under chains, the hook block and headache ball, coiled pendants. | 50 ft flat | v1.0 (`craneboom`) |
| 4 | Mining Shovel Dipper Load | planned | | |
| 5 | Dragline Bucket Load | planned | | |
| 6 | Excavator Boom and Stick Load | planned | | |
| 7 | Tower Crane Load | planned: mast sections, slewing ring | | |
| 8 | Wide-Flange Beam Load | planned | | |
| 9 | Tunnel Lining Segment Load | planned | | |
| 10 | Corrugated Culvert Load | planned: nested pipe | | |
| 11 | Combine Corn Head Load | planned | | |
| 12 | Bundled Rail Load | planned | | |

What the sizes rest on (searched December 2026):

- **Dump body.** Published figures for 55-ton rigid haul trucks: inside body length 20.5 to 21 ft, inside width 12 ft, overall
  canopy width 4,393 mm (14 ft 5 in). The model follows these. No photograph of a dump body on a flatcar was found in the search; a
  load that wide needs a railroad's clearance, as other wide loads do.
- **Dozer.** The biggest dozers are shipped on flatcars with the blade, push arms and ripper taken off. A U-blade of that class is
  just under 21 ft wide and 7 ft high in one source and 20.8 ft in another; the model is 22 ft over its turned-forward wings.
  Shipping the track assemblies apart from the tractor is what a full teardown for a mine does; their size is estimated.
- **Crane boom.** Makers list 10, 20 and 40 ft inserts, shipped with their pendant straps on them. The 4 ft 5 in square section and the
  hook block's size are estimates for a crane of about 100 tons.
- **Tie-down.** The railroads' open top loading rules call for blocking and chains with secured binders on machinery.

How they print and go together:

- The **chains** (`chain_flat`, `binder`, `over_chain` in `flatloads10.py`) print flat, links lying and on edge in turn on a core that ties
  them. The tall ones stand up over a load, their stake pocket plates glued to the deck's edge. Any later load can use them.
- The **dump body** prints upright: every rib stands on its own timber, so the floor only bridges 9 mm between ribs, and the sides start
  up at 45 degrees. The canopy would hang 24 mm forward, so it prints upside down and drops over two pegs on the front wall.
- Each **track** prints on its side as a ring of shoes and chain, and the yellow **roller frame** drops into it, flush on the table.
- Each **boom section** prints as an open trough, laced on three faces, and its fourth face prints flat and drops in between the
  end posts. The tapered sections lie on their sides, so both faces are flat. Gussets either side of the lacing nodes cut the
  rim's bridges to about 7 mm.

Found by the checks before release: gusset tips floating under the boom's lacing nodes; ears floating behind the blade; the blade's
mitre cut on the wrong side; the canopy and the heel's lid running into what they glue to; lacing tubes standing 0.1 mm above the rim
under the lids; a boom insert with too little section in its side lacing. `tools/scenecheck.py` (new: every piece against
every other in the assembled scene) then found the push arms' skid in the blade's timbers, the heel's lugs in the insert's, a chain's
binder in the boom, and a second track drawn as a mirror image that the print files didn't have: there is a left and a right roller
frame now. Run it on every new load before rendering.

None of these has been test printed yet.
