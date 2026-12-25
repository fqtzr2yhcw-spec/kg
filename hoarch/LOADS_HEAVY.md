# Heavy equipment and construction flatcar loads (12), for the 0.2 mm nozzle

The owner, December 2026: "in the future lets focus on realistic loads", then "Start the pilots" and "Build the other nine". So every load here is
freight a railroad really carries, sized from published specifications where they could be found, and blocked, banded and
chained the way it ships. Same print standard as the batches before it: the 0.2 mm nozzle at 0.10 mm layers, pieces in their
colours with at most one change each, no supports, no weak connections, no floating regions, H2C projects, generic
equipment with no maker's name, model number or mark. Parts, no whole vehicles.

The geometry is in `hoarch/flatloads10.py` (tie-down chains, dump body), `flatloads10b.py` (dozer), `flatloads10c.py`
(crane boom), `flatloads10d.py` (shovel dipper, dragline bucket, excavator boom), `flatloads10e.py` (tower crane, building steel,
tunnel segments) and `flatloads10f.py` (culvert, corn heads, rail); the pack entries are in `hoarch/loads10.py`.

| # | Load | What is in one sale | Car | Status |
|---|------|---------------------|-----|--------|
| 1 | Haul Truck Dump Body Load | The ribbed body on timbers with its cab canopy, the rear axle, a skid of hoist cylinders and struts, two chain sets. | 60 ft flat | v1.0 (`dumpbody`) |
| 2 | Dozer Blade and Tracks Load | A 22 ft U-blade, both track assemblies in chocks under chains, the ripper with its shanks pulled, the push arms. | 50 ft flat | v1.0 (`dozer`) |
| 3 | Crane Boom Load | Heel, insert and head sections on dunnage under chains, the hook block and headache ball, coiled pendants. | 50 ft flat | v1.0 (`craneboom`) |
| 4 | Mining Shovel Dipper Load | A 14 cu yd dipper standing on its skid, the handle with its racks up under two chains, the door and the bail on skids. | 60 ft flat | v1.0 (`dipper`) |
| 5 | Dragline Bucket Load | A 15 cu yd bucket on its shoes, the rigging laid out on a skid, four boom point sheaves, a crate of teeth. | 50 ft flat | v1.0 (`dragline`) |
| 6 | Excavator Boom and Stick Load | A 25 ft boom and a 12 ft stick on timbers, boom cylinders, counterweight, rock bucket, three chains. | 50 ft flat | v1.0 (`exboom`) |
| 7 | Tower Crane Load | Two lengths of mast under chains, the slewing unit, the cab, six ballast blocks, winch, trolley and hook. | 50 ft flat | v1.0 (`towercrane`) |
| 8 | Fabricated Building Steel Load | Five columns and four floor beams in two tiers under three chains, two stair flights, gusset plates and bolt kegs. | 60 ft flat | v1.0 (`fabsteel`) |
| 9 | Tunnel Lining Segment Load | Eighteen segments in six stacks on cradles with spacers and chains, six key segments, gaskets and bolts. | 50 ft flat | v1.0 (`segments`) |
| 10 | Corrugated Culvert Load | Nine pipes nested in three bundles under straps, three coupling bands, two flared end sections. | 50 ft flat | v1.0 (`culvert`) |
| 11 | Combine Corn Head Load | Two 8-row heads lashed to their skids back to back, the combine's pair of dual wheels. | 50 ft flat | v1.0 (`cornhead`) |
| 12 | Bundled Rail Load | Sixty 39 ft rails in four tiers between stakes, tie plates and joint bars, 24 spike kegs. | 50 ft flat | v1.0 (`rail`) |

Number 8 was planned as plain wide-flange beams, but the `steel` load already carries those, so this one is shop-fabricated: columns, coped
beams, stairs and connection plates. The `buckets` load has excavator buckets, so number 6 is about the boom and stick.

What the sizes rest on (searched December 2026):

- **Dump body.** Published figures for 55-ton rigid haul trucks: inside body length 20.5 to 21 ft, inside width 12 ft, overall
  canopy width 4,393 mm (14 ft 5 in). The model follows these. No photograph of a dump body on a flatcar was found in the search; a
  load that wide needs a railroad's clearance, as other wide loads do.
- **Dozer.** The biggest dozers are shipped on flatcars with the blade, push arms and ripper taken off. A U-blade of that class is
  just under 21 ft wide and 7 ft high in one source and 20.8 ft in another; the model is 22 ft over its turned-forward wings.
  Shipping the track assemblies apart from the tractor is what a full teardown for a mine does; their size is estimated.
- **Crane boom.** Makers list 10, 20 and 40 ft inserts, shipped with their pendant straps on them. The 4 ft 5 in square section and the
  hook block's size are estimates for a crane of about 100 tons.
- **Shovel dipper.** A current electric rope shovel in this class is listed with a 14 cu yd dipper (range 10 to 25). No dimensioned
  drawing was found: the dipper's outside size, the handle and the bail are estimated from that volume.
- **Dragline bucket.** Drawn at about 15 cu yd so it fits the deck's width; the big stripping machines use 30 cu yd and up. Its size and
  rigging are estimates.
- **Excavator.** The 25 ft boom is a published figure for a machine of about 80 to 90 tons (25 ft 3 in). The 12 ft stick and the counterweight
  are estimates.
- **Tower crane.** Mast sections are commonly 3 m long and 1.6 to 2.0 m square. These are 3 m long but 1.3 m square, a small city crane's,
  so two lengths ride side by side. Packing lists show the slewing ring, its supports and the cab shipped as separate items.
- **Building steel.** 40 ft columns about 14 in deep and beams about 24 in deep, ordinary shapes for a mid-rise frame.
- **Tunnel segments.** Published rings are 1.0 to 1.8 m wide, in six pieces, three standard, two next to the key and the key, with a rubber gasket in a
  groove. These are 1.3 m wide for a ring 22 ft across.
- **Culvert.** Makers sell corrugated pipe nested to save freight. The 5 in corrugations are drawn a little deeper than scale so they
  show. The end sections are about a foot shorter than the real ones, so they stand steady on the plate.
- **Corn heads.** An 8-row head at 30 in rows, about 21 ft wide, is a catalog size, and its shipping weight is given with a shipping
  skid. Its depth and height are estimates.
- **Rail.** 39 ft lengths of 136 lb rail, 7 5/16 in high on a 6 in base. How many ride in a tier was not found.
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

- The **dipper** stands on its door frame with the teeth up, and the **dragline bucket** on its shoes. The arch over the bucket's mouth goes
  up at 45 degrees to an 8 mm bridge.
- The **tower crane's masts** print like the boom sections, as a trough with its fourth face flat beside it. The **cab** prints on its roof
  around open windows, and one black block fills it as the glass.
- Each tier of **building steel** and each tier of **rail** is one piece. Thin ties sit where the timbers hide them.
- The **tunnel segments** print on edge, three to a piece, tied by blocks well in from the ends. The spacers slide through both stacks of
  a pair and lock them together.
- The **culvert** prints standing on end, three pipes to a piece, joined along the line where they lie on each other.
- `tie_chain` in `flatloads10.py` makes a chain over a load that is not in the middle of the car.

Found by the checks before release (the pilots): gusset tips floating under the boom's lacing nodes; ears floating behind the blade; the blade's
mitre cut on the wrong side; the canopy and the heel's lid running into what they glue to; lacing tubes standing 0.1 mm above the rim
under the lids; a boom insert with too little section in its side lacing. `tools/scenecheck.py` (new: every piece against
every other in the assembled scene) then found the push arms' skid in the blade's timbers, the heel's lugs in the insert's, a chain's
binder in the boom, and a second track drawn as a mirror image that the print files didn't have: there is a left and a right roller
frame now. Run it on every new load before rendering.

Found by the checks on the other nine: loose bits on the dipper's lugs, the slewing motors and the gasket boxes; a beam tier whose end ties
missed the beams; chains cutting into masts, segments, beams and the wheels' skid; and flared end sections too tall for their
collars, the turbocharger's old trouble. Those are shorter now and stand on a wider rolled collar.
The export then refused a colour change at 24.9 mm: changes have to fall on whole 0.2 mm steps, and `loads10.py` now stops at once on one
that doesn't.

Print time and filament for one sale run from 2 h 54 m and 19 g (excavator boom) to 8 h 15 m and 55 g (tunnel segments).

None of these has been test printed yet.
