"""Assembly and print notes for every building in the collection: the text of each kit's
PRINT_NOTES.txt and build guide. ``NOTES[key]`` (the houses) and ``SHOPS[key]`` (the Main
Street shops) are (title, assembly steps, optional extra notes); the shared paragraphs are
COMMON_TOP (printer settings; common_top(key) gives a building's own), DECK (planked porch
decks) and CORNICE_NOTE (built-up cornices)."""

COMMON_TOP = """Printer settings (all plates): 0.4 mm nozzle, PLA, 0.20 mm layers (0.16 is the finest these
were designed for). These 3MF files carry geometry only, so Bambu Studio uses your current
process preset:
  SUPPORTS OFF for every plate except the Windows_Doors plate.
  SUPPORTS ON for the Windows_Doors plate only: tree(auto), "On build plate only". Each window
  and door is ONE part: a plug with the glass and sash that pushes into the wall opening, and
  the carved frame on top; the frame prints face-up on supports that touch only its back.
Brim ON (Bambu 'Auto' is fine) for the tall or thin parts: wall shells, roof, the porch tops
(they print upside down on the roof's flat top, the posts and railings standing up), chimneys,
finials, and the flat gable ornaments and lace. Windows and doors are one colour: paint the glass,
sashes and doors after (or colour-paint them in Bambu Studio).
Optional dark glass: on the Windows_Doors plate the first 0.4 mm (two layers) of every window
is its glass. Start that plate in a dark grey or black and change filament once to the frame
colour on the first layer above 0.4 mm (the slider's 0.6 mm layer at 0.20 mm layers: Bambu
Studio swaps before the layer you pick). The glass comes out dark, two layers thick, and
everything above it (sash, frame) in the frame colour. On the doors those two layers are the
back of the leaves, inside the house.
"""

# Buildings designed so that nothing relies on a brim (the owner's brims don't stick): their notes say so
# in place of COMMON_TOP's brim sentence, and their Bambu projects have the brim off.
NO_BRIM = {"aurelia", "bowdry", "calloway", "corrigan", "dockett", "donnelly", "ellery", "halfway", "halloran", "harkness", "ingersoll", "lockridge", "tannenbrook", "thistledown", "windward"}
_BRIM = """Brim ON (Bambu 'Auto' is fine) for the tall or thin parts: wall shells, roof, the porch tops
(they print upside down on the roof's flat top, the posts and railings standing up), chimneys,
finials, and the flat gable ornaments and lace. Windows and doors"""
_NO_BRIM = """No part needs a brim: every tall part is wide enough at its foot, or has its own thin foot to
snap off. Windows and doors"""
# Buildings whose doors are on a plate of their own (green leaves under stone frames, say): two plates with supports.
LEAVES = {"tannenbrook", "thistledown", "halfway"}
_SUPPORTS = """every plate except the Windows_Doors plate.
  SUPPORTS ON for the Windows_Doors plate only:"""
_TWO_SUPPORTS = """every plate except the Windows_Doors and Windows_Leaves plates.
  SUPPORTS ON for those two plates only:"""
# Buildings with no Windows_Doors plate, but framed inserts in several colours, a Windows_ plate of each.
FRAMES = {"aurelia": ("Windows_Silver", "Windows_Red", "Windows_Turquoise"), "harkness": ("Windows_White", "Windows_Blue"),
          "calloway": ("Windows_Green", "Windows_Rust"), "dockett": ("Windows_Stone", "Windows_Leaves"), "windward": ("Windows_Silver", "Windows_Wood"),
          "ellery": ("Windows_White", "Windows_Green"),
          "halloran": ("Windows_Cream", "Windows_Blue"),
          "ingersoll": ("Windows_Cream", "Windows_Leaves"),
          "lockridge": ("Windows_Iron",), "bowdry": ("Windows_Green",), "corrigan": ("Windows_Tan",),
          "donnelly": ("Windows_Donnelly", "Windows_Donnelly_Shops", "Windows_Brandt", "Windows_Brandt_Shops")}
# Buildings whose windows are printed dark, glass and sashes together, and change to the frame's colour: no painting of glass.
DARK_GLASS = {"corrigan": """The windows are tan with
dark glass: the first 0.4 mm (two layers) of each is its glass, so start that plate in black or dark
grey and change filament once to tan on the first layer above 0.4 mm (the slider's 0.6 mm layer at
0.20 mm layers: Bambu Studio swaps before the layer you pick; the Bambu project does it by itself).
Some panes are blank or boarded on purpose. The doors are flat plates and need no supports.
""", "bowdry": """The windows and doors
start in green, their sashes and leaves, and change once to buff, their stone frames, at 2.2 mm.
Dark glass, as in the pictures: start those plates in black or dark grey instead and go to green on
the first layer above 0.8 mm (the Bambu project does this by itself), or paint the panes from
behind. Nothing else on them needs painting.
""", "lockridge": """The windows are printed in two colours:
glass and sashes dark iron, the frame cream, one change at 2.2 mm. Nothing on them needs painting.
""", "halloran": """The windows are cream with
dark glass: the first 0.4 mm (two layers) of each is its glass, so start that plate in black or dark
grey and change filament once to cream on the first layer above 0.4 mm (the slider's 0.6 mm layer at
0.20 mm layers: Bambu Studio swaps before the layer you pick). The doors start in dark blue, their
leaves, and change once to cream, their frames, at 2.2 mm. Nothing on them needs painting.
""", "ingersoll": """The windows are cream with
dark glass: the first 0.4 mm (two layers) of each is its glass, so start that plate in black or dark
grey and change filament once to cream on the first layer above 0.4 mm (the slider's 0.6 mm layer at
0.20 mm layers: Bambu Studio swaps before the layer you pick). The doors start in amber, their
glass, and change once to redwood at 0.8 mm. Nothing on them needs painting.
"""}
# Several complete models in one set of files: the name each one's plates and parts start with (the guide lists them apart).
SETS = {"donnelly": ("Donnelly", "Brandt")}
assert _BRIM in COMMON_TOP and _SUPPORTS in COMMON_TOP


def common_top(key):
    """The printer settings paragraph for building ``key``."""
    t = COMMON_TOP
    if key in NO_BRIM:
        t = t.replace(_BRIM, _NO_BRIM)
    if key in LEAVES:
        t = t.replace(_SUPPORTS, _TWO_SUPPORTS)
    if key in FRAMES:
        f = FRAMES[key]
        names = ", ".join(f[:-1]) + " and " + f[-1] if len(f) > 1 else f[0]
        t = t.replace(_SUPPORTS, f"every plate except the {names} plate{'s' * (len(f) > 1)}.\n  SUPPORTS ON for {'those plates' if len(f) > 1 else 'that plate'} only:")
        t = t.replace("on the Windows_Doors plate the first", "on the Windows_ plates the first").replace("Start that plate in", "Start each in")
        t = t.replace("back of the leaves, inside the house.", "back of the leaves, inside the building.")
    if key in DARK_GLASS:
        t = t[:t.index("Windows and doors are one colour")] + DARK_GLASS[key]
    return t


WALLS = """  1. FOUNDATION.
  2. WALLS-1 (the whole first floor) onto the foundation's locating lip.
  3. BELT onto the lip at the top of WALLS-1, then WALLS-2 onto the belt's lip.
  4. Windows and doors: clip off the supports and push each plug into its opening from
     outside; the frame drops into the flat landing cut in the siding."""

DECK = """PORCH-deck is the floor planks, frame, skirt and piers in one piece, on its own PorchDeck
plate. It prints upside down: its first 1.2 mm (6 layers at 0.20) are the planks. Load a wood
brown, and change filament once to the trim colour on the first layer above 1.2 mm (Bambu
Studio: right-click the slider's 1.4 mm layer > Add color change). The hairline cracks between the planks are meant
to be there; they print as dark lines between the boards."""

SHOPS = {
    "pemberton": ('THE PEMBERTON BLOCK - BRICK COMMERCIAL BLOCK WITH TWO CAST-IRON STOREFRONTS', """  1. FOUNDATION (the granite plinth, with a pad under each shop entry).
  2. WALLS-1 (the whole ground floor, with the brick posts that stand behind the storefronts'
     inner columns) onto the foundation's locating lip.
  3. VESTIBULE and VESTIBULE-2 (the recessed entries with their doors) drop in from above onto
     the pads, behind the entries. Then push each STOREFRONT's plug into its opening from
     outside: the V notches in its back slide over the brick posts.
  4. SIGN (DRY GOODS) and SIGN-2 (BOOTS & SHOES) over the storefronts, then CORNICE-store
     above them (the lower double cornice); each sits flat in the landing left in the brick.
  5. SILL-COURSE onto the lip at the top of WALLS-1, then WALLS-2 onto its lip.
  6. Windows and doors: push each plug into its opening from outside.
  7. ROOF drops inside the walls onto the ledge; the CHIMNEY stands in its pocket.
  8. FRIEZE, then CORNICE-top (the upper double cornice) on the front parapet; COPING on top of
     the walls; the TABLET stands on the coping at the centre of the front.
""", """Colour changes (optional, each on a plate of its own colour):
  SIGN and SIGN-2: print face-up. Black for the board, then at 1.0 mm change to gold: the
    letters and the frame come out gilt on black.
  TABLET (on the Cream plate with the FRIEZE, which is finished by then): at 3.6 mm change to
    gold or a dark colour for the name, date and rim.
"""),
    "barber": ("KELLER'S BARBER SHOP - FALSE-FRONT SHOP ON A BOARDWALK", """  1. FOUNDATION (the timber sill, with a pad under the shop entry).
  2. WALLS (the whole shop in one piece: false front, sides, rear gable and the posts behind
     the storefront's inner columns) onto the sill's locating lip.
  3. VESTIBULE drops in from above onto the pad behind the entry; then push the STOREFRONT's
     plug into its opening from outside (its V notches slide over the posts).
  4. AWNING rail on the flat landing right above the storefront; SIGN above it; FRIEZE (the
     sawn brackets hang from it) and CORNICE on top of the false front; COPING over the top;
     the TABLET stands on the coping.
  5. Windows and doors: push each plug into its opening from outside.
  6. ROOF-L and ROOF-R rest on the walls' sloped tops, their front ends against the back of
     the false front; RIDGE on top; the STOVEPIPE down into its socket in the roof jack on ROOF-R.
  7. BOARDWALK along the front; the barber POLE into its socket at the curb, left of the door.
""", """Colour changes (optional, each on a plate of its own colour):
  AWNING: prints on its side, so its stripes are bands of height. Start red and change
    filament every 2.2 mm (2.2, 4.4, 6.6 ... 52.8: 24 changes, red and white in turn). Or
    print it in one colour.
  SIGN: red for the board, then at 1.0 mm change to white for the letters and frame.
  TABLET: white, then at 3.6 mm change to navy for the date and rim.
  BOARDWALK: prints upside down. Plank brown for the first 1.2 mm, then change to the frame
    colour (as the porch decks).
  POLE: white with raised helical stripes: paint them red (and blue), or colour-paint them in
    Bambu Studio.
"""),
    "bank": ("THE MERCHANTS BANK - STONE CORNER BANK", """  1. FOUNDATION (the polished granite base); the STEPS stand at the cut corner.
  2. WALLS-1 (the banking hall) onto the foundation's locating lip.
  3. BELT onto the lip at the top of WALLS-1, then WALLS-2 onto the belt's lip (the parapet
     walls on the party wall and the rear are part of it).
  4. Windows and doors: push each plug into its opening from outside; the corner door's temple
     front (pilasters, BANK entablature, pediment) is part of the door.
  5. ROOF drops inside the walls onto the ledge; the SKYLIGHT and the CHIMNEY stand in their
     pockets.
  6. Round the two street fronts and the cut corner: the FRIEZE pieces (lettered), then the
     CORNICE pieces on them (their ends are mitred to meet at the corners), then the
     BALUSTRADE pieces on the wall tops (mitred the same way).
""", """Colour changes (optional):
  FRIEZE plate: prints face-up. Cream for the boards, then at 1.2 mm change to gold: the
    letters (MERCHANTS BANK, 1882, SAVINGS) come out gilt.
"""),
    "general": ("HARTLEY'S GENERAL STORE - FALSE-FRONT STORE WITH A TWO-STOREY GALLERY", """  1. FOUNDATION (stone piers with board skirting, a pad under the shop entry).
  2. WALLS-1 (with the posts behind the storefront's inner columns) onto the foundation's lip.
  3. VESTIBULE drops in from above onto the pad; push the STOREFRONT's plug into its opening
     from outside (its V notches slide over the posts).
  4. BELT onto the lip at the top of WALLS-1, then WALLS-2 (with the false front) onto it.
  5. Windows and doors: push each plug into its opening from outside.
  6. ROOF (corrugated) on the walls' sloped tops, its front end against the back of the false
     front; the CHIMNEY goes down through its hole.
  7. On the false front: SIGN, FRIEZE (dogtooth), CORNICE, and the ARCH board on top.
  8. The gallery: SIDEWALK along the front; GALLERY-lower (posts and beam) stands on it;
     GALLERY-deck on the beam against the belt (it prints upside down); GALLERY-upper (posts
     and railing) on the deck's edge, the two GALLERY-rail ends back to the wall; GALLERY-roof
     from the upper beam up to the flat landing on the wall.
""", """Colour changes (optional, each on a plate of its own colour):
  SIGN: green for the board, then at 1.0 mm change to cream for the letters and frame.
  ARCH: cream for the board, then at 0.8 mm change to green for the rim and the date.
  GALLERY-deck: prints upside down. Plank brown for the first 1.2 mm, then change to the
    frame colour (as the porch decks).
"""),
    "drugstore": ("WHITCOMB'S PHARMACY - CORNER DRUGSTORE WITH A TURRET", """  1. FOUNDATION (the bossed stone base) and the STEPS platform at the cut corner.
  2. WALLS-1 (with the brick posts behind the storefronts' middle columns) onto the
     foundation's locating lip.
  3. Push the two storefronts (STORE-FRONT, STORE-SIDE) into their openings from outside
     (their V notches slide over the posts); SIGN-front and SIGN-side above them.
  4. BELT onto the lip at the top of WALLS-1; the CORBEL goes under the belt at the corner,
     on the COLUMN, which stands in the recess in the steps platform (its head pegs up into
     the corbel).
  5. WALLS-2 onto the belt's lip; the TURRET stands on the belt and corbel at the corner,
     its back against the cut-away corner of WALLS-2. TURRET-roof (its finial printed on it) on top.
  6. Windows and doors: push each plug into its opening from outside.
  7. ROOF (gravel) drops inside onto the ledge; the CHIMNEY stands in its pocket.
  8. FRIEZE-front / -side and CORNICE-front / -side on the top of the walls (their ends die
     into the turret); COPING on top; the BLADE sign's tongue into its slot in the wall beside the
     turret.
""", """Colour changes (optional, each on a plate of its own colour):
  SIGN plate: plum boards, then at 1.0 mm change to cream for the letters and frames.
  BLADE: prints lying flat. Black for the arm and plate, then at 0.8 mm change to gold: the
    mortar and pestle and its Rx come out gold on black.
"""),
    "hotel": ("THE PALACE HOTEL - HOTEL AND SALOON WITH A BRACKETED BALCONY", """  1. FOUNDATION (cobbles).
  2. WALLS-1 onto the foundation's lip; BELT-1; WALLS-2; BELT-2; WALLS-3 (with the false
     front and the rear gable), each onto the lip of the one below.
  3. Windows and doors: push each plug into its opening from outside (the saloon's batwing
     doorway is one part with its SALOON head board).
  4. The BRACKETs on their landings under the second floor; the BALCONY deck on them (it
     prints upside down); RAIL-front along its edge and the two RAIL-end pieces back to the
     wall (they print flat: stand them up).
  5. SIGN, CAP and the CREST on the false front; the VSIGN's tongue into its slot and its wall plates on their
     landings at the right-hand end.
  6. ROOF-L and ROOF-R on the walls' sloped tops against the back of the false front; RIDGE
     on top; the CHIMNEYs go down through their holes.
""", """Colour changes (optional, each on a plate of its own colour):
  SIGN and VSIGN: maroon boards, then at 1.0 mm change to gold for the letters and frames.
  BALCONY: prints upside down. Plank brown for the first 1.2 mm, then change to the frame
    colour (as the porch decks).
"""),
    "bakery": ("VOGEL'S BAKERY - BRICK BAKERY WITH A CROW-STEPPED GABLE", """  1. FOUNDATION (the herringbone brick base).
  2. WALLS (the whole bakery in one piece, with the stepped front gable and the rear gable)
     onto the foundation's locating lip.
  3. Windows and doors: push each plug into its opening from outside.
  4. The COPING caps on the crow steps (the numbers match the steps from the bottom, L and
     R), the crown cap on top; the DATE stone under it; the SIGN over the shop window; the
     BLADE (pretzel) sign's tongue into its slot in the wall beside the window.
  5. ROOF-L and ROOF-R on the walls' sloped tops against the back of the stepped gable;
     RIDGE on top (its underside fits the two slopes); the CHIMNEY goes down through its hole.
""", """Colour changes (optional, each on a plate of its own colour):
  SIGN: green board, then at 1.0 mm change to gold for the letters and frame.
  BLADE: prints lying flat. Black for the arm and plate, then at 0.8 mm change to gold for the
    pretzel.
"""),
    "hardware": ("BASSETT HARDWARE & FEED - STONE STORE WITH A LOADING HOIST", """  1. FOUNDATION (the battered base).
  2. WALLS-1 onto the foundation's lip; BELT (the string course); WALLS-2 (with the front
     parapet and the stepped side parapets) onto the belt's lip.
  3. Windows and doors: push each plug into its opening from outside (the fanlight goes over
     the front doors).
  4. The SHUTTERs beside the upstairs front windows; the HOIST's tongue into its slot over the loading
     door; FRIEZE, CAP and the date PANEL on the front parapet.
  5. ROOF between the side parapets, its front end on the ledge behind the frieze and its
     back on the rear wall.
""", """Colour change (optional):
  FRIEZE: green board, then at 1.0 mm change to cream for the letters and frame.
"""),
    "millinery": ("MADAME DUFRESNE'S MILLINERY - PRESSED-METAL FRONT WITH A FALSE MANSARD", """  1. FOUNDATION (the moulded stone base, with the plinth for the bay and the door steps).
  2. WALLS-1 (the brick sides and rear, open at the front) onto the foundation's lip, then
     FRONT-1 (the lower pressed-metal front) across the open end: it covers the ends of the
     side walls and stands on the base. Glue it to the side walls' ends.
  3. BELT (the ovolo course) onto the lips; WALLS-2 onto the belt's lip; FRONT-2 on the belt
     across the front, glued to the side walls' ends.
  4. BAY: push its back into the big ground-floor opening; it stands on the stone plinth.
     Windows and doors: push each plug into its opening from outside.
  5. SIGN between the stiles over the bay and the door; FRIEZE and CAP at the top of the
     front; the BLADE (hat) sign's tongue into its slot in the right-hand stile, upstairs.
  6. ROOF on the ledge inside the walls; MONITOR on the deck (it sits over the middle);
     CHIMNEY down through its pocket at the back; COPING on the side and rear walls.
  7. MANSARD on the front wall and the cap, its flat back flush with the inside of the
     front wall; DORMER into the notch in the mansard.
""", """Colour changes (optional, each on a plate of its own colour):
  SIGN and FRIEZE (one plate): plum board, then at 1.0 mm change to gold for the letters,
    frames and bracket tails.
  BLADE: prints lying flat. Black for the arm and plate, then at 0.8 mm change to gold for the
    hat.
The FRONT parts print face-up (the pressed-metal panels on top), the MANSARD and DORMER on
their flat backs, the BAY standing on its floor.
"""),
    "jeweler": ("ASHWORTH & SONS, JEWELERS - TERRA-COTTA SHOP WITH A STREET CLOCK", """  1. FOUNDATION (the tooled granite base).
  2. WALLS-1 (the brick sides and rear, open at the front) onto the foundation's lip, then
     FRONT-1 (the lower terra-cotta front with the great arch) across the open end: it covers
     the ends of the side walls and stands on the base. Glue it to the side walls' ends.
  3. BELT (the cyma course) onto the lips; WALLS-2 onto the belt's lip; FRONT-2 (with the
     parapet and the oriel's opening) on the belt across the front, glued to the side walls.
  4. SHOPFRONT into the arch from outside; the other windows and doors the same way. ORIEL:
     push its flat back into its opening upstairs; ORIEL-roof on the oriel's cornice against
     the wall.
  5. FRIEZE and CAP at the top of the front; the date PANEL on the parapet over the cap; the
     BLADE (pocket watch) sign's tongue into its slot in the right-hand pier beside the arch.
  6. ROOF on the ledge inside the walls; CHIMNEY down through its pocket at the back; COPING
     on the side and rear walls.
  7. SIDEWALK against the base (the step goes in front of the door); CLOCK on the sidewalk
     near the curb, left of the arch; a DIAL into the round seat on each face of its head.
""", """Colour changes (optional, each on a plate of its own colour):
  FRIEZE: green board, then at 1.0 mm change to gold for the eggs, darts, frame and letters.
  BLADE: prints lying flat. Black for the arm and plate, then at 0.8 mm change to gold for the
    watch.
  DIALs: white discs, then at 0.6 mm change to black for the hands and quarter marks.
The FRONT parts print face-up (the terra cotta on top), the ORIEL and its roof on their flat
backs, the CLOCK standing up (brim on).
"""),
}


CORNICE_NOTE = """Cornices: every storey joint and every eave (and the tower, bay, cupola and ell tops) has a
built-up cornice of at most two parts:
  -lower = the frieze and the course over it, printed upright;
  -upper = the bracketed soffit and the crown, printed upside down (turn it over to fit).
A level with one ring in a pose keeps that ring's name (-frieze, -crown). The prefixes say
where each goes: CORNICE-J between the storeys, CORNICE-E the eave, CORNICE-T the tower or
turret top, CORNICE-B the bay, CORNICE-CUP the cupola, CORNICE-ELL the kitchen ell.
Two-colour parts have ONE filament change, and sit on plates of their own named for it
("..._then_White_at_6.0mm"): load the first colour; the second starts at that height. Bambu
Studio swaps filament before the layer you pick, so pick the first layer above the height (at
0.20 mm layers the slider's 6.2 mm layer for 6.0 mm), right-click > Add color change. The
kits are laid out for 0.20 mm layers; at 0.16 mm pick the layer nearest the height.
Fit each lower part over its plain wall band from above onto the ledge, then the upper part
on it (its brackets hang in front of the frieze); a drop of glue holds each. So fit the
CORNICE-J parts before the storey above goes on, the CORNICE-E parts before the roof, and a
tower's before its roof. A part that wraps a tower comes in pieces (-0, -1, ...) that fit on
from the side; a part cut short by a tower or a lower roof simply stops against it.
"""

JOINTED = """  2. WALLS-1 onto the foundation's lip{w1}.
  3. JOINT (the plain band between the storeys, with the ledge the cornice stands on) onto
     WALLS-1's lip; the CORNICE-J parts round it; then WALLS-2 onto the joint's lip{w2}.
  4. Windows and doors: clip off the supports and push each plug into its opening from
     outside; the frame drops into the flat landing cut in the siding."""

TURNED_PORCH = """PORCH-deck against the base (see the deck note); PORCH-top (the porch roof, beams, posts and
     railings in one piece, so no post is glued on its own) lowered onto the deck: the square
     peg under each post drops into its socket in the planks (a drop of glue in each socket, out
     of sight) and its back edge meets the wall under the eave; then its tin top; the
     PORCH-steps"""

LACE = """; the PORCH-lace pieces (the arches, flat) against the face of the beam and posts, each
     glued by its whole flat back (the mitred ends meet at the corner posts)"""


def top_porch(tin="", lace=False):
    """The one-piece porch-top steps: ``tin`` names the separate tin piece ("" when the tin is
    printed with the top, as its one colour change); ``lace`` adds the applied arches."""
    t = TURNED_PORCH.replace("; then its tin top", f"; {tin} on top of it, glued over its whole face" if tin else "")
    return t.replace("; the\n     PORCH-steps", (LACE if lace else "") + "; the\n     PORCH-steps")


def _rewrap(text, width=94):
    """Re-flow each numbered step so no line runs past ``width`` (continuations indented 5)."""
    import re
    import textwrap
    out, step = [], []

    def flush():
        if step:
            first = step[0]
            lead = re.match(r"^(\s*)", first).group(1)
            body = " ".join(x.strip() for x in step)
            out.extend(textwrap.wrap(body, width, initial_indent=lead, subsequent_indent=" " * 5,
                                     break_on_hyphens=False))
            step.clear()
    for line in text.split("\n"):
        if re.match(r"^\s*\d+\. ", line) or not line.strip():
            flush()
        if line.strip():
            step.append(line)
        else:
            out.append("")
    flush()
    return "\n".join(out)


def jointed(w1="", w2=""):
    return _rewrap(JOINTED.format(w1=w1, w2=w2))


def addin_note(parts, frame, extra):
    """The print note for a mansard house's roof windows (one-piece add-ins)."""
    return f"""Roof windows ({parts}, on the Addins plates): each prints on its back with supports ON
(tree, on the build plate only) under its frame, like the windows. Start in the slate colour and
change once, at the height in the plate's name, to {frame}: the plug (the glass, and the cheeks
and little roof that show behind the frame) prints slate, the frame above it {frame}.
{extra}
"""


CREST_STEP = """CREST (upside down) onto the mansard's flat top, its key down into the groove along the
     band's top; ROOF-deck into the crest's seat; the CREST-iron strips into the slots along
     the crest; the CHIMNEYs in their deck pockets"""
ADDIN_STEP = """Each ADDIN (the roof windows) pushes into its pocket from outside, plug first, until its
     frame's foot meets the slates; a drop of glue on the plug"""


def veranda(tag):
    """The one-piece porch-top steps for a porch called ``tag``."""
    return top_porch().replace("PORCH-", f"{tag}-")


NOTES = {
    "beaumont": ("THE BEAUMONT - QUEEN ANNE", "  1. FOUNDATION (fieldstone).\n" + jointed(
        " (the first storey, the tower's lower storeys and the bay on the wing)",
        " (the upper storey, the wing gable and the whole tower above the joint)") + """
  5. Bay: the CORNICE-B parts round the bay's top band (they stop at the wing wall); BAY-ROOF
     on them, under the joint.
  6. The CORNICE-E parts round the eave band of the house and the tower (the pieces round the
     tower fit on from the side).
  7. ROOF-main onto the lip at the wall tops, round the tower; ROOF-crest on the ridge cap;
     the CHIMNEYs down into their pockets; the DORMER into its pocket on the west slope (it
     sits flat on its seat), WIN-dormer into its face, DORMER-roof on top; GABLE-trim (the
     sunburst and collar) on the wing gable's shingles over the attic window.
  8. Tower: the CORNICE-T parts round its top band (they stop where the main roof climbs
     past); TOWER-SPIRE (its finial printed on it) on the band's lip.
  9. Porch (round the front and the west side, past the tower): """ + top_porch("PORCH-roof-cap (the standing-seam tin)") + """;
     STOOP-back at the back door.
"""),
    "villa": ("THE ASHBY - ITALIANATE VILLA", "  1. FOUNDATION (limestone).\n" + jointed(
        " (the first storey and the kitchen ell)", "") + """
  5. SHUTTERs: glue a pair beside each window (the short pairs upstairs).
  6. Kitchen ell: the CORNICE-ELL parts round the ell's top band; ROOF-ell on the ell's lip,
     up against the house (it runs under the joint cornice, which stops against it).
  7. The CORNICE-E parts round the eave band; ROOF-main onto the lip at the wall tops; the
     CHIMNEYs down into their pockets.
  8. Cupola: CUPOLA-walls on the roof's flat top, its four twin windows, the CORNICE-CUP parts
     round its top band, CUPOLA-roof (its finial printed on it) on the band's lip.
  9. Porch: """ + top_porch("PORCH-roof-tin (the seamed tin)") + """; STOOP-back at the
     back door of the ell.
"""),
    "harcourt": ("THE HARCOURT - SECOND EMPIRE", "  1. FOUNDATION (rock-faced granite).\n" + jointed(
        " (the first storey, the tower's first storey and the east bay)",
        " (the second storey and the whole tower above the joint)") + """
  5. Bay: the CORNICE-B parts round the bay's top band; BAY-roof (the deck) on them; the
     BAY-crest strips into the grooves along its edges.
  6. The CORNICE-E parts round the eave band (the piece round the tower slides on from the
     front).
  7. MANSARD (it prints upside down) down over the walls onto the eave's crown, hugging the
     tower; the DORMERs into their notches with their windows and DORMER-hoods; ROOF-curb
     (upside down) on the mansard's top, ROOF-deck into the curb; the CREST strips round the
     deck; the CHIMNEYs in their deck pockets.
  8. Tower: the CORNICE-T parts round its top band; TOWER-CAP (the concave mansard) on the
     band's lip; TOWER-curb and TOWER-deck (its finial printed on it); the TOWER-crest strips.
  9. Portico: """ + top_porch("PORCH-roof-tin (the seamed tin)") + """; STOOP-back at the
     back door.
"""),
    "fowler": ("THE FOWLER - OCTAGON HOUSE", "  1. FOUNDATION (brick).\n" + jointed() + """
  5. SHUTTERs: glue a pair beside each window.
  6. The CORNICE-E parts round the eave band; ROOF-main onto the lip at the wall tops; the
     two CHIMNEYs in their pockets.
  7. Cupola: CUPOLA-walls on the roof's flat top, its eight windows, the CORNICE-CUP parts
     round its top band, CUPOLA-roof (its finial printed on it) on the band's lip.
  8. Veranda: """ + top_porch() + """; STOOP-back at the
     back door.
"""),
    "whitby": ("THE WHITBY - CARPENTER GOTHIC COTTAGE", "  1. FOUNDATION (rubble stone).\n" + jointed(
        "", " (the knee wall and the four gable walls)") + """
  5. The CORNICE-E parts round the eave band, along the eave walls and across the gable ends
     (they stop at the front and back cross gables, whose walls run up through the eave).
  6. ROOF drops between the gable walls onto the lip along the eave walls (it is hollow and
     prints upright); the CHIMNEYs in their ridge pockets.
  7. BARGE boards: glue one to the end of each rake (the two longer boards on the side
     gables, the two steeper ones front and back); the drop and finial sit at the apex.
  8. Porch: """ + top_porch() + """; STOOP-back at the
     back door.
"""),
    "delancey": ("THE DELANCEY - SAN FRANCISCO ITALIANATE ROW HOUSE", "  1. FOUNDATION (the rusticated raised basement); the basement windows push into it.\n" + jointed(
        " (the bay with its colonettes is part of it)", "") + """
  5. The CORNICE-E parts round the eave band, round the bay too.
  6. ROOF-deck onto the lip at the wall tops (it covers the crown); the CHIMNEYs in their
     deck pockets; the PARAPET (printed on its back) stands on the deck along the street.
  7. STOOP up to the front door.
"""),
    "ardmore": ("THE ARDMORE - RICHARDSONIAN ROMANESQUE", "  1. FOUNDATION (boulder courses).\n" + jointed(
        " (the first storey, the tower's first storey and the loggia walls)",
        " (the second storey, the front gable and the whole tower above the joint)") + """
  5. The CORNICE-E parts round the eave band of the house and the tower (the pieces round the
     tower fit on from the side).
  6. ROOF onto the lip along the eave walls, round the tower; the CHIMNEYs in their ridge
     pockets.
  7. Tower: the CORNICE-T parts round its top band (they stop where the main roof climbs
     past); TOWER-roof (the cone, its finial printed on it) on the band's lip.
  8. Entrance loggia: PORCH-floor into the loggia; PORTAL (the great arch, printed on its
     back) round the loggia's arched opening; PORCH-deck on the loggia walls (it prints
     upside down), PORCH-parapet on the deck; STEPS-front and STEPS-back.
"""),
    "merritt": ("THE MERRITT - STICK STYLE", "  1. FOUNDATION (parged).\n" + jointed(
        " (the main block and the wing)", " (with the three gable walls)") + """
  5. The CORNICE-E parts round the eave band, along the eave walls and across the gable ends.
  6. ROOF onto the lip along the eave walls, between the gable walls; the CHIMNEY in its
     pocket.
  7. TRUSSes: glue one to the end of each rake (two for the main gables, the shorter one for
     the wing).
  8. Porch: """ + top_porch() + """; STOOP-back at the
     back door.
"""),
    "hollis": ("THE HOLLIS - FOLK VICTORIAN FARMHOUSE", "  1. FOUNDATION (block).\n" + jointed(
        " (the main block and the wing)", " (with the three gable walls and their chevron boarding)") + """
  5. SHUTTERs beside the windows that have room for them.
  6. The CORNICE-E parts round the eave band, along the eave walls and across the gable ends.
  7. ROOF onto the lip along the eave walls; the two CHIMNEYs in their pockets; a GABLE
     (the gingerbread) on each gable's rake end.
  8. Porch (in the corner of the L): """ + top_porch() + """.
  9. Back porch (along the back of the wing, its steps at the back door): the same with the BPORCH
     parts.
"""),
    "carrow": ("THE CARROW - QUEEN ANNE CASTLE", "  1. FOUNDATION (coursed stone).\n" + jointed(
        " (the Roman brick storey with the turret's first storey)",
        " (the half-timbered storey, the front gable and the whole turret above the joint)") + """
  5. The CORNICE-E parts round the eave band of the house and the turret (the pieces round the
     turret fit on from the side).
  6. ROOF onto the lip along the eave walls, round the turret; the CHIMNEY in its pocket;
     GABLE-truss (the arch-braced Tudor truss) on the front gable's rake end.
  7. Turret: the CORNICE-T parts round its top band (they stop where the main roof climbs
     past); TURRET-roof (its finial printed on it) on the band's lip.
  8. Porch (round the front and the west side): """ + top_porch() + """;
     STOOP-back at the back door.
"""),
    "marigold": ("THE MARIGOLD - TURQUOISE GINGERBREAD COTTAGE", """  1. FOUNDATION (the coquina-stone base).
  2. WALLS (the whole cottage in one piece, with both gables) onto the foundation's lip.
  3. Windows and doors: push each plug into its opening from outside.
  4. The CORNICE-E parts round the eave band (frieze, course, bed, crown), across the gable feet
     too.
  5. GABLE-screen (the lace band) across the foot of the front gable, in its landing;
     GABLE-hood over the gable window.
  6. ROOF onto the lip at the wall tops; CHIMNEY down through its pocket; a BARGE board on
     each gable's rake ends (the medallion under the apex).
  7. Porch: """ + top_porch("PORCH-roof-tin (the flat tin sheet)", lace=True) + """;
     STOOP-back at the back door.
  8. Add-ons: the FLOWERBOXes under the front windows, the ROCKER on its mat on the porch.
""", """Colour changes (optional, each on a plate of its own colour):
  FLOWERBOX: turquoise box, then at 2.2 mm change to pink for the flowers.
  PORCH-top: prints upside down on its flat roof, the posts standing up. Gold for the roof
    and its scalloped fascia, then at 4.4 mm change to orange for the beams, posts and
    railings. The railings' hand rails are short bridges between the posts.
The bargeboards (2.2 mm thick, with 1.2 mm ties between every accent: blunt quatrefoils, a
solid apex round the medallion, thick scroll feet, the finial on a block) and the lace arches
print face-up, lying flat; the ROCKER on its side.
"""),
    "primrose": ("THE PRIMROSE - BUTTER-YELLOW EASTLAKE QUEEN ANNE", "  1. FOUNDATION (the pebble-dash base).\n" + jointed(
        "", " (with the wing's gable)") + """
     Each window has its own small transom of square lights above it.
  5. The CORNICE-E parts round the eave band, across the wing's gable foot too.
  6. ROOF onto the lip at the wall tops; CHIMNEY down through its pocket; the four WALK
     strips round the flat top (front and back first, the sides between them);
     GABLE-ornament on the wing's rake ends.
  7. Porch: """ + top_porch() + """; PORCH-pediment on the porch roof over the steps;
     STOOP-back at the back door.
""", """The ROOF prints upright; its flat top is carried on a 45 degree fill inside, so no
supports. The WALK strips and the GABLE-ornament print face-up.
"""),
    "rosecroft": ("THE ROSECROFT - CORAL STICK-STYLE TOWER HOUSE", "  1. FOUNDATION (the banded stone base).\n" + jointed(
        " (the tower and the canted bay are part of it)", "") + """
  5. The bay's roof (BAY-roof) on the bay top, against the wall.
  6. The CORNICE-E parts round the eave band (they stop at the tower); ROOF onto the lip at
     the wall tops, round the tower; CHIMNEY down through its pocket; a GABLE ornament on the
     rake of each front gable.
  7. Tower: the CORNICE-T parts round its top band; TOWER-gablets (the ring of eight pointed
     gables) on the band's lip; TOWER-crown down into the ring; TOWER-lantern-core (the dark
     octagon) on the crown's flat top and the TOWER-lantern (the teal sleeve) down over it;
     TOWER-spire (the finial printed on its tip) on top; TOWER-vane (the arrow on its stem): the
     stem plugs 5.5 mm down into the socket in the finial.
  8. Porch (round the tower): """ + top_porch("PORCH-roof-tin", lace=True) + """; PORCH-gable on the roof over
     the steps; STOOP-back at the back door.
""", """The PORCH-deck and PORCH-top print upside down, the GABLE ornaments, the PORCH-gable, the
PORCH-lace and the vane (arrow and stem) face-up. The TOWER-gablets, TOWER-crown, lantern,
core and spire print upright; the gablet spikes are fine, so print them slowly.
"""),
    "twins": ("LAUREL & MYRTLE - SAN FRANCISCO ITALIANATE PAIR", """  1. FOUNDATION (the panelled raised basement under both houses).
  2. Each house (L = the cream Laurel, M = the sage Myrtle): its WALLS-1 onto the foundation's
     lip (the bay with its colonnettes is part of it); its JOINT onto WALLS-1's lip, its
     CORNICE-J parts round it, then its WALLS-2 onto the joint's lip. The two houses meet back
     to back at the party wall.
  3. Windows and doors: push each plug into its opening from outside.
  4. Each house's CORNICE-F part (the frieze and course under the main cornice, in one piece)
     round its top band; each EAVE-roof (the bracketed cornice with the flat roof deck) onto the lip at
     its wall top; each CHIMNEY into the pocket in its deck. The L-PEDIMENT stands on the
     Laurel's cornice over the bay; the M-CRESTING strips stand just inside the Myrtle's
     fascia along the front.
  5. Porticoes: each house's COLUMNs in the recesses in the stoop landing either side of the
     door (the peg on each capital goes up into its pocket under the portico), its
     PORTICO over them against the wall; the M-PORTICO-rail on the Myrtle's portico.
  6. Each STOOP up to its door, each STOOP-back at its back door; the RAILINGs in front of
     the bays (the long run's end tongues into the stoop's cheek, the short return's into the
     basement).
""", """The EAVE-roofs print upside down: the first 0.8 mm are the roof deck and the fascia's top
fillet, so a filament change there (a dark grey, then the trim colour) gives a dark roof over
a coloured cornice. The PORTICOs print on their backs, the PEDIMENT, CRESTING and RAILINGs
face-up (flat); the columns, the portico rail and the stoops upright.
"""),
    "larkspur": ("THE LARKSPUR - TURQUOISE QUEEN ANNE WITH A LOGGIA", "  1. FOUNDATION (the drafted stone base).\n" + jointed(
        " (the wing and the round tower are part of it)", " (the loggia's floor is in the joint)") + """
  5. LOGGIA (the arcade screen) into the front of the loggia, on its floor, under the eave.
  6. The CORNICE-E parts round the eave band (they stop at the tower); ROOF onto the lip at
     the wall tops, round the tower; CHIMNEY down through its pocket; GABLE (the pediment
     with the fan) on the wing's rake; DORMER-core into the back of the DORMER, the DORMER
     down into its pocket on the front slope (it sits flat on its seat), DORMER-roof on top.
  7. Tower: the CORNICE-T parts round its top band; TOWER-roof (the bell-cast cone, its
     finial printed on it) on the band's lip.
  8. Porch: """ + top_porch(lace=True) + """; PORCH-pediment on the roof over the steps;
     STOOP-back at the back door.
""", """The PORCH-deck and PORCH-top print upside down; the LOGGIA, the GABLE, the PORCH-pediment
and the PORCH-lace face-up (on their backs); the dormer, the tower
roof and the finial upright.
"""),
    "juniper": ("THE JUNIPER - GREEN QUEEN ANNE WITH A ROUND TOWER", "  1. FOUNDATION (the tuckpointed brick base).\n" + jointed(
        " (the round tower's lower storeys are part of it)", " (it carries the tower's top storey)") + """
     WIN-oval (the oval window in its lavender surround) goes into the oval opening beside
     the front doors.
  5. The CORNICE-E parts round the eave band (they stop at the tower); ROOF onto the lip at
     the wall tops, round the tower; CHIMNEY down through its pocket; the two GABLEs on the
     front and side gable rakes; DORMER-core into the back of the DORMER, the DORMER down
     into its pocket on the front slope, DORMER-roof on top.
  6. Tower: the CORNICE-T parts round its top band; TOWER-roof (the swallowtail cone,
     its finial printed on it) on the band's lip.
  7. Porch: """ + top_porch(lace=True) + """; PORCH-gable on the roof over the steps;
     STOOP-back at the back door.
""", """The PORCH-deck and PORCH-top print upside down; the GABLEs, the PORCH-gable and the
PORCH-lace face-up (on their backs); the dormer, the tower roof and the finial
upright.
"""),
    "camellia": ("THE CAMELLIA - PINK QUEEN ANNE WITH A BELL-ROOFED TOWER", "  1. FOUNDATION (the diamond-point base).\n" + jointed(
        " (the round tower, the pavilion and the bay are part of it)",
        " (it carries the tower's top storey and both gables)") + """
  5. Bay: the CORNICE-B parts round the bay's top band; BAY-ROOF on them, under the joint.
  6. The CORNICE-E parts round the eave band (they stop at the tower); ROOF onto the lip at
     the wall tops, round the tower; CHIMNEY down through its pocket; the two GABLEs on the
     rakes.
  7. Tower: the CORNICE-T parts round its top band; TOWER-roof (the bell, its spike
     finial printed on it) on the band's lip.
  8. Porch: """ + top_porch() + """; PORCH-pediment on the roof over the steps;
     STOOP-back at the back door.
  9. Forecourt: the FORECOURT in front of the steps. Each street lamp: drop its LAMP-glass
     into the lantern cage of the LAMP from above, press the LAMP-cap over the four post
     tops, and stand the lamp in its socket at a front corner of the forecourt.
""", """The PORCH-deck and PORCH-top (its frieze included) print upside down; the GABLEs and the
PORCH-pediment face-up (on their backs); the tower roof, the finial and the lamps
(standard, glass and cap) upright; the forecourt face-up. Print the lamp standards with a brim.
"""),
    "wisteria": ("THE WISTERIA - LAVENDER COTTAGE WITH A CURVED PORCH", """  1. FOUNDATION (the river-stone base).
  2. WALLS onto the foundation's lip (one piece: the cottage, the front wing and all three
     gable walls).
  3. Windows and doors: push each plug into its opening from outside.
  4. The CORNICE-E parts round the eave band, across the gable feet too.
  5. ROOF onto the lip at the wall tops; CHIMNEY down through its pocket at the ridge; the
     three GABLEs (crescent ornaments) on the rakes.
  6. Dormers: DORMER-core into the back of each DORMER, the DORMER down into its pocket on the
     front slope (it sits flat on its seat), then its DORMER-roof on top.
  7. Porch: """ + top_porch(lace=True) + """; STOOP-back at the back door.
""", """The PORCH-deck and PORCH-top print upside down; the GABLEs and the PORCH-lace face-up (on
their backs); the dormers, their roofs and the chimney upright.
"""),
    "hawthorn": ("THE HAWTHORN - EASTLAKE HOUSE WITH A SQUARE TOWER", "  1. FOUNDATION (the ledge-stone base).\n" + jointed(
        " (the square tower's lower storeys are part of it)",
        " (it carries the tower's top storey and the front gable)") + """
  5. The CORNICE-E parts round the eave band (they stop at the tower); ROOF onto the lip at
     the wall tops, round the tower; CHIMNEY down through its pocket; GABLE (the star
     ornament) on the front gable's rake.
  6. Tower: the CORNICE-T parts round its top band; TOWER-roof (the pyramid, its
     pineapple finial printed on it) on the band's lip.
  7. Porch: """ + top_porch(lace=True) + """; STOOP-back at the back door.
""", """The PORCH-deck and PORCH-top print upside down; the GABLE and the PORCH-lace face-up (on
their backs); the tower roof, the finial and the chimney upright.
"""),
    "magnolia": ("THE MAGNOLIA - TWIN-GABLED HOUSE WITH AN ENTRY LOGGIA", """  1. FOUNDATION (the V-jointed ashlar base, with the loggia's floor).
  2. WALLS-1 onto the foundation's lip (the brick ground storey, with the loggia sunk into
     its front).
  3. JOINT (the band between the storeys, with the loggia's ceiling) onto WALLS-1's lip; the
     CORNICE-J parts round it (they run on over the loggia); then WALLS-2 onto the joint's lip
     (the shingled upper storey and both front gables).
  4. LOGGIA (the arcade screen) into the front of the loggia, on its floor, under the joint.
  5. Windows and doors: push each plug into its opening from outside (the front doors are
     in the back wall of the loggia).
  6. The CORNICE-E parts round the eave band; ROOF onto the lip at the wall tops; CHIMNEY
     down through its pocket; the two GABLEs (arcade ornaments) on the front gables' rakes.
  7. STEPS up to the loggia at the front, STOOP-back at the back door.
""", """The LOGGIA and the GABLEs print face-up (on their backs); the walls, the joint, the roof and
the chimney upright.
"""),
    # ---- the third batch: Colonial
    "whitmore": ("THE WHITMORE - GEORGIAN COLONIAL", """  1. FOUNDATION (English-bond brick under a moulded water table).
  2. WALLS-1 onto the foundation's lip (the two box bays are part of it). Round each bay's top
     the CORNICE-B parts (the reeded frieze, then the copper crown); a BAY-roof on each, against
     the wall under the joint.
  3. JOINT onto WALLS-1's lip; the CORNICE-J parts round it (they stop either side of the
     portico); then WALLS-2 onto the joint's lip (the pediment's gable wall is part of it).
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the round-headed French window over the portico and the oculus in the pediment too); a
     pair of SHUTTERs beside each shuttered window.
  5. The portico: PORTICO-floor against the front of the pavilion; the two PORTICO-pilasters
     flat on the wall either side of the door; PORTICO-top (the entablature, deck and both
     columns in one piece, so no column is glued on its own) lowered onto the floor, each
     column's foot into its recess, its back against the wall and the pilasters; the three
     BALCONY-rail runs on its deck (the front, then the two returns); STEPS-front.
  6. The CORNICE-E parts round the eave band; PEDIMENT (the white tympanum with its raking
     cornices) on the gable wall round the oculus.
  7. ROOF onto the lip at the wall tops; a CHIMNEY into each end pocket; each DORMER-core into
     its DORMER, the DORMERs into their pockets on the front slope, a DORMER-roof on each.
  8. STOOP-back at the back door.
""", """The PORTICO-top (on its flat deck, the columns standing up; brim on) and the cornices' upper
parts print upside down; the pilasters, the balcony rails and the PEDIMENT flat on their backs; the dormers, the
chimneys and the roof upright.
"""),
    "westbrook": ("THE WESTBROOK - COLONIAL REVIVAL WITH A BOWED PORTICO", """  1. FOUNDATION (rubble under a dressed cap).
  2. WALLS-1 onto the foundation's lip (the west wing is part of it); the CORNICE-W parts round
     the wing's top; ROOF-wing on it, against the main wall under the joint.
  3. JOINT onto WALLS-1's lip; the CORNICE-J parts round it (they stop at the wing's roof and
     behind the portico); then WALLS-2 onto the joint's lip.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the fanlit entrance and the French doors under the portico, the pair onto the balcony);
     a pair of SHUTTERs beside each shuttered window.
  5. The portico: PORTICO-floor against the front (see the deck note); PORTICO-top (the curved
     entablature, deck and all six columns in one piece, so no column is glued on its own)
     lowered onto it, each column's foot into its recess in the planks, its ends against the
     wall; BALCONY-rail on its edge (its two straight ends run back to the wall); STEPS-front.
  6. The CORNICE-E parts round the eave band; ROOF onto the lip at the wall tops; a CHIMNEY
     into each pocket at the ridge; each DORMER-core into its DORMER, the DORMERs into their
     pockets, a DORMER-roof on each.
  7. STOOP-back at the back door.
""", """The PORTICO-top (on its flat deck, the columns standing up; brim on) and the PORTICO-floor
print upside down; the balustrade upright; the dormers, the chimneys and the roof upright.
"""),
    "pennock": ("THE PENNOCK - PENNSYLVANIA FIELDSTONE COLONIAL", """  1. FOUNDATION (dry-laid ledgestone).
  2. WALLS-1 onto the foundation's lip (the kitchen ell at the back is part of it). Round the
     ell's top the CORNICE-ELL parts (the whirl frieze, then the white crown); ELL-gable on
     the ell's north wall top, between the cornice ends.
  3. JOINT onto WALLS-1's lip; the CORNICE-J parts round it (they stop either side of the
     ell's roof); then WALLS-2 onto the joint's lip (both gable walls are part of it).
  4. PENT-S, the pent roof, across the front on the joint cornice, its back against WALLS-2.
  5. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the front door's hood and consoles are part of it); a pair of SHUTTERs beside each
     shuttered window, their strap hinges on the outer sides.
  6. The CORNICE-E parts round the eave band (across the gable feet too); PENT-E and PENT-W
     on the cornice across each gable foot.
  7. ROOF onto the lip at the wall tops; a CHIMNEY into each end pocket; each DORMER-core into
     its DORMER, the DORMERs into their pockets on the front slope, a DORMER-roof (tin) on each.
  8. ELL-roof onto the ell's lip, against the back wall; ELL-chimney into its pocket.
  9. STOOP against the front under the door, STEPS-front in front of it, a SETTLE either side
     of the door on the stoop; STOOP-back and STOOP-ell at the back doors.
""", """The cornices' upper parts print upside down; the pents print as they sit (the soffit on the
bed); the DORMER-roofs stand on their front ends; the settles, the dormers, the chimneys,
the stoop and the roofs upright. The datestone (J P 1768) is carved in the west gable.
"""),
    "oakhurst": ("THE OAKHURST - SOUTHERN COLONIAL WITH A GIANT PORTICO", """  1. FOUNDATION (the raised red-brick basement with its arched vents).
  2. WALLS-1 onto the foundation's lip (the east wing is part of it). Round the wing's top the
     CORNICE-W parts (the lotus frieze, then the white crown); TERRACE-deck onto the wing's
     lip (see the deck note); the three TERRACE-rail runs on its edge (the long sides first).
  3. JOINT onto WALLS-1's lip; the CORNICE-J parts round it (they stop either side of the
     terrace); then WALLS-2 onto the joint's lip.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the entrance, the French doors onto the balcony and the terrace); a pair of SHUTTERs
     beside each shuttered window.
  5. BALCONY on the joint cornice over the entrance; its three BALCONY-rail runs into the
     grooves along its edges.
  6. The CORNICE-E parts round the eave band (they stop at the portico).
  7. The portico: PORTICO-base against the basement, PORTICO-floor on it (see the deck note),
     STEPS-front; the four PORTICO-columns, each foot into its recess in the floor;
     PORTICO-beam on the columns (the peg on each capital goes up into its pocket), its ends
     against the wall; the CORNICE-P parts round the beam; PORTICO-ceiling up inside the beam.
  8. ROOF onto the lip at the wall tops (its front runs out over the portico as the
     pediment's roof); PEDIMENT on the beam under it; a CHIMNEY into each pocket; each
     DORMER-core into its DORMER, the DORMERs into their pockets on the end slopes, a
     DORMER-roof on each.
  9. CUPOLA into the pocket on the ridge, CUPOLA-dome (its finial printed on it) on it.
 10. STOOP-back at the back door.
""", """The PORTICO-floor, the TERRACE-deck and the PORTICO-ceiling print upside down; the columns
upright (brim on); the railings, the balustrade runs and the PEDIMENT flat on their backs;
the beam, the cupola, the dome, the dormers, the chimneys and the roof upright.
"""),
    "vantassel": ("THE VAN TASSEL - DUTCH COLONIAL WITH A GAMBREL ROOF", """  1. FOUNDATION (field boulders under a sandstone sill).
  2. WALLS onto the foundation's lip: the whole storey of sandstone and both shingled gable
     ends in one part (two colours: see its plate name).
  3. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the quarter-round lights in the gables too); a pair of SHUTTERs beside each shuttered
     window.
  4. The CORNICE-E parts round the eave band (across the gable feet too).
  5. ROOF onto the lip at the wall tops: the gable walls slip up inside its ends, the kick
     sweeps out over the porch. A CHIMNEY into each pocket at the ends of the ridge.
  6. DORMER-core into the DORMER, the DORMER into its pocket on the back slope, DORMER-roof on it.
  7. The porch: PORCH-base against the front, PORCH-deck on it (see the deck note), the six
     PORCH-posts, each plinth into its recess in the deck; PORCH-beam on the posts under the
     kick (the peg on each post's cap goes up into its pocket); STEPS-front.
  8. STOOP-back at the back door.
""", """The ROOF prints standing on its west end (its section is the same all along, so the kick
and the eaves need no support); the PORCH-deck upside down; the DORMER-roof lying on its
underside; the posts, the walls, the dormer and the chimneys upright.
"""),
    "hathaway": ("THE HATHAWAY - NEW ENGLAND SALTBOX", """  1. FOUNDATION (split granite).
  2. WALLS-1 onto the foundation's lip (the lean-to behind is part of it); the CORNICE-L parts
     round the lean-to's eave (three sides).
  3. JOINT onto WALLS-1's lip at the front block; the CORNICE-J parts round it; WALLS-2 onto the
     joint's lip (both front gables are part of it).
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the swan-neck doorway at the front, the attic lights in the gables).
  5. The CORNICE-E parts round the front eave band (across the gable feet too).
  6. A LEAN-gable on the top of each of the lean-to's end walls, against the front block.
  7. ROOF onto the lips at the wall tops (it runs from the front eave over the ridge and all the
     way down the catslide to the lean-to's eave); CHIMNEY into the pocket at the ridge.
  8. STOOP-front and STOOP-back (granite steps) at the doors.
""", """The ROOF prints standing on its west end; the cornices' upper parts upside down; the walls,
the lean-to's gables and the chimney upright.
"""),
    "chatham": ("THE CHATHAM - CAPE COD", """  1. FOUNDATION (tabby: lime and oyster shell).
  2. WALLS onto the foundation's lip: the whole storey, both gables and the east wing in one part.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the hooded windows, the cross-and-bible doors, the lights in the gables); a pair of
     SHUTTERs beside each shuttered window.
  4. The CORNICE-E parts round the main eave band (across the west gable's foot; they stop where
     the wing meets the house); the CORNICE-W parts round the wing's eave.
  5. ROOF onto the lip at the wall tops; CHIMNEY into the pocket at the ridge; each DORMER-core
     into its DORMER, the three DORMERs into their pockets on the front slope, a DORMER-roof on
     each.
  6. WING-roof onto the wing's lip, against the east gable.
  7. STOOP-front (the millstone) under the front door, STOOP-back at the back door.
""", """The cornices' upper parts print upside down; the walls, the roofs, the dormers, the chimney
and the millstone step upright.
"""),
    "winthrop": ("THE WINTHROP - GARRISON COLONIAL", """  1. FOUNDATION (galleted stone: chips of flint pressed into the joints).
  2. WALLS-1 onto the foundation's lip: the brick lower storey (rat-trap bond) in one part.
  3. JOINT onto WALLS-1: the girt. At the front it runs out 5 mm past the brick wall; that
     overhang (the jetty) carries the upper storey.
  4. WALLS-2 onto the JOINT's lip: the clapboard upper storey and both gables in one part.
  5. The six DROPs (turned acorns) under the jetty's edge, each tongue up into its pocket: two
     at the corners, four between the windows.
  6. Windows and doors: clip off the supports and push each plug into its opening from outside
     (segmental-arched lights below, key-capped lights above, small lights in the gables, a
     Tudor-arched door front and back).
  7. The CORNICE-J parts round the joint, the CORNICE-E parts round the eave band; each ring is in
     two halves that meet the chimneys at the gable ends.
  8. ROOF onto the lip at the wall tops.
  9. The two CHIMNEYs stand on the ground against the gables, up through the notches in the rakes.
 10. STOOP-front and STOOP-back (stone steps) at the doors.
""", """The cornices' upper parts and the acorn drops print upside down; the walls, the roof and the
chimneys print upright.
"""),
    "ellsworth": ("THE ELLSWORTH - COLONIAL REVIVAL WITH A TOWER", """  1. FOUNDATION (cobblestones in rows).
  2. WALLS-1 onto the foundation's lip: the whole first storey and the tower's first storey in one
     part.
  3. JOINT onto WALLS-1, then WALLS-2 onto its lip: the second storey and the tower's upper two
     stages in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (divided-sash windows below, six-over-one windows above, round-headed lights in the tower,
     the leaded doorway front and back). The two TOWER-panels go on the bare fields of the
     tower's top stage.
  5. The CORNICE-J parts round the storey joint (tower included), the CORNICE-E parts round the
     eave (they stop against the tower), the CORNICE-T parts round the tower's top.
  6. ROOF onto the lip at the wall tops; CHIMNEY into its pocket; each DORMER-core into its DORMER,
     the DORMERs into their pockets, a DORMER-roof on each and a DORMER-urn in the gap of each
     broken pediment, its tongue into the slot in the dormer's face.
  7. TOWER-roof (its finial printed on it) onto the tower's cornice.
  8. The porch: """ + top_porch(lace=True).replace("post", "column").replace("beams, columns", "beams, pedestals, columns") + """;
     PORCH-pediment over the steps.
  9. STOOP-back at the back door.
""", """The cornices' upper parts and the porch deck print upside down; the walls, the roofs, the tower
roof, the dormers, the urns and the chimney print upright; the PORCH-top
prints upside down on its flat roof, the columns standing up; the PORCH-lace pieces face-up.
"""),
    "fairhaven": ("THE FAIRHAVEN - COLONIAL REVIVAL WITH BAYS", """  1. FOUNDATION (snecked stone).
  2. WALLS-1 onto the foundation's lip: the whole first storey with both bays in one part.
  3. JOINT onto WALLS-1, then WALLS-2 onto its lip: the second storey, the bays, both end gables
     and the front cross-gable in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (ogee-hooded windows below, consoled windows above, the Palladian window in the front
     gable, a lunette in each end gable, the double doors front and back).
  5. The CORNICE-J parts round the storey joint, the CORNICE-E parts round the eave (they wrap
     round the bays and across the gable ends).
  6. ROOF onto the lip at the wall tops; the two CHIMNEYs into their pockets; a BAY-roof on each
     bay's cornice, under the main eave.
  7. The veranda: """ + top_porch(lace=True) + """.
  8. STOOP-back at the back door.
""", """The cornices' upper parts, the porch deck and the PORCH-top print upside down (the top on its
flat roof, the posts standing up); the walls, the roofs and the chimneys print upright; the
PORCH-lace pieces face-up.
"""),
    "prescott": ("THE PRESCOTT - FEDERAL", """  1. FOUNDATION (brownstone, a band of vermiculated blocks along its top).
  2. WALLS-1 onto the foundation's lip: the whole first storey in one part.
  3. JOINT onto WALLS-1, then WALLS-2 onto its lip: the whole second storey in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (blind-arched windows with carved fans below, tablet-capped windows above, the tripartite
     window over the entrance, the Adam doorway at the front and a plainer one at the back).
  5. The CORNICE-J parts round the storey joint, the CORNICE-E parts round the eave.
  6. ROOF onto the lip at the wall tops; the four CHIMNEYs into their pockets.
  7. The roof balustrade: BALUSTRADE-front and BALUSTRADE-back along the level curb at the roof's
     edge, then BALUSTRADE-west and BALUSTRADE-east between them (their end pedestals meet at the
     corners); each run is glued by its whole flat foot.
  8. STEPS-front (brownstone, fitted to the foundation) under the front door, STOOP-back at the
     back door.
""", """The cornices' upper parts print upside down; the walls, the roof, the chimneys and the steps
upright; the balustrade runs on their feet.
"""),
    "bellerive": ("THE BELLERIVE - FRENCH COLONIAL (LOUISIANA CREOLE)", """  1. FOUNDATION (a brick sill).
  2. WALLS-1 onto the foundation's lip: the raised ground storey (rose stucco, spalled to the
     brick here and there) in one part.
  3. JOINT onto WALLS-1, then WALLS-2 onto its lip: the main storey (colombage: timber framing
     with brick between) in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (arched batten doors and windows below, the tall French doors of the main storey, casements
     of the same pattern across the back). A pair of SHUTTERs beside each French door and each
     back casement: the timbers stop at the shutters' edges, so each shutter's flat back glues
     to the brick.
  5. The CORNICE-J parts round the storey joint, the CORNICE-E parts round the eave.
  6. The gallery: GALLERY-deck (the planks, the frame, the joists and the stuccoed columns in
     one piece) stands on its columns across the front and down both ends of the house, its
     inner edge against the joint cornice. GALLERY-top (the colonnettes, the railings, the cutwork frieze
     and the flat top in one piece, so no post is glued on its own) lowered onto the deck: the
     peg under each colonnette drops into its socket in the planks. GALLERY-roof (the cypress
     skirt roof) on the top's flat, up against the wall under the eave cornice.
  7. STAIR up to the gallery at the front: its cheeks wrap the two columns either side.
  8. ROOF onto the lip at the wall tops; the two CHIMNEYs into their pockets; each DORMER-core
     into its DORMER, the two DORMERs into their pockets on the front slope, a DORMER-roof on
     each.
""", """The cornices' upper parts print upside down; the GALLERY-deck prints upside down (its first
1.2 mm are the planks: change to the Rose of the columns on the first layer above it); the
GALLERY-top prints upside down on its flat, the colonnettes standing up; the walls, the roofs,
the stair, the dormers and the chimneys print upright; the shutters on their backs.
"""),
    "pinckney": ("THE PINCKNEY - CHARLESTON SINGLE HOUSE", """  1. FOUNDATION (brick with iron-grilled vents).
  2. WALLS-1 onto the foundation's lip: the tuckpointed brick ground storey in one part.
  3. JOINT onto WALLS-1, then WALLS-2 onto its lip: the weatherboard upper storey and both
     gables in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (crossette windows below, Gibbs windows above, the jib doors onto the upper piazza, the
     house door halfway down the piazza, the back door, a louvred demilune in each gable). A
     pair of SHUTTERs beside each window on the street front, the east side and the back.
  5. The CORNICE-J parts round the storey joint, the CORNICE-E parts round the eave (across both
     gables' feet, so each gable reads as a pediment).
  6. ROOF onto the lip at the wall tops; the two CHIMNEYs into their pockets on the ridge.
  7. The lower piazza: PIAZZA-deck (planks, piers and skirt) against the west wall; PIAZZA-top-1
     (the Tuscan columns, the railings, the crescent frieze and the planked floor of the upper
     piazza, all one piece) lowered onto it, the peg under each column into its socket; the
     PIAZZA-steps-0 against the deck's street end.
  8. PIAZZA-screen (the street screen wall) on the deck across the piazza's street end, between
     the corner column and the house, and the DOOR-piazza into it.
  9. The upper piazza: PIAZZA-2-top (the palmetto colonnettes, the cracked-ice railings and the
     frieze in one piece) onto the planked floor, each peg into its socket; PIAZZA-roof (the
     shed roof) on its flat top, up against the wall under the eave cornice.
 10. STOOP-back at the back door.
""", """The cornices' upper parts print upside down; so do the PIAZZA-deck and both piazza tops (on
their flat tops, the columns standing up). PIAZZA-top-1's first 1.2 mm are the upper piazza's
floor planks: load a wood brown and change to White on the first layer above 1.2 mm. The
walls, the roofs, the screen and the chimneys print upright; the shutters on their backs.
"""),
    "randolph": ("THE RANDOLPH - TIDEWATER VIRGINIA", """  1. FOUNDATION (English bond under a rubbed-brick water table).
  2. WALLS-1 onto the foundation's lip: the whole ground storey in one part.
  3. JOINT onto WALLS-1, then WALLS-2 onto its lip: the upper storey and both clipped gables
     in one part (the gables' tops slope back to take the roof's clipped ends).
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (segmental-pediment windows below, rosette-capped windows above, two small lights in each
     gable, the Doric frontispiece and the back door).
  5. The CORNICE-J parts round the storey joint, the CORNICE-E parts round the eave (across the
     gable feet).
  6. ROOF onto the lip at the wall tops: its clipped ends settle on the sloping tops of the
     gables. The two CHIMNEYs (Stratford clusters) into their pockets on the ridge; each
     DORMER-core into its DORMER, the six DORMERs into their pockets, a DORMER-roof on each.
  7. The portico: PORTICO-deck against the front under the door; PORTICO-top (the Roman Doric
     columns, the railings and the triglyph entablature in one piece) onto it, each peg into
     its socket; PORTICO-roof on its flat top against the wall; PORTICO-steps-0 at the front.
  8. STOOP-back at the back door.
""", """The cornices' upper parts, the PORTICO-deck and the PORTICO-top print upside down (the top on
its flat roof, the columns standing up); the walls, the roofs, the chimney clusters and the
dormers print upright.
"""),
    "stauffer": ("THE STAUFFER - PENNSYLVANIA GERMAN", """  1. FOUNDATION (a sandstone plinth).
  2. WALLS-1 onto the foundation's lip: the whitewashed limestone storey in one part.
  3. FOREBAY (the forebay's floor, the joists' ends showing under it) against the front of
     WALLS-1, its top level with the lip.
  4. JOINT (the girt) onto WALLS-1's lip: at the front it runs out over the FOREBAY floor.
  5. WALLS-2 onto the joint's lip: the log storey and both boarded gables in one part; a
     HEXSIGN into the round pocket in each gable.
  6. Windows and doors: clip off the supports and push each plug into its opening from outside
     (pegged windows in the stone storey, pairs of casements in the log storey, the Dutch door
     under the forebay, the hooded side door, the back door). A pair of SHUTTERs beside each
     window of the stone storey.
  7. The CORNICE-J parts round the girt, the CORNICE-E parts round the eave (across the gable
     feet).
  8. ROOF onto the lip at the wall tops; CHIMNEY into its pocket.
  9. BAKEOVEN against the east gable between the two lower windows, BAKEOVEN-roof on it (the
     flue comes up through its hole).
 10. STOOP-0 under the front door, STOOP-2 at the back door, STOOP-3 at the side door.
""", """The cornices' upper parts and the FOREBAY print upside down; the hex signs and shutters on
their backs; the walls, the roofs, the chimney and the bake oven upright.
"""),
    "porter": ("THE PORTER - CONNECTICUT RIVER VALLEY", """  1. FOUNDATION (random rubble with ribbon pointing, under the house and the ell).
  2. WALLS-1 onto the foundation's lip: the whole ground storey and the one-storey kitchen ell
     in one part.
  3. JOINT onto WALLS-1, then WALLS-2 onto its lip: the upper storey and both gables in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (pedimented windows below, bull's-eye-capped windows above, a small light in each gable,
     the Connecticut Valley doorway, the back door; the ell's windows and its batten door).
  5. The CORNICE-J parts round the storey joint (they stop against the ell's roof), the
     CORNICE-E parts round the eave (across the gable feet), the CORNICE-ELL parts round the
     ell's eave (they stop against the house).
  6. ROOF onto the lip at the wall tops; the two CHIMNEYs into their pockets. ELL-roof onto the
     ell's lip, its back against the east gable.
  7. The ell's porch: PORCH-deck in the angle between the ell and the house; PORCH-top (the
     ringed posts, the sunburst railings and the frieze in one piece) onto it, each peg into
     its socket; PORCH-roof on its flat top against the ell's wall; PORCH-steps-0 at the front.
  8. STOOP-0 under the front door, STOOP-2 at the back door.
""", """The cornices' upper parts, the PORCH-deck and the PORCH-top print upside down (the top on its
flat roof, the posts standing up); the walls, the roofs and the chimneys print upright.
"""),
    "pingree": ("THE PINGREE - SALEM FEDERAL", """  1. FOUNDATION (bush-hammered granite).
  2. WALLS-1 onto the foundation's lip: the whole ground storey in one part.
  3. JOINT-1 onto WALLS-1, WALLS-2 onto its lip; JOINT-2 onto WALLS-2, WALLS-3 onto its lip:
     one part for each storey.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (splayed-lintel windows below, fluted-apron windows on the first floor, kneeled windows in
     the top storey, the elliptical-fanlight entrance, the balcony doors over it, the back door).
  5. The CORNICE-J1 parts round the first joint, the CORNICE-J2 parts round the second, the
     CORNICE-E parts round the eave.
  6. ROOF onto the lip at the wall tops; the two CHIMNEY pairs into their pockets at the ends.
  7. The belvedere: CUPOLA-walls on the roof's flat deck, a window in each face, the CORNICE-CUP
     parts round its top, CUPOLA-roof on them (the gilded eagle is printed with it: its one
     filament change).
  8. The portico: PORTICO-floor (the paving and the half-round steps) against the foundation
     under the door; PORTICO-top (the four columns, the curved entablature, the cornice and the
     roof, all one piece) lowered onto it, the peg under each column into its socket;
     PORTICO-balustrade on the roof, under the balcony doors.
  9. STOOP-back at the back door.
""", """The cornices' upper parts and the PORTICO-top print upside down (the top on its flat roof, the
columns standing up); the walls, the roofs, the belvedere, the chimneys, the portico floor and
the balustrade print upright.
"""),
    "alvarado": ("THE ALVARADO - SPANISH COLONIAL", """  1. FOUNDATION (coquina blocks).
  2. WALLS-1 onto the foundation's lip: the whole ground storey in one part.
  3. JOINT onto WALLS-1, WALLS-2 onto its lip: the whole upper storey in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the ground-floor casements behind their rejas, the upper casements under scalloped
     lintels, the three glazed plank doors onto the balcony, the studded portal in its alfiz,
     the back door).
  5. The CORNICE-J parts round the joint (they stop at the balcony, whose deck takes their
     place), then the CORNICE-E parts round the eave.
  6. ROOF onto the lip at the wall tops; the two CHIMNEY stacks into their pockets.
  7. The balcony: BALCONY-deck against the front wall under the glazed doors (its carved
     brackets flat on the wall); BALCONY-top (the posts with their zapatas, the spindle
     railings and the scalloped frieze in one piece) lowered onto it, each peg into its
     socket; BALCONY-roof on its flat top against the wall.
  8. The garden: GARDENWALL against the east end, its coping on top, the GATE into the arch.
  9. STOOP-0 under the portal, STOOP-2 at the back door.
""", """The cornices' upper parts, the BALCONY-deck and the BALCONY-top print upside down (the top on its
flat roof, the posts standing up); the walls, the roofs, the garden wall and the chimneys print
upright.
"""),
    "brenton": ("THE BRENTON - NEWPORT GEORGIAN", """  1. FOUNDATION (pillow-dressed granite).
  2. WALLS-1 onto the foundation's lip: the whole ground storey in one part.
  3. JOINT onto WALLS-1, WALLS-2 onto its lip: the whole upper storey in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (bolection windows below, arch-headed windows above, the shell-hood doorway with its
     pineapple at the front, the flat-hooded door at the back).
  5. The CORNICE-J parts round the joint, then the CORNICE-E parts round the eave.
  6. ROOF-lower (the steep slopes of the gambrel) onto the lip at the wall tops.
  7. The dormers: each DORMER-core into its DORMER, the DORMER into its pocket in the lower
     slope (standing on its seat), its DORMER-roof on top.
  8. ROOF-upper (the walk, its ring railing and the tin roof, one piece) onto the lower roof's
     top, the groove under the walk over the lip round the break.
  9. The two CHIMNEY stacks into their pockets in the upper roof, the crosses to the street.
 10. STOOP-0 under the front door, STOOP-2 at the back door.
""", """The cornices' upper parts print upside down; the walls, both roofs (the upper one standing on
its walk), the dormers and the chimneys print upright.
"""),
    "ridgely": ("THE RIDGELY - BALTIMORE FEDERAL ROW", """  1. FOUNDATION (boasted brownstone), open under the middle house for the carriage passage.
  2. PASSAGE-vault (the barrel vault and its two side walls, one piece) into the gap in the
     foundation, from front to back.
  3. WALLS-1 onto the foundation's lip, over the vault: the whole ground storey of the row in
     one part.
  4. JOINT onto WALLS-1, WALLS-2 onto its lip: the whole upper storey and both gable ends.
  5. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the parlour windows under marble flat arches, the chamber windows under beaded lintels,
     the six fanlight doorways).
  6. PASSAGE-arch-S and PASSAGE-arch-N round the passage's mouths, on the bare patch of wall
     left for them.
  7. The CORNICE-J parts round the joint, then the CORNICE-E parts round the eave.
  8. ROOF between the gable walls onto the lip at the eave walls; the four CHIMNEY stacks into
     their pockets on the ridge.
  9. The dormers: each DORMER-core into its DORMER, the DORMER into its pocket in the roof
     (standing on its seat), its DORMER-roof on top.
 10. A white marble STOOP at every door.
""", """The cornices' upper parts print upside down; the passage vault prints standing on end, its
arches face-up; the walls, the roof, the dormers, the chimneys and the stoops print upright.
"""),
    "arroyo": ("THE ARROYO - CALIFORNIA CRAFTSMAN BUNGALOW", """  1. FOUNDATION (clinker brick).
  2. WALLS onto the foundation's lip: the whole storey and both gables in one part, the knee
     braces under the rakes printed with it.
  3. Windows, doors and the two gable vents: clip off the supports and push each plug into its
     opening from outside.
  4. The CORNICE-E parts round the eave (they stop at the porch roof and at the chimney).
  5. ROOF between the gable walls onto the lip on the eave walls.
  6. CHIMNEY against the bare patch of the east wall, up through the notch in the eave.
  7. The porch: PORCH-deck against the foundation; PORCH-top (the columns on their pedestals,
     the porch walls and the beams, one piece) onto it, each peg into its socket; PORCH-roof on
     its flat top against the front wall; PORCH-steps-0 at the front.
  8. STOOP-back at the kitchen door.
""", """The cornice's upper parts, the PORCH-deck and the PORCH-top print upside down; the walls, the
roofs and the chimney print upright.
"""),
    "hollister": ("THE HOLLISTER - AMERICAN FOURSQUARE", """  1. FOUNDATION (rock-faced concrete block), with the box bay's footing on the east side.
  2. WALLS-1 onto the foundation's lip: the whole ground storey and the box bay in one part.
  3. JOINT onto WALLS-1, WALLS-2 onto its lip: the whole upper storey in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside.
  5. The CORNICE-J parts round the joint, the CORNICE-BAY parts round the bay, the CORNICE-E
     parts round the eave.
  6. BAY-roof onto the bay's lip against the east wall.
  7. ROOF onto the lip at the wall tops; CHIMNEY into its pocket in the back slope.
  8. The dormers: each DORMER-core into its DORMER, the DORMER into its pocket (standing on its
     seat), its DORMER-roof on top.
  9. The porch: PORCH-deck against the foundation; PORCH-top (columns, railings and beams, one
     piece) onto it, each peg into its socket; PORCH-roof on its flat top against the front
     wall; PORCH-steps-0 at the door.
 10. STOOP-back at the back door.
""", """The cornices' upper parts, the PORCH-deck and the PORCH-top print upside down; the walls, the
roofs, the dormers and the chimney print upright.
"""),
    "wrightwood": ("THE WRIGHTWOOD - PRAIRIE SCHOOL", """  1. FOUNDATION (long limestone plinth blocks) under the centre block and both wings.
  2. WALLS-1 onto the foundation's lip: the whole ground storey and both wings in one part (Roman
     brick to the sill line, then stucco: one filament change).
  3. JOINT onto WALLS-1, WALLS-2 onto its lip: the centre block's upper storey in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside.
  5. The CORNICE-WINGW and CORNICE-WINGE parts round the wings, the CORNICE-J parts round the
     joint, the CORNICE-E parts round the main eave.
  6. WING-roof-W and WING-roof-E onto the wing lips against the centre block.
  7. ROOF onto the lip at the wall tops; CHIMNEY into its pocket on the ridge.
  8. The terrace: TERRACE (floor, parapet walls and piers) against the front wall;
     TERRACE-coping-W and -E (copings, pier caps and planter urns) on top; TERRACE-steps
     into the gap.
  9. STOOP-back at the back door.
""", """The cornices' upper parts print upside down; the walls, the roofs, the terrace and the chimney
print upright.
"""),
    "ashcombe": ("THE ASHCOMBE - TUDOR REVIVAL", """  1. FOUNDATION (squared rubble stone) under the house and the front gable.
  2. WALLS-1 onto the foundation's lip: the whole brick ground storey, the front gable included.
     Paint the raised diaper bricks a darker, over-burnt red.
  3. JOINT onto WALLS-1, WALLS-2 onto its lip: the whole half-timbered upper storey with its three
     gables in one part. Paint the raised timbers oak, the render between them cream.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the stone-framed ones print oak, then stone from the wall face out).
  5. The CORNICE-J parts round the jetty, the CORNICE-E parts round the eave.
  6. CHIMNEY on the ground against the front wall beside the door, into its notch through both
     cornices.
  7. ROOF onto the lip at the wall tops; the three BARGE boards on the gable ends.
  8. STOOP-front at the door, STOOP-back at the back door.
""", """The cornices' upper parts print upside down; the walls, the roof and the chimney print upright
(the chimney stone to the plinth, then brick); the bargeboards print flat, face up.
"""),
    "capistrano": ("THE CAPISTRANO - MISSION REVIVAL", """  1. FOUNDATION (plaster plinth with grilled vents) under the house and the tower.
  2. WALLS-1 onto the foundation's lip: the whole ground storey and the tower's foot in one part.
  3. JOINT onto WALLS-1, WALLS-2 onto its lip: the upper storey, the mission parapet and the
     bell tower up to its belfry, in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the arched ground windows print timber, then iron for the rejas; the front door prints
     timber, then clay for its portal).
  5. The CORNICE-J parts round the joint, the CORNICE-E parts round the eave, the CORNICE-T
     parts round the tower top.
  6. BELFRY-floor down the tower onto its ledge; the BELL's bar into the slots in the front
     arch's jambs from inside.
  7. ROOF onto the lip at the wall tops (it notches round the parapet and the tower); CHIMNEY
     into its pocket; PARAPET-cap on the parapet's shaped top.
  8. TOWER-roof (with its finial) on the tower top.
  9. The porch: PORCH-deck against the foundation; PORCH-top (columns, arches, low walls and
     beams, one piece) onto it, each peg into its socket; PORCH-roof on its flat top against
     the front wall; PORCH-steps-0 at the door.
 10. STOOP-back at the back door.
""", """The cornices' upper parts, the PORCH-deck, the PORCH-top and the BELL print upside down; the
PARAPET-cap prints flat; the walls, the roofs and the chimney print upright.
"""),
    "kittredge": ("THE KITTREDGE - AIRPLANE BUNGALOW", """  1. FOUNDATION (tapestry brick).
  2. WALLS onto the foundation's lip: the whole storey, both gables and the four inner walls that
     carry the cockpit, in one part.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside.
  4. The CORNICE-E parts round the eave.
  5. ROOF onto the lip at the wall tops (the cockpit's walls rise through its opening); CHIMNEY
     into its pocket on the ridge.
  6. COCKPIT-foot down through the roof onto the lip on the inner walls; COCKPIT-joint on it; the
     CORNICE-B parts round it (the belt over the ridge).
  7. COCKPIT onto the joint's lip: the upper room with its gables; the CORNICE-C parts round its
     eave; COCKPIT-roof on top.
  8. The porch: PORCH-deck against the foundation; PORCH-top (twin columns, railings and beams,
     one piece) onto it, each peg into its socket; PORCH-roof on its flat top against the front
     wall; PORCH-steps-0 at the door.
  9. STOOP-back at the back door.
""", """The cornices' upper parts, the PORCH-deck and the PORCH-top print upside down; the walls, the
cockpit, the roofs and the chimney print upright.
"""),
    "pullman": ("THE PULLMAN - CHICAGO BUNGALOW", """  1. FOUNDATION (a raised brick basement; it prints brick, then limestone for the water table).
  2. WALLS onto the foundation's lip: the whole storey and the canted bay in one part.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside
     (they print green, then limestone from the wall face out).
  4. The CORNICE-E parts round the eave, the bay included.
  5. CHIMNEY on the ground against the east wall, into its notch through the cornice.
  6. ROOF onto the lip at the wall tops; each DORMER-core into its DORMER, the DORMER into its
     pocket (standing on its seat), its DORMER-roof on top.
  7. STOOP at the front door (paint its cheek walls brick), STOOP-back at the back door.
""", """The cornice's upper parts print upside down; the walls, the roof, the dormers and the chimney
print upright.
"""),
    "lindenwald": ("THE LINDENWALD - SWISS CHALET BUNGALOW", """  1. FOUNDATION (cyclopean stonework).
  2. WALLS-1 onto the foundation's lip: the whole rubble-stone ground storey in one part.
  3. JOINT onto WALLS-1, WALLS-2 onto its lip: the whole log upper storey with both gables, the
     crossing log ends at the corners and the purlins under the rakes, in one part.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside
     (they print cream, then red for the shutters, heads and window boxes).
  5. The CORNICE-J parts round the joint, the CORNICE-E parts round the eave.
  6. ROOF onto the lip at the wall tops; CHIMNEY into its pocket on the ridge; BARGE-0 and
     BARGE-1 on the two gable ends.
  7. The porch: PORCH-deck against the foundation; PORCH-top (posts, railings, beams and the
     balcony floor, one piece) onto it, each peg into its socket; BALCONY-rail on the
     balcony's floor; PORCH-steps-0 at the door.
  8. STOOP-back at the back door.
""", """The cornices' upper parts, the PORCH-deck and the PORCH-top print upside down; the bargeboards
print flat; the walls, the roof, the chimney and the balcony railing print upright.
"""),
    "stickley": ("THE STICKLEY - CRAFTSMAN WITH SLEEPING PORCH", """  1. FOUNDATION (board-formed concrete).
  2. WALLS-1 onto the foundation's lip: the whole lap-sided ground storey in one part.
  3. JOINT onto WALLS-1, WALLS-2 onto its lip: the whole shaked upper storey with both gables.
  4. Windows and doors: clip off the supports and push each plug into its opening from outside.
  5. The CORNICE-J parts round the joint, the CORNICE-E parts round the eave.
  6. ROOF onto the lip at the wall tops; CHIMNEY into its pocket on the ridge.
  7. The two-tier porch on the east gable: PORCH-deck against the foundation; PORCH-top (posts,
     railings, beams and the sleeping porch's floor, one piece) onto it, each peg into its
     socket; SLEEP-top (the sleeping porch's posts, shaked parapets and beams, one piece) onto
     the floor, its pegs into the sockets in PORCH-top; SLEEP-roof on its flat top against the
     gable; PORCH-steps-0 at the east steps.
  8. The pergola: TERRACE against the foundation at the front door, TERRACE-steps into its
     front; PERGOLA (posts, beams and rafters, one piece) onto the terrace, its pegs into the
     sockets, the beam ends against the wall.
  9. STOOP-back at the back door.
""", """The cornices' upper parts, the PORCH-deck, both porch tops and the PERGOLA print upside down;
the walls, the roofs, the terrace and the chimney print upright.
"""),
    "sandoval": ("THE SANDOVAL - PUEBLO REVIVAL", """  1. FOUNDATION (a plastered plinth).
  2. WALLS-1 onto the foundation's lip: the whole lower storey, with the inner walls that carry
     the upper storey, in one part.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside
     (they print turquoise, then wood for the lintels from the wall face out).
  4. The CORNICE-1 parts (the viga ends) round the lower storey's top.
  5. ROOF-1 (the lower roof: deck, parapet and canales in one) onto the lip; the upper storey's
     walls pass up through its opening. CHIMNEY (the kiva stack) into its socket on the deck.
  6. WALLS-2 onto the lip on the inner walls, up through the lower roof; the CORNICE-2 parts
     round its top; ROOF-2 on its lip.
  7. The portal: PORCH-deck against the foundation; PORCH-top (log posts, zapatas, bancos and
     beams, one piece) onto it, each peg into its socket; PORCH-roof on its flat top against the
     front wall; PORCH-steps-0 at the door.
  8. STOOP-back at the back door. The HORNO stands on its own in the yard.
""", """The cornices' upper parts, the PORCH-deck and the PORCH-top print upside down; the walls, the
roof trays, the chimney and the horno print upright.
"""),
    "millbrook": ("THE MILLBROOK DEPOT - RAILROAD STICK STATION", """  1. FOUNDATION (drafted-margin ashlar).
  2. WALLS onto the foundation's lip: the whole depot and the agent's bay in one part (it prints
     chocolate to the chair rail, then gold).
  3. Windows and doors: clip off the supports and push each plug into its opening from outside.
     The sliding freight doors' leaves, tracks and hangers lie on the plain fields left in the
     siding.
  4. The CORNICE-E parts round the eave band.
  5. The SIGN boards into the plain fields high on the end walls, each glued by its whole back.
  6. ROOF onto the lip at the wall tops; DORMER on its seat in the front slope with DORMER-core
     inside it and DORMER-roof over it; each FLUE down through its pocket.
  7. The platform: PLATFORM-deck against the foundation along the track side; PLATFORM-top (the
     canopy, beams and round columns in one piece) lowered onto it, each column's peg into its
     socket in the planks, its back edge against the wall and round the bay; PLATFORM-roof on
     its flat top against the wall; PLATFORM-steps-0 at the west end.
""", """The cornice's upper part, the PLATFORM-deck and the PLATFORM-top print upside down; the name
boards print face up; the walls, the roof, the dormer and the flues print upright.
"""),
    "brendan": ("ST. BRENDAN'S CHURCH - GOTHIC REVIVAL", """  1. FOUNDATION (snecked rubble, with plinths under the buttresses).
  2. WALLS-1 onto the foundation's lip: the nave with its gables and buttresses and the tower's
     lower stage, one part.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside
     (the rose into the west gable, the louvres into the belfry once WALLS-2 is on).
  4. The CORNICE-E parts round the nave's eave band (they stop at the tower).
  5. The CLOCKs into the round plain fields on the tower's front and west faces, each glued by
     its whole back.
  6. ROOF onto the lip at the nave's wall tops, between the gables.
  7. JOINT (the tower's string course) onto the tower top of WALLS-1; the CORNICE-J parts round
     it; WALLS-2 (the belfry stage) onto the joint's lip.
  8. The CORNICE-T parts round the tower top; SPIRE (the deck, pinnacles, spire and cross in one)
     onto the lip.
  9. STEPS-west and STEPS-tower at the doors.
""", """The cornices' upper parts print upside down; the clocks print face up; the walls, the roof and
the spire print upright (the spire changes to stone for its cross).
"""),
    "harmon": ("HARMON TOWN HALL - ITALIANATE CIVIC HALL", """  1. FOUNDATION (cushion-rusticated limestone).
  2. WALLS-1 onto the foundation's lip: the ground storey and the tower's foot, one part.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside.
  4. JOINT onto WALLS-1; the CORNICE-J parts round it; WALLS-2 (the upper storey with the tower
     rising through the roof) onto the joint's lip.
  5. The CORNICE-E parts round the eave band (they stop at the tower); ROOF onto the lip.
  6. The TABLET and the three CLOCKs into their plain fields on the tower, glued by their backs;
     the belfry louvres into their arches.
  7. The CORNICE-T parts round the tower top; TOWER-roof (with its flagstaff) onto the lip.
  8. STEPS at the front door, STEPS-back at the back.
""", """The cornices' upper parts print upside down; the tablet and clocks print face up; the walls,
the roofs and the steps print upright (the tower roof changes colour for its flagstaff).
"""),
    "engine3": ("ENGINE COMPANY No. 3 - VILLAGE ENGINE HOUSE", """  1. FOUNDATION (the bevelled granite water table).
  2. WALLS-1 onto the foundation's lip: the apparatus floor and the hose tower's foot.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside (the two engine doors into their arches).
  4. JOINT; the CORNICE-J parts round it; WALLS-2 (the upper storey, both gables and the hose
     tower) onto the joint's lip.
  5. The CORNICE-E parts round the eave band; the NAME-STONE into its field in the front gable.
  6. ROOF onto the lip; CHIMNEY down through its pocket.
  7. The CORNICE-T parts round the tower top; TOWER-roof (with its finial) onto the lip.
  8. APRON before the engine doors; STEP-back at the back door.
""", """The cornices' upper parts print upside down; the name stone prints face up; the walls, roofs,
chimney and apron print upright.
"""),
    "lakeshore": ("THE LAKESHORE FREIGHT HOUSE - RAILROAD FREIGHT SHED", """  1. FOUNDATION (the timber crib).
  2. WALLS onto the crib's lip, with both gable ends.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside. The sliding doors' leaves, tracks and hoods lie on the plain
     fields left in the shiplap.
  4. The CORNICE-E parts round the eave band; the SIGN into its field over the track-side doors.
  5. ROOF onto the lip; STOVEPIPE down through its hole.
  6. DOCK-S along the track side and DOCK-N along the street side against the crib, each with its
     steps at the west end.
""", """The cornice's upper part and the two docks print upside down; the sign prints face up; the
walls, roof and stovepipe print upright.
"""),
    "pleasant": ("PLEASANT VALLEY SCHOOL - ONE-ROOM SCHOOLHOUSE", """  1. FOUNDATION (brick piers with lattice between).
  2. WALLS onto the foundation's lip, with both gables.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside.
  4. The CORNICE-E parts round the eave band; the NAME-BOARD into its field in the front gable.
  5. ROOF onto the lip; BELFRY onto its flat seat at the front of the ridge; CHIMNEY down
     through its pocket at the back.
  6. STEPS at the door.
""", """The cornice's upper part prints upside down; the name board prints face up; the walls, the roof,
the belfry and the chimney print upright.
"""),
    "thorne": ("THE THORNE LIVERY - LIVERY AND FEED STABLE", """  1. FOUNDATION (river cobbles).
  2. WALLS onto the foundation's lip, with both gables.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside (the hay door into the front gable).
  4. The CORNICE-E parts round the eave band; the SIGN into its field over the big doors; the
     HAY-HOOD into its field at the peak, glued by its back.
  5. ROOF onto the lip; CUPOLA onto its flat seat in the ridge.
  6. RAMP-front and RAMP-back at the big doors.
""", """The cornice's upper part prints upside down; the sign and the hay hood print on their backs;
the walls, roof, cupola and ramps print upright.
"""),
    "mxtower": ("MX TOWER - INTERLOCKING TOWER", """  1. FOUNDATION (the scored concrete plinth).
  2. WALLS-1 (the brick relay room) onto the foundation's lip.
  3. Windows and doors: clip off the supports and push each plug into its opening from outside.
  4. JOINT; the CORNICE-J parts round it; WALLS-2 (the operating floor) onto the joint's lip.
  5. The CORNICE-E parts round the eave band; the SIGN into its field on the west end.
  6. ROOF onto the lip.
  7. STAIR against the back wall, its head at the operator's door.
""", """The cornices' upper parts print upside down; the sign prints face up; the stair prints lying on
its outer stringer; the walls and roof print upright.
"""),
    "tank12": ("WATER TANK No. 12 - RAILROAD WATER TANK", """  1. FOOTINGS (the pad and nine footing blocks) on the layout.
  2. TRESTLE onto the footings, each post's peg into its socket.
  3. TANK onto the trestle's deck, the spout toward the track.
  4. ROOF onto the tank's rim.
""", """The trestle prints upside down on its deck; the footings, tank and roof print upright.
"""),
    "greenfield": ("THE GREENFIELD BANDSTAND - OCTAGONAL PARK BANDSTAND", """  1. DECK (the planked floor on its lattice skirt).
  2. TOP-top (the columns, railings, arches and roof slab in one piece) lowered onto it, each
     column's peg into its socket in the planks.
  3. ROOF (with its finial) on the top's flat roof.
  4. STEPS-0 at the front face.
""", """The deck and the top print upside down; the roof prints upright (it changes colour for its
finial).
"""),
    "blackwater": ("THE BLACKWATER COALING TOWER - TIMBER COALING TOWER", """  1. FOOTINGS on the layout, the long side (with the ladder's pad at its west end) along the track the chutes serve.
  2. TRESTLE onto the footings, each post's peg into its socket, the walkway toward the track.
  3. WALLS onto the deck, the door onto the walkway; CORNICE-B-lower (the strapped sill) round their foot.
  4. The windows and the walkway door into the bin house; SIGN on the plain field under the eave.
  5. CORNICE-E-lower onto the ledge under the eave, then CORNICE-E-upper on top of it.
  6. SHAFT onto its footing at the east end, its plain face against the bin house; its windows; CORNICE-S-lower, then CORNICE-S-upper, onto the ledge at its top.
  7. ROOF onto the bin house, notched round the shaft, the spout toward the shaft.
  8. HEAD-WALLS onto the shaft's cornice, the plain patch on the west face against the spout's end; its windows; CORNICE-H-course, then CORNICE-H-crown; HEAD-ROOF.
  9. HOIST-FOUNDATION beside the shaft, HOIST-WALLS onto it (the door toward the track); its windows and door; CORNICE-K-frieze, then CORNICE-K-crown; HOIST-ROOF; STACK down through the hole in the roof.
  10. CHUTE-1 and CHUTE-2 onto the two plain fields either side of the walkway door, the aprons out over the track; RAILING along the walkway's edge; LADDER at the walkway's west end, its tab flat on the deck.
""", """The trestle prints upside down on its deck; the walls, shaft (about 190 mm) and hoist house upright; the chutes and the sign on their backs; the ladder on its face; windows and doors face up with supports under their frames only.
"""),
    "stonehaven": ("THE STONEHAVEN TUNNEL PORTALS - SINGLE-TRACK STONE PORTALS (PAIR)", """  1. Lay the track first. Stand each PORTAL square across it, the date tablet up, the arch centred on the track (60 mm wide, 82 mm to the crown).
  2. LINER against the back of each portal, lined up with the arch; it glues by its whole end ring.
  3. WING-L and WING-R against the portal's sides, their angled ends flat on the portal's side faces, the walls splaying forward along the approach.
  4. Build the hillside behind and over the linings (foam, plaster cloth or a cardboard web), up to the cornice and the wing walls' copings. The kit has two of each part, one set for each end of the tunnel.
""", """Every part prints face up, flat on its back, with no supports; the linings stand on end.
"""),
    "sandhouse": ("THE BLACKWATER SAND HOUSE - LOCOMOTIVE SANDING PLANT", """  1. FOUNDATION on the layout, the long side with three windows toward the track.
  2. WALLS onto the foundation's lip; the windows and doors into their openings.
  3. CORNICE-E-lower onto the ledge under the eave, then CORNICE-E-upper on top of it.
  4. ROOF onto the walls; CHIMNEY onto its flat seat on the back slope.
  5. TOWER-FOOTINGS between the house and the track; TOWER-LEGS onto them, each peg into its socket, the open upper bay toward the track.
  6. TOWER-BIN down through the hole in the legs' plate, its flat bottom on the plate; TOWER-CAP on its top; SPOUTS under the outlet, raking out over the track.
  7. WET-BIN at the west end by the wet-sand doors, its open side toward the track; SAND-HEAP into it.
""", """The tower's legs print upside down on their plate and the bin on its top; the walls, roof, cap, spouts and bins upright. Windows and doors print face up with supports under their frames only.
"""),
    "enginehouse": ("THE BLACKWATER ENGINE HOUSE - TWO-STALL BRICK ENGINE HOUSE", """  1. Lay the two stall tracks first, 58 mm apart. FOUNDATION over them, its gaps at the stall doorways.
  2. WALLS onto the foundation; the side and back windows and the two gable oculi into their openings.
  3. DOOR-stall1 and DOOR-stall2 (the arched heads with their fanlights) into the stall doorways.
  4. CORNICE-E-lower onto the ledge under the eave, then CORNICE-E-upper on top of it.
  5. ROOF onto the walls; MONITOR onto the flat seat along the ridge; SMOKEJACK-1 and SMOKEJACK-2 onto their seats over the stalls.
  6. The door leaves (LEAF-L and LEAF-R, two of each): glue them into a doorway to shut the stall, or stand them open at right angles, the hinge edge against the jamb band.
""", """The walls (116 x 230 mm) fill the P1S/P2S bed; walls, roof and monitor print upright, the leaves flat. Windows and doors print face up with supports under their frames only.
"""),
    "yardoffice": ("THE BLACKWATER YARD OFFICE - TWO-STOREY YARD OFFICE", """  1. FOUNDATION on the layout, the bay toward the tracks.
  2. WALLS-1 (with the bay) onto the foundation; its windows and the door; JOINT onto WALLS-1.
  3. CORNICE-B-course round the bay's top, then CORNICE-B-crown; BAY-ROOF onto the bay, under the joint.
  4. CORNICE-J-lower round the joint, then CORNICE-J-crown; WALLS-2 onto the joint; its windows; SIGN on the plain field on the front.
  5. CORNICE-E-lower onto the ledge under the eave, then CORNICE-E-upper on top of it.
  6. ROOF onto the walls; LOOKOUT onto the flat seat at the top of the hip; CHIMNEY onto its seat on the back slope.
  7. STOOP under the door.
""", """Walls, roofs, lookout and chimney print upright. Windows and doors print face up with supports under their frames only.
"""),
    "montclair": ("THE MONTCLAIR - SECOND EMPIRE", "  1. FOUNDATION (reticulated brownstone).\n" + jointed() + """
  5. The CORNICE-E parts round the eave band, in three: -lower (the architrave and the bee
     frieze) onto the ledge, -course (the leaf and dart) on it, then -upper (the paired brackets
     and the crown, printed upside down) on top.
  6. MANSARD (it prints upside down) down over the walls onto the eave's crown. Each ADDIN
     (the roof windows; ADDIN-twin over the front door) pushes into its pocket from outside,
     plug first, until its frame's foot meets the slates; a drop of glue on the plug.
  7. CREST (upside down) onto the mansard's flat top, its key down into the groove along the
     band's top; ROOF-deck into the crest's seat; the CREST-iron strips into the grooves along the crest; the CHIMNEYs in
     their deck pockets.
  8. Veranda: """ + top_porch() + """; STOOP-back at the
     back door.
""", """Roof windows (ADDIN, on the Addins plates): each prints on its back with supports ON (tree,
on the build plate only) under its frame, like the windows. Start in the slate colour and
change once, at the height in the plate's name, to brownstone: the plug (the glass, and the
cheeks and little roof that show behind the frame) prints slate, the frame above it brownstone.
The CHIMNEYs change once to brownstone for their caps, the CREST once from brownstone to gold.
"""),
    "lafayette": ("THE LAFAYETTE - SECOND EMPIRE WITH A CORNER PAVILION", "  1. FOUNDATION (chequered stone).\n" + jointed(
        " (the first storey and the pavilion's)", " (the second storey and the pavilion's)") + """
  5. The CORNICE-E parts round the eave band and round the pavilion, in three: -lower (the
     ribbon course and the candelabra frieze), -course (the beaded dentils), then -upper (the
     leaf modillions and the crown, printed upside down).
  6. MANSARD (upside down) over the main house onto the eave's crown, its front-west corner
     cut away for the pavilion; then MANSARD-P (the pavilion's taller roof, also upside down)
     onto the pavilion's eave, its back faces meeting the main roof. The ADDINs and ADDIN-Ps
     (the roof windows) push into their pockets from outside, plug first.
  7. CREST (upside down) onto the main mansard's flat top, its key in the groove (it stops
     against the pavilion); ROOF-deck into its seat; the CREST-iron strips into their grooves; the CHIMNEYs in their
     deck pockets.
  8. Pavilion: PAV-CREST onto its mansard's top, keyed the same way, PAV-deck (its torch
     finial printed on it)
     into the seat, the PAV-iron strips into their grooves.
  9. Veranda: """ + top_porch() + """; STOOP-back at the
     back door.
""", """Roof windows (ADDIN and ADDIN-P, on the Addins plates): each prints on its back with supports
ON (tree, on the build plate only) under its frame, like the windows. Start in the slate colour
and change once, at the height in the plate's name, to ivory: the plug (the glass, and the
cheeks and little roof that show behind the frame) prints slate, the frame above it ivory.
The CHIMNEYs change once to ivory for their cornices, the CRESTs once from plum to ivory.
"""),
    "delacroix": ("THE DELACROIX - SECOND EMPIRE WITH A CORNER TOWER", "  1. FOUNDATION (pick-dressed sandstone).\n" + jointed(
        " (the first storey and the tower's)", " (the second storey and the tower's upper storeys)") + """
  5. The CORNICE-E parts round the eave band of the house and the tower (the pieces round the
     tower fit on from the side): -lower, then -upper on top.
  6. MANSARD (it prints upside down) down over the walls onto the eave's crown, its corner
     notched round the tower. """ + ADDIN_STEP + """.
  7. """ + CREST_STEP + """.
  8. Tower: the CORNICE-T parts round its top band; TOWER-CAP (upside down) onto the tower's
     lip; the ADDIN-Ts into its two street faces; TOWER-CREST on top, keyed into the cap;
     TOWER-deck (its crowned ball finial printed on it); the TOWER-iron strips.
  9. Veranda: """ + top_porch() + """; STOOP-back at the
     back door.
""", addin_note("ADDIN and ADDIN-T", "sandstone",
                "The CHIMNEYs change once to sandstone for their caps, the CRESTs once from green to sandstone.")),
    "belcourt": ("THE BELCOURT - ITALIANATE WITH A BELVEDERE", "  1. FOUNDATION (frost-work rustication).\n" + jointed() + """
  5. The CORNICE-A parts (the attic sill: the fluted band and its crown) round the top of the
     second storey; the attic band's frieze windows push into their openings like the others.
  6. The CORNICE-E parts round the eave: -lower first, then -upper, whose tall paired consoles
     hang down over the attic band between its windows.
  7. ROOF-deck (the tin roof, seams up) onto the walls inside the eave; the BALUSTRADE strips
     into the slots along its edge; the CHIMNEYs in their pockets.
  8. Belvedere: BELVEDERE onto its seat in the middle of the deck; its four windows; the
     CORNICE-BV parts round its top; BELVEDERE-roof (its finial printed on it) on top.
  9. Portico: """ + top_porch() + """; STOOP-back at the
     back door.
""", """Walls, roof, belvedere and chimneys print upright. Windows and doors (the attic band's
frieze windows too) print face up with supports under their frames only.
"""),
    "valcour": ("THE VALCOUR - SECOND EMPIRE WITH A CENTRE PAVILION", "  1. FOUNDATION (brick with sunk panels).\n" + jointed(
        " (the first storey and the pavilion's)", " (the second storey and the pavilion's)") + """
  5. The CORNICE-E parts round the eave band of the house and the pavilion: -lower, then -upper.
  6. MANSARD (upside down) over the house onto the eave's crown, its middle cut away for the
     pavilion; then MANSARD-P (the pavilion's taller swelling roof, also upside down) onto the
     pavilion's eave, its sides meeting the main roof. The ADDINs and ADDIN-Ps push into their
     pockets from outside, plug first.
  7. """ + CREST_STEP + """ (it stops against the pavilion).
  8. Pavilion: PAV-CREST onto its mansard's top, keyed the same way; PAV-deck (its urn-and-spike
     finial printed on it); the PAV-iron strips.
  9. Veranda: """ + top_porch() + """; STOOP-front at the
     pavilion's door, STOOP-back at the back door.
""", addin_note("ADDIN and ADDIN-P", "white", "The CRESTs change once from navy to white.")),
    "chevalier": ("THE CHEVALIER - SECOND EMPIRE WITH CANTED BAYS", "  1. FOUNDATION (herringbone stone).\n" + jointed(
        " (the first storey and both bays')", " (the second storey and both bays')") + """
  5. The CORNICE-E parts round the eave band of the house and the bays: -lower, then -upper.
  6. The bays' roofs: BAYF-roof and BAYW-roof onto the eave's crown over each bay, their backs
     against the house; the BAYF-crest and BAYW-crest strips into the slots along them.
  7. MANSARD (upside down) down over the walls onto the eave's crown. """ + ADDIN_STEP + """.
  8. """ + CREST_STEP + """.
  9. Porch: """ + top_porch() + """; STOOP-back at the
     back door.
""", addin_note("ADDIN", "chocolate", "The CREST changes once from teal to chocolate.")),
    "marchand": ("THE MARCHAND - SECOND EMPIRE WITH A CORNER TURRET", "  1. FOUNDATION (chamfered rustication).\n" + jointed(
        " (the first storey and the turret's)", " (the second storey and the turret's upper storeys)") + """
  5. The CORNICE-E parts round the eave band of the house and the turret (the pieces round the
     turret fit on from the side): -lower, then -upper on top.
  6. MANSARD (upside down) down over the walls onto the eave's crown, its corner notched round
     the turret. """ + ADDIN_STEP + """.
  7. """ + CREST_STEP + """.
  8. Turret: the CORNICE-T parts round its top band; TOWER-CAP (the bell cap, upside down) onto
     the turret's lip; the ADDIN-Ts into its three street faces; TOWER-CREST on top, keyed into
     the cap; TOWER-deck (its artichoke finial printed on it); the TOWER-iron strips.
  9. Veranda (round the turret): """ + top_porch() + """; STOOP-back at the
     back door.
""", addin_note("ADDIN and ADDIN-T", "limestone",
                "The CHIMNEYs change once to limestone for their caps and pots, the CRESTs once from indigo to limestone.")),
    "rochambeau": ("THE ROCHAMBEAU - SECOND EMPIRE VILLA", "  1. FOUNDATION (bluestone with a blind arcade).\n" + jointed(
        " (the first storey and both bays')", " (the second storey and both bays')") + """
  5. The CORNICE-E parts round the eave band of the house and the bays: -lower, then -upper.
  6. MANSARD (upside down) over the house onto the eave's crown, cut back where the bays' hoods
     meet it; then each bay's hood, BAYW-HOOD and BAYE-HOOD (upside down), onto its bay's eave,
     its back running into the main roof. The ADDINs and ADDIN-Bs push into their pockets from
     outside, plug first.
  7. """ + CREST_STEP + """.
  8. Bays: BAYW-CREST and BAYE-CREST onto their hoods, keyed the same way, BAYW-deck and
     BAYE-deck into their seats, the BAYW-iron and BAYE-iron strips.
  9. Portico before the door: """ + top_porch() + """; then the
     PORCH-rail strips (the iron balustrade) into the slots round its roof.
 10. Veranda down the east side: """ + veranda("VERANDA") + """; STOOP-back at the back door.
""", addin_note("ADDIN and ADDIN-B", "ivory", "The CRESTs change once from burgundy to ivory.")),
    "beauvais": ("THE BEAUVAIS - SECOND EMPIRE COTTAGE", """  1. FOUNDATION (pebble-dashed).
  2. WALLS onto the foundation's lip.
  3. Windows and doors: clip off the supports and push each plug into its opening from
     outside; the frame drops into the flat landing cut in the siding.
  4. The CORNICE-E parts round the eave band: -lower, then -upper on top.
  5. MANSARD (the bedroom storey, upside down) down over the walls onto the eave's crown. """ + ADDIN_STEP + """
     (the twin one goes over the front door).
  6. """ + CREST_STEP + """.
  7. Veranda (front and both sides): """ + top_porch() + """; STOOP-back at the
     back door.
""", addin_note("ADDIN", "cream", "The CREST changes once from forest to cream.")),
    "fontaine": ("THE FONTAINE - SECOND EMPIRE MANSION", "  1. FOUNDATION (battered granite).\n" + jointed(
        " (the first storey of the centre, both pavilions and the tower)",
        " (the second storey of all of them and the tower's top storey)") + """
  5. The CORNICE-E parts round the eave band of the whole house (the piece round the front of
     the tower slides on from the front): -lower, then -upper on top.
  6. MANSARD (the centre range's, upside down; three pieces: the back, and one either side of
     the tower) onto its eave's crown;
     then PAVW-MANSARD and PAVE-MANSARD (the pavilions' taller roofs, upside down) onto their
     eaves, their inner faces meeting the centre roof. The ADDINs and ADDIN-Ps push into their
     pockets from outside, plug first (the big ones on the pavilions' ends).
  7. """ + CREST_STEP + """ (three pieces like the mansard's; they stop against the pavilions and the
     tower).
  8. Pavilions: PAVW-CREST and PAVE-CREST onto their mansards, keyed the same way, the decks,
     the PAVW-iron and PAVE-iron strips.
  9. Tower: the CORNICE-T parts round its top band; TOWER-DOME (upside down) onto the tower's
     lip; the ADDIN-Ts (the wreathed oculi) into its three street faces; TOWER-CREST on top,
     keyed in; TOWER-deck (its bannerette vane printed on it); the TOWER-iron strips.
 10. The porch: PORCH-deck (one deck under both verandas and the open terrace in front of them,
     meeting before the tower door) against the base; VERANDA-W-top and VERANDA-E-top (each
     veranda's roof, beams, posts and railings in one piece, so no post is glued on its own)
     lowered onto it: the square peg under each post drops into its socket in the planks (a drop
     of glue in each socket, out of sight) and the back edge meets the wall under the eave; the
     two TERRACE-rail pieces (newels and railings, printed upright) into their sockets round the
     terrace's open edges, a drop of glue in each; TERRACE-steps at the tower door, STOOP-back at
     the back door.
""", addin_note("ADDIN, ADDIN-P and ADDIN-T", "marble", "The CRESTs change once from verdigris to marble.")),
    "wyndham": ("THE WYNDHAM - QUEEN ANNE, SECOND EMPIRE AND COLONIAL REVIVAL", "  1. FOUNDATION (panelled plinth).\n" + jointed(
        " (the first storey of the house, the pavilion, the tower and the bow)",
        " (the second storey of all of them and the tower's top storey)") + """
  5. The CORNICE-E parts round the eave band of the whole house (the pieces round the tower fit on
     from the side): the course first, then -lower, then -upper on top.
  6. Bow: BOW-deck onto the bow's eave, its back against the roof's foot; the BOW-rail strips
     (the balustrade) into the slots round it.
  7. MANSARD (upside down; two pieces, MANSARD and MANSARD-front, either side of the pavilion)
     onto the eave's crown; then MANSARD-P (the pavilion's taller roof, also upside down) onto the
     pavilion's eave, its sides meeting the main roof. """ + ADDIN_STEP + """ (ADDIN-P,
     the Palladian one, on the pavilion's front).
  8. """ + CREST_STEP + """ (two pieces like the mansard's).
  9. Pavilion: PAV-CREST onto its mansard, keyed the same way; PAV-deck; the PAV-iron strips.
 10. Tower: TOWER-pent (the slated skirt) round the tower over the main eave; the CORNICE-T parts
     round its top band; TOWER-CAP (upside down) onto the tower's lip; the ADDIN-Ts into its three
     street faces; TOWER-CREST on top, keyed in; TOWER-deck (its finial printed on it); the
     TOWER-iron strips.
 11. Porch (round the tower): """ + top_porch() + """; PORCH-pediment on the porch roof over the
     steps; the PORCH-rail strips (the balustrade) into the slots round the porch roof; STOOP-back
     at the back door.
""", addin_note("ADDIN, ADDIN-P and ADDIN-T", "cream", "The CRESTs change once from gold to cream.")),
    "evangeline": ("THE EVANGELINE - STEAMBOAT GOTHIC PLANTATION HOUSE", "  1. FOUNDATION (stucco plinth with a torus).\n" + jointed(
        " (the stuccoed ground storey)", " (the main storey)") + """
  5. The CORNICE-E parts round the eave band: -lower, then -upper on top.
  6. ROOF (upside down) down over the walls onto the eave's crown. """ + ADDIN_STEP + """.
  7. """ + CREST_STEP + """.
  8. Belvedere: BELV-walls onto their seat in the middle of the deck; its windows; the CORNICE-B
     parts round its top band; BELV-roof (the concave tent) onto its lip; BELV-CREST on top,
     keyed in; BELV-deck (its star finial printed on it); the BELV-iron strips.
  9. Galleries, front and back halves alike: GALLERY-F-deck and GALLERY-B-deck (the arcade and
     its planked floor) against the ground storey, their ends meeting at the middle of each side;
     GALLERY-F-top and GALLERY-B-top (the roof, colonnettes, lace and railings of each half in one
     piece) lowered onto them, the square peg under each colonnette dropping into its socket in
     the planks, the back edge meeting the wall under the eave; the GALLERY-rail strips (the
     promenade railing) into the slots round the gallery roof.
 10. STAIR (the horseshoe stair, one piece) against the front of the gallery at the door, its two
     flights meeting the gallery floor; STEPS-back at the back gallery.
 11. The two cisterns at the back corners: CISTERN-base on the ground, CISTERN-tank (its dome
     printed on it) on top.
""", addin_note("ADDIN", "ivory", "The CRESTs change once from teal to ivory; the CISTERN-tanks change once, from cypress to teal for the domes.")),
    "bellosguardo": ("THE BELLOSGUARDO - ITALIANATE VILLA WITH A CAMPANILE", "  1. FOUNDATION (battered, with vents).\n" + jointed(
        " (the first storey of the house, the wing and the campanile)",
        " (the second storey of all of them and the whole campanile above the joint)") + """
  5. The CORNICE-E parts round the eave band (the pieces round the campanile fit on from the
     side): -lower, then -upper on top.
  6. ROOF-deck (the flat tin roof, seams up) onto the walls inside the eave; the ROOF-rail strips
     (the balustrade) into the slots along its edge; the CHIMNEYs in their pockets.
  7. Campanile: the CORNICE-TJ parts round the band over the bifora stage; TOWER-floor onto the
     corbelled ledge inside the open loggia stage; the CORNICE-T parts round its top band;
     TOWER-roof (the tile pyramid, its pine cone printed on it) onto the tower's lip.
  8. Loggia (across the front and down the west side): """ + top_porch().replace("PORCH-", "LOGGIA-") + """; the LOGGIA-rail strips (the balustrade on its
     flat roof) into the slots round it; STOOP-back at the back door.
""", """Walls, roof deck, tower and chimneys print upright. Windows and doors print face up with
supports under their frames only.
"""),
    "chantilly": ("THE CHANTILLY - CHATEAUESQUE COUNTRY HOUSE", "  1. FOUNDATION (diamond-point blocks).\n" + jointed(
        " (the first storey and both towers')", " (the second storey and both towers' upper storeys)") + """
  5. The CORNICE-E parts round the eave band of the house and the towers (the pieces round the
     towers fit on from the side): -lower, then -upper on top.
  6. ROOF (upside down; two pieces, ROOF and ROOF-front) down over the walls onto the eave's crown,
     its corners notched round the towers. The ADDINs (the lucarnes) push into their pockets from
     outside, plug first; ADDIN-G, the grand one, over the front door.
  7. """ + CREST_STEP + """.
  8. Towers: the CORNICE-TW and CORNICE-TE parts round each tower's top band; TOWER-W-cone and
     TOWER-E-cone (the candle-snuffers, their épis printed on them) onto the towers' lips.
  9. Terrace: TERRACE (the paving) against the front of the house between the towers; the
     TERRACE-rail strips (the pierced parapet) into their slots; TERRACE-steps at the door;
     STOOP-back at the back door.
""", addin_note("ADDIN and ADDIN-G", "stone", "The CRESTs change once from lead to stone.")),
    "vanderlyn": ("THE VANDERLYN - BEAUX-ARTS PALACE", "  1. FOUNDATION (panelled podium).\n" + jointed() + """
  5. The CORNICE-E parts round the eave band: -lower, then -upper on top; the ROOF-balustrade
     strips onto the eave's crown, keyed into its slots.
  6. MANSARD (upside down) down over the walls onto the eave's crown inside the balustrade.
     """ + ADDIN_STEP + """.
  7. """ + CREST_STEP + """.
  8. DOME (its drum and ribbed dome in one) onto its seat in the middle of the deck; DOME-finial
     (the lantern and gilt ball) is printed on it.
  9. Portico: """ + top_porch().replace("PORCH-", "PORTICO-") + """; PORTICO-pediment on the portico's roof, its back against the wall; STOOP-back at
     the back door.
""", addin_note("ADDIN", "marble", "The CREST changes once from copper to marble.")),
    "zenobia": ("THE ZENOBIA - ORIENTAL REVIVAL OCTAGON VILLA", "  1. FOUNDATION (star-panelled plinth).\n" + jointed() + """
  5. The CORNICE-E parts round the eave band: -lower, then -upper on top.
  6. ROOF (upside down) down over the walls onto the eave's crown.
  7. """ + CREST_STEP + """.
  8. Drum: DRUM-walls onto their seat in the middle of the deck; its four horseshoe windows; the
     CORNICE-D parts round its top band; ONION (the gilt dome, its tulip finial printed on it)
     onto the drum's lip.
  9. Galleries, front and back halves alike (the halves meet at the middle of the east and west
     sides): GALLERY-F-deck and GALLERY-B-deck against the base; GALLERY-F-1-top and
     GALLERY-B-1-top (the lower tier's roof, colonnettes, arches and railings in one piece)
     lowered onto them, the square peg under each colonnette dropping into its socket in the
     planks; then GALLERY-F-2-top and GALLERY-B-2-top (the upper tier) onto the lower tops, their
     pegs into the sockets in the lower roofs, their back edges meeting the wall under the eave;
     the GALLERY-steps at the doors.
""", """Walls, roof, drum and chimneys print upright; the CREST changes once from turquoise to ivory.
Windows and doors print face up with supports under their frames only.
"""),
    "foscari": ("THE FOSCARI - VENETIAN GOTHIC PALAZZO", "  1. FOUNDATION (Istrian plinth with a saw-tooth water table).\n" + jointed(
        " (the first storey of the house and both towers)", " (the piano nobile and both towers above the joint)") + """
  5. The CORNICE-E parts round the eave band of the house and the towers (the pieces round the
     towers fit on from the side): the course first, then -lower, then -upper on top.
  6. ROOF-deck (the flat lead roof, seams up) onto the walls inside the eave, round the towers;
     the ROOF-merli strips (the merlons) into the slots along its edge; the CHIMNEYs (the funnel
     stacks) in their pockets.
  7. ALTANA (the roof terrace) onto the deck behind the towers: the peg under each post drops
     into its socket; the ALTANA-rail strips into the slots round its platform.
  8. Towers: the CORNICE-TW and CORNICE-TE parts round each tower's top band; TOWER-W-deck and
     TOWER-E-deck (lead, the corner pinnacles printed on them) onto the towers' tops; the
     TOWER-merli strips into the slots between the pinnacles.
  9. Loggia (between the towers): """ + top_porch().replace("PORCH-", "LOGGIA-") + """; the LOGGIA-balcony strip (the balcony front) into the slot along the
     loggia's flat roof; STOOP-back at the back door.
""", """Walls, roof deck, tower decks, chimneys and the altana print upright (the altana upside down,
on its planks). Windows and doors print face up with supports under their frames only. The
tower decks change once, from lead to Istrian white, just above the seams, for the pinnacles.
"""),
    "carrington": ("THE CARRINGTON - SOUTHERN COLONIAL REVIVAL MANSION", "  1. FOUNDATION (red brick with grilled vents).\n" + jointed(
        " (the first storey and the bow)", " (the second storey and the bow)") + """
  5. The CORNICE-E parts round the eave band of the house and the bow: the course first, then
     -lower, then -upper on top.
  6. Bow: BOW-deck onto the bow's eave, its back against the roof's foot; the BOW-rail strips
     (the balustrade) into the slots round it.
  7. ROOF (upside down) down over the walls onto the eave's crown. """ + ADDIN_STEP + """ (the
     pedimented dormers).
  8. """ + CREST_STEP.replace("the CREST-iron strips into the slots along\n     the crest", "the CREST-walk strips (the widow's walk balustrade) into the slots\n     along the crest") + """.
  9. Balcony: BALCONY (the curved iron balcony floor) onto the storey cornice's crown round the
     bow, its consoles under the free edge; the BALCONY-rail strips into the slots along its edge.
 10. Portico (round the bow): """ + top_porch() + """; the PORCH-rail strips (the balustrade) into the slots round the portico's roof;
     STOOP-back at the back door.
""", addin_note("ADDIN", "white", "The CREST changes once from white to yellow.")),
    "ravenhurst": ("THE RAVENHURST - CASTELLATED GOTHIC REVIVAL VILLA", "  1. FOUNDATION (plinth with blind quatrefoils).\n" + jointed(
        " (the first storey of the house, the tower and the bay)", " (the second storey of all of them and the tower's two stages over the roof)") + """
  5. The CORNICE-E parts round the eave band of the house, the tower and the bay (the pieces round
     the tower fit on from the side): the course first, then -lower, then -upper on top.
  6. ROOF-deck (the flat lead roof, seams up) onto the walls inside the eave, round the tower; the
     ROOF-batt strips (the battlements) into the slots along its edge; the CHIMNEYs (the twisted
     stacks) in their pockets.
  7. Tower: the CORNICE-T parts round its top band; TOWER-deck onto the tower's top; a BARTIZAN
     (the pepperpot turrets) on each corner of the deck, glued by its flat base; the TOWER-batt
     strips into the slots between them.
  8. Porch: """ + top_porch() + """; the PORCH-batt strips (its battlements) into the slots round its roof; STOOP-back at the back
     door.
""", """Walls, decks, turrets and chimneys print upright. Windows and doors print face up with supports
under their frames only. The BARTIZANs change once, from limestone to slate, at the spire's foot.
"""),
    "thornbury": ("THE THORNBURY - RICHARDSONIAN ROMANESQUE", "  1. FOUNDATION (two chamfered courses).\n" + jointed(
        " (the first storey of the house, the tower and the apse)",
        " (the second storey of all of them and the tower's top stage)") + """
  5. The CORNICE-E parts round the eave band of the house, the tower and the apse (the pieces round
     the tower fit on from the side): the course first, then -lower, then -upper on top.
  6. Apse: APSE-deck onto the apse's eave, its back against the roof's foot; the APSE-rail strips
     (the little arcaded parapet) into the slots round it.
  7. ROOF (upside down) down over the walls onto the eave's crown, its corner notched round the
     tower. """ + ADDIN_STEP + """ (the eyebrows).
  8. """ + CREST_STEP + """.
  9. Tower: the CORNICE-T parts round its top band; TOWER-cone (its finial printed on it) onto
     the tower's lip.
 10. Porch (round the tower's foot and along the front): """ + top_porch() + """; PORCH-gable (the rock-faced gable) on the porch roof over the steps,
     its back toward the house; STOOP-back at the back door.
""", addin_note("ADDIN", "copper", "The CREST changes once from copper to brownstone.")),
    "kenmore": ("THE KENMORE - FEDERAL HOUSE IN A GOTHIC SKELETON, WITH LINK AND BARN", "  1. FOUNDATION (quarry-faced granite, under the house and the link, open under the carriage arch).\n" + jointed(
        " (the brick ground storey)", " (the upper storey, with the ledge for the eave)") + """
  5. The CORNICE-J parts are short runs between the buttresses (-lower-0 to -7, then the
     -crown pieces on them); each fits on from the front, so they can go on after WALLS-2.
  6. The CORNICE-E parts round the eave band: -lower, then -upper on top.
  7. Skeleton: a BUTTRESS at each notch in the base and the cornices (six across the front,
     four down the west side, one at each east corner), its foot on the ground, its back
     flat against the brick; a drop of glue up its back. SCREEN-S (the front) and SCREEN-W
     (the west side) hang under the eave in front of the buttresses, the key along each top
     edge up into the slot under CORNICE-E-upper.
  8. ROOF onto the lip at the wall tops; the four CHIMNEYs in their pockets; a PINNACLE in each
     of the twelve pockets along the roof's edge, over the buttresses: the socket in its foot
     drops over the boss in the pocket.
  9. Porch: PORCH-deck (the planked landing) in front of the door; PORCH-top (the clustered
     shafts, pointed arches, crocketed gable and roof in one piece, so no shaft is glued on its
     own) lowered onto it: the socket under each shaft's plinth drops over its boss on the deck
     and the back edge meets the wall; PORCH-steps at the front; STOOP-back at the back door.
 10. Barn: BARN-FOUNDATION east of the house (the gap between them is for the link);
     BARN-WALLS (both gables in one) onto its lip; its doors and lancets; CORNICE-B-lower, then
     CORNICE-B-crown, along both eaves; a BUTTRESS-barn at each corner of the two gable fronts;
     BARN-ROOF onto the lip; a BARGE on each gable's rake ends; CUPOLA into its pocket on the
     ridge, CUPOLA-roof on it, PINNACLE-cupola on its tip; BARN-ramp up to the hay door.
 11. Link: LINK-WALLS on the foundation between the house and the barn, its ends against both;
     DOOR-arch-S and DOOR-arch-N (the carriage arch's surrounds) into the passage's front and
     back; the CORNICE-L parts along its front and back eave bands (-lower, then -crown);
     LINK-ROOF on top, its ends against the house and the barn walls.
""", """Walls, roofs, chimneys, pinnacles, the cupola and the porch top print upright. The BUTTRESSes,
the SCREENs and the BARGEs print on their backs. Windows and doors print face up with supports
under their frames only. The CORNICE-J-lower runs change once from white to green (the ball
flowers); CORNICE-E-lower, CORNICE-B-lower and CORNICE-L-lower once from white to yellow.
"""),
    "sakonnet": ("THE SAKONNET - SHINGLE STYLE HOUSE UNDER ONE GREAT GABLE", "  1. FOUNDATION (the boulder plinth, with the curbs along the carriage passage).\n" + jointed(
        " (the rubble ground storey, the loggia's arcade, the passage walls and the bay's lower\n     storey)",
        " (the shingled upper storey: the knee walls, both gables and the bay's upper storey).\n     Here the JOINT is the girt: it jetties out over the loggia, its soffit under the overhang") + """
     ARCH-loggia (three) into the loggia's arches from the front; DOOR-carriage-S and
     DOOR-carriage-N (the rock-faced arches) into the carriage passage's ends.
  5. The CORNICE-E parts round the foot of WALLS-2, on the girt (under both eaves and across
     the gable feet): -course, then -crown on top.
  6. ROOF (the great gable, hollow, printed upright) onto the lip at the top of the knee walls,
     round the bay; the two CHIMNEYs down into their pockets; the WIN-eyebrows into the
     eyebrows on both slopes.
  7. Bay: CORNICE-BAY-lower, then -crown, round its top band; BAY-cap (the bell cap) on top.
  8. LOGGIA-deck (the planked floor) between the arcade and the loggia's back wall; TERRACE
     against the base in front of the loggia; TERRACE-steps at its front.
  9. Kitchen lean-to: LEAN-FOUNDATION against the back of the base; LEAN-WALLS onto its lip;
     its door and windows; CORNICE-LEAN-lower, then -crown; LEAN-ROOF from the cornice up
     against the back wall; STOOP-back at the kitchen door.
""", """Walls, roofs, chimneys and the bay cap print upright. The loggia arches and the windows and
doors print face up with supports under their frames only. CORNICE-J-lower changes once from
oxblood to cream (the chevron course); CORNICE-BAY-lower and CORNICE-LEAN-lower the same way.
"""),
    "marisol": ("THE MARISOL - LIGHTHOUSE KEEPER'S HOUSE WITH ITS LIGHT TOWER", "  1. FOUNDATION (the basalt base, the rocks of the point heaped at its seaward back corner).\n" + jointed(
        " (the drop-sided ground storey)", " (the upper storey with the four gable walls, and the ledge for the eave)") + """
  5. The CORNICE-E parts round the eave band: -frieze, then -upper on top.
  6. ROOF (hipped, crossed by four steep gables; hollow, printed upright) onto the lip at the
     wall tops; the two CHIMNEYs down into their pockets; a TRUSS (the open stick truss)
     against the end of each gable's rakes, glued by its whole back.
  7. Light tower: TOWER (both stages in one shell) down into the square pocket at the crossing
     of the roofs; its eight tall windows; CORNICE-T-frieze, then -upper, round its top;
     GALLERY (the iron deck, printed upside down) on the tower top, its lip inside the walls;
     the four RAIL strips, their tabs down into the slots round the deck's edge (the two long
     ones front and back); LANTERN-glass into the socket in the middle of the deck and the
     LANTERN cage dropped over it.
  8. Veranda: PORCH-deck (the planks) along the front and the sea side; PORCH-top (tin roof,
     turned posts, stick braces and crossed railings in one piece, so no post is glued on its
     own) lowered onto it, the peg under each post into its socket; PORCH-steps-0 at the front
     door.
  9. Kitchen wing: WING-WALLS on the base against the back wall; its two windows;
     CORNICE-W-course, then -crown; WING-ROOF up against the back wall; CHIMNEY-wing into its
     pocket; STOOP-back at the kitchen door.
""", """Walls, the tower, roofs, chimneys and the lantern print upright; the GALLERY and the PORCH-deck
upside down; the TRUSSes and RAIL strips on their backs. Windows and doors print face up with
supports under their frames only. CORNICE-J-lower changes once from redwood to ivory, the
PORCH-top once from pewter (its tin roof, on the plate) to ivory.
"""),
    "fevre": ("THE FEVRE - HILLSIDE HOUSE OF A RIVER TOWN", """  1. GROUND (the lot: the front terrace, the bank down the west side, the garden behind, the
     fill behind the east terraces) on the layout. The limestone walls stand in their places
     along it: LOT-wall-W, -E and -N round the lot, the STREET-WALL with its gate piers along the
     front, the three TERRACE-walls stepping down the east side; the PATH from the gate.
  2. WALLS-0 (the tooled limestone walk-out storey) into its place cut in the slope; JOINT-0
     onto its lip, the CORNICE-J0 runs round it (-lower-0 and -1, then the -crown pieces);
     WALLS-1 (the brick main floor, level with the garden behind) onto the joint's lip.
  3. JOINT onto WALLS-1's lip, the CORNICE-J parts round it (-lower, then -crown); WALLS-2 (the
     upper storey with both parapeted gable ends and their paired chimneys) onto its lip.
  4. Windows and doors: clip off the supports and push each plug into its opening from
     outside; the frame drops into the flat landing cut in the stone or brick. A pair of
     SHUTTERs beside each shuttered window, glued by their whole backs.
  5. The CORNICE-E parts round the eave band: -lower, then -upper on top.
  6. ROOF down between the parapets onto the lip at the wall tops; the COPING pieces along the
     parapets' tops (three each end).
  7. STAIR (stone, up along the front wall to the landing on its arch over the walk-out door)
     against WALLS-0; STAIR-rail along its open side, LANDING-rail round the landing.
  8. Back porch onto the garden: PORCH-deck in front of the garden door; PORCH-top (roof,
     Doric posts and railing in one piece) lowered onto it, the peg under each post into its
     socket; PORCH-steps-0 down to the garden.
""", """Walls, roof, ground and stair print upright; the COPINGs, the lot and terrace walls and the
railings on their backs; the PORCH-deck upside down. Windows and doors print face up with
supports under their frames only. The -lower cornice runs change once (brick to limestone,
sage to cream); the PORCH-top once from slate (its roof, on the plate) to cream.
"""),
    "bethel": ("THE BETHEL GROVE COTTAGES - THREE CAMP-MEETING COTTAGES ROUND A GREEN", """  Three cottages, A (lavender), B (teal) and C (coral), each built the same way, its parts
  named with its letter. They stand on an arc, A on the left, their porches to the green.
  1. A-FOUNDATION (brick); A-WALLS-1 onto its lip; A-JOINT onto WALLS-1's lip, the
     A-CORNICE-J parts round it (-lower, then -crown); A-WALLS-2 (the half storey with the
     great front gable) onto the joint's lip; the A-CORNICE-E parts along the eaves (-course,
     then -crown).
  2. Windows and doors: push each plug into its opening from outside (the Gothic double doors
     below, the pointed balcony door above, the trefoil in the peak).
  3. A-ROOF onto the lip at the wall tops; A-CHIMNEY into its pocket; an A-BARGE (the jigsaw
     lace) against the ends of the front gable's rakes, glued by its whole back.
  4. Porch: A-PORCH-deck in front; A-PORCH-top (roof, posts and brackets in one piece, so no
     post is glued on its own) lowered onto it, the peg under each post into its socket; the
     balcony railings into the slots in the porch roof (A-RAIL-front along the front, A-RAIL-W
     and A-RAIL-E down the sides); A-PORCH-steps at the front.
  5. A's ell: A-ELL-WALLS against its outer side; A-ELL-ROOF; A-ELL-BARGE on its gable.
  6. B the same way. Its porch has a second tier: B-TIER-top (posts, beams and the little roof)
     onto the porch roof round the balcony, B-GABLE (the projecting gable's face) on its front.
  7. C the same way, with its canted bay: C-BAY-WALLS against its outer side, the bay window,
     C-BAY-ROOF on top.
  8. BOARDWALK-0, -1 and -2 end to end along the arc in front of the steps.
""", """Walls, roofs and chimneys print upright; the porch decks and B-TIER-top upside down; the
BARGEs, the RAILs and B-GABLE on their backs. Windows and doors print face up with supports
under their frames only. Each -CORNICE-J-lower changes once to its cottage's light trim colour;
each PORCH-top once from shingle (its roof, on the plate) to trim.
"""),
    "piney": ("THE PINEY - DOGTROT LOG HOUSE", """  1. YARD (the swept clay, with the fieldstone piers and the stone steps on it) on the layout.
  2. WALLS (both log pens and the breezeway's plank floor in one piece) onto the piers; LOFT
     (the loft floor over the breezeway, which is the trot's ceiling, with its plates front and
     back) into the notches in the pens' inner walls.
  3. Windows and doors: push each plug into its opening from outside; a pair of SHUTTERs
     beside each front window, glued by their whole backs.
  4. The CORNICE-E parts along both eaves (-lower-0 and -1, then the -crown pieces).
  5. ROOF (riven shakes over both pens and the breezeway, hollow) onto the lip at the wall
     tops; CHIMNEY-W and CHIMNEY-E (fieldstone) against the pens' end walls, in the notches
     left for them in the cornices and the roof.
  6. Front porch: PORCH-deck along the front; PORCH-top (tin roof, rafters, beam, knee braces,
     cedar posts and pole railing in one piece) lowered onto it, the peg under each post into
     its socket. The back porch the same: BACK-PORCH-deck, then BACK-PORCH-top.
  7. Kitchen: KITCHEN-WALLS on its piers behind the east pen; its door and windows;
     CORNICE-K-course, then -crown; KITCHEN-ROOF; KITCHEN-CHIMNEY (the stick-and-clay chimney
     on its stone base) against its back wall.
  8. Covered walk: WALK-deck from the breezeway to the kitchen door; WALK-frame (round posts,
     plates, ties and braces) onto it, its pegs into the deck; WALK-ROOF on the frame.
  9. WOODPILE by the kitchen.
""", """Walls, roofs, chimneys and the yard print upright; the LOFT and the porch decks upside down;
the porch tops upside down, tilted onto their tin roofs. Windows and doors print face up with
supports under their frames only. One change each: WALLS and KITCHEN-WALLS planks to logs
(above the floor), the porch tops tin to cedar, CORNICE-E-lower whitewash to cedar, the
kitchen chimney stone to clay, the YARD clay to stone (the piers and steps).
"""),
    "marigny": ("THE MARIGNY - CAMELBACK SHOTGUN DOUBLE", """  1. FOUNDATION (the brick piers with the slatted skirts between them).
  2. WALLS-1 (the whole ground storey of both dwellings, with the cross wall under the camel's
     front) onto the foundation's lip; the CORNICE-J parts round its top (-lower, then -upper):
     the front house's eave, and the camel's belt behind.
  3. WALLS-2 (the camelback: the second storey at the back) onto the lip at the back of the
     ground storey's top; the CORNICE-E parts round its eave (-frieze, then -upper).
  4. Windows and doors: push each plug into its opening from outside; the louvred SHUTTERs
     beside the floor-length front windows, under the hoods' consoles, glued by their whole
     backs.
  5. ROOF-1 (the front house's hip, banded slate) onto the ground storey in front of the camel;
     ROOF-2 on the camel; the CHIMNEYs into their pockets (two on the front roof, one on the
     camel's).
  6. Front gallery: GALLERY-deck along the front; GALLERY-top (roof, the four Eastlake columns,
     spindle frieze, fan brackets and balusters in one piece) lowered onto it, the peg under
     each column into its socket; the two GALLERY-steps flights to the doors.
  7. Back gallery under the camel: BACK-GALLERY-deck, BACK-GALLERY-top, BACK-GALLERY-steps-0.
""", """Walls, roofs and chimneys print upright; the gallery decks upside down; the gallery tops upside
down on their tin roofs (one change, tin to cream). Windows and doors print face up with
supports under their frames only. CORNICE-J-lower changes once from oxblood to cream.
"""),
    "paloma": ("THE PALOMA - MONTEREY COLONIAL ADOBE ROUND A COURT", """  1. FOUNDATION (the sandstone footing under the house and both wings); COURT (the paving)
     between the wings.
  2. WALLS-1 onto the footing's lip; JOINT (at the balcony's floor) onto its lip, the
     CORNICE-J runs round it (-lower-0 and -1, then the -crown pieces); WALLS-2 onto the
     joint's lip.
  3. Windows and doors: push each plug into its opening from outside (the court door, the
     glazed pairs onto the balcony, the rejas in the wings); a pair of SHUTTERs beside each
     lower window, glued by their whole backs.
  4. The CORNICE-E parts round the eave band under the gallery roof: -frieze, then -crown.
  5. The galleries, front, west and east, each stacked from four pieces: CORREDOR-<side> (the
     terracotta floor on its plinth) against the footing; GALLERY-<side>-lower (posts and
     beams), the peg under each post into its socket in the floor; BALCONY-<side> (the planked
     deck) on the lower tier's beams; GALLERY-<side>-upper (posts, railing and plate) on the
     deck.
  6. ROOF (redwood shingles, out over the galleries) onto the lip at the wall tops, resting on
     the upper galleries' plates.
  7. Wings: WALLS-wing-W and WALLS-wing-E on the footing against the house's sides; their
     windows and doors; the CORNICE-wing runs (-course pieces, then -crown); ROOF-wing-W and
     -E up against the house's wall; the CHIMNEYs into their pockets; on the court side
     CORREDOR-wing-W-floor and -E-floor, with CORREDOR-wing-W-top and -E-top (posts and roof
     in one piece) on them.
  8. GARDEN-WALL with its gate across the court's open side; the WELL on the paving.
""", """Walls, roofs, chimneys, the gallery tiers and the garden wall print upright; the balcony decks
upside down; the corredor tops upside down on their shingle roofs. Windows and doors print face
up with supports under their frames only. One change each: the CORNICE-J-lower runs redwood to
limewash, the GARDEN-WALL limewash to terracotta (its tiled cap), the corredor tops shingle to
redwood.
"""),
    "severn": ("THE SEVERN - FIVE-PART PALLADIAN HOUSE", """  1. BASE (English-bond brick with its stone water table) under the centre block.
  2. WALLS-1 onto the base's lip; BELT onto WALLS-1's lip, the CORNICE-J parts round it
     (-course-0 and -1, then -crown: the stone belt with its fret); WALLS-2 (with the
     pavilion's pediment and both end gables) onto the belt's lip.
  3. Windows and doors: push each plug into its opening from outside (the doorway with its
     fanlight and Ionic columns, the round-headed window over it, the oculus).
  4. The CORNICE-E parts round the eave band: -lower, then -upper; it runs across the pavilion
     as the pediment's floor.
  5. ROOF onto the lip at the wall tops; a RAKING cornice up the rakes of the pediment and of
     each end gable, glued by its whole back; the CHIMNEYs into their pockets.
  6. Hyphens and wings, either side: BASE-hyphen-W and -E, BASE-wing-W and -E against the
     centre block's base; WALLS-hyphen-W and -E and WALLS-wing-W and -E on them; their windows
     (round-headed in the hyphens, twelve-over-twelve under lunettes in the wings' bays); the
     CORNICE-hyphen and CORNICE-wing runs (-course pieces, then -crown or -upper);
     ROOF-hyphen-W and -E between the centre block and the wings; ROOF-wing-W and -E; the
     wings' CHIMNEYs into their pockets.
  7. STEPS (stone) to the doorway and the garden door.
""", """Walls, roofs and chimneys print upright; the RAKING cornices on their backs. Windows and doors
print face up with supports under their frames only. Each BASE changes once from brick to
stone (the water table); CORNICE-E-lower once from white to stone.
"""),
    "raquette": ("THE RAQUETTE - ADIRONDACK GREAT CAMP LODGE", """  1. BASE (the boulder footing) under the lodge; CABIN-BASE under the dining cabin beside it.
  2. WALLS-1 (the log ground storey) onto the footing's lip; BELT onto its lip, the CORNICE-J
     parts round it (-lower, then -crown); WALLS-2 (the upper storeys and the great front
     gable, its bark-clad peak above the one colour change) onto the belt's lip.
  3. Windows and doors: push each plug into its opening from outside.
  4. The CORNICE-E parts along the eaves: -frieze, then -upper.
  5. ROOF (slab shakes, with the purlins and eave plates under the overhang) onto the lip at
     the wall tops; BARGE on the front gable's rakes; BRACKET-0 and -1 (the great log
     brackets) under the front overhang.
  6. CHIMNEY (fieldstone) against the lodge's end wall; CABIN-CHIMNEY against the cabin's.
  7. The stacked balconies, from the bottom: PORCH-deck on its boulder piers along the front;
     PORCH-top (the porch frame with the balcony deck on it, in one piece) onto the deck, the
     peg under each post into its socket; BALCONY-top (the posts from the balcony floor up to
     the plates) onto that; TOP-BALCONY (under the peak, its deck on the eave cornice) on top.
     STEPS up to the porch.
  8. Covered walk to the cabin: WALK-deck on its piers between the two footings; WALK-frame
     onto it; WALK-ROOF between the walls.
  9. Cabin: CABIN-WALLS on its footing; its door and windows; CORNICE-C-course, then -crown;
     CABIN-ROOF; CABIN-PORCH-deck and CABIN-PORCH-top; CABIN-STEPS.
""", """Walls, roofs and chimneys print upright, and so does TOP-BALCONY, standing on its deck; the
other porch and balcony frames and decks print upside down; the BARGE and the BRACKETs as laid
on their plates. Windows and doors print face up with
supports under their frames only. One change each: WALLS-2 and CABIN-WALLS logs to bark (the
peaks), PORCH-top and TOP-BALCONY planks to bark, the decks planks to stone (their piers),
CORNICE-J-lower planks to bark, CORNICE-E-upper green to bark, CABIN-PORCH-top shakes to bark.
"""),
    "sebago": ("THE SEBAGO - NEW ENGLAND CONNECTED FARM", """  Four buildings joined end to end, each lower and further back: the big house, the kitchen
  ell, the woodshed (the back house) and the barn.
  1. The footings in a row, each against the last: BASE (the big house), ELL-BASE, SHED-BASE,
     BARN-BASE.
  2. Big house: WALLS-1 onto the base's lip; BELT onto its lip, the CORNICE-J parts round it
     (-course, then -crown); WALLS-2 (with the pedimented front gable and the back gable) onto
     the belt's lip. Windows and doors (the side-hall entrance with its sidelights); a pair of
     SHUTTERs beside each window, glued by their whole backs. The CORNICE-E parts round the
     eave (-lower, then -upper), carried across as the pediment's floor. ROOF; CHIMNEY into
     its pocket; a RAKING cornice up the rakes of each gable.
  3. Kitchen ell: ELL-WALLS on its footing against the big house; its door and windows; the
     CORNICE-L runs (-course-0 and -1, then the -crown pieces); ELL-ROOF up against the big
     house's wall; ELL-CHIMNEY; ELL-RAKING-0 on its east gable. Its porch: PORCH-deck along the
     front; PORCH-top (roof with its beaded ceiling, entablature and Doric columns in one
     piece) lowered onto it, the peg under each column into its socket; PORCH-STEPS.
  4. Woodshed: SHED-WALLS on its footing; the two ARCH casings into its open bays; a WOODPILE
     in each bay against the back wall; its doors and window; the CORNICE-K runs; SHED-ROOF.
  5. Barn: BARN-WALLS on its footing; its windows and door; BARN-DOORS (the sliding doors on
     their track) and the HAY-DOOR over them, glued flat to the gabled bay's face;
     CORNICE-R-course, then -crown; BARN-ROOF; the BARN-RAKINGs; CUPOLA into its pocket on the
     ridge; RAMP up to the great doors.
  6. STEPS (granite) at the front door.
""", """Walls, roofs, chimneys and the cupola print upright; the RAKINGs, the ARCH casings and the
barn's doors on their backs; the PORCH-deck upside down; the PORCH-top upside down, tilted onto
its roof. Windows and doors print face up with supports under their frames only. One change
each: CORNICE-E-lower white to clapboard, the CUPOLA white to shingles (its roof), BARN-DOORS
and HAY-DOOR red to white (the braces), PORCH-top shingles to white, PORCH-deck planks to
granite (its piers).
"""),
    "prow": ("THE PROW - FLATIRON BLOCK", """  1. SIDEWALK round both fronts and the point; BASE (the granite plinth) on it.
  2. WALLS-1 (the ground storey with its shopfronts, the turret's base at the point) onto the
     plinth's lip. Then storey by storey: BELT-1 onto the walls' lip, the CORNICE-J1 parts
     round it (-course, then -crown), WALLS-2 onto the belt's lip; BELT-2, CORNICE-J2, WALLS-3;
     BELT-3, CORNICE-J3, WALLS-4 (the top storey and the turret's top stage).
  3. Windows and doors: push each plug into its opening from outside: the cast-iron
     shopfronts (DOOR-shop, on their own iron plate) into the ground storey, the stair doors
     and the corner entrance under the turret, the windows above.
  4. The CORNICE-E parts round the eave (-frieze, then -upper); CORNICE-T-course, then -crown,
     round the turret's top.
  5. ROOF (banded slate, steep to a flat top) onto the lip at the wall tops, round the turret;
     each stone DORMER into its pocket in the slope, its DORMER-core (the window) inside it
     and a DORMER-roof over its gable; the CRESTING strips along the flat top's edges, glued
     by their whole feet; the two CHIMNEYs on the top; SPIRE (the copper cone) on the turret.
""", """Walls, roofs, the dormers, chimneys and the spire print upright; the CRESTING on its back.
Windows and doors print face up with supports under their frames only: the stone-coloured
ones on the Windows_Doors plate, the cast-iron shopfronts on the Windows_Iron plate (supports
ON for that plate too). CORNICE-E-upper changes once from iron to stone.
"""),
    "laurel": ("THE LAUREL - GRISTMILL AND MILLER'S CABIN ON A CREEK", """  1. GROUND (the site: the bank, the creek bed strewn with stones, the far bank, the paths) on
     the layout; WATER (printed upside down, in clear or blue) into the creek. Everything else
     stands in its seat cut in the ground.
  2. Mill: BASE (the stone footing) at the creek's edge; STONEWALL (the dry-laid wall at the
     water) under the mill's front; WALLS-1 onto the footing's lip; BELT onto its lip, the
     CORNICE-J parts round it (-course, then -crown: the pegged girt); WALLS-2 with both
     gables onto the belt's lip; the windows and doors; the CORNICE-E parts along the eaves
     (-course, then -upper: the frieze board over the rafter tails); ROOF (tin).
  3. The wheel: PIER (stone) in its seat in the creek; AXLE through the hole in the mill's
     wall, its outer end on the pier; BEARING over its inner end against the wall; WHEEL-a and
     WHEEL-b (the two halves, each printed flat) onto the axle from either side, glued face to
     face.
  4. FLUME on its six TRESTLE bents (each in its seat), its spout over the wheel's top.
  5. Loading shed on the mill's west end: LOADING-deck on its stone piers; LOADING-top (the
     shed roof on its posts, in one piece) onto it, the peg under each post into its socket;
     the MILLSTONE by it.
  6. BRIDGE (the sloping plank footbridge with its rails and mid-creek bent, in one piece)
     from bank to bank.
  7. Cabin: CABIN-BASE in its seat on the bank; CABIN-WALLS; the door and windows;
     CORNICE-H-course, then -crown; CABIN-ROOF; CHIMNEY (fieldstone with its brick stack)
     against the end wall; PORCH-deck and PORCH-top (turned posts and railings in one piece);
     STEPS.
""", """Walls, roofs, the ground and the flume print upright; the WATER, the BRIDGE and the porch
decks upside down; the wheel halves, the TRESTLEs and the STONEWALL flat. Windows and doors print
face up with supports under their frames only. One change each: the CHIMNEY stone to brick
(its stack), CORNICE-E-upper trim to boards, the PORCH-top and LOADING-top shakes to timber,
their decks timber to stone (the piers).
"""),
    "ashgrove": ("THE ASHGROVE - ESTATE GATE LODGE", """  1. BASE-W and BASE-E (the rock-faced plinth either side of the drive); DRIVE (the gravel
     strip with its wheel ruts) between them and on through the arch.
  2. PASSAGE (the ribbed barrel vault and its side walls, printed upside down) on the drive
     between the plinths; WALLS-1 (the brick ground storey, its two halves joined by the walls
     over the passage) lowered over it onto the plinths' lips; ARCH-S and ARCH-N (the stone
     arch faces) on the passage's two ends, flush with the brick; the four GATEs folded back
     against the passage's walls inside the arches.
  3. Windows and doors: push each plug into its opening from outside.
  4. The CORNICE-J parts round the top of WALLS-1 (the jetty: -lower, the carved joist ends and
     the vine, then -crown, the bressumer).
  5. WALLS-2 (the jettied, half-timbered upper storey with both cross gables) onto WALLS-1's
     ledge; its windows; the CORNICE-E parts round the eave (-course, then -upper).
  6. ROOF (plain tiles with ridge and hip rolls) onto the lip at the wall tops; the two
     CHIMNEYs (twin octagonal shafts) into their pockets; a BARGE (carved bargeboard) on each
     cross gable's rakes, glued by its whole back.
  7. In front: PIER-0 and PIER-1 either side of the drive; the brick WALL-0 and WALL-1 out from
     them.
""", """Walls, roofs, chimneys and the piers print upright; the PASSAGE upside down; the arch faces,
gates and BARGEs on their backs. Windows and doors print face up with supports under their
frames only: the stone-coloured ones on the Windows_Doors plate, the timber-framed upper ones
on the Windows_Timber plate (supports ON for that plate too). CORNICE-J-lower changes once
from timber to stone (the vine).
"""),
    "tannenbrook": ("THE TANNENBROOK BREWERY - TOWER BREWERY AND STOCK HOUSE", """  1. Build it as two modules that glue together on a flat face: the brewhouse (with the boiler house and yard) and the stock house (STOCK- parts). BASE-brewhouse and BASE-stockhouse (the granite footings, the paved yard and the ramps one with them).
  2. Brewhouse: WALLS-1 (the ground storey and the boiler house, one part) onto the footing's lip. Then storey by storey: BELT-1 onto the walls' lip, the CORNICE-J1 parts round it (-frieze, then -crown; the short pieces go on the back wall over the yard), WALLS-2; BELT-2, CORNICE-J2 (its two halves stop at the great window), WALLS-3; BELT-3, CORNICE-J3 (-lower, then -crown), WALLS-4.
  3. Windows and doors: push each plug into its opening from outside. GREAT, the arched window two storeys tall, goes in after WALLS-3 is on: it ties the second and third storeys. MASH is the ground storey, KETTLE the second, MALT the third, HOP the top storey: the pairs go on the front, the single lights (MASH1, KETTLE1, MALT1, HOP1) on the sides and back, HOP3 over the great window, MASHB in the boiler house.
  4. CORNICE-E-lower, then CORNICE-E-upper round the eave; ROOF-deck onto the lip at the wall tops, its parapet to the back; COPING-brewhouse along the parapet.
  5. Side towers, L and R: WALLS-tower onto the curb on the deck, CORNICE-tower-course, then -upper, round its top; its windows; ROOF-L or ROOF-R (the slated mansard) onto the walls' lip; two LUCARNE-S dormers in their flat seats, front and outer side; TOP-L or TOP-R (the stone curb and iron cresting) on the roof's rim; VANE-fir 5 mm down into its slot.
  6. Malt tower: WALLS-malt-1, BELT-malt, CORNICE-malt-J (-course, then -crown), WALLS-malt-2, CORNICE-malt-E (-frieze, then -upper); its windows; ROOF-M; three LUCARNE-M dormers (front and sides); TOP-M; the LANTERN in the seat on its deck; LANTERN-roof; VANE-malt 5 mm down into its slot.
  7. Boiler house: ROOF-boilerhouse between the brewhouse and the stepped gable; the VENTILATOR on the flat of its ridge.
  8. Stock house: STOCK-walls-1 onto BASE-stockhouse; STOCK-belt, STOCK-cornice-J (-frieze, then -crown), STOCK-walls-2, STOCK-cornice-E (-frieze, then -upper); its windows and doors (LOOP in the blind arches). STOCK-roof-deck onto the lip; STOCK-gable down into the slot along the front, STOCK-gable-coping round its steps, STOCK-coping along the parapet; STOCK-gable-sign and STOCK-track-sign glued by their whole backs. COOLHOUSE-walls onto the curb on the deck, COOLHOUSE-roof, COOLHOUSE-ventilator.
  9. Stand the two modules on something flat, dry-fit, and glue the stock house's bare west wall to the brewhouse's side, the fronts' cornices meeting at the corner.
  10. Yard and track side: STACK-pedestal on the yard, STACK-1 to STACK-5 one on another (each tenon into the next), STACK-head; STACK-flue from the boiler house to the pedestal; DOCK along the stock house's track side, DOCK-steps at its front end, CANOPY glued by its wall board under the cornice; the two CASKS stacks on the dock and in the yard.
""", """Walls, roofs, towers and the stack print upright; -upper and -crown cornice parts, the DOCK and
STACK-head upside down; the CANOPY standing on its wall board; the STOCK-gable, the signs, the vanes
and CORNICE-J1-frieze-1 lying flat; the LUCARNEs on their backs; the CASKS standing on their heads.
No part needs a brim. Windows and doors print face up with supports under their frames
only: the windows on the Windows_Doors plates, the doors (green leaves, then stone frames) on the
Windows_Leaves plate (supports ON for that plate too). One change of filament each: WALLS-1 and
STOCK-walls-1 stone to brick at 8 mm (the rock-cut foot); both roof decks iron to brick (the
parapet); TOP-, LANTERN-roof stone to iron; the ventilators green to iron; the signs green to
stone (rim and letters); the cornice parts listed on their plates.
"""),
    "aurelia": ("THE AURELIA THEATRE - STREAMLINE MOVIE HOUSE WITH EIGHT SHOPS", """  1. BASE-west and BASE-east slide together on their dovetails (dry-fit WALLS-1 over both before the glue sets). TERRAZZO, the sunburst paving, into its pocket at the corner.
  2. WALLS-1 (the whole ground floor, one part) onto the lips of the base.
  3. The shops. Glue each ENTRY- (the recessed door and its splayed sides) to the back of the shop front of the same name, round its doorway; when dry push the SHOP- into its opening from the street. From the tower along the front: BAKERY, SHOES, CAMERAS, SODA. Down the side street from the corner: BOOKS, FLOWERS, HATS, RADIO.
  4. CANOPY-front and CANOPY-side over the shops, CANOPY-exit over the two exits in the long blank wall, CANOPY-stage over the stage door: each has a tongue that pushes into the groove in the wall. The eight NAME- boards stand on the canopies, flat against the wall.
  5. Doors: the three DOORS-lobby at the back of the open entry, DOORS-exit-1 and -2 in the blank wall, DOORS-exit-3 and DOOR-stage behind. The six POSTER cases in their shallow landings (two inside the entry, two each side of it on the street walls); the brick PANEL- parts with a g in their names and SIGN-cooled in their pockets; each panel fits only its own.
  6. The box office, before the marquee closes over it: BOOTH-foot on the round seat in the terrazzo, BOOTH-glass in its socket, BOOTH-frame down over the glass, the diamond wicket to the street.
  7. ROOF-shops-front and ROOF-shops-side down inside the parapets onto their ledges, before the bands go on. Skylights, ventilators and ROOF-cooler in the seats on them.
  8. The marquee, over the entry: MARQUEE-soffit onto the entry's walls, its yellow neon side down; MARQUEE-frame on it; MARQUEE-top on that. The five BOARD- parts on the frame's flats: AURELIA in the middle, DOUBLE FEATURE on the left, MATINEE DAILY on the right, the chevron ends pointing to the corner.
  9. BAND-1-lower (turquoise) over the tall lips of WALLS-1 and MARQUEE-top; it is the shops' coping too. BAND-1-upper (red) on it, round the auditorium and the drum. WALLS-2 (everything above, one part) over the same lips.
  10. Windows: eight WINDOW-lounge in the drum, two WINDOW-block in the auditorium's front, the four GRILLEs over the side street (1 nearest the corner), DOOR-balcony behind. The upper brick panels (PANEL-u) and SIGN-wall in their pockets; MEDALLION-masks in its round landing.
  11. The drum: BAND-2-lower, -middle, -crown round its lip; ROOF-drum down inside. PYLON flat against the drum over AURELIA, standing on the marquee.
  12. The auditorium: BAND-3-lower, -middle, -crown over the lip; ROOF-auditorium onto the lip (it fits a groove under it); the two PARAPETs on the crown against the roof's ends, the one with the rising sun to the front; four ventilators in the roof's seats. FIN-wall-2 (the tall one) up the middle of the front, FIN-wall-1 and -3 either side, in the gaps left in the bands.
  13. The sign tower: TOWER-shaft up the slot in the ground floor, standing on the base, letters to the street. Push the six PORTHOLEs into the sides of TOWER-1 and lower it round the shaft; then TOWER-band-1, TOWER-2, TOWER-band-2, TOWER-3, TOWER-band-3. The fins glue flat to the flanks from the top pair down, as each laps over the foot of the one above: FIN-top on the shaft, FIN-middle on TOWER-3, FIN-low on TOWER-2, each standing on the band below it, the falls of steps to the street. CROWN-foot on the shaft, GLOBE-lower's peg into it, GLOBE-ring (pin up), GLOBE-upper.
  14. Behind: DOOR-scenery flat on the bare wall; STAIR against the wall under the balcony door, its landing in the gap in the bands; STAIR-rail on its outer side.
""", """Walls, bands, roofs, tower stages, canopies and the base print upright, the shaft on its back, the
boards, signs, posters, panels, fins, parapets and the scenery door flat, face up; MARQUEE-soffit,
BOOTH-frame and GLOBE-lower upside down; STAIR on its wall side. The shop fronts, entries, windows,
doors and grilles print face up, on the three Windows_ plates, with supports under their frames only.
One change of filament each: WALLS-1 turquoise to beige at 8 mm (the tiled foot); TOWER-shaft red to
yellow for the letters; the soffit beige to yellow; the terrazzo, boards, signs, posters, parapets,
medallion and pylon to their second colour; the two brick signs to beige for the painted letters.
"""),
    "calloway": ("THE CALLOWAY MACHINE WORKS - SAWTOOTH-ROOFED FACTORY WITH A CORNER OFFICE AND A TANK TOWER", """  The glass of the six saw teeth faces the left-hand side of the building as you look at it from the street. The saw-tooth roof goes on before the office's upper floor, because the office's eave hangs over it.
  1. BASE on the bench, the office step at its front right corner.
  2. WALLS-1 (the whole ground floor: works, office and tower, one part) down over the lips of the base.
  3. The lower openings, pushed in from outside: twelve WINDOW-shop; four DOOR-dock, high up over the docks; six WINDOW-office and DOOR-office in the office; DOOR-time in the tower's front and WINDOW-nut-10 in its side. Then the eight TILE panels in the beds under the side windows, a PLAQUE on each of the six middle piers of the two sides, SIGN-time over the tower door, and the PORTAL over the office door, standing on the base.
  4. COURSE-red over the lips on the wall tops, all the way round. BAND-drill, then BAND-weathering, round the office and the tower only.
  5. The ends of the saw-tooth roof. On the bench, push WINDOW-nut-1 to -3 into SAW-front and WINDOW-nut-4 to -9 into SAW-rear. Stand SAW-front and SAW-rear on the red course at the two ends, RAIL-west and RAIL-east between them along the sides, and SAW-inner (plain, with round holes) across the works just behind the office.
  6. SILL-west on the west rail, then GUTTER-1 to -6 across the works, one in each valley and GUTTER-6 along the east side. Each has a leaning slot for the glass. Let the glue dry.
  7. The teeth, from the west: each LIGHT down into its slot, glass inwards, leaning on the end walls; each SLOPE on the sloping ends, its foot in the gutter behind and its top against the light. LIGHT-1 to -3, SLOPE-1 to -3 and RIDGE-1 to -3 are the long ones; SLOPE-3 has a notch for the tower. A RIDGE flat along the top of every tooth. The six RAINHEADs in the channels of the piers, two in front and four behind, their tops under the gutters' ends.
  8. The upper floor. On the bench, fit WALLS-2 with its seven WINDOW-drafting, two WINDOW-tower and the five FRIEZE-office strips on the ledge under its eave, front and rear lapping the east one. Then set it down over the lips on the bands.
  9. BAND-rack, then BAND-sill, on the tower. BAND-bolts on the office walls, ROOF-office down inside onto its ledge, CROWN-office on the bolts, and the EMBLEM in its bed in the crown over the cut corner. All of this must be on before the tower goes higher.
  10. The tower. On the bench, glue the three CLOCKs in their beds in WALLS-tower and the four FRIEZE-tower strips on its ledge, front and rear lapping the sides; the side without a clock faces the office. Set it on the tower's sill. CROWN-tower on top, ROOF-tower down inside onto its ledge, TANK-stand in the ring sunk in the roof, the TANK on that and TANK-roof on the tank.
  11. SIGN-stand in its bed on the office roof, ribs to the corner, and SIGN-roof flat on its face, resting on the rail.
  12. The docks: DOCK-front and DOCK-rail slid straight back against the walls, then a FENDER on the face of each. CRATES-1 and -2 on the front dock, CRATES-3 and -4 on the rail dock.
  13. The yard: the two GANTRY-ends in the slots in the base; SKID-lathe between them; GANTRY-beam in the two notches, its hook over the lathe. SKID-press, SKID-screws, SKID-gears and the DRUMS in the yard, the two YARDWALLs end to end along the street. Behind, the STACK in the corner and the COAL-pocket beside it, gate outwards, with the COAL dropped in.
""", """Walls, bands, gutters, ridges, roofs, the tank, docks, crates, stack and base print upright; the two
SAW walls, rails, north lights, slopes, signs, friezes, tiles, clocks, portal, rain heads, fenders and gantry
flat, face up; CROWN-tower upside down. The windows and doors print face up, on the two Windows_ plates, with
supports under their frames only. The STACK has a thin foot, one layer at the edge, to snap off.
One change of filament each: WALLS-1 brown-red to buff at 8 mm (the tile base); the north lights light gray to
green at 0.6 mm (the glass); the SAW walls and rails buff to green at 3.4 mm; the clocks buff to green; the
signs, friezes, tiles, plaques, rain heads and portal green to buff; the yard walls buff to green at 10 mm; the
docks light gray to walnut at 11.4 mm (the planks); the skids walnut to green or brown-red at 2 mm.
"""),
    "harkness": ("THE HARKNESS FOUNDRY - SANDSTONE IRON FOUNDRY WITH A TRACK THROUGH ITS DOORS", """  Your track runs in at the great doors. The way through them is 54 mm wide and 75 mm high above the layout's surface, with no floor or sill in it, and stays open 190 mm into the building: a 40-foot car stands wholly inside, a 50-foot car just fits. Lay the track straight, its middle 127 mm from the ground plate's office side, and set the foundry down over it; check your tallest car on your own track and roadbed first. Modern double-stack container cars are too tall for it.
  1. BASE-west and BASE-east slide together on the dovetail behind (dry-fit WALLS-1 over both before the glue sets).
  2. WALLS-1 (the aisles, the nave's arcades, the office's ground floor and the foot of the cupola house, one part) down over the lips of the base. The kerb and the girder across the arcades' arches belong there: they hold the slim piers.
  3. The lower openings, pushed in from outside: thirteen WINDOW-aisle; seven WINDOW-counting and DOOR-office in the office; WINDOW-cupola-low-1 to -3 in the cupola house; DOOR-castings under its sign at the front; the three DOOR-back behind. SIGN-office and SIGN-castings on the bare stone over their doors.
  4. The aisles' eaves: COURSE-aisle- (the pig ends), then GUTTER-aisle- on it, west, east-front and east-rear, along the outer walls. Then ROOF-aisle-west and ROOF-aisle-east straight down onto the gutters, the sloping end walls and the ledge along the nave. They must go on before any upper wall.
  5. Push the ten WINDOW-clerestory into WALLS-2 on the bench and glue a STAR on each star of bare stone between them, then set it over the nave's lip. The two FRIEZE-nave strips stand on the ledge under the eaves, ladles below, stars above. The five TRUSSes into their guides, the two pointed ones at the ends. CROWN-nave-west and -east on the wall tops, high edge inwards.
  6. The office: BAND-office-strap, then BAND-office-billets over the lip; WALLS-office with its eight WINDOW-drawing already in; the four FRIEZE-office strips on their ledge, front and rear lapping the sides; CROWN-office. Push a WINDOW-gable into each GABLE-office and stand the gables on the crown. ROOF-office-west and -east; a VERGE-office over the slates' ends at each gable; CHIMNEY-office astride the ridge.
  7. The cupola house. On the bench, since there is little room beside the nave: the seven WINDOW-cupola-up and DOOR-charging into WALLS-cupola, FRIEZE-cupola-west on its ledge and a STAR on each star of bare stone. Then BAND-cupola-crucibles and BAND-cupola-weathering over the lip, WALLS-cupola on them, the other three FRIEZE-cupola strips; ROOF-cupola down inside onto its ledge; BAND-cupola-corbels, then CROWN-cupola, its lip down inside the wall; the two STACKs in the roof's collars. The other STARs go on the bare stars in the office's walls and the cupola house's lower wall.
  8. The great gables. Lay GABLE-rear flat to push in WINDOW-flywheel and WINDOW-cupola-low-4 and -5, and to glue IRONWORK-yard round the flywheel; then GABLE-front and GABLE-rear flat on the nave's end walls, standing on the base. DOORS-yard into the arch behind.
  9. ROOF-nave-west and -east between the gables, on the crowns and trusses, meeting at the ridge; VENTILATOR down between them onto the three flat trusses, VENTILATOR-roof on it.
  10. PORTAL-glass (the furnace's glow) on the back of the PORTAL's fan; when dry, the PORTAL flat on the front gable, standing on the base. Each LEAF drops its tongue into the slot in the base with its hinge edge in the portal's groove, the ironwork facing the track, the leaf with the small door on the right: the doors stand open for good.
  11. The skip hoist behind: the two HOIST-side trestles into their slots, HOIST-deck on them, its top under the charging door.
  12. The yard: BINS with HEAP-pigs, HEAP-coke and HEAP-sand dropped in; CRANE-block and the CRANE in it, the hook over the bins; the FLASKS; SKID-castings by the castings door, SKID-brass by the office, SKID-columns on the east side.
""", """Walls, bands, trays, the ventilator and its roof, the stacks, flasks, bins, skids and the base print
upright; the gables, portal, doors, friezes, signs, verges, trusses, hoist and the crane flat, face up;
the roof slopes flat, slates up; CHIMNEY-office and CROWN-cupola upside down. The windows and doors print face up, on
the two Windows_ plates, with supports under their frames only. Each STACK has a thin foot, one layer
at the edge, to snap off.
One change of filament each: WALLS-1 dark brown to caramel at 6 mm (the plinth); the two great gables
caramel to dark brown for the dressed stone; the portal, friezes, signs, stars and verges iron to gold;
the great doors and yard doors blue to iron; the crane, hoist and skids walnut to iron, one skid to gold.
"""),
    "dockett": ("THE DOCKETT TERMINAL STORES - RAILROAD WAREHOUSE WITH YOUR TRACK RUNNING THROUGH IT", """  Your track runs in at the great arch and out at the one behind. The way through is 54 mm wide and 75 mm high above the layout's surface, from end to end, with no floor or sill in it. Lay the track straight, and check your tallest and widest cars on your own track and roadbed first. Modern double-stack container cars are too tall for it. The building goes up in two halves, west (the loading dock, on your left as you face DOCKETT TERMINAL STORES) and east; the arches and the TIE make them one.
  1. PAVING-west and PAVING-east side by side on a flat board, their straight inner edges 54 mm apart. Don't fix them to the layout yet.
  2. WALLS-1-west and WALLS-1-east (the first floor) down over the lips of the pavings. Dry: slide ARCH-front and ARCH-rear down the grooves in the towers' inner flanks to set the halves the right distance apart and square, then glue the walls to their pavings and lift the arches out again.
  3. The first floor's openings, pushed in from outside: DOOR-office with its little SIGN-office over it; the three DOOR-yard; DOOR-dock-1 to -4, numbered, along the dock side; the four SHUTTER-low on the street side.
  4. Between the walls, while it is open from above: PLATFORM-west and PLATFORM-east against the walls; on them FREIGHT-1 to -6, and the HANDTRUCK flat against the east wall.
  5. On each half BAND-rope, BAND-straps and BAND-weathering, in that order, over the lips. Then WALLS-2-west and WALLS-2-east (the second floor).
  6. The second floor's openings: the four SHUTTER-pair and the four round WINDOW-cask on the ends, DOOR-load-1 and -2 over the dock, SHUTTER-one-5 to -8 on the street side.
  7. ARCH-front and ARCH-rear down their grooves for good, winged wheels outwards. Check that both halves stand square.
  8. The TIE, plain side up, down over the lips of both halves; press it home all round and let it dry. BAND-hooks on it.
  9. WALLS-3 (the whole third floor) over the lips, the long blank panel on the street side. Its openings: eight WINDOW-store and four WINDOW-tower on the ends, DOOR-loft-1 and -2 and SHUTTER-one-1 to -4 on the dock side.
  10. The ROOF down inside, onto the lips. GABLE-front and GABLE-rear on the wall tops between the towers, brick inwards. SIGN-front and SIGN-rear flat against wall and gable, standing on the ledge over the arches.
  11. EAVE-sacks, EAVE-chain and PARAPET, west and east, one on the other on the wall tops.
  12. On the roof: the three FIREWALLs in their grooves, their ends on the parapets, and a COPING on each, its lip over one face; a SKYLIGHT over each opening, two PANEs dropped into each, bars outwards; the two HOISTHOUSEs, a HOISTHOUSE-roof on each; the four VENTs.
  13. The four TOWER heads on the towers. A DECK inside each, down onto its ledge, the one with the matching ring: TIMEBALL and LAMP (with LAMP-cap) on the two front towers, a VANE-base on each of the rear ones, VANE-1 (the hook) and VANE-2 (the rooster) in their slots.
  14. SIGN-long in the blank panel on the street side; SIGN-CHAIRS and SIGN-CLOTH below it; SIGN-COFFEE and SIGN-TEA over the dock.
  15. The gates stand open for good: each GATE flat on the front of its tower, hinge edge to the arch, yellow hooks outwards.
  16. The DOCK against the west wall, steps to the front; FREIGHT-7 to -9 on it. The two CANOPYs over doors 1 and 9. HOIST-loaded and HOIST-hook, tails into the square holes over the loading doors, and the SLINGLOAD under the first.
""", """Walls, bands, eaves, parapets, roof, tower heads, skylights, hoist houses, docks, freight and pavings
print upright; the TIE and the canopies upside down; the arches, gates, signs, gables, fire
walls, skylight panes, vanes, hoists and hand truck flat, face up; the copings on their edges. The windows, doors and
shutters print face up, on the two Windows_ plates, with supports under their frames only. The TIMEBALL has a
thin foot, one layer at the edge, to snap off.
One change of filament each: WALLS-1 tan to brick at 6 mm (the stone foot); the arches brick to tan at 5.6 mm; the
tower heads at 17 mm and the parapets at 4.8 mm, brick to tan; the dock and platforms brick to tan at 10 mm (their
decks); the shutters tan to black at 3 mm; the panes gray to black at 1 mm (the glass); the gates, lamp, time ball
and most signs black to yellow; SIGN-rear black to tan, SIGN-TEA and SIGN-CLOTH tan to black.
"""),
    "windward": ("THE WINDWARD - STREAMLINE HOUSE LIKE AN OCEAN LINER", """  Put the windows, rails and life rings into each ring or storey on the bench, before it goes on the house: afterwards the storey above is in the way. The stair tower goes in last of the big pieces, from the corner.
  1. GROUND on a flat board. WATERLINE, the red ring, down into its groove, lip up.
  2. On the bench: the two BOWER anchors and NAME-left and NAME-right into their seats on the HULL (left and right as you look at the front door). The HULL into its groove round the waterline, bow to the left. DECK-0 on it, planks up.
  3. RAIL-terrace into the slot in GUNWALE-0, its LIFERING on it; the gunwale onto the deck's edge; CAPRAIL-0 on the bulwark. The STEPS against the hull at the gap in the rail.
  4. WALLS-1: on the bench the twelve WINDOW-sea round the curve and along the front, the two WINDOW-galley and DOOR-galley behind, six PORTHOLEs and the two DOOR-boat; NAMEBOARD over the front portholes and the SEAHORSE in its seat behind. Then the walls straight down over the lip of the waterline.
  5. DOOR-front into the PANEL (the dolphins), the CANOPY's tongue into the slot over it, curved edge out. The panel stands on the terrace with its whole back against the front wall.
  6. On the boat house: BAND-fish, then BAND-fish-back down inside it, so that the ivory shows through the blue; GUNWALE-boat with its two RAILs and LIFERING; DECK-boat; CAPRAIL-boat.
  7. The same on the main house: BAND-waves and its back, GUNWALE-1 with its RAILs and LIFERINGs, DECK-1, CAPRAIL-1.
  8. WALLS-2 with its ten WINDOW-sun (the two kinds take turns) and five WINDOW-cabin, into the outline left open in the deck. BAND-gulls and its back, GUNWALE-2 with its RAILs, DECK-2, CAPRAIL-2.
  9. WALLS-3 with its ten WINDOW-card and DOOR-sun; BAND-flags and its back; ROOF-sun.
  10. The funnel on the roof, FUNNEL-1, -2 and -3, each on the lip of the one below, raked towards the stern. Two COWLs beside the front of it and two on the boat house, a red COWL-mouth in each.
  11. TOWER: on the bench the STAIRLIGHT into its sunk place, STAIRLIGHT-frame over its edge, FIN-left and FIN-right in their grooves. Slide the tower into its corner from the front right, just clear of the lip in the ground, and let it down. The LADDER in its groove behind, over the boat deck.
  12. On the tower: BAND-propellers and its back; BRIDGE-floor; the BRIDGE with its five windows (the round clear-view screen second from the left); BRIDGE-roof; COMPASS-dodger in its ring; COMPASS-deck inside it; the MAST in the slot, flags to the front, and the BINNACLE before it.
  13. BOAT-chocks on the boat deck, the BOAT in them, BOAT-cover on the boat.
  14. Behind: PORCH-floor against the wall under the galley door; PORCH-top from behind, its post into the hole and its screen into the slot; the GANGWAY with the GANGWAY-rail on its outer face, its top step on the main deck.
  15. The bow deck: the CAPSTAN in its round seat and the two BITTS.
  16. The garden: the POOL into its hole, POOL-coping round it, the DIVINGBOARD at its left end; six DECKCHAIRs, three in the garden and three on the decks; for each parasol a PARASOL-pole, then the red gores and the ivory ones over them; five AGAVEs; the ANCHOR in its stone; the MOORING posts and chain in their groove along the front right edge.
""", """Peel off the thin feet first (the TOWER and the PORCH-top): bend the sheet down along its scored line.
Walls, tower, bands, gunwales, decks, bridge, hull, ground, funnel, cowls, parasols, deck fittings and tubs print
upright, the porch roof and the ship's boat upside down. The mast, the rails, the gangway and its rail,
the name boards, the ladder, the fins, the door panel, the sea horse, the stair's light and its frame, the
anchors, the diving board and the deck chairs print flat. The mooring posts and their chain are one
piece, printed as they stand. The windows, portholes and doors print face up on the two Windows_ plates, with supports under
their frames only.
One change of filament each: WALLS-1 and TOWER black to ivory at 6.4 mm (the riveted foot); HULL red to
black at 2.8 mm; the four decks black to wood at 1.4 mm and PORCH-floor at 10.6 mm (the planks, the
black showing in the seams); PANEL and SEAHORSE ivory to blue at 2.8 mm; the name boards, bow anchors and
LADDER black to ivory at 1.2 mm; STAIRLIGHT silver to sky at 1.2 mm (the glass blocks); the MAST silver to
red at 1.6 mm; the POOL blue to ivory at 1.2 mm; the GROUND gray to sand at 2.4 mm; the AGAVEs red to green
at 6.6 mm.
"""),
    "thistledown": ("THE THISTLEDOWN - STORYBOOK COTTAGE", """  1. WATER on the layout; GROUND-garden behind it and GROUND-lane in front, up against its edges; SHORE-house and SHORE-lane
     (the boulders) on the water along the two banks.
  2. PLINTH into its seat in the garden; WALLS-1 over the plinth's lip (it fits one way: the climbing corner stones enter
     their notches); from inside, the STONES plates into their holes; from outside the windows, doors, SHUTTERs and
     TIMBER-kitchen, each into its own seat.
  3. The cornices, into the bands cut for them: each EAVE beam, then its toadstools over it; the JOINT snails and log across
     the front gable; the TURRET snails, then the log.
  4. WALLS-2 (the upper floor with its gables and the stair turret) onto WALLS-1's pegs; its windows and TIMBER frames; the
     TURRET wreath, then the toadstools, down over the drum.
  5. The eaves, straight down over the pegs on the wall tops: ROOF-front-west-eave, ROOF-front-east-eave, ROOF-long-south-eave,
     ROOF-long-north-slope, ROOF-wing; CHIMNEY-1 and CHIMNEY-2 against the end wall.
  6. ROOF-front-top, then ROOF-long-top with its four dormer windows, then ROOF-hat over the drum's lip; the BARGE boards on
     the rake ends, glued by their whole backs.
  7. CHIMNEY-3, -4 and -5, each on the tenon of the one below.
  8. The garden: steps, paths, beds, shrubs, table, skeps, cabbages and lanterns into their pockets; BRIDGE-deck into its two
     seats and a BRIDGE-rail along each edge.
""", """Peel off the thin feet first (the tall roofs, the chimney, the beams): bend the sheet down along its scored line. Roof
tops, eaves, walls and chimney print upright; the toadstool strips and the turret's snails upside down; beams, timbers,
boards, shutters and the bridge's rails on their backs; the bridge's deck on its side. Windows (Windows_Doors)
and doors (Windows_Leaves: the plum leaves, then the timber) print face up with supports ON, which stand under their
frames only. One change each: beams timber to green, toadstools caps to white, beds green to
lilac, the ground earth to lawn, the water blue to lily pads, the top of the chimney to its pots.
"""),
    "ingersoll": ("THE INGERSOLL - A LUMBER BARON'S MANSION", """  1. LOT on the layout, FOUNDATION into its seat, the kitchen's end to the back. GLASSHOUSE-BASE against its left side, PORCH-FLOOR
     round the front and the right corner, KITCHEN-PORCH-FLOOR behind. STEPS-FRONT into the gap in the porch, STEPS-SIDE and STEPS-KITCHEN.
  2. At the bench: press every window and door into its wall from outside. The number in a name is the floor or the order round the
     house: WIN-fern are the big ones of the first floor (WIN-fern-side, a little narrower, beside the round bay), WIN-trillium the
     second floor's, WIN-round-1 and WIN-round-2 the round bay's, WIN-plain the two narrow ones behind the library, WIN-triple under
     the porch, WIN-bear above it, on the library and on the right wing, WIN-arcade in the tower over the front door. DOOR-front in the tower,
     DOOR-side in the right wall, DOOR-kitchen behind.
  3. WALLS-1 over the pins of the foundation. JOINT-FRIEZE (the fiddleheads) down over the pins on the walls: its corner posts hang
     outside the corners. JOINT-LEDGE on top. The same again with WALLS-2, EAVE-FRIEZE (the cones) and EAVE-KNEES (the brackets).
  4. KITCHEN-WALLS onto its own four pins, its plain side against the house; KITCHEN-FRIEZE, KITCHEN-LEDGE, KITCHEN-ROOF, CHIMNEY-4.
  5. ROOF over the pins of the EAVE-KNEES. The three GABLE boards against it, each with its window, then the BARGEBOARDs over them, their
     feet on the eave: 1 the cones, beside the round bay; 2 the saw, on the right; 3 the croziers, on the library. BAY-CAP over the
     round bay, BAY-FINIAL on its peg. BALCONY on the square bay. DECK on the top of the roof, CHIMNEY-1 to -3 round it: each is cut to
     its own slope and stands only in its own place.
  6. The tower at the bench: windows into TOWER-ROOM (the big one in front, the small one behind), TOWER-FRIEZE over it, TOWER-FLOOR,
     BELVEDERE, BELVEDERE-CORNICE, BELL-SKIRT, BELL and BELL-FINIAL; a BELL-LIGHT against the flat of every side of the bell. Then set the tower
     down on the four pins behind the front eave.
  7. RAILs into the slots in the porch floor (one length fits one place), then PORCH-ROOF straight down: its pegs go into the floor.
     PEDIMENT-ROOF and PEDIMENT over the steps, a NEWEL cone on either side.
  8. The four PEDESTALs into their seats in the drive, CARRIAGE-ROOF down into them, CARRIAGE-RAIL on top. The two KITCHEN-RAILs and
     KITCHEN-PORCH behind.
  9. FERNS-1 to -5 inside GLASSHOUSE, the ferns outward, against the backs of the ribs; GLASSHOUSE on its base with its back to the
     library, GLASSHOUSE-ROOF on it and GLASSHOUSE-RIBS over that.
 10. The garden: GARDEN-WALLs, FOUNTAIN with FOUNTAIN-WATER and FOUNTAIN-CONE, ROSES round it, HEDGEs, the three REDWOODs, COURT-BED,
     CARRIAGE-BLOCK, PUMP, CORDWOOD, COAL-HATCH and WASHING, each into its own shape in the grass.
""", """Nothing needs a brim. The porch roof prints upside down with its posts standing up from it; so do the carriage
porch, the kitchen porch, every frieze with its corner posts, the ledges, the porch floors (boards on the bed) and the chimneys (caps on the
bed). Walls, tower, belvedere, roofs, bell, glasshouse, foundation and garden print upright; gables, bargeboards, railings, pediment, bell
lights, ferns and the washing on their backs. Windows (Windows_Cream) and doors (Windows_Leaves: the amber glass, then redwood) print face up
with supports ON, which stand under their frames only. One change each: friezes redwood to cream, roofs and bell skirt cream to slate, the
bell redwood to slate, porch roofs slate to cream, porch floors planks to stone, gables and railings redwood to cream, bargeboards
cream to gold, ferns glass to green, rose beds green to gold, the kitchen's walls dark to light, the belvedere light to cream, bell lights
slate to cream, the glasshouse ribs cream to gold (their crest), the washing cream to planks, the pump stone to slate, the lot stone to grass.
The lot (plate 23, 240 x 230 mm) fits a P2S or an H2C as it lies. On a P1S give it a quarter turn and push it to the right edge, clear of the
corner that printer keeps free at the front left.
"""),
    "halloran": ("THE HALLORAN - A NEW ENGLAND THREE-DECKER", """  1. LOT on the layout, FOUNDATION into its seat. The three WALKs into their beds. PORCH-FLOOR round the front corner and
     BACK-FLOOR behind, skirts on the ground and tight against the granite; FRONT-STEPS and BACK-STEPS.
  2. At the bench: press every window and door into its wall ring from outside: on each floor eight single ones, a triple one
     in the bay and one on the porch, the stair light, two doors (the number in the name is the floor). Glue four CARVINGs into the round front of
     each floor: shamrock, harp, shamrock, harp in BOW-1; gourd, horse, gourd, horse in BOW-2; maple leaf,
     ship, snowshoes, maple leaf in BOW-3 (from left to right as you face it).
  3. WALLS-1 over the pins of the foundation. BOW-GLASS-1, the dark curved pane, against the round corner, then BOW-1 over it.
     FRIEZE-1 (the plait) down over the pins on the walls: its corner boards hang outside the corners. SHELF-1 on top.
  4. The same again with the second floor (FRIEZE-2, the knitting, and SHELF-2) and the third (EAVE, the arrows and brackets).
  5. The front porches, from below: PORCH-1, -2 and -3, each straight down, its pegs into the sockets of the floor below. Set out
     the ROCKERs and the cat before the next tier closes over them. Then the back ones: BACK-1, STAIR-1 from the yard side, BACK-2,
     STAIR-2, BACK-3, and BACK-ROOF on top. The two flights meet at the big newel on the middle landing.
  6. ROOF over the pins of the EAVE. GABLE (the name) on the front, WIN-dormer over the side bay. TURRET-GLASS inside TURRET, both
     into the round seat; CAP on the drum, FINIAL over the peg on its top.
  7. ROOF-DECK on the slates, ROOF-RAIL into the groove round it. The two CHIMNEYs, LOFT with its LOFT-ROOF, SKYLIGHT and
     TOMATOES into their pockets.
  8. Lived in: the WASHING lines into the notches across the back posts, each on its whole length; FLOWERS boxes and the RUG on
     the railings; ICE-BOX by the back door, the second cat on the top floor.
  9. The lot: ARBOR over the walk with GRAPEVINE on top; WORKSHOP with its FRONT and ROOF; HEN-HOUSE and HEN-ROOF; GARDEN,
     WOODPILE under the stair, WASH-BENCH and WASH-TUB, BIRDBATH, CELLAR-HATCH, COAL-BIN, ASH-CANS and BUSHes into their pockets.
""", """Nothing needs a brim. The porch tiers print upside down: the floor boards on the bed, posts and railings
standing up from them; so do the friezes with their corner boards, the shelves, EAVE and ARBOR. Walls, bow fronts, curved glass, roof, turret, cap, chimneys and the
garden print upright; the stairs on their outer face; carvings, gable, washing, woodpile and the workshop's front on their
backs; the rug on its edge. Windows (Windows_Cream) and doors (Windows_Blue: blue leaves, cream frames) print face up with supports ON, which stand
under their frames only. One change each: porch floors wood to cream, bow fronts the floor's colour to cream, roof and
cap cream to slate, carvings and gable to cream, washing cream to a colour, flower boxes green to red, the lot
stone to grass, garden bed and tomato tubs wood to green.
"""),
    "halfway": ("THE HALFWAY STATION AND CAFE - DESERT ROADSIDE STATION", """  1. GROUND-west and GROUND-east edge to edge on the layout (the joint follows the paving), then the two BEDs into their
     pockets.
  2. BASE-tile into its seat in the paving: it ties the two halves together, so let the glue set with everything flat.
  3. WALLS down over the base's lip. The PILASTER strips into their beds, then every window and door from outside; a door's
     frame stands on the base's sill.
  4. BELT onto the pegs on the walls. The three PARAPETs onto its pegs; the ROOF sheets down inside them onto the belt's
     ledge; the FRIEZE strips into their beds; the COPINGs; SUNRISE on the shop's front, its foot on the belt.
  5. TOWER-1 onto the belt with its four half suns; TOWER-belt; TOWER-2 over the belt's square lip and TOWER-3 over the lip on
     TOWER-2. When that has set, SIGN-tower-front and SIGN-tower-left (HALFWAY) and the TOWER-stalk panels (right and
     back) into their long beds, across the joint; CROWN-tray, the four CROWN-suns in its slots, CROWN-lantern and its
     cap, and last VANE down through the cap's slot.
  6. PYLON-cafe in the gap in the cafe's parapet, its shoulders and cap, then its sign. COOLER and CHIMNEY on the cafe's roof.
  7. The canopies: slip a COLLAR over each pier's foot, glue the feet into their sockets and the inner end down on the belt
     and against the wall and the tower. Then the FASCIA strips, the signs in the middle of each end (GAS to the front, TIRES
     to the side), the roof sheet and the coping. Press the collars down onto the paving.
  8. The forecourt: ISLANDs, then PUMPS into them; BOOTH with SIGN-phone on the board over its door, ICE-CHEST with
     SIGN-ice in its front, AIR-STAND, TIRES, BENCHes, DRUMS, CANs and TANK into their pockets; SIGN-eats and the plants
     into the sand.
""", """Peel off the thin feet first (the pumps, the booth, the air stand, the plants): bend the sheet down along its
scored line. Ground, base, walls, belt, parapets and tower print upright; the canopies, each with its two piers, upside down on
their flat tops, and CROWN-tray upside down too; every sign, frieze, pilaster, panel, sun, bench and the vane on their backs.
Windows (Windows_Doors) and doors (Windows_Leaves: the blue leaves, then the frames) print face up with supports ON,
which stand under their frames only. One change each: tile to orange (friezes, pilasters, base, collars, sun panels),
tile to bone (the signs), canopies bone to brick, pumps orange to their bone globes, beds
sand to their bone kerbs, barrel cactus green to its flower.
"""),
    "ellery": ("THE ELLERY MILLS - A TEXTILE MILL ACROSS A RIVER", """  1. The ground: WEST-BANK, DAM and EAST-BANK side by side, the dam's plain front level with the TAIL-WATER's back edge. The
     TAIL-WATER's four tabs go into the notches under the banks. WEST-YARD and EAST-YARD on the banks, WEST-STEPS and
     EAST-STEPS into the gaps by the river, POND on the DAM.
  2. At the bench: press every window and door into its wall ring from outside, OFFICE-SIGN into the lintel of the office
     door, and a white BOARD into every corner of the painted walls, its deep groove outward.
  3. RIVER-1 onto the POND, its pointed piers toward the water, then its SIGN. WEST-1, EAST-1 and TOWER-1 into the grooves
     in the yards.
  4. COURSE, painted storey, CORNICE over the pins of each building in turn: the river mill first (it is held between the
     others), then WEST, EAST and TOWER. The coverlet strips go into the cornices under the shelf, notches up over the
     brackets; the strip with ELLERY MILLS is the west mill's front.
  5. The river: WEIR against the dam, RACE beside it with RACE-WATER on it, PIT-WALL between them. Glue WHEEL-RIM on the WHEEL, its slots over the
     floats, and push the AXLE through. Put the axle's long end into the hole in the east mill's wall and lower the other
     into the notch on the PIT-WALL. RACE-GATE into its two pockets. FOOTBRIDGE between the steps, then its two panels.
  6. Roofs: GABLE front and rear and the FRAME half way along, on the cornice. MONITOR strips between the gables, bobbins
     outward; then the two ROOF sheets up against them, the two MONITOR-ROOF sheets and the RIDGE. The river mill: two
     FRAMEs, two ROOF sheets, RIDGE.
  7. The tower: TOWER-3 with its three CLOCKs, TOWER-CORNICE-2, the BELL into its two pockets, BELFRY over it,
     TOWER-CORNICE-3, TOWER-ROOF and the VANE.
  8. HOIST through the hole over the top loading door, HOIST-BALE on the end of its strap. BLANKETs on the TENTER frames,
     everything else into the pocket of its own shape.
""", """Peel off the thin feet first (cat, ducks, barrels, bell, axle and the wheel pit's wall): bend the sheet down along its scored line. Walls, arches, banks, steps,
belfry and tower roof print upright; string courses, cornices, ridges and the bell upside down; roofs, gables, signs, strips,
dials, the gate and the vane on their backs; the footbridge and the white corner boards on one side; the weir on its back, so
that its foam lies on top. Windows and doors (the Windows_ plates) print face up with supports ON, which stand under
their frames only. One change each: water blue to white foam, roofs slate to pale slate, gables yellow to
white, strips, signs and bridge panels green to white, courses white to green, dials white to green, the office door green
to white.
"""),
    "corrigan": ("THE CORRIGAN BREAKER - AN ANTHRACITE COAL BREAKER OVER YOUR TRACK", """  Your own HO track runs along the front, between the two rows of the pockets' legs. The way through is
  57 mm wide between the legs, for straight track, and the base is flat there. The chutes hang 84 mm over the railhead of track on
  3 mm cork, 87 mm with the track right on the base. It is sized to clear the HO gauge for steam-era and transition-era cars; check
  with your own longest car. The dashes cut in the base mark the track's centre line: keep to it, and nothing along the base stands
  within 28.5 mm on either side. Lay the track on the base after step 2. The base is 2.4 mm thick: bring the track up to it on a sheet as thick.
  1. At the bench: press every window into its wall from outside; the names say which wall (WIN-A-front, WIN-B-rear). The
     doors, the loose SHEETs of iron and SIGN-scale glue into their bare places. SHEETs 1 to 4 go on WALLS-A, 5 and 6 on WALLS-B, 7 on
     WALLS-C, 8 to 10 on WALLS-D, always in the bare patch of their own size.
  2. BASE-track and BASE-yard slide together on their dovetails, flat on the bench. FOUNDATION into its groove: it ties the two.
  3. WALLS-A into the groove on top of the FOUNDATION. BAND-A over its pins, then WALLS-B, BAND-B, WALLS-C, BAND-C and
     WALLS-D, each over the pins of the one below. The bands sit with their plain edge toward the roofs.
  4. The four stepped roofs. Each is an EAVE, pale board up, on the wall top, its tails, purlins or boxing hanging outside, and a ROOF on
     that: 1 the lowest, 2, 3, then head-west and head-east. TRUSS-front under the front gable of the head house.
     HEAD-CURB astride the ridge on the bare iron, HEAD-BOX in its groove, HEAD-BOX-roof. RIDGE-front and RIDGE-rear.
  5. On the roofs, in the bare beds: CONVEYOR-low on roof 1, CONVEYOR-high on roof 3, each against the wall above. CYCLONE-curb
     and CYCLONE on roof 2, the PIPE from its inlet to the wall.
  6. The loading pockets. Glue the four CHUTEs up under the throats of POCKETS, coal upward, mouths to the track; WEIGHTs on the front
     beam, long and short by turns. Lower the ten legs into their ten sockets. WALLS-pocket in the groove of the floor, the LEVERs in
     the four slots, SIGN-RAIL along the front edge, its groove over the edge of the floor. EAVE-pocket and ROOF-pocket.
  7. The incline. BENT-1, BENT-2 and BENT-3 (the tallest) between TRESTLE-front and TRESTLE-rear, tenons in the slots; both frames down into the long
     slots of the yard. DUMP-floor on their level tops, CRIB in its bed at the foot. TRACK-foot on the crib, GALLERY up the slope
     with the frames in its two grooves, WALLS-dump in the groove of the floor against the head house, GALLERY-roof, ROOF-dump.
     SHEAVE-saddle on the ridge; SHEAVE-frame-front, the SHEAVE on its pin, SHEAVE-frame-rear.
     One MINE-CAR on the open track at the foot, one on the block in the dump house, seen through its open end.
  8. The boiler house: BOILERS in its groove, BOILERS-floor inside up to the eaves, the two ROOFs, a COLLAR on the ridge over each hole, and
     the STACKs down through the collars into their sockets, 6 mm deep. Turn their eyes to the corners.
  9. STAIR-east against the right-hand end, its five posts in their holes. The scale house and the shanty, each with its
     roof. STOOP at the front door, STEPS-boilers behind; CULM, COAL-PILE, PROPS, ROLL, GEARS, BARRELS and SAND-BOX
     in the shallow beds cut to their shapes.
""", """Peel off the thin feet first (the STACKs, the CYCLONE, the PIPE, SCALE-HOUSE, the folded roofs and the ridge caps): bend the sheet down along
its scored line. Walls, head box, foundation, base, crib, boiler house, stacks and yard pieces print upright; POCKETS, the three
BANDs, the EAVEs, CYCLONE, both curbs, SHEAVE-saddle and collars upside down; GALLERY-roof lies on its flat side; the folded roofs
(dump house, head box, shanty) and the ridge caps stand on one end; TRESTLEs, BENTs, stair, truss, chutes, doors, sheets
and signs on their backs. The windows (the Windows_ plate) print face up with supports ON, which stand under their frames
only. One change each: WALLS-A timber sill to red; roofs rust to gray, their new sheets (the boiler house gray to rust);
conveyors gray to rust; eaves and bands to the colour that hangs or shows below; chutes and mine cars to coal; the base
brown to black, the coal underfoot; signs black to tan; doors to their frames.
"""),
    "bowdry": ("THE BOWDRY COUNTY COURTHOUSE - FOUR FRONTS UNDER A CLOCK TOWER", """  The four fronts are alike but for their carving, so nothing here has a back. Parts numbered 1 to 4 go round the building:
  1 on the front, 2 on the right, 3 behind, 4 on the left; a porch and its balcony stand at the right hand of their front.
  1. At the bench: press every window and door into its wall ring from outside. The twelve lintels of the
     ground floor are all carved differently; they go in any order. Glue a GABLE-LIGHT behind each
     GABLE, bars showing through the three lights; a DIAL into each round bed of CLOCK-STAGE, the twelve up; a DORMER on each
     dormer of TOWER-ROOF; a LUCARNE on each of the eight small gables of ROOF.
  2. FOUNDATION into the groove in the SQUARE. The four STEPS against its round corners.
  3. WALLS-1 into the groove in the top of the FOUNDATION, its corner blocks in their beds.
  4. The four PORCHes, each straight down: six pegs under the columns into six holes in the floor. The back of its deck
     glues to the wall.
  5. COURSE down over the pins on WALLS-1, then WALLS-2 over the same pins. A BALCONY on the edge of each porch's
     deck, its word outward (CLERK, SHERIFF, JUDGE, TAXES).
  6. CORNICE-1 over the pins on WALLS-2. CORNICE-2 on it, its blocks hanging against the red band all round.
  7. The four GABLEs, bottom edge in the slots of the cornice, then the ROOF straight down between their backs. A TURRET in
     each round bed on the left of a gable, a PIER in each square bed on the right.
  8. The tower, each stage on the lip of the one below: TOWER-SHAFT down into the well in the roof until it sits on the ledge;
     TOWER-BELT-1; BELL-FRAME on the belt's floor, the BELL's headstock in the
     saddles of its two trestles; BELFRY over them; TOWER-BELT-2;
     CLOCK-STAGE; TOWER-CORNICE-1 and TOWER-CORNICE-2; TOWER-ROOF; the four TOWER-CAPs in the round beds at its corners;
     the EAGLE, its plug in the hole at the top.
  9. The square: the four LAWNs in their beds, the one with the square bed at the front. SETTLERS-STONE there, the FOUNTAIN
     behind, a GUN-BLOCK with its GUN on either side. Two BENCHes to a lawn, in the shallow beds against the wall.
     The eight LAMPs in the holes at the top of the steps, each by its peg.
""", """Peel off the thin feet first (the LAMPs, the BELL and the EAGLE): bend the sheet down along its scored line.
Walls, CORNICE-1, balconies, turrets, piers, roofs, tower stages, steps, lawns and the square print upright; FOUNDATION, COURSE,
CORNICE-2, the PORCHes, both TOWER-BELTs, TOWER-CORNICE-2 and the BELL upside down; gables, dials, dormer and lucarne faces on
their backs. The windows (the Windows_ plates) print face up with supports ON, which stand under their frames only. One
change each: walls, balconies, gables, belfry and clock stage red to buff; COURSE, CORNICE-1, the belts and
TOWER-CORNICE-1 buff to red; the porches buff to granite, their columns; CORNICE-2 slate to buff; turrets and piers red to
slate; the great roof slate to red, its ridge tiles; dials buff to iron, their hands and hours; dormer and lucarne
faces iron to buff; the tower's caps red to gold; lamps iron to buff, their globes.
"""),
    "lockridge": ("LOCKRIDGE & VANE - A CORNER DEPARTMENT STORE", """  1. At the bench: press every window into its wall ring from outside. Glue the seven SHOW pictures on the inside of WALLS-1,
     one behind each big opening, picture outward: trunks, gowns, tea, toys along the front from the round corner;
     cloth, hats, lamps along the side. BOW-3 and BOW-4, the dark curved glass, go inside the round corner of WALLS-3
     and WALLS-4, bars outward.
  2. WALLS-1 into the groove in the PAVEMENT. The round corner: the three DOORs into their flat beds, then DRUM-1 round them.
     IRON-FRONT-1 (four bays) and IRON-SIDE-1 (three bays) flat on the two streets, bottom edge on the pavement.
  3. CANOPY on top of DRUM-1, its inner edge in the groove. COURSE-1 down over the pins on the wall, then WALLS-2 over its
     pins.
  4. BOW-2 round the corner of WALLS-2, bars outward; DRUM-2 over it, the bars showing through its five arches. IRON-FRONT-2
     and IRON-SIDE-2. SIGN-BELT over the pins, then SIGN-FRONT (the long one) and SIGN-SIDE under its shelf.
  5. COURT-ROOF into the ledge at the back of the belt. WALLS-3 over the pins (it stands on the edge of that roof), COURSE-3,
     WALLS-4, CONSOLES, ROOF-SLAB, each over the one below. COURT-PARAPET round the open sides of the court roof.
  6. The skylight: SKYLIGHT-GLASS inside its kerb, SKYLIGHT-RIBS dropped into its slots.
  7. ROOF inside the edge of the slab, PARAPET round it. On the round corner CROWN-DRUM, then CROWN-LEAVES, CROWN-BUD inside
     them and CROWN-MAST on its tip.
  8. The tea room: SOUTH, NORTH, WEST (the door) and EAST on the four sides of TEA-ROOM, then ROOF-1, the one with leaves along
     its edge, on the street side, and ROOF-2 up against it. Stand it in its pocket. STAIR-ROOF on STAIR-HEAD, into
     the other pocket. Five PLANTERs in the round pockets.
  9. Behind: DOCK against the wall, BAY-DOOR on it, DOCK-CANOPY over the door, SIGN-GOODS above; BACK-DOOR by the steps; HATCH
     under the HOIST; SIGN-WALL on the blind wall. CRATES and HAT-BOXES on the dock, CARPETS and CRATE-OF-CLOTH in the yard, four
     PLANTERs on the pavement between the show windows.
""", """Peel off the thin feet first (the two DRUMs, the three BOWs and the CROWN-MAST): bend the sheet down along its scored line.
Walls, belt, parapet, DRUM-2, curved glass, crown leaves, bud, skylight, stair head and yard pieces print upright; DRUM-1,
COURSE-1, COURSE-3, CONSOLES, ROOF-SLAB, CROWN-DRUM, COURT-PARAPET and DOCK-CANOPY upside down; ironwork, show windows, doors,
signs and the tea room's sides on their backs; the hoist on its back too. The windows (the Windows_ plate) print face up
with supports ON, which stand under their frames only. One change each: ironwork, doors and tea room dark iron to
bronze, show windows and signs purple to cream, windows dark iron to cream, canopy purple to bronze, planters
bronze to purple, roof slab cream to bronze, COURSE-3 cream to purple, court roof gray to cream.
"""),
    "donnelly": ("THE DONNELLY TENEMENTS - TWO CITY WALK-UPS OVER SHOPS", """  Two complete houses. Every plate and part is named for its house: Donnelly (maroon) or Brandt (caramel). Build one, or
  build both; the steps are the same for each.
  1. At the bench: press every window and door into its wall ring from outside, and the two shop windows into the notches in
     the front of WALLS-1. The WALL-SIGN boards go into their beds on the blind flank (picture below, words above).
  2. WALLS-1 into the groove in GROUND. CORNICE-shops down over the pins on its corner posts.
  3. ESCAPE-front-2 onto the shop cornice and ESCAPE-rear-2 at the back, their tongues in toward the wall line, the flight of
     steps standing up. Then WALLS-2 down over the pins: its notches close over the tongues and lock both landings.
  4. The same again: COURSE-2, the two ESCAPE-3 landings, WALLS-3; COURSE-3, the two ESCAPE-4 landings, WALLS-4; COURSE-4.
     Touch the top of each flight to the landing above it with a drop of glue.
  5. ROOF onto the ledge and pins inside COURSE-4; PARAPET round it. FRIEZE into its bed; CROWN on the front parapet, its
     brackets down over the frieze; CREST into the slot in the crown, then CREST-BACK behind it, flat to both.
  6. The roof pieces into their sockets. Donnelly: chimneys, BULKHEAD and its lid, SKYLIGHT, the two TANK-piers, TANK-beams,
     TANK-floor, TANK, TANK-roof. Brandt: chimneys, BULKHEAD and its two roof sheets (l, then r), SKYLIGHT, LOFT and its
     roof, WASH-LINE, TOMATOES.
  7. The street: SIGN boards over the shops, the AWNING under its sign, STOOP (Brandt: then the two STOOP-RAILs into their
     slots; Donnelly: DOOR-HOOD over the door), the FLOWERS boxes on the ledges. LADDER-front and LADDER-rear flat against
     the lowest landings' rails; LADDER-roof from the top rear landing to the coping.
  8. FENCE into its groove round the yard, then everything else into the pocket of its own shape.
  9. For the pair: lay the houses side by side, turn them over, and glue the two KEYs into the pockets under the joint.
""", """Print one house at a time: every plate carries its house's name and the two share none. Peel off the thin feet first
(chimneys, ash cans, crates, barrel, water tap, flower boxes): bend the sheet down along its scored line. No part has a
loose rod: each landing prints flat with
its rails and flight standing up on it. Walls, parapet, roof, chimneys and the roof and yard pieces print upright; the string
courses, the crown and the door hood upside down; crests, friezes, signs and ladders on their backs; the awnings face down,
stripes first. Windows (the four Windows_ plates) print face up with supports ON, which stand under their frames only. One
change each: parapets brick to trim, friezes, crests and signs tin to trim, awnings trim to
green or red, flower boxes and tomatoes green to their blooms.
"""),
    "section4": ("SECTION HOUSE No. 4 - TOOL HOUSE AND SPEEDER SHED", """  1. TOOL-FOUNDATION on the layout, the door side toward the track; TOOL-WALLS onto it; the door and windows; TOOL-CORNICE-frieze, then TOOL-CORNICE-crown; TOOL-ROOF; STOVEPIPE down into the hole in the back slope.
  2. SPEEDER-FOUNDATION with its gable end to the speeder's spur; SPEEDER-WALLS onto it; the doors and window; SPEEDER-CORNICE-course, then SPEEDER-CORNICE-crown; SPEEDER-ROOF.
""", """Walls and roofs print upright. Windows and doors print face up with supports under their frames only.
"""),
    "shanty": ("THE CROSSING SHANTY AND OIL HOUSE - WATCHMAN'S SHANTY, OIL HOUSE AND CROSSBUCK", """  1. SHANTY-CRIB by the crossing; SHANTY-WALLS onto it, the door toward the road; its windows and door; SHANTY-CORNICE-course, then SHANTY-CORNICE-crown; SHANTY-ROOF; STOVEPIPE down into its hole.
  2. OIL-FOUNDATION; OIL-WALLS onto it; the door and the two vents; OIL-CORNICE-frieze, then OIL-CORNICE-crown; OIL-ROOF.
  3. CROSSBUCK beside the road, its foot flat on the ground.
""", """Walls and roofs print upright, the crossbuck flat on its back. Windows and doors print face up with supports under their frames only.
"""),
    "kilnridge": ("THE KILN RIDGE TUNNEL PORTALS - DOUBLE-TRACK BRICK PORTALS (PAIR)", """  1. Lay the two tracks first, 51 mm apart. Stand each PORTAL square across them, the keystone up, the arch (112 mm wide, 80 mm to the crown) centred between the tracks.
  2. LINER against the back of each portal, lined up with the arch; it glues by its whole end ring.
  3. WING-L and WING-R against the portal's sides, their angled ends flat on the portal's side faces, the walls stepping down along the approach.
  4. Build the hillside behind and over the linings, up to the cornice and the wing walls' copings. The kit has two of each part, one set for each end of the tunnel.
""", """Every part prints face up, flat on its back, with no supports; the linings stand on end. For stone dressings in a second colour, change filament at 5.0 mm on the portals and wing walls (one change).
"""),
    "millcreek": ("THE MILL CREEK BRIDGE - CONCRETE ABUTMENTS, PIER AND TWO GIRDER SPANS", """  1. Set the two ABUTMENTs facing each other, their breasts 226 mm apart, each backwall top level with the track's subgrade on its bank.
  2. PIER midway, 113 mm from each breast, its cutwaters up and down stream, its top level with the abutments' seats.
  3. SPAN-1 and SPAN-2 onto the bearing pads, each from its abutment's seat to the pier.
  4. Lay the track in its ballast on the decks, level with the approaches.
""", """Abutments, pier and spans print upright (the spans on their bottom flanges), with no supports.
"""),
    "beaverrun": ("THE BEAVER RUN TRESTLE - TIMBER TRESTLE BRIDGE", """  1. Shape the valley so each bent's sill sits at the depth its length gives below the cap line (35, 60, 75, 60 and 35 mm), the bents 50 mm apart; the two BULKHEADs at the banks, 300 mm apart, their caps at the same level.
  2. The BENTs upright in order, square across the line, their caps level.
  3. The SPANs from cap to cap, each resting on half a cap at each end.
  4. Rail on the ties, or flex track on the stringers.
""", """Bents and bulkheads print flat on their faces, the spans upright on their stringers; no supports.
"""),
}

# How each building goes together, in one line: the head of its PRINT_NOTES.txt (after the version).
JOINERY = dict(
    randolph="the portico's columns, railings and entablature in one piece pegged into the floor, the roof's clipped ends seated on the sloping gable tops",
    stauffer="the forebay's floor glued along the whole front wall under the girt, the hex signs seated in pockets",
    porter="the ell porch's posts, railings and frieze in one piece pegged into the floor, the steps fitted to the deck",
    pingree="the portico's columns, entablature and roof in one piece pegged into the floor, the belvedere's eagle printed with its roof",
    alvarado="the balcony's posts, railings and frieze in one piece pegged into the deck, the deck's brackets glued flat to the wall, the rejas carried on the window plugs",
    brenton="the walk, its railing and the upper roof in one piece located on a lip round the break, the dormers seated on blocks inside the lower slopes, the shell hood carried on the doorway",
    ridgely="the carriage passage's vault one piece through the foundation, its arches glued flat on bare wall, the dormers seated on blocks inside the roof",
    ravenhurst="the tower one with the storey shells (its walls rise from the joint inside the house), the four pepperpot turrets standing on flat bases on the tower's deck, the battlements keyed into the decks and the porch roof, the porch's clustered piers, Tudor arches and roof in one piece pegged into the planks",
    carrington="the colossal portico's six Ionic columns, architrave and roof in one piece pegged into the planks, its balustrade keyed into the roof, the curved iron balcony resting on the storey cornice with its railing keyed in, the widow's-walk balustrade keyed into the crest",
    foscari="the corner towers one with the storey shells (their walls rise from the joint inside the house), the loggia's columns, ogee arches and roof in one piece pegged into the planks, its balcony front keyed into the roof, the towers' pinnacles printed with their lead decks, the altana pegged into sockets in the roof deck and its railing keyed into the platform",
    wyndham="the porch's columns, railings and arcade in one piece pegged into the planks round the tower, the porch pediment and balustrade glued by their whole feet, the tower's pent and finial printed with its roof",
    evangeline="both gallery halves one piece each (roof, colonnettes, lace and railings) pegged into the arcade deck, the horseshoe stair one piece fitted to the base, the belvedere on its own walls through the deck, the cisterns on flat bases",
    bellosguardo="the campanile's stages one with the upper storey (its walls rise from the joint inside the house), the loggia's columns, arches and roof in one piece pegged into the planks, its balustrade glued by its whole feet, the pine cone printed on the tower roof",
    chantilly="the round towers one with the storey shells, their cones (epis printed on them) on the towers' lips, the roof notched round the towers, the terrace's parapet keyed into the paving",
    vanderlyn="the colossal portico's columns, entablature and roof in one piece pegged into the floor, the pediment standing on its roof, the roof balustrade keyed into the eave's crown, the dome and its gilt ball on the deck",
    zenobia="two two-tier gallery halves, the upper tier's posts pegged into sockets in the lower one's top, the drum on its own walls through the deck under the onion dome, the tulip finial printed on the dome",
    thornbury="the round tower one with the storey shells, its walls rising from the joint inside the house, the bellcast cone (finial printed on it) on the tower's lip, the porch's cushion columns, Syrian arches and roof in one piece pegged into the planks round the tower, the rock-faced gable standing on the porch roof, the apse's parapet keyed into its deck",
    kenmore="the Gothic skeleton built as its own layer: each buttress glued flat to the brick by its whole back, in notches left in the base and the cornices, the screens keyed into the eave cornice, each pinnacle's socket dropped over a boss in its roof pocket; the porch's clustered shafts, arches, gable and roof in one piece socketed over bosses on the planks; the barn's cupola in a pocket on the ridge",
    sakonnet="the loggia's arcade one with the ground storey, its rock-faced arch rings pushed in like windows; the jettied girt one piece with its soffit; the round bay one with both storey shells, its bell cap on a full ring; the eyebrow lights pushed into the roof; the boulders fused to the base; the back stoop seated flat on a base cut back for it",
    marisol="the light tower one shell of two stages dropped into a pocket at the crossing of the roofs, the iron gallery's lip inside the tower's walls, its railing strips keyed into slots, the lantern's cage dropped over its glass in the deck's socket; the veranda's posts, braces, railings and roof in one piece pegged into the planks",
    fevre="the slope part of the model, the walk-out storey seated in it, the limestone walls standing in their seats along the lot; the parapeted gables and their chimneys one with the upper storey, the copings laid along them; the stair and its landing one piece against the stone storey",
    bethel="three cottages, each with its own siding, lace, railings and side; the porch tops' posts, brackets and roofs in one piece pegged into the planks, the balcony railings keyed into slots in the porch roofs, the middle cottage's upper tier and gable standing on its porch roof",
    piney="both log pens and the breezeway's floor one piece on stone piers in the yard, the loft floor dropped into notches in the pens; each porch's posts, braces, railing and tin roof in one piece pegged into the planks; the covered walk's frame pegged into its deck",
    marigny="the ground storey one shell for both dwellings, the camelback its own storey on the back of it; the great bracketed cornice round the ground storey's top; each gallery's columns, frieze, brackets, balusters and roof in one piece pegged into the planks",
    paloma="the galleries stacked in tiers (terracotta floor, lower posts pegged into it, the balcony deck, the upper posts) under the great roof; the wings' corredors one piece each, pegged into their floors; the garden wall's tiled cap printed with it",
    severn="the five parts each on its own base, the hyphens' and wings' walls and roofs fitted between and against the centre block; the raking cornices glued by their whole backs; the water table printed with each base",
    raquette="the stacked porch and balconies each one piece (frame and deck), pegged into the deck below; the boulder footings and piers; the great log brackets and bargeboard under the front gable glued by whole faces",
    sebago="four buildings on four footings in a row, each roof stopping against the wall it meets; the ell porch's columns, entablature and roof in one piece pegged into the planks; the barn's doors and the woodshed's arch casings glued flat by their whole backs; the cupola in a pocket on the ridge",
    prow="four storey shells and three belts stacked on a wedge plan, the turret one with them; the stone dormers seated in pockets in the slate; the cresting glued by its whole feet along the flat top; the spire on the turret's lip",
    laurel="the site one part with a seat cut for everything standing on it, the water cast to drop into the creek; the wheel in two halves on an axle carried by a pier and a bearing; the flume on its bents; the footbridge one piece",
    thistledown="the roofs cut where their slopes flatten: hollow tops onto flat-soffited eaves that drop over pegs on the wall tops; every window, shutter, timber and cornice in its own crooked seat, so it fits one way; the chimney in five short tenoned lengths; built-in feet to peel off instead of a brim; every garden piece in a pocket in the ground",
    ellery="wall rings stacked on corner pins through every string course; the mill over the water held between the other two; the coverlet strips under a shelf and up round its brackets; the wheel on a six-sided axle that lies in a notch on the pit wall and a hole in the mill; monitor strips between the gables; the bell cast in one with its frame, in two pockets; the footbridge's panels and everything in the yards in a groove or a pocket",
    ingersoll="wall rings stacked on square pins through every cornice; each frieze one ring with the corner posts of the floor below hanging from it; porch and carriage porch each one piece from the roof to the feet of the posts, on square pegs; the kitchen wing and the tower stacks of their own on four pins each; the roof in one piece of slate courses, its gables, bargeboards and chimneys each on a full flat face; the glasshouse one frame of ribs with flat glass behind it; railings in slots, garden in pockets",
    halloran="wall rings stacked on square pins through every cornice; each frieze one ring with the corner boards of the floor below hanging from it; the round corner a carved screen a floor high over a curved dark pane; six porch tiers, each one piece from its posts and railings to the floor above, on square pegs; two stair flights each one flat piece with treads, strings and railings, meeting at one newel; washing lines in notches across the posts; the roof in one piece of slate courses with its gable and dormer; chimneys, loft and garden in pockets",
    lockridge="wall rings stacked on square pins through every course; each street's ironwork one flat plate a floor, glued by its whole back; the show windows flat pictures glued inside; the round corner's bronze in two curved shells over curved glass; the canopy in one piece in a groove; the skylight's ribs a star of walls that drops into slots in the glass; tea room, stair head and planters in pockets in the roof; built-in feet to peel off instead of a brim",
    corrigan="wall rings stacked on square-blocked pins through a band at every floor; every roof an eave board and an iron sheet glued face to face; the loading pockets one piece from their floor to ten thick braced legs in sockets in the base; the incline on two flat lattice frames tied by three tenoned bents, standing in slots; stacks 6 mm deep in sockets under the boiler house roof; conveyors, curbs and sheets on bare beds cut to their shapes; yard pieces in shallow beds; built-in feet to peel off instead of a brim",
    bowdry="wall rings stacked on corner pins through every cornice; each porch one piece from its columns to its deck, on six pegs in the floor; gables in slots in the cornice, turrets and piers in round and square beds beside them; the tower's shaft standing on a ledge deep inside the roof, every stage above it over a lip on the one below; the bell's headstock in the saddles of two solid trestles on a floor that fills the belfry; caps in sockets round the tower's roof, the eagle on a plug; lamps on pegs, lawns, benches and guns in beds; built-in feet to peel off instead of a brim",
    donnelly="each fire escape landing one piece with its rails and the flight above it, on two brackets of the string course, three tongues locked under the wall of the next floor; wall rings stacked on pins through every string course; each crest in a slot in the crown with a buttressed back; frieze, wall signs and shopfronts in shallow beds; fences, stoops and everything in the yards and on the roofs in a groove or a pocket; two hidden keys under the pavement to join the pair",
    halfway="each canopy in one piece with its two thick tapered piers, the feet in sockets under glazed collars, the other end on the belt and glued to the parapet and the tower; the tower's lifts on square lips with long sign panels let in across the joint; pegs on the wall tops and the belt; friezes, pilasters and signs in shallow beds; built-in feet to peel off instead of a brim; everything on the forecourt in a pocket",
    ashgrove="the passage a vaulted liner of its own, printed upside down, the ground storey lowered over it; the stone arch faces flush on its ends; the jettied upper storey on the joist cornice; the bargeboards glued by their whole backs; ridge and hip rolls printed with the tiles",
    tannenbrook="two modules that glue together on a flat face; four storey shells and three belts in the brewhouse, the great arched window tying two of them; each tower on a curb on the roof deck, its slated mansard on the walls' lip, the dormers in flat seats, the vanes in slots; the stepped gable's tongue in a slot in the deck; the stack in five lengths, tenon into socket; the dock, its canopy with the brackets, and the cask stacks one piece each",
    windward="the red waterline in a groove in the ground carries the walls on its lip; the black hull stands round it and holds the planked terrace; each curved storey one part on a lip, its frieze two rings, a blue one cut through and an ivory one behind it; bulwark and deck edge one ring, the silver rails printed flat and standing in slots along their whole length; the round stair tower one part, slid in from the corner last and dropped over its lip",
    dockett="two halves, one either side of the track, each on its own paving with lips; the moulded arch panels slide down grooves in the towers' inner flanks, front and rear, and set the halves apart and square; the tie, one deck over the track, drops over the lips of both; the third floor one part over the whole; the roof deck on a ledge of toothed lips, fire walls let into grooves in it and resting on the parapets, stone copings with a lip along one side",
    calloway="works, office foot and tower foot one part, standing over lips on the base; the red course a single ring over lips on the wall tops, the next bands and the upper floor stacked over lips inside; the saw-tooth roof on two flat end walls and a cross wall, the glass of each tooth dropped into a leaning slot in its gutter, each back resting on the end walls and the gutter behind, a flat cap over both; the office eave and the tower stage lowered over the finished roof; the roof sign on a solid ribbed back with a wide seat let into the office roof",
    harkness="aisles, arcades, office foot and cupola-house foot one part, with the upper walls standing on lips inside it; the aisle roofs dropped onto a ledge along the nave before the clerestory closes over them; the nave roof on five flat trusses in guides; the two gables stone facings glued flat over every joint of the nave's ends; the great arch one iron piece with a groove for each door's hinge edge and a slot in the base for its foot; no floor on the track's way in",
    aurelia="the ground floor one part and everything over it one part, the coloured bands between them threaded on tall lips; the marquee three curved layers that sit on the entry's walls and carry the drum; the shop fronts pushed in like windows with their entries glued behind; the sign tower's shaft one length from the pavement to the crown, in a slot through every stage, the fins glued flat to its flanks; the canopies on tongues in grooves; brick panels and signs in pockets",
)

ZIPNAME = {"villa": "Ashby_Villa", "beaumont": "Beaumont_Queen_Anne", "harcourt": "Harcourt_Second_Empire",
           "millbrook": "Millbrook_Depot", "brendan": "St_Brendans_Church", "harmon": "Harmon_Town_Hall",
           "engine3": "Engine_Company_No3", "lakeshore": "Lakeshore_Freight_House", "pleasant": "Pleasant_Valley_School",
           "thorne": "Thorne_Livery", "mxtower": "MX_Tower", "tank12": "Water_Tank_No12", "greenfield": "Greenfield_Bandstand",
           "blackwater": "Blackwater_Coaling_Tower", "stonehaven": "Stonehaven_Tunnel_Portals",
           "sandhouse": "Blackwater_Sand_House", "enginehouse": "Blackwater_Engine_House", "yardoffice": "Blackwater_Yard_Office", "section4": "Section_House_No4", "shanty": "Crossing_Shanty_Oil_House", "kilnridge": "Kiln_Ridge_Tunnel_Portals", "millcreek": "Mill_Creek_Bridge", "beaverrun": "Beaver_Run_Trestle",
           "bethel": "Bethel_Grove_Cottages", "tannenbrook": "Tannenbrook_Brewery", "aurelia": "Aurelia_Theatre", "harkness": "Harkness_Foundry", "calloway": "Calloway_Machine_Works", "dockett": "Dockett_Terminal_Stores"}

# the scenery and detail packs (hoarch.packs)
ZIPNAME.update({"pallets": "Loaded_Pallets_Pack", "drums": "Oil_Drums_and_Barrels_Pack", "walls": "Retaining_Walls_Pack",
                "clutter": "Industrial_Clutter_Pack", "military": "HO_Military_Defences_Pack", "mow": "Track_Crew_Stock_Pack",
                "modern": "EV_Chargers_and_Solar_Pack", "cemetery": "Old_Cemetery_Pack", "treelot": "Christmas_Tree_Lot_Pack",
                "signs": "Trackside_Signs_Pack", "telpoles": "Telephone_Poles_Pack", "lamps": "Victorian_Street_Lamps_Pack",
                "ironfence": "Wrought_Iron_Fence_Pack"})
# the flatcar loads (hoarch.flatloads, packaged by hoarch.packs)
ZIPNAME.update({"windtower": "Wind_Tower_Section_Load", "nacelle": "Wind_Nacelle_and_Hub_Load", "transformer": "Power_Transformer_Load",
                "linepipe": "Coated_Line_Pipe_Load", "tarps": "Tarped_Flatcar_Loads", "steel": "Steel_Mill_Loads",
                "vessel": "Pressure_Vessel_Load", "propeller": "Ship_Propeller_Load"})
ZIPNAME["halfway"] = "Halfway_Station_and_Cafe"
ZIPNAME["ellery"] = "Ellery_Mills"
ZIPNAME["lockridge"] = "Lockridge_and_Vane"
ZIPNAME["bowdry"] = "Bowdry_County_Courthouse"
ZIPNAME["corrigan"] = "Corrigan_Breaker"
ZIPNAME["halloran"] = "Halloran_Three_Decker"
ZIPNAME["ingersoll"] = "Ingersoll_Mansion"
ZIPNAME["donnelly"] = "Donnelly_Tenements"
from .loadnames import ZIPNAMES as _LOADS2       # the second series (hoarch.flatloads2)
ZIPNAME.update(_LOADS2)


NOTES = {k: (v[0], _rewrap(v[1])) + tuple(v[2:]) for k, v in NOTES.items()}
SHOPS = {k: (v[0], _rewrap(v[1])) + tuple(v[2:]) for k, v in SHOPS.items()}
