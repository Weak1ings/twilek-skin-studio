"""studio_readme - the README that ships inside the packaged Twi'lek Skin Studio folder."""

TEXT = """Twi'lek Skin Studio
===================

A program that fits the Twi'lek head and lekku to YOUR skin set (female and male): it builds head textures with the hairline shading, removes the human ear from the female maps, and matches the lekku color to
your skin. It needs Twi'lek Race 2.0 installed and reads that mod's lekku meshes and textures (nothing is duplicated).

REQUIREMENTS
  * Windows 10 or 11, 64 bit.
  * Twi'lek Race 2.0, installed: the Studio uses its lekku meshes, lekku color + normal maps and the head the lekku were matched to.
  * Install the Studio like a mod: Mod Organizer 2 or Vortex (it becomes <mod>/tools/Twilek Skin Studio), or without a mod manager into the game's Data folder
    (Data/tools/Twilek Skin Studio). Run it from there: the Auto button finds the mod manager (or the game) from the program's own folder.
  * Skyrim Special Edition / Anniversary Edition. The vanilla head meshes are read once from YOUR "Skyrim - Meshes0.bsa" (they are Bethesda's files and cannot be shipped).
  * Your own skin textures: the head maps of the skin set you use (femalehead.dds + _msn + _s + _sk, and/or malehead.dds + _msn + _s + _sk).
  * Mod Organizer 2, Vortex, or no mod manager: the Auto button reads the head maps that win in the load order shown in the "Load order" bar above it.
    Head maps that no mod supplies as loose files are read from the game's own archives (Skyrim - Textures*.bsa), as the game does: without a skin mod,
    the vanilla skin.
    The bar starts with the setup the Studio is installed in and lists every Mod Organizer 2 instance, Vortex staging folder and game folder found on this PC,
    with the Mod Organizer 2 profile below it. Choose another one there, or add one that was not found with "Add…". The line under the bar shows what Auto reads
    and where the output goes.
      Mod Organizer 2: the profile's mod order (by default the profile selected in MO2); the output goes into the mod 'Twi'lek Skin Studio Output'.
      Vortex: the deployed game files; the output goes into the mod 'Twi'lek Skin Studio Output' in Vortex's staging folder.
      No mod manager (the mod copied into the game's Data folder): the output replaces the Twi'lek Race 2.0 textures in place (the originals are kept in work/originals).
    The output mod: install the separate download 'Twi'lek Skin Studio Output' (an empty mod) once with your mod manager. The Studio finds it by the file
    'Twilek Skin Studio Output.txt' inside it and writes into it, so the mod manager already knows the mod (Vortex: Deploy is enough). Without it, the Studio
    creates a new folder 'Twilek Skin Studio Output' itself, which Vortex lists only after a restart.
    Anything else: point the program at the folders by hand.
  * Optional: High Poly Head (the HD head option).
  * Not required: Python, any Python package, texconv (texconv.exe is included in bin/), PyNifly (included).

START
  Run  TwilekSkinStudio.exe  (in this folder). To write the textures straight into an installed mod (replacing its files), start it with  --overwrite "<mod folder>"  (for example from a shortcut:
  TwilekSkinStudio.exe --overwrite "E:/Modlists/JOJ/mods/Twi'lek Race 2.0"); the command-line twin takes the same option: studio_cli.py build --male <folder> --overwrite <mod folder>. Keep the folder where it is: the program only stores files in work/ (its settings, the vanilla heads it read from your BSA, hand-painted ear masks) and in the
  output folder you choose. Nothing is written to the registry, AppData or the temp folder.

HOW TO USE
  1. Press the blue AUTO button. It finds, the way the game would, the female and male head textures that WIN in your load order, the Twi'lek meshes, the Skyrim Data folder (to read the vanilla heads), and sets the
     output folder to a new mod "Twilek Skin Studio Output" in your mods folder. Then it loads both heads. (By hand: Female / Male tabs, choose the folder with the skin set's head maps, Settings for the reference files.)
  2. Look at the hairline in the 3D view (Hairline 3/4, Back, Crown; turn the light). Adjust the seam shading (radius / strength) and the lekku color (gains, saturation, brightness): the view updates live.
     The game lights colors non-linearly (about gain^2.4), so 5% is clearly visible. Double-click a slider to reset it.
     "Transition" carries the head's own color variation (a darker temple, blush ...) onto the base of the lekku so the hairline has no step; "reach" is how far down the lekku it fades out (up to 60 units),
     "detail" adds the head's fine detail near the hairline, and "Skin grain" lays the head's pore pattern over the whole lekku so it is not a flat color. "Paint ear" lets you mark the human ear by hand
     on the 3D head. If a match that is right on the top of the head is off at the sides: raise Transition to 1 and reach to 25-40.
     The lekku colour is built at 8K (8192 x 8192) like the mod's own; Settings offers 4K for less video memory.
     "Lekku style" (female and male): picks the style the 3D view shows and whose shape the head normals are blended toward. The textures are the same for every style.
     "Save project..." / "Load project..." store and restore all settings (folders, sliders, options) as a .json file; the program also remembers the last settings by itself when it is closed.
     "Auto match the lekku to the head" (top of the Lekku color group) does most of this for you: it takes pairs of points along the whole hairline (the lekku just inside it, the head just below it), compares
     the two textures, and sets the three gains so they agree. Tick "Advanced" to also set Transition, reach, smooth, detail and Skin grain to a natural-looking starting point. "Undo auto match" goes back;
     "Reset sliders to defaults" puts every slider of the tab back to the program's default. After Auto match, build and check in the game; "Match by points" with a screenshot refines the final tone.
     The preview is computed in the background: the sliders stay smooth while you drag, and a small wheel next to the view options spins until the preview shows your current settings.
     Every number box can be typed into (Enter to apply); Transition, detail and Skin grain accept more than the slider shows (up to 5, 5 and 4).
     "smooth" blurs the head color over the lekku surface: the head texture has borders (hair / skin, shaded zones, UV islands) and without it each border shows as a line on the lekku. Raise it if you see a
     line or a patch edge; lower it to follow the head more closely.
     The lekku start from the mod's own lekku color (matched to the head installed with the mod) and always get THIS head's skin detail and the mod's fold shading, the same way the mod's
     textures are made: the 3D view shows the lekku as the game will (with the mod's lekku normal map). "detail" and "Skin grain" add more of the head near the hairline / over the lekku.
  3. Build textures: writes <output>/textures/Twilek/ (femalehead*, FemaleLekku, malehead*, MaleLekku ...). In Mod Organizer 2 refresh and enable the output mod BELOW the Twi'lek mod
     (lower in the list = higher priority) so its textures win. In Vortex press Deploy (with the 'Twi'lek Skin Studio Output' mod installed; otherwise restart Vortex
     first and enable the new mod), and let it load AFTER Twi'lek Race 2.0 when Vortex asks about the conflict. Without a mod manager the textures are already in place.
  4. Check the color in the game. Take a screenshot across the hairline, then press "Match by points...": open (or paste) the screenshot, click a SKIN point and the LEKKU point right next to it
     (2-3 pairs along the hairline) and Apply. The colors around each point are averaged (pores and shadows are trimmed) and the lekku color is corrected. Build, screenshot again, repeat once.
     "Use the 3D view" does the same on the preview (a rough match before you go into the game; the game's light, ENB and eye adaptation change the screenshot colors).

LEKKU MARKINGS (for the 'Lekku markings' option of Twi'lek Race 2.0)
  "Lekku markings..." (next to the view options) opens a window that makes marking patterns for the three marking layers, without a painting program.
  The marking is shown live on a lekku style (female or male, static or physics; the head too when that skin set is loaded). One marking file fits every
  style of both sexes; a physics style uses the same layout as the static style it was made from, so a marking sits in the same place on both. The first
  time a style is opened it is laid out (up to a minute for a physics style); it is remembered in work/markings_cache.
  * Regions: "+ Lekku band" is a band along the lekku: press Pick next to From and click on the lekku where it starts, then Pick next to To (or tick "to the
    tip"). "Around" makes it go all the way round, only over the outer (visible) side, only the inner side, or a stripe. "+ Scalp" covers the scalp from the
    lekku roots up. Every region: both lekku (mirrored), the left or the right one; a fill (solid, speckles, rings, lines); a soft or wavy edge; a strength;
    Add or Cut (a Cut removes what the regions above it painted). "Quick start" adds ready-made regions (also "Creases": the lekku's wrinkles as a fill, with their own controls - a crease look to start from, then density, irregular spacing, width, depth, how far round they wrap, how softly their ends fade, rotation round the lekku and its spread, tilt, waviness, variation and relief; "Variation" and "same on both lekku" give other random creases; limit them to a band or the outer side with the region's settings) (painted tips, bands, freckles, two-tone ...).
  * Brush: paint or erase directly on the 3D lekku with the tools on the right (pencil, eraser, line, arc, fill; undo / redo); right drag turns the view,
    middle drag moves it. 'Paint both sides' mirrors each stroke onto the other lekku; Left -> Right / Right -> Left copies a whole side.
  * Picture: a picture painted in another program (PNG, DDS, TGA, JPG; 2048 x 8192 or 1024 x 4096, the markings layout: left half = the left lekku, the scalp on top) is
    used as the starting shape: its alpha, or its brightness when it has none (white = marking). Existing marking .dds files open the same way.
    "Save painting guide..." writes the layout of the shown style as a picture to paint over.
  * Export: choose the mod folder (the output folder by default), a pack name, a marking name and the size: 2048 x 8192 (the default, the starter markings'
    size), 4096 x 16384 (the sharpest), 1024 x 4096 or 512 x 2048. Every size fits the same lekku meshes. It writes
    textures/Actors/Character/Overlays/Twilek Lekku/<pack>/<marking>.dds and the _Dark / _Light brightness versions the game needs for dark and light colours.
    Enable that folder as a mod after Twi'lek Race 2.0: the marking is in RaceMenu's Lekku Layer pattern sliders as '<pack>: <marking>'.
  * "Save design..." keeps the regions, the brush and the picture (.json + .png) to change later.
  The colour in the window is a preview only: in game the colour, opacity and glow are picked in RaceMenu (face paint 'Lekku Layer 1-3').

RACEMENU PRESET ON THE VIEW
  "RaceMenu preset..." > Load preset... shows a RaceMenu preset (.jslot, SKSE/Plugins/CharGen/Presets) on the 3D view: its skin tone, its face tints (makeup,
  blush, lips, warpaint), its face paint overlays and its lekku markings, computed the way the game's shaders do. Its files are read from the load order
  the preset belongs to (the Mod Organizer 2 instance, Vortex staging or Data folder it is in; otherwise the one chosen at the top left): loose files first,
  then the BSA archives. "Preset layers (on / off)..." lists every face layer with its colour and amount: untick one to see the face without it; layers
  whose picture is not installed are greyed out.
  In the Lekku markings window the preset's three marking layers are shown with the new marking: on top of them, or replacing one layer (then in that
  layer's colour and opacity), so a marking can be made to match the face. "Remove preset" goes back to the plain view (and the Skin tint).

  Blender kit (Blender kit/ in this folder): Lekku Markings Kit.blend has seven lekku styles (female and male, short to extra long) that all show one picture,
  Lekku Marking.png. Paint white on it in Blender's Texture Paint (X symmetry paints both lekku), save the picture (Image > Save), then Import picture in the
  Lekku markings window and Export. Its README has the steps.
  Command line: studio_markings.py convert <picture> --out <mod folder> --pack <pack> [--name <marking>] makes the three files from a picture.

WITHOUT THE PROGRAM: resources/layers/ (female only)
  Transparent PNGs in the UV layout of the head textures (4096 for a 4096 diffuse, 2048 for 2048 maps; scale to your map size).
  * ear_zone_mask_*.png          grayscale mask of the vanilla ear area (feathered): repaint it from the surrounding skin in femalehead.dds, _s and _sk (content-aware fill / clone from cheek and temple).
  * geometry_msn_overlay_*.png   RGBA model-space normal patch (RGB = normal, A = where it applies): place it above femalehead_msn.dds in one layer (normal blend, 100%), flatten, save as BC7.
  * The lekku color: start from the mod's Textures/Twilek/FemaleLekku.dds (it matches the mod's Textures/Twilek/femalehead.dds). Multiply it per channel by
                                 gain = face mean color of YOUR head diffuse / face mean color of the mod's femalehead.dds
                                 where "face mean color" is the average RGB of the central face area (25-80% height, 25-75% width). Keep its alpha, save as FemaleLekku.dds (BC7).
                                 The male: MaleLekku.dds and malehead.dds.

LICENCE
  The Twi'lek Skin Studio is free software under the GNU General Public License v3 (LICENSE.txt), because it is built with PyNifly (GPL v3).
  Its complete source code is in source/Twilek Skin Studio - source code.zip. Third-party components and their licences: THIRD-PARTY-NOTICES.txt.

FILES IN THIS FOLDER
  TwilekSkinStudio.exe, _internal/   the program (Python, numpy, scipy, Pillow, PySide6 and PyNifly are inside)
  LICENSE.txt, THIRD-PARTY-NOTICES.txt, source/   the licence, the third-party notices and the program's source code
  data/                              the original Twi'lek head (before the ear reshape; the program reshapes it) and the lekku layout
  bin/texconv.exe                    Microsoft DirectXTex texconv (MIT licence, see bin/texconv - LICENSE.txt)
  resources/layers/                  the layers above
  Blender kit/                       the lekku markings kit for Blender (see LEKKU MARKINGS)
  work/                              the program's own storage (safe to delete; it is rebuilt)
"""
