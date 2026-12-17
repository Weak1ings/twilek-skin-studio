# Twi'lek Skin Studio

The skin tool of **Twi'lek Race 2.0** (Skyrim Special Edition): it fits the Twi'lek head and lekku to any skin set. It builds the head textures with the hairline
shading, removes the human ear from the female maps, and matches the lekku color to the skin, with a live 3D preview. Since 1.1.0 it also designs
**lekku markings** for the mod's three marking layers: regions (bands, rings, stripes, speckles, creases with their own relief), a brush or an imported
picture on the 3D lekku, exported as a marking pack, with a RaceMenu preset's skin tone, face paint and markings shown for matching.

The Studio is a separate download that requires Twi'lek Race 2.0. It is installed like a mod (`<mod>/tools/Twilek Skin Studio`) with Mod Organizer 2 or
Vortex, or into the game's Data folder without a mod manager, and reads the Twi'lek mod's own lekku meshes, lekku color and normal maps and installed heads.

## Screenshots

![The main window after Auto match: the female head and lekku at the hairline, with the matching result reported under the button](docs/images/studio-female-hairline.jpg)

![Match by points: pairs of skin and lekku points picked in the lit 3D view, and the correction they give for the gain sliders](docs/images/studio-match-by-points.jpg)

![The male tab: a male skin set with the Male Back Regular lekku](docs/images/studio-male-back.jpg)

### Lekku markings

![The Lekku markings window: regions, the picture import and export on the left, the 3D lekku in the middle, the painting tools on the right](docs/images/markings-window.jpg)

![A RaceMenu preset shown for matching: its skin tone, face paint and lekku markings, with a new right-sided marking made of bands, cuts and speckles drawn on top](docs/images/markings-preset.jpg)

![Hand painting with the 3D brush, close up on the scalp: a small hard brush for fine lines, exported at 4096 x 16384](docs/images/markings-brush.jpg)

![The same hand-painted marking in game, coloured with the 'Lekku Layer' face paint](docs/images/markings-in-game.jpg)

## Layout

| Path | What |
| --- | --- |
| `skin_studio/` | the program: `studio_app.py` (window + 3D view), `studio_core.py` (engine), `studio_cli.py` (command line), `studio_gl.py` (OpenGL preview), `studio_match.py`, `studio_transition.py`, `studio_ear.py`, `modlist.py` (Mod Organizer 2, Vortex, game folder), `studio_markings.py` + `studio_markings_ui.py` (lekku markings designer), `studio_preset.py` + `studio_preset_ui.py` (RaceMenu preset view); `blender/` = the Blender markings kit script; `_*.py` are development tests |
| `twilek_face_tool/` | shared modules: head maps and ear work (`twilek_skin_match.py`, `twilek_face_tool.py`, `twilek_ear_detect.py`, `make_hd_head.py`), lekku layout and textures (`lekku_uv.py`, `lekku_detail.py`, `lekku_color.py`, `lekku_tex.py`), the markings layout and creases (`lekku_markings.py`, `lekku_creases.py`, `data/markings_scalp_*.json`), BSA reading; `data/lekku_layout_v9_*.json` = the lekku texture layout (v7 kept for reference); `pynlib/` = PyNifly (vendored) |
| `build_studio_exe.py` | packages `TwilekSkinStudio.exe` with PyInstaller (see "Building the program" below) |
| `studio_readme.py`, `make_skin_kit.py`, `make_markings_kit.py`, `zip_studio.py`, `zip_studio_output.py` | the README, the image-editor layers, the Blender markings kit, the zip of the packaged Studio and the empty "Twi'lek Skin Studio Output" mod |
| `data/studio_fallback/` | the lekku colour references for an install without skin textures (frozen: see `ANCHOR.txt`) |
| `third_party/` | the source code of the bundled `NiflyDLL.dll`: PyNifly 29.1.0's NiflyDLL project and the nifly library it compiles in (both unmodified, GPL-3.0; see each folder's `SOURCE.txt`) |
| `docs/images/` | the screenshots above |

## Running from source

```
pip install numpy scipy pillow PySide6
set TWILEK_MOD=<path to an installed Twi'lek Race 2.0>
python skin_studio/studio_app.py
```

`TWILEK_MOD` stands in for the install the packaged program sits in.

## Building the program

The release (`TwilekSkinStudio.exe` with Python and every library inside) is built with PyInstaller on Windows 10/11, 64 bit. Requirements: Python 3.13
(the release uses 3.13.12) and Git (the build writes the source-code zip from `git ls-files`).

1. Clone the repository and open a command prompt in it:
   ```
   git clone https://github.com/Weak1ings/twilek-skin-studio.git
   cd twilek-skin-studio
   ```
2. Create the build environment `_studio_build\venv` in the repository folder and install the libraries (the release uses PySide6 6.12, numpy 2.5,
   scipy 1.18, Pillow 12.3 and PyInstaller 6.22):
   ```
   py -3.13 -m venv _studio_build\venv
   _studio_build\venv\Scripts\python -m pip install numpy scipy pillow PySide6 pyinstaller
   ```
3. Download the released Skin Studio (`Twi'lek Skin Studio - <version>.zip`) and extract it to a folder outside the repository. Its
   `tools\Twilek Skin Studio` folder supplies the three files the repository does not carry: the original Twi'lek head mesh (`data\Twi'lekFHead.nif`),
   the image-editor layers (`resources\layers`) and `bin\texconv.exe` (Microsoft DirectXTex, MIT licence).
4. Build with the environment's Python:
   ```
   _studio_build\venv\Scripts\python build_studio_exe.py --assets "<extracted release>\tools\Twilek Skin Studio"
   ```
   A different `texconv.exe` can be given with `--texconv <path>` or the `TEXCONV` environment variable.

The result is the folder `Twilek Skin Studio\` in the repository: `TwilekSkinStudio.exe`, `_internal\`, `data\` (the head, the lekku layout and the
fallback references), `bin\`, `resources\`, `source\`, the licence files and the README. The build ends with the program's self-test
(`TwilekSkinStudio.exe --selftest`, written to `work\selftest.txt`); "selftest exit code 0" means it passed. `python zip_studio.py` then packages the folder
as the installable download, and `python zip_studio_output.py` makes the empty output mod (both zips are written next to the repository folder;
an output path can be given as the first argument).

Without `--assets`, the script makes the head, the layers and texconv from the project folders around this repository (the author's setup).

## Licence

GNU General Public License v3.0 (see `LICENSE`). The Studio uses PyNifly (BadDogSkyrim, GPL-3.0), vendored unmodified in `twilek_face_tool/pynlib`
(PyNifly 29.1.0, its Python package `pyn` and `NiflyDLL.dll`; the DLL's source is in `third_party/PyNifly-29.1.0` and `third_party/nifly`). The packaged program also bundles Python, numpy, scipy, Pillow, PySide6 (LGPL-3.0)
and texconv (MIT): see `THIRD-PARTY-NOTICES.txt`. Every packaged Studio carries `LICENSE.txt`, the notices and its source code
(`source/Twilek Skin Studio - source code.zip`, made by `build_studio_exe.py`).

## Notes

This repository tracks only the Studio part of the project's `tools/` folder (whitelist in `.gitignore`).
