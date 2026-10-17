# Twi'lek Skin Studio

The skin tool of **Twi'lek Race 2.0** (Skyrim Special Edition): it fits the Twi'lek head and lekku to any skin set. It builds the head textures with the hairline
shading, removes the human ear from the female maps, and matches the lekku color to the skin, with a live 3D preview.

The Studio is installed with the mod (installer option "Skin Studio", `<mod>/tools/Twilek Skin Studio`) and reads the mod's own lekku meshes, lekku color and
normal maps and installed heads from there.

## Layout

| Path | What |
| --- | --- |
| `skin_studio/` | the program: `studio_app.py` (window + 3D view), `studio_core.py` (engine), `studio_cli.py` (command line), `studio_gl.py` (OpenGL preview), `studio_match.py`, `studio_transition.py`, `studio_ear.py`, `modlist.py` (Mod Organizer 2); `_*.py` are development tests |
| `twilek_face_tool/` | shared modules: head maps and ear work (`twilek_skin_match.py`, `twilek_face_tool.py`, `twilek_ear_detect.py`, `make_hd_head.py`), lekku layout and textures (`lekku_uv.py`, `lekku_detail.py`, `lekku_color.py`, `lekku_tex.py`), BSA reading; `data/lekku_layout_v7_*.json` = the lekku texture layout; `pynlib/` = PyNifly (vendored) |
| `build_studio_exe.py` | packages `TwilekSkinStudio.exe` with PyInstaller (needs `_studio_build/venv` with numpy, scipy, Pillow, PySide6, pyinstaller) |
| `studio_readme.py`, `make_skin_kit.py`, `zip_studio.py` | the README, the image-editor layers and the zip of the packaged Studio |

## Running from source

```
pip install numpy scipy pillow PySide6
set TWILEK_MOD=<path to an installed Twi'lek Race 2.0>
python skin_studio/studio_app.py
```

`TWILEK_MOD` stands in for the install the packaged program sits in.

## Notes

This repository tracks only the Studio part of the project's `tools/` folder (whitelist in `.gitignore`). PyNifly is by BadDog (Bad-Dog-Skyrim/PyNifly); check its licence before publishing this repository.
