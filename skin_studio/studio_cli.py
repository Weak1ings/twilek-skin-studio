#!/usr/bin/env python3
"""
studio_cli - command-line front end of the Twi'lek Skin Studio (the window is studio_app.py).

  python studio_cli.py build --female "<folder with femalehead.dds ...>" --male "<folder with malehead.dds ...>" --out <mod folder>
         [--female-hd] [--no-ear-detect] [--gain-mult-f R G B] [--gain-mult-m R G B] [--sat-f S] [--bri-f B] [--sat-m S] [--bri-m B]
         [--blend-radius R] [--blend-strength S] [--config studio.json] [--save-config studio.json]

Writes  <out>/textures/Twilek/{femalehead*, FemaleLekku, malehead*, MaleLekku}.dds  - copy that folder over the mod's Textures/Twilek (or install it as its own mod below the Twi'lek mod).
Either --female or --male can be left out. Needs numpy, scipy, Pillow and texconv (set 'texconv' in the config or pass --texconv).
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import studio_core as C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True); b = sub.add_parser("build")
    b.add_argument("--female"); b.add_argument("--male"); b.add_argument("--out"); b.add_argument("--overwrite", help="write the textures straight into this mod folder (<mod>/textures/Twilek, existing files are replaced); same as --out"); b.add_argument("--config"); b.add_argument("--save-config"); b.add_argument("--texconv")
    b.add_argument("--female-hd", action="store_true"); b.add_argument("--no-ear-detect", action="store_true"); b.add_argument("--male-shell")
    for k in ("f", "m"):
        b.add_argument("--gain-mult-" + k, type=float, nargs=3); b.add_argument("--sat-" + k, type=float); b.add_argument("--bri-" + k, type=float)
    b.add_argument("--blend-radius", type=float); b.add_argument("--blend-strength", type=float); b.add_argument("--no-blend", action="store_true")
    a = ap.parse_args(); cfg = C.load_cfg(a.config)
    if a.texconv: cfg["texconv"] = a.texconv
    a.out = a.overwrite or a.out
    if not a.out: ap.error("--out <folder> or --overwrite <mod folder> is required")
    cfg["out_dir"] = os.path.abspath(a.out)
    for sex, folder, k in (("female", a.female, "f"), ("male", a.male, "m")):
        c = cfg[sex]; c["enabled"] = bool(folder) if (a.female or a.male) else c["enabled"]
        if folder: c["head_dir"] = os.path.abspath(folder)
        if getattr(a, "gain_mult_" + k): c["gain_mult"] = getattr(a, "gain_mult_" + k)
        if getattr(a, "sat_" + k) is not None: c["saturation"] = getattr(a, "sat_" + k)
        if getattr(a, "bri_" + k) is not None: c["brightness"] = getattr(a, "bri_" + k)
        if a.blend_radius is not None: c["blend_radius"] = a.blend_radius
        if a.blend_strength is not None: c["blend_strength"] = a.blend_strength
        if a.no_blend: c["blend"] = False
    if a.female_hd: cfg["female"]["hd"] = True
    if a.no_ear_detect: cfg["female"]["ear_detect"] = False
    if a.male_shell: cfg["male"]["shell"] = a.male_shell
    if a.save_config: C.save_cfg(cfg, a.save_config)
    S = C.Session(cfg); t = time.time()
    for sex in ("female", "male"):
        if not cfg[sex]["enabled"] or not cfg[sex]["head_dir"]: continue
        print("== %s ==" % sex); S.prepare(sex); S.write(sex, a.out); print("   %.0f s" % (time.time() - t))
    sec = round(time.time() - t); print("done ->", os.path.join(a.out, "textures", "Twilek"), " (built in %s)" % ("%d min %02d s" % divmod(sec, 60) if sec >= 60 else "%d s" % sec))


if __name__ == "__main__":
    main()
