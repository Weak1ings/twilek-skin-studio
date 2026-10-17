"""
lekku_styles - the catalogue of lekku poses that ship as hair styles + equippable helmets. Names: frontal (over the shoulders onto the chest; parted = one at each side, centered = over the middle), back (down the back).

Every style is a dict for lekku_pose.make_pose(); both lekku always end up the SAME length (make_pose(match=True) gives the free-hanging one the
length of the posed one). Lengths are measured along the lekku: 53 units = the existing lekku (regular).
"""
import numpy as np
import lekku_pose as LP

REGULAR, LONG, XLONG, SHORT = 1.0, 1.57, 3.0, 0.5      # tail length factors (tail = the part after the rigid base); whole lekku: 53 / 72 / 119 / 37 units


def build(inp):
    """returns {key: dict(title=, desc=, pose=<make_pose kwargs>)}"""
    NECK = LP.neck_ellipse(inp, -9.5, xlim=6.0); C = LP.chain
    ENTRY = [(7.9, -8.2, -1.5), (7.6, -7.2, -4.5)]
    def helix(d0, d1, pitch=3.2, z0=-7.2, grow=0.03, off=2.6): return LP.helix_wrap(inp, d0, d1, z0, pitch, fixed=NECK, off=off, grow=grow)
    def fall(h, x1, z1, front):
        arc = LP.arc_exit(h[-1], h[-2], r=4.5); p = arc[-1]
        if not front: return arc + LP.drape_down(inp, p[0], x1, p[2] - 2.0, z1, front=False, gap=2.4, n=10, y0=p[1], smooth=1.2, bridge=8.0)[1:]       # hangs down behind the neck and then lies close to the back (no floating in the air)
        return arc + LP.drape_down(inp, p[0], x1, p[2] - 2.0, z1, front=front, y0=p[1], n=9)[1:]
    KW = dict(smooth=5.0, soft=12.0)
    SIDE = [(8.2, -8.0, -1.0), (9.2, -5.6, -4.0)]
    FRONT_SH = LP.over_shoulder(inp, [(9.2, -3.0), (9.0, 0.6), (8.2, 3.5)], gap=2.1)
    CENTERED_SH = LP.over_shoulder(inp, [(8.4, -2.6), (6.4, 0.8), (5.2, 3.6)], gap=2.1)                                  # closer to the neck than the parted route: ends up over the middle of the chest
    PATH = {
        "centered": C(SIDE, CENTERED_SH, LP.drape_down(inp, 5.2, 4.4, -14.5, -62.0, front=True, gap=2.2, y0=CENTERED_SH[-1][1], n=14, smooth=1.0), n=7, pull=1.5),       # centered on the chest (frontal, centered)
        "front": C(SIDE, FRONT_SH, LP.drape_down(inp, 7.6, 6.0, -14.5, -62.0, front=True, gap=2.3, y0=FRONT_SH[-1][1], n=10), n=7, pull=1.5),
        "flared": C(SIDE, [(11.0, -8.6, -5.5), (13.2, -9.0, -11.0), (14.2, -9.2, -19.0), (14.2, -9.2, -32.0), (14.2, -9.2, -48.0)], n=6, pull=1.4),      # swings out over the shoulder blade, then hangs STRAIGHT down beside the arm
        "tight": C(SIDE, [(7.8, -9.6, -6.0), (7.4, -10.2, -12.0)], LP.drape_down(inp, 7.4, 7.0, -16.0, -52.0, front=False, gap=2.2, n=10, y0=-10.4, smooth=1.5, bridge=10.0), n=6, pull=1.4),      # close behind the neck, then lying on the back
        "back": C([(8.3, -9.4, -3.0), (8.8, -10.6, -8.5)], LP.drape_down(inp, 8.6, 7.0, -16.0, -112.0, front=False, gap=2.4, n=24, y0=-10.8, smooth=2.5, bridge=14.0), n=6, pull=1.4),      # down behind the shoulders, then following the back / hips (smoothed) so it does not float
    }
    PATH["hang"] = PATH["back"]
    def classic(name, k): return dict(right=PATH[name], left="mirror", end_z_left=("scale", k), end_z_right=("scale", k), **KW)
    HS_B = helix(-40, 250)
    W_SGL_BACK = C(ENTRY, HS_B, fall(HS_B, 1.0, -28.0, False)[1:], n=6, pull=1.4)
    def wrap(w, mirrored=False):                                                                 # the other lekku hangs down the back (like the Back styles) and gets the same length
        return dict(left=w, right=PATH["back"], end_z_left=("hang", 0.0), end_z_right=None, **KW) if mirrored else dict(right=w, left=PATH["back"], end_z_right=("hang", 0.0), end_z_left=None, **KW)
    S = {}
    FR, BK, BR = PATH["front"], PATH["back"], PATH["centered"]
    def asym(r, l, kr, kl_=None): return dict(right=r, left=l, end_z_right=("scale", kr), end_z_left=("scale", kl_ or kr), **KW)
    def lowered(w, dz): return [(x, y, z + dz) for x, y, z in w]
    TIE_R = [(7.0, -8.9, -4.5), (5.4, -8.9, -7.0), (3.0, -8.6, -8.6), (0.0, -8.2, -9.6), (-3.0, -8.4, -11.4), (-4.8, -9.2, -14.5)]       # right lekku: a long gentle S close behind the neck (surface there is only y -4.7..-6) to the left side of the back
    TIE_DY = lambda x: -3.7 * float(np.exp(-(x / 3.2) ** 2))                                                                              # the second lekku passes OUTSIDE the first around the crossing only (2 tube radii + margin), smoothly, everywhere else it follows the same route
    TIE_PATH = lambda dy=False: C(ENTRY, [(x, y + (TIE_DY(x) if dy else 0.0), z) for (x, y, z) in TIE_R], LP.drape_down(inp, -4.8, -4.4, -16.0, -112.0, front=False, gap=2.4, n=22, y0=-9.4, smooth=2.5, bridge=10.0)[1:], n=6, pull=1.4)
    HB_R, HB_L = helix(-40, 290), helix(-40, 290, z0=-7.2 - 3.0, off=6.6)                                                           # two windings: the second one lies over the first (larger radius), so the lekku pass each other without touching
    WB_R = C(ENTRY, HB_R, fall(HB_R, 3.5, -28.0, False)[1:], n=6, pull=1.4); WB_L = C(ENTRY, HB_L, fall(HB_L, 3.5, -34.0, False)[1:], n=6, pull=1.4)
    def put(key, title, desc, pose, **kw): S[key] = dict(title=title, desc=desc, pose=pose, **kw)
    # --- frontal (both lekku over the shoulders onto the chest)
    for k, nm, f in ((SHORT, "Short", "ends at the collarbone"), (REGULAR, "Regular", "ends at the upper chest"), (LONG, "Long", "reaches the waist")):
        put("FrontalParted" + nm, "Frontal, Parted (%s)" % nm, "Both lekku pass over the shoulders and rest against the chest, one at each side; %s." % f, dict(classic("front", k), margin=0.6), body=True)
        put("FrontalCentered" + nm, "Frontal, Centered (%s)" % nm, "Both lekku pass over the shoulders and rest against the centre of the chest; %s." % f, dict(classic("centered", k), margin=0.6), body=True)
    # --- back (hanging down the back) and the other straight hangs
    for k, nm in ((REGULAR, "Regular"), (LONG, "Long"), (XLONG, "Extra Long")):
        put("Back" + nm.replace(" ", ""), "Back (%s)" % nm, "Both lekku hang down the back and follow its contour; %s length." % nm.lower(), classic("back", k))
    for k, nm in ((SHORT, "Short"), (REGULAR, "Regular"), (LONG, "Long")):
        put("Tight" + nm, "Tight (%s)" % nm, "Both lekku hang close behind the neck and lie against the back; %s length." % nm.lower(), classic("tight", k))
    for k, nm in ((REGULAR, "Regular"), (LONG, "Long")):
        put("Flared" + nm, "Flared (%s)" % nm, "Both lekku swing out over the shoulder blades and then hang straight down beside the arms; %s length." % nm.lower(), classic("flared", k))
    # --- one frontal, one back
    for tag, path, what in (("Parted", FR, "rests against the chest at the side"), ("Centered", BR, "rests against the centre of the chest")):
        for k, nm in ((REGULAR, "Regular"), (LONG, "Long")):
            put("Frontal%sBack%s" % (tag, nm), "Frontal, %s + Back (%s)" % (tag, nm), "The right lekku passes over the shoulder and %s; the left lekku hangs down the back. %s length." % (what, nm), dict(asym(path, BK, k), margin=0.6), body=True)
            put("Frontal%sBack%sMirror" % (tag, nm), "Frontal, %s + Back (%s, Mirrored)" % (tag, nm), "The left lekku passes over the shoulder and %s; the right lekku hangs down the back. %s length." % (what, nm), dict(asym(BK, path, k), margin=0.6), body=True)
    # --- neck wraps
    put("NeckWrapBack", "Neck Wrap, Back", "The right lekku winds once around the neck and its end hangs down the back; the left lekku hangs down the back to the same length.", wrap(W_SGL_BACK), wraps=(1,), body=True)
    put("NeckWrapBackMirror", "Neck Wrap, Back (Mirrored)", "The left lekku winds once around the neck and its end hangs down the back; the right lekku hangs down the back to the same length.", wrap(W_SGL_BACK, True), wraps=(-1,), body=True)
    put("NeckWrapFrontal", "Neck Wrap + Frontal", "The right lekku winds once around the neck and its end hangs down the back; the left lekku passes over the shoulder and rests against the chest.", dict(right=W_SGL_BACK, left=FR, end_z_right=("hang", 0.0), end_z_left=None, margin=1.0, **KW), wraps=(1,), body=True)
    put("NeckWrapFrontalMirror", "Neck Wrap + Frontal (Mirrored)", "The left lekku winds once around the neck and its end hangs down the back; the right lekku passes over the shoulder and rests against the chest.", dict(left=W_SGL_BACK, right=FR, end_z_left=("hang", 0.0), end_z_right=None, margin=1.0, **KW), wraps=(-1,), body=True)
    put("NeckWrapBoth", "Neck Wrap, Both", "Both lekku wind once around the neck, one below the other, and their ends hang down the back.", dict(right=WB_R, left=WB_L, end_z_right=("hang", 0.0), end_z_left=("hang", 0.0), margin=0.3, **KW), wraps=(1, -1), body=True, tight=True)
    put("NeckTie", "Neck Tie", "Both lekku cross behind the neck, as if tied, and their ends hang down the back. Long.", dict(right=TIE_PATH(), left=TIE_PATH(True), end_z_right=("scale", LONG), end_z_left=("scale", LONG), margin=1.0, inner=1, **KW), pin="cross", body=True, tight=True)
    S["__hang"] = lambda k, name="back": classic(name, k)                                       # the plain straight-down lekku (physics set); not a catalogue entry
    return S
