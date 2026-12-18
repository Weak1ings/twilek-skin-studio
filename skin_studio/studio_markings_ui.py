"""
studio_markings_ui - the Skin Studio's 'Lekku markings' window (2026-11-12): make a lekku marking for the Lekku Markings option of Twi'lek Race 2.0 without a
painting program. The marking is built from REGIONS set up on the 3D lekku (click where a band starts and ends), a brush, and/or a picture painted elsewhere
(PNG / DDS: the converter), shown live on the chosen style, and exported into a marking pack (mid grey + _Dark + _Light). The engine is studio_markings.
"""
import copy, math, os
import numpy as np
import threading
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider,
                               QSpinBox, QSplitter, QToolButton, QVBoxLayout, QWidget)

import studio_core as C
import studio_gl as G
import studio_markings as MK
import studio_preset as P
import lekku_creases as LCR
CREASE_KEYS = tuple(c[0] for c in LCR.CONTROLS)

TITLE = "Lekku markings"
PREVIEW = (MK.TEX_W // 2, MK.TEX_H // 2)              # the live preview while something changes; FULL half a second later (user 11-13: it looked soft)
STROKE = (MK.TEX_W, MK.TEX_H)                           # the redraw while painting (the brush layers are 4x; the full size follows half a second later)
FULL = (MK.TEX_W, MK.TEX_H)
SIZES = (("2048 x 8192 (the starter markings' size, for the 8K lekku)", 2.0), ("1024 x 4096 (half: a quarter of the file size, softer)", 1.0),   # 1.2.0: 2x first (default)
         ("4096 x 16384 (double again: the sharpest, 4x the default's file size, ~90 MB)", 4.0), ("512 x 2048 (a quarter: a small file, soft)", 0.5))
HINT = "#9aa1ad"


def _merge_boxes(boxes):
    """(x0, y0, x1, y1) boxes -> the boxes around each overlapping group"""
    out = []
    for b in boxes:
        b = tuple(int(v) for v in b)
        while True:
            hit = next((o for o in out if o[0] < b[2] and b[0] < o[2] and o[1] < b[3] and b[1] < o[3]), None)
            if hit is None: break
            out.remove(hit); b = (min(b[0], hit[0]), min(b[1], hit[1]), max(b[2], hit[2]), max(b[3], hit[3]))
        out.append(b)
    return [b for b in out if b[2] > b[0] and b[3] > b[1]]


class _Worker(QObject):
    """runs a function in a thread; its result comes back to the GUI thread through a signal (the window never freezes while a style is laid out)"""
    done = Signal(object)
    failed = Signal(str)

    def start(self, fn):
        def run():
            try: self.done.emit(fn())
            except Exception as exc:
                import traceback; traceback.print_exc(); self.failed.emit("%s: %s" % (type(exc).__name__, exc))
        threading.Thread(target=run, daemon=True).start()


TOOLS = (("pencil", "\u270e Pencil", "Paint on the lekku with the left button (with Negative: paint what cuts the layers below the hand painting)"),
         ("eraser", "\u232b Eraser", "Remove hand painting: the paint and the negative strokes"),
         ("line", "\u2571 Line", "Drag from start to end: a straight line (the dashed preview is painted when you let go)"),
         ("arc", "\u25e0 Arc", "Drag from start to end, then move the mouse to bend it and click to paint it (Esc or right click cancels)"),
         ("fill", "\u25a7 Fill", "Click inside an area: it is filled up to the drawn lines (Fill options below)"))
PAINTING = ("pencil", "eraser", "line", "arc")


class LayerUndo:
    """undo / redo for the hand painting (11-24): per operation the 256 x 256 tiles of both layers it changed, as they were (a stroke on a 4096 x 16384 layer
    keeps a few tiles, not the layer)"""
    T = 256; LIMIT = 1 << 30

    def __init__(self): self.clear()

    def clear(self): self.undo, self.redo, self.cur = [], [], None

    def begin(self): self.cur = {}

    def touch(self, layers, box):
        """before changing `box` of the layers: keep its tiles' old contents (once per operation)"""
        if self.cur is None or box is None: return
        x0, y0, x1, y1 = box; T = self.T
        for ty in range(y0 // T, (y1 - 1) // T + 1):
            for tx in range(x0 // T, (x1 - 1) // T + 1):
                if (ty, tx) not in self.cur: self.cur[(ty, tx)] = tuple(l[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T].copy() for l in layers)

    def end(self):
        if self.cur: self.undo.append(self.cur); self.redo = []
        self.cur = None
        size = lambda e: sum(a.nbytes for t in e.values() for a in t)
        while len(self.undo) > 1 and sum(size(e) for e in self.undo) > self.LIMIT: self.undo.pop(0)

    def step(self, layers, redo=False):
        """undo (or redo) one operation on the layers -> the boxes it changed, or None"""
        src, dst = (self.redo, self.undo) if redo else (self.undo, self.redo)
        if not src: return None
        entry = src.pop(); back = {}; boxes = []; T = self.T
        for (ty, tx), tiles in entry.items():
            sl = np.s_[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T]; back[(ty, tx)] = tuple(l[sl].copy() for l in layers)
            for l, t in zip(layers, tiles): l[sl] = t
            boxes.append((tx * T, ty * T, (tx + 1) * T, (ty + 1) * T))
        dst.append(back); return boxes


class Num(QWidget):
    """label + slider + number box (floats; type a value and press Enter). log=True: the slider moves in equal ratios (fine control of small values: the
    brush size, 11-24) and the box's arrows step by the value's own last digit"""
    changed = Signal(float)
    LOG_STEPS = 1000

    def __init__(self, lo, hi, step, value, decimals=1, tip="", log=False):
        super().__init__(); h = QHBoxLayout(self); h.setContentsMargins(0, 0, 0, 0); self.step = step; self.lo, self.hi, self.log = lo, hi, log
        self.s = QSlider(Qt.Horizontal); self.s.setRange(*((0, self.LOG_STEPS) if log else (int(round(lo / step)), int(round(hi / step)))))
        self.b = QDoubleSpinBox(); self.b.setRange(lo, hi); self.b.setSingleStep(step); self.b.setDecimals(decimals); self.b.setFixedWidth(70); self.b.setKeyboardTracking(False)
        if log: self.b.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
        h.addWidget(self.s, 1); h.addWidget(self.b); self.setToolTip(tip); self.set(value)
        self.s.valueChanged.connect(lambda v: self._from(round(self._val(v), decimals))); self.b.valueChanged.connect(self._from)

    def _val(self, k): return self.lo * (self.hi / self.lo) ** (k / self.LOG_STEPS) if self.log else k * self.step

    def _pos(self, v): return int(round(np.log(max(v, self.lo) / self.lo) / np.log(self.hi / self.lo) * self.LOG_STEPS)) if self.log else int(round(v / self.step))

    def _from(self, v):
        self.set(v); self.changed.emit(float(self.b.value()))

    def set(self, v):
        for w in (self.s, self.b): w.blockSignals(True)
        self.s.setValue(self._pos(v)); self.b.setValue(v)
        for w in (self.s, self.b): w.blockSignals(False)

    def value(self): return float(self.b.value())


def _btn(text, tip="", slot=None, w=None):
    b = QPushButton(text); b.setToolTip(tip)
    if slot: b.clicked.connect(slot)
    if w: b.setFixedWidth(w)
    return b


class MarkingsWindow(QMainWindow):
    def __init__(self, owner):
        super().__init__(owner); self.owner = owner; self.setWindowTitle("Twi'lek Skin Studio - " + TITLE); self.resize(1400, 900)
        self.regions = [MK.brush_region()]; self.picture = None; self.paint = None; self.erase = None; self.pic_path = None
        self.layer = None; self.sex = None; self.style = None; self.arm = None; self.last_uv = None; self.colour = QColor(40, 30, 60); self.opacity = 1.0
        self.design_path = None; self._lekku_tex = {}; self._loading = False
        self.preview_timer = QTimer(self, singleShot=True, interval=60); self.preview_timer.timeout.connect(lambda: self.update_preview(False))
        self.full_timer = QTimer(self, singleShot=True, interval=500); self.full_timer.timeout.connect(lambda: self.update_preview(True)); self._preset_sized = {}; self._preset_ver = 0
        self.stroke_timer = QTimer(self, singleShot=True, interval=40); self.stroke_timer.timeout.connect(lambda: self.stroke_redraw())   # brush: redraw at most every 40 ms
        self.last_pt = None; self.last_hit = None
        self._last_brush = None; self._mirror_end = None; self._warm_worker = None
        self.tool = None; self._last_tool = "pencil"; self.undo = LayerUndo(); self._in_op = False; self._filled = False; self._fill_regions_key = None; self._fill_regions = None
        split = QSplitter(); self.setCentralWidget(split)
        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(6, 6, 6, 6)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(left); sc.setFrameShape(QFrame.NoFrame); sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._build_left(lv)
        need = left.sizeHint().width() + sc.verticalScrollBar().sizeHint().width() + 6          # never narrower than its contents (buttons were cut off, 11-24)
        sc.setMinimumWidth(max(470, need)); self._left_w = max(470, need)
        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(0, 6, 6, 6)
        self.view = G.SkinView(); self.view.paint_part = "marks"; self.view.reset_on_double_click = False; rv.addWidget(self.view, 1); self.preset_layers = []
        if getattr(owner, "preset_look", None) is not None: self.view.tex_filter = owner.preset_filter; self.view.set_tone((1.0, 1.0, 1.0))
        self.view.hit.connect(self.on_hit); self.view.stroke_end.connect(self.on_stroke_end)
        self.view.unavailable.connect(lambda t: self.say("3D preview unavailable: " + t))
        vb = QHBoxLayout(); rv.addLayout(vb)
        for name, args in (("Back", (180, 10, 1.0)), ("Left side", (90, 6, 1.0)), ("Right side", (-90, 6, 1.0)), ("Front", (0, 6, 1.0)), ("Roots", (160, 40, 0.55, (0, -4, 2))), ("Tips", (180, 0, 0.8, (0, -6, -30)))):
            vb.addWidget(_btn(name, slot=(lambda a: lambda: self.view.view(*a))(args)))
        vb.addWidget(_btn("Turn ↺", "Turn the picture a quarter anticlockwise (a lekku can lie across the view). Ctrl + right drag turns it freely", lambda: self.view.turn(90)))
        vb.addWidget(_btn("Turn ↻", "Turn the picture a quarter clockwise. Ctrl + right drag turns it freely", lambda: self.view.turn(-90)))
        vb.addWidget(_btn("Reset", "The whole head, upright", slot=self.view.reset_view))
        row = QHBoxLayout(); rv.addLayout(row)
        self.cb_head = QCheckBox("Head"); self.cb_head.setChecked(True); self.cb_head.toggled.connect(lambda on: self.view.set_visible("head", on))
        self.cb_marks = QCheckBox("Marking"); self.cb_marks.setChecked(True); self.cb_marks.toggled.connect(lambda on: self.view.set_visible("marks", on))
        self.cb_flat = QCheckBox("Unlit"); self.cb_flat.toggled.connect(self.view.set_flat)
        for w in (self.cb_head, self.cb_marks, self.cb_flat): row.addWidget(w)
        row.addStretch(1)
        self.work = QLabel(""); self.work.setStyleSheet("color:#e0b050"); row.addWidget(self.work)       # what the background is still sharpening (11-24)
        self.status = QLabel("Left click = the current tool (Tools, right), right drag = turn, Ctrl + right drag = turn the picture, middle drag = move, wheel = zoom."); self.status.setStyleSheet("color:" + HINT); self.status.setWordWrap(True); rv.addWidget(self.status)
        from PySide6.QtWidgets import QProgressBar
        self.busy = QProgressBar(); self.busy.setRange(0, 0); self.busy.setTextVisible(False); self.busy.setFixedHeight(8); self.busy.hide(); rv.addWidget(self.busy)   # moves while a style is laid out
        self._loading_style = None; self._pending_style = False; self._base = None; self._base_key = None; self._bases = {}; self._bviews = {}; self._rgba = None; self._bg_key = None; self._setup = None; self._setup_key = None
        self._lnorm = None; self._relief_key = None; self._relief_bg = None; self._relief_want = None
        split.addWidget(sc); split.addWidget(right); split.addWidget(self._build_tools()); split.setStretchFactor(1, 1); split.setChildrenCollapsible(False)
        scr = QApplication.primaryScreen().availableGeometry() if QApplication.primaryScreen() else None
        ww = self._left_w + 260 + 900; hh = 950
        if scr is not None: ww, hh = min(ww, scr.width() - 40), min(hh, scr.height() - 60)
        self.resize(ww, hh); split.setSizes([self._left_w, max(400, ww - self._left_w - 260), 260])
        self.view.paint_mode = True                                               # left = tool (pick / brush), right = turn, middle = move: the whole time
        for seq, fn in (("Space", self.toggle_tool), ("[", lambda: self.step_size(True)), ("]", lambda: self.step_size(False)), ("Ctrl+Z", self.undo_edit),
                        ("Ctrl+Y", lambda: self.undo_edit(True)), ("Ctrl+Shift+Z", lambda: self.undo_edit(True)), ("Escape", self.view.cancel_shape),
                        ("M", lambda: (self.t_mirror.toggle(), self.say("Paint both sides: " + ("on" if self.t_mirror.isChecked() else "off"))))):
            QShortcut(QKeySequence(seq), self).activated.connect(fn)
        self.refresh_list(); self.fill_styles(); self.select_region(-1); self.preset_changed()

    # ------------------------------------------------------------------ the tools panel (right of the view, 11-24)
    def _build_tools(self):
        w = QWidget(); v = QVBoxLayout(w); v.setContentsMargins(6, 6, 6, 6); w.setFixedWidth(260)
        t = QLabel("Tools"); t.setStyleSheet("font-weight: bold;"); v.addWidget(t)
        grid = QGridLayout(); grid.setSpacing(4); v.addLayout(grid); self.tool_btns = {}
        for i, (key, text, tip) in enumerate(TOOLS):
            b = QToolButton(); b.setText(text); b.setCheckable(True); b.setToolTip(tip); b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed); b.setMinimumHeight(28)
            b.clicked.connect(lambda on, k=key: self.select_tool(k if on else None)); grid.addWidget(b, i // 2, i % 2); self.tool_btns[key] = b
        self.t_neg = QCheckBox("Negative (cuts the layers below)")
        self.t_neg.setToolTip("Pencil, line, arc and fill paint NEGATIVE strokes: they remove the regions and picture below the hand painting in the region list")
        v.addWidget(self.t_neg)
        g = QGroupBox("Brush"); f = QVBoxLayout(g)
        self.b_size = Num(0.01, 6.0, 0.01, 1.0, 2, "Brush radius (units). Type a value in the box and press Enter; 0.01 is about one texel of a 4x export. [ = bigger, ] = smaller", log=True)
        self.b_size.changed.connect(lambda _: self._ring_size())
        self.b_hard = Num(0.0, 1.0, 0.05, 0.5, 2, "Brush edge: 0 = soft, 1 = hard (no soft rim)")
        f.addWidget(QLabel("Size")); f.addWidget(self.b_size); f.addWidget(QLabel("Hardness")); f.addWidget(self.b_hard); v.addWidget(g)
        g = QGroupBox("Fill"); f = QVBoxLayout(g)
        self.f_with = QComboBox(); self.f_with.addItems(["Fills with paint (negative when ticked)", "Fills with paint", "Fills with negative", "Clears it (removes both)"])
        self.f_with.setToolTip("The fill takes the area of the same kind as the clicked spot (empty, paint or negative) and turns it into this: e.g. click a "
                               "negative area with 'Fills with paint' to repaint it")
        self.f_src = QComboBox(); self.f_src.addItems(["Use Hand Painting Layers", "Use all visible layers"])
        self.f_src.setToolTip("Filling an empty area: what counts as a border - the drawn strokes, or also the regions and the picture as shown")
        self.f_thr = Num(0.05, 0.95, 0.05, 0.5, 2, "How solid a stroke must be to stop the fill (lower = soft edges stop it too)")
        self.f_grow = Num(0.0, 4.0, 1.0, 1.0, 0, "Texels the fill reaches under the borders' soft edges (no gap along the lines)")
        f.addWidget(self.f_with); f.addWidget(self.f_src); f.addWidget(QLabel("Border strength")); f.addWidget(self.f_thr); f.addWidget(QLabel("Reach under edges (texels)")); f.addWidget(self.f_grow); v.addWidget(g)
        g = QGroupBox("Mirror"); f = QGridLayout(g)
        self.t_mirror = QCheckBox("Paint both sides"); self.t_mirror.setToolTip("Every pencil, eraser, line, arc and fill step is also done at the same place on the "
                                                                                 "other side: the other lekku, and the scalp mirrored about its middle (M)")
        f.addWidget(self.t_mirror, 0, 0, 1, 2)
        f.addWidget(_btn("Left \u2192 Right", "Copy the hand painting of the left side (the character's left lekku and the left half of the scalp) over the right side", lambda: self.mirror_copy(True)), 1, 0)
        f.addWidget(_btn("Right \u2192 Left", "Copy the right side's hand painting over the left side", lambda: self.mirror_copy(False)), 1, 1); v.addWidget(g)
        g = QGroupBox("Edit"); f = QGridLayout(g)
        self.u_btn = _btn("Undo", "Undo the last painting step (Ctrl+Z)", lambda: self.undo_edit()); self.r_btn = _btn("Redo", "Ctrl+Y", lambda: self.undo_edit(True))
        f.addWidget(self.u_btn, 0, 0); f.addWidget(self.r_btn, 0, 1); f.addWidget(_btn("Clear painting", "Remove all hand painting (undo brings it back)", self.clear_brush), 1, 0, 1, 2); v.addWidget(g)
        self.t_showneg = QCheckBox("Show negative strokes"); self.t_showneg.setToolTip("Draws the negative strokes in the opposite of the preview colour (white when that is too close)")
        self.t_showneg.toggled.connect(lambda _: self.update_preview(True)); v.addWidget(self.t_showneg)
        n = QLabel("Space: tool off / back on\n[ ]: brush bigger / smaller\nM: paint both sides on / off\nCtrl+Z / Ctrl+Y: undo / redo\nEsc: cancel a line or arc"); n.setStyleSheet("color:" + HINT); v.addWidget(n)
        v.addStretch(1); self._undo_btns(); return w

    def select_tool(self, key):
        self.tool = key; self.arm = None
        for k, b in self.tool_btns.items(): b.setChecked(k == key)
        if key: self._last_tool = key
        self.view.shape_tool = key if key in ("line", "arc") else None; self.view.cancel_shape(); self._ring_size()
        self.say({None: "No tool: a left click tells where it is on the lekku (and answers the Pick buttons). Space brings the last tool back.",
                  "pencil": "Pencil: paint with the left button." + ("  Negative is on: the strokes cut the layers below." if self.t_neg.isChecked() else ""),
                  "eraser": "Eraser: removes hand painting (paint and negative strokes).",
                  "line": "Line: drag from the start to the end; it is painted when you let go.",
                  "arc": "Arc: drag from the start to the end, let go, move the mouse to bend it, click to paint (Esc cancels).",
                  "fill": "Fill: click inside an area enclosed by drawn lines (an open area fills the whole piece: Ctrl+Z)."}[key])

    def toggle_tool(self): self.select_tool(None if self.tool else self._last_tool)

    def _ring_size(self): self.view.brush_units = self.b_size.value() if self.tool in PAINTING else 0.25

    def step_size(self, up):
        v = self.b_size.value(); v = max(v * 1.25, v + 0.01) if up else min(v / 1.25, v - 0.01)
        self.b_size.set(round(min(6.0, max(0.01, v)), 2)); self._ring_size(); self.say("Brush size %.2f" % self.b_size.value())

    def _undo_btns(self):
        if hasattr(self, "u_btn"): self.u_btn.setEnabled(bool(self.undo.undo)); self.r_btn.setEnabled(bool(self.undo.redo))

    def undo_edit(self, redo=False):
        if self._in_op or self.paint is None: return
        boxes = self.undo.step((self.paint, self.erase), redo)
        if not boxes: self.say("Nothing to redo." if redo else "Nothing to undo."); return
        for b in boxes: self._dirty(b)
        self._undo_btns(); self.stroke_redraw(final=True); self.say("Redone." if redo else "Undone.")

    def _ensure_layers(self):
        new = [nm for nm in ("paint", "erase") if getattr(self, nm) is None]
        for nm in new:                                                                     # empty layers: their preview views are empty too (no whole-layer
            setattr(self, nm, np.zeros((MK.LAYER_H, MK.LAYER_W), np.uint8))               # reduction, ~0.5 s at 2048 x 8192 on the first stroke, 12-17)
            for size in {STROKE, self.full_size()}: self._bviews[(nm, size)] = [getattr(self, nm), np.zeros((size[1], size[0]), np.float32), []]
        if new and self._rgba is not None:                                                 # ... and the preview shown is still right: keep it (its key names the
            k = list(self._rgba[0]); k[4], k[5] = id(self.paint), id(self.erase); self._rgba = (tuple(k), self._rgba[1])   # layers by id, see update_preview)

    # ------------------------------------------------------------------ the left panel
    def _build_left(self, lv):
        intro = QLabel("Make a marking for the Lekku Markings option: set up regions on the 3D lekku (or paint, or import a picture), then Export it into a "
                       "marking pack. In game the marking takes any colour (RaceMenu face paint 'Lekku Layer 1-3'); the colour here is a preview only.")
        intro.setWordWrap(True); intro.setStyleSheet("color:" + HINT); lv.addWidget(intro)
        # style
        g = QGroupBox("Preview on"); f = QGridLayout(g)
        self.sex_cb = QComboBox(); self.sex_cb.addItem("Female", "female"); self.sex_cb.addItem("Male", "male"); self.style_cb = QComboBox()
        self.sex_cb.currentIndexChanged.connect(lambda _: self.fill_styles()); self.style_cb.currentIndexChanged.connect(lambda _: self.load_style())
        f.addWidget(self.sex_cb, 0, 0); f.addWidget(self.style_cb, 0, 1); f.setColumnStretch(1, 1)
        n = QLabel("One marking file fits every style of both sexes: bands sit at the same distance from the roots on every style (longer styles reach further). "
                   "Check it on a short and a long style.")
        n.setWordWrap(True); n.setStyleSheet("color:" + HINT); f.addWidget(n, 1, 0, 1, 2); lv.addWidget(g)
        # a RaceMenu preset (the Studio's 'RaceMenu preset…'): its face and its lekku markings beside the new one
        g = QGroupBox("RaceMenu preset (to match the face)"); f = QGridLayout(g)
        self.pr_info = QLabel(); self.pr_info.setWordWrap(True); self.pr_info.setStyleSheet("color:" + HINT); f.addWidget(self.pr_info, 0, 0, 1, 3)
        f.addWidget(_btn("Load preset…", "A RaceMenu preset (.jslot): its skin tone, makeup, face paint and lekku markings are shown", lambda: self.owner.load_preset()), 1, 0)
        f.addWidget(_btn("Face layers…", "Switch the preset's skin tone, tints and face paint on / off", lambda: self.owner.open_preset_layers()), 1, 1)
        self.pr_show = QCheckBox("Show its lekku markings"); self.pr_show.setChecked(True); self.pr_show.toggled.connect(lambda _: self.preview_timer.start()); f.addWidget(self.pr_show, 1, 2)
        self.pr_hair = QComboBox(); self.pr_hair.setToolTip("The preset keeps markings per lekku style: the one worn is chosen first"); self.pr_hair.currentIndexChanged.connect(lambda _: self.preset_layers_changed())
        f.addWidget(QLabel("Markings of"), 2, 0); f.addWidget(self.pr_hair, 2, 1, 1, 2)
        self.pr_mine = QComboBox(); self.pr_mine.addItems(["is drawn on top of them", "replaces layer 1", "replaces layer 2", "replaces layer 3"])
        self.pr_mine.setToolTip("Replacing a layer shows the new marking in that layer's colour, opacity and order, as the game would"); self.pr_mine.currentIndexChanged.connect(lambda _: self.preview_timer.start())
        f.addWidget(QLabel("My marking"), 3, 0); f.addWidget(self.pr_mine, 3, 1, 1, 2); self.pr_group = g; lv.addWidget(g)
        f.addWidget(_btn("Remove preset", "", lambda: self.owner.remove_preset()), 4, 0)
        # regions
        g = QGroupBox("Regions"); v = QVBoxLayout(g)
        r = QHBoxLayout(); v.addLayout(r)
        r.addWidget(_btn("+ Lekku band", "A band along the lekku: click where it starts and ends", lambda: self.add_region("lekku")))
        r.addWidget(_btn("+ Scalp", "The scalp from the lekku roots up", lambda: self.add_region("scalp")))
        r.addWidget(_btn("Copy", "Duplicate the selected region", self.dup_region)); r.addWidget(_btn("Delete", "", self.del_region))
        r.addWidget(_btn("▲", "Up: drawn over the entries below it (the list is drawn bottom to top: a Cut removes what is below it)", lambda: self.move_region(True), 30))
        r.addWidget(_btn("▼", "Down: under the entries above it", lambda: self.move_region(False), 30))
        self.list = QListWidget(); self.list.setMinimumHeight(110); self.list.setMaximumHeight(170); v.addWidget(self.list)
        self.list.currentRowChanged.connect(lambda row: self.select_region(self._ridx(row))); self.list.itemChanged.connect(self.item_checked)
        self.brush_note = QLabel("The hand painting (Tools, right of the view). Regions above it in the list are drawn over it; its negative strokes cut what is "
                                 "below it. Untick it to hide it.")
        self.brush_note.setWordWrap(True); self.brush_note.setStyleSheet("color:" + HINT); self.brush_note.hide(); v.addWidget(self.brush_note)
        r = QHBoxLayout(); v.addLayout(r); r.addWidget(QLabel("Quick start:")); self.quick = QComboBox()
        for name in ("(choose)", "Painted tips", "Root bands", "Freckles", "Two-tone (left lekku)", "Stripe down the back", "Rings", "Scalp blush", "Creases"): self.quick.addItem(name)
        self.quick.activated.connect(self.quick_start); r.addWidget(self.quick, 1)
        self.editor = QWidget(); fl = QFormLayout(self.editor); fl.setContentsMargins(0, 4, 0, 0); self.form = fl; v.addWidget(self.editor); self.rows = {}
        self.e_name = QLineEdit(); self._row("name", "Name", self.e_name); self.e_name.textEdited.connect(lambda t: self.set_param("name", t))
        self.e_op = QComboBox(); self.e_op.addItems(["Add", "Cut (remove from the regions above)"]); self._row("op", "Does", self.e_op)
        self.e_op.currentIndexChanged.connect(lambda i: self.set_param("op", "add" if i == 0 else "cut"))
        self.e_side = QComboBox(); self.e_side.addItems(["Both lekku (mirrored)", "Left lekku", "Right lekku"]); self._row("side", "On", self.e_side)
        self.e_side.currentIndexChanged.connect(lambda i: self.set_param("side", MK.SIDES[i]))
        self.e_a0 = Num(MK.A_START, MK.A_END, 0.5, 20.0, 1, "Where the band starts: units from the top of the head along the lekku (15 = the roots)")
        self._row("a0", "From", self._with_pick(self.e_a0, "a0")); self.e_a0.changed.connect(lambda x: self.set_param("a0", x))
        self.e_a1 = Num(MK.A_START, MK.A_END, 0.5, 40.0, 1, "Where the band ends"); self.e_tip = QCheckBox("to the tip")
        w = self._with_pick(self.e_a1, "a1"); w.layout().addWidget(self.e_tip); self._row("a1", "To", w)
        self.e_a1.changed.connect(lambda x: self.set_param("a1", x)); self.e_tip.toggled.connect(lambda on: self.set_param("to_tip", on))
        self.e_around = QComboBox(); self.e_around.addItems(["All the way round", "Outer side (the visible side)", "Inner side (against the body)", "A stripe"]); self._row("around", "Around", self.e_around)
        self.e_around.currentIndexChanged.connect(lambda i: self.set_param("around", MK.AROUND[i]))
        self.e_width = Num(0.5, 2 * MK.HALF_U, 0.5, 6.0, 1, "Width around the lekku (units; a female lekku is about 8-15 units round)"); self._row("width", "Width", self.e_width)
        self.e_width.changed.connect(lambda x: self.set_param("width", x))
        self.e_offset = Num(-MK.HALF_U, MK.HALF_U, 0.25, 0.0, 2, "Where the stripe runs: 0 = the middle of the outer side")
        self._row("offset", "Stripe at", self._with_pick(self.e_offset, "offset")); self.e_offset.changed.connect(lambda x: self.set_param("offset", x))
        self.e_reach = Num(0.0, 20.0, 0.25, 4.0, 2, "How far up the scalp from the lekku roots (units)"); self._row("reach", "Reach", self._with_pick(self.e_reach, "reach"))
        self.e_reach.changed.connect(lambda x: self.set_param("reach", x))
        self.e_fill = QComboBox(); self.e_fill.addItems(["Solid", "Speckles (freckles, spots)", "Rings (bands across)", "Lines (along the lekku)", "Creases (the lekku's wrinkles)"]); self._row("fill", "Fill", self.e_fill)
        self.e_fill.currentIndexChanged.connect(lambda i: self.set_param("fill", MK.FILLS[i]))
        self.e_look = QComboBox(); self.e_look.addItems(list(LCR.LOOKS) + ["Custom"]); self.e_look.setToolTip("A starting point for the crease controls below (most lekku are smooth with a few soft creases: 'Subtle')")
        self._row("c_look", "Crease look", self.e_look); self.e_look.activated.connect(self.crease_look)
        self.e_crease = {}
        for key, label, lo, hi, step, dflt, dec, tip in LCR.CONTROLS:
            w = Num(lo, hi, step, dflt, dec, tip); self.e_crease[key] = w; self._row(key, label, w)
            w.changed.connect(lambda x, k=key: self.set_crease(k, x))
        self.e_density = Num(0.05, 4.0, 0.05, 0.5, 2, "Speckles per square unit"); self._row("density", "Density", self.e_density); self.e_density.changed.connect(lambda x: self.set_param("density", x))
        self.e_dot = Num(0.1, 2.5, 0.05, 0.35, 2, "Speckle radius (units)"); self._row("dot", "Speckle size", self.e_dot); self.e_dot.changed.connect(lambda x: self.set_param("dot", x))
        rr = QWidget(); h = QHBoxLayout(rr); h.setContentsMargins(0, 0, 0, 0); self.e_seed = QSpinBox(); self.e_seed.setRange(1, 9999); self.e_mirror = QCheckBox("same on both lekku")
        h.addWidget(QLabel("Variation")); h.addWidget(self.e_seed); h.addWidget(self.e_mirror); h.addStretch(1); self._row("seed", "", rr)
        self.e_seed.valueChanged.connect(lambda x: self.set_param("seed", int(x))); self.e_mirror.toggled.connect(lambda on: self.set_param("mirror", on))
        self.e_period = Num(0.5, 30.0, 0.5, 4.0, 1, "Distance from one ring / line to the next (units)"); self._row("period", "Spacing", self.e_period); self.e_period.changed.connect(lambda x: self.set_param("period", x))
        self.e_duty = Num(0.05, 0.95, 0.05, 0.5, 2, "How much of the spacing is painted"); self._row("duty", "Thickness", self.e_duty); self.e_duty.changed.connect(lambda x: self.set_param("duty", x))
        self.e_feather = Num(0.0, 6.0, 0.1, 0.4, 1, "Soft edge width (units): 0 = sharp"); self._row("feather", "Soft edge", self.e_feather); self.e_feather.changed.connect(lambda x: self.set_param("feather", x))
        self.e_wamp = Num(0.0, 6.0, 0.1, 0.0, 1, "Wavy edges: how far the edge swings (units)"); self._row("wave_amp", "Wave", self.e_wamp); self.e_wamp.changed.connect(lambda x: self.set_param("wave_amp", x))
        self.e_wlen = Num(1.0, 30.0, 0.5, 6.0, 1, "Wavy edges: the length of one wave (units)"); self._row("wave_len", "Wave length", self.e_wlen); self.e_wlen.changed.connect(lambda x: self.set_param("wave_len", x))
        self.e_strength = Num(0.0, 1.0, 0.05, 1.0, 2, "How opaque the region is in the marking"); self._row("strength", "Strength", self.e_strength); self.e_strength.changed.connect(lambda x: self.set_param("strength", x))
        lv.addWidget(g)
        # picture
        g = QGroupBox("Picture (painted in another program)"); f = QGridLayout(g)
        self.p_use = QComboBox(); self.p_use.addItems(["Shape: automatic (alpha, a painted guide, or brightness)", "Shape: alpha channel", "Shape: brightness (white = marking)",
                             "Shape: painted over the painting guide (any colour but its own)"])
        self.p_inv = QCheckBox("Invert"); self.p_info = QLabel("No picture."); self.p_info.setWordWrap(True); self.p_info.setStyleSheet("color:" + HINT)
        f.addWidget(_btn("Import picture…", "A PNG / DDS / TGA / JPG in the markings layout (1024 x 4096; left half = left lekku, scalp on top). Existing markings (.dds) open too.", self.import_picture), 0, 0)
        f.addWidget(_btn("Remove", "", self.remove_picture), 0, 1); f.addWidget(_btn("Save painting guide…", "Saves this style's layout (and the current marking) as a PNG to paint over in another program", self.save_guide), 0, 2)
        f.addWidget(self.p_use, 1, 0, 1, 2); f.addWidget(self.p_inv, 1, 2); f.addWidget(self.p_info, 2, 0, 1, 3)
        self.p_use.currentIndexChanged.connect(lambda _: self.reload_picture()); self.p_inv.toggled.connect(lambda _: self.reload_picture()); lv.addWidget(g)
        # preview colour
        g = QGroupBox("Preview colour"); f = QHBoxLayout(g)
        self.c_btn = _btn("Colour…", "Only for the preview: the colour is picked in game", self.pick_colour); self.c_op = Num(0.0, 1.0, 0.05, 1.0, 2, "Preview opacity")
        self.c_op.changed.connect(lambda v: (setattr(self, "opacity", v), self.preview_timer.start())); f.addWidget(self.c_btn); f.addWidget(QLabel("Opacity")); f.addWidget(self.c_op, 1); lv.addWidget(g)
        self._colour_btn()
        # design + export
        g = QGroupBox("Save and export"); f = QGridLayout(g)
        f.addWidget(_btn("New", "Start over", self.new_design), 0, 0); f.addWidget(_btn("Open design…", "", self.open_design), 0, 1); f.addWidget(_btn("Save design…", "Regions, brush and picture, to change later (.json + .png)", self.save_design), 0, 2)
        self.x_out = QLineEdit(); self.x_out.setText(self.owner.out.text() if hasattr(self.owner, "out") else ""); self.x_out.setToolTip("The mod folder the marking goes to (the Studio's output folder by default)")
        f.addWidget(QLabel("Mod folder"), 1, 0); f.addWidget(self.x_out, 1, 1); f.addWidget(_btn("Browse…", "", self.pick_out), 1, 2)
        self.x_pack = QComboBox(); self.x_pack.setEditable(True); self.x_pack.setToolTip("The pack (a folder of markings). In game the patterns show as '<pack>: <marking>'.")
        f.addWidget(QLabel("Pack"), 2, 0); f.addWidget(self.x_pack, 2, 1, 1, 2)
        self.x_name = QLineEdit(); self.x_name.setPlaceholderText("for example: Tip Bands"); f.addWidget(QLabel("Marking"), 3, 0); f.addWidget(self.x_name, 3, 1, 1, 2)
        self.x_size = QComboBox(); [self.x_size.addItem(t, v) for t, v in SIZES]; self.x_size.setToolTip("The texture size. The same marking fits every size (the lekku meshes do not change); double is sharper in close-ups")
        f.addWidget(QLabel("Size"), 4, 0); f.addWidget(self.x_size, 4, 1, 1, 2)
        self.x_size.currentIndexChanged.connect(lambda _: self.update_preview(True))      # the preview follows: double = 2048 x 8192
        self.x_relief = QCheckBox("Crease relief (the creases shade in game)"); self.x_relief.setChecked(True)
        self.x_relief.setToolTip("Marking with Creases regions: also writes their relief normal maps (_Normal for female, _NormalMale for male lekku). The in-game script "
                                 "puts them on the layer showing this marking, so the creases catch the light instead of being only drawn on. Two extra files.")
        self.x_relief.toggled.connect(lambda _: self.update_preview(True)); f.addWidget(self.x_relief, 5, 0, 1, 3)
        self.x_go = _btn("Export marking", "Writes <pack>\\<marking>.dds and the _Dark / _Light versions", self.export); self.x_go.setMinimumHeight(32)
        self.x_go.setStyleSheet("QPushButton { background: #2f6fd6; color: white; font-weight: bold; }"); f.addWidget(self.x_go, 6, 0, 1, 3)
        self.x_info = QLabel(""); self.x_info.setWordWrap(True); self.x_info.setStyleSheet("color:" + HINT); f.addWidget(self.x_info, 7, 0, 1, 3); lv.addWidget(g)
        self.x_out.editingFinished.connect(self.fill_packs); self.fill_packs()
        lv.addStretch(1)

    def _row(self, key, label, w):
        lab = QLabel(label); self.form.addRow(lab, w); self.rows[key] = (lab, w)

    def _with_pick(self, num, what):
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0); h.addWidget(num, 1)
        b = _btn("Pick", "Then click on the lekku in the 3D view", lambda: self.arm_pick(what), 44); h.addWidget(b); return w

    def _show_rows(self, keys):
        for k, (lab, w) in self.rows.items(): lab.setVisible(k in keys); w.setVisible(k in keys)

    # ------------------------------------------------------------------ styles and the 3D view
    def fill_styles(self):
        sex = self.sex_cb.currentData(); cb = self.owner.panels[sex].shell; cur = self.style_cb.currentData()
        self.style_cb.blockSignals(True); self.style_cb.clear()
        for i in range(cb.count()): self.style_cb.addItem(cb.itemText(i), cb.itemData(i))
        for label, path in MK.physics_styles(self.owner.cfg, sex): self.style_cb.addItem("Physics: " + label, path)   # as worn in game (they share their static twin's layout)
        i = self.style_cb.findData(cur if cur is not None else cb.currentData()); self.style_cb.setCurrentIndex(max(0, i if i >= 0 else cb.currentIndex()))
        self.style_cb.blockSignals(False); self.load_style()

    def lekku_texture(self, sex):
        t = self.owner.tex.get(sex, {}) if self.owner.prepared.get(sex) else {}
        if t.get("shell.diffuse") is not None: return t["shell.diffuse"]
        if sex not in self._lekku_tex:
            p = self.owner.cfg["assets"].get(sex + "_lekku") or ""
            try: self._lekku_tex[sex] = C.down(C.read_dds(p), 2048) if os.path.exists(p) else np.full((64, 64, 3), (150, 120, 160), np.uint8)
            except Exception as exc: self.say("the lekku texture could not be read (%s): a plain colour is shown" % exc); self._lekku_tex[sex] = np.full((64, 64, 3), (150, 120, 160), np.uint8)
        return self._lekku_tex[sex]

    def setup(self):
        """the load order chosen in the Studio (its installed markings meshes and textures are read from it)"""
        try: ch = self.owner.chosen_setup()
        except Exception: ch = None
        if ch != self._setup_key:
            self._setup_key = ch; self._setup = None
            if ch:
                try:
                    import modlist as M
                    self._setup = M.open_setup(*ch)
                except Exception: self._setup = None
        return self._setup

    def load_style(self):
        """lay the chosen style out in a background thread (instant when the installed markings meshes carry the current layout; the first time otherwise up to a
        minute, then remembered) while a bar moves; the view switches when it is ready"""
        sex, name = self.sex_cb.currentData(), self.style_cb.currentData()
        if not name: self.say("No lekku styles found: check the Studio's Settings (the Twi'lek Race 2.0 meshes)."); return
        if self._loading_style is not None: self._pending_style = True; return          # one at a time: the latest choice follows
        S = self.owner.session(); setup = self.setup(); self._loading_style = (sex, name)
        self.busy.show(); self.say("Loading %s …" % self.style_cb.currentText())
        w = _Worker(self); self._worker = w
        w.done.connect(lambda res, sx=sex, nm=name, S_=S: self._style_ready(sx, nm, S_, res)); w.failed.connect(lambda t, nm=name: self._style_failed(nm, t))
        w.start(lambda: (MK.layer_mesh(S, sex, name, setup=setup), MK.layer_normal(self.owner.cfg, sex, setup=setup), self.installed_lekku_n(sex, setup)))

    _LEKKU_N = {}
    def installed_lekku_n(self, sex, setup):
        """the lekku normal map the game uses (the load order's winner of textures/Twilek/<Sex>Lekku_n.dds), reduced for the view, or None. The Studio's
        settings point at the mod's own file, TEMPORARY: see C.TEMP_LEKKU_N_FROM_LOAD_ORDER (off = the included one)"""
        if setup is None or not C.TEMP_LEKKU_N_FROM_LOAD_ORDER: return None
        try: hit = setup.find("textures/Twilek/%sLekku_n.dds" % ("Female" if sex == "female" else "Male"))
        except Exception: hit = None
        if not hit: return None
        if hit[1] not in self._LEKKU_N:
            try: self._LEKKU_N[hit[1]] = C.down(C.read_dds(hit[1]), 2048)
            except Exception: return None
        return self._LEKKU_N[hit[1]]

    @staticmethod
    def _warm(layer):
        MK.warm_brush(layer)
        try: MK.mirror_point3d(layer, np.asarray(layer["P"], float)[0])                     # (the mirror's lookups too)
        except Exception: pass

    def _style_failed(self, name, text):
        self._loading_style = None; self.busy.hide(); self.say("Could not load %s: %s" % (name, text)); self._next_style()

    def _next_style(self):
        if self._pending_style: self._pending_style = False; self.load_style()

    def _style_ready(self, sex, name, S, res):
        (shell, layer), lnorm, lekku_n = res; self._loading_style = None; self.busy.hide()
        if self._pending_style: self._next_style(); return                            # the user picked another one meanwhile
        first = self.layer is None; same_sex = sex == self.sex; self.sex, self.style, self.layer = sex, name, layer
        head = None; t = {}
        if self.owner.prepared.get(sex) and sex in self.owner.meshes: head = self.owner.meshes[sex][0]; t = self.owner.tex.get(sex, {})
        self.view.set_meshes(head, shell, frame=first or not same_sex); self.view.set_part("marks", layer)
        w = _Worker(self); self._warm_worker = w; w.start(lambda L=layer: self._warm(L))     # the brush's helper arrays now, not on the first stroke (12-17: ~2 s)
        self.view.set_texture("marks.msn", lnorm); self._lnorm = lnorm; self._relief_key = None   # the layer's normal map (the lekku's sheen), as in game
        for slot in ("head.diffuse", "head.msn", "head.sk"): self.view.set_texture(slot, t.get(slot))
        self.view.set_texture("shell.diffuse", self.lekku_texture(sex))
        try: self.view.set_texture("shell.msn", lekku_n if lekku_n is not None else S.lekku_normal(sex))
        except Exception: self.view.set_texture("shell.msn", None)
        if first or not same_sex: self.view.view(180, 10, 1.0)
        self.cb_head.setEnabled(head is not None)
        src = layer.get("source")
        self.say(("%s: the installed markings mesh (%s)." % (self.style_cb.currentText(), src) if src else "%s: laid out here (remembered for next time)." % self.style_cb.currentText())
                 + ("" if head is not None else "  Showing the lekku only (load the %s skin set in the Studio to see the head too)." % sex))
        self.update_preview()

    # ------------------------------------------------------------------ the RaceMenu preset
    def preset_changed(self):
        """the Studio loaded / removed a preset: its look on this view, its marking styles in the list"""
        pr = getattr(self.owner, "preset", None); look = getattr(self.owner, "preset_look", None)
        if look is not None: self.view.set_tone((1.0, 1.0, 1.0)); self.view.set_filter(self.owner.preset_filter)
        else: self.view.set_filter(None); self.view.set_tone(self.owner.view.tone)
        self.pr_hair.blockSignals(True); self.pr_hair.clear()
        if pr:
            names = sorted(pr["lekku"]); worn = pr.get("worn")
            if worn in names: names.remove(worn); names.insert(0, worn)
            for h in names: self.pr_hair.addItem(h + ("  (worn)" if h == worn else ""), h)
            if pr["items"]: self.pr_hair.addItem("lekku items (TwilekMarking1-3)", None)
        self.pr_hair.blockSignals(False)
        for w in (self.pr_show, self.pr_hair, self.pr_mine): w.setEnabled(bool(pr))
        self.preset_layers_changed()

    def preset_layers_changed(self):
        pr = getattr(self.owner, "preset", None); self.preset_layers = []; self._preset_sized = {}; self._preset_ver += 1
        if pr is None: self.pr_info.setText("No preset. 'Load preset…' shows a RaceMenu preset's skin tone, makeup, face paint and lekku markings, so a new marking can match them."); self.preview_timer.start(); return
        if self.pr_hair.count():
            self.preset_layers = P.marking_layers(pr, self.pr_hair.currentData(), self.owner.preset_resolver, size=PREVIEW); self._preset_sized[PREVIEW] = self.preset_layers
            if self.preset_layers: self._preset_at(self.full_size())               # read now, not at the first stroke (~2 s)
        lay = ", ".join("layer %d %s #%02x%02x%02x" % (n, os.path.splitext(os.path.basename(t.replace("\\", "/")))[0], *(int(round(c * 255)) for c in col)) for n, col, _, t, _ in self.preset_layers) or "none found"
        miss = self.owner.preset_look.missing if self.owner.preset_look else []
        self.pr_info.setText("Preset '%s': %d face tints, %d face paints; lekku markings: %s.%s" % (pr["name"], len(pr["tints"]), len(pr["face"]), lay,
                             ("  Not in the load order: %d file(s) (see the Studio log)." % len(miss)) if miss else ""))
        self.preview_timer.start()

    def full_size(self):
        """the sharp preview = the export size (quadruple: 4096 x 16384 when the GPU takes it; with a preset's layers shown at most double)"""
        sc = max(1.0, self.x_size.currentData() or 1.0) if hasattr(self, "x_size") else 1.0
        lim = getattr(self.view, "max_texture", 16384) / MK.TEX_H
        if self.preset_layers and self.pr_show.isChecked(): lim = min(lim, 2.0)
        sc = max(1.0, min(sc, 2.0 ** int(np.log2(max(lim, 1.0))))); return (int(MK.TEX_W * sc), int(MK.TEX_H * sc))

    def stroke_redraw(self, final=False):
        """the redraw while painting: at the full size when that preview is up to date (only the painted part is redone and uploaded), else at STROKE"""
        if self._rgba is not None and self._rgba[0][0] == self.full_size(): self.update_preview(True, stroke=not final)
        else: self.update_preview(False, stroke=True)

    def update_preview(self, full=True, stroke=False, settle=True):
        size = self.full_size() if full else (STROKE if stroke else PREVIEW)
        if not full and settle: self.full_timer.start()                            # the sharp version once things settle
        key = (size, repr(self.regions), id(self.picture))
        if full and key not in self._bases and size[0] > STROKE[0]:              # double / quadruple: the regions are laid out in the background (4x: ~2.5 s),
            if self._bg_key != key:                                                # the smaller preview stays until then
                self._bg_key = key; regions, pic = copy.deepcopy(self.regions), self.picture
                w = _Worker(self); self._bg_worker = w
                w.done.connect(lambda res, k=key: self._base_ready(k, res)); w.failed.connect(lambda t: (setattr(self, "_bg_key", None), self._show_work(), self.say("Preview: " + t)))
                w.start(lambda: MK.compose_split(regions, *size, picture=pic)); self._show_work()
            if self._base_key is None or self._base_key[1:] != key[1:]: self.update_preview(False, settle=False)
            return
        if self._base_key != key:                                                  # the regions (+ picture): the slow part, redone only when they change (kept per size:
            if key not in self._bases:                                             # painting redraws at STROKE, then at the full size)
                self._bases = {k: v for k, v in self._bases.items() if k[1:] == key[1:]}; self._bases[key] = MK.compose_split(self.regions, *size, picture=self.picture)
            self._base = self._bases[key]; self._base_key = key
        self.update_relief(size)
        pv, ev, boxes, fresh = self._brush_view(size)
        layers = self._preset_at(size, quick=not full) if self.preset_layers and self.pr_show.isChecked() else []
        c = self.colour; rk = (size, self._base_key, c.rgba(), float(self.opacity), id(self.paint), id(self.erase), self.t_showneg.isChecked(),       # (_ensure_layers: [4], [5])
                               (self._preset_ver, self.pr_mine.currentIndex(), full) if layers else None)
        if self._rgba is not None and self._rgba[0] == rk and not fresh:
            rgba = self._rgba[1]                                                   # the same picture but for the strokes since: redo and upload only their box
            if boxes:
                for b in _merge_boxes(boxes):                                      # (mirrored strokes lie far apart: not one box around both)
                    rgba[b[1]:b[3], b[0]:b[2]] = self._marks_part(layers, pv, ev, b); self.view.update_region("marks.diffuse", rgba, b, mips=not stroke)
            elif not stroke: self.view.update_region("marks.diffuse", rgba, None, mips=True)
            return
        self._rgba = None
        rgba = self._marks_part(layers, pv, ev); self.view.set_texture("marks.diffuse", rgba); self._rgba = (rk, rgba)

    def _preset_at(self, size, quick=False):
        """the preset's marking layers at a preview size, kept per size until the preset / its style changes. quick (the redraws before the sharp preview):
        a size not read yet is made from the small layers instead of the files"""
        if quick and size not in self._preset_sized:
            k = ("quick", size); fx, fy = size[0] // PREVIEW[0], size[1] // PREVIEW[1]
            if k not in self._preset_sized: self._preset_sized[k] = [(l[0], l[1], l[2].repeat(fy, 0).repeat(fx, 1), *l[3:]) for l in self.preset_layers]
            return self._preset_sized[k]
        if size not in self._preset_sized:
            self._preset_sized[size] = P.marking_layers(self.owner.preset, self.pr_hair.currentData(), self.owner.preset_resolver, size=size)
        return self._preset_sized[size]

    def _marks_part(self, layers, pv, ev, box=None):
        """the preview texture (or a box of it), with the preset's marking layers when shown"""
        if not layers: return self._rgba_part(pv, ev, box)
        m = MK.mix(self._base, pv, ev, box); size = self._base_key[0]
        rep_ = self.pr_mine.currentIndex() or None; lay = {x[0]: x for x in layers}
        if rep_ in lay: col, cov = lay[rep_][1], m * lay[rep_][4]                                       # in that layer's colour and opacity
        else: col, cov = np.array([self.colour.redF(), self.colour.greenF(), self.colour.blueF()], np.float32), m * self.opacity
        return P.composite_marks(layers, cov, col, rep_ if rep_ in lay else None, size=size, box=box)

    def _base_ready(self, key, base):
        if self._bg_key == key: self._bg_key = None
        self._show_work()
        if key[1:] != (repr(self.regions), id(self.picture)): return                 # the regions changed meanwhile: a newer layout follows
        self._bases = {k: v for k, v in self._bases.items() if k[1:] == key[1:]}; self._bases[key] = base
        if key[0] == self.full_size(): self.update_preview(True)

    def _rgba_part(self, pv, ev, box=None, m=None):
        """the preview texture (or a box of it): the preview colour with the marking as alpha; 'Show negative strokes' draws the hand painting's negative
        strokes over it in the opposite colour"""
        if m is None: m = MK.mix(self._base, pv, ev, box)
        a = np.clip(m * self.opacity, 0.0, 1.0); c = self.colour
        rgba = np.empty(m.shape + (4,), np.uint8); rgba[..., 0], rgba[..., 1], rgba[..., 2] = c.red(), c.green(), c.blue()
        if self.t_showneg.isChecked() and ev is not None and self._base[3]:
            n = ev if box is None else ev[box[1]:box[3], box[0]:box[2]]; idx = n > 0.004
            if idx.any():
                nn = n[idx] * 0.85; aa = a[idx]; out = aa + nn * (1.0 - aa); wgt = (nn * (1.0 - aa) / np.maximum(out, 1e-6))[:, None]
                col = np.array([c.red(), c.green(), c.blue()], np.float32)
                rgb = rgba[..., :3]; rgb[idx] = np.clip(col * (1.0 - wgt) + self._neg_colour() * wgt + 0.5, 0, 255).astype(np.uint8); a[idx] = out
        rgba[..., 3] = np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8); return rgba

    def _neg_colour(self):
        c = np.array([self.colour.red(), self.colour.green(), self.colour.blue()], np.float32); o = 255.0 - c
        if np.abs(o - c).sum() < 150: o = np.full(3, 255.0 if c.mean() < 128 else 0.0, np.float32)     # mid grey: its opposite is the same grey
        return o

    def _brush_view(self, size):
        """the 4x brush / eraser layers at the preview size, kept per size and redone only where strokes changed them since (a whole 4096 x 16384
        reduction per redraw is too slow while painting) -> (paint, erase: float [0, 1] or None, boxes redone at this size, fresh: a layer was redone whole)"""
        out = []; boxes = []; fresh = False
        for nm in ("paint", "erase"):
            src = getattr(self, nm)
            if src is None: out.append(None); continue
            c = self._bviews.get((nm, size))
            if c is None or c[0] is not src: c = [src, MK._fit(src, *size), []]; self._bviews[(nm, size)] = c; fresh = True
            else:
                fy, fx = src.shape[0] // size[1], src.shape[1] // size[0]
                for x0, y0, x1, y1 in c[2]:
                    b = (x0 // fx, y0 // fy, min(size[0], -(-x1 // fx)), min(size[1], -(-y1 // fy))); c[1][b[1]:b[3], b[0]:b[2]] = MK._fit(src, *size, box=b); boxes.append(b)
            c[2] = []; out.append(c[1])
        return out[0], out[1], boxes, fresh

    def _dirty(self, box):
        if box is None: return
        for c in self._bviews.values(): c[2].append(box)

    def update_relief(self, size):
        """the marking layer's normal map in the view: the layers' own, or with the crease regions' relief on top (as the in-game script does with _Normal).
        Above STROKE size it is made in the background (4x: ~2 s; it froze the window on every crease change, 11-24); the smaller relief stays meanwhile"""
        if self.layer is None: return
        on = self.x_relief.isChecked()
        key = (size, repr([r for r in self.regions if r.get("fill") == "creases" or r.get("op") == "cut" or r.get("kind") == MK.BRUSH]), self.sex, on); self._relief_want = key
        if self._relief_key == key: return
        has = on and any(r.get("on", True) and r.get("fill") == "creases" and r.get("op") == "add" and r.get("kind") == "lekku" for r in self.regions)   # (scalp: none)
        if has and size[0] > STROKE[0]:
            if self._relief_bg != key:
                self._relief_bg = key; regions, cfg, sex, setup = copy.deepcopy(self.regions), self.owner.cfg, self.sex, self.setup()
                w = _Worker(self); self._relief_worker = w
                w.done.connect(lambda tex, k=key: self._relief_ready(k, tex)); w.failed.connect(lambda t, k=key: self._relief_ready(k, None, t))
                w.start(lambda: self._relief_tex(regions, size, cfg, sex, setup)); self._show_work()
            return
        self._relief_key = key; tex = self._relief_tex(self.regions, size, self.owner.cfg, self.sex, self.setup()) if has else None
        self.view.set_texture("marks.msn", self._lnorm if tex is None else tex)

    @staticmethod
    def _relief_tex(regions, size, cfg, sex, setup):
        """the layer normal map with the crease relief (RGB uint8 at size), or None (no crease region / no layer normal)"""
        h = MK.compose_height(regions, *size)
        if h is None: return None
        base = MK.layer_normal_rgba(cfg, sex, size, setup)
        return None if base is None else LCR.add_relief(base, h)[..., :3]

    def _relief_ready(self, key, tex, error=None):
        if self._relief_bg == key: self._relief_bg = None
        self._show_work()
        if error: self.say("Crease relief: " + error); return
        if key != self._relief_want: return                                     # settings changed meanwhile: a newer relief follows
        self._relief_key = key; self.view.set_texture("marks.msn", self._lnorm if tex is None else tex)

    def _show_work(self):
        """the status line's note while the sharp (2x / 4x) preview is still being made in the background"""
        parts = (["pattern"] if self._bg_key is not None else []) + (["crease relief"] if self._relief_bg is not None else [])
        self.work.setText("Sharpening the %dx preview: %s ..." % (max(1, self.full_size()[0] // MK.TEX_W), " + ".join(parts)) if parts else "")

    def say(self, text): self.status.setText(text)

    # ------------------------------------------------------------------ regions
    def _ridx(self, row): return len(self.regions) - 1 - row if 0 <= row < len(self.regions) else -1     # the list shows the top layer first

    def _row_of(self, i): return len(self.regions) - 1 - i if 0 <= i < len(self.regions) else -1

    def _cur_idx(self): return self._ridx(self.list.currentRow())

    def _brush_idx(self): return next((k for k, r in enumerate(self.regions) if r.get("kind") == MK.BRUSH), len(self.regions))

    def add_region(self, kind, **kw):
        r = MK.new_region(kind, **kw); i = self._cur_idx()
        if kind == "lekku" and not kw:
            r.update(a0=20.0, a1=30.0)
        at = i + 1 if 0 <= i and self.regions[i].get("kind") != MK.BRUSH else self._brush_idx()   # above the selected region, else just under the hand painting
        self.regions.insert(at, r); self.refresh_list(at); self.preview_timer.start()
        if kind == "lekku" and not kw: self.say("New band: press Pick next to From, click on the lekku where it starts; then Pick next to To.")
        return r

    def dup_region(self):
        i = self._cur_idx()
        if i < 0: return
        if self.regions[i].get("kind") == MK.BRUSH: self.say("There is one hand painting: it cannot be copied."); return
        self.regions.insert(i + 1, dict(self.regions[i])); self.refresh_list(i + 1); self.preview_timer.start()

    def del_region(self):
        i = self._cur_idx()
        if i < 0: return
        if self.regions[i].get("kind") == MK.BRUSH: self.say("The hand painting stays in the list: untick it to hide it, or use Clear painting (Tools)."); return
        del self.regions[i]; self.refresh_list(min(i, len(self.regions) - 1)); self.preview_timer.start()

    def move_region(self, up):
        i = self._cur_idx(); j = i + (1 if up else -1)
        if i < 0 or not (0 <= j < len(self.regions)): return
        self.regions[i], self.regions[j] = self.regions[j], self.regions[i]; self.refresh_list(j); self.preview_timer.start()

    def refresh_list(self, sel=None):
        """sel: a region index (the list shows them top layer first)"""
        self.list.blockSignals(True); self.list.clear()
        for r in reversed(self.regions):
            it = QListWidgetItem(MK.describe(r)); it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(Qt.Checked if r.get("on", True) else Qt.Unchecked)
            if r.get("kind") == MK.BRUSH: fnt = it.font(); fnt.setItalic(True); it.setFont(fnt)
            self.list.addItem(it)
        self.list.blockSignals(False)
        if sel is not None: self.list.setCurrentRow(self._row_of(sel)); self.select_region(sel)

    def item_checked(self, it):
        i = self._ridx(self.list.row(it))
        if 0 <= i < len(self.regions): self.regions[i]["on"] = it.checkState() == Qt.Checked; self.preview_timer.start()

    def cur(self):
        i = self._cur_idx(); return self.regions[i] if 0 <= i < len(self.regions) else None

    def select_region(self, i):
        r = self.regions[i] if 0 <= i < len(self.regions) else None
        brush = r is not None and r.get("kind") == MK.BRUSH; self.brush_note.setVisible(brush)
        self.editor.setVisible(r is not None and not brush)
        if r is None or brush: return
        self._loading = True
        try:
            self.e_name.setText(r.get("name", "")); self.e_op.setCurrentIndex(0 if r["op"] == "add" else 1); self.e_side.setCurrentIndex(MK.SIDES.index(r["side"]))
            self.e_a0.set(r["a0"]); self.e_a1.set(r["a1"]); self.e_tip.setChecked(r["to_tip"]); self.e_around.setCurrentIndex(MK.AROUND.index(r["around"]))
            self.e_width.set(r["width"]); self.e_offset.set(r["offset"]); self.e_reach.set(r["reach"]); self.e_fill.setCurrentIndex(MK.FILLS.index(r["fill"]))
            self.e_density.set(r["density"]); self.e_dot.set(r["dot"]); self.e_seed.setValue(int(r["seed"])); self.e_mirror.setChecked(r["mirror"])
            self.e_period.set(r["period"]); self.e_duty.set(r["duty"]); self.e_feather.set(r["feather"]); self.e_wamp.set(r["wave_amp"]); self.e_wlen.set(r["wave_len"])
            self.e_strength.set(r["strength"])
            cp = LCR.params(r)
            for k, w in self.e_crease.items(): w.set(cp[k])
            look = r.get("c_look", "Custom"); self.e_look.setCurrentIndex(max(0, self.e_look.findText(look if look in LCR.LOOKS else "Custom")))
        finally: self._loading = False
        self.show_fields(r)

    def show_fields(self, r):
        keys = {"name", "op", "side", "fill", "feather", "wave_amp", "strength"}
        if r["kind"] == "lekku":
            keys |= {"a0", "a1", "around"}
            if r["around"] != "full": keys.add("width")
            if r["around"] == "stripe": keys.add("offset")
        else: keys.add("reach")
        if r["fill"] == "speckles": keys |= {"density", "dot", "seed"}
        if r["fill"] == "creases": keys |= {"c_look", "seed", *CREASE_KEYS}
        if r["fill"] in ("rings", "lines"): keys |= {"period", "duty"}
        if r["wave_amp"] > 0: keys.add("wave_len")
        self._show_rows(keys); self.e_a1.setEnabled(not r["to_tip"])
        scalp = r["kind"] != "lekku"; it = self.e_fill.model().item(MK.FILLS.index("creases"))   # creases follow the lekku's rings: nothing on the scalp (11-24)
        it.setEnabled(not scalp or r["fill"] == "creases"); it.setToolTip("Lekku bands only: the creases follow the lekku's rings" if scalp else "")
        if scalp and r["fill"] == "creases": self.say("Creases only exist on the lekku: this scalp region draws nothing. Pick another fill, or use a lekku band.")

    def set_param(self, key, value):
        if self._loading: return
        r = self.cur()
        if r is None or r.get("kind") == MK.BRUSH: return
        r[key] = value
        if key in ("around", "fill", "wave_amp", "to_tip"): self.show_fields(r)
        it = self.list.currentItem()
        if it is not None: self.list.blockSignals(True); it.setText(MK.describe(r)); self.list.blockSignals(False)
        self.preview_timer.start()

    def set_crease(self, key, value):
        """a crease control changed: the region's look becomes 'Custom'"""
        if self._loading or self.cur() is None: return
        self.cur()["c_look"] = "Custom"; self.e_look.setCurrentIndex(self.e_look.findText("Custom")); self.set_param(key, value)

    def crease_look(self, i):
        r = self.cur(); name = self.e_look.itemText(i)
        if r is None or name not in LCR.LOOKS: return
        r.update(LCR.params(name)); r["c_look"] = name; self.select_region(self._cur_idx()); self.preview_timer.start()

    def quick_start(self, i):
        name = self.quick.itemText(i); self.quick.setCurrentIndex(0)
        if i == 0: return
        q = {"Painted tips": [("lekku", dict(name="Tips", a0=45.0, to_tip=True, feather=1.5))],
             "Root bands": [("lekku", dict(name="Band", a0=17.0, a1=19.0, feather=0.3)), ("lekku", dict(name="Band", a0=21.0, a1=22.0, feather=0.3))],
             "Freckles": [("lekku", dict(name="Freckles", a0=14.0, a1=45.0, around="outer", width=9.0, fill="speckles", density=0.8, dot=0.25, feather=3.0, mirror=False)),
                          ("scalp", dict(name="Freckles", reach=5.0, fill="speckles", density=0.8, dot=0.25, feather=2.0, mirror=False))],
             "Two-tone (left lekku)": [("lekku", dict(name="Two-tone", side="left", a0=14.0, to_tip=True, feather=0.4)), ("scalp", dict(name="Two-tone", side="left", reach=6.0, feather=1.5))],
             "Stripe down the back": [("lekku", dict(name="Stripe", a0=14.0, to_tip=True, around="stripe", width=1.5, offset=0.0, feather=0.4)),
                                      ("scalp", dict(name="Stripe", reach=3.0, fill="lines", period=34.0, duty=0.05, feather=0.4))],
             "Rings": [("lekku", dict(name="Rings", a0=25.0, to_tip=True, fill="rings", period=6.0, duty=0.35, feather=0.4))],
             "Scalp blush": [("scalp", dict(name="Blush", reach=6.0, feather=4.0, strength=0.7))],
             "Creases": [("lekku", dict(name="Creases", a0=MK.A_START, to_tip=True, fill="creases", feather=0.0, c_look="Subtle", **LCR.params("Subtle")))]}[name]
        for kind, kw in q: self.add_region(kind, **kw)
        self.say("Added '%s': select a region in the list to change it." % name)

    # ------------------------------------------------------------------ picking and the brush
    def arm_pick(self, what):
        if self.cur() is None or self.cur().get("kind") == MK.BRUSH: return
        self.view.cancel_shape()
        self.arm = what; self.view.brush_units = 0.25
        self.say({"a0": "Click on the lekku where the band STARTS.", "a1": "Click on the lekku where the band ENDS.", "offset": "Click on the lekku where the stripe runs.",
                  "reach": "Click on the scalp where the region should reach up to."}[what])

    def on_hit(self, h):
        part, tri, bary, point = h[:4]; spos = h[4] if len(h) > 4 else None; ppx = h[5] if len(h) > 5 else None
        if self.layer is None or part != "marks": return
        uv = MK.uv_at(self.layer, tri, bary); w = MK.where(uv)
        if self.arm:
            what = self.arm; self.arm = None; self._ring_size()
            r = self.cur()
            if r is None: return
            if what in ("a0", "a1", "offset") and w[0] != "lekku":
                if what == "a0": r["a0"] = MK.A_START; self.say("That is the scalp: the band starts at the roots.")
                else: self.say("That is the scalp, not a lekku: press Pick and click on a lekku."); return
            elif what == "a0": r["a0"] = round(w[2] * 2) / 2
            elif what == "a1": r["a1"] = round(w[2] * 2) / 2; r["to_tip"] = False
            elif what == "offset": r["offset"] = round(w[3] * 4) / 4
            elif what == "reach":
                if w[0] != "scalp": r["reach"] = 0.0; self.say("That is a lekku: the scalp region was set to the roots only.")
                else: r["reach"] = round(max(0.0, w[1]) * 4) / 4
            if what == "a0" and r["a0"] >= r["a1"]: r["a1"] = min(MK.A_END, r["a0"] + 4.0)                 # a start past the end moves the end along
            if what == "a1" and r["a1"] < r["a0"]: r["a0"], r["a1"] = r["a1"], r["a0"]
            self.select_region(self._cur_idx()); self.set_param("on", r.get("on", True))
            if what == "a0" and not r["to_tip"]: self.say("Start set (%.1f). Now press Pick next to To, or tick 'to the tip'." % r["a0"])
            return
        if self.tool is None:
            if w[0] == "lekku": self.say("%s lekku: %.1f units from the top of the head, %.1f units from the middle of the outer side." % ("Left" if w[1] < 0 else "Right", w[2], w[3]))
            else: self.say("Scalp: %.1f units above the lekku roots." % w[1])
            return
        if self.tool == "fill":
            if not self._filled: self._filled = True; self.fill_at(uv)                # one fill per click
            return
        self._ensure_layers()
        if not self._in_op: self.undo.begin(); self._in_op = True
        cur = (tri, uv, np.asarray(point, float), spos)
        if self.last_hit is None: self._dab(None, cur)
        else:
            prev = self.last_hit
            for nxt in self._walk(self.last_hit, cur):                                 # the way from the last hit along the surface, hit by hit
                if nxt is None: prev = None; continue                                  # a real gap (silhouette, a cut in the picture): no line across it
                self._dab(prev, nxt); prev = nxt
        self.last_hit = cur
        if not self.stroke_timer.isActive(): self.stroke_timer.start()            # the redraw is the slow part: once per 40 ms, not per hit

    def _dab(self, a, b):
        """paint (or erase) round hit b, along the surface from hit a when given: measured on the lekku itself (MK.stamp3d), so the brush is the same on
        every part of the layout - stretched, cut or not"""
        p1 = b[2]; p0 = p1 if a is None else a[2]
        kw = dict(target=1 if self.t_neg.isChecked() else 0, erase=self.tool == "eraser", on_box=lambda bx: self.undo.touch((self.paint, self.erase), bx))
        brush = (self.b_size.value(), self.b_hard.value(), kw["target"], kw["erase"])            # behind=: the last dab ended at p0 with this same brush (12-17)
        same = a is not None and self._last_brush == brush; self._last_brush = brush
        self._dirty(MK.stamp3d(self.layer, (self.paint, self.erase), p0, p1, brush[0], brush[1], behind=same, **kw))
        if self.t_mirror.isChecked():                                                        # the mirrored spots on the lekku, painted by the same 3D brush
            m1 = MK.mirror_point3d(self.layer, p1, b[1])                                     # (fill and the copy buttons: MK.mirror_texels, the same rule)
            end, self._mirror_end = self._mirror_end, m1
            if m1 is None: return
            m0 = m1 if a is None else MK.mirror_point3d(self.layer, p0, a[1])
            if m0 is None or np.linalg.norm(m1 - m0) > 3.0 * np.linalg.norm(p1 - p0) + 0.25: m0 = m1      # (+0.25, 11-24: where the two sides differ
                                                                                                       # ~0.4 units the mirror slides over the facets in
                                                                                                       # 0.1-0.15 steps; +0.05 broke the line there)
            self._dirty(MK.stamp3d(self.layer, (self.paint, self.erase), m0, m1, brush[0], brush[1], behind=same and end is not None and np.allclose(m0, end), **kw))
        else: self._mirror_end = None

    def _near(self, a, b):
        """two hits close enough on the lekku to paint straight from one to the other (a chord this short follows the surface)"""
        return float(np.linalg.norm(b[2] - a[2])) <= max(0.08, 0.5 * self.b_size.value())

    def _walk(self, a, b, depth=0):
        """the hits from a (not included) to b along the surface (11-24, the stray lines): painting straight from one hit to the next is only right when
        they are close on the lekku. Otherwise the screen point halfway is picked and both halves are walked again, down to under half a pixel; what is
        still apart then is a real gap (a silhouette, the far side, the other lekku) and gets None (no line across it).
        hits: (triangle, uv, 3D point, screen position)"""
        if self._near(a, b): return [b]
        if depth >= 12 or a[3] is None or b[3] is None: return [None, b]
        mx, my = (a[3][0] + b[3][0]) / 2.0, (a[3][1] + b[3][1]) / 2.0
        if math.hypot(b[3][0] - a[3][0], b[3][1] - a[3][1]) < 0.5: return [None, b]
        r = self.view.pick(G.QPointF(mx, my), "marks")
        if r is None: return [None, b]                                                 # off the lekku in between
        mid = (r[0], MK.uv_at(self.layer, r[0], r[1]), np.asarray(r[2], float), (mx, my))
        return self._walk(a, mid, depth + 1) + self._walk(mid, b, depth + 1)

    def on_stroke_end(self):
        self.last_hit = None; self._filled = False; self._last_brush = None; self._mirror_end = None
        if self._in_op: self.undo.end(); self._in_op = False; self._undo_btns()
        if self.stroke_timer.isActive(): self.stroke_timer.stop(); self.stroke_redraw(final=True)   # the last dabs now; the sharp version half a second later

    def fill_at(self, uv):
        """the paint bucket at uv (11-24): the hand painting has three 'colours' - empty, paint, negative (a texel counts as painted from 'Border strength'
        up). The clicked spot's colour, as far as it reaches unbroken (inside the layout, across its seams), becomes the 'Fills with' choice. An empty area also
        stops at the regions / picture with that option"""
        self._ensure_layers(); thr = int(round(self.f_thr.value() * 255)); QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            H, W = self.paint.shape; x, y = min(W - 1, int(uv[0] * W)), min(H - 1, int(uv[1] * H))
            neg_, pos_ = self.erase >= thr, self.paint >= thr
            kind = "negative" if neg_[y, x] else "paint" if pos_[y, x] else "empty"
            bar = ~neg_ if kind == "negative" else ~(pos_ & ~neg_) if kind == "paint" else (pos_ | neg_)
            if kind == "empty" and self.f_src.currentIndex() == 1:
                key = (repr([r for r in self.regions if r.get("kind") != MK.BRUSH]), id(self.picture))
                if self._fill_regions_key != key:
                    self._fill_regions = MK.compose([r for r in self.regions if r.get("kind") != MK.BRUSH], MK.LAYER_W, MK.LAYER_H, picture=self.picture) >= thr / 255.0
                    self._fill_regions_key = key
                bar = bar | self._fill_regions
            res = MK.fill_region(self.layer, uv, bar, grow=int(round(self.f_grow.value())))
        finally: QApplication.restoreOverrideCursor()
        if res is None: self.say("Nothing to fill there (outside the lekku, or the area is only a soft edge)."); return
        box, m = res; x0, y0, x1, y1 = box
        mode = self.f_with.currentIndex(); into = ("negative" if self.t_neg.isChecked() else "paint", "paint", "negative", "nothing")[mode]
        self.undo.begin(); self.undo.touch((self.paint, self.erase), box)
        p, e = self.paint[y0:y1, x0:x1], self.erase[y0:y1, x0:x1]
        p[m] = 255 if into == "paint" else 0; e[m] = 255 if into == "negative" else 0
        self._dirty(box)
        if self.t_mirror.isChecked():                                                        # the other side: each texel there looks up its exact mirror
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                side = lambda yy, xx: MK.side_of(self.layer, yy, xx); fy, fx = np.nonzero(m); fy, fx = fy + y0, fx + x0
                dy, dx = MK.mirror_area(self.layer, fy, fx, side)
                if len(dy):
                    v = MK.sample(m.astype(np.float32), MK.mirror_texels(self.layer, dy, dx), origin=(x0, y0)) > 0.5; dy, dx = dy[v], dx[v]
                if len(dy):
                    tb = (int(dx.min()), int(dy.min()), int(dx.max()) + 1, int(dy.max()) + 1); self.undo.touch((self.paint, self.erase), tb)
                    self.paint[dy, dx] = 255 if into == "paint" else 0; self.erase[dy, dx] = 255 if into == "negative" else 0; self._dirty(tb)
            finally: QApplication.restoreOverrideCursor()
        self.undo.end(); self._undo_btns(); self.stroke_redraw(final=True)
        self.say("Filled %.1f square units (%s area -> %s)." % (m.sum() / float(MK.K * MK.LAYER_SCALE) ** 2, kind, into))

    def mirror_copy(self, to_right):
        """the hand painting of one side copied over the other (the scalp mirrored about its middle, the lekku halves as laid out), undo brings it back"""
        if self.paint is None or not (self.paint.any() or self.erase.any()): self.say("Nothing painted yet."); return
        H, W = self.paint.shape; src = -1 if to_right else 1
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:                                                                                          # every texel the copy can touch on the other side looks up
            side = lambda yy, xx: MK.side_of(self.layer, yy, xx, W, H)                                # its EXACT mirror (MK.mirror_texels) and takes the painting
            py, px = np.nonzero((self.paint > 0) | (self.erase > 0)); s_ = side(py, px)               # there: the mirrors of what is painted on this side, and
            sy, sx = py[s_ == src], px[s_ == src]; dy0, dx0 = py[s_ == -src], px[s_ == -src]          # whatever is painted on the other side now (replaced)
            ay, ax = MK.mirror_area(self.layer, sy, sx, side, W, H) if len(sy) else (sy, sx)
            k = np.unique(np.r_[ay * W + ax, dy0 * W + dx0]); dy, dx = k // W, k % W
            if not len(dy): self.say("Nothing painted on the %s side." % ("left" if to_right else "right")); return
            tgt = MK.mirror_texels(self.layer, dy, dx, W, H); vals = [MK.sample(L_, tgt) for L_ in (self.paint, self.erase)]
            box = (int(dx.min()), int(dy.min()), int(dx.max()) + 1, int(dy.max()) + 1)
            self.undo.begin(); self.undo.touch((self.paint, self.erase), box)
            for L_, v in zip((self.paint, self.erase), vals): L_[dy, dx] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
        finally: QApplication.restoreOverrideCursor()
        self.undo.end(); self._undo_btns(); self._dirty(box); self.stroke_redraw(final=True)
        self.say("Copied the %s side's hand painting over the %s side (Ctrl+Z undoes it)." % (("left", "right") if to_right else ("right", "left")))

    def clear_brush(self):
        """Clear painting: everything painted by hand (undo brings it back)"""
        if self.paint is None: return
        T = LayerUndo.T; H, W = self.paint.shape; self.undo.begin()
        for l in (self.paint, self.erase):
            for ty, tx in zip(*np.nonzero(l.reshape(H // T, T, W // T, T).any((1, 3)))): self.undo.touch((self.paint, self.erase), (tx * T, ty * T, (tx + 1) * T, (ty + 1) * T))
        self.paint[:] = 0; self.erase[:] = 0; self.undo.end(); self._undo_btns(); self._dirty((0, 0, W, H)); self.stroke_redraw(final=True)

    # ------------------------------------------------------------------ picture
    def import_picture(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import picture", os.path.dirname(self.pic_path or ""), "Pictures (*.png *.dds *.tga *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not p: return
        self.pic_path = p; self.reload_picture()

    def reload_picture(self):
        if not self.pic_path: return
        try: self.picture, note = MK.picture_mask(self.pic_path, ("auto", "alpha", "brightness", "guide")[self.p_use.currentIndex()], self.p_inv.isChecked())
        except Exception as exc: QMessageBox.warning(self, TITLE, "Could not read the picture:\n%s" % exc); return
        self.p_info.setText("%s: %s." % (os.path.basename(self.pic_path), note))
        if not self.x_name.text(): self.x_name.setText(os.path.splitext(os.path.basename(self.pic_path))[0])
        self.preview_timer.start()

    def remove_picture(self):
        self.picture = None; self.pic_path = None; self.p_info.setText("No picture."); self.preview_timer.start()

    def save_guide(self):
        if self.layer is None: return
        p, _ = QFileDialog.getSaveFileName(self, "Save painting guide", "Lekku markings guide - %s.png" % self.style, "PNG (*.png)")
        if not p: return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            m = MK.compose(self.regions, picture=self.picture, paint=self.paint, erase=self.erase); MK.outline(self.layer, p, m)
            from PIL import Image
            mp = os.path.splitext(p)[0] + " - marking.png"; Image.fromarray((m * 255 + 0.5).astype(np.uint8)).save(mp)
        finally: QApplication.restoreOverrideCursor()
        self.say("Saved %s (the layout: light blue = this style, pink = the junction, do not paint there; black = the current marking) and %s (the marking "
                 "alone, white on black). Paint on the guide in any colour but white / light blue / pink (or white on the black one) and bring it back with "
                 "Import picture." % (os.path.basename(p), os.path.basename(mp)))

    # ------------------------------------------------------------------ colour, designs, export
    def _colour_btn(self):
        c = self.colour; self.c_btn.setStyleSheet("QPushButton { background: %s; color: %s; }" % (c.name(), "#000" if c.lightness() > 140 else "#fff"))

    def pick_colour(self):
        c = QColorDialog.getColor(self.colour, self, "Preview colour")
        if c.isValid(): self.colour = c; self._colour_btn(); self.preview_timer.start()

    def new_design(self):
        if (any(r.get("kind") != MK.BRUSH for r in self.regions) or self.picture is not None or self.paint is not None) and QMessageBox.question(self, TITLE, "Start a new marking (the current one is not saved)?") != QMessageBox.Yes: return
        self.regions = [MK.brush_region()]; self.picture = self.paint = self.erase = None; self.pic_path = None; self.design_path = None; self.p_info.setText("No picture.")
        self.undo.clear(); self._undo_btns()
        self.x_name.clear(); self.refresh_list(-1); self.update_preview()

    def save_design(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save design", self.design_path or (self.x_name.text() or "Lekku marking") + ".json", "Lekku marking design (*.json)")
        if not p: return
        MK.save_design(p, self.regions, self.picture, self.paint, self.erase, extra=dict(name=self.x_name.text(), pack=self.x_pack.currentText(), colour=self.colour.name()))
        self.design_path = p; self.say("Saved " + p)

    def open_design(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open design", os.path.dirname(self.design_path or ""), "Lekku marking design (*.json)")
        if not p: return
        try: self.regions, self.picture, self.paint, self.erase, extra = MK.load_design(p)
        except Exception as exc: QMessageBox.warning(self, TITLE, "Could not open the design:\n%s" % exc); return
        self.undo.clear(); self._undo_btns()
        self.design_path = p; self.x_name.setText(extra.get("name", "")); self.x_pack.setEditText(extra.get("pack", "") or self.x_pack.currentText())
        if extra.get("colour"): self.colour = QColor(extra["colour"]); self._colour_btn()
        self.p_info.setText("Picture from the design." if self.picture is not None else "No picture."); self.refresh_list(-1); self.update_preview()

    def pick_out(self):
        p = QFileDialog.getExistingDirectory(self, "Mod folder for the marking", self.x_out.text())
        if p: self.x_out.setText(p); self.fill_packs()

    def fill_packs(self):
        cur = self.x_pack.currentText(); self.x_pack.clear(); packs = MK.list_packs(self.x_out.text()) if self.x_out.text() else []
        self.x_pack.addItems(packs or ["My Markings"]); self.x_pack.setEditText(cur or (packs[0] if packs else "My Markings"))

    def export(self):
        out = self.x_out.text().strip()
        if not out: QMessageBox.information(self, TITLE, "Choose the mod folder first."); return
        sc = self.x_size.currentData()                                                   # regions drawn at the export size itself (sharp at double size)
        m = MK.compose(self.regions, int(MK.TEX_W * sc), int(MK.TEX_H * sc), picture=self.picture, paint=self.paint, erase=self.erase)
        pack, name = self.x_pack.currentText().strip(), self.x_name.text().strip()
        target = os.path.join(out, MK.PACKS, MK.safe_name(pack), MK.safe_name(name) + ".dds")
        if os.path.exists(target) and QMessageBox.question(self, TITLE, "%s already exists. Replace it?" % target) != QMessageBox.Yes: return
        QApplication.setOverrideCursor(Qt.WaitCursor); self.x_info.setText("exporting …"); QApplication.processEvents()
        relief = None; W_, H_ = int(MK.TEX_W * sc), int(MK.TEX_H * sc)
        h = MK.compose_height(self.regions, W_, H_, erase=self.erase) if self.x_relief.isChecked() else None
        if h is not None:
            relief = {}
            for sx in ("female", "male"):
                base = MK.layer_normal_rgba(self.owner.cfg, sx, (W_, H_), self.setup())
                if base is not None: relief[sx] = LCR.add_relief(base, h)
        try: files = MK.export(m, out, pack, name, log=lambda s: None, scale=self.x_size.currentData(), relief=relief)
        except Exception as exc:
            QApplication.restoreOverrideCursor(); self.x_info.setText(""); QMessageBox.warning(self, TITLE, str(exc)); return
        QApplication.restoreOverrideCursor(); self.fill_packs()
        self.x_info.setText("Exported '%s: %s' (%d files) to %s. Install / enable that folder as a mod (after Twi'lek Race 2.0); in game it is in the Lekku "
                            "Layer pattern sliders as '%s: %s'." % (MK.safe_name(pack), MK.safe_name(name), len(files), os.path.dirname(files[0]), MK.safe_name(pack), MK.safe_name(name)))
        try: self.owner.log("Lekku marking exported: " + files[0])
        except Exception: pass
