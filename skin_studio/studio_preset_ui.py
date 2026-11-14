"""
studio_preset_ui - the 'Preset layers' window (2026-11-12): every face layer of the RaceMenu preset shown on the Studio's views (skin tone, tints, face paint)
with an on / off box, its colour and amount; layers whose picture is not installed in the load order are listed greyed out.
"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout

import studio_preset as P


def _swatch(rgb):
    pm = QPixmap(16, 16); pm.fill(QColor(*(int(round(float(c) * 255)) for c in rgb))); return QIcon(pm)


class PresetLayers(QDialog):
    def __init__(self, owner):
        super().__init__(owner); self.owner = owner; self.setWindowTitle("Preset layers"); self.resize(460, 520); self.setModal(False)
        v = QVBoxLayout(self)
        self.head = QLabel(); self.head.setWordWrap(True); self.head.setStyleSheet("color:#9aa1ad"); v.addWidget(self.head)
        self.list = QListWidget(); v.addWidget(self.list, 1); self.list.itemChanged.connect(self.changed)
        h = QHBoxLayout(); v.addLayout(h)
        for text, on in (("All on", True), ("All off", False)):
            b = QPushButton(text); b.clicked.connect((lambda o: lambda: self.set_all(o))(on)); h.addWidget(b)
        h.addStretch(1); b = QPushButton("Close"); b.clicked.connect(self.hide); h.addWidget(b)
        note = QLabel("The lekku markings of the preset are in the Lekku markings window. Body, hand and feet overlays are not shown (the Studio has no body).")
        note.setWordWrap(True); note.setStyleSheet("color:#9aa1ad"); v.addWidget(note)

    def refill(self):
        pr = self.owner.preset; self.list.blockSignals(True); self.list.clear()
        if pr is None: self.head.setText("No preset loaded."); self.list.blockSignals(False); return
        rows = P.layer_list(pr, self.owner.preset_resolver); miss = 0
        for r in rows:
            amount = "" if r["kind"] == "Skin tone" else "  %d %%" % round(r["amount"] * 100)
            hexc = "#%02x%02x%02x" % tuple(int(round(float(c) * 255)) for c in r["rgb"])
            text = "%s%s  %s%s" % (r["kind"], (": " + r["name"]) if r["name"] else "", hexc, amount)
            it = QListWidgetItem(_swatch(r["rgb"]), text); it.setData(Qt.UserRole, r["key"])
            if r["found"]:
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(Qt.Unchecked if r["key"] in self.owner.preset_off else Qt.Checked)
            else:
                miss += 1; it.setText(text + "   (not installed)"); it.setFlags(it.flags() & ~Qt.ItemIsEnabled); it.setToolTip(r.get("tex", ""))
            self.list.addItem(it)
        self.list.blockSignals(False)
        self.head.setText("'%s': %d layers%s. Untick a layer to see the face without it." % (pr["name"], len(rows), ("; %d not installed in this load order" % miss) if miss else ""))

    def changed(self, it):
        key = it.data(Qt.UserRole)
        if key is not None: self.owner.set_preset_layer(tuple(key), it.checkState() == Qt.Checked)

    def set_all(self, on):
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.flags() & Qt.ItemIsUserCheckable and (it.checkState() == Qt.Checked) != on:
                self.list.blockSignals(True); it.setCheckState(Qt.Checked if on else Qt.Unchecked); self.list.blockSignals(False)
                (self.owner.preset_off.discard if on else self.owner.preset_off.add)(tuple(it.data(Qt.UserRole)))
        if self.owner.preset is not None: self.owner.set_preset_layer(("tone", 0), ("tone", 0) not in self.owner.preset_off)    # rebuilds the look once
