# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""Acquisition panel: a simple acquisition on top, then one group per acquisition registered in
minimiao/acquisitions.py."""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout

from minimiao import logger
from minimiao.acquisitions import ACQUISITIONS, Float

try:
    from . import custom_widgets as cw
except ImportError:
    from minimiao.gui import custom_widgets as cw


class AcqPanel(QWidget):
    Signal_run_acquisition = pyqtSignal(str, list)  # acquisition name, parameter values (in order)
    Signal_run_simple = pyqtSignal(int)             # number of acquisitions (one stack each)

    def __init__(self, logg=None, parent=None):
        super().__init__(parent)
        self.logg = logg or logger.setup_logging()
        self.layout_main = QVBoxLayout(self)
        self.layout_main.addWidget(self._create_simple_group())
        for name, acq in ACQUISITIONS.items():
            self.layout_main.addWidget(self._create_group(name, acq))
        self.layout_main.addStretch(1)
        self.setLayout(self.layout_main)

    def _create_simple_group(self):
        group = cw.GroupWidget()
        area, g = cw.create_scroll_area("G")
        self.QSpinBox_simple_n = cw.SpinBoxWidget(1, 100000, 1, 1)
        self.QPushButton_simple = cw.PushButtonWidget("Acquire")
        g.addWidget(cw.LabelWidget("Acquisition"), 0, 0, 1, 4)
        g.addWidget(cw.LabelWidget("Acquisition #"), 1, 0)
        g.addWidget(self.QSpinBox_simple_n, 1, 1)
        g.addWidget(self.QPushButton_simple, 2, 3)
        self.QPushButton_simple.clicked.connect(
            lambda: self.Signal_run_simple.emit(self.QSpinBox_simple_n.value()))
        hl = QHBoxLayout(group)
        hl.addWidget(area)
        return group

    def set_slot_info(self, text):
        if hasattr(self, "QLabel_slot_info"):
            self.QLabel_slot_info.setText(text)

    def _create_group(self, name, acq):
        group = cw.GroupWidget()
        area, g = cw.create_scroll_area("G")
        g.addWidget(cw.LabelWidget(acq["title"]), 0, 0, 1, 4)
        boxes = []
        for i, prm in enumerate(acq["params"]):
            if isinstance(prm, Float):
                box = cw.DoubleSpinBoxWidget(prm.min, prm.max, prm.step, prm.decimals, prm.default)
                setattr(self, f"QDoubleSpinBox_{name}_{i}", box)   # attribute: values are remembered
            else:
                box = cw.SpinBoxWidget(prm.min, prm.max, prm.step, prm.default)
                setattr(self, f"QSpinBox_{name}_{i}", box)
            row, col = 1 + i // 2, 2 * (i % 2)
            g.addWidget(cw.LabelWidget(prm.label), row, col)
            g.addWidget(box, row, col + 1)
            boxes.append(box)
        run = cw.PushButtonWidget("Run")
        setattr(self, f"QPushButton_{name}", run)
        g.addWidget(run, 1 + (len(boxes) + 1) // 2, 3)
        run.clicked.connect(lambda: self.Signal_run_acquisition.emit(name, [b.value() for b in boxes]))
        if name == "sequential":
            self.QLabel_slot_info = cw.LabelWidget("Slots: no holograms computed")
            self.QLabel_slot_info.setWordWrap(True)
            g.addWidget(self.QLabel_slot_info, 2 + (len(boxes) + 1) // 2, 0, 1, 4)
        hl = QHBoxLayout(group)
        hl.addWidget(area)
        return group
