# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""Acquisition panel: one group per acquisition task."""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout

from minimiao import logger

try:
    from . import custom_widgets as cw
except ImportError:
    from minimiao.gui import custom_widgets as cw


class AcqPanel(QWidget):
    Signal_run_sequential = pyqtSignal(int, int)  # first SLM slot, last SLM slot
    Signal_run_power_ramp = pyqtSignal(int, int, float, float, int)  # slots first/last, power first/last, steps

    def __init__(self, logg=None, parent=None):
        super().__init__(parent)
        self.logg = logg or logger.setup_logging()
        self.layout_main = QVBoxLayout(self)
        self.layout_main.addWidget(self._create_sequential_group())
        self.layout_main.addWidget(self._create_power_ramp_group())
        self.layout_main.addStretch(1)
        self.setLayout(self.layout_main)
        self.QPushButton_sequential.clicked.connect(
            lambda: self.Signal_run_sequential.emit(self.QSpinBox_seq_first.value(), self.QSpinBox_seq_last.value()))
        self.QPushButton_power_ramp.clicked.connect(
            lambda: self.Signal_run_power_ramp.emit(self.QSpinBox_ramp_first.value(), self.QSpinBox_ramp_last.value(),
                                                    self.QDoubleSpinBox_ramp_p1.value(),
                                                    self.QDoubleSpinBox_ramp_pn.value(),
                                                    self.QSpinBox_ramp_steps.value()))

    def _create_sequential_group(self):
        group = cw.GroupWidget()
        area, g = cw.create_scroll_area("G")
        self.QSpinBox_seq_first = cw.SpinBoxWidget(1, 1024, 1, 1)
        self.QSpinBox_seq_last = cw.SpinBoxWidget(1, 1024, 1, 6)
        self.QPushButton_sequential = cw.PushButtonWidget("Run Sequential")
        g.addWidget(cw.LabelWidget("Sequential Acquisition (SLM slots)"), 0, 0, 1, 4)
        g.addWidget(cw.LabelWidget("From slot"), 1, 0)
        g.addWidget(self.QSpinBox_seq_first, 1, 1)
        g.addWidget(cw.LabelWidget("To slot"), 1, 2)
        g.addWidget(self.QSpinBox_seq_last, 1, 3)
        g.addWidget(self.QPushButton_sequential, 2, 3)
        g.addWidget(cw.LabelWidget("Per slot: show slot, wait 20 ms, fire the Trigger Box DO / AO rows, record "
                                   "Frame # frames (camera settings from the Ctrl Panel). Esc aborts."), 3, 0, 1, 4)
        hl = QHBoxLayout(group)
        hl.addWidget(area)
        return group

    def _create_power_ramp_group(self):
        group = cw.GroupWidget()
        area, g = cw.create_scroll_area("G")
        self.QSpinBox_ramp_first = cw.SpinBoxWidget(1, 1024, 1, 1)
        self.QSpinBox_ramp_last = cw.SpinBoxWidget(1, 1024, 1, 6)
        self.QDoubleSpinBox_ramp_p1 = cw.DoubleSpinBoxWidget(0, 200, 0.1, 2, 1.0)
        self.QDoubleSpinBox_ramp_pn = cw.DoubleSpinBoxWidget(0, 200, 0.1, 2, 10.0)
        self.QSpinBox_ramp_steps = cw.SpinBoxWidget(1, 1000, 1, 10)
        self.QPushButton_power_ramp = cw.PushButtonWidget("Run Power Ramp")
        g.addWidget(cw.LabelWidget("Power Ramp (SLM slots x laser power)"), 0, 0, 1, 4)
        g.addWidget(cw.LabelWidget("From slot"), 1, 0)
        g.addWidget(self.QSpinBox_ramp_first, 1, 1)
        g.addWidget(cw.LabelWidget("To slot"), 1, 2)
        g.addWidget(self.QSpinBox_ramp_last, 1, 3)
        g.addWidget(cw.LabelWidget("Power p1 / mW"), 2, 0)
        g.addWidget(self.QDoubleSpinBox_ramp_p1, 2, 1)
        g.addWidget(cw.LabelWidget("Power pn / mW"), 2, 2)
        g.addWidget(self.QDoubleSpinBox_ramp_pn, 2, 3)
        g.addWidget(cw.LabelWidget("Steps n"), 3, 0)
        g.addWidget(self.QSpinBox_ramp_steps, 3, 1)
        g.addWidget(self.QPushButton_power_ramp, 3, 3)
        g.addWidget(cw.LabelWidget("For every slot, for every power p1 ... pn (n steps): set the power, then the "
                                   "same as Sequential. Esc aborts."), 4, 0, 1, 4)
        hl = QHBoxLayout(group)
        hl.addWidget(area)
        return group
