# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
DMD panel (ViALUX): DMD control (same shape as the SLM controls), camera-DMD affine calibration
(same shape as the SLM calibration), picked spots -> DMD patterns, and a pattern preview.
"""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QSplitter, QHBoxLayout

from minimiao import logger

try:
    from . import custom_widgets as cw
except ImportError:
    from minimiao.gui import custom_widgets as cw


class DMDPanel(QWidget):
    # DMD control
    Signal_dmd_load = pyqtSignal(str, int)        # file, slot
    Signal_dmd_display = pyqtSignal(int)          # slot
    Signal_dmd_all = pyqtSignal(bool)             # True: all mirrors on, False: all off
    Signal_dmd_orientation = pyqtSignal(bool, bool)  # upside down, invert
    # spots -> patterns
    Signal_dmd_compute = pyqtSignal(str, float)   # mode, spot radius (DMD px)
    Signal_dmd_match = pyqtSignal(float)          # spot radius: same spots / slots as the holograms
    # calibration
    Signal_dmd_calib_auto = pyqtSignal(dict)
    Signal_dmd_calib_load = pyqtSignal()
    Signal_dmd_calib_check = pyqtSignal(dict)

    def __init__(self, logg=None, parent=None):
        super().__init__(parent)
        self.logg = logg or logger.setup_logging()
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self._create_calibration_group())
        splitter.addWidget(self._create_control_group())
        splitter.addWidget(self._create_preview())
        layout.addWidget(splitter)
        self.setLayout(layout)
        self._connect()

    # ---- DMD control (same shape as the SLM controls) -------------------------
    def _create_control_group(self):
        group = cw.GroupWidget()
        area, g = cw.create_scroll_area("G")
        self.QPushButton_DMD_Load = cw.PushButtonWidget('Load Pattern')
        self.QPushButton_DMD_Display = cw.PushButtonWidget('Display Pattern')
        self.QSpinBox_DMD_Slot = cw.SpinBoxWidget(0, 1024, 1, 1)
        self.QLineEdit_DMD_Pattern = cw.LineEditWidget(True)
        self.QPushButton_DMD_AllOn = cw.PushButtonWidget('All On')
        self.QPushButton_DMD_AllOff = cw.PushButtonWidget('All Off')
        self.QPushButton_DMD_UpsideDown = cw.PushButtonWidget('Upside Down', checkable=True)
        self.QPushButton_DMD_Invert = cw.PushButtonWidget('Invert', checkable=True)
        self.QDoubleSpinBox_DMD_Radius = cw.DoubleSpinBoxWidget(0.5, 500, 0.5, 1, 4.0)
        self.QComboBox_DMD_Mode = cw.ComboBoxWidget(list_items=["Sequential", "Simultaneous", "Hybrid"])
        self.QComboBox_DMD_Mode.setCurrentText("Simultaneous")
        self.QPushButton_DMD_Compute = cw.PushButtonWidget('Spots -> DMD')
        self.QPushButton_DMD_Match = cw.PushButtonWidget('Match Holograms')
        self.QLabel_DMD_Status = cw.LabelWidget('DMD: -')
        self.QLabel_DMD_Status.setWordWrap(True)

        g.addWidget(cw.LabelWidget('ViALUX DMD'), 0, 0, 1, 3)
        g.addWidget(cw.FrameWidget(), 1, 0, 1, 3)
        g.addWidget(self.QPushButton_DMD_Load, 2, 0)
        g.addWidget(self.QPushButton_DMD_Display, 2, 1)
        g.addWidget(cw.LabelWidget('Slot'), 3, 0)
        g.addWidget(self.QSpinBox_DMD_Slot, 3, 1)
        g.addWidget(self.QLineEdit_DMD_Pattern, 4, 0, 1, 3)
        g.addWidget(self.QPushButton_DMD_AllOn, 5, 0)
        g.addWidget(self.QPushButton_DMD_AllOff, 5, 1)
        g.addWidget(self.QPushButton_DMD_UpsideDown, 6, 0)
        g.addWidget(self.QPushButton_DMD_Invert, 6, 1)
        g.addWidget(cw.FrameWidget(), 7, 0, 1, 3)
        g.addWidget(cw.LabelWidget('Spot radius / DMD px'), 8, 0)
        g.addWidget(self.QDoubleSpinBox_DMD_Radius, 8, 1)
        g.addWidget(cw.LabelWidget('Mode'), 9, 0)
        g.addWidget(self.QComboBox_DMD_Mode, 9, 1)
        g.addWidget(self.QPushButton_DMD_Compute, 10, 0)
        g.addWidget(cw.LabelWidget('picked spots -> DMD slots 1..N'), 10, 1, 1, 2)
        g.addWidget(self.QPushButton_DMD_Match, 11, 0)
        g.addWidget(cw.LabelWidget('same spots as SLM slots 1..N (last Compute CGH)'), 11, 1, 1, 2)
        g.addWidget(self.QLabel_DMD_Status, 12, 0, 1, 3)
        hl = QHBoxLayout(group)
        hl.addWidget(area)
        return group

    # ---- calibration (same shape as the SLM calibration) ----------------------
    def _create_calibration_group(self):
        group = cw.GroupWidget()
        area, g = cw.create_scroll_area("G")
        self.QPushButton_DMD_Calib_Auto = cw.PushButtonWidget('Auto Calibrate')
        self.QPushButton_DMD_Calib_Load = cw.PushButtonWidget('Load Calib')
        self.QSpinBox_DMD_Calib_Grid = cw.SpinBoxWidget(2, 10, 1, 4)
        self.QDoubleSpinBox_DMD_Calib_Span = cw.DoubleSpinBoxWidget(0.05, 0.95, 0.05, 2, 0.5)
        self.QSpinBox_DMD_Calib_Settle = cw.SpinBoxWidget(0, 5000, 10, 100)
        self.QSpinBox_DMD_Calib_Average = cw.SpinBoxWidget(1, 20, 1, 3)
        self.QSpinBox_DMD_Calib_Refine = cw.SpinBoxWidget(0, 10, 1, 5)
        self.QPushButton_DMD_Calib_Check = cw.PushButtonWidget('Check Spots')
        self.QLabel_DMD_Calib_Status = cw.LabelWidget('Calibration: none (run Auto Calibrate or Load Calib)')
        self.QLabel_DMD_Calib_Status.setWordWrap(True)

        g.addWidget(cw.LabelWidget('Camera-DMD Affine Calibration'), 0, 0, 1, 3)
        g.addWidget(cw.FrameWidget(), 1, 0, 1, 3)
        g.addWidget(self.QPushButton_DMD_Calib_Auto, 2, 0)
        g.addWidget(self.QPushButton_DMD_Calib_Load, 3, 0)
        g.addWidget(cw.LabelWidget('Grid N x N'), 2, 1)
        g.addWidget(self.QSpinBox_DMD_Calib_Grid, 2, 2)
        g.addWidget(cw.LabelWidget('Span (field)'), 3, 1)
        g.addWidget(self.QDoubleSpinBox_DMD_Calib_Span, 3, 2)
        g.addWidget(cw.LabelWidget('Settle / ms'), 4, 1)
        g.addWidget(self.QSpinBox_DMD_Calib_Settle, 4, 2)
        g.addWidget(cw.LabelWidget('Avg frames'), 5, 1)
        g.addWidget(self.QSpinBox_DMD_Calib_Average, 5, 2)
        g.addWidget(cw.LabelWidget('Refine grid'), 6, 1)
        g.addWidget(self.QSpinBox_DMD_Calib_Refine, 6, 2)
        g.addWidget(self.QPushButton_DMD_Calib_Check, 7, 0)
        g.addWidget(cw.LabelWidget('measures where the picked spots land'), 7, 1, 1, 2)
        g.addWidget(self.QLabel_DMD_Calib_Status, 8, 0, 1, 3)
        hl = QHBoxLayout(group)
        hl.addWidget(area)
        return group

    # ---- pattern preview ---------------------------------------------------------
    def _create_preview(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.pattern_plot = pg.PlotItem()
        self.pattern_plot.setAspectLocked(True)
        self.pattern_plot.invertY(True)
        self.pattern_img_item = pg.ImageItem(axisOrder="row-major")
        self.pattern_plot.addItem(self.pattern_img_item)
        view = pg.GraphicsView()
        view.setCentralItem(self.pattern_plot)
        layout.addWidget(cw.LabelWidget('DMD pattern'))
        layout.addWidget(view, stretch=1)
        return widget

    def _connect(self):
        self.QPushButton_DMD_Load.clicked.connect(
            lambda: self.Signal_dmd_load.emit(self.QLineEdit_DMD_Pattern.text(), self.QSpinBox_DMD_Slot.value()))
        self.QPushButton_DMD_Display.clicked.connect(
            lambda: self.Signal_dmd_display.emit(self.QSpinBox_DMD_Slot.value()))
        self.QPushButton_DMD_AllOn.clicked.connect(lambda: self.Signal_dmd_all.emit(True))
        self.QPushButton_DMD_AllOff.clicked.connect(lambda: self.Signal_dmd_all.emit(False))
        for b in (self.QPushButton_DMD_UpsideDown, self.QPushButton_DMD_Invert):
            b.clicked.connect(lambda: self.Signal_dmd_orientation.emit(*self.get_orientation()))
        self.QPushButton_DMD_Compute.clicked.connect(
            lambda: self.Signal_dmd_compute.emit(self.QComboBox_DMD_Mode.currentText(), self.get_spot_radius()))
        self.QPushButton_DMD_Match.clicked.connect(lambda: self.Signal_dmd_match.emit(self.get_spot_radius()))
        self.QPushButton_DMD_Calib_Auto.clicked.connect(
            lambda: self.Signal_dmd_calib_auto.emit(self.get_calibration_settings()))
        self.QPushButton_DMD_Calib_Load.clicked.connect(self.Signal_dmd_calib_load.emit)
        self.QPushButton_DMD_Calib_Check.clicked.connect(
            lambda: self.Signal_dmd_calib_check.emit(self.get_calibration_settings()))

    # ---- getters / display -------------------------------------------------------
    def get_orientation(self):
        return self.QPushButton_DMD_UpsideDown.isChecked(), self.QPushButton_DMD_Invert.isChecked()

    def get_spot_radius(self):
        return self.QDoubleSpinBox_DMD_Radius.value()

    def get_calibration_settings(self):
        return {"grid": self.QSpinBox_DMD_Calib_Grid.value(), "span": self.QDoubleSpinBox_DMD_Calib_Span.value(),
                "settle_ms": self.QSpinBox_DMD_Calib_Settle.value(),
                "n_avg": self.QSpinBox_DMD_Calib_Average.value(),
                "refine": self.QSpinBox_DMD_Calib_Refine.value(), "radius": self.get_spot_radius()}

    def set_pattern_image(self, img: np.ndarray):
        self.pattern_img_item.setImage(np.asarray(img, dtype=np.uint8), levels=(0, 1))

    def set_pattern_path(self, path: str):
        self.QLineEdit_DMD_Pattern.setText(path)

    def set_status(self, text: str):
        self.QLabel_DMD_Status.setText(text)

    def set_calibration_status(self, text: str):
        self.QLabel_DMD_Calib_Status.setText(text)
