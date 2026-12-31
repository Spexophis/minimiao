# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import json

import numpy as np

from PyQt6.QtCore import pyqtSignal, pyqtSlot, Qt
from PyQt6.QtWidgets import QSplitter, QWidget, QHBoxLayout, QVBoxLayout, QSpinBox, QDoubleSpinBox

from . import custom_widgets as cw


class ControlPanel(QWidget):
    Signal_galvo_set = pyqtSignal(float, float)
    Signal_scan_calibrate = pyqtSignal(float, str)  # grid pitch um, detector "PMT" / "APD"
    Signal_scan_calibration_use = pyqtSignal(bool)
    Signal_stand_z_move = pyqtSignal(int)
    Signal_stand_z_read = pyqtSignal()
    Signal_obj_corr_move = pyqtSignal(int)
    Signal_obj_corr_read = pyqtSignal()
    Signal_corr_calibrate = pyqtSignal(int, int, str)  # collar range from, to; detector
    Signal_focus_find = pyqtSignal(str)  # detector
    Signal_piezo_move = pyqtSignal(str, float)
    Signal_set_laser = pyqtSignal(list, bool, float)
    Signal_pmt_enable = pyqtSignal(bool, float, float, float)  # on, gain %, bandwidth Hz, offset V
    Signal_pmt_apply = pyqtSignal(float, float, float)  # gain %, bandwidth Hz, offset V
    Signal_daq_update = pyqtSignal(int)
    Signal_daq_reset = pyqtSignal()
    Signal_plot_trigger = pyqtSignal()
    Signal_video = pyqtSignal(bool, str)
    Signal_data_acquire = pyqtSignal(str, int)
    Signal_save_file = pyqtSignal(str)

    def __init__(self, config, logg, parent=None, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.config = config
        self.logg = logg
        self._setup_ui()
        self.load_spinbox_values()
        self.digital_timing_presets = self.load_digital_timing_presets()
        self._set_signal_connections()
        self.update_scan_summary()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)

        self.position_panel = self._create_position_panel()
        self.laser_panel = self._create_laser_panel()
        self.pmt_panel = self._create_pmt_panel()
        self.daq_panel = self._create_daq_panel()
        self.acq_panel = self._create_acquisition_panel()

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.position_panel)
        splitter.addWidget(self.laser_panel)
        splitter.addWidget(self.pmt_panel)
        splitter.addWidget(self.daq_panel)
        splitter.addWidget(self.acq_panel)

        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

    def _create_position_panel(self):
        group = cw.GroupWidget()
        piezo_scroll_area, piezo_scroll_layout = cw.create_scroll_area("G")
        galvo_scroll_area, galvo_scroll_layout = cw.create_scroll_area("G")

        self.QSpinBox_stand_z = cw.SpinBoxWidget(0, 834710, 100, 434700)
        self.QLCDNumber_stand_z = cw.LCDNumberWidget(0, 6)
        self.QPushButton_stand_z = cw.PushButtonWidget("Get Stand Z")
        self.QSpinBox_obj_corr = cw.SpinBoxWidget(0, 8000, 1, 4650)
        self.QLCDNumber_obj_corr = cw.LCDNumberWidget(0, 5)
        self.QPushButton_obj_corr = cw.PushButtonWidget("Get Obj Corr")
        self.QSpinBox_corr_from = cw.SpinBoxWidget(0, 8000, 10, 2000)
        self.QSpinBox_corr_to = cw.SpinBoxWidget(0, 8000, 10, 7000)
        self.QPushButton_corr_calibrate = cw.PushButtonWidget("Calib Corr")
        self.QPushButton_corr_calibrate.setToolTip(
            "Correction collar calibration with sub-resolution beads: a confocal z stack (piezo Origin / Range / "
            "Step, current galvo field, Calib Detector) at each collar position from Corr Range, coarse to fine; "
            "the collar ends at the position with the brightest beads.")

        self.QDoubleSpinBox_stage_z = cw.DoubleSpinBoxWidget(0, 100, 0.04, 2, 20.00)
        self.QLCDNumber_stage_z = cw.LCDNumberWidget(20.00, 4)
        self.QDoubleSpinBox_step_z = cw.DoubleSpinBoxWidget(0, 50, 0.001, 4, 0.160)
        self.QDoubleSpinBox_range_z = cw.DoubleSpinBoxWidget(0, 50, 0.001, 4, 4.80)
        self.QDoubleSpinBox_piezo_return_time = cw.DoubleSpinBoxWidget(0, 50, 0.01, 2, 0.05)
        self.QPushButton_focus_finding = cw.PushButtonWidget('Find Focus')
        self.QPushButton_focus_finding.setToolTip(
            "z stack (piezo Origin / Range / Step, current galvo field), saved; the focal plane of the Calib "
            "Detector image becomes the piezo Origin")

        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Piezo')), 0, 0)
        piezo_scroll_layout.addWidget(cw.FrameWidget(), 1, 0, 1, 2)
        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Z (um)')), 2, 0)
        piezo_scroll_layout.addWidget(self.QLCDNumber_stage_z, 2, 1)
        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Origin / um')), 3, 0)
        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Step / um')), 3, 1)
        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Range / um')), 3, 2)
        piezo_scroll_layout.addWidget(self.QDoubleSpinBox_stage_z, 4, 0)
        piezo_scroll_layout.addWidget(self.QDoubleSpinBox_step_z, 4, 1)
        piezo_scroll_layout.addWidget(self.QDoubleSpinBox_range_z, 4, 2)
        piezo_scroll_layout.addWidget(cw.FrameWidget(), 5, 0, 1, 3)
        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Piezo Return / s')), 6, 0)
        piezo_scroll_layout.addWidget(self.QDoubleSpinBox_piezo_return_time, 6, 1)
        piezo_scroll_layout.addWidget(cw.FrameWidget(), 7, 0, 1, 3)
        piezo_scroll_layout.addWidget(self.QPushButton_focus_finding, 8, 0)

        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Stand')), 9, 0)
        piezo_scroll_layout.addWidget(cw.FrameWidget(), 10, 0, 1, 2)
        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Z position')), 11, 0)
        piezo_scroll_layout.addWidget(self.QSpinBox_stand_z, 12, 0)
        piezo_scroll_layout.addWidget(self.QLCDNumber_stand_z, 12, 1)
        piezo_scroll_layout.addWidget(self.QPushButton_stand_z, 12, 2)
        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Corr position')), 13, 0)
        piezo_scroll_layout.addWidget(self.QSpinBox_obj_corr, 14, 0)
        piezo_scroll_layout.addWidget(self.QLCDNumber_obj_corr, 14, 1)
        piezo_scroll_layout.addWidget(self.QPushButton_obj_corr, 14, 2)
        piezo_scroll_layout.addWidget(cw.LabelWidget(str('Corr Range')), 15, 0)
        piezo_scroll_layout.addWidget(self.QSpinBox_corr_from, 16, 0)
        piezo_scroll_layout.addWidget(self.QSpinBox_corr_to, 16, 1)
        piezo_scroll_layout.addWidget(self.QPushButton_corr_calibrate, 16, 2)

        self.QSpinBox_galvo_frequency = cw.SpinBoxWidget(0, 300, 1, 100)
        self.QLCDNumber_galvo_frequency = cw.LCDNumberWidget(0, 3)
        self.QDoubleSpinBox_galvo_x = cw.DoubleSpinBoxWidget(-10, 10, 0.0001, 5, 0)
        self.QDoubleSpinBox_galvo_y = cw.DoubleSpinBoxWidget(-10, 10, 0.0001, 5, 0)
        self.QDoubleSpinBox_galvo_range_x = cw.DoubleSpinBoxWidget(-10, 10, 0.0001, 5, 0.4)
        self.QDoubleSpinBox_galvo_range_y = cw.DoubleSpinBoxWidget(-10, 10, 0.0001, 5, 0.4)
        self.QDoubleSpinBox_dot_step_x = cw.DoubleSpinBoxWidget(-10, 10, 0.0001, 5, 0.01720)
        self.QDoubleSpinBox_dot_step_y = cw.DoubleSpinBoxWidget(-10, 10, 0.0001, 5, 0.01720)
        self.QDoubleSpinBox_galvo_offset_x = cw.DoubleSpinBoxWidget(-10, 10, 0.0001, 5, 0.0)
        self.QDoubleSpinBox_galvo_offset_y = cw.DoubleSpinBoxWidget(-10, 10, 0.0001, 5, 0.0)
        self.QSpinBox_galvo_fast_axis = cw.SpinBoxWidget(0, 1, 1, 0)
        self.QSpinBox_line_repetition = cw.SpinBoxWidget(1, 100, 1, 1)
        self.QLabel_confocal_timing = cw.LabelWidget(str(''))  # time per confocal frame
        self.QLabel_resolft_timing = cw.LabelWidget(str(''))  # time per RESOLFT frame
        self.QDoubleSpinBox_grid_pitch = cw.DoubleSpinBoxWidget(0.1, 1000, 0.1, 2, 10.0)
        self.QPushButton_scan_calibrate = cw.PushButtonWidget("Calibrate Scan")
        self.QComboBox_cal_detector = cw.ComboBoxWidget(list_items=["PMT", "APD"])
        self.QPushButton_use_scan_calibration = cw.PushButtonWidget("Calibrated", checkable=True, checked=True)

        self.QLabel_galvo_origin = cw.LabelWidget(str('Origin / V'))
        self.QLabel_galvo_range = cw.LabelWidget(str('Scan Range / V'))
        self.QLabel_galvo_step = cw.LabelWidget(str('Focal Step / V'))
        self.QLabel_galvo_offset = cw.LabelWidget(str('Offset / V'))
        self._set_galvo_tooltips()

        g = galvo_scroll_layout
        rows = [
            (cw.LabelWidget(str('Galvo Scanner')), cw.LabelWidget(str('Axis - X')), cw.LabelWidget(str('Axis - Y'))),
            (self.QLabel_galvo_origin, self.QDoubleSpinBox_galvo_x, self.QDoubleSpinBox_galvo_y),
            (self.QLabel_galvo_range, self.QDoubleSpinBox_galvo_range_x, self.QDoubleSpinBox_galvo_range_y),
            (self.QLabel_galvo_step, self.QDoubleSpinBox_dot_step_x, self.QDoubleSpinBox_dot_step_y),
            (self.QLabel_galvo_offset, self.QDoubleSpinBox_galvo_offset_x, self.QDoubleSpinBox_galvo_offset_y),
            (cw.LabelWidget(str('Fast Axis')), self.QSpinBox_galvo_fast_axis, None),
            (cw.LabelWidget(str('Line Repetition')), self.QSpinBox_line_repetition, None),
            (cw.LabelWidget(str('Confocal Frame')), self.QLabel_confocal_timing, None),
            (cw.LabelWidget(str('RESOLFT Frame')), self.QLabel_resolft_timing, None),
            (cw.LabelWidget(str('Grid Pitch / um')), self.QDoubleSpinBox_grid_pitch, self.QPushButton_scan_calibrate),
            (cw.LabelWidget(str('Calib Detector')), self.QComboBox_cal_detector, self.QPushButton_use_scan_calibration),
        ]
        for row, (w0, w1, w2) in enumerate(rows):
            g.addWidget(w0, row, 0)
            g.addWidget(w1, row, 1)
            if w2 is not None:
                g.addWidget(w2, row, 2)

        group_layout = QHBoxLayout(group)
        group_layout.addWidget(piezo_scroll_area)
        group_layout.addWidget(galvo_scroll_area)
        group.setLayout(group_layout)
        return group

    def _create_laser_panel(self):
        group = cw.GroupWidget()
        laser_405_scroll_area, laser_405_scroll_layout = cw.create_scroll_area()
        laser_488_0_scroll_area, laser_488_0_scroll_layout = cw.create_scroll_area()
        laser_488_1_scroll_area, laser_488_1_scroll_layout = cw.create_scroll_area()
        laser_561_scroll_area, laser_561_scroll_layout = cw.create_scroll_area()

        self.QRadioButton_laser_405 = cw.RadioButtonWidget('405 nm')
        self.QDoubleSpinBox_laserpower_405 = cw.DoubleSpinBoxWidget(0, 120, 0.1, 1, 0.0)
        self.QPushButton_laser_405 = cw.PushButtonWidget('ON', checkable=True)
        self.QRadioButton_laser_488_0 = cw.RadioButtonWidget('488 nm #0')
        self.QDoubleSpinBox_laserpower_488_0 = cw.DoubleSpinBoxWidget(0, 72, 0.1, 1, 0.0)
        self.QPushButton_laser_488_0 = cw.PushButtonWidget('ON', checkable=True)
        self.QRadioButton_laser_488_1 = cw.RadioButtonWidget('488 nm #1')
        self.QDoubleSpinBox_laserpower_488_1 = cw.DoubleSpinBoxWidget(0, 72, 0.1, 1, 0.0)
        self.QPushButton_laser_488_1 = cw.PushButtonWidget('ON', checkable=True)
        self.QRadioButton_laser_561 = cw.RadioButtonWidget('561 nm')
        self.QDoubleSpinBox_laserpower_561 = cw.DoubleSpinBoxWidget(0, 100, 0.1, 1, 0.0)
        self.QPushButton_laser_561 = cw.PushButtonWidget('ON', checkable=True)

        laser_405_scroll_layout.addRow(self.QRadioButton_laser_405, self.QDoubleSpinBox_laserpower_405)
        laser_405_scroll_layout.addRow(self.QPushButton_laser_405)
        laser_488_0_scroll_layout.addRow(self.QRadioButton_laser_488_0, self.QDoubleSpinBox_laserpower_488_0)
        laser_488_0_scroll_layout.addRow(self.QPushButton_laser_488_0)
        laser_488_1_scroll_layout.addRow(self.QRadioButton_laser_488_1, self.QDoubleSpinBox_laserpower_488_1)
        laser_488_1_scroll_layout.addRow(self.QPushButton_laser_488_1)
        laser_561_scroll_layout.addRow(self.QRadioButton_laser_561, self.QDoubleSpinBox_laserpower_561)
        laser_561_scroll_layout.addRow(self.QPushButton_laser_561)

        group_layout = QHBoxLayout(group)
        group_layout.addWidget(laser_405_scroll_area)
        group_layout.addWidget(laser_488_0_scroll_area)
        group_layout.addWidget(laser_488_1_scroll_area)
        group_layout.addWidget(laser_561_scroll_area)

        group.setLayout(group_layout)
        return group

    # bandwidth choices of the PMT amplifier (label -> Hz)
    PMT_BANDWIDTHS = {"80 MHz": 80e6, "2.5 MHz": 2.5e6, "250 kHz": 250e3}

    def _create_pmt_panel(self):
        group = cw.GroupWidget()
        pmt_scroll_area, pmt_scroll_layout = cw.create_scroll_area("G")

        self.QDoubleSpinBox_pmt_gain = cw.DoubleSpinBoxWidget(0, 100, 0.5, 1, 0.0)
        self.QComboBox_pmt_bandwidth = cw.ComboBoxWidget(list_items=list(self.PMT_BANDWIDTHS))
        self.QDoubleSpinBox_pmt_offset = cw.DoubleSpinBoxWidget(-1.5, 1.5, 0.001, 3, 0.0)
        self.QPushButton_pmt_on = cw.PushButtonWidget('PMT ON', checkable=True)
        self.QPushButton_pmt_apply = cw.PushButtonWidget('Apply')
        self.QLCDNumber_pmt_volts = cw.LCDNumberWidget(0.0, 5)
        self.QLabel_pmt_state = cw.LabelWidget(str('OFF'))

        pmt_scroll_layout.addWidget(cw.LabelWidget(str('PMT1001')), 0, 0)
        pmt_scroll_layout.addWidget(cw.LabelWidget(str('Gain / %')), 0, 1)
        pmt_scroll_layout.addWidget(cw.LabelWidget(str('Bandwidth')), 0, 2)
        pmt_scroll_layout.addWidget(cw.LabelWidget(str('Offset / V')), 0, 3)
        pmt_scroll_layout.addWidget(cw.LabelWidget(str('Control / V')), 0, 4)
        pmt_scroll_layout.addWidget(self.QPushButton_pmt_on, 1, 0)
        pmt_scroll_layout.addWidget(self.QDoubleSpinBox_pmt_gain, 1, 1)
        pmt_scroll_layout.addWidget(self.QComboBox_pmt_bandwidth, 1, 2)
        pmt_scroll_layout.addWidget(self.QDoubleSpinBox_pmt_offset, 1, 3)
        pmt_scroll_layout.addWidget(self.QLCDNumber_pmt_volts, 1, 4)
        pmt_scroll_layout.addWidget(self.QLabel_pmt_state, 2, 0)
        pmt_scroll_layout.addWidget(self.QPushButton_pmt_apply, 2, 1)

        group_layout = QVBoxLayout(group)
        group_layout.addWidget(pmt_scroll_area)
        group.setLayout(group_layout)
        return group

    def _create_daq_panel(self):
        group = cw.GroupWidget()
        daq_scroll_area, daq_scroll_layout = cw.create_scroll_area("G")

        self.QSpinBox_daq_sample_rate = cw.SpinBoxWidget(0, 1000, 1, 80)
        self.QPushButton_plot_trigger = cw.PushButtonWidget("Plot Triggers")
        self.QPushButton_reset_daq = cw.PushButtonWidget("Reset")
        self.QDoubleSpinBox_ttl_start_on_405 = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.008)
        self.QDoubleSpinBox_ttl_stop_on_405 = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.032)
        self.QDoubleSpinBox_ttl_start_off_488 = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.008)
        self.QDoubleSpinBox_ttl_stop_off_488 = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.032)
        self.QDoubleSpinBox_ttl_start_read_488 = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.008)
        self.QDoubleSpinBox_ttl_stop_read_488 = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.032)
        self.QDoubleSpinBox_ttl_start_read_561 = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.008)
        self.QDoubleSpinBox_ttl_stop_read_561 = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.032)
        self.QDoubleSpinBox_ttl_start_apd = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.008)
        self.QDoubleSpinBox_ttl_stop_apd = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.032)
        self.QDoubleSpinBox_ttl_start_scmos = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.008)
        self.QDoubleSpinBox_ttl_stop_scmos = cw.DoubleSpinBoxWidget(0, 50, 0.001, 5, 0.032)

        daq_scroll_layout.addWidget(cw.LabelWidget(str('Sample Rate / KS/s')), 0, 0, 1, 1)
        daq_scroll_layout.addWidget(self.QPushButton_plot_trigger, 0, 1, 1, 1)
        daq_scroll_layout.addWidget(self.QSpinBox_daq_sample_rate, 1, 0, 1, 1)
        daq_scroll_layout.addWidget(self.QPushButton_reset_daq, 2, 0, 1, 1)
        daq_scroll_layout.addWidget(cw.LabelWidget(str('From / s')), 1, 1, 1, 1)
        daq_scroll_layout.addWidget(cw.LabelWidget(str('To / s')), 2, 1, 1, 1)
        daq_scroll_layout.addWidget(cw.LabelWidget(str('DO#0 - L405')), 0, 2, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_start_on_405, 1, 2, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_stop_on_405, 2, 2, 1, 1)
        daq_scroll_layout.addWidget(cw.LabelWidget(str('DO#1 - L488')), 0, 3, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_start_off_488, 1, 3, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_stop_off_488, 2, 3, 1, 1)
        daq_scroll_layout.addWidget(cw.LabelWidget(str('DO#2 - L488')), 0, 5, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_start_read_488, 1, 5, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_stop_read_488, 2, 5, 1, 1)
        daq_scroll_layout.addWidget(cw.LabelWidget(str('DO#3 - L561')), 0, 6, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_start_read_561, 1, 6, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_stop_read_561, 2, 6, 1, 1)
        daq_scroll_layout.addWidget(cw.LabelWidget(str('DO#4 - APD')), 0, 7, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_start_apd, 1, 7, 1, 1)
        daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_stop_apd, 2, 7, 1, 1)
        # daq_scroll_layout.addWidget(cw.LabelWidget(str('DO#7 - sCMOS')), 0, 8, 1, 1)
        # daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_start_scmos, 1, 8, 1, 1)
        # daq_scroll_layout.addWidget(self.QDoubleSpinBox_ttl_stop_scmos, 2, 8, 1, 1)

        group_layout = QVBoxLayout(group)
        group_layout.addWidget(daq_scroll_area)
        group.setLayout(group_layout)
        return group

    def _create_acquisition_panel(self):
        group = cw.GroupWidget()
        acq_scroll_area, acq_scroll_layout = cw.create_scroll_area("G")

        self.QComboBox_pmt_mode = cw.ComboBoxWidget(list_items=["Digital PMT", "Analog PMT", "None"])
        self.QComboBox_live_modes = cw.ComboBoxWidget(list_items=["Point Scan", "RESOLFT Scan", "PSF XZ", "PSF YZ"])
        self.QPushButton_video = cw.PushButtonWidget("Video", checkable=True)
        self.QPushButton_save_live_timing_presets = cw.PushButtonWidget("Save Live TTLs")
        self.QComboBox_acquisition_modes = cw.ComboBoxWidget(list_items=["Point Scan 2D", "RESOLFT Scan 2D",
                                                                         "Point Scan 3D", "RESOLFT Scan 3D",
                                                                         "Labeling Measurement", "PSF XZ", "PSF YZ"])
        self.QSpinBox_acquisition_number = cw.SpinBoxWidget(1, 999, 1, 1)
        self.QPushButton_acquire = cw.PushButtonWidget('Acquire')
        self.QPushButton_save_acquisition_timing_presets = cw.PushButtonWidget("Save Acq TTLs")

        acq_scroll_layout.addWidget(cw.LabelWidget(str('Detectors')), 0, 0, 1, 1)
        acq_scroll_layout.addWidget(cw.LabelWidget(str('APD')), 1, 0, 1, 1)
        acq_scroll_layout.addWidget(self.QComboBox_pmt_mode, 2, 0, 1, 1)
        acq_scroll_layout.addWidget(cw.LabelWidget(str('Live Modes')), 0, 1, 1, 1)
        acq_scroll_layout.addWidget(self.QComboBox_live_modes, 1, 1, 1, 1)
        acq_scroll_layout.addWidget(self.QPushButton_save_live_timing_presets, 2, 1, 1, 1)
        acq_scroll_layout.addWidget(self.QPushButton_video, 1, 2, 1, 1)
        acq_scroll_layout.addWidget(cw.LabelWidget(str('Acq Modes')), 0, 3, 1, 1)
        acq_scroll_layout.addWidget(self.QComboBox_acquisition_modes, 1, 3, 1, 1)
        acq_scroll_layout.addWidget(self.QPushButton_save_acquisition_timing_presets, 2, 3, 1, 1)
        acq_scroll_layout.addWidget(cw.LabelWidget(str('Acq Number')), 0, 4, 1, 1)
        acq_scroll_layout.addWidget(self.QSpinBox_acquisition_number, 1, 4, 1, 1)
        acq_scroll_layout.addWidget(self.QPushButton_acquire, 2, 4, 1, 1)

        group_layout = QVBoxLayout(group)
        group_layout.addWidget(acq_scroll_area)
        group.setLayout(group_layout)
        return group

    def _set_signal_connections(self):
        self.QDoubleSpinBox_galvo_x.valueChanged.connect(self.set_galvo_x)
        self.QDoubleSpinBox_galvo_y.valueChanged.connect(self.set_galvo_y)
        self.QPushButton_scan_calibrate.clicked.connect(self.calibrate_scan)
        self.QPushButton_use_scan_calibration.toggled.connect(self.Signal_scan_calibration_use.emit)
        # scan readouts follow every value they depend on
        for box in [b for b, _, _ in self._galvo_boxes()] + [
                self.QSpinBox_daq_sample_rate, self.QSpinBox_line_repetition,
                self.QDoubleSpinBox_ttl_start_on_405, self.QDoubleSpinBox_ttl_stop_on_405,
                self.QDoubleSpinBox_ttl_start_off_488, self.QDoubleSpinBox_ttl_stop_off_488,
                self.QDoubleSpinBox_ttl_start_read_488, self.QDoubleSpinBox_ttl_stop_read_488,
                self.QDoubleSpinBox_ttl_start_read_561, self.QDoubleSpinBox_ttl_stop_read_561,
                self.QDoubleSpinBox_ttl_start_apd, self.QDoubleSpinBox_ttl_stop_apd]:
            box.valueChanged.connect(self.update_scan_summary)
        for rb in (self.QRadioButton_laser_405, self.QRadioButton_laser_488_0, self.QRadioButton_laser_488_1,
                   self.QRadioButton_laser_561):
            rb.toggled.connect(self.update_scan_summary)
        self.QComboBox_pmt_mode.currentIndexChanged.connect(self.update_scan_summary)
        self.QPushButton_stand_z.clicked.connect(self.get_stand_z)
        self.QSpinBox_stand_z.valueChanged.connect(self.set_stand_z)
        self.QPushButton_obj_corr.clicked.connect(self.get_obj_corr)
        self.QSpinBox_obj_corr.valueChanged.connect(self.set_obj_corr)
        self.QPushButton_corr_calibrate.clicked.connect(self.calibrate_corr)
        self.QPushButton_focus_finding.clicked.connect(self.find_focus)
        self.QDoubleSpinBox_stage_z.valueChanged.connect(self.set_piezo_z)
        self.QPushButton_laser_405.clicked.connect(self.set_laser_405)
        self.QPushButton_laser_488_0.clicked.connect(self.set_laser_488_0)
        self.QPushButton_laser_488_1.clicked.connect(self.set_laser_488_1)
        self.QPushButton_laser_561.clicked.connect(self.set_laser_561)
        self.QPushButton_pmt_on.clicked.connect(self.set_pmt_on)
        self.QPushButton_pmt_apply.clicked.connect(self.apply_pmt_settings)
        self.QSpinBox_daq_sample_rate.valueChanged.connect(self.update_daq)
        self.QPushButton_reset_daq.clicked.connect(self.reset_daq)
        self.QPushButton_plot_trigger.clicked.connect(self.plot_trigger_sequence)
        self.QPushButton_video.clicked.connect(self.run_video)
        self.QPushButton_acquire.clicked.connect(self.run_acquisition)
        self.QComboBox_live_modes.currentIndexChanged.connect(self.load_selected_digital_timing_presets)
        self.QComboBox_acquisition_modes.currentIndexChanged.connect(self.load_selected_digital_timing_presets)
        self.QPushButton_save_live_timing_presets.clicked.connect(lambda: self.save_digital_timing_preset("live"))
        self.QPushButton_save_acquisition_timing_presets.clicked.connect(
            lambda: self.save_digital_timing_preset("acquisition"))

    # ------------------------------------------------------------------
    # Galvo parameter units. The center (galvo origin, from the optical
    # alignment) is always in volts. Without a scan calibration the other
    # galvo boxes are in volts too; with one they show um: 1 (nominal) V =
    # scale um on both axes.
    # Everything leaving the panel (signals, getters, presets, saved values)
    # stays in volts.
    # ------------------------------------------------------------------
    _galvo_um = None  # (um per V, center X V, center Y V) while the boxes show um

    def _galvo_boxes(self):
        """(box, kind, axis): kind "pos" (origin) or "len" (range, step, offset)."""
        return [(self.QDoubleSpinBox_galvo_x, "pos", 0), (self.QDoubleSpinBox_galvo_y, "pos", 1),
                (self.QDoubleSpinBox_galvo_range_x, "len", 0), (self.QDoubleSpinBox_galvo_range_y, "len", 1),
                (self.QDoubleSpinBox_dot_step_x, "len", 0), (self.QDoubleSpinBox_dot_step_y, "len", 1),
                (self.QDoubleSpinBox_galvo_offset_x, "len", 0), (self.QDoubleSpinBox_galvo_offset_y, "len", 1)]

    def _galvo_kind(self, box):
        for b, kind, axis in self._galvo_boxes():
            if b is box:
                return kind, axis
        raise KeyError(box)

    def _volts(self, box, value=None):
        """Value of a galvo box in volts (``value``: a displayed value instead).
        A box still showing the value it was set to returns the exact volts
        behind it, so that switching units does not round them (it would
        change the pixel count of a scan)."""
        v = box.value() if value is None else value
        exact = self._galvo_exact.get(id(box)) if hasattr(self, "_galvo_exact") else None
        if exact is not None and abs(self._shown(box, exact) - v) <= 0.51 * 10.0 ** (-box.decimals()):
            return exact
        kind, axis = self._galvo_kind(box)
        if self._galvo_um is None or kind == "pos":
            return v  # the center (galvo origin) is always in volts
        return v / self._galvo_um[0]

    def _shown(self, box, volts):
        """Displayed value of a galvo box for ``volts``."""
        kind, axis = self._galvo_kind(box)
        if self._galvo_um is None or kind == "pos":
            return volts
        return volts * self._galvo_um[0]

    def _set_volts(self, box, volts):
        if not hasattr(self, "_galvo_exact"):
            self._galvo_exact = {}
        self._galvo_exact[id(box)] = float(volts)
        box.setValue(self._shown(box, volts))

    @pyqtSlot(object)
    def set_galvo_units(self, um):
        """Show the galvo parameters in um (``um`` = (um per V, center X V,
        center Y V) of the scan calibration) or in volts (``um`` None). The
        values keep their meaning; the galvos do not move."""
        boxes = self._galvo_boxes()
        volts = [self._volts(b) for b, _, _ in boxes]
        self._galvo_um = None if um is None else tuple(float(u) for u in um)
        v_max = 10.0
        for (b, kind, axis), v in zip(boxes, volts):
            b.blockSignals(True)
            if self._galvo_um is None or kind == "pos":
                b.setDecimals(5)
                b.setSingleStep(0.0001)
                b.setRange(-v_max, v_max)
            else:
                scale = self._galvo_um[0]
                b.setDecimals(4)
                b.setSingleStep(0.01)
                b.setRange(-v_max * scale, v_max * scale)
            self._set_volts(b, v)
            b.blockSignals(False)
        unit = "V" if self._galvo_um is None else "um"
        self.QLabel_galvo_range.setText(f"Scan Range / {unit}")
        self.QLabel_galvo_step.setText(f"Focal Step / {unit}")
        self.QLabel_galvo_offset.setText(f"Offset / {unit}")
        self.update_scan_summary()

    # timing constants of the scan generator (set by the executor from it)
    _scan_consts = {"tau_us": 159.2, "run_in_tau": 4.0, "lag_tau": 1.0, "line_settle_tau": 5.0,
                    "pixel_settle_tau": 0.0, "apd_ch": 4, "pmt_ch": 4}

    def set_scan_constants(self, **consts):
        self._scan_consts = {**self._scan_consts, **consts}
        self.update_scan_summary()

    @staticmethod
    def _n_pixels(origin, size, step):
        if step <= 0 or size <= 0:
            return 0
        return int(np.arange(origin - size / 2, origin + size / 2, step).size)

    @staticmethod
    def _fmt_time(us):
        if us < 1e3:
            return f"{us:.1f} us"
        if us < 1e6:
            return f"{us / 1e3:.2f} ms"
        if us < 60e6:
            return f"{us / 1e6:.2f} s"
        return f"{us / 60e6:.1f} min"

    @pyqtSlot()
    def update_scan_summary(self, *_):
        """Time per confocal / RESOLFT frame (from the scan generator's timing
        rules; details in the tooltips)."""
        try:
            origins, sizes, steps, _ = self.get_galvo_scan_parameters()
            nx, ny = (self._n_pixels(o, r, st) for o, r, st in zip(origins, sizes, steps))
            sr = self.QSpinBox_daq_sample_rate.value() * 1e3
            if sr <= 0 or not nx or not ny:
                self.QLabel_confocal_timing.setText("")
                self.QLabel_resolft_timing.setText("")
                return
            c = self._scan_consts
            tau = c["tau_us"]
            fn = c.get("timing_fn")
            if fn is None:
                self.QLabel_confocal_timing.setText("")
                self.QLabel_resolft_timing.setText("")
                return
            times = fn(ranges=sizes, steps=steps, sample_rate=sr)  # the scan generator's automatic times
            ramp, fly, step_us, ret = times["ramp"], times["flyback"], times["step"], times["return"]
            dwell = 1e6 / sr
            rep = self.get_line_repetition()
            each = "" if rep == 1 else f", each line {rep} x"
            line = ramp + (c["run_in_tau"] + c["lag_tau"]) * tau + nx * dwell + fly
            self.QLabel_confocal_timing.setText(self._fmt_time(ny * rep * line))
            self.QLabel_confocal_timing.setToolTip(f"{nx} x {ny} px, {dwell:.3g} us per pixel (one DAQ sample), "
                                                   f"line {self._fmt_time(line)}{each}; galvo ramp {ramp} us, "
                                                   f"flyback {fly} us (automatic)")
            _, ends = self.get_digital_parameters()
            chs = self.get_lasers() + [c["apd_ch"]]  # the PMT uses the APD window
            ttl = max(ends[ch] for ch in chs) * 1e6
            cycle = c["pixel_settle_tau"] * tau + ttl + step_us
            line_r = nx * cycle + max(ret - step_us, 0) + c["line_settle_tau"] * tau
            self.QLabel_resolft_timing.setText(self._fmt_time(ny * rep * line_r))
            self.QLabel_resolft_timing.setToolTip(f"{nx} x {ny} px, {self._fmt_time(cycle)} per pixel "
                                                  f"(trigger cycle of the selected lasers + step), "
                                                  f"line {self._fmt_time(line_r)}{each}; galvo pixel step {step_us} us, "
                                                  f"line return {ret} us (automatic)")
        except Exception as e:
            self.QLabel_confocal_timing.setText("")
            self.QLabel_resolft_timing.setText("")
            self.QLabel_confocal_timing.setToolTip(str(e))

    def _set_galvo_tooltips(self):
        tips = {
            self.QLabel_galvo_origin: "Galvo position from the optical alignment, always in volts: the galvos go "
                                      "here when no scan runs, and every scan is centerd here.",
            self.QLabel_galvo_range: "Scan field size (um with the scan calibration).",
            self.QLabel_galvo_step: "Pixel size. Confocal: distance per DAQ sample; RESOLFT: galvo step.",
            self.QLabel_galvo_offset: "RESOLFT: X shift growing line by line, Y shift growing along each line "
                                      "(manual skew / drift correction).",
            self.QSpinBox_line_repetition: "Every line is scanned this many times (all scans). The image is the "
                                           "average; the saved photon counts keep every pass.",
            self.QPushButton_scan_calibrate: "One confocal frame of a square grid (raw volts, Fast Axis 0), then the "
                                             "fit. Calibrate over the largest field you image.",
        }
        for w, t in tips.items():
            w.setToolTip(t)

    @pyqtSlot(str)
    def set_calibration_status(self, text: str):
        """Calibration in use: as the Calibrated button's tooltip."""
        short, _, details = text.partition("\n")
        self.QPushButton_use_scan_calibration.setToolTip(details or short)

    @pyqtSlot(float)
    def set_galvo_x(self, value: float):
        self.Signal_galvo_set.emit(self._volts(self.QDoubleSpinBox_galvo_x, value),
                                   self._volts(self.QDoubleSpinBox_galvo_y))

    @pyqtSlot(float)
    def set_galvo_y(self, value: float):
        self.Signal_galvo_set.emit(self._volts(self.QDoubleSpinBox_galvo_x),
                                   self._volts(self.QDoubleSpinBox_galvo_y, value))

    def get_galvo_positions(self):
        return [self._volts(self.QDoubleSpinBox_galvo_x), self._volts(self.QDoubleSpinBox_galvo_y)]

    def get_galvo_fast_axis(self):
        return self.QSpinBox_galvo_fast_axis.value()

    def get_line_repetition(self):
        """Passes per scan line; the image is their average."""
        return self.QSpinBox_line_repetition.value()

    def get_galvo_scan_parameters(self):
        galvo_positions = self.get_galvo_positions()
        galvo_ranges = [self._volts(self.QDoubleSpinBox_galvo_range_x), self._volts(self.QDoubleSpinBox_galvo_range_y)]
        dot_steps = [self._volts(self.QDoubleSpinBox_dot_step_x), self._volts(self.QDoubleSpinBox_dot_step_y)]
        offsets = [self._volts(self.QDoubleSpinBox_galvo_offset_x), self._volts(self.QDoubleSpinBox_galvo_offset_y)]
        return galvo_positions, galvo_ranges, dot_steps, offsets

    @pyqtSlot()
    def calibrate_scan(self):
        self.Signal_scan_calibrate.emit(self.QDoubleSpinBox_grid_pitch.value(),
                                        self.QComboBox_cal_detector.currentText())

    def use_scan_calibration(self):
        return self.QPushButton_use_scan_calibration.isChecked()


    @pyqtSlot()
    def set_stand_z(self):
        pos_z = self.QSpinBox_stand_z.value()
        self.Signal_stand_z_move.emit(pos_z)

    @pyqtSlot()
    def get_stand_z(self):
        self.Signal_stand_z_read.emit()

    def display_stand_z_position(self, pos):
        self.QLCDNumber_stand_z.display(pos)
        self.QSpinBox_stand_z.setValue(pos)

    @pyqtSlot()
    def set_obj_corr(self):
        pos_corr = self.QSpinBox_obj_corr.value()
        self.Signal_obj_corr_move.emit(pos_corr)
        
    @pyqtSlot()
    def get_obj_corr(self):
        self.Signal_obj_corr_read.emit()

    @pyqtSlot()
    def calibrate_corr(self):
        self.Signal_corr_calibrate.emit(self.QSpinBox_corr_from.value(), self.QSpinBox_corr_to.value(),
                                        self.QComboBox_cal_detector.currentText())

    def display_obj_corr_position(self, pos):
        self.QLCDNumber_obj_corr.display(pos)

    @pyqtSlot(float)
    def set_piezo_z(self, pos_z: float):
        self.Signal_piezo_move.emit("z", pos_z)

    @pyqtSlot()
    def find_focus(self):
        self.Signal_focus_find.emit(self.QComboBox_cal_detector.currentText())

    @pyqtSlot(float)
    def set_piezo_origin(self, z_um: float):
        """Set the piezo Origin (um); this moves the piezo there."""
        self.QDoubleSpinBox_stage_z.setValue(z_um)

    def get_piezo_positions(self):
        return self.QDoubleSpinBox_stage_z.value()

    def get_piezo_scan_time(self):
        return self.QDoubleSpinBox_piezo_return_time.value()

    def display_piezo_position(self, pos, ind):
        self.QLCDNumber_stage_z.display(pos)

    def get_piezo_scan_parameters(self):
        axis_origins = self.QDoubleSpinBox_stage_z.value()
        axis_lengths = self.QDoubleSpinBox_range_z.value()
        step_sizes = self.QDoubleSpinBox_step_z.value()
        return axis_origins, axis_lengths, step_sizes  # single z axis, in um

    @pyqtSlot()
    def release_laser_buttons(self):
        """All laser ON buttons up (the lasers are back in digital modulation)."""
        for b in (self.QPushButton_laser_405, self.QPushButton_laser_488_0, self.QPushButton_laser_488_1,
                  self.QPushButton_laser_561):
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)

    @pyqtSlot(bool)
    def set_laser_405(self, checked: bool):
        power = self.QDoubleSpinBox_laserpower_405.value()
        self.Signal_set_laser.emit(["405"], checked, power)

    @pyqtSlot(bool)
    def set_laser_488_0(self, checked: bool):
        power = self.QDoubleSpinBox_laserpower_488_0.value()
        self.Signal_set_laser.emit(["488_0"], checked, power)

    @pyqtSlot(bool)
    def set_laser_488_1(self, checked: bool):
        power = self.QDoubleSpinBox_laserpower_488_1.value()
        self.Signal_set_laser.emit(["488_1"], checked, power)

    @pyqtSlot(bool)
    def set_laser_561(self, checked: bool):
        power = self.QDoubleSpinBox_laserpower_561.value()
        self.Signal_set_laser.emit(["561"], checked, power)

    def get_pmt_settings(self):
        """(gain %, bandwidth Hz, output offset V) from the PMT panel."""
        return (self.QDoubleSpinBox_pmt_gain.value(),
                self.PMT_BANDWIDTHS[self.QComboBox_pmt_bandwidth.currentText()],
                self.QDoubleSpinBox_pmt_offset.value())

    @pyqtSlot(bool)
    def set_pmt_on(self, checked: bool):
        self.Signal_pmt_enable.emit(checked, *self.get_pmt_settings())

    @pyqtSlot()
    def apply_pmt_settings(self):
        self.Signal_pmt_apply.emit(*self.get_pmt_settings())

    def display_pmt_status(self, volts, enabled):
        """Control voltage and on / off state read back from the PMT (None if unknown)."""
        if volts is not None:
            self.QLCDNumber_pmt_volts.display(f"{volts:.3f}")
        self.QLabel_pmt_state.setText("ON" if enabled else "OFF")
        self.QPushButton_pmt_on.setChecked(bool(enabled))

    def get_lasers(self):
        lasers = []
        if self.QRadioButton_laser_405.isChecked():
            lasers.append(0)
        if self.QRadioButton_laser_488_0.isChecked():
            lasers.append(1)
        if self.QRadioButton_laser_488_1.isChecked():
            lasers.append(2)
        if self.QRadioButton_laser_561.isChecked():
            lasers.append(3)
        return lasers

    def get_cobolt_laser_power(self, laser):
        if laser == "405":
            return [self.QDoubleSpinBox_laserpower_405.value()]
        if laser == "488_0":
            return [self.QDoubleSpinBox_laserpower_488_0.value()]
        if laser == "488_1":
            return [self.QDoubleSpinBox_laserpower_488_1.value()]
        if laser == "561":
            return [self.QDoubleSpinBox_laserpower_561.value()]
        if "all" == laser:  # in trigger-channel order: 405, 488 #0, 488 #1, 561 (%)
            return [self.QDoubleSpinBox_laserpower_405.value(), self.QDoubleSpinBox_laserpower_488_0.value(),
                    self.QDoubleSpinBox_laserpower_488_1.value(), self.QDoubleSpinBox_laserpower_561.value()]
        return None

    @pyqtSlot(int)
    def update_daq(self, sample_rate: int):
        self.Signal_daq_update.emit(sample_rate)

    @pyqtSlot()
    def reset_daq(self):
        self.Signal_daq_reset.emit()

    def get_pmt_mode(self):
        """PMT read-out: "Digital PMT" (photon counter), "Analog PMT" (analog input)
        or "None" (PMT not used)."""
        return self.QComboBox_pmt_mode.currentText()

    def is_digital_pmt(self):
        return self.QComboBox_pmt_mode.currentIndex() == 0

    def is_analog_pmt(self):
        return self.QComboBox_pmt_mode.currentIndex() == 1

    def pmt_enabled(self):
        return self.QComboBox_pmt_mode.currentIndex() != 2

    def get_digital_parameters(self):
        """TTL windows (s) in trigger-channel order (= DO line): 405, 488 off,
        488 readout, 561 readout, APD (the detection window, also for the PMT)."""
        digital_starts = [self.QDoubleSpinBox_ttl_start_on_405.value(),
                          self.QDoubleSpinBox_ttl_start_off_488.value(),
                          self.QDoubleSpinBox_ttl_start_read_488.value(),
                          self.QDoubleSpinBox_ttl_start_read_561.value(),
                          self.QDoubleSpinBox_ttl_start_apd.value()]
        digital_ends = [self.QDoubleSpinBox_ttl_stop_on_405.value(),
                        self.QDoubleSpinBox_ttl_stop_off_488.value(),
                        self.QDoubleSpinBox_ttl_stop_read_488.value(),
                        self.QDoubleSpinBox_ttl_stop_read_561.value(),
                        self.QDoubleSpinBox_ttl_stop_apd.value()]
        return digital_starts, digital_ends

    @pyqtSlot()
    def plot_trigger_sequence(self):
        self.Signal_plot_trigger.emit()

    def get_live_mode(self):
        return self.QComboBox_live_modes.currentText()

    @pyqtSlot()
    def run_video(self):
        vm = self.QComboBox_live_modes.currentText()
        if self.QPushButton_video.isChecked():
            self.Signal_video.emit(True, vm)
        else:
            self.Signal_video.emit(False, vm)

    @pyqtSlot()
    def run_acquisition(self):
        acq_mode = self.QComboBox_acquisition_modes.currentText()
        acq_num = self.QSpinBox_acquisition_number.value()
        self.Signal_data_acquire.emit(acq_mode, acq_num)

    @pyqtSlot()
    def load_selected_digital_timing_presets(self):
        text = self.QComboBox_live_modes.currentText()
        values = self.digital_timing_presets.get(text, {})
        self.QDoubleSpinBox_ttl_start_on_405.setValue(values.get("QDoubleSpinBox_ttl_start_on_405", 0))
        self.QDoubleSpinBox_ttl_stop_on_405.setValue(values.get("QDoubleSpinBox_ttl_stop_on_405", 0))
        self.QDoubleSpinBox_ttl_start_off_488.setValue(values.get("QDoubleSpinBox_ttl_start_off_488", 0))
        self.QDoubleSpinBox_ttl_stop_off_488.setValue(values.get("QDoubleSpinBox_ttl_stop_off_488", 0))
        self.QDoubleSpinBox_ttl_start_read_488.setValue(values.get("QDoubleSpinBox_ttl_start_read_488", 0))
        self.QDoubleSpinBox_ttl_stop_read_488.setValue(values.get("QDoubleSpinBox_ttl_stop_read_488", 0))
        # presets saved before the APD/PMT change stored the APD window as "mpd_h"
        self.QDoubleSpinBox_ttl_start_apd.setValue(
            values.get("QDoubleSpinBox_ttl_start_apd", values.get("QDoubleSpinBox_ttl_start_mpd_h", 0)))
        self.QDoubleSpinBox_ttl_stop_apd.setValue(
            values.get("QDoubleSpinBox_ttl_stop_apd", values.get("QDoubleSpinBox_ttl_stop_mpd_h", 0)))
        # presets from before the 561 nm laser have no 561 window: off
        self.QDoubleSpinBox_ttl_start_read_561.setValue(values.get("QDoubleSpinBox_ttl_start_read_561", 0))
        self.QDoubleSpinBox_ttl_stop_read_561.setValue(values.get("QDoubleSpinBox_ttl_stop_read_561", 0))

    @pyqtSlot(str)
    def save_digital_timing_preset(self, m: str):
        if m == "live":
            set_name = self.QComboBox_live_modes.currentText()
        elif m == "acquisition":
            set_name = self.QComboBox_acquisition_modes.currentText()
        else:
            set_name = None
        if set_name:
            self.digital_timing_presets[set_name] = {
                "QDoubleSpinBox_ttl_start_on_405": self.QDoubleSpinBox_ttl_start_on_405.value(),
                "QDoubleSpinBox_ttl_stop_on_405": self.QDoubleSpinBox_ttl_stop_on_405.value(),
                "QDoubleSpinBox_ttl_start_off_488": self.QDoubleSpinBox_ttl_start_off_488.value(),
                "QDoubleSpinBox_ttl_stop_off_488": self.QDoubleSpinBox_ttl_stop_off_488.value(),
                "QDoubleSpinBox_ttl_start_read_488": self.QDoubleSpinBox_ttl_start_read_488.value(),
                "QDoubleSpinBox_ttl_stop_read_488": self.QDoubleSpinBox_ttl_stop_read_488.value(),
                "QDoubleSpinBox_ttl_start_apd": self.QDoubleSpinBox_ttl_start_apd.value(),
                "QDoubleSpinBox_ttl_stop_apd": self.QDoubleSpinBox_ttl_stop_apd.value(),
                "QDoubleSpinBox_ttl_start_read_561": self.QDoubleSpinBox_ttl_start_read_561.value(),
                "QDoubleSpinBox_ttl_stop_read_561": self.QDoubleSpinBox_ttl_stop_read_561.value(),
            }
            with open(self.config["Digital Timing Presets"], 'w') as f:
                json.dump(self.digital_timing_presets, f, indent=4)
        else:
            return

    def load_digital_timing_presets(self):
        try:
            with open(self.config["Digital Timing Presets"], 'r') as f:
                presets = json.load(f)
            return presets
        except FileNotFoundError:
            return {}

    def save_spinbox_values(self):
        values = {}
        for name in dir(self):
            obj = getattr(self, name)
            if isinstance(obj, (QSpinBox, QDoubleSpinBox)):
                values[name] = obj.value()
        for box, _, _ in self._galvo_boxes():  # galvo boxes in volts, whatever they show
            for name in dir(self):
                if getattr(self, name) is box:
                    values[name] = self._volts(box)
        with open(self.config["ConWidget Path"], 'w') as f:
            json.dump(values, f, indent=4)

    def load_spinbox_values(self):
        try:
            with open(self.config["ConWidget Path"], 'r') as f:
                values = json.load(f)
            galvo = {id(b) for b, _, _ in self._galvo_boxes()}
            for name, value in values.items():
                widget = getattr(self, name, None)
                if widget is not None:
                    if id(widget) in galvo:
                        self._set_volts(widget, value)
                    else:
                        widget.setValue(value)
        except FileNotFoundError:
            pass
