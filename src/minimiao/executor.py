# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import json
import os
import time

import numpy as np
import pandas as pd
import tifffile as tf
from PyQt6.QtCore import QObject, QThread, pyqtSlot, pyqtSignal, QTimer

from . import run_threads, logger
from .computations import correction_collar, focus_finding, scan_calibration
from .utilities import image_processor as ipr


class CommandExecutor(QObject):
    sig_plt = pyqtSignal(list, list)
    psv = pyqtSignal(str)
    sig_acq_live = pyqtSignal(object, object, object)
    # GUI updates requested from worker threads (run on the GUI thread)
    sig_set_plots = pyqtSignal(str)
    sig_task_text = pyqtSignal(str)
    sig_dm_cmd_added = pyqtSignal(int)
    sig_piezo_z = pyqtSignal(float)
    sig_galvo_units = pyqtSignal(object)  # (um per V, centre X, centre Y) or None
    sig_cal_status = pyqtSignal(str)
    sig_corr_pos = pyqtSignal(int)
    sig_focus_z = pyqtSignal(float)  # new piezo origin (um)
    sig_release_laser_buttons = pyqtSignal()

    def __init__(self, dev, cwd, cmp, path, config, logg=None, cf=None):
        super().__init__()
        self.devs = dev
        self.vw = cwd
        self.ctrl_panel = self.vw.ctrl_panel
        self.viewer = self.vw.viewer
        self.ao_panel = self.vw.ao_panel
        self.rec = cmp.rec
        self.trg = cmp.trg
        self.lbl = cmp.lbl
        self.lbl_rec = cmp.lbl_rec
        self.path = path
        self.config = config
        self.cfd = cf
        self.logg = logg or logger.setup_logging()
        self._set_signal_executions()
        self._initial_setup()
        self.lasers = []
        self.task_worker = None
        self._batch = None
        self._acq_live = False

    def _set_signal_executions(self):
        # Galvo
        self.ctrl_panel.Signal_galvo_set.connect(self.set_galvo)
        self.ctrl_panel.Signal_scan_calibrate.connect(self.calibrate_scan)
        self.ctrl_panel.Signal_scan_calibration_use.connect(self.use_scan_calibration)
        self.sig_galvo_units.connect(self.ctrl_panel.set_galvo_units)
        self.sig_cal_status.connect(self.ctrl_panel.set_calibration_status)
        # Stand
        self.ctrl_panel.Signal_stand_z_move.connect(self.set_stand_z_position)
        self.ctrl_panel.Signal_stand_z_read.connect(self.get_stand_z_position)
        self.ctrl_panel.Signal_obj_corr_move.connect(self.set_obj_corr_position)
        self.ctrl_panel.Signal_obj_corr_read.connect(self.get_obj_corr_position)
        self.ctrl_panel.Signal_corr_calibrate.connect(self.calibrate_collar)
        self.ctrl_panel.Signal_focus_find.connect(self.find_focus)
        self.sig_focus_z.connect(self.ctrl_panel.set_piezo_origin)
        self.sig_release_laser_buttons.connect(self.ctrl_panel.release_laser_buttons)
        self.sig_corr_pos.connect(self.ctrl_panel.display_obj_corr_position)
        # Piezo
        self.ctrl_panel.Signal_piezo_move.connect(self.set_piezo_positions)
        # Lasers
        self.ctrl_panel.Signal_set_laser.connect(self.set_laser)
        # PMT (Thorlabs PMT1001)
        self.ctrl_panel.Signal_pmt_enable.connect(self.set_pmt_enable)
        self.ctrl_panel.Signal_pmt_apply.connect(self.set_pmt_settings)
        # DAQ
        self.ctrl_panel.Signal_daq_reset.connect(self.reset_daq_channels)
        self.ctrl_panel.Signal_daq_update.connect(self.update_daq_sample_rate)
        # the panel loaded its saved rate before this connection: send it once
        self.update_daq_sample_rate(self.ctrl_panel.QSpinBox_daq_sample_rate.value())
        self.ctrl_panel.Signal_plot_trigger.connect(self.plot_trigger)
        # Acquisitions
        self.ctrl_panel.Signal_video.connect(self.video)
        self.ctrl_panel.Signal_data_acquire.connect(self.data_acquisition)
        self.psv.connect(self.save_scan)
        self.sig_acq_live.connect(self.update_acquisition_live_view)
        self.sig_set_plots.connect(self._set_plots)
        self.sig_task_text.connect(self._show_task_text)
        self.sig_dm_cmd_added.connect(self._select_new_dm_cmd)
        self.sig_piezo_z.connect(self._show_piezo_z)
        self.sig_plt.connect(self.plot_curve)
        # Deformable Mirror
        self.ao_panel.Signal_set_zernike.connect(self.set_zernike)
        self.ao_panel.Signal_set_dm.connect(self.set_dm_current)
        self.ao_panel.Signal_set_dm_flat.connect(self.set_dm_flat)
        self.ao_panel.Signal_update_cmd.connect(self.update_dm)
        self.ao_panel.Signal_load_dm.connect(self.load_dm)
        self.ao_panel.Signal_save_dm.connect(self.save_dm)
        # AO
        self.ao_panel.Signal_sensorlessAO_run.connect(self.run_sensorless_iteration)

    def _initial_setup(self):
        try:
            self.reset_galvo_positions()
            self.reset_piezo_positions()
            self.laser_lists = list(self.devs.laser.lasers.keys())
            self.lasers_standby(initial=True)  # all lasers on, digital modulation
            self.ao_panel.QComboBox_dms.addItem(self.devs.dfm.dm_model)
            for i in range(len(self.devs.dfm.dm_cmd)):
                self.ao_panel.QComboBox_cmd.addItem(f"{i}")
            self.ao_panel.QComboBox_cmd.setCurrentIndex(self.devs.dfm.current_cmd)
            self.logg.info("Finish setting up controllers")
        except Exception as e:
            self.logg.error(f"Initial setup Error: {e}")
        self._show_pmt_status()  # PMT panel: state read from the PMT (off at start)
        self._send_scan_constants()
        self._load_scan_calibration()

    # ------------------------------------------------------------------
    # Galvo scan calibration (um per volt, scan curves) from a grid image
    # ------------------------------------------------------------------
    SCAN_CALIBRATION_KEY = "Scan Calibration"  # config: path of the calibration file

    def _send_scan_constants(self):
        """Timing rules of the scan generator, for the Galvo panel's readouts."""
        try:
            trg = self.trg
            lag = bool(trg.point_scan_lag_compensation)
            self.ctrl_panel.set_scan_constants(
                tau_us=1e6 / (2 * np.pi * float(trg.galvo.gs.closed_loop_bandwidth_Hz)),
                run_in_tau=float(trg.point_scan_run_in_tau) if lag else 0.0, lag_tau=1.0 if lag else 0.0,
                line_settle_tau=float(trg.resolft_line_settle_tau), pixel_settle_tau=float(trg.resolft_pixel_settle_tau),
                apd_ch=trg.APD_CH, pmt_ch=trg.PMT_CH, timing_fn=trg.auto_galvo_times)
        except Exception as e:
            self.logg.error(f"Galvo panel timing constants: {e}")

    def _calibration_status(self, on):
        """Galvo panel calibration line: "short\ndetails" (details as tooltip)."""
        cor, path = getattr(self, "scan_corrector", None), self.config.get(self.SCAN_CALIBRATION_KEY, "")
        if cor is None:
            return "none (volts)\nNo scan calibration: the galvo parameters are in volts. Calibrate with a square grid."
        cal = cor.cal
        sx, sy = cal.um_per_volt
        name = f"{os.path.basename(path)} ({cal.info.get('date', '?')[:16]})"
        if not on:
            return f"off (volts)\nCalibration off: raw galvo volts. Available: {name}"
        field = ("linear (scale, axis angle)" if cor.linear else
                 f"nonlinearity corrected in X {cor.lo[0]:.2f}..{cor.hi[0]:.2f} V, Y {cor.lo[1]:.2f}..{cor.hi[1]:.2f} V")
        return (f"{cor.scale_um_per_v:.3f} um/V\n"
                f"In use: {cor.scale_um_per_v:.3f} um/V on X and Y (measured X {sx:.3f}, Y {sy:.3f}), "
                f"axis {90 + cal.info.get('skew_deg', 0.0):.2f} -> 90 deg, {field}. {name}")

    def _load_scan_calibration(self):
        """Load the scan calibration named in the config (if any) and use it
        for all scans when Calibrated is checked."""
        self.scan_cal, self.scan_corrector = None, None
        path = self.config.get(self.SCAN_CALIBRATION_KEY)
        if not path:
            self.logg.info("No galvo scan calibration in the config (Galvo panel: Calibrate Scan)")
            self.sig_cal_status.emit(self._calibration_status(False))
            return
        try:
            self._set_scan_calibration(scan_calibration.ScanCalibration.load(path))
            self.logg.info(f"Scan calibration {path} ({self.scan_cal.info.get('date', '?')})")
        except Exception as e:
            self.logg.error(f"Scan calibration {path} not loaded: {e}")

    def _set_scan_calibration(self, cal):
        self.scan_cal = cal
        self.scan_corrector = scan_calibration.ScanCorrector(cal)
        self.use_scan_calibration(self.ctrl_panel.use_scan_calibration())

    @pyqtSlot(bool)
    def use_scan_calibration(self, on: bool):
        """Scans (and galvo positions) through the scan calibration, or raw volts."""
        cor = getattr(self, "scan_corrector", None)
        self.sig_cal_status.emit(self._calibration_status(on))
        if on and cor is None:
            self.trg.scan_corrector = None
            self.sig_galvo_units.emit(None)
            self.logg.info("Scan calibration: none loaded, scans in raw galvo volts")
            return
        self.trg.scan_corrector = cor if on else None
        # galvo parameters shown in um with the calibration (GUI thread, via the signal)
        self.sig_galvo_units.emit((cor.scale_um_per_v, cor.center[0], cor.center[1]) if on else None)
        if on:
            self.logg.info(f"Scan calibration in use: {cor.describe()}")
        else:
            self.logg.info("Scan calibration off: scans in raw galvo volts")
        if not self.devs.daq.busy():
            self.reset_galvo_positions()

    CAL_DETECTOR_SLOT = {"APD": 0, "PMT": 1}  # image slots of ImgRecon

    @pyqtSlot(float, str)
    def calibrate_scan(self, pitch_um: float, detector: str):
        """Calibrate Scan: acquire one Point Scan frame of the grid with the
        current galvo settings and lasers, then fit the calibration to the
        image of ``detector`` ("PMT" or "APD")."""
        if self.devs.daq.busy():
            self.logg.error("Calibrate Scan: stop the live view first")
            return
        if self.ctrl_panel.get_galvo_fast_axis() != 0:
            self.logg.error("Calibrate Scan: set Fast Axis to 0 (X) for the calibration scan")
            return
        if detector not in self.CAL_DETECTOR_SLOT:
            self.logg.error(f"Calibrate Scan: unknown detector {detector}")
            return
        if detector == "PMT" and self.ctrl_panel.get_pmt_mode() == "None":
            self.logg.error("Calibrate Scan: the PMT is not used (Detectors: PMT is None); "
                            "choose Analog / Digital PMT or calibrate with the APD")
            return
        self._cal_pitch_um = float(pitch_um)
        self._cal_detector = detector
        self._start_acquisition("Scan Calibration", self._scan_calibration_task, 1, "scan_calibration")

    def _scan_calibration_task(self):
        """One Point Scan frame in raw galvo volts (no calibration), then the fit."""
        prefix = os.path.join(self.path, time.strftime("%H%M%S") + "_scan_calibration")
        corrector, self.trg.scan_corrector = self.trg.scan_corrector, None
        try:
            try:
                self._prepare_scan(prefix, "point")
            except Exception as e:
                self.logg.error(f"Calibrate Scan: error preparing the point scan: {e}")
                self.finish_point_scan()
                return
            try:
                self.devs.daq.run_triggers()
                self.devs.daq.wait_for_counts()
            except Exception as e:
                self.logg.error(f"Calibrate Scan: error running the point scan: {e}")
                self.finish_point_scan()
                return
            self.finish_point_scan()
            self.fit_scan_calibration(self._cal_pitch_um, prefix, self._cal_detector)
        finally:
            if self.trg.scan_corrector is None and self.scan_corrector is corrector:
                self.trg.scan_corrector = corrector  # no new calibration: back to the old one
            if not self.devs.daq.busy():
                self.reset_galvo_positions()

    def fit_scan_calibration(self, pitch_um: float, prefix: str, detector: str = "PMT"):
        """Fit the galvo scan calibration to the last point-scan image of
        ``detector`` (a square grid of ``pitch_um``) and make it the
        calibration in use."""
        x_axis, y_axis, x_name, x_unit, y_name, y_unit = self.trg.display_axes
        if x_axis is None or y_axis is None or x_unit != "V" or y_unit != "V":
            self.logg.error("Calibrate Scan: needs an XY galvo scan image (Point Scan / RESOLFT), "
                            f"the last scan has {x_name} ({x_unit}) x {y_name} ({y_unit}) axes")
            return
        x_axis, y_axis = np.asarray(x_axis, dtype=float), np.asarray(y_axis, dtype=float)
        det = detector
        img = np.asarray(self.rec.live_rec[self.CAL_DETECTOR_SLOT[det]], dtype=float).copy()
        if img.size == 0 or np.ptp(img) == 0:
            self.logg.error(f"Calibrate Scan: the {det} image is empty (no signal)")
            return
        try:
            cal = scan_calibration.calibrate_grid(img, x_axis, y_axis, pitch_um=pitch_um)
        except Exception as e:
            self.logg.error(f"Calibrate Scan ({det}): {e}")
            self.logg.error(f"Calibrate Scan: {det} image {img.shape} (rows x columns), "
                            f"X {x_axis[0]:.4f} .. {x_axis[-1]:.4f} V, Y {y_axis[0]:.4f} .. {y_axis[-1]:.4f} V")
            try:
                tf.imwrite(f"{prefix}_failed_{det}.tif", data=img.astype(np.float32), photometric="minisblack")
                np.savez(prefix + "_failed_axes.npz", x=x_axis, y=y_axis)
                self.logg.error(f"Calibrate Scan: image kept as {prefix}_failed_{det}.tif for checking")
            except Exception as e2:
                self.logg.error(f"Calibrate Scan: cannot write {prefix}: {e2}")
            return
        cal.info.update({"detector": det})
        try:
            cal.save(prefix + ".json")
            tf.imwrite(prefix + "_grid.tif", data=img.astype(np.float32), photometric="minisblack")
            np.savez(prefix + "_grid_axes.npz", x=x_axis, y=y_axis)
        except Exception as e:
            self.logg.error(f"Calibrate Scan: cannot write {prefix}: {e}")
            return
        try:
            scan_calibration.plot_calibration(cal, img, x_axis, y_axis, prefix + ".png")
        except Exception as e:
            self.logg.error(f"Calibrate Scan: plot not written: {e}")
        for line in cal.summary().splitlines():
            self.logg.info(line)
        self.logg.info(f"Scan calibration ({det} image) written to {prefix}.json / .png")
        self.config[self.SCAN_CALIBRATION_KEY] = prefix + ".json"
        self._set_scan_calibration(cal)
        if self.cfd:
            try:
                with open(self.cfd, "w") as f:
                    json.dump(self.config, f, indent=4)
                self.logg.info(f"Scan calibration set in the config {self.cfd}")
            except Exception as e:
                self.logg.error(f"Calibrate Scan: config {self.cfd} not updated: {e}")

    def _calibrated_axes(self):
        """Scan calibration of the scan being saved (its axes are then in um)."""
        cor = self.trg.scan_corrector
        if cor is None:
            return {}
        return {"um_per_nominal_volt": cor.scale_um_per_v, "scan_calibration": json.dumps(cor.cal.to_dict())}

    def reset_galvo_positions(self):
        g_x, g_y = self.ctrl_panel.get_galvo_positions()
        try:
            self.devs.daq.set_galvo_position([float(g_x), float(g_y)], [0, 1])
        except Exception as e:
            self.logg.error(f"Galvo Error: {e}")

    @pyqtSlot(float, float)
    def set_galvo(self, volt_x: float, volt_y: float):
        try:
            self.devs.daq.set_galvo_position([float(volt_x), float(volt_y)], [0, 1])
        except Exception as e:
            self.logg.error(f"Galvo Error: {e}")

    @pyqtSlot()
    def update_galvo_scanner(self):
        self.trg.galvo_fast_axis = self.ctrl_panel.get_galvo_fast_axis()
        self.trg.line_repetition = self.ctrl_panel.get_line_repetition()
        galvo_positions, galvo_ranges, dot_steps, offset = self.ctrl_panel.get_galvo_scan_parameters()
        self.trg.update_galvo_scan_parameters(origins=galvo_positions, ranges=galvo_ranges, foci=dot_steps,
                                              offsets=offset)
        self.logg.info(f"Galvo times (automatic): ramp {self.trg.galvo_ramp_time} us, flyback "
                       f"{self.trg.point_flyback_time} us, pixel step {self.trg.galvo_step_response} us, "
                       f"line return {self.trg.galvo_return_time} us")

    @pyqtSlot(int)
    def set_obj_corr_position(self, value_corr: int):
        try:
            self.devs.dmi.mov_corr(value_corr)
            QTimer.singleShot(100, lambda: self.update_obj_corr_display())
        except Exception as e:
            self.logg.error(f"Piezo Error: {e}")

    @pyqtSlot()
    def get_obj_corr_position(self):
        try:
            self.devs.dmi.get_corr()
            QTimer.singleShot(100, lambda: self.update_obj_corr_display())
        except Exception as e:
            self.logg.error(f"Piezo Error: {e}")

    def update_obj_corr_display(self):
        try:
            self.ctrl_panel.display_obj_corr_position(self.devs.dmi.current_corr)
        except Exception as e:
            self.logg.error(f"Piezo Read Error: {e}")

    @pyqtSlot(int)
    def set_stand_z_position(self, value_z: int):
        try:
            self.devs.dmi.mov_z(value_z)
            QTimer.singleShot(100, lambda: self.update_stand_z_display())
        except Exception as e:
            self.logg.error(f"Piezo Error: {e}")

    @pyqtSlot()
    def get_stand_z_position(self):
        try:
            self.devs.dmi.get_z()
            QTimer.singleShot(100, lambda: self.update_stand_z_display())
        except Exception as e:
            self.logg.error(f"Piezo Error: {e}")

    def update_stand_z_display(self):
        try:
            self.ctrl_panel.display_stand_z_position(self.devs.dmi.current_z)
        except Exception as e:
            self.logg.error(f"Piezo Read Error: {e}")

    def reset_piezo_positions(self):
        pos_z = self.ctrl_panel.get_piezo_positions()
        self.set_piezo_position_z(pos_z)

    @pyqtSlot(str, float)
    def set_piezo_positions(self, axis: str, value_z: float):
        if axis == "z":
            self.set_piezo_position_z(value_z)

    def set_piezo_position_z(self, pos_z):
        """Move the piezo to ``pos_z`` um (GUI z, resets). During live video the
        piezo moves inside the running scan (the DAQ rewrites the live waveform);
        during an acquisition it does not (the GUI z is used by the next scan)."""
        daq = self.devs.daq
        if not daq.piezo_movable():
            self.logg.warning(f"Piezo not moved to {pos_z:.2f} um now: an acquisition is running "
                              f"(the GUI z is used by the next scan)")
            return
        try:
            before = getattr(daq, "piezo_v", None)
            daq.set_piezo_position([pos_z / self.trg.piezo_conv_factor], [2])
            self.sig_piezo_z.emit(float(pos_z))           # commanded z on the display (any thread)
            axes = self.trg.display_axes
            if daq.busy() and axes[4] == "Z" and before is not None and QThread.currentThread() is self.thread():
                # live PSF section: its z sweep moved along, so does the image's z axis
                dz = (daq.piezo_v - before) * self.trg.piezo_conv_factor
                self.trg.display_axes = (axes[0], np.asarray(axes[1]) + dz, *axes[2:])
                self._show_scan_axes()
            if QThread.currentThread() is self.thread():  # read it back on the GUI thread only
                QTimer.singleShot(100, self.update_piezo_display_z)
        except Exception as e:
            self.logg.error(f"Piezo Error: {e}")

    def update_piezo_display_z(self):
        if self.devs.daq.busy():  # a scan started meanwhile: its tasks own the analog input
            return
        try:
            volts = self.devs.daq.get_piezo_position([2])   # piezo sensor, 0-10 V
            self.ctrl_panel.display_piezo_position(volts * self.trg.piezo_conv_factor, 2)  # um, as the GUI z
        except Exception as e:
            self.logg.error(f"Piezo Read Error: {e}")

    def update_piezo_scanner(self):
        axis_origins, axis_lengths, step_sizes = self.ctrl_panel.get_piezo_scan_parameters()
        return_time = self.ctrl_panel.get_piezo_scan_time()
        self.trg.update_piezo_scan_parameters(axis_lengths, step_sizes, axis_origins, return_time)

    def _pmt(self):
        pmt = getattr(self.devs, "pmt", None)
        if pmt is None:
            self.logg.error("PMT1001 is not connected")
        return pmt

    def _show_pmt_status(self):
        pmt = getattr(self.devs, "pmt", None)
        if pmt is None:
            self.ctrl_panel.display_pmt_status(None, False)
            return
        try:
            self.ctrl_panel.display_pmt_status(pmt.get_gain_volts(), pmt.is_enabled())
        except Exception as e:
            self.logg.error(f"PMT Error: {e}")

    @pyqtSlot(float, float, float)
    def set_pmt_settings(self, gain: float, bandwidth: float, offset: float):
        """Send gain (%), bandwidth (Hz) and output offset (V) to the PMT."""
        pmt = self._pmt()
        if pmt is not None:
            try:
                pmt.set_bandwidth(bandwidth)
                pmt.set_offset(offset)
                pmt.set_gain(gain)
            except Exception as e:
                self.logg.error(f"PMT Error: {e}")
        self._show_pmt_status()

    @pyqtSlot(bool, float, float, float)
    def set_pmt_enable(self, on: bool, gain: float, bandwidth: float, offset: float):
        """PMT on: send the panel settings, then switch the high voltage on. Off: switch it off."""
        pmt = self._pmt()
        if pmt is not None:
            try:
                if on:
                    pmt.set_bandwidth(bandwidth)
                    pmt.set_offset(offset)
                    pmt.set_gain(gain)
                    pmt.enable(True)
                else:
                    pmt.enable(False)
            except Exception as e:
                self.logg.error(f"PMT Error: {e}")
        self._show_pmt_status()

    # ------------------------------------------------------------------
    # Lasers (all Cobolt: 405, 488 #0, 488 #1 06-MLD, 561 06-DPL): all on for
    # the whole session, switched off only when the program closes. Idle and in
    # scans they are in digital modulation (the scan TTLs give the light); the
    # ON button switches a laser to constant power, OFF back to modulation.
    # Trigger channel -> laser: 0 405, 1 488_0, 2 488_1, 3 561 (config keys).
    # ------------------------------------------------------------------
    LASER_NAMES = ("405", "488_0", "488_1", "561")

    def _laser_names(self):
        """Configured lasers in trigger-channel order (those that connected)."""
        return [n for n in self.LASER_NAMES if n in getattr(self.devs.laser, "lasers", {})]

    _lasers_need_on = True  # not switched on yet, or switched off for safety

    def _ttl_low(self):
        """All laser TTLs low. If that cannot be confirmed the lasers are switched
        off (they would emit on a TTL left high) until the next scan."""
        if self.devs.daq.digital_lines_low():
            return True
        try:
            self.devs.laser.laser_off("all")
            self._lasers_need_on = True
            self.logg.error("Laser TTL lines not confirmed low: all lasers switched OFF")
        except Exception as e:
            self.logg.error(f"Laser TTL lines not confirmed low and the lasers did not switch off: {e} - "
                            f"block the beam")
        return False

    def lasers_standby(self, initial=False):
        """Every laser in digital modulation at its panel power (on; light only
        from the scan TTLs), with the TTL lines low first. Switches the lasers on
        at start-up (and after a safety switch-off)."""
        if not self.devs.daq.busy() and not self._ttl_low():
            return
        pws = self.ctrl_panel.get_cobolt_laser_power("all")
        names = self._laser_names()
        try:
            self.devs.laser.set_modulation_mode(names, [pws[self.LASER_NAMES.index(n)] for n in names])
            if initial or self._lasers_need_on:
                self.devs.laser.laser_on("all")
                self._lasers_need_on = False
        except Exception as e:
            self.logg.error(f"Cobolt Laser Error: {e}")
        if initial:
            self.logg.info(f"Lasers on, digital modulation: {', '.join(names)}")

    @pyqtSlot(list, bool, float)
    def set_laser(self, laser: list, sw: bool, pw: float):
        """ON button: constant power. OFF button: back to digital modulation
        (the laser stays on)."""
        if not sw and not self.devs.daq.busy() and not self._ttl_low():
            return  # the lasers were switched off
        try:
            if sw:
                self.devs.laser.set_constant_power(laser, [pw] * len(laser))
            else:
                self.devs.laser.set_modulation_mode(laser, [pw] * len(laser))
            self.devs.laser.laser_on(laser)
        except Exception as e:
            self.logg.error(f"Cobolt Laser Error: {e}")

    def set_lasers(self, lasers):
        """Before a scan: every laser back to digital modulation (a laser left
        on constant power would shine through the scan; its ON button is
        released), at the panel powers; the scan's TTLs of ``lasers`` (trigger
        channels) give the light."""
        self.lasers_standby()
        self.sig_release_laser_buttons.emit()

    def lasers_off(self):
        """After a scan: no light. The lasers stay on in digital modulation, so
        their TTL lines must be low: a stopped scan leaves them at their last
        value. (Lasers are switched off only when the program closes, or here if
        the lines cannot be set low.)"""
        self._ttl_low()

    @pyqtSlot(int)
    def update_daq_sample_rate(self, sr: int):
        self.trg.update_sampling_rate(sr * 1000)
        self.devs.daq.sample_rate = sr * 1000

    @pyqtSlot()
    def reset_daq_channels(self):
        self.devs.daq.reset_daq()

    def update_digital_timings(self):
        digital_starts, digital_ends = self.ctrl_panel.get_digital_parameters()
        self.trg.update_digital_parameters(digital_starts, digital_ends)

    def update_trigger_parameters(self):
        try:
            # without a PMT its TTL window does not set the pixel cycle length
            self.trg.pmt_enabled = self.ctrl_panel.pmt_enabled()
            self.update_digital_timings()
            self.update_galvo_scanner()
            self.update_piezo_scanner()
            self.logg.info(f"Trigger Updated")
        except Exception as e:
            self.logg.error(f"Trigger Error: {e}")

    # ------------------------------------------------------------------
    # Detectors
    #   slot 0 / graph_plot_0: the APD, photon counter 0 (DO line 3 enables it,
    #                          detection window = APD TTL)
    #   slot 1 / graph_plot_1: the PMT, either photon counter 1 (Digital PMT)
    #                          or analog input 0 (Analog PMT); window = PMT TTL.
    #                          With PMT "None" slot 1 stays empty (zeros).
    # ------------------------------------------------------------------
    def _detector_readers(self, positions=False):
        """Analog input channels to read: the analog PMT first (if selected),
        then the galvo position feedback (AI 1, 2) when ``positions``."""
        readers = [self.devs.daq.pmt_analog_input] if self.ctrl_panel.is_analog_pmt() else []
        if positions:
            readers += [1, 2]
        return readers or None

    def _arm_detectors(self, recon, n_samples):
        """Set up the APD counter (and the digital PMT counter) for ``n_samples``
        samples and send the APD / PMT data to slots 0 / 1 of ``recon``.
        Call after ``write_triggers``, which creates the analog PMT buffer."""
        daq = self.devs.daq
        daq.photon_counter_length = n_samples
        daq.prepare_photon_counter(self.ctrl_panel.is_digital_pmt())
        daq.counter_data.on_update(recon.point_scan_live_recon)
        if daq.analog_pmt_data is not None:
            daq.analog_pmt_data.on_update(recon.point_scan_live_recon)

    def _show_scan_axes(self):
        """Draw the live images on the axes of the current scan (GUI thread)."""
        x_axis, y_axis, x_name, x_unit, y_name, y_unit = self.trg.display_axes
        self.viewer.set_axis_labels(x_name, x_unit, y_name, y_unit)
        self.viewer.set_graph_with_axes(self.rec.live_rec[0], self.rec.live_rec[1], x_axis, y_axis)

    def _set_pixel_cycle(self, recon, n_total):
        """Pixel-cycle scans (RESOLFT, PSF section): tell ``recon`` how to cut the
        trace into per-pixel cycles (saved photon counts)."""
        n_lines, n_pixels = self.trg.scan_shape
        pad, lead = self.trg.scan_line_pad, self.trg.scan_frame_lead
        rep, r_pad = self.trg.scan_line_rep, self.trg.scan_repeat_pad
        pads = (rep - 1) * r_pad + pad  # of all passes of a line
        cycle = ((n_total - lead) // n_lines - pads) // (rep * n_pixels)
        if lead + n_lines * (rep * n_pixels * cycle + pads) == n_total:
            recon.set_pixel_cycle(cycle, pad, lead, r_pad)
        else:
            self.logg.error(f"Cannot split {n_total} samples into {n_lines} lines x {rep} passes x "
                            f"{n_pixels} pixel cycles")

    def _set_scan_recon(self, recon, gates, dwell):
        """Point-scan reconstruction of the current galvo frame: one gate row
        and dwell per detector slot (APD, PMT)."""
        recon.point_scan_gate_mask = gates
        n_lines, n_pixels = self.trg.scan_shape  # set by the generator of the current scan
        recon.set_point_scan_params(n_lines=n_lines, n_pixels=n_pixels, dwell_samples=dwell,
                                    line_rep=self.trg.scan_line_rep)

    def prepare_video(self, vd_mod, finite=False):
        self.lasers = self.ctrl_panel.get_lasers()
        self.set_lasers(self.lasers)
        self.update_trigger_parameters()
        pmt_mode = self.ctrl_panel.get_pmt_mode()
        self.viewer.set_plots(pmt_mode)
        readers = self._detector_readers()
        if vd_mod in ("RESOLFT Scan", "Point Scan 3D"):
            dtr, gtr, dch, gch, pos, gts, pdw = self.trg.generate_resolft_scan_2d(self.lasers)
        elif vd_mod in self.PSF_MODES:
            # live: fast confocal lines with a continuous piezo ramp (the acquisition keeps the full cycle)
            dtr, gtr, dch, gch, pos, gts = self.trg.generate_section_scan_live(self.lasers, self.PSF_MODES[vd_mod])
            pdw = 1
        elif vd_mod == "Point Scan":
            dtr, gtr, dch, gch, pos, gts = self.trg.generate_point_scan_2d(self.lasers)
            pdw = 1
        else:
            raise Exception(f"Invalid video mode {vd_mod}")
        self.devs.daq.write_triggers(analog_sequences=gtr, analog_channels=gch,
                                     digital_sequences=dtr, digital_channels=dch,
                                     reader_channels=readers, finite=finite)
        self.logg.info(f"Detectors: APD + {pmt_mode}, analog inputs {readers}")
        self.viewer.psr_mode = True
        self.viewer.psr_fn = 1
        self._set_scan_recon(self.rec, gts, pdw)
        self.rec.prepare_point_scan_live_recon()
        self._arm_detectors(self.rec, dtr.shape[-1])

        self.viewer.photon_pool.reset_buffer(max_len=self.devs.daq.photon_counter_length,
                                             dt_s=1 / self.devs.daq.sample_rate,
                                             px=tuple(self.trg.scan_shape))
        if getattr(self.viewer, "psr_worker", None) is None:
            self.viewer.psr_worker = run_threads.PSLiveWorker(self.rec,
                                                              self.devs.daq.counter_data,
                                                              self.devs.daq.analog_pmt_data,
                                                              fps=10, parent=self.viewer)
            self.viewer.psr_worker.psr_ready.connect(self.viewer.photon_pool.new_acquire)
            self.viewer.psr_worker.psr_new.connect(self.viewer.on_psr_frame)
            self.viewer.psr_worker.start()

    @pyqtSlot(bool, str)
    def video(self, sw: bool, md: str):
        if sw:
            try:
                self.prepare_video(md)
                self.logg.info(f"Finish preparing video")
            except Exception as e:
                self.logg.error(f"Error preparing imaging video: {e}")
                self.devs.daq.stop_triggers()
                self.lasers_off()
                return
            self.start_video()
        else:
            self.stop_video()

    def start_video(self):
        try:
            self.devs.daq.run_triggers()
            self.viewer.stream_trace(self.viewer.photon_pool.xt, self.viewer.photon_pool.buf_0,
                                     self.viewer.photon_pool.buf_1)
            self._show_scan_axes()
            self.logg.info("Live Video Started")
        except Exception as e:
            self.logg.error(f"Error starting imaging video: {e}")
            self.stop_video()
            return

    def _stop_psr_worker(self):
        worker = getattr(self.viewer, "psr_worker", None)
        self.viewer.psr_worker = None
        if worker is not None:
            worker.stop()

    def stop_video(self):
        """Every step runs even if an earlier one fails, so the scan always ends
        with its outputs released and the laser TTLs low."""
        daq = self.devs.daq
        ok = True
        for step in (self._stop_psr_worker, daq.stop_photon_count, daq.stop_pmt_read, daq.stop_triggers,
                     self.lasers_off, self.reset_galvo_positions, self.reset_piezo_positions):
            try:
                step()
            except Exception as e:
                ok = False
                self.logg.error(f"Error stopping imaging video ({getattr(step, '__name__', step)}): {e}")
        if ok:
            self.logg.info(r"Live Video Stopped")

    def _cleanup_psr_worker(self):
        """Properly cleanup psr worker"""
        worker = getattr(self.viewer, "psr_worker", None)
        if worker is not None:
            worker.stop()

            try:
                worker.psr_ready.disconnect()
                worker.psr_new.disconnect()
            except TypeError:
                pass

            worker.clear_data()

            worker.deleteLater()
            self.viewer.psr_worker = None

    @pyqtSlot(list, list)
    def plot_curve(self, xx: list, yy: list):
        try:
            self.viewer.plot_trace(y=yy, x=xx, overlay=False)
        except Exception as e:
            self.logg.error(f"Error plotting: {e}")

    @pyqtSlot()
    def plot_trigger(self):
        try:
            self.update_trigger_parameters()
            # rows: 405, 488 off, 488 readout, 561 readout, APD enable, then the APD and PMT gates
            dtr, dch, gts, dwl = self.trg.generate_digital_triggers(list(self.trg.LASER_CHS))
            rows = np.vstack((dtr, gts))
            self.viewer.plot_trace(rows[0], overlay=False)
            for i in range(rows.shape[0] - 1):
                self.viewer.plot_trace(rows[i + 1] + i + 1, overlay=True)
        except Exception as e:
            self.logg.error(f"Error plotting digital triggers: {e}")

    def run_task(self, task, iteration=1, parent=None):
        if getattr(self, "task_worker", None) is not None and self.task_worker.isRunning():
            return
        self.task_worker = run_threads.TaskWorker(task=task, n=iteration, parent=parent)
        self.task_worker.error.connect(self._task_error)
        self.task_worker.finished.connect(self.task_finish)
        self.task_worker.start()

    # --- GUI updates for worker threads: Qt widgets may only be touched on the GUI thread
    @pyqtSlot(str)
    def _set_plots(self, pmt_mode: str):
        self.viewer.set_plots(pmt_mode)

    @pyqtSlot(str)
    def _show_task_text(self, text: str):
        label = getattr(self.vw, "dialog_text", None)
        if label is not None:
            label.setText(text)

    @pyqtSlot(float)
    def _show_piezo_z(self, z_um: float):
        self.ctrl_panel.display_piezo_position(z_um, 2)

    @pyqtSlot(int)
    def _select_new_dm_cmd(self, i: int):
        """Add DM command ``i`` to the command list in the AO panel and select it."""
        combo = self.ao_panel.QComboBox_cmd
        while combo.count() <= i:
            self.ao_panel.update_cmd_index(wst=False)
        combo.setCurrentIndex(i)

    @pyqtSlot(tuple)
    def _task_error(self, err):
        e, tb = err
        self.logg.error(f"Task failed: {e}\n{tb}")

    @pyqtSlot()
    def task_finish(self):
        w = self.task_worker
        self.task_worker = None
        w.deleteLater()
        self.vw.dialog.close()
        self.stop_acquisition_live_view()
        if self._batch is not None:
            self._finalize_batch_acquisition()

    def _start_acquisition(self, txt: str, task, n: int, label: str, always_folder: bool = False):
        """Start an acquisition task repeated ``n`` times.

        For ``n > 1`` every repetition is written straight into one new folder
        (``<time>_<label>``) with an index prefix, and the save dialog is shown
        only once, after all repetitions are done, to name that folder.
        For ``n == 1`` the save dialog is shown after the scan as before,
        unless ``always_folder`` is set.
        """
        if self.task_worker is not None and self.task_worker.isRunning():
            self.logg.error("Another task is still running")
            return
        self._batch = None
        if n > 1 or always_folder:
            tim = time.strftime("%Y%m%d%H%M%S")
            folder = os.path.join(self.path, f"{tim}_{label}")
            try:
                os.makedirs(folder, exist_ok=True)
            except Exception as e:
                self.logg.error(f"Error creating acquisition folder {folder}: {e}")
                return
            self._batch = {"folder": folder, "index": 0, "start": tim, "total": n}
            self.logg.info(f"Saving {n} acquisitions into {folder}")
        self.vw.get_dialog(txt=txt)
        self.run_task(task=task, iteration=n)

    def _emit_acquisition_live(self):
        """Called from the acquisition thread at the end of a prepare step:
        hand the freshly created data buffers to the GUI thread for live view."""
        self.sig_acq_live.emit(self.ctrl_panel.get_pmt_mode(), self.devs.daq.counter_data,
                               self.devs.daq.analog_pmt_data)

    @pyqtSlot(object, object, object)
    def update_acquisition_live_view(self, pmt_mode, counter_data, analog_pmt_data):
        """Show the acquisition live, like the live video.

        Runs on the GUI thread. The first call of an acquisition sets up the
        plots and starts the live worker; later repetitions only point the
        worker at the new photon-count / PMT buffers."""
        try:
            worker = getattr(self.viewer, "psr_worker", None)
            if worker is not None:
                if self._acq_live:
                    worker.set_sources(counter_data, analog_pmt_data)
                return  # otherwise the live video owns the viewer
            self.viewer.set_plots(pmt_mode)
            self.viewer.psr_mode = True
            self.viewer.psr_fn = 1
            self.viewer.photon_pool.reset_buffer(max_len=self.devs.daq.photon_counter_length,
                                                 dt_s=1 / self.devs.daq.sample_rate,
                                                 px=tuple(self.trg.scan_shape))
            self.viewer.stream_trace(self.viewer.photon_pool.xt, self.viewer.photon_pool.buf_0,
                                     self.viewer.photon_pool.buf_1)
            self._show_scan_axes()
            self.viewer.psr_worker = run_threads.PSLiveWorker(self.rec, counter_data, analog_pmt_data,
                                                              fps=10, parent=self.viewer)
            self.viewer.psr_worker.psr_ready.connect(self.viewer.photon_pool.new_acquire)
            self.viewer.psr_worker.psr_new.connect(self.viewer.on_psr_frame)
            self.viewer.psr_worker.start()
            self._acq_live = True
        except Exception as e:
            self.logg.error(f"Error starting acquisition live view: {e}")

    def stop_acquisition_live_view(self):
        if not self._acq_live:
            return
        self._acq_live = False
        try:
            self._cleanup_psr_worker()
            # make sure the last acquired frame is on screen
            if len(self.rec.live_rec) >= 2:
                self.viewer.set_graph_with_axes(self.rec.live_rec[0], self.rec.live_rec[1])
        except Exception as e:
            self.logg.error(f"Error stopping acquisition live view: {e}")

    def _next_file_prefix(self, tim: str) -> str:
        """Path prefix for the files of the acquisition that is starting now."""
        if self._batch is None:
            return os.path.join(self.path, tim)
        idx = self._batch["index"]
        self._batch["index"] = idx + 1
        return os.path.join(self._batch["folder"], f"{idx:03d}_{tim}")

    def _save_scan_result(self, tim: str, prefix: str):
        if self._batch is None:
            # single acquisition: ask for a name on the GUI thread
            self.psv.emit(tim)
        else:
            # repeated acquisition: write now, before the next repetition
            # overwrites the reconstruction buffers
            self.write_scan_data(prefix)

    def _finalize_batch_acquisition(self):
        b = self._batch
        self._batch = None
        self.devs.daq.clear_detector_data()
        self.logg.info(f"{b['index']} of {b['total']} acquisitions written to {b['folder']}")
        fn = self.vw.get_file_dialog(sw="Name Acquisition Folder")
        if not fn:
            self.logg.info(f"Acquisitions kept in {b['folder']}")
            return
        new_folder = os.path.join(self.path, f"{b['start']}_{fn}")
        if os.path.exists(new_folder):
            self.logg.error(f"{new_folder} already exists, acquisitions kept in {b['folder']}")
            return
        try:
            os.rename(b["folder"], new_folder)
            self.logg.info(f"Acquisitions saved in {new_folder}")
        except Exception as e:
            self.logg.error(f"Error renaming {b['folder']} to {new_folder}: {e}")

    @pyqtSlot(str, int)
    def data_acquisition(self, acq_mod: str, acq_num: int):
        if acq_mod == "RESOLFT Scan 2D":
            self.run_resolft_scan(acq_num)
        elif acq_mod == "Point Scan 2D":
            self.run_point_scan(acq_num)
        elif acq_mod == "Point Scan 3D":
            self.run_point_scan_3d(acq_num)
        elif acq_mod == "Labeling Measurement":
            self.run_labelling_measurement(acq_num)
        elif acq_mod in self.PSF_MODES:
            self.run_psf_scan(acq_num, acq_mod)
        else:
            self.logg.error(f"Invalid video mode")

    @pyqtSlot(str)
    def save_scan(self, tm: str):
        fn = self.vw.get_file_dialog()
        if fn is not None:
            fd = os.path.join(self.path, tm + '_' + fn)
        else:
            fd = os.path.join(self.path, tm)
        self.write_scan_data(fd)
        self.devs.daq.clear_detector_data()

    # file name part of each scan kind (written by write_scan_data)
    SCAN_LABELS = {"point": "point_scan", "resolft": "resolft_scan", "psf_xz": "psf_xz", "psf_yz": "psf_yz"}

    def write_scan_data(self, fd: str):
        scan = getattr(self, "_scan_label", "scan")
        img_res = np.array(self.rec.live_rec).astype(np.float32)
        tf.imwrite(str(fd + r"_" + scan + r"_recon_image.tif"), data=img_res,
                   compression='zlib', photometric="minisblack")
        pws = self.ctrl_panel.get_cobolt_laser_power("all")
        try:
            # (2 detector slots: APD, PMT; trace samples, lines, pixels): each 2D
            # slice is laid out like the image, the 2nd axis is the per-pixel trace
            # (counts; volts for an analog PMT): the full pixel cycle for RESOLFT,
            # the gated samples for point scan. With different APD / PMT windows
            # the gated stacks differ in length and are saved per detector.
            # Line repetition: every pass is kept as its own line, in scan order
            # (lines x repetition rows); the image is the mean of the passes.
            n_slots = len(self.rec.live_counts)
            if self.rec.pixel_cycle_samples:
                stacks = [self.rec.point_scan_cycle_stack(i) for i in range(n_slots)]
            else:
                stacks = [self.rec.point_scan_count_stack(i) for i in range(n_slots)]
            if all(st is not None for st in stacks):
                if len({st.shape for st in stacks}) == 1:
                    np.save(str(fd + r"_" + scan + r"_photon_counts.npy"), np.stack(stacks).astype(np.float32))
                else:
                    np.savez(str(fd + r"_" + scan + r"_photon_counts.npz"),
                             apd=stacks[0].astype(np.float32), pmt=stacks[1].astype(np.float32))
            else:
                self.logg.error("Photon count stack not saved: gated samples do not match the scan size")
            np.savez(str(fd + r"_" + scan + r"_laser_powers.npz"), my_list=pws,
                     pmt_mode=self.ctrl_panel.get_pmt_mode())
        except Exception as e:
            self.logg.error(f"Error writing photon counting data: {e}")
        try:
            if self.devs.daq.analog_data is not None:
                np.save(str(fd + r"_" + scan + r"_position_records.npy"), self.devs.daq.analog_data)
            x_axis, y_axis, x_name, x_unit, y_name, y_unit = self.trg.display_axes
            np.savez(str(fd + r"_" + scan + r"_axes.npz"), x=np.asarray(x_axis), y=np.asarray(y_axis),
                     x_name=f"{x_name} ({x_unit})", y_name=f"{y_name} ({y_unit})",  # image columns / rows
                     line_repetition=self.rec.point_scan_line_rep,  # count rows per image row
                     **self._calibrated_axes())
            z_check = (getattr(self, "_scan_extra", None) or {}).pop("z_check", None)
            if z_check:
                np.savez(str(fd + r"_" + scan + r"_z_check.npz"), **z_check)
            with pd.ExcelWriter(str(fd + r"_" + scan + r"_scan_positions.xlsx"), engine="openpyxl") as writer:
                # single piezo axis (z)
                df_pos = pd.DataFrame(np.atleast_1d(self.trg.piezo_scan_positions), columns=["axis_z"])
                df_pos.to_excel(writer, sheet_name="axis_z", index=False)
        except Exception as e:
            self.logg.error(f"Error writing piezo scanning data: {e}")

    # live / acquisition mode name -> scanned galvo axis of the PSF section (with z)
    PSF_MODES = {"PSF XZ": 0, "PSF YZ": 1}

    def _prepare_scan(self, prefix, kind: str):
        """Write the triggers of one frame - kind "resolft" / "point" (2D galvo) or
        "psf_xz" / "psf_yz" (section with the piezo) - set up the reconstruction
        and arm the APD / PMT."""
        self._scan_label = self.SCAN_LABELS.get(kind, kind)
        self.lasers = self.ctrl_panel.get_lasers()
        self.set_lasers(self.lasers)
        self.update_trigger_parameters()
        readers = self._detector_readers(positions=True)
        if kind == "resolft":
            dtr, gtr, dch, gch, pos, gts, pdw = self.trg.generate_resolft_scan_2d(self.lasers)
        elif kind in ("psf_xz", "psf_yz"):
            dtr, gtr, dch, gch, pos, gts, pdw = self.trg.generate_section_scan(self.lasers, 0 if kind == "psf_xz" else 1)
        else:
            dtr, gtr, dch, gch, pos, gts = self.trg.generate_point_scan_2d(self.lasers)
            pdw = 1
        self.devs.daq.write_triggers(analog_sequences=gtr, analog_channels=gch,
                                     digital_sequences=dtr, digital_channels=dch,
                                     reader_channels=readers, finite=True)
        self._set_scan_recon(self.rec, gts, pdw)
        if kind != "point":
            # each pixel is one trigger cycle; lines end with flyback (+ piezo move) padding
            self._set_pixel_cycle(self.rec, dtr.shape[-1])
        self.rec.prepare_point_scan_live_recon()
        self._arm_detectors(self.rec, dtr.shape[-1])
        np.save(str(prefix + f"_{kind}_scanning_triggers.npy"), np.vstack((np.array(gtr), np.array(dtr))))
        self._emit_acquisition_live()

    def prepare_resolft_scan(self, prefix):
        self._prepare_scan(prefix, "resolft")

    def resolft_scan(self):
        tim = time.strftime("%Y%m%d%H%M%S")
        prefix = self._next_file_prefix(tim)
        try:
            self.prepare_resolft_scan(prefix)
        except Exception as e:
            self.logg.error(f"Error preparing RESOLFT scanning: {e}")
            self.finish_resolft_scan()  # lasers off, DAQ tasks released
            return
        try:
            self.devs.daq.run_triggers()
            self.devs.daq.wait_for_counts()
            self._save_scan_result(tim, prefix)
        except Exception as e:
            self.finish_resolft_scan()
            self.logg.error(f"Error running RESOLFT scanning: {e}")
            return
        self.finish_resolft_scan()

    def finish_resolft_scan(self):
        try:
            self.devs.daq.stop_photon_count()
            self.devs.daq.stop_pmt_read()
            self.devs.daq.stop_triggers()
            self.lasers_off()
            self.reset_galvo_positions()
            self.reset_piezo_positions()
            self.logg.info("RESOLFT scanning image acquired")
        except Exception as e:
            self.logg.error(f"Error stopping RESOLFT scanning: {e}")

    def run_resolft_scan(self, n: int):
        self._start_acquisition("RESOLFT Scanning Acquisition", self.resolft_scan, n, "resolft_scan")

    def psf_scan(self, kind):
        self._scan_extra = {}
        tim = time.strftime("%Y%m%d%H%M%S")
        prefix = self._next_file_prefix(tim)
        try:
            self._prepare_scan(prefix, kind)
        except Exception as e:
            self.logg.error(f"Error preparing PSF section scanning: {e}")
            self.finish_psf_scan()  # lasers off, DAQ tasks released
            return
        try:
            self.devs.daq.run_triggers()
            self.devs.daq.wait_for_counts()
            self._scan_extra = {"z_check": self._measure_section_z()}
            self._save_scan_result(tim, prefix)
        except Exception as e:
            self.logg.error(f"Error running PSF section scanning: {e}")
        self.finish_psf_scan()

    def _measure_section_z(self):
        """Piezo position measured during each plane of the last section scan: mean and
        peak-to-peak of the piezo sensor (AI 2, um via piezo_conv_factor) over that plane's
        readout samples. Logs planes that are off by more than a quarter z step."""
        readers = self._detector_readers(positions=True) or []
        data = self.devs.daq.analog_data
        if 2 not in readers or data is None:
            return None
        sensor = np.asarray(data)[readers.index(2)] * self.trg.piezo_conv_factor
        n_lines, n_pixels = self.trg.scan_shape
        lead, pad = self.trg.scan_frame_lead, self.trg.scan_line_pad
        line_len = (sensor.size - lead) // n_lines
        z_set = np.asarray(self.trg.display_axes[1], dtype=float)
        mean, ptp = np.empty(n_lines), np.empty(n_lines)
        for k in range(n_lines):
            seg = sensor[lead + k * line_len: lead + k * line_len + line_len - pad]   # the plane's pixels
            mean[k], ptp[k] = seg.mean(), np.ptp(seg)
        # the sensor may have its own offset: compare plane-to-plane positions to the set ones
        err = (mean - mean.mean()) - (z_set - z_set.mean())
        z_step = np.abs(np.diff(z_set)).max() if z_set.size > 1 else 0.0
        if z_step and np.abs(err).max() > 0.25 * z_step:
            self.logg.error(f"PSF section: piezo off its plane by up to {np.abs(err).max():.3f} um "
                            f"(z step {z_step:.3f} um) - increase Piezo Return / section_piezo_settle_s")
        self.logg.info(f"PSF section z check: max deviation {np.abs(err).max():.3f} um, "
                       f"max motion within a plane {ptp.max():.3f} um")
        return {"z_set_um": z_set, "z_measured_um": mean, "z_motion_in_plane_um": ptp, "z_relative_error_um": err}

    def finish_psf_scan(self):
        try:
            self.devs.daq.stop_photon_count()
            self.devs.daq.stop_pmt_read()
            self.devs.daq.stop_triggers()
            self.lasers_off()
            self.reset_galvo_positions()
            self.reset_piezo_positions()  # the piezo is part of the scan waveform: back to the GUI z
            self.logg.info("PSF section acquired")
        except Exception as e:
            self.logg.error(f"Error stopping PSF section scanning: {e}")

    def run_psf_scan(self, n: int, mode: str):
        kind = "psf_xz" if self.PSF_MODES[mode] == 0 else "psf_yz"
        self._start_acquisition(f"{mode} Acquisition", lambda: self.psf_scan(kind), n, kind)

    def prepare_point_scan(self, prefix):
        self._prepare_scan(prefix, "point")

    def point_scan(self):
        tim = time.strftime("%Y%m%d%H%M%S")
        prefix = self._next_file_prefix(tim)
        try:
            self.prepare_point_scan(prefix)
        except Exception as e:
            self.logg.error(f"Error preparing point scanning: {e}")
            self.finish_point_scan()  # lasers off, DAQ tasks released
            return
        try:
            self.devs.daq.run_triggers()
            self.devs.daq.wait_for_counts()
            self._save_scan_result(tim, prefix)
        except Exception as e:
            self.finish_point_scan()
            self.logg.error(f"Error running point scanning: {e}")
            return
        self.finish_point_scan()

    def finish_point_scan(self):
        try:
            self.devs.daq.stop_photon_count()
            self.devs.daq.stop_pmt_read()
            self.devs.daq.stop_triggers()
            self.lasers_off()
            self.reset_galvo_positions()
            self.reset_piezo_positions()
            self.logg.info("Point scanning image acquired")
        except Exception as e:
            self.logg.error(f"Error stopping point scanning: {e}")

    def run_point_scan(self, n: int):
        self._start_acquisition("Point Scanning Acquisition", self.point_scan, n, "point_scan")

    def prepare_point_scan_3d(self, prefix):
        self._prepare_scan(prefix, "point")
        self._scan_label = "point_scan_3d"

    # Point Scan 3D: z stack with the piezo, through the GUI z range / step (um),
    # centred on the GUI origin; the piezo returns to the origin afterwards.
    stack_piezo_settle_s = 0.05  # wait after each piezo move before scanning the plane

    def _piezo_stack_planes(self):
        """Piezo voltages of the z stack (GUI origin / range / step, um -> V with
        piezo_conv_factor) and the origin voltage."""
        self.update_piezo_scanner()
        volts = np.atleast_1d(np.asarray(self.trg.piezo_scan_positions, dtype=float))
        if volts.size == 0:
            raise ValueError("Empty z range: set the piezo range / step")
        if volts.min() < 0 or volts.max() > 10:
            raise ValueError(f"Piezo stack {volts.min() * self.trg.piezo_conv_factor:.2f} .. "
                             f"{volts.max() * self.trg.piezo_conv_factor:.2f} um is outside the piezo range "
                             f"(0 .. {10 * self.trg.piezo_conv_factor:.0f} um)")
        return volts, float(self.trg.piezo_position)

    def _move_piezo_and_wait(self, volts: float):
        """Set the piezo (from a worker thread, between scans) and let it settle."""
        self.devs.daq.set_piezo_position([float(volts)], [2])
        time.sleep(self.stack_piezo_settle_s)
        self.sig_piezo_z.emit(float(volts) * self.trg.piezo_conv_factor)

    def point_scan_3d(self):
        tim = time.strftime("%Y%m%d%H%M%S")
        try:  # plan the stack before anything is switched on
            volts, origin_v = self._piezo_stack_planes()
        except Exception as e:
            self.logg.error(f"Point Scan 3D not started: {e}")
            return
        prefix = self._next_file_prefix(tim)
        try:
            self.prepare_point_scan(prefix)
        except Exception as e:
            self.logg.error(f"Error preparing point scanning: {e}")
            self.finish_point_scan_3d()  # lasers off, DAQ tasks released
            return
        conv = self.trg.piezo_conv_factor
        try:
            self.logg.info(f"Point Scan 3D: {volts.size} planes, {volts[0] * conv:.3f} .. {volts[-1] * conv:.3f} um")
            data, ai_means = self.img_stack_iteration(volts)
            tf.imwrite(prefix + "_point_scanning_3d_data.tif", data.astype(np.float32))
            np.savez(prefix + "_point_scanning_3d_z.npz", z_um=volts * conv, piezo_volts=volts,
                     origin_um=origin_v * conv, piezo_conv_factor=conv,
                     ai_channels=np.array(self._detector_readers(positions=True)),
                     ai_mean_per_plane=ai_means,  # mean of each recorded analog input during each plane
                     pmt_mode=self.ctrl_panel.get_pmt_mode())
        except Exception as e:
            self.logg.error(f"Error running point scanning: {e}")
        finally:
            try:
                self._move_piezo_and_wait(origin_v)
            except Exception as e:
                self.logg.error(f"Piezo Error returning to the origin: {e}")
        self.finish_point_scan_3d()

    def img_stack_iteration(self, volts):
        """Scan one point-scan frame per piezo voltage: (2 detectors, z, lines, pixels),
        and the mean of each recorded analog input per plane."""
        nz = len(volts)
        imstack = np.zeros((2, nz, self.rec.point_scan_n_lines, self.rec.point_scan_n_pixels), dtype=np.float32)
        ai_means = []
        for n, v in enumerate(volts):
            self._move_piezo_and_wait(v)
            self.one_scan()
            imstack[0, n] = self.rec.live_rec[0]
            imstack[1, n] = self.rec.live_rec[1]
            ad = self.devs.daq.analog_data
            ai_means.append(np.asarray(ad).mean(axis=-1) if ad is not None else np.array([]))
        return imstack, np.array(ai_means)

    def finish_point_scan_3d(self):
        try:
            self.devs.daq.stop_photon_count()
            self.devs.daq.stop_pmt_read()
            self.devs.daq.stop_triggers()
            self.lasers_off()
            self.reset_galvo_positions()
            self.reset_piezo_positions()
            self.logg.info("Point scanning image acquired")
        except Exception as e:
            self.logg.error(f"Error stopping point scanning: {e}")

    # ------------------------------------------------------------------
    # Find Focus: z stack, saved; its focal plane becomes the piezo origin
    # ------------------------------------------------------------------
    @pyqtSlot(str)
    def find_focus(self, detector: str):
        if self.devs.daq.busy():
            self.logg.error("Find Focus: stop the live view first")
            return
        if detector == "PMT" and self.ctrl_panel.get_pmt_mode() == "None":
            self.logg.error("Find Focus: the PMT is not used (Detectors: PMT is None)")
            return
        self._focus_detector = detector
        self._start_acquisition("Find Focus", self._focus_task, 1, "find_focus")

    def _focus_task(self):
        det = self._focus_detector
        tim = time.strftime("%Y%m%d%H%M%S")
        prefix = os.path.join(self.path, tim + "_find_focus")
        try:
            volts, origin_v = self._piezo_stack_planes()
        except Exception as e:
            self.logg.error(f"Find Focus not started: {e}")
            return
        conv = self.trg.piezo_conv_factor
        z_um = volts * conv
        try:
            self.prepare_point_scan(prefix)
        except Exception as e:
            self.logg.error(f"Find Focus: error preparing the point scan: {e}")
            self.finish_point_scan_3d()
            return
        result = None
        try:
            self.logg.info(f"Find Focus: {volts.size} planes, {z_um[0]:.3f} .. {z_um[-1]:.3f} um, {det} image")
            data, ai_means = self.img_stack_iteration(volts)
            tf.imwrite(prefix + "_3d_data.tif", data.astype(np.float32))  # (APD, PMT; z, y, x)
            stack = data[self.CAL_DETECTOR_SLOT[det]]
            result = focus_finding.find_focus(stack, z_um)
            np.savez(prefix + "_z.npz", z_um=z_um, piezo_volts=volts, origin_um=origin_v * conv,
                     piezo_conv_factor=conv, ai_channels=np.array(self._detector_readers(positions=True)),
                     ai_mean_per_plane=ai_means, pmt_mode=self.ctrl_panel.get_pmt_mode(), detector=det,
                     focus_um=result["z_um"], focus_signal_um=result["z_signal_um"],
                     normalized_variance=result["normalized_variance"], signal=result["signal"])
            try:
                focus_finding.plot_focus(result, stack, z_um, prefix + ".png", f"Find Focus ({det})")
            except Exception as e:
                self.logg.error(f"Find Focus: plot not written: {e}")
        except Exception as e:
            self.logg.error(f"Find Focus: {e}")
        finally:
            self.finish_point_scan_3d()  # lasers off, piezo back to the (old) origin
        if result is None:
            return
        z_best = float(result["z_um"])
        if result["plane"] in (0, len(z_um) - 1):
            self.logg.warning(f"Find Focus: no focus inside the stack ({z_um[0]:.2f} .. {z_um[-1]:.2f} um; sharpest "
                              f"at its end, {z_best:.2f} um) - piezo origin unchanged ({origin_v * conv:.3f} um). "
                              f"Increase Range or move Origin and run Find Focus again.")
            return
        if result["at_edge"]:
            self.logg.warning(f"Find Focus: focus {z_best:.3f} um, but an end of the stack is still nearly as "
                              f"sharp - check, or run Find Focus again around the new origin")
        if abs(result["z_signal_um"] - z_best) > 2 * abs(float(np.median(np.diff(z_um)))) if z_um.size > 1 else False:
            self.logg.warning(f"Find Focus: contrast and brightness disagree ({z_best:.3f} vs "
                              f"{result['z_signal_um']:.3f} um); using the contrast maximum")
        self.logg.info(f"Find Focus: focal plane {z_best:.3f} um (was {origin_v * conv:.3f} um); piezo origin set "
                       f"there. Stack: {prefix}_3d_data.tif, plot: {prefix}.png")
        self.sig_focus_z.emit(z_best)  # GUI piezo origin -> moves the piezo

    # ------------------------------------------------------------------
    # Objective correction collar calibration (sub-resolution beads)
    # ------------------------------------------------------------------
    collar_settle_s = 0.3  # wait after the collar has reached its target
    collar_tolerance = 2  # collar units: target reached
    collar_move_timeout_s = 60.0  # longest wait for one collar move
    collar_poll_s = 0.1  # position polling interval while the collar turns

    @pyqtSlot(int, int, str)
    def calibrate_collar(self, lo: int, hi: int, detector: str):
        """Find the correction collar position with the brightest beads: a confocal
        z stack (piezo Origin / Range / Step, current galvo field) of sub-resolution
        beads at each collar position, coarse to fine (correction_collar)."""
        if self.devs.daq.busy():
            self.logg.error("Collar calibration: stop the live view first")
            return
        if getattr(self.devs, "dmi", None) is None:
            self.logg.error("Collar calibration: no microscope stand (correction collar motor)")
            return
        if detector == "PMT" and self.ctrl_panel.get_pmt_mode() == "None":
            self.logg.error("Collar calibration: the PMT is not used (Detectors: PMT is None)")
            return
        self._collar_args = (int(lo), int(hi), detector)
        self._start_acquisition("Correction Collar Calibration", self._collar_task, 1, "collar_calibration")

    def _move_collar(self, pos):
        """Move the correction collar and wait until it is there: the stand may
        answer the move command before the collar has finished turning, so the
        position is polled until it reads the target (within collar_tolerance)
        twice in a row, then collar_settle_s more. Raises if the collar does not
        arrive within collar_move_timeout_s (a measurement would be credited to
        the wrong position)."""
        dmi = self.devs.dmi
        pos = int(pos)
        t0 = time.monotonic()
        dmi.mov_corr(pos)
        hits = 0
        while True:
            try:
                dmi.get_corr()
            except Exception as e:  # a partial / late reply: try again
                self.logg.warning(f"Collar position read: {e}")
            cur = int(dmi.current_corr)
            self.sig_corr_pos.emit(cur)
            hits = hits + 1 if abs(cur - pos) <= self.collar_tolerance else 0
            if hits >= 2:
                break
            if time.monotonic() - t0 > self.collar_move_timeout_s:
                raise RuntimeError(f"correction collar did not reach {pos} within {self.collar_move_timeout_s:.0f} s "
                                   f"(at {cur})")
            time.sleep(self.collar_poll_s)
        time.sleep(self.collar_settle_s)
        self.logg.info(f"Collar at {cur} (target {pos}) after {time.monotonic() - t0:.1f} s")

    def _collar_task(self):
        lo, hi, det = self._collar_args
        prefix = os.path.join(self.path, time.strftime("%H%M%S") + "_collar_calibration")
        dmi = self.devs.dmi
        conv = self.trg.piezo_conv_factor
        try:
            if not dmi.wait_for_corr_init(timeout=60):
                raise RuntimeError("the correction collar motor is not initialised")
            lo, hi = sorted((int(lo), int(hi)))
            cmin, cmax = int(dmi.corr_min), int(min(dmi.corr_max, getattr(dmi, "corr_limit", dmi.corr_max)))
            if cmin < cmax and cmin <= int(dmi.current_corr) <= cmax:  # stand limits that make sense
                if hi < cmin or lo > cmax:
                    raise ValueError(f"Corr Range {lo} .. {hi} is outside the collar range {cmin} .. {cmax}")
                lo, hi = max(lo, cmin), min(hi, cmax)
            else:
                limit = int(getattr(dmi, "corr_limit", hi))
                self.logg.warning(f"Collar limits from the stand ({cmin} .. {cmax}) are not usable; "
                                  f"using Corr Range {lo} .. {min(hi, limit)}")
                lo, hi = max(lo, 0), min(hi, limit)
            search = correction_collar.CollarSearch(lo, hi)
            volts, origin_v = self._piezo_stack_planes()
        except Exception as e:
            self.logg.error(f"Collar calibration not started: {e}")
            return
        offsets = volts - volts.mean()  # the z stack, centred on the expected focus at each collar position
        corr0 = int(dmi.current_corr)
        slot = self.CAL_DETECTOR_SLOT[det]
        try:
            self.prepare_point_scan(prefix)
        except Exception as e:
            self.logg.error(f"Collar calibration: error preparing the point scan: {e}")
            self.finish_point_scan_3d()
            return
        x_axis, y_axis, x_name, x_unit, _, _ = self.trg.display_axes
        unit = x_unit if x_unit == "um" else f"{x_unit} (no scan calibration)"
        self.logg.info(f"Collar calibration: collar {lo} .. {hi} (stand limits {dmi.corr_min} .. {dmi.corr_max}, "
                       f"now at {corr0}), {volts.size} planes per stack, {det} image")
        best = None
        k = 0
        try:
            while (pos := search.next_position()) is not None:
                self._move_collar(pos)
                z_pred = search.predict_focus(pos)
                zc = float(volts.mean()) if z_pred is None else z_pred / conv
                planes = np.clip(zc + offsets, 0.0, 10.0)
                data, _ = self.img_stack_iteration(planes)
                stack = data[slot]
                res = correction_collar.analyze_bead_stack(stack, planes * conv, x_axis, y_axis)
                search.report(pos, res)
                tf.imwrite(f"{prefix}_{k:02d}_collar{pos}.tif", stack.astype(np.float32), photometric="minisblack")
                k += 1
                self.logg.info(f"Collar {pos}: {res['n_beads']} beads, peak {res['peak']:.4g}, "
                               f"asymmetry {res['asymmetry']:+.3f}, FWHM lateral {res['fwhm_x_um']:.3f} / "
                               f"{res['fwhm_y_um']:.3f}, axial {res['fwhm_z_um']:.3f} {unit}, "
                               f"focus {res['z_best_um']:.3f} um")
            best = search.best
            hist = search.history
            np.savez(prefix + ".npz", position=[r["position"] for r in hist], round=[r["round"] for r in hist],
                     reference=[r["reference"] for r in hist], peak=[r["peak"] for r in hist],
                     peak_raw=[r["peak_raw"] for r in hist], asymmetry=[r["asymmetry"] for r in hist],
                     fwhm_x=[r["fwhm_x_um"] for r in hist], fwhm_y=[r["fwhm_y_um"] for r in hist],
                     fwhm_z=[r["fwhm_z_um"] for r in hist], z_best_um=[r["z_best_um"] for r in hist],
                     n_beads=[r["n_beads"] for r in hist], best=-1 if best is None else best,
                     collar_start=corr0, detector=det, lateral_unit=unit)
            try:
                correction_collar.plot_collar_search(search, prefix + ".png", f"Correction collar calibration ({det})")
            except Exception as e:
                self.logg.error(f"Collar calibration: plot not written: {e}")
        except Exception as e:
            self.logg.error(f"Collar calibration: {e}")
        finally:
            try:
                if best is not None:
                    self._move_collar(best)
                    z_best = search.predict_focus(best)
                    sym = search.asymmetry_zero()
                    self.logg.info(f"Correction collar: best {best} (brightest beads"
                                   + (f"; axial PSF symmetric at {sym}" if sym is not None else "") + "); focus there "
                                   + (f"{z_best:.2f} um (piezo)" if z_best is not None else "unknown")
                                   + f". Started at {corr0}. Results: {prefix}.png / .npz")
                else:
                    self._move_collar(corr0)
                    self.logg.error(f"Collar calibration: no result (no beads measured); collar back to {corr0}")
            except Exception as e:
                self.logg.error(f"Collar calibration: collar move: {e}")
            try:
                self._move_piezo_and_wait(origin_v)
            except Exception as e:
                self.logg.error(f"Piezo Error returning to the origin: {e}")
            self.finish_point_scan_3d()

    def run_point_scan_3d(self, n: int):
        self._start_acquisition("Point Scanning 3D Acquisition", self.point_scan_3d, n, "point_scan_3d")

    # ------------------------------------------------------------------
    # Labelling measurement
    # ------------------------------------------------------------------
    def _labelling_stop_daq(self):
        self.devs.daq.stop_photon_count()
        self.devs.daq.stop_pmt_read()
        self.devs.daq.stop_triggers()

    def labelling_measurement(self):
        """
        1. quick readout-only RESOLFT frame (``self.lbl.prescan_dwell_s`` per pixel),
        2. detect point sources and locate them in galvo voltages,
        3. park the beam on each point source in turn for the 488 readout TTL
           window while dithering both galvos inside the PSF, recording the
           photon count trace of each one.
        """
        tim = time.strftime("%Y%m%d%H%M%S")
        if self.lbl.detect_slot == 1 and not self.ctrl_panel.pmt_enabled():
            self.logg.error("Labelling measurement: spot detection uses the PMT but the PMT is set to None")
            return
        prefix = self._next_file_prefix(tim)
        readers = self._detector_readers(positions=True)
        readout_laser = 2
        try:
            self.lasers = [readout_laser]
            self.set_lasers(self.lasers)
            self.update_trigger_parameters()
            readout_samples = int(self.trg.digital_ends[readout_laser] - self.trg.digital_starts[readout_laser])
            if readout_samples <= 0:
                raise ValueError("488 readout TTL window is empty")

            # ---- 1. pre-scan -------------------------------------------------
            galvo_bw = float(self.trg.galvo.gs.closed_loop_bandwidth_Hz)
            galvo_tau_s = 1.0 / (2 * np.pi * galvo_bw)  # mirror lags its command with this time constant
            dtr, gtr, dch, gch, pos, gts, pdw = self.trg.generate_labelling_prescan(
                dwell_s=self.lbl.prescan_dwell_s, readout_laser=readout_laser,
                settle_s=self.lbl.prescan_settle_tau * galvo_tau_s)
            gtr = np.atleast_2d(gtr)
            if gtr.shape[0] != 2:
                raise ValueError("Labelling measurement needs both galvo axes scanning")
            self.devs.daq.write_triggers(analog_sequences=gtr, analog_channels=gch,
                                         digital_sequences=dtr, digital_channels=dch,
                                         reader_channels=readers, finite=True)
            nx, ny = self.trg.galvo_scan_pos[0], self.trg.galvo_scan_pos[1]
            self._set_scan_recon(self.rec, gts, pdw)
            self.rec.prepare_point_scan_live_recon()
            self._arm_detectors(self.rec, dtr.shape[-1])
            np.save(prefix + "_labelling_prescan_triggers.npy", np.vstack((gtr, np.atleast_2d(dtr))))
            self._emit_acquisition_live()
        except Exception as e:
            self.logg.error(f"Error preparing labelling pre-scan: {e}")
            self._labelling_finish()
            return
        try:
            self.devs.daq.run_triggers()
            self.devs.daq.wait_for_counts()
            prescan = np.array(self.rec.live_rec).astype(np.float32)
            self._labelling_stop_daq()
            tf.imwrite(prefix + "_labelling_prescan_image.tif", data=prescan,
                       compression='zlib', photometric="minisblack")
        except Exception as e:
            self.logg.error(f"Error running labelling pre-scan: {e}")
            self._labelling_finish()
            return

        # ---- 2. point sources ------------------------------------------------
        try:
            img = prescan[self.lbl.detect_slot]
            spots = self.lbl.find_point_sources(img, sigma=self.lbl.spot_sigma,
                                                min_distance=self.lbl.spot_min_distance,
                                                threshold_sigma=self.lbl.spot_threshold)
            # voltages where the mirror actually was during each pixel's readout
            mirror = self.lbl.galvo_response(gtr, self.trg.sample_rate, galvo_bw)
            rep = self.trg.scan_line_rep
            vmaps = self.lbl.pixel_voltage_maps(mirror, gts[0], ny * rep, nx, pdw[0])
            if vmaps is None:
                raise ValueError("pre-scan gate does not match the image size")
            vmaps = vmaps.reshape(vmaps.shape[0], ny, rep, nx).mean(axis=2)  # mean of the passes, as the image
            for sp in spots:
                sp["volts"] = self.lbl.voltages_at(vmaps, sp["y"], sp["x"])
            self._labelling_save_points(prefix, spots, gch)
            self.logg.info(f"Labelling measurement: {len(spots)} point sources found")
            if not spots:
                self._labelling_finish()
                return
        except Exception as e:
            self.logg.error(f"Error detecting point sources: {e}")
            self._labelling_finish()
            return

        # ---- 3. dithered readout on each point source -----------------------
        try:
            radius = self.lbl.dither_radius_px * float(min(abs(d) for d in self.trg.dot_steps))
            targets = np.array([sp["volts"] for sp in spots])
            tail = 4
            # the mirror follows its command with a first-order lag (closed-loop bandwidth)
            settle = int(np.ceil(self.lbl.dither_settle_tau * galvo_tau_s * self.trg.sample_rate))
            gseq, move_samples, freqs, radii_cmd = self.lbl.build_dither_sequences(
                targets, start=gtr[:, -1], galvo=self.trg.galvo, sample_rate=self.trg.sample_rate,
                readout_samples=readout_samples, radius=radius, freq_hz=self.lbl.dither_freq_hz,
                min_move_samples=self.trg.galvo_step_response_samples, tail_samples=tail,
                settle_samples=settle, bandwidth_hz=galvo_bw if self.lbl.dither_compensate else None)
            ddch = [readout_laser, self.trg.APD_CH]  # readout laser + APD enable
            dseq, gate = self.lbl.build_dither_triggers(len(spots), len(ddch), move_samples, readout_samples, tail)
            self.devs.daq.write_triggers(analog_sequences=gseq, analog_channels=gch,
                                         digital_sequences=dseq, digital_channels=ddch,
                                         reader_channels=readers, finite=True)
            lab_rec = self.lbl_rec
            lab_rec.point_scan_gate_mask = gate
            lab_rec.set_point_scan_params(n_lines=1, n_pixels=len(spots), dwell_samples=readout_samples)
            lab_rec.prepare_point_scan_live_recon()
            self._arm_detectors(lab_rec, dseq.shape[-1])
            np.save(prefix + "_labelling_dither_triggers.npy", np.vstack((gseq, dseq)))
            self._emit_acquisition_live()
            self.logg.info(f"Labelling measurement: {len(spots)} points x "
                           f"{readout_samples / self.trg.sample_rate * 1e3:.3g} ms readout, "
                           f"dither {radius:.4g} V (commanded {', '.join(f'{r:.4g}' for r in radii_cmd)} V) "
                           f"at {', '.join(f'{f:.0f}' for f in freqs)} Hz, "
                           f"{settle / self.trg.sample_rate * 1e3:.2f} ms settling before each readout")
        except Exception as e:
            self.logg.error(f"Error preparing labelling point readout: {e}")
            self._labelling_finish()
            return
        try:
            self.devs.daq.run_triggers()
            self.devs.daq.wait_for_counts()
            traces = np.stack([self.lbl.split_traces(cnt, len(spots), move_samples, readout_samples)
                               for cnt in lab_rec.live_counts], axis=1).astype(np.float32)
            np.savez(prefix + "_labelling_traces.npz",
                     traces=traces,  # (n_points, detector slot [APD, PMT], readout samples)
                     iy=np.array([sp["iy"] for sp in spots]), ix=np.array([sp["ix"] for sp in spots]),
                     y=np.array([sp["y"] for sp in spots]), x=np.array([sp["x"] for sp in spots]),
                     volts=targets, galvo_channels=np.array(gch),
                     pmt_mode=self.ctrl_panel.get_pmt_mode(), detect_slot=self.lbl.detect_slot,
                     sample_rate=self.trg.sample_rate, readout_samples=readout_samples,
                     move_samples=move_samples,  # samples before each readout (move + settle)
                     settle_samples=settle, dither_radius_v=radius, dither_radius_cmd_v=radii_cmd,
                     dither_freq_hz=freqs, galvo_bandwidth_hz=galvo_bw,
                     prescan_dwell_s=self.lbl.prescan_dwell_s, prescan_line_repetition=self.trg.scan_line_rep,
                     prescan_settle_s=self.lbl.prescan_settle_tau * galvo_tau_s,
                     laser_powers=np.array(self.ctrl_panel.get_cobolt_laser_power("all")))
            if self.devs.daq.analog_data is not None:
                np.save(prefix + "_labelling_position_records.npy", self.devs.daq.analog_data)
            self.logg.info("Labelling measurement finished")
        except Exception as e:
            self.logg.error(f"Error running labelling point readout: {e}")
        self._labelling_finish()

    def _labelling_save_points(self, prefix, spots, gch):
        rows = [{"index": i, "iy": sp["iy"], "ix": sp["ix"], "y_subpixel": sp["y"], "x_subpixel": sp["x"],
                 **{f"galvo_ch{c}_V": v for c, v in zip(gch, sp["volts"])}, "peak": sp["peak"]}
                for i, sp in enumerate(spots)]
        cols = ["index", "iy", "ix", "y_subpixel", "x_subpixel"] + [f"galvo_ch{c}_V" for c in gch] + ["peak"]
        pd.DataFrame(rows, columns=cols).to_csv(prefix + "_labelling_points.csv", index=False)

    def _labelling_finish(self):
        try:
            self._labelling_stop_daq()
            self.lasers_off()
            self.reset_galvo_positions()
            self.reset_piezo_positions()
        except Exception as e:
            self.logg.error(f"Error stopping labelling measurement: {e}")

    def run_labelling_measurement(self, n: int):
        self._start_acquisition("Labeling Measurement", self.labelling_measurement, n, "labeling",
                                always_folder=True)

    def prepare_auto_roi(self):
        self.lasers = self.ctrl_panel.get_lasers()
        self.set_lasers(self.lasers)
        self.update_digital_timings()

    def auto_roi(self, vd_mod):
        try:
            galvo_positions, galvo_ranges, dot_steps, offset = self.ctrl_panel.get_galvo_scan_parameters()
            galvo_ranges_l = [2 * galvo_range for galvo_range in galvo_ranges]
            dot_steps_l = [8 * dot_step for dot_step in dot_steps]
            self.trg.line_repetition = self.ctrl_panel.get_line_repetition()
            self.trg.update_galvo_scan_parameters(origins=galvo_positions, ranges=galvo_ranges_l, foci=dot_steps_l,
                                                  offsets=offset)
            axis_origins, axis_lengths, step_sizes = self.ctrl_panel.get_piezo_scan_parameters()
            return_time = self.ctrl_panel.get_piezo_scan_time()
            self.trg.update_piezo_scan_parameters(axis_lengths, step_sizes, axis_origins, return_time)
            self.viewer.set_plots(self.ctrl_panel.get_pmt_mode())
            if vd_mod == "RESOLFT Scan":
                dtr, gtr, dch, gch, pos, gts, pdw = self.trg.generate_resolft_scan_2d(self.lasers)
                self.devs.daq.write_triggers(analog_sequences=gtr, analog_channels=gch,
                                             digital_sequences=dtr, digital_channels=dch,
                                             reader_channels=self._detector_readers(positions=True), finite=True)
                self.viewer.psr_mode = True
                self.viewer.psr_fn = 1
            else:
                raise Exception(f"Invalid video mode {vd_mod} for auto ROI")
            self._set_scan_recon(self.rec, gts, pdw)
            self.rec.prepare_point_scan_live_recon()
            self._arm_detectors(self.rec, dtr.shape[-1])
            self.viewer.photon_pool.reset_buffer(max_len=self.devs.daq.photon_counter_length,
                                                 dt_s=1 / self.devs.daq.sample_rate,
                                                 px=tuple(self.trg.scan_shape))
            if getattr(self.viewer, "psr_worker", None) is None:
                self.viewer.psr_worker = run_threads.PSLiveWorker(self.rec, self.devs.daq.counter_data,
                                                                  self.devs.daq.analog_pmt_data,
                                                                  fps=10, parent=self.viewer)
                self.viewer.psr_worker.psr_ready.connect(self.viewer.photon_pool.new_acquire)
                self.viewer.psr_worker.psr_new.connect(self.viewer.on_psr_frame)
                self.viewer.psr_worker.start()
            self.logg.info(f"Finish preparing auto ROI: {vd_mod}")
            self.devs.daq.run_triggers()
            self.viewer.stream_trace(self.viewer.photon_pool.xt, self.viewer.photon_pool.buf_0,
                                     self.viewer.photon_pool.buf_1)
            self._show_scan_axes()
        except Exception as e:
            self.logg.error(f"Error preparing auto ROI: {e}")
            self.devs.daq.stop_triggers()
            self.lasers_off()
            return

    def finish_auto_roi(self):
        try:
            if getattr(self.viewer, "psr_worker", None) is not None:
                self.viewer.psr_worker.stop()
                self.viewer.psr_worker = None
            self.devs.daq.stop_photon_count()
            self.devs.daq.stop_triggers()
            self.lasers_off()
            self.reset_galvo_positions()
            self.reset_piezo_positions()
            self.logg.info(r"Auto ROI Stopped")
        except Exception as e:
            self.logg.error(f"Error stopping auto roi: {e}")

    @pyqtSlot(str, int, float)
    def set_zernike(self, md: str, iz: int, amp: float, factory=False):
        try:
            if factory:
                self.devs.dfm.set_dm(
                    self.devs.dfm.cmd_add([i * amp for i in self.devs.dfm.z2c[iz]],
                                          self.devs.dfm.dm_cmd[self.devs.dfm.current_cmd]))
            else:
                self.devs.dfm.temp_cmd.append(
                    self.devs.dfm.cmd_add(self.devs.dfm.get_zernike_cmd(iz, amp, md),
                                          self.devs.dfm.dm_cmd[self.devs.dfm.current_cmd]))
                self.devs.dfm.set_dm(self.devs.dfm.temp_cmd[-1])
        except Exception as e:
            self.logg.error(f"DM Error: {e}")

    @pyqtSlot(int)
    def set_dm_current(self, i: int):
        try:
            self.devs.dfm.set_dm(self.devs.dfm.dm_cmd[i])
            self.devs.dfm.current_cmd = i
        except Exception as e:
            self.logg.error(f"DM Error: {e}")

    @pyqtSlot()
    def set_dm_flat(self):
        if int(self.ao_panel.get_cmd_index()) == self.devs.dfm.current_cmd:
            self.devs.dfm.write_flat_cmd(t=time.strftime("%Y_%m_%d_%H_%M"),
                                         cmd=self.devs.dfm.dm_cmd[self.devs.dfm.current_cmd])

    @pyqtSlot()
    def update_dm(self):
        try:
            self.devs.dfm.dm_cmd.append(self.devs.dfm.temp_cmd[-1])
            self.ao_panel.update_cmd_index()
            self.devs.dfm.set_dm(self.devs.dfm.dm_cmd[-1])
        except Exception as e:
            self.logg.error(f"DM Error: {e}")

    @pyqtSlot()
    def load_dm(self):
        pass

    @pyqtSlot()
    def save_dm(self):
        try:
            t = time.strftime("%Y%m%d_%H%M%S_")
            self.devs.dfm.write_cmd(self.path, t, flatfile=False)
            self.logg.info('DM cmd saved')
        except Exception as e:
            self.logg.error(f"DM Error: {e}")

    def prepare_sensorless_iteration(self, md):
        self.lasers = self.ctrl_panel.get_lasers()
        self.set_lasers(self.lasers)
        self.update_trigger_parameters()
        self.sig_set_plots.emit(self.ctrl_panel.get_pmt_mode())
        if md == "RESOLFT Scan":
            dtr, gtr, dch, gch, pos, gts, pdw = self.trg.generate_resolft_scan_2d(self.lasers)
        elif md == "Point Scan":
            dtr, gtr, dch, gch, pos, gts = self.trg.generate_point_scan_2d(self.lasers)
            pdw = 1
        else:
            raise Exception(f"Invalid mode {md}")
        self.devs.daq.write_triggers(analog_sequences=gtr, analog_channels=gch,
                                     digital_sequences=dtr, digital_channels=dch,
                                     reader_channels=self._detector_readers(), finite=True)
        self._set_scan_recon(self.rec, gts, pdw)
        self.rec.prepare_point_scan_live_recon()
        self._arm_detectors(self.rec, dtr.shape[-1])

    def sensorless_iteration(self, dms, src, repetition=1, label=""):
        """One averaged image (mean of ``repetition`` scans) per DM command.

        The repetitions go through all commands in turn, forwards then backwards,
        instead of repeating each command on its own: bleaching and drift then
        affect every command about equally and do not pull the fitted peak."""
        sums = [None] * len(dms)
        for rep in range(repetition):
            if repetition > 1 and label:
                self.sig_task_text.emit(f"{label}, repetition {rep + 1} / {repetition}")
            order = range(len(dms)) if rep % 2 == 0 else reversed(range(len(dms)))
            for i in order:
                self.devs.dfm.set_dm(dms[i])
                time.sleep(0.016)
                self.one_scan()
                img = np.array(self.rec.live_rec[src], dtype=np.float64)
                sums[i] = img if sums[i] is None else sums[i] + img
        return [(im / repetition).astype(np.float32) for im in sums]

    def _averaged_scan(self, src, repetition=1):
        """Mean image of ``repetition`` scans with the present DM command."""
        total = 0.0
        for _ in range(repetition):
            self.one_scan()
            total = total + np.array(self.rec.live_rec[src], dtype=np.float64)
        return (total / repetition).astype(np.float32)

    def one_scan(self):
        self.rec.prepare_point_scan_live_recon()
        self.devs.daq.run_triggers()
        self.devs.daq.wait_for_counts()
        self.devs.daq.pause_photon_count()
        self.devs.daq.stop_triggers(_close=False)

    def _sensorless_settings(self):
        """Read the sensorless AO settings from the panels (call on the GUI thread)."""
        src, mf, err = self.ao_panel.get_sensorless_parameters()
        return {"mth": self.ctrl_panel.get_live_mode(), "src": src, "mf": mf, "err": err,
                "iteration": self.ao_panel.get_sensorless_iteration(),
                "repetition": self.ao_panel.get_sensorless_repetition(),
                "md": self.ao_panel.get_img_wfs_method(),
                "pmt_enabled": self.ctrl_panel.pmt_enabled()}

    def sensorless_iterations(self, settings=None):
        settings = settings or self._sensorless_settings()
        try:
            mth = settings["mth"]
            src, mf, err = settings["src"], settings["mf"], settings["err"]
            if src == 0:
                im = 'APD_'
            elif src == 1:
                if not settings["pmt_enabled"]:
                    raise Exception("Sensorless image source is PMT but the PMT is set to None")
                im = 'PMT_'
            else:
                raise Exception(f"Invalid image source for sensorless iteration: {src}")
            name = time.strftime("%Y%m%d_%H%M%S_") + self.devs.dfm.dm_serial + '_ao_iterations_' + im + mf
            new_folder = os.path.join(self.path, name)
            os.makedirs(new_folder, exist_ok=True)
            self.logg.info(f'Directory {new_folder} has been created successfully.')
        except Exception as e:
            self.logg.error(f'Sensorless AO setup error: {e}')
            return
        try:
            self.prepare_sensorless_iteration(mth)
        except Exception as e:
            self.logg.error(f"Prepare sensorless iteration Error: {e}")
            self.stop_video()  # lasers off, DAQ tasks released
            return
        try:
            mode_start, mode_stop, amp_start, amp_step, amp_step_number = settings["iteration"]
            md = settings["md"]
            reps = max(int(settings.get("repetition", 1)), 1)
            amprange = [amp_start + step_number * amp_step for step_number in range(amp_step_number)]
            results = [('Mode', 'Amp', 'Metric')]
            za = []
            mv = []
            zp = [0] * self.devs.dfm.n_zernike
            cmd = self.devs.dfm.dm_cmd[self.devs.dfm.current_cmd]
            self.logg.info(f"Sensorless AO iterations start ({reps} image(s) averaged per mode and amplitude)")
            self.devs.dfm.set_dm(cmd)
            time.sleep(0.016)
            if err:
                images = []
                for i in range(8):
                    self.one_scan()
                    img = np.array(self.rec.live_rec[src])
                    images.append(img)
                if mf == "Max(Intensity)":
                    mts = [img.max() for img in images]
                if mf == "Sum(Intensity)":
                    mts = [img.sum() for img in images]
                if mf == "GaussPeak(Intensity)":
                    mts = [ipr.gauss_metric(img, s=False) for img in images]
                if mf == "GaussSum(Intensity)":
                    mts = [ipr.gauss_metric(img, s=True) for img in images]
                # spread of single images; an average of n images varies sqrt(n) less
                std = np.std(mts) / np.sqrt(reps)
                fn = new_folder + r"\original.tiff"
                tf.imwrite(str(fn), np.asarray(images))
            else:
                fn = new_folder + r"\original.tiff"
                tf.imwrite(str(fn), self._averaged_scan(src, reps))
            for mode in range(mode_start, mode_stop + 1):
                self.sig_task_text.emit(f"Zernike mode #{mode}")
                labels = ["zm%0.2d_amp%.4f" % (mode, amp) + (f"_avg{reps}" if reps > 1 else "") for amp in amprange]
                cmds = [self.devs.dfm.cmd_add(self.devs.dfm.get_zernike_cmd(mode, amp, method=md), cmd) for amp in
                        amprange]
                images = self.sensorless_iteration(cmds, src, reps, label=f"Zernike mode #{mode}")
                if mf == "Max(Intensity)":
                    mts = [img.max() for img in images]
                if mf == "Sum(Intensity)":
                    mts = [img.sum() for img in images]
                if mf == "GaussPeak(Intensity)":
                    mts = [ipr.gauss_metric(img, s=False) for img in images]
                if mf == "GaussSum(Intensity)":
                    mts = [ipr.gauss_metric(img, s=True) for img in images]
                self.logg.info(f"zernike mode #{mode}, ({amprange}), ({mts})")
                if any(not isinstance(x, (int, float, np.integer, np.floating)) for x in mts):
                    self.logg.error(f"Invalid metric computation: {mts}")
                    continue
                self.sig_plt.emit(amprange, mts)
                if err:
                    mts_err = [std] * len(mts)
                    pm = ipr.peak_find(amprange, mts, mts_err)
                else:
                    pm = ipr.peak_find(amprange, mts)
                if isinstance(pm, str):
                    self.logg.error(f"zernike mode #{mode} " + pm)
                else:
                    zp[mode] = pm
                    cmd = self.devs.dfm.cmd_add(self.devs.dfm.get_zernike_cmd(mode, pm, method=md), cmd)
                    self.devs.dfm.set_dm(cmd)
                    self.logg.info("set mode %d at value of %.4f" % (mode, pm))
                for amp, mt in zip(amprange, mts):
                    results.append((mode, amp, mt))
                za.extend(amprange)
                mv.extend(mts)
                fn = os.path.join(str(new_folder), f"zernike mode #{mode}.tiff")
                with tf.TiffWriter(fn) as tif:
                    for img, label in zip(images, labels):
                        tif.write(img, description=label)
            self.devs.dfm.set_dm(cmd)
            time.sleep(0.016)
            fn = new_folder + r"\final.tiff"
            tf.imwrite(str(fn), self._averaged_scan(src, reps))
            self.devs.dfm.dm_cmd.append(cmd)
            i = len(self.devs.dfm.dm_cmd) - 1
            self.devs.dfm.current_cmd = i
            self.sig_dm_cmd_added.emit(i)
            self.devs.dfm.write_cmd(new_folder, '_')
            self.devs.dfm.save_sensorless_results(os.path.join(str(new_folder), 'results.xlsx'), za, mv, zp)
        except Exception as e:
            self.stop_video()
            self.logg.error(f"Sensorless AO Error: {e}")
            return
        self.stop_video()

    @pyqtSlot()
    def run_sensorless_iteration(self):
        settings = self._sensorless_settings()
        self.vw.get_dialog(txt="Sensorless Iteration")
        self.run_task(task=lambda: self.sensorless_iterations(settings))
