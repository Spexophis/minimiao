# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import os
import sys
import threading
import time

import numpy as np
import pandas as pd
import tifffile as tf
from PyQt6.QtCore import QObject, pyqtSlot, Qt, pyqtSignal, QTimer


try:
    from . import run_threads, logger
except ImportError as e:
    from minimiao import run_threads, logger

try:
    from .utilities import image_processor as ipr
except ImportError as e:
    from minimiao.utilities import image_processor as ipr

try:
    from .utilities import bead_analyzer as ba
except ImportError as e:
    from minimiao.utilities import bead_analyzer as ba


LIVE_BUFFER_SIZE = 128  # frames


class CommandExecutor(QObject):
    acq_finish = pyqtSignal()
    svd = pyqtSignal(str)
    sig_plt = pyqtSignal(list, list)
    sig_auto_focus = pyqtSignal(float)

    def __init__(self, dev, cwd, cmp, path, logg=None):
        super().__init__()
        self.devs = dev
        self.vw = cwd
        self.ctrl_panel = self.vw.ctrl_panel
        self.viewer = self.vw.viewer
        self.ao_panel = self.vw.ao_panel
        self.trg = cmp.trg
        self.path = path
        self.logg = logg or logger.setup_logging()
        self._set_signal_executions()
        self._initial_setup()
        self.ctrl_panel.set_available_cameras(list(self.devs.cameras))
        self.viewer.show_single_camera(list(self.devs.cameras))
        self.active_cams = {}  # channel -> camera of the current run, see select_cameras()
        self.img_channel = None
        self.lasers = []
        self.slm_seq = ""
        self.task_worker = None
        self._sim_thread = None
        self._sim_stop = threading.Event()

    def _set_signal_executions(self):
        # EMCCD
        self.ctrl_panel.Signal_check_emccd_temperature.connect(self.check_emdccd_temperature)
        self.ctrl_panel.Signal_switch_emccd_cooler.connect(self.switch_emdccd_cooler)
        # MCL Mad Deck
        self.ctrl_panel.Signal_deck_read_position.connect(self.deck_read_position)
        self.ctrl_panel.Signal_deck_zero_position.connect(self.deck_zero_position)
        self.ctrl_panel.Signal_deck_move_single_step.connect(self.move_deck_single_step)
        self.ctrl_panel.Signal_deck_move_continuous.connect(self.move_deck_continuous)
        # MCL Piezo
        self.ctrl_panel.Signal_piezo_move_usb.connect(self.set_piezo_positions_usb)
        self.ctrl_panel.Signal_piezo_move.connect(self.set_piezo_positions)
        self.ctrl_panel.Signal_focus_finding.connect(self.run_focus_finding)
        self.sig_auto_focus.connect(self.ctrl_panel.QDoubleSpinBox_stage_z_usb.setValue)
        # self.ctrl_panel.Signal_focus_locking.connect(self.run_focus_locking)
        # ScannerMax Galvo
        self.ctrl_panel.Signal_galvo_positions.connect(self.set_galvo_positions)
        # Cobolt Lasers
        self.ctrl_panel.Signal_set_laser.connect(self.set_laser)
        # phase
        self.ctrl_panel.Signal_phase_retard.connect(self.set_retard_phase)
        # DAQ
        self.ctrl_panel.Signal_daq_reset.connect(self.reset_daq_channels)
        self.ctrl_panel.Signal_daq_update.connect(self.update_daq_sample_rate)
        self.ctrl_panel.Signal_plot_trigger.connect(self.plot_trigger)
        # Acquisition
        self.ctrl_panel.Signal_video.connect(self.video)
        self.ctrl_panel.Signal_fft.connect(self.fft)
        self.ctrl_panel.Signal_plot_profile.connect(self.profile_plot)
        self.ctrl_panel.Signal_add_profile.connect(self.plot_add)
        self.ctrl_panel.Signal_data_acquire.connect(self.acquisition)
        self.ctrl_panel.Signal_dpc.connect(self.dpc)
        self.ctrl_panel.Signal_dpc_acquire.connect(self.dpc_acquisition)
        self.svd.connect(self.save_data)
        self.sig_plt.connect(self.viewer.plot_trace)
        self.ctrl_panel.Signal_resolft_calibration.connect(self.run_resolft_calibration)
        self.ctrl_panel.Signal_rsfps_unmixing.connect(self.run_rsfps_unmixing)
        # DM
        self.ao_panel.Signal_set_zernike.connect(self.set_zernike)
        self.ao_panel.Signal_set_dm.connect(self.set_dm_current)
        self.ao_panel.Signal_set_dm_flat.connect(self.set_dm_flat)
        self.ao_panel.Signal_update_cmd.connect(self.update_dm)
        self.ao_panel.Signal_save_dm.connect(self.save_dm)
        # AO
        self.ao_panel.Signal_sensorlessAO.connect(self.run_sensorless_iteration)
        self.ao_panel.Signal_system_flat.connect(self.run_system_flat)

    def _initial_setup(self):
        try:
            self.update_daq_sample_rate(self.ctrl_panel.QSpinBox_daq_sample_rate.value())
        except Exception as e:
            self.logg.error(f"Initial setup Error: {e}")
        try:
            self._update_deck_display()
        except Exception as e:
            self.logg.error(f"Initial setup Error: {e}")
        try:
            self.reset_piezo_positions()
        except Exception as e:
            self.logg.error(f"Initial setup Error: {e}")
        try:
            for key in self.devs.slm.ord_dict.keys():
                self.ctrl_panel.QComboBox_slm_sequence.addItem(key)
        except Exception as e:
            self.logg.error(f"Initial setup Error: {e}")
        try:
            self.ao_panel.update_dm_display(self.devs.dfm.dpp_cmd[self.devs.dfm.current_cmd])
        except Exception as e:
            self.logg.error(f"Initial setup Error: {e}")
        try:
            self.devs.retard.set_fast_switching(0, False)
            self.devs.retard.set_fast_switching(1, False)
            self.devs.retard.set_output_mode(0, "v1")
            self.devs.retard.set_output_mode(1, "v1")
            time.sleep(0.2)
            self.devs.retard.set_analog_in(0, True)
            self.devs.retard.set_analog_in(1, True)
            time.sleep(0.2)
            self.devs.retard.set_output(0, True)
            self.devs.retard.set_output(1, True)
            time.sleep(0.2)
            self.devs.daq.set_retarder_phase([0., 0.])
        except Exception as e:
            self.logg.error(f"Initial setup Error: {e}")
        self.logg.info("Finish setting up controllers")

    @pyqtSlot()
    def check_emdccd_temperature(self):
        try:
            cam = self.devs.cameras["green"]  # temperature and cooler controls are the Revealer's
            cam.get_temperature()
            self.ctrl_panel.display_emccd_temperature(cam.temperature)
        except Exception as e:
            self.logg.error(f"Revealer Camera Error: {e!r}")

    @pyqtSlot(bool)
    def switch_emdccd_cooler(self, sw: bool):
        if sw:
            self.switch_emdccd_cooler_on()
        else:
            self.switch_emdccd_cooler_off()

    def switch_emdccd_cooler_on(self):
        try:
            self.devs.cameras["green"].cooler_on()
        except Exception as e:
            self.logg.error(f"Revealer Camera Error: {e!r}")

    def switch_emdccd_cooler_off(self):
        try:
            self.devs.cameras["green"].cooler_off()
        except Exception as e:
            self.logg.error(f"Revealer Camera Error: {e!r}")

    @pyqtSlot()
    def deck_read_position(self):
        self.ctrl_panel.display_deck_position(self.devs.deck.position)

    @pyqtSlot()
    def deck_zero_position(self):
        self.devs.deck.position = 0
        self.ctrl_panel.display_deck_position(self.devs.deck.position)

    @pyqtSlot(bool)
    def move_deck_single_step(self, direction: bool):
        if direction:
            self.move_deck_up()
        else:
            self.move_deck_down()

    def move_deck_up(self):
        try:
            _moving = self.devs.deck.is_moving()
            if _moving:
                self.logg.info("MadDeck is moving")
            else:
                self.devs.deck.move_relative(axis=3, distance=self.devs.deck.step_distance, velocity=self.devs.deck.velocity_min)
                QTimer.singleShot(200, lambda: self._update_deck_display())
        except Exception as e:
            self.logg.error(f"MadDeck Error: {e}")

    def move_deck_down(self):
        try:
            _moving = self.devs.deck.is_moving()
            if _moving:
                self.logg.info("MadDeck is moving")
            else:
                self.devs.deck.move_relative(axis=3, distance=-self.devs.deck.step_distance, velocity=self.devs.deck.velocity_min)
                QTimer.singleShot(200, lambda: self._update_deck_display())
        except Exception as e:
            self.logg.error(f"MadDeck Error: {e}")

    @pyqtSlot(bool, int, float)
    def move_deck_continuous(self, moving: bool, direction: int, velocity: float):
        if moving:
            self.devs.deck.move_deck(direction, velocity)
        else:
            self.devs.deck.stop_deck()
            QTimer.singleShot(200, lambda: self._update_deck_display())

    def _update_deck_display(self):
        self.ctrl_panel.display_deck_position(self.devs.deck.position)

    def reset_piezo_positions(self):
        pos_x, pos_y, pos_z = self.ctrl_panel.get_piezo_positions()
        self.set_piezo_position_x(pos_x[0], port="software")
        self.set_piezo_position_y(pos_y[0], port="software")
        self.set_piezo_position_z(pos_z[0], port="software")
        self.set_piezo_position_x(pos_x[1], port="analog")
        self.set_piezo_position_y(pos_y[1], port="analog")
        self.set_piezo_position_z(pos_z[1], port="analog")
        self.ctrl_panel.display_piezo_position_x(self.devs.piezo.read_position(0))
        self.ctrl_panel.display_piezo_position_y(self.devs.piezo.read_position(1))
        self.ctrl_panel.display_piezo_position_z(self.devs.piezo.read_position(2))

    @pyqtSlot(str, float, float, float)
    def set_piezo_positions_usb(self, axis: str, value_x: float, value_y: float, value_z: float):
        if axis == "x":
            self.set_piezo_position_x(value_x, port="software")
        if axis == "y":
            self.set_piezo_position_y(value_y, port="software")
        if axis == "z":
            self.set_piezo_position_z(value_z, port="software")

    @pyqtSlot(str, float, float, float)
    def set_piezo_positions(self, axis: str, value_x: float, value_y: float, value_z: float):
        if axis == "x":
            self.set_piezo_position_x(value_x, port="analog")
        if axis == "y":
            self.set_piezo_position_y(value_y, port="analog")
        if axis == "z":
            self.set_piezo_position_z(value_z, port="analog")

    def set_piezo_position_x(self, pos_x, port="analog"):
        try:
            if port == "software":
                self.devs.piezo.move_position(0, pos_x)
                QTimer.singleShot(100, lambda: self._update_piezo_display_x())
            else:
                self.devs.daq.set_piezo_position([pos_x / 10.], [0])
                QTimer.singleShot(100, lambda: self._update_piezo_display_x())
        except Exception as e:
            self.logg.error(f"MCL Piezo {port} Error: {e}")

    def _update_piezo_display_x(self):
        try:
            position = self.devs.piezo.read_position(0)
            self.ctrl_panel.display_piezo_position_x(position)
        except Exception as e:
            self.logg.error(f"MCL Piezo Read Error: {e}")

    def set_piezo_position_y(self, pos_y, port="analog"):
        try:
            if port == "software":
                self.devs.piezo.move_position(1, pos_y)
                QTimer.singleShot(100, lambda: self._update_piezo_display_y())
            else:
                self.devs.daq.set_piezo_position([pos_y / 10.], [1])
                QTimer.singleShot(100, lambda: self._update_piezo_display_y())
        except Exception as e:
            self.logg.error(f"MCL Piezo Error: {e}")

    def _update_piezo_display_y(self):
        try:
            position = self.devs.piezo.read_position(1)
            self.ctrl_panel.display_piezo_position_y(position)
        except Exception as e:
            self.logg.error(f"MCL Piezo Read Error: {e}")

    def set_piezo_position_z(self, pos_z, port="analog"):
        try:
            if port == "software":
                self.devs.piezo.move_position(2, pos_z)
                QTimer.singleShot(100, lambda: self._update_piezo_display_z())
            else:
                self.devs.daq.set_piezo_position([pos_z / 10.], [2])
                QTimer.singleShot(100, lambda: self._update_piezo_display_z())
        except Exception as e:
            self.logg.error(f"MCL Piezo Error: {e}")

    def _update_piezo_display_z(self):
        try:
            position = self.devs.piezo.read_position(2)
            self.ctrl_panel.display_piezo_position_z(position)
        except Exception as e:
            self.logg.error(f"MCL Piezo Read Error: {e}")

    def update_piezo_scanning(self):
        axis_lengths, step_sizes = self.ctrl_panel.get_piezo_scan_parameters()
        pos_x, pos_y, pos_z = self.ctrl_panel.get_piezo_positions()
        positions = [pos_x[1], pos_y[1], pos_z[1]]
        return_time, line_time = self.ctrl_panel.get_piezo_scan_time()
        self.trg.update_piezo_scan_parameters(axis_lengths, step_sizes, positions, return_time, line_time)

    def update_galvo_scanning(self):
        origins, ranges, steps = self.ctrl_panel.get_galvo_scans()
        ramp, step_response, return_time = self.ctrl_panel.get_galvo_scan_parameters()
        self.trg.update_galvo_scan_parameters(origins=origins, ranges=ranges, steps=steps,
                                              returns=(ramp, return_time, step_response))

    @pyqtSlot(float, float)
    def set_galvo_positions(self, value_x: float, value_y: float):
        try:
            self.devs.daq.set_galvo_position([value_x, value_y])
        except Exception as e:
            self.logg.error(f"Galvo Error: {e}")

    @pyqtSlot(list, bool, float)
    def set_laser(self, laser: list, sw: bool, pw: float):
        if sw:
            try:
                self.devs.laser.set_constant_power(laser, [pw])
                self.devs.laser.laser_on(laser)
            except Exception as e:
                self.logg.error(f"Cobolt Laser Error: {e}")
        else:
            try:
                self.devs.laser.laser_off(laser)
            except Exception as e:
                self.logg.error(f"Cobolt Laser Error: {e}")

    def set_lasers(self, lasers):
        pw_405 = self.ctrl_panel.get_cobolt_laser_power("405")
        try:
            self.devs.laser.set_modulation_mode(["405"], pw_405)
        except Exception as e:
            self.logg.error(f"Cobolt Laser Error: {e}")
        pw_488_0 = self.ctrl_panel.get_cobolt_laser_power("488_0")
        try:
            self.devs.laser.set_modulation_mode(["488_0"], pw_488_0)
        except Exception as e:
            self.logg.error(f"Cobolt Laser Error: {e}")
        pw_488_1 = self.ctrl_panel.get_cobolt_laser_power("488_1")
        try:
            self.devs.laser.set_modulation_mode(["488_1"], pw_488_1)
        except Exception as e:
            self.logg.error(f"Cobolt Laser Error: {e}")

    def lasers_off(self):
        try:
            self.devs.laser.laser_off("all")
        except Exception as e:
            self.logg.error(f"Cobolt Laser Error: {e}")

    @pyqtSlot(float, float)
    def set_retard_phase(self, v1: float, v2: float):
        self.devs.daq.set_retarder_phase([v1, v2], [2, 3])

    def select_cameras(self, channels):
        """Set the cameras the next run uses; the first channel is the one single-camera tasks work with."""
        if not channels:
            raise RuntimeError("No imaging camera is loaded")
        missing = [ch for ch in channels if ch not in self.devs.cameras]
        if missing:
            raise RuntimeError(f"Camera not available: {', '.join(missing)}")
        self.active_cams = {ch: self.devs.cameras[ch] for ch in channels}
        self.img_channel = channels[0]
        self.devs.img_cam = self.active_cams[self.img_channel]

    def set_camera_roi(self):
        rois = {"green": self.ctrl_panel.get_emccd_roi, "red": self.ctrl_panel.get_scmos_roi}
        for ch, cam in self.active_cams.items():
            try:
                x, y, nx, ny, bn = rois[ch]()
                cam.pixels_x, cam.pixels_y = nx, ny
                cam.start_h, cam.end_h = x, x + nx - 1
                cam.start_v, cam.end_v = y, y + ny - 1
            except Exception as e:
                self.logg.error(f"Camera Error ({ch}): {e}")

    def set_camera_timing(self, exposure, **kwargs):
        """All active cameras get the same exposure; the trigger cycle has to fit the slowest of them."""
        cams = self.active_cams.values()
        for cam in cams:
            cam.t_exposure = exposure
        self.trg.update_camera_parameters(initial_time=max(cam.t_clean for cam in cams),
                                          exposure_time=exposure,
                                          standby_time=max(cam.t_readout for cam in cams),
                                          frame_rate=min(cam.fps for cam in cams), **kwargs)

    @pyqtSlot(int)
    def update_daq_sample_rate(self, sr: int):
        self.devs.daq.sample_rate = sr * 1000
        self.trg.update_sampling_rate(sr * 1000)

    @pyqtSlot()
    def reset_daq_channels(self):
        self.devs.daq.stop_triggers()

    def update_digital_triggers(self):
        digital_starts, digital_ends = self.ctrl_panel.get_digital_parameters()
        self.trg.update_digital_parameters(digital_starts, digital_ends)

    def update_trigger_parameters(self):
        """Ensure that the camera acquisition is fully set up before executing this function."""
        try:
            self.update_digital_triggers()
            self.update_piezo_scanning()
            self.update_galvo_scanning()
            self.logg.info(f"Trigger Updated")
        except Exception as e:
            self.logg.error(f"Trigger Error: {e}")

    def prepare_camera(self):
        for cam in self.active_cams.values():
            cam.buffer_size = LIVE_BUFFER_SIZE  # an acquisition leaves its own (small) size behind
            cam.set_roi()
            cam.set_exposure_time()
            shortest = getattr(cam, "t_min_interval", 0)
            if self.trg.cycle_time < shortest:
                self.logg.error(f"{type(cam).__name__} needs {shortest * 1e3:.2f} ms between triggers, the cycle has "
                                f"{self.trg.cycle_time * 1e3:.2f} ms: it will miss frames, increase Transfer")
        self.viewer.switch_camera({ch: (cam.pixels_y, cam.pixels_x) for ch, cam in self.active_cams.items()})

    def start_cameras_live(self):
        for ch, cam in self.active_cams.items():
            if cam.start_live() is False:
                raise RuntimeError(f"{ch} camera did not start")
            cam.data.on_update(self.viewer.camera_callback(ch))

    def start_cameras_acquisition(self, n, fd, fn):
        for ch, cam in self.active_cams.items():
            # both cameras save into the same folder, the channel keeps their file names apart
            if cam.start_data_acquisition(n=n, fd=fd, fn=f"{fn}_{ch}") is False:
                raise RuntimeError(f"{ch} camera did not start")
            cam.data.on_update(self.viewer.camera_callback(ch))

    def running_cameras(self):
        """Every camera that was started, also one that is not in the current selection any more."""
        return {ch: cam for ch, cam in self.devs.cameras.items() if cam.acq_thread is not None}

    def stop_cameras(self, acquisition=False):
        cams = self.running_cameras()
        for ch, cam in cams.items():
            self._safely(cam.stop_data_acquisition if acquisition else cam.stop_live)
        if acquisition:  # the cameras are triggered separately, so the numbers may differ
            self.logg.info(f"Frames received: { {ch: cam._frames_read for ch, cam in cams.items()} }")

    def _safely(self, *steps):
        """Run every step even if one fails: an error in the DAQ or a camera must not leave the lasers on."""
        for step in steps:
            try:
                step()
            except Exception as e:
                self.logg.error(f"Error in {getattr(step, '__qualname__', step)}: {e}")

    def prepare_video(self, vd_mod):
        self.select_cameras(self.ctrl_panel.get_imaging_cameras())
        self.update_trigger_parameters()
        self.lasers = self.ctrl_panel.get_lasers()
        self.set_lasers(self.lasers)
        self.slm_seq = self.ctrl_panel.get_slm_sequence()
        slm_total, slm_end, slm_on = self.devs.slm.select_order(self.devs.slm.ord_dict[self.slm_seq])
        self.trg.update_slm_parameters(total_time=slm_total, on_time=slm_on, end_time=slm_end)
        ang, phs, rot = self.ctrl_panel.get_sim_parameters()
        self.set_camera_roi()
        interval_t, transfer_t = self.ctrl_panel.get_camera_times()
        self.set_camera_timing(slm_on + 5e-6, interval_time=interval_t, transfer_time=transfer_t)
        if vd_mod == "Widefield":
            dtr, chs, atr, ach = self.trg.generate_digital_triggers(self.lasers, 0)
        elif vd_mod == "SIM":
            dtr, chs, atr, ach = self.trg.generate_sim_triggers(1, phs, False)
        elif vd_mod == "NLSIM":
            if "2msoff" in self.slm_seq:
                dtr, chs, atr, ach = self.trg.generate_nlsim_triggers(1, phs, 0, False)
            elif "10msoff" in self.slm_seq:
                dtr, chs, atr, ach = self.trg.generate_nlsim_triggers(1, phs, 1, False)
            elif "20msoff" in self.slm_seq:
                dtr, chs, atr, ach = self.trg.generate_nlsim_triggers(1, phs, 2, False)
            elif "1msoff" in self.slm_seq:
                dtr, chs, atr, ach = self.trg.generate_nlsim_triggers(1, phs, 3, False)
            else:
                raise Exception(f"Invalid SLM sequence: {self.slm_seq}")
        else:
            raise Exception(f"Invalid Live Mode")
        self.prepare_camera()
        self.ctrl_panel.display_emccd_timings(exposure_time=self.trg.exposure_time, kinetic_time=self.trg.cycle_time)
        self.devs.daq.write_triggers(digital_sequences_dev1=dtr, digital_channels_dev1=chs,
                                     analog_sequences_dev1=atr, analog_channels_dev1=ach,
                                     finite=False, trg=False)
        self.viewer.plot_trace(dtr[0])
        for i in range(dtr.shape[0] - 1):
            self.viewer.plot_trace(dtr[i + 1] + i * 1.1 + 1.1, overlay=True)

    @pyqtSlot(bool, str)
    def video(self, sw: bool, md: str):
        if sw:
            try:
                self.prepare_video(md)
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
            self.devs.slm.activate()
            self.start_cameras_live()
            time.sleep(2.0)
            self.devs.daq.run_triggers()
            self.logg.info("Live Video Started")
        except Exception as e:
            self.logg.error(f"Error starting imaging video: {e}")
            self.stop_video()
            return

    def stop_video(self):
        self._safely(lambda: self.devs.daq.stop_triggers(),
                     self.lasers_off,
                     lambda: time.sleep(0.04),
                     self.stop_cameras,
                     lambda: self.devs.slm.deactivate(),
                     self.reset_piezo_positions)
        self.logg.info(r"Live Video Stopped")

    @pyqtSlot(bool)
    def fft(self, on: bool):
        if on:
            if getattr(self.viewer, "fft_worker", None) is None:
                self.viewer.fft_worker = run_threads.FFTWorker(fps=10)
                self.viewer.fft_worker.fft_ready.connect(self.viewer.on_fft_frame, Qt.ConnectionType.QueuedConnection)
                self.viewer.fft_worker.start()
            self.viewer.fft_mode = True
        else:
            self.viewer.fft_mode = False
            if getattr(self.viewer, "fft_worker", None) is not None:
                self.viewer.fft_worker.stop()
                self.viewer.fft_worker = None

    def _plot_profiles(self, overlay):
        try:
            ax = self.ctrl_panel.get_profile_axis()
            for frame, color in self.viewer.displayed_frames():
                self.viewer.plot_trace(ipr.get_profile(frame, ax, norm=True), overlay=overlay, color=color)
                overlay = True
        except Exception as e:
            self.logg.error(f"Error plotting profile: {e}")

    @pyqtSlot()
    def profile_plot(self):
        self._plot_profiles(overlay=False)

    @pyqtSlot()
    def plot_add(self):
        self._plot_profiles(overlay=True)

    @pyqtSlot()
    def plot_trigger(self):
        try:
            self.slm_seq = self.ctrl_panel.get_slm_sequence()
            _, _, _ = self.devs.slm.select_order(self.devs.slm.ord_dict[self.slm_seq])
            self.update_trigger_parameters()
            dtr, dch, atr, ach = self.trg.generate_digital_triggers(self.lasers, 0, self.slm_seq)
            self.viewer.plot_trace(dtr[0])
            for i in range(dtr.shape[0] - 1):
                self.viewer.plot(dtr[i + 1] + i + 1)
        except Exception as e:
            self.logg.error(f"Error plotting digital triggers: {e}")

    @pyqtSlot(list, list)
    def plot_(self, x, d):
        try:
            self.viewer.plot_update(data=d, x=x)
        except Exception as e:
            self.logg.error(f"Error plotting profile: {e}")

    @pyqtSlot(bool)
    def dpc(self, on: bool):
        if on:
            try:
                self.prepare_dpc()
            except Exception as e:
                self.logg.error(f"Error preparing DPC: {e}")
                return
            self.start_dpc()
        else:
            self.stop_dpc()

    def setup_dpc_camera(self):
        x, y, nx, ny, bn = self.ctrl_panel.get_cmos_roi()
        self.devs.dpc_cam.bin_h, self.devs.dpc_cam.bin_v = bn, bn
        self.devs.dpc_cam.start_h, self.devs.dpc_cam.end_h = x, x + nx - 1
        self.devs.dpc_cam.start_v, self.devs.dpc_cam.end_v = y, y + ny - 1
        self.devs.dpc_cam.t_exposure, t_readout = self.ctrl_panel.get_cmos_exposure()
        return t_readout

    def write_dpc_illumination(self, t_readout):
        dpc_seqs = self.devs.led.dpc_sequences(1, 255, self.devs.dpc_cam.t_exposure, t_readout)
        self.devs.daq.write_triggers(digital_sequences_dev2=dpc_seqs, finite=False)

    def start_dpc_worker(self):
        if getattr(self.viewer, "dpc_worker", None) is None:
            self.viewer.dpc_worker = run_threads.DPCWorker(fps=10)
            self.viewer.dpc_worker.dpc_ready.connect(self.viewer.on_dpc_frame, Qt.ConnectionType.QueuedConnection)
            self.viewer.dpc_worker.start()
        self.devs.dpc_cam.data.on_update(self.viewer.dpc_worker.push_frame)

    def stop_dpc_worker(self):
        w = getattr(self.viewer, "dpc_worker", None)
        if w is not None:
            if self.devs.dpc_cam.data is not None:
                self.devs.dpc_cam.data.on_update(None)
            if not w.stop():
                self.logg.error("DPC display worker did not stop in time")
                w.finished.connect(w.deleteLater)
                self._stopping_dpc_worker = w
            self.viewer.dpc_worker = None

    def prepare_dpc(self):
        t_readout = self.setup_dpc_camera()
        self.devs.dpc_cam.prepare_live()
        self.write_dpc_illumination(t_readout)

    def start_dpc(self):
        try:
            self.start_dpc_worker()
            self.devs.dpc_cam.start_live()
            self.devs.daq.run_triggers()
            self.logg.info("DPC live started")
        except Exception as e:
            self.logg.error(f"Error starting DPC: {e}")
            self.stop_dpc()

    def dpc_off(self):
        dpc_seqs = self.devs.led.led_ring()
        self.devs.daq.write_triggers(digital_sequences_dev2=dpc_seqs, digital_channels_dev2=[0], finite=True)
        self.devs.daq.run_triggers()
        time.sleep(0.1)
        self.devs.daq.stop_triggers()

    def stop_dpc(self):
        try:
            self.devs.daq.stop_triggers()
            self.dpc_off()
            self.devs.dpc_cam.stop_live()
            self.stop_dpc_worker()
            self.logg.info("DPC live stopped")
        except Exception as e:
            self.logg.error(f"Error stopping DPC: {e}")

    @pyqtSlot(bool, int)
    def dpc_acquisition(self, sw: bool, acq_num: int):
        if sw:
            fn = self.vw.get_file_dialog()
            tim = time.strftime("%Y%m%d%H%M%S")
            if fn is not None:
                folder_name = self.path + "/" + tim + "_DPC_" + fn
                fn = "DPC_" + fn
            else:
                folder_name = self.path + "/" + tim + "_DPC"
                fn = "DPC"
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)
                self.logg.info(f"Created folder: {folder_name}")
            else:
                self.logg.info(f"Folder already exists: {folder_name}")
            try:
                self.prepare_dpc_acquisition(folder_name, fn, acq_num)
            except Exception as e:
                self.logg.error(f"Error preparing DPC acquisition: {e}")
                self.stop_dpc_acquisition()
                return
            self.start_dpc_acquisition()
        else:
            self.stop_dpc_acquisition()

    def prepare_dpc_acquisition(self, fdn: str, labl: str, acq_num: int):
        t_readout = self.setup_dpc_camera()
        self.devs.dpc_cam.prepare_data_acquisition(n=acq_num, fd=fdn, fn=labl)
        self.write_dpc_illumination(t_readout)

    def start_dpc_acquisition(self):
        try:
            self.start_dpc_worker()
            self.devs.dpc_cam.start_data_acquisition()
            self.devs.daq.run_triggers()
            self.logg.info("DPC acquisition started")
        except Exception as e:
            self.logg.error(f"Error starting DPC acquisition: {e}")
            self.stop_dpc_acquisition()

    def stop_dpc_acquisition(self):
        try:
            self.devs.daq.stop_triggers()
            self.dpc_off()
            self.devs.dpc_cam.stop_data_acquisition()
            self.stop_dpc_worker()
            self.logg.info("DPC acquisition stopped")
        except Exception as e:
            self.logg.error(f"Error stopping DPC acquisition: {e}")

    def run_task(self, task, iteration=1, parent=None):
        if getattr(self, "task_worker", None) is not None and self.task_worker.isRunning():
            return
        self.task_worker = run_threads.TaskWorker(task=task, n=iteration, parent=parent)
        self.task_worker.finished.connect(self.task_finish)
        self.task_worker.start()

    @pyqtSlot()
    def task_finish(self):
        w = self.task_worker
        self.task_worker = None
        w.deleteLater()
        self.vw.dialog.close()

    @pyqtSlot(bool, str, int)
    def acquisition(self, sw: bool, acq_mod: str, acq_num: int):
        if sw:
            fn = self.vw.get_file_dialog()
            tim = time.strftime("%Y%m%d%H%M%S")
            if fn is not None:
                folder_name = self.path + "/" + tim + "_" + acq_mod + "_" + fn
                fn = acq_mod + "_" + fn
            else:
                folder_name = self.path + "/" + tim + "_" + acq_mod
                fn = acq_mod
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)
                self.logg.info(f"Created folder: {folder_name}")
            else:
                self.logg.info(f"Folder already exists: {folder_name}")
            try:
                if "SIM" in acq_mod:
                    ang, phs = self.prepare_sim_acquisition(acq_mod)
                    self.start_sim_acquisition(folder_name, fn, acq_num, ang, phs)
                else:
                    pn = self.prepare_acquisition(acq_mod, acq_num)
                    self.start_acquisition(folder_name, fn, pn)
            except Exception as e:
                self.logg.error(f"Error Preparing Acquisition: {e}")
                self.devs.daq.stop_triggers()
                self.lasers_off()
                return
        else:
            if self._sim_thread is not None:
                self.stop_sim_acquisition()
            else:
                self.stop_acquisition()

    def prepare_acquisition(self, aqm, aqn):
        self.select_cameras(self.ctrl_panel.get_imaging_cameras())
        self.update_trigger_parameters()
        self.lasers = self.ctrl_panel.get_lasers()
        self.set_lasers(self.lasers)
        self.slm_seq = self.ctrl_panel.get_slm_sequence()
        slm_total, slm_end, slm_on = self.devs.slm.select_order(self.devs.slm.ord_dict[self.slm_seq])
        self.trg.update_slm_parameters(total_time=slm_total, on_time=slm_on, end_time=slm_end)
        self.set_camera_roi()
        interval_t, transfer_t = self.ctrl_panel.get_camera_times()
        self.set_camera_timing(slm_on + 5e-6, interval_time=interval_t, transfer_time=transfer_t)
        if aqm == "2D_WideField":
            dtr, chs, atr, ach = self.trg.generate_digital_triggers(self.lasers, 0)
            self.devs.daq.write_triggers(digital_sequences_dev1=np.tile(dtr, aqn), digital_channels_dev1=chs,
                                         analog_sequences_dev1=None if atr is None else np.tile(atr, aqn), analog_channels_dev1=ach,
                                         finite=False, trg=False)
            pos = aqn
        elif aqm == "3D_WideField":
            dtr, dchs, atr, achs, ptr, pchs, pos = self.trg.generate_widefield_scan(aqn)
            self.devs.daq.set_piezo_position([self.trg.piezo_scan_positions[2][0]], [2])
            self.devs.daq.write_triggers(digital_sequences_dev1=dtr, digital_channels_dev1=dchs,
                                         analog_sequences_dev1=atr, analog_channels_dev1=achs,
                                         analog_sequences_dev2=ptr, analog_channels_dev2=pchs,
                                         finite=False, trg=False)
            pos = pos * aqn
        elif aqm == "2D_WideField_Timelapse":
            dtr, chs, atr, ach = self.trg.generate_digital_triggers(self.lasers, 0)
            rt = self.ctrl_panel.get_acquisition_interval()
            self.devs.daq.set_trigger_counter(delay=rt)
            self.devs.daq.write_triggers(digital_sequences_dev1=np.tile(dtr, aqn), digital_channels_dev1=chs,
                                         analog_sequences_dev1=None if atr is None else np.tile(atr, aqn), analog_channels_dev1=ach,
                                         finite=False, trg=True)
            pos = aqn
        elif aqm == "3D_WideField_Timelapse":
            dtr, dchs, atr, achs, ptr, pchs, pos = self.trg.generate_widefield_scan(aqn)
            self.devs.daq.set_piezo_position([self.trg.piezo_scan_positions[2][0]], [2])
            rt = self.ctrl_panel.get_acquisition_interval()
            self.devs.daq.set_trigger_counter(delay=rt)
            self.devs.daq.write_triggers(digital_sequences_dev1=dtr, digital_channels_dev1=dchs,
                                         analog_sequences_dev1=atr, analog_channels_dev1=achs,
                                         analog_sequences_dev2=ptr, analog_channels_dev2=pchs,
                                         finite=False, trg=True)
            pos = pos * aqn
        else:
            raise Exception(f"Invalid Acquisition Mode")
        self.prepare_camera()
        self.ctrl_panel.display_emccd_timings(exposure_time=self.trg.exposure_time, kinetic_time=self.trg.cycle_time)
        return pos

    def start_acquisition(self, fdn: str, labl: str, acq_num: int):
        try:
            self.devs.slm.activate()
            self.start_cameras_acquisition(n=acq_num, fd=fdn, fn=labl)
            time.sleep(2.0)
            self.devs.daq.run_triggers()
        except Exception as e:
            self.stop_acquisition()
            self.logg.error(f"Error start acquisition: {e}")
            return

    def stop_acquisition(self):
        self._safely(lambda: self.devs.daq.stop_triggers(),
                     self.lasers_off,
                     lambda: time.sleep(0.04),
                     lambda: self.stop_cameras(acquisition=True),
                     lambda: self.devs.slm.deactivate(),
                     self.reset_piezo_positions)

    def prepare_sim_acquisition(self, aqm):
        self.select_cameras(self.ctrl_panel.get_imaging_cameras())
        self.update_trigger_parameters()
        self.lasers = self.ctrl_panel.get_lasers()
        self.set_lasers(self.lasers)
        self.slm_seq = self.ctrl_panel.get_slm_sequence()
        slm_total, slm_end, slm_on = self.devs.slm.select_order(self.devs.slm.ord_dict[self.slm_seq])
        self.trg.update_slm_parameters(total_time=slm_total, on_time=slm_on, end_time=slm_end)
        ang, phs, rot = self.ctrl_panel.get_sim_parameters()
        self.set_camera_roi()
        interval_t, transfer_t = self.ctrl_panel.get_camera_times()
        self.set_camera_timing(slm_on + 5e-6, interval_time=interval_t, transfer_time=transfer_t)
        if aqm == "2D_SIM":
            dtr, chs, atr, ach = self.trg.generate_sim_triggers(ang, phs, rot)
            self.devs.daq.write_triggers(digital_sequences_dev1=dtr, digital_channels_dev1=chs,
                                         analog_sequences_dev1=atr, analog_channels_dev1=ach,
                                         finite=True, trg=False)
        elif aqm == "2D_NLSIM":
            if "2msoff" in self.slm_seq:
                dtr, chs, atr, ach = self.trg.generate_nlsim_triggers(ang, phs, 0, True)
            elif "10msoff" in self.slm_seq:
                dtr, chs, atr, ach = self.trg.generate_nlsim_triggers(ang, phs, 1, True)
            elif "20msoff" in self.slm_seq:
                dtr, chs, atr, ach = self.trg.generate_nlsim_triggers(ang, phs, 2, True)
            elif "1msoff" in self.slm_seq:
                dtr, chs, atr, ach = self.trg.generate_nlsim_triggers(ang, phs, 3, True)
            else:
                raise Exception(f"Invalid SLM sequence: {self.slm_seq}")
            self.devs.daq.write_triggers(digital_sequences_dev1=dtr, digital_channels_dev1=chs,
                                         analog_sequences_dev1=atr, analog_channels_dev1=ach,
                                         finite=True, trg=False)
        # elif aqm == "2D_SIM_Timelapse":
        #     dtr, chs = self.trg.generate_sim_triggers(1, phs, False)
        #     rt = self.ctrl_panel.get_acquisition_interval()
        #     self.devs.daq.set_trigger_counter(delay=rt)
        #     self.devs.daq.write_triggers(digital_sequences=dtr, digital_channels=chs,
        #                                  finite=False, trg=True)
        # elif aqm == "2D_NLSIM_Timelapse":
        #     dtr, chs = self.trg.generate_nlsim_triggers(1, phs, False)
        #     rt = self.ctrl_panel.get_acquisition_interval()
        #     self.devs.daq.set_trigger_counter(delay=rt)
        #     self.devs.daq.write_triggers(digital_sequences=dtr, digital_channels=chs,
        #                                  finite=False, trg=True)
        # elif aqm == "3D_SIM":
        #     dtr, dchs, ptr, pchs, pos = self.trg.generate_sim_scan(1, phs, False)
        #     self.devs.daq.set_piezo_position([ptr[0]], [2])
        #     self.devs.daq.write_triggers(digital_sequences=dtr, digital_channels=dchs,
        #                                  analog_sequences=ptr, analog_channels=pchs,
        #                                  finite=False, trg=False)
        # elif aqm == "3D_SIM_Timelapse":
        #     dtr, dchs, ptr, pchs, pos = self.trg.generate_sim_scan(1, phs, False)
        #     self.devs.daq.set_piezo_position([ptr[0]], [2])
        #     rt = self.ctrl_panel.get_acquisition_interval()
        #     self.devs.daq.set_trigger_counter(delay=rt)
        #     self.devs.daq.write_triggers(digital_sequences=dtr, digital_channels=dchs,
        #                                  analog_sequences=ptr, analog_channels=pchs,
        #                                  finite=False, trg=True)
        else:
            raise Exception(f"Invalid Acquisition Mode")
        self.prepare_camera()
        self.ctrl_panel.display_emccd_timings(exposure_time=self.trg.exposure_time, kinetic_time=self.trg.cycle_time)
        return ang, phs

    def start_sim_acquisition(self, fdn: str, labl: str, aqn: int, ang: int, phs: int):
        try:
            acq_num = ang * phs
            self.devs.slm.activate()
            self.start_cameras_acquisition(n=acq_num, fd=fdn, fn=labl)
            self._sim_stop.clear()
            self._sim_thread = threading.Thread(target=self._sim_acquisition_loop, daemon=True)
            self._sim_thread.start()
        except Exception as e:
            self.stop_sim_acquisition()
            self.logg.error(f"Error start sim acquisition: {e}")

    def _sim_acquisition_loop(self):
        try:
            while not self._sim_stop.is_set():
                if self._sim_stop.is_set():
                    return
                self.devs.daq.run_triggers()
        except Exception as e:
            self._sim_stop.set()
            self.logg.error(f"Error in sim acquisition loop: {e}")

    def stop_sim_acquisition(self):
        self._sim_stop.set()
        t, self._sim_thread = self._sim_thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=30.0)
            if t.is_alive():
                self.logg.error("Sim acquisition loop did not exit")
        time.sleep(0.1)
        self._safely(lambda: self.devs.daq.stop_triggers(),
                     self.lasers_off,
                     lambda: time.sleep(0.04),
                     lambda: self.stop_cameras(acquisition=True),
                     lambda: self.devs.slm.deactivate(),
                     self.reset_piezo_positions)

    @pyqtSlot(str)
    def save_data(self, fd: str):
        with pd.ExcelWriter(str(fd + r"_metadata.xlsx"), engine="openpyxl") as writer:
            for i, arr in enumerate(self.trg.piezo_scan_positions):
                df_pos = pd.DataFrame(arr, columns=[f"axis_{i}"])
                df_pos.to_excel(writer, sheet_name=f"axis_{i}", index=False)

    def prepare_task(self, single=True):
        self.select_cameras(self.ctrl_panel.get_imaging_cameras()[:1])  # tasks evaluate one camera
        ipr.set_wl(self.ctrl_panel.get_emission_wavelength(self.img_channel))
        self.logg.info(f"Task camera: {self.img_channel}, emission {ipr.wl} um")
        self.update_trigger_parameters()
        self.lasers = self.ctrl_panel.get_lasers()
        self.set_lasers(self.lasers)
        self.slm_seq = self.ctrl_panel.get_slm_sequence()
        slm_total, slm_end, slm_on = self.devs.slm.select_order(self.devs.slm.ord_dict[self.slm_seq])
        self.trg.update_slm_parameters(total_time=slm_total, on_time=slm_on, end_time=slm_end)
        self.set_camera_roi()
        interval_t, transfer_t = self.ctrl_panel.get_camera_times()
        self.set_camera_timing(slm_on + 5e-6, interval_time=interval_t, transfer_time=transfer_t)
        dtr, chs, atr, ach = self.trg.generate_digital_triggers(self.lasers, 0)
        self.prepare_camera()
        self.devs.daq.write_triggers(digital_sequences_dev1=dtr, digital_channels_dev1=chs,
                                     analog_sequences_dev1=atr, analog_channels_dev1=ach,
                                     finite=single, trg=False)

    def _start_task(self, name, task):
        """Run a single-camera task in the worker thread, behind the "please wait" dialog."""
        if self.running_cameras():
            self.logg.error(f"{name} needs the camera: stop live or acquisition first")
            return
        self.vw.get_dialog(txt=name)
        try:
            self.prepare_task()
        except Exception as e:
            self.logg.error(f"Error Starting {name}: {e}")
            self._safely(lambda: self.devs.daq.stop_triggers(), self.lasers_off)
            self.vw.dialog.close()
            return
        self.run_task(task=task)

    def trigger_and_capture(self, timeout=None):
        """
        Fire one trigger sequence (prepare_task() writes a finite one-frame sequence) and return the frame the
        camera takes for it: the frame count is read before the trigger, and the first frame added after it is
        returned, so an image that was already in the buffer is never returned. None if no new frame arrives
        within timeout (default 1 s plus two trigger cycles).
        """
        data = getattr(self.devs.img_cam, "data", None)
        if data is None:
            raise RuntimeError("The camera is not acquiring; start it with img_cam.start_live() first")
        if timeout is None:
            timeout = 1.0 + 2 * self.trg.cycle_time
        n0 = data.frame_count()
        self.devs.daq.run_triggers()  # finite sequence: returns once all triggers have been output
        frame, n_new = data.wait_for_new_element(n0, timeout=timeout)
        if frame is None:
            self.logg.error(f"No new camera frame within {timeout:.2f} s after the trigger")
            return None
        if n_new > 1:
            self.logg.warning(f"{n_new} frames arrived after one trigger; using the first one")
        return frame

    def finish_task(self):
        self._safely(lambda: self.devs.daq.stop_triggers(),
                     self.lasers_off,
                     lambda: time.sleep(0.04),
                     self.stop_cameras,
                     lambda: self.devs.slm.deactivate())
        self.logg.info("Task Finish")

    def focus_finding(self):
        try:
            pos_x, pos_y, pos_z = self.ctrl_panel.get_piezo_positions()
            center_pos, axis_length, step_size = pos_z[0], 2.0, 0.1
            start = center_pos - axis_length
            end = center_pos + axis_length
            zps = np.arange(start, end + step_size, step_size)
            data = []
            # data_calib = []
            self.devs.slm.activate()
            # self.devs.cam_set[self.cameras["focus_lock"]].start_live()
            self.devs.img_cam.start_live()
            self.devs.img_cam.data.on_update(self.viewer.camera_callback(self.img_channel))
            self.devs.piezo.move_position(2, zps[0])
            time.sleep(2.0)
            self.trigger_and_capture()
            for i, z in enumerate(zps):
                self.devs.piezo.move_position(2, z)
                time.sleep(0.06)
                temp = self.trigger_and_capture()
                if temp is not None:
                    data.append(temp)
                # data_calib.append(self.devs.cam_set[self.cameras["focus_lock"]].get_last_image())
            # self.devs.cam_set[self.cameras["focus_lock"]].stop_live()
            self.finish_task()
            fd = os.path.join(self.path, time.strftime("%Y%m%d%H%M%S") + '_widefield_stack.tif')
            tf.imwrite(fd, np.asarray(data))
            pzs = []
            for dat in data:
                pzs.append(ipr.calculate_focus_measure_with_sobel(dat - dat.min()))
            self.sig_plt.emit(list(pzs), list(zps))
            fp = ipr.peak_find(zps, pzs)
            if isinstance(fp, str):
                self.logg.error(fp)
            else:
                self.sig_auto_focus.emit(float(fp))
            # time.sleep(0.06)
            # data_calib.append(self.devs.cam_set[self.cameras["focus_lock"]].get_last_image())
            # fd = os.path.join(self.path, time.strftime("%Y%m%d%H%M%S") + '_focus_calibration_stack.tif')
            # tf.imwrite(fd, np.asarray(data_calib), imagej=True, resolution=(
            #     1 / self.pixel_sizes[self.cameras["focus_lock"]], 1 / self.pixel_sizes[self.cameras["focus_lock"]]),
            #            metadata={'unit': 'um'})
            # self.p.foc_ctrl.calibrate(np.append(zps, fp), np.asarray(data_calib))
        except Exception as e:
            # self.devs.cam_set[self.cameras["focus_lock"]].stop_live()
            self.finish_task()
            self.logg.error(f"Error Running Focus Finding: {e}")
            return

    @pyqtSlot()
    def run_focus_finding(self):
        self._start_task("Focus Finding", self.focus_finding)

    def calibration_iteration(self, las, pws, n_frames=5):
        cam = self.devs.img_cam
        n_total = len(pws) * n_frames
        cam.buffer_size = n_total
        cam.start_live()
        time.sleep(2.0)
        try:
            for pw in pws:
                try:
                    self.devs.laser.set_modulation_mode([las], [float(pw)])
                except Exception as e:
                    self.logg.error(f"Cobolt Laser Error: {e}")
                for i in range(n_frames):
                    self.devs.daq.run_triggers()
                    time.sleep(0.02)
            time.sleep(0.01)
            ims = cam.get_data()
        finally:
            cam.stop_live()
        if ims is None or len(ims) != n_total:
            self.logg.warning(f"RESOLFT calibration {las}: got {0 if ims is None else len(ims)} of {n_total} frames")
        return ims

    def resolft_calibration(self):
        try:
            pw_405 = self.ctrl_panel.get_cobolt_laser_power("405")
            pw_488 = self.ctrl_panel.get_cobolt_laser_power("488_1")
            name = time.strftime("%Y%m%d_%H%M%S_") + '_resolft_calibration_'
            new_folder = os.path.join(self.path, name)
            os.makedirs(new_folder, exist_ok=True)
            self.logg.info(f'Directory {new_folder} has been created successfully.')
        except Exception as e:
            self.logg.error(f'Error creating directory for resolft calibration: {e}')
            return
        try:
            pw_range = np.arange(2, 200, 4)
            self.devs.slm.activate()
            time.sleep(0.02)
            self.logg.info("Resolft Calibration start")
            self.vw.dialog_text.setText(f"Laser 405")
            try:
                self.devs.laser.set_modulation_mode(["488_1"], pw_488)
            except Exception as e:
                self.logg.error(f"Cobolt Laser Error: {e}")
            images = self.calibration_iteration("405", pw_range)
            fn = os.path.join(str(new_folder), f"resolft_calibration_405.tiff")
            tf.imwrite(fn, np.asarray(images, dtype=np.float32))
            self.vw.dialog_text.setText(f"Laser 488")
            try:
                self.devs.laser.set_modulation_mode(["405"], pw_405)
            except Exception as e:
                self.logg.error(f"Cobolt Laser Error: {e}")
            images = self.calibration_iteration("488_1", pw_range)
            fn = os.path.join(str(new_folder), f"resolft_calibration_488.tiff")
            tf.imwrite(fn, np.asarray(images, dtype=np.float32))
            self.finish_task()
        except Exception as e:
            self.finish_task()
            self.logg.error(f"RESOLFT Calibration Error: {e}")
            return

    @pyqtSlot()
    def run_resolft_calibration(self):
        self._start_task("RESOLFT Calibration", self.resolft_calibration)

    def rsfps_unmixing_iteration(self, pw_405, n_frames=5):
        cam = self.devs.img_cam
        n_total = 2 * n_frames * 8
        cam.buffer_size = n_total * 2
        cam.start_live()
        time.sleep(2.0)
        t = self.trg.digital_ends[0]
        ms = [1, 0.2, 0.5, 1, 5]
        try:
            for m in ms:
                for _ in range(n_frames):
                    try:
                        self.devs.laser.set_modulation_mode(["405"], [pw_405])
                    except Exception as e:
                        self.logg.error(f"Cobolt Laser Error: {e}")
                    self.trg.digital_ends[0] = t
                    dtr, chs, atr, ach = self.trg.generate_digital_triggers(self.lasers, 0)
                    self.devs.daq.write_triggers(digital_sequences=dtr, digital_channels=chs,
                                                 analog_sequences=atr, analog_channels=ach,
                                                 finite=True, trg=False)
                    self.devs.daq.run_triggers()
                    time.sleep(0.04)
                    self.devs.daq.stop_triggers()
                    try:
                        self.devs.laser.set_modulation_mode(["405"], [pw_405 * m])
                    except Exception as e:
                        self.logg.error(f"Cobolt Laser Error: {e}")
                    self.trg.digital_ends[0] = int(t / m)
                    dtr, chs, atr, ach = self.trg.generate_digital_triggers(self.lasers, 0)
                    self.devs.daq.write_triggers(digital_sequences=dtr, digital_channels=chs,
                                                 analog_sequences=atr, analog_channels=ach,
                                                 finite=True, trg=False)
                    self.devs.daq.run_triggers()
                    time.sleep(0.04)
                    self.devs.daq.stop_triggers()
            time.sleep(0.1)
            ims = cam.get_data()
        finally:
            cam.stop_live()
        if ims is None or len(ims) != n_total:
            self.logg.warning(f"rsFPs unmixing: got {0 if ims is None else len(ims)} of {n_total} frames")
        return ims

    def rsfps_unmixing(self):
        try:
            pw_405 = self.ctrl_panel.get_cobolt_laser_power("405")
            name = time.strftime("%Y%m%d_%H%M%S_") + '_rsfps_unmixing_'
            new_folder = os.path.join(self.path, name)
            os.makedirs(new_folder, exist_ok=True)
            self.logg.info(f'Directory {new_folder} has been created successfully.')
        except Exception as e:
            self.logg.error(f'Error creating directory for rsFPs unmixing: {e}')
            return
        try:
            self.devs.daq.stop_triggers()
            self.devs.slm.activate()
            time.sleep(0.02)
            self.logg.info("rsFPs Unmixing start")
            self.vw.dialog_text.setText(f"rsFPs Unmixing")
            images = self.rsfps_unmixing_iteration(pw_405[0])
            fn = os.path.join(str(new_folder), f"rsfps_unmixing.tiff")
            tf.imwrite(fn, np.asarray(images, dtype=np.float32))
            self.finish_task()
        except Exception as e:
            self.finish_task()
            self.logg.error(f"rsFPs Unmixing Error: {e}")
            return

    @pyqtSlot()
    def run_rsfps_unmixing(self):
        self._start_task("rsFPs Unmixing", self.rsfps_unmixing)

    @pyqtSlot(int)
    def set_dm_current(self, i: int):
        try:
            self.devs.dfm.set_dpp(self.devs.dfm.dpp_cmd[i])
            self.devs.dfm.current_cmd = i
            self.ao_panel.update_dm_display(self.devs.dfm.dpp_cmd[i])
        except Exception as e:
            self.logg.error(f"DM Error: {e}")

    @pyqtSlot(int, float)
    def set_zernike(self, iz: int, amp: float):
        try:
            self.devs.dfm.set_zm(iz, amp)
            phase_temp = self.devs.dfm.dpp_cmd[self.devs.dfm.current_cmd].copy()
            phase_temp[iz] += amp
            self.ao_panel.update_dm_display(phase_temp)
        except Exception as e:
            self.logg.error(f"DM Error: {e}")

    @pyqtSlot()
    def set_dm_flat(self):
        if int(self.ao_panel.get_cmd_index()) == self.devs.dfm.current_cmd:
            self.devs.dfm.write_flat_cmd(t=time.strftime("%Y_%m_%d_%H_%M"),
                                         cmd=self.devs.dfm.dpp_cmd[self.devs.dfm.current_cmd])

    @pyqtSlot()
    def update_dm(self):
        try:
            self.devs.dfm.dpp_cmd.append(self.devs.dfm.temp_cmd[-1])
            self.ao_panel.update_cmd_index()
            self.devs.dfm.set_dpp(self.devs.dfm.dpp_cmd[-1])
        except Exception as e:
            self.logg.error(f"DM Error: {e}")

    @pyqtSlot()
    def save_dm(self):
        try:
            t = time.strftime("%Y%m%d_%H%M%S_")
            self.devs.dfm.write_cmd(self.path, t, flatfile=False)
            self.logg.info('DM cmd saved')
        except Exception as e:
            self.logg.error(f"DM Error: {e}")

    def sensorless_iteration(self, amps):
        ims = []
        for amp in amps:
            self.devs.dfm.set_dpp(amp)
            time.sleep(0.04)
            temp = self.trigger_and_capture()
            if temp is not None:
                ims.append(temp)
        return ims

    @staticmethod
    def image_assessment(mf, images):
        if mf == "Max(Intensity)":
            return [img.max() for img in images]
        elif mf == "Sum(Intensity)":
            return [img.sum() for img in images]
        elif mf == "SNR(FFT)":
            return [ipr.snr(img) for img in images]
        elif mf == "HighPass(FFT)":
            return [ipr.hpf(img) for img in images]
        else:
            return []

    def sensorless_iterations(self):
        try:
            lpr, hpr, mf, err = self.ao_panel.get_sensorless_parameters()
            ipr.set_hpr(hpr)
            ipr.set_lpr(lpr)
            name = time.strftime("%Y%m%d_%H%M%S_") + self.devs.dfm.dpp_model + '_ao_iterations_' + mf
            new_folder = os.path.join(self.path, name)
            os.makedirs(new_folder, exist_ok=True)
            self.logg.info(f'Directory {new_folder} has been created successfully.')
        except Exception as e:
            self.logg.error(f'Error creating directory for sensorless iteration: {e}')
            return
        try:
            mode_start, mode_stop, amp_start, amp_step, amp_step_number = self.ao_panel.get_sensorless_iteration()
            amprange = [amp_start + step_number * amp_step for step_number in range(amp_step_number)]
            results = [('Mode', 'Amp', 'Metric')]
            za = []
            mv = []
            zp = [0] * self.devs.dfm.n_zernike
            cmd = self.devs.dfm.dpp_cmd[self.devs.dfm.current_cmd].copy()
            self.devs.slm.activate()
            self.devs.img_cam.start_live()
            self.devs.img_cam.data.on_update(self.viewer.camera_callback(self.img_channel))
            self.logg.info("Sensorless AO iterations start")
            self.devs.dfm.set_dpp(cmd)
            time.sleep(2.0)
            if err:
                images = []
                for i in range(8):
                    temp = self.trigger_and_capture()
                    if temp is not None:
                        images.append(temp)
                mts = self.image_assessment(mf, images)
                std = np.std(mts)
                fn = new_folder + r"\original.tiff"
                tf.imwrite(str(fn), np.asarray(images))
            else:
                temp = self.trigger_and_capture()
                fn = new_folder + r"\original.tiff"
                tf.imwrite(str(fn), temp)
            for mode in range(mode_start, mode_stop + 1):
                self.vw.dialog_text.setText(f"Zernike mode #{mode}")
                labels = ["zm%0.2d_amp%.4f" % (mode, amp) for amp in amprange]
                cmds = []
                for amp in amprange:
                    temp = cmd.copy()
                    temp[mode] += amp
                    cmds.append(temp)
                images = self.sensorless_iteration(cmds)
                mts = self.image_assessment(mf, images)
                self.logg.info(f"zernike mode #{mode}, ({amprange}), ({mts})")
                self.sig_plt.emit(mts, amprange)
                if err:
                    mts_err = [std] * len(mts)
                    pm = ipr.peak_find(amprange, mts, mts_err)
                else:
                    pm = ipr.peak_find(amprange, mts)
                if isinstance(pm, str):
                    self.logg.error(f"zernike mode #{mode} " + pm)
                else:
                    zp[mode] = pm
                    cmd[mode] += pm
                    self.devs.dfm.set_dpp(cmd)
                    self.logg.info("set mode %d at value of %.4f" % (mode, pm))
                for amp, mt in zip(amprange, mts):
                    results.append((mode, amp, mt))
                za.extend(amprange)
                mv.extend(mts)
                fn = os.path.join(str(new_folder), f"zernike mode #{mode}.tiff")
                with tf.TiffWriter(fn) as tif:
                    for img, label in zip(images, labels):
                        tif.write(img, description=label)
            self.devs.dfm.set_dpp(cmd)
            time.sleep(0.04)
            temp = self.trigger_and_capture()
            fn = new_folder + r"\final.tiff"
            tf.imwrite(str(fn), temp)
            self.devs.dfm.dpp_cmd.append(cmd)
            self.ao_panel.update_cmd_index()
            i = int(self.ao_panel.get_cmd_index())
            self.devs.dfm.current_cmd = i
            self.devs.dfm.write_cmd(new_folder, '_')
            self.devs.dfm.save_sensorless_results(os.path.join(str(new_folder), 'results.xlsx'), za, mv, zp)
            self.finish_task()
        except Exception as e:
            self.finish_task()
            self.logg.error(f"Sensorless AO Error: {e}")
            return

    @pyqtSlot()
    def run_sensorless_iteration(self):
        self._start_task("Sensorless Iteration", self.sensorless_iterations)

    def acquire_z_stack(self, zps, settle=0.3, dwell=0.06):
        """Widefield z-stack with the piezo (software port), always scanned in the same direction. One retry per
        plane; None if a plane still has no frame."""
        self.devs.piezo.move_position(2, zps[0])
        time.sleep(settle)
        frames = []
        for z in zps:
            self.devs.piezo.move_position(2, z)
            time.sleep(dwell)
            temp = self.trigger_and_capture()
            if temp is None:
                temp = self.trigger_and_capture()
            if temp is None:
                self.logg.error(f"System flat: no frame at z = {z:.3f} um")
                return None
            frames.append(temp)
        return np.asarray(frames)

    def system_flat_iterations(self):
        try:
            prm = self.ao_panel.get_system_flat_parameters()
            name = time.strftime("%Y%m%d_%H%M%S_") + self.devs.dfm.dpp_model + '_system_flat_' + \
                prm["metric"].replace('/', '_')
            new_folder = os.path.join(self.path, name)
            os.makedirs(new_folder, exist_ok=True)
            self.logg.info(f'Directory {new_folder} has been created successfully.')
        except Exception as e:
            self.logg.error(f'Error creating directory for system flat: {e}')
            self.finish_task()
            return
        pos_x, pos_y, pos_z = self.ctrl_panel.get_piezo_positions()
        z_center = pos_z[0]
        try:
            mode_start, mode_stop, amp_start, amp_step, amp_step_number = self.ao_panel.get_sensorless_iteration()
            amprange = [amp_start + step_number * amp_step for step_number in range(amp_step_number)]
            zr, dz = prm["z_range"], prm["z_step"]
            zps = z_center + np.arange(-zr, zr + dz / 2, dz)
            p = ba.BeadParams(dx=ipr.dx, dz=dz, wl=ipr.wl, na=ipr.na, threshold=prm["threshold"],
                              min_separation=prm["min_separation"], max_beads=prm["max_beads"],
                              bead_class=prm["bead_class"])
            metric = prm["metric"]
            self.logg.info(f"System flat: {len(zps)} planes ({-zr:+.2f}..{zr:+.2f} um, {dz} um) around "
                           f"z = {z_center:.3f} um, dx = {p.dx} um, metric {metric}, beads {p.bead_class}")
            cmd = self.devs.dfm.dpp_cmd[self.devs.dfm.current_cmd].copy()
            # set_dpp() writes 0 for an amplitude outside the mode's range, which would flatten that scan point
            vms = getattr(sys.modules.get(type(self.devs.dfm).__module__), "vms", None)
            if vms is not None:
                for mode in range(mode_start, mode_stop + 1):
                    lo, hi = vms[mode]
                    if cmd[mode] + min(amprange) < lo or cmd[mode] + max(amprange) > hi:
                        self.logg.warning(f"System flat: mode {mode} scan {cmd[mode] + min(amprange):.3f}.."
                                          f"{cmd[mode] + max(amprange):.3f} leaves the DM range ({lo}, {hi})")
            zp = [0] * self.devs.dfm.n_zernike
            scan_rows = []
            bead_rows = []
            za, mv = [], []
            self.devs.slm.activate()
            self.devs.img_cam.start_live()
            self.devs.img_cam.data.on_update(self.viewer.camera_callback(self.img_channel))
            self.devs.dfm.set_dpp(cmd)
            time.sleep(2.0)
            self.trigger_and_capture()

            # Reference stack: find the single beads once
            self.vw.dialog_text.setText("System flat: finding beads")
            ref = self.acquire_z_stack(zps)
            if ref is None:
                raise RuntimeError("reference stack incomplete")
            tf.imwrite(os.path.join(new_folder, "original.tiff"), ref, metadata={'axes': 'ZYX'})
            beads, rep = ba.find_single_beads(ref, p, self.logg)
            self.logg.info(f"System flat bead detection: {rep}")
            classes = {c: sum(b.size_class == c for b in beads) for c in ("100 nm", "200 nm", "?")}
            self.logg.info(f"System flat: {len(beads)} single beads {classes}")
            pd.DataFrame(ba.beads_table(beads)).to_csv(os.path.join(new_folder, "beads.csv"), index=False)
            if len(beads) < prm["min_beads"]:
                raise RuntimeError(f"only {len(beads)} single beads found (min {prm['min_beads']}); "
                                   f"change field of view, threshold or min separation")
            ref_vals, _ = ba.measure_beads(ref, beads, p, metric)

            for rnd in range(prm["rounds"]):
                for mode in range(mode_start, mode_stop + 1):
                    self.vw.dialog_text.setText(f"System flat round {rnd + 1}: Zernike mode #{mode}")
                    vals, stacks = [], []
                    for amp in amprange:
                        temp = cmd.copy()
                        temp[mode] += amp
                        self.devs.dfm.set_dpp(temp)
                        time.sleep(0.04)
                        st = self.acquire_z_stack(zps)
                        if st is None:
                            vals.append(np.full(len(beads), np.nan))
                            continue
                        v, _ = ba.measure_beads(st, beads, p, metric)
                        vals.append(v)
                        if prm["save_stacks"]:
                            stacks.append(st)
                        for i, bv in enumerate(v):
                            bead_rows.append((rnd, mode, amp, i, bv))
                    med, sem, n = ba.aggregate(vals)
                    self.logg.info(f"zernike mode #{mode}, ({amprange}), ({list(np.round(med, 4))}), "
                                   f"({list(np.round(sem, 4))}), {n} beads")
                    self.sig_plt.emit(list(med), list(amprange))
                    contrast = (np.max(med) - np.min(med)) / max(float(np.median(sem)), 1e-9) if n else 0.0
                    if n < prm["min_beads"]:
                        pm = f"only {n} beads measured at every amplitude"
                    elif contrast < 5:
                        # metric change is within the bead-to-bead noise: a parabola fit would only follow noise
                        pm = f"no significant metric change (swing = {contrast:.1f} x SEM < 5); mode left unchanged"
                    else:
                        try:
                            pm = ipr.peak_find(amprange, med, np.maximum(sem, 1e-6))
                        except Exception as e:
                            pm = f"fit failed: {e}"
                    if isinstance(pm, str):
                        self.logg.error(f"zernike mode #{mode} " + pm)
                        self.devs.dfm.set_dpp(cmd)
                    else:
                        zp[mode] += pm
                        cmd[mode] += pm
                        self.devs.dfm.set_dpp(cmd)
                        self.logg.info("set mode %d at value of %.4f" % (mode, pm))
                    for amp, m, s in zip(amprange, med, sem):
                        scan_rows.append((rnd, mode, amp, m, s, n, pm if not isinstance(pm, str) else np.nan))
                    za.extend(amprange)
                    mv.extend(med)
                    if stacks:
                        fn = os.path.join(new_folder, f"round{rnd + 1}_zernike_mode_{mode:02d}.tiff")
                        tf.imwrite(fn, np.asarray(stacks),
                                   metadata={'axes': 'TZYX', 'amps': [float(a) for a in amprange]})

            self.devs.dfm.set_dpp(cmd)
            time.sleep(0.04)
            fin = self.acquire_z_stack(zps)
            if fin is not None:
                tf.imwrite(os.path.join(new_folder, "final.tiff"), fin, metadata={'axes': 'ZYX'})
                fin_vals, _ = ba.measure_beads(fin, beads, p, metric)
                ratio = fin_vals / ref_vals
                ratio = ratio[np.isfinite(ratio)]
                if ratio.size:
                    self.logg.info(f"System flat: {metric} final / original = {np.median(ratio):.3f} "
                                   f"(median of {ratio.size} beads)")
            self.devs.dfm.dpp_cmd.append(cmd)
            self.ao_panel.update_cmd_index()
            i = int(self.ao_panel.get_cmd_index())
            self.devs.dfm.current_cmd = i
            self.devs.dfm.write_cmd(new_folder, '_')
            self.devs.dfm.save_sensorless_results(os.path.join(str(new_folder), 'results.xlsx'), za, mv, zp)
            with pd.ExcelWriter(os.path.join(new_folder, 'system_flat_metrics.xlsx'), engine='xlsxwriter') as w:
                pd.DataFrame(scan_rows, columns=['Round', 'Mode', 'Amp', 'Median', 'SEM', 'Beads', 'Peak']
                             ).to_excel(w, sheet_name='Scan', index=False)
                pd.DataFrame(bead_rows, columns=['Round', 'Mode', 'Amp', 'Bead', 'Value']
                             ).to_excel(w, sheet_name='Per bead', index=False)
            self.logg.info("System flat finished; use 'Save Flat' to store the new command as the DM flat")
        except Exception as e:
            self.logg.error(f"System Flat Error: {e}")
        finally:
            try:
                self.devs.piezo.move_position(2, z_center)
            except Exception as e:
                self.logg.error(f"MCL Piezo Error: {e}")
            self.finish_task()

    @pyqtSlot()
    def run_system_flat(self):
        self._start_task("DM System Flat", self.system_flat_iterations)
