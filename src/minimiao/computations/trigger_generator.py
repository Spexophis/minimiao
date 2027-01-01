# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import numpy as np

from minimiao import logger


class TriggerSequence:

    def __init__(self, sample_rate=2.0e5, logg=None):
        self.logg = logg or logger.setup_logging()
        # daq
        self.sample_rate = sample_rate  # Hz
        # Dev1 lines: indices into NIDAQ.digital_channels_dev1 and NIDAQ.analog_channels_dev1
        self.digital_channels = [0, 1, 2]  # SLM (line3), Revealer (line4), Hamamatsu (line5)
        self.retarder_channels = [2, 3]  # phase retarders 1 and 2 (ao2, ao3)
        self.frames = 1  # camera frames in the last generated sequence
        # piezo scanner
        self.piezo_conv_factors = [10., 10., 10.]
        self.piezo_steps = [0.032, 0.032, 0.16]
        self.piezo_ranges = [0.16, 0.16, 0.8]
        self.piezo_positions = [30., 30., 30.]
        self.piezo_return_time = 0.064
        self.return_samples = int(np.ceil(self.piezo_return_time * self.sample_rate))
        self.piezo_steps = [step_size / conv_factor for step_size, conv_factor in
                            zip(self.piezo_steps, self.piezo_conv_factors)]
        self.piezo_ranges = [move_range / conv_factor for move_range, conv_factor in
                             zip(self.piezo_ranges, self.piezo_conv_factors)]
        self.piezo_positions = [position / conv_factor for position, conv_factor in
                                zip(self.piezo_positions, self.piezo_conv_factors)]
        self.piezo_starts = [i - j for i, j in zip(self.piezo_positions, [k / 2 for k in self.piezo_ranges])]
        self.piezo_scan_pos = [int(np.ceil(safe_divide(scan_range, scan_step))) for scan_range, scan_step in
                               zip(self.piezo_ranges, self.piezo_steps)]
        self.piezo_scan_positions = [start + step * np.arange(ns) for start, step, ns in
                                     zip(self.piezo_starts, self.piezo_steps, self.piezo_scan_pos)]
        self.piezo_scan_dlt = 0.25  # s
        # phase retarder
        self.phase_settle_time = 0.032  # ~32 ms
        self.phase_settle_samples = round(self.phase_settle_time * self.sample_rate)
        # TTL
        self.trigger_pulse_width = 0.00010  # s
        self.trigger_pulse_samples = int(np.ceil(self.trigger_pulse_width * self.sample_rate))
        self.cycle_time = 50.0e-3  # s
        self.cycle_samples = int(np.ceil(self.cycle_time * self.sample_rate))
        # SLM
        self.slm_delay_time = 0.00001  # s
        self.slm_delay_samples = round(self.slm_delay_time * self.sample_rate)
        self.slm_start_time = 270.187e-6  # s
        self.slm_start_samples = round(self.slm_start_time * self.sample_rate)
        self.slm_total_time = 2 * 20310.72e-6  # s
        self.slm_total_samples = round(self.slm_total_time * self.sample_rate)
        self.slm_end_time = 20270.187e-6 + self.slm_total_time / 2  # s
        self.slm_end_samples = round(self.slm_end_time * self.sample_rate)
        self.slm_on_time = 2 * 20000.0e-6 + 310.72e-6  # s
        self.slm_on_samples = round(self.slm_on_time * self.sample_rate)
        self.slm_sw_total_time = 2 * 5310.72e-6  # s
        self.slm_sw_total_samples = round(self.slm_sw_total_time * self.sample_rate)
        self.slm_sw_end_time = 5270.187e-6 + self.slm_sw_total_time / 2  # s
        self.slm_sw_end_samples = round(self.slm_sw_end_time * self.sample_rate)
        self.slm_sw_on_time = 2 * 5000.0e-6 + 310.72e-6  # s
        self.slm_sw_on_samples = round(self.slm_sw_on_time * self.sample_rate)
        # camera
        self.interval_time = 0.02  # s
        self.interval_samples = int(np.ceil(self.interval_time * self.sample_rate))
        self.transfer_time = 0.01  # s
        self.transfer_samples = int(np.ceil(self.transfer_time * self.sample_rate))
        self.initial_time = 0.000  # s
        self.initial_samples = int(np.ceil(self.initial_time * self.sample_rate))
        self.exposure_time = 0.040  # s
        self.exposure_samples = int(np.ceil(self.exposure_time * self.sample_rate))
        self.standby_time = 0.03893  # s
        self.standby_samples = int(np.ceil(self.standby_time * self.sample_rate))
        self.frame_time = 0.05  # s
        self.frame_samples = int(np.ceil(self.frame_time * self.sample_rate))
        # widefield
        self.widefield_retards = (1.9, 0.37)  # V, held for the whole acquisition (first column of nlsim_phase_retards)
        self.widefield_light_times = {"A": 1.0e-3, "B": 2.0e-3, "C": 5.0e-3, "D": 10.0e-3}  # s, light per frame
        self.widefield_dark_time = 310.72e-6  # s, frame total minus light
        self.widefield_gap_time = 100e-6  # s, from the end of an image to the next trigger, so none comes too early
        # sim
        self.lsim_phases = 3
        # Retarder voltages, one column per angle: 12, 72, 132 deg.
        # NOT CALIBRATED: rough guesses read between the values in nlsim_phase_retards, assuming those
        # five columns are for 12, 48, 84, 120 and 156 deg. Measure these three angles.
        self.lsim_phase_retards = np.array([[1.9, 0.77, 0.56], [0.37, 0.37, 0.37]])
        self.lsim_light_times = {"A": 1.0e-3, "B": 2.0e-3, "C": 5.0e-3, "D": 10.0e-3}  # s, light per frame
        self.lsim_dark_time = 310.72e-6  # s, frame total minus light
        self.lsim_gap_time = 100e-6  # s, from the end of an image to the next trigger, so none comes too early
        # nlsim
        self.nlsim_phases = 8
        self.nlsim_phase_retards = np.array([[1.9, 0.96, 0.7, 0.58, 0.52], [0.37, 0.37, 0.37, 0.37, 0.37]])
        self.nlsim_light_times = {"A": 1.0e-3, "B": 2.0e-3, "C": 5.0e-3, "D": 10.0e-3}  # s, light per frame
        self.nlsim_dark_time = 310.72e-6  # s, frame total minus light
        self.nlsim_images = {"reset": 2, "on": 1, "off": 1, "read": 1}  # images per step, in SLM order
        # step: (sequence, +/- pairs per image). Must match the running order loaded on the SLM.
        self.nlsim_proteins = {
            "rsegfp2": {"reset": ("A", 1), "on": ("A", 1), "off": ("C", 1), "read": ("A", 1)},
            "dronpa2": {"reset": ("C", 1), "on": ("A", 1), "off": ("C", 1), "read": ("A", 1)},
            "skylanns": {"reset": ("B", 1), "on": ("A", 1), "off": ("C", 1), "read": ("B", 1)}}
        self.nlsim_delays = {"reset": 0.0, "on": 0.0, "off": 0.0, "read": 0.0}  # s, extra delay after a step
        self.nlsim_gap_time = 100e-6  # s, from the end of an image to the next trigger, so none comes too early

    def update_sampling_rate(self, sample_rate=None):
        """Set the sample rate and convert every stored time to samples again."""
        if sample_rate is None:
            return
        self.sample_rate = sample_rate  # Hz
        self.return_samples = int(np.ceil(self.piezo_return_time * self.sample_rate))
        self.phase_settle_samples = round(self.phase_settle_time * self.sample_rate)
        self.trigger_pulse_samples = int(np.ceil(self.trigger_pulse_width * self.sample_rate))
        self.cycle_samples = int(np.ceil(self.cycle_time * self.sample_rate))
        self.slm_sw_total_samples = round(self.slm_sw_total_time * self.sample_rate)
        self.slm_sw_end_samples = round(self.slm_sw_end_time * self.sample_rate)
        self.slm_sw_on_samples = round(self.slm_sw_on_time * self.sample_rate)
        self.update_slm_parameters(total_time=self.slm_total_time, start_time=self.slm_start_time,
                                   on_time=self.slm_on_time, end_time=self.slm_end_time,
                                   delay_time=self.slm_delay_time)
        self.update_camera_parameters(initial_time=self.initial_time, exposure_time=self.exposure_time,
                                      standby_time=self.standby_time, frame_rate=1 / self.frame_time,
                                      interval_time=self.interval_time, transfer_time=self.transfer_time)

    def update_piezo_scan_parameters(self, piezo_ranges=None, piezo_steps=None, piezo_positions=None,
                                     piezo_return_time=None, piezo_scan_dlt=None):
        original_values = {"piezo_ranges": self.piezo_ranges, "piezo_steps": self.piezo_steps,
                           "piezo_positions": self.piezo_positions,
                           "piezo_return_time": self.piezo_return_time, "piezo_scan_dlt": self.piezo_scan_dlt}
        try:
            if piezo_ranges is not None:
                self.piezo_ranges = [move_range / conv_factor for move_range, conv_factor in
                                     zip(piezo_ranges, self.piezo_conv_factors)]
            if piezo_steps is not None:
                self.piezo_steps = [step_size / conv_factor for step_size, conv_factor in
                                    zip(piezo_steps, self.piezo_conv_factors)]
            if piezo_positions is not None:
                self.piezo_positions = [position / conv_factor for position, conv_factor in
                                        zip(piezo_positions, self.piezo_conv_factors)]
            if piezo_return_time is not None:
                self.piezo_return_time = piezo_return_time
                self.return_samples = int(np.ceil(self.piezo_return_time * self.sample_rate))
            if piezo_scan_dlt is not None:
                self.piezo_scan_dlt = piezo_scan_dlt
            self.piezo_starts = [i - j for i, j in zip(self.piezo_positions, [k / 2 for k in self.piezo_ranges])]
            self.piezo_scan_pos = [int(np.ceil(safe_divide(scan_range, scan_step))) for scan_range, scan_step in
                                   zip(self.piezo_ranges, self.piezo_steps)]
            self.piezo_scan_positions = [start + step * np.arange(ns) for start, step, ns in
                                         zip(self.piezo_starts, self.piezo_steps, self.piezo_scan_pos)]
        except ValueError:
            for attr, value in original_values.items():
                setattr(self, attr, value)
            self.logg.info("Piezo scanning parameters reverted to original values.")
            return

    def update_camera_parameters(self, initial_time=None, exposure_time=None, standby_time=None, frame_rate=None,
                                 interval_time=None, transfer_time=None):
        if initial_time is not None:
            self.initial_time = initial_time
            self.initial_samples = int(np.ceil(self.initial_time * self.sample_rate))
        if exposure_time is not None:
            self.exposure_time = exposure_time
            self.exposure_samples = int(np.ceil(self.exposure_time * self.sample_rate))
        if standby_time is not None:
            self.standby_time = standby_time
            self.standby_samples = int(np.ceil(self.standby_time * self.sample_rate))
        if frame_rate is not None:
            self.frame_time = 1 / frame_rate
            self.frame_samples = int(np.ceil(self.frame_time * self.sample_rate))
        if interval_time is not None:
            self.interval_time = interval_time
            self.interval_samples = int(np.ceil(self.interval_time * self.sample_rate))
        if transfer_time is not None:
            self.transfer_time = transfer_time
            self.transfer_samples = int(np.ceil(self.transfer_time * self.sample_rate))

    def update_slm_parameters(self, total_time=None, start_time=None, on_time=None, end_time=None, delay_time=None):
        if total_time is not None:
            self.slm_total_time = total_time
            self.slm_total_samples = round(self.slm_total_time * self.sample_rate)
        if start_time is not None:
            self.slm_start_time = start_time
            self.slm_start_samples = round(self.slm_start_time * self.sample_rate)
        if on_time is not None:
            self.slm_on_time = on_time
            self.slm_on_samples = round(self.slm_on_time * self.sample_rate)
        if end_time is not None:
            self.slm_end_time = end_time
            self.slm_end_samples = round(self.slm_end_time * self.sample_rate)
        if delay_time is not None:
            self.slm_delay_time = delay_time
            self.slm_delay_samples = round(self.slm_delay_time * self.sample_rate)

    def _write_format(self, digital, retarder, timing):
        """
        Put generated waveforms in the form NIDAQ.write_triggers() takes: digital rows, their channels, analog rows,
        their channels. Also stores the exposure time the cameras need, the time per frame and the number of frames.
        Both cameras are edge triggered, so they only see the rising edge; the exposure time is set in the cameras.
        """
        self.update_camera_parameters(exposure_time=timing["exposure_time"])
        self.cycle_time = timing["raw_image_time"]
        self.cycle_samples = round(self.cycle_time * self.sample_rate)
        self.frames = timing["frames"]
        digital_triggers = np.stack([digital["slm"], digital["camera"], digital["camera"]])
        return digital_triggers, list(self.digital_channels), retarder, list(self.retarder_channels)

    def generate_digital_triggers(self):
        """
        One image: one SLM trigger and one exposure, for any running order that shows one image per trigger.
        The times come from update_slm_parameters(). The phase retarders are left as they are.
        """
        rate = self.sample_rate
        light_start = self.slm_delay_time + self.slm_start_time  # after a trigger
        # the trigger waits if the camera has to open before it
        trigger = max(0.0, self.initial_time - light_start)
        camera_on = trigger + light_start - self.initial_time
        camera_off = trigger + light_start + self.slm_on_time
        slm_end = trigger + self.slm_delay_time + self.slm_total_time + self.widefield_gap_time
        trigger, camera_on, camera_off, slm_end = (int(np.ceil(t * rate))
                                                   for t in (trigger, camera_on, camera_off, slm_end))
        cycle = max(slm_end, camera_off + max(self.transfer_samples, self.standby_samples))
        digital = {name: np.zeros(cycle, dtype=np.uint8) for name in ("slm", "camera")}
        digital["slm"][trigger:trigger + self.trigger_pulse_samples] = 1
        digital["camera"][camera_on:camera_off] = 1
        timing = {"exposure_time": (camera_off - camera_on) / rate, "raw_image_time": cycle / rate, "frames": 1}
        digital_triggers, digital_channels, _, _ = self._write_format(digital, None, timing)
        return digital_triggers, digital_channels

    def generate_widefield_scan(self, n):
        digital_triggers, digital_channels = self.generate_digital_triggers()
        nz = self.piezo_scan_pos[2]
        cycle = digital_triggers.shape[1]
        exposure_start = int(np.flatnonzero(digital_triggers[1])[0])
        dead_after = max(cycle - (exposure_start + self.exposure_samples), 0)
        pad = max(self.return_samples - (dead_after + exposure_start), 0)
        digital_plane = np.pad(np.tile(digital_triggers, (1, n)), ((0, 0), (0, pad)), mode="constant")
        plane_samples = digital_plane.shape[1]
        digital_triggers = np.tile(digital_plane, (1, nz))
        piezo_triggers = np.repeat(self.piezo_scan_positions[2], plane_samples)
        piezo_triggers = shift_array(piezo_triggers, dead_after + pad, fill=piezo_triggers[0], direction="backward")
        piezo_channels = [2]
        return digital_triggers, digital_channels, piezo_triggers, piezo_channels, nz

    def generate_widefield_triggers(self, sequence="C", images=1):
        """Waveforms of widefield images, for SLM sequence "A", "B", "C" or "D".

        Light per image is 2, 4, 10 or 20 ms (the + and - frames are both lit).

        Returns
            digital triggers, shape (3, samples), and their channels: SLM, Revealer, Hamamatsu
            widefield_retards as constant voltages, shape (2, samples), and their channels
        and sets exposure_time, cycle_time (one raw image) and frames.

        The camera line is high for the whole exposure: it rises initial_time before the
        light starts and falls when it ends, then stays low for the transfer or the
        camera readout, whichever is longer. frame_time and slm_total_time are not used.
        """
        if sequence not in self.widefield_light_times:
            raise ValueError(f"sequence must be one of {list(self.widefield_light_times)}")
        if images < 1:
            raise ValueError("images must be at least 1")
        rate = self.sample_rate
        light = self.widefield_light_times[sequence]
        frame = light + self.widefield_dark_time
        light_start = self.slm_delay_time + self.slm_start_time  # after a trigger

        # times within one raw image; the trigger waits if the camera has to open before it
        trigger = max(0.0, self.initial_time - light_start)
        camera_on = trigger + light_start - self.initial_time
        camera_off = trigger + light_start + frame + light  # end of the light in the - frame
        trigger, camera_on, camera_off = (int(np.ceil(t * rate)) for t in (trigger, camera_on, camera_off))
        # the next raw image waits for the SLM and for the camera transfer or readout
        slm_samples = int(np.ceil((self.slm_delay_time + 2 * frame + self.widefield_gap_time) * rate))
        period_samples = max(slm_samples, camera_off - camera_on + max(self.transfer_samples, self.standby_samples))
        total_samples = images * period_samples + 1  # ends with both lines low

        digital = {name: np.zeros(total_samples, dtype=np.uint8) for name in ("slm", "camera")}
        for first in range(0, images * period_samples, period_samples):
            digital["slm"][first + trigger:first + trigger + self.trigger_pulse_samples] = 1
            digital["camera"][first + camera_on:first + camera_off] = 1

        retarder = np.repeat(np.array(self.widefield_retards)[:, None], total_samples, axis=1)
        timing = {"exposure_time": (camera_off - camera_on) / rate, "raw_image_time": period_samples / rate,
                  "total_time": total_samples / rate, "frames": images}
        return self._write_format(digital, retarder, timing)

    def generate_sim_triggers(self, sequence="C"):
        """Waveforms of one linear SIM set, for SLM sequence "A", "B", "C" or "D".

        Light per image is 2, 4, 10 or 20 ms (the + and - frames are both lit).

        Returns
            digital triggers, shape (3, samples), and their channels: SLM, Revealer, Hamamatsu
            lsim_phase_retards as voltages, shape (2, samples), one column per angle, and their channels
        and sets exposure_time, cycle_time (one raw image) and frames.

        The camera line is high for the whole exposure: it rises initial_time before the
        light starts and falls when it ends, then stays low for the transfer or the
        camera readout, whichever is longer. frame_time and slm_total_time are not used.
        """
        if sequence not in self.lsim_light_times:
            raise ValueError(f"sequence must be one of {list(self.lsim_light_times)}")
        rate = self.sample_rate
        light = self.lsim_light_times[sequence]
        frame = light + self.lsim_dark_time
        light_start = self.slm_delay_time + self.slm_start_time  # after a trigger

        # times within one raw image; the trigger waits if the camera has to open before it
        trigger = max(0.0, self.initial_time - light_start)
        camera_on = trigger + light_start - self.initial_time
        camera_off = trigger + light_start + frame + light  # end of the light in the - frame
        trigger, camera_on, camera_off = (int(np.ceil(t * rate)) for t in (trigger, camera_on, camera_off))
        # the next raw image waits for the SLM and for the camera transfer or readout
        slm_samples = int(np.ceil((self.slm_delay_time + 2 * frame + self.lsim_gap_time) * rate))
        period_samples = max(slm_samples, camera_off - camera_on + max(self.transfer_samples, self.standby_samples))

        # first sample of every raw image, and of every retarder voltage
        starts, switches = [], []
        start = switch = 0
        for _ in range(self.lsim_phase_retards.shape[1]):
            switches.append(switch)
            start = max(start, switch + self.phase_settle_samples)
            for _ in range(self.lsim_phases):
                starts.append(start)
                start += period_samples
            switch = starts[-1] + camera_off  # light has ended
        total_samples = start + 1  # ends with both lines low

        digital = {name: np.zeros(total_samples, dtype=np.uint8) for name in ("slm", "camera")}
        for first in starts:
            digital["slm"][first + trigger:first + trigger + self.trigger_pulse_samples] = 1
            digital["camera"][first + camera_on:first + camera_off] = 1

        retarder = np.repeat(self.lsim_phase_retards, np.diff(switches + [total_samples]), axis=1)
        timing = {"exposure_time": (camera_off - camera_on) / rate, "raw_image_time": period_samples / rate,
                  "total_time": total_samples / rate, "frames": len(starts)}
        return self._write_format(digital, retarder, timing)

    def generate_sim_scan(self, sequence="C"):
        """One linear SIM set per z position of the piezo. The piezo moves during the settling time of the first angle."""
        digital_triggers, digital_channels, retarder, retarder_channels = self.generate_sim_triggers(sequence)
        nz = self.piezo_scan_pos[2]
        # hold every set until the piezo has settled
        lead = max(self.return_samples - self.phase_settle_samples, 0)
        digital_triggers = np.tile(np.pad(digital_triggers, ((0, 0), (lead, 0))), (1, nz))
        retarder = np.tile(np.pad(retarder, ((0, 0), (lead, 0)), mode="edge"), (1, nz))
        piezo_triggers = np.repeat(self.piezo_scan_positions[2], digital_triggers.shape[1] // nz)
        self.frames *= nz
        return digital_triggers, digital_channels, retarder, retarder_channels, piezo_triggers, [2], nz

    def nlsim_raw_image(self, protein="rsegfp2"):
        """SLM trigger times, camera window and period (s) of one raw image."""
        triggers = []
        clock = 0.0
        light_start = self.slm_delay_time + self.slm_start_time  # after a trigger
        for step, images in self.nlsim_images.items():
            sequence, pairs = self.nlsim_proteins[protein][step]
            frame = self.nlsim_light_times[sequence] + self.nlsim_dark_time
            for _ in range(images):
                if step == "read":
                    # keep the camera closed until the off image has ended
                    clock += max(0.0, self.initial_time - light_start)
                    camera_on = clock + light_start - self.initial_time
                triggers.append(clock)
                clock += self.slm_delay_time + 2 * pairs * frame
                image_end = clock
                clock += self.nlsim_gap_time
            clock += self.nlsim_delays[step]
        # readout light ends slightly before its last frame does
        camera_off = image_end - self.nlsim_dark_time + self.slm_start_time
        # the next raw image waits for the SLM and for the camera transfer or readout
        return triggers, (camera_on, camera_off), max(clock, camera_off + max(self.transfer_time, self.standby_time))

    def generate_nlsim_triggers(self, protein="rsegfp2"):
        """Waveforms of one NL-SIM set for "rsegfp2", "dronpa2" or "skylanns".

        Returns
            digital triggers, shape (3, samples), and their channels: SLM, Revealer, Hamamatsu
            nlsim_phase_retards as voltages, shape (2, samples), one column per angle, and their channels
        and sets exposure_time, cycle_time (one raw image) and frames.

        The camera line is high for the whole exposure: it rises initial_time before the
        readout illumination window and falls when that ends.
        frame_time and slm_total_time are not used.
        """
        if protein not in self.nlsim_proteins:
            raise ValueError(f"protein must be one of {list(self.nlsim_proteins)}")
        rate = self.sample_rate
        triggers, camera, period = self.nlsim_raw_image(protein)
        period_samples = int(np.ceil(period * rate))
        camera_on, camera_off = (int(np.ceil(t * rate)) for t in camera)

        # first sample of every raw image, and of every retarder voltage
        starts, switches = [], []
        start = switch = 0
        for _ in range(self.nlsim_phase_retards.shape[1]):
            switches.append(switch)
            start = max(start, switch + self.phase_settle_samples)
            for _ in range(self.nlsim_phases):
                starts.append(start)
                start += period_samples
            switch = starts[-1] + camera_off  # readout light has ended
        total_samples = start + 1  # ends with both lines low

        digital = {name: np.zeros(total_samples, dtype=np.uint8) for name in ("slm", "camera")}
        for first in starts:
            for t in triggers:
                i = first + int(np.ceil(t * rate))
                digital["slm"][i:i + self.trigger_pulse_samples] = 1
            digital["camera"][first + camera_on:first + camera_off] = 1

        retarder = np.repeat(self.nlsim_phase_retards, np.diff(switches + [total_samples]), axis=1)
        timing = {"exposure_time": (camera_off - camera_on) / rate, "raw_image_time": period_samples / rate,
                  "total_time": total_samples / rate, "frames": len(starts)}
        return self._write_format(digital, retarder, timing)


def convert_list(arrays):
    if len(arrays) == 1:
        return arrays[0]
    else:
        return np.array(arrays)


def smooth_ramp(start, end, samples, curve_half=0.02):
    n = int(curve_half * samples)
    x = np.linspace(0, np.pi / 2, n, endpoint=True)
    signal_first_half = np.sin(x) * (end - start) / np.sin(np.pi / 2) + start
    signal_second_half = np.full(samples - n, end)
    return np.concatenate((signal_first_half, signal_second_half), dtype=np.float16)


def shift_array(arr, shift_length, fill=None, direction='backward'):
    if len(arr) == 0 or shift_length == 0:
        return arr
    shifted_array = np.empty_like(arr)
    shift_length = abs(shift_length) % len(arr)
    if fill is not None:
        last_element = fill
    else:
        if direction == 'forward':
            last_element = arr[0]
        elif direction == 'backward':
            last_element = arr[-1]
    if direction == 'forward':
        if shift_length < len(arr):
            shifted_array[shift_length:] = arr[:-shift_length]
        shifted_array[:shift_length] = last_element
    elif direction == 'backward':
        if shift_length < len(arr):
            shifted_array[:-shift_length] = arr[shift_length:]
        shifted_array[-shift_length:] = last_element
    return shifted_array


def safe_divide(numerator, denominator):
    try:
        return numerator / denominator
    except ZeroDivisionError:
        return 0
