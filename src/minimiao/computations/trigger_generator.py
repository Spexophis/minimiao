# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import math

import numpy as np

from minimiao import logger


class TriggerSequence:
    # Digital timing channels (index into digital_starts / digital_ends, and the
    # DAQ digital output line Dev1/port0/line<n>): 0 = 405, 1 = 488 off-switching
    # (488 #0), 2 = 488 readout (488 #1), 3 = 561 readout (second colour, used
    # like the 488 readout), 4 = APD (DO line enabling the APD; its TTL window is
    # the detection window).
    LASER_CHS = (0, 1, 2, 3)
    APD_CH = 4
    # the PMT has no TTL window of its own: it is gated with the APD window
    PMT_CH = APD_CH
    # False when no PMT is used (kept for callers; the PMT gate is the APD gate)
    pmt_enabled = True
    # Point scan: compensate the galvo lag (first-order closed loop, bandwidth
    # galvo.gs.closed_loop_bandwidth_Hz): run at scan speed for run_in_tau time
    # constants before the first pixel and read each pixel one time constant late.
    point_scan_lag_compensation = True
    point_scan_run_in_tau = 4.0
    # RESOLFT scan: hold the mirror on the first pixel of each line for this many
    # galvo time constants after the flyback (the y step moves into the flyback),
    # and optionally wait at the start of every pixel cycle (lasers off) after the
    # galvo step. resolft_line_pad: samples after the last pixel of each line.
    resolft_line_settle_tau = 5.0
    resolft_pixel_settle_tau = 0.0
    resolft_line_pad = 0
    # samples before the first pixel of a RESOLFT frame: move from the frame's end
    # position (last line) to the first pixel, then hold (so repeated frames in
    # live video join smoothly and a frame starting from rest settles first)
    resolft_frame_lead = 0
    # PSF section scan (XZ / YZ): wait after each piezo move to the next plane
    section_piezo_settle_s = 0.02
    # live PSF section: the piezo runs at the sweep speed this long before the first plane
    section_live_run_in_s = 0.03
    # Geometry of the last generated scan, for reconstruction and display:
    # image shape (lines, pixels), samples after each line / before the first
    # line (pixel-cycle scans), and the display axes (values and labels).
    scan_shape = (0, 0)
    scan_line_pad = 0
    scan_frame_lead = 0
    # Line repetition: every line is scanned line_repetition times in a row (the
    # image is their mean, the count traces keep every pass). scan_line_rep is
    # the value of the last generated scan, scan_repeat_pad its samples between
    # two passes of a line (scan_line_pad: after the last pass).
    line_repetition = 1
    scan_line_rep = 1
    scan_repeat_pad = 0
    display_axes = (None, None, "X Position", "V", "Y Position", "V")

    # Galvo scan calibration (scan_calibration.ScanCorrector) or None. With it,
    # every galvo waveform is built in nominal volts (an ideal scanner: linear,
    # perpendicular axes, the same um per volt on X and Y) and turned into the
    # command volts by the calibration just before it is returned, relative to
    # the scan centre: the centre (galvo origin, set by the optical alignment)
    # stays at its exact volts and the scan around it is corrected. The image
    # axes are then in um from the centre.
    scan_corrector = None

    def _set_scan_geometry(self, n_lines, n_pixels, line_pad=0, frame_lead=0, axes=None, repeat_pad=None):
        self.scan_shape = (int(n_lines), int(n_pixels))
        self.scan_line_pad = int(line_pad)
        self.scan_frame_lead = int(frame_lead)
        self.scan_line_rep = self._n_line_rep()
        self.scan_repeat_pad = int(line_pad if repeat_pad is None else repeat_pad)
        if axes is None:
            unit = "V" if self.scan_corrector is None else "um"
            axes = (self._lateral_axis(self.dot_pos[0], 0), self._lateral_axis(self.dot_pos[1], 1),
                    "X Position", unit, "Y Position", unit)
        self.display_axes = axes

    def _n_line_rep(self):
        return max(int(self.line_repetition), 1)

    def _lateral_axis(self, volts, axis):
        """Image axis of a galvo scan direction: volts, or with the calibration
        um from the scan centre."""
        if self.scan_corrector is None:
            return volts
        return self.scan_corrector.scale_um_per_v * (np.asarray(volts, dtype=float) - float(self.galvo_origins[axis]))

    def _galvo_out(self, seqs):
        """Galvo waveforms (rows: galvo X, galvo Y) in nominal volts -> command
        volts, through the calibration relative to the scan centre (which stays
        exact)."""
        if self.scan_corrector is None:
            return seqs
        seqs = np.asarray(seqs, dtype=float)
        if seqs.ndim != 2 or seqs.shape[0] != 2:
            raise ValueError("The scan calibration needs the waveforms of both galvos")
        cor = self.scan_corrector
        # the image pixels (not the turn-arounds) should be inside the calibrated field
        px = [float(np.min(self.dot_pos[0])), float(np.max(self.dot_pos[0]))] if self.dot_pos[0].size else [0.0]
        py = [float(np.min(self.dot_pos[1])), float(np.max(self.dot_pos[1]))] if self.dot_pos[1].size else [0.0]
        corners = np.array([(x, y) for x in px for y in py])
        if np.any(cor.outside(corners[:, 0], corners[:, 1])):
            self.logg.warning("Scan leaves the calibrated field "
                              f"(X {cor.lo[0]:.3f} .. {cor.hi[0]:.3f} V, Y {cor.lo[1]:.3f} .. {cor.hi[1]:.3f} V): "
                              "outside it only the field-centre scale and axis angle are corrected")
        ox, oy = (float(o) for o in self.galvo_origins)
        cx, cy = cor.command(ox, oy)
        vx, vy = cor.command(seqs[0], seqs[1])
        vx, vy = vx - float(cx) + ox, vy - float(cy) + oy
        v_max = float(self.galvo.gs.max_command_voltage_v)
        if max(np.max(np.abs(vx)), np.max(np.abs(vy))) > v_max:
            raise ValueError(f"Calibrated galvo commands exceed +-{v_max:g} V; reduce the scan range")
        return np.array([vx, vy])

    def _galvo_tau_samples(self, n_tau):
        """``n_tau`` galvo time constants (closed-loop bandwidth model) in samples."""
        if n_tau <= 0:
            return 0
        tau_s = 1.0 / (2 * np.pi * float(self.galvo.gs.closed_loop_bandwidth_Hz))
        return int(np.ceil(n_tau * tau_s * self.sample_rate))

    def _point_scan_lag_samples(self):
        """(run-in, lag) samples for build_scan; (0, 0) without compensation."""
        if not self.point_scan_lag_compensation:
            return 0, 0
        tau_s = 1.0 / (2 * np.pi * float(self.galvo.gs.closed_loop_bandwidth_Hz))
        lag = int(round(tau_s * self.sample_rate))
        return int(round(self.point_scan_run_in_tau * tau_s * self.sample_rate)), lag

    def __init__(self, galvo, sample_rate=200e3, logg=None):
        self.galvo = galvo
        self.logg = logg or logger.setup_logging()
        # daq
        self.sample_rate = sample_rate  # Hz
        # digital triggers
        # 405, 488 off, 488 readout, 561 readout, APD window (s)
        self.digital_starts = [0.00000, 0.00025, 0.0008, 0.0008, 0.0008]
        self.digital_ends = [0.00020, 0.00075, 0.001, 0.001, 0.001]
        self.digital_starts = [int(digital_start * self.sample_rate) for digital_start in self.digital_starts]
        self.digital_ends = [int(digital_end * self.sample_rate) for digital_end in self.digital_ends]
        # galvo scanner
        self.galvo_ramp_time = 300  # ~300 us
        self.galvo_ramp_time_samples = round(self.galvo_ramp_time * 1e-6 * self.sample_rate)
        self.galvo_step_response = 400  # ~325 us
        self.galvo_step_response_samples = round(self.galvo_step_response * 1e-6 * self.sample_rate)
        self.galvo_return_time = 300  # ~500 us
        self.galvo_return_samples = round(self.galvo_return_time * 1e-6 * self.sample_rate)
        self.point_flyback_time = self.galvo_return_time  # confocal line flyback, us
        self.galvo_origins = [0.0, -0.1]  # V
        self.galvo_ranges = [0.1, 0.2]  # V
        self.galvo_offsets = [-0.0, 0.0]  # V
        self.galvo_starts = [o_ - r_ / 2 for (o_, r_) in zip(self.galvo_origins, self.galvo_ranges)]
        self.galvo_stops = [o_ + r_ / 2 for (o_, r_) in zip(self.galvo_origins, self.galvo_ranges)]
        self.dot_steps = [0.02, 0.04]  # volts
        self.dot_pos = [np.arange(dot_start, galvo_stop, dot_step) for (dot_start, galvo_stop, dot_step) in
                        zip(self.galvo_starts, self.galvo_stops, self.dot_steps)]
        self.galvo_scan_pos = [dps.size for dps in self.dot_pos]
        self.galvo_fast_axis = 0
        # piezo scanner
        self.piezo_conv_factor = 10.
        self.piezo_step = 0.04
        self.piezo_range = 1.0
        self.piezo_position = 50.
        self.piezo_return_time = 0.04  # ~40 ms
        self.piezo_step = self.piezo_step / self.piezo_conv_factor
        self.piezo_range = self.piezo_range / self.piezo_conv_factor
        self.piezo_position = self.piezo_position / self.piezo_conv_factor
        self.piezo_start = self.piezo_position - (self.piezo_range / 2)
        self.piezo_scan_pos = self._n_piezo_planes()
        self.piezo_scan_positions = self.piezo_start + self.piezo_step * np.arange(self.piezo_scan_pos)

    @property
    def piezo_return_samples(self) -> int:
        """Piezo move time between planes in samples (follows the GUI return time and the sample rate)."""
        return int(np.ceil(self.piezo_return_time * self.sample_rate))

    def _n_piezo_planes(self):
        """Planes from origin - range/2 to origin + range/2 in piezo steps (both ends included)."""
        if self.piezo_step <= 0:
            return 0
        return int(np.floor(self.piezo_range / self.piezo_step + 1e-9)) + 1

    def update_sampling_rate(self, sample_rate=None):
        if sample_rate is not None:
            self.sample_rate = sample_rate  # Hz

    def auto_galvo_times(self, ranges=None, steps=None, sample_rate=None):
        """Shortest galvo times (us) for a scan, from the galvo model.

        The moves are minimum-jerk curves, which must stay inside the galvo's
        command velocity / acceleration limits, and the galvo model's rules
        for settling are kept (the limits _validate checks):

        - confocal ramp: 2 x the bang-bang time across the fast-axis field,
          and long enough to reach the scan speed at the acceleration limit;
        - confocal flyback: 2.5 x the bang-bang time of the flyback swing
          (transit + settling);
        - RESOLFT pixel step: 2.5 x the mirror's small-step response;
        - RESOLFT line return: 2.5 x the bang-bang time across the line.

        With the scan calibration the command swing is larger than the
        nominal one on some axes; the times are for the larger swing.
        Returns {"ramp", "flyback", "step", "return"} in whole us.
        """
        gs = self.galvo.gs
        ranges = [abs(float(r)) for r in (self.galvo_ranges if ranges is None else ranges)]
        steps = [abs(float(st)) for st in (self.dot_steps if steps is None else steps)]
        sr = float(self.sample_rate if sample_rate is None else sample_rate)
        k = 1.0
        if self.scan_corrector is not None:  # nominal -> command volts, worst axis
            k = float(np.max(np.abs(self.scan_corrector.lin).sum(axis=1)))
        ranges, steps = [r * k for r in ranges], [st * k for st in steps]
        deg = gs.deg_per_volt_mechanical
        a_max, v_max = gs.max_command_accel_V_per_us2, gs.max_command_velocity_V_per_us

        def min_jerk(d):  # rest-to-rest minimum-jerk move of d volts inside the limits
            return max(math.sqrt(5.7735 * d / a_max), 1.875 * d / v_max) if d > 0 else 0.0

        settle = 2.5 * gs.motor.step_response_3mm_mirror_us
        fast = ranges[0]
        v_scan = steps[0] * sr * 1e-6  # V/us
        ramp = max(2.0 * gs.min_step_time_us(fast * deg), v_scan / a_max, 1e6 / sr)
        flyback = max(2.5 * gs.min_step_time_us(2.0 * fast * deg), min_jerk(fast), settle)
        step = max(settle, min_jerk(max(steps)))
        ret = max(2.5 * gs.min_step_time_us(max(ranges) * deg), min_jerk(max(ranges)), step)
        return {name: int(math.ceil(t)) for name, t in
                (("ramp", ramp), ("flyback", flyback), ("step", step), ("return", ret))}

    def update_galvo_scan_parameters(self, origins=None, ranges=None, foci=None, offsets=None, returns=None):
        """Scan field (origins, ranges, pixel steps, offsets: volts). The galvo
        times are set automatically to the shortest safe values
        (auto_galvo_times); ``returns`` is accepted for old callers and ignored."""
        original_values = {"galvo_origins": self.galvo_origins, "galvo_ranges": self.galvo_ranges,
                           "galvo_starts": self.galvo_starts, "galvo_stops": self.galvo_stops,
                           "galvo_offset": self.galvo_offsets, "dot_steps": self.dot_steps, "dot_pos": self.dot_pos,
                           "galvo_return_time": self.galvo_return_time, "galvo_step_response": self.galvo_step_response,
                           "point_flyback_time": self.point_flyback_time, "galvo_ramp_time": self.galvo_ramp_time}
        try:
            if origins is not None:
                self.galvo_origins = origins
            if ranges is not None:
                self.galvo_ranges = ranges
            if foci is not None:
                self.dot_steps = foci
            if offsets is not None:
                self.galvo_offsets = offsets
            times = self.auto_galvo_times()
            self.galvo_ramp_time, self.point_flyback_time = times["ramp"], times["flyback"]
            self.galvo_step_response, self.galvo_return_time = times["step"], times["return"]
            self.galvo_starts = [o_ - r_ / 2 for (o_, r_) in zip(self.galvo_origins, self.galvo_ranges)]
            self.galvo_stops = [o_ + r_ / 2 for (o_, r_) in zip(self.galvo_origins, self.galvo_ranges)]
            self.dot_pos = [np.arange(dot_start, galvo_stop, dot_step) for (dot_start, galvo_stop, dot_step) in
                            zip(self.galvo_starts, self.galvo_stops, self.dot_steps)]
            self.galvo_scan_pos = [dps.size for dps in self.dot_pos]
            self.galvo_ramp_time_samples = round(self.galvo_ramp_time * 1e-6 * self.sample_rate)
            self.galvo_step_response_samples = round(self.galvo_step_response * 1e-6 * self.sample_rate)
            self.galvo_return_samples = round(self.galvo_return_time * 1e-6 * self.sample_rate)
            # the point scan compensates the galvo lag (its phase lag is then no distortion)
            self.galvo.lag_compensated = bool(self.point_scan_lag_compensation)
            self.galvo.set_params(sample_rate_hz=self.sample_rate,
                                  start_s=self.galvo_starts, pixel_s=self.dot_steps, pixels_lines=self.galvo_scan_pos,
                                  t_ramp_us=self.galvo_ramp_time, t_flyback_us=self.point_flyback_time,
                                  t_settle_us=self.galvo_step_response)
        except ValueError as e:
            for attr, value in original_values.items():
                setattr(self, attr, value)
            self.logg.error(f"Galvo scan parameters not accepted ({e}); the previous ones are kept")
            return

    def update_piezo_scan_parameters(self, piezo_range=None, piezo_step=None, piezo_position=None, piezo_return_time=None):
        original_values = {"piezo_ranges": self.piezo_range, "piezo_steps": self.piezo_step,
                           "piezo_positions": self.piezo_position, "piezo_return_time": self.piezo_return_time}
        try:
            if piezo_range is not None:
                self.piezo_range = piezo_range / self.piezo_conv_factor
            if piezo_step is not None:
                self.piezo_step = piezo_step / self.piezo_conv_factor
            if piezo_position is not None:
                self.piezo_position = piezo_position / self.piezo_conv_factor
            if piezo_return_time is not None:
                self.piezo_return_time = piezo_return_time

            self.piezo_start = self.piezo_position - (self.piezo_range / 2)
            self.piezo_scan_pos = self._n_piezo_planes()
            self.piezo_scan_positions = self.piezo_start + self.piezo_step * np.arange(self.piezo_scan_pos)
        except ValueError:
            for attr, value in original_values.items():
                setattr(self, attr, value)
            self.logg.info("Piezo scanning parameters reverted to original values.")
            return

    def update_digital_parameters(self, digital_starts=None, digital_ends=None):
        if digital_starts is not None:
            self.digital_starts = digital_starts
        if digital_ends is not None:
            self.digital_ends = digital_ends
        self.digital_starts = [int(round(digital_start * self.sample_rate)) for digital_start in self.digital_starts]
        self.digital_ends = [int(round(digital_end * self.sample_rate)) for digital_end in self.digital_ends]

    def generate_digital_triggers(self, lasers):
        """
        One pixel cycle of digital triggers.

        Returns
        -------
        digital_triggers : (n_lasers + 1, cycle) the laser TTLs, then the APD
                           enable line (high while any laser is on)
        digital_channels : DAQ digital lines of those rows (lasers + APD_CH)
        detector_gates   : (2, cycle) detection windows, row 0 APD, row 1 PMT
        dwell_samples    : [APD, PMT] gated samples per pixel
        """
        lasers = list(lasers)
        digital_channels = lasers + [self.APD_CH]
        gate_chs = [self.APD_CH, self.PMT_CH]  # APD and PMT: the same detection window
        cycle_samples = max(self.digital_ends[i] for i in lasers + gate_chs)
        laser_triggers = np.zeros((len(lasers), cycle_samples), dtype=np.uint8)
        for ln, ch in enumerate(lasers):
            laser_triggers[ln, self.digital_starts[ch]:self.digital_ends[ch]] = 1
        apd_enable = (laser_triggers.sum(axis=0) > 0).astype(np.uint8)
        digital_triggers = np.vstack((laser_triggers, apd_enable[None, :]))
        detector_gates = np.zeros((2, cycle_samples), dtype=np.uint8)
        dwell_samples = []
        for row, ch in enumerate(gate_chs):
            detector_gates[row, self.digital_starts[ch]:self.digital_ends[ch]] = 1
            dwell_samples.append(int(detector_gates[row].sum()))
        return digital_triggers, digital_channels, detector_gates, dwell_samples

    def generate_digital_triggers_for_galvo_scan(self, lasers):
        """One galvo-stepped pixel cycle: [pixel settle (lasers off)] + TTL cycle +
        galvo step to the next pixel (lasers off)."""
        digital_triggers, chs, gates, dws = self.generate_digital_triggers(lasers)
        settle = self._galvo_tau_samples(self.resolft_pixel_settle_tau)
        if settle:
            digital_triggers = np.pad(digital_triggers, ((0, 0), (settle, 0)))
            gates = np.pad(gates, ((0, 0), (settle, 0)))
        cycle_samples = digital_triggers.shape[1] + self.galvo_step_response_samples
        compensate_sequence = np.zeros((digital_triggers.shape[0], self.galvo_step_response_samples))
        digital_triggers = np.concatenate((digital_triggers, compensate_sequence), axis=1)
        compensate_sequence = np.zeros((gates.shape[0], self.galvo_step_response_samples))
        gates = np.concatenate((gates, compensate_sequence), axis=1)
        return digital_triggers, chs, cycle_samples, gates, dws

    def generate_resolft_scan_2d(self, lasers):
        """Galvo-stepped RESOLFT frame. ``gates`` has 2 rows (APD, PMT) and
        ``dwl`` the gated samples per pixel of each."""
        digital_triggers, dig_chs, cycle_samples, gates, dwl = self.generate_digital_triggers_for_galvo_scan(lasers)
        pos = 1
        gv_chs = []
        for i, nps in enumerate(self.galvo_scan_pos):
            if nps > 0:
                pos *= nps
                gv_chs.append(i)
        if len(gv_chs) == 0:
            raise Exception("Error: zero piezo scan step")
        galvo_sequences = [np.empty((0,)) for _ in range(len(gv_chs))]
        step_t = np.arange(self.galvo_step_response_samples) * 1e6 / self.sample_rate
        step_curve, _, _ = self.galvo.get_trajectory(step_t, p0=0, v0=0, p1=self.dot_steps[0], v1=0)
        step_up = np.zeros(digital_triggers.shape[1])
        step_up[-self.galvo_step_response_samples:] = step_curve
        n, pch = 0, 0
        galvo_sequences[n] = np.repeat(self.dot_pos[pch], digital_triggers.shape[1]) + np.tile(step_up, self.galvo_scan_pos[0])
        # line end: x flyback (return), then hold on the first pixel for line_settle samples
        line_settle = self._galvo_tau_samples(self.resolft_line_settle_tau)
        offset_samples = max(self.galvo_return_samples - self.galvo_step_response_samples, 0) + line_settle
        self.resolft_line_pad = offset_samples
        galvo_sequences[n] = np.pad(galvo_sequences[n], (0, offset_samples), mode="constant",
                                    constant_values=galvo_sequences[n][0])
        return_t = np.arange(self.galvo_return_samples) * 1e6 / self.sample_rate
        return_curve, _, _ = self.galvo.get_trajectory(return_t, p0=self.dot_pos[pch][-1], v0=0, p1=self.dot_pos[pch][0], v1=0)
        r_end = galvo_sequences[n].size - line_settle
        galvo_sequences[n][r_end - self.galvo_return_samples:r_end] = return_curve
        digital_triggers = np.tile(digital_triggers, self.galvo_scan_pos[pch])
        gates = np.tile(gates, self.galvo_scan_pos[pch])
        digital_triggers = np.pad(digital_triggers, ((0, 0), (0, offset_samples)), mode="constant", constant_values=0)
        gates = np.pad(gates, ((0, 0), (0, offset_samples)), mode="constant", constant_values=0)
        # line repetition: the whole line (with its flyback) again, y held; y steps after the last pass
        rep = self._n_line_rep()
        if rep > 1:
            galvo_sequences[0] = np.tile(galvo_sequences[0], rep)
            digital_triggers = np.tile(digital_triggers, rep)
            gates = np.tile(gates, rep)
        n, pch = 1, 1
        galvo_sequences[n] = np.repeat(self.dot_pos[pch], digital_triggers.shape[1])
        step_curve, _, _ = self.galvo.get_trajectory(step_t, p0=0, v0=0, p1=self.dot_steps[1], v1=0)
        step_up = np.zeros(digital_triggers.shape[1])
        # y step to the next line during the x flyback, before the line-start hold
        y_end = step_up.size - line_settle
        step_up[y_end - self.galvo_step_response_samples:y_end] = step_curve
        step_up[y_end:] = self.dot_steps[1]
        galvo_offset_y = np.linspace(0, self.galvo_offsets[1], digital_triggers.shape[1] // rep)
        galvo_offset_y = np.tile(galvo_offset_y, self.galvo_scan_pos[1] * rep)
        galvo_sequences[n] += galvo_offset_y + np.tile(step_up, self.galvo_scan_pos[1])
        galvo_offset_x = np.linspace(0, self.galvo_offsets[0], self.galvo_scan_pos[1])
        galvo_offset_x = np.repeat(galvo_offset_x, galvo_sequences[0].shape[0])
        galvo_sequences[0] = np.tile(galvo_sequences[0], self.galvo_scan_pos[pch])
        galvo_sequences[0] += galvo_offset_x
        digital_triggers = np.tile(digital_triggers, self.galvo_scan_pos[pch])
        gates = np.tile(gates, self.galvo_scan_pos[pch])
        # the last line does not step y to a further line: the frame ends on the last line
        galvo_sequences[n][-step_up.size:] -= step_up
        # frame lead-in: move from the frame's end position to the first pixel, then hold
        lead_x, lead_y = self._frame_lead_in(galvo_sequences[0][-1], galvo_sequences[n][-1],
                                             galvo_sequences[0][0], galvo_sequences[n][0], line_settle)
        self.resolft_frame_lead = lead_x.size
        galvo_sequences[0] = np.concatenate((lead_x, galvo_sequences[0]))
        galvo_sequences[n] = np.concatenate((lead_y, galvo_sequences[n]))
        digital_triggers = np.pad(digital_triggers, ((0, 0), (lead_x.size, 0)))
        gates = np.pad(gates, ((0, 0), (lead_x.size, 0)))
        self._set_scan_geometry(self.galvo_scan_pos[1], self.galvo_scan_pos[0],
                                self.resolft_line_pad, self.resolft_frame_lead)
        galvo_out = convert_list(galvo_sequences, self.galvo_fast_axis)
        if len(gv_chs) == 2:
            galvo_out = self._galvo_out(galvo_out)
        elif self.scan_corrector is not None:
            raise ValueError("RESOLFT scan with one galvo axis: the scan calibration needs both")
        return digital_triggers, galvo_out, dig_chs, gv_chs, pos, gates, dwl

    def generate_section_scan_live(self, lasers, axis=0):
        """
        Fast PSF cross-section (XZ for ``axis`` 0, YZ for 1) for live viewing
        and alignment: confocal point-scan lines (one DAQ sample per pixel,
        lasers and detectors gated on during the line, galvo lag compensated)
        along ``axis``, one line (``line_repetition`` passes) per z plane, the other
        galvo at its origin.
        The piezo ramps slowly and continuously through the planes (it passes
        each plane's z in the middle of that plane's passes), so there is no
        step-and-settle per plane; a frame lead-in brings it back smoothly to
        the first plane. Frames take tens of ms instead of seconds.

        Returns digital_triggers, analog (galvo x, galvo y, piezo), dig_chs,
        [0, 1, 2], pixels, gates (APD, PMT). Point-scan reconstruction
        (one gate sample per pixel); the image is (z planes, pixels).
        """
        if axis not in (0, 1):
            raise ValueError("axis must be 0 (XZ) or 1 (YZ)")
        lat = np.asarray(self.dot_pos[axis], dtype=float)
        nx = lat.size
        z_v = np.atleast_1d(np.asarray(self.piezo_scan_positions, dtype=float))
        nz = z_v.size
        if nx < 2 or nz < 1:
            raise ValueError(f"Section scan needs >= 2 pixels along the axis and >= 1 z plane (got {nx}, {nz})")
        if z_v.min() < 0 or z_v.max() > 10:
            raise ValueError("Section scan z planes are outside the piezo range (0 .. 10 V)")
        g = self.galvo
        orig = (g.n_pixels, g.n_lines, g.pixel_sx, g.pixel_sy, g.pixel_vx, g.pixel_vy)
        orig_t = (g.t_ramp_us, g.t_flyback_us, g.t_settle_us)
        # galvo times for the scanned axis (it may be longer than the X field)
        times = self.auto_galvo_times(ranges=[self.galvo_ranges[axis]] * 2, steps=[self.dot_steps[axis]] * 2)
        try:  # one point-scan line along the axis
            g.set_params(sample_rate_hz=None, start_s=(self.galvo_starts[axis], self.galvo_origins[1 - axis]),
                         pixel_s=(self.dot_steps[axis], self.dot_steps[1 - axis]), pixels_lines=(nx, 1),
                         t_ramp_us=times["ramp"], t_flyback_us=times["flyback"], t_settle_us=times["step"])
            fast, _, gate = g.build_scan(*self._point_scan_lag_samples())
        finally:
            n_pixels, n_lines, px, py, vx, vy = orig
            g.set_params(sample_rate_hz=None, start_s=(px, py), pixel_s=(vx, vy), pixels_lines=(n_pixels, n_lines),
                         t_ramp_us=orig_t[0], t_flyback_us=orig_t[1], t_settle_us=orig_t[2])
        rep = self._n_line_rep()
        fast, gate = np.tile(fast, rep), np.tile(gate, rep)  # one plane: all passes of its line
        L = fast.size
        on = np.flatnonzero(gate)
        mid = 0.5 * (on[0] + on[-1])  # middle of the read pixels within a plane
        # piezo: a continuous ramp through the planes, at plane k's z in the middle of line k
        t = np.arange(nz * L, dtype=float)
        z_ramp = np.interp(t, mid + L * np.arange(nz), z_v) if nz > 1 else np.full(t.size, z_v[0])
        if nz > 1:  # keep the slope beyond the first / last line centre
            slope = (z_v[-1] - z_v[0]) / ((nz - 1) * L)
            z_ramp = z_v[0] + slope * (t - mid)
        # frame lead-in (lasers off, galvo at the line start): piezo back smoothly, then
        # a run-in at the sweep speed before the first plane, so the piezo already
        # follows with a constant lag there (from rest it would lag less at first and
        # stretch the first planes)
        run_in = int(round(self.section_live_run_in_s * self.sample_rate)) if nz > 1 else 0
        z_run = z_ramp[0] - (slope * np.arange(run_in, 0, -1) if run_in else np.zeros(0))
        z_end, z_start = float(z_ramp[-1]), float(z_run[0]) if run_in else float(z_ramp[0])
        n_ret = max(int(self.piezo_return_samples), 2)
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(1, n_ret + 1) / n_ret))
        lead_z = np.r_[z_end + (z_start - z_end) * ramp, z_run]
        lead = lead_z.size
        lat_seq = np.r_[np.full(lead, fast[0]), np.tile(fast, nz)]
        z_seq = np.clip(np.r_[lead_z, z_ramp], 0.0, 10.0)
        hold = np.full(lat_seq.size, float(self.galvo_origins[1 - axis]))
        galvo = self._galvo_out(np.array([lat_seq, hold] if axis == 0 else [hold, lat_seq]))
        analog = np.vstack((galvo, z_seq))
        gate_f = np.r_[np.zeros(lead), np.tile(gate, nz)].astype(np.uint8)
        dig_chs = list(lasers) + [self.APD_CH]
        digital_triggers = np.array([gate_f for _ in dig_chs])
        gates = np.array([gate_f, gate_f])
        name = "X" if axis == 0 else "Y"
        self._set_scan_geometry(nz, nx, axes=(self._lateral_axis(lat, axis), z_v * self.piezo_conv_factor,
                                              f"{name} Position", "V" if self.scan_corrector is None else "um",
                                              "Z", "um"))
        return digital_triggers, analog, dig_chs, [0, 1, 2], nx * nz, gates

    def generate_section_scan(self, lasers, axis=0):
        """
        PSF cross-section scan: XZ (``axis`` 0) or YZ (``axis`` 1), for aligning
        and characterising the focal spot or the doughnut.

        Same pixel cycle as ``generate_resolft_scan_2d``: the laser / detector TTL
        cycle, then the galvo step to the next pixel (lasers off). A line steps
        the galvo along ``axis`` through its scan positions; the other galvo
        stays at its origin. After each line the galvo flies back while the
        piezo moves to the next z plane (piezo_scan_positions, from the GUI z
        origin / range / step), then both settle. The frame starts with a
        lead-in that brings the piezo back to the first plane, so repeated
        frames (live video) join smoothly.

        Returns digital_triggers, analog_sequences (galvo x, galvo y, piezo),
        dig_chs, analog_chs [0, 1, 2], pixels, gates (APD, PMT), dwell per
        pixel (APD, PMT). The image is (z planes, pixels along ``axis``).
        """
        if axis not in (0, 1):
            raise ValueError("axis must be 0 (XZ) or 1 (YZ)")
        dtr_c, dig_chs, _, gates_c, dwl = self.generate_digital_triggers_for_galvo_scan(lasers)
        cyc = dtr_c.shape[1]
        n_step = self.galvo_step_response_samples
        lat = np.asarray(self.dot_pos[axis], dtype=float)
        nx = lat.size
        z_v = np.atleast_1d(np.asarray(self.piezo_scan_positions, dtype=float))
        nz = z_v.size
        if nx < 2 or nz < 1:
            raise ValueError(f"Section scan needs >= 2 pixels along the axis and >= 1 z plane (got {nx}, {nz})")
        if z_v.min() < 0 or z_v.max() > 10:
            raise ValueError("Section scan z planes are outside the piezo range (0 .. 10 V)")
        sr = self.sample_rate
        # one line: hold each pixel for the TTL cycle, step to the next in the last n_step samples
        line = np.repeat(lat, cyc)
        step_t = np.arange(n_step) * 1e6 / sr
        for i in range(nx - 1):
            seg, _, _ = self.galvo.get_trajectory(step_t, p0=lat[i], v0=0, p1=lat[i + 1], v1=0)
            line[(i + 1) * cyc - n_step:(i + 1) * cyc] = seg
        # line end: galvo flyback and piezo move (in parallel), then both settle
        fly, _ = self._frame_lead_in(lat[-1], 0.0, lat[0], 0.0, 0)
        n_piezo = max(int(self.piezo_return_samples), 2)
        n_move = max(fly.size, n_piezo)
        settle = max(self._galvo_tau_samples(self.resolft_line_settle_tau),
                     int(round(self.section_piezo_settle_s * sr)))
        pad = n_move + settle
        # between two passes of a line (line repetition) z stays: galvo flyback and settling only
        rep = self._n_line_rep()
        fly_rep = np.r_[fly, np.full(self._galvo_tau_samples(self.resolft_line_settle_tau), lat[0])]
        r_pad = fly_rep.size
        fly = np.r_[fly, np.full(pad - fly.size, lat[0])]
        n_plane = rep * nx * cyc + (rep - 1) * r_pad  # samples of one plane before the move to the next
        ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(1, n_piezo + 1) / n_piezo)))  # smooth 0 -> 1
        lat_seq, z_seq = [], []
        for k in range(nz):
            lat_seq += [line, fly_rep] * (rep - 1) + [line, fly]
            z_next = z_v[k + 1] if k + 1 < nz else z_v[k]
            z_line = np.full(n_plane + pad, z_v[k])
            z_line[n_plane:n_plane + n_piezo] = z_v[k] + (z_next - z_v[k]) * ramp
            z_line[n_plane + n_piezo:] = z_next
            z_seq.append(z_line)
        # frame lead-in: piezo back from the last plane to the first (at the same speed as
        # the plane-to-plane moves, so it takes longer for a larger range), galvo on the first pixel
        z_step = np.abs(np.diff(z_v)).max() if nz > 1 else 0.0
        n_lead = n_piezo if z_step == 0 else max(n_piezo, int(np.ceil(n_piezo * abs(z_v[-1] - z_v[0]) / z_step)))
        ramp_lead = 0.5 * (1 - np.cos(np.pi * (np.arange(1, n_lead + 1) / n_lead)))
        lead_z = np.r_[z_v[-1] + (z_v[0] - z_v[-1]) * ramp_lead, np.full(settle, z_v[0])]
        lead = lead_z.size
        lat_seq = np.concatenate([np.full(lead, lat[0])] + lat_seq)
        z_seq = np.concatenate([lead_z] + z_seq)
        hold = np.full(lat_seq.size, float(self.galvo_origins[1 - axis]))
        galvo = [lat_seq, hold] if axis == 0 else [hold, lat_seq]
        galvo = self._galvo_out(convert_list(galvo, self.galvo_fast_axis))
        analog = np.vstack((galvo, z_seq))
        line_d, line_g = np.tile(dtr_c, nx), np.tile(gates_c, nx)
        line_d, line_g = (np.hstack([np.pad(a, ((0, 0), (0, r_pad)))] * (rep - 1) + [np.pad(a, ((0, 0), (0, pad)))])
                          for a in (line_d, line_g))
        digital_triggers = np.pad(np.tile(line_d, nz), ((0, 0), (lead, 0)))
        gates = np.pad(np.tile(line_g, nz), ((0, 0), (lead, 0)))
        name = "X" if axis == 0 else "Y"
        self._set_scan_geometry(nz, nx, pad, lead,
                                axes=(self._lateral_axis(lat, axis), z_v * self.piezo_conv_factor,
                                      f"{name} Position", "V" if self.scan_corrector is None else "um", "Z", "um"),
                                repeat_pad=r_pad)
        return digital_triggers, analog, dig_chs, [0, 1, 2], nx * nz, gates, dwl

    def _frame_lead_in(self, x0, y0, x1, y1, hold):
        """Minimum-jerk move (x0, y0) -> (x1, y1), at least galvo_return_samples long and
        lengthened until it is inside the galvo limits, followed by ``hold`` samples at (x1, y1)."""
        n = max(int(self.galvo_return_samples), 2)
        for _ in range(40):
            t = np.arange(n + 1) * 1e6 / self.sample_rate
            try:
                mx, _, _ = self.galvo.get_trajectory(t, p0=x0, v0=0, p1=x1, v1=0)
                my, _, _ = self.galvo.get_trajectory(t, p0=y0, v0=0, p1=y1, v1=0)
                break
            except ValueError:
                n = int(np.ceil(n * 1.2))
        else:
            raise ValueError("Cannot fit the frame lead-in move within the galvo limits")
        return np.r_[mx[1:], np.full(hold, x1)], np.r_[my[1:], np.full(hold, y1)]

    def generate_point_scan_2d(self, lasers):
        """Continuous galvo raster: lasers and the APD enable line follow the
        scan gate; both detector gates (APD, PMT) are the scan gate."""
        pos = 1
        gv_chs = []
        for i, nps in enumerate(self.galvo_scan_pos):
            if nps > 0:
                pos *= nps
                gv_chs.append(i)
        if len(gv_chs) == 0:
            raise Exception("Error: zero piezo scan step")
        galvo_sequences = [np.empty((0,)) for _ in range(len(gv_chs))]
        galvo_sequences[0], galvo_sequences[1], gate_ttl = self.galvo.build_scan(*self._point_scan_lag_samples(),
                                                                                 line_repeat=self._n_line_rep())
        digital_channels = list(lasers) + [self.APD_CH]
        digital_triggers = np.array([gate_ttl for _ in digital_channels])
        gates = np.array([gate_ttl, gate_ttl])
        self._set_scan_geometry(self.galvo_scan_pos[1], self.galvo_scan_pos[0])
        return (digital_triggers, self._galvo_out(convert_list(galvo_sequences, self.galvo_fast_axis)),
                digital_channels, gv_chs, pos, gates)

    def _generate_1d_galvo_point_scan(self, lasers, scan_axis: int):
        """
        1-D galvo point scan along ``scan_axis`` (0 = X, 1 = Y), the other galvo
        held at its origin; used for XZ / YZ planes in ``generate_point_scan_3d``.
        """
        if scan_axis not in (0, 1):
            raise ValueError("scan_axis must be 0 (X) or 1 (Y).")
        n_scan = self.galvo_scan_pos[scan_axis]
        if n_scan == 0:
            raise ValueError(f"galvo_scan_pos[{scan_axis}] is zero — no pixels on the scan axis.")
        orig = (self.galvo.n_pixels, self.galvo.n_lines, self.galvo.pixel_sx, self.galvo.pixel_sy,
                self.galvo.pixel_vx, self.galvo.pixel_vy)
        try:
            if scan_axis == 0:
                start_s = (self.galvo_starts[0], self.galvo_origins[1])
                pixel_s = (self.dot_steps[0], self.dot_steps[1])
            else:
                start_s = (self.galvo_origins[0], self.galvo_starts[1])
                pixel_s = (self.dot_steps[1], self.dot_steps[0])
            self.galvo.set_params(sample_rate_hz=None, start_s=start_s, pixel_s=pixel_s,
                                  pixels_lines=(n_scan, 1), t_ramp_us=None, t_flyback_us=None, t_settle_us=None)
            fast_axis, slow_axis, gate_ttl = self.galvo.build_scan(*self._point_scan_lag_samples(),
                                                                    line_repeat=self._n_line_rep())
            # Y scan: the fast axis drove the Y mirror, swap back to (X, Y)
            galvo_seqs = np.array([fast_axis, slow_axis] if scan_axis == 0 else [slow_axis, fast_axis])
        finally:
            n_pixels, n_lines, px, py, vx, vy = orig
            self.galvo.set_params(sample_rate_hz=None, start_s=(px, py), pixel_s=(vx, vy),
                                  pixels_lines=(n_pixels, n_lines), t_ramp_us=None, t_flyback_us=None,
                                  t_settle_us=None)
        dig_chs = list(lasers) + [self.APD_CH]
        digital_triggers = np.array([gate_ttl for _ in dig_chs])
        gates = np.array([gate_ttl, gate_ttl])
        return digital_triggers, self._galvo_out(galvo_seqs), dig_chs, [0, 1], n_scan, gates

    def generate_resolft_scan_3d(self, lasers):
        digital_triggers, galvo_seqs, dig_chs, gv_chs, xy_pos, gates, dwl = self.generate_resolft_scan_2d(lasers)

        n_z = self.piezo_scan_pos
        if n_z == 0:
            raise ValueError("No Z planes.")

        galvo_frame_samples = digital_triggers.shape[1]
        pad = self.piezo_return_samples

        if galvo_seqs.ndim == 1:
            galvo_seqs_padded = np.pad(galvo_seqs, (0, pad), mode='edge')
        else:
            galvo_seqs_padded = np.pad(galvo_seqs, ((0, 0), (0, pad)), mode='edge')
        digital_padded = np.pad(digital_triggers, ((0, 0), (0, pad)),
                                constant_values=0)
        gates_padded = np.pad(gates, ((0, 0), (0, pad)), constant_values=0)

        if galvo_seqs_padded.ndim == 1:
            galvo_seqs_3d = np.tile(galvo_seqs_padded, n_z)
        else:
            galvo_seqs_3d = np.tile(galvo_seqs_padded, (1, n_z))
        digital_3d = np.tile(digital_padded, n_z)
        gates_3d = np.tile(gates_padded, n_z)

        samples_per_z = galvo_frame_samples + pad
        piezo_seq = np.repeat(self.piezo_scan_positions, samples_per_z)

        total_pos = xy_pos * n_z
        return digital_3d, galvo_seqs_3d, piezo_seq, dig_chs, gv_chs, [0], total_pos, gates_3d, dwl

    def generate_point_scan_3d(self, lasers):
        n_z = self.piezo_scan_pos
        if n_z == 0:
            raise ValueError("piezo_scan_pos[0] is zero — no Z planes defined.")

        n_x = self.galvo_scan_pos[0]
        n_y = self.galvo_scan_pos[1]

        # Determine scan geometry from which galvo axes are active
        if n_x > 0 and n_y > 0:
            # Full XYZ raster: use standard 2-D galvo point scan per plane
            digital_triggers, galvo_seqs, dig_chs, gv_chs, xy_pos, gates = self.generate_point_scan_2d(lasers)

        elif n_x > 0:
            # XZ scan: X galvo scans, Y galvo static at origin
            digital_triggers, galvo_seqs, dig_chs, gv_chs, xy_pos, gates = self._generate_1d_galvo_point_scan(lasers, scan_axis=0)

        elif n_y > 0:
            # YZ scan: Y galvo scans, X galvo static at origin
            digital_triggers, galvo_seqs, dig_chs, gv_chs, xy_pos, gates = self._generate_1d_galvo_point_scan(lasers, scan_axis=1)

        else:
            raise ValueError("Both galvo_scan_pos are zero — at least one galvo axis must scan.")

        galvo_frame_samples = digital_triggers.shape[1]
        pad = self.piezo_return_samples

        if galvo_seqs.ndim == 1:
            galvo_seqs_padded = np.pad(galvo_seqs, (0, pad), mode='edge')
        else:
            galvo_seqs_padded = np.pad(galvo_seqs, ((0, 0), (0, pad)), mode='edge')
        digital_padded = np.pad(digital_triggers, ((0, 0), (0, pad)), constant_values=0)
        gates_padded = np.pad(gates, ((0, 0), (0, pad)), constant_values=0)

        if galvo_seqs_padded.ndim == 1:
            galvo_seqs_3d = np.tile(galvo_seqs_padded, n_z)
        else:
            galvo_seqs_3d = np.tile(galvo_seqs_padded, (1, n_z))
        digital_3d = np.tile(digital_padded, n_z)
        gates_3d = np.tile(gates_padded, n_z)

        samples_per_z = galvo_frame_samples + pad
        piezo_seq = np.repeat(self.piezo_scan_positions, samples_per_z)

        total_pos = xy_pos * n_z
        return (digital_3d, galvo_seqs_3d, piezo_seq,
                dig_chs, gv_chs, [0], total_pos, gates_3d)

    def generate_labelling_prescan(self, dwell_s=50e-6, readout_laser=2, settle_s=0.0):
        """Quick readout-only RESOLFT frame for the labeling measurement: every
        pixel is one ``dwell_s`` readout window, starting ``settle_s`` after the
        pixel cycle begins so the galvo has settled from the previous step, with
        the APD and PMT gates on the same window. The GUI TTL timings are
        restored afterwards."""
        dwell = max(int(round(dwell_s * self.sample_rate)), 1)
        settle = max(int(round(settle_s * self.sample_rate)), 0)
        starts, ends = list(self.digital_starts), list(self.digital_ends)
        try:
            for ch in [readout_laser, self.APD_CH, self.PMT_CH]:
                self.digital_starts[ch] = settle
                self.digital_ends[ch] = settle + dwell
            return self.generate_resolft_scan_2d([readout_laser])
        finally:
            self.digital_starts, self.digital_ends = starts, ends


def convert_list(arrays, reverse=0):
    if len(arrays) == 1:
        return arrays[0]
    else:
        if reverse == 1:
            return np.array(arrays[::-1])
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
