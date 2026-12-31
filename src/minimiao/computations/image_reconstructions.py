# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

import threading

import numpy as np

from minimiao import logger


class ImgRecon:
    """Point-scan reconstruction for the two detector slots:
    slot 0 = APD, slot 1 = PMT (digital counts or analog voltage).

    Each slot has its own detection gate (its TTL window) and therefore its
    own number of gated samples per pixel.

    With line repetition every line is scanned ``point_scan_line_rep`` times in
    a row: the image is the mean of the passes, the count stacks keep each pass
    as its own row (row = line * line_rep + pass).
    """
    N_SLOTS = 2

    def __init__(self, logg=None):
        self.logg = logg or logger.setup_logging()

        self._scan_gate_len = 1024
        self._gate_masks = [np.zeros(self._scan_gate_len, dtype=bool) for _ in range(self.N_SLOTS)]
        self._off_gate_len = 1024
        self._switch_off_gate_mask = np.zeros(self._off_gate_len, dtype=bool)

        self.point_scan_n_pixels = 0
        self.point_scan_n_lines = 0
        self.point_scan_line_rep = 1
        self.point_scan_dwell_samples = [0] * self.N_SLOTS
        self.point_scan_off_samples = 0
        self._expected = [0] * self.N_SLOTS
        # RESOLFT: fixed per-pixel cycle length and per-line padding (flyback)
        self.pixel_cycle_samples = None
        self.pixel_line_pad = 0
        self.pixel_repeat_pad = 0
        self.pixel_frame_lead = 0

        self.live_counts = []
        self._live_rec = []
        self._dirty = [False] * self.N_SLOTS
        self._reshape_buffer = []

        self.lock = threading.Lock()

    @property
    def point_scan_gate_mask(self) -> list:
        """Per-slot gate masks (already shifted by the 1-sample counter latency)."""
        return self._gate_masks

    @property
    def live_rec(self) -> list:
        """[APD image, PMT image]. New samples only update ``live_counts``; an
        image is rebuilt from them when it is read and has new data, so the DAQ
        read threads stay fast at high sample rates."""
        with self.lock:
            for ind, dirty in enumerate(self._dirty):
                if dirty:
                    self._dirty[ind] = False
                    stack = self._gated(ind)
                    if stack is not None:
                        self._reshape_buffer[ind][:] = stack
                        rows = np.sum(self._reshape_buffer[ind], axis=2)  # one row per pass
                        rep = self.point_scan_line_rep
                        self._live_rec[ind][:] = (rows if rep == 1 else
                                                  rows.reshape(-1, rep, rows.shape[1]).mean(axis=1))
            return self._live_rec

    @property
    def switch_off_gate_mask(self) -> np.ndarray:
        return self._switch_off_gate_mask

    @property
    def scan_gate_len(self) -> int:
        return self._scan_gate_len

    @point_scan_gate_mask.setter
    def point_scan_gate_mask(self, gate_mask) -> None:
        """A 1D gate applies to both slots; a 2D gate gives one row per slot
        (row 0 APD, row 1 PMT)."""
        gate_mask = np.asarray(gate_mask, dtype=bool)
        if gate_mask.ndim == 1:
            rows = [gate_mask] * self.N_SLOTS
        else:
            if gate_mask.shape[0] != self.N_SLOTS:
                raise ValueError(f"Expected {self.N_SLOTS} gate rows, got {gate_mask.shape[0]}")
            rows = list(gate_mask)
        self._gate_masks = [np.roll(g, 1) for g in rows]
        self._scan_gate_len = int(self._gate_masks[0].shape[0])

    @switch_off_gate_mask.setter
    def switch_off_gate_mask(self, gate_mask) -> None:
        gate_mask = np.asarray(gate_mask, dtype=bool)
        self._switch_off_gate_mask = np.roll(gate_mask, 1)
        self._rebuild_off_gate_cache()

    def set_point_scan_params(self, n_lines: int, n_pixels: int, dwell_samples, line_rep: int = 1) -> None:
        """``dwell_samples``: gated samples per pixel, one int for both slots or
        one per slot [APD, PMT]. ``line_rep``: passes of every line."""
        self.point_scan_line_rep = max(int(line_rep), 1)
        self.point_scan_n_lines = int(n_lines)
        self.point_scan_n_pixels = int(n_pixels)
        if np.ndim(dwell_samples) == 0:
            dwell_samples = [dwell_samples] * self.N_SLOTS
        self.point_scan_dwell_samples = [int(d) for d in dwell_samples]
        self._rebuild_expected()
        self.pixel_cycle_samples = None
        self.pixel_line_pad = 0
        self.pixel_repeat_pad = 0
        self.pixel_frame_lead = 0

    def set_pixel_cycle(self, cycle_samples: int, line_pad: int = 0, frame_lead: int = 0,
                        repeat_pad: int = 0) -> None:
        """Declare that each pixel is one fixed cycle of ``cycle_samples``
        samples, with ``line_pad`` extra samples at the end of every line and
        ``frame_lead`` samples before the first line (RESOLFT galvo scan). With
        line repetition ``repeat_pad`` samples follow every pass but the last.
        Call after ``set_point_scan_params``."""
        self.pixel_cycle_samples = int(cycle_samples)
        self.pixel_line_pad = int(line_pad)
        self.pixel_repeat_pad = int(repeat_pad)
        self.pixel_frame_lead = int(frame_lead)

    def _rebuild_off_gate_cache(self) -> None:
        n = self._switch_off_gate_mask
        self._off_gate_len = int(n.shape[0])

    def _rebuild_expected(self) -> None:
        n_px = int(self.point_scan_n_lines) * self.point_scan_line_rep * int(self.point_scan_n_pixels)
        self._expected = [n_px * d for d in self.point_scan_dwell_samples]

    def prepare_point_scan_live_recon(self):
        ny, nx = self.point_scan_n_lines, self.point_scan_n_pixels
        self.live_counts = [np.zeros(self._scan_gate_len, dtype=np.float32) for _ in range(self.N_SLOTS)]
        self._live_rec = [np.zeros((ny, nx), dtype=np.float32) for _ in range(self.N_SLOTS)]
        self._dirty = [False] * self.N_SLOTS
        self._reshape_buffer = [np.zeros((ny * self.point_scan_line_rep, nx, d), dtype=np.float32) for d in self.point_scan_dwell_samples]

    def _gated(self, ind):
        """Gated samples of slot ``ind`` reshaped to (lines x passes, pixels, dwell), or None."""
        per_on = self.live_counts[ind][self._gate_masks[ind]]
        if per_on.size != self._expected[ind]:
            self.logg.error(f"Slot {ind}: gate-on samples = {per_on.size}, expected {self._expected[ind]}. ")
            return None
        return per_on.reshape(self.point_scan_n_lines * self.point_scan_line_rep, self.point_scan_n_pixels,
                              self.point_scan_dwell_samples[ind])

    def point_scan_live_recon(self, photon_counts, ind_list, ind):
        """Add new samples of slot ``ind`` (0 APD, 1 PMT) at trace positions
        ``ind_list``; the slot's image is rebuilt when ``live_rec`` is read."""
        with self.lock:
            if photon_counts.shape[0] == len(ind_list):
                n = self.live_counts[ind].size
                if len(ind_list) > n:  # more than a frame at once: keep the newest frame
                    photon_counts, ind_list = photon_counts[-n:], ind_list[-n:]
                self.live_counts[ind][ind_list] = photon_counts
                self._dirty[ind] = True
            else:
                self.logg.error(f"photon counts = {len(photon_counts)}, indices {len(ind_list)}. ")

    def point_scan_count_stack(self, ind):
        """Per-pixel traces of the last point scan for slot ``ind``.

        Returns an array of shape (dwell_samples, n_lines, n_pixels): each 2D
        slice has the same layout as the reconstructed image and the first
        axis is the trace (gated samples) of every pixel, so
        ``stack.sum(axis=0)`` equals ``live_rec[ind]``. With line repetition
        the passes are not averaged: n_lines x line_rep rows in the order they
        were scanned (the image is their mean per line). Returns None if the
        gated sample count does not match the scan geometry.
        """
        with self.lock:
            stack = self._gated(ind)
            if stack is None:
                return None
            return np.ascontiguousarray(np.moveaxis(stack, 2, 0))

    def point_scan_cycle_stack(self, ind):
        """Full per-pixel count cycle of the last RESOLFT scan for slot ``ind``.

        Returns an array of shape (cycle_samples, n_lines, n_pixels): each 2D
        slice has the image layout and the first axis is the complete count
        trace of one pixel cycle (switching, readout and galvo step), aligned
        sample-for-sample with one cycle of the digital triggers. The
        line-end flyback samples are dropped. With line repetition every pass
        is its own row (n_lines x line_rep). Returns None if no cycle is set
        or the trace length does not match the scan geometry.
        """
        c = self.pixel_cycle_samples
        if not c:
            return None
        ny, nx, pad = self.point_scan_n_lines, self.point_scan_n_pixels, self.pixel_line_pad
        lead, rep, r_pad = self.pixel_frame_lead, self.point_scan_line_rep, self.pixel_repeat_pad
        block = rep * nx * c + (rep - 1) * r_pad + pad  # all passes of one line
        with self.lock:
            counts = self.live_counts[ind]
            if counts.size != lead + ny * block:
                self.logg.error(f"Count trace length {counts.size} does not match "
                                f"{lead} + {ny} x {block} samples ({rep} x {nx} x {c} per line)")
                return None
            # counts[k] holds the photons of trigger sample k-1 (same shift as the gate mask)
            aligned = np.roll(counts, -1)
        blocks = aligned[lead:].reshape(ny, block)
        lines = np.stack([blocks[:, r * (nx * c + r_pad):][:, :nx * c] for r in range(rep)], axis=1)
        return np.ascontiguousarray(np.moveaxis(lines.reshape(ny * rep, nx, c), 2, 0))

    @staticmethod
    def full_recon(gate, counts, ny, nx):
        n_pixels = ny * nx

        on_gate = np.roll(np.asarray(gate[2], dtype=bool), 1)
        readout_gate = np.roll(np.asarray(gate[4], dtype=bool), 1)
        off_gate = np.roll(np.asarray(gate[3], dtype=bool), 1)

        per_on = counts[on_gate]
        per_readout = counts[readout_gate]
        per_off = counts[off_gate]

        assert len(per_on) % n_pixels == 0, f"Length is not divisible by {ny}*{nx}"
        dwell_on = len(per_on) // n_pixels

        assert len(per_off) % n_pixels == 0, f"Length is not divisible by {ny}*{nx}"
        dwell_off = len(per_off) // n_pixels

        assert len(per_readout) % n_pixels == 0, f"Length is not divisible by {ny}*{nx}"
        dwell_readout = len(per_readout) // n_pixels

        on_buf = per_on.reshape(ny, nx, dwell_on)
        on_img = np.sum(on_buf, axis=2)

        off_buf = per_off.reshape(ny, nx, dwell_off)
        off_img = np.sum(off_buf, axis=2)

        readout_buf = per_readout.reshape(ny, nx, dwell_readout)
        readout_img = np.sum(readout_buf, axis=2)

        return on_img, off_img, readout_img
