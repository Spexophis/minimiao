# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import itertools
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from PIL import Image
import tifffile as tf
from pathlib import Path

from minimiao import logger


@dataclass
class HoloSystem:
    wavelength: float = 473e-9  # laser wavelength

    _f_fresnel: float = 320e-3
    slm_pixel_pitch: float = 12.5e-6

    slm_nx: int = 1024  # number of pixels in x
    slm_ny: int = 1272  # number of pixels in y
    slm_offset_x: int = 0
    slm_offset_y: int = 0
    phase_nx: int = 850
    phase_ny: int = 850
    correction_value: int = 137
    _correction_pattern: np.ndarray = None

    trigger_value: int = 128

    # Holograms always include the Fresnel lens of focal length f_fresnel (f_fresnel <= 0: no lens);
    # the objective - tube lens - relay - SLM path needs it to focus the spots at the sample.
    # lens_enabled / cross_enabled: what slot 0 (base pattern) shows; the cross is slot 0 only.
    lens_enabled: bool = False
    cross_enabled: bool = False

    def __post_init__(self):
        self._correction_pattern = np.zeros((self.slm_ny, self.slm_nx), dtype=np.uint8)

    @property
    def f_fresnel(self) -> float:
        return self._f_fresnel

    @f_fresnel.setter
    def f_fresnel(self, value: float):
        self._f_fresnel = value

    @property
    def correction_pattern(self) -> np.ndarray:
        return self._correction_pattern

    @correction_pattern.setter
    def correction_pattern(self, pattern: np.ndarray):
        self._correction_pattern = pattern


class CGH:

    def __init__(self, logg=None):
        self.logg = logg or logger.setup_logging()
        self.holo_sys = HoloSystem()
        self.spots_xy = None
        self.cell_mask = None
        self.itn = 64
        self.phase_slm = None
        self.holograms = []
        self.holograms_lens = {"lens_in_holograms": False, "f_fresnel_m": None}
        self.affine = None        # 2x3 camera -> hologram-plane matrix (slm_calibration); required for picked spots

    def load_correction_pattern(self, file):
        correct_pattern = Image.open(file)
        self.holo_sys.correction_pattern = np.array(correct_pattern, dtype=np.uint8)

    def update_parameters(self, itn, fl, offset):
        self.itn = itn
        self.holo_sys.f_fresnel = fl
        self.holo_sys.slm_offset_x, self.holo_sys.slm_offset_y = offset

    def load_mask(self, fnd):
        ext = Path(fnd).suffix.lower()
        if ext == ".bmp":
            img = Image.open(fnd)
            if img.mode != "1":
                img = img.convert("L")
        elif ext in (".tif", ".tiff"):
            img = tf.imread(fnd)
        else:
            self.logg.error("Invalid file type")
            return
        img = np.asarray(img)
        if img.ndim == 3 and img.shape[-1] in (3, 4) and img.shape[0] > 4:
            img = img[..., :3].mean(axis=-1)          # RGB(A) image -> grey
        elif img.ndim == 3:
            self.logg.info(f"Target {Path(fnd).name}: stack of {img.shape[0]} frames -> mean image")
            img = img.mean(axis=0)                    # (frames, rows, cols) stack -> mean frame
        elif img.ndim > 3:
            img = img.reshape((-1,) + img.shape[-2:]).mean(axis=0)
        self.logg.info(f"Target image {Path(fnd).name}: {img.shape[0]} x {img.shape[1]} px (rows x cols); "
                       f"must be camera pixels with the calibration's ROI / binning")
        self.cell_mask = img

    def load_spots_picked(self, spots_picked):
        self.spots_xy = spots_picked

    def build_target_from_spots(self, spots_sample):
        target_amp = np.zeros((self.holo_sys.phase_ny, self.holo_sys.phase_nx), dtype=np.float32)
        for (xx, yy, _, ii) in spots_sample:
            target_amp[self.holo_sys.phase_ny - round(yy), self.holo_sys.phase_nx - round(xx)] = ii
        return target_amp

    def gerchberg_saxton_multiplane(self, targets, defocus_phases, plane_weights=None,
                                    weighted_gs=True, initial_phase=None):
        """
        Multi-plane weighted Gerchberg-Saxton phase retrieval.

        A single common SLM phase pattern is optimized to reproduce M target
        intensity patterns simultaneously, each at its own axial plane. Each
        iteration: propagate the common phase to every plane, apply that
        plane's (weighted) amplitude constraint, undo the per-plane defocus,
        and coherently sum the M corrected fields back at the SLM plane.

        Parameters
        ----------
        targets : list of np.ndarray
            Target intensity for each plane, shape (phase_ny, phase_nx).
        defocus_phases : list of np.ndarray
            Per-plane defocus phase (radians), e.g. generate_defocus_phase(z_m).
            Use a zero array for the nominal in-focus plane.
        plane_weights : list of float, optional
            Relative energy budget per plane before summation (default: equal).
        weighted_gs : bool
            Apply per-pixel weighting within each plane's target mask.
        initial_phase : ndarray, optional
            Initial SLM phase guess.

        Returns
        -------
        phase_slm : ndarray
            Common SLM phase (radians, wrapped) reproducing all M planes.
        """
        assert len(targets) == len(defocus_phases)
        M = len(targets)
        size = targets[0].shape

        if plane_weights is None:
            plane_weights = [1.0] * M

        # single precision is ample: the result is quantized to 8 bit
        masks = [np.nonzero(t) for t in targets]
        t_vals = [np.asarray(t, np.float32)[mk] for t, mk in zip(targets, masks)]
        sqrt_t = [np.sqrt(tv) for tv in t_vals]
        defocus = [np.exp(1j * np.asarray(d, np.float32)).astype(np.complex64) if np.any(d) else None
                   for d in defocus_phases]

        if initial_phase is not None:
            phase_slm = initial_phase
        else:
            np.random.seed(1)
            phase_slm = np.random.uniform(-np.pi, np.pi, size)
        u = np.exp(1j * phase_slm).astype(np.complex64)  # unit-amplitude SLM field

        weights = [np.ones(len(tv), np.float32) for tv in t_vals]
        stats = [None] * M
        u_merged = None
        for k in range(self.itn):
            u_merged = np.zeros(size, dtype=np.complex64)
            last = k == self.itn - 1
            for m in range(M):
                # forward: SLM phase + this plane's defocus, then propagate
                u_m = u if defocus[m] is None else u * defocus[m]
                v_m = sfft.fftshift(sfft.fft2(u_m, workers=-1))

                intensity = v_m.real ** 2 + v_m.imag ** 2
                i_min, i_max = intensity.min(), intensity.max()
                v_t = v_m[masks[m]]
                signal_t = (intensity[masks[m]] - i_min) / (i_max - i_min)
                if last:
                    stats[m] = self.eval_performances((intensity - i_min) / (i_max - i_min), targets[m])

                amp_t = sqrt_t[m]
                if weighted_gs:
                    weights[m] *= np.sqrt(t_vals[m] / np.maximum(signal_t, 1e-10))
                    amp_t = weights[m] * amp_t
                # target amplitude with the propagated phase (v / |v| = exp(i angle v)); zero elsewhere
                v_corrected = np.zeros(size, dtype=np.complex64)
                v_corrected[masks[m]] = amp_t * v_t / np.maximum(np.abs(v_t), 1e-30)

                # back-propagate to SLM plane and undo this plane's defocus
                u_back = sfft.ifft2(sfft.ifftshift(v_corrected), workers=-1)
                if defocus[m] is not None:
                    u_back *= np.conj(defocus[m])
                u_merged += np.float32(plane_weights[m]) * u_back

            u = u_merged / np.maximum(np.abs(u_merged), 1e-30)  # = exp(i angle(u_merged))

        if u_merged is not None:
            phase_slm = np.angle(u_merged)
            for m, st in enumerate(stats):
                self.logg.info(f"GS plane {m}: efficiency {st[0]:.3f}, uniformity {st[1]:.3f}, std {st[2]:.3f}")
        return phase_slm

    CGH_MODES = ("Sequential", "Simultaneous", "Hybrid", "FullSet")

    def compute_holograms(self, mode="Simultaneous", trg=True):
        """
        Build the hologram list for the selected mode from self.spots_xy.

        Sequential   : one single-spot hologram per picked spot
        Simultaneous : one hologram containing all picked spots
        Hybrid       : the all-spot hologram first, then one hologram per spot
        FullSet      : every combination of the N spots: all N, then each N-1, ..., then each single
                       spot (2^N - 1 holograms)

        Returns (and stores in self.holograms) a list of dicts
        {"label": str, "spots": [spot indices], "pattern": uint8 SLM array};
        list position i is meant for SLM memory slot i + 1 (slot 0 holds the
        correction pattern).
        """
        if mode not in self.CGH_MODES:
            raise ValueError(f"Unknown CGH mode {mode!r}; expected one of {self.CGH_MODES}")
        if not self.spots_xy:
            raise ValueError("No spots picked")
        holograms = []
        if mode == "FullSet":
            n = len(self.spots_xy)
            for k in range(n, 0, -1):
                for combo in itertools.combinations(range(n), k):
                    if k == 1:
                        pattern = self.compute_single_spot(self.spots_xy[combo[0]], trg=trg)
                        if pattern is None:
                            self.logg.warning(f"Spot {combo[0]} is outside the hologram field; skipped")
                            continue
                    else:
                        pattern = self.compute_cgh_multiplane([self.spots_xy[i] for i in combo], trg=trg)
                    holograms.append({"label": "spots " + ",".join(map(str, combo)),
                                      "spots": list(combo), "pattern": pattern})
        if mode in ("Simultaneous", "Hybrid"):
            pattern = self.compute_cgh_multiplane(self.spots_xy, trg=trg)
            holograms.append({"label": "all", "spots": list(range(len(self.spots_xy))), "pattern": pattern})
        if mode in ("Sequential", "Hybrid"):
            for i, spot in enumerate(self.spots_xy):
                pattern = self.compute_single_spot(spot, trg=trg)
                if pattern is None:
                    self.logg.warning(f"Spot {i} {tuple(spot[:2])} is outside the hologram field; skipped")
                    continue
                holograms.append({"label": f"spot {i}", "spots": [i], "pattern": pattern})
        self.holograms = holograms
        self.holograms_spots_xy = [tuple(float(v) for v in sp) for sp in self.spots_xy]  # positions they were made for
        f = self.hologram_lens_f()
        self.holograms_lens = {"lens_in_holograms": f is not None, "f_fresnel_m": f}
        self.phase_slm = holograms[0]["pattern"] if holograms else None
        return holograms

    def set_affine(self, M):
        """Set (or clear with None) the 2x3 camera -> hologram-plane affine."""
        self.affine = None if M is None else np.asarray(M, dtype=float).reshape(2, 3)

    def _map_spot(self, x0, y0):
        """Camera pixel -> hologram-plane pixel through the camera-SLM affine calibration,
        or None if outside the hologram field."""
        if self.affine is None:
            raise ValueError("No camera-SLM calibration loaded: run Auto Calibrate or Load Calib")
        x1, y1 = self.affine @ np.array([x0, y0, 1.0])
        return self._in_field(x1, y1)

    def _in_field(self, x1, y1):
        # target index is phase_n - round(coord), so round(coord) must be in 1..phase_n
        if 1 <= round(x1) <= self.holo_sys.phase_nx and 1 <= round(y1) <= self.holo_sys.phase_ny:
            return x1, y1
        return None

    def hologram_lens_f(self):
        """Fresnel focal length (m) included in every hologram, or None if f_fresnel <= 0."""
        f = self.holo_sys.f_fresnel
        return float(f) if f and f > 0 else None

    def _finalize(self, phase_spots, trg=True):
        """Hologram for an SLM slot: correction + multifocal hologram phase + Fresnel lens
        (f_fresnel), then the trigger patch. No cross (that is slot 0 only)."""
        f = self.hologram_lens_f()
        pattern, _ = self.compose_slm_pattern(phase_region=phase_spots, lens_f_m=f, cross=False)
        if trg:
            self.add_trigger_pattern(pattern)
        return pattern

    def compute_single_spot(self, spot, z_bin_um=1.0, trg=True):
        """
        Exact hologram for one spot: the inverse FFT of a single point is a
        pure grating, so no GS iterations are needed. Uses the same mapping,
        z convention and forward model as compute_cgh_multiplane.
        Returns None if the spot falls outside the hologram field.
        """
        x0, y0, z0, I0 = spot
        xy = self._map_spot(x0, y0)
        if xy is None:
            return None
        return self.compute_hologram_point(*xy, z_um=round(z0 / z_bin_um) * z_bin_um, trg=trg)

    def compute_hologram_point(self, x1, y1, z_um=0.0, trg=True):
        """Exact single-spot hologram at hologram-plane pixel (x1, y1), z in um.
        Returns None if the point is outside the field."""
        if self._in_field(x1, y1) is None:
            return None
        target = self.build_target_from_spots([(x1, y1, 0, 1.0)])
        phase_spot = np.angle(np.fft.ifft2(np.fft.ifftshift(target)))
        z_offset = z_um * 1e-6
        if z_offset:
            phase_spot = phase_spot - self.generate_defocus_phase(z_offset)
        return self._finalize(phase_spot, trg=trg)

    def compute_cgh_multiplane(self, spots, z_bin_um=1.0, plane_weights=None, trg=True):
        """
        Multi-plane hologram for all given spots. Groups spots by z
        (spot z in um, binned to z_bin_um) and runs iterative multi-plane weighted GS.
        Returns the uint8 SLM pattern.
        """
        groups = {}
        for (x0, y0, z0, I0) in spots:
            key = round(z0 / z_bin_um)
            groups.setdefault(key, []).append((x0, y0, I0))

        targets, defocus_phases = [], []
        for key, group in groups.items():
            z_offset = key * z_bin_um * 1e-6  # m
            spots_sample = []
            for (x0, y0, I0) in group:
                xy = self._map_spot(x0, y0)
                if xy is not None:
                    spots_sample.append((*xy, 0, I0))
            if not spots_sample:
                continue
            targets.append(self.build_target_from_spots(spots_sample))
            defocus_phases.append(self.generate_defocus_phase(z_offset))
        if not targets:
            raise ValueError("All spots are outside the hologram field")

        phase_spots = self.gerchberg_saxton_multiplane(targets, defocus_phases, plane_weights)
        return self._finalize(phase_spots, trg=trg)

    def slm_center(self):
        """Hologram centre in SLM pixel coordinates (SLM centre + offset; same convention as
        add_arrays)."""
        hs = self.holo_sys
        H, W = hs.correction_pattern.shape[:2]
        cx = (W - hs.phase_nx) // 2 + hs.slm_offset_x + hs.phase_nx / 2 - 0.5
        cy = (H - hs.phase_ny) // 2 + hs.slm_offset_y + hs.phase_ny / 2 - 0.5
        return cx, cy

    def lens_aperture(self):
        """
        Lens centre and largest diameter that fits on the SLM for the current
        offset (twice the distance from the hologram centre to the nearest edge).
        Returns dict: center_x, center_y (SLM pixel coords), diameter_px, diameter_mm.
        """
        hs = self.holo_sys
        H, W = hs.correction_pattern.shape[:2]
        cx, cy = self.slm_center()
        r = min(cx + 0.5, W - 0.5 - cx, cy + 0.5, H - 0.5 - cy)
        if r <= 0:
            raise ValueError(f"Lens centre ({cx:.1f}, {cy:.1f}) is outside the SLM; check the SLM offset")
        return {"center_x": float(cx), "center_y": float(cy), "diameter_px": float(2 * r),
                "diameter_mm": float(2 * r * hs.slm_pixel_pitch * 1e3)}

    def lens_phase_full(self, f_m):
        """Fresnel lens phase on the full SLM grid inside the fitted circular aperture (0 outside)."""
        hs = self.holo_sys
        ap = self.lens_aperture()
        H, W = hs.correction_pattern.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        dx, dy = xx - ap["center_x"], yy - ap["center_y"]
        inside = dx ** 2 + dy ** 2 <= (ap["diameter_px"] / 2) ** 2
        k = 2.0 * np.pi / hs.wavelength
        phi = -k * ((dx * hs.slm_pixel_pitch) ** 2 + (dy * hs.slm_pixel_pitch) ** 2) / (2.0 * f_m)
        return np.where(inside, phi, 0.0), ap

    def cross_phase_full(self):
        """2 x 2 chess grid of 0 / pi over the full SLM, split at the hologram centre
        (top-left and bottom-right 0, top-right and bottom-left pi)."""
        H, W = self.holo_sys.correction_pattern.shape[:2]
        cx, cy = self.slm_center()
        yy, xx = np.mgrid[0:H, 0:W]
        return np.where((xx > cx) ^ (yy > cy), np.pi, 0.0)

    def compose_slm_pattern(self, phase_region=None, lens_f_m=None, cross=False):
        """
        correction + quantize((hologram + lens + cross) mod 2 pi) on the full SLM.
        phase_region: hologram phase (phase_ny x phase_nx), placed at the SLM offset.
        lens_f_m: Fresnel focal length in metres, or None / <= 0 for no lens.
        Returns (pattern uint8, lens aperture dict or None).
        """
        hs = self.holo_sys
        H, W = hs.correction_pattern.shape[:2]
        region = None if phase_region is None else np.asarray(phase_region)
        # keep the hologram's own float precision so quantization matches the hologram alone exactly
        dtype = region.dtype if region is not None and np.issubdtype(region.dtype, np.floating) else np.float64
        total = np.zeros((H, W), dtype=dtype)
        if region is not None:
            total = self.add_arrays(region.astype(dtype, copy=False), total, hs.slm_offset_x, hs.slm_offset_y)
        ap = None
        if lens_f_m is not None and lens_f_m > 0:
            lens, ap = self.lens_phase_full(lens_f_m)
            total = total + lens
        if cross:
            total = total + self.cross_phase_full()
        q = self.phase_to_uint(np.mod(total, 2.0 * np.pi), hs.correction_value)
        return hs.correction_pattern.copy() + q, ap  # uint8 sum, as before

    def compute_base_pattern(self, lens_f_m=None, cross=False):
        """Slot-0 pattern: correction + lens (if lens_f_m > 0) + cross (if cross). No trigger patch."""
        return self.compose_slm_pattern(None, lens_f_m=lens_f_m, cross=cross)

    def generate_defocus_phase(self, delta_z: float) -> np.ndarray:
        """
        Exact (non-paraxial) defocus phase for an axial offset delta_z from the
        nominal focal plane (referenced to f_fresnel), on the same SLM-plane
        grid as the hologram region (phase_nx x phase_ny).
        """
        x = (np.arange(self.holo_sys.phase_nx) - self.holo_sys.phase_nx / 2 + 0.5) * self.holo_sys.slm_pixel_pitch
        y = (np.arange(self.holo_sys.phase_ny) - self.holo_sys.phase_ny / 2 + 0.5) * self.holo_sys.slm_pixel_pitch
        X, Y = np.meshgrid(x, y)
        k = 2.0 * np.pi / self.holo_sys.wavelength
        f = self.holo_sys.f_fresnel
        if not f or f <= 0:
            raise ValueError("Spots with a z offset need a Fresnel focal length > 0 (SLM panel)")
        rho2 = X ** 2 + Y ** 2
        phi = k * delta_z * (np.sqrt(np.clip(1.0 - rho2 / f ** 2, 0.0, None)) - 1.0)
        return np.mod(phi, 2.0 * np.pi)

    def save_cgh(self, fnd):
        """Save every hologram as <fnd>_slotNN_8bit.bmp plus a <fnd>_slots.json slot map."""
        import json
        if not self.holograms:
            if self.phase_slm is not None:
                self.save_to_bmp(fnd, self.phase_slm)
            return
        slot_map = []
        for slot, h in enumerate(self.holograms, start=1):
            self.save_to_bmp(f"{fnd}_slot{slot:02d}", h["pattern"])
            slot_map.append({"slot": slot, "label": h["label"],
                             "spots": [list(map(float, self.spots_xy[i])) for i in h["spots"]]})
        with open(fnd + "_slots.json", "w") as f:
            json.dump(slot_map, f, indent=2)

    @staticmethod
    def phase_to_uint(phase: np.ndarray, max_level: int) -> np.ndarray:
        phase = phase % (2.0 * np.pi)
        return np.round(phase * max_level / (2.0 * np.pi)).astype(np.uint8)

    @staticmethod
    def save_to_bmp(fn, data):
        img = Image.fromarray(data, mode='L')
        img.save(fn + r"_8bit.bmp", format='BMP')

    @staticmethod
    def normalize(array):
        """Normalize array between [0, 1]"""
        min_val = np.min(array)
        max_val = np.max(array)
        return (array - min_val) / (max_val - min_val)

    @staticmethod
    def eval_performances(signal, target):
        """Evaluate the performances of GS algorithm"""
        mask = target != 0
        I = signal[mask]
        efficiency = np.sum(I) / np.sum(signal)
        Imax = np.max(I)
        Imin = np.min(I)
        uniformity = 1 - (Imax - Imin) / (Imax + Imin)
        mean_I = np.mean(I)
        std = np.std(I) / mean_I
        return efficiency, uniformity, std

    @staticmethod
    def add_arrays(a: np.ndarray, b: np.ndarray, offset_x: int = 0, offset_y: int = 0):
        """Add array a into array b, centered with offset. """
        a_h, a_w = a.shape[:2]
        b_h, b_w = b.shape[:2]

        center_y = (b_h - a_h) // 2 + offset_y
        center_x = (b_w - a_w) // 2 + offset_x

        src_y_start = max(0, -center_y)
        src_x_start = max(0, -center_x)
        src_y_end = min(a_h, b_h - center_y)
        src_x_end = min(a_w, b_w - center_x)

        if src_y_start >= src_y_end or src_x_start >= src_x_end:
            return b

        dst_y_start = max(0, center_y)
        dst_x_start = max(0, center_x)
        dst_y_end = dst_y_start + (src_y_end - src_y_start)
        dst_x_end = dst_x_start + (src_x_end - src_x_start)

        b[dst_y_start:dst_y_end, dst_x_start:dst_x_end] += a[src_y_start:src_y_end, src_x_start:src_x_end]

        return b

    def add_trigger_pattern(self, slm_pattern=None, ny: int = 1024, nx: int = 200):
        if slm_pattern is None:
            slm_pattern = self.phase_slm
        i, j = np.indices((ny, nx))
        pattern = (j // 2) % 2
        slm_pattern[-ny:, -nx:] = pattern * self.holo_sys.trigger_value
        return slm_pattern
