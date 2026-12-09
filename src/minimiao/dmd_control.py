# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
DMD control for the CommandExecutor (mixed into it): patterns, slots, spots -> patterns and the
camera-DMD affine calibration. Mirrors the SLM functions; the DMD has its own light source, so
nothing here touches the 473 laser - turn the DMD light on before calibrating or checking spots.
"""

import glob
import os
import threading
import time

import numpy as np
import tifffile as tf
from PyQt6.QtCore import pyqtSlot

from minimiao import recording_utils as ru
from minimiao.computations import dmd_patterns as dmdp
from minimiao.computations import slm_calibration as cal


class DMDControlMixin:
    """Needs from the executor: devs, vw, viewer, ctrl_panel, dmd_panel, logg, path, run_task,
    _after_task, _calib_dialog, _calib_abort, _grab_frame, _show_calib_outcome, video,
    sig_dmd_pattern (signal carrying a pattern to the preview)."""

    DMD_FIRST_SLOT = 1  # slots 1..N: patterns from picked spots; any slot: a loaded file

    def _dmd_init_state(self):
        self.dmd_patterns = {}          # slot -> (label, bool pattern), kept on the host
        self.dmd_affine = None          # 2x3 camera -> DMD px
        self.dmd_calib_meta = {}
        self.dmd_calib_file = None
        self._dmd_seq = None            # sequence currently on the board
        self._dmd_lock = threading.RLock()
        self._dmd_calib_result = None

    def _dmd_connect(self):
        p = self.dmd_panel
        p.Signal_dmd_load.connect(self.dmd_load_pattern)
        p.Signal_dmd_display.connect(self.dmd_display_slot)
        p.Signal_dmd_all.connect(self.dmd_all)
        p.Signal_dmd_orientation.connect(self.dmd_set_orientation)
        p.Signal_dmd_compute.connect(self.dmd_compute_patterns)
        p.Signal_dmd_match.connect(self.dmd_match_holograms)
        p.Signal_dmd_calib_auto.connect(self.dmd_auto_calibration)
        p.Signal_dmd_calib_load.connect(self.dmd_load_calibration)
        p.Signal_dmd_calib_check.connect(self.dmd_check_spots)
        self.sig_dmd_pattern.connect(p.set_pattern_image)

    # ---- low level ----------------------------------------------------------------
    def _dmd(self):
        dmd = getattr(self.devs, "dmd", None)
        if dmd is None:
            self.logg.error("No DMD connected")
        return dmd

    @property
    def dmd_shape(self):
        dmd = getattr(self.devs, "dmd", None)
        return tuple(dmd.shape) if dmd is not None else (1080, 1920)

    def _dmd_project(self, pattern):
        """Show one binary pattern continuously (any thread). Frees the previous sequence."""
        dmd = self.devs.dmd
        with self._dmd_lock:
            dmd.stop()
            if self._dmd_seq is not None:
                try:
                    dmd.free(self._dmd_seq)
                except Exception:
                    pass
                self._dmd_seq = None
            seq = dmd.load(np.asarray(pattern, dtype=bool))
            dmd.set_master()
            dmd.start(seq, continuous=True)
            self._dmd_seq = seq
        self.sig_dmd_pattern.emit(np.asarray(pattern, dtype=bool))

    def _dmd_task_busy(self):
        if getattr(self, "task_worker", None) is not None and self.task_worker.isRunning():
            self.logg.error("A task is running")
            return True
        return False

    # ---- panel: patterns ------------------------------------------------------------
    @pyqtSlot(str, int)
    def _dmd_camera_mask_shape(self):
        """Size of camera frames in the DMD calibration's coordinates (its ROI / binning)."""
        roi = (self.dmd_calib_meta or {}).get("camera_roi") or list(self.ctrl_panel.get_scmos_roi())
        return dmdp.camera_frame_shape(roi)

    def dmd_image_to_pattern(self, img):
        """
        2D binary image -> DMD pattern. DMD-sized: used as is. Camera-sized (frames of the DMD
        calibration's ROI / binning): warped through the camera -> DMD calibration, so the masked
        camera pixels are lit on the sample. Returns (pattern, how).
        """
        img = np.asarray(img) != 0
        if img.shape == tuple(self.dmd_shape):
            return img, "DMD size, used as is"
        cam_shape = self._dmd_camera_mask_shape()
        if img.shape == tuple(cam_shape):
            if self.dmd_affine is None:
                raise ValueError(f"image is camera-sized {img.shape[0]} x {img.shape[1]}: needs the DMD calibration "
                                 f"(run DMD Auto Calibrate or Load Calib)")
            for msg in self._dmd_calibration_mismatches():
                self.logg.warning(f"DMD calibration mismatch: {msg}; the mask will be misplaced")
            return dmdp.camera_mask_to_dmd(img, self.dmd_affine, self.dmd_shape), \
                "camera mask, mapped through the DMD calibration"
        raise ValueError(f"image is {img.shape[0]} x {img.shape[1]} (rows x cols): expected the DMD size "
                         f"{self.dmd_shape[0]} x {self.dmd_shape[1]} or the calibrated camera frame size "
                         f"{cam_shape[0]} x {cam_shape[1]} (ROI / binning of the DMD calibration)")

    def dmd_load_pattern(self, path, slot):
        """Load a binary image file (tif / png / bmp / npy) into a slot and show it: DMD-sized images
        as they are, camera-sized masks mapped through the DMD calibration."""
        if self._dmd() is None or self._dmd_task_busy():
            return
        if not path or not os.path.isfile(path):
            path = self.vw.get_file_name()
            if path is None:
                return
        try:
            pat, how = self.dmd_image_to_pattern(dmdp.read_binary_image(path))
            self.dmd_patterns[slot] = (os.path.basename(path), pat)
            self._dmd_project(pat)
        except Exception as e:
            self.logg.error(f"DMD load pattern: {e}")
            return
        self.dmd_panel.set_pattern_path(path)
        self.dmd_panel.set_status(f"Slot {slot}: {os.path.basename(path)} ({how}; {int(pat.sum())} mirrors on)")
        self.logg.info(f"DMD slot {slot}: {path} ({how}), displayed")

    @pyqtSlot(int)
    def dmd_display_slot(self, slot):
        if self._dmd() is None or self._dmd_task_busy():
            return
        entry = self.dmd_patterns.get(slot)
        if entry is None:
            self.logg.error(f"DMD slot {slot} is empty (Load Pattern or Spots -> DMD first)")
            return
        try:
            self._dmd_project(entry[1])
        except Exception as e:
            self.logg.error(f"DMD display slot {slot}: {e}")
            return
        self.dmd_panel.set_status(f"Displaying slot {slot}: {entry[0]}")
        self.logg.info(f"DMD displaying slot {slot}: {entry[0]}")

    @pyqtSlot(bool)
    def dmd_all(self, on):
        if self._dmd() is None or self._dmd_task_busy():
            return
        try:
            self._dmd_project(dmdp.all_on(self.dmd_shape) if on else dmdp.blank(self.dmd_shape))
        except Exception as e:
            self.logg.error(f"DMD all {'on' if on else 'off'}: {e}")
            return
        self.dmd_panel.set_status(f"All mirrors {'on' if on else 'off'}")

    @pyqtSlot(bool, bool)
    def dmd_set_orientation(self, upside_down, invert):
        """Applied by the DMD to every pattern; re-shows the current pattern. Changing it after a
        calibration invalidates the calibration (warned)."""
        dmd = self._dmd()
        if dmd is None:
            return
        try:
            with self._dmd_lock:
                was = self._dmd_seq
                dmd.stop()
                dmd.set_orientation(invert=invert, upside_down=upside_down)
                if was is not None:
                    dmd.start(was, continuous=True)
        except Exception as e:
            self.logg.error(f"DMD orientation: {e}")
            return
        self.logg.info(f"DMD orientation: upside down {upside_down}, invert {invert}")
        for msg in self._dmd_calibration_mismatches():
            self.logg.warning(f"DMD calibration mismatch: {msg}")

    @pyqtSlot(str, float)
    def dmd_compute_patterns(self, mode, radius):
        """Picked spots (camera px) -> DMD disks through the calibration, into slots 1..N:
        Sequential: one spot per slot; Simultaneous: all spots in slot 1; Hybrid: all in slot 1,
        then one per slot."""
        if self._dmd() is None or self._dmd_task_busy():
            return
        if self.dmd_affine is None:
            self._show_calib_outcome("Spots -> DMD: no calibration", "Run DMD Auto Calibrate (or Load Calib) first.")
            return
        spots = self.viewer.get_target_spots()
        if not spots:
            self.logg.error("Spots -> DMD: no picked spots")
            return
        for msg in self._dmd_calibration_mismatches():
            self.logg.warning(f"DMD calibration mismatch: {msg}; spot positions will be wrong")
        cam = np.array([[x, y] for x, y, _, _ in spots], float)
        pts = cal.cam_to_holo(self.dmd_affine, cam)
        ok = dmdp.inside(self.dmd_shape, pts)
        for i in np.flatnonzero(~ok):
            self.logg.warning(f"Spot {i} ({cam[i, 0]:.0f}, {cam[i, 1]:.0f}) maps outside the DMD; skipped")
        shape = self.dmd_shape
        slots = []
        if mode in ("Simultaneous", "Hybrid"):
            slots.append(("all", dmdp.disks(shape, pts[ok], radius)))
        if mode in ("Sequential", "Hybrid"):
            slots += [(f"spot {i}", dmdp.disks(shape, pts[i:i + 1], radius)) for i in np.flatnonzero(ok)]
        for k in [k for k in self.dmd_patterns if k >= self.DMD_FIRST_SLOT]:
            del self.dmd_patterns[k]
        for k, (label, pat) in enumerate(slots, start=self.DMD_FIRST_SLOT):
            self.dmd_patterns[k] = (label, pat)
            self.logg.info(f"DMD slot {k}: {label}")
        try:
            self._dmd_project(slots[0][1])
        except Exception as e:
            self.logg.error(f"DMD display: {e}")
        self.dmd_panel.QSpinBox_DMD_Slot.setValue(self.DMD_FIRST_SLOT)
        self.dmd_panel.set_status(f"{mode}: {len(slots)} pattern(s) in slots {self.DMD_FIRST_SLOT}.."
                                  f"{self.DMD_FIRST_SLOT + len(slots) - 1}, radius {radius:g} px; slot 1 displayed")

    @pyqtSlot(float)
    def dmd_match_holograms(self, radius):
        """DMD patterns that project the same focal spots, at the same positions, as the holograms of
        the last Compute CGH: DMD slot k gets the spots of SLM slot k (same label / order)."""
        if self._dmd() is None or self._dmd_task_busy():
            return
        holograms = getattr(self.cgh, "holograms", None) or []
        spots = getattr(self.cgh, "holograms_spots_xy", None)
        if not holograms or not spots:
            self.logg.error("Match Holograms: no holograms (run Compute CGH first)")
            return
        if self.dmd_affine is None:
            self._show_calib_outcome("Match Holograms: no DMD calibration", "Run DMD Auto Calibrate (or Load Calib) first.")
            return
        for msg in self._dmd_calibration_mismatches():
            self.logg.warning(f"DMD calibration mismatch: {msg}; spot positions will be wrong")
        if any(abs(z) > 1e-9 for _, _, z, _ in spots):
            self.logg.warning("Match Holograms: some spots have z != 0; the DMD projects them in the image plane only")
        pats, outside = dmdp.patterns_like_holograms(holograms, spots, self.dmd_affine, self.dmd_shape, radius)
        for i in outside:
            self.logg.warning(f"Match Holograms: spot {i} ({spots[i][0]:.0f}, {spots[i][1]:.0f}) maps outside "
                              f"the DMD; left out of its patterns")
        for k in [k for k in self.dmd_patterns if k >= self.DMD_FIRST_SLOT]:
            del self.dmd_patterns[k]
        for k, (label, pat) in enumerate(pats, start=self.DMD_FIRST_SLOT):
            self.dmd_patterns[k] = (label, pat)
            self.logg.info(f"DMD slot {k} = SLM slot {k}: {label}")
        try:
            self._dmd_project(pats[0][1])
        except Exception as e:
            self.logg.error(f"DMD display: {e}")
        self.dmd_panel.QSpinBox_DMD_Slot.setValue(self.DMD_FIRST_SLOT)
        last = self.DMD_FIRST_SLOT + len(pats) - 1
        self.dmd_panel.set_status(f"Matched {len(pats)} hologram(s): DMD slots {self.DMD_FIRST_SLOT}..{last} = "
                                  f"SLM slots {self.DMD_FIRST_SLOT}..{last}, radius {radius:g} px; slot 1 displayed")

    # ---- calibration ----------------------------------------------------------------
    def _dmd_calib_prepare(self):
        """Checks, live video on. The DMD light source is not controlled here: it must be on."""
        if self._dmd_task_busy():
            return False
        if getattr(self.devs, "dmd", None) is None or self.devs.camera is None:
            self.logg.error("DMD calibration needs the DMD and the camera")
            return False
        if getattr(self, "_recording", None) is not None:
            self.logg.error("Acquire is recording or still saving; release it / wait for 'Acquisition saved'")
            return False
        if getattr(self.devs.camera, "data", None) is None:
            self.video(True)
            self.ctrl_panel.QPushButton_video.setChecked(True)
        return True

    def _dmd_measure(self, patterns, wait_s, n_avg, exposure_s):
        """Worker thread: show each pattern and grab one averaged frame taken after it settled."""
        frames = []
        cam = self.devs.camera
        for pat in patterns:
            if self._calib_abort.is_set():
                raise RuntimeError("calibration aborted")
            self._dmd_project(pat)
            t_ref = cam.clock() if hasattr(cam, "clock") else time.perf_counter()
            frames.append(self._grab_frame(n_avg, exposure_s, not_before=t_ref + wait_s, wait_hint=wait_s))
        return frames

    def _dmd_detect(self, dmd_pts, radius, bg, wait_s, n_avg, exposure_s, tag, min_frac=0.75):
        """Worker thread: one disk per point, detect it on the camera (background = all-off frame).
        Retries once with 2x averaging if too few are found. Returns (cam_pts, max_projection)."""
        shape = self.dmd_shape
        for avg in (n_avg, 2 * n_avg):
            frames = self._dmd_measure([dmdp.disks(shape, [p], radius) for p in dmd_pts], wait_s, avg, exposure_s)
            diffs = [np.clip(f - bg, 0, None) for f in frames]
            found = [dmdp.detect(d) for d in diffs]
            cam_pts = np.array([p for p, _ in found])
            frac = np.isfinite(cam_pts[:, 0]).mean()
            self.logg.info(f"DMD calibration [{tag}]: {frac:.0%} of {len(dmd_pts)} spots found (avg {avg} frames)")
            if frac >= min_frac:
                break
        return cam_pts, np.max(diffs, axis=0)

    @pyqtSlot(dict)
    def dmd_auto_calibration(self, settings):
        """
        Camera-DMD affine calibration:
          1. background: all mirrors off
          2. coarse: grid of disks spanning `span` of the DMD -> affine M1
          3. refine: grid over the camera image mapped into the DMD with M1 (M1's prediction error on
             these spots is the independent check)
          4. final robust fit on both passes, quality gate, saved as <stamp>_dmd_affine_calibration.json
             and applied. All mirrors off at the end.
        """
        if not self._dmd_calib_prepare():
            return
        exposure_s = max(float(getattr(self.devs.camera, "t_exposure", 20) or 20), 1.0) * 1e-3
        wait_s = settings["settle_ms"] * 1e-3 + 2 * exposure_s
        n_avg, radius = settings["n_avg"], settings["radius"]
        roi = list(self.ctrl_panel.get_scmos_roi())
        orient = list(self.dmd_panel.get_orientation())
        shape = self.dmd_shape
        self._dmd_calib_result = None
        error = [None]

        def task():
            try:
                t0 = time.monotonic()
                while self.devs.camera.get_last_image() is None:
                    if time.monotonic() - t0 > 10:
                        raise RuntimeError("No camera frames after 10 s")
                    time.sleep(0.1)
                bg = self._dmd_measure([dmdp.blank(shape)], wait_s, n_avg, exposure_s)[0]
                dmd1 = dmdp.grid(shape, settings["grid"], settings["span"])
                cam1, mp1 = self._dmd_detect(dmd1, radius, bg, wait_s, n_avg, exposure_s, "coarse")
                try:
                    n1 = cal.check_point_set(cam1)
                except ValueError as e:
                    raise RuntimeError(f"coarse pass: {e}. Is the DMD light on and the camera focused on the "
                                       f"DMD image? Otherwise reduce Span (now {settings['span']:g}) or enlarge "
                                       f"the ROI, or increase the spot radius / Avg frames") from None
                M1, res1, inl1 = cal.fit_affine_robust(cam1, dmd1)
                self.logg.info(f"DMD calibration coarse: {int(inl1.sum())} consistent of {n1} detected, "
                               f"{cal.describe(M1)}")
                dmd_all, cam_all, mp = [dmd1], [cam1], mp1
                detected, validation = {"coarse": [n1, len(dmd1)]}, None
                if settings["refine"] >= 2:
                    dmd2, _ = dmdp.camera_grid_in_dmd(M1, bg.shape, shape, settings["refine"])
                    if len(dmd2) >= 3:
                        cam2, mp2 = self._dmd_detect(dmd2, radius, bg, wait_s, n_avg, exposure_s, "refine")
                        ok = np.isfinite(cam2[:, 0])
                        detected["refine"] = [int(ok.sum()), len(dmd2)]
                        err = np.linalg.norm(cam2[ok] - cal.holo_to_cam(M1, dmd2[ok]), axis=1)
                        good = err < 5.0
                        validation = ({"n": int(ok.sum()), "n_consistent": int(good.sum()),
                                       "rms_cam_px": float(np.sqrt(np.mean(err[good] ** 2))) if good.any() else None,
                                       "max_cam_px": float(err.max())} if ok.any() else None)
                        self.logg.info(f"DMD calibration validation (coarse model on refine spots): {validation}")
                        dmd_all.append(dmd2)
                        cam_all.append(cam2)
                        mp = np.maximum(mp1, mp2)
                    else:
                        self.logg.warning("DMD refine grid: too few points on the DMD; skipped")
                dmd_all, cam_all = np.vstack(dmd_all), np.vstack(cam_all)
                M, res, inl = cal.fit_affine_robust(cam_all, dmd_all)
                ok_q, _, why_q = cal.calibration_quality(res, inl)
                stamp = time.strftime("%Y%m%d%H%M%S")
                base = os.path.join(self.path, f"{stamp}_dmd_affine_calibration" + ("" if ok_q else "_rejected"))
                meta = {"camera_roi": roi, "dmd_shape": list(shape), "dmd_orientation_upside_down_invert": orient,
                        "spot_radius_dmd_px": radius, "settle_ms": settings["settle_ms"], "n_avg": n_avg,
                        "settings": settings, "validation": validation, "detected": detected,
                        "applied": ok_q, "rejected_because": why_q}
                data = dmdp.save_calibration(base + ".json", M, cam_all, dmd_all, res, meta, inliers=inl)
                tf.imwrite(base + "_maxproj.tif", mp.astype(np.float32))
                if not ok_q:
                    raise RuntimeError("calibration rejected: " + "; ".join(why_q)
                                       + f". Saved for inspection: {os.path.basename(base)}.json")
                self.dmd_affine, self.dmd_calib_meta, self.dmd_calib_file = M, meta, base + ".json"
                self._dmd_calib_result = (data, cam_all, mp, base + ".json")
                self.logg.info(f"DMD calibration saved: {base}.json; rms {data['rms_cam_px']:.2f} px over "
                               f"{data['n_inliers']} consistent spots; outliers {data['outliers']}")
            except Exception as e:
                error[0] = str(e)
                if not self._calib_abort.is_set():
                    self.logg.error(f"DMD calibration failed: {e}")
            finally:
                try:
                    self._dmd_project(dmdp.blank(shape))
                except Exception:
                    pass

        def finish():
            if self._dmd_calib_result is None:
                why = "aborted" if self._calib_abort.is_set() else f"failed: {error[0] or 'see log'}"
                self.dmd_panel.set_calibration_status(f"Calibration: {why}" + ("; previous calibration kept"
                                                                               if self.dmd_affine is not None else ""))
                self._show_calib_outcome("DMD Auto Calibrate: calibration NOT changed", why)
                return
            data, cam_pts, mp, path = self._dmd_calib_result
            self.viewer.set_graph_image(mp)
            ok = np.all(np.isfinite(cam_pts), axis=1)
            self.viewer.show_calibration_points(cam_pts[ok, 0], cam_pts[ok, 1])
            self._dmd_set_calib_status(data, os.path.basename(path))
            sm, val = data["summary"], data["meta"].get("validation") or {}
            self._show_calib_outcome(
                "DMD Auto Calibrate: calibration applied",
                f"{os.path.basename(path)}\nfit error rms {data['rms_cam_px']:.2f} camera px"
                + (f", independent check rms {val['rms_cam_px']:.2f} px" if val.get("rms_cam_px") is not None else "")
                + "\nspots detected: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in data["meta"]["detected"].items())
                + f"; used {data.get('n_inliers')} consistent"
                + f"\nrotation {sm['rotation_deg']:.1f} deg, scale {sm['scale_x']:.4f} / {sm['scale_y']:.4f} "
                  f"DMD px per camera px" + (", mirrored" if sm["mirrored"] else "") + f", shear {sm['shear']:.3f}")

        self._after_task = finish
        self._calib_dialog("DMD Auto Calibration")
        self.run_task(task=task)

    def _dmd_set_calib_status(self, data, name):
        sm = data.get("summary", {})
        self.dmd_panel.set_calibration_status(
            f"{name}: rms {data.get('rms_cam_px', float('nan')):.2f} px, rot {sm.get('rotation_deg', 0):.1f} deg, "
            f"scale {sm.get('scale_x', 0):.3f}/{sm.get('scale_y', 0):.3f}{', mirrored' if sm.get('mirrored') else ''}")

    @pyqtSlot()
    def dmd_load_calibration(self):
        fn = self.vw.get_file_name()
        if fn is None:
            return
        try:
            M, data = dmdp.load_calibration(fn)
        except Exception as e:
            self.logg.error(f"Error loading DMD calibration: {e}")
            return
        self._dmd_apply_calibration(fn, M, data)

    def _dmd_apply_calibration(self, fn, M, data, how="loaded"):
        self.dmd_affine, self.dmd_calib_meta, self.dmd_calib_file = M, data.get("meta", {}), fn
        self.logg.info(f"DMD calibration {how}: {fn} (created {data.get('created', '?')})")
        self._dmd_set_calib_status(data, f"{os.path.basename(fn)} ({how})")
        mism = self._dmd_calibration_mismatches()
        for msg in mism:
            self.logg.warning(f"DMD calibration mismatch: {msg}")
        if mism:
            self.dmd_panel.set_calibration_status(self.dmd_panel.QLabel_DMD_Calib_Status.text()
                                                  + " | MISMATCH: " + "; ".join(mism))

    def _dmd_calibration_mismatches(self):
        meta, out = self.dmd_calib_meta or {}, []
        roi = list(self.ctrl_panel.get_scmos_roi())
        if meta.get("camera_roi") not in (None, roi):
            out.append(f"camera ROI/binning {roi} vs calibration {meta.get('camera_roi')}")
        orient = list(self.dmd_panel.get_orientation())
        if meta.get("dmd_orientation_upside_down_invert") not in (None, orient):
            out.append(f"DMD upside down / invert {orient} vs calibration "
                       f"{meta.get('dmd_orientation_upside_down_invert')}")
        if meta.get("dmd_shape") not in (None, list(self.dmd_shape)):
            out.append(f"DMD {list(self.dmd_shape)} vs calibration {meta.get('dmd_shape')}")
        return out

    def _dmd_load_latest_calibration(self):
        """At start-up: load the newest *_dmd_affine_calibration.json from the data folders."""
        root = os.path.dirname(os.path.abspath(self.path))
        files = glob.glob(os.path.join(root, "*", "*_dmd_affine_calibration.json")) + \
            glob.glob(os.path.join(self.path, "*_dmd_affine_calibration.json"))
        for f in sorted(set(files), key=os.path.getmtime, reverse=True):
            try:
                M, data = dmdp.load_calibration(f)
            except Exception as e:
                self.logg.warning(f"Skipping unreadable DMD calibration {f}: {e}")
                continue
            self._dmd_apply_calibration(f, M, data, how="auto-loaded, newest")
            return
        self.logg.info("No camera-DMD calibration found; run DMD Auto Calibrate before projecting spots")

    @pyqtSlot(dict)
    def dmd_check_spots(self, settings):
        """Project every picked spot alone, then all at once, and measure where they land."""
        if self.dmd_affine is None:
            self._show_calib_outcome("DMD Check Spots: no calibration", "Run DMD Auto Calibrate (or Load Calib) first.")
            return
        spots = self.viewer.get_target_spots()
        if not spots:
            self._show_calib_outcome("DMD Check Spots: no spots", "Pick or load spots first.")
            return
        if not self._dmd_calib_prepare():
            return
        picked = np.array([[x, y] for x, y, _, _ in spots], float)
        pts = cal.cam_to_holo(self.dmd_affine, picked)
        exposure_s = max(float(getattr(self.devs.camera, "t_exposure", 20) or 20), 1.0) * 1e-3
        wait_s = settings["settle_ms"] * 1e-3 + 2 * exposure_s
        n_avg, radius, shape = settings["n_avg"], settings["radius"], self.dmd_shape
        mism = self._dmd_calibration_mismatches()
        result = {}

        def task():
            try:
                pats = [dmdp.blank(shape)] + [dmdp.disks(shape, [p], radius) for p in pts] + \
                       [dmdp.disks(shape, pts, radius)]
                frames = self._dmd_measure(pats, wait_s, n_avg, exposure_s)
                bg = frames[0]
                diffs = [np.clip(f - bg, 0, None) for f in frames[1:]]
                singles = np.array([dmdp.detect(d)[0] for d in diffs[:-1]])
                multi, _ = cal.find_peaks(diffs[-1], len(pts), window=15)
                es = np.hypot(*(singles - picked).T)
                em = np.array([np.min(np.hypot(*(multi - q).T)) if len(multi) else np.nan for q in picked])
                base = os.path.join(self.path, time.strftime("%Y%m%d%H%M%S") + "_dmd_check_spots")
                ru.write_json(base + ".json", {
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"), "calibration_file": self.dmd_calib_file,
                    "settings_mismatches": mism, "spot_radius_dmd_px": radius, "picked_cam": picked.tolist(),
                    "dmd_px": pts.tolist(), "single_landed_cam": singles.tolist(), "single_error_px": es.tolist(),
                    "all_at_once_landed_cam": multi.tolist(), "all_at_once_error_px": em.tolist(),
                    "camera_roi": list(self.ctrl_panel.get_scmos_roi())})
                tf.imwrite(base + "_frames.tif", np.stack(frames).astype(np.float32))
                result.update(singles=singles, multi=multi, es=es, em=em, path=base + ".json",
                              img=np.max(diffs, axis=0))
            except Exception as e:
                result["error"] = str(e)
                if not self._calib_abort.is_set():
                    self.logg.error(f"DMD Check Spots failed: {e}")
            finally:
                try:
                    self._dmd_project(dmdp.blank(shape))
                except Exception:
                    pass

        def finish():
            if "es" not in result:
                why = "aborted" if self._calib_abort.is_set() else f"failed: {result.get('error', 'see log')}"
                self._show_calib_outcome("DMD Check Spots: " + why.split(":")[0], why)
                return
            es, em = result["es"], result["em"]
            self.viewer.set_graph_image(result["img"])
            p = np.vstack([result["singles"][np.isfinite(result["singles"][:, 0])], result["multi"]])
            self.viewer.show_calibration_points(p[:, 0], p[:, 1])
            fmt = lambda e: ("not detected" if not np.isfinite(e).any() else
                             f"rms {np.sqrt(np.nanmean(e ** 2)):.1f} px, max {np.nanmax(e):.1f} px"
                             + (f", {int(np.isnan(e).sum())} not detected" if np.isnan(e).any() else ""))
            ok = np.isfinite(es).all() and np.nanmax(es) <= 3
            verdict = ("Spots land where picked." if ok else
                       "Spots miss: the DMD calibration does not match this setup (camera ROI / binning, DMD "
                       "orientation, focus) - run DMD Auto Calibrate again.")
            if mism:
                verdict += "\nSettings changed since calibration: " + "; ".join(mism)
            per = "\n".join(f"  spot {i}: single {a:.1f} px, all-at-once {b:.1f} px" for i, (a, b) in enumerate(zip(es, em)))
            self.dmd_panel.set_calibration_status(f"Check Spots: single {fmt(es)}; all-at-once {fmt(em)}")
            self._show_calib_outcome("DMD Check Spots", f"{verdict}\n\nSingle spots: {fmt(es)}\nAll at once: "
                                                        f"{fmt(em)}\n{per}\n\nSaved: {os.path.basename(result['path'])}")

        self._after_task = finish
        self._calib_dialog("DMD Check Spots")
        self.run_task(task=task)
