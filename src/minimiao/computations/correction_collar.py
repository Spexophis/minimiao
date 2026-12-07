# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
Objective correction collar calibration with sub-resolution beads.

A mismatch between the objective's design and the sample (cover glass
thickness, mounting / immersion refractive index, temperature, depth)
causes spherical aberration. The correction collar compensates it; at the
best position the focal spot is smallest and brightest (highest Strehl
ratio) and the axial PSF is symmetric about focus.

The collar also shifts the focus, so every collar position is measured
with a z stack through the beads:

- each bead: peak intensity at best focus (Strehl proxy, the quantity
  optimised), lateral and axial FWHM, and the axial asymmetry (light above
  vs below focus; it changes sign through the optimum);
- the collar search: a coarse sweep over the range, then rounds of finer
  sweeps around the vertex of a parabola fitted to the brightest points;
  each round measures its first position again at its end, so bleaching
  can be taken out of the peak intensities.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


# ---------------------------------------------------------------------------
# bead analysis
# ---------------------------------------------------------------------------
def _fwhm(profile, spacing=1.0):
    """Full width at half maximum of a 1D peak (linear interpolation), or nan
    if the profile does not fall below half maximum on both sides."""
    p = np.asarray(profile, dtype=float)
    if p.size < 3:
        return float("nan")
    i = int(np.argmax(p))
    half = 0.5 * p[i]
    if half <= 0:
        return float("nan")
    left = np.where(p[:i] < half)[0]
    right = np.where(p[i + 1:] < half)[0]
    if not left.size or not right.size:
        return float("nan")
    l0 = left[-1]
    r0 = i + 1 + right[0]
    xl = l0 + (half - p[l0]) / (p[l0 + 1] - p[l0])
    xr = r0 - 1 + (p[r0 - 1] - half) / (p[r0 - 1] - p[r0])
    return float((xr - xl) * spacing)


def find_beads(stack, max_beads=30, min_separation_px=5, edge_px=4, threshold_sigma=6.0):
    """Lateral positions (row, col) of isolated bright spots in the maximum
    projection of a (z, y, x) stack, brightest first."""
    from skimage.feature import peak_local_max
    mip = gaussian_filter(np.asarray(stack, dtype=float).max(axis=0), 1.0)
    bg = float(np.median(mip))
    noise = float(1.4826 * np.median(np.abs(mip - bg))) or float(mip.std()) or 1.0
    peaks = peak_local_max(mip, min_distance=int(max(min_separation_px, 1)),
                           threshold_abs=bg + threshold_sigma * noise,
                           exclude_border=int(max(edge_px, 1)))
    if peaks.size == 0:
        return np.zeros((0, 2), dtype=int)
    order = np.argsort(mip[peaks[:, 0], peaks[:, 1]])[::-1]
    return peaks[order[:max_beads]]


def measure_bead(stack, row, col, z_um, px_um, half_box_px):
    """Peak intensity at best focus, best-focus z, axial / lateral FWHM and the
    axial asymmetry of one bead in a (z, y, x) stack. None if the bead is cut
    by the stack (best focus at its first / last plane, or at the edge)."""
    nz, ny, nx = stack.shape
    r = int(half_box_px)
    if row - r < 0 or col - r < 0 or row + r >= ny or col + r >= nx:
        return None
    sub = np.asarray(stack[:, row - r:row + r + 1, col - r:col + r + 1], dtype=float)
    border = np.concatenate((sub[:, 0, :].ravel(), sub[:, -1, :].ravel(), sub[:, :, 0].ravel(), sub[:, :, -1].ravel()))
    bg = float(np.median(border))
    core = sub[:, r - 1:r + 2, r - 1:r + 2].mean(axis=(1, 2)) - bg  # 3x3 core, per plane
    core_s = gaussian_filter1d(core, 1.0) if nz >= 5 else core
    iz = int(np.argmax(core_s))
    if iz == 0 or iz == nz - 1:
        return None  # focus outside the stack
    y0, y1, y2 = core_s[iz - 1:iz + 2]
    den = y0 - 2 * y1 + y2
    dz = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    dz = float(np.clip(dz, -0.5, 0.5))
    z_step = float(np.median(np.diff(z_um))) if len(z_um) > 1 else 1.0
    z_best = float(np.interp(iz + dz, np.arange(nz), z_um))
    peak = float(y1 - 0.25 * (y0 - y2) * dz)
    if peak <= 0:
        return None
    fwhm_z = _fwhm(core_s, abs(z_step))
    # axial asymmetry: light after vs before the focus, within +-2 axial FWHM
    w = int(np.ceil(2 * (fwhm_z if np.isfinite(fwhm_z) else 3 * abs(z_step)) / abs(z_step)))
    lo, hi = max(iz - w, 0), min(iz + w + 1, nz)
    prof = np.clip(core_s[lo:hi], 0, None)
    k = iz - lo
    before, after = prof[:k].sum(), prof[k + 1:].sum()
    asym = float((after - before) / (after + before)) if after + before > 0 else 0.0
    plane = sub[iz] - bg
    fwhm_x = _fwhm(plane[r - 1:r + 2, :].mean(axis=0), px_um[0])
    fwhm_y = _fwhm(plane[:, r - 1:r + 2].mean(axis=1), px_um[1])
    return {"row": int(row), "col": int(col), "peak": peak, "background": bg, "z_best_um": z_best,
            "fwhm_z_um": fwhm_z, "fwhm_x_um": fwhm_x, "fwhm_y_um": fwhm_y, "asymmetry": asym}


def analyze_bead_stack(stack, z_um, x_um, y_um, bead_box_um=1.5, max_beads=30):
    """Beads of a (z, y, x) confocal stack and their summary.

    Returns {"beads": [...], "n_beads", "peak", "asymmetry", "fwhm_x_um",
    "fwhm_y_um", "fwhm_z_um", "z_best_um"} - medians over the beads (peak:
    mean of the brighter half, less sensitive to dim or clustered beads);
    n_beads 0 when no bead could be measured."""
    stack = np.asarray(stack, dtype=float)
    z_um, x_um, y_um = (np.asarray(a, dtype=float) for a in (z_um, x_um, y_um))
    px = (abs(float(np.median(np.diff(x_um)))) if x_um.size > 1 else 1.0,
          abs(float(np.median(np.diff(y_um)))) if y_um.size > 1 else 1.0)
    half_box = int(max(3, round(0.5 * bead_box_um / min(px))))
    spots = find_beads(stack, max_beads=max_beads, min_separation_px=2 * half_box, edge_px=half_box + 1)
    beads = [b for b in (measure_bead(stack, r, c, z_um, px, half_box) for r, c in spots) if b is not None]
    if beads:  # clusters / aggregates: much wider than the typical bead
        fx = np.array([b["fwhm_x_um"] for b in beads])
        med = np.nanmedian(fx) if np.any(np.isfinite(fx)) else np.nan
        if np.isfinite(med):
            beads = [b for b in beads if not (np.isfinite(b["fwhm_x_um"]) and b["fwhm_x_um"] > 2.0 * med)]
    out = {"beads": beads, "n_beads": len(beads)}
    if not beads:
        out.update(peak=float("nan"), asymmetry=float("nan"), fwhm_x_um=float("nan"), fwhm_y_um=float("nan"),
                   fwhm_z_um=float("nan"), z_best_um=float("nan"))
        return out
    peaks = np.sort([b["peak"] for b in beads])[::-1]
    out["peak"] = float(np.mean(peaks[:max(1, int(np.ceil(len(peaks) / 2)))]))
    for key in ("asymmetry", "fwhm_x_um", "fwhm_y_um", "fwhm_z_um", "z_best_um"):
        vals = np.array([b[key] for b in beads], dtype=float)
        out[key] = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else float("nan")
    return out


# ---------------------------------------------------------------------------
# collar search
# ---------------------------------------------------------------------------
class CollarSearch:
    """Coarse-to-fine search of the collar position with the brightest beads.

    Use: ``pos = search.next_position()`` (None when done), measure, then
    ``search.report(pos, result)`` with the analyze_bead_stack result. A
    position without measurable beads counts as dark (peak 0): far from the
    optimum the aberration (and focus shift) can lose them. Each round ends
    with its brightest position measured again, to take bleaching out of the
    peak intensities."""

    def __init__(self, lo, hi, n_points=7, rounds=3, shrink=0.35, min_step=10, n_fine=5):
        self.lo, self.hi = int(min(lo, hi)), int(max(lo, hi))
        if self.hi - self.lo < 2 * min_step:
            raise ValueError(f"Collar range {self.lo} .. {self.hi} is too small")
        self.n_points, self.n_fine, self.rounds = int(n_points), int(n_fine), int(rounds)
        self.shrink, self.min_step = float(shrink), int(min_step)
        self.history = []  # every measurement: dict(round, position, raw peak, corrected peak, ...)
        self.estimates = []  # best position after each round
        self._round = 0
        self._queue = self._plan(0.5 * (self.lo + self.hi), self.hi - self.lo, self.n_points)
        self._current = []
        self._reference_pending = True
        self.best = None

    def _plan(self, centre, span, n):
        span = max(span, self.min_step * (n - 1))
        c = float(np.clip(centre, self.lo + span / 2, self.hi - span / 2)) if span < self.hi - self.lo else \
            0.5 * (self.lo + self.hi)
        pos = np.unique(np.clip(np.round(np.linspace(c - span / 2, c + span / 2, n)), self.lo, self.hi).astype(int))
        return [int(p) for p in pos]

    def next_position(self):
        if self._queue:
            return self._queue[0]
        return None

    def report(self, position, result):
        position = int(position)
        if not self._queue or self._queue[0] != position:
            raise ValueError(f"Expected a result for collar position {self._queue[:1]}, got {position}")
        self._queue.pop(0)
        n_beads = int(result.get("n_beads", 0) or 0)
        peak = float(result.get("peak", np.nan))
        rec = {"round": self._round, "position": position, "peak_raw": peak if n_beads and np.isfinite(peak) else 0.0,
               "reference": not self._reference_pending, "n_beads": n_beads,
               **{k: result.get(k, np.nan) for k in ("asymmetry", "fwhm_x_um", "fwhm_y_um", "fwhm_z_um", "z_best_um")}}
        self._current.append(rec)
        if not self._queue:
            if self._reference_pending:
                # planned positions done: measure the brightest one again (bleaching)
                best = max(self._current, key=lambda r: r["peak_raw"])
                self._reference_pending = False
                if best["peak_raw"] > 0:
                    self._queue = [best["position"]]
                    return
            self._finish_round()

    def _finish_round(self):
        recs = self._current
        self._current = []
        self._reference_pending = True
        meas = [r for r in recs if not r["reference"]]
        ref = [r for r in recs if r["reference"]]
        decay = 1.0
        if ref:  # exponential decay per acquisition, from the brightest position measured twice
            first = next(i for i, r in enumerate(meas) if r["position"] == ref[0]["position"])
            n = len(recs) - 1 - first
            a, b = meas[first]["peak_raw"], ref[0]["peak_raw"]
            if n > 0 and a > 0 and b > 0:
                decay = float(np.clip((b / a) ** (1.0 / n), 0.5, 1.0))  # brightening is noise, not bleaching
        for i, r in enumerate(recs):
            r["peak"] = r["peak_raw"] / decay ** i
            r["bleach_per_scan"] = 1.0 - decay
        self.history.extend(recs)
        pos = np.array([r["position"] for r in meas], dtype=float)
        val = np.array([r["peak"] for r in meas], dtype=float)
        if pos.size < 3 or not np.any(val > 0):
            self._queue = []
            return
        est = self._vertex(pos, val, all_points=self._round > 0)  # fine rounds: all points
        self.estimates.append(est)
        self.best = est
        self._round += 1
        if self._round < self.rounds:
            step = float(np.median(np.diff(np.sort(pos))))
            self._queue = self._plan(est, max(2 * step * self.shrink * (self.n_fine - 1) / 2, 2 * step * self.shrink),
                                     self.n_fine)
        else:
            self._queue = []

    def predict_focus(self, position):
        """Best-focus z (um) expected at a collar position: from the beads'
        focus at the nearest measured positions (the collar shifts the focus
        smoothly), or None before any bead was found."""
        recs = [r for r in self.history + self._current
                if r["n_beads"] and np.isfinite(r.get("z_best_um", np.nan))]
        if not recs:
            return None
        p = np.array([r["position"] for r in recs], dtype=float)
        z = np.array([r["z_best_um"] for r in recs], dtype=float)
        order = np.argsort(np.abs(p - position))
        p, z = p[order], z[order]
        if p[0] == position or np.unique(p).size < 2:
            return float(z[0])
        j = next(k for k in range(1, p.size) if p[k] != p[0])
        slope = (z[j] - z[0]) / (p[j] - p[0])
        return float(z[0] + slope * (position - p[0]))

    @staticmethod
    def _vertex(pos, val, all_points=False):
        """Collar position of the maximum: vertex of a parabola through the best
        point and its neighbours (``all_points``: through every point, for the
        fine rounds around the optimum), or the best point if that is not a
        maximum."""
        i = int(np.argmax(val))
        lo, hi = max(i - 1, 0), min(i + 2, pos.size)
        if hi - lo < 3:  # best at an end of the sweep
            lo, hi = (0, 3) if i == 0 else (pos.size - 3, pos.size)
        if all_points:
            lo, hi = 0, pos.size
        c = np.polyfit(pos[lo:hi] - pos[i], val[lo:hi], 2)
        if c[0] < 0:
            v = pos[i] - c[1] / (2 * c[0])
            if pos[lo] <= v <= pos[hi - 1]:
                return int(round(v))
        return int(pos[i])

    def asymmetry_zero(self):
        """Collar position where the axial asymmetry changes sign (linear fit of
        the last round's measurements), or None."""
        recs = [r for r in self.history if not r["reference"] and np.isfinite(r.get("asymmetry", np.nan))]
        if not recs:
            return None
        last = max(r["round"] for r in recs)
        rr = [r for r in recs if r["round"] == last] or recs
        if len(rr) < 2:
            return None
        p = np.array([r["position"] for r in rr], dtype=float)
        a = np.array([r["asymmetry"] for r in rr], dtype=float)
        slope, icpt = np.polyfit(p, a, 1)
        if slope == 0:
            return None
        z = -icpt / slope
        return int(round(z)) if self.lo <= z <= self.hi else None


def plot_collar_search(search, path, title=""):
    """Peak intensity, axial asymmetry and FWHM against the collar position."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(14, 4.2), dpi=110)
    ax0, ax1, ax2 = fig.subplots(1, 3)
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    for rnd in sorted({r["round"] for r in search.history}):
        rr = [r for r in search.history if r["round"] == rnd and not r["reference"]]
        if not rr:
            continue
        c = colors[rnd % len(colors)]
        p = [r["position"] for r in rr]
        ax0.plot(p, [r["peak"] for r in rr], "o-", color=c, label=f"round {rnd + 1}")
        ax1.plot(p, [r["asymmetry"] for r in rr], "o-", color=c)
        ax2.plot(p, [r["fwhm_z_um"] for r in rr], "o-", color=c)
        ax2.plot(p, [0.5 * (r["fwhm_x_um"] + r["fwhm_y_um"]) for r in rr], "s--", color=c, alpha=0.6)
    for ax in (ax0, ax1, ax2):
        if search.best is not None:
            ax.axvline(search.best, color="k", lw=0.8, ls=":")
        ax.set_xlabel("correction collar position")
    ax0.set_ylabel("bead peak (bleaching corrected)")
    ax0.set_title(f"peak intensity - best {search.best}", fontsize=9)
    ax0.legend(fontsize=8)
    ax1.axhline(0, color="gray", lw=0.5)
    ax1.set_ylabel("axial asymmetry (after - before focus)")
    ax1.set_title("axial PSF asymmetry (0 at the optimum)", fontsize=9)
    ax2.set_ylabel("FWHM (um): axial o, lateral s")
    ax2.set_title("PSF size", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
