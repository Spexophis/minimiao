# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
Galvo scan calibration from a point-scan image of a square grid of known pitch.

The image is taken with the galvo command voltages on its axes (columns: X
volts, rows: Y volts). The grid lines are found row by row (vertical lines)
and column by column (horizontal lines) with sub-pixel centres, numbered
across the image, and every line point is given its grid coordinate
(line number x pitch). A 2D polynomial of the command voltages is fitted to
those coordinates, so the calibration holds

* the scan scale (um per volt) of each axis at the field centre,
* the scan curves X(Vx) and Y(Vy) through the field centre and their
  deviation from a straight line (scan nonlinearity),
* the angle between the two scan axes (orthogonality) and the grid rotation,
* the full mapping (Vx, Vy) -> (X, Y) in um, and its inverse.

The X axis of the result is the direction the spot moves for +Vx at the field
centre; Y is perpendicular to it, towards +Vy. Positions are relative to the
field centre.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, uniform_filter, uniform_filter1d
from scipy.signal import find_peaks


class GridCalibrationError(RuntimeError):
    pass


MIN_LINES_NONLINEARITY = 6  # grid lines per axis needed to measure the scan nonlinearity


def _exponents(degree):
    """(i, j) exponents of the 2D polynomial terms vx**i * vy**j, i + j <= degree."""
    return [(i, d - i) for d in range(degree + 1) for i in range(d, -1, -1)]


def _design(tx, ty, exps):
    tx, ty = np.asarray(tx, dtype=float), np.asarray(ty, dtype=float)
    return np.stack([tx ** i * ty ** j for i, j in exps], axis=-1)


@dataclass
class ScanCalibration:
    """(Vx, Vy) in V -> (X, Y) in um, a 2D polynomial in normalized voltages."""
    center_v: tuple  # (Vx, Vy) of the field centre
    half_range_v: tuple  # voltage normalization
    exponents: list  # [(i, j), ...]
    coef_x: list
    coef_y: list
    pitch_um: float = 10.0
    info: dict = field(default_factory=dict)

    # ---------------- mapping ----------------
    def _t(self, vx, vy):
        return ((np.asarray(vx, dtype=float) - self.center_v[0]) / self.half_range_v[0],
                (np.asarray(vy, dtype=float) - self.center_v[1]) / self.half_range_v[1])

    def to_um(self, vx, vy):
        """Spot position (X, Y) in um for galvo command voltages (Vx, Vy)."""
        tx, ty = self._t(vx, vy)
        a = _design(tx, ty, self.exponents)
        return a @ np.asarray(self.coef_x), a @ np.asarray(self.coef_y)

    def jacobian(self, vx, vy):
        """[[dX/dVx, dX/dVy], [dY/dVx, dY/dVy]] in um/V."""
        tx, ty = self._t(vx, vy)
        cx, cy = np.asarray(self.coef_x), np.asarray(self.coef_y)
        dx = np.zeros(np.broadcast(tx, ty).shape + (len(self.exponents),))
        dy = np.zeros_like(dx)
        for n, (i, j) in enumerate(self.exponents):
            if i:
                dx[..., n] = i * tx ** (i - 1) * ty ** j / self.half_range_v[0]
            if j:
                dy[..., n] = j * tx ** i * ty ** (j - 1) / self.half_range_v[1]
        return np.array([[dx @ cx, dy @ cx], [dx @ cy, dy @ cy]])

    def to_volts(self, x_um, y_um, iterations=20):
        """Galvo voltages (Vx, Vy) that put the spot at (X, Y) um (Newton)."""
        x_um, y_um = np.broadcast_arrays(np.asarray(x_um, dtype=float), np.asarray(y_um, dtype=float))
        j0 = np.linalg.inv(self.jacobian(*self.center_v))
        x0, y0 = self.to_um(*self.center_v)
        vx = self.center_v[0] + j0[0, 0] * (x_um - x0) + j0[0, 1] * (y_um - y0)
        vy = self.center_v[1] + j0[1, 0] * (x_um - x0) + j0[1, 1] * (y_um - y0)
        for _ in range(iterations):
            ex, ey = self.to_um(vx, vy)
            ex, ey = x_um - ex, y_um - ey
            jac = self.jacobian(vx, vy)
            det = jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]
            dvx = (jac[1, 1] * ex - jac[0, 1] * ey) / det
            dvy = (-jac[1, 0] * ex + jac[0, 0] * ey) / det
            vx, vy = vx + dvx, vy + dvy
            if max(np.max(np.abs(dvx)), np.max(np.abs(dvy))) < 1e-9:
                break
        return vx, vy

    @property
    def um_per_volt(self):
        """Scan scale (um/V) of the X and Y galvo at the field centre."""
        jac = self.jacobian(*self.center_v)
        return float(np.hypot(jac[0, 0], jac[1, 0])), float(np.hypot(jac[0, 1], jac[1, 1]))

    def scan_curve(self, axis, volts):
        """Position (um) along the scan axis when only that galvo moves, through
        the field centre: X(Vx) for axis 0, Y(Vy) for axis 1."""
        volts = np.asarray(volts, dtype=float)
        if axis == 0:
            return self.to_um(volts, np.full_like(volts, self.center_v[1]))[0]
        return self.to_um(np.full_like(volts, self.center_v[0]), volts)[1]

    # ---------------- storage ----------------
    def to_dict(self):
        return {"type": "galvo grid calibration", "center_v": list(map(float, self.center_v)),
                "half_range_v": list(map(float, self.half_range_v)),
                "exponents": [list(map(int, e)) for e in self.exponents],
                "coef_x": list(map(float, self.coef_x)), "coef_y": list(map(float, self.coef_y)),
                "pitch_um": float(self.pitch_um), "info": self.info}

    @classmethod
    def from_dict(cls, d):
        return cls(center_v=tuple(d["center_v"]), half_range_v=tuple(d["half_range_v"]),
                   exponents=[tuple(e) for e in d["exponents"]], coef_x=list(d["coef_x"]),
                   coef_y=list(d["coef_y"]), pitch_um=float(d.get("pitch_um", 10.0)), info=d.get("info", {}))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def load(cls, path):
        with open(path, "r") as f:
            return cls.from_dict(json.load(f))

    def summary(self):
        i = self.info
        sx, sy = self.um_per_volt
        linear = int(i.get("degree", 3)) <= 1
        nl_x = ("nonlinearity not measured" if linear else
                f"nonlinearity {i.get('nonlinearity_x_um', float('nan')):.3f} um "
                f"({i.get('nonlinearity_x_pct', float('nan')):.2f} % of {i.get('span_x_um', float('nan')):.1f} um)")
        nl_y = ("nonlinearity not measured" if linear else
                f"nonlinearity {i.get('nonlinearity_y_um', float('nan')):.3f} um "
                f"({i.get('nonlinearity_y_pct', float('nan')):.2f} % of {i.get('span_y_um', float('nan')):.1f} um)")
        lines = [f"Scan calibration ({self.pitch_um:g} um grid, "
                 f"{i.get('n_lines_x', '?')} x {i.get('n_lines_y', '?')} lines, {i.get('n_points', '?')} points)",
                 f"  X: {sx:.4f} um/V, {nl_x}",
                 f"  Y: {sy:.4f} um/V, {nl_y}",
                 f"  Y/X scale {sy / sx:.4f}, axis angle {90 + i.get('skew_deg', float('nan')):.3f} deg, "
                 f"grid rotation {i.get('rotation_deg', float('nan')):.3f} deg",
                 f"  fit residual rms {i.get('residual_rms_um', float('nan')):.3f} um "
                 f"(max {i.get('residual_max_um', float('nan')):.3f} um)"]
        if i.get("warning"):
            lines.append("  " + i["warning"])
        return "\n".join(lines)


class ScanCorrector:
    """Galvo commands that make the scan an ideal one.

    Scan waveforms are built in *nominal* volts: an ideal scanner, linear,
    with perpendicular axes and the same scale on both, ``scale_um_per_v``
    (the X scale of the calibration at its field centre):

        position (um) = scale_um_per_v * (nominal - centre)

    ``command(vx, vy)`` turns nominal volts into the galvo command volts that
    put the spot there according to the calibration (scale of each axis,
    axis angle and scan nonlinearity corrected). The sample rotation stays.
    A lookup table of the exact (Newton) solution makes it fast for long
    waveforms; beyond the calibrated field the correction continues
    linearly with the slope at the nearest edge of the field (smooth).
    """
    N_TABLE = 129

    def __init__(self, cal: ScanCalibration):
        self.cal = cal
        self.center = np.asarray(cal.center_v, dtype=float)
        self.scale_um_per_v = cal.um_per_volt[0]
        # calibrated field in um: the rectangle inside the scanned area
        (x0, x1), (y0, y1) = cal.info.get("volt_range_x"), cal.info.get("volt_range_y")
        t = np.linspace(0, 1, 101)
        lx, _ = cal.to_um(np.full_like(t, min(x0, x1)), y0 + (y1 - y0) * t)
        rx, _ = cal.to_um(np.full_like(t, max(x0, x1)), y0 + (y1 - y0) * t)
        _, by = cal.to_um(x0 + (x1 - x0) * t, np.full_like(t, min(y0, y1)))
        _, ty = cal.to_um(x0 + (x1 - x0) * t, np.full_like(t, max(y0, y1)))
        self.um_box = (float(np.max(lx)), float(np.min(rx)), float(np.max(by)), float(np.min(ty)))
        # a first-order calibration is linear: it holds beyond the calibrated field too
        self.linear = int(cal.info.get("degree", 3)) <= 1
        # nominal-volt box of the table
        self.lo = self.center + np.array([self.um_box[0], self.um_box[2]]) / self.scale_um_per_v
        self.hi = self.center + np.array([self.um_box[1], self.um_box[3]]) / self.scale_um_per_v
        gx = np.linspace(self.lo[0], self.hi[0], self.N_TABLE)
        gy = np.linspace(self.lo[1], self.hi[1], self.N_TABLE)
        nx, ny = np.meshgrid(gx, gy, indexing="ij")
        vx, vy = cal.to_volts(self.scale_um_per_v * (nx - self.center[0]),
                              self.scale_um_per_v * (ny - self.center[1]))
        self.table = (vx, vy)
        # linear continuation outside the table: d(command)/d(nominal) at the centre
        self.lin = np.linalg.inv(cal.jacobian(*cal.center_v)) * self.scale_um_per_v
        # ... and at every table point, so that beyond the calibrated field the
        # correction continues with the slope at the nearest edge (smooth)
        self.slope = [np.gradient(t, gx, gy) for t in self.table]  # [[dX/dnx, dX/dny], [dY/dnx, dY/dny]]

    def nominal_to_um(self, v, axis):
        return self.scale_um_per_v * (np.asarray(v, dtype=float) - self.center[axis])

    def outside(self, vx, vy):
        """True where nominal volts are outside the calibrated field."""
        vx, vy = np.asarray(vx, dtype=float), np.asarray(vy, dtype=float)
        if self.linear:
            return np.zeros(np.broadcast(vx, vy).shape, dtype=bool)
        return (vx < self.lo[0]) | (vx > self.hi[0]) | (vy < self.lo[1]) | (vy > self.hi[1])

    def command(self, vx, vy):
        """Galvo command volts (X, Y) for nominal volts (X, Y)."""
        vx, vy = np.broadcast_arrays(np.asarray(vx, dtype=float), np.asarray(vy, dtype=float))
        cx, cy = np.clip(vx, self.lo[0], self.hi[0]), np.clip(vy, self.lo[1], self.hi[1])
        n = self.N_TABLE - 1
        coords = np.array([(cx - self.lo[0]) / (self.hi[0] - self.lo[0]) * n,
                           (cy - self.lo[1]) / (self.hi[1] - self.lo[1]) * n]).reshape(2, -1)
        out_x = map_coordinates(self.table[0], coords, order=1, mode="nearest").reshape(vx.shape)
        out_y = map_coordinates(self.table[1], coords, order=1, mode="nearest").reshape(vx.shape)
        dx, dy = vx - cx, vy - cy
        if np.any(dx) or np.any(dy):
            def at(a):  # slope table at the clamped points
                return map_coordinates(a, coords, order=1, mode="nearest").reshape(vx.shape)
            (sxx, sxy), (syx, syy) = self.slope
            out_x = out_x + at(sxx) * dx + at(sxy) * dy
            out_y = out_y + at(syx) * dx + at(syy) * dy
        return out_x, out_y

    def describe(self):
        sx, sy = self.cal.um_per_volt
        field = ("linear calibration (scale and axis angle), valid over the whole scan" if self.linear else
                 f"calibrated field X {self.lo[0]:.3f} .. {self.hi[0]:.3f} V, Y {self.lo[1]:.3f} .. {self.hi[1]:.3f} V")
        return (f"1 V = {self.scale_um_per_v:.4f} um on both axes (calibration X {sx:.4f}, Y {sy:.4f} um/V, "
                f"axis angle {90 + self.cal.info.get('skew_deg', 0.0):.3f} deg corrected); {field}")


# ---------------------------------------------------------------------------
# grid line detection
# ---------------------------------------------------------------------------
def _period_px(img, axis):
    """Grid period (pixels) along ``axis`` from the mean power spectrum of the
    image lines along that axis (periods from 4 px to half the image). A first
    estimate: the detected lines refine it."""
    a = np.moveaxis(img, axis, -1)
    a = a - a.mean(axis=-1, keepdims=True)
    n = a.shape[-1]
    spec = (np.abs(np.fft.rfft(a * np.hanning(n), axis=-1)) ** 2).mean(axis=tuple(range(a.ndim - 1)))
    k_lo, k_hi = 2, max(min(n // 4, spec.size - 1), 3)
    if k_hi <= k_lo + 1:
        raise GridCalibrationError(f"Image too small along {'X' if axis == 1 else 'Y'} ({n} px)")
    k = k_lo + int(np.argmax(spec[k_lo:k_hi]))
    kf = float(k)
    if spec[k] >= spec[k - 1] and spec[k] >= spec[k + 1]:  # parabolic peak refinement
        y0, y1, y2 = np.log(spec[k - 1:k + 2] + 1e-30)
        den = y0 - 2 * y1 + y2
        if den < 0:
            kf += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    return n / kf


def _smooth(img, sigma):
    """Fast Gaussian-like blur: three box filters (cost independent of sigma)."""
    w = int(round(np.sqrt(4.0 * sigma * sigma + 1.0)))  # 3 boxes of width w: variance 3 (w^2 - 1) / 12
    if w < 2:
        return img
    out = img
    for _ in range(3):
        out = uniform_filter(out, size=w, mode="reflect")
    return out


def _flatten(img, sigma):
    """Remove slow intensity changes (vignetting, uneven illumination,
    detector gain) on scales much larger than the grid: subtract the local
    mean and divide by the local spread (Gaussian windows of ``sigma`` px)."""
    m = _smooth(img, sigma)
    d = img - m
    sd = np.sqrt(_smooth(d * d, sigma))
    valid = sd > 0.3 * np.median(sd)  # regions without signal (e.g. scan turn-around) stay flat
    return np.where(valid, d / np.maximum(sd, 1e-12), 0.0)


def _bright_lines(img, period):
    """True if the grid lines are brighter than the squares (an OR of the two
    line sets is bright), False for dark lines on bright squares."""
    col = gaussian_filter1d(img.mean(axis=0), max(period / 8, 1))
    row = gaussian_filter1d(img.mean(axis=1), max(period / 8, 1))
    hx, hy = col > np.median(col), row > np.median(row)
    both = img[np.ix_(hy, hx)].mean()
    none = img[np.ix_(~hy, ~hx)].mean()
    one = np.concatenate((img[np.ix_(hy, ~hx)].ravel(), img[np.ix_(~hy, hx)].ravel())).mean()
    return one > 0.5 * (both + none)


def _line_centres(profile, period, min_prominence):
    """Sub-pixel centres and half-maximum widths of the bright lines in a 1D profile."""
    peaks, props = find_peaks(profile, distance=max(0.6 * period, 2), prominence=min_prominence)
    half = max(int(round(0.3 * period)), 1)
    centres, widths = [], []
    for p in peaks:
        lo, hi = max(p - half, 0), min(p + half + 1, profile.size)
        seg = profile[lo:hi]
        w = seg - seg.min()
        w = np.where(w > 0.5 * w.max(), w, 0.0)  # upper half of the line
        if w.sum() <= 0:
            continue
        if (lo == 0 and w[0] > 0) or (hi == profile.size and w[-1] > 0):
            continue  # line cut by the image edge
        centres.append(float((np.arange(lo, hi) * w).sum() / w.sum()))
        widths.append(float(np.count_nonzero(w)))
    return np.asarray(centres), np.asarray(widths)


def _track_lines(rows_centres, period):
    """Number the lines found in successive image rows consistently.

    ``rows_centres``: list of (row, centres). Starts from the row with the most
    lines and walks to both ends, matching each centre to the nearest line seen
    in the previous rows. Returns arrays (row, centre, line_number)."""
    valid = [(r, c) for r, c in rows_centres if c.size]
    if not valid:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    n_max = max(c.size for _, c in valid)
    rows = [r for r, _ in valid]
    mid = np.median(rows)
    start = min((k for k, (r, c) in enumerate(valid) if c.size == n_max), key=lambda k: abs(valid[k][0] - mid))
    out = []

    def walk(order, known):
        for k in order:
            r, cs = valid[k]
            idx = np.array(sorted(known))
            pos = np.array([known[i] for i in idx])
            for c in cs:
                j = int(np.argmin(np.abs(pos - c)))
                d = c - pos[j]
                n = idx[j] + int(np.round(d / period))
                ref = known.get(n)
                if ref is None or abs(c - ref) < 0.3 * period:
                    known[n] = c
                    out.append((r, c, n))

    r0, c0 = valid[start]
    seed = {n: c for n, c in enumerate(c0)}
    out.extend((r0, c, n) for n, c in enumerate(c0))
    walk(range(start + 1, len(valid)), dict(seed))
    walk(range(start - 1, -1, -1), dict(seed))
    a = np.array(out)
    return a[:, 0], a[:, 1], a[:, 2].astype(int)


def detect_grid_lines(image, bright=None, band=3, min_points=5):
    """Find the grid lines of ``image`` (rows = Y, columns = X).

    Returns ``(vert, horz, info)`` where ``vert`` holds (row, column, number) of
    points on the vertical lines (constant X) and ``horz`` (row, column, number)
    of points on the horizontal lines, in sub-pixel image coordinates."""
    img = np.asarray(image, dtype=float)
    if img.ndim != 2 or min(img.shape) < 16:
        raise GridCalibrationError(f"Need a 2D image, got shape {img.shape}")
    lo, hi = np.percentile(img, (1, 99.5))
    if hi <= lo:
        raise GridCalibrationError("The image is empty (no contrast)")
    img = np.clip((img - lo) / (hi - lo), 0, 1)
    img = gaussian_filter(img, 1.0)
    # period from an image flattened on a scale far above any usable grid period
    flat0 = _flatten(img, min(img.shape) / 8)
    px, py = _period_px(flat0, 1), _period_px(flat0, 0)
    # then flatten on a few grid periods, which evens out the line contrast
    img = _flatten(img, 1.5 * max(px, py))
    if bright is None:
        bright = _bright_lines(img, 0.5 * (px + py))
    if not bright:
        img = -img

    def lines(a, period):
        # profiles along axis 1 (one per band of rows) -> points on lines across it
        prof = uniform_filter1d(a, size=band, axis=0)
        prom = 0.25 * (np.percentile(prof, 95) - np.percentile(prof, 5))
        found = [(r, *_line_centres(prof[r], period, prom)) for r in range(0, a.shape[0], max(band // 2, 1))]
        # period from the spacing of neighbouring lines (the spectrum only
        # resolves it roughly when few periods fit in the image)
        gaps = np.concatenate([np.diff(c) for _, c, _ in found if c.size > 1] or [np.zeros(0)])
        gaps = gaps[(gaps > 0.6 * period) & (gaps < 2.6 * period)] if gaps.size else gaps
        if gaps.size:
            g = np.median(gaps)
            # a spectral harmonic (half the period) shows as gaps of ~2 periods
            if abs(g / period - round(g / period)) < 0.25 and abs(g / period - 1) > 0.15:
                period = g  # line windows sized for the right period
                found = [(r, *_line_centres(prof[r], period, prom)) for r in range(0, a.shape[0], max(band // 2, 1))]
            elif abs(g / period - round(g / period)) < 0.25:
                period = g
        widths = np.concatenate([w for _, _, w in found]) if found else np.zeros(0)
        if widths.size:
            # a line cut by a region without signal (e.g. the scan turn-around) is
            # narrower than the others and its centre is off: leave it out
            w_min = 0.75 * np.median(widths)
            found = [(r, c[w >= w_min]) for r, c, w in found]
        else:
            found = []
        return (*_track_lines(found, period), period)

    r, c, n, px = lines(img, px)
    vert = np.stack((r, c, n), axis=1) if r.size else np.zeros((0, 3))
    cc, rr, m, py = lines(img.T, py)
    horz = np.stack((rr, cc, m), axis=1) if cc.size else np.zeros((0, 3))

    # drop lines seen in only a few rows / columns (edges, dirt)
    def keep(pts, size):
        if not pts.size:
            return pts
        nums, counts = np.unique(pts[:, 2], return_counts=True)
        ok = nums[counts >= max(min_points, 0.2 * size / max(band // 2, 1))]
        return pts[np.isin(pts[:, 2], ok)]

    vert, horz = keep(vert, img.shape[0]), keep(horz, img.shape[1])
    info = {"period_x_px": float(px), "period_y_px": float(py), "bright_lines": bool(bright)}
    return vert, horz, info


# ---------------------------------------------------------------------------
# calibration fit
# ---------------------------------------------------------------------------
def _fit(a, target, outlier_um):
    keep = np.ones(target.size, dtype=bool)
    for _ in range(5):
        coef, *_ = np.linalg.lstsq(a[keep], target[keep], rcond=None)
        res = target - a @ coef
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = np.abs(res) < max(4 * mad, outlier_um)
        if np.array_equal(new, keep):
            break
        keep = new
    return coef, res, keep


def calibrate_grid(image, x_volts, y_volts, pitch_um=10.0, degree=3, bright=None, band=3):
    """Galvo scan calibration from a point-scan image of a square grid.

    ``image``: (rows, columns) = (Y, X); ``x_volts`` / ``y_volts``: galvo command
    voltage of every column / row (the scan's display axes); ``pitch_um``: grid
    period; ``degree``: order of the 2D polynomial (3 covers the usual scan
    distortions; 1 fits scale, rotation and skew only)."""
    img = np.asarray(image, dtype=float)
    x_volts, y_volts = np.asarray(x_volts, dtype=float), np.asarray(y_volts, dtype=float)
    if img.shape != (y_volts.size, x_volts.size):
        raise GridCalibrationError(f"Image shape {img.shape} does not match the axes "
                                   f"({y_volts.size} rows, {x_volts.size} columns)")
    vert, horz, det = detect_grid_lines(img, bright=bright, band=band)
    n_vx, n_hy = np.unique(vert[:, 2]).size if vert.size else 0, np.unique(horz[:, 2]).size if horz.size else 0
    if n_vx < 2 or n_hy < 2:
        raise GridCalibrationError(f"Found {n_vx} vertical and {n_hy} horizontal grid lines; need at least 2 "
                                   f"each (grid period {det['period_x_px']:.1f} x {det['period_y_px']:.1f} px). "
                                   f"Scan a larger field or use a finer step so that several grid squares "
                                   f"are in the image.")
    # few lines: a lower order, so the fit follows the scan and not the noise
    degree = int(max(1, min(degree, n_vx - 2, n_hy - 2)))

    def volts(pts):  # sub-pixel (row, column) -> (Vx, Vy)
        cols, rows = pts[:, 1], pts[:, 0]
        return (np.interp(cols, np.arange(x_volts.size), x_volts),
                np.interp(rows, np.arange(y_volts.size), y_volts))

    vvx, vvy = volts(vert)
    hvx, hvy = volts(horz)
    center = (0.5 * (x_volts[0] + x_volts[-1]), 0.5 * (y_volts[0] + y_volts[-1]))
    half = (max(abs(x_volts[-1] - x_volts[0]) / 2, 1e-9), max(abs(y_volts[-1] - y_volts[0]) / 2, 1e-9))
    exps = _exponents(degree)

    def design(vx, vy):
        return _design((vx - center[0]) / half[0], (vy - center[1]) / half[1], exps)

    # grid coordinates u (across the vertical lines) and v (across the horizontal ones)
    cu, res_u, keep_u = _fit(design(vvx, vvy), vert[:, 2] * pitch_um, 0.15 * pitch_um)
    cv, res_v, keep_v = _fit(design(hvx, hvy), horz[:, 2] * pitch_um, 0.15 * pitch_um)

    # rotate the grid frame onto the scan frame: X along +Vx at the centre
    du_dvx, dv_dvx = cu[exps.index((1, 0))] / half[0], cv[exps.index((1, 0))] / half[0]
    du_dvy, dv_dvy = cu[exps.index((0, 1))] / half[1], cv[exps.index((0, 1))] / half[1]
    theta = np.arctan2(dv_dvx, du_dvx)
    c, s = np.cos(theta), np.sin(theta)
    coef_x = c * cu + s * cv
    coef_y = -s * cu + c * cv
    if (-s * du_dvy + c * dv_dvy) < 0:  # Y towards +Vy
        coef_y = -coef_y
    coef_x[0], coef_y[0] = 0.0, 0.0  # positions relative to the field centre

    cal = ScanCalibration(center_v=center, half_range_v=half, exponents=exps,
                          coef_x=coef_x.tolist(), coef_y=coef_y.tolist(), pitch_um=pitch_um)
    jac = cal.jacobian(*center)
    skew = np.degrees(np.arctan2(jac[0, 1], jac[1, 1]))  # Y axis tilt from perpendicular

    def nonlinearity(axis, v):
        pos = cal.scan_curve(axis, v)
        lin = np.polyval(np.polyfit(v, pos, 1), v)
        dev = float(np.max(np.abs(pos - lin)))
        span = float(abs(pos[-1] - pos[0]))
        return dev, span, 100.0 * dev / span if span else float("nan")

    nlx, spx, nlx_pct = nonlinearity(0, x_volts)
    nly, spy, nly_pct = nonlinearity(1, y_volts)
    res = np.concatenate((res_u[keep_u], res_v[keep_v]))
    sx, sy = cal.um_per_volt
    cal.info = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "um_per_volt_x": sx, "um_per_volt_y": sy,
        "volt_range_x": [float(x_volts[0]), float(x_volts[-1])],
        "volt_range_y": [float(y_volts[0]), float(y_volts[-1])],
        "pixel_um_x": sx * float(abs(np.median(np.diff(x_volts)))) if x_volts.size > 1 else None,
        "pixel_um_y": sy * float(abs(np.median(np.diff(y_volts)))) if y_volts.size > 1 else None,
        "span_x_um": spx, "span_y_um": spy,
        "nonlinearity_x_um": nlx, "nonlinearity_x_pct": nlx_pct,
        "nonlinearity_y_um": nly, "nonlinearity_y_pct": nly_pct,
        "rotation_deg": float(np.degrees(theta)), "skew_deg": float(skew),
        "residual_rms_um": float(np.sqrt(np.mean(res ** 2))), "residual_max_um": float(np.max(np.abs(res))),
        "n_lines_x": int(n_vx), "n_lines_y": int(n_hy), "n_points": int(keep_u.sum() + keep_v.sum()),
        "n_outliers": int((~keep_u).sum() + (~keep_v).sum()), "degree": int(degree), **det,
    }
    n_all = keep_u.size + keep_v.size
    if cal.info["residual_rms_um"] > 0.1 * pitch_um or cal.info["n_outliers"] > 0.3 * n_all:
        raise GridCalibrationError(
            f"The detected lines do not form a regular {pitch_um:g} um grid (fit residual "
            f"{cal.info['residual_rms_um']:.2f} um, {cal.info['n_outliers']} of {n_all} points rejected): "
            f"the image shows no clear grid. Check the detector, focus and laser power.")
    if min(n_vx, n_hy) < MIN_LINES_NONLINEARITY:
        cal.info["warning"] = (f"{n_vx} x {n_hy} grid lines: scale and axis angle calibrated; the scan "
                               f"nonlinearity is measured from {MIN_LINES_NONLINEARITY} lines per axis "
                               f"(a larger scan range), if needed.")
    cal._points = {"vert": vert, "horz": horz, "grid_u": cu, "grid_v": cv}
    return cal


def plot_calibration(cal, image, x_volts, y_volts, path):
    """Save a figure of the detected lines, the scan curves and their deviation
    from a straight line. Uses a figure without pyplot (any thread)."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(14, 4.5), dpi=110)
    ax0, ax1, ax2 = fig.subplots(1, 3)
    x_volts, y_volts = np.asarray(x_volts, dtype=float), np.asarray(y_volts, dtype=float)
    ext = (x_volts[0], x_volts[-1], y_volts[-1], y_volts[0])
    ax0.imshow(image, cmap="gray", extent=ext, aspect="equal")
    pts = getattr(cal, "_points", None)
    if pts is not None:
        for key, colour in (("vert", "tab:red"), ("horz", "tab:cyan")):
            p = pts[key]
            ax0.plot(np.interp(p[:, 1], np.arange(x_volts.size), x_volts),
                     np.interp(p[:, 0], np.arange(y_volts.size), y_volts), ".", ms=1, color=colour)
    if pts is not None and "grid_u" in pts:  # fitted grid lines (line number x pitch)
        vx, vy = np.meshgrid(x_volts, y_volts)
        a = _design((vx - cal.center_v[0]) / cal.half_range_v[0], (vy - cal.center_v[1]) / cal.half_range_v[1],
                    cal.exponents)
        for key in ("grid_u", "grid_v"):
            g = (a @ pts[key]) / cal.pitch_um
            levels = np.arange(np.floor(g.min()), np.ceil(g.max()) + 1)
            ax0.contour(vx, vy, g, levels=levels, colors="yellow", linewidths=0.6, alpha=0.8)
    ax0.set_xlim(ext[0], ext[1])
    ax0.set_ylim(ext[2], ext[3])
    ax0.set_title(f"lines found; yellow: fitted {cal.pitch_um:g} um grid", fontsize=9)
    ax0.set_xlabel("X galvo (V)")
    ax0.set_ylabel("Y galvo (V)")
    sx, sy = cal.um_per_volt
    for axis, (volts, name, scale) in enumerate(((x_volts, "X", sx), (y_volts, "Y", sy))):
        pos = cal.scan_curve(axis, volts)
        lin = np.polyval(np.polyfit(volts, pos, 1), volts)
        ax1.plot(volts, pos, label=f"{name}: {scale:.3f} um/V")
        ax2.plot(volts, pos - lin, label=name)
    ax1.set_xlabel("command (V)")
    ax1.set_ylabel("position (um)")
    ax1.set_title("scan curves through the field centre", fontsize=9)
    ax1.legend(fontsize=8)
    if int(cal.info.get("degree", 3)) <= 1:
        ax2.cla()
        ax2.text(0.5, 0.5, "linear fit (few grid lines):\nnonlinearity not measured", ha="center", va="center",
                 transform=ax2.transAxes, fontsize=9)
    ax2.axhline(0, color="gray", lw=0.5)
    ax2.set_xlabel("command (V)")
    ax2.set_ylabel("deviation from straight line (um)")
    ax2.set_title("scan nonlinearity", fontsize=9)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(fontsize=8)
    fig.suptitle(cal.summary().splitlines()[0], fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
