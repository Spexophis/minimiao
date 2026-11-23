# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
Single-bead PSF quality from widefield 3D stacks, used as the image metric of the DM system-flat loop.

Workflow
--------
1. ``find_single_beads`` runs once on the reference stack (the starting DM command). It detects beads on the
   z max-projection and keeps only those that are usable as point-like probes: isolated, away from the lateral
   border, focus inside the stack, not saturated, and single: a rotated 2D Gaussian fit of the in-focus plane
   must be about as narrow as the narrowest beads, round, and fit well (clusters fail one of these). 100 nm and
   200 nm beads are then told apart by a gap in their focal-plane flux, and beads much brighter than the median
   of their class are rejected as unresolved doublets.
2. ``measure_beads`` is run on every stack of the scan. Each bead is re-centred inside a 3D search window around
   its original reference position (+/-search laterally for coma/tilt, +/-search_z axially for defocus and
   spherical aberration), then its quality is computed on a background-subtracted 3D crop around the new
   centre. A bead whose best position lands on the edge of the window has moved further than allowed and is
   not measured in that stack.
3. ``aggregate`` normalises every bead to its own mean over one mode's amplitude scan (this removes the
   brightness difference between 100/200 nm beads and slow bleaching between modes) and returns the median
   across beads together with a robust standard error, which the loop uses as the error bar of the fit.

Metrics (all "higher is better", so ``image_processor.peak_find`` applies):
    "Peak/Flux"   peak voxel / integrated focal-plane flux of the bead (Strehl-like, bleaching invariant)
    "1/FWHM3D"    1 / (FWHMx * FWHMy * FWHMz) in um^-3
    "Peak"        background-subtracted peak voxel (sensitive to bleaching)
"""

from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit

METRICS = ("Peak/Flux", "1/FWHM3D", "Peak")
BEAD_CLASSES = ("All", "100 nm", "200 nm")


@dataclass
class BeadParams:
    dx: float = 0.054  # lateral pixel size, um
    dz: float = 0.1  # z step, um
    wl: float = 0.505  # emission wavelength, um
    na: float = 1.3
    threshold: float = 8.0  # detection threshold, in robust noise sigmas of the band-passed projection
    min_separation: float = 2.0  # um, minimum distance to any other detected spot
    lateral_half: float = 0.8  # um, half-width of the lateral crop used for the metric
    axial_half: float = 1.0  # um, half-height of the axial crop used for the metric
    # re-centring on every stack, always around the bead's ORIGINAL (reference stack) position:
    search: float = 0.4  # um, lateral search radius (coma / tilt shift the bead sideways)
    search_z: float = 1.0  # um, axial search radius (defocus / spherical aberration shift the focus)
    max_beads: int = 100
    bead_class: str = "All"
    min_snr: float = 20.0  # kept beads need this SNR (weaker detections only count as neighbours)
    # single-bead shape test on the in-focus plane (rotated 2D Gaussian fit). The width limit is relative to the
    # narrowest half of the candidates, so it follows the PSF of the (still aberrated) system:
    #   fit FWHM(major) <= width_tol * sqrt(w_ref^2 + bead_broadening^2)
    width_tol: float = 1.15
    bead_broadening: float = 0.10  # um, extra image width a 200 nm bead adds to the PSF
    max_ellipticity: float = 1.3  # fit FWHM major / minor
    max_residual: float = 0.05  # rms fit residual / amplitude (noise corrected); clusters fit badly
    saturation: float | None = None  # raw value at/above which a bead is rejected; None: dtype max for ints

    @property
    def fwhm_lateral(self):
        return 0.51 * self.wl / self.na

    @property
    def h(self):
        return max(3, int(np.ceil(self.lateral_half / self.dx)))

    @property
    def hz(self):
        return max(2, int(np.ceil(self.axial_half / self.dz)))


@dataclass
class Bead:
    z: int
    y: int
    x: int
    flux: float = 0.0
    snr: float = 0.0
    size_class: str = "?"
    info: dict = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────

def _robust_sigma(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    med = np.median(a)
    return 1.4826 * np.median(np.abs(a - med)) + 1e-12


def _fwhm_1d(profile, spacing):
    """FWHM of a background-subtracted 1D profile by linear interpolation of the half-max crossings around its
    maximum. NaN if the profile does not drop below half max on both sides."""
    p = np.asarray(profile, dtype=np.float64)
    i = int(np.argmax(p))
    pk = p[i]
    if pk <= 0:
        return np.nan
    half = pk / 2.0
    left = np.where(p[:i] < half)[0]
    right = np.where(p[i + 1:] < half)[0]
    if left.size == 0 or right.size == 0:
        return np.nan
    il = left[-1]
    ir = i + 1 + right[0]
    xl = il + (half - p[il]) / (p[il + 1] - p[il])
    xr = ir - 1 + (p[ir - 1] - half) / (p[ir - 1] - p[ir])
    return (xr - xl) * spacing


def _crop(stack, z, y, x, hz, h):
    return stack[z - hz:z + hz + 1, y - h:y + h + 1, x - h:x + h + 1]


def _background(crop):
    """Median of the lateral border of the crop (all planes): local background incl. out-of-focus haze."""
    border = np.concatenate([crop[:, 0, :].ravel(), crop[:, -1, :].ravel(),
                             crop[:, 1:-1, 0].ravel(), crop[:, 1:-1, -1].ravel()])
    return float(np.median(border))


def _bead_quantities(crop, p: BeadParams):
    """All per-bead quantities of one background-subtracted-able 3D crop centred on the bead."""
    c = crop.astype(np.float64) - _background(crop)
    cs = ndimage.gaussian_filter(c, sigma=(0.7, 0.7, 0.7))
    zp, yp, xp = np.unravel_index(int(np.argmax(cs)), cs.shape)
    peak = float(cs[zp, yp, xp])
    z0, z1 = max(0, zp - 1), min(c.shape[0], zp + 2)
    flux = float(c[z0:z1].sum(axis=(1, 2)).mean())
    fx = _fwhm_1d(cs[zp, yp, :], p.dx)
    fy = _fwhm_1d(cs[zp, :, xp], p.dx)
    y0, y1 = max(0, yp - 1), min(c.shape[1], yp + 2)
    x0, x1 = max(0, xp - 1), min(c.shape[2], xp + 2)
    fz = _fwhm_1d(cs[:, y0:y1, x0:x1].mean(axis=(1, 2)), p.dz)
    return dict(peak=peak, flux=flux, fwhm_x=fx, fwhm_y=fy, fwhm_z=fz, off_z=zp - crop.shape[0] // 2,
                off_y=yp - crop.shape[1] // 2, off_x=xp - crop.shape[2] // 2)


def _gauss2d(c, amp, y0, x0, a, b, cc, bg):
    y, x = c
    dy, dx = y - y0, x - x0
    return bg + amp * np.exp(-(a * dy * dy + 2 * b * dy * dx + cc * dx * dx))


def fit_gaussian_2d(plane, p: BeadParams):
    """
    Rotated 2D Gaussian fit of a background-subtracted in-focus plane, in a disk of radius ~2.5 x the expected
    FWHM around its (smoothed) maximum. Returns (fwhm_major, fwhm_minor, residual) in um; residual is the rms
    of the fit residual minus the noise (from the crop border), relative to the fitted amplitude. None if the
    fit fails.
    """
    c = np.asarray(plane, dtype=np.float64)
    cs = ndimage.gaussian_filter(c, 0.7)
    yp, xp = np.unravel_index(int(np.argmax(cs)), c.shape)
    r = max(3, int(round(2.5 * p.fwhm_lateral / p.dx)))
    yy, xx = np.mgrid[:c.shape[0], :c.shape[1]]
    m = (yy - yp) ** 2 + (xx - xp) ** 2 <= r * r
    s0 = p.fwhm_lateral / 2.355 / p.dx
    p0 = [cs[yp, xp], yp, xp, 1 / (2 * s0 * s0), 0.0, 1 / (2 * s0 * s0), 0.0]
    try:
        popt, _ = curve_fit(_gauss2d, (yy[m], xx[m]), c[m], p0=p0, maxfev=4000)
    except (RuntimeError, ValueError):
        return None
    lam = np.linalg.eigvalsh([[popt[3], popt[4]], [popt[4], popt[5]]])
    if popt[0] <= 0 or np.any(lam <= 0):
        return None
    fw = 2.355 * np.sqrt(1 / (2 * lam)) * p.dx  # ascending lambda -> major first
    res = c[m] - _gauss2d((yy[m], xx[m]), *popt)
    border = np.concatenate([c[0], c[-1], c[1:-1, 0], c[1:-1, -1]])
    noise = _robust_sigma(border)
    resid = np.sqrt(max(float(np.mean(res ** 2)) - noise ** 2, 0.0)) / popt[0]
    return float(fw[0]), float(fw[1]), float(resid)


def bead_metric(q, metric):
    if metric == "Peak/Flux":
        return q["peak"] / q["flux"] if q["flux"] > 0 else np.nan
    if metric == "1/FWHM3D":
        v = q["fwhm_x"] * q["fwhm_y"] * q["fwhm_z"]
        return 1.0 / v if np.isfinite(v) and v > 0 else np.nan
    if metric == "Peak":
        return q["peak"]
    raise ValueError(f"Unknown bead metric {metric!r}")


def classify_flux(lf, bandwidth=0.1):
    """
    Size classes from log10 focal-plane flux of beads that already passed the shape test.

    The most common brightness (kernel-density mode) is one single-bead population. Whether it is the 100 nm or
    the 200 nm one is decided by which side has more beads at 2.8-12x (0.45-1.1 decades) from it; a tie means
    100 nm. Relative to the 100 nm flux F100 (and the 200 nm flux F200 when present):
        within 0.25 decades of F100           -> "100 nm"
        within 0.3 decades of F200            -> "200 nm"
        0.25 .. 0.45 decades above F100       -> "doublet"   (two touching 100 nm beads, ~2x)
        above that, up to 0.3 decades over F200 (or 1.1 over F100 without a 200 nm population) -> "200 nm"
        brighter still                        -> "aggregate" (> ~2x a 200 nm bead)
        more than 0.25 decades below F100     -> "?"         (dim; kept for "All")
    Returns (labels, log10 F100, log10 F200 or None).
    """
    lf = np.asarray(lf, dtype=np.float64)
    if lf.size == 0:
        return [], None, None
    grid = np.linspace(lf.min() - 0.3, lf.max() + 0.3, 600)
    dens = np.exp(-0.5 * ((grid[:, None] - lf[None, :]) / bandwidth) ** 2).sum(axis=1)
    m = float(grid[int(np.argmax(dens))])
    lo = (lf >= m - 1.1) & (lf <= m - 0.45)
    hi = (lf >= m + 0.45) & (lf <= m + 1.1)
    if lo.sum() > hi.sum():
        f100, f200 = float(np.median(lf[lo])), m
    else:
        f100, f200 = m, (float(np.median(lf[hi])) if hi.any() else None)
    top = f200 + 0.3 if f200 is not None else f100 + 1.1
    labels = []
    for v in lf:
        r = v - f100
        if abs(r) <= 0.25:
            labels.append("100 nm")
        elif f200 is not None and abs(v - f200) <= 0.3:
            labels.append("200 nm")
        elif r < -0.25:
            labels.append("?")
        elif r <= 0.45:
            labels.append("doublet")
        elif v <= top:
            labels.append("200 nm")
        else:
            labels.append("aggregate")
    return labels, f100, f200


# ──────────────────────────────────────────────────────────────────────
#  Detection
# ──────────────────────────────────────────────────────────────────────

def find_single_beads(stack, p: BeadParams, log=None):
    """
    Detect single, isolated beads in a widefield z-stack (nz, ny, nx).
    Returns (beads, report) where report counts the rejections per reason.
    """
    stack = np.asarray(stack)
    if stack.ndim != 3:
        raise ValueError("stack must be (nz, ny, nx)")
    nz, ny, nx = stack.shape
    h, hz = p.h, p.hz
    if nz < 2 * hz + 3:
        raise ValueError(f"stack has {nz} planes; at least {2 * hz + 3} are needed for an axial crop of "
                         f"+/-{p.axial_half} um at {p.dz} um steps")
    sat = p.saturation
    if sat is None and np.issubdtype(stack.dtype, np.integer):
        sat = np.iinfo(stack.dtype).max

    s_psf = p.fwhm_lateral / 2.355 / p.dx
    proj = stack.max(axis=0).astype(np.float64)
    dog = ndimage.gaussian_filter(proj, s_psf) - ndimage.gaussian_filter(proj, 3 * s_psf)
    noise = _robust_sigma(dog)
    size = max(3, int(2 * np.ceil(2 * s_psf) + 1))
    is_max = dog == ndimage.maximum_filter(dog, size=size)
    # Low threshold: everything that could spoil a neighbour; high threshold: bead candidates.
    cy, cx = np.nonzero(is_max & (dog > 0.5 * p.threshold * noise))
    report = dict(candidates=0, ring=0, low_snr=0, border=0, crowded=0, axial_edge=0, saturated=0, fit_failed=0,
                  shape=0, doublet=0, aggregate=0, size_class=0, kept=0, w_ref_nm=np.nan, width_limit_nm=np.nan)
    if cy.size == 0:
        return [], report
    smooth = ndimage.gaussian_filter(stack.astype(np.float32), sigma=(1.0, s_psf, s_psf))
    cz = np.argmax(smooth[:, cy, cx], axis=0)
    amp = dog[cy, cx]

    # Defocus rings of bright beads show up as local maxima of the max-projection. A maximum is a ring if it is
    # much dimmer than a brighter maximum within the largest defocus blur radius of the stack, and its own best
    # focus is axially far from that one's (a real neighbour on the same coverslip focuses in the same plane).
    n_imm = 1.518
    r_ring = (nz * p.dz / 2) * np.tan(np.arcsin(min(p.na / n_imm, 0.99))) / p.dx + 3 * s_psf
    dz_ring = max(2, int(np.ceil(0.5 * (2 * n_imm * p.wl / p.na ** 2) / p.dz)))
    ring = np.zeros(cy.size, dtype=bool)
    for j in np.argsort(amp):
        brighter = (amp > 2 * amp[j]) & ~ring
        if not brighter.any():
            continue
        d = np.hypot(cy[brighter] - cy[j], cx[brighter] - cx[j])
        far_z = np.abs(cz[brighter] - cz[j]) >= dz_ring
        if np.any((d < r_ring) & far_z):
            ring[j] = True
    cy, cx, cz, amp = cy[~ring], cx[~ring], cz[~ring], amp[~ring]
    strong = amp > p.threshold * noise
    report["candidates"] = int(strong.sum())
    report["ring"] = int(ring.sum())

    pts = np.stack([cy, cx], axis=1).astype(np.float64)
    min_sep_px = p.min_separation / p.dx

    beads = []
    for k in np.nonzero(strong)[0]:
        y, x = int(cy[k]), int(cx[k])
        if amp[k] < p.min_snr * noise:
            report["low_snr"] += 1
            continue
        if y < h or y >= ny - h or x < h or x >= nx - h:
            report["border"] += 1
            continue
        d = np.hypot(pts[:, 0] - y, pts[:, 1] - x)
        d[k] = np.inf
        if d.min() < min_sep_px:
            report["crowded"] += 1
            continue
        z = int(cz[k])
        if z < hz or z >= nz - hz:
            report["axial_edge"] += 1
            continue
        crop = _crop(stack, z, y, x, hz, h)
        if sat is not None and crop.max() >= sat:
            report["saturated"] += 1
            continue
        q = _bead_quantities(crop, p)
        plane = crop[hz + q["off_z"]].astype(np.float64)
        plane = plane - _background(crop[hz + q["off_z"]][None])
        fit = fit_gaussian_2d(plane, p)
        if fit is None or q["flux"] <= 0:
            report["fit_failed"] += 1
            continue
        q["fit_major"], q["fit_minor"], q["fit_resid"] = fit
        beads.append(Bead(z=z + q["off_z"], y=y + q["off_y"], x=x + q["off_x"], flux=q["flux"],
                          snr=float(dog[y, x] / noise), info=q))

    if not beads:
        return [], report

    # Shape: single beads are round and as narrow as the PSF; clusters are wider, elongated or irregular.
    # Reference width = median of the narrowest half (robust while up to half of the candidates are clusters).
    majors = np.sort([b.info["fit_major"] for b in beads])
    w_ref = float(np.median(majors[:max(1, (len(majors) + 1) // 2)]))
    w_lim = p.width_tol * np.hypot(w_ref, p.bead_broadening)
    report["w_ref_nm"], report["width_limit_nm"] = round(1000 * w_ref), round(1000 * w_lim)
    shaped = []
    for b in beads:
        q = b.info
        if (q["fit_major"] > w_lim or q["fit_major"] / q["fit_minor"] > p.max_ellipticity
                or q["fit_resid"] > p.max_residual):
            report["shape"] += 1
        else:
            shaped.append(b)
    beads = shaped
    if not beads:
        return [], report

    # 100 / 200 nm populations, unresolved doublets and aggregates from the focal-plane flux
    labels, f100, f200 = classify_flux(np.log10([b.flux for b in beads]))
    kept = []
    for b, lab in zip(beads, labels):
        if lab in ("doublet", "aggregate"):
            report[lab] += 1
        else:
            b.size_class = lab
            kept.append(b)
    report["flux_100nm"] = None if f100 is None else round(10 ** f100)
    report["flux_200nm"] = None if f200 is None else round(10 ** f200)
    if log is not None and f200 is None:
        log.warning("No 200 nm bead population found; beads are 100 nm or unclassified")

    if p.bead_class != "All":
        n0 = len(kept)
        kept = [b for b in kept if b.size_class == p.bead_class]
        report["size_class"] = n0 - len(kept)
        if not kept and log is not None:
            log.warning(f"No {p.bead_class} beads among the {n0} single beads")

    kept.sort(key=lambda b: b.snr, reverse=True)
    kept = kept[:p.max_beads]
    report["kept"] = len(kept)
    return kept, report


# ──────────────────────────────────────────────────────────────────────
#  Measurement and aggregation
# ──────────────────────────────────────────────────────────────────────

def measure_beads(stack, beads, p: BeadParams, metric="Peak/Flux"):
    """
    Quality of every bead in one stack. Each bead is re-centred on the maximum of a smoothed copy of the stack
    inside a search box around its ORIGINAL position (b.z, b.y, b.x from the reference stack): +/-p.search
    laterally and +/-p.search_z axially, limited to where a full metric crop fits. The search never follows the
    previous stack, so the bead cannot walk away over a run.
    Returns (values, quantities); quantities[i] holds the re-centred z, y, x, the shift from the original
    position (shift_z/y/x, in pixels/planes) and the bead quantities. values[i] is NaN and quantities[i] None
    when the bead could not be measured: the search box is empty, the maximum lies on its edge (the bead moved
    further than the search radius, or into another object), or the profile is not resolved.
    """
    stack = np.asarray(stack)
    nz, ny, nx = stack.shape
    h, hz = p.h, p.hz
    r = max(1, int(np.ceil(p.search / p.dx)))
    rz = max(1, int(np.ceil(p.search_z / p.dz)))
    s_psf = p.fwhm_lateral / 2.355 / p.dx
    pad, padz = int(np.ceil(3 * s_psf)), 3  # smooth a padded block so the box edges are not filter artefacts
    vals = np.full(len(beads), np.nan)
    qs = []
    for i, b in enumerate(beads):
        z0, z1 = max(hz, b.z - rz), min(nz - hz, b.z + rz + 1)
        y0, y1 = max(h, b.y - r), min(ny - h, b.y + r + 1)
        x0, x1 = max(h, b.x - r), min(nx - h, b.x + r + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            qs.append(None)
            continue
        zz0, zz1 = max(0, z0 - padz), min(nz, z1 + padz)
        yy0, yy1 = max(0, y0 - pad), min(ny, y1 + pad)
        xx0, xx1 = max(0, x0 - pad), min(nx, x1 + pad)
        blk = ndimage.gaussian_filter(stack[zz0:zz1, yy0:yy1, xx0:xx1].astype(np.float32),
                                      sigma=(1.0, s_psf, s_psf))
        win = blk[z0 - zz0:z1 - zz0, y0 - yy0:y1 - yy0, x0 - xx0:x1 - xx0]
        iz, iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
        on_edge = any(n > 1 and k in (0, n - 1) for k, n in zip((iz, iy, ix), win.shape))
        if on_edge:
            qs.append(None)
            continue
        z, y, x = z0 + iz, y0 + iy, x0 + ix
        q = _bead_quantities(_crop(stack, z, y, x, hz, h), p)
        q.update(z=int(z), y=int(y), x=int(x), shift_z=int(z - b.z), shift_y=int(y - b.y), shift_x=int(x - b.x))
        qs.append(q)
        vals[i] = bead_metric(q, metric)
    return vals, qs


def aggregate(values):
    """
    values: (n_amps, n_beads) bead metrics for one mode scan. Beads with any NaN are dropped, each remaining bead
    is divided by its own mean over the scan. Returns (median per amp, robust SEM per amp, n_beads used).
    """
    v = np.asarray(values, dtype=np.float64)
    ok = np.all(np.isfinite(v), axis=0) & (np.nanmean(v, axis=0) > 0)
    v = v[:, ok]
    n = v.shape[1]
    if n == 0:
        return np.full(v.shape[0], np.nan), np.full(v.shape[0], np.nan), 0
    v = v / v.mean(axis=0, keepdims=True)
    med = np.median(v, axis=1)
    mad = 1.4826 * np.median(np.abs(v - med[:, None]), axis=1)
    sem = 1.2533 * mad / np.sqrt(n)  # SE of the median for ~normal scatter
    return med, sem, n


def beads_table(beads):
    rows = []
    for i, b in enumerate(beads):
        d = asdict(b)
        info = d.pop("info")
        d.update({k: v for k, v in info.items() if k.startswith(("fwhm", "fit_")) or k == "peak"})
        d["id"] = i
        rows.append(d)
    return rows
