# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
Binary DMD patterns and camera <-> DMD geometry.

The DMD sits in a plane conjugate to the sample (image plane), so a camera pixel maps to a DMD
pixel through one affine transform:  dmd = A @ cam + b,  M = [A | b]  (both as x = column,
y = row). The fit itself reuses computations.slm_calibration (same model, other target plane).
"""

import json
import os

import numpy as np

from minimiao.computations import slm_calibration as cal


def blank(shape):
    return np.zeros(shape, dtype=bool)


def all_on(shape):
    return np.ones(shape, dtype=bool)


def disks(shape, pts, radius):
    """Binary pattern with a filled disk of `radius` DMD px at every (x, y) DMD point."""
    img = np.zeros(shape, dtype=bool)
    h, w = shape
    r = max(float(radius), 0.5)
    for x, y in np.asarray(pts, float).reshape(-1, 2):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        r0, r1 = max(int(np.floor(y - r)), 0), min(int(np.ceil(y + r)) + 1, h)
        c0, c1 = max(int(np.floor(x - r)), 0), min(int(np.ceil(x + r)) + 1, w)
        if r0 >= r1 or c0 >= c1:
            continue
        yy, xx = np.mgrid[r0:r1, c0:c1]
        img[r0:r1, c0:c1] |= (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    return img


def patterns_like_holograms(holograms, spots_xy, M, shape, radius):
    """
    One DMD pattern per hologram, projecting the same focal spots at the same sample positions.

    holograms : list of {"label", "spots": [spot indices], ...} as from CGH compute_holograms
                (list position i = SLM slot 1 + i)
    spots_xy  : the spots the holograms were computed for, [(x, y, z_um, intensity)] camera px
    M         : 2x3 camera -> DMD affine (the DMD calibration)
    Returns (list of (label, bool pattern), list of spot indices that fall outside the DMD).
    The DMD is in an image plane: z and intensity are not represented (a spot is on or off).
    """
    cam = np.array([[x, y] for x, y, *_ in spots_xy], dtype=float).reshape(-1, 2)
    pts = cal.cam_to_holo(M, cam)
    ok = inside(shape, pts)
    out = []
    for h in holograms:
        idx = [i for i in h["spots"] if 0 <= i < len(pts) and ok[i]]
        out.append((h["label"], disks(shape, pts[idx], radius)))
    return out, [int(i) for i in np.flatnonzero(~ok)]


def inside(shape, pts, margin=0):
    """Mask of (x, y) DMD points that lie inside the DMD with `margin` px to spare."""
    h, w = shape
    p = np.asarray(pts, float).reshape(-1, 2)
    return ((p[:, 0] >= margin) & (p[:, 0] <= w - 1 - margin) &
            (p[:, 1] >= margin) & (p[:, 1] <= h - 1 - margin))


def read_pattern_file(path, shape):
    """Image file (tif / png / bmp / npy) -> binary pattern of the DMD's shape (pixel on if > half max)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        img = np.load(path)
    elif ext in (".tif", ".tiff"):
        import tifffile
        img = tifffile.imread(path)
    else:
        from PIL import Image
        img = np.asarray(Image.open(path).convert("L"))
    img = np.asarray(img)
    if img.ndim == 3:
        img = img[0] if img.shape[0] < img.shape[-1] else img[..., 0]
    if img.shape != tuple(shape):
        raise ValueError(f"pattern is {img.shape[0]} x {img.shape[1]} (rows x cols), DMD is {shape[0]} x {shape[1]}")
    if img.dtype == bool:
        return img
    mx = float(np.max(img)) if img.size else 0.0
    return img > (mx / 2.0 if mx > 0 else 0)


def grid(shape, n=4, span=0.5):
    """n x n grid of DMD points spanning `span` of the DMD field, centred."""
    h, w = shape
    return cal.make_grid(w, h, n, span)


def camera_grid_in_dmd(M, cam_shape, dmd_shape, n=5, margin=0.08, dmd_margin=8):
    """n x n grid over the camera image (margin fraction trimmed), mapped into the DMD; only points
    that land on the DMD. Returns (dmd_pts, cam_pts)."""
    h, w = cam_shape
    xs = np.linspace(margin * w, (1 - margin) * w, n)
    ys = np.linspace(margin * h, (1 - margin) * h, n)
    cam = np.array([(x, y) for y in ys for x in xs], dtype=float)
    dmd = cal.cam_to_holo(M, cam)
    ok = inside(dmd_shape, dmd, dmd_margin)
    return dmd[ok], cam[ok]


def detect(diff, window=15, min_snr=5.0):
    """Centre (x, y) camera px of the single bright spot in a background-subtracted frame, and its
    SNR; (nan, nan) if nothing stands out."""
    pts, snr = cal.find_peaks(diff, 1, window=window, min_snr=min_snr)
    if len(pts):
        return pts[0], float(snr[0])
    return np.array([np.nan, np.nan]), 0.0


def save_calibration(path, M, cam_pts, dmd_pts, residuals, meta=None, inliers=None):
    """Same file layout as the SLM calibration; the model line names the DMD."""
    data = cal.save_calibration(path, M, cam_pts, dmd_pts, residuals, meta, inliers=inliers)
    data["model"] = "dmd = A @ cam + b; M = [A | b]; cam = (x=col, y=row) px; dmd = (x=col, y=row) DMD px"
    data["dmd_pts"] = data.pop("holo_pts")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def load_calibration(path):
    return cal.load_calibration(path)
