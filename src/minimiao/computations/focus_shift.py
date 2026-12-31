"""Find the SLM focus from image pairs of the alignment pattern.

For each SLM position take two images: one with half of the mask covered (one
spot of every angle blocked), one with the other half covered. This script
measures how far each patch moves between the two, fits a line against SLM
position, and prints the position where the shift is zero.

It needs no camera orientation or spot sign: both come out of the fit. With a
single position it can only give the distance from focus, not the direction.
"""
import os
import numpy as np
from PIL import Image, ImageSequence
from scipy import ndimage

FOLDER = r"C:\Users\ruizhe.lin\Documents\Data\slm_files\QXGA"
# SLM position along the beam (mm, any zero), image with side A blocked, image with side B blocked
PAIRS = [
    (-20, "m20_A.tif", "m20_B.tif"),
    (-10, "m10_A.tif", "m10_B.tif"),
    (0,   "p00_A.tif", "p00_B.tif"),
    (10,  "p10_A.tif", "p10_B.tif"),
    (20,  "p20_A.tif", "p20_B.tif"),
]
N_PATCHES = 5
CAMERA_PIXEL = 6.5                     # um. CHECK
WAVELENGTH = 0.488                     # um
PERIOD = 16 * 8.2                      # um, grating on the SLM
SLM_TO_CAMERA = 63 / 189               # magnification from SLM to camera; also 1/3 at the
                                       # intermediate image plane

# expected shift between the two images, camera px per mm of SLM travel
EXPECTED = 2 * WAVELENGTH / PERIOD * 1000 * SLM_TO_CAMERA / CAMERA_PIXEL


def load(name):
    """Image as float; a stack is averaged."""
    with Image.open(os.path.join(FOLDER, name)) as im:
        return np.mean([np.array(f, dtype=float) for f in ImageSequence.Iterator(im)], axis=0)


def find_patches(images):
    """Slices around the N_PATCHES largest bright spots of the summed images."""
    s = ndimage.gaussian_filter(np.sum(images, axis=0), 3)
    low, high = np.percentile(s, 20), np.percentile(s, 99)
    labels, n = ndimage.label(s > low + 0.4 * (high - low))
    if n < N_PATCHES:
        raise ValueError(f"found {n} patches, expected {N_PATCHES}")
    area = np.bincount(labels.ravel())[1:]
    boxes = ndimage.find_objects(labels)
    picked = sorted(np.argsort(area)[-N_PATCHES:])
    if area[picked].min() < 0.4 * area[picked].max():
        raise ValueError("patch sizes differ too much: is a patch cut off, dim or merged?")
    out = []
    for i in picked:
        pad = [int(0.25 * (b.stop - b.start)) + 4 for b in boxes[i]]
        out.append(tuple(slice(max(b.start - p, 0), min(b.stop + p, m))
                         for b, p, m in zip(boxes[i], pad, s.shape)))
    return out


def measure_shift(a, b):
    """(dy, dx) by which b is displaced from a, in px, by least squares.

    Starts from the cross-correlation peak, then fits shift, gain and offset.
    """
    fa, fb = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    cc = np.fft.ifft2(fa.conj() * fb).real
    peak = np.array(np.unravel_index(cc.argmax(), cc.shape), float)
    shape = np.array(cc.shape)
    d = np.where(peak > shape / 2, peak - shape, peak)
    a, b = ndimage.gaussian_filter(a, 1), ndimage.gaussian_filter(b, 1)
    for _ in range(30):
        m = int(np.abs(d).max()) + 3
        core = (slice(m, -m), slice(m, -m))
        moved = ndimage.shift(b, -d, order=3, mode="nearest")
        gy, gx = np.gradient(moved)
        design = np.stack([-gy[core].ravel(), -gx[core].ravel(),
                           moved[core].ravel(), np.ones(moved[core].size)], axis=1)
        p = np.linalg.lstsq(design, a[core].ravel(), rcond=None)[0]
        step = p[:2] / p[2]
        d = d - step
        if np.abs(step).max() < 1e-4:
            return d
    raise ValueError("shift fit did not settle: check the image pair")


def fit_focus(z, shifts):
    """Zero-shift position from shifts[position, patch, 2]; all patches, and each one."""
    zc = z - z.mean()
    slope = np.tensordot(zc, shifts, (0, 0)) / np.sum(zc ** 2)      # [patch, 2]
    mean = shifts.mean(axis=0)
    each = z.mean() - np.sum(mean * slope, 1) / np.sum(slope ** 2, 1)
    total = z.mean() - np.sum(mean * slope) / np.sum(slope ** 2)
    return total, each, np.hypot(*slope.T)


if __name__ == "__main__":
    z = np.array([p[0] for p in PAIRS], float)
    pairs = [(load(a), load(b)) for _, a, b in PAIRS]
    boxes = find_patches([im for pair in pairs for im in pair])
    shifts = np.array([[measure_shift(a[s], b[s]) for s in boxes] for a, b in pairs])
    size = np.hypot(shifts[..., 0], shifts[..., 1])
    for zi, row in zip(z, size):
        print(f"SLM {zi:8.2f} mm   shift per patch (px): " + "  ".join(f"{v:6.2f}" for v in row))
    if len(np.unique(z)) < 2:
        print(f"about {size.mean() / EXPECTED:.1f} mm from focus, direction unknown. "
              "Add a second SLM position.")
    else:
        focus, each, slope = fit_focus(z, shifts)
        print(f"slope {slope.mean():.3f} px/mm, expected {EXPECTED:.3f}")
        print("focus from each patch (mm): " + "  ".join(f"{v:.2f}" for v in each))
        print(f"MOVE THE SLM TO {focus:.2f} mm  (spread between patches {each.std(ddof=1):.2f} mm)")
        if not 0.7 < slope.mean() / EXPECTED < 1.4:
            print("WARNING: slope is far from expected. Check CAMERA_PIXEL, SLM_TO_CAMERA "
                  "and that each image had only one spot per angle.")
        if not z.min() <= focus <= z.max():
            print("WARNING: focus lies outside the measured range. Add positions around it.")
