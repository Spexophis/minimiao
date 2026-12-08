# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
Focus finding from a confocal z stack.

Every plane gets two focus measures:

- normalized variance (variance / mean of the lightly smoothed plane):
  image contrast, the standard autofocus measure (robust to the overall
  brightness, sharp maximum at focus); it decides the focal plane;
- signal: mean of the brightest 1 % of the pixels above the background -
  in a confocal the in-focus plane is also the brightest, a cross-check.

The best plane is the vertex of a parabola through the maximum and its
neighbours (finer than the z step). A maximum at the first or last plane
means the focus may lie outside the stack.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def focus_measures(stack):
    """(normalized variance, signal) per plane of a (z, y, x) stack."""
    stack = np.asarray(stack, dtype=float)
    nv, sig = [], []
    for plane in stack:
        p = gaussian_filter(plane, 1.0)  # shot noise would add variance at every plane
        m = float(p.mean())
        nv.append(float(p.var() / m) if m > 0 else 0.0)
        bg = float(np.median(p))
        top = np.sort(p, axis=None)[-max(1, p.size // 100):]
        sig.append(float(top.mean() - bg))
    return np.array(nv), np.array(sig)


def peak_z(z, values):
    """z of the maximum of ``values`` (parabola vertex through the maximum and
    its neighbours) and whether the peak is not bracketed by the stack (at
    the first / last plane, or an end still above 60 % of the peak)."""
    z = np.asarray(z, dtype=float)
    v = np.asarray(values, dtype=float)
    i = int(np.argmax(v))
    # a real peak inside the stack: the measure falls clearly on both sides
    rng = float(v.max() - v.min())
    rel = (v - v.min()) / rng if rng > 0 else np.ones_like(v)
    at_edge = i == 0 or i == v.size - 1 or rel[0] > 0.6 or rel[-1] > 0.6
    if i == 0 or i == v.size - 1 or v.size < 3:
        return float(z[i]), at_edge
    y0, y1, y2 = v[i - 1:i + 2]
    den = y0 - 2 * y1 + y2
    d = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if den < 0 else 0.0
    return float(np.interp(i + d, np.arange(z.size), z)), at_edge


def find_focus(stack, z_um):
    """Focal plane of a (z, y, x) stack with planes at ``z_um``.

    Returns {"z_um": focus (normalized variance), "z_signal_um": focus by
    the signal, "at_edge": maximum at a stack end, "plane": index of the
    nearest plane, "normalized_variance", "signal": the measures}."""
    nv, sig = focus_measures(stack)
    z_nv, edge_nv = peak_z(z_um, nv)
    z_sig, _ = peak_z(z_um, sig)
    z_arr = np.asarray(z_um, dtype=float)
    return {"z_um": z_nv, "z_signal_um": z_sig, "at_edge": edge_nv,
            "plane": int(np.argmin(np.abs(z_arr - z_nv))), "normalized_variance": nv, "signal": sig}


def plot_focus(result, stack, z_um, path, title=""):
    """Focus measures against z, the best plane and an XZ maximum projection."""
    from matplotlib.figure import Figure
    stack = np.asarray(stack, dtype=float)
    z = np.asarray(z_um, dtype=float)
    fig = Figure(figsize=(13, 4), dpi=110)
    ax0, ax1, ax2 = fig.subplots(1, 3)
    nv, sig = result["normalized_variance"], result["signal"]
    ax0.plot(z, nv / nv.max() if nv.max() > 0 else nv, "o-", label="normalized variance")
    ax0.plot(z, sig / sig.max() if sig.max() > 0 else sig, "s--", label="signal (top 1 %)", alpha=0.7)
    ax0.axvline(result["z_um"], color="k", lw=0.8, ls=":")
    ax0.set_xlabel("piezo z (um)")
    ax0.set_ylabel("relative focus measure")
    ax0.set_title(f"focus {result['z_um']:.3f} um" + (" (at the stack end!)" if result["at_edge"] else ""), fontsize=9)
    ax0.legend(fontsize=8)
    ax1.imshow(stack[result["plane"]], cmap="gray")
    ax1.set_title(f"best plane ({z[result['plane']]:.2f} um)", fontsize=9)
    ax1.axis("off")
    ax2.imshow(stack.max(axis=1), cmap="gray", aspect="auto", extent=(0, stack.shape[2], z[-1], z[0]))
    ax2.axhline(result["z_um"], color="yellow", lw=0.8)
    ax2.set_xlabel("x (px)")
    ax2.set_ylabel("z (um)")
    ax2.set_title("XZ maximum projection", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
