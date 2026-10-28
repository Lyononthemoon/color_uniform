# -*- coding: utf-8 -*-
"""Core numeric primitives of the color-uniformity pipeline.

Faithful port of the original research script (Droplet_control project,
``Script/fig9_uniformity2.py``, 2026-09-22) that produced the published
Method S1 pipeline.  Numerical behaviour is kept bit-for-bit compatible;
experiment-specific constants were lifted into parameters (see :class:`Params`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

#: Rec. 709 luma weights (R, G, B) used for the luminance channel Y.
LUMA = (0.2126, 0.7152, 0.0722)

#: 4-connected structuring element (matches the original BFS connectivity).
_CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


@dataclass(frozen=True)
class Params:
    """Parameters of the extraction pipeline.

    Defaults reproduce the published protocol (Method S1): overhead photos of
    ``n_slices`` fried/cooked slices laid on a neutral white background
    (filter-paper disc), filename encoding the time point (``10min.jpg``).
    """

    n_slices: int = 3          # slices expected per frame (replicates)
    block: int = 4             # block-mean downsampling factor (noise reduction)
    y_min: float = 65          # min luminance inside the disc bounding box
    min_cc_frac: float = 0.01  # keep components larger than this fraction of the disc
    erode_frac: float = 0.03   # erosion iterations = erode_frac * equivalent radius
    gloss_pct: float = 99.0    # trim pixels brighter than this percentile (specular gloss)
    rings: int = 20            # radial profile rings for Hrad / Cedge


def block_mean(a, k):
    """Mean over non-overlapping ``k x k`` blocks (trailing partial blocks dropped)."""
    h, w = a.shape
    h2, w2 = h // k * k, w // k * k
    return a[:h2, :w2].reshape(h2 // k, k, w2 // k, k).mean(axis=(1, 3))


def otsu(values):
    """Otsu threshold, 256 bins over [0, 256).

    Values outside [0, 256) are ignored by the histogram — kept identical to
    the original implementation, where the chroma channel D = R - B may be
    negative.
    """
    hist, _ = np.histogram(values, bins=256, range=(0, 256))
    hist = hist.astype(float)
    tot = hist.sum()
    if tot == 0:
        return 128
    wb = sb = 0.0
    sub = (np.arange(256) * hist).sum()
    best = -1.0
    thr = 128
    for t in range(256):
        wb += hist[t]
        if wb == 0:
            continue
        wf = tot - wb
        if wf == 0:
            break
        sb += t * hist[t]
        v = wb * wf * (sb / wb - (sub - sb) / wf) ** 2
        if v > best:
            best, thr = v, t
    return thr


def components(mask):
    """4-connected components as a list of ``(ys, xs)`` index arrays, row-major order."""
    lab, n = ndimage.label(mask, structure=_CROSS4)
    return [np.nonzero(lab == i) for i in range(1, n + 1)]


def erode(mask, it):
    """Binary erosion with a 3x3 cross structuring element, ``it`` iterations."""
    m = mask.copy()
    for _ in range(it):
        p = np.pad(m, 1)
        m = p[0:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, 0:-2] & p[1:-1, 2:] & p[1:-1, 1:-1]
    return m


def kmeans_labels(pts, k, iters=100):
    """k-means on 2-D coordinates with deterministic farthest-point initialisation.

    Used to split physically touching slices (Voronoi cut through the neck).
    ``pts`` is a float array of shape (N, 2) holding (y, x) coordinates.
    """
    cent = [pts[np.argmax(pts.sum(1))]]
    while len(cent) < k:
        d = np.min(((pts[:, None, :] - np.array(cent)[None]) ** 2).sum(-1), axis=1)
        cent.append(pts[np.argmax(d)])
    cent = np.array(cent, float)
    lab = np.zeros(len(pts), int)
    for _ in range(iters):
        d = ((pts[:, None, :] - cent[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        new = np.array([pts[lab == i].mean(0) if (lab == i).any() else cent[i] for i in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    return lab


def slice_metrics(Yb, ys, xs, p: Params = Params()):
    """Compute the four surface metrics for one slice.

    ``ys``/``xs`` index the full (uneroded) component pixels; ``area`` is the
    component size before erosion.  Masks are eroded by ``max(2, 3% of the
    equivalent radius)`` to kill the boundary halo, then pixels above the
    ``gloss_pct`` percentile are trimmed (specular gloss) before statistics.

    Returns a dict with ``area, meanY, Hpix, Hrad, Cedge, cy, cx``.
    """
    n = len(ys)
    mask = np.zeros(Yb.shape, bool)
    mask[ys, xs] = True
    r_est = math.sqrt(n / math.pi)
    sm = erode(mask, max(2, int(p.erode_frac * r_est)))
    sy, sx = np.nonzero(sm)
    vals_all = Yb[sy, sx]
    cut = np.percentile(vals_all, p.gloss_pct)
    keep = vals_all <= cut
    ysk, xsk, vk = sy[keep], sx[keep], vals_all[keep]
    cy, cx = ysk.mean(), xsk.mean()
    rr = np.sqrt((ysk - cy) ** 2 + (xsk - cx) ** 2) / (0.97 * r_est)
    hpix = float(vk.std(ddof=1))
    ring = np.clip((rr * p.rings).astype(int), 0, p.rings - 1)
    prof = np.array([vk[ring == i].mean() if (ring == i).any() else np.nan for i in range(p.rings)])
    ok = ~np.isnan(prof)
    hrad = float(np.nanstd(prof[ok], ddof=1))
    inner = prof[ok][: int(p.rings * 0.5)]
    outer = prof[ok][int(p.rings * 0.85):]
    cedge = float(np.nanmean(inner) - np.nanmean(outer))
    return dict(area=int(n), meanY=float(vk.mean()), Hpix=hpix, Hrad=hrad, Cedge=cedge,
                cy=float(cy), cx=float(cx))
