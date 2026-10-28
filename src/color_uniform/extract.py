# -*- coding: utf-8 -*-
"""Frame-level extraction: cooking photos -> per-slice metrics table."""
from __future__ import annotations

import os
import re
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .pipeline import LUMA, Params, block_mean, components, kmeans_labels, otsu, slice_metrics

#: Filename convention: the time point (minutes) is encoded in the filename.
TIME_RE = re.compile(r'(\d+)\s*min\.(?:jpe?g|png|tiff?|bmp)$', re.IGNORECASE)

#: Column layout, identical to the paper's ``Raw_per_slice`` sheet.
COLUMNS = ['sample', 't (min)', 'slice #', 'thrD (R-B Otsu)', 'note', 'area (blocks)',
           'meanY', 'Hpix', 'Hrad', 'Cedge', 'cy', 'cx']


def find_photos(root):
    """Scan ``root`` recursively for ``<t>min.jpg`` files.

    Returns a sorted list of ``(sample, t, path)``.  The sample label is the
    name of the directory that directly contains the photo (one subdirectory
    per sample), mirroring the original experiment layout.
    """
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            m = TIME_RE.search(fn)
            if not m:
                continue
            found.append((os.path.basename(dirpath), int(m.group(1)), os.path.join(dirpath, fn)))
    found.sort(key=lambda x: (x[0], x[1]))
    return found


def process_image(path, sample=None, t=None, p: Params = Params()):
    """Run the full pipeline on one photo; returns one dict per detected slice.

    Steps (per frame): EXIF-orient -> Rec. 709 luminance Y and chroma D = R - B
    -> block mean -> Otsu(Y) picks the white background disc (largest bright
    component) -> within its bounding box, Otsu(D) separates golden/amber
    slices from the neutral background -> component handling (see extract)
    -> per-slice metrics.
    """
    if sample is None:
        sample = os.path.basename(os.path.dirname(os.path.abspath(path)))
    if t is None:
        m = TIME_RE.search(os.path.basename(path))
        if not m:
            raise ValueError('filename must encode the time point, e.g. "10min.jpg": %s' % path)
        t = int(m.group(1))

    img = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB'), float)
    Rb, Gb, Bb = [block_mean(img[:, :, c], p.block) for c in range(3)]
    Yb = LUMA[0] * Rb + LUMA[1] * Gb + LUMA[2] * Bb

    # 1) white background disc: largest bright component of Otsu(Y)
    thr_y = otsu(Yb)
    comps = components(Yb > thr_y)
    comps.sort(key=lambda c: c[0].size, reverse=True)
    if not comps:
        raise ValueError('%s: no bright component found (empty frame?)' % path)
    disc = comps[0]
    dys, dxs = disc
    y0, y1, x0, x1 = dys.min(), dys.max(), dxs.min(), dxs.max()
    region = np.zeros_like(Yb, bool)
    region[y0:y1 + 1, x0:x1 + 1] = True
    region &= Yb > p.y_min

    # 2) golden/amber slices: Otsu on chroma D = R - B inside the disc
    D = Rb - Bb
    thr_d = otsu(D[region])
    sc = components(region & (D > thr_d))
    disc_area = disc[0].size
    big = [c for c in sc if c[0].size > p.min_cc_frac * disc_area]

    note = ''
    if len(big) > p.n_slices:                     # spurious extras -> keep n largest
        n_all = len(big)
        big = sorted(big, key=lambda c: c[0].size, reverse=True)[: p.n_slices]
        note = 'top%dof%d' % (p.n_slices, n_all)
    elif len(big) < p.n_slices and big:           # slices physically touch -> split
        a_star = sum(c[0].size for c in big) / float(p.n_slices)
        parts = []
        for c in big:
            k = max(1, int(round(c[0].size / a_star)))
            if k > 1:
                pts = np.column_stack(c).astype(float)   # (N, 2) = (y, x)
                lab = kmeans_labels(pts, k)
                for i in range(k):
                    sel = pts[lab == i].astype(int)
                    parts.append((sel[:, 0], sel[:, 1]))
                note += 'split k=%d;' % k
            else:
                parts.append(c)
        big = parts
    if len(big) != p.n_slices:
        warnings.warn('%s %dmin: %d slices after handling (%s)' % (sample, t, len(big), note or 'none'))

    big.sort(key=lambda c: (c[0].min(), c[1].min()))     # top-to-bottom, left-to-right
    rows = []
    for k, (ys, xs) in enumerate(big, start=1):
        m = slice_metrics(Yb, ys, xs, p)
        m.update(sample=sample, thrD=int(thr_d), note=note)
        m['t (min)'] = t
        m['slice #'] = k
        rows.append(m)
    return rows


def extract(root, params: Params = Params()) -> pd.DataFrame:
    """Extract per-slice metrics for every photo under ``root``.

    Returns a DataFrame with :data:`COLUMNS` layout, one row per slice.
    """
    photos = find_photos(root)
    if not photos:
        raise FileNotFoundError('no "<t>min.jpg" photos under %s' % root)
    rows = []
    for sample, t, path in photos:
        rows.extend(process_image(path, sample, t, params))
    df = pd.DataFrame(rows).rename(
        columns={'thrD': 'thrD (R-B Otsu)', 'area': 'area (blocks)'})[COLUMNS]
    return df.sort_values(['sample', 't (min)', 'slice #'], kind='stable').reset_index(drop=True)
