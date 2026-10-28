# -*- coding: utf-8 -*-
"""Unit tests on synthetic data for the pipeline primitives and frame processing."""
import numpy as np
import pytest
from PIL import Image

from color_uniform.pipeline import (Params, block_mean, components, erode,
                                    kmeans_labels, otsu, slice_metrics)
from color_uniform.extract import process_image


def test_block_mean():
    a = np.arange(16, dtype=float).reshape(4, 4)
    assert block_mean(a, 2).shape == (2, 2)
    assert block_mean(a, 2)[0, 0] == a[:2, :2].mean()
    assert block_mean(a, 2)[1, 1] == a[2:, 2:].mean()
    # trailing partial blocks are dropped
    assert block_mean(np.ones((5, 5)), 2).shape == (2, 2)


def test_otsu_bimodal():
    rng = np.random.default_rng(0)
    dark = rng.normal(60, 5, 2000).clip(0, 255)
    bright = rng.normal(200, 5, 2000).clip(0, 255)
    thr = otsu(np.concatenate([dark, bright]))
    assert 60 < thr < 160   # any threshold in the empty gap is valid (first argmax kept)


def test_components_4connectivity():
    # two diagonal blobs must NOT connect under 4-connectivity
    m = np.zeros((4, 4), bool)
    m[0, 0] = m[1, 1] = True
    assert len(components(m)) == 2
    # a plus shape is one component
    m = np.zeros((5, 5), bool)
    m[2, 1:4] = True
    m[1:4, 2] = True
    assert len(components(m)) == 1
    assert len(components(np.zeros((3, 3), bool))) == 0


def test_erode():
    m = np.zeros((7, 7), bool)
    m[1:6, 1:6] = True                      # 5x5 square
    e = erode(m, 1)
    assert e.sum() == 9                     # 3x3 square (cross SE ~ Euclidean-ish here)
    assert erode(m, 100).sum() == 0


def test_kmeans_two_blobs():
    pts = np.vstack([np.tile([0.0, 0.0], (10, 1)) + np.random.default_rng(1).normal(0, .1, (10, 2)),
                     np.tile([10.0, 10.0], (10, 1)) + np.random.default_rng(2).normal(0, .1, (10, 2))])
    lab = kmeans_labels(pts, 2)
    assert sorted(np.bincount(lab)) == [10, 10]
    assert len(set(lab[:10])) == 1 and len(set(lab[10:])) == 1


def test_slice_metrics_uniform_disc():
    """A perfectly uniform disc must give Hpix = Hrad = Cedge = 0."""
    Yb = np.full((60, 60), 150.0)
    yy, xx = np.mgrid[:60, :60]
    mask = (yy - 30) ** 2 + (xx - 30) ** 2 <= 20 ** 2
    ys, xs = np.nonzero(mask)
    m = slice_metrics(Yb, ys, xs)
    assert m['area'] == mask.sum()
    assert m['Hpix'] == pytest.approx(0.0, abs=1e-12)
    assert m['Hrad'] == pytest.approx(0.0, abs=1e-12)
    assert m['Cedge'] == pytest.approx(0.0, abs=1e-12)
    assert m['meanY'] == pytest.approx(150.0)


def _synthetic_photo(path, discs, bg=(252, 250, 248), seed=0):
    """White background + golden discs of given (cy, cx, r, Y-fraction) tuples."""
    rng = np.random.default_rng(seed)
    img = np.zeros((200, 240, 3), np.uint8)
    img[...] = np.array(bg, np.uint8)
    for cy, cx, r, f in discs:
        yy, xx = np.mgrid[:200, :240]
        inside = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        base = (210 * f, 170 * f, 60 * f)
        img[inside] = np.array(base, float).clip(0, 255).astype(np.uint8)
    img = img.astype(float) + rng.normal(0, 1.5, img.shape)   # sensor-like noise
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(path, quality=95)


def test_process_image_three_slices(tmp_path):
    p = tmp_path / '10min.jpg'
    _synthetic_photo(p, [(70, 60, 28, 0.9), (130, 60, 28, 0.9), (100, 170, 28, 0.9)])
    rows = process_image(str(p), 'TEST', 10)
    assert len(rows) == 3
    assert rows[0]['note'] == ''
    assert {r['slice #'] for r in rows} == {1, 2, 3}
    for r in rows:
        assert 0 < r['Hpix'] < 25          # noise-only heterogeneity
        assert r['thrD'] > 0


def test_process_image_split_touching_slices(tmp_path):
    """Two of three slices physically touching -> k-means split path."""
    p = tmp_path / '20min.jpg'
    _synthetic_photo(p, [(100, 50, 26, 0.85), (100, 100, 26, 0.85),   # touching pair
                         (100, 190, 26, 0.85)])
    rows = process_image(str(p), 'TEST', 20)
    assert len(rows) == 3
    assert 'split k=2;' in rows[0]['note']
    areas = sorted(r['area'] for r in rows)
    assert max(areas) / min(areas) < 1.5   # split produced roughly equal slices


def test_process_image_extra_components(tmp_path):
    """A tiny speck (e.g. crumb) next to 3 slices -> top-3 rule."""
    p = tmp_path / '5min.jpg'
    _synthetic_photo(p, [(70, 60, 26, 0.9), (130, 60, 26, 0.9), (100, 170, 26, 0.9),
                         (20, 220, 14, 0.9)])   # crumb-sized speck, passes the 1% filter
    rows = process_image(str(p), 'TEST', 5)
    assert len(rows) == 3
    assert rows[0]['note'].startswith('top3of')
