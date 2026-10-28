# -*- coding: utf-8 -*-
"""Golden test: re-running the ported pipeline on the bundled example photos
(PBF + 8C2A, 16 frames) must reproduce the paper's published per-slice values
(`tests/fixtures/raw_per_slice_golden.csv`, 4 significant digits)."""
import pytest

from conftest import EXAMPLE_PHOTOS, sig

FLOAT_COLS = ('meanY', 'Hpix', 'Hrad', 'Cedge', 'cy', 'cx')
INT_COLS = ('thrD (R-B Otsu)', 'area (blocks)')
# Golden cells were stored rounded to <= 3 decimals (cy/cx to 1 decimal), so
# absolute-difference tolerances are used instead of significant-digit equality.
TOL = {'cy': 0.05, 'cx': 0.05}


def test_example_photos_present():
    jpgs = sorted(EXAMPLE_PHOTOS.glob('*/*.jpg'))
    assert len(jpgs) == 16                        # 2 samples x 8 time points


def test_row_count_and_slices(extracted, golden_per_slice):
    want = golden_per_slice[golden_per_slice['sample'].isin(['PBF', '8C2A'])]
    assert len(extracted) == len(want) == 48      # 2 samples x 8 times x 3 slices
    assert (extracted['slice #'] == [1, 2, 3] * 16).all()


def test_matches_published_values(extracted, golden_per_slice):
    want = golden_per_slice[golden_per_slice['sample'].isin(['PBF', '8C2A'])]
    want = want.set_index(['sample', 't (min)', 'slice #']).sort_index()
    got = extracted.set_index(['sample', 't (min)', 'slice #']).sort_index()
    assert list(got.index) == list(want.index)    # same (sample, t, slice) keys, same order
    for col in INT_COLS:
        mism = [(k, g, w) for k, g, w in zip(got.index, got[col], want[col]) if int(g) != int(w)]
        assert not mism, (col, mism[:5])
    for col in FLOAT_COLS:
        tol = TOL.get(col, 0.0055)
        mism = [(k, g, w) for k, g, w in zip(got.index, got[col], want[col])
                if abs(g - w) > tol]
        assert not mism, (col, mism[:5])


def test_split_notes_reproduced(extracted, golden_per_slice):
    """8C2A frames where slices touched must show the same k-means split notes."""
    import pandas as pd
    want = golden_per_slice[golden_per_slice['sample'] == '8C2A']
    got = extracted[extracted['sample'] == '8C2A']
    for t in sorted(got['t (min)'].unique()):
        w = want.loc[want['t (min)'] == t, 'note'].iloc[0]
        g = got.loc[got['t (min)'] == t, 'note'].iloc[0]
        w = '' if pd.isna(w) else str(w)
        g = '' if pd.isna(g) else str(g)
        assert g == w, (t, repr(g), repr(w))
