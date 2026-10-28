# -*- coding: utf-8 -*-
"""Shared test fixtures and helpers."""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / 'tests' / 'fixtures'
EXAMPLE_PHOTOS = REPO / 'example' / 'photos'


def sig(x, digits=4):
    """Format a float to `digits` significant digits (golden values were stored at 4)."""
    return '%.*g' % (digits, x)


@pytest.fixture(scope='session')
def golden_per_slice():
    import pandas as pd
    return pd.read_csv(FIXTURES / 'raw_per_slice_golden.csv')


@pytest.fixture(scope='session')
def extracted(tmp_path_factory):
    """Run the ported pipeline once over the bundled example photos (PBF + 8C2A)."""
    from color_uniform import extract
    return extract(str(EXAMPLE_PHOTOS))
