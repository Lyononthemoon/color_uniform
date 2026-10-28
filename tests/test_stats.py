# -*- coding: utf-8 -*-
"""Statistics module tests: hand-checked cases, statsmodels cross-check, and
reproduction of the paper's Summary20 sheet from the full golden table."""
import numpy as np
import pandas as pd
import pytest

from color_uniform.stats import score, summary, timecourse, tukey
from conftest import FIXTURES, sig


def test_score():
    assert score(1.0) == 1.0
    assert score(2.0) == 0.5
    assert score(0.25) == 0.25
    assert score(0.5) == 0.5


def _toy_df():
    return pd.DataFrame({
        'sample': ['A'] * 3 + ['B'] * 3 + ['REF'] * 3,
        't (min)': [20] * 9,
        'Hpix': [10, 12, 14, 20, 22, 24, 10, 10, 10],
        'Hrad': [1, 2, 3, 2, 2, 2, 4, 4, 4],
        'Cedge': [1] * 9, 'meanY': [100] * 9,
    })


def test_summary_hand():
    res = summary(_toy_df(), time=20, ref='REF')
    b = res.set_index('sample').loc['B']
    assert b['Hpix mean'] == pytest.approx(22.0)
    assert b['Hpix SD'] == pytest.approx(2.0)          # ddof = 1
    assert b['S(Hpix) vs REF'] == pytest.approx(10.0 / 22.0)
    assert res.set_index('sample').loc['REF', 'S(Hpix) vs REF'] == pytest.approx(1.0)


def test_summary_missing_ref():
    with pytest.raises(ValueError):
        summary(_toy_df(), time=20, ref='nope')
    with pytest.raises(ValueError):
        summary(_toy_df(), time=99)


def test_tukey_cld_hand():
    """A (12) and REF (10) are close, B (22) far -> A and REF share a letter."""
    res = tukey(_toy_df(), metric='Hpix', time=20, alpha=0.05)
    letters = res.set_index('sample')['letter']
    assert letters['A'] == letters['REF']
    assert letters['B'] != letters['A']
    assert res.attrs['anova']['P'] < 0.05
    assert len(res.attrs['pairs']) == 3                # 3 choose 2


def test_tukey_matches_statsmodels():
    """Pairwise p-values agree with statsmodels pairwise_tukeyhsd."""
    from itertools import combinations
    sm = pytest.importorskip('statsmodels.stats.multicomp')
    rng = np.random.default_rng(42)
    df = pd.DataFrame({'sample': np.repeat(list('ABCD'), 5),
                       't (min)': 20,
                       'Hpix': np.concatenate([rng.normal(m, 1.5, 5) for m in (10, 12, 18, 19)])})
    res = tukey(df, metric='Hpix', time=20)
    smr = sm.pairwise_tukeyhsd(df['Hpix'], df['sample'], alpha=0.05)
    ours = {(r['a'], r['b']): r['p'] for _, r in res.attrs['pairs'].iterrows()}
    for (a, b), p in zip(combinations(sorted(df['sample'].unique()), 2), smr.pvalues):
        key = (a, b) if (a, b) in ours else (b, a)
        assert ours[key] == pytest.approx(float(p), abs=1e-8), (a, b)
        assert (ours[key] >= 0.05) == (float(p) >= 0.05)


def test_timecourse():
    df = _toy_df()
    df.loc[df['t (min)'] == 20, 't (min)'] = 0        # two time points
    df = pd.concat([df, _toy_df()], ignore_index=True)
    tc = timecourse(df, metric='Hpix')
    a0 = tc[(tc['sample'] == 'A') & (tc['t (min)'] == 0)]
    assert len(tc) == 6
    assert a0['Hpix mean'].iloc[0] == pytest.approx(12.0)
    assert a0['n'].iloc[0] == 3


def test_summary_reproduces_paper_sheet(golden_per_slice):
    """summary() on the paper's full per-slice table reproduces Summary20 (4 sig figs)."""
    want = pd.read_csv(FIXTURES / 'summary20_golden.csv')
    want = want.dropna(subset=['sample']).set_index('sample')
    res = summary(golden_per_slice, time=20, ref='PBF').set_index('sample')
    for s, row in want.iterrows():
        assert res.loc[s, 'n'] == row['n']
        for col, got in [('Hpix mean', 'Hpix mean'), ('Hpix SD', 'Hpix SD'),
                         ('Hrad mean', 'Hrad mean'), ('Hrad SD', 'Hrad SD'),
                         ('Cedge mean', 'Cedge mean'), ('Cedge SD', 'Cedge SD')]:
            assert sig(res.loc[s, got]) == sig(row[col]), (s, col)
        if s != 'PBF':
            assert sig(res.loc[s, 'S(Hpix) vs PBF']) == sig(row['S(Hpix) vs PBF']), s
            assert sig(res.loc[s, 'S(Hrad) vs PBF']) == sig(row['S(Hrad) vs PBF']), s


def test_tukey_on_paper_data(golden_per_slice):
    """Structure + sanity of Tukey letters on the paper's Hpix at 20 min."""
    res = tukey(golden_per_slice, metric='Hpix', time=20)
    letters = res.set_index('sample')['letter']
    # 2S8AC (25.4) is clearly above PBF (13.5); n = 3 each -> different letters
    assert letters['2S8AC'] != letters['PBF']
    assert res.attrs['anova']['df_error'] == 14       # 7 samples x 3 - 7
    assert all(res['n'] == 3)
