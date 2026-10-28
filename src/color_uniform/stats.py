# -*- coding: utf-8 -*-
"""Sample-level statistics.

* :func:`summary` — per-sample mean +/- SD (n slices) and similarity scores
  S = min(r, 1/r) versus a reference sample.
* :func:`tukey` — one-way ANOVA + Tukey HSD compact letter display (CLD,
  Piepho 2004).  p-values use the studentized range distribution (scipy >= 1.7)
  and are cross-checked against ``statsmodels`` in the test suite.
"""
from __future__ import annotations

import string

import numpy as np
import pandas as pd
from scipy import stats as sps

METRICS = ('Hpix', 'Hrad', 'Cedge', 'meanY')


def score(r):
    """S = min(r, 1/r): 1 = same as reference; lower = deviates (either direction)."""
    return float(min(r, 1.0 / r))


def summary(df, time=20, ref=None):
    """Per-sample mean +/- SD over slices at ``time`` min.

    With ``ref`` given, adds ``S(Hpix)`` / ``S(Hrad)`` similarity scores versus
    the reference sample (1 = identical heterogeneity).  Layout mirrors the
    paper's ``Summary20`` sheet.
    """
    d = df[df['t (min)'] == time]
    if d.empty:
        raise ValueError('no rows at t = %s min' % time)
    g = d.groupby('sample', sort=False)
    res = pd.DataFrame({'n': g.size()})
    for m in METRICS:
        res[f'{m} mean'] = g[m].mean()
        res[f'{m} SD'] = g[m].std(ddof=1)
    if ref is not None:
        if ref not in res.index:
            raise ValueError('reference sample %r not found at t = %s min' % (ref, time))
        for m in ('Hpix', 'Hrad'):
            r = res[f'{m} mean'] / res.loc[ref, f'{m} mean']
            res[f'S({m}) vs {ref}'] = np.minimum(r, 1.0 / r)
    return res.reset_index().rename(columns={'index': 'sample'})


def _maximal_cliques(nodes, adj):
    """Bron–Kerbosch with pivoting; returns the maximal cliques of a graph."""
    cliques = []

    def bk(r, p, xs):
        if not p and not xs:
            cliques.append(set(r))
            return
        pivot = max(p | xs, key=lambda u: len(adj[u] & (p | xs)))
        for v in sorted(p - adj[pivot]):
            bk(r | {v}, p & adj[v], xs & adj[v])
            p = p - {v}
            xs = xs | {v}

    bk(set(), set(nodes), set())
    return cliques


def _tukey_cld(samples, means, nonsig):
    """Compact letter display (Piepho 2004).

    Letters correspond to maximal cliques of the non-significance graph, so
    every pair declared non-significant shares at least one letter.  Letter
    'a' is given to the clique containing the highest mean.
    """
    adj = {s: set() for s in samples}
    for (a, b), same in nonsig.items():
        if same and a != b:
            adj[a].add(b)
    cliques = _maximal_cliques(set(samples), adj)
    cliques.sort(key=lambda c: -max(means[s] for s in c))
    letters = {s: set() for s in samples}
    for idx, c in enumerate(cliques):
        ch = string.ascii_lowercase[idx] if idx < 26 else 'z%d' % idx
        for s in c:
            letters[s].add(ch)
    return {s: ''.join(sorted(v)) for s, v in letters.items()}


def tukey(df, metric='Hpix', time=20, alpha=0.05):
    """One-way ANOVA + Tukey HSD (CLD letters) for one metric at ``time`` min.

    Returns a per-sample table (mean, SD, n, letter).  ANOVA F/P, error df and
    the full pairwise table are attached as ``result.attrs['anova']`` and
    ``result.attrs['pairs']``.
    """
    d = df[df['t (min)'] == time]
    samples = list(d['sample'].unique())
    if len(samples) < 2:
        raise ValueError('need >= 2 samples for ANOVA')
    groups = [d.loc[d['sample'] == s, metric].to_numpy(float) for s in samples]

    F, p_anova = sps.f_oneway(*groups)
    k = len(groups)
    n_all = sum(len(g) for g in groups)
    df_e = n_all - k
    mse = sum((len(g) - 1) * g.var(ddof=1) for g in groups) / df_e

    means = {s: g.mean() for s, g in zip(samples, groups)}
    ns = {s: len(g) for s, g in zip(samples, groups)}
    nonsig = {(a, b): False for a in samples for b in samples}
    pairs = []
    for i, a in enumerate(samples):
        for b in samples[i + 1:]:
            se = np.sqrt(mse / 2.0 * (1.0 / ns[a] + 1.0 / ns[b]))
            q = abs(means[a] - means[b]) / se
            pv = float(sps.studentized_range.sf(q, k, df_e))
            same = pv >= alpha
            nonsig[(a, b)] = nonsig[(b, a)] = same
            pairs.append({'a': a, 'b': b, 'diff': means[a] - means[b], 'p': pv,
                          'significant': not same})

    cld = _tukey_cld(samples, means, nonsig)
    res = pd.DataFrame([{'sample': s, 'n': ns[s], f'{metric} mean': means[s],
                         f'{metric} SD': d.loc[d['sample'] == s, metric].std(ddof=1),
                         'letter': cld[s]}
                        for s in sorted(samples, key=lambda s: means[s], reverse=True)])
    res.attrs['anova'] = {'metric': metric, 'time': time, 'F': float(F), 'P': float(p_anova),
                          'df_model': k - 1, 'df_error': int(df_e), 'MSE': float(mse),
                          'alpha': alpha}
    res.attrs['pairs'] = pd.DataFrame(pairs)
    return res


def timecourse(df, metric='Hpix'):
    """Tidy long-format time course of one metric: sample x t -> mean, SD, n."""
    g = df.groupby(['sample', 't (min)'])[metric]
    return (pd.DataFrame({'mean': g.mean(), 'SD': g.std(ddof=1), 'n': g.size()})
            .reset_index()
            .rename(columns={'mean': f'{metric} mean', 'SD': f'{metric} SD'}))
