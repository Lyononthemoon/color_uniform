# -*- coding: utf-8 -*-
"""Command-line interface: color_uniform <extract|summary|tukey|timecourse|run>."""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import __version__
from .extract import extract
from .pipeline import Params
from .stats import summary, timecourse, tukey


def _write(df, path):
    """Write a DataFrame as CSV or XLSX depending on the extension."""
    if path.lower().endswith(('.xlsx', '.xls')):
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False)
    print('wrote %s (%d rows)' % (path, len(df)))


def _add_params(ap):
    ap.add_argument('--n-slices', type=int, default=3, help='slices per frame (default 3)')
    ap.add_argument('--block', type=int, default=4, help='block-mean factor (default 4)')
    ap.add_argument('--y-min', type=float, default=65, help='min luminance in disc bbox (default 65)')
    ap.add_argument('--min-cc-frac', type=float, default=0.01,
                    help='keep components above this fraction of disc area (default 0.01)')
    ap.add_argument('--erode-frac', type=float, default=0.03,
                    help='erosion fraction of equivalent radius (default 0.03)')
    ap.add_argument('--gloss-pct', type=float, default=99.0,
                    help='gloss-trim percentile (default 99)')
    ap.add_argument('--rings', type=int, default=20, help='radial profile rings (default 20)')


def _params_from(args):
    return Params(n_slices=args.n_slices, block=args.block, y_min=args.y_min,
                  min_cc_frac=args.min_cc_frac, erode_frac=args.erode_frac,
                  gloss_pct=args.gloss_pct, rings=args.rings)


def _read_table(path):
    return pd.read_excel(path) if path.lower().endswith(('.xlsx', '.xls')) else pd.read_csv(path)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='color_uniform',
        description='Color-transition uniformity metrics (Hpix / Hrad / Cedge) from '
                    'cooking/browning photos, with mean+/-SD, similarity scores and '
                    'ANOVA-Tukey summary.')
    ap.add_argument('--version', action='version', version='%(prog)s ' + __version__)
    sub = ap.add_subparsers(dest='cmd', required=True)

    ex = sub.add_parser('extract', help='photos -> per-slice metrics table')
    ex.add_argument('photos_dir', help='root directory with per-sample subdirectories '
                                       'containing <t>min.jpg files')
    ex.add_argument('-o', '--out', default='per_slice.csv', help='output CSV/XLSX')
    _add_params(ex)

    sm = sub.add_parser('summary', help='per-slice table -> sample-level mean+/-SD (+ S scores)')
    sm.add_argument('table', help='per-slice CSV/XLSX from extract')
    sm.add_argument('--time', type=int, default=20, help='time point in min (default 20)')
    sm.add_argument('--ref', default=None, help='reference sample for S scores (e.g. PBF)')
    sm.add_argument('-o', '--out', default='summary.csv')

    tk = sub.add_parser('tukey', help='per-slice table -> one-way ANOVA + Tukey HSD letters')
    tk.add_argument('table', help='per-slice CSV/XLSX from extract')
    tk.add_argument('--metric', default='Hpix', choices=['Hpix', 'Hrad', 'Cedge', 'meanY'])
    tk.add_argument('--time', type=int, default=20)
    tk.add_argument('--alpha', type=float, default=0.05)
    tk.add_argument('--pairs', default=None, help='also write the pairwise table here')
    tk.add_argument('-o', '--out', default='tukey.csv')

    tc = sub.add_parser('timecourse', help='per-slice table -> tidy time course of one metric')
    tc.add_argument('table')
    tc.add_argument('--metric', default='Hpix', choices=['Hpix', 'Hrad', 'Cedge', 'meanY'])
    tc.add_argument('-o', '--out', default='timecourse.csv')

    rn = sub.add_parser('run', help='one-shot: extract + summary + tukey + timecourse')
    rn.add_argument('photos_dir')
    rn.add_argument('-o', '--out', default='per_slice.csv', help='per-slice output path')
    rn.add_argument('--time', type=int, default=20)
    rn.add_argument('--ref', default=None)
    rn.add_argument('--metric', default='Hpix', choices=['Hpix', 'Hrad', 'Cedge', 'meanY'])
    rn.add_argument('--alpha', type=float, default=0.05)
    _add_params(rn)

    args = ap.parse_args(argv)

    if args.cmd == 'extract':
        _write(extract(args.photos_dir, _params_from(args)), args.out)

    elif args.cmd == 'summary':
        _write(summary(_read_table(args.table), args.time, args.ref), args.out)

    elif args.cmd == 'tukey':
        res = tukey(_read_table(args.table), args.metric, args.time, args.alpha)
        an = res.attrs['anova']
        print('one-way ANOVA (%s @ %s min): F(%d, %d) = %.3f, P = %.4g'
              % (an['metric'], an['time'], an['df_model'], an['df_error'], an['F'], an['P']))
        if args.pairs:
            _write(res.attrs['pairs'], args.pairs)
        res.attrs = {}
        _write(res, args.out)

    elif args.cmd == 'timecourse':
        _write(timecourse(_read_table(args.table), args.metric), args.out)

    elif args.cmd == 'run':
        df = extract(args.photos_dir, _params_from(args))
        _write(df, args.out)
        stem = args.out.rsplit('.', 1)[0]
        _write(summary(df, args.time, args.ref), stem + '_summary.csv')
        res = tukey(df, args.metric, args.time, args.alpha)
        an = res.attrs['anova']
        print('one-way ANOVA (%s @ %s min): F(%d, %d) = %.3f, P = %.4g'
              % (an['metric'], an['time'], an['df_model'], an['df_error'], an['F'], an['P']))
        res.attrs = {}
        _write(res, stem + '_tukey.csv')
        _write(timecourse(df, args.metric), stem + '_timecourse.csv')

    return 0


if __name__ == '__main__':
    sys.exit(main())
