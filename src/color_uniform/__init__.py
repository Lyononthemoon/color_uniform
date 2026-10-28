# -*- coding: utf-8 -*-
"""color_uniform: color-transition uniformity metrics from cooking photos.

Extracts Hpix / Hrad / Cedge per slice from overhead photos of fried or
cooked slices on a neutral white background, plus sample-level statistics
(mean +/- SD, similarity scores vs a reference, one-way ANOVA with Tukey HSD
compact letter display).
"""
from .extract import COLUMNS, extract, find_photos, process_image
from .pipeline import (LUMA, Params, block_mean, components, erode,
                       kmeans_labels, otsu, slice_metrics)
from .stats import METRICS, score, summary, timecourse, tukey

__version__ = '0.1.0'
__all__ = ['COLUMNS', 'LUMA', 'METRICS', 'Params', 'block_mean', 'components',
           'erode', 'extract', 'find_photos', 'kmeans_labels', 'otsu',
           'process_image', 'score', 'slice_metrics', 'summary', 'timecourse',
           'tukey', '__version__']
