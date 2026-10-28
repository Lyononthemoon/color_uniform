# Example data

`photos/` holds 16 frames from the source study's pan-frying time course:

| sample | frames | demonstrates |
|---|---|---|
| `PBF` (pork backfat reference) | 0/1/2/4/6/10/15/20 min | the standard path: 3 well-separated slices per frame |
| `8C2A` (caseinate HIPE gel) | 0/1/2/4/6/10/15/20 min | the hard path: at 0 min all three slices merge into one component (split k = 3); at 6/10/20 min pairs touch (split k = 2) |

Run:

```bash
color_uniform run example/photos -o demo.csv --ref PBF
```

Expected: 48 rows (2 samples × 8 times × 3 slices); `note` column shows the
k-means split events for 8C2A; `tests/test_golden.py` verifies every value
against the published extraction.

`tests/fixtures/raw_per_slice_golden.csv` additionally contains the full
7-sample × 8-time × 3-slice extraction (168 rows, all samples of the source
study), which the stats tests use to reproduce the published 20-min summary
table.
