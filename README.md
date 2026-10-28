# color_uniform

Color-transition uniformity metrics — **Hpix, Hrad, Cedge** — extracted from
overhead photos of fried/cooked slices, plus sample-level statistics
(mean ± SD, similarity scores vs a reference, one-way ANOVA with Tukey HSD
compact letters).

Turns the qualitative claim "*sample X browned more uniformly than sample Y*"
into three quantitative, repeatable descriptors computed per slice and
averaged over replicates.

Pure Python: NumPy + SciPy + Pillow + pandas only.

## The pipeline (per photo)

1. **EXIF-orient**, convert to RGB; compute luminance `Y` (Rec. 709) and
   chroma `D = R − B`; average over 4×4 blocks (noise reduction).
2. **Otsu(Y)** over the full frame; the largest bright component is the
   white background disc (filter paper); work inside its bounding box
   (`Y > 65`).
3. **Otsu(D)** inside the disc: cooked slices are golden/amber (`D` high);
   paper, stains, shadows and creases are neutral (`D` low).
4. **Component handling**:
   - more components than slices (crumbs, stains) → keep the *n* largest;
   - fewer because slices physically touch → split merged components by
     area expectation `k = round(area / mean-slice-area)` using coordinate
     k-means (Voronoi cut through the neck).
5. **Per slice**: erode the mask by 3 % of the equivalent radius (kills the
   boundary halo), trim the top-1 % brightest pixels (specular gloss), then
   compute the metrics.

## Metrics

| metric | definition | reads as |
|---|---|---|
| `Hpix` | SD of Y over kept pixels | overall surface heterogeneity (primary) |
| `Hrad` | SD of the 20-ring mean-Y radial profile | pattern heterogeneity, gloss-robust |
| `Cedge` | mean Y (r < 0.5R) − mean Y (r > 0.85R) | edge-browning contrast (+ = darker rim); diagnostic only, crosses zero — do not ratio-score |
| `meanY` | mean Y | overall browning level |

Uniformity **score** vs a reference sample (e.g. pork backfat, PBF):
`S = min(r, 1/r)` on sample-level means — 1 = same heterogeneity as the
reference, lower = deviates (either more uniform or more mottled).

## Install

```bash
pip install -e .          # from a clone
# or, once public:
pip install git+https://github.com/Lyononthemoon/color_uniform.git
```

## Quickstart

Photos are organised one subdirectory per sample, filenames encoding the
time point (`0min.jpg`, `10min.jpg`, …):

```
photos/
├── PBF/    0min.jpg 1min.jpg … 20min.jpg
├── 8C2A/   0min.jpg …
```

One-shot (extract + summary + Tukey + time course):

```bash
color_uniform run example/photos -o per_slice.csv --ref PBF
```

Single steps:

```bash
color_uniform extract photos/ -o per_slice.csv
color_uniform summary per_slice.csv --time 20 --ref PBF -o summary.csv
color_uniform tukey   per_slice.csv --metric Hpix --time 20 --pairs pairs.csv -o tukey.csv
color_uniform timecourse per_slice.csv --metric Hpix -o timecourse.csv
```

Python API:

```python
from color_uniform import extract, summary, tukey, Params

df = extract('photos/')                          # one row per slice
res = summary(df, time=20, ref='PBF')            # mean ± SD + S scores
letters = tukey(df, metric='Hpix', time=20)      # ANOVA + CLD letters
# non-default protocol (e.g. 4 slices per frame, 2x2 blocks):
df = extract('photos/', Params(n_slices=4, block=2))
```

Outputs are CSV by default; any `*.xlsx` output path switches to Excel
(ready to import into Origin / GraphPad / R).

## Statistics

* `summary`: sample-level mean ± SD over slices (n per sample reported).
* `tukey`: one-way ANOVA (F test) + all-pairs Tukey HSD with **compact letter
  display**. p-values use the studentized range distribution
  (`scipy.stats.studentized_range`); pairwise p-values are cross-checked
  against `statsmodels.stats.multicomp.pairwise_tukeyhsd` in the test suite.
  CLD letters are built from maximal cliques of the non-significance graph,
  so every pair declared non-significant shares at least one letter.

## Input protocol (what the defaults assume)

* Overhead photo, **n slices per frame** (default 3), on a **neutral white
  background** (e.g. filter paper) filling most of the frame.
* The colour contrast exploited is *golden/amber food surface vs neutral
  background* — a coloured or strongly warm-cast background breaks the
  `D = R − B` discrimination (adjust or re-implement step 3 for your setup).
* Filename encodes the time point: `<t>min.jpg`.
* Photo resolution may differ **between samples** (metrics are luminance
  statistics, not areas) but keep it constant **within** a sample if you
  compare areas across time.

## Validation

The port is bit-exact against the original research implementation: rerunning
the bundled 16 example photos reproduces **192/192 metric values with zero
difference** versus the original run's output, and matches the published
per-slice table (rounded to ≤ 3 decimals) within rounding tolerance —
including the tricky frames where slices physically touch and are split by
coordinate k-means.

```bash
pip install -e ".[dev]"
pytest            # 21 tests: unit + statsmodels cross-check + golden photo test
```

## Known limitations

* **Uncooked white-on-white fails**: a raw gel that is as white as the paper
  has no chroma contrast (Otsu(D) degenerates, e.g. threshold ≈ 2). Detect
  such frames from an implausibly low `thrD` and exclude the time point.
* **Cross-sample area comparisons are meaningless when camera resolution
  differs** — use `area (blocks)` only within a sample/time series.
* Gloss trimming assumes specular highlights are the brightest ≤ 1 % of
  pixels; heavily glare-dominated photos need a lower `gloss_pct`-style
  treatment (parameter available in `Params`).
* `S` scores are ratios of sample means over *n = slices* per sample — with
  n = 3 treat them as descriptive, not inferential (as in the source study).

## Citation

Method developed for and validated in a food-structure manuscript
(Lyononthemoon, under review); DOI will be added here upon publication.

## License

MIT — see [LICENSE](LICENSE).
