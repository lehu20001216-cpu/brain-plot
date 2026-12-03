# Brain-plot visual upgrade

The existing ERP, TFR, cluster and microstate defaults remain available. The new
looks are opt-in. The upgrade also adds **nine chart types** for tabular,
measurement-method and eye-tracking data. All preview data are synthetic.

**[Open the figure gallery](upgrade-gallery/README.md)** · **[20-round review ledger](#20-round-review-ledger)**

## Use the upgrade

| Preset | Choose it for |
|---|---|
| `brain-editorial` | A paper figure with quiet guide lines, clear hierarchy and cool/warm contrast. |
| `brain-accessible` | A figure where category distinctions must survive grayscale or color-vision differences. ERP table waveforms carry a color, dash and sparse marker. |
| `brain-talk` | A talk or lab-meeting projection: larger labels and thicker strokes. |
| `brain-paper` | The existing look and library defaults. |

Set `"preset": "brain-editorial"` in a unified figure contract, or use
`--preset brain-editorial` for the sequence commands. A standalone distribution
spec also accepts `preset`. Existing specialist CLI scripts still use their
own scientific and style rules.

```bash
python brain-plot/brain_plot.py list-types
python brain-plot/brain_plot.py distribution examples/specs/distribution_ecdf.json
python brain-plot/brain_plot.py sequence transitions examples/data/synthetic_eye_intervals.csv --out ./sequence-demo
python examples/render_upgrade_gallery.py --out ./synthetic-gallery
```

The distribution examples expect one value per row or, for paired difference and
agreement, one complete paired measurement per row. They do not infer
significance. Paired difference plots accept a user-supplied interval; agreement
limits are descriptive. The quantile shift is group B minus group A using the
explicit order in the spec.

Sequence inputs are `subject,state,start_ms,end_ms` plus optional `trial`. They
do not assume that gaps are observed fixations. The transition matrix estimates
conditional proportions over eligible pairs; occupancy integrates recorded
duration. Neither silently bridges a trial boundary or imputes missing recording.
New standalone exports include PNG, editable SVG and run metadata.

## 20-round review ledger

| # | Improvement | Checked with |
|---:|---|---|
| 01 | Editorial preset: differentiated paper typography, strokes and white canvas | Style suite; same-data ERP preview |
| 02 | Accessible preset: high-contrast color plus encodings independent of color | Palette/contrast assertions; accessible ERP preview |
| 03 | Talk preset: larger labels and stronger strokes | Style suite; same-data talk preview |
| 04 | Series registry: consistent dashes and markers across panels, with explicit overrides | Registry tests; shared two-panel ERP preview |
| 05 | Quiet quantitative guides, readable ink and unbounded panel lettering | Grid, contrast and A–Z/AA tests |
| 06 | Editable SVG with deterministic IDs and fixed-canvas PNG for opt-in presets | Export checks; gallery render |
| 07 | Empirical CDF, including ties and group ordering | Numeric ECDF test and preview |
| 08 | Within-pair differences with optional author interval | Pair direction and no-fabricated-interval tests |
| 09 | Agreement plot with descriptive bias and sample-SD limits | Bland–Altman numerical test |
| 10 | Normal Q–Q plot | Sorting and nonconstant input test |
| 11 | Two-group empirical quantile shift | Explicit contrast direction test |
| 12 | Row-conditional state-transition matrix | Adjacent pairs, gaps and missing rows tests |
| 13 | Time-faithful scanpath raster | Interval duration and actual-gap tests |
| 14 | Duration-weighted state occupancy with uncovered time shown | Split-bin, boundary and missing exposure tests |
| 15 | Dwell distribution with observed intervals, median and IQR | Numeric duration test |
| 16 | Integrate the new styles into the unified renderer, render subtitles, keep original ERP polarity | Four renders of the same synthetic ERP dataset |
| 17 | Validate dimensions, panel overlap, spans and linked axes before loading data | Compositor validation cases |
| 18 | Preserve prior exports and partial bundles, include PDF in run metadata when requested | History regression and partial-output test |
| 19 | Discover and run both new chart families from the unified CLI | Catalogue test and real CLI examples |
| 20 | Add reproducible synthetic inputs and a side-by-side, 13-image visual gallery | Gallery regeneration and visual checks |

## Verification

Run the focused regression suite with:

```bash
MPLBACKEND=Agg python -m unittest discover -s brain-plot/test -p 'test_*upgrade.py' -v
```

Cloud verification: **22 focused tests passed**. The pre-existing behavior,
cluster, ERP-image, TFR, universal v2 and universal v3 regression scripts also
passed. The binary EEGLAB fixtures were not available to the isolated cloud
checkout; this is not a claim that the full suite, Windows export, or every
3D backend was exercised.

The gallery uses only cloud-generated synthetic inputs. Existing participant
images and EEG fixtures were not edited. See the branch history for the changes;
this upgrade was not merged into `main`.

