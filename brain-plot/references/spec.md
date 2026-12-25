# Reading data, shared arguments, and the other domains

Read after `SKILL.md`. Every figure draws from its data alone; arguments change it (U1). `brainplot list-types` prints
all figures, `help(bp.<domain>.<figure>)` its arguments. There is no JSON specification since 5.0.

## Reading

| Have | Use |
|---|---|
| A folder with an average or epochs file per person | `bp.read_evokeds("data/{group}/{subject}-ave.fif")`: a table with a row per person and condition |
| One file of MNE, EEGLAB, FieldTrip, Cartool, BESA, or a table | `bp.load(path)`: goes into the figures as it is |
| Unknown | `bp.inspect(path)` or `brainplot inspect <path>`: groups, conditions, channels, times |

Formats and what each reader checks: `docs/UNIVERSAL_INGESTION_GUIDE.md` in the repository. Subject files are only read.

## Arguments most figures take

| Argument | Meaning |
|---|---|
| `hue`, `split` | columns, or factors of names such as `Face/Intact`, for colours and for panels |
| `size_mm` | printed size (width, height), or `"single"` (85 mm wide) or `"double"` (180 mm) |
| `title`, `xlabel`, `ylabel`, `xlim`, `ylim`, `vlim` | texts and ranges |
| `parts` | the look of one part, `{"line": {"width": 2}, "legend": False}`; the docstring lists the parts |
| `ax`, `cax`, `subfig` | draw into your own Matplotlib figure |

`bp.set_style(theme="lagoon")` changes the colours of the figures that follow, `with bp.theme(...)` those inside the block;
the themes are `bp.COLOR_THEMES`.

## Saving

`disp.save("figure.png")` writes PNG, SVG, PDF, EPS or TIFF by the ending at 600 dpi; `formats=["png", "svg"]` writes
several. It replaces a file of that name, so give a new render a new name. A figure that fails the quality check is not
written; `disp.qa()` says why (`fail_count`, `checks`). `disp.caption()` gives the caption. `disp.save("figure.csv")`
writes the plotted numbers of waveforms, maps and behaviour figures as a long table, with people numbered.

## The other domains

| Domain | Figures |
|---|---|
| Behaviour: a table with a row per person and condition, or per trial | `bp.behavior.raincloud`, `.points`, `.bar`, `.box`, `.violin`, `.paired`, `.interaction`, `.histogram`, `.ecdf`, `.qq`, `.quantiles` |
| Decoding: scores per person | `bp.decoding.decoding`, `.generalization`, `.confusion` |
| Statistics and connectivity: finished results | `bp.stats.forest`, `.scatter`, `.null`, `.timecourse`, `.heatmap`, `.sweep`, `.connectivity`, `.network`, `.connectogram` |
| Eye movements: tables of fixations, saccades, pupil | `bp.eye.scanpath`, `.fixations`, `.position`, `.saccades`, `.pupil`, `.looks`, `.dwell`, `.regions` |
| ICA | `bp.ica.topomap`, `.topomap_erpimage_psd_variance` |

```python
import brainplot as bp
import pandas as pd

rt = pd.DataFrame({
    "subject": [s for s in range(12) for _ in range(2)],
    "condition": ["Face", "Car"] * 12,
    "rt": [420 + 9 * s + 25 * c for s in range(12) for c in range(2)],
})
bp.behavior.raincloud(rt, x="condition", y="rt")
```

- The user's own p values: `bp.behavior.bar(rt, y="rt", p_values={("Face", "Car"): 0.003})`, or the pairs table of `emmeans` as R
  writes it. Never compute or invent them. `stars=True` writes stars.
- Two measures: `y=["RT", "ACC"]`.
- Predictions of a mixed model: `bp.stats.sweep(table)` with the table of `emmeans`, `ggeffects` or `predict`, `raw=` for the data
  below. Coefficients: `bp.stats.forest(table)` with `broom.mixed::tidy`; `reference=1` for odds ratios.
