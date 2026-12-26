# Reading data and choosing other figures

There is no JSON figure specification since 5.0. Use `help(bp.inspect)` to explore a path.
Use `bp.load(path)` for single files or participant folders (returns native MNE objects or a pandas table; follow epoched tables with `bp.average(data)`). See `help(bp.load)` and `help(bp.average)`.
Confirm the participant and condition identifiers before summarising. Check units against the study records.

| Request | Examples |
|---|---|
| Behavioural distributions or paired observations | `bp.behavior.raincloud`, `bp.behavior.paired` |
| Model coefficients or predictions | `bp.stats.forest`, `bp.stats.sweep` |
| Connectivity | `bp.stats.connectivity`, `bp.stats.network`, `bp.stats.connectogram` |
| Decoding over time, train-by-test time, classification errors | `bp.decoding.decoding`, `bp.decoding.generalization`, `bp.decoding.confusion` |
| Gaze paths, pupil, dwell time | `bp.eye.scanpath`, `bp.eye.pupil`, `bp.eye.dwell` |
| Fitted ICA diagnostics | `bp.ica.topomap`, `bp.ica.topomap_erpimage_psd_variance` |

## Independent check for a single waveform

In a fresh output directory, compare the export with the source channel in the displayed units.

```python
import brainplot as bp
import numpy as np
import pandas as pd

face = bp.datasets.n170_average()["Face"]
disp = bp.erp.waveform(face, picks="PO8")
rows = pd.read_csv(disp.save("wave.csv"))
np.testing.assert_allclose(rows.time_ms, face.times * 1000, atol=1e-8)
np.testing.assert_allclose(rows.value, face.get_data(picks=["PO8"])[0] * 1e6, atol=1e-8)
```
