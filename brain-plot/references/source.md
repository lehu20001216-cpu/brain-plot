# Sources

Use `bp.source.cortex` for surface estimates, `bp.source.envelope` or `bp.source.traces` for time courses,
and `bp.source.envelope_waveform` to compare a source envelope with a sensor waveform. For volumes choose
`bp.source.ortho`, `bp.source.slice` or `bp.source.glassbrain`.

```python
import brainplot as bp

data = bp.datasets.n170_source()
disp = bp.source.envelope(data["surface"])
```

Verify anatomy, hemisphere, viewing orientation, sign and scale against the analysis. Inspect each view for
blank output. Distinguish display thresholds from statistical evidence. Cite the inverse method, reference
anatomy and noise covariance only when documented.
