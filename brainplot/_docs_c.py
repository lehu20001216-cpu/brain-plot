"""Help texts of the time-frequency, spectral and statistical figures, in the numpydoc standard."""

from __future__ import annotations

SHARED: dict[str, str] = {
    "tfr_values": """
values : None
    Unused for time-frequency plots (shared with :func:`brainplot.tfr.plot`). Leave as None.""",
    "tfr_times": """
times : array-like of float | None
    Strictly increasing sample times in seconds for array input. MNE TFR objects supply their own and raise
    ``ValueError`` if ``times`` is also passed.""",
    "tfr_freqs": """
freqs : array-like of float | None
    Strictly increasing positive frequencies in Hz for array input. MNE TFR objects supply their own and raise
    ``ValueError`` if ``freqs`` is also passed.""",
    "tfr_unit": """
unit : str | None
    Label of the power values, such as ``"dB"``. With ``baseline`` and ``mode="logratio"``, ``unit="dB"`` (or
    ``quantity="dB"``) multiplies ``log10(ratio)`` by 10 to give decibels; ``unit="dB"`` is refused with other
    baseline modes except ``"mean"``. A power unit such as ``"µV²"`` is refused with every baseline mode except
    ``"mean"``. For ``measure="itc"``, only None or ``"fraction"`` is accepted.""",
    "tfr_baseline": """
baseline : tuple of float | None
    Time interval ``(tmin, tmax)`` in seconds for baseline correction of power; either end may be None to use the
    start or end of the epoch. Refused when ``measure="itc"``. Defaults to None (no baseline correction).""",
    "tfr_mode": """
mode : "mean" | "ratio" | "logratio" | "percent" | "zscore" | "zlogratio" | None
    Baseline correction method, as in MNE. Requires ``baseline``; raises ``ValueError`` if given without
    ``baseline`` or with ``measure="itc"``. Defaults to ``"logratio"`` when ``baseline`` is set. ``"logratio"`` and
    ``"zlogratio"`` require strictly positive power values unless ``force=True``.""",
    "tfr_measure": """
measure : "power" | "itc"
    Quantity represented by the values: ``"power"`` (default) or ``"itc"`` (inter-trial coherence, already a real
    fraction in ``[0, 1]`` without baseline correction).""",
    "tfr_force": """
force : bool | None
    With ``baseline``, apply baseline correction even if the data are already baseline-corrected or contain
    non-positive values. Defaults to False.""",
    "cluster_statistic": """
statistic : "t" | "F"
    Selects the default colour scale and label without running a test: ``"t"`` (default) uses a symmetric diverging
    scale for signed values; ``"F"`` uses a non-negative sequential scale starting at zero.""",
    "cluster_stat_method": """
stat_method : "fdr" | "bonferroni" | "none" | None
    Multiple-comparison correction when computing mass-univariate t tests from 3-D subject arrays or paired
    :class:`mne.Evoked` lists. Defaults to ``"fdr"`` (Benjamini–Hochberg).""",
    "cluster_ch_names": """
ch_names : sequence of str | None
    Unique channel names along the channel axis of the matrix. Optional when ``info`` is given.""",
    "stats_annotate": """
annotate_stats : bool | None
    If True, write the correlation statistic and p value in the upper-left corner and store the result on
    ``ax._brainplot_stats``. Defaults to False.""",
    "stats_nonparametric": """
nonparametric : bool | None
    With ``annotate_stats=True``, compute Spearman's rank correlation instead of Pearson's r. Defaults to False.""",
    "conn_data": """
data : array-like | pandas.DataFrame
    Square ``(n_nodes, n_nodes)`` connectivity matrix with at least two nodes and finite values. A DataFrame must have
    matching row and column names, which supply default node labels.""",
    "conn_labels": """
labels : sequence of str | None
    Node labels of length ``n_nodes``. Inferred from DataFrame columns when available, else ``N1``, ``N2``, ...""",
    "conn_vlim": """
vlim : tuple of float | None
    Explicit colour limits ``(vmin, vmax)``. If None (default), ``(0, vmax)`` for non-negative matrices and symmetric
    ``(-vmax, vmax)`` for signed matrices.""",
    "conn_cmap": """
cmap : str | matplotlib.colors.Colormap | None
    Colormap for connection weights. If None (default), uses a diverging colormap for signed limits and a sequential
    colormap for non-negative limits.""",
    "conn_threshold": """
threshold : float | None
    Hide connections with absolute weight below this threshold. If None (default), show all finite connections.""",
    "ref_sassenhagen": """
References
----------
.. [1] Sassenhagen, J., & Draschkow, D. (2019). Cluster-based permutation tests of MEG/EEG data do not establish
   significance of effect latency or location. *Psychophysiology*, 56(6), e13335.
   https://doi.org/10.1111/psyp.13335""",
}
SHARED = {name: text.strip() for name, text in SHARED.items()}

FIGURES: dict[str, str] = {
    "tfr.tfr": """
Plot a time-frequency power or inter-trial coherence (ITC) map.

Draws precomputed time-frequency values on a logarithmic frequency axis with a dashed vertical line at time zero.
With ``by="electrode"``, draws one small spectrogram per channel arranged on a 2-D head outline.

Parameters
----------
data : mne.time_frequency.AverageTFR | mne.time_frequency.EpochsTFR | array-like
    Real 2-D ``(n_freqs, n_times)`` array (with ``times`` and ``freqs``) or an MNE TFR object. With
    ``by="electrode"``, a multi-channel MNE TFR object or a 3-D ``(n_channels, n_freqs, n_times)`` array (with
    ``times``, ``freqs`` and ``info``). Complex coefficients raise ``ValueError``.
%(tfr_values)s
picks : str | int | slice | list | None
    Channels to select from an MNE TFR (one physical channel type). Several named channels are averaged
    automatically. If ``"auto"`` (default), selects a single representative channel.
combine : "mean" | None
    With MNE TFR objects, ``"mean"`` averages across selected channels and (for ``EpochsTFR``) across epochs.
    Without it, multi-channel or multi-epoch objects raise unless a list of ``picks`` or a single-channel
    ``EpochsTFR`` is given. Defaults to None.
%(tfr_times)s
mask : array-like | tuple | list of tuple | None
    Optional significance mask: a 2-D ``(n_freqs, n_times)`` boolean array or MNE cluster test result drawn as
    stepped outlines, or a 1-D boolean array or ``(start, stop)`` intervals in seconds drawn as a bar above the time
    axis.
alpha : float | None
    Significance threshold for MNE cluster test results passed to ``mask``. Defaults to 0.05.
vlim : tuple of float | None
    Explicit colour limits ``(vmin, vmax)``. If None (default), symmetric around zero (rounded up to 0.1) for power,
    or ``(0, vmax)`` (rounded up to 0.01) for ITC.
%(cmap)s
%(tfr_unit)s
%(time_unit)s
%(tfr_baseline)s
%(tfr_mode)s
%(tfr_measure)s
%(tfr_freqs)s
by : "electrode" | None
    If ``"electrode"``, draw one spectrogram per channel positioned inside a 2-D head outline. Defaults to None.
%(style)s
%(ax)s
%(cax)s
%(tfr_force)s
quantity : str | None
    Colour-bar label override that also keeps this colour scale apart from other panels in a composed figure. With
    ``baseline`` and ``mode="logratio"``, ``quantity="dB"`` converts ``log10(ratio)`` to decibels (``10 * log10``).
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.tfr.tfr_topomap : Time-frequency map linked to scalp topographies at chosen moments.
brainplot.tfr.waveform_tfr : ERP waveform stacked above a time-frequency spectrogram.
brainplot.tfr.psd : One-dimensional power spectral density curves.
mne.time_frequency.AverageTFR.plot : The MNE-Python method for plotting a TFR.

Notes
-----
Channels in ``info["bads"]`` are excluded unless named in ``picks``. ``bp.tfr.tfr`` does not compute wavelets or
short-time Fourier transforms; compute the TFR upstream in MNE, FieldTrip or EEGLAB.

%(parts_list)s

Examples
--------
Morlet power at PO8 from the ERP CORE N170 trials, baseline-corrected to decibels:

>>> import numpy as np
>>> import brainplot as bp
>>> trials, _ = bp.datasets.n170_trials()
>>> tfr = trials.compute_tfr("morlet", np.arange(6, 21, 2.0), n_cycles=3.0, average=True, verbose="ERROR")
>>> fig = bp.tfr.tfr(tfr, picks="PO8", baseline=(-0.2, 0.0), mode="logratio", unit="dB")
""",
    "tfr.tfr_topomap": """
Plot a time-frequency map linked to scalp topographies at selected time-frequency points or windows.

Draws the channel-averaged spectrogram below one or more scalp maps, with connecting lines linking each map to its
marked point (open ring) or window (dashed box) on the spectrogram. Passing a dict of conditions compares them on
shared time-frequency moments and colour scales.

Parameters
----------
data : mne.time_frequency.AverageTFR | mne.time_frequency.EpochsTFR | array-like | dict
    Multi-channel MNE TFR object, a 3-D ``(n_channels, n_freqs, n_times)`` real array (with ``times``, ``freqs`` and
    ``info``), or ``{condition: tfr}`` to compare conditions on shared moments and scales.
%(tfr_values)s
picks : str | int | slice | list | None
    Channels averaged for the time-frequency spectrogram. The scalp maps still show all good channels of the same
    physical type. If None (default), all good channels are averaged.
%(tfr_times)s
vlim : tuple of float | None
    Explicit colour limits ``(vmin, vmax)`` applied to both the spectrogram and the scalp maps (unless overridden in
    ``topomap_args``). If None (default), the spectrogram and scalp maps choose separate scales from their own data.
%(cmap)s
%(tfr_unit)s
%(time_unit)s
%(tfr_baseline)s
%(tfr_mode)s
%(tfr_measure)s
%(tfr_freqs)s
%(info)s
%(sensors)s
%(style)s
timefreqs : "auto" | sequence of tuple | None
    Sequence of ``(time, freq)`` points or ``(tmin, tmax, fmin, fmax)`` windows in seconds and Hz at which to draw
    scalp maps. If ``"auto"`` or None (default), selects up to two post-stimulus peak points at least a quarter of the
    time span or one octave apart.
%(title)s
topomap_args : dict | None
    Extra keyword arguments forwarded to the scalp-map renderer, such as ``{"vlim": (-2.0, 2.0)}``.
%(tfr_force)s
%(style_mode)s
%(size_mm)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.tfr.tfr : Single time-frequency map or per-electrode head grid.
brainplot.tfr.waveform_tfr : ERP waveform stacked above a time-frequency map.
brainplot.erp.butterfly_topomap : Butterfly ERP linked to scalp maps.
mne.time_frequency.AverageTFR.plot_joint : The MNE-Python function for the same layout.

Notes
-----
``tfr_topomap`` creates its own figure and does not accept ``ax``, ``subfig`` or ``cax``. Channels in
``info["bads"]`` are excluded.

%(parts_list)s

Examples
--------
Time-frequency map with scalp maps at two chosen time-frequency windows:

>>> import numpy as np
>>> import brainplot as bp
>>> trials, _ = bp.datasets.n170_trials()
>>> tfr = trials.compute_tfr("morlet", np.arange(6, 21, 2.0), n_cycles=3.0, average=True, verbose="ERROR")
>>> fig = bp.tfr.tfr_topomap(tfr, timefreqs=[(0.12, 0.20, 6.0, 10.0), (0.25, 0.40, 10.0, 14.0)],
...                          baseline=(-0.2, 0.0), mode="logratio", unit="dB")
""",
    "tfr.waveform_tfr": """
Plot an ERP waveform stacked above a time-frequency spectrogram on a shared time axis.

When ``tfr`` is a dict of conditions, draws one spectrogram per condition below the waveform panel. If the waveform
and spectrogram have different time spans, single-column stacks are cropped to their overlapping time range.

Parameters
----------
evoked : mne.Evoked | dict | pandas.DataFrame
    ERP data for the upper waveform panel, in any form accepted by :func:`brainplot.erp.waveform`. Passing
    ``(tfr, evoked)`` in reversed order raises ``TypeError``.
tfr : mne.time_frequency.AverageTFR | mne.time_frequency.EpochsTFR | dict
    Precomputed time-frequency object for the lower spectrogram panel, or ``{condition: tfr}`` for one spectrogram per
    condition.
picks : str | int | slice | list | None
    Channels shared by the waveform and spectrogram panels (averaged in the spectrogram with ``combine="mean"``).
    If ``"auto"`` (default), picks one representative midline channel.
%(mask_window)s
%(mask_title)s
%(tfr_unit)s
%(tfr_baseline)s
%(tfr_mode)s
%(colors)s
%(style)s
%(tfr_force)s
%(invert_y)s
%(cmap)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.waveform : Standalone ERP waveform plot.
brainplot.tfr.tfr : Standalone time-frequency spectrogram.
brainplot.tfr.tfr_topomap : Time-frequency map linked to scalp maps.

Notes
-----
%(parts_list)s

Examples
--------
Face ERP and Morlet power at PO8 on one time axis:

>>> import numpy as np
>>> import brainplot as bp
>>> trials, _ = bp.datasets.n170_trials()
>>> tfr = trials.compute_tfr("morlet", np.arange(6, 21, 2.0), n_cycles=3.0, average=True, verbose="ERROR")
>>> fig = bp.tfr.waveform_tfr(trials.average(), tfr, picks="PO8",
...                           baseline=(-0.2, 0.0), mode="logratio", unit="dB")
""",
    "tfr.psd": """
Plot one-dimensional power spectral density (PSD) curves.

Draws power or decibel spectra against frequency, with optional confidence bands, canonical frequency-band markers,
logarithmic frequency axis, spatial channel colouring, or a log-log 1/f aperiodic fit (``aperiodic=True``).

Parameters
----------
data : mne.time_frequency.Spectrum | mne.time_frequency.EpochsSpectrum | dict | array-like
    What to draw:

    - MNE ``Spectrum`` or ``EpochsSpectrum``: one curve (channel mean by default) or one curve per channel with
      ``combine=False`` or ``spatial_colors=True``.
    - ``{condition: Spectrum}``: one curve per condition.
    - ``{condition: (n_subjects, n_freqs)}`` (with ``freqs=``): mean per condition, with optional ``ci`` band.
    - 1-D frequency array in Hz (strictly increasing, non-negative) when ``psd_values`` is supplied.
psd_values : array-like | None
    Prepared PSD values of shape ``(n_freqs,)`` or ``(n_curves, n_freqs)`` when ``data`` is the frequency vector.
picks : str | int | slice | list | None
    Channels to select from MNE Spectrum objects. Channels in ``info["bads"]`` are excluded.
combine : "mean" | False | None
    For MNE Spectrum objects, ``"mean"`` averages selected channels and ``False`` keeps one curve per channel
    (needed for ``spatial_colors=True``). If None (default), averages channels unless ``spatial_colors=True``.
ci : bool | float | "se" | array-like | None
    Shaded uncertainty band around each curve: ``True`` (95%% CI), float in ``(0, 1)``, or ``"se"`` over epochs or
    participants, or a non-negative finite half-width array matching ``psd_values``. If None (default), no band.
unit : str | None
    Unit of the supplied values, such as ``"µV²/Hz"`` or ``"dB"``. Required for array input when ``db`` is None.
    MNE Spectrum objects supply their own.
db : bool | None
    If True, convert strictly positive power to decibels (``10 * log10``). If False, draw values as given. If None
    (default), MNE spectra and non-dB arrays are converted to decibels; raises ``ValueError`` if ``unit`` is in dB
    with all non-negative values or if ``db=True`` with negative values.
fmin : float | None
    Lower frequency display limit in Hz. Must be less than ``fmax`` with at least two frequency bins in range.
fmax : float | None
    Upper frequency display limit in Hz.
xscale : "linear" | "log"
    Frequency axis scale. ``"log"`` drops non-positive frequencies (such as 0 Hz DC). Defaults to ``"linear"``.
bands : bool | dict | sequence of tuple | None
    Mark canonical frequency bands above the curves: True marks Delta (1–4 Hz), Theta (4–8 Hz), Alpha (8–13 Hz),
    Beta (13–30 Hz) and Gamma (30–80 Hz), or pass ``{name: (fmin, fmax)}`` or ``[(name, fmin, fmax), ...]``.
%(info)s
%(colors)s
labels : str | sequence of str | None
    Curve names for the legend; length must match the number of curves.
%(style)s
spatial_colors : bool | None
    If True, colour each channel curve by its 3-D sensor position in ``info`` and add a head-outline legend inset.
    Cannot be combined with ``colors``. Defaults to False.
%(band_label)s
%(ax)s
aperiodic : bool | None
    If True, draw log-log power spectra with a dashed 1/f asymmetric least-squares fit and shaded oscillatory power
    above the fit; fit offsets and exponents are stored on ``ax._brainplot_stats``. Defaults to False.
fit_range : tuple of float | None
    Frequency range ``(fmin, fmax)`` in Hz used when ``aperiodic=True`` (at least five positive bins). Defaults to
    the full positive frequency range.
fits : dict | None
    Precomputed ``{name: (offset, exponent)}`` aperiodic fits (for example from specparam) drawn instead of the
    built-in fit when ``aperiodic=True``.
%(split)s
%(factors)s
%(within_cm)s
%(order)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.tfr.tfr : Time-frequency power and ITC maps.
brainplot.topo.topomap : Scalp topographies of band power.
mne.time_frequency.Spectrum.plot : The MNE-Python method for plotting a spectrum.

Notes
-----
With ``aperiodic=True``, the built-in fit is an asymmetric least-squares line in log-log space without a knee or
explicit peak model; compute fits upstream with specparam and pass ``fits`` when those matter.

%(parts_list)s

%(ref_cousineau_morey)s

Examples
--------
Power spectrum of the ERP CORE N170 trials with canonical frequency bands and 95%% confidence interval:

>>> import brainplot as bp
>>> trials, _ = bp.datasets.n170_trials()
>>> spec = trials.compute_psd(fmin=1.0, fmax=20.0, verbose="ERROR")
>>> fig = bp.tfr.psd(spec, picks=["PO7", "PO8"], ci=0.95, bands=True)
""",
    "stats.topomap_waveform": """
Plot one peak difference topomap and one condition ERP panel per significant cluster.

Draws the ``waves`` layout for a spatio-temporal cluster-permutation result: each significant cluster (ordered by p
value, then start time) gets a scalp map of ``condition_a - condition_b`` in microvolts averaged over ±25 ms around
the cluster peak (time of largest summed ``|t|``, clipped to the cluster span), beside grand-average condition ERPs
with grey shading over the cluster's time span. Black dots on the scalp map mark the electrodes averaged in the
waveform.

Parameters
----------
result : tuple
    MNE 4-tuple ``(t_obs, clusters, p_values, h0)`` from a spatio-temporal cluster permutation test. Raises
    ``ValueError`` if no cluster has ``p < alpha``.
picks : "auto" | str | list of str | dict | None
    Electrodes averaged in the waveform panel(s), or ``{cluster_number: channels}`` using 1-based cluster numbers.
    If ``"auto"`` (default), selects up to six electrodes in each cluster with the largest summed ``|t|``.
times : array-like of float | None
    Sample times in seconds for the tested window when the cluster test ran on a subset of the epoch. If None
    (default), uses the full epoch time grid of the conditions.
ci : bool | float | "se" | None
    Shaded uncertainty band around each condition waveform across participants: True (95%% CI), float in ``(0, 1)``,
    or ``"se"``. Requires at least two :class:`mne.Evoked` objects per condition. If None (default), no band.
alpha : float
    Significance threshold in ``(0, 1]`` for selecting clusters to display. Defaults to 0.05.
vlim : tuple of float | None
    Shared colour limits ``(vmin, vmax)`` in microvolts for all cluster scalp maps. If None (default), symmetric
    rounded limits covering all shown maps.
%(cmap)s
%(style)s
clusters : sequence of int | None
    1-based cluster numbers (1 to 6) to draw. If None (default), draws the first 6 significant clusters.
%(invert_y)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.raster_topomap : Channel-by-time raster with mean-statistic scalp maps.
brainplot.stats.topomap : Sequence of statistic scalp maps over time windows.
brainplot.stats.raster : Channel-by-time statistic raster alone.

Notes
-----
Pass the two compared conditions as the second positional argument or keyword ``conditions={name_a: evokeds_a,
name_b: evokeds_b}``, where each value is an :class:`mne.Evoked` or list of per-participant :class:`mne.Evoked`
objects. Channels marked in ``info["bads"]`` are dropped from both the cluster mask and the conditions.

A cluster-based permutation test establishes a difference for the cluster as a whole; the plotted times and
electrodes are descriptive [1]_.

%(parts_list)s

%(ref_sassenhagen)s

Examples
--------
Cluster-permutation test of Face versus Car across the 39 ERP CORE N170 participants:

>>> import mne
>>> import numpy as np
>>> import brainplot as bp
>>> table = bp.datasets.n170()
>>> faces = list(table[table["condition"] == "Face"]["evoked"])
>>> cars = list(table[table["condition"] == "Car"]["evoked"])
>>> diff = np.stack([(f.data - c.data).T for f, c in zip(faces, cars)])
>>> res = mne.stats.permutation_cluster_1samp_test(diff, n_permutations=60, seed=0, verbose="ERROR")
>>> fig = bp.stats.topomap_waveform(res, {"Face": faces, "Car": cars}, clusters=[1, 2], ci=0.95)
Chosen for you: picks=...
""",
    "stats.raster_topomap": """
Plot a channel-by-time statistic raster together with scalp maps of its mean statistic.

For a single 2-D statistic array, draws a raster on the left and one mean-statistic scalp map on the right. For a
mapping ``{title: result}`` of 1 to 3 contrasts (each a 2-D array or an MNE cluster 4-tuple), draws the ``columns``
layout: Left, Midline and Right hemisphere rasters (anterior to posterior) above rows of scalp maps across 8 equal
time bins (or ``windows``), with dots marking electrodes significant in at least half of each bin's samples.

Parameters
----------
stat_data : array-like | dict
    Either a 2-D statistic matrix of shape ``(n_channels, n_times)`` or ``(n_times, n_channels)``, or a mapping of 1
    to 3 named contrasts ``{title: array_or_mne_4tuple}``.
%(times_sec)s
windows : "auto" | tuple of float | sequence of tuple | None
    Time window(s) ``(tmin, tmax)`` (or ``(tmin, tmax, label)`` in multi-contrast mode) in seconds for the scalp
    maps. In single-contrast mode, ``"auto"`` (default) uses the span of significant samples, or ±25 ms around peak
    spatial standard deviation. In multi-contrast mode, ``"auto"`` or None divides ``times`` into 8 equal bins.
%(mask_window)s
mask : array-like | tuple | dict | None
    Significance mask: a boolean array matching ``stat_data``, an MNE cluster result, or ``{title: mask}`` for a
    mapping of plain arrays.
%(behavior_alpha)s
vlim : tuple of float | None
    Shared colour limits ``(vmin, vmax)`` for both rasters and scalp maps. If None (default), computed from the
    data (symmetric for ``statistic="t"``, non-negative for ``statistic="F"``).
%(cmap)s
%(info)s
%(cluster_ch_names)s
%(style)s
%(cluster_statistic)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.raster : Channel-by-time statistic raster alone.
brainplot.stats.topomap : Sequence of statistic scalp maps over time windows.
brainplot.stats.topomap_waveform : Per-cluster peak difference topomap and condition waveforms.

Notes
-----
Channels in ``info["bads"]`` are dropped before plotting. In multi-contrast mode, ``mask_window`` is not drawn.

%(parts_list)s

%(ref_sassenhagen)s

Examples
--------
Single-contrast raster and scalp map from an ERP CORE N170 cluster test:

>>> import mne
>>> import numpy as np
>>> import brainplot as bp
>>> table = bp.datasets.n170()
>>> faces = list(table[table["condition"] == "Face"]["evoked"])
>>> cars = list(table[table["condition"] == "Car"]["evoked"])
>>> diff = np.stack([(f.data - c.data).T for f, c in zip(faces, cars)])
>>> res = mne.stats.permutation_cluster_1samp_test(diff, n_permutations=60, seed=0, verbose="ERROR")
>>> fig = bp.stats.raster_topomap(res[0], times=faces[0].times, info=faces[0].info, mask=res, windows=(0.11, 0.15))
""",
    "stats.raster": """
Plot a channel-by-time statistic matrix as a raster with optional significance outlines.

Each cell shows the statistic at one channel and time sample. Significant cells are outlined along cell edges
(``display="full"``) or shown alone with non-significant cells left white (``display="masked"``).

Parameters
----------
data : array-like | tuple | dict | list of mne.Evoked
    What to draw:

    - 2-D statistic matrix of shape ``(n_channels, n_times)`` or MNE ``(n_times, n_channels)`` (auto-transposed when
      ``n_times != n_channels`` and ``info`` or ``ch_names`` matches).
    - MNE cluster 4-tuple ``(t_obs, clusters, p_values, h0)``: draws ``t_obs`` and outlines clusters with
      ``p < alpha``.
    - 3-D ``(n_subjects, n_channels, n_times)`` array or list of :class:`mne.Evoked`: runs a one-sample t test
      against zero across subjects.
    - 2-key dict or 2-tuple of 3-D arrays or :class:`mne.Evoked` lists: runs a paired t test across subjects.
times : array-like of float | None
    Strictly increasing, equally spaced sample times in seconds (at least two). Supplied automatically by
    :class:`mne.Evoked` inputs.
%(mask_window)s
mask : array-like | tuple | None
    Boolean mask matching ``data``, or an MNE cluster test output ``(clusters, p_values)`` or
    ``(t_obs, clusters, p_values, h0)`` filtered at ``p < alpha``.
alpha : float | None
    Significance threshold for ``mask`` cluster results and for ``stat_method`` tests. Defaults to 0.05.
vlim : tuple of float | None
    Explicit colour limits ``(vmin, vmax)``. If None (default), rounded up to 0.1 from displayed values (symmetric
    for ``statistic="t"``, starting at 0 for ``statistic="F"``).
%(cmap)s
%(time_unit)s
%(info)s
%(cluster_ch_names)s
%(style)s
display : "full" | "masked"
    ``"full"`` (default) colours every cell and outlines significant cells; ``"masked"`` colours only significant
    cells and requires ``mask``.
%(cluster_statistic)s
%(ax)s
%(cax)s
%(cluster_stat_method)s
quantity : str | None
    Colour-bar label when the cells are not a ``t`` or ``F`` statistic, for example ``"µV"``.
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.raster_topomap : Raster paired with mean-statistic scalp maps.
brainplot.stats.topomap : Sequence of statistic scalp maps over time windows.
brainplot.stats.heatmap : General labelled 2-D matrix heatmap.

Notes
-----
Channels in ``info["bads"]`` are dropped when ``info`` is supplied. When ``n_channels == n_times``,
``(n_channels, n_times)`` orientation is assumed.

%(parts_list)s

Examples
--------
Paired t-statistic raster of Face versus Car across the 39 ERP CORE N170 participants:

>>> import brainplot as bp
>>> table = bp.datasets.n170()
>>> faces = list(table[table["condition"] == "Face"]["evoked"])
>>> cars = list(table[table["condition"] == "Car"]["evoked"])
>>> fig = bp.stats.raster({"Face": faces, "Car": cars}, stat_method="fdr")
""",
    "stats.topomap": """
Plot a sequence of statistic scalp maps across time windows with significant electrodes marked.

Averages the channel-by-time statistic inside each time window and marks electrodes that are significant at any
sample in that window. Optionally adds a cluster-averaged waveform panel below the maps.

Parameters
----------
values : array-like | tuple | dict | list of mne.Evoked
    2-D statistic matrix ``(n_channels, n_times)`` or ``(n_times, n_channels)``, an MNE cluster 4-tuple
    ``(t_obs, clusters, p_values, h0)``, a 3-D subject array or :class:`mne.Evoked` list (one-sample t test vs 0),
    or a 2-key dict / 2-tuple of them (paired t test).
%(cluster_stat_method)s
alpha : float | None
    Significance threshold for ``mask`` cluster results, ``cluster_ids``, ``prob``, and mass-univariate tests.
    Defaults to 0.05.
info : mne.Info | None
    Sensor metadata with montage positions (at least two channels). Required unless supplied by :class:`mne.Evoked`
    inputs.
times : array-like of float | None
    Strictly increasing 1-D sample times in seconds. Required unless supplied by :class:`mne.Evoked` inputs.
ch_names : sequence of str | None
    Channel names along the channel axis of ``values``. When given in a different order than ``info``, rows are
    matched to ``info`` by name.
mask : array-like | tuple | None
    Boolean significance mask following the orientation of ``values``, or an MNE cluster test result. When omitted,
    electrodes belonging to clusters with ``p < alpha`` in ``cluster_ids`` (or cells with ``prob < alpha``) are
    marked.
%(cluster_statistic)s
windows : tuple of float | sequence of tuple | None
    Explicit ``(tmin, tmax)`` averaging window(s) in seconds. If None (default), chooses up to ``n_maps`` windows
    covering significant segments, or evenly spaced windows when no significant cells exist.
n_maps : int
    Maximum number of automatic time windows when ``windows`` is None. Defaults to 4.
vlim : tuple of float | None
    Explicit colour limits ``(vmin, vmax)``. If None (default), symmetric around zero for ``"t"`` and ``(0, vmax)``
    for ``"F"``.
%(cmap)s
%(sensors)s
mask_params : dict | None
    Matplotlib marker properties for significant electrodes (merged on top of the default marker style).
show_waveform : bool
    If True, draw a cluster-averaged waveform panel beneath the scalp-map row. Cannot be combined with ``ax``.
    Defaults to False.
conditions : dict | None
    Optional ``{name: array}`` condition traces of shape ``(n_channels, n_times)`` averaged over significant cluster
    channels when ``show_waveform=True``.
prob : array-like | None
    Per-cell p-value array following the orientation of ``values``. Used to mark significant cells when ``mask`` is
    None and to label windows with their minimum p value.
cluster_ids : array-like | None
    Integer cluster-ID array following the orientation of ``values`` (positive integers index ``posclusters``,
    negative integers index ``negclusters``, 0 is outside any cluster). Used to mark clusters with ``p < alpha``
    when ``mask`` is None and to identify which cluster a window belongs to.
posclusters : sequence of dict | None
    FieldTrip-style positive cluster summaries, each with a ``"prob"`` key.
negclusters : sequence of dict | None
    FieldTrip-style negative cluster summaries, each with a ``"prob"`` key.
clusters : sequence | None
    Accepted for compatibility with external cluster outputs; not used to select electrodes or window labels.
%(subfig)s
%(ax)s
%(cax)s
%(style)s
%(title)s
%(caption)s
%(save)s
%(size_mm)s

%(returns)s

See Also
--------
brainplot.stats.raster : Channel-by-time statistic raster.
brainplot.stats.raster_topomap : Raster paired with mean-statistic scalp maps.
brainplot.stats.topomap_waveform : Per-cluster peak difference topomap and condition waveforms.

Notes
-----
Channels in ``info["bads"]`` are dropped before drawing. A window is labelled with a p value only when it can be
told which cluster it belongs to (through ``cluster_ids`` with ``posclusters``/``negclusters``, or per-cell
``prob``). When a statistical test or mask was supplied and no cells are significant, an italic note is printed
below the maps.

%(ref_sassenhagen)s

Examples
--------
Scalp maps of the paired Face minus Car t statistic across the 39 ERP CORE N170 participants:

>>> import brainplot as bp
>>> table = bp.datasets.n170()
>>> faces = list(table[table["condition"] == "Face"]["evoked"])
>>> cars = list(table[table["condition"] == "Car"]["evoked"])
>>> fig = bp.stats.topomap({"Face": faces, "Car": cars}, windows=[(0.11, 0.15), (0.18, 0.24)])
""",
    "stats.timecourse": """
Plot one or more quantities over time with optional confidence bands and significance bars.

Draws one curve per series (for example a difference wave, band power, global field power or map dissimilarity).
For 2-D ``(n_subjects, n_times)`` inputs, plots the mean across rows and optionally shades an uncertainty band.

Parameters
----------
data : array-like | dict
    1-D ``(n_times,)`` curve, 2-D ``(n_subjects, n_times)`` subject matrix, or ``{name: array}`` mapping.
times : array-like of float | None
    Strictly increasing 1-D sample times in seconds (or arbitrary ordered values when ``time_unit=None``). Required.
%(mask_window)s
%(mask_title)s
ci : bool | float | "se" | None
    Shaded band around the mean of 2-D ``(n_subjects, n_times)`` data (at least two subjects): True gives a 95%% CI,
    a float in ``(0, 1)`` sets the confidence level, ``"se"`` shows one standard error. If None (default), no band.
mask : array-like | list of tuple | tuple | dict | None
    Significant samples drawn as horizontal bar(s) below the curves: a 1-D boolean array, ``(start, stop)``
    intervals, an MNE cluster result, or ``{name: mask}`` with one bar per named series.
%(behavior_alpha)s
time_unit : "ms" | "s" | None
    Unit shown on the time axis (``"ms"`` default, or ``"s"``). Pass None to draw ``times`` as plain numbers (for
    example percentiles or blocks) and name the axis with ``xlabel``.
baseline : float | None
    Horizontal reference line in y-axis units. Defaults to ``0.0``; None omits it. When all data lie at or above
    ``baseline``, the y axis starts at ``baseline``.
%(colors)s
%(style)s
%(linestyles)s
ylabel : str | None
    Label of the y axis. Defaults to ``"Value"``.
%(band_label)s
%(ax)s
%(split)s
%(factors)s
%(within_cm)s
%(order)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.waveform : ERP waveforms with MNE Evoked and table support.
brainplot.erp.difference : ERP difference waves.
brainplot.stats.sweep : Score curves over an ordered parameter or model predictions.

Notes
-----
%(parts_list)s

%(ref_cousineau_morey)s

Examples
--------
TANOVA global map dissimilarity over time from the ERP CORE N170 microstate dataset:

>>> import brainplot as bp
>>> tanova = bp.datasets.n170_microstates()["tanova"]
>>> fig = bp.stats.timecourse(
...     {"Face vs Car": tanova["face_car"], "Scrambled": tanova["scrambled"]},
...     times=tanova["times"],
...     mask={"Face vs Car": tanova["face_car_p"] < 0.05, "Scrambled": tanova["scrambled_p"] < 0.05},
...     ylabel="Global map dissimilarity",
... )
""",
    "stats.scatter": """
Plot paired observations as a scatter plot with a linear fit and 95%% confidence band.

Draws one dot per finite ``(x, y)`` pair, an ordinary least-squares regression line, and (for at least three
points) a shaded 95%% confidence band of the fitted mean.

Parameters
----------
data : pandas.DataFrame | dict | array-like
    Table or mapping with at least two numeric columns. Rows with non-finite ``x`` or ``y`` are dropped with a
    reminder.
ci : bool | float | "se" | array-like | None
    Accepted from the shared statistical summary signature; has no effect on scatter plots (the regression band is
    always a 95%% CI of the fitted mean).
colors : list of color | dict | None
    One colour per level of ``hue`` (or a single colour when ``hue`` is None), in order or as ``{level: color}``.
labels : sequence of str | None
    Accepted from the shared signature for :func:`brainplot.stats.forest`; passing a non-None value raises
    ``ValueError``.
%(style)s
x : str | None
    Numeric column for the horizontal axis. If None (default), uses the first numeric column.
y : str | None
    Numeric column for the vertical axis. If None (default), uses the second numeric column.
hue : str | None
    Optional grouping column colouring the dots; one shared regression line is fitted across all points.
reference : float | None
    Accepted from the shared signature for :func:`brainplot.stats.forest`; has no effect on scatter plots.
%(ax)s
%(stats_annotate)s
%(stats_nonparametric)s
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.forest : Effect sizes with horizontal confidence intervals.
brainplot.stats.sweep : Curves over an ordered parameter or model predictions.
brainplot.behavior.points : Observations grouped by categorical conditions.

Notes
-----
%(parts_list)s

Examples
--------
Relation between Face and Car mean response times across the 39 ERP CORE participants:

>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times().pivot(index="subject", columns="condition", values="response_time")
>>> fig = bp.stats.scatter(rt, x="Face/Intact", y="Car/Intact", annotate_stats=True)
""",
    "stats.forest": """
Plot effect sizes with horizontal confidence intervals as a forest plot.

Draws one dot per effect (ordered from top to bottom as given), horizontal error bars for its interval, and an
optional vertical dashed reference line.

Parameters
----------
data : pandas.DataFrame | dict | array-like
    Effect sizes as a 1-D finite array, or a DataFrame / dict containing a numeric effect column (``effect``,
    ``estimate``, ``emmean``, ``predicted`` or ``fit``). Intervals are read from ``ci`` (half-width) or paired bound
    columns (``ci_low``/``ci_high``, ``conf.low``/``conf.high``, ``lower.CL``/``upper.CL``,
    ``asymp.LCL``/``asymp.UCL``, ``lwr``/``upr``); row names are read from ``label``, ``labels`` or ``term``.
ci : array-like | None
    Interval half-width per effect (1-D) or ``(lower_err, upper_err)`` (2-row array), overriding any interval columns
    in ``data``. If None (default) and ``data`` has no interval columns, draws dots without error bars.
colors : list of color | dict | None
    Refused for forest plots (raises ``ValueError``); every effect shares one colour, changed with
    ``estimate_color=`` or ``parts={"estimate": {"color": ...}}``.
labels : sequence of str | None
    Row labels, one per effect. Overrides label columns in ``data`` and prevents automatic omission of intercept
    rows.
%(style)s
x : str | None
    Accepted from the shared statistical summary signature; has no effect on forest plots.
y : str | None
    Accepted from the shared statistical summary signature; has no effect on forest plots.
hue : str | None
    Accepted from the shared statistical summary signature; has no effect on forest plots.
reference : float | None
    Position of the vertical dashed reference line. Defaults to ``0.0``; pass None to omit it.
%(ax)s
annotate_stats : bool | None
    Accepted from the shared statistical summary signature; has no effect on forest plots.
nonparametric : bool | None
    Accepted from the shared statistical summary signature; has no effect on forest plots.
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.scatter : Paired scatter plot with regression line.
brainplot.stats.sweep : Model predictions and parameter sweeps.
brainplot.stats.heatmap : Labelled 2-D table of effects.

Notes
-----
Rows labelled ``"(Intercept)"`` or ``"intercept"`` are omitted automatically unless explicit ``labels`` are passed.

%(parts_list)s

Examples
--------
Mean response-time differences across the 39 ERP CORE N170 participants:

>>> import pandas as pd
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times().pivot(index="subject", columns="condition", values="response_time")
>>> d = pd.DataFrame({
...     "Face - Car (Intact)": rt["Face/Intact"] - rt["Car/Intact"],
...     "Face - Scrambled": rt["Face/Intact"] - rt["Face/Scrambled"],
...     "Car - Scrambled": rt["Car/Intact"] - rt["Car/Scrambled"],
... })
>>> df = pd.DataFrame({"label": d.columns, "estimate": d.mean().to_numpy(), "ci": 1.96 * d.sem().to_numpy()})
>>> fig = bp.stats.forest(df, xlabel="Response time difference (ms)")
""",
    "stats.heatmap": """
Plot a rectangular table of values as coloured cells with optional numeric annotations and significance frames.

Signed tables use a symmetric diverging colour scale; non-negative tables use a sequential scale starting at zero.
Cells marked True in ``mask`` receive a dark rectangular border.

Parameters
----------
data : array-like | pandas.DataFrame
    Non-empty 2-D numeric matrix or DataFrame. A DataFrame's index and columns supply default row and column labels.
mask : array-like | tuple | None
    Boolean array matching ``data`` or an MNE cluster test result; significant cells are framed in ink.
%(behavior_alpha)s
vlim : tuple of float | None
    Explicit colour limits ``(vmin, vmax)``. If None (default), symmetric ``(-peak, peak)`` for signed tables and
    ``(0, peak)`` for non-negative tables.
%(cmap)s
%(style)s
row_labels : sequence of str | None
    Labels for the rows. Defaults to DataFrame index or 1-based integers.
col_labels : sequence of str | None
    Labels for the columns. Defaults to DataFrame columns or 1-based integers.
annotate : bool | None
    Write each cell's formatted value inside the cell. If None (default), annotates automatically when the text fits
    inside the cells; when annotated on its own figure, the colour bar is omitted because the numbers carry the
    values.
fmt : str
    Python format specification for annotated cell values. Defaults to ``".2f"``.
square : bool
    If True, draw square cells (``aspect="equal"``). Defaults to False.
%(ax)s
quantity : str | None
    Colour-bar label when a colour bar is drawn. Defaults to ``"Effect"``.
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.raster : Channel-by-time statistic raster.
brainplot.stats.connectivity : Square connectivity matrix with thresholding.
brainplot.decoding.confusion : Row-normalised classification confusion matrix.

Notes
-----
%(parts_list)s

Examples
--------
4-class N170 confusion matrix from ERP CORE decoding scores:

>>> import brainplot as bp
>>> dec = bp.datasets.n170_decoding()
>>> fig = bp.stats.heatmap(dec["confusion"], row_labels=dec["labels"], col_labels=dec["labels"],
...                        square=True, quantity="Proportion")
""",
    "stats.sweep": """
Plot score curves over an ordered parameter or model predictions with confidence intervals.

Supports two input forms:

- Arrays or ``{series: array}`` of 1-D ``(n_x,)`` or 2-D ``(n_repeats, n_x)`` scores over ``x``: draws connected
  dots per series and an optional spread band via ``ci``.
- A :class:`pandas.DataFrame` of model predictions (e.g. from ``emmeans``, ``ggeffects`` or ``statsmodels``):
  continuous ``x`` draws a line and shaded band; categorical ``x`` draws dots and error bars, with optional raw
  observations (``raw``) and significance brackets (``p_values``).

Parameters
----------
data : dict | array-like | pandas.DataFrame
    Score array(s) over ``x``, or a DataFrame with a prediction column (``predicted``, ``emmean``, ``fit``,
    ``estimate``, ``mean``, ``y``, ``prob`` or ``response``) and optional interval columns (``conf.low``/``conf.high``,
    ``lower.CL``/``upper.CL``, ``asymp.LCL``/``asymp.UCL``, ``lwr``/``upr``, ``ci_low``/``ci_high``,
    ``lower``/``upper``).
ci : bool | float | "se" | "sd" | "iqr" | dict | None
    For 2-D ``(n_repeats, n_x)`` arrays or mappings, shades a band over repeats: ``"sd"``, ``"iqr"``, ``"se"``,
    True (95%% CI), float in ``(0, 1)``, or ``{name: (lower, upper)}``. Ignored for DataFrame prediction tables,
    which read intervals from their columns.
%(colors)s
%(style)s
x : array-like | str | None
    Ordered numeric x values (required for array/mapping input), or the x column name of a prediction DataFrame
    (inferred if omitted).
y : str | None
    Prediction column name in a DataFrame; inferred from standard column names if None (default).
hue : str | False | None
    Grouping column for coloured series in a prediction DataFrame; ``False`` disables automatic grouping.
order : sequence of str | None
    Display order of categorical ``x`` levels in a prediction DataFrame (forces categorical mode).
hue_order : sequence of str | None
    Display order of ``hue`` levels in a prediction DataFrame.
raw : pandas.DataFrame | None
    Raw observation table overlaid as pale dots underneath model predictions.
raw_y : str | None
    Numeric value column in ``raw`` if it differs from ``y``.
%(p_values_stars)s
threshold : float | None
    Draw a horizontal dashed reference line at this y value. If None (default), no line.
%(xlabel)s
%(ylabel)s
%(ax)s
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.timecourse : Curves over time with significance bars.
brainplot.stats.forest : Effect sizes with horizontal confidence intervals.
brainplot.behavior.interaction : Empirical means across two crossed factors.

Notes
-----
For array or mapping inputs, the renderer also accepts ``mark=x_value`` (or ``{name: x_value}``) to ring a chosen
value of ``x``.

%(parts_list)s

Examples
--------
Cross-subject N170 decoding accuracy across time with 95%% confidence bands and chance level:

>>> import brainplot as bp
>>> dec = bp.datasets.n170_decoding()
>>> fig = bp.stats.sweep(
...     {"Face vs Car": dec["face_car"], "Scrambled": dec["scrambled"]},
...     x=dec["times"] * 1000,
...     ci=0.95,
...     threshold=0.5,
...     xlabel="Time (ms)",
...     ylabel="ROC AUC",
... )
""",
    "stats.null": """
Plot a permutation null distribution with its significance cut-off and observed statistic(s).

Draws a histogram of the null values, shades bars in the rejection tail darker, marks the ``alpha`` quantile with a
dashed vertical line, and draws solid vertical line(s) for ``observed`` labelled with their empirical permutation p
value (floored at ``1 / n_permutations``).

Parameters
----------
data : array-like
    At least 20 finite values of the null statistic from permutations.
alpha : float
    Significance level determining the dashed cut-off line and shaded rejection tail. Defaults to 0.05.
%(style)s
observed : float | sequence of float
    Observed statistic value(s) to compare against ``data``. Required; must be finite.
bins : int
    Number of equal-width histogram bins. Defaults to 40.
tail : 0 | 1 | -1
    Test sidedness, matching MNE: ``0`` (default, two-sided) compares absolute values, ``1`` tests the upper tail,
    and ``-1`` tests the lower tail.
xlabel : str | None
    Name of the statistic on the x axis. If None (default), writes ``"Statistic under permutation"`` (or
    ``"Absolute statistic under permutation"`` when negative values are folded by ``tail=0``).
%(ax)s
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.raster : Channel-by-time cluster statistic raster.
brainplot.stats.topomap : Sequence of statistic scalp maps.
brainplot.behavior.histogram : General observation histogram.

Notes
-----
%(parts_list)s

Examples
--------
Cluster-mass null distribution from an ERP CORE N170 permutation test:

>>> import mne
>>> import numpy as np
>>> import brainplot as bp
>>> table = bp.datasets.n170()
>>> faces = list(table[table["condition"] == "Face"]["evoked"])
>>> cars = list(table[table["condition"] == "Car"]["evoked"])
>>> diff = np.stack([(f.data - c.data).T for f, c in zip(faces, cars)])
>>> t_obs, clusters, pvals, h0 = mne.stats.permutation_cluster_1samp_test(
...     diff, n_permutations=60, seed=0, verbose="ERROR")
>>> obs = float(max(abs(t_obs[c].sum()) for c in clusters))
>>> fig = bp.stats.null(h0, observed=obs, xlabel="Cluster mass")
""",
    "stats.connectivity": """
Plot a square functional connectivity matrix as a colour-coded heatmap.

Displays every node pair on a square grid with a colour bar. Connections weaker than ``threshold`` in absolute value
are masked out.

Parameters
----------
%(conn_data)s
%(conn_vlim)s
%(conn_cmap)s
%(conn_labels)s
%(style)s
%(conn_threshold)s
top_k : int | None
    Option of :func:`brainplot.stats.connectogram`; has no effect on matrix plots.
n_lines : int | None
    Option of :func:`brainplot.stats.connectogram`; has no effect on matrix plots.
bundling : float
    Option of :func:`brainplot.stats.connectogram`; has no effect on matrix plots. Defaults to 0.7.
node_groups : dict | sequence | None
    Option of :func:`brainplot.stats.connectogram`; has no effect on matrix plots.
node_colors : sequence | dict | None
    Option of :func:`brainplot.stats.connectogram`; has no effect on matrix plots.
node_angles : array-like of float | None
    Option of :func:`brainplot.stats.connectogram`; has no effect on matrix plots.
symmetrize : bool
    Option of :func:`brainplot.stats.connectogram`; has no effect on matrix plots. Defaults to False.
%(ax)s
%(cax)s
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.connectogram : Circular node-and-edge layout of the same matrix.
brainplot.stats.network : Strongest sensor-space connections drawn on a 2-D head outline.
brainplot.stats.heatmap : Rectangular labelled table of effects.

Notes
-----
``brainplot`` draws precomputed connectivity matrices only; compute coherence, PLV, wPLI or correlations upstream.

%(parts_list)s

Examples
--------
Channel correlation matrix of the ERP CORE N170 Face grand average:

>>> import numpy as np
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()["Face"]
>>> corr = np.corrcoef(ev.data)
>>> fig = bp.stats.connectivity(corr, labels=ev.ch_names, vlim=(-1, 1))
""",
    "stats.connectogram": """
Plot a symmetric connectivity matrix as a circular connectogram.

Places nodes around a circle with upright radial labels and draws connections as quadratic Bézier curves pulled
toward the centre. Edge colour, width and opacity scale with absolute weight, with the strongest edges drawn on top.

Parameters
----------
%(conn_data)s
%(conn_vlim)s
%(conn_cmap)s
%(conn_labels)s
%(style)s
%(conn_threshold)s
top_k : int | None
    Draw at most this many strongest edges by absolute weight (after applying ``threshold``). If None (default),
    draw all surviving edges.
n_lines : int | None
    MNE-Connectivity alias for ``top_k``. Raises ``ValueError`` if both are given with different values.
bundling : float
    Quadratic Bézier pull toward the circle centre, in ``[0, 1]``. Defaults to 0.7.
node_groups : dict | sequence | None
    Assign every node to a group, either as ``{group_name: [indices_or_labels]}`` or a per-node sequence of length
    ``n_nodes``. Inserts angular gaps between groups and colours nodes by group.
node_colors : sequence | dict | None
    Explicit per-node colour list of length ``n_nodes``, or a dict keyed by node label (or by group name when
    ``node_groups`` is given).
node_angles : array-like of float | None
    Explicit node angles in radians of length ``n_nodes``.
symmetrize : bool
    If True, symmetrise an asymmetric matrix as ``0.5 * (data + data.T)``. If False (default), asymmetric matrices
    raise ``ValueError``.
%(ax)s
%(cax)s
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.connectivity : Square heatmap of the same matrix.
brainplot.stats.network : Strongest sensor-space connections drawn on a 2-D head outline.

Notes
-----
%(parts_list)s

Examples
--------
Top 25 channel correlations of the ERP CORE N170 Face grand average:

>>> import numpy as np
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()["Face"]
>>> corr = np.corrcoef(ev.data)
>>> fig = bp.stats.connectogram(corr, labels=ev.ch_names, top_k=25, vlim=(-1, 1))
""",
    "stats.network": """
Plot sensor-space connections on a 2-D head outline.

Draws edges of a symmetric channel-by-channel matrix as lines between projected electrode positions. Line colour
and width scale with edge weight; connected electrode dots grow in area with the summed absolute weight of their
drawn edges, while unconnected electrodes appear as small grey dots.

Parameters
----------
matrix : array-like | pandas.DataFrame
    Symmetric ``(n_channels, n_channels)`` connectivity matrix ordered as ``info["ch_names"]`` (a DataFrame with
    matching channel names is reordered to ``info`` automatically). Asymmetric matrices raise ``ValueError``.
info : mne.Info
    Sensor metadata with channel names and montage positions matching ``matrix``.
%(conn_vlim)s
%(conn_cmap)s
%(style)s
n_edges : int | None
    Draw only the ``n_edges`` strongest edges by absolute weight (after applying ``edge_mask``). If None (default),
    draw all finite edges.
edge_mask : array-like of bool | None
    Boolean matrix matching ``matrix`` selecting which edges to draw (symmetrised as ``edge_mask | edge_mask.T``).
%(ax)s
quantity : str | None
    Colour-bar label. Defaults to ``"Connectivity"``.
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.stats.connectivity : Square connectivity matrix heatmap.
brainplot.stats.connectogram : Circular connectogram layout.

Notes
-----
%(parts_list)s

Examples
--------
Strongest 20 channel correlations of the ERP CORE N170 Face grand average on the scalp:

>>> import numpy as np
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()["Face"]
>>> corr = np.corrcoef(ev.data)
>>> fig = bp.stats.network(corr, ev.info, n_edges=20, vlim=(-1, 1), quantity="Correlation (r)")
""",
}
