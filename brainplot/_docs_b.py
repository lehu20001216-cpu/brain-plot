"""Help texts of the microstate, source, ICA, eye-movement and decoding figures, in the numpydoc standard."""

from __future__ import annotations

SHARED: dict[str, str] = {
    "cax": """
cax : matplotlib.axes.Axes | None
    Axes for the colour bar, in the same figure as ``ax``. If None (default), a colour bar is placed automatically.""",
    "cmap": """
cmap : str | matplotlib.colors.Colormap | None
    Colormap for the figure. If None (default), the active style or figure default is used.""",
    "vlim": """
vlim : tuple of float | None
    Lower and upper limits ``(vmin, vmax)`` of the colour scale. If None (default), computed from the data.""",
    "xlim": """
xlim : tuple of float | None
    Lower and upper end of the x axis. For time axes, values are in seconds. If None (default), what the data need.""",
    "times_sec": """
times : array-like of float | None
    Strictly increasing sample times in seconds. Required for array inputs; MNE objects bring their own.""",
    "state_order": """
state_order : sequence of str | None
    Order of the microstate labels. If None (default), inferred from the non-null states in the data.""",
    "grayscale": """
grayscale : bool
    If True, add hatch patterns to state blocks for grayscale printing (unless ``hatch`` is set). Defaults to False.""",
    "hatch": """
hatch : bool | None
    If True, overlay hatch patterns on state blocks; if False, draw solid fills. If None (default), follows
    ``grayscale`` and the active style's accessibility setting.""",
    "mask_window": """
mask_window : tuple of float | list of tuple | None
    Time window ``(start, stop)`` to shade, in seconds, or a list of them.""",
    "mask_title": """
mask_title : str | list of str | None
    Name drawn above each shaded window, such as ``"N170"``.""",
    "band_label": """
band_label : str | None
    Description of the error band for the caption, such as ``"95%% CI, within subjects"``.""",
    "within_cm": """
within : bool | str | list of str | None
    Remove between-participant differences from the ``ci`` band (Cousineau–Morey [1]_ [2]_). True when every factor
    varies within participants, or the names of the factors that do. Defaults to None.""",
    "ref_cousineau_morey": """
References
----------
.. [1] Cousineau, D. (2005). Confidence intervals in within-subject designs: A simpler solution to Loftus and Masson's
   method. *Tutorials in Quantitative Methods for Psychology*, 1(1), 42–45. https://doi.org/10.20982/tqmp.01.1.p042
.. [2] Morey, R. D. (2008). Confidence intervals from normalized data: A correction to Cousineau (2005). *Tutorials in
   Quantitative Methods for Psychology*, 4(2), 61–64. https://doi.org/10.20982/tqmp.04.2.p061""",
    "screen": """
screen : tuple of float
    Screen size ``(width, height)`` in the unit of the gaze coordinates, both positive. The origin is the upper left
    corner.""",
    "eye_xy_dur": """
x : str | None
    Column name for horizontal fixation position. If None (default), common EyeLink, Tobii and SMI column names are
    matched automatically.
y : str | None
    Column name for vertical fixation position. If None (default), matched automatically.
duration : str | None
    Column name for fixation duration in milliseconds. Rows with non-positive or non-finite values are dropped. If
    None (default), matched automatically.""",
    "background": """
background : array-like | None
    Stimulus image drawn behind the gaze data, stretched over ``screen``. If None (default), plain background.""",
    "areas": """
areas : dict | None
    Named regions of interest as ``{name: (left, top, right, bottom)}`` in ``screen`` coordinates, drawn as labelled
    outlines.""",
    "behavior_table_args": """
x : str | None
    Column for the horizontal categories. If ``"auto"`` (default), the first within-participant factor (or
    between-participant factor if none).
y : str | None
    Numeric column of values to summarise. If ``"auto"`` (default), the first measurement column.
hue : str | False | None
    Column whose levels are drawn in separate colours. If ``"auto"`` (default), the next available factor; ``False``
    or None disables hue.
subject : str | None
    Column identifying participants, used to distinguish within- and between-participant factors and for ``within``.
order : list of str | None
    Display order of the levels of ``x``. If None (default), order of first appearance.
hue_order : list of str | None
    Display order of the levels of ``hue``. If None (default), order of first appearance.""",
    "p_values_stars": """
p_values : dict | pandas.DataFrame | None
    Precomputed p values drawn as significance brackets above the data without running a test: a dict mapping pairs of
    conditions to p values (e.g. ``{("A", "B"): 0.01}``) or a DataFrame with columns ``a``, ``b``, ``p`` (or
    ``contrast``, ``p.value``).
stars : bool
    If True, label ``p_values`` brackets with significance stars instead of numeric p values. Defaults to False.""",
    "nilearn_common": """
colorbar : bool
    If True (default), display a colour bar.
colorbar_label : str | None
    Label written beside the colour bar. If None (default), no label.
black_bg : bool
    If True, draw on a black background. Defaults to False.
title : str | None
    Title above the figure. If None (default), there is none.
affine : array-like | None
    4 × 4 voxel-to-world affine matrix in millimetres. Required when ``data`` is a plain 3-D NumPy array; ignored for
    NIfTI images.""",
    "sensors": """
sensors : bool | str | None
    How to draw sensor markers on the scalp map (True, False, or a matplotlib marker string). If None (default),
    follows the active style.""",
    "microstate_match": """
reference : array-like | None
    Template array ``(K, n_channels)`` used to order and number states across solutions by best one-to-one spatial
    correlation. Without it, the smallest solution numbers its states first.
correlation : bool
    If True, write the spatial correlation ``r`` with ``reference`` below each template map. Requires ``reference``.
    Defaults to False.
polarity : "sensitive" | "insensitive"
    Whether a template map and its sign-inverted counterpart count as different states when matching and segmenting.
    Defaults to ``"sensitive"``.""",
}
SHARED = {name: text.strip() for name, text in SHARED.items()}

FIGURES: dict[str, str] = {
    "microstate.templates": """
Plot microstate template topographies as a row of framed scalp maps.

Given a single ``(K, n_channels)`` array, draws one row of ``K`` template maps. Given a mapping
``{name: centers}`` of several solutions (for example ``K = 3..6``), draws one row per solution with matching maps
given the same state number and colour across rows.

Parameters
----------
centers : array-like | dict
    Pre-fitted microstate template maps of shape ``(K, n_channels)`` ordered as ``info["ch_names"]``, or a mapping
    ``{name: centers}`` for comparing several solutions.
info : mne.Info | None
    Sensor metadata with channel names and montage positions. Required; raises ``ValueError`` if None.
%(vlim)s
%(cmap)s
colors : list of color | dict | None
    Border and label colour per state, in order or by state name. Raises ``ValueError`` if passed with a mapping of
    several solutions.
labels : list of str | None
    Names shown above each map; defaults to ``S1``..``SK``. Length must equal ``K``. Raises ``ValueError`` if passed
    with several solutions.
%(style)s
sub_labels : list of str | None
    Short text drawn below each map. Length must equal ``K``. Raises ``ValueError`` if passed with several solutions.
ax : list of matplotlib.axes.Axes | None
    Row of ``K`` axes to draw into. Cannot be combined with ``subfig`` or several solutions.
%(subfig)s
frame_lw : float
    Line width of the rounded state frame in points. Defaults to 0.9.
%(microstate_match)s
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
brainplot.microstate.gfp : Global field power coloured by microstate.
brainplot.microstate.templates_butterfly_ribbon : Templates above butterfly traces, GFP and state ribbon.
brainplot.microstate.templates_gfp : Compare template solutions with the GFP they explain.

Notes
-----
Channels in ``info["bads"]`` are dropped from both ``centers`` and ``info``. ``reference`` and ``correlation=True``
are valid only when ``centers`` is a mapping of solutions and raise ``ValueError`` for a single template array.

%(parts_list)s

Examples
--------
Four microstate templates fitted to the ERP CORE N170 Face grand average:

>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> fig = bp.microstate.templates(ms["face"][4], ms["info"])

Compare Face and Car templates against a shared reference:

>>> fig = bp.microstate.templates(
...     {"Face": ms["face"][4], "Car": ms["car"]},
...     ms["info"],
...     reference=ms["face"][4],
...     correlation=True,
... )
""",
    "microstate.ribbon": """
Plot a microstate sequence over time as coloured blocks or a per-subject raster.

A 1-D label sequence draws a horizontal ribbon of coloured state blocks. A 2-D ``(n_rows, n_times)`` array draws one
row per sequence, or one thin row per subject when ``by="subject"``. A mapping ``{condition: labels}`` draws one
panel per condition.

Parameters
----------
data : array-like | dict
    1-D sequence of state labels, 2-D ``(n_rows, n_times)`` array of sequences, or ``{condition: labels}``. Labels
    ``-1``, ``None``, and ``"Unassigned"`` mark unassigned samples and are left blank.
%(times_sec)s
%(vlim)s
%(time_unit)s
colors : list of color | dict | None
    One matplotlib colour per state, in order or by state name. If None (default), the house microstate palette.
by : "subject" | None
    ``"subject"`` draws a compact per-subject raster for 2-D ``(n_subjects, n_times)`` labels. If None (default),
    draws state blocks.
%(style)s
%(state_order)s
row_labels : list of str | None
    Y-axis labels for 2-D ribbon rows (defaults to ``S01``, ``S02``, ...). Not used when ``by="subject"``.
show_state_labels : bool
    If True (default), print the state name inside each 1-D ribbon block wide enough to fit it.
bar_height : float
    Fractional height of each row in a 2-D ribbon (0 to 1). Defaults to 0.76. Not used when ``by="subject"``.
self_transitions : bool
    Accepted from the shared sequence renderer; has no effect on ribbon plots. Defaults to True.
%(grayscale)s
%(hatch)s
%(ax)s
groups : list of str | None
    With ``by="subject"``, one group name per row; rows are grouped and separated by horizontal white dividers.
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
brainplot.microstate.share : Percentage of subjects in each microstate over time.
brainplot.microstate.coverage : Percentage of time spent in each microstate.
brainplot.microstate.gfp : Global field power coloured by microstate.
brainplot.microstate.templates_butterfly_ribbon : Templates, butterfly traces and state ribbon together.

Notes
-----
When ``times`` is omitted for a ribbon, the x axis shows sample indices. With ``by="subject"``, ``times`` is required
and must have at least two strictly increasing values.

%(parts_list)s

Examples
--------
Segment the Face grand average into four microstates and draw its ribbon:

>>> import numpy as np
>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> face = bp.datasets.n170_average()["Face"].copy().crop(0.0, 0.6)
>>> idx = bp.microstate.segment(face.data * 1e6, ms["face"][4], ms["info"]["sfreq"], min_ms=30.0, sensitive=True)
>>> seq = np.array(["S1", "S2", "S3", "S4"])[idx]
>>> fig = bp.microstate.ribbon(seq, times=ms["times"])
""",
    "microstate.share": """
Plot the percentage of subjects in each microstate over time as stacked areas.

At each time point, the stacked heights show the percentage of rows in each state. Where some subjects are unassigned
(``-1``, ``None``, or ``"Unassigned"``), the stack ends below 100%%.

Parameters
----------
data : array-like | dict
    2-D ``(n_subjects, n_times)`` array of discrete state labels, or ``{condition: labels}`` for one panel per
    condition.
%(times_sec)s
%(time_unit)s
colors : list of color | dict | None
    One matplotlib colour per state, in order or by state name. If None (default), the house microstate palette.
%(style)s
%(state_order)s
%(ax)s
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
brainplot.microstate.ribbon : State sequence blocks or per-subject raster.
brainplot.microstate.coverage : Total percentage of time spent in each microstate.
brainplot.microstate.transitions : State-to-state transition probability matrix.

Notes
-----
``times`` is required and must be a strictly increasing 1-D array in seconds matching the second axis of ``data``.

%(parts_list)s

Examples
--------
Stacked state share across two segmented ERP CORE conditions:

>>> import numpy as np
>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> evs = bp.datasets.n170_average()
>>> names = np.array(["S1", "S2", "S3", "S4"])
>>> s_face = names[bp.microstate.segment(evs["Face"].copy().crop(0.0, 0.6).data * 1e6, ms["face"][4], ms["info"]["sfreq"], min_ms=30.0, sensitive=True)]
>>> s_car = names[bp.microstate.segment(evs["Car"].copy().crop(0.0, 0.6).data * 1e6, ms["face"][4], ms["info"]["sfreq"], min_ms=30.0, sensitive=True)]
>>> fig = bp.microstate.share(np.vstack([s_face, s_car]), times=ms["times"])
""",
    "microstate.coverage": """
Plot the percentage of time spent in each microstate as a bar chart.

Each bar shows the share of labelled samples assigned to that state. Unassigned samples (``-1``, ``None``,
``"Unassigned"``) are excluded from the denominator and reported in the caption.

Parameters
----------
data : array-like | dict
    1-D or 2-D array of discrete state labels (flattened across rows), or ``{condition: labels}`` for one panel per
    condition.
times : array-like of float | None
    Accepted from the shared sequence renderer; has no effect on coverage bars.
vlim : tuple of float | None
    Accepted from the shared sequence renderer; has no effect on coverage bars.
%(time_unit)s
colors : list of color | dict | None
    One matplotlib colour per state, in order or by state name. If None (default), the house microstate palette.
%(style)s
%(state_order)s
row_labels : list of str | None
    Accepted from the shared sequence renderer; has no effect on coverage bars.
show_state_labels : bool
    Accepted from the shared sequence renderer; has no effect on coverage bars. Defaults to True.
bar_height : float
    Accepted from the shared sequence renderer; has no effect on coverage bars. Defaults to 0.76.
self_transitions : bool
    Accepted from the shared sequence renderer; has no effect on coverage bars. Defaults to True.
%(grayscale)s
%(hatch)s
%(ax)s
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
brainplot.microstate.ribbon : State sequence over time.
brainplot.microstate.share : Percentage of subjects in each state over time.
brainplot.microstate.transitions : State-to-state transition probabilities.

Notes
-----
%(parts_list)s

Examples
--------
Occupancy of four microstates in the ERP CORE N170 Face grand average:

>>> import numpy as np
>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> face = bp.datasets.n170_average()["Face"].copy().crop(0.0, 0.6)
>>> idx = bp.microstate.segment(face.data * 1e6, ms["face"][4], ms["info"]["sfreq"], min_ms=30.0, sensitive=True)
>>> seq = np.array(["S1", "S2", "S3", "S4"])[idx]
>>> fig = bp.microstate.coverage(seq)
""",
    "microstate.transitions": """
Plot the state-to-state transition probability matrix of a microstate sequence.

Rows represent the current state ("From state") and columns represent the next state ("To state"). Accepts either a
label sequence (from which row-normalised transition probabilities are counted) or a precomputed ``(K, K)`` (or
``(n_subjects, K, K)``) transition probability matrix whose rows sum to 1.

Parameters
----------
data : array-like | dict
    1-D or 2-D array of state labels (transitions are counted within each row so subjects do not wrap into one
    another), a precomputed ``(K, K)`` or ``(n_subjects, K, K)`` transition probability matrix, or
    ``{condition: data}`` for one panel per condition.
times : array-like of float | None
    Accepted from the shared sequence renderer; has no effect on transition matrices.
%(vlim)s
%(time_unit)s
colors : None
    Not supported for transition matrices; passing a non-None value raises ``ValueError``. Use ``cmap`` instead.
%(style)s
%(state_order)s
row_labels : list of str | None
    Accepted from the shared sequence renderer; has no effect on transition matrices.
show_state_labels : bool
    Accepted from the shared sequence renderer; has no effect on transition matrices. Defaults to True.
bar_height : float
    Accepted from the shared sequence renderer; has no effect on transition matrices. Defaults to 0.76.
self_transitions : bool
    If True (default), include staying in the same state on the diagonal. If False, zero the diagonal and rescale
    off-diagonal entries so each row sums to 1.
%(grayscale)s
%(hatch)s
%(ax)s
%(split)s
%(factors)s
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
brainplot.microstate.coverage : Percentage of time spent in each microstate.
brainplot.microstate.ribbon : State sequence over time.
brainplot.microstate.share : Percentage of subjects in each state over time.

Notes
-----
For up to 8 states, cell probabilities are printed inside each square; for more than 8 states, a colour bar is drawn
instead.

%(parts_list)s

Examples
--------
Transition matrix of the segmented ERP CORE N170 Face grand average:

>>> import numpy as np
>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> face = bp.datasets.n170_average()["Face"].copy().crop(0.0, 0.6)
>>> idx = bp.microstate.segment(face.data * 1e6, ms["face"][4], ms["info"]["sfreq"], min_ms=30.0, sensitive=True)
>>> seq = np.array(["S1", "S2", "S3", "S4"])[idx]
>>> fig = bp.microstate.transitions(seq)
""",
    "microstate.gfp": """
Plot EEG global field power (GFP), optionally shaded by microstate.

For multichannel data, GFP is computed at every time point as the population standard deviation across channels
(``ddof=0``). Precomputed state labels can be supplied via ``labels``, or computed on the fly by backfitting
pre-fitted ``templates``.

Parameters
----------
data : mne.Evoked | mne.Epochs | array-like | dict
    Multichannel EEG data (at least 2 channels), a precomputed non-negative 1-D GFP trace, or ``{condition: data}``
    for one panel per condition.
picks : str | int | list | None
    Channels to include, by name, index, or type (e.g. ``"eeg"``). Mixed-channel MNE objects require explicit
    ``picks``. Not valid for a precomputed 1-D GFP trace.
combine : "mean" | None
    Required as ``"mean"`` when ``data`` is :class:`mne.Epochs` to average trials before computing GFP. Raises
    ``ValueError`` if set for non-Epochs inputs.
%(times_sec)s
unit : "V" | "mV" | "uV" | None
    Amplitude unit of array inputs; required for arrays. MNE objects are in volts. The figure displays microvolts.
%(time_unit)s
%(info)s
colors : list of color | dict | None
    One matplotlib colour per microstate, in order or by state name.
labels : array-like | None
    One precomputed state label per time sample (matching ``times``). Unassigned entries (``-1``, ``None``,
    ``"Unassigned"``) are left unfilled. Overwritten if ``templates`` is given.
%(style)s
%(state_order)s
fill_alpha : float
    Opacity of the state fills under the GFP curve. Defaults to 0.4.
show_butterfly : bool
    If True, overlay individual channel traces behind the GFP curve (for multichannel inputs). Defaults to False.
butterfly_color : color | None
    Colour of the overlaid channel traces when ``show_butterfly=True``. Defaults to the active ink colour.
butterfly_alpha : float
    Opacity of the overlaid channel traces. Defaults to 0.42.
butterfly_lw : float
    Line width of the overlaid channel traces in points. Defaults to 0.28.
show_dividers : bool
    If True, draw vertical dotted lines at state transitions. Defaults to False.
%(grayscale)s
%(hatch)s
%(ylim)s
gev : float | None
    Global explained variance (0 to 1) printed in the upper-right corner as ``GEV <value>``. If None (default),
    omitted.
%(ax)s
templates : array-like | None
    Pre-fitted ``(K, n_channels)`` template maps to backfit onto ``data`` via
    :func:`brainplot.microstate.backfit`, filling the GFP curve with the resulting states.
sfreq : float | None
    Sampling frequency in Hz for ``templates`` backfitting. Inferred from ``data.info["sfreq"]`` or ``times`` when
    None (falls back to 160.0 Hz).
min_ms : float | None
    Minimum segment duration in milliseconds during ``templates`` backfitting. Defaults to 20.0 when omitted.
smooth_window : int | None
    Half-window size in samples for Besag/Cartool smoothing during backfitting (0 disables smoothing). Defaults to 3
    when omitted.
smooth_lambda : float | None
    Smoothness penalty factor for Besag/Cartool smoothing during backfitting. Defaults to 5.0 when omitted.
polarity_sensitive : bool | None
    If True, use signed spatial correlation during backfitting; if False (default when omitted), ignore polarity.
%(average_ref)s
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(xlim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.gfp : Compare GFP curves of several conditions on one axes.
brainplot.microstate.templates : Plot microstate template maps.
brainplot.microstate.ribbon : Plot microstate sequence over time.
brainplot.microstate.templates_gfp : Templates above the GFP they explain.

Notes
-----
When ``templates`` is given, the backfit result dictionary is stored on ``disp.ax._brainplot_backfit``.

%(parts_list)s

Examples
--------
GFP of the ERP CORE N170 Face average, coloured by four microstates:

>>> import numpy as np
>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> face = bp.datasets.n170_average()["Face"].copy().crop(0.0, 0.6)
>>> idx = bp.microstate.segment(face.data * 1e6, ms["face"][4], ms["info"]["sfreq"], min_ms=30.0, sensitive=True)
>>> labels = np.array(["S1", "S2", "S3", "S4"])[idx]
>>> fig = bp.microstate.gfp(face, labels=labels)
""",
    "microstate.tanova": """
Plot topographic ANOVA (TANOVA) map dissimilarity over time.

Draws one or more precomputed global map dissimilarity curves over time, with optional confidence bands across
participants and significance bars from permutation testing.

Parameters
----------
data : array-like | dict
    1-D ``(n_times,)`` dissimilarity curve, 2-D ``(n_subjects, n_times)`` array, or ``{name: array}`` mapping for
    several comparisons.
%(times_sec)s
%(mask_window)s
%(mask_title)s
ci : float | bool | "se" | None
    Error band around the mean for 2-D ``(n_subjects, n_times)`` inputs: a confidence level in ``(0, 1)``, True
    (0.95), or ``"se"``. If None (default), no band.
mask : array-like of bool | list of tuple | tuple | dict | None
    Significant time points marked with a horizontal bar below the curves: a boolean array, ``(start, stop)``
    intervals in seconds, an MNE cluster test result, or ``{name: mask}`` per series.
%(alpha)s
%(time_unit)s
baseline : float | None
    Horizontal reference line value. Defaults to None for TANOVA (no baseline line drawn).
%(colors)s
%(style)s
%(linestyles)s
ylabel : str | None
    Name of the y axis. Defaults to ``"Map dissimilarity"``.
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
brainplot.microstate.tanova_gfp_topomap : TANOVA dissimilarity together with GFP and scalp maps.
brainplot.stats.timecourse : General time-course plot with significance bars.

Notes
-----
If a curve lies in ``[0, 1]`` and spans from below 0.05 to above 0.9, brainplot warns that it looks like p values
rather than map dissimilarity and appends a note to the caption.

%(parts_list)s

%(ref_cousineau_morey)s

Examples
--------
Face vs Car map dissimilarity from ERP CORE N170, marking significant times:

>>> import brainplot as bp
>>> tn = bp.datasets.n170_microstates()["tanova"]
>>> post = tn["times"] > 0
>>> fig = bp.microstate.tanova(
...     {"Face - Car": tn["face_car"][post]},
...     times=tn["times"][post],
...     mask=tn["face_car_p"][post] < 0.05,
... )
""",
    "microstate.templates_butterfly_ribbon": """
Plot microstate templates together with butterfly traces, GFP and state ribbons.

With one template array, draws the templates across the top and one butterfly+GFP+ribbon cell per condition below.
With a mapping ``{condition: templates}``, draws one row per condition with its own templates, GFP, butterfly traces
and ribbon.

Parameters
----------
templates : array-like | dict
    Pre-fitted ``(K, n_channels)`` template array shared across conditions, or ``{condition: centers}`` giving one
    template set per condition.
evoked : mne.Evoked | dict
    Single :class:`mne.Evoked` or ``{condition: mne.Evoked}`` mapping. Keys must match ``templates`` when
    ``templates`` is a dict.
windows : tuple of float | list of tuple
    Time window ``(tmin, tmax)`` in seconds to segment and display. Defaults to ``(0.0, 0.8)``.
%(cmap)s
%(info)s
colors : list of color | dict | None
    One matplotlib colour per state, in order or by state name. Raises ``ValueError`` when ``templates`` is a dict.
%(style)s
cond_labels : dict | None
    Optional ``{condition: display_name}`` mapping to rename condition panels.
min_ms : float
    Minimum microstate segment duration in milliseconds during segmentation. Defaults to 30.0.
polarity : "sensitive" | "insensitive"
    Whether opposite-polarity topographies count as different states. Defaults to ``"sensitive"``.
blocks : sequence of str
    Blocks to include when ``templates`` is a single array: any subset of ``("topo", "butterfly", "ribbon")``.
    Defaults to all three.
state_labels : sequence of str | None
    State names (length ``K``); defaults to ``S1``..``SK``. Raises ``ValueError`` when ``templates`` is a dict.
reference : array-like | None
    Reference templates ``(K, n_channels)`` to order and number states across conditions. Valid only when
    ``templates`` is a dict; raises ``ValueError`` otherwise.
correlation : bool
    If True, print the correlation ``r`` with ``reference`` below each map. Valid only when ``templates`` is a dict
    and ``reference`` is given. Defaults to False.
layout : "side" | "stacked"
    Arrangement when ``templates`` is a dict: ``"side"`` places templates beside GFP and butterfly; ``"stacked"``
    places templates directly above GFP. Raises ``ValueError`` if set to ``"stacked"`` for a single template array.
    Defaults to ``"side"``.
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
brainplot.microstate.templates : Standalone row of template maps.
brainplot.microstate.gfp : Standalone GFP plot coloured by state.
brainplot.microstate.ribbon : Standalone state sequence ribbon.
brainplot.microstate.templates_gfp : Compare template solutions with the GFP they explain.

Notes
-----
Channels in ``info["bads"]`` are excluded. If ``polarity="sensitive"`` explains less than half the variance of
``polarity="insensitive"``, a reminder is emitted.

%(parts_list)s

Examples
--------
Shared four-state templates across ERP CORE N170 Face and Car grand averages:

>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> evs = bp.datasets.n170_average()
>>> fig = bp.microstate.templates_butterfly_ribbon(
...     ms["face"][4], {"Face": evs["Face"], "Car": evs["Car"]}, windows=(0.0, 0.6)
... )
""",
    "microstate.templates_gfp": """
Compare microstate template solutions side by side with the GFP they explain.

Draws a grid with one cell per solution: its aligned template topomaps above the state-coloured GFP curve and global
explained variance (GEV).

Parameters
----------
templates : dict
    Non-empty ``{label: centers}`` mapping, where each ``centers`` is a ``(K, n_channels)`` template array. Raises
    ``TypeError`` if not a mapping or ``ValueError`` if empty.
evoked : mne.Evoked | dict
    One :class:`mne.Evoked` evaluated for every solution, or ``{label: mne.Evoked}`` matching the keys of
    ``templates``.
windows : tuple of float | list of tuple
    Time window ``(tmin, tmax)`` in seconds to backfit and display. Defaults to ``(0.0, 1.0)``.
%(cmap)s
%(style)s
reference : array-like | None
    Template array ``(K, n_channels)`` used to order and number states across solutions by best one-to-one spatial
    correlation. Without it, the smallest solution numbers its states first.
correlation : bool
    If True, write the spatial correlation ``r`` with ``reference`` below each template map. Requires ``reference``.
    Defaults to False.
min_ms : float
    Minimum segment duration in milliseconds during segmentation. Defaults to 30.0.
polarity : "sensitive" | "insensitive"
    Whether a template map and its sign-inverted counterpart count as different states when matching and segmenting.
    Defaults to ``"sensitive"``.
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
brainplot.microstate.templates : Template rows without GFP.
brainplot.microstate.gfp : Single GFP plot coloured by microstate.
brainplot.microstate.templates_butterfly_ribbon : Templates with butterfly traces and ribbon.

Notes
-----
All template maps share one symmetric colour scale and all GFP panels share one y-axis range.

%(parts_list)s

Examples
--------
Compare Face-fitted and Car-fitted four-state templates on the Face grand average:

>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> face = bp.datasets.n170_average()["Face"]
>>> fig = bp.microstate.templates_gfp(
...     {"From faces": ms["face"][4], "From cars": ms["car"]},
...     face,
...     windows=(0.0, 0.6),
... )
""",
    "microstate.tanova_gfp_topomap": """
Plot TANOVA map dissimilarity, condition GFP curves, and scalp maps in windows of interest.

Combines three views in one figure: top-left TANOVA dissimilarity with significance bars, top-right condition GFP
curves, and bottom scalp topomaps averaged over the requested time windows.

Parameters
----------
dissimilarity : array-like | dict
    Precomputed global map dissimilarity curve or ``{comparison: curve}`` mapping.
evokeds : dict
    Non-empty ``{condition: mne.Evoked}`` mapping. Raises ``ValueError`` if empty.
times : array-like of float | None
    Sample times in seconds for ``dissimilarity``. If None (default), taken from the first ``Evoked`` in ``evokeds``.
windows : tuple of float | list of tuple | "auto" | None
    Time window ``(start, end)`` or list of ``(start, end[, name])`` in seconds for the scalp maps. If ``"auto"``
    (default), chooses 50 ms around the higher of the two most prominent post-zero GFP peaks.
mask : array-like of bool | list of tuple | tuple | dict | None
    Significant time points to mark on the TANOVA dissimilarity panel.
%(alpha)s
%(cmap)s
colors : list of color | dict | None
    One matplotlib colour per condition in the GFP panel, in order or by condition name.
%(style)s
difference_colors : list of color | dict | None
    One matplotlib colour per comparison curve in the TANOVA panel. Defaults to palette colours not used by
    ``colors``.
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
brainplot.microstate.tanova : Standalone TANOVA dissimilarity curve.
brainplot.erp.gfp : Standalone GFP comparison across conditions.
brainplot.topo.topomap : Standalone scalp topomaps.

Notes
-----
With two conditions, the bottom row shows one topomap block per condition side by side. With three or more
conditions, each time window gets its own row of condition topomaps.

%(parts_list)s

Examples
--------
Face vs Car TANOVA, GFP and P1/N170 scalp maps from ERP CORE N170:

>>> import brainplot as bp
>>> ms = bp.datasets.n170_microstates()
>>> tn = ms["tanova"]
>>> evs = bp.datasets.n170_average()
>>> fig = bp.microstate.tanova_gfp_topomap(
...     {"Face - Car": tn["face_car"]},
...     {"Face": evs["Face"], "Car": evs["Car"]},
...     windows=[(0.08, 0.12, "P1"), (0.11, 0.15, "N170")],
...     mask=tn["face_car_p"] < 0.05,
... )
""",
    "source.cortex": """
Plot 3-D cortical source activation maps on a FreeSurfer surface mesh.

Renders each requested hemisphere and view offscreen with PyVista, crops white margins, and composes the views with a
horizontal colour bar into a matplotlib figure. Requires ``brainplot[source]`` (PyVista) and a FreeSurfer subject
directory (such as ``fsaverage``).

Parameters
----------
data : mne.SourceEstimate
    Cortical source estimate with ``vertices``, ``data``, and ``times``.
hemi : "both" | "lh" | "rh"
    Hemisphere(s) to render. Defaults to ``"both"``.
views : str | sequence of str
    One or more cortical views from ``{"lateral", "medial", "dorsal", "ventral"}``. Defaults to ``"lateral"``.
surface : "inflated" | "pial"
    FreeSurfer cortical surface mesh. Defaults to ``"inflated"``.
time : float | None
    Single time point in seconds to display (nearest sample inside ``data.times``). Cannot be combined with
    ``windows``. If both are None (default), uses the peak-RMS time point.
windows : tuple of float | None
    Time window ``(tmin, tmax)`` in seconds to average across samples. Cannot be combined with ``time``.
threshold_pct : float
    Lower magnitude percentile (0 to 100) for ``fmin`` below which cortex stays grey. Must be less than ``max_pct``.
    Defaults to 90.0.
max_pct : float
    Upper magnitude percentile (0 to 100) for ``fmax``. Defaults to 99.5.
cmap : str | None
    Matplotlib colormap name. Defaults to ``"hot"`` for unsigned maps and ``"RdBu_r"`` when ``signed=True``.
signed : bool
    If True, colour positive and negative activations symmetrically over ``(-fmax, fmax)`` while keeping
    ``|value| <= fmin`` grey. If False (default), negative values are not drawn and trigger a warning if present
    beyond ``-fmin``.
subjects_dir : path-like | None
    Path to the FreeSurfer ``SUBJECTS_DIR`` containing ``subject``. If None (default), searches ``$SUBJECTS_DIR``,
    MNE config, and ``~/mne_data/MNE-fsaverage-data``.
subject : str | None
    FreeSurfer subject name. Defaults to ``data.subject`` or ``"fsaverage"``.
size : int
    Offscreen PyVista render resolution in pixels (square). Defaults to 800.
colorbar_label : str
    Label for the horizontal colour bar. Defaults to ``"Source amplitude"``.
vlim : tuple of float | None
    Explicit ``(fmin, fmax)`` limits with ``fmin < fmax`` (and ``fmin >= 0`` when ``signed=True``). Overrides
    ``threshold_pct`` and ``max_pct``.
%(ax)s
%(cax)s
%(subfig)s
%(style)s
%(title)s
%(caption)s
%(save)s
%(size_mm)s

%(returns)s

See Also
--------
brainplot.source.envelope : Mean and min–max source activity over time.
brainplot.source.traces : Individual ROI or vertex source time courses.
brainplot.source.glassbrain : Volumetric glass-brain projection.
brainplot.source.ortho : Volumetric orthogonal slices.

Examples
--------
Cortical dSPM map of Face minus Car averaged over 110–150 ms (requires PyVista and ``fsaverage``):

>>> import brainplot as bp  # doctest: +SKIP
>>> stc = bp.datasets.n170_source()["surface"]  # doctest: +SKIP
>>> fig = bp.source.cortex(stc, windows=(0.11, 0.15), colorbar_label="dSPM")  # doctest: +SKIP
""",
    "source.glassbrain": """
Plot a volumetric source or statistical map as a glass-brain projection.

Wraps ``nilearn.plotting.plot_glass_brain`` in the brainplot house style. Requires ``brainplot[neuro]`` (``nibabel``
and ``nilearn``).

Parameters
----------
data : nibabel.Nifti1Image | array-like
    3-D volumetric image or NIfTI object. Plain 3-D NumPy arrays require ``affine``.
display_mode : str
    Nilearn projection layout, such as ``"ortho"``, ``"lyrz"``, ``"lzry"``, ``"x"``, ``"y"``, or ``"z"``. Defaults
    to ``"ortho"``.
cut_coords : sequence of float | int | None
    World-space coordinates in millimetres or number of slices per view. If None (default), chosen by Nilearn.
threshold : float | "auto" | None
    Magnitude below which voxels are hidden. If ``"auto"`` (default), keeps the strongest 20%% of non-zero voxels.
%(cmap)s
%(vlim)s
plot_abs : bool
    If True (default), project absolute values (using ``"YlOrRd"`` by default) and remind when negative values are
    present. If False, preserve sign (using ``"RdBu_r"`` by default).
annotate : bool
    If True (default), draw orientation labels and coordinates.
%(nilearn_common)s
%(ax)s
%(subfig)s
%(style)s
%(caption)s
%(save)s
%(size_mm)s
**kwargs
    Additional keyword arguments forwarded to ``nilearn.plotting.plot_glass_brain``.

%(returns)s

See Also
--------
brainplot.source.ortho : Three-plane orthogonal slices on an anatomical background.
brainplot.source.slice : Single 2-D volumetric slice without Nilearn.
brainplot.source.cortex : 3-D cortical surface map.

Examples
--------
Glass-brain projection of the ERP CORE N170 Face minus Car volumetric dSPM:

>>> import brainplot as bp
>>> vol = bp.datasets.n170_source()["volume"]
>>> fig = bp.source.glassbrain(vol, colorbar_label="dSPM")
""",
    "source.slice": """
Plot a single 2-D slice of a 3-D brain volume or NIfTI image.

Draws an in-process matplotlib image without requiring PyVista or Nilearn. When ``data`` is a 3-D NIfTI image with an
affine, the slice coordinate in millimetres and L/R orientation markers are added automatically.

Parameters
----------
data : nibabel.Nifti1Image | array-like
    2-D array ``(H, W)``, 3-D volume ``(X, Y, Z)``, or NIfTI image providing ``get_fdata()``.
%(vlim)s
%(cmap)s
%(style)s
axis : 0 | 1 | 2
    Slice orientation for 3-D volumes: 0 sagittal, 1 coronal, 2 axial. Defaults to 2.
slice_index : int | None
    Index along ``axis`` for 3-D volumes. If None (default), uses the middle slice. Raises ``ValueError`` if out of
    bounds.
threshold : float | None
    Mask voxels with ``|value| < threshold``. If None (default), all finite voxels are shown.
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
brainplot.source.ortho : Three-plane orthogonal slices on an anatomical template.
brainplot.source.glassbrain : Maximum-intensity glass-brain projection.
brainplot.source.cortex : 3-D cortical surface map.

Notes
-----
Pass ``colorbar_label="..."`` via ``**style_kwargs`` (or ``parts={"colorbar": {"label": "..."}}``) to change the
default ``"Intensity"`` colour-bar label. Non-negative slices default to ``"magma"``; signed slices default to
``"RdBu_r"``.

%(parts_list)s

Examples
--------
Axial middle slice of the ERP CORE N170 Face minus Car volumetric dSPM:

>>> import brainplot as bp
>>> vol = bp.datasets.n170_source()["volume"]
>>> fig = bp.source.slice(vol, axis=2, colorbar_label="dSPM")
""",
    "source.ortho": """
Plot orthogonal brain slices overlaid on an anatomical background.

Wraps ``nilearn.plotting.plot_stat_map`` in the brainplot house style. Requires ``brainplot[neuro]`` (``nibabel`` and
``nilearn``).

Parameters
----------
data : nibabel.Nifti1Image | array-like
    3-D volumetric image or NIfTI object. Plain 3-D NumPy arrays require ``affine``.
cut_coords : sequence of float | int | None
    World-space cut coordinates in millimetres or number of slices. If None (default), chosen by Nilearn.
bg_img : nibabel.Nifti1Image | str | None
    Background anatomical image. Defaults to ``"MNI152"`` (Nilearn's built-in MNI152 template).
display_mode : str
    Nilearn slice mode, such as ``"ortho"``, ``"x"``, ``"y"``, ``"z"``, or ``"mosaic"``. Defaults to ``"ortho"``.
threshold : float | str | None
    Values with magnitude below ``threshold`` remain transparent. Defaults to ``1e-6``.
%(cmap)s
%(vlim)s
annotate : bool
    If True (default), annotate orientation and world coordinates.
draw_cross : bool
    If True (default), draw thin crosshairs at the cut position.
%(nilearn_common)s
%(ax)s
%(subfig)s
%(style)s
%(caption)s
%(save)s
%(size_mm)s
**kwargs
    Additional keyword arguments forwarded to ``nilearn.plotting.plot_stat_map``.

%(returns)s

See Also
--------
brainplot.source.glassbrain : Glass-brain projection of the same volume.
brainplot.source.slice : Single 2-D slice without Nilearn.
brainplot.source.cortex : 3-D cortical surface map.

Examples
--------
Orthogonal slices of the ERP CORE N170 Face minus Car volumetric dSPM:

>>> import brainplot as bp
>>> vol = bp.datasets.n170_source()["volume"]
>>> fig = bp.source.ortho(vol, threshold=2.0, colorbar_label="dSPM")
""",
    "source.traces": """
Plot source-space activation time courses for ROIs or vertices.

For up to 6 rows, draws each source as a distinct coloured curve with a legend. For more than 6 rows, draws every
vertex as a thin muted hairline with the mean across vertices on top.

Parameters
----------
data : mne.SourceEstimate | array-like | dict
    :class:`mne.SourceEstimate`, 1-D ``(n_times,)`` or 2-D ``(n_sources, n_times)`` array, or ``{condition: data}``
    for one panel per condition.
%(times_sec)s
%(time_unit)s
colors : list of color | dict | None
    One matplotlib colour per ROI trace, in order or by label. Valid only for up to 6 traces; raises ``ValueError``
    when there are more than 6 traces.
labels : list of str | None
    Legend names for up to 6 ROI traces (defaults to ``ROI 1``..``ROI N`` when multiple traces are drawn). Raises
    ``ValueError`` when there are more than 6 traces.
%(style)s
%(ax)s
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
brainplot.source.envelope : Mean and min–max envelope across all vertices.
brainplot.source.envelope_waveform : Source envelope beside a sensor-space ERP waveform.
brainplot.source.cortex : 3-D cortical surface map.

Notes
-----
%(parts_list)s

Examples
--------
Peak vertex time courses of four cortical regions from ERP CORE N170 (Face minus Car):

>>> import brainplot as bp
>>> src = bp.datasets.n170_source()
>>> stc = src["surface"]
>>> fig = bp.source.traces(
...     stc.data[list(src["peaks"].values())],
...     times=stc.times,
...     labels=list(src["peaks"]),
...     ylabel="dSPM",
... )
""",
    "source.envelope": """
Plot the mean and min–max envelope of source-space activity over time.

Summarises all vertices of a :class:`mne.SourceEstimate` or 2-D source array as a solid mean curve with a shaded
min–max band, without requiring PyVista.

Parameters
----------
data : mne.SourceEstimate | array-like | dict
    :class:`mne.SourceEstimate`, 1-D ``(n_times,)`` or 2-D ``(n_sources, n_times)`` array, or ``{condition: data}``
    for one panel per condition.
%(times_sec)s
%(time_unit)s
colors : None
    Not supported for envelopes; passing a non-None value raises ``ValueError``. Use ``line_color`` instead.
labels : None
    Not supported for envelopes; passing a non-None value raises ``ValueError``.
%(style)s
%(ax)s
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
brainplot.source.traces : Individual ROI traces or vertex butterfly with mean.
brainplot.source.envelope_waveform : Source envelope beside a sensor-space ERP waveform.
brainplot.source.cortex : 3-D cortical surface map.

Notes
-----
%(parts_list)s

Examples
--------
Mean and min–max dSPM envelope across cortical vertices for ERP CORE N170 Face minus Car:

>>> import brainplot as bp
>>> stc = bp.datasets.n170_source()["surface"]
>>> fig = bp.source.envelope(stc, ylabel="dSPM")
""",
    "source.envelope_waveform": """
Plot a source-space activity envelope beside a sensor-space ERP waveform.

Places :func:`brainplot.source.envelope` on the left and :func:`brainplot.erp.waveform` on the right. When the two
inputs have different time spans, both panels are cropped to their overlapping time range (or raise ``ValueError`` if
they do not overlap).

Parameters
----------
stc : mne.SourceEstimate
    Cortical source estimate drawn in the left panel.
evoked : mne.Evoked | dict
    Sensor-space :class:`mne.Evoked` or ``{condition: mne.Evoked}`` mapping drawn in the right panel.
picks : str | list | dict | None
    Channels for the ERP waveform panel. If ``"auto"`` (default), selects the posterior-most midline channel (e.g. Pz)
    or the channel with the largest mean response.
%(mask_window)s
%(mask_title)s
colors : list of color | dict | None
    One matplotlib colour per condition in the ERP waveform panel, in order or by condition name.
%(style)s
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
brainplot.source.envelope : Standalone source activity envelope.
brainplot.erp.waveform : Standalone sensor-space ERP waveform.
brainplot.source.traces : Individual ROI source time courses.

Notes
-----
%(parts_list)s

Examples
--------
Face minus Car dSPM envelope beside PO7/PO8/P7/P8 ERP waveforms:

>>> import brainplot as bp
>>> stc = bp.datasets.n170_source()["surface"]
>>> evs = bp.datasets.n170_average()
>>> fig = bp.source.envelope_waveform(
...     stc,
...     {"Face": evs["Face"], "Car": evs["Car"]},
...     picks=["PO7", "PO8", "P7", "P8"],
...     mask_window=(0.11, 0.15),
...     mask_title="N170",
... )
""",
    "ica.topomap": """
Plot scalp topographies of fitted ICA components in a grid.

Components listed in ``ica.exclude`` are dimmed, framed with a dashed border, and labelled ``(excl)``. Because ICA
component scale is arbitrary, each map is normalised to its own maximum absolute weight unless ``vlim`` is given.

Parameters
----------
ica : mne.preprocessing.ICA
    Fitted MNE ICA object with ``get_components()`` and ``info``. Raises ``TypeError`` if not an ICA object or
    ``ValueError`` if unfitted.
picks : int | sequence of int | None
    Component index or indices to plot. If None (default), plots all components.
ncols : int
    Number of columns in the component grid. Defaults to 5.
nrows : int | None
    Number of rows in the component grid. If None (default), computed from ``len(picks)`` and ``ncols``. Raises
    ``ValueError`` if ``nrows * ncols`` is smaller than the number of selected components.
%(vlim)s
%(cmap)s
%(sensors)s
%(ax)s
%(subfig)s
%(cax)s
%(style)s
**kwargs
    Post-plot options (``title``, ``caption``, ``save``, ``size_mm``) and style overrides. Unknown names raise
    ``TypeError``.

%(returns)s

See Also
--------
brainplot.ica.topomap_erpimage_psd_variance : Four-panel diagnostic sheet for one ICA component.
brainplot.topo.topomap : General scalp topography plot.

Examples
--------
All 12 FastICA components from the ERP CORE N170 single-subject trials:

>>> import brainplot as bp
>>> ica = bp.datasets.n170_ica()
>>> fig = bp.ica.topomap(ica)

Six components in three columns with one component marked excluded:

>>> ica_ex = ica.copy()
>>> ica_ex.exclude = [4]
>>> fig = bp.ica.topomap(ica_ex, picks=[0, 1, 2, 3, 4, 5], ncols=3)
""",
    "ica.topomap_erpimage_psd_variance": """
Plot a four-panel diagnostic property sheet for one ICA component.

Shows the component scalp topography (top left), standardised single-trial epoch activity image (top right), Welch
power spectral density in dB (bottom left), and per-epoch variance (bottom right).

Parameters
----------
ica : mne.preprocessing.ICA
    Fitted MNE ICA object.
inst : mne.Epochs | mne.io.Raw
    Epoched or continuous recording from which single-trial activity, PSD, and epoch variance are computed via
    ``ica.get_sources(inst)``. Continuous ``Raw`` data are split into 2-second segments. Raises ``ValueError`` if
    None or ``TypeError`` for other types.
picks : int | sequence of int | None
    Single component index to inspect. Defaults to ``0`` when None. Passing more than one component raises
    ``ValueError``.
%(cmap)s
%(sensors)s
%(style)s
psd_fmin : float
    Lower frequency bound in Hz for the PSD panel. Defaults to 0.0.
psd_fmax : float | None
    Upper frequency bound in Hz for the PSD panel. If None (default), uses ``min(45.0, sfreq / 2)``.
%(style_mode)s
%(size_mm)s
%(title)s
xlabel : None
    Not supported because the figure has four panels; passing a non-None value raises ``ValueError``.
ylabel : None
    Not supported because the figure has four panels; passing a non-None value raises ``ValueError``.
xlim : tuple of float | None
    Time range ``(tmin, tmax)`` in seconds for the epoch-activity image panel. If None (default), full epoch range.
ylim : None
    Not supported because the figure has four panels; passing a non-None value raises ``ValueError``.
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.ica.topomap : Multi-component ICA scalp map grid.
brainplot.erp.erpimage : Standalone single-trial ERP image.
brainplot.tfr.psd : Standalone power spectral density plot.

Notes
-----
Also available under the alias ``bp.ica.properties``. Component activations are z-scored across all epochs before
drawing the epoch image so the colour scale is centred and never flat.

%(parts_list)s

Examples
--------
Diagnostic sheet for component 0 of the ERP CORE N170 single-subject trials:

>>> import brainplot as bp
>>> ica = bp.datasets.n170_ica()
>>> trials, _ = bp.datasets.n170_trials()
>>> fig = bp.ica.topomap_erpimage_psd_variance(ica, trials, picks=0, psd_fmax=20)
""",
    "eye.scanpath": """
Plot an eye-movement scanpath: ordered fixations linked by saccade lines.

Draws each fixation as a circle whose area is proportional to its duration, connected in temporal order. When there
are at most 40 fixations, each dot is numbered in sequence.

Parameters
----------
data : pandas.DataFrame | dict
    Event table with one row per fixation in temporal order, or ``{condition: table}`` for one panel per condition.
%(style)s
%(screen)s
%(eye_xy_dur)s
%(background)s
%(areas)s
%(ax)s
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
brainplot.eye.fixations : Smoothed fixation-duration heat map over the screen.
brainplot.eye.position : Horizontal and vertical gaze position over time.
brainplot.eye.saccades : Saccade main sequence (peak velocity vs amplitude).

Notes
-----
%(parts_list)s

Examples
--------
With an invented table of fixations on a 1920 × 1080 screen:

>>> import pandas as pd
>>> import brainplot as bp
>>> fix = pd.DataFrame({"x": [420, 880, 1260, 960], "y": [340, 410, 520, 680], "duration": [210, 340, 180, 420]})
>>> fig = bp.eye.scanpath(fix, screen=(1920, 1080))
""",
    "eye.fixations": """
Plot a smoothed fixation-duration heat map over the screen.

Each fixation contributes a 2-D Gaussian kernel weighted by its duration in seconds (weight 1 at the fixation centre).
When ``background`` is provided, regions with little viewing time fade smoothly to transparent.

Parameters
----------
data : pandas.DataFrame | dict
    Event table with one row per fixation, or ``{condition: table}`` for one panel per condition.
%(vlim)s
%(cmap)s
%(style)s
%(screen)s
%(eye_xy_dur)s
sigma : float | None
    Standard deviation of the Gaussian smoothing kernel in ``screen`` units; must be positive. If None (default),
    uses ``screen[0] / 40``.
%(background)s
%(areas)s
%(ax)s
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
brainplot.eye.scanpath : Ordered fixation dots connected by saccade lines.
brainplot.eye.dwell : Total viewing time per region of interest.

Notes
-----
The colour bar is labelled in seconds of Gaussian-weighted viewing time.

%(parts_list)s

Examples
--------
With an invented table of fixations on a 1920 × 1080 screen:

>>> import pandas as pd
>>> import brainplot as bp
>>> fix = pd.DataFrame({"x": [420, 880, 910, 1260], "y": [340, 410, 430, 520], "duration": [210, 340, 290, 180]})
>>> fig = bp.eye.fixations(fix, screen=(1920, 1080), sigma=80)
""",
    "eye.position": """
Plot horizontal and vertical gaze position over time.

Draws one curve per coordinate channel (default ``("Horizontal", "Vertical")``), leaving gaps at ``NaN`` samples such
as blinks, and optionally shades saccade intervals.

Parameters
----------
data : array-like | dict
    2-D array of shape ``(len(labels), n_times)`` (by default ``(2, n_times)``), or ``{condition: array}`` for one
    panel per condition.
%(times_sec)s
%(time_unit)s
%(colors)s
labels : sequence of str
    Names of the rows of ``data`` shown in the legend. Defaults to ``("Horizontal", "Vertical")``.
%(style)s
saccades : sequence of tuple | None
    List of ``(start, end)`` saccade intervals in seconds to shade behind the traces.
%(ax)s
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
brainplot.eye.scanpath : Spatial fixation path on the screen.
brainplot.eye.saccades : Saccade peak velocity against amplitude.
brainplot.eye.pupil : Pupil size over time.

Notes
-----
%(parts_list)s

Examples
--------
With an invented 2 × 6 gaze trace and one shaded saccade interval:

>>> import numpy as np
>>> import brainplot as bp
>>> times = np.linspace(0.0, 0.5, 6)
>>> xy = np.array([[500.0, 505.0, 720.0, 900.0, 905.0, 902.0], [400.0, 402.0, 410.0, 420.0, 418.0, 419.0]])
>>> fig = bp.eye.position(xy, times=times, saccades=[(0.12, 0.28)])
""",
    "eye.saccades": """
Plot the saccade main sequence: peak velocity against amplitude on log–log axes.

Fits a power law in log–log space using the Theil–Sen median-slope estimator (robust to blink artefacts) and stores
the fitted exponent and velocity at 1° on ``disp.ax._brainplot_stats``.

Parameters
----------
data : pandas.DataFrame | dict
    Event table with one row per saccade, containing at least three saccades with positive finite amplitude (°) and
    peak velocity (°/s).
colors : list of color | dict | None
    One matplotlib colour per ``hue`` group, in order or by group name.
%(style)s
amplitude : str | None
    Column name for saccade amplitude in degrees. If None (default), common EyeLink, Tobii and SMI names are matched.
velocity : str | None
    Column name for peak saccade velocity in degrees per second. If None (default), matched automatically.
hue : str | None
    Column naming a condition or group; draws one colour and one power-law fit per level.
%(ax)s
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
brainplot.eye.position : Gaze position over time with shaded saccades.
brainplot.eye.scanpath : Spatial fixation path on the screen.

Notes
-----
Groups with more than 2000 saccades are fitted on a fixed-seed subsample of 2000 saccades while all points are still
drawn.

%(parts_list)s

Examples
--------
With an invented table of saccades:

>>> import pandas as pd
>>> import brainplot as bp
>>> sac = pd.DataFrame({"amplitude": [1.0, 2.0, 4.0, 8.0, 12.0], "velocity": [95.0, 165.0, 270.0, 410.0, 490.0]})
>>> fig = bp.eye.saccades(sac)
""",
    "eye.pupil": """
Plot pupil size over time for one or more conditions.

Draws the mean pupil trace across participants with optional confidence bands, shaded windows, and significance bars.

Parameters
----------
data : array-like | dict
    1-D ``(n_times,)`` trace, 2-D ``(n_subjects, n_times)`` array, or ``{condition: array}`` mapping.
%(times_sec)s
%(mask_window)s
%(mask_title)s
ci : float | bool | "se" | None
    Error band around the mean for 2-D ``(n_subjects, n_times)`` inputs: a confidence level in ``(0, 1)``, True
    (0.95), or ``"se"``. If None (default), no band.
mask : array-like of bool | list of tuple | tuple | dict | None
    Significant time points marked with a bar below the curves: boolean mask, ``(start, stop)`` intervals in seconds,
    an MNE cluster test result, or ``{condition: mask}``.
%(alpha)s
%(time_unit)s
baseline : float | None
    Horizontal reference line value. Defaults to 0.0; set to None to omit it.
%(colors)s
%(style)s
%(linestyles)s
ylabel : str | None
    Name of the y axis. Defaults to ``"Pupil size (a.u.)"``.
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
brainplot.eye.looks : Proportion of looks to each area over time.
brainplot.eye.position : Gaze position over time.
brainplot.stats.timecourse : General time-course plot.

Notes
-----
%(parts_list)s

%(ref_cousineau_morey)s

Examples
--------
With invented pupil traces for two conditions across three participants:

>>> import numpy as np
>>> import brainplot as bp
>>> times = np.linspace(-0.2, 1.0, 7)
>>> dark = np.array([[0.0, 0.1, 0.3, 0.5, 0.4, 0.3, 0.2], [0.0, 0.2, 0.4, 0.6, 0.5, 0.4, 0.3], [0.0, 0.1, 0.2, 0.4, 0.3, 0.2, 0.1]])
>>> light = np.array([[0.0, -0.1, -0.2, -0.3, -0.2, -0.1, 0.0], [0.0, -0.1, -0.3, -0.4, -0.3, -0.2, -0.1], [0.0, 0.0, -0.1, -0.2, -0.1, 0.0, 0.0]])
>>> fig = bp.eye.pupil({"Dark": dark, "Light": light}, times=times, ci=0.95)
""",
    "eye.looks": """
Plot the proportion of looks to each area of interest over time (visual-world paradigm).

Draws one mean proportion curve per area across participants, with optional confidence bands, significance bars, and
a horizontal chance line.

Parameters
----------
data : dict
    ``{area: array}`` mapping where each value is a 1-D ``(n_times,)`` or 2-D ``(n_subjects, n_times)`` array of
    proportions in ``[0, 1]``. Values outside ``[0, 1]`` raise ``ValueError``.
%(times_sec)s
ci : float | bool | "se" | None
    Error band around the mean for 2-D ``(n_subjects, n_times)`` inputs: a confidence level in ``(0, 1)``, True
    (0.95), or ``"se"``. If None (default), no band.
mask : array-like of bool | list of tuple | tuple | dict | None
    Significant time points marked below the curves: boolean mask, ``(start, stop)`` intervals in seconds, an MNE
    cluster test result, or ``{area: mask}``.
%(alpha)s
%(time_unit)s
colors : list of color | dict | None
    One matplotlib colour per area, in order or by area name.
%(style)s
chance : float | None
    Reference proportion expected by chance, drawn as a horizontal dashed line. If None (default), omitted.
%(ax)s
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
brainplot.eye.pupil : Pupil size over time.
brainplot.eye.dwell : Total viewing time per area of interest.

Notes
-----
%(parts_list)s

Examples
--------
With invented look proportions for two areas across three participants:

>>> import numpy as np
>>> import brainplot as bp
>>> times = np.linspace(0.0, 0.8, 5)
>>> target = np.array([[0.2, 0.3, 0.6, 0.7, 0.8], [0.2, 0.4, 0.5, 0.7, 0.7], [0.3, 0.3, 0.5, 0.6, 0.8]])
>>> distractor = np.array([[0.2, 0.2, 0.2, 0.1, 0.1], [0.3, 0.2, 0.2, 0.2, 0.1], [0.2, 0.3, 0.2, 0.2, 0.1]])
>>> fig = bp.eye.looks({"Target": target, "Distractor": distractor}, times=times, chance=0.25, ci="se")
""",
    "eye.dwell": """
Plot viewing (dwell) time per area of interest as individual points with mean and confidence interval.

Each participant's value is plotted beside the category mean and error bar (default 95%% CI), with the y axis labelled
``"Dwell time (ms)"`` by default.

Parameters
----------
data : pandas.DataFrame | dict
    Long-format table with columns for area, dwell time, and optional hue/subject, or ``{area: values}`` mapping.
ci : float | bool | "se" | None
    Error bar around each mean: True (default, 95%% CI), a confidence level in ``(0, 1)``, ``"se"``, or False/None to
    omit error bars.
colors : list of color | dict | None
    One matplotlib colour per category (or per ``hue`` level when ``hue`` is active), in order or by name.
%(style)s
%(behavior_table_args)s
show_points : bool
    If True (default), plot individual observations jittered behind the mean and error bar.
%(p_values_stars)s
%(ax)s
%(split)s
%(factors)s
%(within_cm)s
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
brainplot.eye.regions : Reading time across text regions and conditions.
brainplot.eye.fixations : Spatial fixation-duration heat map.
brainplot.behavior.points : General point-and-CI summary plot.

Notes
-----
%(parts_list)s

%(ref_cousineau_morey)s

Examples
--------
With an invented table of dwell times per area of interest:

>>> import pandas as pd
>>> import brainplot as bp
>>> dwell = pd.DataFrame({
...     "subject": ["s1", "s2", "s3", "s1", "s2", "s3"],
...     "area": ["Face", "Face", "Face", "Object", "Object", "Object"],
...     "dwell_ms": [420, 480, 450, 260, 310, 290],
... })
>>> fig = bp.eye.dwell(dwell, x="area", y="dwell_ms")
""",
    "eye.regions": """
Plot reading-time measures across ordered text regions by condition.

Draws condition means joined across regions with error bars (default 95%% CI) and the y axis labelled
``"Reading time (ms)"`` by default.

Parameters
----------
data : pandas.DataFrame
    Long-format table with columns for text region (``x``), reading measure (``y``), and condition (``hue``).
ci : float | bool | "se" | None
    Error bar around each mean: True (default, 95%% CI), a confidence level in ``(0, 1)``, ``"se"``, or False/None to
    omit error bars.
colors : list of color | dict | None
    One matplotlib colour per ``hue`` level, in order or by name.
%(style)s
%(behavior_table_args)s
show_points : bool
    If True, plot individual observations behind the condition lines. Defaults to False for ``eye.regions``.
%(p_values_stars)s
%(ax)s
%(split)s
%(factors)s
%(within_cm)s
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
brainplot.eye.dwell : Dwell time per area of interest with individual points.
brainplot.behavior.interaction : General interaction plot.

Notes
-----
Requires a DataFrame with at least two factors (``x`` and ``hue``).

%(parts_list)s

%(ref_cousineau_morey)s

Examples
--------
With an invented table of reading times across three text regions and two conditions:

>>> import pandas as pd
>>> import brainplot as bp
>>> reading = pd.DataFrame({
...     "subject": ["s1", "s2", "s1", "s2", "s1", "s2", "s1", "s2", "s1", "s2", "s1", "s2"],
...     "region": ["Pre", "Pre", "Target", "Target", "Spill", "Spill"] * 2,
...     "condition": ["Expected"] * 6 + ["Unexpected"] * 6,
...     "gaze_ms": [240, 260, 280, 300, 250, 270, 245, 255, 360, 390, 310, 330],
... })
>>> fig = bp.eye.regions(reading, x="region", y="gaze_ms", hue="condition")
""",
    "decoding.decoding": """
Plot time-resolved MVPA decoding performance over time.

Draws one or more decoding curves with a horizontal chance line, optional confidence bands across participants or
folds, and significance bars below the curves.

Parameters
----------
data : array-like | dict
    Either the 1-D ``times`` array in seconds when ``scores`` is passed positionally, a ``scores`` array when
    ``times`` is passed by keyword, or ``{condition: array}`` with ``times=...`` (each value 1-D ``(n_times,)`` or
    2-D ``(n_subjects, n_times)``).
scores : array-like | None
    1-D ``(n_times,)`` or 2-D ``(n_curves, n_times)`` / ``(n_subjects, n_times)`` decoding scores when ``data`` is
    ``times``. For a 2-D plain array without ``ci`` or ``stat_test``, ``labels`` is required to disambiguate
    conditions from participants.
ci : float | bool | "se" | array-like | None
    Error band around the curve: True (0.95), a confidence level in ``(0, 1)``, ``"se"`` (collapsing 2-D subject
    arrays to their mean), or a precomputed non-negative half-width array matching ``scores``. If None (default), no
    band (unless ``stat_test`` collapses a 2-D array, in which case ``"se"`` is added).
mask : array-like of bool | list of tuple | tuple | None
    Significant time points marked as horizontal bars below the curves: a 1-D or 2-D boolean mask, ``(start, stop)``
    intervals in seconds, or an MNE cluster test result.
%(alpha)s
%(time_unit)s
%(colors)s
labels : str | list of str | None
    Legend names for the curves. Length must match the number of curves.
%(style)s
chance : float | None
    Theoretical chance level drawn as a horizontal dashed reference line and used as the null value for
    ``stat_test``. Defaults to 0.5; set to None to omit the line.
metric : str | None
    Metric name shown in the y-axis label as ``"Decoding (<metric>)"``. Defaults to ``"AUC"``. With the default
    AUC and ``chance=0.5``, values above 1 raise ``ValueError`` to guard against unscaled percentages.
%(band_label)s
%(ax)s
stat_test : bool | "fdr" | "bonferroni" | "uncorrected" | "none" | "ttest" | None
    Run a one-sample t test against ``chance`` across rows of a 2-D ``(n_subjects, n_times)`` score array and mark
    significant times. True selects ``"fdr"``. Defaults to None.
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
brainplot.decoding.generalization : Train-time by test-time temporal generalization matrix.
brainplot.decoding.confusion : Row-normalised class confusion matrix.

Notes
-----
%(parts_list)s

%(ref_cousineau_morey)s

Examples
--------
Cross-subject Face vs Car ROC AUC from ERP CORE N170 with permutation significance mask:

>>> import brainplot as bp
>>> dec = bp.datasets.n170_decoding()
>>> fig = bp.decoding.decoding(dec["times"], dec["face_car"].mean(axis=0), chance=0.5, mask=dec["face_car_sig"])
""",
    "decoding.generalization": """
Plot a 2-D MVPA temporal generalization matrix (train time × test time).

Draws a square colour-coded matrix with a dashed diagonal, dotted stimulus-onset lines at 0 s, a colour bar, and
optional significance contours.

Parameters
----------
data : array-like | dict
    Either the 1-D ``times`` array in seconds when ``scores`` is passed positionally, or the ``scores`` matrix when
    ``times`` is passed by keyword.
scores : array-like | None
    Square 2-D ``(n_times, n_times)`` matrix indexed ``[train_idx, test_idx]`` or 3-D
    ``(n_subjects, n_times, n_times)`` array (averaged across axis 0). Requires at least 2 time points.
mask : array-like of bool | tuple | None
    Optional ``(n_times, n_times)`` boolean mask or MNE cluster test result drawn as black stepped contours.
%(alpha)s
%(vlim)s
%(cmap)s
%(time_unit)s
%(style)s
chance : float | None
    Chance level used to centre the default symmetric diverging colour scale. Defaults to 0.5.
metric : str | None
    Metric label written beside the colour bar. Defaults to ``"AUC"``. With the default AUC and ``chance=0.5``,
    values above 1 raise ``ValueError``.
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
brainplot.decoding.decoding : Diagonal 1-D decoding time course.
brainplot.decoding.confusion : Row-normalised class confusion matrix.

Notes
-----
When ``vlim`` is None, the colour limits are symmetric around ``chance`` rounded up to the nearest 0.05.

%(parts_list)s

Examples
--------
Face vs Car temporal generalization matrix from ERP CORE N170:

>>> import brainplot as bp
>>> dec = bp.datasets.n170_decoding()
>>> fig = bp.decoding.generalization(dec["times"], dec["generalization"], chance=0.5)
""",
    "decoding.confusion": """
Plot a row-normalised class confusion matrix.

Rows represent the true class and columns represent the predicted class. Cell values must be non-negative shares in
``[0, 1]`` whose rows each sum to 1 (or 0 for an empty class); counts or transposed column-normalised matrices raise
``ValueError``.

Parameters
----------
data : array-like | pandas.DataFrame | dict
    Square ``(n_classes, n_classes)`` matrix of row shares (for example ``normalize="true"`` in scikit-learn), or
    ``{condition: matrix}`` for one panel per condition.
scores : None
    Unused positional slot inherited from ``bp.decoding.plot``.
mask : array-like of bool | tuple | None
    Optional ``(n_classes, n_classes)`` boolean mask or MNE cluster result; True cells receive a dark outline.
%(alpha)s
%(vlim)s
%(cmap)s
labels : list of str | None
    Class names applied to both rows and columns. If None (default), uses DataFrame index/columns or ``1..N``.
%(style)s
row_labels : list of str | None
    Explicit row (true class) labels, overriding ``labels``.
col_labels : list of str | None
    Explicit column (predicted class) labels, overriding ``labels``.
annotate : bool | None
    If True, write cell percentages inside every square; if False, omit text. If None (default), annotates when
    labels fit inside the cells.
fmt : str
    Format string for cell annotations. Defaults to ``".0%%"`` for confusion matrices.
square : bool
    If True (default for confusion matrices), keep cells square.
%(ax)s
metric : None
    Not supported by ``confusion``; passing a non-None value raises ``TypeError``.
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
brainplot.decoding.decoding : Time-resolved decoding accuracy over time.
brainplot.decoding.generalization : Temporal generalization matrix.
brainplot.stats.heatmap : General labelled heatmap.

Notes
-----
Default colour limits are ``(0.0, 1.0)`` with a sequential magnitude colormap, ``xlabel="Predicted"``, and
``ylabel="True"``.

%(parts_list)s

Examples
--------
Four-class N170 confusion matrix from ERP CORE:

>>> import brainplot as bp
>>> dec = bp.datasets.n170_decoding()
>>> fig = bp.decoding.confusion(dec["confusion"], labels=dec["labels"])
""",
}
