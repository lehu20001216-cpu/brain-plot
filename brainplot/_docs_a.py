"""Reference texts for behavioral, ERP and scalp figures."""

SHARED: dict[str, str] = {
    "behavior_data": """
data : pandas.DataFrame | dict | array-like
    A table of observations, a dict of one-dimensional arrays keyed by condition, or an array of shape (n_values,) or
    (n_conditions, n_values). Each row of a table counts once, even with repeated trials from one person.""",
    "behavior_ci": """
ci : bool | float | "se" | None
    This plot shows quartiles and does not draw a confidence interval. Defaults to True.""",
    "behavior_colors": """
colors : list of color | dict | None
    One matplotlib color per condition, or per level of ``hue`` when used. Give colors in order or by name. None
    (default) uses the theme.""",
    "behavior_x": """
x : str | None
    Condition column. ``"auto"`` (default) prefers a factor that varies within participants, then one that varies
    between them.""",
    "behavior_y": """
y : str | list of str | None
    Numeric column to plot, in its original units. ``"auto"`` (default) prefers the first floating-point measurement.
    A list gives one panel per measure and requires a separate figure.""",
    "behavior_hue": """
hue : str | None
    Leave at None (default). A second grouping column raises an error. Use ``split`` for separate panels.""",
    "behavior_subject": """
subject : str | list of str | None
    Column or columns identifying each participant. By default, look for ``subject``, ``sub``, ``participant``,
    ``participant_id`` or ``id``.""",
    "behavior_order": """
order : list of str | None
    Conditions to show, from left to right. None (default) keeps their first appearance. For a dict, list the keys in
    display order. Omit for unnamed arrays.""",
    "behavior_hue_order": """
hue_order : list of str | None
    Order of color groups. Leave at None for this single-factor plot.""",
    "behavior_p_values": """
p_values : dict | pandas.DataFrame | None
    Draw brackets for supplied p values. Give ``{("A", "B"): 0.02}`` or a table with columns ``a``, ``b``, ``p``. For
    separate panels, use keys such as ``("Group 1", "A", "B")``. None (default) adds no brackets.""",
    "behavior_stars": """
stars : bool
    Label brackets with stars instead of numeric p values. Defaults to False.""",
    "behavior_split": """
split : str | int | list | False | None
    Make panels for one factor or rows and columns for two. Use table columns or positions in slash-separated keys,
    starting at zero. ``"auto"`` (default) uses remaining table factors, preferring a group column. False or None
    disables this. When splitting, omit ``ax`` and ``title``.""",
    "behavior_xlim": """
xlim : tuple of float | None
    Horizontal limits in axis units. Categories start at zero. None (default) fits the data.""",
    "behavior_ylim": """
ylim : tuple of float | None
    Vertical limits in axis units. None (default) fits the data.""",
    "box_hue": """
hue : str | None
    Column whose levels appear side by side within each condition. None (default) uses one color per condition.""",
    "box_hue_order": """
hue_order : list of str | None
    Levels of ``hue`` in display order. None (default) keeps their first appearance.""",
    "bar_data": """
data : pandas.DataFrame | dict | array-like
    A table of observations, a dict of one-dimensional arrays keyed by condition, or an array of shape (n_values,) or
    (n_conditions, n_values). With participant identifiers, repeated rows are averaged within each participant and
    plotted cell.""",
    "bar_ci": """
ci : bool | float | "se" | None
    Error bars about the mean. True (default) gives a 95% confidence interval. A number between 0 and 1 sets its
    level. ``"se"`` shows one standard error on either side. False or None omits the interval.""",
    "behavior_show_points": """
show_points : bool
    Show individual observations as dots, offset horizontally to reduce overlap. Defaults to True.""",
    "behavior_within": """
within : bool | None
    For a table, True removes differences between people from the error bars [1]_ [2]_. Each person must occur in at
    least two cells. None (default) keeps these differences.""",
    "histogram_data": """
data : pandas.DataFrame | dict | array-like
    A table, a dict of named vectors or an array of shape (n_values,) or (n_groups, n_values). A matrix must have at
    least as many columns as rows. Each observation counts once.""",
    "histogram_x": """
x : str | None
    Numeric column of observations, in the units recorded. ``"auto"`` (default) prefers the first floating-point
    measurement.""",
    "histogram_hue": """
hue : str | False | None
    Column defining the groups. ``"auto"`` (default) looks for a factor varying within people. False or None pools
    the rows in each panel.""",
    "histogram_xlim": """
xlim : tuple of float | None
    Horizontal limits in axis units. None (default) fits the data.""",
    "behavior_bins": """
bins : int | str | array-like
    Histogram bin specification. This unbinned plot does not use it. Defaults to ``"auto"``.""",
    "behavior_mask_title": """
mask_title : str | list of str | None
    Label above each shaded interval. None (default) leaves the intervals unnamed.""",
    "quantiles_ci": """
ci : bool | float | "se" | None
    Band around the mean of at least two participants. True gives a 95% confidence interval, a number between 0 and
    1 sets its level, and ``"se"`` gives one standard error on either side. None (default) draws no band.""",
    "behavior_alpha": """
alpha : float
    Mark clusters with p values below this threshold. Defaults to 0.05.""",
    "behavior_baseline": """
baseline : float | None
    Draw a horizontal reference at this value in displayed units. Defaults to zero. None omits the line.""",
    "behavior_band_label": """
band_label : str | None
    Description of the band for the caption. None (default) uses the description inferred from ``ci``.""",
    "erp_times": """
times : array-like of float | None
    Strictly increasing sample times in seconds, one per column. Required for arrays. MNE objects supply their own.""",
    "erp_unit": """
unit : "V" | "mV" | "uV" | "µV" | None
    Unit of array values, required for arrays. Leave unset for MNE objects, which store volts. The plot shows
    microvolts.""",
    "erp_show_gfp": """
show_gfp : bool
    If True (default), add global field power, the standard deviation across the selected channels at each sample.""",
    "erp_xlim": """
xlim : tuple of float | None
    First and last time to show in seconds. None (default) shows the full recording.""",
    "erp_cmap": """
cmap : str | matplotlib.colors.Colormap | None
    Color map for the scalp maps. None (default) uses the active style.""",
    "erp_sensors": """
sensors : bool | str | None
    Show or hide sensor locations, or give a matplotlib marker format. None (default) uses the active style.""",
    "erp_mask_window": """
mask_window : tuple of float | list of tuple | None
    Interval ``(start, stop)`` in seconds to shade, or a list of intervals. None (default) leaves the background
    clear.""",
    "erp_mask": """
mask : array-like of bool | list of tuple | tuple | dict | None
    Mark samples with a bar. Give one boolean per sample, intervals in seconds, or an MNE cluster result. For several
    curves, a dict can specify a mask per curve. None (default) draws no bar.""",
    "erp_labels": """
labels : dict | None
    Rename conditions with ``{old_name: new_name}``. By default keep the original names.""",
    "erp_combine": """
combine : "mean" | None
    Use ``"mean"`` to average all EEG channels when no electrodes are named or when selecting the EEG channel type.
    Defaults to None.""",
    "erp_component": """
component : str | None
    Name of a component for an unnamed window, such as ``"N170"``. None (default) supplies no name.""",
    "erp_cond_labels": """
cond_labels : dict | None
    Display names keyed by condition. None (default) keeps the condition names.""",
    "erp_group_labels": """
group_labels : dict | None
    Display names keyed by group. None (default) keeps the group names.""",
    "erp_parts": """
parts : dict | None
    Style panels by name, for example ``{"waveform": {"line": {"width": 2}}}``. A suffix such as ``"topomap.2"``
    selects the second map. None (default) uses the active style.""",
    "erp_data": """
data : mne.Epochs | array-like | dict
    Epochs or a finite matrix of shape (n_trials, n_times) with ``times`` and ``unit``. A dict groups trials by
    condition.""",
    "erp_picks": """
picks : str | list | None
    Electrodes to average within each trial of an Epochs object. ``"auto"`` (default) chooses Pz, then Cz, then Fz in
    order of availability. If none is present, it chooses the channel with the largest standard deviation over time
    in the overall mean.""",
    "erp_vlim": """
vlim : tuple of float | None
    Increasing color limits in microvolts or arbitrary units. None (default) uses symmetric limits covering the image
    after smoothing.""",
    "erpimage_cmap": """
cmap : str | matplotlib.colors.Colormap | None
    Color map for trial amplitudes. None (default) uses the diverging ERP color map.""",
    "erpimage_unit": """
unit : str | None
    Arrays require ``"V"``, ``"mV"``, ``"uV"``, ``"µV"`` or ``"a.u."``. Voltages appear in microvolts. For epochs,
    omit this argument or give ``"V"``.""",
    "erp_sort_by": """
sort_by : array-like | str | None
    One finite value per trial, sorted in ascending order from bottom to top. A metadata column name drops trials
    with missing values and converts milliseconds to seconds if the median absolute value exceeds 10. None (default)
    keeps the input order.""",
    "erp_overlay_times": """
overlay_times : array-like | None
    Event latencies in seconds, one per trial in the original order. They follow the rows after sorting and take
    precedence over ``sort_by`` for the overlay.""",
    "erp_show_sort_curve": """
show_sort_curve : bool | None
    Show or hide the latency curve. None (default) shows ``overlay_times`` if supplied, otherwise the sort values
    when all fall within the epoch extended by 15% of its duration at either end.""",
    "erp_sigma": """
sigma : float | None
    Standard deviation in trials of Gaussian smoothing across neighboring rows after sorting. None (default) uses the
    smaller of 3 and the trial count divided by 25. Zero disables smoothing.""",
    "a_within_refs": """
.. [1] Cousineau, D. (2005). Confidence intervals in within-subject designs: A simpler solution to Loftus and Masson's
   method. *Tutorials in Quantitative Methods for Psychology*, 1(1), 42–45. https://doi.org/10.20982/tqmp.01.1.p042
.. [2] Morey, R. D. (2008). Confidence intervals from normalized data: A correction to Cousineau (2005). *Tutorials in
   Quantitative Methods for Psychology*, 4(2), 61–64. https://doi.org/10.20982/tqmp.04.2.p061""",
}

FIGURES: dict[str, str] = {
    "behavior.raincloud": """
Plot individual observations beside a smoothed distribution.

Each dot on the left represents one value. The line spans the middle half of the values and the central dot marks the
median. The half violin shows a Gaussian density estimate for at least three values with nonzero spread.

Parameters
----------
%(behavior_data)s
%(behavior_ci)s
%(behavior_colors)s
%(style)s
%(behavior_x)s
%(behavior_y)s
%(behavior_hue)s
%(behavior_subject)s
%(behavior_order)s
%(behavior_hue_order)s
show_points : bool
    The raincloud always includes individual dots. The default is True.
%(behavior_p_values)s
%(behavior_stars)s
%(ax)s
%(behavior_split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(behavior_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.violin : Compare densities and medians.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.raincloud(rt, x="condition", y="response_time", ylabel="Response time (ms)")
""",
    "behavior.violin": """
Compare distributions with violin plots.

Width shows the estimated density at each value. The central line joins the first and third quartiles. The dot marks
the median.

Parameters
----------
%(behavior_data)s
%(behavior_ci)s
%(behavior_colors)s
%(style)s
%(behavior_x)s
%(behavior_y)s
%(behavior_hue)s
%(behavior_subject)s
%(behavior_order)s
%(behavior_hue_order)s
show_points : bool
    The violin shows a median dot only, regardless of this setting. Defaults to True.
%(behavior_p_values)s
%(behavior_stars)s
%(ax)s
%(behavior_split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(behavior_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.raincloud : Show observations alongside their density.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.violin(rt, x="condition", y="response_time", ylabel="Response time (ms)")
""",
    "behavior.box": """
Compare medians and the spread of observations with box plots.

The box spans the middle half of the values. Its line marks the median. By default, whiskers reach the outermost
observations within 1.5 interquartile ranges of the box.

Parameters
----------
%(behavior_data)s
%(behavior_ci)s
%(behavior_colors)s
%(style)s
%(behavior_x)s
%(behavior_y)s
%(box_hue)s
%(behavior_subject)s
%(behavior_order)s
%(box_hue_order)s
show_points : bool
    True (default) shows every observation. False shows only observations beyond the whiskers as dots.
%(behavior_p_values)s
%(behavior_stars)s
%(ax)s
%(behavior_split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(behavior_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.raincloud : Show observations alongside their density.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.box(rt, x="condition", y="response_time", ylabel="Response time (ms)")
""",
    "behavior.bar": """
Plot condition means as bars from zero.

Each dot represents one participant when the table identifies people, or one observation otherwise. Error bars show
95%% confidence intervals by default.

Parameters
----------
%(bar_data)s
%(bar_ci)s
%(behavior_colors)s
%(style)s
%(behavior_x)s
%(behavior_y)s
%(box_hue)s
%(behavior_subject)s
%(behavior_order)s
%(box_hue_order)s
%(behavior_show_points)s
%(behavior_p_values)s
%(behavior_stars)s
%(ax)s
%(behavior_split)s
%(factors)s
%(behavior_within)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(behavior_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.points : Show individual values and means.

Notes
-----
%(parts_list)s

References
----------
%(a_within_refs)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.bar(rt, x="condition", y="response_time", ylabel="Response time (ms)")
""",
    "behavior.points": """
Plot observations alongside the mean and its confidence interval.

Small dots show individual values. The larger marker shows the mean. With a participant column, each person
contributes one value per cell.

Parameters
----------
%(bar_data)s
%(bar_ci)s
%(behavior_colors)s
%(style)s
%(behavior_x)s
%(behavior_y)s
hue : str | False | None
    Column for side-by-side estimates in different colors. ``"auto"`` (default) looks for another factor varying
    within people. False or None disables grouping by color.
%(behavior_subject)s
%(behavior_order)s
%(box_hue_order)s
%(behavior_show_points)s
%(behavior_p_values)s
%(behavior_stars)s
%(ax)s
%(behavior_split)s
%(factors)s
%(behavior_within)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(behavior_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.paired : Connect values from the same participant.

Notes
-----
%(parts_list)s

References
----------
%(a_within_refs)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.points(rt, x="condition", y="response_time", ylabel="Response time (ms)")
""",
    "behavior.paired": """
Join the observations of each participant across conditions.

A line joins dots from the same person. Larger markers show condition means with 95%% confidence intervals by
default.

Parameters
----------
data : pandas.DataFrame | dict | array-like
    At least two conditions. Give a table with participant identifiers, a dict of equal-length vectors or an array of
    shape (n_conditions, n_participants). Keep participants in the same order. In a dict, use NaN for missing
    observations. Repeated table rows are averaged per person and cell.
ci : bool | float | "se" | None
    Error bars about the mean. True (default) gives a 95%% confidence interval. A number between 0 and 1 sets its
    level. ``"se"`` shows one standard error on either side. False or None omits both the mean and the interval.
%(behavior_colors)s
%(style)s
%(behavior_x)s
%(behavior_y)s
%(behavior_hue)s
%(behavior_subject)s
%(behavior_order)s
%(behavior_hue_order)s
show_points : bool
    Participant dots are always drawn. Defaults to True.
%(behavior_p_values)s
%(behavior_stars)s
%(ax)s
annotate_stats : bool | None
    If True, report a paired t test. This requires exactly two conditions. By default no test is run.
nonparametric : bool | None
    Use the Wilcoxon signed-rank test when ``annotate_stats=True``. Defaults to the paired t test.
%(behavior_split)s
%(factors)s
%(behavior_within)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(behavior_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.points : Show individual values and means.

Notes
-----
%(parts_list)s

References
----------
%(a_within_refs)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.paired(rt, x="condition", y="response_time", ylabel="Response time (ms)")
""",
    "behavior.interaction": """
Plot means for two crossed factors.

Each line joins the means of one color group across the horizontal axis. Small dots show individual values. Error
bars show 95%% confidence intervals by default.

Parameters
----------
data : pandas.DataFrame
    A table with a numeric measure and two distinct factors. Repeated observations of a participant are averaged
    within each cell when the table identifies people.
%(bar_ci)s
%(behavior_colors)s
%(style)s
%(behavior_x)s
%(behavior_y)s
hue : str
    Column defining the lines. ``"auto"`` (default) looks for a second factor within participants, then a factor
    between participants. A second factor is required.
%(behavior_subject)s
order : list of str | None
    Conditions to show, from left to right. None (default) keeps their first appearance.
%(box_hue_order)s
show_points : bool
    Show a dot for each observed value, offset from the line by color group. Defaults to True.
%(behavior_p_values)s
%(behavior_stars)s
%(ax)s
%(behavior_split)s
%(factors)s
%(behavior_within)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(behavior_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.points : Show individual values and means.

Notes
-----
%(parts_list)s

References
----------
%(a_within_refs)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> rt[["object", "image"]] = rt.condition.str.split("/", expand=True)
>>> fig = bp.behavior.interaction(rt.drop(columns="condition"), x="object", hue="image",
...                               y="response_time", ylabel="Response time (ms)")
""",
    "behavior.histogram": """
Count observations in intervals shared by all groups.

Each bar counts the values of one group in that interval. Bars for different groups overlap.

Parameters
----------
%(histogram_data)s
%(behavior_colors)s
%(style)s
%(histogram_x)s
%(histogram_hue)s
bins : int | str | array-like
    Number of intervals, increasing bin edges in data units, or a rule for ``numpy.histogram_bin_edges``. The default
    ``"auto"`` chooses edges from the pooled values.
%(ax)s
%(behavior_split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(histogram_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.ecdf : Compare cumulative probabilities.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.histogram(rt, x="response_time", hue="condition", bins=12)
""",
    "behavior.ecdf": """
Plot the empirical cumulative distribution of each group.

At each observed value the step height is the fraction of observations less than or equal to that value.

Parameters
----------
%(histogram_data)s
%(behavior_colors)s
%(style)s
%(histogram_x)s
%(histogram_hue)s
%(behavior_bins)s
%(ax)s
%(behavior_split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(histogram_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.histogram : Compare counts in shared intervals.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.ecdf(rt, x="response_time", hue="condition")
""",
    "behavior.qq": """
Compare the ordered observations with quantiles of a standard normal distribution.

Dot number i pairs the ith smallest value with the normal quantile at probability ``(i - 0.5) / n``, counting from
one. The dashed line is a least-squares fit for each group with at least two observations.

Parameters
----------
%(histogram_data)s
%(behavior_colors)s
%(style)s
%(histogram_x)s
%(histogram_hue)s
%(behavior_bins)s
%(ax)s
%(behavior_split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(histogram_xlim)s
%(behavior_ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.histogram : Compare counts in shared intervals.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> rt = bp.datasets.n170_response_times()
>>> fig = bp.behavior.qq(rt, x="response_time", hue="condition")
""",
    "behavior.quantiles": """
Compare response distributions at selected percentiles.

For each participant, subtract the second condition’s percentile from the first condition’s corresponding percentile.
The line shows the mean of these differences in the original measurement units.

Parameters
----------
data : pandas.DataFrame | dict | array-like
    A trial table with both conditions for each person in each color group. A table of participant means is
    insufficient. Alternatively, supply ready-made values of shape (n_percentiles,) or (n_participants,
    n_percentiles), alone or keyed by curve name. These are plotted without subtraction.
times : array-like of float | None
    Increasing percentiles from 0 to 100, at least two, with the largest at least 5. Required for arrays. A table
    defaults to 10, 20, ..., 90.
mask_window : tuple of float | list of tuple | None
    Interval ``(start, stop)`` in percentile units to shade, or a list of intervals. None (default) leaves the
    background clear.
%(behavior_mask_title)s
%(quantiles_ci)s
mask : array-like of bool | list of tuple | tuple | dict | None
    Mark percentiles with a bar. Give one boolean per percentile, intervals in percentile units, or an MNE cluster
    result. For several curves, a dict can specify a mask per curve. None (default) draws no bar.
%(behavior_alpha)s
time_unit : None | "ms" | "s"
    None (default) keeps the horizontal coordinates in percentiles. Time labels apply to time courses only.
%(behavior_baseline)s
%(colors)s
%(style)s
%(linestyles)s
%(ylabel)s
%(behavior_band_label)s
%(ax)s
x : str | None
    Condition column. ``"auto"`` (default) prefers a two-level factor within participants.
%(behavior_y)s
%(behavior_subject)s
hue : str | False | None
    Column defining separate curves. ``"auto"`` (default) looks for another factor within participants. False or None
    pools its levels.
order : list of str | None
    For tables, the two levels in subtraction order. None (default) uses first appearance. For named arrays, the
    order of the curves.
%(behavior_split)s
%(factors)s
within : bool | str | int | list | None
    Adjust the band for repeated measures across curves [1]_ [2]_. Use True for all factors or specify the
    within-participant factors by name or zero-based position. Rows must match across conditions. None (default)
    makes no adjustment. Use this only with a dict of participant arrays.
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
xlim : tuple of float | None
    First and last percentile to show. None (default) uses the supplied range.
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.behavior.ecdf : Show cumulative probabilities for individual observations.
brainplot.behavior.qq : Compare sample and normal quantiles.

Notes
-----
%(parts_list)s

References
----------
%(a_within_refs)s

Examples
--------
>>> import brainplot as bp
>>> import numpy as np
>>> _, rt = bp.datasets.n170_trials()
>>> p = [10, 25, 50, 75, 90]
>>> fig = bp.behavior.quantiles(np.percentile(rt, p), times=p, ylabel="Response time (s)")
""",
    "erp.butterfly": """
Overlay the ERP traces of individual EEG channels.

Each thin line shows one channel in microvolts. The heavier line shows global field power (GFP).

Parameters
----------
data : mne.Evoked | mne.Epochs | array-like | dict | pandas.DataFrame
    An evoked response, epochs to average, or a matrix of shape (n_channels, n_times). Named conditions or a table of
    evoked responses give separate panels. Participant averages are combined before drawing.
picks : str | int | list | None
    EEG channels by name or index. None (default) uses all good channels in EEG-only data. Select EEG explicitly for
    mixed data. Array selection requires ``info``.
combine : "mean" | None
    Use ``"mean"`` to average epochs across trials. Leave at None (default) for other inputs.
%(erp_times)s
%(erp_unit)s
%(time_unit)s
%(info)s
%(style)s
%(erp_show_gfp)s
%(ax)s
%(split)s
%(factors)s
%(invert_y)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(erp_xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.butterfly_topomap : Link the traces to scalp maps.
brainplot.erp.gfp : Compare global field power across conditions.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()
>>> fig = bp.erp.butterfly(ev["Face"])
""",
    "erp.butterfly_topomap": """
Link individual EEG traces to scalp maps at selected times.

Each map shows the nearest sample, with a common voltage scale. For several conditions, automatic times come from the
global field power (GFP) of their mean.

Parameters
----------
data : mne.Evoked | dict | array-like
    An evoked response with at least two EEG channels and sensor positions, a dict of such responses on the same
    channels and time grid, or a finite array of shape (n_channels, n_times) with ``times``, ``info`` and ``unit``.
picks : list of str | None
    Channels for the traces and GFP peak selection. Keep at least two. None (default) uses all good EEG channels of
    an evoked response. Maps retain the full set of electrodes.
times : "auto" | "peaks" | float | array-like | None
    For evoked responses, give one or more map times in seconds. ``"auto"`` (default) or None selects prominent GFP
    peaks. ``"peaks"`` selects the highest peaks. For arrays, give the time of every sample in seconds. Map times are
    then automatic.
vlim : tuple of float | None
    Lower and upper map limits in microvolts. None (default) uses a symmetric scale across maps.
%(erp_cmap)s
%(erp_unit)s
%(info)s
%(erp_sensors)s
%(style)s
n_peaks : int
    Maximum number of automatic map times. Defaults to 3.
min_peak_distance_ms : float
    Minimum separation of candidate peaks in milliseconds. Defaults to 50.
%(erp_show_gfp)s
%(ylim)s
%(title)s
topomap_args : dict | None
    Additional arguments for the scalp maps, such as ``{"contours": 4}``. These override the corresponding map
    settings. None (default) adds none.
%(invert_y)s
%(style_mode)s
%(size_mm)s
%(xlabel)s
%(ylabel)s
%(erp_xlim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.butterfly : Show the channel traces alone.
brainplot.erp.waveform_topomap : Map time windows beside selected waveforms.

Notes
-----
Peak selection starts at time zero when at least three samples remain. If there are no local peaks, the maximum is
used.

%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()
>>> fig = bp.erp.butterfly_topomap(ev["Face"], times=[0.1, 0.15, 0.25])
""",
    "erp.difference": """
Plot the difference between two evoked responses or show prepared differences.

For two named evoked responses the curve is the first minus the second. For lists, subtraction precedes averaging
across participants.

Parameters
----------
data : mne.Evoked | dict | pandas.DataFrame | array-like
    Give two conditions as a dict of evoked responses or equal-length lists in participant order. Match channels and
    times. A single evoked response, a table from ``brainplot.difference`` or arrays already contain differences.
    Arrays have shape (n_times,) or (n_participants, n_times), alone or keyed by curve name.
picks : str | list | dict | None
    For evoked responses, average the named electrodes or give ``{region: channels}`` for separate panels. ``"auto"``
    (default) uses available Fz, Cz and Pz in separate panels, or the last available one for a single axes.
combine : "mean" | None
    For evoked responses, use ``"mean"`` to average all EEG channels. Omit for prepared arrays.
%(erp_times)s
%(erp_mask_window)s
%(behavior_mask_title)s
%(quantiles_ci)s
%(erp_mask)s
%(behavior_alpha)s
unit : str | None
    Arrays default to microvolts. Give ``"V"`` or ``"mV"`` to convert to microvolts. Very small values without a
    suitable unit raise an error. MNE data are in volts.
%(time_unit)s
baseline : float | None
    Draw a horizontal reference at this value in displayed units. Defaults to zero. None omits the line. For prepared
    arrays only.
%(colors)s
%(erp_labels)s
%(style)s
%(linestyles)s
%(ylabel)s
%(behavior_band_label)s
%(ax)s
%(hue)s
%(split)s
%(factors)s
within : bool | str | int | list | None
    Adjust the band for repeated measures across curves [1]_ [2]_. Use True for all factors or specify the
    within-participant factors by name or zero-based position. Rows must match across conditions. None (default)
    makes no adjustment. For a table, name the repeated factor. For arrays, use a dict of prepared participant
    differences.
%(order)s
%(invert_y)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(erp_xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.difference : Subtract conditions within each participant in a table.
brainplot.erp.waveform : Plot the original conditions.

Notes
-----
For a table with two conditions, the first is taken minus the second. With crossed condition names, the last
two-level factor is used. To choose the comparison explicitly, prepare the table with ``brainplot.difference``.

%(parts_list)s

References
----------
%(a_within_refs)s

Examples
--------
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()
>>> two = {"Face": ev["Face"], "Car": ev["Car"]}
>>> fig = bp.erp.difference(two, picks=["PO7", "PO8"])
""",
    "erp.gfp": """
Plot global field power (GFP) over time.

GFP is the population standard deviation across EEG channels at each sample, in microvolts. With lists of
participants, each curve is the mean of their individual GFP traces.

Parameters
----------
data : mne.Evoked | dict | pandas.DataFrame | array-like
    Use at least two good EEG channels. Give an evoked response, a dict of evoked responses or participant lists, or
    a table of participant evoked responses. A single array is a nonnegative GFP vector or a matrix of shape
    (n_channels, n_times). Arrays in a dict are already GFP, of shape (n_times,) or (n_participants, n_times).
%(erp_times)s
%(erp_mask_window)s
%(behavior_mask_title)s
%(quantiles_ci)s
%(erp_mask)s
%(behavior_alpha)s
unit : str | None
    Unit of array values, ``"V"``, ``"mV"`` or ``"uV"``. Required for a single array. Named GFP arrays default to
    microvolts. Omit for evoked responses.
%(time_unit)s
%(behavior_baseline)s
colors : list of color | dict | None
    One color per named GFP curve, in order or keyed by condition. For one recording with state labels, colors refer
    to states. None (default) uses the active style.
labels : dict | array-like | None
    Rename dict keys with ``{old_name: new_name}``. For one unnamed recording, give one state label per sample to
    color the trace by state. None (default) keeps the original curve.
%(style)s
%(linestyles)s
%(ylabel)s
%(behavior_band_label)s
%(ax)s
%(hue)s
%(split)s
%(factors)s
within : bool | str | int | list | None
    Adjust the band for repeated measures across curves [1]_ [2]_. Use True for all factors or specify the
    within-participant factors by name or zero-based position. Rows must match across conditions. None (default)
    makes no adjustment.
%(order)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(erp_xlim)s
%(ylim)s
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.butterfly : Show the channels contributing to GFP.
brainplot.erp.butterfly_topomap : Show scalp maps at GFP peaks.

Notes
-----
Use named curves for confidence bands, masks, shaded windows and the horizontal reference. A single recording uses
the single-trace GFP renderer.

%(parts_list)s

References
----------
%(a_within_refs)s

Examples
--------
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()
>>> two = {"Face": ev["Face"], "Car": ev["Car"]}
>>> fig = bp.erp.gfp(two)
""",
    "erp.waveform_topomap": """
Plot ERP waveforms and scalp maps of the same conditions.

Each curve shows the mean voltage at the selected electrodes. Each map shows the voltage averaged over a time window
at every electrode.

Parameters
----------
data : mne.Evoked | dict | pandas.DataFrame
    An evoked response, ``{condition: evoked}``, a dict of these dicts keyed by group, or a table of participant
    averages. Use the same conditions in each group and the same channels and times throughout.
picks : str | list of str | dict | None
    Electrode or electrodes to average for each curve. ``"auto"`` (default) chooses Pz, then Cz, then Fz in order of
    availability. If none is present, it chooses the channel with the largest standard deviation over time in the
    overall mean. A dict maps region names to channels for separate waveform rows.
%(erp_combine)s
windows : tuple | list of tuple | dict | None
    Map the mean in ``(start, stop)`` in seconds. Give several windows as ``(start, stop, name)`` triples or ``{name:
    (start, stop)}``. ``"auto"`` (default) or None selects 50 ms around the higher of up to two prominent global
    field power (GFP) peaks in the overall mean.
%(erp_mask_window)s
%(behavior_mask_title)s
%(erp_cmap)s
%(colors)s
%(erp_labels)s
%(style)s
%(erp_component)s
map_placement : "side" | "below" | "inset" | None
    Place maps beside, below or inside the waveform. None (default) chooses between side and below according to
    space. Insets require one region, one window and no ``mask_window``.
overlay : "conditions" | "groups" | None
    Factor to draw as curves in one panel. By default, conditions share a panel, except for inset maps with several
    groups, where the groups share a panel.
%(erp_cond_labels)s
%(erp_group_labels)s
%(linestyles)s
%(erp_xlim)s
gif : path-like | None
    Write an animated GIF and return its path. Use one evoked response or a dict of them. Without ``picks`` the lower
    panel shows channel traces for one recording or GFP for named conditions. Omit ``component``, ``mask_window``,
    ``mask_title``, ``overlay``, ``cond_labels``, ``group_labels``, ``linestyles`` and ``xlim``. None (default) draws
    a still figure.
%(hue)s
%(split)s
%(factors)s
%(order)s
%(invert_y)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(ylim)s
%(caption)s
%(save)s
%(erp_parts)s
%(style_kwargs)s

Returns
-------
brainplot.Display | pathlib.Path
    The figure, or the path to the animation when using ``gif``.

See Also
--------
brainplot.erp.waveform : Show waveforms alone.
brainplot.erp.waveform_topomap_bar : Include participant amplitudes.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()
>>> two = {"Face": ev["Face"], "Car": ev["Car"]}
>>> fig = bp.erp.waveform_topomap(two, picks="PO8", windows=(0.11, 0.15), component="N170")
""",
    "erp.waveform_topomap_bar": """
Plot grand average ERPs, scalp maps and individual window amplitudes.

Each dot is one participant’s mean voltage over the selected electrodes and time window. Bars show the mean across
participants and error bars show its 95%% confidence interval. Maps show the window mean at each electrode.

Parameters
----------
data : pandas.DataFrame | dict
    Participant averages in a table or ``{condition: [evoked, ...]}``, optionally nested by group. Supply at least
    two participants per cell, with matching channels and times. Use at most four waveform panels and six curves per
    panel.
picks : str | list of str | None
    Electrode or electrodes to average for each curve. ``"auto"`` (default) chooses Pz, then Cz, then Fz in order of
    availability. If none is present, it chooses the channel with the largest standard deviation over time in the
    overall mean.
%(erp_combine)s
windows : tuple | list of tuple | dict | None
    Map the mean in ``(start, stop)`` in seconds. Give several windows as ``(start, stop, name)`` triples or ``{name:
    (start, stop)}``. ``"auto"`` (default) or None selects 50 ms around the higher of up to two prominent global
    field power (GFP) peaks in the overall mean. At most four windows.
%(erp_mask_window)s
%(behavior_mask_title)s
%(erp_cmap)s
%(colors)s
%(erp_labels)s
%(style)s
%(erp_component)s
overlay : "conditions" | "groups" | None
    Draw curves for conditions within groups (default) or groups within conditions. Bar colors follow the curves.
%(erp_cond_labels)s
%(erp_group_labels)s
%(linestyles)s
%(erp_xlim)s
%(hue)s
%(split)s
%(factors)s
%(order)s
%(invert_y)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(ylim)s
%(caption)s
%(save)s
%(erp_parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.waveform_topomap : Draw waveforms and maps without bars.
brainplot.behavior.bar : Plot participant values and means.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> table = bp.datasets.n170()
>>> face = table.loc[table.condition == "Face", "evoked"]
>>> car = table.loc[table.condition == "Car", "evoked"]
>>> fig = bp.erp.waveform_topomap_bar({"Face": list(face), "Car": list(car)}, picks="PO8",
...                                   windows={"N170": (0.11, 0.15)})
""",
    "erp.erpimage": """
Show single trials as rows of color.

Each column is a sample time. Color shows the amplitude at the selected electrodes. The optional curve marks an event
such as the response on each trial.

Parameters
----------
%(erp_data)s
%(erp_picks)s
%(erp_combine)s
%(erp_times)s
%(erp_vlim)s
%(erpimage_cmap)s
%(erpimage_unit)s
%(time_unit)s
%(style)s
%(erp_sort_by)s
%(erp_overlay_times)s
%(erp_show_sort_curve)s
%(erp_sigma)s
%(ax)s
cax : matplotlib.axes.Axes | None
    Separate colorbar axes in the same figure as ``ax``. None (default) lets the renderer place the colorbar.
%(split)s
%(factors)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(erp_xlim)s
ylim : tuple of float | None
    Trial numbers to show, starting at one. None (default) shows all trials.
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.erpimage_waveform : Add the average below the trials.

Notes
-----
%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> trials, rt = bp.datasets.n170_trials()
>>> fig = bp.erp.erpimage(trials, picks="PO8", sort_by=rt, overlay_times=rt, sigma=2)
""",
    "erp.erpimage_waveform": """
Plot individual trials above their average waveform.

Color shows the amplitude of each trial over time. The curves below use the original amplitudes, before smoothing
across trials.

Parameters
----------
%(erp_data)s
%(erp_picks)s
%(erp_combine)s
%(erp_times)s
ci : bool | float | "se" | array-like | None
    Band around each trial mean. True gives a 95%% confidence interval, a fraction sets the level, and ``"se"`` shows
    one standard error. An array supplies precomputed half widths per curve and time. False (default) or None draws
    no band.
%(erp_vlim)s
%(erpimage_cmap)s
%(erpimage_unit)s
%(time_unit)s
%(colors)s
%(style)s
%(erp_sort_by)s
%(erp_overlay_times)s
%(erp_show_sort_curve)s
%(erp_sigma)s
cax : None
    Leave unset. This figure creates its own colorbar and rejects external axes.
erp_split : "all" | "extremes"
    Average all trials (default), or average the first and last fifth separately in row order. With fewer than five
    trials, draw one mean. Sort by response time for the fast and slow labels.
%(invert_y)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
%(erp_xlim)s
ylim : tuple of float | None
    Limits of the main vertical axis. None (default) fits the data.
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.erpimage : Show trials alone.
brainplot.erp.waveform : Compare evoked responses.

Notes
-----
For several conditions in one dict, use common electrode and image settings. Sorting, splitting and confidence bands
require one condition per call.

%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> trials, rt = bp.datasets.n170_trials()
>>> fig = bp.erp.erpimage_waveform(trials, picks="PO8", sort_by=rt, erp_split="extremes")
""",
    "topo.electrodes": """
Show EEG electrode locations and highlight regions of interest.

Colored circles identify the selected electrodes. Gray crosses mark bad channels with known positions. These channels
are excluded from the regions.

Parameters
----------
info : mne.Info | mne.Evoked | mne.Epochs | mne.io.Raw | mne.channels.DigMontage | list
    Sensor positions for at least two good EEG channels. For a list of recordings, use the first recording. Other
    channel types are omitted.
rois : dict | list of str | None
    Map region names to nonempty lists of electrode names, or give one unnamed list. Unknown electrodes and
    overlapping regions raise an error. None (default) highlights no region.
names : bool | "rois"
    True (default) labels all electrodes when space permits, falling back to selected electrodes. ``"rois"`` labels
    only selected electrodes. False hides names.
%(ax)s
%(subfig)s
%(style)s
compose : bool
    Reserved for figure composition. Defaults to False and does not change the electrode drawing.
%(title)s
%(caption)s
%(save)s
%(size_mm)s
**kwargs
    Additional style settings for this figure, such as ``font_size=8``.

%(returns)s

See Also
--------
brainplot.topo.topomap : Show measurements at the electrode locations.

Examples
--------
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()
>>> fig = bp.topo.electrodes(ev["Face"], rois={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]})
""",
    "topo.topomap": """
Map measurements at sensor locations on the scalp.

Plot a single sample, a row of samples or mean values in time windows. Conditions and windows share a color scale so
that a color represents the same value across maps.

Parameters
----------
data : mne.Evoked | dict | pandas.DataFrame | array-like | list | mne.time_frequency.Spectrum
    An evoked response, named responses or a table of participant averages. Prepared maps have shape (n_channels,) or
    (n_maps, n_channels) with ``by="time"``. For uncertainty use participant rows or a list of evoked responses. A
    spectrum supplies power by channel and frequency.
second : mne.Info | float | None
    Positional alternative to ``info`` for arrays or a single ``times`` value in seconds. Do not give the same
    argument twice.
picks : str | int | list | None
    Channels by name or zero-based index for sample maps. By default use good channels of the selected type. Select
    at least two with positions. Duplicate or bad channels raise an error.
times : float | array-like | None
    Map centers in seconds. Several times give a row. For prepared maps, times only label the maps. With a list of
    evoked responses and adjacent error maps, a sequence defines one averaging interval and None averages all
    samples.
windows : tuple | list of tuple | dict | None
    Mean voltage over ``(start, stop)`` in seconds, a list of windows with optional third item for the name, or
    ``{name: (start, stop)}``. With no other time selection, ``"auto"`` (default) chooses up to two 50 ms windows
    around prominent peaks of global field power, at least 100 ms apart. Explicit windows require a whole figure.
mask : array-like of bool | None
    Mark sensors in input order. Give shape (n_channels,) or (n_maps, n_channels). For evoked samples, (n_channels,
    n_times) selects the nearest sample even when averaging. Ambiguous shapes raise an error. With ``windows``, use
    one window only. In a window comparison the mask marks the last map.
vlim : tuple of float | None
    Color limits in displayed units. None (default) uses a common symmetric scale for voltage maps.
%(erp_cmap)s
unit : str | None
    Prepared EEG arrays require a unit such as ``"V"``, ``"mV"`` or ``"uV"``. Voltages appear in microvolts. Use
    ``"T"`` for magnetometers and ``"T/m"`` for gradiometers. Evoked responses supply SI values.
bands : bool | dict | list of tuple | None
    Integrate spectral power over frequency bands in Hz. Give True for delta (1–4), theta (4–8), alpha (8–13), beta
    (13–30) and gamma (30–80), ``{name: (low, high)}`` or triples ``(name, low, high)``. Power arrays need shape
    (n_channels, n_freqs), ``freqs`` in Hz and ``info``.
info : mne.Info | None
    Sensor positions in array channel order. Required for prepared arrays. Do not supply alongside an evoked
    response.
%(erp_sensors)s
names : bool | list of str | None
    True labels sensors by name. A list gives labels for all input or all selected channels. False or None (default)
    omits names.
labels : list of str | dict | None
    One title per map in a row, replacing the default times in milliseconds. A dict renames condition keys.
average : float | None
    Width in seconds of a window centered on each requested sample time. Zero or None (default) takes the nearest
    sample. Prepared arrays cannot be averaged this way.
by : "time" | "band" | None
    Draw a row over time or map spectral power. None (default) infers the layout from ``times``, ``bands`` or a
    spectrum.
%(style)s
ch_type : str | None
    Sensor type, such as ``"eeg"``, ``"mag"`` or ``"grad"``. Required when the selection would otherwise mix types.
mask_params : dict | None
    Matplotlib marker properties for marked sensors. None (default) uses the figure style.
highlight_channels : str | list of str | None
    Mark channels by name on all sample maps. Mutually exclusive with ``mask``. None (default) selects none.
label : str | None
    Name of a single map. None (default) leaves the sample time as its label when available.
row_label : str | None
    Text to the left of a single map, for example a row name. None (default) omits it.
ax : matplotlib.axes.Axes | list | None
    Axes for one map or one per map in a row, all in one figure. None (default) creates axes. For one map in existing
    axes, specify ``times`` and optionally ``average``.
cax : matplotlib.axes.Axes | None
    Separate colorbar axes in the same figure. Supply the map axes as well, or a subfigure for a single map. None
    (default) uses the layout of the figure.
%(subfig)s
group_title : str | None
    Heading above a row of maps. None (default) adds no heading.
components : list of tuple | None
    For named evoked responses, give ``(name, start, stop)`` per column. Times are seconds unless an absolute
    endpoint exceeds 10, when both are read as milliseconds. Dicts use ``name``, ``tmin_ms`` and ``tmax_ms``.
uncertainty : array-like | None
    Finite nonnegative errors in the same units as a prepared mean vector, one per channel. If omitted, errors can be
    estimated from participant rows.
error : "se" | "sd" | None
    Compute the standard error of the mean or the sample standard deviation across at least two participants.
    Standard deviation is available only for adjacent maps. Omit for ordinary maps.
method : str | None
    With uncertainty, ``"adjacent"`` (default) shows the mean and error side by side. ``"ci"`` shows lower limit,
    mean and upper limit. ``"markers"`` encodes error by ring size. ``"range"`` and ``"corners"`` encode mean and
    error in color. ``"hop"`` shows resampled means.
quantity : str | None
    Name of the measured quantity for sharing a color scale in a composed figure. Defaults to the unit label.
diameter_mm : float | None
    Preferred map diameter in millimeters for composition. None (default) uses the layout spacing.
difference : bool | None
    With a single factor and time windows, append first minus second for two conditions, or each remaining condition
    minus the first for more than two. By default no difference is added.
%(split)s
%(factors)s
order : list of str | None
    Order of named conditions or factor levels. The first condition defines the reference for ``difference``. None
    (default) keeps the input order.
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
xlim : tuple of float | None
    Horizontal limits of the map axes in plot coordinates. None (default) fits the map.
ylim : tuple of float | None
    Vertical limits of the map axes in plot coordinates. None (default) fits the map.
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.topo.electrodes : Inspect channel positions and regions.
brainplot.erp.waveform_topomap : Show the corresponding ERP curves.
mne.viz.plot_topomap : Draw one map with MNE-Python.

Notes
-----
For uncertainty displays other than adjacent maps, use at least three participant rows or supply a mean and its
standard error. The interval maps use a 95%% Student t interval for participant rows and one standard error for
supplied errors. Interval and resampled maps require their own figure.

%(parts_list)s

Examples
--------
>>> import brainplot as bp
>>> ev = bp.datasets.n170_average()
>>> fig = bp.topo.topomap(ev["Face"], times=0.13, average=0.04)

Compare two conditions and their difference over the same interval:

>>> two = {"Face": ev["Face"], "Car": ev["Car"]}
>>> fig = bp.topo.topomap(two, windows=(0.11, 0.15), difference=True)
""",
}
