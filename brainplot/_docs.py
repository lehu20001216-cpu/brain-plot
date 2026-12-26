"""Help texts of the figures, in the numpydoc standard.

``SHARED`` explains each argument that means the same in several figures once; ``%(name)s`` puts it into a text of
``FIGURES``, as ``docdict`` does in MNE. ``tests/test_docs.py`` checks that every argument is explained.
"""

from __future__ import annotations

from . import _docs_a, _docs_b, _docs_c

SHARED: dict[str, str] = {
    "alpha": """
alpha : float
    Significance level of ``stat_test`` and of the p values in an MNE cluster result given as ``mask``. Defaults to
    0.05.""",
    "ax": """
ax : matplotlib.axes.Axes | None
    Draw into these axes. If None (default), a figure is made.""",
    "average_ref": """
average_ref : bool
    If True, re-reference a copy of the data to the average of its good channels before drawing. Data that already
    have the average reference are left as they are. Defaults to False.""",
    "caption": """
caption : str | None
    Replaces the caption that brainplot writes from the data. Read it with ``.caption()`` of the returned figure.""",
    "colors": """
colors : list of color | dict | None
    One matplotlib color per curve, in order or as ``{condition: color}``. A dict may name some of the conditions
    only. If None (default), the colors of the active theme.""",
    "dash_redundancy": """
dash_redundancy : bool | None
    If True, every curve gets a dash pattern of its own in addition to its color, for print in grayscale. If None
    (default), only the second of two crossed factors is dashed.""",
    "factors": """
factors : list of str | None
    Names of the factors in condition names such as ``"Face/Intact"``, for example ``("Object", "Image")``.
    ``split`` can then use them.""",
    "force": """
force : bool
    With ``average_ref=True``, re-reference also data that already have the average reference. Defaults to False.""",
    "group_label": """
group_label : str | None
    Name of the whole panel, such as the group of people, below the time axis.""",
    "hue": """
hue : str | list of str | None
    For a table: the column whose values become curves of their own color, or two columns to cross. If ``"auto"``
    (default), the column that varies within people.""",
    "info": """
info : mne.Info | None
    For arrays with a row per channel: the channels of these rows. MNE objects bring their own.""",
    "invert_y": """
invert_y : bool | None
    If True, negative voltage points up. If None (default), the active style decides; the default style has positive
    voltage up.""",
    "linestyles": """
linestyles : str | list | dict | None
    One matplotlib line style per curve, in order or as ``{condition: style}``.""",
    "order": """
order : list of str | None
    Order of the conditions, in the legend and in the colors. If None (default), the order in the data.""",
    "parts": """
parts : dict | None
    Look of single parts of the figure, for example ``{"line": {"width": 1.5}, "legend": False}``. False hides a
    part. The parts and what can be set are listed in the notes.""",
    "save": """
save : path-like | dict | None
    Write the figure to this file (PNG, SVG, PDF, EPS or TIFF, by its ending), or a dict of the arguments of
    :meth:`brainplot.Display.save`.""",
    "size_mm": """
size_mm : "single" | "double" | tuple of float | None
    Size of the whole figure: ``"single"`` is a journal column 85 mm wide, ``"double"`` is 180 mm wide,
    ``(width, height)`` is in millimetres. Text keeps its size in points. If None (default), the size follows from
    what is drawn.""",
    "split": """
split : str | int | list | None
    The factor whose levels get a panel each, all on the same scale; two factors make rows and columns. A column of
    the table or, for condition names such as ``"Face/Intact"``, the place of the factor in the name (0, 1) or its
    name in ``factors``. If ``"auto"`` (default), the ``group`` column of a table, if there is one.""",
    "split_off": """
split : str | int | list | None
    The factor whose levels get a panel each, all on the same scale; two factors make rows and columns. For condition
    names such as ``"Face/Intact"``, the place of the factor in the name (0, 1) or its name in ``factors``. If None
    (default), one panel.""",
    "style": """
style : str | brainplot.Style | None
    A style for this figure only, such as ``"brain-paper"`` or ``"nature"``; the names are in
    ``brainplot.SELECTABLE_STYLE_PRESETS``. If None (default), the style of :func:`brainplot.set_style`.""",
    "style_kwargs": """
**style_kwargs
    One property of one part, written as ``part_property``, such as ``line_width=1.5`` or
    ``legend_loc="lower right"``, and settings of the whole style for this figure, such as ``font_size=8``. A name
    that the figure does not know raises an error.""",
    "style_mode": """
style_mode : "house" | "fidelity" | None
    ``"fidelity"`` draws with the settings of the active style alone, to match a published figure. If None (default),
    the rules of brainplot apply on top of the style.""",
    "subfig": """
subfig : matplotlib.figure.SubFigure | None
    Draw into this subfigure. Not together with ``ax``.""",
    "time_unit": """
time_unit : "ms" | "s"
    Unit written on the time axis. Arguments stay in seconds either way. Defaults to ``"ms"``.""",
    "title": """
title : str | None
    Title above the figure. If None (default), there is none.""",
    "xlabel": """
xlabel : str | None
    Name of the x axis, if not the default one.""",
    "ylabel": """
ylabel : str | None
    Name of the y axis, if not the default one.""",
    "ylim": """
ylim : tuple of float | None
    Lower and upper end of the y axis, in the unit it shows. If None (default), what the curves need.""",
    "returns": """
Returns
-------
brainplot.Display
    The figure. Jupyter shows it by itself; ``.save("figure.pdf")`` writes it at its printed size, ``.caption()``
    is the caption, and ``.fig`` and ``.ax`` are the matplotlib objects for changes of your own.""",
}
SHARED = {name: text.strip() for name, text in (SHARED | _docs_a.SHARED | _docs_b.SHARED | _docs_c.SHARED).items()}

FIGURES: dict[str, str] = {
    **_docs_a.FIGURES,
    **_docs_b.FIGURES,
    **_docs_c.FIGURES,
    "erp.waveform": """
Plot ERP waveforms of one or more conditions.

Each condition becomes one curve: the voltage at an electrode, or the mean of several electrodes, over time. With data
of every participant, the curves are grand averages and can carry a confidence band.

Parameters
----------
data : mne.Evoked | mne.Epochs | dict | pandas.DataFrame | array-like
    What to draw:

    - :class:`mne.Evoked`: one curve.
    - ``{condition: mne.Evoked}``: one curve per condition.
    - ``{condition: [mne.Evoked, ...]}``: one curve per condition, the mean over the list, in which each participant
      counts once. Needed for ``ci`` and ``stat_test``.
    - the table of :func:`brainplot.read_evokeds`, with a row per participant and condition.
    - :class:`mne.Epochs`: the mean over trials, with ``combine="mean"``.
    - arrays of shape (n_times,) or (n_participants, n_times), alone or in a dict, with ``times`` and ``unit``.
picks : str | list | dict | None
    Channels to draw, by name or index. Several channels are averaged into one curve; ``{name: channels}``
    makes a panel per region. If ``"auto"`` (default), Fz, Cz and Pz in a panel each, and Pz alone if ``ax`` is given.
combine : "mean" | None
    ``"mean"`` averages all EEG channels if ``picks`` names none. Also needed for :class:`mne.Epochs`. Defaults to
    None.
times : array-like of float | None
    Time of each sample in seconds. For arrays only; MNE objects bring their own.
mask_window : tuple of float | list of tuple | None
    Time window ``(start, stop)`` to shade, in seconds, or a list of them.
mask_title : str | list of str | None
    Name above each shaded window, such as ``"N170"``.
ci : float | bool | "se" | array-like | None
    Band around each curve. A number between 0 and 1 is the level of a confidence interval of the mean over
    participants, True is 0.95, ``"se"`` is the standard error. An array of half widths, or ``(lower, upper)``,
    draws a band you calculated, in the unit of the data. If None (default), no band.
mask : array-like of bool | list of tuple | tuple | None
    Times to mark as significant with a bar above the time axis: a value per sample, a list of ``(start, stop)`` in
    seconds, or the output of an MNE cluster test such as :func:`mne.stats.permutation_cluster_1samp_test`, of which
    the clusters with p < ``alpha`` are marked.
%(alpha)s
unit : str | None
    Unit of the values in arrays, such as ``"V"`` or ``"uV"``; required for them. MNE objects are in volts. The
    figure shows microvolts.
%(time_unit)s
%(info)s
%(colors)s
labels : list of str | dict | None
    Names in the legend, in order or as ``{condition: name}``. If None (default), the names of the conditions.
%(invert_y)s
by : "electrode" | None
    ``"electrode"`` draws a small waveform for every channel at its place on the head.
%(style)s
%(dash_redundancy)s
%(linestyles)s
%(group_label)s
%(ylim)s
roi_label : bool | str
    Name of the channels above the curves. True (default) lists them, a string replaces the list, False hides it.
band_label : str | None
    What a band given as an array shows, such as ``"95%% CI, within subjects"``, for the caption.
%(ax)s
%(subfig)s
%(average_ref)s
%(force)s
stat_test : bool | "fdr" | "bonferroni" | "uncorrected" | None
    Compare two conditions with a paired t test at every sample and mark where they differ. True is ``"fdr"``
    (Benjamini–Hochberg). Row i must be the same participant in both. For a cluster test, use ``mask``. Defaults to
    None, no test.
%(hue)s
%(split)s
%(factors)s
within : bool | str | list of str | None
    Remove the differences between participants from the band of ``ci`` [1]_ [2]_. True if every factor varies within
    participants, or the names of the factors that do; for a table, the column, such as ``"condition"``. Defaults to
    None, a band that includes these differences.
%(order)s
%(style_mode)s
%(size_mm)s
%(title)s
%(xlabel)s
%(ylabel)s
xlim : tuple of float | None
    First and last time to show, in seconds. If None (default), all times.
%(caption)s
%(save)s
%(parts)s
%(style_kwargs)s

%(returns)s

See Also
--------
brainplot.erp.waveform_topomap : The same waveforms with scalp maps of a time window.
brainplot.erp.difference : Difference waves of arrays.
brainplot.erp.butterfly : Every channel as a curve of its own.
brainplot.erp.gfp : Global field power.
brainplot.difference : Difference of two conditions within each participant, to draw here.
mne.viz.plot_compare_evokeds : The function of MNE-Python for the same purpose.

Notes
-----
Channels in ``info["bads"]`` are left out. In a table, any other column chooses rows by its name:
``condition=["Face", "Car"]``.

A band of ``ci`` and a mark of ``stat_test`` answer different questions. The band shows how precisely the mean of one
condition is known; two overlapping bands do not show that the conditions are equal within participants.

%(parts_list)s

References
----------
.. [1] Cousineau, D. (2005). Confidence intervals in within-subject designs: A simpler solution to Loftus and Masson's
   method. *Tutorials in Quantitative Methods for Psychology*, 1(1), 42–45. https://doi.org/10.20982/tqmp.01.1.p042
.. [2] Morey, R. D. (2008). Confidence intervals from normalized data: A correction to Cousineau (2005). *Tutorials in
   Quantitative Methods for Psychology*, 4(2), 61–64. https://doi.org/10.20982/tqmp.04.2.p061

Examples
--------
Two conditions, averaged over four electrodes, from the example data of ERP CORE:

>>> import brainplot as bp
>>> evokeds = bp.datasets.n170_average()
>>> two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
>>> fig = bp.erp.waveform(two, picks=["PO7", "PO8", "P7", "P8"])

With the time window of the N170 and a 95%% confidence interval over participants:

>>> table = bp.datasets.n170()
>>> fig = bp.erp.waveform(table, picks="PO8", hue="condition", condition=["Face", "Car"],
...                       ci=0.95, mask_window=(0.11, 0.15), mask_title="N170")
Not shown, averaged over: sex.
""",
}


def figure_doc(name: str, parts_list: str) -> str | None:
    """The help text of ``"erp.waveform"``; None for a figure that has none here yet."""
    text = FIGURES.get(name)
    return None if text is None else (text % {**SHARED, "parts_list": parts_list}).strip()
