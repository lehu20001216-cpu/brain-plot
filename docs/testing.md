# Testing brain-plot

Run these commands from the repository root in an isolated environment. The
plotting regressions can use synthetic inputs only. The source test uses MNE's
public **fsaverage template** and simulates the EEG in memory; no research
recordings are needed.

```sh
python -m pip install -e ".[eeglab,neuro,excel,source]" -r docs/requirements.txt
python -m pip install pytest eeglabio scikit-learn pyvistaqt PySide6
python examples/make_demo_data.py
python -c "import mne; print(mne.datasets.fetch_fsaverage())"
```

Set `SUBJECTS_DIR` to the **parent** of the downloaded `fsaverage` directory if
using a custom location. The release checks run each module in its own process
to avoid retaining large Matplotlib and VTK objects between modules. To list
the exact commands or run the suite on a graphical workstation:

```sh
python brain-plot/test/check_suite.py --list
python brain-plot/test/check_suite.py
```

The runner invokes script-style modules as scripts, pytest-style modules via
pytest, and ERP via `check_erp_synthetic.py`. That ERP wrapper runs the same
assertions with temporary generated inputs, including four subjects, a split
SET/FDT pair and epochs with a second, non-locking event. This validates the
same cases without reading the bundled EEGLAB tutorial recording; it does not
replace a format-interoperability test with the original fixture.

## Source 3D: graphical desktop or Xvfb

On a compatible Windows/conda desktop, with the source dependencies and
fsaverage installed, run:

```powershell
python brain-plot/test/test_source.py
```

On Linux with a working virtual X server, use Mesa plus Xvfb and xauth:

```sh
PYVISTA_OFF_SCREEN=true xvfb-run -a python brain-plot/test/test_source.py
```

The restricted cloud runner could not open Xvfb's listening sockets; a printed
`DISPLAY` was not enough to establish a working display. Check `xdpyinfo` inside
`xvfb-run` if diagnosing it. Qt's own `offscreen` platform is not an equivalent
substitute for a working `QOpenGLWidget`.

## Source 3D: Linux VTK/EGL without X

With a recent EGL-capable stock VTK wheel (tested VTK 9.7.2), Mesa's
`libEGL.so.1` and software OpenGL, install the notebook backend's dependencies:

```sh
python -m pip install "vtk>=9.5" ipywidgets ipyevents trame trame-vtk trame-vuetify trame-pyvista
PYVISTA_OFF_SCREEN=true LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 \
  VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow \
  python brain-plot/test/test_source.py --egl
# Or use 'python brain-plot/test/check_suite.py --egl' with the same variables.
```

`--egl` uses MNE's notebook renderer but does not open its interactive
widget in the test process. It does **not** substitute images: the real Brain
and VTK renderer execute, including screenshot, hemisphere and blank-render
checks. Normal CLI and desktop rendering are unchanged. On small Linux
runners, avoid running this alongside other large figure suites. If needed,
limit allocator retention with `MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=0
PYTHONMALLOC=malloc` in the test process.

References: [PyVista installation and offscreen rendering](https://docs.pyvista.org/getting-started/installation),
[VTK runtime settings](https://docs.vtk.org/en/latest/advanced/runtime_settings.html), and
[MNE 3D backend selection](https://mne.tools/stable/generated/mne.viz.set_3d_backend.html).
