"""Private subprocess entry point; all legacy plotting globals live here."""

import importlib
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path


_PLOTS = {
    "erp": ("erp_plot", "plot", "erp"),
    "erp_explore": ("erp_plot", "explore", "erp"),
    "microstate": ("microstate_plot", "plot", "microstate"),
    "tfr": ("tfr_plot", "plot", "erp"),
    "cluster": ("cluster_plot", "plot", "erp"),
    "source": ("source_plot", "plot", "erp"),
    "behavior": ("behavior_plot", "plot_behavior", None),
    "erp_image": ("erp_image_plot", "plot_erp_image", None),
    "compose": ("brain_plot", "compose_figure", None),
}


def _load(spec, reader=None):
    if isinstance(spec, dict):
        return spec, Path.cwd()
    path = Path(spec)
    # Check the object root before invoking old readers, which expect a mapping.
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"spec must contain a JSON object: {path}")
    return (reader(path) if reader else value), path.parent


def _reader(name):
    if name == "microstate":
        return importlib.import_module("microstate_plot").read_microstate_spec
    if name == "erp":
        return importlib.import_module("erp_plot").read_spec
    return None


def _do(request):
    name = request["operation"]
    value = request.get("spec")
    if name == "check_env":
        if importlib.import_module("check_env").main():
            raise RuntimeError("environment check failed; see the messages above")
        return None
    if name in {"inspect", "erp_windows"}:
        mod = importlib.import_module("erp_plot")
        printed = io.StringIO()
        with redirect_stdout(printed):
            if name == "inspect":
                mod.inspect(value)
            else:
                spec, _ = _load(value, mod.read_spec)
                mod.windows(spec)
        raw = printed.getvalue()
        if name == "inspect":
            return json.loads(raw)
        print(raw, end="")
        return next(
            (json.loads(line[len("WINDOWS_JSON ") :]) for line in raw.splitlines() if line.startswith("WINDOWS_JSON ")),
            [],
        )

    module, function, reader = _PLOTS[name]
    spec, base = _load(value, _reader(reader))
    mod = importlib.import_module(module)
    options = dict(request.get("options", {}))
    if name in {"compose", "behavior", "erp_image"}:
        options["base_dir"] = base
    if name == "compose":
        errors = mod.validate_contract(spec, base_dir=base)
        if errors:
            raise ValueError("invalid spec:\n  " + "\n  ".join(errors))
    if name == "source":
        import mne

        readers = {"src": mne.read_source_spaces, "bem": mne.read_bem_solution, "fwd": mne.read_forward_solution}
        for key, path in request.get("source_files", {}).items():
            options[key] = readers[key](path, verbose="error")
        if isinstance(options.get("fwd"), str):
            options["fwd"] = mne.read_forward_solution(options["fwd"], verbose="error")

    # Record output names only inside this disposable process.
    from matplotlib.figure import Figure

    original = Figure.savefig
    written = []

    def recording_savefig(figure, dest, *args, **kwargs):
        result = original(figure, dest, *args, **kwargs)
        if isinstance(dest, (str, Path)) and str(dest).lower().endswith(".png"):
            written.append(Path(dest).resolve())
        return result

    Figure.savefig = recording_savefig
    try:
        getattr(mod, function)(spec, **options)
    finally:
        Figure.savefig = original
    return list(dict.fromkeys(str(path) for path in written if path.is_file()))


def main():
    directory, response = map(Path, sys.argv[1:])
    # Run with -I and add just the shipped scripts directory, not notebook paths.
    sys.path.insert(0, str(directory))
    # An uninstalled source checkout also ships importable package helpers.
    # This is the worker's own trusted package root, not the current directory.
    package_root = Path(__file__).resolve().parent.parent
    if directory.resolve().parent == package_root:
        sys.path.insert(1, str(package_root))
    try:
        result = {"result": _do(json.loads(sys.stdin.read()))}
    except SystemExit as exc:
        result = {"error": str(exc.code).removeprefix("ERROR: ")}
    except ModuleNotFoundError as exc:
        extra = {
            "pyvista": "source",
            "pymatreader": "eeglab",
            "nilearn": "neuro",
            "nibabel": "neuro",
            "openpyxl": "excel",
        }.get(exc.name)
        hint = f" (install brainplot[{extra}])" if extra else ""
        result = {"error": f"{exc}{hint}"}
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    response.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
