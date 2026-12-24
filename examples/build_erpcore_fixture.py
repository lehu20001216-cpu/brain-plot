"""Build brainplot/_data/erpcore.npz from ERP CORE (Kappenman et al., 2021; CC BY 4.0): python build_erpcore_fixture.py DIR

DIR holds, for every participant, the files of https://osf.io/thsqg/ named
``<n>_<N170|P3|N400|ERN>_erp_ar_diff_waves_lpfilt.erp`` and ``<n>_N170_…_epoch_interp_ar.set/.fdt``.
Averages are stored as 0.01 µV integers. Decoding, power and permutation tests are computed here, once.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt

OUT = Path(__file__).resolve().parents[1] / "brainplot" / "_data" / "erpcore.npz"
CONDS = {"N170": (0, 1, 2, 3), "P3": (0, 1), "N400": (0, 1), "ERN": (0, 1)}  # bins that hold conditions
N_CH = 28
TOO_FEW = {"N170": (16,)}  # two face trials survived artifact rejection


def averages(folder, comp):
    out = []
    for s in (s for s in range(1, 41) if s not in TOO_FEW.get(comp, ())):
        f = folder / f"{s}_{comp}_erp_ar_diff_waves_lpfilt.erp"
        if not f.exists():  # participant 3 has no average for N170: same trials, same 20 Hz low-pass
            x, code, *_ = epochs(folder, s)
            x = np.stack([x[code == b + 1].mean(0) for b in CONDS[comp]])
            out.append(filtfilt(*butter(2, 20, fs=256), x))
            continue
        e = loadmat(f, squeeze_me=True, struct_as_record=False)["ERP"]
        out.append(np.stack([e.bindata[:N_CH, :, b] for b in CONDS[comp]]))
        names = [c.labels for c in e.chanlocs[:N_CH]]
    return np.stack(out), np.asarray(e.times, float) / 1000, names


def epochs(folder, s):
    """Kept N170 trials in µV, their bins (1 faces, 2 cars, 3 scrambled faces, 4 scrambled cars), the time axis, and
    the time of the correct response in seconds (NaN without one)."""
    f = next(folder.glob(f"{s}_N170_*_interp_ar.set"))
    e = loadmat(f, squeeze_me=True, struct_as_record=False)
    e = e["EEG"] if "EEG" in e else type("E", (), e)
    x = np.fromfile(f.with_suffix(".fdt"), "<f4").reshape(e.trials, e.pnts, e.nbchan).transpose(0, 2, 1)[:, :N_CH]
    code = np.zeros(e.trials, int)
    for ev in e.event:
        m = re.match(r"B(\d)\(", str(ev.type))
        if m:
            code[int(ev.epoch) - 1] = int(m[1])
    response = np.full(e.trials, np.nan)
    for i, epoch in enumerate(e.epoch):
        times = np.atleast_1d(epoch.eventlatency)[np.atleast_1d(epoch.eventtype).astype(str) == "201"]
        if len(times):
            response[i] = float(times[0]) / 1000
    keep = (np.atleast_1d(e.reject.rejmanual) == 0) & (code > 0)
    return x[keep].astype(float), code[keep], np.linspace(e.xmin, e.xmax, e.pnts), response[keep]


def decode(x, y, seed=0):
    """Faces or cars from one time point, five folds: AUC for every training time (rows) and testing time (columns)."""
    from mne.decoding import GeneralizingEstimator
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    auc = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        g = GeneralizingEstimator(make_pipeline(StandardScaler(), LogisticRegression(C=0.01)), verbose="error")
        p = g.fit(x[tr], y[tr]).decision_function(x[te])
        auc.append([[roc_auc_score(y[te], p[:, i, j]) for j in range(p.shape[2])] for i in range(p.shape[1])])
    return np.mean(auc, 0)


def main(folder):
    d = {}
    for comp in CONDS:
        x, t, names = averages(folder, comp)
        d[comp], d[f"{comp}_t"] = np.round(x * 100).astype(np.int16), t
    info = mne.create_info([n.replace("FP", "Fp") for n in names], 256.0, "eeg")
    info.set_montage("colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005")

    freqs = np.geomspace(6, 40, 24)
    gen, power, itc = [], [], []
    for s in (s for s in range(1, 41) if s not in TOO_FEW["N170"]):
        x, code, t, _ = epochs(folder, s)
        two = code <= 2
        # 32 ms averages: one estimate for every eighth sample
        y = x[two][..., : x.shape[-1] // 8 * 8].reshape(two.sum(), N_CH, -1, 8).mean(-1)
        gen.append(decode(y, (code[two] == 1).astype(int)))
        p, i = [], []
        for c in (1, 2):
            tf = mne.time_frequency.tfr_array_morlet(
                x[code == c], 256.0, freqs, n_cycles=freqs / 4 + 0.5, output="complex", decim=2, verbose="error"
            )
            p.append((np.abs(tf) ** 2).mean(0))
            i.append(np.abs((tf / np.abs(tf)).mean(0)))
        power.append(p)
        itc.append(i)
        print(s, len(x), flush=True)
    d["gen_t"] = t[: len(t) // 8 * 8].reshape(-1, 8).mean(-1)
    d["gen"] = np.array(gen, "f4")
    tt = t[::2]
    p = np.array(power)
    base = p[..., (tt >= -0.15) & (tt <= -0.05)].mean(-1, keepdims=True)
    d["tfr"], d["itc"] = (10 * np.log10(p / base)).mean(0).astype("f4"), np.array(itc).mean(0).astype("f4")
    d["tfr_t"], d["tfr_f"] = tt, freqs

    adjacency, _ = mne.channels.find_ch_adjacency(info, "eeg")
    for comp in CONDS:
        x = d[comp][:, 0] / 100.0 - d[comp][:, 1] / 100.0
        t = d[f"{comp}_t"]
        w = (t >= (0 if comp != "ERN" else -0.1)) & (t <= (0.6 if comp != "ERN" else 0.39))
        tv, clusters, p, _ = mne.stats.spatio_temporal_cluster_1samp_test(
            x[..., w].transpose(0, 2, 1), n_permutations=2000, adjacency=adjacency, seed=1, verbose="error"
        )
        mask = np.zeros(tv.shape, bool)
        for c, pv in zip(clusters, p):
            if pv < 0.05:
                mask[c] = True
        d[f"{comp}_tv"], d[f"{comp}_sig"], d[f"{comp}_tw"] = tv.T.astype("f4"), mask.T, t[w]
        print(comp, "smallest cluster p", p.min())
    np.savez_compressed(OUT, names=info["ch_names"], **d)
    print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
