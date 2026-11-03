"""Step 10 (ANALYSIS_PLAN_signal_search.md): Sobol decomposition (10a) and noise bias (10b).

Usage (from the thinktank_revision folder):
    python -I code/scripts/revision/step10_dependence.py <bank_dir> <drives_npz> <output_dir>
Seeded (SEED).
"""
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.revision import sobol  # noqa: E402
from src.revision.constants import FS_HZ  # noqa: E402
from src.revision.drive import GAIN_RANGE, F_SIG_RANGE, band_log_ratios, demand, drives  # noqa: E402
from src.revision.physiology import PARAM_SD, Params, steady_state  # noqa: E402

SEED = 20261102
SUBJECTS = ("GTP000", "GTP003", "GTP004", "GTP007")
N_BASE, N_BOOT = 4096, 200
PHYS = list(PARAM_SD)  # physiological inputs with Table 1 SDs
INPUTS = ["eeg_drive", "gain", "f_sig"] + PHYS
GROUPS = {"EEG drive": ["eeg_drive"], "EEG-to-demand mapping": ["gain", "f_sig"], "physiology (Table 1)": PHYS}
OUTPUTS = ["dCMRO2", "dCBF", "dOEF", "dpH_venous", "dpCO2_venous_torr", "dpO2_capillary_torr", "dpO2_tissue_torr",
           "pH_venous", "pCO2_venous_torr", "pO2_tissue_torr"]
GAIN_MID, F_SIG_MID = 0.41, 0.8
SNR_DB = (-20, -10, 0, 10)
N_RECALLS_10B = 600


# ---------------- 10a ----------------
def make_transform(drive_samples):
    base = Params()

    def transform(u):
        u = np.clip(u, 1e-6, 1 - 1e-6)
        x = {"eeg_drive": np.quantile(drive_samples, u[:, 0]),
             "gain": np.exp(np.log(GAIN_RANGE[0]) + u[:, 1] * np.log(GAIN_RANGE[1] / GAIN_RANGE[0])),
             "f_sig": F_SIG_RANGE[0] + u[:, 2] * (F_SIG_RANGE[1] - F_SIG_RANGE[0])}
        for j, name in enumerate(PHYS, start=3):
            x[name] = getattr(base, name) + PARAM_SD[name] * norm.ppf(u[:, j])
        return x
    return transform


def model(x):
    p = Params(**{f.name: x.get(f.name, getattr(Params(), f.name)) for f in fields(Params)})
    d = demand(x["eeg_drive"], x["gain"], x["f_sig"])
    act, rest = steady_state(d, p), steady_state(np.zeros_like(d), p)
    physical = np.ones(len(d), bool)
    for s in (act, rest):  # non-physical states (deviation 3) are invalid for every output
        with np.errstate(invalid="ignore"):
            physical &= (s["cbf_rel"] > 0) & (s["oef"] > 0) & (s["oef"] < 1) & (s["po2_tissue_torr"] > 0)
    out = np.column_stack([
        d, act["cbf_rel"] - rest["cbf_rel"], act["oef"] - rest["oef"],
        act["ph_venous"] - rest["ph_venous"], act["pco2_venous_torr"] - rest["pco2_venous_torr"],
        act["po2_capillary_torr"] - rest["po2_capillary_torr"], act["po2_tissue_torr"] - rest["po2_tissue_torr"],
        act["ph_venous"], act["pco2_venous_torr"], act["po2_tissue_torr"]])
    out[~physical] = np.nan
    return out


def grouped_sobol(drive_samples):
    rng = np.random.default_rng(SEED)
    transform = make_transform(drive_samples)
    a, b = rng.random((N_BASE, len(INPUTS))), rng.random((N_BASE, len(INPUTS)))
    f_a, f_b = model(transform(a)), model(transform(b))
    f_ab = []
    for cols in GROUPS.values():
        idx = [INPUTS.index(c) for c in cols]
        m = a.copy()
        m[:, idx] = b[:, idx]
        f_ab.append(model(transform(m)))
    f_ab = np.stack(f_ab)
    excluded = 1 - sobol.valid_mask(f_a, f_b, f_ab).mean(axis=0)
    s1, st = sobol.indices(f_a, f_b, f_ab)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, N_BASE, N_BASE)
        boots.append(sobol.indices(f_a[i], f_b[i], f_ab[:, i])[1])
    lo, hi = np.nanpercentile(np.array(boots), [2.5, 97.5], axis=0)
    rows = []
    for g_i, g in enumerate(GROUPS):
        for o_i, o in enumerate(OUTPUTS):
            rows.append({"output": o, "input_group": g, "first_order": s1[g_i, o_i], "total_order": st[g_i, o_i],
                         "total_ci_low": lo[g_i, o_i], "total_ci_high": hi[g_i, o_i],
                         "share_draws_excluded_nonphysical": excluded[o_i]})
    return pd.DataFrame(rows)


# ---------------- 10b ----------------
def noise(kind, shape, rng):
    x = rng.standard_normal(shape)
    if kind == "pink":
        f = np.fft.rfftfreq(shape[1], 1 / FS_HZ)
        spec = np.fft.rfft(x, axis=1) / np.sqrt(np.maximum(f, f[1]))[None, :, None]
        x = np.fft.irfft(spec, n=shape[1], axis=1)
    elif kind == "muscle":
        bb, aa = butter(4, (30.0, 115.0), btype="bandpass", fs=FS_HZ)
        x = filtfilt(bb, aa, x, axis=1)
    return x / np.sqrt(np.mean(x ** 2, axis=(1, 2), keepdims=True))


def scaled(window, kind, snr_db, rng):
    rms = np.sqrt(np.mean(window ** 2, axis=(1, 2), keepdims=True))
    return window + noise(kind, window.shape, rng) * rms * 10 ** (-snr_db / 20)


def mean_dcmro2(img, base):
    d = drives(band_log_ratios(img, base))
    return {k: 100 * np.mean(demand(v.mean(axis=1), GAIN_MID, F_SIG_MID)) for k, v in d.items()}


def noise_bias(bank_dir):
    rows = []
    for subj in SUBJECTS:
        b = np.load(Path(bank_dir) / f"{subj}_bank.npz")
        pick = np.random.default_rng(SEED).choice(len(b["imagery"]), N_RECALLS_10B, replace=False)
        img, base = b["imagery"][pick].astype(float), b["baseline"][pick].astype(float)
        clean = mean_dcmro2(img, base)
        for case in ("task_locked", "stationary"):
            for kind in ("white", "pink", "muscle"):
                for snr in SNR_DB:
                    rng = np.random.default_rng((SEED, SNR_DB.index(snr)))
                    ni = scaled(img, kind, snr, rng)
                    nb = scaled(base, kind, snr, rng) if case == "stationary" else base
                    noisy = mean_dcmro2(ni, nb)
                    for drive in clean:
                        rows.append({"subject": subj, "case": case, "noise": kind, "snr_db": snr, "drive": drive,
                                     "clean_dcmro2_pct": clean[drive], "noisy_dcmro2_pct": noisy[drive],
                                     "bias_pct_points": noisy[drive] - clean[drive]})
        print(f"10b {subj} done", flush=True)
    return pd.DataFrame(rows)


def main(bank_dir, drives_npz, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dz = np.load(drives_npz)
    drive_samples = np.concatenate([dz[f"{s}/alpha_beta"].mean(axis=1) for s in SUBJECTS])
    sa = grouped_sobol(drive_samples)
    sa.to_csv(out_dir / "step10a_sobol.csv", index=False)
    pd.set_option("display.width", 200)
    print(sa.pivot(index="output", columns="input_group", values="total_order").reindex(OUTPUTS).round(3).to_string())
    print("share of draws excluded (non-physical):",
          sa.groupby("output").share_draws_excluded_nonphysical.first().reindex(OUTPUTS).round(4).to_dict())
    if "--only-10a" in sys.argv:
        return
    nb = noise_bias(bank_dir)
    nb.to_csv(out_dir / "step10b_noise_bias.csv", index=False)
    summ = nb.groupby(["case", "noise", "drive", "snr_db"]).bias_pct_points.agg(["mean", "min", "max"]).round(2)
    print(summ.to_string())


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 3:
        sys.exit(__doc__)
    main(*args)
