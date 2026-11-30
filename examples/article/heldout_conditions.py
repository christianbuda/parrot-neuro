#!/usr/bin/env python
"""Held-out comparison of the five fit conditions.

Each condition was fitted on half A of every subject's data only
(``gpu_fit.py fit --variant <condition> --half A``, submitted on LEONARDO
with ``submit_optim.sh conditions``); half B was never seen:

  joint        EEG + BOLD, per-node parameters (the reference)
  eeg-only     EEG loss only
  bold-only    BOLD loss only
  shared       joint, one value per parameter per node type (8 per subject)
  template-sc  joint, population-mean SC + per-subject noise

Every fit is scored against the half it was trained on, the held-out
half, and the half-vs-half noise ceiling, for

  spec_r       EEG log-PSD correlation (median over channels; higher = better)
  pow_topo_r   EEG fitted-band power topography correlation (higher = better)
  fc_r         static FC correlation (higher = better)
  fcd_ks       KS distance between FCD value distributions (LOWER = better).
               The simulated FCD is the saved ``fcd_sim`` (it does not depend
               on the data half); the empirical one is recomputed on each
               half with the fit's own window/step/skip (numpy twin of
               ``connectivity.fcd_matrix``; checked against the saved
               training-half ``fcd_emp``).

EEG identification controls (``--gains``, from ``region_gains.py``):
  unfitted     the model at its starting parameters (identical for every
               subject) on the subject's own head model + SC -- saved
               ``eeg_psd_sim_init``. Anatomy-only specificity.
  template LF  the FITTED source activity of the joint fit projected through
               the leave-one-out mean head model (mean region-level gain
               matrix of the other subjects) instead of the subject's own.
               Dynamics-only specificity.

Cross-half identification (joint vs template-sc): S[i, j] = similarity of
subject i's fitted model (half A) to subject j's HELD-OUT data (half B),
for EEG spectra, FC and FCD (-KS). Is a subject's held-out data best
matched by their own model -- and how much of that needs their own SC?
Baselines: the data themselves (subject i's half A vs subject j's half B:
the ceiling) and, for FC, subject i's SC vs subject j's held-out FC.

``--root`` is the folder holding ``<condition>_half-A/atlas-<n>/`` (the
rsync'd ``heldout_conditions/conditions``). Writes into ``--out``:

  tables/heldout_conditions.csv        one row per subject x condition
  tables/identification_<kind>_<model>.csv   the S matrices
  figures/fig_heldout_conditions       held-out scores per condition + ceiling
  figures/fig_heldout_vs_joint         per-subject held-out difference to joint
  figures/fig_heldout_identification   self advantage + identification accuracy
  numbers.json [heldout_conditions]    summaries + paired Wilcoxon tests

    pixi run python examples/article/heldout_conditions.py \\
        --root heldout_conditions/conditions --bids /srv/nfs-data/sisko/christian/parrot_LEMON

Reads saved results only (no jax / GPU).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (C_FIT, C_INIT, C_SC, C_ALT, C_TLF, C_TMPL, DEFAULT_BIDS, INK, INK_2, NEUTRAL_C, Out, Subject,  # noqa: E402
                     _band, channel_names, eeg_chunks, eeg_metrics, fc, fc_r, holdout_blocks, load_runs,
                     panel, plt, psd, smooth, style, summary, to_conn, upper, wilcoxon)
from fit_quality import _box, identifiability  # noqa: E402

CONDITIONS = ["joint", "eeg-only", "bold-only", "shared", "template-sc"]
LABELS = {"joint": "joint", "eeg-only": "EEG\nonly", "bold-only": "BOLD\nonly",
          "shared": "shared\n(8 params)", "template-sc": "template\nSC"}
# (key, axis label, higher_is_better)
METRICS = [("spec_r", "EEG spectral r", True), ("pow_topo_r", "EEG power topography r", True),
           ("fc_r", "FC r", True), ("fcd_ks", "FCD KS distance", False)]
REF = "joint"
C_UNFIT = C_INIT                        # article palette: unfitted = start colour
ID_MODELS = ["joint", "template-sc"]   # the identification comparison


# ---------------------------------------------------------------------------
# FCD (numpy twin of connectivity.fcd_matrix) and KS on sorted values

def _z(X, eps=1e-8):
    return (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + eps)


def fcd_np(X: np.ndarray, window: int, step: int, skip: int = 0, eps: float = 1e-8) -> np.ndarray:
    X = np.asarray(X, float)[skip:]
    n_win = (X.shape[0] - window) // step + 1
    if n_win < 2:
        raise ValueError(f"only {X.shape[0]} TRs after skip={skip}: < 2 windows of {window} at step {step}")
    iu = np.triu_indices(X.shape[1], k=1)
    V = np.stack([np.corrcoef(_z(X[s:s + window], eps), rowvar=False)[iu]
                  for s in range(0, step * n_win, step)])
    return np.corrcoef(V)


def fcd_vals(fcd: np.ndarray, k_min: int = 1) -> np.ndarray:
    return np.sort(upper(fcd, k_min))


def ks_sorted(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sample KS statistic of two SORTED samples (= scipy ks_2samp's)."""
    v = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, v, "right") / len(a) - np.searchsorted(b, v, "right") / len(b))))


def ks_matrix(A: list[np.ndarray], B: list[np.ndarray]) -> np.ndarray:
    """Exact KS[i, j] between sorted samples A[i] and B[j]."""
    return np.array([[ks_sorted(a, b) for b in B] for a in A])


# ---------------------------------------------------------------------------
# scoring

def subject_halves(bids: Path, sid: str, cfg: dict, cache: dict) -> dict:
    """Per-chunk EEG PSDs + kept-node BOLD of one subject -- shared by every
    condition (the same data, the same split), so loaded once."""
    if sid not in cache:
        subj = Subject(str(bids), sid)
        chunks, _ = eeg_chunks(subj, cfg["eeg_task"], cfg["chunk_length"])
        full = np.asarray(subj.load.fmri_timeseries(variant="conn", task=cfg["fmri_task"])[f"ts_{cfg['atlas']}"])
        keep = np.asarray(subj.load.fmri_keep(cfg["atlas"], cfg["fmri_task"]))
        cache[sid] = {"subj": subj, "P": np.stack([psd(c) for c in chunks]), "X": full[keep].T,
                      "to_conn": to_conn(subj, cfg),
                      "sc": np.asarray(subj.load.weights(cfg["atlas"], normalized=True, fmri_aligned=True))}
    return cache[sid]


def score_run(run, bids: Path, cache: dict) -> tuple[dict, dict] | None:
    f = run.path / "holdout.json"
    if not f.exists():
        return None
    ho = json.loads(f.read_text())
    z, cfg = run.sim, run.cfg
    d = subject_halves(bids, run.sid, cfg, cache)
    freqs, names = z["eeg_freqs"], channel_names(run, d["subj"])

    # -- EEG: the chunk halves the fit used
    lab = holdout_blocks(len(d["P"]), ho["block_chunks"])
    train, test = d["P"][lab == ho["eeg_half"]].mean(0), d["P"][lab != ho["eeg_half"]].mean(0)
    if not np.allclose(train, z["eeg_psd_target"]):
        raise SystemExit(f"{run.path}: train half != fit target (local BIDS differs from the one fitted?)")
    m_in = eeg_metrics(z["eeg_psd_sim"], train, freqs, names, cfg["fmin"], cfg["fmax"])
    m_out = eeg_metrics(z["eeg_psd_sim"], test, freqs, names, cfg["fmin"], cfg["fmax"])
    m_ceil = eeg_metrics(train, test, freqs, names, cfg["fmin"], cfg["fmax"])

    # -- BOLD: FC + FCD on each half (first bold_skip_trs of each dropped, as in the fit)
    skip = int(z["bold_skip_trs"])
    a, b = ho["bold_train_trs"], ho["bold_test_trs"]
    Xa, Xb = d["X"][a[0]:a[1]], d["X"][b[0]:b[1]]
    fc_train, fc_test = fc(Xa[skip:]), fc(Xb[skip:])
    w, s, kmin = int(cfg["dfc_window_trs"]), int(cfg["dfc_step_trs"]), int(cfg.get("dfc_kmin", 1))
    fcd_train, fcd_test = fcd_np(Xa, w, s, skip), fcd_np(Xb, w, s, skip)
    if fcd_train.shape != z["fcd_emp"].shape or not np.allclose(fcd_train, z["fcd_emp"], atol=1e-5):
        raise SystemExit(f"{run.path}: recomputed training-half FCD != saved fcd_emp")
    v_sim, v_train, v_test = fcd_vals(z["fcd_sim"], kmin), fcd_vals(fcd_train, kmin), fcd_vals(fcd_test, kmin)

    row = {"subject": run.sid, "half": ho["eeg_half"]}
    for key, (i, o, c) in {"spec_r": (m_in, m_out, m_ceil), "pow_topo_r": (m_in, m_out, m_ceil)}.items():
        row |= {f"{key}_train": i[key], f"{key}_test": o[key], f"{key}_ceil": c[key]}
    row |= {"fc_r_train": fc_r(z["fc_sim"], fc_train), "fc_r_test": fc_r(z["fc_sim"], fc_test),
            "fc_r_ceil": fc_r(fc_train, fc_test),
            "fcd_ks_train": ks_sorted(v_sim, v_train), "fcd_ks_test": ks_sorted(v_sim, v_test),
            "fcd_ks_ceil": ks_sorted(v_train, v_test)}
    arrays = {"names": names, "freqs": freqs, "fmin": cfg["fmin"], "fmax": cfg["fmax"],
              "psd_sim": z["eeg_psd_sim"], "psd_train": train, "psd_test": test,
              "to_conn": d["to_conn"], "fc_sim": z["fc_sim"], "fc_train": fc_train, "fc_test": fc_test,
              "sc": d["sc"], "fcd_sim": v_sim, "fcd_train": v_train, "fcd_test": v_test,
              "psd_init": z["eeg_psd_sim_init"], "src": z["node_jr_output"] * z["mask_cortical"][:, None]}
    return row, arrays


def condition_root(root: Path, cond: str, half: str, atlas: int | None) -> Path | None:
    d = root / f"{cond}_half-{half}"
    if atlas:
        return d / f"atlas-{atlas}" if (d / f"atlas-{atlas}").is_dir() else None
    atlases = sorted(d.glob("atlas-*")) if d.is_dir() else []
    if len(atlases) > 1:
        raise SystemExit(f"{d} holds several atlases {[x.name for x in atlases]} -- pass --atlas")
    return atlases[0] if atlases else None


def score(root: Path, bids: Path, half: str, atlas: int | None) -> tuple[pd.DataFrame, dict]:
    cache, frames, arrays = {}, [], {}
    for cond in CONDITIONS:
        r = condition_root(root, cond, half, atlas)
        if r is None:
            warnings.warn(f"{cond}: no results under {root / f'{cond}_half-{half}'} -- skipped")
            continue
        try:
            runs = load_runs(r)
        except SystemExit as e:  # no finished runs
            warnings.warn(f"{cond}: {e} -- skipped")
            continue
        print(f"[heldout conditions] {cond}: {len(runs)} runs under {r}")
        rows, arrays[cond] = [], {}
        for k, run in enumerate(runs):
            res = score_run(run, bids, cache)
            if res is None:
                continue
            rows.append(res[0])
            arrays[cond][run.sid] = res[1]
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(runs)}")
        frames.append(pd.DataFrame(rows).assign(condition=cond))
    if not frames:
        raise SystemExit(f"no scored runs under {root}")
    return pd.concat(frames, ignore_index=True), arrays


# ---------------------------------------------------------------------------
# template leadfield (leave-one-out mean region-level gain matrix)

def add_template_lf(arrays: dict, gains_dir: Path) -> bool:
    """``psd_tlf`` for every run in ``arrays`` (all conditions): its saved
    fitted source activity through the mean gain matrix of the OTHER
    subjects, on its own channels (by name) and regions (connectome axis)."""
    files = {f.stem: f for f in gains_dir.glob("*.npz")} if gains_dir and gains_dir.is_dir() else {}
    sids = sorted(set().union(*(set(a) for a in arrays.values())))
    missing = [s for s in sids if s not in files]
    if not files or missing:
        warnings.warn(f"template LF control skipped: no gain matrix for {len(missing)} subjects in {gains_dir} "
                      "(run region_gains.py)")
        return False
    gains = {s: np.load(files[s]) for s in sids}
    names = sorted(set().union(*(set(g["electrodes"].tolist()) for g in gains.values())))
    row = {n: k for k, n in enumerate(names)}
    n_conn = 1 + max(int(g["to_conn"].max()) for g in gains.values())
    total, count = np.zeros((len(names), n_conn)), np.zeros((len(names), n_conn))
    own = {}
    for s, g in gains.items():
        M = np.zeros((len(names), n_conn))
        r = [row[e] for e in g["electrodes"].tolist()]
        M[np.ix_(r, g["to_conn"])] = g["G"]
        C = np.zeros_like(M)
        C[np.ix_(r, g["to_conn"])] = 1.0
        own[s] = (M, C)
        total += M
        count += C
    for cond in arrays.values():
        for s, a in cond.items():
            M, C = own[s]
            with np.errstate(invalid="ignore", divide="ignore"):
                T = np.nan_to_num((total - M) / (count - C))    # regions no other subject has -> 0
            Gt = T[np.ix_([row[n] for n in a["names"]], a["to_conn"])]
            a["psd_tlf"] = psd(Gt @ a["src"])
    print(f"[template LF] leave-one-out mean of {len(gains) - 1} head models per subject")
    return True


# ---------------------------------------------------------------------------
# cross-half identification

def _eeg_norm(P: np.ndarray, freqs, fmin, fmax) -> np.ndarray:
    b = _band(freqs, fmin, fmax)
    L = np.log10(smooth(P)[:, b])
    return (L - L.mean(1, keepdims=True)) / L.std(1, keepdims=True)


def eeg_S(model: list[dict], data: list[dict], mkey: str, dkey: str) -> np.ndarray:
    """``spectral_similarity`` of every model x data pair, vectorized, on the
    channels every subject has."""
    chans = sorted(set.intersection(*(set(a["names"]) for a in model + data)))
    def stack(arrs, key):
        return np.stack([_eeg_norm(a[key][[a["names"].index(c) for c in chans]], a["freqs"], a["fmin"], a["fmax"])
                         for a in arrs])
    M, D = stack(model, mkey), stack(data, dkey)                         # (n, C, F)
    return np.stack([np.median((M[i][None] * D).mean(2), axis=1) for i in range(len(M))])


def fc_S(model: list[dict], data: list[dict], mkey: str, dkey: str, rank: bool = False) -> tuple[np.ndarray, int]:
    """Pearson (Spearman with ``rank``) of every model x data FC upper triangle
    on the connectome nodes every subject kept."""
    common = sorted(set.intersection(*(set(a["to_conn"].tolist()) for a in model + data)))
    def vec(a, key):
        pos = [int(np.where(a["to_conn"] == c)[0][0]) for c in common]
        v = upper(a[key][np.ix_(pos, pos)])
        v = stats.rankdata(v) if rank else v
        return (v - v.mean()) / v.std()
    M = np.stack([vec(a, mkey) for a in model])
    D = np.stack([vec(a, dkey) for a in data])
    return M @ D.T / M.shape[1], len(common)


def self_advantage(S: np.ndarray) -> np.ndarray:
    off = ~np.eye(len(S), dtype=bool)
    return np.diag(S) - np.array([S[i, off[i]].mean() for i in range(len(S))])


def identification(arrays: dict, n_perm: int, rng, out: Out) -> dict:
    models = [m for m in ID_MODELS if m in arrays]
    if len(models) < 2:
        warnings.warn(f"identification needs {ID_MODELS}, have {models} -- skipped")
        return {}, None, []
    sids = sorted(set.intersection(*(set(arrays[m]) for m in models)))
    print(f"[identification] {len(sids)} subjects with {' and '.join(models)} fits")
    data = [arrays[models[0]][s] for s in sids]          # half-A / half-B data: same for every model

    S = {"eeg": {}, "fc": {}, "fcd": {}}
    for m in models:
        mod = [arrays[m][s] for s in sids]
        S["eeg"][m] = eeg_S(mod, data, "psd_sim", "psd_test")
        S["fc"][m], n_nodes = fc_S(mod, data, "fc_sim", "fc_test")
        S["fcd"][m] = -ks_matrix([a["fcd_sim"] for a in mod], [a["fcd_test"] for a in data])
    mod = [arrays[REF][s] for s in sids]
    S["eeg"]["unfitted"] = eeg_S(mod, data, "psd_init", "psd_test")
    if "psd_tlf" in mod[0]:
        S["eeg"]["template LF"] = eeg_S(mod, data, "psd_tlf", "psd_test")
    S["eeg"]["data"] = eeg_S(data, data, "psd_train", "psd_test")
    S["fc"]["data"], _ = fc_S(data, data, "fc_train", "fc_test")
    S["fcd"]["data"] = -ks_matrix([a["fcd_train"] for a in data], [a["fcd_test"] for a in data])
    S["fc"]["own SC"], _ = fc_S(data, data, "sc", "fc_test", rank=True)

    num = {"n": len(sids), "fc_common_nodes": n_nodes}
    for kind, mats in S.items():
        num[kind] = {name: identifiability(M, n_perm, rng) for name, M in mats.items()}
        sa = {name: self_advantage(M) for name, M in mats.items()}
        num[kind]["self_advantage"] = {name: summary(v) for name, v in sa.items()}
        num[kind]["joint_vs_template_self_advantage"] = wilcoxon(sa["joint"], sa["template-sc"])
        for ctrl in ("unfitted", "template LF"):
            if ctrl in sa:
                num[kind][f"joint_vs_{ctrl.replace(' ', '_')}_self_advantage"] = wilcoxon(sa["joint"], sa[ctrl])
        for name, M in mats.items():
            out.table(pd.DataFrame(M, index=sids, columns=sids),
                      f"identification_{kind}_{name.replace(' ', '_')}", index=True)
    fig_identification(S, num, out)
    return num, S, sids


# ---------------------------------------------------------------------------
# leave-one-subject-out group reference

def group_reference(data: dict[str, dict], fcd_ks_data: np.ndarray | None, ks_sids: list[str]) -> pd.DataFrame:
    """What a generic, population-level prediction scores on each subject's
    held-out half: the OTHER subjects' empirical half-A data, scored against
    subject j's half B with the model metrics.

      EEG  others' mean PSD per channel (each subject's PSD first scaled to
           unit mean fitted-band power, so no subject dominates)
      FC   others' mean FC on j's own nodes (connectome axis, nan-mean)
      FCD  KS vs the pooled FCD values of all others (``fcd_ks_group``), and
           the median KS vs each other subject separately
           (``fcd_ks_other_median``)
    """
    sids = sorted(data)
    n_conn = 1 + max(int(a["to_conn"].max()) for a in data.values())
    rows_of = {s: {c: k for k, c in enumerate(a["names"])} for s, a in data.items()}
    norm = {}
    for s, a in data.items():
        b = _band(a["freqs"], a["fmin"], a["fmax"])
        norm[s] = a["psd_train"] / a["psd_train"][:, b].mean()
    FC = np.full((len(sids), n_conn, n_conn), np.nan)
    for k, s in enumerate(sids):
        t = data[s]["to_conn"]
        FC[k][np.ix_(t, t)] = data[s]["fc_train"]
    fcd_all = {s: data[s]["fcd_train"] for s in sids}
    ks_pos = {s: k for k, s in enumerate(ks_sids)}

    rows = []
    for j, s in enumerate(sids):
        a = data[s]
        others = [o for o in sids if o != s]
        G = np.stack([np.mean([norm[o][rows_of[o][c]] for o in others if c in rows_of[o]], axis=0)
                      for c in a["names"]])
        m = eeg_metrics(G, a["psd_test"], a["freqs"], a["names"], a["fmin"], a["fmax"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fc_grp = np.nanmean(np.delete(FC, j, axis=0), axis=0)[np.ix_(a["to_conn"], a["to_conn"])]
        pooled = np.sort(np.concatenate([fcd_all[o] for o in others]))
        row = {"subject": s, "spec_r_group": m["spec_r"], "pow_topo_r_group": m["pow_topo_r"],
               "fc_r_group": fc_r(fc_grp, a["fc_test"]), "fcd_ks_group": ks_sorted(pooled, a["fcd_test"])}
        if fcd_ks_data is not None and s in ks_pos:
            col = fcd_ks_data[:, ks_pos[s]]
            row["fcd_ks_other_median"] = float(np.median(np.delete(col, ks_pos[s])))
        rows.append(row)
    return pd.DataFrame(rows)


def eeg_controls_table(arrays: dict) -> pd.DataFrame:
    """Held-out EEG scores of the joint fit and its two controls, per subject."""
    rows = []
    for s, a in sorted(arrays[REF].items()):
        r = {"subject": s}
        for tag, key in (("joint", "psd_sim"), ("unfitted", "psd_init"), ("template_lf", "psd_tlf")):
            if key in a:
                m = eeg_metrics(a[key], a["psd_test"], a["freqs"], a["names"], a["fmin"], a["fmax"])
                r |= {f"spec_r_{tag}": m["spec_r"], f"pow_topo_r_{tag}": m["pow_topo_r"]}
        rows.append(r)
    return pd.DataFrame(rows)


def fig_group_reference(df: pd.DataFrame, grp: pd.DataFrame, models: list[str], out: Out) -> None:
    colors = {"joint": C_FIT, "template-sc": C_TMPL}
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8), layout="constrained")
    for ax, (key, lab, hib), letter in zip(axs, METRICS, "abcd"):
        data = [df.loc[df.condition == m, f"{key}_test"] for m in models] + [grp[f"{key}_group"]]
        _box(ax, data, [LABELS[m] for m in models] + ["others'\ndata"],
             [colors[m] for m in models] + [NEUTRAL_C],
             f"{lab}, held-out half" + ("" if hib else "\n(lower = better)"))
        ceil = float(np.nanmedian(df.drop_duplicates("subject")[f"{key}_ceil"]))
        ax.axhline(ceil, color=INK_2, lw=0.8, ls="--")
        ax.text(-0.45, ceil, "own half vs half", ha="left", va="bottom", fontsize=6, color=INK_2)
        ax.tick_params(axis="x", labelsize=6.5)
        panel(ax, letter)
    out.fig(fig, "fig_heldout_group_reference")


# ---------------------------------------------------------------------------
# figures

def fig_conditions(df: pd.DataFrame, conds: list[str], out: Out) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8), layout="constrained")
    for ax, (key, lab, hib), letter in zip(axs, METRICS, "abcd"):
        _box(ax, [df.loc[df.condition == c, f"{key}_test"] for c in conds],
             [LABELS[c] for c in conds], [C_ALT] * len(conds),
             f"{lab}, held-out half" + ("" if hib else "\n(lower = better)"))
        ceil = float(np.nanmedian(df.drop_duplicates("subject")[f"{key}_ceil"]))
        ax.axhline(ceil, color=INK_2, lw=0.8, ls="--")
        ax.text(-0.45, ceil, "half vs half", ha="left", va="bottom", fontsize=6, color=INK_2)
        ax.tick_params(axis="x", labelsize=6.5)
        panel(ax, letter)
    out.fig(fig, "fig_heldout_conditions")


def fig_vs_ref(wide: dict, conds: list[str], out: Out) -> None:
    others = [c for c in conds if c != REF]
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8), layout="constrained")
    for ax, (key, lab, hib), letter in zip(axs, METRICS, "abcd"):
        w = wide[key]
        _box(ax, [w[c] - w[REF] for c in others], [LABELS[c] for c in others], [C_ALT] * len(others),
             f"{lab}: condition - joint" + ("" if hib else "\n(> 0 = worse than joint)"), ref=0)
        ax.tick_params(axis="x", labelsize=6.5)
        panel(ax, letter)
    out.fig(fig, "fig_heldout_vs_joint")


def fig_identification(S: dict, num: dict, out: Out) -> None:
    colors = {"joint": C_FIT, "template-sc": C_TMPL, "data": NEUTRAL_C, "own SC": C_SC,
              "unfitted": C_UNFIT, "template LF": C_TLF}
    names = {"joint": "joint", "template-sc": "template\nSC", "data": "data\nA vs B", "own SC": "own SC",
             "unfitted": "unfitted\nmodel", "template LF": "template\nLF"}
    titles = {"eeg": "EEG spectra", "fc": "FC", "fcd": "FCD (-KS)"}
    widths = [len(m) for m in S.values()]
    fig, axs = plt.subplots(1, 3, figsize=(1.0 * sum(widths) + 1.5, 2.9), layout="constrained",
                            gridspec_kw={"width_ratios": widths})
    for ax, (kind, mats), letter in zip(axs, S.items(), "abc"):
        keys = list(mats)
        _box(ax, [self_advantage(mats[k]) for k in keys], [names[k] for k in keys], [colors[k] for k in keys],
             "own - mean other", ref=0)
        top = ax.get_ylim()[1]
        for p, k in enumerate(keys):
            acc = num[kind][k]["acc_data_to_model"]
            ax.text(p, top, f"{100 * acc:.0f}%", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_title(f"{titles[kind]}\n(% held-out data identified)", pad=12)
        ax.tick_params(axis="x", labelsize=6.5)
        panel(ax, letter)
    out.fig(fig, "fig_heldout_identification")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="folder with <condition>_half-A/atlas-<n>/")
    ap.add_argument("--bids", type=Path, default=DEFAULT_BIDS)
    ap.add_argument("--half", default="A", choices=("A", "B"), help="the half the fits were trained on")
    ap.add_argument("--atlas", type=int, default=None, help="only if a condition folder holds several")
    ap.add_argument("--n-perm", type=int, default=1000, help="identification permutation null")
    ap.add_argument("--gains", type=Path, default=None,
                    help="region_gains.py output (default: <root>/../region_gains) -- template-LF control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/article")
    args = ap.parse_args()
    out = Out(args.out or args.root / "article")
    style()
    rng = np.random.default_rng(args.seed)

    df, arrays = score(args.root, args.bids, args.half, args.atlas)
    for key, _, hib in METRICS:   # > 0 = worse on the held-out half
        df[f"{key}_gap"] = (df[f"{key}_train"] - df[f"{key}_test"]) * (1 if hib else -1)
    out.table(df, "heldout_conditions")
    conds = [c for c in CONDITIONS if c in set(df.condition)]

    # subject x condition, only subjects every present condition finished
    wide = {key: df.pivot(index="subject", columns="condition", values=f"{key}_test")[conds].dropna()
            for key, _, _ in METRICS}
    n_common = len(wide["fc_r"])
    print(f"[heldout conditions] {', '.join(f'{c}: {(df.condition == c).sum()}' for c in conds)} subjects; "
          f"{n_common} finished every condition (used for the paired tests)")

    num = {"n_per_condition": {c: int((df.condition == c).sum()) for c in conds}, "n_paired": n_common,
           "higher_is_better": {k: hib for k, _, hib in METRICS},
           "ceiling": {k: summary(df.drop_duplicates("subject")[f"{k}_ceil"]) for k, _, _ in METRICS}}
    for c in conds:
        d = df[df.condition == c]
        num[c] = {k: {"train": summary(d[f"{k}_train"]), "test": summary(d[f"{k}_test"]),
                      "gap": summary(d[f"{k}_gap"]), "test_vs_train": wilcoxon(d[f"{k}_test"], d[f"{k}_train"])}
                  for k, _, _ in METRICS}
    if REF in conds:
        # sign_effect / median_diff > 0: condition > joint (for fcd_ks that is WORSE)
        num["test_vs_joint"] = {c: {k: wilcoxon(wide[k][c], wide[k][REF]) for k, _, _ in METRICS}
                                for c in conds if c != REF}
        fig_vs_ref(wide, conds, out)
    else:
        warnings.warn("no joint results -- skipping the comparison to joint")
    fig_conditions(df, conds, out)

    has_tlf = REF in arrays and add_template_lf(arrays, args.gains or args.root.parent / "region_gains")
    if REF in arrays:
        ctrl = eeg_controls_table(arrays)
        out.table(ctrl, "heldout_eeg_controls")
        num["eeg_controls"] = {"template_lf": has_tlf,
                               **{c: summary(ctrl[c]) for c in ctrl.columns if c != "subject"}}
        for tag in ("unfitted", "template_lf"):
            if f"spec_r_{tag}" in ctrl:
                num["eeg_controls"][f"joint_vs_{tag}"] = {
                    k: wilcoxon(ctrl[f"{k}_joint"], ctrl[f"{k}_{tag}"]) for k in ("spec_r", "pow_topo_r")}
    num["identification"], S_id, id_sids = identification(arrays, args.n_perm, rng, out)

    # leave-one-subject-out group reference (empirical data are the same in every condition)
    data = arrays[REF] if REF in arrays else next(iter(arrays.values()))
    grp = group_reference(data, None if S_id is None else -S_id["fcd"]["data"], id_sids)
    out.table(grp, "heldout_group_reference")
    models = [m for m in ID_MODELS if m in conds]
    num["group_reference"] = {"n": len(grp), "how": "others' empirical half A vs subject's held-out half B",
                              **{c: summary(grp[c]) for c in grp.columns if c != "subject"}}
    for m in models:
        w = df[df.condition == m].merge(grp, on="subject")
        # median_diff / sign_effect > 0: model > group (for fcd_ks that is WORSE)
        num["group_reference"][f"{m}_vs_group"] = {k: wilcoxon(w[f"{k}_test"], w[f"{k}_group"])
                                                   for k, _, _ in METRICS}
    fig_group_reference(df, grp, models, out)
    out.numbers("heldout_conditions", num)

    med = df.groupby("condition")[[f"{k}_test" for k, _, _ in METRICS]].median().reindex(conds)
    print("\nmedian held-out score per condition (fcd_ks: lower = better):\n" + med.round(3).to_string())
    print("\nleave-one-subject-out group reference (others' data vs held-out half), median:")
    print("  " + "  ".join(f"{c}: {grp[c].median():.3f}" for c in grp.columns if c != "subject"))
    if num["identification"]:
        print("\nheld-out identification accuracy (data -> model), chance "
              f"{100 / num['identification']['n']:.1f}%:")
        for kind in ("eeg", "fc", "fcd"):
            r = num["identification"][kind]
            print(f"  {kind:4s} " + "  ".join(f"{k}: {100 * r[k]['acc_data_to_model']:.0f}%"
                                               for k in r if isinstance(r[k], dict) and "acc_data_to_model" in r[k]))


if __name__ == "__main__":
    main()
