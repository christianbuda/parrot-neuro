#!/usr/bin/env python
"""Article section 2 -- the model reproduces each subject's EEG and BOLD.

From one population of fits (default ``new_leadfields/1/atlas-100``) and
the BIDS derivatives, writes into ``--out``:

  EEG, example subject (fig2_eeg_example)
      empirical vs simulated PSD (linear) at a few channels + the scalp
      topography of fitted-band power side by side.
  EEG, across subjects (fig2_eeg_population, tables/fit_quality_subjects.csv)
      per-channel spectral correlation and fitted-band power-topography
      correlation -- instead of the raw loss. (No alpha peak: built for
      eyes-open data, where the alpha peak is weak.)
  BOLD (fig2_bold)
      empirical vs simulated FC (example), FCD histograms overlaid,
      fc_corr distribution.
  Baselines (fig2_baselines)
      SC-FC correlation per subject; the model at its starting parameters;
      noise ceilings: FC between the two halves of the empirical run, EEG
      PSD between two halves of the chunks -- and, because the simulated
      PSD is ONE 2-s realization, between one empirical chunk and the rest.
  Subject specificity (fig2_specificity)
      subject i's fitted model vs subject j's data, for EEG spectra and FC,
      plus subject i's SC vs subject j's FC (the baseline: how much of the
      FC specificity the connectome alone already carries); identification
      accuracy, differential identifiability, permutation p.
  Main figure (fig2_fit_quality)
      the four above merged: a example EEG, b example FC + FCD, c EEG
      metrics across subjects, d FC r vs start / SC-FC / half-vs-half and
      the leave-one-subject-out population reference (others' mean FC).
  Held-out data (fig2_heldout, only with ``--heldout-root``)
      fits made on half the EEG chunks / half the BOLD run
      (``gpu_fit.py variant --variant half-A``) scored on the other half.

    pixi run python examples/article/fit_quality.py \\
        --root new_leadfields/1/atlas-100 --bids /srv/nfs-data/sisko/christian/parrot_LEMON

Reads saved results only (no jax / GPU).
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from _common import (C_ALT, C_FIT, C_INIT, C_SC, DEFAULT_BIDS, DEFAULT_ROOT, INK_2, NEUTRAL_C, POPULATION,
                     SPLIT_HALF, _band,
                     Out, Subject, band_power_topo, bandpass_bold, channel_names, eeg_chunks, eeg_metrics, fc, fc_r, fcd_ks,
                     holdout_blocks, load_runs, mean_fd, panel, participants, plt, psd, smooth,
                     spectral_similarity, style, summary, to_conn, upper, wilcoxon)

EXAMPLE_CHANNELS = ["Fz", "Cz", "Pz", "Oz"]


# ---------------------------------------------------------------------------
# per-subject metrics

def subject_row(run, subj, args, rng) -> tuple[dict, dict]:
    """All per-subject numbers + the arrays the example / specificity panels need."""
    z, cfg = run.sim, run.cfg
    freqs = z["eeg_freqs"]
    names = channel_names(run, subj)
    fmin, fmax = cfg["fmin"], cfg["fmax"]
    row = {"subject": run.sid, "n_nodes": int(z["fc_emp"].shape[0])}

    # -- EEG: fitted + start params
    for tag, key in (("fit", "eeg_psd_sim"), ("init", "eeg_psd_sim_init")):
        for k, v in eeg_metrics(z[key], z["eeg_psd_target"], freqs, names, fmin, fmax).items():
            row[f"{k}_{tag}" if not k.endswith("_emp") else k] = v

    # -- EEG noise ceilings from the subject's own chunks
    chunks, _ = eeg_chunks(subj, cfg["eeg_task"], cfg["chunk_length"])
    P = np.stack([psd(c) for c in chunks])
    row["n_chunks"] = len(chunks)
    half = holdout_blocks(len(chunks), args.block_chunks)
    m = eeg_metrics(P[half == 0].mean(0), P[half == 1].mean(0), freqs, names, fmin, fmax)
    row.update({"ceil_half_spec_r": m["spec_r"], "ceil_half_pow_topo_r": m["pow_topo_r"]})
    picks = rng.choice(len(chunks), size=min(args.n_single_chunks, len(chunks)), replace=False)
    single = []
    for i in picks:
        rest = np.delete(P, i, axis=0).mean(0)
        single.append(eeg_metrics(P[i], rest, freqs, names, fmin, fmax))
    single = pd.DataFrame(single)
    row.update({"ceil_chunk_spec_r": single.spec_r.median(), "ceil_chunk_pow_topo_r": single.pow_topo_r.median()})

    # -- BOLD
    skip = int(z["bold_skip_trs"])
    row["fc_r_fit"] = fc_r(z["fc_sim"], z["fc_emp"])
    row["fc_r_init"] = fc_r(z["fc_sim_init"], z["fc_emp"])
    if "fcd_sim" in z.files:
        row["fcd_ks_fit"] = fcd_ks(z["fcd_sim"], z["fcd_emp"])
        row["fcd_ks_init"] = fcd_ks(z["fcd_sim_init"], z["fcd_emp"])
    emp = np.asarray(z["bold_emp"])[skip:]
    h = len(emp) // 2
    r_half = fc_r(fc(emp[:h]), fc(emp[h:]))
    row["ceil_fc_half_r"] = r_half
    row["ceil_fc_sb"] = 2 * r_half / (1 + r_half)

    W = subj.load.weights(cfg["atlas"], normalized=True, fmri_aligned=True)
    w, f = upper(W), upper(z["fc_emp"])
    row["sc_fc_r"] = float(np.corrcoef(w, f)[0, 1])
    nz = w > 0
    row["sc_fc_r_log"] = float(np.corrcoef(np.log10(w[nz]), f[nz])[0, 1])
    row["sc_fc_r_best"] = max(row["sc_fc_r"], row["sc_fc_r_log"])
    row["sc_fc_rho"] = float(stats.spearmanr(w, f)[0])
    row["mean_fd"] = mean_fd(subj, cfg["fmri_task"])

    arrays = {"names": names, "freqs": freqs, "psd_sim": z["eeg_psd_sim"], "psd_emp": z["eeg_psd_target"],
              "to_conn": to_conn(subj, cfg), "fc_sim": z["fc_sim"], "fc_emp": z["fc_emp"],
              "sc": np.asarray(W)}
    return row, arrays


# ---------------------------------------------------------------------------
# specificity: subject i's model vs subject j's data

def identifiability(S: np.ndarray, n_perm: int, rng) -> dict:
    """``S[i, j]`` = similarity of model i to data j (higher = closer)."""
    n = len(S)
    off = ~np.eye(n, dtype=bool)
    diag = np.diag(S)
    acc_row = float(np.mean(np.nanargmax(S, axis=1) == np.arange(n)))   # which data fits my model best?
    acc_col = float(np.mean(np.nanargmax(S, axis=0) == np.arange(n)))   # which model fits my data best?
    rank = np.array([np.mean(S[i, off[i]] < diag[i]) for i in range(n)])  # percentile of own data
    idiff = float(np.nanmean(diag) - np.nanmean(S[off]))
    null = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        null.append(np.nanmean(S[np.arange(n), p]) - np.nanmean(S[off]))
    return {"n": n, "acc_model_to_data": acc_row, "acc_data_to_model": acc_col, "chance": 1 / n,
            "own_rank_median": float(np.median(rank)), "idiff": idiff,
            "self_mean": float(np.nanmean(diag)), "other_mean": float(np.nanmean(S[off])),
            "p_perm": float((1 + np.sum(np.array(null) >= idiff)) / (1 + n_perm)),
            "frac_self_beats_mean_other": float(np.mean(diag > np.array([np.nanmean(S[i, off[i]]) for i in range(n)])))}


def eeg_specificity(arrs: list[dict], fmin: float, fmax: float) -> np.ndarray:
    chans = sorted(set.intersection(*(set(a["names"]) for a in arrs)))
    idx = [[a["names"].index(c) for c in chans] for a in arrs]
    n = len(arrs)
    S = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            S[i, j] = spectral_similarity(arrs[i]["psd_sim"][idx[i]], arrs[j]["psd_emp"][idx[j]],
                                          arrs[i]["freqs"], fmin, fmax)
    return S


def fc_specificity(arrs: list[dict]) -> tuple[np.ndarray, np.ndarray, int]:
    """FC similarity on the connectome nodes every subject kept: model FC of
    subject i vs empirical FC of subject j (Pearson), and the baseline SC of
    subject i vs empirical FC of subject j (Spearman: scale-free, so no
    linear-vs-log choice for the heavy-tailed, zero-filled weights)."""
    common = sorted(set.intersection(*(set(a["to_conn"].tolist()) for a in arrs)))

    def vec(a, key, rank=False):
        pos = [int(np.where(a["to_conn"] == c)[0][0]) for c in common]
        v = upper(a[key][np.ix_(pos, pos)])
        v = stats.rankdata(v) if rank else v
        return (v - v.mean()) / v.std()
    Vs = np.stack([vec(a, "fc_sim") for a in arrs])
    Ve = np.stack([vec(a, "fc_emp") for a in arrs])
    Vsc = np.stack([vec(a, "sc", rank=True) for a in arrs])
    Ve_r = np.stack([vec(a, "fc_emp", rank=True) for a in arrs])
    return Vs @ Ve.T / Vs.shape[1], Vsc @ Ve_r.T / Vsc.shape[1], len(common)


def group_fc_reference(arrs: list[dict]) -> np.ndarray:
    """Leave-one-subject-out population reference, in-sample: the mean
    empirical FC of the OTHER subjects (on subject j's own nodes, connectome
    axis, nan-mean) correlated with subject j's empirical FC. What a generic,
    non-personalised prediction scores."""
    n_conn = 1 + max(int(a["to_conn"].max()) for a in arrs)
    FC = np.full((len(arrs), n_conn, n_conn), np.nan)
    for k, a in enumerate(arrs):
        t = a["to_conn"]
        FC[k][np.ix_(t, t)] = a["fc_emp"]
    tot = np.nansum(FC, axis=0)
    cnt = np.sum(np.isfinite(FC), axis=0)
    out = np.empty(len(arrs))
    for j, a in enumerate(arrs):
        t = a["to_conn"]
        own = np.nan_to_num(FC[j][np.ix_(t, t)])
        c = cnt[np.ix_(t, t)] - 1
        with np.errstate(invalid="ignore", divide="ignore"):
            grp = (tot[np.ix_(t, t)] - own) / c
        out[j] = fc_r(grp, a["fc_emp"])
    return out


def group_eeg_reference(arrs: list[dict], fmin: float, fmax: float) -> pd.DataFrame:
    """In-sample leave-one-subject-out EEG reference: per channel, the mean
    empirical PSD of the OTHER subjects (each scaled to unit mean
    fitted-band power, so no subject dominates), scored against subject j's
    empirical PSD with the model metrics (as heldout_conditions.group_reference)."""
    freqs = arrs[0]["freqs"]
    assert all(np.array_equal(a["freqs"], freqs) for a in arrs), "frequency grids differ"
    chans = sorted(set().union(*(a["names"] for a in arrs)))
    ci = {c: k for k, c in enumerate(chans)}
    b = _band(freqs, fmin, fmax)
    P = np.full((len(arrs), len(chans), len(freqs)), np.nan)
    for k, a in enumerate(arrs):
        P[k, [ci[c] for c in a["names"]]] = a["psd_emp"] / a["psd_emp"][:, b].mean()
    tot, cnt = np.nansum(P, axis=0), np.sum(np.isfinite(P), axis=0)
    rows = []
    for k, a in enumerate(arrs):
        idx = [ci[c] for c in a["names"]]
        own = P[k, idx]
        G = (tot[idx] - own) / (cnt[idx] - 1)
        m = eeg_metrics(G, a["psd_emp"], freqs, a["names"], fmin, fmax)
        rows.append({"spec_r_group": m["spec_r"], "pow_topo_r_group": m["pow_topo_r"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# held-out

def heldout(root: Path, bids: Path, base: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run in load_runs(root):
        f = run.path / "holdout.json"
        if not f.exists():
            continue
        ho = json.loads(f.read_text())
        subj = Subject(str(bids), run.sid)
        z, cfg = run.sim, run.cfg
        freqs, names = z["eeg_freqs"], channel_names(run, subj)
        chunks, _ = eeg_chunks(subj, cfg["eeg_task"], cfg["chunk_length"])
        P = np.stack([psd(c) for c in chunks])
        lab = holdout_blocks(len(chunks), ho["block_chunks"])
        train, test = P[lab == ho["eeg_half"]].mean(0), P[lab != ho["eeg_half"]].mean(0)
        assert np.allclose(train, z["eeg_psd_target"]), f"{run.sid}: train half != fit target"
        m_in = eeg_metrics(z["eeg_psd_sim"], train, freqs, names, cfg["fmin"], cfg["fmax"])
        m_out = eeg_metrics(z["eeg_psd_sim"], test, freqs, names, cfg["fmin"], cfg["fmax"])
        m_ceil = eeg_metrics(train, test, freqs, names, cfg["fmin"], cfg["fmax"])

        skip = int(z["bold_skip_trs"])
        full = np.asarray(subj.load.fmri_timeseries(variant="conn", task=cfg["fmri_task"])[f"ts_{cfg['atlas']}"])
        keep = np.asarray(subj.load.fmri_keep(cfg["atlas"], cfg["fmri_task"]))
        X = full[keep].T
        a, b = ho["bold_train_trs"], ho["bold_test_trs"]
        fc_train, fc_test = fc(X[a[0]:a[1]][skip:]), fc(X[b[0]:b[1]][skip:])
        rows.append({
            "subject": run.sid, "half": ho["eeg_half"],
            "spec_r_train": m_in["spec_r"], "spec_r_test": m_out["spec_r"], "spec_r_ceil": m_ceil["spec_r"],
            "pow_topo_r_train": m_in["pow_topo_r"], "pow_topo_r_test": m_out["pow_topo_r"],
            "pow_topo_r_ceil": m_ceil["pow_topo_r"],
            "fc_r_train": fc_r(z["fc_sim"], fc_train), "fc_r_test": fc_r(z["fc_sim"], fc_test),
            "fc_r_ceil": fc_r(fc_train, fc_test),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.merge(base[["subject", "fc_r_fit", "spec_r_fit"]].rename(
            columns={"fc_r_fit": "fc_r_fullfit", "spec_r_fit": "spec_r_fullfit"}), on="subject", how="left")
    return df


# ---------------------------------------------------------------------------
# figures

def _box(ax, data: list, labels: list, colors: list, ylabel: str, ref=None, ref_label=None):
    pos = np.arange(len(data))
    for p, d, c in zip(pos, data, colors):
        d = np.asarray(d, float)
        d = d[np.isfinite(d)]
        ax.boxplot(d, positions=[p], widths=0.5, showfliers=False, patch_artist=True,
                   medianprops={"color": "white", "lw": 1.5},
                   boxprops={"facecolor": c, "edgecolor": c}, whiskerprops={"color": c}, capprops={"color": c})
        jit = np.random.default_rng(0).uniform(-0.18, 0.18, len(d))
        ax.scatter(p + jit, d, s=4, color=c, alpha=0.35, lw=0, zorder=3)
    if ref is not None:
        ax.axhline(ref, color=INK_2, lw=0.8, ls="--")
        if ref_label:
            ax.text(len(data) - 0.5, ref, ref_label, ha="right", va="bottom", fontsize=6, color=INK_2)
    ax.set_xticks(pos, labels)
    ax.set_ylabel(ylabel)


def _topo(ax, pos2d: dict, names: list[str], values: np.ndarray, vmin, vmax, title, cmap="viridis"):
    from matplotlib.tri import Triangulation
    xy = np.array([pos2d[n] for n in names])        # (right, front): nose up, left on the left
    tri = Triangulation(xy[:, 0], xy[:, 1])
    cs = ax.tricontourf(tri, values, levels=np.linspace(vmin, vmax, 12), cmap=cmap, extend="both")
    ax.scatter(xy[:, 0], xy[:, 1], s=3, color="white", lw=0)
    r = np.abs(xy).max() * 1.08
    ax.add_patch(plt.Circle((0, 0), r, fill=False, color=INK_2, lw=0.8))
    ax.plot([-0.12 * r, 0, 0.12 * r], [r, 1.12 * r, r], color=INK_2, lw=0.8)
    for x, t in ((-1.1 * r, "L"), (1.1 * r, "R")):
        ax.text(x, 0, t, ha="center", va="center", fontsize=7, color=INK_2)
    ax.set_xlim(-1.15 * r, 1.15 * r)
    ax.set_ylim(-1.15 * r, 1.2 * r)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    return cs


def fig_eeg_example(arr: dict, row: dict, pos2d: dict, cfg: dict, out: Out) -> None:
    freqs, names = arr["freqs"], arr["names"]
    fmin, fmax = cfg["fmin"], cfg["fmax"]
    band = (freqs >= fmin) & (freqs <= 30)
    S, E = smooth(arr["psd_sim"]), smooth(arr["psd_emp"])
    fit = (freqs >= fmin) & (freqs <= fmax)
    chans = [c for c in EXAMPLE_CHANNELS if c in names] or names[:4]
    fig = plt.figure(figsize=(7.2, 5.0), layout="constrained")
    fig.suptitle(f"sub-{row['subject']}: spectral r = {row['spec_r_fit']:.2f}, "
                 f"power topography r = {row['pow_topo_r_fit']:.2f}", fontsize=9)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.35], hspace=0.04)
    axs = top.subplots(1, len(chans))
    for k, (ax, c) in enumerate(zip(axs, chans)):
        i = names.index(c)
        # both scaled to their own fitted-band power, as the loss compares them
        ax.plot(freqs[band], E[i, band] / E[i, fit].sum(), color=INK_2, label="empirical")
        ax.plot(freqs[band], S[i, band] / S[i, fit].sum(), color=C_FIT, label="model")
        ax.axvspan(fmax, 30, color="#f0efec", lw=0, label="not fitted" if k == 0 else None)
        ax.set_xlim(freqs[band][0], 30)
        ax.set_ylim(bottom=0)
        ax.set_title(c)
        ax.set_xlabel("frequency (Hz)")
    axs[0].set_ylabel("relative power")
    axs[0].legend(frameon=False, loc="upper right", handlelength=1.2)
    panel(axs[0], "a")
    te, ts = band_power_topo(arr["psd_emp"], freqs, fmin, fmax), band_power_topo(arr["psd_sim"], freqs, fmin, fmax)
    lo, hi = np.percentile(np.r_[te, ts], [2, 98])
    ax1, ax2 = bottom.subplots(1, 2)
    _topo(ax1, pos2d, names, te, lo, hi, f"empirical {fmin:g}-{fmax:g} Hz power")
    cs = _topo(ax2, pos2d, names, ts, lo, hi, f"model (r = {row['pow_topo_r_fit']:.2f})")
    bottom.colorbar(cs, ax=[ax1, ax2], shrink=0.75, format="%.2f", label="power / channel mean")
    panel(ax1, "b")
    out.fig(fig, "fig2_eeg_example")


def fig_eeg_population(df: pd.DataFrame, out: Out) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.7), layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1, 0.7]})
    labels = ["start", "fitted", "1 chunk\nvs rest", "half vs\nhalf"]
    colors = [C_INIT, C_FIT, NEUTRAL_C, NEUTRAL_C]
    _box(axs[0], [df.spec_r_init, df.spec_r_fit, df.ceil_chunk_spec_r, df.ceil_half_spec_r], labels, colors,
         "spectral r (median over channels)")
    axs[0].set_title("spectral shape")
    panel(axs[0], "a")
    _box(axs[1], [df.pow_topo_r_init, df.pow_topo_r_fit, df.ceil_chunk_pow_topo_r, df.ceil_half_pow_topo_r],
         labels, colors, "power topography r")
    axs[1].set_title("scalp distribution of power")
    panel(axs[1], "b")
    ax = axs[2]
    for x0, x1 in zip(df.spec_r_init, df.spec_r_fit):
        ax.plot([0, 1], [x0, x1], color=NEUTRAL_C, lw=0.4, alpha=0.5)
    ax.scatter(np.zeros(len(df)), df.spec_r_init, s=6, color=C_INIT, lw=0)
    ax.scatter(np.ones(len(df)), df.spec_r_fit, s=6, color=C_FIT, lw=0)
    ax.set_xticks([0, 1], ["start", "fitted"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("EEG spectral r")
    ax.set_title("start vs fitted")
    panel(ax, "c")
    out.fig(fig, "fig2_eeg_population")


def fig_bold(arr: dict, run, df: pd.DataFrame, regions_order, out: Out) -> None:
    z = run.sim
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4), layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1, 1.15, 0.75]})
    o = regions_order
    for k, (key, t) in enumerate((("fc_emp", "empirical FC"), ("fc_sim", f"model FC (r = {fc_r(z['fc_sim'], z['fc_emp']):.2f})"))):
        ax = axs[k]
        M = z[key][np.ix_(o, o)].copy()
        np.fill_diagonal(M, np.nan)
        lim = np.nanpercentile(np.abs(M), 98)
        ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_title(t)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        if k == 0:
            panel(ax, "a")
    ax = axs[2]
    kmin = int(run.cfg.get("dfc_kmin", 1))
    emp, sim = upper(z["fcd_emp"], kmin), upper(z["fcd_sim"], kmin)
    lo, hi = np.percentile(np.r_[emp, sim], [0.5, 99.5])
    bins = np.linspace(lo, hi, 45)
    ax.hist(emp, bins=bins, density=True, histtype="stepfilled", color=INK_2, alpha=0.35,
                          edgecolor=INK_2, lw=1.0, label="empirical", zorder=1)
    if "fcd_sim_init" in z.files:
        ax.hist(upper(z["fcd_sim_init"], kmin), bins=bins, density=True, histtype="step",
                color=C_INIT, lw=1.0, ls="--", label="start", zorder=2)
    ax.hist(sim, bins=bins, density=True, histtype="step", color=C_FIT, lw=1.6, label="model",
                          zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("FCD value")
    ax.set_ylabel("density")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("FCD distribution")
    panel(ax, "b")
    ax = axs[3]
    _box(ax, [df.fc_r_fit], [f"n = {df.fc_r_fit.notna().sum()}"], [C_FIT], "FC r (model vs data)")
    ax.set_title(f"all subjects\nmedian {df.fc_r_fit.median():.2f}")
    panel(ax, "c")
    out.fig(fig, "fig2_bold")


def fig_baselines(df: pd.DataFrame, out: Out) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.7), layout="constrained",
                            gridspec_kw={"width_ratios": [1.5, 1]})
    _box(axs[0], [df.fc_r_init, df.sc_fc_r_best, df.fc_r_fit, df.ceil_fc_half_r],
         ["model at\nstart", "SC-FC", "model\nfitted", "half vs half\n(ceiling)"],
         [C_INIT, C_SC, C_FIT, NEUTRAL_C], "FC r with empirical FC")
    panel(axs[0], "a")
    ax = axs[1]
    ax.scatter(df.sc_fc_r_best, df.fc_r_fit, s=8, color=C_FIT, lw=0, alpha=0.8)
    lim = [min(df.sc_fc_r_best.min(), df.fc_r_fit.min()) - 0.02, max(df.sc_fc_r_best.max(), df.fc_r_fit.max()) + 0.02]
    ax.plot(lim, lim, color=INK_2, lw=0.8, ls="--")
    ax.set_xlabel("SC-FC r")
    ax.set_ylabel("model FC r")
    ax.set_title(f"model > SC in {np.mean(df.fc_r_fit > df.sc_fc_r_best):.0%}")
    panel(ax, "b")
    out.fig(fig, "fig2_baselines")


def fig_specificity(S_eeg, S_fc, S_sc, ids: dict, order, out: Out) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.8), layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    fig.get_layout_engine().set(wspace=0.12)
    mats = ((S_eeg, "EEG\nmodel vs data", "a"), (S_fc, "BOLD\nmodel FC vs FC", "b"),
            (S_sc, "BOLD baseline\nSC vs FC", "c"))
    for ax, (S, t, letter) in zip(axs, mats):
        M = S[np.ix_(order, order)]
        im = ax.imshow(M, cmap="viridis", interpolation="nearest",
                       vmin=np.percentile(M, 2), vmax=np.percentile(M, 99.5))
        ax.set_xlabel("data of subject j")
        ax.set_title(t)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, location="bottom", shrink=0.8, format="%.2f", pad=0.01)
        panel(ax, letter)
    axs[0].set_ylabel("predictor of subject i\n(sorted by age)")
    d = []
    for S in (S_eeg, S_fc, S_sc):
        off = ~np.eye(len(S), dtype=bool)
        d.append(np.diag(S) - np.array([S[i, off[i]].mean() for i in range(len(S))]))
    labels = [f"{k}\n{ids[key]['acc_data_to_model']:.0%}" for k, key in (("EEG", "eeg"), ("model\nFC", "fc"),
                                                                           ("SC", "sc"))]
    _box(axs[3], d, labels, [C_FIT, C_FIT, C_SC], "own - mean other", ref=0)
    axs[3].set_title("self advantage\n(+ identification acc.)")
    panel(axs[3], "d")
    out.fig(fig, "fig2_specificity")


def fig_heldout(ho: pd.DataFrame, out: Out) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained")
    for ax, key, lab, letter in ((axs[0], "spec_r", "EEG spectral r", "a"),
                                 (axs[1], "pow_topo_r", "EEG power topography r", "b"),
                                 (axs[2], "fc_r", "FC r", "c")):
        _box(ax, [ho[f"{key}_train"], ho[f"{key}_test"], ho[f"{key}_ceil"]],
             ["fitted\nhalf", "held-out\nhalf", "half vs\nhalf"], [C_FIT, C_ALT, NEUTRAL_C], lab)
        panel(ax, letter)
    out.fig(fig, "fig2_heldout")


def _paired(ax, a, b, x0=0, x1=1):
    """Thin per-subject lines joining two boxes (start -> fitted)."""
    for y0, y1 in zip(np.asarray(a, float), np.asarray(b, float)):
        if np.isfinite(y0) and np.isfinite(y1):
            ax.plot([x0, x1], [y0, y1], color=NEUTRAL_C, lw=0.3, alpha=0.35, zorder=1)


NET_SHORT = {"VisCent": "Vis", "VisPeri": "Vis", "SomMot": "SMN", "DorsAttn": "DAN", "SalVentAttn": "VAN",
             "Limbic": "Lim", "Cont": "FPN", "Default": "DMN", "TempPar": "TP", "Cerebellum": "Cb",
             "Hippocampus": "Sub", "BasalGanglia": "Sub", "Thalamus": "Sub", "Brainstem": "Sub"}


def _net_ticks(ax, groups: list[str], label: bool):
    """Block boundaries + block names on an FC matrix whose rows are sorted by network."""
    short = [NET_SHORT.get(g, g) for g in groups]
    starts = [0] + [k for k in range(1, len(short)) if short[k] != short[k - 1]]
    ends = starts[1:] + [len(short)]
    for b in starts[1:]:
        ax.axhline(b - 0.5, color="k", lw=0.4)
        ax.axvline(b - 0.5, color="k", lw=0.4)
    centres = [(a + b - 1) / 2 for a, b in zip(starts, ends)]
    names = [short[a] for a in starts]
    ax.set_yticks(centres, names if label else [], fontsize=6)
    ax.set_xticks(centres, names, fontsize=6, rotation=90)
    ax.tick_params(length=0, pad=1)


def fig_fit_quality(arr: dict, run, row: dict, df: pd.DataFrame, pos2d: dict, regions_order, region_groups,
                    out: Out) -> None:
    """Main Fig. 2 -- one model reproduces both modalities (in-sample):
    a example EEG (PSD at 4 channels + power topography), b example FC + FCD,
    c EEG metrics across subjects, d FC r across subjects vs baselines. The
    example is the subject with the median spectral r."""
    z, cfg = run.sim, run.cfg
    freqs, names = arr["freqs"], arr["names"]
    fmin, fmax = cfg["fmin"], cfg["fmax"]
    fig = plt.figure(figsize=(7.2, 8.4), layout="constrained")
    r1, r2, r3 = fig.subfigures(3, 1, height_ratios=[1.15, 1.05, 1.1], hspace=0.03)

    # -- a: example subject EEG
    fa_psd, fa_topo = r1.subfigures(1, 2, width_ratios=[1.25, 1], wspace=0.02)
    fa_psd.suptitle(f"median subject (sub-{row['subject']}): spectral r = {row['spec_r_fit']:.2f}", fontsize=9)
    band = (freqs >= fmin) & (freqs <= 30)
    fit = (freqs >= fmin) & (freqs <= fmax)
    S, E = smooth(arr["psd_sim"]), smooth(arr["psd_emp"])
    chans = [c for c in EXAMPLE_CHANNELS if c in names] or names[:4]
    axs = fa_psd.subplots(2, 2, sharex=True)
    for k, (ax, c) in enumerate(zip(axs.flat, chans)):
        i = names.index(c)
        ax.plot(freqs[band], E[i, band] / E[i, fit].sum(), color=INK_2,
                label=f"data (mean of {int(row['n_chunks'])} 2-s chunks)")
        ax.plot(freqs[band], S[i, band] / S[i, fit].sum(), color=C_FIT, label="model (one 2-s simulation)")
        ax.axvspan(fmax, 30, color="#f0efec", lw=0, label="not fitted" if k == 0 else None)
        ax.set_xlim(freqs[band][0], 30)
        ax.set_ylim(bottom=0)
        ax.text(0.97, 0.93, c, transform=ax.transAxes, ha="right", va="top", fontsize=8, fontweight="bold")
    for ax in axs[1]:
        ax.set_xlabel("frequency (Hz)")
    for ax in axs[0]:
        ax.tick_params(labelbottom=False)
    for ax in axs[:, 0]:
        ax.set_ylabel("relative power")
    fa_psd.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False,
                  fontsize=6.5, handlelength=1.2, columnspacing=1.0)
    panel(axs[0, 0], "a")
    te = band_power_topo(arr["psd_emp"], freqs, fmin, fmax)
    ts = band_power_topo(arr["psd_sim"], freqs, fmin, fmax)
    lo, hi = np.percentile(np.r_[te, ts], [2, 98])
    t1, t2 = fa_topo.subplots(1, 2)
    _topo(t1, pos2d, names, te, lo, hi, "data")
    cs = _topo(t2, pos2d, names, ts, lo, hi, "model")
    fa_topo.suptitle(f"{fmin:g}-{fmax:g} Hz power (topography r = {row['pow_topo_r_fit']:.2f})", fontsize=9)
    cb = fa_topo.colorbar(cs, ax=[t1, t2], location="bottom", shrink=0.7, label="power / channel mean")
    cb.set_ticks(np.linspace(lo, hi, 4))
    cb.ax.xaxis.set_major_formatter("{x:.1f}")

    # -- b: example subject BOLD
    fb_fc, fb_fcd = r2.subfigures(1, 2, width_ratios=[1.6, 1], wspace=0.02)
    o = regions_order
    mats = []
    for key in ("fc_emp", "fc_sim"):
        M = z[key][np.ix_(o, o)].copy()
        np.fill_diagonal(M, np.nan)
        mats.append(M)
    lim = np.nanpercentile(np.abs(np.concatenate([m.ravel() for m in mats])), 98)
    ax1, ax2 = fb_fc.subplots(1, 2)
    for k, (ax, M, t) in enumerate(((ax1, mats[0], "data"), (ax2, mats[1], "model"))):
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_title(t)
        ax.grid(False)
        _net_ticks(ax, region_groups, label=k == 0)
    fb_fc.colorbar(im, ax=[ax1, ax2], shrink=0.8, format="%.1f", label="FC (Pearson r)")
    fb_fc.suptitle(f"static FC, one shared scale (r = {fc_r(z['fc_sim'], z['fc_emp']):.2f})", fontsize=9)
    panel(ax1, "b")
    ax = fb_fcd.subplots()
    kmin = int(cfg.get("dfc_kmin", 1))
    emp, sim = upper(z["fcd_emp"], kmin), upper(z["fcd_sim"], kmin)
    hlo, hhi = np.percentile(np.r_[emp, sim], [0.5, 99])
    bins = np.linspace(hlo, hhi, 40)
    ymax = max(np.histogram(v, bins=bins, density=True)[0].max() for v in (emp, sim))
    ax.hist(emp, bins=bins, density=True, histtype="stepfilled", color=INK_2, alpha=0.35,
            edgecolor=INK_2, lw=1.0, label="data", zorder=1)
    if "fcd_sim_init" in z.files:
        ax.hist(upper(z["fcd_sim_init"], kmin), bins=bins, density=True, histtype="step",
                color=C_INIT, lw=1.0, ls="--", label="start", zorder=2)
    ax.hist(sim, bins=bins, density=True, histtype="step", color=C_FIT, lw=1.6, label="model", zorder=3)
    ax.set_xlim(hlo, hhi)
    ax.set_ylim(0, 1.25 * ymax)
    ax.set_xlabel("FCD value")
    ax.set_ylabel("density")
    ax.legend(frameon=False, loc="upper right", fontsize=6.5)
    ttl = "FCD distribution"
    if "fcd_ks_fit" in row and np.isfinite(row["fcd_ks_fit"]):
        ttl += f"\nKS = {row['fcd_ks_fit']:.2f}"
        if np.isfinite(row.get("fcd_ks_init", np.nan)):
            ttl += f" (start {row['fcd_ks_init']:.2f})"
    ax.set_title(ttl)

    # -- c, d: all subjects; same reference set in both
    fc_, fd_ = r3.subfigures(1, 2, width_ratios=[2, 1.35], wspace=0.02)
    fc_.suptitle(f"EEG, all subjects (n = {len(df)})", fontsize=9)
    c1, c2 = fc_.subplots(1, 2)
    labels = ["start", "fitted", "single-chunk", SPLIT_HALF.replace(" reference", ""),
              POPULATION.replace(" reference", "")]
    colors = [C_INIT, C_FIT, NEUTRAL_C, NEUTRAL_C, NEUTRAL_C]
    for ax, key, lab in ((c1, "spec_r", "spectral r (median over channels)"),
                         (c2, "pow_topo_r", "power topography r")):
        _box(ax, [df[f"{key}_init"], df[f"{key}_fit"], df[f"ceil_chunk_{key}"], df[f"ceil_half_{key}"],
                  df[f"{key}_group"]], labels, colors, lab)
        _paired(ax, df[f"{key}_init"], df[f"{key}_fit"])
        _ref_bracket(ax, 2, 4)
    panel(c1, "c")
    fd_.suptitle(f"BOLD, all subjects (n = {len(df)})", fontsize=9)
    d = fd_.subplots()
    _box(d, [df.fc_r_init, df.fc_r_fit, df.sc_fc_r_best, df.ceil_fc_half_r, df.fc_r_group],
         ["start", "fitted", "SC-FC", labels[3], labels[4]],
         [C_INIT, C_FIT, C_SC, NEUTRAL_C, NEUTRAL_C], "FC r with data")
    _paired(d, df.fc_r_init, df.fc_r_fit)
    _ref_bracket(d, 3, 4)
    panel(d, "d")
    out.fig(fig, "fig2_fit_quality")


def _ref_bracket(ax, i0: int, i1: int):
    """Rotated tick labels, a divider before the empirical references, and a
    'references' label above them."""
    ax.tick_params(axis="x", rotation=35)
    for t in ax.get_xticklabels():
        t.set_ha("right")
        t.set_rotation_mode("anchor")
    ax.axvline(i0 - 0.5, color="#d8d7d2", lw=0.6)
    ax.text((i0 + i1) / 2, 1.0, "references", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=6.5, color=INK_2)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="population of fits")
    ap.add_argument("--bids", type=Path, default=DEFAULT_BIDS)
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/article")
    ap.add_argument("--example", default=None, help="example subject (default: median spectral r)")
    ap.add_argument("--block-chunks", type=int, default=15,
                    help="EEG halves = alternating blocks of this many 2-s chunks (as gpu_fit.py half-A/B)")
    ap.add_argument("--n-single-chunks", type=int, default=20, help="chunks drawn for the 1-chunk ceiling")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--heldout-root", type=Path, default=None, help="fits from gpu_fit.py --variant half-A/half-B")
    ap.add_argument("--age-split", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Out(args.out or args.root / "article")
    style()
    rng = np.random.default_rng(args.seed)

    runs = load_runs(args.root)
    print(f"[fit quality] {len(runs)} subjects under {args.root}")
    rows, arrs = [], []
    for k, run in enumerate(runs):
        row, arr = subject_row(run, Subject(str(args.bids), run.sid), args, rng)
        rows.append(row)
        arrs.append(arr)
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(runs)}")
    df = pd.DataFrame(rows)
    df["fc_r_group"] = group_fc_reference(arrs)
    df[["spec_r_group", "pow_topo_r_group"]] = group_eeg_reference(arrs, runs[0].cfg["fmin"], runs[0].cfg["fmax"]).to_numpy()
    df = df.merge(participants(args.bids, args.age_split)[["subject", "age", "sex", "old"]],
                  on="subject", how="left")
    out.table(df, "fit_quality_subjects")

    # -- headline numbers
    num = {
        "n_subjects": len(df),
        "eeg": {k: summary(df[k]) for k in ("spec_r_fit", "spec_r_init", "ceil_chunk_spec_r", "ceil_half_spec_r",
                                             "pow_topo_r_fit", "pow_topo_r_init", "ceil_chunk_pow_topo_r",
                                             "ceil_half_pow_topo_r", "spec_r_group", "pow_topo_r_group")},
        "bold": {k: summary(df[k]) for k in ("fc_r_fit", "fc_r_init", "sc_fc_r", "sc_fc_r_log", "sc_fc_r_best",
                                              "ceil_fc_half_r", "ceil_fc_sb", "fc_r_group", "fcd_ks_fit", "fcd_ks_init")
                 if k in df},
        "tests": {
            "fc_fit_vs_sc_best": wilcoxon(df.fc_r_fit, df.sc_fc_r_best),
            "fc_fit_vs_init": wilcoxon(df.fc_r_fit, df.fc_r_init),
            "spec_r_fit_vs_init": wilcoxon(df.spec_r_fit, df.spec_r_init),
            "pow_topo_fit_vs_init": wilcoxon(df.pow_topo_r_fit, df.pow_topo_r_init),
            "spec_r_fit_vs_single_chunk_ceiling": wilcoxon(df.spec_r_fit, df.ceil_chunk_spec_r),
            "fc_fit_vs_half_ceiling": wilcoxon(df.fc_r_fit, df.ceil_fc_half_r),
            "fc_fit_vs_group_loso": wilcoxon(df.fc_r_fit, df.fc_r_group),
        },
        "fc_fit_over_ceiling_median": float(np.median(df.fc_r_fit / df.ceil_fc_half_r)),
    }

    # -- figures
    ex = args.example or df.iloc[(df.spec_r_fit - df.spec_r_fit.median()).abs().argsort().iloc[0]].subject
    i = int(np.where(df.subject == ex)[0][0])
    from population_params_report_cli import scalp_positions_2d
    from params_report_cli import GROUP_ORDER, classify
    subj = Subject(str(args.bids), ex)
    fig_eeg_example(arrs[i], df.iloc[i].to_dict(), scalp_positions_2d(subj), runs[i].cfg, out)
    fig_eeg_population(df, out)
    labels = subj.load.connectivity_labels(runs[i].cfg["atlas"])
    lab = [labels[c] for c in arrs[i]["to_conn"]]
    order = sorted(range(len(lab)), key=lambda k: (GROUP_ORDER.index(classify(lab[k])["group"])
                                                    if classify(lab[k])["group"] in GROUP_ORDER else 99, k))
    fig_bold(arrs[i], runs[i], df, order, out)
    fig_baselines(df, out)
    fig_fit_quality(arrs[i], runs[i], df.iloc[i].to_dict(), df, scalp_positions_2d(subj), order,
                    [classify(lab[k])["group"] for k in order], out)

    print("[fit quality] specificity matrices ...")
    S_eeg = eeg_specificity(arrs, runs[0].cfg["fmin"], runs[0].cfg["fmax"])
    S_fc, S_sc, n_common = fc_specificity(arrs)
    id_eeg = identifiability(S_eeg, args.n_perm, rng)
    id_fc = identifiability(S_fc, args.n_perm, rng)
    id_sc = identifiability(S_sc, args.n_perm, rng)
    id_fc["n_common_nodes"] = id_sc["n_common_nodes"] = n_common

    def self_adv(S):
        off = ~np.eye(len(S), dtype=bool)
        return np.diag(S) - np.array([S[i, off[i]].mean() for i in range(len(S))])
    num["specificity"] = {"eeg": id_eeg, "fc": id_fc, "sc": id_sc,
                          "fc_vs_sc_self_advantage": wilcoxon(self_adv(S_fc), self_adv(S_sc))}
    out.table(pd.DataFrame(S_eeg, index=df.subject, columns=df.subject), "specificity_eeg", index=True)
    out.table(pd.DataFrame(S_fc, index=df.subject, columns=df.subject), "specificity_fc", index=True)
    out.table(pd.DataFrame(S_sc, index=df.subject, columns=df.subject), "specificity_sc", index=True)
    age_order = np.argsort(df.age.to_numpy())
    fig_specificity(S_eeg, S_fc, S_sc, {"eeg": id_eeg, "fc": id_fc, "sc": id_sc}, age_order, out)

    if args.heldout_root:
        ho = heldout(args.heldout_root, args.bids, df)
        if len(ho):
            out.table(ho, "heldout")
            num["heldout"] = {k: summary(ho[k]) for k in ho.columns if k not in ("subject", "half")}
            num["heldout"]["tests"] = {"spec_r_test_vs_train": wilcoxon(ho.spec_r_test, ho.spec_r_train),
                                       "fc_r_test_vs_train": wilcoxon(ho.fc_r_test, ho.fc_r_train),
                                       "fc_r_test_vs_ceiling": wilcoxon(ho.fc_r_test, ho.fc_r_ceil)}
            fig_heldout(ho, out)
        else:
            warnings.warn(f"no holdout.json runs under {args.heldout_root}")

    out.numbers("section2_fit_quality", num)
    print(json.dumps({k: num[k] for k in ("n_subjects", "fc_fit_over_ceiling_median")}, indent=1,
                     default=float))


if __name__ == "__main__":
    main()
