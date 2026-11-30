#!/usr/bin/env python
"""Is the joint fit ONE coupled solution, or an EEG fit and a BOLD fit side
by side? Four tests on the held-out condition fits (all trained on half A):

  params   (CPU, saved fits only) How far are the joint parameters from
           the eeg-only cortical (JR: A, B, a, b, mu on cortical nodes) and
           the bold-only subcortical (WC: P, c_ee on subcortical nodes)
           parameters? Distances are RMS differences in bound-normalized
           units ((x - low) / (high - low)) over a family's live nodes, set
           against the same distance to ANOTHER subject's fit (median over
           subjects, on the connectome nodes both kept). The joint
           displacement from the start is also decomposed as
           joint - init ~ b_eeg (eeg-only - init) + b_bold (bold-only - init)
           (least squares, per subject and family): a copy of the EEG fit on
           the cortex is b_eeg = 1, b_bold = 0.

  glued    (needs ``gpu_fit.py coupling``) The glued model -- JR params of
           the eeg-only fit + WC params of the bold-only fit, G from either
           -- simulated forward only and scored on held-out half B like the
           conditions (joint / single fits / unfitted start from their saved
           simulation_results.npz, same noise seed) (spec_r, pow_topo_r, fc_r, fcd_ks). If gluing loses
           on either modality while the joint fit does not, the two signals
           are reconciled by one coupled solution, not two separable ones.

  grads    (needs ``gpu_fit.py coupling``) Each loss's own gradient, scaled
           by its joint weight (= its contribution to the joint gradient),
           per parameter on its live nodes, at the start and at the joint /
           eeg-only / bold-only optima: norm ratio BOLD / EEG, cosine between
           the two, and the fraction of coordinates where the BOLD term is
           the larger one (what a per-coordinate optimizer like Adam reacts
           to). Gradients are in optimizer coordinates (the unconstrained
           sigmoid argument), so they are comparable across parameters.

  aec      (needs ``gpu_fit.py coupling``) Sensor alpha (8-13 Hz) amplitude-
           envelope connectivity, plain and leakage-orthogonalized -- a
           statistic in NEITHER loss -- of each set's long EEG simulation vs
           the empirical held-out half B (contiguous held-out pieces, same
           common-average reference, band-pass, Hilbert, 1 s edge trim).
           References: half A vs half B (ceiling), the leakage-only null
           (joint sources with per-node random circular lags: same spectra,
           same head model, no coupling), others' empirical AEC (group), and
           the partial correlation controlling for the null pattern.

    pixi run python examples/article/coupling_tests.py \\
        --cond-root heldout_conditions/conditions --coupling-root heldout_conditions/coupling

Writes into ``--out`` (default ``<cond-root>/article``, shared with
heldout_conditions.py): ``tables/coupling_<test>.csv``,
``figures/fig_coupling_<test>`` and the ``coupling_<test>`` sections of
numbers.json. No jax / GPU.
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
from _common import (AEC_BAND, C_ALT, C_BOLD, C_FIT, C_INIT, C_TMPL, DEFAULT_BIDS, INK_2, NEUTRAL_C, Out, Subject,  # noqa: E402
                     aec, eeg_half_pieces, eeg_metrics, fc, fc_r, holdout_blocks, load_runs, panel, plt, style, summary, upper,
                     wilcoxon)
from fit_quality import _box  # noqa: E402
from heldout_conditions import condition_root, fcd_np, fcd_vals, ks_sorted, subject_halves  # noqa: E402
from params_report_cli import LIVE_ON  # noqa: E402

SOURCES = ["joint", "eeg-only", "bold-only"]
SETS = ["joint", "eeg-only", "bold-only", "glued", "glued-Gbold", "init"]
SET_LABELS = {"joint": "joint", "eeg-only": "EEG\nonly", "bold-only": "BOLD\nonly", "glued": "glued\n(G EEG)",
              "glued-Gbold": "glued\n(G BOLD)", "init": "unfitted"}
SET_COLORS = {"joint": C_FIT, "eeg-only": C_ALT, "bold-only": C_BOLD, "glued": C_TMPL, "glued-Gbold": C_TMPL,
              "init": C_INIT}
METRICS = [("spec_r", "EEG spectral r", True), ("pow_topo_r", "EEG power topography r", True),
           ("fc_r", "FC r", True), ("fcd_ks", "FCD KS distance", False)]
EEG_METRICS, BOLD_METRICS = ("spec_r", "pow_topo_r"), ("fc_r", "fcd_ks")
FAMILIES = {"JR": "surface", "WC": "volumetric", "G": None}
FAMILY_LABEL = {"JR": "JR on cortex", "WC": "WC on subcortex", "G": "global coupling G"}
GRAD_POINTS = ["init", "joint", "eeg-only", "bold-only"]


def family(name: str) -> str:
    if name == "G":
        return "G"
    return "JR" if LIVE_ON[name] == "surface" else "WC"


def _rms(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan


# ---------------------------------------------------------------------------
# test: raw parameters

def load_param_fits(root: Path, half: str, atlas: int | None, bids: Path) -> dict:
    """{sid: {"params": {cond: {name: per-node}}, "init", "bounds", "live": {family: mask},
    "to_conn"}} for every subject with all three source fits."""
    runs = {}
    for c in SOURCES:
        r = condition_root(root, c, half, atlas)
        if r is None:
            raise SystemExit(f"no {c}_half-{half} fits under {root}")
        runs[c] = {x.sid: x for x in load_runs(r)}
    sids = sorted(set.intersection(*(set(v) for v in runs.values())))
    out = {}
    for sid in sids:
        j = runs["joint"][sid]
        cfg = j.cfg
        mask = np.asarray(j.sim["mask_cortical"]) > 0.5
        bounds = {lp["name"]: (lp["low"], lp["high"]) for lp in cfg["learnable_params"]}
        subj = Subject(str(bids), sid)
        out[sid] = {"params": {c: runs[c][sid].params("best") for c in SOURCES}, "init": j.params("init"),
                    "bounds": bounds, "live": {"JR": mask, "WC": ~mask},
                    "to_conn": np.asarray(subj.load.fmri_nodes(cfg["atlas"], cfg["fmri_task"]).to_conn)}
    print(f"[coupling params] {len(out)} subjects with joint + eeg-only + bold-only fits")
    return out


def _norm(fit: dict, vals: dict, name: str) -> np.ndarray:
    lo, hi = fit["bounds"][name]
    return (np.asarray(vals[name], float) - lo) / (hi - lo)


def family_vector(fit: dict, vals: dict, fam: str, n_conn: int | None = None) -> np.ndarray:
    """Bound-normalized values of one family, live nodes only, concatenated
    over its params; with ``n_conn`` on the connectome axis (NaN where the
    subject has no node or the node is not live) for between-subject pairs."""
    names = [k for k in vals if family(k) == fam]
    if fam == "G":
        return np.concatenate([np.ravel(_norm(fit, vals, k)) for k in names])
    live = fit["live"][fam]
    if n_conn is None:
        return np.concatenate([_norm(fit, vals, k)[live] for k in names])
    parts = []
    for k in names:
        v = np.full(n_conn, np.nan)
        v[fit["to_conn"][live]] = _norm(fit, vals, k)[live]
        parts.append(v)
    return np.concatenate(parts)


def test_params(fits: dict, out: Out) -> dict:
    sids = sorted(fits)
    n_conn = 1 + max(int(f["to_conn"].max()) for f in fits.values())
    rows = []
    for fam in FAMILIES:
        conn = {c: np.stack([family_vector(fits[s], fits[s]["params"][c], fam, n_conn) for s in sids])
                for c in SOURCES} if fam != "G" else None
        for i, s in enumerate(sids):
            f = fits[s]
            v = {c: family_vector(f, f["params"][c], fam) for c in SOURCES}
            v0 = family_vector(f, f["init"], fam)
            row = {"subject": s, "family": fam, "n_values": len(v0),
                   "d_joint_eeg": _rms(v["joint"] - v["eeg-only"]), "d_joint_bold": _rms(v["joint"] - v["bold-only"]),
                   "d_eeg_bold": _rms(v["eeg-only"] - v["bold-only"]), "d_joint_init": _rms(v["joint"] - v0),
                   "d_eeg_init": _rms(v["eeg-only"] - v0), "d_bold_init": _rms(v["bold-only"] - v0)}
            if fam != "G":
                # same distance to every OTHER subject's single-modality fit, on shared live nodes
                for c, tag in (("eeg-only", "eeg"), ("bold-only", "bold")):
                    diff = conn["joint"][i][None] - np.delete(conn[c], i, axis=0)
                    row[f"d_joint_{tag}_other"] = float(np.nanmedian([_rms(d) for d in diff]))
                # joint - init ~ b_eeg (eeg - init) + b_bold (bold - init)
                X = np.column_stack([v["eeg-only"] - v0, v["bold-only"] - v0])
                y = v["joint"] - v0
                beta, *_ = np.linalg.lstsq(X, y, rcond=None)
                row |= {"beta_eeg": beta[0], "beta_bold": beta[1],
                        "r2": 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2),
                        "cos_joint_eeg": _cos(y, X[:, 0]), "cos_joint_bold": _cos(y, X[:, 1])}
                # regional pattern agreement (Spearman across live nodes, mean over params)
                names = [k for k in f["params"]["joint"] if family(k) == fam]
                live = f["live"][fam]
                for c, tag in (("eeg-only", "eeg"), ("bold-only", "bold")):
                    rho = [stats.spearmanr(f["params"]["joint"][k][live], f["params"][c][k][live])[0] for k in names]
                    row[f"rho_joint_{tag}"] = float(np.nanmean(rho))
            rows.append(row)
    df = pd.DataFrame(rows)
    out.table(df, "coupling_params")

    num = {"n": len(sids), "units": "RMS of bound-normalized differences over the family's live nodes"}
    for fam in FAMILIES:
        d = df[df.family == fam]
        num[fam] = {k: summary(d[k]) for k in d.columns if k not in ("subject", "family")}
        num[fam]["joint_eeg_vs_joint_bold"] = wilcoxon(d.d_joint_eeg, d.d_joint_bold)
        num[fam]["joint_eeg_vs_eeg_bold"] = wilcoxon(d.d_joint_eeg, d.d_eeg_bold)
        num[fam]["joint_bold_vs_eeg_bold"] = wilcoxon(d.d_joint_bold, d.d_eeg_bold)
        if fam != "G":
            # < 0: joint closer to the subject's OWN single-modality fit than to others'
            num[fam]["own_vs_other_eeg"] = wilcoxon(d.d_joint_eeg, d.d_joint_eeg_other)
            num[fam]["own_vs_other_bold"] = wilcoxon(d.d_joint_bold, d.d_joint_bold_other)
            for k in ("beta_eeg", "beta_bold"):
                num[fam][f"{k}_vs_0"] = _one_sample(d[k], 0.0)
                num[fam][f"{k}_vs_1"] = _one_sample(d[k], 1.0)
    fig_params(df, out)
    return num


def _cos(a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _one_sample(x, mu: float) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = float(stats.wilcoxon(x - mu).pvalue) if len(x) > 1 else np.nan
    return {"n": len(x), "median": float(np.median(x)) if len(x) else np.nan, "ref": mu, "p": p}


def fig_params(df: pd.DataFrame, out: Out) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9), layout="constrained", gridspec_kw={"width_ratios": [5, 5, 3, 4]})
    spec = {"JR": [("d_joint_eeg", "joint vs\nEEG-only", C_ALT), ("d_joint_eeg_other", "joint vs\nothers'\nEEG-only", NEUTRAL_C),
                   ("d_joint_bold", "joint vs\nBOLD-only", C_BOLD), ("d_eeg_bold", "EEG-only vs\nBOLD-only", INK_2),
                   ("d_eeg_init", "EEG-only\nvs start", C_INIT)],
            "WC": [("d_joint_bold", "joint vs\nBOLD-only", C_BOLD), ("d_joint_bold_other", "joint vs\nothers'\nBOLD-only", NEUTRAL_C),
                   ("d_joint_eeg", "joint vs\nEEG-only", C_ALT), ("d_eeg_bold", "EEG-only vs\nBOLD-only", INK_2),
                   ("d_bold_init", "BOLD-only\nvs start", C_INIT)],
            "G": [("d_joint_eeg", "joint vs\nEEG-only", C_ALT), ("d_joint_bold", "joint vs\nBOLD-only", C_BOLD),
                  ("d_eeg_bold", "EEG-only vs\nBOLD-only", INK_2)]}
    for ax, (fam, items), letter in zip(axs, spec.items(), "abc"):
        d = df[df.family == fam]
        _box(ax, [d[k] for k, _, _ in items], [l for _, l, _ in items], [c for _, _, c in items],
             "RMS difference (fraction of bounds)")
        ax.set_title(FAMILY_LABEL[fam])
        ax.tick_params(axis="x", labelsize=6)
        panel(ax, letter)
    ax = axs[3]
    data, labels, colors = [], [], []
    for fam in ("JR", "WC"):
        d = df[df.family == fam]
        data += [d.beta_eeg, d.beta_bold]
        labels += [f"{fam}\nb EEG", f"{fam}\nb BOLD"]
        colors += [C_ALT, C_BOLD]
    _box(ax, data, labels, colors, "weight in joint - start", ref=0)
    ax.axhline(1, color=INK_2, lw=0.6, ls=":")
    ax.set_title("joint displacement =\nb EEG x EEG-only + b BOLD x BOLD-only")
    ax.tick_params(axis="x", labelsize=6)
    panel(ax, "d")
    out.fig(fig, "fig_coupling_params")


# ---------------------------------------------------------------------------
# coupling.npz runs

def load_coupling(root: Path) -> dict:
    files = sorted(root.glob("**/*_coupling/coupling.npz")) if root and root.is_dir() else []
    res = {}
    for f in files:
        meta = json.loads((f.parent / "coupling.json").read_text())
        res[meta["subject"]] = (np.load(f), meta)
    return res


def _cfg(cond_root: Path, sid: str, half: str, atlas: int | None) -> dict:
    r = condition_root(cond_root, "joint", half, atlas)
    return json.loads((r / f"{sid}_joint_half-{half}" / "config.json").read_text())


def _names(subj: Subject, idx: np.ndarray) -> list[str]:
    el = np.loadtxt(subj.path.electrodes_csv(), delimiter=",", usecols=0, dtype=str)
    return [str(el[i]).strip() for i in idx]


def simulated_sets(z, cond_root: Path, sid: str, half: str, atlas: int | None) -> dict:
    """{set: (EEG PSD, FC, FCD)}: the glued sets from ``coupling.npz``; the
    three fits and the unfitted start from the fits' own saved
    ``simulation_results.npz`` (same noise seed, not re-simulated)."""
    out = {}
    for c in SOURCES:
        r = condition_root(cond_root, c, half, atlas) / f"{sid}_{c}_half-{half}" / "simulation_results.npz"
        sim = np.load(r)
        out[c] = (sim["eeg_psd_sim"], sim["fc_sim"], sim["fcd_sim"])
        if c == "joint":
            init = (sim["eeg_psd_sim_init"], sim["fc_sim_init"], sim["fcd_sim_init"])
    for g in ("glued", "glued-Gbold"):
        if f"{g}__eeg_psd" in z.files:
            out[g] = (z[f"{g}__eeg_psd"], z[f"{g}__fc"], z[f"{g}__fcd"])
    out["init"] = init
    return out


def test_glued(coup: dict, cond_root: Path, bids: Path, half: str, atlas: int | None, out: Out) -> dict:
    cache, rows = {}, []
    for sid, (z, meta) in sorted(coup.items()):
        cfg = _cfg(cond_root, sid, half, atlas)
        ho = meta["holdout"]
        d = subject_halves(bids, sid, cfg, cache)
        lab = holdout_blocks(len(d["P"]), ho["block_chunks"])
        train, test = d["P"][lab == ho["eeg_half"]].mean(0), d["P"][lab != ho["eeg_half"]].mean(0)
        names, freqs = _names(d["subj"], z["channel_indices"]), z["eeg_freqs"]
        skip = int(cfg["bold_skip_trs"])
        a, b = ho["bold_train_trs"], ho["bold_test_trs"]
        Xa, Xb = d["X"][a[0]:a[1]], d["X"][b[0]:b[1]]
        fc_te = fc(Xb[skip:])
        w, st, kmin = int(cfg["dfc_window_trs"]), int(cfg["dfc_step_trs"]), int(cfg.get("dfc_kmin", 1))
        v_te = fcd_vals(fcd_np(Xb, w, st, skip), kmin)
        ceil = eeg_metrics(train, test, freqs, names, cfg["fmin"], cfg["fmax"])
        ceil_row = {"spec_r": ceil["spec_r"], "pow_topo_r": ceil["pow_topo_r"], "fc_r": fc_r(fc(Xa[skip:]), fc_te),
                    "fcd_ks": ks_sorted(fcd_vals(fcd_np(Xa, w, st, skip), kmin), v_te)}
        for s, (psd_s, fc_s, fcd_s) in simulated_sets(z, cond_root, sid, half, atlas).items():
            m = eeg_metrics(psd_s, test, freqs, names, cfg["fmin"], cfg["fmax"])
            rows.append({"subject": sid, "set": s, "spec_r": m["spec_r"], "pow_topo_r": m["pow_topo_r"],
                         "fc_r": fc_r(fc_s, fc_te), "fcd_ks": ks_sorted(fcd_vals(fcd_s, kmin), v_te),
                         **{f"{k}_ceil": v for k, v in ceil_row.items()}})
    df = pd.DataFrame(rows)
    out.table(df, "coupling_glued")
    sets = [s for s in SETS if s in set(df.set)]
    wide = {k: df.pivot(index="subject", columns="set", values=k)[sets].dropna() for k, _, _ in METRICS}
    num = {"n": len(wide["fc_r"]), "higher_is_better": {k: h for k, _, h in METRICS},
           "test_half": {s: {k: summary(wide[k][s]) for k, _, _ in METRICS} for s in sets},
           "ceiling": {k: summary(df.drop_duplicates("subject")[f"{k}_ceil"]) for k, _, _ in METRICS}}
    # median_diff / sign_effect > 0: first > second (for fcd_ks that is WORSE)
    for g in ("glued", "glued-Gbold"):
        if g not in sets:
            continue
        num[g] = {"vs_joint": {k: wilcoxon(wide[k][g], wide[k]["joint"]) for k, _, _ in METRICS},
                  "vs_eeg_only_on_eeg": {k: wilcoxon(wide[k][g], wide[k]["eeg-only"]) for k in EEG_METRICS},
                  "vs_bold_only_on_bold": {k: wilcoxon(wide[k][g], wide[k]["bold-only"]) for k in BOLD_METRICS}}
        # per subject: glued worse than joint on the EEG side / the BOLD side / either
        worse = {k: (wide[k][g] < wide[k]["joint"]) if h else (wide[k][g] > wide[k]["joint"]) for k, _, h in METRICS}
        eeg_w, bold_w = worse["spec_r"] | worse["pow_topo_r"], worse["fc_r"] | worse["fcd_ks"]
        num[g]["frac_worse_than_joint"] = {**{k: float(v.mean()) for k, v in worse.items()},
                                           "eeg_any": float(eeg_w.mean()), "bold_any": float(bold_w.mean()),
                                           "either_modality": float((eeg_w | bold_w).mean()),
                                           "both_modalities": float((eeg_w & bold_w).mean())}
    num["joint_vs_single"] = {"eeg_vs_eeg_only": {k: wilcoxon(wide[k]["joint"], wide[k]["eeg-only"]) for k in EEG_METRICS},
                              "bold_vs_bold_only": {k: wilcoxon(wide[k]["joint"], wide[k]["bold-only"])
                                                    for k in BOLD_METRICS}}
    fig_glued(df, wide, sets, out)
    return num


def fig_glued(df: pd.DataFrame, wide: dict, sets: list[str], out: Out) -> None:
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.4), layout="constrained")
    others = [s for s in sets if s != "joint"]
    for col, (key, lab, hib) in enumerate(METRICS):
        ax = axs[0, col]
        _box(ax, [wide[key][s] for s in sets], [SET_LABELS[s] for s in sets], [SET_COLORS[s] for s in sets],
             f"{lab}, held-out half" + ("" if hib else "\n(lower = better)"))
        ceil = float(np.nanmedian(df.drop_duplicates("subject")[f"{key}_ceil"]))
        ax.axhline(ceil, color=INK_2, lw=0.8, ls="--")
        ax.text(-0.45, ceil, "half vs half", ha="left", va="bottom", fontsize=6, color=INK_2)
        ax.tick_params(axis="x", labelsize=6)
        panel(ax, "abcd"[col])
        ax = axs[1, col]
        _box(ax, [wide[key][s] - wide[key]["joint"] for s in others], [SET_LABELS[s] for s in others],
             [SET_COLORS[s] for s in others], f"{lab}: set - joint" + ("" if hib else "\n(> 0 = worse than joint)"),
             ref=0)
        ax.tick_params(axis="x", labelsize=6)
        panel(ax, "efgh"[col])
    out.fig(fig, "fig_coupling_glued")


# ---------------------------------------------------------------------------
# test: per-loss gradients

def test_grads(coup: dict, out: Out) -> dict:
    rows = []
    for sid, (z, meta) in sorted(coup.items()):
        we, wb = float(meta["joint_eeg_weight"]), float(meta["joint_bold_weight"])
        mask = np.asarray(z["mask_cortical"]) > 0.5
        names = sorted({k.split("__")[-1] for k in z.files if k.startswith("grad__init__eeg__")})
        for pt in GRAD_POINTS:
            if f"grad__{pt}__loss_eeg" not in z.files:
                continue
            fam_e, fam_b = {}, {}
            for n in names:
                fam = family(n)
                ge, gb = we * np.ravel(z[f"grad__{pt}__eeg__{n}"]), wb * np.ravel(z[f"grad__{pt}__bold__{n}"])
                live = np.ones(len(ge), bool) if fam == "G" else (mask if fam == "JR" else ~mask)
                e, b = ge[live], gb[live]
                rows.append(_grad_row(sid, pt, n, fam, e, b) | {"dead_norm": float(np.linalg.norm(np.r_[ge[~live], gb[~live]]))})
                fam_e.setdefault(fam, []).append(e)
                fam_b.setdefault(fam, []).append(b)
            # family rows + where each loss puts its gradient (share of its squared norm per family)
            sq_e = {f: float(np.sum(np.concatenate(v) ** 2)) for f, v in fam_e.items()}
            sq_b = {f: float(np.sum(np.concatenate(v) ** 2)) for f, v in fam_b.items()}
            for fam in fam_e:
                rows.append(_grad_row(sid, pt, f"[{fam}]", fam, np.concatenate(fam_e[fam]), np.concatenate(fam_b[fam]))
                            | {"eeg_share_on_family": sq_e[fam] / sum(sq_e.values()),
                               "bold_share_on_family": sq_b[fam] / sum(sq_b.values())})
    if not rows:
        warnings.warn("no gradients in the coupling results -- grads skipped")
        return {}
    df = pd.DataFrame(rows)
    out.table(df, "coupling_grads")
    num = {"how": "joint-weighted per-loss gradients in optimizer coordinates, live nodes only"}
    for pt in GRAD_POINTS:
        d = df[df.point == pt]
        if not len(d):
            continue
        num[pt] = {}
        for p in d.param.unique():
            e = d[d.param == p]
            num[pt][p] = {k: summary(e[k]) for k in ("log10_bold_over_eeg", "cos", "frac_bold_larger", "bold_share",
                                                      "eeg_share_on_family", "bold_share_on_family") if k in e}
            num[pt][p]["log10_bold_over_eeg_vs_0"] = _one_sample(e.log10_bold_over_eeg, 0.0)
        num[pt]["max_dead_norm"] = float(np.nanmax(d.dead_norm)) if "dead_norm" in d else None
    fig_grads(df, out)
    return num


def _grad_row(sid, pt, name, fam, e, b) -> dict:
    ne, nb = float(np.linalg.norm(e)), float(np.linalg.norm(b))
    return {"subject": sid, "point": pt, "param": name, "family": fam, "n": len(e), "norm_eeg": ne, "norm_bold": nb,
            "log10_bold_over_eeg": np.log10(nb / ne) if ne > 0 and nb > 0 else np.nan,
            "bold_share": nb ** 2 / (ne ** 2 + nb ** 2) if ne + nb > 0 else np.nan,
            "cos": _cos(e, b) if len(e) > 1 else float(np.sign(e @ b)),
            "frac_bold_larger": float(np.mean(np.abs(b) > np.abs(e)))}


def fig_grads(df: pd.DataFrame, out: Out) -> None:
    pts = [p for p in GRAD_POINTS if p in set(df.point)]
    params = [p for p in ["A", "B", "a", "b", "mu", "[JR]", "P", "c_ee", "c_ei", "[WC]", "G"] if p in set(df.param)]
    color = {"JR": C_ALT, "WC": C_BOLD, "G": INK_2}
    fam = df.drop_duplicates("param").set_index("param").family
    titles = {"init": "at the start", "joint": "at the joint optimum", "eeg-only": "at the EEG-only optimum",
              "bold-only": "at the BOLD-only optimum"}
    fig, axs = plt.subplots(2, len(pts), figsize=(3.2 * len(pts), 5.2), layout="constrained", squeeze=False)
    for col, pt in enumerate(pts):
        d = df[df.point == pt]
        for row, (key, lab, ref) in enumerate([("log10_bold_over_eeg", "log10 |BOLD grad| / |EEG grad|", 0),
                                               ("cos", "cosine(EEG grad, BOLD grad)", 0)]):
            ax = axs[row, col]
            _box(ax, [d.loc[d.param == p, key] for p in params], params, [color[fam[p]] for p in params], lab, ref=ref)
            ax.tick_params(axis="x", labelsize=6.5, rotation=45)
            if row == 0:
                ax.set_title(titles[pt])
            panel(ax, "abcdefgh"[row * len(pts) + col])
    out.fig(fig, "fig_coupling_grads")


# ---------------------------------------------------------------------------
# test: alpha amplitude-envelope connectivity (in neither loss)

def _ur(A, B) -> float:
    a, b = upper(A), upper(B)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _partial(A, B, C) -> float:
    """Correlation of upper(A) and upper(B) after regressing upper(C) out of both."""
    a, b, c = upper(A), upper(B), upper(C)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    a, b, c = a[ok], b[ok], c[ok]
    X = np.column_stack([np.ones_like(c), c])
    ra = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
    rb = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    return float(np.corrcoef(ra, rb)[0, 1])


def test_aec(coup: dict, cond_root: Path, bids: Path, half: str, atlas: int | None, out: Out) -> dict:
    rows, emp = [], {}
    for sid, (z, meta) in sorted(coup.items()):
        if "joint__aec" not in z.files:
            continue
        cfg = _cfg(cond_root, sid, half, atlas)
        ho = meta["holdout"]
        subj = Subject(str(bids), sid)
        names = _names(subj, z["channel_indices"])
        fs = float(meta["aec_fs"])
        E = {}
        for tag, h in (("train", ho["eeg_half"]), ("test", 1 - ho["eeg_half"])):
            pcs = eeg_half_pieces(subj, cfg["eeg_task"], cfg["chunk_length"], ho["block_chunks"], h)
            E[tag], secs = aec(pcs, fs)
            E[f"{tag}_orth"], _ = aec(pcs, fs, orth=True)
        emp[sid] = {"names": names, **E}
        for kind, suf in (("plain", ""), ("orth", "_orth")):
            test, null = E[f"test{suf}"], z[f"null__aec{suf}"]
            null_mean = null.mean(0)
            row = {"subject": sid, "kind": kind, "emp_test_seconds": secs, "ceil": _ur(E[f"train{suf}"], test),
                   "null": float(np.mean([_ur(n, test) for n in null]))}
            for s in [str(x) for x in z["sets"]]:
                if f"{s}__aec{suf}" in z.files:
                    row[s] = _ur(z[f"{s}__aec{suf}"], test)
                    row[f"{s}_partial"] = _partial(z[f"{s}__aec{suf}"], test, null_mean)
                    row[f"{s}_alpha_rel"] = float(np.median(z[f"{s}__alpha_rel"]))
            rows.append(row)
        print(f"  {sid}: AEC joint r={rows[-2].get('joint', np.nan):.3f} (orth {rows[-1].get('joint', np.nan):.3f}), "
              f"ceiling {rows[-2]['ceil']:.3f}")
    if not rows:
        warnings.warn("no AEC in the coupling results -- aec skipped")
        return {}
    df = pd.DataFrame(rows)
    # group reference: others' half-A AEC (channel names in common) vs own held-out half
    grp = []
    for sid, e in emp.items():
        for kind, suf in (("plain", ""), ("orth", "_orth")):
            mats = []
            for o, eo in emp.items():
                if o == sid:
                    continue
                pos = {n: k for k, n in enumerate(eo["names"])}
                M = np.full((len(e["names"]),) * 2, np.nan)
                have = [k for k, n in enumerate(e["names"]) if n in pos]
                idx = [pos[e["names"][k]] for k in have]
                M[np.ix_(have, have)] = eo[f"train{suf}"][np.ix_(idx, idx)]
                mats.append(M)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                G = np.nanmean(mats, axis=0) if mats else np.full((len(e["names"]),) * 2, np.nan)
            grp.append({"subject": sid, "kind": kind, "group": _ur(G, e[f"test{suf}"]) if mats else np.nan})
    df = df.merge(pd.DataFrame(grp), on=["subject", "kind"])
    out.table(df, "coupling_aec")
    sets = [s for s in SETS if s in df.columns]
    num = {"band_hz": list(AEC_BAND), "n": int(df.subject.nunique())}
    for kind in ("plain", "orth"):
        d = df[df.kind == kind]
        num[kind] = {c: summary(d[c]) for c in sets + [f"{s}_partial" for s in sets] + ["ceil", "null", "group"]}
        num[kind]["alpha_rel"] = {s: summary(d[f"{s}_alpha_rel"]) for s in sets}
        # median_diff / sign_effect > 0: joint > other
        num[kind]["joint_vs"] = {o: wilcoxon(d["joint"], d[o]) for o in sets[1:] + ["null", "group"]}
        num[kind]["joint_vs_partial"] = {o: wilcoxon(d["joint_partial"], d[f"{o}_partial"]) for o in sets[1:]}
        num[kind]["joint_partial_vs_0"] = _one_sample(d["joint_partial"], 0.0)
    fig_aec(df, sets, out)
    return num


def fig_aec(df: pd.DataFrame, sets: list[str], out: Out) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(10, 5.6), layout="constrained")
    for col, (kind, title) in enumerate((("plain", "alpha AEC"), ("orth", "orthogonalized alpha AEC"))):
        d = df[df.kind == kind]
        cols = sets + ["null", "group"]
        ax = axs[0, col]
        _box(ax, [d[c] for c in cols], [SET_LABELS.get(c, {"null": "leakage\nonly", "group": "others'\ndata"}.get(c))
                                         for c in cols],
             [SET_COLORS.get(c, NEUTRAL_C) for c in cols], "r with held-out AEC")
        ceil = float(np.nanmedian(d.ceil))
        ax.axhline(ceil, color=INK_2, lw=0.8, ls="--")
        ax.text(-0.45, ceil, "half vs half", ha="left", va="bottom", fontsize=6, color=INK_2)
        ax.set_title(f"{title}, sensor level")
        ax.tick_params(axis="x", labelsize=6)
        panel(ax, "ab"[col])
        ax = axs[1, col]
        _box(ax, [d[f"{s}_partial"] for s in sets], [SET_LABELS[s] for s in sets], [SET_COLORS[s] for s in sets],
             "partial r | leakage-only pattern", ref=0)
        ax.tick_params(axis="x", labelsize=6)
        panel(ax, "cd"[col])
    out.fig(fig, "fig_coupling_aec")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond-root", type=Path, required=True, help="folder with <condition>_half-A/atlas-<n>/")
    ap.add_argument("--coupling-root", type=Path, default=None,
                    help="gpu_fit.py coupling output (default: <cond-root>/../coupling)")
    ap.add_argument("--bids", type=Path, default=DEFAULT_BIDS)
    ap.add_argument("--half", default="A", choices=("A", "B"), help="the half the fits were trained on")
    ap.add_argument("--atlas", type=int, default=None)
    ap.add_argument("--tests", nargs="+", default=["params", "glued", "grads", "aec"],
                    choices=["params", "glued", "grads", "aec"])
    ap.add_argument("--out", type=Path, default=None, help="default: <cond-root>/article")
    args = ap.parse_args()
    out = Out(args.out or args.cond_root / "article")
    style()

    if "params" in args.tests:
        fits = load_param_fits(args.cond_root, args.half, args.atlas, args.bids)
        num = test_params(fits, out)
        out.numbers("coupling_params", num)
        print("\n[params] median RMS distance (fraction of bounds); b = weights of joint - start on single fits:")
        for fam in FAMILIES:
            r = num[fam]
            line = (f"  {fam:2s} joint-EEG {r['d_joint_eeg']['median']:.3f}  joint-BOLD {r['d_joint_bold']['median']:.3f}"
                    f"  EEG-BOLD {r['d_eeg_bold']['median']:.3f}")
            if fam != "G":
                line += (f"  | joint-others' EEG {r['d_joint_eeg_other']['median']:.3f}  joint-others' BOLD "
                         f"{r['d_joint_bold_other']['median']:.3f}  | b_EEG {r['beta_eeg']['median']:.2f}"
                         f"  b_BOLD {r['beta_bold']['median']:.2f}  R2 {r['r2']['median']:.2f}")
            print(line)

    need = [t for t in args.tests if t != "params"]
    if need:
        croot = args.coupling_root or args.cond_root.parent / "coupling"
        coup = load_coupling(croot)
        if not coup:
            warnings.warn(f"no coupling.npz under {croot} (run gpu_fit.py coupling) -- {need} skipped")
            return
        print(f"\n[coupling] {len(coup)} subjects under {croot}")
        if "glued" in need:
            num = test_glued(coup, args.cond_root, args.bids, args.half, args.atlas, out)
            out.numbers("coupling_glued", num)
            print("[glued] median held-out score per set:")
            for s, v in num["test_half"].items():
                print(f"  {s:12s} " + "  ".join(f"{k}={v[k]['median']:.3f}" for k, _, _ in METRICS))
        if "grads" in need:
            num = test_grads(coup, out)
            out.numbers("coupling_grads", num)
            for pt in GRAD_POINTS:
                if pt in num:
                    print(f"[grads] {pt}: median log10 |BOLD|/|EEG| " + "  ".join(
                        f"{p}={v['log10_bold_over_eeg']['median']:.2f}" for p, v in num[pt].items() if isinstance(v, dict)))
        if "aec" in need:
            num = test_aec(coup, args.cond_root, args.bids, args.half, args.atlas, out)
            out.numbers("coupling_aec", num)


if __name__ == "__main__":
    main()
