#!/usr/bin/env python
"""Held-out comparison of the five fit conditions.

Each condition was fitted on half A of every subject's data only
(``gpu_fit.py fit --variant <condition> --half A``, submitted on LEONARDO
with ``submit_optim.sh conditions``); half B was never seen. This scores
every fit on both halves with ``fit_quality.heldout`` (same metrics as
fig2_heldout) and compares the conditions on the held-out half:

  joint        EEG + BOLD, per-node parameters (the reference)
  eeg-only     EEG loss only
  bold-only    BOLD loss only
  shared       joint, one value per parameter per node type (8 per subject)
  template-sc  joint, population-mean SC + per-subject noise

``--root`` is the folder holding ``<condition>_half-A/atlas-<n>/`` (the
rsync'd ``heldout_conditions/conditions``). Writes into ``--out``:

  tables/heldout_conditions.csv   one row per subject x condition
  figures/fig_heldout_conditions  held-out scores per condition, with the
                                  half-vs-half noise ceiling
  figures/fig_heldout_vs_joint    per-subject held-out difference to joint
  numbers.json [heldout_conditions]  summaries + paired Wilcoxon tests

    pixi run python examples/article/heldout_conditions.py \\
        --root heldout_conditions/conditions --bids /srv/nfs-data/sisko/christian/parrot_LEMON

Reads saved results only (no jax / GPU).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import C_ALT, DEFAULT_BIDS, INK_2, Out, panel, plt, style, summary, wilcoxon  # noqa: E402
from fit_quality import _box, heldout  # noqa: E402

CONDITIONS = ["joint", "eeg-only", "bold-only", "shared", "template-sc"]
LABELS = {"joint": "joint", "eeg-only": "EEG\nonly", "bold-only": "BOLD\nonly",
          "shared": "shared\n(8 params)", "template-sc": "template\nSC"}
METRICS = [("spec_r", "EEG spectral r"), ("pow_topo_r", "EEG power topography r"), ("fc_r", "FC r")]
REF = "joint"


def condition_root(root: Path, cond: str, half: str) -> Path | None:
    d = root / f"{cond}_half-{half}"
    atlases = sorted(d.glob("atlas-*")) if d.is_dir() else []
    if len(atlases) > 1:
        raise SystemExit(f"{d} holds several atlases {[a.name for a in atlases]} -- pass --atlas")
    return atlases[0] if atlases else None


def score(root: Path, bids: Path, half: str, atlas: int | None) -> pd.DataFrame:
    no_base = pd.DataFrame(columns=["subject", "fc_r_fit", "spec_r_fit"])
    frames = []
    for cond in CONDITIONS:
        r = root / f"{cond}_half-{half}" / f"atlas-{atlas}" if atlas else condition_root(root, cond, half)
        if r is None or not r.is_dir():
            warnings.warn(f"{cond}: no results under {root / f'{cond}_half-{half}'} -- skipped")
            continue
        print(f"[heldout conditions] {cond}: {r}")
        try:
            df = heldout(r, bids, no_base)
        except SystemExit as e:  # load_runs: no finished runs
            warnings.warn(f"{cond}: {e} -- skipped")
            continue
        frames.append(df.drop(columns=["fc_r_fullfit", "spec_r_fullfit"], errors="ignore").assign(condition=cond))
        print(f"  {len(df)} subjects")
    if not frames:
        raise SystemExit(f"no scored runs under {root}")
    return pd.concat(frames, ignore_index=True)


def fig_conditions(df: pd.DataFrame, conds: list[str], out: Out) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), layout="constrained")
    for ax, (key, lab), letter in zip(axs, METRICS, "abc"):
        _box(ax, [df.loc[df.condition == c, f"{key}_test"] for c in conds],
             [LABELS[c] for c in conds], [C_ALT] * len(conds), f"{lab}, held-out half")
        ceil = float(np.nanmedian(df.drop_duplicates("subject")[f"{key}_ceil"]))
        ax.axhline(ceil, color=INK_2, lw=0.8, ls="--")
        ax.text(-0.45, ceil, "half vs half", ha="left", va="bottom", fontsize=6, color=INK_2)
        ax.tick_params(axis="x", labelsize=6.5)
        panel(ax, letter)
    out.fig(fig, "fig_heldout_conditions")


def fig_vs_ref(wide: dict, conds: list[str], out: Out) -> None:
    others = [c for c in conds if c != REF]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), layout="constrained")
    for ax, (key, lab), letter in zip(axs, METRICS, "abc"):
        w = wide[key]
        _box(ax, [w[c] - w[REF] for c in others], [LABELS[c] for c in others], [C_ALT] * len(others),
             f"{lab}: condition - joint", ref=0)
        ax.tick_params(axis="x", labelsize=6.5)
        panel(ax, letter)
    out.fig(fig, "fig_heldout_vs_joint")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="folder with <condition>_half-A/atlas-<n>/")
    ap.add_argument("--bids", type=Path, default=DEFAULT_BIDS)
    ap.add_argument("--half", default="A", choices=("A", "B"), help="the half the fits were trained on")
    ap.add_argument("--atlas", type=int, default=None, help="only if a condition folder holds several")
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/article")
    args = ap.parse_args()
    out = Out(args.out or args.root / "article")
    style()

    df = score(args.root, args.bids, args.half, args.atlas)
    for key, _ in METRICS:
        df[f"{key}_gap"] = df[f"{key}_train"] - df[f"{key}_test"]
    out.table(df, "heldout_conditions")
    conds = [c for c in CONDITIONS if c in set(df.condition)]

    # subject x condition, only subjects every present condition finished
    wide = {key: df.pivot(index="subject", columns="condition", values=f"{key}_test")[conds].dropna()
            for key, _ in METRICS}
    n_common = len(wide["fc_r"])
    print(f"[heldout conditions] {', '.join(f'{c}: {(df.condition == c).sum()}' for c in conds)} subjects; "
          f"{n_common} finished every condition (used for the paired tests)")

    num = {"n_per_condition": {c: int((df.condition == c).sum()) for c in conds}, "n_paired": n_common,
           "ceiling": {key: summary(df.drop_duplicates("subject")[f"{key}_ceil"]) for key, _ in METRICS}}
    for c in conds:
        d = df[df.condition == c]
        num[c] = {key: {"train": summary(d[f"{key}_train"]), "test": summary(d[f"{key}_test"]),
                        "gap": summary(d[f"{key}_gap"]),
                        "test_vs_train": wilcoxon(d[f"{key}_test"], d[f"{key}_train"])}
                  for key, _ in METRICS}
    if REF in conds:
        num["test_vs_joint"] = {c: {key: wilcoxon(wide[key][c], wide[key][REF]) for key, _ in METRICS}
                                for c in conds if c != REF}
        fig_vs_ref(wide, conds, out)
    else:
        warnings.warn("no joint results -- skipping the comparison to joint")
    fig_conditions(df, conds, out)
    out.numbers("heldout_conditions", num)

    med = df.groupby("condition")[[f"{k}_test" for k, _ in METRICS]].median().reindex(conds)
    print("\nmedian held-out score per condition:\n" + med.round(3).to_string())


if __name__ == "__main__":
    main()
