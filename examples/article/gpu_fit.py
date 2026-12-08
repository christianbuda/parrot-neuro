#!/usr/bin/env python
"""GPU side of the article analyses: the extra fits / re-simulations the
saved population results cannot answer on their own.

Every subcommand starts from a finished base run (``--base-run``, a
``<root>/<subject>_both_joint`` folder) and rebuilds its configuration from
its ``config.json``, so all hyperparameters match the population fit
exactly; only what the experiment changes is overridden.

  fit --variant joint | eeg-only | bold-only | shared | template-sc
        | weight=<w> | tau-jr=<ms> | half-A | half-B   [--half A|B]
      Section 3 (joint vs single modality; EEG-weight trade-off) and
      section 2 held-out data. Single-modality fits use the alternating
      schedule restricted to one loss (bold-only steps BOLD every epoch);
      ``half-A`` fits EEG on alternating 15-chunk blocks A and BOLD on the
      first half of the run (``half-B`` the complement) and writes
      ``holdout.json`` for ``fit_quality.py --heldout-root``.
      ``--half A|B`` applies the same split to any variant (output folder
      ``<subject>_<variant>_half-<A|B>``). ``shared`` fits one value per
      param per node type (``BoldFitConfig.shared_dynamics``; saved
      broadcast per node); ``template-sc`` swaps the subject SC for the
      population mean (``sc-template``) + per-subject log-normal noise.
      Output: ``<out-root>/atlas-<n>/<subject>_<variant>/`` with the same
      files ``eeg_bold_fit_cli.py`` writes.

  sc-template
      Population-mean connectome (full connectome axis) for template-sc.
      CPU only.

  recovery
      Section 4 parameter recovery: build "true" per-node parameters from
      the population under ``--pop-root`` (best-epoch params, this subject
      left out of the group map g), simulate synthetic EEG (mean PSD over
      as many 2-s chunks as the subject's real recording, cut from
      ``--n-target-seeds`` independent simulations) and BOLD with them on this
      subject's connectome/leadfield, then fit from the default start with
      the fit's own noise seed (a different realization, so no inverse
      crime). ``--truth``:
        donor  g + ``--variation`` x (another real subject's params - g):
               a realistic deviation (spatial + cross-parameter structure)
        group  g itself: what the fit returns when there is NO deviation --
               the structural/optimizer-bias floor of the deviation metrics
        iid    g + ``--variation`` x between-subject SD x N(0,1) per node
      Writes ``true_params.npz``, ``group_params.npz``, ``recovery.json``
      next to the usual outputs.

  fresh-noise
      Section 4: score the fitted (best-epoch) and the starting parameters
      under ``--seeds`` new noise realizations without refitting; first
      re-simulates the original seed to check it reproduces the saved
      ``simulation_results.npz``. Writes ``fresh_noise.json``.

  coupling --cond-root <heldout_conditions/conditions> --subject <id>
      Is the joint solution ONE coupled solution or two separable ones?
      Forward only, no refit, on the training half of the held-out
      condition fits (``--half``, default A), at the fits' own noise seed:
        1. simulate the GLUED model -- JR (cortex) params of the eeg-only
           fit + WC (subcortex) params of the bold-only fit, G from eeg-only
           (``glued``) or bold-only (``glued-Gbold``) -- and save its EEG PSD
           / BOLD / FC / FCD (joint, eeg-only, bold-only and init are not
           re-simulated: their saved simulation_results.npz are used);
        2. each loss's own gradient (optimizer coordinates) w.r.t. every
           learnable param at init and at the three optima;
        3. sensor alpha amplitude-envelope connectivity (plain + leakage-
           orthogonalized; a statistic in neither loss) of a long
           (``--aec-seconds``) EEG simulation of every set (the three fits,
           init and both glued sets), plus a
           leakage-only null (joint sources, per-node random circular lags).
      Writes ``<out-root>/atlas-<n>/<subject>_coupling/coupling.{npz,json}``
      for ``coupling_tests.py``. ~20-30 min on one GPU.

  tasks
      Print one command per job (subjects picked young/old balanced among
      working fits) for ``run_gpu_tasks.sh``. CPU only. ``--kinds
      conditions`` instead takes every base subject x 5 conditions x --halves
      (default A only; building the SC template first if needed); ``--kinds
      coupling --cond-root ...`` one ``coupling`` job per subject that has all
      three of joint / eeg-only / bold-only. ``--kinds refits``: the
      recovery subjects (``--n-refit``) refit on their REAL data with the base
      run's exact config, from ``--refit-inits`` random starts (base noise
      seed) and with ``--refit-noises`` noise seeds (default start), one
      results root per (init, noise) cell -> ``--replicate-roots`` of
      ``population_params_report_cli.py``.

    pixi run python examples/article/gpu_fit.py fit \\
        --base-run new_leadfields/2/atlas-100/010004_both_joint --variant eeg-only \\
        --out-root article_fits/eeg_only
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (DEFAULT_BIDS, DEFAULT_ROOT, Subject, eeg_metrics, fc_r, fcd_ks,  # noqa: E402
                     holdout_blocks, load_runs, participants)


# ---------------------------------------------------------------------------
# context helpers (jax imported lazily: `tasks` must stay CPU-only)

def _jax():
    from parrot_neuro.optimization import config
    config.apply_jax_env()
    import jax
    jax.config.update("jax_enable_x64", True)
    import matplotlib
    matplotlib.use("Agg")


def cfg_from_run(run_dir: Path, bids: Path, output_dir: Path | None = None, **overrides):
    """``BoldFitConfig`` identical to the one ``run_dir`` was fitted with
    (bids root swapped for the local one), plus ``overrides``."""
    from parrot_neuro.optimization import config
    d = json.loads((run_dir / "config.json").read_text())
    fields = {f.name for f in dataclasses.fields(config.BoldFitConfig)}
    kw = {k: v for k, v in d.items() if k in fields and k not in ("subject", "output_dir", "learnable_params")}
    kw["learnable_params"] = tuple(config.LearnableParam(**lp) for lp in d["learnable_params"])
    kw["init_keep"] = tuple(kw.get("init_keep", ()))
    kw.update(overrides)
    subject = Subject(str(bids), d["subject"]["subject"])
    return config.BoldFitConfig(subject=subject, output_dir=str(output_dir or run_dir), **kw)


def rebuild_with_seed(ctx, noise_seed: int, t1_eeg: float | None = None):
    """Same subject/forward model/targets, new noise realization (and the
    network's default start) -- skips reloading the leadfield. ``t1_eeg``
    lengthens the EEG simulator only (e.g. many chunks for a synthetic
    target); ``cfg.t1_eeg`` is left as is (the config ties it to one chunk)."""
    from parrot_neuro.optimization.network import build_network
    from parrot_neuro.optimization.train import build_simulators, learnable_partition
    cfg = dataclasses.replace(ctx.cfg, noise_seed=noise_seed)
    network, solver, _ = build_network(
        ctx.mask_cortical, ctx.sc.weights, ctx.sc.delays, ctx.sc.num_nodes,
        learnable_params=cfg.learnable_params, base_sigma=cfg.base_sigma, noise_seed=noise_seed,
        solver_block_size=cfg.solver_block_size, init_seed=cfg.init_seed, init_spread=cfg.init_spread,
        init_keep=cfg.init_keep, shared_dynamics=cfg.shared_dynamics, fixed_dynamics=cfg.fixed_dynamics,
    )
    sims = build_simulators(
        network, solver, cfg.t0, cfg.dt, t1_eeg or cfg.t1_eeg, cfg.t1_bold, cfg.tr_ms, cfg.bold_downsample_ms,
        t1_warmup=cfg.t1_warmup, bold_model=cfg.bold_model,
        balloon_taus=cfg.balloon_taus, balloon_tauf=cfg.balloon_tauf, balloon_tauo=cfg.balloon_tauo,
        balloon_alpha=cfg.balloon_alpha, balloon_Eo=cfg.balloon_Eo, balloon_vo=cfg.balloon_vo,
        balloon_TE=cfg.balloon_TE,
    )
    diff, static = learnable_partition(sims.params, cfg.learnable_params)
    return dataclasses.replace(ctx, cfg=cfg, network=network, solver=solver, simulators=sims,
                               diff_params_init=diff, static_params=static)


def with_values(ctx, values: dict, diff=None):
    """``ctx.diff_params_init`` (or ``diff``) with every learnable leaf set to
    ``values`` (natural units), IN PLACE -- same ``tree_at`` swap as
    ``postfit_diagnostics_cli.py`` (keeps the bounded-parameter closures)."""
    import equinox as eqx
    import jax.numpy as jnp
    diff = ctx.diff_params_init if diff is None else diff
    for lp in ctx.cfg.learnable_params:
        holder = diff["dynamics"] if lp.location == "dynamics" else diff["coupling"]["delayed"]
        orig = holder[lp.name]
        holder[lp.name] = eqx.tree_at(lambda p: p.value, orig,
                                      orig.inverse_transform(jnp.asarray(values[lp.name], dtype=jnp.float64)))
    return diff


def simulate(ctx, diff, channel_indices) -> dict:
    """Scalp PSD (channels x freqs) + BOLD (T x N) of one parameter set."""
    import equinox as eqx
    import jax.numpy as jnp
    from parrot_neuro.optimization import connectivity
    from parrot_neuro.optimization.forward import project_to_scalp
    from parrot_neuro.optimization.signal import compute_psd
    cfg = ctx.cfg
    combined = eqx.combine(diff, ctx.static_params)
    ys = ctx.simulators.simulator_eeg(combined).ys
    settle, stride = int(cfg.eeg_settle_ms / cfg.dt), int(cfg.eeg_stride_ms / cfg.dt)
    src = (ys[settle::stride, 1].T - ys[settle::stride, 2].T) * jnp.atleast_2d(ctx.mask_cortical).T
    eeg = project_to_scalp(src, channel_indices, ctx.leadfield, ctx.smoothing_blocks, ctx.dipole_labels)
    bold = connectivity.extract_bold_2d(ctx.simulators.simulator_bold(combined))
    return {"eeg_psd": np.asarray(compute_psd(eeg)), "bold": np.asarray(bold)}


def simulate_eeg_chunks(ctx, diff, channel_indices) -> np.ndarray:
    """Scalp PSD of every ``chunk_length`` piece (n_chunks x channels x freqs)
    of ONE long EEG simulation (``ctx.cfg.t1_eeg`` long) -- the model's twin of
    the real target, which is the mean PSD over the recording's 2-s chunks
    (``train.compute_target_psd``). Same settle / stride / projection /
    ``compute_psd`` as ``simulate`` and the training loss. ``ctx`` must come
    from ``rebuild_with_seed(..., t1_eeg=...)``; the chunk count follows from
    the simulated length."""
    import equinox as eqx
    import jax.numpy as jnp
    from parrot_neuro.optimization.forward import project_to_scalp
    from parrot_neuro.optimization.signal import compute_psd
    cfg = ctx.cfg
    if abs(1000.0 / cfg.eeg_stride_ms - cfg.fs) > 1e-6:
        raise SystemExit(f"eeg_stride_ms={cfg.eeg_stride_ms} does not sample at fs={cfg.fs}")
    combined = eqx.combine(diff, ctx.static_params)
    ys = ctx.simulators.simulator_eeg(combined).ys
    settle, stride = int(cfg.eeg_settle_ms / cfg.dt), int(cfg.eeg_stride_ms / cfg.dt)
    src = (ys[settle::stride, 1].T - ys[settle::stride, 2].T) * jnp.atleast_2d(ctx.mask_cortical).T
    eeg = project_to_scalp(src, channel_indices, ctx.leadfield, ctx.smoothing_blocks, ctx.dipole_labels)
    L = cfg.chunk_length
    n = eeg.shape[1] // L
    return np.stack([np.asarray(compute_psd(eeg[:, k * L:(k + 1) * L])) for k in range(n)])


def learnable_values(ctx, diff) -> dict:
    """``train.extract_learnable_values`` with shared-dynamics scalars
    broadcast to one value per node, so a ``shared`` fit's files have the
    same per-node shapes every report expects."""
    from parrot_neuro.optimization import train
    vals = train.extract_learnable_values(diff, ctx.cfg.learnable_params)
    if ctx.cfg.shared_dynamics:
        for lp in ctx.cfg.learnable_params:
            if lp.location == "dynamics":
                vals[lp.name] = np.broadcast_to(vals[lp.name], (ctx.sc.num_nodes,)).copy()
    return vals


def save_fit(ctx, result, out_dir: Path, dataset=None) -> None:
    """The files ``eeg_bold_fit_cli.py`` writes after a fit (+ diagnostics
    when ``dataset`` is given), so every report reads these runs unchanged."""
    from parrot_neuro.optimization import diagnostics, train
    eeg_ratio = train.relative_final_loss(result.loss_history_eeg)
    bold_ratio = train.relative_final_loss(result.loss_history_bold)
    np.save(out_dir / "loss_history_eeg.npy", np.array(result.loss_history_eeg))
    np.save(out_dir / "loss_history_bold.npy", np.array(result.loss_history_bold))
    np.savez(out_dir / "optimized_params.npz", **learnable_values(ctx, result.diff_params),
             loss_eeg=np.array(result.loss_history_eeg), loss_bold=np.array(result.loss_history_bold),
             eeg_loss_ratio=np.nan if eeg_ratio is None else eeg_ratio,
             bold_loss_ratio=np.nan if bold_ratio is None else bold_ratio,
             combined_loss_ratio=(eeg_ratio or 0.0) + (bold_ratio or 0.0))
    best = result.best_diff_params
    if best is not None:
        np.savez(out_dir / "best_params.npz", **learnable_values(ctx, best),
                 loss_eeg=np.array(result.loss_history_eeg), loss_bold=np.array(result.loss_history_bold),
                 best_epoch=result.best_epoch, best_score=result.best_score,
                 best_loss_eeg=np.nan if result.best_loss_eeg is None else result.best_loss_eeg,
                 best_loss_bold=np.nan if result.best_loss_bold is None else result.best_loss_bold)
    if dataset is None:
        return
    params, label = (best, "best") if best is not None else (result.diff_params, "final")
    diag = diagnostics.run_and_save(ctx, params, result.static_params, dataset, out_dir, params_label=label)
    (out_dir / "diagnostics_metrics.json").write_text(json.dumps(
        {k: float(v) for k, v in diag["metrics"].items()}
        | ({"best_epoch": float(result.best_epoch)} if label == "best" else {}), indent=2))


def keep_eeg_half(dataset, half: int, block_chunks: int) -> None:
    """Keep only the EEG chunks of one held-out half (alternating blocks of
    ``block_chunks``) -- before ``build_context``, which averages them into
    the target PSD."""
    lab = holdout_blocks(len(dataset), block_chunks)
    dataset._chunks = [c for c, h in zip(dataset._chunks, lab) if h == half]


def keep_bold_trs(ctx, trs) -> None:
    """Keep only the empirical BOLD TRs ``[start, stop)`` (the BOLD loss
    targets are built from ``ctx.sc.empirical_bold`` when the loss is made)."""
    ctx.sc.empirical_bold = ctx.sc.empirical_bold[trs[0]:trs[1]]


def _out_dir(out_root: Path, cfg, name: str) -> Path:
    d = out_root / f"atlas-{cfg.atlas}" / f"{cfg.subject.subject}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# fit

VARIANTS = {
    "joint": {"optimize": "both", "schedule": "joint"},
    "eeg-only": {"optimize": "eeg", "schedule": "alternating"},
    "bold-only": {"optimize": "bold", "schedule": "alternating", "bold_every": 1},
    # joint, one value per param per node type (7 dynamics + G = 8 per subject)
    "shared": {"optimize": "both", "schedule": "joint", "shared_dynamics": True},
    # joint on the population-mean SC + per-subject noise (needs --sc-template)
    "template-sc": {"optimize": "both", "schedule": "joint"},
    # legacy names: the base (joint) config on one half
    "half-A": {}, "half-B": {},
}
#: the held-out condition set run by ``tasks --kinds conditions``
CONDITIONS = ["joint", "eeg-only", "bold-only", "shared", "template-sc"]


def cmd_fit(args) -> None:
    _jax()
    from parrot_neuro.optimization import data, pipeline
    if args.variant.startswith("weight="):
        over, name = {"joint_eeg_weight": float(args.variant.split("=", 1)[1])}, f"both_joint_w{args.variant.split('=', 1)[1]}"
    elif args.variant.startswith("tau-jr="):  # base config, JR axonal low-pass tau (ms) changed
        tau = args.variant.split("=", 1)[1]
        over, name = {"fixed_dynamics": {"tau_axon_JR": float(tau)}}, f"both_joint_taujr{tau}"
    elif args.variant in VARIANTS:
        over, name = dict(VARIANTS[args.variant]), args.variant
    else:
        raise SystemExit(f"unknown --variant {args.variant!r}")
    half = args.half
    if args.variant.startswith("half-"):
        if half and half != args.variant[-1]:
            raise SystemExit(f"--variant {args.variant} contradicts --half {half}")
        half = args.variant[-1]
    elif half:
        name = f"{name}_half-{half}"
    if args.variant == "template-sc":
        if not args.sc_template:
            raise SystemExit("--variant template-sc needs --sc-template (gpu_fit.py sc-template ...)")
        over |= {"sc_template": str(args.sc_template.resolve()), "sc_template_noise": args.sc_noise,
                 "sc_template_seed": args.sc_seed}
    if args.num_epochs:
        over["num_epochs"] = args.num_epochs
    if args.init_seed is not None:            # refits: random start (cfg.init_spread of the bounds)
        over["init_seed"] = None if args.init_seed == "default" else int(args.init_seed)
    if args.noise_seed is not None:
        over["noise_seed"] = args.noise_seed
    probe = cfg_from_run(args.base_run, args.bids)
    out_dir = _out_dir(args.out_root, probe, name)
    cfg = cfg_from_run(args.base_run, args.bids, output_dir=out_dir, **over)
    cfg.save()

    dataset = data.load_subject_eeg(cfg.subject, cfg.eeg_task, cfg.chunk_length)
    holdout = None
    if half:
        h_idx = 0 if half == "A" else 1
        keep_eeg_half(dataset, h_idx, args.block_chunks)
        holdout = {"eeg_half": h_idx, "block_chunks": args.block_chunks, "n_train_chunks": len(dataset),
                   "variant": args.variant}
    ctx = pipeline.build_context(cfg, dataset)
    if holdout is not None:
        T = int(ctx.sc.empirical_bold.shape[0])
        h = T // 2
        train_trs, test_trs = ([0, h], [h, T]) if holdout["eeg_half"] == 0 else ([h, T], [0, h])
        keep_bold_trs(ctx, train_trs)
        holdout |= {"bold_train_trs": train_trs, "bold_test_trs": test_trs, "base_run": str(args.base_run)}
        (out_dir / "holdout.json").write_text(json.dumps(holdout, indent=2))

    np.savez(out_dir / "init_params.npz", **learnable_values(ctx, ctx.diff_params_init))
    result = pipeline.fit(ctx)
    save_fit(ctx, result, out_dir, None if args.skip_diagnostics else dataset)
    print(f"[fit {name}] done -> {out_dir}")


# ---------------------------------------------------------------------------
# recovery

RECOVERY_PARAMS = "best"     # the param set every article analysis reads (Run.params default)


def subject_maps(pop_root: Path, bids: Path, which: str = RECOVERY_PARAMS) -> tuple[dict, list[str]]:
    """``{sid: {param: row}}``: every subject's fitted params (``which`` set)
    scattered onto the full connectome axis (NaN where the subject has no
    node), G as a length-1 array."""
    from params_report_cli import PER_NODE_PARAMS
    subs, names = {}, None
    for run in load_runs(pop_root, need_sim=False):
        subj = Subject(str(bids), run.sid)
        tc = np.asarray(subj.load.fmri_nodes(run.cfg["atlas"], run.cfg["fmri_task"]).to_conn)
        if names is None:
            names = subj.load.connectivity_labels(run.cfg["atlas"])
        rows = {}
        for k, v in run.params(which).items():
            if k == "G":
                rows["G"] = np.array([float(np.ravel(v)[0])])
            elif k in PER_NODE_PARAMS:
                rows[k] = np.full(len(names), np.nan)
                rows[k][tc] = v
        subs[run.sid] = rows
    return subs, names


def group_maps(subs: dict, exclude: str | None = None) -> tuple[dict, dict]:
    """Group median / between-subject SD per param over ``subs`` (leaving
    ``exclude`` out, so a recovery subject is not part of its own group map)."""
    keep = [r for s, r in subs.items() if s != exclude]
    med, sd = {}, {}
    for k in keep[0]:
        V = np.asarray([r[k] for r in keep], float)
        med[k], sd[k] = np.nanmedian(V, axis=0), np.nanstd(V, axis=0)
    return med, sd


def population_maps(pop_root: Path, bids: Path, which: str = RECOVERY_PARAMS,
                    exclude: str | None = None) -> tuple[dict, dict, list[str]]:
    """Per-param group median / between-subject SD of every connectome
    region (``which`` params scattered onto the connectome axis), + G."""
    subs, names = subject_maps(pop_root, bids, which)
    med, sd = group_maps(subs, exclude)
    return med, sd, names


def cmd_recovery(args) -> None:
    _jax()
    import jax.numpy as jnp
    from parrot_neuro.optimization import connectivity, data, pipeline, train
    from params_report_cli import LIVE_ON

    over = {"noise_seed": args.data_noise_seed}
    if args.num_epochs:
        over["num_epochs"] = args.num_epochs
    probe = cfg_from_run(args.base_run, args.bids)
    sid = probe.subject.subject
    name = (f"recovery-group" if args.truth == "group"
            else f"recovery-{args.truth}-v{args.variation:g}-s{args.truth_seed}")
    out_dir = _out_dir(args.out_root, probe, name)
    cfg = cfg_from_run(args.base_run, args.bids, output_dir=out_dir, **over)
    fit_seed = probe.noise_seed
    data_seeds = [args.data_noise_seed + k for k in range(args.n_target_seeds)]
    # same head model as the population fit? (cfg_from_run swaps in --bids)
    base_bids = json.loads((args.base_run / "config.json").read_text())["subject"]["bids_root"]
    if Path(base_bids).resolve() != Path(args.bids).resolve():
        print(f"[recovery] NOTE: --bids {args.bids} is not the base run's bids root {base_bids}: the leadfield "
              "and connectome come from --bids -- make sure they are the ones the population was fitted with")
    lf_key = f"{cfg.leadfield_label}-{float(cfg.spacing):.1f}mm"
    try:
        lf_path = cfg.subject.path.leadfield(lf_key)
        lf_info = {"key": lf_key, "path": str(lf_path), "mtime": lf_path.stat().st_mtime}
    except Exception as e:                      # provenance only, never fatal
        lf_info = {"key": lf_key, "error": f"{type(e).__name__}: {e}"}
    print(f"[recovery] leadfield {lf_info}")
    if fit_seed in data_seeds:
        raise SystemExit(f"the fit's noise seed {fit_seed} is one of the data noise seeds {data_seeds} "
                         "-- pick another --data-noise-seed")

    # -- truth on this subject's nodes. The group map leaves this subject out.
    #    donor: g + variation x (a real other subject's fitted params - g)  -- keeps
    #           the spatial and cross-parameter structure of real deviations
    #    iid:   g + variation x between-subject SD x N(0,1), independent per node/param
    #    group: g itself (the structural/optimizer-bias floor of the deviation metrics)
    subs, _ = subject_maps(args.pop_root, args.bids)
    med, sd = group_maps(subs, exclude=sid)
    donors = sorted(s for s in subs if s != sid)
    rng = np.random.default_rng([args.truth_seed, zlib.crc32(sid.encode())])
    donor = None
    if args.truth == "donor":
        donor = args.donor or str(rng.choice(donors))
        if donor not in subs or donor == sid:
            raise SystemExit(f"--donor {donor!r} is not another subject of --pop-root")
    tc = np.asarray(cfg.subject.load.fmri_nodes(cfg.atlas, cfg.fmri_task).to_conn)
    dataset = data.load_subject_eeg(cfg.subject, cfg.eeg_task, cfg.chunk_length)
    ctx = pipeline.build_context(cfg, dataset)
    surface = np.asarray(ctx.mask_cortical) > 0.5
    truth, group = {}, {}
    for lp in cfg.learnable_params:
        span = lp.high - lp.low
        lo, hi = lp.low + 0.02 * span, lp.high - 0.02 * span
        coupling = lp.location == "coupling"
        g = np.atleast_1d(med[lp.name]) if coupling else med[lp.name][tc]
        if args.truth == "group":
            v = g.copy()
        elif args.truth == "donor":
            d = np.atleast_1d(subs[donor][lp.name]) if coupling else subs[donor][lp.name][tc]
            v = g + args.variation * np.where(np.isfinite(d), d - g, 0.0)    # donor gaps: no deviation
        else:
            s = np.atleast_1d(sd[lp.name]) if coupling else sd[lp.name][tc]
            v = g + args.variation * s * rng.standard_normal(len(g))
        if not coupling:
            live = surface if LIVE_ON.get(lp.name) == "surface" else ~surface
            v = np.where(live & np.isfinite(v), v, lp.init)          # dead / uncovered nodes keep their start
        truth[lp.name] = np.clip(v, lo, hi)
        group[lp.name] = g

    # -- synthetic data from the truth (data noise seeds).
    #    EEG target built like the real one: the mean PSD over as many 2-s chunks
    #    as this subject's recording has (--n-target-chunks, default len(dataset)),
    #    cut from --n-target-seeds long simulations (independent noise + start).
    #    BOLD: one run at the first data seed, like the one real run.
    n_chunks = args.n_target_chunks or len(dataset)
    per_seed = -(-n_chunks // args.n_target_seeds)
    chunk_ms = cfg.chunk_length / cfg.fs * 1000.0
    t1_long = cfg.eeg_settle_ms + per_seed * chunk_ms
    psds = []
    for k in range(args.n_target_seeds):
        c = rebuild_with_seed(ctx, args.data_noise_seed + k, t1_eeg=t1_long)
        psds.append(simulate_eeg_chunks(c, with_values(c, truth), dataset.channel_indices))
    psds = np.concatenate(psds)[:n_chunks]
    if len(psds) < n_chunks:
        raise SystemExit(f"only {len(psds)} of {n_chunks} target chunks simulated")
    target_psd = psds.mean(axis=0)
    first = simulate(ctx, with_values(ctx, truth), dataset.channel_indices)   # ctx is at the first data seed
    bold = np.asarray(connectivity.filter_sim_bold(jnp.asarray(first["bold"]), cfg.tr_ms))
    if not (np.all(np.isfinite(bold)) and np.all(np.isfinite(target_psd))):
        raise SystemExit("synthetic data not finite -- truth outside a stable regime, try another --truth-seed")

    # -- fit: the run's own noise seed, default start, synthetic targets
    fit_ctx = rebuild_with_seed(ctx, fit_seed)
    fit_ctx = dataclasses.replace(fit_ctx, target_psd=jnp.asarray(target_psd),
                                  sc=dataclasses.replace(fit_ctx.sc, empirical_bold=jnp.asarray(bold)))
    dataclasses.replace(cfg, noise_seed=fit_seed).save(out_dir)
    np.savez(out_dir / "true_params.npz", **truth)
    np.savez(out_dir / "group_params.npz", **group)          # the leave-one-out group map the truth was built on
    np.savez(out_dir / "init_params.npz",
             **train.extract_learnable_values(fit_ctx.diff_params_init, cfg.learnable_params))
    np.savez(out_dir / "synthetic_data.npz", eeg_psd_target=target_psd, bold=bold,
             mask_cortical=np.asarray(ctx.mask_cortical), to_conn=tc)
    (out_dir / "recovery.json").write_text(json.dumps({
        "base_run": str(args.base_run), "pop_root": str(args.pop_root), "params": RECOVERY_PARAMS,
        "truth": args.truth, "donor": donor, "variation": None if args.truth == "group" else args.variation,
        "truth_seed": None if args.truth == "group" else args.truth_seed, "data_noise_seeds": data_seeds,
        "n_target_chunks": int(n_chunks), "real_chunks": int(len(dataset)), "fit_noise_seed": fit_seed,
        "bids": str(args.bids), "base_bids": base_bids, "leadfield": lf_info}, indent=2))
    result = pipeline.fit(fit_ctx)
    save_fit(fit_ctx, result, out_dir)
    print(f"[recovery] done -> {out_dir}")


# ---------------------------------------------------------------------------
# fresh noise

def _score(sim: dict, z, names, cfg, fc_emp, kmin) -> dict:
    from parrot_neuro.optimization import connectivity
    import jax.numpy as jnp
    m = eeg_metrics(sim["eeg_psd"], z["eeg_psd_target"], z["eeg_freqs"], names, cfg.fmin, cfg.fmax)
    skip = cfg.bold_skip_trs
    fc_sim, _ = connectivity.fc_matrices(sim["bold"], z["bold_emp"], cfg.tr_ms, skip_t=skip)
    out = {"spec_r": m["spec_r"], "pow_topo_r": m["pow_topo_r"],
           "fc_r": fc_r(fc_sim, fc_emp), "finite": bool(np.all(np.isfinite(sim["bold"])))}
    if "fcd_emp" in z.files:
        fcd_sim, _ = connectivity.fcd_matrices(sim["bold"], z["bold_emp"], cfg.tr_ms, cfg.dfc_window_trs,
                                                cfg.dfc_step_trs, skip_t=skip)
        out["fcd_ks"] = fcd_ks(fcd_sim, z["fcd_emp"], kmin)
    # the training EEG loss (numpy twin of train._eeg_psd_loss, gamma off)
    from _common import smooth
    b = slice(int(z["eeg_idx_min"]), int(z["eeg_idx_max"]))
    S, T = smooth(sim["eeg_psd"]), smooth(z["eeg_psd_target"])
    out["eeg_loss"] = float(np.mean((S[:, b] / (S[:, b].sum() + 1e-8) - T[:, b] / (T[:, b].sum() + 1e-8)) ** 2))
    del jnp
    return out


def cmd_fresh_noise(args) -> None:
    _jax()
    from parrot_neuro.optimization import data, pipeline
    from _common import Run, channel_names
    run = Run(args.base_run, json.loads((args.base_run / "config.json").read_text()))
    cfg = cfg_from_run(args.base_run, args.bids)
    z = run.sim
    names = channel_names(run, cfg.subject)
    dataset = data.load_subject_eeg(cfg.subject, cfg.eeg_task, cfg.chunk_length)
    ctx = pipeline.build_context(cfg, dataset)
    fitted, start = run.params(args.params), run.params("init")
    kmin = cfg.dfc_kmin

    ref = simulate(ctx, with_values(ctx, fitted), dataset.channel_indices)
    rel = float(np.max(np.abs(ref["eeg_psd"] - z["eeg_psd_sim"])) / np.max(np.abs(z["eeg_psd_sim"])))
    print(f"[fresh-noise] original seed {cfg.noise_seed} re-simulated: max rel. PSD diff vs saved = {rel:.2e}")
    rows = [{"seed": cfg.noise_seed, "params": "fitted", "original_seed": True,
             **_score(ref, z, names, cfg, z["fc_emp"], kmin)}]
    for s in args.seeds:
        c = rebuild_with_seed(ctx, s)
        for label, vals in (("fitted", fitted), ("start", start)):
            rows.append({"seed": s, "params": label, "original_seed": False,
                         **_score(simulate(c, with_values(c, vals), dataset.channel_indices), z, names, cfg,
                                  z["fc_emp"], kmin)})
        print(f"  seed {s}: fitted fc_r={rows[-2]['fc_r']:.3f} spec_r={rows[-2]['spec_r']:.3f}")
    out_dir = args.out_root / f"atlas-{cfg.atlas}" / run.path.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fresh_noise.json").write_text(json.dumps(
        {"subject": run.sid, "base_run": str(args.base_run), "params": args.params,
         "reproduction_max_rel_diff": rel, "rows": rows}, indent=2, default=float))
    print(f"[fresh-noise] -> {out_dir / 'fresh_noise.json'}")


# ---------------------------------------------------------------------------
# coupling tests: glued model, per-loss gradients, alpha AEC (forward only)

COUPLING_SOURCES = ("joint", "eeg-only", "bold-only")
GRAD_POINTS = ("init", "joint", "eeg-only", "bold-only")
GLUED_SETS = ("glued", "glued-Gbold")


def condition_run(cond_root: Path, cond: str, half: str, sid: str, atlas: int | None):
    """``<cond_root>/<cond>_half-<half>/atlas-<n>/<sid>_<cond>_half-<half>`` as a ``Run``."""
    from _common import Run
    base = cond_root / f"{cond}_half-{half}"
    atlases = [base / f"atlas-{atlas}"] if atlas else sorted(base.glob("atlas-*"))
    for a in atlases:
        d = a / f"{sid}_{cond}_half-{half}"
        if (d / "best_params.npz").exists() or (d / "optimized_params.npz").exists():
            return Run(d, json.loads((d / "config.json").read_text()))
    raise SystemExit(f"no finished {cond} half-{half} fit of {sid} under {base}")


def glue(learnable_params, cortex: dict, subcortex: dict, coupling: dict) -> dict:
    """One parameter set from two fits: the cortical (JR) params from
    ``cortex``, the subcortical (WC) ones from ``subcortex``, G from
    ``coupling``. Whole per-node vectors are taken: a JR param on a WC node
    (and vice versa) has no effect on the dynamics."""
    from params_report_cli import LIVE_ON
    out = {}
    for lp in learnable_params:
        src = coupling if lp.location == "coupling" else cortex if LIVE_ON[lp.name] == "surface" else subcortex
        out[lp.name] = np.asarray(src[lp.name], float)
    return out


def cmd_coupling(args) -> None:
    """See ``coupling`` in the module docstring."""
    _jax()
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from tvboptim.experimental.network_dynamics import prepare
    from parrot_neuro.optimization import connectivity, data, pipeline, train
    from parrot_neuro.optimization.forward import project_to_scalp
    from _common import aec

    runs = {c: condition_run(args.cond_root, c, args.half, args.subject, args.atlas) for c in COUPLING_SOURCES}
    ref = runs["joint"]
    ho = json.loads((ref.path / "holdout.json").read_text())
    for c, r in runs.items():   # the three fits must share what the simulation depends on
        h = json.loads((r.path / "holdout.json").read_text())
        same = {k: (r.cfg.get(k), ref.cfg.get(k)) for k in ("noise_seed", "learnable_params", "atlas", "t1_bold",
                                                             "base_sigma", "init_seed", "eeg_task", "fmri_task")}
        same |= {k: (h[k], ho[k]) for k in ("eeg_half", "block_chunks", "bold_train_trs")}
        bad = {k: v for k, v in same.items() if v[0] != v[1]}
        if bad:
            raise SystemExit(f"{c} differs from joint in {bad}")

    out_dir = args.out_root / f"atlas-{ref.cfg['atlas']}" / f"{ref.sid}_coupling"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg_from_run(ref.path, args.bids, output_dir=out_dir)
    dataset = data.load_subject_eeg(cfg.subject, cfg.eeg_task, cfg.chunk_length)
    keep_eeg_half(dataset, ho["eeg_half"], ho["block_chunks"])
    ctx = pipeline.build_context(cfg, dataset)
    keep_bold_trs(ctx, ho["bold_train_trs"])
    if not np.allclose(np.asarray(ctx.target_psd), ref.sim["eeg_psd_target"]):
        raise SystemExit("rebuilt training-half EEG target != the joint fit's (local BIDS differs?)")
    ch = dataset.channel_indices
    lps = cfg.learnable_params
    fs = 1000.0 / cfg.eeg_stride_ms
    if not np.isclose(fs, dataset.sfreq):
        raise SystemExit(f"simulated EEG at {fs} Hz but the recording is at {dataset.sfreq} Hz")

    # -- the parameter sets
    P = {c: r.params(args.params) for c, r in runs.items()}
    P["init"] = ref.params("init")
    sets = {"joint": P["joint"], "eeg-only": P["eeg-only"], "bold-only": P["bold-only"], "init": P["init"],
            "glued": glue(lps, P["eeg-only"], P["bold-only"], P["eeg-only"]),
            "glued-Gbold": glue(lps, P["eeg-only"], P["bold-only"], P["bold-only"])}
    arrays = {"sets": np.array(list(sets)), "channel_indices": np.asarray(ch),
              "mask_cortical": np.asarray(ctx.mask_cortical), "eeg_freqs": np.asarray(ctx.freqs)}
    for s, vals in sets.items():
        for k, v in vals.items():
            arrays[f"{s}__param__{k}"] = np.asarray(v)
    meta = {"subject": ref.sid, "half": args.half, "params": args.params, "holdout": ho,
            "runs": {c: str(r.path) for c, r in runs.items()}, "noise_seed": cfg.noise_seed,
            "joint_eeg_weight": cfg.joint_eeg_weight, "joint_bold_weight": cfg.joint_bold_weight}

    eeg_loss_fn, bold_loss_fn = pipeline.make_loss_fns(ctx)
    eeg_args = (ctx.target_psd, ch, ctx.leadfield, ctx.smoothing_blocks, ctx.dipole_labels)

    @eqx.filter_jit
    def eeg_vg(diff, static, *a):
        return jax.value_and_grad(eeg_loss_fn)(diff, static, *a)

    @eqx.filter_jit
    def bold_vg(diff, static):
        return jax.value_and_grad(bold_loss_fn)(diff, static)

    # -- 1. forward simulation of the glued sets only, at the fit's own noise
    #    seed (joint / eeg-only / bold-only / init are already simulated in
    #    each fit's simulation_results.npz); held-out scoring is on the CPU
    for s in GLUED_SETS:
        sim = simulate(ctx, with_values(ctx, sets[s]), ch)
        X = sim["bold"]
        arrays[f"{s}__eeg_psd"] = sim["eeg_psd"]
        arrays[f"{s}__bold"] = X
        arrays[f"{s}__fc"], _ = connectivity.fc_matrices(X, ctx.sc.empirical_bold, cfg.tr_ms, skip_t=cfg.bold_skip_trs)
        arrays[f"{s}__fcd"], _ = connectivity.fcd_matrices(X, ctx.sc.empirical_bold, cfg.tr_ms, cfg.dfc_window_trs,
                                                           cfg.dfc_step_trs, skip_t=cfg.bold_skip_trs)
        print(f"[coupling] {s}: simulated")

    # -- 2. each loss's own gradient (unconstrained / optimizer coordinates)
    #    at the start and at the three optima, on the training half
    for pt in GRAD_POINTS:
        diff = with_values(ctx, P[pt])
        le, ge = eeg_vg(diff, ctx.static_params, *eeg_args)
        lb, gb = bold_vg(diff, ctx.static_params)
        arrays[f"grad__{pt}__loss_eeg"], arrays[f"grad__{pt}__loss_bold"] = float(le), float(lb)
        for lp in lps:
            arrays[f"grad__{pt}__eeg__{lp.name}"] = np.asarray(train._param_node(ge, lp).value)
            arrays[f"grad__{pt}__bold__{lp.name}"] = np.asarray(train._param_node(gb, lp).value)
        print(f"[coupling] gradients at {pt}: loss_eeg={float(le):.3e} loss_bold={float(lb):.4f}")

    # -- 3. alpha AEC (in neither loss) from a long EEG simulation per set:
    #    sources through the region-level gain matrix (exactly project_to_scalp,
    #    which is linear), cut into held-out-block-length pieces like the data
    n_nodes = int(ctx.sc.num_nodes)
    gain = np.asarray(project_to_scalp(jnp.eye(n_nodes), ch, ctx.leadfield, ctx.smoothing_blocks, ctx.dipole_labels))
    settle, stride = int(cfg.eeg_settle_ms / cfg.dt), int(cfg.eeg_stride_ms / cfg.dt)
    n_steps = int(np.ceil((args.aec_seconds * 1000.0 + cfg.eeg_settle_ms) / cfg.dt))
    if cfg.solver_block_size:
        n_steps = int(np.ceil(n_steps / cfg.solver_block_size)) * cfg.solver_block_size
    sim_long, long_params = prepare(ctx.network, ctx.solver, t0=cfg.t0, t1=cfg.t0 + n_steps * cfg.dt, dt=cfg.dt)
    diff_long, static_long = train.learnable_partition(long_params, lps)
    run_long = eqx.filter_jit(lambda d, s: sim_long(eqx.combine(d, s)).ys)
    piece = int(round(args.aec_piece_s * fs)) if args.aec_piece_s else ho["block_chunks"] * cfg.chunk_length
    mask = np.asarray(ctx.mask_cortical)[:, None]

    def sensor_aec(src: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        eeg = gain @ src
        pcs = [eeg[:, i:i + piece] for i in range(0, eeg.shape[1] - piece + 1, piece)]
        A, secs = aec(pcs, fs)
        return A, aec(pcs, fs, orth=True)[0], secs

    rng = np.random.default_rng(args.null_seed)
    for s, vals in sets.items():
        ys = np.asarray(run_long(with_values(ctx, vals, diff_long), static_long))
        src = (ys[settle::stride, 1] - ys[settle::stride, 2]).T * mask       # (nodes, T) at fs
        del ys
        if not np.all(np.isfinite(src)):
            print(f"[coupling] {s}: long simulation not finite -- AEC skipped")
            continue
        arrays[f"{s}__aec"], arrays[f"{s}__aec_orth"], secs = sensor_aec(src)
        arrays[f"{s}__alpha_rel"] = _alpha_rel(gain @ src, fs)
        if s == "joint":
            # leakage-only null: each node's source circularly shifted by its
            # own random lag -- same spectra, same head model, no coupling
            T = src.shape[1]
            nulls = []
            for _ in range(args.n_null):
                lag = rng.integers(int(5 * fs), T - int(5 * fs), size=n_nodes)
                nulls.append(sensor_aec(np.stack([np.roll(x, k) for x, k in zip(src, lag)]))[:2])
            arrays["null__aec"] = np.stack([a for a, _ in nulls])
            arrays["null__aec_orth"] = np.stack([b for _, b in nulls])
        meta["aec_seconds"] = secs
        print(f"[coupling] {s}: alpha AEC over {secs:.0f} s of simulated EEG")
    meta |= {"aec_fs": fs, "aec_piece_samples": piece, "n_null": args.n_null}

    np.savez_compressed(out_dir / "coupling.npz", **arrays)
    (out_dir / "coupling.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"[coupling] done -> {out_dir}")


def _alpha_rel(eeg: np.ndarray, fs: float) -> np.ndarray:
    """Per-channel relative alpha power (8-13 / 1-30 Hz, Welch) -- a cheap
    check that a set's long simulation has an alpha rhythm to correlate."""
    from scipy.signal import welch
    from _common import AEC_BAND
    f, P = welch(eeg, fs=fs, nperseg=int(4 * fs), axis=-1)
    a, tot = (f >= AEC_BAND[0]) & (f <= AEC_BAND[1]), (f >= 1) & (f <= 30)
    return P[:, a].sum(1) / P[:, tot].sum(1)


# ---------------------------------------------------------------------------
# template connectome (CPU)

def read_subject_ids(path: Path | None) -> list[str] | None:
    """One id per line or whitespace-separated ('sub-' optional); None = no file."""
    if path is None:
        return None
    ids = [t.removeprefix("sub-") for t in path.read_text().split() if t and not t.startswith("#")]
    if not ids:  # never fall back to "all subjects" on an empty/failed list
        raise SystemExit(f"subjects file {path} is empty")
    return ids


def cmd_sc_template(args) -> None:
    from parrot_neuro.optimization.connectivity import build_sc_template
    runs = load_runs(args.root, need_sim=False)
    atlas = args.atlas or int(runs[0].cfg["atlas"])
    sids = read_subject_ids(args.subjects_file) or sorted({r.sid for r in runs})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    build_sc_template([Subject(str(args.bids), s) for s in sids], atlas, args.out)


# ---------------------------------------------------------------------------
# tasks

def pick_subjects(root: Path, bids: Path, n: int, seed: int, min_fc: float, max_eeg_loss: float) -> list:
    runs = load_runs(root, need_sim=False)
    p = participants(bids).set_index("subject")
    ok = [r for r in runs if r.sid in p.index and np.isfinite(p.age[r.sid])
          and r.diag.get("fc_corr", np.nan) > min_fc and r.losses["loss_eeg"] < max_eeg_loss]
    rng = np.random.default_rng(seed)
    old = [r for r in ok if p.old[r.sid]]
    young = [r for r in ok if not p.old[r.sid]]
    k_old = min(len(old), n // 2)
    picks = list(rng.choice(old, k_old, replace=False)) + list(rng.choice(young, min(len(young), n - k_old), replace=False))
    return sorted(picks, key=lambda r: r.sid)


def pick_nested(root: Path, bids: Path, n: int, seed: int, min_fc: float, max_eeg_loss: float) -> list:
    """Like ``pick_subjects`` (young/old balanced among working fits) but
    nested: one fixed random order per age group, the first n taken -- so a
    smaller n is a subset of a larger one (the recovery subjects are among
    the refit subjects). Used by recovery + refits only, so the task lists
    of the kinds already run do not change."""
    runs = load_runs(root, need_sim=False)
    p = participants(bids).set_index("subject")
    ok = [r for r in runs if r.sid in p.index and np.isfinite(p.age[r.sid])
          and r.diag.get("fc_corr", np.nan) > min_fc and r.losses["loss_eeg"] < max_eeg_loss]
    rng = np.random.default_rng(seed)
    old = [ok[i] for i in rng.permutation(len(ok)) if p.old[ok[i].sid]]
    young = [ok[i] for i in rng.permutation(len(ok)) if not p.old[ok[i].sid]]
    k_old = min(len(old), n // 2)
    return sorted(old[:k_old] + young[:n - k_old], key=lambda r: r.sid)


def cmd_tasks(args) -> None:
    py = "pixi run python examples/article/gpu_fit.py"
    common = f"--bids {args.bids}" + (f" --num-epochs {args.num_epochs}" if args.num_epochs else "")
    lines = []
    plan = {
        "single": (args.n_single, ["eeg-only", "bold-only"]),
        "weights": (args.n_weights, [f"weight={w}" for w in args.weights]),
        "heldout": (args.n_heldout, ["half-A"]),
    }
    for kind in args.kinds:
        if kind == "conditions":
            # every subject x condition x half; condition-major so each node
            # (G consecutive lines) runs the same condition on G subjects
            keep = set(read_subject_ids(args.subjects_file) or [])
            runs = [r for r in load_runs(args.root, need_sim=False) if not keep or r.sid in keep]
            if keep - {r.sid for r in runs}:
                print(f"WARNING: no base run under {args.root} for {sorted(keep - {r.sid for r in runs})}")
            sc_arg = ""
            if "template-sc" in args.conditions:
                tpl = Path(args.out) / f"sc_template_atlas-{runs[0].cfg['atlas']}.npz"
                if not tpl.exists():
                    tpl.parent.mkdir(parents=True, exist_ok=True)
                    from parrot_neuro.optimization.connectivity import build_sc_template
                    # population mean over ALL base runs (not only the --subjects-file subset)
                    build_sc_template([Subject(str(args.bids), r.sid) for r in load_runs(args.root, need_sim=False)],
                                      int(runs[0].cfg["atlas"]), tpl)
                sc_arg = f" --sc-template {tpl}"
            for cond in args.conditions:
                if cond not in CONDITIONS:
                    raise SystemExit(f"unknown condition {cond!r} (choose from {CONDITIONS})")
                for half in args.halves:
                    extra = sc_arg if cond == "template-sc" else ""
                    for r in runs:
                        lines.append(f"{py} fit --base-run {r.path} --variant {cond} --half {half} "
                                     f"--out-root {args.out}/conditions/{cond}_half-{half} {common}{extra}")
        elif kind == "coupling":
            if not args.cond_root:
                raise SystemExit("--kinds coupling needs --cond-root")
            half = args.halves[0]
            have = [{d.name.split("_")[0] for d in (args.cond_root / f"{c}_half-{half}").glob("atlas-*/*")
                     if (d / "holdout.json").exists() and (d / "optimized_params.npz").exists()}
                    for c in COUPLING_SOURCES]
            sids = sorted(set.intersection(*have))
            keep = set(read_subject_ids(args.subjects_file) or sids)
            for sid in [s for s in sids if s in keep]:
                lines.append(f"{py} coupling --cond-root {args.cond_root} --subject {sid} --half {half} "
                             f"--out-root {args.out}/coupling --bids {args.bids}")
        elif kind in plan:
            n, variants = plan[kind]
            for r in pick_subjects(args.root, args.bids, n, args.seed, args.min_fc, args.max_eeg_loss):
                for v in variants:
                    dest = {"single": "single_modality", "weights": "eeg_weight", "heldout": "heldout"}[kind]
                    lines.append(f"{py} fit --base-run {r.path} --variant {v} --out-root {args.out}/{dest} {common}")
        elif kind == "recovery":
            # per subject: --recovery-truths (donor/iid: --n-truth-seeds each; group: once)
            for r in pick_nested(args.root, args.bids, args.n_recovery, args.seed + 1,
                                 args.min_fc, args.max_eeg_loss):
                for truth in args.recovery_truths:
                    for k in ([0] if truth == "group" else range(args.n_truth_seeds)):
                        lines.append(f"{py} recovery --base-run {r.path} --pop-root {args.root} --truth {truth} "
                                     f"--truth-seed {k} --variation {args.variation} "
                                     f"--out-root {args.out}/recovery {common}")
        elif kind == "refits":
            # same subjects as recovery (same picker + seed): refits of the REAL data with the
            # base run's exact config, only the start / noise changed. One results root per
            # (init, noise) cell, as population_params_report_cli.py --replicate-roots expects;
            # the base population itself is the (default, base-noise) cell.
            base_noise = None
            for r in pick_nested(args.root, args.bids, args.n_refit, args.seed + 1, args.min_fc, args.max_eeg_loss):
                base_noise = int(r.cfg["noise_seed"])
                cells = [(str(i), base_noise) for i in args.refit_inits] + [("default", n) for n in args.refit_noises]
                if ("default", base_noise) in cells:
                    raise SystemExit(f"(default, {base_noise}) is the base run itself -- drop it from the refit seeds")
                for init, noise in cells:
                    lines.append(f"{py} fit --base-run {r.path} --variant joint --init-seed {init} --noise-seed {noise} "
                                 f"--out-root {args.out}/refits/init-{init}_noise-{noise} {common}")
            roots = sorted({ln.split("--out-root ")[1].split()[0] for ln in lines if " --init-seed " in ln})
            atlas = load_runs(args.root, need_sim=False)[0].cfg["atlas"]
            print("refit roots for run_article.sh (REPLICATE_ROOTS, after copying back):\n  "
                  + " ".join(f"{x}/atlas-{atlas}" for x in roots), file=sys.stderr)
        elif kind == "fresh-noise":
            for r in pick_subjects(args.root, args.bids, args.n_fresh, args.seed + 2, args.min_fc, args.max_eeg_loss):
                lines.append(f"{py} fresh-noise --base-run {r.path} --out-root {args.out}/fresh_noise --bids {args.bids}")
        else:
            raise SystemExit(f"unknown kind {kind!r}")
    text = "\n".join(lines) + "\n"
    if args.write:
        args.write.write_text(text)
        print(f"{len(lines)} tasks -> {args.write}")
    else:
        print(text, end="")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def base(p):
        p.add_argument("--base-run", required=True, type=Path, help="finished <subject>_both_joint run folder")
        p.add_argument("--bids", type=Path, default=DEFAULT_BIDS)
        p.add_argument("--out-root", type=Path, required=True)
        p.add_argument("--num-epochs", type=int, default=None, help="override (e.g. 2 for a smoke test)")

    p = sub.add_parser("fit")
    base(p)
    p.add_argument("--variant", required=True,
                   help="joint | eeg-only | bold-only | shared | template-sc | weight=<w> | tau-jr=<ms> | half-A | half-B")
    p.add_argument("--half", choices=("A", "B"), default=None,
                   help="fit on this half only (EEG: alternating --block-chunks blocks; BOLD: first/second "
                        "half of the run); the other half is held out. Writes holdout.json")
    p.add_argument("--block-chunks", type=int, default=15)
    p.add_argument("--sc-template", type=Path, default=None, help="template-sc: .npz from `sc-template`")
    p.add_argument("--sc-noise", type=float, default=0.1, help="template-sc: log-normal weight noise std")
    p.add_argument("--sc-seed", type=int, default=0, help="template-sc: noise seed (combined with the subject id)")
    p.add_argument("--init-seed", default=None,
                   help="override the start: an int = random start per node (the base run's init_spread), "
                        "'default' = the homogeneous config init (refits)")
    p.add_argument("--noise-seed", type=int, default=None, help="override the noise seed (refits)")
    p.add_argument("--skip-diagnostics", action="store_true")
    p.set_defaults(fn=cmd_fit)

    p = sub.add_parser("recovery")
    base(p)
    p.add_argument("--pop-root", type=Path, default=DEFAULT_ROOT, help="population the truth is drawn from")
    p.add_argument("--truth", choices=("donor", "group", "iid"), default="donor",
                   help="how the true params are built (see the module docstring)")
    p.add_argument("--donor", default=None, help="donor: subject id (default: drawn with --truth-seed)")
    p.add_argument("--variation", type=float, default=1.0,
                   help="donor: x the donor's deviation from g; iid: x the between-subject SD")
    p.add_argument("--truth-seed", type=int, default=0)
    p.add_argument("--data-noise-seed", type=int, default=1001)
    p.add_argument("--n-target-seeds", type=int, default=4,
                   help="independent long simulations the EEG target chunks are cut from")
    p.add_argument("--n-target-chunks", type=int, default=None,
                   help="2-s chunks averaged into the EEG target (default: as many as the subject's real "
                        "recording, like the real target)")
    p.set_defaults(fn=cmd_recovery)

    p = sub.add_parser("fresh-noise")
    base(p)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(2001, 2011)))
    p.add_argument("--params", choices=("best", "final"), default="best")
    p.set_defaults(fn=cmd_fresh_noise)

    p = sub.add_parser("coupling", help="glued model + per-loss gradients + alpha AEC of one subject (forward only)")
    p.add_argument("--cond-root", type=Path, required=True, help="folder with <condition>_half-<H>/atlas-<n>/ fits")
    p.add_argument("--subject", required=True)
    p.add_argument("--half", default="A", choices=("A", "B"), help="the half the condition fits were trained on")
    p.add_argument("--atlas", type=int, default=None)
    p.add_argument("--bids", type=Path, default=DEFAULT_BIDS)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--params", choices=("best", "final"), default="best", help="best = what the diagnostics simulate")
    p.add_argument("--aec-seconds", type=float, default=120.0, help="simulated EEG for the alpha AEC")
    p.add_argument("--aec-piece-s", type=float, default=None,
                   help="AEC piece length (s); default: one held-out block (block_chunks x chunk_length)")
    p.add_argument("--n-null", type=int, default=5, help="leakage-only null realizations (joint sources shifted)")
    p.add_argument("--null-seed", type=int, default=0)
    p.set_defaults(fn=cmd_coupling)

    p = sub.add_parser("sc-template", help="population-mean connectome for --variant template-sc (CPU)")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="base population (its subjects are averaged)")
    p.add_argument("--bids", type=Path, default=DEFAULT_BIDS)
    p.add_argument("--subjects-file", type=Path, default=None, help="average these subjects instead")
    p.add_argument("--atlas", type=int, default=None, help="default: the base runs' atlas")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(fn=cmd_sc_template)

    p = sub.add_parser("tasks")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--bids", type=Path, default=DEFAULT_BIDS)
    p.add_argument("--out", default="article_fits", help="out-root prefix of the generated commands")
    p.add_argument("--kinds", nargs="+", default=["single", "weights", "heldout", "recovery", "fresh-noise"],
                   help="... | refits (real-data refits from other starts / noise seeds) | conditions (every base subject x --conditions x --halves) | coupling "
                        "(every subject with joint + eeg-only + bold-only fits under --cond-root)")
    p.add_argument("--conditions", nargs="+", default=CONDITIONS)
    p.add_argument("--halves", nargs="+", default=["A"], choices=("A", "B"),
                   help="conditions: halves to fit on (default A; B is held out for evaluation)")
    p.add_argument("--subjects-file", type=Path, default=None,
                   help="conditions: only these subjects (default: every base run under --root)")
    p.add_argument("--cond-root", type=Path, default=None,
                   help="coupling: the held-out condition fits (<cond-root>/<condition>_half-A/atlas-<n>/)")
    p.add_argument("--n-single", type=int, default=10)
    p.add_argument("--n-weights", type=int, default=5)
    p.add_argument("--weights", nargs="+", default=["1e4", "1e6"], help="1e5 = the base run itself")
    p.add_argument("--n-heldout", type=int, default=20)
    p.add_argument("--n-recovery", type=int, default=8, help="recovery: subjects")
    p.add_argument("--recovery-truths", nargs="+", default=["donor", "group"], choices=("donor", "group", "iid"),
                   help="recovery: truth kinds per subject (group runs once, the others --n-truth-seeds times)")
    p.add_argument("--n-truth-seeds", type=int, default=3, help="recovery: donor/iid truths per subject")
    p.add_argument("--variation", type=float, default=1.0)
    p.add_argument("--n-refit", type=int, default=16, help="refits: subjects (young/old balanced)")
    p.add_argument("--refit-inits", nargs="+", type=int, default=list(range(1, 11)),
                   help="refits: random-start seeds, each at the base noise seed")
    p.add_argument("--refit-noises", nargs="+", type=int, default=list(range(2001, 2011)),
                   help="refits: noise seeds, each from the default start")
    p.add_argument("--n-fresh", type=int, default=20)
    p.add_argument("--min-fc", type=float, default=0.05)
    p.add_argument("--max-eeg-loss", type=float, default=1e-4)
    p.add_argument("--num-epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--write", type=Path, default=None)
    p.set_defaults(fn=cmd_tasks)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
