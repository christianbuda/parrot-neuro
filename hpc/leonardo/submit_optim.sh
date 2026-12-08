#!/bin/bash
###############################################################################
# EEG+BOLD optimization submitter for CINECA LEONARDO.
#
# Single source of truth for the SLURM resources (partition / QoS / GPU /
# cores / walltime / mem) of the optimization stage, and for building the
# subject-index job array. optim_cohort.sbatch is a thin runner that just
# does what it's told (same split as submit_cohort.sh / cohort.sbatch for the
# reconstruction pipeline).
#
# This is a SEPARATE stage from reconstruction: it runs in a `pixi` env (no
# container), reads a subject's EEG+fMRI+leadfield derivatives, and writes
# fitted-parameter results -- it does not touch the .sif cache.
#
# Usage (run each step in order the first time you use this):
#   ./submit_optim.sh smoke [subject]     # ~2 epochs, debug QoS, no diagnostics
#                                          #   -- "does the env + pipeline even run on a GPU node"
#   ./submit_optim.sh pilot [subject]     # full hyperparameters, ONE subject, timed + GPU-util logged
#                                          #   -- "how long does a real fit take" (read this before `run`)
#   ./submit_optim.sh run                 # full job array over the cohort
#   ./submit_optim.sh list                # show the array + resource matrix, submit nothing
#
#   PARROT_DRYRUN=1 ./submit_optim.sh run   # print the sbatch command, submit nothing
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$SCRIPT_DIR/config.local.sh" ] || { echo "ERROR: hpc/leonardo/config.local.sh not found -- cp it from config.local.sh.example"; exit 1; }
# Values already in the environment (call-time overrides like
# OPTIM_NUM_EPOCHS=5 ./submit_optim.sh ..., or what submit_optim.sh exported to
# this job) win over config.local.sh, even if it assigns them plainly.
_env_overrides="$(declare -px | grep -E '^declare -x (OPTIM|REPLICATE)_[A-Za-z0-9_]*=' || true)"
. "$SCRIPT_DIR/config.local.sh"
eval "$_env_overrides"; unset _env_overrides

: "${ACCT:?set ACCT in config.local.sh}"
: "${WORKDIR:?set WORKDIR in config.local.sh}"
BIDS="${BIDS:-$WORKDIR/parrot/bids}"
PARTICIPANTS="${PARTICIPANTS:-$BIDS/participants.tsv}"
# Reuses the SAME subject list as the reconstruction cohort (per-account
# choice: only reconstructed subjects are candidates for the fit anyway).
SUBJ_FILE="${SUBJ_FILE:-$WORKDIR/parrot/cohort_subjects.txt}"
OPTIM_OUTPUT_DIR="${OPTIM_OUTPUT_DIR:-$WORKDIR/parrot/eeg_bold_fit_res}"

BOOST_PART="${BOOST_PART:-boost_usr_prod}"
BOOST_QOS="${BOOST_QOS:-normal}"
DEBUG_QOS="${DEBUG_QOS:-boost_qos_dbg}"
PILOT_QOS="${PILOT_QOS:-boost_qos_lprod}"    # 4-day wall: unmeasured, so start generous
ARRAY_THROTTLE="${ARRAY_THROTTLE-%40}"   # unset -> %40; set but empty -> no cap
MAX_SUBMIT="${MAX_SUBMIT:-1000}"

# --- fit hyperparameters -- defaults mirror examples/eeg_bold_fit_new.py ----
# (and eeg_bold_fit_cli.py's own argparse defaults); override any of these in
# config.local.sh (OPTIM_ATLAS=..., etc.) or as a call-time env var.
OPTIM_ATLAS="${OPTIM_ATLAS:-1000}"
OPTIM_SPACING="${OPTIM_SPACING:-2.0}"
OPTIM_LEADFIELD_LABEL="${OPTIM_LEADFIELD_LABEL:-duneuroCGAL}"
OPTIM_OPTIMIZE="${OPTIM_OPTIMIZE:-both}"
# bold_model: "hrf" (default, linear HRF-kernel convolution) | "balloon"
# (Friston/Deco Balloon-Windkessel hemodynamic ODE) -- see eeg_bold_fit_cli.py
# --bold-model.
OPTIM_BOLD_MODEL="${OPTIM_BOLD_MODEL:-hrf}"
# schedule: "alternating" (default, original interleaved fit) | "phased"
# (splits OPTIM_NUM_EPOCHS in half: BOLD-only then EEG-only) | "joint" (one
# combined EEG+BOLD loss/step per epoch instead of two separate ones) -- see
# eeg_bold_fit_cli.py --schedule. joint_*_weight only matters for "joint".
OPTIM_SCHEDULE="${OPTIM_SCHEDULE:-alternating}"
OPTIM_JOINT_EEG_WEIGHT="${OPTIM_JOINT_EEG_WEIGHT:-1e5}"
OPTIM_JOINT_BOLD_WEIGHT="${OPTIM_JOINT_BOLD_WEIGHT:-1.0}"
# BOLD loss is a weighted combination of static FC + dFC/FCD (both computed
# from the same simulated trajectory -- see train.make_bold_loss_fn); either
# weight at 0 recovers a single-mode fit.
OPTIM_BOLD_FC_WEIGHT="${OPTIM_BOLD_FC_WEIGHT:-0.5}"
OPTIM_BOLD_DFC_WEIGHT="${OPTIM_BOLD_DFC_WEIGHT:-0.5}"
# dFC sliding-window length/stride in TRs (config.BoldFitConfig.dfc_window_trs/
# dfc_step_trs) -- two of the 7 fields Optuna/wandb sweep (see
# eeg_bold_fit_optuna.py / sweep_eeg_bold.yaml); set from a completed search's
# best trial same as the other 5.
OPTIM_DFC_WINDOW_TRS="${OPTIM_DFC_WINDOW_TRS:-6}"
OPTIM_DFC_STEP_TRS="${OPTIM_DFC_STEP_TRS:-1}"
OPTIM_NUM_EPOCHS="${OPTIM_NUM_EPOCHS:-300}"
OPTIM_BOLD_EVERY="${OPTIM_BOLD_EVERY:-2}"
OPTIM_EEG_TASK="${OPTIM_EEG_TASK:-eyesclosed}"
OPTIM_FMRI_TASK="${OPTIM_FMRI_TASK:-rest}"
OPTIM_LEARNING_RATE="${OPTIM_LEARNING_RATE:-1e-2}"
# Empty (default) = reuse OPTIM_LEARNING_RATE for the BOLD step too -- EEG and
# BOLD each get their own Adam state, so they can also use different rates.
OPTIM_LEARNING_RATE_BOLD="${OPTIM_LEARNING_RATE_BOLD:-}"
# Optional BOLD spectral-shape term (connectivity.bold_psd_band, restricted to
# the 0.01-0.1Hz bandpass) -- 0 (default) = off.
OPTIM_BOLD_PSD_WEIGHT="${OPTIM_BOLD_PSD_WEIGHT:-0}"
# Optional EEG gamma-band term: log(PSD) MSE over 15-40Hz, alongside the
# existing normalized-linear PSD MSE over 1-15Hz -- 0 (default) = off.
OPTIM_GAMMA_WEIGHT="${OPTIM_GAMMA_WEIGHT:-0}"
# GPU-memory fixes for atlas=1000 + the long default BOLD horizon (t1_bold=
# 320000ms). Validated on GPU locally (2026-07-29): WITHOUT both of these,
# atlas=1000 OOMs even on an 80G card -- they fix two DIFFERENT OOM sites
# (the one-time warm-up solve vs. the actual training gradient step), so
# both are needed together, not either alone. WITH both, measured peak was
# ~31GiB -- comfortable headroom under the A100's 64G. See
# train.build_simulators' / network.build_network's docstrings for why.
#   t1_warmup:         duration (ms) of the one-time BOLD history warm-up,
#                       independent of t1_bold -- does NOT shorten the BOLD
#                       signal your FC/dFC loss actually sees.
#   solver_block_size: checkpoints the integration scan; ~1.3-1.7x more
#                       compute, exact gradient either way. Also the BOLD
#                       simulator's streaming HRF convolution block size (see
#                       train.build_simulators) -- must be an exact multiple
#                       of the BOLD period in raw steps (tr_ms/dt), not just
#                       ~sqrt(n_steps); 1400 (one TR/block) is the default.
OPTIM_T1_WARMUP="${OPTIM_T1_WARMUP:-30000}"
OPTIM_SOLVER_BLOCK_SIZE="${OPTIM_SOLVER_BLOCK_SIZE:-1400}"
# Early stopping (train.is_loss_stalled): stop once every actively-optimized
# loss's trend has stayed flat/increasing for OPTIM_EARLY_STOP_PATIENCE
# consecutive OPTIM_EARLY_STOP_WINDOW-sized checks. Empty (default) = off,
# matching config.BoldFitConfig's own default -- set an int to opt in.
OPTIM_EARLY_STOP_PATIENCE="${OPTIM_EARLY_STOP_PATIENCE:-}"
OPTIM_EARLY_STOP_WINDOW="${OPTIM_EARLY_STOP_WINDOW:-20}"
OPTIM_EARLY_STOP_MIN_DELTA="${OPTIM_EARLY_STOP_MIN_DELTA:-1e-3}"

# Cohort-array resources. TIME/MEM/CPUS are UNMEASURED defaults -- run `pilot`
# first and set these (in config.local.sh) from what you actually observe;
# see the README "read the pilot" section. Billing is per-GPU on Booster, so
# this always takes exactly one.
OPTIM_CPUS="${OPTIM_CPUS:-8}"
OPTIM_MEM="${OPTIM_MEM:-64G}"
OPTIM_TIME="${OPTIM_TIME:-08:00:00}"

# Noise / initialization seeds (eeg_bold_fit_cli.py --noise-seed / --init-seed).
# Empty = the CLI defaults (noise seed 69, homogeneous LearnableParam.init).
OPTIM_NOISE_SEED="${OPTIM_NOISE_SEED:-}"
OPTIM_INIT_SEED="${OPTIM_INIT_SEED:-}"
OPTIM_INIT_SPREAD="${OPTIM_INIT_SPREAD:-0.5}"
OPTIM_INIT_KEEP="${OPTIM_INIT_KEEP:-}"       # space-separated params kept at default init, e.g. "G"
OPTIM_RUN_TAG="${OPTIM_RUN_TAG:-}"           # suffixes the per-subject JAX cache dir

# `replicates` design (stability across initialization AND noise): one job
# array per (init seed x noise seed) cell, each into its own output root
# ${REPLICATE_OUTPUT_PREFIX}_init-<i>_noise-<n>. "default" = homogeneous init.
# The (default, 69) cell is the plain `run` output, so it is skipped unless
# REPLICATE_INCLUDE_BASE=1. Full crossing separates init from noise variance.
REPLICATE_INIT_SEEDS="${REPLICATE_INIT_SEEDS:-default 1 2 3}"
REPLICATE_NOISE_SEEDS="${REPLICATE_NOISE_SEEDS:-69 1001}"
REPLICATE_INCLUDE_BASE="${REPLICATE_INCLUDE_BASE:-0}"
REPLICATE_OUTPUT_PREFIX="${REPLICATE_OUTPUT_PREFIX:-$OPTIM_OUTPUT_DIR}"
# Whole-node packing: each array element takes a node and runs this many fits
# at once, one per GPU (optim_pack.sbatch). CPUs/mem default to that many
# times the single-fit OPTIM_CPUS/OPTIM_MEM; override if the node is smaller.
REPLICATE_GPUS_PER_NODE="${REPLICATE_GPUS_PER_NODE:-4}"
REPLICATE_NODE_CPUS="${REPLICATE_NODE_CPUS:-}"
REPLICATE_NODE_MEM="${REPLICATE_NODE_MEM:-}"
# Subjects when none are given on the command line (one per line or
# tab-separated; see hpc/pick_replicate_subjects.py).
REPLICATE_SUBJECTS_FILE="${REPLICATE_SUBJECTS_FILE:-}"
# Where the packed jobs' SLURM .out/.err and per-fit logs go -- on WORKDIR,
# not the submit dir (usually the clone in $HOME, whose quota is tiny).
REPLICATE_LOG_DIR="${REPLICATE_LOG_DIR:-$WORKDIR/parrot/logs/optim-rep}"

DRYRUN="${PARROT_DRYRUN:-0}"

build_subjects() {
    mkdir -p "$(dirname "$SUBJ_FILE")"
    if [ "$#" -gt 0 ]; then
        printf '%s\n' "$@" | sed 's#^sub-##' > "$SUBJ_FILE"
    else
        [ -f "$PARTICIPANTS" ] || { echo "ERROR: participants.tsv not found at $PARTICIPANTS" >&2; exit 1; }
        awk -F'\t' 'NR>1 && $1!="" { id=$1; sub(/^sub-/,"",id); print id }' "$PARTICIPANTS" > "$SUBJ_FILE"
    fi
    N=$(wc -l < "$SUBJ_FILE")
    [ "$N" -gt 0 ] || { echo "ERROR: no subjects to run" >&2; exit 1; }
    echo "$N"
}

# Exports every OPTIM_* + resource var so `--export=ALL` propagates them.
export_run_vars() {
    export OPTIM_ATLAS OPTIM_SPACING OPTIM_LEADFIELD_LABEL OPTIM_OPTIMIZE OPTIM_BOLD_MODEL \
           OPTIM_SCHEDULE OPTIM_JOINT_EEG_WEIGHT OPTIM_JOINT_BOLD_WEIGHT \
           OPTIM_BOLD_FC_WEIGHT OPTIM_BOLD_DFC_WEIGHT OPTIM_DFC_WINDOW_TRS OPTIM_DFC_STEP_TRS \
           OPTIM_NUM_EPOCHS OPTIM_BOLD_EVERY OPTIM_EEG_TASK OPTIM_FMRI_TASK OPTIM_LEARNING_RATE \
           OPTIM_LEARNING_RATE_BOLD OPTIM_BOLD_PSD_WEIGHT OPTIM_GAMMA_WEIGHT \
           OPTIM_OUTPUT_DIR OPTIM_SOLVER_BLOCK_SIZE OPTIM_T1_WARMUP \
           OPTIM_EARLY_STOP_PATIENCE OPTIM_EARLY_STOP_WINDOW OPTIM_EARLY_STOP_MIN_DELTA \
           OPTIM_NOISE_SEED OPTIM_INIT_SEED OPTIM_INIT_SPREAD OPTIM_INIT_KEEP OPTIM_RUN_TAG
}

CMD="${1:-}"
case "$CMD" in
    smoke)
        subject="${2:-${SUBJECT:-010002}}"
        export_run_vars
        export OPTIM_SUBJECT="$subject" OPTIM_NUM_EPOCHS=2 OPTIM_SKIP_DIAGNOSTICS=1 OPTIM_GPU_UTIL_LOG=0
        unset OPTIM_SUBJECTS_FILE || true
        echo "[smoke] subject=$subject  qos=$DEBUG_QOS  epochs=2 (diagnostics skipped) -- sanity check only"
        cmd=( sbatch --account="$ACCT" --job-name=parrot-optim-smoke
              --partition="$BOOST_PART" --qos="$DEBUG_QOS" --gres=gpu:1
              --cpus-per-task=4 --time=00:30:00 --mem=32G --export=ALL
              "$SCRIPT_DIR/optim_cohort.sbatch" )
        if [ "$DRYRUN" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
        ;;

    pilot)
        subject="${2:-${SUBJECT:-010002}}"
        export_run_vars
        export OPTIM_SUBJECT="$subject" OPTIM_SKIP_DIAGNOSTICS=0 OPTIM_GPU_UTIL_LOG=1
        unset OPTIM_SUBJECTS_FILE || true
        echo "[pilot] subject=$subject  qos=$PILOT_QOS  epochs=$OPTIM_NUM_EPOCHS  atlas=$OPTIM_ATLAS  optimize=$OPTIM_OPTIMIZE  schedule=$OPTIM_SCHEDULE"
        echo "[pilot] this is a MEASUREMENT run -- read its walltime + GPU-idle before sizing 'run'"
        cmd=( sbatch --account="$ACCT" --job-name=parrot-optim-pilot
              --partition="$BOOST_PART" --qos="$PILOT_QOS" --gres=gpu:1
              --cpus-per-task="$OPTIM_CPUS" --time=2-00:00:00 --mem="$OPTIM_MEM" --export=ALL
              "$SCRIPT_DIR/optim_cohort.sbatch" )
        if [ "$DRYRUN" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
        ;;

    run)
        shift || true
        subjects=( "$@" )

        # Same live-array footgun guard as submit_cohort.sh: a targeted retry
        # racing a still-draining full-cohort array can corrupt the shared
        # subjects-file / double-process a subject.
        if [ "${#subjects[@]}" -gt 0 ] && command -v squeue >/dev/null 2>&1; then
            live=$(squeue --me -h -o '%j' 2>/dev/null | grep -c '^parrot-optim' || true)
            if [ "${live:-0}" -gt 0 ] && [ "${PARROT_FORCE:-0}" != 1 ]; then
                echo "ERROR: $live parrot-optim* task(s) still queued/running; refusing a targeted retry" >&2
                echo "       until the cohort drains, or set PARROT_FORCE=1 to override." >&2
                exit 1
            fi
        fi

        N=$(build_subjects "${subjects[@]+"${subjects[@]}"}")
        if [ "$N" -gt "$MAX_SUBMIT" ]; then
            echo "ERROR: $N subjects > MAX_SUBMIT=$MAX_SUBMIT (QOS submit cap). Submit a subset, or raise MAX_SUBMIT in config.local.sh if the real cap is higher." >&2
            exit 1
        fi
        ARR="0-$((N - 1))${ARRAY_THROTTLE}"

        SUBJ_FILE_ACTIVE="${SUBJ_FILE%.txt}.optim.$(date +%Y%m%d-%H%M%S)-$$.txt"
        cp "$SUBJ_FILE" "$SUBJ_FILE_ACTIVE"
        echo "[run] subject snapshot: $SUBJ_FILE_ACTIVE"

        export_run_vars
        export OPTIM_SUBJECTS_FILE="$SUBJ_FILE_ACTIVE" OPTIM_SKIP_DIAGNOSTICS=0 OPTIM_GPU_UTIL_LOG=0
        unset OPTIM_SUBJECT || true

        src=$([ "${#subjects[@]}" -gt 0 ] && echo "subset (${subjects[*]})" || echo "$PARTICIPANTS")
        echo "[run] $N subjects from $src  ->  --array=$ARR"
        echo "[run] resources: gpu:1  ${OPTIM_CPUS}c  time=$OPTIM_TIME  mem=$OPTIM_MEM  qos=$BOOST_QOS"
        cmd=( sbatch --account="$ACCT" --job-name=parrot-optim
              --partition="$BOOST_PART" --qos="$BOOST_QOS" --gres=gpu:1
              --cpus-per-task="$OPTIM_CPUS" --time="$OPTIM_TIME" --mem="$OPTIM_MEM"
              --array="$ARR" --export=ALL --parsable
              "$SCRIPT_DIR/optim_cohort.sbatch" )
        if [ "$DRYRUN" = 1 ]; then
            printf '%q ' "${cmd[@]}"; echo
        else
            jid=$("${cmd[@]}")
            echo "[run] submitted: $jid  Watch: squeue --me ; cancel: scancel -u \$USER --name=parrot-optim"
        fi
        ;;

    replicates)
        shift || true
        subjects=( "$@" )
        if [ "${#subjects[@]}" -eq 0 ] && [ -n "$REPLICATE_SUBJECTS_FILE" ]; then
            [ -f "$REPLICATE_SUBJECTS_FILE" ] || { echo "ERROR: REPLICATE_SUBJECTS_FILE=$REPLICATE_SUBJECTS_FILE not found" >&2; exit 1; }
            # one id per line or tab/space-separated (subj_id.txt style); "sub-" optional
            mapfile -t subjects < <(tr '\t ' '\n\n' < "$REPLICATE_SUBJECTS_FILE" | sed '/^$/d')
        fi
        [ "${#subjects[@]}" -gt 0 ] || { echo "ERROR: no subjects -- pass them (./submit_optim.sh replicates <subj ...>) or set REPLICATE_SUBJECTS_FILE (e.g. from hpc/pick_replicate_subjects.py)" >&2; exit 1; }
        G="$REPLICATE_GPUS_PER_NODE"
        TASKS="${SUBJ_FILE%.txt}.replicates.$(date +%Y%m%d-%H%M%S)-$$.tasks"
        mkdir -p "$(dirname "$TASKS")"
        : > "$TASKS"
        roots=()
        for init in $REPLICATE_INIT_SEEDS; do
            for noise in $REPLICATE_NOISE_SEEDS; do
                if [ "$init" = default ] && [ "$noise" = 69 ] && [ "$REPLICATE_INCLUDE_BASE" != 1 ]; then continue; fi
                roots+=( "${REPLICATE_OUTPUT_PREFIX}_init-${init}_noise-${noise}/atlas-$OPTIM_ATLAS" )
            done
        done
        # subject-major: a node mostly runs one subject's refits (similar runtimes, less idle GPU)
        for subj in "${subjects[@]}"; do
            subj="${subj#sub-}"
            for init in $REPLICATE_INIT_SEEDS; do
                for noise in $REPLICATE_NOISE_SEEDS; do
                    if [ "$init" = default ] && [ "$noise" = 69 ] && [ "$REPLICATE_INCLUDE_BASE" != 1 ]; then continue; fi
                    echo "$subj $init $noise ${REPLICATE_OUTPUT_PREFIX}_init-${init}_noise-${noise}" >> "$TASKS"
                done
            done
        done
        # Create every output root NOW (login node): a wrong prefix -- typically
        # $WORKDIR used on the command line, where the login shell doesn't have
        # it, giving "/<dir>/..." -- fails here, not after the queue wait.
        case "$REPLICATE_OUTPUT_PREFIX" in
            /*) ;;
            *) echo "ERROR: REPLICATE_OUTPUT_PREFIX must be an absolute path, got '$REPLICATE_OUTPUT_PREFIX'" >&2; exit 1 ;;
        esac
        for root in "${roots[@]}"; do
            if ! mkdir -p "${root%/atlas-*}" 2>/dev/null; then
                echo "ERROR: cannot create output dir ${root%/atlas-*}" >&2
                echo "       REPLICATE_OUTPUT_PREFIX='$REPLICATE_OUTPUT_PREFIX' -- if you set it on the command line" >&2
                echo "       with \$WORKDIR, note that WORKDIR only exists inside config.local.sh: use the literal path." >&2
                exit 1
            fi
        done
        NT=$(wc -l < "$TASKS")
        NN=$(( (NT + G - 1) / G ))
        CPUS="${REPLICATE_NODE_CPUS:-$(( G * OPTIM_CPUS ))}"
        MEM="${REPLICATE_NODE_MEM:-$(( G * ${OPTIM_MEM%G} ))G}"
        echo "[replicates] ${#subjects[@]} subjects x $(( NT / ${#subjects[@]} )) refits = $NT fits; $G per node -> $NN node jobs"
        echo "[replicates] init seeds {$REPLICATE_INIT_SEEDS} x noise seeds {$REPLICATE_NOISE_SEEDS}; tasks: $TASKS"
        echo "[replicates] per node: gpu x$G  ${CPUS}c  mem=$MEM  time=$OPTIM_TIME"
        export_run_vars
        mkdir -p "$REPLICATE_LOG_DIR"
        export OPTIM_TASKS_FILE="$TASKS" OPTIM_GPUS_PER_NODE="$G" OPTIM_RUNNER="$SCRIPT_DIR/optim_cohort.sbatch" \
               OPTIM_PACK_LOGDIR="$REPLICATE_LOG_DIR" OPTIM_SKIP_DIAGNOSTICS=0 OPTIM_GPU_UTIL_LOG=0
        unset OPTIM_SUBJECT OPTIM_SUBJECTS_FILE || true
        cmd=( sbatch --account="$ACCT" --job-name=parrot-optim-rep
              --partition="$BOOST_PART" --qos="$BOOST_QOS" --gres=gpu:$G
              --cpus-per-task="$CPUS" --time="$OPTIM_TIME" --mem="$MEM"
              --array="0-$((NN - 1))${ARRAY_THROTTLE}" --export=ALL --parsable
              --output="$REPLICATE_LOG_DIR/parrot-optim-rep-%A_%a.out"
              --error="$REPLICATE_LOG_DIR/parrot-optim-rep-%A_%a.err"
              "$SCRIPT_DIR/optim_pack.sbatch" )
        if [ "$DRYRUN" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; head -n "$G" "$TASKS" | sed 's/^/    node 0: /'
        else echo "[replicates] submitted: $("${cmd[@]}")  (job + per-fit logs: $REPLICATE_LOG_DIR)"; fi
        echo "[replicates] when done, add to the population report:"
        echo "    --replicate-roots ${roots[*]}"
        ;;

    article)
        # Extra fits of examples/article (gpu_fit.py): written once to
        # $ARTICLE_OUT/tasks.txt by `gpu_fit.py tasks` on this login node, then
        # packed G per node (optim_tasks.sbatch). Re-running reuses tasks.txt
        # (stable task indices -> finished tasks are skipped by their log).
        shift || true
        : "${ARTICLE_ROOT:?set ARTICLE_ROOT to the base population (absolute, .../atlas-<n>, <subject>_both_joint folders)}"
        [ -d "$ARTICLE_ROOT" ] || { echo "ERROR: ARTICLE_ROOT=$ARTICLE_ROOT not found" >&2; exit 1; }
        ARTICLE_OUT="${ARTICLE_OUT:-$WORKDIR/parrot/article_fits}"
        case "$ARTICLE_OUT" in /*) ;; *) echo "ERROR: ARTICLE_OUT must be an absolute path, got '$ARTICLE_OUT'" >&2; exit 1 ;; esac
        kinds=( "$@" )
        # no kinds -> the original shared tasks.txt / logs (default "single heldout");
        # explicit kinds -> their OWN task file + log dir (tasks_<kinds>.txt,
        # logs_<kinds>/): the done-check matches logs by task index, so two
        # task lists must never share a log dir
        if [ "${#kinds[@]}" -gt 0 ]; then
            tag="$(IFS=-; echo "${kinds[*]}")"
            TASKS="$ARTICLE_OUT/tasks_${tag}.txt"; LOGS="$ARTICLE_OUT/logs_${tag}"
        else
            kinds=( single heldout ); TASKS="$ARTICLE_OUT/tasks.txt"; LOGS="$ARTICLE_OUT/logs"
        fi
        # 1 = one fit per job (gpu:1, OPTIM_CPUS, OPTIM_MEM -- the single-fit
        # request); >1 packs that many fits per node like `replicates`
        G="${ARTICLE_GPUS_PER_NODE:-1}"
        CLONE="$(cd "$SCRIPT_DIR/../.." && pwd)"     # tasks are built AND run from this clone
        mkdir -p "$ARTICLE_OUT" "$LOGS"
        if [ ! -f "$TASKS" ] || [ "${ARTICLE_REGEN:-0}" = 1 ]; then
            targs=( --root "$ARTICLE_ROOT" --bids "$BIDS" --out "$ARTICLE_OUT" --kinds "${kinds[@]}"
                    --n-single "${ARTICLE_N_SINGLE:-10}" --n-heldout "${ARTICLE_N_HELDOUT:-20}"
                    --n-recovery "${ARTICLE_N_RECOVERY:-8}" --n-truth-seeds "${ARTICLE_N_TRUTH_SEEDS:-3}"
                    --recovery-truths ${ARTICLE_RECOVERY_TRUTHS:-donor group}
                    --variation "${ARTICLE_VARIATION:-1.0}"
                    --n-refit "${ARTICLE_N_REFIT:-16}"
                    --refit-inits ${ARTICLE_REFIT_INITS:-1 2 3 4 5 6 7 8 9 10}
                    --refit-noises ${ARTICLE_REFIT_NOISES:-2001 2002 2003 2004 2005 2006 2007 2008 2009 2010}
                    --write "$TASKS" )
            [ -n "${ARTICLE_NUM_EPOCHS:-}" ] && targs+=( --num-epochs "$ARTICLE_NUM_EPOCHS" )
            PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
            (cd "$CLONE" && "$PIXI" run --as-is python examples/article/gpu_fit.py tasks "${targs[@]}")
        else
            echo "[article] reusing $TASKS (ARTICLE_REGEN=1 to rebuild it)"
        fi
        NT=$(grep -cv '^\s*\(#\|$\)' "$TASKS" || true)
        [ "$NT" -gt 0 ] || { echo "ERROR: no tasks in $TASKS" >&2; exit 1; }
        NN=$(( (NT + G - 1) / G ))
        CPUS="${REPLICATE_NODE_CPUS:-$(( G * OPTIM_CPUS ))}"
        MEM="${REPLICATE_NODE_MEM:-$(( G * ${OPTIM_MEM%G} ))G}"
        TIME="${ARTICLE_TIME:-$OPTIM_TIME}"
        echo "[article] $NT tasks; $G per node -> $NN node jobs; per node: gpu x$G  ${CPUS}c  mem=$MEM  time=$TIME"
        echo "[article] base: $ARTICLE_ROOT  out: $ARTICLE_OUT  logs: $LOGS"
        export WORKDIR REPO="$CLONE" OPTIM_TASKS_FILE="$TASKS" OPTIM_GPUS_PER_NODE="$G" OPTIM_PACK_LOGDIR="$LOGS"
        cmd=( sbatch --account="$ACCT" --job-name=parrot-optim-art
              --partition="$BOOST_PART" --qos="$BOOST_QOS" --gres=gpu:$G
              --cpus-per-task="$CPUS" --time="$TIME" --mem="$MEM"
              --array="0-$((NN - 1))${ARRAY_THROTTLE}" --export=ALL --parsable
              --output="$LOGS/parrot-optim-art-%A_%a.out"
              --error="$LOGS/parrot-optim-art-%A_%a.err"
              "$SCRIPT_DIR/optim_tasks.sbatch" )
        if [ "$DRYRUN" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; head -n "$G" "$TASKS" | sed 's/^/    node 0: /'
        else echo "[article] submitted: $("${cmd[@]}")"; fi
        ;;

    conditions)
        # Held-out condition fits (gpu_fit.py tasks --kinds conditions): every
        # base subject x {joint, eeg-only, bold-only, shared, template-sc} x
        # half A (default; COND_HALVES="A B" adds half B), fitted on that half only (the rest is held out for the
        # local fit_quality.py --heldout-root evaluation). Packed
        # COND_GPUS_PER_NODE (default 4) fits per node, one per GPU; tasks are
        # condition-major, so a node runs 4 subjects of the same condition.
        # tasks.txt (+ the SC template) are written once on the login node;
        # rerunning resubmits only the tasks whose log has no success line.
        shift || true
        : "${ARTICLE_ROOT:?set ARTICLE_ROOT to the base population (absolute, .../atlas-<n>, <subject>_both_joint folders)}"
        [ -d "$ARTICLE_ROOT" ] || { echo "ERROR: ARTICLE_ROOT=$ARTICLE_ROOT not found" >&2; exit 1; }
        COND_OUT="${COND_OUT:-$WORKDIR/parrot/heldout_conditions}"
        case "$COND_OUT" in /*) ;; *) echo "ERROR: COND_OUT must be an absolute path, got '$COND_OUT'" >&2; exit 1 ;; esac
        conds=( "$@" )
        G="${COND_GPUS_PER_NODE:-4}"
        CLONE="$(cd "$SCRIPT_DIR/../.." && pwd)"
        TASKS="$COND_OUT/tasks.txt"
        LOGS="$COND_OUT/logs"
        mkdir -p "$COND_OUT" "$LOGS"
        if [ ! -f "$TASKS" ] || [ "${COND_REGEN:-0}" = 1 ]; then
            targs=( --root "$ARTICLE_ROOT" --bids "$BIDS" --out "$COND_OUT" --kinds conditions
                    --halves ${COND_HALVES:-A} --write "$TASKS" )
            [ "${#conds[@]}" -gt 0 ] && targs+=( --conditions "${conds[@]}" )
            [ -n "${COND_SUBJECTS_FILE:-}" ] && targs+=( --subjects-file "$COND_SUBJECTS_FILE" )
            [ -n "${COND_NUM_EPOCHS:-}" ] && targs+=( --num-epochs "$COND_NUM_EPOCHS" )
            PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
            (cd "$CLONE" && "$PIXI" run --as-is python examples/article/gpu_fit.py tasks "${targs[@]}")
        else
            echo "[conditions] reusing $TASKS (COND_REGEN=1 to rebuild it; condition args ignored)"
        fi
        NT=$(grep -cv '^\s*\(#\|$\)' "$TASKS" || true)
        [ "$NT" -gt 0 ] || { echo "ERROR: no tasks in $TASKS" >&2; exit 1; }
        NN=$(( (NT + G - 1) / G ))
        [ "$NN" -le "$MAX_SUBMIT" ] || { echo "ERROR: $NN node jobs > MAX_SUBMIT=$MAX_SUBMIT -- pass fewer conditions per submission" >&2; exit 1; }
        CPUS="${REPLICATE_NODE_CPUS:-$(( G * OPTIM_CPUS ))}"
        MEM="${REPLICATE_NODE_MEM:-$(( G * ${OPTIM_MEM%G} ))G}"
        TIME="${COND_TIME:-$OPTIM_TIME}"
        QOS="${COND_QOS:-$BOOST_QOS}"
        echo "[conditions] $NT fits; $G per node -> $NN node jobs (array throttle '${ARRAY_THROTTLE}')"
        echo "[conditions] per node: gpu x$G  ${CPUS}c  mem=$MEM  time=$TIME  qos=$QOS"
        echo "[conditions] base: $ARTICLE_ROOT  out: $COND_OUT/conditions/<condition>_half-<A|B>  logs: $LOGS"
        export WORKDIR REPO="$CLONE" OPTIM_TASKS_FILE="$TASKS" OPTIM_GPUS_PER_NODE="$G" OPTIM_PACK_LOGDIR="$LOGS"
        cmd=( sbatch --account="$ACCT" --job-name=parrot-optim-cond
              --partition="$BOOST_PART" --qos="$QOS" --gres=gpu:$G
              --cpus-per-task="$CPUS" --time="$TIME" --mem="$MEM"
              --array="0-$((NN - 1))${ARRAY_THROTTLE}" --export=ALL --parsable
              --output="$LOGS/parrot-optim-cond-%A_%a.out"
              --error="$LOGS/parrot-optim-cond-%A_%a.err"
              "$SCRIPT_DIR/optim_tasks.sbatch" )
        if [ "$DRYRUN" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; head -n "$G" "$TASKS" | sed 's/^/    node 0: /'
        else echo "[conditions] submitted: $("${cmd[@]}")  Watch: squeue --me -n parrot-optim-cond"; fi
        ;;

    coupling)
        # Coupling tests on the finished held-out condition fits (gpu_fit.py
        # coupling): glued JR(eeg-only)+WC(bold-only) model, per-loss gradients,
        # alpha AEC -- forward only, one subject per GPU (~30-40 min each),
        # COUPLING_GPUS_PER_NODE (default 4) per node. Reads
        # $COND_OUT/conditions, writes $COND_OUT/coupling/atlas-<n>/<id>_coupling.
        shift || true
        COND_OUT="${COND_OUT:-$WORKDIR/parrot/heldout_conditions}"
        case "$COND_OUT" in /*) ;; *) echo "ERROR: COND_OUT must be an absolute path, got '$COND_OUT'" >&2; exit 1 ;; esac
        [ -d "$COND_OUT/conditions" ] || { echo "ERROR: no $COND_OUT/conditions (run \`conditions\` first)" >&2; exit 1; }
        G="${COUPLING_GPUS_PER_NODE:-4}"
        CLONE="$(cd "$SCRIPT_DIR/../.." && pwd)"
        TASKS="$COND_OUT/coupling_tasks.txt"
        LOGS="$COND_OUT/coupling_logs"
        mkdir -p "$LOGS"
        if [ ! -f "$TASKS" ] || [ "${COUPLING_REGEN:-0}" = 1 ]; then
            targs=( --bids "$BIDS" --out "$COND_OUT" --kinds coupling --cond-root "$COND_OUT/conditions"
                    --halves ${COND_HALVES:-A} --write "$TASKS" )
            [ "$#" -gt 0 ] && { printf '%s\n' "$@" > "$COND_OUT/coupling_subjects.txt"; targs+=( --subjects-file "$COND_OUT/coupling_subjects.txt" ); }
            [ -n "${COND_SUBJECTS_FILE:-}" ] && [ "$#" -eq 0 ] && targs+=( --subjects-file "$COND_SUBJECTS_FILE" )
            PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
            (cd "$CLONE" && "$PIXI" run --as-is python examples/article/gpu_fit.py tasks "${targs[@]}")
        else
            echo "[coupling] reusing $TASKS (COUPLING_REGEN=1 to rebuild it; subject args ignored)"
        fi
        NT=$(grep -cv '^\s*\(#\|$\)' "$TASKS" || true)
        [ "$NT" -gt 0 ] || { echo "ERROR: no tasks in $TASKS" >&2; exit 1; }
        NN=$(( (NT + G - 1) / G ))
        [ "$NN" -le "$MAX_SUBMIT" ] || { echo "ERROR: $NN node jobs > MAX_SUBMIT=$MAX_SUBMIT -- pass a subject subset" >&2; exit 1; }
        CPUS="${REPLICATE_NODE_CPUS:-$(( G * OPTIM_CPUS ))}"
        MEM="${REPLICATE_NODE_MEM:-$(( G * ${OPTIM_MEM%G} ))G}"
        TIME="${COUPLING_TIME:-03:00:00}"
        QOS="${COND_QOS:-$BOOST_QOS}"
        echo "[coupling] $NT subjects; $G per node -> $NN node jobs; per node: gpu x$G  ${CPUS}c  mem=$MEM  time=$TIME  qos=$QOS"
        echo "[coupling] in: $COND_OUT/conditions  out: $COND_OUT/coupling  logs: $LOGS"
        export WORKDIR REPO="$CLONE" OPTIM_TASKS_FILE="$TASKS" OPTIM_GPUS_PER_NODE="$G" OPTIM_PACK_LOGDIR="$LOGS"
        cmd=( sbatch --account="$ACCT" --job-name=parrot-optim-coup
              --partition="$BOOST_PART" --qos="$QOS" --gres=gpu:$G
              --cpus-per-task="$CPUS" --time="$TIME" --mem="$MEM"
              --array="0-$((NN - 1))${ARRAY_THROTTLE}" --export=ALL --parsable
              --output="$LOGS/parrot-optim-coup-%A_%a.out"
              --error="$LOGS/parrot-optim-coup-%A_%a.err"
              "$SCRIPT_DIR/optim_tasks.sbatch" )
        if [ "$DRYRUN" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; head -n "$G" "$TASKS" | sed 's/^/    node 0: /'
        else echo "[coupling] submitted: $("${cmd[@]}")  Watch: squeue --me -n parrot-optim-coup"; fi
        ;;

    list)
        N=$(build_subjects)
        echo "$N subjects -> --array=0-$((N-1))${ARRAY_THROTTLE}  (file: $SUBJ_FILE)"
        printf '  gpu:1  %sc  time=%s  mem=%s  qos=%s (part=%s)\n' "$OPTIM_CPUS" "$OPTIM_TIME" "$OPTIM_MEM" "$BOOST_QOS" "$BOOST_PART"
        printf '  atlas=%s  optimize=%s  bold_model=%s  schedule=%s  bold_fc_weight=%s  bold_dfc_weight=%s  dfc_window_trs=%s  dfc_step_trs=%s  epochs=%s  bold_every=%s  t1_warmup=%s  solver_block_size=%s  early_stop_patience=%s\n' \
            "$OPTIM_ATLAS" "$OPTIM_OPTIMIZE" "$OPTIM_BOLD_MODEL" "$OPTIM_SCHEDULE" "$OPTIM_BOLD_FC_WEIGHT" "$OPTIM_BOLD_DFC_WEIGHT" "$OPTIM_DFC_WINDOW_TRS" "$OPTIM_DFC_STEP_TRS" "$OPTIM_NUM_EPOCHS" "$OPTIM_BOLD_EVERY" \
            "${OPTIM_T1_WARMUP:-off}" "${OPTIM_SOLVER_BLOCK_SIZE:-off}" "${OPTIM_EARLY_STOP_PATIENCE:-off}"
        if [ "$OPTIM_SCHEDULE" = "joint" ]; then
            printf '  joint_eeg_weight=%s  joint_bold_weight=%s\n' "$OPTIM_JOINT_EEG_WEIGHT" "$OPTIM_JOINT_BOLD_WEIGHT"
        fi
        printf '  learning_rate_bold=%s  bold_psd_weight=%s  gamma_weight=%s\n' \
            "${OPTIM_LEARNING_RATE_BOLD:-off}" "$OPTIM_BOLD_PSD_WEIGHT" "$OPTIM_GAMMA_WEIGHT"
        echo "  output: $OPTIM_OUTPUT_DIR"
        printf '  seeds: noise=%s  init=%s (spread %s, keep: %s)\n' "${OPTIM_NOISE_SEED:-69}" "${OPTIM_INIT_SEED:-default}" "$OPTIM_INIT_SPREAD" "${OPTIM_INIT_KEEP:-none}"
        printf '  replicates design: init {%s} x noise {%s} -> %s_init-<i>_noise-<n>; %s fits/node; subjects file: %s\n' "$REPLICATE_INIT_SEEDS" "$REPLICATE_NOISE_SEEDS" "$REPLICATE_OUTPUT_PREFIX" "$REPLICATE_GPUS_PER_NODE" "${REPLICATE_SUBJECTS_FILE:-none}"
        ;;

    *)
        cat >&2 <<'EOF'
usage: submit_optim.sh <command>

  smoke [subject]   ONE subject, 2 epochs, debug QoS, no diagnostics
                     ("does the env + pipeline run on a GPU node") -- subject
                     defaults to $SUBJECT (config.local.sh)
  pilot [subject]    ONE subject, full hyperparameters, timed + GPU-util
                     logged -- read this before `run` (see README)
  run [subject ...]  full dependency-free job array over the cohort. No args
                     = every subject in participants.tsv; positional args =
                     just those subjects (small pilot / targeted retry)
  replicates [subj ...]
                     stability refits: every subject x (REPLICATE_INIT_SEEDS x
                     REPLICATE_NOISE_SEEDS) cell, packed REPLICATE_GPUS_PER_NODE
                     (default 4) fits per node, one per GPU; each cell writes to
                     ${REPLICATE_OUTPUT_PREFIX}_init-<i>_noise-<n>. Subjects from
                     the args, else REPLICATE_SUBJECTS_FILE
  article [kind ...] examples/article GPU fits (gpu_fit.py tasks: single,
                     heldout, weights, recovery, fresh-noise; default
                     "single heldout") from the base population ARTICLE_ROOT,
                     into ARTICLE_OUT, one fit per job (gpu:1; set
                     ARTICLE_GPUS_PER_NODE=4 to pack a node). Rerun to
                     resubmit only unfinished tasks. Explicit kinds get their
                     own tasks_<kinds>.txt + logs_<kinds>/. Recovery knobs:
                     ARTICLE_N_RECOVERY (8 subjects), ARTICLE_N_TRUTH_SEEDS
                     (3 donor truths each), ARTICLE_RECOVERY_TRUTHS ("donor
                     group"), ARTICLE_VARIATION (1.0). Refit knobs (kind
                     "refits": real-data refits with the base runs' exact
                     config): ARTICLE_N_REFIT (16 subjects), ARTICLE_REFIT_INITS
                     ("1 .. 10", base noise), ARTICLE_REFIT_NOISES ("2001 ..
                     2010", default start)
  conditions [cond ...]
                     held-out fits: every subject of ARTICLE_ROOT x conditions
                     (joint eeg-only bold-only shared template-sc; default all)
                     x half A (COND_HALVES), fitted on it only, into COND_OUT
                     (default $WORKDIR/parrot/heldout_conditions), 4 fits per
                     node (COND_GPUS_PER_NODE). Knobs: COND_SUBJECTS_FILE,
                     COND_HALVES, COND_NUM_EPOCHS, COND_TIME, COND_QOS,
                     COND_REGEN=1. Rerun to resubmit only unfinished tasks
  coupling [subj ...]
                     coupling tests on the finished conditions fits (glued
                     JR/WC model, per-loss gradients, alpha AEC; forward only,
                     ~30-40 min/subject) into $COND_OUT/coupling, 4 per node
                     (COUPLING_GPUS_PER_NODE). Knobs: COUPLING_TIME (3 h),
                     COUPLING_REGEN=1, COND_SUBJECTS_FILE
  list              print the cohort array + resource matrix; submit nothing

  PARROT_DRYRUN=1 ...   print the sbatch command instead of submitting

Config (account/paths/partitions/fit hyperparameters) is read from
hpc/leonardo/config.local.sh.
EOF
        exit 1 ;;
esac
