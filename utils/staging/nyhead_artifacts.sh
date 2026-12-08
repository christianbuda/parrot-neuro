#!/usr/bin/env bash
#
# EEG-artifact leadfields for the New York Head subjects. Run after run_reconstruction.sh.
#
#   1. nyhead.py artifacts: HArtMuT's own eye + muscle sources become the artifact dipoles,
#      unwarped (HArtMuT is defined in the NY frame), minus those within 5 mm of an electrode.
#   2. make_leadfield_artifacts.py on the CGAL mesh of the NY labels (the brain CGAL mesh).
#      The orchestrator's artifacts stage can't do this step: it requires an eye compartment.
#   3. Register the leadfields in the manifests, as the orchestrator does.
#
#   Usage: utils/staging/nyhead_artifacts.sh <src_root> <bids_root> [sub-NYheadSym sub-NYheadAsym]

set -euo pipefail

ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../.." &> /dev/null && pwd )"
source "$ROOT/bin/images.sh"

SRC_DIR="$1"
BIDS_DIR="$2"
shift 2
[ "$#" -eq 0 ] && set -- sub-NYheadSym sub-NYheadAsym
DERIV="$BIDS_DIR/derivatives"
THREADS="${THREADS:-32}"

"$ROOT/bin/stage.sh" nyhead "$SRC_DIR" "$BIDS_DIR" artifacts "$@"

for sub in "$@"; do
    id="${sub#sub-}"
    log="$DERIV/logs/$sub/artifacts-leadfields_log.txt"
    echo "Solving artifact leadfields for $sub (log: $log)"
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$DERIV":/derivatives \
        --entrypoint python3 "$IMG_FORWARD_SOLVERS" /scripts/make_leadfield_artifacts.py \
        --subject "$id" --output_dir /derivatives --threads "$THREADS" \
        --mesh_path "/derivatives/tetmesh/$sub/tetrahedral_mesh.mesh" \
        --tissue_names "/derivatives/tetmesh/$sub/labels.txt" \
        --conductivities_path "/derivatives/tetmesh/$sub/conductivities.txt" \
        --groups_json_file "/derivatives/artifacts/dipoles/$sub/solve_groups.json" \
        > "$log.partial" 2>&1
    mv "$log.partial" "$log"
    for variant in eyes eyes-positions muscle muscle-positions; do
        docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$DERIV":/derivatives -w / \
            --entrypoint python "$IMG_QC" -m qc.manifests --output-dir /derivatives \
            --subject "$id" --step artifacts-leadfields --variant "$variant" \
            --producer-tag "$IMG_FORWARD_SOLVERS"
    done
done
echo "Done. Refresh the QC report with: run_reconstruction.sh ... --stages qc"
