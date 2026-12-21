#!/usr/bin/env bash
# Reconstruction agent run (real2sim or human2sim): ars pipeline run (docs/architecture/agent-workflows/README.md).
# usage: run-recon.sh INPUT RUN_DIR [--mode full|scene] [--stages recon,seal,...] [--episodes N] [--budget-file F] [--model M]
#                     [--effort E] [--reseal] [--keep-intermediate] [--session-blobs] [common options]
# Common options (common.sh): --gpu N|auto|none (default auto), --cpus, --venv, --shared-kernel-cache, --detach LOG, --dry-run.
# Rerunning the same command with the same RUN_DIR resumes it. Exit 0 = selection_state succeeded.
ARS_SCRIPT_NAME=${ARS_SCRIPT_NAME:-run-recon.sh}
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARS_GPU=${ARS_GPU:-auto}
ars_parse_common "$@"
set -- "${ARS_REST[@]}"
[ $# -ge 2 ] || { sed -n '2,7p' "$0"; exit 2; }
input=$(ars_abs "$1"); run_dir=$(ars_abs "$2"); shift 2
[ -d "$input" ] || ars_die "input directory not found: $input"
pass=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model) export ARS_AGENT_TERMINAL_MODEL=$2; shift 2 ;;
    --effort) export ARS_AGENT_TERMINAL_EFFORT=$2; shift 2 ;;
    --budget-file) pass+=(--budget-file "$(ars_abs "$2")"); shift 2 ;;
    *) pass+=("$1"); shift ;;
  esac
done
ars_pick_gpu
ars_log "input $input -> run dir $run_dir"
cd "$ARS_REPO"   # pipeline confirms the checkout with git rev-parse
ars_cli pipeline run --input "$input" --run-dir "$run_dir" --gpu 0 "${pass[@]}"
