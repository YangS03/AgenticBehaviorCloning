#!/usr/bin/env bash
# RL training (PPO, rsl_rl) on a task with a reset set.
# usage: run-train.sh TASK.json --spec RL-SPEC.json --reset-set RESET_SET.json
#                     [--worlds N] [--iterations N] [--seed S] [--output-root DIR] [--cache-root DIR] [common options]
#   ars train (src/ars/app/learning); SGS statistics come from the spec's task.statistics
# Placeholder: when training splits into MBRL and PPO entry points, add one mode per entry point here, not new scripts.
# Common options (common.sh): --gpu N|auto|none (default auto), --cpus, --detach LOG, --dry-run. The device is cuda:0 of
# the chosen card unless --device is given.
ARS_SCRIPT_NAME=run-train.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARS_GPU=${ARS_GPU:-auto}
ars_parse_common "$@"
set -- "${ARS_REST[@]}"
[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 2; }
task=$(ars_abs "$1"); shift
pass=() device=0
while [ $# -gt 0 ]; do
  case "$1" in
    --spec|--reset-set|--output-root|--cache-root) pass+=("$1" "$(ars_abs "$2")"); shift 2 ;;
    --device) device=1; pass+=("$1" "$2"); shift 2 ;;
    *) pass+=("$1"); shift ;;
  esac
done
[ $device = 1 ] || { [ "$ARS_GPU" = none ] && pass+=(--device cpu) || pass+=(--device cuda:0); }
ars_pick_gpu
cd "$ARS_REPO"
ars_cli train "$task" "${pass[@]}"
