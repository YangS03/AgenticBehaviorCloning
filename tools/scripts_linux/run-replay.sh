#!/usr/bin/env bash
# Replay checks.
# usage: run-replay.sh exec RUN_DIR [--episode N] [--device cpu|cuda] [--strict] [common options]
#          ars exec replay: re-execute a recorded episode's commands and compare
#        run-replay.sh reference SCENE REFERENCE [--out DIR] [--device cpu|cuda] [common options]
#          ars replay: replay a reference report or recording through an online episode
# Common options (common.sh): --gpu N|auto|none (default none; auto when --device cuda), --cpus, --detach LOG, --dry-run.
ARS_SCRIPT_NAME=run-replay.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ars_parse_common "$@"
set -- "${ARS_REST[@]}"
[ $# -ge 2 ] || { sed -n '2,7p' "$0"; exit 2; }
mode=$1; shift
case " $* " in *" --device cuda "*|*" --device=cuda "*) ARS_GPU=${ARS_GPU:-auto} ;; esac
ARS_GPU=${ARS_GPU:-none}
ars_pick_gpu
case "$mode" in
  exec) run_dir=$(ars_abs "$1"); shift; ars_cli exec replay "$run_dir" "$@" ;;
  reference)
    [ $# -ge 2 ] || ars_die "reference needs SCENE REFERENCE"
    scene=$(ars_abs "$1"); reference=$(ars_abs "$2"); shift 2
    ars_cli replay "$scene" "$reference" "$@" ;;
  *) ars_die "mode must be exec or reference, not $mode" ;;
esac
