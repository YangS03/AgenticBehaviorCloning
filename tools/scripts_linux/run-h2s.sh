#!/usr/bin/env bash
# human2sim agent run: run-recon.sh after `ars inputs check --h2s INPUT` (task.md first line "profile: video-human-single"
# for single-worker default, or "profile: video-human-multi" for multi-worker; robot lines optional; a video in videos/; the manifest;
# agent_workflows_verified/driver/input_edit.py).
# usage: run-h2s.sh INPUT RUN_DIR [run-recon.sh options]
ARS_SCRIPT_NAME=run-h2s.sh
here=$(dirname "${BASH_SOURCE[0]}")
[ $# -ge 2 ] || { sed -n '2,4p' "$0"; exit 2; }
input=$1
. "$here/common.sh"
ars_parse_common "${@:3}"   # --venv / --dry-run for the check; run-recon.sh parses the options again
if [ "$ARS_DRY_RUN" = 1 ]; then
  ars_log "would check: ars inputs check --h2s $input"
else
  ars_ensure_venv
  "$ARS_PY" -m ars inputs check --h2s "$input" >&2 || ars_die "ars inputs check --h2s $input found problems (listed above); the run is not started"
fi
export ARS_SCRIPT_NAME
exec "$here/run-recon.sh" "$@"
