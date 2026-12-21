#!/usr/bin/env bash
# Teacher/student episodes on a sealed scene: ars agent rollout (src/ars/agent_workflows_verified/flows/teacher_student/README.md).
# usage: run-teacher-student.sh SCENE.arsscene TASK.json OUT [--roles teacher|teacher+student] [--episodes N]
#                               [--model M] [--effort E] [common options: --gpu (default auto), --detach LOG, --dry-run, ...]
# OUT must be new or empty.
ARS_SCRIPT_NAME=run-teacher-student.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARS_GPU=${ARS_GPU:-auto}
ars_parse_common "$@"
set -- "${ARS_REST[@]}"
[ $# -ge 3 ] || { sed -n '2,5p' "$0"; exit 2; }
scene=$(ars_abs "$1"); task=$(ars_abs "$2"); out=$(ars_abs "$3"); shift 3
[ -f "$scene" ] || ars_die "scene not found: $scene"
[ -f "$task" ] || ars_die "task not found: $task"
pass=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model) export ARS_AGENT_TERMINAL_MODEL=$2; shift 2 ;;
    --effort) export ARS_AGENT_TERMINAL_EFFORT=$2; shift 2 ;;
    *) pass+=("$1"); shift ;;
  esac
done
ars_pick_gpu
cd "$ARS_REPO"
ars_cli agent rollout --scene "$scene" --task "$task" --out "$out" --gpu 0 "${pass[@]}"
