#!/usr/bin/env bash
# Editor (server + owned worker) on this checkout: ars editor with the dev-venv as worker python.
# usage: editor.sh [SCENE] [--device cuda:0|cpu] [--port P] [--allow-ik-objectives] [--checkpoints] [common options]
# Defaults: tests/fixtures/drop.json, cuda:0 of the least-loaded card (--gpu auto), port 18090. Reach it with an ssh
# tunnel (ssh -N -L 18090:127.0.0.1:18090 <host>). Start it for one check and stop it by PID afterwards.
ARS_SCRIPT_NAME=editor.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARS_GPU=${ARS_GPU:-auto}
ars_parse_common "$@"
set -- "${ARS_REST[@]}"
scene=tests/fixtures/drop.json
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then scene=$1; shift; fi
scene=$(cd "$ARS_REPO" && ars_abs "$scene")
pass=("$@")
case " $* " in *" --device "*) ;; *) [ "$ARS_GPU" = none ] && pass+=(--device cpu) || pass+=(--device cuda:0) ;; esac
case " $* " in *" --port "*) ;; *) pass+=(--port 18090) ;; esac
ars_pick_gpu
ars_ensure_venv
cd "$ARS_REPO"
ars_cli editor "$scene" --worker-python "$ARS_PY" "${pass[@]}"
