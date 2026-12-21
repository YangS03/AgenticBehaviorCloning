#!/usr/bin/env bash
# Sealing.
# usage: run-seal.sh reseal INPUT RUN_DIR [--stages recon,seal] [run-recon.sh options]
#          seal-gate the last successful trial of a blocked recon stage without an agent session, then the remaining
#          stages (ars pipeline run --reseal)
#        run-seal.sh seal RECON --commit SHA [--plan PLAN] [--out OUT.arsscene] [common options]
#          ars scene seal: seal one scene revision into a read-only scene file
#        run-seal.sh render-final <ars render-final arguments> [common options]
#          render a finished run's final video again with the seal settings (ars render-final --help)
ARS_SCRIPT_NAME=run-seal.sh
here=$(dirname "${BASH_SOURCE[0]}")
[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 2; }
mode=$1; shift
case "$mode" in
  reseal) export ARS_SCRIPT_NAME; exec "$here/run-recon.sh" "$@" --reseal ;;
  seal|render-final) ;;
  *) echo "run-seal.sh: ERROR mode must be reseal, seal or render-final, not $mode" >&2; exit 2 ;;
esac
. "$here/common.sh"
[ "$mode" = render-final ] && ARS_GPU=${ARS_GPU:-auto}   # the final video renders on a GPU
ars_parse_common "$@"
set -- "${ARS_REST[@]}"
ars_pick_gpu
if [ "$mode" = seal ]; then
  recon=$(ars_abs "$1"); shift
  ars_cli scene seal "$recon" "$@"
else
  ars_cli render-final "$@"
fi
