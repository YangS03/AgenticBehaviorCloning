#!/usr/bin/env bash
# Any ars CLI command with this checkout's code (the Linux counterpart of tools/scripts_win/Invoke-Ars.ps1).
# usage: ars.sh [--gpu N|auto|none] [--cpus LIST|all] [--venv DIR] [--detach LOG] [--dry-run] <ars arguments...>
#   ars.sh dev doctor
#   ars.sh run tests/fixtures/drop.json --steps 10 --device cpu --eager      (--candidate defaults to HEAD)
ARS_SCRIPT_NAME=ars.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ars_parse_common "$@"
[ ${#ARS_REST[@]} -gt 0 ] || { sed -n '2,5p' "$0"; exit 2; }
ars_pick_gpu
ars_cli "${ARS_REST[@]}"
