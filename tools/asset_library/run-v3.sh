#!/usr/bin/env bash
set -eu
read -ra sources <<< "${ARS_BATCH_SOURCES:-usdcraft simready geniesim artvip robowild}"
exec "${ARS_BATCH_PYTHON:-python3}" -I -B "$(dirname "$0")/run.py" batch "${sources[@]}" "$@"
