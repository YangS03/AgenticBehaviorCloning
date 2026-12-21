#!/usr/bin/env bash
# Compile Warp kernels into the shared kernel cache (ars dev prewarm) so later runs with --shared-kernel-cache start warm.
# usage: prewarm.sh [--force] [--scene S --device D]... [--neighbours] [--no-render] [--wait SECONDS] [common options]
# --force after module moves (reorg batches). The cache root is ARS_KERNEL_CACHE_ROOT or <artifact root>/kernel-cache.
# Common options (common.sh): --gpu N|auto|none (default auto), --cpus, --detach LOG, --dry-run.
ARS_SCRIPT_NAME=prewarm.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARS_GPU=${ARS_GPU:-auto}
ars_parse_common "$@"
set -- "${ARS_REST[@]}"
export ARS_SHARED_KERNEL_CACHE=1
ars_pick_gpu
ars_cli dev prewarm --repo "$ARS_REPO" "$@"
