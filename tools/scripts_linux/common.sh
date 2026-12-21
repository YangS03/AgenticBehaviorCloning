# Sourced by every tools/scripts_linux script; not run on its own. Plain bash over the ars CLI (tools/README.md).
#
# Gives the scripts: the host environment (git/gh config, caches, ARS_ARTIFACT_ROOT), the checkout's
# dev-venv python (ARS_PY), the CPU partition (taskset) and GPU choice, and ars_run/ars_cli helpers that honour
# --dry-run and --detach. Never runs network tools; never writes outside the artifact root, the checkout's
# sibling dev-venv and the paths you pass.
set -euo pipefail

ARS_SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARS_REPO=${ARS_REPO:-$(cd "$ARS_SCRIPTS/../.." && pwd)}

ars_log() { printf '%s: %s\n' "${ARS_SCRIPT_NAME:-ars}" "$*" >&2; }
ars_die() { ars_log "ERROR $*"; exit 2; }

if [ -z "${ARS_HOME:-}" ] && [ -f "${ARS_ENV_SH:-}" ]; then
  set +u
  . "$ARS_ENV_SH" >/dev/null 2>&1 || true
  set -u
fi

# Artifact root: ARS_ARTIFACT_ROOT > tools/launch/artifact-root.local.json (tools/launch/artifact_root.py). The tracked
# default is a Windows path, so without either the run would write into ~/.local/share on a shared account: refuse.
if [ -z "${ARS_ARTIFACT_ROOT:-}" ]; then
  ARS_ARTIFACT_ROOT=$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import artifact_root as a; print(a.resolve()["path"])' \
    "$ARS_REPO/tools/launch" 2>/dev/null) || ars_die "no ARS artifact root. Set ARS_ENV_SH, export ARS_ARTIFACT_ROOT, or write tools/launch/artifact-root.local.json"
  export ARS_ARTIFACT_ROOT
fi
ARS_MAIN_PY=${ARS_MAIN_PY:-$ARS_ARTIFACT_ROOT/envs/main/bin/python}
# One dev-venv per checkout, next to it (provision_env.py refuses one inside the checkout): <parent>/venv-<name>.
ARS_VENV=${ARS_VENV:-$(dirname "$ARS_REPO")/venv-$(basename "$ARS_REPO")}
ARS_PY=$ARS_VENV/bin/python
export ARS_CATALOGUE_ROOT=${ARS_CATALOGUE_ROOT:-$ARS_REPO}

ARS_CPUS=${ARS_CPUS:-}
ARS_GPU=${ARS_GPU:-}
ARS_DRY_RUN=${ARS_DRY_RUN:-0}
ARS_DETACH_LOG=
ARS_REST=()

# Strip the options every script shares; the rest is left in ARS_REST.
#   --gpu N|auto|none   physical card (CUDA_VISIBLE_DEVICES); auto = least-loaded; none = CPU only
#   --cpus LIST|all     taskset CPU list (default ARS_CPUS); all = no taskset
#   --venv DIR          dev-venv to use (default <checkout parent>/venv-<checkout name>)
#   --shared-kernel-cache  ARS_SHARED_KERNEL_CACHE=1 (one machine-wide Warp cache; keep off when profiling)
#   --detach LOG        run detached (setsid nohup), output to LOG; prints the PID
#   --dry-run           print the command and environment, run nothing
ars_parse_common() {
  ARS_REST=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --gpu) ARS_GPU=$2; shift 2 ;;
      --cpus) ARS_CPUS=$2; shift 2 ;;
      --venv) ARS_VENV=$2; ARS_PY=$ARS_VENV/bin/python; shift 2 ;;
      --shared-kernel-cache) export ARS_SHARED_KERNEL_CACHE=1; shift ;;
      --detach) ARS_DETACH_LOG=$2; shift 2 ;;
      --dry-run) ARS_DRY_RUN=1; shift ;;
      *) ARS_REST+=("$1"); shift ;;
    esac
  done
  [ "$ARS_CPUS" = all ] && ARS_CPUS=
  return 0
}

# CUDA_VISIBLE_DEVICES from --gpu: a card that exists, the least-loaded one (memory used, then utilisation), or none.
ars_pick_gpu() {
  case "${ARS_GPU:-}" in
    '') return 0 ;;
    none) export CUDA_VISIBLE_DEVICES=; return 0 ;;
  esac
  command -v nvidia-smi >/dev/null || ars_die "--gpu $ARS_GPU but nvidia-smi is not available"
  local table; table=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
  if [ "$ARS_GPU" = auto ]; then
    ARS_GPU=$(printf '%s\n' "$table" | tr -d ' ' | sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1)
  elif ! printf '%s\n' "$table" | tr -d ' ' | cut -d, -f1 | grep -qx "$ARS_GPU"; then
    ars_die "GPU $ARS_GPU does not exist here; cards: $(printf '%s\n' "$table" | tr -d ' ' | cut -d, -f1 | paste -sd' ')"
  fi
  export CUDA_VISIBLE_DEVICES=$ARS_GPU
  ars_log "GPU $ARS_GPU (CUDA_VISIBLE_DEVICES=$ARS_GPU, seen as cuda:0)"
}

# The checkout's dev-venv; created on first use, recreated when it belongs to another checkout.
ars_ensure_venv() {
  if [ -f "$ARS_VENV/ars-dev-venv.json" ] && grep -q "\"worktree\": \"$ARS_REPO\"" "$ARS_VENV/ars-dev-venv.json"; then return 0; fi
  [ -x "$ARS_MAIN_PY" ] || ars_die "main environment missing: $ARS_MAIN_PY (python tools/env/provision_env.py build)"
  local force=()
  if [ -f "$ARS_VENV/ars-dev-venv.json" ]; then force=(--force); ars_log "dev-venv $ARS_VENV belongs to another checkout; recreating"; fi
  if [ "$ARS_DRY_RUN" = 1 ]; then ars_log "would create dev-venv $ARS_VENV for $ARS_REPO"; return 0; fi
  ars_log "creating dev-venv $ARS_VENV for $ARS_REPO"
  local out
  out="$("$ARS_MAIN_PY" -I -B "$ARS_REPO/tools/env/provision_env.py" dev-venv "$ARS_REPO" "$ARS_VENV" "${force[@]}")" || { printf "%s
" "$out" >&2; ars_die "could not create the dev-venv $ARS_VENV"; }
}

ars_git_head() { git -C "$ARS_REPO" rev-parse HEAD; }

# Run a command under the CPU partition; --dry-run prints it, --detach starts it in its own session.
ars_run() {
  local cmd=("$@")
  [ -n "$ARS_CPUS" ] && cmd=(taskset -c "$ARS_CPUS" "${cmd[@]}")
  if [ "$ARS_DRY_RUN" = 1 ]; then
    printf 'env:'; env | grep -E '^(ARS_|CUDA_VISIBLE_DEVICES=)' | sort | sed 's/^/ /' | tr '\n' ' '; echo
    printf 'cmd:'; printf ' %q' "${cmd[@]}"; echo
    return 0
  fi
  if [ -n "$ARS_DETACH_LOG" ]; then
    mkdir -p "$(dirname "$ARS_DETACH_LOG")"
    setsid nohup "${cmd[@]}" >"$ARS_DETACH_LOG" 2>&1 < /dev/null &
    ars_log "detached PID $! (process group $!), log $ARS_DETACH_LOG; stop with: kill -- -$!"
    return 0
  fi
  "${cmd[@]}"
}

# ars <command> ... with this checkout's code. Adds --candidate <HEAD> where the CLI requires it and none was given.
ars_cli() {
  ars_ensure_venv
  local args=("$@") has_candidate=0 a
  for a in "${args[@]}"; do case "$a" in --candidate|--candidate=*) has_candidate=1 ;; esac; done
  case "${args[0]:-} ${args[1]:-}" in
    "eval run") ;;  # a suite; the other eval form takes a task
    run\ *|eval\ *|commands\ *|worker\ *|record\ *|editor\ *|train\ *|"resets build"|"real2sim compare"|"real2sim iterate")
      [ $has_candidate = 1 ] || args+=(--candidate "$(ars_git_head)") ;;
  esac
  ars_run "$ARS_PY" -m ars "${args[@]}"
}

# Absolute path (the target may not exist yet).
ars_abs() { realpath -m -- "$1"; }
