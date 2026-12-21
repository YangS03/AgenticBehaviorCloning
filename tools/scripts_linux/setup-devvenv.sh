#!/usr/bin/env bash
# Make a checkout or worktree runnable: its dev-venv, the menagerie submodule, no stale bytecode.
# usage: setup-devvenv.sh [CHECKOUT] [--venv DIR] [--force] [--no-menagerie] [--dry-run]
#  1. dev-venv <parent>/venv-<name> on the main environment (tools/env/provision_env.py dev-venv), so processes ARS
#     re-executes with -I (workers, test children) import this checkout; PYTHONPATH alone does not reach them.
#  2. third_party/mujoco_menagerie: when empty, a symlink to the host's read-only shared checkout of the pinned sha
#     ($ARS_MENAGERIE_CO/<sha>), marked skip-worktree so it
#     is never committed. Without it robot tests skip or fail.
#  3. __pycache__ directories left in src/ by packages that moved away (e.g. the old runtime package after the S4 move).
# CHECKOUT defaults to the checkout holding this script.
ARS_SCRIPT_NAME=setup-devvenv.sh
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then ARS_REPO=$(realpath -- "$1"); shift; export ARS_REPO; fi
. "$here/common.sh"
force=() menagerie=1
ars_parse_common "$@"
for a in "${ARS_REST[@]}"; do
  case "$a" in
    --force) force=(--force) ;;
    --no-menagerie) menagerie=0 ;;
    *) ars_die "unknown option $a" ;;
  esac
done
[ -f "$ARS_REPO/src/ars/__init__.py" ] || ars_die "not an ARS checkout: $ARS_REPO"
do_() { if [ "$ARS_DRY_RUN" = 1 ]; then printf 'cmd:'; printf ' %q' "$@"; echo; else "$@"; fi; }

# 1. dev-venv
if [ ${#force[@]} -gt 0 ] || ! { [ -f "$ARS_VENV/ars-dev-venv.json" ] && grep -q "\"worktree\": \"$ARS_REPO\"" "$ARS_VENV/ars-dev-venv.json"; }; then
  [ -f "$ARS_VENV/ars-dev-venv.json" ] && force=(--force)
  [ -x "$ARS_MAIN_PY" ] || ars_die "main environment missing: $ARS_MAIN_PY"
  do_ "$ARS_MAIN_PY" -I -B "$ARS_REPO/tools/env/provision_env.py" dev-venv "$ARS_REPO" "$ARS_VENV" "${force[@]}"
fi
ars_log "dev-venv $ARS_VENV -> $ARS_REPO/src"

# 2. menagerie
sub=$ARS_REPO/third_party/mujoco_menagerie
if [ $menagerie = 1 ] && [ ! -L "$sub" ] && [ -z "$(ls -A "$sub" 2>/dev/null)" ]; then
  pin=$(git -C "$ARS_REPO" ls-tree HEAD third_party/mujoco_menagerie | awk '{print $3}')
  shared=${ARS_MENAGERIE_CO:-}/$pin
  if [ -n "${ARS_MENAGERIE_CO:-}" ] && [ -n "$pin" ] && [ -d "$shared" ]; then
    do_ rmdir "$sub" 2>/dev/null || true
    do_ ln -s "$shared" "$sub"
    do_ git -C "$ARS_REPO" update-index --skip-worktree third_party/mujoco_menagerie
    ars_log "menagerie -> $shared (read-only, skip-worktree)"
  else
    ars_log "WARNING menagerie submodule empty and no shared checkout $shared; robot tests will skip. Set ARS_MENAGERIE_CO, or: git -C $ARS_REPO submodule update --init --reference <another checkout>/third_party/mujoco_menagerie third_party/mujoco_menagerie"
  fi
fi

# 3. stale bytecode of moved packages (directories with __pycache__ but no .py left). The emptied directories go too:
# an empty src/ars/<old> would still import as a namespace package and hide the move.
while IFS= read -r cache; do
  if [ -z "$(find "$(dirname "$cache")" -maxdepth 1 -name '*.py' -print -quit)" ]; then
    do_ rm -rf "$cache"
    ars_log "removed stale $cache"
  fi
done < <(find "$ARS_REPO/src" -type d -name __pycache__)
[ "$ARS_DRY_RUN" = 1 ] || find "$ARS_REPO/src" -mindepth 1 -type d -empty -delete
