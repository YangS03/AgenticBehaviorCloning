"""Standard TensorBoard keys of ARS RL runs (every task: sgs gear/nut/rod, cable tie, screw, ...).

A run shows at most these sections (about 100 tags):

    train/        success_rate | abnormal_rate | timeout_rate | dropped_rate   episode outcomes since the last iteration
                  finished_episodes        finished training episodes (the sampler's running total)
                  frontier_bin             earliest expert group with SR >= 0.5 (lower = the policy solves more of the task)
                  earliest_bin_success     SR of episodes started in the earliest group
                  sr_rung<r>               training SR of recovery rung r (all groups together; r >= 1)
    train_sr_bin/<kk>_<stage>              training SR per display group kk (00-19) of trajectory time tau, expert rows only
    sampler/      exploit_steps | entropy | draws_rung<r>   reset sampler (draws_rung<r>: share of all draws)
    sampler_draws_bin/<kk>_<stage>         reset-sampler draws per group, expert rows only
    diag/<name>   at most 11 optimiser / simulation-guard / capacity diagnostics (DIAG)
    bc/loss, bc/weight                     BC warm-start term
    eval/sr_overall, eval/frontier_bin, eval_sr_bin/<kk>_<stage>   fixed-row evaluation of saved checkpoints
    eval_sr_family/<family>                evaluation SR of the fixed rows of a generated reset family (no trajectory
                                           time: goal_dislodge, held_carry, ...); one tag per family
    task/<name>                            task-specific measures (teeth_mean, flush_mean, ...)

Recovery rungs never get per-group sections; per-layer / per-parameter / per-sampler-group series are not logged.
`<kk>_<stage>` names the stage the group starts in (the trajectory's stage table); without a stage table it is `<kk>`.
rsl_rl's own Loss/*, Perf/*, Policy/*, Train/* keys stay as they are. Eval scalars go into the run's own tree
(<run>/eval/ or the run's writer), never into a separate run.
"""

GROUPS = 20                 # display groups of tau (init_state.samplers.GROUPS)
FRONTIER_SR = 0.5
OUTCOMES = ('success', 'abnormal', 'timeout', 'dropped')
BC_LOSS, BC_WEIGHT = 'bc/loss', 'bc/weight'
TRAIN_FRONTIER, TRAIN_FINISHED, TRAIN_EARLIEST = 'train/frontier_bin', 'train/finished_episodes', 'train/earliest_bin_success'
EVAL_OVERALL, EVAL_FRONTIER = 'eval/sr_overall', 'eval/frontier_bin'
EXPLOIT_STEPS, SAMPLER_ENTROPY = 'sampler/exploit_steps', 'sampler/entropy'
DIAG = ('kl', 'grad_norm_actor', 'grad_norm_critic', 'grad_clip_scale',           # optimiser
        'skipped_update', 'masked_transitions', 'clamped_returns',               # PPO update guard
        'diverged_worlds', 'max_robot_qd', 'max_object_qd',                      # simulation guard
        'row_capacity')                                                          # MuJoCo-Warp njmax (learning.ppo.capacity)
SECTIONS = ('train', 'train_sr_bin', 'sampler', 'sampler_draws_bin', 'diag', 'bc', 'eval', 'eval_sr_bin', 'eval_sr_family', 'task',
            'Loss', 'Perf', 'Policy', 'Train')


def stage_of(k, stages, groups=GROUPS):
    """Stage name group k starts in: stages split tau into equal parts."""
    return stages[min(len(stages) - 1, k * len(stages) // groups)]


def bin_label(k, stages=None, groups=GROUPS):
    """'07_lift_tilt' (zero-padded group, stage it starts in) or '07' without a stage table."""
    return f'{k:02d}_{stage_of(k, stages, groups)}' if stages else f'{k:02d}'


def outcome_rate(outcome):
    """train/<outcome>_rate for success / abnormal / timeout / dropped."""
    if outcome not in OUTCOMES:
        raise ValueError(f'unknown outcome {outcome!r}, expected one of {OUTCOMES}')
    return f'train/{outcome}_rate'


def train_sr_bin(k, stages=None):
    return f'train_sr_bin/{bin_label(k, stages)}'


def draws_bin(k, stages=None):
    return f'sampler_draws_bin/{bin_label(k, stages)}'


def _rung(r):
    if int(r) < 1:
        raise ValueError(f'recovery rung must be >= 1, got {r!r}')
    return int(r)


def sr_rung(r):
    """train/sr_rung<r>: training SR of recovery rung r over all groups."""
    return f'train/sr_rung{_rung(r)}'


def draws_rung(r):
    """sampler/draws_rung<r>: share of all reset draws that went to recovery rung r."""
    return f'sampler/draws_rung{_rung(r)}'


def diag(name):
    """diag/<name> for one of DIAG."""
    if name not in DIAG:
        raise ValueError(f'unknown diagnostic {name!r}, expected one of {DIAG}')
    return f'diag/{name}'


def eval_sr_bin(k, stages=None, suffix=''):
    """eval_sr_bin<suffix>/<kk>_<stage>; suffix tells apart variants of one evaluation (e.g. '_noise')."""
    return f'eval_sr_bin{suffix}/{bin_label(k, stages)}'


def task(name):
    """task/<name> for a task-specific measure (leading slashes and an Episode/ prefix dropped)."""
    name = name.strip('/')
    name = name[len('Episode/'):] if name.startswith('Episode/') else name
    if not name:
        raise ValueError('empty task metric name')
    return f'task/{name}'


def frontier_bin(sr_by_bin, threshold=FRONTIER_SR):
    """Earliest group k whose SR is >= threshold; groups with no SR (None) are skipped; None when no group qualifies."""
    hits = [k for k, sr in sr_by_bin.items() if sr is not None and sr >= threshold]
    return min(hits) if hits else None


def curve_strata_scalars(line, stages=None):
    """Training scalars for trajectory/bin<k>[/rung<r>] entries in a completed curves record."""
    rows = {}
    for key, row in (line.get('strata') or {}).items():
        if key.startswith('trajectory/bin'):
            group, _, rung = key[len('trajectory/bin'):].partition('/rung')   # recovery rows: .../rung<r>
            rows[int(group), int(rung or 0)] = (row.get('episodes') or 0, row.get('success'), row.get('draws'))
    return strata_scalars(rows, stages)


def strata_scalars(rows, stages=None):
    """{key: value} of the training strata of one iteration.

    rows: {(k, rung): (episodes, success_rate or None, draws or None)}, rung 0 = expert rows, rung r >= 1 = recovery
    rung r. Expert rows give train_sr_bin / sampler_draws_bin per group and train/frontier_bin; every rung >= 1 gives
    one train/sr_rung<r> (episode-weighted) and one sampler/draws_rung<r> (share of all draws); train/finished_episodes
    sums all rows."""
    out, srs, finished, draws_total = {}, {}, 0, 0
    by_rung = {}                                     # r -> [episodes, successes, draws]
    for (k, r), (episodes, success, draws) in sorted(rows.items()):
        episodes = episodes or 0
        finished += episodes
        draws_total += draws or 0
        if r == 0:
            if episodes and success is not None:
                srs[k] = out[train_sr_bin(k, stages)] = success
            if draws is not None:
                out[draws_bin(k, stages)] = draws
        else:
            acc = by_rung.setdefault(r, [0, 0., 0])
            acc[0] += episodes
            acc[1] += episodes * success if episodes and success is not None else 0.
            acc[2] += draws or 0
    for r, (episodes, hits, draws) in by_rung.items():
        if episodes:
            out[sr_rung(r)] = hits / episodes
        if draws_total:
            out[draws_rung(r)] = draws / draws_total
    front = frontier_bin(srs)
    if front is not None:
        out[TRAIN_FRONTIER] = front
    if rows:
        out[TRAIN_FINISHED] = finished
    return out


def sampler_scalars(stats=None):
    """sampler/entropy: draw-distribution entropy / its maximum, from samplers' stats()."""
    out = {}
    if stats and stats.get('entropy_bits') is not None and stats.get('entropy_max_bits'):
        out[SAMPLER_ENTROPY] = stats['entropy_bits'] / stats['entropy_max_bits']
    return out


def eval_sr_family(name, suffix=''):
    """eval_sr_family<suffix>/<family>: evaluation SR of a generated reset family's fixed rows."""
    return f'eval_sr_family{suffix}/{name}'


def eval_scalars(sr_by_bin, overall, stages=None, suffix=''):
    """{key: value} of one evaluation: SR per group, overall SR and the frontier group."""
    out = {eval_sr_bin(k, stages, suffix): sr for k, sr in sr_by_bin.items() if sr is not None}
    if overall is not None:
        out[f'eval/sr_overall{suffix}'] = overall
    front = frontier_bin(sr_by_bin)
    if front is not None:
        out[f'eval/frontier_bin{suffix}'] = front
    return out
