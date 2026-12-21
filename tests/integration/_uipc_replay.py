"""Checkpoint replay checks for scenes with libuipc cloth (cloth_uipc).

How far replays drift depends on the solve: a driven proxy tracking a moving body (the latte pitcher) dominates the
linear solve's residual, and with a relative tolerance of 1e-4 the bag's replays drifted 3e-4..4.4e-2 m in 30 steps;
the TIGHT preset now uses 1e-6, which keeps them at 2e-6..1e-5 m, the level before the pitcher was mirrored. The bag
test also bounds that 30-step drift (REPLAY_HORIZON_MAX_M) so a loosened solve shows up.

So a checkpoint test checks (1) restore exactness, strictly, and (2) the first control step after restore against
the libuipc replay noise of that same state: the median distance of the restored replays from the straight run must
stay within REPLAY_K times the median distance between the replays (at least REPLAY_FLOOR_M). The noise comes from
replays of the same checkpoint, not from fresh runs: fresh runs have compounded the noise for the whole run before the
checkpoint (cm), which would make the bound vacuous. A restore that loses state moves every replay the same way, so the
replays then agree with each other and not with the straight run."""
import numpy as np

REPLAYS = 5            # restored replays of the first control step after the checkpoint
REPLAY_K = 3.0         # 18 measured checkpoints (14 towel, 4 bag): error/noise 0.02-4.7, at most 0.97 where the error
                       # is above the floor; the bound was 3.1x-1e7x the error
REPLAY_FLOOR_M = 1e-4  # metres: libuipc float noise of one step stays below it (towel errors 1e-11..7e-5 m)
REPLAY_HORIZON_MAX_M = 2e-4
                             # reached 2e-6..5.5e-5 in 12 replays, the current solver 2e-6..1e-5; with the linear solve
                             # left inexact by a moving proxy (cloth.TOLERANCES) it was 3e-4..4.4e-2


def uipc_state(execution, cloth):
    """The state a restore must reproduce bit for bit: libuipc cloth vertices and velocities, rigid bodies."""
    return dict(positions=cloth.positions.copy(), velocities=cloth.velocities.copy(),
                body_q=execution.state_0.body_q.numpy().copy(), body_qd=execution.state_0.body_qd.numpy().copy())


def restore_differences(execution, cloth, captured):
    """Names of the captured arrays the current state does not equal bit for bit."""
    now = uipc_state(execution, cloth)
    return [name for name, value in captured.items() if not np.array_equal(now[name], value)]


def checkpoint_differences(actual, expected):
    """Names of the fields of two checkpoints that differ (step and identity included)."""
    names = [f.name for f in actual.fields]
    if names != [f.name for f in expected.fields]:
        return ['field names']
    return ([] if actual.step == expected.step else ['step']) + ([] if actual.identity == expected.identity else ['identity']) \
        + [a.name for a, b in zip(actual.fields, expected.fields) if a != b]


def replay_spread(straight, replays):
    """(median max-abs distance of the replays from the straight run, median max-abs distance between replays)."""
    error = float(np.median([np.abs(r - straight).max() for r in replays]))
    noise = float(np.median([np.abs(a - b).max() for i, a in enumerate(replays) for b in replays[i + 1:]]))
    return error, noise


def replay_bound(noise):
    return REPLAY_K * max(noise, REPLAY_FLOOR_M)
