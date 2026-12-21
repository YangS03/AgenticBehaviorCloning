"""The `python` Goal leaf: an evident success condition the built-in leaves cannot express, written as a small pure
function over the evaluated sample.

    {"kind": "python", "statement": "<one sentence: the condition, in plain words>",
     "obvious": "<one sentence: why it is evidently right>",
     "source": "def check(s):\\n    return body_point(s, 'spoon', [0.08, 0, 0])[2] > body_pose(s, 'dish')[2]"}

check(s) returns a bool, or (bool, {name: number}) whose numbers the verdict records as `<label>.<name>`. It reads the
same sample the other leaves read (body_names/body_q, joint_q, particle_q/particle_spans/particle_sets, object_states,
pieces, contact_pairs when the trial adds them) through `s` and the helpers below, and may use `math`.

The source is checked when the Goal is parsed (validate) and judged on the host, so trial, replay and CPU/CUDA runs agree:
- No imports, no item or attribute assignment, no mutating methods, no names or attributes starting with '_', no while loops, no global/nonlocal, no class definitions, no
  calls but the allowed builtins, the helpers, `math.<function>` and methods of values; no large integer literals or
  repeated-sequence constants. open, eval, exec, getattr, random, time and every other name are simply not defined.
- Each call runs under a budget of STEP_BUDGET traced lines and CALL_SECONDS of wall time; the first call is run twice and
  must give the same answer (nondeterminism is rejected). An error inside check fails the trial with a message naming it.
- Stateless: anything that must remember (latched, held, scoped) goes into once / always / hold_for / during around it.
Cost: a traced Python call per evaluated sample (tens of microseconds for a few-line check).
"""
from ars.base.contracts.agent.goal_source import SAFE_BUILTINS, validate
import math
import sys
import time

STEP_BUDGET = 20000
CALL_SECONDS = 0.05


def _helpers():
    from ars.base.tasks.measures import body_points, _frame, _local
    from ars.base.tasks.particle_goals import particle_points
    from ars.base.contracts.scene.rules import resolve

    def body_pose(s, name):
        """[x, y, z, qx, qy, qz, qw] of a body ('<instance>/<link>' or a scene body)."""
        return [float(v) for v in s['body_q'][resolve(s['body_names'], name)]]

    def body_point(s, name, local):
        """World position of a body-local point."""
        return body_points(s, name, [local])[0]

    def in_frame(s, frame, point):
        """A world point in the coordinates of frame ('world' or a body)."""
        origin, basis = _frame(s, frame)
        return _local([point], origin, basis)[0]

    def particles(s, name):
        """World positions of a particle entity or set ('jar_beans', 'cloth/corner')."""
        return [[float(v) for v in p[:3]] for p in particle_points(s, name)]

    return dict(body_pose=body_pose, body_point=body_point, in_frame=in_frame, particles=particles)


_COMPILED = {}


def _function(source):
    if source not in _COMPILED:
        namespace = dict(_helpers(), math=math, __builtins__=dict(SAFE_BUILTINS))
        exec(validate(source), namespace)  # noqa: S102 - validated source: one pure function, restricted builtins
        _COMPILED[source] = [namespace['check'], False]
    return _COMPILED[source]


def _run(check, sample):
    steps = [0]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename == '<python goal>':
            steps[0] += 1
            if steps[0] > STEP_BUDGET:raise TimeoutError(f'python goal: check ran more than {STEP_BUDGET} steps')
        return tracer
    previous = sys.gettrace();sys.settrace(tracer);start = time.perf_counter()
    try:result = check(sample)
    finally:sys.settrace(previous)
    if time.perf_counter()-start > CALL_SECONDS:raise TimeoutError(f'python goal: check took longer than {CALL_SECONDS} s')
    success, extra = result if isinstance(result, tuple) and len(result) == 2 else (result, {})
    if not isinstance(success, bool) or not isinstance(extra, dict) or not all(
            isinstance(k, str) and type(v) in (bool, int, float) for k, v in extra.items()):
        raise ValueError('python goal: check must return a bool or (bool, {name: number})')
    return success, dict(extra)


def python_check(goal, sample):
    """(success, metrics) of a python leaf on one sample; the first sample is judged twice and must agree."""
    entry = _function(goal.source)
    try:
        result = _run(entry[0], sample)
        if not entry[1]:
            if _run(entry[0], sample) != result:raise ValueError('python goal: check is not deterministic (two calls on one sample differ)')
            entry[1] = True
    except (TimeoutError, ValueError):raise
    except Exception as exc:  # noqa: BLE001 - the author's check failed: name it
        raise ValueError(f'python goal ({goal.statement}): check raised {type(exc).__name__}: {exc}') from None
    return result
