"""Periodic checkpoint evaluation of a training run, written into the run's own TensorBoard tree.

`watch(run, every, evaluate, parent_pid)` polls <run>/rsl_rl for model_<N>.pt with N % every == 0, runs
`evaluate(model_path, out_json)` (blocking; ars.app.learning.ppo.evaluate) on each of them in ascending order and writes
eval_sr_bin/<kk>[_<stage>], eval/sr_overall, eval/frontier_bin and eval_sr_family/<family> (tb_keys; each tag with the
evaluation mode's suffix, e.g. -noise0.5std) at step N into <out> (default <run>/eval; the JSONs go there too,
model_<N><suffix>.json). No periodic checkpoint is skipped, also when training overtook an evaluation. A checkpoint counts
as evaluated only once its JSON exists: one without a result is not tried again by this watcher, and a later watcher on
the same run tries it again. When training has ended (the parent process is gone, or the trainer wrote
<run>/eval/TRAINING_DONE when it ended) it evaluates the rest and the last checkpoint, then returns. `log_result` writes
the same scalars for a single evaluation (evaluate --once).

Evaluation JSON format (ars.app.learning.ppo.evaluate): {"by_bin": {"bin<k>" | "tau<v>" | "family:<name>": {"success"}},
"success_overall"}.
"""
import json
import os
import re
import time
from pathlib import Path

from ars.app.learning import tb_keys

MODEL = re.compile(r'model_(\d+)\.pt$')
DONE = 'TRAINING_DONE'


def checkpoints(rsl_dir):
    """{iteration: path} of the saved rsl_rl checkpoints."""
    out = {}
    for p in Path(rsl_dir).glob('model_*.pt'):
        m = MODEL.match(p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def scalars(doc, stages=None, suffix=''):
    """Standard eval scalars of one evaluation JSON: per bin<k> group, overall, frontier; tau<v> points as
    eval_sr_bin<suffix>/tau<v>; generated families as eval_sr_family<suffix>/<name>."""
    by_bin = doc.get('by_bin', {})
    srs = {int(k[3:]): v.get('success') for k, v in by_bin.items() if k.startswith('bin')}
    out = tb_keys.eval_scalars(srs, doc.get('success_overall'), stages, suffix)
    out.update({f'eval_sr_bin{suffix}/{k}': v['success'] for k, v in by_bin.items() if k.startswith('tau')})
    out.update({tb_keys.eval_sr_family(k.split(':', 1)[1], suffix): v['success'] for k, v in by_bin.items()
                if k.startswith('family:')})
    return out


def add_scalars(writer, path, it, stages=None, suffix=''):
    """The eval scalars of one evaluation JSON at step it."""
    for key, value in scalars(json.loads(Path(path).read_text()), stages, suffix).items():
        writer.add_scalar(key, value, it)
    writer.flush()


def log_result(path, it, stages=None, suffix=''):
    """TensorBoard scalars of one evaluation JSON at step it, in the JSON's directory."""
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(Path(path).parent))
    add_scalars(writer, path, it, stages, suffix)
    writer.close()


def mark_done(run):
    """Trainer side: tell the watcher that training ended."""
    (Path(run) / 'eval').mkdir(parents=True, exist_ok=True)
    (Path(run) / 'eval' / DONE).write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def watch(run, every, evaluate, parent_pid, *, out=None, stages=None, suffix='', poll_s=30.0, settle_s=10.0):
    from torch.utils.tensorboard import SummaryWriter
    run = Path(run)
    out = Path(out or run / 'eval')
    out.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(out))
    name = re.compile(rf'model_(\d+){re.escape(suffix)}\.json$')
    done = {int(m.group(1)) for p in out.glob('model_*.json') if (m := name.match(p.name))}
    tried = set()   # evaluated by this watcher, with or without a result

    def run_one(it, path):
        target = out / f'model_{it}{suffix}.json'
        tried.add(it)
        evaluate(path, target)
        if not target.exists():
            print(f'[eval_watch] no result for iteration {it}', flush=True)
            return
        done.add(it)
        add_scalars(writer, target, it, stages, suffix)

    try:
        while True:
            parent_alive = _alive(parent_pid) and not (run / 'eval' / DONE).exists()
            ckpts = checkpoints(run / 'rsl_rl')
            now = time.time()
            ready = {it: p for it, p in ckpts.items()                # a finished trainer wrote its files completely
                     if it not in done and it not in tried and (not parent_alive or now - p.stat().st_mtime > settle_s)}
            periodic = sorted(it for it in ready if it % every == 0)
            if periodic:
                run_one(periodic[0], ready[periodic[0]])
            elif not parent_alive:
                if ckpts and max(ckpts) in ready:               # the trainer's final checkpoint
                    run_one(max(ckpts), ready[max(ckpts)])
                return
            else:
                time.sleep(poll_s)
    finally:
        writer.close()
