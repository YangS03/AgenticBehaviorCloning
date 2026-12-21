"""Stop rule for an SGS RL run: watch the evaluator's results and SIGTERM the trainer once the policy is good enough.

    python stoprule.py <run_dir> --pid <trainer pid> [--tau-max 0.1] [--sr 0.95]
        [--max-mean-time-s 5.0] [--from-iteration N] [--poll-s 60]

Every new <run_dir>/eval/model_<it>.json (deterministic eval, python -m ars.app.learning.ppo.evaluate) is checked: the
success rate over the eval points with trajectory time tau <= --tau-max (real starts; with the default eval points
0.025 and 0.075, the former bins 0-1) must reach --sr; with --max-mean-time-s the mean time to success over those
points must also be below it. Evals before --from-iteration are only logged. When the rule holds the trainer gets
SIGTERM (rsl_rl keeps the last saved checkpoint; a watching evaluator then evaluates the final one and exits) and this
script exits. The PID's command line must be an `ars train` or resume_train.py process, otherwise nothing is sent. Log
lines go to stdout.

Checkpoint selection (no stopping): python stoprule.py <run_dir> --select [--noise 0.5std] [--tau-max 0.1]
ranks every model_<it>-noise<tag>.json (evaluator --action-noise) by its success over --tau-max (ties: overall success,
then the later iteration), prints the ranking and writes <run_dir>/eval/selected-noise<tag>.json. Success is
higher-is-better; nothing is thresholded.
"""
import argparse
import json
import os
import signal
import time
from pathlib import Path


def verdict(doc, tau_max, sr, max_mean_time_s=None):
    """(met, summary) for one eval document."""
    rows = [r for r in doc['by_bin'].values() if r.get('tau', 2.) <= tau_max]   # family rows have no tau
    if not rows:
        raise SystemExit(f'eval {doc["iteration"]}: no eval point at tau <= {tau_max}')
    real = sum(r['success'] * r['n'] for r in rows) / sum(r['n'] for r in rows)
    summary = dict(iteration=doc['iteration'], real_start_sr=real, all=doc['success_overall'])
    met = real >= sr
    if max_mean_time_s is not None:
        wins = [(r['mean_success_s'], r['success'] * r['n']) for r in rows if r['mean_success_s'] is not None]
        t = sum(a * n for a, n in wins) / sum(n for _, n in wins) if wins else None
        summary['real_start_mean_success_s'] = t
        met = met and t is not None and t < max_mean_time_s
    return met, summary


def select(run, tau_max, noise):
    """Checkpoints ranked by noisy-eval success at tau <= ``tau_max``: [(summary)], best first."""
    suffix = f'-noise{noise}'
    ranked = []
    for path in (Path(run) / 'eval').glob(f'model_*{suffix}.json'):
        head = path.stem[len('model_'):-len(suffix)]
        if not head.isdigit():
            continue
        _, summary = verdict(json.loads(path.read_text()), tau_max, 1.)
        ranked.append(dict(summary, model=json.loads(path.read_text())['model'], eval=str(path)))
    ranked.sort(key=lambda r: (r['real_start_sr'], r['all'], r['iteration']), reverse=True)
    return ranked


def is_trainer(pid):
    cmdline = Path(f'/proc/{pid}/cmdline')
    cmd = cmdline.read_bytes().replace(b'\0', b' ').decode() if cmdline.exists() else ''
    return (' -m ars train ' in cmd or 'resume_train.py' in cmd), cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--pid', type=int, default=None)
    ap.add_argument('--select', action='store_true', help='rank checkpoints by noisy-eval success; no stopping')
    ap.add_argument('--noise', default='0.5std', help='with --select: the evaluator noise tag (SIGMA + ref)')
    ap.add_argument('--tau-max', type=float, default=.1)
    ap.add_argument('--sr', type=float, default=.95)
    ap.add_argument('--max-mean-time-s', type=float, default=None)
    ap.add_argument('--from-iteration', type=int, default=0)
    ap.add_argument('--poll-s', type=float, default=60.)
    args = ap.parse_args()
    if args.select:
        ranked = select(args.run, args.tau_max, args.noise)
        if not ranked:
            raise SystemExit(f'no model_<it>-noise{args.noise}.json under {args.run / "eval"}')
        for r in ranked:
            print(json.dumps(r))
        (args.run / 'eval' / f'selected-noise{args.noise}.json').write_text(json.dumps(dict(best=ranked[0], ranking=ranked), indent=1))
        return
    if args.pid is None:
        raise SystemExit('--pid is required (or --select)')
    say = lambda msg: print(time.strftime('%Y-%m-%dT%H:%M:%SZ ', time.gmtime()) + msg, flush=True)
    say(f'stop rule pid {os.getpid()} on {args.run}: {vars(args)}')
    done = set()
    while True:
        files = sorted((int(p.stem[len('model_'):]), p) for p in (args.run / 'eval').glob('model_*.json')
                       if p.stem[len('model_'):].isdigit())
        for it, path in files:
            if it in done:
                continue
            try:
                doc = json.loads(path.read_text())
            except ValueError:
                break  # still being written
            done.add(it)
            met, summary = verdict(doc, args.tau_max, args.sr, args.max_mean_time_s)
            say(json.dumps(summary))
            if met and it >= args.from_iteration:
                ok, cmd = is_trainer(args.pid)
                if ok:
                    os.kill(args.pid, signal.SIGTERM)
                    say(f'STOP RULE met at it {it}: SIGTERM {args.pid}')
                else:
                    say(f'STOP RULE met at it {it}; pid {args.pid} is not a trainer, nothing sent: {cmd[:160]}')
                return
        if not Path(f'/proc/{args.pid}').exists():
            say(f'trainer {args.pid} gone -> exit')
            return
        time.sleep(args.poll_s)


if __name__ == '__main__':
    main()
