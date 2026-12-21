"""`ars control-probe <task.json> <samples> <out.json> --kinds rerun,resume,<derived>...`: the probe rollouts of a
recorded episode's applied control stream (app.evaluation.control_probes) written as one JSON record. The rubric
checkers run it in a subprocess (agent_workflows_verified checks: EFF-07/08, RBS-03/04); stdout ends with one JSON
line {status, record}."""
import argparse
import json
import os
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ars control-probe')
    parser.add_argument('task', type=Path)
    parser.add_argument('samples', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--kinds', required=True, help='comma list: rerun, resume and control_probes.DERIVED names')
    parser.add_argument('--device')
    parser.add_argument('--reruns', type=int, default=2)
    parser.add_argument('--resume-steps', type=int, default=100)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--cache-root', type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    from ars.app.evaluation.control_probes import DERIVED, probe
    from ars.app.evaluation.env import EnvConfig
    kinds = [k for k in args.kinds.split(',') if k]
    unknown = [k for k in kinds if k not in ('rerun', 'resume', *DERIVED)]
    if unknown:
        parser.error(f'unknown kinds {unknown}')
    # The TaskEnv run context (RunContext.create) reads these roots.
    if args.output_root:
        os.environ['ARS_DATA_ROOT'] = str(args.output_root)
    if args.cache_root:
        os.environ['ARS_CACHE_ROOT'] = str(args.cache_root)
    record = probe(args.task, args.samples, kinds, config=EnvConfig(device=args.device), work=args.out.parent / 'streams',
                   reruns=args.reruns, resume_steps=args.resume_steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1), encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE', record=str(args.out))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
