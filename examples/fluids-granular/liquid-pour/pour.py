"""Drive a rim-hinged cup through its normal actuator input."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import warp as wp

from ars.base.records.samples import SampleColumns, write_columns
from ars.base.tasks.definition import load_task
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

TASK = Path(__file__).with_name('task.json')
SCENE = TASK.with_name('scene.json')


def pour(execution, samples=None, goal=None):
    """Tilt the cup over 0.5-2.5 s and hold to 4 s. With a Goal, evaluate it on every frame's snapshot and return
    (mean ms per frame, first time it held or None, final Verdict); otherwise the mean ms per frame."""
    ms, evaluate, first, verdict = [], goal and GoalEvaluator(goal), None, None
    for i in range(240):
        execution.robots.set_actuator_controls('rig',{'tilt':1.95*min(1.,max(0.,(i/60-.5)/2))})
        start = perf_counter()
        execution.step()
        wp.synchronize_device(execution.model.device)
        ms.append(1000*(perf_counter()-start))
        if samples is not None and i % 2 == 1:
            samples.append(execution.snapshot())
        if evaluate:
            snap = execution.snapshot()
            verdict = evaluate(snap)
            if verdict.success and first is None:
                first = snap['time_s']
    return (mean(ms[10:]),first,verdict) if goal else mean(ms[10:])


def report(snap, total_ml=120.):
    """Measured volumes (mL) and the fraction of the poured water that reached the receiver."""
    regions = snap['particle_regions']['water']
    volumes = regions['volumes_ml']
    return dict(particles=regions['active'],volumes_ml=volumes,fractions=regions['fractions'],
                transferred_fraction=volumes['rig/receiver']/total_ml,receiver_level_m=regions['levels']['rig/receiver'],
                pass_through=snap['run_health']['particle_pass_through'],nonfinite=snap['run_health']['nonfinite'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',required=True,type=Path)
    parser.add_argument('--samples',required=True,type=Path)
    args = parser.parse_args()
    task = load_task(TASK)
    e = compile_scene(task.scene,device='cuda:0',use_cuda_graph=True,cache=args.cache)
    try:
        if not e.captured:
            raise RuntimeError(e.capture_error)
        samples = SampleColumns()
        samples.append(e.snapshot())
        ms,first,verdict = pour(e,samples,task.goal)
        args.samples.parent.mkdir(parents=True,exist_ok=True)
        write_columns(args.samples,samples)
        row = report(e.snapshot())
        # Flat level the received volume would have over the 10 cm x 10 cm receiver floor.
        flat = row['volumes_ml']['rig/receiver']*1e-6/.01
        print(json.dumps(dict(**e.particle_report,**row,receiver_level_percent=100*row['receiver_level_m']/flat if flat else 0.,
                              goal_success=verdict.success,goal_first_s=first,mean_ms_per_frame=ms)))
    finally:
        e.close()


if __name__ == '__main__':
    main()
