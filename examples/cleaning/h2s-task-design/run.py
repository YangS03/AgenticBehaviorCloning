"""A human2sim task card on the desk-wipe case: a Panda wipes a stain beside two bottles it must leave standing.

The card (card.json) poses the task; `card.goals` turns it into one done_when per scored step, each joined with
`always` of the keep condition (a bottle that tips over and is set back up fails). The scripted wipe stands in for the
trial; the script prints when each step is first met and whether it holds at the end over all samples, the way TSK-01
reads a trial.
"""
import argparse
import json
import math
from pathlib import Path

from ars.agent_workflows_verified.flows.human2sim.checks import card as task_card
from ars.agent_workflows_verified.rubric.loader import Rubric
from ars.base.tasks.goals import GoalEvaluator, goal_moments
from ars.base.project.loading import load_project
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.world.robots.tcp import TcpSolver, pose
from ars.world.scene.compiler import compile_scene
from ars.base.tasks.definition import Goal

HERE = Path(__file__).parent


def wipe(execution, samples):
    """Grip the sponge, lift it, wipe the stain in lanes and lift it clear (the panda-wipe panel pass)."""
    ik = TcpSolver(execution, "arm")
    home = pose(execution, ik.description)
    grip = ik.description["channels"]["gripper"]["actuators"][0]
    execution.robots.set_actuator_controls("arm", {grip: 100.})
    execution.step(150)  # each finger closes at 40 mm/s (the default 80 % of the Franka Hand speed): 0.45 s to the sponge
    previous, press_offset = home[:3], 0.

    def move(x, y, z, *, press=False):
        nonlocal previous, press_offset
        steps = max(5, math.ceil(math.dist(previous, (x, y, z)) / .003))
        for i in range(1, steps + 1):
            target = [a + (b - a) * i / steps for a, b in zip(previous, (x, y, z))]
            if press:  # hold 2 N on the table: at a fixed height the sponge barely touches it
                with execution.read_state() as state:
                    contacts = read_contact_forces(execution, state)["contacts"]
                load = sum(c["force_normal_N"] for c in contacts
                           if {s["shape"].split("/")[-1] for s in c["shapes"]} == {"table", "foam"})
                press_offset = min(max(press_offset + min(max((load - 2.) * .0003, -.0006), .0006), -.05), .025)
                target[2] += press_offset
            execution.robots.set_actuator_controls("arm", ik.solve([*target, *home[3:]])["inputs"])
            execution.step(3)
            if execution.step_count % 12 == 0:
                samples.append(execution.snapshot())
        previous = (x, y, z)

    move(.5545, 0, .57)
    move(.5545, 0, .520)
    for i, mm in enumerate(range(465, 634, 12)):
        a, b = (.048, -.117) if i % 2 else (-.117, .048)
        move(mm / 1000, a, .520, press=True)
        move(mm / 1000, b, .520, press=True)
    move(.55, -.03, .58)
    samples.append(execution.snapshot())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--samples", type=Path, help="write the recording for ars video")
    args = parser.parse_args()
    card = json.loads((HERE / "card.json").read_text(encoding="utf-8"))
    scene = json.loads((HERE / "scene.json").read_text(encoding="utf-8"))
    print("HUM-14 problems:", task_card.form_problems(card, Rubric().thresholds["HUM-14"], scene) or "none")
    goals = task_card.goals(card)
    config, _ = load_project(HERE / "scene.json")
    execution = compile_scene(config, device="cpu", use_cuda_graph=False, cache=Path(args.cache))
    try:
        samples = [execution.snapshot()]
        wipe(execution, samples)
    finally:
        execution.close()
    moments = goal_moments([dict(name=step, goal=goal) for step, goal in goals.items()], samples)
    for row in moments:
        first = "never" if row["sample"] is None else "%.1f s" % samples[row["sample"]]["time_s"]
        evaluator = GoalEvaluator(Goal.parse(goals[row["name"]]))  # over every sample: `always` keeps hold throughout
        end = [evaluator(sample).success for sample in samples][-1]
        print(f"step {row['name']}: first met at {first}, holds at the end: {end}")
    met = [row["sample"] for row in moments]
    print("TSK-01 order:", None not in met and met == sorted(met) and end)
    if args.samples:
        from ars.base.records.samples import write_samples
        write_samples(args.samples, samples)


if __name__ == "__main__":
    main()
