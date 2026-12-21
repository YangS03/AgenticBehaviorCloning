"""Panda wipes the panel, seat and back with a free sponge."""
from pathlib import Path
import math

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.base.project.loading import load_project
from ars.world.robots.tcp import TcpSolver, pose
from ars.world.scene.compiler import compile_scene


def wipe(execution, panel_only=False, samples=None):
    ik = TcpSolver(execution, "arm")
    home = pose(execution, ik.description)
    grip = ik.description["channels"]["gripper"]["actuators"][0]
    # Grip 8 mm above the middle: the sponge creeps up in the fingers over the strokes, and the fingertips must stay
    # clear of the seat.
    lifted = [home[0], home[1], home[2] + .008]
    execution.robots.set_actuator_controls("arm", ik.solve([*lifted, *home[3:]])["inputs"])
    execution.step(30)
    execution.robots.set_actuator_controls("arm", {grip: 100.})
    execution.step(150)  # each finger closes at 40 mm/s (the default 80 % of the Franka Hand speed): 0.45 s to the sponge
    previous = lifted

    def drive(position):
        inputs = ik.solve([*position, *home[3:]])["inputs"]
        execution.robots.set_actuator_controls("arm", inputs)
        execution.step(3)
        if samples is not None and execution.step_count % 12 == 0:
            samples.append(execution.snapshot())

    press_offset = 0.

    def move(x, y, z, *, press=None):
        nonlocal previous, press_offset
        target = (x, y, z)
        steps = max(5, math.ceil(math.dist(previous, target) / .003))
        for i in range(1, steps + 1):
            position = [a + (b-a)*i/steps for a, b in zip(previous, target)]
            if press:
                with execution.read_state() as state:
                    contacts = read_contact_forces(execution, state)["contacts"]
                load = sum(c["force_normal_N"] for c in contacts
                           if {s["shape"].split("/")[-1] for s in c["shapes"]} == {press, "foam"})
                # Track 2 N as the free sponge shifts in the grasp.
                press_offset = np.clip(press_offset + np.clip((load - 2.) * .0003, -.0006, .0006), -.05, .025)
                position[2] += press_offset
            drive(position)
        previous = target

    move(.5545, 0, .55)
    move(.5545, 0, .520)
    lanes_mm = [*range(465, 634, 12), *range(623, 478, -16), 467]
    # Strokes turn at the panel's y edges, so the bands there meet only the pad's leading edge. Each panel band
    # gets one finishing pass along x that runs the pad's y edge over it.
    for surface, lanes, start, end, edges in (("panel", lanes_mm[:17], -.117, .048, (-.072, -.012)),
                                              ("seat", lanes_mm, .013, .178, ())):
        for i, mm in enumerate(lanes):
            a, b = (end, start) if i % 2 else (start, end)
            move(mm / 1000, a, .528, press=surface)
            move(mm / 1000, b, .528, press=surface)
        for y in edges:
            move(.47, y, .528, press=surface)
            move(.63, y, .528, press=surface)
        if panel_only:
            return

    execution.robots.set_actuator_controls("arm", {grip: 80.})
    move(.51, .10, .55)
    move(.484, .169, .543)
    pad = next(i for i, name in enumerate(execution.model.body_label) if name.endswith("/pad"))
    y = .169
    # Regulate normal force on the back while tracking the height of the free pad.
    heights = [.529, .534, .539, .544, .525, .521, .533, .539]
    for i in range(12):
        a, b = (.62, .483) if i % 2 else (.483, .62)
        for x in np.linspace(a, b, 90):
            with execution.read_state() as state:
                contacts = read_contact_forces(execution, state)["contacts"]
                pad_z = state.body_q.numpy()[pad, 2]
            load = sum(c["force_normal_N"] for c in contacts
                       if {s["shape"].split("/")[-1] for s in c["shapes"]} == {"back", "foam"})
            y = np.clip(y + np.clip((3. - load) * .00022, -.001, .00045), .165, .210)
            offset = pose(execution, ik.description)[2] - pad_z
            z = heights[i % len(heights)] + np.clip(offset, -.03, .035)
            drive((x, y, z))
    previous = (x, y, z)
    move(.50, .12, .58)
    if samples is not None:
        samples.append(execution.snapshot())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--samples", type=Path, help="write a recording for ars video")
    args = parser.parse_args()
    config, _ = load_project(Path(__file__).with_name("scene.json"))
    execution = compile_scene(config, device="cpu",use_cuda_graph=False,cache=Path(args.cache))
    try:
        samples = [execution.snapshot()] if args.samples else None
        wipe(execution,samples=samples)
        if samples is not None:
            from ars.base.records.samples import write_samples
            write_samples(args.samples,samples)
        print(effect(execution, 'wiping').read())
    finally:
        execution.close()
