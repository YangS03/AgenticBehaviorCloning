"""Convert sampled ControlStack actuator inputs to one policy action group per tick."""
from ars.base.contracts.world_frame import tcp_pose_in_base
from ars.base.records.samples import read_samples


class RecordingGap(ValueError):
    pass


def join_arms(ticks, arms):
    """The calls of each tick, one per robot, as the one call of a policy with `arms`: every robot moves at once."""
    names = {row["robot"]: arm for arm, row in arms.items()}
    return [[dict(tool="ars_act", arguments={names[call["arguments"]["robot"]]: {k: v for k, v in call["arguments"].items() if k != "robot"}
                                             for call in calls})] for calls in ticks]


def control_ticks(path, limits, mounts):
    samples = read_samples(path, keys=["step", "generation", "model_robots", "tcp_goals"])
    if len(samples) < 2 or samples[0].get("step") != 0:
        raise RecordingGap("missing reset sample or control steps")
    # A fresh accepted TCP request on every tick preserves the pre-servo intent.
    tcp = bool(limits) and all(
        robot in mounts and (goal := row.get("tcp_goals", {}).get(robot, {})).get("pose")
        and goal.get("generation") == row.get("generation") and goal.get("request_id")
        and goal["request_id"] != previous.get("tcp_goals", {}).get(robot, {}).get("request_id")
        for previous, row in zip(samples, samples[1:]) for robot in limits)
    ticks = []
    for step, sample in enumerate(samples[1:], 1):
        if sample.get("step") != step or sample.get("generation") != samples[0].get("generation"):
            raise RecordingGap("control steps are missing or cross a reset")
        rows = {r["instance"]: r.get("inputs") for r in sample.get("model_robots", [])}
        if set(rows) != set(limits) or not rows:
            raise RecordingGap("missing robot control stream")
        previous_inputs = {r["instance"]: r.get("inputs", {}) for r in samples[step-1].get("model_robots", [])}
        calls = []
        for robot, inputs in rows.items():
            spec = limits[robot]
            channels = {**spec["channels"].get("hand", {}), **spec["channels"].get("gripper", {})}
            effectors = {a for c in channels.values() for a in c["actuators"]}
            arm = set(spec["arm_actuators"]) - effectors
            if not inputs or set(inputs) != arm | effectors:
                raise RecordingGap("recorded actuator inputs do not cover the policy actuator set")
            args = dict(robot=robot)
            if tcp:
                pose = tcp_pose_in_base(mounts[robot], sample["tcp_goals"][robot]["pose"])
                args.update(position=pose[:3], quaternion=pose[3:])
            elif arm:
                args["actuators"] = {a: inputs[a] for a in sorted(arm)}
            targets = {name: [inputs[a] for a in c["actuators"]] for name, c in channels.items()
                       if not tcp or any(previous_inputs.get(robot, {}).get(a) != inputs[a] for a in c["actuators"])}
            if targets:
                args["end_effector"] = targets
            calls.append(dict(tool="ars_act", arguments=args))
        ticks.append(calls)
    return ticks, ("eef" if tcp else "joint")
