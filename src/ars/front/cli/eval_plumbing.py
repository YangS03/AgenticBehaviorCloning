"""Exercise policy dispatch and environment lifetime without a model."""
import asyncio
import io
import json
from dataclasses import replace

import aiohttp
from PIL import Image

from .eval_branch import probe_branch
from .eval_results import SETUP_OK
from ars.env import EnvConfig, open_env
from ars.front.agent_terminal.session.headless import attach_mcp


async def rpc(client, endpoint, method, params):
    async with client.post(endpoint.url, json=dict(jsonrpc="2.0", id=1, method=method, params=params)) as response:
        response.raise_for_status()
        message = await response.json()
    if "error" in message:
        raise ValueError(message["error"]["message"])
    result = message["result"]
    if result.get("isError"):
        raise ValueError(result["content"][0]["text"])
    return result


def hold(env, spec):
    """One control tick in which every arm of the task's policy keeps its place."""
    policy, still = env.task.policy or {}, dict(delta_position=[0, 0, 0])
    who = {arm: still for arm in policy["arms"]} if "arms" in policy else dict(robot=policy.get("robot", spec["robots"][0]), **still)
    return dict(duration_s=1/env.task.scene.control_hz, **who)


async def noop(env, spec):
    async with attach_mcp(env) as endpoint:
        async with aiohttp.ClientSession(headers={"Authorization": "Bearer " + endpoint.token}) as client:
            catalogue = await rpc(client, endpoint, "tools/list", {})
            if "ars_act_for" not in {tool["name"] for tool in catalogue["tools"]}:
                raise ValueError("policy does not expose ars_act_for")
            await rpc(client, endpoint, "tools/call", dict(name="ars_act_for", arguments=hold(env, spec)))


def plumbing(agent, case, folder, dry, result, begin):
    check = result["plumbing"] = dict(passed=False, completed=[])
    def stage(name, call):
        check["stage"] = name
        value = call()
        check["completed"].append(name)
        return value

    env = stage("open", lambda: open_env(case.source, EnvConfig(device=case.device, use_cuda_graph=False,
                camera_renderer=case.camera_renderer, camera_renderer_default="auto")))
    try:
        _, initial = stage("reset", lambda: env.reset(case.seed))
        begin()
        with probe_branch(env, case.source) as (branch, _, initial):
            spec = stage("spec", branch.spec)
            check["robots"] = spec["robots"]
            def capture():
                images = branch.render(spec["cameras"])
                if set(images) != set(spec["cameras"]):
                    raise ValueError("missing designated camera")
                sizes = {}
                for name, data in images.items():
                    with Image.open(io.BytesIO(data)) as image:
                        image.load()
                        sizes[name] = list(image.size)
                return sizes
            check["cameras"] = stage("render", capture)
            result["camera_renderer"] = branch.camera_use()
            if stage("evaluate", branch.evaluate) != initial:
                raise ValueError("reset and evaluate disagree")
            stage("noop", lambda: asyncio.run(noop(branch, spec)))
            with (folder / "tools.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(dict(sequence=1, tool="ars_act_for", status="ok",
                                          arguments=hold(branch, spec))) + "\n")
            result["tool_calls"] = 1
            ref = stage("checkpoint", branch.checkpoint)
            def after_one_step():
                # Contacts have no reading between a restore and the next control step, so both sides take that step.
                branch.step(dict(name="step", payload=dict(count=1)))
                return branch.evaluate()
            saved = after_one_step()
            def restore():
                branch.restore(ref)
                restored = after_one_step()
                # Values are optional privileged readings. Restore must preserve every goal status.
                def status(view):
                    return replace(view, leaves=[{k: v for k, v in row.items() if k != "value"} for row in view.leaves])
                if status(saved) != status(restored):
                    raise ValueError("evaluation changed across restore")
                check["value_changes"] = [a["label"] for a, b in zip(saved.leaves, restored.leaves)
                                          if a.get("value") != b.get("value")]
                return restored
            restored = stage("restore", restore)
            result.update(leaves=restored.leaves, health=branch.health(), fingerprint=branch.fingerprint)
            check["restored_step"] = restored.step
    finally:
        closed = env.close()
        if closed["status"] != "CLOSED":
            raise RuntimeError("worker close failed")
        check["completed"].append("close")
    check.update(passed=True, stage="complete")
    result["verdict"] = SETUP_OK
