"""Policy session policy `ars.agent-policy.v1` (docs/specs/agent-tiers.md, "Configuration of a policy tier session"): the reference robot and shared control limits of a policy session,
its action space and limits. Read once when the session starts; unknown fields are refused; nothing here names an
asset: each action names a scene robot instance; its actuators, ranges and joint limits come from that robot. A student session
started without one waits for its teacher's (service.AgentTerminalService.start); `draft` is only a starting point.

{"schema": "ars.agent-policy.v1", "robot": "<instance>", "action_space": "eef" | "joint",
 "eef": {"tcp": "default", "frame": "base" | "world" | "tcp", "mode": "delta" | "absolute",
         "max_translation_m": 0.02, "max_rotation_rad": 0.1, "workspace": {"min": [x, y, z], "max": [x, y, z]} | null},
 "joint": {"mode": "absolute" | "delta", "max_delta_rad": 0.05, "speed_fraction": 0.8 | null},
 "gripper": {"actuators": "from-robot" | [names], "range": "from-robot" | [lo, hi]},
 "controller": {"kp": null, "kd": null},
 "wait_steps": 0,
 "cameras": [],
 "lidars": []}

ars_act never advances the simulation: `wait_steps` > 0 makes it wait, while physics runs, until that
many control steps have passed before it reads the robot back; while paused it returns at once."""
import json
from pathlib import Path

from ars.base.contracts.agent.policy import CAPS, DEFAULTS, SCHEMA, WAIT_LIMIT, check  # noqa: F401 (re-exported)

SIZE_LIMIT = 64 * 1024


def load(path):
    """Read and check a policy file (an absolute path to a JSON file of at most SIZE_LIMIT bytes)."""
    file = Path(str(path))
    if not file.is_absolute() or not file.is_file():
        raise ValueError('policy must be an existing absolute path to a JSON file')
    if file.stat().st_size > SIZE_LIMIT:
        raise ValueError(f'policy file is larger than {SIZE_LIMIT} bytes')
    try:
        value = json.loads(file.read_text(encoding='utf-8'))
    except ValueError as exc:
        raise ValueError(f'policy file is not valid JSON: {exc}') from None
    return check(value)


# Shipped starting points (one per action space); their robot is a placeholder the user or a draft replaces.
TEMPLATES = Path(__file__).with_name('templates')
PLACEHOLDER = '<robot instance>'
ACTION_SPACES = ('eef', 'joint')


def summary(policy):
    """One line of a policy's effective limits (the notice a student gets when its teacher sets or changes it)."""
    if policy['action_space'] == 'eef':
        eef = policy['eef']
        space = (f"eef {eef['mode']} ({eef['frame']} frame): each step at most {eef['max_translation_m']:g} m / {eef['max_rotation_rad']:g} rad"
                 + (f", workspace {eef['workspace']['min']}–{eef['workspace']['max']}" if eef['workspace'] else ''))
    else:
        space = f"joint {policy['joint']['mode']}: each step at most, per arm actuator, {policy['joint']['max_delta_rad']:g} rad"
    return f"robot {policy['robot']}, {space}, wait_steps {policy['wait_steps']}"


def template(action_space='eef'):
    """The shipped template of one action space (robot = PLACEHOLDER), as written in the package."""
    if action_space not in ACTION_SPACES:
        raise ValueError("action space must be 'eef' or 'joint'")
    return json.loads((TEMPLATES / f'policy-{action_space}.json').read_text(encoding='utf-8'))


def draft(robots, robot=None, action_space='eef'):
    """A checked starting policy for a scene whose robot instances are `robots`: the template of `action_space` (the
    DEFAULTS limits) bound to `robot`, or to the scene's only robot. It is a draft for whoever writes the policy (the
    `ars agent policy init` CLI, the teacher); a session never applies it by itself."""
    names = sorted(set(robots))
    if robot is None:
        if len(names) != 1:
            raise ValueError(f'the scene has {len(names)} robots {names}; name one (--robot) or give a policy file path')
        robot = names[0]
    elif robot not in names:
        raise ValueError(f'robot {robot!r} is not a robot of this scene; robots: {names}')
    return check({**template(action_space), 'robot': robot})


def scene_robots(path):
    """Robot instance names of a scene file, read through the project loader (no physics import)."""
    from ars.base.project.loading import load_project
    config, _ = load_project(Path(path))
    return [r.name for r in (*config.model_robots, *config.robots)]


def init_file(out, scene=None, robot=None, action_space='eef'):
    """`ars agent policy init`: write a checked policy file (never over an existing one) and read it back."""
    if scene is None and robot is None:
        raise ValueError('give --scene (its only robot, or --robot among its robots) or --robot')
    policy = draft(scene_robots(scene) if scene is not None else [robot], robot, action_space)
    file = Path(out).resolve()
    if file.exists():
        raise ValueError(f'{file} exists; choose another --out')
    file.write_text(json.dumps(policy, indent=2) + '\n', encoding='utf-8')
    return {'status': 'PASS', 'path': str(file), 'policy': load(file)}
