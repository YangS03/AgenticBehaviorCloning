"""Strict task IR and explicit, content-checked scene loading."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
import hashlib
from pathlib import Path
from ars.base.contracts.episode import episode_defaults
from ars.base.contracts.scene.goal import (COMBINATOR_KINDS, CUTTABLE_ROOT_KINDS, EXTRA_FIELDS, GOAL_FIELD_TAGS,
                                         GOAL_KINDS, GOAL_REFERENCE_FORMS, MEASURE_KINDS, REGION_FIELDS,
                                         REGION_KINDS, SHEET_KINDS, SURFACE_PATTERN_METRICS, UNINDEXED_KINDS,
                                         Goal, GoalReferenceError, TaskError, liquid_containers, object_state_names,
                                         stitch_threads, surface_canvas_names, surface_fluid_names)
from ars.base.contracts.validate import identifier, number, object_fields, reject_graph, read_json
from ars.base.project.loading import load_project


TASK_FIELD_TAGS = {"*": "structure", "text": "meta", "instructions": "meta", "goal": "world", "start_state": "world",
                   "plan_id": "world", "policy": "meta", "roles": "structure", "budgets": "meta"}


@contextmanager
def _authored():
    try:
        yield
    except TaskError:
        raise
    except ValueError as exc:
        raise TaskError(str(exc)) from exc


@dataclass(frozen=True)
class Budgets:
    """Default limits for one task episode."""
    sim_steps: int = field(default_factory=lambda: episode_defaults()['sim_steps'])
    wall_s: float = field(default_factory=lambda: episode_defaults()['wall_s'])
    tokens: int = field(default_factory=lambda: episode_defaults()['tokens'])
    teacher_messages: int = field(default_factory=lambda: episode_defaults()['teacher_messages'])
    teacher_characters: int = field(default_factory=lambda: episode_defaults()['teacher_characters'])
    policy_writes: int = field(default_factory=lambda: episode_defaults()['policy_writes'])
    turns: int = field(default_factory=lambda: episode_defaults()['turns'])

    def __post_init__(self):
        for f in fields(self):
            value=getattr(self,f.name)
            number(value,f.name,positive=True)
            if f.name!="wall_s" and type(value) is not int:raise ValueError("integer budget required")

    @classmethod
    def parse(cls, raw):
        object_fields(raw,{f.name for f in fields(cls)},"budgets")
        return cls(**raw)

    def exhausted(self, usage):
        for f in fields(self):
            used=usage.get(f.name,{} if f.name in {"tokens","turns"} else 0)
            if f.name in {"tokens","turns"}:
                if any(v>=getattr(self,f.name) for v in used.values()):return f.name
            elif used>=getattr(self,f.name):return f.name
        return ""


@dataclass(frozen=True)
class Role:
    role: str
    tier: int
    policy_sha: str | None = None

    @classmethod
    def parse(cls, raw):
        object_fields(raw,{"role","tier","policy_sha"},"role")
        identifier(raw.get("role"))
        if type(raw.get("tier")) is not int or raw['tier'] not in (1,2,3):raise ValueError("invalid role tier")
        policy=raw.get("policy_sha")
        if policy is not None:_digest(policy,"policy_sha")
        return cls(raw['role'],raw['tier'],policy)


def _digest(value, name):
    if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):raise ValueError(f"invalid {name}")
    return value


@dataclass(frozen=True)
class Task:
    name: str
    scene: object
    goal: Goal
    max_steps: int
    terminate_on_success: bool
    seed: int
    instructions: tuple[str,...]
    task_sha256: str
    scene_file_sha256: str

    schema: str = "ars.task.v1"
    text: str = ""
    plan_id: str | None = None
    scene_file_id: str | None = None
    roles: tuple[Role,...] = ()
    budgets: Budgets | None = None
    scene_path: str = ""
    policy: dict | None = None  # who the evaluated agent controls: fields of ars.agent-policy.v1 (None: the first robot)
    start_state: dict | None = None  # base.contracts.scene.start_state (checked, normalised); None: fixed start

    def to_dict(self):
        result=dict(schema=self.schema,name=self.name,scene=self.scene_path,scene_sha256=self.scene_file_sha256,
                    goal=self.goal.to_dict(),max_steps=self.max_steps,terminate_on_success=self.terminate_on_success,
                    seed=self.seed,instructions=list(self.instructions))
        if self.start_state is not None:result['start_state']=self.start_state
        if self.schema=="ars.task.v2":
            result.update(text=self.text,plan_id=self.plan_id,scene_file_id=self.scene_file_id,
                          roles=[asdict(r) for r in self.roles],budgets=asdict(self.budgets))
            if self.policy is not None:result['policy']=self.policy
        return result

    def episode(self,episode_id):
        if type(episode_id) is not int or episode_id<0:raise ValueError("episode_id must be nonnegative")
        seed=self.seed+episode_id
        return {"episode_id":episode_id,"seed":seed,"instruction":self.instructions[seed%len(self.instructions)]}


def load_task(path):
    path=Path(path).resolve();raw=read_json(path);reject_graph(raw)
    with _authored():
        schema=raw.get("schema")
        if schema not in {"ars.task.v1","ars.task.v2"}:raise ValueError("unsupported task schema")
        allowed={"schema","name","scene","scene_sha256","goal","max_steps","terminate_on_success","seed","instructions","start_state"}
        if schema=="ars.task.v2":allowed.update(("text","plan_id","scene_file_id","roles","budgets","policy"))
        object_fields(raw,allowed,"task")
        identifier(raw.get("name"), "task name")
        scene_path=raw.get("scene")
        if not isinstance(scene_path,str) or not scene_path:raise ValueError("scene path required")
    scene_path=(path.parent/scene_path).resolve()
    digest=hashlib.sha256(scene_path.read_bytes()).hexdigest()
    if digest!=raw.get("scene_sha256"):raise ValueError("task scene hash mismatch")
    scene,_=load_project(scene_path)
    with _authored():
        return _task(raw,path,scene,schema,digest,scene_path)


def task_policy(raw,scene):
    """The task's `policy`: some fields of ars.agent-policy.v1, whose robots are robots of the scene."""
    from ars.base.contracts.agent.policy import SCHEMA,check,robots
    if not isinstance(raw,dict):raise ValueError("task policy must be an object")
    names=[r.name for r in scene.model_robots]
    unknown=sorted(set(robots(check(dict(raw,schema=SCHEMA),arms=True)))-set(names))
    if unknown:raise ValueError(f"task policy names robots {unknown} that are not in the scene {names}")
    return raw


def _task(raw,path,scene,schema,digest,scene_path):
    steps=raw.get("max_steps");seed=raw.get("seed",0);terminate=raw.get("terminate_on_success",True)
    if type(steps) is not int or steps<=0:raise ValueError("finite positive max_steps required")
    if type(seed) is not int or seed<0 or type(terminate) is not bool:raise ValueError("invalid task seed/termination")
    instructions=raw.get("instructions")
    if not isinstance(instructions,list) or not instructions or any(not isinstance(s,str) or not s for s in instructions):raise ValueError("instructions required")
    goal=Goal.parse(raw.get("goal"));goal.bind(scene)
    start=None
    if raw.get("start_state") is not None:
        from ars.base.contracts.scene.start_state import validate as validate_start
        start=validate_start(raw["start_state"])
    text="";plan_id=None;scene_file_id=None;roles=();budgets=None;policy=None
    if schema=="ars.task.v2":
        text=raw.get("text")
        if not isinstance(text,str) or not text:raise ValueError("task text required")
        plan_id=raw.get("plan_id");scene_file_id=raw.get("scene_file_id")
        if plan_id is not None:_digest(plan_id,"plan_id")
        if scene_file_id is not None:_digest(scene_file_id,"scene_file_id")
        rows=raw.get("roles")
        if not isinstance(rows,list) or not rows:raise ValueError("task roles required")
        roles=tuple(Role.parse(r) for r in rows)
        if len({r.role for r in roles})!=len(roles):raise ValueError("duplicate task role")
        budgets=Budgets.parse(raw.get("budgets",{}))
        steps=min(steps,budgets.sim_steps)
        if raw.get("policy") is not None:policy=task_policy(raw["policy"],scene)
        if not terminate:raise ValueError("v2 ends immediately on success")
    return Task(raw['name'],scene,goal,steps,terminate,seed,tuple(instructions),hashlib.sha256(path.read_bytes()).hexdigest(),digest,
                schema,text,plan_id,scene_file_id,roles,budgets,str(scene_path),policy,start)
