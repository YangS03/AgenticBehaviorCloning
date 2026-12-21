"""Robots and model objects of a scene: legacy joint robots, imported model packs, attachments and IK settings."""
from dataclasses import dataclass, fields
from pathlib import Path
from ars.base.contracts.validate import identifier, json_params, number, object_fields, vector
from ars.base.contracts import solvers


@dataclass(frozen=True)
class JointLink:
    name: str
    kind: str
    axis: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    lower: float
    upper: float
    home: float = 0.
    parent_position: tuple[float, float, float] = (0., 0., 0.)
    child_position: tuple[float, float, float] = (0., 0., 0.)
    shape_position: tuple[float, float, float] = (0., 0., 0.)
    density: float = 1000.

    def __post_init__(self):
        identifier(self.name)
        if self.kind not in {"revolute", "prismatic"}:
            raise ValueError("joint.kind: only revolute/prismatic are supported")
        for key in ("axis", "half_extents", "parent_position", "child_position", "shape_position"):
            object.__setattr__(self,key,vector(getattr(self,key),3,key,positive=key=="half_extents"))
        if abs(sum(x*x for x in self.axis)-1.) > 1e-6:
            raise ValueError("joint.axis must be unit length")
        for key in ("lower", "upper", "home"): number(getattr(self,key),key)
        if not self.lower <= self.home <= self.upper or self.lower >= self.upper:
            raise ValueError("joint limits must contain home")
        number(self.density,"density",positive=True)


@dataclass(frozen=True)
class RobotDefinition:
    pack_id: str
    joints: tuple[JointLink, ...]

    def __post_init__(self):
        identifier(self.pack_id)
        if not self.joints or not all(isinstance(j,JointLink) for j in self.joints):
            raise ValueError("robot requires JointLink definitions")
        object.__setattr__(self,"joints",tuple(self.joints))
        if len({j.name for j in self.joints}) != len(self.joints):
            raise ValueError("duplicate joint name")

    @classmethod
    def from_dict(cls,value):
        object_fields(value,{"pack_id","joints"},"robot definition")
        if not isinstance(value.get("joints"),list):raise ValueError("robot.joints must be a list")
        joints=[]
        for item in value["joints"]:
            object_fields(item,(f.name for f in fields(JointLink)),"joint")
            try:joints.append(JointLink(**item))
            except TypeError as exc:raise ValueError(str(exc)) from exc
        try:return cls(value["pack_id"],tuple(joints))
        except KeyError as exc:raise ValueError("robot.pack_id required") from exc


@dataclass(frozen=True)
class JointControl:
    kp: tuple[float, ...]
    kd: tuple[float, ...]

    def __post_init__(self):
        for key in ("kp","kd"):
            values=getattr(self,key)
            if not isinstance(values,(list,tuple)) or not values:raise ValueError("control gains must be nonempty vectors")
            object.__setattr__(self,key,tuple(number(v,key,nonnegative=True) for v in values))


@dataclass(frozen=True)
class RobotInstance:
    name: str
    effector_id: str
    definition: RobotDefinition
    control: JointControl
    position: tuple[float,float,float]
    quaternion: tuple[float,float,float,float] = (0.,0.,0.,1.)

    def __post_init__(self):
        identifier(self.name);identifier(self.effector_id)
        if not isinstance(self.definition,RobotDefinition) or not isinstance(self.control,JointControl):raise ValueError("invalid robot definition/control")
        object.__setattr__(self,"position",vector(self.position,3,"installation.position"))
        object.__setattr__(self,"quaternion",vector(self.quaternion,4,"installation.quaternion"))
        if abs(sum(x*x for x in self.quaternion)-1.)>1e-6:raise ValueError("installation quaternion must be unit length")
        if len(self.control.kp)!=len(self.definition.joints) or len(self.control.kd)!=len(self.definition.joints):raise ValueError("one gain per joint required")

    @classmethod
    def from_dict(cls,value):
        object_fields(value,(f.name for f in fields(cls)),"robot instance")
        try:
            control=value["control"]
            object_fields(control,{"kp","kd"},"control")
            return cls(**{**value,"definition":RobotDefinition.from_dict(value["definition"]),"control":JointControl(**control)})
        except (KeyError,TypeError) as exc:raise ValueError(f"robot instance: {exc}") from exc


@dataclass(frozen=True)
class ModelAttachment:
    """A rigid model fixed at a parent `site`, or at a parent `body` with `position`/`quaternion` (xyzw, the body
    frame to the child's root frame). `source_root` names the child's own pack root when it is not the robot's
    (a sensor part); empty means the robot's. The body form and source_root are additive: absent fields are
    omitted from SceneConfig.to_dict, so site attachments keep their bytes."""
    name: str
    site: str
    pack: str
    pack_sha256: str
    body: str = ''
    position: tuple = ()
    quaternion: tuple = ()
    source_root: str = ''
    sensor_sha256: str = ''

    def __post_init__(self):
        identifier(self.name)
        if not isinstance(self.site,str) or not isinstance(self.body,str) or bool(self.site)==bool(self.body):
            raise ValueError("attachment needs exactly one of site or body")
        if self.body:
            object.__setattr__(self,"position",vector(self.position,3,"attachment position"))
            q=vector(self.quaternion,4,"attachment quaternion")
            if abs(sum(x*x for x in q)-1.)>1e-6:raise ValueError("attachment quaternion must be unit xyzw")
            object.__setattr__(self,"quaternion",q)
        elif self.position or self.quaternion:raise ValueError("a site attachment takes no pose")
        if not Path(self.pack).is_absolute():raise ValueError("attachment pack must be resolved")
        if self.source_root and not Path(self.source_root).is_absolute():raise ValueError("attachment source_root must be resolved")
        import re
        if not isinstance(self.pack_sha256,str) or not re.fullmatch("[0-9a-f]{64}",self.pack_sha256):
            raise ValueError("attachment pack SHA256 required")

    def to_dict(self):
        value={"name":self.name,"site":self.site,"pack":self.pack,"pack_sha256":self.pack_sha256}
        if self.body:value.update(body=self.body,position=list(self.position),quaternion=list(self.quaternion))
        if self.source_root:value["source_root"]=self.source_root
        if self.sensor_sha256:value["sensor_sha256"]=self.sensor_sha256
        return value


IK_BACKENDS = ("local_lm", "mink")


def ik_config(value):
    """Normalised per-robot IK block: backend, numeric/boolean options and an optional resolved objective."""
    import re
    object_fields(value, {"backend", "options", "objective"}, "robot ik")
    backend = value.get("backend", "local_lm")
    if backend not in IK_BACKENDS:
        raise ValueError(f"robot ik backend must be one of {list(IK_BACKENDS)}")
    options = value.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("robot ik options: expected an object")
    for key, item in options.items():
        if not isinstance(key, str) or not re.fullmatch("[a-z][a-z0-9_]*", key):
            raise ValueError("robot ik options: invalid option name")
        if item is not None and not isinstance(item, bool):
            number(item, "robot ik option " + key)
    result = {"backend": backend, "options": dict(options)}
    objective = value.get("objective")
    if objective is not None:
        object_fields(objective, {"path", "sha256", "params"}, "robot ik objective")
        if not isinstance(objective.get("path"), str) or not Path(objective["path"]).is_absolute():
            raise ValueError("robot ik objective path must be resolved")
        if not isinstance(objective.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", objective["sha256"]):
            raise ValueError("robot ik objective SHA256 required")
        result["objective"] = {"path": objective["path"], "sha256": objective["sha256"],
                               "params": json_params(objective.get("params", {}), "robot ik objective params")}
    return result


@dataclass(frozen=True)
class ModelRobotInstance:
    name: str
    pack: str
    pack_sha256: str
    source_root: str
    attachments: tuple[ModelAttachment, ...] = ()
    position: tuple[float, float, float] = (0., 0., 0.)
    quaternion: tuple[float, float, float, float] = (0., 0., 0., 1.)
    ik: dict | None = None
    initial_joints: dict | None = None
    # Native actuator inputs at the start (MJCF actuator name -> ctrl), e.g. a gripper closed on an object it starts
    # holding; actuators not named keep the home keyframe input (or the one initial_joints sets).
    initial_ctrl: dict | None = None
    base: str | None = None
    fallback_reason: str | None = None
    # Control-stack speed fraction of this robot in this scene (base.contracts.robots.control); None: the default.
    speed_fraction: float | None = None
    # Control mode of the real controller, a mode name of the pack's controller.json, or {part prefix: mode name} for a
    # composed robot (base.contracts.robots.controller.chosen_mode); None: the pack model as it is.
    controller_mode: str | dict | None = None
    # Scene objects only: coefficient of restitution 0..1 of all the object's geoms (MuJoCo); None keeps their contact.
    restitution: float | None = None
    # Robots only: simulate the motors' current, heat and protection (base.contracts.robots.motor_state.switch); None: off.
    motor_model: dict | None = None

    def __post_init__(self):
        identifier(self.name)
        if self.motor_model is not None:
            from ars.base.contracts.robots.motor_state import switch
            object.__setattr__(self, "motor_model", switch(self.motor_model))
        if self.restitution is not None:
            from ars.base.contracts.scene.geometry import restitution
            object.__setattr__(self, "restitution", restitution(self.restitution))
        if self.controller_mode is not None:
            names = list(self.controller_mode.values()) if isinstance(self.controller_mode, dict) else [self.controller_mode]
            if not names or not all(isinstance(n, str) and n for n in names):
                raise ValueError('controller_mode must be a mode name of controller.json, or {part prefix: mode name}')
        if self.speed_fraction is not None:
            from ars.base.contracts.robots.control import speed_fraction
            object.__setattr__(self, "speed_fraction", speed_fraction(self.speed_fraction))
        # A scene's fallback from the wheel model is the drivable, force-limited dynamic_planar base; planar3 (pose servos
        # with unbounded force) is kept only for packs that replay recorded base states.
        if self.base == 'planar3':
            raise ValueError("base 'planar3' is for state replay only; a scene fallback from the wheel model is base "
                             "'dynamic_planar' with fallback_reason")
        if self.initial_joints is not None:
            if not isinstance(self.initial_joints, dict):raise ValueError("initial_joints must map MJCF joint names to positions")
            object.__setattr__(self, "initial_joints", {k: number(v, "initial joint position") for k, v in self.initial_joints.items()})
        if self.initial_ctrl is not None:
            if not isinstance(self.initial_ctrl, dict):raise ValueError("initial_ctrl must map MJCF actuator names to inputs")
            object.__setattr__(self, "initial_ctrl", {k: number(v, "initial actuator ctrl") for k, v in self.initial_ctrl.items()})
        if self.ik is not None:
            object.__setattr__(self, "ik", ik_config(self.ik))
        if not all(isinstance(a,ModelAttachment) for a in self.attachments):raise ValueError("invalid attachments")
        if len({a.name for a in self.attachments}) != len(self.attachments):raise ValueError("duplicate attachment name")
        object.__setattr__(self,"attachments",tuple(self.attachments))
        if not Path(self.pack).is_absolute() or not Path(self.source_root).is_absolute():
            raise ValueError("resolved model paths must be absolute")
        import re
        if not isinstance(self.pack_sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.pack_sha256):
            raise ValueError("model pack SHA256 required")
        object.__setattr__(self, "position", vector(self.position, 3, "model position"))
        object.__setattr__(self, "quaternion", vector(self.quaternion, 4, "model quaternion"))
        if abs(sum(v*v for v in self.quaternion)-1) > 1e-6:
            raise ValueError("model quaternion must be normalized")


@dataclass(frozen=True)
class EffectorBinding:
    effector_id: str
    coordinates: tuple[int, ...]
    dofs: tuple[int, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    target_indices: tuple[int, ...] = ()

    def validate(self,values,stored=float):
        # `stored` maps a value to its representation in the target buffer (ars.world.physics.core.execution.execution.stored_rounding);
        # limits are compared, and reported, in that representation, so targets read back from the buffer
        # validate again.
        values=vector(values,len(self.dofs),"joint targets")
        text=getattr(stored,'text',repr)
        for index,(v,lo,hi) in enumerate(zip(values,self.lower,self.upper,strict=True)):
            if not stored(lo)<=stored(v)<=stored(hi):
                raise ValueError(f"joint target exceeds declared limits: target {index}={text(v)} not in [{text(lo)}, {text(hi)}]")
        return values


def check_model_robots(scene):
    if not all(isinstance(r, ModelRobotInstance) for r in scene.model_robots):raise ValueError("invalid model robots")
    if scene.behavior is not None and scene.model_robots:
        robots = {r.name for r in scene.model_robots}
        parts = sorted(n for n in scene.behavior.names() if n.split('/', 1)[0] in robots)
        if parts:raise ValueError(f'object behaviour may not constrain or drive robot parts {parts}: a grasp is contact and friction only')
    object.__setattr__(scene,"model_robots",tuple(scene.model_robots))
    solvers.require(scene, "model_robots")
    if not all(isinstance(o, ModelRobotInstance) for o in scene.objects):raise ValueError("invalid objects")
    object.__setattr__(scene,"objects",tuple(scene.objects))
    if scene.objects:
        solvers.check_objects(scene)


def parse_model_robots(data):
    models = []
    for robot in data.get("model_robots", []):
        object_fields(robot, (f.name for f in fields(ModelRobotInstance)), "model robot")
        attachments=[]
        for item in robot.get("attachments", []):
            object_fields(item,(f.name for f in fields(ModelAttachment)),"attachment")
            attachments.append(ModelAttachment(**item))
        models.append(ModelRobotInstance(**{**robot,"attachments":tuple(attachments)}))
    return models


def parse_objects(data):
    objects = data.get("objects", [])
    if not isinstance(objects, list):raise ValueError("objects must be a list")
    passive = []
    for item in objects:
        object_fields(item, {"name","pack","pack_sha256","source_root","position","quaternion","initial_joints",
                             "restitution"}, "object")
        try:passive.append(ModelRobotInstance(**item))
        except TypeError as exc:raise ValueError(f"object: {exc}") from exc
    return passive
