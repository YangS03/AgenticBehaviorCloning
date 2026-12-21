"""The authoritative P1 schema. Units: metre, second, kilogram; Z up."""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from ars.base.contracts.scene.deformables import ClothGrid, Rod, SelfContactConfig, SoftContact, SoftGrid, parse_cloths, parse_rods, parse_softs
from ars.base.contracts.scene.porous import PorousBath
from ars.base.contracts.scene.passive import PassiveForces
from ars.base.contracts.scene.peeling import Peeling, metrics
from ars.base.contracts.scene.cables import Cable, parse_cables
from ars.base.contracts.scene.cloth_uipc import ClothUipcConfig, check_cloth_uipc
from ars.base.contracts.scene.fba import FBAConfig, FBACouplingConfig, parse as parse_fba
from ars.base.contracts.scene.thermal import ThermalConfig
from ars.base.contracts.scene.gas import GasSource
from ars.base.contracts.scene.fluid import FluidConfig, check_fluid
from ars.base.contracts.scene.geometry import Box, StaticShape, parse_bodies, parse_statics
from ars.base.contracts.scene.particles import ParticleEntity, ParticleOptions, check_particles, parse_particles
from ars.base.contracts.scene.robots import ModelRobotInstance, RobotInstance, check_model_robots, parse_model_robots, parse_objects
from ars.base.contracts.scene.rules import AxialConstraint, ReleaseRule
from ars.base.contracts.scene.solver import (HostConfig, OneWayConfig, PhysicsStep, SolverOptions, parse_couplers,
                                        parse_solver_options)
from ars.base.contracts.scene.surfaces import resolve_surfaces
from ars.base.contracts.scene.writing import WritingConfig, check_writing, parse_writing
from ars.base.contracts import solvers
from ars.base.contracts.validate import identifier, number, object_fields, read_json, reject_graph


def implicit_ground_height(scene):
    """Height of the framework plane in a scene document, or None for an agent-built floor."""
    if scene.get("implicit_ground", SceneConfig.implicit_ground):
        return scene.get("ground_height", SceneConfig.ground_height)
    return None


@dataclass(frozen=True)
class SceneConfig:
    bodies: tuple[Box, ...]
    robots: tuple[RobotInstance, ...] = ()
    model_robots: tuple[ModelRobotInstance, ...] = ()
    mujoco_integrator: str = "implicitfast"
    # MuJoCo-Warp capacities per world. The defaults mean "size from the scene" (ars.world.physics.core.assembly.mujoco_capacity,
    # never below these values); any other value is used as declared. The defaults stay in the fingerprint as before.
    mujoco_njmax: int = 1024
    mujoco_nconmax: int = 256
    cloths: tuple[ClothGrid,...] = ()
    softs: tuple[SoftGrid,...] = ()
    rods: tuple[Rod,...] = ()
    # MuJoCo 1-D flex cables (base.contracts.scene.cables); solver mujoco with mujoco_integrator 'discrete'.
    cables: tuple[Cable,...] = ()
    solver: str = "xpbd"
    # Iteration of the VBD particle solve ('vbd' or the EXPERIMENTAL learned 'nedo', research-only weights; see
    # ars.world.physics.backends.nedo.solver). Applies to solver 'vbd' particles and to one_way's soft solver.
    vbd_backend: str = "vbd"
    # NeDO only: which particle-shape contacts truncate the learned update ("all", "bodies" = shapes on bodies, "off").
    particle_body_dat: str = "all"
    nedo_iterations: int | None = None
    # one_way only (vbd_backend "vbd" or "nedo"): "net_force" feeds the cloth's momentum-consistent net contact force back to
    # the bodies, one substep late and under-relaxed by cloth_coupling_relax (ars.world.physics.coupling.one_way.net_force).
    cloth_coupling: str = "one_way"
    cloth_coupling_relax: float = .05
    soft_contact: SoftContact = SoftContact()
    host: HostConfig | None = None
    one_way: OneWayConfig | None = None
    self_contact: SelfContactConfig | None = None
    fba: FBAConfig | None = None
    fba_coupling: FBACouplingConfig | None = None
    statics: tuple[StaticShape, ...] = ()
    schema_version: int = 1
    control_hz: float = 50.
    substeps: int = 4
    physics_step: PhysicsStep | None = None
    solver_iterations: int | None = None  # None = the solver's own default (solvers.SolverInfo.iterations), filled in at construction
    gravity: float = -9.81
    ground_height: float = 0.
    ground_friction: float = 0.5
    contact_gap: float = 0.01
    objects: tuple[ModelRobotInstance, ...] = ()
    solver_options: SolverOptions | None = None
    camera_rig: object = None
    camera_renderer: str = 'newton_warp'
    constraints: tuple[AxialConstraint, ...] = ()
    cuttables: tuple = ()
    blades: tuple = ()
    peeling: Peeling | None = None
    contaminated_surfaces: tuple = ()
    writing: WritingConfig | None = None
    # Look and contact friction declared together (base.contracts.scene.surface_materials); rows kept as authored.
    surface_materials: tuple = ()
    rules: tuple[ReleaseRule, ...] = ()
    implicit_ground: bool = True
    behavior: object = None  # ars.base.contracts.scene.behavior.ObjectBehavior
    # Render-only, never physics. lighting: the scene's lights, environment map and view (base.contracts.render.appearance
    # validate_lighting; None = the default stage's). looks: {object: v2 look} read from evidence/look/ by
    # base.project.loading, never written to scene.json (to_dict leaves it out).
    lighting: object = None
    looks: object = None
    particles: tuple[ParticleEntity, ...] = ()
    particle_options: ParticleOptions | None = None
    # libuipc cloth (base.contracts.scene.cloth_uipc): shells outside the Newton model, coupled by contact only.
    cloth_uipc: ClothUipcConfig | None = None
    porous_bath: PorousBath | None = None
    # Buoyancy and drag on bodies and objects (base.contracts.scene.fluid); the medium is solver_options.
    gas: GasSource | None = None
    fluid: FluidConfig | None = None
    thermal: ThermalConfig | None = None
    passive_forces: PassiveForces | None = None

    initial_checkpoint: str | None = None
    target_devices: tuple[str, ...] | None = None

    def __post_init__(self):
        from ars.base.contracts.render.camera import CameraRig
        check_particles(self)
        if self.porous_bath is not None:
            self.porous_bath.check(self)
        if self.physics_step is not None:
            if self.physics_step.substeps < self.substeps:
                raise ValueError('physics_step may only refine the scene substeps')
            object.__setattr__(self, 'substeps', self.physics_step.substeps)
        if self.camera_rig is not None and not isinstance(self.camera_rig, CameraRig):
            raise ValueError('invalid camera_rig')
        if self.peeling is not None and (not isinstance(self.peeling, Peeling) or self.solver != 'mujoco'
                                         or self.cloth_uipc or self.cuttables or self.fba):
            raise ValueError('peeling requires MuJoCo without rigid cutting, FBA or libuipc')
        if any(not c.fracture for c in self.cuttables) != bool(self.blades):
            raise ValueError("rigid cutting needs cuttable objects and blades")
        if len({b.body for b in self.blades}) != len(self.blades):
            raise ValueError("duplicate cuttable object or blade")
        if self.target_devices is not None:
            import re
            devices = self.target_devices
            if not isinstance(devices, (list, tuple)) or not devices or not all(
                    isinstance(d, str) and re.fullmatch(r'cpu|cuda:[0-9]+', d) for d in devices) or len(set(devices)) != len(devices):
                raise ValueError("target_devices requires distinct cpu or cuda:<ordinal> device names")
            object.__setattr__(self, 'target_devices', tuple(devices))
        identifier(self.camera_renderer)
        from ars.base.contracts.scene.rules import validate_rules
        validate_rules(self.constraints, self.rules)
        object.__setattr__(self, "contaminated_surfaces", resolve_surfaces(self.contaminated_surfaces))
        from ars.base.contracts.scene.surface_materials import resolve_surface_materials
        resolve_surface_materials(self.surface_materials)
        object.__setattr__(self, "surface_materials", tuple(self.surface_materials))
        object.__setattr__(self, 'constraints', tuple(self.constraints))
        object.__setattr__(self, 'rules', tuple(self.rules))
        if self.constraints and (self.solver != 'mujoco' or self.host or self.one_way or self.fba or self.robots or self.cloths or self.softs or self.rods):
            raise ValueError('axial constraints require a pure MuJoCo rigid scene')
        from ars.base.contracts.scene.behavior import ObjectBehavior
        # A SuperDex host shares the world only with layer clutches (their exchanges compose; nothing else is verified).
        if self.behavior is not None and (not isinstance(self.behavior, ObjectBehavior) or self.solver != 'mujoco'
                                          or (self.host and not self.behavior.clutches_only())
                                          or self.one_way or self.fba or self.robots):
            raise ValueError('object behaviour requires a MuJoCo scene without host (except layer clutches alone), '
                             'one_way, fba or legacy robots')
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version: only 1 is supported")
        if not all(isinstance(x, Box) for x in self.bodies):
            raise ValueError("bodies: every entry must be a Box")
        object.__setattr__(self, "bodies", tuple(self.bodies))
        if len({b.name for b in self.bodies}) != len(self.bodies):
            raise ValueError("bodies: duplicate name")
        check_model_robots(self)
        if any(r.restitution is not None for r in self.model_robots):
            raise ValueError("restitution applies to bodies and objects, not to model robots")
        if self.solver_options is not None:
            if not isinstance(self.solver_options, SolverOptions):raise ValueError("invalid solver_options")
            if self.solver_options == SolverOptions():object.__setattr__(self, "solver_options", None)
            else:solvers.check_solver_options(self)
        for key in ("mujoco_njmax","mujoco_nconmax"):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:raise ValueError(key+": positive capacity required")
        if self.mujoco_integrator not in {"implicitfast", "euler", "rk4", "discrete"}:raise ValueError("unsupported MuJoCo integrator")
        if not all(isinstance(r,RobotInstance) for r in self.robots):raise ValueError("invalid robots")
        object.__setattr__(self,"robots",tuple(self.robots))
        if not all(isinstance(c,ClothGrid) for c in self.cloths):raise ValueError("invalid cloths")
        object.__setattr__(self,"cloths",tuple(self.cloths))
        if not all(isinstance(c,SoftGrid) for c in self.softs):raise ValueError("invalid softs")
        object.__setattr__(self,"softs",tuple(self.softs))
        if not all(isinstance(r,Rod) for r in self.rods):raise ValueError("invalid rods")
        object.__setattr__(self,"rods",tuple(self.rods))
        if not all(isinstance(c,Cable) for c in self.cables):raise ValueError("invalid cables")
        object.__setattr__(self,"cables",tuple(self.cables))
        if not all(isinstance(s, StaticShape) for s in self.statics):raise ValueError("invalid statics")
        object.__setattr__(self,"statics",tuple(self.statics))
        # The typed blocks first, each before the solver rules that read it (base.contracts.solvers).
        if self.fba is not None:
            if self.fba_coupling is not None and not isinstance(self.fba_coupling, FBACouplingConfig):
                raise ValueError("fba_coupling requires typed fba configuration")
            if not isinstance(self.fba, FBAConfig):raise ValueError("invalid fba configuration")
        solvers.check_rules(self, solvers.FBA)
        if self.host is not None and not isinstance(self.host, HostConfig):raise ValueError("invalid host")
        solvers.check_rules(self, solvers.HOST)
        if self.one_way is not None and not isinstance(self.one_way, OneWayConfig):raise ValueError("invalid one_way")
        solvers.check_rules(self, solvers.ONE_WAY)
        solvers.require(self, "statics", "restitution")
        if self.self_contact is not None and not isinstance(self.self_contact, SelfContactConfig):
            raise ValueError("invalid self_contact")
        solvers.require(self, "self_contact")
        check_cloth_uipc(self)
        check_writing(self)
        particle_names = {p.name for p in self.particles}
        for surface in self.contaminated_surfaces:
            for rule in surface.get("liquids", ()):
                if rule["particle"] not in particle_names:
                    raise ValueError(f"contaminated surface {surface['name']}: unknown liquid particle {rule['particle']!r}")
        if self.behavior and metrics(self).intersection(v.name for v in self.behavior.state):
            raise ValueError('peeling and behavior publish the same object state')
        if self.thermal is not None:
            self.thermal.check(self)
        if self.passive_forces is not None and self.solver != 'mujoco':
            raise ValueError('passive_forces requires MuJoCo')
        check_fluid(self)
        solvers.require(self, "fluid")
        names=[s.name for s in self.statics]+[r.name for r in self.model_robots]+[b.name for b in self.bodies]+[r.name for r in self.robots]+[c.name for c in self.cloths]+[c.name for c in self.softs]+[r.name for r in self.rods]+[c.name for c in self.cables]+[o.name for o in self.objects]+[c.name for c in self.cuttables]
        names.extend(p.name for p in self.particles)
        if self.cloth_uipc is not None:names.extend(c.name for c in (*self.cloth_uipc.cloths,*self.cloth_uipc.cargo,*self.cloth_uipc.needles,*self.cloth_uipc.threads,*self.cloth_uipc.films,*self.cloth_uipc.soft_substrates,*self.cloth_uipc.elastic_loops))
        if self.cloth_uipc is not None and self.cloth_uipc.rind is not None:names.append(self.cloth_uipc.rind.name)
        if len(set(names))!=len(names):raise ValueError("duplicate entity name")
        if not names:raise ValueError("scene requires an entity")
        solvers.check_solver(self)
        solvers.require(self, "rods", "rod_twist_shear", "cables")
        solvers.require(self, "cloths", "softs")
        if any(s.plasticity for s in self.softs) and (self.fba is None or self.fba.stretching_model == "arap"):
            raise ValueError("soft plasticity runs on FBA tets with fba.stretching_model neohookean or corotational")
        solvers.check_native(self)
        solvers.check_cables(self)
        solvers.check_iteration(self)
        if self.particle_body_dat not in {"all","bodies","off"}:raise ValueError("particle_body_dat must be 'all', 'bodies' or 'off'")
        if self.nedo_iterations is not None and (type(self.nedo_iterations) is not int or self.nedo_iterations < 1):
            raise ValueError("nedo_iterations: positive integer required")
        solvers.check_nedo_options(self)
        if self.cloth_coupling not in {"one_way","net_force"}:raise ValueError("cloth_coupling must be 'one_way' or 'net_force'")
        number(self.cloth_coupling_relax,"cloth_coupling_relax",positive=True)
        if self.cloth_coupling_relax>1:raise ValueError("cloth_coupling_relax must be in (0, 1]")
        if self.cloth_coupling_relax!=SceneConfig.cloth_coupling_relax and self.cloth_coupling!="net_force":
            raise ValueError("cloth_coupling_relax applies to cloth_coupling 'net_force' only")
        if self.cloth_coupling=="net_force":
            solvers.check_cloth_coupling(self)
            if any(c.fixed_sets for c in (*self.cloths,*self.softs)):
                raise ValueError("cloth_coupling 'net_force' cannot attribute the load of fixed particle sets")
        if not isinstance(self.soft_contact,SoftContact):raise ValueError("invalid soft_contact")
        if len({r.name for r in self.robots})!=len(self.robots) or len({r.effector_id for r in self.robots})!=len(self.robots):raise ValueError("duplicate robot/effector ID")
        number(self.control_hz, "control_hz", positive=True)
        if self.solver_iterations is None:
            object.__setattr__(self, 'solver_iterations', solvers.primary(self).iterations)
        for key in ("substeps", "solver_iterations"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key}: positive integer required")
        if self.substeps % 2:
            raise ValueError("substeps: must be even to keep captured buffer identity stable")
        number(self.gravity, "gravity")
        if type(self.implicit_ground) is not bool:raise ValueError("implicit_ground must be boolean")
        number(self.ground_height, "ground_height")
        number(self.ground_friction, "ground_friction", nonnegative=True)
        number(self.contact_gap, "contact_gap", nonnegative=True)

    @classmethod
    def from_dict(cls, data):
        reject_graph(data)
        if data.get('particles'):
            solvers.check_pbf(SimpleNamespace(**{'solver': cls.solver, **data}))
        object_fields(data, (f.name for f in fields(cls)), "scene")
        data = parse_particles(data)
        if data.get("porous_bath") is not None:
            data = {**data, "porous_bath": PorousBath.from_dict(data["porous_bath"])}
        if data.get('physics_step') is not None:
            data = {**data, 'physics_step': PhysicsStep.from_dict(data['physics_step'])}
        if "schema_version" not in data or not isinstance(data.get("bodies"), list):
            raise ValueError("scene: schema_version and bodies are required")
        if "cuttables" in data or "blades" in data:
            from ars.base.contracts.scene.cutting import Cuttable, Blade
            for key, spec in (("cuttables", Cuttable), ("blades", Blade)):
                for entry in data.get(key, ()):
                    object_fields(entry, (f.name for f in fields(spec)), key)
            specs = tuple(Cuttable.from_dict(entry) for entry in data.get("cuttables", ()))
            data = {**data, "cuttables":specs, "blades":tuple(Blade(**entry) for entry in data.get("blades", ()))}
        bodies = parse_bodies(data)
        robots=data.get("robots",[])
        if not isinstance(robots,list):raise ValueError("robots must be a list")
        built = parse_cloths(data)
        soft_built = parse_softs(data)
        rod_built = parse_rods(data)
        cable_built = parse_cables(data)
        static_built = parse_statics(data)
        self_contact, host, one_way = parse_couplers(data)
        data = dict(data)
        for name, kind in (('fba',FBAConfig),('fba_coupling',FBACouplingConfig)):
            if data.get(name) is not None:data[name] = parse_fba(kind,data[name])
        contact=data.get("soft_contact",{})
        object_fields(contact,(f.name for f in fields(SoftContact)),"soft_contact")
        models = parse_model_robots(data)
        passive = parse_objects(data)
        if data.get('lighting') is not None:
            from ars.base.contracts.render.appearance import validate_lighting
            data = {**data, 'lighting': validate_lighting(data['lighting'])}
        if data.get('looks') is not None and not isinstance(data['looks'], dict):
            raise ValueError('looks: expected {object: look}')
        if data.get('camera_rig') is not None:
            from ars.base.contracts.render.camera import CameraRig
            data = {**data, 'camera_rig': CameraRig.from_dict(data['camera_rig'], models)}
        options = parse_solver_options(data)
        constraints = data.get('constraints', [])
        rules = data.get('rules', [])
        if not isinstance(constraints, list) or not isinstance(rules, list):raise ValueError('constraints/rules must be lists')
        axial = []
        for item in constraints:
            object_fields(item, {'id','joint','parent','anchor','axis'}, 'constraint')
            try:axial.append(AxialConstraint(**item))
            except TypeError as exc:raise ValueError(f'constraint: {exc}') from exc
        if data.get('peeling') is not None:
            from ars.base.contracts.scene.cutting import Blade
            row = data['peeling']
            data = {**data, 'peeling': Peeling(**{**row, 'blade': Blade(**row['blade'])})}
        if data.get('cloth_uipc') is not None:
            data = {**data, 'cloth_uipc': ClothUipcConfig.from_dict(data['cloth_uipc'])}
        if data.get('writing') is not None:
            data = {**data, 'writing': parse_writing(data)}
        if data.get('thermal') is not None:
            data = {**data, 'thermal': ThermalConfig.from_dict(data['thermal'])}
        if data.get('gas') is not None:
            data['gas'] = GasSource(**data['gas'])
        if data.get('passive_forces') is not None:
            data['passive_forces'] = PassiveForces.from_dict(data['passive_forces'])
        if data.get('fluid') is not None:
            data = {**data, 'fluid': FluidConfig.from_dict(data['fluid'])}
        if data.get('behavior') is not None:
            from ars.base.contracts.scene.behavior import ObjectBehavior
            data = {**data, 'behavior': ObjectBehavior.from_dict(data['behavior'])}
        scene = cls(**{**data, 'constraints': tuple(axial), 'rules': tuple(ReleaseRule.from_dict(r) for r in rules), "objects": tuple(passive), "solver_options": options, "host":host, "one_way":one_way, "statics":tuple(static_built), "self_contact":self_contact, "model_robots": tuple(models), "bodies":tuple(bodies), "robots":tuple(RobotInstance.from_dict(r) for r in robots), "cloths":tuple(built), "softs":tuple(soft_built), "rods":tuple(rod_built), "cables":cable_built, "soft_contact":SoftContact(**contact)})

        object.__setattr__(scene, '_explicit_physics', frozenset(
            k for k in ('solver', 'mujoco_integrator', 'solver_iterations', 'substeps') if data.get(k) is not None))
        return scene

    def to_dict(self):
        result = asdict(self)
        if self.gas is None:
            del result['gas']
        if self.porous_bath is None:
            del result["porous_bath"]
        if not self.particles:
            del result['particles']
        else:
            for row in result['particles']:
                row['fill'] = {k: v for k, v in row['fill'].items() if v is not None}
                for key in ('max_age_s', 'phase_change'):
                    if row[key] is None:
                        del row[key]
        if self.cloth_uipc is None:
            del result['cloth_uipc']
        elif self.cloth_uipc.rind is None:
            del result['cloth_uipc']['rind']
        if self.cloth_uipc and not self.cloth_uipc.elastic_loops:
            del result['cloth_uipc']['elastic_loops']
        if self.peeling is None:
            del result['peeling']
        if self.thermal is None:
            del result['thermal']
        if self.passive_forces is None:
            del result['passive_forces']
        if self.fluid is None:
            del result['fluid']
        if self.particle_options in (None, ParticleOptions()):
            del result['particle_options']
        elif not self.particle_options.sinks:
            result['particle_options'].pop('sinks', None)
        if self.target_devices is None:del result['target_devices']
        else:result['target_devices'] = list(self.target_devices)
        if self.initial_checkpoint is None:del result['initial_checkpoint']
        if self.implicit_ground:del result["implicit_ground"]  # preserve legacy scene fingerprints
        for kind in ('model_robots', 'objects'):
            for row, instance in zip(result[kind], getattr(self, kind)):
                row['attachments'] = [a.to_dict() for a in instance.attachments]
        if self.physics_step is None:del result['physics_step']
        if self.camera_rig is None:del result['camera_rig']
        else:result['camera_rig'] = self.camera_rig.to_dict()
        if self.camera_renderer == 'newton_warp':del result['camera_renderer']
        if not self.constraints:del result['constraints']
        if not self.contaminated_surfaces:del result['contaminated_surfaces']
        if self.writing is None:del result['writing']
        elif not self.writing.displays:del result['writing']['displays']  # preserve legacy scene fingerprints
        if not self.surface_materials:del result['surface_materials']
        if self.lighting is None:del result['lighting']  # a scene without lighting keeps its fingerprint
        del result['looks']  # look files are their own scene files
        if self.behavior is None:del result['behavior']  # preserve legacy scene fingerprints
        else:result['behavior'] = self.behavior.to_dict()
        if not self.rules:del result['rules']
        else:result['rules'] = [r.to_dict() for r in self.rules]
        if self.fba is None:del result['fba']
        else:
            if self.fba.contact_stiffness is None:del result['fba']['contact_stiffness']
            if self.fba.contact_partition_radius is None:del result['fba']['contact_partition_radius']
            # Compliant contacts use the thickness barrier, so they keep the new fingerprint too.
            if (self.fba.contact_stiffness is None
                    and self.fba.particle_self_contact_truncation == FBAConfig.particle_self_contact_truncation
                    and (not self.fba.particle_enable_self_contact or self.fba.particle_self_contact_mode != 'vertex_face')):
                del result['fba']['particle_self_contact_truncation']
        if self.fba_coupling is None:del result['fba_coupling']
        if self.host is None:del result["host"]
        else:
            if self.host.friction_falloff is None:del result["host"]["friction_falloff"]
            if self.host.torque_max is None:del result["host"]["torque_max"]
            if self.host.exchange_substeps is None:del result["host"]["exchange_substeps"]
        if self.one_way is None:del result["one_way"]
        if self.vbd_backend == "vbd":del result["vbd_backend"]  # preserve legacy scene fingerprints
        if self.particle_body_dat == "all":del result["particle_body_dat"]
        if self.nedo_iterations is None:del result["nedo_iterations"]
        if self.cloth_coupling == "one_way":del result["cloth_coupling"]
        if self.cloth_coupling_relax == SceneConfig.cloth_coupling_relax:del result["cloth_coupling_relax"]
        if not self.objects:del result["objects"]
        else:
            for item in result["objects"]:del item["attachments"];del item["ik"]
        for item in (*result.get("objects", ()), *result["model_robots"]):
            if not item["initial_joints"]:del item["initial_joints"]
            if not item.get("initial_ctrl"):item.pop("initial_ctrl", None)
            for key in ("base", "fallback_reason", "speed_fraction", "restitution", "controller_mode", "motor_model"):
                if item.get(key) is None:item.pop(key, None)
        # Robots without an explicit IK block keep their legacy scene fingerprint.
        for robot in result["model_robots"]:
            if robot["ik"] is None:del robot["ik"]
        if self.solver_options is None:del result["solver_options"]
        else:result["solver_options"] = {k: v for k, v in result["solver_options"].items() if v not in (None, (), "off")}
        if self.self_contact is None:del result["self_contact"]
        for item in result["cuttables"]:
            if item["fracture"] is None:del item["fracture"]
            else:
                for key in ("entry_force_n", "cutting_force_n_per_m"):
                    if item[key] is None:del item[key]
        if not self.cuttables:del result["cuttables"],result["blades"]
        if not self.statics:del result["statics"]
        # Preserve legacy scene fingerprints when the extension is absent.
        for cloth in result["cloths"]:
            if not cloth["sets"]:del cloth["sets"]
            if not cloth["fixed_sets"]:del cloth["fixed_sets"]
            if cloth["slab"] is None:
                del cloth["slab"]
            if cloth["surface"] is None:
                del cloth["surface"]
        for body in result["bodies"]:
            if body["role"] is None:del body["role"]
            if not body["kinematic"]:del body["kinematic"]
            if body["restitution"] is None:del body["restitution"]
        if not self.cables:del result["cables"]  # preserve legacy scene fingerprints
        for cable in result.get("cables",[]):
            if cable["cut_force_n"] is None:del cable["cut_force_n"],cable["cutters"]
            else:cable["cutters"]=[list(c) for c in cable["cutters"]]
        for rod in result["rods"]:
            for key in ("nodes","shear_ke","shear_kd","twist_ke","twist_kd"):
                if rod[key] is None:del rod[key]
        for shape in result.get("statics",[]):
            for key in ("half_height","contact_ke","contact_kd","role"):
                if shape[key] is None:del shape[key]
        for soft in result["softs"]:
            for key in ("volume","sets","fixed_sets","shape","plasticity","cover"):
                if not soft[key]:del soft[key]
        return result

    @property
    def restitution(self):
        """Names of the bodies and objects that declare a restitution (solver registry feature restitution)."""
        return tuple(x.name for x in (*self.bodies, *self.objects) if x.restitution is not None)

    @property
    def rod_twist_shear(self):
        return any(rod.twist_shear for rod in self.rods)

    @property
    def cuts_topology(self):
        """True when cutting changes the model at run time (cuttable objects or cuttable cables): the execution
        publishes pieces and cut_history and recordings redraw each sample's pieces (restore_geometry)."""
        return bool(self.cuttables) or any(c.cuttable for c in self.cables)

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()

    @property
    def physics_sha256(self):
        """sha256 of the definition without its render-only fields (RENDER_FIELDS; looks are never in to_dict). Model
        file contents are not in it (a pack pins its manifest only): a render-only reload proves those unchanged itself."""
        value = {k: v for k, v in self.to_dict().items() if k not in RENDER_FIELDS}
        return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


# Scene fields only renderers read (bundle.evidence_identity skips the same two scene.json fields), plus the look files.
RENDER_FIELDS = ('camera_rig', 'lighting')


def config_layers(path, *, profile=None, overrides=None):
    """Defaults < explicitly selected profile < project < explicit CLI values."""
    data, origins, locked = {}, {}, {}
    if profile is not None:
        spec = read_json(profile)
        object_fields(spec, {"schema_version", "values", "locked"}, "profile")
        if type(spec.get("schema_version")) is not int or spec["schema_version"] != 1:
            raise ValueError("profile: unsupported schema version")
        values = spec.get("values", {})
        object_fields(values, (f.name for f in fields(SceneConfig)), "profile.values")
        locks = spec.get("locked", [])
        if not isinstance(locks, list) or any(not isinstance(k, str) or k not in values for k in locks):
            raise ValueError("profile.locked: expected keys declared in values")
        data.update(values)
        origins.update({k: str(Path(profile).resolve()) for k in values})
        locked = {k: values[k] for k in locks}
    for source, layer in ((str(Path(path).resolve()), read_json(path)), ("CLI", overrides or {})):
        reject_graph(layer)
        object_fields(layer, (f.name for f in fields(SceneConfig)), source)
        for key, value in layer.items():
            if key in locked and value != locked[key]:
                raise ValueError(f"{key}: locked by selected profile")
            data[key], origins[key] = value, source
    return data, {f.name: origins.get(f.name, "schema default") for f in fields(SceneConfig)}


def load_config(path, *, profile=None, overrides=None):
    data, origins = config_layers(path,profile=profile,overrides=overrides)
    return SceneConfig.from_dict(data), origins
