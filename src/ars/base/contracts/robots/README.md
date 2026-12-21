# ars.base.contracts.robots

Plain data contracts for robot packs, parts, sensors, control stack settings and playtest thresholds. world.robots, the reconstruction checks, RL reset sets and training use them.

| Module | Content |
|---|---|
| [pack.py](pack.py) | Robot packs: v1 (manifest + definition) and v2 model packs (manifest + semantics), both checked by SHA-256 |
| [packages.py](packages.py) | Resolves ROS `package://`, `$(find ...)` and `file:///` references in a local tree or a virtual file set (`PackageIndex`, `package_reference`) |
| [parts.py](parts.py) | Part sidecar `part.json` (`ars.robot-part.v1`), mechanical standards, port frame convention, composition spec, facet tags and taxonomy |
| [part_roles.py](part_roles.py) | Role table of the `"parts"` in the object evidence file `evidence/<object>.json`, shared by writers, checks and part drawings |
| [sensor.py](sensor.py) | Sensor part `sensor.json` (`ars.sensor-spec.v1`) and its conversion to camera rig rows |
| [lidar.py](lidar.py) | LiDAR streams in `sensor.json`: checks of scan pattern and measurement model; `lidar_model` computes the runtime parameters |
| [control.py](control.py) | Control stack settings: `tcp_target` -> differential IK -> `joint_target` -> interpolation (L3) -> joint controller (L4); RL action modes `ACTION_MODES`; default speed fraction `DEFAULT_SPEED_FRACTION` (0.8); training uses `RL_SPEED_FRACTION` (0.2). The implementation is `world.physics.control` |
| [acceptance.py](acceptance.py) | Playtest thresholds and rules (rest, slip, penetration, placement, grip), shared by playtests, composition checks and RL reset sets |
| [playtest_config.py](playtest_config.py) | Playtest configuration `playtest.json` of a pack; each physical parameter names its source |
| [controller.py](controller.py) | Record of the controller of a real device, `controller.json` (`ars.motor-controller.v2`, beside the manifest): modes and gains, limits, motors, heat, protection, fault codes. Every number has a unit, a source and an evidence level; the field table `FIELDS` says whether the simulation uses it |
| [controller_doc.py](controller_doc.py) | Generates the README section of a pack and the commented template [controller.template.json](../../../../../content/robots/controller.template.json) from the record |
| [motor_state.py](motor_state.py) | Interface of simulated motors: signals of each joint (`FIELDS`, reported by the device or hidden), fault codes, enable request, `MotorSpec`; `switch` checks the scene field `motor_model` |
| [draw.py](draw.py) | Random robot choice `ars.robot-draw.v2`, recorded in `evidence/robot_draw.json`; the draw tool and check HUM-20 share it |
| [tracking.py](tracking.py) + [tracking.json](tracking.json) | How far a joint may be from its command (`DEVIATION_LIMIT`, rad for hinges, m for slides); also the default arrival tolerance of a waypoint. The sag of a soft servo under its own weight is added ([servo_sag.py](../../../world/physics/probes/servo_sag.py)) |

## Rules

- `parts.validate_taxonomy` checks unique kind and product ids, parent chains and live aliases. An old id can only be deprecated; renaming an id in use breaks the tag check.
- `validate_relations` refuses edges without a source and hand-written derived edges. `validate_tags(tags, facets, taxonomy)` checks `ars:class` and `ars:product`.
- The part schema has an optional `controllers` list (id, kind, params with sources). Nothing reads it yet.

## Interface

```text
# acceptance.py
REST_M; REST_DEG; SLIP_M; PEN_M; PLACE_M; LIFT_M (commanded lift, height is not judged); CLAMP_*; CYLINDER_*; sag_validated(config);
missed(*bounds) -> [str]; health_failures(metrics) -> [str]; healthy(metrics)
# playtest_config.py
quantity(field) -> value; read_config(path) -> dict
# draw.py
SCHEMA; REQUIREMENTS_SCHEMA; RECORD; CANDIDATES; ROLES; unmet(identity, required) -> [str]; needed(available) -> int;
pick(seed, candidates, drawn=()) -> candidate
# pack.py
load_pack(path, expected_sha256) -> RobotDefinition; read_manifest(path, expected_sha256=None) -> (manifest, semantics)
# part_roles.py
PART_ROLES; GUIDE; part_roles_problem(parts) -> str | None
# control.py
DEFAULT_SPEED_FRACTION; RL_SPEED_FRACTION; ACCEL_RAMP_S; ACTION_MODES; speed_fraction(value)
# tracking.py
DEVIATION_LIMIT
# controller.py
FILE; SCHEMA; FIELDS; MODE_FIELDS; SIMULATION_FIELDS; load(folder) -> dict | None; problems_of(data, joints) -> [str];
records(data, joints) -> [DeviceRecord]; composed([(prefix, data)]) -> dict | None; modelled(data, joints) -> {field: {joint: value}};
gravity_factors(data) -> {joint: factor}
# motor_state.py
FIELDS; MotorSpec; MotorCode; ENABLE_OK; ENABLE_FAULT_ACTIVE; switch(value, where) -> dict | None
```

Tests: [`test_controller_record.py`](../../../../../tests/unit/test_controller_record.py), [`test_robot_parts.py`](../../../../../tests/unit/test_robot_parts.py), [`test_sensor_parts.py`](../../../../../tests/unit/test_sensor_parts.py), [`test_lidar_sensor.py`](../../../../../tests/unit/test_lidar_sensor.py), [`test_robot_playtest.py`](../../../../../tests/unit/test_robot_playtest.py)
