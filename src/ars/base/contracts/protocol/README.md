# ars.base.contracts.protocol

Contracts for commands, host state channels, editor requests and transport. The package validates and does not run physics. The worker, the CLI and the editor server (front.editor) use it.

| Module | Content |
|---|---|
| [commands.py](commands.py) | Versioned commands `ars.command.v1/v2`: envelope, command names and exact fields |
| [bus.py](bus.py) | Host channels and display composition: `ChannelKind`, `Rate`, `FieldSpec`, `ChannelSpec`, `Health`, `SampleHeader`, `Sample`, `Need`, `Grant`, `Refusal`, `Frame`; `HOST_CHANNELS`, `HEADER_KEYS`, `DISPLAY_LAYOUT`; `display_tags()`, `split_display(sample, *, seq, produced_ns)`, `compose_visual_state(samples)` |
| [motion.py](motion.py) | Wire shape shared by the bounded motion commands and their MCP tools |
| [visual.py](visual.py) | Editor request `ars.editor-request.v1`, visual transport identifiers and strict checks |
| [wire.py](wire.py) | Bounded JSON line framing with distinct error codes |

## Commands and history

`Command.from_dict` accepts `ars.command.v1/v2`. The envelope holds only schema, request_id, generation, name and payload. request_id has 1-128 letters, digits, underscores or hyphens. generation is a non-negative integer, not a bool. The payload fields must match the command name exactly. The command service handles idempotence, leases, result queries and generation checks. The command families and their exact fields are in [commands.py](commands.py).

- `joint_positions{instance, values}` writes physical state. values is a non-empty `{joint name: position}` (m or rad, finite); names come from `model_robots[].coordinates` of that instance. It does not change actuator inputs or TCP goals. With checkpoints off it can only be sent directly and is a history boundary (like reset, earlier control history can no longer be undone). With checkpoints on it is only accepted inside an interaction transaction, and undo restores the checkpoint at its start.
- `scene_carry{carry}` (scene reload) brings the `ars.scene-carry.v1` of the old worker into the new revision (`validate_carry` in [reload.py](../scene/reload.py)). Exact fields: `schema/config_sha256/generation/step/time_s/playing/entities`. Each entity has `name`, `kind` (body, static, robot, model_robot, object, deformable), `identity` (64 lowercase hex digits or null), `pose{position,quaternion}` or null, `joints` and `control`. Each joint has `label`, `type`, `root`, `q` (1-7 finite numbers) and `qd` (at most 6). `control` is `{actuators{name:value}, joint_target_q{label:[...]}, tcp_goals}` or null; tcp_goals is a JSON object of at most 64 KiB. Labels pass through `carry_label`: a printable label of at most 512 characters stays as it is, a longer one becomes `~<tail>#sha256:<16 digits>`, and repeated labels get `#k`. At most 4096 entities and 4096 joints per entity. It is a state write like `joint_positions`, a history boundary, and is refused with checkpoints on.
- `tcp_target` has an optional `ik`, exactly `{"params": {...}}`: JSON values only (depth at most 8, at most 4096 bytes encoded), no code and no paths. Only robots that declare an agent objective accept it. The optional `tcp` defaults to `default`; an unknown end effector is refused. `tcp_frames` in the pack semantics maps a frame to site, joints, actuators and optional gripper; a pack with one TCP may use tcp + joint_groups.arm + channels.arm. Goals of other frames are stored in `tcp_goals[instance].frames[tcp]`. A transaction belongs to one TCP. Writing actuators clears all TCP goals of the instance.
- `step.count` is 1..10000, `play.speed` 0.1..4, `move_particles.steps` 1..10000 control steps. Position and rotation targets are world coordinates with xyzw quaternions. While paused, a target changes but the state does not jump.
- `targets` has an optional non-negative `world_id`. WorldExecution checks its range and generation; a single-world Execution refuses it.
- `interaction_begin/update/end/abort`, `history/undo/redo` and `static_position` are transactions: a group of changes is applied as one, or not at all. Interaction actions are tcp_target, actuators, joint_positions, targets, rigid_drag, body_drag, move_particles, pin_particles, release_particles, ride_particles and static_position. pin, release and ride need v2 inside a transaction.
- `ride_particles` takes entity, set, body and local. local is a non-empty list of finite 3D offsets (m, body frame). v1 can send it directly. The owner checks the binding, node count, active state and readiness.
- v2 only: `observe_cameras{rig}`, `checkpoint_capabilities{}`, `checkpoint_restore{path}`, `checkpoint_query`, `checkpoint_export`. query takes exactly branch (string or null), limit (1..200), cursor (string or null, at most 256), start_step (non-negative) and end_step (null or >= start). export takes only branch, start_step and end_step; branch null is the current branch. query is read-only and accepts an old generation; export needs the current generation and a healthy owner.
- With checkpoints on, `pin_particles`, `move_particles`, `release_particles` and `ride_particles` must go through begin/ready/update/end. v1 commands with checkpoints off use the direct path.
- `body_drag{body,position,quaternion}`: body is a model body label (non-empty, at most 256 printable characters). It can be an interaction action. `release_body_drag{}`, `articulation_info{}` and `joint_torques{}` have no fields.
- `robot_fk` and `robot_ik` are read-only kinematics for the student. They run on a private model of the instance, take and return base-frame poses, and change neither targets nor state.

## Visual data and transport

`ars.editor-request.v1` (`visual.validate_request`) holds schema, id, session_id, kind and the field of that kind (command, edit, view or reload). kind is acquire, release, command, scene, project_edit, view or scene_reload. `project_edit` uses entity, position, base_revision (64 characters) and generation; it is not a physics command. `scene_reload` takes only `reload`: `carry` (`unchanged`, the default, or `none`) and `expected_config_sha256` (or null); its receipt is `ars.scene-reload.v1`, see [editor](../../../front/editor/INTERFACES.md). One message is at most 64 KiB (`MAX_MESSAGE`). Each WebSocket connection has its own WorkerClient; a reconnect does not take control automatically. The page camera and visibility switches are not written to the project.

`ars.visual-manifest.v2` holds session_id, manifest_id, header, sections, pages, budgets, resource_count and resource_bytes. `ars.visual-page.v2` holds index, manifest_id and records. Resources are raw little-endian arrays of `<f4` or `<u4`, bound by shape, bytes, sha256 and resource_id (the SHA-256 of the canonical layout metadata). They are not base64 and not compressed.

Fixed budgets (`LOAD_BUDGETS`): page 128 KiB, manifest 32 MiB, one resource 128 MiB, scene 512 MiB, disk cache 1 GiB, one response 1 MiB, state 8 MiB, raw arrays in the browser 192 MiB, 4 parallel downloads, at most 32 MiB of responses in flight. Startup continues as long as there is progress, at most 7200 s (`app/runtime/session/startup_wait.py`); 60 s without progress shows a notice; one resource has 30 s. Extra browser, GPU and physics process memory comes on top.

The worker scene message is v1 with a line limit of 8 MiB (`wire.MAX_LINE`, error `WIRE_LIMIT_EXCEEDED`). The editor hello is v2; another version returns `PROTOCOL_UNSUPPORTED`. Asking for visual data that was not requested at start returns `UNAVAILABLE`/`VISUAL_PUBLICATION_NOT_REQUESTED`. Read-only editor camera poses are the channel state.cameras v1 / camera_poses, see the [runtime interface](../../../app/runtime/INTERFACES.md).

## Interface

```text
# commands.py
request_id(value); Command.from_dict(value); [property] Command.payload; Command.to_dict()
# visual.py
validate_request(value, session_id); validate_position_edit(value)
# wire.py
WireError(code, *, received_bytes=0, encoded_bytes=None); encode(value); decode(line)
```

Tests: [`tests/unit/test_commands.py`](../../../../../tests/unit/test_commands.py)
