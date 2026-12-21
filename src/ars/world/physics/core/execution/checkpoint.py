"""Native Newton state/control arrays (namespace `native`) and the
Execution's own clocks, health publication and TCP intents (namespace `runtime`)."""
import hashlib
import json
from inspect import getfile
from pathlib import Path

import newton
import numpy as np
import warp as wp

from ars.base.contracts.checkpoint import Field
from ars.base.contracts.physics.effects import effect
from ars.base.sim.checkpoint.composer import ArrayProvider, json_field, read_json, saved_array

STATE_FIELDS = ('body_q', 'body_qd', 'body_f', 'joint_q', 'joint_qd',
                'tendon_segment_rest_length', 'tendon_segment_attachment_l_local',
                'tendon_segment_attachment_r_local', 'tendon_guide_active', '_tendon_initialized', '_tendon_rebaseline')
CONTROL_FIELDS = ('joint_f', 'joint_target_q', 'joint_target_qd', 'joint_act', 'particle_target_q',
                  'tri_activations', 'tet_activations', 'muscle_activations')
STATE_ABSENT = ('particle_q', 'particle_qd', 'particle_f', '_deprecated_body_q_prev',
                'body_qdd', 'body_parent_f')
# Audited newton.solvers.SolverXPBD source; its instance fields and parameters are checked by the composer.
# Newton 1.9, reviewed against 1.7: the velocity-from-position-delta path and the retained contact impulse/dt are
# gone; the new per-step scratch (_particle_inv_mass_eff, contact gather) is rewritten each step. The one new carried
# state is the tendon material/routing state held on the solver (TendonStateMixin), which checkpoints do not
# capture, so models with tendons are refused.
XPBD_SOURCE = 'f5a68f0faa83488bc6535373e6cc7af22d084afa6e14d0a72f4eda3bbd25f8c3'
# Backend modules whose state meaning this file pins (pin-coverage test, tests/unit/test_checkpoint_providers.py).
PINNED = frozenset({'newton'})


def _known_arrays(obj, names, prefix, *, mujoco_control=False, model=None, unused=()):
    absent = STATE_ABSENT if prefix.startswith('native.state.') else ()
    extra = []
    for name, value in vars(obj).items():
        if name == 'mujoco' and mujoco_control:
            if set(vars(value)) != {'_name','_deprecated_aliases','ctrl'} or value._name != 'mujoco' or value._deprecated_aliases:
                raise ValueError('unadapted checkpoint namespace: ' + prefix + name)
            if not isinstance(value.ctrl, wp.array):
                raise ValueError('unadapted MuJoCo control buffer')
            extra.append((prefix+'mujoco.ctrl', value.ctrl))
        elif name == '_attribute_frequency' and model is not None:
            expected = {key: spec.frequency for key, spec in model._iter_attribute_specs()
                        if spec.assignment == model.AttributeAssignment.CONTROL or key in vars(obj)}
            if value != expected:
                raise ValueError('control attribute frequencies changed')
        elif name in unused:
            continue
        elif name in names:
            if value is not None and not isinstance(value, (wp.array, np.ndarray)):
                raise ValueError('unadapted checkpoint field type: ' + prefix + name)
        elif name not in absent or value is not None:
            # Unknown scalars, dictionaries and plugin namespaces are state too.
            raise ValueError('unadapted checkpoint field: ' + prefix + name)
    missing = set(names) - vars(obj).keys()
    if missing:
        raise ValueError('missing checkpoint fields: ' + prefix + ','.join(sorted(missing)))
    return [(prefix + name, getattr(obj, name)) for name in names if getattr(obj, name) is not None] + extra


class NativeCheckpoint(ArrayProvider):
    """Newton State/Control buffers, base drives, scene rules and rigid draggers of one Execution."""
    namespace = 'native'
    version = 'ars.native-checkpoint.v3'

    def __init__(self, execution, *, particles, unused_state=()):
        """unused_state: State namespaces a solver allocates but never reads (named by its provider)."""
        self.e = execution
        self.particles = particles
        self.unused_state = tuple(unused_state)
        self.xpbd = None
        if execution.config.solver == 'xpbd':
            self.xpbd = hashlib.sha256(Path(getfile(newton.solvers.SolverXPBD)).read_bytes()).hexdigest()
            if self.xpbd != XPBD_SOURCE:
                raise RuntimeError('XPBD checkpoint source fingerprint mismatch')
            if execution.model.tendon_count:
                raise ValueError('XPBD checkpoints do not capture the solver-held tendon state; scene has tendons')

    def identity(self):
        return dict(solver=self.e.config.solver, xpbd_source=self.xpbd, particles=self.particles,
                    unused_state=list(self.unused_state))

    def arrays(self):
        e = self.e
        pairs = []
        if e._wheel_drives:pairs.append(('native.base.odometry_steps', e._odom_steps))
        for (world, robot), parked in sorted(e._parked.items()):
            pairs.append((f'native.base.{world}.{robot}.parked', parked))
        for (world, robot), drive in sorted(e._legged.items()):
            pairs.extend((f'native.base.{world}.{robot}.{name}', array) for name, array in drive.checkpoint_arrays())
        for key in sorted(e._wheel_drives):
            world, robot = key
            pairs.extend(((f'native.base.{world}.{robot}.odometry', e._odometry[key]),
                          (f'native.base.{world}.{robot}.twist', e._body_twists[key])))
        if (rules := effect(e, 'scene_rules')) is not None:pairs.extend(('native.' + name, value) for name, value in rules.arrays())
        scalars = ("particle_temperature",) if hasattr(e.state_0, "particle_temperature") else ()
        for i, state in enumerate((e.state_0, e.state_1)):
            pairs.extend(_known_arrays(state, STATE_FIELDS + scalars + (('particle_q','particle_qd','particle_f') if self.particles else ()), f'native.state.{i}.',
                                        unused=self.unused_state))
        pairs.extend(_known_arrays(e.control, CONTROL_FIELDS, 'native.control.', mujoco_control=e.config.solver == 'mujoco', model=e.model))
        for name, dragger in sorted(e._rigid_draggers.items()):
            for field in ('_body', '_target', '_mass', '_body_host', '_target_host', '_mass_host'):
                pairs.append((f'native.drag.{name}.{field}', getattr(dragger, field)))
        return pairs


class RuntimeCheckpoint:
    """Execution's own continuation values: published health row, substep clock and TCP intents."""
    namespace = 'runtime'
    version = 'ars.runtime-checkpoint.v3'

    def __init__(self, execution, *, health):
        self.e = execution
        self.health = health
        self.json_fields = frozenset(('runtime.run_health', 'runtime.tcp_goals') if health else ('runtime.tcp_goals',))

    def identity(self):
        return dict(health=self.health, substeps=self.e.config.substeps)

    def check_live(self):
        pass

    def capture(self):
        e = self.e
        fields = []
        if self.health:
            from ars.world.physics.core.execution.health import row_to_json
            # Keep publication independent of partial writes during restore/protection.
            publication = e._health_row()
            e._health.publication = publication
            fields.append(json_field('runtime.run_health', dict(row=row_to_json(publication), touched=e._health.touched.tolist(),
                                                                robot_touched=e._health.touched_instances())))
        clock = np.array([e._skipped_substeps, e._last_substep], dtype='<i8')
        fields.append(Field('runtime.substep_clock', (2,), '<i8', clock.tobytes()))
        fields.append(json_field('runtime.tcp_goals', e._tcp_goals))
        return tuple(fields)

    def validate(self, fields, step):
        expected = {'runtime.substep_clock', *self.json_fields}
        if set(fields) != expected:
            raise ValueError('checkpoint runtime fields differ: ' + ','.join(sorted(set(fields) ^ expected)))
        goals = read_json(fields, 'runtime.tcp_goals')
        if not isinstance(goals,dict) or set(goals)-{b.instance for b in self.e.model_bindings}:
            raise ValueError('checkpoint control context owner mismatch')
        clock = fields['runtime.substep_clock']
        if clock.dtype != '<i8' or clock.shape != (2,):
            raise ValueError('checkpoint substep clock layout mismatch')
        skipped, last = (int(v) for v in saved_array(clock))
        substeps = self.e.config.substeps
        if not (0 <= skipped <= step * substeps and 1 <= last <= substeps):
            raise ValueError('invalid checkpoint substep clock')
        if self.health:
            read_json(fields, 'runtime.run_health')

    def restore(self, fields, step):
        e = self.e
        e._tcp_goals.clear()
        e._tcp_goals.update(json.loads(fields['runtime.tcp_goals'].data))
        e.step_count = step
        e._skipped_substeps, e._last_substep = (int(v) for v in saved_array(fields['runtime.substep_clock']))
        if self.health:
            from ars.world.physics.core.execution.health import row_from_json
            health = json.loads(fields['runtime.run_health'].data)
            e._health.publication = row_from_json(health['row'])
            e._health.touched[:] = health['touched']
            e._health.robot_partners[:-1] = np.isin(e._health.instances, health.get('robot_touched', []))

    def ledger(self):
        rows = []
        if self.health:
            rows.append(dict(owner='runtime', field='runtime.run_health', semantics='published health row and contact history; no derived refresh',
                             shape=['bounded-variable'], dtype='|u1', phase='post-control', strategy='SAVE'))
        rows.append(dict(owner='runtime', field='runtime.tcp_goals', semantics='TCP intent metadata; no executable queue',
                         shape=['bounded-variable'], dtype='|u1', phase='post-control', strategy='SAVE'))
        rows.append(dict(owner='runtime', field='runtime.substep_clock',
                         semantics='substeps skipped by guarded early stops and the last control period (sim_time, wiping)',
                         shape=[2], dtype='<i8', phase='post-control', strategy='SAVE'))
        return rows
