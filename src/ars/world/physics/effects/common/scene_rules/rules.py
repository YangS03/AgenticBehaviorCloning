"""Axial release rules and the object behaviour sidecar (the physics effect SCENE_RULES)."""
import math

import numpy as np

from ars.base.contracts.physics.effects import SCENE_RULES, Effect
from ars.base.contracts.scene.rules import resolve, unwrap_delta


def multiply(a, b):
    x,y,z,w = a
    X,Y,Z,W = b
    return (w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z)


def inverse(q):
    return (-q[0],-q[1],-q[2],q[3])


def relative(poses, parent, child):
    q = poses[child,3:].tolist()
    return q if parent < 0 else multiply(inverse(poses[parent,3:].tolist()), q)


class SceneRules(Effect):
    """Legacy axial release rules plus the object behaviour sidecar (ars.world.physics.effects.common.scene_rules.behavior): one host step slot."""
    info = SCENE_RULES

    def __init__(self, execution):
        self.execution = execution
        from ars.base.sim.solvers import mujoco_solver
        self.model, self.solver, self.config = model, solver, config = (
            execution.model, mujoco_solver(execution.solver), execution.config)
        children = model.joint_child.numpy()
        self.bindings = []
        labels = list(model.mujoco.equality_constraint_label) if model.mujoco.equality_constraint_count else []
        mapping = solver.mjc_eq_to_newton_eq.numpy()[0] if labels else None
        poses = model.body_q.numpy()
        for c in config.constraints:
            joint = resolve(model.joint_label, c.joint)
            parent = -1 if c.parent == 'world' else resolve(model.body_label, c.parent)
            rows = [labels.index(c.id+'/'+str(i)) for i in range(2)]
            eq = np.flatnonzero(np.isin(mapping, rows))
            child = int(children[joint])
            reference = inverse(relative(poses, parent, child))
            self.bindings.append((c, parent, child, eq, reference))
        self.rule_bindings = [next(i for i,(c,*_) in enumerate(self.bindings) if c.id == r.release) for r in config.rules]
        self.angles = np.zeros((len(self.bindings), 2), dtype=np.float64)
        self.fired = np.full(len(config.rules), -1, dtype=np.int64)
        self.behavior = None
        if config.behavior is not None:
            from ars.world.physics.effects.common.scene_rules.behavior import Behavior
            releases = {p.name: execution.solver.pbf.measures.emitters[p.name]
                        for p in config.particles if p.fill.release_body}
            self.behavior = Behavior(model, solver, config, labels, mapping, releases)
        self.clutches = []
        if config.behavior and config.behavior.layer_clutches:
            from ars.world.physics.effects.common.scene_rules.layer_clutch import Clutch
            from ars.world.physics.effects.common.scene_rules.floating_clutch import FloatingClutch
            self.clutches = [Clutch(model, c) if c.core is None else FloatingClutch(model, c)
                             for c in config.behavior.layer_clutches]
            # Every substep the clutches project the cubie state onto their lattice motion (a rigid constraint).
            self.exchange_substeps = 1
            self.exchange_projects = True
            self.exchange_graph = True
        self.initial_active = solver.mjw_data.eq_active.numpy().copy()
        self.restart(model.body_q.numpy())

    def angle(self, poses, binding):
        c, parent, child, _, reference = binding
        q = multiply(relative(poses, parent, child), reference)
        return 2*math.atan2(sum(q[i]*c.axis[i] for i in range(3)), q[3])

    def reset(self, states):
        self.restart(self.execution.initial_state.body_q.numpy())

    def carry_from(self, previous, mapping):
        for (name, dest), (_, source) in zip(self.arrays(), previous.arrays(), strict=True):
            if name == 'behavior.wrench':
                dest.assign(mapping.wrenches(source.numpy()))
            else:
                dest[:] = source

    def restart(self, poses):
        for i, binding in enumerate(self.bindings):self.angles[i] = (self.angle(poses,binding), 0.)
        self.fired.fill(-1)
        for clutch in self.clutches:clutch.reset()
        if self.behavior is not None:self.behavior.reset(self.execution.control)
        self.solver.mjw_data.eq_active.assign(self.initial_active)
        if self.solver.use_mujoco_cpu:self.solver.mj_data.eq_active[:] = self.initial_active[0]

    def step(self, state, step, control=None):
        active = None
        if not all(s >= 0 for s in self.fired):
            poses = state.body_q.numpy()
            for i, binding in enumerate(self.bindings):
                angle = self.angle(poses, binding)
                self.angles[i,1] += unwrap_delta(angle, self.angles[i,0])
                self.angles[i,0] = angle
            for i, rule in enumerate(self.config.rules):
                binding = self.rule_bindings[i]
                if self.fired[i] < 0 and self.angles[binding,1] >= rule.gte:
                    if active is None:active = self.solver.mjw_data.eq_active.numpy()
                    active[0,self.bindings[binding][3]] = False
                    self.fired[i] = step
        if self.behavior is not None:
            changed = self.behavior.step(state, control, step,
                                         lambda: active if active is not None else self.solver.mjw_data.eq_active.numpy())
            if changed is not None:active = changed
        if active is not None:
            self.solver.mjw_data.eq_active.assign(active)
            if self.solver.use_mujoco_cpu:self.solver.mj_data.eq_active[:] = active[0]

    def events(self):
        events = [dict(rule_id=r.id, step=int(s)) for r,s in zip(self.config.rules,self.fired) if s >= 0]
        if self.behavior is not None and self.behavior.fits is not None:events += self.behavior.fits.events()
        return events

    def arrays(self):
        pairs = [('rules.angles', self.angles), ('rules.fired', self.fired)]
        if self.behavior:
            pairs.append(('behavior.state', self.behavior.values))
            if self.behavior.speed_index:
                pairs.extend([('behavior.speeds', self.behavior.speeds), ('behavior.applied_speeds', self.behavior.applied_speeds)])
            if self.behavior.wrench is not None:
                pairs.extend([('behavior.wrench', self.behavior.wrench), ('behavior.wrench_active', self.behavior.wrench_active)])
            if self.behavior.mechanisms is not None:
                pairs.append(('behavior.ratchet_stops', self.behavior.mechanisms.stops))
            if self.behavior.fits is not None:
                pairs.append(('behavior.fits', self.behavior.fits.log))
            if self.behavior.threads is not None:
                pairs.append(('behavior.threads', self.behavior.threads.rules.state))
        for clutch in self.clutches:
            prefix = "behavior." + clutch.spec.id
            pairs.extend([(prefix+".basis", clutch.basis), (prefix+".motion", clutch.motion)])
            if clutch.slack is not None:pairs.append((prefix+".slack", clutch.slack))
        return pairs

    def states(self):
        states = self.behavior.states() if self.behavior is not None else {}
        for clutch in self.clutches:states.update(clutch.states())
        return states

    def exchange_bodies(self):
        return np.concatenate([clutch.written() for clutch in self.clutches]) if self.clutches else ()

    def exchange(self, state, dt, index, count):
        for clutch in self.clutches:clutch.exchange(state, dt, self.execution.state_1)

    def before_substep(self, state, dt):
        if self.behavior is not None and self.behavior.wrench is not None:self.behavior.add_wrench(state)

    def after_control(self, state, dt):
        self.step(state, self.execution.step_count+1, self.execution.control)

    def snapshot(self):
        result = {'rule_events': self.events()}
        if self.config.behavior is not None:result['object_states'] = self.states()
        return result
