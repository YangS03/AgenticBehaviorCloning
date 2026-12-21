"""Control snapshot adapters. Restores never call inverse kinematics or step physics."""
from copy import deepcopy

REVERSIBLE = {'tcp_target', 'actuators', 'targets', 'rigid_drag', 'body_drag', 'move_particles', 'static_position'}


def target(name, payload):
    if name in {'tcp_target', 'actuators', 'joint_positions'}: return {'kind':'robot', 'entity':payload['instance'], **({'tcp':payload['tcp']} if 'tcp' in payload else {})}
    if name == 'targets': return {'kind':'effector', 'entity':payload['effector_id'], **({'world_id':payload['world_id']} if 'world_id' in payload else {})}
    if name == 'rigid_drag': return {'kind':'rigid', 'entity':payload['body']}
    if name == 'body_drag': return {'kind':'link', 'entity':payload['body']}
    if name in {'move_particles','pin_particles','release_particles','ride_particles'}: return {'kind':'region', 'entity':payload['entity'], 'set':payload['set']}
    if name == 'static_position': return {'kind':'static', 'entity':payload['entity']}
    raise ValueError('unsupported reversible control')


class ControlTargets:
    def __init__(self, service): self.service = service

    def capture(self, key):
        execution = self.service.execution
        kind, entity = key['kind'], key['entity']
        if kind == 'robot':
            robot = next((r for r in execution.snapshot().get('model_robots', []) if r['instance'] == entity), None)
            if robot is None: raise ValueError('robot control snapshot unavailable')
            goal = deepcopy(self.service._tcp_goals.get(entity))
            if goal is not None:
                goal.pop('request_id', None)
                for frame in goal.get('frames', {}).values(): frame.pop('request_id', None)
            limits = execution.robots.actuator_effort_limits(entity)
            values = dict(robot['inputs'])
            from ars.world.physics.control.stack import control_stack_of
            if (stack := control_stack_of(execution)) is not None and stack.owned(entity):
                # Stack-driven actuators: the commanded joint_target waypoint (restored as a waypoint, never a jump).
                joints = stack.joints(entity)
                values.update(zip(joints.names, map(float, joints.target_numpy())))
            return {'values':values, 'tcp_goal':goal, 'effort_limits':limits}
        if kind == 'effector':
            if 'world_id' in key and not hasattr(execution, 'world_generations'):
                raise ValueError('world_id requires a multi-world execution')
            snapshot =execution.snapshot(world_id=key['world_id']) if 'world_id' in key else execution.snapshot()
            item = next((r for r in snapshot.get('effectors', []) if r['id'] == entity), None)
            if item is None: raise ValueError('effector control snapshot unavailable')
            return {'values':item['targets']}
        if kind == 'static': return {'position':execution.static_positions()[entity][:3]}
        if kind == 'link':
            # One link drag at a time: a target held on another body reads as "not held" here.
            item = execution.body_drag_state()
            return {'pose':item['target'] if item is not None and item['body'] == entity else None}
        if kind == 'rigid':
            item = next(r for r in execution.rigid_drag_state() if r['body'] == entity)
            if not item['active']:
                if getattr(execution,'checkpoints_enabled',False):return {'pose':None}
                raise ValueError('establish rigid constraint before beginning transaction')
            return {'pose':item['target']}
        item = execution.particle_boundary('inspect', entity, key['set'])
        if not execution.checkpoints_enabled and (not item['active'] or item['fixed']): raise ValueError('region constraint unavailable')
        substeps = execution.config.host.substeps if execution.config.host else execution.config.substeps
        snapshot={'pose':item['target'], 'steps':max(1, round(item['progress'][1] / substeps))}
        if execution.checkpoints_enabled:snapshot.update(active=item['active'],fixed=item['fixed'])
        return snapshot

    def restore(self, record, value):
        execution = self.service.execution
        if record['generation'] != execution.generation or record['segment'] != self.service.history.segment:
            raise ValueError('history target identity expired')
        key = record['target']
        current = self.capture(key)
        kind, entity = key['kind'], key['entity']

        def write(snapshot):
            if kind == 'robot':
                # Only channels actually changed by this transaction are restored.
                channels = {k:v for k,v in snapshot['values'].items()
                    if record['before']['values'][k] != record['after']['values'][k]}
                before,after = (record[k].get('effort_limits',{}) for k in ('before','after'))
                changed_limits = {n for n in before.keys()|after.keys() if before.get(n)!=after.get(n)}
                channels.update({n:snapshot['values'][n] for n in changed_limits})
                if channels: execution.robots.set_actuator_controls(entity, channels, generation=execution.generation)
                for name,limits in snapshot.get('effort_limits',{}).items():
                    if name in channels:
                        from ars.world.physics.probes.actuator_effort import EffortCap
                        execution.robots.set_actuator_effort_cap(entity,name,EffortCap(execution,entity,name),limits)
                goal = snapshot['tcp_goal']
                if goal is None: self.service._tcp_goals.pop(entity, None)
                else: self.service._tcp_goals[entity] = deepcopy(goal)
            elif kind == 'effector': execution.robots.set_joint_targets(entity, snapshot['values'], generation=execution.world_generations[key['world_id']] if 'world_id' in key else execution.generation, **({'world_id':key['world_id']} if 'world_id' in key else {}))
            elif kind == 'static': execution.set_static_position(entity, snapshot['position'], generation=execution.generation)
            elif kind == 'link':
                held = execution.body_drag_state()
                if snapshot['pose'] is not None: execution.drag_body(entity, snapshot['pose'][:3], snapshot['pose'][3:], generation=execution.generation)
                elif held is not None and held['body'] == entity: execution.release_body()
            elif kind == 'rigid': execution.drag_rigid(entity, snapshot['pose'][:3], snapshot['pose'][3:], generation=execution.generation)
            else: execution.particle_boundary('move', entity, key['set'], generation=execution.generation,
                position=snapshot['pose'][:3], quaternion=snapshot['pose'][3:], steps=snapshot['steps'])
        try: write(value)
        except Exception:
            write(current)
            raise
