"""Serializable commands shared by local callers and transport adapters."""
from dataclasses import dataclass
import hashlib
import json
import re
from ars.base.contracts.validate import object_fields, reject_graph, number, json_params


def request_id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',value):raise ValueError('invalid request_id')
    return value


def joint_delta(values):
    if not isinstance(values,dict) or not values:raise ValueError('joint delta requires a nonempty joint mapping (rad/m)')
    for name,value in values.items():
        if not isinstance(name,str) or not name or not number(value,'joint delta')>0:raise ValueError('joint delta must be positive')


CONTROLLER_PARAMS_BYTES=16384
CONTROLLER_OPTIONS={'path','observe','params','every','step_timeout_s','wall_s','robots','require_running','restricted','own_robot','arms'}


def controller_run(payload):
    """The envelope of `controller_run` (app/runtime/control/controller.py checks the observe specs and commands)."""
    source=payload.get('source')
    if not isinstance(source,str) or not 0<len(source.encode())<=65536:raise ValueError('controller source must be 1..65536 bytes')
    if payload.get('sha256')!=hashlib.sha256(source.encode()).hexdigest():raise ValueError('controller sha256 does not match its source')
    if type(payload.get('max_steps')) is not int or not 1<=payload['max_steps']<=100000:raise ValueError('controller max_steps must be 1..100000')
    if type(payload.get('every',1)) is not int or not 1<=payload.get('every',1)<=1000:raise ValueError('controller every must be 1..1000')
    for key,top in (('step_timeout_s',30),('wall_s',540)):
        if key in payload and not 0<number(payload[key],key)<=top:raise ValueError(f'controller {key} must be in (0, {top}]')
    if 'params' in payload:json_params(payload['params'],'controller params',limit=CONTROLLER_PARAMS_BYTES)
    observe=payload.get('observe',[])
    if not isinstance(observe,list) or len(observe)>16 or not all(isinstance(o,dict) for o in observe):raise ValueError('controller observe must be a list of at most 16 objects')
    robots=payload.get('robots',[])
    if not isinstance(robots,list) or not all(isinstance(r,str) for r in robots):raise ValueError('controller robots must be a list of instance names')
    if type(payload.get('restricted',False)) is not bool:raise ValueError('restricted must be a boolean')
    if 'own_robot' in payload:
        own=payload['own_robot']
        object_fields(own,{'base_pose','tcp'},'controller own_robot')
        if len(robots)!=1 or set(own)!={'base_pose','tcp'} or not isinstance(own['tcp'],str) or not isinstance(own['base_pose'],list) or len(own['base_pose'])!=7:
            raise ValueError('controller own_robot requires one robot, a tcp and a base_pose of 7 numbers')
        for value in own['base_pose']:number(value,'controller base_pose')
    if 'arms' in payload:
        arms=payload['arms']
        if not isinstance(arms,dict) or len(arms)<2 or 'own_robot' in payload:raise ValueError('controller arms must name at least two arms, without own_robot')
        for name,arm in arms.items():
            object_fields(arm,{'instance','base_pose','tcp','shared','actuators'},f'controller arm {name}')
            if (set(arm)!={'instance','base_pose','tcp','shared','actuators'} or arm['instance'] not in robots or not isinstance(arm['tcp'],str)
                    or type(arm['shared']) is not bool or not isinstance(arm['actuators'],list) or not isinstance(arm['base_pose'],list) or len(arm['base_pose'])!=7):
                raise ValueError('a controller arm needs one of the robots as instance, a tcp, shared, its actuators and a base_pose of 7 numbers')
            for value in arm['base_pose']:number(value,'controller base_pose')
    if type(payload.get('require_running',False)) is not bool:raise ValueError('controller require_running must be a boolean')
    if not isinstance(payload.get('path',''),str) or len(payload.get('path',''))>512:raise ValueError('controller path must be a string of at most 512 characters')


@dataclass(frozen=True)
class Command:
    request_id: str
    generation: int
    name: str
    payload_json: str
    schema: str = "ars.command.v1"

    @classmethod
    def from_dict(cls,value):
        reject_graph(value)
        object_fields(value,{'schema','request_id','generation','name','payload'},'command')
        if value.get('schema') not in {'ars.command.v1','ars.command.v2'}:raise ValueError('unsupported command schema')
        schema=value['schema']
        rid=request_id(value.get('request_id'));generation=value.get('generation')
        if type(generation) is not int or generation<0:raise ValueError('invalid generation')
        name=value.get('name');payload=value.get('payload',{})
        fields={'status':set(),'snapshot':set(),'step':{'count'},'reset':set(),'targets':{'effector_id','values'},'actuators':{'instance','values'},'joint_positions':{'instance','values'},'result':{'request_id'},'penetration':set(),'play':{'speed'},'pause':set(),'tcp_target':{'instance','position','quaternion'}}
        fields.update(rigid_drag={'body','position','quaternion'},release_rigid={'body'},release_all_rigids=set())
        fields.update(eval_speed={'instance'} | ({'fraction'} & set(payload) if isinstance(payload, dict) else set()), base_velocity={'instance'}, motors={'instance'}, enable_motors={'instance'} | ({'joints'} & set(payload) if isinstance(payload, dict) else set()), robot_model={'instance'}, robot_files={'instance','folder'}, robot_fk={'instance','tcp','q'}, robot_ik={'instance','tcp','target_pose_in_base','seed'}, hand_ik={'instance','targets'}, hand_contacts={'max_contacts'})
        if name == 'grasp_synthesize':
            fields[name] = {'object'} | (set(payload) & {'robot','instance','hand','fingers','approach_direction','keep_out','max_force','num_candidates','sim_verify','use_cache'}) if isinstance(payload, dict) else {'object'}
        if name == 'robot_fk' and 'base' in payload:
            fields[name].add('base')
            object_fields(payload['base'], {'x','y','yaw_deg'}, 'FK base')
            for key in ('x', 'y', 'yaw_deg'):
                number(payload['base'].get(key), key)
        if name == 'base_move':
            fields[name] = {'instance','target'} | (set(payload) & {'via','frame','speed','accel','tolerance','timeout_s','stall_window_s','on_contact'})
            if payload.get('frame','world') not in ('base','world') or payload.get('on_contact','stop') not in ('stop','report'):
                raise ValueError('invalid base frame or contact mode')
            for point in [payload['target'], *payload.get('via',[])]:
                object_fields(point, {'x','y','yaw_deg'}, 'base target')
                for k in ('x','y','yaw_deg'):
                    number(point.get(k), k)
            for field, units in [('speed',('lin_m_s','ang_deg_s')),('accel',('lin_m_s2','ang_deg_s2')),
                                 ('tolerance',('pos_m','yaw_deg'))]:
                limits = payload.get(field,{})
                object_fields(limits,set(units),field)
                for k,v in limits.items():
                    if number(v,k) <= 0: raise ValueError(k+' must be positive')
            for key in ('timeout_s', 'stall_window_s'):
                if key in payload and number(payload[key],key) <= 0: raise ValueError(f'{key} must be positive')
        fields.update(body_drag={'body','position','quaternion'},release_body_drag=set(),articulation_info=set(),frame_tree={'geoms'},joint_torques=set())
        fields.update(surface_state={'surface','mask'},contact_forces={'max_contacts'},contact_overrides=set(), cloth_state={'name','sets','leaves'})
        fields.update(robot_motion={'instance','tcp','targets','steps','max_step_delta'})
        # Exploration only (app/runtime/control/explore.py): labelled whole-scene snapshots; set_state is the debug-only,
        # physics-free state write (app/runtime/control/set_state.py).
        given=set(payload) if isinstance(payload,dict) else set()
        fields.update(explore_state={'action'} | ({'label'} & given), set_state={'instance','joints','base','bodies'} & given)
        fields.update(watch={'session','action'},controller_run=set(),host_state=set(),host_contacts={'entity'},ride_particles={'entity','set','body','local'})
        fields.update(pin_particles={'entity','set'},move_particles={'entity','set','position','quaternion','steps'},
                      release_particles={'entity','set'},particle_boundary={'entity','set'})
        fields.update(static_position={'entity','position'}, history=set(),
            interaction_begin={'transaction_id','action'}, interaction_update={'transaction_id','sequence','action'},
            interaction_end={'transaction_id'}, interaction_abort={'transaction_id'},
            undo={'expected_version'}, redo={'expected_version'}, scene_carry={'carry'})
        if value['schema']=='ars.command.v2':
            fields.update(observe_designated_cameras={'cameras'}, observe_lidar={'lidars'})
            fields.update(observe_cameras={'rig'}, checkpoint_capabilities=set(), checkpoint_restore={'path'}, checkpoint_save={'label'},
                          checkpoint_query={'branch','limit','cursor','start_step','end_step'},
                          checkpoint_export={'branch','start_step','end_step'})
        if name=='checkpoint_restore' and (not isinstance(payload.get('path'),str) or not payload['path']):raise ValueError('checkpoint path required')
        if name=='checkpoint_save' and not isinstance(payload.get('label'),str):raise ValueError('checkpoint label must be a string')
        if not isinstance(name,str) or name not in fields:raise ValueError('unsupported command')
        if name=='checkpoint_save' and 'expected_step' in payload:
            fields[name].add('expected_step')
            if type(payload['expected_step']) is not int or payload['expected_step']<0:
                raise ValueError('expected_step must be a nonnegative integer')
        if name == 'targets' and 'world_id' in payload:
            fields[name] = fields[name] | {'world_id'}
            if type(payload['world_id']) is not int or payload['world_id'] < 0:raise ValueError('invalid target world')
        if name=='reset':
            # start: a task's seeded start-state draw (base.contracts.scene.start_state), owner commands only
            fields[name] = {k for k in ('history', 'start') if k in payload}
            if 'history' in payload and payload['history']!='clear':raise ValueError("reset history must be 'clear'")
            if 'start' in payload:
                start = payload['start']
                if not isinstance(start, dict) or set(start) != {'spec', 'seed'} or type(start['seed']) is not int or start['seed'] < 0:
                    raise ValueError('reset start: {spec, seed} with a non-negative integer seed')
        def _check_target_force(tf):
            if isinstance(tf, dict):
                if not tf:raise ValueError('target_force mapping must be non-empty')
                for k, v in tf.items():
                    if not isinstance(k, str) or not k:raise ValueError('invalid target_force key')
                    if number(v, 'target_force.' + k) <= 0:raise ValueError('target_force must be positive')
            elif number(tf, 'target_force') <= 0:
                raise ValueError('target_force must be positive')

        def _check_hand_target(val, label):
            if isinstance(val, dict):
                if not val:raise ValueError(label + ' mapping must be non-empty')
                for k, v in val.items():
                    if not isinstance(k, str) or not k:raise ValueError('invalid ' + label + ' key')
                    if isinstance(v, dict):
                        if not v:raise ValueError(label + ' group mapping must be non-empty')
                        for sk, sv in v.items():
                            if not isinstance(sk, str) or not sk:raise ValueError('invalid ' + label + ' actuator key')
                            number(sv, f'{label}.{k}.{sk}')
                    else:
                        number(v, f'{label}.{k}')
            else:
                number(val, label)

        if name in ('actuators', 'tcp_target') and 'within_s' in payload:
            # The time the motion may take: a target farther than the speed limits allow is replaced by the point they reach.
            fields[name] = fields[name] | {'within_s'}
            if not 0 < number(payload['within_s'], 'within_s') <= 60:
                raise ValueError('within_s must be in (0,60]')
        if name=='actuators':
            fields[name] |= {'target_force','release_steps','ramp_steps','tcp'} & set(payload)
            if 'tcp' in payload and (not isinstance(payload['tcp'],str) or not payload['tcp'] or set(payload)&{'target_force','release_steps','ramp_steps'}):
                raise ValueError('actuators tcp names the arm the values belong to; it goes with plain targets')
            if 'target_force' in payload:
                _check_target_force(payload['target_force'])
            if 'release_steps' in payload and 'ramp_steps' in payload:
                raise ValueError('specify either ramp_steps or release_steps, not both')
            for skey in ('release_steps', 'ramp_steps'):
                if skey in payload and (type(payload[skey]) is not int or not 1<=payload[skey]<=10000):
                    raise ValueError(skey + ' must be in [1,10000]')
        if name == 'tcp_target' and 'smooth' in payload:
            fields[name].add('smooth')
            if type(payload['smooth']) is not bool:raise ValueError('invalid smooth flag')
        if name == 'tcp_target' and 'blend_steps' in payload:
            fields[name].add('blend_steps')
            if type(payload['blend_steps']) is not int or not 1 <= payload['blend_steps'] <= 10000:
                raise ValueError('invalid blend_steps')
        if name == 'tcp_target' and 'tcp' in payload:
            fields[name] = fields[name] | {'tcp'}
            if not isinstance(payload['tcp'], str) or not payload['tcp']: raise ValueError('invalid TCP identity')
        if name == 'tcp_target' and 'ik' in payload:
            # Only JSON parameters for the robot's declared objective travel on the wire, never code or paths; the optional
            # max_residual_m (m) refuses a solution whose position residual exceeds it.
            fields[name] = fields[name] | {'ik'}
            object_fields(payload['ik'],{'params','max_residual_m','max_joint_delta'},'tcp_target ik')
            if not payload['ik']:raise ValueError('tcp_target ik requires params or max_residual_m')
            if 'max_joint_delta' in payload['ik']:joint_delta(payload['ik']['max_joint_delta'])
            if 'params' in payload['ik']:json_params(payload['ik']['params'],'tcp_target ik params',limit=4096)
            if 'max_residual_m' in payload['ik'] and not number(payload['ik']['max_residual_m'],'tcp_target ik max_residual_m')>0:
                raise ValueError('tcp_target ik max_residual_m must be positive')
        if name in ('robot_ik', 'robot_motion'):
            fields[name] |= set(payload) & {'include_base', 'base_bounds', 'base_weight'}
            if 'include_base' in payload and type(payload['include_base']) is not bool:
                raise ValueError('include_base must be boolean')
            if 'base_bounds' in payload:
                bounds = payload['base_bounds']
                object_fields(bounds, {'x','y','yaw_deg'}, 'world base bounds')
                for k in ('x','y','yaw_deg'):
                    pair = bounds.get(k)
                    if not isinstance(pair,list) or len(pair)!=2 or number(pair[0],k)>number(pair[1],k):
                        raise ValueError('expected ordered world base bounds')
            if 'base_weight' in payload and number(payload['base_weight'],'base_weight') < 0:
                raise ValueError('negative base weight')
        if name in {'robot_ik','robot_motion'}:
            optional={'scene_avoidance','max_joint_delta'} if name=='robot_ik' else {'stop_if'}
            fields[name] |= optional & set(payload)
        if name=='robot_ik' and 'scene_avoidance' in payload and type(payload['scene_avoidance']) is not bool:
            raise ValueError('scene_avoidance must be boolean')
        if name=='robot_ik' and 'max_joint_delta' in payload:joint_delta(payload['max_joint_delta'])
        if name=='robot_motion':
            if 'settle' in payload:
                fields[name].add('settle')
                if type(payload['settle']) is not bool:raise ValueError('invalid settle flag')
            if 'target_force' in payload:
                fields[name].add('target_force')
                _check_target_force(payload['target_force'])
            if not isinstance(payload.get('instance'),str) or not payload['instance']:raise ValueError('invalid instance')
            if 'waypoint' in payload:
                if not isinstance(payload.get('tcp'),str) or not payload['tcp']:raise ValueError('invalid tcp')
                fields[name] -= {'targets','steps','max_step_delta'}
                fields[name].add('waypoint')
                if 'monitor_continuation' in payload:
                    fields[name].add('monitor_continuation')
                    request_id(payload['monitor_continuation'])
                fields[name] |= {'following','continuation'} & set(payload)
                following = payload.get('following', [])
                if not isinstance(following,list) or len(following)>31:raise ValueError('invalid following waypoints')
                if 'continuation' in payload:request_id(payload['continuation'])
                for w in [payload['waypoint'], *following]:
                    object_fields(w, {'pose','speed','tolerance_m','tolerance_rad','gripper','hand','target_force','scene_avoidance','allow_contacts'}, 'waypoint')
                    pairs = w.get('allow_contacts', [])
                    if not isinstance(pairs, list) or any(not isinstance(pair, list) or len(pair) != 2 or
                            not all(isinstance(label, str) and label for label in pair) for pair in pairs):
                        raise ValueError('allow_contacts expects [link, body] pairs')
                    pose = w.get('pose')
                    if not isinstance(pose,list) or len(pose)!=7:raise ValueError('expected world TCP pose')
                    for v in pose:number(v,'waypoint pose')
                    if not any(pose[3:]):raise ValueError('zero quaternion')
                    for key in ('speed','tolerance_m','tolerance_rad'):
                        if key in w and number(w[key],key)<=0:raise ValueError(key+' must be positive')
                    if 'gripper' in w:_check_hand_target(w['gripper'],'gripper')
                    if 'hand' in w:_check_hand_target(w['hand'],'hand')
                    if 'target_force' in w:_check_target_force(w['target_force'])
                    if type(w.get('scene_avoidance',True)) is not bool:raise ValueError('invalid scene_avoidance')
            else:
                if 'tcp' in payload and payload['tcp'] is not None:
                    if not isinstance(payload['tcp'],str) or not payload['tcp']:raise ValueError('invalid tcp')
                else:
                    fields[name].discard('tcp')
                targets=payload.get('targets')
                if not isinstance(targets,dict) or not targets:raise ValueError('targets must be a non-empty mapping')
                flat_keys = set()
                nested = any(isinstance(v, dict) for v in targets.values())
                for key, v in targets.items():
                    if not isinstance(key, str) or not key:raise ValueError('invalid target key')
                    if isinstance(v, dict):
                        if not v:raise ValueError('group target mapping must be non-empty')
                        for sk, sv in v.items():
                            if not isinstance(sk, str) or not sk:raise ValueError('invalid target joint key')
                            number(sv, 'joint target')
                            flat_keys.add(sk)
                    else:
                        number(v, 'joint target')
                        flat_keys.add(key)
                msd = payload.get('max_step_delta')
                if isinstance(msd, (int, float)) and not isinstance(msd, bool):
                    if number(msd, 'max_step_delta') <= 0:raise ValueError('max_step_delta must be positive')
                else:
                    joint_delta(msd)
                    if not nested and set(msd) != set(targets) and not (set(msd) <= (flat_keys | set(targets))):
                        raise ValueError('targets and max_step_delta must name the same joints')
                    if not nested and set(msd) != set(targets):
                        raise ValueError('targets and max_step_delta must name the same joints')
                if type(payload.get('steps')) is not int or not 1<=payload['steps']<=10000:raise ValueError('motion steps must be in [1,10000]')
        if name in ('tcp_target','robot_motion'):
            from ars.base.contracts.protocol.motion import validate_options
            fields[name] |= {'observe','stop_if'} & set(payload)
            validate_options(payload)
            if name=='tcp_target' and ('observe' in payload or 'stop_if' in payload):
                fields[name].add('steps')
                if type(payload.get('steps')) is not int or not 1<=payload['steps']<=10000:
                    raise ValueError('guarded TCP motion requires 1..10000 steps')
        if name=='watch':
            # Watcher specs are checked by the worker's StepWatch; here only the envelope.
            fields[name]={'session','action'}|({'watchers'} if payload.get('action')=='set' else set())
            if type(payload.get('session')) is not int or payload.get('action') not in {'set','read'}:raise ValueError('invalid watch command')
            if payload.get('action')=='set' and not isinstance(payload.get('watchers'),list):raise ValueError('watch set requires a watcher list')
        if name=='controller_run':
            controller_run(payload)
            fields[name]={'source','sha256','max_steps'}|(set(payload)&CONTROLLER_OPTIONS)
        if name=='hand_ik':
            if not isinstance(payload.get('instance'), str) or not payload['instance']:
                raise ValueError('invalid instance')
            if not isinstance(payload.get('targets'), dict) or not payload['targets']:
                raise ValueError('hand_ik targets must be a non-empty mapping')
            fields[name] |= set(payload) & {'wrist','frame','seed','max_joint_delta','scene_avoidance','ignore_bodies'}
            if 'frame' in payload and payload['frame'] not in ('base', 'world'):
                raise ValueError("hand_ik frame must be 'base' or 'world'")
            if 'scene_avoidance' in payload and type(payload['scene_avoidance']) is not bool:
                raise ValueError('invalid scene_avoidance')
            if 'ignore_bodies' in payload and (not isinstance(payload['ignore_bodies'], list) or not all(isinstance(b, str) for b in payload['ignore_bodies'])):
                raise ValueError('ignore_bodies must be a list of strings')
        if name=='hand_contacts':
            fields[name] |= set(payload) & {'instance','object'}
            if 'instance' in payload and payload['instance'] is not None and (not isinstance(payload['instance'], str) or not payload['instance']):
                raise ValueError('invalid instance')
            if 'object' in payload and payload['object'] is not None and (not isinstance(payload['object'], str) or not payload['object']):
                raise ValueError('invalid object')
            if type(payload['max_contacts']) is not int or not 1<=payload['max_contacts']<=4096:
                raise ValueError('max_contacts must be in [1,4096]')
        if name=='contact_forces':
            fields[name] |= set(payload) & {'robot','object'}
            if 'robot' in payload and payload['robot'] is not None and (not isinstance(payload['robot'], str) or not payload['robot']):
                raise ValueError('invalid robot')
            if 'object' in payload and payload['object'] is not None and (not isinstance(payload['object'], str) or not payload['object']):
                raise ValueError('invalid object')
        object_fields(payload,fields[name],name)
        if set(payload)!=fields[name]:raise ValueError('missing command payload fields')
        if name in {'checkpoint_query','checkpoint_export'}:
            if payload['branch'] is not None:request_id(payload['branch'])
            start,end=payload['start_step'],payload['end_step']
            if type(start) is not int or start<0 or (end is not None and (type(end) is not int or end<start)):
                raise ValueError('invalid checkpoint interval')
            if name=='checkpoint_query':
                if type(payload['limit']) is not int or not 1<=payload['limit']<=200:raise ValueError('invalid checkpoint page limit')
                if payload['cursor'] is not None and (not isinstance(payload['cursor'],str) or len(payload['cursor'])>256):raise ValueError('invalid checkpoint cursor')
        if name.startswith('interaction_'):
            request_id(payload['transaction_id'])
            if name in {'interaction_begin','interaction_update'}:
                action=payload['action']
                object_fields(action,{'name','payload'},'interaction action')
                if not isinstance(action.get('name'),str) or action.get('name') not in {'tcp_target','actuators','joint_positions','targets','rigid_drag','body_drag','move_particles','pin_particles','release_particles','ride_particles','static_position'}:
                    raise ValueError('unsupported interaction action')
                if action['name'] in {'pin_particles','release_particles','ride_particles'} and value['schema']!='ars.command.v2':
                    raise ValueError('particle boundary transactions require ars.command.v2')
                cls.from_dict(dict(schema='ars.command.v1',request_id=rid,generation=generation,**action))
                if {'target_force','release_steps','ramp_steps','stop_if','observe'} & action['payload'].keys():
                    raise ValueError('finite motion and gripper effort require a standalone command')
            if name=='interaction_update' and (type(payload['sequence']) is not int or payload['sequence']<0):
                raise ValueError('invalid input sequence')
        if name in {'undo','redo'} and (type(payload['expected_version']) is not int or payload['expected_version']<0):
            raise ValueError('invalid history version')
        if name=='static_position':
            from ars.base.contracts.validate import identifier, vector
            identifier(payload['entity']);vector(payload['position'],3,'static.position')
        if name=='scene_carry':
            from ars.base.contracts.scene.reload import validate_carry
            validate_carry(payload['carry'])
        if name=='contact_forces' and (type(payload['max_contacts']) is not int or not 1<=payload['max_contacts']<=4096):
            raise ValueError('max_contacts must be in [1,4096]')
        if name=='step' and (type(payload['count']) is not int or not 1<=payload['count']<=10000):raise ValueError('step count must be in [1,10000]')
        if name=='play' and not .1<=number(payload['speed'],'play speed')<=4:raise ValueError('play speed must be in [0.1,4]')
        if name=='observe_designated_cameras':
            from ars.base.contracts.render.camera import camera_names
            camera_names(payload['cameras'])
        if name=='observe_lidar':
            from ars.base.contracts.validate import identifier
            lidars=payload['lidars']
            if not isinstance(lidars,list) or len(set(lidars))!=len(lidars):raise ValueError('lidars must list distinct names (empty: all)')
            for lidar in lidars:identifier(lidar)
        if name=='observe_cameras':
            from ars.base.contracts.render.camera import CameraRig
            CameraRig.from_dict(payload['rig'])
        if name == 'eval_speed' and 'fraction' in payload and not 0 < number(payload['fraction'], 'fraction') <= 1:
            raise ValueError('invalid speed fraction')
        if name == 'grasp_synthesize':
            from ars.base.contracts.validate import vector
            if not isinstance(payload.get('object'), str) or not payload['object'].strip(): raise ValueError('invalid object')
            for opt_str in ('robot', 'instance', 'hand'):
                if opt_str in payload and payload[opt_str] is not None and (not isinstance(payload[opt_str], str) or not payload[opt_str].strip()):
                    raise ValueError(f'invalid {opt_str}')
            if 'fingers' in payload and payload['fingers'] is not None:
                if not isinstance(payload['fingers'], list) or len(payload['fingers']) < 2 or not all(isinstance(f, str) and f.strip() for f in payload['fingers']):
                    raise ValueError('fingers must be a list of at least 2 finger names')
            if 'approach_direction' in payload and payload['approach_direction'] is not None:
                vec = vector(payload['approach_direction'], 3, 'approach_direction')
                if sum(v*v for v in vec) < 1e-12: raise ValueError('approach_direction must be non-zero')
            if 'keep_out' in payload and payload['keep_out'] is not None:
                if not isinstance(payload['keep_out'], list) or not all(isinstance(r, dict) for r in payload['keep_out']):
                    raise ValueError('keep_out must be a list of region objects')
            if 'max_force' in payload and payload['max_force'] is not None and number(payload['max_force'], 'max_force') <= 0:
                raise ValueError('max_force must be positive')
            if 'num_candidates' in payload and (type(payload['num_candidates']) is not int or not 1 <= payload['num_candidates'] <= 20):
                raise ValueError('num_candidates must be an integer in [1, 20]')
            for opt_bool in ('sim_verify', 'use_cache'):
                if opt_bool in payload and type(payload[opt_bool]) is not bool: raise ValueError(f'{opt_bool} must be boolean')
        if name in {'robot_fk','robot_ik'}:
            from ars.base.contracts.validate import vector
            if not isinstance(payload['instance'],str) or not payload['instance']:raise ValueError('invalid instance')
            if not isinstance(payload['tcp'],str) or not payload['tcp']:raise ValueError('invalid TCP identity')
            key='q' if name=='robot_fk' else 'seed'
            values=payload[key]
            if values is not None or key=='q':
                if not isinstance(values,list) or not values:raise ValueError(key+' must be a nonempty joint vector')
                for value in values:number(value,key)
            if name=='robot_ik':
                pose=vector(payload['target_pose_in_base'],7,'target_pose_in_base')
                if abs(sum(v*v for v in pose[3:])-1)>1e-5:raise ValueError('TCP quaternion must be normalized xyzw')
        if name=='tcp_target':
            if not isinstance(payload['instance'],str) or not payload['instance']:raise ValueError('invalid instance')
            for key,length in [('position',3),('quaternion',4)]:
                if not isinstance(payload[key],list) or len(payload[key])!=length:raise ValueError('invalid TCP '+key)
                for value in payload[key]:number(value,'TCP '+key)
            if abs(sum(v*v for v in payload['quaternion'])-1)>1e-5:raise ValueError('TCP quaternion must be normalized xyzw')
        if name in {"actuators","joint_positions"}:
            what = "actuator" if name == "actuators" else "joint"
            if not isinstance(payload["instance"],str) or not payload["instance"]:raise ValueError("invalid instance")
            if not isinstance(payload["values"],dict) or not payload["values"]:raise ValueError(what+" values must be a nonempty object")
            for key,v in payload["values"].items():
                if not isinstance(key,str) or not key:raise ValueError("invalid "+what+" name")
                if name == "actuators" and isinstance(v, dict):
                    if not v:raise ValueError("actuator group values must be nonempty")
                    for sk, sv in v.items():
                        if not isinstance(sk, str) or not sk:raise ValueError("invalid actuator name")
                        number(sv, "actuator input")
                else:
                    number(v,"actuator input" if name == "actuators" else "joint position")
                if name == "joint_positions" and key.startswith("ars_base_"):
                    raise ValueError("virtual base joints are written by set_state (debug only), not joint_positions")
        if name in {'pin_particles','move_particles','release_particles','particle_boundary'}:
            from ars.base.contracts.validate import identifier, vector
            identifier(payload['entity']);identifier(payload['set'])
            if name=='move_particles':
                vector(payload['position'],3,'boundary.position')
                q=vector(payload['quaternion'],4,'boundary.quaternion')
                if abs(sum(v*v for v in q)-1)>1e-6:raise ValueError('boundary quaternion must be unit xyzw')
                if type(payload['steps']) is not int or not 1<=payload['steps']<=10000:raise ValueError('boundary steps must be in [1,10000]')
        if name in {'host_contacts','ride_particles'}:
            from ars.base.contracts.validate import identifier, vector
            identifier(payload['entity'])
            if name=='ride_particles':
                identifier(payload['set']);identifier(payload['body'])
                if not isinstance(payload['local'],list) or not payload['local']:raise ValueError('local offsets required')
                for row in payload['local']:vector(row,3,'local offset')
        if name in {'rigid_drag','release_rigid'}:
            from ars.base.contracts.validate import identifier, vector
            identifier(payload['body'])
            if name=='rigid_drag':
                vector(payload['position'],3,'rigid.position');q=vector(payload['quaternion'],4,'rigid.quaternion')
                if abs(sum(v*v for v in q)-1)>1e-6:raise ValueError('rigid quaternion must be unit xyzw')
        if name=='body_drag':
            # Model body labels are paths ("door/model/worldbody/frame/door"), not config identifiers.
            body=payload['body']
            if not isinstance(body,str) or not body or len(body)>256 or not body.isprintable():raise ValueError('invalid body label')
            from ars.base.contracts.validate import vector
            vector(payload['position'],3,'body_drag.position');q=vector(payload['quaternion'],4,'body_drag.quaternion')
            if abs(sum(v*v for v in q)-1)>1e-6:raise ValueError('body_drag quaternion must be unit xyzw')
        if name=='targets':
            if not isinstance(payload['effector_id'],str) or not payload['effector_id']:raise ValueError('invalid effector_id')
            if not isinstance(payload['values'],list) or not payload['values']:raise ValueError('targets must be a nonempty list')
            for v in payload['values']:number(v,'target')
        if name=='result':request_id(payload['request_id'])
        if name=='explore_state':
            if payload['action'] not in {'save','restore','list','drop'}:raise ValueError('explore action must be save, restore, list or drop')
            if payload['action']!='list' and (not isinstance(payload.get('label'),str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}',payload['label'])):
                raise ValueError('explore label: 1..64 letters, digits, _ . -')
        if name=='set_state':
            if not payload.get('joints') and not payload.get('bodies') and 'base' not in payload:
                raise ValueError('set_state needs joints, base or bodies')
            if 'joints' in payload or 'base' in payload:
                if not isinstance(payload.get('instance'),str) or not payload['instance']:raise ValueError('joints and base need their instance')
            elif 'instance' in payload:raise ValueError('instance is only for joints and base')
            if 'joints' in payload:
                if not isinstance(payload['joints'],dict):raise ValueError('joints must be an object {name: value}')
                for key,v in payload['joints'].items():
                    if not isinstance(key,str) or not key:raise ValueError('invalid joint name')
                    number(v,'joint position')
            if 'base' in payload:
                if not isinstance(payload['base'],dict) or set(payload['base'])!={'x','y','yaw_deg'}:
                    raise ValueError('base pose must be {x, y, yaw_deg}')
                for key in ('x','y','yaw_deg'):number(payload['base'][key],'base '+key)
            if 'bodies' in payload:
                if not isinstance(payload['bodies'],dict):raise ValueError('bodies must be an object {body: pose}')
                from ars.base.contracts.validate import vector
                for key,pose in payload['bodies'].items():
                    if not isinstance(key,str) or not key or len(key)>256:raise ValueError('invalid object name')
                    object_fields(pose,{'position','quaternion'},'object pose')
                    vector(pose.get('position'),3,'object position');q=vector(pose.get('quaternion'),4,'object quaternion')
                    if abs(sum(v*v for v in q)-1)>1e-5:raise ValueError('object quaternion must be unit xyzw')
        return cls(rid,generation,name,json.dumps(payload,sort_keys=True,allow_nan=False),schema)

    @property
    def payload(self):return json.loads(self.payload_json)

    def to_dict(self):
        return {'schema':self.schema,'request_id':self.request_id,'generation':self.generation,'name':self.name,'payload':self.payload}
