"""``CommandService``: the one implementation of every worker command; the Execution stays the only physics owner."""
from copy import deepcopy
from collections import OrderedDict
import threading
import hashlib
import json
import time
import uuid
from ars.base.contracts.physics.effects import effect
from ars.base.contracts.protocol.commands import Command
from ars.base.records.artifacts import atomic_json
from ars.app.runtime.control import motor_requests, timed_motion
from ars.app.runtime.session.bus import BusClosed,QueueExpired
from ars.app.runtime.session.stepping import advance_steps as _advance_steps
from ars.app.runtime.session.hand_queries import HAND_QUERIES, hand_query
from ars.app.runtime.session.observation import session_order
from ars.app.runtime.session.command_classes import (  # noqa: F401 - commands.<name> stay importable
    COMMAND_CLASS, INTERVAL_KEEPING, UNRECORDED_READS, WORKER_KIND_CLASS, command_class)


# Wall-clock IK budget of a drag frame (running playback or an interaction transaction); one-shot targets have none.
INTERACTIVE_IK_BUDGET_S=.03


def write_failure(context, exc=None, *, fault=None, **details):
    record = {**context.identity(), 'status':'INCOMPLETE', **details}
    path = context.path/'failure.json'
    if fault is not None:
        record.update(error=fault['error'], fault=fault)
        atomic_json(path, record)
    elif not path.is_file():
        record['error'] = f'{type(exc).__name__}: {exc}'
        context.write('failure.json', record)


class CommandRecordingError(OSError):
    def __init__(self,receipt):
        super().__init__('command recording failed; inspect the receipt before retrying')
        self.receipt=deepcopy(receipt)


class CommandService:
    def __init__(self,execution,context,*,capacity=10000,realtime=False,recording_policy='commands',step_sample=None):
        if recording_policy not in {'commands','operations'}:raise ValueError('unknown recording policy')
        if type(capacity) is not int or capacity < 1:
            raise ValueError('capacity must be positive')
        self.execution=execution
        self._reported_fault=None
        self.context=context
        self.capacity=capacity
        self.realtime=realtime
        self.step_sample=step_sample
        self.trial_camera_renderer=self.kept_renderer=None
        self.goal_step=None
        self.step_runner=None
        self.motion_runner=None
        self._motion_observation=None
        self.running=False
        self.speed=1.
        self.pause_reason='initial'
        self._next_tick=0.
        self._tcp_solvers={}
        self._robot_read_solvers={}
        self._waypoint_plans={}
        self._tcp_goals=getattr(execution,'_tcp_goals',{})
        # Per-entity physics identities for scene reload carry-over; the worker sets them at startup
        # (app/runtime/session/scene_carry.py), other callers get them computed on first use.
        self.scene_identities=None
        # IK objective opt-in and background warning sink; the worker sets both from its CLI/logging.
        self.allow_ik_objectives=False
        self.ik_log=None
        # Run profile counters (app/runtime/session/worker.new_profile): the editor worker sets them, other callers keep None.
        self.profile=None
        self.step_timer=None  # stepping.CudaStepTimer while profiling a CUDA execution
        from ars.app.runtime.session.history import ControlHistory
        from ars.app.runtime.control.control_targets import ControlTargets
        self.history=ControlHistory()
        self.control_targets=ControlTargets(self)
        # Exploration-only snapshots and the set_state dirty mark (app/runtime/control/explore.py); `explore.dirty` keeps trials from starting.
        from ars.app.runtime.control.explore import ExploreState
        self.explore=ExploreState(self)
        from ars.world.physics.probes.step_watch import StepWatch
        self.watch=StepWatch(execution)   # the agents' step watchers (ars_watch); none: nothing is sampled
        # Operation checkpoints (editor transactions, undo) or boundary checkpoints (segment trials); never both.
        self.checkpoints = None
        self.segments = None
        if getattr(execution,"checkpoints_enabled",False):
            if getattr(execution,'checkpoint_protocol','operations')=='boundaries':
                from ars.app.runtime.session.checkpoint import SegmentCheckpoints
                self.segments = SegmentCheckpoints(self)
            else:
                from ars.app.runtime.session.checkpoint import OperationCheckpoints
                self.checkpoints = OperationCheckpoints(self)

        self._owner=threading.get_ident()
        self._receipts=OrderedDict()
        self._recorded=set()
        self._pending_frames={}
        # The state a command's receipt frame read back after its last physics change, for the publish right after it.
        self._handoff=None
        self.publish_readback=True
        self._last_published=None
        from ars.app.runtime.session.observation import PhysicalObservation
        self.physical_observation=PhysicalObservation()
        self.articulations=None
        self.worker_session_id=None
        self.paced_step=None
        self.recording_policy=recording_policy
        self._sequence=0
        self.journal=None
        self.intervals=None
        if recording_policy=='operations':
            from ars.base.records.operation_journal import OperationJournal
            from ars.app.runtime.session.playback_intervals import PlaybackIntervals
            self.journal=OperationJournal(context)
            self.intervals=PlaybackIntervals(self,self.journal)

    def _lookup_receipt(self,rid):
        if rid in self._receipts:return self._receipts[rid]
        if self.journal:
            try:
                row=self.journal.lookup(rid)
                if row:
                    command,state,digest,_=row
                    if state!='COMPLETE':raise OSError('request outcome incomplete; do not replay physics')
                    return Command.from_dict(json.loads(command)),digest
            except Exception:
                self.running=False;self.pause_reason='durable request index unavailable'
                raise
        return None

    def _trim_receipts(self):
        while len(self._receipts)>self.capacity:
            rid=next(iter(self._receipts))
            if rid not in self._recorded:break
            self._receipts.pop(rid);self._recorded.discard(rid)

    def flush_playback(self,reason):
        if self.intervals:
            try:self.intervals.flush(reason)
            except Exception:
                self.running=False;self.pause_reason='playback journal unavailable'
                self.intervals.error=self.pause_reason
                raise

    @property
    def recording_failures(self):
        failures=[deepcopy(result) for _,result in self._receipts.values() if isinstance(result,dict) and result['recording']!='COMPLETE']
        if self.intervals and self.intervals.error:
            failures.append(dict(recording='INCOMPLETE',error=self.intervals.error))
        return failures

    def _receipt(self, rid):
        result = self._lookup_receipt(rid)[1]
        if isinstance(result,dict):return result
        try:
            path = self.context.path / ('command-'+hashlib.sha256(rid.encode('utf-8')).hexdigest()+'.json')
            encoded = path.read_bytes()
            if hashlib.sha256(encoded).hexdigest() != result:
                raise OSError('durable command receipt digest mismatch')
            return json.loads(encoded)
        except Exception:
            self.running=False;self.pause_reason='durable command receipt unavailable'
            raise

    def playback(self):
        return {'running':self.running,'speed':self.speed,'pause_reason':self.pause_reason,
                'supported':self.realtime,'receipt_count':self._sequence,'receipt_capacity':self.capacity,
                'receipt_cached':len(self._receipts),'recording_policy':self.recording_policy,
                'continuous_frames':False if self.journal else True}

    def close(self):
        """Close the operation journal's connection (idempotent). An in-flight command's PENDING
        intent is committed first, so the journal reads as an unknown outcome, never as lost."""
        if self.journal is not None:self.journal.close()

    def _report_fault(self,fault):
        if fault!=self._reported_fault:
            write_failure(self.context, fault=fault)
            self._reported_fault=fault

    def publish_state(self,*,reuse=False):
        """The display sample. reuse=True (the worker, right after execute) takes the state the command's receipt frame
        read back after its last physics change instead of reading it again, when generation and step still match;
        nothing changes state between that frame and this publish, so the sample is the same bytes (docs/architecture/bus-contract.md)."""
        fault=getattr(self.execution,'fault',None)
        handoff,self._handoff=self._handoff,None
        if fault is not None:
            self._report_fault(fault)
            self.publish_readback=False  # a stale republish reads nothing back
            self.running=False;self.pause_reason='physics fault; reset or rebuild required'
            old=deepcopy(self._last_published) if self._last_published is not None else {}
            return {**old,'health':{'valid':False,'stale':True,'fault':fault},'playback':self.playback()}
        fresh=(reuse and handoff is not None and handoff.get('generation')==self.execution.generation
               and handoff.get('step')==self.execution.step_count)
        self.publish_readback=not fresh
        physical = self.physical_observation.read(self.execution, handoff if fresh else self.execution.snapshot(), self.articulations)
        result = {**physical,'worker_session_id':self.worker_session_id,'playback':self.playback(),'tcp_goals':deepcopy(self._tcp_goals),
                'history_version':self.history.version,
                **({'set_state':deepcopy(self.explore.marks)} if self.explore.marks else {}),
                'checkpoints':{'enabled':self.checkpoints is not None or self.segments is not None,'protocol':'ars.command.v2' if self.checkpoints else 'ars.command.v1',
                               'mode':'operations' if self.checkpoints else 'boundaries' if self.segments else None}}
        if self.paced_step is not None:result['paced_step']=self.paced_step
        session_order(result)
        # Built fresh on every call and never mutated here; the bus takes the one copy it publishes.
        self._last_published=result
        return result

    def pause(self,reason):
        if threading.get_ident()!=self._owner:raise RuntimeError('playback must use owner thread')
        was_running=self.running
        self.running=False;self.pause_reason=reason
        self.flush_playback(reason)
        if was_running:
            self.context.write('playback-stop-'+uuid.uuid4().hex+'.json',
                               {'status':'PAUSED','reason':reason,'generation':self.execution.generation,
                                'step':self.execution.step_count})

    # A tick repays at most this many due steps back to back (40 ms of a 100 Hz schedule).
    MAX_STEPS_PER_TICK=4

    @property
    def next_tick(self):
        """time.perf_counter() value at which the next scheduled step is due; None while paused."""
        return self._next_tick if self.running else None

    def restart_schedule(self):
        """Anchor the step schedule at now (play, speed change, resumed undo)."""
        self._next_tick=time.perf_counter()

    def tick(self,now=None):
        if threading.get_ident()!=self._owner:raise RuntimeError('playback must use owner thread')
        if not self.running:return False
        # perf_counter: time.monotonic has 15.6 ms resolution on Windows, coarser than a 100 Hz period.
        now=time.perf_counter() if now is None else now
        if now<self._next_tick:return False
        period=1/(self.execution.config.control_hz*self.speed)
        # Fixed schedule: step k is due at anchor+k*period, so step cost never shifts later steps. A
        # backlog under MAX_STEPS_PER_TICK periods (a command held the owner) is repaid by running the
        # due steps back to back; a longer one is dropped by re-anchoring at now and running one step.
        # Physics steps are never skipped and dt never changes; the simulation only falls behind wall
        # time. The owner bus is serviced again after at most MAX_STEPS_PER_TICK steps.
        limit=self.MAX_STEPS_PER_TICK
        if now-self._next_tick>=limit*period:
            self._next_tick=now;limit=1
        for _ in range(limit):
            if not self.journal and len(self._receipts)>=self.capacity-16:
                self.pause('receipt capacity reserve reached; start a new session')
                return True
            try:
                if self.intervals:
                    if self.intervals.step()=='pause':self.pause('trial ended')
                else:
                    receipt=self.execute({'schema':'ars.command.v1','request_id':'play-'+uuid.uuid4().hex,
                        'generation':self.execution.generation,'name':'step','payload':{'count':1}},_scheduled=True)
                    if (receipt.get('data') or {}).get('reason')=='pause':self.pause('trial ended')
                    elif receipt['status']!='APPLIED':self.pause('scheduled step failed: '+str(receipt.get('error',receipt['status'])))
                if self.watch.fired is not None and self.running:self.pause(self.watch.fired['reason'])
            except Exception as exc:
                self.running=False;self.pause_reason='scheduled step or recording failed: '+str(exc)
                if self.intervals:self.intervals.error=self.pause_reason
            self._next_tick+=period
            if not self.running or now<self._next_tick:break
        return True

    def advance_steps(self,count):
        """Advance `count` control steps (session/stepping.py); a watcher stop reason ends them early."""
        return _advance_steps(self,count)

    def interrupt_history(self, reason):
        self.flush_playback(reason)
        if self.history.active:
            self.history.interrupt()
            self.context.write('interaction-interrupted-'+uuid.uuid4().hex+'.json',
                dict(reason=reason,history=self.history.snapshot()))

    def release_rigid_drags(self,reason):
        if threading.get_ident()!=self._owner:raise RuntimeError('drag release must use owner thread')
        if getattr(self.execution,'fault',None) is not None:return
        if hasattr(self.execution,'body_drag_state') and self.execution.body_drag_state() is not None:
            self.execution.release_body()
            self.history.boundary(reason)
            self.context.write('body-drag-release-'+uuid.uuid4().hex+'.json',dict(reason=reason,generation=self.execution.generation,step=self.execution.step_count))
        if not hasattr(self.execution,'rigid_drag_state'):return
        if any(d['active'] for d in self.execution.rigid_drag_state()):
            self.execution.release_rigid(internal=True) if self.checkpoints else self.execution.release_rigid()
            self.history.boundary(reason)
            self.context.write('rigid-release-'+uuid.uuid4().hex+'.json',dict(reason=reason,generation=self.execution.generation,step=self.execution.step_count))

    def release_particle_constraints(self,reason):
        if threading.get_ident()!=self._owner:raise RuntimeError('constraints must use owner thread')
        # Fleet and rigid-only executions have no particle constraints to release.
        if getattr(self.execution,'fault',None) is not None:return []
        if not getattr(self.execution,'particle_spans',()):return []
        released=self.execution.release_transient_particles()
        if released:
            self.history.boundary(reason)
            import uuid
            self.context.write('particle-release-'+uuid.uuid4().hex+'.json',
                dict(reason=reason,released=released,generation=self.execution.generation,step=self.execution.step_count))
        return released

    def _apply_control(self, name, payload, rid):
        execution=self.execution
        if name=='tcp_target':
            from ars.world.robots.tcp import TcpSolver
            instance=payload['instance']
            tcp=payload.get('tcp','default');cache_key=instance if tcp=='default' else (instance,tcp)
            if cache_key not in self._tcp_solvers:self._tcp_solvers[cache_key]=TcpSolver(execution,instance,tcp,allow_objectives=self.allow_ik_objectives,log=self.ik_log)
            pose=payload['position']+payload['quaternion']
            # Warm start from the accepted goal of this TCP (the PD target the arm is heading to), not the lagging
            # live joints: the IK sequence then follows the command log and avoids configuration switches.
            current=self._tcp_goals.get(instance) if tcp=='default' else self._tcp_goals.get(instance,{}).get('frames',{}).get(tcp)
            accepted=isinstance(current,dict) and current.get('generation')==execution.generation and 'inputs' in current
            previous,previous_target=(current['inputs'],current['pose']) if accepted else (None,None)
            # Drags (running playback or an explicit interaction transaction) get the tight wall-clock budget. A one-shot
            # target gets none: its work is bounded by the backend's iteration and restart counts, so the solution does not
            # depend on host load (a deadline under load once applied a 3-iteration, no-progress solution).
            active=self.history.active
            interactive=self.running or (active is not None and not str(active.get('id','')).startswith('command-'))
            ik=payload.get('ik',{});params=ik.get('params')
            solved=self._tcp_solvers[cache_key].solve(pose,previous=previous,previous_target=previous_target,budget_s=INTERACTIVE_IK_BUDGET_S if interactive else None,params=params,**({'max_joint_delta':ik['max_joint_delta']} if 'max_joint_delta' in ik else {}))
            if not solved.get('delta_satisfied',True):raise ValueError('IK max_joint_delta exceeded relative to measured joints; target not applied')
            if 'max_residual_m' in ik and not solved['position_error_m']<=ik['max_residual_m']:
                # Opt-in strictness: refused before any control write (the default applies and reports the residual).
                raise ValueError(f"IK position residual {solved['position_error_m']:.4g} m exceeds max_residual_m {ik['max_residual_m']:g} m; target not applied")
            time_ms=solved.pop('time_ms')
            needed_s=profile=motion=None;from ars.world.physics.control.stack import control_stack_of  # stack robots: already ramped
            if 'within_s' in payload:
                needed_s,profile,motion=timed_motion.timed_tcp(self,instance,solved['inputs'],payload['within_s'])
            if payload.get('smooth') and not set(solved['inputs'])<=getattr(control_stack_of(execution),'owned',lambda _:set())(instance):
                from ars.app.runtime.control.robot_motion import target_profile
                profile = target_profile(execution,self._tcp_solvers[cache_key],solved['inputs'],payload.get('blend_steps',0))
            elif profile is None:
                execution.robots.set_actuator_controls(instance,solved['inputs'],generation=execution.generation)
            # Only deterministic fields enter goals (history/checkpoints); the solve time is in the receipt only.
            goal=dict(pose=pose,generation=execution.generation,request_id=rid,**solved,**({'params':deepcopy(params)} if params else {}))
            if profile is not None:goal['profile']=profile
            if instance in self._tcp_goals:self._tcp_goals[instance].pop('joint_motion',None)
            if tcp=='default': self._tcp_goals[instance]=goal
            else: self._tcp_goals.setdefault(instance,{}).setdefault('frames',{})[tcp]=goal
            if motion:self._tcp_goals[instance]['joint_motion']=motion
            return {**deepcopy(goal),'time_ms':time_ms,**({} if needed_s is None else {'needed_s':needed_s})}
        if name=='actuators':
            if 'within_s' in payload:
                return timed_motion.timed_actuators(self,**payload)
            execution.robots.set_actuator_controls(payload['instance'],payload['values'],generation=execution.generation)
            timed_motion.drop_goals(self,**payload)
        elif name=='joint_positions':return execution.robots.set_joint_positions(payload['instance'],payload['values'],generation=execution.generation)
        elif name=='targets':
            if 'world_id' in payload:
                # Reject before any write: world_id is only meaningful for a multi-world execution.
                if not hasattr(execution,'world_generations'):raise ValueError('world_id requires a multi-world execution')
                execution.layout.check_world(payload['world_id'])
            execution.robots.set_joint_targets(payload['effector_id'],payload['values'],generation=execution.world_generations[payload['world_id']] if 'world_id' in payload else execution.generation,**({'world_id':payload['world_id']} if 'world_id' in payload else {}))
        elif name=='static_position':return execution.set_static_position(**payload,generation=execution.generation)
        elif name=='rigid_drag':return execution.drag_rigid(**payload,generation=execution.generation)
        elif name=='body_drag':return execution.drag_body(**payload,generation=execution.generation)
        elif name in {'pin_particles','release_particles'}:
            return execution.particle_boundary('pin' if name=='pin_particles' else 'release',payload['entity'],payload['set'],generation=execution.generation)
        elif name in {'move_particles','ride_particles'}:
            return execution.particle_boundary('move' if name=='move_particles' else 'ride',payload['entity'],payload['set'],generation=execution.generation,
                **{k:v for k,v in payload.items() if k not in {'entity','set'}})

    def _interaction(self, command):
        from ars.app.runtime.control.control_targets import target,REVERSIBLE
        name,p=command.name,command.payload
        h=self.history
        if name=='history':return self.checkpoints.history_snapshot() if self.checkpoints else h.snapshot()
        if self.checkpoints and name in {'undo','redo'}:
            if command.schema != 'ars.command.v2':raise ValueError('checkpoint undo requires ars.command.v2')
            if name == 'redo':raise ValueError('physical checkpoint redo is not supported')
            return self.checkpoints.undo(p['expected_version'])
        if name in {'undo','redo'}:return h.travel(name,p['expected_version'],self.control_targets.restore)
        if name=='interaction_begin':
            action=p['action']
            if action['name'] in {'pin_particles','release_particles','ride_particles'} and not self.checkpoints:
                raise ValueError('particle boundary transactions require checkpoints')
            if action['name']=='joint_positions' and not self.checkpoints:
                # A state write has no control-history inverse; without checkpoints it is a standalone boundary command.
                raise ValueError('joint position transactions require checkpoints')
            key=target(action['name'],action['payload'])
            self.control_targets.capture(key)
            if self.checkpoints:return self.checkpoints.begin(command,key)
            h.begin(p['transaction_id'],self.execution.generation,key,action['name'])
            h.active['config_sha256']=getattr(getattr(self.execution,'config',None),'sha256',None)
            return h.snapshot()
        if name in {'interaction_end','interaction_abort'}:
            h.end(p['transaction_id'],'COMPLETED' if name=='interaction_end' else 'INTERRUPTED')
            return self.checkpoints.history_snapshot() if self.checkpoints else h.snapshot()
        automatic=name in REVERSIBLE
        if automatic:
            if self.checkpoints:raise ValueError('interaction begin/ready required before action')
            h.interrupt()
            key=target(name,p)
            if name=='rigid_drag' and not next(r for r in self.execution.rigid_drag_state() if r['body']==p['body'])['active']:
                data=self._apply_control(name,p,command.request_id)
                h.boundary('rigid constraint established')
                return data
            h.begin('command-'+command.request_id,self.execution.generation,key,name)
            h.active['config_sha256']=getattr(getattr(self.execution,'config',None),'sha256',None)
            transaction_id=h.active['id'];sequence=0;action=dict(name=name,payload=p)
        else:
            transaction_id=p['transaction_id'];sequence=p['sequence'];action=p['action']
            record=h.require(transaction_id,sequence)
            if record['action']!=action['name'] or record['target']!=target(action['name'],action['payload']):
                raise ValueError('transaction target changed')
            key=record['target']
        def apply():
            if not self.checkpoints:return self._apply_control(action['name'],action['payload'],command.request_id)
            with self.execution.checkpoint_action(h.active):
                return self._apply_control(action['name'],action['payload'],command.request_id)
        try:
            data=h.update(transaction_id,sequence,command.request_id,lambda:self.control_targets.capture(key),
                apply,self.execution.step_count)
        except Exception:
            h.interrupt()
            raise
        if automatic:h.end(transaction_id)
        return data

    def execute(self,value,*,_scheduled=False):
        if threading.get_ident()!=self._owner:raise RuntimeError('commands must execute on the owner thread')
        self._handoff=None  # only a frame this call reads back after its own state change may be handed to publish
        command=Command.from_dict(value)
        from ars.base.contracts.physics.seam import active_command
        token=active_command.set(command.to_dict())
        try:return self._execute(command,_scheduled)
        finally:active_command.reset(token)

    def _execute(self,command,_scheduled):
        rid=command.request_id
        prior=self._lookup_receipt(rid)
        if prior:
            old,_=prior
            if old!=command:raise ValueError('request_id reused with different content')
            result=self._receipt(rid)
            if self.journal and rid not in self._receipts:return deepcopy(result)
        else:
            unrecorded=command.name in UNRECORDED_READS
            if self.journal:
                if self.recording_failures:raise RuntimeError('retry incomplete command recording before new commands')
                if not unrecorded:
                    # One transaction per command: the interval boundary, the PENDING intent and the
                    # completion commit together in complete(). The intent is inserted before execution.
                    flushing=False
                    try:
                        self.journal.open()
                        if command.name not in INTERVAL_KEEPING:
                            flushing=True
                            self.flush_playback('command:'+command.name)  # sets its own pause reason on failure
                            flushing=False
                        self.journal.begin(command.to_dict(),self._sequence)
                    except Exception:
                        self.journal.abort(rid)
                        if not flushing:self.running=False;self.pause_reason='command intent recording failed'
                        raise
            elif not unrecorded and len(self._receipts)>=self.capacity:raise RuntimeError('command receipt capacity reached; start a new session')
            execution=self.execution
            before={'generation':execution.generation,'step':execution.step_count}
            if self.watch.active and not _scheduled and self.watch.advances(command.name,command.payload):self.watch.begin()
            result={'identity':self.context.identity(),'schema':'ars.command-result.v1','request_id':rid,'sequence':None if unrecorded else self._sequence,
                    'command':command.to_dict(),'before':before,'status':'APPLIED','recording':'NOT_RECORDED' if unrecorded else 'PENDING'}
            if not unrecorded:self._sequence+=1
            try:
                if command.name not in {'status','result','checkpoint_query','checkpoint_capabilities'} and command.generation!=execution.generation:
                    result.update(status='REJECTED',error='stale generation')
                elif getattr(execution,'fault',None) is not None and command.name not in {'status','result','reset','pause','checkpoint_query','checkpoint_capabilities'}:
                    result.update(status='REJECTED',error='physics fault; reset or rebuild required')
                elif self.checkpoints and command.name in {'interaction_begin','interaction_update','interaction_end','interaction_abort'} and command.schema!='ars.command.v2':
                    raise ValueError('checkpoint operations require ars.command.v2')
                elif command.name=='actuators' and ({'target_force','release_steps','ramp_steps'} & set(command.payload) or any(isinstance(v, dict) for v in command.payload.get('values', {}).values())):
                    from ars.app.runtime.control.gripper import run_gripper
                    result['data']=run_gripper(self,command)
                    if not result['data']['completed']:
                        result['status']='STOPPED'
                        self.pause(result['data']['reason'])
                        self._pending_frames[rid]=self._handoff=execution.snapshot()
                elif command.name=='tcp_target' and 'steps' in command.payload:
                    from ars.world.physics.probes.motion_monitor import MotionMonitor
                    if self.running or self.checkpoints or self.motion_runner is None:
                        raise ValueError('guarded TCP motion requires the paused worker owner scheduler')
                    p=command.payload
                    monitor=MotionMonitor(execution,p)
                    self.interrupt_history('guarded TCP motion');self.history.boundary('guarded TCP motion')
                    data=self._apply_control(command.name,p,rid)
                    execution.motion_monitor=monitor
                    try:
                        reason=self.motion_runner(p['steps'],after_step=lambda i:monitor.reason)
                    except Exception:
                        self._tcp_goals.pop(p['instance'],None)
                        self.pause('guarded TCP motion interrupted')
                        raise
                    finally:
                        execution.motion_monitor=None
                    if reason:
                        self._tcp_goals.pop(p['instance'],None)
                        self.pause(reason)
                        result['status']='STOPPED'
                    result['data']=dict(data,**monitor.result(),reason=reason,steps_advanced=execution.step_count-before['step'])
                elif command.name in {'history','undo','redo','interaction_begin','interaction_update','interaction_end','interaction_abort',
                                      'tcp_target','actuators','targets','rigid_drag','body_drag','move_particles','static_position'}:
                    result['data']=self._interaction(command)
                elif command.name=='checkpoint_capabilities':
                    result['data']=execution.checkpoint_capabilities()
                    result['data']['run']=self.context.identity()
                    result['data']['session']=self.history.session
                    from ars.app.runtime.session.process import package_digest
                    from pathlib import Path
                    frontend=Path(__file__).resolve().parents[3]/'front'/'editor'/'web'/'app.js'
                    result['data']['candidate']=dict(worker_package=package_digest(),
                        frontend_sha256=hashlib.sha256(frontend.read_bytes()).hexdigest() if frontend.is_file() else None,
                        protocol='ars.command.v2',server_worker_check='WorkerProcess exact installed source digest',
                        server_attestation='NOT_INCLUDED_IN_WORKER_QUERY')
                elif command.name=='checkpoint_restore':
                    owner=self.checkpoints or self.segments
                    if owner is None:raise ValueError('checkpoints disabled')
                    result['data']=owner.restore(command.payload['path'])
                elif command.name=='checkpoint_save':
                    if self.segments is None:raise ValueError('checkpoint_save requires boundary checkpoints')
                    expected = command.payload.get('expected_step')
                    if expected is not None and execution.step_count != expected:
                        raise ValueError(f'requested checkpoint at step {expected}; worker is at step {execution.step_count}')
                    result['data']=self.segments.save(command.payload['label'],request_id=command.request_id)
                elif command.name in {'checkpoint_query','checkpoint_export'}:
                    owner=self.checkpoints or self.segments
                    if owner is None:raise ValueError('checkpoints disabled')
                    result['data']=(owner.query(command.payload) if command.name=='checkpoint_query'
                                    else owner.export(command.payload))
                elif command.name=='status':
                    result['data']={'generation':execution.generation,'step':execution.step_count,'time_s':execution.sim_time,'playback':self.playback(),'fault':getattr(execution,'fault',None)}
                elif command.name=='snapshot':result['data']=execution.snapshot()
                elif command.name=='release_rigid':
                    self.interrupt_history('rigid release')
                    result['data']=execution.release_rigid(command.payload['body'])
                elif command.name=='release_all_rigids':
                    self.interrupt_history('rigid release')
                    result['data']=execution.release_rigid()
                elif command.name=='release_body_drag':
                    self.interrupt_history('body drag release')
                    result['data']=execution.release_body()
                elif command.name=='eval_speed':
                    result['data'] = timed_motion.eval_speed(execution, **command.payload)
                elif command.name in motor_requests.COMMANDS:result['data'] = motor_requests.run(self, command.name, **command.payload)
                elif command.name=='base_velocity':result['data'] = execution.robots.base_velocity(command.payload['instance'])
                elif command.name in {'robot_model','robot_files'}:
                    from ars.world.robots import description, exporters
                    result['data']=(description.robot_model(execution,command.payload['instance']) if command.name=='robot_model'
                                    else exporters.robot_files(execution,command.payload['instance'],command.payload['folder']))
                elif command.name=='articulation_info':
                    from ars.app.runtime.control.articulation import describe_articulations
                    result['data']=describe_articulations(execution)
                elif command.name=='frame_tree':
                    from ars.app.runtime.observe.frames import describe_frames
                    result['data']=describe_frames(execution,geoms=bool(command.payload.get('geoms')))
                elif command.name in HAND_QUERIES:
                    result['data']=hand_query(execution,command.name,command.payload)
                elif command.name in {'robot_fk','robot_ik'}:
                    from ars.world.robots.tcp import TcpSolver
                    p=command.payload;key=(p['instance'],p['tcp'])
                    if key not in self._robot_read_solvers:
                        self._robot_read_solvers[key]=TcpSolver(execution,*key,allow_objectives=self.allow_ik_objectives)
                    result['data']=self._robot_read_solvers[key].local.read_kinematics(command.name,p)
                elif command.name=='cloth_state':
                    from ars.app.runtime.observe.cloth_state import cloth_state
                    with execution.read_state():result['data']=cloth_state(execution,**command.payload)
                elif command.name=='surface_state':
                    with execution.read_state():
                        wiping = effect(execution, 'wiping')
                        result['data'] = wiping.read(**command.payload) if wiping else dict(surfaces=[],soft_contact_reason=None)
                elif command.name=='contact_overrides':
                    from ars.world.physics.probes.inspection import contact_overrides
                    result['data']=contact_overrides(execution)
                elif command.name=='joint_torques':
                    from ars.world.physics.probes.joint_torques import read_joint_torques
                    with execution.read_state() as state:result['data']=read_joint_torques(execution,state)
                elif command.name=='host_state':result['data']=execution.host_snapshot()
                elif command.name=='host_contacts':result['data']=execution.host_contacts(command.payload['entity'])
                elif command.name=='ride_particles':
                    p=command.payload
                    result['data']=execution.particle_boundary('ride',p['entity'],p['set'],body=p['body'],local=p['local'])
                elif command.name=='observe_designated_cameras':
                    from ars.world.render.observation import capture_designated
                    result['data'],self._pending_frames[rid]=capture_designated(execution,self.context,
                        command.payload['cameras'],result['sequence'],self.history.session,renderer_id=self.trial_camera_renderer,kept=self.kept_renderer)
                    self._handoff=self._pending_frames[rid]
                elif command.name=='observe_lidar':
                    from ars.world.render.observation import capture_lidars
                    result['data'],self._pending_frames[rid]=capture_lidars(execution,self.context,
                        command.payload['lidars'],result['sequence'],self.history.session)
                    self._handoff=self._pending_frames[rid]
                elif command.name=='observe_cameras':
                    from ars.world.render.observation import capture_many
                    result['data'],self._pending_frames[rid]=capture_many(execution,self.context,command.payload['rig'],result['sequence'])
                    self._handoff=self._pending_frames[rid]
                elif command.name=='penetration':
                    from ars.world.physics.probes.inspection import read_penetration
                    with execution.read_state() as state:
                        if execution.rod_spans:raise ValueError('rod penetration inspection not validated')
                        result['data']=read_penetration(execution,state)
                        self._pending_frames[rid]=self._handoff=execution.snapshot()
                elif command.name=='play':
                    if not self.realtime:raise ValueError('continuous play requires worker owner scheduling')
                    if self.intervals and self.intervals.error:raise ValueError(self.intervals.error)
                    self.speed=command.payload['speed'];self.running=True;self.pause_reason=None;self.restart_schedule()
                    result['data']=self.playback()
                elif command.name=='pause':
                    self.interrupt_history('pause requested');self.pause('requested');result['data']=self.playback()
                elif command.name=='joint_positions':
                    # Physical state write: with checkpoints it must run inside an interaction transaction (undo restores the
                    # checkpoint); without them it is a history boundary like reset.
                    if self.checkpoints:raise ValueError('interaction begin/ready required before action')
                    self.interrupt_history('joint positions')
                    result['data']=execution.robots.set_joint_positions(command.payload['instance'],command.payload['values'],generation=execution.generation)
                elif command.name=='scene_carry':
                    # State write from the previous scene revision (scene reload): a history boundary like
                    # joint_positions; constraints and drags are released and playback pauses first.
                    if self.checkpoints:raise ValueError('scene carry is not available with scene checkpoints')
                    from ars.app.runtime.session.scene_carry import carry_into
                    self.interrupt_history('scene carry');self.pause('scene carry')
                    self.release_particle_constraints('scene carry');self.release_rigid_drags('scene carry')
                    result['data']=carry_into(self,command.payload['carry'])
                elif command.name=='base_move':
                    from ars.app.runtime.control.base_motion import run_base
                    result['data'] = run_base(self, command)
                    if result['data']['duration_s']:
                        self._pending_frames[rid] = self._handoff = execution.snapshot()
                elif command.name=='controller_run':
                    from ars.app.runtime.control.controller import run_controller
                    result['data']=run_controller(self,command)
                    if result['data']['steps_advanced']:self._pending_frames[rid]=self._handoff=execution.snapshot()
                elif command.name=='robot_motion':
                    from ars.app.runtime.control.robot_motion import run_motion
                    result['data']=run_motion(self,command)
                    if not result['data']['completed']:result['status']='STOPPED'
                    if result['data']['final_q'] is not None:
                        self._pending_frames[rid]=self._handoff=execution.snapshot()
                elif command.name=='step':
                    if self.running and not _scheduled:raise ValueError('pause continuous play before explicit batch step')
                    count=command.payload['count']
                    paced=self.step_runner is not None and count>1 and not _scheduled
                    reason=self.step_runner(count) if paced else self.advance_steps(count)
                    if reason is not None:
                        for group in self._tcp_goals.values():
                            for goal in timed_motion.goals_of(group):
                                goal.pop('profile',None)
                        result['data']=dict(steps_advanced=execution.step_count-before['step'],reason=reason)
                elif command.name=='watch':result['data']=self.watch.command(command.payload)
                elif command.name in {'explore_state','set_state'}:
                    result['data']=(self.explore.handle if command.name=='explore_state' else self.explore.set_state)(command.payload)
                    if command.name=='set_state' or command.payload['action']=='restore':
                        self._pending_frames[rid]=self._handoff=execution.snapshot()
                elif command.name=='reset':
                    self.pause('reset');execution.reset();self._tcp_goals.clear();self.explore.reset()
                    if self.checkpoints:self.checkpoints.reset_branch()
                    if command.payload.get('history')=='clear':self.history.records.clear()  # as a fresh worker's
                    if 'start' in command.payload:  # the task's seeded start (app.runtime.session.start_state)
                        from ars.app.runtime.session.start_state import apply_start
                        result['data']=apply_start(execution,command.payload['start']['spec'],command.payload['start']['seed'])
                elif command.name in {'pin_particles','release_particles','particle_boundary'}:
                    payload=command.payload
                    action={'pin_particles':'pin','release_particles':'release','particle_boundary':'inspect'}[command.name]
                    extra={k:v for k,v in payload.items() if k not in {'entity','set'}}
                    result['data']=execution.particle_boundary(action,payload['entity'],payload['set'],
                        generation=command.generation,**extra)
                    if command.name!='particle_boundary':self._pending_frames[rid]=self._handoff=execution.snapshot()
                elif command.name=='result':
                    previous=self._lookup_receipt(command.payload['request_id'])
                    result['data']=deepcopy(self._receipt(command.payload['request_id'])) if previous else {'status':'UNKNOWN_REQUEST'}
                # The checks the command's steps deferred to this boundary (world.physics.core.execution.execution.settle).
                if result['status']=='APPLIED' and hasattr(execution,'settle'):execution.settle()
            except ValueError as exc:result.update(status='REJECTED',error=str(exc))
            except Exception as exc:result.update(status='FAILED_UNKNOWN',error=f'{type(exc).__name__}: {exc}')
            if result['status']=='APPLIED' and command.name in {'snapshot','step','reset','targets','actuators','joint_positions','scene_carry','tcp_target','rigid_drag','release_rigid','release_all_rigids','body_drag','release_body_drag'}:
                try:self._pending_frames[rid]=self._handoff=deepcopy(result['data']) if command.name=='snapshot' else execution.snapshot()
                except Exception as exc:result.update(status='FAILED_UNKNOWN',error=f'frame observation: {type(exc).__name__}: {exc}')
            if result['status']=='APPLIED' and command.name in {'reset','joint_positions','scene_carry','pin_particles','release_particles','ride_particles','release_rigid','release_all_rigids','release_body_drag'}:
                self.history.boundary(command.name)
            if command.name in {'interaction_end','interaction_abort','undo','redo','reset','joint_positions','scene_carry','pin_particles','release_particles','ride_particles','release_rigid','release_all_rigids','release_body_drag'}:
                if not (self.checkpoints and isinstance(result.get('data'),dict) and result['data'].get('schema')=='ars.control-history.v1'):
                    result['history']=self.checkpoints.history_snapshot() if self.checkpoints else self.history.snapshot()
            transaction=self.history.active
            if transaction is None and self.history.records:transaction=self.history.records[-1]
            # Request ids are unique, so a command's own id can only be the last one appended.
            if transaction is not None and transaction['requests'] and transaction['requests'][-1]==rid:
                if transaction['status']=='ACTIVE':
                    # In-progress transaction: a fixed-size summary. The full record (with the request
                    # list that grows by one id per update) is in the history snapshot: the `history`
                    # read and the data of the end/abort receipt.
                    summary={k:deepcopy(v) for k,v in transaction.items() if k!='requests'}
                    summary.update(request_count=len(transaction['requests']),summary=True)
                    result['transaction']=summary
                else:result['transaction']=deepcopy(transaction)
            fault=getattr(execution,'fault',None)
            if fault is not None:
                result['fault']=fault
                if result['status']=='FAILED_UNKNOWN' or fault.get('command')==result['command']:
                    result.update(status='FAILED_UNKNOWN',error=fault['error'])
            events = getattr(execution, 'rule_events', None)
            if events is not None:result['rule_events'] = events
            result['history_version']=self.history.version
            result['after']={'generation':execution.generation,'step':execution.step_count}
            if result['status'] in ('APPLIED','STOPPED') and isinstance(result.get('data'),dict) and result['data'].get('reason') in ('pause','stop','agent interrupt'):result['status']='INTERRUPTED'
            if unrecorded:
                if fault is not None:self._report_fault(fault)
                return result
            self._receipts[rid]=(command,result)
        # If recording fails, retain the receipt so a retry can persist without re-execution.
        if rid not in self._recorded:
            try:
                fault=result.get('fault')
                if fault:self._report_fault(fault)
                if rid in self._pending_frames:
                    from ars.base.records.frames import write_frame
                    result['frame']=write_frame(self.context,result['sequence'],self._pending_frames[rid],request_id=rid)
                    del self._pending_frames[rid]
                    if command.name=='observe_cameras':result['data']['frame']=result['frame']
                if command.name=='observe_cameras' and result['status']=='APPLIED':
                    # Publish last: incomplete channel/frame writes never become a valid capture.
                    manifest_name=result['data']['capture_id']+'.json'
                    manifest_value={k:v for k,v in result['data'].items() if k!='manifest'}
                    manifest_path=self.context.path/manifest_name
                    if manifest_path.exists():
                        if json.loads(manifest_path.read_text(encoding='utf-8'))!=manifest_value:
                            raise OSError('camera manifest conflicts with retained capture')
                    else:self.context.write(manifest_name,manifest_value)
                    result['data']['manifest']={'file':manifest_name,'sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
                filename='command-'+hashlib.sha256(rid.encode('utf-8')).hexdigest()+'.json'
                result['recording']='COMPLETE';result.pop('recording_error',None)
                if self.checkpoints or self.journal:
                    path=self.context.path/filename
                    if self.journal and path.exists():
                        if json.loads(path.read_text(encoding='utf-8'))!=result:
                            raise OSError('durable command receipt conflicts')
                        digest=hashlib.sha256(path.read_bytes()).hexdigest()
                    # With a journal the receipt is not fsync'd: the journal commit records its digest
                    # and is the durability point; a file torn by power loss fails the digest check.
                    # The digest is of the bytes written, so the fresh file is never re-read.
                    elif self.journal:path,digest=self.context.write(filename,result,compact=True,durable=False,digest=True)
                    else:
                        path=self.context.write(filename,result,compact=True)
                        digest=hashlib.sha256(path.read_bytes()).hexdigest()
                    if self.journal:self.journal.complete(rid,digest)
                    self._receipts[rid]=(command,digest)
                else:self.context.write(filename,result)
                self._recorded.add(rid)
                if self.journal:self._trim_receipts()
            except Exception as exc:
                # Commit what the command transaction holds (the PENDING intent): the outcome stays
                # unknown on disk, as after a crash, and the retry only completes the recording.
                if self.journal:self.journal.settle()
                self.running=False;self.pause_reason='command recording failed: '+str(exc)
                result['recording']='INCOMPLETE';result['recording_error']=f'{type(exc).__name__}: {exc}'
                raise CommandRecordingError(result) from exc
        return deepcopy(result)


def request(bus,service,value):
    command=Command.from_dict(value)
    try:return bus.call_as('legacy',service.execute,command.to_dict(),request_id=command.request_id,request_body=command,
                           wait_for_completion=command.name=='checkpoint_save')
    except BusClosed as exc:return {'status':'CLOSED','request_id':command.request_id,'outcome':exc.outcome,'error':str(exc)}
    except QueueExpired as exc:return {'status':'not_executed','request_id':command.request_id,'outcome':exc.outcome,'error':str(exc)}


def run_commands(config_path,commands,context,*,device,use_cuda_graph,checkpoints=False,allow_ik_objectives=False,samples=None):
    """Run a command script on a fresh compile; ``samples`` (a ``*-samples.npz`` path) also records ``publish_state`` at
    the start and after every control step there with its scene link (samples.write_recording), also on failure."""
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    from ars.base.records.state import save_state
    parsed=[Command.from_dict(value).to_dict() for value in commands]
    config,origins=load_project(config_path)
    context.write('config.json',{'effective':config.to_dict(),'sources':origins,'sha256':config.sha256})
    from ars.world.robots.ik.records import record_objectives
    record_objectives(config,context,allowed=allow_ik_objectives)
    execution=None
    from ars.base.records.samples import SampleColumns,write_recording
    recorded=SampleColumns() if samples is not None else None
    try:
        execution=compile_scene(config,device=device,use_cuda_graph=use_cuda_graph,cache=context.cache,checkpoints=checkpoints)
        if (config.cloths or config.softs) and config.host is None:save_state(context,'topology.json',execution.topology_snapshot())
        service=CommandService(execution,context);service.allow_ik_objectives=allow_ik_objectives
        if recorded is not None:service.step_sample=lambda:recorded.append(service.publish_state());service.step_sample()
        receipts=[]
        for command in parsed:
            result=service.execute(command);receipts.append(result)
            if result['status']!='APPLIED':raise RuntimeError(f"command {result['request_id']}: {result['status']}")
        save_state(context,'state.json',execution.snapshot())
        if config.host is not None:save_state(context,'host-state.json',execution.host_snapshot())
        result={**context.identity(),'status':'COMPLETE','receipts':receipts,'diagnostics':execution.diagnostics(),
                **({'samples_path':str(samples),'samples':recorded.count} if samples is not None else {})}
        context.write('manifest.json',result)
        return result
    except Exception as exc:
        write_failure(context, exc, fault=getattr(execution,'fault',None))
        raise
    finally:
        if recorded is not None and recorded.count:write_recording(samples,recorded,config_path,config.sha256)
        if execution is not None:execution.close()
