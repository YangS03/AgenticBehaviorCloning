"""Local worker: transport threads enqueue; the main thread alone touches Newton."""
from contextlib import redirect_stdout
import json
import itertools
import os
from pathlib import Path
import secrets
import socketserver
import sys
import threading
import time
import uuid
from ars.base.contracts.validate import object_fields
from ars.base.contracts.protocol.commands import Command,request_id
from ars.base.contracts.protocol.wire import RawJSON,encode,decode,MAX_LINE
from ars.base.contracts.render.stream import validate_frame_request
from ars.app.runtime.session.bus import QUEUE_WAIT_S,SimBus,BusClosed,QueueExpired
from ars.app.runtime.session.commands import CommandService,CommandRecordingError,command_class,write_failure
from ars.app.runtime.session.trial_requests import DISPLAY_WAIT_MAX_S,TrialRequests


STEP_PACING_ENV='ARS_STEP_PACING'


def step_pacing(environ=None):
    value=(os.environ if environ is None else environ).get(STEP_PACING_ENV,'off')
    if value not in {'off','playback'}:raise ValueError('ARS_STEP_PACING must be off or playback')
    return value=='playback'


OWNER_GRACE_S=60.
OWNER_POLL_S=.5


def wait_owner_eof(fd,poll_s=OWNER_POLL_S):
    """Return (or raise OSError) once the owner pipe on `fd` is closed.
    Windows peeks instead of reading: a thread blocked in ReadFile on the stdin pipe stalled the main thread's next
    extension-DLL load (numpy), so the worker hung at 0 CPU in compile_scene. PeekNamedPipe never blocks and raises
    BrokenPipeError once the owner's write end is closed."""
    if os.name!='nt':
        while os.read(fd,4096):pass
        return
    import msvcrt,_winapi
    handle=msvcrt.get_osfhandle(fd)
    while True:
        available=_winapi.PeekNamedPipe(handle)[0]
        if available:os.read(fd,min(available,4096))  # data is waiting, so this read returns at once
        else:time.sleep(poll_s)


def watch_owner(stop,*,fd=0,grace_s=OWNER_GRACE_S):
    """End this worker with its owner. `fd` (stdin) is the read end of a pipe whose write end only the owner holds
    (WorkerProcess), so it reaches EOF when the owner closes it or exits in any way, SIGKILL included; the worker then
    stops as on `stop`, and exits hard if it is still running grace_s later (a command that never sees `stop`).
    A thread instead of PR_SET_PDEATHSIG: that signal follows the forking thread, and owners fork from pool threads."""
    def watch():
        try:wait_owner_eof(fd)
        except OSError:pass
        if not stop.is_set():print(json.dumps({'status':'OWNER_GONE','pid':os.getpid()}),file=sys.stderr,flush=True)
        stop.set();time.sleep(grace_s);os._exit(1)
    threading.Thread(target=watch,name='owner-watch',daemon=True).start()


def _process_metrics():
    """OS counters are diagnostics only and never influence execution settings."""
    values={'cpu_s':time.process_time()}
    if sys.platform=='win32':
        import ctypes
        from ctypes import wintypes
        class Memory(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('peak_rss','rss','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]
        memory=Memory();memory.cb=ctypes.sizeof(memory)
        kernel=ctypes.windll.kernel32;psapi=ctypes.windll.psapi
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
        handle=kernel.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle,ctypes.byref(memory),memory.cb):
            values.update(rss_bytes=memory.rss,peak_rss_bytes=memory.peak_rss,private_bytes=memory.private)
        class IO(ctypes.Structure):
            _fields_=[(n,ctypes.c_ulonglong) for n in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]
        io=IO()
        kernel.GetProcessIoCounters.argtypes=[wintypes.HANDLE,ctypes.POINTER(IO)]
        kernel.GetProcessIoCounters.restype=wintypes.BOOL
        if kernel.GetProcessIoCounters(handle,ctypes.byref(io)):
            values.update(io_read_bytes=io.read_bytes,io_write_bytes=io.write_bytes)
    else:
        import resource
        values['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    return values


def new_profile():
    """The worker's run profile counters (agent_workflows_verified.driver.run_profile reads them from manifest.json), or None when
    ARS_RUN_PROFILE=0. Steps and their time (CommandService.advance_steps; on CUDA the device time of the launched
    steps, read from timing events without waiting, so normal runs gain no synchronisation), owner-thread operations by command name
    or request kind (count, seconds, slowest, result statuses), and Warp module loads: compiles (kernel cache misses,
    with their time) and cache hits (Module._compile returns False when the cached binary exists)."""
    from ars.base.contracts.agent.run_profile import enabled
    if not enabled():return None
    profile=dict(steps=0,step_s=0.,commands={},warp_compiles=0,warp_compile_s=0.,warp_cached=0)
    from warp._src.context import Module
    compile_=Module._compile
    def timed(module,*args,**kwargs):
        started=time.perf_counter()
        compiled=compile_(module,*args,**kwargs)
        if compiled:profile['warp_compiles']+=1;profile['warp_compile_s']+=time.perf_counter()-started
        else:profile['warp_cached']+=1
        return compiled
    Module._compile=timed
    return profile


def _profile_result(profile,execution,device):
    """The counters for manifest.json (failure.json gets them without memory), with peak memory: process RSS and the
    Warp memory pool high mark."""
    if profile is None:return {}
    import warp as wp
    vram=wp.get_mempool_used_mem_high(device) if str(device).startswith('cuda') else None
    return {'profile':dict(profile,control_hz=execution.config.control_hz,peak_rss_bytes=_process_metrics().get('peak_rss_bytes'),
                           vram_high_bytes=vram)}


def _frame_result(result):
    if result['status']!='READY':return result
    import base64
    return {'status':'READY','data':{**result['header'],'jpeg':base64.b64encode(result['jpeg']).decode('ascii')}}


class _Connection:
    def __init__(self):
        self.id=uuid.uuid4().hex
        self.alive=threading.Event();self.alive.set()


def _display_result(bus,payload,*,encoded=False):
    # Without a payload: the current snapshot at once. With {after, timeout_s}: long-poll until a publish newer
    # than `after` (any state change, also while paused), else UNCHANGED at the deadline.
    # encoded=True (the worker transport): `data` is the bus's shared encoding of that sample (wire.RawJSON), so N
    # readers of one publish cost one encode; the reply line is byte-identical to encoding the sample itself.
    if payload is None:
        return {'status':'READY','data':RawJSON(bus.encoded()[1]) if encoded else bus.snapshot}
    object_fields(payload,{'after','timeout_s'},'display payload')
    after=payload.get('after');timeout=payload.get('timeout_s')
    if type(after) is not int or after<0:raise ValueError('display after must be a nonnegative integer')
    if type(timeout) not in (int,float) or not 0<=timeout<=DISPLAY_WAIT_MAX_S:raise ValueError(f'display timeout_s must be in [0,{DISPLAY_WAIT_MAX_S:g}]')
    if encoded:
        found=bus.encoded(after=after,timeout=float(timeout))
        if found is None:return {'status':'UNCHANGED','publish_seq':bus.published}
        return {'status':'READY','data':RawJSON(found[1]),'publish_seq':found[0]}
    found=bus.wait_for_publish(after=after,timeout=float(timeout))
    if found is None:return {'status':'UNCHANGED','publish_seq':bus.published}
    return {'status':'READY','data':found[1],'publish_seq':found[0]}


# Pause reasons that describe a lost control lease (worker release/disconnect), cleared when a controller acquires it.
LEASE_PAUSE_REASONS=frozenset({'control released','controller disconnected'})


class _Controller(TrialRequests):
    def __init__(self,service,bus,session_id):
        self.service=service;self.bus=bus;self.session_id=session_id
        service.worker_session_id=session_id
        self.lease=None
        self.publication=None
        self.published_model=None
        self.republished=0  # render refreshes that replaced the visual publication: states then name its manifest
        self.loaded=None        # the definition as loaded (before compile adjustments): its physics part pins refreshes
        self.context=None
        self.stream=None
        self.published=0;self.published_at=time.perf_counter()
        self.step_interrupt=threading.Event()
        self.step_reason=None
        self.active_step=None
        self.step_lock=threading.Lock()
        # The episode trial (`trial` kind): judged at reset and every control step, owned by one connection.
        self.trial_lock=threading.Condition()
        self.trial=None;self.trial_owner=None;self.trial_factory=None
        # The `goal` step watcher reads the running trial's own evaluation (never a second evaluator).
        watch=getattr(service,'watch',None)
        if watch is not None:watch.goal_source=self.goal_view
        # The check world (`check_world` kind, app/runtime/session/check_world.py): built by the first job, touched on the owner
        # thread only; a job advances in owner-loop slices and never publishes.
        self.check_world=None;self.check_lock=threading.Condition();self.device=None

    def check_world_request(self,payload):
        """start {id, steps, snapshots, cameras, labels, commit, tree} -> ACCEPTED (queued onto the owner thread; BUSY
        while a job runs); result {timeout_s} -> READY with the last job's {status, out, record[, error]} once it ended,
        else PENDING at the deadline (long-poll on the transport thread)."""
        action=payload.get('action')
        if action=='start':
            object_fields(payload,{'action','id','steps','snapshots','cameras','labels','commit','tree','bake_start','step_budget_s','reuse_only'},'check world start')
            request_id(payload.get('id'))
            return self.bus.call_as('query',self.check_world_start,{k:v for k,v in payload.items() if k!='action'})
        if action!='result':raise ValueError('check world action must be start or result')
        object_fields(payload,{'action','timeout_s'},'check world result')
        with self.check_lock:
            world=self.check_world
            if world is None or (world.result is None and not world.running):raise ValueError('no check world job')
            if world.result is None:self.check_lock.wait(min(float(payload['timeout_s']),DISPLAY_WAIT_MAX_S))
            return {'status':'READY','data':world.result} if world.result is not None else {'status':'PENDING'}

    def check_world_start(self,payload):
        from ars.app.runtime.session.check_world import CheckWorld
        if self.check_world is None:self.check_world=CheckWorld(self.loaded,self.device,self.context)
        if self.check_world.running:return {'status':'BUSY','error':'a check world job is running'}
        self.check_world.start(payload,Path(self.context.path)/'check-world'/payload['id'])
        return {'status':'ACCEPTED'}

    def advance_check_world(self):
        """One slice of the running check world job (owner loop); wakes the result poll when the job ends."""
        if not self.check_world.advance():
            with self.check_lock:self.check_lock.notify_all()

    def close_check_world(self):
        """Drop the check world (render refresh, stop, shutdown); a running job ends INCOMPLETE."""
        world,self.check_world=self.check_world,None
        if world is not None:
            world.close()
            with self.check_lock:self.check_lock.notify_all()

    def interrupt_step(self,payload):
        object_fields(payload,{'client_id','request_id','reason'},'step interrupt')
        if payload.get('reason') not in {'pause','stop','agent interrupt'}:raise ValueError('invalid step interrupt reason')
        with self.step_lock:
            if self.active_step!=(payload.get('client_id'),payload.get('request_id')):
                return {'status':'REJECTED','error':'no matching paced step'}
            self.step_reason=payload['reason'];self.step_interrupt.set()
            return {'status':'ACCEPTED'}

    def publish_geometry(self):
        from ars.app.runtime.session.visual import describe
        ex = self.service.execution
        with self.publication as pub:
            scene = describe(ex,pub)
            scene['generation'] = ex.generation
            if ex.config.cuts_topology:
                scene['topology_revision'] = ex.revision
            if self.republished:
                scene['republication'] = self.republished
            pub.publish(scene)
        self.published_model = ex.model

    def _render_swap(self,config):
        """The execution's config with `config`'s render fields (RENDER_FIELDS and looks), bound to the running scene
        (designated cameras, renderer appearance); returns the previous config. On a binding error the previous config
        is back and the error is raised."""
        import dataclasses
        from ars.base.contracts.scene.config import RENDER_FIELDS
        from ars.world.render.cameras import bind_camera_rig
        from ars.world.render.registry import appearance
        ex=self.service.execution;old=ex.config
        new=dataclasses.replace(old,**{k:getattr(config,k) for k in (*RENDER_FIELDS,'looks')})
        if hasattr(old,'_explicit_physics'):object.__setattr__(new,'_explicit_physics',old._explicit_physics)
        ex.config=new
        try:
            if new.camera_rig is not None:bind_camera_rig(ex,new.camera_rig)
            appearance(ex)
        except BaseException:
            ex.config=old;raise
        return old

    def render_check(self,payload):
        """Whether a candidate definition's render fields bind to the running scene, without applying them: a scene
        write that changes only render fields checks them here (scene_tools) instead of compiling the scene again."""
        from ars.base.project.loading import load_project
        object_fields(payload,{'definition'},'render check')
        try:
            self.service.execution.config=self._render_swap(load_project(payload['definition'])[0])
        except (ValueError,OSError) as exc:
            return {'status':'REJECTED','code':'RENDER_INVALID','error':f'{type(exc).__name__}: {exc}'}
        return {'status':'READY','data':{}}

    def render_refresh(self,payload):
        """Switch to a revision that differs only in render-only fields (SceneReloader render path): its definition
        must hash to `config_sha256` and keep the running physics part (physics_sha256); then the lighting, cameras and
        looks are swapped, the viewport renderer rebuilds and the visual scene is republished. Physics state, history,
        lease and session stay."""
        from ars.base.project.loading import load_project
        object_fields(payload,{'definition','config_sha256'},'render refresh')
        if self.trial is not None:return {'status':'REJECTED','code':'TRIAL_ACTIVE','error':'a trial is active'}
        config,origins=load_project(payload['definition'])
        if config.sha256!=payload['config_sha256']:
            return {'status':'REJECTED','code':'IDENTITY','error':'definition differs from the prepared revision'}
        if config.physics_sha256!=self.loaded.physics_sha256:
            return {'status':'REJECTED','code':'PHYSICS_CHANGED','error':'the revision changes more than render-only fields'}
        try:
            self._render_swap(config)
        except (ValueError,OSError) as exc:
            return {'status':'REJECTED','code':'RENDER_INVALID','error':f'{type(exc).__name__}: {exc}'}
        self.loaded=config
        self.close_check_world()
        if self.stream is not None:self.stream.refresh()
        if self.publication is not None:
            from ars.app.runtime.session.visual_resources import VisualPublication
            self.publication=VisualPublication(self.publication.context,self.session_id)
            self.republished+=1;self.publish_geometry()
        # config.json names the scene this worker runs (episode export and replay check its sha256 against the
        # revision): it moves to the new revision, and lists the refreshes it went through.
        from ars.base.records.artifacts import atomic_json
        path=Path(self.context.path)/'config.json'
        record=json.loads(path.read_text(encoding='utf-8'))
        record.setdefault('render_refreshes',[]).append({'from':record['sha256'],'to':config.sha256,'definition':payload['definition']})
        record.update(effective=config.to_dict(),sources=origins,sha256=config.sha256)
        atomic_json(path,record)
        self.publish()
        return {'status':'READY','data':{'config_sha256':config.sha256,'physics_sha256':config.physics_sha256,
                'manifest_id':self.publication.root['manifest_id'] if self.publication is not None else None}}

    def publish(self,*,reuse=False,judge=True):
        # reuse: right after a command, whose receipt frame already read this step's state back (C7).
        # judge=False: this display refresh carries a step the trial already judged.
        self.service.paced_step=None if self.active_step is None else self.active_step[1]
        state=self.service.publish_state(reuse=True) if reuse else self.service.publish_state()
        if self.publication is not None and (self.service.execution.config.cuts_topology or self.republished):
            ex = self.service.execution
            if ex.config.cuts_topology and ex.model is not self.published_model:
                from ars.app.runtime.session.visual_resources import VisualPublication
                self.publication = VisualPublication(self.publication.context,self.session_id)
                self.publish_geometry()
            state = dict(state, visual_manifest_id=self.publication.root['manifest_id'])
        # The keyword only when it differs from the default, so duck-typed buses keep their one-argument publish.
        with self.trial_lock:
            if getattr(self.service,'publish_readback',True):self.bus.publish(state)
            else:self.bus.publish(state,readback=False)
            trial=self.trial
            if trial is not None and judge:
                events=len(trial.events)
                trial.observe(self.judged(trial,state))
                # Slices of a paced batch do not wake the editor's result poll; the batch's end does.
                if trial.verdict is not None or len(trial.events)!=events or self.active_step is None:self.trial_lock.notify_all()
        self.published+=1;self.published_at=time.perf_counter()
        # A published state may change what the viewport shows; the stream decides when to render.
        if self.stream is not None:self.stream.mark_dirty()

    def check_connection(self):
        if self.lease is not None and not self.lease.alive.is_set():
            self.service.interrupt_history('control disconnected or released')
            self.service.release_particle_constraints('controller disconnected')
            self.service.release_rigid_drags('controller disconnected')
            self.service.pause('controller disconnected');self.lease=None
            self.publish()

    def dispatch(self,connection,message,*,enqueued_at=None,timing=None):
        profile=getattr(self.service,'profile',None)  # set by the worker when ARS_RUN_PROFILE is on; absent on a bare service
        if profile is None:return self._dispatch(connection,message,enqueued_at=enqueued_at,timing=timing)
        started=time.perf_counter()
        result=self._dispatch(connection,message,enqueued_at=enqueued_at,timing=timing)
        elapsed=time.perf_counter()-started
        row=profile['commands'].setdefault(message['command']['name'] if message['kind']=='command' else message['kind'],
                                           dict(n=0,s=0.,max_s=0.,status={}))
        row['n']+=1;row['s']+=elapsed;row['max_s']=max(row['max_s'],elapsed)
        status=result.get('status');row['status'][status]=row['status'].get(status,0)+1
        return result

    def _dispatch(self,connection,message,*,enqueued_at=None,timing=None):
        owner_started=time.perf_counter() if enqueued_at is not None else None
        self.check_connection()
        if not connection.alive.is_set():return {'status':'REJECTED','error':'connection closed'}
        kind=message['kind']
        if kind=='acquire':
            if self.lease not in (None,connection):return {'status':'BUSY','error':'another connection controls this worker'}
            self.lease=connection
            # A pause caused by losing the lease ends being the reason once a controller holds it again (the editor
            # startup releases its own lease, so every page session used to show "control released" until play).
            if not self.service.running and self.service.pause_reason in LEASE_PAUSE_REASONS:
                self.service.pause_reason='paused';self.publish()
            return {'status':'ACQUIRED','client_id':connection.id}
        if kind=='release':
            if self.lease is connection:
                self.service.interrupt_history('control disconnected or released')
                self.service.release_particle_constraints('control released')
                self.service.release_rigid_drags('control released')
                self.service.pause('control released');self.lease=None
                self.publish()
            return {'status':'RELEASED'}
        if kind=='stop':
            if self.lease is not connection:return {'status':'REJECTED','error':'control lease required'}
            self.service.pause('worker stopped')
            self.close_check_world()
            self.service.release_particle_constraints('worker stopped')
            self.service.release_rigid_drags('worker stopped')
            return {'status':'STOPPING'}
        if kind=='carry_export':
            # Scene reload: the state the next revision's worker carries over (ars.scene-carry.v1).
            # Playback pauses and drags/constraints are released (history boundaries) before the export.
            if self.lease is not connection:return {'status':'REJECTED','error':'control lease required'}
            from ars.app.runtime.session.scene_carry import export
            playing=self.service.running
            try:
                self.service.interrupt_history('scene carry export')
                self.service.pause('scene carry export')
                self.service.release_particle_constraints('scene carry export')
                self.service.release_rigid_drags('scene carry export')
                return {'status':'READY','data':export(self.service,playing=playing)}
            finally:self.publish()
        if kind=='render_refresh':
            if self.lease is not connection:return {'status':'REJECTED','error':'control lease required'}
            return self.render_refresh(message['payload'])
        if kind=='render_check':return self.render_check(message['payload'])
        if kind=='manifest':
            if self.publication is None:return {'status':'UNAVAILABLE','error':'VISUAL_PUBLICATION_NOT_REQUESTED'}
            return {'status':'READY','data':self.publication.root}
        if kind=='scene':
            from ars.app.runtime.session.visual import describe
            data=describe(self.service.execution)
            data['generation']=self.service.execution.generation
            return {'status':'READY','data':data}
        command=Command.from_dict(message['command'])
        action = command.payload.get('action', {}) if command.name in {'interaction_begin','interaction_update'} else command.to_dict()
        if self.trial is not None and action.get('name') in {'pin_particles','move_particles','ride_particles','release_particles'}:
            entity = action.get('payload', {}).get('entity')
            if entity in {c.name for c in self.service.execution.config.cloths}:
                return {'status':'REJECTED','error':'cloth pin/move/ride/release commands are forbidden during trials'}
        if command.name in {'pin_particles','move_particles','release_particles','ride_particles','rigid_drag','release_rigid','release_all_rigids','body_drag','release_body_drag'} and self.lease is not connection:
            return {'status':'REJECTED','error':'control lease required'}
        if self.trial is not None and command.name in {'explore_state','set_state'}:
            return {'status':'REJECTED','error':'exploration snapshots and debug set_state are refused during a trial'}
        if command.name in {'explore_state','set_state'} and self.lease is not connection:
            return {'status':'REJECTED','error':'control lease required'}
        if command.name in {'controller_run','base_move','robot_motion','step','reset','targets','actuators','joint_positions','scene_carry','play','pause','tcp_target','static_position','undo','redo','interaction_begin','interaction_update','interaction_end','interaction_abort','checkpoint_restore'} and self.lease is not connection:
            return {'status':'REJECTED','error':'control lease required'}
        paced=command.name in {'robot_motion','base_move','controller_run'} or (command.name=='step' and self.service.step_runner is not None and command.payload['count']>1)
        paced = paced or (command.name=='tcp_target' and 'steps' in command.payload) or 'release_steps' in command.payload or 'ramp_steps' in command.payload
        if paced:
            with self.step_lock:
                self.step_interrupt.clear();self.step_reason=None
                self.active_step=(connection.id,command.request_id)
        try:
            result=self.service.execute(command.to_dict())
            return result
        finally:
            if paced:
                with self.step_lock:self.active_step=None
            if command.name=='checkpoint_restore':self.lease=None
            self.publish(reuse=True)
            if owner_started is not None and timing is not None:
                timing.update(owner_queue_s=owner_started-enqueued_at,
                    owner_dispatch_s=time.perf_counter()-owner_started)


class _OwnerLoop:
    """One owner-thread iteration: commands, scheduled physics, display-rate state, render stream.

    Commands publish state as they finish (paused edits included). Scheduled steps only mark the
    state dirty; it is published at most every PUBLISH_S, and at once when playback stops. Nothing
    consumes every step from the bus: explicit recording samples simulation boundaries.
    The wait is a time.sleep slice (Python 3.11+ uses a high-resolution waitable timer on Windows,
    about 1.8 ms for a 1 ms request) until the next step is due, never longer than POLL_S, so the
    15.6 ms default Windows timer cannot cap the step rate and queued commands wait at most a slice.
    """
    POLL_S=.001
    PUBLISH_S=1/60

    def __init__(self,bus,controller,service,stream,stop,*,pacing=False):
        self.bus=bus;self.controller=controller;self.service=service;self.stream=stream;self.stop=stop
        self.dirty=False
        self.pacing=pacing
        service.execution.step_progress=bus.progress
        controller.batch_runner=self.paced_step
        service.motion_runner=self.paced_step
        controller.display_runner=self.paced_step if pacing else None
        if pacing:service.step_runner=self.paced_step

    def paced_step(self,count,*,before_step=None,after_step=None):
        due=time.perf_counter()
        for _ in (itertools.count() if count is None else range(count)):
            while True:
                if self.stop.is_set():return 'stop'
                if self.controller.step_interrupt.is_set():return self.controller.step_reason
                if self.controller.lease is not None and not self.controller.lease.alive.is_set():
                    return 'controller disconnected'
                now=time.perf_counter()
                if not self.pacing or now>=due:break
                time.sleep(min(self.POLL_S,due-now))
            if before_step is not None:
                reason=before_step(_)
                if reason is not None:return reason
            watch_reason=self.service.advance_steps(1)
            motion_reason=after_step(_) if after_step is not None else None
            if motion_reason is None:motion_reason=watch_reason
            controller=self.controller
            trial=controller.trial
            if trial is not None and ((_+1)%trial.slice_steps==0 or _+1==count):
                # Publish batch progress independently of the per-step Goal observer.
                controller.publish()
                if trial.verdict is not None:return 'pause'
            elif self.pacing and (count is None or _+1<count) and time.perf_counter()-controller.published_at>=self.PUBLISH_S:
                controller.publish(judge=False)
            self.stream.service()
            if before_step is not None:
                if self.stop.is_set():return 'stop'
                if self.controller.step_interrupt.is_set():return self.controller.step_reason
                if self.controller.lease is None or not self.controller.lease.alive.is_set():return 'controller disconnected'
            if motion_reason is not None:return motion_reason
            if self.pacing:
                period=1/(self.service.execution.config.control_hz*self.service.speed)
                due+=period
                if time.perf_counter()-due>=self.service.MAX_STEPS_PER_TICK*period:due=time.perf_counter()
        return None

    def iterate(self):
        published=self.controller.published
        self.bus.pump()
        self.controller.check_connection()
        # A command published after the last step already carries it.
        if self.controller.published!=published:self.dirty=False
        if not self.stop.is_set() and self.service.tick():self.dirty=True
        if self.dirty and (not self.service.running or time.perf_counter()-self.controller.published_at>=self.PUBLISH_S):
            self.controller.publish();self.dirty=False
        if not self.stop.is_set():self.stream.service()
        if self.checking():self.controller.advance_check_world()

    def checking(self):
        world=self.controller.check_world
        return world is not None and world.running

    def wait(self):
        if self.checking():return  # a check world job advances every iteration
        now=time.perf_counter()
        deadline=now+self.POLL_S
        due=self.service.next_tick
        if due is not None:deadline=min(deadline,due)
        if self.dirty:deadline=min(deadline,self.controller.published_at+self.PUBLISH_S)
        if deadline>now:time.sleep(deadline-now)


class _NoStream:
    def mark_dirty(self):pass
    def service(self):pass


class InProcessWorker:
    """The worker's command owner in the caller's thread, without transport or render stream: a controller on `bus`,
    one connection that holds the control lease, and an unpaced owner loop whose `paced_step` runs batch and motion
    steps. For in-process tools that drive a CommandService exactly as the worker does (evaluation's robot playtests).
    The caller owns `service` and `bus` and closes them."""

    def __init__(self,service,bus,session_id):
        self.service=service;self.bus=bus
        self.controller=_Controller(service,bus,session_id)
        self.connection=_Connection()
        self.controller.dispatch(self.connection,{'kind':'acquire'})
        self.loop=_OwnerLoop(bus,self.controller,service,_NoStream(),threading.Event(),pacing=False)

    def dispatch(self,message):
        """One worker message (`{kind, ...}`, e.g. a `command`) from the lease-holding connection; the worker's reply."""
        return self.controller.dispatch(self.connection,message)


def compile_checkpointed(build,checkpoints):
    """(execution, checkpoints, fallback) of build(checkpoints). Boundary checkpoints (segment-trial saves) are an
    optimisation: when a provider check fails on the live solver (e.g. a source pin), the worker logs it and builds
    without them, and a segment trial replays its prefix instead (fallback: the logged row). Any other mode, or a
    build that also fails without checkpoints, raises."""
    from ars.base.contracts.checkpoint import CheckpointMode
    mode=CheckpointMode.parse(checkpoints)
    try:
        return build(checkpoints),checkpoints,None
    except Exception as error:  # noqa: BLE001 - the retry below re-raises faults that are not the checkpoints'
        if not (mode.enabled and mode.protocol=='boundaries'):raise
        fallback=dict(schema='ars.checkpoint-fallback.v1',requested=checkpoints,error=f'{type(error).__name__}: {error}')
        print('ARS_CHECKPOINTS '+json.dumps(fallback),file=sys.stderr,flush=True)
        return build(False),False,fallback


def serve(config_path,context,*,device,use_cuda_graph=True,queue_wait_s=QUEUE_WAIT_S,visual_publication=False,checkpoints=False,allow_ik_objectives=False,trial=None,owner_stdin=False,startup_file=None):
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    from ars.base.records.state import save_state
    from ars.base.contracts.checkpoint import CheckpointMode
    mode=CheckpointMode.parse(checkpoints)
    from ars.app.runtime.session.process import package_digest, write_startup
    pacing=step_pacing()
    started=time.monotonic();sequence=0
    def phase(name, **details):
        nonlocal sequence
        sequence+=1
        event=dict(schema='ars.startup-stage.v1',sequence=sequence,stage=name,elapsed_s=time.monotonic()-started,process=_process_metrics(),**details)
        context.write(f'startup-{sequence:04d}.json',event)
        print('ARS_STARTUP '+json.dumps(event),file=sys.stderr,flush=True)
        if startup_file is not None:write_startup(startup_file,event)
    phase('config_loading')
    config,origins=load_project(config_path)
    if use_cuda_graph=='auto':
        from ars.world.scene.compiler import cuda_graph_supported
        use_cuda_graph=cuda_graph_supported(config,device,checkpoints=checkpoints)
    def write_config(**extra):
        context.write('config.json',{'effective':config.to_dict(),'sources':origins,'sha256':config.sha256,
            'replay':dict(candidate_commit=context.candidate_commit, package_sha256=package_digest(), device=device,
                          use_cuda_graph=use_cuda_graph, allow_ik_objectives=allow_ik_objectives, checkpoints=checkpoints),**extra})
    write_config()
    from ars.world.robots.ik.records import record_objectives
    record_objectives(config,context,allowed=allow_ik_objectives)
    execution=None;server=None;thread=None;stream=None;service=None;controller=None
    profile=new_profile()
    bus=SimBus(queue_wait_s=queue_wait_s);stop=threading.Event();session_id=uuid.uuid4().hex;token=secrets.token_urlsafe(32)
    if owner_stdin:watch_owner(stop)
    try:
        phase('model_physics_initialization')
        def build(value):
            with redirect_stdout(sys.stderr):
                return compile_scene(config,device=device,use_cuda_graph=use_cuda_graph,cache=context.cache,progress=phase,checkpoints=value)
        execution,checkpoints,fallback=compile_checkpointed(build,checkpoints)
        if fallback:
            mode=CheckpointMode.parse(checkpoints)
            write_config(checkpoint_fallback=fallback)
        phase('interaction_preparation')
        service=CommandService(execution,context,realtime=True,recording_policy='operations');service.history.session=session_id;service.profile=profile;controller=_Controller(service,bus,session_id)
        controller.trial_factory=trial;controller.loaded=config;controller.context=context;controller.device=device
        from ars.app.runtime.control.articulation import describe_articulations
        service.articulations=describe_articulations(execution)
        # Entity identities for scene reload carry-over, taken while the model files match the compiled model.
        from ars.app.runtime.session.scene_carry import entity_identities
        service.scene_identities=entity_identities(config)
        # Background IK warnings and objective events go to the worker log (stderr) and never block a command.
        service.allow_ik_objectives=allow_ik_objectives
        service.ik_log=lambda event:print('ARS_IK '+json.dumps(event,default=str),file=sys.stderr,flush=True)
        if execution.model_bindings:
            from ars.world.robots.tcp import descriptors,TcpSolver
            with redirect_stdout(sys.stderr):
                for descriptor in descriptors(execution):
                    solver=TcpSolver(execution,descriptor['instance'],descriptor.get('tcp','default'),allow_objectives=allow_ik_objectives,log=service.ik_log)
                    # Constructors prepare kinematics; user targets are solved on command.
                    # Startup must not fabricate a control request or require an IK success.
                    key=descriptor['instance'] if descriptor.get('tcp','default')=='default' else (descriptor['instance'],descriptor['tcp'])
                    service._tcp_solvers[key]=solver
        from ars.world.render.stream import MESH_CACHE_ENV,WARMUP_ENV,RenderStream,switch_enabled
        # Switches (cache and prewarm switches; see SETUP.md): both default on; turn off to profile or measure cold starts.
        stream=controller.stream=RenderStream(execution,session_id,workdir=context.temporary/'render-stream',
            cache=Path(context.cache)/'render-stream' if switch_enabled(MESH_CACHE_ENV) else None,warm=switch_enabled(WARMUP_ENV))
        phase('state_publication')
        controller.publish()
        phase('physics_ready')
        if visual_publication:
            phase('resource_publication')
            from ars.app.runtime.session.visual_resources import VisualPublication
            controller.publication=VisualPublication(context,session_id)
            controller.publish_geometry()
        class Handler(socketserver.StreamRequestHandler):
            def send(self,value):
                started_send=time.monotonic()
                try:
                    encoded=encode(value)
                    self.wfile.write(encoded);self.wfile.flush()
                    data=value.get('result',{}).get('data')
                    if isinstance(data,dict) and data.get('schema')=='ars.visual-scene.v1':
                        context.write('scene-wire-'+uuid.uuid4().hex+'.json',dict(encoded_bytes=len(encoded),elapsed_s=time.monotonic()-started_send,status='SENT'))
                except Exception as exc:
                    context.write('wire-error-'+uuid.uuid4().hex+'.json',dict(error_type=type(exc).__name__,code=getattr(exc,'code','WIRE_SEND_FAILED'),encoded_bytes=getattr(exc,'encoded_bytes',None),elapsed_s=time.monotonic()-started_send))
                    raise
            def handle(self):
                connection=_Connection()
                pending={}
                try:
                    hello=decode(self.rfile.readline(MAX_LINE+1))
                    object_fields(hello,{'schema','session_id','token'},'hello')
                    if hello.get('schema')!='ars.worker-hello.v1' or hello.get('session_id')!=session_id or not isinstance(hello.get('token'),str) or not secrets.compare_digest(hello['token'],token):
                        self.send({'status':'REJECTED','error':'invalid session or token'});return
                    self.send({'status':'CONNECTED','client_id':connection.id,'session_id':session_id})
                    while not stop.is_set():
                        line=self.rfile.readline(MAX_LINE+1)
                        if not line:return
                        message=decode(line)
                        object_fields(message,{'schema','session_id','id','kind','command','payload'},'worker request')
                        rid=request_id(message.get('id'))
                        kind=message.get('kind')
                        timing={} if checkpoints and kind=='command' else None
                        try:
                            if message.get('schema')!='ars.worker-request.v1' or message.get('session_id')!=session_id:raise ValueError('stale session or protocol')
                            if kind not in ('acquire','release','command','stop','scene','manifest','carry_export','render_refresh','render_check','display','view','frame','bus_stats','interrupt','trial','check_world'):raise ValueError('unsupported worker operation')
                            if kind=='command':Command.from_dict(message.get('command'))
                            elif 'command' in message:raise ValueError('unexpected command payload')
                            if kind in ('view','frame','interrupt','trial','render_refresh','render_check','check_world') and 'payload' not in message:raise ValueError('payload required by view/frame/interrupt/trial/render_refresh/render_check/check_world')
                            if kind not in ('view','frame','display','interrupt','trial','render_refresh','render_check','check_world') and 'payload' in message:raise ValueError('payload accepted only by view/frame/display/interrupt/trial/render_refresh/render_check/check_world')
                            # display/view/frame/bus_stats are read-only slots served on this transport thread, never queued to the owner.
                            if kind=='display':result=_display_result(bus,message.get('payload'),encoded=True)
                            elif kind=='view':result=stream.set_view(connection.id,message['payload'])
                            elif kind=='frame':result=_frame_result(stream.frame(validate_frame_request(message['payload'])['after']))
                            elif kind=='bus_stats':result={'status':'READY','data':bus.stats()}
                            elif kind=='interrupt':result=controller.interrupt_step(message['payload'])
                            elif kind=='trial':result=controller.trial_request(connection,message['payload'])
                            elif kind=='check_world':result=controller.check_world_request(message['payload'])
                            else:
                                key = message.get('command', {}).get('request_id', rid)
                                result = bus.call_as(command_class(kind,message.get('command')),controller.dispatch,
                                    connection,message,request_id=key,requests=pending,
                                    wait_for_completion=kind=='command' and message['command']['name']=='checkpoint_save',
                                    request_body=(kind,message.get('command'),message.get('payload')),
                                    enqueued_at=time.perf_counter() if timing is not None else None,timing=timing)
                        except BusClosed as exc:result={'status':'CLOSED','outcome':exc.outcome,'error':str(exc)}
                        except QueueExpired as exc:result={'status':'not_executed','outcome':exc.outcome,'error':str(exc)}
                        except CommandRecordingError as exc:result={'status':'FAILED_RECORDING','receipt':exc.receipt}
                        except (ValueError,RuntimeError,OSError) as exc:result={'status':'REJECTED','error':str(exc)}
                        try:self.send({'schema':'ars.worker-response.v1','session_id':session_id,'id':rid,'result':result,
                            **({'timing':dict(timing)} if timing else {})})
                        except ValueError as exc:
                            self.send({'schema':'ars.worker-response.v1','session_id':session_id,'id':rid,'result':{'status':'REJECTED','error':str(exc),'code':getattr(exc,'code','WIRE_SERIALIZATION_FAILED')}})
                        if result['status']=='STOPPING':stop.set();return
                except (OSError,ValueError):return
                finally:
                    connection.alive.clear()
                    if controller.trial_owner is connection:controller.end_trial()
                    stream.release(connection.id)
        class Server(socketserver.ThreadingTCPServer):
            daemon_threads=True
            allow_reuse_address=False
        server=Server(('127.0.0.1',0),Handler)
        access=context.write('worker-access.json',{'schema':'ars.worker-access.v1','session_id':session_id,'host':'127.0.0.1','port':server.server_address[1],'token':token})
        thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.05},daemon=True);thread.start()
        phase('resources_ready' if visual_publication else 'worker_ready')
        ready={'schema':'ars.worker-ready.v1',**context.identity(),'session_id':session_id,'access_file':str(access),'config_sha256':config.sha256,'checkpoints':{'enabled':mode.enabled,'protocol':'ars.command.v2' if mode.barrier else 'ars.command.v1','mode':mode.protocol if mode.enabled else None}}
        print(json.dumps(ready),flush=True)
        if startup_file is not None:write_startup(startup_file,ready)
        loop=_OwnerLoop(bus,controller,service,stream,stop,pacing=pacing)
        while not stop.is_set():
            with redirect_stdout(sys.stderr):loop.iterate()
            loop.wait()
        service.pause('worker closing')
        save_state(context,'state.json',execution.snapshot())
        from ars.app.runtime.session.stepping import settle_step_time
        settle_step_time(service)
        result={**context.identity(),'status':'INCOMPLETE' if service.recording_failures else 'CLOSED','session_id':session_id,
                'recording_failures':service.recording_failures,'diagnostics':execution.diagnostics(),'bus':bus.stats(),**_profile_result(profile,execution,device)}
        context.write('manifest.json',result)
        return result
    except BaseException as exc:
        write_failure(context, exc, fault=getattr(execution,'fault',None), session_id=session_id,
                      **({'profile':profile} if profile else {}))
        raise
    finally:
        stop.set();bus.close()
        if server is not None:
            if thread is not None:server.shutdown();thread.join(5)
            server.server_close()
        if controller is not None:controller.close_check_world();controller.close_renderer()
        if stream is not None:stream.close()
        if service is not None:service.close()
        if execution is not None:execution.close()
