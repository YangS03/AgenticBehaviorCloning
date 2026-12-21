"""The worker's episode trial requests (`trial` kind) and the trial's judged samples, as the controller's methods
(worker._Controller). A request arrives on a transport thread; whatever touches the execution runs on the owner thread
(start_trial through the bus, goal_step after physics)."""
from ars.base.contracts.validate import object_fields

DISPLAY_WAIT_MAX_S=10.  # longest long-poll of a display, trial result or check world result request


def judged_state(execution,state,containers,contacts):
    from ars.world.physics.probes.contact_forces import contact_pairs
    if containers:
        from ars.world.physics.core.particles.measures import container_regions
        state = dict(state,container_regions=container_regions(execution,containers))
    return dict(state,contact_pairs=contact_pairs(execution)) if contacts else state


class TrialRequests:
    """Mixin of worker._Controller: needs service, bus, trial_lock, trial, trial_owner, trial_factory, batch_runner and
    display_runner."""

    def trial_request(self,connection,payload):
        """start {trial} -> slice_steps and the first sample; usage {usage}; resume {samples, step} (the source trial's
        samples path and the step a following checkpoint_restore returns to: Trial.resume; samples null cancels it after a
        refused restore); replay_evidence {} writes the judged prefix columns (with the applied control stream);
        control_replay {samples} re-issues the control stream recorded in that samples file from the next tick on
        (world.physics.control.stream; samples null stops it); stop {reason} (a revision request);
        camera_use {} -> which renderer draws the designated cameras of an evaluation and why (null: no cameras);
        result {after, timeout_s} -> the verdict once done, events after `after`, the last judged step (long-poll until
        done, a new event, a publish outside a paced batch or the timeout); stop {} ends the trial and returns its
        final record."""
        action=payload.get('action')
        if action=='start':
            object_fields(payload,{'action','trial'},'trial start')
            dirty=self.service.explore.dirty
            if dirty is not None:
                raise ValueError(f"the simulation state was changed by an exploration {dirty['by']} at step {dirty['step']}; "
                                 'reset before a trial (trial evidence never starts from a restored state or a debug set_state write)')
            trial=self.trial_factory(payload['trial'],self.service.execution.config.control_hz)
            from ars.app.runtime.session.hand_queries import hand_contact_sampler
            trial.contact_sampler=hand_contact_sampler(self.service.execution) or getattr(trial,"contact_sampler",None)
            # The first judged sample may read the execution (judged: contact_force leaves), which only the owner thread
            # may touch; this request arrives on a transport thread, so the start runs on the owner, between steps.
            sample=self.bus.call_as('query',self.start_trial,connection,trial,payload['trial'].get('camera_renderer'),
                                    payload['trial'].get('keep_camera_renderer',False))
            kept=self.service.kept_renderer
            return {'status':'READY','data':{'slice_steps':trial.slice_steps,'sample':sample,
                                             **({'camera_use':kept.use} if kept is not None else {})}}
        if action in ('replay_evidence','control_replay'):
            object_fields(payload,{'action'} if action=='replay_evidence' else {'action','samples'},'trial '+action)
            with self.trial_lock:
                if self.trial is None or self.trial_owner is not connection:raise ValueError('no active trial on this connection')
            if action=='replay_evidence':
                # The owner thread reads the recorded stream (device buffers) and the judged columns together.
                return {'status':'READY','data':self.bus.call_as('query',self.write_replay_evidence,connection)}
            stream=None
            if payload['samples'] is not None:
                from ars.base.records.control_stream import contiguous,read_control
                stream=read_control(payload['samples'])
                if stream is None:raise ValueError('control_replay: the samples file holds no applied control stream')
                gap=contiguous(stream)
                if gap:raise ValueError('control_replay: '+gap)
            player=self.bus.call_as('query',self.replay_controls,stream)
            return {'status':'READY','data':player}
        with self.trial_lock:
            trial=self.trial
            if trial is None or self.trial_owner is not connection:raise ValueError('no active trial on this connection')
            if action=='replay_limit':
                object_fields(payload,{'action','step'},'replay limit')
                trial.replay_limit=payload['step']
                return {'status':'READY'}
            if action=='eval_control':
                trial.defer()
                return {'status':'READY'}
            if action=='eval_declare':
                trial.judge_recording(payload.get('waits', ()))
                return {'status':'READY'}
            if action=='camera_use':
                object_fields(payload,{'action'},'trial camera_use')
                kept=self.service.kept_renderer
                return {'status':'READY','data':None if kept is None else kept.use}
            if action=='evaluate':
                object_fields(payload,{'action'},'trial evaluate')
                trial.poll()
                return {'status':'READY','data':trial.evaluation()}
            if action=='usage':
                object_fields(payload,{'action','usage'},'trial usage')
                trial.pushed=payload['usage'];trial.check()
                return {'status':'READY'}
            if action=='resume':
                object_fields(payload,{'action','samples','step'},'trial resume')
                from ars.base.records.samples import read_samples
                from ars.base.records.control_stream import read_control
                source=payload['samples']
                trial.resume(None if source is None else read_samples(source),payload['step'],
                             None if source is None else read_control(source))
                return {'status':'READY'}
            if action=='result':
                object_fields(payload,{'action','after','timeout_s'},'trial result')
                trial.poll()
                if trial.verdict is None and len(trial.events)<=payload['after']:
                    self.trial_lock.wait(min(float(payload['timeout_s']),DISPLAY_WAIT_MAX_S))
                return {'status':'READY','data':trial.status(payload['after'])}
            if action not in ('stop','finish'):
                raise ValueError('trial action must be start, usage, camera_use, resume, replay_evidence, control_replay, result or stop')
            object_fields(payload, {'action'} if action=='finish' else {'action','reason'}, 'trial '+action)
            if 'reason' in payload:
                trial.revision=payload['reason'];trial.check()
                return {'status':'READY'}
            self.end_trial()
        # Detached: no sample follows, so the stream so far covers every judged tick (the owner reads the device buffers).
        control = self.bus.call_as('query',self.stop_control,trial)
        final = trial.end(control)
        return {'status':'READY','data':final['verdict'] if action=='finish' else final}

    def start_trial(self,connection,trial,camera_renderer=None,keep_renderer=False):
        """Owner thread: judge the latest published sample as the trial's first and make `trial` the active one."""
        with self.trial_lock:
            if self.trial is not None:raise ValueError('a trial is already active')
            sample=self.bus.snapshot
            if getattr(self.service,'segments',None) is not None:
                trial.save_boundary = self.service.segments.save
            trial.start(self.judged(trial,sample))
            from ars.world.physics.control.stack import control_stack_of
            stack=control_stack_of(self.service.execution)
            if stack is not None:
                # A recorded trial records the applied control stream from its first sample's step on (one mechanism for
                # every tier: the stack's before_control hook); any earlier recording or replay ends here.
                stack.replay_stream(None);stack.stop_stream()
                if trial.path is not None:
                    stack.record_stream();trial.records_control=True
            self.trial=trial;self.trial_owner=connection
            self.service.trial_camera_renderer=camera_renderer
            self.close_renderer()
            if keep_renderer:
                from ars.world.render.observation import KeptRenderer,camera_use
                config=self.service.execution.config;use=None
                if config.camera_rig is not None:
                    use=dict(camera_use(self.service.execution,[c.view() for c in config.camera_rig.cameras],
                                        camera_renderer or config.camera_renderer,device=self.device)[2],captured=False)
                self.service.kept_renderer=KeptRenderer(use,self.device)
            self.service.goal_step=self.goal_step
            self.service.step_runner=self.batch_runner
        return sample

    def write_replay_evidence(self,connection):
        """Owner thread: write the active trial's judged prefix (columns and applied control stream) next to its
        samples; returns the path."""
        from ars.base.records.samples import write_columns
        with self.trial_lock:
            trial=self.trial
            if trial is None or self.trial_owner is not connection:raise ValueError('no active trial on this connection')
            recorder=self.control_recorder(trial)
            control=trial.control(None if recorder is None else recorder.collect())
            path=trial.path.with_suffix('.prefix.npz')
            write_columns(path,trial.columns,control)
        return str(path)

    def replay_controls(self,stream):
        """Owner thread: replay `stream` through the control stack from the next tick (None: stop a replay)."""
        from ars.world.physics.control.stack import ControlStack
        stack=ControlStack.of(self.service.execution)
        player=stack.replay_stream(stream)
        return None if player is None else dict(first_tick=player.first,last_tick=player.last,
                                                 step=self.service.execution.step_count)

    def control_recorder(self,trial):
        from ars.world.physics.control.stack import control_stack_of
        stack=control_stack_of(self.service.execution) if trial.records_control else None
        return None if stack is None else stack.stream_recorder

    def stop_control(self,trial):
        """Owner thread: end the trial's control stream recording (and a replay); returns the recorded stream or None."""
        self.close_renderer()
        if self.control_recorder(trial) is None:return None
        from ars.world.physics.control.stack import control_stack_of
        stack=control_stack_of(self.service.execution)
        trial.records_control=False
        stack.replay_stream(None)
        return stack.stop_stream()

    def close_renderer(self):
        """Owner thread: drop the camera renderer an evaluation kept between its captures."""
        kept,self.service.kept_renderer=self.service.kept_renderer,None
        if kept is not None:kept.close()

    def goal_step(self):
        with self.trial_lock:
            trial=self.trial
            if trial is None:return False
            if trial.verdict is None:
                events=len(trial.events)
                trial.observe(self.judged(trial,self.service.publish_state()))
                if trial.verdict is not None or len(trial.events)!=events:self.trial_lock.notify_all()
            return trial.verdict is not None or (getattr(trial,'replay_limit',None) is not None and
                                                 trial.sample['step'] >= trial.replay_limit)

    def goal_view(self):
        """The running trial's goal_view(), or None without one (read under trial_lock: end_trial may clear it)."""
        with self.trial_lock:
            trial=self.trial
        return None if trial is None else trial.goal_view()

    def judged(self,trial,state):  # + the last solved contacts when the Goal has contact_force leaves (Trial.contacts)
        return judged_state(self.service.execution,state,getattr(trial,'containers',()),getattr(trial,'contacts',False))

    def end_trial(self):
        with self.trial_lock:
            self.trial=self.trial_owner=None
            self.service.trial_camera_renderer=None
            self.service.goal_step=None
            self.service.step_runner=self.display_runner
            self.trial_lock.notify_all()
