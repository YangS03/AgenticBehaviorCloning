"""``rollout_fleet``: episodes on one multi-world Newton execution, one Goal evaluator per world."""
from ars.app.evaluation.actions import Action
from ars.base.tasks.goals import GoalEvaluator,Verdict,finite,finish


class FleetEnv:
    def __init__(self,task,*,num_worlds,device,cache,use_cuda_graph=True,checkpoints=False,context=None,worlds_mode='batched'):
        """worlds_mode='process': one single-world worker process per world (world.scene.process_worlds), for scenes
        the batched execution refuses (deformables, FBA); dict API only (step_controls needs batched worlds)."""
        from ars.world.scene.compiler import compile_scene
        self.task=task
        self.evaluators=[GoalEvaluator(task.goal) for _ in range(num_worlds)]
        self.episodes=[None]*num_worlds;self.done=[True]*num_worlds
        from ars.app.evaluation.checkpoint import EvaluationCheckpoint, attach_service
        if checkpoints and context is None:raise ValueError('checkpoint evaluation requires a RunContext')
        owner=EvaluationCheckpoint(self, num_worlds, fleet=True) if checkpoints else None
        self.execution=compile_scene(task.scene,device=device,cache=cache,use_cuda_graph=use_cuda_graph,num_worlds=num_worlds,checkpoints=checkpoints,checkpoint_context=owner,worlds_mode=worlds_mode)
        self._checkpoint_service=attach_service(self.execution, context) if checkpoints else None

    def reset(self,episodes,states=None,goals=None):
        """Reset the given worlds to new episodes. ``states``: WorldExecution.reset ``initial`` columns, one row per world in
        ``episodes`` order. ``goals``: world -> Goal evaluated in that world from now on (per-world goal parameters)."""
        if not isinstance(episodes,dict) or not episodes:raise ValueError('world to episode mapping required')
        for world,episode_id in episodes.items():
            self.execution.layout.check_world(world);self.task.episode(episode_id)
        from ars.app.evaluation.checkpoint import reset_execution
        if getattr(self.execution,'worlds_mode','batched')=='process':
            # Each worker world seeds its random generators with the episode seed (a separate run with that seed).
            self.execution.reset(tuple(episodes),states,seeds={w:self.task.episode(e)['seed'] for w,e in episodes.items()})
        else:reset_execution(self, tuple(episodes), states)
        for world,episode_id in episodes.items():
            if goals and world in goals:self.evaluators[world]=GoalEvaluator(goals[world])
            self.episodes[world]=self.task.episode(episode_id);self.evaluators[world].reset();self.done[world]=False
        observations = {world:observation for world,observation in self.observe().items() if world in episodes}
        for world, observation in observations.items():self.evaluators[world](observation)
        return observations

    def observe(self):
        return {world:{**s,**self.episodes[world]} for world,s in enumerate(self.execution.snapshots()) if self.episodes[world] is not None}

    def observe_tensors(self):
        return self.execution.observe_tensors()

    def step_controls(self,values,*,world_ids=None):
        """Batched fast path: clamped actuator inputs for the imported robots (one row per world), one physics step,
        the device observation. No per-world GoalEvaluator or done bookkeeping (the dict API keeps them)."""
        self.execution.set_controls(values,world_ids=world_ids);self.execution.step();return self.execution.observe_tensors()

    def step(self,actions):
        active={i for i,done in enumerate(self.done) if not done}
        if not active:raise RuntimeError('no active worlds; reset required')
        if not isinstance(actions,dict) or set(actions)!=active:raise ValueError('exactly one explicit Action per active world required')
        validated={}
        for world,action in actions.items():
            if not isinstance(action,Action) or not isinstance(action.stop_reason,str):raise ValueError('Action required')
            seen=set();commands=[]
            for key,values in action.commands:
                binding=next((b for b in self.execution.bindings if b.effector_id==key),None)
                if key in seen or binding is None:raise ValueError('duplicate or unknown effector')
                from ars.world.physics.core.execution.execution import stored_rounding
                seen.add(key);commands.append((key,binding.validate(values,stored_rounding(self.execution.control.joint_target_q))))
            validated[world]=commands
        for world,commands in validated.items():
            for key,values in commands:
                from ars.app.evaluation.checkpoint import apply_targets
                apply_targets(self,key,values,world_id=world)
        self.execution.step();observations=self.observe();results={};faults=self.execution.world_faults
        for world in sorted(active):
            observation=observations[world];diverged=not finite(observation) or bool(faults[world])
            verdict=Verdict() if diverged else self.evaluators[world](observation)
            terminated,truncated,info=finish(verdict,diverged=diverged,request=actions[world].stop_reason,step=observation['step'],limit=self.task.max_steps,terminate_on_success=self.task.terminate_on_success)
            self.done[world]=terminated or truncated
            results[world]=(observation,info['reward'],terminated,truncated,info)
        return results

    def capture_checkpoint(self):
        return self.execution.capture_checkpoint()

    def restore_checkpoint(self, checkpoint):
        from ars.app.evaluation.checkpoint import restore_checkpoint
        return restore_checkpoint(self, checkpoint)

    def close(self):self.execution.close()


def rollout_fleet(task,provider_spec,episode_ids,context,*,device,num_worlds,use_cuda_graph=True):
    from ars.app.evaluation.actions import make_provider
    from ars.base.records.state import save_state
    import hashlib
    import json
    import importlib.metadata
    from dataclasses import asdict
    ids=tuple(episode_ids);fleet=None;rows=[]
    for episode_id in ids:task.episode(episode_id)
    if not ids or len(set(ids))!=len(ids):raise ValueError('unique nonempty episodes required')
    provider=make_provider(provider_spec,task.scene)
    try:
        context.write("inputs.json",{"task":asdict(task),"provider":provider_spec})
        fleet=FleetEnv(task,num_worlds=num_worlds,device=device,cache=context.cache,use_cuda_graph=use_cuda_graph)
        for start in range(0,len(ids),num_worlds):
            wave={world:episode for world,episode in enumerate(ids[start:start+num_worlds])}
            fleet.reset(wave);histories={world:[] for world in wave}
            for _ in range(task.max_steps):
                observations=fleet.observe();actions={world:provider.act(observations[world]) for world in wave if not fleet.done[world]}
                if not actions:break
                for world,(observation,reward,terminated,truncated,info) in fleet.step(actions).items():
                    histories[world].append({'step':observation['step'],'time_s':observation['time_s'],**info})
                    if terminated or truncated:
                        episode=wave[world];state_name=f'episode-{episode}-state.json'
                        if info.get('close_kind')!='diverged':
                            state={k:v for k,v in observation.items() if k not in {'episode_id','seed','instruction'}}
                            save_state(context,state_name,state)
                        trace=context.write(f'episode-{episode}-trajectory.json',histories[world])
                        rows.append({**task.episode(episode),'world_id':world,'status':'COMPLETE','steps':observation['step'],**info,'trace':str(trace),'trace_sha256':hashlib.sha256(trace.read_bytes()).hexdigest()})
        if len(rows)!=len(ids):raise RuntimeError('not all episodes produced a result')
        report={**context.identity(),'task_sha256':task.task_sha256,'scene_sha256':task.scene.sha256,'provider_sha256':hashlib.sha256(json.dumps(provider_spec,sort_keys=True).encode()).hexdigest(),'dependencies':{n:importlib.metadata.version(n) for n in ('newton','warp-lang','numpy')},'status':'COMPLETE','episodes':sorted(rows,key=lambda r:ids.index(r['episode_id'])),'count':len(ids),'successes':sum(r['success'] for r in rows),'diagnostics':fleet.execution.diagnostics(),'worlds':num_worlds}
        context.write('manifest.json',report);return {**report,'artifact_path':str(context.path)}
    except Exception as exc:
        report={**context.identity(),'status':'INCOMPLETE','episodes':rows,'error':f'{type(exc).__name__}: {exc}'}
        context.write('failure.json',report);return report
    finally:
        if fleet is not None:fleet.close()
