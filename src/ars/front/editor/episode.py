"""Editor side of an episode: the worker judges and records the trial (app.evaluation.trial); the editor owns the task,
agent usage, revision requests, pause, boundary saves and the outcome record."""
import asyncio
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from ars.base.contracts.render.appearance import APPEARANCE_ENV
from ars.base.contracts.agent.usage import charged_tokens
from ars.app.runtime.session.worker_client import WorkerClient
from ars.base.records.artifacts import atomic_json
from ars.base.tasks.definition import Task, load_task

CADENCE_S=1/60   # the worker judges every slice of this period; the editor polls the verdict at this rate
KEEP_SAVES=3     # boundary saves a trial keeps besides its marks' (the newest; segment trials resume from these)
DISPLAY_S=1/30   # the editor's own read of the latest sample (agent tools, turn records, pause)


class Episode:
    REVISION_REASON_CHARS=1000

    def __init__(self,startup,*,pause,broadcast,agents=None,restore=None):
        self.startup=startup;self.pause=pause;self.broadcast=broadcast;self.agents=agents
        self.restore=restore;self.requests=[]  # restore(path): checkpoint_restore by the lease holder; requests: trial actions for run()
        self.runner=None;self.outcome=None;self.active=False;self.lock=asyncio.Lock()
        self.finish_lock=asyncio.Lock()
        self.worker_dir=None
        self.preserve_sessions=frozenset();self.record_samples=False
        self.marks=[]  # ars_trial_mark records; start() resets them per episode

    async def start(self,task,*,preserve_sessions=(),record_samples=True,plan_goals=None,goal_evaluation=False):
        async with self.lock:
            if self.active:raise ValueError('episode already active')
            if self.startup.status!='READY':raise ValueError('scene is not ready')
            if self.runner is not None:await self.runner
            raw=task.to_dict() if isinstance(task,Task) else deepcopy(task)
            if raw.get('schema')!='ars.task.v2':raise ValueError('episode requires ars.task.v2')
            self.id=uuid.uuid4().hex
            self.directory=self.startup.context.path
            if not Path(raw['scene']).is_absolute():
                raw['scene']=str((Path(self.startup.config).parent/raw['scene']).resolve())
            path=self.directory/f'episode-{self.id}-task.json'
            path.write_text(json.dumps(raw,indent=2)+'\n',encoding='utf-8')
            await asyncio.to_thread(load_task,path)
            self.started=time.monotonic();self.outcome=None;self.sample=None
            self.counts=dict(teacher_messages=0,teacher_characters=0,policy_writes=0)
            self.turns=set();self.tokens={};self.token_sources={}
            self.preserve_sessions=frozenset(preserve_sessions)
            # The worker records the trial's samples for the seal's ordered Goal check of a continuous recon trial.
            self.record_samples=record_samples
            self.goal_evaluation=None
            self.revision_reason=None
            self.marks=[]  # the agent's ars_trial_mark records of this episode
            self.requests=[]
            self.token_baseline={};self.turn_baseline=set()
            if self.agents is not None:
                for number,session in self.agents.sessions.items():
                    backend=session.backend
                    if backend is None:continue
                    thread=getattr(backend,'thread',None)
                    usage=getattr(backend,'usage',None) or {}
                    self.token_baseline[number,thread]=charged_tokens(usage)
                    turn=getattr(backend,'turn',None)
                    if turn is not None:self.turn_baseline.add((number,thread,turn))
            self.owner=self.startup.owner
            self.revision=getattr(self.owner,'revision',None)
            if self.revision is not None:  # AttachedStartup owners carry no revision
                await asyncio.to_thread(self.write_scene_link,self.revision)
            self.watch=await asyncio.to_thread(WorkerClient,self.owner.access,timeout=35.)
            self.pushed=self.pushed_usage()
            trial=dict(task=str(path),period_s=CADENCE_S,agents=self.agents is not None,
                       usage=self.pushed,samples=str(self.directory/f'episode-{self.id}-samples.npz') if record_samples else None,
                       plan_goals=dict(plan_goals or {}),rollout=getattr(self,'rollout',None) is not None,
                       goal_evaluation=goal_evaluation)
            result=await asyncio.to_thread(self.watch.exchange,'trial',None,{'action':'start','trial':trial})
            if result['status']!='READY':raise ValueError(result.get('error',str(result)))
            self.sample=result['data']['sample']
            self.first_step=self.evaluated_step=self.sample['step']
            # Segment-trial boundary saves when the worker runs boundary checkpoints (app.runtime.session.segments).
            self.boundaries=None
            if (self.sample.get('checkpoints') or {}).get('mode')=='boundaries':
                from ars.app.runtime.session.segments import BoundarySaves
                self.boundaries=BoundarySaves(self.owner.access)
            access=self.owner.access
            self.worker_dir=None
            if isinstance(access,(str,os.PathLike)) and (Path(access).parent/'operations.sqlite').is_file():
                self.worker_dir=Path(access).parent
                self.start_boundary=dict(generation=self.sample['generation'], step=self.first_step,
                                         sequence=self.sample['playback']['receipt_count'])
            self.active=True
            if self.agents is not None:self.agents.log.listeners.add(self.event)
            self.runner=asyncio.create_task(self.run())
            return dict(state='running',episode_id=self.id,cadence_s=CADENCE_S)

    async def resume(self,path,samples,step):
        """A segment trial resumes from a boundary checkpoint (agent_workflows_verified/driver/segment.py resume): the worker's
        trial first takes the source trial's `samples` up to `step` (trial resume, sent by run() on the trial connection),
        then the lease holder restores `path`. The restore receipt; ValueError when refused (the trial is unchanged: a
        refused restore cancels the prepared resume)."""
        if not self.active or self.restore is None:raise ValueError('no running episode can restore a checkpoint')
        result=await self._trial_action(dict(action='resume',samples=str(samples),step=step))
        if result.get('status')!='READY':raise ValueError(f"trial resume {result.get('status')}: {result.get('error')}")
        try:
            return await self.restore(path)
        except ValueError:
            try:
                await self._trial_action(dict(action='resume',samples=None,step=step))
            except ValueError:
                pass  # the episode ended meanwhile: its trial is gone with the prepared resume
            raise

    async def limit_replay(self,step):
        result=await self._trial_action(dict(action='replay_limit',step=step))
        if result['status']!='READY':raise ValueError(result['error'])

    async def replay_evidence(self):
        """All judged samples through the last prefix command, including intermediate worker publishes."""
        from ars.base.records.samples import read_samples
        if self.active:
            try:
                result=await self._trial_action(dict(action='replay_evidence'))
            except ValueError:
                if self.active:raise
            else:
                if result['status']!='READY':raise ValueError(str(result))
                path=Path(result['data'])
                try:return await asyncio.to_thread(read_samples,path)
                finally:path.unlink()
        await asyncio.shield(self.runner)
        return await asyncio.to_thread(read_samples,self.directory/f'episode-{self.id}-samples.npz')

    async def _trial_action(self,payload):
        """Send a trial action on run()'s trial connection; its reply."""
        if not self.active:raise ValueError('the episode ended')
        done=asyncio.get_running_loop().create_future()
        self.requests.append((payload,done))
        return await done

    def boundary_refs(self,receipts):
        """Outcome rows name a checkpoint by id and its checkpoints/ root, never a blob path. Eviction: the saves of the
        trial's marks and its KEEP_SAVES newest other saves get a refs row (retention 'referenced' keeps them); the
        others are marked evicted and pruned from their root now, so multi-MB saves do not fill the root's disk budget
        (a later start at an evicted boundary replays its prefix)."""
        from ars.base.records.checkpoint.store import add_ref, prune
        marks={'mark:'+m['label'] for m in self.marks}
        saved=[r for r in receipts if r.get('path') is not None and 'checkpoint_id' in r]
        kept={id(r) for r in saved if r.get('description',r['label']) in marks}
        others=[r for r in saved if id(r) not in kept]
        kept.update(id(r) for r in others[-KEEP_SAVES:])
        rows=[];roots={}
        for receipt in receipts:
            row=dict(receipt)
            path=row.pop('path',None)
            if path is not None and 'checkpoint_id' in row:
                root=Path(path).parent.parent
                row['root']=str(root);roots.setdefault(str(root),[]).append(row)
                if id(receipt) not in kept:
                    row['evicted']=True
                else:
                    try:
                        add_ref(root,row['checkpoint_id'],f'episode:{self.id}/outcome')
                    except Exception as error:  # noqa: BLE001 - the outcome record is written regardless
                        row['ref_error']=f'{type(error).__name__}: {error}'
            rows.append(row)
        for root,group in roots.items():
            if not any(r.get('evicted') for r in group):continue
            try:
                prune(root,'referenced')
            except Exception as error:  # noqa: BLE001 - eviction frees space; a failure leaves the blobs for run-end retention
                for r in group:
                    if r.get('evicted'):r['evict_error']=f'{type(error).__name__}: {error}'
        return rows

    def write_scene_link(self,revision):
        """episode-<id>-scene.json (ars.recording-scene.v1): the scene this episode's samples replay on
        (app.runtime.media.recording): the revision's definition, its scene repository commit and the appearance profile."""
        from ars.base.project.scene_repo import SceneRepo, SceneRepoError
        try:
            repo=SceneRepo.open(revision['source']);commit=dict(commit=repo.head(),dirty=bool(repo.dirty()))
        except SceneRepoError:
            commit=dict(commit=None,dirty=None)
        appearance=os.environ.get(APPEARANCE_ENV)
        link=dict(schema='ars.recording-scene.v1',config_sha256=revision['config_sha256'],
                  definition=Path(revision['definition']).name,source=revision['source'],**commit,
                  appearance=json.loads(Path(appearance).read_text(encoding='utf-8')) if appearance else None)
        (self.directory/f'episode-{self.id}-scene.json').write_text(json.dumps(link,indent=2)+'\n',encoding='utf-8')

    def event(self,event):
        if not self.active:return
        if event['kind']=='input' and event['state']=='requested' and event['origin']=='teacher':
            self.counts['teacher_messages']+=1
            self.counts['teacher_characters']+=len(event['text'])
        if event['kind']=='policy' and event['state']=='pending' and event['source']=='teacher':
            self.counts['policy_writes']+=1
        self.session_usage()

    def session_usage(self):
        if self.agents is None:return
        for number,session in self.agents.sessions.items():
            backend=session.backend
            if backend is None:continue
            thread=getattr(backend,'thread',None);turn=getattr(backend,'turn',None)
            if turn is not None and (number,thread,turn) not in self.turn_baseline:self.turns.add((number,thread,turn))
            usage=getattr(backend,'usage',None)
            previous=self.token_sources.get(number)
            if usage is not None and (previous is None or previous[0]==thread or previous[1] is not usage):
                self.token_sources[number]=(thread,usage)
                self.tokens[number,thread]=max(self.tokens.get((number,thread),0),
                    max(0,charged_tokens(usage)-self.token_baseline.get((number,thread),0)))

    def pushed_usage(self):
        """The usage only the editor knows (agent counts, tokens, turns), pushed to the worker's trial."""
        self.session_usage()
        tokens={};turns={}
        for (number,_),value in self.tokens.items():tokens[str(number)]=tokens.get(str(number),0)+value
        for number,_,_ in self.turns:turns[str(number)]=turns.get(str(number),0)+1
        return dict(self.counts,tokens=tokens,turns=turns)

    def usage(self):
        return dict(self.pushed_usage(),wall_s=time.monotonic()-self.started,
                    sim_steps=0 if self.sample is None else self.evaluated_step-self.first_step)

    def request_revision(self,episode_id,reason):
        if episode_id!=self.id:raise ValueError('revision request belongs to another episode')
        if not isinstance(reason,str) or not reason.strip() or len(reason)>self.REVISION_REASON_CHARS:
            raise ValueError(f'revision reason must contain 1-{self.REVISION_REASON_CHARS} characters'+
                (f', got {len(reason)}' if isinstance(reason,str) else ''))
        if not self.preserve_sessions:raise ValueError('revision requests require a continuous recon session')
        if self.active:self.revision_reason=reason.strip()

    async def run(self):
        watch=self.watch
        try:
            after=0;revision=None;displayed=time.monotonic()
            while self.active:
                if self.startup.owner is not self.owner:raise RuntimeError('scene reloaded during episode')
                usage=self.pushed_usage()
                if usage!=self.pushed:
                    await asyncio.to_thread(watch.exchange,'trial',None,{'action':'usage','usage':usage})
                    self.pushed=usage
                while self.requests:
                    payload,done=self.requests.pop(0)
                    try:
                        options={'timeout':None} if payload['action'] in ('resume','replay_evidence') else {}
                        done.set_result(await asyncio.to_thread(watch.exchange,'trial',None,payload,**options))
                    except Exception as exc:
                        if watch.closed and payload['action']=='resume':
                            done.set_exception(ConnectionError(f'trial resume: {type(exc).__name__}: {exc}'))
                        else:done.set_exception(ValueError(f'{type(exc).__name__}: {exc}'))
                if self.revision_reason is not None and revision is None:
                    revision=self.revision_reason
                    await asyncio.to_thread(watch.exchange,'trial',None,{'action':'stop','reason':revision})
                result=await asyncio.to_thread(watch.exchange,'trial',None,{'action':'result','after':after,'timeout_s':CADENCE_S})
                if not self.active:return
                if result['status']!='READY':raise RuntimeError(str(result))
                data=result['data']
                after=data['next'];self.evaluated_step=data['step']
                for event in data['events']:
                    if event['kind']=='boundary':self.boundaries.receipts.append(event['receipt'])
                    else:self.rollout.report(event)
                if time.monotonic()-displayed>=DISPLAY_S:
                    self.sample=(await asyncio.to_thread(watch.exchange,'display'))['data'];displayed=time.monotonic()
                    self.owner.published_sample={'session_id':watch.session_id,'state':self.sample}
                if data['done']:
                    verdict=data['verdict']
                    await self.finish(verdict['state'],verdict['reason'],verdict['coord'],verdict['usage'])
                    return
        except Exception as exc:
            if watch.closed:
                for payload,done in self.requests:
                    if payload['action']=='resume' and not done.done():
                        done.set_exception(ConnectionError(f'trial resume: {type(exc).__name__}: {exc}'))
            await self.finish('error',f'{type(exc).__name__}: {exc}',self.coord(),self.usage())
        finally:
            if self.agents is not None:self.agents.log.listeners.discard(self.event)
            while self.requests:
                _,done=self.requests.pop(0)
                if not done.done():done.set_exception(ValueError('the episode ended'))

    def coord(self):
        return None if self.sample is None else {key:self.sample[key] for key in ('worker_session_id','generation','step')}

    async def finish(self,state,reason,coord,usage):
        async with self.finish_lock:
            if self.outcome is not None:return
            self.active=False
            errors=[]
            final=None
            fault=(self.sample or {}).get('health',{}).get('fault')
            async def stop_agents():
                if self.agents is None:return
                async def stop(session):
                    if session.number in getattr(self,'preserve_sessions',()):
                        if getattr(session.backend,'turn',None) is not None:
                            await self.agents.interrupt(session.number,if_running=True)
                    else:
                        try:await self.agents.interrupt(session.number,if_running=True)
                        finally:await self.agents.stop(session.number)
                results=await asyncio.gather(*(stop(s) for s in self.agents.running()),return_exceptions=True)
                errors.extend(str(r) for r in results if isinstance(r,BaseException))
            # The agent turn ends at once, while the worker writes the samples.
            agents=asyncio.ensure_future(stop_agents())
            # End the worker's trial: it stops judging and recording and writes the samples (a large npz can
            # take a minute, so no socket timeout; a dead worker closes the socket and ends the wait).
            try:
                ended=await asyncio.to_thread(self.watch.exchange,'trial',None,{'action':'stop'},timeout=None)
                if ended['status']!='READY':raise RuntimeError(str(ended))
                final=ended['data'];self.sample=final['sample'];self.goal_evaluation=final['goal_evaluation']
            except Exception as exc:errors.append(f'trial end: {type(exc).__name__}: {exc}')
            if final and (verdict:=final.get('verdict')):
                state,reason,coord,usage=(verdict[k] for k in ('state','reason','coord','usage'))
            await asyncio.to_thread(self.watch.close)
            try:
                results=await asyncio.gather(self.pause(self.sample),agents,return_exceptions=True)
                if fault is None and isinstance(results[0],dict):fault=results[0]
                errors.extend(str(r) for r in results if isinstance(r,BaseException))
            except asyncio.CancelledError:
                errors.append('finalization cancelled')
                raise
            finally:
                # A success the worker decided stays a success; finalisation errors are the framework's, kept aside.
                kept=bool(errors) and final is not None and (final.get('verdict') is not None or state=='succeeded')
                self.outcome=dict(state='error' if errors and not kept else state,
                    reason=reason+('; '+ '; '.join(errors) if errors and not kept else ''),coord=coord,usage=usage,
                    **({'finalization_errors':errors} if kept else {}))
                fault=fault or (self.sample or {}).get('health',{}).get('fault')
                if not fault and self.worker_dir is not None and (errors or state=='error'):
                    path=self.worker_dir/'failure.json'
                    if path.is_file():
                        saved=json.loads(path.read_bytes()).get('fault')
                        if saved and saved['generation']==(self.sample or coord or {}).get('generation'):
                            fault=saved
                if fault:
                    self.outcome.update(state='error',reason=fault['error'],fault=fault)
                    if errors:self.outcome['finalization_errors']=errors
                record=dict(schema='ars.episode-outcome.v1',episode_id=self.id,**self.outcome)
                path=self.directory/f'episode-{self.id}-outcome.json'
                atomic_json(path,record)
                try:
                    if final is not None and 'samples_sha256' in final:
                        record['samples_sha256'] = final['samples_sha256']
                        record['agent_budgets'] = self.agents is not None
                        record['task_sha256'] = hashlib.sha256((self.directory/f'episode-{self.id}-task.json').read_bytes()).hexdigest()
                    if getattr(self,'rollout',None) is not None and final is not None:record['goal_results']=final['goal_results']
                    if getattr(self,'boundaries',None) is not None and self.sample is not None:
                        record['checkpoints']=await asyncio.to_thread(self.boundary_refs,await asyncio.to_thread(self.boundaries.finish,self.sample))
                    if final is not None and final['base_tracks']:record['base_tracks']=final['base_tracks']
                except Exception as exc:
                    self.outcome.setdefault('finalization_errors',[]).append(f'{type(exc).__name__}: {exc}')
                try:
                    if self.worker_dir is not None:
                        from ars.base.records.episode_commands import export_episode
                        journal = await asyncio.to_thread(export_episode,self.worker_dir,self.directory/f'episode-{self.id}-commands.json',
                            self.sample['playback']['receipt_count'],self.revision,self.agents is not None,
                            start=self.start_boundary)
                        record['recording'] = {k:journal[k] for k in ('device','deterministic','use_cuda_graph',
                                                                      'candidate_commit','config_sha256')}
                except Exception as exc:
                    self.outcome.setdefault('finalization_errors',[]).append(f'episode artifacts: {type(exc).__name__}: {exc}')
                atomic_json(path,record | self.outcome)
            await self.broadcast(dict(type='episode',**self.outcome))

    async def close(self):
        if self.active:
            self.active=False
            if self.runner is not None:await self.runner
            await self.finish('error','editor closed',self.coord(),self.usage())
        elif self.runner is not None:await self.runner
