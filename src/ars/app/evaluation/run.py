"""Task rollouts: one episode (``rollout``) or many (``run``, optionally a CPU spawn process pool, one shard per episode joined by manifests)."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import hashlib
import importlib.metadata
import multiprocessing
from pathlib import Path
from ars.base.records.artifacts import RunContext
from ars.base.contracts.validate import read_json
from ars.base.tasks.definition import load_task
from ars.app.evaluation.actions import make_provider


def rollout(task,provider_spec,episode_id,context,*,device,use_cuda_graph=True):
    from ars.app.evaluation.env import Env
    env=None
    identity={**context.identity(),**task.episode(episode_id),'task_name':task.name,'task_sha256':task.task_sha256,'scene_sha256':task.scene.sha256}
    try:
        provider=make_provider(provider_spec,task.scene)
        context.write('inputs.json',{'task':asdict(task),'provider':provider_spec})
        env=Env(task,device=device,cache=context.cache,use_cuda_graph=use_cuda_graph)
        observation,reset=env.reset(episode_id);history=[]
        for _ in range(task.max_steps):
            action=provider.act(observation)
            observation,reward,terminated,truncated,info=env.step(action)
            row={'step':observation['step'],'time_s':observation['time_s'],'action':asdict(action),'terminated':terminated,'truncated':truncated,**info}
            history.append(row)
            if terminated or truncated:break
        from ars.base.records.state import save_state
        if info.get('close_kind')!='diverged':save_state(context,'state.json',env.execution.snapshot())
        context.write('trajectory.json',history)
        result={**identity,'status':'COMPLETE','reset':reset,'steps':observation['step'],**info,'diagnostics':env.execution.diagnostics(),'dependencies':{n:importlib.metadata.version(n) for n in ('newton','warp-lang','numpy')}}
        path=context.write('manifest.json',result)
        return {**result,'manifest':str(path),'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    except Exception as exc:
        result={**identity,'status':'INCOMPLETE','success':False,'error':f'{type(exc).__name__}: {exc}'}
        path=context.write('failure.json',result)
        return {**result,'manifest':str(path),'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    finally:
        if env is not None:env.close()


def _worker(task,provider,episode_id,candidate,root,cache,device,use_cuda_graph):
    context=RunContext.create(task_id='episode-'+task.name,candidate_commit=candidate,root=root,cache=cache)
    return rollout(task,provider,episode_id,context,device=device,use_cuda_graph=use_cuda_graph)


def run(task_path,provider_path,episode_ids,context,*,device,workers=1,use_cuda_graph=True):
    task=load_task(task_path);provider=read_json(provider_path);make_provider(provider,task.scene)
    ids=tuple(episode_ids)
    if not ids or len(set(ids))!=len(ids):raise ValueError('nonempty unique episode IDs required')
    for episode_id in ids:task.episode(episode_id)
    if type(workers) is not int or workers<1:raise ValueError('positive worker count required')
    if workers>1 and not device.startswith('cpu'):raise ValueError('P3a Pool supports CPU workers only; GPU Fleet is a separate executor')
    options=(context.candidate_commit,context.path/'shards',context.cache,device,use_cuda_graph)
    results={}
    if workers==1:
        for episode_id in ids:results[episode_id]=_worker(task,provider,episode_id,*options)
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            pending={pool.submit(_worker,task,provider,i,*options):i for i in ids}
            for future in as_completed(pending):
                i=pending[future]
                try:results[i]=future.result()
                except Exception as exc:results[i]={'episode_id':i,'status':'INCOMPLETE','success':False,'error':f'{type(exc).__name__}: {exc}'}
    rows=[results[i] for i in ids]
    report={**context.identity(),'status':'COMPLETE' if all(r['status']=='COMPLETE' for r in rows) else 'INCOMPLETE','task_sha256':task.task_sha256,'provider_sha256':hashlib.sha256(Path(provider_path).read_bytes()).hexdigest(),'workers':workers,'episodes':rows,'successes':sum(r['status']=='COMPLETE' and r['success'] for r in rows),'count':len(rows)}
    context.write('manifest.json',report)
    return {**report,'artifact_path':str(context.path)}
