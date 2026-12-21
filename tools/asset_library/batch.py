"""Convert harvested packages in stratified, resumable rounds."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import random
import re
import subprocess
import time
import uuid

from batch_gate import gate_cpu_mask, reserved_gpus, set_process_cpus
import batch_queue
from harvest import atomic
from packages import digest, resolve_package, package_folder

FORMATS = {'.usd', '.usda', '.usdc', '.usdz', '.glb', '.gltf', '.urdf', '.blend', '.fbx', '.obj'}
DEFAULT_SOURCE_ROOT=Path(os.environ.get('ARS_ASSET_LIBRARY_ROOT') or Path.home()/'.ars'/'assets')
CAPS = dict(size=32*2**20, parts=12, joints=11, triangles=500000)


def save(path, value):
    atomic(path,json.dumps(value,indent=2)+'\n')


def category(source, package, meta):
    if meta:
        return meta['group']+'/'+meta['category']
    if source == 'simready':
        return '_'.join(package.split('_')[:2])
    path = Path(package)
    if source == 'geniesim':
        return path.parent.name
    if source == 'robowild' and path.name.startswith('surface_contact'):
        return path.parts[-3]
    return path.name


def catalogue(source):
    manifest = json.loads((source/'manifest.json').read_text())
    categories = {}
    if (source/'manifest.csv').exists():
        with (source/'manifest.csv').open() as stream:
            categories = {r['object_id']:r for r in csv.DictReader(stream)}
    seen = set()
    for key, row in manifest.items():
        if row['status'] != 'complete':
            continue
        name = row['package']
        seen.add(name)
        meta = categories.get(row['id'],{})
        yield dict(source=str(source),key=key,category=row.get('category') or category(source.name,name,meta),
                   archived=bool(row.get('recompression') or manifest.get(name,{}).get('recompression')),
                   size=row.get('size'),parts=int(meta['part_count']) if meta else row.get('part_count'),
                   joints=int(meta['joint_count']) if meta else row.get('joint_count'),triangles=row.get('triangle_count'))
    sums = source/'archives/archives.sha256'
    if source.name == 'simready' and sums.exists():
        for line in sums.read_text().splitlines():
            archive = line.split(maxsplit=1)[1].strip()
            name = archive.removesuffix('.tar.zst')
            if name not in seen:
                yield dict(source=str(source), key=name, category=category(source.name,name,None),
                           size=(source/'archives'/archive).stat().st_size)
                seen.add(name)


def sample(rows, count, seed):
    rng = random.Random(seed)
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        strata[row['source']][row['category']].append(row)
    queues = []
    for groups in strata.values():
        bins = list(groups.values())
        for group in bins:
            rng.shuffle(group)
        rng.shuffle(bins)
        queue = []
        while bins:
            queue.extend(group.pop() for group in bins)
            bins = [group for group in bins if group]
        queues.append(iter(queue))
    selected = []
    while queues and len(selected) < count:
        for queue in queues.copy():
            row = next(queue, None)
            if row is None:
                queues.remove(queue)
            else:
                selected.append(row)
                if len(selected) == count:
                    break
    return selected


def entry(root, row):
    if row.get('entry'):
        name = row['entry']
    elif (root/'.metadata/com.nvidia.simready.root_usds.json').exists():
        entries = json.loads((root/'.metadata/com.nvidia.simready.root_usds.json').read_text())['entries']
        if not entries:
            raise ValueError('NO-SUPPORTED-ENTRY')
        name = next((x for x in entries if x == 'physx/model.usdc'), entries[0])
    elif (root/'physx/model.usdc').is_file():
        name = 'physx/model.usdc'
    else:
        candidates = sorted(p.name for p in root.iterdir() if p.suffix.lower() in FORMATS and p.is_file())
        if not candidates:
            raise ValueError('NO-SUPPORTED-ENTRY')
        if len(candidates) > 1 and 'Aligned.usd' not in candidates:
            raise ValueError('AMBIGUOUS-ENTRY')
        name = 'Aligned.usd' if 'Aligned.usd' in candidates else candidates[0]
    path = (root/name).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in FORMATS:
        raise ValueError('NO-SUPPORTED-ENTRY')
    return path


def reasons(message, fallback):
    if 'COL-PROXY-BUDGET' in message:
        return ['COL-PROXY-BUDGET']
    checks = re.findall(r'\b(?:AC|COL|PHY)-\d+\b', message)
    if checks:
        return sorted(set(checks))
    for phrase, code in [('one-sided joint limit','USD-ONE-SIDED-LIMIT'),
                         ('filters only some colliders','USD-COLLIDER-FILTER'),
                         ('unresolved usd geometry','USD-MISSING-GEOMETRY'),
                         ('rest penetration','REST-PENETRATION'), ('coacd exceeded','COACD-TIMEOUT'),
                         ('ktx2','TEXTURE-KTX2'), ('exr','TEXTURE-EXR'),
                         ('indistinguishable','RENDER-CONTRAST'), ('black foreground','RENDER-BLACK'),
                         ('magenta foreground','RENDER-MAGENTA'), ('no valid depth','RENDER-DEPTH'),
                         ('no-supported-entry','NO-SUPPORTED-ENTRY'), ('ambiguous-entry','AMBIGUOUS-ENTRY')]:
        if phrase in message.lower():
            return [code]
    return [fallback]


def attempt(row, folder, gpu, blender, clock, split_render):
    clock.enter('package')
    root = package_folder(row['source'],row['key'])
    archive=None
    if not root.is_dir() or row.get('archived',True):
        root,archive = resolve_package(row['source'],row['key'])
    src = entry(root,row)
    model = folder/'conversion'
    model_key=model.relative_to(folder.parents[3])
    member=str(src.relative_to(root))
    source=Path(row['source'])
    input_key=f'{archive}::{member}' if archive else str(src.relative_to(source))
    receipt = dict(entry=member, source_sha256=digest(src), model=str(model_key))
    clock.enter('process')
    import process
    process.main([str(src),'--out',str(model),'--blender',blender,'--blender-timeout',str(45*clock.scale),
                  '--collision','round1'], clock=clock,source_input=input_key,derived_model=model_key)
    conversion = json.loads((model/'processing.json').read_text())
    codes = conversion['failed_checks'].copy()
    clock.enter('scene')
    import scene
    scene.main([str(model),'--out',str(folder/'scene')])
    device = 'cpu' if gpu is None else 'cuda:0'
    clock.enter('drop')
    try:
        from ars.app.evaluation.assets.drop_check import check
    except ModuleNotFoundError as exc:
        if exc.name != 'ars.app.evaluation.assets.drop_check':
            raise
        receipt['drop_check'] = 'unavailable'
    else:
        report = check(model/'asset', device=device)
        save(folder/'drop.json', report)
        receipt['drop_check'] = report.get('skipped') or ('passed' if report['ok'] else 'failed')
        if not report['ok']:
            codes.extend(['DROP-'+key.upper() for group in ('rest','drops') for trial in report[group]
                         for key in trial['failures']] or ['DROP-CONTRACT'])
    if split_render and set(codes)<=ELIGIBLE:
        return dict(receipt,outcome='prepared',reasons=codes)
    return qualify(folder,device,blender,clock,receipt,codes)


ELIGIBLE={'COL-02','AC-05-inferred'}


def qualify(folder,device,blender,clock,receipt,codes):
    checks = folder/'checks'
    if set(codes)<=ELIGIBLE:
        clock.enter('render')
        import render_check
        from packages import CACHE
        args = [str(folder/'scene/scene.json'),'--out',str(checks),'--device',device,'--blender',blender]
        render_check.main(args+['--qualify','--resolution','96','--only',*render_check.renderers(),'--cache',str(CACHE.parent/'batch-render')])
        report = json.loads((checks/'checks.json').read_text())
        for name in ('newton_warp','nyx_reference','nyx_fast','ovrtx'):
            result = report.get(name,{})
            # Warp shades diffuse only, so an authored near-black material renders black there. A
            # foreground in the PBR reference render (which applies the same black test) shows it loaded.
            if name=='newton_warp' and 'black foreground' in result.get('error','') and (
                    report.get('nyx_reference',{}).get('foreground_pixels')):
                continue
            if result.get('error'):
                codes.extend(reasons(result['error'],'RENDER-'+name.upper()))
            elif not result.get('foreground_pixels') and name!='ovrtx':
                codes.append('RENDER-UNAVAILABLE-'+name.upper())
    return dict(receipt,outcome='qualified' if not codes else 'deviation' if set(codes)<=ELIGIBLE else 'rejected',
                reasons=sorted(set(codes)))


def present(folder,gpu,blender,clock):
    clock.enter('present')
    import render_check
    from preview import sheet
    result=json.loads((folder/'core.json').read_text())
    model=folder.parents[3]/result['model']
    checks=folder/'checks'
    report=json.loads((checks/'checks.json').read_text())
    try:
        sheet(model/'model.glb',blender,device='GPU' if gpu is not None else 'CPU',timeout=55*clock.scale)
    except subprocess.CalledProcessError:
        if gpu is None:
            raise
        # Concurrent GPU renders can exhaust device memory (Cycles "System is out of GPU memory").
        sheet(model/'model.glb',blender,device='CPU',timeout=55*clock.scale)
    render_check.main([str(folder/'scene/scene.json'),'--out',str(checks),'--only','blender',
                       '--blender',blender,'--blender-timeout',str(55*clock.scale)])
    report.update(json.loads((checks/'checks.json').read_text()))
    save(checks/'checks.json',report)
    if not report['blender'].get('foreground_pixels'):
        result['outcome']='rejected'
        result['reasons']+=reasons(report['blender'].get('error',''),'RENDER-BLENDER')
    return result


def worker(row, folder, gpu, blender, threads, phase, gated):
    from stage_clock import Clock
    os.setsid()
    os.setpriority(os.PRIO_PROCESS,0,max(os.getpriority(os.PRIO_PROCESS,0),19 if gated else 10))
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if gpu is None else str(gpu)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','PXR_WORK_THREAD_LIMIT','VTK_SMP_MAX_THREADS'):
        os.environ[name] = str(threads)
    prepared=json.loads((folder/'prepare.json').read_text()) if phase=='render' else {}
    scale={1:1,2:3,3:6}[row.get('round',1)]
    clock = Clock(folder,scale,prepared.get('seconds',0))
    with (folder/(phase+'.log' if phase!='prepare' else 'attempt.log')).open('w') as log:
        for fd in (1,2):
            os.dup2(log.fileno(), fd)
        try:
            if phase=='present':
                result=present(folder,gpu,blender,clock)
            elif phase=='render':
                result=qualify(folder,'cpu' if gpu is None else 'cuda:0',blender,clock,prepared,prepared['reasons'])
            else:
                result=attempt(row,folder,gpu,blender,clock,row.get('split_render',False))
        except Exception as exc:
            fallback = clock.stage.upper()+('-TIMEOUT' if isinstance(exc,subprocess.TimeoutExpired) else '-'+type(exc).__name__.upper())
            result = dict(outcome='rejected',reasons=reasons(str(exc),fallback),error=str(exc))
        clock.enter(None)
        receipt = receipt_name(row,phase)
        save(folder/receipt,dict(result,stages=clock.seconds,version=str(folder.relative_to(folder.parents[3])),
                                 seconds=sum(clock.seconds.values()),gpu=gpu))


def gpu_load(ids):
    if not ids:
        return {}
    output = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                      '--format=csv,noheader,nounits'],text=True)
    rows = [list(map(int,line.split(','))) for line in output.splitlines()]
    loads = {i:(used,total,util) for i,used,total,util in rows if i in ids}
    if set(ids) != loads.keys():
        raise ValueError('Requested GPU missing from nvidia-smi')
    return loads


def receipt_name(row,phase):
    if phase=='present':
        return 'presentation.json'
    if phase=='prepare' and row.get('split_render',False):
        return 'prepare.json'
    return 'core.json'


def next_round(row):
    if row.get('round',1)!=1:
        return None
    if row.get('outcome')=='skipped' and 'SKIP-COMPLEX' in row['reasons']:
        return 3
    if row.get('outcome')=='rejected' and any(
            c.endswith(('-TIMEOUT','-MEMORY')) or c=='WORKER-INTERRUPTED' for c in row['reasons']):
        return 2


def advance(row,number):
    fields=('outcome','reasons','caps','version','seconds','stages','peak_rss_mib','error',
            'model','entry','source_sha256','drop_check','gpu','from_sample')
    # Explicit entry names from an input manifest also apply on subsequent attempts.
    entry=row.get('entry')
    receipt={k:row.pop(k) for k in fields if k in row}
    if entry:
        row['entry']=entry
    row.setdefault('history',[]).append(dict(receipt,round=1,strategy='cheap'))
    row.update(round=number,strategy='cost-retry' if number==2 else 'complex')


def run_round(state,path,args,assets=None):
    pending = []
    for row in state['assets'] if assets is None else assets:
        if row.get('outcome'):
            continue
        number=row.setdefault('round',1)
        row.setdefault('strategy','cheap')
        profile=state.get('geometry_caps',{}).get(Path(row['source']).name)
        row['split_render']=bool(profile) or number>1
        limits=profile['caps'] if profile else CAPS
        caps = [k for k,v in limits.items() if number==1 and (row.get(k) or 0)>v]
        if caps:
            row.update(outcome='skipped',reasons=['SKIP-COMPLEX'],caps=caps)
            continue
        source = Path(row['source'])
        derived = args.output_root/source.name/'derived' if args.output_root else source/'derived'
        run_id=state['id'] if number==1 else f"{state['id']}-r{number}"
        folder = derived/'batch'/run_id/str(row['index'])
        if (folder/'result.json').exists():
            row.update(json.loads((folder/'result.json').read_text()))
        elif (folder/'presentation.json').exists():
            core=json.loads((folder/'core.json').read_text())
            receipt=json.loads((folder/'presentation.json').read_text())
            receipt['stages']={**core['stages'],**receipt['stages']}
            row.update(receipt,seconds=sum(receipt['stages'].values()))
        elif (folder/'core.json').exists() and not (folder/'present.log').exists():
            core=json.loads((folder/'core.json').read_text())
            if (folder/'prepare.json').exists():
                prep=json.loads((folder/'prepare.json').read_text())
                core['stages']={**prep['stages'],**core['stages']}
                core['seconds']=sum(core['stages'].values())
                save(folder/'core.json',core)
            if core['outcome']=='rejected':
                row.update(core)
            else:
                pending.append((row,folder,'present'))
        elif (folder/'prepare.json').exists() and not (folder/'render.log').exists():
            prepared=json.loads((folder/'prepare.json').read_text())
            if prepared['outcome']=='prepared':
                pending.append((row,folder,'render'))
            else:
                row.update(prepared)
        elif folder.exists():
            row.update(outcome='rejected',reasons=['WORKER-INTERRUPTED'])
        else:
            pending.append((row,folder,'prepare'))
    batch_queue.order_jobs(pending,args.order or ('forward' if args.peer_receipts else None))
    def exchange():
        if args.peer_receipts:
            batch_queue.publish(path.with_suffix('.receipts.json'),state['assets'],args.later_rounds,next_round)
            batch_queue.skip_peer(pending,batch_queue.read_peer(args.peer_receipts))
    exchange()
    allowed=os.sched_getaffinity(0)
    try:
        dispatch(state,path,args,pending,exchange,allowed)
    finally:
        if os.sched_getaffinity(0)!=allowed:
            set_process_cpus(os.getpid(),allowed)


def dispatch(state,path,args,pending,exchange,allowed):
    live = {}
    starts = time.monotonic()
    elapsed = state.setdefault('seconds',0.)
    checkpoint = starts
    while pending or live:
        loads = gpu_load(args.gpus)
        counts = Counter(info['gpu'] for info in live.values())
        rendering={info['gpu'] for info in live.values() if info['phase'] in ('render','present')}
        while True:
            occupied=reserved_gpus()
            gated=bool(occupied)
            cpus=gate_cpu_mask(allowed) if gated else allowed
            if cpus and os.sched_getaffinity(0)!=cpus:
                set_process_cpus(os.getpid(),cpus)
            capacity=min(args.workers,len(cpus)) if gated else args.workers
            if not pending or len(live)>=capacity:
                break
            if gated and (not loads or occupied.issuperset(loads)):
                break
            gpu = None
            index=-1
            row,folder,phase=pending[index]
            if loads and row.get('split_render',False) and phase!='prepare' and not any(
                    i not in occupied and i not in rendering and counts[i]<args.gpu_slots and load[0]<load[1]*.95 for i,load in loads.items()):
                index=next((i for i in range(len(pending)-1,-1,-1) if pending[i][2]=='prepare'),None)
                if index is None:
                    break
                row,folder,phase=pending[index]
            if loads:
                free = [i for i,(used,total,_) in loads.items() if i not in occupied and counts[i]<args.gpu_slots and used<total*.95
                        and (not row.get('split_render') or phase=='prepare' or i not in rendering)]
                if not free:
                    break
                gpu = min(free,key=lambda i:(loads[i][0]/loads[i][1]+loads[i][2]/100+counts[i]/args.gpu_slots,i))
                counts[gpu]+=1
                if phase in ('render','present'):
                    rendering.add(gpu)
            pending.pop(index)
            folder.mkdir(parents=True,exist_ok=phase!='prepare')
            proc = multiprocessing.get_context('fork').Process(target=worker,args=(row,folder,gpu,args.blender,args.threads,phase,gated))
            proc.start()
            live[proc.pid] = dict(proc=proc,row=row,folder=folder,gpu=gpu,phase=phase,peak=0,cpu_limited=gated)
        members = defaultdict(list)
        for stat in Path('/proc').glob('[0-9]*/stat'):
            try:
                fields = stat.read_text().rsplit(')',1)[1].split()
            except (FileNotFoundError,ProcessLookupError):
                continue
            group = int(fields[3])
            if group in live:
                members[group].append((int(stat.parent.name),int(fields[21])*os.sysconf('SC_PAGE_SIZE')))
        for pid,info in list(live.items()):
            proc,folder,row = info['proc'],info['folder'],info['row']
            if gated or info['cpu_limited']:
                for member,_ in members[pid]:
                    if cpus:
                        set_process_cpus(member,cpus)
                    if gated:
                        try:
                            os.setpriority(os.PRIO_PROCESS,member,19)
                        except ProcessLookupError:
                            pass
                info['cpu_limited']=gated
            rss = sum(size for _,size in members[pid])/2**20
            info['peak'] = max(info['peak'],rss)
            if rss>2600*{1:1,2:3,3:6}[row.get('round',1)] and proc.is_alive():
                info['memory'] = True
                proc.kill()
            if proc.is_alive():
                continue
            proc.join()
            for child,_ in members[pid]:
                if child!=pid:
                    try:
                        os.kill(child,signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            result = folder/receipt_name(row,info['phase'])
            if not result.exists():
                journal = folder/'stage.json'
                j = json.loads(journal.read_text()) if journal.exists() else dict(stage='worker',seconds={},since=time.monotonic(),budget=0)
                stages = j['seconds']
                timed = proc.exitcode==-signal.SIGALRM
                stages[j['stage']] = stages.get(j['stage'],0)+(j['budget'] if timed else time.monotonic()-j['since'])
                label = 'COL' if j['stage']=='collision' else j['stage'].upper()
                code = label+'-MEMORY' if info.get('memory') else label+'-TIMEOUT' if timed else f'WORKER-EXIT-{proc.exitcode}'
                save(result,dict(gpu=info['gpu'],outcome='rejected',reasons=[code],version=str(folder.relative_to(folder.parents[3])),stages=stages,seconds=sum(stages.values())))
            receipt=json.loads(result.read_text())
            row['peak_rss_mib']=max(row.get('peak_rss_mib',0),round(info['peak'],1))
            if info['phase']=='render':
                prepared=json.loads((folder/'prepare.json').read_text())
                receipt['stages']={**prepared['stages'],**receipt['stages']}
                receipt['seconds']=sum(receipt['stages'].values())
                save(result,receipt)
            if receipt['outcome']=='prepared':
                pending.append((row,folder,'render'))
            elif info['phase']!='present' and receipt['outcome'] in ('qualified','deviation'):
                pending.append((row,folder,'present'))
            else:
                if info['phase']=='present':
                    core=json.loads((folder/'core.json').read_text())
                    receipt['stages']={**core['stages'],**receipt['stages']}
                    receipt['seconds']=sum(receipt['stages'].values())
                receipt['peak_rss_mib']=row['peak_rss_mib']
                receipt.update(round=row['round'],strategy=row['strategy'])
                save(folder/'result.json',receipt)
                row.update(receipt)
            del live[pid]
        state['seconds'] = elapsed+time.monotonic()-starts
        if time.monotonic()-checkpoint>15:
            save(path,state)
            exchange()
            checkpoint=time.monotonic()
        if live or pending:
            time.sleep(.25)
    save(path,state)


def summarize(state,path):
    import numpy as np
    counts = Counter((r['outcome'],c) for r in state['assets'] for c in r['reasons'] or ['OK'])
    times = defaultdict(list)
    by_source = defaultdict(list)
    measured=[r for r in state['assets'] if not r.get('from_sample') and r.get('outcome')!='peer-completed']
    for r in measured:
        for k,v in r.get('stages',{}).items():
            times[k].append(v)
        if 'seconds' in r:
            times['worker_excluding_present'].append(r['seconds']-r['stages'].get('present',0))
        by_source[r['source']].append(r.get('seconds',0))
    total = sum(map(sum,by_source.values()))
    work = sum(np.mean(v)*state['population'][k] for k,v in by_source.items())
    wall=state['seconds']+state.get('registration_seconds',0)
    peak=max((r.get('peak_rss_mib',0) for r in state['assets']),default=0)
    single=work/total*wall/3600 if total else None
    slots=min(24,int(62*1024/max(1,peak)))
    report = dict(blender_version=state.get('blender_version'),metadata_seconds=state.get('metadata_seconds',0),skip_population=state['skip_population'],registered=sum('registered' in r for r in state['assets']),
                  registration_seconds=state.get('registration_seconds',0),population=state['population'],caps=state.get('geometry_caps',CAPS),cap_counts=state['cap_counts'],
                  counts=[dict(outcome=o,reason=c,count=n) for (o,c),n in sorted(counts.items())],
                  rounds={str(n):dict(Counter(x['outcome'] for r in state['assets']
                          for x in [*r.get('history',[]),r] if x.get('round',1)==n))
                          for n in (1,2,3)},
                  stage_p50_p95={k:np.percentile(v,[50,95]).round(3).tolist() for k,v in times.items()},
                  peak_rss_mib=peak,
                  seconds=wall,assets_per_hour=len(measured)*3600/wall if wall else None,
                  full_hours=single, two_host_hours=single/(1+slots/state['workers']) if single else None,
                  second_host_slots=slots,
                  mapping=state.get('mapping',[]))
    save(path.with_suffix('.summary.json'),report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sources',nargs='*')
    p.add_argument('--source-root',type=Path,default=Path(os.environ.get('ARS_ASSET_ROOT',DEFAULT_SOURCE_ROOT)))
    p.add_argument('--later-rounds',action='store_true',help='Retry cost failures, then process complex skips')
    p.add_argument('--exclude-source',action='append',default=[])
    p.add_argument('--defer-registration',action='store_true',help='Register transferred receipts on the catalogue host')
    p.add_argument('--entries',type=Path,help='JSON array with source, key, entry and optional category')
    p.add_argument('--sample',type=int)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--state',type=Path,required=True)
    p.add_argument('--blender',required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--gpus',nargs='+',type=int,choices=range(4),default=[])
    p.add_argument('--gpu-slots',type=int,default=2)
    p.add_argument('--completed-sample','--completed-state',type=Path,action='append',default=[],
                   help='Carry completed sample or shard receipts into this round')
    p.add_argument('--order',choices=('forward','reverse'),help='Dispatch by portable source/key')
    p.add_argument('--peer-receipts',type=Path,help='Local synchronized copy of the peer completion index')
    p.add_argument('--shard',default='1/1',help='one-based i/n')
    p.add_argument('--output-root',type=Path)
    p.add_argument('--catalogue',type=Path)
    args = p.parse_args()
    if args.source_root.resolve()!=DEFAULT_SOURCE_ROOT and args.catalogue is None:
        args.defer_registration=True
    i,n = map(int,args.shard.split('/'))
    if not 1<=i<=n:
        p.error('shard must be 1..n')
    if args.output_root:
        args.output_root=args.output_root.resolve()
    path = args.state.resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    if min(args.workers,args.threads,args.gpu_slots,args.sample or 1)<1 or args.sample==0:
        p.error('Counts must be positive')
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preparing=time.monotonic()
        if path.exists():
            state = json.loads(path.read_text())
            if 'cap_counts' not in state:
                p.error('Use a new state path for the first-round batch')
            if state.get('output_root'):
                args.output_root=Path(state['output_root'])
            if state.get('catalogue'):
                args.catalogue=Path(state['catalogue'])
        else:
            rows = json.loads(args.entries.read_text()) if args.entries else []
            rows=[r for r in rows if Path(r['source']).name not in args.exclude_source]
            for source in args.sources:
                if Path(source).name in args.exclude_source:
                    continue
                dataset = Path(source)
                if not dataset.is_dir():
                    dataset = args.source_root/source
                rows.extend(catalogue(dataset.resolve()))
            if not rows:
                p.error('Supply sources or --entries')
            for row in rows:
                row['source'] = str(Path(row['source']).resolve())
                row.setdefault('category','unknown')
            from complexity import census
            profiles=census(rows)
            rows = [r for r in rows if int.from_bytes(hashlib.sha256((Path(r['source']).name+'/'+r['key']).encode()).digest()[:8],'big')%n==i-1]
            population = Counter(row['source'] for row in rows)
            chosen = sample(rows,args.sample,args.seed) if args.sample else rows
            state = dict(id=uuid.uuid4().hex,population=population,shard=args.shard,
                         output_root=str(args.output_root) if args.output_root else None,
                         catalogue=str(args.catalogue.resolve()) if args.catalogue else None,
                         blender_version=subprocess.check_output([args.blender,'--version'],text=True).splitlines()[0],
                         geometry_caps=profiles,cap_counts={k:v['skipped'] for k,v in profiles.items()},
                         skip_population=sum(v['skipped'] for v in profiles.values()),
                         assets=[dict(row,index=i) for i,row in enumerate(chosen)])
            from batch_catalogue import mapping
            state['mapping']=mapping(rows)
            state['metadata_seconds']=time.monotonic()-preparing
            save(path,state)
        done={}
        for completed in args.completed_sample:
            previous=json.loads(completed.read_text())
            if not previous.get('done'):
                p.error(f'{completed} has unfinished registrations')
            for r in previous['assets']:
                k=batch_queue.key(r)
                if batch_queue.importable(done.get(k,{}),r):
                    done[k]=r
        for row in state['assets']:
            source=Path(row['source'])
            prior=done.get((source.name,row['key']))
            if batch_queue.importable(row,prior):
                index=row['index']
                row.clear()
                row.update(prior,index=index,source=str(source),from_sample=True)
                if prior.get('version'):
                    derived=args.output_root/source.name/'derived' if args.output_root else source/'derived'
                    tail=Path(prior['version']).parts[-3:]
                    folder=derived.joinpath(*tail)
                    if not (folder/'result.json').is_file():
                        p.error(f'Missing transferred receipt: {folder}')
                    row['version']=str(folder.relative_to(derived.parent))
                    if 'model' in row:
                        row['model']=str(folder.relative_to(derived.parent)/'conversion')
                row.pop('registered',None)
        if any(r.get('round',1)>1 and Path(r['source']).name not in args.exclude_source for r in state['assets']):
            args.later_rounds=True
        if done or args.later_rounds or not state.get('done') or (state.get('registration_deferred') and not args.defer_registration):
            state['workers']=args.workers
            all_assets=state['assets']
            selected=[r for r in all_assets if Path(r['source']).name not in args.exclude_source]
            # Checkpoints keep delegated rows for the later receipt import.
            from batch_catalogue import register_round
            if args.later_rounds:
                from complexity import census
                missing=[r for r in selected if Path(r['source']).name not in state.get('geometry_caps',{})]
                if missing:
                    state.setdefault('geometry_caps',{}).update(census(missing))
                    state['cap_counts']={k:v['skipped'] for k,v in state['geometry_caps'].items()}
                    state['skip_population']=sum(state['cap_counts'].values())
            for number in ((1,2,3) if args.later_rounds else (1,)):
                current=[]
                for row in selected:
                    if next_round(row)==number:
                        advance(row,number)
                    if row.get('round',1)==number:
                        current.append(row)
                run_round(state,path,args,current)
                new=[r for r in current if r.get('outcome') in ('qualified','deviation') and not r.get('registered')]
                if new and not args.defer_registration:
                    started=time.monotonic()
                    register_round(state,path,args,assets=new)
                    state['registration_seconds']=state.get('registration_seconds',0)+time.monotonic()-started
                save(path,state)
            summarize(dict(state,assets=selected),path)
            state['done']=all(r.get('outcome') for r in all_assets)
            state['registration_deferred']=args.defer_registration
            save(path,state)
        if args.peer_receipts:
            batch_queue.publish(path.with_suffix('.receipts.json'),state['assets'],args.later_rounds,next_round,finished=True)


if __name__=='__main__':
    main()
