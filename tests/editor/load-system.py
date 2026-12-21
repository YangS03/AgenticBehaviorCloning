"""Run the formal CLI and verify transport, geometry identity and physical non-interference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import threading
import traceback
import urllib.request
import urllib.error
from urllib.parse import urlsplit, parse_qs
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.worker_client import WorkerClient
from ars.app.runtime.session.process import package_digest


def playwright_module():
    """Playwright entry for the browser checks: set PLAYWRIGHT_MODULE to a playwright index.mjs URI."""
    return os.environ.get('PLAYWRIGHT_MODULE') or '' 


def difference(a,b):
    if isinstance(a,list):return max((difference(x,y) for x,y in zip(a,b,strict=True)),default=0.)
    return abs(a-b)



def lifecycle(work,repo):
    """Exercise real CLI failure, owner cancellation and retries without a browser fixture server."""
    ctx=RunContext.create(task_id='ui-01-load-lifecycle',candidate_commit=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),root=work/'evidence',cache=work/'test-cache')
    result=dict(status='IN_PROGRESS',checks=[],artifact_path=str(ctx.path));server=work/'envs/server/Scripts/python.exe';worker=work/'envs/worker/Scripts/python.exe'
    for mode in ['config-retry','invalid-device','missing-editor']:
        process=None;ready=None;case=dict(mode=mode,status='IN_PROGRESS');started=time.monotonic()
        folder=ctx.path/mode;folder.mkdir();config=folder/'scene.json';config.write_text('{broken' if mode=='config-retry' else (repo/'tests/fixtures/drop.json').read_text(),encoding='utf8')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        command=[str(server),'-I','-B','-m','ars','editor',str(config),'--worker-python',str(worker),'--device','cuda:999' if mode=='invalid-device' else 'cpu','--candidate',ctx.candidate_commit,'--port',str(port),'--output-root',str(folder/'data'),'--cache-root',str(folder/'cache')]
        if mode=='missing-editor':command+=['--editor-root',str(folder/'absent')]
        out=folder/'stdout.log';err=folder/'stderr.log'
        try:
            with out.open('wb') as stdout,err.open('wb') as stderr:process=subprocess.Popen(command,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            if mode=='missing-editor':
                assert process.wait(10)==2;assert 'editor assets missing' in err.read_text();assert 'editor-http-ready' not in out.read_text();case['checks']=['missing installed assets reject before HTTP event'];case['status']='PASS';continue
            deadline=time.monotonic()+15;http=None
            while time.monotonic()<deadline:
                for line in out.read_text().splitlines():
                    value=json.loads(line)
                    if value.get('schema')=='ars.editor-http-ready.v1':http=value
                if http:break
                time.sleep(.05)
            assert http;parsed=urlsplit(http['url']);base=f'{parsed.scheme}://{parsed.netloc}';assert not parsed.fragment,'ready URL must not carry credentials'
            def request(path,data=None,owner=False):
                headers={}
                if data is not None:headers['Content-Type']='application/json'
                req=urllib.request.Request(base+path,data=json.dumps(data).encode() if data is not None else None,headers=headers)
                try:
                    with urllib.request.urlopen(req,timeout=15) as response:return response.status,json.load(response)
                except urllib.error.HTTPError as exc:return exc.code,None
            def until(states,budget=90):
                deadline=time.monotonic()+budget
                while time.monotonic()<deadline:
                    status=request('/startup')[1]
                    if status['status'] in states:return status
                    time.sleep(.05)
                raise TimeoutError('lifecycle terminal state missing')
            failed=until({'FAILED'});case['failure']=failed;case['checks']=['HTTP remains available on actual initialization failure']
            if mode=='invalid-device':
                logs=list((folder/'data/runs/editor').glob('*/worker-0000-stderr.log'));assert logs and 'cuda:999' in logs[0].read_text();case['status']='PASS';continue
            env={**os.environ,'PLAYWRIGHT_MODULE':playwright_module()}
            browser=subprocess.run(['node',str(repo/'tests/editor/load-browser.mjs'),str(Path(http['artifact_path'])/'editor-http-ready.json'),str(folder/'browser-failure'),'--failed'],env=env,capture_output=True,text=True,encoding='utf8',timeout=60)
            (folder/'browser.log').write_text(browser.stdout+'\n'+browser.stderr,encoding='utf8');assert browser.returncode==0,browser.stderr
            case['checks'].append('real failed page preserves diagnostic text; every local page may restart (no startup owner)')
            config.write_text((repo/'tests/fixtures/drop.json').read_text(),encoding='utf8')
            code,retry=request('/startup/retry',{'attempt_id':failed['attempt_id']});assert code==200 and retry['attempt_id']!=failed['attempt_id']
            assert request('/startup/cancel',{'attempt_id':failed['attempt_id']},True)[0]==409
            # Wait until a real child has started, then cancel the same owned attempt twice.
            deadline=time.monotonic()+15
            while time.monotonic()<deadline:
                status=request('/startup')[1]
                if status['stage'] not in {'config_loading','worker_starting'}:break
                time.sleep(.02)
            assert status['status']=='LOADING'
            for _ in range(2):assert request('/startup/cancel',{'attempt_id':retry['attempt_id']},True)[0]==200
            cancelled=until({'CANCELLED','FAILED'});assert cancelled['status']=='CANCELLED';case['cancelled']=cancelled
            code,restarted=request('/startup/retry',{'attempt_id':cancelled['attempt_id']},True);assert code==200
            success=until({'READY','FAILED'});assert success['status']=='READY',success
            events=[json.loads(line) for line in out.read_text().splitlines()];ready=next(e for e in events if e.get('schema')=='ars.editor-ready.v1')
            async def protocol():
                import aiohttp
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(base+'/ws') as ws:
                        await ws.send_json({'schema':'ars.editor-hello.v1'});response=await ws.receive_json();assert response['code']=='PROTOCOL_UNSUPPORTED'
            import asyncio
            asyncio.run(protocol());case['checks']+=['retry needs no startup owner; old attempt cannot cancel','real child cancel acknowledged before terminal state; repeated cancel idempotent','retry creates new attempt and reaches READY','old browser protocol explicitly rejected'];case['status']='PASS'
        except Exception as exc:case.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
        finally:
            if ready:
                with WorkerClient(ready['access_file']) as client:client.exchange('acquire');client.exchange('stop')
                time.sleep(.5)
            if process and process.poll() is None:process.terminate();process.wait(10)
            case['duration_s']=time.monotonic()-started;result['checks'].append(case)
    result['status']='PASS' if all(c['status']=='PASS' for c in result['checks']) else 'FAIL';ctx.write('report.json',result);print(json.dumps(result),flush=True);return 0 if result['status']=='PASS' else 1



def baseline_physics(work,repo):
    ctx=RunContext.create(task_id='ui-01-load-baseline-physics',candidate_commit=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),root=work/'evidence',cache=work/'cache')
    interpreter=work/'baseline-envs/worker/Scripts/python.exe';scene=repo/'examples/mobile-robots/multi_robots/scene.json'
    report=dict(status='IN_PROGRESS',scope='LOAD-A frozen wheel, full unchanged scene, first CUDA step without editor/manifest/browser',artifact_path=str(ctx.path),config_file_sha256=hashlib.sha256(scene.read_bytes()).hexdigest())
    report['python_digest']=subprocess.check_output([str(interpreter),'-I','-B','-c','from ars.app.runtime.session.process import package_digest;print(package_digest())'],text=True).strip()
    command=[str(interpreter),'-I','-B','-m','ars','worker',str(scene),'--device','cuda:0','--candidate',ctx.candidate_commit,'--output-root',str(ctx.path/'data'),'--cache-root',str(work/'cache')]
    started=time.monotonic();process=None
    try:
        out=ctx.path/'stdout.log';err=ctx.path/'stderr.log'
        with out.open('wb') as stdout,err.open('wb') as stderr:process=subprocess.Popen(command,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        ready=None
        while time.monotonic()-started<600:
            lines=out.read_text().splitlines()
            if lines and lines[0].endswith('}'):ready=json.loads(lines[0]);break
            if process.poll() is not None:raise RuntimeError('baseline worker exited before ready')
            time.sleep(.1)
        assert ready;report['ready_s']=time.monotonic()-started
        with WorkerClient(ready['access_file']) as client:
            assert client.exchange('acquire')['status']=='ACQUIRED';state=client.exchange('display')['data'];report['model_count']=len(state.get('model_robots',[]))
            import uuid
            result=client.exchange('command',dict(schema='ars.command.v1',request_id=uuid.uuid4().hex,generation=state['generation'],name='step',payload={'count':1}));report['first_step_result']=result
            report['status']='PASS' if result['status']=='APPLIED' else 'PHYSICS_FAIL_REPRODUCED'
    except Exception as exc:report.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
    finally:
        if process and process.poll() is None:
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,timeout=15,creationflags=subprocess.CREATE_NO_WINDOW);process.wait(10);report['owned_process_tree_stopped']=True
        report['duration_s']=time.monotonic()-started;ctx.write('report.json',report);print(json.dumps(report),flush=True)
    return 0


def main():
    parser=argparse.ArgumentParser();parser.add_argument('work',type=Path);parser.add_argument('repo',type=Path)
    parser.add_argument('--scene',required=True);parser.add_argument('--device',required=True)
    parser.add_argument('--mode',choices=['wheel','source'],default='wheel');parser.add_argument('--cache',choices=['cold','hot'],default='hot')
    parser.add_argument('--baseline-physics',action='store_true');parser.add_argument('--startup-checks',action='store_true');parser.add_argument('--cache-root',type=Path);parser.add_argument('--browser',action='store_true');parser.add_argument('--keep',action='store_true');parser.add_argument('--eager',action='store_true');parser.add_argument('--label',default='case')
    args=parser.parse_args();work=args.work.resolve();repo=args.repo.resolve()
    if args.baseline_physics:return baseline_physics(work,repo)
    if args.startup_checks:return lifecycle(work,repo)
    ctx=RunContext.create(task_id='ui-01-load-test',candidate_commit=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),root=work/'evidence',cache=work/'test-cache')
    cache=args.cache_root.resolve() if args.cache_root else (ctx.path/'cold-cache' if args.cache=='cold' else work/'cache')
    envs=work/('source-envs' if args.mode=='source' else 'envs')
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    command=[str(envs/'server/Scripts/python.exe'),'-I','-B','-m','ars','editor',str(repo/args.scene),'--worker-python',str(envs/'worker/Scripts/python.exe'),'--device',args.device,'--candidate',ctx.candidate_commit,'--port',str(port),'--output-root',str(ctx.path/'data'),'--cache-root',str(cache)]
    if args.mode=='source':command+=['--editor-root',str(repo/'src/ars/front/editor/web')]
    if args.eager:command+=['--eager']
    report=dict(label=args.label,scene=args.scene,device=args.device,mode=args.mode,cache=args.cache,cache_scope='fresh root' if args.cache=='cold' else 'shared root; warm status requires measured hits',graph_requested=not args.eager,python_digest=package_digest(),command=command,checks=[],timings={},status='IN_PROGRESS',artifact_path=str(ctx.path))
    editor_file=(repo/'src/ars/front/editor/web/app.js') if args.mode=='source' else (envs/'server/Lib/site-packages/ars/front/editor/web/app.js')
    report['frontend_sha256']=hashlib.sha256(editor_file.read_bytes()).hexdigest()
    report['runner_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['browser_test_sha256']=hashlib.sha256((repo/'tests/editor/load-browser.mjs').read_bytes()).hexdigest()
    report['config_file_sha256']=hashlib.sha256((repo/args.scene).read_bytes()).hexdigest()
    report['python_digest']=subprocess.check_output([str(envs/'server/Scripts/python.exe'),'-I','-B','-c','from ars.app.runtime.session.process import package_digest;print(package_digest())'],text=True).strip()
    process=None;client=None;ready=None;http=None;started=time.monotonic()
    out=ctx.path/'server-stdout.log';err=ctx.path/'server-stderr.log'
    sampling_stop=threading.Event();gpu_samples=[]
    def sample_gpu():
        while not sampling_stop.is_set():
            try:
                probe=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.used,driver_version','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                gpu_samples.append(dict(elapsed_s=time.monotonic()-started,returncode=probe.returncode,device_memory_csv=probe.stdout.strip()))
            except (OSError,subprocess.SubprocessError) as exc:
                gpu_samples.append(dict(status='NOT_AVAILABLE',error=type(exc).__name__));return
            sampling_stop.wait(2)
    sampler=threading.Thread(target=sample_gpu,daemon=True);sampler.start()
    try:
        with out.open('wb') as stdout,err.open('wb') as stderr:
            process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        deadline=started+620;http=None;events=[]
        while time.monotonic()<deadline:
            lines=out.read_text(encoding='utf8').splitlines()
            for line in lines:
                try:event=json.loads(line)
                except ValueError:continue
                if event.get('schema')=='ars.editor-http-ready.v1' and http is None:
                    http=event;report['timings']['http_event_s']=time.monotonic()-started
                    parsed=urlsplit(http['url']);base=f'{parsed.scheme}://{parsed.netloc}'
                    def request(path,headers=None):
                        req=urllib.request.Request(base+path,headers=dict(headers or {}))
                        try:
                            with urllib.request.urlopen(req,timeout=30) as response:return response.status,response.read(),dict(response.headers)
                        except urllib.error.HTTPError as exc:return exc.code,exc.read(),dict(exc.headers)
                    assert request('/')[0]==200;report['timings']['http_accessible_s']=time.monotonic()-started
                    assert not http['imports'];report['checks'].append('HTTP accessible before physics readiness; server has no engine imports')
                if event.get('schema')=='ars.editor-ready.v1':ready=event
            if ready:break
            if http:
                code,raw,_=request('/startup');state=json.loads(raw)
                if not events or state['sequence']!=events[-1]['sequence']:events.append({k:v for k,v in state.items() if k!='session_id'})
                if state['status']=='FAILED':raise RuntimeError(json.dumps(state['error']))
            if process.poll() is not None:raise RuntimeError('server exited '+str(process.returncode))
            time.sleep(.1)
        if ready is None:raise TimeoutError('test exceeded frozen startup budget')
        report['timings']['published_s']=time.monotonic()-started;report['startup_events']=events
        worker_dir=Path(ready['access_file']).parent
        report['worker_stages']=[json.loads(p.read_text()) for p in sorted(worker_dir.glob('startup-*.json'))]
        report['process_metrics']={key:max((stage['process'][key] for stage in report['worker_stages'] if key in stage.get('process',{})),default=None) for key in ['cpu_s','rss_bytes','peak_rss_bytes','private_bytes','io_read_bytes','io_write_bytes']}
        root=json.loads((worker_dir/'visual-manifest.json').read_text());report['manifest']={k:root[k] for k in ['manifest_id','resource_count','resource_bytes','export']}
        report['config_sha256']=root['header']['config_sha256'];report['page_sha256']=[p['sha256'] for p in root['pages']]
        assert root['session_id']==ready['session_id'];desc={**root['header']}
        for key,kind in root['sections'].items():desc[key]={} if kind=='dict' else []
        sizes=[]
        for info in root['pages']:
            code,raw,_=request(f"/manifest/{root['manifest_id']}/pages/{info['index']}")
            assert code==200 and len(raw)==info['bytes'] and len(raw)<=root['budgets']['page_bytes'] and hashlib.sha256(raw).hexdigest()==info['sha256']
            page=json.loads(raw);assert page['manifest_id']==root['manifest_id'];sizes.append(len(raw))
            for record in page['records']:
                if root['sections'][record['section']]=='dict':desc[record['section']][record['key']]=record['value']
                else:desc[record['section']].append(record['value'])
        report['page_bytes']=sizes;report['shape_count']=len(desc['shapes']);report['tcp_count']=len(desc['robots']);report['deformable_count']=len(desc['deformables'])
        max_chunk=0;bytes_read=0
        for key,meta in desc['resources'].items():
            digest=hashlib.sha256()
            for offset in range(0,meta['bytes'],root['budgets']['resource_chunk_bytes']):
                code,raw,_=request(f"/manifest/{root['manifest_id']}/resources/{key}?offset={offset}")
                assert code==200 and len(raw)==min(root['budgets']['resource_chunk_bytes'],meta['bytes']-offset)
                max_chunk=max(max_chunk,len(raw));bytes_read+=len(raw);digest.update(raw)
            assert digest.hexdigest()==meta['sha256']
        report['download_bytes']=bytes_read;report['max_chunk_bytes']=max_chunk;report['checks'].append('all manifest pages and raw resource lengths/hashes verified')
        for target,headers,expected in [('/startup',{'Origin':'http://evil.invalid'},403),('/startup',{'Host':'evil.invalid'},403),(f"/manifest/wrong/pages/0",{},409),(f"/manifest/{root['manifest_id']}/resources/"+'0'*64,{},404),(f"/manifest/{root['manifest_id']}/pages/-1",{},404)]:
            assert request(target,headers)[0]==expected
        report['checks'].append('origin, host, stale manifest and non-manifest resource rejection')
        if args.browser:
            env={**os.environ,'PLAYWRIGHT_MODULE':playwright_module()}
            browser=subprocess.run(['node',str(repo/'tests/editor/load-browser.mjs'),str(Path(ready['artifact_path'])/'editor-ready.json'),str(ctx.path/'browser')],env=env,capture_output=True,text=True,encoding='utf8',timeout=240)
            (ctx.path/'browser-console.log').write_text(browser.stdout+'\n'+browser.stderr,encoding='utf8');report['browser_exit']=browser.returncode
            report['browser']=json.loads((ctx.path/'browser/browser.json').read_text(encoding='utf8'))
            if report['browser'].get('render_status')!='PASS':raise RuntimeError('browser rendering validation failed')
        client=WorkerClient(ready['access_file']);assert client.exchange('acquire')['status']=='ACQUIRED'
        def command(name,payload=None):
            import uuid
            generation=client.exchange('display')['data']['generation']
            result=client.exchange('command',dict(schema='ars.command.v1',request_id=uuid.uuid4().hex,generation=generation,name=name,payload=payload or {}))
            if result['status']!='APPLIED':raise RuntimeError(str(result))
            return result
        before=client.exchange('display')['data'];model_names=[m['instance'] for m in before.get('model_robots',[])]
        report['model_count']=len(model_names);report['model_names']=model_names
        action_results=[]
        for model in before.get('model_robots',[]):
            values=dict(model['inputs'])
            if not values:continue
            name=next(iter(values));limits=next((robot['ranges'].get(name) for robot in desc['robots'] if robot['instance']==model['instance'] and name in robot['ranges']),None)
            value=values[name]+.001
            if limits:value=max(limits[0],min(limits[1],value))
            receipt=command('actuators',dict(instance=model['instance'],values={name:value}));action_results.append(dict(instance=model['instance'],actuator=name,status=receipt['status']))
        report['actuator_checks']=action_results
        if action_results:
            version=command('history')['data']['version'];command('undo',{'expected_version':version})
            version=command('history')['data']['version'];command('redo',{'expected_version':version})
            report['checks'].append('all declared model instances accept native actuator input; control undo/redo operates')
        traces=[]
        for trial in range(2):
            command('reset');trace=[]
            for step in range(3):
                if trial:
                    for info in root['pages']:assert request(f"/manifest/{root['manifest_id']}/pages/{info['index']}")[0]==200
                    with WorkerClient(ready['access_file']) as observer:
                        observed=observer.exchange('display')['data'];assert observed['step']==step
                command('step',{'count':1});state=client.exchange('display')['data']
                trace.append({key:state[key] for key in ['body_q','body_qd','joint_q','joint_qd','particle_q','particle_qd'] if key in state})
            traces.append(trace)
        errors={key:max(difference(a[key],b[key]) for a,b in zip(*traces,strict=True)) for key in traces[0][0]}
        report['physics']={'threshold':0,'max_errors':errors,'status':'PASS' if all(x==0 for x in errors.values()) else 'FAIL','scope':'same worker reset trajectories, 3 steps with/without repeated manifest/observer reads'}
        command('reset');assert client.exchange('release')['status']=='RELEASED';client.close();client=None
        report['checks'].append('manifest and observer reads do not create control/history operations')
        report['status']='PASS' if report['physics']['status']=='PASS' and report.get('browser_exit',0)==0 else 'PARTIAL_PHYSICS_FAIL'
        report['ready_file']=str(Path(ready['artifact_path'])/'editor-ready.json')
    except Exception as exc:
        report.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
    finally:
        if client:client.close()
        if process and not args.keep:
            if not ready and http:
                try:
                    _,raw,_=request('/startup');latest=json.loads(raw)
                    req=urllib.request.Request(base+'/startup/cancel',data=json.dumps({'attempt_id':latest['attempt_id']}).encode(),headers={'Content-Type':'application/json'},method='POST')
                    with urllib.request.urlopen(req,timeout=30):pass
                    for _ in range(450):
                        _,raw,_=request('/startup')
                        if json.loads(raw)['status'] in {'CANCELLED','FAILED'}:break
                        time.sleep(.1)
                except Exception as exc:report['cleanup_error']=str(exc)
            if ready:
                try:
                    with WorkerClient(ready['access_file']) as closer:
                        closer.exchange('acquire');report['worker_stop']=closer.exchange('stop')['status']
                except Exception as exc:report['close_error']=str(exc)
                for _ in range(100):
                    manifest_path=Path(ready['access_file']).parent/'manifest.json'
                    if manifest_path.exists():
                        report['worker_shutdown']=json.loads(manifest_path.read_text());break
                    time.sleep(.1)
            process.terminate()
            try:process.wait(10)
            except subprocess.TimeoutExpired:process.kill();process.wait(10)
        sampling_stop.set();sampler.join(4);report['gpu_device_samples']=gpu_samples
        report['duration_s']=time.monotonic()-started
        ctx.write('report.json',report)
        print(json.dumps({k:report[k] for k in ['label','status','artifact_path','timings','error','physics','manifest','ready_file'] if k in report}),flush=True)
    return 0 if report['status'] in {'PASS','PARTIAL_PHYSICS_FAIL'} else 1

if __name__=='__main__':sys.exit(main())
