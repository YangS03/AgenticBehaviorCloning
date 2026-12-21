"""Compare explicit commands from the browser controller with the existing worker path."""
from pathlib import Path
import hashlib, json, subprocess, sys, traceback
from ars.base.records.artifacts import RunContext
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess, package_digest

work=Path(sys.argv[1]).resolve();repo=Path(sys.argv[2]).resolve();node=sys.argv[3]
results={'candidate':subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),'python_digest':package_digest(),'cases':[]}
def difference(a,b):
    if isinstance(a,list):return max((difference(x,y) for x,y in zip(a,b,strict=True)),default=0)
    return abs(a-b)
for device in ['cpu','cuda:0']:
  for filename in ['tests/fixtures/drop.json','examples/soft-goods/panda-ring/scene.json','examples/soft-goods/panda-sponge/scene.json']:
    case={'device':device,'scene':filename,'threshold':0,'checks':[]};worker=None
    try:
      ctx=RunContext.create(task_id='interact-physics',candidate_commit=results['candidate'],root=work/'physics-data',cache=work/'cache')
      revision=prepare_revision(repo/filename,ctx,0)
      worker=WorkerProcess(work/'envs/worker/Scripts/python.exe',revision,ctx,device=device,index=0)
      desc=worker.client.exchange('scene')['data']
      kinds=[]
      if desc['draggable_bodies']:kinds.append(('rigid',desc['draggable_bodies'][0]))
      if desc['robots']:kinds.append(('tcp',desc['robots'][0]))
      for d in desc['deformables']:
        if d['sets']:kinds.append(('region',{**d['sets'][0],'entity':d['entity_id']}))
      for kind,d in kinds:
        traces=[];generated=None
        for trial in range(2):
          generation=worker.client.exchange('display')['data']['generation'];worker.command('reset',generation=generation)
          state=worker.client.exchange('display')['data'];generation=state['generation']
          if kind=='rigid':actual=state['body_q'][d['body_index']];worker.command('rigid_drag',generation=generation,payload={'body':d['name'],'position':actual[:3],'quaternion':actual[3:]})
          elif kind=='region':
            boundary=worker.command('pin_particles',generation=generation,payload={'entity':d['entity'],'set':d['name']})['data'];actual=boundary['target']
          else:
            # Compose the published body pose with the declared TCP local pose.
            import numpy as np
            from scipy.spatial.transform import Rotation
            body=state['body_q'][d['body_index']];r=Rotation.from_quat(body[3:]);local=d['local_pose'];actual=list(np.array(body[:3])+r.apply(local[:3]))+list((r*Rotation.from_quat(local[3:])).as_quat())
          if generated is None:
            target=list(actual);target[2]+=.005
            infile=ctx.path/(kind+'-input.json');outfile=ctx.path/(kind+'-commands.json');infile.write_text(json.dumps(dict(kind=kind,descriptor=d,actual=actual,target=target)))
            subprocess.run([node,str(Path(__file__).with_name('commands.mjs')),str(infile),str(outfile)],check=True)
            generated=json.loads(outfile.read_text())[0]
          if trial==0:
            target=json.loads((ctx.path/(kind+'-input.json')).read_text())['target'];payload={'position':target[:3],'quaternion':target[3:]}
            if kind=='tcp':payload['instance']=d['instance'];name='tcp_target'
            elif kind=='rigid':payload['body']=d['name'];name='rigid_drag'
            else:payload.update(entity=d['entity'],set=d['name'],steps=4);name='move_particles'
            command={'name':name,'payload':payload}
          else:command=generated
          worker.command(command['name'],generation=generation,payload=command['payload'])
          trace=[]
          for i in range(5):
            worker.command('step',generation=generation,payload={'count':1});snapshot=worker.client.exchange('display')['data'];trace.append({k:snapshot[k] for k in ['body_q','body_qd','joint_q','joint_qd','particle_q','particle_qd'] if k in snapshot})
          traces.append(trace)
        errors={k:max(difference(a[k],b[k]) for a,b in zip(*traces)) for k in traces[0][0]}
        case['checks'].append({'kind':kind,'max_errors':errors,'status':'PASS' if all(v==0 for v in errors.values()) else 'FAIL'})
      case['status']='PASS' if all(c['status']=='PASS' for c in case['checks']) else 'FAIL'
      case['artifact_path']=str(ctx.path)
    except Exception as e:case.update(status='ERROR',error=str(e),traceback=traceback.format_exc())
    finally:
      if worker is not None:case['close']=worker.close()
      results['cases'].append(case);(work/'evidence/physics.json').write_text(json.dumps(results,indent=2));print(json.dumps(case),flush=True)
