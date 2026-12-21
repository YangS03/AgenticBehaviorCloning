"""Freeze and execute the LOAD device/cache/distribution matrix without changing scene physics."""
import argparse,json,subprocess,sys,hashlib
from pathlib import Path

def export_benchmark(w,r):
 from contextlib import nullcontext
 import time,zipfile
 from ars.base.records.artifacts import RunContext
 from ars.app.runtime.session.visual_resources import VisualPublication,page_filename,resource_path
 reports=[json.loads(p.read_text()) for p in (w/'evidence/runs/ui-01-load-test').glob('*/report.json')]
 report=next(v for v in reports if v.get('status')=='PASS' and v.get('model_count')==31)
 ready=json.loads(Path(report['ready_file']).read_text());worker=Path(ready['access_file']).parent;root=json.loads((worker/'visual-manifest.json').read_text())
 scene={**root['header']};resources={}
 for key,kind in root['sections'].items():scene[key]={} if kind=='dict' else []
 for page in root['pages']:
  for item in json.loads((worker/page_filename(root['manifest_id'],root['header'],page['index'])).read_text())['records']:
   if root['sections'][item['section']]=='dict':scene[item['section']][item['key']]=item['value']
   else:scene[item['section']].append(item['value'])
 resources=scene.pop('resources')
 class Array:
  def __init__(self,meta):self.meta=meta;self.shape=meta['shape'];self.raw=resource_path(w/'cache',meta['resource_id']).read_bytes()
  def astype(self,*args,**kwargs):return self
  def tobytes(self,**kwargs):return self.raw
 arrays=[Array(meta) for meta in resources.values()]
 old_wheel=next((w/'wheel-candidate1').glob('*.whl'))
 with zipfile.ZipFile(old_wheel) as archive:code=archive.read('ars/app/runtime/session/visual_resources.py').decode()
 namespace={};exec(compile(code,'candidate1/visual_resources.py','exec'),namespace);old=namespace['VisualPublication']
 context=RunContext.create(task_id='ui-01-load-export-benchmark',candidate_commit=subprocess.check_output(['git','-C',str(r),'rev-parse','HEAD'],text=True).strip(),root=w/'evidence',cache=w/'test-cache')
 profile=dict(repeats=2,order=['before','after','after','before'],arrays=len(arrays),raw_bytes=sum(len(a.raw) for a in arrays),cold='fresh per variant/repetition',warm='same root immediately after cold',before_sha256=hashlib.sha256(code.encode()).hexdigest(),after_sha256=hashlib.sha256((r/'src/ars/app/runtime/session/visual_resources.py').read_bytes()).hexdigest(),scope='publication-only replay of identical full-scene raw arrays; excludes physics/model import')
 context.write('profile.json',profile);measurements=[]
 for repetition,variants in enumerate([['before','after'],['after','before']]):
  for variant in variants:
   cache=context.path/f'cache-{repetition}-{variant}'
   for temperature in ['cold','warm']:
    run=RunContext.create(task_id='export',candidate_commit=context.candidate_commit,root=context.path/'data',cache=cache);started=time.monotonic();pub=(old if variant=='before' else VisualPublication)(run,'benchmark')
    with (pub if hasattr(pub,'__enter__') else nullcontext()):
     for array in arrays:assert pub.array(array,array.meta['dtype'])==array.meta
     manifest=pub.publish(scene)
    value=dict(repetition=repetition,variant=variant,cache=temperature,elapsed_s=time.monotonic()-started,hits=pub.hits,writes=pub.writes,bytes=pub.total);measurements.append(value);print(json.dumps(value),flush=True)
 context.write('report.json',dict(profile=profile,measurements=measurements,status='PASS'));print(str(context.path));return

p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('repo',type=Path);p.add_argument('--profile',choices=['flex','scale','full','export','final'],required=True);a=p.parse_args()
w=a.work.resolve();r=a.repo.resolve();cases=[]
if a.profile=='export':export_benchmark(w,r);raise SystemExit(0)
if a.profile=='final':
 for mode,device in [('wheel','cpu'),('source','cpu'),('wheel','cuda:0')]:cases.append(dict(scene='examples/mobile-robots/multi_robots/scene.json',device=device,mode=mode,cache='hot',browser=True))
 for scene in ['tests/fixtures/cloth.json','tests/fixtures/soft.json','tests/fixtures/rope.json','examples/soft-goods/panda-ring/scene.json','examples/soft-goods/panda-sponge/scene.json']:
  for device in ['cpu','cuda:0']:cases.append(dict(scene=scene,device=device,mode='wheel',cache='hot',browser=True))
 for scene in ['tests/fixtures/cloth.json','tests/fixtures/soft.json']:
  for device in ['cpu','cuda:0']:cases.append(dict(scene=scene,device=device,mode='source',cache='hot',browser=True))
elif a.profile=='flex':
 for scene in ['tests/fixtures/cloth.json','tests/fixtures/soft.json','tests/fixtures/rope.json','examples/soft-goods/panda-ring/scene.json','examples/soft-goods/panda-sponge/scene.json']:
  for device in ['cpu','cuda:0']:
   cases.append(dict(scene=scene,device=device,mode='source',cache='hot',browser=True))
elif a.profile=='scale':
 scene=json.loads((r/'tests/fixtures/joints.json').read_text());base=scene['robots'][0];base['pack']=str(r/'tests/fixtures/neutral-pack/manifest.json')
 scene['robots']=[{**base,'name':f'unit{i}','effector_id':f'tool{i}','position':[i%4*2,i//4*2,1]} for i in range(8)]
 scene['bodies']=[dict(name=f'body{i}',position=[i%16*.3,i//16*.3,2],half_extents=[.05,.05,.05]) for i in range(128)]
 path=w/'neutral-scale.json';path.write_text(json.dumps(scene,indent=2),encoding='utf8')
 for device in ['cpu','cuda:0']:
  for cache in ['cold','hot']:cases.append(dict(scene=str(path),device=device,mode='source',cache=cache,browser=True))
 single={**scene,'robots':scene['robots'][:1],'bodies':[]};single_path=w/'neutral-single.json';single_path.write_text(json.dumps(single,indent=2),encoding='utf8')
 static=json.loads((r/'tests/fixtures/drop.json').read_text());static['solver']='mujoco';static['statics']=[dict(name=f'obstacle{i}',kind='box',position=[i%4*.4,i//4*.4,.1],half_extents=[.08,.08,.1]) for i in range(8)];static_path=w/'neutral-statics.json';static_path.write_text(json.dumps(static,indent=2),encoding='utf8')
 for fixture in [single_path,static_path]:
  for device in ['cpu','cuda:0']:cases.append(dict(scene=str(fixture),device=device,mode='source',cache='hot',browser=True))

else:
 for mode,device,cache,eager in [('wheel','cuda:0','hot',True),('source','cuda:0','cold',False),('source','cuda:0','hot',False)]:
  cases.append(dict(scene='examples/mobile-robots/multi_robots/scene.json',device=device,mode=mode,cache=cache,eager=eager,browser=True))
profile=dict(schema='ars.load-matrix-profile.v1',repeats=1,startup_budget_s=600,browser_test_budget_s=240,physics_steps=3,physics_threshold=0,cases=cases)
target=w/('matrix-'+a.profile+'.json');assert not target.exists(),'preserve the previous matrix profile'
target.write_text(json.dumps(profile,indent=2),encoding='utf8')
for i,case in enumerate(cases):
 command=[sys.executable,'-I','-B',str(r/'tests/editor/load-system.py'),str(w),str(r),'--scene',case['scene'],'--device',case['device'],'--mode',case['mode'],'--cache',case['cache'],'--label',f'{a.profile}-{i}']
 if case.get('browser'):command+=['--browser']
 if case.get('eager'):command+=['--eager']
 # Reuse the immediately preceding cold root for a genuine warm comparison.
 if case['cache']=='hot' and i and cases[i-1]['cache']=='cold' and cases[i-1]['device']==case['device']:
  reports=sorted((w/'evidence/runs/ui-01-load-test').glob('*/report.json'),key=lambda p:p.stat().st_mtime)
  last=json.loads(reports[-1].read_text());cold=Path(last['artifact_path'])/'cold-cache'
  command+=['--cache-root',str(cold)]
 result=subprocess.run(command,capture_output=True,text=True,encoding='utf8',timeout=900)
 (w/f'matrix-{a.profile}-{i}.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf8')
 print(json.dumps(dict(index=i,case=case,exit=result.returncode,output=result.stdout[-2500:])),flush=True)
