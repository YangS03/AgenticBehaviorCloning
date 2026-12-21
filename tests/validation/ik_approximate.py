import sys,json
import subprocess
from pathlib import Path
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.world.robots.tcp import descriptors,pose
from ars.app.runtime.session.commands import CommandService
from ars.base.records.artifacts import RunContext
root=Path(sys.argv[2]).resolve();repo=Path(__file__).resolve().parents[2]
ctx=RunContext.create(task_id='ik-approximate',candidate_commit=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),root=root/'runs',cache=root/'cache')
cfg,_=load_project(repo/'tests/fixtures/franka-panda.json')
e=compile_scene(cfg,device=sys.argv[1],use_cuda_graph=True,cache=ctx.cache)
s=CommandService(e,ctx);n=0
def send(name,payload):
 global n
 n+=1
 return s.execute(dict(schema='ars.command.v1',request_id=str(n),generation=0,name=name,payload=payload))
try:
 d=descriptors(e)[0];p=pose(e,d);found=None
 for dz in [.3,.5,.7,1.,2.]:
  target=p.copy();target[2]+=dz
  before=s.control_targets.capture(dict(kind='robot',entity=d['instance']))
  result=send('tcp_target',dict(instance=d['instance'],position=target[:3],quaternion=target[3:]))
  if result['status']=='APPLIED':
   after=s.control_targets.capture(dict(kind='robot',entity=d['instance']))
   data=result['data']
   if data['position_error_m']>.001 or data['orientation_error_rad']>.01:
    for direction,expected in [('undo',before),('redo',after)]:
     assert send(direction,dict(expected_version=s.history.version))['status']=='APPLIED'
     assert s.control_targets.capture(dict(kind='robot',entity=d['instance']))==expected
    found=dict(device=sys.argv[1],position_error_m=data['position_error_m'],orientation_error_rad=data['orientation_error_rad'],history='PASS');break
 assert found,'no bounded approximate solution exercised'
 print(json.dumps(found))
finally:e.close()
