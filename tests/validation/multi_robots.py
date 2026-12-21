import json,sys
import numpy as np
import subprocess
from pathlib import Path
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService
from ars.world.robots.tcp import descriptors,pose
from ars.base.records.artifacts import RunContext
root=Path(sys.argv[2]).resolve();device=sys.argv[1];repo=Path(__file__).resolve().parents[2]
cfg,_=load_project(repo/'examples/mobile-robots/multi_robots/scene.json')
ctx=RunContext.create(task_id='multi-robots',candidate_commit=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),root=root/'runs',cache=root/'cache')
e=compile_scene(cfg,device=device,use_cuda_graph=True,cache=ctx.cache);s=CommandService(e,ctx);n=0
def send(name,payload):
 global n
 n+=1;r=s.execute(dict(schema='ars.command.v1',request_id=str(n),generation=e.generation,name=name,payload=payload));assert r['status']=='APPLIED',r;return r
def controls():return {d['instance']:s.control_targets.capture(dict(kind='robot',entity=d['instance'])) for d in ds}
try:
 ds=descriptors(e);assert len(ds)==len(cfg.model_robots),[d['instance'] for d in ds]
 snapshots=[controls()]
 for d in ds:
  target=pose(e,d);target[0]+=.01
  send('tcp_target',dict(instance=d['instance'],position=target[:3],quaternion=target[3:]));snapshots.append(controls())
  others=set(snapshots[-1])-{d['instance']}
  assert all(snapshots[-1][x]==snapshots[-2][x] for x in others)
 for d in ds:
  actuator=d['channels'].get('gripper',d['channels']['arm'])['actuators'][0];lo,hi=d['ranges'][actuator]
  send('actuators',dict(instance=d['instance'],values={actuator:lo+.5*(hi-lo)}));snapshots.append(controls())
  assert all(snapshots[-1][x]==snapshots[-2][x] for x in set(snapshots[-1])-{d['instance']})
 assert len(s.history.path)==2*len(ds)
 e.step(20);physical=e.snapshot()
 for direction,expected in [('undo',v) for v in reversed(snapshots[:-1])]+[('redo',v) for v in snapshots[1:]]:
  send(direction,dict(expected_version=s.history.version));assert controls()==expected
  now=e.snapshot();assert all(now.get(k)==physical.get(k) for k in ['body_q','body_qd','joint_q','joint_qd','step','time_s'])
 s.running=True;send('undo',dict(expected_version=s.history.version));assert s.running
 e.step(20);assert e.step_count==40
 for key in ['body_q','body_qd','joint_q','joint_qd']:assert np.isfinite(np.asarray(e.snapshot()[key])).all(),key
 report=dict(device=device,status='PASS',instances=[d['instance'] for d in ds],transactions=2*len(ds),history_traversals=4*len(ds)+1,physics_steps=40,checks=['TCP isolation','gripper isolation and TCP side effects','exact reverse and forward controls','history leaves physical state untouched','playback retained'])
 (root/f'multi-{device.replace(":","-")}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
finally:e.close()
