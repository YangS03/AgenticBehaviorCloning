import json,sys
import subprocess
from pathlib import Path
from copy import deepcopy
from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService
from ars.world.robots.tcp import descriptors,pose

root=Path(sys.argv[2]).resolve();repo=Path(__file__).resolve().parents[2];device=sys.argv[1]
report=[]
for case in ('franka-panda','yam-linear-4310','region','host-region','rigid'):
    source={'region':'examples/soft-goods/deformables/towel/fold.json','host-region':'examples/soft-goods/deformables/host/shell.json','rigid':'tests/fixtures/drop.json'}.get(case,f'tests/fixtures/{case}.json')
    cfg,_=load_project(repo/source)
    ctx=RunContext.create(task_id='history-controls',candidate_commit=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),root=root/'runs',cache=root/'cache')
    e=compile_scene(cfg,device=device,use_cuda_graph=True,cache=ctx.cache);s=CommandService(e,ctx);n=0
    def send(name,payload={}):
        global n
        n+=1;r=s.execute(dict(schema='ars.command.v1',request_id=str(n),generation=e.generation,name=name,payload=payload))
        assert r['status']=='APPLIED',r
        return r
    try:
        if case in ('franka-panda','yam-linear-4310'):
            d=descriptors(e)[0];target=pose(e,d);target[0]+=.015
            key=dict(kind='robot',entity=d['instance']);baseline=s.control_targets.capture(key)
            send('tcp_target',dict(instance=d['instance'],position=target[:3],quaternion=target[3:]))
            after_tcp=s.control_targets.capture(key)
            actuator=d['channels']['gripper']['actuators'][0]
            limits=d['ranges'][actuator];value=limits[0]+.3*(limits[1]-limits[0])
            send('actuators',dict(instance=d['instance'],values={actuator:value}))
            after_grip=s.control_targets.capture(key)
        elif case in ('region','host-region'):
            entity=cfg.cloths[0];selection=next(x for x in entity.sets if x.name not in entity.fixed_sets)
            send('pin_particles',dict(entity=entity.name,set=selection.name))
            key=dict(kind='region',entity=entity.name,set=selection.name)
            baseline=s.control_targets.capture(key)
            target=baseline['pose'].copy();target[2]+=.03
            send('move_particles',dict(entity=entity.name,set=selection.name,position=target[:3],quaternion=target[3:],steps=20))
            after_tcp=s.control_targets.capture(key)
            target[0]+=.02
            send('move_particles',dict(entity=entity.name,set=selection.name,position=target[:3],quaternion=target[3:],steps=15))
            after_grip=s.control_targets.capture(key)
        else:
            body=cfg.bodies[0].name;target=e.snapshot()['body_q'][0]
            send('rigid_drag',dict(body=body,position=target[:3],quaternion=target[3:]))
            key=dict(kind='rigid',entity=body);baseline=s.control_targets.capture(key)
            target[2]+=.1
            send('rigid_drag',dict(body=body,position=target[:3],quaternion=target[3:]))
            after_tcp=s.control_targets.capture(key)
            target[0]+=.1
            send('rigid_drag',dict(body=body,position=target[:3],quaternion=target[3:]))
            after_grip=s.control_targets.capture(key)
        e.step(3);physical=e.snapshot()
        for direction,expected in [('undo',after_tcp),('undo',baseline),('redo',after_tcp),('redo',after_grip)]:
            send(direction,dict(expected_version=s.history.version))
            assert s.control_targets.capture(key)==expected,(case,direction,s.control_targets.capture(key),expected)
            current=e.snapshot()
            assert all(current.get(k)==physical.get(k) for k in ('body_q','body_qd','joint_q','joint_qd','particle_q','particle_qd','step','time_s')),(case,'physics mutated by history')
        s.running=True;before=e.step_count;send('undo',dict(expected_version=s.history.version));assert s.running and e.step_count==before
        report.append(dict(case=case,device=device,status='PASS'));print(json.dumps(report[-1]),flush=True)
    finally:e.close()
(root/f'controls-{device.replace(":","-")}.json').write_text(json.dumps(report,indent=2))
