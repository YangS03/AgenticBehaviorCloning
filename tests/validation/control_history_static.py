import json, sys
import subprocess
from pathlib import Path
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService
from ars.base.records.artifacts import RunContext

device=sys.argv[1]
solver=sys.argv[2]
root=Path(sys.argv[3]).resolve();repo=Path(__file__).resolve().parents[2]
raw=json.loads((repo/'tests/fixtures/drop.json').read_text())
raw['solver']=solver
if solver in {'vbd','host','one_way'}:
    source='examples/soft-goods/deformables/host/shell.json' if solver=='host' else 'tests/fixtures/cloth.json'
    raw=json.loads((repo/source).read_text())
    raw['cloths'][0]['position']=[-.2,-.2,.8]
    raw['cloths'][0]['quaternion']=[0,0,0,1]
    if raw.get('bodies'):raw['bodies'][0]['position']=[3,0,1.2]
    if solver=='one_way':
        raw['solver']='mujoco'
        raw['bodies']=[dict(name='independent',position=[3,0,1.2],half_extents=[.05,.05,.05],density=100,friction=.5)]
        raw['one_way']={}
raw['statics']=[dict(name='platform_a',kind='box',position=[0,0,.5],quaternion=[0,0,0,1],half_extents=[.4,.4,.1],friction=.5),
                dict(name='platform_b',kind='box',position=[3,0,.5],quaternion=[0,0,0,1],half_extents=[.4,.4,.1],friction=.5)]
config=SceneConfig.from_dict(raw)
ctx=RunContext.create(task_id='control-history',candidate_commit=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),root=root/'runs',cache=root/'cache')
e=compile_scene(config,device=device,use_cuda_graph=True,cache=ctx.cache)
s=CommandService(e,ctx);number=0
def cmd(name,payload={}):
    global number
    number+=1
    result=s.execute(dict(schema='ars.command.v1',request_id=str(number),generation=e.generation,name=name,payload=payload))
    assert result['status']=='APPLIED',result
    return result
try:
    e.step(10);before=e.snapshot()
    cmd('static_position',dict(entity='platform_a',position=[2,0,.5]))
    assert e.snapshot()==before,'live update changed physical state'
    assert e.static_positions()['platform_a'][:3]==[2,0,.5]
    cmd('undo',dict(expected_version=s.history.version))
    assert e.snapshot()==before,'undo changed physical state'
    assert e.static_positions()['platform_a'][:3]==[0,0,.5]
    cmd('redo',dict(expected_version=s.history.version))
    e.step(60)
    # The box must fall through the OLD support position, then land on the ground.
    snap=e.snapshot()
    z=sum(p[2] for p in snap['particle_q'])/len(snap['particle_q']) if solver in {'vbd','host','one_way'} else snap['body_q'][0][2]
    assert z<.2,z
    e.reset();assert e.static_positions()['platform_a'][:3]==[0,0,.5]
    e.step(70)
    # Reset restores support, so the identical box now lands on the restored platform.
    snap=e.snapshot()
    z=sum(p[2] for p in snap['particle_q'])/len(snap['particle_q']) if solver in {'vbd','host','one_way'} else snap['body_q'][0][2]
    assert z>(.58 if solver in {'vbd','host','one_way'} else .65),z
    result=dict(device=device,solver=solver,status='PASS',diagnostics=e.diagnostics())
    (root/f'static-{solver}-{device.replace(":","-")}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
finally:e.close()
