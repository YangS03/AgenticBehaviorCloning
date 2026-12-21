import json,time,uuid,sys
import subprocess
from pathlib import Path
from ars.base.records.artifacts import RunContext
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess
from ars.app.runtime.session.worker_client import WorkerClient
root=Path(sys.argv[2]).resolve();repo=Path(__file__).resolve().parents[2]
ctx=RunContext.create(task_id='history-worker',candidate_commit=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),root=root/'runs',cache=root/'cache')
revision=prepare_revision(repo/'tests/fixtures/franka-panda.json',ctx,0)
w=WorkerProcess(Path(sys.argv[3]).resolve(),revision,ctx,device=sys.argv[1],index=0)
observer=WorkerClient(w.ready['access_file'])
def command(client,name,payload={},rid=None,generation=0):
    return client.exchange('command',dict(schema='ars.command.v1',request_id=rid or uuid.uuid4().hex,generation=generation,name=name,payload=payload))
try:
    state=w.command('snapshot')['data'];robot=state['model_robots'][0];instance=robot['instance'];channel=next(iter(robot['inputs']))
    initial=robot['inputs'][channel]
    action=dict(name='actuators',payload=dict(instance=instance,values={channel:initial+.01}))
    assert command(observer,'undo',dict(expected_version=0))['status']=='REJECTED'
    assert command(observer,'history')['status']=='APPLIED'
    w.command('interaction_begin',payload=dict(transaction_id='disconnect',action=action))
    w.command('interaction_update',payload=dict(transaction_id='disconnect',sequence=1,action=action))
    w.client.close();w.client=None
    for _ in range(100):
        if observer.exchange('acquire')['status']=='ACQUIRED':break
        time.sleep(.02)
    else:raise AssertionError('lease not released')
    h=command(observer,'history')['data']
    assert h['active'] is None and h['records'][-1]['status']=='INTERRUPTED'
    assert h['session']==w.ready['session_id']
    version=h['version'];rid=uuid.uuid4().hex
    result=command(observer,'undo',dict(expected_version=version),rid)
    assert result['status']=='APPLIED'
    assert command(observer,'undo',dict(expected_version=version),rid)==result
    assert command(observer,'redo',dict(expected_version=version))['status']=='REJECTED'
    restored=command(observer,'snapshot')['data']
    assert restored['model_robots'][0]['inputs'][channel]==initial
    assert restored['body_q']==state['body_q']
    command(observer,'reset')
    assert command(observer,'redo',dict(expected_version=result['data']['version']),generation=0)['status']=='REJECTED'
    w.client=observer
    report=dict(status='PASS',device=sys.argv[1],checks=['observer denied','disconnect partial commit','lease handoff','same session identity','duplicate undo idempotent','stale version rejected','reset generation boundary'])
    (root/f'worker-{sys.argv[1].replace(":","-")}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
finally:
    if w.client is None:w.client=observer
    w.close()
