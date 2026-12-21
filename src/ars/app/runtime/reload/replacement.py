"""``EditorRevision``: build a candidate worker for a new revision and switch to it; never mutate the active worker before the candidate is ready."""
import json
from pathlib import Path
from ars.base.project.revisions import prepare_position_revision
from ars.app.runtime.session.process import WorkerProcess


class EditorRevision:
    def __init__(self,worker,revision,context,interpreter,device):
        self.worker=worker;self.revision=revision;self.context=context
        self.interpreter=interpreter;self.device=device;self.index=revision['index']

    @property
    def access(self):return self.worker.ready['access_file']

    def statics(self):
        data=json.loads(Path(self.revision['definition']).read_text(encoding='utf-8'))
        return [{k:s[k] for k in ('name','position','quaternion')} for s in data.get('statics',[])]

    def prepare(self,edit):
        self.index+=1
        revision=prepare_position_revision(self.revision,edit,self.context,self.index)
        candidate=WorkerProcess(self.interpreter,revision,self.context,device=self.device,index=self.index,visual_publication=True,use_cuda_graph=getattr(self.worker,"use_cuda_graph",True),checkpoints=getattr(getattr(self.worker,"checkpoint_mode",None),"value",False),allow_ik_objectives=getattr(self.worker,"allow_ik_objectives",False))
        try:
            scene=candidate.client.exchange('manifest')
            if scene.get('status')!='READY':raise RuntimeError('candidate scene unavailable')
            if candidate.client.exchange('release').get('status')!='RELEASED':raise RuntimeError('candidate release failed')
            return candidate,revision
        except BaseException:
            candidate.client.exchange('acquire');candidate.close();raise

    def commit(self,candidate,revision,request_id):
        # Durable receipt precedes publication; an I/O failure leaves the active pointer intact.
        self.context.write(f'edit-{revision["index"]:04d}.json',{'schema':'ars.editor-position-edit.v1',
            'request_id':request_id,'revision':revision,'session_id':candidate.ready['session_id']})
        old=self.worker;self.worker=candidate;self.revision=revision
        return old

    def replace(self,worker,revision):
        # Scene reload switch: pages compare their session with self.worker, so mutating this object makes them stale.
        old=self.worker;self.worker=worker;self.revision=revision;self.index=revision['index']
        return old

    def close(self):
        # A lost connection must not skip close(): without the lease `stop` is refused and the owner pipe ends the worker.
        try:self.worker.client.exchange('acquire')
        except (ValueError,OSError,RuntimeError,AttributeError):pass
        return self.worker.close()
