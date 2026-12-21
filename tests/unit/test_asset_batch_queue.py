import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

tools = Path(__file__).resolve().parents[2]/'tools/asset_library'
if not tools.is_dir():
    raise unittest.SkipTest('Asset collection tools are unavailable')

if sys.platform.startswith('linux'):
    import fcntl
    sys.path.insert(0,str(tools))
    import batch
    import batch_queue
    from batch_gate import reserved_gpus
    sys.path.pop(0)


def reject(row,folder,gpu,blender,threads,phase,gated):
    os.setsid()
    batch.save(folder/'core.json',dict(outcome='rejected',reasons=['CHECK'],stages={},seconds=0,gpu=gpu))


@unittest.skipUnless(sys.platform.startswith('linux'),'Linux batch scheduler')
class BatchQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_opposite_order_across_mounts_and_ties(self):
        orders=[]
        for host,order in [('x2','forward'),('x1','reverse')]:
            jobs=[(dict(source='/'+host+'/chairs',key=k,parts=n),None,'prepare')
                  for k,n in [('z',2),('a',2),('b',1)]]
            if host=='x1':
                jobs.reverse()
            batch_queue.order_jobs(jobs,order)
            orders.append([batch_queue.key(jobs.pop()[0]) for _ in range(len(jobs))])
        self.assertEqual(orders[0],[('chairs','a'),('chairs','b'),('chairs','z')])
        self.assertEqual(orders[0],orders[1][::-1])

    def test_peer_index_and_import(self):
        rows=[dict(source='/x1/chairs',key=k,outcome=out,reasons=codes)
              for k,out,codes in [('a','qualified',[]),('b','rejected',['RENDER-TIMEOUT']),
                                  ('c','peer-completed',[]),('d','rejected',['CHECK'])]]
        path=self.tmp/'peer.json'
        self.assertFalse(batch_queue.read_peer(path))
        batch_queue.publish(path,rows,True,batch.next_round)
        done=batch_queue.read_peer(path)
        self.assertEqual(done,{('chairs','a'),('chairs','d')})
        jobs=[(dict(source='/x2/'+src,key='a'),None,phase)
              for src,phase in [('chairs','prepare'),('tables','prepare'),('chairs','present')]]
        delegated=jobs[0][0]
        batch_queue.skip_peer(jobs,done)
        self.assertEqual(len(jobs),2)
        self.assertEqual(delegated['outcome'],'peer-completed')
        self.assertTrue(batch_queue.importable(delegated,rows[0]))
        self.assertFalse(batch_queue.importable({},rows[2]))
        self.assertFalse(batch_queue.importable(rows[0],rows[3]))
        self.assertTrue(batch_queue.importable(rows[3],rows[0]))

    def test_held_slot_drains_and_dispatch_resumes(self):
        self.enterContext(patch.dict(os.environ,ARS_CI_ROOT=str(self.tmp),MAX_LOAD="6"))
        locks=self.tmp/'locks'
        locks.mkdir()
        lock=self.enterContext((locks/'slot-0.lock').open('w'))
        fcntl.flock(lock,fcntl.LOCK_EX)
        polls=[]
        def load(ids):
            polls.append(len(polls))
            if len(polls)==3:
                self.assertFalse((self.tmp/'s/derived/batch/id/0').exists())
                fcntl.flock(lock,fcntl.LOCK_UN)
            return {0:(0,100,0)}
        row=dict(source=str(self.tmp/'s'),key='a',index=0)
        args=SimpleNamespace(gpus=[0],workers=2,gpu_slots=1,blender='',threads=1,output_root=None,
                             order='forward',peer_receipts=None)
        with patch.object(batch,'gpu_load',load),patch.object(batch,'worker',reject):
            batch.run_round(dict(assets=[row],id='id'),self.tmp/'state.json',args)
        self.assertGreaterEqual(len(polls),3)
        self.assertEqual((row['outcome'],row['gpu']),('rejected',0))

    def test_cpu_limit_includes_existing_child_threads_and_restores(self):
        self.enterContext(patch.dict(os.environ,ARS_CI_ROOT=str(self.tmp),MAX_LOAD=''))
        check=self.tmp/'bin/ars-5090-check.sh'
        check.parent.mkdir()
        check.write_text('MAX_LOAD=${MAX_LOAD:-2}')
        locks=self.tmp/'locks'
        locks.mkdir()
        lock=self.enterContext((locks/'slot-0.lock').open('w'))
        original=os.sched_getaffinity(0)
        limited={min(original)}
        child_pid=self.tmp/'child'
        release=self.tmp/'release'
        def probe(row,folder,*args):
            os.setsid()
            code=("import os,sys,threading; from pathlib import Path; "
                  "threading.Thread(target=threading.Event().wait,daemon=True).start(); "
                  "Path(sys.argv[1]).write_text(str(os.getpid())); input()")
            with subprocess.Popen([sys.executable,'-I','-c',code,str(child_pid)],stdin=subprocess.PIPE) as child:
                deadline=time.monotonic()+10
                while not release.exists() and time.monotonic()<deadline:
                    time.sleep(.02)
                child.stdin.write(b'\n')
                child.stdin.flush()
            batch.save(folder/'core.json',dict(outcome='rejected',reasons=['CHECK'],stages={},seconds=0))
        phase=0
        def load(ids):
            nonlocal phase
            if child_pid.exists() and (pid:=child_pid.read_text()):
                tids=list(Path('/proc',pid,'task').glob('[0-9]*'))
                if phase==0:
                    self.assertGreaterEqual(len(tids),2)
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    phase=1
                elif phase==1:
                    self.assertEqual(os.sched_getaffinity(0),limited)
                    self.assertTrue(all(os.sched_getaffinity(int(t.name))==limited for t in tids))
                    fcntl.flock(lock,fcntl.LOCK_UN)
                    phase=2
                elif phase==2:
                    self.assertEqual(os.sched_getaffinity(0),original)
                    self.assertTrue(all(os.sched_getaffinity(int(t.name))==original for t in tids))
                    release.touch()
                    phase=3
            return {0:(0,100,0)}
        row=dict(source=str(self.tmp/'s'),key='a',index=0)
        args=SimpleNamespace(gpus=[0],workers=4,gpu_slots=1,blender='',threads=1,output_root=None,
                             order='forward',peer_receipts=None)
        with patch.object(batch,'gpu_load',load),patch.object(batch,'worker',probe):
            batch.run_round(dict(assets=[row],id='id'),self.tmp/'state.json',args)
        self.assertEqual(phase,3)
        self.assertEqual(row['reasons'],['CHECK'])

    def test_live_gate_devices_and_stale_status(self):
        self.enterContext(patch.dict(os.environ,ARS_CI_ROOT=str(self.tmp)))
        run=self.tmp/'runs/demo'
        run.mkdir(parents=True)
        script=self.tmp/'bin/ars-select.sh'
        script.parent.mkdir()
        script.write_text('read -r line\n')
        proc=subprocess.Popen(['bash',str(script),'--name','demo','--base-gpu','1','--head-gpu','2'],stdin=subprocess.PIPE)
        try:
            (run/'pid').write_text(str(proc.pid))
            (run/'status').write_text('DONE')
            self.assertEqual(reserved_gpus(),{1,2})
        finally:
            proc.stdin.close()
            proc.wait()
        (run/'status').write_text('RUNNING')
        self.assertEqual(reserved_gpus(),set())


@unittest.skipUnless(sys.platform.startswith('linux'),'Linux batch scheduler')
class KeptRecordTests(unittest.TestCase):
    def test_batch_record_replaces_curated_one_only_with_better_status(self):
        import hashlib
        import json
        sys.path.insert(0,str(tools))
        try:
            from batch_catalogue import kept_record
            from tree import MARKER
        finally:
            sys.path.pop(0)
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        new=dict(source='simready',asset_id='rev/mug',status='deviation',tags=['batch','mug'])
        self.assertIsNone(kept_record(root,new))  # not in the catalogue yet
        path=(root/MARKER/hashlib.sha256(b'simready').hexdigest()/(hashlib.sha256(b'rev/mug').hexdigest()+'.json'))
        path.parent.mkdir(parents=True)
        for current,kept in ((dict(status='qualified',tags=['mug']),True),(dict(status='deviation',tags=['mug']),True),
                             (dict(status='failed',tags=['mug']),False),(dict(status='qualified',tags=['batch']),False)):
            path.write_text(json.dumps(dict(new,**current)))
            self.assertEqual(kept_record(root,new) is not None,kept,current)
