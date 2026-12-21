import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import unittest
from unittest.mock import patch
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.commands import CommandService, CommandRecordingError
from ars.base.records.operation_journal import inspect_journal

import os
import tempfile
ROOT = Path(os.environ.get("ARS_TEST_TMP", tempfile.gettempdir())) / "ars-operation-tests"


class Execution:
    generation = 0
    step_count = 0
    sim_time = 0.
    fault = None
    class config:
        control_hz = 100

    def step(self, count):
        self.step_count += count
        self.sim_time = self.step_count / 100

    def snapshot(self):
        return dict(schema="ars.rigid-state.v1",config_sha256="a"*64,world_id=0,
                    generation=self.generation,step=self.step_count,time_s=self.sim_time,
                    body_names=["box"],body_q=[[0,0,1,0,0,0,1]],body_qd=[[0]*6])


class OperationTests(unittest.TestCase):
    def setUp(self):
        self.ctx = RunContext.create(task_id="journal",candidate_commit="0"*40,
            root=ROOT/"tests",cache=ROOT/"cache")
        self.e = Execution()
        self.s = CommandService(self.e,self.ctx,realtime=True,capacity=3,recording_policy="operations")
        self.counter = 0

    def command(self,name,payload=None,rid=None):
        self.counter += 1
        return dict(schema="ars.command.v1",request_id=rid or str(self.counter),
                    name=name,payload=payload or {},generation=self.e.generation)

    def call(self,name,payload=None,rid=None):
        return self.s.execute(self.command(name,payload,rid))

    def test_over_10000_automatic_steps_have_no_frames_or_step_receipts(self):
        self.call("play",{"speed":1})
        for i in range(10050):
            self.assertTrue(self.s.tick(now=self.s._next_tick))
        self.call("pause")
        self.assertEqual(self.e.step_count,10050)
        self.assertEqual(len(list(self.ctx.path.glob("command-*.json"))),2)
        self.assertEqual(len(list(self.ctx.path.glob("frame-*.json"))),0)
        summary=inspect_journal(self.s.journal.path)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["intervals"],101)

    def test_evicted_requests_remain_idempotent_and_sequence_unique(self):
        cmd=self.command("step",{"count":2},"A")
        original=self.s.execute(cmd)
        for i in range(12):self.call("status")
        self.assertLessEqual(len(self.s._receipts),3)
        self.assertLessEqual(len(self.s._recorded),3)
        self.assertEqual(self.s.execute(cmd),original)
        self.assertEqual(self.e.step_count,2)
        self.assertEqual(self.call("result",{"request_id":"A"})["data"],original)
        with self.assertRaises(ValueError):
            self.s.execute({**cmd,"payload":{"count":3}})
        rows=sqlite3.connect(self.s.journal.path).execute("SELECT sequence FROM requests").fetchall()
        self.assertEqual(len(rows),len(set(rows)))

    def test_corrupt_evicted_receipt_stops_without_reexecution(self):
        cmd=self.command("step",{"count":1},"old")
        self.s.execute(cmd)
        for _ in range(4):self.call("status")
        (self.ctx.path/("command-"+hashlib.sha256(b"old").hexdigest()+".json")).write_text("{}")
        self.s.running=True
        with self.assertRaises(OSError):self.s.execute(cmd)
        self.assertFalse(self.s.running)
        self.assertEqual(self.e.step_count,1)

    def test_index_commit_retry_does_not_repeat_physics(self):
        cmd=self.command("step",{"count":1})
        with patch.object(self.s.journal,"complete",side_effect=OSError("disk")):
            with self.assertRaises(CommandRecordingError):self.s.execute(cmd)
        with self.assertRaises(RuntimeError):self.call("step",{"count":1})
        result=self.s.execute(cmd)
        self.assertEqual(result["recording"],"COMPLETE")
        self.assertEqual(self.e.step_count,1)
        self.assertTrue(inspect_journal(self.s.journal.path)["complete"])

    def test_intent_failure_does_not_execute(self):
        with patch.object(self.s.journal,"begin",side_effect=OSError("disk")):
            with self.assertRaises(OSError):self.call("step",{"count":1})
        self.assertEqual(self.e.step_count,0)

    def test_interval_failure_stops_and_preserves_unknown_tail(self):
        self.call("play",{"speed":1})
        with patch.object(self.s.journal,"finish_interval",side_effect=OSError("disk")):
            for _ in range(100):self.s.tick(now=self.s._next_tick)
        self.assertFalse(self.s.running)
        self.assertTrue(self.s.recording_failures)
        self.assertFalse(inspect_journal(self.s.journal.path)["complete"])
        self.assertEqual(self.e.step_count,100)
        self.assertFalse(self.s.tick())

    def test_open_interval_cannot_be_claimed_complete_or_reused(self):
        self.call("play",{"speed":1})
        self.s.tick(now=self.s._next_tick)
        self.assertFalse(inspect_journal(self.s.journal.path)["complete"])
        with self.assertRaises(ValueError):
            CommandService(Execution(),self.ctx,recording_policy="operations")
        self.s.pause("disconnect")
        self.assertTrue(inspect_journal(self.s.journal.path)["complete"])

    def test_speed_and_pause_split_intervals(self):
        self.call("play",{"speed":1})
        self.s.tick(now=self.s._next_tick)
        self.call("play",{"speed":.5})
        self.s.tick(now=self.s._next_tick)
        self.call("pause")
        db=sqlite3.connect(self.s.journal.path)
        rows=db.execute("SELECT start,finish FROM intervals").fetchall()
        db.close()
        self.assertEqual([json.loads(a)["speed"] for a,b in rows],[1,.5])
        self.assertEqual([json.loads(b)["executed_steps"] for a,b in rows],[1,1])


class RobotExecution(Execution):
    """Execution with one robot input channel; logs physics steps for the replay-order check."""
    robots = property(lambda self: self)  # Execution.robots (RobotControls): this fake serves the robot commands itself
    def actuator_effort_limits(self, instance): return {}

    def __init__(self,log):
        self.log=log;self.values={"arm":0.}

    def step(self,count):
        for _ in range(count):
            super().step(1);self.log.append(("step",self.step_count))

    def snapshot(self):
        return {**super().snapshot(),"model_robots":[dict(instance="arm",inputs=dict(self.values))]}

    def set_actuator_controls(self,instance,values,**kw):
        self.values.update(values)


CHILD_CRASH = r"""
import os,sys
from pathlib import Path
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.commands import CommandService
class Execution:
    generation=0;step_count=0;sim_time=0.
    class config:control_hz=100
    def step(self,count):self.step_count+=count
    def snapshot(self):
        return dict(schema="ars.rigid-state.v1",config_sha256="a"*64,world_id=0,generation=0,step=self.step_count,
                    time_s=self.step_count/100,body_names=["box"],body_q=[[0,0,1,0,0,0,1]],body_qd=[[0]*6])
ctx=RunContext.create(task_id="journal-crash",candidate_commit="0"*40,root=Path(sys.argv[1]),cache=Path(sys.argv[2]))
s=CommandService(Execution(),ctx,realtime=True,recording_policy="operations")
c=lambda rid,name,payload={}:dict(schema="ars.command.v1",request_id=rid,name=name,payload=payload,generation=0)
s.execute(c("play","play",{"speed":1}))
for _ in range(5):s.tick(now=s._next_tick)
s.execute(c("status","status"))
print(s.journal.path,flush=True)
# Crash inside the next command's transaction (its PENDING intent is written but not committed),
# with the playback interval open: no close(), no atexit, no WAL checkpoint.
s.journal.open();s.journal.begin(c("lost","step",{"count":1}),s._sequence)
os._exit(9)
"""


class JournalWalTests(unittest.TestCase):
    def setUp(self):
        self.ctx = RunContext.create(task_id="journal-wal",candidate_commit="0"*40,
            root=ROOT/"tests",cache=ROOT/"cache")
        self.log = []
        self.e = RobotExecution(self.log)
        self.s = CommandService(self.e,self.ctx,realtime=True,recording_policy="operations")
        self.addCleanup(self.s.close)
        self.counter = 0

    def call(self,name,payload=None,rid=None):
        self.counter += 1
        result = self.s.execute(dict(schema="ars.command.v1",request_id=rid or str(self.counter),
                                     name=name,payload=payload or {},generation=self.e.generation))
        if result["sequence"] is not None:self.log.append(("command",result["sequence"]))
        return result

    def tick(self,count=1):
        for _ in range(count):self.assertTrue(self.s.tick(now=self.s._next_tick))

    def rows(self,sql):
        db=sqlite3.connect(self.s.journal.path.resolve().as_uri()+"?mode=ro",uri=True)
        try:return db.execute(sql).fetchall()
        finally:db.close()

    def receipt(self,rid):
        return json.loads((self.ctx.path/("command-"+hashlib.sha256(rid.encode()).hexdigest()+".json")).read_text("utf-8"))

    def update(self,sequence,value):
        return self.call("interaction_update",dict(transaction_id="drag",sequence=sequence,
            action=dict(name="actuators",payload=dict(instance="arm",values={"arm":value}))))

    def test_wal_mode_normal_sync_and_one_persistent_connection(self):
        db=self.s.journal._db
        self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0],"wal")
        self.assertEqual(db.execute("PRAGMA synchronous").fetchone()[0],1)
        self.call("status");self.call("pause")
        self.assertIs(self.s.journal._db,db)
        self.assertFalse(self.s.journal.in_transaction)
        self.assertTrue(Path(str(self.s.journal.path)+"-wal").exists())

    def test_receipt_digest_is_of_the_bytes_on_disk(self):
        value={"a":[1,2],"text":"line\nbreak é"}
        for compact in (True,False):
            path,digest=self.ctx.write(f"digest-{compact}.json",value,compact=compact,durable=False,digest=True)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)
            self.assertEqual(json.loads(path.read_text("utf-8")),value)
        self.call("status")
        rid,digest=self.rows("SELECT request_id,digest FROM requests")[0]
        self.assertEqual(hashlib.sha256((self.ctx.path/("command-"+hashlib.sha256(rid.encode()).hexdigest()+".json")).read_bytes()).hexdigest(),digest)

    def test_replay_order_is_step_then_sequence_with_interval_open_across_updates(self):
        self.call("play",{"speed":1});self.tick(3)
        self.call("interaction_begin",dict(transaction_id="drag",action=dict(name="actuators",
            payload=dict(instance="arm",values={"arm":0.}))))
        self.tick(2)
        for n in range(1,9):
            self.update(n,n/10)
            if n%3:self.tick()          # two updates can land between the same pair of steps
        self.call("status")
        self.tick(2)
        self.call("interaction_end",dict(transaction_id="drag"))
        self.tick(2);self.call("pause")
        intervals=[(json.loads(a),json.loads(b)) for a,b in self.rows("SELECT start,finish FROM intervals ORDER BY id")]
        requests=self.rows("SELECT sequence,request_id,command,state FROM requests ORDER BY sequence")
        self.assertEqual([r[0] for r in requests],list(range(len(requests))))
        self.assertEqual({r[3] for r in requests},{"COMPLETE"})
        # Every drag update ran inside the one interval opened after interaction_begin.
        updates=[r for r in requests if json.loads(r[2])["name"]=="interaction_update"]
        holding=[(a,b) for a,b in intervals if a["sequence"]<=updates[0][0] and updates[-1][0]<b["sequence"]]
        self.assertEqual(len(holding),1)
        self.assertEqual(len(intervals),3)
        # Rebuild the owner-thread order from the journal and receipts alone: a physics step that
        # reached step k sorts as (k,0); a command whose receipt says before.step=s as (s,1,sequence).
        events=[((k,0),("step",k)) for a,b in intervals for k in range(a["step"]+1,b["step"]+1)]
        for sequence,rid,command,state in requests:
            receipt=self.receipt(rid)
            self.assertEqual(receipt["sequence"],sequence)
            events.append(((receipt["before"]["step"],1,sequence),("command",sequence)))
        self.assertEqual([event for _,event in sorted(events)],self.log)

    def test_history_is_an_unrecorded_read_and_keeps_version(self):
        self.call("actuators",dict(instance="arm",values={"arm":.5}))
        version=self.s.history.version;sequence=self.s._sequence
        before=self.rows("SELECT count(*) FROM requests")[0][0]
        files=len(list(self.ctx.path.glob("command-*.json")))
        for rid in ("h1","h1","h2"):  # repeated reads, same id included
            result=self.call("history",rid=rid)
            self.assertEqual((result["status"],result["recording"],result["sequence"]),("APPLIED","NOT_RECORDED",None))
            self.assertEqual(result["data"]["schema"],"ars.control-history.v1")
            self.assertEqual(result["history_version"],version)
            self.assertEqual(result["data"]["version"],version)
        self.assertEqual(self.s._sequence,sequence)
        self.assertEqual(self.rows("SELECT count(*) FROM requests")[0][0],before)
        self.assertEqual(len(list(self.ctx.path.glob("command-*.json"))),files)
        self.assertEqual(self.s.publish_state()["history_version"],version)

    def test_update_receipts_carry_a_fixed_size_transaction_summary(self):
        self.call("interaction_begin",dict(transaction_id="drag",action=dict(name="actuators",
            payload=dict(instance="arm",values={"arm":0.}))))
        sizes=[]
        for n in range(1,41):
            result=self.update(n,n/100)
            summary=result["transaction"]
            self.assertTrue(summary["summary"]);self.assertNotIn("requests",summary)
            self.assertEqual((summary["status"],summary["request_count"],summary["input_seq"]),("ACTIVE",n,n))
            sizes.append(len(json.dumps(self.receipt(str(self.counter)))))
        self.assertLessEqual(max(sizes)-min(sizes),16)
        # The full record, with every request id, is in the history snapshot: the end receipt's data.
        end=self.call("interaction_end",dict(transaction_id="drag"))
        record=end["data"]["records"][-1]
        self.assertEqual(len(record["requests"]),40)
        self.assertEqual(record,self.s.history.records[-1])
        self.assertEqual(self.call("history")["data"]["records"][-1],record)

    def test_readers_in_other_processes_and_clean_close(self):
        self.call("play",{"speed":1});self.tick(4);self.call("status")
        code="import sys,json;from pathlib import Path;from ars.base.records.operation_journal import inspect_journal;print(json.dumps(inspect_journal(Path(sys.argv[1]))))"
        live=json.loads(subprocess.run([sys.executable,"-c",code,str(self.s.journal.path)],
            capture_output=True,text=True,check=True,timeout=60).stdout)
        self.assertEqual(live["requests"],{"COMPLETE":2})
        self.assertEqual((live["intervals"],live["unfinished_intervals"],live["complete"]),(1,1,False))
        self.call("pause");self.s.close();self.s.close()
        self.assertTrue(self.s.journal.closed)
        wal=Path(str(self.s.journal.path)+"-wal")
        self.assertTrue(not wal.exists() or wal.stat().st_size==0)
        summary=inspect_journal(self.s.journal.path)
        self.assertTrue(summary["complete"]);self.assertEqual(summary["requests"],{"COMPLETE":3})
        with self.assertRaises(OSError):self.call("status")

    def test_killed_process_leaves_a_consistent_journal(self):
        root=ROOT/"crash"
        child=subprocess.run([sys.executable,"-c",CHILD_CRASH,str(root),str(ROOT/"cache")],
            capture_output=True,text=True,timeout=120)
        self.assertEqual(child.returncode,9,child.stderr)
        path=Path(child.stdout.strip().splitlines()[-1])
        summary=inspect_journal(path)   # integrity_check runs first
        self.assertEqual(summary["requests"],{"COMPLETE":2})   # the uncommitted intent is rolled back
        self.assertEqual((summary["intervals"],summary["unfinished_intervals"],summary["complete"]),(1,1,False))
        db=sqlite3.connect(path)
        try:
            rows=db.execute("SELECT request_id,digest FROM requests").fetchall()
        finally:db.close()
        for rid,digest in rows:
            data=(path.parent/("command-"+hashlib.sha256(rid.encode()).hexdigest()+".json")).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),digest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
