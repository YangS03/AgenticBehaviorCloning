"""Execution packs preserve closed episode evidence and stable scene links."""
import contextlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from ars.front.cli.main import main
from ars.base.project.store import ProjectStore, pack, verify
from ars.base.project.bundle import canonical, sha
from ars.base.project.exec_file import pack_exec, read_exec_manifest, unpack_exec


class ExecFileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="exec-file-", dir=os.environ["ARS_TEST_TMP"]))
        temporary = patch.object(tempfile, "tempdir", str(self.root))
        temporary.start()
        self.addCleanup(temporary.stop)
        identity = self.root / "identity"
        identity.mkdir()
        scene_manifest = dict(schema="ars.scene-file.v1", scene="scene.json", files={"scene.json": sha(b"{}")})
        self.scene_id = sha(canonical(scene_manifest))
        self.plan_id = sha(canonical({"schema": "ars.recon-plan.v1", "task": "fixture"}))
        (identity / "manifest.json").write_bytes(canonical(scene_manifest))
        (identity / "plan.json").write_bytes(canonical({"plan_id": self.plan_id}))
        scene = self.root / "scene"
        scene.mkdir()
        (scene / "scene.json").write_bytes(b"{}")
        store = ProjectStore.create(self.root / "scene-store", "scene")
        store.save({"identity": identity, "scene": scene})
        self.scene = self.root / "fixture.arsscene"
        pack(store.path, self.scene)

    def episode(self, number, state):
        run = self.root / f"run-{number}"
        run.mkdir()
        outcome = dict(schema="ars.episode-outcome.v1", episode_id=str(number), state=state,
                       reason="goal" if state == "succeeded" else "budget:sim_steps",
                       coord=dict(worker_session_id=f"worker-{number}", generation=0, step=12),
                       usage=dict(teacher_messages=1, teacher_characters=5, policy_writes=0,
                                  tokens={"1": 20}, turns={"1": 1}, wall_s=2., sim_steps=12))
        (run / f"episode-{number}-outcome.json").write_bytes(canonical(outcome))
        (run / f"episode-{number}-task.json").write_bytes(canonical({"schema": "ars.task.v2"}))
        (run / "run.json").write_bytes(canonical({"run_id": f"run-{number}", "candidate_commit": "a" * 40}))
        session = run / "agent" / "session-001"
        session.mkdir(parents=True)
        (session / "events.jsonl").write_bytes(b'{"kind":"input","text":"move"}\n')
        persistence = ProjectStore.create(session / "persistence", "exec")
        sample = persistence.put_bytes(b'{"step":12}')
        persistence.put_record("ars.state.v1", {"blob": sample, "fidelity": "APPROX"})
        intervention = dict(session=2, teacher_session=1, text_sha=sha(b"move"), allowed=False,
                            hits=[{"rule": "structure_name", "why": "internal name"}])
        persistence.put_record("ars.intervention.v1", intervention)
        with sqlite3.connect(run / "operations.sqlite") as conn:
            conn.execute("CREATE TABLE journal (sequence INTEGER)")
            conn.execute("INSERT INTO journal VALUES (1)")
        return run, outcome, intervention

    def test_two_episodes_roundtrip_and_stable_identity(self):
        first, success, intervention = self.episode(1, "succeeded")
        second, budget, _ = self.episode(2, "budget")
        flag = {"intervention": "review-1", "reason": "semantic disclosure"}
        (first / "leak_flags.json").write_bytes(canonical([flag]))
        out = self.root / "run.arsexec"
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(main(["exec", "pack", str(self.scene), "--run-dir", str(first),
                                   "--run-dir", str(second), "--out", str(out)]), 0)
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])
        result = json.loads(printed.getvalue())
        rebuilt = pack_exec(self.scene, self.root / "again.arsexec", run_dirs=[first, second])
        self.assertEqual(result["exec_id"], rebuilt["exec_id"])
        manifest = read_exec_manifest(out)
        self.assertEqual(result["exec_id"], sha(canonical(manifest)))
        self.assertEqual(manifest["scene_file_id"], self.scene_id)
        self.assertEqual(manifest["plan_id"], self.plan_id)
        self.assertEqual([e["outcome"] for e in manifest["episodes"]], [success, budget])
        for episode, original in zip(manifest["episodes"], [success, budget]):
            self.assertEqual(episode["run"]["scene_file_id"], self.scene_id)
            self.assertEqual(episode["run"]["plan_id"], self.plan_id)
            self.assertEqual(episode["budgets_used"], original["usage"])
            self.assertEqual(episode["interventions"], [intervention])
            self.assertIn("launch-record.json", episode["absent"])
        self.assertEqual(manifest["episodes"][0]["leak_flags"], [flag])
        self.assertEqual(manifest["episodes"][1]["leak_flags"], [])
        self.assertIn("leak_flags.json", manifest["episodes"][1]["absent"])
        restored = ProjectStore(unpack_exec(out, self.root / "restored"))
        snapshot = restored.materialize(restored.head(), self.root / "snapshot")
        for name, digest in manifest["files"].items():
            self.assertEqual(sha((snapshot / name).read_bytes()), digest)
        self.assertEqual((snapshot / "episode-000000-agent/session-001/events.jsonl").read_bytes(),
                         (first / "agent/session-001/events.jsonl").read_bytes())
        self.assertEqual((snapshot / "episode-000000/operations.sqlite").read_bytes(),
                         (first / "operations.sqlite").read_bytes())
        self.assertFalse(any(name.startswith(("scene/", "plan/")) or name.endswith(".arsscene")
                             for name in manifest["files"]))
        self.assertTrue(verify(out)["ok"])

    def test_missing_outcome_rejected(self):
        run = self.root / "unfinished"
        run.mkdir()
        with self.assertRaisesRegex(ValueError, "expected one Outcome"):
            pack_exec(self.scene, self.root / "unfinished.arsexec", run_dirs=[run])
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])

    def test_rollout_attempts_and_segment_roundtrip(self):
        from ars.agent_workflows_verified.flows.teacher_student.trajectory import write
        from ars.app.learning.init_state.trajectories import load
        run, first, _ = self.episode(1, 'failed')
        second = dict(first, episode_id='2', state='succeeded')
        (run/'episode-2-outcome.json').write_bytes(canonical(second))
        (run/'episode-2-task.json').write_bytes(canonical({'schema': 'ars.task.v2'}))
        states = [dict(schema='ars.robot-state.v6', step=i, time_s=float(i), body_names=['body'],
                       body_q=[[0,0,0,0,0,0,1]], body_qd=[[0]*6], joint_q=[], joint_qd=[],
                       model_robots=[], health=dict(valid=True), usage={'tokens': 1}) for i in range(13)]
        trajectory = write(run/'trajectories', 'full', states,
            task=dict(scene_file_id=self.scene_id, scene_sha256='c'*64, plan_id=self.plan_id),
            task_path=run/'episode-2-task.json', outcome=second,
            source=dict(kind='agent', tier=3, role='student', usage={}, episode_id='rollout'),
            code_commit='a'*40, control_dt_s=.01, segment=dict(kind='full'),
            events=[dict(step=1, tool='ars_act')])
        row = dict(trajectory, file='trajectories/full.json')
        attempts = [dict(id=o['episode_id'], outcome=o, student=dict(fresh=True)) for o in (first, second)]
        (run/'rollout.json').write_bytes(canonical(dict(episode_id='rollout', attempts=attempts,
                                                       trajectories=[row], budgets_used=dict(tokens=42))))
        out = self.root/'curated.arsexec'
        pack_exec(self.scene, out, run_dirs=[run])
        episode = read_exec_manifest(out)['episodes'][0]
        self.assertEqual(episode['attempts'], attempts)
        self.assertEqual(episode['budgets_used'], dict(tokens=42))
        store = ProjectStore(unpack_exec(out, self.root/'curated-store'))
        snapshot = store.materialize(store.head(), self.root/'curated-snapshot')
        path = snapshot/episode['segments'][0]['file']
        self.assertEqual(len(load(path)[0]),13)
        self.assertEqual((path.parent/'full-agent.jsonl').read_bytes(),(run/'trajectories/full-agent.jsonl').read_bytes())


if __name__ == "__main__":
    unittest.main()
