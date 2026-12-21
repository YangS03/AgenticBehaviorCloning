"""One fixture workspace per rubric category, with pass/fail/unknown evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from test_r2s_checks import build
from r2s_support import rubric_for, run_rec, seal_warnings, seal_session, seal_unknown
from ars.agent_workflows_verified.checks import task, video
from ars.agent_workflows_verified.checks.common import Context, guarded
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import dump_json, load_json
from ars.base.project.store import ProjectStore
from ars.base.records.samples import write_samples
from ars.base.project.plan import canonical_plan


class Categories(unittest.TestCase):
    def fixture(self):
        box, scene = build()
        self.addCleanup(box.cleanup)
        folder = box.root / "a2"
        folder.mkdir()
        def ref(name, value=None):
            path = folder / name
            if value is not None:
                dump_json(path, value)
            return {"path": str(path), "sha256": sha256_file(path)}
        self.ref, self.folder = ref, folder
        manifest = load_json(box.manifest)
        source = manifest["files"][0]
        mask = np.ones((8, 8), dtype=np.uint8) * 255
        Image.fromarray(mask).save(folder / "mask.png")
        np.savez(folder / "seg.npz", seg=np.ones((8, 8), dtype=int))
        frame_sha = ref("mask.png")["sha256"]
        frames = [{"frame": i, "t_s": float(i), "sha256": frame_sha, "w": 8, "h": 8, "file": "mask.png"} for i in (0, 1)]
        index = ref("index.json", {"schema": "scene-recon.video.v1", "video": {"file": source["path"], "sha256": source["sha256"]}, "frames": frames})
        camera = ref("cameras.json", {"frames": [{"frame_id": f["frame"], "file": f["file"], "width": 8, "height": 8,
                     "intrinsic_matrix": [[4, 0, 4], [0, 4, 4], [0, 0, 1]], "camera_to_world_opencv": np.eye(4).tolist(),
                     "t_s": f["t_s"], "sha256": frame_sha} for f in frames]})
        self.v = {"indexes": [index], "cameras": camera,
                  "frames": [{**f, "usage": "modeling" if f["frame"] == 0 else "held_out", "visible": ["K01"], "excluded": {}} for f in frames],
                  "camera_evidence": {"level": "inferred", "cue": "shared points", "source": "evt-1"},
                  "correspondences": [{"point": "p", "xyz": [0, 0, 1], "observations": [{"frame": i, "uv": [4, 4]} for i in (0, 1)]}],
                  "scale": [{"source": s, "known_m": 1., "modeled_m": 1., "level": "inferred", "cue": s, "uncertainty_m": .01, "frames": [0]} for s in ("table", "reference")],
                  "comparisons": []}
        scene_data = load_json(scene / "scene.json")
        obj = scene_data["objects"][0]
        scene_data["robots"] = [{**obj, "name": name} for name in ("arm_a", "arm_b", "arm_c")]
        scene_data["rules"] = []
        dump_json(scene / "scene.json", scene_data)
        for f in frames:
            self.v["comparisons"].append({"frame": f["frame"], "object": "K01", "mask": {**ref("mask.png"), "level": "inferred", "cue": "outline"},
                 "segmentation": ref("seg.npz"), "label": 1, "camera_sha256": camera["sha256"],
                 "scene_sha256": sha256_file(scene / "scene.json"), "state": {}})
        dump_json(scene / "evidence" / "video.json", self.v)
        code, _, err = run_rec("edit", "-m", "A2 fixture", "--scene", str(scene))
        self.assertEqual(code, 0, err)
        self.ctx = Context(str(scene), rubric_for(scene))
        env = load_json(box.env)
        import ars
        from pathlib import Path
        env["ars_src"] = str(Path(ars.__file__).parent.parent)
        self.ctx.ws.config["env"] = env
        self.v["camera_evidence"]["source"] = f"evt-{self.ctx.ws.events()[0]['seq']}"
        self.ctx.thresholds = {**self.ctx.thresholds, "CAM-02": {"size_error_max_pct": 5},
            "SIL": {"iou_min": .8}, "TSK-03": {"position_max_m": .01, "rotation_max_deg": 1}}
        self.data = {"robots": {}, "rule_reasons": {}}
        store = ProjectStore.create(folder / "plan.arsscene", "recon")
        shot = store.put_bytes(b"sim shot")
        self.raw_plan = {"schema": "ars.recon-plan.v1", "task": "move", "video": {"sha256": source["sha256"], "fps": 1}, "steps": [
            {"id": "step1", "text": "move", "keyframes": [{"frame": 0, "t_s": 0., "sha256": frame_sha, "camera": "cam"}],
             "sim_shots": [{"sha256": shot, "camera": "cam", "state": "initial"}],
             "done_when": {"kind": "body_axis", "subject": "body", "index": 0, "lower": 1, "upper": 2},
             "key_poses": [{"tcp_obj": [0, 0, 0, 0, 0, 0, 1], "gripper": 0., "frame": "K01", "from_trial": "trial", "robot": r["name"]} for r in scene_data["robots"]],
             "evidence": {k: {"level": "inferred", "cue": "trial and video"} for k in ("done_when", "key_poses", "sim_shots")}, "student_hint": "Move closer."}]}
        identity = store.put_bytes(canonical_plan(self.raw_plan))
        self.data["plan"] = {"store": str(store.path), "plan_id": identity}
        self.trial_plan_id = identity
        outcome = {"schema": "ars.episode-outcome.v1", "episode_id": "trial", "state": "succeeded", "reason": "success",
                   "coord": {"worker_session_id": "worker", "generation": 1, "step": 1}, "usage": {}}
        # The driver's records of the bound trial (seal.publish_trial refs): Outcome, task and samples.
        self.trial = {"outcome": ref("episode-trial-outcome.json", outcome),
            "samples": [{"worker_session_id": "worker", "generation": 1, "step": i, "time_s": float(i), "body_names": ["body"],
                         "body_q": [[i, 0, 0, 0, 0, 0, 1]], "body_qd": [[0]*6], "joint_q": [0]*3, "joint_qd": [0]*3,
                         "penetration_m": 0., "usage": {"sim_steps": i}} for i in (0, 1)],
            "budgets": {"sim_steps": 100}}
        # What the key_poses probe returns for the plan's poses (world.robots.ik.key_poses; tests/unit/test_key_poses.py).
        self.key_rows = [{"step_id": "step1", "pose_index": i, "robot": r["name"], "tcp": "default", "frame": "K01",
                          "match": {"step": 1, "position_error_m": 0., "rotation_error_deg": 0.},
                          "ik": {"position_error_m": 0., "rotation_error_deg": 0., "within_tolerance": True,
                                 "collision_free": True}} for i, r in enumerate(scene_data["robots"])]
        self.save_trial()
        self.data["hint_review"] = {"plan_id": identity, "actor": "recon", "flags": []}
        return folder

    def save_trial(self):
        self.trial["task"] = self.ref("episode-trial-task.json", {"schema": "ars.task.v2", "plan_id": self.trial_plan_id,
                                                                      "budgets": self.trial["budgets"]})
        write_samples(self.folder / "episode-trial-samples.npz", self.trial["samples"])
        self.data["driver_trial"] = {"task": self.trial["task"], "outcome": self.trial["outcome"],
                                     "samples": self.ref("episode-trial-samples.npz")}

    def key_poses(self, fn):
        """Run fn with the key_poses probe answering self.key_rows (the other probes run)."""
        from unittest.mock import patch
        real = task.probe
        def probe(ctx, operation, stall_s=120, **data):
            return copy.deepcopy(self.key_rows) if operation == "key_poses" else real(ctx, operation, stall_s, **data)
        with patch.object(task, "probe", side_effect=probe):
            return fn()

    def verdict(self, item, fn, expected):
        rows = guarded(item, "scene", "model", fn)
        self.assertTrue(rows)
        self.assertEqual({r["verdict"] for r in rows}, {expected}, rows)

    def test_seal_driver_trial_success_and_failure(self):
        from ars.agent_workflows_verified.checks.seal import publish_trial
        from ars.base.project.bundle import evidence_identity
        from ars.world.robots.manager import RobotManager
        from ars.base.project.scene_repo import SceneRepo
        folder = self.fixture()
        ctx = self.ctx
        task_ref = self.ref('driver-task.json', dict(schema='ars.task.v2', plan_id=self.trial_plan_id,
            scene_sha256=sha256_file(ctx.ws.scene_json), budgets=self.trial['budgets'],
            goal=self.raw_plan['steps'][-1]['done_when']))
        write_samples(folder/'driver-samples.npz', self.trial['samples'])
        samples = self.ref('driver-samples.npz')
        binding = dict(plan_id=self.trial_plan_id, task_sha256=task_ref['sha256'],
            outcome_sha256=self.trial['outcome']['sha256'], scene_sha256=sha256_file(ctx.ws.scene_json),
            commit=ctx.commit, tree=ctx.tree, physical_identity=evidence_identity(SceneRepo.open(ctx.ws.scene_json), ctx.commit,
                                                                  folder/'identity', live_sources=True, robot_manager=RobotManager))
        trial = dict(binding=binding, task_path=task_ref['path'], outcome_path=self.trial['outcome']['path'],
                     samples_path=samples['path'])
        dump_json(ctx.run_dir/'inputs/task.json', self.data)
        publish_trial(ctx.run_dir, self.data['plan']['store'], {'plan_id': self.trial_plan_id}, trial)
        published = load_json(ctx.run_dir/'inputs/task.json')
        self.assertNotIn('trials', published)
        self.assertEqual(published['driver_trial']['samples']['sha256'], samples['sha256'])
        self.assertFalse((ctx.run_dir/'inputs/driver-trial.json').exists())
        _, rows = self.key_poses(lambda: task.run(ctx))
        self.assertEqual([v['verdict'] for v in rows if v['id'] == 'TSK-01'], ['pass'])
        self.assertEqual([v['verdict'] for v in rows if v['id'] in ('TSK-02', 'TSK-03')], ['pass'])  # TSK-02 retired (rubric v2)
        blocked = seal_warnings('video-task', rows)
        self.assertFalse(any(r.startswith('TSK-01:') for r in blocked), blocked)
        outcome = load_json(trial['outcome_path'])
        outcome['state'] = 'failed'
        dump_json(trial['outcome_path'], outcome)
        binding['outcome_sha256'] = sha256_file(trial['outcome_path'])
        publish_trial(ctx.run_dir, self.data['plan']['store'], {'plan_id': self.trial_plan_id}, trial)
        _, rows = task.run(ctx)
        self.assertEqual([v['verdict'] for v in rows if v['id'] == 'TSK-01'], ['fail'])
        self.assertTrue(any(r.startswith('TSK-01: fail') for r in seal_warnings('video-task', rows)))

    def test_driver_trial_step_goal_order(self):
        from ars.agent_workflows_verified.checks.seal import publish_trial
        from ars.base.project.bundle import evidence_identity
        from ars.world.robots.manager import RobotManager
        from ars.base.project.scene_repo import SceneRepo
        folder = self.fixture()
        ctx = self.ctx
        first = self.raw_plan['steps'][0]
        lift = {'kind': 'body_axis', 'subject': 'body', 'index': 1, 'lower': 1, 'upper': 2}
        second = {**copy.deepcopy(first), 'id': 'step2', 'done_when': lift}
        self.raw_plan['steps'].append(second)
        store = ProjectStore.open(self.data['plan']['store'])
        identity = evidence_identity(SceneRepo.open(ctx.ws.scene_json), ctx.commit, folder/'identity', live_sources=True, robot_manager=RobotManager)

        def tsk01(xs, ys, final=lift, goal=None):
            second['done_when'] = final
            self.trial_plan_id = self.data['plan']['plan_id'] = store.put_bytes(canonical_plan(self.raw_plan))
            goal = goal or {'kind': 'all', 'of': [first['done_when'], lift]}
            samples = [{**self.trial['samples'][0], 'step': i, 'time_s': float(i), 'body_q': [[x, y, 0, 0, 0, 0, 1]],
                        'usage': {'sim_steps': i}} for i, (x, y) in enumerate(zip(xs, ys))]
            outcome = load_json(self.trial['outcome']['path'])
            outcome['coord']['step'] = len(samples) - 1
            outcome_ref = self.ref('episode-trial-outcome.json', outcome)
            task_ref = self.ref('driver-task.json', dict(schema='ars.task.v2', plan_id=self.trial_plan_id,
                scene_sha256=sha256_file(ctx.ws.scene_json), budgets=self.trial['budgets'],
                goal=goal))
            write_samples(folder/'driver-samples.npz', samples)
            binding = dict(plan_id=self.trial_plan_id, task_sha256=task_ref['sha256'],
                outcome_sha256=outcome_ref['sha256'], scene_sha256=sha256_file(ctx.ws.scene_json),
                commit=ctx.commit, tree=ctx.tree, physical_identity=identity)
            dump_json(ctx.run_dir/'inputs/task.json', self.data)
            publish_trial(ctx.run_dir, self.data['plan']['store'], {'plan_id': self.trial_plan_id},
                          dict(binding=binding, task_path=task_ref['path'], outcome_path=outcome_ref['path'],
                               samples_path=str(folder/'driver-samples.npz')))
            data = load_json(ctx.run_dir/'inputs/task.json')
            [row] = guarded('TSK-01', 'scene', 'ars', lambda: task.task_check(ctx, data, 'TSK-01'))
            return row

        # Both step Goals first met on the last sample (the driver stops there): ordered.
        self.assertEqual(tsk01([0, 0, 1], [0, 0, 1])['verdict'], 'pass')
        self.assertEqual(tsk01([0, 1, 1], [0, 0, 1])['verdict'], 'pass')
        reversed_order = tsk01([0, 0, 1], [0, 1, 1])
        self.assertEqual(reversed_order['verdict'], 'pass')
        self.assertIn('step2 first met before step1', reversed_order['measure']['step_order'])
        self.assertEqual(tsk01([0, 1, 0], [0, 1, 1])['verdict'], 'pass')
        both = {'kind': 'all', 'of': [first['done_when'], lift]}
        lost = tsk01([0, 1, 0], [0, 1, 1], final=both, goal=both)
        self.assertEqual(lost['verdict'], 'pass')
        self.assertIn('final step Goal step2 not holding at the final sample', lost['measure']['step_order'])
        unmet = tsk01([0, 0, 1], [0, 0, 0])
        self.assertEqual(unmet['verdict'], 'pass')
        self.assertEqual(unmet['measure']['step_order'], 'driver samples do not witness all step Goals')

    def test_seal_without_trial_evidence_blocks(self):
        from ars.agent_workflows_verified.checks.seal import publish_trial
        self.fixture()
        ctx = self.ctx
        dump_json(ctx.run_dir/'inputs/task.json', {})
        _, rows = task.run(ctx)
        self.assertTrue(any(r.startswith('TSK-01: unknown') for r in seal_warnings('video-task', rows)))
        publish_trial(ctx.run_dir, self.data['plan']['store'], {'plan_id': self.trial_plan_id}, None)
        _, rows = task.run(ctx)
        self.assertEqual([v['verdict'] for v in rows if v['id'] == 'TSK-01'], ['fail'])
        self.assertTrue(any(r.startswith('TSK-01: fail') for r in seal_warnings('video-task', rows)))

    def test_seal_unknown_is_a_warning_card(self):
        profile = 'video-task'
        # rubric v2: an applicable warning item's unknown is a warning card for the agent; nothing blocks.
        rows = [dict(id='TSK-01', target='scene', verdict='pass'),
                dict(id='PHY-09', target='scene', verdict='unknown', reason='missing contact coverage'),
                *(dict(id=item, target='scene', verdict='pass') for item in ('GEN-07', 'VIS-09', 'VIS-10'))]
        self.assertEqual(seal_warnings(profile, rows), ['PHY-09: unknown: missing contact coverage'])
        self.assertTrue(any(c['id'] == 'PHY-09' for c in seal_unknown(profile, rows)))
        # No TSK-01 verdict at all is a framework row: a card with actor framework, never the agent's.
        self.assertTrue(any(c['id'] == 'TSK-01' and c['actor'] == 'framework' for c in seal_unknown(profile, rows[1:])))
        self.assertNotIn('TSK-01', [r.split(':')[0] for r in seal_warnings(profile, rows[1:])])

    def test_every_fail_is_one_card_and_none_blocks(self):
        # rubric v2: every fail of an applicable warning or hint item is one card (level kept on the card); an id the
        # rubric does not name counts as a warning.
        from ars.agent_workflows_verified.checks.seal import level_fails
        profile = 'video-task'
        agent = seal_session(profile)
        rows = [dict(id='TSK-01', target='scene', verdict='pass'),
                dict(id='COL-06', target='K01/drawer', verdict='fail', reason='gap'),
                dict(id='GEN-02', target='K01', verdict='fail', reason='missing')]
        logged = [dict(id=item, target='scene', verdict='pass') for item in ('GEN-07', 'VIS-09', 'VIS-10')]
        self.assertEqual(seal_warnings(profile, rows[:2] + logged), ['COL-06: fail: gap'])
        cards = {c['id']: c for c in agent.warning_cards(rows + logged, ran=agent.seal_modules())}
        levels = {i['id']: i['level'] for i in agent.for_checks().items()}
        self.assertEqual({k: cards[k]['level'] for k in ('COL-06', 'GEN-02')}, {k: levels[k] for k in ('COL-06', 'GEN-02')})
        for item in ('PHY-09', 'COL-01'):
            failure = dict(id=item, target='scene', verdict='fail', reason='integrity')
            self.assertIn(item + ': fail: integrity', seal_warnings(profile, logged + rows + [failure]))
        self.assertEqual([v['id'] for v in level_fails(agent.for_checks(), [dict(id='XYZ-99', verdict='fail')])], ['XYZ-99'])

    def test_seal_replay_keeps_its_task_rules(self):
        from ars.agent_workflows_verified import profiles
        self.fixture()
        ctx = self.ctx
        ctx.ws.config['profile'] = profiles.pin('video-replay')
        replay_task = self.ref('replay-task.json', dict(scene_sha256=sha256_file(ctx.ws.scene_json),
                                                     goal=self.raw_plan['steps'][-1]['done_when']))
        dump_json(ctx.run_dir/'inputs/task.json', dict(replay=dict(task=replay_task, outcome=self.trial['outcome'])))
        _, rows = task.run(ctx)
        self.assertEqual([v['verdict'] for v in rows if v['id'] == 'TSK-01'], ['pass'])
        blocked = seal_warnings('video-replay', rows)
        self.assertFalse(any(r.startswith(('TSK-01:', 'TSK-03:', 'TRC-01:', 'TRC-02:')) for r in blocked), blocked)

    def test_cam(self):
        self.fixture()
        for frame in self.v["frames"]: frame["usage"] = "fitting"
        fn = lambda: video.camera_check(self.ctx, self.v, "CAM-01")
        self.verdict("CAM-01", fn, "pass")
        self.v["correspondences"][0]["observations"][1]["uv"] = [0, 0]
        self.verdict("CAM-01", fn, "pass")
        self.v["camera_evidence"]["level"] = "assumed"
        self.verdict("CAM-01", fn, "fail")
        fn = lambda: video.camera_check(self.ctx, self.v, "CAM-02")
        self.verdict("CAM-02", fn, "pass")
        self.v["scale"][1]["modeled_m"] = 2
        self.verdict("CAM-02", fn, "fail")
        self.ctx.thresholds["CAM-02"] = {}  # unmeasured for inferred cameras: the error is reported, not judged
        self.verdict("CAM-02", fn, "pass")

    def test_vis(self):
        self.fixture()
        self.v["correspondences"][0]["observations"] = [{"frame": 0, "uv": [4, 4]}]
        report = lambda: video.visual_check(self.ctx, self.v, "VIS-01", "K01")  # a report: IoUs, never judged
        shape = lambda: [video._shape(self.ctx, report()[0])]  # VIS-08: the held-out silhouettes against SIL.iou_min
        self.verdict("VIS-01", report, "pass")
        self.verdict("VIS-08", shape, "pass")
        self.v["comparisons"][1]["label"] = 2
        self.verdict("VIS-01", report, "pass")
        self.assertIn(0.0, report()[0]["measure"]["iou"])
        self.verdict("VIS-08", shape, "fail")
        self.v["comparisons"][1]["label"] = 1
        self.v["frames"][1]["usage"] = "modeling"  # no held-out frame: every keyframe counts
        self.verdict("VIS-08", shape, "pass")
        saved = self.v.pop("comparisons")
        self.verdict("VIS-01", report, "unknown")
        self.verdict("VIS-08", shape, "unknown")
        self.v["comparisons"] = saved

    def test_art(self):
        self.fixture()
        from ars.agent_workflows_verified.checks.model import ObjectModel
        obj = self.ctx.objects[0]
        joint = ObjectModel(obj).joints[0]
        value = sum(joint["range"]) / 2
        obj.sidecar["openings"] = {joint["name"]: [{"frame": 0, "value": value, "unit": "rad", "level": "inferred", "cue": "opening"}]}
        comp = {**self.v["comparisons"][0], "joint": joint["name"], "state": {f"K01/{joint['name']}": value}}
        self.v["comparisons"].append(comp)
        for item in ("ART-13", "ART-14"):
            fn = lambda: video.articulation_check(self.ctx, self.v, obj, joint, item)
            self.verdict(item, fn, "pass")
            if item == "ART-13":
                comp.update(state="rendered open", value=value)
                self.verdict(item, fn, "pass")
                comp["label"] = 2
            else: obj.sidecar["openings"][joint["name"]][0]["value"] = joint["range"][1] + 1
            self.verdict(item, fn, "fail")
            saved = obj.sidecar.pop("openings")
            self.verdict(item, fn, "unknown")
            obj.sidecar["openings"] = saved

    def test_rob(self):
        self.fixture()
        from ars.world.robots.model import RobotModelIR
        obj = self.ctx.objects[0]
        fields = {k: [] for k in ("bodies", "joints", "geometries", "sites", "actuators", "tendons", "equalities", "sensors", "cameras", "keyframes", "capabilities")}
        fields["keyframes"] = [{"name": obj.semantics["home"]}]
        fields["bodies"] = [dict(id=0, name="world")]
        fields["sites"] = [dict(name="tool", bodyid=0, pos=[0, 0, 1], quat=[1, 0, 0, 0])]
        ir = RobotModelIR(schema="ars.robot-model.v1", source={"pack_id": obj.manifest["id"], "manifest_sha256": sha256_file(obj.pack)},
                          semantics=obj.semantics, contacts={}, options={}, native={}, **fields)
        row = {"prepare": self.ref("prepare.json", {"status": "PREPARED", "sha256": ir.sha256}),
               "ir": self.ref("ir.json", {"model": ir.to_dict(), "sha256": ir.sha256}),
               "assembly": self.ref("assembly.json", {**{p: {"local_id": p} for p in ("arm", "gripper", "mount")},
                   "reference": {"mount_transform": [0, 0, 0, 0, 0, 0, 1], "joint_mapping": {"a": "b"},
                                 "tcp": {"body": "world", "position": [0, 0, 1]}},
                   "assembled": {"mount_transform": [0, 0, 0, 0, 0, 0, -1], "joint_mapping": {"a": "b"},
                                 "tcp": {"site": "tool"}}}),
               "initial_contacts": self.ref("contacts.json", {"scene_sha256": sha256_file(self.ctx.ws.scene_json), "robots": [r["name"] for r in self.ctx.scene["robots"]],
                   "complete": True, "exclusions": [], "penetration_m": [0.000033]})}
        for robot in self.ctx.scene["robots"]:
            self.data["robots"][robot["name"]] = row
        for item, key in (("ROB-01", "prepare"), ("ROB-02", "assembly"), ("ROB-03", "initial_contacts")):
            for robot in self.ctx.scene["robots"]:
                fn = lambda: task.robot_check(self.ctx, self.data, robot, item)
                self.verdict(item, fn, "pass")
                original = row[key]
                bad = load_json(original["path"])
                if item == "ROB-01": bad["status"] = "FAILED"
                elif item == "ROB-02": bad["reference"]["tcp"]["position"][2] += 1e-4
                else: bad["penetration_m"] = [0.002501]
                row[key] = self.ref("bad.json", bad)
                self.verdict(item, fn, "fail")
                del row[key]
                self.verdict(item, fn, "unknown")
                row[key] = original

    def test_camera_edit_keeps_physics_evidence(self):
        # ROB-03 and TSK-04 evidence is bound by physical identity, so a camera-only commit keeps it; VIS-01 goes stale.
        self.fixture()
        scene = self.ctx.ws.scene_json
        before = sha256_file(scene)
        robots = [r["name"] for r in self.ctx.scene["robots"]]
        contacts = self.ref("contacts.json", {"scene_sha256": before, "robots": robots, "complete": True,
                                              "exclusions": [], "penetration_m": [0.000033]})
        for name in robots:
            self.data["robots"][name] = {"initial_contacts": contacts}
        rob = lambda: task.robot_check(self.ctx, self.data, self.ctx.scene["robots"][0], "ROB-03")
        vis = lambda: video.visual_check(self.ctx, self.v, "VIS-01", "K01")
        self.verdict("VIS-01", vis, "pass")

        def commit(change):
            data = load_json(scene)
            change(data)
            dump_json(scene, data)
            code, _, err = run_rec("edit", "-m", "edit", "--scene", str(scene.parent))
            self.assertEqual(code, 0, err)
            self.ctx._scene_identities = {}
        rig = load_json(Path(__file__).parents[1] / "fixtures/camera-rig.json")
        commit(lambda data: data.update(camera_rig=rig))
        self.verdict("ROB-03", rob, "pass")
        self.assertTrue(task.scene_current(self.ctx, before))  # the TSK-04 feasibility binding
        self.verdict("VIS-01", vis, "unknown")
        commit(lambda data: data["objects"][0].update(position=[0, 0, 1]))
        self.verdict("ROB-03", rob, "unknown")
        self.assertFalse(task.scene_current(self.ctx, before))

    def test_rul(self):
        self.fixture()
        self.ctx.scene["constraints"] = [{"id": "mount", "joint": "K01/hinge"}]
        self.ctx.scene["rules"] = [{"id": "release", "when": {"joint": "K01/hinge", "gte": 3}, "then": {"release": "mount"}}]
        self.data["rule_reasons"] = {"release": "thread approximation"}
        fn = lambda: task.rules_check(self.ctx, self.data)
        self.verdict("RUL-01", fn, "pass")
        self.ctx.scene["rules"][0]["when"]["joint"] = "wrong"
        self.verdict("RUL-01", fn, "fail")
        del self.data["rule_reasons"]
        self.verdict("RUL-01", fn, "unknown")

    def test_trial_measurements(self):
        self.fixture()
        check = lambda item: self.key_poses(lambda: task.task_check(self.ctx, self.data, item))[0]
        for sample in self.trial["samples"]:
            sample["run_health"] = {"max_contact_depth": sample.pop("penetration_m") + .003}
        samples = self.trial["samples"]
        samples.append({**samples[-1], "step": 3})
        outcome = load_json(self.trial["outcome"]["path"])
        outcome["coord"]["step"] = 3
        self.trial["outcome"] = self.ref("episode-trial-outcome.json", outcome)
        self.save_trial()
        # (the trial's contact depth is PHY-09's report since rubric v2: checks/final.py, test_r2s_checks RunHealth)
        # TSK-03: the nearest recorded state of each key pose and IK there, judged by the thresholds.
        self.key_rows[0]["match"]["position_error_m"] = .02
        self.ctx.thresholds["TSK-03"]["position_max_m"] = .03
        self.assertEqual(check("TSK-03")["verdict"], "pass")
        self.ctx.thresholds["TSK-03"]["position_max_m"] = .01
        far = check("TSK-03")
        self.assertEqual(far["verdict"], "fail")
        self.assertIn("step1 key_poses[0]", far["reason"])
        self.ctx.thresholds["TSK-03"]["position_max_m"] = None
        pose = check("TSK-03")
        self.assertEqual(pose["verdict"], "unknown")
        self.assertEqual(pose["measure"]["max_match_position_error_m"], .02)
        self.key_rows[-1]["ik"]["collision_free"] = False
        unreached = check("TSK-03")
        self.assertEqual(unreached["verdict"], "fail")
        self.assertIn("step1 key_poses[2]", unreached["reason"])

    def test_key_poses_bind_the_trial(self):
        self.fixture()
        check = lambda item, data: guarded(item, "scene", "ars",
                                           lambda: self.key_poses(lambda: task.task_check(self.ctx, data, item)))[0]
        # Before the seal no trial is bound: TSK-01..03 are unknown.
        before = {k: v for k, v in self.data.items() if k != "driver_trial"}
        for item in ("TSK-01", "TSK-03"):
            row = check(item, before)
            self.assertEqual(row["verdict"], "unknown", row)
            self.assertIn("publishes the bound trial at the seal", row["reason"])
        store = ProjectStore(self.data["plan"]["store"])
        changed = copy.deepcopy(self.raw_plan)
        changed["steps"][0]["key_poses"][0]["from_trial"] = "other"
        self.data["plan"]["plan_id"] = store.put_bytes(canonical_plan(changed))
        row = check("TSK-03", self.data)
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("from_trial is not the bound trial trial", row["reason"])
        del changed["steps"][0]["key_poses"][0]
        self.data["plan"]["plan_id"] = store.put_bytes(canonical_plan(changed))
        row = check("TSK-03", self.data)
        self.assertEqual(row["verdict"], "unknown")
        self.assertIn("cover robots ['arm_b', 'arm_c']", row["reason"])

    def test_tsk(self):
        self.fixture()
        fn = lambda: self.key_poses(lambda: task.task_check(self.ctx, self.data, "TSK-03"))
        self.verdict("TSK-03", fn, "pass")
        original, rows = copy.deepcopy(self.trial), copy.deepcopy(self.key_rows)
        self.key_rows[-1]["ik"]["within_tolerance"] = False
        self.save_trial()
        self.verdict("TSK-03", fn, "fail")
        self.trial, self.key_rows = original, rows
        self.save_trial()
        # TSK-01 reads the driver's binding, published at the seal (test_seal_driver_trial_success_and_failure).
        del self.data["driver_trial"]
        dump_json(self.ctx.run_dir / "inputs" / "task.json", self.data)
        path, rows = task.run(self.ctx)
        self.assertTrue(path.is_file())
        from ars.agent_workflows_verified.checks.run import checker_module
        from ars.agent_workflows_verified.scene_tools import scorecard
        self.assertIs(checker_module("task"), task)
        self.assertIs(checker_module("video"), video)
        video.run(self.ctx)
        card, _ = scorecard.build(self.ctx.ws, rubric=self.ctx.rubric)
        self.assertEqual(next(c for c in card["cells"] if c["id"] == "TSK-01")["verdict"], "unknown")

    def test_trc_diagnostics(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from ars.agent_workflows_verified.checks.common import summary
        from ars.agent_workflows_verified.scene_tools import scorecard
        row = {"level": "inferred", "cue": "observation"}
        raw = {"steps": [{"id": "phase-a", "evidence": {k: dict(row) for k in
                ("done_when", "key_poses", "sim_shots")}}]}
        obj = SimpleNamespace(name="part-a", sidecar={"params": {"mass": dict(row)}})
        ctx = SimpleNamespace(objects=[obj], ws=SimpleNamespace(events=lambda: []))
        data = {"camera_evidence": dict(row), "scale": [dict(row)], "comparisons": [{"mask": dict(row)}]}
        with patch.object(task, "plan", return_value=raw), patch.object(task, "evidence", return_value=data), patch.object(task, "frame_index", return_value={}):
            run = lambda: guarded("TRC-02", "revision", "model", lambda: task.trace_check(ctx, {}, "TRC-02"))
            self.assertEqual(run()[0]["verdict"], "pass")
            # a new checks run: event ids are read once per run (checks/reuse.py event_ids)
            ctx = SimpleNamespace(objects=[obj], ws=SimpleNamespace(events=lambda: [{"seq": 7}]))
            obj.sidecar["params"]["mass"] = {"level": "measured", "source": "evt-7"}
            self.assertEqual(run()[0]["verdict"], "pass")
            for container, field, location in ((raw["steps"][0]["evidence"], "sim_shots", "plan.steps[0]"),
                    (data, "camera_evidence", "video.camera_evidence"), (data, "scale", "video.scale"),
                    (data["comparisons"][0], "mask", "video.comparisons[0].mask")):
                saved = container.pop(field)
                missing = run()[0]
                self.assertEqual(missing["verdict"], "unknown")
                self.assertIn(location, missing["reason"])
                container[field] = saved
            raw["steps"][0]["evidence"]["done_when"]["level"] = "invalid"
            obj.sidecar["params"]["mass"] = {"level": "prior", "source": "absent"}
            for entry in (data["camera_evidence"], data["scale"][0], data["comparisons"][0]["mask"]):
                entry["level"] = "observed"
            verdicts = run()
            self.assertEqual(verdicts[0]["verdict"], "fail")
            issues = verdicts[0]["measure"]["issues"]
            self.assertEqual(len(issues), 5)
            text = summary("task", verdicts, "/tmp/verdicts/task.json")
            for field in ("phase-a", "part-a", ".source", "video.camera_evidence.level", "video.scale[0].level", "video.comparisons[0].mask.level"):
                self.assertIn(field, text)
            self.assertIn("/tmp/verdicts/task.json", summary("task", verdicts, "/tmp/verdicts/task.json", limit=1))
            cell = {"id": "TRC-02", "level": "warning", "target": "revision", "verdict": "fail", "parts": verdicts,
                    "reason": verdicts[0]["reason"], "evidence": ["/tmp/verdicts/task.json"]}
            with patch.object(scorecard, "quality_cost_line", return_value="counts"):
                text = scorecard.failing({"cells": [cell]})
                self.assertIn("part-a", text)
                self.assertIn("video.scale[0].level", text)
                issues.extend(copy.deepcopy(issues))
                self.assertIn("full diagnostics in /tmp/verdicts/task.json", scorecard.failing({"cells": [cell]}))
            del obj.sidecar["params"]["mass"]["level"]
            missing = run()[0]
            self.assertEqual(missing["verdict"], "unknown")  # missing dominates earlier failures, as before
            self.assertIn("object part-a.params['mass'].level", missing["reason"])

    def test_summary_long_fields(self):
        from ars.agent_workflows_verified.checks.common import summary, V
        rows = [V("TRC-02", "object\n" + "t" * 300, "fail", "model", measure={"issues": [
            {"field": "params.mass\n" + "f" * 300, "reason": "source unresolved\n" + "r" * 300}]})]
        before = copy.deepcopy(rows)
        text = summary("task", rows, "/tmp/verdicts/task.json")
        self.assertIn("object", text)
        self.assertIn("params.mass", text)
        self.assertIn("source unresolved", text)
        self.assertEqual(len(text.splitlines()), 3)
        self.assertLessEqual(len(text.splitlines()[1]), 240)
        self.assertIn("full diagnostics (1 rows) in /tmp/verdicts/task.json", text)
        self.assertEqual(rows, before)

    def test_scorecard_output_budget(self):
        from unittest.mock import patch
        from ars.agent_workflows_verified.scene_tools import scorecard
        cells = [{"id": "TRC-02", "level": "warning", "target": "object-" + "x" * 300,
                  "verdict": verdict, "reason": "missing field\n" + "y" * 500,
                  "evidence": ["/tmp/verdicts/task.json"]}
                 for verdict in ("fail", "unknown") for _ in range(40)]
        cells[0]["parts"] = [{"target": "part\n" + "z" * 200, "measure": {"issues": [
            {"field": "params\n" + "f" * 500, "reason": "invalid level\n" + "r" * 500}]}}]
        card = {"cells": cells}
        before = json.dumps(card, sort_keys=True)
        with patch.object(scorecard, "quality_cost_line", return_value="counts"):
            text = scorecard.failing(card, "/tmp/runs/current/scorecard.json")
            self.assertLessEqual(len(text.splitlines()), 26)
            self.assertTrue(all(len(line) <= 280 for line in text.splitlines()[:-1]))
            self.assertIn("invalid level", text)
            self.assertIn("... full diagnostics in /tmp/runs/current/scorecard.json", text)
            text = scorecard.failing({"cells": cells[40:]}, "/tmp/runs/current/scorecard.json")
            self.assertIn("UNKNOWN", text)
            self.assertIn("missing field", text)
            self.assertIn("full diagnostics", text)
        self.assertEqual(json.dumps(card, sort_keys=True), before)

    def test_trc_missing_fields(self):
        self.fixture()
        for row in self.ctx.objects[0].sidecar["params"].values():
            row["cue"] = "fixture observation"
        inputs = self.ctx.ws.config["inputs"]
        for item in ("TRC-01", "TRC-02"):
            with self.subTest(item=item):
                self.ctx.ws.config["inputs"] = inputs
                self.verdict(item, lambda: task.trace_check(self.ctx, self.data, item), "pass")
                self.ctx.ws.config["inputs"] = {}
                rows = guarded(item, "revision", "model", lambda: task.trace_check(self.ctx, self.data, item))
                self.assertEqual(rows[0]["verdict"], "unknown")
                self.assertEqual(rows[0]["reason"], "missing manifest")
        del self.data["hint_review"]["actor"]
        rows = guarded("TRC-03", "revision", "model", lambda: task.trace_check(self.ctx, self.data, "TRC-03"))
        self.assertEqual(rows[0]["verdict"], "unknown")
        self.assertEqual(rows[0]["reason"], "TRC-03: missing field actor")

    def test_trc(self):
        self.fixture()
        for row in self.ctx.objects[0].sidecar["params"].values():
            row["cue"] = "fixture observation"
        for item in ("TRC-01", "TRC-02", "TRC-03"):
            fn = lambda: task.trace_check(self.ctx, self.data, item)
            self.verdict(item, fn, "pass")
            original = copy.deepcopy(self.data)
            if item == "TRC-03": self.data["hint_review"]["actor"] = "other"
            else:
                changed = copy.deepcopy(self.raw_plan)
                if item == "TRC-01": changed["steps"][0]["keyframes"][0]["t_s"] = 9
                else: changed["steps"][0]["evidence"]["done_when"]["level"] = "truth"
                store = ProjectStore(self.data["plan"]["store"])
                self.data["plan"]["plan_id"] = store.put_bytes(canonical_plan(changed))
                self.trial_plan_id = self.data["plan"]["plan_id"]
                self.save_trial()
            self.verdict(item, fn, "fail")
            if item == "TRC-01":
                self.assertIn("does not resolve to the input video index", fn()[0]["reason"])
            del self.data["plan"]
            self.verdict(item, fn, "unknown")
            self.data = original
            self.trial_plan_id = original["plan"]["plan_id"]
            self.save_trial()


if __name__ == "__main__":
    unittest.main()
