"""S3: deterministic seals, portable cold loading and incremental Git history."""
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ars.front.cli.main import _validate_sealed_scene
from ars.base.project.store import PackReader, ProjectStore, unpack, verify
from ars.base.project.bundle import canonical, evidence_identity, pack_recon, seal, sha, unpack_recon
from ars.base.project.sealed_scene import read_scene_manifest
from ars.world.robots.manager import RobotManager
from ars.base.project.scene_repo import SceneRepo, SceneRepoError, _run


class SceneBundleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="scene-bundle-", dir=os.environ["ARS_TEST_TMP"]))
        temporary = patch.object(tempfile, "tempdir", str(self.root))
        temporary.start()
        self.addCleanup(temporary.stop)
        self.repo = self.root / "repo"
        self.external = self.root / "external"
        self.repo.mkdir()
        self.external.mkdir()
        obj = self.make_pack(self.repo, "box", robot=False)
        robot = self.make_pack(self.repo, "arm", robot=True)
        scene = {"schema_version": 1, "bodies": [], "solver": "mujoco", "objects": [obj], "robots": [robot]}
        (self.repo / "scene.json").write_bytes(canonical(scene))
        (self.repo / ".gitignore").write_bytes(b".agent/\r\n")
        _run(self.repo, "init", "-q")
        self.scene_repo = SceneRepo.open(self.repo / "scene.json")
        self.scene_repo.commit("initial", {})
        # A CRLF checkout policy must not change manifest or Git object bytes.
        _run(self.repo, "config", "core.autocrlf", "true")
        self.commit = self.scene_repo.head()
        inputs = self.scene_repo.prepare_agent_dir()
        (inputs / "request.txt").write_bytes(b"build this\r\n")
        self.run = self.root / "run"
        (self.run / "agent" / "session-001").mkdir(parents=True)
        (self.run / "agent" / "session-001" / "events.jsonl").write_bytes(b'{"event":"started"}\n')
        (self.run / "agent" / "blobs").mkdir()
        blob = b"reference image"
        (self.run / "agent" / "blobs" / sha(blob)).write_bytes(blob)
        self.recon = self.root / "scene.arsrecon"
        pack_recon(self.repo, self.recon, run_dirs=[self.run])
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])

    def test_pack_recon_reports_each_phase(self):
        import contextlib, io
        (self.run / "agent" / "session-001" / "events.jsonl").write_bytes(b'{"event":"more"}' + bytes([10]))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            pack_recon(self.repo, self.recon, run_dirs=[self.run])
        phases = [line.split(": ")[1] for line in err.getvalue().splitlines() if line.startswith("pack_recon: ")]
        self.assertEqual(phases[:3], ["open pack", "git bundle", "git blob ids"])
        self.assertTrue(phases[-2].startswith("save ") and phases[-1] == "pack into scene.arsrecon", phases)
        with PackReader(self.recon) as reader:
            self.assertEqual(len(reader.saves()), 2)

    def test_pack_recon_with_a_folder_named_like_head(self):
        # An object folder "head" is "HEAD" on a case-insensitive disk; git then calls HEAD both revision and file.
        (self.repo / "HEAD").mkdir()
        (self.repo / "HEAD" / "note.txt").write_bytes(b"x")
        (self.run / "agent" / "session-001" / "events.jsonl").write_bytes(b'{"event":"more"}' + bytes([10]))
        pack_recon(self.repo, self.recon, run_dirs=[self.run])
        with PackReader(self.recon) as reader:
            self.assertEqual(len(reader.saves()), 2)

    def test_seal_package_closure(self):
        scene = self.scene_repo.scene()
        robot = scene["robots"][0]
        self.make_pack(self.external, "arm", robot=True)
        def revision():
            (self.repo / "scene.json").write_bytes(canonical(scene))
            self.scene_repo.commit("Change robot reference", {})
            pack_recon(self.repo, self.recon)
            return self.scene_repo.head()
        robot.update(pack=str(self.external / "packs/arm/manifest.json"), source_root=str(self.external))
        with self.assertRaisesRegex(ValueError, "external path.*manifest.json"):
            seal(self.recon, revision(), validate=_validate_sealed_scene, robot_manager=RobotManager)
        robot.update(pack="packs/arm/manifest.json", source_root=".")
        self.assertTrue(Path(seal(self.recon, revision(), validate=_validate_sealed_scene, robot_manager=RobotManager)["scene"]).is_file())
        with patch.dict(os.environ, ARS_CATALOGUE_ROOT=str(self.external)):
            robot.update(pack="${ARS_CATALOGUE_ROOT}/packs/arm/manifest.json", source_root="${ARS_CATALOGUE_ROOT}")
            commit = revision()
            moved = self.root / "moved"
            self.external.rename(moved)
            os.environ["ARS_CATALOGUE_ROOT"] = str(moved)
            self.assertTrue(Path(seal(self.recon, commit, validate=_validate_sealed_scene, robot_manager=RobotManager)["scene"]).is_file())

    def test_model_entry_controls_pack_validation(self):
        # Seal re-copies a dependency closure and checks only what its entry loads; archival files stay unchecked.
        from ars.base.contracts.scene.repo import package_errors
        closure = self.repo / "dependencies" / ("b" * 64)
        closure.mkdir(parents=True)
        robot = self.make_pack(closure, "arm", robot=True)
        robot.update(pack=f"dependencies/{'b' * 64}/{robot['pack']}", source_root=f"dependencies/{'b' * 64}")
        archive = closure / "arm/upstream.urdf"
        archive.write_text('<robot><mesh filename="package://absent/old.stl"/></robot>')
        (archive.parent / "expansion.json").write_bytes(canonical({"Z:/generator/config.yaml": "digest"}))
        (archive.parent / "mesh.obj").write_text("mtllib unused.mtl")
        entry = closure / "arm/model.xml"
        entry.write_text('<mujoco><include file="piece.xml"/><asset><mesh file="mesh.obj"/></asset></mujoco>')
        (entry.parent / "piece.xml").write_text('<mujoco><mesh file="active.stl"/></mujoco>')
        errors = package_errors(self.repo, {"robots": [robot]}, [p.relative_to(self.repo) for p in archive.parent.iterdir()])
        self.assertEqual(len(errors), 1)
        self.assertIn("missing path active.stl", errors[0])

    def test_unshipped_material_lines_are_dropped_only_at_line_starts(self):
        # open_scene rebuilds referenced catalogue meshes with this transform, so it is find-based, not a (?m)^ regex.
        from ars.base.project.mesh_files import mjcf_mesh_bytes
        mesh = self.external / "mesh.obj"
        raw = b"mtllib gone.mtl\r\nv 0 0 0\nusemtl a\n xusemtl b\nusemtlx c\nf mtllib d\nusemtl\nusemtl  e"
        self.assertEqual(mjcf_mesh_bytes(mesh, raw), b"v 0 0 0\n xusemtl b\nusemtlx c\nf mtllib d\nusemtl\n")
        (self.external / "gone.mtl").write_text("")
        self.assertEqual(mjcf_mesh_bytes(mesh, raw), raw)  # a shipped MTL keeps every line

    def test_model_directory_in_scene_is_checked_like_seal(self):
        # An object model directory next to scene.json stays in the sealed payload, file by file (the lathe case:
        # an agent note under lathe/ pinned a script by its absolute path). The working tree check must agree.
        from ars.base.contracts.scene.repo import package_errors
        note = self.repo / "box/mechanism_source.json"
        script = self.external / "checks/mechanisms/lathe_behavior.py"
        note.write_bytes(canonical({"artifact": {"path": str(script), "sha256": "0" * 64}}))
        _run(self.repo, "add", "-A")
        _run(self.repo, "commit", "-q", "-m", "note outside the scene tools",  # bypasses SceneRepo.commit
             env=self.scene_repo._author_env())
        files = _run(self.repo, "ls-files").splitlines()
        errors = package_errors(self.repo, self.scene_repo.scene(), files)
        self.assertEqual(errors, [f"{Path('box/mechanism_source.json')}: external path {script}"])
        pack_recon(self.repo, self.recon)
        with self.assertRaises(ValueError) as refused:
            seal(self.recon, self.scene_repo.head(), validate=_validate_sealed_scene, robot_manager=RobotManager)
        self.assertIn(errors[0], str(refused.exception))

    def test_commit_refuses_what_seal_refuses(self):
        script = self.external / "checks/mechanisms/lathe_behavior.py"
        script.parent.mkdir(parents=True)
        script.write_text("API_VERSION = 1\n\ndef step(ctx):\n    pass\n", encoding="utf-8")
        sidecar = self.repo / "box/behavior.json"
        sidecar.write_bytes(canonical({"schema": "ars.object-behavior.v1",
                                       "script": {"path": str(script), "sha256": sha(script.read_bytes())}}))
        with self.assertRaises(SceneRepoError) as refused:
            self.scene_repo.commit("Add behaviour", {})
        message = str(refused.exception)
        self.assertIn(f"{Path('box/behavior.json')}: external path {script}", message)
        self.assertIn("Move each file named above into the scene directory", message)
        self.assertEqual(self.scene_repo.head(), self.commit)
        self.assertEqual(_run(self.repo, "diff", "--cached", "--name-only"), "")  # unstaged, kept for fixing
        self.assertTrue(sidecar.is_file())
        # The fix the message asks for commits, and the revision, now running the behaviour, still seals.
        (self.repo / "behaviors").mkdir()
        shutil.copyfile(script, self.repo / "behaviors/lathe_behavior.py")
        sidecar.write_bytes(canonical({"schema": "ars.object-behavior.v1",
                                       "script": {"path": "../behaviors/lathe_behavior.py"}}))
        scene = self.scene_repo.scene()
        (self.repo / "scene.json").write_bytes(canonical({**scene, "behavior": "box/behavior.json"}))
        self.assertIsNotNone(self.scene_repo.commit("Add behaviour", {}))
        pack_recon(self.repo, self.recon)
        self.assertTrue(Path(seal(self.recon, self.scene_repo.head(), validate=_validate_sealed_scene, robot_manager=RobotManager)["scene"]).is_file())

    def test_behavior_script_is_a_scene_reference(self):
        from ars.base.contracts.scene.repo import reference_errors
        agent = self.scene_repo.prepare_agent_dir()
        (agent / "drive.py").write_text("API_VERSION = 1\n", encoding="utf-8")
        (self.repo / "behavior.json").write_bytes(canonical({"script": {"path": ".agent/drive.py"}}))
        errors = reference_errors(self.repo, {"behavior": "behavior.json"})
        self.assertEqual(len(errors), 1)
        self.assertIn("behavior.json: script.path '.agent/drive.py' is inside the scene repository", errors[0])
        (self.repo / "behavior.json").write_bytes(canonical({"script": {"path": str(self.external / "drive.py")}}))
        (self.external / "drive.py").write_text("API_VERSION = 1\n", encoding="utf-8")
        self.assertIn("outside the scene repository", reference_errors(self.repo, {"behavior": "behavior.json"})[0])
        self.assertIn("'missing.json' does not exist", reference_errors(self.repo, {"behavior": "missing.json"})[0])

    def test_provenance_keeps_history_but_checks_load_paths(self):
        from ars.base.contracts.scene.repo import package_errors
        provenance = dict(schema="ars.robot-provenance.v1", upstream={"Z:/build/sources.yaml": "digest"},
                          references=[dict(path="missing", files={})])
        (self.repo / "provenance.json").write_bytes(canonical(provenance))
        self.assertEqual(package_errors(self.repo, {}, ["provenance.json"]), ["provenance.json: missing path missing"])

    def test_frame_index_resolves_only_frames_in_package(self):
        from ars.base.contracts.scene.repo import package_errors
        folder = self.repo / "evidence/final"
        folder.mkdir(parents=True)
        (folder / "index.json").write_bytes(canonical(dict(schema="scene-recon.video.v1",
            video=dict(file="videos/source.mp4"), frames=[dict(file="frame.png")])))
        errors = package_errors(self.repo, {}, ["evidence/final/index.json"])
        self.assertEqual(len(errors), 1)
        self.assertIn("missing path frame.png", errors[0])

    def test_replay_cameras_copy_keeps_frame_files_not_source_videos(self):
        from ars.base.contracts.scene.repo import package_errors
        copy = self.repo / "evidence/final/replay-inputs/cameras.json"
        copy.parent.mkdir(parents=True)
        (copy.parent / "frame.png").write_bytes(b"png")
        copy.write_bytes(canonical(dict(frames=[
            dict(frame_id=0, file="frame.png", camera="17225336", video="videos/17225336.mp4"),
            dict(frame_id=1, file="gone.png", camera="17225336", video="videos/17225336.mp4")])))
        errors = package_errors(self.repo, {}, ["evidence/final/replay-inputs/cameras.json"])
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("missing path gone.png", errors[0])

    def test_replaced_dependency_is_absent_from_seal(self):
        stale = self.repo / "dependencies" / ("a" * 64) / "old.xml"
        stale.parent.mkdir(parents=True)
        stale.write_text('<mujoco><include file="missing.xml"/></mujoco>')
        self.scene_repo.commit("Replace source", {})
        pack_recon(self.repo, self.recon)
        output = seal(self.recon, self.scene_repo.head(), validate=_validate_sealed_scene, robot_manager=RobotManager)
        self.assertNotIn(stale.relative_to(self.repo).as_posix(), read_scene_manifest(output["scene"])["files"])

    def test_uncited_evidence_copy_is_absent_from_seal(self):
        # lathe-tree-high: rewriting an evidence field left the old evidence/files/<hash>/ copy tracked. Such a stale
        # copy (here a frame index without its video key) is no part of the scene and must not break the package scan.
        from ars.base.contracts.scene.repo import package_errors
        stale, cited = (f"evidence/files/{c * 16}" for c in "ab")
        (self.repo / stale).mkdir(parents=True)
        (self.repo / stale / "index.json").write_bytes(canonical(dict(schema="scene-recon.video.v1",
                                                                      frames=[dict(file="frame.png")])))
        (self.repo / cited).mkdir()
        (self.repo / cited / "cameras.json").write_bytes(canonical({"cameras": []}))
        (self.repo / "evidence/video.json").write_bytes(canonical(dict(cameras=dict(path=f"{cited}/cameras.json"))))
        self.scene_repo.commit("Evidence with a stale copy", {})
        files = _run(self.repo, "ls-files").splitlines()
        self.assertIn(f"{stale}/index.json", files)
        self.assertEqual(package_errors(self.repo, self.scene_repo.scene(), files), [])
        (self.repo / cited / "cameras.json").write_bytes(canonical({"frames": [{"video": "videos/ego.mp4"}]}))
        self.assertIn("missing path videos/ego.mp4", "".join(package_errors(self.repo, self.scene_repo.scene(), files)))
        (self.repo / cited / "cameras.json").write_bytes(canonical({"cameras": []}))
        pack_recon(self.repo, self.recon)
        manifest = read_scene_manifest(seal(self.recon, self.scene_repo.head(), validate=_validate_sealed_scene, robot_manager=RobotManager)["scene"])
        self.assertIn(f"{cited}/cameras.json", manifest["files"])
        self.assertNotIn(f"{stale}/index.json", manifest["files"])

    def test_seal_restores_referenced_video_cache_and_frames(self):
        frames = self.repo / ".recon/video/sample"
        frames.mkdir(parents=True)
        image = b"frame"
        (frames / "still.png").write_bytes(image)
        (frames / "unused.png").write_bytes(b"unused")
        index = canonical(dict(schema="scene-recon.video.v1", video=dict(file="videos/demo.mp4"),
                               frames=[dict(file="still.png", sha256=sha(image))]))
        (frames / "index.json").write_bytes(index)
        (self.repo / ".gitignore").write_text(".agent/\n.recon/\n")
        (self.repo / "evidence").mkdir()
        path = ".recon/video/sample/index.json"
        (self.repo / "evidence/video.json").write_bytes(canonical(dict(indexes=[dict(path=path, sha256=sha(index))])))
        self.scene_repo.commit("Reference extracted frames", {})
        pack_recon(self.repo, self.recon)
        artifact = seal(self.recon, self.scene_repo.head(), validate=_validate_sealed_scene, robot_manager=RobotManager)
        files = read_scene_manifest(artifact["scene"])["files"]
        self.assertEqual(files[path], sha(index))
        self.assertEqual(files[".recon/video/sample/still.png"], sha(image))
        self.assertNotIn(".recon/video/sample/unused.png", files)

    def test_seal_resolves_frames_any_evidence_file_names(self):
        """An evidence file the agent wrote (evidence/files/<id>/, cited from evidence/video.json) names a frame of an
        extraction video.json does not cite: one by `file` without a digest, one by frame_id (the evidence/video.json
        frames row)."""
        def extract(key, frames):
            folder = self.repo / ".recon/video" / key
            folder.mkdir(parents=True, exist_ok=True)
            for name, data in frames.items():
                (folder / name).write_bytes(data)
            index = canonical(dict(schema="scene-recon.video.v1", video=dict(file="videos/demo.mp4"), frames=[
                dict(frame=int(name[6:12]), file=name, sha256=sha(data)) for name, data in frames.items()]))
            (folder / "index.json").write_bytes(index)
            return index
        cited = extract("cited", {"frame_000010.jpg": b"ten"})
        extract("other", {"frame_000120.jpg": b"one twenty", "frame_000270.jpg": b"two seventy",
                          "frame_000300.jpg": b"unused"})
        (self.repo / ".gitignore").write_text(".agent/\n.recon/\n")
        folder = self.repo / "evidence/files/c622a0ff36f7f5a1"
        folder.mkdir(parents=True)
        matched = canonical(dict(matches=[dict(file=".recon/video/other/frame_000270.jpg", uv=[1, 2]),
                                          dict(frame_id=120, uv=[3, 4])]))
        (folder / "matched2.json").write_bytes(matched)

        def video(**extra):
            (self.repo / "evidence/video.json").write_bytes(canonical(dict(
                indexes=[dict(path=".recon/video/cited/index.json", sha256=sha(cited))],
                frames=[dict(frame=10, sha256=sha(b"ten")), dict(frame=120, sha256=sha(b"one twenty"))],
                camera_evidence=dict(path="evidence/files/c622a0ff36f7f5a1/matched2.json", sha256=sha(matched)),
                **extra)))
            self.scene_repo.commit("Frame evidence", {})
            pack_recon(self.repo, self.recon)
            return lambda: seal(self.recon, self.scene_repo.head(), validate=_validate_sealed_scene,
                                robot_manager=RobotManager)

        files = read_scene_manifest(video()()["scene"])["files"]
        self.assertEqual(files[".recon/video/other/frame_000270.jpg"], sha(b"two seventy"))
        self.assertEqual(files[".recon/video/other/frame_000120.jpg"], sha(b"one twenty"))
        self.assertEqual(files[".recon/video/cited/frame_000010.jpg"], sha(b"ten"))
        self.assertIn(".recon/video/other/index.json", files)
        self.assertNotIn(".recon/video/other/frame_000300.jpg", files)
        # A file no extraction index lists, and bytes that differ from the index, are refused before validation.
        (self.repo / ".recon/video/other/extra.jpg").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "extra.jpg.*no extraction index"):
            video(stills=[dict(path=".recon/video/other/extra.jpg")])()
        (self.repo / ".recon/video/other/frame_000270.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch: .recon/video/other/frame_000270.jpg"):
            video(note="tampered")()

    def test_work_cleanup_on_failure(self):
        with patch.object(ProjectStore, "save", side_effect=RuntimeError("pack failed")):
            with self.assertRaisesRegex(RuntimeError, "pack failed"):
                pack_recon(self.repo, self.recon)
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])
        with patch.object(ProjectStore, "materialize", side_effect=RuntimeError("unpack failed")):
            with self.assertRaisesRegex(RuntimeError, "unpack failed"):
                unpack_recon(self.recon, self.root / "failed")
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])
        with patch("ars.front.cli.main._validate_sealed_scene", side_effect=RuntimeError("validation failed")) as validate:
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                seal(self.recon, self.commit, validate=validate, robot_manager=RobotManager)
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])

    def make_pack(self, root, name, *, robot):
        model = root / name
        model.mkdir()
        joint = '<joint name="hinge" type="hinge" range="-1 1" axis="0 0 1"/>' if robot else '<freejoint name="free"/>'
        extra = '<actuator><position name="drive" joint="hinge" kp="10"/></actuator><keyframe><key name="home" qpos="0" ctrl="0"/></keyframe>' if robot else ''
        height = 0.3 if robot else 0.1
        xml = f'<mujoco model="{name}"><compiler angle="radian"/><worldbody><body name="{name}" pos="0 0 {height}">{joint}<geom name="shape" type="box" size="0.1 0.1 0.1" density="500" rgba="0.5 0.5 0.5 1"/></body></worldbody>{extra}</mujoco>\r\n'
        (model / "model.xml").write_bytes(xml.encode())
        pack = root / "packs" / name
        pack.mkdir(parents=True)
        semantics = canonical({"home": "home"} if robot else {})
        (pack / "semantics.json").write_bytes(semantics)
        raw = canonical(dict(schema_version=2, id=name, source="fixture", entry=f"{name}/model.xml",
                             semantics="semantics.json", semantics_sha256=sha(semantics)))
        (pack / "manifest.json").write_bytes(raw)
        return dict(name=name, pack=(pack / "manifest.json").relative_to(root).as_posix(), **({} if robot else dict(pack_sha256=sha(raw))), source_root=".",
                    position=[1, 0, 0] if robot else [0, 0, 0], quaternion=[0, 0, 0, 1])

    def sealed(self, name="scene.arsscene"):
        result = seal(self.recon, self.commit, out=self.root / name, validate=_validate_sealed_scene, robot_manager=RobotManager)
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])
        return result

    def plan_fixture(self):
        from ars.base.project.plan import save_plan
        store = ProjectStore(unpack(self.recon, self.root / "plan-store"))
        media = {store.put_bytes(data): data for data in (b"video", b"frame", b"sim shot")}
        video, frame, shot = media
        raw = {"schema": "ars.recon-plan.v1", "task": "open", "video": {"sha256": video, "fps": 30},
               "steps": [{"id": "s1", "text": "拉开", "keyframes": [{"t_s": 1.0, "frame": 30,
                          "sha256": frame, "camera": "kf-30"}],
                          "sim_shots": [{"sha256": shot, "camera": "kf-30", "state": "trial:s1:end"}],
                          "done_when": {"kind": "hold_for", "seconds": 1, "of": [
                              {"kind": "object_joint", "subject": "box/slide", "lower": 0.2, "upper": 0.4}]},
                          "key_poses": [{"robot": "arm", "tcp_obj": [0, 0, 0, 0, 0, 0, 1], "gripper": 0,
                                         "frame": "box/link", "from_trial": "run-1"}],
                          "evidence": {"done_when": "inferred:kf-30"}, "student_hint": "继续拉"}],
               "review": {"flags": ["check hint wording"]}}
        identity = save_plan(store, raw)
        return store, raw, identity, media

    def test_sealed_trial_rechecks_every_recorded_step(self):
        from ars.app.evaluation.recorded_trial import verify as verify_trial
        from ars.base.project.plan import save_plan
        from ars.base.records.samples import write_samples
        from ars.app.evaluation.recorded_trial import verify_sealed
        store, plan, identity, _ = self.plan_fixture()
        goal = dict(kind="hold_for", seconds=0.02,
                    of=[dict(kind="body_axis", subject="box", index=2, lower=0.2)])
        task = dict(goal=goal, budgets={}, plan_id=identity, scene_sha256=sha((self.repo/"scene.json").read_bytes()))
        samples = [dict(step=i, time_s=i/100, generation=1, worker_session_id="recording", usage={},
                        body_names=["box"], body_q=[[0, 0, z, 0, 0, 0, 1]]) for i, z in enumerate((0, .3, .3, .3))]
        path = self.root/"episode-1-samples.npz"
        write_samples(path, samples)
        coord = dict(step=3, generation=1, worker_session_id="recording")
        outcome = dict(state="succeeded", coord=coord, usage={"sim_steps":3}, samples_sha256=sha(path.read_bytes()), agent_budgets=True)
        config = self.scene_repo.scene()
        config["objects"][0]["position"] = [0, 0, 0.234]
        definition = json.dumps(config, sort_keys=True, allow_nan=False).encode()
        (self.root/"revision-0000.json").write_bytes(definition)
        outcome["recording"] = dict(config_sha256=sha(definition))
        (self.root/"episode-1-scene.json").write_bytes(canonical(dict(commit=self.commit, dirty=False, definition="revision-0000.json", **outcome["recording"])))
        opath = self.root/"episode-1-outcome.json"
        opath.write_bytes(canonical(outcome))
        (self.root/"episode-1-task.json").write_bytes(canonical(task))
        plan["trial_binding"] = dict(plan_id=identity, outcome_sha256=sha(canonical(outcome)), task_sha256=sha(canonical(task)))
        final = save_plan(store, plan)
        recorded = path.read_bytes()
        path.write_bytes(recorded + b"x")
        with self.assertRaisesRegex(ValueError, "trial evidence hash mismatch: samples.npz"):
            seal(store.path, self.commit, plan=final, robot_manager=RobotManager, trial_outcome=opath,
                 validate_trial=verify_trial, validate=_validate_sealed_scene)
        path.write_bytes(recorded)
        result = seal(store.path, self.commit, plan=final, robot_manager=RobotManager, trial_outcome=opath,
                      validate_trial=verify_trial, validate=_validate_sealed_scene)
        from ars.base.project.bundle import open_scene
        frozen = json.loads(open_scene(result["scene"], dest=self.root/"frozen").read_bytes())
        self.assertEqual(frozen["objects"][0]["position"], [0, 0, 0.234])
        directory = self.root/"review"
        directory.mkdir()
        receipt = verify_sealed(result["scene"], task, directory)
        self.assertEqual(receipt["verdict"]["coord"], coord)
        write_samples(directory/"samples.npz", [samples[0], samples[1], samples[3]])
        with self.assertRaisesRegex(ValueError, "one observation per control step"):
            verify_trial(directory)

    def test_plan_roundtrip_stable_id(self):
        from ars.base.project.store import pack
        from ars.base.project.plan import plan_id, read_plan, save_plan
        store, raw, identity, media = self.plan_fixture()
        self.assertEqual(identity, plan_id(dict(reversed(list(raw.items())))))
        first = store.head()
        changed = json.loads(canonical(raw))
        changed["steps"][0]["text"] = "再拉开"
        newer = save_plan(store, changed)
        self.assertNotEqual(identity, newer)
        self.assertEqual(store.saves()[-1]["parent"], first)
        packed = self.root / "plans.arsrecon"
        pack(store.path, packed)
        restored = ProjectStore(unpack(packed, self.root / "restored-plans"))
        self.assertEqual(read_plan(restored, identity), raw)
        self.assertEqual(read_plan(restored, newer), changed)
        self.assertEqual(plan_id(read_plan(restored, identity)), identity)
        self.assertEqual({key: restored.read_object(key) for key in media}, media)

    def test_plan_seal_preserves_scene_id(self):
        from ars.base.project.sealed_scene import read_scene_plan_id
        from ars.base.project.plan import save_plan
        store, raw, identity, _ = self.plan_fixture()
        plain = seal(store.path, self.commit, validate=_validate_sealed_scene, robot_manager=RobotManager)
        path = self.root / "plan.json"
        raw["steps"][0]["evidence"]["feasibility"] = dict(path=str(self.external / "measurement.json"), sha256=sha(b"report"))
        identity = save_plan(store, raw)
        path.write_text(json.dumps(raw), encoding="utf-8")
        planned = seal(store.path, self.commit, plan=path, validate=_validate_sealed_scene, robot_manager=RobotManager)
        by_id = seal(store.path, self.commit, plan=identity, validate=_validate_sealed_scene, robot_manager=RobotManager)
        self.assertEqual(plain["scene_file_id"], planned["scene_file_id"])
        self.assertEqual(planned["scene"], by_id["scene"])
        self.assertNotEqual(plain["scene"], planned["scene"])
        self.assertEqual(read_scene_plan_id(planned["scene"]), identity)
        self.assertIsNone(read_scene_plan_id(plain["scene"]))

    @patch("ars.base.project.store.CHUNK_BYTES", 8)
    def test_unpack_restores_plan_objects(self):
        from ars.base.project.plan import read_plan, read_plan_object
        store, raw, identity, media = self.plan_fixture()
        sealed = seal(store.path, self.commit, plan=identity, validate=_validate_sealed_scene, robot_manager=RobotManager)
        restored = ProjectStore(unpack(sealed["scene"], self.root / "restored-scene"))
        self.assertEqual(read_plan(restored, identity), raw)
        self.assertEqual({key: read_plan_object(restored, key) for key in media}, media)
        snapshot = restored.materialize(restored.head(), self.root / "sealed-snapshot")
        self.assertEqual(json.loads((snapshot / "plan/plan.json").read_bytes()), raw)
        self.assertEqual(json.loads((snapshot / "identity/plan.json").read_bytes()), {"plan_id": identity})
        self.assertTrue(verify(sealed["scene"])["ok"])

    def test_plan_carries_video_copy_and_source_sha(self):
        import io
        import av
        import numpy as np
        from ars.base.project.store import pack
        from ars.base.project.plan import VIDEO_INFO, read_plan, save_plan
        store, raw, _, _ = self.plan_fixture()  # its b"video" is not a video and is carried as it is
        buffer, noise = io.BytesIO(), np.random.default_rng(0)
        with av.open(buffer, "w", format="mp4") as sink:
            stream = sink.add_stream("libx264", rate=10)
            stream.width, stream.height, stream.pix_fmt, stream.options = 128, 96, "yuv420p", {"crf": "0"}
            for _ in range(10):
                image = noise.integers(0, 256, (96, 128, 3), dtype=np.uint8)
                sink.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
            sink.mux(stream.encode())
        source = buffer.getvalue()
        raw = json.loads(canonical(raw))
        raw["video"]["sha256"] = store.put_bytes(source)
        from ars.base.project.plan import plan_id
        raw['steps'][0]['sim_shots'].append(dict(raw['steps'][0]['sim_shots'][0], sha256=store.put_bytes(b'second')))
        with patch("ars.base.project.media.emit_progress") as encoding:
            identity = save_plan(store, raw)
        self.assertEqual(identity, plan_id(raw))
        self.assertEqual(encoding.call_args.args[:3], ('plan/video-encode', 10, 10))
        changed = json.loads(canonical(raw))
        changed["task"] = "open the box"
        with patch("ars.base.project.media.video_copy", side_effect=AssertionError("encoded twice")):
            newer = save_plan(store, changed)  # reuses the copy of the earlier version
        info = json.loads(b"".join(store.read_object(chunk) for chunk in
                                   store.manifest(store.head())["entries"][f"plans/{newer}/{VIDEO_INFO}"]["chunks"]))
        self.assertEqual(info["source"]["sha256"], sha(source))
        for side in ("source", "copy"):
            self.assertEqual([info[side][key] for key in ("width", "height", "fps", "frames")], [128, 96, 10.0, 10])
        self.assertLess(info["copy"]["bytes"], len(source))
        self.assertEqual((info["copy"]["codec"], info["copy"]["crf"]), ("av1", 38))
        sealed = seal(store.path, self.commit, plan=newer, validate=_validate_sealed_scene, robot_manager=RobotManager)["scene"]
        with PackReader(sealed) as reader:
            entries = reader.manifest(reader.head())["entries"]
        self.assertIn("plan/objects/" + info["copy"]["sha256"], entries)
        self.assertNotIn("plan/objects/" + sha(source), entries)
        restored = ProjectStore(unpack(sealed, self.root / "restored-scene"))
        self.assertEqual(read_plan(restored, newer)["video"]["sha256"], sha(source))
        packed = self.root / "plans.arsrecon"
        pack(store.path, packed)
        with PackReader(packed) as reader:
            self.assertEqual(read_plan(ProjectStore(unpack(packed, self.root / "restored-plans")), identity), raw)
            with self.assertRaisesRegex(KeyError, "no object"):
                reader.read_object(sha(source))  # only saved objects are packed: the source stays outside

    def test_open_inflates_only_scene_files(self):
        # Open-time guard: opening a sealed scene reads the scene payload, never the plan media next to it.
        from ars.base.project.bundle import open_scene
        store, _, identity, _ = self.plan_fixture()
        sealed = seal(store.path, self.commit, plan=identity, validate=_validate_sealed_scene, robot_manager=RobotManager)["scene"]
        with PackReader(sealed) as reader:
            entries = reader.manifest(reader.head())["entries"]
        plan_chunks = {chunk for name, entry in entries.items() if name.startswith("plan/") for chunk in entry["chunks"]}
        read, original = [], PackReader.read_object
        def spy(reader, digest):
            read.append(digest)
            return original(reader, digest)
        with patch.object(PackReader, "read_object", spy):
            self.assertTrue(open_scene(sealed, dest=self.root / "opened").is_file())
        self.assertTrue(read)
        self.assertEqual(plan_chunks & set(read), set())

    def test_seal_embeds_catalogue_files(self):
        from ars.base.project.bundle import open_scene
        from ars.base.project.sealed_scene import read_scene_references
        scene = self.scene_repo.scene()
        self.make_pack(self.external, "arm", robot=True)
        with patch.dict(os.environ, ARS_CATALOGUE_ROOT=str(self.external)):
            scene["robots"][0].update(pack="${ARS_CATALOGUE_ROOT}/packs/arm/manifest.json",
                                      source_root="${ARS_CATALOGUE_ROOT}")
            (self.repo / "scene.json").write_bytes(canonical(scene))
            self.scene_repo.commit("Catalogue robot", {})
            pack_recon(self.repo, self.recon)
            result = seal(self.recon, self.scene_repo.head(), validate=_validate_sealed_scene, robot_manager=RobotManager)
            files = read_scene_manifest(result["scene"])["files"]
            self.assertEqual(read_scene_references(result["scene"]), {})
            (self.external / "arm/model.xml").unlink()
            opened = open_scene(result["scene"], dest=self.root / "opened")
            name = next(name for name in files if name.endswith("/arm/model.xml"))
            self.assertEqual(sha((opened.parent / name).read_bytes()), files[name])

    def test_a_sealed_scene_keeps_the_default_speed_it_was_sealed_with(self):
        from ars.base.project import bundle, loading
        scene = self.sealed()["scene"]
        environment = read_scene_manifest(scene)["environment"]
        self.assertEqual(environment.pop("default_speed_fraction"), loading.DEFAULT_SPEED_FRACTION)
        old = dict(read_scene_manifest(scene), environment=environment)  # sealed before the default was recorded

        def speed(name):
            return loading.load_project(bundle.open_scene(scene, dest=self.root / name))[0].model_robots[0].speed_fraction
        self.assertIsNone(speed("new"))
        with patch.object(bundle, "read_scene_manifest", return_value=old):
            self.assertEqual(speed("old"), .2)
        with patch.object(loading, "DEFAULT_SPEED_FRACTION", .5):  # a later change of the default
            self.assertEqual(speed("new"), .8)

    def test_static_robot_check_uses_embedded_source(self):
        from ars.base.project.bundle import open_scene
        from ars.world.robots.parts.checks import _model
        opened = open_scene(self.sealed()["scene"], dest=self.root / "opened")
        pack = json.loads(opened.read_bytes())["robots"][0]["pack"]
        model, _ = _model(opened.parent / pack)
        self.assertEqual(model.nu, 1)

    def test_recon_inputs_identical_to_commit_are_restored_from_git(self):
        record = bytes(range(256)) * 512
        (self.repo / "evidence").mkdir()
        (self.repo / "evidence/record.bin").write_bytes(record)
        self.scene_repo.commit("Commit the record", {})
        inputs = self.scene_repo.prepare_agent_dir()
        (inputs / "records").mkdir(exist_ok=True)
        (inputs / "records/record.bin").write_bytes(record)
        (self.run / "agent/blobs" / sha(record)).write_bytes(record)  # the recorder's snapshot of the committed file
        pack_recon(self.repo, self.recon, run_dirs=[self.run], session_blobs=True)
        with PackReader(self.recon) as reader:
            entries = reader.manifest(reader.head())["entries"]
            listed = json.loads(b"".join(reader.read_file(reader.head(), "git/inputs.json")))["files"]
        (sessions,) = {name.split("/")[0] for name in entries if name.startswith("sessions-")}
        snapshot = f"{sessions}/blobs/{sha(record)}"
        self.assertEqual(set(listed), {"inputs/records/record.bin", snapshot})
        self.assertNotIn("inputs/records/record.bin", entries)
        self.assertNotIn(snapshot, entries)
        self.assertIn("inputs/request.txt", entries)  # small files are kept
        self.assertIn(f"{sessions}/blobs/{sha(b'reference image')}", entries)
        pack_recon(self.repo, self.recon)  # a later pack carries the session directory and its references
        restored = unpack_recon(self.recon, self.root / "restored").parent
        self.assertEqual((restored / ".agent/records/record.bin").read_bytes(), record)
        self.assertEqual((restored / ".agent/request.txt").read_bytes(), b"build this\r\n")
        self.assertEqual((restored / ".recon" / snapshot).read_bytes(), record)

    def test_session_blobs_are_packed_only_when_asked(self):
        from ars.front.agent_terminal.session.session_log import SessionLog, export
        from ars.base.contracts.agent.log_codec import NOT_PACKAGED, records
        log = SessionLog(self.run, 2, self.fail)
        log.tool("ars_state", {}, 1, {"q": list(range(300))})
        log.close()
        (self.run / "episode-e1-replay.json").write_bytes(b"{}")
        image = f"blobs/{sha(b'reference image')}"

        def packed():
            with PackReader(self.recon) as reader:
                entries = reader.manifest(reader.head())["entries"]
                revision = reader.get_record(reader.manifest(reader.head())["records_added"][-1])["body"]
            return {name.split("/", 1)[1] for name in entries if name.startswith(("sessions-", "replays-"))}, revision

        self.assertEqual(pack_recon(self.repo, self.recon, run_dirs=[self.run])["session_blobs"], False)
        names, revision = packed()
        self.assertFalse([name for name in names if "blobs/" in name], names)
        self.assertIn("session-002/tools.jsonl", names)
        self.assertIn("agent/session-002/tools.jsonl", names)  # the replay directory copy
        self.assertEqual(revision["session_blobs"], False)
        restored = unpack_recon(self.recon, self.root / "restored").parent
        (sessions,) = (restored / ".recon").glob("sessions-*")
        (row,) = records(sessions / "session-002" / "tools.jsonl")
        self.assertEqual(row["result"]["q"]["missing"], NOT_PACKAGED)
        self.assertEqual(row["result"]["q"]["shape"], [300])
        index = export(sessions, self.root / "export")
        self.assertEqual([s["name"] for s in index["sessions"]], ["session-001", "session-002"])
        self.assertEqual(list((self.root / "export" / "blobs").iterdir()), [])

        pack_recon(self.repo, self.recon, run_dirs=[self.run], session_blobs=True)
        names, revision = packed()
        self.assertIn(image, names)
        self.assertIn("agent/" + image, names)
        self.assertEqual(revision["session_blobs"], True)
        restored = unpack_recon(self.recon, self.root / "with-blobs").parent
        (sessions,) = (restored / ".recon").glob("sessions-*")
        (row,) = records(sessions / "session-002" / "tools.jsonl")
        self.assertEqual(row["result"]["q"], list(range(300)))

    def test_two_robot_plan_requires_instance(self):
        from ars.base.project.plan import read_plan, save_plan
        scene_path = self.repo / "scene.json"
        scene = json.loads(scene_path.read_bytes())
        scene["robots"].append({**scene["robots"][0], "name": "support", "position": [-1, 0, 0]})
        scene_path.write_bytes(canonical(scene))
        self.scene_repo.commit("second robot", {})
        self.commit = self.scene_repo.head()
        pack_recon(self.repo, self.recon)
        store, raw, _, _ = self.plan_fixture()
        pose = raw["steps"][0]["key_poses"][0]
        del pose["robot"]
        missing = save_plan(store, raw)
        with self.assertRaisesRegex(ValueError, "key pose robot required"):
            seal(store.path, self.commit, plan=missing, validate=_validate_sealed_scene, robot_manager=RobotManager)
        pose["robot"] = "missing"
        with self.assertRaisesRegex(ValueError, "not a scene robot"):
            seal(store.path, self.commit, plan=save_plan(store, raw), validate=_validate_sealed_scene, robot_manager=RobotManager)
        pose["robot"] = "support"
        identity = save_plan(store, raw)
        sealed = seal(store.path, self.commit, plan=identity, validate=_validate_sealed_scene, robot_manager=RobotManager)
        with PackReader(sealed["scene"]) as reader:
            self.assertEqual(read_plan(reader, sealed["plan_id"]), raw)

    def test_one_robot_plan_fills_instance(self):
        from ars.base.project.plan import plan_id, read_plan, save_plan
        store, raw, _, _ = self.plan_fixture()
        del raw["steps"][0]["key_poses"][0]["robot"]
        identity = save_plan(store, raw)
        sealed = seal(store.path, self.commit, plan=identity, validate=_validate_sealed_scene, robot_manager=RobotManager)
        raw["steps"][0]["key_poses"][0]["robot"] = "arm"
        self.assertEqual(sealed["plan_id"], plan_id(raw))
        with PackReader(sealed["scene"]) as reader:
            self.assertEqual(read_plan(reader, sealed["plan_id"]), raw)
        self.assertNotIn("robot", read_plan(store, identity)["steps"][0]["key_poses"][0])

    def test_launch_snapshot_seal_matches_checkout(self):
        # The pipeline runs `python -m ars scene seal` from a launch source snapshot (no Git checkout around ars/).
        import importlib.util
        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location("ars_launch_runtime", root / "tools" / "launch" / "ars_runtime.py")
        runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        identity, snapshot, _ = runtime.sync_source(root, self.root / "launch")
        def cli(name):
            return subprocess.run([sys.executable, "-B", "-m", "ars", "scene", "seal", str(self.recon), "--commit", self.commit,
                                   "--out", str(self.root / name)], capture_output=True, text=True, cwd=self.root,
                                  env={**os.environ, "PYTHONPATH": str(snapshot)})
        refused = cli("refused.arsscene")  # no git.json: a snapshot of a dirty or unknown checkout
        self.assertIn("records no clean Git HEAD", refused.stdout + refused.stderr)
        head = _run(root, "rev-parse", "HEAD")
        runtime.record_git(snapshot, {"head": head, "dirty_paths": []})
        result = cli("launch.arsscene")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)["scene"], str(self.root / "launch.arsscene"))
        checkout = self.sealed("checkout.arsscene")
        manifest = read_scene_manifest(self.root / "launch.arsscene")
        self.assertEqual(manifest["links"], [{"kind": "ars-code", "id": head, "sha256": identity["tree_sha256"]}])
        self.assertEqual(manifest, read_scene_manifest(checkout["scene"]))

    def test_scene_reference_in_git_ignored_dir_is_refused_readably(self):
        # recon5 sawyer: a robot pack under .agent/ (git-ignored) loaded live for hours; seal then read the commit and
        # failed with FileNotFoundError. The commit refuses it, naming the field; a commit made around that guard
        # fails seal with the same readable reason.
        robot = self.make_pack(self.repo / ".agent", "arm2", robot=True) | {
            "pack": ".agent/packs/arm2/manifest.json", "source_root": ".agent", "position": [-1, 0, 0]}
        data = json.loads((self.repo / "scene.json").read_bytes())
        data["robots"].append(robot)
        (self.repo / "scene.json").write_bytes(canonical(data))
        with self.assertRaisesRegex(SceneRepoError, r"robots\[1\]\.pack '.*' is inside the scene repository .* but "
                                    r"git-ignored \(\d+ files?, e\.g\. \.agent/packs/arm2/manifest\.json\)"):
            self.scene_repo.commit("robot pack in .agent", {})
        self.assertEqual(self.scene_repo.head(), self.commit)
        _run(self.repo, "commit", "-q", "-am", "around the guard", env=self.scene_repo._author_env())
        bypass = self.scene_repo.head()
        pack_recon(self.repo, self.recon)
        with self.assertRaisesRegex(ValueError, r"robots\[1\]\.pack: missing path .*manifest.json"):
            seal(self.recon, bypass, out=self.root / "bypass.arsscene", validate=_validate_sealed_scene, robot_manager=RobotManager)
        # The external robot pack and the committed object pack of setUp are accepted by the same rule.
        from ars.base.contracts.scene.repo import reference_errors
        data["robots"].pop()
        self.assertEqual(reference_errors(self.repo, data), [])

    def test_same_commit_has_same_id(self):
        first = self.sealed("first.arsscene")
        (self.repo / "box" / "model.xml").write_bytes(b"uncommitted change")
        second = self.sealed("second.arsscene")
        self.assertEqual(first["scene_file_id"], second["scene_file_id"])
        self.assertEqual(first["scene_file_id"], sha(canonical(read_scene_manifest(first["scene"]))))
        self.assertFalse(Path(first["scene"]).stat().st_mode & stat.S_IWRITE)
        self.assertTrue(verify(first["scene"])["ok"])
        with PackReader(self.recon) as reader:
            records = [reader.get_record(rid) for save in reader.saves()
                       for rid in reader.manifest(save["id"])["records_added"]]
        sealed = [r["body"] for r in records if r["type"] == "sealed"]
        self.assertEqual(len(sealed), 2)
        self.assertEqual({r["scene_file_id"] for r in sealed}, {first["scene_file_id"]})
        self.assertTrue(all("time" in r for r in sealed))

    def test_process_log_stays_in_recon(self):
        (self.repo / "log.md").write_bytes(b"# Reconstruction log\n## Understanding\nwhat the source shows\n")
        (self.repo / "evidence" / "final").mkdir(parents=True)
        (self.repo / "evidence" / "final" / "final_render.json").write_bytes(b"{}")
        self.commit = self.scene_repo.commit("records", {})["commit"]
        pack_recon(self.repo, self.recon)
        result = self.sealed()
        files = read_scene_manifest(result["scene"])["files"]
        self.assertNotIn("log.md", files)
        self.assertIn("evidence/final/final_render.json", files)
        with PackReader(result["scene"]) as reader:
            entries = reader.manifest(reader.head())["entries"]
        self.assertFalse([name for name in entries if PurePosixPath(name).name == "log.md"], entries)
        restored = unpack_recon(self.recon, self.root / "restored").parent
        self.assertEqual((restored / "log.md").read_bytes()[:20], b"# Reconstruction log")

    def test_camera_and_contact_edits_keep_the_physical_identity(self):
        # Designated cameras render only and video contacts are understanding records: a trial stays valid across them.
        def identity(**options):
            return evidence_identity(self.scene_repo, self.scene_repo.head(), self.root / "identity", **options, robot_manager=RobotManager)
        before = identity()
        data = json.loads((self.repo / "scene.json").read_bytes())
        data["camera_rig"] = json.loads((Path(__file__).parents[1] / "fixtures/camera-rig.json").read_bytes())
        (self.repo / "scene.json").write_bytes(canonical(data))
        (self.repo / "evidence").mkdir()
        (self.repo / "evidence/video.json").write_bytes(canonical({"contacts": [{"id": "c1", "object": "box", "relation": "in_way"}]}))
        self.scene_repo.commit("cameras and contacts", {})
        self.assertEqual(identity(), before)
        self.assertNotEqual(identity(legacy=True), before)
        data["objects"][0]["position"] = [0, 0, 1]
        (self.repo / "scene.json").write_bytes(canonical(data))
        self.scene_repo.commit("physics", {})
        self.assertNotEqual(identity(), before)

    def test_deformation_evidence_keeps_the_physical_identity(self):
        # F10 (T9, H05): finalization wrote `deformation` sidecars after the successful trial and the seal found the
        # identity changed. Only the PHY-07 checker reads it; physics never does.
        def identity():
            return evidence_identity(self.scene_repo, self.scene_repo.head(), self.root / "identity", robot_manager=RobotManager)
        (self.repo / "evidence").mkdir(exist_ok=True)
        sidecar = self.repo / "evidence/box.json"
        sidecar.write_bytes(canonical({"object": "box", "parts": [{"geom": "g0", "role": "carcass"}]}))
        self.scene_repo.commit("sidecar", {})
        before = identity()
        sidecar.write_bytes(canonical({"object": "box", "parts": [{"geom": "g0", "role": "carcass"}],
                                       "deformation": {"visible": False, "level": "observed", "cue": "frame 12"},
                                       "limitations": ["back occluded"]}))
        self.scene_repo.commit("deformation evidence", {})
        self.assertEqual(identity(), before)
        sidecar.write_bytes(canonical({"object": "box", "parts": [{"geom": "g0", "role": "door"}],
                                       "deformation": {"visible": False, "level": "observed", "cue": "frame 12"}}))
        self.scene_repo.commit("parts", {})
        self.assertNotEqual(identity(), before)  # fields outside PROVENANCE still count (F10 lists them)

    def test_lighting_edits_keep_the_physical_identity(self):
        # Scene lighting and its environment map render only (base/contracts/render/README.md "场景灯光").
        def identity():
            return evidence_identity(self.scene_repo, self.scene_repo.head(), self.root / "identity", robot_manager=RobotManager)
        before = identity()
        data = json.loads((self.repo / "scene.json").read_bytes())
        (self.repo / "env").mkdir()
        (self.repo / "env/room.hdr").write_bytes(b"#?RADIANCE")
        data["lighting"] = {"environment": {"hdr": "env/room.hdr"}, "lights": [
            {"type": "directional", "direction": [0, 0, -1], "color": [1, 1, 1], "intensity_lux": 5}]}
        (self.repo / "scene.json").write_bytes(canonical(data))
        self.scene_repo.commit("lighting", {})
        self.assertEqual(identity(), before)
        (self.repo / "env/room.hdr").write_bytes(b"#?RADIANCE 2")
        self.scene_repo.commit("another environment map", {})
        self.assertEqual(identity(), before)

    def test_look_edits_keep_the_physical_identity(self):
        # Render-only look files and textures under evidence/look/tex/ never change the physical identity.
        def identity():
            return evidence_identity(self.scene_repo, self.scene_repo.head(), self.root / "identity", robot_manager=RobotManager)
        before = identity()
        tex = self.repo / "evidence/look/tex/wood.png"
        tex.parent.mkdir(parents=True, exist_ok=True)
        tex.write_bytes(b"\x89PNG\r\n\x1a\nwood")
        look_file = self.repo / "evidence/look/box.json"
        look = {"schema": "scene-recon.look.v2", "object": "box",
                "materials": {"wood": {"base_color": [0.4, 0.25, 0.15], "roughness": 0.5, "source": "frame 1",
                                       "base_color_texture": {"path": "evidence/look/tex/wood.png", "projection": "planar_xy", "size": [0.5, 0.5]}}},
                "assign": [{"geoms": "*", "material": "wood"}]}
        look_file.write_bytes(canonical(look))
        self.scene_repo.commit("add look and texture", {})
        self.assertEqual(identity(), before)
        tex.write_bytes(b"\x89PNG\r\n\x1a\nwood-v2")
        self.scene_repo.commit("update look texture", {})
        self.assertEqual(identity(), before)
        look_file.unlink()
        tex.unlink()
        self.scene_repo.commit("remove look", {})
        self.assertEqual(identity(), before)

        # Ground look and its textures under evidence/look/tex/ground/ are render-only and never change evidence_identity.
        ground_tex = self.repo / "evidence/look/tex/ground/tile.png"
        ground_tex.parent.mkdir(parents=True, exist_ok=True)
        ground_tex.write_bytes(b"\x89PNG\r\n\x1a\nground-1")
        ground_look = self.repo / "evidence/look/ground.json"
        ground_look.write_bytes(canonical({
            "schema": "scene-recon.look.v2", "object": "ground",
            "materials": {"floor": {"base_color": [0.7, 0.7, 0.7], "roughness": 0.6, "source": "frame 1",
                                    "base_color_texture": {"path": "evidence/look/tex/ground/tile.png",
                                                           "projection": "planar_xy", "size": [1.0, 1.0]}}},
            "assign": [{"geoms": "*", "material": "floor"}]}))
        self.scene_repo.commit("add ground look and texture", {})
        self.assertEqual(identity(), before)
        ground_tex.write_bytes(b"\x89PNG\r\n\x1a\nground-2")
        self.scene_repo.commit("update ground look texture", {})
        self.assertEqual(identity(), before)
        ground_look.unlink()
        ground_tex.unlink()
        self.scene_repo.commit("remove ground look", {})
        self.assertEqual(identity(), before)

        # A PNG referenced by an MJCF model (<hfield>) is physical; an unrelated look PNG with the same basename stays render-only.
        hfield = self.repo / "box/height.png"
        hfield.write_bytes(b"\x89PNG\r\n\x1a\nh1")
        box_xml = self.repo / "box/model.xml"
        xml_before = box_xml.read_text(encoding="utf-8")
        assert "<worldbody>" in xml_before
        box_xml.write_text(xml_before.replace("<worldbody>", '<asset><hfield name="hf" file="height.png" size="1 1 0.1 0.01"/></asset><worldbody>', 1), encoding="utf-8")
        look_same_name = {"schema": "scene-recon.look.v2", "object": "box",
                          "materials": {"m": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.5, "source": "frame 1",
                                              "base_color_texture": {"path": "evidence/look/tex/box/height.png", "projection": "planar_xy", "size": [0.5, 0.5]}}},
                          "assign": [{"geoms": "*", "material": "m"}]}
        other_png = self.repo / "evidence/look/tex/box/height.png"
        other_png.parent.mkdir(parents=True, exist_ok=True)
        other_png.write_bytes(b"\x89PNG\r\n\x1a\nlook-1")
        look_file.write_bytes(canonical(look_same_name))
        self.scene_repo.commit("add hfield and same-basename look texture", {})
        id_with_hfield = identity()
        self.assertNotEqual(id_with_hfield, before)
        other_png.write_bytes(b"\x89PNG\r\n\x1a\nlook-2")
        self.scene_repo.commit("edit look texture with same basename as hfield", {})
        self.assertEqual(identity(), id_with_hfield)
        hfield.write_bytes(b"\x89PNG\r\n\x1a\nh2")
        self.scene_repo.commit("edit physical hfield texture", {})
        self.assertNotEqual(identity(), id_with_hfield)

    def test_reseal_legacy_identity_matches_saved_digests(self):
        import types
        from ars.agent_workflows_verified.driver.seal import identity_matches
        fixture_root = self.root / "reseal-legacy"
        fixture_root.mkdir()
        def w(rel, data):
            path = fixture_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        xml = ('<mujoco model="box"><asset><hfield name="hf" file="height.png" size="1 1 0.1 0.01"/></asset>'
               '<worldbody><body name="box"><geom name="g" type="box" size="0.1 0.1 0.1"/></body></worldbody></mujoco>\n')
        w("box/model.xml", xml)
        w("box/height.png", b"\x89PNG\r\n\x1a\nhfield-bytes")
        sem = canonical({"schema_version": 2, "id": "box", "joints": {}, "actuators": {}, "end_effectors": {}, "frames": {}, "groups": {}})
        w("packs/box/semantics.json", sem)
        manifest = canonical({"schema_version": 2, "id": "box", "source": "local", "entry": "box/model.xml",
                              "semantics": "semantics.json", "semantics_sha256": sha(sem)})
        w("packs/box/manifest.json", manifest)
        w("evidence/look/tex/box/height.png", b"\x89PNG\r\n\x1a\nlook-bytes")
        w("evidence/look/box.json", canonical({
            "schema": "scene-recon.look.v2", "object": "box",
            "materials": {"m": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.5, "source": "frame 1",
                                "base_color_texture": {"path": "evidence/look/tex/box/height.png",
                                                       "projection": "planar_xy", "size": [0.5, 0.5]}}},
            "assign": [{"geoms": "*", "material": "m"}],
        }))
        w("evidence/video.json", canonical({"contacts": [{"id": "c1", "object": "box", "relation": "in_way"}]}))
        w("scene.json", canonical({
            "objects": [{"name": "box", "pack": "packs/box/manifest.json", "pack_sha256": sha(manifest),
                         "source_root": ".", "position": [0, 0, 0.1], "quaternion": [0, 0, 0, 1]}],
            "lighting": {"lights": [{"type": "directional", "direction": [0, 0, -1], "color": [1, 1, 1], "intensity_lux": 5}]},
        }))
        _run(fixture_root, "init", "-q")
        repo = SceneRepo.open(fixture_root / "scene.json")
        repo.commit("fixture", {})
        trial_commit = repo.head()
        SAVED_NONLEGACY = "07b67bc6f8f5a17a19da4ae889df31b7c88af82c987a8aaf505faba4d545f34b"
        SAVED_LEGACY = "b94968746f524b70714872e2cdeb4f47850248b246770ac65a378eafb7bdd05e"
        NEW_PATH_RULE = "8559bc64977f64b19718aeb11948ead6b6f2098c4374847ceaa8aafbd3a84916"
        work = self.root / "reseal-work"
        got_current = evidence_identity(repo, trial_commit, work / "cur", robot_manager=RobotManager)
        got_legacy_looks = evidence_identity(repo, trial_commit, work / "ll", robot_manager=RobotManager, legacy_looks=True)
        got_legacy = evidence_identity(repo, trial_commit, work / "leg", robot_manager=RobotManager, legacy=True)
        self.assertEqual(got_current, NEW_PATH_RULE)
        self.assertEqual(got_legacy_looks, SAVED_NONLEGACY)
        self.assertEqual(got_legacy, SAVED_LEGACY)
        self.assertNotEqual(got_current, SAVED_NONLEGACY)
        ports = types.SimpleNamespace(
            evidence_identity=lambda *a, **kw: evidence_identity(*a, robot_manager=RobotManager, **kw))
        # Without trial_commit, legacy hashes are not accepted on HEAD alone.
        self.assertTrue(identity_matches(ports, repo, repo.head(), work / "m1", NEW_PATH_RULE))
        self.assertFalse(identity_matches(ports, repo, repo.head(), work / "m1-noleg", SAVED_NONLEGACY))
        self.assertFalse(identity_matches(ports, repo, repo.head(), work / "m1-noleg2", SAVED_LEGACY))
        # With trial_commit authenticated, current + both legacy hashes match at trial_commit and after a render-only edit.
        self.assertTrue(identity_matches(ports, repo, repo.head(), work / "m2", SAVED_NONLEGACY, trial_commit=trial_commit))
        self.assertTrue(identity_matches(ports, repo, repo.head(), work / "m3", SAVED_LEGACY, trial_commit=trial_commit))
        w("log.md", "# reseal log\n")
        repo.commit("log note", {})
        self.assertTrue(identity_matches(ports, repo, repo.head(), work / "m2-log", SAVED_NONLEGACY, trial_commit=trial_commit))
        self.assertTrue(identity_matches(ports, repo, repo.head(), work / "m3-log", SAVED_LEGACY, trial_commit=trial_commit))
        # A genuine physics edit invalidates all three.
        w("box/height.png", b"\x89PNG\r\n\x1a\nhfield-changed")
        repo.commit("physics hfield edit", {})
        self.assertFalse(identity_matches(ports, repo, repo.head(), work / "m4", SAVED_NONLEGACY, trial_commit=trial_commit))
        self.assertFalse(identity_matches(ports, repo, repo.head(), work / "m5", SAVED_LEGACY, trial_commit=trial_commit))
        self.assertFalse(identity_matches(ports, repo, repo.head(), work / "m6", NEW_PATH_RULE, trial_commit=trial_commit))

    def test_reseal_case_mismatch_heightfield_rejects_physical_change(self):
        """Windows case-mismatch scenario: MJCF references HEIGHT.PNG while look cites height.png. The legacy rule omits
        height.png from the stored hash; reseal must authenticate the old hash on trial_commit and compare trial_commit vs
        candidate under the current rule only so modifying or deleting height.png is rejected."""
        import subprocess
        import types
        from ars.agent_workflows_verified.checks import task as task_checks
        from ars.agent_workflows_verified.driver.seal import identity_matches

        fixture_root = self.root / "reseal-case-mismatch"
        fixture_root.mkdir()
        def w(rel, data):
            path = fixture_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        xml = ('<mujoco model="box"><asset>'
               '<hfield name="hf" file="../evidence/look/tex/box/HEIGHT.PNG" size="1 1 0.1 0.01"/>'
               '</asset><worldbody><body name="box"><geom name="g" type="box" size="0.1 0.1 0.1"/></body></worldbody></mujoco>\n')
        w("box/model.xml", xml)
        sem = canonical({"schema_version": 2, "id": "box", "joints": {}, "actuators": {}, "end_effectors": {}, "frames": {}, "groups": {}})
        w("packs/box/semantics.json", sem)
        manifest = canonical({"schema_version": 2, "id": "box", "source": "local", "entry": "box/model.xml",
                              "semantics": "semantics.json", "semantics_sha256": sha(sem)})
        w("packs/box/manifest.json", manifest)
        w("evidence/look/tex/box/height.png", b"\x89PNG\r\n\x1a\nheight-v1")
        look_v1 = {
            "schema": "scene-recon.look.v2", "object": "box",
            "materials": {"m": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.5, "source": "frame 1",
                                "base_color_texture": {"path": "evidence/look/tex/box/height.png",
                                                       "projection": "planar_xy", "size": [0.5, 0.5]}}},
            "assign": [{"geoms": "*", "material": "m"}],
        }
        w("evidence/look/box.json", canonical(look_v1))
        w("scene.json", canonical({
            "objects": [{"name": "box", "pack": "packs/box/manifest.json", "pack_sha256": sha(manifest),
                         "source_root": ".", "position": [0, 0, 0.1], "quaternion": [0, 0, 0, 1]}],
        }))
        _run(fixture_root, "init", "-q")
        _run(fixture_root, "config", "user.name", "ARS test")
        _run(fixture_root, "config", "user.email", "ars@test.invalid")
        def git_commit(msg):
            _run(fixture_root, "add", "-A")
            _run(fixture_root, "commit", "-q", "-m", msg)
        git_commit("trial")
        repo = SceneRepo.open(fixture_root / "scene.json")
        trial_commit = repo.head()

        work = self.root / "reseal-case-work"
        old_hash = evidence_identity(repo, trial_commit, work / "old", robot_manager=RobotManager, legacy_looks=True)
        cur_hash = evidence_identity(repo, trial_commit, work / "cur", robot_manager=RobotManager)
        self.assertNotEqual(old_hash, cur_hash)

        ports = types.SimpleNamespace(
            evidence_identity=lambda *a, **kw: evidence_identity(*a, robot_manager=RobotManager, **kw))

        def run_probe(tag, expected, tc):
            payload = json.dumps({
                "operation": "trial_identity_matches",
                "scene": str(fixture_root / "scene.json"),
                "work": str(work / f"probe-{tag}"),
                "expected": expected,
                "trial_commit": tc,
            })
            proc = subprocess.run([sys.executable, "-B", "-c", task_checks.PROBE],
                                  input=payload, text=True, capture_output=True, check=True)
            return json.loads(proc.stdout)

        # Render-only edit (look roughness + log.md): authenticated on trial_commit and equal under current rule -> True.
        look_v2 = dict(look_v1, materials={"m": {**look_v1["materials"]["m"], "roughness": 0.8}})
        w("evidence/look/box.json", canonical(look_v2))
        w("log.md", "# render-only edit\n")
        git_commit("render-only look edit")
        self.assertTrue(identity_matches(ports, repo, repo.head(), work / "ro", old_hash, trial_commit=trial_commit))
        self.assertTrue(run_probe("ro", old_hash, trial_commit))
        self.assertFalse(identity_matches(ports, repo, repo.head(), work / "ro-notc", old_hash))
        self.assertFalse(run_probe("ro-notc", old_hash, None))

        # Modifying height.png bytes: legacy rule on HEAD would STILL match old_hash, but current rule catches it -> False.
        w("evidence/look/tex/box/height.png", b"\x89PNG\r\n\x1a\nheight-v2-tampered")
        git_commit("tamper heightfield bytes")
        self.assertEqual(
            evidence_identity(repo, repo.head(), work / "leg-head", robot_manager=RobotManager, legacy_looks=True),
            old_hash,
        )
        self.assertFalse(identity_matches(ports, repo, repo.head(), work / "tamper", old_hash, trial_commit=trial_commit))
        self.assertFalse(run_probe("tamper", old_hash, trial_commit))

        # Deleting height.png (even though current-rule HEAD now matches old_hash!) is ALSO rejected -> False.
        (fixture_root / "evidence/look/tex/box/height.png").unlink()
        w("evidence/look/box.json", canonical({
            "schema": "scene-recon.look.v2", "object": "box",
            "materials": {"m": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.8, "source": "frame 1"}},
            "assign": [{"geoms": "*", "material": "m"}],
        }))
        git_commit("delete heightfield")
        self.assertEqual(
            evidence_identity(repo, repo.head(), work / "cur-del", robot_manager=RobotManager),
            old_hash,
        )
        self.assertFalse(identity_matches(ports, repo, repo.head(), work / "del", old_hash, trial_commit=trial_commit))
        self.assertFalse(run_probe("del", old_hash, trial_commit))

    def test_model_asset_paths_nested_includes_compiler_rules_and_urdf_packages(self):
        """model_asset_paths propagates compiler options through arbitrary-depth nested includes, keeps multiple parents'
        options, records only the path each option selects (MuJoCo XML reference), resolves URDF package:// via the
        shared PackageIndex resolver, and survives malformed look files whose `materials` is a non-empty list."""
        from ars.base.contracts.render.look import look_texture_paths, model_asset_paths, render_only_paths, texture_paths
        files = {
            # Depth-3 nested includes with assetdir + meshdir override + texturedir fallback + strippath.
            "box/top.xml": b'<mujoco><compiler assetdir="assets" meshdir="meshes"/><include file="sub/mid.xml"/><worldbody/></mujoco>',
            "box/sub/mid.xml": b'<mujoco><include file="deep/leaf.xml"/></mujoco>',
            "box/sub/deep/leaf.xml": b'<mujoco><asset><hfield name="h" file="h.png"/><texture name="t" type="2d" file="t.png"/></asset></mujoco>',
            "box/meshes/h.png": b"h",
            "box/assets/t.png": b"t",
            "box/h.png": b"unrelated-bare",
            "box/assets/h.png": b"unrelated-assetdir",
            # Explicit meshdir="" overrides assetdir.
            "empty/m.xml": b'<mujoco><compiler assetdir="assets" meshdir=""/><asset><hfield name="h" file="e.png"/></asset><worldbody/></mujoco>',
            "empty/e.png": b"e",
            "empty/assets/e.png": b"not-used",
            # Two parents including one shared fragment with different meshdirs.
            "a/p1.xml": b'<mujoco><compiler meshdir="m1"/><include file="../shared/frag.xml"/><worldbody/></mujoco>',
            "b/p2.xml": b'<mujoco><compiler meshdir="m2"/><include file="../shared/frag.xml"/><worldbody/></mujoco>',
            "shared/frag.xml": b'<mujoco><asset><hfield name="sh" file="s.png"/></asset></mujoco>',
            # Include cycle must not hang.
            "cyc/c1.xml": b'<mujoco><compiler meshdir="cm"/><include file="c2.xml"/><worldbody/></mujoco>',
            "cyc/c2.xml": b'<mujoco><include file="c1.xml"/><asset><hfield name="ch" file="c.png"/></asset></mujoco>',
            # strippath="true" strips directory components before joining meshdir.
            "strip/s.xml": b'<mujoco><compiler meshdir="sm" strippath="true"/><asset><hfield name="st" file="ignored/dir/p.png"/></asset><worldbody/></mujoco>',
            # URDF package:// and $(find ...) resolved via shared PackageIndex.
            "urdf_ws/pkg/package.xml": b"<package><name>my_bot</name></package>",
            "urdf_ws/pkg/meshes/part.stl": b"stl",
            "urdf_ws/pkg/textures/skin.png": b"png",
            "urdf_ws/bot.urdf": (b'<robot name="b"><link name="l"><visual><geometry>'
                                 b'<mesh filename="package://my_bot/meshes/part.stl"/></geometry>'
                                 b'<material name="m"><texture filename="$(find my_bot)/textures/skin.png"/></material>'
                                 b'</visual></link></robot>'),
            # Malformed look with non-empty `materials` list must not raise AttributeError.
            "evidence/look/broken.json": b'{"schema": "scene-recon.look.v2", "object": "broken", "materials": ["not-a-dict"]}',
            "evidence/look/box.json": canonical({
                "schema": "scene-recon.look.v2", "object": "box",
                "materials": {"m": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.5, "source": "s",
                                    "base_color_texture": {"path": "box/h.png", "projection": "planar_xy", "size": [1, 1]}}},
                "assign": [{"geoms": "*", "material": "m"}],
            }),
        }
        refs = model_asset_paths(files, files.__getitem__)
        # Depth-3 nested include resolved ONLY via meshdir / assetdir (no bare fallback).
        self.assertIn("box/meshes/h.png", refs)
        self.assertIn("box/assets/t.png", refs)
        self.assertNotIn("box/h.png", refs)
        self.assertNotIn("box/assets/h.png", refs)
        self.assertNotIn("box/sub/deep/h.png", refs)
        # Explicit meshdir="" overrides assetdir.
        self.assertIn("empty/e.png", refs)
        self.assertNotIn("empty/assets/e.png", refs)
        # Both parents' options kept for shared fragment; bare path not recorded.
        self.assertIn("a/m1/s.png", refs)
        self.assertIn("b/m2/s.png", refs)
        self.assertNotIn("shared/s.png", refs)
        # Cycle and strippath handled.
        self.assertIn("cyc/cm/c.png", refs)
        self.assertIn("strip/sm/p.png", refs)
        self.assertNotIn("strip/sm/ignored/dir/p.png", refs)
        # URDF package:// and $(find ...) resolved.
        self.assertIn("urdf_ws/pkg/meshes/part.stl", refs)
        self.assertIn("urdf_ws/pkg/textures/skin.png", refs)
        # Malformed look with list `materials` skipped cleanly; bare box/h.png stays render-only since meshdir selected box/meshes/h.png.
        self.assertEqual(texture_paths({"materials": ["not-a-dict"]}), [])
        self.assertEqual(look_texture_paths(files, files.__getitem__), {"box/h.png"})
        ro = render_only_paths(files, files.__getitem__)
        self.assertIn("box/h.png", ro)
        self.assertNotIn("urdf_ws/pkg/textures/skin.png", ro)

    def test_model_asset_paths_inc_fragments_and_document_order_compiler(self):
        """model_asset_paths follows `<include file=...>` regardless of extension (e.g. `.inc`, `.frag`) and applies
        `<compiler>` elements and includes in exact XML document order."""
        from ars.base.contracts.render.look import model_asset_paths, render_only_paths

        files = {
            # .inc fragment (and nested .frag inside <asset>) holding an hfield dependency.
            "ter/model.xml": (
                b'<mujoco><compiler meshdir="data"/><include file="terrain.inc"/>'
                b'<asset><include file="sub/extra.frag"/></asset><worldbody/></mujoco>'
            ),
            "ter/terrain.inc": b'<mujocoinclude><asset><hfield name="h1" file="dem.png"/></asset></mujocoinclude>',
            "ter/sub/extra.frag": b'<mujocoinclude><hfield name="h2" file="ridge.png"/></mujocoinclude>',
            "ter/data/dem.png": b"dem",
            "ter/data/ridge.png": b"ridge",
            # Document order 1: include sets meshdir="from_inc", then later parent <compiler> overrides to "from_parent".
            "ord1/m.xml": (
                b'<mujoco><include file="set_inc.inc"/><compiler meshdir="from_parent"/>'
                b'<asset><hfield name="h" file="o1.png"/></asset><worldbody/></mujoco>'
            ),
            "ord1/set_inc.inc": b'<mujocoinclude><compiler meshdir="from_inc"/></mujocoinclude>',
            "ord1/from_parent/o1.png": b"o1-parent",
            "ord1/from_inc/o1.png": b"o1-inc",
            # Document order 2: parent "first" -> include "from_inc" -> parent "second" => final is "second".
            "ord2/m.xml": (
                b'<mujoco><compiler meshdir="first"/><include file="mid.inc"/><compiler meshdir="second"/>'
                b'<asset><hfield name="h" file="o2.png"/></asset><worldbody/></mujoco>'
            ),
            "ord2/mid.inc": b'<mujocoinclude><compiler meshdir="from_inc"/></mujocoinclude>',
            "ord2/second/o2.png": b"o2-second",
            "ord2/from_inc/o2.png": b"o2-inc",
            # Document order 3: parent "before" -> include "from_after" => final is "from_after".
            "ord3/m.xml": (
                b'<mujoco><compiler meshdir="before"/><include file="after.inc"/>'
                b'<asset><hfield name="h" file="o3.png"/></asset><worldbody/></mujoco>'
            ),
            "ord3/after.inc": b'<mujocoinclude><compiler meshdir="from_after"/></mujocoinclude>',
            "ord3/from_after/o3.png": b"o3-after",
            "ord3/before/o3.png": b"o3-before",
            # Look citing ter/data/dem.png and ord1/from_parent/o1.png must NOT classify them as render-only;
            # ord1/from_inc/o1.png (overridden by parent compiler) stays render-only when cited by a look.
            "evidence/look/ter.json": canonical({
                "schema": "scene-recon.look.v2", "object": "ter",
                "materials": {
                    "m1": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.5, "source": "s",
                           "base_color_texture": {"path": "ter/data/dem.png", "projection": "planar_xy", "size": [1, 1]}},
                    "m2": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.5, "source": "s",
                           "base_color_texture": {"path": "ord1/from_parent/o1.png", "projection": "planar_xy", "size": [1, 1]}},
                    "m3": {"base_color": [0.5, 0.5, 0.5], "roughness": 0.5, "source": "s",
                           "base_color_texture": {"path": "ord1/from_inc/o1.png", "projection": "planar_xy", "size": [1, 1]}},
                },
                "assign": [{"geoms": "*", "material": "m1"}],
            }),
        }
        refs = model_asset_paths(files, files.__getitem__)
        # .inc and nested .frag hfields found.
        self.assertIn("ter/data/dem.png", refs)
        self.assertIn("ter/data/ridge.png", refs)
        # Document-order compiler overrides.
        self.assertIn("ord1/from_parent/o1.png", refs)
        self.assertNotIn("ord1/from_inc/o1.png", refs)
        self.assertIn("ord2/second/o2.png", refs)
        self.assertNotIn("ord2/from_inc/o2.png", refs)
        self.assertNotIn("ord2/first/o2.png", refs)
        self.assertIn("ord3/from_after/o3.png", refs)
        self.assertNotIn("ord3/before/o3.png", refs)
        # Render-only classification respects both .inc hfields and document-order compiler resolution.
        ro = render_only_paths(files, files.__getitem__)
        self.assertNotIn("ter/data/dem.png", ro)
        self.assertNotIn("ord1/from_parent/o1.png", ro)
        self.assertIn("ord1/from_inc/o1.png", ro)

    def test_manifest_has_only_relative_paths(self):
        result = self.sealed()
        manifest = read_scene_manifest(result["scene"])
        self.assertNotIn("time", manifest)
        self.assertNotIn("save_id", manifest)
        self.assertEqual(manifest["links"][0]["kind"], "ars-code")
        for name in manifest["files"]:
            self.assertFalse(PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute())
            self.assertNotIn("..", PurePosixPath(name).parts)
        self.assertNotIn(str(self.root), canonical(manifest).decode())
        with PackReader(result["scene"]) as reader:
            data = json.loads(b"".join(reader.read_file(reader.head(), "scene/scene.json")))
            for collection in ("robots", "objects"):
                for item in data[collection]:
                    self.assertFalse(PureWindowsPath(item["source_root"]).is_absolute())
                    self.assertFalse(PurePosixPath(item["source_root"]).is_absolute())
                    self.assertIn(item["pack"], manifest["files"])

    def test_cold_load_from_scene_file_alone(self):
        result = self.sealed()
        alone = self.root / "alone"
        alone.mkdir()
        delivered = alone / "delivered.arsscene"
        shutil.copyfile(result["scene"], delivered)
        self.repo.rename(self.root / "unavailable-repo")
        self.external.rename(self.root / "unavailable-external")
        self.recon.rename(self.root / "unavailable.arsrecon")
        code = '''
import sys
from pathlib import Path
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
config, _ = load_project(sys.argv[1])
assert len(config.model_robots) == len(config.objects) == 1
for item in (*config.model_robots, *config.objects):
    assert Path(item.source_root).is_relative_to(Path(sys.argv[2]))
execution = compile_scene(config, device="cpu", use_cuda_graph=False, cache=Path(sys.argv[2]) / "cache")
try:
    execution.step(1)
    assert execution.snapshot()["step"] == 1
finally:
    execution.close()
print("COLD_LOAD_OK")
'''
        env = {**os.environ, "ARS_ARTIFACT_ROOT": str(alone / "artifacts")}
        result = subprocess.run([sys.executable, "-c", code, str(delivered), str(alone)],
                                env=env, capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("COLD_LOAD_OK", result.stdout)

    def test_incremental_recon_roundtrip(self):
        with PackReader(self.recon) as reader:
            first_save = reader.head()
        (self.repo / "evidence.txt").write_bytes(b"second revision\r\n")
        self.scene_repo.commit("second", {})
        with (self.run / "agent" / "session-001" / "events.jsonl").open("ab") as stream:
            stream.write(b'{"event":"closed"}\n')
        pack_recon(self.repo, self.recon, run_dirs=[self.run])
        self.scene_repo.git("tag", "-a", "ready", "-m", "ready", env=self.scene_repo._author_env())
        pack_recon(self.repo, self.recon)
        bundle = unpack(self.recon, self.root / "directory-bundle")
        store = ProjectStore(bundle)
        self.assertEqual(store.saves()[1]["parent"], first_save)
        snapshot = store.materialize(store.head(), self.root / "snapshot")
        incremental = snapshot / "git" / "000001.bundle"
        self.assertIn(b"-" + self.commit.encode(), incremental.read_bytes().split(b"\n\n")[0])
        self.assertEqual(len(list((snapshot / "git").glob("*.bundle"))), 3)
        restored = unpack_recon(bundle, self.root / "restored").parent
        _run(restored, "fsck", "--full")
        self.assertEqual(_run(restored, "rev-parse", "HEAD"), self.scene_repo.head())
        self.assertEqual(_run(restored, "rev-parse", "refs/tags/ready"), self.scene_repo.git("rev-parse", "refs/tags/ready"))
        self.assertEqual((restored / "evidence.txt").read_bytes(), b"second revision\r\n")
        self.assertEqual((restored / ".agent" / "request.txt").read_bytes(), b"build this\r\n")
        events = next((restored / ".recon").rglob("events.jsonl"))
        self.assertEqual(events.read_bytes(), (self.run / "agent" / "session-001" / "events.jsonl").read_bytes())
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])
        old = unpack_recon(self.recon, self.root / "old", save_id=first_save).parent
        self.assertEqual(list(self.root.glob("ars-bundle-*")), [])
        _run(old, "fsck", "--full")
        self.assertEqual(_run(old, "rev-parse", "HEAD"), self.commit)
        self.assertTrue(verify(self.recon)["ok"])


if __name__ == "__main__":
    unittest.main()
