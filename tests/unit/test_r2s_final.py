"""checks/final.py (GEN-07, VIS-09, VIS-10), their seal blocking, and render-only look files in the physical identity."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from ars.agent_workflows_verified.scene_tools import final_video
from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.checks import final
from r2s_support import seal_warnings, seal_unknown
from ars.base.contracts.render.image_content import LIMITS

TEXT = "The lid sticks at step 40 because the rim collider is too tight; widen it by 2 mm."
SAMPLES = "a" * 64
LIT = [[0., .6, .3], [.5, .6, .3]]  # content_frames rows: time_s, luma p99, foreground share


def png(path, shade):
    """A small lit still (a gradient with a darker block); shade scales its brightness."""
    y = np.linspace(.3, .8, 24)[:, None, None] * np.ones((24, 32, 3))
    y[8:16, 10:20] = .15
    Image.fromarray((y * shade * 255).astype(np.uint8)).save(path)
    return path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Final(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "run/inputs").mkdir(parents=True)
        (self.root / "evidence/final").mkdir(parents=True)
        self.ctx = SimpleNamespace(ws=SimpleNamespace(root=self.root, scene_json=self.root / "scene.json"),
                                   run_dir=self.root / "run", commit="c" * 40,
                                   scene={"camera_rig": {"cameras": [{"id": "cam", "width": 32, "height": 24}]}})

    def write(self, relative, value):
        path = self.root / relative
        path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        return path

    def inputs(self, **values):
        self.write("run/inputs/task.json", values)

    def log(self, *sections):
        self.write("log.md", ("# Reconstruction log\n" + "".join(f"\n## {title}\n{body}\n" for title, body in sections)).encode())

    def seal(self, renderer="nyx_reference", video_samples=SAMPLES, frames=LIT, cameras=("cam",), video_size=None,
             duration=10., lapse=1., name=None, profile=None, **settings):
        """The seal stage's final video record (final_video.RECORD): one video and summary per camera, of a trial of
        ``duration`` s at ``lapse`` (file names final_video.video_name unless ``name``)."""
        (self.root / final_video.DIR).mkdir(parents=True, exist_ok=True)
        videos = []
        for camera in cameras:
            named = name or final_video.video_name(camera, lapse)
            video = self.write(final_video.DIR + named, f"video {camera}".encode())
            self.write(final_video.DIR + f"{named}.json", dict(
                schema="ars.recording-video.v1", renderer=renderer, provenance=dict(commit="b" * 40),
                samples_sha256=video_samples, video_sha256=sha(video), stills=[], speed=lapse,
                **({} if frames is None else dict(content_frames={camera: frames}))))
            videos.append(dict(camera=camera, video=named, summary=f"{named}.json",
                               size=video_size or [640, 480]))  # a 4:3 camera fitted into SETTINGS size
        base = final_video.profile_settings(profile or "nyx")
        used = {key: base[key] for key in ("options", "fps", "max_video_s", "size", "encoder")}
        self.write(final_video.RECORD, dict(schema=final_video.SCHEMA, **({} if profile is None else {"profile": profile}),
                                            renderer=renderer, settings=dict(used, **settings),
                                            speed=lapse, trial_duration_s=duration,
                                            samples_sha256=video_samples, videos=videos, tile=None))

    def record(self, renderer="nyx_fast", video_samples=SAMPLES, frames=LIT, shade=1.):
        """The seal render (self.seal) and the agent's record: a look summary (start state stills), 3 comparisons."""
        self.seal(video_samples=video_samples, frames=frames)
        stills = []
        views = [cam["id"] for cam in self.ctx.scene["camera_rig"]["cameras"]]
        for i in range(3):
            still = png(self.root / f"evidence/final/look-cam-{i}.png", shade * (1 - i / 10))
            stills.append(dict(view=views[i % len(views)], time_s=0., sha256=sha(still), path=str(still)))
            self.write(f"evidence/final/pair-{i}.png", f"pair {i}".encode())
        common = dict(schema="ars.recording-video.v1", renderer=renderer, provenance=dict(commit="b" * 40))
        # Only the final video's frames are judged: the look (stills) summary carries no content_frames.
        self.write("evidence/final/look.mp4.json", dict(common, samples_sha256=None, video_sha256=None, stills=stills))
        return dict(schema="ars.recon-final-render.v1", renders=["evidence/final/look.mp4.json"],
                    comparisons=[dict(frame=i, camera=stills[i]["view"], still=f"evidence/final/look-cam-{i}.png",
                                      side_by_side=f"evidence/final/pair-{i}.png") for i in range(3)])

    def verdict(self, rows):
        self.assertEqual(len(rows), 1, rows)
        return rows[0]["verdict"]

    def test_seal_accepts_ovrtx_profile(self):
        self.assertEqual(final_video.profile_settings("nyx"), final_video.SETTINGS)
        ovrtx_cfg = final_video.profile_settings("ovrtx")
        self.assertEqual(ovrtx_cfg["renderers"], ("ovrtx_reference",))
        self.assertEqual(ovrtx_cfg["options"]["spp"], 64)
        self.assertIs(ovrtx_cfg["options"]["denoise"], True)
        with self.assertRaises(ValueError):
            final_video.profile_settings("unknown_profile")
        self.inputs(driver_trial={"samples": {"sha256": SAMPLES}})
        rec = self.record(renderer="ovrtx_reference")
        self.seal(renderer="ovrtx_reference", profile="ovrtx")
        with patch.object(final, "changed_since", return_value=[]):
            row = final.check_render(self.ctx, rec, LIMITS)[0]
        self.assertEqual(row["verdict"], "pass", row)
        self.assertIn("ovrtx_reference", row["measure"]["renderers"])

    def test_ovrtx_profile_falls_back_to_nyx_and_auto_profile(self):
        from contextlib import redirect_stderr
        import io
        from ars.base.records.samples import write_samples

        scene_json = self.root / "scene.json"
        scene_json.write_text(json.dumps(self.ctx.scene), encoding="utf-8")
        samples = self.root / "samples.npz"
        write_samples(samples, [dict(time_s=0., generation=0), dict(time_s=1., generation=0)])
        calls = []

        def fake_render(src, paths, *, renderer, options, heights, speed, **_):
            calls.append((renderer, dict(options)))
            if renderer == "ovrtx_reference":
                raise ValueError("OVRTX_UNAVAILABLE: renderer ovrtx_reference cannot draw")
            summaries = {}
            for camera, path in paths.items():
                path.write_bytes(b"mp4")
                summary = dict(schema="ars.recording-video.v1", renderer=renderer, size=[640, heights[camera]],
                               frames=1, video_sha256=sha(path), status="PASS", render_fps=1.,
                               options=dict(options), samples_sha256=SAMPLES, duration_s=1., speed=speed,
                               content_frames={camera: LIT})
                Path(str(path) + ".json").write_text(json.dumps(summary), encoding="utf-8")
                summaries[camera] = summary
            return summaries

        out = self.root / final_video.DIR
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            record = final_video.render(scene_json, samples, out, render_recording=fake_render,
                                        video_writer=None, tile=False, profile="ovrtx")

        self.assertEqual([c[0] for c in calls], ["ovrtx_reference", "nyx_reference"])
        self.assertEqual(calls[1][1], final_video.SETTINGS["options"])
        self.assertNotIn("profile", record)
        self.assertEqual(record["renderer"], "nyx_reference")
        self.assertEqual(record["settings"]["options"], final_video.SETTINGS["options"])
        self.assertEqual(len(record["fallback"]), 1)
        self.assertIn("OVRTX_UNAVAILABLE", record["fallback"][0])
        self.assertIn("falling back to nyx", stderr.getvalue())
        # VIS-09 accepts the fallen-back seal record without a profile key.
        self.inputs(driver_trial={"samples": {"sha256": SAMPLES}})
        with patch.object(final, "changed_since", return_value=[]):
            row = final.check_render(self.ctx, None, LIMITS)[0]
        self.assertEqual(row["verdict"], "pass", row)
        # ovrtx_small renders with ovrtx_fast at its own options.
        calls.clear()
        with redirect_stderr(io.StringIO()):
            rec3 = final_video.render(scene_json, samples, self.root / "out-small", render_recording=fake_render,
                                      video_writer=None, tile=False, profile="ovrtx_small")
        small = final_video.profile_settings("ovrtx_small")
        self.assertEqual(calls, [("ovrtx_fast", small["options"])])
        self.assertEqual((rec3["profile"], rec3["renderer"]), ("ovrtx_small", "ovrtx_fast"))
        # auto (the default): the injected host choice picks the profile and the record says why.
        from ars.world.render.registry import Choice
        seen = []

        def host_choice(ordinal=0):
            seen.append(ordinal)
            return Choice(still="ovrtx_fast", check="ovrtx_fast", final="ovrtx_small", note="6.4 GB VRAM: small final video")
        calls.clear()
        with redirect_stderr(io.StringIO()) as err:
            rec4 = final_video.render(scene_json, samples, self.root / "out-auto", render_recording=fake_render,
                                      video_writer=None, tile=False, host_choice=host_choice, device="cuda:1")
        self.assertEqual(seen, [1])
        self.assertEqual(calls, [("ovrtx_fast", small["options"])])
        self.assertEqual(rec4["renderer_choice"], dict(requested="auto", profile="ovrtx_small",
                                                       note="6.4 GB VRAM: small final video"))
        self.assertIn("profile auto -> ovrtx_small", err.getvalue())
        # auto without a host choice (no renderer registry injected) renders the nyx profile.
        calls.clear()
        with redirect_stderr(io.StringIO()):
            rec5 = final_video.render(scene_json, samples, self.root / "out-auto-nyx", render_recording=fake_render,
                                      video_writer=None, tile=False)
        self.assertEqual(calls[0], ("nyx_reference", final_video.SETTINGS["options"]))
        self.assertEqual(rec5["renderer_choice"]["profile"], "nyx")
        self.assertNotIn("profile", rec5)

    def test_log_entries_per_trial(self):
        import subprocess
        def commit(message):
            subprocess.run(["git", "-C", str(self.root), "add", "scene.json"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(self.root), "-c", "user.name=test", "-c", "user.email=t@t",
                            "commit", "-qm", message], check=True)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write("scene.json", {})
        commit("seed")
        self.write("scene.json", {"objects": []})
        commit("build")
        self.ctx.commit = "HEAD"
        self.assertEqual(self.verdict(final.check_log(self.ctx, 40, "agent")), "fail")  # no log.md
        self.log(("Understanding", TEXT))
        row = final.check_log(self.ctx, 40, "agent")[0]
        self.assertEqual(row["verdict"], "fail")
        self.assertRegex(str(row["measure"]["problems"]), r"missing ## Build 1 entry \([0-9a-f]+ build\)")
        self.log(("Understanding", TEXT), ("Build 1", TEXT))
        self.assertEqual(self.verdict(final.check_log(self.ctx, 40, "agent")), "pass")
        self.assertEqual(self.verdict(final.check_log(self.ctx, 40, "none")), "pass")
        self.inputs(attempts=[dict(trial=1, episode_id="e1", state="failed"), dict(trial=2, episode_id="e2", state="succeeded")])
        self.log(("Understanding", TEXT), ("Build 1", TEXT), ("Trial 1: failed", "> driver: run e1; failed: lid\n" + TEXT))
        rows = final.check_log(self.ctx, 40, "agent")
        self.assertEqual(self.verdict(rows), "fail")
        self.assertIn("no ## Trial 2 entry", rows[0]["measure"]["problems"])
        self.log(("Understanding", TEXT), ("Build 1", TEXT), ("Trial 1: failed", "> driver: run e1; failed: lid\n" + TEXT),
                 ("Trial 2: succeeded", "> driver: run e2; succeeded: goal\n" + TEXT))
        self.assertEqual(self.verdict(final.check_log(self.ctx, 40, "agent")), "pass")

    def test_render_needs_ray_traced_sealed_look_and_trial_samples(self):
        # Before the seal stage renders the final video, VIS-09 is unknown (the driver's work, not the agent's).
        self.assertEqual(self.verdict(final.check_render(self.ctx, None, LIMITS)), "unknown")
        self.inputs(driver_trial=dict(samples=dict(path="s.npz", sha256=SAMPLES)))
        with patch.object(final, "changed_since", return_value=[]):
            self.assertEqual(self.verdict(final.check_render(self.ctx, self.record(), LIMITS)), "pass")
            self.assertEqual(self.verdict(final.check_render(self.ctx, self.record(renderer="newton_warp"), LIMITS)), "fail")
            self.assertEqual(self.verdict(final.check_render(self.ctx, self.record(video_samples="b" * 64), LIMITS)), "fail")
            record = self.record()
            self.seal()  # the agent's record may list no summaries (VIS-10 judges that); the seal render alone passes
            self.assertEqual(self.verdict(final.check_render(self.ctx, None, LIMITS)), "pass")
            for case, options, expected in (
                    ("raster renderer", dict(renderer="newton_warp"), "renderer 'newton_warp' is not one of"),
                    ("cheap settings", dict(options=dict(spp=16, denoise=True)), "seal render: options"),
                    ("sped up", dict(lapse=3.), "seal render: speed 3.0 is not the speed of a 10.0 s trial"),
                    ("real time past the cap", dict(duration=633.), "seal render: speed 1.0 is not the speed of a 633.0 s"),
                    ("speed not in the name", dict(name="cam.mp4"), "seal render: 'cam.mp4' is not named 'cam_x1.mp4'"),
                    ("longer cap", dict(max_video_s=600), "seal render: max_video_s 600"),
                    ("full resolution", dict(size=[1280, 960]), "seal render: size"),
                    ("not fitted", dict(video_size=[32, 24]), "seal render: cam size [32, 24], not [640, 480]"),
                    ("a camera missing", dict(cameras=()), "not the overview and robot-mounted cameras ['cam']")):
                with self.subTest(case):
                    self.seal(**options)
                    rows = final.check_render(self.ctx, record, LIMITS)
                    self.assertEqual(self.verdict(rows), "fail")
                    self.assertTrue(any(expected in p for p in rows[0]["measure"]["problems"]), rows)
            # A camera placed from a source keyframe (video.json embodiment.cameras from_frame) gets no full video; a
            # robot-mounted one does even when also placed from a frame (unclear cameras are rendered).
            rig = self.ctx.scene["camera_rig"]["cameras"]
            rig += [dict(id="ego0", width=32, height=24, mount=dict(kind="world")),
                    dict(id="wrist", width=32, height=24, mount=dict(kind="robot_site", instance="arm", site="tcp"))]
            self.write("evidence/video.json", dict(embodiment=dict(cameras=[
                dict(id="cam", placed="third_person", cue="overview"), dict(id="ego0", from_frame=0),
                dict(id="wrist", from_frame=0)])))
            self.assertEqual(final_video.camera_roles(self.ctx.scene, self.root),
                             dict(cam="overview", ego0="keyframe", wrist="wrist"))
            self.seal(cameras=("cam", "wrist"))
            self.assertEqual(self.verdict(final.check_render(self.ctx, None, LIMITS)), "pass")
            self.seal(cameras=("cam", "ego0", "wrist"))
            rows = final.check_render(self.ctx, None, LIMITS)
            self.assertIn("not the overview and robot-mounted cameras ['cam', 'wrist']", str(rows[0]["measure"]))
            # Every scene camera placed from a source frame (the documented HUM-05 form): they are the overview and
            # get the full video (overhead and front both from_frame 0 left no camera to render).
            self.write("evidence/video.json", dict(embodiment=dict(cameras=[
                dict(id="cam", from_frame=0), dict(id="ego0", from_frame=0), dict(id="wrist", from_frame=0)])))
            self.assertEqual(final_video.camera_roles(self.ctx.scene, self.root),
                             dict(cam="overview", ego0="overview", wrist="wrist"))
            self.assertEqual([row[0] for row in final_video.full_video_cameras(self.ctx.scene, self.root)],
                             ["cam", "ego0", "wrist"])
            self.seal(cameras=("cam", "ego0", "wrist"))
            self.assertEqual(self.verdict(final.check_render(self.ctx, None, LIMITS)), "pass")
            (self.root / "evidence/video.json").write_text("{", encoding="utf-8")  # unreadable: every camera renders
            self.assertEqual(self.verdict(final.check_render(self.ctx, None, LIMITS)), "pass")
            del rig[1:]
            self.seal()
            self.seal(duration=633., lapse=5.3)  # a 633 s trial: a time-lapse at x5.3 (119.4 s)
            self.assertEqual(self.verdict(final.check_render(self.ctx, None, LIMITS)), "pass")
            self.seal()
            (self.root / final_video.DIR / "cam_x1.mp4").write_bytes(b"other")
            self.assertEqual(self.verdict(final.check_render(self.ctx, record, LIMITS)), "fail")
        with patch.object(final, "changed_since", return_value=["evidence/look/lid.json"]):
            self.assertEqual(self.verdict(final.check_render(self.ctx, self.record(), LIMITS)), "fail")
        self.inputs()
        with patch.object(final, "changed_since", return_value=[]):
            self.assertEqual(self.verdict(final.check_render(self.ctx, self.record(), LIMITS)), "fail")  # samples unpublished

    def test_video_speed_caps_the_length(self):
        cases = ((0., 1.), (120., 1.), (120.01, 1.1), (240., 2.), (633., 5.3), (2400., 20.))
        for duration, expected in cases:
            self.assertEqual(final_video.speed(duration), expected, duration)
            self.assertLessEqual(duration / expected, final_video.SETTINGS["max_video_s"])
        self.assertEqual([final_video.video_name("front", s) for s in (1., 5.3, 20.)],
                         ["front_x1.mp4", "front_x5.3.mp4", "front_x20.mp4"])

    def test_render_fails_on_black_or_flat_views(self):
        # A closed room lit only by the default key light renders its interior black: the renderer says PASS before
        # this check, so the summary's measured frames and the decoded comparison stills decide.
        self.inputs(driver_trial=dict(samples=dict(path="s.npz", sha256=SAMPLES)))
        black, flat = [[0., 0., 0.], [.5, 0., 0.]], [[0., .59, 0.], [.5, .59, 0.]]
        with patch.object(final, "changed_since", return_value=[]):
            for case, options, expected in (
                    ("flat frames", dict(frames=flat), "flat or uniform (0.00% of pixels differ from the median luma"),
                    ("one dark frame of two", dict(frames=[black[0], LIT[1]]), None),
                    ("no measures", dict(frames=None), "cam_x1.mp4.json: no image content measures"),
                    ("black stills", dict(shade=.02), "cam still evidence/final/look-cam-0.png is mostly black")):
                with self.subTest(case):
                    rows = final.check_render(self.ctx, self.record(**options), LIMITS)
                    problems = rows[0]["measure"]["problems"]
                    if expected is None:
                        self.assertEqual(self.verdict(rows), "pass", problems)
                    else:
                        self.assertEqual(self.verdict(rows), "fail")
                        self.assertTrue(any(expected in p for p in problems), problems)
            self.assertEqual(final.check_render(self.ctx, self.record(), LIMITS)[0]["threshold"], {"content": LIMITS})
            [row] = final.check_render(self.ctx, self.record(frames=black), LIMITS)
            self.assertEqual((row["verdict"], row.get("framework_error")), ("fail", True))
            self.assertTrue(row["reason"].startswith("renderer failed: every rendered frame"), row["reason"])

    def test_records_may_change_after_a_render(self):
        for name in ("log.md", "evidence/final/x.png", "evidence/lid.json", "evidence/video.json",
                     "evidence/files/51177e7bb4813275/index.json"):
            self.assertTrue(final.RECORD_CHANGES.fullmatch(name), name)
        for name in ("scene.json", "evidence/look/lid.json", "lid/lid.xml", "evidence/look/wood.png"):
            self.assertFalse(final.RECORD_CHANGES.fullmatch(name), name)

    def test_package_scan_crash_keeps_the_final_verdicts(self):
        # A crash in the GEN-06 package scan (lathe-tree-high: KeyError 'video') used to end the module before it
        # wrote any verdict, so seal said "no checker verdict" for GEN-07/VIS-09/VIS-10.
        from ars.agent_workflows_verified.checks import static
        self.ctx.__dict__.update(items=[{"id": item} for item in final.ITEMS], phase="all",
                                 modules=["static", "ars", "final"], th=lambda item, key: 40,
                                 rubric=SimpleNamespace(not_applicable=lambda profile: set()))
        self.ctx.ws.profile = "video-human"
        passed = lambda item: [{"id": item, "target": "scene", "verdict": "pass"}]
        with (patch("ars.base.contracts.scene.repo.package_errors", side_effect=KeyError("video")),
              patch.object(final, "git", return_value="scene.json\0"),
              patch.object(profiles, "load", return_value={"trial": "agent"}),
              patch.object(static, "task_collisions", return_value=[]),
              patch.object(final, "check_log", return_value=passed("GEN-07")),
              patch.object(final, "final_record", return_value={}),
              patch.object(final, "check_render", return_value=passed("VIS-09")),
              patch.object(final, "check_alignment", return_value=passed("VIS-10")),
              patch.object(final, "write_module", return_value="final.json")):
            _, rows = final.run(self.ctx)
        package = [row for row in rows if row["id"] == "GEN-06"]
        self.assertEqual([row["verdict"] for row in package], ["unknown"])
        self.assertIn("checker error: KeyError: 'video'", package[0]["reason"])
        self.assertEqual({row["id"]: row["verdict"] for row in rows if row["id"] != "GEN-06"},
                         {"GEN-07": "pass", "VIS-09": "pass", "VIS-10": "pass"})

    def test_alignment_needs_ray_traced_stills_and_an_appearance_entry(self):
        self.assertEqual(self.verdict(final.check_alignment(self.ctx, None, 3, 40)), "fail")
        record = self.record()
        self.log(("Understanding", TEXT))
        rows = final.check_alignment(self.ctx, record, 3, 40)
        self.assertEqual(rows[0]["verdict"], "pass")
        self.assertTrue(rows[1]["report_only"])
        self.log(("Understanding", TEXT), ("Appearance 1", "Compared frames 0-2 on cam; the table is darker. " + TEXT))
        self.assertEqual(self.verdict(final.check_alignment(self.ctx, record, 3, 40)), "pass")
        self.assertEqual(self.verdict(final.check_alignment(self.ctx, self.record(renderer="newton_warp"), 3, 40)), "fail")
        self.assertEqual(self.verdict(final.check_alignment(self.ctx, dict(record, comparisons=record["comparisons"][:2]), 3, 40)),
                         "fail")

    def replay_inventory(self):
        sources = [self.write(f"run/cam-{i}.png", bytes([i])) for i in range(3)]
        frames = [dict(frame_id=i, file=source.name, camera=f"1722533{i}", t_s=0)
                  for i, source in enumerate(sources)]
        from test_camera import world_camera
        self.ctx.scene["camera_rig"] = dict(schema="ars.camera-rig.v1",
                                            cameras=[world_camera(f"cam_{f['camera']}") for f in frames])
        cameras = self.write("run/cameras.json", dict(frames=frames))
        manifest = self.write("run/manifest.json", dict(files=[
            dict(path=p.name, sha256=sha(p)) for p in (*sources, cameras)]))
        self.ctx.ws.profile = "video-replay"
        self.ctx.ws.config = dict(inputs=dict(root=str(cameras.parent), manifest=str(manifest),
                                              manifest_sha256=sha(manifest), cameras=str(cameras)))
        return self.write("evidence/video.json", dict(frames=[dict(frame=0, sha256=sha(sources[0]), t_s=0)]))

    def test_alignment_uses_recorded_frames_across_views(self):
        self.replay_inventory()
        self.log(("Appearance", TEXT))
        record = self.record()
        self.assertEqual(self.verdict(final.check_alignment(self.ctx, record, 3, 40)), "pass")
        rows = record["comparisons"]
        rows[0]["frame"], rows[1]["frame"] = 1, 0
        self.assertEqual(self.verdict(final.check_alignment(self.ctx, record, 3, 40)), "fail")
        rows[0]["frame"], rows[1]["frame"] = 0, 1
        repeated = dict(record, comparisons=[rows[0]] * 3)
        self.assertEqual(self.verdict(final.check_alignment(self.ctx, repeated, 3, 40)), "fail")
        rows[1]["frame"] = 99
        self.assertEqual(self.verdict(final.check_alignment(self.ctx, record, 3, 40)), "fail")

    def test_ray_traced_renderers(self):
        from ars.world.render.registry import ray_traced
        self.assertTrue(ray_traced("nyx_fast"))
        self.assertTrue(ray_traced("nyx_reference"))
        self.assertFalse(ray_traced("newton_warp"))
        self.assertFalse(ray_traced("mujoco"))


class SealBlocking(unittest.TestCase):
    """rubric v2: nothing blocks the seal. An applicable warning or hint item's fail or unknown is a warning card for the
    agent (VIS-10, the look comparison, is a hint); a report item (VIS-01) gives no card. An item without a checker
    verdict is a framework row: listed by framework_rows, never the agent's card."""

    def setUp(self):
        self.passing = [dict(id=item, target="scene", verdict="pass") for item in ("TSK-01", "GEN-07", "VIS-09", "VIS-10")]

    def test_unknown_or_fail_final_items_are_cards(self):
        profile = "video-task"
        self.assertEqual(seal_warnings(profile, self.passing), [])
        for item in ("GEN-07", "VIS-09", "VIS-10"):
            rows = [v for v in self.passing if v["id"] != item]
            with self.subTest(item=item, case="unknown"):
                unknown = rows + [dict(id=item, target="scene", verdict="unknown", reason="no attempts")]
                self.assertEqual(seal_warnings(profile, unknown), [f"{item}: unknown: no attempts"])
            with self.subTest(item=item, case="no verdict"):
                self.assertEqual(seal_warnings(profile, rows), [])
                from ars.agent_workflows_verified.checks.seal import framework_rows
                self.assertIn(item, [r["id"] for r in framework_rows(rows, seal_unknown(profile, rows))])
            with self.subTest(item=item, case="fail"):
                failed = rows + [dict(id=item, target="scene", verdict="fail", reason="missing")]
                self.assertEqual(seal_warnings(profile, failed), [f"{item}: fail: missing"])

    def test_report_items_give_no_card(self):
        profile = "video-task"
        rows = self.passing + [dict(id="VIS-01", target="K01", verdict="unknown", reason="missing comparisons")]
        self.assertEqual(seal_warnings(profile, rows), [])

    def test_scene_profile_blocks_unknown_log(self):
        profile = "video-scene"
        rows = [dict(id="GEN-07", target="revision", verdict="unknown", reason="unreadable log.md")]
        self.assertTrue(any(r.startswith("GEN-07: unknown") for r in seal_warnings(profile, rows)))
        self.assertEqual(seal_warnings(profile, [dict(id="GEN-07", target="revision", verdict="pass")]), [])


class LookIdentity(unittest.TestCase):
    def test_look_files_and_their_textures_are_render_only(self):
        from ars.base.project.bundle import _look_only
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = {}
            for name, text in (("evidence/look/lid.json", json.dumps({"materials": {"wood": {"texture": "lid/oak.png"}}})),
                               ("lid/oak.png", "png"), ("lid/hfield.png", "png"), ("lid/lid.xml", '<hfield file="hfield.png"/>'),
                               ("evidence/look/note.png", "png")):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                files[name] = path
            self.assertEqual(_look_only(files), {"evidence/look/lid.json", "lid/oak.png"})
            files["evidence/look/lid.json"].write_text(json.dumps({"materials": {"m": {"texture": "lid/hfield.png"}}}))
            self.assertEqual(_look_only(files), {"evidence/look/lid.json"})  # an MJCF heightfield image stays physical


if __name__ == "__main__":
    unittest.main()
