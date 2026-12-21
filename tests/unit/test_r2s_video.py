import json
from contextlib import contextmanager
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import av
from PIL import Image

from r2s_support import Sandbox, run_rec, sha
from ars.agent_workflows_verified.scene_tools import video
from ars.agent_workflows_verified.scene_tools.workspace import ReconError, Workspace


class VideoTests(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.cleanup)
        self.source = self.box.inputs / "clip.mp4"
        with av.open(str(self.source), "w") as container:
            stream = container.add_stream("libx264", rate=10)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for i, pts in enumerate((0, 1, 3, 4, 7, 9)):
                image = Image.new("RGB", (64, 48), (i * 40, 100, 20))
                image.paste("blue", (16, 0, 48, 24))
                frame = av.VideoFrame.from_image(image)
                frame.pts = pts
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        manifest = json.loads(self.box.manifest.read_bytes())
        manifest["files"].append({"path": "clip.mp4", "sha256": sha(self.source.read_bytes())})
        self.box.manifest.write_text(json.dumps(manifest))
        self.ws = Workspace(self.box.init())

    def test_frames_deterministic_timestamps_and_provenance(self):
        args = ("video", "frames", "clip.mp4", "--scene", str(self.ws.root),
                "--t0", "0.1", "--t1", "0.7", "--count", "3", "--max-side", "32")
        code, out, err = run_rec(*args)
        self.assertEqual((code, err), (0, ""))
        path = Path(json.loads(out)["path"])
        before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
        self.assertEqual(run_rec(*args)[0], 0)
        self.assertEqual(before, {p.name: p.read_bytes() for p in path.parent.iterdir()})
        index = json.loads(path.read_bytes())
        self.assertEqual([(r["frame"], r["t_s"], r["w"], r["h"]) for r in index["frames"]],
                         [(1, 0.1, 32, 24), (3, 0.4, 32, 24), (4, 0.7, 32, 24)])
        step = video.frames(self.ws, "clip.mp4", t0=0.1, t1=0.7, step_s=0.3, max_side=32)
        self.assertEqual(json.loads(step.read_bytes())["frames"], index["frames"])
        self.assertEqual(index["video"]["sha256"], self.ws.config["inputs"]["files"]["clip.mp4"])
        cameras = json.loads((path.parent / "cameras.json").read_bytes())["frames"]
        for row, camera in zip(index["frames"], cameras):
            with Image.open(path.parent / row["file"]) as image:
                self.assertEqual(image.format, "JPEG")
            self.assertFalse((self.ws.meta_dir / "blobs" / row["sha256"]).exists())
            self.assertEqual(row["sha256"], sha((path.parent / row["file"]).read_bytes()))
            self.assertIsNone(camera["intrinsic_matrix"])
            self.assertIsNone(camera["camera_to_world_opencv"])
            self.assertEqual(camera["video_sha256"], index["video"]["sha256"])
        event = self.ws.events()[-1]
        self.assertEqual(event["video"], index["video"])
        self.assertEqual(json.loads(self.ws.blob_path(event["blob_refs"]["index.json"]).read_bytes())["frames"], index["frames"])
        self.source.write_bytes(b"changed")
        with self.assertRaisesRegex(ReconError, "sha256 changed"):
            video.frames(self.ws, "clip.mp4", count=3)

    def test_crop_and_frame_bounds(self):
        args = ("video", "frames", "clip.mp4", "--scene", str(self.ws.root), "--count", "3")
        crop = ("--crop", "25,0,75,50")
        code, out, err = run_rec(*args, "--f0", "1", "--f1", "4", *crop)
        self.assertEqual((code, err), (0, ""))
        index = Path(json.loads(out)["path"])
        rows = json.loads(index.read_bytes())["frames"]
        with Image.open(index.parent / rows[0]["file"]) as cropped:
            self.assertGreater(cropped.getpixel((2, 2))[2], 240)
        self.assertEqual([(r["frame"], r["w"], r["h"]) for r in rows], [(1, 32, 24), (3, 32, 24), (4, 32, 24)])
        time_index = video.frames(self.ws, "clip.mp4", t0=0.1, t1=0.7, count=3, crop=crop[1])
        self.assertEqual(rows, json.loads(time_index.read_bytes())["frames"])
        for invalid in [("--f0", "1", "--f1", "4", "--t0", "0"), ("--crop", "0,80,80,110")]:
            code, out, err = run_rec(*args, *invalid)
            self.assertNotEqual(code, 0)
            self.assertIn("bounds" if invalid[0] == "--f0" else "percent", out + err)

    def test_off_grid_end(self):
        for end, step, expected in [(None, 0.4, [0, 3, 4, 5]), (0.8, 0.5, [0, 3, 4]), (0.4, 0.4, [0, 3])]:
            index = video.frames(self.ws, "clip.mp4", t1=end, step_s=step)
            self.assertEqual([r["frame"] for r in json.loads(index.read_bytes())["frames"]], expected)

    def test_short_sample_decode_budget(self):
        decoded = []
        open_video = av.open

        @contextmanager
        def counted_open(source):
            with open_video(source) as container:
                def decode(stream):
                    for frame in container.decode(stream):
                        decoded.append(frame.pts)
                        yield frame

                yield SimpleNamespace(streams=container.streams, format=container.format,
                                      demux=container.demux, decode=decode)

        with patch.object(av, "open", counted_open):
            video.frames(self.ws, "clip.mp4", count=2, t1=0.1)
        self.assertLessEqual(len(decoded), 3)

    def test_strip_builds(self):
        code, out, err = run_rec("video", "strip", "clip.mp4", "--scene", str(self.ws.root), "--count", "6",
                                 "--max-side", "64", "--crop", "0,0,80,80")
        self.assertEqual((code, err), (0, ""))
        with Image.open(json.loads(out)["path"]) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertEqual(image.size, (208, 126))
        event = self.ws.events()[-1]
        self.assertEqual(event["kind"], "video.strip")
        self.assertEqual(event["sha256"], sha((self.ws.root / event["strip"]).read_bytes()))
        self.assertFalse((self.ws.meta_dir / "blobs" / event["sha256"]).exists())
