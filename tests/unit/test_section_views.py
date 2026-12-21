"""Tests for built-in WORKBENCH section views (rendering/section.py, raycast.cast_section, render.py --view,
and `ars render-view`): section-box clipping and cut-face hatching, focus framing, beside composition, --reach
on a fixture room, and output-root containment."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from ars.agent_workflows_verified.scene_tools import render as render_mod
from ars.agent_workflows_verified.scene_tools.rendering import geometry as geo_mod
from ars.agent_workflows_verified.scene_tools.rendering import section as sec_mod


def _box_mjcf(name, size, rgba="0.6 0.6 0.6 1"):
    sx, sy, sz = size
    return (
        f'<mujoco model="{name}"><worldbody>'
        f'<body name="base"><geom name="body" type="box" size="{sx} {sy} {sz}" rgba="{rgba}"/></body>'
        f'</worldbody></mujoco>\n'
    )


def _write_scene(root: Path, objects: list[tuple[str, tuple, tuple, str]], implicit_ground=False):
    """Write a minimal valid scene.json + per-object MJCF files in `root`."""
    entries = []
    for name, pos, half_size, rgba in objects:
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.xml").write_text(_box_mjcf(name, half_size, rgba), encoding="utf-8")
        (folder / "semantics.json").write_text(json.dumps({"schema": "ars.semantics.v1"}), encoding="utf-8")
        (folder / "manifest.json").write_text(
            json.dumps({"schema": "ars.asset.v1", "name": name, "entry": "model.xml", "semantics": "semantics.json"}),
            encoding="utf-8",
        )
        entries.append({
            "name": name,
            "pack": f"{name}/manifest.json",
            "source_root": name,
            "position": list(pos),
            "quaternion": [0.0, 0.0, 0.0, 1.0],
        })
    scene = {
        "schema": "ars.scene.v1",
        "implicit_ground": implicit_ground,
        "ground_height": 0.0,
        "objects": entries,
    }
    (root / "scene.json").write_text(json.dumps(scene, indent=2), encoding="utf-8")


def _fixture_room(root: Path):
    """4x3 m room with floor, ceiling, perimeter walls, a table with a box under it, a reachable chair,
    a boxed-in unreachable chair, a reachable door, and a blocked door."""
    objects = [
        # Floor: x in [-2, 2], y in [-1.5, 1.5], top at z = 0.0
        ("room_floor", (0.0, 0.0, -0.05), (2.0, 1.5, 0.05), "0.7 0.7 0.7 1"),
        # Ceiling: z in [2.6, 2.7] (must be clipped by Z1=1.5)
        ("ceiling", (0.0, 0.0, 2.65), (2.0, 1.5, 0.05), "0.9 0.9 0.9 1"),
        # Four perimeter walls, z in [0.0, 2.6] (cut by Z1=1.5 -> hatched cut faces)
        ("wall_north", (0.0, 1.45, 1.3), (2.0, 0.05, 1.3), "0.8 0.8 0.8 1"),
        ("wall_south", (0.0, -1.45, 1.3), (2.0, 0.05, 1.3), "0.8 0.8 0.8 1"),
        ("wall_west", (-1.95, 0.0, 1.3), (0.05, 1.4, 1.3), "0.8 0.8 0.8 1"),
        ("wall_east", (1.95, 0.0, 1.3), (0.05, 1.4, 1.3), "0.8 0.8 0.8 1"),
        # Table top at z in [0.72, 0.78], centred at (-0.8, 0.0)
        ("table_top", (-0.8, 0.0, 0.75), (0.5, 0.35, 0.03), "0.5 0.35 0.2 1"),
        # Item directly under table top: z in [0.0, 0.25]
        ("under_box", (-0.8, 0.0, 0.125), (0.18, 0.18, 0.125), "0.2 0.6 0.9 1"),
        # Reachable chair in open floor space
        ("dining_chair", (0.4, 0.0, 0.4), (0.22, 0.22, 0.4), "0.8 0.4 0.2 1"),
        # Reachable door along south wall interior
        ("entry_door", (0.0, -1.32, 0.9), (0.4, 0.05, 0.9), "0.4 0.3 0.2 1"),
        # Partition walls sealing off the northeast corner x in [1.0, 1.9], y in [0.5, 1.4]
        ("divider_w", (1.0, 0.95, 0.9), (0.05, 0.48, 0.9), "0.6 0.6 0.6 1"),
        ("divider_s", (1.45, 0.5, 0.9), (0.48, 0.05, 0.9), "0.6 0.6 0.6 1"),
        # Unreachable chair and door inside the sealed corner
        ("blocked_chair", (1.45, 0.95, 0.4), (0.2, 0.2, 0.4), "0.9 0.2 0.2 1"),
        ("blocked_door", (1.45, 1.32, 0.9), (0.25, 0.05, 0.9), "0.3 0.2 0.6 1"),
    ]
    _write_scene(root, objects)


class SectionViewsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.scene = Path(self.tmp.name) / "room"
        self.scene.mkdir()
        _fixture_room(self.scene)

    def test_clipping_and_hatching_and_under_table(self):
        """Section Z1=1.5 clips ceiling, caps+hatches walls; Z1=0.65 reveals under_box beneath table_top;
        thin slice Z0=0.5..Z1=1.5 still caps full-height walls and hides low items below Z0."""
        g = geo_mod.load(self.scene, show="visual")
        im_plan, info_plan = sec_mod.view_image(g, view="top", section="-,-,-,-,-,1.5", max_side=320)
        self.assertNotIn("ceiling", info_plan["visible"])
        self.assertIn("room_floor", info_plan["visible"])
        self.assertIn("table_top", info_plan["visible"])
        self.assertNotIn("under_box", info_plan["visible"])
        self.assertGreater(info_plan["cut_face_px"], 200)
        self.assertIsNotNone(info_plan["m_per_px"])

        # Hatching darkens alternating diagonal bands on cap pixels.
        base = np.full((32, 32, 3), 200, dtype=np.uint8)
        cap = np.ones((32, 32), dtype=bool)
        hatched = sec_mod.hatch(base, cap, period=8)
        self.assertEqual(int(hatched[0, 0, 0]), 80)   # darkened band
        self.assertEqual(int(hatched[0, 4, 0]), 200)  # bright band

        # Cut below tabletop (z=0.65) reveals under_box and removes table_top.
        _, info_under = sec_mod.view_image(g, view="top", section="-,-,-,-,-,0.65", focus="under_box", max_side=256)
        self.assertIn("under_box", info_under["visible"])
        self.assertNotIn("table_top", info_under["visible"])

        # Thin horizontal slice [0.5, 1.5]: walls spanning [0, 2.6] still get capped, under_box (<0.5) is skipped.
        _, info_slice = sec_mod.view_image(g, view="top", section="-,-,0.5,-,-,1.5", max_side=256)
        self.assertGreater(info_slice["cut_face_px"], 100)
        self.assertNotIn("under_box", info_slice["visible"])
        self.assertNotIn("room_floor", info_slice["visible"])

    def test_focus_framing_and_persp_and_hide(self):
        """--focus zooms tightly around an object or bbox; --persp omits m_per_px; --hide drops matched geoms."""
        g_full = geo_mod.load(self.scene, show="visual")
        _, info_all = sec_mod.view_image(g_full, view="top", section="-,-,-,-,-,1.5", max_side=320)
        _, info_focus = sec_mod.view_image(g_full, view="top", section="-,-,-,-,-,1.5", focus="dining_chair", max_side=320)
        self.assertLess(info_focus["m_per_px"], info_all["m_per_px"] * 0.4)
        # Focus inside a taller section box (Z1=2.0) must still keep the ortho eye above the section cut.
        _, info_low = sec_mod.view_image(g_full, view="top", section="-,-,-,-,-,2.0", focus="under_box", max_side=256)
        self.assertNotIn("ceiling", info_low["visible"])
        # Bbox focus works and perspective omits ortho scale.
        _, info_bbox = sec_mod.view_image(g_full, view="+x", persp=True, focus="-1.5,-0.5,0.0,0.0,0.5,1.0", max_side=256)
        self.assertTrue(info_bbox["persp"])
        self.assertIsNone(info_bbox["m_per_px"])
        # Custom direction vector.
        _, info_vec = sec_mod.view_image(g_full, view="1,1,1", section="-,-,-,-,-,1.5", max_side=200)
        self.assertEqual(info_vec["view"], "1,1,1")
        # Hide drops ceiling and errors on unmatched pattern.
        g_hide = geo_mod.load(self.scene, show="visual")
        sec_mod.hide(g_hide, ["ceiling", "table_top/*"])
        _, info_h = sec_mod.view_image(g_hide, view="top", max_side=200)
        self.assertNotIn("ceiling", info_h["visible"])
        self.assertNotIn("table_top", info_h["visible"])
        self.assertIn("under_box", info_h["visible"])
        with self.assertRaises(sec_mod.ViewError):
            sec_mod.hide(g_hide, ["nonexistent_*"])

    def test_beside_composition(self):
        """beside() puts the source frame left of the view at the same height, with header bar and gap."""
        frame = Image.new("RGB", (160, 80), (220, 40, 40))
        view = Image.new("RGB", (200, 120), (40, 80, 220))
        out = sec_mod.beside(frame, "source frame 10", view, "plan")
        # Frame resized to height 120 -> width 240; + 6 px gap + 200 view = 446; height 120 + 18 bar = 138
        self.assertEqual(out.size, (240 + 6 + 200, 120 + 18))
        arr = np.asarray(out)
        self.assertGreater(int(arr[70, 120, 0]), 200)  # red frame on left
        self.assertGreater(int(arr[70, 340, 2]), 200)  # blue view on right

    def test_reach_on_fixture_room(self):
        """--reach measures floor sizes, walkable/reachable area, passage width, and distinguishes reached vs blocked
        seats and doors; rejected on non-top or perspective views."""
        g = geo_mod.load(self.scene, show="visual")
        _, info = sec_mod.view_image(g, view="top", section="-,-,-,-,-,1.5", want_reach=True, max_side=256)
        r = info["reach"]
        self.assertIn("room_floor", r["floors_m"])
        self.assertEqual(r["floors_m"]["room_floor"], [4.0, 3.0])
        self.assertGreater(r["walkable_m2"], 5.0)
        self.assertGreater(r["reachable_m2"], 4.0)
        self.assertGreater(r["passage_p5_m"], 0.4)
        self.assertTrue(r["seats_reached"]["dining_chair"])
        self.assertFalse(r["seats_reached"]["blocked_chair"])
        self.assertTrue(r["doors_reached"]["entry_door"])
        self.assertFalse(r["doors_reached"]["blocked_door"])
        line = sec_mod.reach_line(r)
        self.assertIn("blocked_chair", line)
        self.assertIn("blocked_door", line)
        self.assertNotIn("dining_chair", line.split("not reached:")[-1])
        with self.assertRaises(sec_mod.ViewError):
            sec_mod.view_image(g, view="+x", want_reach=True)
        with self.assertRaises(sec_mod.ViewError):
            sec_mod.view_image(g, view="top", persp=True, want_reach=True)

    def test_output_root_containment_via_cli(self):
        """`ars render-view` writes inside the scene root by default and refuses --out outside it."""
        frame_img = Path(self.tmp.name) / "src_frame.png"
        Image.new("RGB", (64, 48), (180, 90, 30)).save(frame_img)

        # Default output goes inside <scene>/.agent/renders/...
        res = subprocess.run(
            [sys.executable, "-m", "ars", "render-view", "--scene", str(self.scene),
             "--view", "top", "--section", "-,-,-,-,-,1.5", "--beside", str(frame_img), "--reach", "--max-side", "200"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        data = json.loads(res.stdout)
        out_path = Path(data["image"]).resolve()
        self.assertTrue(out_path.is_file())
        self.assertTrue(out_path.is_relative_to((self.scene / ".agent" / "renders").resolve()))
        self.assertIn("reach_line", data)

        # --out outside the scene root is refused
        outside = Path(self.tmp.name) / "escape.png"
        bad = subprocess.run(
            [sys.executable, "-m", "ars", "render-view", "--scene", str(self.scene),
             "--out", str(outside), "--view", "top"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("outside the scene root", bad.stdout)
        self.assertFalse(outside.exists())


if __name__ == "__main__":
    unittest.main()
