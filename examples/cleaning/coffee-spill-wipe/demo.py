"""Framework demo: spill coffee (PBF) onto a counter, watch the counter absorb part of it, then wipe and absorb the
rest with a cloth_uipc towel.

Run from the checkout with PYTHONPATH=src:
  python examples/cleaning/coffee-spill-wipe/demo.py --out <dir> [--backend nyx_fast]

Demonstrates coexistence gaps G3 (cloth_uipc towel wiping via UipcContacts), G5 (PBF liquid stain deposition via
LiquidContacts), and Round 2 particle lifecycle (surface absorbency + cloth_uipc towel absorption sink with capacity
and exact volume conservation) together in one Nyx-rendered scene."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers
from ars.world.scene.compiler import compile_scene

LEVEL = [0.0, 0.0, 0.0, 1.0]
COFFEE_RGB = [0.12, 0.045, 0.015]


def build_scene():
    # Tilted nozzle spills 16 mL espresso onto a semi-porous counter (absorbency=0.45):
    # the counter absorbs part of the puddle into a dark coffee stain, then the cloth_uipc towel
    # absorbs the remaining puddle (up to its 12 mL capacity) as it wipes the stain clean.
    ang = np.radians(-26.0)
    nozzle_q = [0.0, float(np.sin(ang / 2.0)), 0.0, float(np.cos(ang / 2.0))]
    return {
        "schema_version": 1,
        "solver": "mujoco",
        "control_hz": 120.0,
        "substeps": 4,
        "solver_iterations": 20,
        "ground_height": 0.0,
        "statics": [
            {
                "name": "counter",
                "kind": "box",
                "position": [0.0, 0.0, 0.015],
                "half_extents": [0.26, 0.17, 0.015],
                "friction": 0.35,
            },
        ],
        "bodies": [
            {
                "name": "holder",
                "position": [-0.14, 0.0, 0.056],
                "half_extents": [0.042, 0.062, 0.020],
                "density": 3000.0,
                "friction": 0.85,
            },
        ],
        "particles": [
            {
                "name": "coffee",
                "material": "milk",
                "color": COFFEE_RGB,
                "fill": {
                    "volume_ml": 16.0,
                    "emitter": {
                        "pos": [0.02, 0.0, 0.105],
                        "quaternion": nozzle_q,
                        "radius_m": 0.006,
                        "flow_ml_s": 36.0,
                    },
                },
            },
        ],
        "particle_options": {
            "sinks": [
                {
                    "name": "towel_absorb",
                    "kind": "absorb",
                    "body": "towel",
                    "capacity_ml": 12.0,
                    "rate": 10.0,
                    "contact_radius_m": 0.015,
                },
            ],
        },
        "cloth_uipc": {
            "cloths": [
                {
                    "name": "towel",
                    "size": [0.105, 0.145],
                    "cells": [8, 10],
                    "position": [-0.1925, -0.0725, 0.032],
                    "fabric": "cotton",
                    "color": [0.18, 0.34, 0.58],
                },
            ],
            "colliders": [
                {"body": "world", "shapes": ["counter"], "friction": 0.30},
                {"body": "holder", "friction": 0.90},
            ],
            "proxy_stiffness": 2000.0,
            "ground": True,
        },
        "contaminated_surfaces": [
            {
                "name": "counter_top",
                "shape": "counter",
                "region": [[-0.22, -0.14, 0.013], [0.24, 0.14, 0.017]],
                "regions": {"spill_zone": [[-0.10, -0.06, 0.013], [0.16, 0.06, 0.017]]},
                "mask": 0.0,
                "color": COFFEE_RGB,
                "absorbency": 0.45,
                "tools": [{"body": "towel", "class": "cloth", "rate": 55.0, "radius": 0.016}],
                "liquids": [{"particle": "coffee", "mode": "deposit", "rate": 420.0, "radius": 0.009}],
            },
        ],
        "lighting": {
            "key_light": True,
            "lights": [
                {"type": "point", "position": [0.25, -0.45, 0.55], "range": 3.0,
                 "color": [1.0, 0.95, 0.88], "intensity_cd": 3.5},
                {"type": "point", "position": [-0.35, 0.30, 0.45], "range": 3.0,
                 "color": [0.85, 0.92, 1.0], "intensity_cd": 1.6},
            ],
        },
    }


def annotate(rgb, phase, area_cm2, puddle_ml, stain_ml, towel_ml, cap_ml):
    from PIL import Image, ImageDraw
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle((14, 14, 700, 48), fill=(20, 24, 30))
    draw.text(
        (24, 24),
        f"{phase:<12s} | stain {area_cm2:4.1f} cm^2 | puddle {puddle_ml:4.1f} mL | counter {stain_ml:4.1f} mL | towel {towel_ml:4.1f}/{cap_ml:.0f} mL",
        fill=(245, 245, 245),
    )
    return np.asarray(img)


def run(out: Path, backend: str = "nyx_fast", width: int = 960, height: int = 540, spp: int = 16):
    import av
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    raw = build_scene()
    (out / "scene.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    cache = Path(os.environ.get("ARS_CACHE_ROOT", str(out / "cache")))
    ex = compile_scene(SceneConfig.from_dict(raw), device="cuda:0", use_cuda_graph=False, cache=cache)
    wiping = effect(ex, "wiping")
    field = next(iter(wiping.fields.values()))

    spec = renderers(os.environ)[backend]
    renderer = spec.create(ex, out / backend)
    eye = np.array([0.04, -0.46, 0.34])
    target = np.array([0.02, 0.00, 0.032])
    view = dict(
        width=width,
        height=height,
        intrinsics=dict(fx=780.0 * (width / 960.0), fy=780.0 * (width / 960.0), cx=width / 2.0, cy=height / 2.0),
        world_from_optical=look_at_matrix(eye, target),
        options=dict(spp=spp, denoise=True),
    )

    mp4_path = out / "coffee-spill-wipe.mp4"
    container = av.open(str(mp4_path), mode="w")
    stream = container.add_stream("libx264", rate=30)
    stream.width, stream.height = width, height
    stream.pix_fmt = "yuv420p"

    total_steps = 520
    keyframes = {0: "01-start.png", 136: "02-spilled.png", 216: "03-wipe-pass1.png",
                 340: "04-wipe-pass2.png", 516: "05-cleaned.png"}
    metrics = {}

    try:
        for step in range(total_steps):
            if step < 140:
                phase = "SPILL COFFEE"
                z = 0.056 + (0.0525 - 0.056) * min(1.0, step / 40.0)
                tx, ty, tz = -0.14, 0.0, z
            elif step < 290:
                phase = "WIPE PASS 1"
                u = (step - 140) / 150.0
                tx, ty, tz = -0.14 + 0.40 * u, 0.0, 0.0522
            elif step < 380:
                phase = "WIPE PASS 2"
                u = (step - 290) / 90.0
                tx, ty, tz = 0.26 - 0.36 * u, 0.055 * min(1.0, u * 3.0), 0.0522
            elif step < 470:
                phase = "WIPE PASS 3"
                u = (step - 380) / 90.0
                tx, ty, tz = -0.10 + 0.36 * u, 0.055 - 0.115 * min(1.0, u * 3.0), 0.0522
            else:
                phase = "CLEANED"
                u = (step - 470) / 50.0
                tx, ty, tz = 0.26 - 0.40 * u, -0.060 * (1.0 - u), 0.0522 + 0.04 * min(1.0, u * 2.0)

            ex.drag_rigid("holder", [float(tx), float(ty), float(tz)], LEVEL)
            ex.step()

            if step == 139:
                snap = ex.snapshot()
                lc = snap["particle_regions"]["coffee"]["lifecycle"]
                metrics["after_spill_rem"] = wiping.read()["surfaces"][0]["remaining"]
                metrics["after_spill_zone_cm2"] = field.stained_area("spill_zone") * 1e4
                metrics["after_spill_total_cm2"] = field.stained_area() * 1e4
                metrics["after_spill_emitted_ml"] = lc["emitted_ml"]
                metrics["after_spill_active_ml"] = lc["active_ml"]
                metrics["after_spill_absorbed_stain_ml"] = lc["absorbed_stain_ml"]
                metrics["after_spill_towel_ml"] = lc["absorbed_by"].get("towel", 0.0)
            if step == total_steps - 1:
                snap = ex.snapshot()
                lc = snap["particle_regions"]["coffee"]["lifecycle"]
                sink = snap["particle_sinks"]["towel_absorb"]
                metrics["after_wipe_rem"] = wiping.read()["surfaces"][0]["remaining"]
                metrics["after_wipe_zone_cm2"] = field.stained_area("spill_zone") * 1e4
                metrics["after_wipe_total_cm2"] = field.stained_area() * 1e4
                metrics["after_wipe_emitted_ml"] = lc["emitted_ml"]
                metrics["after_wipe_active_ml"] = lc["active_ml"]
                metrics["after_wipe_absorbed_stain_ml"] = lc["absorbed_stain_ml"]
                metrics["after_wipe_towel_ml"] = sink["absorbed_ml"]
                metrics["towel_capacity_ml"] = sink["capacity_ml"]
                metrics["volume_error_ml"] = abs(
                    (lc["active_ml"] + lc["absorbed_stain_ml"] + lc["absorbed_sinks_ml"]
                     + lc["evaporated_ml"] + lc["drained_ml"]) - lc["emitted_ml"]
                )

            if step % 4 == 0:
                snap = ex.snapshot()
                lc = snap["particle_regions"]["coffee"]["lifecycle"]
                sink = snap["particle_sinks"]["towel_absorb"]
                img = renderer.capture(ex.state_0, view)[0]["color"]
                area_cm2 = field.stained_area("spill_zone") * 1e4
                frame_rgb = annotate(
                    img, phase, area_cm2, lc["active_ml"], lc["absorbed_stain_ml"],
                    sink["absorbed_ml"], sink["capacity_ml"],
                )
                if step in keyframes:
                    Image.fromarray(frame_rgb).save(out / keyframes[step])
                vframe = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
                for pkt in stream.encode(vframe):
                    container.mux(pkt)

        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()
        renderer.close()
        ex.close()

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("DEMO_METRICS", json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="nyx_fast")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--spp", type=int, default=16)
    args = parser.parse_args()
    run(args.out, args.backend, args.width, args.height, args.spp)


if __name__ == "__main__":
    main()
