"""NYX engine worker: ``<render_python> nyx_engine.py job.json`` (gs-nyx env; needs torch, gs_nyx, numpy, PIL).

Self-contained on purpose (no recon imports): the Nyx env is not the ARS env. The job is written by
recon/render.py; geometry arrives as OBJ files in world (Z-up) coordinates, the inspection sun, sky and sensor
already in Nyx units (recon/rendering/lights.py). Writes one sRGB PNG per camera and ``result.json`` next to the job.

Nyx only renders centred square-pixel pinholes, so each camera is rendered as a larger centred view covering
the requested frustum and then resampled (in linear light) onto the requested K.
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch  # must precede gs_nyx (access violation otherwise)
from gs_nyx import nyx_py_renderer as npr, nyx_py_sdk as nps
from gs_nyx.nyx_external_memory import NyxExternalMemoryImporter
from PIL import Image

# This worker runs under the standalone Nyx interpreter.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "world/render/nyx"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from ars.base.process.watched import emit_progress
from nyx_device import select_adapter
from nyx_material import nyx_material  # sibling module, a copy of ars/world/render/nyx/materials.py

MAX_SIDE = 4096
# Fields every effective material has (base.contracts.render.appearance.DEFAULTS; bundle.materials sets the rest).
MATERIAL_DEFAULTS = {"alpha": 1.0, "alpha_mode": "opaque", "alpha_cutoff": 0.5, "emission_color": [0.0, 0.0, 0.0],
                     "emission_strength": 0.0, "double_sided": False, "normal_scale": 1.0, "occlusion_strength": 1.0,
                     "transmission": 0.0, "ior": 1.5}


def _mat_to_quat_wxyz(R):
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = ((R[2, 1] - R[1, 2]) / s, .25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, .25 * s, (R[1, 2] + R[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, .25 * s)
    return list(q)


def _vec(v):
    return nps.float3(*map(float, v))


def _zup(v):
    return nps.float3_z_up_to_y_up_a(_vec(v))


def write_constant_hdr(path, rgb, w=64, h=32):
    """Radiance RGBE file with one constant colour."""
    m = max(rgb)
    if m < 1e-32:
        px = bytes(4)
    else:
        e = math.frexp(m)[1]
        s = 256.0 / (2 ** e)
        px = bytes([min(255, int(c * s)) for c in rgb] + [e + 128])
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {h} +X {w}\n".encode())
        f.write(px * (w * h))


def render_plan(cam):
    """Centred render (width, height, focal) covering the requested pinhole, and the PIL box mapping back."""
    W, H = cam["width"], cam["height"]
    K = np.asarray(cam["K"], dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    tx = max(cx + 0.5, W - 0.5 - cx) / fx
    ty = max(cy + 0.5, H - 0.5 - cy) / fy
    f = max(fx, fy)
    f = min(f, MAX_SIDE / 2 / max(tx, ty))
    rw, rh = 2 * int(math.ceil(f * tx)), 2 * int(math.ceil(f * ty))
    box = (rw / 2 + f * (-0.5 - cx) / fx, rh / 2 + f * (-0.5 - cy) / fy,
           rw / 2 + f * (W - 0.5 - cx) / fx, rh / 2 + f * (H - 0.5 - cy) / fy)
    return rw, rh, f, box


def _srgb_to_linear(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def resample(img_u8, box, W, H):
    """Crop/resize an sRGB uint8 render in linear light (exact identity when the box is the whole image)."""
    rh, rw = img_u8.shape[:2]
    if (W, H) == (rw, rh) and np.allclose(box, (0, 0, rw, rh), atol=1e-6):
        return img_u8
    lin = _srgb_to_linear(img_u8.astype(np.float64) / 255.0).astype(np.float32)
    out = [np.asarray(Image.fromarray(lin[..., c], mode="F").resize((W, H), Image.Resampling.BICUBIC, box=box))
           for c in range(3)]
    return (np.round(_linear_to_srgb(np.stack(out, -1)) * 255.0)).astype(np.uint8)


class Scene:
    def __init__(self, job, folder):
        self.imports, self.views, self.notes = [], {}, {}
        meshes, cams = job["meshes"], job["cameras"]
        self.plans = [render_plan(c) for c in cams]
        nps.startup()
        scene = nps.SceneAsset()
        scene.rootFolder = folder.as_posix() + "/"
        scene.instance_resize(len(meshes))
        self.uuids = []
        for slot, mesh in enumerate(meshes):
            ia = scene.get_instance(slot)
            ia.uuid = nps.generate_uuid()
            self.uuids.append(ia.uuid)
            ia.name = f"inst_{slot}"
            ia.position, ia.rotation = _vec((0, 0, 0)), nps.quaternion(0, 0, 0, 1)
            ia.type, ia.mesh_uri, ia.convertAxis = nps.EInstanceType.Mesh, Path(mesh["obj"]).as_posix(), True
            ia.scale = _vec((1.0, 1.0, 1.0))
            # ars.render-appearance.v2 material fields; the OBJ carries the texture coordinates.
            m, notes = nyx_material(nps, {**MATERIAL_DEFAULTS, **mesh["material"]}, mode="RefPathTracer", exposure_ev=None)
            for field, reason in notes.items():
                self.notes.setdefault((field, reason), []).append(slot)
            ia.matOverride = m
            scene.set_instance(slot, ia)
        scene.camera_resize(len(cams))
        for i, (cam, (rw, rh, f, _)) in enumerate(zip(cams, self.plans)):
            ca = scene.get_camera(i)
            ca.uuid = nps.generate_uuid()
            prof = nps.CameraProfileAsset()
            prof.set_fov_y(2 * math.atan(rh / (2 * f)))
            prof.sensor.sensorResolutionY = rh
            prof.colorManagement.toneMapper = nps.EToneMapper.Off
            for key, val in job["sensor"].items():
                if key == "aperture":
                    prof.lens.aperture.apertureFStops = val
                else:
                    setattr(prof.sensor.exposure, key, val)
            pp = folder / f"profile-{i}.json"
            nps.export_camera_profile_file(pp.as_posix(), prof)
            ca.cameraProfileURI = pp.as_posix()
            ca.resolution = nps.uint2(rw, rh)
            ca.nearPlane, ca.farPlane = float(cam["clip_start"]), float(cam["clip_end"])
            ca.spp, ca.denoise, ca.antiAliasing = int(job["samples"]), bool(job["denoise"]), nps.EAntiAliasing.Off
            scene.set_camera(i, ca)
        sun = job["sun"]
        scene.light_resize(1)
        la = scene.get_light(0)
        la.uuid, la.color, la.shadow = nps.generate_uuid(), _vec(sun["color"]), True
        la.type, la.directional_direction = nps.ELightType.Directional, _zup(sun["direction"])
        la.intensity, la.unit = float(sun["intensity"]), getattr(nps.ELightUnit, sun["unit"])
        scene.set_light(0, la)
        texture = folder / "env_constant.hdr"
        write_constant_hdr(texture, job["sky"])
        scene.env_map_resize(1)
        ea = scene.get_env_map(0)
        ea.uuid, ea.texture = nps.generate_uuid(), Path(texture).as_posix()
        ea.multiplier, ea.rotation = 1.0, 0.0
        scene.set_env_map(0, ea)
        sp = folder / "nyx_scene.json"
        nps.export_scene_file(sp.as_posix(), scene)
        self.renderer = npr.NyxRenderer()
        params = npr.BridgeStartupParams()
        params.openWindow = False
        params.maxViewportWidth = max(p[0] for p in self.plans)
        params.maxViewportHeight = max(p[1] for p in self.plans)
        params.renderMode = npr.ERenderMode.RefPathTracer
        params.devicePickOptions.strategy = nps.EPickStrategy.AdapterID
        params.devicePickOptions.data = select_adapter(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        self.renderer.startup(params)
        self.importer = NyxExternalMemoryImporter.create(self.renderer.device_identity(),
                                                         self.renderer.external_memory_handle_type())
        desc = npr.BridgeSceneDesc()
        desc.reference_resize(len(meshes))
        for slot, uuid in enumerate(self.uuids):
            ref = desc.get_reference(slot)
            ref.targetUUID, ref.nodeName = uuid, f"inst_{slot}"
            desc.set_reference(slot, ref)
        if not self.renderer.load_scene(scene, desc):
            raise RuntimeError("Nyx scene load failed")
        if not self.renderer.set_env_map(0):
            raise RuntimeError("Nyx environment map failed to load")
        n, c = len(meshes), len(cams)
        for name, shape in (("CamPos", (1, c, 3)), ("CamRot", (1, c, 4)), ("RigidGeomPos", (1, n, 3)), ("RigidGeomRot", (1, n, 4))):
            imp = self.importer.import_buffer(self.renderer.export_buffer(getattr(npr.EBridgeBuffer, name)))
            self.imports.append(imp)
            self.views[name] = imp.tensor(shape, torch.float32)
            self.views[name].zero_()
        imp = self.importer.import_buffer(self.renderer.export_buffer(npr.EBridgeBuffer.CameraColor))
        self.imports.append(imp)
        color = imp.tensor((int(self.renderer.color_output_size()),), torch.uint8)
        self.images = []
        for i, (rw, rh, _, _) in enumerate(self.plans):
            off, _ = self.renderer.color_slot(i)
            self.images.append(torch.as_strided(color, (rh, rw, 3), (rw * 3, 3, 1), storage_offset=off))
        dev = self.importer.torch_device
        self.views["RigidGeomRot"][0, :, 0] = 1.0  # identity wxyz; geometry is already in world coordinates
        for i, cam in enumerate(cams):
            gl = np.array(cam["c2w"], dtype=np.float64)
            gl[:3, :3] = gl[:3, :3] @ np.diag([1.0, -1.0, -1.0])
            self.views["CamPos"][0, i] = torch.tensor(gl[:3, 3], dtype=torch.float32, device=dev)
            self.views["CamRot"][0, i] = torch.tensor(_mat_to_quat_wxyz(gl[:3, :3]), dtype=torch.float32, device=dev)

    def render(self):
        self.renderer.update()
        self.importer.synchronize()
        self.renderer.update_scene()
        if not self.renderer.render_batch():
            raise RuntimeError("Nyx render_batch failed")
        self.importer.synchronize()  # the colour buffer is shared GPU memory; read it only after the batch finished
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return [im.cpu().numpy().copy() for im in self.images]

    def close(self):
        self.importer.synchronize()
        self.views.clear()
        self.images = []
        for imp in self.imports:
            imp.release()
        self.importer.close()
        # gs-nyx 0.1.9 aborts the process at exit (0xC0000409) when SDK asset wrappers outlive shutdown();
        # __init__ keeps none, and collecting cycles makes sure.
        gc.collect()
        self.renderer.shutdown()


def main(job_path):
    job_path = Path(job_path).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    folder = job_path.parent
    started = time.monotonic()
    t0 = time.time()
    scene = Scene(job, folder)
    for (field, reason), slots in sorted(scene.notes.items()):
        print(f"NYX material: {field}: {reason} ({len(slots)} mesh(es))", file=sys.stderr)
    t1 = time.time()
    # A batch that runs longer than about 2 s of GPU time comes back all black with an ok status (Windows GPU
    # watchdog); rendering again in this process gives the same result, so the caller retries with fewer samples.
    images = scene.render()
    t2 = time.time()
    scene.close()
    outputs = []
    for cam, img, (rw, rh, f, box) in zip(job["cameras"], images, scene.plans):
        out = resample(img, box, cam["width"], cam["height"])
        Image.fromarray(out).save(cam["out"])
        emit_progress("frame", len(outputs) + 1, len(images), started)
        outputs.append({"name": cam["name"], "out": cam["out"], "render_size": [rw, rh], "render_focal": f,
                        "black": bool(img.max() == 0)})
    result = {"ok": True, "build_s": round(t1 - t0, 3), "render_s": round(t2 - t1, 3), "samples": job["samples"], "cameras": outputs}
    (folder / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1])
