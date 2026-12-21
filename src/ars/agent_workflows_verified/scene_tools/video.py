"""Build-tier video sampling and colour picking; all returned fields and images carry the image-any tag."""
import bisect
from fractions import Fraction
import json
import math
from pathlib import Path

import av
from PIL import Image, ImageDraw, __version__ as pillow_version

from ars.agent_workflows_verified.scene_tools.lib import sha256_bytes, sha256_file, srgb_to_linear
from ars.agent_workflows_verified.scene_tools.rendering.nyx_material import WHITE_NIT
from ars.agent_workflows_verified.scene_tools.workspace import ReconError, dump_json

# Sampled frames are stored once, as JPEG q95 without chroma subsampling (colour picks move < 0.02 albedo vs PNG).
FRAME_ENCODING = {"format": "JPEG", "quality": 95, "subsampling": 0}


def _timestamps(source):
    with av.open(str(source)) as container:
        if not container.streams.video:
            return []
        stream = container.streams.video[0]
        if "mp4" in container.format.name.split(",") and stream.codec_context.name == "h264":
            # AVC samples carry one access unit each; sort B-frame PTS into presentation order.
            pts = sorted(p.pts for p in container.demux(stream) if p.size and p.pts is not None and not p.is_discard)
            if pts and len(pts) == stream.frames:
                return [(p - pts[0]) * stream.time_base for p in pts]
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        # Other containers/codecs can pack multiple pictures per packet or omit packet PTS.
        stream.thread_count = 2
        stamps = [frame.pts * frame.time_base for frame in container.decode(stream)]
        return [t - stamps[0] for t in stamps]


def _crop_percent(text):
    message = "crop requires x0,y0,x1,y1 in percent with 0 <= x0 < x1 <= 100 and 0 <= y0 < y1 <= 100"
    try:
        x0, y0, x1, y1 = map(float, text.split(","))
    except ValueError:
        raise ReconError(message) from None
    if not (0 <= x0 < x1 <= 100 and 0 <= y0 < y1 <= 100):
        raise ReconError(message)
    return x0, y0, x1, y1


def frames(ws, video, *, t0=None, t1=None, f0=None, f1=None, crop=None, count=None, step_s=None, max_side=1280, out=None):
    """Sample nearest frames within inclusive [t0, t1]; ties choose earlier, duplicates collapse.

    Times are presentation timestamps relative to the first decoded frame, not frame/fps.
    Frames live under .recon/video; the index records their hashes. With `out` the folder
    goes under that directory and the workspace records nothing (a delegated worker's sandbox writes only its own
    `.agent/`); its index.json still holds every hash.
    """
    inputs = ws.config["inputs"]
    root = Path(inputs["root"]).resolve()
    source = (root / video).resolve()
    if not source.is_relative_to(root):
        raise ReconError("video must be inside recon inputs")
    name = source.relative_to(root).as_posix()
    digest = inputs["files"].get(name)
    if not digest or sha256_file(source) != digest:
        raise ReconError("video missing from manifest or sha256 changed")
    if (count is None) == (step_s is None) or (count is not None and count < 1) or (step_s is not None and step_s <= 0):
        raise ReconError("choose a positive count or step-s")
    if f0 is not None or f1 is not None:
        if t0 is not None or t1 is not None:
            raise ReconError("choose frame bounds or time bounds")
        if f0 is None or f1 is None or not 0 <= f0 <= f1:
            raise ReconError("give both --f0 and --f1 with 0 <= f0 <= f1")
    t0 = 0 if t0 is None else t0
    if t0 < 0 or (t1 is not None and t1 < t0) or max_side < 1:
        raise ReconError("need 0 <= t0 <= t1 and positive max-side")
    box = _crop_percent(crop) if crop is not None else None
    times = _timestamps(source)
    if not times:
        raise ReconError("video has no frames")
    if f0 is not None:
        if f1 >= len(times):
            raise ReconError(f"--f1 exceeds last frame {len(times) - 1}")
        lo, hi = f0, f1 + 1
        start, end = times[f0], times[f1]
    else:
        start = Fraction(str(t0))
        end = times[-1] if t1 is None else Fraction(str(t1))
        lo, hi = bisect.bisect_left(times, start), bisect.bisect_right(times, end)
    if lo == hi:
        raise ReconError("no video frames in requested range")
    if count is not None:
        targets = [start + (end - start) * i / max(1, count - 1) for i in range(count)]
    else:
        step = Fraction(str(step_s))
        targets = [start + i * step for i in range(int((end - start) // step) + 1)]
    selected = set()
    for target in targets:
        right = bisect.bisect_left(times, target, lo, hi)
        choices = [i for i in (right - 1, right) if lo <= i < hi]
        selected.add(min(choices, key=lambda i: (abs(times[i] - target), i)))
    params = {"t0": float(start), "t1": float(end), "count": count, "step_s": step_s, "max_side": max_side}
    if step_s is not None:
        selected.add(hi - 1)
        params["include_end"] = True
    if box:
        params["crop_percent"] = box
    if f0 is not None:
        params.update(f0=f0, f1=f1)
    provenance = {"video": {"file": name, "sha256": digest}, "manifest_sha256": inputs["manifest_sha256"],
                  "sampling": params, "decoder": {"av": av.__version__, "pillow": pillow_version,
                  "libraries": {k: list(v) for k, v in sorted(av.library_versions.items())}},
                  "encoding": FRAME_ENCODING}
    key = sha256_bytes(json.dumps(provenance, sort_keys=True).encode())
    output = (ws.meta_dir / "video" if out is None else Path(out)) / key
    output.mkdir(parents=True, exist_ok=True)
    rows, cameras = [], []
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        reformatter = av.video.reformatter.VideoReformatter()
        last = max(selected)
        for number, frame in enumerate(container.decode(stream)):
            if number not in selected:
                continue
            plane = reformatter.reformat(frame, format="rgb24").planes[0]
            image = Image.frombytes("RGB", (plane.width, plane.height), plane, "raw", "RGB", plane.line_size, 1)
            if box:
                x0, y0, x1, y1 = box
                image = image.crop((math.floor(image.width * x0 / 100), math.floor(image.height * y0 / 100),
                                    math.ceil(image.width * x1 / 100), math.ceil(image.height * y1 / 100)))
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            filename = f"frame_{number:06d}.jpg"
            path = output / filename
            image.save(path, **FRAME_ENCODING)
            frame_sha = sha256_file(path)
            rows.append({"frame": number, "t_s": float(times[number]), "sha256": frame_sha,
                         "w": image.width, "h": image.height, "file": filename})
            cameras.append({"frame_id": number, "file": filename, "width": image.width, "height": image.height,
                            "intrinsic_matrix": None, "camera_to_world_opencv": None,
                            "t_s": float(times[number]), "sha256": frame_sha, "video_sha256": digest})
            if number == last:
                break
    index = {"schema": "scene-recon.video.v1", "tags": {"*": "image-any"}, **provenance, "frames": rows}
    dump_json(output / "index.json", index)
    dump_json(output / "cameras.json", {"tags": {"*": "image-any"}, "video": provenance["video"], "frames": cameras})
    if out is not None:
        return output / "index.json"
    blobs = {name: ws.blob((output / name).read_bytes()) for name in ("index.json", "cameras.json")}
    ws.append({"kind": "video.frames", "status": "ok", "tags": {"*": "image-any"}, **provenance,
               "index": (output / "index.json").relative_to(ws.root).as_posix(), "blob_refs": blobs})
    return output / "index.json"


def strip(ws, video, *, t0=0, t1=None, crop=None, count=12, max_side=256, out=None):
    """Create a timestamped JPEG overview from deterministically sampled thumbnails (image-any); `out` as in frames."""
    index_path = frames(ws, video, t0=t0, t1=t1, count=count, crop=crop, max_side=max_side, out=out)
    index = json.loads(index_path.read_bytes())
    rows = index["frames"]
    columns = min(4, len(rows))
    width, height = max(r["w"] for r in rows), max(r["h"] for r in rows)
    sheet = Image.new("RGB", (columns * width, ((len(rows) + columns - 1) // columns) * (height + 24)), "#202020")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x, y = (i % columns) * width, (i // columns) * (height + 24)
        with Image.open(index_path.parent / row["file"]) as image:
            sheet.paste(image, (x, y))
        draw.text((x + 4, y + height + 4), f'{row["t_s"]:.3f}s  #{row["frame"]}', fill="white")
    path = index_path.parent / "strip.jpg"
    sheet.save(path, format="JPEG", quality=90, subsampling=0, optimize=False, progressive=False)
    if out is not None:
        return path
    ws.append({"kind": "video.strip", "status": "ok", "tags": {"*": "image-any"}, "video": index["video"],
               "strip": path.relative_to(ws.root).as_posix(), "sha256": sha256_file(path),
               "blob_refs": {"index": ws.blob(index_path.read_bytes())}})
    return path


WHITE_ALBEDO = 0.78  # a white reference in a photo (paper, painted wall, white plastic): ~0.75-0.85 linear albedo
# ARS display white: an albedo-1 surface under this illuminance (pi * WHITE_NIT) shows as linear 1 at exposure_ev 0.
DISPLAY_WHITE_LUX = math.pi * WHITE_NIT
CLIPPED = 250  # 8-bit median at or above which a channel is taken as clipped
COLOUR_TAGS = {field: "image-any" for field in ("image", "white", "white.box", "white.srgb", "white.clipped", "white_albedo",
                                                 "lux", "exposure_ev", "objects", "objects.*", "objects.*.box",
                                                 "objects.*.srgb", "objects.*.albedo", "objects.*.clipped", "notes")}


def _box(text):
    try:
        parts = [int(round(float(v))) for v in str(text).split(",")]
    except ValueError:
        raise ReconError(f"box {text!r}: x0,y0,x1,y1 pixel numbers") from None
    if len(parts) != 4 or parts[2] <= parts[0] or parts[3] <= parts[1] or min(parts) < 0:
        raise ReconError(f"box {text!r}: x0,y0,x1,y1 pixels with x1 > x0 and y1 > y0")
    return parts


def _median(pixels, box, label):
    import numpy as np
    x0, y0, x1, y1 = box
    patch = pixels[y0:y1, x0:x1]
    if patch.size == 0 or x1 > pixels.shape[1] or y1 > pixels.shape[0]:
        raise ReconError(f"{label} box {box} is outside the {pixels.shape[1]}x{pixels.shape[0]} image")
    median = np.median(patch.reshape(-1, 3), axis=0)
    return median / 255.0, bool((median >= CLIPPED).any())


def colour(image, white, regions, *, lux=DISPLAY_WHITE_LUX, white_albedo=WHITE_ALBEDO):
    """Albedo of objects in a source frame against a white reference in the same frame (image-any).

    ``white`` and each ``regions`` value are pixel boxes (x0, y0, x1, y1; text "x0,y0,x1,y1" or 4 numbers) on one lit
    surface; the per-channel median is used. Per object and channel:
    albedo = white_albedo * srgb_to_linear(object) / srgb_to_linear(white), a linear base_color for a look file
    (this cancels the light colour and level of the frame). ``exposure_ev`` = log2(srgb_to_linear(white) mean /
    (white_albedo * lux / DISPLAY_WHITE_LUX)): the view.exposure_ev at which the white reference, lit by ``lux`` in
    the scene, renders as bright as in the frame (before tone mapping). Clipped channels give upper bounds only."""
    import numpy as np
    with Image.open(image) as source:
        pixels = np.asarray(source.convert("RGB"), dtype=np.float64)
    if not regions:
        raise ReconError("give at least one object region")
    if not 0 < white_albedo <= 1 or lux <= 0:
        raise ReconError("need 0 < white_albedo <= 1 and lux > 0")
    white_box = _box(",".join(map(str, white)) if not isinstance(white, str) else white)
    white_srgb, white_clipped = _median(pixels, white_box, "white")
    white_linear = np.maximum(srgb_to_linear(white_srgb), 1e-4)
    notes = []
    if white_srgb.max() < 0.2:
        notes.append("white reference is darker than 0.2 sRGB: pick a brighter white surface")
    if white_clipped:
        notes.append("white reference is clipped: albedos come out too high and exposure_ev too low")
    objects = {}
    for name, box in regions.items():
        box = _box(",".join(map(str, box)) if not isinstance(box, str) else box)
        srgb, clipped = _median(pixels, box, name)
        albedo = np.clip(white_albedo * srgb_to_linear(srgb) / white_linear, 0.0, 1.0)
        objects[name] = {"box": box, "srgb": [round(float(c), 4) for c in srgb],
                         "albedo": [round(float(c), 4) for c in albedo], "clipped": clipped}
        if clipped:
            notes.append(f"{name}: clipped channel; its albedo is an upper bound")
    exposure = math.log2(float(white_linear.mean()) / (white_albedo * lux / DISPLAY_WHITE_LUX))
    return {"tags": COLOUR_TAGS, "image": str(image),
            "white": {"box": white_box, "srgb": [round(float(c), 4) for c in white_srgb], "clipped": white_clipped},
            "white_albedo": white_albedo, "lux": round(float(lux), 4), "exposure_ev": round(exposure, 3),
            "objects": objects, "notes": notes}
