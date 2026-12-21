"""Per-frame camera estimates of a source video (evidence/video.json `cameras`): the one reader that CAM-01 and
compare_frames [N, "estimated"] share, so both accept and refuse the same files. Standard library only.

A row names its source frame by frame_id only, never by file path: the frame is the evidence/video.json `frames` row
of that number, whose sha256 names the content-addressed frame under .recon/video (sealed with the scene). The
evidence write stores canonical() rows, so the package never names an image outside it (GEN-06). A `file` key of an
older scene is read and ignored."""
import json
import math
from pathlib import Path

FORM = (
    'expected {"frames": [row, ...]}, one row per source frame, named by frame_id (the video frame number of an '
    'evidence/video.json frames row; no file path: ARS takes the image, sha256 and t_s from that row): width, height, '
    'intrinsic_matrix (3x3, pixels), camera_to_world_opencv (4x4, OpenCV axes +X right, +Y down, +Z forward). Example '
    'row: {"frame_id": 0, "width": 1920, "height": 1080, "intrinsic_matrix": [[1500, 0, 960], [0, 1500, 540], [0, 0, 1]], '
    '"camera_to_world_opencv": [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 1.5], [0, 0, 0, 1]]}')
FIELDS = ("file", "frame_id", "width", "height", "intrinsic_matrix", "camera_to_world_opencv")
IDENTITY = ("sha256", "t_s")
CANONICAL = ("frame_id", "width", "height", "intrinsic_matrix", "camera_to_world_opencv")


def _matrix(value, n):
    if (not isinstance(value, list) or len(value) != n
            or any(not isinstance(r, list) or len(r) != n for r in value)):
        raise ValueError("needs a finite 3x3 intrinsic_matrix and 4x4 camera_to_world_opencv")
    rows = [[float(x) for x in r] for r in value]
    if not all(math.isfinite(x) for r in rows for x in r):
        raise ValueError("needs a finite 3x3 intrinsic_matrix and 4x4 camera_to_world_opencv")
    return rows


def _rotation(c2w):
    r = [row[:3] for row in c2w[:3]]
    ortho = all(abs(sum(r[i][k] * r[j][k] for k in range(3)) - (i == j)) <= 1e-3 for i in range(3) for j in range(3))
    det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
           + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
    if not ortho or det <= 0:
        raise ValueError("camera_to_world_opencv rotation is not a rotation")


def read_estimates(path, frames=()):
    """{frame_id: {file, width, height, K, c2w, extra}} (K 3x3 and c2w 4x4 as float lists) of the estimates file at
    `path` (parse_estimates)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read the camera estimates file: {exc}; {FORM}")
    return parse_estimates(data, frames)


def canonical(data, frames):
    """The estimates `data` as the evidence write stores them, and the frame_ids no `frames` row (evidence/video.json
    frames) resolves: ({"frames": [rows by frame_id with CANONICAL fields only, sorted]}, [unresolved frame_id]). Rows
    without an estimate are left out; a malformed row raises parse_estimates' ValueError."""
    parsed = parse_estimates(data, frames)
    known = {r["frame"] for r in frames or () if isinstance(r, dict) and "frame" in r}
    rows = [dict(frame_id=fid, width=row["width"], height=row["height"], intrinsic_matrix=row["K"],
                 camera_to_world_opencv=row["c2w"]) for fid, row in sorted(parsed.items())]
    return {"frames": rows}, sorted(fid for fid in parsed if fid not in known)


def parse_estimates(data, frames=()):
    """{frame_id: {file, width, height, K, c2w, extra}} of parsed estimates `data`. A row with a null matrix has no
    estimate and is left out. `frames` (evidence/video.json frames rows) give each row its identity by frame_id: a
    missing sha256/t_s is taken from there, a stated one must match. Any malformed row refuses the whole file with a
    ValueError that ends with FORM."""
    rows = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"camera estimates file has no frames list; {FORM}")
    by_frame = {r["frame"]: r for r in frames or () if isinstance(r, dict) and "frame" in r}
    result = {}
    for item in rows:
        fid = item.get("frame_id") if isinstance(item, dict) else None
        try:
            if type(fid) is not int:
                raise ValueError("frame_id must be an integer")
            if item.get("intrinsic_matrix") is None or item.get("camera_to_world_opencv") is None:
                continue
            K, c2w = _matrix(item["intrinsic_matrix"], 3), _matrix(item["camera_to_world_opencv"], 4)
            if K[0][0] <= 0 or K[1][1] <= 0:
                raise ValueError("intrinsic_matrix fx and fy must be positive")
            _rotation(c2w)
            width, height = item.get("width"), item.get("height")
            if type(width) is not int or type(height) is not int or width < 1 or height < 1:
                raise ValueError("width and height must be positive integers")
            if fid in result:
                raise ValueError("duplicate frame_id")
            extra = {k: v for k, v in item.items() if k not in FIELDS}
            source = by_frame.get(fid, {})
            for key in IDENTITY:
                if key in source:
                    if key in extra and extra[key] != source[key]:
                        raise ValueError(f"{key} differs from evidence/video.json frames (camera frame identity "
                                         "mismatch); leave it out and ARS takes it from there")
                    extra[key] = source[key]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"frame {fid} estimate: {exc}; {FORM}")
        result[fid] = dict(file=str(item.get("file", "")), width=width, height=height, K=K, c2w=c2w, extra=extra)
    return result
