"""Read complete synchronized RGB-D manifests or completed command receipts."""
import hashlib
import io
from pathlib import Path
import zipfile
from ars.base.contracts.render.camera import Camera, CameraRig, SensorCamera, MAX_PIXELS, calibration, lens_row
from ars.base.contracts.validate import read_json


def read_camera_observation(path):
    """Return metadata and validated arrays; optional image dependencies load on demand."""
    import numpy as np
    from PIL import Image
    from ars.base.records.frames import read_frame
    from ars.base.contracts.protocol.commands import Command
    path = Path(path).resolve()

    def local(ref, limit=64*1024*1024):
        if not isinstance(ref, dict):
            raise ValueError('invalid camera file reference')
        name = ref.get('file')
        if not isinstance(name, str) or not name or Path(name).name != name or name in {'.', '..'}:
            raise ValueError('camera file must be a local filename')
        target = path.parent / name
        if target.is_symlink() or target.stat().st_size > limit:
            raise ValueError('camera file link or budget violation')
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref.get('sha256'):
            raise ValueError('camera file digest mismatch')
        return target, raw

    if path.stat().st_size > 1024*1024:
        raise ValueError('camera metadata budget exceeded')
    value = read_json(path)
    receipt = None
    if value.get('schema') == 'ars.command-result.v1':
        receipt = value
        command = Command.from_dict(receipt.get('command'))
        if command.name != 'observe_cameras' or receipt.get('status') != 'APPLIED' or receipt.get('recording') != 'COMPLETE':
            raise ValueError('completed observe_cameras receipt required')
        if receipt.get('request_id') != command.request_id:
            raise ValueError('camera command identity mismatch')
        data = receipt.get('data', {})
        manifest_path, raw = local(data.get('manifest'), 1024*1024)
        value = read_json(manifest_path)
        if value != {k:v for k,v in data.items() if k != 'manifest'}:
            raise ValueError('camera manifest/receipt mismatch')
        if CameraRig.from_dict(command.payload['rig']).to_dict() != value.get('rig'):
            raise ValueError('camera command rig mismatch')
        if receipt.get('frame') != value.get('frame') or receipt.get('identity') != value.get('identity'):
            raise ValueError('camera receipt/frame identity mismatch')
        clock = dict(generation=value.get('generation'), step=value.get('step'))
        if receipt.get('before') != clock or receipt.get('after') != clock or command.generation != clock['generation']:
            raise ValueError('camera capture changed command clock')
    if value.get('schema') != 'ars.camera-observation.v1' or value.get('origin') != 'worker_newton_tiled':
        raise ValueError('unsupported camera observation')
    rig = CameraRig.from_dict(value.get('rig'))
    if rig.sha256 != value.get('rig_sha256'):
        raise ValueError('camera rig digest mismatch')
    frame_ref = value.get('frame')
    frame_path, _ = local(frame_ref)
    frame = read_frame(frame_path, frame_ref)
    if frame['identity'] != value.get('identity') or (receipt and (
            frame['sequence'] != receipt.get('sequence') or frame['request_id'] != receipt.get('request_id'))):
        raise ValueError('camera state frame identity mismatch')
    state = frame['state']
    for key in ('generation', 'step', 'time_s', 'world_id', 'config_sha256'):
        if value.get(key) != state.get(key):
            raise ValueError('camera state clock/scene mismatch: ' + key)
    for key in ('generation', 'step', 'world_id'):
        if type(value.get(key)) is not int or value[key] < 0:
            raise ValueError('invalid camera clock type')
    if value['world_id'] != 0 or value.get('capture_id') != f"observation-{frame['sequence']:08d}":
        raise ValueError('camera capture/frame sequence mismatch')
    if type(value.get('time_s')) not in (float, int):
        raise ValueError('invalid camera time type')
    cameras = value.get('cameras')
    if not isinstance(cameras, dict) or set(cameras) != {c.id for c in rig.cameras}:
        raise ValueError('incomplete camera set')
    arrays = {}
    pixels = 0
    for camera in rig.cameras:
        row = cameras[camera.id]
        if isinstance(camera, SensorCamera):
            width, height = row['width'], row['height']
            if camera.mode and camera.mode != (width, height):raise ValueError('camera mode mismatch')
            k = row['intrinsics']
            values = calibration(row, dict(fx=k[0][0], fy=k[1][1], cx=k[0][2], cy=k[1][2]))
            camera = Camera(camera.id, width, height, values, camera.mount, lens=lens_row(row.get('lens')))
        pixels += camera.width*camera.height
        if pixels > MAX_PIXELS:raise ValueError('camera rig pixel budget exceeded')
        fx, fy, cx, cy = camera.calibration()
        if row.get('intrinsics') != [[fx, 0., cx], [0., fy, cy], [0., 0., 1.]] or (row.get('width'), row.get('height')) != (camera.width, camera.height):
            raise ValueError('camera intrinsics/size mismatch')
        matrix = np.asarray(row.get('world_from_optical'), dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
            raise ValueError('invalid camera world transform')
        rotation = matrix[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0) or abs(np.linalg.det(rotation)-1) > 1e-5:
            raise ValueError('camera rotation is not rigid')
        files = row.get('files')
        if lens_row(row.get('lens')) != camera.lens:
            raise ValueError('camera lens mismatch')
        if not isinstance(files, dict) or set(files) not in (({'rgb'},) if camera.lens else ({'rgb', 'depth'}, {'rgb', 'depth', 'depth_ideal'})):
            raise ValueError('incomplete camera channels')
        _, raw = local(files['rgb'])
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != 'PNG' or image.mode != 'RGB' or image.size != (camera.width, camera.height):
                raise ValueError('invalid RGB image')
            rgb = np.asarray(image, dtype=np.uint8).copy()
        images = dict(rgb=rgb, intrinsics=np.asarray(row['intrinsics']), world_from_optical=matrix)
        for channel in files.keys() - {'rgb'}:
            _, raw = local(files[channel])
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if archive.namelist() != ['depth.npy'] or archive.infolist()[0].file_size > camera.width*camera.height*4+4096:
                    raise ValueError('invalid depth archive budget or members')
            with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                depth = archive['depth']
            if depth.dtype != np.float32 or depth.shape != (camera.height, camera.width) or not np.isfinite(depth).all() or (depth < 0).any():
                raise ValueError('invalid depth pixels')
            images[channel] = depth
        arrays[camera.id] = images
    return dict(metadata=value, cameras=arrays)
