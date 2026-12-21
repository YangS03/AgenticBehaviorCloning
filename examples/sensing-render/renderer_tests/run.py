"""Headless Newton/Nyx tabletop example; generated files stay outside the checkout."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
import uuid

sys.dont_write_bytecode = True
EXAMPLE = Path(__file__).resolve().parent
HDR = EXAMPLE.parents[2] / 'content' / 'environments' / 'lebombo_2k.hdr'  # shared render environments
HDR_SHA256 = 'd9581004963990b0e740e26f6468b87903bc2b79c1efd54adfbac985fbf7ec1b'


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['newton', 'nyx', 'both'], default='both')
    parser.add_argument('--renderer', choices=['fast', 'reference'], default='reference')
    parser.add_argument('--width', type=positive, default=960)
    parser.add_argument('--height', type=positive, default=680)
    parser.add_argument('--spp', type=positive, default=128)
    parser.add_argument('--cameras', type=int, choices=[1, 2], default=2)
    parser.add_argument('--denoise', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--benchmark-frames', type=int, default=0)
    parser.add_argument('--lamp-power', type=float, default=90., help='Nyx spot intensity in candela')
    parser.add_argument('--hdr-power', type=float, default=1.1)
    parser.add_argument('--hdr-rotation', type=float, default=135., help='degrees')
    parser.add_argument('--hdri', type=Path, default=HDR)
    parser.add_argument('--repo-root', type=Path, default=EXAMPLE.parents[2])
    external = Path(os.environ.get('LOCALAPPDATA', Path.home()/'.cache'))/'AgenticReal2Sim'/'renderer-tests'
    parser.add_argument('--output-root', type=Path, default=external)
    parser.add_argument('--launch-record', type=Path, help='launch-runtime record written by Start.ps1')
    args = parser.parse_args()
    if args.benchmark_frames < 0 or args.width*args.height > 4096*4096:
        parser.error('benchmark frames must be nonnegative; image size must not exceed 16 megapixels')
    if not all(__import__('math').isfinite(x) for x in (args.lamp_power, args.hdr_power, args.hdr_rotation)):
        parser.error('lighting values must be finite')
    if min(args.lamp_power, args.hdr_power) < 0:
        parser.error('lighting power must be nonnegative')
    if args.backend != 'newton' and not args.device.startswith('cuda'):
        parser.error('Nyx requires a CUDA model on the same NVIDIA GPU')
    args.repo_root = args.repo_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.output_root.is_relative_to(args.repo_root) or args.output_root.is_relative_to(EXAMPLE):
        parser.error('--output-root must be outside the checkout and example directory')
    if not (args.repo_root/'src/ars/world/render/newton_warp/tiled.py').is_file():
        parser.error('--repo-root must point to an AgenticReal2Sim checkout')
    if args.launch_record is not None:
        args.launch_record = args.launch_record.resolve()
        if not args.launch_record.is_file():
            parser.error('launch record not found: '+str(args.launch_record))
    args.hdri = args.hdri.resolve()
    if args.backend != 'newton' and not args.hdri.is_file():
        parser.error('HDR file not found: '+str(args.hdri))
    return args


def configure_nyx(scene, folder, args):
    from gs_nyx import nyx_py_sdk as sdk
    from nyx_adapter import sdk_vec
    scene.env_map_resize(1)
    env = scene.get_env_map(0)
    env.uuid = sdk.generate_uuid()
    env.texture = args.hdri.as_posix()
    env.multiplier, env.rotation = args.hdr_power, args.hdr_rotation
    scene.set_env_map(0, env)
    scene.light_resize(1)
    light = scene.get_light(0)
    light.uuid, light.type = sdk.generate_uuid(), sdk.ELightType.Spot
    # Below the bulb bottom (1.486 m), avoiding self-occlusion by its opaque mesh.
    light.spot_position = sdk.float3_z_up_to_y_up_a(sdk_vec((-.43, .17, 1.475)))
    light.spot_direction = sdk.float3_z_up_to_y_up_a(sdk_vec((0, 0, -1)))
    light.spot_innerAngle, light.spot_outerAngle, light.spot_range = 30., 67., 4.
    light.color = sdk_vec((1., .68, .34))
    light.intensity, light.unit, light.shadow = args.lamp_power, sdk.ELightUnit.Candela, True
    scene.set_light(0, light)
    for i in range(scene.camera_size()):
        camera = scene.get_camera(i)
        profile = sdk.CameraProfileAsset()
        if not sdk.import_camera_profile_file(camera.cameraProfileURI, profile):
            raise RuntimeError('Could not read exported camera profile')
        profile.colorManagement.toneMapper = sdk.EToneMapper.ACES_1_3
        sdk.export_camera_profile_file(camera.cameraProfileURI, profile)


def source_identity(args):
    """Return the imported ARS identity; None (after printing why) unless it is the checkout's current source."""
    tool_path = args.repo_root/'tools/launch/ars_runtime.py'
    if not tool_path.is_file():
        print('run.py: missing '+str(tool_path), file=sys.stderr)
        return None
    spec = importlib.util.spec_from_file_location('ars_launch_runtime', tool_path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    import ars
    from ars.app.runtime.session.process import package_digest
    imported = dict(file=str(Path(ars.__file__).resolve()), package_digest=package_digest())
    checkout = tool.checkout_identity(args.repo_root)
    record = json.loads(args.launch_record.read_text(encoding='utf-8')) if args.launch_record else None
    problems = []
    if imported['package_digest'] != checkout['package_digest']:
        problems.append(f"imported ars {imported['file']} (package digest {imported['package_digest']}) is not "
                        f"the current source of {args.repo_root} ({checkout['package_digest']})")
    if record is not None and (record.get('source', {}).get('package_digest') != imported['package_digest']
                               or not Path(imported['file']).is_relative_to(record['source']['snapshot'])):
        problems.append('imported ars does not belong to launch record '+str(args.launch_record))
    if problems:
        print('run.py: '+'; '.join(problems)+'. Start the example with Start.ps1, which prepares a runtime '
              'from the current checkout.', file=sys.stderr)
        return None
    return dict(imported=imported, checkout=checkout,
                launch_record=None if record is None else str(args.launch_record), launch_runtime=record)


def main():
    args = arguments()
    # The example directory provides scene and nyx_adapter; ars comes from the runtime prepared by Start.ps1.
    sys.path.insert(0, str(EXAMPLE))
    identity = source_identity(args)
    if identity is None:
        return 2
    root = args.output_root
    for name in ('runs', 'cache', 'tmp'):
        (root/name).mkdir(parents=True, exist_ok=True)
    os.environ['TEMP'] = os.environ['TMP'] = str(root/'tmp')
    os.environ['ARS_CACHE_ROOT'] = str(root/'cache')
    out = root/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    out.mkdir(exist_ok=False)
    print('Output: '+str(out), flush=True)
    # Native loaders may write diagnostics relative to cwd.
    os.chdir(out)
    report = dict(status='RUNNING', parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, checks={})
    report['source_identity'] = identity
    adapter = None
    try:
        import numpy as np
        import warp as wp
        from PIL import Image, ImageDraw
        import ars.world.render.cameras as camera_math
        import ars.world.render.newton_warp.tiled as tiled
        from ars.base.contracts.render.camera import Camera, CameraMount
        from scene import build_scene
        report['ars_tiled'] = str(Path(tiled.__file__).resolve())
        report['ars_tiled_sha256'] = hashlib.sha256(Path(tiled.__file__).read_bytes()).hexdigest()
        report['versions'] = {p:importlib.metadata.version(p) for p in ('newton','warp-lang','numpy','trimesh','pillow')}
        report['example_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in EXAMPLE.glob('*.py')}
        wp.config.kernel_cache_dir = str(root/'cache'/'warp')
        wp.init()
        model,state,specs,names = build_scene(out, args.device, args.lamp_power)
        report['shapes'],report['shape_names'] = model.shape_count,names
        cameras = []
        for name,eye,target in [('hero',(1.9,-3.25,2.15),(0,0,1.02)),('detail',(.9,-2.35,1.70),(-.02,.04,1.18))][:args.cameras]:
            optical = camera_math.look_at_matrix(eye,target)
            pose = camera_math.xform_from_matrix(optical)
            f = args.height/(2*np.tan(np.radians(39)/2))
            camera = Camera(name,args.width,args.height,(f,f,(args.width-1)/2,(args.height-1)/2),CameraMount('world',tuple(pose[:3]),tuple(pose[3:])))
            cameras.append((camera,optical))
        def digest():
            return {k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in vars(state).items() if isinstance(v,wp.array)}
        before = digest()
        renderers = {}
        if args.backend in ('nyx','both'):
            from gs_nyx import nyx_py_renderer as npr
            from nyx_adapter import NyxAdapter
            report['versions'].update({p:importlib.metadata.version(p) for p in ('gs-nyx','torch')})
            hdr_hash = hashlib.sha256(args.hdri.read_bytes()).hexdigest()
            report['hdr_sha256'] = hdr_hash
            if args.hdri == (HDR).resolve() and hdr_hash != HDR_SHA256:
                raise ValueError('Bundled HDR hash mismatch')
            adapter = NyxAdapter(SimpleNamespace(model=model,model_bindings=[]),cameras,out/'nyx-scene',spp=args.spp,material_specs=specs,scene_setup=lambda scene,folder:configure_nyx(scene,folder,args),denoise=args.denoise,render_mode=npr.ERenderMode.RefPathTracer if args.renderer=='reference' else npr.ERenderMode.FastPathTracer)
            renderers['nyx'] = lambda views:{k:dict(rgb=v) for k,v in adapter.render(state,views).items()}
        if args.backend in ('newton','both'):
            renderers['newton'] = lambda views:tiled.render_many(model,state,views)
        captured = {}
        for backend,render in renderers.items():
            for _ in range(2):
                captured[backend] = render(cameras)
            for name,data in captured[backend].items():
                rgb = data['rgb']
                report['checks'][backend+'_'+name+'_rgb'] = bool(rgb.dtype==np.uint8 and rgb.shape==(args.height,args.width,3) and rgb.std()>1.)
                Image.fromarray(rgb).save(out/f'{name}-{backend}.png')
                if 'depth' in data:
                    np.save(out/f'{name}-depth.npy',data['depth'])
                    report['checks'][name+'_depth'] = bool(np.isfinite(data['depth']).all() and (data['depth']>=0).all() and (data['depth']>0).any())
            if args.benchmark_frames:
                for _ in range(8):
                    render(cameras)
                measured = []
                for frame in range(args.benchmark_frames):
                    tick = time.perf_counter()
                    moving = []
                    for camera,pose in cameras:
                        pose = pose.copy()
                        pose[0,3] += .025*np.sin(frame*.07)
                        moving.append((camera,pose))
                    render(moving)
                    measured.append(time.perf_counter()-tick)
                samples = np.asarray(measured)
                report.setdefault('benchmark',{})[backend] = dict(frames=len(samples),warmup_frames=10,average_fps=float(1/samples.mean()),p95_ms=float(1000*np.percentile(samples,95)),frame_seconds=measured,scope='camera motion + render + CPU readback; excludes physics, encoding, network, disk and startup; Newton includes depth and recreates its sensor per call')
        report['checks']['state_preserved'] = before==digest()
        if len(captured)==2:
            board = Image.new('RGB',(args.width*2,(args.height+28)*len(cameras)),'#20252c')
            draw = ImageDraw.Draw(board)
            for row,(camera,_) in enumerate(cameras):
                for column,backend in enumerate(('newton','nyx')):
                    board.paste(Image.fromarray(captured[backend][camera.id]['rgb']),(column*args.width,row*(args.height+28)+28))
                    draw.text((column*args.width+8,row*(args.height+28)+7),camera.id+' / '+backend,fill='white')
            board.save(out/'comparison.png')
            adapter.close()
            adapter = None
            tiled.render_many(model,state,cameras)
            report['checks']['newton_after_nyx_close'] = before==digest()
        report['status'] = 'PASS' if all(report['checks'].values()) else 'FAIL'
    except Exception:
        report['status'] = 'ERROR'
        report['traceback'] = traceback.format_exc()
        print(report['traceback'], file=sys.stderr)
    finally:
        if adapter is not None:
            try:
                adapter.close()
            except Exception:
                report['status'] = 'ERROR'
                report['cleanup_error'] = traceback.format_exc()
        (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print('Result: '+report['status']+'; report: '+str(out/'report.json'))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
