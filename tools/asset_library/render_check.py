"""Step an ARS scene and render object-framed thumbnails with the configured backends."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
from ars.base.process.blender import blender_threads
from ars.base.records.artifacts import checked_root
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.world.render.registry import renderers
from ars.agent_workflows_verified.scene_tools.rendering import bundle, camera, geometry, looks, spec


def silhouettes(geo, view):
    masks = {}
    inv = np.linalg.inv(view['c2w'])
    for geom in geo.geoms:
        mask = masks.setdefault(geom.object, Image.new('1', (view['width'],view['height'])))
        coords = geom.vertices @ inv[:3,:3].T + inv[:3,3]
        proj = coords @ view['K'].T
        xy = proj[:,:2] / proj[:,2:]
        draw = ImageDraw.Draw(mask)
        visible=geom.faces[(coords[geom.faces,2]>0).all(axis=1)]
        for polygon in xy[visible].reshape(-1,6).tolist():
            draw.polygon(polygon,fill=1)
    return {name: np.asarray(mask) for name,mask in masks.items()}


def pixels(image, masks):
    rgb=np.asarray(image.convert('RGB')).astype(float)
    outside = ~np.logical_or.reduce(list(masks.values()))
    contrast = np.zeros(rgb.shape[:2])
    for y in range(rgb.shape[0]):
        if outside[y].any():
            contrast[y]=np.linalg.norm(rgb[y]-np.median(rgb[y,outside[y]],axis=0),axis=1)
    counts = {}
    for name,mask in masks.items():
        fg = rgb[mask & (contrast>12)]
        if len(fg)<max(8, .1*mask.sum()): raise ValueError(name+' mesh missing or indistinguishable')
        if np.percentile(fg.max(axis=1),95)<8: raise ValueError(name+' black foreground')
        if np.mean((fg[:,0]>200)&(fg[:,1]<30)&(fg[:,2]>200))>.95: raise ValueError(name+' magenta foreground')
        counts[name]=len(fg)
    return counts


def qualification_model(cfg,device,cache):
    """Build the passive batch scene at its authored rest pose for the image checks."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    import newton
    import warp as wp
    from ars.world.scene.engine import warp_initialized
    from ars.world.physics.core.builders.rigid import build_ground
    from ars.world.robots.adapters.newton import add_instances

    with warp_initialized(cache), wp.ScopedDevice(device):
        builder=newton.ModelBuilder(gravity=(0.,0.,cfg.gravity))
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        build_ground(builder,cfg)
        add_instances(builder,cfg.objects,managers={},cache=cache,solver=cfg.solver,
                      phase=lambda *args,**kwargs:None,passive=True)
        model=builder.finalize(device=device)
        state=model.state()
        newton.eval_fk(model,model.joint_q,model.joint_qd,state)
    return SimpleNamespace(model=model,state_0=state,model_bindings=(),render_materials={},render_srgb=(),read_state=nullcontext)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--blender')
    p.add_argument('--blender-timeout',type=int)
    p.add_argument('--only',nargs='+',choices=['blender',*renderers()])
    p.add_argument('--cache',type=Path)
    p.add_argument('--resolution',type=int,default=192)
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    p.add_argument('--qualify',action='store_true',help='Static passive asset qualification view')
    p.add_argument('--studio',action='store_true',help='Use a contrasting HDR environment for the ARS renderer check')
    a=p.parse_args(argv)
    if a.device!='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','1','2','3'):
        p.error('GPU mode requires one assigned GPU')
    selected=set(a.only or ['blender',*renderers()])
    if 'blender' in selected and not a.blender: p.error('--blender is required for the Blender renderer')
    folder=a.out.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    root=a.scene.resolve().parent
    geo=geometry.load(root,ground=False)
    names={g.object for g in geo.geoms}
    looks.attach(geo, looks.read(root,names))
    mats=bundle.materials(geo,[])
    all_v=np.concatenate([g.vertices for g in geo.geoms])
    center=(all_v.min(axis=0)+all_v.max(axis=0))*.5
    radius=max(np.ptp(all_v,axis=0))
    cam=spec.normalize_camera(dict(name='blender',location=(center+radius*np.array([.42,-1.45,.72])).tolist(),
                                   look_at=center.tolist(),resolution_x=a.resolution,resolution_y=a.resolution))
    settings=spec.normalize(dict(schema=spec.SCHEMA,render=dict(engine='NYX',samples=4,denoise=False),
                                 lights=[dict(name='sun',type='SUN',energy=3.,rotation_euler_deg=[25,15,-20])]))
    masks=silhouettes(geo,camera.view(cam))
    Image.fromarray(np.logical_or.reduce(list(masks.values()))).save(folder/'mask.png')
    checks={}
    if 'blender' in selected:
        data=bundle.blender_bundle(folder/'bundle',bundle.groups(geo,mats,by_object=True),[cam],settings,{},100.)
        script=Path(bundle.__file__).with_name('blender_scene.py')
        try:
            with (folder/'blender.log').open('w') as log:
                subprocess.run([a.blender, *blender_threads(),'-b','--factory-startup','-noaudio','--disable-autoexec',
                                '--python-exit-code','1','--python',str(script),'--',str(data),'--render',str(folder)],
                               stdout=log,stderr=subprocess.STDOUT,check=True,timeout=a.blender_timeout)
            im=Image.open(folder/'blender.png').convert('RGB')
            checks['blender']=dict(foreground_pixels=pixels(im,masks))
        except (ValueError,subprocess.CalledProcessError) as exc:
            checks['blender']=dict(error=str(exc))
    if selected=={'blender'}:
        (folder/'checks.json').write_text(json.dumps(checks,indent=2))
        return int('error' in checks['blender'])
    profile,_,notes=looks.ars_profile(geo,mats)
    profile['materials'].insert(0,dict(shapes='ground',base_color=[.08,.12,.18],roughness=1.0))
    profile['lights']=[dict(type='directional',direction=[.4,.7,-1.],color=[1.,1.,1.],intensity_lux=6.)]
    if a.studio:
        environment=folder/'studio.hdr'
        environment.write_bytes(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n'+bytes([32,96,128,123])*8)
        profile['environment']=dict(hdr=str(environment),multiplier=1.,rotation_deg=0.)
        profile['view']=dict(tone_mapper='Reinhard',exposure_ev=0.)
    profile_file=folder/'appearance.json'
    profile_file.write_text(json.dumps(profile))
    os.environ['ARS_RENDER_APPEARANCE']=str(profile_file)
    (folder/'appearance-notes.json').write_text(json.dumps(notes))
    cfg,_=load_project(a.scene)
    try:
        cache=checked_root(a.cache.resolve() if a.cache else folder/'cache')
        ex=qualification_model(cfg,a.device,cache) if a.qualify else compile_scene(cfg,device=a.device,use_cuda_graph=False,cache=cache)
    except (RuntimeError,ValueError) as exc:
        for name in selected-{'blender'}:checks[name]=dict(error=str(exc))
        (folder/'checks.json').write_text(json.dumps(checks,indent=2))
        return 1
    try:
        if not a.qualify:
            ex.step(1)
        view=camera.view(cam)
        k=view['K']
        for name,backend in renderers().items():
            if name not in selected: continue
            def mark(event):
                if a.qualify:
                    with (folder/'renderer-times.jsonl').open('a') as timing:
                        timing.write(json.dumps(dict(renderer=name,event=event,time=time.time()))+'\n')
            mark('availability')
            reason=backend.availability(ex)
            if reason:
                checks[name]=dict(unavailable=reason)
                continue
            mark('create')
            instance=backend.create(ex,folder/name)
            if a.qualify and hasattr(instance,'cache_dir'):
                instance.cache_dir=cache
            try:
                v=dict(width=a.resolution,height=a.resolution,intrinsics=dict(fx=k[0,0],fy=k[1,1],cx=k[0,2],cy=k[1,2]),
                       world_from_optical=view['c2w'].tolist(),options={o.name:o.default for o in backend.options})
                if a.qualify and name.startswith('nyx_'):
                    v['options']['spp']=2
                mark('capture')
                depth_metrics={}
                if name=='newton_warp':
                    from ars.world.render.contract import pinhole_view
                    frames=instance.finish(instance.render(ex.state_0,[pinhole_view(v)],frozenset({'color','depth_z'})))
                    depth=frames[0]['depth_z']
                    for obj,mask in masks.items():
                        sample=depth[mask]
                        valid=sample[np.isfinite(sample)&(sample>0)]
                        if not len(valid): raise ValueError(obj+' has no valid depth')
                        depth_metrics[obj]=float(np.median(valid))
                else:
                    frames=instance.finish(instance.capture(ex.state_0,v))
                color=frames if isinstance(frames,np.ndarray) else frames[0]['color']
                im=Image.fromarray(np.asarray(color)[...,:3])
                im.save(folder/(name+'.png'))
                checks[name]=dict(foreground_pixels=pixels(im,masks),median_depth_m=depth_metrics)
            except Exception as exc:
                checks[name]=dict(error=str(exc))
            finally:
                mark('close')
                instance.close()
                mark('closed')
    finally:
        if not a.qualify:
            ex.close()
        (folder/'checks.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks))
    return int(any('error' in result for result in checks.values()))


if __name__=='__main__':
    raise SystemExit(main())
