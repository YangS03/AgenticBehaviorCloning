"""Condense measured runs without treating failed grasps as successful pours."""
import argparse
import json
from pathlib import Path

import numpy as np


def run(args):
    root=Path(args.input)
    result={'water':{},'granular':{},'render':{}}
    for path in sorted(root.glob('water-*.json')):
        result['water'][path.stem]=json.loads(path.read_text())
    for path in sorted(root.glob('granular-*.json')):
        if path.name.endswith(('.repeat.json','identity.json')):
            continue
        data=json.loads(path.read_text())
        trajectory=data.pop('trajectory')
        window=[row for row in trajectory if 1.8<=row['time_s']<=2.4]
        force=np.array([row['material_load_on_arm_N'] for row in window])
        data['final']=trajectory[-1]
        data['static_window']={'start_s':1.8,'end_s':2.4,
            'material_force_mean_N':float(force.mean()),'material_force_std_N':float(force.std()),
            'error_vs_initial_weight_percent':float(100*(force.mean()/data['material_weight_N']-1)),
            'retained_fraction_mean':float(np.mean([row['left_fraction'] for row in window]))}
        result['granular'][path.stem]=data
    result['same_process_repeat']={p.stem:json.loads(p.read_text()) for p in root.glob('granular-*.repeat.json')}
    cpu=root/'granular-cpu.npz'
    if cpu.exists():
        a=np.load(cpu)['final']
        b=np.load(root/'granular-eager4.npz')['final']
        distance=np.linalg.norm(a-b,axis=1)
        result['cpu_cuda']={'bitwise_equal':bool(np.array_equal(a,b)),
            'rms_position_m':float(np.sqrt(np.mean(distance**2))),
            'max_position_m':float(distance.max())}
    for path in sorted(root.glob('*/timing.json')):
        data=json.loads(path.read_text())
        result['render'][path.parent.name]={'frames':len(data),
            'warm_surface_ms':float(np.mean([row['surface_ms'] for row in data[1:]])),
            'warm_mesh_upload_build_render_ms':float(np.mean([row['mesh_upload_build_render_ms'] for row in data[1:]])),
            'step_matching':all(row['step']==row['surface_source_step']==row['rigid_source_step'] for row in data),
            'first':data[0],'last':data[-1]}
    result['identity']={p.stem:json.loads(p.read_text()) for p in root.glob('*-identity.json')}
    Path(args.out).write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--out',required=True)
    run(parser.parse_args())
