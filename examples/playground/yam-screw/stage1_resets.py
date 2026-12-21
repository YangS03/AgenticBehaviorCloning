"""Build stage-one OmniReset starts with the left arm manipulating the bit in its expert tray."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from ars.app.learning.init_state.backend_families import build
from ars.app.learning.init_state.journal import write_npz
from ars.base.contracts.learning.reset_set import validate_reset_set
from stage1 import SOURCE, factory

# The expert grasps the horizontal bit with the left arm in the tray, then carries it to the driver.
PLACE = dict(region_m=[.292,.014,.300,.023], random_fraction=0)
REQUESTS = dict(
    reach_anywhere=dict(**PLACE, relax_steps=4000, tcp_box_m=[[.25,.045,.10],[.31,.12,.18]]),
    near_object=dict(**PLACE, min_grasp_height_m=.001, rest_steps=1000, close_steps=1500),
    grasp_anywhere=dict(**PLACE, depth_m=[-.008,-.006], approach_cone_deg=8, min_grasp_height_m=.001, rest_steps=1000, move_steps=1000, dwell_steps=500, close_steps=1500, hold_steps=1000, hold_box_m=[[.25,.045,.10],[.31,.12,.18]]),
    goal_dislodge=dict(object='bit', frame='driver', lift_m=[-.016,-.0125], spin_deg=[-3,3], tilt_deg=[0,1],
                       grasp_offset_m=.004, min_grasp_height_m=.001, relax_steps=2000),
    held_carry=dict(stride_s=.2),
)


def combine(inputs, out):
    manifests = [validate_reset_set(json.loads(path.read_text())) for path in inputs]
    ref = manifests[0]
    arrays, index, families = {}, [], {}
    channels = None
    rejections = {}
    for path, man in zip(inputs, manifests):
        if any(ref[k] != man[k] for k in ('layout','scene_sha256','task_sha256')):
            raise ValueError(f'{path}: incompatible task or layout')
        for name, family in man['families'].items():
            if name not in families:
                families[name] = dict(family, params=dict(family['params']))
            elif name == 'trajectory' and all(row['provenance'].get('rung') for row in man['index']):
                previous = families[name]
                previous['count'] += family['count']
                previous['params'].update(family['params'])
            else:
                raise ValueError(f'{path}: unexpected duplicate family {name}')
        for name, counts in man.get('rejections', {}).items():
            rejections.setdefault(name, Counter()).update(counts)
        if hashlib.sha256((path.parent / man['states']['path']).read_bytes()).hexdigest() != man['states']['sha256']:
            raise ValueError(f'{path}: states checksum mismatch')
        with np.load(path.parent / man['states']['path']) as z:
            if channels is None:
                channels = z['control_channels'].copy()
            np.testing.assert_array_equal(channels,z['control_channels'])
            for k in z.files:
                if k != 'control_channels':
                    arrays.setdefault(k,[]).append(z[k])
        index.extend(dict(r,id=i) for i,r in enumerate(man['index'],len(index)))
    if any(len(parts)!=len(inputs) for parts in arrays.values()):
        raise ValueError('incomplete columns')
    out.mkdir(exist_ok=False)
    sha = write_npz(out/'states.npz',dict(control_channels=channels,**{k:np.concatenate(v) for k,v in arrays.items()}))
    validation = dict(finite=all(m['validation']['finite'] for m in manifests),
                      max_initial_penetration_m=max(m['validation']['max_initial_penetration_m'] for m in manifests),
                      settle_steps=min(m['validation']['settle_steps'] for m in manifests))
    merged = validate_reset_set(dict(ref, validation=validation, families=families, index=index, rejections=rejections,
                                states=dict(path='states.npz',sha256=sha,count=len(index))))
    (out/'reset_set.json').write_text(json.dumps(merged,indent=1))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('family',choices=[*REQUESTS,'combine'])
    ap.add_argument('out',type=Path)
    ap.add_argument('--inputs',type=Path,nargs='+')
    ap.add_argument('--count',type=int,default=8)
    ap.add_argument('--base-row',type=int,default=0)
    ap.add_argument('--attempts',type=int,default=20)
    a=ap.parse_args()
    if a.family=='combine':
        combine([SOURCE,*a.inputs],a.out)
    else:
        b=factory(worlds=1,device='cuda:0')
        try:
            build(b,SOURCE,a.out,{a.family:dict(REQUESTS[a.family],count=a.count)},arm='left',objects=['bit'],
                  approach=[0,0,1],pad_geoms=['left__left_pad','left__right_pad'],attempts=a.attempts,base_row=a.base_row)
        finally:
            b.close()
