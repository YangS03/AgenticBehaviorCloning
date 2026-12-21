# SPDX-License-Identifier: Apache-2.0
"""Default RAP ladder from recorded task-backend rows. Each trajectory can be built independently.

The source includes the 5 Hz grid and 20 Hz events; recovery quotas are at perturb.stride_s. The
geometry, rung sampling and follow checks are the shared sampler's. The backend restores and
steps the candidate, including all nonrigid state. Accepted rows retain their recorded ramps.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ars.app.learning.init_state import events, perturbations
from ars.app.learning.init_state.journal import write_npz
from ars.app.learning.init_state.mujoco_reset_world import MujocoFamilyWorld
from ars.app.learning.init_state.reset_sets import PENETRATION_M, Rejected
from ars.app.learning.init_state.trajectory_rows import TRAJECTORY_STATES
from ars.base.contracts.learning.reset_set import validate_reset_set


def _frames(world, local_rows, z, index):
    """The TCP and object poses from the source (both arrays n x k); no live scene writes."""
    b = world.m.site_bodyid[world.ik.site]-1
    state = z['body_q'][local_rows].reshape(len(local_rows),-1,7)
    carrier = state[:,b]
    rot = Rotation.from_quat(carrier[:, [4,5,6,3]])
    site = world.ik.site
    tcp = np.column_stack((carrier[:,:3] + rot.apply(world.m.site_pos[site]),
                           (rot*Rotation.from_quat(world.m.site_quat[site][[1,2,3,0]])).as_quat()))
    positions, com = [], []
    for body in world.objects:
        p = state[:,body]
        positions.append(p[:,:3])
        com.append(p[:,:3] + Rotation.from_quat(p[:,[4,5,6,3]]).apply(world.free[body]['com']))
    times = np.array([index[i]['provenance']['t_s'] for i in local_rows])
    flags = {body:events.follows(times,tcp,points) for body,points in zip(world.objects,com)}
    cfg = perturbations.DEFAULTS
    radius = max(perturbations.hull_radius(world,b) for b in world.objects)
    unit = perturbations.units(times,tcp[:,:3],np.stack(positions,1), cfg['horizon_s'],cfg['tcp_floor_m'],cfg['object_floor']*radius)
    return tcp, flags, unit


def _candidate(world, base, source, rung, rng):
    cfg = perturbations.DEFAULTS
    world.activate(base)
    q, qd, ctrl = (base[k].astype(float) for k in ('joint_q','joint_qd','ctrl'))
    spaces = perturbations.spaces_at(cfg,source)
    space = spaces[int(rng.integers(len(spaces)))]
    info = perturbations.perturb(world,q,qd,ctrl,dict(source,space=space),cfg['eps'][rung-1],cfg,rng)
    world.write(q,ctrl,qd)
    if world.penetration() > PENETRATION_M:
        raise Rejected('penetration')
    if world.success():
        raise Rejected('goal_satisfied')
    candidate = world.b.reset_row()
    if not all(np.isfinite(v).all() for v in candidate.values()):
        raise Rejected('nonfinite')
    # RLEnv resumes the recorded ramp shifted by (restored ctrl - recorded setpoint).
    candidate['control_state'] = base['control_state']
    dynamic = TRAJECTORY_STATES['dynamic']
    world.step(dynamic['check_steps'])
    vel = world.b.view()['body_qd'][0].detach().cpu().numpy()
    if not np.isfinite(vel).all() or (np.linalg.norm(vel[:,:3],axis=1).max()>dynamic['max_speed_m_s']
                                  or np.linalg.norm(vel[:,3:],axis=1).max()>dynamic['max_angular_speed_rad_s']):
        raise Rejected('exploded')
    if space=='grasp':
        world.write(q,ctrl,qd)
        if not set(source['held']).issubset(world.held(source['held'])):
            raise Rejected('dropped')
    return candidate,info


def build(backend, source_manifest, trajectory, out, *, arms, objects, pad_geoms, approach=(0,0,1), seed=0):
    """Build the five default rungs per grid frame for one trajectory of the validated v4 reset set."""
    from ars.app.learning.tasks.goal.env import ResetSet
    source_manifest, out = Path(source_manifest), Path(out)
    validated = ResetSet(source_manifest,'cpu')
    doc = validated.manifest
    index = doc['index']
    names = list(dict.fromkeys(r['provenance']['trajectory'] for r in index))
    traj_no = names.index(trajectory)
    ids = [i for i,r in enumerate(index) if r['provenance']['trajectory']==trajectory]
    with np.load(source_manifest.parent/doc['states']['path']) as store:
        z = {k:store[k] for k in (*backend.columns,'control_state','control_channels')}
    row = lambda i: {k:z[k][i] for k in (*backend.columns,'control_state')}
    worlds = [MujocoFamilyWorld(backend,arm=a,objects=objects,seed=seed,base=row(ids[0]),approach=approach,
                                pad_geoms=pad_geoms[a]) for a in arms]
    if worlds[0].names!=list(z['control_channels']) or backend.layout().to_dict()!=doc['layout']:
        raise ValueError('source layout or control ordering differs from backend')
    facts = [_frames(w,ids,z,index) for w in worlds]
    out.mkdir(parents=True,exist_ok=False)
    accepted, records, reasons = [],[],Counter()
    obj_ids = worlds[0].objects
    for local,i in enumerate(ids):
        p = index[i]['provenance']
        if p['grid']!='grid':
            continue
        base = row(i)
        # For a bimanual task select a driving arm deterministically for this quota; object held by
        # the other arm is never treated as free. Test static frames with the same physical lift probe.
        held = []
        for w,(_,flags,_) in zip(worlds,facts):
            w.activate(base)
            moving = [b for b in obj_ids if flags[b][0][local]]
            static = [b for b in obj_ids if b not in moving]
            held.append([b for b in moving if flags[b][1][local]] + (w.held(static) if static else []))
        all_held = set().union(*held)
        for rung in range(1,len(perturbations.DEFAULTS['eps'])+1):
            arm = (local+rung)%len(worlds)
            w = worlds[arm]
            _,_,units = facts[arm]
            src=dict(held=held[arm],free=[b for b in obj_ids if b not in all_held],
                     unit_tcp_m=units[0][local],unit_object_m=units[1][local])
            for attempt in range(perturbations.DEFAULTS['attempts']):
                sequence=[seed,99,traj_no,p['sample'],attempt,rung]
                try:
                    candidate,info=_candidate(w,base,src,rung,np.random.default_rng(sequence))
                except Rejected as error:
                    reasons[str(error)]+=1
                    continue
                records.append(dict(id=len(records),family='trajectory',state='dynamic',provenance=dict(
                    p,seed=sequence,rung=rung,arm=arms[arm],held=[w.labels[b] for b in held[arm]],**info)))
                accepted.append(candidate)
                break
        if p['sample'] == 0 or p['sample'] % 400 == 0:
            print(trajectory, local, len(ids), len(accepted), dict(reasons), flush=True)
    if not accepted: raise ValueError(f'{trajectory}: no valid RAP rows: {reasons}')
    arrays={k:np.stack([c[k] for c in accepted]) for k in accepted[0]}
    arrays['control_channels']=z['control_channels']
    sha=write_npz(out/'states.npz',arrays)
    result=validate_reset_set(dict(doc,index=records,states=dict(path='states.npz',sha256=sha,count=len(records)),
        families=dict(trajectory=dict(count=len(records),params=dict(perturb=perturbations.DEFAULTS))),
        rejections=dict(trajectory=dict(reasons))))
    (out/'reset_set.json').write_text(json.dumps(result,indent=1))
    return result
