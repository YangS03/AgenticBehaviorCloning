# SPDX-License-Identifier: Apache-2.0
"""Build the nominal cable-tie training inputs with the shared recording and backend builders.

Generate the 5 Hz plus event set with 'recordings'. Run 'rap' for each nominal trajectory.
The four generated families use the 5 Hz calibration source (tie-resets-v4). The original
rigid goal_dislodge can be run separately to reproduce its rejection report. 'precursors'
verifies the distinct partially threaded variant using the expert's original remaining actions.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from backend import FlexTieBackend, PROFILE, build_model, make_env
from recorded import TieRecorded
from ars.app.learning.init_state import backend_families, backend_rap, recordings
from ars.app.learning.tasks.goal.env import ResetSet
from ars.world.physics.control.actions import from_joint_target


def recording_rows(raw, out):
    trials = sorted(raw.glob('nom*'))
    if not trials:
        raise ValueError(f'no nominal recordings in {raw}')
    headers = [json.loads((path/'trajectory.json').read_text()) for path in trials]
    if any(h['source']['task']['tie'] != 'nominal' or h['outcome']['state'] != 'succeeded'
           or h['outcome']['step'] != h['count']-1 for h in headers):
        raise ValueError('expected complete, successful nominal trials')
    model, _, _, ratchet = build_model()
    h = headers[0]
    source = TieRecorded(model, scene_sha256=h['scene_sha256'], control_channels=h['source']['control']['channels'],
                         lead=ratchet.lead, pitch=ratchet.pitch)
    return recordings.build(out, trials, source, every_s=.2, events=True, tau='recording')


def pads(arm):
    return [arm+'__left_pad', arm+'__right_pad']


def generated(backend, manifest, out, family, count, attempts):
    params = dict(count=count)
    if family in ('reach_anywhere','near_object','grasp_anywhere'):
        params.update(random_fraction=0,region_m=[.254,-.004,.264,.004],surface_z_m=.0001)
    if family == 'reach_anywhere':
        params['tcp_box_m'] = [[.24,.08,.10],[.26,.10,.12]]
    if family in ('near_object','grasp_anywhere','goal_dislodge'):
        params.update(min_grasp_height_m=.001,min_width_m=.001,width_margin_m=.001)
    arm = 'left'
    offset = None
    if family == 'grasp_anywhere':
        arm = 'right'
        offset = [0, 0, .0082]  # grasp-site to distal jaw contact in the local frame
        params.update(move_steps=2400,dwell_steps=800,close_steps=4400,hold_steps=400,
                      hold_box_m=[[.24,.03,.10],[.26,.05,.12]])
    records = json.loads(manifest.read_text())['index']
    ids = [i for i,r in enumerate(records) if r['provenance']['tau'] >= .999
           or (r['provenance']['seed'] == 0 and i % 25 == 0)]
    return backend_families.build(backend, manifest, out, {family:params}, arm=arm, objects=['tie'],
                                  approach=[0,0,1], pad_geoms=pads(arm), tcp_offset_m=offset,
                                  attempts=attempts, source_ids=ids)


def suffix_actions(path, env):
    h, z = recordings.read(path, ('joint_target','control_state'))
    period_s = env.decimation / env.control_hz
    stride = round(period_s / h['control_dt_s'])
    if stride < 1 or not np.isclose(period_s,stride*h['control_dt_s']):
        raise ValueError('expert recording is not aligned with the policy period')
    starts = np.arange((len(z['joint_target'])-1)//stride)*stride
    target = torch.tensor(z['joint_target'][starts+stride-1],dtype=torch.float64)
    reference = torch.tensor(z['control_state'][starts,1],dtype=torch.float64)
    return from_joint_target('delta',target,previous=reference,scale=env.joint_step.double().cpu()), stride


def precursors(raw, manifest, out, device):
    source = ResetSet(manifest,device)
    threshold = json.loads(PROFILE.read_text())['backend']['success_teeth']
    selected = {}
    for i, r in enumerate(source.manifest['index']):
        p = r['provenance']
        if r['family'] == 'trajectory' and not p.get('rung') and p.get('grid','grid') == 'grid' and 0 < p['teeth'] < threshold:
            selected[p['trajectory']] = (i,p)
    if not selected:
        raise ValueError('no partially threaded nominal starts')
    pairs = list(selected.values())
    ids = torch.tensor([i for i,_ in pairs],dtype=torch.long,device=device)
    env = make_env(source,worlds=len(pairs),device=device,gamma=.99,config={'hold_worlds':len(pairs)})
    try:
        env.sampler.sample = lambda n: ids[:n]
        env.sampler.sample_where = lambda mask: ids
        env.reset()
        backend = env.backend
        _, features, _, _ = backend._goal_state()
        teeth = features['teeth'].tolist()
        slots = features['j'].tolist()
        initial = backend.candidates(backend.view()).tolist()
        if any(initial) or min(slots)<0 or not all(0<t<threshold for t in teeth):
            raise ValueError('predecessors must be threaded, below threshold and initially unsuccessful')
        actions, starts = [], []
        for _,p in pairs:
            labels, stride = suffix_actions(raw/p['trajectory'],env)
            if p['sample'] % stride:
                raise ValueError('predecessor row splits a policy period')
            actions.append(labels)
            starts.append(p['sample']//stride)
        outcomes = [None]*len(pairs)
        for k in range(max(len(a)-s for a,s in zip(actions,starts))):
            batch = torch.stack([a[min(s+k,len(a)-1)] for a,s in zip(actions,starts)]).to(device,torch.float32)
            _,_,done,extra = env.step(batch)
            for j in range(len(pairs)):
                if outcomes[j] is None:
                    if bool(done[j]):
                        outcomes[j] = dict(success=bool(extra['success'][j]),steps=k+1)
                    elif starts[j]+k+1 >= len(actions[j]):
                        outcomes[j] = dict(success=False,steps=k+1,reason='expert_end')
            if all(r is not None for r in outcomes):
                break
        rows = [dict(row=i,trajectory=p['trajectory'],sample=p['sample'],teeth=t,slot=j,initial_success=v,**r)
                for (i,p),t,j,v,r in zip(pairs,teeth,slots,initial,outcomes)]
        report = dict(threshold=threshold,hold_force=backend.cfg['success_force_n'],hold_s=backend.cfg['hold_s'],
                      holds=backend.hold_stats,rows=rows)
        out.write_text(json.dumps(report,indent=2))
        if not all(r['success'] for r in rows) or report['holds']['hold_overflow']:
            raise ValueError(f'one or more suffixes failed recovery, see {out}')
        return report
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command',required=True)
    base = subs.add_parser('recordings')
    base.add_argument('raw',type=Path)
    family = subs.add_parser('family')
    family.add_argument('family',choices=('reach_anywhere','near_object','held_carry','grasp_anywhere','goal_dislodge'))
    family.add_argument('--count',type=int,default=1)
    family.add_argument('--attempts',type=int,default=48)
    rap = subs.add_parser('rap')
    rap.add_argument('trajectory')
    close = subs.add_parser('precursors')
    close.add_argument('raw',type=Path)
    for sub in (family,rap,close):
        sub.add_argument('manifest',type=Path)
        sub.add_argument('--device',default='cuda:0')
    for sub in (base,family,rap,close):
        sub.add_argument('out',type=Path)
    args = parser.parse_args()
    if args.command == 'recordings':
        return recording_rows(args.raw,args.out)
    if args.command == 'precursors':
        return precursors(args.raw,args.manifest,args.out,args.device)
    backend = FlexTieBackend(worlds=1,device=args.device,config={'hold_worlds':1})
    try:
        if args.command == 'rap':
            return backend_rap.build(backend,args.manifest,args.trajectory,args.out,arms=('left','right'),
                                     objects=['tie'],pad_geoms={a:pads(a) for a in ('left','right')})
        return generated(backend,args.manifest,args.out,args.family,args.count,args.attempts)
    finally:
        backend.close()


if __name__ == '__main__':
    main()
