"""Join harvest, conversion and render evidence for tree placement."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('key', help='revision/asset-id from manifest.json')
    p.add_argument('--derived', type=Path)
    p.add_argument('--checks', type=Path)
    p.add_argument('--visual', type=Path, help='Measured visual conversion record')
    p.add_argument('--name')
    p.add_argument('--tag', action='append', default=[])
    a = p.parse_args()
    dataset = a.dataset.resolve()
    manifest=dataset/'manifest.json'
    assets=json.loads(manifest.read_text())
    asset=assets.get(a.key)
    if asset is None:
        asset=json.loads((dataset/'derived/manifest.json').read_text())[a.key]
    print(json.dumps(build_record(dataset,a.key,asset,a.derived,a.checks,a.visual,a.name,a.tag)))


def build_record(dataset,key,asset,derived=None,checks=None,visual=None,name=None,tags=()):
    raw = dataset / 'raw' / key
    row = dict(source=dataset.name, asset_id=key, url=asset['source'], name=name or asset['package'],
               license=asset['license'], attribution=asset['attribution'], gated=dataset.name in ('blenderkit','sketchfab','partnet'),
               raw_status=asset['status'], status='raw', tags=tags, original_files=[
                   dict(path=(str(dataset/'archives'/(asset['archive_package']+'.tar.zst'))+'::'+f['path'] if asset.get('archive_package') else str(raw/f['path'])), url=f['url'], size=f['size'], sha256=f['sha256']) for f in asset['files']],
               outputs={}, dimensions_m=None, mass_guess_kg=None, articulated=None, joints=None,
               mesh_hash=None, texture_stats=None, render_checks=None, thumbnail=None)
    if derived:
        derived=derived.resolve()
        data=json.loads((derived/'processing.json').read_text())
        row.update(processing_log=str(derived/'processing.json'), status=data['status'],
                   dimensions_m=data.get('dimensions_m'), mass_guess_kg=data.get('mujoco',{}).get('mass_kg'),
                   articulated=any(j['type'] in ('hinge','slide') for j in data['joints']) if 'joints' in data else None,
                   friction=data.get('mujoco',{}).get('friction'),
                   density_kg_m3=data.get('body_densities_kg_m3',{}).get('part0',data.get('density_kg_m3')), joints=data.get('joints'), mesh_hash=data.get('mesh_hash'), texture_stats=data.get('textures'))
        if data.get('error'):
            row['failure_reason'] = data['error']
            if 'AC-05' in data['error']:
                row['unbounded_source_joints'] = [j['path'] for j in data.get('joints', [])
                                                  if j.get('limit_status') == 'no finite USD joint limits']
        if 'visual' in data:
            row.update({k:v for k,v in data['visual'].items() if k!='glb'})
            glb=Path(data['visual']['glb'])
            row['outputs']['glb']=str(glb if glb.is_absolute() else derived/glb.name)
            if row.get('thumbnail'): row['thumbnail_kind']='visual_glb'
        if data['status'] in ('converted','deviation_pending_render') and data['asset_check']['ok']:
            row.update(articulated=any(j['type'] in ('hinge','slide') for j in data['joints']),
                       outputs=dict(glb=str(derived/'model.glb'),mjcf=str(derived/'asset/model.xml')),
                       status='awaiting_render')
            row['worst_col02_mm']=max(x['deviation_m'] for x in data['collision_coverage'].values())*1000
            if data['status']=='deviation_pending_render':
                failed=set(data['failed_checks'])
                if failed-{'COL-02','AC-05-inferred'}:raise ValueError(f'Unexpected checks: {failed}')
                if 'COL-02' in failed:
                    if data.get('collision')=='round1':
                        part,score=max(data['collision_coverage'].items(),key=lambda item:item[1]['deviation_m'])
                        row.update(blocking_body=part,direction=score['direction'],witness_part_m=score['witness_part_m'])
                    else:
                        from features import analyse
                        row.update(analyse(derived,row['name'])['deviation'])
                row['reasons']=sorted(failed)
                row['qualification']='deviation'
    if visual:
        info=json.loads(visual.read_text())
        if info['status']=='converted':
            row['outputs'].setdefault('glb', info['glb'])
            row.update(mesh_hash=info['mesh_hash'], dimensions_m=info['dimensions_m'],
                       joints=info['joints'], articulated=any(j['type'] in ('hinge','slide') for j in info['joints']),
                       texture_stats=info['textures'])
            if info.get('thumbnail'):row.update(thumbnail=info['thumbnail'],thumbnail_kind='visual_glb')
            row['visual_log']=str(visual)
            row['surface_signature']=info.get('surface_signature')
            if row['status']=='raw': row['status']='visual_only'
    if checks:
        folder=checks.resolve()
        results=json.loads((folder/'checks.json').read_text())
        row['render_checks']=results
        if row['status']=='awaiting_render':
            required={'blender','newton_warp','nyx_fast','nyx_reference'}
            if 'ovrtx' in results and 'unavailable' not in results['ovrtx']:required.add('ovrtx')
            ok=required.issubset(results) and all(all(v>0 for v in (results[k].get('foreground_pixels') or {'missing':0}).values()) for k in required)
            row['status']='render_failed' if any(result.get('error') for result in results.values()) else row.get('qualification','qualified') if ok else 'render_incomplete'
        thumb=folder/'blender.png'
        if thumb.is_file() and results.get('blender',{}).get('foreground_pixels'):
            row.update(thumbnail=str(thumb),thumbnail_kind='ars_blender')
    if row['outputs'].get('glb'):
        sheet = Path(row['outputs']['glb']).resolve().with_name('six-views.png')
        if sheet.is_file():
            row['six_view_sheet'] = str(sheet)
    return row



if __name__=='__main__':
    main()
