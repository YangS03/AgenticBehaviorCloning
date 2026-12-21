"""Compare two processed raw package versions using same-host renderer receipts."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image


def compare(before,after,pairs):
    data=[json.loads((p/'processing.json').read_text()) for p in (before,after)]
    physical=[{k:r.get(k) for k in ('status','failed_checks','collision_coverage','error')} for r in data]
    result=dict(physical=physical,same_physics=physical[0]==physical[1] and bool(physical[0]['collision_coverage']),render={})
    for mode,(a,b) in pairs.items():
        masks=[np.asarray(Image.open(p/'mask.png'),dtype=bool) for p in (a,b)]
        images=[np.asarray(Image.open(p/(mode+'.png')).convert('RGB'),dtype=np.float32) for p in (a,b)]
        receipts=[json.loads((p/'checks.json').read_text()).get(mode,{}) for p in (a,b)]
        mask=masks[0]|masks[1]
        if not mask.any():raise ValueError(f'Empty {mode} object mask')
        mse=float(np.mean((images[0][mask]-images[1][mask])**2))
        db=-10*math.log10(mse/255**2) if mse else None
        result['render'][mode]=dict(psnr_db=db,identical=not mse,mask_pixels=int(mask.sum()),
            same_mask=bool(np.array_equal(*masks)),passed=all(r.get('foreground_pixels',{}).get('asset0',0)>0 and not r.get('error') for r in receipts))
    result['accepted']=result['same_physics'] and all(v['passed'] and v['same_mask'] and
        (v['identical'] or v['psnr_db']>=35) for v in result['render'].values()) and set(pairs)=={'blender','newton_warp','nyx_fast','nyx_reference'}
    errors=[p.read_text() for folder in (before,after) if (p:=folder/'render/default-scene-error.txt').exists()]
    if errors:result.update(accepted=False,default_solver_errors=errors)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path);p.add_argument('after',type=Path)
    p.add_argument('--nyx-before',required=True,type=Path);p.add_argument('--nyx-after',required=True,type=Path)
    a=p.parse_args()
    pairs={k:(a.before/'render',a.after/'render') for k in ('blender','newton_warp')}
    pairs.update({k:(a.nyx_before,a.nyx_after) for k in ('nyx_fast','nyx_reference')})
    print(json.dumps(compare(a.before,a.after,pairs)))

