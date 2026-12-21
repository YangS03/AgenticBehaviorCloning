"""Sequential, bounded experiment matrix using the active ARS main interpreter."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def run(args):
    source=Path(__file__).resolve().parent
    output=Path(args.out).resolve()
    output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',WARP_CACHE_PATH=str(output/'warp-cache'),
        CUDA_CACHE_PATH=str(output/'cuda-cache'),CUDA_VISIBLE_DEVICES=args.gpu,
        PYTHONPATH=str(source.parents[2]/'src'))
    identity=dict(host=socket.gethostname(),python=sys.executable,gpu=args.gpu,
        base=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
        packages={name:importlib.metadata.version(name) for name in ('newton','warp-lang','mujoco','mujoco-warp')},
        scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')})
    (output/f'{args.suite}-identity.json').write_text(json.dumps(identity,indent=2))
    def call(name,script,options):
        command=[sys.executable,'-u','-B',str(source/script),*map(str,options)]
        print(name,flush=True)
        with (output/f'{name}.log').open('w') as log:
            subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv'],stdout=log,check=True)
            log.write('COMMAND '+json.dumps(command)+'\n');log.flush()
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if args.suite=='granular':
        common=['--assets',args.assets,'--seconds',6,'--wall',.01,'--save-every',1]
        cases=[('granular-10k',['--graph','--substeps',4,'--repeat',2]),
            ('granular-10k-s2',['--graph','--substeps',2]),
            ('granular-40k',['--graph','--substeps',2,'--particles',40000,'--save-every',12]),
            ('granular-100k',['--graph','--substeps',2,'--particles',100000,'--save-every',12]),
            ('granular-eager',['--substeps',2]),
            ('granular-eager4',['--substeps',4,'--repeat',2]),
            ('granular-s1',['--graph','--substeps',1]),
            ('granular-coarse',['--graph','--substeps',2,'--voxel',.0075]),
            ('granular-thin',['--graph','--substeps',4,'--wall',.005]),
            ('granular-cpu',['--device','cpu','--substeps',4])]
        for name,options in cases:
            call(name,'pour.py',[*common,*options,'--out',output/f'{name}.json'])
    elif args.suite=='profile':
        for name,options in [('profile-eager',[]),('profile-graph',['--graph'])]:
            call(name,'water.py',['--collider','S2','--profile','--seconds',1,*options,'--out',output/f'{name}.json'])
    else:
        for name,options in [('render-eager',['--limit',12]),
            ('render-graph',['--surface-graph','--limit',12]),
            ('render-n2',['--surface-graph','--every',2,'--limit',12]),
            ('render-n4',['--surface-graph','--every',4,'--limit',12]),
            ('video',['--surface-graph','--every',2])]:
            call(name,'render.py',['--input',output/'granular-10k.json','--out',output/name,*options])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--suite',choices=['granular','profile','render'],required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--assets',required=True)
    parser.add_argument('--gpu',default='0')
    run(parser.parse_args())
