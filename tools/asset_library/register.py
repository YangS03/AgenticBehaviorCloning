"""Register a verified asset dataset and back up the ARS registry before replacement."""
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import shutil

from harvest import atomic


def register(dataset, registry):
    dataset=dataset.resolve()
    with (dataset/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=json.loads((dataset/'manifest.json').read_text())
        if not records or any(r['status']!='complete' for r in records.values()):
            raise ValueError('Dataset transfer incomplete')
        files=[f for r in records.values() for f in r['files']]
        row=dict(id=dataset.name,title=dataset.name,kind='3d-assets',status='pilot',path=str(dataset),
                 source=sorted({r['source'] for r in records.values()}),
                 license=sorted({r['license'] for r in records.values()}),files=len(files),
                 bytes=sum(f['size'] for f in files),sha256sums=str(dataset/'SHA256SUMS'),
                 acquired=dict(date=str(datetime.date.today()),method='official asset catalogue'),
                 derived=[dict(path=str(dataset/'derived'),what='ARS scene objects and validation records')])
        with (registry.parent/'.asset-library-registry.lock').open('a') as registry_lock:
            fcntl.flock(registry_lock,fcntl.LOCK_EX)
            doc=json.loads(registry.read_text())
            if doc['schema']!='ars.data-registry.v1': raise ValueError(doc['schema'])
            for previous in doc['datasets']:
                if previous['id']==row['id']:
                    if previous.get('path')!=str(dataset): raise ValueError('Dataset ID already in use')
                    if all(previous.get(k)==v for k,v in row.items()): return
                    previous.update(row)
                    break
            else:
                doc['datasets'].append(row)
            backup=registry.with_name(registry.name+'.'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.bak')
            shutil.copy2(registry,backup)
            doc['updated']=str(datetime.date.today())
            atomic(registry,json.dumps(doc,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('--registry',type=Path,required=True)
    a=p.parse_args()
    register(a.dataset,a.registry)
