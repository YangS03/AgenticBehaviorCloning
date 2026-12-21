"""Local queue ordering and portable completion indices for paired hosts."""
import json
from pathlib import Path

from harvest import atomic


def key(row):
    return Path(row['source']).name,row['key']


def order_jobs(jobs,order):
    # Independent hosts may have different geometry metadata for the same key.
    if order:
        jobs.sort(key=lambda j:key(j[0]),reverse=order=='forward')
    else:
        jobs.sort(key=lambda j:(j[0].get('parts') or 1,j[0].get('triangles') or 0,
                                j[0].get('geometry_bytes') or 0),reverse=True)



def read_peer(path):
    if path and path.is_file():
        return {tuple(k) for k in json.loads(path.read_text())['keys']}
    return set()


def skip_peer(pending,done):
    keep=[]
    for job in pending:
        row,folder,phase=job
        if phase=='prepare' and key(row) in done:
            row.update(outcome='peer-completed',reasons=[])
        else:
            keep.append(job)
    pending[:]=keep


def publish(path,rows,later,next_round,finished=False):
    keys=[key(r) for r in rows if r.get('outcome') and r['outcome']!='peer-completed'
          and not (later and next_round(r))]
    atomic(path,json.dumps(dict(finished=finished,keys=sorted(keys)),separators=(',',':')))


def importable(local,remote):
    if not remote or remote.get('outcome') in (None,'peer-completed'):
        return False
    if local.get('outcome') in (None,'peer-completed'):
        return True
    accepted=('qualified','deviation')
    return local['outcome'] not in accepted and (remote['outcome'] in accepted or remote.get('round',1)>local.get('round',1))
