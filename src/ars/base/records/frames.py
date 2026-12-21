"""Immutable state frames and content-checked references, without GPU libraries."""
import hashlib
from pathlib import Path
import re
from ars.base.contracts.validate import read_json, object_fields
from ars.base.records.state import validate_state


def validate_frame(frame):
    object_fields(frame,{'schema','identity','sequence','request_id','state'},'frame')
    if frame.get('schema')!='ars.frame.v1':raise ValueError('unsupported frame schema')
    identity=frame.get('identity')
    object_fields(identity,{'task_id','run_id','candidate_commit'},'frame identity')
    if not isinstance(identity.get('task_id'),str) or not re.fullmatch(r'[A-Za-z0-9_-]+',identity['task_id']):raise ValueError('invalid frame task')
    for key,width in (('run_id',32),('candidate_commit',40)):
        if not isinstance(identity.get(key),str) or not re.fullmatch('[0-9a-f]{'+str(width)+'}',identity[key]):raise ValueError('invalid frame identity')
    if type(frame.get('sequence')) is not int or frame['sequence']<0:raise ValueError('invalid frame sequence')
    rid=frame.get('request_id')
    if rid is not None and (not isinstance(rid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',rid)):raise ValueError('invalid frame request')
    validate_state(frame.get('state'))
    return frame


def reference(path,frame):
    state=frame['state']
    return {'schema':'ars.frame-ref.v1','file':Path(path).name,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'identity':frame['identity'],'sequence':frame['sequence'],'request_id':frame['request_id'],
            'generation':state['generation'],'world_id':state['world_id'],'step':state['step'],'time_s':state['time_s'],'config_sha256':state['config_sha256']}


def write_frame(context,sequence,state,*,request_id=None):
    frame=validate_frame({'schema':'ars.frame.v1','identity':context.identity(),'sequence':sequence,'request_id':request_id,'state':state})
    name=f'frame-{sequence:08d}.json';path=context.path/name
    if path.is_symlink():raise ValueError('frame must not be a symlink')
    if path.exists():
        if read_json(path)!=frame:raise FileExistsError('frame sequence already contains different data')
    else:context.write(name,frame)
    return reference(path,frame)


def read_frame(path,expected=None):
    path=Path(path);frame=validate_frame(read_json(path))
    if expected is not None and reference(path,frame)!=expected:raise ValueError('frame content or identity mismatch')
    return frame


def read_record(path):
    path=Path(path);manifest=read_json(path)
    if manifest.get('schema')!='ars.record.v1' or manifest.get('status')!='COMPLETE':raise ValueError('record is not complete')
    frames=manifest.get('frames')
    if not isinstance(frames,list) or manifest.get('frame_count')!=len(frames):raise ValueError('invalid frame count')
    steps=manifest.get('steps');every=manifest.get('every')
    if type(steps) is not int or steps<0 or type(every) is not int or every<1:raise ValueError('invalid recorded cadence')
    expected_steps=list(range(0,steps+1,every))
    if expected_steps[-1]!=steps:expected_steps.append(steps)
    if len(frames)!=len(expected_steps):raise ValueError('record cadence incomplete')
    config_sha=None
    for i,item in enumerate(frames):
        if not isinstance(item,dict) or item.get('sequence')!=i or not isinstance(item.get('file'),str) or Path(item['file']).name!=item['file']:raise ValueError('invalid frame reference')
        if item.get('identity')!={k:manifest[k] for k in ('task_id','run_id','candidate_commit')}:raise ValueError('foreign frame identity')
        frame_path=path.parent/item['file']
        if frame_path.is_symlink():raise ValueError('record frame must not be a symlink')
        read_frame(frame_path,item)
        if item['step']!=expected_steps[i] or item['generation']!=0 or item['world_id']!=0:raise ValueError('record frame order mismatch')
        if config_sha is None:config_sha=item['config_sha256']
        if config_sha!=item['config_sha256']:raise ValueError('record mixes scene configurations')
    return manifest
