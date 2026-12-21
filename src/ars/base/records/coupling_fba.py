"""Pure-host v4 validation for delayed FBA exchange; no physics imports."""
import math
import re
from ars.base.contracts.validate import object_fields, number, vector


def validate(value):
    allowed={'schema','config_sha256','generation','world_id','step','time_s','body_names','actors','source','dependencies','measurement','identity'}
    object_fields(value,allowed,'FBA measurement')
    if set(value) != allowed - ({'identity'} if 'identity' not in value else set()):raise ValueError('incomplete FBA measurement')
    if not re.fullmatch('[0-9a-f]{64}',value['config_sha256']):raise ValueError('invalid FBA config identity')
    for key in ('generation','step','world_id'):
        if type(value[key]) is not int or value[key]<0:raise ValueError('invalid FBA '+key)
    if value['world_id']!=0:raise ValueError('FBA requires single world')
    number(value['time_s'],'FBA time',nonnegative=True)
    for key in ('body_names','actors'):
        names=value[key]
        if not isinstance(names,list) or not names or any(not isinstance(n,str) or not n for n in names) or len(set(names))!=len(names):
            raise ValueError('invalid FBA '+key)
    if value['source']!={'repository':'PranaLabs/newton','commit':'13d5371a4fe98b705f5cddfb1ef5fac53b346e94'}:raise ValueError('invalid FBA source')
    deps=value['dependencies']
    if not isinstance(deps,dict) or set(deps)!={'newton','warp-lang','numpy','mujoco','mujoco-warp'} or any(not isinstance(v,str) or not v for v in deps.values()):raise ValueError('invalid FBA dependencies')
    if 'identity' in value:
        identity=value['identity']
        object_fields(identity,{'task_id','run_id','candidate_commit'},'FBA run identity')
        for key,pattern in (('task_id','[A-Za-z0-9_-]+'),('run_id','[0-9a-f]{32}'),('candidate_commit','[0-9a-f]{40}')):
            if not isinstance(identity.get(key),str) or not re.fullmatch(pattern,identity[key]):raise ValueError('invalid FBA run identity')
    m=value['measurement']
    keys={'direction','axes','torque_reference','impulse_units','force_units','delay_substeps','valid','control_period_s','substeps','samples'}
    object_fields(m,keys,'FBA exchange')
    if set(m)!=keys:raise ValueError('incomplete FBA exchange')
    if m['direction'] not in ('one_way','two_way') or m['axes']!='world' or m['torque_reference']!='world_origin':raise ValueError('invalid FBA exchange convention')
    if m['impulse_units']!=['N*s','N*m*s'] or m['force_units']!=['N','N*m'] or type(m['delay_substeps']) is not int or m['delay_substeps']!=1:raise ValueError('invalid FBA exchange units/delay')
    if type(m['substeps']) is not int or m['substeps']<1:raise ValueError('invalid FBA substeps')
    number(m['control_period_s'],'FBA period',positive=True)
    if abs(value['time_s']-value['step']*m['control_period_s'])>1e-10:raise ValueError('FBA clock mismatch')
    samples=m['samples']
    if not isinstance(samples,list):raise ValueError('invalid FBA samples')
    if value['step']==0:
        if m['valid'] is not False or samples:raise ValueError('initial FBA measurement must be invalid')
        return value
    if m['valid'] is not True or len(samples)!=m['substeps']:raise ValueError('incomplete FBA control samples')
    dt=m['control_period_s']/m['substeps'];bodies=len(value['body_names'])
    row_keys={'sample_index','sample_time_s','application_interval_s','pending_application_interval_s','applied_source_sample',
              'sampled_impulse','pending_impulse','applied_impulse','shape_indices','body_indices','anchors_world','forces_world','torques_world_origin','valid'}
    def close(a,b):return abs(a-b)<=1e-7*max(1.,abs(b))
    for ordinal,row in enumerate(samples):
        object_fields(row,row_keys,'FBA sample')
        if set(row)!=row_keys or row['valid'] is not True:raise ValueError('incomplete FBA sample')
        i=(value['step']-1)*m['substeps']+ordinal
        if type(row['sample_index']) is not int or row['sample_index']!=i or row['applied_source_sample']!=i-1:raise ValueError('FBA sample sequence mismatch')
        number(row['sample_time_s'],'sample time',nonnegative=True)
        if not close(row['sample_time_s'],i*dt):raise ValueError('FBA sample time mismatch')
        for key,expected in (('application_interval_s',[i*dt,(i+1)*dt]),('pending_application_interval_s',[(i+1)*dt,(i+2)*dt])):
            actual=vector(row[key],2,key)
            if not all(close(a,b) for a,b in zip(actual,expected)):raise ValueError('FBA application clock mismatch')
        for key in ('sampled_impulse','pending_impulse','applied_impulse'):
            if not isinstance(row[key],list) or len(row[key])!=bodies:raise ValueError('FBA body count mismatch')
            for v in row[key]:vector(v,6,key)
        if row['pending_impulse']!=row['sampled_impulse']:raise ValueError('FBA pending impulse mismatch')
        if m['direction']=='one_way' or i==0:
            if any(x!=0 for r in row['applied_impulse'] for x in r):raise ValueError('FBA unexpected injected impulse')
        elif ordinal:
            if not all(close(a,b) for ar,br in zip(row['applied_impulse'],samples[ordinal-1]['pending_impulse']) for a,b in zip(ar,br)):
                raise ValueError('FBA delayed impulse mismatch')
        shapes=row['shape_indices'];owners=row['body_indices']
        if not isinstance(shapes,list) or not isinstance(owners,list) or len(shapes)!=len(owners):raise ValueError('FBA contact layout mismatch')
        for s,b in zip(shapes,owners):
            if type(s) is not int or s<0 or type(b) is not int or not -1<=b<bodies:raise ValueError('FBA invalid contact object')
        for key in ('anchors_world','forces_world','torques_world_origin'):
            if not isinstance(row[key],list) or len(row[key])!=len(shapes):raise ValueError('FBA contact row mismatch')
            for v in row[key]:vector(v,3,key)
        sums=[[0.]*6 for _ in range(bodies)]
        for b,p,f,t in zip(owners,row['anchors_world'],row['forces_world'],row['torques_world_origin']):
            expected=[p[1]*f[2]-p[2]*f[1],p[2]*f[0]-p[0]*f[2],p[0]*f[1]-p[1]*f[0]]
            if not all(close(a,c) for a,c in zip(t,expected)):raise ValueError('FBA torque reference mismatch')
            if b>=0:
                for k,x in enumerate(f+t):sums[b][k]+=x*dt
        if not all(close(a,b) for ar,br in zip(row['sampled_impulse'],sums) for a,b in zip(ar,br)):raise ValueError('FBA contact impulse reduction mismatch')
    return value
