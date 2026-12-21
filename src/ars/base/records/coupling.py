"""Validated aggregate Host measurements using the existing run identity/store."""
import hashlib
import re
from ars.base.contracts.validate import object_fields, number, vector, read_json


def validate_measurement(value):
    if isinstance(value,dict) and value.get('schema')=='ars.coupling-measurement.v4':
        from ars.base.records.coupling_fba import validate
        return validate(value)
    object_fields(value, {'schema','config_sha256','generation','world_id','step','time_s','body_names','actor','measurement','identity','dependencies'}, 'coupling measurement')
    if value.get('schema') not in ('ars.coupling-measurement.v1','ars.coupling-measurement.v2','ars.coupling-measurement.v3'):raise ValueError('unknown coupling schema')
    integrated=value['schema']=='ars.coupling-measurement.v2'
    if not re.fullmatch('[0-9a-f]{64}',value.get('config_sha256','')):raise ValueError('invalid coupling config')
    for key in ('generation','step'):
        if type(value.get(key)) is not int or value[key]<0:raise ValueError('invalid coupling '+key)
    if type(value.get('world_id')) is not int or value['world_id']!=0:raise ValueError('coupling requires single world')
    number(value.get('time_s'),'coupling time',nonnegative=True)
    names=value.get('body_names')
    if not isinstance(names,list) or not names or any(not isinstance(n,str) or not n for n in names) or len(set(names))!=len(names):raise ValueError('invalid coupling bodies')
    if not isinstance(value.get('actor'),str) or not value['actor']:raise ValueError('invalid coupling actor')
    deps=value.get('dependencies')
    if not isinstance(deps,dict) or set(deps)!={'newton','warp-lang','numpy','mujoco','mujoco-warp','superdex-physics'} or any(not isinstance(v,str) or not v for v in deps.values()):raise ValueError('missing coupling dependencies')
    if 'identity' in value:
        identity=value['identity']
        object_fields(identity,{'task_id','run_id','candidate_commit'},'coupling identity')
        for key,pattern in (('task_id','[A-Za-z0-9_-]+'),('run_id','[0-9a-f]{32}'),('candidate_commit','[0-9a-f]{40}')):
            if not isinstance(identity.get(key),str) or not re.fullmatch(pattern,identity[key]):raise ValueError('invalid coupling identity')
    m=value.get('measurement')
    if m is None:
        if value['step']!=0:raise ValueError('missing completed coupling measurement')
        return value
    if value['schema']=='ars.coupling-measurement.v3':
        fields={'control_period_s','native_substeps','host_substeps','exchanges'}
        object_fields(m,fields,'coupling exchanges')
        if set(m)!=fields:raise ValueError('incomplete coupling exchanges')
        number(m['control_period_s'],'control period',positive=True)
        for key in ('native_substeps','host_substeps'):
            if type(m[key]) is not int or m[key]<1:raise ValueError('invalid exchange substeps')
        rows=m['exchanges']
        if not isinstance(rows,list) or not rows:raise ValueError('missing exchanges')
        start=(value['step']-1)*m['control_period_s'];count=len(rows)
        if abs(value['time_s']-value['step']*m['control_period_s'])>1e-12:raise ValueError('exchange control time mismatch')
        for index,row in enumerate(rows):
            if not isinstance(row,dict) or row.get('exchange_index')!=index or row.get('sample_index')!=(value['step']-1)*count+index:raise ValueError('exchange sequence mismatch')
            interval=row.get('host_interval_s');vector(interval,2,'exchange interval')
            if abs(interval[0]-start)>1e-12 or abs(interval[1]-interval[0]-m['control_period_s']/count)>1e-12:raise ValueError('exchange time gap/overlap')
            validate_measurement({**value,'schema':'ars.coupling-measurement.v2','step':row['sample_index']+1,
                'time_s':interval[1],'measurement':{**row,'exchange_index':0}})
            start=interval[1]
        if any(sum(row[key] for row in rows)!=m[key] for key in ('native_substeps','host_substeps')):raise ValueError('exchange substeps mismatch')
        return value
    keys={'sample_index','exchange_index','host_interval_s','sample_interval_s','sampling','application_interval_s',
          'next_application_interval_s','applied_source_sample_index','raw','processed','prepared','applied',
          'sample_reference_world','applied_source_reference_world','axes','wrench_order','units',
          'sampled_torque_reference','applied_torque_reference','precision','valid','feedback_enabled',
          'native_substeps','host_substeps','contact_pairs'}
    if integrated:keys=keys|{'impulse'}
    object_fields(m,keys,'coupling sample')
    if set(m)!=keys:raise ValueError('incomplete coupling sample')
    for key in ('sample_index','exchange_index','native_substeps','host_substeps'):
        if type(m[key]) is not int or m[key]<(1 if key.endswith('substeps') else 0):raise ValueError('invalid coupling index')
    if m['sample_index']!=value['step']-1 or m['exchange_index']!=0:raise ValueError('coupling step mismatch')
    for key in ('host_interval_s','sample_interval_s','application_interval_s','next_application_interval_s'):
        vector(m[key],2,key)
        if m[key][0]<0 or m[key][1]<m[key][0]:raise ValueError('invalid coupling interval')
    start,end=m['host_interval_s']
    sample_interval=[start,end] if integrated else [end,end]
    if end<=start or end!=value['time_s'] or m['sample_interval_s']!=sample_interval or m['application_interval_s']!=[start,end] or m['next_application_interval_s']!=[end,end+(end-start)]:
        # Arithmetic tolerance addresses representation of interval endpoints, not physics.
        if not (end>start and abs(end-value['time_s'])<1e-12 and m['sample_interval_s']==sample_interval and m['application_interval_s']==[start,end] and m['next_application_interval_s'][0]==end and abs(m['next_application_interval_s'][1]-(2*end-start))<1e-12):raise ValueError('inconsistent coupling interval')
    expected_source=m['sample_index']-1 if m['sample_index'] else None
    if m['applied_source_sample_index']!=expected_source:raise ValueError('invalid applied source sample')
    for key in ('raw','processed','prepared','applied','sample_reference_world','applied_source_reference_world'):
        rows=m[key]
        if key=='applied_source_reference_world' and expected_source is None:
            if rows is not None:raise ValueError('initial application has no sample reference')
            continue
        if not isinstance(rows,list) or len(rows)!=len(names):raise ValueError('invalid coupling row count')
        for row in rows:vector(row,3 if 'reference' in key else 6,key)
    if m['valid'] is not True or type(m['feedback_enabled']) is not bool:raise ValueError('invalid coupling validity')
    for key,expected in dict(axes='world',wrench_order='force_torque',units=['N','N*m'],
        sampled_torque_reference='sampled_body_com',applied_torque_reference='instantaneous_body_com_from_fixed_origin' if integrated else 'instantaneous_body_com',
        sampling='substep_endpoint_quadrature_average' if integrated else 'endpoint_query_not_interval_average').items():
        if m[key]!=expected:raise ValueError('unsupported coupling '+key)
    if m['precision'] not in ('shape_origin_resultant','contact_points_pos_b_approx'):raise ValueError('unsupported coupling precision')
    if m['precision']=='contact_points_pos_b_approx' and not m['feedback_enabled']:raise ValueError('point feedback must be enabled')
    if integrated:
        if m['precision']!='contact_points_pos_b_approx':raise ValueError('impulse requires point feedback')
        impulse=m['impulse']
        fields={'reference_world','units','substep_dt_s','raw_world_origin','prepared_wrench_world_origin','applied_wrench_world_origin','actual_applied_world_origin'}
        object_fields(impulse,fields,'coupling impulse')
        if set(impulse)!=fields or impulse['reference_world']!=[0.,0.,0.] or impulse['units']!=['N*s','N*m*s']:raise ValueError('invalid impulse reference/units')
        number(impulse['substep_dt_s'],'impulse dt',positive=True)
        if abs(impulse['substep_dt_s']*m['host_substeps']-(end-start))>1e-12:raise ValueError('impulse time mismatch')
        for key in ('raw_world_origin','prepared_wrench_world_origin','applied_wrench_world_origin','actual_applied_world_origin'):
            rows=impulse[key]
            if not isinstance(rows,list) or len(rows)!=len(names):raise ValueError('invalid impulse row count')
            for row in rows:vector(row,6,key)
        def at_origin(wrench,centre):
            x,y,z=centre;fx,fy,fz=wrench[:3]
            return list(wrench[:3])+[wrench[3]+y*fz-z*fy,wrench[4]+z*fx-x*fz,wrench[5]+x*fy-y*fx]
        def close_rows(actual,expected):
            return all(abs(a-b)<=1e-6*max(1e-6,abs(b)) for ra,re in zip(actual,expected) for a,b in zip(ra,re))
        raw_origin=[[x*(end-start) for x in at_origin(w,c)] for w,c in zip(m['raw'],m['sample_reference_world'])]
        prepared=[at_origin(w,c) for w,c in zip(m['prepared'],m['sample_reference_world'])]
        centres=m['applied_source_reference_world'] or [[0.,0.,0.] for _ in names]
        applied=[at_origin(w,c) for w,c in zip(m['applied'],centres)]
        # Float32 upload and substep accumulation are checked separately from physical accuracy.
        for key,expected in [('raw_world_origin',raw_origin),('prepared_wrench_world_origin',prepared),('applied_wrench_world_origin',applied)]:
            if not close_rows(impulse[key],expected):raise ValueError('inconsistent '+key)
        expected=[[x*(end-start) for x in w] for w in impulse['applied_wrench_world_origin']]
        if not close_rows(impulse['actual_applied_world_origin'],expected):raise ValueError('actual applied impulse mismatch')
    pairs=m['contact_pairs']
    if not isinstance(pairs,list):raise ValueError('invalid coupling pairs')
    seen=set()
    for pair in pairs:
        object_fields(pair,{'shape','body'},'coupling pair')
        if type(pair.get('shape')) is not int or pair['shape']<0 or pair['shape'] in seen or type(pair.get('body')) is not int or not 0<=pair['body']<len(names):raise ValueError('invalid/duplicate coupling pair')
        seen.add(pair['shape'])
    return value


def write_measurement(context,name,value):
    value=validate_measurement({**value,'identity':context.identity()})
    path=context.write(name,value)
    return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),step=value['step'],generation=value['generation'])


def read_measurement(path):
    return validate_measurement(read_json(path))
