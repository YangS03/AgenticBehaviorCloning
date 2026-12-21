"""Standard-library reader for host publication, never an engine checkpoint."""
import re
from ars.base.contracts.validate import object_fields, number, vector


def validate_host_state(value):
    object_fields(value,{'schema','config_sha256','generation','step','time_s','publication_only','actor','identity'},'host state')
    if value.get('schema')!='ars.host-state.v1' or value.get('publication_only') is not True:raise ValueError('unsupported host publication')
    if not isinstance(value.get('config_sha256'),str) or not re.fullmatch('[0-9a-f]{64}',value['config_sha256']):raise ValueError('invalid config digest')
    for key in ('generation','step'):
        if type(value.get(key)) is not int or value[key]<0:raise ValueError('invalid host '+key)
    number(value.get('time_s'),'time_s',nonnegative=True)
    a=value.get('actor');object_fields(a,{'backend','kind','name','rest','triangles','tets','displacements','feedback','contact_points_supported','diverged','material'},'host actor')
    if a.get('backend')!='superdex' or a.get('kind') not in ('shell','tet','rod') or not isinstance(a.get('name'),str) or not a['name']:raise ValueError('invalid host actor')
    rest=a.get('rest')
    if not isinstance(rest,list) or len(rest)<3:raise ValueError('invalid host rest')
    for row in rest:vector(row,3,'rest')
    rows=a.get('displacements')
    if not isinstance(rows,list) or len(rows)!=len(rest):raise ValueError('invalid host displacement count')
    width=4 if a['kind']=='rod' else 3
    for row in rows:vector(row,width,'host DOFs')
    for key,width in (('triangles',3),('tets',4)):
        if not isinstance(a.get(key),list):raise ValueError('missing host topology')
        for row in a[key]:
            if not isinstance(row,list) or len(row)!=width or len(set(row))!=width or any(type(i) is not int or i<0 or i>=len(rest) for i in row):raise ValueError('invalid host topology')
    if a['kind']=='tet' and not a['tets'] or a['kind']=='shell' and not a['triangles']:raise ValueError('missing actor geometry')
    if not isinstance(a.get('feedback'),list):raise ValueError('invalid feedback')
    for row in a['feedback']:vector(row,6,'wrench')
    if type(a.get('contact_points_supported')) is not bool or type(a.get('diverged')) is not bool:raise ValueError('invalid host flags')
    object_fields(a.get('material'),{'young','poisson','thickness'},'host material')
    for key,v in a['material'].items():
        if v is not None:number(v,key)
    return value
