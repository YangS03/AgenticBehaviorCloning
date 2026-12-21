"""Standard-library validation for published deformable geometry; not checkpoints."""
import re
from ars.base.contracts.validate import object_fields, number


def validate_topology(value):
    object_fields(value, {'schema', 'config_sha256', 'particle_count', 'entities', 'identity'}, 'topology')
    if value.get('schema') != 'ars.deformable-topology.v1':
        raise ValueError('unsupported topology schema')
    if not isinstance(value.get('config_sha256'), str) or not re.fullmatch('[0-9a-f]{64}', value['config_sha256']):
        raise ValueError('invalid topology config digest')
    count = value.get('particle_count')
    if type(count) is not int or count < 1:
        raise ValueError('invalid topology particle count')
    entities = value.get('entities')
    if not isinstance(entities, list) or not entities:
        raise ValueError('missing deformable entities')
    seen = set()
    previous = 0
    for entity in entities:
        object_fields(entity, {'name', 'kind', 'backend', 'representation', 'start', 'end',
            'surface_count', 'mid_triangles', 'triangles', 'tets', 'material', 'source', 'sets'}, 'topology entity')
        name = entity.get('name')
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError('invalid topology entity name')
        seen.add(name)
        if entity.get('kind') not in ('cloth','soft') or entity.get('backend') not in ('newton-vbd','ars-fba'):
            raise ValueError('unsupported topology kind/backend')
        start, end, n = (entity.get(k) for k in ('start', 'end', 'surface_count'))
        if any(type(v) is not int for v in (start, end, n)) or not previous <= start < end <= count or n < 3:
            raise ValueError('invalid topology span')
        previous = end
        representation = entity.get('representation')
        if representation not in ('membrane', 'slab', 'volume') or end-start != n*(2 if representation == 'slab' else 1):
            raise ValueError('invalid topology representation/count')
        for key, width, limit in (('mid_triangles', 3, n), ('triangles', 3, end-start), ('tets', 4, end-start)):
            rows = entity.get(key)
            if not isinstance(rows, list) or (not rows and (key == 'triangles' or key == 'tets' and representation != 'membrane' or key == 'mid_triangles' and representation != 'volume')):
                raise ValueError('missing topology '+key)
            for row in rows:
                if not isinstance(row, list) or len(row) != width or any(type(i) is not int or not 0 <= i < limit for i in row) or len(set(row)) != width:
                    raise ValueError('invalid topology '+key)
        if representation == 'membrane' and entity['tets']:
            raise ValueError('membrane must not contain tetrahedra')
        sets=entity.get('sets',[])
        if not isinstance(sets,list):raise ValueError('invalid topology sets')
        set_names=set()
        for item in sets:
            object_fields(item,{'name','indices','fixed'},'topology set')
            if not isinstance(item.get('name'),str) or not item['name'] or item['name'] in set_names:raise ValueError('invalid set name')
            set_names.add(item['name'])
            indices=item.get('indices')
            if not isinstance(indices,list) or not indices or any(type(i) is not int or not 0<=i<end-start for i in indices) or len(set(indices))!=len(indices):
                raise ValueError('invalid set indices')
            if type(item.get('fixed')) is not bool:raise ValueError('invalid fixed flag')
        source = entity.get('source')
        if source is not None:
            from ars.base.contracts.scene.geometry import MeshSource
            object_fields(source, {'root', 'path', 'sha256', 'license', 'scale', 'unit'}, 'mesh source')
            try:MeshSource(**source)
            except TypeError as exc:raise ValueError('incomplete mesh source') from exc
        if (entity['kind']=='soft') != (representation=='volume'):raise ValueError('kind/representation mismatch')
        material = entity.get('material')
        if representation=='volume':
            object_fields(material,{'density','young','poisson','stiffness_damping','particle_radius'},'soft material')
            for key in ('density','young','particle_radius'):number(material.get(key),key,positive=True)
            number(material.get('stiffness_damping'),'stiffness_damping',nonnegative=True)
            number(material.get('poisson'),'poisson')
            if not -1.<material['poisson']<.5:raise ValueError('invalid Poisson ratio')
            if entity['mid_triangles']:raise ValueError('volume has no midsurface')
            continue
        object_fields(material, {'areal_density', 'particle_radius', 'tri_ke', 'tri_ka', 'tri_kd',
                                'edge_ke', 'edge_kd', 'zero_rest_angle', 'slab'}, 'topology material')
        for key in ('areal_density', 'particle_radius'):
            number(material.get(key), key, positive=True)
        for key in ('tri_ke', 'tri_ka', 'tri_kd', 'edge_ke', 'edge_kd'):
            number(material.get(key), key, nonnegative=True)
        if type(material.get('zero_rest_angle')) is not bool:
            raise ValueError('invalid rest angle flag')
        slab = material.get('slab')
        if representation == 'slab':
            object_fields(slab, {'thickness', 'core_shear_modulus', 'core_lame_lambda', 'core_damping'}, 'slab material')
            number(slab.get('thickness'), 'thickness', positive=True)
            for key in ('core_shear_modulus', 'core_lame_lambda', 'core_damping'):
                number(slab.get(key), key, nonnegative=True)
        elif slab is not None:
            raise ValueError('membrane must not have slab material')
    return value
