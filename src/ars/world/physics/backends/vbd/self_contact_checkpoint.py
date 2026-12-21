"""Fixed VBD self-contact buffers rebuilt before their next physical consumer."""
import hashlib
import inspect
import json
from pathlib import Path

import newton
import numpy as np
import warp as wp
from warp._src.types import BvhConstructor

GUARD = 'vbd.self_contact_rebuilt.v1'
SOLVER_FIELDS = frozenset('trimesh_collision_detector trimesh_collision_info particle_conservative_bounds _self_contact_edge_edge_parallel_epsilon'.split())
REBUILT_SOLVER = frozenset(('particle_conservative_bounds', 'trimesh_collision_info'))
DETECTOR_FIELDS = frozenset('bvh_edges bvh_edges_group_roots bvh_tris bvh_tris_group_roots collision_detection_block_size collision_info device edge_collision_buffer_max_alloc edge_collision_buffer_pre_alloc edge_edge_parallel_epsilon edge_filtering_list edge_filtering_list_offsets edge_groups lower_bounds_edges lower_bounds_tris mesh_adjacency model record_triangle_contacting_vertices resize_flags tri_groups triangle_collision_buffer_max_alloc triangle_collision_buffer_pre_alloc triangle_intersecting_triangles triangle_intersecting_triangles_count triangle_intersecting_triangles_offsets triangle_triangle_collision_buffer_max_alloc triangle_triangle_collision_buffer_pre_alloc upper_bounds_edges upper_bounds_tris vertex_collision_buffer_max_alloc vertex_collision_buffer_pre_alloc vertex_positions vertex_triangle_filtering_list vertex_triangle_filtering_list_offsets'.split())
PREFIXES = ('vertex_colliding_triangles', 'triangle_colliding_vertices', 'edge_colliding_edges')
INFO_FIELDS = frozenset(p+s for p in PREFIXES for s in ('', '_buffer_sizes', '_count', '_min_dist', '_offsets'))
FIXED_ARRAYS = frozenset('edge_filtering_list edge_filtering_list_offsets edge_groups tri_groups vertex_triangle_filtering_list vertex_triangle_filtering_list_offsets'.split())


class SelfContactHistory:
    def __init__(self, execution, owner):
        from ars.world.physics.core.pins import methods_pinned
        self.execution = execution
        self.owner = owner
        self.solver = execution.solver
        self.detector = self.solver.trimesh_collision_detector
        self.info = self.detector.collision_info
        path = Path(newton.__file__).parent / '_src/geometry/tri_mesh_collision.py'
        if hashlib.sha256(path.read_bytes()).hexdigest() != '79033a24d8e8981cdd0145f47837e3b08e306662759ebfedb0b6b81182bde627':
            raise RuntimeError('VBD self-contact source mismatch')
        self.methods = methods_pinned(type(self.detector), path,
            ('__init__', 'rebuild', 'refit', 'refit_triangles', 'refit_edges',
             'vertex_triangle_collision_detection', 'edge_edge_collision_detection'))
        warp_source = Path(inspect.getfile(wp.Bvh))
        if hashlib.sha256(warp_source.read_bytes()).hexdigest() != '85ebad67c2d3a5235a159beed3bd6dcb28685c59218663f433963c70c2307f67':
            raise RuntimeError('self-contact BVH source mismatch')
        self.methods += methods_pinned(wp.Bvh, warp_source, ('__init__', 'rebuild', 'refit'))
        self.methods += methods_pinned(type(owner), Path(inspect.getfile(type(owner))),
            ('__init__', 'before_control', 'after_substep', 'check', 'reset'))
        self.bvhs = (self.detector.bvh_tris, self.detector.bvh_edges)
        self._validate()
        self.addresses = self._addresses()
        self.fixed = self._fixed()

    def _validate(self):
        e, s, d, info, owner = self.execution, self.solver, self.detector, self.info, self.owner
        if (owner not in e.effects or owner.solver is not s or s.trimesh_collision_detector is not d
                or d.collision_info is not info or d.model is not e.model or d.device != e.model.device):
            raise ValueError('self-contact owner replaced')
        if any(getattr(cls, name) is not function for cls, name, function in self.methods):
            raise RuntimeError('self-contact source method replaced')
        if set(vars(owner)) != {'solver', 'rows', 'excess', 'rebuilds'} or set(vars(d)) != DETECTOR_FIELDS:
            raise ValueError('unadapted self-contact owner fields')
        expected_info = INFO_FIELDS | {'_ctype'} | {'_'+n+'_grad' for n in INFO_FIELDS if getattr(info,n) is not None}
        if set(vars(info)) != expected_info or any(getattr(info,n) is not None for n in expected_info if n.endswith('_grad')):
            raise ValueError('unadapted self-contact info fields or gradients')
        if (not s.particle_enable_self_contact or s.collision_pipeline is not None
                or d.record_triangle_contacting_vertices or any(getattr(d,n) is not None for n in
                ('triangle_intersecting_triangles', 'triangle_intersecting_triangles_count', 'triangle_intersecting_triangles_offsets'))):
            raise ValueError('self-contact profile is not adapted')
        if not any(d.vertex_positions is state.particle_q for state in (e.state_0,e.state_1)):
            raise ValueError('self-contact position alias is not an owned State buffer')
        mode, _ = s._resolve_self_contact_schedule()
        if mode == s.CollisionFrequencyType.NONE:
            raise ValueError('self-contact must rebuild before initialization')
        expected_constructor = BvhConstructor.LBVH if d.device.is_cuda else BvhConstructor.SAH
        if (d.bvh_tris is not self.bvhs[0] or d.bvh_edges is not self.bvhs[1]
                or any(type(b) is not wp.Bvh or b._constructor != expected_constructor for b in self.bvhs)):
            raise ValueError('self-contact BVH constructor or owner changed')
        for b, suffix in zip(self.bvhs, ('tris','edges')):
            groups=d.tri_groups if suffix=='tris' else d.edge_groups
            if (b.device != d.device or b.lowers is not getattr(d,'lower_bounds_'+suffix)
                    or b.uppers is not getattr(d,'upper_bounds_'+suffix) or b.groups is not groups):
                raise ValueError('self-contact BVH input binding changed')
        for index, prefix in enumerate(PREFIXES):
            counts, sizes = getattr(info,prefix+'_count'), getattr(info,prefix+'_buffer_sizes')
            if owner.rows[index][0] is not counts or owner.rows[index][1] is not sizes:
                raise ValueError('self-contact capacity guard detached')
            if counts is None:
                if prefix != 'triangle_colliding_vertices':
                    raise ValueError('missing self-contact counts')
                continue
            offsets = getattr(info,prefix+'_offsets').numpy()
            capacities = sizes.numpy()
            storage = getattr(info,prefix)
            # These two buffers store interleaved source/target index pairs.
            width = 1 if prefix == 'triangle_colliding_vertices' else 2
            if (len(capacities)!=len(counts) or len(offsets)!=len(counts)+1
                    or offsets[0]!=0 or width*int(offsets[-1])!=len(storage)
                    or np.any(capacities<0) or not np.array_equal(np.diff(offsets),capacities)):
                raise ValueError('self-contact capacity layout mismatch')
            values = counts.numpy()
            if np.any(values<0) or np.any(values>capacities):
                raise ValueError('self-contact capacity overflow')
        owner.check()

    def arrays(self):
        for label, obj in (('detector',self.detector), ('info',self.info), ('owner',self.owner)):
            for name,value in sorted(vars(obj).items()):
                if isinstance(value,wp.array) and name!='vertex_positions':
                    yield label+'.'+name, value

    def _addresses(self):
        return (tuple((name,id(value),value.ptr,tuple(value.shape),str(value.dtype)) for name,value in self.arrays()),
                tuple((id(b),int(b.id),int(b._constructor)) for b in self.bvhs),
                self.solver.trimesh_collision_info.numpy().tobytes())

    def _fixed(self):
        digest = hashlib.sha256()
        for name,value in self.arrays():
            if name.removeprefix('detector.') in FIXED_ARRAYS or name.endswith(('_offsets','_buffer_sizes')):
                digest.update(name.encode());digest.update(value.numpy().tobytes())
        for name,value in sorted(vars(self.detector).items()):
            if type(value) in (bool,int,float,str) or value is None:
                digest.update(json.dumps([name,value],allow_nan=False).encode())
        return digest.hexdigest()

    def check_live(self):
        self._validate()
        if self._addresses()!=self.addresses:
            raise ValueError('self-contact buffer address/layout changed')
        if self._fixed()!=self.fixed:
            raise ValueError('self-contact topology or parameters changed')

    def ledger(self):
        rows=[]
        for name,value in self.arrays():
            fixed=name.removeprefix('detector.') in FIXED_ARRAYS or name.endswith(('_offsets','_buffer_sizes'))
            rows.append(dict(owner=self.owner.info.name,field=name,shape=list(value.shape),dtype=str(value.dtype),
                phase='post-control',strategy='FIXED' if fixed else 'INVALIDATE',
                semantics='fixed filters/capacity' if fixed else 'rebuilt before next physical consumer; not valid for immediate queries'))
        rows.append(dict(owner=self.owner.info.name,field='bvh',shape=None,dtype=None,phase='before-control',
            strategy='REBUILD',semantics='existing owner rebuilds from State without advancing; handles and constructor fixed'))
        rows.append(dict(owner=self.owner.info.name,field='rebuilds',shape=None,dtype='int',phase='operational',
            strategy='NOT_REWOUND',semantics='cumulative rebuild work, not physical continuation state'))
        return rows
