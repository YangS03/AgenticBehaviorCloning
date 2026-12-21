"""Source pins shared by checkpoint providers (VBD, OneWay, self-contact, texture SDF, FBA) and upstream admission.

ALLOWED_WARP is the explicit list of warp-lang builds (full version string, including the PEP 440 local
label such as +cu12) that the VBD checkpoint guard in solvers/vbd/history_patch.py admits. A build is added
only with evidence that the VBD checkpoint integration tests pass on it (rule in INTERFACES.md).
COLLISION_FIELDS/CONTACT_FIELDS are the audited attribute inventories of Newton's CollisionPipeline and Contacts;
COLLISION_SOURCES pins the Newton sources they were audited from.
"""
import inspect
import types

ALLOWED_WARP = ('1.18.0+cu12',)
COLLISION_FIELDS = frozenset('_body_pair_reducer _body_pair_reduction _compute_shape_aabbs _contact_matcher _contact_sort_key_shape_index_bits _contact_sort_shape_index_bits _contact_sort_split_pair_key _contact_sort_sub_key_bits _contact_sorter _empty_mesh_recovery _hydro_shape_sdf_data_prepared _matching_enabled _matching_sticky _mesh_recovery_pair_max _reduces_body_pairs _rigid_contact_max _rigid_contact_surface_velocity _shape_angular_velocity _shape_displacement _shape_linear_velocity _shape_search_gap _shape_unit_scale_sdf _shape_variant_row _soft_contact_max _soft_contact_pair_count _soft_contact_tids_size _soft_edge_sdf_geo_types _soft_face_sdf_geo_types _soft_heightfield_face_pairs _soft_heightfield_large_scan _soft_mesh_contact_data _soft_sdf_fallback_count _soft_sdf_fallback_tids _soft_self_contact_detector _sort_key_array _speculative_enabled _unit_scale_sdf_rescaled _unit_scale_sdf_rescaled_host _updated_shapes broad_phase broad_phase_mode broad_phase_pair_count broad_phase_shape_pairs contact_matching contact_report deterministic device enable_rigid_soft_full_surface_contact geom_data geom_transform hydroelastic_sdf include_static_kinematic_pairs model narrow_phase reduce_contacts requires_grad shape_count shape_pairs_excluded shape_pairs_excluded_count shape_pairs_filtered shape_pairs_max soft_contact_gap soft_edge_rigid_pairs soft_face_rigid_pairs soft_rigid_contact_pairs soft_self_contact_gap soft_self_contact_margin soft_self_contact_rest_shape_exclusion_radius speculative_contact_gap_max'.split())
CONTACT_FIELDS = frozenset('_body_pair_reduction_fallback _contact_matching_mode _enable_rigid_soft_full_surface_contact _mesh_recovery_contacts _reduction_overflow _rigid_contact_body_pair_reduced _soft_contact_mesh_data _soft_contact_mesh_features _soft_contact_mesh_params _soft_contact_mesh_state _soft_contact_source_overflow _soft_heightfield_work clear_buffers contact_counters contact_generation contact_matching contact_report per_contact_shape_properties requires_grad rigid_contact_broken_count rigid_contact_broken_indices rigid_contact_count rigid_contact_damping rigid_contact_force rigid_contact_friction rigid_contact_margin0 rigid_contact_margin1 rigid_contact_match_generation rigid_contact_match_index rigid_contact_max rigid_contact_new_count rigid_contact_new_indices rigid_contact_normal rigid_contact_offset0 rigid_contact_offset1 rigid_contact_point0 rigid_contact_point1 rigid_contact_point_id rigid_contact_shape0 rigid_contact_shape1 rigid_contact_stiffness rigid_contact_surface_velocity rigid_contact_tids soft_contact_barycentric soft_contact_body_pos soft_contact_body_vel soft_contact_count soft_contact_indices soft_contact_max soft_contact_normal soft_contact_particle soft_contact_rigid_indices soft_contact_shape soft_contact_tids soft_self_contact_data'.split())
COLLISION_SOURCES = {'_src/sim/collide.py': '186c92e89ad70dc9fe54f58cb8669dde5c878758a26c6c6afd65360f3a04002a', '_src/sim/contacts.py': '508067733fb71e9824da4fe539950f42d3a1ce72972f87eebbc5b4a83a78fcba', '_src/geometry/kernels.py': 'ab58040a7ca391ff15816692a4979ea116e3cc2cc29964d8f3ca05c2a7f7a9be'}
COLLISION_SOURCES['_src/utils/mesh.py'] = '98f396162cd3fa4b08a0a64ff0e9d080d0f8188931f8f88446082522fef9e2ae'


def code_key(code):
    """Bytecode identity that ignores source filename/line offsets (never executes a second upstream module)."""
    return (code.co_code, code.co_names, code.co_varnames,
            tuple(code_key(v) if isinstance(v, types.CodeType) else v for v in code.co_consts))


def methods_pinned(cls, path, names):
    """[(cls, name, live)] for methods whose live bytecode equals the one compiled from `path`; raises on a
    conflict. Providers keep these and re-check them before capture and restore."""
    compiled=compile(path.read_bytes(),str(path),'exec',dont_inherit=True)
    code=next(c for c in compiled.co_consts if isinstance(c,types.CodeType) and c.co_name==cls.__name__)
    result=[]
    for name in names:
        live=getattr(cls,name)
        expected=next(c for c in code.co_consts if isinstance(c,types.CodeType) and c.co_name==name)
        if not inspect.isfunction(live) or code_key(live.__code__)!=code_key(expected):
            raise RuntimeError('VBD particle method source conflict: '+name)
        result.append((cls,name,live))
    return result
