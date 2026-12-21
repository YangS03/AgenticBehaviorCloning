"""VBD self-contact lifecycle and bounded-buffer failure detection (the physics effect SELF_CONTACT)."""
import warp as wp

from ars.base.contracts.physics.effects import SELF_CONTACT, Effect


@wp.kernel
def _check_rows(counts: wp.array(dtype=wp.int32), capacities: wp.array(dtype=wp.int32),
                excess: wp.array(dtype=wp.int32), slot: int):
    i = wp.tid()
    wp.atomic_max(excess, slot, counts[i] - capacities[i])


class SelfContact(Effect):
    blocks_one_way_checkpoint = True
    info = SELF_CONTACT
    checks_every_step = True

    def __init__(self, execution):
        # standalone VBD/NeDO, or the soft solver of a one_way coupling
        self.solver = solver = getattr(execution.solver, 'soft', execution.solver)
        info = solver.trimesh_collision_detector.collision_info
        self.rows = tuple((getattr(info, prefix+'_count'), getattr(info, prefix+'_buffer_sizes'))
                          for prefix in ('vertex_colliding_triangles', 'triangle_colliding_vertices',
                                         'edge_colliding_edges'))
        self.excess = wp.zeros(3, dtype=wp.int32, device=solver.device)
        self.rebuilds = 0

    def collision_history(self, execution):
        from .self_contact_checkpoint import SelfContactHistory
        if type(self) is not SelfContact:
            raise ValueError('unexpected self-contact owner')
        return SelfContactHistory(execution, self)

    def before_control(self, state):
        self.excess.zero_()
        # Rebuild at the control boundary; native substeps use the same BVH handles.
        self.solver.rebuild_bvh(state)
        self.rebuilds += 1

    def after_substep(self, state, dt):
        # Counts can exceed capacity; Newton's accessors otherwise clamp silently.
        # Keep a sticky maximum so a later substep cannot hide an earlier overflow.
        for slot, (counts, capacities) in enumerate(self.rows):
            if counts is not None and len(counts):
                wp.launch(_check_rows, dim=len(counts), inputs=[counts, capacities, self.excess, slot],
                          device=self.solver.device)

    def check(self):
        excess = self.excess.numpy().tolist()
        if any(excess):
            raise RuntimeError('VBD self-contact capacity overflow (vertex/triangle/edge excess): '
                               + str(excess) + '; state is not a valid result')

    def reset(self, states):
        self.excess.zero_()

    def invariants(self, state):
        """EFF-03: the contact buffers held every vertex, triangle and edge contact of the last control step."""
        return dict(bounds=[dict(signal='self-contact buffer excess', unit='contacts', value=float(max(self.excess.numpy())),
                                 limit=0., limit_source='buffer capacity', window='manipulation')])

    def diagnostics(self):
        return {'bvh_rebuilds': self.rebuilds, 'overflow_excess': self.excess.numpy().tolist(),
                'graph_scope': 'native substeps; BVH rebuild outside graph'}
