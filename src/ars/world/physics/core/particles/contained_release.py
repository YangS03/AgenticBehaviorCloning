"""Activate a body-local liquid fill on the first opening event."""
from decimal import Decimal

import warp as wp

from ars.base.contracts.scene.rules import resolve
from .measures import ACTIVE
from .seeding import recipe, seed


@wp.kernel
def materialize(request: wp.array(dtype=int), released: wp.array(dtype=int), body: int,
                pose: wp.array(dtype=wp.transform), twist: wp.array(dtype=wp.spatial_vector),
                com: wp.array(dtype=wp.vec3), local: wp.array(dtype=wp.vec3), start: int,
                flags: wp.array(dtype=int), x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if request[0] and not released[0]:
        p = wp.transform_point(pose[body], local[i])
        arm = p - wp.transform_point(pose[body], com[body])
        x[start+i] = p
        v[start+i] = wp.spatial_top(twist[body]) + wp.cross(wp.spatial_bottom(twist[body]), arm)
        flags[i] = ACTIVE


class ContainedRelease:
    def __init__(self, model, entity, start, end):
        if recipe(entity)[0].solver != "pbf":
            raise ValueError("contained liquid requires a PBF material")
        self.body = resolve(model.body_label, entity.fill.release_body)
        self.start, self.com = start, model.body_com
        self.local = wp.array(seed(entity), dtype=wp.vec3, device=model.device)
        nl = Decimal(str(entity.fill.volume_ml))*1000000
        if nl != int(nl):
            raise ValueError('contained liquid volume must be a whole number of nanolitres')
        self.volume_nl = int(nl)
        self.flags = model.particle_flags[start:end]
        self.request = wp.zeros(1, dtype=int, device=model.device)
        self.released = wp.zeros_like(self.request)
        self.arrays = dict(flags=self.flags, request=self.request, released=self.released)

    def open(self):
        self.request.fill_(1)

    def reset(self):
        for array in self.arrays.values():
            array.zero_()

    def step(self, source, rigid, poses, dt):
        wp.launch(materialize, len(self.local), [self.request, self.released, self.body, poses,
                  rigid.body_qd, self.com, self.local, self.start, self.flags, source.particle_q,
                  source.particle_qd], device=self.local.device)
        wp.copy(self.released, self.request)

    def measure(self, x, poses):
        pass  # The release has no nozzle target.

    def emitted_count(self):
        """Particles of the span released so far: all of them once the release opened, else none."""
        return len(self.flags) if int(self.released.numpy()[0]) else 0

    def readout(self, emitted=None, active=None, active_nl=None):
        emitted = int(self.released.numpy()[0])*self.volume_nl
        remaining = self.volume_nl-emitted
        return dict(emitted_nl=emitted, remaining_nl=remaining, emitted_ml=emitted/1e6,
                    remaining_ml=remaining/1e6)


def bind(model, entities, solver):
    configs = {e.name: e for e in entities if e.fill.release_body}
    stages = [s for _, s, _ in solver.stages] if hasattr(solver, 'stages') else [solver]
    for stage in stages:
        for name, start, end in stage.measures.spans:
            if name in configs:
                release = ContainedRelease(model, configs[name], start, end)
                stage.measures.emitters[name] = release
                release.reset()
