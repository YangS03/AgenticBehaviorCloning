"""MuJoCo's fluid model on Newton SolverMuJoCo: the medium (opt density / viscosity / wind, passed as SolverMuJoCo
options by assembly) and per-entity ellipsoid geoms (SceneConfig.fluid.ellipsoids).

Newton 1.9 forwards the medium options to MuJoCo C and MuJoCo-Warp but has no field for geom fluidshape/fluidcoef, so
fluid_solver(base, ...) writes them into the MjSpec before Newton compiles it; MuJoCo's compiler then derives the
virtual mass and inertia, and MuJoCo-Warp 4.1 (passive._fluid_force) runs the same ellipsoid model as MuJoCo C.

MuJoCo's default (inertia-box) model takes the box along the body's principal inertia axes. Newton re-diagonalises
every body inertia with wp.eig3 when it writes inertial properties (SolverMuJoCo._update_model_inertial_properties),
and for a cube or sphere, whose moments are equal, the eigenvectors and so body_iquat are arbitrary: a falling cube was
dragged as a tilted box (15 % faster, drifting sideways). fluid_solver writes bodies whose Newton inertia is diagonal
(off-diagonal terms at most DIAGONAL_NOISE of the trace) back in their own axes (identity iquat); other bodies keep
Newton's principal frame.
"""
import warp as wp

from ars.world.physics.backends.mujoco.extension import SpecMutator

DIAGONAL_NOISE = 1e-6


@wp.kernel
def _body_axes(mjc_body_to_newton: wp.array2d(dtype=int), inertia: wp.array(dtype=wp.mat33),
               body_inertia: wp.array2d(dtype=wp.vec3), body_iquat: wp.array2d(dtype=wp.quat)):
    world, body = wp.tid()
    b = mjc_body_to_newton[world, body]
    if b < 0:
        return
    I = inertia[b]
    noise = DIAGONAL_NOISE * (I[0, 0] + I[1, 1] + I[2, 2])
    if wp.abs(I[0, 1]) <= noise and wp.abs(I[0, 2]) <= noise and wp.abs(I[1, 2]) <= noise:
        body_inertia[world, body] = wp.vec3(I[0, 0], I[1, 1], I[2, 2])
        body_iquat[world, body] = wp.quat(1., 0., 0., 0.)  # MuJoCo-Warp stores wxyz


def medium(config):
    """True when the scene's solver_options set a fluid medium."""
    o = config.solver_options
    return o is not None and bool(o.density or o.viscosity or (o.wind and any(o.wind)))


def ellipsoid_shapes(model, config):
    """{Newton shape index: fluidcoef} for every shape on the bodies of the ellipsoid entities, or {}."""
    fluid = config.fluid
    if fluid is None or not fluid.ellipsoids:
        return {}
    labels = list(model.body_label)
    shape_body = model.shape_body.numpy()
    shapes = {}
    for row in fluid.ellipsoids:
        found = {s: row.coefficients for s, b in enumerate(shape_body)
                 if b >= 0 and (labels[b] == row.entity or labels[b].startswith(row.entity + '/'))}
        if not found:
            raise ValueError(f'fluid.ellipsoids: entity {row.entity!r} has no shapes')
        shapes.update(found)
    return shapes


def fluid_solver(base, shapes):
    """A SolverMuJoCo subclass of base that compiles the geoms of `shapes` ({Newton shape: fluidcoef}) with
    fluidshape="ellipsoid" and keeps diagonal inertia in the body axes."""

    class SolverMuJoCo(base):
        def _init_pairs(self, model, spec, shape_mapping, template_world):
            # Called after every geom exists and before spec.compile(); shape_mapping covers the template world.
            result = super()._init_pairs(model, spec, shape_mapping, template_world)
            for shape, coefficients in shapes.items():
                name = shape_mapping.get(shape)
                geom = spec.geom(name) if name is not None else None
                if geom is not None:
                    geom.fluid_ellipsoid = 1.
                    geom.fluid_coefs = list(coefficients)
            return result

        def _update_model_inertial_properties(self):
            super()._update_model_inertial_properties()  # the CPU path copies mjw_model into mj_model afterwards
            if self.model.body_count:
                wp.launch(_body_axes, self.mjc_body_to_newton.shape, inputs=[self.mjc_body_to_newton, self.model.body_inertia],
                          outputs=[self.mjw_model.body_inertia, self.mjw_model.body_iquat], device=self.model.device)

    return SolverMuJoCo


SPEC_MUTATOR = SpecMutator('fluid', lambda model, config: bool(ellipsoid_shapes(model, config)) or medium(config),
                           lambda base, model, config: fluid_solver(base, ellipsoid_shapes(model, config)))
