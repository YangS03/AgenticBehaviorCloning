# SPDX-License-Identifier: Apache-2.0
"""Cables as Newton particles and springs that SolverMuJoCo turns into one MuJoCo 1-D flex each.

Newton's MuJoCo converter (newton.solvers.mujoco.add_flex) makes every vertex a body with three slide joints and the
cable a 1-D flex with MuJoCo's discrete-elastic-rod bending (young), an equality on its edge lengths and capsule
contact of the cable radius. It creates no per-edge twist joints, so torsion is not simulated. An anchored vertex has
zero mass: the converter places it as a static body at its rest position. The MuJoCo time constants of the flex are
set by world.physics.effects.mujoco.cables.
"""


def build_cables(builder, cables, cuts=None):
    """Appends each cable, or each of its pieces when `cuts` (world.physics.effects.common.cutting.cables.CableCuts) holds them;
    returns (name, particle_start, particle_end) per cable or piece. A piece is a flex of its own over its rest polyline
    (the cable's straight rest line at the piece's material coordinates) with the cable's mass per metre."""
    if not cables:
        return ()
    import warp as wp
    import newton
    spans = []
    for cable in cables:
        rows = [(cable.name, None)] if cuts is None else [(p.name, s) for p, s in cuts.layout(cable)]
        for name, coordinates in rows:
            if coordinates is None:
                points = cable.points()
                mass = cable.mass / len(points)
                fixed = {0} if 'start' in cable.anchors else set()
                if 'end' in cable.anchors:
                    fixed.add(len(points) - 1)
            else:
                points = [cable.point_at(s) for s in coordinates]
                mass = cable.mass * (coordinates[-1] - coordinates[0]) / cable.length / len(points)
                fixed = {0} if 'start' in cable.anchors and coordinates[0] == 0. else set()
                if 'end' in cable.anchors and coordinates[-1] == cable.length:
                    fixed.add(len(points) - 1)
            start = builder.particle_count
            for i, point in enumerate(points):
                builder.add_particle(pos=wp.vec3(*point), vel=wp.vec3(0., 0., 0.), mass=0. if i in fixed else mass,
                                     radius=cable.radius)
            first = builder.spring_count
            for i in range(len(points) - 1):
                # Stiffness only marks the edge as constrained: under the discrete integrator the flex holds edge
                # lengths with its equality (add_flex edgeequality), not with spring forces.
                builder.add_spring(start + i, start + i + 1, 1., 0., control=0.)
            newton.solvers.mujoco.add_flex(
                builder, springs=list(range(first, builder.spring_count)), label=name, young=cable.young, poisson=0.,
                damping=cable.damping, edgeequality=True, radius=cable.radius, friction=(cable.friction, .005, .0001))
            spans.append((name, start, builder.particle_count))
    return tuple(spans)
