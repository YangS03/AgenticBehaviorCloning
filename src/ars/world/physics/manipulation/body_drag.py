# SPDX-License-Identifier: Apache-2.0
"""Spatial drag of any movable model body by its label (articulation debugging).

The configured rigid drag (``Execution.drag_rigid``) only reaches free bodies
named in the scene config. ``BodyDrag`` pulls *any* body that has a non-fixed
joint between it and the world -- one link of an imported articulated object --
with the same clamped PD wrench, so the joints, limits, equality constraints and
contacts of the model alone decide how the link moves. Nothing here writes a
joint coordinate.

Robot instances are controlled through their TCP/control targets and grippers,
so their links are refused: a second, joint-level control path would fight the
controller and only add to what the user has to reason about.

The wrench kernel exists only while a drag is held: the first attach allocates
one :class:`~ars.world.physics.manipulation.dragging.ObjectDragger` and the owner asks the caller to
recapture its CUDA graph, release drops it again. An editor that never uses the
tool therefore steps exactly the graph it stepped before.
"""
from __future__ import annotations
from collections.abc import Callable, Sequence

import newton

from ars.world.physics.manipulation.dragging import ObjectDragger


class BodyDrag:
    """Hold at most one model body at a target pose through the simulation.

    Args:
        model: The finalized Newton model.
        dragger: Factory for the wrench owner; ``ObjectDragger`` by default.
        robots: Robot instance names; bodies labelled ``<instance>/...`` are refused.
    """

    def __init__(self, model, *, dragger: Callable = ObjectDragger, robots: Sequence[str] = ()) -> None:
        self.model = model
        self._factory = dragger
        self.robots = tuple(str(name) for name in robots)
        self.dragger = None
        self.body = None
        self.body_index = -1
        self.effective_mass = 0.0
        self._topology = None

    def _tree(self):
        # Built on first use only, so an unused owner costs nothing at load.
        if self._topology is None:
            parent = self.model.joint_parent.numpy().tolist()
            child = self.model.joint_child.numpy().tolist()
            kind = self.model.joint_type.numpy().tolist()
            inbound = {int(c): j for j, c in enumerate(child)}
            children = {}
            for j, c in enumerate(child):
                children.setdefault(int(parent[j]), []).append(int(c))
            mass = self.model.body_mass.numpy().astype(float).tolist()
            labels = [str(label) for label in self.model.body_label]
            self._topology = dict(parent=parent, kind=kind, inbound=inbound, children=children, mass=mass, labels=labels)
        return self._topology

    def resolve(self, body: str) -> int:
        """The body index of ``body``; ValueError when unknown or ambiguous."""
        labels = self._tree()['labels']
        matches = [index for index, label in enumerate(labels) if label == body]
        if len(matches) != 1:
            raise ValueError('unknown body label' if not matches else 'ambiguous body label')
        return matches[0]

    def robot(self, body: str):
        """The robot instance owning ``body``, or None."""
        return next((name for name in self.robots if body.startswith(name + '/')), None)

    def movable(self, index: int) -> bool:
        """Whether any joint between ``index`` and the world can move."""
        tree = self._tree()
        seen = set()
        while index >= 0 and index not in seen:
            seen.add(index)
            joint = tree['inbound'].get(index)
            if joint is None:
                return False
            if int(tree['kind'][joint]) != int(newton.JointType.FIXED):
                return True
            index = int(tree['parent'][joint])
        return False

    def subtree_mass(self, index: int) -> float:
        """Mass of ``index`` and every body hanging below it [kg]."""
        tree = self._tree()
        total, stack, seen = 0.0, [index], set()
        while stack:
            body = stack.pop()
            if body in seen:
                continue
            seen.add(body)
            total += tree['mass'][body]
            stack.extend(tree['children'].get(body, ()))
        return total

    @property
    def active(self) -> bool:
        return self.dragger is not None and self.dragger.active

    def attach(self, body: str, position: Sequence[float], quat_xyzw: Sequence[float]) -> bool:
        """Pull ``body`` towards a pose; True when a kernel was newly added.

        A different body replaces the held one without reallocating, so only the
        first attach after a release changes what a captured graph must launch.
        """
        index = self.resolve(body)
        robot = self.robot(body)
        if robot is not None:
            raise ValueError(f'body belongs to robot {robot!r}; robots are moved through their TCP/control targets, not body drag')
        if not self.movable(index):
            raise ValueError('body is welded to the world; no joint can move it')
        mass = self.subtree_mass(index)
        if not mass > 0.0:
            raise ValueError('body subtree has no mass to drag')
        created = self.dragger is None
        if created:
            self.dragger = self._factory(self.model)
        self.dragger.attach(index, position, quat_xyzw, effective_mass=mass)
        self.body, self.body_index, self.effective_mass = body, index, mass
        return created

    def release(self) -> bool:
        """Drop the held body and its kernel; True when there was one."""
        dropped = self.dragger is not None
        if dropped:
            self.dragger.detach()
        self.dragger = None
        self.body, self.body_index, self.effective_mass = None, -1, 0.0
        return dropped

    def apply(self, state, dt=None) -> None:
        """Add the wrench; a no-op while nothing is held."""
        if self.dragger is not None:
            self.dragger.apply(state, dt)

    def state(self):
        """The held drag as plain data, or None."""
        if not self.active:
            return None
        return dict(body=self.body, body_index=self.body_index, active=True,
                    target=self.dragger._target_host[0].tolist(), effective_mass=self.effective_mass)
