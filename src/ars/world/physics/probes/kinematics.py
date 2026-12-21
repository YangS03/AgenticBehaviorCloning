"""Device TCP Jacobians from the physics model; no physical state is mutated."""
from types import SimpleNamespace

import newton
import numpy as np
import torch
import warp as wp


class TCPJacobian:
    """The (W, 6, J) world-frame TCP Jacobian of ``body`` in every world of a WorldExecution, or of the one world of
    an Execution (no layout: the whole model is world 0)."""

    def __init__(self, execution, body, dofs, local_position):
        self.model = model = execution.model
        layout = getattr(execution, 'layout', None) or SimpleNamespace(count=1, bodies=model.body_count,
                                                                        dofs=model.joint_dof_count)
        children = model.joint_child.numpy()
        starts = model.articulation_start.numpy()
        qd_starts = model.joint_qd_start.numpy()
        joints = [int(np.flatnonzero(children == body + w * layout.bodies)[0]) for w in range(layout.count)]
        articulations = np.searchsorted(starts, joints, side='right') - 1
        mask = np.zeros(model.articulation_count, dtype=bool)
        mask[articulations] = True
        self.mask = wp.array(mask, dtype=wp.bool, device=model.device)
        dev = str(model.device)
        self.articulations = torch.tensor(articulations, device=dev)
        self.rows = torch.tensor([(j - starts[a]) * 6 for j, a in zip(joints, articulations)], device=dev)[:, None] + torch.arange(6, device=dev)
        self.cols = torch.tensor([[d + w * layout.dofs - qd_starts[starts[a]] for d in dofs]
                                  for w, a in enumerate(articulations)], device=dev)
        self.offset = torch.tensor(np.asarray(local_position) - model.body_com.numpy()[body], dtype=torch.float32, device=dev)
        self.body = body
        self.matrix = wp.empty((model.articulation_count, model.max_joints_per_articulation * 6,
                                model.max_dofs_per_articulation), dtype=float, device=model.device)
        self.subspaces = wp.empty(model.joint_dof_count, dtype=wp.spatial_vector, device=model.device)
        self.tensor = wp.to_torch(self.matrix)

    def __call__(self, view):
        state = SimpleNamespace(joint_q=wp.from_torch(view['joint_q'].flatten()),
                                body_q=wp.from_torch(view['body_q'].reshape(-1, 7), dtype=wp.transform))
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.tensor.device))) if self.tensor.is_cuda else wp.ScopedDevice('cpu'):
            newton.eval_jacobian(self.model, state, self.matrix, self.subspaces, mask=self.mask)
        jacobian = self.tensor[self.articulations[:, None, None], self.rows[:, :, None], self.cols[:, None, :]]
        quat = view['body_q'][:, self.body, 3:7]
        xyz = quat[:, :3]
        offset = self.offset.expand_as(xyz)
        cross = 2 * torch.linalg.cross(xyz, offset)
        offset = offset + quat[:, 3:] * cross + torch.linalg.cross(xyz, cross)
        linear, angular = jacobian[:, :3], jacobian[:, 3:]
        return torch.cat((linear + torch.linalg.cross(angular.transpose(1, 2), offset[:, None, :]).transpose(1, 2), angular), 1)
