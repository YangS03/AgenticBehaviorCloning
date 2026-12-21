"""Image sources for the student: ``ImageSource`` is what the distill runner reads every step.

- ``KeypointCameras`` (stub): renders coloured Gaussian blobs at projected 3D points (body origins or points fixed in
  bodies) into low-res RGB images of pinhole cameras; each camera is mounted on a body (a wrist camera on the TCP body)
  or fixed in the world with its pose randomised per episode (look-at a target from a random position in a box). It
  exercises the multi-camera student and the per-episode camera randomisation until real renders are available.
- ``CameraObservations``: the environment's batched camera observations (``camera.<id>.rgb``, uint8 (W, h, w, 3) or
  (W, 3, h, w)) read through a provider callable (RLEnv camera fields, app.learning.cameras).

Both return uint8 (W, cameras, 3, h, w) and have ``reset(mask)`` (new episode in the masked worlds).
"""
import math

import torch


def _quat_rotate(q, v):
    t = 2 * torch.cross(q[..., :3], v, dim=-1)
    return v + q[..., 3:] * t + torch.cross(q[..., :3], t, dim=-1)


def _quat_conj(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def look_at(eye, target):
    """World->camera rotation matrices (W, 3, 3), camera looking along +z, x right, y down (OpenCV)."""
    forward = torch.nn.functional.normalize(target - eye, dim=-1)
    up = torch.tensor([0., 0., 1.], device=eye.device).expand_as(forward)
    # Looking (nearly) straight down: image up is world +y instead.
    vertical = forward[..., 2:].abs() > .999
    up = torch.where(vertical, torch.tensor([0., 1., 0.], device=eye.device).expand_as(forward), up)
    right = torch.nn.functional.normalize(torch.cross(forward, up, dim=-1), dim=-1)
    down = torch.cross(forward, right, dim=-1)
    return torch.stack((right, down, forward), -2)


class KeypointCameras:
    def __init__(self, cameras, points, *, worlds, size, device, seed=0, fov_deg=70., blob_px=1.5):
        """``cameras``: [{mount: body index, pose: [x y z qx qy qz qw] in the body (camera z = view axis)} or
        {eye_box_m: [[x y z] min, max], target_m: [x y z], target_jitter_m: r} (world, re-drawn per episode)].
        ``points``: [(body index, [x y z] in the body, [r g b] 0-1)]; ``size``: image side in pixels, or [width,
        height] (``fov_deg`` is the horizontal field of view)."""
        self.device, self.worlds = torch.device(device), worlds
        self.width, self.height = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        self.size = max(self.width, self.height)
        self.specs = cameras
        self.body = torch.tensor([p[0] for p in points], dtype=torch.long, device=self.device)
        self.local = torch.tensor([p[1] for p in points], dtype=torch.float32, device=self.device)
        self.colour = torch.tensor([p[2] for p in points], dtype=torch.float32, device=self.device)
        self.focal = .5 * self.width / math.tan(math.radians(fov_deg) / 2)
        self.blob = blob_px
        self.u = (torch.arange(self.width, dtype=torch.float32, device=self.device) + .5).view(1, 1, self.width)
        self.v = (torch.arange(self.height, dtype=torch.float32, device=self.device) + .5).view(1, self.height, 1)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.fixed = {}      # camera index -> (eye (W, 3), rotation (W, 3, 3))
        self.reset(torch.ones(worlds, dtype=torch.bool, device=self.device))

    @property
    def cameras(self):
        return len(self.specs)

    def reset(self, mask):
        for k, spec in enumerate(self.specs):
            if 'mount' in spec:
                continue
            low, high = (torch.tensor(b, dtype=torch.float32, device=self.device) for b in spec['eye_box_m'])
            u = torch.rand((self.worlds, 3), generator=self.generator, device=self.device)
            eye = low + u * (high - low)
            target = torch.tensor(spec['target_m'], dtype=torch.float32, device=self.device).expand(self.worlds, 3)
            jitter = spec.get('target_jitter_m', 0.)
            if jitter:
                target = target + jitter * (2 * torch.rand((self.worlds, 3), generator=self.generator, device=self.device) - 1)
            rotation = look_at(eye, target)
            if k in self.fixed:
                old_eye, old_rotation = self.fixed[k]
                eye = torch.where(mask[:, None], eye, old_eye)
                rotation = torch.where(mask[:, None, None], rotation, old_rotation)
            self.fixed[k] = eye, rotation

    def _camera(self, k, body_q):
        spec = self.specs[k]
        if 'mount' not in spec:
            return self.fixed[k]
        mount = body_q[:, spec['mount']]
        local = torch.tensor(spec['pose'], dtype=torch.float32, device=self.device)
        eye = mount[:, :3] + _quat_rotate(mount[:, 3:7], local[:3].expand(self.worlds, 3))
        q = _quat_mul(mount[:, 3:7], local[3:].expand(self.worlds, 4))
        # Rows of the world->camera rotation are the camera axes in the world.
        axes = torch.stack([_quat_rotate(q, torch.eye(3, device=self.device)[i].expand(self.worlds, 3)) for i in range(3)], 1)
        return eye, axes

    def __call__(self, body_q):
        """body_q (W, bodies, 7) -> uint8 (W, cameras, 3, height, width)."""
        pose = body_q[:, self.body].float()
        world = pose[..., :3] + _quat_rotate(pose[..., 3:7], self.local.expand(len(pose), -1, -1))   # (W, P, 3)
        images = []
        for k in range(self.cameras):
            eye, rotation = self._camera(k, body_q.float())
            local = torch.einsum('wij,wpj->wpi', rotation, world - eye[:, None])
            z = local[..., 2].clamp(min=1e-3)
            px = self.focal * local[..., 0] / z + self.width / 2
            py = self.focal * local[..., 1] / z + self.height / 2
            visible = (local[..., 2] > 1e-3).float()
            radius = (self.blob * self.width / 64 * .3 / z).clamp(.75, self.size / 4)     # blob_px at 0.3 m (for a 64 px wide image), nearer = larger
            weight = torch.exp(-((self.u[None] - px[..., None, None]).square() + (self.v[None] - py[..., None, None]).square())
                               / (2 * radius[..., None, None].square())) * visible[..., None, None]           # (W, P, h, w)
            image = torch.einsum('wphv,pc->wchv', weight, self.colour).clamp(0, 1)
            images.append(image)
        return (torch.stack(images, 1) * 255).to(torch.uint8)


def _quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz), -1)


class CameraObservations:
    """The env's camera observations: ``provider()`` -> {camera id: uint8 (W, h, w, 3) or (W, 3, h, w)}."""

    def __init__(self, provider, ids):
        self.provider, self.ids = provider, list(ids)

    @property
    def cameras(self):
        return len(self.ids)

    def reset(self, mask):
        pass   # camera pose randomisation belongs to the environment

    def __call__(self, body_q=None):
        frames = self.provider()
        images = []
        for camera in self.ids:
            image = frames[f'camera.{camera}.rgb']
            images.append(image.permute(0, 3, 1, 2) if image.shape[-1] == 3 else image)
        return torch.stack(images, 1).to(torch.uint8)


class OnBodies:
    """An image source bound to a body-pose reader: ``OnBodies(KeypointCameras(...), env.body_q)()``."""

    def __init__(self, cameras, body_q):
        self.source, self.body_q = cameras, body_q

    @property
    def cameras(self):
        return self.source.cameras

    def reset(self, mask):
        self.source.reset(mask)

    def __call__(self):
        return self.source(self.body_q())
