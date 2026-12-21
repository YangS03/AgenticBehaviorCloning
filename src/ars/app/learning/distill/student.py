"""Student policy: images of N cameras + proprioception over H frames -> Gaussian action and auxiliary predictions.

Per frame, every camera image goes through an image trunk to a ``feature`` vector: one trunk per camera
(``trunk: per_camera``, the default: wrist and third-person views look nothing alike) or one shared trunk plus a learned
camera-id embedding added to its feature (``trunk: shared``: half the parameters, same compute). Camera features and
the frame's proprioception are concatenated, the H frames stacked (oldest first) and fed to an MLP (``hidden``, default
4 x 512) whose output is the action mean and log-std (clamped to [min_std, max_std]). Auxiliary heads (one linear layer
each, on the last hidden layer) predict privileged quantities (board pose, part pose, phase, progress, held) that the
loss supervises from simulation; they are not used to act.

Trunks: ``resnet18`` (torchvision, ImageNet-pretrained when ``pretrained`` and its weights are available locally;
the final fc dropped, 512 -> feature), ``cnn`` (a small 4-layer conv net for low-res images), ``none`` (proprio only,
no cameras). Images are uint8 (B, H, cameras, 3, h, w); they are scaled to [0, 1] and, for resnet18, ImageNet-
normalised inside the network.
"""
import math

import torch
from torch import nn

DEFAULTS = dict(cameras=1, encoder='cnn', trunk='per_camera', pretrained=False, feature=128, history=5,
                hidden=[512, 512, 512, 512], min_std=1e-3, max_std=1.)
_MEAN, _STD = (.485, .456, .406), (.229, .224, .225)


def _trunk(encoder, feature, pretrained):
    if encoder == 'resnet18':
        from torchvision.models import ResNet18_Weights, resnet18
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Linear(512, feature)
        return net
    if encoder == 'cnn':
        return nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.ELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
                             nn.Conv2d(64, 64, 3, 2, 1), nn.ELU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ELU(),
                             nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256, feature))
    raise ValueError(f'student encoder: resnet18, cnn or none, not {encoder!r}')


class Student(nn.Module):
    def __init__(self, config, *, proprio, actions, aux=()):
        """``config``: DEFAULTS keys; ``proprio`` width per frame; ``actions`` width; ``aux`` [(name, width, kind)]."""
        super().__init__()
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'student config: unknown keys {sorted(unknown)}')
        self.config = c = {**DEFAULTS, **config}
        if c['trunk'] not in ('per_camera', 'shared'):
            raise ValueError("student trunk: 'per_camera' or 'shared'")
        self.cameras = 0 if c['encoder'] == 'none' else int(c['cameras'])
        self.history, self.actions = int(c['history']), actions
        if self.cameras:
            count = self.cameras if c['trunk'] == 'per_camera' else 1
            self.trunks = nn.ModuleList(_trunk(c['encoder'], c['feature'], c['pretrained']) for _ in range(count))
            self.camera_id = nn.Embedding(self.cameras, c['feature']) if c['trunk'] == 'shared' else None
            self.register_buffer('mean', torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer('std', torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)
        width = self.history * (self.cameras * c['feature'] + proprio)
        layers = []
        for size in c['hidden']:
            layers += [nn.Linear(width, size), nn.ELU()]
            width = size
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(width, 2 * actions)
        self.aux = nn.ModuleDict({name: nn.Linear(width, size) for name, size, _ in aux})
        self.log_min, self.log_max = math.log(c['min_std']), math.log(c['max_std'])

    def encode(self, images):
        """(B, H, cameras, 3, h, w) uint8 -> (B, H, cameras * feature)."""
        B, H, C = images.shape[:3]
        x = images.flatten(0, 1).float() / 255.                                     # (B H, C, 3, h, w)
        if self.config['encoder'] == 'resnet18':
            x = (x - self.mean[:, None]) / self.std[:, None]
        if self.camera_id is None:
            features = [trunk(x[:, k].contiguous(memory_format=torch.channels_last)) for k, trunk in enumerate(self.trunks)]
        else:
            shared = self.trunks[0](x.flatten(0, 1).contiguous(memory_format=torch.channels_last)).unflatten(0, (B * H, C))
            features = [shared[:, k] + self.camera_id.weight[k] for k in range(C)]
        return torch.cat(features, -1).unflatten(0, (B, H))

    def forward(self, proprio, images=None, features=None):
        """proprio (B, H, P), images (B, H, cameras, 3, h, w) or None -> (mean, std, {aux name: (B, width)}).
        ``features`` (B, H, cameras * feature), already encoded images (an actor encodes each new frame once and keeps
        a history of features), replaces ``images``."""
        if self.cameras and features is None:
            features = self.encode(images)
        frames = proprio if not self.cameras else torch.cat((features, proprio), -1)
        hidden = self.mlp(frames.flatten(1))
        mean, log_std = self.head(hidden).chunk(2, -1)
        std = log_std.clamp(self.log_min, self.log_max).exp()
        return mean, std, {name: head(hidden) for name, head in self.aux.items()}
