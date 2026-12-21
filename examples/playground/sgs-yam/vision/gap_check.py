# SPDX-License-Identifier: Apache-2.0
"""Sim-to-real gap checks on camera frames, from frozen image features (torchvision ResNet-18, ImageNet weights, or a
student encoder checkpoint later). Writes one JSON report.

    python gap_check.py --real <dir> --sim <dir> [--paired <dir>] [--aux <predictions.json>] --out report.json

- ``kid``: kernel inception distance (unbiased MMD^2, cubic polynomial kernel, mean +- std over subsets) between the
  real frames and the randomised sim frames; KID, not FID: unbiased for a few hundred frames.
- ``probe``: a logistic-regression probe separating sim from real on held-out frames; accuracy near 1 = the features
  still tell them apart. ``nn``: the fraction of real frames whose nearest neighbour (excluding itself) is a sim frame,
  and the median real-to-nearest-sim distance over the median sim-to-nearest-sim distance (about 1 = inside the cloud).
- ``paired`` (frames with the same file name in --real and --paired, e.g. sim rendered at the real joint state):
  per-frame distance of unit-normalised ResNet feature maps (LPIPS without its learned weights).
- ``aux`` (--aux: [{frame, pred: {board_xy_m, board_yaw_deg}, ref: {...}}]): board xy and yaw errors of a model's
  auxiliary pose head against a reference pose (the measured placement, or the goal pose of a seated part), and the
  fraction within the real-trial gate (xy <= 5 mm, yaw <= 3 deg).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

GATE_XY_M, GATE_YAW_DEG = .005, 3.
IMAGES = ('*.png', '*.jpg', '*.jpeg')


def frames(folder):
    return sorted(p for pattern in IMAGES for p in Path(folder).glob(pattern))


class Features:
    """ResNet-18 (ImageNet) on frames resized to ``size`` [w, h]: pooled 512-d features and the layer1..4 maps."""

    def __init__(self, size, device):
        import torchvision
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        self.net = torchvision.models.resnet18(weights=weights).eval().to(device)
        self.mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
        self.size, self.device = size, device

    def load(self, paths):
        from PIL import Image
        arrays = [np.asarray(Image.open(p).convert('RGB').resize(self.size, Image.BILINEAR)) for p in paths]
        x = torch.from_numpy(np.stack(arrays)).to(self.device).permute(0, 3, 1, 2).float() / 255.
        return (x - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, paths, batch=64, maps=False):
        pooled, layers = [], []
        for i in range(0, len(paths), batch):
            n = self.net
            x = n.maxpool(n.relu(n.bn1(n.conv1(self.load(paths[i:i + batch])))))
            out = []
            for layer in (n.layer1, n.layer2, n.layer3, n.layer4):
                x = layer(x)
                out.append(x)
            pooled.append(torch.flatten(n.avgpool(x), 1).cpu())
            if maps:
                layers.append(out)
        pooled = torch.cat(pooled).double()
        if not maps:
            return pooled
        return pooled, [torch.cat([b[k] for b in layers]) for k in range(4)]


def kid(x, y, subsets=100, subset=1000, seed=0):
    """Unbiased MMD^2 with k(a, b) = (a.b / d + 1)^3 over random subsets (as in Binkowski et al. 2018)."""
    g = torch.Generator().manual_seed(seed)
    m = min(subset, len(x), len(y))
    d = x.shape[1]
    values = []
    for _ in range(subsets):
        a = x[torch.randperm(len(x), generator=g)[:m]]
        b = y[torch.randperm(len(y), generator=g)[:m]]
        kxx, kyy, kxy = (a @ a.T / d + 1) ** 3, (b @ b.T / d + 1) ** 3, (a @ b.T / d + 1) ** 3
        off = (kxx.sum() - kxx.diagonal().sum() + kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
        values.append(float(off - 2 * kxy.mean()))
    return dict(mean=float(np.mean(values)), std=float(np.std(values)), subset=m, subsets=subsets)


def probe(real, sim, seed=0, steps=500):
    """Held-out accuracy of a logistic regression (sim = 1) on standardised features, balanced classes, 70/30 split."""
    g = torch.Generator().manual_seed(seed)
    n = min(len(real), len(sim))
    x = torch.cat((real[torch.randperm(len(real), generator=g)[:n]], sim[torch.randperm(len(sim), generator=g)[:n]]))
    y = torch.cat((torch.zeros(n), torch.ones(n))).double()
    order = torch.randperm(2 * n, generator=g)
    x, y = x[order], y[order]
    cut = int(.7 * len(x))
    mu, sd = x[:cut].mean(0), x[:cut].std(0) + 1e-6
    x = (x - mu) / sd
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x[:cut] @ w + b, y[:cut]) + 1e-3 * w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        accuracy = float(((x[cut:] @ w + b > 0).double() == y[cut:]).double().mean())
    return dict(held_out_accuracy=accuracy, frames_per_class=n, held_out=len(x) - cut)


def nearest(real, sim):
    both = torch.cat((real, sim))
    dist = torch.cdist(real, both)
    dist[torch.arange(len(real)), torch.arange(len(real))] = math.inf
    to_sim = torch.cdist(real, sim).min(1).values
    sim_self = torch.cdist(sim, sim)
    sim_self.fill_diagonal_(math.inf)
    return dict(real_nn_is_sim=float((dist.argmin(1) >= len(real)).double().mean()),
                real_to_sim_over_sim_to_sim=float(to_sim.median() / sim_self.min(1).values.median()))


def paired(features, real_dir, paired_dir):
    names = sorted({p.name for p in frames(real_dir)} & {p.name for p in frames(paired_dir)})
    if not names:
        return None
    _, a = features([Path(real_dir) / n for n in names], maps=True)
    _, b = features([Path(paired_dir) / n for n in names], maps=True)
    per = sum(((fa / (fa.norm(dim=1, keepdim=True) + 1e-10) - fb / (fb.norm(dim=1, keepdim=True) + 1e-10))
               .square().sum(1).mean((1, 2))) for fa, fb in zip(a, b)).cpu()
    return dict(frames=len(names), mean=float(per.mean()), median=float(per.median()), max=float(per.max()),
                worst=[names[i] for i in per.argsort(descending=True)[:5].tolist()])


def aux(path):
    rows = json.loads(Path(path).read_text())
    xy = np.array([np.hypot(*np.subtract(r['pred']['board_xy_m'], r['ref']['board_xy_m'])) for r in rows])
    yaw = np.array([abs((r['pred']['board_yaw_deg'] - r['ref']['board_yaw_deg'] + 180.) % 360. - 180.) for r in rows])
    ok = (xy <= GATE_XY_M) & (yaw <= GATE_YAW_DEG)
    return dict(frames=len(rows), xy_mm_median=float(np.median(xy) * 1e3), xy_mm_p90=float(np.quantile(xy, .9) * 1e3),
                yaw_deg_median=float(np.median(yaw)), yaw_deg_p90=float(np.quantile(yaw, .9)),
                within_gate=float(ok.mean()), gate=dict(xy_m=GATE_XY_M, yaw_deg=GATE_YAW_DEG))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--real', required=True), p.add_argument('--sim', required=True)
    p.add_argument('--paired'), p.add_argument('--aux')
    p.add_argument('--size', default='224x126', help='frames are resized to this before the features')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    features = Features(tuple(int(v) for v in a.size.split('x')), device)
    real_paths, sim_paths = frames(a.real), frames(a.sim)
    if len(real_paths) < 10 or len(sim_paths) < 10:
        raise SystemExit(f'need at least 10 frames each: real {len(real_paths)}, sim {len(sim_paths)}')
    real, sim = features(real_paths), features(sim_paths)
    report = dict(features='torchvision resnet18 IMAGENET1K_V1 avgpool', size=a.size, real=len(real_paths),
                  sim=len(sim_paths), kid=kid(real, sim), probe=probe(real, sim), nn=nearest(real, sim))
    if a.paired:
        report['paired'] = paired(features, a.real, a.paired)
    if a.aux:
        report['aux'] = aux(a.aux)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
