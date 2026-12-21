# SPDX-License-Identifier: Apache-2.0
"""Throughput of camera observations at training scale: per policy step, physics (``--decimation`` substeps) and the
camera capture of every camera in cameras.json, render randomisation on and off. One JSON line per setting.

    python examples/playground/sgs-yam/vision/bench.py <task.json> <cache> [--worlds 1024] [--size 224x126]
"""
import argparse
import json
import time

import torch

from rig import build, reset_all


def timed(fn, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('task'), p.add_argument('cache')
    p.add_argument('--worlds', type=int, default=1024)
    p.add_argument('--size', default='224x126')
    p.add_argument('--decimation', type=int, default=10)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--dr', nargs='+', default=['off', 'on'])
    a = p.parse_args()
    w, h = (int(v) for v in a.size.split('x'))
    for dr in a.dr:
        fleet, cameras = build(a.task, a.worlds, a.cache, size=(w, h), dr=dr == 'on')
        e = fleet.execution
        reset_all(fleet, cameras)
        for _ in range(3):  # warm-up: kernel loads, delay rings, JPEG tables
            e.step(a.decimation)
            cameras.capture(1, a.decimation / 100.)
        physics = timed(lambda: e.step(a.decimation), a.repeats)
        capture = timed(lambda: cameras.capture(1, a.decimation / 100.), a.repeats)
        images = a.worlds * len(cameras.cameras)
        print(json.dumps(dict(worlds=a.worlds, size=[w, h], dr=dr, cameras=sorted(cameras.cameras),
                              physics_ms=round(physics, 2), capture_ms=round(capture, 2),
                              policy_step_ms=round(physics + capture, 2), img_s=round(images / capture * 1e3),
                              memory_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)) | cameras.stats()),
              flush=True)
        cameras.close()
        fleet.close()


if __name__ == '__main__':
    main()
