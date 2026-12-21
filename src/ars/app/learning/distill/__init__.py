"""Online teacher -> student policy distillation (OmniReset-style). Never imports another learning method.

One module per responsibility:
- ``sources``: the data source: who drives each step and which episodes are kept (modes bc, dagger, opd).
- ``buffer``: the on-GPU frame ring with delayed episode commit and history sampling.
- ``student``: the student network (multi-camera image trunks + proprio history -> Gaussian action, aux heads).
- ``losses``: Gaussian KL (forward / reverse) and auxiliary losses.
- ``images``: image sources: the environment's camera observations, or a synthetic keypoint stub.
- ``runner``: the collect / learn / evaluate loop over a ``DistillEnv`` (protocol in runner.py).

The teacher is any callable ``obs -> (mean, std)``; the playground glue loads it (e.g. an rsl_rl PPO checkpoint), so
this package does not depend on how the teacher was trained.
"""
