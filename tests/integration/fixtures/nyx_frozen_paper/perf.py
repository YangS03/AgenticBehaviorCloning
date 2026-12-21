"""Measure Nyx capture after a texel edit on a frozen wet sheet."""
from ars.base.contracts.physics.effects import effect

PERF_SPEC = dict(renderer='nyx_fast', sim_seconds=1., warmup_steps=0, use_cuda_graph=False,
                 width=480, height=270, render_frames=16, render_warmup=4,
                 camera=dict(eye=[.05, -.55, 1.25], target=[0., 0., .86],
                             intrinsics=dict(fx=270., fy=270., cx=239.5, cy=134.5)),
                 options=dict(spp=24, denoise=True, transmission=True))


def before_render(execution, frame):
    x = .02 + frame * .002
    canvas = effect(execution, 'writing').canvas('letter_canvas')
    canvas.deposit_stroke(x, .03, x + .03, .04, .003, .08, (.03, .01, 0.))
