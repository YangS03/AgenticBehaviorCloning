"""Warm capture cost of one polyethylene sheet on the regression scene."""
PERF_SPEC = dict(renderer='nyx_fast', sim_seconds=.05, warmup_steps=1, use_cuda_graph=False,
                 width=1280, height=720, render_warmup=5, render_frames=40,
                 options=dict(spp=24, denoise=True), camera=dict(eye=[0., -.05, .52], target=[0., 0., .12]))
