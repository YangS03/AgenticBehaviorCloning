"""Carriage travel in millimetres: `pushed_mm` while the finger pushes the wheel along the slide, `travel_mm` always.
The coupling itself (screw, 50 mm per wheel turn, holds 60 N) is the `feed` constraint in behavior.json."""
API_VERSION = 1


def step(ctx):
    travel = ctx.q('slide/travel') * 1000
    ctx.state['travel_mm'] = travel
    if ctx.time <= ctx.params['push_end_s']:
        ctx.state['pushed_mm'] = travel
