"""Caliper on the lathe carriage: the reading is the carriage travel in millimetres at the caliper's resolution.
The coupling itself (carriage = -20 mm/rad x wheel) is the `rack` joint constraint in behavior.json."""
API_VERSION = 1


def step(ctx):
    r = ctx.params['resolution_mm']
    ctx.state['reading_mm'] = round(ctx.q('lathe/travel') * 1000 / r) * r
