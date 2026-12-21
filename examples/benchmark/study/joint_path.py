"""Interpolate policy-robot actuator targets at control ticks."""


def init(ctx):
    params = ctx['params']
    return {'t0': ctx['step'], 'robot': next(iter(ctx['robots'])),
            'actuators': params['actuators'], 'knots': params['knots']}


def step(obs, mem):
    tick = obs['step'] - mem['t0']
    start = mem['knots'][0][1:]
    for knot in mem['knots']:
        ticks, end = knot[0], knot[1:]
        if tick < ticks:
            fraction = (tick + 1) / ticks
            targets = {key: a + (b - a) * fraction
                       for key, a, b in zip(mem['actuators'], start, end)}
            return {'actuators': {'instance': mem['robot'], 'values': targets}}, None
        start = end
        tick -= ticks
    return None, 'motion complete'
