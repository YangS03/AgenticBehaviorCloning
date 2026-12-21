"""Interpolate the arm and finger targets between knots, one target per control tick."""


def init(ctx):
    params = ctx['params']
    return {'t0': ctx['step'], 'robot': next(iter(ctx['robots'])), 'names': params['names'],
            'start': params['start'], 'knots': params['knots']}


def step(obs, mem):
    tick, start = obs['step'] - mem['t0'], mem['start']
    for ticks, *end in mem['knots']:
        if tick < ticks:
            values = [a + (b - a) * (tick + 1) / ticks for a, b in zip(start, end)]
            return {'actuators': {'instance': mem['robot'], 'values': dict(zip(mem['names'], values))}}, None
        tick, start = tick - ticks, end
    return None, 'motion complete'
