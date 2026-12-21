"""Spring button: count presses with hysteresis; the spring itself is the MJCF joint stiffness."""
API_VERSION = 1


def step(ctx):
    q = ctx.q('button/press')
    if ctx.state['pressed'] < .5 and q < ctx.params['on_below_m']:
        ctx.state['pressed'] = 1
        ctx.state['presses'] += 1
    elif ctx.state['pressed'] > .5 and q > ctx.params['off_above_m']:
        ctx.state['pressed'] = 0
