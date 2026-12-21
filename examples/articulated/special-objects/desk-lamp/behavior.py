"""Desk lamp: every full press of the switch toggles `lit`; behavior.json turns `lit` into bulb glow and light."""
API_VERSION = 1


def step(ctx):
    s, p = ctx.state, ctx.params
    q = ctx.q('lamp/press')
    if s['pressed'] < .5 and q < p['on_below_m']:
        s['pressed'] = 1
        s['presses'] += 1
        s['lit'] = 1 - s['lit']
    elif s['pressed'] > .5 and q > p['off_above_m']:
        s['pressed'] = 0
