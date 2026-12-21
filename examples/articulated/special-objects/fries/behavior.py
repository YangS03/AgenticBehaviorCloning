"""Fryer: while the basket is down in the oil the fries cook (`cooked` rises 1 per cook_s seconds) and `cooking` is 1.
behavior.json shows `cooked` as raw, golden and brown fry colours and `cooking` as oil bubbles."""
API_VERSION = 1


def step(ctx):
    s, p = ctx.state, ctx.params
    s['cooking'] = ctx.q('fryer/lift') < p['in_oil_below_m']
    if s['cooking']:
        s['cooked'] += ctx.dt / p['cook_s']
