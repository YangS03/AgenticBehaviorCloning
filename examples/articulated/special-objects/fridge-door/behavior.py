"""Magnetic fridge door. The magnet is a force law on the door's magnet strip, pulling it toward the strike plate:
F = force_n / (1 + d / d0_m)^2 within range_m. The closer is the hinge spring in fridge.xml."""
API_VERSION = 1


def step(ctx):
    s, p = ctx.state, ctx.params
    a, b = ctx.pose('fridge/magnet')[:3], ctx.pose('fridge/strike')[:3]
    d = ctx.distance('fridge/magnet', 'fridge/strike')
    force = p['force_n'] / (1 + d / p['d0_m']) ** 2 if d < p['range_m'] else 0.
    if force:
        ctx.apply_force('fridge/magnet', [force * (y - x) / d for x, y in zip(a, b)], point=a)
    s['magnet_n'] = force
    s['gap_mm'] = d * 1e3
    if s['closed'] > .5 and d > p['open_above_m']:
        s['closed'] = 0
        s['opens'] += 1
    elif s['closed'] < .5 and d < p['closed_below_m']:
        s['closed'] = 1
