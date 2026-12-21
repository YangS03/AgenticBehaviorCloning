"""Clock: the crown toggles running; running clock time drives the minute hand, the hour hand follows the 1:12
coupling, and hours_shown is read back from the hour hand."""
import math

API_VERSION = 1


def step(ctx):
    s, p = ctx.state, ctx.params
    q = ctx.q('clock/press')
    if s['pressed'] < .5 and q < p['on_below_m']:
        s['pressed'], s['running'] = 1, 1 - s['running']
        s['presses'] += 1
    elif s['pressed'] > .5 and q > p['off_above_m']:
        s['pressed'] = 0
    if s['running'] > .5:
        s['minutes'] += ctx.dt * p['minutes_per_second']
    ctx.set_target('clock/minute', s['minutes'] / 60 * 2 * math.pi)
    s['hours_shown'] = ctx.q('clock/hour') / (2 * math.pi) * 12
