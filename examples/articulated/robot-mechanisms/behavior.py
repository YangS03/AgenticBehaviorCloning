"""Tape measure lock and read-out, remote key events. Runs once per control step (ars.object-behavior.v1 script).

Tape: the lock button is push-push. A press (down past down_below_m) toggles `tape_locked`; the button must come back
up (past up_above_m) before the next press counts. The `lock` mechanisms in behavior.json hold every blade joint while
`tape_locked` is 1. `tape_out_mm` is the blade paid out past the rest stop (sum of the blade joints).

Remote: one event per key press: down past down_below_m sets the key's `down_<key>` bit and fires, the bit clears once
the key is up past up_above_m (so holding a key gives one event). Digits append to `entry` (at most max_digits), * clears
it, # copies it to `submitted` and clears it, power toggles `power_on`. `last_key` is the code of the last event,
`key_presses` counts events. A tap shorter than one control step (10 ms) between two samples is missed.
"""
API_VERSION = 1


def _tape(ctx, p):
    s = ctx.state
    q = ctx.q(p['button'])
    if s['tape_button_down'] < .5 and q < p['down_below_m']:
        s['tape_button_down'] = 1
        s['tape_locked'] = 1 - s['tape_locked']
    elif s['tape_button_down'] > .5 and q > p['up_above_m']:
        s['tape_button_down'] = 0
    s['tape_out_mm'] = max(0., 1000. * sum(ctx.q(joint) for joint in p['blade']))


def _keypad(ctx, p):
    s = ctx.state
    for key, spec in p['keys'].items():
        bit = 'down_' + key
        q = ctx.q(spec['joint'])
        if s[bit] < .5 and q < p['down_below_m']:
            s[bit] = 1
            _event(s, p, spec['code'])
        elif s[bit] > .5 and q > p['up_above_m']:
            s[bit] = 0


def _event(s, p, code):
    s['last_key'] = code
    s['key_presses'] += 1
    if code == p['clear']:
        s['entry'], s['entry_digits'] = 0, 0
    elif code == p['enter']:
        s['submitted'] = s['entry']
        s['entry'], s['entry_digits'] = 0, 0
    elif code == p['power']:
        s['power_on'] = 1 - s['power_on']
    elif s['entry_digits'] < p['max_digits']:
        s['entry'] = 10 * s['entry'] + code
        s['entry_digits'] += 1


def step(ctx):
    _tape(ctx, ctx.params['tape'])
    _keypad(ctx, ctx.params['keypad'])
