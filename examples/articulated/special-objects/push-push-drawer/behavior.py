"""Push-push latch. A press starts when the finger touches the drawer front (the latch weld lets go) and ends when the
drawer is back at the closed line after a full press into the 6 mm overtravel (toggle) or when the finger has left
(no toggle). The weld holds the drawer at its initial (closed) pose; the joint spring pops it out once the weld is off."""
API_VERSION = 1


def step(ctx):
    s, p = ctx.state, ctx.params
    q = ctx.q('drawer/slide')
    touch = ctx.contact('drawer/drawer', 'pusher/finger')
    started = touch and s['touching'] < .5
    s['touching'] = touch
    if s['pressing'] < .5:
        if started:
            s['pressing'] = 1
            ctx.set_active('latch', False)
        return
    if q < p['armed_below_m']:
        s['armed'] = 1
    if q > p['release_above_m'] and (s['armed'] > .5 or not touch):
        latched = (s['latched'] < .5) == (s['armed'] > .5)  # a full press toggles, a light one keeps the old state
        if s['latched'] > .5 and not latched:
            s['opens'] += 1
        s['latched'], s['pressing'], s['armed'] = float(latched), 0, 0
        ctx.set_active('latch', latched)
