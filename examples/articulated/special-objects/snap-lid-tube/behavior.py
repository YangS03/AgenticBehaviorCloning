"""Snap lid: pushing the tab bends the lid against the snap weld; past pop_above_rad the snap lets go and the living
hinge opens the lid. Pressing the lid back below snap_below_rad snaps it shut (the weld pulls it to the closed pose)."""
API_VERSION = 1


def step(ctx):
    s, p = ctx.state, ctx.params
    q = ctx.q('tube/hinge')
    if s['closed'] > .5 and q > p['pop_above_rad']:
        s['closed'] = 0
        s['opens'] += 1
        ctx.set_active('snap', False)
    elif s['closed'] < .5 and q < p['snap_below_rad']:
        s['closed'] = 1
        ctx.set_active('snap', True)
