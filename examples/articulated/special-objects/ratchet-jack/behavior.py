"""Rod travel in millimetres: `rod_mm` always, `held_mm` after the push while the pawl is still down. The ratchet
(10 mm teeth, lifted while the release lever is pressed past -0.3 rad) is the `pawl` mechanism in behavior.json."""
API_VERSION = 1


def step(ctx):
    s = ctx.state
    s['rod_mm'] = ctx.q('jack/slide') * 1000
    if ctx.time <= ctx.params['held_end_s']:
        s['held_mm'] = s['rod_mm']
