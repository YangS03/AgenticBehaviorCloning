"""Tray travel in millimetres: `tray_mm` always, `settled_mm` where it rests after the first push, `peak_mm` the
farthest it was pushed. The detent itself (stops at 0, 120 and 250 mm, 4 N) is the `stops` mechanism in behavior.json."""
API_VERSION = 1


def step(ctx):
    s = ctx.state
    s['tray_mm'] = ctx.q('tray/slide') * 1000
    s['peak_mm'] = max(s['peak_mm'], s['tray_mm'])
    if ctx.time <= ctx.params['first_end_s']:
        s['settled_mm'] = s['tray_mm']
