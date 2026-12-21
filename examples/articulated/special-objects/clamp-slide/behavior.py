"""Rest travel in millimetres (`slide_mm`; `pushed_mm` during the first, clamped push) and the clamp lever angle in
degrees. The lock (40 N while the lever is above -0.3 rad) and the lever's friction hold are in behavior.json."""
import math

API_VERSION = 1


def step(ctx):
    s = ctx.state
    s['slide_mm'] = ctx.q('rest/slide') * 1000
    s['lever_deg'] = math.degrees(ctx.q('rest/clamp'))
    if ctx.time <= ctx.params['push_end_s']:
        s['pushed_mm'] = s['slide_mm']
