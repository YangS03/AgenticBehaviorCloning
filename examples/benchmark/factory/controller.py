"""Follow recorded joint targets of both arms: straight lines between knots a fixed number of ticks apart."""
def init(ctx):
    global knots, ticks, names
    knots, ticks = ctx['params']['knots'], ctx['params']['ticks']
    names = [(arm, name) for arm in sorted(ctx['arms']) for name in sorted(ctx['arms'][arm]['actuators'])]
    return {'tick': 0}


def step(obs, mem):
    mem['tick'] += 1
    index, part = divmod(mem['tick'], ticks)
    index, part = (index, part / ticks) if index + 1 < len(knots) else (len(knots) - 2, 1.0)
    cmd = {}
    for (arm, name), a, b in zip(names, knots[index], knots[index + 1]):
        cmd.setdefault(arm, {'actuators': {'values': {}}})['actuators']['values'][name] = a + (b - a) * part
    return cmd, None
