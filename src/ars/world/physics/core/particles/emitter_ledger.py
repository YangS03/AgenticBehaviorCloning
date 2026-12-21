"""Fixed particle quanta for reservoir snapshot counters."""
import numpy as np


def ledger(capacity, emitted, active, spacing, density, active_nl=None):
    volume_nl = np.int64(round(spacing**3 * 1.e12))
    mass_ng = np.int64(round(density * spacing**3 * 1.e12))
    result = {}
    for name, count in (('emitted', emitted), ('remaining', capacity-emitted),
                        ('active', active), ('removed', emitted-active)):
        count = np.int64(count)
        result[f'{name}_count'] = int(count)
        result[f'{name}_nl'] = int(count * volume_nl)
        result[f'{name}_ng'] = int(count * mass_ng)
    if active_nl is not None:
        result['active_nl'] = active_nl
        result['active_ml'] = active_nl / 1.e6
        result['removed_nl'] = result['emitted_nl'] - active_nl
        for name in ('emitted', 'remaining', 'active'):
            result[f'{name}_ng'] = round(result[f'{name}_nl'] * density)
        result['removed_ng'] = result['emitted_ng'] - result['active_ng']
    return result
