"""Check an evaluated agent's tool arguments against the schema it was given, naming what is wrong and what is expected."""
import math

from ars.base.contracts.world_frame import normalized
from .common import ArgumentError

KINDS = dict(object=(dict, 'an object'), array=(list, 'a list'), string=(str, 'a string'), boolean=(bool, 'true or false'),
             number=((int, float), 'a finite number'), integer=(int, 'a whole number'))


def _shown(value):
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + '...'


def _bounds(schema):
    out = []
    for key, text in (('exclusiveMinimum', 'more than'), ('minimum', 'at least'), ('maximum', 'at most')):
        if key in schema:
            out.append(f'{text} {schema[key]:.6g}')
    return ' and '.join(out)


def check(schema, value, name=''):
    """ArgumentError unless `value` fits `schema` (the JSON Schema subset the ARS catalogue uses)."""
    where = f'`{name}`' if name else 'the arguments'
    if 'anyOf' in schema:
        kinds = [KINDS[option['type']] for option in schema['anyOf']]
        for option, (kind, _) in zip(schema['anyOf'], kinds):
            if isinstance(value, kind) and not (isinstance(value, bool) and option['type'] != 'boolean'):
                return check(option, value, name)
        raise ArgumentError(f"{where} must be {' or '.join(text for _, text in kinds)}; got {_shown(value)}")
    if 'enum' in schema:
        if value not in schema['enum']:
            raise ArgumentError(f"{where} must be one of {schema['enum']}; got {_shown(value)}")
        return
    if 'type' not in schema:
        return
    kind, text = KINDS[schema['type']]
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool) or (
            isinstance(value, float) and not math.isfinite(value)):
        limits = _bounds(schema)
        raise ArgumentError(f"{where} must be {text}{', ' + limits if limits else ''}; got {_shown(value)}")
    if schema['type'] in ('number', 'integer'):
        if value < schema.get('minimum', -math.inf) or value > schema.get('maximum', math.inf) or value <= schema.get('exclusiveMinimum', -math.inf):
            low, high = schema.get('minimum'), schema.get('maximum')
            near = low if low is not None and value < low else high if high is not None and value > high else None
            raise ArgumentError(f'{where} must be {_bounds(schema)}; got {_shown(value)}'
                                + (f', the nearest valid value is {near:.6g}' if near is not None else ''))
    elif schema['type'] == 'string':
        if not schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', math.inf):
            raise ArgumentError(f"{where} must have {schema.get('minLength', 0)} to {schema.get('maxLength', 'any number of')} characters; got {len(value)}")
    elif schema['type'] == 'array':
        low, high = schema.get('minItems', 0), schema.get('maxItems', math.inf)
        if not low <= len(value) <= high:
            size = str(low) if low == high else f'at least {low}' if high == math.inf else f'{low} to {high}'
            raise ArgumentError(f'{where} must have {size} items; got {len(value)}')
        for i, item in enumerate(value):
            check(schema.get('items', {}), item, f'{name}[{i}]')
    elif schema['type'] == 'object':
        known = schema.get('properties', {})
        extra = schema.get('additionalProperties', 'properties' not in schema)
        unknown = [key for key in value if key not in known]
        if unknown and not extra:
            raise ArgumentError(f"{where} {'has' if name else 'have'} no field {unknown[0]!r}; it takes {sorted(known) or 'none'}"
                                if name else f'there is no argument {unknown[0]!r}; this tool takes {sorted(known) or "none"}')
        missing = [key for key in schema.get('required', ()) if key not in value]
        if missing:
            wanted = known.get(missing[0], {})
            limits = _bounds(wanted)
            text = f"one of {wanted['enum']}" if 'enum' in wanted else (
                f"{KINDS[wanted['type']][1]}{', ' + limits if limits else ''}" if 'type' in wanted else '')
            raise ArgumentError(f"{f'{name}.' if name else ''}{missing[0]} is required" + (f' ({text})' if text else ''))
        for key, item in value.items():
            if key in known or isinstance(extra, dict):
                check(known.get(key, extra), item, f'{name}.{key}' if name else str(key))


def unit_quaternion(value, name):
    """`value` normalised when it is a unit quaternion up to rounding."""
    norm = math.sqrt(sum(v*v for v in value))
    if not abs(norm - 1) <= .05:
        raise ArgumentError(f'`{name}` must be a unit quaternion [x, y, z, w]; {_shown(value)} has norm {norm:.4g}')
    return normalized([float(v) for v in value])
