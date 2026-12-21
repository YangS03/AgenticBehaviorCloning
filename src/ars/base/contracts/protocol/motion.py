"""Wire shapes shared by finite motion commands and their MCP tools."""
from math import isfinite

NAME = dict(type='string', minLength=1, maxLength=96)
NAMES = dict(type='array', items=NAME, minItems=1, maxItems=16, uniqueItems=True)
POSITIVE = dict(type='number', exclusiveMinimum=0)
PAIR = dict(type='array', items=dict(type='integer', minimum=0), minItems=2, maxItems=2, uniqueItems=True)


def term(properties, *required):
    return dict(type='object', properties=properties, required=list(required), additionalProperties=False)


LEGACY = term(dict(shape_pair=PAIR, max_force_N=POSITIVE), 'shape_pair', 'max_force_N')
TERMS = [
    term(dict(max_force_N=POSITIVE, links=NAMES, against=NAME), 'max_force_N'),
    term(dict(displacement_m=POSITIVE, entity=NAME), 'displacement_m', 'entity'),
    term(dict(tilt_rad=POSITIVE, entity=NAME), 'tilt_rad', 'entity'),
    term(dict(effort_fraction=dict(**POSITIVE, maximum=1), actuator=NAME), 'effort_fraction', 'actuator'),
    term(dict(effort_fraction=dict(**POSITIVE, maximum=1), joint=NAME), 'effort_fraction', 'joint'),
]
# The tools' stop_if argument: 1..16 terms, each one positive threshold with its subject. The tool schema names the
# terms in its description instead of listing TERMS as a oneOf, to keep the pushed tool list small; validate_options
# checks the exact TERMS shapes (and the older single {shape_pair, max_force_N} object). Details:
# docs/specs/agent-tools.md#stop_if.
# The tools' observe argument; validate_options checks the names (1..96 characters, distinct).
OBSERVE = dict(type='array', items=dict(type='string'), minItems=1, maxItems=16)
STOP_IF = dict(type='array', minItems=1, maxItems=16, items=dict(type='object'), description=(
    'terms {max_force_N, links?, against?} | {displacement_m|tilt_rad, entity} | {effort_fraction <= 1, actuator|joint}'))


def validate_options(payload):
    def name(value):
        return isinstance(value,str) and 0<len(value)<=96

    def names(values):
        return isinstance(values,list) and 1<=len(values)<=16 and all(map(name,values)) and len(set(values))==len(values)

    if 'observe' in payload and not names(payload['observe']):
        raise ValueError('observe requires 1..16 distinct entity names')
    if 'stop_if' not in payload:return
    conditions = payload['stop_if']
    if isinstance(conditions,dict):
        pair = conditions.get('shape_pair')
        if (set(conditions)!={'shape_pair','max_force_N'} or not isinstance(pair,list) or len(pair)!=2
                or any(type(i) is not int or i<0 for i in pair) or pair[0]==pair[1]):
            raise ValueError('shape_pair requires two distinct model shape indices')
        conditions = [conditions]
        schemas = [LEGACY]
    elif not isinstance(conditions,list) or not 1<=len(conditions)<=16:
        raise ValueError('stop_if requires 1..16 conditions')
    else:schemas = TERMS
    for c in conditions:
        matches = [t for t in schemas if isinstance(c,dict) and set(t['required'])<=set(c)<=set(t['properties'])]
        if len(matches)!=1:raise ValueError('invalid stop condition')
        key = next(k for k in ('max_force_N','displacement_m','tilt_rad','effort_fraction') if k in c)
        if type(c[key]) not in (int,float) or not isfinite(c[key]) or c[key]<=0 or key=='effort_fraction' and c[key]>1:
            raise ValueError(key+' must be a positive threshold within range')
        if any(not name(c[k]) for k in ('against','entity','actuator','joint') if k in c) or 'links' in c and not names(c['links']):
            raise ValueError('invalid motion condition names')
