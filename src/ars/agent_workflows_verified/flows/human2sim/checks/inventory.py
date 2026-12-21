"""human2sim: the object and contact inventory `<D>`/evidence/inventory.json (`ars.h2s-inventory.v1`), written by the
video session (agent_workflows_verified/flows/human2sim/sessions/video.md) next to video-analysis.md. Card, scene and
plan name objects by its ids.

`problems` is the driver's minimal check, run with the video-analysis check (video_analysis.problems): valid JSON, the
schema id, one unique snake_case `id` per object, a known `role`, and every contact's `object` naming an inventory
object (`<id>` or `<id>/<part id>`). The other fields (frames, size, parts, physics, driven) are not checked.
"""
import json
import re

NAME = 'evidence/inventory.json'
SCHEMA = 'ars.h2s-inventory.v1'
ROLES = ('touched', 'driven', 'support', 'background')
ID = re.compile(r'[a-z][a-z0-9]*(?:_[a-z0-9]+)*')


def problems(path):
    """What the file misses, as short sentences; [] when it passes."""
    if not path.is_file():
        return [f'{path} does not exist']
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, UnicodeDecodeError) as error:
        return [f'not valid JSON ({error})']
    if not isinstance(data, dict):
        return ['not a JSON object']
    out = [] if data.get('schema') == SCHEMA else [f'`schema` is {data.get("schema")!r}, not {SCHEMA!r}']
    objects, contacts = data.get('objects'), data.get('contacts', [])
    if not isinstance(objects, list) or not objects:
        return out + ['`objects` is not a non-empty list']
    parts = {}
    for n, item in enumerate(objects):
        item = item if isinstance(item, dict) else {}
        name = item.get('id')
        label = f'object {name!r}' if isinstance(name, str) else f'objects[{n}]'
        if not isinstance(name, str) or not ID.fullmatch(name):
            out.append(f'{label}: `id` is not a snake_case name')
        elif name in parts:
            out.append(f'{label}: `id` is used twice')
        else:
            parts[name] = {p.get('id') for p in item.get('parts') or () if isinstance(p, dict)}
        if item.get('role') not in ROLES:
            out.append(f'{label}: `role` is not one of {", ".join(ROLES)}')
    if not isinstance(contacts, list):
        return out + ['`contacts` is not a list']
    for n, contact in enumerate(contacts):
        contact = contact if isinstance(contact, dict) else {}
        target = contact.get('object')
        name, _, part = target.partition('/') if isinstance(target, str) else (None, '', '')
        label = f'contact {contact["id"]!r}' if contact.get('id') else f'contacts[{n}]'
        if name not in parts:
            out.append(f'{label}: `object` {target!r} is not an inventory object id')
        elif part and part not in parts[name]:
            out.append(f'{label}: `object` {target!r} names no part {part!r} of {name!r}')
    return out
