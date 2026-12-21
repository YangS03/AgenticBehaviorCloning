"""Add one selected library record to the build scene: the server copies it (ars_scene_add_object kind "library")."""
import json


async def import_selected(session, record, name, position, scale=1.0):
    spec = dict(kind='library', id=record['asset_id'], **({'scale': scale} if scale != 1 else {}))
    text, failed = await session.call('ars_scene_add_object', dict(name=name, spec=spec, position=position))
    if failed:
        raise ValueError(text)
    return json.loads(text)
