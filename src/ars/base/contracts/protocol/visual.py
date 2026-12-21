"""Engine-free visual transport identifiers and strict request validation."""
from ars.base.contracts.protocol.commands import Command, request_id
from ars.base.contracts.validate import object_fields

SCENE_SCHEMA='ars.visual-scene.v1'
STATE_SCHEMA='ars.visual-state.v1'
REQUEST_SCHEMA='ars.editor-request.v1'
RELOAD_RECEIPT_SCHEMA='ars.scene-reload.v1'
MAX_MESSAGE=64*1024


def validate_request(value,session_id):
    object_fields(value,{'schema','id','session_id','kind','command','edit','view','reload'},'editor request')
    if value.get('schema')!=REQUEST_SCHEMA or value.get('session_id')!=session_id:
        raise ValueError('stale session or unsupported protocol')
    request_id(value.get('id'))
    kind=value.get('kind')
    if kind not in {'acquire','release','command','scene','project_edit','view','scene_reload'}:raise ValueError('unsupported editor operation')
    if kind=='scene_reload':
        if value.keys()&{'command','edit','view'}:raise ValueError('unexpected scene reload fields')
        validate_scene_reload(value.get('reload'))
        return kind
    if 'reload' in value:raise ValueError('unexpected reload')
    if kind=='view':
        from ars.base.contracts.render.stream import validate_view
        if 'command' in value or 'edit' in value:raise ValueError('unexpected command')
        validate_view(value.get('view'))
        return kind
    if 'view' in value:raise ValueError('unexpected view')
    if kind=='project_edit':
        if 'command' in value:raise ValueError('unexpected command')
        validate_position_edit(value.get('edit'))
    elif 'edit' in value:raise ValueError('unexpected edit')
    if kind=='command':Command.from_dict(value.get('command'))
    elif 'command' in value:raise ValueError('unexpected command')
    return kind


def validate_scene_reload(value):
    """Scene reload request: {carry: 'unchanged'|'none', expected_config_sha256: hex64|null}; missing fields take
    the defaults ('unchanged', null). The editor always reloads its own configured scene file."""
    import re
    object_fields(value,{'carry','expected_config_sha256'},'scene reload')
    carry=value.get('carry','unchanged');expected=value.get('expected_config_sha256')
    if carry not in {'unchanged','none'}:raise ValueError("scene reload carry must be 'unchanged' or 'none'")
    if expected is not None and not (isinstance(expected,str) and re.fullmatch(r'[0-9a-f]{64}',expected)):
        raise ValueError('invalid expected_config_sha256')
    return {'carry':carry,'expected_config_sha256':expected}


def validate_position_edit(value):
    from ars.base.contracts.validate import identifier, vector
    object_fields(value, {'entity','position','base_revision','generation'}, 'position edit')
    if set(value)!={'entity','position','base_revision','generation'}:raise ValueError('incomplete position edit')
    identifier(value['entity']);vector(value['position'],3,'position')
    if not isinstance(value['base_revision'],str) or len(value['base_revision'])!=64:raise ValueError('invalid base revision')
    if type(value['generation']) is not int or value['generation']<0:raise ValueError('invalid generation')
    return value


# Frozen UI-01-LOAD delivery profile; clients consume this from the manifest.
MANIFEST_SCHEMA = 'ars.visual-manifest.v2'
PAGE_SCHEMA = 'ars.visual-page.v2'
LOAD_BUDGETS = dict(page_bytes=131072, manifest_bytes=33554432,
    resource_bytes=134217728, scene_resource_bytes=536870912,
    cache_bytes=1073741824, resource_chunk_bytes=1048576,
    state_bytes=8388608, browser_cache_bytes=201326592,
    browser_inflight_bytes=33554432, browser_download_concurrency=4,
    startup_total_s=7200, startup_no_progress_notice_s=60, resource_timeout_s=30)
