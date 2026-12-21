"""Resolve an explicit scene into the immutable definition consumed by a worker."""
from pathlib import Path
from ars.base.project.loading import load_project


def prepare_revision(path, context, index):
    config, origins = load_project(path)
    name = f"revision-{index:04d}.json"
    definition = context.write(name, config.to_dict())
    result = {"index": index, "source": str(Path(path).resolve()), "definition": str(definition),
              "config_sha256": config.sha256, "sources": origins}
    context.write(f"revision-{index:04d}-source.json", result)
    return result


def prepare_position_revision(base, edit, context, index):
    """Patch only a declared static position in the immutable resolved definition."""
    import json
    from ars.base.contracts.protocol.visual import validate_position_edit
    from ars.base.contracts.scene.config import SceneConfig
    validate_position_edit(edit)
    if edit['base_revision']!=base['config_sha256']:raise ValueError('stale base revision')
    data=json.loads(Path(base['definition']).read_text(encoding='utf-8'))
    target=next((s for s in data.get('statics',[]) if s['name']==edit['entity']),None)
    if target is None:raise ValueError('entity is not an editable static')
    before=list(target['position']);target['position']=list(edit['position'])
    config=SceneConfig.from_dict(data)
    definition=context.write(f'revision-{index:04d}.json',config.to_dict())
    result={**base,'index':index,'definition':str(definition),'config_sha256':config.sha256,
            'parent_sha256':base['config_sha256'],'edit':{'entity':edit['entity'],'before':before,'after':list(edit['position'])}}
    context.write(f'revision-{index:04d}-source.json',result)
    return result
