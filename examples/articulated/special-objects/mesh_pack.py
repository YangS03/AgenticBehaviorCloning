"""Write a one-model v2 object pack with its meshes; shared by the cutting demos in this directory."""
import hashlib
import json
import shutil


def write_pack(pack_dir, pack_id, xml_text, meshes):
    """meshes: {name in the model's meshes/ folder: source OBJ}. Returns the manifest path."""
    folder = pack_dir / pack_id / 'meshes'
    folder.mkdir(parents=True, exist_ok=True)
    for name, source in meshes.items():
        shutil.copyfile(source, folder / f'{name}.obj')
    (pack_dir / pack_id / 'model.xml').write_text(xml_text, encoding='utf-8')
    semantics = pack_dir / 'semantics.json'
    semantics.write_text(json.dumps(dict(home='default')), encoding='utf-8')
    manifest = pack_dir / 'manifest.json'
    manifest.write_text(json.dumps(dict(
        schema_version=2, id=pack_id, source='agent', entry=f'{pack_id}/model.xml', semantics='semantics.json',
        semantics_sha256=hashlib.sha256(semantics.read_bytes()).hexdigest(), overrides=[]), indent=2) + '\n',
        encoding='utf-8')
    return manifest
