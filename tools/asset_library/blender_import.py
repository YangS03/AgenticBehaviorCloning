"""Run under factory-startup Blender with autoexec disabled."""
import sys
from pathlib import Path
import bpy

source, output, mask = sys.argv[sys.argv.index('--')+1:]
suffix = Path(source).suffix.lower()
bpy.ops.wm.read_factory_settings(use_empty=True)
if suffix in ('.usd','.usdc','.usda','.usdz'):
    bpy.ops.wm.usd_import(filepath=source, prim_path_mask=mask, import_cameras=False, import_lights=False,
                          import_volumes=False, import_proxy=False, import_guide=False, import_render=True,
                          support_scene_instancing=False, apply_unit_conversion_scale=True, import_textures_mode='IMPORT_PACK')
elif suffix == '.blend':
    bpy.ops.wm.open_mainfile(filepath=source, load_ui=False, use_scripts=False)
elif suffix == '.obj':
    bpy.ops.wm.obj_import(filepath=source)
elif suffix == '.fbx':
    bpy.ops.import_scene.fbx(filepath=source, use_anim=False)
elif suffix in ('.glb','.gltf'):
    bpy.ops.import_scene.gltf(filepath=source)
else:
    raise ValueError(suffix)
for material in bpy.data.materials:
    if not material.use_nodes: continue
    for node in list(material.node_tree.nodes):
        if node.type=='TEX_IMAGE' and (not node.image or not all(node.image.size)):
            print('ARS_WARNING missing texture removed from', material.name)
            material.node_tree.nodes.remove(node)
if not any(obj.type=='MESH' for obj in bpy.context.scene.objects):
    raise ValueError('No mesh imported')
bpy.ops.export_scene.gltf(filepath=output, export_format='GLB',export_yup=True, export_animations=False,
                          export_image_format='AUTO', export_cameras=False, export_lights=False)
