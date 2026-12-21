"""Viewport stream backends ``nyx_fast`` / ``nyx_reference`` over Nyx (gs-nyx 0.1.9).

Derived from examples/sensing-render/renderer_tests/nyx_adapter.py, whose coordinate and shared
buffer lifecycle follow the published gs-nyx-plugin 0.1.10. The scene mirrors the editor's
display shapes; every frame writes shape and camera poses into Nyx shared GPU buffers on the
owner thread, renders and reads back RGB. One call renders several views: each is its own Nyx
camera (own size, field of view and denoise history) in one ``render_batch``. One Nyx renderer
exists per process: the stream closes a previous backend before creating another, and this
backend restarts Nyx when the view count, an image size or a field of view changes (camera
resolution is fixed when a Nyx scene loads).
"""
from contextlib import ExitStack
from dataclasses import replace
from fnmatch import fnmatchcase
import gc
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from ars.base.contracts.physics.effects import render_channel, surface_effects
from ars.base.contracts.render.appearance import LM_PER_W, area_light_mesh, effective_material, material_for, uv_transform
from ars.base.contracts.render.scene import linear_color
from ars.world.render.nyx.nyx_device import select_adapter
from ars.world.render.cameras import xform_from_matrix
from ars.world.render.fisheye.resample import Lenses
from ars.world.render.deformables import rigid_visuals, DEFAULT_COLOR, Surfaces
from ars.base.contracts.render.scene import surface_material, ribbon_layout
from ars.world.physics.core.render_export import export_particle_surface, is_surface_splat
from ars.world.render.nyx.lights import partition_nyx_lights
from ars.world.render.nyx.materials import BRIGHT_EMISSION, WHITE_NIT, nyx_light_notes, nyx_material
from ars.world.render.poses import optical_to_back, quat_wxyz, shape_world_poses
from ars.world.render.scene import (cached_png, display_mesh, has_mesh_uvs, mesh_material, mjcf_mesh, planar_uv, render_scene,
                                     tessellate, vertical_fov)
from ars.world.render.stains import StainTexture, drawn_stains, stain_albedo
from ars.world.render.nyx import dynamic_textures as _dyntex
from ars.world.render.deformables.surface_textures import collect_surface_textures, texture_uv_spec
from ars.world.render.nyx.film import film as _film, sample_film as _sample_film

_FAR = 1000.  # metres; also the extent standing in for an unbounded Newton plane
_LIGHT_DIRECTION = (-1., 1., -1.)  # same default key light as the Newton renderer


def _write_obj(path, vertices, indices, normals=None, uvs=None):
    corner = {(False, False): '%d', (False, True): '%d//%d', (True, False): '%d/%d', (True, True): '%d/%d/%d'}[
        (uvs is not None, normals is not None)]
    faces = np.asarray(indices, dtype=np.int64).reshape(-1, 3) + 1
    blocks = [('v %.9g %.9g %.9g\n', np.asarray(vertices, dtype=np.float64).reshape(-1, 3))]
    if uvs is not None:
        blocks.append(('vt %.9g %.9g\n', np.asarray(uvs, dtype=np.float64).reshape(-1, 2)))
    if normals is not None:
        blocks.append(('vn %.9g %.9g %.9g\n', np.asarray(normals, dtype=np.float64).reshape(-1, 3)))
    blocks.append((f'f {corner} {corner} {corner}\n', np.repeat(faces, corner.count('%d'), axis=1)))
    path.write_text(''.join(line * len(rows) % tuple(rows.ravel().tolist()) for line, rows in blocks), encoding='ascii')


def _cached_obj(cache_dir, vertices, indices, normals=None, uvs=None):
    """Content-addressed OBJ under ``cache_dir/nyx-obj``: identical meshes are written once across sessions."""
    digest = hashlib.sha256(b'ars-nyx-obj-v1')
    for array, dtype in ((vertices, np.float64), (indices, np.int64), (normals, np.float64), (uvs, np.float64)):
        if array is None:
            digest.update(b'none')
        else:
            values = np.ascontiguousarray(np.asarray(array, dtype=dtype))
            digest.update(repr(values.shape).encode()); digest.update(values.tobytes())
    path = Path(cache_dir) / 'nyx-obj' / (digest.hexdigest() + '.obj')
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
        _write_obj(partial, vertices, indices, normals, uvs)
        os.replace(partial, path)
    return path


def _texture_of(material):
    """The texture mapping (projection, size, offset, transform) shared by all texture slots, or None."""
    return next((material[slot] for slot in ('base_color_texture', 'orm_texture', 'normal_texture', 'emission_texture',
                                            'occlusion_texture') if slot in material), None)


def _without_textures(material):
    return {k: v for k, v in material.items() if not k.endswith('_texture')}


def _framework_ground(shape):
    return shape.type == 'PLANE' and shape.label == 'ground' and min(shape.scale[:2]) == 0


def _ground_mesh():
    # Kilometre-wide triangles cause view-dependent black patches on nearby floor geometry.
    axis = np.linspace(-_FAR / 2, _FAR / 2, 101)
    x, y = np.meshgrid(axis, axis)
    vertices = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.002)))
    lower = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    upper = lower + len(axis)
    faces = np.vstack((np.column_stack((lower, lower + 1, upper + 1)),
                       np.column_stack((lower, upper + 1, upper))))
    return vertices, faces


def _shape_mesh(meshes, shape, texture):
    """Shape-frame triangles with the scale baked in, for MESH, tessellated primitives or textured boxes.

    ``texture`` is the material's texture mapping: planar projections compute UVs from shape-frame positions;
    ``mesh`` uses the mesh's own UVs (OBJ convention, v up) with any glTF texture transform baked in."""
    if texture is not None and texture['projection'] == 'mjcf':
        return mjcf_mesh(meshes, shape)
    source = None
    if shape.type in ('MESH', 'CONVEX_MESH'):
        scale = np.asarray(shape.scale, dtype=np.float64)
        points, indices, normals, source = display_mesh(meshes, shape)  # crease normals when the file had none
        vertices = np.asarray(points, dtype=np.float64) * scale
        normals = normals if normals is not None and np.allclose(scale, scale[0]) else None
    elif _framework_ground(shape):
        vertices, indices = _ground_mesh()
        normals = None
    else:
        vertices, indices = tessellate(shape.type, shape.scale, source=meshes.get(shape.index))
        normals = None
    uvs = None
    if texture is not None and texture['projection'] == 'mesh':
        uvs = np.asarray(meshes[shape.index].uvs, dtype=np.float64)
        uvs = uvs if source is None else uvs[source]
        if 'transform' in texture:
            matrix = np.asarray(uv_transform(texture['transform']), dtype=np.float64)
            uvs = uvs @ matrix[:, :2].T + matrix[:, 2]
    elif texture is not None:
        uvs = planar_uv(vertices, texture['projection'], texture['size'], texture['offset'])
    return vertices, indices, normals, uvs



def _stained_mesh(field, material, meshes, shape, folder):
    """OBJ and material of a stained surface (``render.stains``): its atlas mesh with the baked stain texture."""
    stain = StainTexture(field, stain_albedo(field, material, meshes, shape), (material['roughness'], material['metallic']))
    stain.bake()
    material = dict(material, base_color=(1., 1., 1.))
    material.pop('base_color_texture', None)
    if stain.orm is not None:
        from PIL import Image
        path = folder / f'surface-{shape.index}-orm.png'
        Image.fromarray(stain.orm).save(path, compress_level=1)
        material.update(roughness=1., metallic=1., orm_texture={'path': str(path)})
    file = folder / f'surface-{shape.index}.obj'
    vertices, faces, normals, uvs = field.geometry
    if shape.type=="PLANE" and min(shape.scale[:2])<=0:
        vertices = vertices + [0.,0.,.0001]
    _write_obj(file,vertices,faces,normals,uvs)
    return file, material, stain


class _Session:
    """One started Nyx renderer with a loaded scene for its cameras' sizes and fields of view, one SPP and denoise setting."""

    def __init__(self, description, shapes, folder, key, *, mode, spp, denoise, anti_aliasing, appearance=None, progress=None, cache_dir=None, fields=None,
                 look=(), bands=(), surface_fluids=None, surface_textures=None):
        report = progress or (lambda *a: None)
        report('import')  # torch/gs_nyx: instant once the worker's background warm-up finished
        import torch
        import warp as wp
        try:
            from gs_nyx import nyx_py_renderer as npr, nyx_py_sdk as nps
        except ImportError as error:
            if 'pxr' not in sys.modules:
                raise
            # gs_nyx ships its own tbb12.dll and usd_ms.dll; a usd-core (pxr) loaded first in this process (the OVRTX
            # sidecar's) holds DLLs of those names, so Windows binds Nyx to them. A fresh process draws with Nyx.
            raise ImportError(f'{error} (NYX_DLL_CONFLICT: usd-core pxr from {getattr(sys.modules["pxr"], "__file__", "?")} '
                              'is loaded in this process and its tbb12/usd_ms DLLs shadow Nyx\'s; render Nyx in a '
                              'process that never loaded OVRTX)') from error
        from gs_nyx.nyx_external_memory import NyxExternalMemoryImporter
        self.key, self.closed, self.imports, self.views = key, False, [], {}
        self.has_ribbons = bool(description.ribbons)
        self.notes = {}  # (field, reason) -> shape labels: what Nyx does not render as specified
        self.vertices = self.surfaces = self.indices = None
        self.psurfs = ()
        self.optics, self.composite = {}, None
        self.effect_vertices = None  # an effect's own vertex block (RenderScene.effect_surfaces), set by the owner
        self.polishes = []
        self._sfluid_layout = []
        self.albedos = []
        self.renderer = self.importer = None
        self.torch, self.npr, self.nps = torch, npr, nps
        # Material and lighting bands select a scene; visibility-only changes park hidden shapes.
        self.look, self.bands, self.hidden, self.shapes, self.mode, self.base = look, None, None, shapes, mode, []
        self.emitter_spp = {}
        cameras = key[0]  # ((width, height, fy, near_m), ...)
        meshes, device = description.meshes, wp.get_device(description.device)  # base.contracts.render.scene
        from . import thin_sheet
        self.sheets = thin_sheet
        self.rigid_sheet_geometry = {}
        self.rigid_sheets = {}
        self.shape_sources, self.execution_device = meshes, device
        vec = lambda values: nps.float3(*map(float, values))
        z_up = lambda values: nps.float3_z_up_to_y_up_a(vec(values))
        environment = (appearance or {}).get('environment')
        view = (appearance or {}).get('view') or {}
        self.exposure = view.get('exposure_ev', 0.)
        try:
            nps.startup()
            scene = nps.SceneAsset()
            scene.rootFolder = folder.as_posix() + '/'
            # Particles and deformables: one dynamic mesh per surface (render.deformables), written every frame.
            live_splats = tuple(s for s in description.particle_splats if s[2] > s[1])
            self.psurfs = tuple(export_particle_surface(s, device) for s in live_splats if is_surface_splat(s))
            octa_splats = tuple(s for s in live_splats if not is_surface_splat(s))
            surf_desc = replace(description, particle_splats=octa_splats) if self.psurfs else description
            dyn_tex = surface_textures or {}
            self.surfaces = Surfaces(surf_desc, device, lambda n, c: texture_uv_spec(dyn_tex[n]) if n in dyn_tex else _texture_of(effective_material(material_for(appearance, n), c or DEFAULT_COLOR, {})), appearance=(appearance or {}))
            psurf_rows = [(ps.name, ps.max_verts, np.zeros((ps.max_tris, 3), dtype=np.int32),
                           np.zeros((ps.max_verts, 2), dtype=np.float32), ps.color) for ps in self.psurfs]
            sfluid_rows = list(getattr(description, 'surface_fluid_meshes', ()))
            surfaces = list(self.surfaces.rows) + psurf_rows + sfluid_rows
            original_count = len(shapes)
            fields = self._drawn_fields(description, fields or {}, shapes)
            patches = [s for s in shapes if s.index in fields and s.type=="PLANE" and min(s.scale[:2])<=0]
            shapes = [*shapes,*patches]
            names = [f"shape_{s.index}" if i<original_count else f"stain_{s.index}" for i,s in enumerate(shapes)]
            # Visible panels have an emissive front and an opaque back. Hidden panels use analytic spots.
            emitters, lights = partition_nyx_lights(appearance, _LIGHT_DIRECTION)
            panel_faces = [*emitters, *emitters]
            names += [f"area_light_{i}" for i in range(len(emitters))]
            names += [f"area_light_back_{i}" for i in range(len(emitters))]
            rigid = len(names)
            scene.instance_resize(rigid + len(surfaces))
            uuids = []
            png_root = cache_dir if cache_dir is not None else folder
            for slot, shape in enumerate(shapes):
                report('shapes', slot, len(shapes))
                rule = material_for(appearance, shape.label)
                mesh = mesh_material(meshes, shape, lambda image: cached_png(png_root, image))
                material = effective_material(rule, linear_color(shape), mesh)
                material = _dyntex.shape_texture(shape.label, slot, dyn_tex, material, folder, self.albedos)
                texture = _texture_of(material)
                dropped = texture is not None and texture['projection'] == 'mesh' and not has_mesh_uvs(meshes, shape)
                if dropped:
                    self.note(shape.label, 'texture', "projection 'mesh' needs mesh texture coordinates; textures dropped")
                    material, texture = _without_textures(material), None
                self.base.append((rule, linear_color(shape), mesh, dropped))
                instance = scene.get_instance(slot)
                instance.uuid = nps.generate_uuid()
                uuids.append(instance.uuid)
                instance.name = names[slot]
                instance.position, instance.rotation = vec((0, 0, 0)), nps.quaternion(0, 0, 0, 1)
                field = fields.get(shape.index)
                if field is not None and (slot>=original_count or shape not in patches):
                    file, material, stain = _stained_mesh(field, material, meshes, shape, folder)
                    if stain.orm is not None:
                        self.polishes.append(stain)
                    self.albedos.append(_dyntex.DynamicAlbedo(slot, field, stain.render_rgb))
                    instance.type, instance.mesh_uri, instance.convertAxis = nps.EInstanceType.Mesh, file.as_posix(), True
                    instance.scale = vec((1., 1., 1.))
                elif shape.type == 'PLANE' and texture is None and not _framework_ground(shape):
                    instance.type, instance.primitive_type = nps.EInstanceType.Primitive, nps.EPrimitiveType.Plane
                    # Newton plane scale is (half width, half length); zero means unbounded.
                    sx, sy = (2 * shape.scale[0], 2 * shape.scale[1]) if min(shape.scale[:2]) > 0 else (_FAR, _FAR)
                    instance.scale = vec((sx, 1., sy))
                elif shape.type == 'BOX' and texture is None:
                    instance.type, instance.primitive_type = nps.EInstanceType.Primitive, nps.EPrimitiveType.Box
                    instance.scale = z_up([2 * s for s in shape.scale])
                elif shape.type == 'SPHERE' and texture is None:
                    instance.type, instance.primitive_type = nps.EInstanceType.Primitive, nps.EPrimitiveType.Sphere
                    instance.scale = vec([shape.scale[0]] * 3)
                else:
                    # Meshes carry the shape scale in their vertices; CAPSULE/CYLINDER (and textured
                    # boxes) are exact tessellations in the shape frame, independent of SDK primitive axes.
                    if cache_dir is not None:
                        file = _cached_obj(cache_dir, *_shape_mesh(meshes, shape, texture))
                    else:
                        file = folder / f'mesh-{shape.index}.obj'
                        _write_obj(file, *_shape_mesh(meshes, shape, texture))
                    instance.type, instance.mesh_uri, instance.convertAxis = nps.EInstanceType.Mesh, file.as_posix(), True
                    instance.scale = vec((1., 1., 1.))
                material = self.sheets.rigid_surface(self, slot, material, {**mesh, **(rule or {})})
                material, notes = nyx_material(nps, material, mode=mode, exposure_ev=view.get('exposure_ev', 0.))
                for field, reason in notes.items():
                    self.note(shape.label, field, reason)
                instance.matOverride = material
                scene.set_instance(slot, instance)
            for slot, light in enumerate(panel_faces, len(shapes)):
                vertices, triangles, _, nit = area_light_mesh(light)
                # The SDK culls single-sided back faces. Give the panel an opaque, unlit reverse side.
                if slot >= len(shapes) + len(emitters):
                    triangles = [(a, c, b) for a, b, c in triangles]
                    nit = 0.
                mesh = (np.asarray(vertices), np.asarray(triangles))
                if cache_dir is not None:
                    file = _cached_obj(cache_dir, *mesh)
                else:
                    file = folder / f'{names[slot]}.obj'
                    _write_obj(file, *mesh)
                instance = scene.get_instance(slot)
                instance.uuid, instance.name = nps.generate_uuid(), names[slot]
                uuids.append(instance.uuid)
                instance.position, instance.rotation = vec((0, 0, 0)), nps.quaternion(0, 0, 0, 1)
                instance.type, instance.mesh_uri, instance.convertAxis = nps.EInstanceType.Mesh, file.as_posix(), True
                instance.scale = vec((1., 1., 1.))
                instance.matOverride, _ = nyx_material(nps, effective_material(
                    dict(base_color=(0., 0., 0.), roughness=1., emission_color=light['color'],
                         emission_strength=nit / LM_PER_W), (0., 0., 0.)), mode=mode, exposure_ev=None)
                scene.set_instance(slot, instance)
            self.thin_layers = []
            self.sheet_meshes = []
            offsets = self.surfaces.offsets()
            base_surface_count = len(self.surfaces.rows)
            psurf_end = base_surface_count + len(psurf_rows)
            for idx_s, (name, count, triangles, _, color) in enumerate(surfaces):
                slot = rigid + idx_s
                is_psurf = base_surface_count <= idx_s < psurf_end
                is_sfluid = idx_s >= psurf_end
                instance = scene.get_instance(slot)
                instance.type = nps.EInstanceType.DynamicMesh
                instance.uuid = nps.generate_uuid()
                instance.enabled = True
                instance.position = vec((0., 0., 0.))
                uuids.append(instance.uuid)
                instance.rotation = nps.quaternion(0, 0, 0, 1)
                instance.dynamicMesh_dynamicConnectivity = is_psurf
                instance.smooth = not is_psurf  # reconstructed particle surfaces keep their own normals
                instance.scale = vec((1., 1., 1.))
                base_mat = self.surfaces.materials.get(name)
                if is_sfluid and surface_fluids is not None:
                    sf_idx = idx_s - psurf_end
                    layer = surface_fluids.layers[sf_idx]
                    self.albedos.append(_dyntex.DynamicAlbedo(slot, layer, layer.render_rgb))
                    base_mat = dict(base_color=(1., 1., 1.), metallic=0., roughness=0.14)
                rule = material_for(appearance, name) or {}
                base_mat, rule = _dyntex.bind_and_strip(name, slot, dyn_tex, rule, self.albedos, base_mat)
                if is_psurf:
                    ps = self.psurfs[idx_s - base_surface_count]
                    base_mat = surface_material(ps.style, color or DEFAULT_COLOR, clear_water=ps.clear_water,
                                                refractive=key[3] and rule.get('transmission', 1.) > 0.)
                material = effective_material(rule, color or DEFAULT_COLOR, base_mat)
                for writer in self.surfaces.ribbon_writers:
                    material = writer.material(name, material, folder)
                if key[3] and name in self.surfaces.thin_sheets:
                    material.update(self.surfaces.thin_sheets[name])
                    self.sheets.add_deformable(self, int(offsets[idx_s]), count, triangles, material)
                    instance.smooth = False
                    material['transmission'] = 0.
                elif key[3] and name in self.surfaces.materials and material.get('transmission') and not material.get('thickness'):
                    start = int(offsets[slot-rigid])
                    self.thin_layers.append((slice(start, start+count), material['transmission']))
                    material['transmission'] = 0.
                material = self._surface(slot, material)
                instance.dynamicMesh_numVertices = count
                instance.dynamicMesh_numTriangles = len(triangles)
                material, _ = nyx_material(nps, material, mode=mode, exposure_ev=view.get('exposure_ev', 0.))
                material.set_properties(nps.EMaterialProperty.Sidedness)
                material.sidedness = nps.EMaterialSidedness.Double
                instance.matOverride = material
                scene.set_instance(slot, instance)
            scene.camera_resize(len(cameras))
            for i, (width, height, fy, near) in enumerate(cameras):
                camera = scene.get_camera(i)
                camera.uuid = nps.generate_uuid()
                profile = nps.CameraProfileAsset()
                profile.set_fov_y(vertical_fov(height, fy))
                profile.sensor.sensorResolutionY = height
                profile.colorManagement.toneMapper = getattr(nps.EToneMapper, view.get('tone_mapper') or 'Neutral')
                if view.get('exposure_ev'):
                    profile.sensor.exposure.exposureCompensation = float(view['exposure_ev'])
                profile_path = folder / f'profile-{i}.json'
                nps.export_camera_profile_file(profile_path.as_posix(), profile)
                camera.cameraProfileURI = profile_path.as_posix()
                camera.resolution = nps.uint2(width, height)
                camera.nearPlane, camera.farPlane = near, _FAR
                camera.spp, camera.denoise, camera.antiAliasing = spp, denoise, getattr(nps.EAntiAliasing, anti_aliasing)
                scene.set_camera(i, camera)
            lights = list(lights)
            self.look_lights = {i: len(lights) + n for n, i in enumerate(i for i, row in enumerate(look) if row.light)}
            lights += [row.light for row in look if row.light]
            scene.light_resize(len(lights))
            for i, spec in enumerate(lights):
                light = scene.get_light(i)
                light.uuid, light.color, light.shadow = nps.generate_uuid(), vec(spec['color']), True
                if spec['type'] == 'directional':
                    light.type, light.directional_direction = nps.ELightType.Directional, z_up(spec['direction'])
                    light.intensity, light.unit = spec['intensity_lux'], nps.ELightUnit.Lux
                elif spec['type'] == 'point':
                    light.type, light.point_position, light.point_range = nps.ELightType.Point, z_up(spec['position']), spec['range']
                    light.intensity, light.unit = spec['intensity_cd'], nps.ELightUnit.Candela
                else:
                    light.type = nps.ELightType.Spot
                    light.spot_position, light.spot_direction = z_up(spec['position']), z_up(spec['direction'])
                    light.spot_innerAngle, light.spot_outerAngle, light.spot_range = spec['inner_deg'], spec['outer_deg'], spec['range']
                    light.intensity, light.unit = spec['intensity_cd'], nps.ELightUnit.Candela
                scene.set_light(i, light)
            if environment:
                scene.env_map_resize(1)
                env = scene.get_env_map(0)
                env.uuid, env.texture = nps.generate_uuid(), Path(environment['hdr']).as_posix()
                env.multiplier, env.rotation = environment['multiplier'], environment['rotation_deg']
                scene.set_env_map(0, env)
            self.labels = [s.label for s in shapes] + names[len(shapes):] + [row[0] for row in surfaces]
            self.reference_labels = dict(zip(uuids, self.labels))
            self._edit_look(scene, bands)
            self.emissions = {}
            all_offsets = np.cumsum([0] + [row[1] for row in surfaces])
            triangle_offsets = np.cumsum([0] + [len(row[2])*3 for row in surfaces])
            self.dynamic_spans = {rigid+i: (slice(all_offsets[i], all_offsets[i+1]),
                                            slice(triangle_offsets[i], triangle_offsets[i+1]))
                                  for i in range(len(surfaces))}
            for slot in [*range(original_count), *self.dynamic_spans]:
                e = scene.get_instance(slot).matOverride.emission
                if max(e.x, e.y, e.z) > 0.:
                    self.emissions[slot] = (e.x, e.y, e.z)
            for label, field, reason in nyx_light_notes((appearance or {}).get('lights', ())):
                self.note(label, field, reason)
            for (field, reason), labels in sorted(self.notes.items()):
                unit = 'light(s)' if field.startswith(('area.', 'directional.')) else 'shape(s)'
                sys.stderr.write(f'ARS render {mode}: {field}: {reason} ({len(labels)} {unit}, e.g. {labels[0]})\n')

            report('startup')
            params = npr.BridgeStartupParams()
            params.openWindow = False
            params.maxViewportWidth, params.maxViewportHeight = max(c[0] for c in cameras), max(c[1] for c in cameras)
            params.renderMode = getattr(npr.ERenderMode, mode)
            params.devicePickOptions.strategy = nps.EPickStrategy.AdapterID
            params.devicePickOptions.data = select_adapter(device.uuid)
            renderer = npr.NyxRenderer()
            renderer.startup(params)
            self.renderer = renderer
            self.importer = NyxExternalMemoryImporter.create(self.renderer.device_identity(),
                                                             self.renderer.external_memory_handle_type())
            if self.importer.device_index != device.ordinal:
                raise RuntimeError('Nyx and Newton use different GPUs')
            report('load')
            desc = npr.BridgeSceneDesc()
            num_vertices = sum(row[1] for row in surfaces)
            num_triangles = sum(len(row[2]) for row in surfaces)
            desc.reference_resize(len(uuids))
            for slot, uuid in enumerate(uuids):
                ref = desc.get_reference(slot)
                ref.targetUUID, ref.nodeName = uuid, (names[slot] if slot < rigid else '')
                desc.set_reference(slot, ref)
            desc.dynamic_texture_resize(len(self.albedos))
            for i, albedo in enumerate(self.albedos):
                albedo.describe(npr, desc, i)
            if not self.renderer.load_scene(scene, desc):
                raise RuntimeError('Nyx scene load failed')
            if environment and not self.renderer.set_env_map(0):
                raise RuntimeError('Nyx environment map selection failed')
            for i, albedo in enumerate(self.albedos):
                imported = self.importer.import_buffer(renderer.export_dynamic_texture(i))
                self.imports.append(imported)
                albedo.bind(imported)
            for name, shape in (('CamPos', (1, len(cameras), 3)), ('CamRot', (1, len(cameras), 4)),
                                ('RigidGeomPos', (1, rigid, 3)), ('RigidGeomRot', (1, rigid, 4))):
                self.views[name] = self._view(name, shape, torch.float32)
            self.views['RigidGeomRot'][0, len(shapes):, 0] = 1.  # area light panels: identity pose (wxyz), world vertices
            if surfaces:
                uvs = self._view('DeformVertexUVs', (num_vertices, 2), torch.float32)
                uvs.copy_(torch.as_tensor(np.concatenate([row[3] for row in surfaces]), dtype=torch.float32))
                self.vertices = wp.from_torch(self._view('DeformVertexPos', (num_vertices, 3), torch.float32), dtype=wp.vec3)
                triangles = self._view('DeformTriangleIndices', (num_triangles, 3), torch.int32)
                # One vertex block per surface; a span shared by two surfaces (soft cut faces) is written twice.
                triangles.copy_(torch.as_tensor(np.concatenate([row[2] + o for row, o in zip(surfaces, all_offsets)]).astype(np.int32)))
                self.indices = wp.from_torch(triangles.flatten(), dtype=wp.int32)
                if self.psurfs:
                    tri_offsets = np.cumsum([0] + [len(row[2]) * 3 for row in surfaces])
                    self._psurf_layout = [(ps, int(all_offsets[base_surface_count + k]), int(tri_offsets[base_surface_count + k]))
                                          for k, ps in enumerate(self.psurfs)]
                self._sfluid_layout = all_offsets[psurf_end:-1].tolist()
            if self.optics or (key[3] and look):
                from .transmission import Composite
                self.composite = Composite(meshes, shapes, panel_faces, surfaces, device)
                if self.psurfs:
                    self.surface_normals = wp.zeros_like(self.vertices)
            color = self._view('CameraColor', (int(self.renderer.color_output_size()),), torch.uint8)
            self.images = [torch.as_strided(color, (height, width, 3), (width * 3, 3, 1), storage_offset=self.renderer.color_slot(i)[0])
                           for i, (width, height, *_) in enumerate(cameras)]
            self.ids = wp.array([s.index for s in shapes], dtype=wp.int32, device=device)
            self.pos = wp.from_torch(self.views['RigidGeomPos'][0], dtype=wp.vec3)
            self.rot = wp.from_torch(self.views['RigidGeomRot'][0], dtype=wp.vec4)
        except BaseException:
            # Nyx SDK asset wrappers must die before the renderer shuts down (see close()).
            scene = instance = camera = profile = light = env = desc = ref = material = None
            self.close()
            raise

    def _drawn_fields(self, description, fields, shapes):
        """Stain fields by drawn shape (``world.render.stains.drawn_stains``)."""
        drawn, lost = drawn_stains(description, fields, shapes)
        for label in lost:
            self.note(label, 'contamination', 'no visual shape of its body lies on the stained surface; stain not drawn')
        return drawn

    def note(self, label, field, reason):
        self.notes.setdefault((field, reason), []).append(label)

    def _surface(self, slot, material):
        if self.key[3] and material['transmission'] > 0:
            self.optics[slot] = material
            glossy = dict(material, base_color=tuple(c*(1.-material['transmission']) for c in material['base_color']))
            for field in ('ior', 'attenuation_color', 'attenuation_distance', 'transmission', 'thickness'):
                glossy.pop(field, None)
            return glossy
        self.optics.pop(slot, None)
        if material['transmission'] > 0:
            return dict(material, transmission=0.)
        return material

    def _edit_look(self, scene, bands):
        """Write the materials and light intensities of `bands` into `scene` (None: visibility only)."""
        hidden = set()
        for i, (row, band) in enumerate(zip(self.look, bands)):
            if row.light is not None:
                if scene is not None:
                    light = scene.get_light(self.look_lights[i])
                    light.intensity = row.light.get('intensity_cd', row.light.get('intensity_lux')) * row.intensity[band]
                    scene.set_light(self.look_lights[i], light)
                continue
            slots = [slot for slot, shape in enumerate(self.shapes) if fnmatchcase(shape.label, row.shapes)]
            if row.visible is not None:
                hidden.update(slot for slot in slots if not row.visible[band])
            elif scene is not None:
                for slot in slots:
                    rule, color, mesh, dropped = self.base[slot]
                    material = effective_material({**(rule or {}), **row.materials[band]}, color, mesh)
                    material = self.sheets.rigid_surface(self, slot, material, {**mesh, **(rule or {}), **row.materials[band]})
                    material, _ = nyx_material(self.nps, _without_textures(material) if dropped else material,
                                               mode=self.mode, exposure_ev=self.exposure)
                    instance = scene.get_instance(slot)
                    instance.matOverride = material
                    scene.set_instance(slot, instance)
        self.bands = tuple(bands)
        self.hidden = sorted(hidden) or None

        if scene is not None and self.mode == 'FastPathTracer' and self.key[2]:
            # A rare emissive hit can dominate the HDR sample mean and OIDN spreads it over nearby surfaces.
            # Budget samples against camera white before Nyx traces the frame, preserving emitter radiance.
            sample_white = BRIGHT_EMISSION * WHITE_NIT * 2. ** -self.exposure
            self.emitter_spp.clear()
            for slot in range(scene.instance_size()):
                emission = scene.get_instance(slot).matOverride.emission
                peak = max(emission.x, emission.y, emission.z)
                if peak > sample_white * self.key[1]:
                    self.emitter_spp[slot] = int(np.ceil(min(256, peak / sample_white)))
            spp = self._visible_spp()
            for i in range(scene.camera_size()):
                camera = scene.get_camera(i)
                camera.spp = spp
                scene.set_camera(i, camera)

    def _visible_spp(self):
        return max((n for slot, n in self.emitter_spp.items() if slot not in (self.hidden or ())), default=self.key[1])

    def needs_rebuild(self, bands):
        # Nyx exposes staging buffers for albedo and emission. A polish finish uses a static ARM asset.
        for stain in self.polishes:
            if stain.stale:
                previous = stain.orm
                stain.bake()
                if not np.array_equal(previous, stain.orm):
                    return True
        if tuple(bands) == self.bands:
            return False
        if all(a == b or row.visible is not None for row, a, b in zip(self.look, bands, self.bands)):
            old_spp = self._visible_spp()
            self._edit_look(None, bands)
            return self._visible_spp() != old_spp
        return True

    def _view(self, name, shape, dtype):
        imported = self.importer.import_buffer(self.renderer.export_buffer(getattr(self.npr.EBridgeBuffer, name)))
        self.imports.append(imported)
        tensor = imported.tensor(shape, dtype)
        tensor.zero_()
        return tensor

    def render(self, model, state, opticals, surface_fluids=None):
        import warp as wp
        self.renderer.update()
        shape_world_poses(self.ids, model.shape_body, model.shape_transform, state.body_q, (self.pos, self.rot), 'pos_wxyz')
        counts = {}
        if self.vertices is not None:
            if self.surfaces.vertex_count:
                self.surfaces.write(model, state, self.vertices[:self.surfaces.vertex_count], self.effect_vertices)
            if self.psurfs:
                for slot, (ps, v_off, i_off) in enumerate(self._psurf_layout, len(self.pos)+len(self.surfaces.rows)):
                    normals = self.surface_normals if slot in self.optics else None
                    nv, nt = ps.write(model, state, self.vertices, self.indices, normals,
                                      vertex_offset=v_off, index_offset=i_off)
                    counts[slot] = (nv, 3*nt)
            if self._sfluid_layout and surface_fluids is not None:
                for sf_idx, v_off in enumerate(self._sfluid_layout):
                    surface_fluids.layers[sf_idx].write_vertices(state, self.vertices, offset=v_off)
        self.active_counts = counts
        wp.synchronize_device(self.ids.device)
        if self.hidden is not None:  # Nyx ignores InstanceAsset.enabled after load (probe in PR): park hidden shapes far away
            self.views['RigidGeomPos'][0, self.hidden] = -_FAR
        device = self.importer.torch_device
        for i, optical in enumerate(opticals):
            pose = xform_from_matrix(optical_to_back(optical))
            self.views['CamPos'][0, i] = self.torch.tensor(pose[:3], dtype=self.torch.float32, device=device)
            self.views['CamRot'][0, i] = self.torch.tensor(quat_wxyz(pose[3:]), dtype=self.torch.float32, device=device)
        self.opticals = opticals
        if self.optics:
            return self.composite.render(self, np.asarray(opticals), counts)
        return self.draw()

    def draw(self):
        if self.sheet_meshes or self.rigid_sheets:
            return self.sheets.composite(self)
        return self.sheets.draw_layers(self)

    def _draw(self):
        self.importer.synchronize()
        self.renderer.update_scene()
        if not self.renderer.render_batch():
            raise RuntimeError('Nyx render_batch failed')
        return list(self.images)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.importer is not None:
            self.importer.synchronize()
        self.pos = self.rot = self.ids = self.vertices = self.indices = self.surfaces = None
        self.images = []
        self.albedos.clear()
        self.views.clear()
        for imported in self.imports:
            imported.release()
        self.imports.clear()
        if self.importer is not None:
            self.importer.close()
            self.importer = None
        if self.renderer is not None:
            # gs-nyx 0.1.9: SDK asset wrappers (scene, instance, camera, light, update desc) still alive at
            # shutdown() are reported as a leak and their later destructors abort the process at interpreter
            # exit (0xC0000409). __init__ keeps none of them; collect cycles so none survive here either.
            gc.collect()
            self.renderer.shutdown()
            if self.has_ribbons:
                self.nps.shutdown()
            self.renderer = None


class NyxStreamRenderer:
    """Renders in ``capture`` on the owner thread: Nyx shares buffers with the physics device. ``render`` takes any
    number of views (one Nyx camera each, one set of options); the scene is rebuilt when their count, sizes, fields of
    view or options change."""

    def __init__(self, execution, workdir, *, id, mode, anti_aliasing, appearance=None):
        if workdir is None:
            raise ValueError('Nyx needs a scratch directory for its scene files')
        self.id, self.execution, self.mode = id, execution, mode
        self.appearance = appearance
        self.anti_aliasing = anti_aliasing
        self.scene = render_scene(execution)
        self.shapes = rigid_visuals(self.scene)
        self.folder = Path(workdir) / id
        self.session = None
        self.notes = {}
        self.resources = ExitStack()
        self.builds = 0
        self.progress = None  # optional stage reporter set by RenderStream while preparing
        self.cache_dir = None  # persistent directory for content-addressed OBJ files, set by RenderStream
        # Render stand-ins (tests, replay tools) carry only model and bindings; behaviour comes from a full execution.
        behavior = getattr(getattr(execution, 'config', None), 'behavior', None)
        self.behavior = behavior if behavior is not None and behavior.look else None
        self.lenses = Lenses(lambda: self.session.execution_device)
        self.cloud_depth = None
        self.object_states = None  # recorded object states to draw (video replay); None reads the live scene

    def capture(self, state, view):
        from ars.world.render.contract import pinhole_view
        return self.render(state, [pinhole_view(view)], frozenset({'color'}))

    def render(self, state, views, outputs):
        return self.lenses.render(lambda pinholes: self._pinholes(state, pinholes), views, outputs)

    def _pinholes(self, state, views):
        images = self._capture(state, views)
        clouds = [row for e in getattr(self.execution, 'effects', ()) if (row := e.cloud_splats()) is not None]
        if clouds:
            from ars.world.render.nyx.clouds import draw_views
            if self.cloud_depth is None:
                from ars.world.render.registry import segment_renderer
                self.cloud_depth = segment_renderer(self.execution, self.scene)
                self.resources.callback(self.cloud_depth.close)
            images = draw_views(self.cloud_depth, images, state, views, clouds)
        return [dict(color=image) for image in images]

    def _capture(self, state, views):
        options = views[0]['options']
        if any(view['options'] != options for view in views):
            raise ValueError('Nyx renders the views of one call with one set of options')
        key = (tuple((view['width'], view['height'], _film(view), view.get('near_m', .01)) for view in views),
               options['spp'], options['denoise'], options.get('transmission', True))
        fields = render_channel(self.execution, 'stains') or {}
        sfluid_sys = render_channel(self.execution, 'fluid_meshes')
        surface_textures = collect_surface_textures(self.execution); bands = () if self.behavior is None else self.behavior.bands(
            self.object_states if self.object_states is not None else self.execution.object_states())
        providers = [e.render() for e in surface_effects(self.execution)]
        ribbons = ribbon_layout(providers)
        if ribbons:
            from dataclasses import replace
            self.scene = replace(self.scene, ribbons=ribbons)
            key += tuple((i, shape) for i, _, shape in ribbons)
        if self.session is None or self.session.key != key or self.session.needs_rebuild(bands):
            self.close()
            # Each build gets its own directory; earlier backends of this id may have used the parent.
            self.folder.mkdir(parents=True, exist_ok=True)
            with ExitStack() as resources:
                folder = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix='scene-', dir=self.folder)))
                self.builds += 1
                session = _Session(self.scene, self.shapes, folder, key, mode=self.mode, spp=options['spp'],
                                   denoise=options['denoise'], anti_aliasing=self.anti_aliasing, appearance=self.appearance,
                                   progress=self.progress, cache_dir=self.cache_dir, fields=fields,
                                   look=self.behavior.look if self.behavior else (), bands=bands, surface_fluids=sfluid_sys, surface_textures=surface_textures)
                resources.callback(session.close)
                if self.progress:
                    self.progress('first_frame')
                self.session = session
                self.notes = dict(session.notes)
                self.resources = resources.pop_all()
        self.session.effect_vertices = {i: p for i, p in enumerate(providers)}
        for albedo in self.session.albedos:
            albedo.refresh()
        images = self.session.render(self.execution.model, state, [view['world_from_optical'] for view in views],
                                     surface_fluids=sfluid_sys)
        return [_sample_film(image, view, film[2]) for image, view, film in zip(images, views, key[0], strict=True)]

    def lighting_diagnostic(self):
        """Sample the geometry and active light bands of the most recently drawn frame."""
        from ars.base.contracts.render.appearance import quaternion_matrix
        from .diagnostic import diagnostic

        session = self.session
        sdk = session.nps

        def native(v):
            return sdk.float3_z_up_to_y_up_a(sdk.float3(*v))

        def trace(origin, direction, near, far):
            p = native(origin)
            hit, ref = sdk.float3(), session.npr.SceneReference()
            if session.renderer.trace_ray(p, native(direction), sdk.float2(near, far), hit, ref):
                distance = float(np.linalg.norm([hit.x-p.x, hit.y-p.y, hit.z-p.z]))
                return distance, session.reference_labels.get(ref.targetUUID, ref.nodeName)

        lights = [(f'lights[{i}]', light) for i, light in enumerate((self.appearance or {}).get('lights', ()))]
        for i, (row, band) in enumerate(zip(session.look, session.bands)):
            if row.light:
                light = row.light.copy()
                field = 'intensity_lux' if light['type'] == 'directional' else 'intensity_cd'
                light[field] *= row.intensity[band]
                lights.append((f'behavior.look[{i}]', light))

        emissions, solids = [], []

        def add_mesh(slot, vertices, faces):
            label = session.labels[slot]
            if slot in session.emissions:
                extrema = np.unique([vertices.argmin(axis=0), vertices.argmax(axis=0)])
                emissions.append((label, session.emissions[slot], vertices[extrema]))
            solids.append((label, vertices, faces.reshape(-1, 3)))

        if session.emissions or any(light['type'] != 'directional' for _, light in lights):
            positions, rotations = session.pos.numpy(), session.rot.numpy()
            for slot, shape in enumerate(self.shapes):
                if slot in (session.hidden or ()) or (shape.type == 'PLANE' and slot not in session.emissions):
                    continue
                vertices, faces, _, _ = _shape_mesh(self.scene.meshes, shape, None)
                w, x, y, z = rotations[slot]
                rotation = np.asarray(quaternion_matrix((x, y, z, w)))
                add_mesh(slot, np.asarray(vertices) @ rotation.T + positions[slot], np.asarray(faces))
            if session.dynamic_spans:
                posed_vertices, posed_indices = session.vertices.numpy(), session.indices.numpy()
            for slot, (vs, fs) in session.dynamic_spans.items():
                nv, ni = session.active_counts.get(slot, (vs.stop-vs.start, fs.stop-fs.start))
                if ni:
                    add_mesh(slot, posed_vertices[vs.start:vs.start+nv],
                             posed_indices[fs.start:fs.start+ni] - vs.start)
        return diagnostic(trace, lights, emissions, session.exposure, solids)

    def set_object_states(self, states):
        self.object_states = states

    def finish(self, job):
        return job

    def close(self):
        self.session = None
        self.resources.close()
        self.cloud_depth = None
