"""Experimental OVRTX viewport backend over NVIDIA OVRTX (RTX path tracing as a library).

The scene mirrors the editor's display shapes as one USD stage (``stage.author``) opened from a
string; every frame a Warp kernel writes the shapes' world matrices straight into OVRTX's bound
``omni:xform`` buffer on the physics GPU, camera matrices are written, and one synchronous
``step`` renders every requested camera's product. Particle sets (PBF water, granular, MPM) are ``UsdGeom.Points``,
which RTX draws as true spheres of the particle diameter (authored once; inactive particles get a NaN centre, so they
are not drawn); deformables (``render.deformables``: soft-body and cloth surfaces, libuipc cloth) are dynamic meshes.
Their ``points`` are filled on the GPU and written from those buffers in one call per frame
(no host copy, no stage rebuild). Object looks (``behavior.look``) are authored up front: a shape with material bands
gets one prim per band, the prims of inactive bands and of hidden shapes are parked (far away at a millionth of their
size) in the same per-frame matrix write, and a look light's ``inputs:intensity`` is written when its band changes. Colour is read as linear ``HdrColor`` and
displayed on the GPU with the Nyx camera model (``looks.display_device``); depth is
``DistanceToImagePlaneSD``.

``mode`` is ``realtime`` (RTX Real-Time path tracing, DLSS denoised: the ``ovrtx_fast`` renderer) or
``pathtracing`` (the RTX path tracer, OptiX denoised: ``ovrtx_reference``); see
``stage.rtx_settings``. The principal point may sit anywhere, but RTX renders square pixels: a
view with ``fy != fx`` is drawn with ``fy = fx`` and says so in ``notes``. A session is rebuilt
when the set of image sizes or the sample settings change; focal length and principal point
changes are written to the live camera prims.
"""
from contextlib import nullcontext
import gc
import os
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path

import numpy as np

from ars.base.contracts.physics.effects import render_channel, surface_effects
from ars.base.contracts.render import appearance as contract
from ars.base.contracts.render.scene import linear_color
from ars.world.render.contract import RendererStartError
from ars.world.render.fisheye.resample import Lenses
from ars.world.render.deformables import has_axes, rigid_visuals, DEFAULT_COLOR, PARKED, Surfaces, write_points
from ars.base.contracts.render.scene import surface_material, ribbon_layout
from ars.world.physics.core.render_export import export_particle_surface, is_surface_splat
from ars.world.render.ovrtx import looks
from ars.world.render.ovrtx.film import film_back, square_pixels
from ars.world.render.ovrtx.memory import limit_compile_threads, trimmed_compile
from ars.world.render.ovrtx.stage import (COLOR_VAR, DEFAULT_GLASS, DEPTH_VAR, GLASS_ROUTES, LIGHTS, SHAPES, CameraPrim,
                                            MeshPrim, PointsPrim, author, camera_path, product_path)
from ars.world.render.poses import shape_world_poses, usd_camera_matrix
from ars.world.render.scene import cached_png, display_mesh, mjcf_mesh, planar_uv, render_scene, tessellate
from ars.world.render.stains import StainTexture, drawn_stains, stain_albedo

_FAR = 1000.  # metres; also the extent standing in for an unbounded Newton plane
GLASS_ENV = 'ARS_RENDER_OVRTX_GLASS'  # glass route: 'openpbr' (default), 'omniglass' or 'preview'


def glass_route(environ=None):
    """Validated OVRTX glass/transmission shading route from ``ARS_RENDER_OVRTX_GLASS`` (default ``openpbr``)."""
    value = (os.environ if environ is None else environ).get(GLASS_ENV, DEFAULT_GLASS)
    if value not in GLASS_ROUTES:
        raise ValueError(f'{GLASS_ENV}: expected one of {GLASS_ROUTES}, got {value!r}')
    return value


def _plane(scale):
    sx, sy = (scale[0], scale[1]) if min(scale[:2]) > 0 else (_FAR / 2, _FAR / 2)
    points = np.array([[-sx, -sy, 0.], [sx, -sy, 0.], [sx, sy, 0.], [-sx, sy, 0.]])
    return points, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32), np.tile([0., 0., 1.], (4, 1))


def mesh_material(meshes, shape, cache_dir=None):
    """The material fields the shape's own mesh carries (``scene.mesh_material``, as Nyx); in-memory textures
    become cached PNGs under ``cache_dir`` and are dropped without one."""
    from ars.world.render import scene
    png = None if cache_dir is None else (lambda image: scene.cached_png(cache_dir, image))
    mesh = scene.mesh_material(meshes, shape, png)
    texture = mesh.get('base_color_texture')
    return {} if texture and texture['path'].startswith('embedded:') else mesh


def shape_geometry(meshes, shape, material):
    """(points, indices, normals, uvs) in the shape frame with the scale baked in; ``meshes`` is
    ``RenderScene.meshes``."""
    texture = next((material[s] for s in looks.TEXTURE_SLOTS if s in material), None)
    if texture is not None and texture.get('projection') == 'mjcf':
        return mjcf_mesh(meshes, shape)
    source = meshes[shape.index] if shape.type in ('MESH', 'CONVEX_MESH') else None
    normals = uvs = None
    if shape.type in ('MESH', 'CONVEX_MESH'):
        scale = np.asarray(shape.scale, dtype=np.float64)
        # The shared render copy (as Nyx and newton_warp): crease normals when the file had none.
        vertices, flat, normals, remap = display_mesh(meshes, shape)
        points = np.asarray(vertices, dtype=np.float64) * scale
        indices = np.asarray(flat, dtype=np.int32).reshape(-1, 3)
        normals = normals if normals is not None and np.allclose(scale, scale[0]) else None
        if getattr(source, 'uvs', None) is not None:
            uvs = np.asarray(source.uvs, dtype=np.float64)
            uvs = uvs if remap is None else uvs[remap]
    elif shape.type == 'SPHERE':
        points, indices = tessellate(shape.type, shape.scale)
        normals = points / float(shape.scale[0])
    elif shape.type == 'PLANE':
        points, indices, normals = _plane(shape.scale)
    else:
        points, indices = tessellate(shape.type, shape.scale, source=meshes.get(shape.index))
    texture = next((material[s] for s in looks.TEXTURE_SLOTS if s in material), None)
    if texture is not None and texture.get('projection', 'mesh') != 'mesh':
        uvs = planar_uv(points, texture['projection'], texture['size'], texture['offset'])
    return points, indices, normals, uvs


def _stained(field, material, meshes, shape, folder):
    """Material and geometry of a stained surface (``world.render.stains``): its atlas mesh with the stain texture of
    the current mask, written content-addressed under ``folder``."""
    stain = StainTexture(field, stain_albedo(field, material, meshes, shape), (material['roughness'], material['metallic']))
    stain.bake()
    material = dict(material, base_color=(1., 1., 1.),
                    base_color_texture=dict(path=str(cached_png(folder, stain.image)), projection='mesh'))
    if stain.orm is not None:  # polish surface: its finish at stage creation
        material.update(roughness=1., metallic=1., orm_texture=dict(path=str(cached_png(folder, stain.orm)), projection='mesh'))
    vertices, faces, normals, uvs = field.geometry
    return material, (np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32).reshape(-1, 3), normals, uvs)


def start_renderer(ovrtx, config):
    """ovrtx.Renderer(config): a failure is RendererStartError (`auto`/`check` then draw with Nyx), except a rejected
    cache path (OVRTX keeps one cache root per process: ARS's cache wiring, never this host), which is reported as
    OVRTX_CACHE_CONFIG with the path so no fallback hides it."""
    # Carbonite workers inherit the starting thread's affinity. Spread gate processes over the allowed CPUs.
    threads = os.environ.get('ARS_OVRTX_THREADS')
    cpus = sorted(os.sched_getaffinity(0)) if threads and hasattr(os, 'sched_getaffinity') else []
    if cpus:
        start = os.getpid() % len(cpus)
        os.sched_setaffinity(0, (cpus[start:] + cpus[:start])[:int(threads)])
    try:
        return ovrtx.Renderer(config=config)
    except Exception as error:
        # OVRTX appends the whole config (cache_root_path included) to every start error; judge only the message.
        if 'CACHE_ROOT_PATH' in str(error).split('\nconfig:')[0].upper():
            raise RuntimeError(f'OVRTX_CACHE_CONFIG: {error} (cache_root_path {config.cache_root_path})') from error
        raise RendererStartError(f'OVRTX_START_FAILED: {type(error).__name__}: {error}') from error
    finally:
        if cpus:
            os.sched_setaffinity(0, cpus)


def _texture(material):
    return next((material[s] for s in looks.TEXTURE_SLOTS if s in material), None)


def particle_points(splats, appearance, add_material):
    """PointsPrims of the particle sets ``splats`` (``RenderScene.particle_splats`` rows) that hold particles, coloured
    by their appearance rule over their own colour as Nyx; ``add_material(material)`` returns the material index."""
    return [PointsPrim(f'particles_{k}', end - start, 2. * radius,
                       add_material(looks.effective(appearance, name, color or DEFAULT_COLOR, {})), PARKED)
            for k, (name, start, end, radius, color, *_) in enumerate(splats) if end > start]


def particle_surface_meshes(psurfs, appearance, add_material):
    """Dynamic fixed-capacity MeshPrims for reconstructed liquid/plastic particle surfaces."""
    meshes = []
    for k, ps in enumerate(psurfs):
        base = surface_material(ps.style, ps.color or DEFAULT_COLOR, clear_water=ps.clear_water)
        material = looks.effective(appearance, ps.name, ps.color or DEFAULT_COLOR, base)
        if 'double_sided' not in material:
            material = dict(material, double_sided=base.get('double_sided', False))
        normals = np.tile(np.array([[0., 0., 1.]], dtype=np.float32), (ps.max_verts, 1))
        meshes.append(MeshPrim(f'psurf_{k}', np.zeros((ps.max_verts, 3), dtype=np.float32),
                               np.zeros((ps.max_tris, 3), dtype=np.int32), add_material(material),
                               normals=normals, dynamic=True))
    return meshes


def surface_meshes(surfaces, appearance, add_material, cache_dir=None):
    """MeshPrims of ``surfaces`` (``render.deformables.Surfaces``): double-sided as Nyx draws them, coloured by
    their appearance rule over their own colour; ``add_material(material)`` returns the material index. Cloth UVs
    are raw rest metres for mesh-projected textures (the material applies their transform)."""
    peels = getattr(surfaces, 'ribbon_writers', ())
    if peels and cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    meshes = []
    for k, (name, count, triangles, uv, color) in enumerate(surfaces.rows):
        material = dict(looks.effective(appearance, name, color or DEFAULT_COLOR, surfaces.materials.get(name)), double_sided=True)
        for peel in peels if cache_dir is not None else ():
            material = peel.material(name, material, cache_dir)
        material.update(surfaces.thin_sheets.get(name, {}))
        # A thin sheet keeps its exact (unsubdivided) open surface with vertex normals rewritten every frame, as Nyx
        # shades it: per-face normals would make each triangle refract and reflect on its own and shimmer as it bends.
        sheet = name in surfaces.thin_sheets
        meshes.append(MeshPrim(f'surface_{k}', np.zeros((count, 3)), triangles, add_material(material),
                               normals=np.tile(np.float32([0., 0., 1.]), (count, 1)) if sheet else None,
                               uvs=uv if _texture(material) is not None else None, dynamic=True,
                               smooth=name not in surfaces.contact_shells and not sheet))
    return meshes


@cache
def _park_kernel():
    import warp as wp

    @wp.kernel
    def park(hidden: wp.array(dtype=wp.int32), matrices: wp.array(dtype=wp.mat44d)):
        i = wp.tid()
        if hidden[i] != 0:
            s, z = wp.float64(1.e-6), wp.float64(0.)
            matrices[i] = wp.mat44d(s, z, z, z, z, s, z, z, z, z, s, z, z, z, wp.float64(-1.e4), wp.float64(1.))

    return park


class _Session:
    """One OVRTX renderer with a loaded stage for a fixed tuple of camera image sizes and sample settings. Stains
    (``fields``) show the mask at stage creation: OVRTX 0.6 has no texture update."""

    def __init__(self, description, shapes, cameras, *, spp, denoise, mode='realtime', appearance=None, cache_dir=None,
                 progress=None, glass=DEFAULT_GLASS, sky_dome=True, fields=None, stain_dir=None, look=(), surface_fluids=None):
        report = progress or (lambda *a: None)
        os.environ.setdefault('OVRTX_SKIP_USD_CHECK', '1')  # usd-core's pxr and OVRTX's own USD coexist
        report('import')
        try:
            from ars.world.render.ovrtx import overlay
            overlay()  # the sidecar (ovrtx, ovstage, usd-core) joins sys.path here, not at registry import
            import ovrtx
            from pxr import Usd  # noqa: F401  (usd-core authors the stage)
        except Exception as error:  # a broken install or a missing native library: `auto` draws with Nyx instead
            raise RendererStartError(f'OVRTX_START_FAILED: {type(error).__name__}: {error}') from error
        import warp as wp
        self.ovrtx, self.rtx, self.binding, self.cache = ovrtx, None, None, None
        self.sizes = tuple((c.width, c.height) for c in cameras)
        self.compiled = False
        self.closed, self.device = False, wp.get_device(description.device)  # base.contracts.render.scene
        sources = description.meshes
        stains, lost = drawn_stains(description, fields, shapes) if fields else ({}, [])
        materials, keys, meshes, owners = [], {}, [], []
        self.look, self.bands, self.hidden = tuple(look), None, None
        self.variants, self.visibility = {}, []  # prim row -> (look row, band); (look row, prim rows)

        def material_index(material):
            key = repr(sorted(material.items()))
            if key not in keys:
                keys[key] = len(materials)
                materials.append(material)
            return keys[key]

        def add(name, shape, material, geometry, authored):
            from ars.world.render.deformables.sheet import open_sheet, sheet_transmission
            weight = sheet_transmission(authored)
            if weight and open_sheet(shape.type, *geometry[:2]):
                material = dict(material, transmission=weight, thickness=0., double_sided=True)
            meshes.append(MeshPrim(name, *geometry[:2], material_index(material), *geometry[2:]))
            owners.append(shape.index)

        for slot, shape in enumerate(shapes):
            report('shapes', slot, len(shapes))
            color, mesh = linear_color(shape), mesh_material(sources, shape, cache_dir)
            material = looks.effective(appearance, shape.label, color, mesh)
            authored = {**mesh, **(contract.material_for(appearance, shape.label) or {})}
            first = len(meshes)
            banded = next((i for i, row in enumerate(self.look)
                           if row.materials is not None and fnmatchcase(shape.label, row.shapes)), None)
            if shape.index not in stains and banded is not None:
                rule = contract.material_for(appearance, shape.label) or {}
                for band, fields in enumerate(self.look[banded].materials):
                    variant = contract.effective_material({**rule, **fields}, color, mesh)
                    add(f'shape_{shape.index}_band{band}', shape, variant, shape_geometry(sources, shape, variant), {**authored, **fields})
                    self.variants[len(meshes) - 1] = (banded, band)
            elif shape.index not in stains:
                add(f'shape_{shape.index}', shape, material, shape_geometry(sources, shape, material), authored)
            else:
                stained, (points, indices, normals, uvs) = _stained(stains[shape.index], material, sources, shape, stain_dir)
                if shape.type == 'PLANE' and min(shape.scale[:2]) <= 0:  # an unbounded plane keeps its extent; patch on top
                    add(f'shape_{shape.index}', shape, material, shape_geometry(sources, shape, material), authored)
                    add(f'stain_{shape.index}', shape, stained, (points + [0., 0., .0001], indices, normals, uvs), authored)
                else:
                    add(f'shape_{shape.index}', shape, stained, (points, indices, normals, uvs), authored)
            for i, row in enumerate(self.look):
                if row.visible is not None and fnmatchcase(shape.label, row.shapes):
                    self.visibility.append((i, tuple(range(first, len(meshes)))))
        self.surfaces = Surfaces(description, self.device, lambda name, color: _texture(
            looks.effective(appearance, name, color or DEFAULT_COLOR, {})), uv_transform=False, splats=False, appearance=(appearance or {}))
        dynamic = surface_meshes(self.surfaces, appearance, material_index, cache_dir)
        meshes += dynamic
        live_splats = tuple(s for s in description.particle_splats if s[2] > s[1])
        self.psurfs = [export_particle_surface(s, self.device) for s in live_splats if is_surface_splat(s)]
        psurf_prims = particle_surface_meshes(self.psurfs, appearance, material_index)
        meshes += psurf_prims
        self.sfluid_meshes = tuple(getattr(description, 'surface_fluid_meshes', ()))
        self.surface_fluids = surface_fluids
        sfluid_prims = []
        if self.sfluid_meshes:
            from pathlib import Path
            from PIL import Image
            import tempfile
            tex_dir = Path(stain_dir) if stain_dir is not None else (Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir()))
            tex_dir.mkdir(parents=True, exist_ok=True)
            for k, (name, count, tris, uvs, color) in enumerate(self.sfluid_meshes):
                mat = dict(base_color=(1., 1., 1.), metallic=0., roughness=0.14, double_sided=True)
                if surface_fluids is not None:
                    tex = tex_dir / f'ovrtx-sfluid-{k}.png'
                    Image.fromarray(surface_fluids.layers[k].render_rgb()).save(tex, compress_level=1)
                    mat['base_color_texture'] = {'path': str(tex), 'projection': 'mesh'}
                else:
                    mat['base_color'] = color or DEFAULT_COLOR
                sfluid_prims.append(MeshPrim(f'sfluid_{k}', np.zeros((count, 3), dtype=np.float32),
                                             tris, material_index(mat), uvs=uvs, dynamic=True))
            meshes += sfluid_prims
        self.splats = tuple(s for s in live_splats if not is_surface_splat(s) and not has_axes(s))
        points = particle_points(self.splats, appearance, material_index)
        self.vertices = self.blocks = self.centres = None
        self.psurf_v = self.psurf_n = self.psurf_i = self.sfluid_v = None
        self.sheet_paths, self.sheet_faces, self.sheet_blocks, self.sheet_n = [], [], [], []
        self.effect_vertices = None  # an effect's own vertex block (RenderScene.effect_surfaces), set by the owner
        self.dynamic_paths = [f'{SHAPES}/{m.name}' for m in dynamic]
        self.psurf_paths = [f'{SHAPES}/{m.name}' for m in psurf_prims]
        self.sfluid_paths = [f'{SHAPES}/{m.name}' for m in sfluid_prims]
        self.sfluid_v = [wp.zeros(m[1], dtype=wp.vec3, device=self.device) for m in self.sfluid_meshes] if sfluid_prims else None
        self.points_paths = [f'{SHAPES}/{p.name}' for p in points]
        if dynamic:
            self.vertices = wp.zeros(self.surfaces.vertex_count, dtype=wp.vec3, device=self.device)
            offsets = self.surfaces.offsets()
            self.blocks = [self.vertices[int(a):int(b)] for a, b in zip(offsets[:-1], offsets[1:])]
            sheets = [k for k, row in enumerate(self.surfaces.rows) if row[0] in self.surfaces.thin_sheets]
            self.sheet_paths = [self.dynamic_paths[k] for k in sheets]
            self.sheet_faces = [wp.array(np.asarray(self.surfaces.rows[k][2], dtype=np.int32).reshape(-1, 3), dtype=wp.int32,
                                         device=self.device) for k in sheets]
            self.sheet_blocks = [self.blocks[k] for k in sheets]
            self.sheet_n = [wp.zeros(len(self.blocks[k]), dtype=wp.vec3, device=self.device) for k in sheets]
        if self.psurfs:
            self.psurf_v = [wp.zeros(ps.max_verts, dtype=wp.vec3, device=self.device) for ps in self.psurfs]
            self.psurf_n = [wp.zeros(ps.max_verts, dtype=wp.vec3, device=self.device) for ps in self.psurfs]
            self.psurf_i = [wp.zeros(3 * ps.max_tris, dtype=wp.int32, device=self.device) for ps in self.psurfs]
        if points:
            self.centres = [wp.zeros(p.count, dtype=wp.vec3, device=self.device) for p in points]
        appearance = appearance or {}
        lights = looks.lights(appearance)
        # Look lights follow the profile's; each is authored at its full intensity, scaled per band at run time.
        self.look_lights = {i: (f'{LIGHTS}/{row.light["type"]}_{len(lights) + n}', None)
                            for n, i in enumerate(i for i, row in enumerate(self.look) if row.light is not None)}
        lights += [row.light for row in self.look if row.light is not None]
        stage, self.notes = author(meshes, materials, lights, appearance.get('environment'), cameras,
                                   spp=spp, denoise=denoise, mode=mode, glass=glass,
                                   sky_dome=sky_dome, points=points)
        for i, (light, _) in self.look_lights.items():
            self.look_lights[i] = (light, float(stage.GetPrimAtPath(light).GetAttribute('inputs:intensity').Get()))
        if lost:
            self.notes['contamination'] = f'no visual shape lies on the stain of {", ".join(lost)}; not drawn'
        self.tone, self.ev = looks.view_settings(appearance)
        try:
            report('startup')
            config = ovrtx.RendererConfig()
            config.log_level = 'error'
            config.selection_outline_enabled = False
            config.suppress_deprecation_warnings = True
            if self.device.is_cuda:
                # OVRTX picks GPU 0 unless told; it takes the CUDA ordinal (CUDA_VISIBLE_DEVICES applies).
                from ars.world.render.ovrtx import active_cuda_gpus
                config.active_cuda_gpus = active_cuda_gpus(self.device.ordinal)
            from ars.world.render.ovrtx import shader_cache
            # This process's cache slot (the same path for every renderer of the process); the log stays out of it.
            self.cache = shader_cache(getattr(ovrtx, '__version__', None),
                                      int(self.device.ordinal) if self.device.is_cuda else 0)
            config.cache_root_path = str(self.cache.path.resolve())
            config.log_file_path = str(self.cache.log.resolve())
            limit_compile_threads(ovrtx, self.cache.path)
            self.rtx = start_renderer(ovrtx, config)
            report('load')
            self.rtx.open_usd_from_string(stage.GetRootLayer().ExportToString())
            self.paths = [f'{SHAPES}/{m.name}' for m in meshes if not m.dynamic]
            if self.paths:
                self.binding = self.rtx.bind_attribute(prim_paths=self.paths, attribute_name='omni:xform',
                                                       semantic=ovrtx.Semantic.XFORM_MAT4x4,
                                                       prim_mode=ovrtx.PrimMode.MUST_EXIST)
            self.ids = wp.array(owners, dtype=wp.int32, device=self.device)
            self.rows = len(owners)
            self.films = [None] * len(cameras)
        except BaseException:
            self.close()
            raise

    def _write_shapes(self, model, state):
        import warp as wp
        if self.binding is None:
            return
        device = self.ovrtx.Device.CUDA if self.device.is_cuda else self.ovrtx.Device.CPU
        with self.binding.map(device=device, device_id=self.device.ordinal if self.device.is_cuda else 0) as mapping:
            matrices = wp.from_dlpack(mapping.tensor, dtype=wp.mat44d)
            shape_world_poses(self.ids, model.shape_body, model.shape_transform, state.body_q, matrices, 'usd_mat44d')
            if self.hidden is not None:
                wp.launch(_park_kernel(), dim=self.rows, inputs=[self.hidden, matrices], device=matrices.device)
            if matrices.device.is_cuda:
                mapping.unmap(stream=matrices.device.stream.cuda_stream)

    def _write_surfaces(self, model, state):
        """Deformable vertices and particle centres on the physics GPU, handed to OVRTX as each surface's and each
        particle set's ``points`` in one write. Widths stay as authored: OVRTX 0.6 draws stale spheres (whole blocks
        of earlier positions) when a Points prim's widths are rewritten every frame."""
        if self.vertices is None and self.centres is None and not self.psurfs and not self.sfluid_paths:
            return
        if self.vertices is not None:
            self.surfaces.write(model, state, self.vertices, self.effect_vertices)
            from ars.world.render.deformables.cloth_shell import vertex_normals
            for block, faces, normals in zip(self.sheet_blocks, self.sheet_faces, self.sheet_n):
                vertex_normals(block, faces, normals)
        for splat, centres in zip(self.splats, self.centres or ()):
            write_points(model, state, splat, centres)
        for ps, vb, nb, ib in zip(self.psurfs, self.psurf_v or (), self.psurf_n or (), self.psurf_i or ()):
            ps.write(model, state, vb, ib, nb)
        if self.sfluid_v and self.surface_fluids is not None:
            for k, vb in enumerate(self.sfluid_v):
                self.surface_fluids.layers[k].write_vertices(state, vb, offset=0)
        stream = self.device.stream.cuda_stream if self.device.is_cuda else None
        point_paths = self.dynamic_paths + self.psurf_paths + self.sfluid_paths + self.points_paths
        point_arrays = (self.blocks or []) + (self.psurf_v or []) + (self.sfluid_v or []) + (self.centres or [])
        if point_paths:
            self.rtx.write_array_attribute(point_paths, 'points', point_arrays,
                                           data_access=self.ovrtx.DataAccess.ASYNC, cuda_stream=stream)
        if self.sheet_paths:
            self.rtx.write_array_attribute(self.sheet_paths, 'normals', self.sheet_n,
                                           data_access=self.ovrtx.DataAccess.ASYNC, cuda_stream=stream)
        if self.psurf_paths:
            self.rtx.write_array_attribute(self.psurf_paths, 'normals', self.psurf_n,
                                           data_access=self.ovrtx.DataAccess.ASYNC, cuda_stream=stream)
            self.rtx.write_array_attribute(self.psurf_paths, 'faceVertexIndices', self.psurf_i,
                                           data_access=self.ovrtx.DataAccess.ASYNC, cuda_stream=stream)

    def _write_cameras(self, views):
        ovrtx = self.ovrtx
        paths = [camera_path(j) for j in range(len(views))]
        self.rtx.write_attribute(prim_paths=paths, attribute_name='omni:xform',
                                 tensor=np.stack([usd_camera_matrix(v['world_from_optical']) for v in views]),
                                 semantic=ovrtx.Semantic.XFORM_MAT4x4)
        films = [film_back(v['width'], v['height'], v['intrinsics']) for v in views]
        changed = [j for j, film in enumerate(films) if film != self.films[j]]
        if changed:
            for name in films[0]:
                self.rtx.write_attribute(prim_paths=[paths[j] for j in changed], attribute_name=name,
                                         tensor=np.array([films[j][name] for j in changed], dtype=np.float32))
            for j in changed:
                self.films[j] = films[j]

    def _colour(self, var, hdr):
        """``(rgb, hdr or None)`` from the ``HdrColor`` output, displayed on the GPU when the stage is on one."""
        ovrtx = self.ovrtx
        if not self.device.is_cuda:
            with var.map(device=ovrtx.Device.CPU) as mapped:
                array = np.array(np.from_dlpack(mapped), copy=True)
            return looks.display(array, self.tone, self.ev), (array if hdr else None)
        import warp as wp
        stream = wp.get_stream(self.device)
        mapped = var.map(device=ovrtx.Device.CUDA, sync_stream=stream.cuda_stream)
        try:
            image = wp.from_dlpack(mapped)
            rgb = looks.display_device(image, self.tone, self.ev, stream=stream)
            array = wp.clone(image, stream=stream) if hdr else None
        finally:
            mapped.unmap(stream=stream.cuda_stream)
        return rgb.numpy(), (None if array is None else array.numpy())

    def set_look(self, bands):
        """Show look band ``bands[i]`` of every look row: park the other bands' prims and hidden shapes, write the
        look lights' intensities."""
        import warp as wp
        bands = tuple(bands)
        if bands == self.bands:
            return
        hidden = np.zeros(self.rows, dtype=np.int32)
        for row, (i, band) in self.variants.items():
            hidden[row] = band != bands[i]
        for i, rows in self.visibility:
            if not self.look[i].visible[bands[i]]:
                hidden[list(rows)] = 1
        self.hidden = wp.array(hidden, dtype=wp.int32, device=self.device) if hidden.any() else None
        for i, (light, full) in self.look_lights.items():
            if self.bands is None or self.bands[i] != bands[i]:
                self.rtx.write_attribute(prim_paths=[light], attribute_name='inputs:intensity',
                                         tensor=np.array([full * self.look[i].intensity[bands[i]]], dtype=np.float32))
        self.bands = bands

    def write(self, model, state, views):
        """Shape poses, particle and deformable geometry and cameras of one frame (once, however many steps follow)."""
        self._write_shapes(model, state)
        self._write_surfaces(model, state)
        self._write_cameras(views)

    def reset_history(self):
        """Drop the accumulated (denoiser, temporal) history: the next step starts from this frame alone."""
        self.rtx.reset()

    def render(self, model, state, views, *, depth=False, hdr=False):
        """Writes the frame (``write``) and renders it: ``step``."""
        self.write(model, state, views)
        return self.step(views, depth=depth, hdr=hdr)

    def step(self, views, *, depth=False, hdr=False):
        """One synchronous step over every view's product of what was last written.

        Returns ``[{'rgb': uint8[H, W, 3], 'depth'?: float32[H, W], 'hdr'?: [H, W, 4]}]``; the linear
        ``HdrColor`` is copied to the host only when ``hdr`` is asked for."""
        ovrtx = self.ovrtx
        products = {product_path(j) for j in range(len(views))}
        with nullcontext() if self.compiled else trimmed_compile():  # the pipelines compile in the first step
            outputs = self.rtx.step(render_products=products, delta_time=1. / 60.)
        self.compiled = True
        frames = []
        for j in range(len(views)):
            path = product_path(j)
            if path not in outputs or not outputs[path].frames:
                raise RuntimeError(f'OVRTX step produced no frame for {path}')
            frame = {}
            for key, var in outputs[path].frames[0].render_vars.items():
                # Keyed by the RenderVar prim path (``/Render/Vars/HdrColor``); the source name is the AOV.
                name = getattr(var, 'source_name', None) or key.rsplit('/', 1)[-1]
                if name == COLOR_VAR:
                    frame['rgb'], array = self._colour(var, hdr)
                    if array is not None:
                        frame['hdr'] = array
                elif depth and name == DEPTH_VAR:
                    with var.map(device=ovrtx.Device.CPU) as mapped:
                        array = np.array(np.from_dlpack(mapped), copy=True)
                    frame['depth'] = np.nan_to_num(array.reshape(array.shape[:2]), nan=0., posinf=0.,
                                                   neginf=0.).astype(np.float32)
            if 'rgb' not in frame:
                raise RuntimeError(f'OVRTX product {path} carried no {COLOR_VAR} '
                                   f'(got {sorted(outputs[path].frames[0].render_vars)})')
            frames.append(frame)
        del outputs  # releases the step's result buffers (OVRTX frees them when the outputs object goes)
        return frames

    def close(self):
        if self.closed:
            return
        self.closed = True
        binding, self.binding = self.binding, None
        if binding is not None:
            try:
                binding.unbind()
            except Exception:
                pass
        self.vertices = self.blocks = self.effect_vertices = self.centres = self.psurf_v = self.psurf_n = self.psurf_i = None
        self.sheet_blocks = self.sheet_faces = self.sheet_n = []
        rtx, self.rtx = self.rtx, None
        if rtx is not None:
            rtx.destroy()
        del rtx
        gc.collect()  # release native wrappers before the next renderer starts (Nyx 0xC0000409 lesson)
        self.cache = None  # the slot stays this process's (ovrtx.cache): nothing is written or moved on close


class OvrtxStreamRenderer:
    """Renders in ``capture`` on the owner thread: OVRTX reads shape poses on the physics device."""

    behavior = None       # the scene's behaviour sidecar when it has looks (set in __init__)
    object_states = None  # recorded object states to draw (video replay); None reads the live scene

    def __init__(self, execution, workdir, *, id='ovrtx_fast', mode='realtime', appearance=None):
        self.id, self.execution, self.appearance, self.mode = id, execution, appearance, mode
        self.workdir = None if workdir is None else Path(workdir)
        self.scene = render_scene(execution)
        self.shapes = rigid_visuals(self.scene)
        self.session = None
        self.builds = 0
        self.notes = {}
        self.progress = None   # optional stage reporter set by RenderStream while preparing
        self.cache_dir = None  # persistent directory (OVRTX shader and texture caches), set by RenderStream
        self.glass = glass_route()
        self.lenses = Lenses(lambda: self.session.device)
        # Render stand-ins (tests, replay tools) carry only model and bindings; behaviour comes from a full execution.
        behavior = getattr(getattr(execution, 'config', None), 'behavior', None)
        self.behavior = behavior if behavior is not None and behavior.look else None
        self.object_states = None  # recorded object states to draw (video replay); None reads the live scene

    def _session(self, views):
        options = views[0].get('options', {})
        key = (tuple((v['width'], v['height']) for v in views), options.get('spp', 1), options.get('denoise', False),
               bool(options.get('sky_dome', True)))
        providers = [e.render() for e in surface_effects(self.execution)]
        ribbons = ribbon_layout(providers)
        if ribbons:
            from dataclasses import replace
            self.scene = replace(self.scene, ribbons=ribbons)
            key += tuple((i, shape) for i, _, shape in ribbons)
        if self.session is None or self.session.key != key:
            self.close()
            cameras = [CameraPrim(v['width'], v['height'], v['intrinsics'], v['world_from_optical'], far=_FAR)
                       for v in views]
            cache_dir = self.cache_dir if self.cache_dir is not None else (
                None if self.workdir is None else self.workdir / 'ovrtx-cache')
            self.builds += 1
            self.session = _Session(self.scene, self.shapes, cameras, spp=key[1], denoise=key[2], mode=self.mode,
                                    appearance=self.appearance, cache_dir=cache_dir, progress=self.progress,
                                    glass=self.glass, sky_dome=key[3], fields=render_channel(self.execution, 'stains'),
                                    stain_dir=None if self.workdir is None else self.workdir / 'stains',
                                    look=self.behavior.look if self.behavior else (),
                                    surface_fluids=render_channel(self.execution, 'fluid_meshes'))
            self.session.key = key
            self.notes = dict(self.session.notes)
            if self.progress:
                self.progress('first_frame')
        self.session.effect_vertices = {i: p for i, p in enumerate(providers)}
        return self.session

    def render_many(self, state, views, *, depth=False, hdr=False):
        """Every view in one step (one render product each); views share the sample options of the first."""
        passes = max(1, int(views[0].get('options', {}).get('passes', 1)))
        session = self._session(views)
        anisotropic = [j for j, v in enumerate(views) if not square_pixels(v['intrinsics'])]
        if anisotropic:
            self.notes['intrinsics'] = (f'RTX renders square pixels: fy drawn as fx for view(s) {anisotropic} '
                                        '(cx, cy exact)')
        else:
            self.notes.pop('intrinsics', None)
        if self.behavior is not None:
            session.set_look(self.behavior.bands(
                self.object_states if self.object_states is not None else self.execution.object_states()))
        session.write(self.execution.model, state, views)  # once: further passes only accumulate samples
        for _ in range(passes - 1):
            session.step(views)
        return session.step(views, depth=depth, hdr=hdr)

    def reset_history(self):
        """Forget the denoiser and temporal history (a camera cut or a jump in the scene): the next frame is drawn
        from itself alone, without smearing the previous one into disoccluded pixels. A no-op before the first frame."""
        if self.session is not None:
            self.session.reset_history()

    def capture(self, state, view):
        from ars.world.render.contract import pinhole_view
        return self.render(state, [pinhole_view(view)], frozenset({'color'}))

    def render(self, state, views, outputs):
        return self.lenses.render(lambda pinholes: self._pinholes(state, pinholes, outputs), views, outputs)

    def _pinholes(self, state, views, outputs):
        views = [dict(view, intrinsics={k: view[k] for k in ('fx', 'fy', 'cx', 'cy')}) for view in views]
        images = self.render_many(state, views, depth='depth_z' in outputs, hdr='hdr' in outputs)
        names = dict(rgb='color', depth='depth_z', hdr='hdr')
        return [{names[k]: v for k, v in image.items()} for image in images]

    def set_object_states(self, states):
        self.object_states = states

    def finish(self, job):
        return job

    def close(self):
        session, self.session = self.session, None
        if session is not None:
            session.close()
