"""Renderer-neutral scene facts shared by the editor description and every viewport renderer.

What a scene shows (``render_scene``: the cached ``ars.render-scene.v1`` description, and its display shapes),
the pinhole checks backends with fewer camera models need, primitive tessellation for backends that take
triangle meshes, the material a shape's own mesh carries and the render copy of its triangles
(``display_mesh``). Camera bases and quaternion order are ``base.contracts.world_frame`` (array helpers in
``render.poses``). Nothing here owns a renderer, a device resource or physics state, or reads the Newton
model's static arrays (``world.physics.core.render_export`` does).
"""
from dataclasses import replace
from functools import lru_cache
import math
import threading
import weakref

from ars.base.contracts.render import mjcf_texture
from ars.base.contracts.render.scene import DISPLAY_TYPES, RenderShape as DisplayShape, linear_color, srgb_to_linear  # noqa: F401  (re-exported)

_SCENES = weakref.WeakKeyDictionary()  # Execution -> its RenderScene at the newest key
_SCENES_LOCK = threading.Lock()


from ars.world.assets.geometry.tessellate import tessellate


def scene_key(execution):
    """When the static render facts can change: a new generation (reset, restore) or a live static-position edit."""
    return (getattr(execution, 'generation', 0), getattr(execution, 'environment_version', 0))


def render_scene(execution):
    """The ``ars.render-scene.v1`` description of ``execution`` (base.contracts.render.scene), exported once per
    ``scene_key`` by ``world.physics.core.render_export`` and shared by every renderer, availability check and ``describe``."""
    from ars.world.physics.core.render_export import export_render_scene
    key = scene_key(execution)
    try:
        with _SCENES_LOCK:
            cached = _SCENES.get(execution)
    except TypeError:  # not weakly referenceable (test stand-ins): no cache
        return export_render_scene(execution, key)
    if cached is not None and cached.key == key:
        return cached
    # Exported outside the lock: the export borrows the owner's state lock (read_state).
    scene = export_render_scene(execution, key)
    with _SCENES_LOCK:
        _SCENES[execution] = scene
    return scene


def display_shapes(execution):
    """Every non-site shape that is shown or collides, in shape order (``render_scene(execution).shapes``)."""
    return list(render_scene(execution).shapes)


def extra_groups(description):
    """The rows of ``description`` whose surfaces the physics model holds neither as triangles nor as shapes: effect
    surfaces, cable tubes, articulated skins, cords and peel strips (rod capsules are shapes)."""
    return (*description.effect_surfaces, *description.particle_tubes, *description.skins, *description.ribbons,
            *(s for s in description.strands if s[1] != 'body'))


def shapes_only(description):
    """``description`` without the surfaces of ``extra_groups``, for passes that measure shapes."""
    return replace(description, effect_surfaces=(), effect_layout=(), particle_tubes=(), skins=(), ribbons=(), strands=())


def clear_surfaces(execution):
    """Names of the effect surfaces and skins with a clear material (``transmission`` >= 0.5)."""
    from ars.base.contracts.render.appearance import effective_material, material_for
    from ars.world.render.deformables import DEFAULT_COLOR
    from ars.world.render.registry import appearance
    description = render_scene(execution)
    rows = [(row[0], row[4]) for row in description.effect_surfaces] + [(row[0], row[2]) for row in description.skins]
    if not rows:
        return []
    profile, declared = appearance(execution), dict(description.surface_materials)
    return [name for name, color in rows
            if effective_material(material_for(profile, name), color or DEFAULT_COLOR, declared.get(name))['transmission'] >= .5]


def single_surface_world(execution):
    reason = single_rigid_world(execution)
    if reason != 'PARTICLES_UNSUPPORTED':
        return reason
    description = render_scene(execution)
    for name, _, _, triangles, _ in description.particle_surfaces:
        if not len(triangles):
            return f'particle set {name} has no renderable surface'
    return None


def single_rigid_world(execution):
    """Reason code when a scene is outside what the viewport renderers draw, else None."""
    if hasattr(execution, 'layout') or execution.model.world_count > 1:
        return 'MULTI_WORLD_UNSUPPORTED'
    if execution.model.particle_count:
        return 'PARTICLES_UNSUPPORTED'
    return None


def vertical_fov(height, fy):
    return 2. * math.atan(height / (2. * fy))


def centered_pinhole_issue(view, *, focal_tolerance=.01, centre_tolerance_px=.5):
    """For backends that only take a vertical field of view: equal focal lengths, centred principal point. A fisheye is
    drawn from views that have both (``render.fisheye``)."""
    if 'lens' in view:
        return None
    i = view['intrinsics']
    if (abs(i['fx'] - i['fy']) > focal_tolerance * i['fy'] or abs(i['cx'] - (view['width'] - 1) / 2) > centre_tolerance_px
            or abs(i['cy'] - (view['height'] - 1) / 2) > centre_tolerance_px):
        return 'VIEW_UNSUPPORTED'
    return None


def planar_uv(vertices, projection, size, offset):
    """Texture coordinates from shape-frame positions: u, v = axis / size + offset."""
    import numpy as np
    axes = {'planar_xy': (0, 1), 'planar_xz': (0, 2), 'planar_yz': (1, 2)}[projection]
    v = np.asarray(vertices, dtype=np.float64)
    return np.stack([v[:, axes[0]] / size[0] + offset[0], v[:, axes[1]] / size[1] + offset[1]], axis=1)


def mjcf_uv(triangles, shape):
    """MJCF texture UVs (``base.contracts.render.mjcf_texture.uvs``) at the corners of shape-frame ``triangles``."""
    import numpy as np
    corners = np.asarray(triangles, dtype=float).reshape(-1, 3, 3).tolist()
    return np.asarray(mjcf_texture.uvs(shape.material, shape.type, shape.material['size'], corners), dtype=float)


def mjcf_mesh_uv(uvs, shape):
    """A textured mesh's own UVs with the MJCF texture repeat applied."""
    from ars.base.contracts.render.appearance import uv_transform
    import numpy as np
    repeat = mjcf_texture.repeat(shape.material, shape.type, shape.material['size'])
    matrix = np.asarray(uv_transform(dict(scale=repeat)))
    return np.asarray(uvs) @ matrix[:, :2].T + matrix[:, 2]


def mjcf_mesh(meshes, shape):
    """Split UV seams without changing the model's geometry."""
    import numpy as np
    vertices, indices = tessellate(shape.type, shape.scale, source=meshes.get(shape.index))
    triangles = vertices[indices.reshape(-1, 3)]
    return triangles.reshape(-1, 3), np.arange(triangles.size // 3, dtype=np.uint32).reshape(-1, 3), None, mjcf_uv(triangles, shape)


def mesh_material(meshes, shape, png=None):
    """Material fields carried by the shape's own mesh (``meshes[shape.index]``), or {}: its authored MJCF and
    OBJ/MTL material (``shape.material``, mapped by ``base.contracts.render.mjcf_texture.material``), else the mesh
    file's texture (``projection: mesh``) when the mesh has one with per-vertex UVs.

    Newton's mesh roughness/metallic are not used: for the formats MJCF loads (OBJ/MTL, STL) they come from
    heuristics (MTL ``Ns`` >= 1 reads as roughness 0, ``Ks`` as metallic), not from authored PBR values.
    In-memory textures (trimesh-decoded images) become the file ``png(image)``; without ``png`` (probes) the
    path is a content label ``embedded:<sha256>``."""
    import os
    from pathlib import Path
    if shape.material is not None:
        return mjcf_texture.material(shape.material, shape.type, has_mesh_uvs(meshes, shape))
    if shape.type not in ('MESH', 'CONVEX_MESH') or not has_mesh_uvs(meshes, shape):
        return {}
    texture = getattr(meshes[shape.index], 'texture', None)
    if texture is None:
        return {}
    if isinstance(texture, (str, os.PathLike)):
        if not Path(texture).is_file():
            return {}
        path = str(Path(texture).resolve())
    else:
        image = _uint8_image(texture)
        path = str(png(image)) if png is not None else 'embedded:' + _image_digest(image)
    return {'base_color_texture': dict(path=path, projection='mesh', texcoord=0)}


def _uint8_image(image):
    import numpy as np
    image = np.ascontiguousarray(np.asarray(image))
    if image.dtype != np.uint8:
        scale = 255. if float(image.max(initial=0.)) <= 1. else 1.
        image = np.clip(np.asarray(image, dtype=np.float64) * scale, 0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    return image


def _image_digest(image):
    import hashlib
    return hashlib.sha256(b'ars-mesh-png-v1' + repr(image.shape).encode() + image.tobytes()).hexdigest()


def cached_png(root, image):
    """Content-addressed PNG under ``root/mesh-png`` for a uint8 image."""
    import os
    from pathlib import Path
    from PIL import Image
    path = Path(root) / 'mesh-png' / (_image_digest(image) + '.png')
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f'{path.stem}.{os.getpid()}.tmp.png')
        Image.fromarray(image).save(partial)
        os.replace(partial, path)
    return path


def has_mesh_uvs(meshes, shape):
    if shape.type not in ('MESH', 'CONVEX_MESH'):
        return False
    source = meshes[shape.index]
    uvs = getattr(source, 'uvs', None)
    return uvs is not None and len(uvs) == len(source.vertices)


_DISPLAY_MESHES = weakref.WeakKeyDictionary()  # Newton Mesh -> its render copy (the model's meshes do not change)


def display_mesh(meshes, shape):
    """Render copy of a MESH shape's triangles in its mesh frame (shape scale not applied):
    ``(vertices float32 [k, 3], indices uint32 [3m] (flat, as Newton keeps them), normals float32 [k, 3], source)``.

    ``meshes`` maps shape index to mesh source (``RenderScene.meshes``; a Newton-native backend may pass
    ``model.shape_source``). Render only: collision and physics keep the mesh as loaded. When the mesh's normals
    are ones its loader averaged over every face at a shared vertex (``ars.world.assets.geometry.normals.derived_normals``: the file had none,
    as an OBJ without ``vn`` or an STL) and some vertex sits on a crease, the copy splits those vertices along edges
    sharper than ``CREASE_DEG`` (30 degrees) and gives them crease normals; every other vertex keeps its loaded
    normal. ``source`` (int64 [k]) then maps copied vertices to source vertices (for UVs). Authored normals, and
    meshes without a smoothed-over crease, come back as loaded with ``source`` None. Deterministic; computed once
    per mesh."""
    import numpy as np
    from ars.world.assets.geometry.normals import crease_lean, crease_normals, derived_normals
    mesh = meshes[shape.index]
    cached = _DISPLAY_MESHES.get(mesh)
    if cached is None:
        vertices = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
        indices = np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)
        normals = getattr(mesh, 'normals', None)
        origin = derived_normals(vertices, indices, normals) if normals is None or crease_lean(vertices, indices, normals) else None
        source = None
        if origin is not None:
            source, faces, crease = crease_normals(vertices, indices, weld=origin == 'position' or normals is None,
                                                   normals=normals)
            if len(source) == len(vertices) and (source == np.arange(len(vertices))).all() and normals is not None:
                source = None  # nothing split
        if source is None:
            cached = (vertices, indices.astype(np.uint32).reshape(-1), None if normals is None else
                      np.asarray(normals, dtype=np.float32).reshape(-1, 3), None)
        else:
            cached = (vertices[source], faces.astype(np.uint32).reshape(-1), crease.astype(np.float32), source)
        for array in cached:
            if array is not None:
                array.flags.writeable = False
        _DISPLAY_MESHES[mesh] = cached
    return cached


GLASS = .04  # Fresnel reflectance at normal incidence, n = 1.5
METAL = .6  # inferred: bare metals reflect > 0.6 in the near infrared, mostly specularly


def shape_reflectance(execution, description, device, recoloured=()):
    """Per-shape reflectance at a depth sensor's projector wavelength (near infrared).

    A shape's ``ir_albedo`` is the material field of that name (``base.contracts.render.appearance``; scene looks or a
    selected profile set it per shape glob). Unset, it follows the material class: transmissive materials
    (``transmission`` >= 0.5) return ``GLASS`` and metals (``metallic`` >= 0.5) ``METAL``. Other materials use the visible
    luminance of their base colour times the mean luminance of its texture (``effective_material``: the look's or the
    default stage's, else the mesh's own texture with its base colour factor) where a rule sets the colour or the material
    has a texture, else the shape colour the camera draws. That colour alone can be far off: the camera draws no looks
    (Newton's ground plane is near black), and an OBJ texture already holds the colour the shape colour repeats.
    ``recoloured`` shape indices keep the drawn colour: the caller randomises it. Visible colour is a weak proxy: many black dyes and fabrics are bright in the near infrared, while
    carbon-black plastics are dark in both (HAMMER D435 IR returns).

    Returns (ir, texture) float32 tensors over shape indices for ``DepthSensorModel.from_render``: ``ir`` the near-infrared
    albedo (NaN = use the drawn colour), ``texture`` the mean linear luminance of the base-colour texture (1 without
    one)."""
    import numpy as np
    import torch
    from ars.base.contracts.render.appearance import effective_material, material_for
    from ars.world.render.registry import appearance
    profile = appearance(execution)
    count = max((s.index for s in description.shapes), default=-1) + 1
    ir, texture = np.full(count, math.nan, np.float32), np.ones(count, np.float32)
    for shape in description.shapes:
        mesh = mesh_material(description.meshes, shape)
        rule = material_for(profile, shape.label) or {}
        material = effective_material(rule, linear_color(shape), mesh)
        source = mesh if shape.index in recoloured else material
        if 'base_color_texture' in source:
            texture[shape.index] = _mean_luminance(source['base_color_texture']['path'],
                                                   getattr(description.meshes.get(shape.index), 'texture', None))
        known = source is material and ('base_color' in rule or 'base_color_texture' in material)
        ir[shape.index] = _ir_albedo(material, texture[shape.index] if known else math.nan)
    return torch.as_tensor(ir, device=device), torch.as_tensor(texture, device=device)


def _ir_albedo(material, texture):
    """Near-infrared albedo of a material whose base-colour texture has the mean luminance ``texture``."""
    if 'ir_albedo' in material:
        return material['ir_albedo']
    if material['transmission'] >= .5:
        return GLASS
    if material['metallic'] >= .5:
        return METAL
    return texture * sum(a * b for a, b in zip(material['base_color'], (.2126, .7152, .0722)))


def particle_reflectance(execution, description, extra=()):
    """(first particle, end, albedo) of each particle set, cloth, soft body and ``extra`` surface
    (``newton_warp.surfaces.ExtraSurfaces.rows``), by the rule of ``shape_reflectance`` for the material Nyx and OVRTX
    draw it with. A clear liquid returns
    nothing (0): its surface mirrors about 2 % of the light away from the camera, and the projected pattern lands on
    what is behind it."""
    from ars.base.contracts.render.appearance import effective_material, material_for
    from ars.base.contracts.render.scene import SURFACE_RENDER_STYLES, surface_material
    from ars.world.render.deformables import DEFAULT_COLOR
    from ars.world.render.registry import appearance
    profile, declared = appearance(execution), dict(description.surface_materials)
    sets = [(name, start, end, color, declared.get(name), False)
            for name, start, end, _, color in description.particle_surfaces]
    sets += [(name, start, end, color, surface_material(style, color or DEFAULT_COLOR)
              if style in SURFACE_RENDER_STYLES else None, style == 'refractive_surface')
             for name, start, end, _, color, style, *_ in description.particle_splats]
    sets += [(*row, False) for row in extra]
    rows = []
    for name, start, end, color, base, liquid in sets:
        material = effective_material(material_for(profile, name), color or DEFAULT_COLOR, base)
        texture = _mean_luminance(material['base_color_texture']['path'], None) if 'base_color_texture' in material else 1.
        clear = liquid and material['transmission'] >= .5 and 'ir_albedo' not in material
        rows.append((start, end, 0. if clear else _ir_albedo(material, texture)))
    return rows


@lru_cache(maxsize=1024)
def _file_luminance(path, mtime_ns):
    from PIL import Image
    return _mean_luminance(None, Image.open(path).convert('RGB'))


def _mean_luminance(path, image):
    import numpy as np
    from pathlib import Path
    if path is not None and Path(path).is_file():
        return _file_luminance(str(path), Path(path).stat().st_mtime_ns)
    if image is None or isinstance(image, (str, Path)):
        return 1.
    rgb = np.asarray(image, np.float32)[..., :3]
    rgb = rgb / 255. if rgb.max() > 1. else rgb
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return float((linear @ np.array([.2126, .7152, .0722], np.float32)).mean())
