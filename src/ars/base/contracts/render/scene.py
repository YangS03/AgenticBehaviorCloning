"""``ars.render-scene.v1``: the static scene every renderer draws, engine-free.

One description per Execution generation and environment version, exported by the physics side
(``world.physics.core.render_export.export_render_scene``) and cached by ``world.render.scene.render_scene``. The viewport
renderers (Nyx, OVRTX), their availability checks, the appearance probe and the editor description
(``app.runtime.session.visual.describe``) read static shape facts from it instead of the Newton model's ``shape_*`` arrays,
labels and ``shape_source``. Dynamic poses (``body_q``) are not part of it.

Conventions are ``base.contracts.world_frame``: metres, +Z up, quaternions (x, y, z, w).
"""
from dataclasses import dataclass

RENDER_SCENE_SCHEMA = 'ars.render-scene.v1'
DISPLAY_TYPES = ('PLANE', 'BOX', 'SPHERE', 'CAPSULE', 'CYLINDER', 'MESH', 'ELLIPSOID', 'CONE', 'HFIELD', 'CONVEX_MESH')
PARTICLE_RENDER_STYLES = ('points', 'refractive_surface', 'opaque_surface', 'opaque_liquid')
SURFACE_RENDER_STYLES = frozenset(('refractive_surface', 'opaque_surface', 'opaque_liquid'))


def particle_render_style(phase, *, opaque=False):
    """Render style derived from particle material phase (liquid -> refractive surface, plastic/paste -> opaque surface)."""
    if phase == 'liquid':
        return 'opaque_liquid' if opaque else 'refractive_surface'
    if phase in ('plastic', 'paste'):
        return 'opaque_surface'
    return 'points'


def surface_material(style, color, *, refractive=True, clear_water=False):
    """Default mesh material for a reconstructed particle surface (appearance rules override)."""
    rgb = tuple(float(c) for c in color)
    if style == 'refractive_surface':
        if refractive:
            tint = tuple(min(1.0, 0.35 + 0.65 * c) for c in rgb)
            return dict(
                base_color=(0.94, 0.98, 1.0),
                metallic=0.0,
                roughness=0.02,
                transmission=1.0,
                ior=1.333,
                attenuation_color=tint,
                attenuation_distance=0.05 if clear_water else 0.14,
                thickness=0.025,
                double_sided=False,
            )
        return dict(base_color=rgb, metallic=0.0, roughness=0.08, double_sided=True)
    return dict(base_color=rgb, metallic=0.0, roughness=0.14 if style == 'opaque_liquid' else 0.78, double_sided=True)


@dataclass(frozen=True)
class RenderShape:
    index: int             # physics shape slot (device pose kernels and buffers index by it)
    type: str              # engine geometry name; DISPLAY_TYPES are the ones renderers draw
    body: int              # -1 for world-fixed shapes
    local_pose: list       # body_from_shape (px, py, pz, qx, qy, qz, qw)
    scale: list            # Newton shape scale; surface conventions in world.render.scene.tessellate
    color: list            # RGB in [0, 1]: linear, or sRGB-encoded when ``srgb`` (read it through ``linear_color``)
    visual: bool           # shown, including a robot collider shown as its display
    source_visual: bool    # the engine's visible flag
    display_fallback: bool
    collision: bool
    label: str = ''        # shape label, e.g. ``<instance>/<model>/worldbody/<bodies>/<geom>``
    material: dict | None = None
    srgb: bool = False     # ``color`` is an MJCF rgba: a display colour, which MuJoCo shows unconverted
    world: int = -1        # world of a batched execution the shape belongs to (-1 = shared by every world)


def srgb_to_linear(rgb):
    return tuple(c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in map(float, rgb))


def linear_color(shape):
    """The shape's linear RGB base colour for renderers that work in linear light (Nyx, OVRTX)."""
    return srgb_to_linear(shape.color[:3]) if shape.srgb else tuple(float(c) for c in shape.color[:3])


def ribbon_layout(providers):
    return tuple((i, *p['ribbons']) for i, p in enumerate(providers) if 'ribbons' in p)


@dataclass(frozen=True, eq=False)
class RenderScene:
    """Static render facts at ``key`` (``(generation, environment_version)`` of the Execution).

    ``meshes`` maps MESH/CONVEX_MESH to mesh sources and HFIELD to its heightfield source. Meshes have ``vertices`` (float [k, 3]),
    ``indices`` (flat int [3m]), ``normals`` (float [k, 3] or None), ``uvs`` (float [k, 2] or None) and ``texture``
    (a file path, an in-memory image or None). They are the physics model's own objects: read-only for every
    consumer (``world.render.scene.display_mesh`` makes the render copy)."""
    shapes: tuple          # RenderShape for every non-site shape that is shown or collides, in shape order
    meshes: object         # Mapping[int, mesh source]
    body_labels: tuple     # body index -> label
    world_count: int
    device: str            # physics device, e.g. 'cuda:0' or 'cpu'
    key: tuple = ()
    schema: str = RENDER_SCENE_SCHEMA

    particle_surfaces: tuple = ()  # (name, start, end, entity-local triangle indices, rgb or None); spans may repeat
    # (name, uv float [n, 2] m: the flattened rest surface, half thickness m) per cloth; renderers that draw
    # cloth thickness offset its surface by +-half along vertex normals
    particle_shells: tuple = ()
    particle_splats: tuple = ()  # (name, start, end, radius, linear RGB[, render_style in PARTICLE_RENDER_STYLES, clear_water[, ellipsoid semi-axes (m)]])
    # (name, uv float [n, 2] m over the soft's whole particle span: its rest shape projected on its two longest local
    # axes, cover subdivisions, cover smoothing) per soft volume (base.contracts.scene.deformables.SoftCover)
    particle_covers: tuple = ()
    # (name, start, end, radius m, linear RGB or None) per cable piece: its vertex polyline drawn as a tube
    particle_tubes: tuple = ()
    # Surfaces a physics effect owns outside the Newton state (libuipc cloth): (name, start, end, triangle indices
    # into [start, end), rgb or None) over the effect's vertex block (Effect.render()['vertices']).
    effect_surfaces: tuple = ()
    # (name, uv float [n, 2], offset_m float) for effect surfaces with UVs and/or signed smooth-normal offset
    # (e.g. front/back faces of a two-sided adhered film).
    effect_shells: tuple = ()
    surface_fluid_meshes: tuple = ()  # (name, count, tris [m,3], uvs [count,2], linear RGB)
    body_worlds: tuple = ()  # body index -> world of a batched execution (-1 = shared by every world)
    skins: tuple = ()  # (name, faces, linear RGB, vertex offsets, body slots, local points, weights)

    surface_materials: tuple = ()  # (surface name, PBR defaults) before appearance overrides

    # (name, body/particle/effect, start, end, radius, RGB, capsule lengths). Effect cords are closed.
    strands: tuple = ()

    ribbons: tuple = ()  # (geometry provider index, spec, current ribbon dimensions)
    contact_shells: tuple = ()  # cloth_uipc liquid_shell names whose swept contact disables Loop subdivision

    effect_layout: tuple = ()  # per provider: surface count, strand count

    def visual_shapes(self):
        return [s for s in self.shapes if s.visual]
