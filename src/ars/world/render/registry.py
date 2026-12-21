"""Viewport renderer backends, selected explicitly by id like the physics backends; none is assumed to be the only renderer.

A backend is created on the worker owner thread for one stream and implements:

``render(state, views, outputs)`` (``capture`` adapts one legacy colour view)
    Owner thread, inside ``Execution.read_state``. Copy whatever the render needs from the
    borrowed state and return a job; never mutate the state or keep references to it.
``finish(job)``
    Encoder thread. Return a list of Frame dictionaries for the job. A backend that renders
    elsewhere (another process or device) does that work here, not on the owner thread. Backends
    that launch work on the physics device render in ``render`` instead: kernels launched from
    another thread could interleave with the owner's CUDA graph capture.
``close()``
    Owner thread. Release device resources. An earlier job may still be in ``finish``.

Adding a renderer means adding one RendererSpec below: an availability rule over the scene, an
optional per-view rule for camera models it cannot draw, a factory, and optionally a warm-up hook
(slow imports run once in the background when the renderer is available). Backends may expose
`progress` (stage reporter) and `cache_dir` (persistent directory) attributes; the stream sets them. Shared scene facts
(display shapes, camera bases, tessellation) live in ``render.scene``; the browser and the wire
protocol already carry the renderer id end to end.
"""
from collections import Counter
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path

from ars.base.contracts.render.appearance import APPEARANCE_ENV, load_appearance
from ars.base.contracts.render.optical import Capabilities, ray_traced
from ars.world.render.scene import (DISPLAY_TYPES, centered_pinhole_issue, clear_surfaces, extra_groups, render_scene,
                                    single_surface_world)


def _ovrtx_backend():
    """The OVRTX opt-in/availability module, imported on first use so loading the registry does not load a backend."""
    from ars.world.render import ovrtx
    return ovrtx


def _any_view(view):
    return None


@dataclass(frozen=True)
class RendererOption:
    """One user-adjustable renderer setting, published to the browser and checked on every view."""
    name: str
    kind: str                      # 'int' or 'bool'
    default: object
    minimum: int | None = None
    maximum: int | None = None

    def check(self, value):
        if self.kind == 'bool':
            return value if type(value) is bool else None
        if type(value) is int and self.minimum <= value <= self.maximum:
            return value
        return None

    def to_dict(self):
        row = dict(name=self.name, kind=self.kind, default=self.default)
        if self.kind == 'int':
            row.update(minimum=self.minimum, maximum=self.maximum)
        return row


@dataclass(frozen=True)
class RendererSpec:
    id: str
    availability: object           # (execution) -> reason code or None when supported
    create: object                 # (execution, workdir) -> backend; workdir is a private scratch directory
    capabilities: Capabilities = Capabilities()
    options: tuple = ()             # RendererOption declarations; the stream resolves view options against them
    warm: object = None             # optional () -> None: slow one-off imports, run once in the background when available
    # Its libraries take the Python GIL while they load (usd-core's pxr). An import on another thread at that moment
    # deadlocks the process (GIL against the loader lock): never a `warm` hook, and creation waits for running ones.
    loads_alone: bool = False

    anti_aliasing: dict | None = None  # RGB coverage at the declared quality setting; None means undeclared
    # Physically based light transport by ray/path tracing (the RTX look: global illumination, the appearance
    # profile's lights, PBR materials and environment). A primary-ray caster with one fixed direct light (newton_warp)
    # is not. Reconstruction final renders require it (rubric VIS-09), so a new ray-traced renderer only sets this.
    ray_traced: bool = False

    @property
    def view_issue(self):
        return centered_pinhole_issue if self.capabilities.intrinsics == 'centered_square' else _any_view

    def resolve_options(self, given):
        """Declared defaults overlaid with the view's options, or a reason code for unknown/invalid ones."""
        declared = {o.name: o for o in self.options}
        if set(given) - set(declared):
            return 'OPTION_UNKNOWN'
        resolved = {name: o.default for name, o in declared.items()}
        for name, value in given.items():
            checked = declared[name].check(value)
            if checked is None:
                return 'OPTION_INVALID'
            resolved[name] = checked
        return resolved


def newton_create(execution, workdir, scene=None, stains=True):
    """A newton_warp stream renderer of `scene` (default: the execution's render scene), drawing the execution's
    stains and surface pictures unless ``stains`` is False."""
    from ars.base.contracts.physics.effects import render_channel, surface_effects
    from ars.world.render.newton_warp.stream import NewtonStreamRenderer
    from ars.world.render.deformables.surface_textures import collect_surface_textures
    fields = render_channel(execution, 'stains') if stains else None
    textures = collect_surface_textures(execution) if stains else {}
    scene = scene or render_scene(execution)
    extra = dict(profile=appearance(execution), effects=lambda: [e.render() for e in surface_effects(execution)]
                 ) if extra_groups(scene) else {}
    return NewtonStreamRenderer(execution.model, scene, fields, textures=textures, **extra)


# The look of a scene that sets no lighting: an 8 lux key and a 2 lux fill directional light (Nyx adds ~1.6 lux of
# uniform ambient without an environment map), Neutral tone mapping and a 0.5 m grey checker on the framework ground plane.
DEFAULT_STAGE = Path(__file__).with_name('stage') / '../../../world/render/stage/default.json'


def batched_camera(execution, *args, **kwargs):
    """One pinhole view per world of a batched execution (newton_warp.batched.BatchedCamera, the multi-world
    camera of RL camera observations); arguments as BatchedCamera's."""
    from ars.world.render.newton_warp.batched import BatchedCamera
    return BatchedCamera(execution, *args, **kwargs)


def segment_renderer(execution, scene=None):
    """A ``newton_warp`` renderer of ``scene`` (default: the execution's render scene) for segment / depth passes
    (default-stage mask, physics view, silhouettes); stains are not drawn."""
    return newton_create(execution, None, scene, stains=False)


def appearance(execution=None, environ=os.environ):
    """The appearance profile every renderer of ``execution``'s scene draws with (``compose_appearance``): the
    default stage (``DEFAULT_STAGE``), the scene's ``lighting`` and look files (SceneConfig.lighting / .looks), and
    the profile ``ARS_RENDER_APPEARANCE`` selects, if any (its materials first; lighting fields it sets win)."""
    from ars.base.contracts.render.appearance import LIGHTING_FIELDS, compose_appearance
    from ars.base.contracts.render.look import scene_rules
    from ars.base.contracts.validate import read_json
    path = environ.get(APPEARANCE_ENV)
    profile = load_appearance(path) if path else None
    given = [k for k in LIGHTING_FIELDS if k in read_json(path)] if path else []
    config = getattr(execution, 'config', None)
    looks = getattr(config, 'looks', None)
    rules = scene_rules(looks, [s.label for s in render_scene(execution).visual_shapes()]) if looks else ()
    composed = compose_appearance(load_appearance(DEFAULT_STAGE), lighting=getattr(config, 'lighting', None), looks=rules,
                                  profile=profile, profile_lighting=given)
    if getattr(config, 'surface_materials', ()):
        composed['materials'] = [*surface_material_rules(execution, composed), *composed['materials']]
    return composed


def _relief_projection(shape, mesh):
    """The planar projection (shape frame) spanning the shape's two longest extents."""
    import numpy as np
    if shape.type in ('MESH', 'CONVEX_MESH') and mesh is not None:
        extent = np.ptp(np.asarray(mesh.vertices, dtype=float) * np.asarray(shape.scale), axis=0)
    elif shape.type == 'BOX':
        extent = np.asarray(shape.scale, dtype=float)
    elif shape.type in ('CAPSULE', 'CYLINDER'):
        extent = np.array([shape.scale[0], shape.scale[0], shape.scale[1] + shape.scale[0]])
    else:
        extent = np.ones(3)
    a, b = sorted(np.argsort(-extent, kind='stable')[:2])
    return 'planar_' + 'xyz'[a] + 'xyz'[b]


def surface_material_rules(execution, profile):
    """One material rule per shown shape a scene surface material (base.contracts.scene.surface_materials) covers:
    the rule the shape had in ``profile`` with the material's roughness, metallic, declared colour and relief normal
    map on top. The relief is left out where the shape keeps textures of its own (one mapping per material)."""
    import re
    from ars.base.contracts.render.appearance import TEXTURE_SLOTS, material_for
    from ars.base.contracts.scene.surface_materials import look_fields, material_of, resolve_surface_materials
    rows = resolve_surface_materials(execution.config.surface_materials)
    scene = render_scene(execution)
    out = []
    for shape in scene.visual_shapes():
        material = material_of(rows, shape.label)
        if material is None:
            continue
        mesh = scene.meshes.get(shape.index)
        base = {k: v for k, v in (material_for(profile, shape.label) or {}).items() if k != 'shapes'}
        fields = look_fields(material, _relief_projection(shape, mesh))
        if base.keys() & TEXTURE_SLOTS.keys() or getattr(mesh, 'texture', None) is not None:
            fields.pop('normal_texture', None)
            fields.pop('normal_scale', None)
        out.append({**base, **fields, 'shapes': re.sub(r'([*?[])', r'[]', shape.label)})
    return out


def stage_shapes(scene, profile):
    """Indices of the shown shapes whose material comes from the default stage's rules (its floor) in ``profile``
    (``appearance``). Image content measures (``base.contracts.render.image_content.stats``) leave their texture out."""
    stage = load_appearance(DEFAULT_STAGE)['materials']
    first = len(profile['materials']) - len(stage)

    def from_stage(label):
        from fnmatch import fnmatchcase
        hit = next((i for i, rule in enumerate(profile['materials']) if fnmatchcase(label, rule['shapes'])), None)
        return hit is not None and hit >= first
    return frozenset(s.index for s in scene.visual_shapes() if from_stage(s.label))


def _geometry_issue(execution):
    counts = Counter(s.type for s in render_scene(execution).visual_shapes() if s.type not in DISPLAY_TYPES)
    if counts:
        return 'GEOMETRY_UNSUPPORTED: ' + ', '.join(f'{kind} ({count} shapes)' for kind, count in sorted(counts.items()))
    return None


def _newton_availability(execution):
    issue = single_surface_world(execution)
    if issue:
        return issue
    if render_scene(execution).surface_fluid_meshes:
        return 'SURFACE_FLUID_MESHES_UNSUPPORTED'
    clear = clear_surfaces(execution)
    return f"CLEAR_SURFACES_UNSUPPORTED: newton_warp has no transparency for {', '.join(clear)}" if clear else None


def _nyx_availability(execution, environ):
    if importlib.util.find_spec('gs_nyx') is None or importlib.util.find_spec('torch') is None:
        return 'NYX_UNAVAILABLE'
    try:
        appearance(execution, environ)
    except (OSError, ValueError):
        return 'APPEARANCE_INVALID'
    reason = single_surface_world(execution)
    if reason is not None:
        return reason
    if not execution.model.device.is_cuda:
        return 'CUDA_REQUIRED'
    return _geometry_issue(execution)


def nyx_warm():
    # torch alone takes 4-6 s to import (sometimes ~20 s); doing it at worker start keeps it off the first switch.
    import torch  # noqa: F401
    from gs_nyx import nyx_py_renderer, nyx_py_sdk  # noqa: F401
    from gs_nyx.nyx_external_memory import NyxExternalMemoryImporter  # noqa: F401


def _nyx(id, mode, spp, denoise, aa, method, samples, environ):
    # Samples per pixel and denoising come from each view (defaults below); changing them rebuilds the Nyx scene.
    def create(execution, workdir):
        from ars.world.render.nyx.renderer import NyxStreamRenderer
        return NyxStreamRenderer(execution, workdir, id=id, mode=mode, anti_aliasing=aa, appearance=appearance(execution, environ))
    return RendererSpec(id, lambda execution: _nyx_availability(execution, environ), create,
                        Capabilities(max_views_per_call=0, device_output='torch', live_textures=LIVE_TEXTURES),
                        (RendererOption('spp', 'int', spp, 1, 256), RendererOption('denoise', 'bool', denoise),
                         RendererOption('transmission', 'bool', True)), warm=nyx_warm,
                        anti_aliasing=dict(method=method, effective_samples=samples, default_on=True), ray_traced=ray_traced(id))


LIVE_TEXTURES = frozenset({'stains', 'fluid_meshes', 'surface_textures'})


def live_textures(execution):
    """The kinds (LIVE_TEXTURES) of surface textures that change while this scene runs, from what its effects publish."""
    from ars.base.contracts.physics.effects import render_channel
    kinds = {kind for kind in ('stains', 'fluid_meshes') if render_channel(execution, kind) is not None}
    if any(isinstance(drawn := e.render(), dict) and drawn.get('surface_textures') for e in getattr(execution, 'effects', ())):
        kinds.add('surface_textures')
    return kinds


def texture_issue(spec, execution):
    """Why ``spec`` shows this scene's changing textures still (Capabilities.live_textures), or None."""
    kinds = live_textures(execution)
    lost = kinds and kinds - spec.capabilities.live_textures
    return f'{spec.id} does not draw changing {", ".join(sorted(lost))}' if lost else None


def _ovrtx_scene_issue(execution):
    """Scene features OVRTX 0.6 cannot draw as they change: stains and polish (no texture updates after creation):
    OVRTX is unavailable for such a scene, so ``choose`` (renderer auto) and the OVRTX final-video profiles use Nyx.
    State-dependent looks (behaviour look) are drawn (ovrtx.renderer._Session.set_look)."""
    from ars.base.contracts.physics.effects import render_channel
    if render_channel(execution, 'stains') is not None:
        return 'STAINS_UNSUPPORTED: OVRTX draws no stain updates'
    if render_channel(execution, 'fluid_meshes') is not None:
        return 'SURFACE_FLUID_UNSUPPORTED: OVRTX draws no live surface-fluid texture updates'
    return None


def _ovrtx_availability(execution):
    ovrtx_backend = _ovrtx_backend()
    if ovrtx_backend.missing_modules():
        return 'OVRTX_UNAVAILABLE'
    try:
        appearance(execution)
    except (OSError, ValueError):
        return 'APPEARANCE_INVALID'
    # Particles and deformables are drawn as in Nyx (render.deformables), so the same scenes qualify.
    reason = single_surface_world(execution) or _ovrtx_scene_issue(execution)
    if reason is not None:
        return reason
    device = execution.model.device
    if not device.is_cuda:
        return 'CUDA_REQUIRED'
    return ovrtx_backend.vram_issue(device) or _geometry_issue(execution)


def _ovrtx(id, mode, spp, max_spp):
    # mode 'realtime': RTX Real-Time path tracing, DLSS denoised; 'pathtracing': the RTX path tracer, OptiX denoised.
    def create(execution, workdir):
        from ars.world.render.contract import RendererStartError
        try:
            from ars.world.render.ovrtx.renderer import OvrtxStreamRenderer
        except Exception as error:  # noqa: BLE001 - a broken install: `auto` falls back to Nyx (contract)
            raise RendererStartError(f'OVRTX_START_FAILED: {type(error).__name__}: {error}') from error
        return OvrtxStreamRenderer(execution, workdir, id=id, mode=mode, appearance=appearance(execution))
    return RendererSpec(id, _ovrtx_availability, create,
                        Capabilities(outputs=frozenset({'color', 'depth_z', 'hdr'}), max_views_per_call=0,
                                     deterministic=False),
                        (RendererOption('spp', 'int', spp, 1, max_spp), RendererOption('denoise', 'bool', True),
                         RendererOption('passes', 'int', 1, 1, 16),
                         # Nyx's implicit uniform sky without an environment map, emulated by a plain dome; off = only
                         # the key light and the profile's lights.
                         RendererOption('sky_dome', 'bool', True)), loads_alone=True,
                        anti_aliasing=dict(method='dlss' if mode == 'realtime' else 'path-sampling',
                                           effective_samples=None if mode == 'realtime' else spp, default_on=True),
                        ray_traced=ray_traced(id))


# Registered wherever OVRTX is installed (ARS_RENDER_OVRTX=0 turns it off, =1 lists it even when not importable): OVRTX
# is not an ARS dependency (a per-host sidecar). Any principal point is drawn exactly; RTX pixels are square (fy != fx
# is drawn as fy = fx and noted, not rejected).
OVRTX = (_ovrtx('ovrtx_fast', 'realtime', 1, 16), _ovrtx('ovrtx_reference', 'pathtracing', 64, 1024))


def renderers(environ=os.environ):
    """The registry for a worker environment: the default renderers, plus ``ovrtx_fast`` and ``ovrtx_reference`` where
    OVRTX is installed (``ovrtx.registered``)."""
    specs = (RendererSpec('newton_warp', _newton_availability, newton_create,
                          Capabilities(outputs=frozenset({'color', 'depth_z'}), rays=True, device_output='warp',
                                       live_textures=frozenset({'stains', 'surface_textures'})),
                          options=(RendererOption('supersample_2x', 'bool', False),),
                          anti_aliasing=dict(method='supersample', effective_samples=4, default_on=False)),
             _nyx('nyx_fast', 'FastPathTracer', 16, True, 'MSAA_2X', 'msaa', 2, environ),  # denoised: 16 SPP alone is visibly noisy
             _nyx('nyx_reference', 'RefPathTracer', 64, True, 'Off', 'path-sampling', 64, environ))
    ovrtx_backend = _ovrtx_backend()
    if ovrtx_backend.registered(environ):
        specs += OVRTX
    return {spec.id: spec for spec in specs}


RENDERERS = renderers()


# ---- the default renderer: one choice rule ------------------------------------------------------------------------
# `renderer: auto` (DEFAULT) everywhere a renderer has a default (agent render tool, `ars video`, `ars render-final`,
# the seal's final video) means: OVRTX where the host has it and the scene allows it, else Nyx, with one note why.
# `renderer: check` (CHECK) is the same rule for lighting and look checks. PURPOSES maps each to its Choice field.
DEFAULT = 'auto'
CHECK = 'check'
# What a person may name for the designated cameras: `auto` and every known renderer, installed here or not.
CAMERA_RENDERERS = tuple(dict.fromkeys((DEFAULT, *RENDERERS, *(spec.id for spec in OVRTX))))
PURPOSES = {DEFAULT: 'still', CHECK: 'check'}
# Per host or run: auto (default) | ovrtx (OVRTX wherever installed, also below ARS_OVRTX_MIN_VRAM_GB) | nyx
PREFERENCE_ENV = 'ARS_RENDERER_PREFERENCE'
PREFERENCES = ('auto', 'ovrtx', 'nyx')
SMALL_VRAM_GB = 12  # below this (and >= ARS_OVRTX_MIN_VRAM_GB) the final video uses the small OVRTX profile
REFERENCE_DRIVER = (581, 42)  # OVRTX 0.6 wheel minimum: older drivers lose the OptiX denoiser (ovrtx_reference grainy)
NYX = dict(still='nyx_fast', check='nyx_reference', final='nyx')


@dataclass(frozen=True)
class Choice:
    """The host's default renderers: ``still`` (agent stills and videos), ``check`` (lighting/look checks), ``final``
    (the final-video profile, scene_tools.final_video.PROFILES) and ``note`` (why, '' when OVRTX applies fully)."""
    still: str
    check: str
    final: str
    note: str = ''

    def line(self):
        """The one resident prompt line (sessions `{{renderer}}`): what `renderer: auto` and `renderer: check` draw
        here (renderer limits and scene fallbacks are stated once, in capability 6.4)."""
        text = f'`auto` = `{self.still}` (stills and videos), `check` = `{self.check}` (lighting and look checks)'
        return text + (f'; {self.note}' if self.note else '') + '; the render summary `renderer_choice` names the one used.'


def ovrtx_cache_root(environ=os.environ):
    """The host-wide OVRTX shader cache root (ovrtx.shared_cache_root: ARS_OVRTX_CACHE_ROOT, else beside the kernel
    cache or in the artifact root), or None."""
    return _ovrtx_backend().shared_cache_root(environ)


def ovrtx_cache_slot(ordinal=0, number=None):
    """This process's OVRTX shader cache slot (ovrtx.cache.Slot, held until exit; ``number``: wait for that slot):
    ``ars dev prewarm --ovrtx`` takes slot-0 before its passes and fills further slots from it (``Slot.fill``)."""
    return _ovrtx_backend().process_cache(ordinal, number=number)


def preference(environ=os.environ):
    value = (environ.get(PREFERENCE_ENV) or 'auto').strip().lower()
    if value not in PREFERENCES:
        raise ValueError(f'{PREFERENCE_ENV}={value!r}; one of {PREFERENCES}')
    return value


def host_choice(environ=os.environ, *, ordinal=0, vram=None, driver=None, installed=None):
    """The renderer choice of this host (before any scene): the preference (PREFERENCE_ENV), OVRTX switched off or
    installed, VRAM against ARS_OVRTX_MIN_VRAM_GB and SMALL_VRAM_GB, and the driver against REFERENCE_DRIVER. ``vram``
    (bytes), ``driver`` (version string) and ``installed`` default to this host's (nvidia-smi, importable modules)."""
    backend = _ovrtx_backend()
    wanted = preference(environ)
    if wanted == 'nyx':
        return Choice(**NYX, note=f'{PREFERENCE_ENV}=nyx')
    # ARS_RENDERER_PREFERENCE=ovrtx waives the VRAM minimum (ovrtx.min_vram_gb reads it too, for the availability).
    if backend.switched_off(environ):
        return Choice(**NYX, note=f'OVRTX off ({backend.SWITCH_ENV}=0)')
    missing = backend.missing_modules() if installed is None else ([] if installed else ['ovrtx'])
    if missing:
        return Choice(**NYX, note=f'OVRTX not installed on this host (missing {", ".join(missing)})')
    if vram is None and driver is None:
        vram, driver = backend.gpu_facts(ordinal)
    minimum = backend.min_vram_gb(environ)
    if vram is not None and vram < minimum * 10**9:
        return Choice(**NYX, note=f'GPU has {vram / 1e9:.1f} GB VRAM, OVRTX needs {minimum:g} GB')
    version = backend.driver_tuple(driver)
    old = version is not None and version < REFERENCE_DRIVER
    small = vram is not None and vram < SMALL_VRAM_GB * 10**9
    notes = [f'driver {driver} < {".".join(map(str, REFERENCE_DRIVER))}: no OptiX denoiser'] if old else []
    if small:
        notes.append(f'{vram / 1e9:.1f} GB VRAM: small final video')
    return Choice(still='ovrtx_fast', check='ovrtx_fast' if old else 'ovrtx_reference',
                  final='ovrtx_small' if old or small else 'ovrtx', note='; '.join(notes))


def choose(execution, purpose='still', environ=os.environ, registry=None, device='cuda:0'):
    """(renderer id, note) that ``renderer: auto`` ('still') or ``renderer: check`` ('check'; PURPOSES) draws
    ``execution``'s scene with: host_choice's ``purpose`` renderer of GPU ``device`` when it can draw this scene (the
    spec's availability: scene features, CUDA, VRAM; and its live_textures capability), else the Nyx one (the note names the reason). Raises ValueError
    with the reason code when neither can. A chosen renderer that then fails to start falls back to Nyx in the
    recording renderer (contract.RendererStartError). On a CPU device 'still' is newton_warp, the one renderer that draws
    there; 'check' judges light and stays ray traced."""
    registry = renderers(environ) if registry is None else registry
    text = str(device)
    if purpose == 'still' and text == 'cpu':
        return 'newton_warp', 'CUDA_REQUIRED: OVRTX and Nyx draw on a CUDA device only'
    host = host_choice(environ, ordinal=int(text.split(':')[1]) if text.startswith('cuda:') and ':' in text else 0)
    wanted, notes = getattr(host, purpose), [host.note] if host.note else []
    if wanted.startswith('ovrtx_'):
        reason = 'OVRTX_UNAVAILABLE' if wanted not in registry else (
            registry[wanted].availability(execution) or texture_issue(registry[wanted], execution))
        if reason is None:
            return wanted, '; '.join(notes)
        notes = [f'{wanted} cannot draw this scene ({reason})']
        wanted = NYX[purpose]
    reason = registry[wanted].availability(execution)
    if reason is not None:
        raise ValueError(f'{reason}: renderer {wanted} (default choice; {"; ".join(notes) or "Nyx"}) cannot draw this scene')
    return wanted, '; '.join(notes)


def candidates(execution, renderer_id, device='cuda:0'):
    """(renderer ids to try in order, why the first is not the requested one or ''): `renderer_id` ('auto':
    ``choose``, newton_warp where neither OVRTX nor Nyx runs), then the others: those that draw the scene's
    changing textures first, then those with the same kind of light transport."""
    first, note = renderer_id, ''
    if renderer_id == DEFAULT:
        try:
            first, note = choose(execution, registry=RENDERERS, device=device)
        except ValueError as error:
            first, note = 'newton_warp', str(error)
    elif renderer_id not in RENDERERS:
        note = f'{renderer_id} is not installed on this host'
    traced = first not in RENDERERS or RENDERERS[first].ray_traced
    rest = sorted((k for k in RENDERERS if k != first),
                  key=lambda k: (texture_issue(RENDERERS[k], execution) is not None, RENDERERS[k].ray_traced != traced))
    return [*([first] if first in RENDERERS else ()), *rest], note
