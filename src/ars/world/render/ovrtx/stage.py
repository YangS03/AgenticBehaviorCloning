"""USD stage for the experimental OVRTX renderer, authored with usd-core (``pxr``) from plain data.

Nothing here imports OVRTX or Newton: :func:`author` takes shape-frame triangle meshes, effective
materials (``looks.effective``), lights and cameras and returns an in-memory ``Usd.Stage`` laid
out the way RTX resolves render products (Kit convention, as Newton's ``ViewerRTX``)::

    /World/Shapes/shape_<i>     Mesh, posed at run time through ``omni:xform``
    /World/Shapes/surface_<k>   Mesh in world coordinates whose ``points`` are written every frame (deformables:
                                soft bodies, cloth, libuipc cloth; ``render.deformables``)
    /World/Shapes/particles_<k> Points (RTX spheres of the particle diameter) of one particle set whose ``points``
                                are written every frame (PBF water, granular, MPM)
    /World/Looks/m_<k>          Material (UsdPreviewSurface, or MDL / MaterialX for transmission)
    /World/Lights/...           UsdLux lights in contract units times ``looks.CALIBRATION``
    /World/Cameras/camera_<j>   Camera with the exact film back of its intrinsics
    /Render/OmniverseKit/HydraTextures/product_<j>   RenderProduct per camera
    /Render/Vars/<var>          RenderVar shared by the products
    /Render/OmniverseGlobalRenderSettings

The stage is Z-up in metres; every parent of a posed prim is an identity transform, so the world
matrices written at run time are also the prims' local matrices.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from ars.base.contracts import world_frame
from ars.base.contracts.render.appearance import area_light_mesh, quaternion_matrix
from ars.world.render.ovrtx.film import film_back
from ars.world.render.ovrtx.looks import CALIBRATION, LM_PER_W, TEXTURE_SLOTS
from ars.world.render.poses import usd_camera_matrix
from ars.world.render.ovrtx import overlay

overlay()  # usd-core (pxr) is the OVRTX sidecar's: it joins sys.path where OVRTX stages are authored, never at registry import

SHAPES, LOOKS, LIGHTS, CAMERAS = '/World/Shapes', '/World/Looks', '/World/Lights', '/World/Cameras'
PRODUCTS, VARS = '/Render/OmniverseKit/HydraTextures', '/Render/Vars'
SETTINGS = '/Render/OmniverseGlobalRenderSettings'
COLOR_VAR, DEPTH_VAR, LDR_VAR = 'HdrColor', 'DistanceToImagePlaneSD', 'LdrColor'
GLASS_ROUTES = ('preview', 'omniglass', 'openpbr')
DEFAULT_GLASS = 'openpbr'
DYNAMIC_EXTENT = 1000.  # metres: half extent of a mesh or point set whose points move every frame
_POINT_RADIUS = .01  # metres: spot and point lights are small spheres with physical (nit) intensity
# Extra bounce budget for specular / transmissive paths in both modes (RTX defaults: real-time 3 + 0, path tracer
# 4 + 2). Seeing through a hollow glass takes four interfaces before the first diffuse hit, so with the real-time
# default a tumbler's walls and base render black; 4 and 8 look the same on the demo glassware, 8 leaves room for
# glass seen through glass. Only specular and transmissive paths spend it.
GLASS_BOUNCES = 8
# A transmissive mesh whose vertex normals lean further than this from their faces (90th percentile over face
# corners) was smoothed across hard edges -- typically an OBJ without `vn`, whose loader averages normals around
# every shared vertex. Refraction follows the shading normal, so such glass draws as a dark or chrome solid.
GLASS_NORMAL_LEAN_DEG = 20.
# RTX DomeLight lat-long, measured with a synthetic map: the pole is on the dome's local +Z (not +Y as
# the UsdLux spec reads; the stage upAxis does not change it), u decreases counter-clockwise about it and local +X is
# seen at u = 0.
RTX_LATLONG_U_OF_PLUS_X = 0.
_PRODUCT_SCHEMAS = (
    'OmniRtxSettingsCommonAdvancedAPI_1', 'OmniRtxSettingsRtAdvancedAPI_1', 'OmniRtxSettingsPtAdvancedAPI_1',
    'OmniRtxPostColorGradingAPI_1', 'OmniRtxPostChromaticAberrationAPI_1', 'OmniRtxPostBloomPhysicalAPI_1',
    'OmniRtxPostMatteObjectAPI_1', 'OmniRtxPostCompositingAPI_1', 'OmniRtxPostDofAPI_1', 'OmniRtxPostMotionBlurAPI_1',
    'OmniRtxPostTvNoiseAPI_1', 'OmniRtxPostTonemapIrayReinhardAPI_1', 'OmniRtxPostDebugSettingsAPI_1',
    'OmniRtxDebugSettingsAPI_1')
_SETTINGS_SCHEMAS = ('OmniRtxSettingsGlobalRtAdvancedAPI_1', 'OmniRtxSettingsGlobalPtAdvancedAPI_1')


@dataclass(frozen=True)
class MeshPrim:
    name: str
    points: np.ndarray          # [N, 3] shape frame, scale baked in
    indices: np.ndarray         # [M, 3]
    material: int               # index into the materials list
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None  # [N, 2], OBJ/USD convention (v up)
    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))  # initial row-vector world matrix
    dynamic: bool = False       # points rewritten every frame: authored with an unbounded extent
    smooth: bool = True


@dataclass(frozen=True)
class PointsPrim:
    """A particle set drawn as spheres of diameter ``width`` (``UsdGeom.Points``) in world coordinates; the points are
    written at run time (authored at ``parked``, not drawn, until the first write)."""
    name: str
    count: int
    width: float                # metres, the particle diameter
    material: int               # index into the materials list
    parked: tuple = (float('nan'),) * 3  # deformables.PARKED


@dataclass(frozen=True)
class CameraPrim:
    width: int
    height: int
    intrinsics: dict
    world_from_optical: object
    near: float = .01
    far: float = 1000.
    ldr: bool = False           # also publish RTX's own LdrColor (comparison only)


MODES = ('realtime', 'pathtracing')


def rtx_settings(*, spp, denoise, mode='realtime', fractional_opacity=False):
    """``omni:rtx:*`` product settings (name, Sdf type name, value): Newton ViewerRTX's, minus its ambient light.

    ``mode`` picks how ``spp`` and ``denoise`` apply (measured on OVRTX 0.6; each mode ignores the
    other's sample settings):

    * ``realtime`` -- RTX Real-Time path tracing: ``spp`` samples per frame (``rtpt:spp``);
      ``denoise`` is DLSS (Ray Reconstruction, which also anti-aliases and accumulates over
      frames); without it the raw samples are shown.
    * ``pathtracing`` -- the RTX path tracer: ``spp`` samples in one step (``pt:samplesPerPixel``
      = ``pt:samplesPerIteration``), OptiX denoised when ``denoise``. A converged product is not
      re-rendered until the scene or camera changes.
    """
    if mode not in MODES:
        raise ValueError(f'unknown OVRTX mode {mode!r} (expected one of {MODES})')
    if mode == 'realtime':
        sampling = [('omni:rtx:rendermode', 'Token', 'RealTimePathTracing'),
                    ('omni:rtx:rtpt:spp', 'Int', int(spp)),
                    ('omni:rtx:post:aa:op', 'Token', 'dlss' if denoise else 'none')]
    else:
        sampling = [('omni:rtx:rendermode', 'Token', 'PathTracing'),
                    ('omni:rtx:pt:samplesPerPixel', 'UInt', int(spp)),
                    ('omni:rtx:pt:samplesPerIteration', 'Int', int(spp)),
                    ('omni:rtx:pt:denoising:enabled', 'Bool', bool(denoise))]
    rows = sampling + [
        ('omni:rtx:ambientOcclusion:denoiserMode', 'Token', 'none'),
        ('omni:rtx:background:source:texture:textureMode', 'Token', 'repeatMirrored'),
        ('omni:rtx:background:source:type', 'Token', 'domeLight'),
        ('omni:rtx:directLighting:sampledLighting:denoisingTechnique', 'Token', 'None'),
        ('omni:rtx:dlss:frameGeneration', 'Bool', False),
        ('omni:rtx:indirectDiffuse:denoiser:enabled', 'Bool', False),
        ('omni:rtx:post:aa:limitedOps', 'Bool', False),
        ('omni:rtx:post:registeredCompositing:invertColorCorrection', 'Bool', True),
        ('omni:rtx:post:registeredCompositing:invertToneMap', 'Bool', True),
        ('omni:rtx:pt:maxSamplesPerLaunch', 'Int', 2073600),
        ('omni:rtx:pt:mgpu:maxPixelsPerRegionExponent', 'Int', 12),
        ('omni:rtx:reflections:denoiser:enabled', 'Bool', False),
        # No constant ambient term; Nyx's implicit sky without an environment map is a dome (see _lights).
        ('omni:rtx:rt:ambientLight:color', 'Color3f', (0., 0., 0.)),
        ('omni:rtx:rt:demoire', 'Bool', False),
        ('omni:rtx:rt:lightcache:spatialCache:dontResolveConflicts', 'Bool', True),
        ('omni:rtx:rt:sss:samples', 'Int', 1),
        ('omni:rtx:rtpt:maxVolumeBounces', 'Int', 15),
        ('omni:rtx:rtpt:extraSpecularAndTransmissiveBounces', 'UInt', GLASS_BOUNCES),
        ('omni:rtx:pt:limits:extraSpecularAndTransmissiveBounces', 'UInt', GLASS_BOUNCES),
        ('omni:rtx:rtpt:modulatingRoughnessThreshold', 'Float', .08),
        ('omni:rtx:scene:hydra:mdlMaterialWarmup', 'Bool', True),
        ('omni:rtx:viewTile:limit', 'UInt', 4294967295),
        ('omni:rtx:quality', 'Int', 0),           # no convergence loop: one step is one frame
        ('omni:rtx:waitForEvents', 'TokenArray', [])]
    if fractional_opacity:
        rows.append(('omni:rtx:rt:fractionalOpacity', 'Bool', True))
    return rows


def gltf_uv_transform(transform):
    """UsdTransform2d (scale, rotation degrees, translation) equal to a glTF KHR_texture_transform on v-up UVs.

    glTF applies offset + R(rotation) (scale * uv) with v down; conjugating by the v flip keeps the
    scale, turns R into a counter-clockwise rotation by the same angle in v-up UV space and moves
    the offset to (s * sy + ox, 1 - c * sy - oy)."""
    (ox, oy), (sx, sy) = transform.get('offset', (0., 0.)), transform.get('scale', (1., 1.))
    degrees = float(transform.get('rotation_deg', 0.))
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return (float(sx), float(sy)), degrees, (s * sy + ox, 1. - c * sy - oy)


def route(material, glass=DEFAULT_GLASS):
    """Which shading model draws ``material``: 'preview', or the glass route for transmissive materials.

    Textured opaque materials stay on UsdPreviewSurface (which connects texture slots); untextured clearcoat/sheen
    and any transmissive material use ``glass`` ('openpbr' by default for real refractive glass)."""
    if glass not in GLASS_ROUTES:
        raise ValueError(f'glass route must be one of {GLASS_ROUTES}')
    if float(material.get('transmission', 0.)) > 0:
        return glass
    if (glass == 'openpbr' and not any(slot in material for slot in TEXTURE_SLOTS)
            and (float(material.get('clearcoat', 0.) or 0.) > 0 or any(material.get('sheen_color') or ()))):
        return 'openpbr'
    return 'preview'


def _set(prim, name, type_name, value, custom=True):
    from pxr import Sdf
    prim.CreateAttribute(name, getattr(Sdf.ValueTypeNames, type_name), custom=custom).Set(value)


def _scopes(stage, path):
    from pxr import UsdGeom
    parts = path.strip('/').split('/')
    for i in range(1, len(parts)):
        sub = '/' + '/'.join(parts[:i])
        if not stage.GetPrimAtPath(sub):
            UsdGeom.Xform.Define(stage, sub) if sub.startswith('/World') else stage.DefinePrim(sub, 'Scope')


def _matrix(m):
    from pxr import Gf
    return Gf.Matrix4d(*np.asarray(m, dtype=np.float64).reshape(-1).tolist())


def _transform(prim, matrix):
    from pxr import UsdGeom
    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    xformable.AddTransformOp().Set(_matrix(matrix))


def _aim(direction, position=(0., 0., 0.)):
    """Row-vector matrix whose local -Z points along ``direction`` (UsdLux lights emit along -Z)."""
    z = -np.asarray(direction, dtype=np.float64)
    z /= np.linalg.norm(z)
    hint = np.array([0., 0., 1.]) if abs(z[2]) < .9 else np.array([1., 0., 0.])
    x = np.cross(hint, z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = x, np.cross(z, x), z, position
    return m


class _Material:
    """One Material prim; ``notes`` collects fields this route does not draw as specified."""

    def __init__(self, stage, path, material, glass, notes):
        from pxr import UsdShade
        self.stage, self.path, self.m, self.notes = stage, path, material, notes
        self.material = UsdShade.Material.Define(stage, path)
        self.st = None
        kind = route(material, glass)
        {'preview': self._preview, 'omniglass': self._omniglass, 'openpbr': self._openpbr}[kind]()

    def _note(self, key, reason):
        self.notes.setdefault(key, reason)

    def _reader(self):
        from pxr import Sdf, UsdShade
        if self.st is not None:
            return self.st
        reader = UsdShade.Shader.Define(self.stage, f'{self.path}/st')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        self.st = reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        # All texture slots of one material share one projection (contract), so one transform applies.
        transform = next((self.m[slot].get('transform') for slot in ('base_color_texture', 'orm_texture', 'normal_texture',
                                                                     'emission_texture', 'occlusion_texture')
                          if slot in self.m and self.m[slot].get('projection', 'mesh') == 'mesh'), None)
        if transform:
            scale, rotation, translation = gltf_uv_transform(transform)
            node = UsdShade.Shader.Define(self.stage, f'{self.path}/st_transform')
            node.CreateIdAttr('UsdTransform2d')
            node.CreateInput('in', Sdf.ValueTypeNames.Float2).ConnectToSource(self.st)
            node.CreateInput('scale', Sdf.ValueTypeNames.Float2).Set(scale)
            node.CreateInput('rotation', Sdf.ValueTypeNames.Float).Set(rotation)
            node.CreateInput('translation', Sdf.ValueTypeNames.Float2).Set(translation)
            self.st = node.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        return self.st

    def _texture(self, name, slot, colour_space, scale=(1., 1., 1., 1.), bias=(0., 0., 0., 0.)):
        from pxr import Sdf, UsdShade
        texture = UsdShade.Shader.Define(self.stage, f'{self.path}/{name}')
        texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(self.m[slot]['path']).replace('\\', '/'))
        texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(self._reader())
        texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB' if colour_space == 'srgb' else 'raw')
        for wrap in ('wrapS', 'wrapT'):
            texture.CreateInput(wrap, Sdf.ValueTypeNames.Token).Set('repeat')
        texture.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(tuple(float(v) for v in scale))
        texture.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(tuple(float(v) for v in bias))
        return texture

    def _emission(self):
        strength = float(self.m.get('emission_strength', 0.)) * LM_PER_W * CALIBRATION['emissive_per_nit']
        return tuple(float(c) * strength for c in self.m.get('emission_color', (0., 0., 0.)))

    def _preview(self):
        from pxr import Sdf, UsdShade
        m, T = self.m, Sdf.ValueTypeNames
        surface = UsdShade.Shader.Define(self.stage, f'{self.path}/surface')
        surface.CreateIdAttr('UsdPreviewSurface')
        inp = surface.CreateInput
        base, alpha, mode = tuple(map(float, m['base_color'])), float(m.get('alpha', 1.)), m.get('alpha_mode', 'opaque')
        if 'base_color_texture' in m:
            tex = self._texture('base_color', 'base_color_texture', 'srgb', scale=base + (alpha,))
            inp('diffuseColor', T.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
            if mode != 'opaque':
                inp('opacity', T.Float).ConnectToSource(tex.ConnectableAPI(), 'a')
        else:
            inp('diffuseColor', T.Color3f).Set(base)
            if mode != 'opaque':
                inp('opacity', T.Float).Set(alpha)
        if mode == 'mask':
            inp('opacityThreshold', T.Float).Set(float(m.get('alpha_cutoff', .5)))
        if 'orm_texture' in m:
            tex = self._texture('orm', 'orm_texture', 'linear', scale=(1., float(m['roughness']), float(m['metallic']), 1.))
            inp('roughness', T.Float).ConnectToSource(tex.ConnectableAPI(), 'g')
            inp('metallic', T.Float).ConnectToSource(tex.ConnectableAPI(), 'b')
        else:
            inp('roughness', T.Float).Set(float(m['roughness']))
            inp('metallic', T.Float).Set(float(m['metallic']))
        if 'normal_texture' in m:
            n = float(m.get('normal_scale', 1.))
            tex = self._texture('normal', 'normal_texture', 'linear', scale=(2. * n, 2. * n, 2., 1.), bias=(-n, -n, -1., 0.))
            inp('normal', T.Normal3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
        emission = self._emission()
        if 'emission_texture' in m:
            tex = self._texture('emission', 'emission_texture', 'srgb', scale=emission + (1.,))
            inp('emissiveColor', T.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
        elif any(emission):
            inp('emissiveColor', T.Color3f).Set(emission)
        if 'occlusion_texture' in m or float(m.get('occlusion_strength', 1.)) != 1.:
            self._note('occlusion_texture', 'ambient occlusion maps are not used by the path tracer')
        transmission = float(m.get('transmission', 0.))
        if transmission > 0:
            # UsdPreviewSurface has no transmission lobe: fractional opacity plus IOR refracts in RTX.
            inp('opacity', T.Float).Set((1. - transmission) * (alpha if mode != 'opaque' else 1.))
            inp('ior', T.Float).Set(float(m.get('ior', 1.5)))
            self._note('transmission', 'preview route: transmission drawn as fractional opacity with IOR')
        if float(m.get('clearcoat', 0.) or 0.) > 0:
            inp('clearcoat', T.Float).Set(float(m['clearcoat']))
            inp('clearcoatRoughness', T.Float).Set(float(m.get('clearcoat_roughness', 0.) or 0.))
        for key in ('sheen_color', 'sheen_roughness', 'specular', 'specular_color', 'anisotropy', 'thickness',
                    'attenuation_color', 'attenuation_distance'):
            if m.get(key) not in (None, 0., (0., 0., 0.)):
                self._note(key, 'not modelled by UsdPreviewSurface')
        self.material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')

    def _mdl(self, file, name):
        from pxr import Sdf, UsdShade
        shader = UsdShade.Shader.Define(self.stage, f'{self.path}/{name}')
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(file), 'mdl')
        shader.SetSourceAssetSubIdentifier(name, 'mdl')
        self.material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
        return shader

    def _omniglass(self):
        from pxr import Sdf
        m, T = self.m, Sdf.ValueTypeNames
        shader = self._mdl('OmniGlass.mdl', 'OmniGlass')
        inp = shader.CreateInput
        colour = m.get('attenuation_color') or m['base_color']
        inp('glass_color', T.Color3f).Set(tuple(map(float, colour)))
        inp('glass_ior', T.Float).Set(float(m.get('ior', 1.5)))
        inp('frosting_roughness', T.Float).Set(float(m['roughness']))
        thickness = float(m.get('thickness', 0.) or 0.)
        inp('thin_walled', T.Bool).Set(thickness == 0.)
        if m.get('attenuation_distance'):
            inp('depth', T.Float).Set(float(m['attenuation_distance']))
        for slot in ('base_color_texture', 'orm_texture', 'normal_texture', 'emission_texture'):
            if slot in m:
                self._note(slot, 'OmniGlass route: textures are not connected')
        if any(self._emission()):
            self._note('emission_color', 'OmniGlass route: no emission')

    def _openpbr(self):
        from pxr import Sdf, UsdShade
        m, T = self.m, Sdf.ValueTypeNames
        shader = UsdShade.Shader.Define(self.stage, f'{self.path}/open_pbr')
        shader.CreateIdAttr('ND_open_pbr_surface_surfaceshader')
        inp = shader.CreateInput
        inp('base_color', T.Color3f).Set(tuple(map(float, m['base_color'])))
        inp('base_metalness', T.Float).Set(float(m['metallic']))
        inp('specular_roughness', T.Float).Set(float(m['roughness']))
        inp('specular_ior', T.Float).Set(float(m.get('ior', 1.5)))
        inp('specular_weight', T.Float).Set(float(m.get('specular', 1.) if m.get('specular') is not None else 1.))
        if m.get('specular_color'):
            inp('specular_color', T.Color3f).Set(tuple(map(float, m['specular_color'])))
        if float(m.get('anisotropy', 0.) or 0.) > 0:
            inp('specular_roughness_anisotropy', T.Float).Set(float(m['anisotropy']))
        transmission = float(m.get('transmission', 0.))
        inp('transmission_weight', T.Float).Set(transmission)
        if transmission > 0:
            inp('transmission_color', T.Color3f).Set(tuple(map(float, m.get('attenuation_color') or m['base_color'])))
            if m.get('attenuation_distance'):
                inp('transmission_depth', T.Float).Set(float(m['attenuation_distance']))
            inp('geometry_thin_walled', T.Bool).Set(float(m.get('thickness', 0.) or 0.) == 0.)
        if float(m.get('clearcoat', 0.) or 0.) > 0:
            inp('coat_weight', T.Float).Set(float(m['clearcoat']))
            inp('coat_roughness', T.Float).Set(float(m.get('clearcoat_roughness', 0.) or 0.))
        if m.get('sheen_color') and any(m['sheen_color']):
            inp('fuzz_weight', T.Float).Set(1.)
            inp('fuzz_color', T.Color3f).Set(tuple(map(float, m['sheen_color'])))
            inp('fuzz_roughness', T.Float).Set(float(m.get('sheen_roughness', .5) or .5))
        emission = self._emission()
        if any(emission):
            peak = max(emission)
            inp('emission_luminance', T.Float).Set(peak)
            inp('emission_color', T.Color3f).Set(tuple(c / peak for c in emission))
        if m.get('alpha_mode', 'opaque') != 'opaque':
            inp('geometry_opacity', T.Float).Set(float(m.get('alpha', 1.)))
        for slot in ('base_color_texture', 'orm_texture', 'normal_texture', 'emission_texture'):
            if slot in m:
                self._note(slot, 'OpenPBR route: textures are not connected')
        self.material.CreateSurfaceOutput('mtlx').ConnectToSource(shader.ConnectableAPI(), 'out')


def _mesh(stage, mesh, material):
    from pxr import Sdf, UsdGeom, UsdShade, Vt
    prim = UsdGeom.Mesh.Define(stage, f'{SHAPES}/{mesh.name}')
    points = np.ascontiguousarray(np.asarray(mesh.points, dtype=np.float32).reshape(-1, 3))
    indices = np.ascontiguousarray(np.asarray(mesh.indices, dtype=np.int32).reshape(-1))
    prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    prim.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(indices) // 3, 3, dtype=np.int32)))
    prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices))
    # Dynamic deformable meshes without explicit normals use catmullClark so OVRTX computes smooth vertex
    # normals per frame as points update; static meshes keep none so hard CAD/crease edges stay sharp.
    prim.CreateSubdivisionSchemeAttr(
        UsdGeom.Tokens.catmullClark if (mesh.dynamic and mesh.smooth and mesh.normals is None) else UsdGeom.Tokens.none)
    bounds = (np.full(3, -DYNAMIC_EXTENT, np.float32), np.full(3, DYNAMIC_EXTENT, np.float32)) if mesh.dynamic or not len(points) \
        else (points.min(axis=0), points.max(axis=0))
    prim.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack(bounds)))
    prim.CreateDoubleSidedAttr(bool(material.m.get('double_sided', False)))
    if mesh.normals is not None:
        prim.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(np.asarray(mesh.normals, dtype=np.float32))))
        prim.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if mesh.uvs is not None:
        st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(np.asarray(mesh.uvs, dtype=np.float32))))
    _transform(prim.GetPrim(), mesh.matrix)
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material.material)
    return prim


def _points(stage, points, material):
    from pxr import UsdGeom, UsdShade, Vt
    prim = UsdGeom.Points.Define(stage, f'{SHAPES}/{points.name}')
    prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.tile(np.asarray(points.parked, dtype=np.float32), (points.count, 1))))
    prim.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.full(points.count, points.width, dtype=np.float32)))
    prim.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    prim.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([np.full(3, -DYNAMIC_EXTENT, np.float32),
                                                            np.full(3, DYNAMIC_EXTENT, np.float32)])))
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material.material)
    return prim


def normal_lean(points, indices, normals):
    """Degrees by which vertex normals lean from their faces: the 90th percentile over face corners (0 without normals)."""
    if normals is None or len(indices) == 0:
        return 0.
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    n = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    face = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    area = np.linalg.norm(face, axis=1)
    keep = area > 0
    if not keep.any():
        return 0.
    face = face[keep] / area[keep, None]
    corner = n[f[keep]]
    corner = corner / np.maximum(np.linalg.norm(corner, axis=-1, keepdims=True), 1e-30)
    cos = np.clip(np.einsum('fcj,fj->fc', corner, face), -1., 1.)
    return float(np.degrees(np.arccos(np.percentile(cos, 10.))))


def _lights(stage, lights, environment, sky_dome=True):
    from pxr import Gf, UsdGeom, UsdLux
    paths = []
    for i, spec in enumerate(lights):
        path = f'{LIGHTS}/{spec["type"]}_{i}'
        colour = Gf.Vec3f(*map(float, spec['color']))
        if spec['type'] == 'directional':
            light = UsdLux.DistantLight.Define(stage, path)
            light.CreateIntensityAttr(float(spec['intensity_lux']) * CALIBRATION['distant_per_lux'])
            light.CreateAngleAttr(float(spec.get('angular_diameter_deg', 0.)))
            _transform(light.GetPrim(), _aim(spec['direction']))
        elif spec['type'] == 'area':
            # UsdLux RectLight / DiskLight: a one-sided panel in its local XY plane emitting along -Z, as the contract's
            # area light; intensity is its luminance (nit) times the RTX scale of a SphereLight's luminance.
            nit = area_light_mesh(spec)[3]
            if spec['shape'] == 'rectangle':
                light = UsdLux.RectLight.Define(stage, path)
                light.CreateWidthAttr(float(spec['size']))
                light.CreateHeightAttr(float(spec['size_y']))
                stretch = 1.
            else:
                light = UsdLux.DiskLight.Define(stage, path)
                light.CreateRadiusAttr(float(spec['size']) / 2)
                stretch = float(spec['size_y']) / float(spec['size'])  # an ellipse: the disk scaled along local Y
            light.CreateIntensityAttr(nit * CALIBRATION['sphere_per_cd'])
            _set(light.GetPrim(), 'visibleInPrimaryRay', 'Bool', bool(spec.get('camera_visible', True)))
            frame = np.eye(4)
            frame[:3, :3] = np.asarray(quaternion_matrix(spec['quaternion'])).T  # row-vector matrix: rows = local axes
            frame[1, :3] *= stretch
            frame[3, :3] = spec['position']
            _transform(light.GetPrim(), frame)
        else:
            light = UsdLux.SphereLight.Define(stage, path)
            light.CreateRadiusAttr(_POINT_RADIUS)
            # Luminance of a small sphere with this luminous intensity: I = L * pi r^2.
            light.CreateIntensityAttr(float(spec['intensity_cd']) * CALIBRATION['sphere_per_cd'] / (math.pi * _POINT_RADIUS ** 2))
            if spec['type'] == 'spot':
                shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
                outer, inner = float(spec['outer_deg']), float(spec['inner_deg'])
                shaping.CreateShapingConeAngleAttr(outer)
                # RTX's softness spreads the falloff much further into the cone than its UsdLux reading; half the
                # inner/outer gap fraction approximates Nyx's inner->outer falloff (measured at 30/45 deg, within ~2 deg).
                shaping.CreateShapingConeSoftnessAttr(.5 * (outer - inner) / outer if outer > 0 else 0.)
                _transform(light.GetPrim(), _aim(spec['direction'], spec['position']))
            else:
                _transform(light.GetPrim(), _aim((0., 0., -1.), spec['position']))
        light.CreateColorAttr(colour)
        paths.append(path)
    if environment:
        dome = UsdLux.DomeLight.Define(stage, f'{LIGHTS}/environment')
        dome.CreateTextureFileAttr(str(environment['hdr']).replace('\\', '/'))
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        dome.CreateIntensityAttr(float(environment.get('multiplier', 1.)) * CALIBRATION['dome_per_unit'])
        # Orientation and rotation_deg as the contract defines them (world_frame): a pure yaw of RTX's Z-pole lat-long.
        UsdGeom.Xformable(dome.GetPrim()).AddRotateZOp().Set(
            world_frame.latlong_yaw_deg(environment.get('rotation_deg', 0.), RTX_LATLONG_U_OF_PLUS_X))
        paths.append(f'{LIGHTS}/environment')
    elif sky_dome and CALIBRATION['sky_nits'] > 0:
        # Nyx draws a uniform grey sky (about 0.5 nit, ~1.5 lux of ambient) when no environment map is set;
        # the renderer option sky_dome = false leaves it out (only the profile's lights then).
        dome = UsdLux.DomeLight.Define(stage, f'{LIGHTS}/sky')
        dome.CreateIntensityAttr(CALIBRATION['sky_nits'] * CALIBRATION['dome_per_unit'])
        paths.append(f'{LIGHTS}/sky')
    return paths


def camera_path(j):
    return f'{CAMERAS}/camera_{j}'


def product_path(j):
    return f'{PRODUCTS}/product_{j}'


def _cameras(stage, cameras, settings):
    from pxr import Gf, Sdf, UsdGeom
    names = sorted({COLOR_VAR, DEPTH_VAR} | ({LDR_VAR} if any(c.ldr for c in cameras) else set()))
    for name in names:
        var = stage.DefinePrim(f'{VARS}/{name}', 'RenderVar')
        _set(var, 'sourceName', 'String', name, custom=False)
    for j, cam in enumerate(cameras):
        camera = UsdGeom.Camera.Define(stage, camera_path(j))
        for attr, value in film_back(cam.width, cam.height, cam.intrinsics).items():
            camera.GetPrim().GetAttribute(attr).Set(float(value))
        camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
        camera.CreateClippingRangeAttr(Gf.Vec2f(float(cam.near), float(cam.far)))
        _transform(camera.GetPrim(), usd_camera_matrix(cam.world_from_optical))
        product = stage.DefinePrim(product_path(j), 'RenderProduct')
        product.SetMetadata('apiSchemas', Sdf.TokenListOp.Create(prependedItems=list(_PRODUCT_SCHEMAS)))
        product.CreateRelationship('camera').SetTargets([Sdf.Path(camera_path(j))])
        _set(product, 'resolution', 'Int2', Gf.Vec2i(int(cam.width), int(cam.height)), custom=False)
        product.CreateRelationship('orderedVars').SetTargets(
            [Sdf.Path(f'{VARS}/{n}') for n in (COLOR_VAR, DEPTH_VAR) + ((LDR_VAR,) if cam.ldr else ())])
        for name, type_name, value in settings:
            _set(product, name, type_name, value, custom=name != 'omni:rtx:quality')
    render = stage.DefinePrim(SETTINGS, 'RenderSettings')
    render.SetMetadata('apiSchemas', Sdf.TokenListOp.Create(prependedItems=list(_SETTINGS_SCHEMAS)))
    render.CreateRelationship('products').SetTargets([Sdf.Path(product_path(j)) for j in range(len(cameras))])


def author(meshes, materials, lights, environment, cameras, *, spp=1, denoise=False, mode='realtime', glass=DEFAULT_GLASS,
           sky_dome=True, points=()):
    """(stage, notes): an in-memory stage for ``meshes`` (and particle sets ``points``, ``PointsPrim``) drawn with
    ``materials`` under ``lights``, seen by ``cameras``.

    ``notes`` maps a material field to why it is not drawn as specified (reported once by the caller); ``normals``
    names transmissive meshes whose normals were smoothed across hard edges (see ``GLASS_NORMAL_LEAN_DEG``)."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    # ARS world coordinates are the stage coordinates: same up axis, handedness and unit (world_frame).
    UsdGeom.SetStageUpAxis(stage, world_frame.UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(stage, world_frame.METRES_PER_UNIT)
    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())
    for path in (SHAPES, LOOKS, LIGHTS, CAMERAS):
        UsdGeom.Xform.Define(stage, path)
    _scopes(stage, PRODUCTS + '/x')
    stage.DefinePrim(VARS, 'Scope')
    notes = {}
    looks = [_Material(stage, f'{LOOKS}/m_{k}', m, glass, notes) for k, m in enumerate(materials)]
    leaning = []
    for mesh in meshes:
        _mesh(stage, mesh, looks[mesh.material])
        if float(materials[mesh.material].get('transmission', 0.) or 0.) > 0:
            lean = normal_lean(mesh.points, mesh.indices, mesh.normals)
            if lean > GLASS_NORMAL_LEAN_DEG:
                leaning.append(f'{mesh.name} ({lean:.0f} deg)')
    for row in points:
        _points(stage, row, looks[row.material])
    if leaning:
        notes['normals'] = (f'transmissive mesh normals smoothed across hard edges: {", ".join(leaning)}; refraction follows '
                            'them, so the glass draws dark or metallic -- give the mesh crease-split normals (OBJ vn)')
    _lights(stage, lights, environment, sky_dome)
    fractional = any(m.get('alpha_mode', 'opaque') == 'blend' or float(m.get('transmission', 0.)) > 0 for m in materials)
    _cameras(stage, cameras, rtx_settings(spp=spp, denoise=denoise, mode=mode, fractional_opacity=fractional))
    return stage, notes
