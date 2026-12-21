"""Copy of ars/world/render/nyx/materials.py for nyx_engine.py, which runs in the Nyx env without ARS on its path
(this layer may not import runtime). Only this docstring differs; tests/unit/test_render_materials.py requires
both modules to give the same Nyx material for every case. Edit both together.
"""

LM_PER_W = 683.
# Fields Nyx 0.1.9 does not render; the value is the reason reported once per session.
IGNORED = {
    'occlusion_texture': 'separate occlusion textures are not used by the path tracer',
    'clearcoat': 'no clearcoat lobe', 'clearcoat_roughness': 'no clearcoat lobe',
    'sheen_color': 'no sheen lobe', 'sheen_roughness': 'no sheen lobe',
    'specular': 'no specular-level control', 'specular_color': 'no specular-level control',
    'extensions': 'extension data is recorded only',
}
IGNORED_DEFAULTS = {'specular': 1., 'specular_color': (1., 1., 1.)}  # glTF defaults that need no note; others 0
PASSED_THROUGH = {
    'transmission': 'Nyx 0.1.9 renders transmission as opaque (no real glass); the value is passed through',
    'ior': 'Nyx 0.1.9 has no refraction; the value is passed through',
    'thickness': 'Nyx 0.1.9 has no volume absorption; the value is passed through',
    'attenuation_color': 'Nyx 0.1.9 has no volume absorption; the value is passed through',
    'attenuation_distance': 'Nyx 0.1.9 has no volume absorption; ignored',
}
DEFAULT_NORMAL_SCALE, DEFAULT_OCCLUSION_STRENGTH = 1., 1.
WHITE_NIT = 1.44  # luminance shown as display white at exposure_ev 0 (Nyx default sensor, Phase 0: k = 0.694)
BRIGHT_EMISSION = 4.  # report emitters brighter than this many times display white


def nyx_material(nps, material, *, mode, exposure_ev=0.):
    """(MaterialAsset, notes) for one effective material; ``mode`` is the Nyx render mode name and
    ``exposure_ev`` the view exposure relative to Nyx's default sensor (only used to report emitters far above
    display white; None skips that report, e.g. for a custom sensor).

    ``notes`` maps a field name to why Nyx does not show it as specified (empty when everything renders)."""
    notes = {}
    m = nps.MaterialAsset()
    alpha_mode = material.get('alpha_mode', 'opaque')
    alpha = float(material.get('alpha', 1.)) if alpha_mode == 'mask' else 1.
    if alpha_mode == 'blend':
        notes['alpha_mode'] = 'alpha blending is not supported; drawn opaque'
    m.set_properties(nps.EMaterialProperty.AlbedoColor)
    m.albedoColor = nps.float4(*map(float, material['base_color']), alpha)
    m.set_properties(nps.EMaterialProperty.PerceptualRoughness)
    m.perceptualRoughness = float(material['roughness'])
    m.set_properties(nps.EMaterialProperty.Metalness)
    m.metalness = float(material['metallic'])
    strength = float(material.get('emission_strength', 0.))
    nit = [float(c) * strength * LM_PER_W for c in material.get('emission_color', (0., 0., 0.))]
    m.set_properties(nps.EMaterialProperty.Emission)
    m.emission = nps.float3(*nit)
    white = None if exposure_ev is None else WHITE_NIT * 2. ** -float(exposure_ev)
    if white is not None and max(nit) > BRIGHT_EMISSION * white:
        notes['emission_strength'] = (f'emission up to {max(nit):.4g} nit is {max(nit) / white:.0f}x display white '
                                      f'({white:.3g} nit at exposure_ev {float(exposure_ev):g}); it saturates')
    if material.get('double_sided'):
        m.set_properties(nps.EMaterialProperty.Sidedness)
        m.sidedness = nps.EMaterialSidedness.Double
    for slot, prop, attr in (('base_color_texture', 'AlbedoTexture', 'albedoTexture'), ('orm_texture', 'ArmTexture', 'armTexture'),
                             ('normal_texture', 'NormalTexture', 'normalTexture'),
                             ('emission_texture', 'EmissionTexture', 'emissionTexture')):
        texture = material.get(slot)
        if texture is not None:
            m.set_properties(getattr(nps.EMaterialProperty, prop))
            setattr(m, attr, _posix(texture['path']))
    if 'normal_texture' in material:
        # glTF tangent-space normal maps are OpenGL (+Y); Nyx's default normal mode reads them as authored.
        if float(material.get('normal_scale', DEFAULT_NORMAL_SCALE)) != DEFAULT_NORMAL_SCALE:
            notes['normal_scale'] = 'normal map strength is not adjustable; drawn at 1'
    if alpha_mode == 'mask':
        m.set_properties(nps.EMaterialProperty.Clipping)
        m.clipping = nps.EMaterialClipping.On
        m.set_properties(nps.EMaterialProperty.CutOffValue)
        m.cutOff = float(material.get('alpha_cutoff', .5))
        if mode != 'FastPathTracer':
            notes['alpha_mode'] = f'alpha mask (clipping) is ignored by {mode}; drawn opaque'
    if float(material.get('transmission', 0.)) > 0:
        m.set_properties(nps.EMaterialProperty.Transmission)
        m.transmission = float(material['transmission'])
        m.set_properties(nps.EMaterialProperty.Opacity)
        m.opacity = nps.EMaterialOpacity.Transmissive
        m.set_properties(nps.EMaterialProperty.IOR)
        m.ior = float(material.get('ior', 1.5))
        notes['transmission'] = PASSED_THROUGH['transmission']
        if 'thickness' in material:
            m.set_properties(nps.EMaterialProperty.Thickness)
            m.thickness = float(material['thickness'])
        if 'attenuation_color' in material:
            m.set_properties(nps.EMaterialProperty.Absorption)
            m.absorption = nps.float3(*map(float, material['attenuation_color']))
    for key in ('thickness', 'attenuation_color', 'attenuation_distance'):
        if key in material:
            notes.setdefault(key, PASSED_THROUGH[key])
    if 'ior' in material and float(material['ior']) != 1.5:
        notes.setdefault('ior', PASSED_THROUGH['ior'])
    if 'occlusion_texture' in material or float(material.get('occlusion_strength', DEFAULT_OCCLUSION_STRENGTH)) != DEFAULT_OCCLUSION_STRENGTH:
        notes['occlusion_texture'] = IGNORED['occlusion_texture']
    anisotropy = float(material.get('anisotropy', 0.))
    if anisotropy > 0:
        # Nyx: + stretches along the UV tangent, - at 90 degrees; other directions cannot be expressed.
        turns = float(material.get('anisotropy_rotation_deg', 0.)) / 90.
        m.set_properties(nps.EMaterialProperty.Anisotropy)
        m.anisotropy = anisotropy if round(turns) % 2 == 0 else -anisotropy
        if abs(turns - round(turns)) > 1e-3:
            notes['anisotropy_rotation_deg'] = 'only multiples of 90 degrees are supported; rounded'
    for key, reason in IGNORED.items():
        if key != 'occlusion_texture' and not _is_default(key, material.get(key)):
            notes[key] = reason
    return m, notes


def _is_default(key, value):
    if value is None or isinstance(value, dict):
        return not value
    value = tuple(float(c) for c in value) if isinstance(value, (list, tuple)) else float(value)
    return value == IGNORED_DEFAULTS.get(key, (0., 0., 0.) if isinstance(value, tuple) else 0.)


def nyx_light_notes(lights):
    """(label, field, reason) for light fields Nyx 0.1.9 cannot honour (never fails; reported once per field)."""
    notes = []
    dir_i = 0
    for spec in lights or ():
        if spec.get('type') == 'directional':
            if float(spec.get('angular_diameter_deg', 0.)) > 0.:
                notes.append((f'directional_{dir_i}', 'directional.angular_diameter_deg',
                              'Nyx directional lights have zero angular diameter; angular_diameter_deg ignored'))
            dir_i += 1
    return notes


def _posix(path):
    return str(path).replace('\\', '/')
