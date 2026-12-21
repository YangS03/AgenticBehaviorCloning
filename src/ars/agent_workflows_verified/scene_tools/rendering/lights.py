"""Inspection lighting of the offline NYX shots and Blender exports, in Blender units and as Nyx values.

The offline renders never use the scene's lighting (scene.json ``lighting``, set with ars_scene_set_lighting):
they light every scene the same way, one sun and a uniform grey sky, with the Standard view at exposure 0, so
materials and shapes can be compared between runs. Only ARS renders show the scene's lighting.

Blender's units are treated as radiometric watts and converted with 683 lm/W (the glTF convention): SUN strength
S [W/m^2] -> S*683 lux; world colour*strength and emission colour*strength are radiances (x683 nit). The Nyx camera
gain is 1/683, so a Nyx image equals the Blender image (Standard view transform) up to the residuals listed in
rendering/README.md.

Facts measured on gs-nyx 0.1.9:
- Camera gain follows Filament: S * t / (120 * N^2); NYX_GAIN_CAL folds in the measured 0.06 EV offset.
- Nyx materials are one-sided by default; Blender shades both sides, so scene geometry is sent double-sided.
"""
import numpy as np

from ars.agent_workflows_verified.scene_tools.rendering.camera import euler_xyz_matrix

LM_PER_W = 683.0
# Nyx images came out 0.06 EV darker than Cycles for sun and world alike (open scene, albedo 0.8),
# consistent with Nyx's diffuse lobe at ~0.96 of Lambert; the camera gain compensates.
NYX_GAIN_CAL = 0.958
NYX_APERTURE, NYX_SHUTTER = 4.0, 1.0 / 24.0
# One sun 35 degrees off vertical (2 W/m^2) and a uniform grey sky (radiance 0.3): an upward face of albedo 0.8
# renders at about 0.85 in sRGB, side faces darker, with a hard shadow under each object.
SUN = {"name": "inspection_sun", "rotation_euler_deg": [35.0, 0.0, 30.0], "energy": 2.0}
SKY = 0.3
LABEL = "inspection lighting (one sun and a grey sky; the scene's lighting shows only in ARS renders)"


def nyx_sensor():
    """Nyx sensor settings giving gain 1/683 at the fixed aperture and shutter."""
    iso = 120.0 * NYX_APERTURE ** 2 / NYX_SHUTTER / NYX_GAIN_CAL / LM_PER_W
    return {"aperture": NYX_APERTURE, "shutterSpeed": NYX_SHUTTER, "iso": iso, "minISO": 1e-6, "maxISO": 1e12,
            "exposureCompensation": 0.0}


def nyx_sun():
    """The inspection sun as a Nyx directional light; it shines along its local -Z, as in Blender."""
    direction = -euler_xyz_matrix(SUN["rotation_euler_deg"])[:, 2]
    return {"type": "directional", "direction": np.asarray(direction).tolist(), "color": [1.0, 1.0, 1.0],
            "intensity": SUN["energy"] * LM_PER_W, "unit": "Lux"}


def nyx_sky():
    """The inspection sky as a constant Nyx environment radiance, nit."""
    return [SKY * LM_PER_W] * 3
