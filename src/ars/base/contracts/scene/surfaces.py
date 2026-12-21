"""Contaminated (wipeable) and polishable surfaces of a scene and their tools.

A surface with ``polish`` is a dull finish, not dirt: its mask is the unpolished amount (1 dull, 0 polished) that the
same tool strokes remove, and ``polish`` gives the finish at both ends: ``roughness`` [dull, polished], optional
``metallic`` [dull, polished] and ``friction`` [dull, polished] (sliding coefficient; without it the shape's own friction
is scaled by the surface-material roughness gain, world.physics.core.builders.surface_materials). Gloss is 1 - roughness.

Optional ``liquids`` declare liquid-particle interactions on a stainable surface (not ``polish``):
- ``mode: "deposit"``: contacting liquid particles deposit stain weighted by local film thickness (volume / footprint
  area) and dwell time, using the liquid material's colour (or an explicit ``color`` override).
- ``mode: "rinse"``: flowing liquid particles erode existing stain in proportion to erosive flux (film thickness times
  contact flow speed above ``min_speed``)."""
from ars.base.contracts.validate import identifier, number, object_fields, vector


# Default min_load (N), reference_load (N), rate (1/m).
# A polisher (a pad pressed and rubbed over the surface) needs a firm press and many passes: 4 / m takes 25 cm of
# full-load sliding over a spot from dull to polished (assumed).
CLEANING_PARAMETERS = {"sponge": (.2, 2., 40.), "cloth": (.1, 1., 35.), "brush": (.5, 3., 25.), "polisher": (.5, 5., 4.)}
POLISH_FIELDS = ("roughness", "metallic", "friction")

# Default liquid-surface interaction parameters (assumed):
# - deposit: rate 1000 / (m*s) saturates a 3 mm puddle in ~0.33 s; radius 8 mm covers adjacent atlas texels cleanly.
# - rinse: rate 1500 / m^2 erodes a stain under a 0.6 m/s, 2.5 mm stream in ~0.5 s; min_speed 0.05 m/s gates stagnant liquid.
LIQUID_MODES = ("deposit", "rinse")
LIQUID_DEFAULTS = {
    "deposit": {
        "rate": 1000., "radius": .008, "min_speed": 0., "min_volume_ml": 0., "max_level": 1.,
        "consume": True, "absorbency": 1.0, "absorption_depth_m": 0.008, "stain_depth_m": 0.0003,
    },
    "rinse": {"rate": 1500., "radius": .008, "min_speed": .05, "min_volume_ml": 0.},
}


def _pair(value, where, unit=True):
    pair = tuple(float(number(v, where, nonnegative=True)) for v in vector(value, 2, where))
    if unit and max(pair) > 1:raise ValueError(f"{where}: expected values in [0, 1]")
    return pair


def resolve_polish(polish):
    """Validated ``polish`` of a surface: {roughness: (dull, polished), metallic?: (..), friction?: (..)}."""
    object_fields(polish, set(POLISH_FIELDS), "surface polish")
    if "roughness" not in polish:raise ValueError("surface polish: roughness [dull, polished] is required")
    out = {key: _pair(polish[key], f"surface polish.{key}", unit=key != "friction") for key in POLISH_FIELDS if key in polish}
    if out["roughness"][1] >= out["roughness"][0]:raise ValueError("surface polish: polished roughness must be below the dull one")
    return out


def resolve_liquids(liquids, *, surface_absorbency=None, absorption_depth_m=None, stain_depth_m=None):
    """Validated liquid deposit/rinse declarations of a stainable surface."""
    if not isinstance(liquids, (list, tuple)):
        raise ValueError("surface liquids must be a list")
    out = []
    for item in liquids:
        if not isinstance(item, dict) or "mode" not in item or "particle" not in item:
            raise ValueError("surface liquid requires particle and mode")
        mode = item["mode"]
        if mode not in LIQUID_MODES:
            raise ValueError(f"surface liquid mode must be one of {LIQUID_MODES}")
        allowed = {"particle", "mode", "source", "rate", "radius", "min_speed", "min_volume_ml"}
        if mode == "deposit":
            allowed |= {"max_level", "color", "consume", "absorbency", "absorption_depth_m", "stain_depth_m"}
        object_fields(item, allowed, "surface liquid")
        identifier(item["particle"])
        if item.get("source", "assumed") not in {"measured", "inferred", "assumed"}:
            raise ValueError("invalid surface liquid parameter source")
        for key in ("rate", "radius", "absorption_depth_m", "stain_depth_m"):
            if key in item:
                number(item[key], key, positive=True)
        for key in ("min_speed", "min_volume_ml"):
            if key in item:
                number(item[key], key, nonnegative=True)
        defaults = dict(LIQUID_DEFAULTS[mode])
        if mode == "deposit":
            if surface_absorbency is not None:
                defaults["absorbency"] = surface_absorbency
            if absorption_depth_m is not None:
                defaults["absorption_depth_m"] = absorption_depth_m
            if stain_depth_m is not None:
                defaults["stain_depth_m"] = stain_depth_m
        resolved = {"source": "assumed", **defaults, **item}
        if mode == "deposit":
            if not isinstance(resolved["consume"], bool):
                raise ValueError("surface liquid consume must be a boolean")
            abs_val = float(number(resolved["absorbency"], "absorbency", nonnegative=True))
            if abs_val > 1.:
                raise ValueError("surface liquid absorbency must be in [0, 1]")
            resolved["absorbency"] = abs_val
            resolved["absorption_depth_m"] = float(number(resolved["absorption_depth_m"], "absorption_depth_m", positive=True))
            resolved["stain_depth_m"] = float(number(resolved["stain_depth_m"], "stain_depth_m", positive=True))
            max_level = float(number(resolved["max_level"], "max_level", positive=True))
            if max_level > 1.:
                raise ValueError("surface liquid max_level must be in (0, 1]")
            resolved["max_level"] = max_level
            if "color" in item:
                color = vector(item["color"], 3, "surface liquid color")
                if any(c < 0 or c > 1 for c in color):
                    raise ValueError("invalid surface liquid color")
                resolved["color"] = list(color)
        out.append(resolved)
    return out


def resolve_surfaces(surfaces):
    for surface in surfaces:
        object_fields(surface, {"name","shape","region","regions","mask","color","tools","polish","liquids","absorbency","absorption_depth_m","stain_depth_m"}, "contaminated surface")
        missing = {"name", "shape", "tools"} - surface.keys()
        if missing:
            raise ValueError(f"contaminated surface missing {sorted(missing)}")
    if len({s["name"] for s in surfaces}) != len(surfaces) or len({s["shape"] for s in surfaces}) != len(surfaces):
        raise ValueError("duplicate contaminated surface")
    resolved_surfaces = []
    for surface in surfaces:
        identifier(surface["name"])
        color = vector(surface.get("color", [.16,.06,.02]), 3, "stain color")
        if any(c<0 or c>1 for c in color):raise ValueError("invalid stain color")
        mask = surface.get("mask",1.)
        if isinstance(mask,dict):  # stain shapes (ars.base.contracts.scene.stains), rasterised by the physics field
            from ars.base.contracts.scene.stains import validate_mask
            surface = {**surface,"mask":validate_mask(mask)}
            values = ()
        elif isinstance(mask,list):
            if not mask or not mask[0] or any(len(row)!=len(mask[0]) for row in mask):raise ValueError("invalid mask grid")
            values = (v for row in mask for v in row)
        else:values = (mask,)
        if any(number(v,"mask",nonnegative=True)>1 for v in values):raise ValueError("invalid mask intensity")
        for bounds in [*surface.get("regions", {}).values(), *([surface["region"]] if "region" in surface else [])]:
            lo, hi = (vector(v, 3, "region bound") for v in bounds)
            if any(a>b for a,b in zip(lo,hi)):raise ValueError("reversed surface region")
        tools = []
        for tool in surface["tools"]:
            object_fields(tool, {"class","body","source","min_load","reference_load","rate","radius"}, "cleaning tool")
            if tool["class"] not in CLEANING_PARAMETERS or tool.get("source","assumed") not in {"measured","inferred","assumed"}:
                raise ValueError("invalid cleaning tool class or parameter source")
            for key in ("min_load","reference_load","rate","radius"):
                if key in tool:number(tool[key],key,positive=key!="min_load",nonnegative=True)
            minimum, reference, rate = CLEANING_PARAMETERS[tool["class"]]
            tools.append({"source":"assumed","min_load":minimum,"reference_load":reference,"rate":rate,"radius":.012,**tool})
        surf_abs = None
        if "absorbency" in surface:
            surf_abs = float(number(surface["absorbency"], "absorbency", nonnegative=True))
            if surf_abs > 1.:
                raise ValueError("surface absorbency must be in [0, 1]")
            surface = {**surface, "absorbency": surf_abs}
        surf_depth = float(number(surface["absorption_depth_m"], "absorption_depth_m", positive=True)) if "absorption_depth_m" in surface else None
        surf_stain_depth = float(number(surface["stain_depth_m"], "stain_depth_m", positive=True)) if "stain_depth_m" in surface else None
        if "polish" in surface:
            if surface.get("liquids") or surf_abs is not None:
                raise ValueError("surface polish does not support liquid interactions")
            surface = {**surface, "polish": resolve_polish(surface["polish"])}
        if surface.get("liquids"):
            surface = {**surface, "liquids": resolve_liquids(
                surface["liquids"],
                surface_absorbency=surf_abs,
                absorption_depth_m=surf_depth,
                stain_depth_m=surf_stain_depth,
            )}
        elif "liquids" in surface:
            surface = {k: v for k, v in surface.items() if k != "liquids"}
        resolved_surfaces.append({**surface,"tools":tools})
    return tuple(resolved_surfaces)
