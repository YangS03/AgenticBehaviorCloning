"""Resolve explicitly selected data packs, then validate the effective scene."""
from dataclasses import asdict
from pathlib import Path
from ars.base.contracts.scene.config import SceneConfig, config_layers
from ars.base.contracts.validate import object_fields
from ars.base.contracts.scene.repo import FRAMEWORK, mesh_collections, resolve_reference
from ars.base.contracts.robots.control import DEFAULT_SPEED_FRACTION
from ars.base.contracts.robots.pack import load_pack
import hashlib
import json


def _manifest_digest(path, expected=None):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("robot manifest hash mismatch")
    return digest


def _resolve_ik(ik, source):
    """Resolve an IK objective file against its declaring scene; it must stay inside that scene's directory."""
    if not isinstance(ik,dict) or not isinstance(ik.get("objective"),dict):return ik
    objective=dict(ik["objective"])
    object_fields(objective,{"path","sha256","params"},"robot ik objective")
    if source=="CLI":raise ValueError("robot ik objective must be declared in a scene file")
    if not isinstance(objective.get("path"),str) or not objective["path"]:raise ValueError("robot ik objective path required")
    root=Path(source).parent.resolve()
    path=resolve_reference(root,objective["path"])
    if not path.is_relative_to(root) and Path(objective["path"]).parts[0] != FRAMEWORK:raise ValueError("robot ik objective must be inside the scene directory")
    if path.suffix!=".py" or not path.is_file():raise ValueError("robot ik objective must be an existing .py file")
    import hashlib
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if objective.get("sha256") is not None and objective["sha256"]!=digest:raise ValueError("robot ik objective SHA256 mismatch")
    return {**ik,"objective":{**objective,"path":str(path),"sha256":digest}}


def resolve_lighting(value, source):
    """The scene's ``lighting`` with its environment map path resolved against the declaring scene file (or
    ${ARS_CATALOGUE_ROOT}/...); the fields are checked by SceneConfig (base.contracts.render.appearance.validate_lighting)."""
    environment = value.get("environment") if isinstance(value, dict) else None
    if not isinstance(environment, dict) or not isinstance(environment.get("hdr"), str):return value
    if source == "CLI" and not Path(environment["hdr"]).is_absolute():raise ValueError("CLI lighting.environment.hdr must be absolute")
    base = Path(source).parent if source != "CLI" else Path()
    return {**value, "environment": {**environment, "hdr": str(resolve_reference(base, environment["hdr"]))}}


def looks_root(path):
    """Directory whose evidence/look/ holds the look files of the scene at ``path``: the scene's own directory, or for
    a worker definition (base.project.revisions: run-directory revision-NNNN.json beside revision-NNNN-source.json) the
    directory of the scene it was resolved from, so the worker's renderers (viewport, designated cameras) draw the
    same looks as the client and the recording render."""
    import json, re
    path = Path(path).resolve()
    record = path.with_name(f"{path.stem}-source.json")
    if re.fullmatch(r"revision-\d{4}", path.stem) and record.is_file():
        source = json.loads(record.read_text(encoding="utf-8")).get("source")
        if isinstance(source, str):return Path(source).parent
    return path.parent


def resolve_behavior(value, source):
    """A behaviour sidecar (scene-relative JSON path or inline object) with its script resolved and SHA256-pinned.
    A sidecar file names its script by a path relative to the sidecar, inside the declaring scene's directory: seal
    packs only the scene repository (base.contracts.scene.repo.package_errors). An inline object may also carry the
    resolved form, an absolute path with its SHA256 (SceneConfig.to_dict; the scene tools' candidate check)."""
    import hashlib
    from ars.base.contracts.validate import read_json
    from ars.base.contracts.scene.repo import PACKAGE_RULE
    if source == "CLI":raise ValueError("behavior must be declared in a scene file")
    root = Path(source).parent.resolve()
    base, sidecar = root, None
    if isinstance(value, str):
        sidecar = resolve_reference(root, value)
        if not sidecar.is_relative_to(root):raise ValueError("behavior sidecar must be inside the scene directory")
        value, base, sidecar = read_json(sidecar), sidecar.parent, value
    if not isinstance(value, dict):raise ValueError("behavior must be a sidecar path or an object")
    script = value.get("script")
    if not isinstance(script, dict) or not isinstance(script.get("path"), str) or not script["path"]:return value
    path = resolve_reference(base, script["path"])
    absolute = Path(script["path"]).is_absolute()
    if (sidecar is not None and absolute) or (not absolute and not path.is_relative_to(root)):
        named = f" (named in {sidecar})" if sidecar is not None else ""
        raise ValueError(f"behaviour script {script['path']}{named} must be inside the scene directory {root} and named "
                         f"relative to {'the sidecar' if sidecar is not None else 'the scene file'}. {PACKAGE_RULE}")
    if absolute and script.get("sha256") is None:raise ValueError("absolute behaviour script path requires sha256")
    if path.suffix != ".py" or not path.is_file():raise ValueError("behaviour script must be an existing .py file")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if script.get("sha256") is not None and script["sha256"] != digest:raise ValueError("behaviour script SHA256 mismatch")
    return {**value, "script": {**script, "path": str(path), "sha256": digest}}


def load_project(path, *, profile=None, overrides=None):
    if Path(path).suffix == ".arsscene":
        from ars.base.project.bundle import open_scene
        path = open_scene(path)
    data,origins=config_layers(path,profile=profile,overrides=overrides)
    if (reference := data.get('initial_checkpoint')) is not None:
        if not isinstance(reference, str) or not reference:
            raise ValueError('initial_checkpoint must name a checkpoint blob')
        source = Path(origins['initial_checkpoint']).parent
        blob = (source / reference).resolve()
        if (not Path(reference).is_absolute() and not blob.is_relative_to(source.resolve())) or blob.suffix != '.npz':
            raise ValueError('invalid initial checkpoint path')
        data['initial_checkpoint'] = str(blob)
    if not profile and not overrides and not data.get('initial_checkpoint'):
        from ars.base.project.stability import apply_settled, loaded_start
        start = loaded_start(path)
        if start.get('initial_checkpoint'):
            data['initial_checkpoint'] = start['initial_checkpoint']['path']
        else:
            apply_settled(data, start.get('settled', {}))
    collections = [*mesh_collections(data), ("cuttables", "surface", data.get("cuttables", []))]
    for collection,key,entities in collections:
        if not isinstance(entities,list):raise ValueError(collection+" must be a list")
        for entity in entities:
            if isinstance(entity,dict) and isinstance(entity.get(key),dict):
                origin=origins[collection.split('.')[0]];source=entity[key]
                if not isinstance(source.get("root"),str):raise ValueError("mesh source root is required")
                if origin=="CLI" and not Path(source["root"]).is_absolute():raise ValueError("CLI mesh root must be absolute")
                source["root"]=str(resolve_reference(Path(origin).parent,source["root"]))
    robots=data.get("robots",[])
    if not isinstance(robots,list):raise ValueError("robots must be a list")
    sealed_speed = Path(path).parent / ".git/sealed-speed"  # bundle.open_scene
    if sealed_speed.is_file() and (speed := json.loads(sealed_speed.read_text())) != DEFAULT_SPEED_FRACTION:
        for robot in robots:
            if isinstance(robot, dict) and robot.get("speed_fraction") is None and "pack" in robot:
                robot["speed_fraction"] = speed
    resolved=[]
    imported=[]
    for robot in robots:
        if not isinstance(robot,dict):raise ValueError("robot must be an object")
        if "pack" in robot and "source_root" in robot:
            object_fields(robot, {"name","pack","pack_sha256","source_root","position","quaternion","attachments","ik","initial_joints","initial_ctrl","sensors","base","fallback_reason","speed_fraction","controller_mode","motor_model"}, "model pack instance")
            source = origins["robots"]
            if source == "CLI" and any(not Path(robot[k]).is_absolute() for k in ("pack","source_root")):
                raise ValueError("CLI model paths must be absolute")
            base = Path(source).parent
            from ars.base.contracts.robots.pack import read_manifest
            pack = resolve_reference(base,robot["pack"])
            read_manifest(pack)
            attachments=[]
            for item in robot.get("attachments", []):
                object_fields(item, {"name","site","pack","pack_sha256"}, "attachment")
                if source=="CLI" and not Path(item["pack"]).is_absolute():raise ValueError("CLI attachment path must be absolute")
                attached=resolve_reference(base,item["pack"])
                attachments.append({**item,"pack":str(attached),"pack_sha256":_manifest_digest(attached, item.get("pack_sha256"))})
            from ars.base.contracts.robots.sensor import binding_attachment
            for item in robot.get("sensors", []):
                if source=="CLI" and any(not Path(item.get(k,"")).is_absolute() for k in ("pack","source_root")):
                    raise ValueError("CLI sensor paths must be absolute")
                attachments.append(binding_attachment(item, base))
            robot={k:v for k,v in robot.items() if k!="sensors"}
            if "ik" in robot:robot={**robot,"ik":_resolve_ik(robot["ik"],source)}
            imported.append({**robot, "attachments":attachments, "pack":str(pack), "pack_sha256":_manifest_digest(pack, robot.get("pack_sha256")), "source_root":str(resolve_reference(base,robot["source_root"]))})
            continue
        if "pack" in robot:
            object_fields(robot,{"name","effector_id","pack","control","position","quaternion"},"pack instance")
            source=origins["robots"]
            if source=="CLI" and not Path(robot["pack"]).is_absolute():raise ValueError("CLI pack path must be absolute")
            base=Path(source).parent
            definition=load_pack(resolve_reference(base,robot["pack"]))
            robot={k:v for k,v in robot.items() if k!="pack"}
            robot["definition"]=asdict(definition)
            robot["definition"]["joints"]=list(robot["definition"]["joints"])
        resolved.append(robot)
    data["robots"]=resolved
    data["model_robots"]=list(data.get("model_robots", []))+imported
    objects=data.get("objects",[])
    if not isinstance(objects,list):raise ValueError("objects must be a list")
    passive=[]
    for item in objects:
        # Object packs reuse the model-pack format; paths resolve against the declaring file.
        object_fields(item, {"name","pack","pack_sha256","source_root","position","quaternion","initial_joints",
                             "restitution"}, "object instance")
        if not isinstance(item.get("pack"),str) or not isinstance(item.get("source_root"),str):raise ValueError("object pack and source_root are required")
        source = origins["objects"]
        if source == "CLI" and any(not Path(item[k]).is_absolute() for k in ("pack","source_root")):
            raise ValueError("CLI object paths must be absolute")
        base = Path(source).parent
        from ars.base.contracts.robots.pack import read_manifest
        pack = resolve_reference(base,item["pack"])
        read_manifest(pack, item.get("pack_sha256"))
        passive.append({**item, "pack":str(pack), "source_root":str(resolve_reference(base,item["source_root"]))})
    if "objects" in data:data["objects"]=passive
    if data.get("behavior") is not None:data["behavior"]=resolve_behavior(data["behavior"],origins["behavior"])
    if data.get("lighting") is not None:data["lighting"]=resolve_lighting(data["lighting"],origins["lighting"])
    if "looks" in data:raise ValueError("looks: look files live in evidence/look/<object>.json, not in the scene file")
    from ars.base.contracts.render.look import read_scene_looks
    look_names=[item["name"] for item in passive]
    if data.get("implicit_ground",SceneConfig.implicit_ground) is True and "ground" not in look_names:
        look_names.append("ground")
    data["looks"]=read_scene_looks(looks_root(path),look_names) or None
    return SceneConfig.from_dict(data),origins
