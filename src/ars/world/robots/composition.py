"""Lossless authored XML composition for fixed, rigid model attachments."""
from copy import deepcopy
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from ars.base.records.artifacts import atomic_json
from ars.world.assets.sources import contained, digest
from ars.world.robots.library.cache import publish, staging_directory
from ars.world.robots.model import PreparedRobot, RobotModelIR, fingerprint


_DEFAULT_SECTION_TAGS = (
    ("asset", ("mesh", "material")),
    ("contact", ("pair",)),
    ("equality", None),
    ("tendon", None),
    ("actuator", None),
    ("deformable", ("flex",)),
)
_WORLDBODY_DEFAULT_TAGS = frozenset({"geom", "site", "camera", "light"})


def _unique_default_class(root, base):
    used = {d.get("class") for d in root.iter("default") if d.get("class")}
    if base not in used:
        return base
    index = 1
    while f"{base}_{index}" in used:
        index += 1
    return f"{base}_{index}"


def _bind_worldbody(node, scope):
    for child in node:
        if child.tag in {"body", "frame", "replicate"}:
            if "childclass" not in child.attrib:
                child.set("childclass", scope)
        elif child.tag in _WORLDBODY_DEFAULT_TAGS and "class" not in child.attrib:
            child.set("class", scope)


def mount_worldbody(world, mount, scope):
    """Keep the authored containers and their transforms when moving a part under its mount."""
    for child in world:
        if child.tag in {"body", "frame", "replicate"}:
            child.attrib.setdefault("childclass", scope)
            mount.append(child)
        elif child.tag == "attach":
            mount.append(child)


def bind_default_class(root, scope):
    """Bind every unclassed element of ``root`` (bodies, worldbody primitives, assets, actuators, tendons,
    equalities, contact pairs, deformables) to ``scope`` so moving its root ``<default>`` into a named class
    preserves every MuJoCo compiled value."""
    world = root.find("worldbody")
    if world is not None:
        _bind_worldbody(world, scope)
    for section, tags in _DEFAULT_SECTION_TAGS:
        parent = root.find(section)
        if parent is None:
            continue
        for child in parent:
            if (tags is None or child.tag in tags) and "class" not in child.attrib:
                child.set("class", scope)


def isolate_default(root, base="ars_parent__main"):
    """Move any direct attribute children of the top-level ``<default>`` of ``root`` into a named subclass under
    an empty top-level ``<default>``, so appended child ``<default class=...>`` blocks never inherit parent defaults
    (such as a fixture ``<geom rgba=...>`` overriding a child arm ``<material>``). Returns the new class name, or
    None when the top-level ``<default>`` already has no direct attribute children."""
    top = root.find("default")
    if top is None or not any(child.tag != "default" for child in top):
        return None
    scope = _unique_default_class(root, base)
    for elem in root.iter():
        if elem is top:
            continue
        if elem.get("class") == "main":
            elem.set("class", scope)
        if elem.get("childclass") == "main":
            elem.set("childclass", scope)
    idx = list(root).index(top)
    root.remove(top)
    wrapper = ET.Element("default")
    top.set("class", scope)
    wrapper.append(top)
    root.insert(idx, wrapper)
    bind_default_class(root, scope)
    return scope


def _ir_effective_rgba(ir, geom):
    from ars.base.contracts.render.mjcf_texture import rgba as mjcf_rgba
    matid = geom.get("matid", -1)
    if matid >= 0:
        return tuple(float(c) for c in mjcf_rgba(geom["rgba"], ir.resources["materials"][matid]["rgba"]))
    return tuple(float(c) for c in geom["rgba"])


def _model_effective_rgba(model, geom_id):
    from ars.base.contracts.render.mjcf_texture import rgba as mjcf_rgba
    matid = int(model.geom_matid[geom_id])
    if matid >= 0:
        return tuple(float(c) for c in mjcf_rgba(model.geom_rgba[geom_id], model.mat_rgba[matid]))
    return tuple(float(c) for c in model.geom_rgba[geom_id])


def check_composed_looks(parent_ir, child_ir, model, *, prefix, omitted=()):
    """Verify that composing ``child_ir`` onto ``parent_ir`` preserved every surviving parent and child geom group
    and effective MJCF colour (geom rgba + material rgba) in the compiled MuJoCo ``model``."""
    import numpy as np
    omitted = set(omitted)
    by_body = {}
    for geom_id in range(model.ngeom):
        body_name = model.body(int(model.geom_bodyid[geom_id])).name
        by_body.setdefault(body_name, []).append((int(model.geom_group[geom_id]), _model_effective_rgba(model, geom_id)))
    for ir, body_prefix, skip in ((parent_ir, "", ()), (child_ir, prefix, omitted)):
        expected = {}
        for geom in ir.geometries:
            body_name = ir.bodies[geom["bodyid"]]["name"]
            if body_name in skip or body_name == "world":
                continue
            expected.setdefault(body_prefix + body_name, []).append((int(geom["group"]), _ir_effective_rgba(ir, geom)))
        for body_name, rows in expected.items():
            actual = by_body.get(body_name, [])
            if len(actual) < len(rows):
                raise ValueError(f"composition look check: body {body_name} lost geoms ({len(actual)} < {len(rows)})")
            for idx, ((exp_group, exp_rgba), (act_group, act_rgba)) in enumerate(zip(rows, actual[:len(rows)])):
                if exp_group != act_group or not np.allclose(exp_rgba, act_rgba, atol=1e-5):
                    raise ValueError(
                        f"composition altered geom look on {body_name}[{idx}]: "
                        f"group {exp_group}->{act_group}, rgba {exp_rgba}->{act_rgba}"
                    )


def verify_bundle(prepared):
    from ars.base.contracts.validate import read_json
    if RobotModelIR.read(prepared.directory/"ir.json").sha256 != prepared.ir.sha256:
        raise ValueError("prepared IR changed")
    files=read_json(prepared.directory/"bundle.json")
    if any(digest(contained(prepared.directory,p)) != sha for p,sha in files.items()):
        raise ValueError("prepared resources changed")


def compose(cache, parent, child, *, site=None, name, body=None, pos=None, quat=None):
    """Fix `child` at a parent `site`, or at a parent `body` with `pos` and `quat` (MJCF wxyz) in that body frame."""
    from ars.base.contracts.validate import identifier
    from ars.world.robots.importers.mjcf import geometry_nodes, parse
    from ars.world.robots.validation import validate_semantics
    import numpy as np
    identifier(name)
    verify_bundle(parent);verify_bundle(child)
    if any(c["newton"]=="UNSUPPORTED" for c in child.ir.capabilities):
        raise ValueError("attachment contains unmapped physics")
    if any((child.ir.joints,child.ir.actuators,child.ir.tendons,child.ir.equalities,child.ir.sensors)):
        raise ValueError("attachment must be rigid, without joints, actuators, constraints or sensors")
    if child.ir.contacts["pairs"] or child.ir.contacts["exclude_signature"]:
        raise ValueError("attachment contact rules require a composition mapping")
    if (site is None)==(body is None):raise ValueError("attach at exactly one of site or body")
    if site is not None:
        mount=next((s for s in parent.ir.sites if s["name"]==site),None)
        if mount is None:raise ValueError("unknown attachment site")
        owner=parent.ir.bodies[mount["bodyid"]]["name"]
    else:
        if sum(b["name"]==body for b in parent.ir.bodies[1:])!=1:raise ValueError("unknown attachment body: "+str(body))
        owner=body
        mount={"pos":[float(x) for x in pos],"quat":[float(x) for x in quat]}
    prefix=name+"__"
    if any(b["name"].startswith(prefix) for b in parent.ir.bodies):
        raise ValueError("attachment namespace collision")
    identity=({"parent":parent.ir.sha256,"child":child.ir.sha256,"site":site,"name":name,"composer":"ars-fixed-mjcf-4"} if site is not None else
              {"parent":parent.ir.sha256,"child":child.ir.sha256,"body":body,"pos":mount["pos"],"quat":mount["quat"],"name":name,"composer":"ars-fixed-mjcf-4"})
    target=cache/fingerprint(identity)

    def read_cached():
        result=PreparedRobot(RobotModelIR.read(target/"ir.json"),target,target/"model.xml")
        verify_bundle(result)
        return result

    if target.exists():
        return read_cached()
    temporary=staging_directory(cache, "compose")
    try:
        roots=[]
        for label,prepared in (("parent",parent),("child",child)):
            shutil.copytree(prepared.directory,temporary/label)
            root=ET.fromstring(prepared.ir.native["xml"])
            if root.findall(".//include"):
                raise ValueError("fixed composition currently requires expanded entry XML")
            compiler=root.find("compiler")
            compiler_attrs={} if compiler is None else dict(compiler.attrib)
            asset=root.find("asset")
            if asset is not None:
                for element in asset:
                    if "file" in element.attrib:
                        file=element.get("file")
                        if "name" not in element.attrib:element.set("name",Path(file).stem)
                        folder=compiler_attrs.get("meshdir" if element.tag=="mesh" else "texturedir","")
                        path = Path(file)
                        if path.is_absolute():
                            sha = prepared.ir.source.get("asset_digests", {}).get(str(path))
                            if sha is None:raise ValueError("unlisted attachment resource")
                            relative = Path(label)/"resources"/sha/path.name
                            dest = temporary/relative
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, dest)
                            if digest(dest) != sha:raise ValueError("attachment resource changed")
                            element.set("file", relative.as_posix())
                            continue
                        old=contained(prepared.xml.parent,str(Path(folder)/file))
                        if not old.is_relative_to(prepared.directory):raise ValueError("attachment resource escape")
                        element.set("file",(Path(label)/old.relative_to(prepared.directory)).as_posix())
            if compiler is not None:
                compiler.attrib.pop("meshdir",None);compiler.attrib.pop("texturedir",None)
            roots.append(root)
        main, extra=roots
        main_geoms=geometry_nodes(main)
        if len(main_geoms)!=len(parent.ir.geometries):raise ValueError("parent uses generated geometry")
        # Prepared XML may already name IR-unnamed geoms (ars_material_geom_<n>); verify against the authored name.
        renamed={}
        for node,row in zip(main_geoms,parent.ir.geometries,strict=True):
            if "name" not in node.attrib:node.set("name",row["name"])
            renamed[row["name"]]=node.get("name")
        if main.find("compiler") is None:ET.SubElement(main,"compiler")
        compiler=main.find("compiler")
        # A differing compiler option is accepted only if effective values stay equal.
        child_compiler=extra.find("compiler")
        if child_compiler is not None:
            for key,value in child_compiler.attrib.items():
                if key not in compiler.attrib:compiler.set(key,value)
                elif compiler.get(key)!=value:raise ValueError("incompatible attachment compiler option: "+key)
        source_nodes=extra.find("worldbody")
        if source_nodes is None or source_nodes.find(".//body") is None:raise ValueError("attachment has no body")
        body_nodes=list(source_nodes.iter("body"));geom_nodes=geometry_nodes(extra)
        for kind,nodes,rows in (("body",body_nodes,child.ir.bodies[1:]),("geom",geom_nodes,child.ir.geometries)):
            if len(nodes)!=len(rows):raise ValueError("attachment must not use generated model elements")
            for node,row in zip(nodes,rows,strict=True):
                node.set("name",row["name"] if not row["name"].startswith("@") else kind+"_"+str(row["id"]))
        mapping={}
        references={"class","childclass","mesh","material","texture","hfield","target"}
        for element in extra.iter():
            if "name" in element.attrib:
                old=element.get("name");mapping[(element.tag,old)]=prefix+old
                element.set("name",prefix+old)
            for key in references:
                if key in element.attrib:element.set(key,prefix+element.get(key))
        isolate_default(main)
        default=extra.find("default")
        child_has_direct = default is not None and any(ch.tag != "default" for ch in default)
        if default is None:default=ET.Element("default")
        default.set("class",prefix+"main")
        main_default=main.find("default")
        if main_default is None:main_default=ET.SubElement(main,"default")
        main_default.append(default)
        if child_has_direct:
            bind_default_class(extra, prefix+"main")
        parent_nodes=[e for e in main.iter("body") if e.get("name")==owner]
        if len(parent_nodes)!=1:raise ValueError("attachment owner must be uniquely authored")
        fmt=lambda v:" ".join(format(float(x),".17g") for x in v)
        mount_body=ET.SubElement(parent_nodes[0],"body",name=prefix+"mount",pos=fmt(mount["pos"]),quat=fmt(mount["quat"]),childclass="main")
        mount_worldbody(source_nodes, mount_body, prefix+"main")
        assets=extra.find("asset")
        if assets is not None:
            dest=main.find("asset")
            if dest is None:dest=ET.SubElement(main,"asset")
            dest.extend(list(assets))
        xml=temporary/"model.xml";xml.write_text(ET.tostring(main,encoding="unicode"),encoding="utf-8")
        semantics=deepcopy(parent.ir.semantics)
        if semantics.get("tcp",{}).get("body"):semantics["tcp"]={"site":"ars_tcp"}
        source={**parent.ir.source,"composition":identity,"attachment_source":child.ir.source}
        ir=parse(xml,source,semantics)
        validate_semantics(ir)
        # Check compiled values, including compiler/default inheritance effects.
        for before,is_child in ((parent.ir,False),(child.ir,True)):
            for field,attrs in (("bodies",("mass","inertia","ipos","iquat","gravcomp")),
                                ("geometries",("type","pos","quat","size","friction","solref","solimp","contype","conaffinity","condim","group","rgba"))):
                after=getattr(ir,field)
                before_rows=getattr(before,field)[1:] if field=="bodies" else getattr(before,field)
                for row in before_rows:
                    tag="body" if field=="bodies" else "geom"
                    old=row["name"]
                    if is_child:
                        old=old if not old.startswith("@") else tag+"_"+str(row["id"])
                        wanted=prefix+old
                    else:wanted=renamed.get(old,old) if tag=="geom" else old
                    matches=[x for x in after if x["name"]==wanted]
                    if len(matches)!=1:raise ValueError("composition object binding failed: "+wanted)
                    for attr in attrs:
                        np.testing.assert_allclose(row[attr],matches[0][attr],rtol=1e-12,atol=1e-12,err_msg=wanted+"/"+attr)
                    if tag == "geom":
                        np.testing.assert_allclose(_ir_effective_rgba(before, row), _ir_effective_rgba(ir, matches[0]),
                                                   rtol=1e-12, atol=1e-12, err_msg=wanted+"/effective_rgba")
        atomic_json(temporary/"ir.json",{"model":ir.to_dict(),"sha256":ir.sha256})
        atomic_json(temporary/"bundle.json",{p.relative_to(temporary).as_posix():digest(p) for p in temporary.rglob("*") if p.is_file()})
        if not publish(temporary, target):
            return read_cached()
        return PreparedRobot(ir,target,target/"model.xml")
    finally:
        if temporary.exists():shutil.rmtree(temporary)
