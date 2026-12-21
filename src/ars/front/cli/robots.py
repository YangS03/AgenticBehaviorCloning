"""Robot catalog, preparation and semantic diff entrypoints."""
from pathlib import Path


def add_parser(commands):
    parser = commands.add_parser("robots")
    ops = parser.add_subparsers(dest="operation", required=True)
    playtest = ops.add_parser("playtest", help="build tier: physical robot acceptance and real-video comparison")
    playtest.add_argument("manifest", type=Path)
    playtest.add_argument("--out", type=Path, required=True)
    playtest.add_argument("--dt", type=float, help="physics step in seconds (default: pack verified step)")
    playtest.add_argument("--rollout", type=Path)
    playtest.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    playtest.add_argument("--scenarios", nargs="+", choices=("sweep", "hold", "grasp", "payload", "push", "rollout"))
    search = ops.add_parser("search")
    search.add_argument("name")
    search.add_argument("--source-root", type=Path, default=Path("third_party/mujoco_menagerie"))
    search.add_argument("--packs-root", type=Path, default=Path("content/robots"))
    search.add_argument("--cache-root", type=Path, required=True)
    importing = ops.add_parser("import-urdf")
    importing.add_argument("source", type=Path)
    importing.add_argument("--entry")
    importing.add_argument("--source-url")
    importing.add_argument("--gains", type=Path, help="per-joint JSON with kp, kv and source")
    importing.add_argument("--name", required=True)
    importing.add_argument("--out", type=Path, required=True)
    assembly = ops.add_parser("assemble")
    for key in ("arm", "gripper", "out", "cache-root"):
        assembly.add_argument("--" + key, type=Path, required=True)
    assembly.add_argument("--mount", type=Path, help="cited mount JSON; omitted: mount by the parts' part.json ports")
    assembly.add_argument("--name", required=True)
    assembly.add_argument("--source-root", type=Path, default=Path("third_party/mujoco_menagerie"))
    assembly.add_argument("--reference-assets", action="store_true", help="retain pinned source references instead of copying assets")
    catalogue = ops.add_parser("catalog", help="robot pack table; --write docs/robots/CATALOG.md")
    catalogue.add_argument("--write", type=Path)
    catalogue.add_argument("--cache-root", type=Path)
    assembly.add_argument("--repo", type=Path, default=Path("."), help="checkout holding content/robots/standards.json (port mounting)")
    assembly.add_argument("--instance", default="gripper", help="child instance name and MJCF name prefix (port mounting)")
    assembly.add_argument("--parent-port")
    assembly.add_argument("--child-port")
    tree = ops.add_parser("compose-tree", help="build tier: lower an ars.robot-composition.v1 spec into one pack")
    tree.add_argument("spec", type=Path)
    tree.add_argument("--control-hz", type=float, default=100.)
    for key in ("out", "cache-root"):
        tree.add_argument("--" + key, type=Path, required=True)
    tree.add_argument("--repo", type=Path, default=Path("."))
    tree.add_argument("--source-root", type=Path, default=Path("third_party/mujoco_menagerie"))
    fixture = ops.add_parser("fixture", help="build tier: generated support structures and their plausibility checks")
    fixture_ops = fixture.add_subparsers(dest="fixture_operation", required=True)
    fixture_ops.add_parser("families", help="parameter families with their ranges")
    design = fixture_ops.add_parser("design", help="generate a fixture part pack from a family and parameters")
    design.add_argument("kind")
    design.add_argument("--parameters", type=Path, required=True, help="JSON object; numbers or {value, source, level}")
    design.add_argument("--out", type=Path, required=True)
    design.add_argument("--name", required=True)
    check = fixture_ops.add_parser("check", help="structural, clearance and torque checks of a lowered composition rooted on a fixture")
    check.add_argument("manifest", type=Path)
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--samples", type=int, default=200)
    check.add_argument("--repo", type=Path, help="part catalogue that catalogue-relative composition roots resolve under")
    static = ops.add_parser("check", help="build tier: quick static rows of any robot pack (fixture rows, else torque and reach)")
    static.add_argument("manifest", type=Path)
    static.add_argument("--seed", type=int, default=0)
    static.add_argument("--samples", type=int, default=200)
    static.add_argument("--repo", type=Path, help="part catalogue that catalogue-relative composition roots resolve under")
    space = ops.add_parser("space").add_subparsers(dest="space_operation", required=True)
    generate_space = space.add_parser("build", help="check mounting alternatives on mobile support roots")
    generate_space.add_argument("--only", choices=("mobile_manipulator", "legged_manipulator", "humanoid_extra_arm"))
    generate_space.add_argument("--repo", type=Path, default=Path("."))
    generate_space.add_argument("--source-root", type=Path, default=Path("third_party/mujoco_menagerie"))
    generate_space.add_argument("--cache-root", type=Path, required=True)
    generate_space.add_argument("--out", type=Path)
    generate_space.add_argument("--root")
    generate_space.add_argument("--arm")
    parts = ops.add_parser("parts", help="build tier: part.json sidecars and the standards registry")
    parts_ops = parts.add_subparsers(dest="parts_operation", required=True)
    search = parts_ops.add_parser("search", help="typed committed part catalogue queries; at most 100 rows")
    search.add_argument("--query", type=Path)
    search.add_argument("--class", dest="part_class")
    search.add_argument("--where", action="append", default=[])
    search.add_argument("--mounts-on")
    search.add_argument("--used-by")
    search.add_argument("--related", action="append", default=[])
    search.add_argument("--include-unknown", action="store_true")
    search.add_argument("--limit", type=int, default=50)
    taxonomy = parts_ops.add_parser("tree")
    taxonomy.add_argument("node", nargs="?")
    taxonomy.add_argument("--depth", type=int)
    graph = parts_ops.add_parser("graph")
    graph.add_argument("id")
    graph.add_argument("--type")
    direction = graph.add_mutually_exclusive_group()
    direction.add_argument("--in", dest="direction", action="store_const", const="in", default="in")
    direction.add_argument("--out", dest="direction", action="store_const", const="out")
    graph.add_argument("--transitive", action="store_true")
    for command in (search, taxonomy, graph):
        command.add_argument("--repo", type=Path, default=Path("."))
        command.add_argument("--cache-root", type=Path, default=Path("."))
    validate = parts_ops.add_parser("validate")
    validate.add_argument("--repo", type=Path, default=Path("."))
    derive = parts_ops.add_parser("derive", help="recompute derived part properties from the prepared models")
    derive.add_argument("--repo", type=Path, default=Path("."))
    derive.add_argument("--cache-root", type=Path, required=True)
    derive.add_argument("--pack", action="append", help="pack directory name; default all")
    steps = parts_ops.add_parser("verify-timestep", help="run a part's checklist at candidate physics steps; --write records "
                                 "the coarsest one passing with every finer one (properties.verified_timestep_s) and timestep_checks.json")
    steps.add_argument("pack", type=Path)
    steps.add_argument("--repo", type=Path, default=Path("."))
    steps.add_argument("--source-root", type=Path, required=True)
    steps.add_argument("--cache-root", type=Path, required=True)
    steps.add_argument("--control-hz", type=float, default=100.)
    steps.add_argument("--timesteps", type=float, nargs="+", help="default: every candidate with even substeps")
    steps.add_argument("--results", type=Path, help="keep and reuse one <step>.json of checklist rows per step here")
    steps.add_argument("--write", action="store_true")
    record = ops.add_parser("controller", help="check a pack's controller.json (gains, limits, motor heat and protection of the real "
                            "device) against its schema, model.xml, part.json and README; content/robots/controller.template.json explains it")
    record.add_argument("manifest", type=Path, nargs="?", help="a pack; without one: the table of recommended modes of all packs")
    record.add_argument("--repo", type=Path, default=Path("."))
    record.add_argument("--write", action="store_true", help="first write the generated section of the pack's README.md; without a pack the table in content/robots/README.md")
    listing = ops.add_parser("list")
    listing.add_argument("--source-root", type=Path, required=True)
    prepare = ops.add_parser("prepare")
    prepare.add_argument("manifest", type=Path)
    prepare.add_argument("--source-root", type=Path, required=True)
    prepare.add_argument("--cache-root", type=Path, required=True)
    prepare.add_argument("--passive", action="store_true", help="validate as a passive scene object")
    compose = ops.add_parser("compose")
    compose.add_argument("parent", type=Path)
    compose.add_argument("child", type=Path)
    compose.add_argument("--site", required=True)
    compose.add_argument("--name", required=True)
    compose.add_argument("--source-root", type=Path, required=True)
    compose.add_argument("--cache-root", type=Path, required=True)
    bind = ops.add_parser("bind-check", help="build tier: resolve a sensor binding on a robot instance and run its collision checks")
    bind.add_argument("request", type=Path, help="JSON: robot{pack,source_root,attachments}, sensor{pack,pack_sha256,source_root}, id, mode, body?, pose, stream?, range?, seed?")
    bind.add_argument("--cache-root", type=Path, required=True)
    generate = ops.add_parser("sensor-generate", help="build tier: procedural camera or LiDAR part packs from ars.procedural-camera.v1 / ars.procedural-lidar.v1 parameters")
    generate.add_argument("parameters", type=Path, nargs="+")
    generate.add_argument("--out", type=Path, required=True, help="parent directory; each pack is written to <out>/<id>")
    generate.add_argument("--cache-root", type=Path, required=True)
    tracker = ops.add_parser("ik-track")
    tracker.add_argument("manifest", type=Path)
    for key in ("recording", "bindings", "out"):
        tracker.add_argument("--" + key, type=Path, required=True)
    tracker.add_argument("--dataset", required=True)
    tracker.add_argument("--source-root", type=Path)
    tracker.add_argument("--cache-root", type=Path)
    inspect = ops.add_parser("inspect")
    inspect.add_argument("ir", type=Path)
    diff = ops.add_parser("diff")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    thumbnail = ops.add_parser("thumbnail")
    thumbnail.add_argument("entry")
    thumbnail.add_argument("output")


def dispatch(args):
    from ars.world.robots.model import RobotModelIR
    if args.operation == "search":
        from ars.world.robots.library.search import search
        return search(args.name, args.source_root, args.packs_root, args.cache_root)
    if args.operation == "import-urdf":
        from ars.world.robots.library.authoring import import_urdf
        return import_urdf(args.source, args.out, name=args.name, entry=args.entry, source_url=args.source_url, gains=args.gains)
    if args.operation == "assemble":
        if args.mount is None:
            from ars.world.robots.parts.compose import assemble_parts
            return assemble_parts(args.arm, args.gripper, args.out, name=args.name, repo=args.repo, source_root=args.source_root,
                                  cache_root=args.cache_root, reference_assets=args.reference_assets, instance=args.instance,
                                  parent_port=args.parent_port, child_port=args.child_port)
        from ars.world.robots.parts.compose import assemble
        return assemble(args.arm, args.gripper, args.mount, args.out, name=args.name,
                        source_root=args.source_root, cache_root=args.cache_root, reference_assets=args.reference_assets)
    if args.operation == "catalog":
        import tempfile
        from ars.world.robots.library.catalog import pack_catalog, render_catalog
        with tempfile.TemporaryDirectory() as cache:
            text = render_catalog(pack_catalog(Path.cwd(), args.cache_root or Path(cache)))
        if args.write is None: return {"markdown": text}
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_bytes(text.encode("utf-8"))
        return {"status": "WRITTEN", "path": str(args.write), "rows": len(text.splitlines()) - 6}
    if args.operation == "compose-tree":
        from ars.world.robots.parts.compose import compose_tree
        from ars.world.robots.parts.spec import read_spec
        return compose_tree(read_spec(args.spec), args.out, repo=args.repo, source_root=args.source_root, cache_root=args.cache_root, control_hz=args.control_hz)
    if args.operation == "fixture":
        from ars.world.robots.parts import fixtures
        if args.fixture_operation == "families":
            return {"tags": ["structure"], "families": fixtures.families()}
        if args.fixture_operation == "design":
            import json
            return fixtures.design(args.kind, json.loads(args.parameters.read_text(encoding="utf-8")), args.out, name=args.name)
        from ars.world.robots.parts.checks import fixture_checks
        from ars.world.assets.sources import digest
        rows = fixture_checks(args.manifest, seed=args.seed, samples=args.samples, repo=args.repo)
        return {"tags": ["structure"], "pack_sha256": digest(args.manifest), "checks": rows, "passed": all(r["passed"] is not False for r in rows)}
    if args.operation == "check":
        from ars.world.robots.parts.checks import static_checks
        from ars.world.assets.sources import digest
        from ars.world.robots.parts.controller_checks import controller_rows
        rows = static_checks(args.manifest, seed=args.seed, samples=args.samples, repo=args.repo) + controller_rows(args.manifest, args.repo)
        return {"tags": ["structure"], "pack_sha256": digest(args.manifest), "checks": rows, "passed": all(r["passed"] is not False for r in rows)}
    if args.operation == "controller":
        from ars.world.robots.parts.controller_checks import check_controller, recommended_modes, write_readme
        if args.manifest is None: return recommended_modes(args.repo, args.write)
        if args.write: write_readme(args.manifest, args.repo)
        result = check_controller(args.manifest, args.repo)
        if result is None: return {"status": "NO_RECORD", "manifest": str(args.manifest)}
        return {"status": "FAIL" if result["problems"] else "PASS", **result}
    if args.operation == "space":
        from ars.world.robots.parts.space import build_space
        return build_space(args.repo, args.source_root, args.cache_root,
                           args.out or args.repo / "content/robots/assembly_space.json",
                           only=args.only, root=args.root, arm=args.arm)
    if args.operation == "parts":
        from ars.world.robots.parts.registry import derive_all, validate_all
        if args.parts_operation == "validate":
            return validate_all(args.repo)
        if args.parts_operation in ("search", "tree", "graph"):
            import json
            import re
            from ars.world.robots.parts.index import build, query, subtree, graph
            index = build(args.repo, args.cache_root)
            if args.parts_operation == "tree":
                return {"tree": subtree(index, args.node, args.depth)}
            if args.parts_operation == "graph":
                return {"edges": graph(index, args.id, args.type, args.direction, args.transitive)}
            if args.query:
                q = json.loads(args.query.read_text(encoding="utf-8"))
            else:
                q = {"class": args.part_class, "where": [], "related": [], "limit": args.limit,
                     "include_unknown": args.include_unknown, "mounts_on": args.mounts_on}
                for text in args.where:
                    match = re.fullmatch(r"([^<>=!\s]+)\s*(>=|<=|!=|=|<|>|\bin\b|\bunder\b|\bexists\b|\bmissing\b)\s*(.*)", text)
                    if match is None:
                        raise ValueError("where must be <facet><op><value>")
                    facet, op, raw = match.groups()
                    item = {"facet": facet, "op": op}
                    if op not in ("exists", "missing"):
                        try:
                            item["value"] = json.loads(raw)
                        except json.JSONDecodeError:
                            item["value"] = raw
                    q["where"].append(item)
                for relation in args.related:
                    kind, node = relation.split(":", 1)
                    q["related"].append({"type": kind, "to": node})
                if args.used_by:
                    q["related"].append({"type": "used_by", "to": args.used_by})
            return query(index, q)
        return derive_all(args.repo, args.cache_root, args.pack)
    if args.operation == "list":
        from ars.world.robots.library.catalog import RobotCatalog
        return {"models": RobotCatalog(args.source_root).list()}
    if args.operation == "prepare":
        from ars.world.robots.manager import RobotManager
        prepared = RobotManager(args.source_root, args.cache_root).prepare(args.manifest, passive=args.passive)
        return {"status": "PREPARED", "ir": str(prepared.directory/"ir.json"), "sha256": prepared.ir.sha256,
                "capabilities": prepared.ir.capabilities}
    if args.operation == "compose":
        from ars.world.robots.manager import RobotManager
        manager = RobotManager(args.source_root, args.cache_root)
        prepared = manager.compose(manager.prepare(args.parent), manager.prepare(args.child), site=args.site, name=args.name)
        return {"status":"PREPARED", "ir":str(prepared.directory/"ir.json"), "sha256":prepared.ir.sha256}
    if args.operation == "bind-check":
        import json
        from ars.world.robots.parts.sensors.binding import check_request
        result = check_request(json.loads(args.request.read_text(encoding="utf-8")), args.cache_root)
        return {"status": "PASS" if result["passed"] else "REFUSED", **result}
    if args.operation == "sensor-generate":
        import json
        from ars.world.robots.parts.sensors.procedural import generate
        packs = {}
        for path in args.parameters:
            params = json.loads(path.read_text(encoding="utf-8"))
            result = generate(params, args.out / params["id"], cache_root=args.cache_root)
            packs[params["id"]] = {"pack": result["pack"], "contract": result["checks"]["contract"], "checks": result["checks"]["rows"]}
        return {"tags": ["structure"], "packs": packs, "contract": "PASS" if all(p["contract"] == "PASS" for p in packs.values()) else "FAIL"}
    if args.operation == "ik-track":
        from ars.world.robots.ik.track import track_file
        return track_file(args.manifest, args.recording, args.bindings, args.dataset, args.out,
                          source_root=args.source_root, cache_root=args.cache_root)
    if args.operation == "thumbnail":
        from ars.app.runtime.media.robot_thumbnail import render
        render(args.entry, args.output)
        return {"thumbnail": args.output}
    if args.operation == "inspect":
        return RobotModelIR.read(args.ir).to_dict()
    from ars.world.robots.manager import RobotManager
    return {"changes": RobotManager.diff(RobotModelIR.read(args.before), RobotModelIR.read(args.after))}
