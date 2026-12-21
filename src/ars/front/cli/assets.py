"""`ars assets`: the object contract check, the drop checks, the pack wrapper and the asset library installer."""
import argparse
import json
from pathlib import Path
import sys


def add_parser(commands):
    assets = commands.add_parser("assets", help="build-mode asset contract check and pack wrapper")
    asset_ops = assets.add_subparsers(dest="operation", required=True)
    asset_check = asset_ops.add_parser("check", help="check one object against the ARS-readable contract")
    asset_check.add_argument("root", type=Path, help="scene-root-shaped directory holding the object")
    asset_check.add_argument("entry", help="entry MJCF relative to root, e.g. pot/pot.xml")
    asset_check.add_argument("--pack", help="pack manifest relative to root, e.g. packs/pot/manifest.json")
    asset_check.add_argument("--initial-joints", type=json.loads, help="named initial joint positions as JSON")
    asset_check.add_argument("--load", action=argparse.BooleanOptionalAction, default=True,
                             help="run ARS prepare and the Newton import (worker env; default on)")
    check_drop = asset_ops.add_parser("drop-check", help="drop and rest one scene object on a flat floor")
    check_drop.add_argument("directory", type=Path)
    check_drop.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    check_drop.add_argument("--no-timing", action="store_true", help="run correctness checks only")
    check_drop.add_argument("--drops", type=int, default=8)
    check_drop.add_argument("--seed", type=int, default=0)
    drop = asset_ops.add_parser("drop-probe", help="sample sphere drops on a stationary packed mesh")
    drop.add_argument("entry", type=Path)
    drop.add_argument("--radius", type=float, required=True)
    drop.add_argument("--point", type=float, nargs=4, action="append", required=True,
                      metavar=("X", "Y", "START_Z", "INNER_Z"))
    asset_pack = asset_ops.add_parser("pack", help="build one object (primitives, OBJ/STL folder, MJCF folder, import)")
    asset_pack.add_argument("spec", type=Path, help="JSON spec file {kind, ...}")
    asset_pack.add_argument("--name", required=True)
    asset_pack.add_argument("--out", type=Path, required=True, help="empty output directory (scene-root layout)")
    asset_pack.add_argument("--check", action="store_true", help="run the contract check (with --load) on the result")
    library = asset_ops.add_parser("library", help="the asset library searched by the agent")
    library_install = library.add_subparsers(dest="library_operation", required=True).add_parser(
        "install", help="download, check and unpack the public asset library, and set asset_library")
    library_install.add_argument("--source", type=lambda text: [s.strip() for s in text.split(",") if s.strip()],
                                 help="comma-separated: simready, usdcraft, artvip; non-commercial: geniesim, robowild "
                                      "(default: the first three, 23 GB, after a confirmation)")
    library_install.add_argument("--to", type=Path, help="library directory (default: the installed library, else ~/.ars/assets)")
    library_install.add_argument("--yes", action="store_true", help="install the default sources without asking")
    library_install.add_argument("--replace-setting", action="store_true", help="replace an existing asset_library setting")


def dispatch(args):
    from contextlib import redirect_stdout
    if args.operation == "library":
        from ars.world.assets.library.install import install
        return {"status": "PASS", **install(args.source, args.to, yes=args.yes, replace_setting=args.replace_setting)}
    from ars.app.evaluation.assets import contract
    if args.operation == "check":
        with redirect_stdout(sys.stderr):  # the load step imports Warp, whose banner would precede the JSON
            result = contract.check(args.root, args.entry, pack=args.pack, load=args.load,
                                    initial_joints=args.initial_joints)
    elif args.operation == "drop-check":
        from ars.app.evaluation.assets.drop_check import check
        with redirect_stdout(sys.stderr):
            result = check(args.directory, device=args.device, drops=args.drops, seed=args.seed, timing=not args.no_timing)
    elif args.operation == "drop-probe":
        from ars.app.evaluation.assets.drop_probe import probe
        result = {"samples": probe(args.entry, args.radius, args.point)}
    else:
        from ars.world.assets.build.pack import build
        result = build(args.out, args.name, json.loads(args.spec.read_text(encoding="utf-8")))
        if args.check:
            with redirect_stdout(sys.stderr):
                result["check"] = contract.check(args.out, result["entry"], pack=result["pack"])
            result["check"]["warnings"] += result.get("warnings", [])
            result["ok"] = result["check"]["ok"]
    result["status"] = "PASS" if result.get("ok", True) else "FAIL"
    return result
