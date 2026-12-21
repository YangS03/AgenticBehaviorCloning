"""Playtest scenario list, report writing and the collision coverage a playtest records
(bounds and judging rules: ars.base.contracts.robots.acceptance)."""
import json
from pathlib import Path

SCENARIOS = ('sweep', 'hold', 'grasp', 'payload', 'push', 'rollout')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def pack_coverage(manifest, cache, *, repo=None):
    from ars.world.robots.parts.collision_coverage import collision_coverage
    from ars.world.robots.parts.compose import prepare_pack

    prepared = prepare_pack(manifest, repo=repo, cache_root=cache, reference_assets=True)
    path = Path(manifest)
    hand = (path if path.is_dir() else path.parent) / 'hand.json'
    pads = json.loads(hand.read_bytes()).get('contact_pads') if hand.is_file() else None
    return collision_coverage(prepared.xml, prepared.ir.semantics.get('collision_exempt'), pads)
