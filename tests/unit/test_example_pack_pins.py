"""Every pack an example scene still pins by sha256 (objects, sensor bindings) is the file it names, so an edit of
such a pack re-pins its scenes. Robots name their pack only: a robot pack edit needs no scene change. Every scene reads
a shipped pack from the source that pack declares."""
import json
import unittest
from pathlib import Path
from ars.world.assets.sources import digest
from ars.world.robots.library.catalog import pack_source_root

ROOT = Path(__file__).resolve().parents[2]


def packs(value):
    if isinstance(value, dict):
        if isinstance(value.get('pack'), str) and isinstance(value.get('source_root'), str):
            yield value
        value = list(value.values())
    for item in value if isinstance(value, list) else ():
        yield from packs(item)


def pins(value):
    if isinstance(value, dict):
        if 'pack_sha256' in value:
            yield value
        for item in value.values():
            yield from pins(item)
    elif isinstance(value, list):
        for item in value:
            yield from pins(item)


class ExamplePackPins(unittest.TestCase):
    def test_pinned_packs_match(self):
        stale = [f"{path.relative_to(ROOT).as_posix()}: {pin['pack']}"
                 for path in sorted((ROOT / 'examples').rglob('*.json'))
                 for pin in pins(json.loads(path.read_text(encoding='utf-8')))
                 if digest(path.parent / pin['pack']) != pin['pack_sha256']]
        self.assertEqual(stale, [])

    def test_robots_pin_no_pack(self):
        pinned = [f"{path.relative_to(ROOT).as_posix()}: {robot.get('name')}"
                  for path in sorted((ROOT / 'examples').rglob('*.json'))
                  for data in [json.loads(path.read_text(encoding='utf-8'))] if isinstance(data, dict)
                  for robot in data.get('robots', []) if isinstance(robot, dict)
                  if 'pack_sha256' in robot or any('pack_sha256' in a for a in robot.get('attachments', []))]
        self.assertEqual(pinned, [])

    def test_packs_load_from_the_source_they_declare(self):
        library, wrong = ROOT / 'content', []
        for path in sorted((ROOT / 'examples').rglob('*.json')):
            for row in packs(json.loads(path.read_text(encoding='utf-8'))):
                pack = (path.parent / row['pack']).resolve()
                if not pack.is_relative_to(library):
                    continue  # a pack the example builds when it runs, or carries itself
                problem = 'no such pack'
                if pack.is_file():
                    source = pack_source_root(pack, repo=ROOT)
                    if (path.parent / row['source_root']).resolve() == source.resolve():
                        continue
                    problem = f'source_root is not {source.relative_to(ROOT).as_posix()}'
                wrong.append(f"{path.relative_to(ROOT).as_posix()}: {row.get('name')}: {problem}")
        self.assertEqual(wrong, [])


if __name__ == '__main__':
    unittest.main()
