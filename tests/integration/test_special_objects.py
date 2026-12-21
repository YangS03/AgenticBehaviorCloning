"""Special-object examples (examples/articulated/special-objects): each scripted contact interaction runs on CPU
through the ordinary Execution with its behaviour script and ends with the object_states its interaction.json expects
and, when it names one, with its Goal (base.tasks) holding on the last snapshot."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples' / 'articulated' / 'special-objects'


class SpecialObjectsTest(unittest.TestCase):
    def check(self, example):
        sys.path.insert(0, str(EXAMPLES))
        try:
            import special_objects
        finally:
            sys.path.remove(str(EXAMPLES))
        interaction = json.loads((EXAMPLES / example / 'interaction.json').read_text(encoding='utf-8'))
        expect = interaction['expect']
        with tempfile.TemporaryDirectory() as tmp:
            _, last, _ = special_objects.run(special_objects.build(example, Path(tmp) / example), 'cpu', 10)
        for name, (lower, upper) in expect.items():
            self.assertTrue(lower <= last['object_states'][name] <= upper, (name, last['object_states']))
        if 'goal' in interaction:
            from ars.base.tasks.definition import Goal
            from ars.base.tasks.goals import GoalEvaluator
            verdict = GoalEvaluator(Goal.parse(interaction['goal']))(last)
            self.assertTrue(verdict.success, (verdict.metrics, last.get('pieces'), last.get('object_states')))


for _example in sorted(p.parent.name for p in EXAMPLES.glob('*/interaction.json')):
    setattr(SpecialObjectsTest, 'test_' + _example.replace('-', '_'), lambda self, e=_example: self.check(e))


if __name__ == '__main__':
    unittest.main()
