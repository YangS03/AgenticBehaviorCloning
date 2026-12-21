"""The pen-letter writing Goal accepts the complete word and rejects a word with a stroke missing."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

from ars.base.tasks.definition import Goal, load_task
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.effects.common.writing.canvas import SurfaceCanvas
from ars.world.physics.effects.common.writing.readout import TargetMatcher, canvas_readout

EXAMPLE = Path(__file__).resolve().parents[2] / 'examples/soft-goods/pen-letter'


def _load(name: str):
    """Import an example module under its own name, so other examples' ``scene``/``run`` modules stay untouched."""
    before = {k: sys.modules.pop(k, None) for k in ('scene', 'run')}
    sys.path.insert(0, str(EXAMPLE))
    try:
        spec = importlib.util.spec_from_file_location(f'pen_letter_{name}', EXAMPLE / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(EXAMPLE))
        for k, v in before.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


class PenLetterTaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = _load('scene')
        cls.run_module = _load('run')
        cls.strokes = cls.run_module.smooth_ars_strokes(cls.scene.WRITE_BOX)
        cls.config = load_task(EXAMPLE / 'task_write_return.json').scene

    def _passes(self, strokes) -> tuple[bool, dict]:
        surface = self.config.writing.surfaces[0]
        w, h = self.scene.SHEET_W, self.scene.SHEET_H
        canvas = SurfaceCanvas(((0.0, 0.0), (w, h)), resolution=surface.resolution)
        for _, points in strokes:
            for (u0, v0), (u1, v1) in zip(points, points[1:]):
                canvas.deposit_stroke(u0 * w, v0 * h, u1 * w, v1 * h, 0.0017, 0.9, (0.0, 0.0, 0.2))
        row = canvas_readout(canvas, matcher=TargetMatcher(canvas, surface.target_pattern))
        goal = Goal.parse(self.scene.pen_letter_goals()['write'])
        goal.bind(self.config)
        return bool(GoalEvaluator(goal)({'surface_canvas': {'letter_canvas': row}}).success), row

    def test_complete_word_passes(self):
        ok, row = self._passes(self.strokes)
        self.assertTrue(ok, row)

    def test_any_missing_stroke_fails(self):
        self.assertEqual(len(self.strokes), 7)
        for name, _ in self.strokes:
            with self.subTest(missing=name):
                ok, row = self._passes([s for s in self.strokes if s[0] != name])
                self.assertFalse(ok, row)

    def test_scribble_over_the_letters_fails(self):
        u0, v0, u1, v1 = self.scene.WRITE_BOX
        rows = [v0 + (v1 - v0) * i / 40 for i in range(41)]
        ok, row = self._passes([*self.strokes, ('scribble', [(u, v) for i, v in enumerate(rows)
                                                             for u in ((u0, u1) if i % 2 else (u1, u0))])])
        self.assertFalse(ok, row)

    def test_committed_task_uses_the_same_goal(self):
        task = json.loads((EXAMPLE / 'task_write_return.json').read_text(encoding='utf-8'))
        write = self.scene.pen_letter_goals()['write']
        self.assertEqual(task['goal']['of'][1]['of'][0], json.loads(json.dumps(write)))


if __name__ == '__main__':
    unittest.main()
