"""Study task loading and policy-driven experts."""
import asyncio
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.tasks.definition import load_task

BENCHMARK = Path(__file__).resolve().parents[2] / 'examples/benchmark'
STUDY = BENCHMARK / 'study'


class StudyTasks(unittest.TestCase):
    def test_tasks_load(self):
        # Every benchmark task loads: its scene hash matches the scene file it names, whatever edits that scene.
        tasks = sorted(BENCHMARK.rglob('task.json'))
        self.assertTrue({f'study/{name}/task.json' for name in ('bulb', 'lipstick', 'laptop', 'card', 'coin')}
                        <= {path.relative_to(BENCHMARK).as_posix() for path in tasks})
        for path in tasks:
            with self.subTest(task=path.relative_to(BENCHMARK).as_posix()):
                task = load_task(path)
                self.assertTrue(task.instructions)

    def test_physical_experts(self):
        spec = importlib.util.spec_from_file_location('study_expert', STUDY / 'run.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']) as tmp:
            device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
            for name in ('laptop', 'card', 'coin', 'lipstick', 'bulb'):
                with self.subTest(task=name):
                    result = asyncio.run(runner.episode(STUDY / name, device, Path(tmp) / (name+'.json')))
                    self.assertTrue(result['success'], result)
                    self.assertFalse(result['start_state']['fallback'], result['start_state'])
                    self.assertEqual(result['start_state']['seed'], load_task(STUDY / name / 'task.json').seed)
