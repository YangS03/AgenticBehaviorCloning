import json
import unittest
from pathlib import Path

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.effects.uipc.elastic_loop import lengths


class ElasticLoopTest(unittest.TestCase):
    def test_closed_path_and_material(self):
        scene = Path(__file__).resolve().parents[2] / 'examples/soft-goods/elastic-loop/scene.json'
        from ars.front.agent_terminal.tools.cloth import uipc_cloths
        raw = json.loads(scene.read_text())
        settings, report = uipc_cloths([], scene.parent, raw['cloth_uipc'])
        config = SceneConfig.from_dict({**raw, 'cloth_uipc': settings})
        self.assertEqual(report['particles'], len(config.cloth_uipc.elastic_loops[0].nodes))
        self.assertEqual(config, SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))))
        loop = config.cloth_uipc.elastic_loops[0]
        path = np.array([[0., 0, 0], [.03, 0, 0], [.03, .04, 0]])
        np.testing.assert_allclose(lengths(path), [.03, .04, .05])
        self.assertAlmostEqual(loop.young * np.pi * loop.radius**2, 3.23584043)
