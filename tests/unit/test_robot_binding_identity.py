"""Robot bindings enter the scene checkpoint identity through asdict + json, so every field must stay JSON data."""
from dataclasses import asdict
import json
from types import SimpleNamespace
import unittest

from ars.world.robots.adapters.newton import _render_srgb
from ars.world.robots.model import CompiledRobotBinding


class RobotBindingIdentity(unittest.TestCase):
    def test_binding_with_display_colours_serialises(self):
        ir = SimpleNamespace(geometries=[{'rgba': [.9, .1, .1, 1.], 'matid': -1}], resources={'materials': []})
        owned = [3, 1]  # the shapes of arm in world 0 (bind groups them by instance and world)
        colors = {1: [.9, .1, .1], 2: [.9, .1, .1], 3: [.5, .5, .5], 5: [.9, .1, .1]}
        srgb = _render_srgb(owned, colors, ir)
        self.assertEqual(srgb, (1,))
        binding = CompiledRobotBinding(instance='arm', model_sha256='0' * 64, source={}, coordinates={}, dofs={},
                                       actuators={}, ranges={}, initial_controls={}, sites={}, capabilities=(),
                                       render_materials={1: {'rgba': [.9, .1, .1, 1.]}}, render_srgb=srgb)
        record = json.loads(json.dumps(asdict(binding)))
        self.assertEqual(record['render_srgb'], [1])


if __name__ == '__main__':
    unittest.main()
