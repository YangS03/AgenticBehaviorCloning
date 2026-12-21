import json
import asyncio
import tempfile
import unittest
from pathlib import Path
from ars.base.contracts.world_frame import planar_base_state
from ars.base.records.samples import read_samples
from test_trial import TrialEnd, sample


class BaseTracks(unittest.TestCase):
    def test_sample_and_track_use_moving_chassis_origin(self):
        import math
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            samples = []
            for step, x in enumerate((1., 1.25)):
                # Rotated about z; COM offset +x in the body gives +y in the world.
                state = planar_base_state((x, 2., 0., 0., 0., math.sqrt(.5), math.sqrt(.5)),
                                          (-.1, 0., 0., 0., 0., 1.), (.1, 0., 0.))
                self.assertAlmostEqual(state["base_twist"]["vx_m_s"], 0.)
                self.assertAlmostEqual(state["base_pose"]["yaw_deg"], 90.)
                samples.append(dict(sample(step), time_s=.5*step, model_robots=[dict(instance="robot", **state)]))
            from ars.front.editor.episode import Episode
            from unittest.mock import AsyncMock
            episode = Episode(None, pause=AsyncMock(), broadcast=AsyncMock())
            episode.id, episode.directory, episode.sample = 'trial', path, samples[-1]
            (path/'episode-trial-task.json').write_text('{}', encoding='utf-8')  # every episode has its task file (outcome task_sha256)
            episode.record_samples, episode.watch = True, TrialEnd(episode, samples)
            asyncio.run(episode.finish('succeeded', 'success', None, {}))
            recorded = read_samples(path/'episode-trial-samples.npz')
            self.assertEqual([{k: v for k, v in s.items() if k != 'usage'} for s in recorded], samples)
            outcome = json.loads((path/'episode-trial-outcome.json').read_bytes())
            track, = outcome['base_tracks']
            self.assertEqual(track["path_m"], .25)
            artifact = json.loads(Path(track["path"]).read_bytes())
            self.assertEqual(artifact["schema"], "ars.base-track.v1")
            self.assertEqual(artifact["samples"], [track["start"], track["end"]])
