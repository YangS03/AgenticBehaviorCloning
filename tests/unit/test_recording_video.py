"""Recorded run -> video time mapping (app.runtime.media.recording)."""
import unittest

import numpy as np

from ars.app.runtime.media.recording import forgets_history, frame_indices, timeline


def samples(*rows):
    return [dict(generation=g, time_s=t) for g, t in rows]


class TimeMapping(unittest.TestCase):
    def test_history_is_dropped_at_cuts_and_before_stills(self):
        cuts = [5]
        self.assertFalse(forgets_history(None, 0, cuts))  # the first frame
        self.assertFalse(forgets_history(3, 4, cuts))
        self.assertTrue(forgets_history(4, 5, cuts))  # crosses the reset
        self.assertTrue(forgets_history(3, 7, cuts))
        self.assertFalse(forgets_history(5, 6, cuts))
        self.assertFalse(forgets_history(None, 6, cuts, still=True))  # a lone still has nothing to forget
        self.assertTrue(forgets_history(6, 6, [], still=True))  # after the video or another still

    def test_timeline_accumulates_and_gaps_resets(self):
        times = timeline(samples((0, 0.), (0, .1), (0, .3), (1, 0.), (1, .2), (1, .1)), reset_gap_s=.25)
        np.testing.assert_allclose(times, [0., .1, .3, .55, .75, 1.])  # new generation, then time going back

    def test_frames_show_newest_sample_at_or_before(self):
        times = np.array([0., .1, .3, .55])
        self.assertEqual(frame_indices(times, fps=10).tolist(), [0, 1, 1, 2, 2, 2])  # 0.5 s still shows the 0.3 s sample
        self.assertEqual(frame_indices(times, fps=10, speed=2.).tolist(), [0, 1, 2])  # 0, 0.2, 0.4 recorded s
        self.assertEqual(frame_indices(times, fps=10, start=.2, end=.4).tolist(), [1, 2, 2])


if __name__ == '__main__':
    unittest.main()
