"""The final video's tiled overview (scene_tools.final_video.compose_tile): every camera video scaled into its grid
cell, centred, labelled with its id; a camera that ends early holds its last frame; the tile has the longest video's
frame count. Small synthetic videos, CPU only."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from ars.agent_workflows_verified.scene_tools import final_video
from ars.base.project.media import Video


def solid(path, size, colours):
    writer = Video(path, size, 30, crf=0, preset='ultrafast')
    for colour in colours:
        writer.write(np.full((size[1], size[0], 3), colour, dtype=np.uint8))
    writer.close()


class Tile(unittest.TestCase):
    def test_cells_layout_labels_and_held_last_frame(self):
        import av
        settings = dict(final_video.SETTINGS, tile=dict(size=(320, 180), encoder=dict(crf=0, preset='ultrafast')))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            videos = [tmp/'wide.mp4', tmp/'square.mp4', tmp/'short.mp4']
            solid(videos[0], (320, 180), [(200, 40, 40)] * 6)
            solid(videos[1], (120, 120), [(40, 200, 40)] * 6)
            solid(videos[2], (160, 120), [(40, 40, 200), (230, 230, 30)])  # ends after two frames
            out = tmp/'tile.mp4'
            final_video.compose_tile(videos, ['wide', 'square', 'short'], out, Video, settings)
            with av.open(str(out)) as container:
                frames = [frame.to_ndarray(format='rgb24').astype(int) for frame in container.decode(video=0)]
        self.assertEqual(len(frames), 6)  # the longest video
        self.assertEqual(frames[0].shape, (180, 320, 3))
        last = frames[-1]
        near = lambda pixel, colour: np.abs(pixel - colour).max() <= 12  # yuv420p rounding
        self.assertTrue(near(last[90, 100], (200, 40, 40)))  # wide view on the left
        self.assertTrue(near(last[60, 280], (40, 200, 40)))  # square at top right
        self.assertTrue(near(last[4, 280], (0, 0, 0)))  # letterbox inside its cell
        self.assertTrue(near(last[150, 280], (230, 230, 30)))  # short view holds its last frame
        self.assertTrue(near(frames[0][150, 280], (40, 40, 200)))
        label = last[26:48, 4:60]
        self.assertGreater((label.min(axis=2) > 200).sum(), 20)
        self.assertGreater((label.max(axis=2) < 50).sum(), 20)


if __name__ == '__main__':
    unittest.main()
