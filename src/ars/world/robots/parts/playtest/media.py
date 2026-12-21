"""Fixed-camera physics videos and timestamp-aligned real/sim comparisons."""
import math

import av
import numpy as np
from PIL import Image, ImageDraw

from ars.base.project.media import Video


def contact_sheet(video, destination):
    with av.open(str(video)) as container:
        count = container.streams.video[0].frames
        wanted = set(np.linspace(0, max(0, count - 1), 12).astype(int))
        tiles = [frame.to_image() for i, frame in enumerate(container.decode(video=0)) if i in wanted]
    sheet = Image.new('RGB', (640 * 3, 240 * 4), '#eeeeee')
    for i, tile in enumerate(tiles):
        sheet.paste(tile.resize((640, 240)), ((i % 3) * 640, (i // 3) * 240))
    sheet.save(destination)


def timelapse(video, destination, seconds=15, fps=20):
    """Keep every k-th frame so the clip lasts at most `seconds`; refuses to write inside a robot pack."""
    from pathlib import Path
    dest = Path(destination).resolve()
    if any((p / 'manifest.json').is_file() or (p / 'part.json').is_file() or (p.name == 'robots' and p.parent.name == 'content') for p in dest.parents):
        raise ValueError(f'timelapse refuses to write inside a robot pack or content/robots: {dest}; pass an out-of-pack --out directory')
    with av.open(str(video)) as container:
        step = max(1, math.ceil(container.streams.video[0].frames / (seconds * fps)))
        clip = Video(destination, (960, 360), fps)
        for i, frame in enumerate(container.decode(video=0)):
            if i % step == 0:
                clip.write(frame.to_ndarray(format='rgb24'))
        clip.close()


class Recorder:
    def __init__(self, out, render_views):
        self.out = out
        self.render_views = render_views
        self.video = Video(out / 'front-side.mp4', (960, 360))
        self.next_time = 0.
        self.times = []

    def capture(self, time, phase):
        if time + 1e-9 < self.next_time:
            return
        views = []
        for name, rgb in zip(('front', 'side'), self.render_views()):
            frame = Image.fromarray(rgb)
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 480, 23), fill='black')
            draw.text((6, 5), f'{name} | {phase} | {time:.2f} s', fill='white')
            views.append(np.asarray(frame))
        self.video.write(np.concatenate(views, axis=1))
        self.times.append(float(time))
        self.next_time += 1 / self.video.fps

    def close(self):
        self.video.close()
        contact_sheet(self.out / 'front-side.mp4', self.out / 'contact-sheet.png')


def compare_video(sim_path, real_path, real_times, output):
    """Choose the nearest real exposure for each simulated presentation timestamp."""
    with av.open(str(real_path)) as real, av.open(str(sim_path)) as sim:
        frames = real.decode(video=0)
        previous = next(frames).to_image()
        following = next(frames, None)
        index = 0
        video = Video(output, (960, 360))
        for frame in sim.decode(video=0):
            time = float(frame.time)
            while following is not None and index + 1 < len(real_times) and real_times[index + 1] <= time:
                previous = following.to_image()
                following = next(frames, None)
                index += 1
            image = previous
            real_time = real_times[index]
            if following is not None and index + 1 < len(real_times):
                if abs(real_times[index + 1] - time) < abs(real_times[index] - time):
                    image = following.to_image()
                    real_time = real_times[index + 1]
            real_image = image.resize((480, 360))
            simulated = frame.to_image().crop((0, 0, 480, 360))
            combined = Image.new('RGB', (960, 360))
            combined.paste(real_image, (0, 0)); combined.paste(simulated, (480, 0))
            draw = ImageDraw.Draw(combined)
            draw.rectangle((0, 0, 480, 23), fill='black')
            draw.text((6, 5), f'real | t={real_time:.3f} s', fill='white')
            video.write(combined)
        video.close()
    contact_sheet(output, output.with_suffix('.png'))
