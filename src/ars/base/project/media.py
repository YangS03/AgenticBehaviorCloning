"""Project videos: the H.264 writer that recordings, playtests and examples use (Video), and the copy of a plan's
source video that recon and scene packs carry (the original resolution and frame rate in a more efficient codec;
lossy is fine when it looks the same). The original stays in the experiment data store; plan.json
keeps its sha256, which TRC-01 and the trial binding check."""
from fractions import Fraction
import hashlib
import io
import time

from ars.base.process.watched import emit_progress

import av
import numpy as np

SCHEMA = "ars.plan-video.v1"
CODEC = "libsvtav1"  # AV1: PyAV's own FFmpeg encodes it (SVT-AV1) and decodes it (dav1d) on every ARS host
CRF = 38      # lathe 1080p: 183 MB H.264 -> 30 MB, luma PSNR 38.3 dB, SSIM 0.960
PRESET = "6"


class Video:
    def __init__(self, path, size, fps=10, *, crf=22, preset='fast'):
        self.container = av.open(str(path), mode='w')
        self.stream = self.container.add_stream('libx264', rate=fps)
        self.stream.width, self.stream.height = size
        self.stream.pix_fmt = 'yuv420p'
        self.stream.options = {'crf': str(crf), 'preset': preset}
        self.fps = fps
        self.count = 0

    def write(self, rgb):
        """Append one frame: an RGB array, or an av.VideoFrame (e.g. yuv420p) encoded as it is."""
        frame = rgb if isinstance(rgb, av.VideoFrame) else av.VideoFrame.from_ndarray(np.asarray(rgb), format='rgb24')
        frame.pts = self.count
        frame.time_base = Fraction(1, self.fps)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.count += 1

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def frame_times(path):
    """Presentation times (Fraction seconds from the first frame) of every frame of a video file, indexed by frame
    number as rec `video frames` numbers them (decode order of presentation), read from the demuxed packets without
    decoding a picture. Packets an MP4 edit list discards are skipped, as decoding drops them; no frames (or no video stream): []."""
    with av.open(str(path)) as container:
        if not container.streams.video:  # an MP4 written without frames keeps no video stream
            return []
        stream = container.streams.video[0]
        stamps = sorted(p.pts * p.time_base for p in container.demux(stream)
                        if p.pts is not None and p.size and not p.is_discard)
    return [t - stamps[0] for t in stamps]


def _describe(container, data):
    stream = container.streams.video[0]
    rate = stream.average_rate
    return dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), width=stream.codec_context.width,
                height=stream.codec_context.height, fps=float(rate) if rate else None, frames=stream.frames,
                codec=stream.codec_context.codec.canonical_name,
                duration_s=float(stream.duration * stream.time_base) if stream.duration else None)


def video_copy(data, *, codec=CODEC, crf=CRF, preset=PRESET):
    """(bytes, info) for a source video: every frame at its own size and timestamp re-encoded with `codec` into MP4
    (no audio). info (ars.plan-video.v1) gives `source` and `copy` (sha256, bytes, width, height, fps, frames, codec,
    duration_s; the copy also crf). The source bytes are kept as the copy when the encode is not smaller or the bytes
    are not a video PyAV can read."""
    try:
        source = av.open(io.BytesIO(data))
    except av.FFmpegError:
        original = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        return data, dict(schema=SCHEMA, source=original, copy=dict(original, crf=None))
    with source:
        original = _describe(source, data)
        stream = source.streams.video[0]
        stream.thread_type = "AUTO"
        buffer = io.BytesIO()
        with av.open(buffer, "w", format="mp4") as sink:
            out = sink.add_stream(codec, rate=stream.average_rate)
            out.width, out.height, out.pix_fmt = original["width"], original["height"], "yuv420p"
            out.time_base = out.codec_context.time_base = stream.time_base  # keep every source timestamp exactly
            out.options = {"crf": str(crf), "preset": str(preset)}
            started = last_report = time.monotonic()
            total = original['frames'] or None
            emit_progress('plan/video-encode', 0, total, started)
            count = 0
            for count, frame in enumerate(source.decode(stream), 1):
                picture = frame.reformat(format="yuv420p")
                picture.pts, picture.time_base = frame.pts, frame.time_base
                sink.mux(out.encode(picture))
                if time.monotonic() - last_report >= 1:
                    emit_progress('plan/video-encode', count, total, started)
                    last_report = time.monotonic()
            sink.mux(out.encode())
            emit_progress('plan/video-encode', count, total, started)
    copied = buffer.getvalue()
    if len(copied) >= len(data):
        return data, dict(schema=SCHEMA, source=original, copy=dict(original, crf=None))
    with av.open(io.BytesIO(copied)) as check:
        info = _describe(check, copied)
    return copied, dict(schema=SCHEMA, source=original, copy=dict(info, crf=crf, preset=str(preset)))
