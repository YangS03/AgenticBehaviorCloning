"""Ordered dict samples (published states) stored by key in one zip: ars.samples.v1.

header.json holds {schema, count, keys, columns} and, for an episode recorded with its applied control stream,
``control`` (base.records.control_stream, ars.control-stream.v1: control/ NPY entries that sample readers ignore). A key present in every sample whose values stack into one int or
float NumPy array is a column (<n>.npy, exact float64/int64). Every other key is <n>.json: [[index, value]] rows
written only where the value changes, [index] where the key disappears. Values that do not change are shared
between the samples read back.
"""
from functools import partial
import json
import pickle
import zipfile
import zlib

SCHEMA = 'ars.samples.v1'
_ABSENT = object()


class SampleColumns:
    """write_samples built one sample at a time: each key keeps only its change rows (references to the values, which
    must not change afterwards), so recording a long trial never stores unchanged values twice."""

    def __init__(self):
        self._chunks = {}
        self.count = 0
        self._keys = {}  # key -> [first index, change rows, previous value]

    def append(self, sample):
        number = self.count
        for key, value in sample.items():
            entry = self._keys.get(key)
            if entry is None:entry = self._keys[key] = [number, [], _ABSENT]
            if entry[2] is _ABSENT or value != entry[2]:entry[1].append([number, value])
            entry[2] = value
        for key, entry in self._keys.items():
            if entry[2] is not _ABSENT and key not in sample:
                entry[1].append([number])
                entry[2] = _ABSENT
        self.count += 1
        if self.count % 64 == 0:
            self._flush()

    def _flush(self):
        # In-process change rows only. External files always use the v1 NPY/JSON codec.
        for key, (_, rows, _) in self._keys.items():
            if rows:
                self._chunks.setdefault(key, []).append(zlib.compress(pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL), 1))
                rows.clear()

    def _blocks(self, key):
        for data in self._chunks.get(key, ()):
            yield pickle.loads(zlib.decompress(data))
        if self._keys[key][1]:yield self._keys[key][1]

    def samples(self, keys=None, late=()):
        """Yield the per-sample dicts, or only their `keys`, decoding one stretch at a time. The keys in `late` are decoded
        when a sample is first asked for them (sample[key], sample.get(key)), before the next one is taken."""
        cursors = {key: _Cursor(self._blocks(key)) for key in (self._keys if keys is None else keys) if key in self._keys}
        for i in range(self.count):
            row = _Sample((key, value) for key, cursor in cursors.items() if key not in late and (value := cursor(i)) is not _ABSENT)
            row.late = {key: partial(cursors[key], i) for key in late if key in cursors}
            yield row


class _Cursor:
    """The value of one column at a sample index, which must not decrease."""

    def __init__(self, blocks):
        self.rows, self.number, self.value = (row for block in blocks for row in block), -1, _ABSENT
        self.next = next(self.rows, None)

    def __call__(self, number):
        if number < self.number:raise ValueError('a recorded column is read forwards only')
        self.number = number
        while self.next is not None and self.next[0] <= number:
            self.value = self.next[1] if len(self.next) == 2 else _ABSENT
            self.next = next(self.rows, None)
        return self.value


class _Sample(dict):
    late = {}

    def __missing__(self, key):
        read = self.late.get(key)
        value = _ABSENT if read is None else read()
        if value is _ABSENT:raise KeyError(key)
        self[key] = value
        return value

    def get(self, key, default=None):
        try:return self[key]
        except KeyError:return default


def write_columns(path, recorded, control=None):
    """Write recorded SampleColumns as ars.samples.v1 (the bytes write_samples writes for the same samples). control:
    the episode's applied control stream (base.records.control_stream), stored as control/ entries."""
    import numpy as np
    keys = list(recorded._keys)

    def layout(key):
        if recorded._keys[key][0] != 0:return None
        dtype = shape = None
        for block in recorded._blocks(key):
            if any(len(row) == 1 for row in block):return None
            try:array = np.asarray([row[1] for row in block])
            except ValueError:return None  # ragged
            if array.dtype.kind not in 'fi' or (shape is not None and shape != array.shape[1:]):return None
            dtype = array.dtype if dtype is None else np.promote_types(dtype, array.dtype)
            shape = array.shape[1:]
        return dtype, shape

    columns = []
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for index, key in enumerate(keys):
            numeric = layout(key)
            if numeric:
                dtype, shape = numeric
                header = dict(descr=dtype.str, fortran_order=False, shape=(recorded.count, *shape))
                with archive.open(f'{index}.npy', 'w', force_zip64=True) as out:
                    np.lib.format.write_array_header_1_0(out, header)
                    raw, start = b"", 0
                    for block in recorded._blocks(key):
                        array = np.asarray([row[1] for row in block], dtype=dtype)
                        for (end, _), value in zip(block, array):
                            for _ in range(start, end):out.write(raw)
                            raw, start = value.tobytes(), end
                    for _ in range(start, recorded.count):out.write(raw)
                columns.append(key)
                continue
            with archive.open(f'{index}.json', 'w', force_zip64=True) as out:
                sep = b'['
                for block in recorded._blocks(key):
                    out.write(sep + json.dumps(block, separators=(',', ':')).encode()[1:-1])
                    sep = b','
                out.write(b']')
        header = dict(schema=SCHEMA, count=recorded.count, keys=keys, columns=columns)
        if control is not None:
            from ars.base.records.control_stream import write_entries
            header['control'] = write_entries(archive, control)
        archive.writestr('header.json', json.dumps(header))


def write_samples(path, samples):
    columns = SampleColumns()
    for sample in samples:columns.append(sample)
    write_columns(path, columns)


def read_samples(path, keys=None, *, array_keys=()):
    """Read selected columns. Dense columns named in `array_keys` retain NumPy storage."""
    import numpy as np
    with zipfile.ZipFile(path) as archive:
        header = json.loads(archive.read('header.json'))
        if header.get('schema') != SCHEMA:raise ValueError('unsupported samples schema')
        samples = [{} for _ in range(header['count'])]
        for index, key in enumerate(header['keys']):
            if keys is not None and key not in keys:
                continue
            if key in header['columns']:
                with archive.open(f'{index}.npy') as stream:
                    values = np.lib.format.read_array(stream, allow_pickle=False)
                if key not in array_keys:
                    values = values.tolist()
                for sample, value in zip(samples, values, strict=True):sample[key] = value
                continue
            rows = json.loads(archive.read(f'{index}.json'))
            for row, end in zip(rows, [r[0] for r in rows[1:]] + [len(samples)]):
                if len(row) == 2:
                    for sample in samples[row[0]:end]:sample[key] = row[1]
    return samples


def _continues(previous, current):
    return current.get('generation') == previous.get('generation') and current['time_s'] >= previous['time_s']


def timeline(samples, reset_gap_s=.25):
    """Video seconds of each sample (a list): accumulated ``time_s``; a reset (``resets``) adds the gap."""
    times = [0.]
    for previous, current in zip(samples, samples[1:]):
        times.append(times[-1] + (current['time_s'] - previous['time_s'] if _continues(previous, current) else reset_gap_s))
    return times


def resets(samples):
    """Indices of the samples that start after a reset: a generation change or time going back."""
    return [k for k in range(1, len(samples)) if not _continues(samples[k - 1], samples[k])]


def write_base_tracks(directory, stem, samples):
    """Write one world-frame track per recorded robot; legacy samples have no base fields."""
    import math
    from ars.base.records.artifacts import atomic_json
    tracks = {}
    for sample in samples:
        for robot in sample.get('model_robots', []):
            if 'base_pose' in robot and robot.get('base_mode') != 'fixed':
                tracks.setdefault(robot['instance'], []).append(dict(t_s=sample['time_s'], **robot['base_pose']))
    result = []
    for index, (name, rows) in enumerate(tracks.items()):
        path = directory / f'{stem}-base-{index}.json'
        atomic_json(path, {'schema': 'ars.base-track.v1', 'samples': rows})
        distance = sum(math.hypot(b['x']-a['x'], b['y']-a['y']) for a, b in zip(rows, rows[1:]))
        result.append(dict(robot=name, path=str(path), path_m=distance, start=rows[0], end=rows[-1]))
    return result


def write_recording(path, recorded, scene, config_sha256):
    """A recording ``ars video`` renders: ``path`` (``*-samples.npz``, write_columns of SampleColumns ``recorded``)
    and its ``*-scene.json`` link (ars.recording-scene.v1) to the scene file it was recorded on, used as is (no scene
    repository commit; app.runtime.media.recording.resolve_scene)."""
    import json
    from pathlib import Path
    path = Path(path)
    if not path.name.endswith('-samples.npz'):
        raise ValueError('samples file name must end in -samples.npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_columns(path, recorded)
    scene = Path(scene).resolve()
    link = dict(schema='ars.recording-scene.v1', config_sha256=config_sha256, definition=str(scene), source=str(scene.parent),
                commit=None, dirty=None, appearance=None)
    path.with_name(path.name.removesuffix('-samples.npz') + '-scene.json').write_text(json.dumps(link, indent=2) + '\n',
                                                                                   encoding='utf-8')
