from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
from ars.base.records.samples import SampleColumns, read_samples, write_samples


class Samples(unittest.TestCase):
    def test_dense_particle_recording_for_render(self):
        import numpy as np
        frames = [dict(step=i, particle_q=[[0., float(i), 1.]]) for i in range(4)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'samples.npz'
            write_samples(path, frames)
            decoded = read_samples(path, array_keys=('particle_q',))
            self.assertEqual(read_samples(path), frames)
        for sample, frame in zip(decoded, frames, strict=True):
            self.assertIsInstance(sample['particle_q'], np.ndarray)
            np.testing.assert_array_equal(sample['particle_q'], frame['particle_q'])
            self.assertEqual(sample['step'], frame['step'])

    def test_round_trip(self):
        samples = [dict(step=i, time_s=i/60, body_names=['a', 'b'], body_q=[[0.1*i, 0., 1., 0., 0., 0., 1.]]*2,
                        particle_q=[[0., 0., 0.]]*(i+1), valid=i != 1, usage={'tokens': {'1': i//2}})
                   for i in range(137)]
        for i, sample in enumerate(samples):
            sample['hold'] = i // 80
            sample['late_ragged'] = [i] if i < 128 else [i, i]
        samples[2]['paced_step'] = True
        del samples[3]['valid']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'samples.npz'
            write_samples(path, samples)
            self.assertEqual(read_samples(path), samples)
            self.assertEqual(read_samples(path, ['hold']), [dict(hold=i // 80) for i in range(137)])

    def test_late_columns_are_decoded_only_when_read(self):
        columns = SampleColumns()
        frames = [dict(step=i, particle_q=[[float(i // 3)]*3]) for i in range(200)]
        for i, frame in enumerate(frames):
            if i == 150:del frame['particle_q']
            columns.append(frame)
        self.assertEqual(list(columns.samples()), frames)
        self.assertEqual(list(columns.samples(('step', 'none'))), [dict(step=i) for i in range(200)])
        with patch('ars.base.records.samples.pickle.loads', wraps=pickle.loads) as loads:
            for i, sample in enumerate(columns.samples(late=('particle_q', 'none'))):
                self.assertNotIn('particle_q', sample)
                self.assertIsNone(sample.get('none'))
                if i in (0, 70, 71):
                    self.assertEqual(sample['particle_q'], frames[i]['particle_q'])
            self.assertEqual(loads.call_count, 3 + 2)   # every block of step, and two of particle_q
        rows = columns.samples(late=('particle_q',))
        old, new = next(rows), [next(rows) for _ in range(150)][-1]
        self.assertIsNone(new.get('particle_q'))
        with self.assertRaisesRegex(ValueError, 'forwards'):
            old['particle_q']

    def test_numpy_float64_survives_flush(self):
        import numpy as np
        samples = [dict(step=i, model_robots=[dict(base_odometry=dict(x=np.float64(0.1 * i), y=np.float64(-0.2 * i)))])
                   for i in range(70)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'samples.npz'
            write_samples(path, samples)
            loaded = read_samples(path)
            self.assertEqual(len(loaded), 70)
            self.assertAlmostEqual(loaded[-1]['model_robots'][0]['base_odometry']['x'], 6.9)


if __name__ == '__main__':
    unittest.main()
