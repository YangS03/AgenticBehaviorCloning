"""A cold CUDA start with the kernel helper gives the states of a cold start without it, bit for bit."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_REPO = Path(__file__).resolve().parents[2]
_START = '''
import hashlib, json, sys, time
from pathlib import Path
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.world.scene import kernel_helper
begin = kernel_helper._Assist.start


def start_and_let_the_helper_deliver(assist, device):
    begin(assist, device)
    end = time.monotonic() + 500
    while assist.process and assist.process.poll() is None and not list(Path(assist.claims).glob('*.done')):
        assert time.monotonic() < end, 'the helper compiled nothing'
        time.sleep(.01)


# On a busy host too: the helper starts without idle cores, and the start waits for its first module.
kernel_helper.free_cores = lambda: 3
kernel_helper._Assist.start = start_and_let_the_helper_deliver
config, _ = load_project(Path(sys.argv[1]))
execution = compile_scene(config, device=sys.argv[2], use_cuda_graph=True, cache=Path(sys.argv[3]))
hashes = []
for steps in (0, 1, 100):
    if steps:
        execution.step(steps)
    digest = hashlib.sha256()
    for name in ('body_q', 'body_qd'):
        digest.update(getattr(execution.state_0, name).numpy().tobytes())
    hashes.append(digest.hexdigest())
execution.close()
print('HASHES ' + json.dumps(hashes))
'''


def _cold_start(cache, device, helper, scratch):
    env = dict(os.environ, ARS_KERNEL_HELPER=helper, TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    env.pop('ARS_SHARED_KERNEL_CACHE', None)
    run = subprocess.run([sys.executable, '-B', '-c', _START, str(_REPO / 'tests/fixtures/drop.json'), device, str(cache)],
                         env=env, cwd=_REPO, capture_output=True, text=True, timeout=1500)
    line = next((row for row in run.stdout.splitlines() if row.startswith('HASHES ')), None)
    if run.returncode or line is None:
        raise AssertionError(run.stdout[-2000:] + run.stderr[-4000:])
    return json.loads(line[7:]), run.stderr


class KernelHelperCuda(unittest.TestCase):
    def test_same_states_as_without_helper(self):
        import warp as wp
        from ars.world.scene import kernel_helper
        device = os.environ.get('ARS_TEST_DEVICE', 'cuda:0')
        if not device.startswith('cuda') or not wp.is_cuda_available():
            self.skipTest('CUDA required')
        if not kernel_helper.worker_count(2, 3, kernel_helper.free_memory(),
                                          wp.get_device(device).free_memory):
            self.skipTest('no free memory for the helper')
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            scratch = Path(tmp, 't')
            scratch.mkdir()
            alone, _ = _cold_start(Path(tmp, 'alone'), device, '0', scratch)
            # A long cache path: the CUDA compiler refuses long paths for its temporary files.
            helped, log = _cold_start(Path(tmp, 'helped' + 120 * 'x'), device, '2', scratch)
            self.assertEqual(alone, helped)
            own = int(re.search(r'(\d+) modules compiled by the start, the others by the helper', log)[1])
            self.assertLess(own, len(list(Path(tmp).glob('helped*/**/*.ptx'))))
            self.assertNotIn('ended early', log)
            self.assertEqual(list(scratch.glob('ars-kernels-*')), [])


if __name__ == '__main__':
    unittest.main()
