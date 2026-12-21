"""Soft-body behaviour on the VBD tet path (capability 3.2.2.1, SceneConfig.softs; examples/soft-goods/deformables/sponge)."""
import os
from pathlib import Path
import unittest

import numpy as np

from ars.app.runtime.session.commands import CommandService
from ars.base.project.loading import load_project
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
SPONGE = ROOT / 'examples/soft-goods/deformables/sponge'


def tet_volumes(ex, points):
    tets = ex.model.tet_indices.numpy()
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    return np.einsum('ij,ij->i', np.cross(b - a, c - a), d - a) / 6


def height(ex):
    z = ex.state_0.particle_q.numpy()[:, 2]
    return float(z.max() - z.min())


class Commands:
    def __init__(self, ex, context):
        self.ex, self.service, self.sequence = ex, CommandService(ex, context), 0

    def command(self, name, payload):
        self.sequence += 1
        result = self.service.execute(dict(schema='ars.command.v2', request_id=f'req{self.sequence}',
                                           generation=self.ex.generation, name=name, payload=payload))
        if result['status'] != 'APPLIED':
            raise AssertionError(result)

    def action(self, name, **payload):
        tx, action = f'op{self.sequence}', dict(name=name, payload=dict(entity='sponge', set='top', **payload))
        self.command('interaction_begin', dict(transaction_id=tx, action=action))
        self.command('interaction_update', dict(transaction_id=tx, sequence=0, action=action))
        self.command('interaction_end', dict(transaction_id=tx))


def measure(device, context, compression=True):
    """Soft-body measurements used by the tests (also run by hand to re-derive the bands)."""
    out = {}
    config = load_project(SPONGE / 'scene.json')[0]
    ex = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    try:
        p0 = ex.state_0.particle_q.numpy().copy()
        v0 = tet_volumes(ex, p0)
        ex.step(50)
        p, v = ex.state_0.particle_q.numpy(), ex.state_0.particle_qd.numpy()
        vol = tet_volumes(ex, p)
        out['drop'] = dict(finite=bool(np.isfinite(p).all()), radius=float(config.softs[0].particle_radius),
                           min_z=float(p[:, 2].min()),
                           extent_change=float(np.abs((p.max(0) - p.min(0)) / (p0.max(0) - p0.min(0)) - 1).max()),
                           min_tet_volume_ratio=float((vol / v0).min()),
                           volume_change=float(abs(vol.sum() / v0.sum() - 1)),
                           speed_max=float(np.abs(v).max()))
    finally:
        ex.close()
    if not compression:
        return out
    config = load_project(SPONGE / 'compression.json')[0]
    ex = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache, checkpoints=True)
    try:
        commands = Commands(ex, context)
        h0 = height(ex)
        commands.action('pin_particles')
        pose = [float(x) for x in ex.particle_boundary('inspect', 'sponge', 'top')['pose']]
        pose[2] -= .2 * h0
        commands.action('move_particles', position=pose[:3], quaternion=pose[3:], steps=20)
        ex.step(20)
        held = ex.capture_checkpoint()
        out['compression'] = dict(held=height(ex) / h0)
        commands.action('release_particles')
        ex.step(1)
        out['compression']['released_1'] = height(ex) / h0
        ex.step(19)
        out['compression']['released_20'] = height(ex) / h0
        ex.step(80)
        p, rest = ex.state_0.particle_q.numpy(), ex.model.particle_q.numpy()
        out['compression'].update(released_100=height(ex) / h0, finite=bool(np.isfinite(p).all()),
                                  min_tet_volume_ratio=float((tet_volumes(ex, p) / tet_volumes(ex, rest)).min()))
        ex.restore_checkpoint(held)
        ex.step(20)
        out['compression']['still_pinned_20'] = height(ex) / h0
    finally:
        ex.close()
    return out


class SoftBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = RunContext.create(task_id='soft-behaviour', candidate_commit='0' * 40, repository=ROOT)
        cls.m = measure(DEVICE, context, compression=False)

    def test_dropped_sponge_rests_on_ground_without_penetration(self):
        d = self.m['drop']
        self.assertTrue(d['finite'], d)
        # Lowest node measured at radius - 0.006 mm (1.9944 mm, contact with the ground at z = 0). Allowed: 0.1 mm into
        # the ground, and at most 0.5 mm above contact (it must land, not hover).
        self.assertGreater(d['min_z'], d['radius'] - 1e-4, d)
        self.assertLess(d['min_z'], d['radius'] + 5e-4, d)
        # At rest 1 s after release (measured node speed <= 5.4e-6 m/s).
        self.assertLess(d['speed_max'], 1e-3, d)

    def test_dropped_sponge_keeps_its_shape(self):
        d = self.m['drop']
        # Measured: extents within 0.09 %, volume within 0.07 %, every tet keeps >= 99.75 % of its volume. Limits 1 %,
        # 1 % and 90 % (an inverted or collapsed tet fails the last).
        self.assertLess(d['extent_change'], .01, d)
        self.assertLess(d['volume_change'], .01, d)
        self.assertGreater(d['min_tet_volume_ratio'], .9, d)

    @unittest.skip('KG-PHY-009: particle boundary transactions need VBD checkpoints, refused on Newton 1.9')
    def test_compressed_sponge_recovers_its_height(self):
        c = self.m['compression']
        self.assertTrue(c['finite'], c)
        # Pressed to 0.80 of its height (measured 0.80).
        self.assertAlmostEqual(c['held'], .8, delta=.01, msg=c)
        # Released: measured 0.988 after one step, 1.000 after 20 and 100 steps; +-2 %.
        self.assertAlmostEqual(c['released_20'], 1., delta=.02, msg=c)
        self.assertAlmostEqual(c['released_100'], 1., delta=.02, msg=c)
        self.assertGreater(c['min_tet_volume_ratio'], .9, c)  # measured 1.000
        # Still pinned it stays pressed (measured 0.80): the recovery comes from the release.
        self.assertAlmostEqual(c['still_pinned_20'], .8, delta=.01, msg=c)


if __name__ == '__main__':
    unittest.main()
