"""Run-end cleanup of a pipeline run directory (ars.agent_workflows_verified.driver.run_cleanup, Pipeline.cleanup)."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.agent_workflows_verified.driver import run_cleanup
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.flows.human2sim import flow as h2s_flow
from ars.agent_workflows_verified.scene_tools import final_video

H = 'a' * 32  # recon stage attempt
P = 'b' * 32  # pipeline editor run
W = 'c' * 32  # worker run
E1, E2, E3 = '1' * 32, '2' * 32, '3' * 32  # episodes

KEPT = [
    'seal/' + H + '/scene.arsscene',
    f'recon/{H}/commands.log', f'recon/{H}/scorecard.json',
    f'recon/{H}/workspace/scene/scene.json', f'recon/{H}/workspace/scene/.recon/workspace.json',
    f'recon/{H}/workspace/scene/.recon/blobs/x', f'recon/{H}/workspace/scene/.git/objects/ab/cd',
    f'recon/{H}/workspace/scene/dependencies/{H}/pack/mesh.obj', f'recon/{H}/workspace/scene/evidence/final/s.npz',
    f'recon/{H}/workspace/plan-store/objects/{H}', f'recon/{H}/workspace/scene.arsrecon',
    f'recon/{H}/workspace/trial-0001.json', f'recon/{H}/workspace/checks/knowledge.sqlite',
    f'recon/{H}/workspace/checks/runs/scene/{H[:12]}/verdicts/ars.json',
    f'recon/{H}/workspace/checks/runs/scene/{H[:12]}/scorecard.json',
    f'recon/{H}/workspace/checks/runs/scene/{H[:12]}/inputs/task.json',
    f'recon/{H}/workspace/checks/work/probe.py', f'recon/{H}/workspace/checks/layout.jpg',
    f'recon/{H}/workspace/checks/variants/round0-0/final.mp4',  # media in a scene copy stays
    f'recon/{H}/data/runs/pipeline/{P}/agent/blobs/{H}', f'recon/{H}/data/runs/pipeline/{P}/agent/session-001/events.jsonl',
    f'recon/{H}/data/runs/pipeline/{P}/episode-{E1}-outcome.json', f'recon/{H}/data/runs/pipeline/{P}/episode-{E1}-commands.json',
    f'recon/{H}/data/runs/pipeline/{P}/episode-{E3}-samples.npz',  # the reseal trial
    f'recon/{H}/data/runs/worker/{W}/manifest.json', f'recon/{H}/data/runs/worker/{W}/observation-0001-depth.png',
    'summary.json', 'stages/recon.json',
]
REMOVED = {
    'cache/robots/x/link.obj': 'derived_cache', 'robot-cache/x.json': 'derived_cache',
    'artifacts/kernel-cache/warp-1/k.cubin': 'kernel_cache', f'recon/{H}/cache/robots/a.obj': 'derived_cache',
    f'recon/{H}/workspace/pack-cache/p.bin': 'derived_cache',
    f'recon/{H}/workspace/checks/cache/robots/r.obj': 'check_run_cache',
    f'recon/{H}/workspace/checks/artifacts/kernel-cache/k.cubin': 'check_run_cache',
    f'recon/{H}/workspace/checks/runs/scene/{H[:12]}/ars/out.json': 'check_run_cache',
    f'recon/{H}/data/runs/worker/{W}/frame-00001.json': 'worker_step_data',
    f'recon/{H}/data/runs/worker/{W}/operations.sqlite': 'worker_step_data',
    f'recon/{H}/data/runs/worker/{W}/tmp/x/y.bin': 'worker_step_data',
    f'recon/{H}/data/runs/pipeline/{P}/episode-{E1}-samples.npz': 'episode_arrays',
    f'recon/{H}/data/runs/pipeline/{P}/episode-{E2}-samples.npz': 'episode_arrays',
}
SCENE_COPY = ['scene.json', '.recon/workspace.json', '.recon/blobs/x', 'dependencies/d/m.obj', 'evidence/e.json', 'log.md']


def make_link(target, link):
    """A Windows junction (what ars_spot check runs make) or, elsewhere, a directory symlink."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def listing(root):
    """Run-relative files and links under root, never through a link (rglob follows junctions on Windows)."""
    found = set()
    for folder, dirs, files in os.walk(root):
        links = [d for d in dirs if os.path.islink(os.path.join(folder, d)) or os.path.isjunction(os.path.join(folder, d))]
        dirs[:] = [d for d in dirs if d not in links]
        found |= {Path(folder, name).relative_to(root).as_posix() for name in files + links}
    return found


class RunCleanup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.root = Path(self.tmp.name)/'run'
        self.copies = [f'recon/{H}/workspace/checks/variants/round0-0',  # params validate
                       f'recon/{H}/workspace/checks/my-copy',            # cp -r scene workspace/checks/my-copy
                       f'recon/{H}/workspace/checks/work/tmp-copy']      # RECON_OUT/tmp-copy
        for path in KEPT + list(REMOVED) + [f'{c}/{name}' for c in self.copies for name in SCENE_COPY]:
            target = self.root/path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'x' * 10)
        os.chmod(self.root/f'recon/{H}/workspace/checks/my-copy/.recon/blobs/x', 0o444)  # read-only like Git objects

    def tearDown(self):
        self.tmp.cleanup()

    def files(self):
        return listing(self.root)

    def links(self):
        """The scene's dependencies linked from an ars_spot check run, from a scene copy and from a kept place."""
        scene = self.root/f'recon/{H}/workspace/scene'
        links = {f'recon/{H}/workspace/checks/runs/scene/{H[:12]}/ars_spot/lid/hinge/dependencies': scene/'dependencies',
                 f'recon/{H}/workspace/checks/my-copy/dependencies-link': scene/'dependencies',
                 f'recon/{H}/workspace/checks/scene-link': scene}
        for link, target in links.items():
            make_link(target, self.root/link)
        return list(links)

    def test_links_are_never_followed(self):
        scene = {p for p in self.files() if p.startswith(f'recon/{H}/workspace/scene/')}
        spot, in_copy, kept = self.links()
        report = run_cleanup.clean(self.root, frozenset({E3}))
        self.assertEqual({p for p in self.files() if p.startswith(f'recon/{H}/workspace/scene/')}, scene)
        self.assertEqual(self.files(), set(KEPT) | {kept})
        self.assertFalse(os.path.lexists(self.root/spot) or os.path.lexists(self.root/in_copy))
        self.assertEqual(sorted(report['scene_copies']), sorted(self.copies))  # the linked scene is no copy
        self.assertEqual((report['removed_links'], report['errors']), (2, []))

    def test_dry_run_lists_and_removes_nothing(self):
        spot, in_copy, _ = self.links()
        before = self.files()
        listed = run_cleanup.clean(self.root, frozenset({E3}), dry_run=True)
        self.assertEqual(self.files(), before)
        expected = set(REMOVED) | {f'{c}/{name}' for c in self.copies for name in SCENE_COPY} | {spot, in_copy}
        self.assertEqual(set(listed['paths']), expected - {f'recon/{H}/data/runs/pipeline/{P}/episode-{E3}-samples.npz'})
        removed = run_cleanup.clean(self.root, frozenset({E3}))
        self.assertEqual({k: listed[k] for k in ('removed_files', 'removed_bytes', 'removed_links', 'categories')},
                         {k: removed[k] for k in ('removed_files', 'removed_bytes', 'removed_links', 'categories')})
        self.assertEqual(before - self.files(), expected)

    def test_variant_removal_keeps_link_targets(self):
        from ars.agent_workflows_verified.flows.human2sim.checks import params
        variant = self.root/self.copies[0]
        make_link(self.root/f'recon/{H}/workspace/scene/dependencies', variant/'checks/ars_spot/lid/hinge/dependencies')
        os.chmod(variant/'.recon/blobs/x', 0o444)
        before = {p for p in self.files() if not p.startswith(self.copies[0] + '/')}
        params._remove_tree(variant)
        self.assertFalse(os.path.lexists(variant))
        self.assertEqual(self.files(), before)

    def test_clean_removes_only_regenerable_files(self):
        report = run_cleanup.clean(self.root, frozenset({E3}))
        self.assertEqual(self.files(), set(KEPT))
        removed = len(REMOVED) + len(self.copies) * len(SCENE_COPY)
        self.assertEqual((report['removed_files'], report['removed_bytes']), (removed, 10 * removed))
        self.assertEqual(sorted(report['scene_copies']), sorted(self.copies))
        self.assertEqual(report['categories']['scene_copy']['files'], len(self.copies) * len(SCENE_COPY))
        self.assertEqual(report['categories']['episode_arrays']['files'], 2)
        self.assertEqual(report['errors'], [])
        self.assertFalse((self.root/f'recon/{H}/workspace/checks/my-copy').exists())  # emptied copies are gone
        self.assertFalse((self.root/'cache').exists())
        self.assertTrue((self.root/f'recon/{H}/workspace/checks/variants/round0-0/final.mp4').is_file())

    def test_switch(self):
        self.assertFalse(run_cleanup.keep_intermediate({}))
        self.assertFalse(run_cleanup.keep_intermediate({'ARS_KEEP_INTERMEDIATE': '0'}))
        self.assertTrue(run_cleanup.keep_intermediate({'ARS_KEEP_INTERMEDIATE': '1'}))
        with self.assertRaises(ValueError):
            run_cleanup.keep_intermediate({'ARS_KEEP_INTERMEDIATE': 'yes'})
        before = self.files()
        pipeline = SimpleNamespace(out=self.root, keep=True, keep_checkpoints='referenced', summary={})
        Pipeline.cleanup(pipeline)
        self.assertEqual(self.files(), before)
        self.assertEqual(pipeline.summary['cleanup']['skipped'], 'ARS_KEEP_INTERMEDIATE=1')

    def recon_record(self, state):
        workspace = self.root/f'recon/{H}/workspace'
        runs = self.root/f'recon/{H}/data/runs/pipeline/{P}'
        def trial(number, episode, state, **extra):
            for kind in ('task', 'outcome'):
                (runs/f'episode-{episode}-{kind}.json').write_text('{}', encoding='utf-8')
            candidate = workspace/f'candidate-{number:04d}.json'
            candidate.write_text(json.dumps(dict(plan_id='p', physical_identity='i', task=dict(scene_sha256='s'))), encoding='utf-8')
            (workspace/f'trial-{number:04d}.json').write_text(json.dumps(dict(
                candidate=str(candidate), outcome=dict(state=state, episode_id=episode),
                task_path=str(runs/f'episode-{episode}-task.json'), outcome_path=str(runs/f'episode-{episode}-outcome.json'),
                samples_path=str(runs/f'episode-{episode}-samples.npz'), **extra)), encoding='utf-8')
        (workspace/'trial-0001.json').unlink()
        (workspace/'task.json').write_text('{}', encoding='utf-8')
        trial(0, E1, 'failed')
        trial(1, E2, 'succeeded', segment=dict(refused=True))
        trial(2, E3, 'succeeded', confirmation=dict(of_trial=2))
        (self.root/'stages/recon.json').write_text(json.dumps(dict(state=state, log_dir=str(self.root/f'recon/{H}'))),
                                                   encoding='utf-8')
        return SimpleNamespace(out=self.root, keep=False, keep_checkpoints='referenced', summary={}, profile=dict(id='video-human', trial='agent'),
                               flow=h2s_flow)

    def test_samples_kept_for_reseal_only(self):
        pipeline = self.recon_record('failed')
        pipeline.reseal_episodes = lambda: Pipeline.reseal_episodes(pipeline)
        self.assertEqual(pipeline.reseal_episodes(), {E2, E3})  # the confirmation and the trial it confirms
        Pipeline.cleanup(pipeline)
        samples = {p.name for p in self.root.rglob('episode-*-samples.npz')}
        self.assertEqual(samples, {f'episode-{E2}-samples.npz', f'episode-{E3}-samples.npz'})
        self.assertTrue(set(KEPT) - {f'recon/{H}/workspace/trial-0001.json'} <= self.files())
        self.assertEqual(pipeline.summary['cleanup']['kept_episodes'], sorted({E2, E3}))

    def final_video(self, *videos, written=True):
        """The scene's seal render record (final_video.RECORD) listing ``videos``, each written unless not ``written``."""
        scene = self.root/f'recon/{H}/workspace/scene'
        (scene/final_video.DIR).mkdir(parents=True, exist_ok=True)
        (scene/final_video.RECORD).write_text(json.dumps(dict(videos=[dict(video=v) for v in videos])), encoding='utf-8')
        for video in videos if written else ():
            (scene/final_video.DIR/video).write_bytes(b'mp4')

    def test_samples_kept_after_a_seal_without_final_video(self):
        pipeline = self.recon_record('succeeded')
        (self.root/'stages/seal.json').write_text(json.dumps(dict(state='succeeded')), encoding='utf-8')
        pipeline.reseal_episodes = lambda: Pipeline.reseal_episodes(pipeline)
        Pipeline.cleanup(pipeline)  # no final video record: the render failed
        self.assertEqual({p.name for p in self.root.rglob('episode-*-samples.npz')},
                         {f'episode-{E2}-samples.npz', f'episode-{E3}-samples.npz'})
        self.assertIn('unreadable', pipeline.summary['samples_kept'])
        self.final_video('cam.mp4', written=False)  # listed but missing
        Pipeline.cleanup(pipeline)
        self.assertIn("videos missing: ['cam.mp4']", pipeline.summary['samples_kept'])
        self.assertEqual(len(list(self.root.rglob('episode-*-samples.npz'))), 2)

    def test_samples_removed_after_a_sealed_recon(self):
        pipeline = self.recon_record('succeeded')
        self.final_video('cam.mp4')
        pipeline.reseal_episodes = lambda: Pipeline.reseal_episodes(pipeline)
        for seal in (None, 'failed'):  # the seal stage can be repeated: it reads the samples
            if seal:
                (self.root/'stages/seal.json').write_text(json.dumps(dict(state=seal)), encoding='utf-8')
            Pipeline.cleanup(pipeline)
            self.assertEqual(len(list(self.root.rglob('episode-*-samples.npz'))), 2)
        (self.root/'stages/seal.json').write_text(json.dumps(dict(state='succeeded')), encoding='utf-8')
        Pipeline.cleanup(pipeline)
        self.assertEqual(list(self.root.rglob('episode-*-samples.npz')), [])
        self.assertNotIn('samples_kept', pipeline.summary)
        self.assertTrue((self.root/f'recon/{H}/workspace/scene/evidence/final/s.npz').is_file())

    def test_a_cleanup_error_never_fails_the_run(self):
        pipeline = SimpleNamespace(out=self.root, keep=False, keep_checkpoints='referenced', summary={}, reseal_episodes=lambda: frozenset())
        with patch.object(run_cleanup, 'clean', side_effect=OSError('disk')):
            Pipeline.cleanup(pipeline)
        self.assertEqual(pipeline.summary['cleanup']['error'], 'OSError: disk')


if __name__ == '__main__':
    unittest.main()
