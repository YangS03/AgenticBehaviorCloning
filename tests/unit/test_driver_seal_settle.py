"""The seal loop (driver/seal.until_sealable) after a seal-warnings turn: a commit the turn left running (an added
object's fitted collision, base/process/pending_commits) lands before the evidence identity and the trial binding are
read, so the changed scene runs the trials again instead of sealing a binding to the stand-in."""
import asyncio
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from ars.agent_workflows_verified.driver import seal
from ars.base.process import pending_commits


class SealSettles(unittest.IsolatedAsyncioTestCase):
    async def test_fit_started_in_the_turn_lands_before_the_identity_is_read(self):
        """Regression: seal settle checks."""
        scene = Path(tempfile.mkdtemp())
        state = dict(commits=0, gates=0)

        async def gate(*_):
            state['gates'] += 1
            return dict(reasons=['blocked'] if state['gates'] == 1 else [], commit='c', rows=[], cards=[], card='card')

        async def fit():
            await asyncio.sleep(0.3)
            state['commits'] += 1

        async def turn(session, prompt):
            pending_commits.track(scene, asyncio.ensure_future(fit()))

        retrials = []

        async def retrial(selected):
            retrials.append(selected)
            return 'raw2', 'trial2', 'accepted2'
        repo = types.SimpleNamespace(head=lambda: f"h{state['commits']}")
        run = types.SimpleNamespace(
            profile={'trial': 'replay'}, agent=types.SimpleNamespace(event=lambda *a, **k: 'seal-warnings'),
            ports=types.SimpleNamespace(SceneRepo=types.SimpleNamespace(open=lambda path: repo),
                                        evidence_identity=lambda repo, commit, out, live_sources: repo.head()))
        editor = types.SimpleNamespace(turn=turn, progress=lambda: state['commits'])
        stage = types.SimpleNamespace(seal_blocked='seal blocked')
        with patch.object(seal, 'seal_gate', gate):
            out = await asyncio.wait_for(seal.until_sealable(
                run, stage, editor, 's', scene, scene, None, None, 'raw', 'trial', {'plan_id': 'p'}, retrial=retrial), 10)
        self.assertEqual((retrials, out[1:]), ([{}], ('raw2', 'trial2', 'accepted2')))

    async def test_trial_start_waits_for_background_checks_not_proof_renders(self):
        """The trial start (driver/editor.flush_edits) waits for the agent's background checks (they write the check run
        the trial-start check reuses) but not for a proof render; the seal waits for every kind."""
        from ars.agent_workflows_verified.driver import editor as driver_editor
        scene = Path(tempfile.mkdtemp())
        checks = asyncio.ensure_future(asyncio.sleep(.3))
        render = asyncio.ensure_future(asyncio.Event().wait())
        pending_commits.track(scene, checks, 'checks')
        pending_commits.track(scene, render, 'render')
        editor = types.SimpleNamespace(startup=types.SimpleNamespace(config=scene / 'scene.json', reloader=None))
        self.assertEqual(await asyncio.wait_for(driver_editor.flush_edits(None, editor, None, 0), 5), (True, 0))
        self.assertTrue(checks.done())
        self.assertEqual(pending_commits.pending(scene), [render])
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(pending_commits.settled(scene), .2)
        render.cancel()


if __name__ == '__main__':
    unittest.main()
