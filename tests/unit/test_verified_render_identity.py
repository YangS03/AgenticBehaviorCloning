"""The agent text of agent_workflows_verified renders byte-identical to the recorded snapshot: every (profile, session)
resident text, its docs and event list, and every (profile, event) text, plus the teacher_student sessions."""
import hashlib
import json
import re
import sys
from pathlib import Path
import unittest
from unittest import mock

from ars.agent_workflows_verified import assemble

GOLDEN = Path(__file__).resolve().parent / 'verified_render_golden.json'
PLACEHOLDER = re.compile(r'\{\{(\w+)\}\}')


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _values():
    """Every placeholder of the package text, filled with itself."""
    names = {m for p in assemble.ROOT.rglob('*.md') if 'knowledge_growth' not in p.parts
             for m in PLACEHOLDER.findall(p.read_text(encoding='utf-8'))}
    return {n: '{{%s}}' % n for n in names}


def _session(bundle):
    docs = [[n, None if n == assemble.TOOL_DOC else _sha(t)] for n, t in bundle.docs.items()]  # TOOL_DOC: a checkout file
    return {'text': _sha(bundle.text), 'bytes': len(bundle.text.encode('utf-8')), 'docs': docs,
            'events': list(bundle.events)}


def snapshot():
    values = _values()
    out = {}
    with mock.patch.dict('os.environ', {'ARS_CATALOGUE_ROOT': '/ARS'}):
        for profile_id in assemble.profile_ids():
            manifest = assemble.load(profile_id).manifest
            for name in manifest['sessions']:
                out[f'{profile_id} session {name}'] = _session(assemble.session(profile_id, name, values))
            for name in manifest.get('events', ()):
                out[f'{profile_id} event {name}'] = _sha(assemble.event(profile_id, name, values))
        for name in assemble.manifest_of('teacher_student', 'default')['sessions']:
            out[f'teacher_student/default session {name}'] = _session(
                assemble.flow_session('teacher_student', 'default', name, values))
    return out


class RenderIdentity(unittest.TestCase):
    def test_every_rendered_text_matches_the_snapshot(self):
        golden = json.loads(GOLDEN.read_text(encoding='utf-8'))
        now = snapshot()
        self.assertEqual(sorted(now), sorted(golden), 'sessions/events changed')
        for key in golden:
            self.assertEqual(now[key], golden[key], key)


if __name__ == '__main__':
    if sys.argv[1:] == ['--update']:
        GOLDEN.write_text(json.dumps(snapshot(), indent=1, sort_keys=True) + '\n', encoding='utf-8')
        print(f'wrote {GOLDEN}')
    else:
        unittest.main()
