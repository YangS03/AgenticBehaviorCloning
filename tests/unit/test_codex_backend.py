"""Codex backend switch (base/contracts/agent/codex_backend.py): account by default, api provider overrides, key redaction and the
api -> account fallback."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ars.base.contracts.agent import codex_backend

KEY = 'sk-test-0123456789'


class CodexBackendTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / 'api.key').write_text(KEY + '\n', encoding='utf-8')
        self.conn = dict(base_url='https://api.example.test/v1', wire_api='responses', key_file=str(self.dir / 'api.key'))

    def test_account_is_the_default_and_adds_nothing(self):
        for name in (None, '', 'account'):
            self.assertEqual(codex_backend.Backend(name, environ={}).args(), [])
        with self.assertRaises(ValueError):
            codex_backend.check('relay')

    def test_api_args_come_from_the_host_connection(self):
        path = self.dir / 'conn.json'
        path.write_text(json.dumps(self.conn), encoding='utf-8')
        args = codex_backend.Backend('api', environ={codex_backend.CONNECTION_ENV: str(path)}).args()
        self.assertEqual(args[:2], ['-c', 'model_provider="ars_api"'])
        self.assertEqual(args[3], 'model_providers.ars_api={name="ARS api",base_url="https://api.example.test/v1",'
                                  f'wire_api="responses",experimental_bearer_token="{KEY}"}}')
        env = self.dir / 'env'
        env.mkdir()
        (env / 'ars-env.json').write_text(json.dumps(dict(schema='ars.env.v1', codex_api=self.conn)), encoding='utf-8')
        with patch('ars.base.contracts.env.dependency_environment', return_value=(env, None)):
            self.assertEqual(codex_backend.connection({}), self.conn)
            (env / 'ars-env.json').write_text(json.dumps(dict(schema='ars.env.v1')), encoding='utf-8')
            with self.assertRaises(ValueError):
                codex_backend.Backend('api', environ={})

    def test_the_key_is_redacted_in_commands_and_errors(self):
        argv = ['codex', 'exec'] + codex_backend.provider_args(self.conn) + ['-']
        shown = codex_backend.redact(argv)
        self.assertNotIn(KEY, json.dumps(shown))
        self.assertIn('experimental_bearer_token="<redacted>"', shown[5])
        self.assertEqual(shown[:5], argv[:5])
        self.assertNotIn(KEY, codex_backend.failure(f'401 Unauthorized for {argv[5]}'))
        self.assertEqual(codex_backend.failure('the reply does not match the output schema'), '')
        self.assertTrue(codex_backend.failure("The 'test-model' model is not supported when using Codex "
                                              "with a ChatGPT account."))

    def test_api_failures_retry_then_switch_to_the_account(self):
        now = [0.0]
        backend = codex_backend.Backend('api', conn=self.conn, fallback_s=300, retry_s=30, clock=lambda: now[0])
        self.assertEqual(backend.failed('stream disconnected'), (30, None))
        now[0] = 290
        self.assertEqual(backend.failed('503 Service Unavailable'), (10, None))
        backend.ok()  # a launch reached the service: the spell starts again
        now[0] = 400
        self.assertEqual(backend.failed('429 Too Many Requests')[0], 30)
        now[0] = 700
        wait, switch = backend.failed('429 Too Many Requests', call='triage')
        self.assertIsNone(wait)
        self.assertEqual((switch['to'], switch['after_s'], switch['call']), ('account', 300.0, 'triage'))
        self.assertEqual((backend.name, backend.args(), backend.switches), ('account', [], [switch]))
        self.assertEqual(backend.failed('503'), (None, None))  # a launch still in flight on the api relaunches at once

        self.assertEqual(backend.launch('codex', {'PATH': 'p'}), ('codex', [], {'PATH': 'p'}))

    def test_a_dedicated_codex_home_keeps_the_key_off_the_command_line(self):
        path = self.dir / 'conn.json'
        exe, home = str(self.dir / 'tools' / 'codex'), self.dir / 'provider-home'
        home.mkdir()
        (home / 'config.toml').write_text('model = "test-model"\n', encoding='utf-8')
        path.write_text(json.dumps(dict(self.conn, codex=exe, codex_home=str(home), proxy=None)), encoding='utf-8')
        api = codex_backend.Backend('api', environ={codex_backend.CONNECTION_ENV: str(path)})
        user = {'PATH': 'p', 'CODEX_HOME': 'user', 'HTTPS_PROXY': 'http://proxy.test:8080', 'https_proxy': 'x'}
        got, args, env = api.launch('codex', user)
        self.assertEqual((got, args, env), (exe, ['-c', 'model_provider="ars_api"'], {'PATH': 'p', 'CODEX_HOME': str(home)}))
        config = (home / 'config.toml').read_text(encoding='utf-8')
        self.assertTrue(config.startswith('model = "test-model"\n\n[model_providers.ars_api]\n'), config)
        self.assertIn(f'experimental_bearer_token = "{KEY}"', config)
        if os.name == 'posix':
            self.assertEqual((home / 'config.toml').stat().st_mode & 0o777, 0o600)
        before = (home / 'config.toml').stat().st_mtime_ns
        api.launch('codex', user)  # unchanged: not rewritten
        self.assertEqual(((home / 'config.toml').stat().st_mtime_ns, (home / 'config.toml').read_text(encoding='utf-8')),
                         (before, config))
        (self.dir / 'api.key').write_text('sk-test-new\n', encoding='utf-8')
        api.launch('codex', user)
        config = (home / 'config.toml').read_text(encoding='utf-8')
        self.assertEqual((config.count('[model_providers.ars_api]'), KEY in config), (1, False))
        argv_mode = codex_backend.Backend('api', conn=dict(self.conn, proxy='http://proxy.test:1'))
        got, args, env = argv_mode.launch('codex', user)
        self.assertEqual((got, env), ('codex', {'PATH': 'p', 'CODEX_HOME': 'user', 'HTTPS_PROXY': 'http://proxy.test:1',
                                               'HTTP_PROXY': 'http://proxy.test:1'}))
        self.assertIn('experimental_bearer_token="sk-test-new"', args[3])
        self.assertEqual(codex_backend.Backend('account', environ={}).launch('codex', user), ('codex', [], user))
        path.write_text(json.dumps(dict(self.conn, account_fallback="no")), encoding='utf-8')
        with self.assertRaises(ValueError):
            codex_backend.connection({codex_backend.CONNECTION_ENV: str(path)})

    def test_without_an_account_the_api_call_is_given_up_not_switched(self):
        now = [0.0]
        backend = codex_backend.Backend('api', conn=dict(self.conn, account_fallback=False), clock=lambda: now[0])
        self.assertEqual(backend.failed('503'), (30, None))
        now[0] = 300
        wait, gave_up = backend.failed('503 Service Unavailable', call='triage')
        self.assertIsNone(wait)
        self.assertEqual((gave_up['to'], gave_up['after_s'], gave_up['call']), ('none', 300.0, 'triage'))
        self.assertEqual((backend.name, backend.switches), ('api', [gave_up]))
        self.assertTrue(backend.args())
        self.assertEqual(backend.failed('503'), (30, None))  # the next call tries the api again


if __name__ == '__main__':
    unittest.main()
