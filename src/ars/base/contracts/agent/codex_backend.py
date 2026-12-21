"""Which backend a Codex launch uses: the user's own Codex account (default) or an OpenAI-compatible api.

The api is used only when a run asks for it (`codex_backend: "api"` in a pipeline config, ARS_AGENT_TERMINAL_CODEX_BACKEND
for the agent terminal, `-Backend api` for an API-enabled launcher). The host holds the connection: `codex_api` in
the dependency environment's ars-env.json, or a JSON file named by ARS_CODEX_API:

    {"base_url": ..., "wire_api": "responses", "key_file": <absolute path>,
     "codex": <Codex executable for api launches>, "codex_home": <a dedicated CODEX_HOME for them>,
     "proxy": <proxy URL, or null for none>, "account_fallback": false}

Only the first three are required. The key stays in the key file (readable by the user only). Without "codex_home" the
launch keeps the user's CODEX_HOME (whose config ARS never edits) and the key reaches Codex as a `-c` override on its
command line; with a dedicated "codex_home" the provider, key included, is written into that home's config.toml (owner access only, rewritten when changed) and the command line only names the provider. Either way ARS records <redacted> for
the key in commands and errors. Without "proxy" the launch keeps the caller's proxy settings.

An api call that fails on the service side (connection, 5xx, 429, auth or quota) is retried; once api failures have
lasted `fallback_s` (default 300 s) the backend switches to the account for the rest of that run or session, or, on a
host with "account_fallback": false (no Codex account), gives that call up as "api unavailable" (a switch record with
to="none"). Python 3.9 compatible."""
import json
import os
from pathlib import Path
import re
import threading
import time

ACCOUNT, API = 'account', 'api'
BACKENDS = (ACCOUNT, API)
CONNECTION_ENV = 'ARS_CODEX_API'
FALLBACK_S = 300
RETRY_S = 30
PROVIDER = 'ars_api'
REDACTED = '<redacted>'
PROXY_VARS = ('HTTPS_PROXY', 'HTTP_PROXY', 'ALL_PROXY', 'https_proxy', 'http_proxy', 'all_proxy')
_TOKEN = re.compile(r'(experimental_bearer_token\s*=\s*)"(?:[^"\\]|\\.)*"')
_HOME_TABLE = re.compile(rf'^\[model_providers\.{PROVIDER}\][^\[]*', re.M)
# Failures of the service, not of the model or task: the connection, HTTP 5xx/429, auth and quota, and an api
# provider that sent the request to a ChatGPT-account upstream, which rejects api-only models (about
# 1 call in 6; the next request usually goes through).
_FAILURE = re.compile(r'\b(5\d\d|429|401|402|403)\b|service unavailable|stream disconnected|transport error'
                      r'|not supported when using codex with a chatgpt account'
                      r'|error sending request|connection (?:reset|refused|closed|failed)|failed to connect|dns error'
                      r'|error decoding response body|unauthori[sz]ed|invalid api key|incorrect api key|quota'
                      r'|rate limit|too many requests|insufficient', re.I)


def check(name):
    """`name` ('account' when None or empty), or ValueError."""
    name = (name or ACCOUNT).strip()
    if name not in BACKENDS:
        raise ValueError(f'codex backend is account or api, not {name!r}')
    return name


def connection(environ=None):
    """This host's api connection (the keys above; optional ones only when set): the JSON file ARS_CODEX_API names,
    else `codex_api` in the dependency environment's ars-env.json. ValueError when neither has one."""
    environ = os.environ if environ is None else environ
    path = environ.get(CONNECTION_ENV)
    if path:
        found, source = json.loads(Path(path).read_text(encoding='utf-8')), path
    else:
        from ars.base.contracts.env import dependency_environment
        marker = dependency_environment()[0] / 'ars-env.json'
        found = json.loads(marker.read_text(encoding='utf-8')).get('codex_api') if marker.is_file() else None
        source = str(marker)
    if not isinstance(found, dict) or not all(isinstance(found.get(k), str) for k in ('base_url', 'wire_api', 'key_file')):
        raise ValueError(f'no codex api connection (base_url, wire_api, key_file) in {source}; set {CONNECTION_ENV} '
                         'or codex_api in ars-env.json')
    conn = {k: found[k] for k in ('base_url', 'wire_api', 'key_file', 'codex', 'codex_home', 'proxy', 'account_fallback')
            if k in found}
    if not all(isinstance(conn.get(k, ''), str) for k in ('codex', 'codex_home')) or \
            not isinstance(conn.get('proxy'), (str, type(None))) or not isinstance(conn.get('account_fallback', True), bool):
        raise ValueError(f'codex_api in {source}: codex and codex_home are paths, proxy a URL or null, '
                         'account_fallback true or false')
    return conn


def _provider(conn):
    key = Path(conn['key_file']).read_text(encoding='utf-8').strip()
    return (('name', 'ARS api'), ('base_url', conn['base_url']), ('wire_api', conn['wire_api']),
            ('experimental_bearer_token', key))


def write_home_provider(conn):
    """Write the api provider (key included) into the dedicated CODEX_HOME's config.toml, readable by the user only,
    keeping the rest of that file; nothing is written when it is already there."""
    path = Path(conn['codex_home']) / 'config.toml'
    old = path.read_text(encoding='utf-8') if path.is_file() else ''
    kept = _HOME_TABLE.sub('', old).rstrip()
    table = '\n'.join([f'[model_providers.{PROVIDER}]'] + [f'{k} = {json.dumps(v)}' for k, v in _provider(conn)])
    new = (kept + '\n\n' if kept else '') + table + '\n'
    if new == old:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'config.toml.{os.getpid()}.{threading.get_ident()}.tmp')
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as f:
        f.write(new)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def provider_args(conn):
    """The `codex -c` overrides that send a launch to the api: only the provider's name with a dedicated codex_home
    (write_home_provider holds the rest), else the whole provider with the key read from the key file."""
    if conn.get('codex_home'):
        return ['-c', f'model_provider="{PROVIDER}"']
    table = ','.join(f'{k}={json.dumps(v)}' for k, v in _provider(conn))
    return ['-c', f'model_provider="{PROVIDER}"', '-c', f'model_providers.{PROVIDER}={{{table}}}']


def redact(value):
    """A command (list) or text with every provider bearer token replaced by <redacted>."""
    if isinstance(value, (list, tuple)):
        return [redact(str(x)) for x in value]
    return _TOKEN.sub(lambda m: f'{m.group(1)}"{REDACTED}"', value)


def failure(text):
    """The service-side failure in an error text (shortened), or '' when the text names none."""
    found = _FAILURE.search(text or '')
    return redact(text.strip())[:300] if found else ''


class Backend:
    """The backend of one run or session. `launch(codex, env)` gives the executable, extra `codex -c` arguments and
    environment of the next launch (unchanged on the account); `args()` the arguments alone. After a launch on the api
    failed on the service side, `failed(reason)` returns (wait, switch): wait is the seconds before trying the api again,
    or None once failures have lasted `fallback_s`; switch is then the record (kept in `switches`) of the switch to the
    account (to="account": relaunch there now) or, on a host without account fallback, of giving this call up
    (to="none": the call fails as "api unavailable", the next one tries the api again). `ok()` after a launch that
    reached the service ends a failure spell. Thread-safe."""

    def __init__(self, name=None, *, conn=None, fallback_s=FALLBACK_S, retry_s=RETRY_S, environ=None, clock=time.time):
        self.name = check(name)
        self.fallback_s, self.retry_s, self.clock = float(fallback_s), float(retry_s), clock
        self.conn = (conn or connection(environ)) if self.name == API else {}
        self._args = provider_args(self.conn) if self.name == API else []
        self.failing_since = None
        self.switches = []
        self._lock = threading.Lock()

    def args(self):
        with self._lock:
            return list(self._args) if self.name == API else []

    def launch(self, codex, env):
        """(executable, extra arguments, environment) of the next launch: on the api the host's codex, codex_home
        (its config.toml brought up to date) and proxy where set; otherwise `codex` and a copy of `env`."""
        with self._lock:
            env = dict(env)
            if self.name != API:
                return codex, [], env
            if self.conn.get('codex_home'):
                write_home_provider(self.conn)
                env['CODEX_HOME'] = self.conn['codex_home']
            if 'proxy' in self.conn:
                for name in PROXY_VARS:
                    env.pop(name, None)
                if self.conn['proxy']:
                    env.update(HTTPS_PROXY=self.conn['proxy'], HTTP_PROXY=self.conn['proxy'])
            return self.conn.get('codex') or codex, list(self._args), env

    def ok(self):
        with self._lock:
            self.failing_since = None

    def failed(self, reason, **where):
        with self._lock:
            if self.name != API:
                return None, None
            now = self.clock()
            if self.failing_since is None:
                self.failing_since = now
            spent = now - self.failing_since
            if spent < self.fallback_s:
                return min(self.retry_s, self.fallback_s - spent), None
            to = ACCOUNT if self.conn.get('account_fallback', True) else 'none'
            if to == ACCOUNT:
                self.name = ACCOUNT
            else:
                self.failing_since = None
            switch = dict(t=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(now)), to=to,
                          after_s=round(spent, 1), reason=redact(reason)[:300], **where)
            self.switches.append(switch)
            return None, switch
