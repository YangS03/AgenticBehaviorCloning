"""K1 expansion session: the Codex model for a tree level, the prompt (prompts/common.md + the role's part + the
bundle of the target node) and the `codex exec` command that gives the agent the kx tools (expand/kx.py). The prompt
text lives only in prompts/*.md (`{{name}}` placeholders). Codex runs per session with network access and the
native web search (config.json `codex`). Batch driving, mining and bucketing are not implemented."""
import json
import os
import re
from pathlib import Path

CONFIG = Path(os.environ.get('ARS_KNOWLEDGE_EXPAND_CONFIG', Path(__file__).with_name('config.json')))
PROMPTS = Path(__file__).with_name('prompts')
_SLOT = re.compile(r'\{\{(\w+)\}\}')


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def model_for_level(level, config=None):
    """Model id for proposals at tree level `level` (1 = top). The ids must exist in the Codex CLI of the run host."""
    models = (config or load_config())['models']
    return models['lower'] if level >= models['lower_from_level'] else models['upper']


def placeholders(name):
    """The placeholder names of prompts/<name>.md."""
    return set(_SLOT.findall((PROMPTS / f'{name}.md').read_text(encoding='utf-8')))


LEAF_LANGUAGES = ('zh', 'en')


def leaf_language(config=None):
    """The language the growth writes leaf prose (statement, example, note) in, config.json `leaf_language`: zh =
    Chinese with its English twin, en = English only. Titles, summaries and splits stay {zh, en} either way."""
    lang = (config or load_config()).get('leaf_language', 'zh')
    if lang not in LEAF_LANGUAGES:
        raise ValueError(f'leaf_language must be one of {LEAF_LANGUAGES}, not {lang!r}')
    return lang


def leaf_rules():
    """The "Writing a leaf" rules for the tree's leaf_language (prompts/leaf-<language>.md)."""
    return (PROMPTS / f'leaf-{leaf_language()}.md').read_text(encoding='utf-8').strip()


def render(name, **values):
    """prompts/<name>.md with every placeholder filled; a missing or unknown value is an error, except
    {{leaf_rules}}, which defaults to leaf_rules()."""
    text = (PROMPTS / f'{name}.md').read_text(encoding='utf-8')
    slots = set(_SLOT.findall(text))
    if 'leaf_rules' in slots:
        values.setdefault('leaf_rules', leaf_rules())
    if slots != set(values):
        raise KeyError(f'{name}: missing {sorted(slots - set(values))}, unknown {sorted(set(values) - slots)}')
    return _SLOT.sub(lambda m: str(values[m.group(1)]), text)


FACETS = {'1': 'conditions', '2': 'how to do it', '3': 'consequences', '4': 'failures', '5': 'observation'}
ROLES = ('leaf', 'inner', 'review')


def position(node_id):
    """The catalogue row of a node: its branch, or for branch 2 below level 3 its facet."""
    parts = node_id.split('.')
    if parts[0] == '2' and len(parts) >= 4:
        return f'2.x.y.{parts[3]} {FACETS.get(parts[3], "")}'.strip()
    return f'branch {parts[0]}'


def _text(v):
    if not isinstance(v, dict):
        return str(v)
    return f'{v["zh"]} / {v["en"]}' if 'zh' in v else v['en']


def _title(n):
    return f'{n["title"]["zh"]} | {n["title"]["en"]}'


def _rows(view):
    lines = [f'- {r["id"]}  {_title(r)}  [{r["kind"]}, {r["children"]}]  {r.get("brief", "")}' for r in view['rows']]
    if view.get('next'):
        lines.append(f'- (more: after {view["next"]})')
    return '\n'.join(lines) or '- (none)'


def bundle(index, target, *, budget, page=20):
    """The bundle values of one target: the node, its path summaries, its split, a page of children and siblings."""
    from ars.agent_workflows_verified.knowledge import index as ix
    path = ix.ancestors(index, target)
    node = path[-1]
    path_lines = []
    for n in path[:-1]:
        line = f'- {n["id"]}  {_title(n)}: {_text(n.get("summary") or n.get("statement", ""))}'
        if n.get('split'):
            line += f'; split: {_text(n["split"])}'
        path_lines.append(line)
    body = node.get('summary') or node.get('statement', '')
    head = f'{target}  {_title(node)}  [{node["kind"]}]: {_text(body)}'
    if node.get('note'):
        head += f' (note: {_text(node["note"])})'
    return {'target': head, 'position': position(target),
            'split': _text(node['split']) if node.get('split') else 'not set',
            'budget': f'{budget} new nodes' if budget is not None else 'none',
            'path': '\n'.join(path_lines) or '- (top)',
            'children': _rows(ix.browse(index, target, limit=page)),
            'siblings': _rows(ix.siblings(index, target, limit=page))}


def compose(role, values, *, interface='tools'):
    """common + role + bundle. `interface` 'files' swaps the tool section for the file-based one (measurements only)."""
    if role not in ROLES:
        raise ValueError(f'role {role!r} not in {ROLES}')
    return '\n'.join([render('common', interface=render(f'interface-{interface}')), render(role),
                      render('bundle', **values)])


def kx_command(python, *, root, index, log, session, prompt_sha, scope=(), budget=None, config=None,
               source=None, locator=None, allow=()):
    """argv of the kx MCP server for one session (stdio; isolated interpreter with this checkout's src/)."""
    from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
    boot = ('import sys; sys.path.insert(0, sys.argv.pop(1)); '
            'from ars.agent_workflows_verified.flows.knowledge_growth.expand.kx import main; sys.exit(main(sys.argv[1:]))')
    argv = [python, '-I', '-B', '-c', boot, kx.SRC, '--root', str(root), '--index', str(index), '--log', str(log),
            '--session', session, '--prompt-sha', prompt_sha]
    for s in scope:
        argv += ['--scope', s]
    if budget is not None:
        argv += ['--budget', str(budget)]
    if config:
        argv += ['--config', str(config)]
    if source:
        argv += ['--source', source, '--locator', locator]
    if allow:
        argv += ['--allow', ','.join(allow)]
    return argv


def codex_settings(config=None):
    """The per-session Codex permissions of config.json `codex`: sandbox, network access, native web search."""
    return dict((config or load_config())['codex'])


def codex_command(codex, model, workdir, server=None, config=None):
    """`codex exec` reading the prompt from stdin, with JSON events, for one session only (never a global Codex
    config): the config.json sandbox, its network access (`sandbox_workspace_write.network_access`) and the native
    web search (`--search` plus `web_search`). `server` (kx_command) adds the kx tools with automatic approval; the
    tree is written only through kx_submit."""
    if not model:
        raise ValueError('Set the model in the knowledge expansion configuration')
    c = codex_settings(config)
    argv = [str(codex)] + (['--search'] if c['web_search'] == 'live' else []) + [
        'exec', '-m', model, '--sandbox', c['sandbox'], '--skip-git-repo-check', '--json', '-C', str(workdir),
        '-c', 'features.apps=false', '-c', f'web_search={json.dumps(c["web_search"])}',
        '-c', f'sandbox_workspace_write.network_access={json.dumps(bool(c["network_access"]))}']
    if server:
        argv += mcp_flags('kx', server)
    return argv + ['-']


def mcp_flags(name, server, tool_timeout=180):
    """The `-c` overrides that add one stdio MCP server (an argv) to a `codex exec`, with automatic tool approval.
    `required` makes the session wait for the server's handshake (up to startup_timeout_sec, then fail) instead of
    starting its first turn without the tools: Codex does not wait for optional servers, and a kx server over ssh
    can take tens of seconds to answer when the link is slow."""
    return ['-c', f'mcp_servers.{name}.command={json.dumps(server[0])}',
            '-c', f'mcp_servers.{name}.args={json.dumps(server[1:])}',
            '-c', f'mcp_servers.{name}.required=true', '-c', f'mcp_servers.{name}.startup_timeout_sec=120',
            '-c', f'mcp_servers.{name}.tool_timeout_sec={tool_timeout}',
            '-c', f'mcp_servers.{name}.default_tools_approval_mode="approve"']


def codex_env(base, proxy=None):
    """The environment of the codex child: a copy of `base` with the proxy set only here (the caller's environment
    is never changed). `proxy` is a host setting, e.g. a proxy configured on the client."""
    env = dict(base)
    if proxy:
        env.update(HTTPS_PROXY=proxy, HTTP_PROXY=proxy, ALL_PROXY='')
    return env


def session_meta(argv, *, model, role, prompt_sha, proxy=None, config=None):
    """What a session records about how Codex ran: model, role, prompt sha, the per-session Codex settings, the
    argv (without the stdin marker) and whether a proxy was set on the child."""
    return {'model': model, 'role': role, 'prompt_sha': prompt_sha, 'codex': codex_settings(config),
            'argv': [str(x) for x in argv if x != '-'], 'child_proxy': bool(proxy)}


def run(*_args, **_kwargs):
    raise NotImplementedError('no expand session driver: the tree grows through the text/ and video/ pipelines')
