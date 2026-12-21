"""`ars knowledge view`: a read-only live page of the knowledge tree (stdlib http.server, loopback by default).

It never writes the tree; it reads through the derived index (index.py) like every query. Each request first checks
shard mtime/size, the index's own staleness signal; for a changed shard it reads that shard's old rows from the index,
re-indexes it, and diffs old against new rows, so only changed shards are read and the change list ("Recent changes")
names the nodes that were added, removed or edited. Children are served one page at a time; totals come from
per-shard aggregates that are recomputed only for changed shards. A node's detail lists its code links (binds resolved
to files and lines by links.py, linked to the checkout's GitHub blob) and /api/linked answers reverse queries (which
nodes point at a file or symbol), so the capability tree's test points and links show in the same page."""
import json
import os
import subprocess
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ars.agent_workflows_verified.knowledge import index as ix
from ars.agent_workflows_verified.knowledge import card as cards, links, store

PAGE = 100
MAX_EVENTS = 300
STATEMENT_CHARS = 400
PROPOSALS = 30
NAMES = {'capabilities': 'Capability tree'}  # page title per tree root folder; others are the knowledge tree
REPO_URL = os.environ.get('ARS_REPO_URL', '').rstrip('/')
EVIDENCE = ('paper', 'video', 'trial')

_AGG = """SELECT shard, depth, kind, substr(id, 1, instr(id || '.', '.') - 1), count(*),
  sum(kind = 'leaf' AND json_array_length(json, '$.refs') > 0),
  sum(kind = 'leaf' AND EXISTS (SELECT 1 FROM json_each(json, '$.refs') WHERE json_extract(value, '$.kind') = 'paper'))
FROM nodes {where} GROUP BY 1, 2, 3, 4"""


def _row(n, nchild):
    """One line of the tree view: no full refs, statement cut short."""
    refs = n.get('refs', [])
    out = {'id': n['id'], 'kind': n['kind'], 'children': nchild, 'title': n['title']}
    for k in ('summary', 'note', 'aliases', 'split', 'flag', 'example'):
        if n.get(k):
            out[k] = n[k]
    if n.get('tests'):
        out['tests'] = n['tests']
    if n.get('errors'):
        out['errors'] = len(n['errors'])
    if n['kind'] in ('leaf', 'testpoint'):
        cut = lambda st: st[:STATEMENT_CHARS] + ('…' if len(st) > STATEMENT_CHARS else '')
        st = n.get('statement', '')
        out['statement'] = {k: cut(v) for k, v in st.items()} if isinstance(st, dict) else cut(st)
        out['evidence'] = {k: sum(r.get('kind') == k for r in refs) for k in EVIDENCE}
    return out


def _kind_file(spec, repo):
    kind, file = cards.resolve(spec, repo)
    return kind, spec, file


def _what(old, new):
    if old is None:
        return 'added'
    if new is None:
        return 'deleted'
    keys = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    parts = []
    for k in keys:
        if k == 'refs':
            parts.append(f'refs {len(old.get(k, []))}→{len(new.get(k, []))}')
        else:
            parts.append(k)
    return 'changed:  ' + ', '.join(parts)


class Viewer:
    """Index-backed state of one tree root; not thread-safe (the server handles one request at a time)."""

    def __init__(self, root, index_path=None):
        self.root = Path(root)
        self.idx = ix.open_index(self.root, index_path, check_same_thread=False)  # requests are serialised
        self.cards = self._capability_tree()  # node cards and row markers (card.py), as the agent reads them
        self.events = deque(maxlen=MAX_EVENTS)
        self.seq = 0
        self.started = time.time()
        self.agg = {}
        self._aggregate(None)
        self._stats = None

    def close(self):
        self.idx.close()

    # ------------------------------------------------------------ change tracking
    def _shard_rows(self, shard):
        return {i: json.loads(j) for i, j in self.idx.conn.execute('SELECT id, json FROM nodes WHERE shard=?', (shard,))}

    def _aggregate(self, shards):
        conn = self.idx.conn
        if shards is None:
            self.agg = {}
            rows = conn.execute(_AGG.format(where=''))
        else:
            for s in shards:
                self.agg.pop(s, None)
            if not shards:
                return
            rows = conn.execute(_AGG.format(where=f'WHERE shard IN ({",".join("?" * len(shards))})'), list(shards))
        for shard, depth, kind, branch, n, cited, paper in rows:
            self.agg.setdefault(shard, []).append((depth, kind, branch, n, cited or 0, paper or 0))

    def sync(self):
        """Re-index changed shards and log node-level changes; returns the number of new events."""
        conn = self.idx.conn
        current = ix._scan(self.root)
        known = {s: (m, z) for s, m, z in conn.execute('SELECT shard, mtime_ns, size FROM manifest')}
        changed = sorted(s for s in set(current) | set(known) if current.get(s) != known.get(s))
        if not changed:
            return 0
        old = {}
        for s in changed:
            old.update(self._shard_rows(s))
        ix._refresh(conn, self.root, current, known)
        new = {}
        for s in changed:
            new.update(self._shard_rows(s))
        now = time.time()
        before = self.seq
        for node_id in sorted(set(old) | set(new), key=store.key):
            a, b = old.get(node_id), new.get(node_id)
            if a == b:
                continue
            self.seq += 1
            n = b or a
            self.events.append({'seq': self.seq, 'time': now, 'id': node_id, 'parent': n['parent'],
                                'title': n['title'], 'what': _what(a, b)})
        self._aggregate(changed)
        self._stats = None
        return self.seq - before

    # ------------------------------------------------------------------- queries
    def children(self, node_id='', after='', limit=PAGE):
        limit = max(1, min(int(limit), ix.MAX_LIMIT))
        start = ix.skey(after) if after else ''
        rows = self.idx.conn.execute('SELECT json, nchild FROM nodes WHERE parent=? AND skey>? ORDER BY skey LIMIT ?',
                                     (node_id, start, limit + 1)).fetchall()
        out = [_row(json.loads(j), c) for j, c in rows[:limit]]
        for r in out if self.cards else ():
            m = cards.marks(self.idx, r['id'])
            if m:
                r['marks'] = m
        return {'id': node_id, 'rows': out, 'next': out[-1]['id'] if len(rows) > limit else ''}

    def node(self, node_id):
        out = ix.get(self.idx, node_id)
        rows = self.idx.conn.execute('SELECT l.kind, l.target, l.file FROM links l JOIN nodes n ON n.rowid=l.node '
                                     'WHERE n.id=?', (node_id,)).fetchall()
        out['links'] = [self._link(kind, target, file) for kind, target, file in rows]
        if self.cards:  # what the agent reads (english, no maintainers by default), here bilingual and complete
            repo, _ = self._repo()
            c = cards.card(self.idx, node_id, details=True, english=False, repo=repo)
            for g in cards.GROUPS:
                if g in c:
                    c[g]['links'] = [self._link(*_kind_file(spec, repo)) for spec in c[g]['links']]
            for g in ('docs', 'examples'):
                if g in c.get('layers', {}):
                    c['layers'][g]['links'] = [self._link(*_kind_file(spec, repo)) for spec in c['layers'][g]['links']]
            out['card'] = c
        return out

    def _capability_tree(self):
        try:
            return json.loads((self.root / 'schema.json').read_text(encoding='utf-8')).get('tree', '').startswith(
                'ars.captree')
        except (OSError, ValueError):
            return False

    def _link(self, kind, target, file):
        """{bind, target, file, lines?, url?} of one resolved binding."""
        repo, rev = self._repo()
        row = {'bind': kind, 'target': target, 'file': file}
        spec = file if kind == 'gap' else target
        span = next((sp for f, sp in links.spans(repo, 'docs' if kind == 'gap' else kind, spec) if f == file and sp),
                    None) if repo and file else None
        if span:
            row['lines'] = list(span)
        if rev and REPO_URL:
            row['url'] = REPO_URL + '/blob/' + rev + '/' + file.rstrip('/') + (f'#L{span[0]}-L{span[1]}' if span else '')
        return row

    def _repo(self):
        if not hasattr(self, '_rev'):
            self._repo_root = links.repo_root()
            git = subprocess.run(['git', '-C', str(self._repo_root), 'rev-parse', '--abbrev-ref', 'HEAD'],
                                 capture_output=True, text=True)
            self._rev = git.stdout.strip() if git.returncode == 0 and git.stdout.strip() != 'HEAD' else ''
        return self._repo_root, self._rev

    def linked(self, query):
        """Reverse links: nodes whose binds point at a repository path (a folder ends with /) or a symbol/tool."""
        query = query.strip()
        if '/' in query or query.endswith(('.py', '.md', '.json')):
            rows = ix.linked(self.idx, file=query.strip('/') + ('/' if query.endswith('/') else ''),
                             below=query.endswith('/'))
            if not rows and not query.endswith('/'):
                rows = ix.linked(self.idx, file=query.strip('/') + '/', below=True)
        else:
            rows = ix.linked(self.idx, target=query)
        return {'query': query, 'rows': rows}

    def search(self, text, offset=0):
        hits, info = ix.search(self.idx, text, limit=30, offset=offset)
        return {'hits': hits, **info}

    def changes(self, since):
        return {'seq': self.seq, 'started': self.started, 'events': [e for e in self.events if e['seq'] > since]}

    def stats(self):
        if self._stats is not None:
            return self._stats
        levels, branches = {}, {}
        leaves = {'total': 0, 'cited': 0, 'paper': 0}
        for rows in self.agg.values():
            for depth, kind, branch, n, cited, paper in rows:
                levels[depth] = levels.get(depth, 0) + n
                b = branches.setdefault(branch, {})
                b[kind] = b.get(kind, 0) + n
                if kind == 'leaf':
                    leaves['total'] += n
                    leaves['cited'] += cited
                    leaves['paper'] += paper
        conn = self.idx.conn
        facets = conn.execute("SELECT id, nchild FROM nodes WHERE depth=4 AND kind!='leaf' AND id GLOB '2.*.*.4'"
                              ).fetchall()
        s = ix.skey('5.3')
        leaves53 = conn.execute("SELECT count(*) FROM nodes WHERE kind='leaf' AND skey>=? AND skey<?",
                                (s, s + '/')).fetchone()[0]
        titles = self.idx.titles(branches)
        sources = self.root / store.SOURCES
        cards = sum(1 for line in sources.read_text(encoding='utf-8').splitlines() if line.strip()) \
            if sources.exists() else 0
        self._stats = {
            'levels': {str(k): levels[k] for k in sorted(levels)},
            'branches': [{'id': b, 'title': titles.get(b, {'zh': b, 'en': b}), 'kinds': branches[b]}
                         for b in sorted(branches, key=store.key)],
            'leaves': leaves, 'sources': cards,
            'failure': {'facets': len(facets), 'filled': sum(1 for _, c in facets if c),
                        'facet_children': sum(c for _, c in facets), 'leaves_5_3': leaves53}}
        return self._stats


def proposals_view(root, limit=PROPOSALS):
    """<root>/proposals/ for the page, read-only: counts by status and the newest open proposals with their judges
    (the judges decide them; nothing is decided on this page)."""
    from ars.agent_workflows_verified.flows.knowledge_growth.expand import proposals as pq
    rows = pq.listing(root)
    counts = {}
    for p in rows:
        counts[p['status']] = counts.get(p['status'], 0) + 1
    open_ = [p for p in rows if p['status'] in ('queued', 'judged')][::-1][:limit]
    return {'counts': counts, 'open': [
        {'id': p['id'], 'status': p['status'], 'tier': p.get('tier'), 'tool': p.get('tool'), 'parts': p.get('parts'),
         'rationale': (p.get('rationale') or '')[:300], 't': p.get('t'),
         'judges': [{k: j.get(k) for k in ('model', 'verdict', 'rot_risk')} for j in p.get('judges') or []]}
        for p in open_]}


class _Handler(BaseHTTPRequestHandler):
    viewer = None  # set by make_server

    def log_message(self, fmt, *args):  # quiet: the page polls every few seconds
        pass

    def _send(self, code, body, ctype):
        data = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        v = self.viewer
        try:
            if url.path == '/':
                name = NAMES.get(Path(v.root).name, 'Knowledge tree')
                page = PAGE_HTML.replace('Knowledge tree', name)
                if name == 'Capability tree':  # a capability-tree leaf is a capability; its test points are below it
                    page = page.replace("leaf:'leaf'", "leaf:'capability'")
                return self._send(200, page, 'text/html; charset=utf-8')
            v.sync()
            if url.path == '/api/children':
                body = v.children(q.get('id', ''), q.get('after', ''), q.get('limit', PAGE))
            elif url.path == '/api/node':
                body = v.node(q['id'])
            elif url.path == '/api/linked':
                body = v.linked(q.get('q', ''))
            elif url.path == '/api/search':
                body = v.search(q.get('q', ''), int(q.get('offset', 0)))
            elif url.path == '/api/changes':
                body = {**v.changes(int(q.get('since', 0))), 'stats': v.stats()}
            elif url.path == '/api/proposals':
                body = proposals_view(v.root)
            else:
                return self._send(404, '{"error": "not found"}', 'application/json')
        except KeyError as e:
            return self._send(404, json.dumps({'error': f'unknown {e.args[0]}'}), 'application/json')
        except Exception as e:  # a bad query must not stop the viewer
            return self._send(500, json.dumps({'error': f'{type(e).__name__}: {e}'}), 'application/json')
        self._send(200, json.dumps(body, ensure_ascii=False), 'application/json; charset=utf-8')


def make_server(root, index_path=None, host='127.0.0.1', port=18741, tries=9):
    """An HTTPServer on the first free port in [port, port + tries); port 0 picks any free port."""
    viewer = Viewer(root, index_path)
    handler = type('Handler', (_Handler,), {'viewer': viewer})
    last = None
    for p in ([0] if port == 0 else range(port, port + tries)):
        try:
            server = HTTPServer((host, p), handler)
        except OSError as e:
            last = e
            continue
        server.viewer = viewer
        return server
    viewer.close()
    raise OSError(f'no free port in {port}..{port + tries - 1}: {last}')


def serve(root, index_path=None, host='127.0.0.1', port=18741):
    server = make_server(root, index_path, host, port)
    print(f'knowledge viewer: http://{host}:{server.server_port}/  (root {Path(root).resolve()})', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.viewer.close()
    return 0


PAGE_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knowledge tree live view</title>
<style>
:root{--bg:#fafaf8;--panel:#fff;--fg:#1d1d1b;--muted:#6b6b66;--line:#e3e2dc;--accent:#2f6fb3;--hl:#fff3c4;
--ok:#2e7d4f;--bad:#b3412f;--none:#8a8a84;--chip:#f0efe9}
@media (prefers-color-scheme: dark){:root{--bg:#161615;--panel:#1f1f1d;--fg:#e9e8e3;--muted:#a3a29b;--line:#34332f;
--accent:#7fb0e6;--hl:#4a3f12;--ok:#6cc08f;--bad:#e3826f;--none:#8f8e88;--chip:#2a2a27}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0}#live{color:var(--muted);font-size:12px}
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:12px;min-width:0}
h2{font-size:13px;margin:0 0 6px;color:var(--muted);font-weight:600}
input[type=search]{width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
ul.tree{list-style:none;margin:0;padding-left:16px}ul.tree.top{padding-left:0}
.n{padding:2px 4px;border-radius:4px;cursor:pointer}.n:hover{background:var(--chip)}.n.hl{background:var(--hl)}
.n.sel{outline:1px solid var(--accent)}
.tw{display:inline-block;width:14px;color:var(--muted)}.id{color:var(--muted);font-variant-numeric:tabular-nums;margin-right:4px}
.en{color:var(--muted)}.tag{font-size:11px;padding:0 5px;border-radius:8px;background:var(--chip);color:var(--muted);margin-left:4px}
.sup{color:var(--ok)}.uns{color:var(--bad)}.nor{color:var(--none)}
.sub{color:var(--muted);font-size:12px;margin-left:18px}
button.more{margin:2px 0 2px 18px;font-size:12px;background:none;border:1px dashed var(--line);color:var(--accent);border-radius:4px;cursor:pointer}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{padding:2px 4px;text-align:left;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:500}.num{text-align:right;font-variant-numeric:tabular-nums}
#events li,#hits li,#rhits li{font-size:12px;margin-bottom:2px}#events,#hits,#rhits{list-style:none;padding:0;margin:0;max-height:320px;overflow:auto}
a{color:var(--accent);cursor:pointer;text-decoration:none}pre{white-space:pre-wrap;word-break:break-word;font-size:12px;margin:0}
</style></head><body>
<header><h1>Knowledge tree live view</h1><span id="live">connecting…</span></header>
<main><div>
<section><input type="search" id="q" placeholder="Search (as ars knowledge search: Chinese substrings, typo-tolerant English, a blank means AND)"><ul id="hits"></ul></section>
<section><input type="search" id="rq" placeholder="Code lookup: a file path (a folder ends with /), symbol or tool name; lists the nodes that point to it"><ul id="rhits"></ul></section>
<section><h2>Tree</h2><ul class="tree top" id="tree"></ul></section>
</div><div>
<section><h2>Statistics</h2><div id="stats"></div></section>
<section><h2>Recent changes (since this page opened)</h2><ul id="events"><li class="en">none yet</li></ul></section>
<section><h2>Node</h2><div id="detail" class="en">Click a node to see it</div></section>
<section><h2>Step proposals (read-only)</h2><ul id="ladder"></ul></section>
</div></main>
<script>
const $=s=>document.querySelector(s);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const KIND={category:'category',decompose:'parts',choice:'choice',leaf:'leaf',testpoint:'test point'};
let since=0, loaded=false; const touched=new Set(), open=new Map(); // open: id -> {ul, count}
async function api(p){const r=await fetch(p,{cache:'no-store'});const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
// a node text: {zh, en}, {en} (English-only prose) or a plain English string; the English one is shown
const tz=v=>v==null?'':typeof v==='string'?v:(v.en||v.zh||'');
const both=v=>v==null?'':typeof v==='string'?esc(v):esc(v.en||v.en);
function rowHtml(r){
  let h=`<span class="tw">${r.children?'▸':'·'}</span><span class="id">${esc(r.id)}</span>${esc(r.title.en)}`;
  h+=`<span class="tag">${KIND[r.kind]||r.kind}</span>`+(r.flag?`<span class="tag" title="${esc(r.flag)}">flagged</span>`:'');
  if(r.children) h+=`<span class="tag">${r.children} Children</span>`;
  if(r.errors) h+=`<span class="tag">${r.errors} Error</span>`;
  if(r.kind==='leaf'&&(r.evidence.paper||r.evidence.video||r.evidence.trial)){const e=r.evidence;
    h+=`<span class="tag sup">Evidence: papers ${e.paper} · videos ${e.video} · trials ${e.trial}</span>`}
  if(r.marks) h+=`<span class="tag">${esc(r.marks)}</span>`;
  const sub=tz(r.statement)||tz(r.summary);
  if(sub) h+=`<div class="sub">${esc(sub)}</div>`;
  if(r.tests) h+=`<div class="sub">Tests: ${esc(r.tests.en)}</div>`;
  if(r.example) h+=`<div class="sub">Example: ${esc(tz(r.example))}</div>`;
  if(r.split) h+=`<div class="sub">Next level by: ${esc(r.split.en)}</div>`;
  if(r.note) h+=`<div class="sub">Boundary: ${esc(tz(r.note))}</div>`;
  return h}
function li(r){const el=document.createElement('li');el.dataset.id=r.id;el.dataset.children=r.children;
  const d=document.createElement('div');d.className='n'+(touched.has(r.id)?' hl':'');d.innerHTML=rowHtml(r);
  d.onclick=()=>{toggle(el);detail(r.id)};el.appendChild(d);return el}
const parentOf=k=>k.includes('.')?k.slice(0,k.lastIndexOf('.')):'';
async function load(id,ul,count){ // (re)load the first `count` children of id into ul, page by page
  const reopen=[...open.keys()].filter(k=>k!==id&&(id===''?k!=='':k.startsWith(id+'.'))).sort((a,b)=>a.split('.').length-b.split('.').length);
  reopen.forEach(k=>open.delete(k));
  ul.innerHTML='';let after='',n=0;count=Math.max(count||100,1);
  while(n<count){const j=await api(`/api/children?id=${encodeURIComponent(id)}&after=${encodeURIComponent(after)}&limit=${Math.min(200,count-n)}`);
    j.rows.forEach(r=>ul.appendChild(li(r)));n+=j.rows.length;after=j.next;
    if(!after)break;}
  if(after){const b=document.createElement('button');b.className='more';b.textContent='more…';
    b.onclick=async e=>{e.stopPropagation();b.remove();const j=await api(`/api/children?id=${encodeURIComponent(id)}&after=${encodeURIComponent(after)}`);
      j.rows.forEach(r=>ul.appendChild(li(r)));open.get(id).count+=j.rows.length;if(j.next){after=j.next;ul.appendChild(b)}};
    ul.appendChild(b)}
  open.set(id,{ul,count:n});
  for(const k of reopen){const el=document.querySelector(`li[data-id="${CSS.escape(k)}"]`);if(el&&!open.has(k))await toggle(el,true)}}
async function toggle(el,force){const id=el.dataset.id;if(el.dataset.children==='0')return;
  const tw=el.querySelector('.tw');
  if(open.has(id)&&!force){open.get(id).ul.remove();[...open.keys()].filter(k=>k===id||k.startsWith(id+'.')).forEach(k=>open.delete(k));tw.textContent='▸';return}
  if(open.has(id))return;const ul=document.createElement('ul');ul.className='tree';el.appendChild(ul);tw.textContent='▾';await load(id,ul,100)}
// a capability-tree card (card.py): the agent's view, with the maintainers group folded
const GROUP={use:'Use',see:'Example',limits_cost:'Limits and cost',maintainers:'Maintainers (code, fields, tests)'};
const linkLi=l=>`<li><span class="tag">${esc(l.bind)}</span> ${l.url?`<a href="${esc(l.url)}" target="_blank" rel="noopener">${esc(l.target)}</a>`:esc(l.target)}${l.file&&l.file!==l.target?` <span class="en">${esc(l.file)}${l.lines?':'+l.lines.join('-'):''}</span>`:''} <a class="rev" data-q="${esc(l.file)}">Look up</a></li>`;
function cardHtml(c){let h='';
  if(c.entry){const e=typeof c.entry==='string'?{kind:c.entry}:c.entry;h+=e.kind==='none'?`<p><b>entry: </b>none</p>`+(e.missing?`<details><summary class="en">maintenance</summary><p class="en">${esc(e.missing)}</p></details>`:''):`<h2>Entry</h2><p><span class="tag">${esc(e.kind)}</span>${e.from?` <span class="en">(inherited from ${esc(e.from)})</span>`:''}</p>`+(e.ref?`<p><code>${esc(e.ref)}</code></p>`:'')+(e.run?`<pre>${esc(e.run)}</pre>`:'')+(e.goal?`<p>Check: <span class="en">${esc(e.goal)}</span></p>`:'')}
  if(c.goal)h+=`<h2>Goal</h2><pre>${esc(JSON.stringify(c.goal))}</pre>`;
  if(c.how_to_use)h+=`<h2>How to use</h2><p>${both(c.how_to_use)}</p>`;
  if(c.tests)h+=`<p>Tests: ${both(c.tests)}</p>`;
  if(c.params)h+='<h2>Generator arguments</h2><ul>'+Object.entries(c.params).map(([k,v])=>`<li><code>${esc(k)}</code> ${v&&v.meaning?`${esc(JSON.stringify(v.value))}${v.unit?' '+esc(v.unit):''} — ${esc(v.meaning)}`:esc(JSON.stringify(v))}</li>`).join('')+'</ul>'+(c.params_rule?`<p class="en">${esc(c.params_rule)}</p>`:'');
  if(c.testpoints)h+=`<h2>Test points (${c.testpoints.length})</h2><ul>`+c.testpoints.map(t=>`<li><a class="tp" data-id="${esc(t.id)}">${esc(t.id)}</a>${t.entry?` <span class="tag">${esc(t.entry)}</span>`:''} ${esc(t.title.en)}${t.goal?` — Goal: ${esc(t.goal.en||t.goal)}`:''}${t.run?`<pre>${esc(t.run)}</pre>`:''}${t.tests?` — tests: ${esc(t.tests.en)}`:''}</li>`).join('')+'</ul>'+(c.testpoints_more?`<p class="en">${esc(c.testpoints_more)}</p>`:'');
  if(c.cost)h+=`<h2>Cost</h2><p>${both(c.cost)}</p>`;
  if(c.limits)h+='<h2>Limits</h2><ul>'+c.limits.map(x=>`<li>${esc(x)}</li>`).join('')+'</ul>';
  if(c.errors)h+=`<h2>Common errors (${c.errors.length})</h2><ul>`+c.errors.map(e=>`<li><code>${esc(e.signature)}</code> — ${esc(e.cause)} <b>Fix:</b> ${esc(e.fix)}</li>`).join('')+'</ul>';
  if(c.layers){const L=c.layers;h+='<h2>How to build</h2>';
    const gens=L.generator?[].concat(L.generator):[];
    if(gens.length)h+='<h3>Generator</h3><ul>'+gens.map(g=>`<li><code>${esc(g.call||g.ref)}</code>${g.purpose?` <span class="en">— ${esc(g.purpose)}</span>`:''}${g.run?`<pre>${esc(g.run)}</pre>`:''}</li>`).join('')+'</ul>';
    if(L.building_blocks)h+='<h3>Building blocks</h3><ul>'+L.building_blocks.map(b=>`<li><span class="tag" title="${b.kind==='tool'?'Agent tools':'Framework code (for scripts of the building agent)'}">${esc(b.kind)}</span> <code>${esc(b.call)}</code>${b.purpose?` <span class="en">— ${esc(b.purpose)}</span>`:''}</li>`).join('')+'</ul>';
    for(const [g,zh] of [['docs','Documents'],['examples','Example']])if(L[g]){const x=L[g];
      h+=`<h3>${zh} <span class="en">${x.from?`inherited from ${esc(x.from)} `:''} — ${esc(x.why)}</span></h3><ul>`+x.links.map(linkLi).join('')+'</ul>'}}
  for(const g of ['limits_cost','maintainers'])if(c[g]){const x=c[g];
    const head=`${GROUP[g]} <span class="en">${x.from?`inherited from ${esc(x.from)} `:''} — ${esc(x.why)}</span>`;
    const body='<ul>'+x.links.map(linkLi).join('')+'</ul>';
    h+=g==='maintainers'?`<details><summary><b>${head}</b> (${x.links.length})</summary>${body}</details>`:`<h2>${head}</h2>${body}`}
  if(c.related)h+='<h2>Related nodes</h2><ul>'+c.related.map(r=>`<li><a class="tp" data-id="${esc(r.id)}">${esc(r.id)}</a> ${esc(r.type)} ${esc(tz(r.title))}${r.when?` <span class="en">— ${esc(r.when)}</span>`:''}</li>`).join('')+'</ul>';
  return h}
async function detail(id){try{const n=await api(`/api/node?id=${encodeURIComponent(id)}`);
  document.querySelectorAll('.n.sel').forEach(x=>x.classList.remove('sel'));
  const el=document.querySelector(`li[data-id="${CSS.escape(id)}"] > .n`);if(el)el.classList.add('sel');
  const path=(n.path||[]).map(p=>esc(p.title.en)).join(' › ');
  let h=`<div><b>${esc(n.id)} ${esc(n.title.en)}</b></div><div class="en">${path}</div>`;
  if(n.summary)h+=`<p>${both(n.summary)}</p>`;
  if(n.statement)h+=`<p>${both(n.statement)}</p>`;if(n.example)h+=`<p>Example: ${both(n.example)}</p>`;if(n.split)h+=`<p class="en">Next level by: ${esc(n.split.en)}</p>`;if(n.note)h+=`<p class="en">Boundary: ${both(n.note)}</p>`;
  if(n.refs&&n.refs.length){h+='<h2>Evidence</h2><ul>'+n.refs.map(r=>`<li>[${esc(r.kind)}] ${esc(r.source||r.dataset||r.run)} · ${esc(r.locator||r.segment||r.record)}${r.gist?' — '+esc(r.gist):''}</li>`).join('')+'</ul>'}
  if(n.card)h+=cardHtml(n.card);else{
  if(n.tests)h+=`<p>Tests: ${both(n.tests)}</p>`;
  if(n.params)h+=`<h2>Generator arguments</h2><pre>${esc(JSON.stringify(n.params))}</pre>`;
  if(n.links&&n.links.length){h+='<h2>Code links</h2><ul>'+n.links.map(l=>`<li><span class="tag">${esc(l.bind)}</span> ${l.url?`<a href="${esc(l.url)}" target="_blank" rel="noopener">${esc(l.target)}</a>`:esc(l.target)} <span class="en">${esc(l.file)}${l.lines?':'+l.lines.join('-'):''}</span> <a class="rev" data-q="${esc(l.file)}">Look up</a></li>`).join('')+'</ul>';}
  if(n.errors&&n.errors.length){h+='<h2>Common errors</h2><ul>'+n.errors.map(e=>`<li><code>${esc(e.signature)}</code> — ${esc(e.cause)} <b>Fix:</b> ${esc(e.fix)}</li>`).join('')+'</ul>'}
  for(const k of ['cost','limits'])if(n[k])h+=`<pre>${k} ${esc(JSON.stringify(n[k]))}</pre>`;
  if(n.usage)h+=`<p class="en">Use: read ${n.usage.retrieved} · drawn ${n.usage.chosen} · succeeded ${n.usage.succeeded}</p>`;
  if(n.tags&&Object.keys(n.tags).length)h+=`<pre>tags ${esc(JSON.stringify(n.tags))}</pre>`;
  }
  $('#detail').innerHTML=h;
  $('#detail').querySelectorAll('a.tp').forEach(a=>a.onclick=()=>reveal(a.dataset.id));
  $('#detail').querySelectorAll('a.rev').forEach(a=>a.onclick=()=>{$('#rq').value=a.dataset.q;rlookup(a.dataset.q)})}catch(e){$('#detail').textContent=String(e)}}
async function rlookup(q){if(!q){$('#rhits').innerHTML='';return}
  try{const j=await api(`/api/linked?q=${encodeURIComponent(q)}`);
    $('#rhits').innerHTML=j.rows.length?'':'<li class="en">No node points to it</li>';
    j.rows.forEach(r=>{const x=document.createElement('li');x.innerHTML=`<a>${esc(r.id)}</a> ${esc(r.title.en)} <span class="en">${KIND[r.kind]||r.kind} · ${esc(r.bind)} ${esc(r.target)}</span>`;
      x.querySelector('a').onclick=()=>reveal(r.id);$('#rhits').appendChild(x)})}catch(err){$('#rhits').innerHTML=`<li class="uns">${esc(err.message)}</li>`}}
let rtimer;$('#rq').addEventListener('input',e=>{clearTimeout(rtimer);rtimer=setTimeout(()=>rlookup(e.target.value.trim()),300)});
async function reveal(id){const parts=id.split('.');let parent='';
  for(let i=1;i<=parts.length;i++){const cur=parts.slice(0,i).join('.');
    let el=document.querySelector(`li[data-id="${CSS.escape(cur)}"]`);
    for(let k=0;!el&&k<20;k++){const ul=parent?open.get(parent)&&open.get(parent).ul:$('#tree');const b=ul&&ul.querySelector(':scope > button.more');if(!b)break;
      b.click();await new Promise(r=>setTimeout(r,300));el=document.querySelector(`li[data-id="${CSS.escape(cur)}"]`)}
    if(!el)break;if(i<parts.length)await toggle(el,true);parent=cur}
  const el=document.querySelector(`li[data-id="${CSS.escape(id)}"]`);if(el)el.scrollIntoView({block:'center'});detail(id)}
function stats(s){const L=s.leaves,F=s.failure;
  let h='<table><tr><th>Level</th>'+Object.keys(s.levels).map(k=>`<th class="num">${k}</th>`).join('')+'</tr><tr><td>Nodes</td>'+
    Object.values(s.levels).map(v=>`<td class="num">${v}</td>`).join('')+'</tr></table><br>';
  h+='<table><tr><th>Branch</th><th class="num">category</th><th class="num">parts</th><th class="num">choice</th><th class="num">leaf</th></tr>'+
    s.branches.map(b=>`<tr><td>${esc(b.id)} ${esc(b.title.en)}</td>`+['category','decompose','choice','leaf'].map(k=>`<td class="num">${b.kinds[k]||0}</td>`).join('')+'</tr>').join('')+'</table><br>';
  h+=`<table><tr><th>Pilot progress</th><th class="num"></th></tr><tr><td>Source cards</td><td class="num">${s.sources}</td></tr>
    <tr><td>Leaves in total</td><td class="num">${L.total}</td></tr><tr><td class="sup">With a reference (optional)</td><td class="num">${L.cited}</td></tr>
    <tr><td class="sup">of these with a paper</td><td class="num">${L.paper}</td></tr>
    <tr><td>Failure aspects 2.x.y.4 with children</td><td class="num">${F.filled} / ${F.facets} (in total ${F.facet_children} children)</td></tr>
    <tr><td>Leaves under 5.3</td><td class="num">${F.leaves_5_3}</td></tr></table>`;
  $('#stats').innerHTML=h}
function time(t){return new Date(t*1000).toLocaleTimeString('en-GB',{hour12:false})}
async function poll(){try{const j=await api(`/api/changes?since=${since}`);
  if(!loaded){since=j.seq;loaded=true}else if(j.events.length){
    const box=$('#events');if(box.querySelector('.en'))box.innerHTML='';
    const parents=new Set();
    j.events.forEach(e=>{touched.add(e.id);parents.add(e.parent);parents.add(e.parent.includes('.')?e.parent.slice(0,e.parent.lastIndexOf('.')):'');
      const x=document.createElement('li');x.innerHTML=`${time(e.time)} <a>${esc(e.id)}</a> ${esc(e.title.en)} <span class="en">${esc(e.what)}</span>`;
      x.querySelector('a').onclick=()=>reveal(e.id);box.prepend(x)});
    since=j.seq;
    for(const p of parents){if(p===''){await load('',$('#tree'),open.get('')?open.get('').count:100)}
      else if(open.has(p)){await load(p,open.get(p).ul,open.get(p).count)}}}
  stats(j.stats);$('#live').textContent='Live · updated  '+time(Date.now()/1000);
  }catch(e){$('#live').textContent='Connection lost: '+e.message}}
async function ladderQ(){try{const j=await api('/api/proposals');const c=Object.entries(j.counts).map(([k,v])=>`${esc(k)} ${v}`).join(' · ');
  $('#ladder').innerHTML=(c?`<li class="en">${c}</li>`:'<li class="en">No proposals</li>')+j.open.map(p=>`<li><b>${esc(p.id)}</b> ${esc(p.status)} ${esc(p.tier)} ${esc((p.parts||[]).map(x=>x.kind+' '+x.node).join(', '))} <span class="en">${esc(p.judges.map(x=>x.verdict+'/'+x.rot_risk).join(' '))} ${esc(p.rationale)}</span></li>`).join('')}catch(e){}}
let timer;$('#q').addEventListener('input',e=>{clearTimeout(timer);timer=setTimeout(async()=>{const q=e.target.value.trim();
  if(!q){$('#hits').innerHTML='';return}
  try{const j=await api(`/api/search?q=${encodeURIComponent(q)}`);
    $('#hits').innerHTML=j.hits.length?'':'<li class="en">No results</li>';
    j.hits.forEach(h=>{const x=document.createElement('li');x.innerHTML=`<a>${esc(h.id)}</a> ${esc(h.title.en)} <span class="en">${h.fuzzy?`~${h.match.toFixed(2)} `:''}· ${KIND[h.kind]||h.kind} · ${h.path.map(p=>esc(p.title.en)).join(' › ')}</span>`;
      x.querySelector('a').onclick=()=>reveal(h.id);$('#hits').appendChild(x)});
    if(j.fuzzy)$('#hits').insertAdjacentHTML('beforeend','<li class="en">(fuzzy: the exact results do not fill a page; ~ gives the share of the query that matched)</li>');
    if(j.broad)$('#hits').insertAdjacentHTML('beforeend','<li class="en">(many matches: ordered by field, then tree order; more words rank by relevance)</li>');
    for(const [w,a] of Object.entries(j.typos||{}))$('#hits').insertAdjacentHTML('beforeend',`<li class="en">(spelling: ${esc(w)} → ${esc(a.join(', '))})</li>`)
  }catch(err){$('#hits').innerHTML=`<li class="uns">${esc(err.message)}</li>`}},250)});
(async()=>{await load('',$('#tree'),100);await poll();ladderQ();setInterval(poll,3000);setInterval(ladderQ,15000)})();
</script></body></html>
"""
