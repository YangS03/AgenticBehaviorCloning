"""Automatic QC of one ars.video-analysis.v2 reply (post-processing; the schema itself is enforced by the backend).

check(analysis, duration, annotation) -> {'errors', 'warnings', 'counts', 'restatement'}:
times inside the clip and ordered (steps in their task, sub-actions in their step, micro-actions per hand); card
text rules (no digits, no object names of this clip, no brand-like capitalised words); repeated evidence sentences
across cards; and how much of the output restates the annotation (labels nearly equal to annotation lines, shared
word 3-grams, segment boundaries copied from annotation boundaries). Restatement and card-wording findings are
warnings; structure, times, digits and repeated evidence are errors."""
import re

from ars.agent_workflows_verified.knowledge.store import brand_words

STOP = set('a an the of to and or in on at by for with from into onto over under is are be was it its this that as '
           'while then so than not no his her their one two left right hand hands both'.split())
GENERIC = set('object objects hand hands tool tools container surface item items part parts edge edges side top bottom '
              'handle lid rim base piece pieces thing things table floor ground wall support fixture cloth sheet cord '
              'liquid grains paste region water fabric'.split())
RESTATE_LABEL = 0.5   # share of labels nearly equal to an annotation line
RESTATE_NGRAM = 0.3   # share of label/purpose word 3-grams found in the annotation
RESTATE_BOUNDS = 0.7  # share of step/sub-action boundaries within BOUND_S of an annotation boundary
BOUND_S = 0.25


def words(s):
    return [w for w in re.findall(r'[a-z]+', str(s).lower()) if w not in STOP]


def _tok(s):
    """English words plus CJK character bigrams, so Chinese annotations are compared too."""
    c = re.findall(r'[一-鿿]', str(s))
    return words(s) + [c[i] + c[i + 1] for i in range(len(c) - 1)]


def _jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def _grams(ws, n=3):
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def annotation_lines(text):
    """(start, end, text) of every timed line `a-b text` of an annotation text."""
    out = []
    for line in (text or '').splitlines():
        m = re.match(r'\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s+(.*)', line)
        if m:
            out.append((float(m.group(1)), float(m.group(2)), m.group(3)))
    return out


def check(A, duration, annotation=''):
    E, W = [], []
    st = A.get('status')
    dur = float(duration or (A.get('clip') or {}).get('duration_s') or 1e9)

    def tchk(t, where):
        if not (isinstance(t, list) and len(t) == 2 and all(isinstance(x, (int, float)) for x in t)):
            E.append(f'{where}: t must be [start, end]')
            return None
        if t[0] > t[1] + 1e-6:
            E.append(f'{where}: start {t[0]} > end {t[1]}')
        if t[0] < -0.05 or t[1] > dur + 0.5:
            E.append(f'{where}: time {t} outside the clip [0, {dur}]')
        return t

    if st == 'skipped' and not str(A.get('skip_reason', '')).strip():
        E.append('a skipped clip needs skip_reason')
    tasks = (A.get('hierarchy') or {}).get('tasks') or []
    if st == 'final' and not tasks:
        E.append('hierarchy.tasks is empty')
    n = dict(tasks=len(tasks), steps=0, sub_actions=0, micro=0)
    labels, bounds = [], []
    for T in tasks:
        tt = tchk(T.get('t'), f"task {T.get('id')}")
        labels.append(T.get('label', ''))
        prev = -1
        for S in T.get('steps') or []:
            n['steps'] += 1
            s = tchk(S.get('t'), f"step {S.get('id')}")
            labels.append(S.get('label', ''))
            if s:
                bounds += s
                if s[0] < prev - 1e-6:
                    E.append(f"step {S.get('id')} starts before the previous step")
                prev = s[0]
                if tt and (s[0] < tt[0] - 0.5 or s[1] > tt[1] + 0.5):
                    E.append(f"step {S.get('id')} {s} outside its task {tt}")
            for SA in S.get('sub_actions') or []:
                n['sub_actions'] += 1
                a = tchk(SA.get('t'), f"sub-action {SA.get('id')}")
                labels.append(SA.get('label', ''))
                if a:
                    bounds += a
                    if s and (a[0] < s[0] - 0.5 or a[1] > s[1] + 0.5):
                        E.append(f"sub-action {SA.get('id')} {a} outside its step {s}")
                last = {}
                for M in SA.get('micro') or []:
                    n['micro'] += 1
                    m = tchk(M.get('t'), f"micro in {SA.get('id')}")
                    if m:
                        for h in (['left', 'right'] if M.get('hand') == 'both' else [M.get('hand')]):
                            if m[0] < last.get(h, -1) - 1e-6:
                                E.append(f"micro in {SA.get('id')}: {h} hand micro-actions not ordered at {m}")
                            last[h] = m[0]
                        if a and (m[0] < a[0] - 0.5 or m[1] > a[1] + 0.5):
                            W.append(f"micro {m} outside its sub-action {a} ({SA.get('id')})")
    for key in ('role_timeline', 'contacts', 'env_contacts', 'state_changes', 'gaze', 'errors_corrections',
                'constraints', 'annotation_comparison', 'frames_used'):
        for i, x in enumerate(A.get(key) or []):
            if 't' in x:
                tchk(x['t'], f'{key}[{i}]')
    names = set()
    for o in (A.get('scene') or {}).get('objects') or []:
        head = words(o.get('name', ''))[-1:]  # the head noun; modifiers such as 'folded' or 'upper' are not names
        names |= {w for w in head if w not in GENERIC and len(w) > 2}
    seen = {}
    cards = A.get('cards') or []
    if st == 'final' and not cards:
        W.append('final analysis has no cards')
    for c in cards:
        cid = c.get('id', '?')
        text = ' '.join(str(c.get(k, '')) for k in ('title', 'statement', 'depends_on', 'mechanism', 'applies_when'))
        if re.search(r'\d', text + str(c.get('example', ''))):
            E.append(f'card {cid}: digits in the card text')
        hit = sorted(names & set(words(text)))
        if hit:
            W.append(f'card {cid}: object names of this clip {hit} (name the class instead)')
        caps = [w for k in ('title', 'statement', 'depends_on', 'mechanism', 'applies_when', 'example')  # sentence starts excluded
                for w in brand_words(str(c.get(k, '')))]
        if caps:
            W.append(f'card {cid}: capitalised words (brand or instance?) {caps[:5]}')
        if not re.match(r'^\d+(\.\d+)*$', str(c.get('proposed_parent', ''))):
            E.append(f'card {cid}: proposed_parent must be a tree id')
        evs = c.get('evidence') or []
        if not evs:
            E.append(f'card {cid}: no evidence')
        for e in evs:
            tchk(e.get('t'), f'card {cid} evidence')
            key = ' '.join(words(e.get('what', '')))
            if key and key in seen and seen[key] != cid:
                E.append(f'card {cid}: evidence sentence repeated from card {seen[key]}')
            seen.setdefault(key, cid)
    R = dict(label_restate=None, ngram_overlap=None, boundary_match=None, n_ann=0)
    al = annotation_lines(annotation)
    R['n_ann'] = len(al)
    if annotation and st == 'final':
        lab = [_tok(x) for x in labels if x]
        if al and lab:
            R['label_restate'] = round(sum(1 for L in lab if max(_jac(L, _tok(x[2])) for x in al) >= 0.6) / len(lab), 3)
            out = []
            for T in tasks:
                for S in T.get('steps') or []:
                    out += words(S.get('label', '') + ' ' + S.get('purpose', ''))
                    for SA in S.get('sub_actions') or []:
                        out += words(SA.get('label', '') + ' ' + SA.get('purpose', ''))
            g = _grams(out)
            R['ngram_overlap'] = round(len(g & _grams(words(annotation))) / max(1, len(g)), 3)
            ab = [x for a in al for x in (a[0], a[1])]
            if bounds:
                R['boundary_match'] = round(sum(1 for b in bounds if min(abs(b - x) for x in ab) <= BOUND_S) / len(bounds), 3)
            if R['label_restate'] > RESTATE_LABEL:
                W.append(f"RESTATE: {R['label_restate']:.0%} of labels nearly equal an annotation line")
            if R['ngram_overlap'] > RESTATE_NGRAM:
                W.append(f"RESTATE: {R['ngram_overlap']:.0%} of label/purpose 3-grams occur in the annotation")
            if R['boundary_match'] is not None and R['boundary_match'] > RESTATE_BOUNDS and len(bounds) > 6:
                W.append(f"RESTATE: {R['boundary_match']:.0%} of boundaries coincide with annotation boundaries")
        if not A.get('annotation_comparison'):
            W.append('the clip has an annotation but annotation_comparison is empty')
    return dict(errors=E, warnings=W, counts=n, cards=len(cards), restatement=R)
