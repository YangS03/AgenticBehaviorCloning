"""Search a published asset-library index from a build session."""
import argparse
import json
import re
import sys
from pathlib import Path


def words(text):
    tokens=re.findall(r'[a-z]+',text.lower())
    return {w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith('ss') else w for w in tokens}


def search(rows, query, filters):
    filters=dict(filters)
    text=query.lower()
    if re.search(r'\b(non[- ]?gated|ungated)\b',text):
        filters.setdefault('gated',False)
        text=re.sub(r'\b(non[- ]?gated|ungated)\b','',text)
    for fmt in ('glb','mjcf'):
        if fmt in words(text): filters.setdefault('format',fmt)
    for kind in ('open','attribution','gated'):
        if re.search(r'\b'+kind+r' (licen[cs]e|assets?)\b',text): filters.setdefault('license',kind)
    tokens = words(text) - set('a an the for is with about tall wide deep cm mm m of in and unit object asset find me glb mjcf license licence open attribution gated'.split())
    joints = set(filters.get('joints',[]))
    for token,kind in [('hinge','hinge'),('hinged','hinge'),('sliding','slide')]:
        if token in tokens:
            joints.add(kind)
            tokens.remove(token)
    motion = filters.get('articulated')
    if 'rigid' in tokens or 'articulated' in tokens:
        motion = 'articulated' in tokens
        tokens -= {'rigid','articulated'}
    sizes = dict(filters.get('dimensions_m',{}))
    for amount,unit,axis in re.findall(r'(\d+(?:\.\d+)?)\s*(mm|cm|m)\s*(tall|wide|deep)',query.lower()):
        sizes[{'wide':'width','deep':'depth','tall':'height'}[axis]] = float(amount)*{'mm':.001,'cm':.01,'m':1}[unit]
    colors = tokens & set('black white gray grey red orange yellow green blue purple brown pink tan cyan magenta'.split())
    product_words = tokens - colors
    matches = []
    for r in rows:
        if r['status'] not in ('qualified','deviation'): continue
        if 'max_col02_mm' in filters:
            mm=r.get('worst_col02_mm')
            if mm is None or mm>filters['max_col02_mm']: continue
        if 'gated' in filters and r['gated']!=filters['gated']: continue
        if filters.get('format') and not r['outputs'].get(filters['format']): continue
        if filters.get('source') and r['source'] != filters['source']: continue
        path = '/'.join(r['category_path']).lower()
        category = filters.get('category','').lower().strip('/')
        if category and path != category and not path.startswith(category+'/'): continue
        if not set(filters.get('tags',[])).issubset(r['tags']): continue
        if motion is not None and r['articulated'] is not motion: continue
        if not joints.issubset({j['type'] for j in r['joints'] or []}): continue
        license_id = r['license'].upper()
        classes = {'gated'} if r['gated'] else set()
        if license_id.startswith(('CC-BY','APACHE')): classes.add('attribution')
        if not r['gated'] and ('-NC' not in license_id and '-ND' not in license_id and license_id.startswith(('CC0','CC-BY','APACHE','MIT'))): classes.add('open')
        if filters.get('license') and filters['license'] not in classes: continue
        if any(not (r['render_checks'] or {}).get(k,{}).get('foreground_pixels') for k in filters.get('renderers',[])): continue
        reasons=[]
        score=0.
        for axis,value in sizes.items():
            if r['dimensions_m'] is None: break
            actual=r['dimensions_m'][('width','depth','height').index(axis)]
            tolerance=filters.get('tolerance_m',value*.2)
            distance=abs(actual-value)
            if distance>tolerance: break
            reasons.append(f'{axis} {actual:.4f} m')
            score+=1-distance/max(tolerance,1e-9)
        else:
            labels=words(' '.join([r['name'],path,*r['tags']]))
            hits=tokens & labels
            if tokens and not ((product_words or tokens) & hits): continue
            reasons.extend(sorted(hits|joints))
            reasons.extend(str(filters[k]) for k in ('source','tags','category','license','renderers') if filters.get(k))
            if motion is not None: reasons.append('articulated' if motion else 'rigid')
            score+=len(hits)*2+bool(r['outputs'].get('mjcf'))+(r['status']=='qualified')
            matches.append(dict(r,qualification=r['status'],score=round(score,4),reasons=reasons,
                                unmatched_attributes=sorted(colors - hits)))
    return sorted(matches,key=lambda r:(r['qualification']!='qualified',r['worst_col02_mm'] if r['qualification']=='deviation' else 0,-r['score'],r['name'],r['source']))


FILTER_KEYS = ("source, category, tags, format, joints, articulated, license, gated, renderers, "
               "dimensions_m, tolerance_m")
# The library's own quality bookkeeping (qualification, the COL-02 measurement and its witness, inferred joint limits).
# The ranking above uses it; a build session never sees it: a scene is judged by how the scene behaves.
# The library tools (tools/asset_library) keep every field, and search() still takes the max_col02_mm filter.
INTERNAL_FIELDS = ('status', 'qualification', 'worst_col02_mm', 'blocking_body', 'direction', 'witness_part_m', 'feature')
INTERNAL_JOINT_FIELDS = ('limit_status',)


def agent_view(hit):
    """One search hit without the library's internal quality fields."""
    shown = {k: v for k, v in hit.items() if k not in INTERNAL_FIELDS}
    if shown.get('joints'):
        shown['joints'] = [{k: v for k, v in j.items() if k not in INTERNAL_JOINT_FIELDS} for j in shown['joints']]
    return shown


def query_args(parser):
    parser.add_argument('query', nargs='?', default='',
                        help="name or category words; also understands rigid/articulated, hinge/sliding, glb/mjcf, '12 cm tall'")
    parser.add_argument('--filters', type=json.loads, default={},
                        help=f'JSON object with keys: {FILTER_KEYS}')
    parser.add_argument('--limit', type=int, default=10, help='max results (default 10)')


NO_LIBRARY = ('No asset library is installed (no index at {index}), so there are no hits; '
              'install one with: ars assets library install')


def matches(args):
    rows = json.loads(args.index.read_text(encoding='utf-8-sig'))
    return search(rows, args.query, args.filters)[:args.limit]


def main(argv=None):
    from ars.world.assets.library import records as library
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, help='catalogue index.json (default: the asset_library setting, see ars.world.assets.library.records)')
    query_args(parser)
    args = parser.parse_args(argv)
    if args.index is not None:
        if not args.index.is_file():
            parser.error(f'no index at {args.index}')
        return [agent_view(h) for h in matches(args)]
    config = library.settings()
    args.index = library.index_path(config)
    if not args.index.is_file():
        print(NO_LIBRARY.format(index=args.index), file=sys.stderr)
        return []
    hits = matches(args)
    if config.get('host'):
        # The sheets live on the library host: copy the ones of these hits into the local cache.
        sheets = library.fetch(config, sorted({h['six_view_sheet'] for h in hits if h.get('six_view_sheet')}))
        hits = [dict(h, six_view_sheet=str(sheets[h['six_view_sheet']]) if h.get('six_view_sheet') else None) for h in hits]
    return [agent_view(h) for h in hits]


if __name__ == '__main__':
    try:
        print(json.dumps(main()))
    except ValueError as exc:  # LibraryError: unreachable host, bad setting
        print(json.dumps({'error': str(exc)}))
        raise SystemExit(1)
