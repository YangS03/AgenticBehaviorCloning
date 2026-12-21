"""Export a read-only catalogue snapshot or rank matching asset records."""
import argparse
import json
from pathlib import Path
from ars.world.assets.library.retrieve import FILTER_KEYS, matches, query_args, search

FIELDS = ('asset_id','source','name','category','category_path','tags','dimensions_m','articulated','joints',
          'license','attribution','gated','thumbnail','six_view_sheet','thumbnail_kind','outputs','render_checks','status','mass_guess_kg','density_kg_m3','friction','qualification','worst_col02_mm','blocking_body','direction','witness_part_m','feature','reasons')

# Library-internal quality fields: this tool prints them; ars.world.assets.library.retrieve (the build-session search) drops them.
INTERNAL = ('max_col02_mm','status','qualification','worst_col02_mm','blocking_body','direction','witness_part_m','feature')


def snapshot(root):
    from tree import records
    from ars.agent_workflows_verified.knowledge import store
    tree = store.load(root)
    for record in records(root):
        category = record['category'].split('.')
        record['category_path'] = [tree.get('.'.join(category[:i]))['title']['en'] for i in range(1,len(category)+1)]
        if record.get('outputs', {}).get('glb'):
            sheet = Path(record['outputs']['glb']).resolve().with_name('six-views.png')
            record['six_view_sheet'] = str(sheet) if sheet.is_file() else None
        yield {k:record.get(k) for k in FIELDS}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    export=sub.add_parser('snapshot')
    export.add_argument('root',type=Path)
    query=sub.add_parser('search',epilog=(
        'Library-internal quality fields (not shown by ars.world.assets.library.retrieve): '+
        ', '.join(name for name in INTERNAL if name in FIELDS)+'. Filter keys: '+FILTER_KEYS+', max_col02_mm.'))
    query.add_argument('index', type=Path, help='path to the catalogue index.json')
    query_args(query)
    raw=sub.add_parser('raw',help='Open the selected record’s raw processing input')
    raw.add_argument('source',type=Path)
    raw.add_argument('package')
    a=p.parse_args()
    if a.action=='raw':
        from packages import open_package
        print(open_package(a.source,a.package))
        return
    if a.action=='snapshot':
        out=list(snapshot(a.root))
    else:
        out=matches(a)
    print(json.dumps(out,ensure_ascii=True))


if __name__=='__main__':
    main()
