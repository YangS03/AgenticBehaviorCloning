"""Source-category routing and round-end catalogue publication."""
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil

from ars.agent_workflows_verified.knowledge import store
from ars.agent_workflows_verified.flows.knowledge_growth.expand import checks, kx
from harvest import atomic
from record import build_record
from retrieve import snapshot
from tree import MARKER, place

# Existing leaf IDs or a parent ID and a new terminal category.
ROUTES = [
    ('1.1.1','glass mug cup teacup drinking glassware tumbler goblet'),
    ('1.1.2','bowl basket'), ('1.1.4','jar'),
    ('1.1.3','bottle sprayer dispenser flask kettle pitcher carafe'),
    ('1.3.1','wardrobe'), ('1.3.2','cabinet cupboard'), ('1.3.3','drawer dresser chest drawers'),
    ('1.3.4','organizer rack holder shelf bookcase'),
    ('1.2.1','box carton crate toolbox case'), ('1.4.1','door gate barrier'),
    ('2.1.1','board mat pad coaster'), ('2.1.2','plate tray platter saucer'),
    ('3.1.1','screwdriver wrench spanner ratchet'), ('3.1.2','hammer mallet'),
    ('3.1.3','pliers clamp vise stapler'), ('3.1.4','knife chisel scissors cutter blade saw'),
    ('3.1.5','awl punch drill'), ('3.2.1','nut bolt screw washer'),
    ('4.1.1','remote calculator controller keyboard phone smartphone'), ('4.1.2','scanner reader'),
    ('5.1.1','apple lemon orange banana fruit'), ('5.1.2','bread bun croissant'),
    ('6.1.1','book notebook magazine'), ('7.1.2','block blocks lego'),
    ('7.1.1','toy ball'), ('8.1.1','cart wagon trolley dolly'),
    ('8.2.1','gripper manipulator'), ('9.1.1','cloth towel rag cover blanket'),
    ('9.2.1','cable hose rope cord'), ('2.1/Seating and furniture','bench chair table bed desk furniture seat stand'),
    ('5.1/Prepared foods and ingredients','food grocery meat cheese egg vegetable'),
    ('1.1/Cookware and utensils','kitchenware utensil utensils cookware cutlery pan pot fork spoon'),
    ('3.1/Workshop tools','tool tools handtool powertool servicetool testingtool'),
    ('8.2/Vehicle and machine components','engine brake wheel tire steering enginecomponent suspension drivetrain'),
    ('6.1/Writing and marking supplies','stationery paper pen pencil paint sign'),
    ('1.2/Storage and handling supplies','pallet container storage packaging pack pail bin'),
    ('4.1/Electrical and lighting equipment','lamp electrical computer lighting light switch device'),
    ('4.1/Medical and measuring instruments','medical instrument labware syringe medicine gauge meter'),
    ('2.1/Building fixtures','fixture structure ladder modular blinds'),
    ('4.1/Kitchen appliances','kitchen_dining appliance'), ('3.1/Household equipment','bath_laundry_hardware cleaning'),
    ('4.1/Commercial equipment','office_commercial_hospitality'),
    ('8.2/Industrial machinery','industrial_warehouse_construction_energy warehouse factory'),
    ('7.1/Recreation and outdoor equipment','medical_outdoor_garden_transport_sports'),
    ('2.1/Household furnishings','living_bedroom_electronics_toys decor sofa mirror stool bedding'),
    ('8.2/Vehicle and machine components','bodypart interiorpart coolingsystem exhaust fuel airsystem steering carframe headlight pipe pump socket gear hardware extrusion rail machined machineguard tilttruck vehiclesupport'),
    ('8.1/Motor vehicles and carriers','vehicle handtruck conveyor ramp'),
    ('1.1/Cookware and utensils','dishware basin bucket'),
    ('1.2/Storage and handling supplies','drum trash waste ibctank hopper paperbag'),
    ('4.1/Medical and measuring instruments','iv xray ct blood cannulae needle lung hemodialysis catheter detector anesthesia thermometer oximeter ultrasound syringe stethoscope defibrillator measurement patient ventilator'),
    ('2.1/Building fixtures','hvac ventilation sink grid panel scaffold toilet purifier drainage facility climate construction faucet fauset security'),
    ('9.1/Protective apparel and sheets','ppe gloves tape clogs mask drape microfiber'),
    ('9.2.1','wire tube'),
    ('4.1/Electrical and lighting equipment','power video tv laser monitor screen'),
    ('3.2/Workshop supplies','consumable supply disinfectant lubricant'),
    ('8.2.1','robot robotics robotic arm'),
    ('6.1/Writing and marking supplies','sticker signage stationary'),
    ('7.1.1','toys'),
    ('3.1/Household equipment','freshener cleaning disinfectant'),
    ('1.4.1','barricade fence'),
    ('2.1/Building fixtures','floor extractor ceiling sanitary urinal'),
    ('4.1/Kitchen appliances','coffee vending cooler humidifier'),
    ('4.1/Medical and measuring instruments','electrosurgical infusion diagnostic eyeglasses glasses'),
    ('4.1/Electrical and lighting equipment','digitalsystem headphones speaker alarm'),
    ('7.1.2','primitives cube brick'),
    ('1.3.4','shelve'),
    ('2.1.1','boards'),
    ('2.1/Household furnishings','office'),
    ('8.2/Industrial machinery','equipment'),
    ('4.1/Safety equipment','safety fire extinguisher fireprotection'),
    ('2.1/Household furnishings','household appliance refrigerator'),
]


def route(category):
    group, _, label = category.rpartition('/')
    words = re.findall('[a-z]+',re.sub('([a-z])([A-Z])',r'\1 \2',label).lower())
    for tokens in (set(words)|set(label.lower().split('_')), {group}):
        for leaf, keys in ROUTES:
            if tokens.intersection(keys.split()):
                return leaf
    return '4.1/'+(label.strip('_').replace('_',' ').title() or 'Unspecified equipment')


def mapping(rows):
    counts = Counter((Path(r['source']).name,r['category']) for r in rows)
    return [dict(source=s,category=c,leaf=route(c),count=n) for (s,c),n in sorted(counts.items())]


def ensure_leaf(root, tree, target):
    parent, sep, title = target.partition('/')
    if not sep:
        return parent
    children = tree.children(parent)
    for child in children:
        if tree.get(child)['title']['en']==title:
            return child
    ident = parent+'.'+str(1+max((int(c.split('.')[-1]) for c in children),default=0))
    text = dict(en=title,zh=title)
    node = dict(id=ident,parent=parent,title=text,summary=text,kind='category',owner=store.owner_for(ident),
                refs=[],tags={},usage=dict.fromkeys(store.USAGE,0))
    updated = store.Tree([*tree.nodes.values(),node],tree.sources)
    problems = checks.invariants(updated,[parent])
    if problems:
        raise ValueError(list(problems.values()))
    kx._write_shards(root,updated.nodes,{store.shard_of(ident)})
    kx._log_change(root,'asset-placement','create_category',ident,{}, {ident:node})
    return ident


RANK = dict(failed=0,deviation=1,qualified=2)


def kept_record(root, record):
    """The catalogue's current record of this asset when the batch record must not replace it: a record that no batch
    round wrote (a curated import) is replaced only by a better status."""
    path = (root/MARKER/hashlib.sha256(record['source'].encode()).hexdigest()
            /(hashlib.sha256(record['asset_id'].encode()).hexdigest()+'.json'))
    if not path.is_file():
        return None
    current = json.loads(path.read_text())
    if 'batch' in (current.get('tags') or ()) or RANK.get(record['status'],0) > RANK.get(current.get('status'),0):
        return None
    return current


def register_round(state,path,args,assets=None):
    if not state['assets']:
        return
    root = args.catalogue or (args.output_root/'catalogue' if args.output_root else Path(state['assets'][0]['source']).parent/'catalogue')
    root = root.resolve()
    source_root = Path(state['assets'][0]['source']).parent
    root.mkdir(parents=True,exist_ok=True)
    manifests = {}
    with (root/'placement.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (root/'schema.json').exists():
            shutil.copytree(source_root/'catalogue',root,dirs_exist_ok=True,ignore=shutil.ignore_patterns('placement.lock'))
        tree = store.load(root)
        for row in state['mapping']:
            row['leaf']=route(row['category'])
            target = row['leaf']
            chain = [tree.get(k)['title']['en'] for k in tree.path(target.split('/')[0])]
            row['leaf_path'] = chain + (target.split('/')[1:] if '/' in target else [])
        for r in state['assets'] if assets is None else assets:
            if r['outcome'] not in ('qualified','deviation'):
                continue
            src,key = Path(r['source']),r['key']
            if src not in manifests:
                manifests[src] = json.loads((src/'manifest.json').read_text())
            manifest = manifests[src]
            if src.name=='simready' and key not in manifest:
                revision = next(iter(manifest)).split('/')[0]
                package = key
                key = revision+'/'+package
                derived = args.output_root/src.name/'derived' if args.output_root else src/'derived'
                derived.mkdir(exist_ok=True,parents=True)
                file = derived/'manifest.json'
                with (derived/'manifest.lock').open('a') as manifest_lock:
                    fcntl.flock(manifest_lock,fcntl.LOCK_EX)
                    entries = json.loads(file.read_text()) if file.exists() else {}
                    files = []
                    for line in (src/'checksums'/(package+'.sha256')).read_text().splitlines():
                        sha,name = line.split(maxsplit=1)
                        rel = name.strip().removeprefix(package+'/')
                        files.append(dict(path=rel,sha256=sha,size=None,url=f'https://huggingface.co/datasets/nvidia/simready-assets/resolve/{key}/{rel}'))
                    asset = dict(package=package,id=package,status='complete',files=files,license='CC-BY-4.0',
                                 archive_package=package,attribution='NVIDIA; retain package .metadata/LICENSE.txt',
                                 source=f'https://huggingface.co/datasets/nvidia/simready-assets/tree/{key}')
                    entries[key]=asset
                    atomic(file,json.dumps(entries,indent=2))
            else:
                asset = manifest[key]
            base=args.output_root/src.name if args.output_root else src
            folder=base/r['version']
            record = build_record(src,key,asset,base/r['model'],folder/'checks',tags=['batch',r['category']])
            if record['status']!=r['outcome']:
                raise ValueError(f"{key}: record {record['status']} vs round {r['outcome']}")
            current = kept_record(root,record)
            if current is not None:
                r['registered']=dict(key=key,leaf=None,kept_existing=current.get('status'))
                continue
            target = route(r['category'])
            with kx._Lock(root/kx.LOCK_FILE):
                tree = store.load(root)
                leaf = ensure_leaf(root,tree,target)
            result = place(root,leaf,record,reclassify=True)
            if not result['ok']:
                raise ValueError(result)
            r['registered']=dict(key=key,leaf=leaf)
        atomic(root/'index.json',json.dumps(list(snapshot(root)),indent=1))
    state['catalogue']=str(root)
