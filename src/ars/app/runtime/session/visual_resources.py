"""Immutable visual publication using RunContext paths and content-addressed raw bytes."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
import sys
from pathlib import Path
import re
import tempfile
import time
import uuid
from ars.base.records.artifacts import checked_root, atomic_json
from ars.world.assets.sources import digest
from ars.base.contracts.protocol.visual import LOAD_BUDGETS, MANIFEST_SCHEMA, PAGE_SCHEMA


def encoded(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':')).encode('utf8')


def resource_path(cache, resource_id):
    if not isinstance(resource_id, str) or not re.fullmatch(r'[0-9a-f]{64}', resource_id):
        raise ValueError('RESOURCE_ID_INVALID')
    root = checked_root(cache) / 'visual-v2'
    path = root / (resource_id + '.bin')
    if root.resolve() != root or path.resolve() != path:
        raise ValueError('RESOURCE_PATH_ESCAPE')
    return path


@contextmanager
def cache_lock(root):
    # An OS lock is released on process termination, including cancelled startup.
    path = root / '.publication.lock'
    if path.resolve() != path:
        raise ValueError('RESOURCE_PATH_ESCAPE')
    with path.open('a+b') as stream:
        stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            # The lock excludes all writers, so pending files can only be abandoned publications.
            for pending in root.glob('.pending-*'):
                if pending.resolve().parent!=root or pending.is_symlink():
                    raise ValueError('RESOURCE_PATH_ESCAPE')
                if pending.is_file():pending.unlink()
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:fcntl.flock(stream, fcntl.LOCK_UN)


def page_filename(manifest_id, header, index):
    # A worker that publishes again (cutting: topology_revision; render refresh: republication) names its pages by manifest.
    prefix = (f"visual-page-{uuid.UUID(manifest_id).hex}" if 'topology_revision' in header or 'republication' in header
              else 'visual-page')
    return f'{prefix}-{index:05d}.json'


class VisualPublication:
    """One worker-owned export; this is not a simulation or general artifact store."""
    def __init__(self, context, session_id, budgets=None):
        self.context=context;self.session_id=session_id
        self.budgets=dict(LOAD_BUDGETS if budgets is None else budgets)
        self.resources={};self.hits=0;self.writes=0;self.total=0
        self.root=None;self.started=time.monotonic();self._guard=None;self.cache_used=None
        resource_path(context.cache, '0'*64).parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        root=resource_path(self.context.cache,'0'*64).parent
        self._guard=cache_lock(root);self._guard.__enter__()
        try:self.cache_used=sum(p.stat().st_size for p in root.glob('*.bin'))
        except BaseException:
            self._guard.__exit__(*sys.exc_info());self._guard=None;raise
        return self

    def __exit__(self,*args):
        guard=self._guard;self._guard=None;self.cache_used=None
        return guard.__exit__(*args)

    def array(self, array, dtype):
        from math import prod
        if dtype not in {'<f4','<u4'}:raise ValueError('RESOURCE_DTYPE_UNSUPPORTED')
        if prod(array.shape)*4>self.budgets['resource_bytes']:raise ValueError('RESOURCE_LIMIT_EXCEEDED')
        value=array.astype(dtype, copy=False)
        raw=value.tobytes(order='C')
        if len(raw)>self.budgets['resource_bytes']:
            raise ValueError('RESOURCE_LIMIT_EXCEEDED')
        sha=hashlib.sha256(raw).hexdigest()
        layout=dict(encoding='raw-le',dtype=dtype,shape=list(value.shape),bytes=len(raw),sha256=sha)
        resource_id=hashlib.sha256(encoded(layout)).hexdigest()
        metadata=dict(layout,resource_id=resource_id)
        if resource_id in self.resources:return metadata
        if self.total+len(raw)>self.budgets['scene_resource_bytes']:
            raise ValueError('SCENE_RESOURCE_BUDGET_EXCEEDED')
        path=resource_path(self.context.cache,resource_id)
        with (nullcontext() if self._guard is not None else cache_lock(path.parent)):
            if path.exists():
                if path.stat().st_size!=len(raw) or digest(path)!=sha:
                    raise ValueError('RESOURCE_CACHE_CORRUPT')
                self.hits+=1
            else:
                used=self.cache_used if self.cache_used is not None else sum(p.stat().st_size for p in path.parent.glob('*.bin'))
                if used+len(raw)>self.budgets['cache_bytes']:
                    raise ValueError('RESOURCE_CACHE_FULL')
                fd,temp=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
                try:
                    with os.fdopen(fd,'wb') as out:
                        out.write(raw);out.flush();os.fsync(out.fileno())
                    os.replace(temp,path)
                finally:
                    if os.path.exists(temp):os.unlink(temp)
                self.writes+=1
                if self.cache_used is not None:self.cache_used+=len(raw)
        self.resources[resource_id]=metadata;self.total+=len(raw)
        return metadata

    def publish(self, scene):
        manifest_id=uuid.uuid4().hex
        header={};records=[];sections={}
        for key,value in scene.items():
            if isinstance(value,list):
                sections[key]='list'
                records.extend(dict(section=key,value=item) for item in value)
            elif key=='assets':
                sections[key]='dict'
                records.extend(dict(section=key,key=k,value=v) for k,v in value.items())
            else:header[key]=value
        sections['resources']='dict'
        records.extend(dict(section='resources',key=k,value=v) for k,v in self.resources.items())
        pages=[];batch=[];size=512;total_bytes=0
        def flush():
            nonlocal batch,size,total_bytes
            page=dict(schema=PAGE_SCHEMA,manifest_id=manifest_id,index=len(pages),records=batch)
            raw=encoded(page)
            if len(raw)>self.budgets['page_bytes']:raise ValueError('MANIFEST_PAGE_LIMIT_EXCEEDED')
            name=page_filename(manifest_id, header, len(pages))
            # RunContext atomic JSON is the publication authority; hash the actual file bytes.
            path=self.context.write(name,page)
            pages.append(dict(index=len(pages),bytes=path.stat().st_size,sha256=digest(path)))
            total_bytes+=pages[-1]['bytes']
            if total_bytes>self.budgets['manifest_bytes']:raise ValueError('MANIFEST_LIMIT_EXCEEDED')
            if pages[-1]['bytes']>self.budgets['page_bytes']:raise ValueError('MANIFEST_PAGE_LIMIT_EXCEEDED')
            batch=[];size=512
        for record in records:
            formatted=json.dumps(record,ensure_ascii=False,indent=2)
            length=len(formatted.encode('utf8'))+(4+len(os.linesep)-1)*(formatted.count('\n')+1)+4
            if size+length>self.budgets['page_bytes'] and batch:flush()
            batch.append(record);size+=length
        if batch or not pages:flush()
        root=dict(schema=MANIFEST_SCHEMA,manifest_id=manifest_id,session_id=self.session_id,
                  header=header,sections=sections,pages=pages,budgets=self.budgets,
                  resource_count=len(self.resources),resource_bytes=self.total,
                  export=dict(cache_hits=self.hits,writes=self.writes,elapsed_s=time.monotonic()-self.started))
        if len(encoded(root))>self.budgets['page_bytes']:raise ValueError('MANIFEST_ROOT_LIMIT_EXCEEDED')
        try:
            self.context.write('visual-manifest.json',root)
        except FileExistsError as exists:  # a republication: the root moves to the new pages, the old ones stay
            atomic_json(Path(exists.args[0]),root)
        self.root=root
        return root


def load_publication(access_file, cache):
    """Read only the owned child's complete publication and verify its page identities."""
    directory=Path(access_file).resolve().parent
    root=json.loads((directory/'visual-manifest.json').read_text(encoding='utf8'))
    if root.get('schema')!=MANIFEST_SCHEMA:raise ValueError('MANIFEST_VERSION_UNSUPPORTED')
    resources={}
    total=0
    for info in root['pages']:
        path=directory/page_filename(root['manifest_id'],root['header'],info['index'])
        if path.resolve().parent!=directory:raise ValueError('MANIFEST_PATH_ESCAPE')
        raw=path.read_bytes();total+=len(raw)
        if len(raw)!=info['bytes'] or len(raw)>LOAD_BUDGETS['page_bytes'] or hashlib.sha256(raw).hexdigest()!=info['sha256']:
            raise ValueError('MANIFEST_PAGE_CORRUPT')
        if total>LOAD_BUDGETS['manifest_bytes']:raise ValueError('MANIFEST_LIMIT_EXCEEDED')
        page=json.loads(raw)
        if page['manifest_id']!=root['manifest_id'] or page['index']!=info['index'] or page['schema']!=PAGE_SCHEMA:
            raise ValueError('MANIFEST_IDENTITY_MISMATCH')
        for item in page['records']:
            if item['section']=='resources':resources[item['key']]=item['value']
    for key,meta in resources.items():
        path=resource_path(cache,key)
        if not path.is_file() or path.stat().st_size!=meta['bytes'] or digest(path)!=meta['sha256']:
            raise ValueError('RESOURCE_CACHE_CORRUPT')
    return root,resources



def manifest_records(folder, root):
    """Every record of the published manifest's pages (identity-checked)."""
    for info in root['pages']:
        # A republication (render-only edit, cut) names its pages by manifest id; never read the stale first pages.
        raw = (folder / page_filename(root['manifest_id'], root.get('header') or {}, info['index'])).read_bytes()
        if len(raw) != info['bytes'] or hashlib.sha256(raw).hexdigest() != info['sha256']:
            raise ValueError('MANIFEST_PAGE_CORRUPT')
        yield from json.loads(raw)['records']

