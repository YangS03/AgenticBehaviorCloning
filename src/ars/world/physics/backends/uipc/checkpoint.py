"""Checkpoint provider of the libuipc cloth effect (namespace `cloth_uipc`), one for every cloth_uipc scene.

Fixed topology: the libuipc dump of the current frame as raw byte fields, its file manifest as small JSON, and the
effect's own arrays (applied wrench, proxy centre history, cloth vertices, bag retention, adhered-film cohesive state);
restore recovers that frame.
Changing topology (an extension with changes_topology, e.g. embroidery punctures): a puncture rebuilds the libuipc
world with more vertices, and a dump only recovers into the world it came from, so the effect's rebuild state is saved
instead (save_state: fabric meshes and holes, proxy transforms, history, and each extension's part, e.g. threads,
needle and knot bodies, punctures and crossing state) as `cloth_uipc.state.<name>` arrays plus `cloth_uipc.state` JSON;
restore rebuilds the world from it (load_state). The same state is the effect's reset point."""
import hashlib
import importlib.metadata
import json
import shutil
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np

from ars.base.contracts.checkpoint import Field
from ars.base.sim.checkpoint.composer import ArrayProvider, array_field, json_field, read_json, saved_array

MANIFEST = 'cloth_uipc.manifest'
STATE = 'cloth_uipc.state'


def cloth_arrays(e):
    extra = [('cloth_uipc.load', e.boundary.force), ('cloth_uipc.drag', e.boundary.drag),
             ('cloth_uipc.stats', e.boundary.stats)] if e.boundary else []
    kept = extra + e.ext.concat('checkpoint_arrays')   # extension state of a fixed topology: bags, films, rind
    if e.topology_changes:   # history is part of the rebuild state; positions and velocities change length with punctures
        return kept + [('cloth_uipc.wrench', e.wrench)]
    return kept + [('cloth_uipc.velocities', e.velocities), ('cloth_uipc.wrench', e.wrench),
                   ('cloth_uipc.history', e.history), ('cloth_uipc.positions', e.positions)]


class ClothUipcCheckpoint(ArrayProvider):
    namespace = 'cloth_uipc'
    version = 'ars.cloth-uipc-checkpoint.v2'
    json_fields = frozenset((MANIFEST, STATE))

    def __init__(self, effect):
        self.effect = effect
        self.rebuild = effect.topology_changes
        config = effect.config.checkpoint_key()
        if any(getattr(c, 'surface', None) for c in effect.config.cloths):
            from dataclasses import asdict
            material = asdict(effect.config)
            for cloth in material['cloths']:
                if cloth.get('surface'):
                    del cloth['surface']['root']
            config = material
        identity = dict(
            pyuipc=importlib.metadata.version('pyuipc'), steps_per_control=effect.steps, dt=effect.h,
            proxies=[p.label for p in effect.proxies] + [p.label for p in effect.plane_proxies], mode='rebuild' if self.rebuild else 'dump',
            config=hashlib.sha256(json.dumps(config).encode()).hexdigest())
        if self.rebuild:
            identity.update(base_vertices=[f.base_count for f in effect.fabrics], **effect.ext.merge('checkpoint_identity'))
        else:
            identity.update(vertices=list(effect.counts))
        self._identity = identity

    def arrays(self):
        return cloth_arrays(self.effect)

    def identity(self):
        return self._identity

    def capture(self):
        if self.rebuild:
            arrays, meta = save_state(self.effect)
            state = tuple(array_field(f'{STATE}.{n}', v) for n, v in sorted(arrays.items()))
            return super().capture() + state + (json_field(STATE, dict(meta, arrays=sorted(arrays))),)
        frame, files, _ = dump_frame(self.effect)
        names = sorted(files)
        dump = tuple(Field(f'cloth_uipc.dump.{i}', (len(files[n]),), '|u1', files[n]) for i, n in enumerate(names))
        return super().capture() + (json_field(MANIFEST, dict(frame=frame, files=names)),) + dump

    def validate(self, fields, step):
        if self.rebuild:
            meta = read_json(fields, STATE)
            arrays, own = save_state(self.effect)
            if (not isinstance(meta, dict) or not {'arrays', *own} <= set(meta)
                    or sorted(meta['arrays']) != sorted(arrays)):
                raise ValueError('invalid cloth_uipc rebuild state')
            own = {f'{STATE}.{n}' for n in meta['arrays']}
            for name in own:
                field = fields.get(name)
                if field is None or not np.isfinite(saved_array(field)).all():
                    raise ValueError('invalid cloth_uipc state field: ' + name)
            own.add(STATE)
        else:
            manifest = read_json(fields, MANIFEST)
            if (not isinstance(manifest, dict) or set(manifest) != {'frame', 'files'} or type(manifest['frame']) is not int
                    or not isinstance(manifest['files'], list) or not all(isinstance(n, str) and n and not PureWindowsPath(n).anchor
                       and not PurePosixPath(n).is_absolute() and '..' not in n
                                                                           for n in manifest['files'])):
                raise ValueError('invalid cloth_uipc manifest')
            own = {f'cloth_uipc.dump.{i}' for i in range(len(manifest['files']))}
            for name in own:
                field = fields.get(name)
                if field is None or field.dtype != '|u1' or field.shape != (len(field.data),):
                    raise ValueError('invalid cloth_uipc dump field: ' + name)
            own.add(MANIFEST)
        extra = set(fields) - set(self.check_arrays(fields)) - own
        if extra:
            raise ValueError('unexpected checkpoint fields: ' + ','.join(sorted(extra)))

    def restore(self, fields, step):
        effect = self.effect
        if self.rebuild:
            meta = read_json(fields, STATE)
            arrays = {n: np.array(saved_array(fields[f'{STATE}.{n}'])) for n in meta.pop('arrays')}
            load_state(effect, (arrays, meta))
            self.assign_arrays(fields)
            if effect.shell_collider is not None:
                effect.shell_collider.rebuild(*effect._collider_topology())
                effect.execution.invalidate_graph()
        else:
            manifest = read_json(fields, MANIFEST)
            files = {n: fields[f'cloth_uipc.dump.{i}'].data for i, n in enumerate(manifest['files'])}
            history = np.frombuffer(fields['cloth_uipc.history'].data, dtype=fields['cloth_uipc.history'].dtype)
            recover_frame(effect, (manifest['frame'], files, history.reshape(effect.history.shape)))
            self.assign_arrays(fields)
            shown = effect.ext.first('display_vertices', effect.positions)
            effect.vertices.assign((effect.positions if shown is None else shown).astype(np.float32))
            if effect.shell_collider is not None:
                effect.shell_collider.reset(effect._collider_positions())
        effect.feed.assign(effect.wrench.astype(np.float32))


# ---- save / load (rebuild checkpoints and reset of scenes whose topology changes): the effect's own state,
# then a rebuild of its libuipc world

def proxy_state(effect):
    return np.array([np.stack([p.T, p.vel, p.aim[0]]) for p in effect.proxies]).reshape(-1, 3, 4, 4)


def save_state(effect):
    """(arrays {name: ndarray}, JSON metadata) of the fabrics, proxies, proxy centre history and the extensions'
    parts (save_state)."""
    arrays = dict(history=effect.history.copy(), proxies=proxy_state(effect))
    for i, fabric in enumerate(effect.fabrics):
        arrays.update({f'fabric{i}.{k}': np.array(v) for k, v in fabric.arrays().items()})
    meta = dict(holes=[[dict(h) for h in f.holes] for f in effect.fabrics])
    for part, part_meta in effect.ext.concat('save_state'):
        arrays.update(part)
        meta.update(part_meta)
    return arrays, meta


def load_state(effect, saved):
    arrays, meta = saved
    for i, fabric in enumerate(effect.fabrics):
        prefix = f'fabric{i}.'
        fabric.load({k[len(prefix):]: v for k, v in arrays.items() if k.startswith(prefix)}, meta['holes'][i])
    for proxy, (T, vel, aim) in zip(effect.proxies, arrays['proxies']):
        proxy.T, proxy.vel = np.array(T), np.array(vel)
        proxy.aim[0] = np.array(aim)
    effect.history[:] = arrays['history']
    effect.ext.call('load_state', arrays, meta)
    effect._update_clamps()
    for clamp in effect.clamps:
        if 'aim' in clamp:
            clamp['aim'][0] = effect.fabrics[clamp['cloth']].x[clamp['index']].copy()
    effect.rebuilds += 1
    effect._build()
    effect._read_state()
    effect._positions(velocity=True)
    effect.vertices.assign(effect._render_vertices().astype(np.float32))

# ---- dump / recover (checkpoints and reset of plain cloth scenes)

def dump_frame(effect):
    """(frame, {relative path: bytes}) of a libuipc dump of the current frame; the files are removed after reading."""
    root = effect.workspace / f'build{effect.rebuilds}' / 'dump'
    shutil.rmtree(root, ignore_errors=True)
    if not effect.world.dump():
        raise RuntimeError('cloth_uipc: libuipc dump failed')
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob('*')) if p.is_file()}
    shutil.rmtree(root, ignore_errors=True)
    return int(effect.world.frame()), files, effect.history.copy()


def recover_frame(effect, saved):
    frame, files, history = saved
    root = effect.workspace / f'build{effect.rebuilds}' / 'dump'
    shutil.rmtree(root, ignore_errors=True)
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    try:
        if not effect.world.recover(frame):
            raise RuntimeError('cloth_uipc: libuipc recover failed')
        effect.world.retrieve()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    effect.history[:] = history
    effect._positions()
    effect.vertices.assign(effect._render_vertices().astype(np.float32))


def carry_cloth(dest, source, mapping):
    from ars.world.physics.backends.uipc.proxies import read_body
    labels = [p.label for p in source.proxies]
    same = labels == [p.label for p in dest.proxies] and all(
        np.array_equal(a.vertices, b.vertices) and np.array_equal(a.local, b.local)
        and np.array_equal(a.tets, b.tets) for a, b in zip(dest.proxies, source.proxies))
    if not same:
        driven = {id(p): i for i, p in enumerate(source.driven)}
        for i, proxy in enumerate(dest.driven):
            body = mapping.source_ids[proxy.body]
            candidates = [p for p in source.driven if p.body == body]
            parent = min(candidates, key=lambda p: np.linalg.norm(p.local[:3, 3] - proxy.local[:3, 3]))
            read_body(parent)
            offset = np.linalg.solve(parent.local, proxy.local)
            proxy.T, proxy.vel = parent.T @ offset, parent.vel @ offset
            proxy.aim[0] = parent.aim[0] @ offset
            delta = proxy.T[:3, 3] - parent.T[:3, 3]
            dest.history[i] = source.history[driven[id(parent)]] + delta
    if source.topology_changes:
        arrays, meta = save_state(source)
        if not same:
            arrays['proxies'] = proxy_state(dest)
            arrays['history'] = dest.history.copy()
        load_state(dest, (arrays, meta))
        dest.velocities[:] = source.velocities
    elif same:
        recover_frame(dest, dump_frame(source))
    else:
        dest.rebuilds += 1
        dest._build(lambda scene: copy_shell_geometry(source, scene, dest))
        dest._positions()
    for (_, target), (_, value) in zip(cloth_arrays(dest), cloth_arrays(source), strict=True):
        if target is dest.wrench:
            target[:] = mapping.wrenches(value)
        elif target is not dest.history or same:
            target[:] = value
    dest.vertices.assign(dest._render_vertices().astype(np.float32))
    dest.feed.assign(dest.wrench.astype(np.float32))
    if dest.shell_collider is not None:
        if dest.topology_changes:
            dest.shell_collider.rebuild(*dest._collider_topology())
            dest.execution.invalidate_graph()
        dest.shell_collider.reset(dest._collider_positions())


def copy_shell_geometry(source, scene, dest):
    from uipc import view
    import uipc.builtin as builtin
    # Non-proxy geometries are created in the same order. Keep their authored rest geometry.
    def geometries(s, proxies):
        for i in range(s.objects().created_count()):
            for index in s.objects().find(i).geometries().ids():
                if index not in proxies:
                    yield s.geometries().find(index)[0].geometry()

    old = geometries(source.scene, {p.slot.id() for p in source.proxies})
    new = geometries(scene, {p.slot for p in dest.proxies})
    for src, dst in zip(old, new, strict=True):
        if not hasattr(src, 'vertices'):
            continue
        for owner, pose in (('vertices', builtin.position), ('instances', builtin.transform)):
            a, b = getattr(src, owner)(), getattr(dst, owner)()
            if a.find(builtin.velocity) is not None:
                for attr in (pose, builtin.velocity):
                    view(b.find(attr))[:] = a.find(attr).view()
