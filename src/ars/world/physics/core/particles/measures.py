"""Substep region assignment and cumulative solid-wall crossings."""
import numpy as np
import warp as wp
from newton import ParticleFlags

ACTIVE = wp.constant(int(ParticleFlags.ACTIVE))


@wp.func
def cell(grid: wp.array3d(dtype=wp.uint8), index: wp.vec3i):
    if index[0]>=0 and index[0]<grid.shape[0] and index[1]>=0 and index[1]<grid.shape[1] and index[2]>=0 and index[2]<grid.shape[2]:
        return int(grid[index[0],index[1],index[2]])
    return 0


@wp.func
def voxel(p: wp.vec3):
    return wp.vec3i(int(wp.floor(p[0])),int(wp.floor(p[1])),int(wp.floor(p[2])))


@wp.kernel
def classify(flags: wp.array(dtype=int), x: wp.array(dtype=wp.vec3), poses: wp.array(dtype=wp.transform),
             body: int, c: int, origin: wp.vec3, pitch: float, axis: int, sign: float, rim: float,
             grid: wp.array3d(dtype=wp.uint8), spacing: wp.array(dtype=float), old: wp.array(dtype=int),
             previous: wp.array(dtype=wp.vec3), region: wp.array(dtype=int), local: wp.array(dtype=wp.vec3),
             crossing: wp.array(dtype=int)):
    i = wp.tid()
    if flags[i] & ACTIVE == 0:
        return
    p = wp.transform_point(wp.transform_inverse(poses[body]), x[i])
    idx = voxel((p-origin)/pitch)
    inside = cell(grid,idx) == 1
    if inside and region[i] == -1:
        region[i] = c
        local[i] = p
    if not inside and old[i] == c:
        q = previous[i]
        if wp.max(p[axis]*sign,q[axis]*sign) < rim-2.*spacing[i]:
            steps = int(wp.ceil(wp.length(p-q)/(pitch*.5)))
            for j in range(1,steps+1):
                point = wp.lerp(q,p,float(j)/float(steps))
                if cell(grid,voxel((point-origin)/pitch)) == 2:
                    crossing[i] = 1
                    break


@wp.kernel
def finish_regions(flags: wp.array(dtype=int), region: wp.array(dtype=int), crossing: wp.array(dtype=int),
                    count: wp.array(dtype=int), x: wp.array(dtype=wp.vec3), local: wp.array(dtype=wp.vec3),
                    before: wp.array(dtype=wp.vec3), after: wp.array(dtype=wp.vec3), gravity: wp.array(dtype=wp.vec3),
                    dt: float, loaded: wp.array(dtype=int)):
    i = wp.tid()
    if flags[i] & ACTIVE == 0 or region[i] != -1:
        loaded[i] = 0
        return
    local[i] = x[i]
    if crossing[i] != 0:
        wp.atomic_add(count,0,1)
    if dt > 0.:
        # An airborne stream can pass within kernel range of a deposit without bearing on it.
        up = -wp.normalize(gravity[0])
        impulse = wp.dot(after[i] - (before[i] + dt * gravity[0]), up)
        error = 4. * 1.1920929e-7 * (wp.length(before[i]) + wp.length(after[i]) + wp.dot(wp.abs(x[i]), wp.abs(up))/dt)
        loaded[i] = int(impulse > error)
    else:
        loaded[i] = -1  # reset, before the first force observation


class Measures:
    def __init__(self, model, cavities, spans, spacing, entities, readouts=()):
        from .emitters import Reservoir
        self.readouts = dict(readouts)
        self.emitters = {name: Reservoir(model, e, a, b) for (name, a, b), e in zip(spans, entities)
                         if e.fill.emitter}
        self.model, self.cavities, self.spans, self.spacing = model, cavities, spans, spacing
        n = model.particle_count
        self.region, self.old, self.crossing = (wp.full(n,-1,dtype=int,device=model.device) for _ in range(3))
        self.local, self.prev = (wp.zeros(n,dtype=wp.vec3,device=model.device) for _ in range(2))
        self.count = wp.zeros(1,dtype=int,device=model.device)

        self.loaded = wp.zeros(n, dtype=int, device=model.device)
        self.support = None
        self.region_masks = {}
        self.shell_name = None

    def update(self, x, poses, before=None, after=None, dt=0.):
        for emitter in self.emitters.values():
            emitter.measure(x, poses)
        wp.copy(self.old,self.region)
        wp.copy(self.prev,self.local)
        self.region.fill_(-1)
        self.crossing.zero_()
        for i,c in enumerate(self.cavities):
            wp.launch(classify,len(x),[self.model.particle_flags,x,poses,c.body,i,wp.vec3(*c.origin),c.r,c.up,
                      float(c.sign),c.rim,c.device_grid,self.spacing,self.old,self.prev,self.region,self.local,
                      self.crossing],device=x.device)
        wp.launch(finish_regions,len(x),[self.model.particle_flags,self.region,self.crossing,self.count,
                  x,self.local,before,after,self.model.gravity,dt,self.loaded],device=x.device)

    def checkpoint_arrays(self):
        """The values update() carries into the next substep (old/prev/crossing are rebuilt from them)."""
        arrays = {'region':self.region,'local':self.local,'count':self.count,'loaded':self.loaded}
        for name, emitter in self.emitters.items():
            arrays.update({f'emitter.{name}.{k}': v for k, v in emitter.arrays.items()})
        return arrays

    def reset(self, x, poses):
        self.region.fill_(-1)
        self.local.zero_()
        for emitter in self.emitters.values():
            emitter.reset()
        self.count.zero_()
        self.update(x,poses)

    def outside_ids(self, flags, region):
        return np.concatenate([a + np.flatnonzero((flags[a:b] & int(ParticleFlags.ACTIVE) != 0) & (region[a:b] == -1))
                               for _, a, b in self.spans])

    def regions(self, velocity, extra_volumes_ml=None, lifecycle=None, positions=None, supported=None):
        """Per liquid: active particle count, fraction and liquid volume (mL, particle count x spacing^3) in each
        container, in flight and spilled, and the P90 liquid level above each container floor (m).
        ``extra_volumes_ml`` optionally adds absorbed surface-fluid volumes ``{(entity, container): ml}``.
        ``lifecycle`` optionally scales active volumes by remaining particle fraction and appends lifecycle tallies."""
        flags = self.model.particle_flags.numpy()
        region, local = self.region.numpy(), self.local.numpy()
        if supported is None:
            outside = self.outside_ids(flags, region)
            points = local if positions is None else np.asarray(positions)
            supported = (self.support.classify(outside, points[outside], self.loaded.numpy()[outside]) if self.support is not None
                         else np.zeros(len(flags), dtype=bool))
        base_ml = self.spacing.numpy().astype(np.float64)**3*1.e6
        if lifecycle is not None:
            remaining_q = lifecycle.rem_q.numpy()
            remaining_ml = remaining_q.astype(np.float64) * 1.e-6
            init_ml = lifecycle.init_vol_q_host.astype(np.float64) * 1.e-6
        extra = extra_volumes_ml or {}
        result = {}
        for name,start,end in self.spans:
            tracked = False
            if lifecycle is not None:
                index = lifecycle.entity_index_map[name]
                tracked = lifecycle.entity_kinds[index].phase == 'liquid'
                if not tracked:
                    base_ml[start:end] = lifecycle.entity_spacings[index]**3 * 1.e6
            particle_ml = remaining_ml if tracked else base_ml
            ids = np.flatnonzero(flags[start:end] & int(ParticleFlags.ACTIVE))+start
            fractions, levels, volumes, counts = {}, {}, {}, {}
            sf_ml = sum(v for (en, _), v in extra.items() if en == name)
            active_ml = float(particle_ml[ids].sum())
            total_ml = active_ml + sf_ml
            denom_ml = max(total_ml, 1.e-9)
            denom = max(1,len(ids))
            use_vol_frac = tracked or any(en == name and v > 0. for (en, _), v in extra.items())
            for j,c in enumerate(self.cavities):
                selected = ids[region[ids] == j]
                vol = float(particle_ml[selected].sum()) + float(extra.get((name, c.name), 0.))
                counts[c.name] = len(selected)
                volumes[c.name] = vol
                fractions[c.name] = (vol/denom_ml) if use_vol_frac else (len(selected)/denom)
                levels[c.name] = float(np.percentile(local[selected,c.up]*c.sign-c.floor,90)) if len(selected) else 0.
            if self.shell_name:
                selected = ids[region[ids] == len(self.cavities)]
                vol = float(particle_ml[selected].sum())
                fractions[self.shell_name] = (vol/denom_ml) if use_vol_frac else (len(selected)/denom)
                counts[self.shell_name] = len(selected)
                volumes[self.shell_name] = vol
            outside = ids[region[ids] == -1]
            deposited = supported[outside]
            flying = len(outside) - int(np.count_nonzero(deposited))
            v_fly = float(particle_ml[outside[~deposited]].sum())
            v_spill = float(particle_ml[outside[deposited]].sum())
            fractions.update(in_flight=(v_fly/denom_ml if use_vol_frac else flying/denom),
                             spilled=(v_spill/denom_ml if use_vol_frac else (len(outside)-flying)/denom))
            volumes.update(in_flight=v_fly,spilled=v_spill)
            counts.update(in_flight=flying, spilled=len(outside)-flying)
            row = dict(active=len(ids),counts=counts,fractions=fractions,levels=levels,volumes_ml=volumes)
            if positions is not None and name in self.readouts:
                resting = outside[deposited]
                readout, pitch = self.readouts[name]
                row.update(readout(positions[resting], pitch))
            if name in self.emitters:
                cur = self.emitters[name].emitted_count()
                active_nl = int(remaining_q[ids].sum()) if tracked else None
                row['emitter'] = self.emitters[name].readout(cur, active=len(ids), active_nl=active_nl)
            if lifecycle is not None:
                initial = init_ml if tracked else base_ml
                if name in self.emitters:
                    emitted_ml = float(initial[start:start+cur].sum())
                    row['emitter']['emitted_ml'] = emitted_ml
                    row['emitter']['remaining_ml'] = float(initial[start+cur:end].sum())
                else:
                    emitted_ml = float(initial[start:end].sum())
                lc_row, goal_vols = lifecycle.entity_bookkeeping(name, active_ml, emitted_ml, surface_fluid_ml=sf_ml)
                row['lifecycle'] = lc_row
                volumes.update(goal_vols)
            result[name] = row
        return result


def container_regions(execution, names):
    """Static local interior masks for replay of named region goals."""
    measures = execution.solver.pbf.measures
    masks = measures.region_masks
    for c in measures.cavities:
        if c.name in names and c.name not in masks:
            masks[c.name] = dict(body=measures.model.body_label[c.body], origin=c.origin.tolist(),
                                 pitch=float(c.r), dims=list(c.grid.shape), mask=np.packbits(c.grid==1).tobytes().hex())
    return {name:masks[name] for name in names}


def particle_fraction(snapshot, subject, other):
    return snapshot['particle_regions'][subject]['fractions'][other]


def particle_level(snapshot, subject, other):
    return snapshot['particle_regions'][subject]['levels'][other]
