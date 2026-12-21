"""Extension points of the libuipc cloth (ClothUipc).

An effect that only libuipc runs is an extension: a class with a `name`, an optional `applies(effect)`, optional
`tolerances` (named libuipc solver presets a scene may pick as cloth_uipc.tolerance, whether or not it applies) and the
points below it implements. The composition root (core/registry.py) hands ClothUipc the extension classes in call order;
ClothUipc builds the ones that apply to its scene and calls each point on every extension that implements it, in that
order. ClothUipc names no extension; an extension reads and writes the effect attributes its point documents. A new
point is one POINTS row plus its call site: existing extensions do not implement it and are skipped.
"""
from types import SimpleNamespace

# name: (interface group, call site and contract). Points that return
# a value say how ClothUipc combines them: `first` (the first value that is not None), `fold` (each extension maps the
# value), `concat` (lists joined), `merge` (dicts joined).
POINTS = {
    # ConstitutionSpec: build-time meshes, materials, rods, seams and contact elements.
    'cloth_mesh': ('ConstitutionSpec', 'first: (cloth) -> (local vertices, faces) of a cloth it builds, else None'),
    'contact_gap_fixed': ('ConstitutionSpec', 'first: () -> d_hat replacing the one of the cloth and film edges'),
    'contact_gap': ('ConstitutionSpec', 'fold: (d_hat or None without cloths) -> d_hat of the cloth and film edges'),
    'contact_gap_cap': ('ConstitutionSpec', 'fold: (d_hat) -> d_hat, last; all three only when the scene sets no d_hat'),
    'rest_layout': ('ConstitutionSpec', 'first: (cloth) -> False for a cloth it builds without a flat rest layout '
                    '(no rest UV, no hinges), else None'),
    'extra_cloths': ('ConstitutionSpec', 'concat: () -> [(name, vertex count)] of the cloth slots it adds'),
    'fabric_rest': ('ConstitutionSpec', 'first: (cloth, fabric) -> rest vertices of a fabric it shapes, else None'),
    'fabrics_ready': ('ConstitutionSpec', '(): after the fabrics, before the collider proxies'),
    'build_begin': ('ConstitutionSpec', '(scene config): every (re)build, before the libuipc Scene is made'),
    'shell_material': ('ConstitutionSpec', '(i, cloth, mesh, fabric): after the shell constitution and bending'),
    'shell_constraints': ('ConstitutionSpec', '(i, cloth, mesh, fabric): after the fixed and hoop constraints'),
    'shell_object': ('ConstitutionSpec', '(i, cloth, scene, slot, cloth element): after the slot of cloth i'),
    'build_scene': ('ConstitutionSpec', '(scene, tabular, cloth element, rigid, colliders, ground): after the cloths'),
    'build_bodies': ('ConstitutionSpec', '(scene, tabular, cloth element, colliders, ground): after the proxies'),
    'world_ready': ('ConstitutionSpec', '(world): after world.init, before the first retrieve'),
    'bind_slots': ('ConstitutionSpec', '(scene): after the slots are resolved in the new world'),
    'driven_bodies': ('ConstitutionSpec', 'concat: () -> body indices that receive its reaction wrench'),
    # AnimatorSlot: per libuipc step.
    'shell_load': ('AnimatorSlot', 'concat: (i, cloth, fabric) -> [per-vertex external force arrays] it updates for '
                   'cloth i; ClothUipc adds them to the boundary load every libuipc step (kept in shell_loads[i])'),
    'shell_force': ('AnimatorSlot', 'first: (i) -> True when its own animator writes the external force of cloth i '
                    '(it then adds shell_loads[i] itself), else None'),
    'shell_animator': ('AnimatorSlot', '(i, cloth, scene, item): after the hoop animator of cloth i'),
    'begin_control': ('AnimatorSlot', '(): before the first libuipc step of a control step'),
    'before_step': ('AnimatorSlot', '(body_q, body_qd, t, wrench): before world.advance; adds reactions to wrench'),
    'after_advance': ('AnimatorSlot', '(): after world.advance, before world.retrieve'),
    'after_retrieve': ('AnimatorSlot', '(j): after world.retrieve of step j (1-based)'),
    'control_done': ('AnimatorSlot', '(): after the cloth positions of the control step are read'),
    # TopologyChange: rebuilds of the libuipc world from the effect's state.
    'read_state': ('TopologyChange', '(): copy its libuipc state out after a control step'),
    'topology_change': ('TopologyChange', 'concat: (load) -> [bool]; True asks for a rebuild of the world'),
    'save_state': ('TopologyChange', 'concat: () -> [(arrays, JSON metadata)] of its part of the rebuild state'),
    'load_state': ('TopologyChange', '(arrays, metadata): restore its part before the rebuild'),
    'checkpoint_identity': ('TopologyChange', 'merge: () -> identity fields of a rebuild checkpoint'),
    # ShellContactProvider: the shell meshes other backends collide with (coupling.liquid_shell.ShellCollider).
    'collider_meshes': ('ShellContactProvider', 'fold: ([(points, faces)]) -> [(points, faces)]'),
    # Per-effect state wired into checkpoints, reset, render and readouts (AuxField, "Next" in the report).
    'extra_surfaces': ('AuxField', 'concat: () -> [(name, points, faces or None, rgb)] after the cloths'),
    'checkpoint_arrays': ('AuxField', 'concat: () -> [(field name, array)] of its fixed-topology state'),
    'before_reset': ('AuxField', '(): before the world is restored'),
    'after_recover': ('AuxField', '(states): after a fixed-topology world is restored, before the shell collider'),
    'after_reset': ('AuxField', '(states): after the world and the shell collider are restored'),
    'display_vertices': ('AuxField', 'first: (positions) -> render vertices replacing the cloth blocks, else None'),
    'render_blocks': ('AuxField', 'concat: () -> [vertex blocks] appended after the cloth and extra surfaces'),
    'render_layout': ('AuxField', '(layout): append surfaces, shells, strands, materials; advance layout.offset'),
    'render': ('AuxField', 'fold: (render dict) -> render dict'),
    'snapshot_replace': ('AuxField', 'first: () -> snapshot dict replacing the cloth snapshot, else None'),
    'snapshot': ('AuxField', 'fold: (snapshot dict) -> snapshot dict'),
    'states': ('AuxField', 'merge: () -> object_states scalars'),
    # Rigid contact load (ClothUipc.step): a proxy outside the bounds of `positions` (plus the gap) carries no load.
    'outside_contacts': ('AuxField', 'first: () -> True when it adds contact partners `positions` does not hold '
                         '(the load then skips the bounds test), else None'),
    'contact_radii': ('AuxField', 'concat: () -> [radius] of its rods among the extra surfaces (bounds gap)'),
}


class UipcExtension:
    """Base of a libuipc extension: `name` is its key for ClothUipc.extension(name). `changes_topology`: its scene
    rebuilds the world from state (checkpoints save that state instead of a libuipc dump)."""
    name = ''
    changes_topology = False
    tolerances = {}   # {name: {libuipc Scene config path: value}}

    @classmethod
    def applies(cls, effect):
        return True

    def __init__(self, effect):
        self.effect = effect


class Extensions:
    """The extensions of one ClothUipc, built from the classes the registry passed (in that order)."""

    def __init__(self, effect, classes):
        self.items = tuple(cls(effect) for cls in classes if cls.applies(effect))
        self.by_name = {e.name: e for e in self.items}
        self.tolerances = {name: preset for cls in classes for name, preset in cls.tolerances.items()}

    def _hooks(self, point):
        if point not in POINTS:
            raise KeyError(f'unknown libuipc extension point {point!r}')
        return [hook for hook in (getattr(e, point, None) for e in self.items) if hook is not None]

    def call(self, point, *args):
        for hook in self._hooks(point):
            hook(*args)

    def first(self, point, *args):
        for hook in self._hooks(point):
            value = hook(*args)
            if value is not None:
                return value
        return None

    def fold(self, point, value, *args):
        for hook in self._hooks(point):
            value = hook(value, *args)
        return value

    def concat(self, point, *args):
        return [item for hook in self._hooks(point) for item in hook(*args)]

    def merge(self, point, *args):
        return {key: value for hook in self._hooks(point) for key, value in hook(*args).items()}

    def changes_topology(self):
        return any(e.changes_topology for e in self.items)


def insert_before(mapping, key, name, value):
    """A copy of `mapping` with `name: value` placed just before `key` (snapshot dicts keep a fixed key order)."""
    out = {}
    for k, v in mapping.items():
        if k == key:
            out[name] = value
        out[k] = v
    return out


def render_layout(surfaces, shells, offset):
    """The layout render_layout extensions append to: surfaces, shells, strands and materials lists and the next
    vertex offset."""
    return SimpleNamespace(surfaces=surfaces, shells=shells, strands=[], materials=[], offset=offset)
