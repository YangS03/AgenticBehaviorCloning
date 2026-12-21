"""ROS `package://<name>/<path>` references resolved inside one source tree (an unpacked upstream checkout or a pack).

Vendored URDF trees rarely keep the ROS workspace layout: the package folder is renamed (a Git checkout of the
repository under its own name), its parent levels are dropped, or the files are stored content-addressed. A reference
resolves to the first rule that finds exactly one file inside the tree:
1. the folder of a `package.xml` whose <name> is the package, joined with <path>;
2. a folder named like the package, joined with <path>;
3. the longest trailing part of <path> with at least two components (folder and file name) that ends one file path
   in the tree;
4. a file whose SHA-256 a `recorded` map (relative path -> SHA-256, e.g. provenance `original_files`) gives for
   `<name>/<path>` or, failing that, for the longest trailing part of <path> (two components or more).
Identical copies count as one file. A rule that finds different files refuses as ambiguous; no match refuses."""
from pathlib import Path, PurePosixPath
import hashlib
import re
import xml.etree.ElementTree as ET

PREFIX = 'package://'
FIND = re.compile(r'^\$\(find ([^)\s]+)\)/(.+)$')


def package_reference(ref):
    """`ref` as package://<name>/<path> when it names a package file in one of the URDF spellings: package://..., the
    unexpanded xacro `$(find <name>)/<path>`, either behind `file://`; None for any other reference."""
    ref = ref.removeprefix('file://')
    if match := FIND.match(ref):
        ref = f'{PREFIX}{match[1]}/{match[2]}'
    return ref if ref.startswith(PREFIX) else None


def _package_name_bytes(data):
    try:
        return (ET.fromstring(data).findtext('name') or '').strip()
    except (ET.ParseError, OSError, UnicodeError):
        return None


class PackageIndex:
    def __init__(self, tree, recorded=None):
        self.tree = Path(tree).resolve()
        files = sorted(p for p in self.tree.rglob('*') if p.is_file() and not p.is_symlink())
        names = [p.relative_to(self.tree).as_posix() for p in files]
        self._init_names(names, lambda name: (self.tree / name).read_bytes(), recorded, self.tree.name)

    @classmethod
    def from_reader(cls, names, read, recorded=None, label='tree'):
        """Index a virtual tree given its POSIX relative file names and a `read(name) -> bytes` callable."""
        self = cls.__new__(cls)
        self.tree = None
        self._init_names(sorted(names), read, recorded, label)
        return self

    def _init_names(self, names, read, recorded, label):
        self._label = label
        self._read = read
        self._names = list(names)
        self._name_set = set(self._names)
        self._parts = {n: PurePosixPath(n).parts for n in self._names}
        self.roots = {}
        for name in self._names:
            if self._parts[name][-1] == 'package.xml':
                pkg = _package_name_bytes(self._read(name))
                parent = '/'.join(self._parts[name][:-1])
                self.roots.setdefault(pkg, []).append(parent)
        self.recorded = dict(recorded or {})
        self._digests = {}

    def _digest_name(self, name):
        if name not in self._digests:
            self._digests[name] = hashlib.sha256(self._read(name)).hexdigest()
        return self._digests[name]

    def resolve_name(self, ref):
        """The POSIX relative name `ref` names inside the tree; ValueError says why when it cannot be resolved."""
        normal = package_reference(ref)
        if normal is None:
            raise ValueError(f'not a package reference: {ref}')
        package, _, relative = normal[len(PREFIX):].partition('/')
        parts = PurePosixPath(relative).parts
        if not package or not parts or '..' in parts:
            raise ValueError(f'malformed package reference: {ref}')
        named = sorted({'/'.join(self._parts[n][:i + 1]) for n in self._names
                        for i, part in enumerate(self._parts[n][:-1]) if part == package})
        rules = [('package.xml', self.roots.get(package, []), parts), ('folder name', named, parts)]
        rules += [(f'trailing {"/".join(parts[k:])}', [''], parts[k:]) for k in range(len(parts) - 1)]
        for rule, bases, tail in rules:
            if rule.startswith('trailing'):
                found = [n for n in self._names if self._parts[n][-len(tail):] == tail]
            else:
                tail_str = '/'.join(tail)
                found = sorted({f'{b}/{tail_str}' if b else tail_str for b in bases
                                if (f'{b}/{tail_str}' if b else tail_str) in self._name_set})
            if len({self._digest_name(n) for n in found}) == 1:
                return found[0]  # one file, or identical copies of it
            if found:
                raise ValueError(f'ambiguous package reference {ref} ({rule}): ' + ', '.join(found[:4]))
        suffix = PurePosixPath(relative).suffix.lower()
        for key in [f'{package}/{relative}', *('/'.join(parts[k:]) for k in range(len(parts) - 1))]:
            digests = {d for name, d in self.recorded.items() if name == key or name.endswith('/' + key)}
            found = [n for n in self._names if PurePosixPath(n).suffix.lower() == suffix and self._digest_name(n) in digests]
            if len(digests) == 1 and found:
                return found[0]
            if len(digests) > 1:
                break
        raise ValueError(f'package reference {ref} names no file in {self._label} (searched package.xml names, '
                         f'folders named {package}, trailing paths of {relative} and recorded digests)')

    def resolve(self, ref):
        """The file `ref` names inside the tree; ValueError says why when it cannot be resolved."""
        name = self.resolve_name(ref)
        return self.tree / name if self.tree is not None else name
