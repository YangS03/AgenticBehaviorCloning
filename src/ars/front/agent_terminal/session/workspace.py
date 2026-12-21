"""The private workspace of an evaluated agent as untrusted storage: every read and write opens the path one component
at a time without following links, and touches regular files with a single name only (Linux)."""
import os
import secrets
import stat

from .common import ArgumentError

RULE = 'a path in your workspace, e.g. "notes/a.py" or "/workspace/notes/a.py"'
FOLDER = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)
FILE = getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_CLOEXEC', 0)


def parts(path, name='path'):
    """The components of an agent's workspace path (relative, or under /workspace)."""
    if isinstance(path, str):
        inside = path.removeprefix('/workspace/')
        names = [p for p in inside.split('/') if p not in ('', '.')]
        if names and not inside.startswith('/') and '..' not in names and len(path) <= 400 and not set(path) & {'\\', '\0'}:
            return names
    raise ArgumentError(f'{name} must be {RULE}; got {str(path)[:100]!r}')


class Workspace:
    def __init__(self, root):
        self.root = root

    def _folder(self, names, create=False):
        """An open directory descriptor of the folder `names`; the caller closes it."""
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        for name in names:
            try:
                if create:
                    try:
                        os.mkdir(name, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                inner = os.open(name, FOLDER, dir_fd=fd)
            finally:
                os.close(fd)
            fd = inner
        return fd

    @staticmethod
    def _read(name, folder, limit):
        fd = os.open(name, os.O_RDONLY | FILE, dir_fd=folder)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise PermissionError
            data = stream.read(min(limit, info.st_size) + 1)
        if len(data) > min(limit, info.st_size) or info.st_size > limit:
            raise OverflowError
        return data

    def read(self, path, limit, name='path'):
        *above, last = parts(path, name)
        try:
            folder = self._folder(above)
            try:
                return self._read(last, folder, limit)
            finally:
                os.close(folder)
        except OverflowError:
            raise ArgumentError(f'{name}: {path} is larger than {limit >> 10} KiB') from None
        except FileNotFoundError:
            raise ArgumentError(f'{name}: {path} does not exist in your workspace') from None
        except OSError:
            raise ArgumentError(f'{name}: {path} is not a regular file (links are refused)') from None

    def write(self, path, data, name='path'):
        *above, last = parts(path, name)
        temporary = f'.ars-{secrets.token_hex(8)}'
        try:
            folder = self._folder(above, create=True)
            try:
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | FILE, 0o600, dir_fd=folder)
                try:
                    with os.fdopen(fd, 'wb') as stream:
                        stream.write(data)
                    os.replace(temporary, last, src_dir_fd=folder, dst_dir_fd=folder)
                except BaseException:
                    os.unlink(temporary, dir_fd=folder)
                    raise
            finally:
                os.close(folder)
        except OSError:
            raise ArgumentError(f'{name}: {path} cannot be written (a folder of that name, or a link on the way)') from None

    def contents(self, max_files, max_bytes):
        """({path: bytes}, [folder], [skipped]): what a command gets a copy of; links and special files are skipped."""
        files, folders, skipped, size = {}, [], [], 0
        pending = [()]
        while pending:
            at = pending.pop()
            folder = self._folder(at)
            try:
                for name in sorted(os.listdir(folder)):
                    path = '/'.join((*at, name))
                    if len(files) + len(folders) >= max_files:
                        raise ArgumentError(f'your workspace holds more than {max_files} files')
                    try:
                        if stat.S_ISDIR(os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode):
                            folders.append(path)
                            pending.append((*at, name))
                            continue
                        files[path] = self._read(name, folder, max_bytes - size)
                        size += len(files[path])
                    except OverflowError:
                        raise ArgumentError(f'your workspace holds more than {max_bytes >> 20} MiB') from None
                    except OSError:
                        skipped.append(path)
            finally:
                os.close(folder)
        return files, folders, skipped

    def update(self, changed, removed, folders, gone=()):
        """Store a command's result: `changed` {path: bytes}, `removed` files, the `folders` it left and those `gone`."""
        for path in removed:
            self._drop(path, os.unlink)
        for path in sorted(gone, key=len, reverse=True):
            self._drop(path, os.rmdir)
        for path in sorted(folders):
            os.close(self._folder(parts(path), create=True))
        for path, data in changed.items():
            self.write(path, data)

    def _drop(self, path, call):
        *above, last = parts(path)
        try:
            folder = self._folder(above)
            try:
                call(last, dir_fd=folder)
            finally:
                os.close(folder)
        except OSError:
            pass
