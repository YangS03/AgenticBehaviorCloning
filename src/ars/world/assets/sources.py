"""Content identity and bounded paths for explicit repositories."""
import hashlib
from pathlib import Path
import subprocess

from ars.base.contracts.scene.repo import git_command


def contained(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("asset path must be source-relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("asset path escapes source")
    return path


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# A clean-tree check reads only the index stat cache; past this a checkout is unusable, not slow (normally < 1 s).
SOURCE_GIT_TIMEOUT_S = 300


def source_revision(root):
    """HEAD of a clean upstream checkout. core.trustctime=false: a ctime change alone (a hard link to the file, chmod)
    is not a content change; trusting it makes every status re-hash the whole tree when the index cannot be refreshed
    (read-only shared checkouts: a hard-linked copy of the 2 GB menagerie made each call take 7-60 s, a gate module 1 h)."""
    root = Path(root)
    if not root.is_absolute():
        raise ValueError("source root must be absolute")
    root = root.resolve()
    if not (root / ".git").exists():
        raise ValueError("source must be an explicit Git checkout/submodule")
    def git(*args):
        try:
            return subprocess.check_output([*git_command(root, "-c", "core.trustctime=false"), *args], text=True,
                                           timeout=SOURCE_GIT_TIMEOUT_S).strip()
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"git {args[0]} in {root} took over {SOURCE_GIT_TIMEOUT_S} s; the checkout's index is "
                               "stale and cannot be refreshed (read-only?): run `git update-index --refresh` there") from None
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("source checkout has local changes; refusing an unpinned model")
    return git("rev-parse", "HEAD")


def inventory(root, directory):
    root = Path(root).resolve()
    folder = contained(root, directory)
    if not folder.is_dir():
        raise ValueError("missing model directory")
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink resources are not supported")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = digest(path)
    if not result:
        raise ValueError("empty model directory")
    return result
