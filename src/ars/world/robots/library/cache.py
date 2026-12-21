"""Publication of immutable robot cache entries."""
import errno
from uuid import uuid4


def staging_directory(cache, prefix):
    stage = cache / f".{prefix}-{uuid4().hex}"
    stage.mkdir()
    return stage


def publish(stage, target):
    """Return False if another writer published this entry first."""
    try:
        stage.rename(target)
    except OSError as error:
        if error.errno in (errno.EEXIST, errno.ENOTEMPTY):
            return False
        raise
    return True
