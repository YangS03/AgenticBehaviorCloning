"""Startup evidence for a device rollout."""
from contextlib import contextmanager

from ars.base.records.artifacts import shared_kernel_cache_enabled


@contextmanager
def kernel_loads():
    import warp as wp
    logger = wp.get_logger()
    counts = dict(cached=0, compiled=0)

    class Loads:
        debug, warning, error = logger.debug, logger.warning, logger.error

        def info(self, message):
            if message.lstrip().startswith('Module '):
                for name in counts:
                    if message.endswith(f'({name})'):
                        counts[name] += 1
            logger.info(message)

    with wp.ScopedLogger(Loads()):
        yield counts


def cache_evidence(loads):
    shared = shared_kernel_cache_enabled()
    return dict(shared_kernel_cache=shared,
                shared_cache_hit=shared and bool(loads['cached']),
                cached_modules=loads['cached'], compiled_modules=loads['compiled'])
