"""Fresh, bounded host readbacks for fixed-model checkpoint validation."""
import warp as wp


_MAX_BATCH_BYTES = 4 * 1024 * 1024


def body_poses(state):
    """Host transforms of a state borrowed under Execution.read_state()."""
    return state.body_q.numpy()


def joint_positions(state):
    """Host generalized joint coordinates of a state borrowed under Execution.read_state()."""
    return state.joint_q.numpy()


def _batch(values):
    devices = list({str(value.device): value.device for value in values
                    if value.device.is_cuda}.values())
    for device in devices:
        wp.synchronize_device(device)
    host = [wp.empty_like(value, device='cpu', pinned=True, requires_grad=False)
            if value.device.is_cuda else value for value in values]
    try:
        for value, target in zip(values, host, strict=True):
            if value.device.is_cuda:
                wp.copy(target, value)
    finally:
        # Keep every buffer alive until all submitted copies have completed,
        # including when a later copy raises. Attempt each device barrier.
        failures = []
        for device in devices:
            try:
                wp.synchronize_device(device)
            except Exception as error:
                failures.append(error)
        if failures:
            raise failures[0]
    return [value.numpy() for value in host]


def host_readbacks(values):
    """Yield array contents in order without caching them between transactions."""
    batch = []
    size = 0
    for value in values:
        if not isinstance(value, wp.array):
            raise TypeError('checkpoint readback requires Warp arrays')
        nbytes = value.size * wp.types.type_size_in_bytes(value.dtype)
        if batch and size + nbytes > _MAX_BATCH_BYTES:
            yield from _batch(batch)
            batch = []
            size = 0
        if nbytes > _MAX_BATCH_BYTES:
            # Preserve the existing synchronous path for an oversized field.
            yield value.numpy()
        else:
            batch.append(value)
            size += nbytes
    if batch:
        yield from _batch(batch)
