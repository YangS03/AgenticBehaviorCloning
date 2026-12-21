"""Run-time writes of declared model rows.

An effect that changes a model parameter while the scene runs (a polished surface's friction) asks for a writer
(``model_writer``) while it is built. The rows become declared run-time writes of that execution (``declared_writes``):
the checkpoint provider of that effect declares and saves them, and the fixed-model digests leave them out
(base.sim.checkpoint.composer, solvers.mujoco.checkpoint). A write is a device scatter plus the solver's
model-changed notification; nothing is read back to the host.
"""
import newton
import warp as wp

# Model fields an effect may rewrite at run time -> the solver notification each needs.
MODEL_WRITES = {'shape_material_mu': newton.ModelFlags.SHAPE_PROPERTIES}


@wp.kernel
def scatter_rows(target: wp.array[float], rows: wp.array[int], values: wp.array[float]):
    i = wp.tid()
    target[rows[i]] = values[i]


class ModelWriter:
    """Writes ``values`` [len(rows)] (a device float array, row order) into ``rows`` of one model field."""

    def __init__(self, execution, field, rows):
        self.execution, self.field, self.flag = execution, field, MODEL_WRITES[field]
        self.rows = wp.array(rows, dtype=int, device=execution.model.device)

    def write(self, values):
        model = self.execution.model
        wp.launch(scatter_rows, len(self.rows), inputs=[getattr(model, self.field), self.rows, values], device=model.device)
        solver = getattr(self.execution, 'solver', None)
        if solver is not None:
            solver.notify_model_changed(self.flag)


def model_writer(execution, field, rows):
    """A writer of ``rows`` (sorted) of model array ``field`` (one of MODEL_WRITES), declared on ``execution``; asked
    for while effects are built, before checkpoints."""
    if field not in MODEL_WRITES:
        raise ValueError(f'{field}: not a run-time writable model field (known: {sorted(MODEL_WRITES)})')
    rows = declare_rows(execution, field, rows)
    return ModelWriter(execution, field, rows)


def declare_rows(execution, field, rows):
    """Register rows restored by their owner's checkpoint provider."""
    if getattr(execution, '_checkpoints', None) is not None:
        raise ValueError('run-time model writes are declared while effects are built, before checkpoints')
    rows = tuple(sorted({int(row) for row in rows}))
    declared = vars(execution).setdefault('_model_writes', {})
    declared[field] = tuple(sorted({*declared.get(field, ()), *rows}))
    return rows


def declared_writes(execution):
    """{model field: sorted rows} declared for run-time writes on ``execution`` (model_writer)."""
    return dict(getattr(execution, '_model_writes', {}))
