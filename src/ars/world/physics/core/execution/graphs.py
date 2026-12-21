"""Which CUDA graphs an execution holds, and when it dropped them itself."""


class GraphOwner:
    """Graph state of Execution. `graph_generation` counts the owner's own graph changes, so that a checkpoint can tell
    them from a graph somebody else replaced."""

    @property
    def captured(self):
        return self._graph is not None or bool(self._exchange_graphs)

    @property
    def graph_pending(self):
        """The graphs were dropped by this owner; the next step runs eager and captures them again."""
        return bool(self.use_cuda_graph and self._recapture)

    def _drop_graphs(self):
        """Forget the captured graphs; the next step runs eager and captures them again."""
        self._graph = self._compact = None
        self._exchange_graphs = {}
        self._substep_graphs = {}
        self._recapture = True
        self.graph_generation += 1

    def invalidate_graph(self):
        with self._access(allow_fault=True):
            for hook in self._invalidate_graph_hooks:
                hook()
            self._drop_graphs()
