"""Small-strain round rubber band. Nodes are ordered world-space centreline points (m)."""
from dataclasses import dataclass

from ars.base.contracts.validate import identifier, number, vector


@dataclass(frozen=True)
class ElasticLoop:
    name: str
    nodes: tuple
    radius: float = .001
    stretch: float = 1.
    # Pure-gum initial modulus: https://pmc.ncbi.nlm.nih.gov/articles/PMC6751957/
    young: float = 1.03e6
    density: float = 930.
    fit_offset: tuple | None = None
    fit_seconds: float = .5

    def __post_init__(self):
        identifier(self.name)
        nodes = tuple(vector(p, 3, 'loop node') for p in self.nodes)
        if len(nodes) < 3 or len(set(nodes)) != len(nodes):
            raise ValueError('elastic loop needs at least three distinct nodes without a repeated endpoint')
        object.__setattr__(self, 'nodes', nodes)
        if self.fit_offset is not None:
            object.__setattr__(self, 'fit_offset', vector(self.fit_offset, 3, 'fit_offset'))
        for key in ('radius', 'stretch', 'young', 'density', 'fit_seconds'):
            number(getattr(self, key), key, positive=True)

    @property
    def tension_key(self):
        return self.name + '_tension_N'
