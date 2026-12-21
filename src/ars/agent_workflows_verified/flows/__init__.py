"""The flows a pipeline run follows, by the agent Session's workflow: each flows/<workflow>/flow.py gives the run's
STAGES."""


def flow(workflow):
    """The flow module of a workflow (human2sim, real2sim). Imported on first use: the shared rubric and checks import
    flows/human2sim/checks, and the flows import them."""
    from .human2sim import flow as human2sim
    from .real2sim import flow as real2sim
    return {'human2sim': human2sim, 'real2sim': real2sim}[workflow]
