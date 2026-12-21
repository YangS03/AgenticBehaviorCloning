"""Replace a driver step for one test: a flow's stage operation (run, stage) or the editor the flows open
(run, stage, scene, cwd, **options). Each patch ends with the test (addCleanup)."""
from unittest.mock import patch

EDITOR_USERS = ('ars.agent_workflows_verified.flows.human2sim.flow', 'ars.agent_workflows_verified.flows.real2sim.flow',
                'ars.agent_workflows_verified.flows.teacher_student.flow')


def start(test, patcher):
    patcher.start()
    test.addCleanup(patcher.stop)


def set_stages(test, pipeline, **operations):
    """The pipeline's flow runs `operations` ({stage name: operation}) in place of its own for this test."""
    start(test, patch.dict(pipeline.flow.STAGES, operations))


def set_editor(test, editor):
    """Every flow opens `editor` in place of driver.editor.open_editor for this test."""
    for module in EDITOR_USERS:
        start(test, patch(module + '.open_editor', editor))
