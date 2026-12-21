"""Delegation modes shared by the workflow driver (agent_workflows_verified.driver.session delegation) and the agent
terminal (front.agent_terminal.tools.delegate, the ars_delegate `role` enum)."""

# The multi-worker mode's worker roles, default first; each is a session flows/<flow>/sessions/<role>.md. The
# single-worker mode has one kind of worker, session `worker`, and no roles.
ROLES = ('builder', 'finisher')
