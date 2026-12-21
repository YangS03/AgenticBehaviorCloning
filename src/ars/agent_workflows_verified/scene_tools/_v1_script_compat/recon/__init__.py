"""`recon` for scripts recorded by scene-recon.workspace.v1 workspaces (`from recon import lib`).

Only rec puts this directory on PYTHONPATH, and only for a v1 workspace's scripts and replays; v2 scripts import
ars.agent_workflows_verified.scene_tools.lib.
"""
import sys

from ars.agent_workflows_verified.scene_tools import lib

sys.modules[__name__ + ".lib"] = lib
