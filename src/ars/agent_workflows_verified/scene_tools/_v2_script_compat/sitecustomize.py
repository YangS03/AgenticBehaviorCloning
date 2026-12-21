"""`ars.agent_workflows.real2sim_agent.lib` for scripts recorded before lib moved, and the package name itself for
`from ars.agent_workflows.real2sim_agent import lib`. Neither package exists any more; both names are aliases of
ars.agent_workflows_verified.scene_tools.lib.

rec puts this directory on PYTHONPATH only for the scripts it runs (rec script, rec replay); repository code imports
ars.agent_workflows_verified.scene_tools.lib. An agent trace hook (trace/pyhook) imports this module after itself.
"""
import sys
import types

import ars
from ars.agent_workflows_verified.scene_tools import lib

ars.agent_workflows = sys.modules.setdefault("ars.agent_workflows", types.ModuleType("ars.agent_workflows"))
package = sys.modules.setdefault("ars.agent_workflows.real2sim_agent", types.ModuleType("ars.agent_workflows.real2sim_agent"))
ars.agent_workflows.real2sim_agent = package
package.lib = lib
sys.modules["ars.agent_workflows.real2sim_agent.lib"] = lib
