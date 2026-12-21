import importlib.util
import subprocess
import sys
import unittest


class WorkflowBoundary(unittest.TestCase):
    def test_workflow_import_and_cli_help_do_not_load_optional_dependencies(self):
        code='import ars.agent_workflows_verified.scene_tools.comparison, sys; assert not any(n.split(".")[0] in {"newton","warp","numpy","scipy","PIL","viser","gap"} for n in sys.modules)'
        result=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        result=subprocess.run([sys.executable,'-I','-B','-m','ars','real2sim','compare','--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--photo',result.stdout)
