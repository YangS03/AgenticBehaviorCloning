"""Expand the pinned Rethink gripper without a ROS installation."""
from pathlib import Path
import sys
import xacro
import xacro.substitution_args

root = Path(__file__).resolve().parent
packages = {'intera_tools_description': str(root/'upstream/intera_common/intera_tools_description')}
xacro.substitution_args._eval_find = packages.__getitem__
document = xacro.process_file(str(root/sys.argv[1]), mappings=dict(arg.split(':=', 1) for arg in sys.argv[3:]))
(root/sys.argv[2]).write_text(document.toprettyxml(indent='  '), encoding='utf-8', newline='\n')
