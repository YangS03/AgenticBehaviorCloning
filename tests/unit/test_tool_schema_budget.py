"""Budget of the ARS tool list the model is given (docs/specs/agent-tools.md): a byte cap per tool, a total cap for the
tools a human2sim session registers under profile video-human-single, and every description naming the capability-tree
node whose binds.docs link the tool's full usage."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import runpy
import unittest
from unittest.mock import patch

from ars.agent_workflows_verified.blocks import measure
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.backend.policy import check
from ars.front.agent_terminal.tools.core import TOOL_NODES, TOOLS, ArsTools, pushed_bytes
from ars.agent_workflows_verified.driver.session import KNOWLEDGE_CLASS, Session

from test_agent_tools import POLICY

ROOT = Path(__file__).resolve().parents[2]
DOC = 'docs/specs/agent-tools.md'
# Bytes per tool entry (name, description, inputSchema as compact UTF-8 JSON; tools.pushed_bytes).
TOOL_CAP = 700
EXCEPTIONS = {
    'ars_robot_bind_sensor': 1600,   # sensor pose with frame/level enums and a 6-axis clearance range
    'ars_robot_waypoints': 1600,     # waypoint items, stop_if, observe and the base-IK bounds
    'ars_tcp_target': 1350,          # absolute and relative targets, stop_if, observe, joint bounds, steps
    'ars_robot_parts_search': 1250,  # the part query language (facets, operators, relations)
    'ars_view_change': 1250,         # the inspect views/samples/goals/objects arguments, plus tolerances
    'ars_view_visibility': 1150,     # the inspect arguments
    'ars_view_coverage': 1150,       # the inspect arguments
    'ars_base_move': 1200,           # planar target, via points, speed/accel/tolerance objects
    'ars_ik': 1050,                  # pose, seed, joint bounds and the base-IK bounds
    'ars_recording_render': 950,     # renderer, cameras, stills, timing and view options
    'ars_robot_motion': 950,         # targets, step bounds, stop_if, observe
    'ars_view_render': 900,          # free camera pose, size, image options, save_to
    'ars_set_state': 950,
    # Teacher / policy tools: those sessions cannot read the capability tree, so the description keeps the key usage.
    'ars_act': 900,                  # every action field of the policy action spaces, and the refusal rule
    'ars_segment_put': 900,          # the segment acceptance rule (S1) and its fields
    'ars_student_send': 800,         # steering semantics and the annotation shapes
    'ars_student_read': 750,         # event and image selection, image cost
    'ars_knowledge_search': 800,     # tree search filters and the scoped-session limits
    'ars_capability_search': 750,    # tree search filters
    'ars_scene_add_object': 810,     # name bounds at top level and in batch items (tool-limits 12-18); schema alone over cap
    'ars_run_controller': 950,       # description is the controller's code contract (step/init signature, obs contents,
                                     # cmd forms, checks) that the agent must write against
    'ars_scene_set_deformables': 800,  # row format is the agent's contract (kinds, fills, optional fields); user 12-18
}
# The h2s video-human-single build session's tool list (with knowledge tree and delegate tools).
# 70 KB cap: user-approved 2x budget cap.
SINGLE_CAP = 70 * 1024
TREE_ID = re.compile(r' \(tree (\d+(?:\.\d+)*)\)\Z')


def catalogues():
    """Every session shape: build, privileged teacher, policy student (with a policy), the video-human-single build
    session, a build session started with delegation and a delegated item worker."""
    student = tags.access(3, 'student')._replace(policy=check(POLICY))
    worker = tags.FULL._replace(classes=tags.WORKER_CLASSES, items=frozenset({'cup'}))
    line_worker = tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line='/tmp/line')
    return {'build': tags.FULL, 'teacher': tags.access(2, 'teacher'), 'student': student, 'single': single(),
            'delegating': tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}),
            'delegating_roles': tags.FULL._replace(classes=tags.FULL.classes | {'delegate', 'delegate-roles'}),
            'worker': worker, 'line_worker': line_worker}


def single():
    """As Session.editor_env + delegation: default human2sim build session."""
    session = Session('video-human-single')
    withheld = set() if session.feature('knowledge_tree') else {KNOWLEDGE_CLASS}
    return tags.FULL._replace(classes=(tags.FULL.classes | {'delegate'}) - withheld)


def tree():
    out = {}
    for path in (ROOT / 'content' / 'capabilities' / 'tree').glob('*.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                node = json.loads(line)
                out[node['id']] = node
    return out


def tool_sizes():
    seen = {}
    for access in catalogues().values():
        for entry in ArsTools.catalogue(access):
            seen[entry['name']] = max(seen.get(entry['name'], 0), pushed_bytes(entry))
    rows = [measure(name, size, EXCEPTIONS.get(name, TOOL_CAP)) for name, size in seen.items()]
    total = sum(pushed_bytes(entry) for entry in ArsTools.catalogue(single()))
    return rows + [measure('video-human-single', total, SINGLE_CAP)]


class ToolSchemaBudgetTest(unittest.TestCase):
    def test_tool_sizes(self):
        *rows, total = tool_sizes()
        self.assertEqual({r['name'] for r in rows}, set(TOOLS) - {'ars_route_select'})
        self.assertTrue(all(r['size'] > 0 for r in rows))
        self.assertEqual(total['size'], sum(pushed_bytes(e) for e in ArsTools.catalogue(single())))
        self.assertEqual(total['cap'], SINGLE_CAP)

    def test_overrun_report(self):
        report = runpy.run_path(str(ROOT / 'tools/dev/text_caps.py'))['report']
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(EXCEPTIONS, ars_frames=1), redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(report(), 0)
        row = next(r for r in json.loads(out.getvalue()) if r['name'] == 'ars_frames')
        self.assertEqual(row['overrun'], row['size'] - 1)
        self.assertIn(f"WARNING ars_frames: {row['size']} bytes, cap 1, overrun {row['overrun']}", err.getvalue())

    def test_descriptions_name_a_binding_tree_node(self):
        nodes = tree()
        self.assertEqual(set(TOOL_NODES), set(TOOLS))
        for name, node_id in TOOL_NODES.items():
            with self.subTest(tool=name):
                binds = nodes[node_id]['binds']
                self.assertEqual(nodes[node_id]['kind'], 'leaf')
                self.assertIn(name, binds['tools'])
                self.assertIn(f'{DOC}#{name}', binds['docs'])
        for session, access in catalogues().items():
            for entry in ArsTools.catalogue(access):
                with self.subTest(session=session, tool=entry['name']):
                    found = TREE_ID.search(entry['description'])
                    if 'capability-read' in access.classes:
                        self.assertEqual(found and found[1], TOOL_NODES[entry['name']])
                    else:  # a session that cannot read the tree is not pointed at it
                        self.assertIsNone(found)


if __name__ == '__main__':
    unittest.main()
