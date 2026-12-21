"""Findability of the capability tree from the agents' own words."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from ars.agent_workflows_verified.knowledge import index as ix

TREE = Path(__file__).resolve().parents[2] / 'content' / 'capabilities'
PHRASES = [  # (agent wording, node that binds the capability it used)
    ("motor temperature", "4.9"), ("overheating", "4.9"), ("motor fault", "4.9"),
    ("environment API", "8.22"), ("headless MCP", "8.23"),
    ("pen writing ink on paper", "3.1.8"),
    ("wet paper ink bleed absorb", "3.1.9"),
    ("melting butter", "3.2.2.6"),
    ("cavity squeeze", "3.3.10"),
    ("Rubik cube", "3.6.7"), ("layer clutch", "3.6.7"),
    ("porous absorption", "3.2.2.5"),
    ("water bag", "3.3.6"), ("filled zip bag", "3.3.6"), ("particles cloth coexist", "3.2.1.2"),
    ("cloth plane", "3.2.1.2"), ("cloth collision", "3.2.1.2"),
    ("coacd", "1.1.3"), ("convex decomposition", "1.1.3"), ("collision fitting", "1.1.3"), ("collider", "1.1.3"),
    ('one sided bounds', '7.2'), ('declared container', '7.13'), ('moving contact', '7.17'), ('mix rigid beads', '7.18'),
    ('strict order', '7.2'), ('wrong order', '7.2'), ('body speed', '7.3'), ('at rest', '7.3'), ('standing still', '7.3'),
    ('any of', '7.2'), ('at least', '7.2'), ('in order', '7.2'), ('items in container', '7.13'),
    ('brittle fracture', '3.5.4'),
    ('cut florets off a broccoli', '3.5.1.1.6'),
    ('cut beside a towel', '3.5.1'), ('cut into water', '3.5.1'),
    ('stir', '7.17'), ('wipe enough', '7.17'), ('mix well', '7.18'), ('cuttable piece location', '7.13'),
    ('passive fasteners', '3.4.9'),
    ('skinned mesh', '1.1.10'),
    ('continuous surface', '1.1.10'),
    ('seams open when bent', '1.1.10'),
    ('gaps between segments', '1.1.10'),
    ('flexible part from rigid links', '1.1.10'),
    ('elastic loop', '3.2.3.6'), ('hair tie', '3.2.3.6'),
    ('insole', '3.2.3.5'), ('segmented flexible strip', '3.2.3.5'), ('articulated plate', '3.2.3.5'),
    ('thin pinch', '4.4'),
    ('rim pinch', '4.4'),
    ('thin flat part', '4.4.4'),
    ('plastic bag', '3.2.1.6'), ('carrier bag', '3.2.1.6'), ('drawstring bag', '3.2.1.6'), ('shopping bag', '3.2.1.6'),
    ('hook and loop', '3.2.1.9'), ('re-stick tape', '3.2.1.9'),
    ('boiling water', '3.3.7'),
    ('banana peel', '3.2.1.8'),
    ('peel without a cut', '3.2.1.8'),
    ('tear the peel', '3.2.1.8'),
    ('anisotropic peel', '3.2.1.8'),
    ('vegetable peeler', '3.5.3'),
    ('remove object', '1.2'),                  # ars_scene_remove_object: "并移除了占位物"
    ('ground height', '1.2'),                  # ars_scene_set_ground
    ('editor scene', '1.3'),                   # ars_scene
    ('scene evidence', '1.7'),                 # ars_scene_write_evidence
    ('build log', '1.7'),                      # rec note
    ('cold-start checks', '1.8'),              # ars commands
    ('island sleep', '3.4.3'),
    ('scoop inertia', '3.4.8'),
    ('substep', '3.2.1.1'),                        # ars_scene_set_deformables
    ('cleaning regions', '3.1.1'),               # ars_scene_set_contamination
    ('gripper load', '4.5'),                   # ars_joint_torques
    ('controls available', '5.7'),             # ars_policy_spec
    ('editor render', '6.3'),                  # ars_view_capture
    ('screen-space transmission', '6.4'),
    ('transparent glass', '6.4'),
    ('hidden light', '6.4'),
    ('portal', '6.4'),
    ('camera invisible light', '6.4'),
    ('fisheye camera', '6.1'),
    ('fisheye wrist camera', '6.2'),
    ('drawer joint', '6.6'),                   # ars_articulations
    ('cold-start state', '6.6'),               # ars_state
    ('initial contacts', '6.6'),               # ars_contact_forces
    ('task file', '7.8'),                      # ars.base.tasks.definition:load_task
    ('selected plan', '8.10'),                 # ars_plan_read
    ('coach student', '8.12'),                 # ars_student_send
    ('scorecard', '8.13'),                     # recon checks
    ('ball joints are not mapped', '1.1.5'),                                  # importer refusal
    ('visual-only geoms present, so Newton hides every collider of this MJCF', '1.1.5'),  # AC-06
    ('only hinge, slide and free are supported', '1.1.5'),                    # AC-05
    ('release rule', '2.1.4'),                                                # constraints/rules fields
    ('rule_reasons', '2.1.4'),
    ('contained liquid', '3.3.14'),
    ('steam plume', '3.3.16'),
    ('water jet on dough', '3.3.17'),
    ('squeeze bottle', '3.3.4'),
    ('shampoo', '3.3.4'),
    ('faucet', '3.3.4'),
    ('buoyancy', '3.3.3'),                                                      # fluid forces
    ('air drag', '3.3.3'),
    ('rayleigh damping', '3.2.2.1'),                                              # soft bodies
    ('re-fluff cotton', '3.2.2.3'),
    ('foam young modulus', '3.2.2.1'),
    ('bending rigidity', '3.2.1.1'),                                              # cloth material
    ('libuipc cloth', '3.2.1.2'), ('high resolution cloth', '3.2.1.2'), ('fold a towel', '3.2.1.2'),  # IPC cloth
    ('pouch', '3.2.1.6'),
    ('vbd cloth', '3.2.1.3'),                                                    # other cloth solvers
    ('cadquery', '1.1'),                                                      # object model sources
    ('peel film', '3.2.1.7'),                                                 # adhered films & peeling
    ('screen protector', '3.2.1.7'),                                          # PET adhered film
    ('yogurt seal', '3.2.1.7'),                                               # foil rim seal
    ('foil lid', '3.2.1.7'),                                                  # foil lid -> adhered film, not rigid lid
    ('cling film', '3.2.1.7'),                                                # food tray cling film
    ('slide joint is listed after hinge joint AC-12', '1.1.5'),
    ('HEAD is not the running revision', '1.6'),
    ('root.part.pack must name a part pack directory', '4.2.1'),
    ('REFUSED sensor.wrist_sweep', '4.2.4'),
    ('unknown robot link', '5.6'),
    ('every rollout failed', '5.8.2'),
    ('shown, no collider (passes through)', '6.8'),
    ('exceeds the cap', '4.2.2'),
    ('did you mean color_left', '4.2.4'),
    ('did you mean', '4.2.4'),
    ('wrench feed', '3.4.6'),
    ('cross-backend coupling', '3.4.6'),
    ('two-way coupling', '3.4.6'),
    ('model writes', '3.4.7'),
    ('change MuJoCo parameters at runtime', '3.4.7'),
    ('polishing', '3.1'),
    ('browning', '3.1.2'),
    ('glowing lamp', '3.1.3'),
    ('two-stage drawer', '3.6.1'),
    ('dough', '3.2.2.2'),
    ('bean bag', '3.2.2.4'),
    ('rice sack', '3.2.2.4'),
    ('cable tie', '3.2.3.4'),
    ('炸薯条', '3.1.2'),
    ('叠衣服', '3.2.1.1'),
    ('origami', '3.2.1.5'),
    ('paper folding', '3.2.1.5'),
    ('折纸', '3.2.1.5'),
    ('抛光', '3.1'),
    ('open fridge', '3.6.2'),
    ('needle and thread', '3.2.1.4'),
    ('embroidery hoop', '3.2.1.4'),
    ('pierce fabric', '3.2.1.4'),
    ('stitch length', '3.2.1.4.2'),
    ('tilted cup', '3.3.5'),
    ('latte art', '3.3.5'),
    ('crema microfoam', '3.3.5'),
    ('拉花', '3.3.5'),
    ('two-phase liquid', '3.3.5'),
    ('empty cup latte', '3.3.5'),
    ('brew to latte', '3.3.5'),
    ('pour from spout', '3.3.1'),
    ('liquid spills over rim', '3.3.1'),
    ('liquid leaks through wall', '3.3.1'),
    ('container collider for water/rice', '3.3.1'),
    ('container collider for water/rice', '3.3.2'),
    ('squeeze', '3.2.2.1'),
    ('threaded cap', '2.2.11'),
    ('jar lid twist', '2.2.11'),
    ('screw on a bottle cap', '2.2.11'),
    ('lead screw handwheel', '2.2.5'),
    ('thread pitch', '2.2.5'),
    ('twist a threaded part with the fingers', '4.4.3'),
    # Continuous particle surface rendering leaf (6.15)
    ('liquid surface', '6.15'),
    ('render liquid', '6.15'),
    ('particle surface', '6.15'),
    ('water rendering', '6.15'),
    ('surface reconstruction', '6.15'),
    ('fluid render', '6.15'),
    ('static soft goods', '1.1.9'),
    ('peel a seal', '3.2.1.7'),
    ('pillow fill', '3.2.2.3'),
    ('release a part when a joint turns', '2.1.4'),
    ('install behavior script', '2.1.2'),
    ('soft material stiffness', '3.2.2.1'),
    ('library mjcf', '1.1.4'),
    ('settle bake', '1.2'),
    ('reachable static', '8.13'),
    ('screw in a bulb', '2.2.11'),                                            # loose-part threaded engagement
    ('screw on a cap', '2.2.11'),
    ('thread engages', '2.2.11'),
    ('nut onto bolt', '2.2.11'),
    ('nut sinks when pressed', '2.2.11'),
    ('threaded part slides down under push', '2.2.11'),
    ('liquid spill rinse', '3.1.1'),
    ('rinse a stain', '3.1.1'),
    ('cloth_uipc wipe', '3.1.1'),
    ('evaporation', '3.3.1'),
    ('towel absorb', '3.3.1'),
    ('particle lifecycle', '3.3.1'),
    ('drilling bore material removal subtractive cutting hole', '3.5.1'),  # real search (lathe run)
    ('joint drive motor coupled joint rotary speed', '2.3.1'),           # real search (lathe run)
]
LOOSE = PHRASES[-2:]
TOP_FIVE = [('rubber grip handle', '3.1.6'), ('slippery floor', '3.1.6'), ('polish', '3.1.7'), ('make it shiny', '3.1.7'),
            ('gloss goal', '7.16'),
            ('soft wiping', '3.2.1.1'), ('wipe rag', '3.2.1.1'), ('rag', '3.2.1.1'), ('towel', '3.2.1.1'), ('towel', '3.2.1.2'),
            ('sponge', '3.2.2.1'), ('wipe', '3.1.1'), ('wiping', '3.1.1')]


class CapabilityFindabilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.index = ix.open_index(TREE, path=Path(cls.tmp.name) / 'capabilities.sqlite')

    @classmethod
    def tearDownClass(cls):
        cls.index.close()
        cls.tmp.cleanup()

    def test_agent_wording_finds_the_bound_node_in_the_top_three(self):
        for phrase, node in PHRASES:
            with self.subTest(phrase=phrase):
                top = [h['id'] for h in ix.search(self.index, phrase, limit=10)[0][:3]]
                self.assertTrue(any(i == node or i.startswith(node + '.') for i in top), (node, top))

    def test_weak_workflow_searches_warn_before_the_first_hit(self):
        from ars.agent_workflows_verified.knowledge import cli
        queries = (
            'save_plan ProjectStore put_bytes',
            'ars.task.v2 task json save plan',
            'embodiment mapping schema',
            'checkpoint JSON field byte budget fba.meta',
            'HUM-18 final goal initial keep',
            'python goal cloth particle positions',
            'seal must hold driver publish trial gate',
            'inputs task.json run_dir hint_review',
            'overview reserved camera name renderer designated camera size',
        )
        for query in queries:
            with self.subTest(query=query), redirect_stdout(StringIO()) as out:
                cli.main(['--root', str(TREE), '--index', str(self.index.path), 'search', *query.split()])
                self.assertTrue(out.getvalue().startswith('(low confidence:'), out.getvalue())

    def test_wiper_nouns_find_cloth_and_soft_volumes(self):
        for phrase, node in TOP_FIVE:
            with self.subTest(phrase=phrase):
                top = [h['id'] for h in ix.search(self.index, phrase, limit=10)[0][:5]]
                self.assertIn(node, top)
        self.assertEqual(ix.search(self.index, 'wipe', limit=3)[0][0]['id'], '3.1.1')
        self.assertEqual(ix.search(self.index, 'wipe', limit=3)[1]['typos'], {})  # wipe is a word here, not wide/wire

    def test_terms_that_never_meet_fall_back_to_the_or_pass(self):
        for phrase, node in LOOSE:
            with self.subTest(phrase=phrase):
                hits, info = ix.search(self.index, phrase, limit=10)
                self.assertTrue(info['fuzzy'])
                self.assertEqual([h['id'] for h in hits if not h.get('fuzzy')], [])  # the AND of the terms is empty
                self.assertIn(node, [h['id'] for h in hits[:3]])


if __name__ == '__main__':
    unittest.main()
