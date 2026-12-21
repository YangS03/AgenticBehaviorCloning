"""Git repositories ARS creates or reads keep working below a deep directory (Git for Windows MAX_PATH).

Every git argv on a scene repository, recon workspace, variant, bundle or asset source comes from
ars.base.contracts.scene.repo.git_command, which always sets core.longpaths. Without it Git for Windows reports tracked files
past MAX_PATH as deleted, so a committed scene with deep dependencies/<hash>/... paths looked dirty to the checks.
"""
import ast
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from ars.agent_workflows_verified.scene_tools.workspace import AUTHOR, dirty, git
from ars.world.assets.sources import source_revision
from ars.base.contracts.scene.repo import git_command

SRC = Path(__file__).resolve().parents[2] / 'src' / 'ars'
# git on the ARS source checkout itself (candidate sha, dev tooling), not on a scene or workspace repository.
SOURCE_CHECKOUT = {
    'app/evaluation/action_video.py',  # ars video --actions: the default run commit is the ARS checkout HEAD
    'front/cli/dev.py',
    'agent_workflows_verified/driver/run.py',
    'agent_workflows_verified/flows/teacher_student/entry.py',
    'agent_workflows_verified/driver/input_edit.py',  # ars inputs derive: provenance records the ARS checkout HEAD
    'agent_workflows_verified/flows/real2sim/reference_replay.py',
    'agent_workflows_verified/knowledge/links.py',  # ars tree impact: git diff of the ARS checkout (repo_root)
    'agent_workflows_verified/flows/knowledge_growth/video/pipeline.py',
    'agent_workflows_verified/knowledge/view.py',  # tree view GitHub links: branch of the ARS checkout (links.repo_root)
    'app/evaluation/episode_replay.py',
    'front/editor/web/tools/validate-load.py',  # export benchmark evidence records the ARS checkout HEAD
}
RUNNERS = {'run', 'Popen', 'call', 'check_call', 'check_output', 'create_subprocess_exec'}


def _names_git(node):
    """`node` (the first argv element) is the literal 'git' or a git_executable(...) call."""
    return any((isinstance(n, ast.Constant) and n.value == 'git')
               or (isinstance(n, ast.Call) and getattr(n.func, 'id', getattr(n.func, 'attr', None)) == 'git_executable')
               for n in ast.walk(node))


def hand_built_git_argv(path):
    """Lines of `path` that start a git argv without git_command: a list/tuple whose first element names git, or a
    subprocess call whose first argument is 'git'."""
    lines = []
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts and _names_git(node.elts[0]):
            lines.append(node.lineno)
        elif (isinstance(node, ast.Call) and node.args and getattr(node.func, 'id', getattr(node.func, 'attr', None)) in RUNNERS
              and isinstance(node.args[0], ast.Constant) and node.args[0].value == 'git'):
            lines.append(node.lineno)
    return lines


def _deep_root(test):
    base = Path(os.environ.get('ARS_TEST_TMP') or tempfile.gettempdir())
    root = Path(tempfile.mkdtemp(dir=base, prefix='longpaths-'))
    if len(str(root)) > 215:
        test.skipTest(f'temp root is already {len(str(root))} characters deep')
    return root


class GitLongPaths(unittest.TestCase):
    def test_commit_and_revision_below_max_path(self):
        root = _deep_root(self)
        # The repository root stays below MAX_PATH (Windows cannot chdir past it); .git/objects/xx/<38 hex> lands past it.
        source = root
        while len(str(source)) < 215:
            source = source / ('d' * 10)
        try:
            (source / 'model').mkdir(parents=True)
            (source / 'model' / 'model.xml').write_text('<mujoco/>\n', encoding='utf-8')
        except OSError as exc:  # Python itself without Windows long-path support: nothing for git to fix
            self.skipTest(f'the OS refuses long paths for Python: {exc}')
        git_argv = git_command(source)
        for args in (['init', '-q'], ['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@invalid', 'commit', '-q', '-m', 'deep']):
            subprocess.run([*git_argv, *args], check=True, capture_output=True)
        self.assertGreater(len(str(source / '.git' / 'objects' / '00' / ('0' * 38))), 260)
        self.assertRegex(source_revision(source), r'^[0-9a-f]{40}$')

    def test_committed_deep_file_is_not_dirty(self):
        """The h2s pre-trial failure: a scene committed with a tracked file past MAX_PATH must read clean.
        On Linux and macOS there is no MAX_PATH, so this passes either way; it catches the bug on Windows hosts."""
        root = _deep_root(self)
        deep = root
        while len(str(deep)) < 250:
            deep = deep / ('0123456789abcdef' * 2)
        try:
            deep.mkdir(parents=True)
            (deep / 'semantics.json').write_text('{}\n', encoding='utf-8')
        except OSError as exc:
            self.skipTest(f'the OS refuses long paths for Python: {exc}')
        self.assertGreater(len(str(deep / 'semantics.json')), 260)
        git(root, 'init', '-q')
        git(root, 'add', '-A')
        git(root, *AUTHOR, 'commit', '-q', '-m', 'deep dependency')
        self.assertEqual(dirty(root), '')

    def test_command_shape(self):
        argv = git_command(Path('/repo'), '-c', 'core.autocrlf=false')
        self.assertEqual(argv[:1], ['git'])
        self.assertIn('core.longpaths=true', argv)
        self.assertEqual(argv[-2:], ['-C', str(Path('/repo'))])
        self.assertLess(argv.index('core.autocrlf=false'), argv.index('-C'))
        for argv in (git_command('/repo'), git_command('/repo', executable='/opt/git/bin/git')):
            self.assertEqual(argv[argv.index('core.longpaths=true') - 1], '-c')
        self.assertEqual(git_command('/repo', executable='/opt/git/bin/git')[0], '/opt/git/bin/git')

    def test_no_hand_built_git_argv(self):
        """Scene/workspace git goes through git_command; only SOURCE_CHECKOUT modules build their own argv."""
        found = {}
        for path in sorted(SRC.rglob('*.py')):
            relative = path.relative_to(SRC).as_posix()
            if relative != 'base/contracts/scene/repo.py' and (lines := hand_built_git_argv(path)):
                found[relative] = lines
        unexpected = {name: lines for name, lines in found.items() if name not in SOURCE_CHECKOUT}
        self.assertEqual(unexpected, {}, 'build scene/workspace git argv with ars.base.contracts.scene.repo.git_command '
                                         '(or add an ARS source-checkout call to SOURCE_CHECKOUT)')
        self.assertEqual(SOURCE_CHECKOUT - set(found), set(), 'stale SOURCE_CHECKOUT entries')


if __name__ == '__main__':
    unittest.main()
