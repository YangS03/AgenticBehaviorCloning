"""Task launch scripts (tools/scripts_linux, tools/scripts_win; index tools/README.md) only call what exists.

Every `ars` subcommand a script starts resolves in the CLI parser and accepts the options the script passes; every
`-m ars.*` module and every repository path a script names exists; every script is in the index; no script holds
network-management commands; `compare_test_results.py env` gives the record environment the module-run scripts use.
"""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
LINUX = ROOT / 'tools' / 'scripts_linux'
WINDOWS = ROOT / 'tools' / 'scripts_win'
WORD = re.compile(r'^[a-z][a-z0-9-]*$')
LOCAL_ONLY = {'tools/launch/artifact-root.local.json'}  # untracked per-host configuration a script may read


def unindexed_helpers():
    """Regex of the gate/A-B/worktree helpers (release rule X13): developer tools that stay out of the export and
    out of the public index tools/README.md."""
    rules_path = ROOT / 'tools' / 'dev' / 'runtime' / 'release_rules.py'
    if not rules_path.is_file():
        return re.compile(r'(?!)')
    spec = importlib.util.spec_from_file_location('release_rules', rules_path)
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    return re.compile(next(rule[2] for rule in rules.FILE_RULES if rule[0] == 'X13'))


def scripts():
    return sorted(LINUX.glob('*.sh')) + sorted(WINDOWS.glob('*.ps1'))


def bash_calls(text):
    """(subcommand words, options) of each `ars_cli <words> ...` line and the options a script adds through pass+=."""
    calls = []
    for line in text.splitlines():
        match = re.search(r'\bars_cli\s+(.*)', line)
        if not match or line.lstrip().startswith(('#', 'ars_cli()')):
            continue
        tokens = match.group(1).split()
        words = []
        for token in tokens:
            if not WORD.match(token):
                break
            words.append(token)
        if words:
            calls.append((words, set(re.findall(r'(?<![\w-])--[a-z][a-z0-9-]*', match.group(1)))))
    extra = set(re.findall(r'pass\+=\((--[a-z][a-z0-9-]*)', text))
    return calls, extra


def powershell_calls(text):
    """Subcommand words of each `$arguments = @('<word>', ...` and the '--options' added to $arguments (= or +=)."""
    commands, options = [], set()
    for line in text.splitlines():
        if not re.search(r'\$arguments\s*\+?=', line) or line.lstrip().startswith('#'):
            continue
        assignment = re.search(r'\$arguments\s*=\s*@\((.*)', line)
        if assignment:
            words = []
            for item in assignment.group(1).split(','):
                literal = re.fullmatch(r"\s*'([^']*)'\s*\)?\s*", item)
                if not literal or not WORD.match(literal.group(1)):
                    break
                words.append(literal.group(1))
            if words:
                commands.append(words)
        options.update(re.findall(r"'(--[a-z][a-z0-9-]*)'", line))
    return commands, options


_HELP = {}


def cli_help(words):
    """Help text of `ars <words>` from the real parser, or None when argparse rejects the words."""
    key = tuple(words)
    if key not in _HELP:
        from ars.front.cli.main import main
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                main([*words, '--help'])
                code = 0
            except SystemExit as exit_:
                code = exit_.code
        text = out.getvalue()
        _HELP[key] = text if code in (0, None) and text.startswith('usage: ars ' + ' '.join(words)) else None
    return _HELP[key]


def candidate_commands():
    """{subcommand words: whether the real parser requires --candidate}, for every documented `ars` command."""
    found = {}
    def visit(words):
        text = cli_help(words)
        if text is None:
            return
        usage = text.split('\n\n')[0]
        nested = re.search(r'\{([^}]*)\}\s+\.\.\.', usage)
        for word in re.sub(r'\s', '', nested.group(1)).split(',') if nested else ():
            visit((*words, word))
        if words and not nested:
            found[words] = bool(re.search(r'(?<!\[)--candidate\b', usage))
    visit(())
    visit(('eval', 'run'))  # dispatched ahead of `ars eval <task>`
    return found


class LaunchScriptTests(unittest.TestCase):
    @unittest.skipIf(os.name == 'nt' or not shutil.which('bash'), 'ars.sh runs on POSIX hosts')
    def test_ars_sh_adds_candidate_only_where_required(self):
        commands = candidate_commands()
        self.assertTrue(commands['eval',] and commands['real2sim', 'iterate'])
        self.assertFalse(commands['eval', 'run'])
        with tempfile.TemporaryDirectory() as work:
            env = dict(os.environ, ARS_HOME=work, ARS_ARTIFACT_ROOT=work, ARS_VENV=str(Path(work) / 'venv'),
                       ARS_MAIN_PY=sys.executable, ARS_REPO=str(ROOT))
            for words, required in commands.items():
                out = subprocess.run(['bash', str(LINUX / 'ars.sh'), '--dry-run', *words, 'input.json'], env=env,
                                     capture_output=True, text=True, check=True).stdout
                self.assertEqual('--candidate' in out.split('cmd:')[1], required, words)

    @unittest.skipUnless(shutil.which('powershell') or shutil.which('pwsh'), 'needs PowerShell')
    def test_invoke_ars_adds_candidate_only_where_required(self):
        text = (WINDOWS / 'Invoke-Ars.ps1').read_text(encoding='utf-8')
        rule = re.search(r'\$needsCandidate = .*?(?=\n    if )', text, re.S).group(0)
        commands = {words: required for words, required in candidate_commands().items() if words[0] != 'editor'}
        lines = [f"$command='{words[0]}'; $operation='{(*words, 'input.json')[1]}'; {rule}; \"$needsCandidate\"" for words in commands]
        out = subprocess.run([shutil.which('pwsh') or shutil.which('powershell'), '-NoProfile', '-Command', '-'],
                             input='\n'.join(line.replace('\n', ' ') for line in lines) + '\n', capture_output=True, text=True, check=True).stdout
        self.assertEqual(dict(zip(commands, (line == 'True' for line in out.split()), strict=True)), commands)

    def test_cli_commands_and_options_exist(self):
        checked = 0
        for path in scripts():
            text = path.read_text(encoding='utf-8')
            if path.suffix == '.sh':
                calls, extra = bash_calls(text)
                groups = [(words, options) for words, options in calls]
                pooled = extra
            else:
                commands, pooled = powershell_calls(text)
                groups = [(words, set()) for words in commands]
            if not groups:
                continue
            accepted = set()
            for words, options in groups:
                help_text = cli_help(words)
                self.assertIsNotNone(help_text, f'{path.name}: `ars {" ".join(words)}` is not an ars command')
                known = set(re.findall(r'(?<![\w-])--[a-z][a-z0-9-]*', help_text))
                self.assertEqual(sorted(options - known - {'--help'}), [], f'{path.name}: ars {" ".join(words)}')
                accepted |= known
                checked += 1
            self.assertEqual(sorted(pooled - accepted), [], f'{path.name}: options no ars command here accepts')
        self.assertGreaterEqual(checked, 15)

    def test_modules_and_repository_paths_exist(self):
        for path in scripts():
            text = path.read_text(encoding='utf-8')
            for module in re.findall(r'-m\s+(ars(?:\.\w+)+)', text):
                self.assertIsNotNone(importlib.util.find_spec(module), f'{path.name}: module {module}')
            for match in re.finditer(r'(?<![\w/\\$.<-])((?:tools|examples|src|tests)[/\\][\w./\\-]+)', text):
                if text[match.end():match.end() + 1] in ('<', '$', '{', '*'):
                    continue  # a pattern such as sgs-<ex> or tests/$suite, not one path
                found = match.group(1)
                relative = found.replace('\\', '/').rstrip('./')
                self.assertTrue(relative in LOCAL_ONLY or (ROOT / relative).exists(), f'{path.name}: {found} does not exist')

    def test_every_script_is_in_the_index(self):
        index = (ROOT / 'tools' / 'README.md').read_text(encoding='utf-8')
        helpers = unindexed_helpers()
        for path in scripts():
            if helpers.match(path.relative_to(ROOT).as_posix()):
                continue
            self.assertIn(f'({path.parent.name}/{path.name})', index, f'{path.name} missing from tools/README.md')

    def test_no_network_management_or_ssh_config(self):
        for path in scripts():
            text = path.read_text(encoding='utf-8')
            self.assertIsNone(re.search(r'(?i)\b(tailscale|netbird)\b|\.ssh[/\\]config|ssh-keygen', text), path.name)

    @unittest.skipIf(os.name == 'nt' or not shutil.which('bash'), 'bash syntax check on POSIX hosts')
    def test_bash_syntax(self):
        for path in sorted(LINUX.glob('*.sh')):
            result = subprocess.run(['bash', '-n', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f'{path.name}: {result.stderr}')

    def test_record_environment_for_module_runs(self):
        tool = ROOT / 'tools' / 'dev' / 'compare_test_results.py'
        with tempfile.TemporaryDirectory() as work:
            out = subprocess.run([sys.executable, '-I', '-B', str(tool), 'env', '--repo', str(ROOT), '--work', work,
                                  '--profile', 'cpu', '--label', 'unit-cpu/test_x'],
                                 capture_output=True, text=True, check=True).stdout
            env = dict(line.split('=', 1) for line in out.splitlines())
            self.assertEqual(env['ARS_TEST_DEVICE'], 'cpu')
            self.assertEqual(env['OMP_NUM_THREADS'], '1')
            self.assertTrue(Path(env['ARS_TEST_TMP']).is_dir())
            self.assertTrue(Path(env['ARS_TEST_TMP']).resolve().is_relative_to(Path(work).resolve()))


if __name__ == '__main__':
    unittest.main()
