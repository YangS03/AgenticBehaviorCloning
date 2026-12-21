import argparse
import contextlib
import io
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from ars.front.cli.main import main


class CliOptions(unittest.TestCase):
    def test_options_do_not_collide_with_powershell_parameters(self):
        wrapper = (Path(__file__).resolve().parents[2] / "tools" / "scripts_win" / "Invoke-Ars.ps1").read_text(encoding="utf-8")
        block = re.search(r"^\$WrapperOptions = @\{(.*?)^\}", wrapper, re.M | re.S).group(1)
        parameters = re.findall(r"^\s+(\w+) =", block, re.M)
        with patch.object(argparse.ArgumentParser, "parse_args", autospec=True, side_effect=SystemExit) as parse:
            with self.assertRaises(SystemExit):
                main([])
        collisions = set()

        def visit(parser):
            for action in parser._actions:
                for option in action.option_strings:
                    for parameter in parameters:
                        if parameter.casefold().startswith(option.lstrip("-").casefold()):
                            collisions.add((parser.prog, option, parameter))
                if isinstance(action, argparse._SubParsersAction):
                    for child in action.choices.values():
                        visit(child)

        visit(parse.call_args.args[0])
        self.assertEqual(collisions, set())

    def test_pipeline_run_directory_option(self):
        with patch('ars.agent_workflows_verified.driver.run.run', return_value={"state": "succeeded"}) as run, \
                patch("ars.front.cli.main.pipeline_ports", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["pipeline", "run", "--input", "inputs", "--run-dir", "run"]), 0)
        self.assertEqual(run.call_args.args, (Path("inputs"), Path("run")))
        with patch('ars.agent_workflows_verified.driver.run.run', return_value={"state": "succeeded"}) as run, \
                patch("ars.front.cli.main.pipeline_ports", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["pipeline", "run", "--input", "inputs", "--out", "run"]), 0)
        self.assertEqual(run.call_args.args, (Path("inputs"), Path("run")))
        with contextlib.redirect_stdout(io.StringIO()) as help_text, self.assertRaises(SystemExit):
            main(["pipeline", "run", "--help"])
        self.assertIn("--run-dir", help_text.getvalue())
        self.assertIn("--out", help_text.getvalue())
