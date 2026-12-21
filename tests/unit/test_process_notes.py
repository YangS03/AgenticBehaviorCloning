import importlib.util
from pathlib import Path
import re
import unittest

from ars.front.cli.structure import check_process_notes

# tools/ is not a package on the test path (the recorder runs tests/unit isolated): load the release rules by file
_RULES_PATH = Path(__file__).resolve().parents[2] / 'tools' / 'dev' / 'runtime' / 'release_rules.py'
if _RULES_PATH.is_file():
    _spec = importlib.util.spec_from_file_location('release_rules', _RULES_PATH)
    _rules = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_rules)
    FILE_RULE_EXEMPT, FILE_RULES = _rules.FILE_RULE_EXEMPT, _rules.FILE_RULES
else:
    FILE_RULE_EXEMPT = FILE_RULES = None


class ProcessNotes(unittest.TestCase):
    def test_worker_notes_and_product_files(self):
        notes = ["REPORT.md", "REPORT-eval-audit-goals.md", "docs/REPORT-eval.md", "src/work/HANDOFF-week.md", "docs/upstream/PAUSE.md",
                 "tests/records-old/BRIEF.md", "tools/progress-update.MD"]
        product = ["src/prompts/audit-tags.md", "docs/REPORT-assets/README.md", "src/reports.py"]
        record = "tests/records/physics/ab/REPORT.md"
        self.assertEqual(check_process_notes(notes + product + [record]),
                         [f"{p}: keep worker process notes outside the repository" for p in notes])
        if FILE_RULES is not None:
            x17 = next(pattern for rule, _, pattern, _, _ in FILE_RULES if rule == "X17")
            self.assertEqual([p for p in notes + product if re.search(x17, p)
                              and not re.search(FILE_RULE_EXEMPT["X17"], p)], notes)
