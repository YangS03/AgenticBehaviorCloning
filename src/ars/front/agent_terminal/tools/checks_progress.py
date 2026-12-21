"""What a running ars_checks call has shown so far: the fields its RUNNING answers add."""
import time

from ars.base.process.watched import parse_progress
from ..session.common import CALL_RUN

# What a RUNNING answer of ars_checks adds (ChecksProgress)
CHECKS_RUNNING_FIELDS = {'modules': 'structure', 'in_progress': 'structure', 'commit': 'meta', 'head_moved': 'meta'}


class ChecksProgress:
    """What the checks CLI of one ars_checks call has printed so far. Called, it gives the RUNNING fields: `modules`,
    the summary of each finished module (its counts line and its fail/unknown rows, without their fix and doc hints);
    `in_progress`, the items started and not finished with their elapsed seconds; `commit`, the commit the run is
    bound to (None until the CLI names it); `head_moved`, whether the scene repository HEAD now differs from it."""
    def __init__(self):
        self.modules, self.started, self.commit, self.root = [], {}, None, None
        self.rows = False  # the last line belonged to a module summary

    @classmethod
    def attach(cls):
        """A new one, set as the progress function of the tool call being executed (calls.py), if there is one."""
        progress = cls()
        if CALL_RUN.get() is not None:
            CALL_RUN.get()['progress'] = progress
        return progress

    def line(self, line):
        """One output line of the CLI (watched_run on_line)."""
        if line.startswith('  '):
            if self.rows and not line.startswith('    '):  # a row of the module summary; its hints are indented deeper
                self.modules[-1] += '\n' + line.rstrip()
            return
        self.rows = line.startswith('checks: [')
        event = parse_progress(line)
        if event is not None:
            if event['done'] >= event.get('total', float('inf')):
                self.started.pop(event['stage'], None)
            else:
                self.started.setdefault(event['stage'], time.monotonic() - event['elapsed_s'])
        elif line.startswith('checks: commit '):
            _, _, self.commit, _, self.root = line.rstrip('\n').split(' ', 4)
        elif self.rows:  # a module ended: modules run one after another
            self.modules.append(line.removeprefix('checks: ').rstrip())
            self.started.clear()

    def __call__(self):
        from ars.base.project.scene_repo import SceneRepo
        now = time.monotonic()
        return dict(modules=list(self.modules),
                    in_progress=[dict(item=item, elapsed_s=round(now - since)) for item, since in list(self.started.items())],
                    commit=self.commit, head_moved=self.commit is not None and SceneRepo(self.root).head() != self.commit)
