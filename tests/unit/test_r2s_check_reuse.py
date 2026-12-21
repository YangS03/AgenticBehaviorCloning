"""checks.run --reuse (checks/reuse.py): a module's verdicts are kept (on its commit, or copied to a later commit when
the module is not bound to one) while nothing it read changed; workspace.show_many reads blobs as git show does."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from r2s_support import rubric_for, run_rec
from test_r2s_checks import build
from ars.agent_workflows_verified.rubric.loader import RUBRIC_DIR, ForChecks, Rubric
from ars.agent_workflows_verified.checks import reuse, run as checks_run
from ars.agent_workflows_verified.scene_tools.workspace import AUTHOR, ReconError, git, show_many


def fake_ctx(**config):
    rubric = SimpleNamespace(not_applicable=lambda profile: set())
    return SimpleNamespace(commit="c" * 40, tree="t" * 40, items=[{"id": "X-01"}], thresholds={}, rubric=rubric,
                           ws=SimpleNamespace(profile="video-human", config=config), phase="all", _reuse_inputs="i" * 64)


class ReuseRecord(unittest.TestCase):
    """track/record/matches on plain files: a read, an existence probe, a listing and a note each bind the record."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="reuse_", dir=os.environ.get("ARS_TEST_TMP")))
        self.addCleanup(shutil.rmtree, self.root, True)
        (self.root / "read.json").write_text("{}")
        (self.root / "listed").mkdir()
        reuse.NOTES["test.value"] = lambda ctx: ctx.value
        self.addCleanup(reuse.NOTES.pop, "test.value")

    def run_module(self, ctx, value="goal"):
        with reuse.track():
            (self.root / "read.json").read_text()
            (self.root / "absent.json").is_file()
            sorted((self.root / "listed").iterdir())
            reuse.note("test.value", value)
            (self.root / "written.json").write_text("{}")
            return dict(verdicts=[], reuse=reuse.record(ctx, "static"))

    def test_each_dependency_binds_the_record(self):
        ctx = fake_ctx()
        ctx.value = "goal"
        data = self.run_module(ctx)
        self.assertEqual(set(data["reuse"]["probed"]), {str(self.root / "absent.json")})
        self.assertNotIn(str(self.root / "written.json"), data["reuse"]["reads"])
        self.assertTrue(reuse.matches(ctx, "static", data))
        self.assertFalse(reuse.matches(ctx, "mj", data), "the key holds the module")
        changes = (lambda: (self.root / "read.json").write_text('{"a": 1}'),
                   lambda: (self.root / "absent.json").write_text("{}"),
                   lambda: (self.root / "listed" / "new").write_text(""),
                   lambda: setattr(ctx, "value", "other goal"),
                   lambda: ctx.thresholds.update({"X-01": {"max": 1}}),
                   lambda: ctx.ws.config.update(profile="other"))
        for change in changes:
            ctx.value, ctx.thresholds, ctx.ws.config = "goal", {}, {}
            for path in ("absent.json", "listed/new"):
                (self.root / path).unlink(missing_ok=True)
            (self.root / "read.json").write_text("{}")
            data = self.run_module(ctx)
            self.assertTrue(reuse.matches(ctx, "static", data))
            change()
            self.assertFalse(reuse.matches(ctx, "static", data), change)

    def test_trajectory_event_answers_bind_not_the_file(self):
        """A record holds the event() answers; events appended later (every rec commit adds one) keep it unless an
        answer changes."""
        trajectory = self.root / "trajectory.jsonl"
        trajectory.write_text('{"seq": 0}\n')
        ctx = fake_ctx()
        ctx.ws.events = lambda: [json.loads(line) for line in trajectory.read_text().splitlines()]
        with reuse.track():
            self.assertEqual((reuse.event(ctx, "evt-0"), reuse.event(ctx, "evt-2")), (True, False))
            data = dict(verdicts=[], reuse=reuse.record(ctx, "video"))
        self.assertEqual(data["reuse"]["reads"], {})
        for seq, kept in ((1, True), (2, False)):
            with trajectory.open("a") as stream:
                stream.write(json.dumps({"seq": seq}) + "\n")
            ctx._reuse_events = None
            self.assertEqual(reuse.matches(ctx, "video", data), kept, seq)

    def test_only_inputs_exist_as_inputs_in_the_run_folder(self):
        """Probes and listings in the check run's folder count only in its inputs/ folder (the driver's files); what a
        module reads there counts."""
        out = self.root / "checks"
        run = out / "runs" / "scene" / ("c" * 12)
        for folder in (run / "inputs", run / "ars", out / "cache"):
            folder.mkdir(parents=True)
        (out / "cache" / "k.json").write_text("{}")
        ctx = fake_ctx()
        ctx.ws.output_root, ctx.run_dir = out, run
        with reuse.track(ctx):
            (run / "ars").is_dir(), (run / "inputs" / "task.json").is_file()
            sorted((run / "ars").iterdir())
            (run / "ars" / "k.json").is_file(), (out / "cache" / "k.json").read_text()
            data = dict(verdicts=[], reuse=reuse.record(ctx, "ars"))
        self.assertEqual(set(data["reuse"]["probed"]), {"@run/inputs/task.json"})
        self.assertEqual((data["reuse"]["listed"], list(data["reuse"]["reads"])), ({}, [str(out / "cache" / "k.json")]))
        (run / "ars").rmdir()
        self.assertTrue(reuse.matches(ctx, "ars", data))
        (run / "inputs" / "task.json").write_text("{}")
        self.assertFalse(reuse.matches(ctx, "ars", data))

    def test_scope_reuses_only_the_named_objects(self):
        from ars.agent_workflows_verified.checks import scope
        ctx = fake_ctx()
        ctx.ws.root, ctx.ws.env, ctx.ws.profile = self.root, lambda: {}, "video-task"
        ctx.objects = [SimpleNamespace(name=n, record={}) for n in ("a", "b")]
        ctx.world = SimpleNamespace(out=Path(tempfile.mkdtemp(prefix="world_", dir=os.environ.get("ARS_TEST_TMP"))))
        self.addCleanup(shutil.rmtree, ctx.world.out, True)
        state = ctx.world.out / "initial.json"
        state.write_text("{}")

        def inputs(commit, subject, **fields):
            ctx.run_dir = self.root / commit
            folder = ctx.run_dir / "inputs"
            folder.mkdir(parents=True, exist_ok=True)
            goal = folder / "goal.json"
            goal.write_text(json.dumps({"goal": {"kind": "body_axis", "subject": subject}}))
            ref = {"path": str(goal), "sha256": reuse._content(goal)}
            (folder / "task.json").write_text(json.dumps(dict(replay={"task": ref}, **fields)))

        inputs("first", "a/link")
        for module in ("ars", "mj"):
            with reuse.track(ctx), patch.object(scope, "supports", return_value={}):
                scope.of(ctx)
                state.read_text()
                data = dict(reuse=reuse.record(ctx, module))
            self.assertEqual(data["reuse"]["reads"], {})
            inputs("next", "a/link", unused=1, attempts=[1], driver_trial={"id": 2})
            self.assertTrue(reuse.matches(ctx, module, data))
            inputs("next", "b/link")
            self.assertFalse(reuse.matches(ctx, module, data))
            ctx.run_dir = self.root / "first"

    def test_a_check_world_folder_around_inputs_holds_inputs(self):
        """The check world job's files are products only when its folder is apart from the scene and the run folder."""
        ctx = fake_ctx()
        run = self.root / "run"
        (run / "inputs").mkdir(parents=True)
        (run / "inputs" / "real.txt").write_text("a")
        ctx.ws.root, ctx.ws.output_root, ctx.run_dir = self.root / "scene", self.root / "out", run
        ctx.world = SimpleNamespace(out=run)
        with reuse.track(ctx):
            (run / "inputs" / "real.txt").read_text()
            data = dict(verdicts=[], reuse=reuse.record(ctx, "static"))
        self.assertEqual(list(data["reuse"]["reads"]), ["@run/inputs/real.txt"])
        (run / "inputs" / "real.txt").write_text("b")
        self.assertFalse(reuse.matches(ctx, "static", data))

    def test_git_on_the_scene_binds_the_record(self):
        """A git process that may be on the scene repository binds the module to the commit (on Windows the audit
        event carries one command line string, which used to hide git); only git plainly on another folder does not."""
        scene, other = self.root / "scene", self.root / "other"
        for folder in (scene, other):
            folder.mkdir()
            git(folder, "init", "-q")
        ctx = fake_ctx()
        ctx.ws.root = scene
        runs = ((["git", "-C", str(scene), "status"], {}, True),
                (["git", "-C", str(other), "status"], {}, False),
                (["git", "status"], dict(cwd=other), False),
                (["git", "-C", ".", "status"], dict(cwd=scene), True),
                (["git", "-C", str(other), "-C", str(scene), "status"], {}, True),
                (["git", f"--git-dir={scene / '.git'}", "status"], dict(cwd=other), True),
                (["git", "status"], dict(cwd=other, env={**os.environ, "GIT_DIR": str(scene / ".git")}), True),
                (f"git -C {scene} status", dict(shell=True), True),
                (["env", "git", "status"], dict(cwd=other), True),
                (["timeout", "5", "git", "status"], dict(cwd=other), True))
        for args, options, bound in runs:
            with reuse.track(ctx):
                subprocess.run(args, capture_output=True, check=True, **options)
                data = reuse.record(ctx, "static")
            self.assertEqual(data["bound"], ["git"] if bound else [], args)

    @unittest.skipIf(os.name == "nt", "symbolic links need a privilege on Windows")
    def test_paths_through_symbolic_links_are_their_folders(self):
        scene, run = self.root / "scene", self.root / "run"
        scene.mkdir()
        git(scene, "init", "-q")
        (run / "inputs").mkdir(parents=True)
        (run / "inputs" / "real.txt").write_text("a")
        for target in (scene, run):
            (self.root / f"link-{target.name}").symlink_to(target, target_is_directory=True)
        ctx = fake_ctx()
        ctx.ws.root, ctx.ws.output_root, ctx.run_dir = scene, self.root / "out", run
        for args, options in ((["git", "-C", str(self.root / "link-scene"), "status"], {}),
                              (["git", "status"], dict(cwd=self.root / "link-scene"))):
            with reuse.track(ctx):
                subprocess.run(args, capture_output=True, check=True, **options)
                self.assertEqual(reuse.record(ctx, "static")["bound"], ["git"], args)
        ctx.world = SimpleNamespace(out=self.root / "link-run")
        with reuse.track(ctx):
            (run / "inputs" / "real.txt").read_text()
            data = dict(verdicts=[], reuse=reuse.record(ctx, "static"))
        (run / "inputs" / "real.txt").write_text("b")
        self.assertFalse(reuse.matches(ctx, "static", data))

    @unittest.skipUnless(os.name == "nt", "Windows command lines")
    def test_windows_command_lines_split_as_given(self):
        args = ["C:\\Program Files\\Git\\cmd\\git.exe", "-C", "C:\\a b\\", 'say "hi"', "", "x\\\\"]
        self.assertEqual(reuse._windows_argv(subprocess.list2cmdline(args)), args)
        self.assertEqual(reuse._windows_argv(""), [])

    def test_matching_registers_the_goal_note(self):
        """static, the first module, is matched before a checker imports scope: matches() registers its note."""
        code = ("from ars.agent_workflows_verified.checks import reuse; before = 'scope.goals' in reuse.NOTES; "
                "reuse.matches(None, 'static', None); print(before, 'scope.goals' in reuse.NOTES)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.split(), ["False", "True"])

    def test_scene_inputs_and_bound_commit(self):
        ctx = fake_ctx()
        ctx.value = "goal"
        free = self.run_module(ctx)
        self.assertEqual(free["reuse"]["bound"], [])
        ctx.commit, ctx.tree = "d" * 40, "u" * 40
        self.assertTrue(reuse.matches(ctx, "static", free), "a module that never read the commit matches on another")
        with reuse.track():
            reuse.bind("commit")
            bound = dict(verdicts=[], reuse=reuse.record(ctx, "static"))
        self.assertEqual(bound["reuse"]["bound"], ["commit"])
        self.assertTrue(reuse.matches(ctx, "static", bound))
        ctx.commit = "e" * 40
        self.assertFalse(reuse.matches(ctx, "static", bound), "a bound module matches on its commit only")
        ctx._reuse_inputs = "j" * 64
        self.assertFalse(reuse.matches(ctx, "static", free), "a committed scene file outside UNREAD changed")

    def test_unread_scene_files(self):
        """What the worker never reads (worker_unread) is outside the key."""
        for name in (".gitignore", "log.md", "evidence/final/x.png", "evidence/final/video/final_video.json", "evidence/video.json",
                     "evidence/drill.json", "evidence/files/ab/cameras.json", "evidence/exceptions.json"):
            self.assertTrue(reuse.unread(name), name)
        for name in ("scene.json", "packs/a/manifest.json", "evidence/look/a.json", "log.md.bak", "evidence/look/tex/a.png",
                     "evidence/files.json/x"):
            self.assertFalse(reuse.unread(name), name)

    def test_sidecar_and_physical_identity_are_notes(self):
        """A module depends on the sidecar fields it reads and on the physical identity it asks for (a probe process
        that reads the sidecars): both are outside the key."""
        from ars.agent_workflows_verified.checks import common, task
        from ars.agent_workflows_verified.checks.common import ObjectInfo

        def make(parts, identity, params=None):
            ctx = fake_ctx()
            ctx.objects = [ObjectInfo("drill", None, {}, {}, None, None, "drill", [0, 0, 0], [0, 0, 0, 1],
                                      {"parts": parts, "params": params}, None)]
            ctx.ws.scene_json, ctx.run_dir, ctx.identity = self.root / "scene.json", self.root, identity
            return ctx
        ctx = make({"body": "base"}, "p1")
        with patch.object(task, "probe", lambda ctx, operation, **data: ctx.identity):
            with reuse.track():
                ctx.objects[0].role_of("body")
                common.physical_identity(ctx)
                data = dict(verdicts=[], reuse=reuse.record(ctx, "mj"))
            self.assertEqual(set(data["reuse"]["notes"]), {"sidecar:drill:parts", "physical_identity"})
            self.assertTrue(reuse.matches(make({"body": "base"}, "p1", params={"mass": 1}), "mj", data), "a field not read")
            self.assertFalse(reuse.matches(make({"body": "trigger"}, "p1"), "mj", data))
            self.assertFalse(reuse.matches(make({"body": "base"}, "p2"), "mj", data))

    def test_installed_packages_are_in_the_key_not_the_reads(self):
        site = self.root / "site"
        (site / "pkg-1.0.dist-info").mkdir(parents=True)
        (site / "pkg.py").write_text("x = 1")

        def installed():
            self.addCleanup(setattr, reuse, "_packages", reuse._packages)
            reuse._packages = None
            return patch.object(sys, "path", [*sys.path, str(site)])
        ctx = fake_ctx()
        ctx.value = "goal"
        with installed():
            with reuse.track():
                (site / "pkg.py").read_text()
                data = dict(verdicts=[], reuse=reuse.record(ctx, "static"))
            self.assertEqual(data["reuse"]["reads"], {})
            self.assertTrue(reuse.matches(ctx, "static", data))
        (site / "pkg-1.0.dist-info").rename(site / "pkg-1.1.dist-info")
        with installed():
            self.assertFalse(reuse.matches(ctx, "static", data), "another version of an installed package")

    def test_framework_errors_and_records_without_reuse_run_again(self):
        ctx = fake_ctx()
        ctx.value = "goal"
        data = self.run_module(ctx)
        self.assertTrue(reuse.matches(ctx, "static", data))
        crashed = dict(data, verdicts=[{"id": "X-01", "verdict": "unknown", "reason": "checker error: KeyError: 'a'"}])
        self.assertFalse(reuse.matches(ctx, "static", crashed))
        absent = dict(data, verdicts=[{"id": "X-01", "verdict": "unknown", "framework_error": True,
                                       "reason": "framework: cuda:0 is not available on this host"}])
        self.assertFalse(reuse.matches(ctx, "static", absent))
        unset = dict(data, verdicts=[{"id": "X-01", "verdict": "unknown", "reason": "X-01.max is not set in thresholds.json"}])
        self.assertTrue(reuse.matches(ctx, "static", unset), "the same row on every run: the rubric is in the key")
        self.assertFalse(reuse.matches(ctx, "static", dict(verdicts=[])))
        self.assertIsNone(reuse.record(ctx, "static"), "no record outside track()")


class CodeDigest(unittest.TestCase):
    def test_the_digest_file_serves_another_process_of_the_same_code(self):
        import hashlib
        expected = hashlib.sha256()
        for directory, dirs, files in os.walk(reuse.PACKAGE):  # the digest as it was made before the digest file
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(files):
                path = Path(directory, name)
                expected.update(path.relative_to(reuse.PACKAGE).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        ctx = SimpleNamespace(ws=SimpleNamespace(output_root=root))
        with patch.object(reuse, "_code", None):
            self.assertEqual(reuse.code_digest(ctx), expected.hexdigest())
        stored = json.loads((root / "reuse" / "code-digest.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["digest"], expected.hexdigest())
        with patch.object(reuse, "_code", None), patch.object(Path, "read_bytes", side_effect=AssertionError("read")):
            self.assertEqual(reuse.code_digest(ctx), expected.hexdigest())  # a new process: the file, no reads
        (root / "reuse" / "code-digest.json").write_text(json.dumps({**stored, "digest": None}), encoding="utf-8")
        with patch.object(reuse, "_code", None):
            self.assertEqual(reuse.code_digest(ctx), expected.hexdigest())  # a broken digest file: hashed again

    def test_a_same_size_edit_with_the_old_mtime_is_hashed_again(self):
        """Stat is only a pre-filter: an mtime within RACY_NS of the digest file's write reads the file again, and so
        does a changed ctime/inode (cp -p, git checkout; not on Windows, where DirEntry.stat has the birth time and
        inode 0)."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        package, ctx = root / "ars", SimpleNamespace(ws=SimpleNamespace(output_root=root / "out"))
        package.mkdir()
        (package / "a.py").write_text("x = 1\n")
        (package / "b.py").write_text("y = 1\n")

        def digest():
            with patch.object(reuse, "_code", None), patch.object(reuse, "PACKAGE", package):
                return reuse.code_digest(ctx)
        first = digest()
        mtime = (package / "a.py").stat().st_mtime_ns
        (package / "a.py").write_text("x = 2\n")
        os.utime(package / "a.py", ns=(mtime, mtime))  # same size and mtime, within the racy window of the write
        second = digest()
        self.assertNotEqual(second, first)
        self.assertEqual(second, hashlib.sha256(b"a.py\0x = 2\n\0b.py\0y = 1\n\0").hexdigest())
        old = time.time_ns() - 10 ** 11
        for name in ("a.py", "b.py"):
            os.utime(package / name, ns=(old, old))
        self.assertEqual(digest(), second)  # stat changed, content not: the files read, the digest kept
        with patch.object(Path, "read_bytes", side_effect=AssertionError("read")):
            self.assertEqual(digest(), second)  # unchanged stat outside the racy window: no reads
        if os.name != "nt":
            time.sleep(0.05)  # past the coarse ctime clock tick of the backdating utime
            (package / "a.py").write_text("x = 3\n")
            os.utime(package / "a.py", ns=(old, old))  # only the ctime moved
            self.assertEqual(digest(), hashlib.sha256(b"a.py\0x = 3\n\0b.py\0y = 1\n\0").hexdigest())


class SealGateReuse(unittest.TestCase):
    """checks.run on a real workspace: --reuse keeps static's verdicts until a file static read or probed changes."""

    @classmethod
    def setUpClass(cls):
        cls.box, cls.scene = build()

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def run_checks(self, *names, **options):
        options.setdefault("rubric", rubric_for(self.scene))
        calls, real = [], checks_run.checker_module

        def counted(name):
            module = real(name)
            return SimpleNamespace(run=lambda ctx, **kw: calls.append(name) or module.run(ctx, **kw))
        with patch.object(checks_run, "checker_module", counted):
            ctx = checks_run.run(str(self.scene), list(names), quiet=True, **options)
        return calls, ctx

    def test_static_is_kept_until_an_input_changes(self):
        calls, ctx = self.run_checks("static")
        self.assertEqual(calls, ["static"])
        path = ctx.run_dir / "verdicts/static.json"
        first = path.read_bytes()
        self.assertIn("reuse", json.loads(first))
        self.assertEqual(self.run_checks("static", reuse_verdicts=True)[0], [], "same commit and inputs: kept")
        self.assertEqual(path.read_bytes(), first)
        self.assertEqual(self.run_checks("static")[0], ["static"], "without --reuse every module runs")
        # Check-run inputs without Goals: static depends on the Goals, not on the file (scope.goals).
        inputs = ctx.run_dir / "inputs/task.json"
        inputs.parent.mkdir(parents=True, exist_ok=True)
        inputs.write_text(json.dumps({"attempts": [{"trial": 1}]}))
        self.assertEqual(self.run_checks("static", reuse_verdicts=True)[0], [])
        # GEN-01 probes the replay report of the tree: a report written since runs static again.
        report = ctx.ws.output_root / "runs" / ctx.ws.config["scene_id"] / f"replay-{ctx.tree[:12]}.json"
        report.write_text(json.dumps({"status": "IDENTICAL", "final_tree": ctx.tree}))
        self.addCleanup(report.unlink, missing_ok=True)
        self.assertEqual(self.run_checks("static", reuse_verdicts=True)[0], ["static"])
        self.assertEqual(self.run_checks("static", reuse_verdicts=True)[0], [])

    def commit(self, path, text, message):
        (self.scene / path).parent.mkdir(parents=True, exist_ok=True)
        (self.scene / path).write_text(text)
        code, _, err = run_rec("edit", "-m", message, "--scene", str(self.scene))
        self.assertEqual(code, 0, err)

    def test_later_commits_reuse_until_a_read_input_changes(self):
        """A commit of files outside the key (log.md, evidence/final/, a file an evidence record cites) keeps video
        (copied to the new commit, the same rows as a fresh run); static reads the history (git) and runs again; a
        scene file change runs video again."""
        box, self.scene = build()  # its own scene: the commits below stay out of the other tests
        self.addCleanup(box.cleanup)
        calls, first = self.run_checks("static", "video")  # (mj has framework-error rows here: never kept)
        self.assertEqual(calls, ["static", "video"])
        old = json.loads((first.run_dir / "verdicts/video.json").read_text())
        self.assertEqual(old["reuse"]["bound"], [])
        self.assertIn("git", json.loads((first.run_dir / "verdicts/static.json").read_text())["reuse"]["bound"])
        for path in ("log.md", "evidence/final/note.txt", "evidence/files/ab/note.txt"):
            self.commit(path, f"{path} entry\n", f"records {path}")
            calls, ctx = self.run_checks("static", "video", reuse_verdicts=True)
            self.assertNotEqual(ctx.run_dir, first.run_dir)
            self.assertEqual(calls, ["static"], path)
            kept = json.loads((ctx.run_dir / "verdicts/video.json").read_text())
            self.assertEqual((kept["commit"], kept["tree"]), (ctx.commit, ctx.tree))
            self.assertTrue(Path(kept["details"]).is_file())
            fresh_calls, fresh = self.run_checks("video")
            self.assertEqual(fresh_calls, ["video"])
            rows = json.loads((fresh.run_dir / "verdicts/video.json").read_text())["verdicts"]
            self.assertEqual(kept["verdicts"], rows, "a reused module has the rows a run on this commit gives")
            self.assertEqual(self.run_checks("static", "video", reuse_verdicts=True)[0], [], "same commit: both kept")
        self.commit("notes.txt", "a scene file\n", "a file outside log.md and evidence/final/")
        self.assertEqual(self.run_checks("static", "video", reuse_verdicts=True)[0], ["static", "video"])

    def test_pre_trial_phase_reuses(self):
        self.run_checks("static", phase="pre-trial")
        self.assertEqual(self.run_checks("static", phase="pre-trial", reuse_verdicts=True)[0], [])

    def test_another_rubric_runs_again(self):
        self.run_checks("static")
        strict = Path(tempfile.mkdtemp(prefix="rubric_", dir=os.environ.get("ARS_TEST_TMP"))) / "rubric"
        self.addCleanup(shutil.rmtree, strict.parent, True)
        shutil.copytree(RUBRIC_DIR, strict)
        thresholds = json.loads((strict / "thresholds.json").read_text(encoding="utf-8"))
        thresholds["COL-05"]["max_convex_pieces"] = 1
        (strict / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")
        rubric = ForChecks(Rubric(strict), rubric_for(self.scene).features)
        self.assertEqual(self.run_checks("static", reuse_verdicts=True, rubric=rubric)[0], ["static"])


class ShowMany(unittest.TestCase):
    """show_many gives, per `<rev>:<path>`, the text git show gives, or None where git show fails."""

    def test_same_as_git_show(self):
        root = Path(tempfile.mkdtemp(prefix="showmany_", dir=os.environ.get("ARS_TEST_TMP")))
        self.addCleanup(shutil.rmtree, root, True)
        git(root, "init", "-q")
        git(root, "config", "core.autocrlf", "false")
        (root / "d").mkdir()
        files = {"scene.json": b'{"objects": []}\n', "d/pack.json": b'{"id": "p"}', "crlf.json": b'{"a":\r\n 1}\r\n',
                 "empty.json": b"", "bad.bin": b"\xff\xfe\x00x", "name with space.json": b"[1]",
                 "utf8.json": '{"名": "é"}'.encode("utf-8")}
        for name, data in files.items():
            (root / name).write_bytes(data)
        git(root, "add", "-A")
        git(root, *AUTHOR, "commit", "-q", "-m", "one")
        (root / "scene.json").write_bytes(b'{"objects": [1]}')
        git(root, "add", "-A")
        git(root, *AUTHOR, "commit", "-q", "-m", "two")
        commits = git(root, "rev-list", "HEAD").splitlines()
        paths = [*files, "missing.json", "d", "./scene.json", "../x", "d/../scene.json", "/abs", "", "d/"]
        specs = [f"{c}:{p}" for c in commits for p in paths] + ["0" * 40 + ":scene.json", "nobranch:scene.json"]
        found = show_many(root, specs)
        self.assertEqual(set(found), set(specs))
        for spec in specs:
            try:
                want = git(root, "show", spec)
            except (ReconError, UnicodeDecodeError):
                want = None
            self.assertEqual(found[spec], want, spec)

    def test_blob_oid_batch_matches_git_show(self):
        from ars.agent_workflows_verified.scene_tools.workspace import _batchable
        root = Path(tempfile.mkdtemp(prefix="showmany_oid_", dir=os.environ.get("ARS_TEST_TMP")))
        self.addCleanup(shutil.rmtree, root, True)
        git(root, "init", "-q")
        (root / "a.json").write_bytes(b'{"id": "a"}\n')
        (root / "bad.bin").write_bytes(b"\xff\xfe\x00")
        git(root, "add", "-A")
        git(root, *AUTHOR, "commit", "-q", "-m", "one")
        a_oid = git(root, "rev-parse", "HEAD:a.json")
        bad_oid = git(root, "rev-parse", "HEAD:bad.bin")
        missing_oid = "0" * 40
        for oid in (a_oid, bad_oid, missing_oid):
            self.assertTrue(_batchable(oid), oid)
        self.assertFalse(_batchable("not-a-hex-oid"))
        found = show_many(root, [a_oid, bad_oid, missing_oid])
        self.assertEqual(found[a_oid], '{"id": "a"}')
        self.assertIsNone(found[bad_oid])
        self.assertIsNone(found[missing_oid])


if __name__ == "__main__":
    unittest.main()
