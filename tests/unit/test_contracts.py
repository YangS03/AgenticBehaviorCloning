import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from ars.base.contracts.scene.config import SceneConfig, load_config
from ars.base.records.artifacts import RunContext, checked_root
from ars.base.records.state import read_state, save_state

CONFIG = {"schema_version": 1, "bodies": [{"name":"box", "position":[0,0,1], "half_extents":[.1,.1,.1]}]}


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, name, value):
        p = self.root/name
        p.write_text(json.dumps(value), encoding="utf-8")
        return p

    def test_configuration_roundtrip_and_explicit_sources(self):
        config = SceneConfig.from_dict(CONFIG)
        self.assertEqual(config.sha256, SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))).sha256)
        path = self.write("config.json", CONFIG)
        profile = self.write("profile.json", {"schema_version":1,"values":{"substeps":8},"locked":["substeps"]})
        resolved, origins = load_config(path, profile=profile, overrides={"gravity":-1.})
        self.assertEqual(resolved.substeps, 8)
        self.assertEqual(origins["gravity"], "CLI")
        self.assertEqual(origins["control_hz"], "schema default")
        with self.assertRaisesRegex(ValueError, "locked"):
            load_config(path, profile=profile, overrides={"substeps":4})

    def test_bad_inputs_rejected_before_execution(self):
        for key, value in (("substeps",3),("substeps",2.0),("substeps",True),("control_hz",0),("gravity",float("nan")),("mystery",1),("schema_version",True)):
            with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                SceneConfig.from_dict({**CONFIG,key:value})
        for value in ({"graphs":[]}, {"solution":"old:SolutionGraph"}):
            with self.assertRaisesRegex(ValueError,"OUT_OF_SCOPE"):
                SceneConfig.from_dict({**CONFIG,**value})
        for field, value in (("quaternion",[0,0,0,2]),("half_extents",[1,0,1]),("density",-1)):
            data = copy.deepcopy(CONFIG)
            data["bodies"][0][field] = value
            with self.assertRaises(ValueError): SceneConfig.from_dict(data)
        with self.assertRaises(ValueError): SceneConfig.from_dict({**CONFIG,"bodies":CONFIG["bodies"]*2})

    def test_duplicate_fields_and_no_environment_physics(self):
        path = self.root/"bad.json"
        path.write_text('{"schema_version":1,"schema_version":2}',encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"duplicate"): load_config(path)
        path = self.write("ok.json",CONFIG)
        before = load_config(path)[0].sha256
        from unittest.mock import patch
        with patch.dict(os.environ, {"ARS_GRAVITY":"-100"}):
            self.assertEqual(load_config(path)[0].sha256, before)

    def test_an_empty_git_folder_is_not_a_checkout(self):
        """An empty read-only .git mount in a writable cache root must not look like a source checkout, so the
        run's cache root looked like a source checkout to the agent's processes. A repository, worktree or pyproject.toml
        is still refused."""
        mounted = self.root/"cache"
        (mounted/".git").mkdir(parents=True)
        self.assertEqual(checked_root(mounted/"robots"), (mounted/"robots").resolve())
        for name, make in (("repo", lambda p: (p/".git"/"HEAD").write_text("ref: refs/heads/main\n")),
                           ("worktree", lambda p: (p/".git").write_text("gitdir: elsewhere\n")),
                           ("project", lambda p: (p/"pyproject.toml").write_text(""))):
            folder = self.root/name
            (folder/".git").mkdir(parents=True) if name == "repo" else folder.mkdir()
            make(folder)
            with self.subTest(name), self.assertRaisesRegex(ValueError, "source checkout"):
                checked_root(folder/"out")

    def test_artifact_paths_and_offline_state(self):
        with self.assertRaises(ValueError): checked_root("relative")
        repo = self.root/"repo"
        (repo/".git").mkdir(parents=True)
        (repo/".git"/"HEAD").write_text("ref: refs/heads/main\n")
        with self.assertRaises(ValueError): checked_root(repo/"src"/"outputs")
        context = RunContext.create(task_id="test",candidate_commit="a"*40,root=self.root/"data",cache=self.root/"cache")
        state={"schema":"ars.rigid-state.v1","world_id":0,"generation":0,"step":0,"time_s":0.,"config_sha256":"b"*64,"body_names":["box"],"body_q":[[0,0,1,0,0,0,1]],"body_qd":[[0]*6]}
        path = save_state(context,"state.json",state)
        self.assertEqual(read_state(path)["body_q"],state["body_q"])
        with self.assertRaises(FileExistsError): save_state(context,"state.json",state)
        with self.assertRaises(ValueError): context.write("../escape.json",{})
        state["body_q"] = []
        with self.assertRaises(ValueError): save_state(context,"bad.json",state)
        self.assertFalse((context.path/"bad.json").exists())

    def test_light_imports_and_cli_without_gpu(self):
        code = "import ars, ars.base.contracts.scene.config, ars.base.records.state, ars.app.runtime.media.run, sys; assert not any(n.split('.')[0] in {'newton','warp','numpy','viser','gap','gap_core'} for n in sys.modules)"
        result = subprocess.run([sys.executable,"-I","-B","-c",code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for args in (("--help",),("dev","doctor")):
            result=subprocess.run([sys.executable,"-I","-B","-m","ars",*args],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_cli_graph_rejection_leaves_no_artifacts(self):
        path = self.write("graph.json",{**CONFIG,"graphs":["old"]})
        root=self.root/"output"
        result=subprocess.run([sys.executable,"-I","-B","-m","ars","run",str(path),"--device","cpu","--candidate","a"*40,"--output-root",str(root)],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn("OUT_OF_SCOPE",result.stderr)
        self.assertFalse(root.exists())

    def test_atomic_write_failure_is_visible_and_unpublished(self):
        from ars.base.records.artifacts import atomic_json
        from unittest.mock import patch
        path=self.root/"state.json"
        with patch("ars.base.records.artifacts.os.replace",side_effect=OSError("disk failure")):
            with self.assertRaisesRegex(OSError,"disk failure"):
                atomic_json(path,{"value":1})
        self.assertFalse(path.exists())
        self.assertEqual(list(self.root.iterdir()),[])

    def test_stale_wheel_rejected(self):
        from ars.front.cli.dev import require_matching_install
        source=self.root/"src/ars"
        source.mkdir(parents=True)
        (source/"__init__.py").write_text("obsolete",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"does not match"):
            require_matching_install(self.root)

    def test_dependency_check_rejects_violation(self):
        from ars.front.cli.dev import check_source
        source=self.root/"src/ars/base/sim"
        source.mkdir(parents=True)
        (source/"bad.py").write_text("from ars.agent_workflows import x\nimport gap\nimport importlib\nimportlib.import_module('secret')\n",encoding="utf-8")
        self.assertEqual(len(check_source(self.root)),3)
