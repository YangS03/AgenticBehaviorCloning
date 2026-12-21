import json
import os
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

from r2s_support import Sandbox, run_rec
from ars.agent_workflows_verified.scene_tools import view
from ars.agent_workflows_verified.scene_tools.workspace import Workspace


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# the fake editor's port: RECON_TEST_VIEW_PORT, else one the OS picks (outside the host's reserved ranges)
PORT = int(os.environ.get("RECON_TEST_VIEW_PORT") or 0) or _free_port()

WRITE = '''
from pathlib import Path
Path("note.txt").write_text("x")
'''


class Alive(unittest.TestCase):
    def test_exited_child_is_not_alive_before_it_is_reaped(self):
        # On POSIX an exited child is a zombie until reaped and os.kill(pid, 0) still succeeds on it; view starts
        # the frontend as its own child, so a stopped frontend looked alive forever.
        self.assertTrue(view._alive(os.getpid()))
        child = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)
        self.addCleanup(child.wait, 30)  # no-op once _alive has reaped it
        deadline = time.monotonic() + 30
        while view._alive(child.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(view._alive(child.pid))
        self.assertFalse(view._alive(None))


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.cleanup)
        env = json.loads(self.box.env.read_text())
        env.update(view_python=env["ars_python"], view_port=PORT, view_wait_s=5)
        self.box.env.write_text(json.dumps(env))
        self.scene = self.box.init()
        self.ws = Workspace(self.scene)
        self.addCleanup(view.stop, self.ws)

    def test_start_prints_url_and_records_mode_unenforced(self):
        url = view.start(self.ws, mode="view")
        self.assertTrue(url.startswith(f"http://127.0.0.1:{PORT}/"))
        state = json.loads((self.ws.meta_dir / "view.json").read_text(encoding="utf-8"))
        self.assertEqual(state["mode"], "view")
        self.assertFalse(state["mode_enforced"])
        self.assertEqual(state["status"], "WORKER_FAILED")  # the fake editor reports a worker startup failure
        self.assertTrue(view._alive(state["pid"]))
        profile = json.loads(Path(state["appearance"]).read_text(encoding="utf-8"))
        self.assertEqual(profile["schema"], "ars.render-appearance.v2")
        self.assertTrue(state["appearance_note"].startswith("appearance: "), state["appearance_note"])
        boot = view._command(self.ws, PORT, Path(state["run_dir"]), state["appearance"])[3]
        self.assertIn(f"os.environ['ARS_RENDER_APPEARANCE']={state['appearance']!r}", boot)
        self.assertIn("os.environ['ARS_AGENT_TERMINAL']='0'", boot)  # the agent panel is off by default
        self.assertIsNone(state["agent_terminal"])
        self.assertNotIn("ARS_AGENT_TERMINAL_CWD", boot)

    def test_agent_terminal_is_opt_in_and_survives_refresh(self):
        os.environ["ARS_AGENT_TERMINAL_SANDBOX"] = "read-only"
        os.environ["RECON_TEST_PASSED"] = "yes"
        self.addCleanup(os.environ.pop, "ARS_AGENT_TERMINAL_SANDBOX", None)
        self.addCleanup(os.environ.pop, "RECON_TEST_PASSED", None)
        view.start(self.ws, agent_dir=self.scene, agent_names=["RECON_TEST_PASSED"])
        state = json.loads((self.ws.meta_dir / "view.json").read_text(encoding="utf-8"))
        self.assertEqual(state["agent_terminal"], str(self.scene.resolve()))
        self.assertEqual(state["agent_env"], ["RECON_TEST_PASSED"])
        boot = view._command(self.ws, PORT, Path(state["run_dir"]), None, state["agent_terminal"], state["agent_env"])[3]
        self.assertIn("os.environ['ARS_AGENT_TERMINAL']='1'", boot)
        self.assertIn(f"os.environ['ARS_AGENT_TERMINAL_CWD']={state['agent_terminal']!r}", boot)
        self.assertIn("os.environ['ARS_AGENT_TERMINAL_SANDBOX']='read-only'", boot)
        self.assertIn("os.environ['RECON_TEST_PASSED']='yes'", boot)
        view.refresh_if_running(self.ws)
        again = json.loads((self.ws.meta_dir / "view.json").read_text(encoding="utf-8"))
        self.assertNotEqual(again["pid"], state["pid"])
        self.assertEqual((again["agent_terminal"], again["agent_env"]), (state["agent_terminal"], state["agent_env"]))
        self.assertIn(f"os.environ['RECON_VIEW_RUN']={again['run_dir']!r}", view._command(
            self.ws, PORT, Path(again["run_dir"]), None, again["agent_terminal"], again["agent_env"])[3])
        os.environ["RECON_VIEW_RUN"] = again["run_dir"]  # as for a commit made by the agent in the panel
        self.addCleanup(os.environ.pop, "RECON_VIEW_RUN", None)
        self.assertIsNone(view.refresh_if_running(self.ws))
        with self.assertRaises(view.ReconError):
            view.start(self.ws)
        self.assertTrue(view._alive(again["pid"]))  # the frontend and its agent session keep running
        del os.environ["RECON_VIEW_RUN"]
        with self.assertRaises(view.ReconError):
            view.start(self.ws, agent_dir=self.scene / "missing")
        with self.assertRaises(view.ReconError):
            view.start(self.ws, agent_dir=self.scene, agent_names=["RECON_TEST_UNSET_NAME"])

    def test_refresh_reloads_a_running_frontend_in_place(self):
        import http.server
        import subprocess
        import sys
        import threading
        from ars.agent_workflows_verified.scene_tools.workspace import head
        posts = []

        class Editor(http.server.BaseHTTPRequestHandler):  # the editor's POST /scene/reload, answering a set receipt
            def do_POST(self):
                posts.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                raw = json.dumps(self.server.receipt).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

            def log_message(self, *args):
                pass
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Editor)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        idle = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])  # stands for the editor process
        self.addCleanup(idle.wait); self.addCleanup(idle.kill)
        run_dir = str(self.ws.output_root / "view" / "fake")
        url = f"http://127.0.0.1:{server.server_port}/#token=fake"
        path = self.ws.meta_dir / "view.json"
        path.write_text(json.dumps({"pid": idle.pid, "port": server.server_port, "url": url, "run_dir": run_dir,
                                    "mode": "view", "status": "READY", "commit": None}), encoding="utf-8")
        reload = {"schema": "ars.scene-reload.v1", "request_id": "reload-1", "timing": {"total_s": 1.5}}
        server.receipt = dict(reload, status="RELOADED", error=None,
                              carry={"unchanged": ["a"], "moved": [], "changed": [], "new": ["b"], "removed": []})
        os.environ["RECON_VIEW_RUN"] = run_dir  # a commit made inside the frontend reloads it too
        self.addCleanup(os.environ.pop, "RECON_VIEW_RUN", None)
        self.assertEqual(view.refresh_if_running(self.ws), url)
        self.assertEqual(posts, [("/scene/reload", {"carry": "unchanged"})])
        state = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((state["pid"], state["commit"], state["last_reload"]["status"]), (idle.pid, head(self.ws.root), "RELOADED"))
        server.receipt = dict(reload, status="FAILED", carry=None, error={"code": "SCENE_INVALID", "message": "bad scene"})
        self.assertIsNone(view.refresh_if_running(self.ws))  # the frontend keeps the previous scene; no restart
        state = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((state["pid"], state["last_reload"]["code"]), (idle.pid, "SCENE_INVALID"))

    def test_edit_mode_is_a_parameter_not_an_assertion(self):
        view.start(self.ws, mode="edit")
        self.assertEqual(json.loads((self.ws.meta_dir / "view.json").read_text(encoding="utf-8"))["mode"], "edit")

    def test_refresh_after_commit_and_stop(self):
        view.start(self.ws)
        first = json.loads((self.ws.meta_dir / "view.json").read_text(encoding="utf-8"))
        code, out, err = run_rec("script", "--scene", str(self.scene), str(self.box.script("w.py", WRITE)))
        self.assertEqual(code, 0, err)
        self.assertIn(f"view: http://127.0.0.1:{PORT}/", out)
        second = json.loads((self.ws.meta_dir / "view.json").read_text(encoding="utf-8"))
        self.assertNotEqual(first["pid"], second["pid"])
        self.assertEqual(second["commit"], self.ws.events()[-1]["commit"])
        self.assertFalse(view._alive(first["pid"]))
        self.assertTrue(view.stop(self.ws))
        time.sleep(0.5)
        self.assertFalse(view._alive(second["pid"]))


if __name__ == "__main__":
    unittest.main()
