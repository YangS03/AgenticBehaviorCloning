"""The editor worker's check world (ars.app.runtime.session.check_world) as the checks see it: what a check run asks of it and its
results.

The `ars_checks` tool runs the checks CLI with `--world-request <device>` (the JSON job of this check run, or null),
starts that job on the worker and runs the CLI again with `--world-job <job JSON>` while the job runs (the
subprocess lanes and the other modules do not wait for it; `--world-results <job dir>` reads a finished job). The
results replace the subprocess lanes on the worker's device: the ARS-03 rollout, the PHY-02b settle state (its snapshot at the settle
step), the camera measures (cameras.py) and the goal labels (task.py). Results of another
commit or tree are not used: the run then takes the subprocess lanes for all of them.

The request also carries the ARS probes the --world-request run made for it (`probes`: the scene's physical identity
and the ARS package versions, PROBED), so the --world-job run of the same commit and tree takes them instead of
starting the same ARS subprocesses again (T31 on Windows: 13.5 s for the physical identity).
"""
import time
from pathlib import Path

from ars.agent_workflows_verified.checks.common import Missing
from ars.agent_workflows_verified.scene_tools.workspace import load_json


def device_name(device):
    """The rubric's name of a worker device ('cuda' is the default CUDA device, cuda:0)."""
    return "cuda:0" if device == "cuda" else device


def request(ctx, device):
    """The check world job of this check run (ctx.modules set) on `device`, or None when it needs none."""
    from ars.agent_workflows_verified.checks import ars, cameras
    steps, snapshots = 0, {0}
    options = {}
    reused = False
    if "ars" in ctx.modules:
        ctx.worker_device = device_name(device)
        try:
            counts = ars.counts(ctx)
        except Missing:
            counts = None
        if counts is not None and device_name(device) in counts:
            try:
                reused = ars.lanes(ctx)[1] is not None
            except Missing:  # no physical identity (its probe failed): ask the full rollout
                reused = False
            steps = 0 if reused else counts[device_name(device)]
            snapshots = {steps}
            from ars.base.process.stability import coupled_scene, tail_step
            if steps and coupled_scene(getattr(ctx, 'scene', {})):
                if not ctx.scene.get('initial_checkpoint'):
                    options['bake_start'] = True
                snapshots.add(tail_step(steps, ctx.scene.get('control_hz', 50)))
        if steps and (budget := ctx.thresholds['ARS-03'].get('wall_s')):
            options['step_budget_s'] = budget
    task = "task" in ctx.modules
    try:
        camera = {"near_m": ctx.th("CAM-03", "near_m"), "no_rig": cameras.NO_RIG} if task else None
    except Missing:
        camera = None
    if not steps and not task:
        if not reused or "probe_s" not in ctx.thresholds["ARS-03"]:
            return None
        options["reuse_only"] = True
    # A failed probe ({"error": ...}) is not passed on: the --world-job run probes again.
    probes = {name: value for name, attribute in PROBED.items() if hasattr(ctx, attribute)
              and not (isinstance(value := getattr(ctx, attribute), dict) and "error" in value)}
    return {**options, "steps": steps, "snapshots": sorted(snapshots), "cameras": camera, "labels": task,
            "commit": ctx.commit, "tree": ctx.tree, **({"probes": probes} if probes else {})}


# The once-per-run ARS probe answers (common.physical_identity, ars.identity) a request carries: name -> Context attribute.
PROBED = {"physical_identity": "_physical_identity", "identity": "_identity"}
RECORDS = ("manifest.json", "failure.json")
POLL_S = 0.25


class World:
    """A check world job of this commit and tree (manifest.json, or failure.json when it raised). A job still running
    (`running`: the ars_checks tool starts the CLI while the worker runs it) is known by its request: device, steps and
    snapshots are there at once, and reading `record`, `ok`, `error` or a file waits until the worker wrote it (the
    job's files are written atomically; the record last)."""

    def __init__(self, out, record=None, *, request=None):
        self.out, self._record = Path(out), record
        source = record if record is not None else request
        self.device = device_name(source["device"])
        self.steps, self.snapshots = source["steps"], sorted(set(source["snapshots"]))

        self.bake_start = source.get("bake_start", False)
        self.budget = source.get("step_budget_s")

    def expired(self):
        path = self.out / 'step-progress.json'
        if not self.budget or not path.is_file():
            return False
        progress = load_json(path)
        if progress['deadline'] is None or time.monotonic() < progress['deadline']:
            return False
        self._record = dict(progress, status="PARTIAL", error=f"partial: {self.budget:g}s stepping budget reached on {self.device}")
        return True

    def _finished(self):
        return next((self.out / name for name in RECORDS if (self.out / name).is_file()), None)

    @property
    def record(self):
        while self._record is None:
            found = self._finished()
            if found is None:
                if self.expired():
                    return self._record
                time.sleep(POLL_S)
                continue
            record = load_json(found)
            if (device_name(record["device"]), record["steps"], record["snapshots"]) != (self.device, self.steps, self.snapshots):
                raise RuntimeError(f"check world job {self.out} ran another lane than its request")
            self._record = record
        return self._record

    @property
    def ok(self):
        return self.record["status"] == "COMPLETE"

    @property
    def error(self):
        return self.record.get("error")

    def file(self, name):
        path = self.out / name
        while self._record is None and not path.is_file() and self._finished() is None and not self.expired():
            time.sleep(POLL_S)
        return path if path.is_file() else None


def load(directory, ctx):
    """The finished World in `directory`, or None when it is another commit's or tree's."""
    directory = Path(directory)
    record = load_json(directory / ("manifest.json" if (directory / "manifest.json").is_file() else "failure.json"))
    if record["commit"] != ctx.commit or record["tree"] != ctx.tree:
        return None
    return World(directory, record)


def running(job, ctx):
    """The World of a job the worker is still running: `job` is {dir, device, **request} (the request this check run
    printed with --world-request), or None when it is another commit's or tree's. The worker writes the record with the
    request's commit and tree, so they are compared now."""
    if job["commit"] != ctx.commit or job["tree"] != ctx.tree:
        return None
    for name, value in (job.get("probes") or {}).items():  # this commit's, probed by the --world-request run
        if name in PROBED:
            setattr(ctx, PROBED[name], value)
    return World(job["dir"], request=job)
