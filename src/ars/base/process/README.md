# ars.base.process

Helpers for child processes, standard library only: a watchdog for stalled output, progress lines, cleanup of process trees and, on Windows, children that end with their parent CLI. Recording and runs, the editor worker, agent terminal tools, reconstruction checks and `ars dev` use them. The package belongs to the base group (rank 0) and imports no other ARS package. It starts, watches and ends processes and does not interpret their output.

| Module | Content |
|---|---|
| [watched.py](watched.py) | `watched_run(cmd, *, stall_s=PROGRESS_STALL_S, on_progress, on_line, ...)` runs a command to its end and returns a `RunResult`. If stdout and stderr are silent for `stall_s` (default 600 s), it kills the process tree and raises `Stalled`. `start_watched` only starts; `kill_tree(pid)` ends a tree. A child reports progress with `emit_progress`/`forward_progress`, which write `ARS_PROGRESS {json}` (`ars.progress.v1`: stage, done, total, elapsed_s) to stderr; the parent reads it with `parse_progress` |
| [job.py](job.py) | Windows job objects: `bind_children()` ends the children of this process when it exits; `resume_in_job(proc)` puts a suspended child into a job and resumes it; `close_job(job, terminate=...)`. On other systems `bind_children()` returns False, and `start_watched` uses a new session and ends the process group |
| [pending_commits.py](pending_commits.py) | Registers background work that still reads or writes a scene revision (`commit`, `checks`, `render`), so later operations can wait for it |
| [stability.py](stability.py) | Scene version coordination and journal of the background worker for rigid stability |
| [blender.py](blender.py) | Thread budget of Blender child processes |
| [resources.py](resources.py) | `free_memory()`: memory this process may still use, the smaller of what the host has free and what its cgroup limit leaves |
| [ffmpeg.py](ffmpeg.py) | Finds the ffmpeg executable |

The watchdog looks only at output, not at run time. A long task should write a progress line regularly.

Tests: [`test_watched_run.py`](../../../../tests/unit/test_watched_run.py)
