# Teacher and student collection (teacher_student)

Collects teacher demonstrations or teacher/student trajectories on a sealed scene and packs them into `.arsexec`. The `episodes`
stage of the pipeline and `ars agent rollout` both use it.

## Usage

`ars agent rollout --scene SCENE.arsscene --task TASK.json --roles teacher+student --episodes 1 --out OUT --agent-proxy URL`

`TASK.json` is the `task.json` that the pipeline writes beside the sealed scene. `OUT` must be a new or empty directory, not the output of a pipeline run. It receives `summary.json`, `rollouts.arsexec` and one
`episode-NNNN` per episode. Run the command in an ARS Git checkout. After each episode a review session marks the teacher's
interventions.

## Behaviour

- The clock runs continuously. An episode ends with the first success, after at most eight attempts (`MAX_ATTEMPTS`). Each
  attempt gives the student a fresh context. The step limit (`budgets.sim_steps` of the task) ends only the attempt; the limits of
  time, tokens and messages end the episode.
- With a student, the teacher cannot write to the robot. It receives notices about the end of an attempt, stalls and budgets.
  When it ends its turn after an attempt without starting a new one, the episode closes.
- The student's first turn in an attempt contains its task, whether a new policy or a hint starts it. When the student is idle, each new policy
  starts a turn with the task.
- A policy that the teacher writes takes effect in the student's next turn. Only messages from the teacher to the student count
  as hints. A hint or label must not copy 40 consecutive normalised characters of the plan.
- Every attempt keeps all samples and its Outcome. The teacher submits only ranges and labels. A `full` segment ends at a
  successful sample, lasts at least one second and two actions, and all its samples are healthy.
- Contact edges are observed at the samples; a contact between two samples can be missed.
- Not supported: changing the scene, restarting from a middle sample, sub-goal segments and an action clock.

## Files

| File | Role |
|---|---|
| `entry.py` | the `ars agent rollout` command |
| `flow.py` | the episodes, review and assemble stages of the pipeline |
| `rollout.py` | teacher demonstration and teacher/student collection; also the agent trials of the recon stage |
| `curation.py` | sample ranges and their audit record |
| `trajectory.py` | writes `ars.trajectory.v1` from the published samples and the Outcome |

`rollout(editor, task, *, roles, record)` takes `teacher`, `teacher+student` or the internal recon role. Teacher tools:
`ars_attempt_reset` (start only), `ars_episode_end`, `ars_trace_read`, `ars_segment_put`.

## Tests

`python -m unittest discover -s tests/unit -p test_policy_rollout.py`
