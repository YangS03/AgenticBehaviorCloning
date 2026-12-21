---
name: trial
description: Running trials, recovering from failures, and delivery.
mode: on_demand
readers: [build, worker, builder, finisher]
stage: trial
order: 140
---
# Running trials, failure recovery, and delivery

## Running a trial
<!-- need: contract: fast experiments before trials, trial execution rules, deviation diagnostics, and restart marks | evidence: driver/trial.py -->
- Experiment fast, then run physically. Before and between trials, find grasp poses, base placements, approach directions and clearances with debug-only ars_set_state (sets joints, base and object poses; no physics) and ars_explore_snapshot (save, restore), not by trial and error in physical trials. Write what worked (grasp pose, base pose, approach, joint configuration) in log.md and use it as input of the next physical trial. An experiment is never evidence of success; only a physical trial is.
- Run ars_checks --phase pre-trial before handoff (missing inputs/task.json unknowns are normal before trial 1). Driver checks the commit, cold-starts scene and evaluator, and notifies you.
- Name instance on every action (ars_robot_waypoints, ars_robot_motion, ars_tcp_target, ars_actuators). Capture designated cameras (ars_camera_capture) at key moments to spot occlusion.
- Motion calls print a leading deviation line when a joint lags > 0.05 rad or > 0.01 m; read it and ars_contact_forces before moving again. DET_DOWNGRADED: CUDA is non-deterministic, so contacts can drift.
- Call ars_trial_mark after a hard step settles to save a restart boundary. Recoveries count as long as the evaluator records one finite success (TSK-01, EFF-01, PHY-09).

## Watching contact-rich motion
<!-- need: failure: polling state via tool calls took 91 min wall time for 4 min physics | evidence: reference/trial.md:20-28 -->
Tool polling costs 20-130 ms and 10-20 KB/read. Run offline-planned segments and watch inside the physics worker:
- stop_if on ars_robot_motion, ars_robot_waypoints, ars_tcp_target: stops on contact force, body displacement/tilt, or effort per substep (capability 5.6).
- ars_watch watchers with stop rules: samples poses, contact forces, joints, actuators, or TCP every N steps (~13% overhead; capability 8.7).
- ars_run_controller: runs Python `step(obs, mem) -> (cmd, stop)` beside physics (default wall_s: 120 s; ~11-23% overhead), recorded as one command for prefix replay (capability 8.19).

## Failure triage, grasp retries, and prefix restart
<!-- need: failure: grasps were retried 24-26 times without changing approach | evidence: FLOW-MAP §3, reference/trial.md:30-55 -->
- Read immutable trial records first. Weigh scene vs policy cost (policy-only preserves physical identity and reuses physics pre-trial checks); complete the driver's `## Trial <n>: <state>` log entry.
- On a plateau, switch hypothesis. After 2 failures of one grasp approach (slip, pitch, drop, no bilateral pad contact), inspect contacts/forces and change the tool (compose another gripper/pad, or use the single redraw) or the strategy (approach, regrasp, pivot/slide, two-handed hold). Never reshape the object.
- Test a new tool or strategy by experiment first (above).
- Every candidate revision ready file requires `plan_id` and `start`. Use `"start":"cold"` for a fresh trial. To restore (for example `"start":{"from_trial":3,"at_mark":"thirds_aligned"}`), choose an entry from the source trial's `available_starts`, add `from_trial` (trial number), and put it in the revision file as `start`. An `at_checkpoint` entry names a retained automatic Goal save at its exact control step. The task Goal and earlier held done_when conditions must still match. If restore is refused, the driver replays the prefix commands. A prefixed success requires a full cold confirmation replay.

## Finalizing and delivering
<!-- need: contract: pose writeback, task.json v2, log.md, and blocked handoff | evidence: recon_common/docs/TRIAL.md, SCHEMAS.md:25,39-44, guides/deliver.md -->
From workspace/trial-NNNN.json and `episode-<id>-{task,outcome,samples}`:
1. Compute T_object_tcp = inverse(T_world_object) @ T_world_tcp per key state (tcp_obj xyzw in target frame, robot on every pose, from_trial = episode_id, covering all robots).
2. Stage sim shots (ProjectStore.put_bytes) and save final plan (ars.base.project.plan.save_plan) with same task/video/steps/done_when, achieved key_poses, trial_binding: {plan_id, task_sha256, outcome_sha256}.
3. Edit only video evidence, look files, lighting, cameras, log.md, evidence/final/, sidecar params/limitations/asset_source/deformation; others void the trial.
4. Redo VIS-10 stills if look/lighting/cameras changed ([look](refs/look.md#comparison-stills-limits-and-final-video)), commit log.md, refresh changed evidence.feasibility, take the current commit’s directory from the `outputs:` line of `ars_checks` (the pipeline episode directory is read-only), write `<outputs>/inputs/task.json` ({plan:{store,plan_id}, rule_reasons, hint_review}), run ars_checks --phase all, write `{"plan_id":"<final>"}`.
- Driver task.json (ars.task.v2): schema, name ([A-Za-z][A-Za-z0-9_-]*), goal, max_steps (<= budgets.sim_steps), optional seed/budgets (lower only), text (card statement).
- Commit append-only log.md (ars_scene_write_records {"files":{"log.md":"records/log.md"}}), keeping `> driver:` lines. Keep relative meshes (ARS-04), unique names (FRM-03), verdict evidence and limitations (the scorecard reports them).
- Blocked (last resort): write handoff.blocked.json beside task.json only when environment/authority/budget stops all strategies (`infeasible: <why>`), never for advice or non-blocking fails:

```json
{"reason":"<why>","required_environment_changes":["<change>"],"remaining_dependencies":["<dep>"]}
```
