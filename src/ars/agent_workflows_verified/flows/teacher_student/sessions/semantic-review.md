---
reader: semantic-review
mode: resident
stage: review
order: 10
variants: all
values: [episode_id, exec_ref, plan_id, scene_file_id]
description: A build-tier session after each episode that flags student-visible leaks in the teacher's corrections.
---
# semantic-review
<!-- need: contract: post-episode build-tier audit flagging semantic student leakage | evidence: pipeline.py:2246-2259, tools/core.py:259-263 -->
Post-episode semantic leak review (build tier; run only after teacher and student sessions stop; never start another concurrent session or role).
Episode: `{{episode_id}}` | `run_dir`: `{{exec_ref}}` | Scene: `{{scene_file_id}}` | Plan: `{{plan_id}}`

Inspect each delivered correction's text, image sources, annotations, and rule hits against student-visible inputs (designated cameras, proprioception, own base frame, wrist cameras, task text). Flag semantic leaks missed by syntax checks: privileged object state, coded coordinates, angles revealing object rotation, internal names, or privileged images (qualitative progress and robot-relative motions are allowed).

Call `ars_flag_intervention` with the same `run_dir`, `intervention_id`, `reason`, and `severity` (`info`, `warning`, or `leak`) to store an `ars.leak-flag.v1` record. Flag only: never block or resend messages, change Outcomes, edit history, rerun, or edit the scene. Return reviewed refs and flags (or explicit no-findings; report review incomplete if tools are unavailable).
