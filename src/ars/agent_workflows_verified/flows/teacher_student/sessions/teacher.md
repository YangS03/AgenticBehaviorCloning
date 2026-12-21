---
reader: teacher
mode: resident
stage: episode
order: 10
variants: all
values: [attempts, task_text]
description: The teacher's opening text when a student runs the robot (comes before FLOW.md).
---
# teacher
<!-- need: contract: teacher+student opening prompt and isolation boundary | evidence: policy_agent/rollout.py:240-269, policy_agent/README.md -->
Task: {{task_text}}

Teach the student and write its control policy (`ars_student_policy_write`, `ars_student_send`). Robot writes are unavailable during attempts; at most {{attempts}} attempts (every retry starts a fresh student context). Writing a policy starts an idle student's next turn with the task text (not a hint). Keep every hint and annotation in student-visible terms only (designated cameras, wrist cameras, proprioception, robot base frame, task text); never quote plan text (40+ normalized chars), internal IDs, object poses, rotation angles, or privileged images.

