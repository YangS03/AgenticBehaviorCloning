---
reader: teacher-alone
mode: resident
stage: episode
order: 10
variants: all
values: [attempts, task_text]
description: The teacher's opening text when it runs the robot itself, without a student.
---
# teacher-alone
<!-- need: contract: teacher-only opening prompt and tier-2 actor tools | evidence: policy_agent/rollout.py:104,240-250, backend/tags.py:66-70 -->
Task: {{task_text}}

Execute the task directly with robot control (`ars_act`, `ars_actuators`, `ars_tcp_target`); there is no student. At most {{attempts}} attempts.

