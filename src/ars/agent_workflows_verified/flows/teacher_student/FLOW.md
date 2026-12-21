---
reader: [teacher, teacher-alone]
mode: resident
stage: episode
order: 20
variants: [default]
readers: []
description: The teacher's episode rules (physics time, attempts, curation, notices).
---
# teacher_student flow

## Episode rules
<!-- need: contract: continuous-time physics, attempt reset, curation, and notice loop | evidence: policy_agent/rollout.py:18-120,240-290, policy_agent/README.md -->
Physics runs continuously in real time rather than waiting for your turns. Evaluator success ends the attempt and gives you one final turn to curate segments before the episode closes.

- Use `ars_trace_read` to inspect attempt IDs and recorded steps.
- Use `ars_segment_put` only after evaluator success to save full segments (at least 1 s, 2 actor actions, and healthy samples; gaps over 0.1 s log a warning).
- Use `ars_attempt_reset` to reset to start, or `ars_episode_end` to close early.
- Ending a turn waits for the next driver notice (`attempt_started`, `attempt_ended`, `student_turn_ended`, `stall`, or `budget` at 50% and 80%). Two teacher turns without progress close the episode as stalled.
