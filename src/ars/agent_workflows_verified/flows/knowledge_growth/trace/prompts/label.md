# Label one robot agent run for the knowledge tree (schema ars.trace-cards.v1)

Below is the digest of one finished run of an agent that turned a video of a person into a simulated task and then drove simulated robots through it, trial after trial. The units are the agent's own work log (`L…`: its understanding, scene builds, appearance passes, each trial with the reason it failed or the note that it succeeded, and the method changes it made after a failure) and its commentary while it worked (`M…`, with the driver message that opened that turn). Do not run commands or read files.

Write the lessons this run teaches as knowledge cards for a knowledge tree that robots and people read before doing manipulation. A good lesson is one the run itself shows: the agent tried something, it failed in a way the log describes, the agent changed how it did it, and the changed way worked. A lesson the run shows again and again also counts.

## What a card may say
- How to act on the world with a body: how to approach, grasp, lift, carry, place, push, wipe, fold, hand over, release; which conditions decide the choice; how to check that a step worked before going on; how to recover after a slip or a drop; how two arms share one object.
- How to perceive or confirm a state, and how to organise or re-plan a task after a step goes wrong.
- General craft for building a simulated scene or its look that anyone building such scenes would follow with any simulator (category `modelling` or `rendering`, proposed parent under 1.5, e.g. 1.5.1 object modelling). Example: a hinge's axis goes where the real hinge is; an object's weight and grip come from what it is made of.

## What a card must not say (list it under `rejected` with its reason)
- `framework`: anything about this agent's own tools or pipeline: tool, file, field or check names, the trial driver, replays, marks, task cards, seals, rubric items, scorecards, budgets, teacher or student roles, behaviour-tree revisions as such, record files, prompts, the work log. Restate the lesson about the world and the body instead when one is there; when nothing is left once the framework is removed, reject it.
- `sim_only`: a problem that exists only inside a simulator and would not happen with real objects: cloth that passes through itself or stretches until it blows up, particles flying off, solver or contact artefacts (objects sinking into each other, jitter, tunnelling), open-loop replay that drifts from the recorded run, run-to-run nondeterminism, compile or coordinate-frame quirks of one simulator's model format, joint reference or limit bookkeeping, numerical health flags. Ask: would this lesson still hold for a real robot with real objects? If it holds only because of how the simulator computes things, reject it.
- `not_transferable`: true only for this one scene layout or object placement, or a plain restatement of the task.
- `weak`: guesses the run never tested, or a change that did not lead to success.
Lessons must come from what happened in the run, not from instructions the agent was given; do not restate its instructions.

## Card fields
- `title`, `statement`, `example`, `depends_on`, `mechanism`, `applies_when`: English, following the leaf-writing rules below. No numbers of any kind (no measurements, counts, step numbers, thresholds, trial numbers), no brand or robot model names, no names of this scene's objects by colour. Say "a two-finger gripper", "a tall narrow bottle", "a cloth on a table", not the scene's labels. The `example` is one short everyday task in which the rule matters, said about kinds of things. These words belong to this agent's framework and never appear in a card: trial, replay, driver, rubric, seal, checker, handoff, prefix, teacher, student, privileged, behaviour tree; nor any identifier with an underscore. Say "attempt" or "test lift" instead of "trial".
- `branch`, `proposed_parent`, `level`: the most specific fitting node id of the outline below and the action level (activity, task, step, sub_action, micro). Robot-side choices of contact, grasp and force go to branch 4, a change method's conditions, methods, consequences, failures or observation to its node in branch 2, confirming a result to 5.3, re-planning after a failure to 3.5, scene-building craft to 1.5.
- `category`: manipulation, perception, task_organisation, modelling or rendering.
- `strength`: `fail_fix_success` when the units show a failure, the change it caused and a later success with that change; `repeated` when the same lesson shows in two or more separate episodes of the run; `single` otherwise.
- `evidence`: the units that show the lesson (`unit` = the unit id exactly as given, e.g. `L78`), each with `what`: one plain sentence, no numbers, on what that unit shows. A `fail_fix_success` card names at least the failure and the success.
- One card per rule; prefer few, well-supported cards over many thin ones. When unsure whether a lesson is real and transferable, leave it out.

{{leaf_rules}}

## Knowledge-tree outline
```
{{outline}}
```

## Run {{run}}
Task: {{task}}

{{units}}
