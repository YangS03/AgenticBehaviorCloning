---
reader: build
mode: resident
stage: build
order: 20
variants: all
values: [ars_root, budgets, camera_instructions, docs_dir, env_config, handoff_path, inputs_dir, inputs_summary, manifest, module, output_root, plan_store, records_dir, renderer, robot_spec, scene_root, task_path, tree_overview, video_analysis, video_analysis_note]
description: The build session's run facts (paths, budgets, robots) and the handoff rules of each variant.
---
# build
<!-- need: contract: per-run paths, budgets, robot spec, and variant handoff rules | evidence: prompts/start.md, prompts/real2sim/start.md -->
- Profile: `{{profile_id}}` | CLI module: `{{module}}` | Docs dir: `{{docs_dir}}`
- Input summary: {{inputs_summary}}
- Inputs (read-only): `{{inputs_dir}}` | Manifest: `{{manifest}}`
- Scene root: `{{scene_root}}` | Output (`RECON_OUT`): `{{output_root}}` | Records `<D>`: `{{records_dir}}`
- Environment: `{{env_config}}`
- Renderer here: {{renderer}}
- Budgets: {{budgets}} (driver warns when low)

Commit `log.md` with `## Understanding` before adding the first object (`ars_scene_write_records` `{"files":{"log.md":"records/log.md"}}`).
- Robots: {{robot_spec}} (you choose every base pose). Hand over the committed scene, `log.md`, and plan draft; network only through provided search/fetch. Final message: scene revision, draft plan ID, camera IDs, robot/mount sources, rule inventory, check results, dependencies. Handoff: write `{{task_path}}` (`ars.task.v2` with a Goal), save plan and media via `ars.base.project.store.ProjectStore.open("{{plan_store}}")` + `ars.base.project.plan.save_plan`, commit, write `{{handoff_path}}` as `{"plan_id":"<sha256>","start":"cold"}`, end your turn. <!-- has_plan -->
- Robots: {{robot_spec}}. {{camera_instructions}} If unnamed, identify and compose the robot via `ars_scene_set_robots` and set `initial_joints` from first recorded targets through your replay mapping; else keep mapped `initial_joints` and recorded base. Final message: scene revision, camera IDs, replay mapping (and identified robot/cues if composed), check results, dependencies. Handoff: write `{{task_path}}` (`ars.task.v2` plus replay actuator mapping), commit, write `{{handoff_path}}` as `{}`, and end your turn; the driver replays. Recording frozen; task frozen after tolerance validation. <!-- replay -->
- Scene-only: use supplied scan geometry and camera poses when present, batch evidence, run `ars_checks --phase all` once, and let the driver seal `.arsscene` without a plan. Final message: scene revision, camera IDs, evidence references, rule inventory, check results, dependencies. Handoff: commit, write `{{handoff_path}}` as `{}`; the driver checks and packs. <!-- !robot_task -->

Tree tops (read deeper in stages):
{{tree_overview}}
