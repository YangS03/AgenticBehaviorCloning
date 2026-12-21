---
reader: build
mode: resident
stage: build
order: 20
variants: all
values: [ars_root, budgets, camera_instructions, docs_dir, env_config, handoff_path, inputs_dir, inputs_summary, manifest, module, output_root, plan_store, records_dir, renderer, robot_spec, scene_root, task_path, tree_overview, video_analysis, video_analysis_note]
description: The build session's run facts (paths, budgets, robots, video analysis) and its handoff contract.
---
# build

## Run facts
<!-- need: contract: per-run paths, budgets, robot spec, and handoff contract for build session | evidence: recon_agent/session.py:329-344, prompts/human2sim/start.md -->
- Profile: `{{profile_id}}` (`--profile {{profile_id}}` for `ars_checks`) | CLI module: `{{module}}` | Docs dir: `{{docs_dir}}`
- Input summary: {{inputs_summary}}
- Inputs (read-only): `{{inputs_dir}}` | Manifest: `{{manifest}}`
- Scene root: `{{scene_root}}` | Output (`RECON_OUT`): `{{output_root}}` | Records `<D>`: `{{records_dir}}`
- Environment: `{{env_config}}`
- Renderer here: {{renderer}}
- Robots: {{robot_spec}} (you choose every base pose)
- Budgets: {{budgets}} (reserve room for trials; driver warns when low)
- Video analysis: `{{video_analysis}}` | Inventory: `{{records_dir}}/evidence/inventory.json` {{video_analysis_note}}

Hand over the committed scene (with committed `log.md`), plan draft, and under `<D>`: `evidence/inventory.json`, `evidence/task-card.json`, `evidence/params.json`.
Also hand over `<D>/evidence/bt.json`. <!-- knowledge_tree -->
Final message: scene revision, draft plan ID, camera IDs, base choices, hand-to-robot mapping, check results, dependencies.
Handoff: write `{{task_path}}` (`ars.task.v2` with a Goal), save plan and media via `ars.base.project.store.ProjectStore.open("{{plan_store}}")` + `ars.base.project.plan.save_plan`, commit, write `{{handoff_path}}` as `{"plan_id":"<sha256>","start":"cold"}`, end your turn.

Tree tops (read deeper in stages):
{{tree_overview}}

