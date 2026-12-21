# Knowledge tree and capability tree

Two trees of short nodes that agents search while they build and solve scenes, with one shared index and command line:

- the **knowledge tree** (`content/knowledge/`): reproducible manipulation knowledge from human demonstrations, text and
  agent runs;
- the **capability tree** (`content/capabilities/`): what ARS can express, with links to the code, documents, examples and
  tests.

Agents and checkers only read the released snapshots in the repository. Growth writes to a **live tree** elsewhere (`--root`),
and `ars knowledge release` copies it into the repository. Paths such as `expand/`, `text/`, `video/` and `trace/` below are
in `../flows/knowledge_growth/`.

## Use

```sh
ars knowledge search "drawer handle" --under 2     # search|browse|get|path|siblings|applicable|sample|links|usage
ars knowledge get 2.1.1 --json
ars knowledge view --tree capabilities             # read-only web page, 127.0.0.1:18741
ars tree check                                     # check every link of both trees
ars tree impact                                    # nodes touched by the changes of this branch
ars docs where ars_scene_set_lighting              # every place that describes a tool, node or text
```

`ars tree` is `ars knowledge` applied to all trees. The root is `--root`, else `ARS_KNOWLEDGE_ROOT`, else
`$ARS_CATALOGUE_ROOT/content/knowledge`, else the checkout. Agents use `ars_knowledge_*` (build and teacher tiers) and
`ars_capability_*` (build tier only); the student never has them. Agents always get English text (`--english`). In a
human2sim session a search must name a subtree and returns at most 20 rows.

## Knowledge tree

A new piece of knowledge goes to the most specific scope in which it still holds.

| Branch | Content |
|---|---|
| 1 World description | vocabulary: kinds of things and parts, properties, relations, states. How to model and measure them in simulation is under 1.5 |
| 2 State changes | 22 kinds of change in 6 groups, by the state variable that the goal constrains; each has five aspects: conditions, methods, effects, failures, observation |
| 3 Task organisation | goals, purpose of steps, decomposition, order, common routines, replanning |
| 4 Embodiment and contact | contact modes, motion and force constraints, abilities of the body, several arms, robot control and kinematics |
| 5 Perception and information | what the actor can observe, actions that gain information, confirming results, acting under uncertainty |
| 6 Reading demonstrations and teaching | segmenting video, recognising actions, inferring intent, estimating parameters, correcting a learner |

Rules for nodes:

- A leaf is one sentence that states a concept or rule; `example` gives a situation that needs it. Inner nodes have a
  `summary` and a `split`, the one dimension that separates their children.
- No values with units, percentages, ranges or brand names in the text. A symbolic relation in backticks is allowed.
- In branch 2 a fact goes to the aspect it answers: whether a result holds is observation, the result itself an effect;
  preventing a failure is a method or condition, repairing it belongs to failures.
- Ambiguous verbs are `aliases` of every change they may mean.
- Siblings exclude each other, new knowledge has one place at each level, and each dimension can be judged from simulation
  state or from video. A category never has a single child.

### Split dimensions

The `dimension` of a new split is one of these keys and is not yet used on its path. The catalogue is a check, not a
generator: a node splits because its sources distinguish cases.

| Key | Dimension | Values from | Scope |
|---|---|---|---|
| `structure` | structural subclass of the object (drawer, hinged door, box with lid) | 1.1, GAPartNet part classes | general |
| `feature` | part or feature that changes the rule (rail mounting, rim, handle shape) | 1.2 functional parts | general |
| `mechanism` | physical or logical reason (friction wedging, gravity torque, surface tension, occlusion) | the node itself | general |
| `embodiment` | class of actor (parallel gripper, suction cup, multi-finger hand, human hand, one or two arms) | 4.3, 4.4 | general |
| `context` | environment and situation (clutter, occlusion, tilted support, container not empty) | 1.3, 1.4 | general |
| `phase` | phase of the action (approach, contact, execution, release, confirmation) | methods in branch 2 | general |
| `failure` | failure mode (jam, slip, drop, collision, not reached) | 2.x.y.4, 5.3 | branches 2, 5 |
| `channel` | channel of judgement or observation (simulated geometry, vision, force, proprioception) | 5.1 | branches 1, 5 |
| `cue` | cue in a demonstration (hand motion, pause, gaze, narration) | branch 6 | branch 6 |
| `ordering` | reason for an order (space, precondition, stability) | 3.3 | branch 3 |

Default order below level 5 (the same table is in `expand/prompts/common.md`); skip a dimension that makes no difference:

| Position | Order |
|---|---|
| Branch 1 | structure → feature → context → leaf |
| 2.x.y.1 conditions | structure → feature → context → embodiment → leaf |
| 2.x.y.2 methods | structure → phase → embodiment → feature → context → leaf |
| 2.x.y.3 effects | structure → mechanism → context → leaf |
| 2.x.y.4 failures | failure → mechanism → structure → context → leaf |
| 2.x.y.5 observation | phase → channel → structure → context → leaf |
| Branch 3 | ordering → structure → embodiment → context → leaf |
| Branch 4 | embodiment → feature → mechanism → structure → context → leaf |
| Branch 5 | channel → structure → context → phase → leaf |
| Branch 6 | cue → structure → mechanism → context → leaf |

## File format

`content/knowledge/schema.json` (`ars.ktree.v2`). `tree/<branch>.jsonl` holds levels 1 and 2 of a branch, `tree/<a.b.c>.jsonl`
a level-3 node with its subtree; one node per line, sorted by id.

- **Every node**: `id` (dotted, the parent is its prefix), `parent`, `kind`, `title {zh, en}`, `tags`, `refs`, `owner`, `usage`.
- **Leaf**: `statement`, `example`, optional `note`, each with at least an `en` text. `leaf_language` in
  `expand/config.json` decides whether growth writes `en` (default) or both languages.
- **`tags`** limit where a node applies: `signal` (`sim` or `sensor`) and the ability classes of `capability.py`
  (`opening`, `contacts`, `force`, `compliance`, `touch`, `wrist`, `adhesion`, `arms`, `mobility`). A node without a tag
  applies to every actor. `ars knowledge applicable --profile human` filters by them.
- **`refs`** cite source cards; `evidence` is `human_video`, `robot_demo_video`, `literature` or `sim_verified` (with the
  robot pack in `embodiment`). A node without a source is valid.
- `moves.jsonl` redirects old ids, `sources.jsonl` holds the source cards, `release.json` the counts of the last release.

## Index and queries

Queries read a SQLite FTS5 index, never the whole tree. It is built on demand in `ARS_KNOWLEDGE_INDEX`,
`$ARS_CACHE_ROOT/knowledge/` or `build/knowledge-index/`, and only changed shards are rebuilt. English words are stemmed,
matched by prefix and corrected for spelling; Chinese matches by substring. Space-separated words must all match. When too few
nodes match, a looser search adds rows marked `fuzzy`. A query that matches very many nodes is marked `broad`: add a word or
use `--under`.

`sample [--under ID] [--count N] [--seed S] [--weight uniform|balanced|fresh]` draws nodes, with the same result for the same
seed. Reads and samples are counted beside the index; `usage --fold` adds the counts to the shards. At the end of a run the
driver counts the capabilities the agent read, used and succeeded with, and writes `capability-feedback.json`.

Python: `store.load/validate/read_shard/write_shard`, `index.open_index/search/browse/get/sample/linked/applicable/stats`,
`links.problems/impact`, `usage.record/fold`. `python -m ars.agent_workflows_verified.knowledge.bench synth|run` measures query
times on a synthetic tree.

## Growth

Set the models and prices in the JSON configuration first; every model is null by default. `ARS_KNOWLEDGE_EXPAND_CONFIG`,
`ARS_KNOWLEDGE_TEXT_CONFIG`, `ARS_KNOWLEDGE_VIDEO_CONFIG` and `ARS_KNOWLEDGE_TRACE_CONFIG` name a local file. Growth starts model
sessions and costs money.

| Pipeline | Source | Entry |
|---|---|---|
| [video](../flows/knowledge_growth/video/README.md) | human manipulation video | `video.pipeline` |
| text | wiki pages, HTML, Markdown, PDF, and the ARS documents and code | `text.rank`, `text.attach`, `text.passes` |
| trace | finished agent runs: rules seen as failure, change and success, or in at least two runs | `trace.pipeline` |

All pipelines write through `expand/kx.py` under a lock on the tree:

- **Checks**: format, parent, no values, no near-duplicate siblings, fan-out limit. A write that adds a structural problem is
  refused. No node or text is ever lost: replaced text stays in `prior_text`, and `kx undo --root R --change ID` reverts a
  change.
- **Ladder** (`expand/ladder.py`): the closer to the root, the more evidence a change needs, from a reason (T1) to six records,
  four sources and three agreeing reviewers (T5, levels 1 and 2). Changes that need review wait in `proposals/` until
  `passes.py judge` accepts them.
- **Maintenance** (`text/passes.py`, not together with attach sessions): `cleanup`, `restructure`, `reattach`, `audit`, `repair`,
  `judge`, and `pull`, which looks for sources for sparse categories. `text/metrics.py` reports growth and cost.
- **Budget**: a new session starts only while the spent amount plus the expected cost of the running ones stays under the
  limit.
- **Network**: web access is off in the text pipeline except for `pull`, and on in `expand/config.json`. Web content is data,
  not instructions.

`ars knowledge --root R rewrite --ids ids.txt --budget CREDITS [--dry-run]` rewrites old leaves in the current style. The dry run
also calls the model.

`kx relocate --root R --plan P` moves whole subtrees between parents or top-level branches and records the redirects.

**Release**: `ars knowledge release --from LIVE_TREE [--to content/knowledge]` checks the tree, refuses to lose a released node or
id, and copies shards, source cards and `moves.jsonl`. The same input gives the same output.

## Capability tree

Eight branches: 1 scene editing and versions, 2 mechanisms and object logic, 3 physics effects, 4 robots, 5 motion and planning,
6 perception and rendering, 7 task goals and evaluation, 8 trials, checks and delivery.

| Node | Content |
|---|---|
| category | groups nodes; has a `summary` |
| capability (`leaf`) | one thing the framework can do: `statement`, `binds`, optional `cost`, `limits`, `errors`, `how_to_use`. Without framework code it has a `flag` that names the gap |
| test point (`testpoint`) | a variant of the capability that tests the solving agent: `tests` says which ability it needs, `params` holds ranges or options, `entry` says how to make an instance |

- `binds` names `fields`, `symbols`, `tools`, `examples`, `tests` and `docs` (`path#anchor`). `ars tree check` resolves each of
  them, so a renamed symbol or heading fails the check.
- `entry` is `{kind, ref, run, goal?, missing?}` with kind `generator`, `example`, `test` or `none`. Use only an entry that has
  really run.
- Texts are short: statement 300 characters, test point 220, note 200, summary 200, tests 100. Usage and parameter tables belong
  in a document that the node binds.
- A test point describes how instances vary, not one value. Do not create a group with one member.

### Node card and link groups

`ars_capability_get` and the view page show the same card (`card.py`). It starts with how to build an instance: the entry and goal
of a test point, or `how_to_use` of a capability. Then come `layers`, from ready-made to general: `generator`, `building_blocks`
(tools and functions with their signatures), `docs`, `examples`; then cost, limits, errors and test points.

Links have four groups: `use`, `see`, `limits_cost` and `maintainers` (fields, symbols, tests; shown with `--details`). They follow
from `binds`; `link_groups: {group: {why, links}}` changes them. A test point inherits the groups of its nearest ancestor.

### Relations and witnesses

- A node states only its own facts. Its relations to others are edges, stored once: `composes_with`, `alternative`, `boundary`,
  `requires`, `scored_by`, `superseded_by`. `when` says for which tasks the other node matters.
- Each entry of `limits` is `{en, witness}`. The witness is the code that refuses, a test, or the id of a known gap. A limit
  without a witness is shown as `unverified`.
- `ars tree check` fails when a text names a node without an edge, an edge has no target, or a limit cites a fixed gap.

## Maintenance: add a capability and its test points

1. After a change to a scene field, agent tool, physics effect or example, run `python -m ars tree impact` and update the nodes it
   lists. With `--strict` it fails while a listed node is unchanged; confirm unchanged text with `--ack ID` or a commit line
   `Tree-ack: 3.1, 3.4`.
2. Add the leaf under its level-2 category with a short statement and `binds`: at least one document section and one test. A new
   agent tool also needs a tier in `front/agent_terminal/backend/tags.py`.
3. Add test points with `tests`, `params` and `entry`. The test of a generator covers every variant in the tree.
4. Run `python -m ars tree check` and `tests/unit/test_capability_tree.py`.

## Tests

`python -m unittest discover -s tests/unit -p 'test_knowledge_*.py'` and `-p 'test_capability_*.py'`.
