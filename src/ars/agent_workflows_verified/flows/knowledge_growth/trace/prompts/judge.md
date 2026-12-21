# Novelty judge: is each cluster new, a refinement, or already in the tree? (schema ars.video-judge.v1)

Each cluster below is one candidate rule learned from runs of a robot agent in simulated everyday tasks (usually an attempt that failed, a change of method, then success), with its proposed parent in the knowledge tree. Under each proposed parent you see that node's path (ancestors with summaries and splits) and its children, one line each; a search of the tree for the cluster's key terms follows. Do not run commands or read files.

For each cluster decide:
- `exists`: the tree already states this rule (same concept, same conditions), at the parent, one of its children, or a search hit. `nodes` = those node ids. The runs become evidence for them; nothing new is written.
- `refines`: the tree has the concept but this cluster adds a condition, a mechanism, a finer case or a better explanation that the node lacks. `nodes` = the node(s) it refines.
- `new`: the tree has no node for this rule. `nodes` = [].
- `off_scope`: not knowledge an executor needs to perceive, decide or act in manipulation, or about the agent's tools or a simulator artefact rather than the world. `nodes` = [].
- Place each concept where its decision transfers best across manipulation tasks. Include robot-side choices such as when to select a grasp or a control method. Scene-building craft (how to model an object or its look) belongs under 1.5.
- `parent`: the node under which the rule belongs (the proposed parent, or a better one you saw in the path, children or hits; for `exists` the parent of the matching node).
- `reason`: one sentence naming what is the same or what is missing.

Be strict: wording differences do not make a rule new, and a rule that every node under the parent already implies is `exists`. A rule that is about another branch's topic still gets the best parent you can see.

Decide the verdict from the knowledge, not the wording. When a cluster's wording is hard to read by the leaf-writing rules below, add to `reason` how attach should say it more plainly.

{{leaf_rules}}

{{clusters}}
{{hierarchies}}
