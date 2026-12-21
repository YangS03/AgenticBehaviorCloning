---
reader: build
mode: resident
stage: build
order: 31
variants: [multi-worker]
values: []
description: Multi-worker delegation mode (quality first): region builders split by effort, then one finisher on the merged scene.
---
# delegation-multi

## Multi-worker mode
<!-- need: decision: the multi-worker mode aims for the best reconstruction, not the lowest cost | evidence: front/agent_terminal/session/delegate.py -->
This run aims for the best reconstruction the budget allows. Region builders (`role: "builder"`, the default) build their regions in parallel, unable to see each other's lines until you merge them; then one finisher (`role: "finisher"`) makes the merged scene consistent and matches it to the source frame by frame. Up to 4 workers run at once.

### Split
<!-- need: failure: splits by ID count left one builder working alone at the end (CoACD, lighting); seams fell to nobody | evidence: front/agent_terminal/session/delegate.py -->
Aim for builders that end at about the same time and boundaries that each have an owner.
- Costs to weigh: each worker spends about 1-4 min starting and reading, and all workers share 2 GPU/build slots (renders and convex decompositions queue), so prefer 2-4 balanced regions. Balance by effort, not ID count or area: meshes, convex decomposition and jointed parts cost far more than primitives; fine detail and hard frames (occlusion, blur, few views) add more.
- Each boundary between two regions has one owner, who builds it to the skeleton's plane there; the neighbour builds up to that plane. Both briefs name the owner.

### Briefs and budgets
<!-- need: failure: builders asked for frames without an estimate and repeated whole-scene comparisons and lighting the finisher redid | evidence: front/agent_terminal/session/delegate.py -->
- A builder's brief: `scope`, `frames`, key frames, owned seams, neighbour proxies, and surfaces the robot (or mobile base) can reach—movable props there stay `free: true` in non-task regions too. Lighting, HDRI and whole-scene comparison are the finisher's; builders check only their own region.
- Budgets: at least the defaults (100k tokens, 3600 s) per worker, more for dense regions.
- The finisher starts once every builder is merged; its brief lists every estimate frame, the seam owners and what builders left unresolved.
