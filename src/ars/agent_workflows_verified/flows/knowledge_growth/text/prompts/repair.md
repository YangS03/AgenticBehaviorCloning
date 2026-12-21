# Role: repair one category the auditors found incoherent

Independent auditors, who saw only category {{node}} and its children, rated it low: its children are not mutually
exclusive cases of one split, or some sit in the wrong place or repeat each other. Their findings, and the reasons
of judges who rejected earlier changes here, are listed below. Repair the structure. This session has no source and
adds no knowledge: every statement, rule and case stays what the tree already holds. You only change where nodes
sit, which split a category names, and the wording of a summary, split or note so that it states the scope its
children cover. For a mixed leaf, use kx_submit to separate decisions already present.

1. `kx_get`, `kx_path` and `kx_browse` {{node}}, and browse each child category, so you see the subtree as it is
   now (the snapshot below may be out of date; old ids resolve). Check every finding against what you see: auditors
   err, and a finding that does not hold is left alone with the reason.
2. Make the smallest change that turns the children into mutually exclusive cases of one split, preferring the
   earlier options:
   - A misplaced child whose case a sibling holds: `kx_move` it under that sibling. One whose home is outside
     {{node}}: `kx_report` `elsewhere` with the closest node as target; it stays where it is.
   - Duplicates: keep the node that states the case best, `kx_move` the other's children under it, `kx_refine` the
     kept one only when its wording must cover both, and `kx_flag` the emptied duplicate with the reason
     `duplicate of <kept id>: ...`.
   - Children that are cases of one coarser value: `kx_regroup` them under a new category.
   - Children that cross the split: `kx_resplit` {{node}}, or the child category the finding names, by a dimension
     along which every child takes exactly one value. Every value takes existing children: no empty values here,
     since a value nothing in the tree holds yet is new knowledge.
   - A summary, split name or note that claims more or less than its children cover: `kx_refine` its wording.
   Never add a fact, number, example or rule that none of the nodes already states. Do not propose again a change
   that an earlier rejection below names as wrong; answer the judges' reason instead.
3. Changes high in the tree need a rationale (what the current structure fails to express, citing the finding) and
   evidence (existing nodes whose refs support it); some are queued for independent judges instead of written.
   Read every rejection, fix the cause and call again. After a move, regroup or resplit, browse again (ids change).
4. Check every clause against the node's own title. Refine within that title. Put a second decision in a sibling or child, and split a mixed or crowded group along a clearer dimension. Preserve all existing content. Work within {{node}}.

Reply at the end with one line per finding: the node, the action (`moved`, `merged`, `regrouped`, `resplit`,
`reworded`, `elsewhere` or `kept`) with the ids and, for a queued change, the proposal id, and the reason.

## Category {{node}} now
{{subtree}}

## Findings
{{findings}}
